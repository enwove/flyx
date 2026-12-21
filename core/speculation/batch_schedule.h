// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Joint round scheduling for sessions running concurrently.
//
// Each running session has a small set of candidate rounds (RoundChooser::candidates):
// its preferred solo choice plus other batchable widths (plain, the drafter's other
// widths, narrower lookup widths; behind lookup rounds the controller's rounds, none of
// them preferred; for a session that prefers plain decoding at its own prices, its
// drafter's narrowest round).  A shared batch reads the target's weights once for
// all of its rows (at most plan_batches' max_rows in all, the backend's; each session's
// own round FLYX_MAX_ROWS at most), and sessions sharing a drafter also share its
// weight reads in lockstep/grouped batches.  BatchCostModel estimates a batch's cost from
// the round and lookup timings calibrated at load; plan_batches() compares unconstrained First-Fit Decreasing packing against 1-batch joint width allocation
// maximizing proportional fairness — the geometric mean of every session's expected
// tokens per millisecond, (prod E_i)^(1/m) / T_total — which equals E/T for solo and
// homogeneous batches while preventing high-acceptance sessions from starving slower
// peers in heterogeneous batches.
//
// A lookup round takes only the rows the other sessions' rounds leave.  Whether a session
// has one to take is its chooser's word (RoundChooser::candidates gives lookup rounds only
// where one is due); a session whose candidates hold lookup rounds and others is planned
// by the others first, the one batch without lookup rounds, then its lookup round stands
// in for its planned round where the batch's rows hold it beside the others' rounds as
// planned (no session gives a row up for it) and the batch is the better one at its price
// with the host's turn (BatchCostModel::turn_ms: a session that looks its drafts up keeps
// one round in flight, so the next batch waits for this one to be read).  A lookup round
// goes out in the sessions' one batch or not at all: never in a batch of its own beside
// the batch.  (Where one batch holds the sessions' narrowest rounds, so for up to
// FLYX_MAX_ROWS sessions: else there is no one batch, and each session runs its preferred
// round, a lookup round among them.)
#pragma once

#include <cstddef>
#include <vector>

#include "core/speculation/chooser.h"

namespace flyx {

// Calibrated cost of a shared batch: target_ms(total_rows) + extra_sessions + shared_draft_ms(items).
class BatchCostModel {
 public:
  // Marginal fraction of a session's solo draft cost paid by additional sessions sharing the same drafter
  // in a batch: lockstep MTP and EAGLE-4 and grouped DFlash2 read drafter weights and the draft head once across
  // concurrent sessions, leaving per-session mixer/attention/table overhead beyond the widest member.
  static constexpr double kSharedDraftShare = 0.15;

  // Builds the cost model from the engine's calibrated round and lookup timings.
  void build(const std::vector<int>& widths, const std::vector<int>& drafters, const std::vector<double>& round_ms,
             const std::vector<int>& lookup_widths, const std::vector<double>& lookup_ms);
  bool ready() const { return !knots_.empty(); }

  // Target-only verification time (ms) for `rows` rows (1..FLYX_MAX_WIDE_ROWS),
  // piecewise-linearly interpolated from the engine's plain and lookup round costs at load, timed or priced from
  // the hardware's speeds (the lookup rounds of more than FLYX_MAX_ROWS rows among them, where the engine has them:
  // what a batch of that many rows is priced by), and past the widest of them by the step between the last two.
  double target_ms(int rows) const;
  // Total shared-batch time (ms) for `n_sessions` sharing `rows` rows plus their `draft_ms`:
  // includes per-session mixer/state overhead beyond the single session already in target_ms().
  double batch_ms(int rows, int n_sessions, double draft_ms) const;
  // Marginal drafting time (ms) of candidate `c` beyond target verification.
  double draft_ms(const RoundCandidate& c) const;
  // Total drafting time (ms) of a batch whose members may share drafters:
  // for each drafter d >= 0 present, max_d + kSharedDraftShare * (sum_d - max_d).
  double shared_draft_ms(const std::vector<const RoundCandidate*>& items) const;
  // The host's turn (ms): what the device waits from a round's end to the next round's launch where the next goes
  // out only once that round is read (none in flight behind it): HostTurn::ms() of whoever launches the rounds (the
  // scheduler), 0 until then; a batch that holds a lookup round is priced with it.
  void set_turn(double ms) { turn_ms_ = ms > 0.0 ? ms : 0.0; }
  double turn_ms() const { return turn_ms_; }

 private:
  struct Knot {
    int rows = 1;
    double ms = 1.0;
  };
  std::vector<Knot> knots_;
  double turn_ms_ = 0.0;
};

// The host's turn between launches of several sessions' rounds (BatchCostModel::set_turn): what the device waits
// from a round's end to the next launch where that launch goes out with no round in flight behind it.  Two moving
// averages: the host's own part (from the first round read since the last launch to such a launch) and the
// scheduler's sleep between two looks at the device while it only waits, of which a round's end is seen half on
// average.
class HostTurn {
 public:
  static constexpr double kKeep = 0.9;          // a moving average's weight of what it held
  static constexpr double kTake = 0.1;          // and of a new value (0.1 itself: 1 - kKeep rounds below it)
  static constexpr double kSeenInSleep = 0.5;   // the part of a sleep a round's end waits to be seen, on average
  // The scheduler slept `ms` between two looks at the device.
  void slept(double ms) { sleep_ms_ = average(sleep_ms_, ms); }
  // A round was read at now_ms (the first since the last launch starts the host's part).
  void read(double now_ms) {
    if (first_read_ms_ == 0) first_read_ms_ = now_ms;
  }
  // No turn to time from the rounds read so far: a session runs alone (its rounds keep two in flight), or the next
  // launch waits for a round still in flight (the turn starts at that one's read).
  void forget_read() { first_read_ms_ = 0; }
  // Rounds launched at now_ms; alone: none in flight behind them.  A wait of `longest_ms` or more is no turn (the
  // sessions paused).
  void launched(double now_ms, bool alone, double longest_ms);
  double ms() const { return host_ms_ + kSeenInSleep * sleep_ms_; }

 private:
  static double average(double held, double x) { return held > 0 ? kKeep * held + kTake * x : x; }
  double host_ms_ = 0, sleep_ms_ = 0;
  double first_read_ms_ = 0;  // 0: no round read since the last launch
};

struct ScheduledRound {
  size_t session = 0;  // index into the input `sessions` vector
  RoundChoice choice{};
  // The rows a lookup round of this session's would have in its batch (RoundChooser::commit's room): the batch's
  // rows (plan_batches' max_rows) less the other rounds' rows, a round's FLYX_MAX_ROWS at most; kAnyRoom where the
  // round goes out alone.
  int room = RoundChooser::kAnyRoom;
};

struct ScheduledBatch {
  std::vector<ScheduledRound> items;
};

// Assigns each session in `sessions` one of its candidates and groups them into
// batches of at most `max_rows` total rows (the rows of a round of several sequences on
// the backend, Engine::batch_rows: FLYX_MAX_ROWS to FLYX_MAX_WIDE_ROWS) and FLYX_MAX_ROWS
// sessions, each session's round there one of FLYX_MAX_ROWS rows at most.  Non-batchable
// sessions (tree rounds, relaxed acceptance, rounds of more rows) are isolated into solo
// batches so they never prevent other sessions from sharing a batch.  Preferred rounds
// that already share one batch are never trimmed: the plan may only give a session more
// rows than its preferred round.  A lookup round goes out in the rows the other sessions'
// rounds leave in the one batch, or not at all (the session then takes another of its
// candidates).  Every round carries its room (ScheduledRound::room).
std::vector<ScheduledBatch> plan_batches(const BatchCostModel& cost,
                                         const std::vector<std::vector<RoundCandidate>>& sessions, int max_rows);

}  // namespace flyx
