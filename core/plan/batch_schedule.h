// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <vector>

#include "core/plan/round_choice.h"

namespace flyx::plan {

// ---- Rounds of several sessions
//
// Each running session has a small set of candidate rounds (its chooser's): its preferred solo choice plus other
// batchable widths (plain, the drafter's other widths, narrower lookup widths; behind lookup rounds the controller's
// rounds, none of them preferred; for a session that prefers plain decoding at its own prices, its drafter's narrowest
// round).  A shared batch reads the target's weights once for all of its rows (at most FLYX_MAX_ROWS), and sessions
// sharing a drafter also share its weight reads in lockstep/grouped batches.  BatchCostModel estimates a batch's cost
// from the round and lookup timings calibrated at load; plan_batches() compares unconstrained First-Fit Decreasing
// packing against 1-batch joint width allocation maximizing proportional fairness, the geometric mean of every
// session's expected tokens per millisecond, (prod E_i)^(1/m) / T_total: it equals E/T for solo and homogeneous
// batches while preventing high-acceptance sessions from starving slower peers in heterogeneous batches.
//
// A lookup round takes only the rows the other sessions' rounds leave.  Whether a session has one to take is its
// chooser's word (it offers lookup rounds only where one is due); a session whose candidates hold lookup rounds and
// others is planned by the others first, the one batch without lookup rounds, then its lookup round stands in for its
// planned round where the batch's rows hold it beside the others' rounds as planned (no session gives a row up for it)
// and the batch is the better one at its price with the host's turn (plan_batches' turn_ms: a lookup round goes out
// only with none of its session's in flight, so the batch that holds it waits for the round ahead to be read).  A
// lookup round goes out in the sessions' one batch or not at all: never in a batch of its own beside the batch.
// (Where one batch holds the sessions' narrowest rounds, so for up to FLYX_MAX_ROWS sessions: else there is no one
// batch, and each session runs its preferred round, a lookup round among them.)

// A round a session may run next, as the batches weigh it: the fields of its chooser's candidate they read.
struct BatchOption {
  bool lookup = false;           // its drafts are looked up: no drafter runs
  int width = 0;                 // the drafts it verifies: width + 1 rows
  int drafter = -1;              // the drafter that drafts them (-1: none, or looked up)
  double expected_tokens = 1.0;  // the tokens it is expected to give
  double solo_ms = 1.0;          // its measured time alone (ms)
  bool batchable = true;         // false: it runs alone (a tree, relaxed acceptance)
  bool preferred = false;        // the session's round alone
};

// A batch's time (ms): target_ms(rows), each session's own work past the first, shared_draft_ms of its rounds.  Built
// from the engine's round and lookup timings; its caller keeps it and builds it again when they change.
class BatchCostModel {
 public:
  // Marginal fraction of a session's solo draft cost paid by additional sessions sharing the same drafter
  // in a batch: lockstep MTP and grouped DFlash2 read drafter weights and the 1-bit draft head once across
  // concurrent sessions, leaving per-session mixer/attention/table overhead beyond the widest member.
  static constexpr double kSharedDraftShare = 0.15;
  // Each session past the first in a batch runs its own mixers (attention, gated delta nets, its commit): this share
  // of a round of one row.
  static constexpr double kExtraSessionShare = 0.10;
  // Where the timings leave the target's time a row open, each a share of a round's time: with one knot, a row is
  // kTargetRowShare of what a drafted round takes over the knot per draft (the rest is drafting), the least over the
  // drafted rounds; with none slower, kPriorRowSlope of the knot; never more than kMostRowSlope of it.  With no knot,
  // kPriorRowSlope of the fastest round a row.
  static constexpr double kTargetRowShare = 0.5;
  static constexpr double kPriorRowSlope = 0.05;
  static constexpr double kMostRowSlope = 0.15;

  // Builds the cost model from the engine's calibrated round and lookup timings.
  void build(const std::vector<int>& widths, const std::vector<int>& drafters, const std::vector<double>& round_ms,
             const std::vector<int>& lookup_widths, const std::vector<double>& lookup_ms);

  // Target-only verification time (ms) for `rows` rows (1..FLYX_MAX_ROWS),
  // piecewise-linearly interpolated from the calibrated plain and lookup timings.
  double target_ms(int rows) const;
  // Total shared-batch time (ms) for `n_sessions` sharing `rows` rows plus their `draft_ms`:
  // includes per-session mixer/state overhead beyond the single session already in target_ms().
  double batch_ms(int rows, int n_sessions, double draft_ms) const;
  // Marginal drafting time (ms) of `option` beyond target verification.
  double draft_ms(const BatchOption& option) const;
  // Total drafting time (ms) of a batch whose members may share drafters:
  // for each drafter d >= 0 present, max_d + kSharedDraftShare * (sum_d - max_d).
  double shared_draft_ms(const std::vector<const BatchOption*>& options) const;

 private:
  struct Knot {
    int rows = 1;
    double ms = 1.0;
  };
  std::vector<Knot> knots_;
};

// The host's turn between launches of several sessions' rounds (UnifiedPlanner::plan_batches' turn_ms): what the
// device waits from a round's end to the next launch where that launch goes out with no round in flight behind it.  Two
// moving averages: the host's own part (from the first round read since the last launch to such a launch) and the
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
  // A session runs alone: it times its own turn (UnifiedPlanner::note_host_turn).
  void forget_read() { first_read_ms_ = 0; }
  // Rounds launched at now_ms; alone: none in flight behind them.  A wait of `longest_ms` or more is no turn (the
  // sessions paused).
  void launched(double now_ms, bool alone, double longest_ms);
  double ms() const { return host_ms_ + kSeenInSleep * sleep_ms_; }
  // Whether a turn's host part has been timed: until then ms() is the sleep's part alone.
  bool timed() const { return host_ms_ > 0; }

 private:
  static double average(double held, double x) { return held > 0 ? kKeep * held + kTake * x : x; }
  double host_ms_ = 0, sleep_ms_ = 0;
  double first_read_ms_ = 0;  // 0: no round read since the last launch
};

struct ScheduledRound {
  size_t session = 0;  // index into plan_batches' sessions
  size_t option = 0;   // index into that session's options
  // The rows a lookup round of this session's would have in its batch (its chooser's room): FLYX_MAX_ROWS less the
  // other rounds' rows; FLYX_MAX_WIDE_ROWS (any) where the round goes out alone.
  int room = FLYX_MAX_WIDE_ROWS;
};

struct ScheduledBatch {
  std::vector<ScheduledRound> items;
};

// A turn of the host's steps beside the rounds in flight (the next conversation's session got a step at a time while
// the device runs the replies' rounds), on the caller's clock (ms).
struct HostStepsAt {
  double begun_ms = 0.0;           // the turn begins
  double last_turn_ms = 0.0;       // the last turn began (0: none yet in this run of replies)
  bool every_reply_begun = false;  // every running reply in its rounds, a round in flight, its first output shown
};
struct HostSteps {  // the caller's, for one turn
  double begun_ms = 0.0;  // the turn began
  double round_ms = 0.0;  // the time between the last two turns: the next round is due that long after begun_ms
  double at_ms = 0.0;     // the last step ended (begun_ms before the first)
  double step_ms = 0.0;   // the last step's time
  bool another = false;   // the next step runs
};

}  // namespace flyx::plan
