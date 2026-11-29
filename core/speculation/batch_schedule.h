// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Joint round scheduling for sessions running concurrently.
//
// Each running session has a small set of candidate rounds (RoundChooser::candidates):
// its preferred solo choice plus narrower batchable widths (plain, narrower drafter
// widths, narrower lookup widths).  A shared batch reads the target's weights once for
// all of its rows (at most max_rows: plan_batches), and sessions sharing a drafter also share its
// weight reads in lockstep/grouped batches.  BatchCostModel prices a batch from the rounds timed at load: one
// session's rounds (the target's cost by its rows, each drafter's by its width) and rounds of several sessions
// together (the target's by their rows, of plain decoding and lookup rounds; a drafter's lockstep steps, from its
// chains on every session).  plan_batches() compares unconstrained First-Fit Decreasing packing against 1-batch joint
// width allocation maximizing proportional fairness — the geometric mean of every session's expected tokens per
// millisecond, (prod E_i)^(1/m) / T_total, which equals E/T for solo and homogeneous batches while preventing
// high-acceptance sessions from starving slower peers in heterogeneous batches.
#pragma once

#include <cstddef>
#include <vector>

#include "core/speculation/chooser.h"

namespace flyx {

// Calibrated cost of a shared batch: target_ms(total_rows, sessions) + shared_draft_ms(items).
class BatchCostModel {
 public:
  // A round of several sessions timed at load (Engine::time_batches, batch_timing_mixes): `sessions` sessions' rounds
  // together, `rows` in all, `members` of them drafting with `drafter` (none: plain decoding and lookup rounds), the
  // widest of them `width` drafts, `steps` drafts in all.
  struct Timed {
    int sessions = 0;
    int rows = 0;
    int drafter = -1;
    int members = 0;
    int width = 0;
    int steps = 0;
    double ms = 0;
  };

  // Builds the cost model from the engine's calibrated round and lookup timings (one session's) and its rounds of
  // several sessions (`batches`, Engine::batch_timings).
  void build(const std::vector<int>& widths, const std::vector<int>& drafters, const std::vector<double>& round_ms,
             const std::vector<int>& lookup_widths, const std::vector<double>& lookup_ms,
             const std::vector<Timed>& batches);
  bool ready() const { return !knots_.empty(); }

  // Target-only verification time (ms) for `rows` rows of one session (1..FLYX_MAX_WIDE_ROWS, as wide as the lookup
  // rounds timed) from the calibrated plain and lookup timings: up to FLYX_MAX_ROWS rows interpolated by the rows, past
  // them by the round's tiles of FLYX_MAX_ROWS rows (such a round runs a tile at a time, each the bits of a round that
  // wide: 17 rows cost what 32 do).
  double target_ms(int rows) const;
  // ... of `sessions` sessions' `rows` in all, from the target's rounds of the timed sessions (timed_sessions(): plain
  // decoding and lookup rounds, beside one session's chain less its drafting alone where they make no such rows).  Up
  // to FLYX_MAX_ROWS rows, the kernels of one session's round of as many rows: its target_ms(rows) and what the timed
  // sessions added to it, linear in the rows between those timed; past them, linear in the rows between the rows
  // timed, the first and the last of every tile of FLYX_MAX_ROWS rows the timed sessions reach (a tile's step and its
  // rows' slope), as one session's rounds rise past the last.  Fewer or more sessions: what each past the first adds
  // in proportion (what the timed sessions added over one session's rows where those were timed, never less than
  // nothing).  Never less for more rows.  One session: target_ms(rows).
  double target_ms(int rows, int sessions) const;
  // Total shared-batch time (ms) for `n_sessions` sharing `rows` rows plus their `draft_ms`.
  double batch_ms(int rows, int n_sessions, double draft_ms) const;
  // Marginal drafting time (ms) of candidate `c` beyond target verification (alone).
  double draft_ms(const RoundCandidate& c) const;
  // A drafter's drafting where two or more of a batch's sessions draft with it, in lockstep: step_ms(d) a step (the
  // widest member's drafts) and session_step_ms(d) more for each member drafting in it, the least squares of its chains
  // alone and on the timed sessions together, past their target's rows (at rows the target was timed at or between two
  // of a tile, where two widths or more were; else every width timed).  lockstep(d) false: none timed, each member's
  // drafting its own.
  bool lockstep(int drafter) const;
  double step_ms(int drafter) const;
  double session_step_ms(int drafter) const;
  // What `c` adds to a batch's drafting past the steps its drafter's widest member takes: session_step_ms(d) a draft in
  // lockstep, else its own draft_ms (none for plain decoding and lookup rounds).
  double member_draft_ms(const RoundCandidate& c) const;
  // Total drafting time (ms) of a batch whose members may share drafters: for each drafter d >= 0 present, a member
  // alone its draft_ms, two or more step_ms(d) * the widest's drafts + session_step_ms(d) * their drafts in all.
  double shared_draft_ms(const std::vector<const RoundCandidate*>& items) const;
  // The sessions the rounds of several sessions were timed with (0: none timed).
  int timed_sessions() const { return batch_n_; }

 private:
  struct Knot {
    int rows = 1;
    double ms = 1.0;
  };
  struct Lockstep {
    int drafter = -1;
    double step = 0, session_step = 0;
  };
  static double interpolate(const std::vector<Knot>& knots, int rows);
  // batch_n_ sessions' target by its rows (target_ms(rows, batch_n_) before its floor).
  double batch_target(int rows) const;
  const Lockstep* lockstep_of(int drafter) const;
  std::vector<Knot> knots_;   // one session's target by its rows
  std::vector<Knot> wide_;    // batch_n_ sessions' target past FLYX_MAX_ROWS rows
  std::vector<Knot> excess_;  // what batch_n_ sessions add to one session's rows, where those were timed
  std::vector<Lockstep> lockstep_;
  std::vector<double> table_;  // target_ms(rows, sessions), rows and sessions 1..FLYX_MAX_WIDE_ROWS
  int batch_n_ = 0;
};

// A session's round a load may time beside other sessions' (batch_timing_mixes): plain decoding (width 0, drafter
// -1), a lookup round (drafter -1) or a drafter's chain.
struct BatchTimingRound {
  int width = 0;
  int drafter = -1;
};

// A round of several sessions to time: each session's round (an index into the rounds given) and its shape
// (BatchCostModel::Timed, ms 0).
struct BatchTimingMix {
  std::vector<int> rounds;
  BatchCostModel::Timed shape;
};

// The rounds of `sessions` sessions together a load times for BatchCostModel, each of at most `max_rows` rows, from
// `rounds` (rounds[0] plain decoding; rounds of up to FLYX_MAX_ROWS rows): every drafter's chain on every session where
// its rows fit; and the target's alone at the first and the last row of every tile of FLYX_MAX_ROWS rows the sessions
// reach, of plain decoding and lookup rounds, any of them on any session, beside one session's chain where they alone
// make no such rows (the tile's row nearest that end that some make where none makes it): the fewest drafting, then
// the sessions' rows as even as make them, then the fewest drafts.  `missed`: the tiles (numbered from 1) where none
// make any rows.
std::vector<BatchTimingMix> batch_timing_mixes(int sessions, int max_rows, const std::vector<BatchTimingRound>& rounds,
                                               std::vector<int>* missed = nullptr);

struct ScheduledRound {
  size_t session = 0;  // index into the input `sessions` vector
  RoundChoice choice{};
};

struct ScheduledBatch {
  std::vector<ScheduledRound> items;
};

// Assigns each session in `sessions` one of its candidates and groups them into
// batches of at most `max_rows` total rows (FLYX_MAX_ROWS, or up to FLYX_MAX_WIDE_ROWS where the backend runs rounds
// that wide: Engine::batch_rows).  Non-batchable sessions (tree rounds, relaxed acceptance) are isolated into solo
// batches so they never prevent other sessions from sharing a batch.
std::vector<ScheduledBatch> plan_batches(const BatchCostModel& cost,
                                         const std::vector<std::vector<RoundCandidate>>& sessions,
                                         int max_rows = FLYX_MAX_ROWS);

}  // namespace flyx
