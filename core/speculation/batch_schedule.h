// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Joint round scheduling for sessions running concurrently.
//
// Each running session has a small set of candidate rounds (RoundChooser::candidates):
// its preferred solo choice plus other batchable widths (plain, the drafter's other
// widths, narrower lookup widths; behind lookup rounds the controller's rounds, none of
// them preferred; for a session that prefers plain decoding at its own prices, its
// drafter's narrowest round).  A shared batch reads the target's weights once for
// all of its rows (at most plan_batches' max_rows), and sessions sharing a drafter also share its
// weight reads in lockstep/grouped batches.  BatchCostModel estimates a batch's cost from
// the round and lookup timings calibrated at load; plan_batches() compares unconstrained First-Fit Decreasing packing against 1-batch joint width allocation
// maximizing proportional fairness — the geometric mean of every session's expected
// tokens per millisecond, (prod E_i)^(1/m) / T_total — which equals E/T for solo and
// homogeneous batches while preventing high-acceptance sessions from starving slower
// peers in heterogeneous batches.
//
// A lookup round takes the rows the other sessions' rounds leave.  Whether a session has
// one to take is its chooser's word (RoundChooser::candidates gives lookup rounds only
// where one is due); a session whose candidates hold lookup rounds and others is planned
// by the others first, the one batch without lookup rounds, then its lookup round stands
// in for its planned round where the batch's rows hold it beside the others' rounds as
// planned and the batch is the better one at its price with the host's turn
// (BatchCostModel::turn_ms: a session that looks its drafts up keeps one round in flight,
// so the next batch waits for this one to be read).  It never goes out in a batch of its
// own beside the batch.  (Where one batch holds the sessions' narrowest rounds, so for up
// to kBatchSessions sessions: else there is no one batch, and each session runs its
// preferred round, a lookup round among them.)
// (Not under fused PlanPrices, FLYX_USE_NEW_PLANNER: this placement prices the batch from
// the calibrated timings and picks no plan for it.  There a session with other rounds
// sends a lookup round only as its preferred round, where the preferred rounds share one
// batch and no joint plan scores better, or where there is no one batch; a session whose
// only batchable rounds are lookup rounds is planned by them.)
#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "core/plan/plan_prices.h"
#include "core/speculation/chooser.h"

namespace flyx {

// Calibrated cost of a shared batch: target_ms(total_rows) + extra_sessions + shared_draft_ms(items),
// or under FLYX_USE_NEW_PLANNER the attached fused_decode PlanPrices keyed on real RequestShape geometry.
class BatchCostModel {
 public:
  // Marginal fraction of a session's solo draft cost paid by additional sessions sharing the same drafter
  // in a batch: lockstep MTP and grouped DFlash2 read drafter weights and the 1-bit draft head once across
  // concurrent sessions, leaving per-session mixer/attention/table overhead beyond the widest member.
  static constexpr double kSharedDraftShare = 0.15;

  // Builds the cost model from the engine's calibrated round and lookup timings.
  void build(const std::vector<int>& widths, const std::vector<int>& drafters, const std::vector<double>& round_ms,
             const std::vector<int>& lookup_widths, const std::vector<double>& lookup_ms);
  bool ready() const { return !knots_.empty() || has_fused_plan_prices() || require_fused_plan_prices_; }

  void attach_fused_plan_prices(std::shared_ptr<const plan::PlanPrices> prices) {
    fused_prices_ = std::move(prices);
  }
  void clear_fused_plan_prices() { fused_prices_.reset(); }
  void set_require_fused_plan_prices(bool require) { require_fused_plan_prices_ = require; }
  bool require_fused_plan_prices() const noexcept { return require_fused_plan_prices_; }
  bool has_fused_plan_prices() const noexcept { return fused_prices_ && fused_prices_->valid; }
  const std::shared_ptr<const plan::PlanPrices>& fused_plan_prices() const noexcept { return fused_prices_; }

  // Target-only verification time (ms) for `rows` rows, piecewise-linearly interpolated from the calibrated plain
  // and lookup timings (rows past the widest one timed: on at the last two timings' slope).
  double target_ms(int rows) const;
  // Total shared-batch time (ms) for `n_sessions` sharing `rows` rows plus their `draft_ms`:
  // includes per-session mixer/state overhead beyond the single session already in target_ms().
  double batch_ms(int rows, int n_sessions, double draft_ms) const;
  // When fused_prices_ is attached or required (FLYX_USE_NEW_PLANNER), queries pick_offload_plan using
  // real per-request RequestShape geometry and outputs the picked OffloadPlan.
  // Returns < 0 with *refusal_out set on explicit refusal (zero clamping, zero fallback).
  double fused_batch_ms(std::span<const RoundCandidate* const> items, double draft_ms, plan::PickScratch& scratch,
                        plan::NoPlanReason* refusal_out = nullptr,
                        std::optional<plan::OffloadPlan>* picked_plan_out = nullptr) const;
  // Marginal drafting time (ms) of candidate `c` beyond target verification.
  double draft_ms(const RoundCandidate& c) const;
  // Total drafting time (ms) of a batch whose members may share drafters:
  // for each drafter d >= 0 present, max_d + kSharedDraftShare * (sum_d - max_d).
  double shared_draft_ms(const std::vector<const RoundCandidate*>& items) const;
  // The host's turn (ms): what the device waits from a round's end to the next round's launch where the next goes
  // out only once that round is read (none in flight behind it).  Measured by whoever launches the rounds (the
  // scheduler), 0 until then; a batch that holds a lookup round is priced with it.
  void set_turn(double ms) { turn_ms_ = ms > 0.0 ? ms : 0.0; }
  double turn_ms() const { return turn_ms_; }

 private:
  struct Knot {
    int rows = 1;
    double ms = 1.0;
  };
  std::vector<Knot> knots_;
  std::shared_ptr<const plan::PlanPrices> fused_prices_;
  bool require_fused_plan_prices_ = false;
  double turn_ms_ = 0.0;
};

struct ScheduledRound {
  size_t session = 0;  // index into the input `sessions` vector
  RoundChoice choice{};
};

struct ScheduledBatch {
  std::vector<ScheduledRound> items;
  std::optional<plan::OffloadPlan> picked_plan;  // set when priced via fused PlanPrices
};

// The sessions a batch holds at most: the sequences one launch_batch call takes, whatever rows the backend's rounds
// of several sequences take (a backend refuses a call of more).
inline constexpr int kBatchSessions = FLYX_MAX_ROWS;

// The rows a batch holds at most where the backend's rounds of several sessions take `backend_rows` rows in all
// (Engine::batch_rows: FLYX_MAX_ROWS to FLYX_MAX_WIDE_ROWS, a session's own round FLYX_MAX_ROWS at most): those, but
// FLYX_MAX_ROWS where `cost` prices batches by fused PlanPrices (FLYX_USE_NEW_PLANNER), which price no wider launch
// (plan::NoPlanReason::launch_too_wide).  plan_batches packs its batches to it, and whoever launches them tells each
// session's chooser the rows of it the other sessions leave (RoundChooser::commit's room) by the same limit.
int batch_row_limit(const BatchCostModel& cost, int backend_rows);

// Assigns each session in `sessions` one of its candidates and groups them into
// batches of at most batch_row_limit(cost, max_rows) total rows
// and kBatchSessions sessions: more sessions than that go out in several batches, each
// session at its preferred round.  Non-batchable sessions (tree rounds,
// relaxed acceptance) are isolated into solo batches so they never prevent other
// sessions from sharing a batch.  Preferred rounds that already share one batch are
// never trimmed: the plan may only give a session more rows than its preferred round
// (where fused PlanPrices refuse that batch, the joint plan they price stands in for it).
// A lookup round goes out in the rows the other sessions' rounds leave in the one batch,
// or not at all (the session then takes another of its candidates).  (The rows the others
// leave: only without fused PlanPrices, see above.)
std::vector<ScheduledBatch> plan_batches(const BatchCostModel& cost,
                                         const std::vector<std::vector<RoundCandidate>>& sessions,
                                         int max_rows = FLYX_MAX_ROWS, plan::PickScratch* scratch = nullptr,
                                         plan::NoPlanReason* refusal_out = nullptr);

}  // namespace flyx
