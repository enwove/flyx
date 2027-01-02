// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Whether a decode layout's experts are still the ones its rounds route to, and what moving to those that are costs.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "core/plan/plan_request.h"

namespace flyx::plan {

// The routes a layout's decode rounds counted.  Cumulative since the last ingest.  A different session mix or placement
// starts a new observation.
struct DecodeRoutes {
  RouterHits hits;
  int rounds = 0;
  uint64_t generation_epoch = 0, layout_epoch = 0;
  double validated_ms = 0.0;  // savings through this cutoff, discarded with its counters

  RouterHits since(const DecodeRoutes& prefix) const;
};

// Price a proposed exchange on routes observed after choosing its experts.
struct RebalanceEval {
  int added_experts = 0;
  int evicted_experts = 0;
  uint64_t added_bytes = 0;
  uint64_t evicted_bytes = 0;
  double transfer_ms = 0.0;         // modeled transfers and mappings for this particular exchange
  double swap_cost_ms = 0.0;        // full cost including plan, bind and graph recapture
  double validated_ms = 0.0;        // cumulative savings on disjoint observations since the last swap
  double saving_per_round_ms = 0.0; // estimated cold-expert ms saved per round on held-out routes
  double cur_hit_rate = 0.0;
  double new_hit_rate = 0.0;
  bool worth_swapping = false;
};

// evaluate_mid_decode_rebalance's bars.  A move is worth making where it brings in kRebalanceLeastExperts experts or
// more, saves more than kRebalanceLeastSavingMs ms a round and, where the rounds left are bounded, saves over them
// kRebalanceRoundsLeftMoves times what it costs.
inline constexpr int kRebalanceLeastExperts = 8;
inline constexpr double kRebalanceLeastSavingMs = 0.05;
inline constexpr double kRebalanceRoundsLeftMoves = 1.5;

RebalanceEval evaluate_mid_decode_rebalance(
    const std::vector<LayerResidency2D>& cur_layers, const UnifiedPlan& cand_plan,
    const RouterHits& held_out, const HardwareSpeeds& speeds, const KeySet& pageable_keys,
    int64_t active_ctx,
    const EstimateWorkForStepFn& estimate_step_work, double elapsed_rounds, double remaining_rounds_cap,
    double publish_overhead_ms = 0.0, double previous_savings_ms = 0.0,
    // Physical layers whose rounds bring in the experts they route to (a live expert cache): not priced.
    const std::vector<int>& cache_layers = {});

// The mid-decode heat check of a reply decoding alone, in its tokens: the first after kFirstHeatCheckTokens, each next
// kHeatCheckSpacingFifths fifths of the tokens so far later, kHeatCheckLeastTokens to kHeatCheckMostTokens; none with
// fewer than kLeastRebalanceTokens of its limit left.
inline constexpr int kFirstHeatCheckTokens = 96;
inline constexpr int kHeatCheckSpacingFifths = 2;
inline constexpr int kHeatCheckLeastTokens = 64, kHeatCheckMostTokens = 256;
inline constexpr int kLeastRebalanceTokens = 64;
// The tokens the check after one at `emitted` tokens waits for.
int next_heat_check_tokens(int emitted);
// Whether a reply of at most `max_new` tokens (<= 0: no limit) has enough left at `emitted` for a move to pay.
bool rebalance_may_pay(int64_t max_new, int64_t emitted);
// The most rounds it has left, at the tokens a round its `rounds` gave so far (one at least); 0: no limit.
double rebalance_rounds_left(int64_t max_new, int64_t emitted, int rounds);
// A reply's own: the routes its last check read, the transfer a move it chose was priced at until the move's publish is
// observed, and the tokens its next check waits for.  A bind clears the routes and the transfer.  A replan clears the
// routes, and the transfer where the routes' epochs no longer hold; otherwise the publish is observed against the
// transfer, which is then cleared.  Neither moves the next check's tokens.
struct HeatCheckLedger {
  DecodeRoutes routes;
  std::optional<double> pending_transfer_ms;
  int next_check_tokens = kFirstHeatCheckTokens;
};
// A reply at a round's end.
struct HeatCheckAt {
  int emitted = 0, max_new = 0, rounds = 0;  // max_new <= 0: no limit
  bool batched = false, replan_due = false;
};
// What a check reads of the bound decode layout, gathered by its caller under the resource plan lock before the routes
// are sampled (sampling writes none of it).  The callables read, build or sample; none weighs.
struct HeatCheckSource {
  bool cache_takes_every_miss = false;  // every layer short of experts has a live expert cache
  bool keeps_every_expert = false;      // every expert is on the device
  bool decode_bound = false;            // a decode layout is bound; false: nothing below is given but sample_routes
  const HardwareSpeeds* speeds = nullptr;
  const ExpertHeatTable* heat = nullptr;
  std::vector<int> cache_layers;     // the physical layers with a live expert cache
  double publish_overhead_ms = 0.0;  // what a publish costs past its copies, as measured
  EstimateWorkForStepFn estimate_step_work;
  int64_t post_ctx = 0;                                   // the decode round's context after it
  std::function<DecodeRoutes(int rounds)> sample_routes;  // the routes after `rounds` rounds ({}: none read)
  std::function<PlanRequest()> request;                   // the decode round's request, its runtime state in it
};
// A check's choice, with what its log line prints.
struct HeatCheckChoice {
  RebalanceEval eval;           // {}: stopped before a move was quoted
  double elapsed_rounds = 0.0;  // the rounds the routes priced on span
  double rounds_left = 0.0;     // rebalance_rounds_left
};

// Decode layout `plan` against the layout of the same expert counts a layer whose experts are those `heat` ranks first,
// priced on the heat's own shares (evaluate_mid_decode_rebalance): saving_per_round_ms is what a round on `plan` costs
// more, swap_cost_ms what moving to that layout costs.  The layers `plan` gives the expert cache
// (UnifiedPlan::expert_cache_layers) are not priced: their rounds bring in the experts they route to.
RebalanceEval heat_layout_gap(const UnifiedPlan& plan, const ExpertHeatTable& heat, const HardwareSpeeds& speeds,
                              const KeySet& pageable_keys, int64_t active_ctx,
                              const EstimateWorkForStepFn& estimate_step_work, double publish_overhead_ms);

// A decode layout kept for a heat that moved past the one it was solved for (UnifiedPlanner::keep_decode_layout), and
// what keeping it costs: each round on it pays rate_ms against the layout of the heat as it now is (heat_layout_gap,
// past the layout's own heat_gap_ms), and that layout would cost swap_ms to move to.  Rent at an earlier rate is in
// paid_ms.  A ski rental across prompts: the layout is kept while the rent stays below one move, then the next prompt
// solves and publishes its own layout and the decode layout of the heat after it.
struct KeptDecodeRent {
  uint64_t layout_hash = 0;  // 0: no layout kept
  double rate_ms = 0.0;
  double swap_ms = 0.0;
  double paid_ms = 0.0;
  uint64_t rounds = 0;  // rounds on it at rate_ms
  double owed_ms() const { return paid_ms + rate_ms * double(rounds); }
  bool due() const { return layout_hash != 0 && swap_ms > 0.0 && owed_ms() >= swap_ms; }
};

}  // namespace flyx::plan
