// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// OffloadPlanner (2D offload, Sections 2, 3, 5, 13):
// Single entry point `pick_offload_plan(facts, state, key, split, scratch) -> PickedPlan`.
// Generates candidate layouts via LayoutGenerator (Executable + Optimal),
// builds & caches PlanPrices internally keyed by PlanFacts + PlanState versions,
// prices both via PlanPrices::pick_offload_plan (Plain seam default, Compiled
// switchable), and allocates zero heap memory on steady-state calls.
//
// Pure plain data in and out: zero backend calls, zero clocks.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/plan/layout_generator.h"
#include "core/plan/plan_facts.h"
#include "core/plan/plan_prices.h"
#include "core/plan/split_passes.h"
#include "core/plan/work_key.h"

namespace flyx::plan {

std::optional<PlanPrices> build_request_prefill_prices(const PlanPrices& base, const PlanFacts& facts,
                                                       const OffloadPlan& opened, int64_t device_room,
                                                       const WorkKey& key, const SplitInput& split,
                                                       SessionKvState session_kv);
void trace_optimal_prefill_loans(const PlanPrices& base, const PlanFacts& facts, const OffloadPlan& opened,
                                int64_t device_room, const WorkKey& key, const SplitInput& split,
                                SessionKvState session_kv, PickScratch& scratch);

struct OffloadPlannerOptions {
  bool plain_mode = true;          // Step 3 Plain seam first; false uses compiled PlanPrices
  bool compile_hot_decode = true;  // Compile hot decode profiles when plain_mode is true
  bool collect_trace = true;
  bool operator==(const OffloadPlannerOptions&) const = default;
};

class OffloadPlanner {
 public:
  using Options = OffloadPlannerOptions;

  static const char* implementation_name();

  OffloadPlanner();
  explicit OffloadPlanner(Options options);
  ~OffloadPlanner();
  OffloadPlanner(const OffloadPlanner&) = delete;
  OffloadPlanner& operator=(const OffloadPlanner&) = delete;
  OffloadPlanner(OffloadPlanner&&) noexcept;
  OffloadPlanner& operator=(OffloadPlanner&&) noexcept;

  // Initializes caller scratch to the maximum candidate/layer counts for `facts`
  // so steady-state pick_offload_plan performs zero heap allocations.
  static void init_scratch(const PlanFacts& facts, PickScratch& scratch);

  // Main Section 2 / Section 13 entry point.
  // Rebuilds internal PlanPrices cache automatically when any version in
  // `facts` or `state` changes, invisible to the caller.
  PickedPlan pick_offload_plan(const PlanFacts& facts, const PlanState& state, const WorkKey& key,
                               const SplitInput& split, PickScratch& scratch) const;

  // Uncached exact reference solve (Section 2 invariant: cache must give the
  // exact same answer as solving from scratch).
  static PickedPlan solve_from_scratch(const PlanFacts& facts, const PlanState& state, const WorkKey& key,
                                       const SplitInput& split, PickScratch& scratch,
                                       std::string* refusal_detail = nullptr,
                                       Options options = Options{});

  // Clears internal versioned cache (for tests / explicit invalidation).
  void invalidate_cache() noexcept;

  // Number of internal versioned cache rebuilds observed (for test inspection).
  uint64_t cache_builds() const noexcept;

  // Last refusal/missing-scope detail recorded if pick_offload_plan returned no_plan.
  const std::string& last_missing_detail() const noexcept;

  const Options& options() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace flyx::plan
