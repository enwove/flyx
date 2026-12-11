// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// UnifiedExecutionLoop: the single execution loop for every model and every request phase.
//
// Every step — whether 32K prefill, 128K chunked prefill, 64K+32K continuation prefill, 1-token decode, or
// 1+k speculative verification — executes the exact same 4-stage pipeline:
//
//   bound_model = model.bind_session(session)
//   while (!work.done()) {
//     1. state     = snapshot_state(bound_model)
//     2. plan      = planner.plan(bound_model, state, speeds, work)   // unified 2D offload, default return R_home
//     3. exec_plan = allocator.prepare(bound_model, plan, state)      // resident diff + walk/StreamArena cache / Graph
//     4. result    = execute_step(exec_plan, bound_model, work)       // 3-timeline async StepExecutor / CUDA Graph
//     5. speeds.ingest_async(result.metrics)                          // low-cadence async feedback (<=1% overhead)
//     6. work      = advance(result)
//   }
//
// Generation (core/exec/generation.cpp) delegates both wide prompt passes and narrow decode/speculative rounds to
// UnifiedExecutionLoop so CLI, bench, HTTP server, C API, and golden tests all execute one unified path.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "core/exec/measurement_sink.h"
#include "core/exec/plan_allocator.h"
#include "core/interfaces/model.h"
#include "core/plan/expert_heat.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/unified_planner.h"
#include "flyx/backend_abi.h"

namespace flyx::exec {

struct LoopContext {
  const flyx_backend_api* api = nullptr;
  flyx_bmodel* bmodel = nullptr;
  const interfaces::Model* model = nullptr;
  plan::UnifiedPlanner* planner = nullptr;
  PlanAllocator* allocator = nullptr;
  plan::HardwareSpeeds* speeds = nullptr;
  plan::SpeedFeedbackQueue* feedback_queue = nullptr;
  const plan::ExpertHeatTable* expert_heat = nullptr;

  // Callbacks supplied by Engine so UnifiedExecutionLoop stays decoupled from Engine internals.
  std::function<plan::RuntimeStateSnapshot(const plan::WorkBatch&)> snapshot_state;
  std::function<std::optional<plan::PrefillBudgets>(const plan::HandPlanShape&)> budget_for_shape;
  // Optional manifest builder override (e.g. applies backend-probed packed weight sizes from ABI 109).
  std::function<interfaces::ResourceManifest(const interfaces::ManifestRequest&)> build_manifest;
  // Exact per-step work model callback (derived from ExactStepWorkModel) injected into UnifiedPlanner.
  plan::EstimateWorkForStepFn estimate_step_work;
  const plan::HandPlan* hand_plan_override = nullptr;
  std::string model_name;
};

struct PreparedStep {
  bool ok = false;
  std::string error;
  plan::UnifiedPlan plan;
  PreparedExecution allocated;
  double plan_ms = 0.0;
  double allocate_ms = 0.0;
};

struct StepExecutionResult {
  bool ok = false;
  bool done = false;
  std::string error;
  plan::ExecutionMetrics metrics;
};

// Callback executing one prepared step against the backend (prefill pass or decode/speculative round).
using ExecutePreparedStepFn = std::function<StepExecutionResult(const PreparedStep&, const plan::WorkBatch&)>;
// Callback advancing WorkBatch to the next step (e.g. prompt -> next chunk -> decode round -> done).
using AdvanceWorkBatchFn = std::function<bool(const StepExecutionResult&, plan::WorkBatch*)>;

class UnifiedExecutionLoop {
 public:
  UnifiedExecutionLoop() = default;

  // Bind this loop instance to an immutable ModelTree + per-session SessionBinding (zero copy).
  void bind(const LoopContext& ctx, const interfaces::SessionBinding& session);

  bool bound() const { return ctx_.model != nullptr && ctx_.planner != nullptr && ctx_.allocator != nullptr; }
  const LoopContext& context() const { return ctx_; }
  const interfaces::BoundModelTree& bound_model() const { return bound_model_; }
  interfaces::SessionBinding& mutable_session_binding() { return bound_model_.session; }

  // Stages 1-3 of the unified loop for one WorkBatch:
  //   1. Drain pending async speed feedback + snapshot live RuntimeState
  //   2. plan      = planner.plan(bound_model, state, speeds, work)
  //   3. exec_plan = allocator.prepare(bound_model, plan, state)
  PreparedStep prepare_step(const plan::WorkBatch& work);

  // Stage 3 only: reuse a previously solved UnifiedPlan (e.g. subsequent chunks of an already-planned multi-pass
  // prefill), compiling walk/StreamArena for `work`'s exact chunk width and `pos_begin` without re-solving shapes.
  PreparedStep prepare_with_plan(const plan::WorkBatch& work, const plan::UnifiedPlan& fixed_plan);

  // Read-only competitive Ski-Rental evaluation for mid-decode expert rebalancing under a preview ExpertHeatTable.
  // Never mutates planner caches, allocator active state, or backend residency.
  plan::RebalanceEval evaluate_mid_decode_rebalance(const plan::WorkBatch& work,
                                                    const plan::ExpertHeatTable& preview_heat,
                                                    double elapsed_rounds, double remaining_rounds_cap) const;

  // Stage 5 of the unified loop: push observed ExecutionMetrics asynchronously (rate-limited on decode rounds).
  void observe_step(const plan::ExecutionMetrics& metrics);

  // Execute one full iteration (prepare_step -> execute -> observe_step).
  StepExecutionResult run_step(const plan::WorkBatch& work, const ExecutePreparedStepFn& execute_fn,
                               PreparedStep* out_prepared = nullptr);

  // The canonical unified while(!done) execution loop:
  //   while (!done) { plan -> prepare -> execute -> observe_async -> advance }
  bool run_while_not_done(plan::WorkBatch initial_work, const ExecutePreparedStepFn& execute_fn,
                          const AdvanceWorkBatchFn& advance_fn, std::string* err = nullptr);

  uint64_t steps_planned() const { return steps_planned_; }
  uint64_t steady_fast_path_hits() const { return steady_fast_path_hits_; }
  uint64_t metrics_ingested() const { return metrics_ingested_; }

 private:
  LoopContext ctx_;
  interfaces::BoundModelTree bound_model_;
  DecodeCadenceController decode_cadence_;
  uint64_t decode_round_counter_ = 0;
  uint64_t steps_planned_ = 0;
  uint64_t steady_fast_path_hits_ = 0;
  uint64_t metrics_ingested_ = 0;
};

}  // namespace flyx::exec
