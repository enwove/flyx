// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// UnifiedExecutionLoop: the single execution loop for every model and every request phase.
//
// Every step — whether 32K prefill, 128K chunked prefill, 64K+32K continuation prefill, 1-token decode, or
// 1+k speculative verification — executes the exact same 4-stage pipeline:
//
//   bound_model = model.bind_session(session)
//   while (!work.done()) {
//     1. state     = snapshot_state(bound_model)
//     2. plan      = planner.plan(bound_model, state, speeds, work)   // unified 2D offload, default return decode layout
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

#include "core/exec/decode_cadence.h"
#include "core/exec/plan_allocator.h"
#include "core/interfaces/model.h"
#include "core/plan/expert_heat.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/unified_planner.h"
#include "flyx/backend_abi.h"

namespace flyx::exec {

// Cumulative since the last ingest. A different session mix or placement starts a new observation.
struct DecodeRoutes {
  plan::RouterHits hits;
  int rounds = 0;
  uint64_t generation_epoch = 0, layout_epoch = 0;
  double validated_ms = 0.0;  // savings through this cutoff, discarded with its counters

  plan::RouterHits since(const DecodeRoutes& prefix) const;
};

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
  bool reusable_tree_manifest = false;
};

// The single producer of a RuntimeStateSnapshot: the engine-owned facts (ctx.snapshot_state: budgets, masks, session
// keys) plus every allocator-owned field (PlanAllocator::fill_snapshot), each written once.
plan::RuntimeStateSnapshot snapshot_runtime_state(const LoopContext& ctx, const plan::WorkBatch& work);

// Diagnostic constraints apply only to this solve. An empty preview uses the production search.
struct PrefillPreview {
  int max_sub_rows = 0;
  std::vector<plan::HandPlanShape> candidates;
  std::vector<plan::ShapeCandidateSummary> evaluated_shapes;
};

struct PreparedStep {
  bool ok = false;
  // Why it failed: rejected (planner found no plan, or the allocator refused before touching the backend) or
  // backend_unknown (set_resource_plan failed: never retried automatically).
  PrepareFailure failure = PrepareFailure::none;
  std::string error;
  plan::UnifiedPlan plan;
  PreparedExecution allocated;
  // work.prefill_passes: the split of `plan` the prompt's passes follow (set before binding, also when the bind was
  // refused).  Its first pass is the one bound: narrower than the plan's pass, alone (project_prefill_pass).
  std::optional<plan::PrefillPassSplit> passes;
  plan::HandPlanShape bound_shape;  // the shape handed to the allocator: plan.shape, or the narrowed first pass's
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
  // A prompt's work (work.prefill_passes) binds the real first pass of the solve's split, checked whole before
  // anything binds; `read_limits` is called at most once, before the solve and only where a split may need seq_limits,
  // and the solve and the bind both use what it returned (work.prefill_passes->limits); never on a decode round.
  // A preview stops after checking the split, before any allocator publication or execution.
  PreparedStep prepare_step(const plan::WorkBatch& work, const plan::PrefillPassLimitsReader& read_limits = {},
                            PrefillPreview* preview = nullptr);

  // Bind an existing solve without copying its key sets or step lists.
  PreparedExecution prepare_decode_launch(const plan::WorkBatch& work);
  PreparedExecution prepare_prefill_pass(const plan::WorkBatch& work, const plan::UnifiedPlan& solved,
                                         const plan::PrefillPass& pass);

  // Observe only actual expert swaps in this request, never a prefill return or a KV bucket change.
  void observe_rebalance(double transfer_ms, const PreparedStep& step);

  // Rank on the prefix and price on later routes. Neither sample mutates the planner cache or residency.
  plan::RebalanceEval evaluate_mid_decode_rebalance(const plan::WorkBatch& work, const DecodeRoutes& prefix,
                                                    const DecodeRoutes& current, double remaining_rounds_cap) const;

  // Stage 5 of the unified loop: push observed ExecutionMetrics asynchronously (rate-limited on decode rounds).
  // A decode round counts as one round here and is pushed only if sample_decode_round grants it.  A caller that asks
  // first (to skip building metrics for an unsampled round) pushes with push_decode_sample instead, never both.
  void observe_step(const plan::ExecutionMetrics& metrics);

  // Whether this decode round is a calibration sample, decided before any work is spent building its metrics.  At most
  // one round in max(kMinDecodeSampleInterval, the event-overhead stride) is, counted across every request the
  // feedback queue serves (SpeedFeedbackQueue::claim_decode_sample); never a request's first round.
  static constexpr uint64_t kMinDecodeSampleInterval = 100;  // <= 1% of decode rounds
  bool sample_decode_round(double round_ms);
  // Pushes the round sample_decode_round just granted (once); anything else is dropped, so a refused or
  // already-pushed claim never carries into another round.
  void push_decode_sample(const plan::ExecutionMetrics& metrics);

  // Execute one full iteration (prepare_step -> execute -> observe_step).
  StepExecutionResult run_step(const plan::WorkBatch& work, const ExecutePreparedStepFn& execute_fn,
                               PreparedStep* out_prepared = nullptr);

  // The canonical unified while(!done) execution loop:
  //   while (!done) { plan -> prepare -> execute -> observe_async -> advance }
  bool run_while_not_done(plan::WorkBatch initial_work, const ExecutePreparedStepFn& execute_fn,
                          const AdvanceWorkBatchFn& advance_fn, std::string* err = nullptr);

  uint64_t steps_planned() const { return steps_planned_; }
  uint64_t steady_fast_path_hits() const { return steady_fast_path_hits_; }
  uint64_t borrowed_decode_launches() const { return borrowed_decode_launches_; }
  uint64_t metrics_ingested() const { return metrics_ingested_; }

 private:
  PreparedStep prepare(const plan::WorkBatch& work, const plan::PrefillPassLimitsReader& read_limits,
                       PrefillPreview* preview, bool launch_only);
  LoopContext ctx_;
  interfaces::BoundModelTree bound_model_;
  DecodeCadenceController decode_cadence_;
  double publish_overhead_ms_ = 0.0;
  int observed_swaps_ = 0;
  uint64_t decode_round_counter_ = 0;  // this request's decode rounds (the sampling interval counts across requests)
  bool decode_sample_open_ = false;  // sample_decode_round granted the current round; push_decode_sample not yet called
  uint64_t steps_planned_ = 0;
  uint64_t steady_fast_path_hits_ = 0;
  uint64_t borrowed_decode_launches_ = 0;
  uint64_t metrics_ingested_ = 0;
};

}  // namespace flyx::exec
