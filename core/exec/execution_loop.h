// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// UnifiedExecutionLoop: the step preparation every request phase goes through, for every model.
//
// A request (Generation, core/exec/generation.cpp) binds one loop to its session and drives it step by step:
//
//   bind(ctx, session)                          ModelTree::bind_session: the session's binding, zero copy
//   prefill:  prepare_step(prompt work)         solve the remaining prompt once, bind its first pass
//             prepare_prefill_pass(pass)        bind each later pass of that solve (no solve)
//             -> backend prefill_ex             Generation executes the pass
//   decode:   prepare_step(1-row decode work)   the decode home at the live position (after the prompt, at a K/V
//                                               bucket crossing, after a mid-decode rebalance, and for each member
//                                               of a Scheduler batch before launch_batch)
//             prepare_decode_launch(work)       a round launched alone: the steady home borrowed in O(1), else bound
//             -> backend launch / launch_batch
//   observe:  observe_step / sample_decode_round + push_decode_sample   async speed feedback
//
// Each prepare is the same pipeline: snapshot the runtime state, plan = planner.plan(bound model, state, speeds,
// work), allocator.prepare(plan) (resident diff, cached walk/StreamArena, the backend publish only on change).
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
#include "core/plan/prompt_touch.h"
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

// What a decode layout's publish costs past the transfers it was priced for (plan, bind, the backend's mappings): the
// first swap's solve until a swap has run, then the mean residual of the swaps run.  Each request's loop binds anew,
// so the engine keeps it for every request after the swaps that measured it.
struct PublishOverhead {
  double ms = 0.0;
  int observed_swaps = 0;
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
  // Required: what a publish costs past its copies (the engine's, kept across requests), and the measured share of
  // experts a prompt pass touches, which build_manifest prices prompt manifests with (its version:
  // PlanRequest::manifest_revision).
  PublishOverhead* publish_overhead = nullptr;
  const plan::PromptTouchTable* prompt_touch = nullptr;

  // Callbacks supplied by Engine so UnifiedExecutionLoop stays decoupled from Engine internals.
  std::function<plan::RuntimeStateSnapshot(const plan::WorkBatch&)> snapshot_state;
  std::function<std::optional<plan::PrefillBudgets>(const plan::HandPlanShape&)> budget_for_shape;
  // Optional O(1) epoch of engine-owned decode snapshot inputs (steady_decode_budgets_, session reservations/count,
  // generation epoch). Non-zero and unchanged lets steady decode launches reuse the last verified lightweight decode
  // snapshot without calling snapshot_state() (avoiding kv_pool_usage() and ledger locks). Unset or 0 disables snapshot
  // reuse so dynamic callers always query snapshot_state().
  std::function<uint64_t()> decode_state_epoch;
  // Optional per-solve budget scope toggle for prefill prepare_step(): called with true before snapshot_state +
  // UnifiedPlanner::plan() and false on exit so Engine captures shape-independent OS/driver memory queries once.
  std::function<void(bool)> set_prefill_budget_scope;
  // Optional manifest builder override (e.g. applies backend-probed packed weight sizes from ABI 109).
  std::function<interfaces::ResourceManifest(const interfaces::ManifestRequest&)> build_manifest;
  // build_manifest's manifest where it needs no backend call (AllocateRequest::build_manifest_ahead); unset beside a
  // build_manifest: nothing is compiled ahead.
  std::function<std::optional<interfaces::ResourceManifest>(const interfaces::ManifestRequest&)> build_manifest_ahead;
  // Exact per-step work model callback (derived from ExactStepWorkModel) injected into UnifiedPlanner.
  plan::EstimateWorkForStepFn estimate_step_work;
  const plan::HandPlan* hand_plan_override = nullptr;
  std::string model_name;
  std::vector<plan::DenseCpuFit> dense_cpu_fits;
  bool reusable_tree_manifest = false;
};

// The single producer of a RuntimeStateSnapshot: the engine-owned facts (ctx.snapshot_state: budgets, masks, session
// keys) plus every allocator-owned field (PlanAllocator::fill_snapshot), each written once.
plan::RuntimeStateSnapshot snapshot_runtime_state(const LoopContext& ctx, const plan::WorkBatch& work);

// The single producer of a PlanRequest: the context's prices, expert heat, CPU paths and callbacks, the work, and the
// bound session (null: none), whose K/V geometry sizes every manifest.  A hand plan overrides prompt passes alone.
// `state` is left empty: the caller's (snapshot_runtime_state's as a rule), like anything one solve alone asks for.
plan::PlanRequest make_plan_request(const LoopContext& ctx, const interfaces::BoundModelTree* bound_model,
                                    const plan::WorkBatch& work);

// Diagnostic constraints apply only to this solve. An empty preview uses the production search.
struct PrefillPreview {
  int max_sub_rows = 0;
  int quote_threads = 0;  // PlanRequest::quote_threads for this solve (0: the engine's, the CPU pools')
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
  // refused).  Its first pass is the one bound: narrower than the plan's pass, alone (prefill_pass_shape).
  std::optional<plan::PrefillPassSplit> passes;
  plan::HandPlanShape bound_shape;  // the shape handed to the allocator: plan.shape, or the narrowed first pass's
  double plan_ms = 0.0;
  double allocate_ms = 0.0;
};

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
  //   1. Drain pending async speed feedback (a decode round: bounded, version held) + snapshot live RuntimeState
  //   2. plan      = planner.plan(bound_model, state, speeds, work)
  //   3. exec_plan = allocator.prepare(bound_model, plan, state)
  // A prompt's work (work.prefill_passes) binds the real first pass of the solve's split, checked whole before
  // anything binds; `read_limits` is called at most once, before the solve and only where a split may need seq_limits,
  // and the solve and the bind both use what it returned (work.prefill_passes->limits); never on a decode round.
  // A preview stops after checking the split, before any allocator publication or execution.
  PreparedStep prepare_step(const plan::WorkBatch& work, const plan::PrefillPassLimitsReader& read_limits = {},
                            PrefillPreview* preview = nullptr);

  // The planner's request for `work` on the bound session with the runtime state as it is now: what a solve of a decode
  // layout other than the active one starts from (Engine::weigh_decode_layouts).
  plan::PlanRequest plan_request(const plan::WorkBatch& work) const;

  // Bind an existing solve without copying its key sets or step lists.
  PreparedExecution prepare_decode_launch(const plan::WorkBatch& work);
  // Zero-publish steady-decode fast path (no full UnifiedPlan copy, no snapshot_state when decode_state_epoch
  // matches). Returns ok && already_active when the bound session's active decode home is still valid and active;
  // returns std::nullopt with no publication side effects when a full prepare_step / re-publish is needed.
  std::optional<PreparedExecution> try_steady_decode_launch(const plan::WorkBatch& work);
  // Whether a prompt of `work`'s rows (its whole remainder, one pass) runs on the bound decode layout as it is, with
  // nothing solved (UnifiedPlanner::bound_decode_pass): its pass then runs under the published plan.  With `first_round`
  // (the decode round after the prompt), a session the layout was not walked for joins it first
  // (UnifiedPlanner::join_bound_decode): the layout walked for its objects, every weight where it is, published as
  // that round's decode home where its walk is not bound already (prompt_join_ms, bound_layout_joins).
  bool prompt_on_bound_decode(const plan::WorkBatch& work, const plan::WorkBatch* first_round = nullptr);
  // What prompt_on_bound_decode asks before the planner, from the allocator alone (no state snapshot): a prompt's
  // work, its session's decode layout bound and active.
  bool decode_layout_bound(const plan::WorkBatch& work) const;
  // The same for a session that would join it: a prompt's work and a decode layout bound, whichever sessions it serves.
  bool decode_layout_published(const plan::WorkBatch& work) const;
  // The last prompt_on_bound_decode: the publish that joined its session to the layout, in ms; negative where nothing
  // was published.  bound_layout_joins counts those publishes.
  double prompt_join_ms() const { return prompt_join_ms_; }
  uint64_t bound_layout_joins() const { return bound_layout_joins_; }
  // The decode home after a prompt that ran on the bound decode layout: that layout, where it still serves the decode
  // work (UnifiedPlanner::bound_decode: heat and prices not asked), through the allocator's fast path; kept as the
  // layout of the heat and prices the prompt left (UnifiedPlanner::keep_decode_layout), so the rounds after it take
  // the steady fast path.  std::nullopt with nothing published where it does not (a full prepare_step then).
  std::optional<PreparedExecution> try_bound_decode_launch(const plan::WorkBatch& work);
  // `split`: the solve's, `pass` one of its passes; its passes of the split's width share binds (PlanAllocator).
  PreparedExecution prepare_prefill_pass(const plan::WorkBatch& work, const plan::UnifiedPlan& solved,
                                         const plan::PrefillPass& pass, const plan::PrefillPassSplit& split);
  // While the pass before it runs, compiles what prepare_prefill_pass of the same arguments would compile
  // (PlanAllocator::compile_ahead); nothing else here is called before the CompilingAhead it returns goes.
  PlanAllocator::CompilingAhead compile_prefill_pass_ahead(const plan::WorkBatch& work,
                                                           const plan::UnifiedPlan& solved,
                                                           const plan::PrefillPass& pass,
                                                           const plan::PrefillPassSplit& split);

  // Observe only actual expert swaps, never a prefill return or a KV bucket change.
  void observe_rebalance(double transfer_ms, const PreparedStep& step);

  // Rank on the prefix and price on later routes. Neither sample mutates the planner cache or residency.
  plan::RebalanceEval evaluate_mid_decode_rebalance(const plan::WorkBatch& work, const DecodeRoutes& prefix,
                                                    const DecodeRoutes& current, double remaining_rounds_cap) const;
  // Whether the bound decode plan leaves experts off the device only in layers with a live expert cache, whose rounds
  // bring in the experts they route to: a rebalance has nothing to move, and its routes nothing to tell.
  bool expert_cache_takes_every_miss() const;

  // Stage 5 of the unified loop: push observed ExecutionMetrics asynchronously (rate-limited on decode rounds).
  // A decode round counts as one round here and is pushed only if sample_decode_round grants it.  A caller that asks
  // first (to skip building metrics for an unsampled round) pushes with push_decode_sample instead, never both.
  void observe_step(const plan::ExecutionMetrics& metrics);

  // Whether this decode round is a calibration sample, decided before any work is spent building its metrics.  At most
  // one round in max(kMinDecodeSampleInterval, the event-overhead stride) is, counted across every request the
  // feedback queue serves (SpeedFeedbackQueue::claim_decode_sample); never a request's first round.
  static constexpr uint64_t kMinDecodeSampleInterval = 100;  // <= 1% of decode rounds
  // The most queued samples one decode round's prepare ingests (after a sampled round's push): a bounded, in-place
  // refinement that never bumps HardwareSpeeds::version mid-decode (prepare's stage 0).
  static constexpr size_t kMaxDecodeDrain = 4;
  bool sample_decode_round(double round_ms);
  // Pushes the round sample_decode_round just granted (once); anything else is dropped, so a refused or
  // already-pushed claim never carries into another round.
  void push_decode_sample(const plan::ExecutionMetrics& metrics);

  // Bring the allocator's facts up to what decode rounds left on the device (PlanAllocator::exchange_residents); waits
  // for the rounds.  Returns whether any changed; a failed expert_cache_moves forgets the bound state
  // (PlanAllocator::invalidate), a change too.  It reads kExpertMovesRead moves a call of expert_cache_moves and calls
  // again while more are left.
  static constexpr size_t kExpertMovesRead = 256;
  bool learn_expert_moves();
  // Stage 0 of every prepare: queued feedback into HardwareSpeeds.  Before a wide pass: everything, committing any
  // version bump.  On a decode round: only after this loop pushed a sampled round (<= 1% of rounds; the others pay one
  // flag test), at most kMaxDecodeDrain samples, with the version bump held: the rates refine in place, but neither
  // the version nor a rate the decode layout key reads live moves, so the steady home is still the cached one (no
  // solve, no publish, its graphs kept).  The held drift commits at the next wide pass's drain; a mid-decode rebalance
  // prices with the refined rates and replans only if it chooses to.  Returns the samples that moved a rate.
  size_t drain_feedback(bool decode_round);
  // The reply is over: its samples go in as on a decode round, not with the next prompt's first prepare, which comes
  // after what is decided for that prompt by the measured rates (whether another conversation's checkpoint is worth
  // copying to its session: snapshot_worth.h).
  void reply_ended();

  uint64_t steps_planned() const { return steps_planned_; }
  uint64_t steady_fast_path_hits() const { return steady_fast_path_hits_; }
  uint64_t borrowed_decode_launches() const { return borrowed_decode_launches_; }
  uint64_t metrics_ingested() const { return metrics_ingested_; }

 private:
  // What the engine's state for a decode round follows from (snapshot_state): its epoch, what the allocator published,
  // and how far the work's session may grow.  The same as at the last round read: that round's state is still the live
  // one.  (Which layout serves the round is the planner's to say from the rest: UnifiedPlanner::active_decode.)
  struct SteadyKey {
    uint64_t state_epoch = 0, allocator_epoch = 0, inputs_version = 0, session_id = 0;
    int64_t bucket_end = 0, max_ctx = 0;
    bool operator==(const SteadyKey&) const = default;
  };
  struct SteadyDecode {
    SteadyKey key;
    plan::RuntimeStateSnapshot state;  // snapshot_state's, without the allocator's sets (fill_snapshot)
  };
  std::optional<SteadyKey> steady_key(const plan::WorkBatch& work) const;
  void keep_steady_state(const plan::WorkBatch& work, plan::RuntimeStateSnapshot state);

  // The active decode layout as a round of `request.work` finds it; `layout` null: it is not the round's.
  struct ActiveDecode {
    plan::PlanRequest request;
    std::shared_ptr<const plan::UnifiedPlan> layout;
    bool state_read = false;  // `request.state` is the live one, read for this round
  };
  ActiveDecode active_decode(const plan::WorkBatch& work);
  void read_state(ActiveDecode* a) const;
  // `layout`, already bound, serves `work`: nothing is published.  False: it is bound no more.
  bool borrow(const plan::UnifiedPlan& layout, const plan::WorkBatch& work, const plan::RuntimeStateSnapshot& state,
              PreparedExecution* out);
  bool launch_active(ActiveDecode* a, PreparedExecution* out);

  // What bound_decode reads of `work`: the live state, the bound layout's identity for the work's session.
  plan::PlanRequest bound_request(const plan::WorkBatch& work);
  // The start of every prepare: the binding at the work's position and flags, the queued speeds taken in.
  void begin_step(const plan::WorkBatch& work);
  // prepare_step past begin_step.  `live`: the state, where it is read already.
  PreparedStep solve_step(const plan::WorkBatch& work, const plan::PrefillPassLimitsReader& read_limits,
                          PrefillPreview* preview, std::optional<plan::RuntimeStateSnapshot> live);
  // Its stages past the solve; what a stage refuses (empty: nothing).
  std::string split_prompt(plan::PlanRequest* req, PreparedStep* step);
  void publish(const plan::PlanRequest& req, PreparedStep* step);
  // `pass` is one of `split`'s at `work`'s rows and position, of a solved prompt plan, on a bound loop.
  bool pass_matches(const plan::WorkBatch& work, const plan::UnifiedPlan& solved, const plan::PrefillPass& pass,
                    const plan::PrefillPassSplit& split) const;
  // The allocate request of a pass of `split` on `bound` (the loop's binding, or a copy synced to the same work).
  AllocateRequest prefill_pass_request(const plan::WorkBatch& work, const plan::UnifiedPlan& solved,
                                       const plan::PrefillPass& pass, const plan::PrefillPassSplit& split,
                                       const interfaces::BoundModelTree& bound) const;
  LoopContext ctx_;
  interfaces::BoundModelTree bound_model_;
  std::optional<SteadyDecode> steady_decode_;
  DecodeCadenceController decode_cadence_;
  double prompt_join_ms_ = -1.0;
  uint64_t bound_layout_joins_ = 0;
  PublishOverhead& publish_overhead() { return *ctx_.publish_overhead; }
  const PublishOverhead& publish_overhead() const { return *ctx_.publish_overhead; }
  uint64_t decode_round_counter_ = 0;  // this request's decode rounds (the sampling interval counts across requests)
  bool decode_sample_open_ = false;  // sample_decode_round granted the current round; push_decode_sample not yet called
  bool decode_drain_due_ = false;    // a sampled round was pushed, or the reply is over: the next drain takes it
  uint64_t steps_planned_ = 0;
  uint64_t steady_fast_path_hits_ = 0;
  uint64_t borrowed_decode_launches_ = 0;
  uint64_t metrics_ingested_ = 0;
};

}  // namespace flyx::exec
