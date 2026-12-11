// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/execution_loop.h"

#include <algorithm>

#include "core/os/os.h"

namespace flyx::exec {

void UnifiedExecutionLoop::bind(const LoopContext& ctx, const interfaces::SessionBinding& session) {
  ctx_ = ctx;
  if (ctx_.model) {
    bound_model_ = ctx_.model->bind_session(session);
  } else {
    bound_model_ = {nullptr, session};
  }
  decode_cadence_.configure(/*measured_event_overhead_ms=*/0.02, /*initial_round_ms=*/5.0);
  decode_round_counter_ = 0;
}

PreparedStep UnifiedExecutionLoop::prepare_step(const plan::WorkBatch& work) {
  PreparedStep out;
  if (!bound()) {
    out.error = "UnifiedExecutionLoop::prepare_step: loop is not bound";
    return out;
  }

  // Keep BoundModelTree's SessionBinding synchronized with the active WorkBatch position & flags.
  bound_model_.session.session_id = work.session_id;
  bound_model_.session.pos_begin = work.pos_begin;
  bound_model_.session.context_cap = std::max<int64_t>(work.max_ctx, work.post_ctx());
  bound_model_.session.kv_fp8 = work.kv_fp8;
  bound_model_.session.kv_draft = work.kv_draft;
  bound_model_.session.speculation = work.speculation;
  if (work.expert_group_size > 0) bound_model_.session.expert_group_size = work.expert_group_size;

  // Stage 0: Drain any asynchronously collected ExecutionMetrics into HardwareSpeeds before planning a wide pass
  // (never mutate speeds mid-steady-decode to avoid invalidating steady CUDA Graph caches).
  if (!work.is_decode_round && ctx_.feedback_queue && ctx_.speeds) {
    metrics_ingested_ += ctx_.feedback_queue->drain_into(ctx_.speeds);
  }

  // Stage 1: Read-only snapshot of live RuntimeState (current weights/KV layout + real VRAM/Pinned/RAM budgets).
  plan::RuntimeStateSnapshot state;
  if (ctx_.snapshot_state) {
    state = ctx_.snapshot_state(work);
  }
  state.active_phase = ctx_.allocator->active_phase();
  state.active_kv_indexed = ctx_.allocator->active_kv_indexed();
  state.active_layout_hash = ctx_.allocator->active_layout_hash();
  state.current_layers = ctx_.allocator->active_layers();
  state.host_tiers_fixed = ctx_.allocator->host_tiers_fixed();
  state.fixed_host_pageable_keys = ctx_.allocator->host_pageable_keys();
  state.prev_decode_resident_keys = ctx_.allocator->last_decode_resident_keys();

  auto build_manifest = [fn = ctx_.build_manifest, model = ctx_.model](const interfaces::ManifestRequest& mr) {
    if (fn) return fn(mr);
    return model ? model->resource_manifest(mr) : interfaces::ResourceManifest{};
  };

  // Stage 2: Unified 2D offload planner — min [ move(R_cur -> P) + exec(P, work) + move(P -> R_home(post_ctx)) ].
  plan::PlanRequest preq;
  preq.bound_model = &bound_model_;
  preq.state = state;
  preq.speeds = ctx_.speeds;
  preq.expert_heat = ctx_.expert_heat;
  preq.work = work;
  preq.build_manifest = build_manifest;
  preq.estimate_step_work = ctx_.estimate_step_work;
  preq.budget_for_shape = ctx_.budget_for_shape;
  preq.hand_plan_override = work.is_decode_round ? nullptr : ctx_.hand_plan_override;
  preq.model_name = ctx_.model_name;

  const double t_plan0 = os::now_ms();
  out.plan = ctx_.planner->plan(preq);
  out.plan_ms = std::max(0.0, os::now_ms() - t_plan0);
  ++steps_planned_;
  if (!out.plan.ok) {
    out.error = out.plan.error;
    return out;
  }

  // Stage 3: PlanAllocator — resident delta migration + cached walk/StreamArena compilation (0 VMM in-pass).
  AllocateRequest areq;
  areq.api = ctx_.api;
  areq.bmodel = ctx_.bmodel;
  areq.bound_model = &bound_model_;
  areq.plan = &out.plan;
  areq.work = work;
  areq.active_classes_mask = state.active_classes_mask;
  areq.vmm_cost = state.vmm_cost;
  areq.held_granule_bytes = state.held_granule_bytes;
  areq.include_lent_in_arena = state.include_lent_in_arena;
  areq.build_manifest = build_manifest;

  const double t_alloc0 = os::now_ms();
  out.allocated = ctx_.allocator->prepare(areq);
  out.allocate_ms = std::max(0.0, os::now_ms() - t_alloc0);
  if (!out.allocated.ok) {
    out.error = out.allocated.error;
    return out;
  }
  if (out.plan.cache_hit && out.allocated.already_active) {
    ++steady_fast_path_hits_;
  }
  out.ok = true;
  return out;
}

PreparedStep UnifiedExecutionLoop::prepare_with_plan(const plan::WorkBatch& work,
                                                     const plan::UnifiedPlan& fixed_plan) {
  PreparedStep out;
  if (!bound()) {
    out.error = "UnifiedExecutionLoop::prepare_with_plan: loop is not bound";
    return out;
  }
  if (!fixed_plan.ok) {
    out.error = fixed_plan.error.empty() ? "UnifiedExecutionLoop::prepare_with_plan: invalid plan" : fixed_plan.error;
    return out;
  }

  bound_model_.session.session_id = work.session_id;
  bound_model_.session.pos_begin = work.pos_begin;
  bound_model_.session.context_cap = std::max<int64_t>(work.max_ctx, work.post_ctx());
  bound_model_.session.kv_fp8 = work.kv_fp8;
  bound_model_.session.kv_draft = work.kv_draft;
  bound_model_.session.speculation = work.speculation;
  if (work.expert_group_size > 0) bound_model_.session.expert_group_size = work.expert_group_size;

  plan::RuntimeStateSnapshot state;
  if (ctx_.snapshot_state) {
    state = ctx_.snapshot_state(work);
  }
  auto build_manifest = [fn = ctx_.build_manifest, model = ctx_.model](const interfaces::ManifestRequest& mr) {
    if (fn) return fn(mr);
    return model ? model->resource_manifest(mr) : interfaces::ResourceManifest{};
  };

  out.plan = fixed_plan;
  out.plan.cache_hit = true;
  out.plan_ms = 0.0;

  AllocateRequest areq;
  areq.api = ctx_.api;
  areq.bmodel = ctx_.bmodel;
  areq.bound_model = &bound_model_;
  areq.plan = &out.plan;
  areq.work = work;
  areq.active_classes_mask = state.active_classes_mask;
  areq.vmm_cost = state.vmm_cost;
  areq.held_granule_bytes = state.held_granule_bytes;
  areq.include_lent_in_arena = state.include_lent_in_arena;
  areq.build_manifest = build_manifest;

  const double t_alloc0 = os::now_ms();
  out.allocated = ctx_.allocator->prepare(areq);
  out.allocate_ms = std::max(0.0, os::now_ms() - t_alloc0);
  if (!out.allocated.ok) {
    out.error = out.allocated.error;
    return out;
  }
  out.ok = true;
  return out;
}

plan::RebalanceEval UnifiedExecutionLoop::evaluate_mid_decode_rebalance(const plan::WorkBatch& work,
                                                                        const plan::ExpertHeatTable& preview_heat,
                                                                        double elapsed_rounds,
                                                                        double remaining_rounds_cap) const {
  plan::RebalanceEval ev;
  if (!bound() || !ctx_.speeds || ctx_.allocator->active_phase() != 1) return ev;

  plan::RuntimeStateSnapshot state;
  if (ctx_.snapshot_state) {
    state = ctx_.snapshot_state(work);
  }
  state.active_phase = ctx_.allocator->active_phase();
  state.active_kv_indexed = ctx_.allocator->active_kv_indexed();
  state.active_layout_hash = ctx_.allocator->active_layout_hash();
  state.current_layers = ctx_.allocator->active_layers();
  state.host_tiers_fixed = ctx_.allocator->host_tiers_fixed();
  state.fixed_host_pageable_keys = ctx_.allocator->host_pageable_keys();
  state.prev_decode_resident_keys = ctx_.allocator->last_decode_resident_keys();
  if (state.current_layers.empty()) return ev;

  auto build_manifest = [fn = ctx_.build_manifest, model = ctx_.model](const interfaces::ManifestRequest& mr) {
    if (fn) return fn(mr);
    return model ? model->resource_manifest(mr) : interfaces::ResourceManifest{};
  };

  plan::PlanRequest preq;
  preq.bound_model = &bound_model_;
  preq.state = state;
  preq.speeds = ctx_.speeds;
  preq.expert_heat = &preview_heat;
  preq.work = work;
  preq.build_manifest = build_manifest;
  preq.estimate_step_work = ctx_.estimate_step_work;
  preq.budget_for_shape = ctx_.budget_for_shape;
  preq.model_name = ctx_.model_name;

  const int64_t post_ctx = work.post_ctx();
  const plan::UnifiedPlan cand = ctx_.planner->solve_steady_layout(preq, post_ctx, /*use_cache=*/false);
  if (!cand.ok || cand.layout_hash == state.active_layout_hash) return ev;

  const int dec_rows = std::max(1, 1 + work.round_width);
  const int64_t alloc_ctx = std::max<int64_t>({post_ctx, work.max_ctx, 1});
  const int64_t active_ctx = std::clamp<int64_t>(std::max<int64_t>(post_ctx, 1), 1, alloc_ctx);
  interfaces::ManifestRequest mr;
  mr.phase = interfaces::ManifestPhase::decode;
  mr.order = interfaces::ManifestOrder::pass_by_pass;
  mr.rows = dec_rows;
  mr.pass_rows = dec_rows;
  mr.round_rows = dec_rows;
  mr.sub_rows = 0;
  mr.context = alloc_ctx;
  mr.pos_begin = (active_ctx < alloc_ctx) ? std::max<int64_t>(active_ctx - dec_rows, 1)
                                          : std::max<int64_t>(alloc_ctx - dec_rows, 0);
  mr.session_id = work.session_id;
  mr.kv_fp8 = work.kv_fp8;
  mr.kv_draft = work.kv_draft;
  mr.kv_indexed = cand.kv_indexed;
  mr.speculation = work.speculation;
  mr.expert_group = work.expert_group_size > 0 ? work.expert_group_size : 8;
  const interfaces::ResourceManifest manifest = build_manifest(mr);
  if (manifest.objects.empty()) return ev;

  return plan::evaluate_mid_decode_rebalance(state.current_layers, cand, manifest, preview_heat, *ctx_.speeds,
                                             state.fixed_host_pageable_keys, dec_rows, active_ctx,
                                             ctx_.estimate_step_work, elapsed_rounds, remaining_rounds_cap);
}

void UnifiedExecutionLoop::observe_step(const plan::ExecutionMetrics& metrics) {
  if (!ctx_.feedback_queue) return;
  if (metrics.is_decode_round) {
    const uint64_t idx = decode_round_counter_++;
    if (metrics.compute_ms > 0.0) decode_cadence_.observe_round_ms(metrics.compute_ms);
    if (!decode_cadence_.should_sample(idx)) return;
  }
  ctx_.feedback_queue->push(metrics);
}

StepExecutionResult UnifiedExecutionLoop::run_step(const plan::WorkBatch& work,
                                                   const ExecutePreparedStepFn& execute_fn,
                                                   PreparedStep* out_prepared) {
  StepExecutionResult res;
  PreparedStep prepared = prepare_step(work);
  if (!prepared.ok) {
    res.ok = false;
    res.error = prepared.error;
    if (out_prepared) *out_prepared = std::move(prepared);
    return res;
  }
  if (!execute_fn) {
    res.ok = false;
    res.error = "UnifiedExecutionLoop::run_step: null execute callback";
    if (out_prepared) *out_prepared = std::move(prepared);
    return res;
  }

  // Stage 4: Policy-free executor executes the prepared plan.
  res = execute_fn(prepared, work);

  // Stage 5: Async speed feedback (never stalls the hot path or changes determinism).
  if (res.ok) {
    observe_step(res.metrics);
  }
  if (out_prepared) *out_prepared = std::move(prepared);
  return res;
}

bool UnifiedExecutionLoop::run_while_not_done(plan::WorkBatch work, const ExecutePreparedStepFn& execute_fn,
                                              const AdvanceWorkBatchFn& advance_fn, std::string* err) {
  if (!advance_fn) {
    if (err) *err = "UnifiedExecutionLoop::run_while_not_done: null advance callback";
    return false;
  }
  // THE UNIFIED EXECUTION LOOP:
  //   Same loop for 32K prefill, 128K chunked prefill, 64K+32K continuation, 1-token decode, and 1+k spec rounds.
  while (work.rows > 0) {
    const StepExecutionResult res = run_step(work, execute_fn);
    if (!res.ok) {
      if (err) *err = res.error;
      return false;
    }
    if (res.done) break;
    if (!advance_fn(res, &work)) break;
  }
  return true;
}

}  // namespace flyx::exec
