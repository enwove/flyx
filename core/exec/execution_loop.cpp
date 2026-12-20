// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/execution_loop.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <utility>

#include "core/os/os.h"

namespace flyx::exec {
namespace {

// Every manifest a step builds is the bound session's: a request that carries
// no K/V geometry is built on the session's (the very pointer the binding
// holds, never a default or the static sizing in its place); one that carries
// its own keeps it.  Only a build copies the request: a steady round builds
// nothing.
plan::BuildManifestForRequestFn manifest_builder(const LoopContext& ctx,
                                                 std::shared_ptr<const interfaces::SessionKvGeometry> geometry) {
  return [fn = ctx.build_manifest, model = ctx.model,
          geometry = std::move(geometry)](const interfaces::ManifestRequest& mr) {
    auto build = [&](const interfaces::ManifestRequest& r) {
      if (fn) return fn(r);
      return model ? model->resource_manifest(r) : interfaces::ResourceManifest{};
    };
    if (!geometry || mr.kv_geometry) return build(mr);
    interfaces::ManifestRequest bound = mr;
    bound.kv_geometry = geometry;
    return build(bound);
  };
}

// The work's position and flags; never the binding's K/V geometry, which only
// bind() (or the caller, through mutable_session_binding) replaces.
void sync_session(const plan::WorkBatch& work, interfaces::SessionBinding* session) {
  session->session_id = work.session_id;
  session->pos_begin = work.pos_begin;
  session->context_cap = std::max<int64_t>(work.max_ctx, work.post_ctx());
  session->kv_fp8 = work.kv_fp8;
  session->kv_draft = work.kv_draft;
  session->speculation = work.speculation;
  if (work.expert_group_size > 0) session->expert_group_size = work.expert_group_size;
}

AllocateRequest allocate_request(const LoopContext& ctx, const interfaces::BoundModelTree* bound_model,
                                 const plan::Plan* plan, const plan::WorkBatch& work, const plan::RealProbe& state,
                                 plan::BuildManifestForRequestFn build) {
  AllocateRequest areq;
  areq.api = ctx.api;
  areq.bmodel = ctx.bmodel;
  areq.bound_model = bound_model;
  areq.plan = plan;
  areq.work = work;
  areq.active_classes_mask = state.active_classes_mask;
  areq.vmm_cost = state.vmm_cost;
  areq.held_granule_bytes = state.held_granule_bytes;
  areq.include_lent_in_arena = state.include_lent_in_arena;
  areq.build_manifest = std::move(build);
  areq.budget_for_shape = ctx.budget_for_shape;
  // Decode (phase 1) skips budget_for_shape on the steady path, so forward the
  // steady decode ceiling to trim any transient phase-0 pool growth back to
  // steady budget. Prefill (phase 0) queries budget_for_shape for its exact
  // winning pass shape instead of using the full-prompt pass-by-pass snapshot
  // budget.
  if (plan && plan->phase == 1 && state.budgets.device_bytes > 0) {
    areq.device_budget_ceiling_bytes = state.budgets.device_bytes;
  }
  return areq;
}

// Copy only the scalar fields read by PlanAllocator::try_active_decode(),
// avoiding hash-set and layer-vector copies on steady decode rounds.
plan::RealProbe copy_light_decode_state(const plan::RealProbe& src) {
  plan::RealProbe dst;
  dst.budgets = src.budgets;
  dst.decode_budgets = src.decode_budgets;
  dst.active_classes_mask = src.active_classes_mask;
  dst.vmm_cost = src.vmm_cost;
  dst.held_granule_bytes = src.held_granule_bytes;
  dst.include_lent_in_arena = src.include_lent_in_arena;
  dst.pageable_weights_only = src.pageable_weights_only;
  dst.decode_streamed_weights = src.decode_streamed_weights;
  dst.decode_stream_all = src.decode_stream_all;
  dst.decode_sessions = src.decode_sessions;
  dst.weights_on_disk = src.weights_on_disk;
  return dst;
}

struct PrefillBudgetScopeGuard {
  const std::function<void(bool)>& set_scope;
  bool entered = false;
  PrefillBudgetScopeGuard(const std::function<void(bool)>& fn, bool enable) : set_scope(fn), entered(enable && fn) {
    if (entered) set_scope(true);
  }
  ~PrefillBudgetScopeGuard() {
    if (entered) set_scope(false);
  }
};

// Whether a split of `in` under some solved shape may read seq_limits
// (PassSplit::make): a pass wider than the base pass (no solve's pass takes
// more rows than remain, nor than --prefill-chunk), or a cut the backend may
// keep inside a pass (an alignment above 1, and the cut aligned or
// prefill_snapshot taken).  A superset of make()'s reads, so limits frozen
// where it holds serve every split a solve of `in` gets.
bool split_may_read_limits(const plan::PassInputs& in) {
  int64_t widest = in.end - in.begin;
  if (in.explicit_chunk > 0) widest = std::min<int64_t>(widest, in.explicit_chunk);
  const int base = in.base_chunk > 0 ? in.base_chunk : in.explicit_chunk;
  if (base > 0 && widest > base) return true;
  if (in.align <= 1) return false;
  const int cuts = std::clamp(in.cut_count, 0, plan::PassInputs::kMaxCuts);
  for (int i = 0; i < cuts; ++i)
    if (in.prefill_snapshot || in.cuts[size_t(i)] % in.align == 0) return true;
  return false;
}

}  // namespace

plan::RealProbe snapshot_runtime_state(const LoopContext& ctx, const plan::WorkBatch& work) {
  plan::RealProbe state;
  if (ctx.snapshot_state) state = ctx.snapshot_state(work);
  // A prompt's solve prices with the host-tier facts its bind projects with
  // (copied); a decode round copies none.
  if (ctx.allocator)
    ctx.allocator->fill_snapshot(&state,
                                 /*include_prefill_facts=*/work.manifest_phase() == interfaces::ManifestPhase::prefill);
  return state;
}

plan::PlanRequest LoopContext::request(const interfaces::BoundModelTree* tree, const plan::WorkBatch& work) const {
  plan::PlanRequest r;
  r.bound_model = tree;
  r.work = work;
  r.state = snapshot_runtime_state(*this, work);
  r.speeds = speeds;
  r.dense_cpu_fits = dense_cpu_fits;
  r.expert_heat = expert_heat;
  r.estimate_step_work = estimate_step_work;
  r.model_name = model_name;
  r.reusable_tree_manifest = reusable_tree_manifest;
  r.build_manifest = manifest_builder(*this, tree ? tree->session.kv_geometry : nullptr);
  if (work.manifest_phase() == interfaces::ManifestPhase::prefill) {
    r.hand_plan_override = hand_plan_override;
    r.budget_for_shape = budget_for_shape;
  }
  return r;
}

void UnifiedExecutionLoop::bind(const LoopContext& ctx, const interfaces::SessionBinding& session) {
  ctx_ = ctx;
  if (ctx_.model) {
    bound_model_ = ctx_.model->bind_session(session);
  } else {
    bound_model_ = {nullptr, session};
  }
  decode_cadence_.configure(/*measured_event_overhead_ms=*/0.02,
                            /*initial_round_ms=*/5.0);
  steady_decode_ = {};
  decode_round_counter_ = 0;
  decode_drain_due_ = false;
  publish_overhead_ms_ = 0.0;
  observed_swaps_ = 0;
}

bool UnifiedExecutionLoop::matches_steady_decode(const plan::WorkBatch& work) const {
  if (!steady_decode_.valid || !ctx_.decode_state_epoch || !ctx_.allocator) return false;
  if (ctx_.allocator->active_phase() != 1) return false;
  const uint64_t live_state_epoch = ctx_.decode_state_epoch();
  if (live_state_epoch == 0 || live_state_epoch != steady_decode_.state_epoch) return false;
  const auto binding = ctx_.allocator->decode_binding(work.session_id);
  if (binding.epoch != steady_decode_.allocator_epoch ||
      ctx_.allocator->inputs_version() != steady_decode_.inputs_version ||
      ctx_.allocator->active_kv_indexed() != steady_decode_.active_kv_indexed ||
      binding.resident_hash != steady_decode_.last_decode_resident_hash) {
    return false;
  }
  if (!binding.layout_hash || binding.layout_hash != steady_decode_.session_layout_hash) return false;
  const uint64_t speeds_ver = ctx_.speeds ? ctx_.speeds->version : 0;
  const uint64_t heat_ver = ctx_.expert_heat ? ctx_.expert_heat->version() : 0;
  if (speeds_ver != steady_decode_.speeds_version || heat_ver != steady_decode_.heat_version) return false;
  return work.layout_key() == steady_decode_.work_key && bound_model_.session.kv_geometry == steady_decode_.kv_geometry;
}

void UnifiedExecutionLoop::record_steady_decode(const plan::WorkBatch& work, const plan::RealProbe& state) {
  steady_decode_.valid = false;
  if (work.manifest_phase() == interfaces::ManifestPhase::prefill || !ctx_.decode_state_epoch || !ctx_.allocator ||
      ctx_.allocator->active_phase() != 1) {
    return;
  }
  const uint64_t live_state_epoch = ctx_.decode_state_epoch();
  const auto binding = ctx_.allocator->decode_binding(work.session_id);
  const uint64_t session_hash = binding.layout_hash;
  if (live_state_epoch == 0 || session_hash == 0) return;
  steady_decode_.valid = true;
  steady_decode_.state_epoch = live_state_epoch;
  steady_decode_.allocator_epoch = binding.epoch;
  steady_decode_.inputs_version = ctx_.allocator->inputs_version();
  steady_decode_.session_layout_hash = session_hash;
  steady_decode_.active_kv_indexed = ctx_.allocator->active_kv_indexed();
  steady_decode_.last_decode_resident_hash = binding.resident_hash;
  steady_decode_.speeds_version = ctx_.speeds ? ctx_.speeds->version : 0;
  steady_decode_.heat_version = ctx_.expert_heat ? ctx_.expert_heat->version() : 0;
  steady_decode_.work_key = work.layout_key();
  steady_decode_.kv_geometry = bound_model_.session.kv_geometry;
  steady_decode_.light_state = copy_light_decode_state(state);
}

std::optional<PreparedExecution> UnifiedExecutionLoop::try_steady_decode_launch(const plan::WorkBatch& work) {
  if (!bound() || work.manifest_phase() == interfaces::ManifestPhase::prefill || ctx_.allocator->active_phase() != 1)
    return std::nullopt;
  sync_session(work, &bound_model_.session);
  drain_feedback(/*decode_round=*/true);

  if (!matches_steady_decode(work)) return std::nullopt;
  auto active = steady_decode_.published.lock();
  if (!active || active->layout_hash != steady_decode_.session_layout_hash) return std::nullopt;
  PreparedExecution allocated;
  if (!ctx_.allocator->try_active_decode(
          allocate_request(ctx_, &bound_model_, active.get(), work, steady_decode_.light_state, {}), &allocated)) {
    return std::nullopt;
  }
  ++steps_planned_;
  ++borrowed_decode_launches_;
  if (allocated.already_active) ++steady_fast_path_hits_;
  return allocated;
}

PreparedStep UnifiedExecutionLoop::prepare_step(const plan::WorkBatch& work, const plan::PassLimitsReader& read_limits,
                                                PrefillPreview* preview) {
  return prepare(work, read_limits, preview, false);
}

PreparedExecution UnifiedExecutionLoop::prepare_decode_launch(const plan::WorkBatch& work) {
  if (auto borrowed = try_steady_decode_launch(work)) return std::move(*borrowed);
  auto step = prepare(work, {}, nullptr, true);
  if (!step.ok) {
    step.allocated.failure = step.failure;
    step.allocated.error = std::move(step.error);
  }
  return std::move(step.allocated);
}

PreparedStep UnifiedExecutionLoop::prepare(const plan::WorkBatch& work, const plan::PassLimitsReader& read_limits,
                                           PrefillPreview* preview, bool launch_only) {
  PreparedStep out;
  if (!bound()) {
    out.error = "UnifiedExecutionLoop::prepare_step: loop is not bound";
    return out;
  }

  // Keep BoundModelTree's SessionBinding synchronized with the active WorkBatch
  // position & flags.
  sync_session(work, &bound_model_.session);

  // Stage 0: drain asynchronously collected ExecutionMetrics into
  // HardwareProbe.
  drain_feedback(work.manifest_phase() == interfaces::ManifestPhase::decode);

  // Stage 1: Read-only snapshot of live RuntimeState (current weights/KV layout
  // + real VRAM/Pinned/RAM budgets). Stage 2: Unified 2D offload planner — min
  // [ move(R_cur -> P) + exec(P, work) + move(P -> decode_layout(post_ctx)) ].
  auto batch = work;
  // A prompt's split: the solve prices and Stage 2b binds one split, so
  // seq_limits any split of the solve may read are read here, at most once,
  // before the solve, and frozen into the work both see; none is read after the
  // solve, and a decode round reads none.  Inputs that do not describe the
  // work's rows are refused before anything is solved.
  const bool prompt_passes = work.passes.has_value();
  if (prompt_passes) {
    plan::PassInputs& in = *batch.passes;
    if (work.rows <= 0 || in.begin != work.pos_begin || in.end != work.pos_begin + int64_t(work.rows)) {
      out.failure = PrepareFailure::rejected;
      out.error = "prefill passes: inputs do not describe the work's rows";
      return out;
    }
    if (!in.limits && split_may_read_limits(in)) {
      if (!read_limits) {
        out.failure = PrepareFailure::rejected;
        out.error = "pass requires backend limits";
        return out;
      }
      in.limits = read_limits();
    }
  }
  PrefillBudgetScopeGuard budget_scope(ctx_.set_prefill_budget_scope,
                                       batch.manifest_phase() == interfaces::ManifestPhase::prefill);
  auto preq = ctx_.request(&bound_model_, batch);
  const auto& state = preq.state;
  const auto& build_manifest = preq.build_manifest;

  if (preview) {
    preview->evaluated_shapes.clear();
    preq.evaluated_shapes = &preview->evaluated_shapes;
    preq.candidate_shapes = preview->candidates;
    for (const auto& shape : preq.candidate_shapes) {
      if (!state.allow_layer_by_layer && shape.order == interfaces::ManifestOrder::layer_by_layer) {
        out.error = "backend does not support layer-by-layer prefill";
        out.failure = PrepareFailure::rejected;
        return out;
      }
    }
    int& cap = preq.state.max_pass_rows;
    if (preview->max_sub_rows > 0 && (cap <= 0 || cap > preview->max_sub_rows)) cap = preview->max_sub_rows;
    if (preq.hand_plan_override && (!preq.candidate_shapes.empty() || preview->max_sub_rows > 0)) {
      out.error =
          "cannot combine a resource plan file with solve-plan shape "
          "constraints";
      out.failure = PrepareFailure::rejected;
      return out;
    }
  }

  const double t_plan0 = os::now_ms();
  out.plan = ctx_.planner->plan(preq);
  out.plan_ms = std::max(0.0, os::now_ms() - t_plan0);
  ++steps_planned_;
  if (!out.plan.ok) {
    out.failure = PrepareFailure::rejected;
    out.error = out.plan.error;
    return out;
  }

  // Stage 2b: a prompt's passes (the split Generation executes): the real first
  // pass binds, checked with the whole cover first; a first pass narrower than
  // the plan's binds alone, never the plan's width to be republished. The work
  // bound is the work solved (preq.work: the frozen limits included).
  out.bound_shape = out.plan.shape;
  if (prompt_passes) {
    // Execute the exact split whose tail and checkpoints the planner priced.
    const auto& split = out.plan.passes;
    const plan::RowPass first = split.first();
    if (first.rows != out.plan.shape.rows || first.narrowed || first.order != out.plan.shape.order) {
      out.bound_shape = plan::pass_shape(first);
      preq.work.rows = first.rows;
      preq.work.passes.reset();
      sync_session(preq.work, &bound_model_.session);
    }
    out.passes = split;
  }
  if (preview) {
    out.ok = true;
    return out;
  }

  // Stage 3: PlanAllocator — resident delta migration + cached walk/StreamArena
  // compilation (0 VMM in-pass).
  auto areq = allocate_request(ctx_, &bound_model_, &out.plan, preq.work, state, build_manifest);
  areq.pass_shape = out.bound_shape;
  const double t_alloc0 = os::now_ms();
  out.allocated = ctx_.allocator->prepare(areq);
  out.allocate_ms = std::max(0.0, os::now_ms() - t_alloc0);
  if (!out.allocated.ok) {
    steady_decode_.valid = false;
    out.failure = out.allocated.failure;
    out.error = out.allocated.error;
    return out;
  }
  // The first swap also needs a solve. Until a swap has run, use the last
  // decode solve without charging it for the unrelated prefill-to-decode
  // migration.
  if (work.manifest_phase() == interfaces::ManifestPhase::decode && !out.allocated.already_active &&
      observed_swaps_ == 0)
    publish_overhead_ms_ = out.plan_ms;
  if (out.plan.cache_hit && out.allocated.already_active) {
    ++steady_fast_path_hits_;
    if (launch_only) ++borrowed_decode_launches_;
  }
  if (work.manifest_phase() == interfaces::ManifestPhase::decode) {
    record_steady_decode(work, state);
    steady_decode_.published = out.plan.cached;
  } else {
    steady_decode_.valid = false;
  }
  out.ok = true;
  return out;
}

size_t UnifiedExecutionLoop::drain_feedback(bool decode_round) {
  if (!ctx_.feedback_queue || !ctx_.speeds) return 0;
  size_t applied = 0;
  if (!decode_round) {
    applied = ctx_.feedback_queue->drain_into(ctx_.speeds);
    decode_drain_due_ = false;
  } else if (decode_drain_due_) {
    decode_drain_due_ = false;
    applied = ctx_.feedback_queue->drain_into(ctx_.speeds, kMaxDecodeDrain,
                                              /*allow_version_bump=*/false);
  }
  metrics_ingested_ += applied;
  return applied;
}

PreparedExecution UnifiedExecutionLoop::prepare_prefill_pass(const plan::WorkBatch& work, const plan::Plan& solved,
                                                             const plan::RowPass& pass) {
  if (!bound() || !solved.ok || solved.phase != 0 || pass.rows != work.rows || pass.pos != work.pos_begin) {
    PreparedExecution out;
    out.failure = PrepareFailure::rejected;
    out.error = "prefill pass does not match its bound work or plan";
    return out;
  }
  sync_session(work, &bound_model_.session);
  steady_decode_.valid = false;
  // The allocator has its own live tier facts. Only the engine's masks and
  // granule size enter a bind.
  plan::RealProbe state;
  if (ctx_.snapshot_state) state = ctx_.snapshot_state(work);
  auto req = allocate_request(ctx_, &bound_model_, &solved, work, state,
                              manifest_builder(ctx_, bound_model_.session.kv_geometry));
  req.pass_shape = plan::pass_shape(pass);
  return ctx_.allocator->prepare(req);
}

void UnifiedExecutionLoop::observe_rebalance(double transfer_ms, const PreparedStep& step) {
  if (!step.ok || step.allocated.already_active) return;
  // Only the residual is reusable. The next exchange has its own byte counts
  // and transfer rates.
  const double extra = step.plan_ms + step.allocate_ms - transfer_ms;
  if (!std::isfinite(extra)) return;
  publish_overhead_ms_ += (extra - publish_overhead_ms_) / ++observed_swaps_;
}

plan::RouterHits DecodeRoutes::since(const DecodeRoutes& prefix) const {
  if (prefix.rounds <= 0 || rounds <= prefix.rounds || generation_epoch != prefix.generation_epoch ||
      layout_epoch != prefix.layout_epoch || hits.size() != prefix.hits.size())
    return {};
  plan::RouterHits tail;
  for (const auto& [layer, counts] : hits) {
    const auto old = prefix.hits.find(layer);
    if (old == prefix.hits.end() || old->second.size() != counts.size()) return {};
    auto& delta = tail[layer];
    delta.reserve(counts.size());
    for (size_t i = 0; i < counts.size(); ++i) {
      if (counts[i] < old->second[i]) return {};  // counter reset
      delta.push_back(counts[i] - old->second[i]);
    }
  }
  return tail;
}

plan::RebalanceEval UnifiedExecutionLoop::evaluate_mid_decode_rebalance(const plan::WorkBatch& work,
                                                                        const DecodeRoutes& prefix,
                                                                        const DecodeRoutes& current,
                                                                        double remaining_rounds_cap) const {
  if (!bound() || !ctx_.speeds || !ctx_.expert_heat || ctx_.allocator->active_phase() != 1 ||
      ctx_.allocator->active_layers().empty())
    return {};
  const auto held_out = current.since(prefix);
  if (held_out.empty()) return {};
  plan::ExpertHeatTable preview_heat = *ctx_.expert_heat;
  const auto version = preview_heat.version();
  for (const auto& [layer, counts] : prefix.hits) preview_heat.observe_active_decode(layer, counts);
  if (preview_heat.version() == version) return {};

  auto preq = ctx_.request(&bound_model_, work);
  const auto& state = preq.state;
  preq.expert_heat = &preview_heat;

  const int64_t post_ctx = work.post_ctx();
  preq.use_cache = false;
  const plan::Plan cand = ctx_.planner->plan(preq);
  if (!cand.ok || cand.layout_hash == state.active_layout_hash) return {};

  // The solved layout owns its manifest, including the actual index mode and
  // session binding.
  const int64_t active_ctx = std::max<int64_t>(post_ctx, 1);
  return plan::evaluate_mid_decode_rebalance(ctx_.allocator->active_layers(), cand, held_out, *ctx_.speeds,
                                             state.fixed_host_pageable_keys, active_ctx, ctx_.estimate_step_work,
                                             current.rounds - prefix.rounds, remaining_rounds_cap, publish_overhead_ms_,
                                             prefix.validated_ms);
}

bool UnifiedExecutionLoop::sample_decode_round(double round_ms) {
  const uint64_t local_round = decode_round_counter_++;
  if (round_ms > 0.0) decode_cadence_.observe_round_ms(round_ms);
  bool granted = false;
  if (ctx_.feedback_queue) {
    // The stricter of the round-share floor and the event-overhead stride (the
    // cadence controller keeps its own, overhead-only meaning); a request's
    // first round (graph capture, the decode publish) is never a sample.
    const uint64_t interval =
        std::max<uint64_t>(kMinDecodeSampleInterval, uint64_t(std::max(decode_cadence_.current_stride(), 1)));
    granted = ctx_.feedback_queue->claim_decode_sample(interval, /*eligible=*/local_round > 0);
  }
  decode_sample_open_ = granted;  // until push_decode_sample takes it or the
                                  // next round's ask replaces it
  return granted;
}

void UnifiedExecutionLoop::push_decode_sample(const plan::ExecutionMetrics& metrics) {
  if (!decode_sample_open_ || !ctx_.feedback_queue || !metrics.is_decode_round) return;
  decode_sample_open_ = false;
  ctx_.feedback_queue->push(metrics);
  decode_drain_due_ = true;  // the next decode prepare ingests it in place
}

void UnifiedExecutionLoop::observe_step(const plan::ExecutionMetrics& metrics) {
  if (!ctx_.feedback_queue) return;
  if (metrics.is_decode_round) {
    // A granted round goes through push_decode_sample, which closes the claim:
    // a later push of it finds none.
    if (sample_decode_round(metrics.compute_ms)) push_decode_sample(metrics);
    return;
  }
  ctx_.feedback_queue->push(metrics);
}

}  // namespace flyx::exec
