// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/execution_loop.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <utility>

#include "core/os/os.h"
#include "core/resources/core_ledger.h"

namespace flyx::exec {
namespace {

// `build` on the bound session's K/V geometry: a request that carries none is built on the session's (the very pointer
// the binding holds, never a default or the static sizing in its place); one that carries its own keeps it.  Only a
// build copies the request: a steady round builds nothing.
template <typename Build>
auto on_session_geometry(Build build, std::shared_ptr<const interfaces::SessionKvGeometry> geometry) {
  return [build = std::move(build), geometry = std::move(geometry)](const interfaces::ManifestRequest& mr) {
    if (!geometry || mr.kv_geometry) return build(mr);
    interfaces::ManifestRequest bound = mr;
    bound.kv_geometry = geometry;
    return build(bound);
  };
}

// Every manifest a step builds is the bound session's (on_session_geometry).
plan::BuildManifestForRequestFn manifest_builder(const LoopContext& ctx,
                                                 std::shared_ptr<const interfaces::SessionKvGeometry> geometry) {
  return on_session_geometry(
      [fn = ctx.build_manifest, model = ctx.model](const interfaces::ManifestRequest& r) {
        if (fn) return fn(r);
        return model ? model->resource_manifest(r) : interfaces::ResourceManifest{};
      },
      std::move(geometry));
}

// manifest_builder's manifests where they need no backend call (LoopContext::build_manifest_ahead); a context that
// builds through the model alone builds them all so.
std::function<std::optional<interfaces::ResourceManifest>(const interfaces::ManifestRequest&)> manifest_builder_ahead(
    const LoopContext& ctx, std::shared_ptr<const interfaces::SessionKvGeometry> geometry) {
  if (!ctx.build_manifest_ahead && (ctx.build_manifest || !ctx.model)) return {};
  return on_session_geometry(
      [fn = ctx.build_manifest_ahead, model = ctx.model](
          const interfaces::ManifestRequest& r) -> std::optional<interfaces::ResourceManifest> {
        if (fn) return fn(r);
        return model->resource_manifest(r);
      },
      std::move(geometry));
}

// The work's position and flags; never the binding's K/V geometry, which only bind() (or the caller, through
// mutable_session_binding) replaces.
void sync_session(const plan::WorkBatch& work, interfaces::SessionBinding* session) {
  session->session_id = work.session_id;
  session->pos_begin = work.pos_begin;
  session->context_cap = std::max<int64_t>(work.max_ctx, work.post_ctx());
  session->kv_format = work.kv_format;
  session->kv_draft = work.kv_draft;
  session->speculation = work.speculation;
  if (work.expert_group_size > 0) session->expert_group_size = work.expert_group_size;
}

AllocateRequest allocate_request(const LoopContext& ctx, const interfaces::BoundModelTree* bound_model,
                                 const plan::UnifiedPlan* plan, const plan::WorkBatch& work,
                                 const plan::RuntimeStateSnapshot& state, plan::BuildManifestForRequestFn build) {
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
  areq.dense_cpu_fits = &ctx.dense_cpu_fits;
  areq.build_manifest = std::move(build);
  areq.budget_for_shape = ctx.budget_for_shape;
  areq.expert_cache = state.expert_cache;
  // Decode (phase 1) skips budget_for_shape on the steady path, so forward the steady decode ceiling to trim any
  // transient phase-0 pool growth back to steady budget. Prefill (phase 0) queries budget_for_shape for its exact
  // winning pass shape instead of using the full-prompt pass-by-pass snapshot budget.
  if (plan && plan->phase == 1 && state.budgets.device_bytes > 0) {
    areq.device_budget_ceiling_bytes = state.budgets.device_bytes;
  }
  if (plan && plan->phase == 1) areq.decode_budgets = state.decode_budgets;
  return areq;
}

// A pass of its split's width shares the bind of its prompt's passes (PlanAllocator); a narrower one (ending at a cut,
// or the prompt's last) binds its own manifest.
void share_prompt_bind(const plan::PrefillPassSplit& split, int rows, AllocateRequest* req) {
  if (rows != split.width()) return;
  req->prompt_begin = split.inputs().begin;
  req->prompt_end = split.inputs().end;
}

// Copy only the scalar fields read by UnifiedPlanner::active_decode() and PlanAllocator::try_active_decode(),
// avoiding hash-set and layer-vector copies on steady decode rounds.
plan::RuntimeStateSnapshot copy_light_decode_state(const plan::RuntimeStateSnapshot& src) {
  plan::RuntimeStateSnapshot dst;
  dst.budgets = src.budgets;
  dst.decode_budgets = src.decode_budgets;
  dst.active_classes_mask = src.active_classes_mask;
  dst.vmm_cost = src.vmm_cost;
  dst.held_granule_bytes = src.held_granule_bytes;
  dst.include_lent_in_arena = src.include_lent_in_arena;
  dst.pageable_weights_only = src.pageable_weights_only;
  dst.decode_streamed_weights = src.decode_streamed_weights;
  dst.decode_stream_all = src.decode_stream_all;
  dst.expert_cache = src.expert_cache;
  dst.expert_cache_layers = src.expert_cache_layers;  // (a few entries: the decode layout key's)
  dst.decode_experts = src.decode_experts;
  dst.decode_sessions = src.decode_sessions;
  dst.graph_room = src.graph_room;
  return dst;
}

// What UnifiedPlanner::active_decode reads of a request beside its state: enough to find the active decode layout, with
// none of the callbacks copied that a steady round would not call.
plan::PlanRequest active_decode_request(const LoopContext& ctx, const interfaces::BoundModelTree* bound_model,
                                        const plan::WorkBatch& work) {
  plan::PlanRequest req;
  req.bound_model = bound_model;
  req.speeds = ctx.speeds;
  req.expert_heat = ctx.expert_heat;
  req.work = work;
  req.dense_cpu_fits = ctx.dense_cpu_fits;
  return req;
}

// The rest of make_plan_request's: what a solve needs beyond that.
void complete_plan_request(const LoopContext& ctx, plan::PlanRequest* req) {
  req->build_manifest = manifest_builder(ctx, req->bound_model ? req->bound_model->session.kv_geometry : nullptr);
  req->build_manifest_ahead =
      manifest_builder_ahead(ctx, req->bound_model ? req->bound_model->session.kv_geometry : nullptr);
  req->reusable_tree_manifest = ctx.reusable_tree_manifest;
  req->manifest_revision = ctx.prompt_touch->version();
  req->estimate_step_work = ctx.estimate_step_work;
  req->budget_for_shape = ctx.budget_for_shape;
  req->hand_plan_override = req->work.is_decode_round ? nullptr : ctx.hand_plan_override;
  req->model_name = ctx.model_name;
  // A prompt's solve is on its way to the first token: its quotes compute their passes on as many threads as the CPU
  // pools may keep busy now (the plan is the same for any count).
  req->quote_threads = resources::CoreLedger::process().pools();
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

// Whether a split of `in` under some solved shape may read seq_limits (PrefillPassSplit::make): a pass wider than the
// base pass (no solve's pass takes more rows than remain, nor than --prefill-chunk), or a cut the backend may keep inside
// a pass (prefill_snapshot taken, or the cut at a multiple of an alignment above 1).  A superset of make()'s reads, so
// limits frozen where it holds serve every split a solve of `in` gets.
bool split_may_read_limits(const plan::PrefillPassInputs& in) {
  int64_t widest = in.end - in.begin;
  if (in.explicit_chunk > 0) widest = std::min<int64_t>(widest, in.explicit_chunk);
  const int base = in.base_chunk > 0 ? in.base_chunk : in.explicit_chunk;
  if (base > 0 && widest > base) return true;
  const int cuts = std::clamp(in.cut_count, 0, plan::PrefillPassInputs::kMaxCuts);
  for (int i = 0; i < cuts; ++i)
    if (in.prefill_snapshot || (in.align > 1 && in.cuts[size_t(i)] % in.align == 0)) return true;
  return false;
}

}  // namespace

plan::RuntimeStateSnapshot snapshot_runtime_state(const LoopContext& ctx, const plan::WorkBatch& work) {
  plan::RuntimeStateSnapshot state;
  if (ctx.snapshot_state) state = ctx.snapshot_state(work);
  // A prompt's solve prices with the host-tier facts its bind projects with (copied); a decode round copies none.
  if (ctx.allocator) ctx.allocator->fill_snapshot(&state, /*include_prefill_facts=*/!work.is_decode_round);
  return state;
}

plan::PlanRequest make_plan_request(const LoopContext& ctx, const interfaces::BoundModelTree* bound_model,
                                    const plan::WorkBatch& work) {
  plan::PlanRequest req = active_decode_request(ctx, bound_model, work);
  complete_plan_request(ctx, &req);
  return req;
}

void UnifiedExecutionLoop::bind(const LoopContext& ctx, const interfaces::SessionBinding& session) {
  ctx_ = ctx;
  if (ctx_.model) {
    bound_model_ = ctx_.model->bind_session(session);
  } else {
    bound_model_ = {nullptr, session};
  }
  decode_cadence_.configure(/*measured_event_overhead_ms=*/0.02, /*initial_round_ms=*/5.0);
  steady_decode_ = {};
  decode_round_counter_ = 0;
  decode_drain_due_ = false;
}

bool UnifiedExecutionLoop::matches_steady_decode(const plan::WorkBatch& work) const {
  if (!steady_decode_.valid || !ctx_.decode_state_epoch || !ctx_.allocator) return false;
  if (ctx_.allocator->active_phase() != 1) return false;
  const uint64_t live_state_epoch = ctx_.decode_state_epoch();
  if (live_state_epoch == 0 || live_state_epoch != steady_decode_.state_epoch) return false;
  if (ctx_.allocator->epoch() != steady_decode_.allocator_epoch ||
      ctx_.allocator->inputs_version() != steady_decode_.inputs_version ||
      ctx_.allocator->active_kv_indexed() != steady_decode_.active_kv_indexed ||
      ctx_.allocator->active_decode_resident_hash(work.session_id) != steady_decode_.last_decode_resident_hash) {
    return false;
  }
  const uint64_t session_hash = ctx_.allocator->active_decode_layout_hash(work.session_id);
  if (session_hash == 0 || session_hash != steady_decode_.session_layout_hash) return false;
  const uint64_t speeds_ver = ctx_.speeds ? ctx_.speeds->version : 0;
  const uint64_t heat_ver = ctx_.expert_heat ? ctx_.expert_heat->version() : 0;
  if (speeds_ver != steady_decode_.speeds_version || heat_ver != steady_decode_.heat_version) return false;
  const int64_t post_ctx = work.post_ctx();
  const int64_t alloc_ctx = std::max<int64_t>({post_ctx, work.max_ctx, 1});
  const int64_t active_ctx = std::clamp<int64_t>(post_ctx, 1, alloc_ctx);
  const int64_t bucket_end = work.decode_bucket_end(active_ctx, alloc_ctx);
  return work.session_id == steady_decode_.session_id && bucket_end == steady_decode_.bucket_end &&
         alloc_ctx == steady_decode_.max_ctx && bound_model_.session.kv_geometry == steady_decode_.kv_geometry &&
         work.round_width == steady_decode_.round_width && work.widest_round_rows == steady_decode_.widest_round_rows &&
         work.kv_format == steady_decode_.kv_format && work.kv_draft == steady_decode_.kv_draft &&
         work.force_kv_indexed == steady_decode_.force_kv_indexed && work.speculation == steady_decode_.speculation &&
         work.allow_host_compute == steady_decode_.allow_host_compute &&
         work.force_host_compute == steady_decode_.force_host_compute &&
         work.expert_group_size == steady_decode_.expert_group_size;
}

void UnifiedExecutionLoop::record_steady_decode(const plan::WorkBatch& work, const plan::RuntimeStateSnapshot& state) {
  steady_decode_.valid = false;
  if (!work.is_decode_round || !ctx_.decode_state_epoch || !ctx_.allocator || ctx_.allocator->active_phase() != 1) {
    return;
  }
  const uint64_t live_state_epoch = ctx_.decode_state_epoch();
  const uint64_t session_hash = ctx_.allocator->active_decode_layout_hash(work.session_id);
  if (live_state_epoch == 0 || session_hash == 0) return;
  const int64_t post_ctx = work.post_ctx();
  const int64_t alloc_ctx = std::max<int64_t>({post_ctx, work.max_ctx, 1});
  const int64_t active_ctx = std::clamp<int64_t>(post_ctx, 1, alloc_ctx);
  steady_decode_.valid = true;
  steady_decode_.state_epoch = live_state_epoch;
  steady_decode_.allocator_epoch = ctx_.allocator->epoch();
  steady_decode_.inputs_version = ctx_.allocator->inputs_version();
  steady_decode_.session_layout_hash = session_hash;
  steady_decode_.active_kv_indexed = ctx_.allocator->active_kv_indexed();
  steady_decode_.last_decode_resident_hash = ctx_.allocator->active_decode_resident_hash(work.session_id);
  steady_decode_.speeds_version = ctx_.speeds ? ctx_.speeds->version : 0;
  steady_decode_.heat_version = ctx_.expert_heat ? ctx_.expert_heat->version() : 0;
  steady_decode_.session_id = work.session_id;
  steady_decode_.bucket_end = work.decode_bucket_end(active_ctx, alloc_ctx);
  steady_decode_.max_ctx = alloc_ctx;
  steady_decode_.kv_geometry = bound_model_.session.kv_geometry;
  steady_decode_.round_width = work.round_width;
  steady_decode_.widest_round_rows = work.widest_round_rows;
  steady_decode_.kv_format = work.kv_format;
  steady_decode_.kv_draft = work.kv_draft;
  steady_decode_.force_kv_indexed = work.force_kv_indexed;
  steady_decode_.speculation = work.speculation;
  steady_decode_.allow_host_compute = work.allow_host_compute;
  steady_decode_.force_host_compute = work.force_host_compute;
  steady_decode_.expert_group_size = work.expert_group_size;
  steady_decode_.light_state = copy_light_decode_state(state);
}

std::optional<PreparedExecution> UnifiedExecutionLoop::try_steady_decode_launch(const plan::WorkBatch& work) {
  if (!bound() || !work.is_decode_round || ctx_.allocator->active_phase() != 1) return std::nullopt;
  sync_session(work, &bound_model_.session);
  drain_feedback(/*decode_round=*/true);

  plan::PlanRequest preq = active_decode_request(ctx_, &bound_model_, work);
  const bool reused_light = matches_steady_decode(work);
  if (reused_light) {
    preq.state = steady_decode_.light_state;
  } else if (ctx_.snapshot_state) {
    preq.state = ctx_.snapshot_state(work);
  }
  ctx_.allocator->fill_decode_identity(&preq.state, work.session_id);
  auto active = ctx_.planner->active_decode(preq, ctx_.allocator->active_decode_resident_hash(work.session_id));
  if (!active) return std::nullopt;
  PreparedExecution allocated;
  if (!ctx_.allocator->try_active_decode(
          allocate_request(ctx_, &bound_model_, active.get(), work, preq.state, {}), &allocated)) {
    return std::nullopt;
  }
  ctx_.planner->count_kept_round(*active);
  ++steps_planned_;
  ++borrowed_decode_launches_;
  if (allocated.already_active) ++steady_fast_path_hits_;
  if (!reused_light) record_steady_decode(work, preq.state);
  return allocated;
}

plan::PlanRequest UnifiedExecutionLoop::bound_request(const plan::WorkBatch& work) {
  sync_session(work, &bound_model_.session);
  plan::PlanRequest preq;
  preq.work = work;
  preq.bound_model = &bound_model_;
  preq.speeds = ctx_.speeds;
  preq.expert_heat = ctx_.expert_heat;
  preq.dense_cpu_fits = ctx_.dense_cpu_fits;
  preq.reusable_tree_manifest = ctx_.reusable_tree_manifest;
  preq.manifest_revision = ctx_.prompt_touch->version();
  preq.hand_plan_override = work.is_decode_round ? nullptr : ctx_.hand_plan_override;
  // A prompt on the bound layout over pageable expert groups is priced on its routes against the publishes it saves.
  preq.estimate_step_work = ctx_.estimate_step_work;
  preq.publish_overhead_ms = publish_overhead().ms;
  if (ctx_.snapshot_state) preq.state = ctx_.snapshot_state(work);
  ctx_.allocator->fill_decode_identity(&preq.state, work.session_id);
  return preq;
}

bool UnifiedExecutionLoop::decode_layout_published(const plan::WorkBatch& work) const {
  return bound() && !work.is_decode_round && ctx_.allocator->active_phase() == 1;
}

bool UnifiedExecutionLoop::decode_layout_bound(const plan::WorkBatch& work) const {
  return decode_layout_published(work) && ctx_.allocator->has_active_decode_session(work.session_id);
}

bool UnifiedExecutionLoop::prompt_on_bound_decode(const plan::WorkBatch& work, const plan::WorkBatch* first_round) {
  prompt_join_ms_ = -1.0;
  if (!decode_layout_published(work)) return false;
  plan::PlanRequest preq = bound_request(work);
  if (decode_layout_bound(work) && ctx_.planner->bound_decode_pass(preq)) return true;
  if (!first_round || !first_round->is_decode_round || first_round->session_id != work.session_id) return false;
  // The walk follows the host-tier facts the allocator binds a decode plan with, and the experts the rounds left on the
  // device; the layouts the published one serves name the weights it holds.
  (void)learn_expert_moves();
  ctx_.allocator->fill_snapshot(&preq.state, /*include_prefill_facts=*/true);
  ctx_.allocator->fill_decode_identity(&preq.state, work.session_id);
  ctx_.allocator->active_decode_layout_hashes(&preq.state.bound_layout_hashes);
  preq.build_manifest = manifest_builder(ctx_, bound_model_.session.kv_geometry);
  const auto joined = ctx_.planner->join_bound_decode(preq);
  if (!joined) return false;
  const double t0 = os::now_ms();
  sync_session(*first_round, &bound_model_.session);
  plan::RuntimeStateSnapshot state;
  if (ctx_.snapshot_state) state = ctx_.snapshot_state(*first_round);
  const PreparedExecution allocated =
      ctx_.allocator->prepare(allocate_request(ctx_, &bound_model_, joined.get(), *first_round, state,
                                               manifest_builder(ctx_, bound_model_.session.kv_geometry)));
  steady_decode_.valid = false;
  if (!allocated.ok || !ctx_.allocator->has_active_decode_session(work.session_id)) return false;
  ++steps_planned_;
  if (!allocated.already_active) {
    ++bound_layout_joins_;
    prompt_join_ms_ = std::max(0.0, os::now_ms() - t0);
  }
  return true;
}

std::optional<PreparedExecution> UnifiedExecutionLoop::try_bound_decode_launch(const plan::WorkBatch& work) {
  if (!bound() || !work.is_decode_round || ctx_.allocator->active_phase() != 1 ||
      !ctx_.allocator->has_active_decode_session(work.session_id))
    return std::nullopt;
  drain_feedback(/*decode_round=*/true);
  const plan::PlanRequest preq = bound_request(work);
  const auto kept = ctx_.planner->bound_decode(preq);
  if (!kept) return std::nullopt;
  PreparedExecution allocated;
  if (!ctx_.allocator->try_active_decode(allocate_request(ctx_, &bound_model_, kept.get(), work, preq.state, {}),
                                         &allocated))
    return std::nullopt;
  ++steps_planned_;
  ++borrowed_decode_launches_;
  if (allocated.already_active) ++steady_fast_path_hits_;
  // The rounds after it ask for the layout of the heat and prices as the prompt left them (active_decode): this one.
  ctx_.planner->keep_decode_layout(preq, ctx_.allocator->active_decode_resident_hash(work.session_id), kept,
                                   publish_overhead().ms);
  record_steady_decode(work, preq.state);
  return allocated;
}

PreparedStep UnifiedExecutionLoop::prepare_step(const plan::WorkBatch& work,
                                                const plan::PrefillPassLimitsReader& read_limits,
                                                PrefillPreview* preview) {
  return prepare(work, read_limits, preview, false);
}

PreparedExecution UnifiedExecutionLoop::prepare_decode_launch(const plan::WorkBatch& work) {
  auto step = prepare(work, {}, nullptr, true);
  if (!step.ok) {
    step.allocated.failure = step.failure;
    step.allocated.error = std::move(step.error);
  }
  return std::move(step.allocated);
}

PreparedStep UnifiedExecutionLoop::prepare(const plan::WorkBatch& work, const plan::PrefillPassLimitsReader& read_limits,
                                           PrefillPreview* preview, bool launch_only) {
  PreparedStep out;
  if (!bound()) {
    out.error = "UnifiedExecutionLoop::prepare_step: loop is not bound";
    return out;
  }

  // Keep BoundModelTree's SessionBinding synchronized with the active WorkBatch position & flags.
  sync_session(work, &bound_model_.session);

  // Stage 0: drain asynchronously collected ExecutionMetrics into HardwareSpeeds.
  drain_feedback(work.is_decode_round);

  // Stage 1: Read-only snapshot of live RuntimeState (current weights/KV layout + real VRAM/Pinned/RAM budgets).
  // Stage 2: Unified 2D offload planner — min [ move(R_cur -> P) + exec(P, work) + move(P -> decode_layout(post_ctx)) ].
  plan::PlanRequest preq = active_decode_request(ctx_, &bound_model_, work);
  // A prompt's split: the solve prices and Stage 2b binds one split, so seq_limits any split of the solve may read are
  // read here, at most once, before the solve, and frozen into the work both see; none is read after the solve, and a
  // decode round reads none.  Inputs that do not describe the work's rows are refused before anything is solved.
  const bool prompt_passes = work.prefill_passes && !work.is_decode_round;
  if (prompt_passes) {
    plan::PrefillPassInputs& in = *preq.work.prefill_passes;
    if (work.rows <= 0 || in.begin != work.pos_begin || in.end != work.pos_begin + int64_t(work.rows)) {
      out.failure = PrepareFailure::rejected;
      out.error = "prefill passes: inputs do not describe the work's rows";
      return out;
    }
    if (!in.limits && read_limits && split_may_read_limits(in)) in.limits = read_limits();
  }

  // Borrow only for a launch. Preview, metrics and general callers require a complete owning result.
  // Check the steady decode fast path BEFORE invoking expensive snapshot_state() (which copies session_resident_keys_,
  // calls kv_pool_usage(), and locks ledger_) whenever decode_state_epoch confirms engine-owned decode state is steady.
  bool snapshot_taken = false;
  if (launch_only && work.is_decode_round && ctx_.allocator->active_phase() == 1) {
    const bool reused_light = matches_steady_decode(work);
    if (reused_light) {
      preq.state = steady_decode_.light_state;
    } else {
      if (ctx_.snapshot_state) preq.state = ctx_.snapshot_state(work);
      snapshot_taken = true;
    }
    ctx_.allocator->fill_decode_identity(&preq.state, work.session_id);
    const auto active =
        ctx_.planner->active_decode(preq, ctx_.allocator->active_decode_resident_hash(work.session_id));
    if (active) {
      PreparedExecution fast_exec;
      if (ctx_.allocator->try_active_decode(
              allocate_request(ctx_, &bound_model_, active.get(), work, preq.state, {}), &fast_exec)) {
        ctx_.planner->count_kept_round(*active);
        ++steps_planned_;
        ++borrowed_decode_launches_;
        if (fast_exec.already_active) ++steady_fast_path_hits_;
        if (!reused_light) record_steady_decode(work, preq.state);
        out.allocated = std::move(fast_exec);
        out.ok = true;
        return out;
      }
      if (!snapshot_taken && ctx_.snapshot_state) {
        preq.state = ctx_.snapshot_state(work);
        snapshot_taken = true;
        ctx_.allocator->fill_decode_identity(&preq.state, work.session_id);
      }
    }
    // The bound layout does not serve this round.  One solved before the rounds since replaced its experts names others
    // than the device holds: it is solved anew.
    if (active && !learn_expert_moves()) {
      const plan::BuildManifestForRequestFn build_manifest =
          manifest_builder(ctx_, bound_model_.session.kv_geometry);
      ++steps_planned_;
      ++borrowed_decode_launches_;
      out.allocated = ctx_.allocator->prepare(
          allocate_request(ctx_, &bound_model_, active.get(), work, preq.state, build_manifest));
      if (out.allocated.already_active) ++steady_fast_path_hits_;
      out.ok = out.allocated.ok;
      out.error = out.allocated.error;
      out.failure = out.allocated.failure;
      if (out.ok) {
        ctx_.planner->count_kept_round(*active);
        record_steady_decode(work, preq.state);
      } else {
        steady_decode_.valid = false;
      }
      return out;
    }
  }

  // Capture shape-independent OS/driver memory facts once for this prefill prepare_step() scope so evaluating
  // candidate shapes in UnifiedPlanner::plan() and binding the first pass only queries prefill_carried_workspace(sh).
  PrefillBudgetScopeGuard prefill_budget_scope(ctx_.set_prefill_budget_scope, !work.is_decode_round);

  if (!snapshot_taken) {
    if (ctx_.snapshot_state) preq.state = ctx_.snapshot_state(work);
    snapshot_taken = true;
  }
  // A decode layout is first solved from the bound layout's own facts, as without the cache: where it is the bound
  // one, the round runs on it and what the rounds exchanged stays the backend's to tell (each ask waits for every round
  // in flight).  Only a layout to publish learns the exchanges first, and is solved from what the device holds.
  const bool moves_later = !preview && work.is_decode_round && ctx_.allocator->expert_cache_live() &&
                           ctx_.allocator->active_phase() == 1;
  if (!preview && !moves_later) (void)learn_expert_moves();
  const plan::RuntimeStateSnapshot& state = preq.state;
  ctx_.allocator->fill_snapshot(&preq.state, /*include_prefill_facts=*/!work.is_decode_round);
  complete_plan_request(ctx_, &preq);

  if (preview) {
    preview->evaluated_shapes.clear();
    preq.evaluated_shapes = &preview->evaluated_shapes;
    preq.candidate_shapes = preview->candidates;
    if (preview->quote_threads > 0) preq.quote_threads = preview->quote_threads;
    for (const auto& shape : preq.candidate_shapes) {
      if (!state.allow_layer_by_layer && shape.order == interfaces::ManifestOrder::layer_by_layer) {
        out.error = "backend does not support layer-by-layer prefill";
        out.failure = PrepareFailure::rejected;
        return out;
      }
    }
    int& cap = preq.state.max_prefill_rows;
    if (preview->max_sub_rows > 0 && (cap <= 0 || cap > preview->max_sub_rows)) cap = preview->max_sub_rows;
    if (preq.hand_plan_override && (!preq.candidate_shapes.empty() || preview->max_sub_rows > 0)) {
      out.error = "cannot combine a resource plan file with solve-plan shape constraints";
      out.failure = PrepareFailure::rejected;
      return out;
    }
  }

  const double t_plan0 = os::now_ms();
  out.plan = ctx_.planner->plan(preq);
  out.plan_ms = std::max(0.0, os::now_ms() - t_plan0);
  ++steps_planned_;
  if (moves_later && out.plan.ok) {
    PreparedExecution bound;
    if (ctx_.allocator->try_active_decode(allocate_request(ctx_, &bound_model_, &out.plan, preq.work, state, {}),
                                          &bound)) {
      out.allocated = std::move(bound);
      if (out.plan.cache_hit) ++steady_fast_path_hits_;
      record_steady_decode(work, state);
      out.ok = true;
      return out;
    }
    if (learn_expert_moves()) {
      ctx_.allocator->fill_snapshot(&preq.state, /*include_prefill_facts=*/false);
      out.plan = ctx_.planner->plan(preq);
      out.plan_ms = std::max(0.0, os::now_ms() - t_plan0);
    }
  }
  if (!out.plan.ok) {
    out.failure = PrepareFailure::rejected;
    out.error = out.plan.error;
    return out;
  }

  // Stage 2b: a prompt's passes (the split Generation executes): the real first pass binds, checked with the whole
  // cover first; a first pass narrower than the plan's binds alone, never the plan's width to be republished.
  // The work bound is the work solved (preq.work: the frozen limits included).
  out.bound_shape = out.plan.shape;
  if (prompt_passes) {
    const plan::PrefillPassInputs& in = *preq.work.prefill_passes;
    plan::PrefillPassSplit split;
    std::string err;
    // No reader: the limits a split of this solve may read were frozen above, so one that still needs them had no
    // reader and is refused (needs_limits), as without the freeze.
    const plan::PrefillSplitStatus st =
        plan::PrefillPassSplit::make(in, out.plan.shape, plan::PrefillPassLimitsReader{}, &split, &err);
    if (st != plan::PrefillSplitStatus::ok) {
      out.failure = PrepareFailure::rejected;
      out.error = err.empty() ? "prefill passes refused" : err;
      return out;
    }
    const plan::PrefillPass first = split.first();
    if (first.narrowed || first.order != out.plan.shape.order) {
      out.bound_shape = plan::prefill_pass_shape(first);
      preq.work.rows = first.rows;
      preq.work.prefill_passes.reset();
      sync_session(preq.work, &bound_model_.session);
    }
    out.passes = std::move(split);
  }
  if (preview) {
    out.ok = true;
    return out;
  }

  // Stage 3: PlanAllocator — resident delta migration + cached walk/StreamArena compilation (0 VMM in-pass).
  auto areq = allocate_request(ctx_, &bound_model_, &out.plan, preq.work, state, preq.build_manifest);
  areq.pass_shape = out.bound_shape;
  if (out.passes) {
    share_prompt_bind(*out.passes, out.passes->first().rows, &areq);
    ctx_.allocator->forget_refused_share(preq.work.session_id);
  }
  const double t_alloc0 = os::now_ms();
  out.allocated = ctx_.allocator->prepare(areq);
  out.allocate_ms = std::max(0.0, os::now_ms() - t_alloc0);
  if (!out.allocated.ok) {
    steady_decode_.valid = false;
    out.failure = out.allocated.failure;
    out.error = out.allocated.error;
    return out;
  }
  // The first swap also needs a solve. Until a swap has run, use the last decode solve
  // without charging it for the unrelated prefill-to-decode migration.
  if (work.is_decode_round && !out.allocated.already_active && publish_overhead().observed_swaps == 0)
    publish_overhead().ms = out.plan_ms;
  if (out.plan.cache_hit && out.allocated.already_active) {
    ++steady_fast_path_hits_;
  }
  if (work.is_decode_round) {
    record_steady_decode(work, state);
  } else {
    steady_decode_.valid = false;
  }
  out.ok = true;
  return out;
}

bool UnifiedExecutionLoop::learn_expert_moves() {
  const flyx_backend_api* api = ctx_.api;
  // (Under a prompt pass's plan no round ran on a cache since its publish, which learnt the moves before.)
  if (!api || !api->expert_cache_moves || !ctx_.bmodel || !ctx_.allocator->expert_cache_live() ||
      ctx_.allocator->active_phase() == 0)
    return false;
  std::vector<flyx_expert_move> moves(kExpertMovesRead);
  bool any = false;
  for (int more = 1; more > 0;) {
    uint32_t n = 0;
    more = api->expert_cache_moves(ctx_.bmodel, moves.data(), uint32_t(moves.size()), &n);
    if (more < 0) {
      // What the rounds moved past the moves read is unknown: the bound state is forgotten, so the next layout is
      // published whole (one planned on names the device no longer holds stays correct: the backend moves them back).
      ctx_.allocator->invalidate();
      return true;
    }
    any |= ctx_.allocator->exchange_residents(moves.data(), n);
  }
  return any;
}

size_t UnifiedExecutionLoop::drain_feedback(bool decode_round) {
  if (!ctx_.feedback_queue || !ctx_.speeds) return 0;
  size_t applied = 0;
  if (!decode_round) {
    applied = ctx_.feedback_queue->drain_into(ctx_.speeds);
    decode_drain_due_ = false;
  } else if (decode_drain_due_) {
    decode_drain_due_ = false;
    applied = ctx_.feedback_queue->drain_into(ctx_.speeds, kMaxDecodeDrain, /*allow_version_bump=*/false);
  }
  metrics_ingested_ += applied;
  return applied;
}

void UnifiedExecutionLoop::reply_ended() {
  decode_drain_due_ = true;
  drain_feedback(/*decode_round=*/true);
}

PreparedExecution UnifiedExecutionLoop::prepare_prefill_pass(const plan::WorkBatch& work,
                                                             const plan::UnifiedPlan& solved,
                                                             const plan::PrefillPass& pass,
                                                             const plan::PrefillPassSplit& split) {
  if (!pass_matches(work, solved, pass, split)) {
    PreparedExecution out;
    out.failure = PrepareFailure::rejected;
    out.error = "prefill pass does not match its bound work or plan";
    return out;
  }
  sync_session(work, &bound_model_.session);
  steady_decode_.valid = false;
  return ctx_.allocator->prepare(prefill_pass_request(work, solved, pass, split, bound_model_));
}

bool UnifiedExecutionLoop::pass_matches(const plan::WorkBatch& work, const plan::UnifiedPlan& solved,
                                        const plan::PrefillPass& pass, const plan::PrefillPassSplit& split) const {
  return bound() && solved.ok && solved.phase == 0 && !work.is_decode_round && pass.rows == work.rows &&
         pass.pos == work.pos_begin && split.inputs().begin <= pass.pos && pass.end() <= split.inputs().end;
}

PlanAllocator::CompilingAhead UnifiedExecutionLoop::compile_prefill_pass_ahead(const plan::WorkBatch& work,
                                                                               const plan::UnifiedPlan& solved,
                                                                               const plan::PrefillPass& pass,
                                                                               const plan::PrefillPassSplit& split) {
  if (!pass_matches(work, solved, pass, split)) return {};
  // The binding prepare_prefill_pass syncs to `work`, synced here on a copy: the pass now running keeps its own.
  interfaces::BoundModelTree bound = bound_model_;
  sync_session(work, &bound.session);
  AllocateRequest req = prefill_pass_request(work, solved, pass, split, bound);
  req.build_manifest_ahead = manifest_builder_ahead(ctx_, bound.session.kv_geometry);
  return ctx_.allocator->compile_ahead(req);
}

AllocateRequest UnifiedExecutionLoop::prefill_pass_request(const plan::WorkBatch& work, const plan::UnifiedPlan& solved,
                                                           const plan::PrefillPass& pass,
                                                           const plan::PrefillPassSplit& split,
                                                           const interfaces::BoundModelTree& bound) const {
  // The allocator has its own live tier facts. Only the engine's masks and granule size enter a bind.
  plan::RuntimeStateSnapshot state;
  if (ctx_.snapshot_state) state = ctx_.snapshot_state(work);
  auto req = allocate_request(ctx_, &bound, &solved, work, state, manifest_builder(ctx_, bound.session.kv_geometry));
  req.pass_shape = plan::prefill_pass_shape(pass);
  share_prompt_bind(split, pass.rows, &req);
  return req;
}

void UnifiedExecutionLoop::observe_rebalance(double transfer_ms, const PreparedStep& step) {
  if (!step.ok || step.allocated.already_active) return;
  // Only the residual is reusable. The next exchange has its own byte counts and transfer rates.
  const double extra = step.plan_ms + step.allocate_ms - transfer_ms;
  if (!std::isfinite(extra)) return;
  PublishOverhead& po = publish_overhead();
  po.ms += (extra - po.ms) / ++po.observed_swaps;
}

plan::RouterHits DecodeRoutes::since(const DecodeRoutes& prefix) const {
  if (prefix.rounds <= 0 || rounds <= prefix.rounds || generation_epoch != prefix.generation_epoch ||
      layout_epoch != prefix.layout_epoch || hits.size() != prefix.hits.size()) return {};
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

plan::PlanRequest UnifiedExecutionLoop::plan_request(const plan::WorkBatch& work) const {
  plan::PlanRequest r = make_plan_request(ctx_, &bound_model_, work);
  r.state = snapshot_runtime_state(ctx_, work);
  return r;
}

plan::RebalanceEval UnifiedExecutionLoop::evaluate_mid_decode_rebalance(
    const plan::WorkBatch& work, const DecodeRoutes& prefix, const DecodeRoutes& current,
    double remaining_rounds_cap) const {
  if (!bound() || !ctx_.speeds || !ctx_.expert_heat || ctx_.allocator->active_phase() != 1 ||
      ctx_.allocator->active_layers().empty()) return {};
  const auto held_out = current.since(prefix);
  // A layer with a live expert cache: its rounds bring in the experts they route to.
  const std::vector<int>& cache_layers = ctx_.allocator->expert_cache_live_layers();
  if (std::all_of(held_out.begin(), held_out.end(), [&](const auto& hits) {
        return std::find(cache_layers.begin(), cache_layers.end(), hits.first) != cache_layers.end();
      }))
    return {};
  plan::ExpertHeatTable preview_heat = *ctx_.expert_heat;
  const auto version = preview_heat.version();
  for (const auto& [layer, counts] : prefix.hits) preview_heat.observe_active_decode(layer, counts);
  if (preview_heat.version() == version) return {};

  plan::PlanRequest preq = make_plan_request(ctx_, &bound_model_, work);
  preq.state = snapshot_runtime_state(ctx_, work);
  const plan::RuntimeStateSnapshot& state = preq.state;
  preq.expert_heat = &preview_heat;

  const int64_t post_ctx = work.post_ctx();
  const plan::UnifiedPlan cand = ctx_.planner->solve_decode_layout(preq, post_ctx, /*use_cache=*/false);
  if (!cand.ok || cand.layout_hash == state.active_layout_hash) return {};

  // The solved layout owns its manifest, including the actual index mode and session binding.
  const int64_t active_ctx = std::max<int64_t>(post_ctx, 1);
  return plan::evaluate_mid_decode_rebalance(state.current_layers, cand, held_out, *ctx_.speeds,
                                             state.fixed_host_pageable_keys, active_ctx,
                                             ctx_.estimate_step_work, current.rounds - prefix.rounds,
                                             remaining_rounds_cap, publish_overhead().ms, prefix.validated_ms,
                                             cache_layers);
}

bool UnifiedExecutionLoop::expert_cache_takes_every_miss() const {
  if (!bound() || ctx_.allocator->active_phase() != 1 || !ctx_.allocator->expert_cache_live()) return false;
  const std::vector<int>& live = ctx_.allocator->expert_cache_live_layers();
  const std::vector<plan::LayerResidency2D>& layers = ctx_.allocator->active_layers();
  return !layers.empty() && std::all_of(layers.begin(), layers.end(), [&](const plan::LayerResidency2D& l) {
    return l.resident_experts >= l.total_experts || std::find(live.begin(), live.end(), l.physical_layer) != live.end();
  });
}

bool UnifiedExecutionLoop::sample_decode_round(double round_ms) {
  const uint64_t local_round = decode_round_counter_++;
  if (round_ms > 0.0) decode_cadence_.observe_round_ms(round_ms);
  bool granted = false;
  if (ctx_.feedback_queue) {
    // The stricter of the round-share floor and the event-overhead stride (the cadence controller keeps its own,
    // overhead-only meaning); a request's first round (graph capture, the decode publish) is never a sample.
    const uint64_t interval =
        std::max<uint64_t>(kMinDecodeSampleInterval, uint64_t(std::max(decode_cadence_.current_stride(), 1)));
    granted = ctx_.feedback_queue->claim_decode_sample(interval, /*eligible=*/local_round > 0);
  }
  decode_sample_open_ = granted;  // until push_decode_sample takes it or the next round's ask replaces it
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
    // A granted round goes through push_decode_sample, which closes the claim: a later push of it finds none.
    if (sample_decode_round(metrics.compute_ms)) push_decode_sample(metrics);
    return;
  }
  ctx_.feedback_queue->push(metrics);
}

}  // namespace flyx::exec
