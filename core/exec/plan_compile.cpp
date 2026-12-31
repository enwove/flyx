// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// PlanAllocator's compile: a plan's decisions on one pass's manifest, walked, packed and flattened for the backend, at
// its prepare or ahead of it (compile_ahead).
#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/exec/bound_weights.h"
#include "core/exec/plan_allocator.h"
#include "core/plan/dense_offload.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/request_walk.h"

namespace flyx::exec {
namespace {

// The scalar fields check_hand_plan_fit reads (cached entries keep these, not the walk's steps).
plan::WalkResult peak_fields(const plan::WalkResult& wr) {
  plan::WalkResult p;
  p.valid = wr.valid;
  p.peak_bytes = wr.peak_bytes;
  p.arena_peak_bytes = wr.arena_peak_bytes;
  p.held_peak_bytes = wr.held_peak_bytes;
  p.pageable_stage_bytes = wr.pageable_stage_bytes;
  p.host_peak_bytes = wr.host_peak_bytes;
  p.private_pageable_bytes = wr.private_pageable_bytes;
  p.stage_ring_bytes = wr.stage_ring_bytes;
  return p;
}

// The bound pass has the pass shape the plan's walk was solved for (its manifest request's pass, order and
// sub-batch). A decode round's row count is the round's, not the layout's; a plan without a manifest is own only when
// its hash, over its own shape, reproduced on the bound manifest.
bool solved_pass_shape(const plan::UnifiedPlan& p, const interfaces::ManifestRequest& mr) {
  if (p.phase == 1 || !p.manifest) return true;
  const interfaces::ManifestRequest& r = p.manifest_req;
  const int pass = (r.pass_rows > 0 && r.pass_rows < r.rows) ? r.pass_rows : r.rows;
  const int sub =
      (r.order == interfaces::ManifestOrder::layer_by_layer && r.sub_rows > 0 && r.sub_rows < pass) ? r.sub_rows : 0;
  return r.phase == mr.phase && r.order == mr.order && pass == mr.pass_rows && sub == mr.sub_rows;
}

// Every K/V and state object of the manifest that a plan places, the walk plan keeps on the device: nothing of them is
// pulled, written back or released by position (a position-invariant bind's condition, and a shared bind's).  State the
// session holds in its own memory (a drafter's ring) stays where it is under any plan, whatever its Keep.
bool keeps_state_on_device(const interfaces::ResourceManifest& manifest, const plan::WalkPlan& wp) {
  for (const auto& o : manifest.objects) {
    const bool state = o.kind == interfaces::ObjectKind::kv_exact || o.kind == interfaces::ObjectKind::kv_draft ||
                       o.kind == interfaces::ObjectKind::recurrent_state;
    const size_t id = size_t(o.id);
    if (!state || held_by_session(o.kind, o.owner.kind)) continue;
    if (o.bytes > 0 && id < wp.keep.size() && wp.keep[id] != plan::Keep::resident) return false;
  }
  return true;
}

}  // namespace

// One compile, step by step.  A step returns false with its outcome in made_ and out_.
class PlanAllocator::Compiler {
 public:
  Compiler(const PlanAllocator& allocator, const AllocateRequest& req, const BindAsk& ask, bool ahead,
           CompiledEntry& entry, PreparedExecution& out)
      : a_(allocator), req_(req), p_(*req.plan), ask_(ask), ahead_(ahead), entry_(entry), out_(out) {}

  Compile run() {
    if (take_manifest() && project() && walk_pass() && place_arena() && place_residents()) store();
    return made_;
  }

 private:
  bool refuse(const std::string& why) {
    out_.failure = PrepareFailure::rejected;
    out_.error = "PlanAllocator::prepare: " + why;
    made_ = Compile::refused;
    return false;
  }
  uint64_t round_up(uint64_t bytes) const { return plan::ceil_granules(bytes, granule_) * granule_; }

  bool take_manifest() {
    if (!req_.build_manifest) return refuse("missing build_manifest callback");
    const interfaces::ManifestRequest& mr = ask_.mr;
    planners_manifest_ = p_.manifest && plan::same_manifest_request(mr, p_.manifest_req);
    if (!planners_manifest_) {
      std::optional<interfaces::ResourceManifest> built =
          ahead_ ? req_.build_manifest_ahead(mr) : std::optional(req_.build_manifest(mr));
      if (!built) {
        made_ = Compile::needs_backend;
        return false;
      }
      built_ = std::move(*built);
    }
    manifest_ = planners_manifest_ ? p_.manifest.get() : &built_;
    // A refused manifest (a session geometry too small for the pass, a cache with no home, ...) binds nothing: it is
    // never "nothing to bind", which would leave the backend running the previous binding for this pass.
    if (!manifest_->refusal.empty()) return refuse("the model refused the pass's manifest: " + manifest_->refusal);
    if (!manifest_->objects.empty()) return true;
    // Nothing to bind: the backend keeps whatever it holds.
    out_.ok = true;
    out_.already_active = true;
    made_ = Compile::nothing_to_bind;
    return false;
  }

  // The plan's decisions on this pass's own manifest, by stable key, with the session's host-tier facts.
  bool project() {
    plan::HostTierFacts facts;
    facts.session_pinned_keys = &a_.session_pinned_keys_;
    facts.other_phase_off_gpu_keys = &a_.other_phase_off_gpu_keys_;
    facts.fixed = a_.has_fixed_host_tiers_;
    facts.fixed_pageable_keys = &a_.host_pageable_keys_;
    proj_ = plan::project_pass_walk_plan(plan::bind_source_of(p_, req_.shape(), req_.active_classes_mask), *manifest_,
                                         ask_.mr.kv_indexed, facts);
    if (!proj_.ok) return refuse(proj_.error);
    if (ask_.shared && !keeps_state_on_device(*manifest_, proj_.wp))
      return refuse("the pass keeps K/V or state off the device: no shared bind");
    // The plan's own walk plan on the pass shape it was solved for: anything else is another layout.
    own_shape_ = proj_.source == plan::ProjectionSource::own && solved_pass_shape(p_, ask_.mr);
    // The planner's decisions on its own shape keep its layout name (the steady decode fast path compares it); its
    // walk (peaks) is its own only under the classes it walked.
    planners_layout_ = proj_.same_as_source && own_shape_;
    planners_walk_ = planners_layout_ && (!p_.manifest || p_.walk_arena_mask == req_.active_classes_mask);
    return true;
  }

  plan::WalkOptions walk_options() const {
    plan::PassWalkContract contract;
    contract.phase = p_.phase;
    contract.active_classes_mask = req_.active_classes_mask;
    contract.vmm = req_.vmm_cost;
    contract.held_granule_bytes = req_.held_granule_bytes;
    contract.include_lent_in_arena = req_.include_lent_in_arena;
    contract.carried_prefill_bytes = ask_.carried_bytes;
    contract.stage_ring_floor_bytes = p_.stage_ring_floor_bytes;
    return plan::pass_walk_options(contract);
  }

  bool walk_pass() {
    const plan::WalkOptions options = walk_options();
    const bool planned = planners_manifest_ && planners_walk_ && p_.walk_result.valid &&
                         p_.walk_arena_mask == options.stream_arena_kind_mask &&
                         p_.walk_include_lent == options.include_lent_in_arena &&
                         p_.walk_granule_bytes == options.held_granule_bytes &&
                         p_.walk_carried_prefill_bytes == options.carried_prefill_bytes &&
                         p_.walk_result.stage_ring_floor_bytes == options.stage_ring_floor_bytes;
    walk_ = planned ? &p_.walk_result : &walked_;
    if (!planned) {
      walked_ = plan::walk(*manifest_, proj_.wp, options);
      // A decode walk plan of its own (projected or re-walked) stages the groups it leaves pageable for the same
      // rounds the planner priced, and holds its dense ring in place of the walk's arena share as the planner's walk
      // does; a prefill plan has neither.
      if (walked_.valid && p_.phase == 1) {
        walked_.pageable_stage_bytes =
            plan::decode_pageable_stage_bytes(*manifest_, proj_.wp, p_.pageable_stage_rounds);
        walked_.held_peak_bytes =
            plan::decode_ring_held_bytes(*manifest_, proj_.wp, walked_, cpu_fits_, options.held_granule_bytes);
      }
    }
    return walk_->valid || refuse(std::string("walk failed: ") + (walk_->error ? walk_->error : "invalid walk"));
  }

  bool place_arena() {
    // The decode pool's slots on this pass's manifest, by key (ids may differ across manifests).
    if (a_.decode_pool_) plan::bound_pool_on(*manifest_, *a_.decode_pool_, &slots_, &taken_);
    if (p_.phase == 1) {
      // A decode plan streams its dense layers through the dense ring, never through pieces of an arena: its arena is
      // the ring's two slots, placed above its slots below, where a prompt's arena takes the same granules
      // (prefill_arena_offset) while the decode is not bound.
      arena_.arena_bytes = plan::decode_ring_bytes(*manifest_, proj_.wp, cpu_fits_);
      return true;
    }
    plan::StreamArenaOptions options;
    options.object_kind_mask = req_.active_classes_mask;
    options.include_workspace = true;
    options.include_lent = ask_.key.include_lent;
    options.carried_prefill_bytes = ask_.carried_bytes;
    if (ask_.key.promote_to_decode) options.decode_layout = &slots_;
    arena_ = plan::plan_stream_arena(*manifest_, proj_.wp, *walk_, options);
    std::string why;
    if (!arena_.valid) return refuse("stream arena failed: " + (arena_.error.empty() ? "invalid arena" : arena_.error));
    return plan::validate_stream_arena(*manifest_, proj_.wp, *walk_, arena_, &why) ||
           refuse("stream arena failed: " + why);
  }

  // This pass's resident objects in the pool.
  bool place_residents() {
    take_residents();
    bound_pool();
    layout_ = p_.phase == 1 ? decode_layout() : prefill_layout();
    return layout_.valid || refuse("pool layout failed: " + layout_.error);
  }

  void take_residents() {
    residents_.fixed_va.assign(manifest_->objects.size(), 0);
    packable_.assign(manifest_->objects.size(), 0);
    for (const auto& o : manifest_->objects) {
      const size_t id = size_t(o.id);
      if (id >= proj_.wp.keep.size() || proj_.wp.keep[id] != plan::Keep::resident || o.bytes == 0) continue;
      residents_.objects.push_back(o.id);
      const bool weight = is_weight_object_kind(o.kind);
      if (weight && a_.fixed_va_weight_keys_.count(plan::object_key_of(o)) == 0) {
        packable_[id] = 1;
        packable_bytes_ += plan::align_pool_slot(o.bytes);
      } else {
        residents_.fixed_va[id] = 1;
        if (weight) fixed_weights_ += round_up(o.bytes);
      }
    }
  }

  // What the pool holds packed, and where it may end: soft_ceil_ before a slot that stays is moved, hard_ceil_ at all.
  void bound_pool() {
    const uint64_t prev_end = round_up(taken_.end_bytes);
    floor_ = plan::align_pool_slot(arena_.arena_bytes);
    packed_ = round_up(floor_ + packable_bytes_);
    // The walk prices a dense pool plus the current session's active KV spans, workspace and staging.
    // Keeping old offsets spends *additional* pages on holes. Only the walk's spare granules can pay for
    // those, even when the previous decode already mapped them. A zero budget means no ceiling supplied.
    compact_need_ = std::max(plan::walk_device_need(*walk_), packed_ + fixed_weights_);
    const uint64_t spare = ask_.limit - std::min(ask_.limit, compact_need_);
    // A decode pool's room (in the limit) counts as spare, so its hard ceiling is at least packed_ + room where the
    // walk fills its budget; with no budget supplied, the room is anchored to what this plan packs, so that swap after
    // swap the pool never grows past it.
    hard_ceil_ = ask_.limit ? packed_ + spare / granule_ * granule_
                            : std::max(prev_end, ask_.room ? round_up(packed_ + ask_.room) : packed_);
    soft_ceil_ = std::clamp(prev_end, packed_, hard_ceil_);
  }

  // Holes and tail first within soft_ceil_, then within hard_ceil_, before any slot that stays is moved; the ring goes
  // above the slots, inside both.
  plan::PoolLayout decode_layout() {
    const auto below_ring = [&](uint64_t ceil) { return ceil - std::min(ceil, floor_); };
    plan::PoolLayout layout = slots_.slots.empty()
                                  ? plan::build_pool_layout(*manifest_, residents_)
                                  : plan::update_pool_layout(*manifest_, residents_, &slots_, below_ring(soft_ceil_),
                                                             below_ring(hard_ceil_));
    if (!layout.valid) return layout;
    arena_.move_to(plan::align_pool_slot(layout.end_bytes));
    layout.dual_copy_bytes = 0;
    layout.dual_copy_boundary = 0;
    const plan::WalkPlan& wp = proj_.wp;
    for (plan::PoolSlotLayout& s : layout.slots) {
      const size_t id = size_t(s.object_id);
      s.dual_copy = !(id < wp.ownership.size() && wp.ownership[id] == plan::OwnershipPolicy::single_copy) &&
                    !(id < wp.host_tier.size() && wp.host_tier[id] == int8_t(FLYX_RES_HOST_NONE));
      if (!s.dual_copy) continue;
      layout.dual_copy_bytes += s.bytes;
      layout.dual_copy_boundary = std::max(layout.dual_copy_boundary, s.offset + s.bytes);
    }
    return layout;
  }

  plan::PoolLayout prefill_layout() {
    const plan::PoolLayout* slots = slots_.slots.empty() ? nullptr : &slots_;
    if (const std::optional<uint64_t> at = arena_beside_slots()) {
      arena_.move_to(*at);
      return plan::build_prefill_resident_slots(*manifest_, residents_, 0, slots, soft_ceil_, hard_ceil_);
    }
    if (ask_.key.prefill_arena_floor > floor_ && ask_.key.prefill_arena_floor <= hard_ceil_ - packable_bytes_) {
      // Start the weights above the solved arena on every pass that can afford it. A shorter pass then keeps
      // the wider one's offsets instead of shifting every displaced weight down by the space its rows gave back.
      // Only the slots move. The actual arena and packed size still charge the gap as optional padding.
      floor_ = ask_.key.prefill_arena_floor;
      soft_ceil_ = std::max(soft_ceil_, round_up(floor_ + packable_bytes_));
    }
    if (slots && hard_ceil_ > soft_ceil_) soft_ceil_ = std::clamp(stationary_end(), soft_ceil_, hard_ceil_);
    return plan::build_prefill_resident_slots(*manifest_, residents_, floor_, slots, soft_ceil_, hard_ceil_);
  }

  // Where the arena goes so that nothing moves: every weight the pass keeps has its decode slot and the slots leave the
  // arena a range, so the pass reads them there and the decode after it finds them.  The slots of weights only the
  // decode reads (a drafter's) are taken too, though this manifest lacks them.
  std::optional<uint64_t> arena_beside_slots() const {
    size_t without_slot = size_t(std::count(packable_.begin(), packable_.end(), uint8_t(1)));
    for (const plan::PoolSlotLayout& s : slots_.slots) without_slot -= packable_[size_t(s.object_id)];
    if (without_slot != 0) return std::nullopt;
    return plan::prefill_arena_offset(taken_, packable_, floor_, hard_ceil_);
  }

  // The pool's end with every decode slot above the arena that stays left where it is.  When displaced decode slots
  // (below floor_) plus newly promoted prefill residents exceed the interior bytes freed above floor_, that appends
  // the excess above the decode pool's end; a ceiling there avoids try_slide_under's full-pool cascade when the GPU has
  // ample free room (e.g. dense/roomy models), while the hard one keeps tight pools clamped.
  uint64_t stationary_end() const {
    std::vector<uint8_t> incoming = packable_;
    uint64_t displaced = 0, freed = 0;
    for (const plan::PoolSlotLayout& s : slots_.slots) {
      const size_t id = size_t(s.object_id);
      incoming[id] = 0;
      if (s.offset < floor_ && packable_[id]) displaced += plan::align_pool_slot(s.bytes);
      if (s.offset >= floor_ && !packable_[id]) freed += plan::align_pool_slot(s.bytes);
    }
    for (int id : residents_.objects)
      if (incoming[size_t(id)]) displaced += plan::align_pool_slot(manifest_->objects[size_t(id)].bytes);
    return displaced > freed ? round_up(taken_.end_bytes + (displaced - freed)) : 0;
  }

  void store() {
    const plan::WalkPlan& wp = proj_.wp;
    const interfaces::ManifestRequest& mr = ask_.mr;
    const uint64_t end = std::max(layout_.end_bytes, arena_.pool_offset + arena_.arena_bytes);
    if (const uint64_t mapped = round_up(end); mapped > packed_)
      entry_.padded_need = compact_need_ + std::min(mapped - packed_, UINT64_MAX - compact_need_);
    entry_.flat = plan::flatten_resource_plan(*manifest_, *walk_, mr, 0, nullptr, &wp, &arena_, &layout_,
                                              p_.phase == 0 && !slots_.slots.empty() ? &slots_ : nullptr,
                                              ask_.key.promote_to_decode);
    if (p_.phase == 1) entry_.decode_pool = pool_of(*manifest_, layout_, end);
    entry_.weights = bound_weights(*manifest_, entry_.flat, a_.active_weights_);
    entry_.projected = !own_shape_;
    entry_.retiered = proj_.retiered;
    entry_.source = proj_.source;
    entry_.missing = proj_.missing;
    // A walk plan or shape the planner did not hash is named by its own layout.
    entry_.layout_hash =
        planners_layout_ ? p_.layout_hash
                         : plan::pass_layout_hash(*manifest_, wp,
                                                  plan::HandPlanShape{mr.rows, mr.order, mr.sub_rows, mr.pass_rows},
                                                  p_.phase, req_.active_classes_mask, mr.kv_indexed);
    // Every prefill pass: its budgets are live. A decode round: only a walk the planner did not choose (its own was
    // solved against the steady decode budgets, and a steady round must not query).
    entry_.recheck_peaks = p_.phase == 0 || !planners_walk_;
    entry_.peaks = peak_fields(*walk_);
    entry_.pos_invariant = walk_->resident_spans.empty() && keeps_state_on_device(*manifest_, wp);
    for (const auto& o : manifest_->objects) {
      const size_t id = size_t(o.id);
      if (id >= wp.keep.size() || wp.keep[id] != plan::Keep::host_read) continue;
      (plan::host_copy_pageable(wp, id) ? entry_.pageable_host_keys : entry_.host_read_keys)
          .push_back(plan::object_key_of(o));
    }
  }

  const PlanAllocator& a_;
  const AllocateRequest& req_;
  const plan::UnifiedPlan& p_;
  const BindAsk& ask_;
  const bool ahead_;  // on compile_ahead's thread: no backend call
  CompiledEntry& entry_;
  PreparedExecution& out_;
  Compile made_ = Compile::entry;
  const uint64_t granule_ = ask_.key.granule_bytes > 0 ? ask_.key.granule_bytes : (2ull << 20);

  interfaces::ResourceManifest built_;
  const interfaces::ResourceManifest* manifest_ = nullptr;  // the planner's or built_
  bool planners_manifest_ = false;
  plan::PassProjection proj_;
  bool own_shape_ = false, planners_layout_ = false, planners_walk_ = false;
  const std::vector<plan::DenseCpuFit> no_fits_;
  const std::vector<plan::DenseCpuFit>& cpu_fits_ = req_.dense_cpu_fits ? *req_.dense_cpu_fits : no_fits_;
  plan::WalkResult walked_;
  const plan::WalkResult* walk_ = nullptr;  // the planner's or walked_

  // The bound decode pool on manifest_: the slots of the weights it knows, and every slot (object -1: only the decode
  // reads it).
  plan::PoolLayout slots_, taken_;
  plan::StreamArenaPlan arena_;
  plan::PoolLayoutRequest residents_;
  std::vector<uint8_t> packable_;  // by object: a resident weight without an address of its own
  uint64_t packable_bytes_ = 0, fixed_weights_ = 0;
  uint64_t floor_ = 0;         // the arena's end from the pool's base, or its ring's bytes
  uint64_t packed_ = 0;        // the pool without a hole
  uint64_t compact_need_ = 0;  // the pass's device bytes with it so
  uint64_t soft_ceil_ = 0, hard_ceil_ = 0;
  plan::PoolLayout layout_;
};

PlanAllocator::Compile PlanAllocator::compile(const AllocateRequest& req, const BindAsk& ask, bool ahead,
                                              CompiledEntry& compiled, PreparedExecution& out) const {
  return Compiler(*this, req, ask, ahead, compiled, out).run();
}

PlanAllocator::CompilingAhead PlanAllocator::compile_ahead(const AllocateRequest& req) {
  join_ahead();
  ahead_.clear();
  if (!req.plan || !req.plan->ok || req.plan->phase != 0 || !req.api || !req.bmodel ||
      !flyx_backend_has_resource_plan(req.api) || !req.build_manifest || !req.build_manifest_ahead)
    return {};
  // The binds prepare(req) would ask for now; it asks again.
  const std::optional<plan::PrefillBudgets> live =
      req.budget_for_shape ? req.budget_for_shape(req.shape()) : std::nullopt;
  const plan::PrefillBudgets* const budgets = live ? &*live : nullptr;
  auto work = std::make_unique<AheadWork>();
  work->req = req;
  work->req.bound_model = nullptr;  // the asks carry the manifest requests built from the caller's binding
  work->epoch = epoch_;
  const auto served = [&](const BindAsk& ask) { return active_bind(ask) || cached(ask); };
  // prepare()'s order: the prompt's shared bind where it is tried, and the pass's own should that be refused.
  if (std::optional<BindAsk> shared = shared_ask(req, budgets)) {
    if (served(*shared)) return {};
    work->asks.push_back(std::move(*shared));
  }
  BindAsk own = ask_for(req, budgets, /*shared=*/false);
  if (!served(own)) work->asks.push_back(std::move(own));
  if (work->asks.empty()) return {};
  try {
    ahead_thread_ = std::thread([this, work = std::move(work)] { run_ahead(*work); });
  } catch (...) {
    return {};  // no thread to start: the pass's prepare compiles its bind itself
  }
  return CompilingAhead(this);
}

void PlanAllocator::join_ahead() {
  if (ahead_thread_.joinable()) ahead_thread_.join();
}

void PlanAllocator::run_ahead(const AheadWork& work) {
  try {
    for (const BindAsk& ask : work.asks) {
      CompiledAhead done;
      done.key = ask.key;
      done.limit = ask.limit;
      done.epoch = work.epoch;
      PreparedExecution out;
      const Compile made = compile(work.req, ask, /*ahead=*/true, done.entry, out);
      if (made != Compile::entry && made != Compile::refused) return;  // compiled at its prepare
      done.refused = made == Compile::refused;
      done.failure = out.failure;
      done.error = std::move(out.error);
      ahead_.push_back(std::move(done));
      if (!ask.shared || made == Compile::entry) return;  // a shared bind refused: the pass's own is next
    }
  } catch (...) {
    // Whatever throws here throws again where its prepare compiles it.
  }
}

std::optional<PlanAllocator::Compile> PlanAllocator::take_ahead(const BindAsk& ask, CompiledEntry& compiled,
                                                                PreparedExecution& out) {
  for (auto it = ahead_.begin(); it != ahead_.end(); ++it) {
    if (it->key != ask.key || it->limit != ask.limit || it->epoch != epoch_) continue;
    ++ahead_hits_;
    const Compile made = it->refused ? Compile::refused : Compile::entry;
    if (it->refused) {
      out.failure = it->failure;
      out.error = std::move(it->error);
    } else {
      compiled = std::move(it->entry);
    }
    ahead_.erase(it);
    return made;
  }
  return std::nullopt;
}

}  // namespace flyx::exec
