// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/plan_allocator.h"

#include <algorithm>
#include <bit>
#include <utility>

#include "core/exec/bound_weights.h"
#include "core/plan/manifest_objects.h"

namespace flyx::exec {
namespace {

// splitmix64 finalizer of each word, folded in order (CompileKey has many small, correlated fields).
uint64_t mix(uint64_t h, uint64_t v) {
  v += 0x9e3779b97f4a7c15ull;
  v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
  v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
  v ^= v >> 31;
  return (h ^ v) * 0x100000001b3ull + (h >> 29);
}

bool fits(const plan::WalkResult& peaks, const plan::PrefillBudgets& b) {
  static const interfaces::ResourceManifest kNoManifest;
  return plan::check_hand_plan_fit(peaks, kNoManifest, b, nullptr);
}

// What projection reads of the plan beyond layout_hash and the bound manifest's request (CompileKey holds both).  The
// request's shape is read only for a plan without a manifest, recognized by its hash over that shape: a plan with one
// serves a prompt's first pass (under the whole prompt's shape) and the passes after it alike.  The explicit origin is
// part of it: a manual plan and an automatic twin with identical content project differently (moves_off completion), so
// the compile cache must never serve one's bound walk for the other.
uint64_t source_signature(const plan::UnifiedPlan& p, const plan::HandPlanShape& shape) {
  uint64_t h = mix(0x51ed27cbe1f00d5ull, p.walk_plan.keep.size());
  h = mix(h, uint64_t(p.manual_origin ? 1 : 0));
  if (!p.manifest) {
    h = mix(h, uint64_t(uint32_t(shape.rows)) | (uint64_t(uint32_t(shape.pass_rows)) << 32));
    h = mix(h, uint64_t(uint32_t(shape.sub_rows)) | (uint64_t(shape.order) << 32));
  } else {
    const interfaces::ManifestRequest& r = p.manifest_req;
    h = mix(h, 1 + p.manifest->objects.size());
    h = mix(h, uint64_t(uint32_t(r.rows)) | (uint64_t(uint32_t(r.pass_rows)) << 32));
    h = mix(h, uint64_t(uint32_t(r.sub_rows)) | (uint64_t(r.order) << 32) | (uint64_t(r.phase) << 40));
  }
  // The rounds a decode plan's pageable expert stage is priced for: part of the peaks a walk of its own states.
  if (p.pageable_stage_rounds.round_rows > 0) {
    h = mix(h, uint64_t(uint32_t(p.pageable_stage_rounds.round_rows)));
    for (const auto& [layer, top_k] : p.pageable_stage_rounds.top_k_by_layer)
      h = mix(h, uint64_t(uint32_t(layer)) | (uint64_t(uint32_t(top_k)) << 32));
  }
  return h;
}

// A shared bind sizes the pass at the prompt's end. With prompt_begin it maps the K/V of the entire prompt
// once, including a narrower final pass. Each pass still runs at its own position and with its own row count.
interfaces::ManifestRequest manifest_request(const AllocateRequest& req, const plan::UnifiedPlan& p,
                                             bool shared = false) {
  const auto& shape = req.shape();
  const bool decode = p.phase == 1;
  const int pass_rows = (shape.pass_rows > 0 && shape.pass_rows < shape.rows) ? shape.pass_rows : shape.rows;
  const int sub_rows = (shape.order == interfaces::ManifestOrder::layer_by_layer && shape.sub_rows > 0 &&
                        shape.sub_rows < pass_rows)
                           ? shape.sub_rows
                           : 0;
  const int rows = decode ? 1 : pass_rows;
  const interfaces::ManifestOrder order = decode ? interfaces::ManifestOrder::pass_by_pass : shape.order;
  const int sub = decode ? 0 : sub_rows;
  const int64_t pos0 = std::max<int64_t>(req.work.pos_begin, 0);
  const int64_t ctx = std::max<int64_t>(req.work.max_ctx, pos0 + std::max(req.work.rows, 1));
  const bool kv_indexed = decode && p.kv_indexed;

  interfaces::ManifestRequest mr;
  if (req.bound_model && req.bound_model->valid()) {
    mr = req.bound_model->make_request(rows, decode, order, sub, rows);
  } else {
    mr.phase = decode ? interfaces::ManifestPhase::decode : interfaces::ManifestPhase::prefill;
    mr.order = order;
    mr.rows = rows;
    mr.pass_rows = rows;
    mr.sub_rows = sub;
    mr.session_id = req.work.session_id;
    mr.round_rows = decode ? std::max(1, 1 + req.work.round_width) : 1;
    mr.speculation = req.work.speculation;
    mr.kv_format = req.work.kv_format;
    mr.kv_draft = req.work.kv_draft;
    mr.expert_group = req.work.expert_group_size > 0 ? req.work.expert_group_size : 8;
    // A binding without a model tree is still the session's: its caches are sized on its geometry, never the static
    // sizing in its place.
    if (req.bound_model) mr.kv_geometry = req.bound_model->session.kv_geometry;
  }
  if (decode && p.manifest && p.manifest_req.phase == interfaces::ManifestPhase::decode) {
    // Reuse the decode planner's active-bucket position so demand-paged resident_spans match and
    // plan::same_manifest_request hits.
    mr.pos_begin = p.manifest_req.pos_begin;
    mr.context = std::max(ctx, p.manifest_req.context);
  } else if (decode) {
    const int dec_rows = std::max(1, 1 + req.work.round_width);
    const int64_t bucket_end = req.work.decode_bucket_end(req.work.post_ctx(), ctx);
    mr.pos_begin = (bucket_end < ctx) ? std::max<int64_t>(bucket_end - dec_rows, 1)
                                      : std::max<int64_t>(ctx - dec_rows, 0);
    mr.context = ctx;
  } else {
    mr.pos_begin = shared ? req.prompt_end - rows : pos0;
    mr.context = shared ? std::max(ctx, req.prompt_end) : ctx;
    if (shared) mr.prompt_begin = req.prompt_begin;
  }
  mr.kv_indexed = kv_indexed;
  return mr;
}

// Whether a prefill pass shares its prompt's bind: every row of it in a prompt of more rows.
bool shares_prompt_bind(const AllocateRequest& req, const plan::UnifiedPlan& p) {
  if (p.phase != 0 || req.prompt_end <= 0) return false;
  const interfaces::ManifestRequest own = manifest_request(req, p);
  return own.rows > 0 && req.prompt_begin <= own.pos_begin && own.pos_begin + own.rows <= req.prompt_end &&
         req.prompt_end - req.prompt_begin > own.rows;
}

}  // namespace

std::vector<flyx_expert_cache_layer> expert_cache_layers(const flyx_backend_api& api, flyx_bmodel* m) {
  std::vector<flyx_expert_cache_layer> layers;
  uint32_t n = 0;
  if (!api.expert_cache_layers || api.expert_cache_layers(m, nullptr, 0, &n) != 0 || n == 0) return layers;
  layers.resize(n);
  if (api.expert_cache_layers(m, layers.data(), n, &n) != 0) layers.clear();
  return layers;
}

// The key compares every field; the hash mixes the ones that differ between the plans of one cache.
size_t PlanAllocator::CompileKeyHash::operator()(const CompileKey& k) const noexcept {
  uint64_t h = 0x84222325cbf29ce4ull;
  for (uint64_t v : {k.layout_hash, k.source_sig, uint64_t(k.phase), uint64_t(k.rows), uint64_t(k.round_rows),
                     uint64_t(k.context), uint64_t(k.pos_begin), uint64_t(k.prompt_begin), k.session_id,
                     k.inputs_version, k.decode_pool_hash})
    h = mix(h, v);
  return size_t(h);
}

PlanAllocator::CompileKey PlanAllocator::make_key(const AllocateRequest& req, const plan::UnifiedPlan& p,
                                                  const interfaces::ManifestRequest& mr,
                                                  uint64_t carried_prefill_bytes) const {
  CompileKey k;
  k.bm = req.bmodel;
  k.layout_hash = p.layout_hash;
  k.source_sig = source_signature(p, req.shape());
  k.phase = mr.phase;
  k.order = mr.order;
  k.rows = mr.rows;
  k.pass_rows = mr.pass_rows;
  k.sub_rows = mr.sub_rows;
  k.context = mr.context;
  k.pos_begin = mr.pos_begin;
  k.prompt_begin = mr.prompt_begin;
  k.session_id = mr.session_id;
  k.kv_geometry = kv_geometries_.key_of(mr.kv_geometry);
  k.round_rows = mr.round_rows;
  k.speculation = mr.speculation;
  k.kv_draft = mr.kv_draft;
  k.kv_indexed = mr.kv_indexed;
  k.kv_format = mr.kv_format;
  k.expert_group = mr.expert_group;
  k.active_classes_mask = req.active_classes_mask;
  k.include_lent = (p.phase == 0) && req.include_lent_in_arena;
  k.granule_bytes =
      (req.vmm_cost && req.vmm_cost->granule_bytes > 0) ? req.vmm_cost->granule_bytes : req.held_granule_bytes;
  k.has_vmm = req.vmm_cost.has_value();
  if (req.vmm_cost) {
    k.vmm_map_bits = std::bit_cast<uint64_t>(req.vmm_cost->map_ms_per_granule);
    k.vmm_unmap_bits = std::bit_cast<uint64_t>(req.vmm_cost->unmap_ms_per_granule);
    k.vmm_access_bits = std::bit_cast<uint64_t>(req.vmm_cost->access_ms_per_granule);
  }
  k.carried_prefill_bytes = carried_prefill_bytes;
  if (p.phase == 0 && p.shape.rows > mr.rows && p.walk_result.valid)
    k.prefill_arena_floor =
        plan::align_pool_slot(p.walk_result.stream_arena_bytes);
  k.stage_ring_floor_bytes = p.phase == 0 ? p.stage_ring_floor_bytes : 0;
  k.inputs_version = inputs_version_;
  // Only prefill passes emit clobbers[] / promotions against the live decode pool layout; decode plans key by their
  // own layout_hash so returning to a previously compiled decode layout hits the cache even across invalidations.
  k.decode_pool_hash = (p.phase == 0) ? decode_pool_hash() : 0;
  // Only the final pass can leave pulls in decode slots. A shared bind can serve it only if the last full pass
  // on its grid reaches the prompt's end. A cut can start another grid of the same width.
  const int64_t left = req.prompt_end - std::max<int64_t>(req.work.pos_begin, 0);
  k.promote_to_decode = k.decode_pool_hash != 0 && (mr.prompt_begin < 0 || (mr.rows > 0 && left % mr.rows == 0));
  return k;
}

bool PlanAllocator::CompileKey::same_decode_base(const CompileKey& o) const noexcept {
  return bm == o.bm && phase == interfaces::ManifestPhase::decode && o.phase == interfaces::ManifestPhase::decode &&
         order == o.order && speculation == o.speculation && kv_draft == o.kv_draft && kv_indexed == o.kv_indexed &&
         kv_format == o.kv_format && expert_group == o.expert_group && active_classes_mask == o.active_classes_mask &&
         granule_bytes == o.granule_bytes && has_vmm == o.has_vmm && vmm_map_bits == o.vmm_map_bits &&
         vmm_unmap_bits == o.vmm_unmap_bits && vmm_access_bits == o.vmm_access_bits &&
         inputs_version == o.inputs_version;
}

uint64_t PlanAllocator::device_limit(const AllocateRequest& req, uint64_t live, uint64_t room) {
  const uint64_t ceiling = req.device_budget_ceiling_bytes;
  const uint64_t limit = live && ceiling ? std::min(live, ceiling) : std::max(live, ceiling);
  return limit ? limit + std::min(room, UINT64_MAX - limit) : 0;
}

PlanAllocator::BindAsk PlanAllocator::ask_for(const AllocateRequest& req, const plan::PrefillBudgets* budgets,
                                              bool shared) const {
  const plan::UnifiedPlan& p = *req.plan;
  BindAsk ask;
  ask.shared = shared;
  ask.mr = manifest_request(req, p, shared);
  ask.carried_bytes = p.phase == 0 && budgets ? budgets->carried_prefill_bytes : 0;
  ask.key = make_key(req, p, ask.mr, ask.carried_bytes);
  ask.room = p.phase == 1 ? decode_pool_fragment_bytes_ + p.lent_graph_bytes : 0;
  ask.limit = device_limit(req, budgets ? budgets->device_bytes : 0, ask.room);
  return ask;
}

const PlanAllocator::ActiveEntry* PlanAllocator::active_bind(const BindAsk& ask) const {
  if (!active_valid_) return nullptr;
  const auto serves = [&](const ActiveEntry& e) {
    if (ask.limit && e.padded_need > ask.limit) return false;
    return e.key == (e.key.pos_begin == kAnyPos ? any_position(ask.key) : ask.key);
  };
  if (serves(active_)) return &active_;
  if (active_phase_ != 1 || ask.key.phase != interfaces::ManifestPhase::decode) return nullptr;
  const auto it = std::find_if(active_decode_keys_.begin(), active_decode_keys_.end(), serves);
  return it != active_decode_keys_.end() ? &*it : nullptr;
}

void PlanAllocator::already_bound(const ActiveEntry& bound, PreparedExecution& out) {
  ++fast_path_skips_;
  out.ok = true;
  out.already_active = true;
  out.layout_hash = bound.layout_hash;
}

bool PlanAllocator::is_active_cache_key(const CompileKey& k) const noexcept {
  if (!active_valid_) return false;
  if (k == active_.key) return true;
  if (active_phase_ == 1) {
    for (const ActiveEntry& e : active_decode_keys_)
      if (k == e.key) return true;
  }
  return false;
}

void PlanAllocator::evict_lru_if_full() {
  while (cache_.size() >= kCompileCacheCap) {
    auto victim = cache_.end();
    auto fallback = cache_.end();
    for (auto cit = cache_.begin(); cit != cache_.end(); ++cit) {
      if (fallback == cache_.end() || cit->second.last_used < fallback->second.last_used) fallback = cit;
      if (!is_active_cache_key(cit->first) &&
          (victim == cache_.end() || cit->second.last_used < victim->second.last_used)) {
        victim = cit;
      }
    }
    cache_.erase(victim != cache_.end() ? victim : fallback);
  }
}

bool PlanAllocator::keeps_every_expert() const noexcept {
  if (!active_valid_ || active_phase_ != 1) return false;
  bool experts = false;
  for (const plan::LayerResidency2D& l : active_layers_) {
    if (l.total_experts <= 0) continue;
    if (l.resident_experts < l.total_experts) return false;
    experts = true;
  }
  return experts;
}

const PlanAllocator::ActiveEntry* PlanAllocator::decode_session(uint64_t session_id) const noexcept {
  if (!active_valid_ || active_phase_ != 1) return nullptr;
  if (active_.key.session_id == session_id) return &active_;
  for (const ActiveEntry& e : active_decode_keys_)
    if (e.key.session_id == session_id) return &e;
  return nullptr;
}

bool PlanAllocator::has_active_decode_session(uint64_t session_id) const noexcept {
  return decode_session(session_id) != nullptr;
}

uint64_t PlanAllocator::active_decode_layout_hash(uint64_t session_id) const noexcept {
  const ActiveEntry* const e = decode_session(session_id);
  return e ? e->layout_hash : 0;
}

void PlanAllocator::active_decode_layout_hashes(std::vector<uint64_t>* out) const {
  out->clear();
  if (!active_valid_ || active_phase_ != 1) return;
  out->push_back(active_.layout_hash);
  for (const ActiveEntry& e : active_decode_keys_)
    if (e.layout_hash != active_.layout_hash) out->push_back(e.layout_hash);
}

uint64_t PlanAllocator::active_decode_resident_hash(uint64_t session_id) const noexcept {
  const ActiveEntry* const e = decode_session(session_id);
  return e ? e->resident_hash : last_decode_resident_keys_.hash();
}

namespace {
// Puts `b` where `a` alone is in the set, and the other way round.  Returns whether the set changed.
bool exchange_keys(plan::KeySet* set, uint64_t a, uint64_t b) {
  const bool has_a = set->count(a) != 0;
  if (has_a == (set->count(b) != 0)) return false;
  set->erase(has_a ? a : b);
  set->insert(has_a ? b : a);
  return true;
}
}  // namespace

bool PlanAllocator::exchange_residents(const flyx_expert_move* moves, size_t n) {
  if (n == 0 || (active_valid_ && active_phase_ != 1)) return false;
  // Each of these is shared with the plans bound on it (CompiledEntry): changed in copies, never in place.
  std::shared_ptr<DecodePool> pool = decode_pool_ ? std::make_shared<DecodePool>(*decode_pool_) : nullptr;
  std::shared_ptr<plan::ActiveWeightLayout> weights =
      active_weights_ ? std::make_shared<plan::ActiveWeightLayout>(*active_weights_) : nullptr;
  plan::KeySet residents = last_decode_resident_keys_;
  // The first cache sync after a prompt may fill many vacancies. Index the pool once for this batch of moves.
  plan::KeyMap<DecodePool::Slot*> slots;
  if (pool) {
    slots.reserve(pool->slots.size());
    for (auto& slot : pool->slots) slots[slot.key] = &slot;
  }
  bool tiers_changed = false;
  for (size_t i = 0; i < n; ++i) {
    const uint64_t a = moves[i].out_key, b = moves[i].in_key;
    DecodePool::Slot* const from = slots.contains(a) ? slots.at(a) : nullptr;
    // A move always leaves a filled slot. A vacancy had a name but no physical entry. Account for the fill
    // before swapping names, since the incoming expert may itself name another vacancy.
    if (from && weights && (weights->known_classes_mask & kind_bit(FLYX_RES_OBJ_EXPERT_GROUP)) &&
        !weights->resident.contains(a))
      weights->resident[a] = {from->bytes, false};
    if (a == b) continue;
    DecodePool::Slot* const to = slots.contains(b) ? slots.at(b) : nullptr;
    if (from) from->key = b;
    if (to) to->key = a;
    if (from || to) {
      slots[a] = to;
      slots[b] = from;
    }
    if (weights) {
      auto& map = weights->resident;
      const auto x = map.find(a), y = map.find(b);
      const std::optional<plan::ActiveWeightLayout::Entry> ea =
          x != map.end() ? std::optional(x->second) : std::nullopt;
      const std::optional<plan::ActiveWeightLayout::Entry> eb =
          y != map.end() ? std::optional(y->second) : std::nullopt;
      map.erase(a);
      map.erase(b);
      if (ea) map[b] = *ea;
      if (eb) map[a] = *eb;
    }
    exchange_keys(&residents, a, b);
    // An expert takes the host place, and so the tier, of the one it changed places with.
    for (plan::KeySet* keys : {&session_pinned_keys_, &host_pageable_keys_}) tiers_changed |= exchange_keys(keys, a, b);
  }
  if (tiers_changed) {
    // The next layout is compiled from the tiers as they are now; the bound ones stay bound, whoever is in their slots.
    const uint64_t bound = inputs_version_;
    mark_inputs_changed();
    for (ActiveEntry& e : active_decode_keys_)
      if (e.key.inputs_version == bound) e.key.inputs_version = inputs_version_;
    if (active_.key.inputs_version == bound) active_.key.inputs_version = inputs_version_;
  }
  if (pool) pool->seal();
  // Two residents that exchange slots leave the residents as they were, not the slots: the next layout is solved from
  // where the device holds them.
  if (residents == last_decode_resident_keys_ && plan::same_bound_pool(pool, decode_pool_) &&
      plan::same_weight_layout(weights, active_weights_))
    return false;
  if (pool) decode_pool_ = std::move(pool);
  if (weights) active_weights_ = std::move(weights);
  last_decode_resident_keys_ = std::move(residents);
  ++epoch_;
  return true;
}

void PlanAllocator::invalidate() noexcept {
  active_valid_ = false;
  active_ = {};
  active_decode_keys_.clear();
  active_phase_ = -1;
  active_kv_indexed_ = false;
  active_recheck_ = false;
  active_peaks_ = plan::WalkResult{};
  active_layers_.clear();
  active_weights_.reset();
  decode_pool_.reset();
  fixed_va_weight_keys_.clear();
  ++epoch_;
}

void PlanAllocator::clear() {
  join_ahead();
  ahead_.clear();
  cache_.clear();
  lru_clock_ = 0;
  invalidate();
  refused_share_.reset();
  kv_geometries_.clear();
  last_decode_resident_keys_.clear();
  expert_cache_live_layers_.clear();
  stage_ring_bytes_ = 0;
  decode_ring_.store(false, std::memory_order_relaxed);
  session_pinned_peak_bytes_ = 0;
  session_pinned_keys_.clear();
  other_phase_off_gpu_keys_.clear();
  has_fixed_host_tiers_ = false;
  single_copy_experts_ = false;
  host_pageable_keys_.clear();
  decode_pool_fragment_bytes_ = 0;
  mark_inputs_changed();
}

void PlanAllocator::seed_session_keys(const plan::KeySet& pinned_keys,
                                      const plan::KeySet& other_phase_off_gpu_keys) {
  bool changed = false;
  for (uint64_t k : pinned_keys) changed |= session_pinned_keys_.insert(k).second;
  for (uint64_t k : other_phase_off_gpu_keys) changed |= other_phase_off_gpu_keys_.insert(k).second;
  if (changed) mark_inputs_changed();
}

void PlanAllocator::set_other_phase_off_gpu_keys(const plan::KeySet& other_phase_off_gpu_keys) {
  if (other_phase_off_gpu_keys_ == other_phase_off_gpu_keys) return;
  other_phase_off_gpu_keys_ = other_phase_off_gpu_keys;
  mark_inputs_changed();
}

void PlanAllocator::seed_host_pageable_keys(const plan::KeySet& pageable_keys,
                                            bool single_copy_experts) {
  single_copy_experts_ = single_copy_experts;
  has_fixed_host_tiers_ = true;
  host_pageable_keys_ = pageable_keys;
  mark_inputs_changed();
}

void PlanAllocator::seed_bound_weights(const interfaces::ResourceManifest& manifest,
                                       const plan::FlatResourcePlan& flat, uint32_t active_classes_mask,
                                       const std::vector<uint64_t>* actual_obj_bytes) {
  auto w = bound_weights(manifest, flat, nullptr);
  if (w && actual_obj_bytes && actual_obj_bytes->size() == flat.objects.size()) {
    auto adjusted = std::make_shared<plan::ActiveWeightLayout>(*w);
    for (size_t i = 0; i < flat.objects.size(); ++i) {
      const flyx_res_object& fo = flat.objects[i];
      if (fo.resident == 0 || (adjusted->known_classes_mask & kind_bit(fo.kind)) == 0) continue;
      if ((*actual_obj_bytes)[i] > 0) {
        adjusted->resident[fo.key].bytes = (*actual_obj_bytes)[i];
      }
    }
    w = std::move(adjusted);
  }
  active_weights_ = restrict_weights(w, flat, active_classes_mask);
  if (active_weights_ && (active_weights_->known_classes_mask & ~active_classes_mask) != 0) {
    active_weights_.reset();
  }
}

void PlanAllocator::seed_decode_pool_layout(const interfaces::ResourceManifest& manifest,
                                            const plan::PoolLayout& layout,
                                            const std::vector<uint64_t>* actual_obj_bytes) {
  decode_pool_.reset();
  fixed_va_weight_keys_.clear();
  if (!layout.valid) return;
  for (int oid : layout.fixed_objects) {
    if (oid < 0 || size_t(oid) >= manifest.objects.size()) continue;
    const auto& o = manifest.objects[size_t(oid)];
    if (is_weight_object_kind(o.kind)) fixed_va_weight_keys_.insert(plan::object_key_of(o));
  }
  uint64_t end = 0;
  for (const plan::PoolSlotLayout& s : layout.slots) end = std::max(end, s.offset + s.bytes);
  decode_pool_ = pool_of(manifest, layout, end, actual_obj_bytes);
}

void PlanAllocator::seed_last_decode_keys(const plan::KeySet& resident_keys) {
  last_decode_resident_keys_ = resident_keys;
}

void PlanAllocator::fill_decode_identity(plan::RuntimeStateSnapshot* st) const {
  st->active_phase = active_phase_;
  st->active_kv_indexed = active_kv_indexed_;
  st->active_layout_hash = active_.layout_hash;
  st->host_tiers_fixed = has_fixed_host_tiers_;
  st->single_copy_experts = single_copy_experts_;
}

void PlanAllocator::fill_decode_identity(plan::RuntimeStateSnapshot* st, uint64_t session_id) const {
  fill_decode_identity(st);
  if (active_phase_ == 1) st->active_layout_hash = active_decode_layout_hash(session_id);
}

void PlanAllocator::fill_snapshot(plan::RuntimeStateSnapshot* st, bool include_prefill_facts) const {
  if (!st) return;
  // Copies, not pointers: a publish swaps these sets (prepare's commit), so a snapshot that pointed at them would see
  // another state than the one it priced, or dangle after clear().
  if (include_prefill_facts) {
    st->session_pinned_keys = session_pinned_keys_;
    st->other_phase_off_gpu_keys = other_phase_off_gpu_keys_;
  } else {
    st->session_pinned_keys.clear();
    st->other_phase_off_gpu_keys.clear();
  }
  fill_decode_identity(st);
  st->current_layers = active_layers_;
  if (has_fixed_host_tiers_) {
    st->fixed_host_pageable_keys = host_pageable_keys_;
  } else {
    st->fixed_host_pageable_keys.clear();
  }
  st->prev_decode_resident_keys = last_decode_resident_keys_;
  st->active_weights = active_weights_;
  st->decode_pool = decode_pool_;
}

bool PlanAllocator::check_live_budget(const AllocateRequest& req, const plan::WalkResult& peaks,
                                      PreparedExecution* out, uint64_t* out_device_budget,
                                      const std::optional<plan::PrefillBudgets>* prefetched) {
  // No live budgets supplied (a mock, or a backend without memory facts): unchecked, and budget_checked says so.
  if (!req.budget_for_shape && !prefetched) return true;
  const auto& shape = req.shape();
  const std::optional<plan::PrefillBudgets> queried = prefetched ? std::nullopt : req.budget_for_shape(shape);
  const std::optional<plan::PrefillBudgets>& b = prefetched ? *prefetched : queried;
  if (!b) {
    out->failure = PrepareFailure::rejected;
    out->error = "PlanAllocator::prepare: the live budgets of the pass (rows=" + std::to_string(shape.rows) +
                 ") are unavailable: a walk is never bound unchecked against an unknown budget";
    return false;
  }
  out->budget_checked = true;
  if (out_device_budget) *out_device_budget = b->device_bytes;
  // The budgets count what the bound plan holds (paged pool, pinned and host slabs) as usable, so the whole peak of the
  // walk to bind (or the one already bound, on the fast path) is compared once: nothing it holds is charged twice.
  if (fits(peaks, *b)) return true;
  out->failure = PrepareFailure::rejected;
  out->error = "PlanAllocator::prepare: the bound walk exceeds the live budgets of its pass (rows=" +
               std::to_string(shape.rows) + "): held " + std::to_string(plan::walk_device_need(peaks)) + " / device " +
               std::to_string(b->device_bytes) + ", pinned " + std::to_string(peaks.host_peak_bytes) + " / " +
               std::to_string(b->pinned_bytes) + ", private " +
               std::to_string(peaks.host_peak_bytes + peaks.private_pageable_bytes) + " / " +
               std::to_string(b->ram_bytes) + " bytes";
  return false;
}

bool PlanAllocator::begin(const AllocateRequest& req, PreparedExecution& out) {
  if (!req.plan || !req.plan->ok) {
    out.failure = PrepareFailure::rejected;
    out.error = req.plan && !req.plan->error.empty() ? req.plan->error : "PlanAllocator::prepare: invalid UnifiedPlan";
    return false;
  }
  out.phase = req.plan->phase;
  out.layout_hash = req.plan->layout_hash;
  out.shape = req.shape();
  if (req.api && req.bmodel && flyx_backend_has_resource_plan(req.api)) return true;
  out.ok = true;
  out.already_active = true;
  return false;
}

bool PlanAllocator::try_active_decode(const AllocateRequest& req, PreparedExecution* out) {
  if (!out) return false;
  *out = {};
  if (!req.plan || !req.plan->ok || req.plan->phase != 1) return false;
  if (!begin(req, *out)) return out->ok;
  if (!active_valid_ || active_phase_ != 1 || active_recheck_) return false;
  const ActiveEntry* const bound = active_bind(ask_for(req, /*budgets=*/nullptr, /*shared=*/false));
  if (!bound) return false;
  already_bound(*bound, *out);
  return true;
}

PreparedExecution PlanAllocator::prepare(const AllocateRequest& req) {
  join_ahead();
  // What was compiled ahead serves this prepare only.
  struct DropAhead {
    std::vector<CompiledAhead>& ahead;
    ~DropAhead() { ahead.clear(); }
  } drop_ahead{ahead_};
  PreparedExecution out;
  if (!begin(req, out)) return out;
  // Query live prefill budgets once up front so carried_prefill_bytes enters both CompileKey and stream_arena
  // packing without calling budget_for_shape twice (decode rounds never query on the fast path).
  const bool query = req.plan->phase == 0 && req.budget_for_shape;
  const std::optional<plan::PrefillBudgets> live = query ? req.budget_for_shape(req.shape()) : std::nullopt;
  const std::optional<plan::PrefillBudgets>* const prefetched = query ? &live : nullptr;
  const plan::PrefillBudgets* const budgets = live ? &*live : nullptr;
  std::string refusal;
  if (const std::optional<BindAsk> ask = shared_ask(req, budgets)) {
    PreparedExecution shared = out;
    bind(req, *ask, prefetched, shared);
    if (shared.ok || shared.failure != PrepareFailure::rejected) return shared;
    // Refused before the backend was called: nothing changed, and the pass binds its own manifest.
    refused_share_ = shared_bind_of(ask->mr);
    refusal = std::move(shared.error);
  }
  bind(req, ask_for(req, budgets, /*shared=*/false), prefetched, out);
  out.shared_bind_refusal = std::move(refusal);
  return out;
}

std::optional<PlanAllocator::BindAsk> PlanAllocator::shared_ask(const AllocateRequest& req,
                                                                const plan::PrefillBudgets* budgets) const {
  if (!shares_prompt_bind(req, *req.plan)) return std::nullopt;
  BindAsk ask = ask_for(req, budgets, /*shared=*/true);
  if (refused_share_ == shared_bind_of(ask.mr)) return std::nullopt;
  return ask;
}

void PlanAllocator::bind(const AllocateRequest& req, const BindAsk& ask,
                         const std::optional<plan::PrefillBudgets>* prefetched, PreparedExecution& out) {
  // Fast path: the bound state already is this compiled plan (steady decode rounds 2..N, or the same pass again).
  // A prefill pass's budgets move with other sessions between passes: its bound peaks are checked again (one query a
  // pass). A decode round's never are: the steady fast path makes no query.
  if (const ActiveEntry* const bound = active_bind(ask)) {
    if (!active_recheck_ || check_live_budget(req, active_peaks_, &out, nullptr, prefetched)) already_bound(*bound, out);
    return;
  }
  const CompiledEntry* const entry = compiled(req, ask, out);
  if (!entry) return;
  // Check the walk about to be bound against this pass's live budgets (they move with other sessions), whoever chose
  // it: a cached, reused, projected or re-tiered walk alike, and the planner's own too (its verdict excuses nothing).
  uint64_t live_device = 0;
  if (entry->recheck_peaks && !check_live_budget(req, entry->peaks, &out, &live_device, prefetched)) return;
  publish(req, ask, *entry, live_device, prefetched && *prefetched ? &**prefetched : nullptr, out);
}

const PlanAllocator::CompiledEntry* PlanAllocator::compiled(const AllocateRequest& req, const BindAsk& ask,
                                                            PreparedExecution& out) {
  CompiledEntry* entry = cached(ask);
  if (entry) {
    ++compile_hits_;
    out.cache_hit = true;
  } else {
    if (const auto stale = find_compiled(ask.key); stale != cache_.end()) cache_.erase(stale);
    ++compile_misses_;
    CompiledEntry fresh;
    std::optional<Compile> made = take_ahead(ask, fresh, out);
    if (!made) made = compile(req, ask, /*ahead=*/false, fresh, out);
    if (*made != Compile::entry) return nullptr;
    // Cap cache size with LRU eviction (preferring non-active entries) to keep memory bounded across prompt lengths.
    evict_lru_if_full();
    const CompileKey key = fresh.pos_invariant ? any_position(ask.key) : ask.key;
    entry = &cache_.emplace(key, std::move(fresh)).first->second;
  }
  entry->last_used = ++lru_clock_;
  out.projected = entry->projected;
  out.retiered = entry->retiered;
  out.projection = entry->source;
  out.missing_objects = entry->missing;
  out.layout_hash = entry->layout_hash;
  return entry;
}

std::shared_ptr<const PlanAllocator::DecodePool> PlanAllocator::pool_of(const interfaces::ResourceManifest& manifest,
                                                                        const plan::PoolLayout& layout,
                                                                        uint64_t end_bytes,
                                                                        const std::vector<uint64_t>* actual_bytes) {
  auto pool = std::make_shared<DecodePool>();
  pool->slots.reserve(layout.slots.size());
  for (const plan::PoolSlotLayout& s : layout.slots) {
    const size_t id = size_t(s.object_id);
    if (s.object_id < 0 || id >= manifest.objects.size() || s.bytes == 0) continue;
    const uint64_t actual = actual_bytes && id < actual_bytes->size() ? (*actual_bytes)[id] : 0;
    if (actual > 0 && actual != s.bytes) continue;
    pool->slots.push_back({plan::object_key_of(manifest.objects[id]), s.offset, s.bytes, s.object_id, s.dual_copy});
  }
  pool->end_bytes = end_bytes;
  pool->seal();
  return pool;
}

}  // namespace flyx::exec
