// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/plan_allocator.h"

#include <algorithm>
#include <bit>
#include <span>
#include <utility>

#include "core/plan/dense_offload.h"
#include "core/plan/manifest_keys.h"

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

uint64_t key_of(const interfaces::ResourceObject& o) {
  return o.key ? o.key : interfaces::scoped_object_key(o.kind, o.owner, o.part, o.scope, o.session_id);
}

bool is_weight_kind(interfaces::ObjectKind k) {
  switch (k) {
    case interfaces::ObjectKind::dense_weights:
    case interfaces::ObjectKind::expert_group:
    case interfaces::ObjectKind::embed_weights:
    case interfaces::ObjectKind::head_weights:
    case interfaces::ObjectKind::drafter_weights:
      return true;
    default:
      return false;
  }
}

uint32_t kind_bit(int32_t kind) { return (kind >= 0 && kind < 32) ? (1u << uint32_t(kind)) : 0u; }

// The weights of the classes in `known` that `flat` binds resident, in its order: `bound` or `other` itself when that
// is what one of them holds.  `live`: the host tiers the backend reported by object (at most 1: a host copy, 2: none);
// an object without one takes the plan's word for its copies.
std::shared_ptr<const plan::ActiveWeightLayout> resident_weights(
    const plan::FlatResourcePlan& flat, uint32_t known, const std::shared_ptr<const plan::ActiveWeightLayout>& bound,
    const std::shared_ptr<const plan::ActiveWeightLayout>& other = nullptr, std::span<const uint8_t> live = {},
    std::span<const uint8_t> fill = {}) {
  auto binds = [&](size_t i) {
    const auto& fo = flat.objects[i];
    return fo.resident != 0 && (known & kind_bit(fo.kind)) != 0 && (fill.empty() || fill[i] != FLYX_EXPERT_VACANT);
  };
  auto entry_of = [&](size_t i) {
    const flyx_res_object& fo = flat.objects[i];
    const bool reported = i < live.size() && live[i] <= 2u;
    return plan::ActiveWeightLayout::Entry{fo.bytes, reported ? live[i] == 2u : fo.release_source_on_move != 0};
  };
  for (const auto* held : {&bound, &other}) {
    if (!*held || (*held)->known_classes_mask != known) continue;
    auto next = (*held)->resident.begin();
    const auto end = (*held)->resident.end();
    bool same = true;
    for (size_t i = 0; i < flat.objects.size() && same; ++i) {
      if (!binds(i)) continue;
      same = next != end && next->first == flat.objects[i].key && next->second == entry_of(i);
      if (same) ++next;
    }
    if (same && next == end) return *held;
  }
  auto w = std::make_shared<plan::ActiveWeightLayout>();
  w->known_classes_mask = known;
  w->resident.reserve(flat.objects.size());
  for (size_t i = 0; i < flat.objects.size(); ++i)
    if (binds(i)) w->resident[flat.objects[i].key] = entry_of(i);
  return w;
}

// The shared weights a flat plan binds resident (`bound` when it is the layout bound now). Known classes: the weight
// classes the manifest declares, all of whose objects are shared (a class with any other object is unprovable).
// nullptr: the flat plan does not mirror the manifest.
std::shared_ptr<const plan::ActiveWeightLayout> bound_weights(
    const interfaces::ResourceManifest& m, const plan::FlatResourcePlan& flat,
    const std::shared_ptr<const plan::ActiveWeightLayout>& bound) {
  if (flat.objects.size() != m.objects.size()) return nullptr;
  uint32_t declared = 0;
  uint32_t unprovable = 0;
  for (const auto& o : m.objects) {
    if (!is_weight_kind(o.kind)) continue;
    const uint32_t bit = kind_bit(int32_t(o.kind));
    declared |= bit;
    if (o.scope != interfaces::ObjectScope::shared) unprovable |= bit;
  }
  return resident_weights(flat, declared & ~unprovable, bound);
}

// `weights` restricted to the classes in `mask` (allocates only when the mask drops a known class).
std::shared_ptr<const plan::ActiveWeightLayout> restrict_weights(
    const std::shared_ptr<const plan::ActiveWeightLayout>& weights, const plan::FlatResourcePlan& flat,
    uint32_t mask) {
  if (!weights) return nullptr;
  const uint32_t known = weights->known_classes_mask & mask;
  if (known == 0) return nullptr;
  if (known == weights->known_classes_mask) return weights;
  return resident_weights(flat, known, nullptr);
}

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

bool fits(const plan::WalkResult& peaks, const plan::PrefillBudgets& b) {
  static const interfaces::ResourceManifest kNoManifest;
  return plan::check_hand_plan_fit(peaks, kNoManifest, b, nullptr);
}

uint64_t device_need(const plan::WalkResult& w) { return plan::walk_device_need(w); }

// Finds a flat manifest's objects by key, looking first where the caller expects one: a model's weights keep their ids
// from one of its manifests to the next, so the index is built only once that fails.
class ObjectsByKey {
 public:
  explicit ObjectsByKey(std::span<const flyx_res_object> objects) : objects_(objects) {}

  // The place of the object with `key`, or -1.
  int find(uint64_t key, int expected) {
    if (expected >= 0 && size_t(expected) < objects_.size() && objects_[size_t(expected)].key == key) return expected;
    if (!index_) {
      index_.emplace(objects_.size());
      for (size_t i = 0; i < objects_.size(); ++i) index_->insert(objects_[i].key, int(i));
    }
    return index_->find(key);
  }

 private:
  std::span<const flyx_res_object> objects_;
  std::optional<plan::ManifestKeyIndex> index_;
};

uint64_t device_limit(uint64_t live, uint64_t ceiling) {
  if (!live || !ceiling) return std::max(live, ceiling);
  return std::min(live, ceiling);
}

// A pass's device limit plus the room its pool may take past it (a decode pool's expert-swap room; zero for prefill).
// A zero limit means none supplied and stays zero.
uint64_t with_room(uint64_t limit, uint64_t room) {
  return limit && room ? limit + std::min(room, UINT64_MAX - limit) : limit;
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

// Every K/V and state object of the manifest that a plan places, the walk plan keeps on the device: nothing of them is
// pulled, written back or released by position (a position-invariant bind's condition, and a shared bind's).  State the
// session holds in its own memory (a drafter's ring) stays where it is under any plan, whatever its Keep.
bool keeps_state_on_device(const interfaces::ResourceManifest& manifest, const plan::WalkPlan& wp) {
  for (const auto& o : manifest.objects) {
    const bool state = o.kind == interfaces::ObjectKind::kv_exact || o.kind == interfaces::ObjectKind::kv_draft ||
                       o.kind == interfaces::ObjectKind::recurrent_state;
    const size_t id = size_t(o.id);
    if (!state || plan::held_by_session(o.kind, o.owner.kind)) continue;
    if (o.bytes > 0 && id < wp.keep.size() && wp.keep[id] != plan::Keep::resident) return false;
  }
  return true;
}

bool layers_match(const std::vector<plan::LayerResidency2D>& a, const std::vector<plan::LayerResidency2D>& b,
                  bool compare_expert_ids) noexcept {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].physical_layer != b[i].physical_layer || a[i].dense_on_device != b[i].dense_on_device ||
        a[i].cold_on_cpu != b[i].cold_on_cpu || a[i].resident_experts != b[i].resident_experts ||
        a[i].total_experts != b[i].total_experts) {
      return false;
    }
    if (compare_expert_ids &&
        (a[i].resident_expert_ids != b[i].resident_expert_ids || a[i].host_expert_ids != b[i].host_expert_ids)) {
      return false;
    }
  }
  return true;
}

// Reconciles allocator-owned pinned/pageable weight key sets against backend-reported live host tiers
// (0 = pinned, 1 = pageable, 2 = no host backing, 0xFF = unreported). Copies a base set into its optional
// staging copy only on first mutation, returning whether either set changed relative to the base.
// `promote_host_read`: true on a successful publish (adds live-pinned host_read weights to pinned keys);
// false on a failed/OOM publish (records only demotions/reclaims).
bool reconcile_host_tiers(std::span<const flyx_res_object> objects, std::span<const uint8_t> live_host_tier,
                          bool has_fixed_host_tiers, bool promote_host_read, const plan::KeySet& base_pinned,
                          const plan::KeySet& base_pageable, std::optional<plan::KeySet>* next_pinned,
                          std::optional<plan::KeySet>* next_pageable) {
  auto mutate = [](const plan::KeySet& base, std::optional<plan::KeySet>& staged, uint64_t k, bool add) {
    const plan::KeySet& cur = staged ? *staged : base;
    if ((cur.count(k) != 0) == add) return;
    if (!staged) staged = base;
    if (add) staged->insert(k);
    else staged->erase(k);
  };
  const size_t n = std::min(objects.size(), live_host_tier.size());
  for (size_t i = 0; i < n; ++i) {
    const uint8_t live = live_host_tier[i];
    if (live > 1u) continue;  // 2 = no host backing (single_copy GPU resident keeps its seeded spill tier)
    const flyx_res_object& fo = objects[i];
    if (!is_weight_kind(static_cast<interfaces::ObjectKind>(fo.kind))) continue;
    const uint64_t k = fo.key;
    if (live == 1u) {
      mutate(base_pinned, *next_pinned, k, false);
      if (has_fixed_host_tiers) mutate(base_pageable, *next_pageable, k, true);
    } else {
      if (has_fixed_host_tiers) mutate(base_pageable, *next_pageable, k, false);
      if (promote_host_read && fo.keep == FLYX_RES_KEEP_HOST_READ) mutate(base_pinned, *next_pinned, k, true);
    }
  }
  return (*next_pinned && **next_pinned != base_pinned) || (*next_pageable && **next_pageable != base_pageable);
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

size_t PlanAllocator::CompileKeyHash::operator()(const CompileKey& k) const noexcept {
  uint64_t h = 0x84222325cbf29ce4ull;
  h = mix(h, uint64_t(reinterpret_cast<uintptr_t>(k.bm)));
  h = mix(h, k.layout_hash);
  h = mix(h, k.source_sig);
  h = mix(h, uint64_t(k.phase) | (uint64_t(k.order) << 8) | (uint64_t(k.speculation) << 16) |
                 (uint64_t(k.kv_draft) << 17) | (uint64_t(k.kv_indexed) << 18) |
                 (uint64_t(k.kv_format == kv_storage::KvFormat::fp8) << 19) |
                 (uint64_t(k.include_lent) << 20) | (uint64_t(k.has_vmm) << 21) |
                 (uint64_t(k.promote_to_decode) << 22));
  h = mix(h, uint64_t(k.kv_format));
  h = mix(h, uint64_t(uint32_t(k.rows)) | (uint64_t(uint32_t(k.pass_rows)) << 32));
  h = mix(h, uint64_t(uint32_t(k.sub_rows)) | (uint64_t(uint32_t(k.round_rows)) << 32));
  h = mix(h, uint64_t(k.context));
  h = mix(h, uint64_t(k.pos_begin));
  h = mix(h, uint64_t(k.prompt_begin));
  h = mix(h, k.session_id);
  h = mix(h, k.kv_geometry.hash);
  h = mix(h, uint64_t(uint32_t(k.expert_group)) | (uint64_t(k.active_classes_mask) << 32));
  h = mix(h, k.granule_bytes);
  h = mix(h, k.vmm_map_bits);
  h = mix(h, k.vmm_unmap_bits);
  h = mix(h, k.vmm_access_bits);
  h = mix(h, k.carried_prefill_bytes);
  h = mix(h, k.prefill_arena_floor);
  h = mix(h, k.stage_ring_floor_bytes);
  h = mix(h, k.inputs_version);
  h = mix(h, k.decode_pool_hash);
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
        (p.walk_result.stream_arena_bytes + plan::kPoolSlotAlignment - 1) & ~(plan::kPoolSlotAlignment - 1);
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

bool PlanAllocator::matches_active(const CompileKey& k, uint64_t budget, uint64_t* matched_layout_hash) const {
  if (!active_valid_) return false;
  auto matches_one = [&](const ActiveEntry& active) noexcept -> bool {
    if (budget && active.padded_need > budget) return false;
    if (active.key.pos_begin == kAnyPos) {
      if (any_position(k) != active.key) return false;
    } else if (k != active.key) {
      return false;
    }
    *matched_layout_hash = active.layout_hash;
    return true;
  };
  if (matches_one(active_)) return true;
  if (active_phase_ == 1 && k.phase == interfaces::ManifestPhase::decode) {
    for (const ActiveEntry& e : active_decode_keys_)
      if (matches_one(e)) return true;
  }
  return false;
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

bool PlanAllocator::has_active_decode_session(uint64_t session_id) const noexcept {
  if (!active_valid_ || active_phase_ != 1) return false;
  if (active_.key.session_id == session_id) return true;
  for (const ActiveEntry& e : active_decode_keys_)
    if (e.key.session_id == session_id) return true;
  return false;
}

uint64_t PlanAllocator::active_decode_layout_hash(uint64_t session_id) const noexcept {
  if (!active_valid_ || active_phase_ != 1) return 0;
  if (active_.key.session_id == session_id) return active_.layout_hash;
  for (const ActiveEntry& e : active_decode_keys_)
    if (e.key.session_id == session_id) return e.layout_hash;
  return 0;
}

void PlanAllocator::active_decode_layout_hashes(std::vector<uint64_t>* out) const {
  out->clear();
  if (!active_valid_ || active_phase_ != 1) return;
  out->push_back(active_.layout_hash);
  for (const ActiveEntry& e : active_decode_keys_)
    if (e.layout_hash != active_.layout_hash) out->push_back(e.layout_hash);
}

uint64_t PlanAllocator::active_decode_resident_hash(uint64_t session_id) const noexcept {
  if (active_valid_ && active_phase_ == 1) {
    if (active_.key.session_id == session_id) return active_.resident_hash;
    for (const ActiveEntry& e : active_decode_keys_)
      if (e.key.session_id == session_id) return e.resident_hash;
  }
  return last_decode_resident_keys_.hash();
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
    if (is_weight_kind(o.kind)) fixed_va_weight_keys_.insert(key_of(o));
  }
  auto pool = std::make_shared<DecodePool>();
  pool->slots.reserve(layout.slots.size());
  for (const plan::PoolSlotLayout& s : layout.slots) {
    if (s.object_id < 0 || size_t(s.object_id) >= manifest.objects.size() || s.bytes == 0) continue;
    if (actual_obj_bytes && size_t(s.object_id) < actual_obj_bytes->size()) {
      const uint64_t ab = (*actual_obj_bytes)[size_t(s.object_id)];
      if (ab > 0 && ab != s.bytes) continue;
    }
    pool->slots.push_back(
        {key_of(manifest.objects[size_t(s.object_id)]), s.offset, s.bytes, s.object_id, s.dual_copy});
    pool->end_bytes = std::max(pool->end_bytes, s.offset + s.bytes);
  }
  pool->seal();
  decode_pool_ = std::move(pool);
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
               std::to_string(shape.rows) + "): held " + std::to_string(device_need(peaks)) + " / device " +
               std::to_string(b->device_bytes) + ", pinned " + std::to_string(peaks.host_peak_bytes) + " / " +
               std::to_string(b->pinned_bytes) + ", private " +
               std::to_string(peaks.host_peak_bytes + peaks.private_pageable_bytes) + " / " +
               std::to_string(b->ram_bytes) + " bytes";
  return false;
}

bool PlanAllocator::try_active_decode(const AllocateRequest& req, PreparedExecution* out) {
  if (!out) return false;
  *out = {};
  if (!req.plan || !req.plan->ok || req.plan->phase != 1) return false;
  const plan::UnifiedPlan& p = *req.plan;
  out->phase = p.phase;
  out->layout_hash = p.layout_hash;
  out->shape = req.shape();
  if (!req.api || !req.bmodel || !flyx_backend_has_resource_plan(req.api)) {
    out->ok = true;
    out->already_active = true;
    return true;
  }
  if (!active_valid_ || active_phase_ != 1 || active_recheck_) return false;
  const interfaces::ManifestRequest mr = manifest_request(req, p);
  const CompileKey ckey = make_key(req, p, mr, /*carried_prefill_bytes=*/0);
  const uint64_t budget = device_limit(0, req.device_budget_ceiling_bytes);
  const uint64_t limit = with_room(budget, decode_pool_fragment_bytes_ + p.lent_graph_bytes);
  uint64_t matched_layout_hash = 0;
  if (!matches_active(ckey, limit, &matched_layout_hash)) return false;
  ++fast_path_skips_;
  out->ok = true;
  out->already_active = true;
  out->layout_hash = matched_layout_hash;
  return true;
}

PreparedExecution PlanAllocator::prepare(const AllocateRequest& req) {
  join_ahead();
  // What was compiled ahead serves this prepare only.
  struct DropAhead {
    std::vector<CompiledAhead>& ahead;
    ~DropAhead() { ahead.clear(); }
  } drop_ahead{ahead_};
  if (!req.plan || !req.plan->ok || !req.api || !req.bmodel || !flyx_backend_has_resource_plan(req.api))
    return prepare_on(req, nullptr, /*shared=*/false);
  const plan::UnifiedPlan& p = *req.plan;
  // Query live prefill budgets once up front so carried_prefill_bytes enters both CompileKey and stream_arena
  // packing without calling budget_for_shape twice (decode rounds never query on the fast path).
  const bool prefetch_budget = (p.phase == 0 && req.budget_for_shape);
  std::optional<plan::PrefillBudgets> prefetched_budget;
  if (prefetch_budget) prefetched_budget = req.budget_for_shape(req.shape());
  const std::optional<plan::PrefillBudgets>* prefetched = prefetch_budget ? &prefetched_budget : nullptr;
  std::string refusal;
  if (const std::optional<interfaces::ManifestRequest> mr = shared_request(req, p)) {
    // Refused before the backend was called: nothing changed, and the pass binds its own manifest.
    PreparedExecution shared = prepare_on(req, prefetched, /*shared=*/true);
    if (shared.ok || shared.failure != PrepareFailure::rejected) return shared;
    refused_share_ = shared_bind_of(*mr);
    refusal = std::move(shared.error);
  }
  PreparedExecution own = prepare_on(req, prefetched, /*shared=*/false);
  own.shared_bind_refusal = std::move(refusal);
  return own;
}

std::optional<interfaces::ManifestRequest> PlanAllocator::shared_request(const AllocateRequest& req,
                                                                         const plan::UnifiedPlan& p) const {
  if (!shares_prompt_bind(req, p)) return std::nullopt;
  interfaces::ManifestRequest mr = manifest_request(req, p, /*shared=*/true);
  if (refused_share_ == shared_bind_of(mr)) return std::nullopt;
  return mr;
}

PreparedExecution PlanAllocator::prepare_on(const AllocateRequest& req,
                                            const std::optional<plan::PrefillBudgets>* prefetched, bool shared) {
  PreparedExecution out;
  if (!req.plan || !req.plan->ok) {
    out.failure = PrepareFailure::rejected;
    out.error = req.plan && !req.plan->error.empty() ? req.plan->error : "PlanAllocator::prepare: invalid UnifiedPlan";
    return out;
  }
  const plan::UnifiedPlan& p = *req.plan;
  out.phase = p.phase;
  out.layout_hash = p.layout_hash;
  out.shape = req.shape();

  // Backend without ABI 124 resource-plan hooks: a logical no-op (nothing is bound, so nothing becomes known).
  if (!req.api || !req.bmodel || !flyx_backend_has_resource_plan(req.api)) {
    out.ok = true;
    out.already_active = true;
    return out;
  }

  const plan::PrefillBudgets* budgets = prefetched && *prefetched ? &**prefetched : nullptr;
  const uint64_t carried_bytes = p.phase == 0 && budgets ? budgets->carried_prefill_bytes : 0;

  const interfaces::ManifestRequest mr = manifest_request(req, p, shared);
  const CompileKey ckey = make_key(req, p, mr, carried_bytes);
  const uint64_t budget = device_limit(budgets ? budgets->device_bytes : 0, req.device_budget_ceiling_bytes);
  // What a layout's pool may take in all. A decode pool may also take decode_pool_fragment_bytes_ past its budget: the
  // steady decode budget leaves that room out (Engine::prefill_budgets), so an expert swap that places incoming experts
  // in it, rather than moving the slots that stay, is still a layout that fits, and is neither refused below nor
  // repacked. The same room is added to the budget published to the backend, so the backend admits what the layout
  // took.  So may the sessions' graph room the planner lent a decode layout whose rounds capture no graphs of it.
  const uint64_t room = p.phase == 1 ? decode_pool_fragment_bytes_ + p.lent_graph_bytes : 0;
  const uint64_t limit = with_room(budget, room);

  // Fast path: the bound state already is this compiled plan (steady decode rounds 2..N, or the same pass again).
  // A prefill pass's budgets move with other sessions between passes: its bound peaks are checked again (one query a
  // pass). A decode round's never are: the steady fast path makes no query.
  uint64_t matched_layout_hash = 0;
  if (matches_active(ckey, limit, &matched_layout_hash)) {
    if (active_recheck_ && !check_live_budget(req, active_peaks_, &out, nullptr, prefetched)) return out;
    ++fast_path_skips_;
    out.ok = true;
    out.already_active = true;
    out.layout_hash = matched_layout_hash;
    return out;
  }

  auto it = find_compiled(ckey);
  // A compact walk can still fit after another session takes the room used by stationary slots.
  // Repack only on that boundary. Keying by free memory would defeat reuse on every small fluctuation.
  if (it != cache_.end() && limit && it->second.padded_need > limit) {
    cache_.erase(it);
    it = cache_.end();
  }

  CompiledEntry* entry = nullptr;
  if (it != cache_.end()) {
    ++compile_hits_;
    out.cache_hit = true;
    it->second.last_used = ++lru_clock_;
    entry = &it->second;
  } else {
    ++compile_misses_;
    CompiledEntry compiled;
    std::optional<Compile> made = take_ahead(ckey, limit, compiled, out);
    if (!made) made = compile(req, mr, ckey, limit, room, carried_bytes, shared, /*ahead=*/false, compiled, out);
    if (*made != Compile::entry) return out;
    // Cap cache size with LRU eviction (preferring non-active entries) to keep memory bounded across prompt lengths.
    evict_lru_if_full();
    compiled.last_used = ++lru_clock_;
    auto [inserted, _] = cache_.emplace(compiled.pos_invariant ? any_position(ckey) : ckey, std::move(compiled));
    entry = &inserted->second;
  }
  out.projected = entry->projected;
  out.retiered = entry->retiered;
  out.projection = entry->source;
  out.missing_objects = entry->missing;
  out.layout_hash = entry->layout_hash;

  // Check the walk about to be bound against this pass's live budgets (they move with other sessions), whoever chose
  // it: a cached, reused, projected or re-tiered walk alike, and the planner's own too (its verdict excuses nothing).
  uint64_t live_device_budget = 0;
  if (entry->recheck_peaks && !check_live_budget(req, entry->peaks, &out, &live_device_budget, prefetched)) {
    return out;
  }

  // Everything the commit needs is allocated before the backend is called, so a successful call commits without
  // throwing; a failed or throwing call leaves the state unknown (the guard), never the previous phase. Avoid
  // copying unchanged sets/maps/vectors on steady cache-hit transitions.
  std::shared_ptr<const plan::ActiveWeightLayout> next_weights =
      restrict_weights(entry->weights, entry->flat, req.active_classes_mask);
  const bool layers_same = layers_match(active_layers_, p.layers, /*compare_expert_ids=*/true);
  std::vector<plan::LayerResidency2D> next_layers;
  if (!layers_same) next_layers = p.layers;

  bool pinned_will_change = false;
  bool pageable_will_change = false;
  for (uint64_t k : entry->host_read_keys) {
    if (session_pinned_keys_.count(k) == 0) pinned_will_change = true;
    if (has_fixed_host_tiers_ && host_pageable_keys_.count(k) != 0) pageable_will_change = true;
  }
  for (uint64_t k : entry->pageable_host_keys) {
    if (session_pinned_keys_.count(k) != 0) pinned_will_change = true;
    if (has_fixed_host_tiers_ && host_pageable_keys_.count(k) == 0) pageable_will_change = true;
  }
  std::optional<plan::KeySet> next_pinned_opt;
  std::optional<plan::KeySet> next_pageable_opt;
  bool inputs_changed = false;
  if (pinned_will_change) {
    next_pinned_opt = session_pinned_keys_;
    for (uint64_t k : entry->host_read_keys) inputs_changed |= next_pinned_opt->insert(k).second;
    for (uint64_t k : entry->pageable_host_keys) inputs_changed |= next_pinned_opt->erase(k) > 0;
  }
  if (pageable_will_change) {
    next_pageable_opt = host_pageable_keys_;
    for (uint64_t k : entry->host_read_keys) inputs_changed |= next_pageable_opt->erase(k) > 0;
    for (uint64_t k : entry->pageable_host_keys) inputs_changed |= next_pageable_opt->insert(k).second;
  }

  plan::WalkResult next_peaks = entry->peaks;  // scalars: no allocation
  const bool sets_last_decode = (p.phase == 1);
  bool last_decode_same = true;
  plan::KeySet next_last_decode;
  std::shared_ptr<const DecodePool> next_decode_pool = decode_pool_;
  if (sets_last_decode) {
    last_decode_same = (last_decode_resident_keys_ == p.resident_keys);
    if (!last_decode_same) next_last_decode = p.resident_keys;
    if (!decode_pool_ || !(*decode_pool_ == *entry->decode_pool)) next_decode_pool = entry->decode_pool;
  }
  out.host_read_keys = entry->host_read_keys;

  uint32_t out_mask = req.active_classes_mask;
  flyx_res_pass_plan cplan = *entry->flat.c_pass();
  cplan.session_id = mr.session_id;
  cplan.out_active_classes_mask = &out_mask;
  // A return from prefill may leave holes in the cache. Project the solve's permissions onto the
  // objects actually bound here. A slot that changed ownership cannot give up its only copy.
  std::vector<uint8_t> fill;
  if (active_valid_ && active_phase_ == 0 && sets_last_decode && req.expert_cache && !p.demand_fill_keys.empty()) {
    fill.assign(cplan.n_objects, FLYX_EXPERT_EAGER);
    for (size_t i = 0; i < fill.size(); ++i) {
      const auto& o = cplan.objects[i];
      if (o.resident && !o.release_source_on_move && p.demand_fill_keys.contains(o.key))
        fill[i] = FLYX_EXPERT_ON_DEMAND;
    }
    cplan.expert_fill = fill.data();
  }
  // The limit the layout was placed under, from the live budget when this pass queried one: with the decode room, so a
  // layout this prepare accepted is never refused by the backend's admission, which also caps it by its own live free.
  cplan.device_budget_bytes = with_room(device_limit(live_device_budget, req.device_budget_ceiling_bytes), room);
  // The expert stage is acquired after publication. Optional pool retention cannot spend its reservation.
  if (cplan.device_budget_bytes && entry->peaks.pageable_stage_bytes) {
    if (entry->peaks.pageable_stage_bytes >= cplan.device_budget_bytes) {
      out.failure = PrepareFailure::rejected;
      out.error = "PlanAllocator::prepare: pageable expert stage leaves no room for the device pool";
      return out;
    }
    cplan.device_budget_bytes -= entry->peaks.pageable_stage_bytes;
  }
  // The pinned room another plan of the session needs past this one's (a long prompt's host copies and stage ring
  // through the decode after it) stays mapped while this plan's budgets hold it: its pinned peak says so, and the
  // backend keeps what the published peak names.
  const plan::PrefillBudgets* kept_budgets =
      p.phase == 1 ? (req.decode_budgets ? &*req.decode_budgets : nullptr) : budgets;
  out.kept_pinned_bytes =
      plan::kept_pinned_bytes(entry->peaks.host_peak_bytes, entry->peaks.private_pageable_bytes,
                              session_pinned_peak_bytes_, kept_budgets ? *kept_budgets : plan::PrefillBudgets{});
  cplan.pinned_peak_bytes += out.kept_pinned_bytes;
  std::vector<uint8_t> live_host_tier;
  if (cplan.n_objects > 0) {
    live_host_tier.assign(cplan.n_objects, uint8_t(0xFFu));
    cplan.out_object_host_tier = live_host_tier.data();
  } else {
    cplan.out_object_host_tier = nullptr;
  }

  // Pre-reserve active_decode_keys_ before the backend call so the commit block below allocates nothing.
  constexpr size_t kMaxActiveDecodeKeys = 64;
  if (p.phase == 1 && active_decode_keys_.capacity() < kMaxActiveDecodeKeys) {
    active_decode_keys_.reserve(kMaxActiveDecodeKeys);
  }

  struct InvalidateUnlessCommitted {
    PlanAllocator* allocator;
    bool committed = false;
    ~InvalidateUnlessCommitted() {
      if (!committed) allocator->invalidate();
    }
  } guard{this};
  const int rc = (p.phase == 1) ? req.api->enter_decode(req.bmodel, &cplan)
                                : req.api->enter_prefill(req.bmodel, &cplan);
  if (rc != 0) {
    // If the backend reclaimed pinned weights on OOM and reported updated live host tiers, reconcile
    // host_pageable_keys_ so a retry immediately plans against the true post-reclaim host layout.
    if (!live_host_tier.empty()) {
      std::optional<plan::KeySet> oom_pinned, oom_pageable;
      if (reconcile_host_tiers(entry->flat.objects, live_host_tier, has_fixed_host_tiers_, /*promote_host_read=*/false,
                               session_pinned_keys_, host_pageable_keys_, &oom_pinned, &oom_pageable)) {
        if (oom_pinned) session_pinned_keys_.swap(*oom_pinned);
        if (oom_pageable) host_pageable_keys_.swap(*oom_pageable);
        mark_inputs_changed();
      }
    }
    out.backend_rc = rc;
    if (rc == FLYX_ERR_OOM) out.failure = PrepareFailure::backend_oom;
    else if (rc == FLYX_ERR_HOST_OOM) out.failure = PrepareFailure::backend_host_oom;
    else out.failure = PrepareFailure::backend_unknown;
    const char* op = (p.phase == 1) ? "enter_decode" : "enter_prefill";
    const char* berr = req.api->last_error ? req.api->last_error() : "resource publish failed";
    out.error = std::string("PlanAllocator::prepare ") + op + " failed: " + (berr ? berr : "unknown error");
    return out;
  }
  expert_cache_live_layers_.clear();
  if (p.phase == 1 && req.expert_cache)
    for (const flyx_expert_cache_layer& l : expert_cache_layers(*req.api, req.bmodel))
      if (l.live) expert_cache_live_layers_.push_back(l.layer);

  // Reconcile allocator-owned host-tier facts against the backend's actual post-publish live backing (ABI 120)
  // whenever the backend reports them (mock backends leave sentinel 0xFF and keep intent-based updates above).
  const bool has_live_tiers =
      std::any_of(live_host_tier.begin(), live_host_tier.end(), [](uint8_t v) { return v != uint8_t(0xFFu); });
  if (next_weights && (has_live_tiers || !fill.empty()))
    next_weights = resident_weights(entry->flat, next_weights->known_classes_mask, active_weights_, next_weights,
                                    live_host_tier, fill);
  if (has_live_tiers) {
    next_pinned_opt.reset();
    next_pageable_opt.reset();
    // The bound layout's single_copy says whether moving a resident off the device must copy it back (no host copy
    // left). The flat plan carries core's intent (release_source_on_move); the backend may keep a host mirror anyway
    // (its dual-copy pool prefix) or hold no host copy of an object the intent left dual, so the live tier decides.
    if (sets_last_decode) {
      std::shared_ptr<DecodePool> reconciled_pool;
      ObjectsByKey by_key(entry->flat.objects);
      for (size_t i = 0; i < next_decode_pool->slots.size(); ++i) {
        const DecodePool::Slot& s = next_decode_pool->slots[i];
        const int id = by_key.find(s.key, s.object);
        if (id < 0 || live_host_tier[size_t(id)] > 2u) continue;
        const bool live_dual = live_host_tier[size_t(id)] <= 1u;
        if (s.dual_copy == live_dual) continue;
        if (!reconciled_pool) reconciled_pool = std::make_shared<DecodePool>(*next_decode_pool);
        reconciled_pool->slots[i].dual_copy = live_dual;
      }
      if (reconciled_pool) {
        reconciled_pool->seal();
        next_decode_pool = std::move(reconciled_pool);
        if (decode_pool_ && *decode_pool_ == *next_decode_pool) next_decode_pool = decode_pool_;
      }
    }
    inputs_changed = reconcile_host_tiers(entry->flat.objects, live_host_tier, has_fixed_host_tiers_,
                                          /*promote_host_read=*/true, session_pinned_keys_, host_pageable_keys_,
                                          &next_pinned_opt, &next_pageable_opt);
  }

  // Commit (no allocation below).
  const bool decode_pool_changed = sets_last_decode && next_decode_pool != decode_pool_;
  uint64_t next_res_hash = 0;
  if (sets_last_decode) {
    if (!last_decode_same) last_decode_resident_keys_.swap(next_last_decode);
    next_res_hash = last_decode_resident_keys_.hash();
    decode_pool_.swap(next_decode_pool);
  }
  if (next_pinned_opt) session_pinned_keys_.swap(*next_pinned_opt);
  if (next_pageable_opt) host_pageable_keys_.swap(*next_pageable_opt);
  if (inputs_changed) mark_inputs_changed();
  // The backend's own active classes bound what is known.
  if (next_weights && (next_weights->known_classes_mask & ~out_mask) != 0) next_weights.reset();
  CompileKey next_active_key = ckey;
  if (entry->pos_invariant) next_active_key = any_position(next_active_key);
  // The inputs this publish itself changed (its host_read keys now pinned) are the bound plan's own: compiling the
  // same request again would bind the same tiers, so the bound key carries the post-publish version.
  next_active_key.inputs_version = inputs_version_;
  next_active_key.decode_pool_hash = (p.phase == 0) ? decode_pool_hash() : 0;
  auto same_shared_decode_base = [](const CompileKey& a, const CompileKey& b) noexcept -> bool {
    return a.bm == b.bm && a.phase == interfaces::ManifestPhase::decode &&
           b.phase == interfaces::ManifestPhase::decode && a.order == b.order && a.speculation == b.speculation &&
           a.kv_draft == b.kv_draft && a.kv_indexed == b.kv_indexed && a.kv_format == b.kv_format &&
           a.expert_group == b.expert_group && a.active_classes_mask == b.active_classes_mask &&
           a.granule_bytes == b.granule_bytes && a.has_vmm == b.has_vmm && a.vmm_map_bits == b.vmm_map_bits &&
           a.vmm_unmap_bits == b.vmm_unmap_bits && a.vmm_access_bits == b.vmm_access_bits &&
           a.inputs_version == b.inputs_version;
  };
  if (p.phase == 1) {
    // Session-scoped KV keys make p.layout_hash differ across concurrent sessions even when the shared decode weights
    // layout is identical. Preserve earlier sessions' active entries whenever the shared decode pool, active weights,
    // layer residency, and compile options did not change (PagedRuntime::load_plan keeps other sessions' KV mapped).
    const auto& committed_layers = layers_same ? active_layers_ : next_layers;
    const bool keep_other_sessions =
        active_valid_ && active_phase_ == 1 && !inputs_changed && !decode_pool_changed &&
        same_shared_decode_base(active_.key, next_active_key) &&
        plan::same_weight_layout(active_weights_, next_weights) &&
        (layers_same || layers_match(active_layers_, committed_layers, /*compare_expert_ids=*/false));
    if (!keep_other_sessions) {
      active_decode_keys_.clear();
    } else {
      active_decode_keys_.erase(
          std::remove_if(active_decode_keys_.begin(), active_decode_keys_.end(),
                         [&](const ActiveEntry& e) { return e.key.session_id == next_active_key.session_id; }),
          active_decode_keys_.end());
      if (active_decode_keys_.size() >= kMaxActiveDecodeKeys) {
        active_decode_keys_.erase(active_decode_keys_.begin());
      }
    }
    active_decode_keys_.push_back({next_active_key, entry->layout_hash, entry->padded_need, next_res_hash});
  } else {
    active_decode_keys_.clear();
  }
  active_valid_ = true;
  active_ = {next_active_key, entry->layout_hash, entry->padded_need, next_res_hash};
  active_phase_ = p.phase;
  if (p.phase == 1) {
    active_kv_indexed_ = p.kv_indexed;
    decode_ring_.store(p.decode_ring_bytes > 0, std::memory_order_relaxed);
  }
  active_recheck_ = p.phase == 0;
  if (p.phase == 0) stage_ring_bytes_ = next_peaks.stage_ring_bytes;
  session_pinned_peak_bytes_ = std::max(session_pinned_peak_bytes_, next_peaks.host_peak_bytes);
  active_peaks_ = std::move(next_peaks);
  if (!layers_same) active_layers_.swap(next_layers);
  active_weights_ = std::move(next_weights);
  ++epoch_;
  guard.committed = true;
  if (p.phase == 1 && on_decode_bound_) on_decode_bound_(cplan.round_graphs, p.lent_graph_bytes);
  out.out_active_classes_mask = out_mask;
  out.ok = true;
  return out;
}

PlanAllocator::Compile PlanAllocator::compile(const AllocateRequest& req, const interfaces::ManifestRequest& mr,
                                              const CompileKey& ckey, uint64_t limit, uint64_t room,
                                              uint64_t carried_bytes, bool shared, bool ahead,
                                              CompiledEntry& compiled, PreparedExecution& out) const {
  const plan::UnifiedPlan& p = *req.plan;
  if (!req.build_manifest) {
    out.failure = PrepareFailure::rejected;
    out.error = "PlanAllocator::prepare: missing build_manifest callback";
    return Compile::refused;
  }

  const bool reuse_manifest = p.manifest && plan::same_manifest_request(mr, p.manifest_req);
  interfaces::ResourceManifest built_manifest;
  if (!reuse_manifest && ahead) {
    std::optional<interfaces::ResourceManifest> quoted = req.build_manifest_ahead(mr);
    if (!quoted) return Compile::needs_backend;
    built_manifest = std::move(*quoted);
  } else if (!reuse_manifest) {
    built_manifest = req.build_manifest(mr);
  }
  const interfaces::ResourceManifest& manifest = reuse_manifest ? *p.manifest : built_manifest;
  // A refused manifest (a session geometry too small for the pass, a cache with no home, ...) binds nothing: it is
  // never "nothing to bind", which would leave the backend running the previous binding for this pass.
  if (!manifest.refusal.empty()) {
    out.failure = PrepareFailure::rejected;
    out.error = "PlanAllocator::prepare: the model refused the pass's manifest: " + manifest.refusal;
    return Compile::refused;
  }
  if (manifest.objects.empty()) {
    // Nothing to bind: the backend keeps whatever it holds.
    out.ok = true;
    out.already_active = true;
    return Compile::nothing_to_bind;
  }

  // The plan's decisions on this pass's own manifest, by stable key, with the session's host-tier facts.
  plan::WalkSource src;
  src.phase = p.phase;
  src.walk_plan = &p.walk_plan;
  src.manifest = p.manifest.get();
  src.layout_hash = p.layout_hash;
  src.shape = req.shape();
  src.hashed_classes_mask = req.active_classes_mask;
  src.kv_indexed = p.kv_indexed;
  src.resident_keys = &p.resident_keys;
  src.host_read_keys = &p.host_read_keys;
  src.host_compute_keys = &p.host_compute_keys;
  src.off_gpu_keys = &p.off_gpu_keys;
  // A manual plan's rules with or without its manifest: without one they place the pass, with one they leave its
  // residents' moves_off open to completion by key (walk_projection.h; UnifiedPlanner prices the same source).
  // Manual is the plan's explicit origin, never inferred from its hand_plan content (an automatic winner may
  // carry an exported one; an all-default manual plan is still manual).
  src.hand_plan = p.manual_origin ? &p.hand_plan : nullptr;
  plan::HostTierFacts facts;
  facts.session_pinned_keys = &session_pinned_keys_;
  facts.other_phase_off_gpu_keys = &other_phase_off_gpu_keys_;
  facts.fixed = has_fixed_host_tiers_;
  facts.fixed_pageable_keys = &host_pageable_keys_;
  const plan::PassProjection proj = plan::project_pass_walk_plan(src, manifest, mr.kv_indexed, facts);
  if (!proj.ok) {
    out.failure = PrepareFailure::rejected;
    out.error = "PlanAllocator::prepare: " + proj.error;
    return Compile::refused;
  }
  const plan::WalkPlan& wp = proj.wp;
  if (shared && !keeps_state_on_device(manifest, wp)) {
    out.failure = PrepareFailure::rejected;
    out.error = "PlanAllocator::prepare: the pass keeps K/V or state off the device: no shared bind";
    return Compile::refused;
  }
  // The plan's own walk plan on the pass shape it was solved for: anything else is another layout.
  const bool own_shape = proj.source == plan::ProjectionSource::own && solved_pass_shape(p, mr);
  // The planner's decisions on its own shape keep its layout name (the steady decode fast path compares it); its
  // walk (peaks) is its own only under the classes it walked.
  const bool planners_layout = proj.same_as_source && own_shape;
  const bool planners_walk = planners_layout && (!p.manifest || p.walk_arena_mask == req.active_classes_mask);

  plan::PassWalkContract contract;
  contract.phase = p.phase;
  contract.active_classes_mask = req.active_classes_mask;
  contract.vmm = req.vmm_cost;
  contract.held_granule_bytes = req.held_granule_bytes;
  contract.include_lent_in_arena = req.include_lent_in_arena;
  contract.carried_prefill_bytes = carried_bytes;
  contract.stage_ring_floor_bytes = p.stage_ring_floor_bytes;
  const plan::WalkOptions wopt = plan::pass_walk_options(contract);

  const bool reuse_walk = reuse_manifest && planners_walk && p.walk_result.valid &&
                          p.walk_arena_mask == wopt.stream_arena_kind_mask &&
                          p.walk_include_lent == wopt.include_lent_in_arena &&
                          p.walk_granule_bytes == wopt.held_granule_bytes &&
                          p.walk_carried_prefill_bytes == wopt.carried_prefill_bytes &&
                          p.walk_result.stage_ring_floor_bytes == wopt.stage_ring_floor_bytes;
  const std::vector<plan::DenseCpuFit> no_fits;
  const auto& fits = req.dense_cpu_fits ? *req.dense_cpu_fits : no_fits;
  plan::WalkResult computed_wr;
  if (!reuse_walk) {
    computed_wr = plan::walk(manifest, wp, wopt);
    // A decode walk plan of its own (projected or re-walked) stages the groups it leaves pageable for the same
    // rounds the planner priced, and holds its dense ring in place of the walk's arena share as the planner's walk
    // does; a prefill plan has neither.
    if (computed_wr.valid && p.phase == 1) {
      computed_wr.pageable_stage_bytes = plan::decode_pageable_stage_bytes(manifest, wp, p.pageable_stage_rounds);
      computed_wr.held_peak_bytes =
          plan::decode_ring_held_bytes(manifest, wp, computed_wr, fits, wopt.held_granule_bytes);
    }
  }
  const plan::WalkResult& wr = reuse_walk ? p.walk_result : computed_wr;
  if (!wr.valid) {
    out.failure = PrepareFailure::rejected;
    out.error = std::string("PlanAllocator::prepare walk failed: ") + (wr.error ? wr.error : "invalid walk");
    return Compile::refused;
  }

  // The decode pool's slots on this pass's manifest, by key (ids may differ across manifests): `cur_decode_layout`
  // holds those of the weights this pass knows, `decode_slots_taken` every slot (object -1: only the decode reads it).
  plan::PoolLayout cur_decode_layout, decode_slots_taken;
  if (decode_pool_) plan::bound_pool_on(manifest, *decode_pool_, &cur_decode_layout, &decode_slots_taken);

  plan::StreamArenaOptions arena_opt;
  arena_opt.object_kind_mask = req.active_classes_mask;
  arena_opt.include_workspace = (p.phase == 0);
  arena_opt.include_lent = ckey.include_lent;
  arena_opt.carried_prefill_bytes = carried_bytes;
  if (ckey.promote_to_decode) arena_opt.decode_layout = &cur_decode_layout;
  plan::StreamArenaPlan arena_plan;
  if (p.phase == 1) {
    // A decode plan streams its dense layers through the dense ring, never through pieces of an arena: its arena is
    // the ring's two slots, placed above its slots below, where a prompt's arena takes the same granules
    // (prefill_arena_offset) while the decode is not bound.
    arena_plan.arena_bytes = plan::decode_ring_bytes(manifest, wp, fits);
  } else {
    arena_plan = plan::plan_stream_arena(manifest, wp, wr, arena_opt);
    std::string arena_why;
    if (!arena_plan.valid || !plan::validate_stream_arena(manifest, wp, wr, arena_plan, &arena_why)) {
      out.failure = PrepareFailure::rejected;
      out.error = std::string("PlanAllocator::prepare stream arena failed: ") +
                  (!arena_plan.valid ? (arena_plan.error.empty() ? "invalid arena" : arena_plan.error) : arena_why);
      return Compile::refused;
    }
  }

  // Build core-owned PoolLayout for this pass's resident objects.
  plan::PoolLayoutRequest lreq;
  lreq.fixed_va.assign(manifest.objects.size(), 0);
  const uint64_t gran = ckey.granule_bytes > 0 ? ckey.granule_bytes : (2ull << 20);
  const auto round_up = [gran](uint64_t bytes) { return ((bytes + gran - 1) / gran) * gran; };
  uint64_t packable_sum = 0, fixed_weights = 0;
  for (const auto& o : manifest.objects) {
    const size_t id = size_t(o.id);
    if (id >= wp.keep.size() || wp.keep[id] != plan::Keep::resident || o.bytes == 0) continue;
    lreq.objects.push_back(o.id);
    if (!is_weight_kind(o.kind) || fixed_va_weight_keys_.count(key_of(o)) != 0) {
      lreq.fixed_va[id] = 1;
      if (is_weight_kind(o.kind)) fixed_weights += round_up(o.bytes);
    } else {
      packable_sum += (o.bytes + plan::kPoolSlotAlignment - 1) & ~(plan::kPoolSlotAlignment - 1);
    }
  }
  plan::PoolLayout active_pool_layout;
  // The decode pool's end (its ring's where it has one), or its last known slot's.
  const uint64_t prev_end = decode_slots_taken.end_bytes;
  uint64_t floor_aligned =
      (arena_plan.arena_bytes + plan::kPoolSlotAlignment - 1) & ~(plan::kPoolSlotAlignment - 1);
  const uint64_t packed = round_up(floor_aligned + packable_sum);
  // The walk prices a dense pool plus the current session's active KV spans, workspace and staging.
  // Keeping old offsets spends *additional* pages on holes. Only the walk's spare granules can pay for
  // those, even when the previous decode already mapped them. A zero budget means no ceiling supplied.
  const uint64_t compact_need = std::max(device_need(wr), packed + fixed_weights);
  const uint64_t spare = limit - std::min(limit, compact_need);
  // A decode pool's room (in `limit`) counts as spare, so its hard ceiling is at least packed + room where the walk
  // fills its budget; with no budget supplied, the room is anchored to what this plan packs, so that swap after swap
  // the pool never grows past it.
  const uint64_t hard_ceil = limit ? packed + (spare / gran) * gran
                                   : std::max(round_up(prev_end), room ? round_up(packed + room) : packed);
  uint64_t soft_ceil = std::clamp(round_up(prev_end), packed, hard_ceil);
  if (p.phase == 1) {
    // Holes and tail first within soft_ceil, then within hard_ceil, before any slot that stays is moved; the ring
    // goes above the slots, inside both.
    const auto below_ring = [&](uint64_t ceil) { return ceil - std::min(ceil, floor_aligned); };
    active_pool_layout =
        cur_decode_layout.slots.empty()
            ? plan::build_pool_layout(manifest, lreq)
            : plan::update_pool_layout(manifest, lreq, &cur_decode_layout, below_ring(soft_ceil), below_ring(hard_ceil));
    if (active_pool_layout.valid) {
      arena_plan.move_to((active_pool_layout.end_bytes + plan::kPoolSlotAlignment - 1) &
                         ~(plan::kPoolSlotAlignment - 1));
      active_pool_layout.dual_copy_bytes = 0;
      active_pool_layout.dual_copy_boundary = 0;
      for (plan::PoolSlotLayout& s : active_pool_layout.slots) {
        const size_t id = size_t(s.object_id);
        const bool single_copy =
            (id < wp.ownership.size() && wp.ownership[id] == plan::OwnershipPolicy::single_copy) ||
            (id < wp.host_tier.size() && wp.host_tier[id] == int8_t(FLYX_RES_HOST_NONE));
        s.dual_copy = !single_copy;
        if (s.dual_copy) {
          active_pool_layout.dual_copy_bytes += s.bytes;
          active_pool_layout.dual_copy_boundary =
              std::max(active_pool_layout.dual_copy_boundary, s.offset + s.bytes);
        }
      }
    }
  } else {
    // Where every weight the pass keeps has its decode slot and the slots leave the arena a range, nothing moves: the
    // pass reads them there and the decode after it finds them.
    std::vector<uint8_t> kept(manifest.objects.size(), 0);
    size_t without_slot = 0;
    for (int id : lreq.objects)
      if (lreq.fixed_va[size_t(id)] == 0) kept[size_t(id)] = 1, ++without_slot;
    for (const plan::PoolSlotLayout& s : cur_decode_layout.slots) without_slot -= kept[size_t(s.object_id)];
    std::optional<uint64_t> arena_at;
    // The slots of weights only the decode reads (a drafter's) are taken too, though this manifest lacks them.
    if (without_slot == 0) arena_at = plan::prefill_arena_offset(decode_slots_taken, kept, floor_aligned, hard_ceil);
    if (arena_at) {
      arena_plan.move_to(*arena_at);
    } else if (ckey.prefill_arena_floor > floor_aligned && ckey.prefill_arena_floor <= hard_ceil - packable_sum) {
      // Start the weights above the solved arena on every pass that can afford it. A shorter pass then keeps
      // the wider one's offsets instead of shifting every displaced weight down by the space its rows gave back.
      // Only the slots move. The actual arena and packed size above still charge the gap as optional padding.
      floor_aligned = ckey.prefill_arena_floor;
      soft_ceil = std::max(soft_ceil, round_up(floor_aligned + packable_sum));
    }
    if (!arena_at && !cur_decode_layout.slots.empty() && hard_ceil > soft_ceil) {
      // When displaced decode slots (offset < floor_aligned) plus newly promoted prefill residents exceed the
      // interior bytes freed above floor_aligned, keeping stationary slots untouched requires appending the excess
      // above prev_end. Raising soft_ceil (clamped to hard_ceil) avoids triggering try_slide_under's full-pool
      // cascade when the GPU has ample free room (e.g. dense/roomy models), while tight pools stay clamped.
      std::vector<uint8_t> is_packable_res(manifest.objects.size(), 0);
      for (int id : lreq.objects) {
        if (id >= 0 && size_t(id) < lreq.fixed_va.size() && lreq.fixed_va[size_t(id)] == 0)
          is_packable_res[size_t(id)] = 1;
      }
      std::vector<uint8_t> in_decode(manifest.objects.size(), 0);
      uint64_t displaced_sum = 0;
      uint64_t freed_above_floor = 0;
      for (const plan::PoolSlotLayout& s : cur_decode_layout.slots) {
        const uint64_t sb = (s.bytes + plan::kPoolSlotAlignment - 1) & ~(plan::kPoolSlotAlignment - 1);
        const bool valid_id = s.object_id >= 0 && size_t(s.object_id) < is_packable_res.size();
        if (valid_id) in_decode[size_t(s.object_id)] = 1;
        const bool stays = valid_id && is_packable_res[size_t(s.object_id)] != 0;
        if (s.offset < floor_aligned) {
          if (stays) displaced_sum += sb;
        } else if (!stays) {
          freed_above_floor += sb;
        }
      }
      for (int id : lreq.objects) {
        if (id >= 0 && size_t(id) < is_packable_res.size() && is_packable_res[size_t(id)] != 0 &&
            in_decode[size_t(id)] == 0) {
          const uint64_t sb =
              (manifest.objects[size_t(id)].bytes + plan::kPoolSlotAlignment - 1) & ~(plan::kPoolSlotAlignment - 1);
          displaced_sum += sb;
        }
      }
      if (displaced_sum > freed_above_floor) {
        const uint64_t extra = displaced_sum - freed_above_floor;
        const uint64_t stationary_end = (prev_end <= UINT64_MAX - extra) ? (prev_end + extra) : UINT64_MAX;
        const uint64_t stationary_ceil =
            (stationary_end <= UINT64_MAX - (gran - 1)) ? (((stationary_end + gran - 1) / gran) * gran) : UINT64_MAX;
        soft_ceil = std::min(hard_ceil, std::max(soft_ceil, stationary_ceil));
      }
    }
    active_pool_layout = plan::build_prefill_resident_slots(
        manifest, lreq, arena_at ? 0 : floor_aligned,
        cur_decode_layout.slots.empty() ? nullptr : &cur_decode_layout, soft_ceil, hard_ceil);
  }
  if (!active_pool_layout.valid) {
    out.failure = PrepareFailure::rejected;
    out.error = "PlanAllocator::prepare pool layout failed: " + active_pool_layout.error;
    return Compile::refused;
  }

  const uint64_t mapped =
      round_up(std::max(active_pool_layout.end_bytes, arena_plan.pool_offset + arena_plan.arena_bytes));
  if (mapped > packed) {
    const uint64_t padding = mapped - packed;
    compiled.padded_need = compact_need + std::min(padding, UINT64_MAX - compact_need);
  }
  compiled.flat = plan::flatten_resource_plan(
      manifest, wr, mr, 0, nullptr, &wp, &arena_plan, &active_pool_layout,
      (p.phase == 0 && !cur_decode_layout.slots.empty()) ? &cur_decode_layout : nullptr, ckey.promote_to_decode);
  if (p.phase == 1) {
    auto pool = std::make_shared<DecodePool>();
    pool->slots.reserve(active_pool_layout.slots.size());
    for (const plan::PoolSlotLayout& s : active_pool_layout.slots)
      pool->slots.push_back(
          {key_of(manifest.objects[size_t(s.object_id)]), s.offset, s.bytes, s.object_id, s.dual_copy});
    pool->end_bytes = std::max(active_pool_layout.end_bytes, arena_plan.pool_offset + arena_plan.arena_bytes);
    pool->seal();
    compiled.decode_pool = std::move(pool);
  }
  compiled.weights = bound_weights(manifest, compiled.flat, active_weights_);
  compiled.projected = !own_shape;
  compiled.retiered = proj.retiered;
  compiled.source = proj.source;
  compiled.missing = proj.missing;
  // A walk plan or shape the planner did not hash is named by its own layout.
  compiled.layout_hash =
      planners_layout ? p.layout_hash
                      : plan::pass_layout_hash(manifest, wp,
                                               plan::HandPlanShape{mr.rows, mr.order, mr.sub_rows, mr.pass_rows},
                                               p.phase, req.active_classes_mask, mr.kv_indexed);
  // Every prefill pass: its budgets are live. A decode round: only a walk the planner did not choose (its own was
  // solved against the steady decode budgets, and a steady round must not query).
  compiled.recheck_peaks = p.phase == 0 || !planners_walk;
  compiled.peaks = peak_fields(wr);
  compiled.pos_invariant = wr.resident_spans.empty() && keeps_state_on_device(manifest, wp);
  for (const auto& o : manifest.objects) {
    const size_t id = size_t(o.id);
    if (id < wp.keep.size() && wp.keep[id] == plan::Keep::host_read) {
      if (plan::host_copy_pageable(wp, id)) compiled.pageable_host_keys.push_back(key_of(o));
      else compiled.host_read_keys.push_back(key_of(o));
    }
  }

  return Compile::entry;
}

PlanAllocator::CompilingAhead PlanAllocator::compile_ahead(const AllocateRequest& req) {
  join_ahead();
  ahead_.clear();
  if (!req.plan || !req.plan->ok || req.plan->phase != 0 || !req.api || !req.bmodel ||
      !flyx_backend_has_resource_plan(req.api) || !req.build_manifest || !req.build_manifest_ahead)
    return {};
  const plan::UnifiedPlan& p = *req.plan;
  // The budgets, key and limit prepare_on derives for this request now; its prepare derives its own again.
  std::optional<plan::PrefillBudgets> budgets;
  if (req.budget_for_shape) budgets = req.budget_for_shape(req.shape());
  auto work = std::make_unique<AheadWork>();
  work->req = req;
  work->req.bound_model = nullptr;  // the jobs carry the manifest requests built from the caller's binding
  work->carried_bytes = budgets ? budgets->carried_prefill_bytes : 0;
  work->limit = device_limit(budgets ? budgets->device_bytes : 0, req.device_budget_ceiling_bytes);
  work->epoch = epoch_;
  // Served without a compile: the fast path, or a cached bind under the limit (prepare_on's own tests).
  const auto served = [&](const CompileKey& key) {
    uint64_t matched_layout_hash = 0;
    if (matches_active(key, work->limit, &matched_layout_hash)) return true;
    const auto it = find_compiled(key);
    return it != cache_.end() && !(work->limit && it->second.padded_need > work->limit);
  };
  // prepare()'s order: the prompt's shared bind where it is tried, and the pass's own should that be refused.
  if (const std::optional<interfaces::ManifestRequest> shared = shared_request(req, p)) {
    const CompileKey key = make_key(req, p, *shared, work->carried_bytes);
    if (served(key)) return {};
    work->jobs.push_back({*shared, key, /*shared=*/true});
  }
  const interfaces::ManifestRequest mr = manifest_request(req, p);
  const CompileKey key = make_key(req, p, mr, work->carried_bytes);
  if (!served(key)) work->jobs.push_back({mr, key, /*shared=*/false});
  if (work->jobs.empty()) return {};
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
    for (const AheadJob& job : work.jobs) {
      CompiledAhead done;
      done.key = job.key;
      done.limit = work.limit;
      done.epoch = work.epoch;
      PreparedExecution out;
      const Compile made = compile(work.req, job.mr, job.key, work.limit, /*room=*/0, work.carried_bytes, job.shared,
                                   /*ahead=*/true, done.entry, out);
      if (made != Compile::entry && made != Compile::refused) return;  // compiled at its prepare
      done.refused = made == Compile::refused;
      done.failure = out.failure;
      done.error = std::move(out.error);
      ahead_.push_back(std::move(done));
      if (!job.shared || made == Compile::entry) return;  // a shared bind refused: the pass's own is next
    }
  } catch (...) {
    // Whatever throws here throws again where its prepare compiles it.
  }
}

std::optional<PlanAllocator::Compile> PlanAllocator::take_ahead(const CompileKey& key, uint64_t limit,
                                                                CompiledEntry& compiled, PreparedExecution& out) {
  for (auto it = ahead_.begin(); it != ahead_.end(); ++it) {
    if (it->key != key || it->limit != limit || it->epoch != epoch_) continue;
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
