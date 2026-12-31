// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/load_placement.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/plan_contents.h"
#include "core/plan/sort_value.h"
#include "core/plan/walk_index.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>

namespace flyx::plan {
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

void set_load_reservation(flyx_res_layout& result, const LoadReservation* hand, uint64_t decode_estimate) {
  // The shared VA range covers both streaming and packed residents. Reserving VA does not map device pages.
  if (hand) {
    result.pinned_peak_bytes = hand->host_peak_bytes;
    result.device_pool_va_bytes =
        std::max({result.device_pool_va_bytes, hand->stream_arena_bytes, hand->held_peak_bytes, decode_estimate});
  } else {
    result.device_pool_va_bytes = std::max(result.device_pool_va_bytes, decode_estimate);
  }
}

uint64_t pinned_budget_limit(uint64_t available, int64_t explicit_mb) {
  if (explicit_mb <= 0 || uint64_t(explicit_mb) > (UINT64_MAX >> 20)) return available;
  const uint64_t cap = uint64_t(explicit_mb) << 20;
  return available ? std::min(available, cap) : cap;
}

namespace {

struct HostHeadroom {
  uint64_t max_layer = 0;
  uint64_t lbl_pinned = 0;
  uint64_t effective() const { return std::max(max_layer, lbl_pinned); }
};

// The layer-by-layer prompt pass the load leaves host room for, its weights streamed from pinned copies or, pageable,
// through the pinned stage ring.
WalkPlan layer_by_layer_plan(const ResourceManifest& m, bool full_device_kv, bool pageable_weights) {
  WalkPlan p = floor_plan(m);
  p.stage_ahead = std::max(p.stage_ahead, 2);
  p.host_pageable.assign(m.objects.size(), 0);
  for (const auto& o : m.objects) {
    const size_t id = size_t(o.id);
    if (is_weight_object_kind(o.kind)) {
      p.keep[id] = Keep::streamed;
      p.host_pageable[id] = pageable_weights ? 1 : 0;
    } else if (o.kind == ObjectKind::recurrent_state || (o.kind == ObjectKind::kv_exact && full_device_kv)) {
      p.keep[id] = Keep::resident;
    } else if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::kv_draft) {
      p.keep[id] = Keep::host_read;
      p.host_pageable[id] = 1;  // host-backed KV lives in pageable RAM, not the pinned weight stage ring
    }
  }
  return p;
}

// Physical streaming + layer-by-layer host scratch headroom derived directly from the manifest's largest layer and
// (when available) the layer-by-layer prefill manifest walked with stage_ahead=2 — zero hardcoded MiB ladders.
HostHeadroom manifest_host_headroom(const LoadPlacementInput& in) {
  const auto& m = in.manifest;
  std::map<int, uint64_t> layer_weights;
  for (const auto& o : m.objects) {
    if (!o.bytes) continue;
    if (is_weight_object_kind(o.kind) && o.owner.kind == OwnerKind::layer) {
      layer_weights[o.owner.index] += o.bytes;
    }
  }
  HostHeadroom h;
  for (const auto& [_, bytes] : layer_weights) h.max_layer = std::max(h.max_layer, bytes);
  if (in.lbl_manifest && !in.lbl_manifest->objects.empty() && !in.lbl_manifest->steps.empty()) {
    const auto& lm = *in.lbl_manifest;
    // Pageable weights stream through the pinned stage ring without double-counting weight pins.
    const WalkPlan lp = layer_by_layer_plan(lm, in.full_device_kv, /*pageable_weights=*/true);
    const WalkResult lwr = walk(lm, lp, in.options);
    if (lwr.valid) h.lbl_pinned = lwr.host_peak_bytes;
  }
  return h;
}

// Host memory beside the pinned weights. Each phase has its own peak. The one that pins the most need not use the
// most RAM, and the phases do not overlap.
struct HostStateNeed {
  uint64_t pinned = 0;
  uint64_t ram = 0;
  bool valid = true;

  void take(const WalkResult& wr) {
    if (!wr.valid) {
      valid = false;
      return;
    }
    uint64_t weights = 0;  // a weight's host copy lives for the whole walk
    for (size_t kind = 0; kind < wr.host_peak_by_kind.size(); ++kind)
      if (is_weight_object_kind(ObjectKind(kind))) weights += wr.host_peak_by_kind[kind];
    const uint64_t state = wr.host_peak_bytes - weights;
    pinned = std::max(pinned, state);
    ram = std::max(ram, state + wr.private_pageable_bytes);
  }

  bool holds(const PrefillBudgets& budgets, uint64_t weights, uint64_t reserve = 0) const {
    const PinnedCap cap = budgets.pinned_cap().less(reserve);
    return valid && cap.holds(pinned) && cap.less(pinned).holds(weights) &&
           (!budgets.ram_bytes || (ram <= budgets.ram_bytes && weights <= budgets.ram_bytes - ram));
  }
};

// The other phases' state beside the load's pinned copies, shared by the full mirror and the prefix search.
HostStateNeed other_phase_state(const LoadPlacementInput& in, const UnifiedPlan* decode) {
  HostStateNeed state;
  if (in.lbl_manifest && !in.lbl_manifest->objects.empty() && !in.lbl_manifest->steps.empty()) {
    const auto& m = *in.lbl_manifest;
    state.take(walk(m, layer_by_layer_plan(m, in.full_device_kv, /*pageable_weights=*/false), in.options));
  }
  if (!decode || !decode->manifest) return state;
  const auto& m = *decode->manifest;
  WalkPlan plan = decode->walk_plan;
  for (const auto& o : m.objects) {
    if (!is_weight_object_kind(o.kind)) continue;
    const size_t id = size_t(o.id);
    if (id < plan.host_pageable.size()) plan.host_pageable[id] = 0;
    if (id < plan.host_tier.size()) plan.host_tier[id] = int8_t(FLYX_RES_HOST_PINNED);
  }
  state.take(walk(m, plan, in.options));
  return state;
}

// The backend maps whole granules for each layer's pinned expert groups together and for the other pinned weights
// together, every object from a 256-byte boundary. This applies even when no device weight has a host mirror.
uint64_t pinned_weight_bytes(const ResourceManifest& manifest, const WalkPlan& plan, uint64_t granule) {
  std::map<int, uint64_t> expert_layers;
  uint64_t others = 0;
  for (const auto& o : manifest.objects) {
    if (!is_weight_object_kind(o.kind)) continue;
    const size_t id = size_t(o.id);
    if (plan.keep[id] == Keep::resident && plan.ownership[id] == OwnershipPolicy::single_copy) continue;
    if (host_copy_pageable(plan, id)) continue;  // private copies are already in the walk's RAM peak
    (o.kind == ObjectKind::expert_group ? expert_layers[o.owner.index] : others) += (o.bytes + 255) & ~uint64_t(255);
  }
  const auto granules = [granule](uint64_t bytes) {
    return granule > 1 ? ceil_granules(bytes, granule) * granule : bytes;
  };
  uint64_t sum = granules(others);
  for (const auto& [_, bytes] : expert_layers) sum += granules(bytes);
  return sum;
}

bool host_fits(const LoadPlacementInput& in, const WalkPlan& plan, const WalkResult& result, HostStateNeed state,
               uint64_t lbl_headroom = 0, uint64_t reserve = 0) {
  const auto& opts = in.options;
  const uint64_t granule = opts.vmm ? opts.vmm->granule_bytes : opts.held_granule_bytes;
  state.take(result);
  state.pinned = std::max(state.pinned, lbl_headroom);
  return state.holds(in.budgets, pinned_weight_bytes(in.manifest, plan, granule), reserve);
}

// Give every weight a pinned host copy, those on the device too, where the pinned and RAM budgets hold the copies
// beside what each phase keeps in host memory: this pass, the layer-by-layer prompt pass and the decode layout.  The
// pinned budget keeps mirror_pinned_reserve beside them.  No weight is then staged, so no ring is reserved for one.
// K/V in host memory grows with the context and may itself be staged: a load that keeps any there is not placed so.
// False leaves `out` as it was.
bool mirror_every_weight(const LoadPlacementInput& in, const WalkIndex& index, HostStateNeed state, LoadPlacement& out) {
  if (in.dual_copy_cap_bytes > 0 && out.pool_layout.end_bytes > in.dual_copy_cap_bytes) return false;
  const auto& m = index.manifest();
  WalkPlan trial = out.plan;
  for (const auto& o : m.objects) {
    const size_t id = size_t(o.id);
    if (!o.bytes) continue;
    if (o.kind == ObjectKind::kv_exact && trial.keep[id] != Keep::resident) return false;
    if (!is_weight_object_kind(o.kind)) continue;
    trial.host_pageable[id] = 0;
    if (trial.keep[id] != Keep::resident) continue;
    trial.ownership[id] = OwnershipPolicy::keep_host_for_streaming;
    trial.moves_off_device_in_other_phase[id] = 1;
  }
  WalkResult result = walk(index, trial, in.options);
  if (!host_fits(in, trial, result, state, 0, in.mirror_pinned_reserve)) return false;
  out.plan = std::move(trial);
  out.walk = std::move(result);
  tag_dual_copy(out.pool_layout, UINT64_MAX);
  return true;
}

class ExpertOrder {
 public:
  explicit ExpertOrder(const LoadPlacementInput& in) : in_(in) {
    for (const auto& step : in.manifest.steps) {
      for (const auto& use : step.uses) {
        if (size_t(use.object) >= in.manifest.objects.size()) continue;
        const auto& o = in.manifest.objects[size_t(use.object)];
        if (o.kind == ObjectKind::dense_weights && o.owner.kind == OwnerKind::layer) ++visits_[o.owner.index];
      }
    }
  }

  bool hotter(int a, int b) const {
    const auto& x = in_.manifest.objects[size_t(a)];
    const auto& y = in_.manifest.objects[size_t(b)];
    const float dx = sort_value(density(x)), dy = sort_value(density(y));
    if (dx != dy) return dx > dy;
    if (x.expert_first != y.expert_first) return x.expert_first < y.expert_first;
    if (x.owner.index != y.owner.index) return x.owner.index < y.owner.index;
    return a < b;
  }

  double density_of(int id) const { return density(in_.manifest.objects[size_t(id)]); }

 private:
  double density(const ResourceObject& o) const {
    const int layer = o.owner.index;
    const auto v = visits_.find(layer);
    const auto n = in_.expert_count.find(layer);
    const double heat = in_.heat.heat_share(layer, int(o.expert_first), int(o.expert_count),
                                            n == in_.expert_count.end() ? 0 : n->second);
    return double(v == visits_.end() ? 1 : v->second) * heat * double(1ull << 30) /
           double(std::max<uint64_t>(o.bytes, 1));
  }
  const LoadPlacementInput& in_;
  std::unordered_map<int, int> visits_;
};

bool spill_host_only_weights(const LoadPlacementInput& in, const WalkIndex& index, const ExpertOrder& order,
                             uint64_t lbl_headroom, LoadPlacement& out) {
  const auto& m = index.manifest();
  std::vector<int> priority, protected_ids;
  for (const auto& o : m.objects) {
    if (!is_weight_object_kind(o.kind) || !o.bytes || out.plan.keep[size_t(o.id)] == Keep::resident) continue;
    (in.pinned.count(unscoped_object_key_of(o)) ? protected_ids : priority).push_back(o.id);
  }
  // Keep dense weights pinned ahead of streamed experts.
  std::sort(priority.begin(), priority.end(), [&](int a, int b) {
    const bool x = m.objects[size_t(a)].kind == ObjectKind::expert_group;
    const bool y = m.objects[size_t(b)].kind == ObjectKind::expert_group;
    if (x != y) return !x;
    return x ? order.hotter(b, a) : a < b;
  });
  // Among decode host_read weights, keep hotter experts pinned and spill the coldest ones first.
  std::sort(protected_ids.begin(), protected_ids.end(), [&](int a, int b) {
    const bool x = m.objects[size_t(a)].kind == ObjectKind::expert_group;
    const bool y = m.objects[size_t(b)].kind == ObjectKind::expert_group;
    if (x != y) return !x;
    return x ? order.hotter(a, b) : a < b;
  });
  priority.insert(priority.begin(), protected_ids.begin(), protected_ids.end());
  WalkPlan best;
  WalkResult best_walk;
  auto fits = [&](size_t keep) {
    WalkPlan trial = out.plan;
    for (size_t i = 0; i < priority.size(); ++i) trial.host_pageable[size_t(priority[i])] = i >= keep ? 1 : 0;
    auto result = walk(index, trial, in.options);
    if (!host_fits(in, trial, result, {}, lbl_headroom)) return false;
    best = std::move(trial);
    best_walk = std::move(result);
    return true;
  };
  size_t lo = protected_ids.size(), hi = priority.size();
  // Spilling a large weight can cost more in ring space than it saves. Before giving up on a tier, try the
  // prefixes that keep the widest remaining weights out of the ring.
  auto find_start = [&] {
    if (fits(lo)) return true;
    uint64_t widest = 0;
    for (size_t i = hi; i > lo; --i) {
      const uint64_t bytes = m.objects[size_t(priority[i - 1])].bytes;
      if (bytes <= widest) continue;
      if (i < hi && fits(i)) {
        lo = i;
        return true;
      }
      widest = bytes;
    }
    return false;
  };
  if (!find_start()) {
    lo = 0;
    if (protected_ids.empty() || !find_start()) {
      if (!lbl_headroom) return false;
      lbl_headroom = 0;
      if (fits(hi)) lo = hi;
      else if (!find_start()) return false;
    }
  }
  while (lo < hi) {
    const size_t mid = lo + (hi - lo + 1) / 2;
    if (fits(mid)) lo = mid;
    else hi = mid - 1;
  }
  for (size_t i = lo; i < priority.size(); ++i)
    out.pinned.erase(unscoped_object_key_of(m.objects[size_t(priority[i])]));
  out.plan = std::move(best);
  out.walk = std::move(best_walk);
  out.spilled = priority.size() - lo;
  return true;
}

// The order the weights the decode layout keeps are placed in: the drafters', the head's, the dense ones and the
// tables before the experts, so where the device's memory is tight the coldest experts are left out.
constexpr int kByHeat = 4;
int decode_rank(ObjectKind kind) {
  switch (kind) {
    case ObjectKind::drafter_weights: return 0;
    case ObjectKind::head_weights: return 1;
    case ObjectKind::dense_weights: return 2;
    case ObjectKind::embed_weights: return 3;
    default: return kByHeat;
  }
}

bool is_weight(const ResourceObject& o) { return is_weight_object_kind(o.kind) && o.bytes > 0; }

// A load's placement, settled step by step (plan_load_placement).  A step returns false with out_.error set.
class LoadPlacer {
 public:
  LoadPlacer(const LoadPlacementInput& input, const UnifiedPlan* decode)
      : in_(settled(input)),
        m_(in_.manifest),
        index_(m_),
        decode_(decode && decode->ok && decode->phase == 1 ? decode : nullptr) {
    out_.pinned = in_.pinned;
    out_.plan = floor_plan(m_);
    out_.plan.host_pageable.assign(m_.objects.size(), 0);
    out_.plan.ownership.assign(m_.objects.size(), OwnershipPolicy::keep_host_for_streaming);
    out_.plan.moves_off_device_in_other_phase.assign(m_.objects.size(), 0);
  }

  LoadPlacement place() && {
    if (in_.hand) {
      place_by_hand(*in_.hand);
    } else {
      const ExpertOrder order(in_);
      place_state();
      if (decode_) seat_decode_weights(order);
      if (place_weights(order) && walked() && within_budgets()) name_weights();
    }
    return std::move(out_);
  }

 private:
  static LoadPlacementInput settled(LoadPlacementInput in) {
    in.budgets.pinned_bytes = pinned_budget_limit(in.budgets.pinned_bytes, in.explicit_pinned_mb);
    in.options.pack_resident_weights_in_pool = true;
    if (in.options.stream_arena_kind_mask == 0) in.options.stream_arena_kind_mask = ~0u;
    if (!in.options.vmm && in.options.held_granule_bytes == 0) in.options.held_granule_bytes = 2ull << 20;
    return in;
  }

  bool fail(std::string why) {
    out_.error = std::move(why);
    return false;
  }
  bool resident(const ResourceObject& o) const { return out_.plan.keep[size_t(o.id)] == Keep::resident; }
  void walk_plan() { out_.walk = walk(index_, out_.plan, in_.options); }
  bool walked() {
    return out_.walk.valid ||
           fail("load resource walk failed: " + std::string(out_.walk.error ? out_.walk.error : "invalid walk"));
  }

  // A hand-written plan (--resource-plan) taken word for word, by stable key.
  void place_by_hand(const HandLoadPlacement& hand) {
    out_.plan.pull_ahead = hand.pull_ahead;
    out_.plan.stage_ahead = hand.stage_ahead;
    for (const auto& o : m_.objects) {
      const size_t id = size_t(o.id);
      const uint64_t key = unscoped_object_key_of(o);
      if (auto it = hand.pageable.find(key); it != hand.pageable.end()) out_.plan.host_pageable[id] = it->second;
      if (in_.decode_off_gpu.count(key)) out_.plan.moves_off_device_in_other_phase[id] = 1;
      if (!is_weight_object_kind(o.kind) || !hand.resident.count(key)) continue;
      out_.plan.keep[id] = Keep::resident;
      if (o.kind == ObjectKind::expert_group) out_.plan.ownership[id] = OwnershipPolicy::single_copy;
    }
    if (!hand.pageable.empty()) apply_pinned_object_keys(m_, in_.pinned, &out_.plan);
    walk_plan();
    if (!walked()) return;
    out_.pool_layout = build_pool_layout(m_, pool_request());
    for (const auto& o : m_.objects) {
      if (!is_weight_object_kind(o.kind)) continue;
      const uint64_t key = unscoped_object_key_of(o);
      if (out_.plan.host_pageable[size_t(o.id)]) out_.pageable.insert(key);
      if (!resident(o)) continue;
      ++out_.direct_weights;
      if (out_.plan.ownership[size_t(o.id)] != OwnershipPolicy::single_copy) continue;
      out_.single_copy_keys.insert(key);
      if (o.kind != ObjectKind::expert_group) continue;
      out_.single_copy_experts = true;
      out_.pageable.insert(key);
    }
  }

  // K/V and recurrent state where the solved decode layout has them.
  void place_state() {
    for (const auto& o : m_.objects) {
      const size_t id = size_t(o.id);
      if (o.kind == ObjectKind::recurrent_state || always_resident(o.kind, o.owner.kind)) {
        out_.plan.keep[id] = Keep::resident;
      } else if (o.kind == ObjectKind::kv_exact) {
        if (in_.full_device_kv && (!decode_ || decode_->resident_keys.count(unscoped_object_key_of(o)) != 0))
          out_.plan.keep[id] = Keep::resident;
        else
          out_.plan.host_pageable[id] = 1;
      }
    }
  }

  // An object's bytes as packed, where a pack said more than the manifest.
  uint64_t packed_bytes(const ResourceObject& o) const {
    const auto it = in_.capacity.find(unscoped_object_key_of(o));
    return it != in_.capacity.end() ? std::max(o.bytes, it->second) : o.bytes;
  }

  // The device's room for weights beside what the plan so far holds there.
  uint64_t weight_room() const {
    if (in_.budgets.device_bytes == 0) return UINT64_MAX;
    ResourceManifest reservation;
    reservation.objects = m_.objects;
    WalkPlan plan = out_.plan;
    for (auto& o : reservation.objects) {
      o.bytes = packed_bytes(o);
      // Phase-2 maps no KV pages (KV commits sparsely per token, already budgeted by the decode plan at load_home_ctx);
      // do not subtract full max_ctx KV capacity from phase-2 weight pool room.
      if (o.kind == ObjectKind::kv_exact) plan.keep[size_t(o.id)] = Keep::lent;
    }
    const WalkResult held = walk(reservation, plan, in_.options);
    return held.valid && in_.budgets.device_bytes > held.held_peak_bytes
               ? in_.budgets.device_bytes - held.held_peak_bytes
               : 0;
  }

  // The weights the solved decode layout keeps on the device, of every class that moves, as many as its room holds.
  void seat_decode_weights(const ExpertOrder& order) {
    std::vector<int> candidates;
    for (const auto& o : m_.objects)
      if (is_weight(o) && decode_->resident_keys.count(unscoped_object_key_of(o))) candidates.push_back(o.id);
    std::sort(candidates.begin(), candidates.end(), [&](int a, int b) {
      const ResourceObject &x = m_.objects[size_t(a)], &y = m_.objects[size_t(b)];
      const int rx = decode_rank(x.kind), ry = decode_rank(y.kind);
      if (rx != ry) return rx < ry;
      if (rx == kByHeat) return order.hotter(a, b);
      return std::tie(x.owner.index, a) < std::tie(y.owner.index, b);
    });
    const uint64_t granule = in_.options.vmm ? in_.options.vmm->granule_bytes : in_.options.held_granule_bytes;
    const uint64_t room = weight_room();
    uint64_t pool = 0;
    for (int id : candidates) {
      const uint64_t with = pool + align_pool_slot(packed_bytes(m_.objects[size_t(id)]));
      if ((granule > 1 ? ceil_granules(with, granule) * granule : with) > room) continue;
      pool = with;
      out_.plan.keep[size_t(id)] = Keep::resident;
      out_.plan.ownership[size_t(id)] = OwnershipPolicy::single_copy;
    }
  }

  // The pool's layout asked for the resident objects, state at fixed addresses.
  PoolLayoutRequest pool_request() const {
    PoolLayoutRequest request;
    request.fixed_va.assign(m_.objects.size(), 0);
    for (const auto& o : m_.objects) {
      if (!resident(o) || !o.bytes) continue;
      request.objects.push_back(o.id);
      if (!is_weight_object_kind(o.kind)) request.fixed_va[size_t(o.id)] = 1;
    }
    return request;
  }

  bool lay_out_pool(const PoolLayoutRequest& request) {
    out_.pool_layout = build_pool_layout(m_, request);
    return out_.pool_layout.valid || fail("load pool layout failed: " + out_.pool_layout.error);
  }

  // The prompt overwrites the low end first. Where every weight keeps a pinned mirror, give
  // that end to experts a round can refill, preserving weights needed before the round can run.
  bool place_weights(const ExpertOrder& order) {
    PoolLayoutRequest request = pool_request();
    if (in_.heat.has_any_signal()) {
      request.heat.assign(m_.objects.size(), 0.0);
      for (int id : request.objects)
        if (m_.objects[size_t(id)].kind == ObjectKind::expert_group) request.heat[size_t(id)] = order.density_of(id);
    }
    if (in_.explicit_pinned_mb != 0 && decode_ && decode_->manifest)
      request.refill_layers = partial_cache_layers(*decode_->manifest, decode_->walk_plan, decode_->expert_cache_layers);
    if (!lay_out_pool(request)) return false;
    if (in_.explicit_pinned_mb == 0) {
      tag_dual_copy(out_.pool_layout, 0);
      for (const auto& o : m_.objects) {
        if (!is_weight(o) || resident(o)) continue;
        out_.plan.host_pageable[size_t(o.id)] = 1;
        out_.pinned.erase(unscoped_object_key_of(o));
        ++out_.spilled;
      }
      walk_plan();
      return true;
    }
    const HostStateNeed other = other_phase_state(in_, decode_);
    if (mirror_every_weight(in_, index_, other, out_)) return true;
    // With only a prefix mirrored, the order decides ownership. Keep the reverse-layer watermark.
    if (!request.refill_layers.empty()) {
      request.refill_layers.clear();
      if (!lay_out_pool(request)) return false;
    }
    return mirror_prefix(order, other);
  }

  // The host memory for pinned copies of weights on the device: what the weights off it, and the ring a prompt pass
  // stages pageable weights through, leave of each budget.
  uint64_t mirror_room(uint64_t need) const {
    const auto less = [](uint64_t a, uint64_t b) { return a > b ? a - b : 0; };
    for (const auto& o : m_.objects)
      if (is_weight(o) && !resident(o)) need += std::min(o.bytes, UINT64_MAX - need);
    uint64_t room = in_.dual_copy_cap_bytes > 0 ? in_.dual_copy_cap_bytes : UINT64_MAX;
    if (const PinnedCap pinned = in_.budgets.pinned_cap(); pinned.capped())
      room = std::min(room, pinned.less(need).bytes());
    if (in_.budgets.ram_bytes > 0) room = std::min(room, less(in_.budgets.ram_bytes, need));
    return room;
  }

  // Pinned copies of the pool's first weights, as many as the host holds beside each phase's own need.
  bool mirror_prefix(const ExpertOrder& order, const HostStateNeed& other) {
    const HostHeadroom ring = manifest_host_headroom(in_);
    tag_dual_copy(out_.pool_layout, mirror_room(ring.effective()));
    std::vector<int> mirrored;
    for (const PoolSlotLayout& s : out_.pool_layout.slots)
      if (s.dual_copy) mirrored.push_back(s.object_id);
    out_.plan = mirroring(mirrored, mirrored.size());
    walk_plan();
    const PinnedCap pinned = in_.budgets.pinned_cap();
    const uint64_t by_layer =
        pinned.capped() && ring.lbl_pinned > 0 && ring.lbl_pinned < pinned.bytes() ? ring.lbl_pinned : 0;
    const size_t kept = cut_mirrors(mirrored, other, by_layer);
    // With no mirrors left, charge the load's own peak. The later passes can shrink their context after
    // publication, so their tentative K/V capacity must not veto a load that fits.
    return kept > 0 || !out_.walk.valid || host_fits(in_, out_.plan, out_.walk, {}, by_layer) ||
           spill_host_only_weights(in_, index_, order, by_layer, out_) ||
           fail("initial load placement exceeds pinned host or private RAM budget after rounding weight copies");
  }

  // The plan with a pinned copy beside the first `keep` of the weights `mirrored`, the others on the device alone.
  WalkPlan mirroring(const std::vector<int>& mirrored, size_t keep) const {
    WalkPlan plan = out_.plan;
    for (size_t i = 0; i < mirrored.size(); ++i) {
      const size_t id = size_t(mirrored[i]);
      plan.ownership[id] = i < keep ? OwnershipPolicy::keep_host_for_streaming : OwnershipPolicy::single_copy;
      plan.moves_off_device_in_other_phase[id] = i < keep ? 1 : 0;
      plan.host_pageable[id] = 0;
    }
    return plan;
  }

  // Of the copies out_ has, the longest prefix whose exact walk the host holds; returns its count.
  size_t cut_mirrors(const std::vector<int>& mirrored, const HostStateNeed& other, uint64_t by_layer) {
    const auto fits = [&](const WalkPlan& plan, const WalkResult& result) {
      // The ring can be smaller than the reserve. A prefix reaching the final slot still needs the full reserve.
      const auto& slots = out_.pool_layout.slots;
      const bool all = !slots.empty() && plan.ownership[size_t(slots.back().object_id)] ==
                                             OwnershipPolicy::keep_host_for_streaming;
      return host_fits(in_, plan, result, other, by_layer, all ? in_.mirror_pinned_reserve : 0);
    };
    if (mirrored.empty() || fits(out_.plan, out_.walk)) return mirrored.size();
    size_t lo = 0, hi = mirrored.size();
    std::optional<std::pair<WalkPlan, WalkResult>> best;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo + 1) / 2;
      WalkPlan plan = mirroring(mirrored, mid);
      WalkResult result = walk(index_, plan, in_.options);
      if (fits(plan, result)) {
        lo = mid;
        best.emplace(std::move(plan), std::move(result));
      } else {
        hi = mid - 1;
      }
    }
    if (best) {
      std::tie(out_.plan, out_.walk) = std::move(*best);
    } else {
      out_.plan = mirroring(mirrored, 0);
      walk_plan();
    }
    const auto& slots = out_.pool_layout.slots;
    tag_dual_copy(out_.pool_layout, lo ? slots[lo - 1].offset + slots[lo - 1].bytes : 0);
    return lo;
  }

  bool within_budgets() {
    PrefillBudgets host = in_.budgets;
    host.device_bytes = 0;
    std::string why;
    return check_hand_plan_fit(out_.walk, m_, host, &why) || fail("initial load placement exceeds budgets: " + why);
  }

  // The weights by where they are, for the caller.
  void name_weights() {
    for (const auto& o : m_.objects) {
      if (!is_weight(o)) continue;
      const uint64_t key = unscoped_object_key_of(o);
      if (!resident(o)) {
        if (out_.plan.host_pageable[size_t(o.id)]) out_.pageable.insert(key);
        continue;
      }
      ++out_.direct_weights;
      if (out_.plan.ownership[size_t(o.id)] != OwnershipPolicy::single_copy) {
        ++out_.dual_copy_weights;
        out_.dual_copy_keys.insert(key);
        continue;
      }
      out_.single_copy_keys.insert(key);
      // Direct-to-GPU single-copy weights have no host mirror; if a wide prefill pass ever retires any of them,
      // seed pageable as their spill home so they never trigger WDDM pinned allocation storms or blow the pinned cap.
      out_.pageable.insert(key);
      out_.single_copy_experts |= o.kind == ObjectKind::expert_group;
    }
  }

  const LoadPlacementInput in_;
  const ResourceManifest& m_;
  const WalkIndex index_;
  const UnifiedPlan* const decode_;  // the solved decode layout; null: none
  LoadPlacement out_;
};

}  // namespace

uint64_t quoted_load_pinned_bytes(const UnifiedPlan& layout) {
  HostStateNeed state;
  state.take(layout.walk_result);
  return state.pinned + pinned_weight_bytes(*layout.manifest, layout.walk_plan, layout.walk_granule_bytes);
}

HandLoadPlacement hand_load_placement(const ResourceManifest& manifest, const WalkPlan& walk, bool decode_known,
                                      const KeySet& decode_off_gpu) {
  HandLoadPlacement hand;
  hand.pull_ahead = walk.pull_ahead;
  hand.stage_ahead = walk.stage_ahead;
  for (const auto& o : manifest.objects) {
    const size_t id = size_t(o.id);
    if (id < walk.host_pageable.size()) hand.pageable[unscoped_object_key_of(o)] = walk.host_pageable[id];
    if (decode_known && is_weight_object_kind(o.kind) && walk.keep.at(id) == Keep::resident &&
        !decode_off_gpu.count(unscoped_object_key_of(o)))
      hand.resident.insert(unscoped_object_key_of(o));
  }
  return hand;
}

LoadPlacement plan_load_placement(const LoadPlacementInput& input, const UnifiedPlan* decode_plan) {
  return LoadPlacer(input, decode_plan).place();
}

void apply_load_ownership(const ResourceManifest& manifest, const KeySet& dual_copy_keys,
                          const KeySet& single_copy_keys, WalkPlan* walk_plan) {
  if (!walk_plan || (dual_copy_keys.empty() && single_copy_keys.empty())) return;
  const size_t N = manifest.objects.size();
  if (walk_plan->keep.size() != N) return;
  if (walk_plan->ownership.size() != N) walk_plan->ownership.assign(N, OwnershipPolicy::single_copy);
  if (walk_plan->moves_off_device_in_other_phase.size() != N) walk_plan->moves_off_device_in_other_phase.assign(N, 0);
  if (walk_plan->host_pageable.size() != N) walk_plan->host_pageable.assign(N, 0);
  if (walk_plan->host_tier.size() != N) walk_plan->host_tier.assign(N, int8_t(FLYX_RES_HOST_UNSPECIFIED));
  for (const auto& o : manifest.objects) {
    const size_t id = size_t(o.id);
    if (!is_weight_object_kind(o.kind) || walk_plan->keep[id] != Keep::resident) continue;
    const uint64_t k = unscoped_object_key_of(o);
    if (dual_copy_keys.count(k) != 0) {
      walk_plan->ownership[id] = OwnershipPolicy::keep_host_for_streaming;
      walk_plan->moves_off_device_in_other_phase[id] = 1;
      walk_plan->host_pageable[id] = 0;
      walk_plan->host_tier[id] = int8_t(FLYX_RES_HOST_PINNED);
    } else if (single_copy_keys.count(k) != 0) {
      walk_plan->ownership[id] = OwnershipPolicy::single_copy;
      walk_plan->moves_off_device_in_other_phase[id] = 0;
      walk_plan->host_pageable[id] = 0;
      walk_plan->host_tier[id] = int8_t(FLYX_RES_HOST_NONE);
    }
  }
}

}  // namespace flyx::plan
