// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/load_placement.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/sort_value.h"
#include "core/plan/walk_index.h"

#include <algorithm>
#include <limits>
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

uint64_t pinned_weight_bytes(const ResourceManifest& m, const WalkPlan& wp) {
  uint64_t sum = 0;
  for (const auto& o : m.objects) {
    if (!is_weight_object_kind(o.kind) || !o.bytes) continue;
    const size_t id = size_t(o.id);
    if (host_copy_pageable(wp, id)) continue;
    const bool pinned_host =
        wp.keep[id] != Keep::resident ||
        (id < wp.ownership.size() && wp.ownership[id] == OwnershipPolicy::keep_host_for_streaming);
    if (pinned_host) sum += o.bytes;
  }
  return sum;
}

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
HostHeadroom manifest_host_headroom(const LoadPlacementInput& in, const WalkOptions& walk_opts) {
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
    const WalkResult lwr = walk(lm, lp, walk_opts);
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
HostStateNeed other_phase_state(const LoadPlacementInput& in, const UnifiedPlan* decode, const WalkOptions& opts) {
  HostStateNeed state;
  if (in.lbl_manifest && !in.lbl_manifest->objects.empty() && !in.lbl_manifest->steps.empty()) {
    const auto& m = *in.lbl_manifest;
    state.take(walk(m, layer_by_layer_plan(m, in.full_device_kv, /*pageable_weights=*/false), opts));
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
  state.take(walk(m, plan, opts));
  return state;
}

// The page-locked memory the copies take: the backend maps whole granules for each layer's expert groups
// together and for the other weights together, every object from a 256-byte boundary.
uint64_t pinned_copies_bytes(const ResourceManifest& m, const WalkPlan& plan, const WalkOptions& opts) {
  std::map<int, uint64_t> expert_layers;
  uint64_t others = 0;
  for (const auto& o : m.objects) {
    if (!is_weight_object_kind(o.kind)) continue;
    const size_t id = size_t(o.id);
    if (plan.keep[id] == Keep::resident && plan.ownership[id] == OwnershipPolicy::single_copy) continue;
    (o.kind == ObjectKind::expert_group ? expert_layers[o.owner.index] : others) += (o.bytes + 255) & ~uint64_t(255);
  }
  const uint64_t granule = opts.vmm ? opts.vmm->granule_bytes : opts.held_granule_bytes;
  const auto granules = [granule](uint64_t bytes) {
    return granule > 1 ? ceil_granules(bytes, granule) * granule : bytes;
  };
  uint64_t sum = granules(others);
  for (const auto& [_, bytes] : expert_layers) sum += granules(bytes);
  return sum;
}

// Give every weight a pinned host copy, those on the device too, where the pinned and RAM budgets hold the copies
// beside what each phase keeps in host memory: this pass, the layer-by-layer prompt pass and the decode layout.  The
// pinned budget keeps mirror_pinned_reserve beside them.  No weight is then staged, so no ring is reserved for one.
// K/V in host memory grows with the context and may itself be staged: a load that keeps any there is not placed so.
// False leaves `out` as it was.
bool mirror_every_weight(const LoadPlacementInput& in, const WalkIndex& index, const WalkOptions& walk_opts,
                         HostStateNeed state, LoadPlacement& out) {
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
  WalkResult result = walk(index, trial, walk_opts);
  state.take(result);
  if (!state.holds(in.budgets, pinned_copies_bytes(m, trial, walk_opts), in.mirror_pinned_reserve)) return false;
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
                             PinnedCap pin_cap, uint64_t lbl_headroom, LoadPlacement& out) {
  const auto& m = index.manifest();
  std::vector<int> priority, protected_ids;
  for (const auto& o : m.objects) {
    if (!is_weight_object_kind(o.kind) || !o.bytes || out.plan.keep[size_t(o.id)] == Keep::resident) continue;
    (in.pinned.count(unscoped_object_key_of(o)) ? protected_ids : priority).push_back(o.id);
  }
  // Keep dense/non-expert weights pinned ahead of experts; among experts, keep colder streamed ones pinned last.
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
  WalkPlan best;
  WalkOptions wopt = in.options;
  wopt.pack_resident_weights_in_pool = true;
  auto fits_with = [&](size_t keep, uint64_t reserve_lbl) {
    WalkPlan trial = out.plan;
    trial.host_pageable.resize(m.objects.size(), 0);
    for (size_t i = 0; i < priority.size(); ++i) trial.host_pageable[size_t(priority[i])] = i >= keep ? 1 : 0;
    auto result = walk(index, trial, wopt);
    if (!result.valid) return false;
    // Persistent pinned weights live across both pass-by-pass and LBL passes; pass-by-pass's transient pinned
    // objects (e.g., feature_tap) never coexist with LBL's own pinned objects inside reserve_lbl.
    const uint64_t need_pbp = result.host_peak_bytes;
    const uint64_t need_lbl = pinned_weight_bytes(m, trial) + std::max(result.stage_ring_bytes, reserve_lbl);
    if (!pin_cap.holds(need_pbp) || !pin_cap.holds(need_lbl)) return false;
    best = std::move(trial);
    return true;
  };
  uint64_t active_lbl = (pin_cap.capped() && lbl_headroom > 0 && lbl_headroom < pin_cap.bytes()) ? lbl_headroom : 0;
  auto fits = [&](size_t keep) { return fits_with(keep, active_lbl); };
  size_t lo = 0, hi = priority.size();
  if (!fits(0)) {
    priority.insert(priority.begin(), protected_ids.begin(), protected_ids.end());
    if (!fits(0)) {
      active_lbl = 0;
      if (!fits(0)) return false;
    }
    hi = priority.size();
  }
  while (lo < hi) {
    const size_t mid = lo + (hi - lo + 1) / 2;
    if (fits(mid)) lo = mid;
    else hi = mid - 1;
  }
  for (size_t i = lo; i < priority.size(); ++i)
    out.pinned.erase(unscoped_object_key_of(m.objects[size_t(priority[i])]));
  out.plan = std::move(best);
  out.spilled = priority.size() - lo;
  return true;
}

}  // namespace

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
  auto in = input;
  in.budgets.pinned_bytes = pinned_budget_limit(in.budgets.pinned_bytes, in.explicit_pinned_mb);
  const auto& m = in.manifest;
  const WalkIndex index(m);
  const size_t N = m.objects.size();

  LoadPlacement out;
  out.pinned = in.pinned;
  out.plan = floor_plan(m);
  out.plan.host_pageable.assign(N, 0);
  out.plan.ownership.assign(N, OwnershipPolicy::keep_host_for_streaming);
  out.plan.moves_off_device_in_other_phase.assign(N, 0);

  WalkOptions walk_opts = in.options;
  walk_opts.pack_resident_weights_in_pool = true;
  if (walk_opts.stream_arena_kind_mask == 0) walk_opts.stream_arena_kind_mask = ~0u;
  if (!walk_opts.vmm && walk_opts.held_granule_bytes == 0) walk_opts.held_granule_bytes = 2ull << 20;

  // Hand-written plan file (--resource-plan): project verbatim by stable key.
  if (in.hand) {
    const auto& hand = *in.hand;
    out.plan.pull_ahead = hand.pull_ahead;
    out.plan.stage_ahead = hand.stage_ahead;
    for (const auto& o : m.objects) {
      const size_t id = size_t(o.id);
      const uint64_t k = unscoped_object_key_of(o);
      if (auto it = hand.pageable.find(k); it != hand.pageable.end()) out.plan.host_pageable[id] = it->second;
      if (in.decode_off_gpu.count(k)) out.plan.moves_off_device_in_other_phase[id] = 1;
      if (is_weight_object_kind(o.kind) && hand.resident.count(k)) {
        out.plan.keep[id] = Keep::resident;
        if (o.kind == ObjectKind::expert_group) out.plan.ownership[id] = OwnershipPolicy::single_copy;
      }
    }
    if (!hand.pageable.empty()) apply_pinned_object_keys(m, in.pinned, &out.plan);
    out.walk = walk(index, out.plan, walk_opts);
    if (!out.walk.valid) {
      out.error = "load resource walk failed: " + std::string(out.walk.error ? out.walk.error : "invalid walk");
      return out;
    }
    PoolLayoutRequest hreq;
    hreq.fixed_va.assign(N, 0);
    for (const auto& o : m.objects) {
      const size_t id = size_t(o.id);
      if (out.plan.keep[id] == Keep::resident && o.bytes > 0) {
        hreq.objects.push_back(o.id);
        if (!is_weight_object_kind(o.kind)) hreq.fixed_va[id] = 1;
      }
    }
    out.pool_layout = build_pool_layout(m, hreq);
    for (const auto& o : m.objects) {
      const size_t id = size_t(o.id);
      const uint64_t k = unscoped_object_key_of(o);
      if (is_weight_object_kind(o.kind) && out.plan.host_pageable[id]) out.pageable.insert(k);
      if (is_weight_object_kind(o.kind) && out.plan.keep[id] == Keep::resident) {
        ++out.direct_weights;
        if (out.plan.ownership[id] == OwnershipPolicy::single_copy) {
          out.single_copy_keys.insert(k);
          if (o.kind == ObjectKind::expert_group) {
            out.single_copy_experts = true;
            out.pageable.insert(k);
          }
        }
      }
    }
    return out;
  }

  const ExpertOrder order(in);
  const bool have_decode = decode_plan && decode_plan->ok && decode_plan->phase == 1;

  // 1. Place KV & recurrent state directly from the solved decode layout (no device_total/4 rule).
  for (const auto& o : m.objects) {
    const size_t id = size_t(o.id);
    const uint64_t k = unscoped_object_key_of(o);
    if (o.kind == ObjectKind::recurrent_state || always_resident(o.kind, o.owner.kind)) {
      out.plan.keep[id] = Keep::resident;
    } else if (o.kind == ObjectKind::kv_exact) {
      if (in.full_device_kv && (!have_decode || decode_plan->resident_keys.count(k) != 0)) {
        out.plan.keep[id] = Keep::resident;
      } else {
        out.plan.host_pageable[id] = 1;
      }
    }
  }

  // 2. Collect GPU-resident weights from the solved steady decode layout (all movable classes: drafter, head, dense,
  //    embed, expert_group — zero device_bytes/4 fixed-VA locking) ordered monotonically from offset 0 upwards.
  if (have_decode) {
    const uint64_t gran = walk_opts.vmm ? walk_opts.vmm->granule_bytes : walk_opts.held_granule_bytes;
    ResourceManifest reservation;
    reservation.objects = m.objects;
    WalkPlan base_plan = out.plan;
    for (auto& o : reservation.objects) {
      if (const auto it = in.capacity.find(unscoped_object_key_of(o)); it != in.capacity.end())
        o.bytes = std::max(o.bytes, it->second);
      // Phase-2 maps no KV pages (KV commits sparsely per token, already budgeted by decode_plan at load_home_ctx);
      // do not subtract full max_ctx KV capacity from phase-2 weight pool room.
      if (o.kind == ObjectKind::kv_exact) base_plan.keep[size_t(o.id)] = Keep::lent;
    }
    const auto base_wr = walk(reservation, base_plan, walk_opts);
    const uint64_t dev_room =
        (in.budgets.device_bytes > 0 && base_wr.valid && in.budgets.device_bytes > base_wr.held_peak_bytes)
            ? (in.budgets.device_bytes - base_wr.held_peak_bytes)
            : (in.budgets.device_bytes == 0 ? UINT64_MAX : 0);

    std::vector<int> candidates;
    for (const auto& o : m.objects) {
      if (!is_weight_object_kind(o.kind) || !o.bytes) continue;
      if (decode_plan->resident_keys.count(unscoped_object_key_of(o)) == 0) continue;
      candidates.push_back(o.id);
    }
    // Keep highest decode-priority weights first (drafter/head/dense before MoE experts, hottest experts first) so any
    // tight VRAM fit trims only the coldest MoE experts instead of dropping offset-0 drafter/head weights.
    auto decode_rank = [](ObjectKind k) -> int {
      if (k == ObjectKind::drafter_weights) return 0;
      if (k == ObjectKind::head_weights) return 1;
      if (k == ObjectKind::dense_weights) return 2;
      if (k == ObjectKind::embed_weights) return 3;
      return 4;
    };
    std::sort(candidates.begin(), candidates.end(), [&](int a, int b) {
      const auto& x = m.objects[size_t(a)];
      const auto& y = m.objects[size_t(b)];
      const int rx = decode_rank(x.kind), ry = decode_rank(y.kind);
      if (rx != ry) return rx < ry;
      if (rx == 4) return order.hotter(a, b);
      if (x.owner.index != y.owner.index) return x.owner.index < y.owner.index;
      return a < b;
    });
    uint64_t pool_bytes = 0;
    for (int id : candidates) {
      const auto& o = m.objects[size_t(id)];
      const auto cap = in.capacity.find(unscoped_object_key_of(o));
      const uint64_t obj_bytes = cap != in.capacity.end() ? std::max(o.bytes, cap->second) : o.bytes;
      const uint64_t aligned = (obj_bytes + 255ull) & ~255ull;
      const uint64_t next_pool = pool_bytes + aligned;
      const uint64_t next_held = gran > 1 ? (((next_pool + gran - 1) / gran) * gran) : next_pool;
      if (next_held > dev_room) continue;
      pool_bytes = next_pool;
      out.plan.keep[size_t(id)] = Keep::resident;
      out.plan.ownership[size_t(id)] = OwnershipPolicy::single_copy;
    }
  }

  // Build canonical reverse-layer PoolLayout (drafter < head < L_{N-1}..L_0 < embed) for all resident objects.
  {
    PoolLayoutRequest preq;
    preq.fixed_va.assign(N, 0);
    const bool use_heat = in.heat.has_any_signal();
    if (use_heat) preq.heat.assign(N, 0.0);
    for (const auto& o : m.objects) {
      const size_t id = size_t(o.id);
      if (out.plan.keep[id] != Keep::resident || !o.bytes) continue;
      preq.objects.push_back(o.id);
      if (!is_weight_object_kind(o.kind)) {
        preq.fixed_va[id] = 1;
      } else if (use_heat && o.kind == ObjectKind::expert_group) {
        preq.heat[id] = order.density_of(o.id);
      }
    }
    out.pool_layout = build_pool_layout(m, preq);
    if (!out.pool_layout.valid) {
      out.error = "load pool layout failed: " + out.pool_layout.error;
      return out;
    }
  }

  // 3. Size host tiers: a pinned copy of every weight where the host holds them all, else the dynamic dual-copy prefix
  //    D_dual = min(remaining pinned, remaining RAM, optional W_max cap).
  const PinnedCap pin_cap = in.budgets.pinned_cap();
  const uint64_t ram_cap = in.budgets.ram_bytes;
  if (in.explicit_pinned_mb == 0) {
    tag_dual_copy(out.pool_layout, 0);
    for (const auto& o : m.objects) {
      const size_t id = size_t(o.id);
      if (!is_weight_object_kind(o.kind) || !o.bytes || out.plan.keep[id] == Keep::resident) continue;
      out.plan.host_pageable[id] = 1;
      out.pinned.erase(unscoped_object_key_of(o));
      ++out.spilled;
    }
    out.walk = walk(index, out.plan, walk_opts);
  } else if (const auto other = other_phase_state(in, have_decode ? decode_plan : nullptr, walk_opts);
             !mirror_every_weight(in, index, walk_opts, other, out)) {
    // Leave room for the ring a prompt pass stages pageable weights through.
    uint64_t host_only_bytes = 0;
    for (const auto& o : m.objects) {
      const size_t id = size_t(o.id);
      if (!is_weight_object_kind(o.kind) || !o.bytes || out.plan.keep[id] == Keep::resident) continue;
      host_only_bytes += o.bytes;
    }
    const HostHeadroom h = manifest_host_headroom(in, walk_opts);
    const uint64_t headroom = h.effective();
    uint64_t d_dual = UINT64_MAX;
    if (pin_cap.capped()) {
      const uint64_t need = host_only_bytes > UINT64_MAX - headroom ? UINT64_MAX : host_only_bytes + headroom;
      d_dual = std::min(d_dual, pin_cap.less(need).bytes());
    }
    if (ram_cap > 0) {
      const uint64_t need = host_only_bytes > UINT64_MAX - headroom ? UINT64_MAX : host_only_bytes + headroom;
      d_dual = std::min(d_dual, ram_cap > need ? (ram_cap - need) : 0);
    }
    if (in.dual_copy_cap_bytes > 0) d_dual = std::min(d_dual, in.dual_copy_cap_bytes);

    tag_dual_copy(out.pool_layout, d_dual);
    std::vector<int> dual_assigned;
    for (const PoolSlotLayout& s : out.pool_layout.slots) {
      if (!s.dual_copy) continue;
      const size_t id = size_t(s.object_id);
      out.plan.ownership[id] = OwnershipPolicy::keep_host_for_streaming;
      out.plan.moves_off_device_in_other_phase[id] = 1;
      out.plan.host_pageable[id] = 0;
      dual_assigned.push_back(s.object_id);
    }

    out.walk = walk(index, out.plan, walk_opts);
    const uint64_t active_lbl =
        (pin_cap.capped() && h.lbl_pinned > 0 && h.lbl_pinned < pin_cap.bytes()) ? h.lbl_pinned : 0;
    auto pin_over = [&](const WalkPlan& wp, const WalkResult& wr) {
      if (!wr.valid) return true;
      if (!pin_cap.capped()) return false;
      const uint64_t lbl_need = pinned_weight_bytes(m, wp) + std::max(wr.stage_ring_bytes, active_lbl);
      return !pin_cap.holds(wr.host_peak_bytes) || !pin_cap.holds(lbl_need);
    };
    auto host_over = [&](const WalkPlan& wp, const WalkResult& wr) {
      if (pin_over(wp, wr)) return true;
      HostStateNeed state = other;
      state.take(wr);
      // The ring can be smaller than the reserve. A prefix reaching the final slot still needs the full reserve.
      const auto& slots = out.pool_layout.slots;
      const bool all = !slots.empty() &&
                       wp.ownership[size_t(slots.back().object_id)] == OwnershipPolicy::keep_host_for_streaming;
      return !state.holds(in.budgets, pinned_copies_bytes(m, wp, walk_opts), all ? in.mirror_pinned_reserve : 0);
    };
    if (!dual_assigned.empty() && host_over(out.plan, out.walk)) {
      // Binary-search the largest dual-copy prefix [0 .. mid) that fits exact walk host accounting.
      size_t lo = 0, hi = dual_assigned.size();
      WalkPlan best_plan = out.plan;
      WalkResult best_wr = out.walk;
      auto set_prefix = [&](size_t keep) {
        WalkPlan trial = out.plan;
        for (size_t i = 0; i < dual_assigned.size(); ++i) {
          const size_t id = size_t(dual_assigned[i]);
          const bool dual = i < keep;
          trial.ownership[id] = dual ? OwnershipPolicy::keep_host_for_streaming : OwnershipPolicy::single_copy;
          trial.moves_off_device_in_other_phase[id] = dual ? 1 : 0;
        }
        return trial;
      };
      while (lo < hi) {
        const size_t mid = lo + (hi - lo + 1) / 2;
        WalkPlan trial = set_prefix(mid);
        WalkResult twr = walk(index, trial, walk_opts);
        if (!host_over(trial, twr)) {
          lo = mid;
          best_plan = std::move(trial);
          best_wr = std::move(twr);
        } else {
          hi = mid - 1;
        }
      }
      if (lo == 0) {
        out.plan = set_prefix(0);
        out.walk = walk(index, out.plan, walk_opts);
        tag_dual_copy(out.pool_layout, 0);
      } else {
        out.plan = std::move(best_plan);
        out.walk = std::move(best_wr);
        const PoolSlotLayout& last_dual = out.pool_layout.slots[lo - 1];
        tag_dual_copy(out.pool_layout, last_dual.offset + last_dual.bytes);
      }
    }
    if (pin_cap.capped() && pin_over(out.plan, out.walk) &&
        spill_host_only_weights(in, index, order, pin_cap, active_lbl, out)) {
      // The spill search uses the input options. Walk its chosen plan with the load's normalized options.
      out.walk = walk(index, out.plan, walk_opts);
    }
  }

  if (!out.walk.valid) {
    out.error = "load resource walk failed: " + std::string(out.walk.error ? out.walk.error : "invalid resource walk");
    return out;
  }
  PrefillBudgets host_budgets = in.budgets;
  host_budgets.device_bytes = 0;
  std::string why;
  if (!check_hand_plan_fit(out.walk, m, host_budgets, &why)) {
    out.error = "initial load placement exceeds budgets: " + why;
    return out;
  }

  for (const auto& o : m.objects) {
    const size_t id = size_t(o.id);
    const uint64_t k = unscoped_object_key_of(o);
    if (!is_weight_object_kind(o.kind) || !o.bytes) continue;
    if (out.plan.keep[id] == Keep::resident) {
      ++out.direct_weights;
      if (out.plan.ownership[id] == OwnershipPolicy::single_copy) {
        out.single_copy_keys.insert(k);
        // Direct-to-GPU single-copy weights have no host mirror; if a wide prefill pass ever retires any of them,
        // seed pageable as their spill home so they never trigger WDDM pinned allocation storms or blow pin_cap.
        out.pageable.insert(k);
        if (o.kind == ObjectKind::expert_group) {
          out.single_copy_experts = true;
        }
      } else {
        ++out.dual_copy_weights;
        out.dual_copy_keys.insert(k);
      }
    } else if (out.plan.host_pageable[id]) {
      out.pageable.insert(k);
    }
  }
  return out;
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
