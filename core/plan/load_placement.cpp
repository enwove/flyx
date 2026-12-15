// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/load_placement.h"

#include <algorithm>
#include <cmath>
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

uint64_t key(const ResourceObject& o) {
  return o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
}

bool weight(ObjectKind k) {
  return k == ObjectKind::dense_weights || k == ObjectKind::expert_group || k == ObjectKind::embed_weights ||
         k == ObjectKind::head_weights || k == ObjectKind::drafter_weights;
}

struct HostHeadroom {
  uint64_t max_layer = 0;
  uint64_t lbl_pinned = 0;
  uint64_t effective() const { return std::max(max_layer, lbl_pinned); }
};

uint64_t pinned_weight_bytes(const ResourceManifest& m, const WalkPlan& wp) {
  uint64_t sum = 0;
  for (const auto& o : m.objects) {
    if (!weight(o.kind) || !o.bytes) continue;
    const size_t id = size_t(o.id);
    if (id < wp.host_pageable.size() && wp.host_pageable[id]) continue;
    const bool pinned_host =
        wp.keep[id] != Keep::resident ||
        (id < wp.ownership.size() && wp.ownership[id] == OwnershipPolicy::keep_host_for_streaming);
    if (pinned_host) sum += o.bytes;
  }
  return sum;
}

// Physical streaming + layer-by-layer host scratch headroom derived directly from the manifest's largest layer and
// (when available) the layer-by-layer prefill manifest walked with stage_ahead=2 — zero hardcoded MiB ladders.
HostHeadroom manifest_host_headroom(const LoadPlacementInput& in, const WalkOptions& walk_opts) {
  const auto& m = in.manifest;
  std::map<int, uint64_t> layer_weights;
  for (const auto& o : m.objects) {
    if (!o.bytes) continue;
    if (weight(o.kind) && o.owner.kind == OwnerKind::layer) {
      layer_weights[o.owner.index] += o.bytes;
    }
  }
  HostHeadroom h;
  for (const auto& [_, bytes] : layer_weights) h.max_layer = std::max(h.max_layer, bytes);
  if (in.lbl_manifest && !in.lbl_manifest->objects.empty() && !in.lbl_manifest->steps.empty()) {
    const auto& lm = *in.lbl_manifest;
    WalkPlan lp = floor_plan(lm);
    lp.stage_ahead = std::max(lp.stage_ahead, 2);
    lp.host_pageable.assign(lm.objects.size(), 0);
    for (const auto& o : lm.objects) {
      const size_t id = size_t(o.id);
      if (weight(o.kind)) {
        lp.keep[id] = Keep::streamed;
        lp.host_pageable[id] = 1;  // stream through pinned stage ring without double-counting weight pins
      } else if (o.kind == ObjectKind::recurrent_state || (o.kind == ObjectKind::kv_exact && in.full_device_kv)) {
        lp.keep[id] = Keep::resident;
      } else if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::kv_draft) {
        lp.keep[id] = Keep::host_read;
        lp.host_pageable[id] = 1;  // host-backed KV lives in pageable RAM, not the pinned weight stage ring
      }
    }
    const WalkResult lwr = walk(lm, lp, walk_opts);
    if (lwr.valid) h.lbl_pinned = lwr.host_peak_bytes;
  }
  return h;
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
    const double dx = density(x), dy = density(y);
    if (std::fabs(dx - dy) > 1e-9 * std::max({1.0, dx, dy})) return dx > dy;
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

bool spill_host_only_weights(const LoadPlacementInput& in, const ExpertOrder& order, uint64_t pin_cap,
                             uint64_t lbl_headroom, LoadPlacement& out) {
  const auto& m = in.manifest;
  std::vector<int> priority, protected_ids;
  for (const auto& o : m.objects) {
    if (!weight(o.kind) || !o.bytes || out.plan.keep[size_t(o.id)] == Keep::resident) continue;
    (in.pinned.count(key(o)) ? protected_ids : priority).push_back(o.id);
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
  WalkResult best_walk;
  WalkOptions wopt = in.options;
  wopt.pack_resident_weights_in_pool = true;
  auto fits_with = [&](size_t keep, uint64_t reserve_lbl) {
    WalkPlan trial = out.plan;
    trial.host_pageable.resize(m.objects.size(), 0);
    for (size_t i = 0; i < priority.size(); ++i) trial.host_pageable[size_t(priority[i])] = i >= keep ? 1 : 0;
    auto result = walk(m, trial, wopt);
    if (!result.valid) return false;
    // Persistent pinned weights live across both pass-by-pass and LBL passes; pass-by-pass's transient pinned
    // objects (e.g., feature_tap) never coexist with LBL's own pinned objects inside reserve_lbl.
    const uint64_t need_pbp = result.host_peak_bytes;
    const uint64_t need_lbl = pinned_weight_bytes(m, trial) + std::max(result.stage_ring_bytes, reserve_lbl);
    if (pin_cap > 0 && (need_pbp > pin_cap || need_lbl > pin_cap)) return false;
    best = std::move(trial);
    best_walk = std::move(result);
    return true;
  };
  uint64_t active_lbl = (pin_cap > 0 && lbl_headroom > 0 && lbl_headroom < pin_cap) ? lbl_headroom : 0;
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
  for (size_t i = lo; i < priority.size(); ++i) out.pinned.erase(key(m.objects[size_t(priority[i])]));
  out.plan = std::move(best);
  out.walk = std::move(best_walk);
  out.spilled = priority.size() - lo;
  return true;
}

}  // namespace

LoadDecodeKeys load_decode_keys(const ResourceManifest& manifest, WalkPlan walk, const ExpertHeatTable* heat) {
  if (heat && heat->has_any_signal()) {
    std::map<int, std::vector<const ResourceObject*>> groups;
    for (const auto& o : manifest.objects) {
      if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer && heat->has_signal(o.owner.index))
        groups[o.owner.index].push_back(&o);
    }
    for (auto& [layer, objects] : groups) {
      uint64_t remaining = 0;
      for (const auto* o : objects)
        if (walk.keep[size_t(o->id)] == Keep::resident) remaining += o->expert_count;
      auto score = [&](const ResourceObject& o) {
        return heat->heat_share(layer, int(o.expert_first), int(o.expert_count)) /
               double(std::max<uint64_t>(o.bytes, 1));
      };
      std::sort(objects.begin(), objects.end(), [&](const auto* a, const auto* b) {
        const double x = score(*a), y = score(*b);
        return x != y ? x > y : a->expert_first < b->expert_first;
      });
      for (const auto* o : objects) {
        const bool keep = o->expert_count <= remaining;
        walk.keep[size_t(o->id)] = keep ? Keep::resident : Keep::host_read;
        if (keep) remaining -= o->expert_count;
      }
    }
  }
  LoadDecodeKeys keys;
  for (const auto& o : manifest.objects) {
    const auto keep = walk.keep[size_t(o.id)];
    if (keep == Keep::host_read && !pageable_host_read(walk, size_t(o.id))) keys.pinned.insert(key(o));
    if (weight(o.kind) && keep != Keep::resident) keys.off_gpu.insert(key(o));
  }
  return keys;
}

HandLoadPlacement hand_load_placement(const ResourceManifest& manifest, const WalkPlan& walk, bool decode_known,
                                      const std::unordered_set<uint64_t>& decode_off_gpu) {
  HandLoadPlacement hand;
  hand.pull_ahead = walk.pull_ahead;
  hand.stage_ahead = walk.stage_ahead;
  for (const auto& o : manifest.objects) {
    const size_t id = size_t(o.id);
    if (id < walk.host_pageable.size()) hand.pageable[key(o)] = walk.host_pageable[id];
    if (decode_known && weight(o.kind) && walk.keep.at(id) == Keep::resident && !decode_off_gpu.count(key(o)))
      hand.resident.insert(key(o));
  }
  return hand;
}

LoadPlacement plan_load_placement(const LoadPlacementInput& input, const UnifiedPlan* decode_plan) {
  auto in = input;
  in.budgets.pinned_bytes = pinned_budget_limit(in.budgets.pinned_bytes, in.explicit_pinned_mb);
  const auto& m = in.manifest;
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
      const uint64_t k = key(o);
      if (auto it = hand.pageable.find(k); it != hand.pageable.end()) out.plan.host_pageable[id] = it->second;
      if (in.decode_off_gpu.count(k)) out.plan.moves_off_device_in_other_phase[id] = 1;
      if (weight(o.kind) && hand.resident.count(k)) {
        out.plan.keep[id] = Keep::resident;
        if (o.kind == ObjectKind::expert_group) out.plan.ownership[id] = OwnershipPolicy::single_copy;
      }
    }
    if (!hand.pageable.empty()) apply_pinned_object_keys(m, in.pinned, &out.plan);
    out.walk = walk(m, out.plan, walk_opts);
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
        if (!weight(o.kind)) hreq.fixed_va[id] = 1;
      }
    }
    out.pool_layout = build_pool_layout(m, hreq);
    for (const auto& o : m.objects) {
      const size_t id = size_t(o.id);
      const uint64_t k = key(o);
      if (weight(o.kind) && out.plan.host_pageable[id]) out.pageable.insert(k);
      if (weight(o.kind) && out.plan.keep[id] == Keep::resident) {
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
    const uint64_t k = key(o);
    if (o.kind == ObjectKind::recurrent_state) {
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
      if (const auto it = in.capacity.find(key(o)); it != in.capacity.end()) o.bytes = std::max(o.bytes, it->second);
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
      if (!weight(o.kind) || !o.bytes) continue;
      if (decode_plan->resident_keys.count(key(o)) == 0) continue;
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
      const auto cap = in.capacity.find(key(o));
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
      if (!weight(o.kind)) {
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

  // 3. Size host tiers & dynamic dual-copy prefix D_dual = min(remaining pinned, remaining RAM, optional W_max cap).
  const uint64_t pin_cap = in.budgets.pinned_bytes;
  const uint64_t ram_cap = in.budgets.ram_bytes;
  if (in.explicit_pinned_mb == 0) {
    tag_dual_copy(out.pool_layout, 0);
    for (const auto& o : m.objects) {
      const size_t id = size_t(o.id);
      if (!weight(o.kind) || !o.bytes || out.plan.keep[id] == Keep::resident) continue;
      out.plan.host_pageable[id] = 1;
      out.pinned.erase(key(o));
      ++out.spilled;
    }
  } else {
    uint64_t host_only_bytes = 0;
    for (const auto& o : m.objects) {
      const size_t id = size_t(o.id);
      if (!weight(o.kind) || !o.bytes || out.plan.keep[id] == Keep::resident) continue;
      host_only_bytes += o.bytes;
    }
    const HostHeadroom h = manifest_host_headroom(in, walk_opts);
    const uint64_t headroom = h.effective();
    uint64_t d_dual = UINT64_MAX;
    if (pin_cap > 0) {
      const uint64_t need = host_only_bytes > UINT64_MAX - headroom ? UINT64_MAX : host_only_bytes + headroom;
      d_dual = std::min(d_dual, pin_cap > need ? (pin_cap - need) : 0);
    }
    if (ram_cap > 0) {
      const uint64_t need = host_only_bytes > UINT64_MAX - headroom ? UINT64_MAX : host_only_bytes + headroom;
      d_dual = std::min(d_dual, ram_cap > need ? (ram_cap - need) : 0);
    }
    if (in.dual_copy_cap_bytes > 0) d_dual = std::min(d_dual, in.dual_copy_cap_bytes);
    if (pin_cap == 0 && ram_cap == 0 && in.dual_copy_cap_bytes == 0) d_dual = UINT64_MAX;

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

    out.walk = walk(m, out.plan, walk_opts);
    const uint64_t active_lbl = (pin_cap > 0 && h.lbl_pinned > 0 && h.lbl_pinned < pin_cap) ? h.lbl_pinned : 0;
    auto pin_over = [&](const WalkPlan& wp, const WalkResult& wr) {
      if (!wr.valid) return true;
      if (pin_cap == 0) return false;
      const uint64_t lbl_need = pinned_weight_bytes(m, wp) + std::max(wr.stage_ring_bytes, active_lbl);
      return wr.host_peak_bytes > pin_cap || lbl_need > pin_cap;
    };
    auto host_over = [&](const WalkPlan& wp, const WalkResult& wr) {
      if (pin_over(wp, wr)) return true;
      if (ram_cap > 0 && (wr.host_peak_bytes > ram_cap || wr.private_pageable_bytes > ram_cap - wr.host_peak_bytes))
        return true;
      return false;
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
        WalkResult twr = walk(m, trial, walk_opts);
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
        out.walk = walk(m, out.plan, walk_opts);
        tag_dual_copy(out.pool_layout, 0);
      } else {
        out.plan = std::move(best_plan);
        out.walk = std::move(best_wr);
        const PoolSlotLayout& last_dual = out.pool_layout.slots[lo - 1];
        tag_dual_copy(out.pool_layout, last_dual.offset + last_dual.bytes);
      }
    }
    if (pin_cap > 0 && pin_over(out.plan, out.walk)) {
      (void)spill_host_only_weights(in, order, pin_cap, active_lbl, out);
    }
  }

  out.walk = walk(m, out.plan, walk_opts);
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
    const uint64_t k = key(o);
    if (!weight(o.kind) || !o.bytes) continue;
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

void apply_load_ownership(const ResourceManifest& manifest, const std::unordered_set<uint64_t>& dual_copy_keys,
                          const std::unordered_set<uint64_t>& single_copy_keys, WalkPlan* walk_plan) {
  if (!walk_plan || (dual_copy_keys.empty() && single_copy_keys.empty())) return;
  const size_t N = manifest.objects.size();
  if (walk_plan->keep.size() != N) return;
  if (walk_plan->ownership.size() != N) walk_plan->ownership.assign(N, OwnershipPolicy::single_copy);
  if (walk_plan->moves_off_device_in_other_phase.size() != N) walk_plan->moves_off_device_in_other_phase.assign(N, 0);
  if (walk_plan->host_pageable.size() != N) walk_plan->host_pageable.assign(N, 0);
  if (walk_plan->host_tier.size() != N) walk_plan->host_tier.assign(N, int8_t(FLYX_RES_HOST_UNSPECIFIED));
  for (const auto& o : manifest.objects) {
    const size_t id = size_t(o.id);
    if (!weight(o.kind) || walk_plan->keep[id] != Keep::resident) continue;
    const uint64_t k = key(o);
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
