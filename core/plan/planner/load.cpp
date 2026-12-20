// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/planner/planner.h"
#include <cmath>
#include <numeric>

namespace flyx::plan {
using namespace interfaces;
void set_load_reservation(flyx_res_layout& layout, const LoadReservation* h, uint64_t estimate) {
  layout.device_pool_va_bytes = std::max(layout.device_pool_va_bytes, estimate);
  if (h) {
    layout.pinned_peak_bytes = h->host_peak_bytes;
    layout.device_pool_va_bytes = std::max({layout.device_pool_va_bytes, h->stream_arena_bytes, h->held_peak_bytes});
  }
}
uint64_t pinned_budget_limit(uint64_t available, int64_t mb) {
  if (mb < 0) return available;
  auto cap = uint64_t(mb) > UINT64_MAX >> 20 ? UINT64_MAX : uint64_t(mb) << 20;
  return available ? std::min(available, cap) : cap;
}
HandLoadPlacement hand_load_placement(const ResourceManifest& m, const WalkPlan& w, bool known,
                                      const std::unordered_set<uint64_t>& away) {
  HandLoadPlacement h;
  h.pull_ahead = w.pull_ahead;
  h.stage_ahead = w.stage_ahead;
  for (auto& o : m.objects) {
    auto k = object_key_of(o);
    if (w.keep[o.id] == Keep::resident && known && !away.contains(k)) h.resident.insert(k);
    h.pageable[k] = resolved_host_tier(w, o.id) == FLYX_RES_HOST_PAGEABLE;
  }
  return h;
}
void apply_load_ownership(const ResourceManifest& m, const std::unordered_set<uint64_t>& dual,
                          const std::unordered_set<uint64_t>& single, WalkPlan* p) {
  auto n = m.objects.size();
  p->ownership.resize(n, OwnershipPolicy::keep_host_for_streaming);
  p->moves_off_device_in_other_phase.resize(n);
  for (auto& o : m.objects) {
    auto k = object_key_of(o);
    if (!dual.contains(k) && !single.contains(k)) continue;
    auto both = dual.contains(k);
    p->ownership[o.id] = both ? OwnershipPolicy::keep_host_for_streaming : OwnershipPolicy::single_copy;
    p->moves_off_device_in_other_phase[o.id] = both;
    if (!p->host_tier.empty() && p->keep[o.id] == Keep::resident)
      p->host_tier[o.id] = both ? FLYX_RES_HOST_PINNED : FLYX_RES_HOST_NONE;
  }
}
LoadPlacement plan_load_placement(const LoadPlacementInput& in, const Plan* initial) {
  LoadPlacement r;
  auto& m = in.manifest;
  auto n = m.objects.size();
  auto& p = r.plan;
  p = floor_plan(m);
  p.host_pageable.resize(n);
  p.moves_off_device_in_other_phase.resize(n);
  p.ownership.assign(n, OwnershipPolicy::keep_host_for_streaming);
  if (in.hand) {
    p.pull_ahead = in.hand->pull_ahead;
    p.stage_ahead = in.hand->stage_ahead;
  }
  PoolLayoutRequest layout;
  layout.heat.resize(n);
  uint64_t bytes = 0, host = 0;
  std::map<int, uint64_t> layers;
  std::vector<int> host_ids;
  auto device = in.budgets.device_bytes ? in.budgets.device_bytes : UINT64_MAX;
  for (auto& o : m.objects) {
    int id = o.id;
    auto key = object_key_of(o);
    bool local = in.hand ? in.hand->resident.contains(key) : initial && initial->resident_keys.contains(key);
    if (in.decode_off_gpu.contains(key)) p.moves_off_device_in_other_phase[id] = 1;
    if (!is_weight_object_kind(o.kind)) {
      if (o.kind == ObjectKind::recurrent_state) p.keep[id] = Keep::resident;
      if (o.kind == ObjectKind::feature_tap || o.kind == ObjectKind::row_result) p.keep[id] = Keep::lent;
      if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::kv_draft) {
        p.keep[id] = (initial ? local : in.full_device_kv) ? Keep::resident : Keep::host_read;
        // Only exact K/V supports a pageable backing store. An unused
        // auxiliary index has no host allocation until its program uses it.
        if (o.kind == ObjectKind::kv_draft && (!o.bytes || (initial && !initial->kv_indexed && !local)))
          p.keep[id] = Keep::lent;
        p.host_pageable[id] = o.kind == ObjectKind::kv_exact && p.keep[id] == Keep::host_read;
      }
      continue;
    }
    auto b = in.capacity.contains(key) ? std::max(in.capacity.at(key), o.bytes) : o.bytes;
    if (o.owner.kind == OwnerKind::layer) layers[o.owner.index] += b;
    if (o.kind == ObjectKind::expert_group)
      layout.heat[id] = in.heat.heat_share(o.owner.index, o.expert_first, o.expert_count);
    if (local && b <= device - bytes) {
      bytes += b;
      p.keep[id] = Keep::resident;
      layout.objects.push_back(id);
      ++r.direct_weights;
    } else {
      p.keep[id] = Keep::host_read;
      bool page = in.hand && in.hand->pageable.contains(key) && in.hand->pageable.at(key) && !in.pinned.contains(key);
      p.host_pageable[id] = page;
      if (!page) {
        host_ids.push_back(id);
        host += b;
      }
    }
  }
  r.pool_layout = build_pool_layout(m, layout);
  if (!r.pool_layout.valid) {
    r.error = r.pool_layout.error;
    return r;
  }
  // Price the actual stage and scratch lifetimes, excluding weight
  // mirrors and host KV already accounted for elsewhere. Without an LBL
  // manifest the ordinary pass still needs a staging ring for evictions.
  uint64_t stage_bytes = 0, ring_bytes = 0;
  const auto& wide = in.lbl_manifest ? *in.lbl_manifest : m;
  if ((in.lbl_manifest || initial) && !wide.steps.empty()) {
    auto stage = floor_plan(wide);
    stage.stage_ahead = std::max(2, stage.stage_ahead);
    stage.host_pageable.resize(wide.objects.size());
    for (auto& o : wide.objects) {
      if (is_weight_object_kind(o.kind)) {
        stage.keep[o.id] = Keep::streamed;
        stage.host_pageable[o.id] = 1;
      } else if (o.kind == ObjectKind::feature_tap) {
        stage.keep[o.id] = Keep::streamed;
      } else if (o.kind == ObjectKind::recurrent_state || (o.kind == ObjectKind::kv_exact && in.full_device_kv)) {
        stage.keep[o.id] = Keep::resident;
      } else if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::kv_draft) {
        stage.keep[o.id] = Keep::host_read;
        stage.host_pageable[o.id] = 1;
      }
    }
    auto peak = walk(wide, stage, in.options);
    if (peak.valid) {
      if (in.lbl_manifest) stage_bytes = peak.host_peak_bytes;
      ring_bytes = peak.stage_ring_bytes;
    }
  }
  auto cap = pinned_budget_limit(in.budgets.pinned_bytes, in.explicit_pinned_mb);
  if (!cap && in.explicit_pinned_mb < 0) cap = UINT64_MAX;
  // While appending an expert batch the allocator checks its rounded
  // size against the already mapped prefix. Their boundary can share a
  // granule, so reserve it once even when the logical bytes fit exactly.
  if (in.options.vmm && in.explicit_pinned_mb > 0 && !layers.empty()) {
    const auto unit = in.options.vmm->granule_bytes;
    if (unit) cap = cap / unit > 1 ? (cap / unit - 1) * unit : cap;
  }
  const auto host_limit = stage_bytes < cap ? cap - stage_bytes : cap;
  std::stable_sort(host_ids.begin(), host_ids.end(), [&](int a, int b) {
    auto rank = [&](int i) {
      const auto& obj = m.objects[i];
      const bool pinned = in.pinned.contains(object_key_of(obj));
      // Leave mapped-only tables pinned. Among unprotected experts the
      // hottest are most likely to move onto the device on the next plan.
      return std::tuple(pinned, obj.kind != ObjectKind::expert_group, pinned ? layout.heat[i] : -layout.heat[i], -i);
    };
    return rank(a) < rank(b);
  });
  for (int id : host_ids) {
    if (host <= host_limit) break;
    auto& o = m.objects[id];
    auto k = object_key_of(o);
    auto b = in.capacity.contains(k) ? std::max(in.capacity.at(k), o.bytes) : o.bytes;
    host -= b;
    p.host_pageable[id] = 1;
    ++r.spilled;
  }
  stage_bytes = std::max(stage_bytes, ring_bytes);
  for (const auto& [layer, size] : layers) stage_bytes = std::max(stage_bytes, size);
  const auto room = cap - std::min(stage_bytes, cap);
  uint64_t allowance = room - std::min(room, host);
  if (in.dual_copy_cap_bytes) allowance = std::min(in.dual_copy_cap_bytes, allowance);
  if (in.hand) allowance = 0;
  // Dual copies are optional. Subtract the private backing of KV and cold
  // weights before spending any remaining RAM on warm copies.
  if (in.budgets.ram_bytes && allowance) {
    auto floor = p;
    for (auto& slot : r.pool_layout.slots) floor.ownership[slot.object_id] = OwnershipPolicy::single_copy;
    auto minimum = walk(m, floor, in.options);
    auto need = minimum.host_peak_bytes + minimum.private_pageable_bytes;
    allowance = std::min(allowance, in.budgets.ram_bytes - std::min(need, in.budgets.ram_bytes));
  }
  tag_dual_copy(r.pool_layout, allowance);
  for (auto& slot : r.pool_layout.slots) {
    auto& o = m.objects[slot.object_id];
    auto key = object_key_of(o);
    if (slot.dual_copy) {
      ++r.dual_copy_weights;
      r.dual_copy_keys.insert(key);
    } else {
      r.single_copy_keys.insert(key);
      r.single_copy_experts |= o.kind == ObjectKind::expert_group;
    }
  }
  apply_load_ownership(m, r.dual_copy_keys, r.single_copy_keys, &p);
  for (auto& o : m.objects)
    if (is_weight_object_kind(o.kind)) {
      auto k = object_key_of(o);
      auto tier = resolved_host_tier(p, o.id);
      if (tier == FLYX_RES_HOST_PINNED)
        r.pinned.insert(k);
      else
        r.pageable.insert(k);
    }
  auto opts = in.options;
  opts.pack_resident_weights_in_pool = true;
  r.walk = walk(m, p, opts);
  if (!r.walk.valid)
    r.error = r.walk.error;
  else if (r.walk.host_peak_bytes > cap)
    r.error = "load pinned memory budget exceeded, need " + std::to_string(r.walk.host_peak_bytes) + ", available " +
              std::to_string(cap);
  else if (in.budgets.ram_bytes && r.walk.host_peak_bytes + r.walk.private_pageable_bytes > in.budgets.ram_bytes)
    r.error = "RAM budget exceeded at load, needed " + std::to_string(r.walk.host_peak_bytes + r.walk.private_pageable_bytes) + " of " + std::to_string(in.budgets.ram_bytes) + " private " + std::to_string(r.walk.private_pageable_bytes);
  return r;
}
RebalanceEval evaluate_mid_decode_rebalance(const std::vector<LayerResidency2D>& current, const Plan& candidate,
                                            const RouterHits& hits, const HardwareProbe& hw,
                                            const std::unordered_set<uint64_t>& page, int64_t ctx,
                                            const EstimateWorkForStepFn& estimate, double elapsed, double cap,
                                            double overhead, double previous) {
  RebalanceEval e;
  if (!candidate.manifest || !candidate.ok) return e;
  auto& m = *candidate.manifest;
  uint64_t total = 0, hot = 0, next = 0;
  std::map<int, uint64_t> totals;
  for (const auto& [layer, v] : hits) {
    totals[layer] = std::accumulate(v.begin(), v.end(), uint64_t{});
    total += totals[layer];
  }
  if (!total) return e;
  const int rows = std::max(1, candidate.manifest_req.round_rows);
  std::vector<double> savings(m.objects.size());
  TransitionBytes tr;
  for (auto& o : m.objects)
    if (o.kind == ObjectKind::expert_group) {
      int layer = o.owner.index;
      auto it = hits.find(layer);
      if (it == hits.end()) continue;
      bool was = false;
      for (auto& l : current)
        if (l.physical_layer == layer) {
          auto& ids = l.resident_expert_ids;
          was = ids.empty() ? int(o.expert_first) < l.resident_experts
                            : std::find(ids.begin(), ids.end(), int(o.expert_first)) != ids.end();
          break;
        }
      bool now = candidate.resident_keys.contains(object_key_of(o));
      uint64_t count = 0;
      for (uint32_t i = o.expert_first; i < o.expert_first + o.expert_count && i < it->second.size(); ++i)
        count += it->second[i];
      if (was) hot += count;
      if (now) next += count;
      if (was == now) continue;
      if (count) {
        const double reads = 1. - std::pow(1. - double(count) / totals.at(layer), rows);
        const double saved = hw.price_host_read_ms(o.bytes) - double(o.bytes) / std::max(1., hw.gpu_hbm_bytes_per_ms);
        savings[o.id] = (now ? 1 : -1) * reads * saved;
      }
      if (now) {
        e.added_bytes += o.bytes;
        e.added_experts += o.expert_count;
        (page.contains(object_key_of(o)) ? tr.h2d_pageable_bytes : tr.h2d_pinned_bytes) += o.bytes;
      } else {
        e.evicted_bytes += o.bytes;
        tr.d2h_bytes += o.bytes;
        e.evicted_experts += o.expert_count;
      }
    }
  e.cur_hit_rate = double(hot) / total;
  e.new_hit_rate = double(next) / total;
  e.transfer_ms = hw.price_transition_ms(tr);
  e.swap_cost_ms = e.transfer_ms + overhead;
  // Charge each visit using only routes withheld from the placement search.
  for (const auto& step : m.steps)
    for (const auto& use : step.uses) e.saving_per_round_ms += savings[use.object];
  e.validated_ms = std::max(0., previous + elapsed * e.saving_per_round_ms);
  e.worth_swapping = e.saving_per_round_ms > 0 && e.validated_ms > e.swap_cost_ms &&
                     (cap <= 0 || cap * e.saving_per_round_ms >= 1.5 * e.swap_cost_ms);
  return e;
}
}  // namespace flyx::plan
