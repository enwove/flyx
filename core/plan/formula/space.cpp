// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/space.h"

#include <algorithm>

namespace flyx::plan::formula {

SpaceCheckResult check_node_budgets(const HardwareTopology& topo, const std::vector<NodeUsage>& usage) {
  SpaceCheckResult r;
  for (const NodeUsage& u : usage) {
    auto it = std::find_if(r.nodes.begin(), r.nodes.end(), [&](const NodeHeadroom& h) { return h.node == u.node; });
    if (it == r.nodes.end()) {
      NodeHeadroom h;
      h.node = u.node;
      h.usable_bytes = topo.usable_bytes(u.node);
      r.nodes.push_back(h);
      it = r.nodes.end() - 1;
    }
    it->peak_bytes += u.peak_bytes;
  }
  for (NodeHeadroom& h : r.nodes) {
    h.headroom_bytes = int64_t(h.usable_bytes) - int64_t(h.peak_bytes);
    if (h.peak_bytes > h.usable_bytes && r.fits) {
      r.fits = false;
      r.first_deficit_node = int(h.node);
      r.deficit_bytes = h.peak_bytes - h.usable_bytes;
    }
  }
  return r;
}

namespace {

uint64_t round_up(uint64_t bytes, uint64_t granule) {
  if (granule == 0) return bytes;
  return (bytes / granule + (bytes % granule != 0)) * granule;
}

// Walks k = 0..K, calling at(k, H_min(k)); stops when it returns false.
template <class Visit>
void walk_curve(uint64_t outside, uint64_t granule, uint64_t pool, const std::vector<uint64_t>& base_live,
                const std::vector<TrimCandidate>& order, Visit&& at) {
  std::vector<uint64_t> live = base_live;
  uint64_t arena = 0;
  for (uint64_t v : live) arena = std::max(arena, v);
  const int steps = int(live.size());
  for (size_t k = 0;; ++k) {
    if (!at(k, outside + round_up(pool + arena, granule))) return;
    if (k == order.size()) return;
    const TrimCandidate& c = order[k];
    pool = pool > c.aligned_pool_bytes ? pool - c.aligned_pool_bytes : 0;
    if (c.becomes_streamed && c.resident_bytes > 0) {
      // Only the steps the weight now joins can raise the arena: A_min grows as the max over them.
      const int b = std::max(c.interval_begin, 0), e = std::min(c.interval_end, steps - 1);
      for (int t = b; t <= e; ++t) {
        live[size_t(t)] += c.resident_bytes;
        arena = std::max(arena, live[size_t(t)]);
      }
    }
  }
}

}  // namespace

TrimBoundResult trim_lower_bound_k(uint64_t device_budget, uint64_t fixed_outside_bytes, uint64_t granule_bytes,
                                   uint64_t initial_pool_bytes, const std::vector<uint64_t>& base_live_bytes,
                                   const std::vector<TrimCandidate>& trim_order) {
  TrimBoundResult r;
  walk_curve(fixed_outside_bytes, granule_bytes, initial_pool_bytes, base_live_bytes, trim_order,
             [&](size_t k, uint64_t h) {
               r.min_peak_bytes = h;
               if (device_budget == 0 || h <= device_budget) {
                 r.min_k = int(k);
                 r.feasible = true;
                 return false;
               }
               return true;
             });
  return r;
}

std::vector<uint64_t> trim_lower_bound_curve(uint64_t fixed_outside_bytes, uint64_t granule_bytes,
                                             uint64_t initial_pool_bytes, const std::vector<uint64_t>& base_live_bytes,
                                             const std::vector<TrimCandidate>& trim_order) {
  std::vector<uint64_t> curve;
  curve.reserve(trim_order.size() + 1);
  walk_curve(fixed_outside_bytes, granule_bytes, initial_pool_bytes, base_live_bytes, trim_order,
             [&](size_t, uint64_t h) {
               curve.push_back(h);
               return true;
             });
  return curve;
}

uint64_t UsableCapacities::vram_of(NodeId node) const {
  for (size_t i = 0; i < device_nodes.size(); ++i)
    if (device_nodes[i] == node) return vram[i];
  return 0;
}

uint64_t usable_vram(const DeviceMemoryInputs& in) {
  const uint64_t reserve = std::max({in.reserve_override_bytes, in.reserve_base_bytes, in.wddm_floor_bytes});
  const uint64_t held = saturating_add(saturating_add(reserve, in.pad_bytes), in.pending_session_bytes);
  return saturating_sub(in.free_bytes, held);
}

UsableCapacities compute_usable_capacities(const std::vector<DeviceMemoryInputs>& devices, const HostMemoryInputs& host) {
  UsableCapacities c;
  for (const DeviceMemoryInputs& d : devices) {
    c.device_nodes.push_back(d.node);
    c.vram.push_back(usable_vram(d));
  }
  c.ram_total = saturating_sub(host.avail_ram_bytes, host.ram_reserve_bytes);
  c.pinned = std::min(saturating_sub(host.pin_limit_bytes, host.pin_reserve_bytes), c.ram_total);
  return c;
}

uint64_t device_peak_bytes(const DeviceSpaceDemand& d, uint64_t* rounding_bytes) {
  uint64_t pool = 0, raw = 0;
  if (d.supports_vmm) {
    raw = saturating_add(d.resident_bytes, d.stream_arena_bytes);
    pool = round_up(raw, d.granule_bytes);
  } else {
    // Each object its own allocation: the resident ones rounded one by one, the arena as one more.
    const uint64_t objectwise = std::max(d.objectwise_resident_bytes, d.resident_bytes);
    raw = saturating_add(d.resident_bytes, d.stream_arena_bytes);
    pool = saturating_add(objectwise, round_up(d.stream_arena_bytes, d.granule_bytes));
  }
  if (rounding_bytes) *rounding_bytes = pool - std::min(pool, raw);
  return saturating_add(pool, d.fixed_bytes);
}

FourTierResult check_four_tier_space(const UsableCapacities& caps, const std::vector<DeviceSpaceDemand>& devices,
                                     const std::vector<HostSpaceDemand>& host_parts) {
  FourTierResult r;
  auto fail = [&](int which, uint64_t deficit, int device) {
    if (!r.fits) return;
    r.fits = false;
    r.failed_inequality = which;
    r.deficit_bytes = deficit;
    r.failed_device = device;
  };
  for (const DeviceSpaceDemand& d : devices) {
    DeviceSpaceResult dr;
    dr.node = d.node;
    dr.capacity_bytes = caps.vram_of(d.node);
    dr.peak_bytes = device_peak_bytes(d, &dr.rounding_bytes);
    dr.headroom_bytes = int64_t(dr.capacity_bytes) - int64_t(dr.peak_bytes);
    if (dr.peak_bytes > dr.capacity_bytes) fail(1, dr.peak_bytes - dr.capacity_bytes, int(d.node));
    r.devices.push_back(dr);
  }
  uint64_t pinned = 0, priv = 0;
  for (const HostSpaceDemand& h : host_parts) {
    pinned = saturating_add(pinned, h.pinned_weight_bytes);
    pinned = saturating_add(pinned, h.pinned_kv_bytes);
    pinned = saturating_add(pinned, h.staging_ring_bytes);
    pinned = saturating_add(pinned, h.transient_pin_bytes);
    priv = saturating_add(priv, h.private_pageable_bytes);
    r.clean_backed_bytes = saturating_add(r.clean_backed_bytes, h.clean_backed_bytes);
  }
  r.pinned_peak_bytes = pinned;
  r.pinned_capacity_bytes = caps.pinned;
  r.ram_peak_bytes = saturating_add(pinned, priv);
  r.ram_capacity_bytes = caps.ram_total;
  if (pinned > caps.pinned) fail(2, pinned - caps.pinned, -1);
  if (r.ram_peak_bytes > caps.ram_total) fail(3, r.ram_peak_bytes - caps.ram_total, -1);
  return r;
}

}  // namespace flyx::plan::formula
