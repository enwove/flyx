// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/host_tier_allocator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace flyx::plan {

uint64_t HostTierAllocator::round_up_granule(uint64_t bytes, uint64_t granule) noexcept {
  if (bytes == 0 || granule <= 1ull) return bytes;
  return ((bytes + granule - 1ull) / granule) * granule;
}

PrefillTierResult HostTierAllocator::solve_prefill(const PrefillTierRequest& req) {
  PrefillTierResult out;
  out.is_pageable.assign(req.num_objects, 0);

  const uint64_t gran = std::max<uint64_t>(req.granule_bytes, 1ull);
  const int pa = std::max(req.pull_ahead, 1);

  std::vector<HostTierCandidate> eligible;
  eligible.reserve(req.candidates.size());
  std::vector<uint64_t> distinct_sizes;
  distinct_sizes.reserve(req.candidates.size());

  uint64_t must_pin_bytes = 0;
  for (HostTierCandidate c : req.candidates) {
    if (c.id < 0 || size_t(c.id) >= req.num_objects || c.logical_bytes == 0) continue;
    if (c.aligned_granule_bytes == 0) c.aligned_granule_bytes = round_up_granule(c.logical_bytes, gran);
    if (c.access_bytes_per_pass == 0) c.access_bytes_per_pass = c.logical_bytes;
    if (c.must_be_pinned) {
      must_pin_bytes += c.logical_bytes;
      continue;
    }
    eligible.push_back(c);
    distinct_sizes.push_back(c.logical_bytes);
  }

  if (eligible.empty() || req.pinned_budget_bytes == 0) {
    out.feasible = true;
    for (const auto& c : eligible) {
      out.pinned_assigned_bytes += c.logical_bytes;
      out.total_pinned_benefit_ms += c.pinned_benefit_ms;
    }
    return out;
  }

  // Priority order for keeping streamed objects in Pinned when pinned RAM is scarce:
  //   (a) startup-critical objects (directly impact step 0 stall);
  //   (b) highest benefit density (pinned_benefit_ms / logical_bytes — captures pull_count and DDR5 relief);
  //   (c) highest access density (access_bytes_per_pass / logical_bytes);
  //   (d) larger byte size (fewer staging ops & lower ring fragmentation);
  //   (e) earlier first_use_step, then deterministic tie_key / id.
  std::vector<size_t> pin_order(eligible.size());
  for (size_t i = 0; i < eligible.size(); ++i) pin_order[i] = i;
  std::sort(pin_order.begin(), pin_order.end(), [&](size_t ia, size_t ib) {
    const auto& a = eligible[ia];
    const auto& b = eligible[ib];
    if (a.startup_critical != b.startup_critical) return a.startup_critical > b.startup_critical;
    const double da = a.pinned_benefit_ms / double(std::max<uint64_t>(a.logical_bytes, 1));
    const double db = b.pinned_benefit_ms / double(std::max<uint64_t>(b.logical_bytes, 1));
    if (std::fabs(da - db) > 1e-12 * std::max({1.0, da, db})) return da > db;
    const double ra = double(a.access_bytes_per_pass) / double(std::max<uint64_t>(a.logical_bytes, 1));
    const double rb = double(b.access_bytes_per_pass) / double(std::max<uint64_t>(b.logical_bytes, 1));
    if (std::fabs(ra - rb) > 1e-12 * std::max({1.0, ra, rb})) return ra > rb;
    if (a.logical_bytes != b.logical_bytes) return a.logical_bytes > b.logical_bytes;
    if (a.first_use_step != b.first_use_step) return a.first_use_step < b.first_use_step;
    if (a.tie_key != b.tie_key) return a.tie_key < b.tie_key;
    return a.id < b.id;
  });

  out.priority_order.reserve(pin_order.size());
  for (size_t idx : pin_order) out.priority_order.push_back(eligible[idx].id);

  if (req.locked_max_pageable_piece > 0) {
    distinct_sizes = {req.locked_max_pageable_piece};
  } else {
    std::sort(distinct_sizes.begin(), distinct_sizes.end());
    distinct_sizes.erase(std::unique(distinct_sizes.begin(), distinct_sizes.end()), distinct_sizes.end());
  }

  const uint64_t fixed_base = req.base_pinned_bytes + must_pin_bytes;

  bool have_best = false;
  uint64_t best_startup_pg = std::numeric_limits<uint64_t>::max();
  double best_benefit_ms = -1.0;
  uint64_t best_access_pg = std::numeric_limits<uint64_t>::max();
  uint64_t best_ring_bytes = std::numeric_limits<uint64_t>::max();

  for (uint64_t max_pg_piece : distinct_sizes) {
    const uint64_t ring_bytes =
        req.exact_ring_bytes_override > 0 ? req.exact_ring_bytes_override : (uint64_t(pa + 1) * max_pg_piece);
    uint64_t forced_pinned = 0;
    for (const auto& c : eligible) {
      if (c.logical_bytes > max_pg_piece) forced_pinned += c.logical_bytes;
    }
    if (fixed_base + ring_bytes + forced_pinned > req.pinned_budget_bytes) continue;

    uint64_t room = req.pinned_budget_bytes - fixed_base - ring_bytes - forced_pinned;
    std::vector<uint8_t> cand_pg(req.num_objects, 0);
    for (const auto& c : eligible) {
      if (c.logical_bytes <= max_pg_piece) cand_pg[size_t(c.id)] = 1;
    }
    for (size_t idx : pin_order) {
      const auto& c = eligible[idx];
      if (c.logical_bytes > max_pg_piece) continue;
      if (c.logical_bytes <= room) {
        cand_pg[size_t(c.id)] = 0;
        room -= c.logical_bytes;
      }
    }

    uint64_t startup_pg = 0;
    uint64_t access_pg = 0;
    uint64_t pinned_b = 0;
    uint64_t pageable_b = 0;
    double benefit_ms = 0.0;
    for (const auto& c : eligible) {
      if (cand_pg[size_t(c.id)]) {
        pageable_b += c.logical_bytes;
        if (c.startup_critical) startup_pg += c.logical_bytes;
        access_pg += c.access_bytes_per_pass;
      } else {
        pinned_b += c.logical_bytes;
        benefit_ms += c.pinned_benefit_ms;
      }
    }

    const bool better =
        !have_best || startup_pg < best_startup_pg ||
        (startup_pg == best_startup_pg &&
         (benefit_ms > best_benefit_ms + 1e-9 * std::max({1.0, benefit_ms, best_benefit_ms}) ||
          (std::fabs(benefit_ms - best_benefit_ms) <= 1e-9 * std::max({1.0, benefit_ms, best_benefit_ms}) &&
           (access_pg < best_access_pg || (access_pg == best_access_pg && ring_bytes < best_ring_bytes)))));
    if (better) {
      have_best = true;
      best_startup_pg = startup_pg;
      best_benefit_ms = benefit_ms;
      best_access_pg = access_pg;
      best_ring_bytes = ring_bytes;
      out.feasible = true;
      out.chosen_max_pageable_piece = max_pg_piece;
      out.estimated_ring_bytes = ring_bytes;
      out.pinned_assigned_bytes = pinned_b;
      out.pageable_assigned_bytes = pageable_b;
      out.startup_pageable_bytes = startup_pg;
      out.pageable_access_bytes = access_pg;
      out.total_pinned_benefit_ms = benefit_ms;
      out.is_pageable = std::move(cand_pg);
    }
  }

  return out;
}

DecodeTierResult HostTierAllocator::solve_decode(const DecodeTierRequest& req) {
  DecodeTierResult out;
  out.is_pageable.assign(req.num_objects, 0);

  const uint64_t gran = std::max<uint64_t>(req.granule_bytes, 1ull);
  std::unordered_map<int, uint64_t> group_max;
  group_max.reserve(req.arena_group_max_bytes.size());
  for (const auto& [g, max_b] : req.arena_group_max_bytes) {
    group_max[g] = round_up_granule(max_b, gran);
  }

  std::vector<HostTierCandidate> list;
  list.reserve(req.candidates.size());
  uint64_t total_cand_logical = 0;
  for (HostTierCandidate c : req.candidates) {
    if (c.id < 0 || size_t(c.id) >= req.num_objects || c.logical_bytes == 0) continue;
    if (c.aligned_granule_bytes == 0) c.aligned_granule_bytes = round_up_granule(c.logical_bytes, gran);
    list.push_back(c);
    total_cand_logical += c.logical_bytes;
  }

  // Fast path: when budget is unlimited or even conservative worst-case granule accounting fits completely in Pinned.
  struct GroupAcc {
    uint64_t logical = 0;
    uint64_t aligned_sum = 0;
    size_t count = 0;
  };
  auto group_physical_cost = [&](int g, const GroupAcc& acc) -> uint64_t {
    if (acc.count == 0) return 0;
    uint64_t est = 0;
    if (req.packed_boundary_granules_per_obj > 0 && g >= 0) {
      // Each scattered pinned object inside a packed 2 MiB arena spans ceil(logical/gran) granules plus up to
      // `packed_boundary_granules_per_obj` shared boundary granule, capped by the whole arena's physical size.
      est = acc.aligned_sum + uint64_t(acc.count) * req.packed_boundary_granules_per_obj * gran;
      const auto it = group_max.find(g);
      if (it != group_max.end() && it->second > 0) est = std::min(est, it->second);
    } else {
      est = acc.aligned_sum;
    }
    return est;
  };

  if (req.pinned_budget_bytes == 0) {
    out.all_fit_pinned = true;
    out.accounted_pinned_bytes = req.non_candidate_pinned_bytes + total_cand_logical;
    return out;
  }

  // Check if all candidates fit in Pinned together (no spill needed).
  {
    std::unordered_map<int, GroupAcc> all_groups;
    uint64_t all_non_group = 0;
    for (const auto& c : list) {
      if (c.arena_group >= 0) {
        auto& acc = all_groups[c.arena_group];
        acc.logical += c.logical_bytes;
        acc.aligned_sum += c.aligned_granule_bytes;
        ++acc.count;
      } else {
        all_non_group += c.aligned_granule_bytes;
      }
    }
    uint64_t all_cand_phys = all_non_group;
    for (const auto& [g, acc] : all_groups) {
      // When every candidate of a layer/group is pinned, contiguous packing uses round_up(logical, gran).
      const uint64_t packed = round_up_granule(acc.logical, gran);
      const auto it = group_max.find(g);
      all_cand_phys += (it != group_max.end() && it->second > 0) ? std::min(packed, it->second) : packed;
    }
    if (req.non_candidate_pinned_bytes + all_cand_phys <= req.pinned_budget_bytes) {
      out.all_fit_pinned = true;
      out.accounted_pinned_bytes = req.non_candidate_pinned_bytes + all_cand_phys;
      return out;
    }
  }

  // Spill needed: sort hottest / highest benefit-per-byte first so the most valuable cold objects stay in direct-PCIe
  // Pinned RAM and the coldest spill to PageablePool.
  out.all_fit_pinned = false;
  std::sort(list.begin(), list.end(), [](const HostTierCandidate& a, const HostTierCandidate& b) {
    if (a.must_be_pinned != b.must_be_pinned) return a.must_be_pinned > b.must_be_pinned;
    const double da = a.pinned_benefit_ms / double(std::max<uint64_t>(a.logical_bytes, 1));
    const double db = b.pinned_benefit_ms / double(std::max<uint64_t>(b.logical_bytes, 1));
    if (std::fabs(da - db) > 1e-12 * std::max({1.0, da, db})) return da > db;
    if (a.tie_key != b.tie_key) return a.tie_key < b.tie_key;
    if (a.arena_group != b.arena_group) return a.arena_group < b.arena_group;
    return a.id < b.id;
  });

  std::unordered_map<int, GroupAcc> pinned_groups;
  uint64_t used_pinned = req.non_candidate_pinned_bytes;

  for (const auto& c : list) {
    uint64_t delta = 0;
    if (c.arena_group >= 0) {
      const GroupAcc before = pinned_groups[c.arena_group];
      GroupAcc after = before;
      after.logical += c.logical_bytes;
      after.aligned_sum += c.aligned_granule_bytes;
      ++after.count;
      const uint64_t cost_before = group_physical_cost(c.arena_group, before);
      const uint64_t cost_after = group_physical_cost(c.arena_group, after);
      delta = cost_after > cost_before ? (cost_after - cost_before) : 0;
      if (c.must_be_pinned || used_pinned + delta <= req.pinned_budget_bytes) {
        pinned_groups[c.arena_group] = after;
        used_pinned += delta;
        out.is_pageable[size_t(c.id)] = 0;
      } else {
        out.is_pageable[size_t(c.id)] = 1;
        out.spilled_logical_bytes += c.logical_bytes;
        ++out.spilled_count;
      }
    } else {
      delta = c.aligned_granule_bytes;
      if (c.must_be_pinned || used_pinned + delta <= req.pinned_budget_bytes) {
        used_pinned += delta;
        out.is_pageable[size_t(c.id)] = 0;
      } else {
        out.is_pageable[size_t(c.id)] = 1;
        out.spilled_logical_bytes += c.logical_bytes;
        ++out.spilled_count;
      }
    }
  }

  out.accounted_pinned_bytes = used_pinned;
  return out;
}

}  // namespace flyx::plan
