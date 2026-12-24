// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/host_tier_allocator.h"

#include "core/plan/sort_value.h"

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
    // A piece of 0 bytes: only the unstaged candidates (no step pulls them) may go to pageable memory, with no ring.
    distinct_sizes.push_back(c.staged ? c.logical_bytes : 0);
  }

  if (eligible.empty() || !req.pinned_budget.capped()) {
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
  struct PinKey {
    bool startup_critical = false;
    float density = 0.0f;
    float access = 0.0f;
    uint64_t bytes = 0;
    int first_use_step = -1;
    int tie_key = 0;
    int id = -1;
    size_t index = 0;
  };
  std::vector<PinKey> pin_order(eligible.size());
  for (size_t i = 0; i < eligible.size(); ++i) {
    const HostTierCandidate& c = eligible[i];
    pin_order[i] = {c.startup_critical,
                    sort_value(c.pinned_benefit_ms / double(c.logical_bytes)),
                    sort_value(double(c.access_bytes_per_pass) / double(c.logical_bytes)),
                    c.logical_bytes,
                    c.first_use_step,
                    c.tie_key,
                    c.id,
                    i};
  }
  std::sort(pin_order.begin(), pin_order.end(), [](const PinKey& a, const PinKey& b) {
    if (a.startup_critical != b.startup_critical) return a.startup_critical;
    if (a.density != b.density) return a.density > b.density;
    if (a.access != b.access) return a.access > b.access;
    if (a.bytes != b.bytes) return a.bytes > b.bytes;
    if (a.first_use_step != b.first_use_step) return a.first_use_step < b.first_use_step;
    if (a.tie_key != b.tie_key) return a.tie_key < b.tie_key;
    return a.id < b.id;
  });

  out.priority_order.reserve(pin_order.size());
  for (const PinKey& k : pin_order) out.priority_order.push_back(k.id);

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
      if (c.staged && c.logical_bytes > max_pg_piece) forced_pinned += c.logical_bytes;
    }
    if (fixed_base + ring_bytes + forced_pinned > req.pinned_budget.bytes()) continue;

    uint64_t room = req.pinned_budget.bytes() - fixed_base - ring_bytes - forced_pinned;
    std::vector<uint8_t> cand_pg(req.num_objects, 0);
    for (const auto& c : eligible) {
      if (!c.staged || c.logical_bytes <= max_pg_piece) cand_pg[size_t(c.id)] = 1;
    }
    for (const PinKey& k : pin_order) {
      const auto& c = eligible[k.index];
      if (c.staged && c.logical_bytes > max_pg_piece) continue;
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

  std::vector<HostTierCandidate> list;
  list.reserve(req.candidates.size());
  uint64_t total_cand_logical = 0;
  for (HostTierCandidate c : req.candidates) {
    if (c.id < 0 || size_t(c.id) >= req.num_objects || c.logical_bytes == 0) continue;
    if (c.aligned_granule_bytes == 0) c.aligned_granule_bytes = round_up_granule(c.logical_bytes, gran);
    list.push_back(c);
    total_cand_logical += c.logical_bytes;
  }

  // Arena groups in dense slots: a direct table when the ids are small (layer numbers), else one hash lookup per
  // candidate. A group's cap is its last entry in arena_group_max_bytes (0 or absent: uncapped).
  int max_group = -1;
  for (const auto& c : list) max_group = std::max(max_group, c.arena_group);
  const bool direct_groups = int64_t(max_group) < int64_t(std::max<size_t>(size_t(1) << 16, 4 * list.size()));
  std::vector<int> direct_slot(direct_groups ? size_t(max_group + 1) : 0, -1);
  std::unordered_map<int, int> hashed_slot;
  int n_slots = 0;
  auto slot_of = [&](int g, bool create) -> int {
    if (direct_groups) {
      if (g > max_group) return -1;
      int& s = direct_slot[size_t(g)];
      if (s < 0 && create) s = n_slots++;
      return s;
    }
    if (!create) {
      const auto it = hashed_slot.find(g);
      return it == hashed_slot.end() ? -1 : it->second;
    }
    const auto [it, inserted] = hashed_slot.try_emplace(g, n_slots);
    if (inserted) ++n_slots;
    return it->second;
  };
  std::vector<int> cand_slot(list.size(), -1);
  for (size_t i = 0; i < list.size(); ++i) {
    if (list[i].arena_group >= 0) cand_slot[i] = slot_of(list[i].arena_group, true);
  }
  std::vector<uint64_t> slot_max(size_t(n_slots), 0);
  for (const auto& [g, max_b] : req.arena_group_max_bytes) {
    if (g < 0) continue;
    const int slot = slot_of(g, false);
    if (slot >= 0) slot_max[size_t(slot)] = round_up_granule(max_b, gran);
  }

  // Fast path: when budget is unlimited or even conservative worst-case granule accounting fits completely in Pinned.
  struct GroupAcc {
    uint64_t logical = 0;
    uint64_t aligned_sum = 0;
    size_t count = 0;
  };
  auto group_physical_cost = [&](int slot, const GroupAcc& acc) -> uint64_t {
    if (acc.count == 0) return 0;
    uint64_t est = 0;
    if (req.packed_boundary_granules_per_obj > 0) {
      // Each scattered pinned object inside a packed 2 MiB arena spans ceil(logical/gran) granules plus up to
      // `packed_boundary_granules_per_obj` shared boundary granule, capped by the whole arena's physical size.
      est = acc.aligned_sum + uint64_t(acc.count) * req.packed_boundary_granules_per_obj * gran;
      if (slot_max[size_t(slot)] > 0) est = std::min(est, slot_max[size_t(slot)]);
    } else {
      est = acc.aligned_sum;
    }
    return est;
  };

  if (!req.pinned_budget.capped()) {
    out.all_fit_pinned = true;
    out.accounted_pinned_bytes = req.non_candidate_pinned_bytes + total_cand_logical;
    return out;
  }

  // Check if all candidates fit in Pinned together (no spill needed).
  {
    std::vector<GroupAcc> all_groups(static_cast<size_t>(n_slots), GroupAcc{});
    uint64_t all_non_group = 0;
    for (size_t i = 0; i < list.size(); ++i) {
      const auto& c = list[i];
      if (c.arena_group >= 0) {
        auto& acc = all_groups[size_t(cand_slot[i])];
        acc.logical += c.logical_bytes;
        acc.aligned_sum += c.aligned_granule_bytes;
        ++acc.count;
      } else {
        all_non_group += c.aligned_granule_bytes;
      }
    }
    uint64_t all_cand_phys = all_non_group;
    for (size_t slot = 0; slot < all_groups.size(); ++slot) {
      // When every candidate of a layer/group is pinned, contiguous packing uses round_up(logical, gran).
      const uint64_t packed = round_up_granule(all_groups[slot].logical, gran);
      all_cand_phys += slot_max[slot] > 0 ? std::min(packed, slot_max[slot]) : packed;
    }
    if (req.pinned_budget.holds(req.non_candidate_pinned_bytes + all_cand_phys)) {
      out.all_fit_pinned = true;
      out.accounted_pinned_bytes = req.non_candidate_pinned_bytes + all_cand_phys;
      return out;
    }
  }

  // Spill needed: sort hottest / highest benefit-per-byte first so the most valuable cold objects stay in direct-PCIe
  // Pinned RAM and the coldest spill to PageablePool.
  out.all_fit_pinned = false;
  struct SpillKey {
    bool must_be_pinned = false;
    float density = 0.0f;
    int tie_key = 0;
    int arena_group = -1;
    int id = -1;
    size_t index = 0;
  };
  std::vector<SpillKey> order(list.size());
  for (size_t i = 0; i < list.size(); ++i) {
    const HostTierCandidate& c = list[i];
    order[i] = {c.must_be_pinned, sort_value(c.pinned_benefit_ms / double(std::max<uint64_t>(c.logical_bytes, 1))),
                c.tie_key, c.arena_group, c.id, i};
  }
  std::sort(order.begin(), order.end(), [](const SpillKey& a, const SpillKey& b) {
    if (a.must_be_pinned != b.must_be_pinned) return a.must_be_pinned;
    if (a.density != b.density) return a.density > b.density;
    if (a.tie_key != b.tie_key) return a.tie_key < b.tie_key;
    if (a.arena_group != b.arena_group) return a.arena_group < b.arena_group;
    return a.id < b.id;
  });

  std::vector<GroupAcc> pinned_groups(static_cast<size_t>(n_slots), GroupAcc{});
  uint64_t used_pinned = req.non_candidate_pinned_bytes;

  for (const SpillKey& k : order) {
    const size_t i = k.index;
    const HostTierCandidate& c = list[i];
    uint64_t delta = 0;
    if (c.arena_group >= 0) {
      const int slot = cand_slot[i];
      const GroupAcc before = pinned_groups[size_t(slot)];
      GroupAcc after = before;
      after.logical += c.logical_bytes;
      after.aligned_sum += c.aligned_granule_bytes;
      ++after.count;
      const uint64_t cost_before = group_physical_cost(slot, before);
      const uint64_t cost_after = group_physical_cost(slot, after);
      delta = cost_after > cost_before ? (cost_after - cost_before) : 0;
      if (c.must_be_pinned || req.pinned_budget.holds(used_pinned + delta)) {
        pinned_groups[size_t(slot)] = after;
        used_pinned += delta;
        out.is_pageable[size_t(c.id)] = 0;
      } else {
        out.is_pageable[size_t(c.id)] = 1;
        out.spilled_logical_bytes += c.logical_bytes;
        ++out.spilled_count;
      }
    } else {
      delta = c.aligned_granule_bytes;
      if (c.must_be_pinned || req.pinned_budget.holds(used_pinned + delta)) {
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
