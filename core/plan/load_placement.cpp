// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/load_placement.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace flyx::plan {
using interfaces::ObjectKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

int64_t load_decode_context(int max_ctx) { return max_ctx >= 65536 ? 16384 : 1; }

// After packing, retain the width just exercised by calibration until the first real prompt
// supplies its own size. Reserving a maximum-width arena here can evict the new device groups.
int load_prefill_rows(LoadPrefillRows rows) {
  const int align = std::max(rows.alignment, 1);
  int cap = rows.max_prefill;
  if (rows.requested_limit > 0)
    cap = std::max(align, (std::min(rows.requested_limit, cap) / align) * align);
  else if (rows.seed_limit > 0)
    cap = std::min(rows.seed_limit, cap);
  const int automatic = rows.calibration_rows > 0 ? rows.calibration_rows : 16384;
  return std::min(cap, rows.explicit_chunk > 0 ? rows.explicit_chunk : automatic);
}

bool fits_decode_pool(const UnifiedPlan& prefill, uint64_t decode_peak) {
  return prefill.ok && prefill.phase == 0 && prefill.held_peak_bytes <= decode_peak;
}

InitialPrefill initial_prefill(const UnifiedPlan& candidate, bool timing, int target_rows, uint64_t decode_estimate) {
  // Before packing, zero means the estimate is unknown. After packing even a zero ceiling is binding.
  if (!candidate.ok || candidate.phase != 0) return InitialPrefill::skip;
  if (timing) return InitialPrefill::place;
  if (decode_estimate && candidate.held_peak_bytes > decode_estimate) return InitialPrefill::skip;
  return candidate.shape.rows == target_rows ? InitialPrefill::retain : InitialPrefill::place;
}

LoadPrefillAction load_prefill_action(const UnifiedPlan* retained, bool bytes_changed, uint64_t decode_peak,
                                      uint64_t pin_use, uint64_t pin_cap) {
  if (retained && !bytes_changed && fits_decode_pool(*retained, decode_peak)) return LoadPrefillAction::reuse;
  constexpr uint64_t kSolveHeadroom = 1ull << 30;
  if (pin_cap && pin_cap - std::min(pin_cap, pin_use) < kSolveHeadroom) return LoadPrefillAction::decode;
  return LoadPrefillAction::solve;
}

void set_load_reservation(flyx_resource_plan& result, const LoadReservation* hand,
                          const UnifiedPlan* initial, uint64_t decode_estimate) {
  result.phase = 2u;
  // The shared VA range covers both streaming and packed residents. Reserving VA does not map device pages.
  if (hand) {
    result.host_peak_bytes = hand->host_peak_bytes;
    result.stream_arena_bytes = std::max({result.stream_arena_bytes, hand->stream_arena_bytes,
                                         hand->held_peak_bytes, decode_estimate});
  } else if (initial && initial->ok && initial->phase == 0) {
    const auto& walk = initial->walk_result;
    if (walk.valid && walk.host_peak_bytes) result.host_peak_bytes = walk.host_peak_bytes;
    result.stream_arena_bytes = std::max({result.stream_arena_bytes, walk.stream_arena_bytes, decode_estimate});
  }
}

// The first prefill and the load manifest can have different orders and different object IDs.
// Only a complete, identically packed group can be delivered to the device in advance. Never
// add it to the session's required residents: a subsequent plan may demote it to either host tier.
size_t place_initial_experts(const interfaces::ResourceManifest& load, const UnifiedPlan& prefill,
                             const std::unordered_map<uint64_t, uint64_t>& capacity,
                             const WalkOptions& options, uint64_t device_room, WalkPlan& placement) {
  if (!prefill.ok || prefill.phase != 0 || !prefill.manifest || !device_room ||
      placement.keep.size() != load.objects.size())
    return 0;
  const auto& src = *prefill.manifest;
  if (prefill.walk_plan.keep.size() != src.objects.size()) return 0;
  std::unordered_map<uint64_t, const interfaces::ResourceObject*> groups;
  for (const auto& o : src.objects) {
    if (o.kind != ObjectKind::expert_group || !o.key || !o.bytes || !o.expert_count) continue;
    if (o.id < 0 || size_t(o.id) >= src.objects.size()) return 0;
    if (prefill.walk_plan.keep[size_t(o.id)] != Keep::resident) continue;
    // Match resource_walk.cpp: a Keep::resident object only carries a host mirror when it is not single_copy
    // AND moves_off_device_in_other_phase explicitly requests that host copy. Otherwise the target layout
    // itself budgets 0 host bytes for it, so pack it directly to the device as single_copy.
    const bool single_copy = size_t(o.id) < prefill.walk_plan.ownership.size() &&
                             prefill.walk_plan.ownership[size_t(o.id)] == OwnershipPolicy::single_copy;
    const bool keeps_host_mirror =
        !single_copy && size_t(o.id) < prefill.walk_plan.moves_off_device_in_other_phase.size() &&
        prefill.walk_plan.moves_off_device_in_other_phase[size_t(o.id)] != 0;
    if (keeps_host_mirror) continue;
    if (!groups.emplace(o.key, &o).second) return 0;
  }
  if (groups.empty()) return 0;

  WalkPlan trial = placement;
  if (trial.ownership.empty())
    trial.ownership.assign(load.objects.size(), OwnershipPolicy::keep_host_for_streaming);
  if (trial.ownership.size() != load.objects.size()) return 0;
  // Phase 2 reserves virtual space for the largest serving pass, but executes no steps. Only
  // resident objects need physical pages now. Charge each independently, also safe for groups
  // packed together in a pool. Every actual pass is admitted separately with its own workspace.
  interfaces::ResourceManifest reservation;
  reservation.objects = load.objects;
  for (auto& o : reservation.objects) {
    if (const auto it = capacity.find(o.key); it != capacity.end()) o.bytes = std::max(o.bytes, it->second);
  }
  const auto fixed = walk(reservation, trial, options);
  if (!fixed.valid || fixed.held_peak_bytes >= device_room) return 0;
  const uint64_t gran = options.vmm ? options.vmm->granule_bytes : options.held_granule_bytes;
  if (!gran) return 0;
  // When pack_resident_weights_in_pool is enabled (the production CUDA paged pool), first-pack single_copy
  // expert groups pack contiguously at 256-byte alignment in the shared device pool so only the combined pool
  // total (plus the initial prefill's transient streaming arena) rounds up to VMM granule granularity.
  // Otherwise each group takes its own standalone granule-rounded mapping.
  const uint64_t pool_room = device_room - fixed.held_peak_bytes;
  const bool packed_pool = options.pack_resident_weights_in_pool;
  const uint64_t transient_arena = packed_pool ? ((prefill.walk_result.stream_arena_bytes + 255ull) & ~255ull) : 0ull;
  uint64_t pool_bytes = transient_arena;
  uint64_t standalone_held = 0;
  size_t placed = 0;
  for (const auto& o : load.objects) {
    if (o.kind != ObjectKind::expert_group) continue;
    const auto it = groups.find(o.key);
    const auto cap = capacity.find(o.key);
    if (it == groups.end() || cap == capacity.end() || cap->second != o.bytes) continue;
    const auto& planned = *it->second;
    if (o.expert_first != planned.expert_first || o.expert_count != planned.expert_count || o.bytes != planned.bytes ||
        o.owner.kind != planned.owner.kind || o.owner.index != planned.owner.index || o.part != planned.part)
      continue;
    if (o.id < 0 || size_t(o.id) >= trial.keep.size()) return 0;
    if (trial.keep[size_t(o.id)] == Keep::resident) continue;
    if (packed_pool) {
      const uint64_t aligned = (o.bytes + 255ull) & ~255ull;
      const uint64_t next_pool = pool_bytes + aligned;
      const uint64_t next_held = ((next_pool + gran - 1) / gran) * gran;
      if (next_held > pool_room) continue;
      pool_bytes = next_pool;
    } else {
      const uint64_t need = ((o.bytes + gran - 1) / gran) * gran;
      if (need > pool_room - standalone_held) continue;
      standalone_held += need;
    }
    trial.keep[size_t(o.id)] = Keep::resident;
    trial.ownership[size_t(o.id)] = OwnershipPolicy::single_copy;
    ++placed;
  }
  if (!placed) return 0;
  const auto w = walk(reservation, trial, options);
  if (!w.valid || w.held_peak_bytes > device_room) return 0;
  placement = std::move(trial);
  return placed;
}

namespace {
uint64_t key(const ResourceObject& o) {
  return o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
}

bool weight(ObjectKind k) {
  return k == ObjectKind::dense_weights || k == ObjectKind::expert_group || k == ObjectKind::embed_weights ||
         k == ObjectKind::head_weights || k == ObjectKind::drafter_weights;
}

uint64_t rounded(uint64_t bytes, uint64_t granule) {
  if (!granule || !bytes) return bytes;
  const uint64_t units = (bytes - 1) / granule + 1;
  return units > UINT64_MAX / granule ? UINT64_MAX : units * granule;
}
}  // namespace

LoadDecodeKeys load_decode_keys(const ResourceManifest& manifest, WalkPlan walk, const ExpertHeatTable* heat) {
  if (heat && heat->has_any_signal()) {
    // Keep each physical layer's resident count, but spend it on the hottest groups per byte.
    std::map<int, std::vector<const ResourceObject*>> groups;
    for (const auto& o : manifest.objects) {
      if (o.kind == ObjectKind::expert_group && o.owner.kind == interfaces::OwnerKind::layer &&
          heat->has_signal(o.owner.index))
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

HandLoadPlacement hand_load_placement(const ResourceManifest& manifest, const WalkPlan& walk,
                                     bool decode_known, const std::unordered_set<uint64_t>& decode_off_gpu) {
  HandLoadPlacement hand;
  hand.pull_ahead = walk.pull_ahead;
  hand.stage_ahead = walk.stage_ahead;
  for (const auto& o : manifest.objects) {
    const size_t id = size_t(o.id);
    if (id < walk.host_pageable.size()) hand.pageable[key(o)] = walk.host_pageable[id];
    // A weight that stays resident in both phases needs no second copy.
    if (decode_known && weight(o.kind) && walk.keep.at(id) == Keep::resident && !decode_off_gpu.count(key(o)))
      hand.resident.insert(key(o));
  }
  return hand;
}

std::unordered_set<uint64_t> load_resident_keys(const LoadPlacementInput& in) {
  std::unordered_set<uint64_t> keys;
  if (in.hand || !in.budgets.device_bytes) return keys;
  // Keep a conservative quarter of device room available for fixed dense weights.
  // Drafter weights remain movable even when the first pass keeps them resident.
  uint64_t room = in.budgets.device_bytes / 4;
  auto reserve = [&](const ResourceObject& o) {
    const uint64_t bytes = rounded(o.bytes, 2ull << 20);
    if (bytes > room) return false;
    room -= bytes;
    keys.insert(key(o));
    return true;
  };
  for (const auto& o : in.manifest.objects) {
    if (o.kind != ObjectKind::head_weights && o.kind != ObjectKind::dense_weights) continue;
    if (o.bytes && !in.decode_off_gpu.count(key(o)) && !reserve(o)) return {};
  }
  if (in.decode_known && !keys.empty()) {
    for (const auto& o : in.manifest.objects)
      if (o.kind == ObjectKind::embed_weights && o.bytes && !in.decode_off_gpu.count(key(o))) reserve(o);
  }
  return keys;
}

uint64_t pinned_budget_limit(uint64_t available, int64_t explicit_mb) {
  if (explicit_mb <= 0 || uint64_t(explicit_mb) > (UINT64_MAX >> 20)) return available;
  const uint64_t cap = uint64_t(explicit_mb) << 20;
  return available ? std::min(available, cap) : cap;
}

PrefillBudgets load_prefill_solve_budgets(const LoadPlacementInput& in, PrefillBudgets b) {
  b.pinned_bytes = pinned_budget_limit(b.pinned_bytes, in.explicit_pinned_mb);
  const uint64_t mib = 1ull << 20;
  // Reserve headroom for Phase-2 runtime host pools (TransferEngine wc_ring ~256 MiB + host tables) and wider
  // post-load serving passes (stage_ring / feature_taps / row_results) before freezing host tiers at load.
  const uint64_t pin_pad =
      (in.row_results ? (in.max_ctx >= 65536 ? 3072 : 2048) : 1024) * mib;
  const uint64_t ram_pad = (in.row_results ? 1024 : 384) * mib;
  if (b.pinned_bytes > pin_pad * 2) b.pinned_bytes -= pin_pad;
  if (b.ram_bytes > ram_pad * 2) b.ram_bytes -= ram_pad;
  return b;
}

namespace {
WalkPlan initial_walk(const LoadPlacementInput& in, const std::unordered_set<uint64_t>& residents) {
  const auto& m = in.manifest;
  WalkPlan plan = floor_plan(m);
  if (in.hand) {
    const auto& hand = *in.hand;
    plan.pull_ahead = hand.pull_ahead;
    plan.stage_ahead = hand.stage_ahead;
    if (!hand.pageable.empty()) plan.host_pageable.assign(m.objects.size(), 0);
    if (!in.decode_off_gpu.empty()) plan.moves_off_device_in_other_phase.assign(m.objects.size(), 0);
    for (const auto& o : m.objects) {
      const size_t id = size_t(o.id);
      const auto k = key(o);
      if (auto it = hand.pageable.find(k); it != hand.pageable.end()) plan.host_pageable[id] = it->second;
      if (in.decode_off_gpu.count(k)) plan.moves_off_device_in_other_phase[id] = 1;
      if (weight(o.kind) && hand.resident.count(k)) {
        plan.keep[id] = Keep::resident;
        if (o.kind == ObjectKind::expert_group) {
          if (plan.ownership.empty())
            plan.ownership.assign(m.objects.size(), OwnershipPolicy::keep_host_for_streaming);
          plan.ownership[id] = OwnershipPolicy::single_copy;
        }
      }
    }
    if (!hand.pageable.empty()) apply_pinned_object_keys(m, in.pinned, &plan);
    return plan;
  }
  // Large exact caches acquire pages per visit. Charging the full context to the
  // weight sweep would exhaust pinned memory before the first request.
  bool keep_kv = in.full_device_kv;
  if (in.device_total) {
    uint64_t room = in.device_total / 4;
    for (const auto& o : m.objects) {
      if (o.kind != ObjectKind::kv_exact) continue;
      if (o.bytes > room) {
        keep_kv = false;
        break;
      }
      room -= o.bytes;
    }
  }
  plan.host_pageable.assign(m.objects.size(), 0);
  for (const auto& o : m.objects) {
    if (o.kind == ObjectKind::recurrent_state || (keep_kv && o.kind == ObjectKind::kv_exact) ||
        (weight(o.kind) && residents.count(key(o))))
      plan.keep[size_t(o.id)] = Keep::resident;
    else if (o.kind == ObjectKind::kv_exact)
      plan.host_pageable[size_t(o.id)] = 1;
  }
  return plan;
}

// A physical layer can be visited more than once. Rank groups by expected accesses
// per byte, using opposite ends of the same ordering for direct placement and spill.
class ExpertOrder {
 public:
  explicit ExpertOrder(const LoadPlacementInput& in) : in_(in) {
    for (const auto& step : in.manifest.steps) {
      for (const auto& use : step.uses) {
        if (size_t(use.object) >= in.manifest.objects.size()) continue;
        const auto& o = in.manifest.objects[size_t(use.object)];
        if (o.kind == ObjectKind::dense_weights && o.owner.kind == interfaces::OwnerKind::layer)
          ++visits_[o.owner.index];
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

 private:
  double density(const ResourceObject& o) const {
    const int layer = o.owner.index;
    const auto v = visits_.find(layer);
    const auto n = in_.expert_count.find(layer);
    const double heat = in_.heat.heat_share(layer, int(o.expert_first), int(o.expert_count),
                                           n == in_.expert_count.end() ? 0 : n->second);
    return double(v == visits_.end() ? 1 : v->second) * heat * double(1ull << 30) / double(o.bytes);
  }
  const LoadPlacementInput& in_;
  std::unordered_map<int, int> visits_;
};

// Under pinned pressure, promote hot groups to single-copy device storage first.
// Quote the largest packed size across phases and leave space for the first pass's arena.
void promote_groups(const LoadPlacementInput& in, const ExpertOrder& order, uint64_t pin_target,
                    uint64_t arena, LoadPlacement& out) {
  WalkOptions packed = in.options;
  packed.pack_resident_weights_in_pool = true;
  const uint64_t gran = packed.vmm ? packed.vmm->granule_bytes : packed.held_granule_bytes;
  if (!gran) return;
  ResourceManifest reservation;
  reservation.objects = in.manifest.objects;
  for (auto& o : reservation.objects) {
    const auto it = in.capacity.find(key(o));
    if (it != in.capacity.end()) o.bytes = std::max(o.bytes, it->second);
  }
  const auto fixed = walk(reservation, out.plan, packed);
  const uint64_t transient = rounded(arena, 256);
  const uint64_t arena_held = rounded(transient, gran);
  uint64_t room = in.budgets.device_bytes;
  if (!fixed.valid || fixed.held_peak_bytes >= room) return;
  room -= fixed.held_peak_bytes;
  if (arena_held >= room || gran >= room - arena_held) return;
  room -= arena_held + gran;
  std::vector<int> candidates;
  for (const auto& o : in.manifest.objects) {
    if (o.kind != ObjectKind::expert_group || !o.bytes || !o.expert_count) continue;
    if (out.plan.keep[size_t(o.id)] == Keep::resident || in.pinned.count(key(o))) continue;
    const auto cap = in.capacity.find(key(o));
    if (cap != in.capacity.end() && cap->second == o.bytes) candidates.push_back(o.id);
  }
  std::sort(candidates.begin(), candidates.end(), [&](int a, int b) { return order.hotter(a, b); });
  WalkPlan trial = out.plan;
  if (trial.ownership.empty())
    trial.ownership.assign(in.manifest.objects.size(), OwnershipPolicy::keep_host_for_streaming);
  const uint64_t need = out.walk.host_peak_bytes - pin_target + (16ull << 20);
  uint64_t relieved = 0, pool = 0;
  size_t promoted = 0;
  for (int id : candidates) {
    if (relieved >= need) break;
    const auto& o = in.manifest.objects[size_t(id)];
    const uint64_t bytes = rounded(o.bytes, 256);
    if (bytes > room - pool || rounded(pool + bytes, gran) > room) continue;
    pool += bytes;
    relieved += o.bytes;
    trial.keep[size_t(id)] = Keep::resident;
    trial.ownership[size_t(id)] = OwnershipPolicy::single_copy;
    ++promoted;
  }
  if (!promoted) return;
  const auto held = walk(reservation, trial, packed);
  if (!held.valid || held.held_peak_bytes > in.budgets.device_bytes - transient) return;
  auto checked = walk(in.manifest, trial, in.options);
  if (!checked.valid || checked.host_peak_bytes >= out.walk.host_peak_bytes) return;
  out.plan = std::move(trial);
  out.walk = std::move(checked);
  out.promoted = promoted;
}

// Find the largest prefix of the priority order that can stay pinned. The target
// leaves headroom for staging. Use the hard cap only if protected objects require it.
bool spill_weights(const LoadPlacementInput& in, const ExpertOrder& order, uint64_t target, LoadPlacement& out) {
  const auto& m = in.manifest;
  std::vector<int> priority, protected_ids;
  for (const auto& o : m.objects) {
    if (!weight(o.kind) || !o.bytes || out.plan.keep[size_t(o.id)] == Keep::resident) continue;
    (in.pinned.count(key(o)) ? protected_ids : priority).push_back(o.id);
  }
  // Dense weights stream through the host link. Cold experts are read in place more
  // often than hot groups, which typically stay on the device during decode.
  std::sort(priority.begin(), priority.end(), [&](int a, int b) {
    const bool x = m.objects[size_t(a)].kind == ObjectKind::expert_group;
    const bool y = m.objects[size_t(b)].kind == ObjectKind::expert_group;
    if (x != y) return !x;
    return x ? order.hotter(b, a) : a < b;
  });
  WalkPlan best;
  WalkResult best_walk;
  auto fits = [&](size_t keep, uint64_t cap) {
    WalkPlan trial = out.plan;
    trial.host_pageable.resize(m.objects.size(), 0);
    for (size_t i = 0; i < priority.size(); ++i)
      trial.host_pageable[size_t(priority[i])] = i >= keep;
    auto result = walk(m, trial, in.options);
    if (!result.valid || result.host_peak_bytes > cap) return false;
    best = std::move(trial);
    best_walk = std::move(result);
    return true;
  };
  size_t lo = 0, hi = priority.size();
  if (!fits(0, target)) {
    target = in.budgets.pinned_bytes ? in.budgets.pinned_bytes : target;
    if (fits(0, target)) {
      hi = 0;
    } else {
      // A host-read key can leave the pinned set only when the hard limit requires it.
      priority.insert(priority.begin(), protected_ids.begin(), protected_ids.end());
      if (!fits(0, target)) return false;
      hi = priority.size();
    }
  }
  while (lo < hi) {
    const size_t mid = lo + (hi - lo + 1) / 2;
    if (fits(mid, target)) lo = mid;
    else hi = mid - 1;
  }
  for (size_t i = lo; i < priority.size(); ++i)
    out.pinned.erase(key(m.objects[size_t(priority[i])]));
  out.plan = std::move(best);
  out.walk = std::move(best_walk);
  out.spilled = priority.size() - lo;
  return true;
}

void fit_host_tiers(const LoadPlacementInput& in, uint64_t arena, bool allow_promote, LoadPlacement& out) {
  if (in.explicit_pinned_mb == 0) {
    out.plan.host_pageable.resize(in.manifest.objects.size(), 0);
    size_t spilled = 0;
    for (const auto& o : in.manifest.objects) {
      if (!weight(o.kind) || !o.bytes || out.plan.keep[size_t(o.id)] == Keep::resident) continue;
      out.plan.host_pageable[size_t(o.id)] = 1;
      out.pinned.erase(key(o));
      ++spilled;
    }
    if (spilled > 0) {
      auto checked = walk(in.manifest, out.plan, in.options);
      if (checked.valid) {
        out.walk = std::move(checked);
        out.spilled = spilled;
      }
    }
    return;
  }
  const auto& b = in.budgets;
  if (!b.pinned_bytes && in.explicit_pinned_mb < 0) return;
  // The next publication needs scratch for carried rows, tap writes or just staging rings.
  const uint64_t mib = 1ull << 20;
  const uint64_t reserve = (in.row_results ? (in.max_ctx >= 65536 ? 3584 : 2560) : in.feature_taps ? 1024 : 512) * mib;
  const uint64_t target = b.pinned_bytes > reserve ? b.pinned_bytes - reserve : b.pinned_bytes * 3 / 4;
  const uint64_t direct_reserve = std::max(reserve, 1536 * mib);
  const uint64_t direct = b.pinned_bytes > direct_reserve ? b.pinned_bytes - direct_reserve : target;
  PrefillBudgets host_budgets = b;
  host_budgets.device_bytes = 0;
  if (out.walk.host_peak_bytes <= std::min(target, direct) &&
      check_hand_plan_fit(out.walk, in.manifest, host_budgets, nullptr)) return;
  const ExpertOrder order(in);
  if (allow_promote && in.allow_promotion && b.device_bytes && out.walk.host_peak_bytes > direct)
    promote_groups(in, order, direct, arena, out);
  if (out.walk.host_peak_bytes > target || !check_hand_plan_fit(out.walk, in.manifest, host_budgets, nullptr))
    spill_weights(in, order, target, out);
}
}  // namespace

LoadPlacement plan_load_placement(const LoadPlacementInput& input, const std::unordered_set<uint64_t>& residents,
                                  const UnifiedPlan* first_prefill, uint64_t prefill_device_room) {
  auto in = input;
  in.budgets.pinned_bytes = pinned_budget_limit(in.budgets.pinned_bytes, in.explicit_pinned_mb);
  LoadPlacement out;
  out.pinned = in.pinned;
  out.plan = initial_walk(in, residents);
  const bool has_target_layout = !in.hand && first_prefill && first_prefill->ok && first_prefill->manifest;
  bool projected_host_tiers = false;
  if (has_target_layout) {
    // Project the solved target layout's exact residency, ownership, and host tiers onto the Phase-2
    // VA-reservation manifest by stable key (same contract as hand_load_placement): materialize straight
    // into the target layout without speculative promotion or re-validating against max-width VA steps.
    WalkOptions packed = in.options;
    packed.pack_resident_weights_in_pool = true;
    out.initial_groups = place_initial_experts(in.manifest, *first_prefill, in.capacity, packed,
                                               prefill_device_room, out.plan);
    const auto& src = *first_prefill->manifest;
    const auto& sw = first_prefill->walk_plan;
    if (sw.keep.size() == src.objects.size()) {
      std::unordered_map<uint64_t, size_t> src_by_key;
      src_by_key.reserve(src.objects.size());
      for (const auto& o : src.objects) {
        if (weight(o.kind) && o.id >= 0 && size_t(o.id) < src.objects.size())
          src_by_key.emplace(key(o), size_t(o.id));
      }
      const bool has_src_tiers =
          sw.host_pageable.size() == src.objects.size() || sw.host_tier.size() == src.objects.size();
      out.plan.host_pageable.resize(in.manifest.objects.size(), 0);
      if (out.plan.ownership.empty())
        out.plan.ownership.assign(in.manifest.objects.size(), OwnershipPolicy::keep_host_for_streaming);
      uint64_t weight_pinned_bytes = 0;
      for (const auto& o : in.manifest.objects) {
        if (!weight(o.kind) || !o.bytes) continue;
        const size_t id = size_t(o.id);
        const uint64_t k = key(o);
        const auto it = src_by_key.find(k);
        if (it != src_by_key.end()) {
          const size_t sid = it->second;
          const bool src_single_copy =
              sid < sw.ownership.size() && sw.ownership[sid] == OwnershipPolicy::single_copy;
          const bool src_keeps_host = !src_single_copy && sid < sw.moves_off_device_in_other_phase.size() &&
                                      sw.moves_off_device_in_other_phase[sid] != 0;
          if (o.kind != ObjectKind::expert_group && out.plan.keep[id] != Keep::resident &&
              sw.keep[sid] == Keep::resident && !src_keeps_host) {
            out.plan.keep[id] = Keep::resident;
            out.plan.ownership[id] = OwnershipPolicy::single_copy;
            out.pinned.erase(k);
            continue;
          }
          if (out.plan.keep[id] == Keep::resident) continue;
          const bool tier_set =
              sid < sw.host_tier.size() && sw.host_tier[sid] != int8_t(FLYX_RES_HOST_UNSPECIFIED);
          const bool is_pg =
              (in.explicit_pinned_mb == 0) ||
              (tier_set ? (sw.host_tier[sid] == int8_t(FLYX_RES_HOST_PAGEABLE))
                        : (sid < sw.host_pageable.size() && sw.host_pageable[sid] != 0));
          if (is_pg) {
            out.plan.host_pageable[id] = 1;
            out.pinned.erase(k);
            ++out.spilled;
          } else {
            out.plan.host_pageable[id] = 0;
            weight_pinned_bytes += o.bytes;
          }
        } else if (out.plan.keep[id] != Keep::resident) {
          if (in.explicit_pinned_mb == 0) {
            out.plan.host_pageable[id] = 1;
            out.pinned.erase(k);
            ++out.spilled;
          } else {
            weight_pinned_bytes += o.bytes;
          }
        }
      }
      const uint64_t pin_cap = in.budgets.pinned_bytes;
      projected_host_tiers =
          (in.explicit_pinned_mb == 0) || (has_src_tiers && (pin_cap == 0 || weight_pinned_bytes <= pin_cap));
      if (projected_host_tiers) {
        out.plan.pull_ahead = sw.pull_ahead;
        out.plan.stage_ahead = sw.stage_ahead;
      }
    }
  }
  WalkOptions walk_opts = in.options;
  if (in.hand) walk_opts.pack_resident_weights_in_pool = true;
  out.walk = walk(in.manifest, out.plan, walk_opts);
  if (!out.walk.valid) {
    out.error = "load resource walk failed: " + std::string(out.walk.error ? out.walk.error : "invalid resource walk");
    return out;
  }
  // A manual hand plan or solved target layout was already validated on its own pass shape; only fit host tiers
  // when no target host-tier split was supplied (and never promote over a supplied target layout).
  if (!in.hand && !projected_host_tiers) {
    fit_host_tiers(in, has_target_layout ? first_prefill->walk_result.stream_arena_bytes : 0,
                   /*allow_promote=*/!has_target_layout, out);
    // Phase 2 only maps resident objects (checked in place_initial_experts / promote_groups against device_bytes);
    // out.walk also counts unmapped max-width VA workspace/arena, so validate host pinned & RAM budgets here.
    PrefillBudgets host_budgets = in.budgets;
    host_budgets.device_bytes = 0;
    std::string why;
    if (!check_hand_plan_fit(out.walk, in.manifest, host_budgets, &why)) {
      out.error = "initial load placement exceeds budgets: " + why;
      return out;
    }
  }
  for (const auto& o : in.manifest.objects) {
    const size_t id = size_t(o.id);
    if (weight(o.kind) && id < out.plan.host_pageable.size() && out.plan.host_pageable[id])
      out.pageable.insert(key(o));
    if (o.kind == ObjectKind::expert_group && out.plan.keep[id] == Keep::resident &&
        id < out.plan.ownership.size() && out.plan.ownership[id] == OwnershipPolicy::single_copy) {
      out.single_copy_experts = true;
      // Direct-to-GPU single_copy expert groups have no host copy at load; if wide prefill later retires any
      // of them off GPU to stream them, their spill home must be HostTier::pageable (staged via stage_ring).
      out.pageable.insert(key(o));
    }
  }
  return out;
}

}  // namespace flyx::plan
