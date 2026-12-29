// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode layout's host memory: which copies are pinned (read in place, or copied by DMA) and which pageable (staged
// through the pinned ring), and which residents keep a copy at all.
#include <algorithm>
#include <cmath>

#include "core/plan/decode_layout.h"
#include "core/plan/decode_round_cost.h"
#include "core/plan/host_tier_allocator.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/request_walk.h"

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::ObjectLocation;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

namespace {

uint64_t host_granule(const DecodeTask& t) { return std::max<uint64_t>(t.problem.walk.held_granule_bytes, 2ull << 20); }

bool pinned_fits(const DecodeTask& t, const WalkResult& walked) {
  return walked.valid && t.budgets.pinned_cap().holds(walked.host_peak_bytes);
}

// Every copy pinned, but the weights where the caller keeps all of them in pageable memory.
void default_tiers(const DecodeTask& t, DecodeDraft* d) {
  WalkPlan& wp = d->walk;
  wp.compute_target.assign(t.objects(), FLYX_RES_COMPUTE_GPU);
  wp.host_pageable.assign(t.objects(), 0);
  wp.host_tier.assign(t.objects(), int8_t(FLYX_RES_HOST_NONE));
  for (const ResourceObject& o : t.manifest().objects) {
    const size_t id = size_t(o.id);
    if (wp.keep[id] == Keep::host_read) wp.compute_target[id] = FLYX_RES_COMPUTE_GPU_HOST_READ;
    if (wp.keep[id] == Keep::host_read || wp.keep[id] == Keep::streamed)
      d->set_host_tier(o.id, t.state().pageable_weights_only && is_weight_object_kind(o.kind));
  }
}

// What an indexed exact K/V plane in host memory is worth pinned: a round reads only the selected tokens of it (about
// 256 KiB to 1 MiB a layer) while it holds up to 1 GiB, and pinning it costs a map and an unmap of every granule.
struct KvPin {
  uint64_t active_bytes = 0;
  double read_bytes = 0.0;  // a round's
  double save_ms = 0.0;     // staging a pageable copy's reads, a round
  double map_ms = 0.0;      // the granules' mapping, spread over kv_pin_rounds
};
class KvPins {
 public:
  explicit KvPins(const DecodeTask& t) : t_(t), granule_(host_granule(t)) {
    const auto cycle_ms = [](const auto& vmm) {
      return vmm.map_ms_per_granule + vmm.unmap_ms_per_granule + vmm.access_ms_per_granule;
    };
    const HardwareSpeeds* sp = t.problem.req.speeds;
    if (sp && sp->vmm && sp->vmm->valid()) map_ms_per_granule_ = cycle_ms(*sp->vmm);
    else if (t.problem.walk.vmm && t.problem.walk.vmm->valid()) map_ms_per_granule_ = cycle_ms(*t.problem.walk.vmm);
  }

  bool priced() const { return map_ms_per_granule_ > 0.0; }
  KvPin of(const ResourceObject& o) const {
    KvPin pin;
    pin.active_bytes = t_.facts.index->committed_bytes(size_t(o.id), granule_);
    const double bytes_per_token = double(o.bytes) / double(std::max<int64_t>(t_.problem.capacity, 1));
    pin.read_bytes = double(t_.problem.selected_tokens) * bytes_per_token * double(t_.problem.rows);
    pin.save_ms = pin.read_bytes / t_.problem.stage_bytes_per_ms + kKvHostGatherCallbackMs;
    if (priced()) {
      const double granules = double(HostTierAllocator::round_up_granule(pin.active_bytes, granule_) / granule_);
      pin.map_ms = (granules * map_ms_per_granule_) / double(t_.problem.req.amortization.kv_pin_rounds);
    }
    return pin;
  }

 private:
  const DecodeTask& t_;
  uint64_t granule_;
  double map_ms_per_granule_ = 0.0;
};

bool is_indexed_kv(const DecodeTask& t, const ResourceObject& o) {
  return t.variant.kv_indexed && o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::visit && o.bytes > 0 &&
         t.facts.strata_visits.count(o.owner.index) != 0;
}

// A visit's K and V planes in host memory go to pageable memory together: the backend fetches the two alike.
void make_kv_pageable(const DecodeTask& t, const std::unordered_set<int>& visits, DecodeDraft* d) {
  if (visits.empty()) return;
  for (const ResourceObject& o : t.manifest().objects)
    if (o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::visit && d->host_read(o.id) &&
        visits.count(o.owner.index) != 0)
      d->set_host_tier(o.id, true);
}

// A plane whose pinning costs more than it saves over kv_pin_rounds (512K to 1M tokens on WDDM) is pageable whether or
// not the pinned budget has room for it.
void unpin_unprofitable_kv(const DecodeTask& t, const KvPins& pins, DecodeDraft* d) {
  if (!t.variant.kv_indexed || !pins.priced()) return;
  std::unordered_set<int> visits;
  for (const ResourceObject& o : t.manifest().objects) {
    if (!is_indexed_kv(t, o) || !d->host_read(o.id)) continue;
    const KvPin pin = pins.of(o);
    if (pin.save_ms <= pin.map_ms) visits.insert(o.owner.index);
  }
  make_kv_pageable(t, visits, d);
}

// Whether resident `id` is a slot rounds may replace.  Before the host tiers are fixed (the load's plan) the pack
// decides which residents keep a copy, and every one counts.
bool is_slot(const DecodeTask& t, const DecodeDraft& d, int id) {
  return !t.state().host_tiers_fixed ||
         (d.walk.ownership[size_t(id)] == OwnershipPolicy::keep_host_for_streaming && d.pinned(id));
}

// A cached layer's residents are its slots only with a pinned host copy, and its cold experts must stay where the GPU
// reads them in place (the backend seeds a layer on those alone, paged/expert_cache.cpp).  Once the host tiers are
// fixed, the cached layers take that pinned room first, the ones needing the least first, as far as the budget holds it
// beside what cannot spill to pageable memory (every layer where nothing caps pinned memory: a budget of 0).  Returns
// the layers that got it, whose cold experts the spill leaves pinned; one left out has no slots, and
// confirm_expert_caches drops it.
std::unordered_set<int> pin_slot_copies(const DecodeTask& t, DecodeDraft* d) {
  std::unordered_set<int> served;
  if (!t.state().host_tiers_fixed || d->caches.empty() || t.state().single_copy_experts) return served;
  const uint64_t granule = host_granule(t);
  const WalkResult base = t.walk(d->walk);
  uint64_t spillable = 0;  // the cold experts' pinned copies, which the spill may move to pageable memory
  for (const ResourceObject& o : t.manifest().objects)
    if (o.kind == ObjectKind::expert_group && d->host_read(o.id) && d->pinned(o.id))
      spillable += HostTierAllocator::round_up_granule(o.bytes, granule);
  struct Need {
    int layer = -1;
    uint64_t copies = 0, cold = 0;
    std::vector<int> ids;  // the residents that take a copy
  };
  std::vector<Need> needs;
  for (const auto& [layer, top_k] : d->caches) {
    const auto experts = t.facts.experts.find(layer);
    if (experts == t.facts.experts.end()) continue;
    Need need;
    need.layer = layer;
    bool cold_in_place = true;
    for (int id : experts->second) {
      const uint64_t bytes = HostTierAllocator::round_up_granule(t.object(id).bytes, granule);
      if (!d->resident(id)) {
        cold_in_place = cold_in_place && d->location(id) == ObjectLocation::host_read && d->pinned(id);
        need.cold += bytes;
        continue;
      }
      const uint64_t key = object_key_of(t.object(id));
      if (t.session_resident(t.object(id)) || t.state().pageable_weight(key) || is_slot(t, *d, id)) continue;
      need.copies += bytes;
      need.ids.push_back(id);
    }
    if (cold_in_place) needs.push_back(std::move(need));
  }
  std::sort(needs.begin(), needs.end(), [](const Need& a, const Need& b) {
    return a.copies + a.cold != b.copies + b.cold ? a.copies + a.cold < b.copies + b.cold : a.layer < b.layer;
  });
  uint64_t pinned = base.host_peak_bytes > spillable ? base.host_peak_bytes - spillable : 0;
  uint64_t ram = base.host_peak_bytes + base.pageable_bytes;
  if (d->walk.moves_off_device_in_other_phase.size() != t.objects())
    d->walk.moves_off_device_in_other_phase.assign(t.objects(), 0);
  for (const Need& need : needs) {
    if (!base.valid || !t.budgets.pinned_cap().holds(pinned + need.copies + need.cold) ||
        (t.budgets.ram_bytes != 0 && ram + need.copies > t.budgets.ram_bytes))
      break;
    pinned += need.copies + need.cold;
    ram += need.copies;
    served.insert(need.layer);
    for (int id : need.ids) {
      d->walk.ownership[size_t(id)] = OwnershipPolicy::keep_host_for_streaming;
      d->walk.moves_off_device_in_other_phase[size_t(id)] = 1;
      d->set_host_tier(id, false);
      d->slot_copies.push_back(id);
    }
  }
  return served;
}

template <class Which>
void drop_slot_copies(DecodeDraft* d, const Which& which) {
  std::erase_if(d->slot_copies, [&](int id) {
    if (!which(id)) return false;
    d->walk.ownership[size_t(id)] = OwnershipPolicy::single_copy;
    d->walk.moves_off_device_in_other_phase[size_t(id)] = 0;
    if (d->resident(id)) d->walk.host_tier[size_t(id)] = int8_t(FLYX_RES_HOST_NONE);
    return true;
  });
}

// What a round reads of each expert group in place, by the manifest's steps, scaled by its routes over a uniform part.
std::vector<double> expert_reads(const DecodeTask& t) {
  std::vector<double> reads(t.objects(), 0.0);
  for (const auto& st : t.manifest().steps) {
    for (const auto& u : st.uses) {
      if (u.object < 0 || size_t(u.object) >= t.objects()) continue;
      const ResourceObject& o = t.object(u.object);
      if (o.kind != ObjectKind::expert_group || o.owner.kind != OwnerKind::layer) continue;
      double bytes = double(u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
      if (const int total = t.facts.shares->total(o.owner.index); t.facts.has_heat && total > 0) {
        const double uniform = double(std::max<uint32_t>(o.expert_count, 1)) / double(total);
        if (uniform > 0.0) bytes = std::min(double(u.bytes), bytes * (t.facts.share[size_t(o.id)] / uniform));
      }
      reads[size_t(u.object)] += bytes;
    }
  }
  return reads;
}

// Moves the pinned copies that save a round the least per byte to pageable memory until the rest fit the pinned budget.
// Cold experts, indexed K/V and (where decode streams) dense weights compete on one scale: a round's milliseconds.
void spill_past_pinned_budget(const DecodeTask& t, const KvPins& pins, const std::unordered_set<int>& keep_pinned,
                              DecodeDraft* d) {
  const PinnedCap cap = t.budgets.pinned_cap();
  if (!cap.capped()) return;
  const WalkResult walked = t.walk(d->walk);
  if (!walked.valid || cap.holds(walked.host_peak_bytes)) return;
  const double stage_rate = t.problem.stage_bytes_per_ms;
  const std::vector<double> reads = expert_reads(t);
  DecodeTierRequest req;
  req.num_objects = t.objects();
  req.pinned_budget = cap;
  req.granule_bytes = host_granule(t);
  req.packed_boundary_granules_per_obj = 1;
  uint64_t candidate_bytes = 0, largest_dense = 0;
  const auto add = [&](const ResourceObject& o, uint64_t bytes, double read_bytes, double save_ms, int arena, int tie) {
    HostTierCandidate c;
    c.id = o.id;
    c.logical_bytes = bytes;
    c.aligned_granule_bytes = HostTierAllocator::round_up_granule(bytes, req.granule_bytes);
    c.access_bytes_per_pass = uint64_t(std::llround(read_bytes));
    c.pinned_benefit_ms = save_ms;
    c.arena_group = arena;
    c.tie_key = tie;
    req.candidates.push_back(c);
    candidate_bytes += bytes;
  };
  constexpr int kOwnAllocation = -1;  // outside the layers' packed expert arenas
  std::map<int, uint64_t> layer_expert_bytes;
  for (const ResourceObject& o : t.manifest().objects) {
    if (o.kind == ObjectKind::expert_group && o.bytes > 0) layer_expert_bytes[o.owner.index] += o.bytes;
    if (o.bytes == 0 || !d->host_read(o.id) || d->walk.host_pageable[size_t(o.id)] != 0) continue;
    if (o.kind == ObjectKind::expert_group) {
      if (keep_pinned.count(o.owner.index) != 0) continue;
      const double routed = double(t.facts.visits_of(o.owner.index)) * t.facts.share[size_t(o.id)];
      const double read = reads[size_t(o.id)] > 0.0 ? reads[size_t(o.id)] : routed * double(o.bytes);
      add(o, o.bytes, read, read / stage_rate + routed * double(t.problem.rows) * kExpertPageableLaunchMs,
          o.owner.index, int(o.expert_first));
    } else if (is_indexed_kv(t, o)) {
      const KvPin pin = pins.of(o);
      add(o, pin.active_bytes, pin.read_bytes, std::max(1e-9, pin.save_ms - pin.map_ms), kOwnAllocation, o.owner.index);
    } else if (is_dense_overflow(t, *d, o) && t.state().decode_streamed_weights) {
      // No kernel reads pageable memory in place: spilled, it is streamed, every visit's bytes staged through the ring.
      const double read = double(std::max(t.facts.dense_visits[size_t(o.id)], 1)) * double(o.bytes);
      add(o, o.bytes, read, std::max(1e-9, read / stage_rate), kOwnAllocation, o.id);
      largest_dense = std::max(largest_dense, o.bytes);
    }
  }
  req.arena_group_max_bytes.assign(layer_expert_bytes.begin(), layer_expert_bytes.end());
  // A spilled dense weight is staged through the pinned ring, pull_ahead + 1 slots of the largest one: room the pinned
  // copies leave it (the walk sizes the ring exactly; place_dense_paths' fix-up takes any rest).
  if (largest_dense > 0)
    req.pinned_budget = req.pinned_budget.less(largest_dense * uint64_t(std::max(d->walk.pull_ahead, 1) + 1));
  req.non_candidate_pinned_bytes =
      walked.host_peak_bytes > candidate_bytes ? walked.host_peak_bytes - candidate_bytes : 0;
  const DecodeTierResult answer = HostTierAllocator::solve_decode(req);
  std::unordered_set<int> spilled_kv;
  for (const HostTierCandidate& c : req.candidates) {
    if (!answer.is_pageable[size_t(c.id)]) continue;
    d->set_host_tier(c.id, true);
    const ResourceObject& o = t.object(c.id);
    if (o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::visit) spilled_kv.insert(o.owner.index);
  }
  make_kv_pageable(t, spilled_kv, d);
}

// Whether the backend keeps a cache on `layer` as the layout now is: enough residents rounds may replace, and every
// cold expert read in place from pinned memory.
bool keeps_cache(const DecodeTask& t, const DecodeDraft& d, int layer, int top_k) {
  const RuntimeStateSnapshot::ExpertCacheLayer* bounds = t.problem.cache_bounds(layer);
  const auto experts = t.facts.experts.find(layer);
  if (!bounds || experts == t.facts.experts.end()) return false;
  int64_t residents = 0, replaceable = 0;  // (a session's own residents keep no host copy: no slot's)
  for (int id : experts->second) {
    if (!d.resident(id)) {
      if (d.location(id) != ObjectLocation::host_read || !d.pinned(id)) return false;
      continue;
    }
    ++residents;
    if (!t.session_resident(t.object(id)) && is_slot(t, d, id)) ++replaceable;
  }
  const int64_t slots = std::min<int64_t>(
      std::max<int64_t>(0, replaceable - residents * bounds->fixed_percent / 100), bounds->most_slots);
  return residents < int64_t(experts->second.size()) && slots >= int64_t(top_k);
}

}  // namespace

void place_host_copies(const DecodeTask& t, DecodeDraft* d) {
  const KvPins pins(t);
  default_tiers(t, d);
  unpin_unprofitable_kv(t, pins, d);
  if (streams_every_dense_layer(t)) stream_every_dense_layer(t, d);
  const std::unordered_set<int> served = pin_slot_copies(t, d);
  spill_past_pinned_budget(t, pins, served, d);
}

// The stages since the residency may have taken a cached layer's residents or moved a cold expert to where the GPU does
// not read it in place, or the slots' copies may not fit the pinned budget after all.  Such a layer is planned without
// the cache: its misses are priced as any layer's, and its residents keep no copy for the cache's sake.
void confirm_expert_caches(const DecodeTask& t, DecodeDraft* d) {
  if (!d->slot_copies.empty() && !pinned_fits(t, t.walk(d->walk))) drop_slot_copies(d, [](int) { return true; });
  std::erase_if(d->caches, [&](const auto& c) { return !keeps_cache(t, *d, c.first, c.second); });
  drop_slot_copies(d, [&](int id) { return !d->resident(id) || d->caches.count(t.object(id).owner.index) == 0; });
}

// Where host memory holds every weight beside decode's other host state (32K to 256K contexts), the residents the next
// prompt pass moves off the device keep their host copies, rather than free 10 GiB of host memory only to write it back
// from the device then.  Under a tighter budget (384K to 1M) they stay the only copy and leave the room to host K/V.
WalkResult keep_host_mirrors(const DecodeTask& t, DecodeDraft* d) {
  const auto has_copy = [&](const ResourceObject& o, size_t, uint64_t key, const WalkPlan&) {
    // A weight packed as a single copy (an expert, or one the load seeded pageable) has none to keep; the same
    // ownership after a prompt pass frees any temporary spill.
    return !(t.state().single_copy_experts &&
             (o.kind == ObjectKind::expert_group || t.state().pageable_weight(key)));
  };
  const auto fits = [&](const WalkResult& r) {
    return pinned_fits(t, r) &&
           (t.budgets.ram_bytes == 0 || r.host_peak_bytes + r.pageable_bytes <= t.budgets.ram_bytes);
  };
  WalkResult walked;
  if (t.state().host_tiers_fixed &&
      try_keep_resident_host_mirrors(t.manifest(), *t.facts.index, t.problem.walk, t.state(), /*reset_moves_off=*/true,
                                     /*set_host_tiers=*/true, has_copy, fits, &d->walk, &walked))
    return walked;
  return t.walk(d->walk);
}

}  // namespace flyx::plan
