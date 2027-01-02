// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/plan_request.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <unordered_set>
#include <utility>

#include "core/plan/manifest_objects.h"

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

uint64_t compute_plan_layout_hash(const ResourceManifest& manifest, const WalkPlan& wp, const HandPlanShape& shape,
                                  int phase, uint32_t active_classes_mask, bool kv_indexed) {
  const int eff_pass_rows = (shape.pass_rows > 0 && shape.pass_rows < shape.rows) ? shape.pass_rows : shape.rows;
  uint64_t h = 14695981039346656037ull;
  h = fnv1a_mix(h, uint64_t(phase));
  h = fnv1a_mix(h, uint64_t(active_classes_mask));
  h = fnv1a_mix(h, uint64_t(kv_indexed ? 1 : 0));
  h = fnv1a_mix(h, uint64_t(int(shape.order)));
  h = fnv1a_mix(h, uint64_t(eff_pass_rows));
  h = fnv1a_mix(h, uint64_t(shape.sub_rows));
  h = fnv1a_mix(h, uint64_t(wp.pull_ahead));
  h = fnv1a_mix(h, uint64_t(wp.stage_ahead));
  if (wp.disable_own_graphs) h = fnv1a_mix(h, 0x6469736f776e6772ull);
  for (const auto& split : wp.cold_splits)
    for (uint32_t v : std::bit_cast<std::array<uint32_t, 10>>(split)) h = fnv1a_mix(h, v);
  for (size_t i = 0; i < manifest.objects.size() && i < wp.keep.size(); ++i) {
    h = fnv1a_mix(h, object_key_of(manifest.objects[i]));
    h = fnv1a_mix(h, uint64_t(wp.keep[i]));
    if (i < wp.compute_target.size()) h = fnv1a_mix(h, uint64_t(wp.compute_target[i]));
    if (i < wp.host_pageable.size()) h = fnv1a_mix(h, uint64_t(wp.host_pageable[i]));
    if (i < wp.host_tier.size()) h = fnv1a_mix(h, uint64_t(uint8_t(wp.host_tier[i])));
    if (i < wp.ownership.size()) h = fnv1a_mix(h, uint64_t(wp.ownership[i]));
    if (i < wp.hold_between_uses.size()) h = fnv1a_mix(h, uint64_t(wp.hold_between_uses[i]));
  }
  return h;
}

void UnifiedPlan::update_pinned_reads(KeySet& pinned) const {
  pinned.insert(host_read_keys.begin(), host_read_keys.end());
  if (!manifest) return;
  for (const auto& o : manifest->objects)
    if (pageable_host_read(walk_plan, size_t(o.id))) pinned.erase(object_key_of(o));
}

uint64_t weight_bytes_off_gpu(const UnifiedPlan& plan) {
  uint64_t bytes = 0;
  for (const ResourceObject& o : plan.manifest->objects) {
    if (!is_weight_object_kind(o.kind)) continue;
    if (o.id < 0 || size_t(o.id) >= plan.walk_plan.keep.size() || plan.walk_plan.keep[size_t(o.id)] != Keep::resident)
      bytes += o.bytes;
  }
  return bytes;
}

bool holds_every_weight(const UnifiedPlan& plan) {
  if (!plan.ok) return false;
  if (plan.manifest) return weight_bytes_off_gpu(plan) == 0;
  return std::all_of(plan.layers.begin(), plan.layers.end(), [](const LayerResidency2D& l) {
    return l.dense_on_device && l.resident_experts >= l.total_experts;
  });
}

bool holds_every_layer(const UnifiedPlan& plan) {
  if (!plan.ok || !plan.manifest) return false;
  for (const ResourceObject& o : plan.manifest->objects) {
    if (o.bytes == 0 || !(o.kind == ObjectKind::dense_weights || o.kind == ObjectKind::expert_group ||
                          o.kind == ObjectKind::head_weights))
      continue;
    if (size_t(o.id) >= plan.walk_plan.keep.size() || plan.walk_plan.keep[size_t(o.id)] != Keep::resident) return false;
  }
  return true;
}

bool rounds_share_launch(const UnifiedPlan& plan) {
  return plan.ok && rounds_share_launch(plan.walk_plan, plan.walk_result);
}

uint32_t round_graph_bits(const UnifiedPlan& plan) {
  return plan.ok && plan.manifest ? round_graph_bits(*plan.manifest, plan.walk_plan, plan.walk_result) : 0u;
}

uint64_t RuntimeStateSnapshot::GraphRoom::lent(uint32_t round_graphs) const {
  const auto left = [](uint64_t room, uint64_t taken) { return room > taken ? room - taken : 0; };
  return ((round_graphs & FLYX_ROUND_GRAPHS_OWN) ? 0 : left(own, own_taken)) +
         ((round_graphs & FLYX_ROUND_GRAPHS_BATCH) ? 0 : left(batch, batch_taken));
}

uint64_t bytes_off_gpu(const UnifiedPlan& plan) {
  uint64_t bytes = 0;
  for (const ResourceObject& o : plan.manifest->objects) {
    const Keep keep = o.id >= 0 && size_t(o.id) < plan.walk_plan.keep.size() ? plan.walk_plan.keep[size_t(o.id)]
                                                                             : Keep::streamed;
    const bool off = o.kind == ObjectKind::kv_exact ? keep == Keep::streamed || keep == Keep::host_read
                     : is_weight_object_kind(o.kind) && o.kind != ObjectKind::embed_weights ? keep != Keep::resident
                                                                                     : false;
    if (off) bytes += o.bytes;
  }
  return bytes;
}

bool holds_weights_and_kv(const UnifiedPlan& plan) {
  return plan.ok && plan.manifest && !plan.kv_indexed && bytes_off_gpu(plan) == 0;
}

uint64_t exchange_vmm_granules(uint64_t added, uint64_t evicted, const HardwareSpeeds& speeds) {
  const uint64_t paired = std::min(added, evicted);
  const uint64_t net = added > evicted ? added - evicted : evicted - added;
  return ceil_granules(std::min<uint64_t>(paired, 64ull << 20) + net, granule_of(speeds.vmm));
}

namespace {
double move_leg_ms(const UnifiedPlan& from, const UnifiedPlan& to, const HardwareSpeeds& speeds,
                   const std::vector<DenseCpuFit>& fits, bool returning, uint64_t prepared_bytes = 0) {
  const auto resident = [](const UnifiedPlan& p, const ResourceObject& o) {
    return size_t(o.id) < p.walk_plan.keep.size() && p.walk_plan.keep[size_t(o.id)] == Keep::resident;
  };
  // The MLP bytes of a layer's dense weights the plan runs on the CPU (decode_ring_carried_bytes' rule), else 0.
  const auto cpu_mlp_bytes = [&](const UnifiedPlan& p, const ResourceObject& o) -> uint64_t {
    const WalkPlan& wp = p.walk_plan;
    const size_t id = size_t(o.id);
    if (o.kind != ObjectKind::dense_weights || o.owner.kind != OwnerKind::layer || !cpu_computes(wp, id)) return 0;
    for (const DenseCpuFit& f : fits)
      if (f.physical_layer == o.owner.index) return f.mlp_bytes;
    return 0;
  };
  // `from`'s weights by key: on the device, else whether in pageable memory; and whether the CPU runs their MLP.
  struct Place {
    bool resident, pageable, cpu_mlp;
  };
  std::unordered_map<uint64_t, Place> was;
  for (const ResourceObject& o : from.manifest->objects) {
    if (!is_weight_object_kind(o.kind)) continue;
    const size_t id = size_t(o.id);
    was[object_key_of(o)] = {resident(from, o), host_copy_pageable(from.walk_plan, id), cpu_mlp_bytes(from, o) > 0};
  }
  TransitionBytes tr{};
  uint64_t added = 0, evicted = 0, laid_out = 0;
  for (const ResourceObject& o : to.manifest->objects) {
    if (!is_weight_object_kind(o.kind)) continue;
    const auto it = was.find(object_key_of(o));
    if (it == was.end() || !it->second.cpu_mlp) laid_out += cpu_mlp_bytes(to, o);
    if (it == was.end()) continue;
    const bool held = resident(to, o);
    if (held && !it->second.resident) {
      (it->second.pageable ? tr.h2d_pageable_bytes : tr.h2d_pinned_bytes) += o.bytes;
      added += o.bytes;
    } else if (!held && it->second.resident) {
      evicted += o.bytes;
    }
  }
  // The outward leg priced map, access and unmap for the net growth. On return only the
  // exchange's temporary slack maps again. Only the net growth needed new physical handles.
  double handles_ms = 0.0;
  if (returning) {
    if (evicted > added && speeds.vmm && speeds.vmm->valid()) {
      const auto count = ceil_granules(evicted - added, speeds.vmm->granule_bytes);
      handles_ms = double(count) * speeds.vmm->create_release_ms_per_granule;
    }
    added = evicted = std::min(added, evicted);
  } else if (prepared_bytes && added > evicted && speeds.vmm && speeds.vmm->valid()) {
    const auto& vmm = *speeds.vmm;
    const auto credited = std::min(prepared_bytes / vmm.granule_bytes, ceil_granules(added - evicted, vmm.granule_bytes));
    // Creation and release were measured together. Only deduct the known mapping work.
    handles_ms = -double(credited) * (vmm.map_ms_per_granule + vmm.access_ms_per_granule);
  }
  tr.vmm_granules = exchange_vmm_granules(added, evicted, speeds);
  const double layout_ms =
      speeds.dense_cpu_repack_bytes_per_ms > 0.0 ? double(laid_out) / speeds.dense_cpu_repack_bytes_per_ms : 0.0;
  // The bind queues every copy, bounces the pageable ones through the CPU, then lays the MLPs out while the copy
  // engines run: the layout follows the bounce on the host and runs beside the copies on the link.
  const TransitionTiming t = speeds.price_transition_components(tr);
  const double copies_and_layout_ms =
      std::max({t.decode_copy_back_ms + t.kv_reload_ms, t.d2h_ms, t.cpu_bounce_ms + layout_ms});
  return copies_and_layout_ms + t.vmm_ms + handles_ms + t.stage_ring_alloc_ms + kLayoutGraphRecaptureMs;
}

}  // namespace

double layout_move_ms(const UnifiedPlan& from, const UnifiedPlan& to, const HardwareSpeeds& speeds,
                      const std::vector<DenseCpuFit>& fits) {
  return move_leg_ms(from, to, speeds, fits, false);
}

double layout_round_trip_ms(const UnifiedPlan& from, const UnifiedPlan& to, const HardwareSpeeds& speeds,
                            const std::vector<DenseCpuFit>& fits, uint64_t prepared_bytes) {
  return move_leg_ms(from, to, speeds, fits, false, prepared_bytes) + move_leg_ms(to, from, speeds, fits, true);
}

bool holds_all_of(const UnifiedPlan& a, const UnifiedPlan& b) {
  if (a.walk_plan.disable_own_graphs != b.walk_plan.disable_own_graphs) return false;
  const auto& sa = a.walk_plan.cold_splits;
  const auto& sb = b.walk_plan.cold_splits;
  if (sa.size() != sb.size() || (!sa.empty() && std::memcmp(sa.data(), sb.data(), sa.size() * sizeof(sa[0])) != 0))
    return false;
  using Place = std::tuple<Keep, uint8_t, int8_t>;  // kept as, run on, host copy's tier
  const auto place = [](const UnifiedPlan& p, const ResourceObject& o) {
    const WalkPlan& wp = p.walk_plan;
    const size_t id = size_t(o.id);
    return Place{id < wp.keep.size() ? wp.keep[id] : Keep{},
                 id < wp.compute_target.size() ? wp.compute_target[id] : uint8_t(0),
                 id < wp.host_tier.size() ? wp.host_tier[id] : int8_t(0)};
  };
  std::unordered_map<uint64_t, Place> in_a;
  for (const ResourceObject& o : a.manifest->objects)
    if (is_weight_object_kind(o.kind)) in_a.emplace(object_key_of(o), place(a, o));
  size_t matched = 0;
  for (const ResourceObject& o : b.manifest->objects) {
    if (!is_weight_object_kind(o.kind)) continue;
    const auto it = in_a.find(object_key_of(o));
    if (it == in_a.end()) return false;
    const Place in_b = place(b, o);
    const bool more_held = std::get<0>(it->second) == Keep::resident && std::get<0>(in_b) != Keep::resident;
    if (!more_held && it->second != in_b) return false;
    ++matched;
  }
  return matched == in_a.size();
}

}  // namespace flyx::plan
