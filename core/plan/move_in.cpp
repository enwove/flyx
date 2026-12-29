// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/move_in.h"

#include "core/plan/hardware_speeds.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/pass_timing.h"

namespace flyx::plan {

using interfaces::ResourceManifest;
using interfaces::ResourceObject;

uint64_t move_in_granule_bytes(const std::optional<VmmCostModel>& vmm, uint64_t held_granule_bytes) {
  if (vmm && vmm->valid()) return vmm->granule_bytes;
  return held_granule_bytes > 0 ? held_granule_bytes : (2ull << 20);
}

MoveInCost count_move_in(const ResourceManifest& m, const WalkPlan& wp, const std::vector<uint8_t>& source,
                         const std::vector<uint8_t>& must_be_resident, const MoveInCost& outside,
                         uint64_t granule_bytes, bool packed) {
  MoveInCost c = outside;  // residents outside the manifest leave under every candidate
  c.ms = 0.0;
  const bool source_known = source.size() == m.objects.size();
  for (const ResourceObject& o : m.objects) {
    if (!is_weight_object_kind(o.kind) || o.bytes == 0 || o.id < 0) continue;
    const size_t id = size_t(o.id);
    if (id < must_be_resident.size() && must_be_resident[id] != 0) continue;  // session-permanent: never moves
    const uint8_t src = source_known ? source[id] : kMoveInUnknown;
    if (src == kMoveInUnpriced || src == kMoveInDisk) continue;
    if (src == kMoveInUnknown) {
      c.unknown_bytes += o.bytes;
      c.estimated = true;
    }
    const bool resident = id < wp.keep.size() && wp.keep[id] == Keep::resident;
    const bool on_device = src == kMoveInDeviceCopy || src == kMoveInDeviceOnly;
    if (resident && !on_device) {
      const bool pageable = (id < wp.host_pageable.size() && wp.host_pageable[id] != 0) ||
                            (id < wp.host_tier.size() && wp.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE));
      (pageable ? c.h2d_pageable_bytes : c.h2d_pinned_bytes) += o.bytes;
      if (!packed) c.map_granules += ceil_granules(o.bytes, granule_bytes);
      ++c.entered_objects;
    } else if (!resident && on_device) {
      c.leave_bytes += o.bytes;
      if (!packed) c.unmap_granules += ceil_granules(o.bytes, granule_bytes);
      if (src == kMoveInDeviceOnly) {
        // paged_runtime saves a single-copy retiree whole to its host tier; it may move less (estimate)
        const bool pageable = (id < wp.host_pageable.size() && wp.host_pageable[id] != 0) ||
                              (id < wp.host_tier.size() && wp.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE));
        (pageable ? c.d2h_pageable_bytes : c.d2h_bytes) += o.bytes;
        c.estimated = true;
      }
      ++c.left_objects;
    }
  }
  if (packed) {
    // Shared pre-mapped phase pool: entering weights reuse granules already mapped for leaving weights, and
    // leaving weights do not unmap pool granules across phases (plan_translate.cpp keeps the pool mapped at
    // max(cur_mapped_pool, this_phase_need, other_phase_need)). Only net growth maps granules.
    const uint64_t enter_bytes = c.h2d_pinned_bytes + c.h2d_pageable_bytes;
    c.map_granules = enter_bytes > c.leave_bytes ? ceil_granules(enter_bytes - c.leave_bytes, granule_bytes) : 0;
    c.unmap_granules = 0;
  }
  return c;
}

double price_move_in_ms(const MoveInCost& cost, const HardwareSpeeds& speeds) {
  TransitionBytes tr{};
  tr.h2d_pinned_bytes = cost.h2d_pinned_bytes;
  tr.h2d_pageable_bytes = cost.h2d_pageable_bytes;
  tr.d2h_bytes = cost.d2h_bytes;  // vmm_granules stays 0: map and unmap are priced apart below
  tr.d2h_pageable_bytes = cost.d2h_pageable_bytes;
  tr.stage_ring_alloc_bytes = cost.stage_ring_alloc_bytes;
  double ms = speeds.price_transition_components(tr).total_ms;
  if (speeds.vmm && speeds.vmm->valid()) {
    ms += double(cost.map_granules) * (speeds.vmm->map_ms_per_granule + speeds.vmm->access_ms_per_granule) +
          double(cost.unmap_granules) * speeds.vmm->unmap_ms_per_granule;
  }
  return ms;
}

double price_move_in_ms(const MoveInCost& cost, const PrefillStepSpeeds& speeds) {
  // The rates price_walk_pass hands the same pricer, inverting build_step_speeds_from_hardware's fallbacks.
  HardwareSpeeds hs;
  hs.pcie_h2d_bytes_per_ms = speeds.pcie_h2d_bytes_per_ms;
  hs.pcie_d2h_bytes_per_ms = speeds.pcie_d2h_bytes_per_ms;
  hs.stage_bytes_per_ms = speeds.stage_bytes_per_ms;
  const double decode_copy = speeds.decode_pageable_copy_bytes_per_ms;
  hs.decode_copy_bytes_per_ms = decode_copy > 0.0 ? decode_copy : speeds.stage_bytes_per_ms;
  hs.host_pin_alloc_bytes_per_ms = speeds.host_pin_alloc_bytes_per_ms;
  hs.vmm = speeds.vmm;
  return price_move_in_ms(cost, hs);
}

}  // namespace flyx::plan
