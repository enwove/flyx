// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/decode_return.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "core/plan/hardware_speeds.h"
#include "core/plan/manifest_objects.h"

namespace flyx::plan {
namespace {

using interfaces::ObjectKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

double rate_or(double rate, double otherwise) { return rate > 0.0 && std::isfinite(rate) ? rate : otherwise; }

bool pageable_home(const WalkPlan& plan, size_t id) {
  return (id < plan.host_pageable.size() && plan.host_pageable[id] != 0) ||
         (id < plan.host_tier.size() && plan.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE));
}

// A weight decode keeps on the device and the pass does not.
struct DecodeOnlyWeight {
  uint64_t key = 0;  // the order they claim the pass's idle tail in
  uint64_t bytes = 0;
  bool read_by_pass = false;
  bool pageable = false;
};

// The shared pool's layout (zones 5/6/7): pageable decode weights and always-resident dense and head weights claim the
// high zone's room first, so they survive prefill untouched; then the weights the pass is done with earliest.
uint64_t tail_order(bool pageable, bool routed, int last_step, int id) {
  return (uint64_t(pageable ? 0 : 1) << 63) | (uint64_t(routed ? 1 : 0) << 62) |
         (uint64_t(int64_t(last_step) + 1) << 32) | uint64_t(uint32_t(id));
}

std::vector<int> last_uses(const ResourceManifest& m) {
  std::vector<int> last(m.objects.size(), -1);
  for (size_t s = 0; s < m.steps.size(); ++s) {
    for (const auto& u : m.steps[s].uses) {
      if (u.object >= 0 && size_t(u.object) < last.size()) last[size_t(u.object)] = int(s);
    }
  }
  return last;
}

}  // namespace

std::string price_decode_return(const ResourceManifest& manifest, const WalkPlan& plan, const WalkResult& walk,
                                const PrefillStepSpeeds& speeds, const DecodeTransitionContext& to, PassTiming* out) {
  const auto& decode_resident = to.decode_resident_in_other_phase;
  if (decode_resident.size() != manifest.objects.size()) {
    return "decode_resident_in_other_phase does not match manifest objects";
  }
  const uint64_t granule = speeds.vmm && speeds.vmm->granule_bytes > 0 ? speeds.vmm->granule_bytes
                           : to.held_granule_bytes > 0                 ? to.held_granule_bytes
                                                                       : (2ull << 20);
  const std::vector<int> last_use = last_uses(manifest);
  std::vector<DecodeOnlyWeight> weights;
  for (const ResourceObject& o : manifest.objects) {
    if (o.bytes == 0 || o.id < 0 || size_t(o.id) >= decode_resident.size()) continue;
    const size_t id = size_t(o.id);
    if (decode_resident[id] == 0 || (id < plan.keep.size() && plan.keep[id] == Keep::resident)) continue;
    if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state) {
      out->kv_reload_bytes += o.bytes;
    } else if (is_weight_object_kind(o.kind)) {
      out->decode_only_weight_bytes += o.bytes;
      const bool pageable = pageable_home(plan, id);
      const bool routed = o.kind == ObjectKind::expert_group || o.kind == ObjectKind::drafter_weights;
      weights.push_back({tail_order(pageable, routed, last_use[id], o.id), o.bytes, last_use[id] >= 0, pageable});
    }
  }
  std::sort(weights.begin(), weights.end(), [](const DecodeOnlyWeight& a, const DecodeOnlyWeight& b) {
    return a.key < b.key;
  });

  const uint64_t headroom =
      to.decode_held_peak_bytes > walk.held_peak_bytes ? to.decode_held_peak_bytes - walk.held_peak_bytes : 0;
  uint64_t tail = headroom;
  for (const DecodeOnlyWeight& w : weights) {
    const uint64_t mapped = ceil_granules(w.bytes, granule) * granule;
    if (w.read_by_pass && mapped <= tail) {
      tail -= mapped;
      out->tail_overlapped_decode_bytes += w.bytes;
    } else {
      (w.pageable ? out->non_overlappable_pageable_bytes : out->non_overlappable_pinned_bytes) += w.bytes;
    }
  }

  // HardwareSpeeds::price_transition_components is the one pricer of such a move (P9).
  HardwareSpeeds hs;
  hs.pcie_h2d_bytes_per_ms = speeds.pcie_h2d_bytes_per_ms;
  hs.pcie_d2h_bytes_per_ms = rate_or(speeds.pcie_d2h_bytes_per_ms, speeds.pcie_h2d_bytes_per_ms);
  hs.stage_bytes_per_ms = speeds.stage_bytes_per_ms;
  hs.decode_copy_bytes_per_ms = rate_or(speeds.decode_pageable_copy_bytes_per_ms, speeds.stage_bytes_per_ms);
  hs.vmm = speeds.vmm;
  if (out->non_overlappable_pageable_bytes > 0 && rate_or(hs.decode_copy_bytes_per_ms, 0.0) == 0.0) {
    return "stage_bytes_per_ms or decode_pageable_copy_bytes_per_ms must be positive for pageable decode copy-back";
  }
  TransitionBytes moved{};
  moved.h2d_pinned_bytes = out->non_overlappable_pinned_bytes;
  moved.h2d_pageable_bytes = out->non_overlappable_pageable_bytes;
  moved.kv_reload_bytes = out->kv_reload_bytes;
  if (speeds.vmm && speeds.vmm->valid()) {
    // The shared pre-mapped phase pool stays mapped across phase=0 <-> phase=1: returning to decode touches VMM only
    // for fixed-VA persistent K/V reloads and any net growth back up to decode_held_peak_bytes.
    const uint64_t weights_mapped =
        to.pack_resident_weights_in_pool
            ? headroom
            : moved.h2d_pinned_bytes + moved.h2d_pageable_bytes + walk.stream_arena_bytes;
    moved.vmm_granules = ceil_granules(weights_mapped + out->kv_reload_bytes, speeds.vmm->granule_bytes);
  }
  const TransitionTiming t = hs.price_transition_components(moved);
  out->decode_copy_back_ms = t.decode_copy_back_ms;
  out->kv_reload_ms = t.kv_reload_ms;
  out->transition_vmm_ms = t.vmm_ms;
  return "";
}

}  // namespace flyx::plan
