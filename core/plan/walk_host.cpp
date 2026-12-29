// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/walk_host.h"

#include <algorithm>
#include <array>

#include "core/plan/manifest_objects.h"

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::ResourceObject;

HostCopies::HostCopies(const WalkIndex& index, const WalkPlan& plan, const WalkOptions& options)
    : index_(index), plan_(plan), options_(options), objects_(index.manifest().objects.size()) {}

bool HostCopies::pageable(size_t id) const {
  if (!plan_.host_tier.empty() && plan_.host_tier[id] != int8_t(FLYX_RES_HOST_UNSPECIFIED)) {
    return plan_.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE);
  }
  return !plan_.host_pageable.empty() && plan_.host_pageable[id] != 0;
}

void HostCopies::Steps::add(int from, int to) {
  first = any() ? std::min(first, from) : from;
  last = std::max(last, to);
}

void HostCopies::holds(size_t id, const ByteSpans& spans) {
  for (const ByteSpan& s : spans) add_span(objects_[id].held, s.first, s.second);
}

// Persistent state objects (e.g. 262K/1M kv_exact or kv_draft during a 32K prefill/decode) only commit the sparse host
// granules actually touched (matching ObjectTable::ensure_host_backing_range) across ALL placements (streamed,
// host_read, and resident host mirrors), rather than full max_ctx VA capacity.
uint64_t HostCopies::bytes_of(size_t id, uint64_t granule) const {
  const ResourceObject& o = index_.manifest().objects[id];
  if (!o.persistent || is_weight_object_kind(o.kind)) return o.bytes;
  if (plan_.keep[id] == Keep::streamed && !objects_[id].held.empty()) {
    return granule_union_bytes(objects_[id].held, granule, o.bytes);
  }
  return index_.committed_bytes(id, granule);
}

// A persistent object's and a weight's host copy live for the whole pass: their backing exists before step 0 and is
// never freed inside it.  Any other object's lives from its first write-back (when the host copy materializes) to its
// last pull (after which the device copy is final); one never written back was there before its first pull.
HostCopies::Steps HostCopies::life_of(size_t id, int n_steps) const {
  const ResourceObject& o = index_.manifest().objects[id];
  if (o.persistent || is_weight_object_kind(o.kind)) return {0, n_steps - 1};
  const Object& h = objects_[id];
  if (h.write_backs.any()) return {h.write_backs.first, std::max(h.pulls.last, h.write_backs.last)};
  return h.pulls.any() ? h.pulls : h.uses;
}

void HostCopies::measure(WalkResult& r) const {
  const size_t n = r.steps.size();
  if (n == 0) return;
  const uint64_t granule = options_.vmm.has_value() ? options_.vmm->granule_bytes : options_.held_granule_bytes;
  // What starts and ends at each step, pinned by kind.
  std::vector<std::array<int64_t, 12>> pinned(n + 1);
  std::vector<int64_t> pageable_change(n + 1, 0);
  for (const ResourceObject& o : index_.manifest().objects) {
    const size_t id = size_t(o.id);
    if (!objects_[id].needed || o.bytes == 0) continue;
    const uint64_t bytes = bytes_of(id, granule);
    // The plain sum, for callers that need the ever-touched total; pinned-pool sizing and fit checks use the peak.
    r.host_bytes_ever_needed += bytes;
    const Steps life = life_of(id, int(n));
    if (!life.any()) continue;
    if (!o.persistent && !is_weight_object_kind(o.kind)) {
      r.steps[size_t(life.last)].release_host.push_back({o.id, 0, o.bytes, 0});
    }
    if (!pageable(id)) {
      pinned[size_t(life.first)][size_t(o.kind)] += int64_t(bytes);
      pinned[size_t(life.last) + 1][size_t(o.kind)] -= int64_t(bytes);
      continue;
    }
    r.pageable_bytes += bytes;  // sits in pageable RAM; staged through the pinned ring / pageable decode gather
    if (!plan_.host_file_backed.empty() && plan_.host_file_backed[id] != 0) continue;
    r.private_pageable_bytes += bytes;
    pageable_change[size_t(life.first)] += int64_t(bytes);
    pageable_change[size_t(life.last) + 1] -= int64_t(bytes);
  }
  // The staging ring lives for the whole pass, counted under staging.
  pinned[0][size_t(ObjectKind::staging)] += int64_t(r.stage_ring_bytes);

  std::array<uint64_t, 12> now{};
  int64_t pageable_now = 0;
  for (size_t s = 0; s < n; ++s) {
    uint64_t total = 0;
    for (size_t k = 0; k < now.size(); ++k) total += now[k] += uint64_t(pinned[s][k]);
    if (total > r.host_peak_bytes) {
      r.host_peak_bytes = total;
      r.host_peak_step = int(s);
      r.host_peak_by_kind = now;
    }
    pageable_now += pageable_change[s];
    r.host_pageable_peak_bytes = std::max(r.host_pageable_peak_bytes, uint64_t(pageable_now));
  }
}

}  // namespace flyx::plan
