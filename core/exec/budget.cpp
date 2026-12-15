// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/budget.h"

#include <algorithm>

namespace flyx::plan {

namespace {

uint64_t unmapped_host(const flyx_seq_size& s) {
  return s.host > s.host_mapped ? s.host - s.host_mapped : 0;
}

}  // namespace

SessionPlan plan_for_capacity(const flyx_backend_api* api, flyx_bmodel* bm, const SessionPlan& full, int capacity,
                              uint64_t device_room, uint64_t host_room, uint64_t host_pageable_room) {
  if (capacity <= 0 || capacity >= full.layout.max_ctx) return full;
  SessionPlan short_plan{full.layout, {}, full.sizing_epoch};
  short_plan.layout.max_ctx = capacity;
  auto& size = short_plan.size;
  if (api->kv_pool_usage) short_plan.layout.paged_kv = FLYX_PAGED_KV_SESSION;
  if (api->seq_size(bm, &short_plan.layout, &size) != 0) return full;
  // Compare like-for-like leases. Full capacity already excludes shared pool pages.
  if (api->kv_pool_usage && (size.paged || size.demand_device))
    size.device = session_device_bill(size, true);
  if (full.layout.method == FLYX_KV_AUTO &&
      (std::min(size.strata_from, capacity) != std::min(full.size.strata_from, capacity) ||
       (capacity > full.size.strata_from && size.copies != full.size.copies))) return full;
  if (full.layout.method == FLYX_KV_STRATA && size.copies != full.size.copies) return full;
  if (size.device > std::min(device_room, full.size.device) || size.host > std::min(host_room, full.size.host) ||
      size.host_mapped > size.host ||
      unmapped_host(size) > std::min(host_pageable_room, unmapped_host(full.size)))
    return full;
  return short_plan;
}

}  // namespace flyx::plan
