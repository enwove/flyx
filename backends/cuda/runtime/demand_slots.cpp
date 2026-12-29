// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/demand_slots.h"

#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/pool_buf.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <utility>

namespace flyx::cuda {

void* alloc_demand(const flyx_bmodel* m, flyx_seq* s, const DemandPlane& p) {
  const size_t total = size_mul(size_t(p.slots), p.stride);
  const size_t granule = vmm_supported() ? vmm_granularity() : 0;
  if (s->capture_only || granule == 0 || total <= granule) return s->alloc<uint8_t>(total);
  const int group = std::max(1, p.group);
  if (s->dry) {
    s->dry_bytes = size_add(s->dry_bytes, vmm::round_up(total, granule));
    const size_t active =
        s->dry_demand_end > 0 ? demand_bytes(s->dry_demand_end, p.stride, p.slots, group, p.pad) : total;
    s->dry_demand_bytes = size_add(s->dry_demand_bytes, vmm::round_up(active, granule));
    return reinterpret_cast<void*>(uintptr_t(256));
  }
  flyx_seq::DemandBufEntry entry;
  entry.buf.reset(new VmmDemandBuf());
  void* ptr = entry.buf->reserve(/*device=*/-1, total, &s->demand_live, p.name,
                                 m->paged ? &m->paged->device_pool() : nullptr);
  entry.elem_stride = p.stride;
  entry.max_slots = p.slots;
  entry.group = group;
  entry.pad_slots = p.pad;
  entry.zero_on_grow = p.zero;
  s->demand_bufs.push_back(std::move(entry));
  return ptr;
}

}  // namespace flyx::cuda
