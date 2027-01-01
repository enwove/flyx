// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/va_slabs.h"

#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <iterator>

namespace flyx::cuda::paged {

VaSlabs::~VaSlabs() {
  for (const Slab& slab : slabs_) (void)vmm::driver().free_va(slab.base, slab.bytes);
}

uintptr_t VaSlabs::take(size_t bytes) {
  const size_t need = vmm::round_up(bytes, granule_);
  if (need == 0) return 0;
  for (Slab& slab : slabs_) {
    for (auto it = slab.free.begin(); it != slab.free.end(); ++it) {
      const auto [offset, room] = *it;
      if (room < need) continue;
      slab.free.erase(it);
      if (room > need) slab.free.emplace(offset + need, room - need);
      return slab.base + offset;
    }
  }
  Slab slab;
  slab.bytes = std::max(need, vmm::round_up(size_t(64) << 30, granule_));
  slab.base = vmm::reserve_most(&slab.bytes, need, granule_, vmm::reserve);
  if (slab.bytes > need) slab.free.emplace(need, slab.bytes - need);
  slabs_.push_back(std::move(slab));
  return slabs_.back().base;
}

void VaSlabs::give_back(uintptr_t va, size_t bytes) noexcept {
  for (Slab& slab : slabs_) {
    if (va < slab.base || va >= slab.base + slab.bytes) continue;
    size_t lo = size_t(va - slab.base), hi = lo + vmm::round_up(bytes, granule_);
    auto next = slab.free.lower_bound(lo);
    if (next != slab.free.end() && next->first == hi) {
      hi += next->second;
      next = slab.free.erase(next);
    }
    if (next != slab.free.begin()) {
      const auto before = std::prev(next);
      if (before->first + before->second == lo) {
        lo = before->first;
        slab.free.erase(before);
      }
    }
    slab.free.emplace(lo, hi - lo);
    return;
  }
}

}  // namespace flyx::cuda::paged
