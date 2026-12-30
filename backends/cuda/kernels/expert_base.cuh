// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Where a kernel finds an expert group of its layer (ExpertGroupTable), which may still be on its way.
#pragma once

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/launchers/moe.cuh"

namespace flyx::cuda {

// A layer's copies with no chunk landing for so long are taken for not begun: CUDA does not promise that two launches
// run at once, and the kernel that waits may be what holds the copies up.  A chunk (4 KiB) takes about 1 us.
constexpr unsigned long long kArrivalStallNs = 50000;

// Group g's bytes, once the part of them gt's projection reads is there: at its base, or in its host copy, which holds
// the same bytes, where its copy has stalled.
__device__ __forceinline__ const uint8_t* expert_group_base(const ExpertGroupTable& gt, int g) {
  const uint8_t* const base = gt.group_base[g];
  if (!gt.arrivals.due) return base;
  const volatile uint32_t* const due = &gt.arrivals.due[g];
  uint32_t state = *due;
  if (!state) return base;
  const volatile uint32_t* const chunks = gt.arrivals.chunks;
  uint32_t landed = *chunks;
  for (unsigned long long since = global_ns(); state & gt.arrivals.part; state = *due) {
    __nanosleep(1000);
    if (const uint32_t now = *chunks; now != landed) landed = now, since = global_ns();
    else if (global_ns() - since > kArrivalStallNs) return gt.arrivals.hosts[g];
  }
  __threadfence();  // (the part's bytes were written before its bit was cleared)
  return base;
}

}  // namespace flyx::cuda
