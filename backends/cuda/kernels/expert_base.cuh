// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Where a kernel finds an expert's weights: in its layer's own planes, or in its group's object (ExpertGroupTable),
// which may still be on its way.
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

// An expert's weights: the planes that hold it (its codes, its blocks' scales, a scale an expert: null, 1) and its
// place among their experts.
template <class Scale>
struct ExpertPlanes {
  const uint8_t* codes;
  const Scale* scales;
  const float* gains;
  int at;
  __device__ __forceinline__ float gain() const { return gains ? gains[at] : 1.f; }
};
template <class Scale>
__device__ __forceinline__ ExpertPlanes<Scale> group_planes(const ExpertGroupTable& gt, const uint8_t* base, int at) {
  return {base + gt.data_off, reinterpret_cast<const Scale*>(base + gt.scales_off),
          gt.has_rs ? reinterpret_cast<const float*>(base + gt.rs_off) : nullptr, at};
}
// Expert e of the layer: in its group where gt has a table, else in the layer's own planes.
template <class Scale>
__device__ __forceinline__ ExpertPlanes<Scale> expert_planes(const ExpertGroupTable& gt, int e, const uint8_t* codes,
                                                             const Scale* scales, const float* gains) {
  if (!gt.group_base) return {codes, scales, gains, e};
  const int g = e / gt.group_experts;
  return group_planes<Scale>(gt, expert_group_base(gt, g), e - g * gt.group_experts);
}
// Its up projection where gt_up has a table (codes null where not): in the same object as `gate`, the planes gt gave,
// where both tables name one, so that it is waited for once.
template <class Scale>
__device__ __forceinline__ ExpertPlanes<Scale> expert_up_planes(const ExpertGroupTable& gt,
                                                                const ExpertGroupTable& gt_up, int e,
                                                                const ExpertPlanes<Scale>& gate) {
  if (!gt_up.group_base) return {};
  const bool same = gt_up.group_base == gt.group_base && gt_up.group_experts == gt.group_experts;
  const int g = e / gt_up.group_experts;
  return group_planes<Scale>(gt_up, same ? gate.codes - gt.data_off : expert_group_base(gt_up, g),
                             e - g * gt_up.group_experts);
}

}  // namespace flyx::cuda
