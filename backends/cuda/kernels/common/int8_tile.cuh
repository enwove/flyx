// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the int8 tile kernels (32-wide steps of K on mma.m16n8k32) share: the order a warp's rows and columns read their
// scales in.
#pragma once

#include "backends/cuda/kernels/common/device.cuh"

namespace flyx::cuda {

// A warp's 16 MI rows in the order of their scales' reads: lane group g's rows (g, g + 8 of each 16) together.
template <int MI>
__device__ __forceinline__ int row_slot(int r) {
  const int o = r % (16 * MI);
  return r - o + (o & 7) * 2 * MI + (o >> 3);
}
// A warp's 8 NI columns likewise: lane t's (2 t, 2 t + 1 of each 8) together.
template <int NI>
__device__ __forceinline__ int col_slot(int c) {
  const int o = c % (8 * NI);
  return c - o + ((o & 7) >> 1) * 2 * NI + (o >> 3) * 2 + (o & 1);
}
// n floats from shared memory at p (16-byte aligned when n % 4 == 0, else 8-byte).
template <int n>
__device__ __forceinline__ void lds_floats(const float* p, float* v) {
  if constexpr (n % 4 == 0) {
#pragma unroll
    for (int i = 0; i < n; i += 4) {
      const float4 q = *reinterpret_cast<const float4*>(p + i);
      v[i] = q.x, v[i + 1] = q.y, v[i + 2] = q.z, v[i + 3] = q.w;
    }
  } else {
#pragma unroll
    for (int i = 0; i < n; i += 2) {
      const float2 q = *reinterpret_cast<const float2*>(p + i);
      v[i] = q.x, v[i + 1] = q.y;
    }
  }
}

}  // namespace flyx::cuda
