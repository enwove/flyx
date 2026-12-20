// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The rmsnorm kernels' rows and values (rows.cu), for the kernels that norm rows in their order (moe_sum_norm.cu,
// norm_nvfp4.cu).
#pragma once

#include "backends/cuda/kernels/common/device.cuh"

namespace flyx::cuda {

// One row per block (512 threads).  Cache up to kNormCache elements and weights per thread (16 * 512 = 8192,
// covering hidden sizes up to 8192 such as Muse 30B's 6656 and 70B's 8192 in registers with zero second-pass DRAM
// reads of x or w; even so moe_sum_norm.cu's 1024-wide float4 loop divides cleanly).
constexpr int kNormCache = 16;

// A row's 1 / rms in block_sum's exact order for blocks of 512 threads, each thread its values tid, tid + 512, ...:
// the first kNormCache of them loaded in parallel with their weights (xv, wv), then the rest.  Every rmsnorm kernel
// takes the same order: same bits.
template <class TIn>
__device__ __forceinline__ float rms_inv(const TIn* xr, const float* w, int n, float eps, float (&xv)[kNormCache],
                                         float (&wv)[kNormCache]) {
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = threadIdx.x + u * 512;
    if (i < n) xv[u] = in_value(xr + i), wv[u] = w[i];
  }
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < kNormCache; ++u)
    if (threadIdx.x + u * 512 < n) ss = __fmaf_rn(xv[u], xv[u], ss);
  for (int i = threadIdx.x + kNormCache * 512; i < n; i += 512) {
    const float v = in_value(xr + i);
    ss = __fmaf_rn(v, v, ss);
  }
  return rsqrtf(block512_sum(ss) / n + eps);
}

// RoundProduct: the product rounded to float32 whatever the kernel takes from it next.  One that goes on to split the
// value into bf16 parts could otherwise fuse this product with the first part's subtraction, and the generic layer
// splits the float32 value it stored (numerics.md, rule 2).
template <bool RoundProduct = false>
__device__ __forceinline__ float rms_value(float x, float inv, float offset, float w) {
  const float unit = x * inv, gain = offset + w;
  if constexpr (RoundProduct) return __fmul_rn(unit, gain);
  else return unit * gain;
}

}  // namespace flyx::cuda
