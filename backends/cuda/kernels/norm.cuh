// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The rmsnorm kernels' rows and values (rows.cu), for the kernels that norm rows in their order (moe_sum_norm.cu).
#pragma once

#include "backends/cuda/kernels/common/device.cuh"

namespace flyx::cuda {

// One row per block (512 threads).  Cache up to kNormCache elements and weights per thread (10 * 512 = 5120,
// covering 27B's hidden size in registers with zero second-pass DRAM reads of x or w).
constexpr int kNormCache = 10;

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
