// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The state of the prefill attention kernels' online softmax between two windows of keys, as they load and store it.  A
// warp holds 16 query rows of one head: a thread the rows g and g + 8 (its halves; g = lane / 4) and, of every 8 output
// columns, 2 t and 2 t + 1 (t = lane % 4), as the tensor cores' accumulators lie.
#pragma once

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/launchers/attention.cuh"

namespace flyx::cuda {

// A window's softmax state (FlashWindow) of a warp's rows wrow0 + g and + 8 of head h, as the warp
// holds it: the maximum (the same in the four lanes of a row), each lane's sum,
// and the lane's output columns 8 n + 2 t (+1).  Exact both ways, so the windows give one pass's bits.  A warp with
// some of a head's `full` columns (k_flash_prefill512's halves): its own from 8 n0 on, the header only if `header`.
template <int NT>
__device__ __forceinline__ void flash_state(bool store, float* state, int nh, int h, int wrow0, int rows, int g, int t,
                                            float (&o)[NT][4], float (&m)[2], float (&l)[2], int n0 = 0,
                                            int full = NT * 8, bool header = true) {
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = wrow0 + g + 8 * half;
    if (row >= rows) continue;
    float* p = state + (size_t(row) * nh + h) * kFlashStateFloats(full);
    if (store) {
      if (header && t == 0) p[0] = m[half];
      if (header) p[1 + t] = l[half];
    } else {
      m[half] = p[0];
      l[half] = p[1 + t];
    }
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float& x = p[8 + (n0 + n) * 8 + 2 * t + e];
        if (store) x = o[n][2 * half + e];
        else o[n][2 * half + e] = x;
      }
  }
}

}  // namespace flyx::cuda
