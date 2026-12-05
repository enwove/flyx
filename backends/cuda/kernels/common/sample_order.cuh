// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Sampling's order of a row's logits (ops/sampling/sampling.h) as the kernels compute it: z = (logit - max) / T, its
// key, the least logit of a key, and a block's descending sort.  One definition for the kernels that must agree on
// which logits a row keeps: k_sample (sampling.cu) and the certified head's certificate (head_cert.cu).
#pragma once

#include <cstdint>

#include "ops/sampling/sampling.h"

namespace flyx::cuda {

__device__ __forceinline__ uint32_t zkey(float z) { return ops::float_key(__float_as_uint(z)); }

// Keep a precomputed reciprocal on ordinary rows. Subnormal temperatures can have an infinite reciprocal,
// even when the centered logit is zero or just one temperature below the maximum.
__device__ __forceinline__ float scaled_logit(float delta, float temperature, float inverse) {
  return isinf(inverse) ? __fdiv_rn(delta, temperature) : delta * inverse;
}

// Bitonic sort (descending) of n2 (a power of two) floats in shared memory, by the block.
__device__ inline void bitonic_desc(float* a, int n2) {
  for (int size = 2; size <= n2; size <<= 1)
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      __syncthreads();
      for (int i = threadIdx.x; i < n2 / 2; i += blockDim.x) {
        const int lo = 2 * i - (i & (stride - 1));
        const int hi = lo + stride;
        const bool desc = (lo & size) == 0;
        const float x = a[lo], y = a[hi];
        if ((x < y) == desc) {
          a[lo] = y;
          a[hi] = x;
        }
      }
    }
  __syncthreads();
}

// The least logit whose z has a key of at least `key` (z is monotone in the logit): bisection on the keys from -inf
// to `hi` (whose z has such a key).
__device__ inline float least_logit_at(uint32_t key, float hi, float m, float T, float invT) {
  auto from_key = [](uint32_t k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : (0u - k)); };
  uint32_t lo = ops::float_key(__float_as_uint(-INFINITY)), up = ops::float_key(__float_as_uint(hi));
  while (lo < up) {
    const uint32_t mid = lo + (up - lo) / 2;
    if (zkey(scaled_logit(from_key(mid) - m, T, invT)) >= key) up = mid;
    else lo = mid + 1;
  }
  return from_key(lo);
}

}  // namespace flyx::cuda
