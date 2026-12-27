// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the prompt pass kernels on FP8 tensor cores share (KernelOptions::flash_fp8: k_flash_gqa_fp8, k_dsa_fp8 and
// k_rel_flash_prefill_far_fp8): the product, the roundings to e4m3 and the bounds that keep binary16 sums finite.
#pragma once

#include <cuda_fp8.h>

#include <cstdint>

namespace flyx::cuda {

// A query is multiplied by the power of two that takes its norm to at most kE4m3QueryNorm, then rounded to e4m3: a
// key's e4m3 bytes have a norm of at most 16 x 448 (head dims up to 256), so (8 + its rounding) x 16 x 448 < 65504 and
// no partial sum of a score leaves binary16.
constexpr float kE4m3QueryNorm = 8.f;
// A tile's p times the value scales is scaled to add up to kE4m3ProbSum before its rounding to e4m3: (128 + its
// rounding) x 448 < 65504, and a key that carries a share of the tile's mass keeps e4m3's precision.
constexpr float kE4m3ProbSum = 128.f;
// A tile whose p v-scale sum is below it adds nothing (its inverse stays finite).
constexpr float kE4m3ProbFloor = 1e-30f;

// D += A B on mma.m16n8k32: e4m3 inputs, binary16 accumulators two to a register.
__device__ __forceinline__ void mma_e4m3_sum16(uint32_t* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(c[0]), "+r"(c[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
  (void)c, (void)a, (void)b;
  __trap();
#endif
}

// Four values as e4m3 bytes (nearest, saturated to 448), the first in the lowest.
__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

// A query of squared norm n2: *fit, the power of two 2^k it is multiplied by before its rounding (|q| 2^k <=
// kE4m3QueryNorm, k = 3 - floor((e + 2) / 2) for n2 in [2^e, 2^(e + 1))), and *unit, what its products with the keys
// are multiplied by to undo it, with the score's scale and log2(e).
__device__ __forceinline__ void e4m3_query_fit(float n2, float scale, float* fit, float* unit) {
  const int e = int((__float_as_uint(n2) >> 23) & 0xFFu) - 127;  // n2 < 2^(e + 1)
  const int k = max(min(3 - ((e + 2) >> 1), 100), -100);
  *fit = __int_as_float((k + 127) << 23);
  *unit = scale * 1.4426950408889634f * __int_as_float((127 - k) << 23);
}

}  // namespace flyx::cuda
