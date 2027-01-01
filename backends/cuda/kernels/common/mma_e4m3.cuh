// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the prompt pass kernels on FP8 tensor cores share (KernelOptions::flash_fp8: k_flash_gqa_fp8, k_dsa_fp8 and
// k_rel_flash_prefill_far_fp8): the product, the roundings to e4m3 and the bounds that keep binary16 sums finite.
#pragma once

#include <cuda_fp8.h>

#include <cstdint>

#include "backends/cuda/kernels/common/device.cuh"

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

// A query of CH chunks of 16 dims, of which the lane takes dims 4 t .. 4 t + 3 (from `q`; null: zeros), fitted
// (e4m3_query_fit) and rounded into its A fragments: words half and half + 2 of fragment(s) for dims 32 s .. + 15 and
// 32 s + 16 .. + 31.  The norm is the row's quad's: every lane of the warp calls it.
template <int CH, class Fragment>
__device__ __forceinline__ void e4m3_query_fragments(const float* q, int half, float scale, Fragment fragment,
                                                     float* fit, float* unit) {
  float4 v[CH];
  float n2 = 0.f;
#pragma unroll
  for (int c = 0; c < CH; ++c) {
    v[c] = q ? *reinterpret_cast<const float4*>(q + 16 * c) : make_float4(0.f, 0.f, 0.f, 0.f);
    n2 = __fmaf_rn(v[c].z, v[c].z, __fmaf_rn(v[c].w, v[c].w, n2));
    n2 = __fmaf_rn(v[c].x, v[c].x, __fmaf_rn(v[c].y, v[c].y, n2));
  }
  n2 += __shfl_xor_sync(0xffffffffu, n2, 1);
  n2 += __shfl_xor_sync(0xffffffffu, n2, 2);
  e4m3_query_fit(n2, scale, fit, unit);
#pragma unroll
  for (int c = 0; c < CH; ++c)
    fragment(c >> 1)[2 * (c & 1) + half] = pack_e4m3x4(v[c].x * *fit, v[c].y * *fit, v[c].z * *fit, v[c].w * *fit);
}

// The attention kernels' tiles of keys and of values, HD e4m3 bytes a row: 16-byte chunk c of row r lies at chunk
// c ^ (r & 7).  A thread holds a warp's query rows g and g + 8 (g = lane / 4) as the accumulators lie.

// c16[j] += Q K^T over dims 32 ks .. 32 ks + 31, the queries' fragment qa: keys 8 j + 2 t (+1), t = lane % 4, of rows g
// (the two in c16[j][0]) and g + 8.
template <int HD, int SG>
__device__ __forceinline__ void e4m3_add_key_products(uint32_t (&c16)[SG][2], const uint32_t* qa,
                                                      const unsigned char* keys, int ks, int lane) {
#pragma unroll
  for (int j = 0; j < SG; j += 2) {  // key groups j and j + 1 in one load: dims 32 ks .., 32 ks + 16 .. of each
    const int mi = lane >> 3, r = 8 * (j + (mi >> 1)) + (lane & 7), chunk = 2 * ks + (mi & 1);
    uint32_t b[4];
    ldmatrix_x4(b, keys + r * HD + 16 * (chunk ^ (r & 7)));
    mma_e4m3_sum16(c16[j], qa, b);
    mma_e4m3_sum16(c16[j + 1], qa, b + 2);
  }
}

// The two binary16 values of each accumulator, as floats: s[j] of rows g (0, 1) and g + 8 (2, 3).
template <int SG>
__device__ __forceinline__ void e4m3_products_to_f32(float (&s)[SG][4], const uint32_t (&c16)[SG][2]) {
#pragma unroll
  for (int j = 0; j < SG; ++j) {
    const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&c16[j][0]));
    const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&c16[j][1]));
    s[j][0] = x.x, s[j][1] = x.y, s[j][2] = y.x, s[j][3] = y.y;
  }
}

// A half's probabilities times their keys' value scales, s, scaled to add up to kE4m3ProbSum over the tile before their
// rounding (mass: the lane's share of their magnitudes' sum); what the products with the values, which are the cache's
// over `over`, are multiplied by to undo it.
template <int SG>
__device__ __forceinline__ float e4m3_fit_probs(float (&s)[SG][4], int half, float mass, float over) {
  mass = __fadd_rn(mass, __shfl_xor_sync(0xffffffffu, mass, 1));
  mass = __fadd_rn(mass, __shfl_xor_sync(0xffffffffu, mass, 2));
  const float fit = mass > kE4m3ProbFloor ? kE4m3ProbSum / mass : 0.f;
#pragma unroll
  for (int j = 0; j < SG; ++j)
#pragma unroll
    for (int e = 0; e < 2; ++e) s[j][2 * half + e] *= fit;
  return mass > kE4m3ProbFloor ? mass * (over / kE4m3ProbSum) : 0.f;
}

// The probabilities s as A fragments, one a 32 keys (key groups 4 h ..): rows g (0, 2) and g + 8 (1, 3), keys (2 t,
// 2 t + 1, 2 t + 8, 2 t + 9) and the same + 16.
template <int SG>
__device__ __forceinline__ void e4m3_prob_fragments(uint32_t (&pa)[SG / 4][4], const float (&s)[SG][4]) {
#pragma unroll
  for (int h = 0; h < SG / 4; ++h) {
    const float(*x)[4] = s + 4 * h;
    pa[h][0] = pack_e4m3x4(x[0][0], x[0][1], x[1][0], x[1][1]);
    pa[h][1] = pack_e4m3x4(x[0][2], x[0][3], x[1][2], x[1][3]);
    pa[h][2] = pack_e4m3x4(x[2][0], x[2][1], x[3][0], x[3][1]);
    pa[h][3] = pack_e4m3x4(x[2][2], x[2][3], x[3][2], x[3][3]);
  }
}

// P V for the 16 dims from 16 c on: `even` holds dims 16 c + 4 t + (0, 2), `odd` + (1, 3), each of rows g and g + 8.
// ldmatrix.trans of keys 8 i .. 8 i + 7 (lanes 8 i ..) of 32 leaves word i holding (key 8 i + 2 t, dims 2 g, 2 g + 1),
// (key 8 i + 2 t + 1, the same dims); bytes 0, 2, 4, 6 of two words are dim 2 g's B fragment, 1, 3, 5, 7 dim 2 g + 1's.
template <int HD, int PF>
__device__ __forceinline__ void e4m3_value_products(uint32_t (&even)[2], uint32_t (&odd)[2],
                                                    const uint32_t (&pa)[PF][4], const unsigned char* values, int c,
                                                    int lane) {
#pragma unroll
  for (int h = 0; h < PF; ++h) {
    const int key = 32 * h + lane;
    uint32_t rv[4];
    ldmatrix_x4_t(rv, values + key * HD + 16 * (c ^ (key & 7)));
    const uint32_t be[2] = {__byte_perm(rv[0], rv[1], 0x6420u), __byte_perm(rv[2], rv[3], 0x6420u)};
    const uint32_t bo[2] = {__byte_perm(rv[0], rv[1], 0x7531u), __byte_perm(rv[2], rv[3], 0x7531u)};
    mma_e4m3_sum16(even, pa[h], be);
    mma_e4m3_sum16(odd, pa[h], bo);
  }
}

// o[half][i] += those products times undo[half]: dim 16 c + 4 t + i of row g (half 0) or g + 8.
__device__ __forceinline__ void e4m3_add_products(float (&o)[2][4], const uint32_t (&even)[2], const uint32_t (&odd)[2],
                                                  const float (&undo)[2]) {
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const float2 ev = __half22float2(*reinterpret_cast<const __half2*>(&even[half]));
    const float2 od = __half22float2(*reinterpret_cast<const __half2*>(&odd[half]));
    o[half][0] = __fmaf_rn(ev.x, undo[half], o[half][0]);
    o[half][1] = __fmaf_rn(od.x, undo[half], o[half][1]);
    o[half][2] = __fmaf_rn(ev.y, undo[half], o[half][2]);
    o[half][3] = __fmaf_rn(od.y, undo[half], o[half][3]);
  }
}

// O += P V over a tile, 16 dims at a time.
template <int HD, int CH, int PF>
__device__ __forceinline__ void e4m3_add_values(float (&o)[CH][2][4], const uint32_t (&pa)[PF][4],
                                                const unsigned char* values, const float (&undo)[2], int lane) {
#pragma unroll
  for (int c = 0; c < CH; ++c) {
    uint32_t even[2] = {0u, 0u}, odd[2] = {0u, 0u};
    e4m3_value_products<HD>(even, odd, pa, values, c, lane);
    e4m3_add_products(o[c], even, odd, undo);
  }
}

}  // namespace flyx::cuda
