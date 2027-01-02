// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the int8 tile kernels (32-wide steps of K on mma.m16n8k32) share: the order a warp's rows and columns read their
// scales in, and a gate|up tile's activated rows in 8 bits; and the dot products of the kernels without tensor cores.
#pragma once

#include "backends/cuda/kernels/common/device.cuh"

namespace flyx::cuda {

// s + the dot product of 16 signed bytes of w with x's; w also as four words.
__device__ __forceinline__ int dot16(const uint4& w, const uint4& x, int s) {
  s = __dp4a(int(w.x), int(x.x), s);
  s = __dp4a(int(w.y), int(x.y), s);
  s = __dp4a(int(w.z), int(x.z), s);
  return __dp4a(int(w.w), int(x.w), s);
}
__device__ __forceinline__ int dot16(const uint32_t* w, const uint4& x, int s) {
  return dot16(make_uint4(w[0], w[1], w[2], w[3]), x, s);
}
// The sum of 16 signed bytes.
__device__ __forceinline__ int sum16(const uint4& v) {
  constexpr uint32_t ones = 0x01010101u;
  return dot16(v, make_uint4(ones, ones, ones, ones), 0);
}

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

// A gate|up tile's activated outputs as rows in 8 bits (swiglu_split's bits: a group of 32 outputs its largest
// magnitude / 127 and the codes q8_of gives): the tile's columns are gate's and up's in 8-column groups that alternate
// (glu_col), so a thread's sums acc[mi][ni] (gate) and acc[mi][ni + 1] (up) are one output's, and a warp has 16 of a
// row, two warps a group.  row_max (shared memory): a tile's rows x WN, each warp's largest magnitude in each row.
// q8 [M][I] and q8_d [M][I / 32], I whole tiles; the tile's first row m0 and column n0, the warp's place wm, wn in it,
// the thread's g, t in the warp's 8 x 8 tiles.
template <int WN, int MI, int NI>
__device__ __forceinline__ void glu_tile_q8(float (&acc)[MI][NI][4], float (*row_max)[WN], int act, int m0, int n0,
                                            int wm, int wn, int g, int t, int M, int I, int8_t* q8, float* q8_d) {
  static_assert(NI == 4 && WN % 2 == 0, "a warp 16 outputs, two warps a group of 32");
  float m[MI][2];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int p = 0; p < NI / 2; ++p)
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
          acc[mi][2 * p][2 * h + jj] =
              eval_glu_act(act, false, acc[mi][2 * p][2 * h + jj], acc[mi][2 * p + 1][2 * h + jj]);
      float v = fmaxf(fabsf(acc[mi][0][2 * h]), fabsf(acc[mi][0][2 * h + 1]));
#pragma unroll
      for (int p = 1; p < NI / 2; ++p)
        v = fmaxf(v, fmaxf(fabsf(acc[mi][2 * p][2 * h]), fabsf(acc[mi][2 * p][2 * h + 1])));
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));  // the row's four lanes
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
      m[mi][h] = v;
      if (t == 0) row_max[wm * 16 * MI + mi * 16 + g + 8 * h][wn] = v;
    }
  __syncthreads();
  const int c0 = glu_col(n0 + wn * 8 * NI);  // the warp's first output
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int rt = wm * 16 * MI + mi * 16 + g + 8 * h, r = m0 + rt;
      const float dg = fmaxf(m[mi][h], row_max[rt][wn ^ 1]) / 127.f;  // the group's: this warp's and its pair's
      if (r >= M) continue;
#pragma unroll
      for (int p = 0; p < NI / 2; ++p) {
        const int c = c0 + 8 * p + 2 * t;
        const int qa = q8_of(acc[mi][2 * p][2 * h], dg), qb = q8_of(acc[mi][2 * p][2 * h + 1], dg);
        *reinterpret_cast<uint16_t*>(q8 + size_t(r) * I + c) =
            static_cast<uint16_t>(static_cast<uint8_t>(qa) | (static_cast<uint16_t>(static_cast<uint8_t>(qb)) << 8));
      }
      if (t == 0 && !(wn & 1)) q8_d[size_t(r) * (I >> 5) + (c0 >> 5)] = dg;
    }
}

}  // namespace flyx::cuda
