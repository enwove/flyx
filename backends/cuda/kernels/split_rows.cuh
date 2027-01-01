// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Attention of a round's rows in float32, a split of a row's keys a block: four warps, warp w every fourth key, a lane
// HD / 32 of the head's dims.  What the kernels share: how a lane reads its dims of a cached key and value, the online
// softmax of a warp's rows, and the four warps' sums added into the split's partial.
#pragma once

#include <cstdint>

#include "backends/cuda/kernels/common/device.cuh"

namespace flyx::cuda {
namespace {

// N binary16 values at p (N a power of two, p on N values), and N e4m3 values times their head's scale.
template <int N>
__device__ __forceinline__ void kv_lane(const kv16* p, float (&out)[N]) {
  if constexpr (N == 1) {
    out[0] = __half2float(p[0]);
  } else {
    uint32_t pair[N / 2];
    if constexpr (N == 2) {
      pair[0] = *reinterpret_cast<const uint32_t*>(p);
    } else if constexpr (N == 4) {
      const uint2 x = *reinterpret_cast<const uint2*>(p);
      pair[0] = x.x, pair[1] = x.y;
    } else {
#pragma unroll
      for (int i = 0; i < N / 2; i += 4) {
        const uint4 x = *reinterpret_cast<const uint4*>(p + 2 * i);
        pair[i] = x.x, pair[i + 1] = x.y, pair[i + 2] = x.z, pair[i + 3] = x.w;
      }
    }
#pragma unroll
    for (int i = 0; i < N / 2; ++i) {
      const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&pair[i]));
      out[2 * i] = f.x, out[2 * i + 1] = f.y;
    }
  }
}
template <int N>
__device__ __forceinline__ void kv_lane(const uint8_t* p, float scale, float (&out)[N]) {
  if constexpr (N < 4) {
#pragma unroll
    for (int i = 0; i < N; ++i) out[i] = e4m3_to_float(p[i]);
  } else if constexpr (N == 4) {
    e4m3x4_to_float(*reinterpret_cast<const uint32_t*>(p), out);
  } else {
#pragma unroll
    for (int i = 0; i < N; i += 8) {
      const uint2 x = *reinterpret_cast<const uint2*>(p + i);
      e4m3x4_to_float(x.x, out + i);
      e4m3x4_to_float(x.y, out + i + 4);
    }
  }
#pragma unroll
  for (int i = 0; i < N; ++i) out[i] *= scale;
}

// N e2m1 values of a head, from lane * N of its `hd` on, times their blocks' and their head's scales.  A cache row is
// nkv heads' codes, two a byte, then the heads' block scales (e4m3, one a 16 values).
template <int N>
__device__ __forceinline__ void kv_lane_fp4(const uint8_t* row, int nkv, int hd, int head, int lane, float scale,
                                            float (&out)[N]) {
  const int at = lane * N;
  const float block = e4m3_to_float(row[size_t(nkv) * (hd / 2) + size_t(head) * (hd / 16) + (at >> 4)]);
  const uint8_t* p = row + size_t(head) * (hd / 2) + (at >> 1);
  if constexpr (N == 8) {
    e2m1x8_to_float(*reinterpret_cast<const uint32_t*>(p), out);
  } else {
    const int low = N == 1 ? 4 * (at & 1) : 0;
    const uint32_t codes = N == 4 ? *reinterpret_cast<const uint16_t*>(p) : uint32_t(p[0]) >> low;
#pragma unroll
    for (int i = 0; i < N; ++i) out[i] = e2m1_to_float(uint8_t((codes >> (4 * i)) & 0xFu));
  }
#pragma unroll
  for (int i = 0; i < N; ++i) out[i] = __fmul_rn(__fmul_rn(out[i], block), scale);
}

// The online softmax of ROWS rows (or query heads) over a warp's keys: the lane's dims of each row's query q and
// weighted values o, the largest score m and the sum l of exp(score - m).  Every product and sum rounds as written
// (numerics.md rule 2): a row's bits do not depend on the rows beside it.
template <int HD, int ROWS>
struct SplitRows {
  static constexpr int N = HD / 32;
  float q[ROWS][N], o[ROWS][N], m[ROWS], l[ROWS];

  // Row i at its start, its query at `query` (null: a row past the launch's).
  __device__ __forceinline__ void start(int i, const float* query, int lane) {
    m[i] = -INFINITY;
    l[i] = 0.f;
#pragma unroll
    for (int e = 0; e < N; ++e) {
      o[i][e] = 0.f;
      q[i][e] = query ? query[lane * N + e] : 0.f;
    }
  }
  // The warp's q k of row i.
  __device__ __forceinline__ float dot(int i, const float (&k)[N]) const {
    float d = 0.f;
#pragma unroll
    for (int e = 0; e < N; ++e) d = __fmaf_rn(q[i][e], k[e], d);
    return warp_sum(d);
  }
  // A key with score s and value v.
  __device__ __forceinline__ void add(int i, float s, const float (&v)[N]) {
    const float top = fmaxf(m[i], s);
    const float before = m[i] == -INFINITY ? 0.f : __expf(__fsub_rn(m[i], top));
    const float p = __expf(__fsub_rn(s, top));
    l[i] = __fmaf_rn(l[i], before, p);
#pragma unroll
    for (int e = 0; e < N; ++e) o[i][e] = __fmaf_rn(p, v[e], __fmul_rn(o[i][e], before));
    m[i] = top;
  }

  // The four warps' rows in shared memory.
  struct Shared {
    float m[4][ROWS], l[4][ROWS], o[4][ROWS][HD];
  };
  __device__ __forceinline__ void share(Shared& to, int i, int warp, int lane) const {
    if (lane == 0) to.m[warp][i] = m[i], to.l[warp][i] = l[i];
#pragma unroll
    for (int e = 0; e < N; ++e) to.o[warp][i][lane * N + e] = o[i][e];
  }
  // Row i's partial at `to`: the largest score, the sum of exponentials and the weighted values of the split's keys,
  // the warps added in their order.  One warp's work, after the barrier.
  __device__ __forceinline__ static void merge(const Shared& of, int i, int lane, float* to) {
    float top = -INFINITY, sum = 0.f, out[N];
#pragma unroll
    for (int w = 0; w < 4; ++w) top = fmaxf(top, of.m[w][i]);
#pragma unroll
    for (int e = 0; e < N; ++e) out[e] = 0.f;
    if (top != -INFINITY) {
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        if (of.m[w][i] == -INFINITY) continue;
        const float f = __expf(__fsub_rn(of.m[w][i], top));
        sum = __fmaf_rn(of.l[w][i], f, sum);
#pragma unroll
        for (int e = 0; e < N; ++e) out[e] = __fmaf_rn(of.o[w][i][lane * N + e], f, out[e]);
      }
    }
    if (lane == 0) to[0] = top, to[1] = sum;
#pragma unroll
    for (int e = 0; e < N; ++e) to[2 + lane * N + e] = out[e];
  }
};

}  // namespace
}  // namespace flyx::cuda
