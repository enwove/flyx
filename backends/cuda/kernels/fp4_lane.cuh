// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How a lane of the bf16 tensor-core kernels reads NVFP4 weight rows (e2m1 codes [K / 2], e4m3 block scales [K / 16])
// and decodes them: the GEMMs of a round and the experts'.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backends/cuda/kernels/common/device.cuh"

namespace flyx::cuda {

// 8 NT weight rows as a warp's lanes read them: lane (g, t) the row row_of(i, held) of column tile i, VPL values of
// each span of SPAN from VPL t on (zeros where `held` comes back false).  STREAM: the scales loaded as ldg_stream loads
// the codes, by an asm volatile load, so a load issued before pdl_wait stays there.
template <int SPAN, int NT, bool STREAM = false>
struct Fp4Lane {
  static constexpr int VPL = SPAN / 4, WORDS = VPL / 8;  // eight codes a word
  struct Span {
    uint32_t codes[NT][WORDS], scales[NT];  // an e4m3 scale (a byte) for 16 values
  };
  const uint8_t *codes[NT], *scales[NT];
  bool held[NT];

  template <class RowOf>
  __device__ __forceinline__ Fp4Lane(const uint8_t* Q, const uint8_t* S, int K, int t, RowOf row_of) {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int n = row_of(i, held[i]);
      const size_t row = size_t(held[i] ? n : 0);
      codes[i] = Q + row * (K >> 1) + (VPL / 2) * t;
      scales[i] = S + row * (K >> 4) + (VPL / 16) * t;
    }
  }
  __device__ __forceinline__ static uint32_t load_scales(const uint8_t* p) {
    if constexpr (!STREAM) {
      if constexpr (SPAN == 128) return *reinterpret_cast<const uint16_t*>(p);
      else return *p;
    } else if constexpr (SPAN == 128) {
      uint16_t v;
      asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
      return v;
    } else {
      uint32_t v;
      asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=r"(v) : "l"(p));
      return v;
    }
  }
  // The span at k.
  __device__ __forceinline__ void load(int k, Span& w) const {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      if constexpr (SPAN == 128) {
        const uint4 v = held[i] ? ldg_stream(codes[i] + (k >> 1)) : make_uint4(0, 0, 0, 0);
        w.codes[i][0] = v.x, w.codes[i][1] = v.y, w.codes[i][2] = v.z, w.codes[i][3] = v.w;
      } else {
        const uint2 v = held[i] ? ldg_stream2(codes[i] + (k >> 1)) : make_uint2(0, 0);
        w.codes[i][0] = v.x, w.codes[i][1] = v.y;
      }
      w.scales[i] = held[i] ? load_scales(scales[i] + (k >> 4)) : 0u;
    }
  }
  // Tile i's scale of the span's 16 values from 16 b on, twice.
  __device__ __forceinline__ static __nv_bfloat162 scale(const Span& w, int i, int b) {
    return e4m3_bf16x2((w.scales[i] >> (8 * b)) & 0xFF);
  }
  // Tile i's weights of N words from q on (one, or even in number), times their scales, in bf16 (exact), two a word.
  template <int N>
  __device__ __forceinline__ static void decode(const Span& w, int i, int q, uint32_t (&out)[4 * N]) {
#pragma unroll
    for (int j = 0; j < N; ++j) fp4x8_to_bf16(w.codes[i][q + j], out + 4 * j);
#pragma unroll
    for (int j = 0; j < N; j += 2) {
      const __nv_bfloat162 s = scale(w, i, (q + j) >> 1);
#pragma unroll
      for (int e = 4 * j; e < 4 * min(j + 2, N); ++e) out[e] = bf16x2_mul(out[e], s);
    }
  }
};

}  // namespace flyx::cuda
