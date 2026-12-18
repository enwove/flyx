// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What cold_dot.cpp's AVX2 and AVX-512 kernels share: IQ codebook decoding to signed bytes and the loop of input-row
// tiles over a range of weight rows.  Included only by cold_dot_avx2.cpp and cold_dot_avx512.cpp, each built for its
// instruction set; internal linkage throughout, and no inline function of another header is called from here (cold_simd.h
// says why).
#pragma once

#include <immintrin.h>

#include <cstring>
#include <type_traits>

#include "backends/cuda/runtime/offload/cold_simd.h"
#include "ops/dtype/ggml.h"

// Accumulator arrays start as `__m256 acc[M]{}`: MSVC keeps those in registers, but an array a loop of setzero
// stores fills it keeps in memory (a load and a store around every FMA, the K types' dots at 0.6x).
// FLYX_DOT_KERNEL keeps a tile's dot out of its caller (project_shared): inlined there, MSVC spills the tile's
// accumulators across the row loop (20-35% slower on the K and IQ types).
#if defined(_MSC_VER) && !defined(__clang__)
#define FLYX_DOT_INLINE __forceinline
#define FLYX_DOT_KERNEL __declspec(noinline)
#else
#define FLYX_DOT_INLINE inline __attribute__((always_inline))
#define FLYX_DOT_KERNEL __attribute__((noinline))
#endif

namespace flyx::cuda {
// cold_dot.cpp's scalar IQ dot against ColdQ8 inputs (the tails of rows that are not whole 256-value blocks).
float iq_q8_dot_scalar(int dtype, const uint8_t* row, const ColdQ8* x, int cols);
}  // namespace flyx::cuda

namespace flyx::cuda::cold_simd {
namespace {
using namespace ops::ggml;

template <class B>
FLYX_DOT_INLINE B load_block(const uint8_t* data, size_t index) {
  B b;
  std::memcpy(&b, data + index * sizeof(B), sizeof(B));
  return b;
}
// An int's float32 value by the vector conversion (exact as the scalar one): MSVC's scalar vcvtsi2ss merges into a
// register it may take from an accumulator's chain, a false dependency that halved the K types' dots under /arch:AVX2.
FLYX_DOT_INLINE float to_float(int v) { return _mm_cvtss_f32(_mm_cvtepi32_ps(_mm_cvtsi32_si128(v))); }
FLYX_DOT_INLINE uint32_t word_at(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}
// The 6-bit scale and minimum of group g (32 weights) of a Q4_K / Q5_K block (ggml's packing).
// Without a branch (a branch there costs MSVC a shuffle of every accumulator register at its join): the same bytes,
// scales[g - 4] read as scales[g & 3].
FLYX_DOT_INLINE void k_scale_min6(const uint8_t* scales, int g, int* scale, int* minimum) {
  const int a = scales[g], b = scales[g + 4], c = scales[g & 3];
  const bool low = g < 4;
  *scale = low ? a & 63 : (b & 15) | ((c >> 6) << 4);
  *minimum = low ? b & 63 : (b >> 4) | ((a >> 6) << 4);
}

// Each sign byte's mask of the bytes it negates (a constant table: no guard in the dots' inner loops).
struct SignMasks {
  uint64_t m[256];
};
constexpr SignMasks make_sign_masks() {
  SignMasks t{};
  for (int s = 0; s < 256; ++s)
    for (int i = 0; i < 8; ++i)
      if (s & (1 << i)) t.m[s] |= uint64_t(255) << (8 * i);
  return t;
}
constexpr SignMasks kSignMasks = make_sign_masks();

FLYX_DOT_INLINE uint64_t signed_grid(uint64_t grid, uint8_t signs) {
  // All IQ2 and IQ3 grid magnitudes are positive, so the bytewise negations cannot carry.
  const uint64_t mask = kSignMasks.m[signs];
  return (grid ^ mask) + (mask & 0x0101010101010101ull);
}

FLYX_DOT_INLINE uint64_t ternary_grid(unsigned index, bool minus) {
  static const struct Table {
    uint64_t t[2][2048];
    Table() {
      for (int neg = 0; neg < 2; ++neg)
        for (int i = 0; i < 2048; ++i) {
          t[neg][i] = 0;
          for (int j = 0; j < 8; ++j) {
            const int v = int(int8_t(iq1s_grid[i] >> (8 * j))) * 8 + (neg ? -1 : 1);
            t[neg][i] |= uint64_t(uint8_t(v)) << (j * 8);
          }
        }
    }
  } table;
  return table.t[minus][index];
}

struct Q8Weights {
  uint64_t codes[4];
  float scale[2];
};

// Group `group` (32 values) of an IQ block as signed bytes and the two scales of its halves.
template <int Type, class B>
FLYX_DOT_INLINE Q8Weights q8_weights(const B& b, int group, const float* half) {
  Q8Weights w;
  constexpr bool halves = Type == FLYX_DT_GGML_IQ2_S || Type == FLYX_DT_GGML_IQ2_XS;
  const float d = half[b.d];
  if constexpr (halves) {
    const auto factors = b.scales[group];
    w.scale[0] = (.125f * d) * to_float(2 * (factors & 15) + 1);
    w.scale[1] = (.125f * d) * to_float(2 * (factors >> 4) + 1);
  }
  if constexpr (Type == FLYX_DT_GGML_IQ1_S) {
    const unsigned h = b.qh[group];
    w.scale[0] = w.scale[1] = (.125f * d) * to_float(int(2 * ((h >> 12) & 7) + 1));
    for (int j = 0; j < 4; ++j) w.codes[j] = ternary_grid(b.qs[group * 4 + j] | (((h >> (3 * j)) & 7) << 8), h >> 15);
  } else if constexpr (Type == FLYX_DT_GGML_IQ2_S || Type == FLYX_DT_GGML_IQ2_XS) {
    for (int j = 0; j < 4; ++j) {
      int g = 4 * group + j;
      if constexpr (Type == FLYX_DT_GGML_IQ2_S)
        w.codes[j] = signed_grid(iq2s_grid[b.qs[g] | (((b.qh[group] >> (2 * j)) & 3) << 8)], b.qs[32 + g]);
      else
        w.codes[j] = signed_grid(iq2xs_grid[b.qs[g] & 511], ksigns_iq2xs[b.qs[g] >> 9]);
    }
  } else {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(b.qs);
    constexpr bool iq3 = Type == FLYX_DT_GGML_IQ3_XXS;
    const uint32_t aux = word_at(p + (iq3 ? 64 + 4 * group : 8 * group + 4));
    w.scale[0] = w.scale[1] = (iq3 ? .25f : .125f) * d * to_float(int(2 * (aux >> 28) + 1));
    for (int j = 0; j < 4; ++j) {
      uint64_t grid;
      if constexpr (iq3) {
        const uint8_t* ij = p + 8 * group + 2 * j;
        grid = uint64_t(iq3xxs_grid[ij[0]]) | (uint64_t(iq3xxs_grid[ij[1]]) << 32);
      } else
        grid = iq2xxs_grid[p[8 * group + j]];
      w.codes[j] = signed_grid(grid, ksigns_iq2xs[(aux >> (7 * j)) & 127]);
    }
  }
  return w;
}

// The input rows (8, 4, 2, then 1 at a time) that share each weight row's decode.  Past 8 rows the weight rows go in
// L2-sized strips, so each tile after the first reads them from L2, not DRAM.
template <class Input, auto Two, auto Four, auto Eight>
void project_shared(const uint8_t* weights, size_t stride, int begin, int end, const ActRows& x, float* out,
                    size_t ld_out) {
  const int strip = x.n_rows > 8 ? l2_strip_rows(stride) : (end > begin ? end - begin : 1);
  for (int j0 = begin; j0 < end; j0 += strip) {
    const int j1 = end - j0 < strip ? end : j0 + strip;
    const Input* inputs[8];
    for (int r = 0; r < x.n_rows;) {
      const int left = x.n_rows - r;
      const int n = left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
      for (int i = 0; i < n; ++i) {
        const size_t offset = size_t(x.slots[r + i] / x.divisor) * x.cols;
        if constexpr (std::is_same_v<Input, ColdQ8>)
          inputs[i] = x.quant + offset / 32;
        else
          inputs[i] = x.values + offset;
      }
      const auto dot = n == 8 ? Eight : n == 4 ? Four : Two;
      for (int j = j0; j < j1; ++j) {
        float sums[8];
        const uint8_t* row = weights + size_t(j) * stride;
        if (n > 1)
          dot(row, inputs, x.cols, sums);
        else if constexpr (std::is_same_v<Input, ColdQ8>)
          sums[0] = x.quant_dot(row, inputs[0], x.cols);
        else
          sums[0] = x.float_dot(row, inputs[0], x.cols);
        for (int i = 0; i < n; ++i) out[size_t(r + i) * ld_out + j - begin] = x.gain * sums[i];
      }
      r += n;
    }
  }
}

}  // namespace
}  // namespace flyx::cuda::cold_simd
