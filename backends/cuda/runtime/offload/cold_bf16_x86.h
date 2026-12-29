// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cold_bf16.cpp's vector kernel, one source for AVX2 and AVX-512: `S` names a set's registers.  Included only by
// cold_bf16_avx2.cpp and cold_bf16_avx512.cpp, each built for its instruction set (cold_simd.h says why).
#pragma once

#include <immintrin.h>

#include <cstring>

#include "backends/cuda/runtime/offload/cold_simd.h"

#if defined(_MSC_VER) && !defined(__clang__)
#define FLYX_BF16_INLINE __forceinline
#define FLYX_BF16_KERNEL __declspec(noinline)
#else
#define FLYX_BF16_INLINE inline __attribute__((always_inline))
#define FLYX_BF16_KERNEL __attribute__((noinline))
#endif

namespace flyx::cuda::cold_simd {
namespace {

// The 8 values each of a register's lanes takes from a 256-value block lie together in the row (lane l: 8 l to
// 8 l + 7).  Read as pairs of values (dwords), four registers of them transposed in their 128-bit parts give a register
// a pair, whose lanes then stand in the order S::kOrder has them: the inputs are packed in that order
// (cold_bf16_pack), and the tree at the end knows it.  A pair's first value is its low half: shifted up it is that
// value's float32, and with the low half cleared the pair is the second's.
template <class S, int M>
FLYX_BF16_INLINE void bf16_pair(typename S::I pair, const float* const* in, size_t at, typename S::V (&part)[M]) {
  const typename S::V first = S::low(pair);
  for (int r = 0; r < M; ++r) part[r] = S::fma(S::load(in[r] + at), first, part[r]);
  const typename S::V second = S::high(pair);
  for (int r = 0; r < M; ++r) part[r] = S::fma(S::load(in[r] + at + S::kLanes), second, part[r]);
}

template <class S, int M>
FLYX_BF16_INLINE void bf16_block(const uint8_t* w, const float* const* in, size_t at,
                                 typename S::V (&acc)[S::kGroups][M]) {
  constexpr size_t L = S::kLanes;
  for (int g = 0; g < S::kGroups; ++g) {
    typename S::I pairs[4];
    S::transpose(w + size_t(g) * L * 16, pairs);
    typename S::V part[M];
    for (int r = 0; r < M; ++r) part[r] = acc[g][r];
    const size_t x = at + size_t(g) * L * 8;
    bf16_pair<S, M>(pairs[0], in, x, part);
    bf16_pair<S, M>(pairs[1], in, x + 2 * L, part);
    bf16_pair<S, M>(pairs[2], in, x + 4 * L, part);
    bf16_pair<S, M>(pairs[3], in, x + 6 * L, part);
    for (int r = 0; r < M; ++r) acc[g][r] = part[r];
  }
}

template <class S, int M>
FLYX_BF16_KERNEL void bf16_rows(const uint8_t* w, const uint8_t* ahead, const float* const* in, int cols, float* sums) {
  typename S::V acc[S::kGroups][M]{};
  const int whole = cols & ~255;
  for (int k = 0; k < whole; k += 256) {
    for (size_t line = 0; line < 512; line += 64)
      _mm_prefetch(reinterpret_cast<const char*>(ahead) + 2 * size_t(k) + line, _MM_HINT_T0);
    bf16_block<S, M>(w + 2 * size_t(k), in, size_t(k), acc);
  }
  if (whole < cols) {
    // Weights of +0 against the packed inputs' -0 past the row: each product is -0, which leaves any sum as it was.
    alignas(64) uint8_t tail[512]{};
    std::memcpy(tail, w + 2 * size_t(whole), 2 * size_t(cols - whole));
    bf16_block<S, M>(tail, in, size_t(whole), acc);
  }
  for (int r = 0; r < M; ++r) {
    typename S::V lanes[S::kGroups];
    for (int g = 0; g < S::kGroups; ++g) lanes[g] = acc[g][r];
    sums[r] = S::tree(lanes);
  }
}

template <class S>
constexpr Bf16Tiles bf16_tiles() {
  return {bf16_rows<S, 1>, bf16_rows<S, 2>, bf16_rows<S, 3>, bf16_rows<S, 4>,
          bf16_rows<S, 5>, bf16_rows<S, 6>, bf16_rows<S, 7>, bf16_rows<S, 8>};
}

// (s0 + s1) + (s2 + s3) of each of four quads, then the quads the same way.
FLYX_BF16_INLINE float quad_tree(__m128 a, __m128 b, __m128 c, __m128 d) {
  const __m128 s = _mm_hadd_ps(_mm_hadd_ps(a, b), _mm_hadd_ps(c, d));
  const __m128 t = _mm_hadd_ps(s, s);
  return _mm_cvtss_f32(_mm_add_ss(t, _mm_movehdup_ps(t)));
}

}  // namespace
}  // namespace flyx::cuda::cold_simd
