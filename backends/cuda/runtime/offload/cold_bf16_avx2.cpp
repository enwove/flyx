// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cold_bf16.cpp's AVX2 kernels, built for AVX2 with FMA (cold_simd.h).
#include "backends/cuda/runtime/offload/cold_simd.h"

#ifdef FLYX_COLD_X86
#include "backends/cuda/runtime/offload/cold_bf16_x86.h"

namespace flyx::cuda::cold_simd {
namespace {

struct Avx2 {
  using V = __m256;
  using I = __m256i;
  static constexpr int kLanes = 8, kGroups = 4;
  static FLYX_BF16_INLINE V load(const float* p) { return _mm256_loadu_ps(p); }
  static FLYX_BF16_INLINE V fma(V x, V w, V sum) { return _mm256_fmadd_ps(x, w, sum); }
  static FLYX_BF16_INLINE V low(I pair) { return _mm256_castsi256_ps(_mm256_slli_epi32(pair, 16)); }
  static FLYX_BF16_INLINE V high(I pair) {
    return _mm256_castsi256_ps(_mm256_and_si256(pair, _mm256_set1_epi32(int(0xffff0000u))));
  }
  static FLYX_BF16_INLINE void transpose(const uint8_t* w, I (&pairs)[4]) {
    const __m256i* p = reinterpret_cast<const __m256i*>(w);
    const I a = _mm256_loadu_si256(p), b = _mm256_loadu_si256(p + 1), c = _mm256_loadu_si256(p + 2),
            d = _mm256_loadu_si256(p + 3);
    const I ab0 = _mm256_unpacklo_epi32(a, b), ab1 = _mm256_unpackhi_epi32(a, b);
    const I cd0 = _mm256_unpacklo_epi32(c, d), cd1 = _mm256_unpackhi_epi32(c, d);
    pairs[0] = _mm256_unpacklo_epi64(ab0, cd0), pairs[1] = _mm256_unpackhi_epi64(ab0, cd0);
    pairs[2] = _mm256_unpacklo_epi64(ab1, cd1), pairs[3] = _mm256_unpackhi_epi64(ab1, cd1);
  }
  // A register's lanes are 0 2 4 6 | 1 3 5 7 of its eight: its halves' sum is the tree's first step.
  static FLYX_BF16_INLINE __m128 quad(V v) {
    return _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  }
  static FLYX_BF16_INLINE float tree(const V (&v)[4]) {
    return quad_tree(quad(v[0]), quad(v[1]), quad(v[2]), quad(v[3]));
  }
};

constexpr Bf16Tiles kTiles = bf16_tiles<Avx2>();

}  // namespace

const Bf16Tiles* bf16_avx2() { return &kTiles; }

}  // namespace flyx::cuda::cold_simd
#endif
