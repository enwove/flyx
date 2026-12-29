// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cold_bf16.cpp's AVX-512 kernels, built for AVX-512 F/BW/DQ/VL (cold_simd.h).
#include "backends/cuda/runtime/offload/cold_simd.h"

#ifdef FLYX_COLD_X86
#include "backends/cuda/runtime/offload/cold_bf16_x86.h"

namespace flyx::cuda::cold_simd {
namespace {

struct Avx512 {
  using V = __m512;
  using I = __m512i;
  static constexpr int kLanes = 16, kGroups = 2;
  static FLYX_BF16_INLINE V load(const float* p) { return _mm512_loadu_ps(p); }
  static FLYX_BF16_INLINE V fma(V x, V w, V sum) { return _mm512_fmadd_ps(x, w, sum); }
  static FLYX_BF16_INLINE V low(I pair) { return _mm512_castsi512_ps(_mm512_slli_epi32(pair, 16)); }
  static FLYX_BF16_INLINE V high(I pair) {
    return _mm512_castsi512_ps(_mm512_and_si512(pair, _mm512_set1_epi32(int(0xffff0000u))));
  }
  static FLYX_BF16_INLINE void transpose(const uint8_t* w, I (&pairs)[4]) {
    const I a = _mm512_loadu_si512(w), b = _mm512_loadu_si512(w + 64), c = _mm512_loadu_si512(w + 128),
            d = _mm512_loadu_si512(w + 192);
    const I ab0 = _mm512_unpacklo_epi32(a, b), ab1 = _mm512_unpackhi_epi32(a, b);
    const I cd0 = _mm512_unpacklo_epi32(c, d), cd1 = _mm512_unpackhi_epi32(c, d);
    pairs[0] = _mm512_unpacklo_epi64(ab0, cd0), pairs[1] = _mm512_unpackhi_epi64(ab0, cd0);
    pairs[2] = _mm512_unpacklo_epi64(ab1, cd1), pairs[3] = _mm512_unpackhi_epi64(ab1, cd1);
  }
  // A register's quarter c holds its lanes c, 4 + c, 8 + c and 12 + c: the quarters' sums are the tree's first two
  // steps, and quad_tree's first the next two.
  static FLYX_BF16_INLINE __m128 quad(V v) {
    const __m256 lo = _mm512_castps512_ps256(v), hi = _mm512_extractf32x8_ps(v, 1);
    return _mm_add_ps(_mm_add_ps(_mm256_castps256_ps128(lo), _mm256_extractf128_ps(lo, 1)),
                      _mm_add_ps(_mm256_castps256_ps128(hi), _mm256_extractf128_ps(hi, 1)));
  }
  static FLYX_BF16_INLINE float tree(const V (&v)[2]) {
    const __m128 s = _mm_hadd_ps(quad(v[0]), quad(v[1]));
    const __m128 t = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(_mm_add_ss(t, _mm_movehdup_ps(t)));
  }
};

constexpr Bf16Tiles kTiles = bf16_tiles<Avx512>();

}  // namespace

const Bf16Tiles* bf16_avx512() { return &kTiles; }

}  // namespace flyx::cuda::cold_simd
#endif
