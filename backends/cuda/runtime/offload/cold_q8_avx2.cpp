// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cold_q8.cpp's AVX2 kernels (vpmaddubsw + vpmaddwd sums) and its AVX2 Q8_0 input quantizer, built for AVX2 with FMA and
// F16C (cold_simd.h).
#include "backends/cuda/runtime/offload/cold_simd.h"

#ifdef FLYX_COLD_X86
#include "backends/cuda/runtime/offload/cold_q8_x86.h"

namespace flyx::cuda::cold_simd {

const Q8Set* q8_avx2() { return avx2_set<MaddDot>(); }

// ggml's Q8_0 groups (cold_q8.cpp quantize_group_scalar): the same bits.
void quantize_q8_0_avx2(const float* x, ColdQ8* out, int groups) {
  const float* half = cold_half_values();
  const __m256 sign = _mm256_set1_ps(-0.f);
  for (int g = 0; g < groups; ++g, x += 32) {
    __m256 v[4], m = _mm256_setzero_ps();
    for (int j = 0; j < 4; ++j) {
      v[j] = _mm256_loadu_ps(x + 8 * j);
      m = _mm256_max_ps(_mm256_andnot_ps(sign, v[j]), m);  // a NaN magnitude selects m
    }
    __m128 p = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    p = _mm_max_ps(p, _mm_movehl_ps(p, p));
    p = _mm_max_ss(p, _mm_movehdup_ps(p));
    const float peak = _mm_cvtss_f32(p);
    ColdQ8& o = out[g];
    // Not finite or not positive: all zeros (peak - peak is NaN for an infinity, and NaN fails every comparison).
    if (!(peak > 0.f) || !(peak - peak == 0.f)) {
      o = {};
      continue;
    }
    o.d = half[_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(peak / 127.f), _MM_FROUND_TO_NEAREST_INT), 0)];
    const __m256 id = _mm256_set1_ps(127.f / peak);
    for (int j = 0; j < 4; ++j) {
      __m256 t = _mm256_mul_ps(v[j], id);
      t = _mm256_and_ps(t, _mm256_cmp_ps(t, t, _CMP_ORD_Q));
      t = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      const __m256i i = _mm256_cvtps_epi32(t);
      const __m128i s = _mm_packs_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1));
      _mm_storel_epi64(reinterpret_cast<__m128i*>(o.q + 8 * j), _mm_packs_epi16(s, s));
    }
  }
}

}  // namespace flyx::cuda::cold_simd
#endif
