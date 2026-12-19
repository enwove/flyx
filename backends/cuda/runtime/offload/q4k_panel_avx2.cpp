// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// AVX2 kernels (vpmaddubsw + vpaddw + vpmaddwd) and AVX2 Q8_K / Q8_Cuda activation quantizers for Q4_K 16-row panels.
// Built for AVX2 with FMA and F16C (CMakeLists.txt); no dynamic initializers.
#include "backends/cuda/runtime/offload/q4k_panel_simd.h"

#ifdef FLYX_COLD_X86
#include "backends/cuda/runtime/offload/q4k_panel_x86.h"

namespace flyx::cuda::q4k_simd {
namespace {

FLYX_Q4K_INLINE float hmax_ps_256(__m256 m) {
  __m128 p = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
  p = _mm_max_ps(p, _mm_movehl_ps(p, p));
  p = _mm_max_ss(p, _mm_movehdup_ps(p));
  return _mm_cvtss_f32(p);
}

}  // namespace

const IsaSet* avx2_set() { return build_avx2_set<Madd256>(); }

void quantize_q8k_avx2(const float* x, Q8KBlock* out, int n_sb) {
  const __m256 sign = _mm256_set1_ps(-0.f);
  const __m256 lo_lim = _mm256_set1_ps(-127.f);
  const __m256 hi_lim = _mm256_set1_ps(127.f);
  for (int sb = 0; sb < n_sb; ++sb, x += 256) {
    __m256 m0 = _mm256_setzero_ps(), m1 = _mm256_setzero_ps();
    for (int j = 0; j < 32; j += 2) {
      m0 = _mm256_max_ps(_mm256_andnot_ps(sign, _mm256_loadu_ps(x + 8 * j)), m0);
      m1 = _mm256_max_ps(_mm256_andnot_ps(sign, _mm256_loadu_ps(x + 8 * (j + 1))), m1);
    }
    const float peak = hmax_ps_256(_mm256_max_ps(m0, m1));
    const float d = peak / 127.f;
    Q8KBlock& o = out[sb];
    if (!(d > 0.f) || !(d - d == 0.f)) {
      std::memset(&o, 0, sizeof(Q8KBlock));
      continue;
    }
    o.d = d;
    const __m256 vd = _mm256_set1_ps(d);
    for (int g = 0; g < 8; ++g) {
      const float* xg = x + 32 * g;
      __m256i i_vec[4];
      for (int j = 0; j < 4; ++j) {
        const __m256 vx = _mm256_loadu_ps(xg + 8 * j);
        const __m256 finite = _mm256_and_ps(vx, _mm256_cmp_ps(vx, vx, _CMP_ORD_Q));
        __m256 q = _mm256_round_ps(_mm256_div_ps(finite, vd), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        q = _mm256_min_ps(hi_lim, _mm256_max_ps(lo_lim, q));
        i_vec[j] = _mm256_cvttps_epi32(q);
        const __m128i s16 = _mm_packs_epi32(_mm256_castsi256_si128(i_vec[j]), _mm256_extracti128_si256(i_vec[j], 1));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(o.qs + 32 * g + 8 * j), _mm_packs_epi16(s16, s16));
      }
      const __m256i s01 = _mm256_add_epi32(i_vec[0], i_vec[1]);
      const __m256i s23 = _mm256_add_epi32(i_vec[2], i_vec[3]);
      o.bsum32[g] = static_cast<int16_t>(hsum_epi32_256(_mm256_add_epi32(s01, s23)));
    }
  }
}

void quantize_q8_cuda_avx2(const float* x, Q8CudaSB* out, int n_sb) {
  const __m256 sign = _mm256_set1_ps(-0.f);
  const __m256 lo_lim = _mm256_set1_ps(-127.f);
  const __m256 hi_lim = _mm256_set1_ps(127.f);
  for (int sb = 0; sb < n_sb; ++sb, x += 256) {
    Q8CudaSB& o = out[sb];
    for (int g = 0; g < 8; ++g) {
      const float* xg = x + 32 * g;
      __m256 v[4], m = _mm256_setzero_ps();
      for (int j = 0; j < 4; ++j) {
        v[j] = _mm256_loadu_ps(xg + 8 * j);
        m = _mm256_max_ps(_mm256_andnot_ps(sign, v[j]), m);
      }
      const float d = hmax_ps_256(m) / 127.f;
      if (!(d > 0.f) || !(d - d == 0.f)) {
        std::memset(o.q[g], 0, 32);
        o.d[g] = 0.f;
        o.ds_sum[g] = 0.f;
        continue;
      }
      o.d[g] = d;
      const __m256 vd = _mm256_set1_ps(d);
      __m256i i_vec[4];
      for (int j = 0; j < 4; ++j) {
        const __m256 finite = _mm256_and_ps(v[j], _mm256_cmp_ps(v[j], v[j], _CMP_ORD_Q));
        __m256 q = _mm256_round_ps(_mm256_div_ps(finite, vd), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        q = _mm256_min_ps(hi_lim, _mm256_max_ps(lo_lim, q));
        i_vec[j] = _mm256_cvttps_epi32(q);
        const __m128i s16 = _mm_packs_epi32(_mm256_castsi256_si128(i_vec[j]), _mm256_extracti128_si256(i_vec[j], 1));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(o.q[g] + 8 * j), _mm_packs_epi16(s16, s16));
      }
      const int32_t s16_0 = hsum_epi32_256(_mm256_add_epi32(i_vec[0], i_vec[1]));
      const int32_t s16_1 = hsum_epi32_256(_mm256_add_epi32(i_vec[2], i_vec[3]));
      o.ds_sum[g] = (d * float(s16_0)) + (d * float(s16_1));
    }
  }
}

}  // namespace flyx::cuda::q4k_simd
#endif
