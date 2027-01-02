// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cold_dot.cpp's AVX2 kernels: the IQ dots against ColdQ8 inputs and the group rounding of the inputs; built for AVX2
// with FMA and F16C (cold_simd.h).
#include "backends/cuda/runtime/offload/cold_simd.h"

#ifdef FLYX_COLD_X86
#include "backends/cuda/runtime/offload/cold_dot_x86.h"

namespace flyx::cuda::cold_simd {
namespace {

// The same group quantization as ops::round_q8_group, packing signed bytes for IQ / ColdQ8.
void round_groups(const float* input, ColdQ8* bytes, int cols) {
  for (int i = 0; i < cols; i += 32) {
    __m256 x[4];
    __m256 maxima = _mm256_setzero_ps();
    for (int j = 0; j < 4; ++j) {
      x[j] = _mm256_loadu_ps(input + i + 8 * j);
      const auto mag = _mm256_andnot_ps(_mm256_set1_ps(-0.f), x[j]);
      maxima = _mm256_max_ps(mag, maxima);  // NaN selects the previous finite maximum
    }
    __m128 peak = _mm_max_ps(_mm256_castps256_ps128(maxima), _mm256_extractf128_ps(maxima, 1));
    peak = _mm_max_ps(peak, _mm_movehl_ps(peak, peak));
    peak = _mm_max_ss(peak, _mm_shuffle_ps(peak, peak, 1));
    float scale = _mm_cvtss_f32(peak) / 127.f;
    // Not positive, or not finite (an infinity's difference with itself is NaN).
    if (!(scale > 0.f) || !(scale - scale == 0.f)) {
      std::memset(static_cast<void*>(&bytes[i / 32]), 0, sizeof(ColdQ8));
      continue;
    }
    bytes[i / 32].d = scale;
    const __m256 d = _mm256_set1_ps(scale);
    for (int j = 0; j < 4; ++j) {
      auto finite = _mm256_and_ps(x[j], _mm256_cmp_ps(x[j], x[j], _CMP_ORD_Q));
      auto q = _mm256_round_ps(_mm256_div_ps(finite, d), _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC);
      q = _mm256_min_ps(_mm256_set1_ps(127.f), _mm256_max_ps(_mm256_set1_ps(-127.f), q));
      const auto ints = _mm256_cvttps_epi32(q);
      const auto shorts = _mm_packs_epi32(_mm256_castsi256_si128(ints), _mm256_extracti128_si256(ints, 1));
      _mm_storel_epi64(reinterpret_cast<__m128i*>(bytes[i / 32].q + 8 * j), _mm_packs_epi16(shorts, shorts));
    }
  }
}

template <int Type, class B, int M>
FLYX_DOT_KERNEL void iq_dot_rows(const uint8_t* row, const ColdQ8* const* inputs, int cols, float* result) {
  if (cols % 256) {
    for (int r = 0; r < M; ++r) result[r] = iq_q8_dot_scalar(Type, row, inputs[r], cols);
    return;
  }
  const float* half = cold_half_values();
  __m256 acc[M]{};
  for (int k = 0; k < cols; k += 256) {
    const B b = load_block<B>(row, size_t(k / 256));
    __m256 a[M];
    for (int r = 0; r < M; ++r) a[r] = acc[r];
    for (int g = 0; g < 8; ++g) {
      const auto w = q8_weights<Type>(b, g, half);
      const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.codes));
      for (int r = 0; r < M; ++r) {
        const auto* x = inputs[r] + k / 32 + g;
        const auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x->q));
        const auto p = _mm256_maddubs_epi16(_mm256_abs_epi8(v), _mm256_sign_epi8(q, v));
        const auto sum = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
        const auto scale = _mm256_set_m128(_mm_set1_ps(x->d * w.scale[1]), _mm_set1_ps(x->d * w.scale[0]));
        a[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), scale, a[r]);
      }
    }
    for (int r = 0; r < M; ++r) acc[r] = a[r];
  }
  for (int r = 0; r < M; ++r) {
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, acc[r]);
    float sum = 0;
    for (float v : lanes) sum += v;
    result[r] = sum;
  }
}

template <int Type, class B> FLYX_DOT_KERNEL float iq_dot(const uint8_t* row, const ColdQ8* x, int cols) {
  float sum;
  iq_dot_rows<Type, B, 1>(row, &x, cols, &sum);
  return sum;
}

}  // namespace

void round_groups_avx2(const float* input, ColdQ8* bytes, int cols) { round_groups(input, bytes, cols); }

QuantKernels iq_avx2(int dtype) {
  QuantKernels k;
  switch (dtype) {
#define FLYX_IQ(T, B)                                                                                                  \
  case T:                                                                                                              \
    k.one = iq_dot<T, B>;                                                                                              \
    k.rows[0] = iq_dot_rows<T, B, 2>;                                                                                  \
    k.rows[1] = iq_dot_rows<T, B, 4>;                                                                                  \
    k.rows[2] = iq_dot_rows<T, B, 8>;                                                                                  \
    break
    FLYX_IQ(FLYX_DT_GGML_IQ1_S, block_iq1_s);
    FLYX_IQ(FLYX_DT_GGML_IQ2_XXS, block_iq2_xxs);
    FLYX_IQ(FLYX_DT_GGML_IQ2_XS, block_iq2_xs);
    FLYX_IQ(FLYX_DT_GGML_IQ2_S, block_iq2_s);
    FLYX_IQ(FLYX_DT_GGML_IQ3_XXS, block_iq3_xxs);
#undef FLYX_IQ
    default:
      break;
  }
  return k;
}

}  // namespace flyx::cuda::cold_simd
#endif
