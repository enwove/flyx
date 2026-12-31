// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cold_dot.cpp's AVX-512 kernels: the IQ dots against ColdQ8 inputs on AVX-512 VNNI; built for AVX-512 F/BW/DQ/VL
// (cold_simd.h), the VNNI functions for VNNI too.
#include "backends/cuda/runtime/offload/cold_simd.h"

#ifdef FLYX_COLD_X86
#include "backends/cuda/runtime/offload/cold_dot_x86.h"

#if defined(_MSC_VER) && !defined(__clang__)
#define FLYX_VNNI FLYX_DOT_KERNEL
#else
#define FLYX_VNNI FLYX_DOT_KERNEL __attribute__((target("avx512vnni")))
#endif

namespace flyx::cuda::cold_simd {
namespace {

template <int Type, class B, int M>
FLYX_VNNI void iq_dot_vnni_rows(const uint8_t* row, const ColdQ8* const* inputs, int cols, float* result) {
  if (cols % 256) {
    for (int r = 0; r < M; ++r) result[r] = iq_q8_dot_scalar(Type, row, inputs[r], cols);
    return;
  }
  const float* half = cold_half_values();
  __m512 acc[M]{};
  for (int k = 0; k < cols; k += 256) {
    const B b = load_block<B>(row, size_t(k / 256));
    __m512 part[M];
    for (int r = 0; r < M; ++r) part[r] = acc[r];
    for (int g = 0; g < 8; g += 2) {
      const auto lo = q8_weights<Type>(b, g, half);
      const auto hi = q8_weights<Type>(b, g + 1, half);
      const auto v = _mm512_set_epi64(hi.codes[3], hi.codes[2], hi.codes[1], hi.codes[0], lo.codes[3], lo.codes[2],
                                      lo.codes[1], lo.codes[0]);
      for (int r = 0; r < M; ++r) {
        const auto* x = inputs[r] + k / 32 + g;
        const auto a =
            _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x->q))),
                               _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[1].q)), 1);
        auto signed_a = _mm512_mask_sub_epi8(a, _mm512_movepi8_mask(v), _mm512_setzero_si512(), a);
        auto sum = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_abs_epi8(v), signed_a);
        const float scales[] = {lo.scale[0] * x->d, lo.scale[1] * x->d, hi.scale[0] * x[1].d, hi.scale[1] * x[1].d};
        const auto scale = _mm512_permutexvar_ps(_mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3),
                                                 _mm512_castps128_ps512(_mm_loadu_ps(scales)));
        part[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), scale, part[r]);
      }
    }
    for (int r = 0; r < M; ++r) acc[r] = part[r];
  }
  for (int r = 0; r < M; ++r) result[r] = _mm512_reduce_add_ps(acc[r]);
}

template <int Type, class B> FLYX_VNNI float iq_dot_vnni(const uint8_t* row, const ColdQ8* x, int cols) {
  float sum;
  iq_dot_vnni_rows<Type, B, 1>(row, &x, cols, &sum);
  return sum;
}

}  // namespace

QuantKernels iq_avx512_vnni(int dtype) {
  QuantKernels k;
  switch (dtype) {
#define FLYX_IQ(T, B)                                                                                                  \
  case T:                                                                                                              \
    k.one = iq_dot_vnni<T, B>;                                                                                         \
    k.rows[0] = iq_dot_vnni_rows<T, B, 2>;                                                                             \
    k.rows[1] = iq_dot_vnni_rows<T, B, 4>;                                                                             \
    k.rows[2] = iq_dot_vnni_rows<T, B, 8>;                                                                             \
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
