// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cold_dot.cpp's AVX-512 kernels: the float-input dots of the 4-bit and 2-bit types with a register table, the IQ dots
// against ColdQ8 inputs on AVX-512 VNNI, and the NVFP4 split-plane float dot; built for AVX-512 F/BW/DQ/VL (cold_simd.h),
// the VNNI functions for VNNI too.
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

// Sixteen adjacent FP4 weights share the activation load and fit the register lookup table.
template <int Type, class B, int Span, int M>
FLYX_DOT_KERNEL void vector_dot_512_rows(const uint8_t* row, const float* const* inputs, int cols, float* result) {
  if (cols % Span) {
    for (int r = 0; r < M; ++r) result[r] = cold_dot_scalar(Type, row, inputs[r], cols);
    return;
  }
  __m512 lookup;
  if constexpr (Type == FLYX_DT_GGML_IQ4_NL)
    lookup = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl))));
  else
    lookup = _mm512_loadu_ps(fp4_codes());
  const float* half = cold_half_values();
  __m512 acc[M]{};
  for (int k = 0; k < cols; k += Span) {
    const B b = load_block<B>(row, size_t(k / Span));
    for (int j = 0; j < Span; j += 16) {
      __m512 weights;
      float scale;
      if constexpr (Type == FLYX_DT_GGML_Q2_0) {
        uint32_t bits;
        std::memcpy(&bits, b.qs + j / 4, 4);
        const auto codes = _mm512_srlv_epi32(
            _mm512_set1_epi32(int(bits)), _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30));
        weights =
            _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(codes, _mm512_set1_epi32(3)), _mm512_set1_epi32(1)));
        scale = half[b.d];
      } else {
        __m512i codes;
        if constexpr (Type == FLYX_DT_GGML_NVFP4) {
          const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b.qs + j / 2));
          codes = _mm512_cvtepu8_epi32(_mm_unpacklo_epi64(bytes, _mm_srli_epi16(bytes, 4)));
          scale = fp4_scales_nv()[b.d[j / 16]];
        } else {
          codes = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b.qs)));
          if (j) codes = _mm512_srli_epi32(codes, 4);
          if constexpr (Type == FLYX_DT_GGML_MXFP4)
            scale = fp4_scales_mx()[b.e];
          else
            scale = half[b.d];
        }
        weights = _mm512_permutexvar_ps(codes, lookup);
        if constexpr (Type == FLYX_DT_GGML_MXFP4) weights = _mm512_add_ps(weights, weights);
      }
      for (int r = 0; r < M; ++r)
        acc[r] =
            _mm512_fmadd_ps(_mm512_mul_ps(weights, _mm512_set1_ps(scale)), _mm512_loadu_ps(inputs[r] + k + j), acc[r]);
    }
  }
  for (int r = 0; r < M; ++r) result[r] = _mm512_reduce_add_ps(acc[r]);
}

template <int Type, class B, int Span> FLYX_DOT_KERNEL float vector_dot_512(const uint8_t* row, const float* x, int cols) {
  float sum;
  vector_dot_512_rows<Type, B, Span, 1>(row, &x, cols, &sum);
  return sum;
}

template <int M>
FLYX_DOT_KERNEL void nvfp4_split_f32_512_rows(const uint8_t* codes, const uint8_t* scales, const float* const* inputs, int cols,
                              float* result) {
  const __m512 lookup = _mm512_loadu_ps(fp4_codes());
  const float* e4m3 = e4m3_signed();
  const __m128i mask15 = _mm_set1_epi8(15);
  __m512 acc[M]{};
  for (int k = 0; k < cols; k += 16) {
    const __m512 scale = _mm512_set1_ps(e4m3[scales[k / 16]]);
    const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + k / 2));
    const __m128i lo = _mm_and_si128(b8, mask15);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(b8, 4), mask15);
    const __m512i c16 = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi));
    const __m512 ws = _mm512_mul_ps(_mm512_permutexvar_ps(c16, lookup), scale);
    for (int r = 0; r < M; ++r) acc[r] = _mm512_fmadd_ps(ws, _mm512_loadu_ps(inputs[r] + k), acc[r]);
  }
  for (int r = 0; r < M; ++r) result[r] = _mm512_reduce_add_ps(acc[r]);
}

}  // namespace

FloatKernels float_avx512(int dtype) {
  FloatKernels k;
  switch (dtype) {
#define FLYX_DOT(T, B, N)                                                                                              \
  case T:                                                                                                              \
    k.one = vector_dot_512<T, B, N>;                                                                                   \
    k.rows[0] = vector_dot_512_rows<T, B, N, 2>;                                                                       \
    k.rows[1] = vector_dot_512_rows<T, B, N, 4>;                                                                       \
    k.rows[2] = vector_dot_512_rows<T, B, N, 8>;                                                                       \
    k.shared = project_shared<float, vector_dot_512_rows<T, B, N, 2>, vector_dot_512_rows<T, B, N, 4>,                 \
                              vector_dot_512_rows<T, B, N, 8>>;                                                        \
    break
    FLYX_DOT(FLYX_DT_GGML_NVFP4, block_nvfp4, 64);
    FLYX_DOT(FLYX_DT_GGML_Q2_0, block_q2_0, 64);
    FLYX_DOT(FLYX_DT_GGML_MXFP4, block_mxfp4, 32);
    FLYX_DOT(FLYX_DT_GGML_IQ4_NL, block_iq4_nl, 32);
#undef FLYX_DOT
    default:
      break;
  }
  return k;
}

QuantKernels iq_avx512_vnni(int dtype) {
  QuantKernels k;
  switch (dtype) {
#define FLYX_IQ(T, B)                                                                                                  \
  case T:                                                                                                              \
    k.one = iq_dot_vnni<T, B>;                                                                                         \
    k.rows[0] = iq_dot_vnni_rows<T, B, 2>;                                                                             \
    k.rows[1] = iq_dot_vnni_rows<T, B, 4>;                                                                             \
    k.rows[2] = iq_dot_vnni_rows<T, B, 8>;                                                                             \
    k.shared =                                                                                                         \
        project_shared<ColdQ8, iq_dot_vnni_rows<T, B, 2>, iq_dot_vnni_rows<T, B, 4>, iq_dot_vnni_rows<T, B, 8>>;       \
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

SplitF32Kernels nvfp4_split_f32_avx512() {
  SplitF32Kernels k;
  k.rows[0] = nvfp4_split_f32_512_rows<1>;
  k.rows[1] = nvfp4_split_f32_512_rows<2>;
  k.rows[2] = nvfp4_split_f32_512_rows<4>;
  k.rows[3] = nvfp4_split_f32_512_rows<8>;
  return k;
}

}  // namespace flyx::cuda::cold_simd
#endif
