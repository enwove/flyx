// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cold_dot.cpp's AVX2 kernels: the float-input dots of every cold block type, the IQ dots against ColdQ8 inputs, the
// NVFP4 split-plane float dot, and the group rounding of the inputs; built for AVX2 with FMA and F16C (cold_simd.h).
#include "backends/cuda/runtime/offload/cold_simd.h"

#ifdef FLYX_COLD_X86
#include "backends/cuda/runtime/offload/cold_dot_x86.h"

namespace flyx::cuda::cold_simd {
namespace {

// The same group quantization as ops::round_q8_group. Keep floats for a float dot or pack signed bytes for IQ.
template <bool Bytes>
void round_groups(const float* input, ColdQ8* bytes, float* floats, int cols) {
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
      if constexpr (Bytes)
        std::memset(static_cast<void*>(&bytes[i / 32]), 0, sizeof(ColdQ8));
      else
        std::memset(floats + i, 0, 32 * sizeof(float));
      continue;
    }
    if constexpr (Bytes) bytes[i / 32].d = scale;
    const __m256 d = _mm256_set1_ps(scale);
    for (int j = 0; j < 4; ++j) {
      auto finite = _mm256_and_ps(x[j], _mm256_cmp_ps(x[j], x[j], _CMP_ORD_Q));
      auto q = _mm256_round_ps(_mm256_div_ps(finite, d), _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC);
      q = _mm256_min_ps(_mm256_set1_ps(127.f), _mm256_max_ps(_mm256_set1_ps(-127.f), q));
      if constexpr (Bytes) {
        const auto ints = _mm256_cvttps_epi32(q);
        const auto shorts = _mm_packs_epi32(_mm256_castsi256_si128(ints), _mm256_extracti128_si256(ints, 1));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(bytes[i / 32].q + 8 * j), _mm_packs_epi16(shorts, shorts));
      } else {
        _mm256_storeu_ps(floats + i + 8 * j, _mm256_mul_ps(d, _mm256_add_ps(q, _mm256_setzero_ps())));
      }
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

// The eight codes share a scale. Byte loads use memcpy because GGUF rows need only block alignment.
FLYX_DOT_INLINE __m256i bytes8(const void* src) {
  return _mm256_cvtepu8_epi32(_mm_loadl_epi64(static_cast<const __m128i*>(src)));
}

FLYX_DOT_INLINE __m256i bits8(const uint8_t* src, int shift, int mask) {
  return _mm256_and_si256(_mm256_srl_epi32(bytes8(src), _mm_cvtsi32_si128(shift)), _mm256_set1_epi32(mask));
}

template <int Type, class Block>
FLYX_DOT_INLINE __m256 k_weights(const Block& b, int k, const float* half) {
  // Unsigned: MSVC rounds signed / and % toward zero with branches on every step.
  const unsigned j = unsigned(k) % 256, group = j / 32, lane = j % 32, part = j / 128;
  __m256i code;
  float scale, minimum = 0;
  if constexpr (Type == FLYX_DT_GGML_Q2_K) {
    code = bits8(b.qs + part * 32 + lane, 2 * (group % 4), 3);
    scale = half[b.data.data.d] * to_float(b.scales[j / 16] & 15);
    minimum = half[b.data.data.dmin] * to_float(b.scales[j / 16] >> 4);
  } else if constexpr (Type == FLYX_DT_GGML_Q3_K) {
    const unsigned g = j / 16;
    const int s = ((b.scales[g % 8] >> (4 * (g / 8))) & 15) | (((b.scales[8 + g % 4] >> (2 * (g / 4))) & 3) << 4);
    const auto low = bits8(b.qs + part * 32 + lane, 2 * (group % 4), 3);
    const auto high = _mm256_slli_epi32(bits8(b.hmask + lane, group, 1), 2);
    code = _mm256_sub_epi32(_mm256_add_epi32(low, high), _mm256_set1_epi32(4));
    scale = half[b.d] * to_float(s - 32);
  } else if constexpr (Type == FLYX_DT_GGML_Q4_K || Type == FLYX_DT_GGML_Q5_K) {
    int s, m;
    k_scale_min6(b.scales, group, &s, &m);
    code = bits8(b.qs + group / 2 * 32 + lane, 4 * (group % 2), 15);
    if constexpr (Type == FLYX_DT_GGML_Q5_K)
      code = _mm256_or_si256(code, _mm256_slli_epi32(bits8(b.qh + lane, group, 1), 4));
    scale = half[b.data.data.d] * to_float(s);
    minimum = half[b.data.data.dmin] * to_float(m);
  } else {
    const auto low = bits8(b.ql + part * 64 + group % 2 * 32 + lane, (group % 4) / 2 * 4, 15);
    const auto high = _mm256_slli_epi32(bits8(b.qh + part * 32 + lane, (group % 4) * 2, 3), 4);
    code = _mm256_sub_epi32(_mm256_or_si256(low, high), _mm256_set1_epi32(32));
    scale = half[b.d] * to_float(b.scales[j / 16]);
  }
  return _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(code), _mm256_set1_ps(scale)), _mm256_set1_ps(minimum));
}

// Eight 4-bit codes (8 bytes, the low or the high nibbles) through a 16-entry byte table (vpshufb), as float32.
FLYX_DOT_INLINE __m256 nibble_values(const uint8_t* bytes, bool high, __m128i table) {
  __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bytes));
  if (high) b = _mm_srli_epi16(b, 4);
  const __m128i values = _mm_shuffle_epi8(table, _mm_and_si128(b, _mm_set1_epi8(15)));
  return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(values));
}

// Load each GGUF block once, then unpack eight neighboring weights per vector.
template <int Type, class Block, int Span, int M>
FLYX_DOT_KERNEL void vector_dot_rows(const uint8_t* row, const float* const* inputs, int cols, float* result) {
  if (cols % Span) {
    for (int r = 0; r < M; ++r) result[r] = cold_dot_scalar(Type, row, inputs[r], cols);
    return;
  }
  __m256 acc[M]{};
  const __m256i lanes = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
  // The 4-bit types' byte tables: e2m1 doubled (kvalues_mxfp4), or IQ4's (kvalues_iq4nl).
  const __m128i table = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
      Type == FLYX_DT_GGML_IQ4_NL || Type == FLYX_DT_GGML_IQ4_XS ? kvalues_iq4nl : kvalues_mxfp4));
  const float* half = nullptr;
  if constexpr (Type != FLYX_DT_BF16 && Type != FLYX_DT_GGML_NVFP4 && Type != FLYX_DT_GGML_MXFP4) half = cold_half_values();
  for (int base = 0; base < cols; base += Span) {
    const auto b = load_block<Block>(row, size_t(base / Span));
    __m256 a[M];
    for (int r = 0; r < M; ++r) a[r] = acc[r];
    for (int k = 0; k < Span; k += 8) {
      __m256 w;
      if constexpr (Type == FLYX_DT_BF16) {
        __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b.data()));
        w = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
      } else if constexpr (Type == FLYX_DT_GGML_Q8_0) {
        const auto codes = _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(b.qs + k % 32)));
        w = _mm256_mul_ps(_mm256_cvtepi32_ps(codes), _mm256_set1_ps(half[b.d]));
      } else if constexpr (Type == FLYX_DT_GGML_Q2_K || Type == FLYX_DT_GGML_Q3_K || Type == FLYX_DT_GGML_Q4_K ||
                           Type == FLYX_DT_GGML_Q5_K || Type == FLYX_DT_GGML_Q6_K) {
        w = k_weights<Type>(b, k, half);
      } else if constexpr (Type == FLYX_DT_GGML_NVFP4 || Type == FLYX_DT_GGML_MXFP4) {
        constexpr bool nv = Type == FLYX_DT_GGML_NVFP4;
        const int group = k % 64 / 16;
        const uint8_t* packed = b.qs + (nv ? group * 8 : (k & 8));
        float scale;
        if constexpr (nv)
          scale = fp4_scales_nv()[b.d[group]];
        else
          scale = fp4_scales_mx()[b.e];
        // e2m1 values: half the doubled codes (NVFP4, exact), or the doubled codes times the halved e8m0 (MXFP4).
        __m256 magnitudes = nibble_values(packed, (k & (nv ? 8 : 16)) != 0, table);
        if constexpr (nv) magnitudes = _mm256_mul_ps(magnitudes, _mm256_set1_ps(.5f));
        w = _mm256_mul_ps(magnitudes, _mm256_set1_ps(scale));
      } else if constexpr (Type == FLYX_DT_GGML_IQ4_NL || Type == FLYX_DT_GGML_IQ4_XS) {
        const uint8_t* packed;
        float sc_scale = half[b.d];
        if constexpr (Type == FLYX_DT_GGML_IQ4_XS) {
          const int ib = k / 32;
          const int sc6 = ((b.scales_l[ib / 2] >> (4 * (ib % 2))) & 15) | (((b.scales_h >> (2 * ib)) & 3) << 4);
          sc_scale *= to_float(sc6 - 32);
          packed = b.qs + 16 * ib + (k & 8);
        } else {
          packed = b.qs + (k & 8);
        }
        w = _mm256_mul_ps(nibble_values(packed, (k & 16) != 0, table), _mm256_set1_ps(sc_scale));
      } else if constexpr (Type == FLYX_DT_GGML_Q2_0) {
        uint16_t word;
        std::memcpy(&word, b.qs + (k % 64) / 4, 2);
        auto code = _mm256_srlv_epi32(_mm256_set1_epi32(word), _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14));
        code = _mm256_sub_epi32(_mm256_and_si256(code, _mm256_set1_epi32(3)), _mm256_set1_epi32(1));
        w = _mm256_mul_ps(_mm256_cvtepi32_ps(code), _mm256_set1_ps(half[b.d]));
      } else {
        const int j = k % 256, g = j / 8, t = g % 4;
        uint64_t grid;
        int signs = 0;
        float scale, bias = 0;
        if constexpr (Type == FLYX_DT_GGML_IQ1_S) {
          const unsigned h = b.qh[g / 4];
          grid = iq1s_grid[b.qs[g] | (((h >> (3 * t)) & 7) << 8)];
          scale = half[b.d] * to_float(int(2 * ((h >> 12) & 7) + 1));
          bias = (h & 0x8000) ? -.125f : .125f;
        } else if constexpr (Type == FLYX_DT_GGML_IQ2_XXS) {
          const auto* p = reinterpret_cast<const uint8_t*>(b.qs) + 8 * (g / 4);
          const auto aux = word_at(p + 4);
          signs = ksigns_iq2xs[(aux >> (7 * t)) & 127];
          grid = iq2xxs_grid[p[t]];
          scale = half[b.d] * (.5f + to_float(int(aux >> 28))) * .25f;
        } else if constexpr (Type == FLYX_DT_GGML_IQ2_XS) {
          grid = iq2xs_grid[b.qs[g] & 511];
          signs = ksigns_iq2xs[b.qs[g] >> 9];
          scale = half[b.d] * (.5f + to_float((b.scales[g / 4] >> (4 * (t / 2))) & 15)) * .25f;
        } else if constexpr (Type == FLYX_DT_GGML_IQ2_S) {
          grid = iq2s_grid[b.qs[g] | (((b.qh[g / 4] >> (2 * t)) & 3) << 8)];
          signs = b.qs[32 + g];
          scale = half[b.d] * (.5f + to_float((b.scales[g / 4] >> (4 * (t / 2))) & 15)) * .25f;
        } else {
          auto aux = word_at(b.qs + 64 + 4 * (g / 4));
          grid = uint64_t(iq3xxs_grid[b.qs[2 * g]]) | (uint64_t(iq3xxs_grid[b.qs[2 * g + 1]]) << 32);
          signs = ksigns_iq2xs[(aux >> (7 * t)) & 127];
          scale = half[b.d] * (.5f + to_float(int(aux >> 28))) * .5f;
        }
        const auto bytes = _mm_cvtsi64_si128(static_cast<long long>(grid));
        if constexpr (Type == FLYX_DT_GGML_IQ1_S)
          w = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)), _mm256_set1_ps(bias));
        else {
          auto n = _mm256_cvtepu8_epi32(bytes);
          auto mask = _mm256_cmpeq_epi32(_mm256_and_si256(lanes, _mm256_set1_epi32(signs)), lanes);
          w = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_xor_si256(n, mask), mask));
        }
        w = _mm256_mul_ps(w, _mm256_set1_ps(scale));
      }
      for (int r = 0; r < M; ++r) a[r] = _mm256_fmadd_ps(w, _mm256_loadu_ps(inputs[r] + base + k), a[r]);
    }
    for (int r = 0; r < M; ++r) acc[r] = a[r];
  }
  for (int r = 0; r < M; ++r) {
    alignas(32) float sums[8];
    _mm256_store_ps(sums, acc[r]);
    float sum = 0;
    for (float v : sums) sum += v;
    result[r] = sum;
  }
}

template <int Type, class Block, int Span> FLYX_DOT_KERNEL float vector_dot(const uint8_t* row, const float* x, int cols) {
  float sum;
  vector_dot_rows<Type, Block, Span, 1>(row, &x, cols, &sum);
  return sum;
}

// Eight bf16 values: the float dot's BF16 "block".
struct Bf16Eight {
  uint16_t v[8];
  const uint16_t* data() const { return v; }
};

template <int M>
FLYX_DOT_KERNEL void nvfp4_split_f32_rows(const uint8_t* codes, const uint8_t* scales, const float* const* inputs, int cols,
                          float* result) {
  const __m256 lut_lo = _mm256_loadu_ps(fp4_codes());
  const __m256 lut_hi = _mm256_loadu_ps(fp4_codes() + 8);
  const float* e4m3 = e4m3_signed();
  const __m128i mask15 = _mm_set1_epi8(15);
  __m256 acc[M]{};
  for (int k = 0; k < cols; k += 16) {
    const __m256 scale = _mm256_set1_ps(e4m3[scales[k / 16]]);
    for (int j = 0; j < 2; ++j) {
      uint32_t raw = 0;
      std::memcpy(&raw, codes + k / 2 + 4 * j, 4);
      const __m128i b4 = _mm_cvtsi32_si128(int(raw));
      const __m128i lo = _mm_and_si128(b4, mask15);
      const __m128i hi = _mm_and_si128(_mm_srli_epi16(b4, 4), mask15);
      const __m256i c8 = _mm256_cvtepu8_epi32(_mm_unpacklo_epi8(lo, hi));
      const __m256 w = _mm256_blendv_ps(_mm256_permutevar8x32_ps(lut_lo, c8), _mm256_permutevar8x32_ps(lut_hi, c8),
                                        _mm256_castsi256_ps(_mm256_slli_epi32(c8, 28)));
      const __m256 ws = _mm256_mul_ps(w, scale);
      for (int r = 0; r < M; ++r) acc[r] = _mm256_fmadd_ps(ws, _mm256_loadu_ps(inputs[r] + k + 8 * j), acc[r]);
    }
  }
  for (int r = 0; r < M; ++r) {
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, acc[r]);
    float sum = 0.f;
    for (float v : lanes) sum += v;
    result[r] = sum;
  }
}

}  // namespace

void round_groups_avx2(const float* input, ColdQ8* bytes, float* floats, int cols) {
  if (bytes)
    round_groups<true>(input, bytes, nullptr, cols);
  else
    round_groups<false>(input, nullptr, floats, cols);
}

FloatKernels float_avx2(int dtype) {
  FloatKernels k;
  switch (dtype) {
#define FLYX_DOT(T, B, N)                                                                                              \
  case T:                                                                                                              \
    k.one = vector_dot<T, B, N>;                                                                                       \
    k.rows[0] = vector_dot_rows<T, B, N, 2>;                                                                           \
    k.rows[1] = vector_dot_rows<T, B, N, 4>;                                                                           \
    k.rows[2] = vector_dot_rows<T, B, N, 8>;                                                                           \
    k.shared = project_shared<float, vector_dot_rows<T, B, N, 2>, vector_dot_rows<T, B, N, 4>,                         \
                              vector_dot_rows<T, B, N, 8>>;                                                            \
    break
    FLYX_DOT(FLYX_DT_BF16, Bf16Eight, 8);
    FLYX_DOT(FLYX_DT_GGML_Q2_K, block_q2_K, 256);
    FLYX_DOT(FLYX_DT_GGML_Q3_K, block_q3_K, 256);
    FLYX_DOT(FLYX_DT_GGML_Q4_K, block_q4_K, 256);
    FLYX_DOT(FLYX_DT_GGML_Q5_K, block_q5_K, 256);
    FLYX_DOT(FLYX_DT_GGML_Q6_K, block_q6_K, 256);
    FLYX_DOT(FLYX_DT_GGML_Q8_0, block_q8_0, 32);
    FLYX_DOT(FLYX_DT_GGML_NVFP4, block_nvfp4, 64);
    FLYX_DOT(FLYX_DT_GGML_MXFP4, block_mxfp4, 32);
    FLYX_DOT(FLYX_DT_GGML_Q2_0, block_q2_0, 64);
    FLYX_DOT(FLYX_DT_GGML_IQ4_NL, block_iq4_nl, 32);
    FLYX_DOT(FLYX_DT_GGML_IQ4_XS, block_iq4_xs, 256);
    FLYX_DOT(FLYX_DT_GGML_IQ1_S, block_iq1_s, 256);
    FLYX_DOT(FLYX_DT_GGML_IQ2_S, block_iq2_s, 256);
    FLYX_DOT(FLYX_DT_GGML_IQ2_XS, block_iq2_xs, 256);
    FLYX_DOT(FLYX_DT_GGML_IQ2_XXS, block_iq2_xxs, 256);
    FLYX_DOT(FLYX_DT_GGML_IQ3_XXS, block_iq3_xxs, 256);
#undef FLYX_DOT
    default:
      break;
  }
  return k;
}

QuantKernels iq_avx2(int dtype) {
  QuantKernels k;
  switch (dtype) {
#define FLYX_IQ(T, B)                                                                                                  \
  case T:                                                                                                              \
    k.one = iq_dot<T, B>;                                                                                              \
    k.rows[0] = iq_dot_rows<T, B, 2>;                                                                                  \
    k.rows[1] = iq_dot_rows<T, B, 4>;                                                                                  \
    k.rows[2] = iq_dot_rows<T, B, 8>;                                                                                  \
    k.shared = project_shared<ColdQ8, iq_dot_rows<T, B, 2>, iq_dot_rows<T, B, 4>, iq_dot_rows<T, B, 8>>;               \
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

SplitF32Kernels nvfp4_split_f32_avx2() {
  SplitF32Kernels k;
  k.rows[0] = nvfp4_split_f32_rows<1>;
  k.rows[1] = nvfp4_split_f32_rows<2>;
  k.rows[2] = nvfp4_split_f32_rows<4>;
  k.rows[3] = nvfp4_split_f32_rows<8>;
  return k;
}

}  // namespace flyx::cuda::cold_simd
#endif
