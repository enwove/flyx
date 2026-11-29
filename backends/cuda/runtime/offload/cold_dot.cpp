// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/expert_store.h"
#include "ops/dtype/ref.h"

#include <array>
#include <type_traits>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#define FLYX_AVX512 __declspec(noinline)
#define FLYX_VNNI __declspec(noinline)
#define FLYX_BF16 __declspec(noinline)
#define FLYX_AVX2 __declspec(noinline)
#define FLYX_AVX_INLINE __forceinline
#define FLYX_BH(v) (v)
#else
#define FLYX_AVX512 __attribute__((target("avx512f,avx512bw,avx512dq,fma")))
#define FLYX_VNNI __attribute__((target("avx512f,avx512bw,avx512dq,avx512vnni,fma")))
#define FLYX_BF16 __attribute__((target("avx2,avx512f,avx512bw,avx512dq,avx512vl,avx512bf16,fma")))
#define FLYX_AVX2 __attribute__((target("avx2,fma")))
#define FLYX_AVX_INLINE inline __attribute__((target("avx2,fma"), always_inline))
#define FLYX_BH(v) ((__m512bh)(v))
#endif
#endif

namespace flyx::cuda {
using namespace ops::ggml;

float cold_dot_scalar(int dtype, const uint8_t* row, const float* x, int cols) {
  flyx_tensor_view v{};
  v.dtype = dtype;
  v.data = row;
  float sum = 0;
  for (int i = 0; i < cols; ++i) sum = std::fma(float(ops::load(&v, i)), x[i], sum);
  return sum;
}

#ifdef FLYX_AVX2
namespace {

const auto kFp4Codes = [] {
  std::array<float, 16> codes{};
  for (size_t i = 0; i < codes.size(); ++i) codes[i] = .5f * kvalues_mxfp4[i];
  return codes;
}();

template <bool Nv>
const float* fp4_scales() {
  static const auto scales = [] {
    std::array<float, 256> table{};
    for (int i = 0; i < 256; ++i) {
      const int v = i & 127;
      if constexpr (Nv)
        table[i] = v == 127 ? 0.f : v < 8 ? std::ldexp(float(v), -9) : std::ldexp(float(8 + (v & 7)), (v >> 3) - 10);
      else
        table[i] = std::ldexp(1.f, i - 128);  // half scale keeps exponent 255 representable
    }
    return table;
  }();
  return scales.data();
}

#ifdef _MSC_VER
#if defined(__clang__)
__attribute__((target("xsave")))
#endif
uint64_t
enabled_xstate() {
  return _xgetbv(0);
}
#endif

bool has_avx2() {
#if defined(_MSC_VER)
  int r[4];
  __cpuid(r, 0);
  if (r[0] < 7) return false;
  __cpuidex(r, 1, 0);
  constexpr int flags = (1 << 12) | (1 << 27) | (1 << 28);
  if ((r[2] & flags) != flags || (enabled_xstate() & 6) != 6) return false;
  __cpuidex(r, 7, 0);
  return (r[1] & (1 << 5)) != 0;
#else
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

// The same group quantization as ops::round_q8_group. Keep floats for a float dot or pack signed bytes for IQ.
template <bool Bytes>
FLYX_AVX2 void round_groups_avx2(const float* input, ColdQ8* bytes, float* floats, int cols) {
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
    if (!(scale > 0.f) || !std::isfinite(scale)) {
      if constexpr (Bytes)
        bytes[i / 32] = {};
      else
        std::fill_n(floats + i, 32, 0.f);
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

const float* half_scales() {
  static const auto table = [] {
    std::array<float, 65536> values{};
    for (size_t i = 0; i < values.size(); ++i) values[i] = float(half(uint16_t(i)));
    return values;
  }();
  return table.data();
}

bool has_avx512() {
#if defined(_MSC_VER)
  if (!has_avx2() || (enabled_xstate() & 0xe6) != 0xe6) return false;
  int r[4];
  __cpuidex(r, 7, 0);
  constexpr unsigned needed = (1u << 16) | (1u << 17) | (1u << 30);
  return (unsigned(r[1]) & needed) == needed;
#else
  return has_avx2() && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512dq");
#endif
}

bool has_vnni() {
#if defined(_MSC_VER)
  int r[4];
  __cpuidex(r, 7, 0);
  return has_avx512() && (r[2] & (1 << 11));
#else
  return has_avx512() && __builtin_cpu_supports("avx512vnni");
#endif
}

// AVX512_BF16 (vdpbf16ps): CPUID leaf 7 subleaf 1, EAX bit 5, beside AVX-512 F, BW, DQ and VL.
bool has_bf16() {
#if defined(_MSC_VER)
  int r[4];
  __cpuidex(r, 7, 0);
  if (!has_avx512() || !(unsigned(r[1]) & (1u << 31)) || r[0] < 1) return false;  // VL, and subleaf 1 exists
  __cpuidex(r, 7, 1);
  return (r[0] & (1 << 5)) != 0;
#else
  return has_avx512() && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512bf16");
#endif
}

uint64_t signed_grid(uint64_t grid, uint8_t signs) {
  static const auto masks = [] {
    std::array<uint64_t, 256> m{};
    for (int s = 0; s < 256; ++s)
      for (int i = 0; i < 8; ++i)
        if (s & (1 << i)) m[s] |= uint64_t(255) << (8 * i);
    return m;
  }();
  // All IQ2 and IQ3 grid magnitudes are positive, so the bytewise negations cannot carry.
  const uint64_t mask = masks[signs];
  return (grid ^ mask) + (mask & 0x0101010101010101ull);
}

uint64_t ternary_grid(unsigned index, bool minus) {
  static const auto table = [] {
    std::array<std::array<uint64_t, 2048>, 2> t{};
    for (int neg = 0; neg < 2; ++neg)
      for (int i = 0; i < 2048; ++i)
        for (int j = 0; j < 8; ++j) {
          int v = int(int8_t(iq1s_grid[i] >> (8 * j))) * 8 + (neg ? -1 : 1);
          t[neg][i] |= uint64_t(uint8_t(v)) << (j * 8);
        }
    return t;
  }();
  return table[minus][index];
}

struct Q8Weights {
  uint64_t codes[4];
  float scale[2];
};

template <int Type, class B>
inline Q8Weights q8_weights(const B& b, int group, const float* half) {
  Q8Weights w;
  constexpr bool halves = Type == FLYX_DT_GGML_IQ2_S || Type == FLYX_DT_GGML_IQ2_XS;
  const float d = half[b.d];
  if constexpr (halves) {
    const auto factors = b.scales[group];
    w.scale[0] = (.125f * d) * (2 * (factors & 15) + 1);
    w.scale[1] = (.125f * d) * (2 * (factors >> 4) + 1);
  }
  if constexpr (Type == FLYX_DT_GGML_IQ1_S) {
    const unsigned h = b.qh[group];
    w.scale[0] = w.scale[1] = (.125f * d) * (2 * ((h >> 12) & 7) + 1);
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
    const uint32_t aux = u32_at(p + (iq3 ? 64 + 4 * group : 8 * group + 4));
    w.scale[0] = w.scale[1] = (iq3 ? .25f : .125f) * d * (2 * (aux >> 28) + 1);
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

template <int Type>
float iq_tail_dot(const uint8_t* row, const ColdQ8* x, int cols) {
  flyx_tensor_view v{};
  v.dtype = Type;
  v.data = row;
  float sum = 0;
  for (int i = 0; i < cols; ++i) sum = std::fma(float(ops::load(&v, i)), x[i / 32].d * x[i / 32].q[i % 32], sum);
  return sum;
}

template <int Type, class B, int M>
FLYX_AVX2 void iq_dot_avx2_rows(const uint8_t* row, const ColdQ8* const* inputs, int cols, float* result) {
  if (cols % 256) {
    for (int r = 0; r < M; ++r) result[r] = iq_tail_dot<Type>(row, inputs[r], cols);
    return;
  }
  const float* half = half_scales();
  __m256 acc[M]{};
  for (int k = 0; k < cols; k += 256) {
    const B b = block_at<B>(row, size_t(k / 256));
    for (int g = 0; g < 8; ++g) {
      const auto w = q8_weights<Type>(b, g, half);
      const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.codes));
      for (int r = 0; r < M; ++r) {
        const auto* x = inputs[r] + k / 32 + g;
        const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x->q));
        const auto p = _mm256_maddubs_epi16(_mm256_abs_epi8(v), _mm256_sign_epi8(a, v));
        const auto sum = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
        const auto scale = _mm256_set_m128(_mm_set1_ps(x->d * w.scale[1]), _mm_set1_ps(x->d * w.scale[0]));
        acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), scale, acc[r]);
      }
    }
  }
  for (int r = 0; r < M; ++r) {
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, acc[r]);
    float sum = 0;
    for (float v : lanes) sum += v;
    result[r] = sum;
  }
}

template <int Type, class B> FLYX_AVX2 float iq_dot_avx2(const uint8_t* row, const ColdQ8* x, int cols) {
  float sum;
  iq_dot_avx2_rows<Type, B, 1>(row, &x, cols, &sum);
  return sum;
}

template <int Type, class B, int M>
FLYX_VNNI void iq_dot_vnni_rows(const uint8_t* row, const ColdQ8* const* inputs, int cols, float* result) {
  if (cols % 256) {
    for (int r = 0; r < M; ++r) result[r] = iq_tail_dot<Type>(row, inputs[r], cols);
    return;
  }
  const float* half = half_scales();
  __m512 acc[M]{};
  for (int k = 0; k < cols; k += 256) {
    const B b = block_at<B>(row, size_t(k / 256));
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
        acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), scale, acc[r]);
      }
    }
  }
  for (int r = 0; r < M; ++r) result[r] = _mm512_reduce_add_ps(acc[r]);
}

template <int Type, class B> FLYX_VNNI float iq_dot_vnni(const uint8_t* row, const ColdQ8* x, int cols) {
  float sum;
  iq_dot_vnni_rows<Type, B, 1>(row, &x, cols, &sum);
  return sum;
}
// The eight codes share a scale. Byte loads use memcpy because GGUF rows need only block alignment.
FLYX_AVX_INLINE __m256i bytes8(const void* src) {
  uint64_t bytes;
  std::memcpy(&bytes, src, sizeof(bytes));
  return _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(bytes));
}

FLYX_AVX_INLINE __m256i bits8(const uint8_t* src, int shift, int mask) {
  return _mm256_and_si256(_mm256_srl_epi32(bytes8(src), _mm_cvtsi32_si128(shift)), _mm256_set1_epi32(mask));
}

template <int Type, class Block>
FLYX_AVX_INLINE __m256 k_weights(const Block& b, int k, const float* half) {
  const int j = k % 256, group = j / 32, lane = j % 32, part = j / 128;
  __m256i code;
  float scale, minimum = 0;
  if constexpr (Type == FLYX_DT_GGML_Q2_K) {
    code = bits8(b.qs + part * 32 + lane, 2 * (group % 4), 3);
    scale = half[b.data.data.d] * (b.scales[j / 16] & 15);
    minimum = half[b.data.data.dmin] * (b.scales[j / 16] >> 4);
  } else if constexpr (Type == FLYX_DT_GGML_Q3_K) {
    const int g = j / 16;
    const int s = ((b.scales[g % 8] >> (4 * (g / 8))) & 15) | (((b.scales[8 + g % 4] >> (2 * (g / 4))) & 3) << 4);
    const auto low = bits8(b.qs + part * 32 + lane, 2 * (group % 4), 3);
    const auto high = _mm256_slli_epi32(bits8(b.hmask + lane, group, 1), 2);
    code = _mm256_sub_epi32(_mm256_add_epi32(low, high), _mm256_set1_epi32(4));
    scale = half[b.d] * (s - 32);
  } else if constexpr (Type == FLYX_DT_GGML_Q4_K || Type == FLYX_DT_GGML_Q5_K) {
    int s, m;
    k_scale_min(b.scales, group, &s, &m);
    code = bits8(b.qs + group / 2 * 32 + lane, 4 * (group % 2), 15);
    if constexpr (Type == FLYX_DT_GGML_Q5_K)
      code = _mm256_or_si256(code, _mm256_slli_epi32(bits8(b.qh + lane, group, 1), 4));
    scale = half[b.data.data.d] * s;
    minimum = half[b.data.data.dmin] * m;
  } else {
    const auto low = bits8(b.ql + part * 64 + group % 2 * 32 + lane, (group % 4) / 2 * 4, 15);
    const auto high = _mm256_slli_epi32(bits8(b.qh + part * 32 + lane, (group % 4) * 2, 3), 4);
    code = _mm256_sub_epi32(_mm256_or_si256(low, high), _mm256_set1_epi32(32));
    scale = half[b.d] * b.scales[j / 16];
  }
  return _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(code), _mm256_set1_ps(scale)), _mm256_set1_ps(minimum));
}

// Load each GGUF block once, then unpack eight neighboring weights per vector.
template <int Type, class Block, int Span, int M>
FLYX_AVX2 void vector_dot_rows(const uint8_t* row, const float* const* inputs, int cols, float* result) {
  if (cols % Span) {
    for (int r = 0; r < M; ++r) result[r] = cold_dot_scalar(Type, row, inputs[r], cols);
    return;
  }
  __m256 acc[M]{};
  const __m256i lanes = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
  const float* half = nullptr;
  if constexpr (Type != FLYX_DT_BF16 && Type != FLYX_DT_GGML_NVFP4 && Type != FLYX_DT_GGML_MXFP4) half = half_scales();
  for (int base = 0; base < cols; base += Span) {
    const auto b = block_at<Block>(row, size_t(base / Span));
    for (int k = 0; k < Span; k += 8) {
      __m256 w;
      if constexpr (Type == FLYX_DT_BF16) {
        __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b.data()));
        w = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
      } else if constexpr (Type == FLYX_DT_GGML_Q8_0) {
        uint64_t bytes;
        std::memcpy(&bytes, b.qs + k % 32, 8);
        const auto codes = _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(bytes));
        w = _mm256_mul_ps(_mm256_cvtepi32_ps(codes), _mm256_set1_ps(half[b.d]));
      } else if constexpr (Type == FLYX_DT_GGML_Q2_K || Type == FLYX_DT_GGML_Q3_K || Type == FLYX_DT_GGML_Q4_K ||
                           Type == FLYX_DT_GGML_Q5_K || Type == FLYX_DT_GGML_Q6_K) {
        w = k_weights<Type>(b, k, half);
      } else if constexpr (Type == FLYX_DT_GGML_NVFP4 || Type == FLYX_DT_GGML_MXFP4) {
        constexpr bool nv = Type == FLYX_DT_GGML_NVFP4;
        const int group = k % 64 / 16;
        const uint8_t* packed = b.qs + (nv ? group * 8 : (k & 8));
        uint64_t bytes;
        std::memcpy(&bytes, packed, 8);
        __m256i codes = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(bytes));
        if (k & (nv ? 8 : 16)) codes = _mm256_srli_epi32(codes, 4);
        codes = _mm256_and_si256(codes, _mm256_set1_epi32(15));
        auto* scales = fp4_scales<nv>();
        float scale;
        if constexpr (nv)
          scale = scales[b.d[group]];
        else
          scale = scales[b.e];
        auto magnitudes = _mm256_i32gather_ps(kFp4Codes.data(), codes, 4);
        if constexpr (!nv) magnitudes = _mm256_add_ps(magnitudes, magnitudes);
        w = _mm256_mul_ps(magnitudes, _mm256_set1_ps(scale));
      } else if constexpr (Type == FLYX_DT_GGML_IQ4_NL) {
        uint64_t bytes;
        std::memcpy(&bytes, b.qs + (k & 8), 8);
        auto idx = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(bytes));
        if (k & 16) idx = _mm256_srli_epi32(idx, 4);
        idx = _mm256_and_si256(idx, _mm256_set1_epi32(15));
        static const auto magnitudes = [] {
          std::array<float, 16> values{};
          std::copy_n(kvalues_iq4nl, 16, values.begin());
          return values;
        }();
        w = _mm256_mul_ps(_mm256_i32gather_ps(magnitudes.data(), idx, 4), _mm256_set1_ps(half[b.d]));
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
          scale = half[b.d] * (2 * ((h >> 12) & 7) + 1);
          bias = (h & 0x8000) ? -.125f : .125f;
        } else if constexpr (Type == FLYX_DT_GGML_IQ2_XXS) {
          const auto* p = reinterpret_cast<const uint8_t*>(b.qs) + 8 * (g / 4);
          const auto aux = u32_at(p + 4);
          signs = ksigns_iq2xs[(aux >> (7 * t)) & 127];
          grid = iq2xxs_grid[p[t]];
          scale = half[b.d] * (.5f + (aux >> 28)) * .25f;
        } else if constexpr (Type == FLYX_DT_GGML_IQ2_XS) {
          grid = iq2xs_grid[b.qs[g] & 511];
          signs = ksigns_iq2xs[b.qs[g] >> 9];
          scale = half[b.d] * (.5f + ((b.scales[g / 4] >> (4 * (t / 2))) & 15)) * .25f;
        } else if constexpr (Type == FLYX_DT_GGML_IQ2_S) {
          grid = iq2s_grid[b.qs[g] | (((b.qh[g / 4] >> (2 * t)) & 3) << 8)];
          signs = b.qs[32 + g];
          scale = half[b.d] * (.5f + ((b.scales[g / 4] >> (4 * (t / 2))) & 15)) * .25f;
        } else {
          auto aux = u32_at(b.qs + 64 + 4 * (g / 4));
          grid = uint64_t(iq3xxs_grid[b.qs[2 * g]]) | (uint64_t(iq3xxs_grid[b.qs[2 * g + 1]]) << 32);
          signs = ksigns_iq2xs[(aux >> (7 * t)) & 127];
          scale = half[b.d] * (.5f + (aux >> 28)) * .5f;
        }
        const auto bytes = _mm_cvtsi64_si128(grid);
        if constexpr (Type == FLYX_DT_GGML_IQ1_S)
          w = _mm256_add_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)), _mm256_set1_ps(bias));
        else {
          auto n = _mm256_cvtepu8_epi32(bytes);
          auto mask = _mm256_cmpeq_epi32(_mm256_and_si256(lanes, _mm256_set1_epi32(signs)), lanes);
          w = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_xor_si256(n, mask), mask));
        }
        w = _mm256_mul_ps(w, _mm256_set1_ps(scale));
      }
      for (int r = 0; r < M; ++r) acc[r] = _mm256_fmadd_ps(w, _mm256_loadu_ps(inputs[r] + base + k), acc[r]);
    }
  }
  for (int r = 0; r < M; ++r) {
    alignas(32) float sums[8];
    _mm256_store_ps(sums, acc[r]);
    float sum = 0;
    for (float v : sums) sum += v;
    result[r] = sum;
  }
}

template <int Type, class Block, int Span> FLYX_AVX2 float vector_dot(const uint8_t* row, const float* x, int cols) {
  float sum;
  vector_dot_rows<Type, Block, Span, 1>(row, &x, cols, &sum);
  return sum;
}
// Sixteen adjacent FP4 weights share the activation load and fit the register lookup table.
template <int Type, class B, int Span, int M>
FLYX_AVX512 void vector_dot_512_rows(const uint8_t* row, const float* const* inputs, int cols, float* result) {
  if (cols % Span) {
    for (int r = 0; r < M; ++r) result[r] = cold_dot_scalar(Type, row, inputs[r], cols);
    return;
  }
  __m512 lookup;
  if constexpr (Type == FLYX_DT_GGML_IQ4_NL)
    lookup = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_iq4nl))));
  else
    lookup = _mm512_loadu_ps(kFp4Codes.data());
  const float* half = half_scales();
  __m512 acc[M]{};
  for (int k = 0; k < cols; k += Span) {
    const B b = block_at<B>(row, size_t(k / Span));
    for (int j = 0; j < Span; j += 16) {
      __m512 weights;
      float scale;
      if constexpr (Type == FLYX_DT_GGML_Q2_0) {
        uint32_t bits;
        std::memcpy(&bits, b.qs + j / 4, 4);
        const auto codes = _mm512_srlv_epi32(
            _mm512_set1_epi32(bits), _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30));
        weights =
            _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(codes, _mm512_set1_epi32(3)), _mm512_set1_epi32(1)));
        scale = half[b.d];
      } else {
        __m512i codes;
        if constexpr (Type == FLYX_DT_GGML_NVFP4) {
          const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(b.qs + j / 2));
          codes = _mm512_cvtepu8_epi32(_mm_unpacklo_epi64(bytes, _mm_srli_epi16(bytes, 4)));
          scale = fp4_scales<true>()[b.d[j / 16]];
        } else {
          codes = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b.qs)));
          if (j) codes = _mm512_srli_epi32(codes, 4);
          if constexpr (Type == FLYX_DT_GGML_MXFP4)
            scale = fp4_scales<false>()[b.e];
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

template <int Type, class B, int Span> FLYX_AVX512 float vector_dot_512(const uint8_t* row, const float* x, int cols) {
  float sum;
  vector_dot_512_rows<Type, B, Span, 1>(row, &x, cols, &sum);
  return sum;
}

// ---- expert_cpu_kernels=1 ----------------------------------------------------------------------------------------
// NVFP4 blocks of 64 values: four e4m3 scales, then 32 bytes of codes; group g's values 0..7 are the low nibbles of
// bytes 8g..8g+7 and its values 8..15 their high nibbles.  The kernels below decode a whole block at once and keep a
// row's sum in two independent accumulators, so neither the decode nor one dependency chain bounds them.

// The e2m1 codes as bfloat16 (exact), the upper 16 entries a copy for vpermw's 5-bit indices.
const auto kFp4Bf16 = [] {
  std::array<uint16_t, 32> t{};
  for (size_t i = 0; i < t.size(); ++i) {
    uint32_t bits;
    std::memcpy(&bits, &kFp4Codes[i % 16], 4);
    t[i] = uint16_t(bits >> 16);
  }
  return t;
}();

// The block's four e4m3 scales (sign ignored, 0x7F as zero) as floats, from their bits: (1 + m / 8) 2^(e - 7) for
// e > 0 through the float's own exponent, m 2^-9 for e == 0 (no denormal float arises on the way).
#define FLYX_E4M3X4(bytes, out)                                                                                        \
  do {                                                                                                                 \
    const __m128i e_ = _mm_and_si128(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(int(bytes))), _mm_set1_epi32(127));        \
    const __m128 normal_ = _mm_castsi128_ps(_mm_add_epi32(_mm_slli_epi32(e_, 20), _mm_set1_epi32(120 << 23)));        \
    const __m128 tiny_ = _mm_mul_ps(_mm_cvtepi32_ps(e_), _mm_set1_ps(1.f / 512));                                     \
    const __m128 s_ = _mm_blendv_ps(normal_, tiny_, _mm_castsi128_ps(_mm_cmplt_epi32(e_, _mm_set1_epi32(8))));        \
    out = _mm_andnot_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(e_, _mm_set1_epi32(127))), s_);                            \
  } while (0)

// bfloat16 inputs (the rounds' NVFP4 inputs are bf16 on the GPU too) against bf16 codes: vdpbf16ps sums each pair of
// exact products into a float lane, lanes 0..7 one group's and 8..15 the next one's, then one fused multiply-add
// applies the lanes' scales.
template <int M>
FLYX_BF16 void nvfp4_bf16_rows(const uint8_t* row, const uint16_t* const* inputs, int cols, float* result) {
  const __m512i lut = _mm512_loadu_si512(kFp4Bf16.data());
  const __m512i pick01 = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
  const __m512i pick23 = _mm512_setr_epi32(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m256i nibble = _mm256_set1_epi8(15);
  __m512 lo[M], hi[M];
  for (int r = 0; r < M; ++r) lo[r] = hi[r] = _mm512_setzero_ps();
  for (int k = 0; k < cols; k += 64) {
    const uint8_t* b = row + size_t(k / 64) * 36;
    uint32_t sbytes;
    std::memcpy(&sbytes, b, 4);
    __m128 s4;
    FLYX_E4M3X4(sbytes, s4);
    const __m512 s = _mm512_castps128_ps512(s4);
    const __m512 s01 = _mm512_permutexvar_ps(pick01, s), s23 = _mm512_permutexvar_ps(pick23, s);
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 4));
    const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
    const __m256i a = _mm256_unpacklo_epi64(low, high), c = _mm256_unpackhi_epi64(low, high);  // [g0 g2], [g1 g3]
    const __m512i w01 = _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(_mm256_permute2x128_si256(a, c, 0x20)), lut);
    const __m512i w23 = _mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(_mm256_permute2x128_si256(a, c, 0x31)), lut);
    for (int r = 0; r < M; ++r) {
      const __m512i x01 = _mm512_loadu_si512(inputs[r] + k), x23 = _mm512_loadu_si512(inputs[r] + k + 32);
      lo[r] = _mm512_fmadd_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), FLYX_BH(w01), FLYX_BH(x01)), s01, lo[r]);
      hi[r] = _mm512_fmadd_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), FLYX_BH(w23), FLYX_BH(x23)), s23, hi[r]);
    }
  }
  for (int r = 0; r < M; ++r) result[r] = _mm512_reduce_add_ps(_mm512_add_ps(lo[r], hi[r]));
}

FLYX_BF16 float nvfp4_bf16_dot(const uint8_t* row, const uint16_t* x, int cols) {
  float sum;
  nvfp4_bf16_rows<1>(row, &x, cols, &sum);
  return sum;
}

// float32 inputs on AVX-512 F: each group's codes through its scaled lookup table (exact products), two accumulators.
template <int M>
FLYX_AVX512 void nvfp4_fast512_rows(const uint8_t* row, const float* const* inputs, int cols, float* result) {
  const __m512 lut = _mm512_loadu_ps(kFp4Codes.data());
  const __m256i nibble = _mm256_set1_epi8(15);
  __m512 lo[M], hi[M];
  for (int r = 0; r < M; ++r) lo[r] = hi[r] = _mm512_setzero_ps();
  for (int k = 0; k < cols; k += 64) {
    const uint8_t* b = row + size_t(k / 64) * 36;
    uint32_t sbytes;
    std::memcpy(&sbytes, b, 4);
    __m128 s4;
    FLYX_E4M3X4(sbytes, s4);
    alignas(16) float sv[4];
    _mm_store_ps(sv, s4);
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 4));
    const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
    const __m256i a = _mm256_unpacklo_epi64(low, high), c = _mm256_unpackhi_epi64(low, high);  // [g0 g2], [g1 g3]
    const __m128i codes[4] = {_mm256_castsi256_si128(a), _mm256_castsi256_si128(c), _mm256_extracti128_si256(a, 1),
                              _mm256_extracti128_si256(c, 1)};
    __m512 w[4];
    for (int g = 0; g < 4; ++g)
      w[g] = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(codes[g]), _mm512_mul_ps(lut, _mm512_set1_ps(sv[g])));
    for (int r = 0; r < M; ++r) {
      const float* x = inputs[r] + k;
      lo[r] = _mm512_fmadd_ps(w[0], _mm512_loadu_ps(x), lo[r]);
      hi[r] = _mm512_fmadd_ps(w[1], _mm512_loadu_ps(x + 16), hi[r]);
      lo[r] = _mm512_fmadd_ps(w[2], _mm512_loadu_ps(x + 32), lo[r]);
      hi[r] = _mm512_fmadd_ps(w[3], _mm512_loadu_ps(x + 48), hi[r]);
    }
  }
  for (int r = 0; r < M; ++r) result[r] = _mm512_reduce_add_ps(_mm512_add_ps(lo[r], hi[r]));
}

FLYX_AVX512 float nvfp4_fast512_dot(const uint8_t* row, const float* x, int cols) {
  float sum;
  nvfp4_fast512_rows<1>(row, &x, cols, &sum);
  return sum;
}

// Q8_0 weights against the 8-bit inputs (ColdQ8: the GPU's q8 inputs): two 32-value blocks a vector, exact integer
// products of four values a lane (vpdpbusd on |w| and the input with w's sign), each lane's sum times the two
// blocks' scales into float.
template <int M>
FLYX_VNNI void q8_0_vnni_rows(const uint8_t* row, const ColdQ8* const* inputs, int cols, float* result) {
  const float* half = half_scales();
  __m512 acc[M];
  for (int r = 0; r < M; ++r) acc[r] = _mm512_setzero_ps();
  for (int k = 0; k < cols; k += 64) {
    const uint8_t* b0 = row + size_t(k / 32) * 34;
    const uint8_t* b1 = b0 + 34;
    uint16_t d0, d1;
    std::memcpy(&d0, b0, 2);
    std::memcpy(&d1, b1, 2);
    const __m512i w = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2))),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + 2)), 1);
    const __m512i magnitude = _mm512_abs_epi8(w);
    const __mmask64 negative = _mm512_movepi8_mask(w);
    const float w0 = half[d0], w1 = half[d1];
    for (int r = 0; r < M; ++r) {
      const ColdQ8* x = inputs[r] + k / 32;
      const __m512i v = _mm512_inserti64x4(
          _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[0].q))),
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[1].q)), 1);
      const __m512i signed_v = _mm512_mask_sub_epi8(v, negative, _mm512_setzero_si512(), v);
      const __m512i dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), magnitude, signed_v);
      const __m512 scale = _mm512_insertf32x8(_mm512_set1_ps(w0 * x[0].d), _mm256_set1_ps(w1 * x[1].d), 1);
      acc[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), scale, acc[r]);
    }
  }
  for (int r = 0; r < M; ++r) result[r] = _mm512_reduce_add_ps(acc[r]);
}

FLYX_VNNI float q8_0_vnni_dot(const uint8_t* row, const ColdQ8* x, int cols) {
  float sum;
  q8_0_vnni_rows<1>(row, &x, cols, &sum);
  return sum;
}
// AVX2: each group's eight magnitudes through vpermps from its scaled table, the sign from the code's bit 3.
template <int M>
FLYX_AVX2 void nvfp4_fast256_rows(const uint8_t* row, const float* const* inputs, int cols, float* result) {
  const __m256 magnitudes = _mm256_loadu_ps(kFp4Codes.data());  // codes 0..7: +0 .. 6
  const __m256i nibble = _mm256_set1_epi8(15), sign = _mm256_set1_epi32(int(0x80000000u));
  __m256 lo[M], hi[M];
  for (int r = 0; r < M; ++r) lo[r] = hi[r] = _mm256_setzero_ps();
  for (int k = 0; k < cols; k += 64) {
    const uint8_t* b = row + size_t(k / 64) * 36;
    uint32_t sbytes;
    std::memcpy(&sbytes, b, 4);
    __m128 s4;
    FLYX_E4M3X4(sbytes, s4);
    alignas(16) float sv[4];
    _mm_store_ps(sv, s4);
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 4));
    const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
    const __m256i a = _mm256_unpacklo_epi64(low, high), c = _mm256_unpackhi_epi64(low, high);  // [g0 g2], [g1 g3]
    const __m128i codes[4] = {_mm256_castsi256_si128(a), _mm256_castsi256_si128(c), _mm256_extracti128_si256(a, 1),
                              _mm256_extracti128_si256(c, 1)};
    for (int g = 0; g < 4; ++g) {
      const __m256 table = _mm256_mul_ps(magnitudes, _mm256_set1_ps(sv[g]));
      __m256 w[2];
      for (int h = 0; h < 2; ++h) {
        const __m256i idx = _mm256_cvtepu8_epi32(h ? _mm_srli_si128(codes[g], 8) : codes[g]);
        const __m256 m = _mm256_permutevar8x32_ps(table, idx);
        w[h] = _mm256_xor_ps(m, _mm256_castsi256_ps(_mm256_and_si256(_mm256_slli_epi32(idx, 28), sign)));
      }
      for (int r = 0; r < M; ++r) {
        const float* x = inputs[r] + k + 16 * g;
        lo[r] = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(x), lo[r]);
        hi[r] = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(x + 8), hi[r]);
      }
    }
  }
  for (int r = 0; r < M; ++r) {
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, _mm256_add_ps(lo[r], hi[r]));
    float sum = 0;
    for (float v : lanes) sum += v;
    result[r] = sum;
  }
}

FLYX_AVX2 float nvfp4_fast256_dot(const uint8_t* row, const float* x, int cols) {
  float sum;
  nvfp4_fast256_rows<1>(row, &x, cols, &sum);
  return sum;
}

// AVX2 Q8_0: a block's 32 exact products through vpmaddubsw (|w| at most 128 and |x| at most 127: no saturation) and
// vpmaddwd, eight lanes, each times the block's two scales into float.
template <int M>
FLYX_AVX2 void q8_0_avx2_rows(const uint8_t* row, const ColdQ8* const* inputs, int cols, float* result) {
  const float* half = half_scales();
  const __m256i ones = _mm256_set1_epi16(1);
  __m256 acc[M];
  for (int r = 0; r < M; ++r) acc[r] = _mm256_setzero_ps();
  for (int k = 0; k < cols; k += 32) {
    const uint8_t* b = row + size_t(k / 32) * 34;
    uint16_t d;
    std::memcpy(&d, b, 2);
    const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 2));
    const __m256i magnitude = _mm256_abs_epi8(w);
    const float dw = half[d];
    for (int r = 0; r < M; ++r) {
      const ColdQ8* x = inputs[r] + k / 32;
      const __m256i v = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x->q)), w);
      const __m256i dot = _mm256_madd_epi16(_mm256_maddubs_epi16(magnitude, v), ones);
      acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(dw * x->d), acc[r]);
    }
  }
  for (int r = 0; r < M; ++r) {
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, acc[r]);
    float sum = 0;
    for (float v : lanes) sum += v;
    result[r] = sum;
  }
}

FLYX_AVX2 float q8_0_avx2_dot(const uint8_t* row, const ColdQ8* x, int cols) {
  float sum;
  q8_0_avx2_rows<1>(row, &x, cols, &sum);
  return sum;
}
#undef FLYX_E4M3X4

template <class Input, auto Two, auto Four, auto Eight>
void project_shared(const uint8_t* weights, size_t stride, int begin, int end, const ActRows& x, float* out,
                    size_t ld_out) {
  const Input* inputs[8];
  for (int r = 0; r < x.n_rows;) {
    const int left = x.n_rows - r;
    const int n = left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1;
    for (int i = 0; i < n; ++i) {
      const size_t offset = size_t(x.slots[r + i] / x.divisor) * x.cols;
      if constexpr (std::is_same_v<Input, ColdQ8>)
        inputs[i] = x.quant + offset / 32;
      else if constexpr (std::is_same_v<Input, uint16_t>)
        inputs[i] = x.half + offset;
      else
        inputs[i] = x.values + offset;
    }
    const auto dot = n == 8 ? Eight : n == 4 ? Four : Two;
    for (int j = begin; j < end; ++j) {
      float sums[8];
      const uint8_t* row = weights + size_t(j) * stride;
      if (n > 1)
        dot(row, inputs, x.cols, sums);
      else if constexpr (std::is_same_v<Input, ColdQ8>)
        sums[0] = x.quant_dot(row, inputs[0], x.cols);
      else if constexpr (std::is_same_v<Input, uint16_t>)
        sums[0] = x.half_dot(row, inputs[0], x.cols);
      else
        sums[0] = x.float_dot(row, inputs[0], x.cols);
      for (int i = 0; i < n; ++i) out[size_t(r + i) * ld_out + j - begin] = x.gain * sums[i];
    }
    r += n;
  }
}
}  // namespace
#endif

namespace {
template <bool Bytes>
void round_groups(const float* input, ColdQ8* bytes, float* floats, int cols, CpuIsa limit) {
#ifdef FLYX_AVX2
  static const bool avx2 = has_avx2();
  if (avx2 && limit >= CpuIsa::avx2 && cols % 32 == 0) return round_groups_avx2<Bytes>(input, bytes, floats, cols);
#endif
  for (int i = 0; i < cols; i += 32) {
    ColdQ8 packed{};
    const int count = std::min(32, cols - i);
    ops::round_q8_group(input + i, count, packed.q, packed.d);
    if constexpr (Bytes)
      bytes[i / 32] = packed;
    else
      for (int j = 0; j < count; ++j) floats[i + j] = packed.q[j] * packed.d;
  }
}
}  // namespace

void prepare_cold_q8(const float* input, ColdQ8* out, int cols, CpuIsa limit) {
  round_groups<true>(input, out, nullptr, cols, limit);
}
void round_cold_q8(float* input, int cols, CpuIsa limit) { round_groups<false>(input, nullptr, input, cols, limit); }

QuantDot cold_q8_kernel(int dtype, CpuIsa max_isa, ExpertKernel* shared) {
#ifdef FLYX_AVX2
  static const bool avx2 = has_avx2(), vnni = has_vnni();
  if (avx2 && max_isa >= CpuIsa::avx2) {
#define FLYX_IQ_DOT(T, B)                                                                                              \
  case T:                                                                                                              \
    if (vnni && max_isa >= CpuIsa::avx512) {                                                                           \
      if (shared)                                                                                                      \
        *shared =                                                                                                      \
            project_shared<ColdQ8, iq_dot_vnni_rows<T, B, 2>, iq_dot_vnni_rows<T, B, 4>, iq_dot_vnni_rows<T, B, 8>>;   \
      return iq_dot_vnni<T, B>;                                                                                        \
    }                                                                                                                  \
    if (shared)                                                                                                        \
      *shared =                                                                                                        \
          project_shared<ColdQ8, iq_dot_avx2_rows<T, B, 2>, iq_dot_avx2_rows<T, B, 4>, iq_dot_avx2_rows<T, B, 8>>;     \
    return iq_dot_avx2<T, B>
    switch (dtype) {
      FLYX_IQ_DOT(FLYX_DT_GGML_IQ1_S, block_iq1_s);
      FLYX_IQ_DOT(FLYX_DT_GGML_IQ2_XXS, block_iq2_xxs);
      FLYX_IQ_DOT(FLYX_DT_GGML_IQ2_XS, block_iq2_xs);
      FLYX_IQ_DOT(FLYX_DT_GGML_IQ2_S, block_iq2_s);
      FLYX_IQ_DOT(FLYX_DT_GGML_IQ3_XXS, block_iq3_xxs);
    }
#undef FLYX_IQ_DOT
  }
#endif
  return nullptr;
}

FloatDot cold_float_kernel(int dtype, int cols, CpuIsa max_isa, ExpertKernel* shared) {
#ifdef FLYX_AVX2
  static const bool simd = has_avx2();
  static const bool wide = has_avx512();
#define FLYX_SHARED(DOT, T, B, N)                                                                                      \
  project_shared<float, DOT##_rows<T, B, N, 2>, DOT##_rows<T, B, N, 4>, DOT##_rows<T, B, N, 8>>
  if (wide && max_isa >= CpuIsa::avx512 && cols % 64 == 0) {
    switch (dtype) {
      case FLYX_DT_GGML_NVFP4:
        if (shared) *shared = FLYX_SHARED(vector_dot_512, FLYX_DT_GGML_NVFP4, block_nvfp4, 64);
        return vector_dot_512<FLYX_DT_GGML_NVFP4, block_nvfp4, 64>;
      case FLYX_DT_GGML_Q2_0:
        if (shared) *shared = FLYX_SHARED(vector_dot_512, FLYX_DT_GGML_Q2_0, block_q2_0, 64);
        return vector_dot_512<FLYX_DT_GGML_Q2_0, block_q2_0, 64>;
      case FLYX_DT_GGML_MXFP4:
        if (shared) *shared = FLYX_SHARED(vector_dot_512, FLYX_DT_GGML_MXFP4, block_mxfp4, 32);
        return vector_dot_512<FLYX_DT_GGML_MXFP4, block_mxfp4, 32>;
      case FLYX_DT_GGML_IQ4_NL:
        if (shared) *shared = FLYX_SHARED(vector_dot_512, FLYX_DT_GGML_IQ4_NL, block_iq4_nl, 32);
        return vector_dot_512<FLYX_DT_GGML_IQ4_NL, block_iq4_nl, 32>;
    }
  }
  if (simd && max_isa >= CpuIsa::avx2 && cols % 8 == 0) {
    switch (dtype) {
#define FLYX_DOT(T, B, N)                                                                                              \
  case T:                                                                                                              \
    if (shared) *shared = FLYX_SHARED(vector_dot, T, B, N);                                                            \
    return vector_dot<T, B, N>
      using Bf16Eight = std::array<uint16_t, 8>;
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
      FLYX_DOT(FLYX_DT_GGML_IQ1_S, block_iq1_s, 256);
      FLYX_DOT(FLYX_DT_GGML_IQ2_S, block_iq2_s, 256);
      FLYX_DOT(FLYX_DT_GGML_IQ2_XS, block_iq2_xs, 256);
      FLYX_DOT(FLYX_DT_GGML_IQ2_XXS, block_iq2_xxs, 256);
      FLYX_DOT(FLYX_DT_GGML_IQ3_XXS, block_iq3_xxs, 256);
#undef FLYX_DOT
#undef FLYX_SHARED
    }
  }
#endif
  return nullptr;
}
HalfDot cold_half_kernel(int dtype, int cols, CpuIsa max_isa, ExpertKernel* shared) {
#ifdef FLYX_AVX2
  static const bool bf16 = has_bf16();
  if (bf16 && max_isa >= CpuIsa::avx512 && dtype == FLYX_DT_GGML_NVFP4 && cols % 64 == 0) {
    if (shared)
      *shared = project_shared<uint16_t, nvfp4_bf16_rows<2>, nvfp4_bf16_rows<4>, nvfp4_bf16_rows<8>>;
    return nvfp4_bf16_dot;
  }
#endif
  return nullptr;
}

FloatDot cold_fast_float_kernel(int dtype, int cols, CpuIsa max_isa, ExpertKernel* shared) {
#ifdef FLYX_AVX2
  static const bool wide = has_avx512();
  if (wide && max_isa >= CpuIsa::avx512 && dtype == FLYX_DT_GGML_NVFP4 && cols % 64 == 0) {
    if (shared)
      *shared = project_shared<float, nvfp4_fast512_rows<2>, nvfp4_fast512_rows<4>, nvfp4_fast512_rows<8>>;
    return nvfp4_fast512_dot;
  }
  static const bool avx2 = has_avx2();
  if (avx2 && max_isa >= CpuIsa::avx2 && dtype == FLYX_DT_GGML_NVFP4 && cols % 64 == 0) {
    if (shared)
      *shared = project_shared<float, nvfp4_fast256_rows<2>, nvfp4_fast256_rows<4>, nvfp4_fast256_rows<8>>;
    return nvfp4_fast256_dot;
  }
#endif
  return cold_float_kernel(dtype, cols, max_isa, shared);
}

QuantDot cold_fast_q8_kernel(int dtype, int cols, CpuIsa max_isa, ExpertKernel* shared) {
#ifdef FLYX_AVX2
  static const bool vnni = has_vnni();
  if (vnni && max_isa >= CpuIsa::avx512 && dtype == FLYX_DT_GGML_Q8_0 && cols % 64 == 0) {
    if (shared) *shared = project_shared<ColdQ8, q8_0_vnni_rows<2>, q8_0_vnni_rows<4>, q8_0_vnni_rows<8>>;
    return q8_0_vnni_dot;
  }
  static const bool avx2 = has_avx2();
  if (avx2 && max_isa >= CpuIsa::avx2 && dtype == FLYX_DT_GGML_Q8_0 && cols % 32 == 0) {
    if (shared) *shared = project_shared<ColdQ8, q8_0_avx2_rows<2>, q8_0_avx2_rows<4>, q8_0_avx2_rows<8>>;
    return q8_0_avx2_dot;
  }
#endif
  return cold_q8_kernel(dtype, max_isa, shared);
}

float cold_dot_limited(int dtype, const uint8_t* row, const float* input, int cols, CpuIsa limit) {
  const auto dot = cold_float_kernel(dtype, cols, limit);
  return dot ? dot(row, input, cols) : cold_dot_scalar(dtype, row, input, cols);
}
float cold_dot(int dtype, const uint8_t* row, const float* input, int cols) {
  return cold_dot_limited(dtype, row, input, cols, CpuIsa::avx512);
}
}  // namespace flyx::cuda
