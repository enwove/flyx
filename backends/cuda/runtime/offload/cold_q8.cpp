// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The CPU cold-expert path's NVFP4 and Q8_0 dots in llama.cpp's CPU arithmetic (expert_cpu_kernels, the default),
// as Basalt runs its RAM experts: each input row rounded to ggml's Q8_0 blocks, exact integer products of four values a
// lane, and float32 sums in the order of ggml's AVX-512 NVFP4 x Q8_0 dot and of its Q8_0 x Q8_0 dot.  The scalar
// functions define the bits; the AVX2 and AVX-512 kernels compute the same operations in the same order, for any
// number of input rows sharing a weight row's decode (docs/design/numerics.md, cold_expert_dot).
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/kernels/common/situ_exact.h"
#include "ops/dtype/ref.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define FLYX_Q8_X86 1
#if defined(_MSC_VER) && !defined(__clang__)
#define FLYX_Q8_AVX2 __declspec(noinline)
#define FLYX_Q8_AVX_VNNI __declspec(noinline)
#define FLYX_Q8_512 __declspec(noinline)
#define FLYX_Q8_VNNI __declspec(noinline)
#define FLYX_Q8_IN2 __forceinline
#define FLYX_Q8_IN512 __forceinline
#if _MSC_VER >= 1930
#define FLYX_Q8_HAS_AVX_VNNI 1
#endif
#else
#define FLYX_Q8_AVX2 __attribute__((target("avx2,fma")))
#define FLYX_Q8_AVX_VNNI __attribute__((target("avx2,fma,avxvnni")))
#define FLYX_Q8_512 __attribute__((target("avx2,fma,avx512f,avx512bw,avx512dq")))
#define FLYX_Q8_VNNI __attribute__((target("avx2,fma,avx512f,avx512bw,avx512dq,avx512vnni")))
#define FLYX_Q8_IN2 inline __attribute__((target("avx2,fma"), always_inline))
#define FLYX_Q8_IN512 inline __attribute__((target("avx2,fma,avx512f,avx512bw,avx512dq"), always_inline))
#if (defined(__clang__) && __clang_major__ >= 12) || (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 11)
#define FLYX_Q8_HAS_AVX_VNNI 1
#endif
#endif
#endif

namespace flyx::cuda {
using ops::ggml::kvalues_mxfp4;  // the e2m1 values doubled, as integers (ggml's kvalues_fp4)

namespace {
constexpr int kMaxTile = 8;  // input rows that share one decode of a weight block

// NVFP4's e4m3 scale as ggml's dot reads it: half its value (the e2m1 codes are doubled), 0x7F as zero. When
// GpuSplit is true (mapped/paged split planes), matches GPU FNvfp4Planes::e4m3_half_f32 bit-for-bit across all
// 256 byte values (preserving sign bit 7 and 0x7F/0xFF -> +/-240.f).
inline std::array<float, 256> make_half_e4m3(bool gpu_split) {
  std::array<float, 256> t{};
  for (int i = 0; i < 256; ++i) {
    if (gpu_split) {
      const uint32_t mag = uint32_t(i & 127);
      uint32_t u = 0;
      if (mag >= 8u) {
        u = (mag << 20) + (119u << 23);
      } else {
        const float f = float(mag) * 0.0009765625f;
        std::memcpy(&u, &f, 4);
      }
      u |= (uint32_t(i & 128) << 24);
      float res = 0.f;
      std::memcpy(&res, &u, 4);
      t[size_t(i)] = res;
    } else {
      const int v = i & 127, e = v >> 3, m = v & 7;
      t[size_t(i)] = v == 127 ? 0.f : e == 0 ? std::ldexp(float(m), -10) : std::ldexp(float(8 + m), e - 11);
    }
  }
  return t;
}
const auto kHalfE4m3 = make_half_e4m3(false);
const auto kHalfE4m3Gpu = make_half_e4m3(true);

// The row's Q8_0 groups: m the largest magnitude of 32 values, d = m / 127 rounded to binary16 (kept as its float32
// value), q = the nearest integer (ties to even) of value * (127 / m).  ggml leaves non-finite inputs undefined: here
// a group whose largest magnitude is not finite is all zeros, and a NaN value quantizes to 0.
void quantize_group_scalar(const float* x, ColdQ8& out) {
  float m = 0.f;
  for (int i = 0; i < 32; ++i) {
    const float a = std::fabs(x[i]);
    if (a > m) m = a;  // a NaN never wins
  }
  out = {};
  if (!(m > 0.f) || !std::isfinite(m)) return;
  out.d = cold_half_values()[ops::float_to_f16_bits(m / 127.f)];
  const float id = 127.f / m;
  for (int i = 0; i < 32; ++i) {
    const float v = x[i] * id;
    out.q[i] = std::isnan(v) ? int8_t(0) : int8_t(std::clamp(std::nearbyint(v), -128.f, 127.f));
  }
}

// Value j (0..15) of an NVFP4 block's group g: GGML blocks store (j, j+8) split halves; mapped split planes store
// consecutive weights (2j, 2j+1) in low/high nibbles.
template <bool Split>
int nvfp4_code(const uint8_t* codes, int g, int j) {
  if constexpr (Split) {
    const uint8_t byte = codes[8 * g + (j >> 1)];
    return (j & 1) ? (byte >> 4) : (byte & 15);
  } else {
    const uint8_t byte = codes[8 * g + (j & 7)];
    return j < 8 ? byte & 15 : byte >> 4;
  }
}

// ggml's final reductions: 16 lanes add as (i, i + 8), then (i, i + 4), (i, i + 2) and (0, 1); 8 lanes from the second
// step on.
float tree16(const float* l) {
  float h[8], q[4];
  for (int i = 0; i < 8; ++i) h[i] = l[i] + l[i + 8];
  for (int i = 0; i < 4; ++i) q[i] = h[i] + h[i + 4];
  return (q[0] + q[2]) + (q[1] + q[3]);
}
float tree8(const float* l) {
  float q[4];
  for (int i = 0; i < 4; ++i) q[i] = l[i] + l[i + 4];
  return (q[0] + q[2]) + (q[1] + q[3]);
}
// Fixed balanced binary tree over 32 warp-lane streams: xor 1, 2, 4, 8, 16 (matches GPU warp_tree_sum bit-for-bit).
float tree32_warp(const float* l) {
  float p[16], q[8], r[4], s[2];
  for (int i = 0; i < 16; ++i) p[i] = l[2 * i] + l[2 * i + 1];
  for (int i = 0; i < 8; ++i) q[i] = p[2 * i] + p[2 * i + 1];
  for (int i = 0; i < 4; ++i) r[i] = q[2 * i] + q[2 * i + 1];
  for (int i = 0; i < 2; ++i) s[i] = r[2 * i] + r[2 * i + 1];
  return s[0] + s[1];
}

// NVFP4 (64-value blocks) against Q8_0 inputs: GGML file blocks (16-lane ggml order).
float nvfp4_q8_0_scalar(const uint8_t* row, const ColdQ8* x, int cols) {
  float lane[16] = {};
  for (int b = 0; b < cols / 64; ++b) {
    const uint8_t* s_ptr = row + size_t(b) * 36;
    const uint8_t* c_ptr = row + size_t(b) * 36 + 4;
    for (int g = 0; g < 4; ++g) {
      const ColdQ8& in = x[2 * b + g / 2];
      const float scale = in.d * kHalfE4m3[s_ptr[g]];
      for (int p = 0; p < 4; ++p) {
        int sum = 0;
        for (int i = 0; i < 4; ++i) {
          const int j = 4 * p + i;
          sum += kvalues_mxfp4[nvfp4_code<false>(c_ptr, g, j)] * in.q[16 * (g & 1) + j];
        }
        lane[4 * g + p] = std::fma(scale, float(sum), lane[4 * g + p]);
      }
    }
  }
  return tree16(lane);
}

// Mapped/paged NVFP4 split planes against staged Q8 inputs: exact 32-stream GPU FNvfp4Planes order (0 ULP).
float nvfp4_split_scalar(const uint8_t* codes, const uint8_t* scales, const ColdQ8* x, int cols) {
  float lane[32] = {};
  const int units = cols / 32;
  for (int u = 0; u < units; ++u) {
    const uint8_t* c_ptr = codes + size_t(u) * 16;
    const uint8_t* s_ptr = scales + size_t(u) * 2;
    const ColdQ8& in = x[u];
    int s0 = 0, s1 = 0;
    for (int j = 0; j < 16; ++j) {
      const uint8_t byte = c_ptr[j >> 1];
      const int code = (j & 1) ? (byte >> 4) : (byte & 15);
      s0 += kvalues_mxfp4[code] * int(in.q[j]);
    }
    for (int j = 0; j < 16; ++j) {
      const uint8_t byte = c_ptr[8 + (j >> 1)];
      const int code = (j & 1) ? (byte >> 4) : (byte & 15);
      s1 += kvalues_mxfp4[code] * int(in.q[16 + j]);
    }
    float& ac = lane[u & 31];
    ac = std::fma(float(s0), in.d * kHalfE4m3Gpu[s_ptr[0]], ac);
    ac = std::fma(float(s1), in.d * kHalfE4m3Gpu[s_ptr[1]], ac);
  }
  return tree32_warp(lane);
}

// Q8_0 (32-value blocks) against Q8_0 inputs: GGML file blocks (8-lane ggml order).
float q8_0_q8_0_scalar(const uint8_t* row, const ColdQ8* x, int cols) {
  const float* half = cold_half_values();
  float lane[8] = {};
  for (int b = 0; b < cols / 32; ++b) {
    const uint8_t* s_ptr = row + size_t(b) * 34;
    const uint8_t* c_ptr = row + size_t(b) * 34 + 2;
    uint16_t bits;
    std::memcpy(&bits, s_ptr, 2);
    const float scale = half[bits] * x[b].d;
    const auto* w = reinterpret_cast<const int8_t*>(c_ptr);
    for (int l = 0; l < 8; ++l) {
      int sum = 0;
      for (int i = 0; i < 4; ++i) sum += int(w[4 * l + i]) * x[b].q[4 * l + i];
      lane[l] = std::fma(scale, float(sum), lane[l]);
    }
  }
  return tree8(lane);
}

// Mapped/paged Q8_0 split planes against staged Q8 inputs: exact 32-stream GPU FQ8_0 order (0 ULP).
float q8_0_split_scalar(const uint8_t* codes, const uint8_t* scales, const ColdQ8* x, int cols) {
  const float* half = cold_half_values();
  float lane[32] = {};
  const int units = cols / 32;
  for (int u = 0; u < units; ++u) {
    uint16_t bits;
    std::memcpy(&bits, scales + size_t(u) * 2, 2);
    const auto* w = reinterpret_cast<const int8_t*>(codes + size_t(u) * 32);
    const ColdQ8& in = x[u];
    int s0 = 0;
    for (int j = 0; j < 32; ++j) s0 += int(w[j]) * int(in.q[j]);
    float& ac = lane[u & 31];
    ac = std::fma(float(s0), in.d * half[bits], ac);
  }
  return tree32_warp(lane);
}

template <float (*Dot)(const uint8_t*, const ColdQ8*, int), int M>
void scalar_tile(const uint8_t* row, const ColdQ8* const* in, int cols, float* out) {
  for (int r = 0; r < M; ++r) out[r] = Dot(row, in[r], cols);
}
template <float (*Dot)(const uint8_t*, const uint8_t*, const ColdQ8*, int), int M>
void split_scalar_tile(const uint8_t* codes, const uint8_t* scales, const ColdQ8* const* in, int cols, float* out) {
  for (int r = 0; r < M; ++r) out[r] = Dot(codes, scales, in[r], cols);
}

#ifdef FLYX_Q8_X86
FLYX_Q8_AVX2 void quantize_avx2(const float* x, ColdQ8* out, int groups) {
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
    if (!(peak > 0.f) || !std::isfinite(peak)) {
      o = {};
      continue;
    }
    o.d = half[ops::float_to_f16_bits(peak / 127.f)];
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

FLYX_Q8_IN2 float tree8_avx2(__m256 v) {
  const __m128 q = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  const __m128 t = _mm_add_ps(q, _mm_movehl_ps(q, q));
  return _mm_cvtss_f32(_mm_add_ss(t, _mm_movehdup_ps(t)));
}

// Lanes 0..7 (groups 0 and 1) in lo, 8..15 (groups 2 and 3) in hi: GGML file blocks (16-lane order).
template <int M>
FLYX_Q8_AVX2 void nvfp4_avx2(const uint8_t* row, const ColdQ8* const* in, int cols, float* out) {
  const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4)));
  const __m256i nibble = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
  const float* half_e4 = kHalfE4m3.data();
  __m256 lo[M], hi[M];
  for (int r = 0; r < M; ++r) lo[r] = hi[r] = _mm256_setzero_ps();
  for (int b = 0; b < cols / 64; ++b) {
    const uint8_t* s_ptr = row + size_t(b) * 36;
    const uint8_t* c_ptr = row + size_t(b) * 36 + 4;
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_ptr));
    const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
    const __m256i a = _mm256_unpacklo_epi64(low, high);
    const __m256i c = _mm256_unpackhi_epi64(low, high);
    const __m256i w01 = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x20));
    const __m256i w23 = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x31));
    const __m256i m01 = _mm256_abs_epi8(w01), m23 = _mm256_abs_epi8(w23);
    const __m256 s01 = _mm256_setr_m128(_mm_set1_ps(half_e4[s_ptr[0]]), _mm_set1_ps(half_e4[s_ptr[1]]));
    const __m256 s23 = _mm256_setr_m128(_mm_set1_ps(half_e4[s_ptr[2]]), _mm_set1_ps(half_e4[s_ptr[3]]));
    for (int r = 0; r < M; ++r) {
      const ColdQ8* y = in[r] + 2 * b;
      const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[0].q));
      const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[1].q));
      const __m256i p01 = _mm256_madd_epi16(_mm256_maddubs_epi16(m01, _mm256_sign_epi8(y0, w01)), ones);
      const __m256i p23 = _mm256_madd_epi16(_mm256_maddubs_epi16(m23, _mm256_sign_epi8(y1, w23)), ones);
      lo[r] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(y[0].d), s01), _mm256_cvtepi32_ps(p01), lo[r]);
      hi[r] = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(y[1].d), s23), _mm256_cvtepi32_ps(p23), hi[r]);
    }
  }
  for (int r = 0; r < M; ++r) out[r] = tree8_avx2(_mm256_add_ps(lo[r], hi[r]));
}

// Mapped/paged NVFP4 split planes: exact 32-stream GPU FNvfp4Planes order (0 ULP).
template <int M>
FLYX_Q8_AVX2 void nvfp4_split_avx2(const uint8_t* codes, const uint8_t* scales, const ColdQ8* const* in, int cols,
                                   float* out) {
  const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4)));
  const __m256i nibble = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
  const float* half_e4 = kHalfE4m3Gpu.data();
  float lane[M][32] = {};
  for (int b = 0; b < cols / 64; ++b) {
    const uint8_t* s_ptr = scales + size_t(b) * 4;
    const uint8_t* c_ptr = codes + size_t(b) * 32;
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_ptr));
    const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
    const __m256i a = _mm256_unpacklo_epi8(low, high);
    const __m256i c = _mm256_unpackhi_epi8(low, high);
    const __m256i w01 = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x20));
    const __m256i w23 = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x31));
    const __m256i m01 = _mm256_abs_epi8(w01), m23 = _mm256_abs_epi8(w23);
    const float f0 = half_e4[s_ptr[0]], f1 = half_e4[s_ptr[1]], f2 = half_e4[s_ptr[2]], f3 = half_e4[s_ptr[3]];
    const int l0 = (2 * b) & 31, l1 = l0 + 1;
    for (int r = 0; r < M; ++r) {
      const ColdQ8* y = in[r] + 2 * b;
      const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[0].q));
      const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[1].q));
      const __m256i p01 = _mm256_madd_epi16(_mm256_maddubs_epi16(m01, _mm256_sign_epi8(y0, w01)), ones);
      const __m256i p23 = _mm256_madd_epi16(_mm256_maddubs_epi16(m23, _mm256_sign_epi8(y1, w23)), ones);
      const __m256i h1 = _mm256_hadd_epi32(p01, p23);
      const __m256i h2 = _mm256_hadd_epi32(h1, h1);
      const __m128i s_lo = _mm256_castsi256_si128(h2);
      const __m128i s_hi = _mm256_extracti128_si256(h2, 1);
      lane[r][l0] = std::fma(float(_mm_cvtsi128_si32(s_lo)), y[0].d * f0, lane[r][l0]);
      lane[r][l0] = std::fma(float(_mm_cvtsi128_si32(s_hi)), y[0].d * f1, lane[r][l0]);
      lane[r][l1] = std::fma(float(_mm_extract_epi32(s_lo, 1)), y[1].d * f2, lane[r][l1]);
      lane[r][l1] = std::fma(float(_mm_extract_epi32(s_hi, 1)), y[1].d * f3, lane[r][l1]);
    }
  }
  for (int r = 0; r < M; ++r) out[r] = tree32_warp(lane[r]);
}

// One Q8_0 block's eight lanes into acc (block b of the inputs).
template <int M>
FLYX_Q8_IN2 void q8_0_block_avx2(const uint8_t* s_ptr, const uint8_t* c_ptr, const ColdQ8* const* in, int b,
                                 const float* half, __m256* acc) {
  uint16_t bits;
  std::memcpy(&bits, s_ptr, 2);
  const float dw = half[bits];
  const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_ptr));
  const __m256i magnitude = _mm256_abs_epi8(w), ones = _mm256_set1_epi16(1);  // -128 reads as 128 unsigned: exact
  for (int r = 0; r < M; ++r) {
    const ColdQ8& y = in[r][b];
    const __m256i v = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y.q)), w);
    const __m256i sum = _mm256_madd_epi16(_mm256_maddubs_epi16(magnitude, v), ones);
    acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(dw * y.d), _mm256_cvtepi32_ps(sum), acc[r]);
  }
}

template <int M>
FLYX_Q8_AVX2 void q8_0_avx2(const uint8_t* row, const ColdQ8* const* in, int cols, float* out) {
  const float* half = cold_half_values();
  __m256 acc[M];
  for (int r = 0; r < M; ++r) acc[r] = _mm256_setzero_ps();
  for (int b = 0; b < cols / 32; ++b) {
    q8_0_block_avx2<M>(row + size_t(b) * 34, row + size_t(b) * 34 + 2, in, b, half, acc);
  }
  for (int r = 0; r < M; ++r) out[r] = tree8_avx2(acc[r]);
}

// Mapped/paged Q8_0 split planes: exact 32-stream GPU FQ8_0 order (0 ULP).
template <int M>
FLYX_Q8_AVX2 void q8_0_split_avx2(const uint8_t* codes, const uint8_t* scales, const ColdQ8* const* in, int cols,
                                  float* out) {
  const float* half = cold_half_values();
  const __m256i ones = _mm256_set1_epi16(1);
  float lane[M][32] = {};
  for (int u = 0; u < cols / 32; ++u) {
    uint16_t bits;
    std::memcpy(&bits, scales + size_t(u) * 2, 2);
    const float dw = half[bits];
    const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + size_t(u) * 32));
    const __m256i magnitude = _mm256_abs_epi8(w);
    const int l = u & 31;
    for (int r = 0; r < M; ++r) {
      const ColdQ8& y = in[r][u];
      const __m256i v = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y.q)), w);
      const __m256i sum = _mm256_madd_epi16(_mm256_maddubs_epi16(magnitude, v), ones);
      const __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
      const __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
      const __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
      lane[r][l] = std::fma(float(_mm_cvtsi128_si32(s1)), y.d * dw, lane[r][l]);
    }
  }
  for (int r = 0; r < M; ++r) out[r] = tree32_warp(lane[r]);
}

FLYX_Q8_IN512 float tree16_512(__m512 v) {
  const __m256 h = _mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v, 1));
  const __m128 q = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
  const __m128 t = _mm_add_ps(q, _mm_movehl_ps(q, q));
  return _mm_cvtss_f32(_mm_add_ss(t, _mm_movehdup_ps(t)));
}

// Exact 5-step warp xor-tree (1, 2, 4, 8, 16) over 32 streams packed in [0,2,4,6, 1,3,5,7] quads inside (lo, hi).
FLYX_Q8_IN512 float reduce8_warp_256(__m256 q) {
  const __m128 p = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q, 1));
  const __m128 t = _mm_add_ps(p, _mm_movehdup_ps(p));
  return _mm_cvtss_f32(_mm_add_ss(t, _mm_movehl_ps(t, t)));
}
FLYX_Q8_IN512 float tree32_warp_512(__m512 lo, __m512 hi) {
  const float s01 = reduce8_warp_256(_mm512_castps512_ps256(lo)) + reduce8_warp_256(_mm512_extractf32x8_ps(lo, 1));
  const float s23 = reduce8_warp_256(_mm512_castps512_ps256(hi)) + reduce8_warp_256(_mm512_extractf32x8_ps(hi, 1));
  return s01 + s23;
}

// The four groups' 16 bytes each in one register, group g in 128-bit lane g: the 16-lane order itself.  The exact
// sums of four products a lane come from vpdpbusd (VNNI) or from vpmaddubsw and vpmaddwd (|code| at most 12 and |input|
// at most 127: no pair saturates).  GCC and Clang inline an intrinsic only into a function built for its instruction
// set, so each body is written once and compiled for both.
#define FLYX_Q8_SUM_BW(m, s) _mm512_madd_epi16(_mm512_maddubs_epi16(m, s), _mm512_set1_epi16(1))
#define FLYX_Q8_SUM_VNNI(m, s) _mm512_dpbusd_epi32(_mm512_setzero_si512(), m, s)
#define FLYX_Q8_NVFP4_512(NAME, TARGET, SUM)                                                                           \
  template <int M>                                                                                                     \
  TARGET void NAME(const uint8_t* row, const ColdQ8* const* in, int cols, float* out) {                                \
    const __m512i table = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4)));  \
    const __m512i lanes = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);                          \
    const __m512i zero = _mm512_setzero_si512();                                                                       \
    const __m256i nibble = _mm256_set1_epi8(15);                                                                       \
    const float* half_e4 = kHalfE4m3.data();                                                                           \
    __m512 acc[M];                                                                                                     \
    for (int r = 0; r < M; ++r) acc[r] = _mm512_setzero_ps();                                                          \
    for (int b = 0; b < cols / 64; ++b) {                                                                              \
      const uint8_t* s_ptr = row + size_t(b) * 36;                                                                     \
      const uint8_t* c_ptr = row + size_t(b) * 36 + 4;                                                                 \
      const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_ptr));                                   \
      const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);      \
      const __m256i a = _mm256_unpacklo_epi64(low, high);                                                              \
      const __m256i c = _mm256_unpackhi_epi64(low, high);                                                              \
      const __m512i codes = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_permute2x128_si256(a, c, 0x20)),         \
                                               _mm256_permute2x128_si256(a, c, 0x31), 1);                              \
      const __m512i w = _mm512_shuffle_epi8(table, codes);                                                             \
      const __m512i magnitude = _mm512_abs_epi8(w);                                                                    \
      const __mmask64 negative = _mm512_movepi8_mask(w);                                                               \
      const __m128 s4 =                                                                                                \
          _mm_setr_ps(half_e4[s_ptr[0]], half_e4[s_ptr[1]], half_e4[s_ptr[2]], half_e4[s_ptr[3]]);                     \
      const __m512 scales = _mm512_permutexvar_ps(lanes, _mm512_castps128_ps512(s4));                                  \
      for (int r = 0; r < M; ++r) {                                                                                    \
        const ColdQ8* y = in[r] + 2 * b;                                                                               \
        const __m512i v = _mm512_inserti64x4(                                                                          \
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[0].q))),                      \
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[1].q)), 1);                                          \
        const __m512i sum = SUM(magnitude, _mm512_mask_sub_epi8(v, negative, zero, v));                                \
        const __m512 d = _mm512_insertf32x8(_mm512_set1_ps(y[0].d), _mm256_set1_ps(y[1].d), 1);                       \
        acc[r] = _mm512_fmadd_ps(_mm512_mul_ps(d, scales), _mm512_cvtepi32_ps(sum), acc[r]);                           \
      }                                                                                                                \
    }                                                                                                                  \
    for (int r = 0; r < M; ++r) out[r] = tree16_512(acc[r]);                                                           \
  }

// Mapped/paged NVFP4 split planes: 4 blocks (8 units = 256 weights) per step into 2 ZMM accumulators (32 warp-lane
// streams), reducing 4 adjacent int32s per 16-weight sub-block before FMA — 0 ULP bit-identical to GPU FNvfp4Planes.
// Full 4-block main loop uses compile-time indices so MSVC keeps mag0..3 and z0..3 strictly in ZMM registers.
#define FLYX_Q8_NVFP4_DECODE_ONE(IDX, B_IDX)                                                                           \
  const uint8_t* s_ptr_##IDX = scales_plane + size_t(B_IDX) * 4;                                                       \
  const uint8_t* c_ptr_##IDX = row + size_t(B_IDX) * 32;                                                               \
  const __m256i raw_##IDX = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_ptr_##IDX));                         \
  const __m256i low_##IDX = _mm256_and_si256(raw_##IDX, nibble);                                                       \
  const __m256i high_##IDX = _mm256_and_si256(_mm256_srli_epi16(raw_##IDX, 4), nibble);                                \
  const __m256i a_##IDX = _mm256_unpacklo_epi8(low_##IDX, high_##IDX);                                                 \
  const __m256i c_##IDX = _mm256_unpackhi_epi8(low_##IDX, high_##IDX);                                                 \
  const __m512i codes_##IDX =                                                                                          \
      _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_permute2x128_si256(a_##IDX, c_##IDX, 0x20)),                    \
                         _mm256_permute2x128_si256(a_##IDX, c_##IDX, 0x31), 1);                                        \
  const __m512i w_##IDX = _mm512_shuffle_epi8(table, codes_##IDX);                                                     \
  const __m512i mag_##IDX = _mm512_abs_epi8(w_##IDX);                                                                  \
  const __mmask64 neg_##IDX = _mm512_movepi8_mask(w_##IDX)

#define FLYX_Q8_NVFP4_ROW_ONE(IDX, YPTR, SUM)                                                                          \
  const __m512i v_##IDX = _mm512_inserti64x4(                                                                          \
      _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>((YPTR)[2 * (IDX)].q))),               \
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>((YPTR)[2 * (IDX) + 1].q)), 1);                               \
  const __m512i z_##IDX = SUM(mag_##IDX, _mm512_mask_sub_epi8(v_##IDX, neg_##IDX, zero, v_##IDX))

#define FLYX_Q8_NVFP4_SPLIT_512(NAME, TARGET, SUM)                                                                     \
  template <int M>                                                                                                     \
  TARGET void NAME##_impl(const uint8_t* row, const uint8_t* scales_plane, const ColdQ8* const* in, int cols,          \
                          float* out) {                                                                                \
    const __m512i table = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4)));  \
    const __m512i zero = _mm512_setzero_si512();                                                                       \
    const __m256i nibble = _mm256_set1_epi8(15);                                                                       \
    const float* half_e4 = kHalfE4m3Gpu.data();                                                                        \
    __m512 acc_lo[M], acc_hi[M];                                                                                       \
    for (int r = 0; r < M; ++r) acc_lo[r] = acc_hi[r] = _mm512_setzero_ps();                                           \
    const int blocks = cols / 64;                                                                                      \
    int b = 0;                                                                                                         \
    for (; b + 4 <= blocks; b += 4) {                                                                                  \
      const int q = (b >> 2) & 3;                                                                                      \
      const int half_idx = q >> 1;                                                                                     \
      const __mmask16 mask = __mmask16(0x00FFu << (8 * (q & 1)));                                                      \
      FLYX_Q8_NVFP4_DECODE_ONE(0, b + 0);                                                                              \
      FLYX_Q8_NVFP4_DECODE_ONE(1, b + 1);                                                                              \
      FLYX_Q8_NVFP4_DECODE_ONE(2, b + 2);                                                                              \
      FLYX_Q8_NVFP4_DECODE_ONE(3, b + 3);                                                                              \
      const __m512 wt_f0 = _mm512_broadcast_f32x8(_mm256_setr_ps(                                                      \
          half_e4[s_ptr_0[0]], half_e4[s_ptr_1[0]], half_e4[s_ptr_2[0]], half_e4[s_ptr_3[0]],                          \
          half_e4[s_ptr_0[2]], half_e4[s_ptr_1[2]], half_e4[s_ptr_2[2]], half_e4[s_ptr_3[2]]));                        \
      const __m512 wt_f1 = _mm512_broadcast_f32x8(_mm256_setr_ps(                                                      \
          half_e4[s_ptr_0[1]], half_e4[s_ptr_1[1]], half_e4[s_ptr_2[1]], half_e4[s_ptr_3[1]],                          \
          half_e4[s_ptr_0[3]], half_e4[s_ptr_1[3]], half_e4[s_ptr_2[3]], half_e4[s_ptr_3[3]]));                        \
      for (int r = 0; r < M; ++r) {                                                                                    \
        const ColdQ8* y = in[r] + 2 * b;                                                                               \
        FLYX_Q8_NVFP4_ROW_ONE(0, y, SUM);                                                                              \
        FLYX_Q8_NVFP4_ROW_ONE(1, y, SUM);                                                                              \
        FLYX_Q8_NVFP4_ROW_ONE(2, y, SUM);                                                                              \
        FLYX_Q8_NVFP4_ROW_ONE(3, y, SUM);                                                                              \
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(z_0, z_1), _mm512_unpackhi_epi32(z_0, z_1));        \
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(z_2, z_3), _mm512_unpackhi_epi32(z_2, z_3));        \
        const __m512i sum16 = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));      \
        const __m512 f01 = _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(sum16, sum16, 0xD8));                               \
        const __m512 dx = _mm512_broadcast_f32x8(                                                                      \
            _mm256_setr_ps(y[0].d, y[2].d, y[4].d, y[6].d, y[1].d, y[3].d, y[5].d, y[7].d));                           \
        const __m512 f0 = _mm512_broadcast_f32x8(_mm512_castps512_ps256(f01));                                         \
        const __m512 f1 = _mm512_broadcast_f32x8(_mm512_extractf32x8_ps(f01, 1));                                      \
        __m512& dst = half_idx ? acc_hi[r] : acc_lo[r];                                                                \
        dst = _mm512_mask3_fmadd_ps(f0, _mm512_mul_ps(dx, wt_f0), dst, mask);                                          \
        dst = _mm512_mask3_fmadd_ps(f1, _mm512_mul_ps(dx, wt_f1), dst, mask);                                          \
      }                                                                                                                \
    }                                                                                                                  \
    if (b < blocks) {                                                                                                  \
      const int rem = blocks - b;                                                                                      \
      const int q = (b >> 2) & 3;                                                                                      \
      const int half_idx = q >> 1;                                                                                     \
      const uint32_t m4 = (1u << rem) - 1u;                                                                            \
      const __mmask16 mask = __mmask16((m4 | (m4 << 4)) << (8 * (q & 1)));                                             \
      __m512i mag[3];                                                                                                  \
      __mmask64 neg[3]{};                                                                                              \
      float f0_arr[8] = {}, f1_arr[8] = {};                                                                            \
      for (int t = 0; t < rem; ++t) {                                                                                  \
        const uint8_t* s_ptr = scales_plane + size_t(b + t) * 4;                                                       \
        const uint8_t* c_ptr = row + size_t(b + t) * 32;                                                               \
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c_ptr));                               \
        const __m256i low = _mm256_and_si256(raw, nibble);                                                             \
        const __m256i high = _mm256_and_si256(_mm256_srli_epi16(raw, 4), nibble);                                      \
        const __m256i a = _mm256_unpacklo_epi8(low, high);                                                             \
        const __m256i c = _mm256_unpackhi_epi8(low, high);                                                             \
        const __m512i codes = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_permute2x128_si256(a, c, 0x20)),       \
                                                 _mm256_permute2x128_si256(a, c, 0x31), 1);                            \
        const __m512i w = _mm512_shuffle_epi8(table, codes);                                                           \
        mag[t] = _mm512_abs_epi8(w);                                                                                   \
        neg[t] = _mm512_movepi8_mask(w);                                                                               \
        f0_arr[t] = half_e4[s_ptr[0]];                                                                                 \
        f1_arr[t] = half_e4[s_ptr[1]];                                                                                 \
        f0_arr[4 + t] = half_e4[s_ptr[2]];                                                                             \
        f1_arr[4 + t] = half_e4[s_ptr[3]];                                                                             \
      }                                                                                                                \
      const __m512 wt_f0 = _mm512_broadcast_f32x8(_mm256_loadu_ps(f0_arr));                                            \
      const __m512 wt_f1 = _mm512_broadcast_f32x8(_mm256_loadu_ps(f1_arr));                                            \
      for (int r = 0; r < M; ++r) {                                                                                    \
        const ColdQ8* y = in[r] + 2 * b;                                                                               \
        __m512i z[4] = {zero, zero, zero, zero};                                                                       \
        for (int t = 0; t < rem; ++t) {                                                                                \
          const __m512i v = _mm512_inserti64x4(                                                                        \
              _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[2 * t].q))),                \
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[2 * t + 1].q)), 1);                                \
          z[t] = SUM(mag[t], _mm512_mask_sub_epi8(v, neg[t], zero, v));                                                \
        }                                                                                                              \
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(z[0], z[1]), _mm512_unpackhi_epi32(z[0], z[1]));    \
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(z[2], z[3]), _mm512_unpackhi_epi32(z[2], z[3]));    \
        const __m512i sum16 = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));      \
        const __m512 f01 = _mm512_cvtepi32_ps(_mm512_shuffle_i32x4(sum16, sum16, 0xD8));                               \
        const __m512 dx = _mm512_broadcast_f32x8(_mm256_setr_ps(                                                       \
            y[0].d, rem > 1 ? y[2].d : 0.f, rem > 2 ? y[4].d : 0.f, 0.f,                                              \
            y[1].d, rem > 1 ? y[3].d : 0.f, rem > 2 ? y[5].d : 0.f, 0.f));                                             \
        const __m512 f0 = _mm512_broadcast_f32x8(_mm512_castps512_ps256(f01));                                         \
        const __m512 f1 = _mm512_broadcast_f32x8(_mm512_extractf32x8_ps(f01, 1));                                      \
        __m512& dst = half_idx ? acc_hi[r] : acc_lo[r];                                                                \
        dst = _mm512_mask3_fmadd_ps(f0, _mm512_mul_ps(dx, wt_f0), dst, mask);                                          \
        dst = _mm512_mask3_fmadd_ps(f1, _mm512_mul_ps(dx, wt_f1), dst, mask);                                          \
      }                                                                                                                \
    }                                                                                                                  \
    for (int r = 0; r < M; ++r) out[r] = tree32_warp_512(acc_lo[r], acc_hi[r]);                                        \
  }

// Two Q8_0 blocks a 512-bit product; each block's eight lanes then add into the one 8-lane sum in block order.
#define FLYX_Q8_Q80_512(NAME, TARGET, SUM)                                                                             \
  template <int M>                                                                                                     \
  TARGET void NAME(const uint8_t* row, const ColdQ8* const* in, int cols, float* out) {                                \
    const float* half = cold_half_values();                                                                            \
    const __m512i zero = _mm512_setzero_si512();                                                                       \
    __m256 acc[M];                                                                                                     \
    for (int r = 0; r < M; ++r) acc[r] = _mm256_setzero_ps();                                                          \
    const int blocks = cols / 32;                                                                                      \
    int b = 0;                                                                                                         \
    for (; b + 2 <= blocks; b += 2) {                                                                                  \
      const uint8_t* s0 = row + size_t(b) * 34;                                                                        \
      const uint8_t* s1 = s0 + 34;                                                                                     \
      const uint8_t* c0 = s0 + 2;                                                                                      \
      const uint8_t* c1 = s1 + 2;                                                                                      \
      uint16_t d0, d1;                                                                                                 \
      std::memcpy(&d0, s0, 2);                                                                                         \
      std::memcpy(&d1, s1, 2);                                                                                         \
      const float w0 = half[d0], w1 = half[d1];                                                                        \
      const __m512i w = _mm512_inserti64x4(                                                                            \
          _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c0))),                           \
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c1)), 1);                                                \
      const __m512i magnitude = _mm512_abs_epi8(w); /* -128 reads as 128 unsigned: exact */                           \
      const __mmask64 negative = _mm512_movepi8_mask(w);                                                               \
      for (int r = 0; r < M; ++r) {                                                                                    \
        const ColdQ8* y = in[r] + b;                                                                                   \
        const __m512i v = _mm512_inserti64x4(                                                                          \
            _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[0].q))),                      \
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[1].q)), 1);                                          \
        const __m512 f = _mm512_cvtepi32_ps(SUM(magnitude, _mm512_mask_sub_epi8(v, negative, zero, v)));              \
        acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(w0 * y[0].d), _mm512_castps512_ps256(f), acc[r]);                      \
        acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(w1 * y[1].d), _mm512_extractf32x8_ps(f, 1), acc[r]);                   \
      }                                                                                                                \
    }                                                                                                                  \
    if (b < blocks) {                                                                                                  \
      const uint8_t* sb = row + size_t(b) * 34;                                                                        \
      q8_0_block_avx2<M>(sb, sb + 2, in, b, half, acc);                                                                \
    }                                                                                                                  \
    for (int r = 0; r < M; ++r) out[r] = tree8_avx2(acc[r]);                                                           \
  }

// Mapped/paged Q8_0 split planes: 8 units (256 weights) per step into 2 ZMM accumulators (32 warp-lane streams) —
// 0 ULP bit-identical to GPU FQ8_0 in k_moe_blocks_q8_dp4a. Compile-time unrolled 8-unit main loop avoids stack spills.
#define FLYX_Q8_Q80_DECODE_PAIR(IDX, U_IDX)                                                                            \
  uint16_t d0_##IDX = 0, d1_##IDX = 0;                                                                                 \
  std::memcpy(&d0_##IDX, scales_plane + size_t(U_IDX) * 2, 2);                                                         \
  std::memcpy(&d1_##IDX, scales_plane + size_t((U_IDX) + 1) * 2, 2);                                                   \
  const __m512i w_##IDX = _mm512_inserti64x4(                                                                          \
      _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + size_t(U_IDX) * 32))),          \
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + size_t((U_IDX) + 1) * 32)), 1);                        \
  const __m512i mag_##IDX = _mm512_abs_epi8(w_##IDX);                                                                  \
  const __mmask64 neg_##IDX = _mm512_movepi8_mask(w_##IDX)

#define FLYX_Q8_Q80_SPLIT_512(NAME, TARGET, SUM)                                                                       \
  template <int M>                                                                                                     \
  TARGET void NAME##_impl(const uint8_t* row, const uint8_t* scales_plane, const ColdQ8* const* in, int cols,          \
                          float* out) {                                                                                \
    const float* half = cold_half_values();                                                                            \
    const __m512i zero = _mm512_setzero_si512();                                                                       \
    __m512 acc_lo[M], acc_hi[M];                                                                                       \
    for (int r = 0; r < M; ++r) acc_lo[r] = acc_hi[r] = _mm512_setzero_ps();                                           \
    const int units = cols / 32;                                                                                       \
    int u = 0;                                                                                                         \
    for (; u + 8 <= units; u += 8) {                                                                                   \
      const int q = (u >> 3) & 3;                                                                                      \
      const int half_idx = q >> 1;                                                                                     \
      const __mmask16 mask = __mmask16(0x00FFu << (8 * (q & 1)));                                                      \
      FLYX_Q8_Q80_DECODE_PAIR(0, u + 0);                                                                               \
      FLYX_Q8_Q80_DECODE_PAIR(1, u + 2);                                                                               \
      FLYX_Q8_Q80_DECODE_PAIR(2, u + 4);                                                                               \
      FLYX_Q8_Q80_DECODE_PAIR(3, u + 6);                                                                               \
      const __m512 wt_sc = _mm512_broadcast_f32x8(_mm256_setr_ps(                                                      \
          half[d0_0], half[d0_1], half[d0_2], half[d0_3], half[d1_0], half[d1_1], half[d1_2], half[d1_3]));            \
      for (int r = 0; r < M; ++r) {                                                                                    \
        const ColdQ8* y = in[r] + u;                                                                                   \
        FLYX_Q8_NVFP4_ROW_ONE(0, y, SUM);                                                                              \
        FLYX_Q8_NVFP4_ROW_ONE(1, y, SUM);                                                                              \
        FLYX_Q8_NVFP4_ROW_ONE(2, y, SUM);                                                                              \
        FLYX_Q8_NVFP4_ROW_ONE(3, y, SUM);                                                                              \
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(z_0, z_1), _mm512_unpackhi_epi32(z_0, z_1));        \
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(z_2, z_3), _mm512_unpackhi_epi32(z_2, z_3));        \
        const __m512i sum16 = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));      \
        const __m512i shuf = _mm512_shuffle_i32x4(sum16, sum16, 0xD8);                                                 \
        const __m256i sum8 = _mm256_add_epi32(_mm512_castsi512_si256(shuf), _mm512_extracti64x4_epi64(shuf, 1));       \
        const __m256 dx8 = _mm256_setr_ps(y[0].d, y[2].d, y[4].d, y[6].d, y[1].d, y[3].d, y[5].d, y[7].d);             \
        __m512& dst = half_idx ? acc_hi[r] : acc_lo[r];                                                                \
        dst = _mm512_mask3_fmadd_ps(_mm512_broadcast_f32x8(_mm256_cvtepi32_ps(sum8)),                                  \
                                    _mm512_mul_ps(_mm512_broadcast_f32x8(dx8), wt_sc), dst, mask);                     \
      }                                                                                                                \
    }                                                                                                                  \
    if (u < units) {                                                                                                   \
      const int rem_u = units - u;                                                                                     \
      const int q = (u >> 3) & 3;                                                                                      \
      const int half_idx = q >> 1;                                                                                     \
      uint32_t m8 = 0;                                                                                                 \
      for (int i = 0; i < rem_u; ++i) m8 |= 1u << (((i & 1) << 2) | (i >> 1));                                         \
      const __mmask16 mask = __mmask16(m8 << (8 * (q & 1)));                                                           \
      __m512i mag[4];                                                                                                  \
      __mmask64 neg[4]{};                                                                                              \
      float w_arr[8] = {};                                                                                             \
      for (int t = 0; t < 4; ++t) {                                                                                    \
        if (2 * t >= rem_u) break;                                                                                     \
        uint16_t d0 = 0, d1 = 0;                                                                                       \
        std::memcpy(&d0, scales_plane + size_t(u + 2 * t) * 2, 2);                                                     \
        w_arr[t] = half[d0];                                                                                           \
        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + size_t(u + 2 * t) * 32));         \
        __m256i w1 = _mm256_setzero_si256();                                                                           \
        if (2 * t + 1 < rem_u) {                                                                                       \
          std::memcpy(&d1, scales_plane + size_t(u + 2 * t + 1) * 2, 2);                                               \
          w_arr[4 + t] = half[d1];                                                                                     \
          w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + size_t(u + 2 * t + 1) * 32));                 \
        }                                                                                                              \
        const __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);                                       \
        mag[t] = _mm512_abs_epi8(w);                                                                                   \
        neg[t] = _mm512_movepi8_mask(w);                                                                               \
      }                                                                                                                \
      const __m512 wt_sc = _mm512_broadcast_f32x8(_mm256_loadu_ps(w_arr));                                             \
      for (int r = 0; r < M; ++r) {                                                                                    \
        const ColdQ8* y = in[r] + u;                                                                                   \
        __m512i z[4] = {zero, zero, zero, zero};                                                                       \
        for (int t = 0; t < 4; ++t) {                                                                                  \
          if (2 * t >= rem_u) break;                                                                                   \
          const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[2 * t].q));                         \
          const __m256i v1 = (2 * t + 1 < rem_u)                                                                       \
                                 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[2 * t + 1].q))                \
                                 : _mm256_setzero_si256();                                                             \
          const __m512i v = _mm512_inserti64x4(_mm512_castsi256_si512(v0), v1, 1);                                     \
          z[t] = SUM(mag[t], _mm512_mask_sub_epi8(v, neg[t], zero, v));                                                \
        }                                                                                                              \
        const __m512i s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(z[0], z[1]), _mm512_unpackhi_epi32(z[0], z[1]));    \
        const __m512i s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(z[2], z[3]), _mm512_unpackhi_epi32(z[2], z[3]));    \
        const __m512i sum16 = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));      \
        const __m512i shuf = _mm512_shuffle_i32x4(sum16, sum16, 0xD8);                                                 \
        const __m256i sum8 = _mm256_add_epi32(_mm512_castsi512_si256(shuf), _mm512_extracti64x4_epi64(shuf, 1));       \
        const __m256 dx8 = _mm256_setr_ps(                                                                             \
            y[0].d, rem_u > 2 ? y[2].d : 0.f, rem_u > 4 ? y[4].d : 0.f, rem_u > 6 ? y[6].d : 0.f,                     \
            rem_u > 1 ? y[1].d : 0.f, rem_u > 3 ? y[3].d : 0.f, rem_u > 5 ? y[5].d : 0.f, rem_u > 7 ? y[7].d : 0.f);  \
        __m512& dst = half_idx ? acc_hi[r] : acc_lo[r];                                                                \
        dst = _mm512_mask3_fmadd_ps(_mm512_broadcast_f32x8(_mm256_cvtepi32_ps(sum8)),                                  \
                                    _mm512_mul_ps(_mm512_broadcast_f32x8(dx8), wt_sc), dst, mask);                     \
      }                                                                                                                \
    }                                                                                                                  \
    for (int r = 0; r < M; ++r) out[r] = tree32_warp_512(acc_lo[r], acc_hi[r]);                                        \
  }

FLYX_Q8_NVFP4_512(nvfp4_512, FLYX_Q8_512, FLYX_Q8_SUM_BW)
FLYX_Q8_NVFP4_512(nvfp4_vnni, FLYX_Q8_VNNI, FLYX_Q8_SUM_VNNI)
FLYX_Q8_NVFP4_SPLIT_512(nvfp4_split_512, FLYX_Q8_512, FLYX_Q8_SUM_BW)
FLYX_Q8_NVFP4_SPLIT_512(nvfp4_split_vnni, FLYX_Q8_VNNI, FLYX_Q8_SUM_VNNI)
FLYX_Q8_Q80_512(q8_0_512, FLYX_Q8_512, FLYX_Q8_SUM_BW)
FLYX_Q8_Q80_512(q8_0_vnni, FLYX_Q8_VNNI, FLYX_Q8_SUM_VNNI)
FLYX_Q8_Q80_SPLIT_512(q8_0_split_512, FLYX_Q8_512, FLYX_Q8_SUM_BW)
FLYX_Q8_Q80_SPLIT_512(q8_0_split_vnni, FLYX_Q8_VNNI, FLYX_Q8_SUM_VNNI)
#endif  // FLYX_Q8_X86

using Tile = void (*)(const uint8_t*, const ColdQ8* const*, int, float*);
using SplitTile = void (*)(const uint8_t*, const uint8_t*, const ColdQ8* const*, int, float*);
template <template <int> class K>
constexpr std::array<Tile, kMaxTile> tiles() {
  return {K<1>::f, K<2>::f, K<3>::f, K<4>::f, K<5>::f, K<6>::f, K<7>::f, K<8>::f};
}
template <template <int> class K>
constexpr std::array<SplitTile, kMaxTile> split_tiles() {
  return {K<1>::f, K<2>::f, K<3>::f, K<4>::f, K<5>::f, K<6>::f, K<7>::f, K<8>::f};
}
#define FLYX_Q8_TILES(NAME, FN)                                                                                        \
  template <int M> struct NAME {                                                                                       \
    static constexpr Tile f = FN<M>;                                                                                   \
  };
#define FLYX_Q8_SPLIT_TILES(NAME, FN)                                                                                  \
  template <int M> struct NAME {                                                                                       \
    static constexpr SplitTile f = FN<M>;                                                                              \
  };
template <int M> void nvfp4_scalar_tile(const uint8_t* w, const ColdQ8* const* x, int k, float* o) {
  scalar_tile<nvfp4_q8_0_scalar, M>(w, x, k, o);
}
template <int M> void q8_0_scalar_tile(const uint8_t* w, const ColdQ8* const* x, int k, float* o) {
  scalar_tile<q8_0_q8_0_scalar, M>(w, x, k, o);
}
template <int M>
void nvfp4_split_scalar_tile(const uint8_t* c, const uint8_t* s, const ColdQ8* const* x, int k, float* o) {
  split_scalar_tile<nvfp4_split_scalar, M>(c, s, x, k, o);
}
template <int M>
void q8_0_split_scalar_tile(const uint8_t* c, const uint8_t* s, const ColdQ8* const* x, int k, float* o) {
  split_scalar_tile<q8_0_split_scalar, M>(c, s, x, k, o);
}
FLYX_Q8_TILES(NvfpScalarTiles, nvfp4_scalar_tile)
FLYX_Q8_TILES(Q80ScalarTiles, q8_0_scalar_tile)
FLYX_Q8_SPLIT_TILES(NvfpSplitScalarTiles, nvfp4_split_scalar_tile)
FLYX_Q8_SPLIT_TILES(Q80SplitScalarTiles, q8_0_split_scalar_tile)
#ifdef FLYX_Q8_X86
FLYX_Q8_TILES(NvfpAvx2Tiles, nvfp4_avx2)
FLYX_Q8_TILES(NvfpBwTiles, nvfp4_512)
FLYX_Q8_TILES(NvfpVnniTiles, nvfp4_vnni)
FLYX_Q8_TILES(Q80Avx2Tiles, q8_0_avx2)
FLYX_Q8_TILES(Q80BwTiles, q8_0_512)
FLYX_Q8_TILES(Q80VnniTiles, q8_0_vnni)
FLYX_Q8_SPLIT_TILES(NvfpSplitAvx2Tiles, nvfp4_split_avx2)
FLYX_Q8_SPLIT_TILES(NvfpSplitBwTiles, nvfp4_split_512_impl)
FLYX_Q8_SPLIT_TILES(NvfpSplitVnniTiles, nvfp4_split_vnni_impl)
FLYX_Q8_SPLIT_TILES(Q80SplitAvx2Tiles, q8_0_split_avx2)
FLYX_Q8_SPLIT_TILES(Q80SplitBwTiles, q8_0_split_512_impl)
FLYX_Q8_SPLIT_TILES(Q80SplitVnniTiles, q8_0_split_vnni_impl)
#endif
#undef FLYX_Q8_TILES
#undef FLYX_Q8_SPLIT_TILES

// One table of tile kernels a type and instruction set; the single-row dot is the table's first entry.
template <const std::array<Tile, kMaxTile>& T>
float single_row(const uint8_t* row, const ColdQ8* x, int cols) {
  float out;
  T[0](row, &x, cols, &out);
  return out;
}

// The input rows (up to kMaxTile at a time) that share each weight row's decode: every row's sum is its single-row bits.
template <const std::array<Tile, kMaxTile>& T>
void project_tiles(const uint8_t* weights, size_t stride, int begin, int end, const ActRows& x, float* out,
                   size_t ld_out) {
  const ColdQ8* in[kMaxTile];
  for (int r = 0; r < x.n_rows; r += kMaxTile) {
    const int n = std::min(kMaxTile, x.n_rows - r);
    for (int i = 0; i < n; ++i) in[i] = x.quant + size_t(x.slots[r + i] / x.divisor) * size_t(x.cols / 32);
    const Tile tile = T[size_t(n - 1)];
    for (int j = begin; j < end; ++j) {
      float sums[kMaxTile];
      tile(weights + size_t(j) * stride, in, x.cols, sums);
      for (int i = 0; i < n; ++i) out[size_t(r + i) * ld_out + size_t(j - begin)] = x.gain * sums[i];
    }
  }
}

constexpr auto kNvfpScalar = tiles<NvfpScalarTiles>();
constexpr auto kQ80Scalar = tiles<Q80ScalarTiles>();
constexpr auto kNvfpSplitScalar = split_tiles<NvfpSplitScalarTiles>();
constexpr auto kQ80SplitScalar = split_tiles<Q80SplitScalarTiles>();
#ifdef FLYX_Q8_X86
constexpr auto kNvfpAvx2 = tiles<NvfpAvx2Tiles>();
constexpr auto kNvfpBw = tiles<NvfpBwTiles>();
constexpr auto kNvfpVnni = tiles<NvfpVnniTiles>();
constexpr auto kQ80Avx2 = tiles<Q80Avx2Tiles>();
constexpr auto kQ80Bw = tiles<Q80BwTiles>();
constexpr auto kQ80Vnni = tiles<Q80VnniTiles>();
constexpr auto kNvfpSplitAvx2 = split_tiles<NvfpSplitAvx2Tiles>();
constexpr auto kNvfpSplitBw = split_tiles<NvfpSplitBwTiles>();
constexpr auto kNvfpSplitVnni = split_tiles<NvfpSplitVnniTiles>();
constexpr auto kQ80SplitAvx2 = split_tiles<Q80SplitAvx2Tiles>();
constexpr auto kQ80SplitBw = split_tiles<Q80SplitBwTiles>();
constexpr auto kQ80SplitVnni = split_tiles<Q80SplitVnniTiles>();
#endif

template <const std::array<Tile, kMaxTile>& T>
QuantDot pick(ExpertKernel* shared) {
  if (shared) *shared = project_tiles<T>;
  return single_row<T>;
}

const std::array<SplitTile, kMaxTile>* pick_split_table(int dtype, int cols, CpuIsa limit) {
  const bool nv = dtype == FLYX_DT_GGML_NVFP4;
  if (!(nv && cols > 0 && cols % 64 == 0) && !(dtype == FLYX_DT_GGML_Q8_0 && cols > 0 && cols % 32 == 0))
    return nullptr;
#ifdef FLYX_Q8_X86
  const ColdCpu& cpu = cold_cpu();
  if (limit >= CpuIsa::avx512 && cpu.avx512) {
    if (cpu.vnni) return nv ? &kNvfpSplitVnni : &kQ80SplitVnni;
    return nv ? &kNvfpSplitBw : &kQ80SplitBw;
  }
  if (limit >= CpuIsa::avx2 && cpu.avx2) return nv ? &kNvfpSplitAvx2 : &kQ80SplitAvx2;
#endif
  (void)limit;
  return nv ? &kNvfpSplitScalar : &kQ80SplitScalar;
}
}  // namespace

void quantize_ggml_q8_0(const float* input, ColdQ8* out, int cols, CpuIsa limit) {
  if (cols % 32) throw std::invalid_argument("ggml Q8_0 inputs need whole groups of 32");
#ifdef FLYX_Q8_X86
  if (limit >= CpuIsa::avx2 && cold_cpu().avx2) return quantize_avx2(input, out, cols / 32);
#endif
  (void)limit;
  for (int g = 0; g < cols / 32; ++g) quantize_group_scalar(input + 32 * g, out[g]);
}

float cold_ggml_dot_scalar(int dtype, const uint8_t* row, const ColdQ8* x, int cols) {
  return dtype == FLYX_DT_GGML_NVFP4 ? nvfp4_q8_0_scalar(row, x, cols) : q8_0_q8_0_scalar(row, x, cols);
}

QuantDot cold_ggml_kernel(int dtype, int cols, CpuIsa limit, ExpertKernel* shared, bool vnni) {
  if (shared) *shared = nullptr;
  const bool nv = dtype == FLYX_DT_GGML_NVFP4;
  if (!(nv && cols % 64 == 0) && !(dtype == FLYX_DT_GGML_Q8_0 && cols % 32 == 0)) return nullptr;
#ifdef FLYX_Q8_X86
  const ColdCpu& cpu = cold_cpu();
  if (limit >= CpuIsa::avx512 && cpu.avx512) {
    if (cpu.vnni && vnni) return nv ? pick<kNvfpVnni>(shared) : pick<kQ80Vnni>(shared);
    return nv ? pick<kNvfpBw>(shared) : pick<kQ80Bw>(shared);
  }
  if (limit >= CpuIsa::avx2 && cpu.avx2) return nv ? pick<kNvfpAvx2>(shared) : pick<kQ80Avx2>(shared);
#endif
  (void)limit;
  (void)vnni;
  return nv ? pick<kNvfpScalar>(shared) : pick<kQ80Scalar>(shared);
}

bool cold_split_q8_project(int dtype, const uint8_t* payload, size_t payload_stride, const uint8_t* scales,
                           size_t scale_stride, int c0, int c1, int cols, const ColdQ8* const* in, const int* out_rows,
                           int n_rows, float gain, float* out, size_t ld_out, CpuIsa limit) {
  const auto* table = pick_split_table(dtype, cols, limit);
  if (!table || n_rows <= 0 || c1 <= c0) return table != nullptr;
  for (int r = 0; r < n_rows;) {
    const int n = std::min(kMaxTile, n_rows - r);
    const SplitTile tile = (*table)[size_t(n - 1)];
    for (int c = c0; c < c1; ++c) {
      float sums[kMaxTile];
      tile(payload + size_t(c) * payload_stride, scales + size_t(c) * scale_stride, in + r, cols, sums);
      for (int i = 0; i < n; ++i) out[size_t(out_rows[r + i]) * ld_out + size_t(c)] = gain * sums[i];
    }
    r += n;
  }
  return true;
}

float cold_split_q8_dot(int dtype, const uint8_t* codes, const uint8_t* scales, const ColdQ8* x, int cols,
                        CpuIsa limit) {
  const auto* table = pick_split_table(dtype, cols, limit);
  if (!table) return 0.f;
  float sum = 0.f;
  (*table)[0](codes, scales, &x, cols, &sum);
  return sum;
}

void cold_situ_exact(const float* gate, const float* up, int n, float beta, float linear_beta, float* out) {
  for (int i = 0; i < n; ++i) out[i] = situ_exact::situ(gate[i], up[i], beta, linear_beta);
}
}  // namespace flyx::cuda
