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

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define FLYX_Q8_X86 1
#if defined(_MSC_VER) && !defined(__clang__)
#define FLYX_Q8_AVX2 __declspec(noinline)
#define FLYX_Q8_512 __declspec(noinline)
#define FLYX_Q8_VNNI __declspec(noinline)
#define FLYX_Q8_IN2 __forceinline
#define FLYX_Q8_IN512 __forceinline
#else
#define FLYX_Q8_AVX2 __attribute__((target("avx2,fma")))
#define FLYX_Q8_512 __attribute__((target("avx2,fma,avx512f,avx512bw,avx512dq")))
#define FLYX_Q8_VNNI __attribute__((target("avx2,fma,avx512f,avx512bw,avx512dq,avx512vnni")))
#define FLYX_Q8_IN2 inline __attribute__((target("avx2,fma"), always_inline))
#define FLYX_Q8_IN512 inline __attribute__((target("avx2,fma,avx512f,avx512bw,avx512dq"), always_inline))
#endif
#endif

namespace flyx::cuda {
using ops::ggml::kvalues_mxfp4;  // the e2m1 values doubled, as integers (ggml's kvalues_fp4)

namespace {
constexpr int kMaxTile = 8;  // input rows that share one decode of a weight block

// NVFP4's e4m3 scale as ggml's dot reads it: half its value (the e2m1 codes are doubled), bit 7 ignored, 0x7F as
// zero.  Every entry is exact in float32.
const auto kHalfE4m3 = [] {
  std::array<float, 256> t{};
  for (int i = 0; i < 256; ++i) {
    const int v = i & 127, e = v >> 3, m = v & 7;
    t[size_t(i)] = v == 127 ? 0.f : e == 0 ? std::ldexp(float(m), -10) : std::ldexp(float(8 + m), e - 11);
  }
  return t;
}();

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

// Value j (0..15) of an NVFP4 block's group g: the low nibbles of bytes 8g..8g+7 are values 0..7, their high
// nibbles 8..15.
int nvfp4_code(const uint8_t* codes, int g, int j) {
  const uint8_t byte = codes[8 * g + (j & 7)];
  return j < 8 ? byte & 15 : byte >> 4;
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

// NVFP4 (64-value blocks: four e4m3 scales, then 32 code bytes) against Q8_0 inputs.  Lane 4g + p of 16 takes, block by
// block, the exact integer sum of group g's values 4p..4p+3 times their inputs, as fmaf(input d * half scale, sum,
// lane); the lanes reduce by tree16.  This is ggml_vec_dot_nvfp4_q8_0's AVX-512 branch, operation for operation.
float nvfp4_q8_0_scalar(const uint8_t* row, const ColdQ8* x, int cols) {
  float lane[16] = {};
  for (int b = 0; b < cols / 64; ++b) {
    const uint8_t* block = row + size_t(b) * 36;
    for (int g = 0; g < 4; ++g) {
      const ColdQ8& in = x[2 * b + g / 2];
      const float scale = in.d * kHalfE4m3[block[g]];
      for (int p = 0; p < 4; ++p) {
        int sum = 0;
        for (int i = 0; i < 4; ++i) {
          const int j = 4 * p + i;
          sum += kvalues_mxfp4[nvfp4_code(block + 4, g, j)] * in.q[16 * (g & 1) + j];
        }
        lane[4 * g + p] = std::fma(scale, float(sum), lane[4 * g + p]);
      }
    }
  }
  return tree16(lane);
}

// Q8_0 (32-value blocks: a binary16 scale, then 32 signed bytes) against Q8_0 inputs: lane l of 8 takes the exact sum of
// values 4l..4l+3 times their inputs as fmaf(weight d * input d, sum, lane), block by block; then tree8
// (ggml_vec_dot_q8_0_q8_0).
float q8_0_q8_0_scalar(const uint8_t* row, const ColdQ8* x, int cols) {
  const float* half = cold_half_values();
  float lane[8] = {};
  for (int b = 0; b < cols / 32; ++b) {
    const uint8_t* block = row + size_t(b) * 34;
    uint16_t bits;
    std::memcpy(&bits, block, 2);
    const float scale = half[bits] * x[b].d;
    const auto* w = reinterpret_cast<const int8_t*>(block + 2);
    for (int l = 0; l < 8; ++l) {
      int sum = 0;
      for (int i = 0; i < 4; ++i) sum += int(w[4 * l + i]) * x[b].q[4 * l + i];
      lane[l] = std::fma(scale, float(sum), lane[l]);
    }
  }
  return tree8(lane);
}

template <float (*Dot)(const uint8_t*, const ColdQ8*, int), int M>
void scalar_tile(const uint8_t* row, const ColdQ8* const* in, int cols, float* out) {
  for (int r = 0; r < M; ++r) out[r] = Dot(row, in[r], cols);
}

// ---- The GPU's q8 rounds' order (expert_cpu_order=gpu) ------------------------------------------------------------
// The inputs are the GPU's 8-bit groups (prepare_cold_q8: d = m / 127, q = the nearest integer of value / d); lane u %
// 32 of a warp's 32 adds unit u's (32 values') exact integer sums in ascending K, NVFP4 as its two 16-value groups'
// fmaf(float(sum), d * (e4m3 / 2), lane) low group first, Q8_0 as one fmaf(float(sum), d * weight d, lane); then the
// lanes by xor 1, 2, 4, 8, 16, each lane adding its partner to itself: moe_dp4a_tile's operations (moe_blocks_nvfp4.cu,
// the Q8_0 block type), on the file's blocks.
float tree32(const float* l) {
  float v[32];
  std::copy(l, l + 32, v);
  for (int o = 1; o < 32; o <<= 1) {
    float t[32];
    for (int s = 0; s < 32; ++s) t[s] = v[s] + v[s ^ o];
    std::copy(t, t + 32, v);
  }
  return v[0];
}

// Unit u of an NVFP4 row: groups 2 (u % 2) and 2 (u % 2) + 1 of block u / 2.
void nvfp4_gpu_unit(const uint8_t* row, const ColdQ8& in, int u, float& lane) {
  const uint8_t* block = row + size_t(u / 2) * 36;
  for (int h = 0; h < 2; ++h) {
    const int g = 2 * (u % 2) + h;
    int sum = 0;
    for (int j = 0; j < 16; ++j) sum += kvalues_mxfp4[nvfp4_code(block + 4, g, j)] * in.q[16 * h + j];
    lane = std::fma(float(sum), in.d * kHalfE4m3[block[g]], lane);
  }
}
void q8_0_gpu_unit(const uint8_t* row, const ColdQ8& in, int u, float& lane) {
  const uint8_t* block = row + size_t(u) * 34;
  uint16_t bits;
  std::memcpy(&bits, block, 2);
  const auto* w = reinterpret_cast<const int8_t*>(block + 2);
  int sum = 0;
  for (int i = 0; i < 32; ++i) sum += int(w[i]) * in.q[i];
  lane = std::fma(float(sum), in.d * cold_half_values()[bits], lane);
}
template <bool Nv>
float gpu_scalar(const uint8_t* row, const ColdQ8* x, int cols) {
  float lane[32] = {};
  for (int u = 0; u < cols / 32; ++u) {
    if constexpr (Nv) nvfp4_gpu_unit(row, x[u], u, lane[u % 32]);
    else q8_0_gpu_unit(row, x[u], u, lane[u % 32]);
  }
  return tree32(lane);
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

// Lanes 0..7 (groups 0 and 1) in lo, 8..15 (groups 2 and 3) in hi: tree16's first step is lo + hi.
template <int M>
FLYX_Q8_AVX2 void nvfp4_avx2(const uint8_t* row, const ColdQ8* const* in, int cols, float* out) {
  const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4)));
  const __m256i nibble = _mm256_set1_epi8(15), ones = _mm256_set1_epi16(1);
  __m256 lo[M], hi[M];
  for (int r = 0; r < M; ++r) lo[r] = hi[r] = _mm256_setzero_ps();
  for (int b = 0; b < cols / 64; ++b) {
    const uint8_t* block = row + size_t(b) * 36;
    const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 4));
    const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
    const __m256i a = _mm256_unpacklo_epi64(low, high), c = _mm256_unpackhi_epi64(low, high);  // [g0 g2], [g1 g3]
    const __m256i w01 = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x20));
    const __m256i w23 = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x31));
    const __m256i m01 = _mm256_abs_epi8(w01), m23 = _mm256_abs_epi8(w23);
    const __m256 s01 = _mm256_setr_m128(_mm_set1_ps(kHalfE4m3[block[0]]), _mm_set1_ps(kHalfE4m3[block[1]]));
    const __m256 s23 = _mm256_setr_m128(_mm_set1_ps(kHalfE4m3[block[2]]), _mm_set1_ps(kHalfE4m3[block[3]]));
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

// One Q8_0 block's eight lanes into acc (block b of the inputs).
template <int M>
FLYX_Q8_IN2 void q8_0_block_avx2(const uint8_t* block, const ColdQ8* const* in, int b, const float* half, __m256* acc) {
  uint16_t bits;
  std::memcpy(&bits, block, 2);
  const float dw = half[bits];
  const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 2));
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
  for (int b = 0; b < cols / 32; ++b) q8_0_block_avx2<M>(row + size_t(b) * 34, in, b, half, acc);
  for (int r = 0; r < M; ++r) out[r] = tree8_avx2(acc[r]);
}

// The GPU order on AVX2 (AVX-512 hosts too): spans of eight units, lanes 8 (span % 4) .. + 7 of the 32; a unit's codes
// as signed bytes (NVFP4 through the pshufb table, groups in value order), |code| x (input with the code's sign) on
// vpmaddubsw (NVFP4 at most 12 x 127, Q8_0 128 x 127 a product: no pair saturates), each group's sum by a tree of
// horizontal adds (exact), then each lane's fused multiply-adds as the scalar form orders them; the last units past
// whole spans by the scalar form, which ends their lanes.  M input rows share a span's decode.
template <bool Nv, int M>
FLYX_Q8_AVX2 void gpu_avx2(const uint8_t* row, const ColdQ8* const* in, int cols, float* out) {
  const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4)));
  const __m128i nibble = _mm_set1_epi8(15);
  const __m256i ones = _mm256_set1_epi16(1);
  const float* half = cold_half_values();
  const int units = cols / 32, spans = units / 8;
  __m256 acc[M][4];
  for (int r = 0; r < M; ++r)
    for (auto& a : acc[r]) a = _mm256_setzero_ps();
  for (int s = 0; s < spans; ++s) {
    __m256i w[8], mag[8];
    alignas(32) float f0[8], f1[8];
    for (int g = 0; g < 8; ++g) {
      const int u = 8 * s + g;
      if constexpr (Nv) {
        const uint8_t* block = row + size_t(u / 2) * 36;
        const int h = u % 2;
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 4 + 16 * h));
        const __m128i lo = _mm_and_si128(v, nibble), hi = _mm_and_si128(_mm_srli_epi16(v, 4), nibble);
        // Group 2h's values 0..15 (bytes 0..7, low nibbles then high), then group 2h + 1's.
        w[g] = _mm256_shuffle_epi8(table, _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi)));
        f0[g] = kHalfE4m3[block[2 * h]];
        f1[g] = kHalfE4m3[block[2 * h + 1]];
      } else {
        const uint8_t* block = row + size_t(u) * 34;
        uint16_t bits;
        std::memcpy(&bits, block, 2);
        w[g] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 2));
        f0[g] = half[bits];
      }
      mag[g] = _mm256_abs_epi8(w[g]);  // Q8_0's -128 reads as 128 unsigned: exact
    }
    const __m256 v0 = _mm256_load_ps(f0);
    for (int r = 0; r < M; ++r) {
      const ColdQ8* x = in[r] + 8 * s;
      __m256i part[8];
      alignas(32) float d[8];
      for (int g = 0; g < 8; ++g) {
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[g].q));
        part[g] = _mm256_madd_epi16(_mm256_maddubs_epi16(mag[g], _mm256_sign_epi8(q, w[g])), ones);
        d[g] = x[g].d;
      }
      // [g0..g3 low groups | g0..g3 high groups], and g4..g7's.
      const __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(part[0], part[1]), _mm256_hadd_epi32(part[2], part[3]));
      const __m256i c = _mm256_hadd_epi32(_mm256_hadd_epi32(part[4], part[5]), _mm256_hadd_epi32(part[6], part[7]));
      const __m256i lo = _mm256_permute2x128_si256(a, c, 0x20), hi = _mm256_permute2x128_si256(a, c, 0x31);
      const __m256 dv = _mm256_load_ps(d);
      __m256& lane = acc[r][s % 4];
      if constexpr (Nv) {
        lane = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo), _mm256_mul_ps(dv, v0), lane);
        lane = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi), _mm256_mul_ps(dv, _mm256_load_ps(f1)), lane);
      } else {
        lane = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(lo, hi)), _mm256_mul_ps(dv, v0), lane);
      }
    }
  }
  for (int r = 0; r < M; ++r) {
    alignas(32) float lane[32];
    for (int q = 0; q < 4; ++q) _mm256_store_ps(lane + 8 * q, acc[r][q]);
    for (int u = 8 * spans; u < units; ++u) {
      if constexpr (Nv) nvfp4_gpu_unit(row, in[r][u], u, lane[u % 32]);
      else q8_0_gpu_unit(row, in[r][u], u, lane[u % 32]);
    }
    out[r] = tree32(lane);
  }
}
template <int M>
void nvfp4_gpu_avx2(const uint8_t* w, const ColdQ8* const* x, int k, float* o) {
  gpu_avx2<true, M>(w, x, k, o);
}
template <int M>
void q8_0_gpu_avx2(const uint8_t* w, const ColdQ8* const* x, int k, float* o) {
  gpu_avx2<false, M>(w, x, k, o);
}

FLYX_Q8_IN512 float tree16_512(__m512 v) {
  const __m256 h = _mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v, 1));
  const __m128 q = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
  const __m128 t = _mm_add_ps(q, _mm_movehl_ps(q, q));
  return _mm_cvtss_f32(_mm_add_ss(t, _mm_movehdup_ps(t)));
}

// The four groups' 16 bytes each in one register, group g in 128-bit lane g: the 16-lane order itself.  The exact
// sums of four products a lane come from vpdpbusd (VNNI) or from vpmaddubsw and vpmaddwd (|code| at most 12 and |input|
// at most 127: no pair saturates).  GCC and Clang inline an intrinsic only into a function built for its instruction
// set, so each body is written once and compiled for both.
#define FLYX_Q8_SUM_BW(m, s) _mm512_madd_epi16(_mm512_maddubs_epi16(m, s), _mm512_set1_epi16(1))
#define FLYX_Q8_SUM_VNNI(m, s) _mm512_dpbusd_epi32(_mm512_setzero_si512(), m, s)
#define FLYX_Q8_NVFP4_512(NAME, TARGET, SUM)                                                                         \
  template <int M>                                                                                                     \
  TARGET void NAME(const uint8_t* row, const ColdQ8* const* in, int cols, float* out) {                               \
    const __m512i table = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4)));  \
    const __m512i lanes = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);                          \
    const __m512i zero = _mm512_setzero_si512();                                                                       \
    const __m256i nibble = _mm256_set1_epi8(15);                                                                       \
    __m512 acc[M];                                                                                                     \
    for (int r = 0; r < M; ++r) acc[r] = _mm512_setzero_ps();                                                          \
    for (int b = 0; b < cols / 64; ++b) {                                                                              \
      const uint8_t* block = row + size_t(b) * 36;                                                                     \
      const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 4));                               \
      const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);      \
      const __m256i a = _mm256_unpacklo_epi64(low, high), c = _mm256_unpackhi_epi64(low, high); /* [g0 g2] [g1 g3] */ \
      const __m512i codes = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_permute2x128_si256(a, c, 0x20)),         \
                                               _mm256_permute2x128_si256(a, c, 0x31), 1);                              \
      const __m512i w = _mm512_shuffle_epi8(table, codes);                                                             \
      const __m512i magnitude = _mm512_abs_epi8(w);                                                                    \
      const __mmask64 negative = _mm512_movepi8_mask(w);                                                               \
      const __m128 s4 =                                                                                                \
          _mm_setr_ps(kHalfE4m3[block[0]], kHalfE4m3[block[1]], kHalfE4m3[block[2]], kHalfE4m3[block[3]]);            \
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

// Two Q8_0 blocks a 512-bit product; each block's eight lanes then add into the one 8-lane sum in block order.
#define FLYX_Q8_Q80_512(NAME, TARGET, SUM)                                                                           \
  template <int M>                                                                                                     \
  TARGET void NAME(const uint8_t* row, const ColdQ8* const* in, int cols, float* out) {                               \
    const float* half = cold_half_values();                                                                            \
    const __m512i zero = _mm512_setzero_si512();                                                                       \
    __m256 acc[M];                                                                                                     \
    for (int r = 0; r < M; ++r) acc[r] = _mm256_setzero_ps();                                                          \
    const int blocks = cols / 32;                                                                                      \
    int b = 0;                                                                                                         \
    for (; b + 2 <= blocks; b += 2) {                                                                                  \
      const uint8_t* b0 = row + size_t(b) * 34;                                                                        \
      const uint8_t* b1 = b0 + 34;                                                                                     \
      uint16_t d0, d1;                                                                                                 \
      std::memcpy(&d0, b0, 2);                                                                                         \
      std::memcpy(&d1, b1, 2);                                                                                         \
      const float w0 = half[d0], w1 = half[d1];                                                                        \
      const __m512i w = _mm512_inserti64x4(                                                                            \
          _mm512_castsi256_si512(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 2))),                        \
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + 2)), 1);                                            \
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
    if (b < blocks) q8_0_block_avx2<M>(row + size_t(b) * 34, in, b, half, acc);                                       \
    for (int r = 0; r < M; ++r) out[r] = tree8_avx2(acc[r]);                                                           \
  }

FLYX_Q8_NVFP4_512(nvfp4_512, FLYX_Q8_512, FLYX_Q8_SUM_BW)
FLYX_Q8_NVFP4_512(nvfp4_vnni, FLYX_Q8_VNNI, FLYX_Q8_SUM_VNNI)
FLYX_Q8_Q80_512(q8_0_512, FLYX_Q8_512, FLYX_Q8_SUM_BW)
FLYX_Q8_Q80_512(q8_0_vnni, FLYX_Q8_VNNI, FLYX_Q8_SUM_VNNI)
#undef FLYX_Q8_NVFP4_512
#undef FLYX_Q8_Q80_512
#undef FLYX_Q8_SUM_BW
#undef FLYX_Q8_SUM_VNNI
#endif

using Tile = void (*)(const uint8_t*, const ColdQ8* const*, int, float*);
template <template <int> class K>
constexpr std::array<Tile, kMaxTile> tiles() {
  return {K<1>::f, K<2>::f, K<3>::f, K<4>::f, K<5>::f, K<6>::f, K<7>::f, K<8>::f};
}
#define FLYX_Q8_TILES(NAME, FN)                                                                                        \
  template <int M> struct NAME {                                                                                       \
    static constexpr Tile f = FN<M>;                                                                                   \
  };
template <int M> void nvfp4_scalar_tile(const uint8_t* w, const ColdQ8* const* x, int k, float* o) {
  scalar_tile<nvfp4_q8_0_scalar, M>(w, x, k, o);
}
template <int M> void q8_0_scalar_tile(const uint8_t* w, const ColdQ8* const* x, int k, float* o) {
  scalar_tile<q8_0_q8_0_scalar, M>(w, x, k, o);
}
template <int M> void nvfp4_gpu_scalar_tile(const uint8_t* w, const ColdQ8* const* x, int k, float* o) {
  scalar_tile<gpu_scalar<true>, M>(w, x, k, o);
}
template <int M> void q8_0_gpu_scalar_tile(const uint8_t* w, const ColdQ8* const* x, int k, float* o) {
  scalar_tile<gpu_scalar<false>, M>(w, x, k, o);
}
FLYX_Q8_TILES(NvfpScalarTiles, nvfp4_scalar_tile)
FLYX_Q8_TILES(Q80ScalarTiles, q8_0_scalar_tile)
FLYX_Q8_TILES(NvfpGpuScalarTiles, nvfp4_gpu_scalar_tile)
FLYX_Q8_TILES(Q80GpuScalarTiles, q8_0_gpu_scalar_tile)
#ifdef FLYX_Q8_X86
FLYX_Q8_TILES(NvfpAvx2Tiles, nvfp4_avx2)
FLYX_Q8_TILES(NvfpBwTiles, nvfp4_512)
FLYX_Q8_TILES(NvfpVnniTiles, nvfp4_vnni)
FLYX_Q8_TILES(Q80Avx2Tiles, q8_0_avx2)
FLYX_Q8_TILES(Q80BwTiles, q8_0_512)
FLYX_Q8_TILES(Q80VnniTiles, q8_0_vnni)
FLYX_Q8_TILES(NvfpGpuAvx2Tiles, nvfp4_gpu_avx2)
FLYX_Q8_TILES(Q80GpuAvx2Tiles, q8_0_gpu_avx2)
#endif
#undef FLYX_Q8_TILES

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
constexpr auto kNvfpGpuScalar = tiles<NvfpGpuScalarTiles>();
constexpr auto kQ80GpuScalar = tiles<Q80GpuScalarTiles>();
#ifdef FLYX_Q8_X86
constexpr auto kNvfpAvx2 = tiles<NvfpAvx2Tiles>();
constexpr auto kNvfpBw = tiles<NvfpBwTiles>();
constexpr auto kNvfpVnni = tiles<NvfpVnniTiles>();
constexpr auto kQ80Avx2 = tiles<Q80Avx2Tiles>();
constexpr auto kQ80Bw = tiles<Q80BwTiles>();
constexpr auto kQ80Vnni = tiles<Q80VnniTiles>();
constexpr auto kNvfpGpuAvx2 = tiles<NvfpGpuAvx2Tiles>();
constexpr auto kQ80GpuAvx2 = tiles<Q80GpuAvx2Tiles>();
#endif

template <const std::array<Tile, kMaxTile>& T>
QuantDot pick(ExpertKernel* shared) {
  if (shared) *shared = project_tiles<T>;
  return single_row<T>;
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
  return nv ? pick<kNvfpScalar>(shared) : pick<kQ80Scalar>(shared);
}

float cold_gpu_q8_dot_scalar(int dtype, const uint8_t* row, const ColdQ8* x, int cols) {
  return dtype == FLYX_DT_GGML_NVFP4 ? gpu_scalar<true>(row, x, cols) : gpu_scalar<false>(row, x, cols);
}

QuantDot cold_gpu_q8_kernel(int dtype, int cols, CpuIsa limit, ExpertKernel* shared) {
  if (shared) *shared = nullptr;
  const bool nv = dtype == FLYX_DT_GGML_NVFP4;
  if (!(nv && cols % 64 == 0) && !(dtype == FLYX_DT_GGML_Q8_0 && cols % 32 == 0)) return nullptr;
#ifdef FLYX_Q8_X86
  if (limit >= CpuIsa::avx2 && cold_cpu().avx2) return nv ? pick<kNvfpGpuAvx2>(shared) : pick<kQ80GpuAvx2>(shared);
#endif
  (void)limit;
  return nv ? pick<kNvfpGpuScalar>(shared) : pick<kQ80GpuScalar>(shared);
}

void cold_situ_exact(const float* gate, const float* up, int n, float beta, float linear_beta, float* out) {
  for (int i = 0; i < n; ++i) out[i] = situ_exact::situ(gate[i], up[i], beta, linear_beta);
}
}  // namespace flyx::cuda
