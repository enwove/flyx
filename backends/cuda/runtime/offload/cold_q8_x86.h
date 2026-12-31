// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The AVX2 kernels of cold_q8.cpp's NVFP4, Q8_0 and MXFP4 dots, written once for their 4-product sum (Dot: vpmaddubsw +
// vpmaddwd, or AVX-VNNI's vpdpbusd) and instantiated by cold_q8_avx2.cpp and cold_q8_avxvnni.cpp; the AVX-512 files
// take the reductions and the packing from here.  Included only by those files, each built for AVX2 at least, and
// everything here has internal linkage (cold_simd.h says why).  Every kernel gives each input row the bits of its
// scalar form in cold_q8.cpp: the same exact integer sums, rounded to float32 in the same order.
#pragma once

#include <immintrin.h>

#include <cstring>
#include <limits>
#include <utility>

#include "backends/cuda/kernels/common/situ_exact.h"  // its constants alone: its functions are the baseline's
#include "backends/cuda/runtime/offload/cold_simd.h"
#include "ops/dtype/ggml.h"

// Accumulator arrays start as `__m256 acc[M]{}`: MSVC keeps those in registers, but an array a loop of setzero
// stores fills it keeps in memory (a load and a store around every FMA, the K types' dots at 0.6x).
#if defined(_MSC_VER) && !defined(__clang__)
#define FLYX_SIMD_INLINE __forceinline
#else
#define FLYX_SIMD_INLINE inline __attribute__((always_inline))
#endif

namespace flyx::cuda::cold_simd {
namespace {
using ops::ggml::kvalues_mxfp4;  // the e2m1 values doubled, as integers

// Four adjacent unsigned x signed byte products summed into each int32 lane by vpmaddubsw and vpmaddwd: exact while no
// pair of products leaves int16 (|weight| <= 128 against |input| <= 127, or NVFP4's offset codes <= 24).
struct MaddDot {
  static constexpr bool kInt32 = false;  // pairs saturate at int16: Q8_0 codes need their sign moved to the input
  static FLYX_SIMD_INLINE __m256i sum4(__m256i u, __m256i s) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
  }
};

FLYX_SIMD_INLINE __m256i load256(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }

// ggml's 8-lane reduction: (i, i + 4), then (i, i + 2), then (0, 1).
FLYX_SIMD_INLINE float tree8(__m256 v) {
  const __m128 q = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  const __m128 t = _mm_add_ps(q, _mm_movehl_ps(q, q));
  return _mm_cvtss_f32(_mm_add_ss(t, _mm_movehdup_ps(t)));
}

// The GPU's warp tree over 32 streams (xor 1, 2, 4, 8, 16; cold_q8.cpp tree32_warp), streams 0..31 in a0..a3.
FLYX_SIMD_INLINE float tree32_warp(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
  const __m256 h0 = _mm256_hadd_ps(a0, a1);  // p0 p1 p4 p5 | p2 p3 p6 p7, p[i] = l[2i] + l[2i + 1]
  const __m256 h1 = _mm256_hadd_ps(a2, a3);  // p8 p9 p12 p13 | p10 p11 p14 p15
  const __m256 q = _mm256_hadd_ps(h0, h1);   // q0 q2 q4 q6 | q1 q3 q5 q7, q[i] = p[2i] + p[2i + 1]
  const __m128 r = _mm_add_ps(_mm256_castps256_ps128(q), _mm256_extractf128_ps(q, 1));  // r[i] = q[2i] + q[2i + 1]
  const __m128 s = _mm_hadd_ps(r, r);                                                   // r0 + r1, r2 + r3
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

// NVFP4 split planes' scales as FNvfp4Planes::e4m3_half_f32 reads them (cold_q8.cpp's kHalfE4m3Gpu), from bytes in int32
// lanes: magnitude m >= 8 as the bits (m << 20) + (119 << 23), below 8 m / 1024, the sign bit kept (0x7F is 240).
FLYX_SIMD_INLINE __m256 e4m3_half_gpu(__m256i b) {
  const __m256i mag = _mm256_and_si256(b, _mm256_set1_epi32(127));
  const __m256i normal = _mm256_add_epi32(_mm256_slli_epi32(mag, 20), _mm256_set1_epi32(119 << 23));
  const __m256i small = _mm256_castps_si256(_mm256_mul_ps(_mm256_cvtepi32_ps(mag), _mm256_set1_ps(0.0009765625f)));
  const __m256i bits = _mm256_blendv_epi8(small, normal, _mm256_cmpgt_epi32(mag, _mm256_set1_epi32(7)));
  return _mm256_castsi256_ps(_mm256_or_si256(bits, _mm256_slli_epi32(_mm256_and_si256(b, _mm256_set1_epi32(128)), 24)));
}

// The halves' sums of n input rows' groups (cold_simd.h Packed), packed once a call.
void pack_rows(const ColdQ8* const* in, int n, int cols, uint8_t* buffer, Packed* out) {
  const int units = cols / 32, padded = packed_units(cols);
  const __m256i bias = _mm256_set1_epi8(char(0x80)), zero = _mm256_setzero_si256();
  for (int r = 0; r < n; ++r) {
    uint8_t* base = buffer + size_t(r) * packed_row_bytes(cols);
    auto* q = reinterpret_cast<int8_t*>(base);
    auto* d = reinterpret_cast<float*>(base + size_t(padded) * 32);
    auto* lo = reinterpret_cast<int32_t*>(d + padded);
    auto* hi = lo + padded;
    const ColdQ8* x = in[r];
    for (int u = 0; u < units; ++u) {
      const __m256i y = load256(x[u].q);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + 32 * size_t(u)), y);
      d[u] = x[u].d;
      // vpsadbw sums 8 bytes of y + 128 each.
      const __m256i s = _mm256_sad_epu8(_mm256_xor_si256(y, bias), zero);
      const __m128i lohi = _mm_add_epi64(_mm256_castsi256_si128(s), _mm_unpackhi_epi64(_mm256_castsi256_si128(s), _mm_setzero_si128()));
      const __m128i top = _mm256_extracti128_si256(s, 1);
      const __m128i hihi = _mm_add_epi64(top, _mm_unpackhi_epi64(top, _mm_setzero_si128()));
      lo[u] = _mm_cvtsi128_si32(lohi) - 16 * 128;
      hi[u] = _mm_cvtsi128_si32(hihi) - 16 * 128;
    }
    std::memset(q + 32 * size_t(units), 0, size_t(padded - units) * 32);
    for (int u = units; u < padded; ++u) d[u] = 0.f, lo[u] = hi[u] = 0;
    out->q[r] = q;
    out->d[r] = d;
    out->lo[r] = lo;
    out->hi[r] = hi;
  }
}

FLYX_SIMD_INLINE __m256i times12(__m256i s) { return _mm256_add_epi32(_mm256_slli_epi32(s, 3), _mm256_slli_epi32(s, 2)); }

// The 16-weight sums of 8 groups from their 4-product lanes p[i] (group i: lanes 0..3 its first half, 4..7 its second):
// first halves in s0, second halves in s1, group order.
FLYX_SIMD_INLINE void half_sums(const __m256i* p, __m256i* s0, __m256i* s1) {
  const __m256i g0 = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]), _mm256_hadd_epi32(p[2], p[3]));
  const __m256i g1 = _mm256_hadd_epi32(_mm256_hadd_epi32(p[4], p[5]), _mm256_hadd_epi32(p[6], p[7]));
  *s0 = _mm256_permute2x128_si256(g0, g1, 0x20);
  *s1 = _mm256_permute2x128_si256(g0, g1, 0x31);
}

// ---- ggml file blocks ------------------------------------------------------------------------------------------------

// NVFP4 x Q8_0 in ggml's 16-lane order: lanes 0..7 (groups 0 and 1) in lo, 8..15 (groups 2 and 3) in hi.
template <class Dot>
float nvfp4_ggml(const uint8_t* row, const ColdQ8* in, int cols) {
  const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4)));
  const __m256i nibble = _mm256_set1_epi8(15);
  const float* half_e4 = half_e4m3();
  __m256 lo = _mm256_setzero_ps(), hi = _mm256_setzero_ps();
  for (int b = 0; b < cols / 64; ++b) {
    const uint8_t* s_ptr = row + size_t(b) * 36;
    const __m256i q = load256(s_ptr + 4);
    const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
    const __m256i a = _mm256_unpacklo_epi64(low, high), c = _mm256_unpackhi_epi64(low, high);
    const __m256i w01 = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x20));
    const __m256i w23 = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x31));
    const __m256i m01 = _mm256_abs_epi8(w01), m23 = _mm256_abs_epi8(w23);
    const __m256 s01 = _mm256_setr_m128(_mm_set1_ps(half_e4[s_ptr[0]]), _mm_set1_ps(half_e4[s_ptr[1]]));
    const __m256 s23 = _mm256_setr_m128(_mm_set1_ps(half_e4[s_ptr[2]]), _mm_set1_ps(half_e4[s_ptr[3]]));
    const ColdQ8* y = in + 2 * b;
    const __m256i p01 = Dot::sum4(m01, _mm256_sign_epi8(load256(y[0].q), w01));
    const __m256i p23 = Dot::sum4(m23, _mm256_sign_epi8(load256(y[1].q), w23));
    lo = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(y[0].d), s01), _mm256_cvtepi32_ps(p01), lo);
    hi = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_set1_ps(y[1].d), s23), _mm256_cvtepi32_ps(p23), hi);
  }
  return tree8(_mm256_add_ps(lo, hi));
}

// acc with one Q8_0 block's eight lanes added.
template <class Dot>
FLYX_SIMD_INLINE __m256 q8_0_block(const uint8_t* block, const ColdQ8& y, const float* half, __m256 acc) {
  uint16_t bits;
  std::memcpy(&bits, block, 2);
  const float dw = half[bits];
  const __m256i w = load256(block + 2);
  const __m256i magnitude = _mm256_abs_epi8(w);  // -128 reads as 128 unsigned: exact
  const __m256i sum = Dot::sum4(magnitude, _mm256_sign_epi8(load256(y.q), w));
  return _mm256_fmadd_ps(_mm256_set1_ps(dw * y.d), _mm256_cvtepi32_ps(sum), acc);
}

// Q8_0 x Q8_0 in ggml's 8-lane order.
template <class Dot>
float q8_0_ggml(const uint8_t* row, const ColdQ8* in, int cols) {
  const float* half = cold_half_values();
  __m256 acc = _mm256_setzero_ps();
  for (int b = 0; b < cols / 32; ++b) acc = q8_0_block<Dot>(row + size_t(b) * 34, in[b], half, acc);
  return tree8(acc);
}

// ---- split planes: the GPU's 32 streams (group u into stream u % 32), 8 groups a step into accumulator A -------------

// One step of NVFP4 split planes: groups u..u+7 (four 64-weight blocks) into streams 8A..8A+7 of every row.  The codes
// are read as code + 12 (unsigned for vpmaddubsw / vpdpbusd); 12 x each half's input sum comes off the integer sums.
template <int M, class Dot, int A>
FLYX_SIMD_INLINE void nvfp4_split_step(const uint8_t* codes, const uint8_t* scales, const Packed& in, int u, int units,
                                       __m256i table, __m256 (*acc)[4]) {
  const __m256i nibble = _mm256_set1_epi8(15);
  const bool whole = u + 8 <= units;
  __m256i w[8];
  for (int b = 0; b < 4; ++b) {
    if (!whole && u + 2 * b >= units) {
      w[2 * b] = w[2 * b + 1] = _mm256_setzero_si256();
      continue;
    }
    // A block's 32 code bytes: group 2b's 16 then group 2b + 1's, each byte two consecutive weights (low nibble first).
    const __m256i q = load256(codes + 16 * size_t(u + 2 * b));
    const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
    const __m256i a = _mm256_unpacklo_epi8(low, high), c = _mm256_unpackhi_epi8(low, high);
    w[2 * b] = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x20));
    w[2 * b + 1] = _mm256_shuffle_epi8(table, _mm256_permute2x128_si256(a, c, 0x31));
  }
  __m128i bytes;  // the 8 groups' two scale bytes each
  if (whole) {
    bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(scales + 2 * size_t(u)));
  } else {
    alignas(16) uint8_t tail[16] = {};
    std::memcpy(tail, scales + 2 * size_t(u), size_t(units - u) * 2);
    bytes = _mm_load_si128(reinterpret_cast<const __m128i*>(tail));
  }
  const __m128i even = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
  const __m128i odd = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1);
  const __m256 f0 = e4m3_half_gpu(_mm256_cvtepu8_epi32(_mm_shuffle_epi8(bytes, even)));
  const __m256 f1 = e4m3_half_gpu(_mm256_cvtepu8_epi32(_mm_shuffle_epi8(bytes, odd)));
  for (int r = 0; r < M; ++r) {
    const int8_t* y = in.q[r] + 32 * size_t(u);
    __m256i p[8];
    for (int i = 0; i < 8; ++i) p[i] = Dot::sum4(w[i], load256(y + 32 * i));
    __m256i s0, s1;
    half_sums(p, &s0, &s1);
    s0 = _mm256_sub_epi32(s0, times12(load256(in.lo[r] + u)));
    s1 = _mm256_sub_epi32(s1, times12(load256(in.hi[r] + u)));
    const __m256 d = _mm256_loadu_ps(in.d[r] + u);
    acc[r][A] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_mul_ps(d, f0), acc[r][A]);
    acc[r][A] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_mul_ps(d, f1), acc[r][A]);
  }
}

template <int M, class Dot>
void nvfp4_split(const uint8_t* codes, const uint8_t* scales, const Packed& in, int cols, float* out) {
  const __m256i table = _mm256_add_epi8(
      _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4))),
      _mm256_set1_epi8(12));
  __m256 acc[M][4];
  for (int r = 0; r < M; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = _mm256_setzero_ps();
  const int units = cols / 32;
  int u = 0;
  for (; u + 32 <= units; u += 32) {
    nvfp4_split_step<M, Dot, 0>(codes, scales, in, u, units, table, acc);
    nvfp4_split_step<M, Dot, 1>(codes, scales, in, u + 8, units, table, acc);
    nvfp4_split_step<M, Dot, 2>(codes, scales, in, u + 16, units, table, acc);
    nvfp4_split_step<M, Dot, 3>(codes, scales, in, u + 24, units, table, acc);
  }
  if (u < units) nvfp4_split_step<M, Dot, 0>(codes, scales, in, u, units, table, acc);
  if (u + 8 < units) nvfp4_split_step<M, Dot, 1>(codes, scales, in, u + 8, units, table, acc);
  if (u + 16 < units) nvfp4_split_step<M, Dot, 2>(codes, scales, in, u + 16, units, table, acc);
  if (u + 24 < units) nvfp4_split_step<M, Dot, 3>(codes, scales, in, u + 24, units, table, acc);
  for (int r = 0; r < M; ++r) out[r] = tree32_warp(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
}

// One step of Q8_0 split planes: groups u..u+7 into streams 8A..8A+7.  With 32-bit products (VNNI) the codes are read
// as code + 128 and 128 x each group's input sum comes off; otherwise their sign moves to the input (vpsignb).
template <int M, class Dot, int A>
FLYX_SIMD_INLINE void q8_0_split_step(const uint8_t* codes, const uint8_t* scales, const Packed& in, int u, int units,
                                      __m256 (*acc)[4]) {
  const bool whole = u + 8 <= units;
  __m256i w[8], m[8];
  for (int i = 0; i < 8; ++i) {
    w[i] = whole || u + i < units ? load256(codes + 32 * size_t(u + i)) : _mm256_setzero_si256();
    m[i] = Dot::kInt32 ? _mm256_xor_si256(w[i], _mm256_set1_epi8(char(0x80))) : _mm256_abs_epi8(w[i]);
  }
  __m128i bits;  // the 8 groups' binary16 scales
  if (whole) {
    bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(scales + 2 * size_t(u)));
  } else {
    alignas(16) uint8_t tail[16] = {};
    std::memcpy(tail, scales + 2 * size_t(u), size_t(units - u) * 2);
    bits = _mm_load_si128(reinterpret_cast<const __m128i*>(tail));
  }
  const __m256 dw = _mm256_cvtph_ps(bits);
  for (int r = 0; r < M; ++r) {
    const int8_t* y = in.q[r] + 32 * size_t(u);
    __m256i p[8];
    for (int i = 0; i < 8; ++i) {
      const __m256i v = load256(y + 32 * i);
      p[i] = Dot::sum4(m[i], Dot::kInt32 ? v : _mm256_sign_epi8(v, w[i]));
    }
    __m256i s0, s1;
    half_sums(p, &s0, &s1);
    __m256i s = _mm256_add_epi32(s0, s1);
    if constexpr (Dot::kInt32)
      s = _mm256_sub_epi32(s, _mm256_slli_epi32(_mm256_add_epi32(load256(in.lo[r] + u), load256(in.hi[r] + u)), 7));
    const __m256 d = _mm256_loadu_ps(in.d[r] + u);
    acc[r][A] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_mul_ps(d, dw), acc[r][A]);
  }
}

template <int M, class Dot>
void q8_0_split(const uint8_t* codes, const uint8_t* scales, const Packed& in, int cols, float* out) {
  __m256 acc[M][4];
  for (int r = 0; r < M; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = _mm256_setzero_ps();
  const int units = cols / 32;
  int u = 0;
  for (; u + 32 <= units; u += 32) {
    q8_0_split_step<M, Dot, 0>(codes, scales, in, u, units, acc);
    q8_0_split_step<M, Dot, 1>(codes, scales, in, u + 8, units, acc);
    q8_0_split_step<M, Dot, 2>(codes, scales, in, u + 16, units, acc);
    q8_0_split_step<M, Dot, 3>(codes, scales, in, u + 24, units, acc);
  }
  if (u < units) q8_0_split_step<M, Dot, 0>(codes, scales, in, u, units, acc);
  if (u + 8 < units) q8_0_split_step<M, Dot, 1>(codes, scales, in, u + 8, units, acc);
  if (u + 16 < units) q8_0_split_step<M, Dot, 2>(codes, scales, in, u + 16, units, acc);
  if (u + 24 < units) q8_0_split_step<M, Dot, 3>(codes, scales, in, u + 24, units, acc);
  for (int r = 0; r < M; ++r) out[r] = tree32_warp(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
}

// One step of MXFP4 split planes: groups u..u+7 (16 code bytes each: the low nibbles its first 16 weights, the high
// ones its last 16) into streams 8A..8A+7, codes read as code + 12, one bfloat16 scale a group.
template <int M, class Dot, int A>
FLYX_SIMD_INLINE void mxfp4_split_step(const uint8_t* codes, const uint8_t* scales, const Packed& in, int u, int units,
                                       __m256i table, __m256 (*acc)[4]) {
  const __m256i nibble = _mm256_set1_epi8(15), high = _mm256_setr_epi64x(0, 0, 4, 4);
  const bool whole = u + 8 <= units;
  __m256i w[8];
  for (int i = 0; i < 8; ++i) {
    if (!whole && u + i >= units) {
      w[i] = _mm256_setzero_si256();
      continue;
    }
    const __m256i q = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + 16 * size_t(u + i))));
    w[i] = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srlv_epi64(q, high), nibble));
  }
  __m128i bits;  // the 8 groups' scales
  if (whole) {
    bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(scales + 2 * size_t(u)));
  } else {
    alignas(16) uint8_t tail[16] = {};
    std::memcpy(tail, scales + 2 * size_t(u), size_t(units - u) * 2);
    bits = _mm_load_si128(reinterpret_cast<const __m128i*>(tail));
  }
  const __m256 dw = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
  for (int r = 0; r < M; ++r) {
    const int8_t* y = in.q[r] + 32 * size_t(u);
    __m256i p[8];
    for (int i = 0; i < 8; ++i) p[i] = Dot::sum4(w[i], load256(y + 32 * i));
    __m256i s0, s1;
    half_sums(p, &s0, &s1);
    const __m256i offset = times12(_mm256_add_epi32(load256(in.lo[r] + u), load256(in.hi[r] + u)));
    const __m256i s = _mm256_sub_epi32(_mm256_add_epi32(s0, s1), offset);
    const __m256 d = _mm256_loadu_ps(in.d[r] + u);
    acc[r][A] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_mul_ps(d, dw), acc[r][A]);
  }
}

template <int M, class Dot>
void mxfp4_split(const uint8_t* codes, const uint8_t* scales, const Packed& in, int cols, float* out) {
  const __m256i table = _mm256_add_epi8(
      _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4))),
      _mm256_set1_epi8(12));
  __m256 acc[M][4];
  for (int r = 0; r < M; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = _mm256_setzero_ps();
  const int units = cols / 32;
  int u = 0;
  for (; u + 32 <= units; u += 32) {
    mxfp4_split_step<M, Dot, 0>(codes, scales, in, u, units, table, acc);
    mxfp4_split_step<M, Dot, 1>(codes, scales, in, u + 8, units, table, acc);
    mxfp4_split_step<M, Dot, 2>(codes, scales, in, u + 16, units, table, acc);
    mxfp4_split_step<M, Dot, 3>(codes, scales, in, u + 24, units, table, acc);
  }
  if (u < units) mxfp4_split_step<M, Dot, 0>(codes, scales, in, u, units, table, acc);
  if (u + 8 < units) mxfp4_split_step<M, Dot, 1>(codes, scales, in, u + 8, units, table, acc);
  if (u + 16 < units) mxfp4_split_step<M, Dot, 2>(codes, scales, in, u + 16, units, table, acc);
  if (u + 24 < units) mxfp4_split_step<M, Dot, 3>(codes, scales, in, u + 24, units, table, acc);
  for (int r = 0; r < M; ++r) out[r] = tree32_warp(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
}

// One nonnegative Q8 row (the usual case after squared ReLU) can be the unsigned operand. Keep the E2M1 values
// signed, with no offset to remove. A 128-bit lane holds one group's low or high nibbles, two groups per load.
template <class Dot, bool Dense>
FLYX_SIMD_INLINE __m256i mxfp4_pair_sums(const uint8_t* codes, const uint8_t* q, unsigned live, __m256i table) {
  const __m256i mask = _mm256_set1_epi8(15);
  __m256i p[4];
  for (int i = 0; i < 4; ++i) {
    if (!Dense && !(live & (1u << i))) {
      p[i] = _mm256_setzero_si256();
      continue;
    }
    const __m256i w = load256(codes + 32 * i);
    const __m256i lo = _mm256_shuffle_epi8(table, _mm256_and_si256(w, mask));
    const __m256i hi = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(w, 4), mask));
    const __m256i x = load256(q + 64 * i), y = load256(q + 64 * i + 32);
    if constexpr (Dot::kInt32) {
      p[i] = _mm256_add_epi32(Dot::sum4(x, lo), Dot::sum4(y, hi));
    } else {
      // Four products per int16, at most 4 * 127 * 12 in magnitude.
      const __m256i s = _mm256_add_epi16(_mm256_maddubs_epi16(x, lo), _mm256_maddubs_epi16(y, hi));
      p[i] = _mm256_madd_epi16(s, _mm256_set1_epi16(1));
    }
  }
  const __m256i sums = _mm256_hadd_epi32(_mm256_hadd_epi32(p[0], p[1]), _mm256_hadd_epi32(p[2], p[3]));
  return _mm256_permutevar8x32_epi32(sums, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

template <class Dot>
bool mxfp4_nonnegative(const uint8_t* codes, size_t code_stride, const uint8_t* scales, size_t scale_stride,
                       int count, const ColdQ8* x, int cols, uint8_t* buffer, float gain, float* out) {
  // Eight groups at a time. The packed row's two sum arrays are unused here, leaving room for the live pair masks.
  const int units = cols / 32;
  auto* d = reinterpret_cast<float*>(buffer + size_t(units) * 32);
  auto* live = reinterpret_cast<uint8_t*>(d + units);
  for (int u = 0; u < units; u += 8) {
    unsigned bits = 0;
    for (int i = 0; i < 4; ++i) {
      const int g = u + 2 * i;
      const __m256i a = load256(x[g].q), b = load256(x[g + 1].q), both = _mm256_or_si256(a, b);
      if (_mm256_movemask_epi8(both)) return false;
      d[g] = x[g].d;
      d[g + 1] = x[g + 1].d;
      if (_mm256_testz_si256(both, both)) continue;
      bits |= 1u << i;
      auto* pair = reinterpret_cast<__m256i*>(buffer + size_t(g) * 32);
      _mm256_storeu_si256(pair, _mm256_permute2x128_si256(a, b, 0x20));
      _mm256_storeu_si256(pair + 1, _mm256_permute2x128_si256(a, b, 0x31));
    }
    live[u / 8] = uint8_t(bits);
  }
  const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4)));
  for (int c = 0; c < count; ++c) {
    const uint8_t* row = codes + size_t(c) * code_stride;
    const uint8_t* scale = scales + size_t(c) * scale_stride;
    __m256 acc[4]{};
    for (int u = 0; u < units; u += 8) {
      const uint8_t* w = row + size_t(u) * 16;
      const uint8_t* q = buffer + size_t(u) * 32;
      const unsigned bits = live[u / 8];
      const __m256i s = bits == 15 ? mxfp4_pair_sums<Dot, true>(w, q, bits, table)
                                   : mxfp4_pair_sums<Dot, false>(w, q, bits, table);
      // Only skip the integer dot. Even a zero sum needs the original scale multiplication and FMA (0 * inf).
      const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(scale + size_t(u) * 2));
      const __m256 dw = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
      __m256& a = acc[(u / 8) & 3];
      a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_mul_ps(_mm256_loadu_ps(d + u), dw), a);
    }
    out[c] = gain * tree32_warp(acc[0], acc[1], acc[2], acc[3]);
  }
  return true;
}

// ---- the experts' activations (situ_exact.h) ------------------------------------------------------------------------
// Eight values at a time through situ_exact.h's operations in its order, every branch computed and each value's own
// taken: the scalar form's bits.

FLYX_SIMD_INLINE __m256 all(float c) { return _mm256_set1_ps(c); }
FLYX_SIMD_INLINE __m256 power_of_two(__m256i k) {
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23));
}
FLYX_SIMD_INLINE __m256 nearest_log2(__m256 x) {
  return _mm256_round_ps(_mm256_mul_ps(x, all(situ_exact::kLog2e)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
// x less k ln2.
FLYX_SIMD_INLINE __m256 reduced(__m256 x, __m256 k) {
  return _mm256_fnmadd_ps(k, all(situ_exact::kLn2Lo), _mm256_fnmadd_ps(k, all(situ_exact::kLn2Hi), x));
}
FLYX_SIMD_INLINE __m256 expm1_small(__m256 r) {
  namespace se = situ_exact;
  __m256 p = all(se::kInvFact9);
  for (const float c : {se::kInvFact8, se::kInvFact7, se::kInvFact6, se::kInvFact5, se::kInvFact4, se::kInvFact3, 0.5f,
                        1.f})
    p = _mm256_fmadd_ps(p, r, all(c));
  return _mm256_mul_ps(p, r);
}

// situ_exact::exp.  2^k in two halves whatever k is: only the second product rounds, and only a subnormal result.
FLYX_SIMD_INLINE __m256 exp_of(__m256 x) {
  const __m256 kf = nearest_log2(x), p = _mm256_add_ps(all(1.f), expm1_small(reduced(x, kf)));
  const __m256i k = _mm256_cvtps_epi32(kf), half = _mm256_srai_epi32(k, 1);
  __m256 y = _mm256_mul_ps(_mm256_mul_ps(p, power_of_two(half)), power_of_two(_mm256_sub_epi32(k, half)));
  y = _mm256_blendv_ps(y, all(std::numeric_limits<float>::infinity()),
                       _mm256_cmp_ps(x, all(situ_exact::kExpHighest), _CMP_GT_OQ));
  y = _mm256_andnot_ps(_mm256_cmp_ps(x, all(situ_exact::kExpLowest), _CMP_LT_OQ), y);
  return _mm256_blendv_ps(y, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
}
FLYX_SIMD_INLINE __m256 one_plus_exp_minus(__m256 x) {
  return _mm256_add_ps(all(1.f), exp_of(_mm256_xor_ps(x, all(-0.f))));
}

// situ_exact::tanh of values of 0 or above (a NaN stays one).  2 a below ln2 / 2 goes through the series as it is,
// without exp's reduction and scaling.
FLYX_SIMD_INLINE __m256 tanh_positive(__m256 a) {
  namespace se = situ_exact;
  const __m256 x = _mm256_add_ps(a, a), one = all(1.f), k = nearest_log2(x);
  const __m256 small = _mm256_cmp_ps(x, all(se::kHalfLn2), _CMP_LT_OQ);
  const __m256 p = expm1_small(_mm256_blendv_ps(reduced(x, k), x, small));
  // 2^k: k is 0 .. 26 below kTanhOne, and no value above it takes the result.
  const __m256 wide =
      _mm256_sub_ps(_mm256_mul_ps(_mm256_add_ps(one, p), power_of_two(_mm256_cvtps_epi32(k))), one);
  const __m256 e = _mm256_blendv_ps(wide, p, small);
  __m256 t = _mm256_div_ps(e, _mm256_add_ps(e, all(2.f)));
  t = _mm256_blendv_ps(t, a, _mm256_cmp_ps(a, all(se::kTanhLinear), _CMP_LT_OQ));
  return _mm256_blendv_ps(t, one, _mm256_cmp_ps(a, all(se::kTanhOne), _CMP_GE_OQ));
}
FLYX_SIMD_INLINE __m256 tanh_of(__m256 z) {
  const __m256 sign = _mm256_and_ps(z, all(-0.f));
  return _mm256_or_ps(tanh_positive(_mm256_xor_ps(z, sign)), sign);
}

void situ_values(const float* gate, const float* up, int n, float beta, float linear_beta, float* out) {
  const __m256 b = all(beta), lb = all(linear_beta);
  for (int i = 0; i < n; i += 8) {
    const __m256 g = _mm256_loadu_ps(gate + i);
    __m256 u = _mm256_loadu_ps(up + i), act;
    if (beta > 0.f) {
      const __m256 bent = _mm256_mul_ps(b, tanh_of(_mm256_div_ps(g, b)));
      act = _mm256_mul_ps(bent, _mm256_div_ps(all(1.f), one_plus_exp_minus(g)));
      if (linear_beta > 0.f) u = _mm256_mul_ps(lb, tanh_of(_mm256_div_ps(u, lb)));
    } else {
      __m256 z2 = g;
      if (beta < 0.f) {
        const __m256 square = _mm256_mul_ps(_mm256_mul_ps(all(situ_exact::kGeluCube), g), g);
        z2 = _mm256_mul_ps(all(situ_exact::kGeluScale), _mm256_fmadd_ps(square, g, g));
      }
      act = _mm256_div_ps(g, one_plus_exp_minus(z2));
    }
    _mm256_storeu_ps(out + i, _mm256_mul_ps(act, u));
  }
}

bool relu2_rows(const float* v, int n, float limit, float* out) {
  const __m256 zero = _mm256_setzero_ps(), inf = _mm256_castsi256_ps(_mm256_set1_epi32(0x7f800000));
  __m256 bad = zero;
  if (limit > 0.f) {
    const __m256 lim = _mm256_set1_ps(limit);
    for (int i = 0; i < n; i += 8) {
      const __m256 y = _mm256_loadu_ps(v + i), off = _mm256_cmp_ps(y, zero, _CMP_LE_OQ);
      const __m256 t = _mm256_mul_ps(lim, tanh_positive(_mm256_div_ps(y, lim)));
      const __m256 r = _mm256_andnot_ps(off, _mm256_mul_ps(t, t));
      _mm256_storeu_ps(out + i, r);
      bad = _mm256_or_ps(bad, _mm256_cmp_ps(r, inf, _CMP_NLT_UQ));
    }
  } else {
    for (int i = 0; i < n; i += 8) {
      const __m256 y = _mm256_loadu_ps(v + i);
      const __m256 r = _mm256_andnot_ps(_mm256_cmp_ps(y, zero, _CMP_LT_OQ), _mm256_mul_ps(y, y));
      _mm256_storeu_ps(out + i, r);
      bad = _mm256_or_ps(bad, _mm256_cmp_ps(r, inf, _CMP_NLT_UQ));
    }
  }
  return _mm256_movemask_ps(bad) == 0;
}

// ---- one instruction set's tables ------------------------------------------------------------------------------------

template <class Dot, size_t... I>
constexpr SplitTiles nvfp4_split_tiles(std::index_sequence<I...>) {
  return {&nvfp4_split<int(I) + 1, Dot>...};
}
template <class Dot, size_t... I>
constexpr SplitTiles q8_0_split_tiles(std::index_sequence<I...>) {
  return {&q8_0_split<int(I) + 1, Dot>...};
}

template <class Dot, size_t... I>
constexpr SplitTiles mxfp4_split_tiles(std::index_sequence<I...>) {
  return {&mxfp4_split<int(I) + 1, Dot>...};
}

template <class Dot>
const Q8Set* avx2_set() {
  static constexpr SplitTiles nv_split = nvfp4_split_tiles<Dot>(std::make_index_sequence<kMaxTile>());
  static constexpr SplitTiles q8_split = q8_0_split_tiles<Dot>(std::make_index_sequence<kMaxTile>());
  static constexpr SplitTiles mx_split = mxfp4_split_tiles<Dot>(std::make_index_sequence<kMaxTile>());
  static constexpr Q8Set set{&nvfp4_ggml<Dot>, &q8_0_ggml<Dot>, &nv_split, &q8_split, &mx_split, &pack_rows,
                             &situ_values, &relu2_rows, &mxfp4_nonnegative<Dot>};
  return &set;
}

}  // namespace
}  // namespace flyx::cuda::cold_simd
