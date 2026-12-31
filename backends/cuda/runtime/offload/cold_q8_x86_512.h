// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The AVX-512 kernels of cold_q8.cpp's NVFP4, Q8_0 and MXFP4 dots, written once for their 4-product sum (Dot512:
// vpmaddubsw + vpmaddwd, or AVX-512 VNNI's vpdpbusd) and instantiated by cold_q8_avx512.cpp and cold_q8_avx512vnni.cpp.
// Included only by those files, built for AVX-512 F/BW/DQ/VL; internal linkage throughout (cold_simd.h says why).
// Every kernel gives each input row the bits of its scalar form in cold_q8.cpp.
#pragma once

#include "backends/cuda/runtime/offload/cold_q8_x86.h"

namespace flyx::cuda::cold_simd {
namespace {

struct MaddDot512 {
  static constexpr bool kInt32 = false;
  static FLYX_SIMD_INLINE __m512i sum4(__m512i u, __m512i s) {
    return _mm512_madd_epi16(_mm512_maddubs_epi16(u, s), _mm512_set1_epi16(1));
  }
};

FLYX_SIMD_INLINE __m512i load512(const void* p) { return _mm512_loadu_si512(p); }
FLYX_SIMD_INLINE __m512i pair512(const void* a, const void* b) {
  return _mm512_inserti64x4(_mm512_castsi256_si512(load256(a)), load256(b), 1);
}

// ggml's 16-lane reduction: (i, i + 8), then the 8-lane one.
FLYX_SIMD_INLINE float tree16(__m512 v) {
  return tree8(_mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v, 1)));
}

// 4 vectors' 128-bit chunks reduced across their lanes: chunk k of the result is (sum of a's chunk k, b's, c's, d's).
FLYX_SIMD_INLINE __m512i reduce4(__m512i a, __m512i b, __m512i c, __m512i d) {
  const __m512i ab = _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b));
  const __m512i cd = _mm512_add_epi32(_mm512_unpacklo_epi32(c, d), _mm512_unpackhi_epi32(c, d));
  return _mm512_add_epi32(_mm512_unpacklo_epi64(ab, cd), _mm512_unpackhi_epi64(ab, cd));
}

// ---- ggml file blocks ------------------------------------------------------------------------------------------------

// NVFP4 x Q8_0: the four groups' 16 bytes each in one register, group g in 128-bit lane g: ggml's 16-lane order itself.
template <class Dot>
float nvfp4_ggml512(const uint8_t* row, const ColdQ8* in, int cols) {
  const __m512i table = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4)));
  const __m512i lanes = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
  const __m512i zero = _mm512_setzero_si512();
  const __m256i nibble = _mm256_set1_epi8(15);
  const float* half_e4 = half_e4m3();
  __m512 acc = _mm512_setzero_ps();
  for (int b = 0; b < cols / 64; ++b) {
    const uint8_t* s_ptr = row + size_t(b) * 36;
    const __m256i q = load256(s_ptr + 4);
    const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
    const __m256i a = _mm256_unpacklo_epi64(low, high), c = _mm256_unpackhi_epi64(low, high);
    const __m512i codes = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_permute2x128_si256(a, c, 0x20)),
                                             _mm256_permute2x128_si256(a, c, 0x31), 1);
    const __m512i w = _mm512_shuffle_epi8(table, codes);
    const __m512i magnitude = _mm512_abs_epi8(w);
    const __mmask64 negative = _mm512_movepi8_mask(w);
    const __m128 s4 = _mm_setr_ps(half_e4[s_ptr[0]], half_e4[s_ptr[1]], half_e4[s_ptr[2]], half_e4[s_ptr[3]]);
    const __m512 scales = _mm512_permutexvar_ps(lanes, _mm512_castps128_ps512(s4));
    const ColdQ8* y = in + 2 * b;
    const __m512i v = pair512(y[0].q, y[1].q);
    const __m512i sum = Dot::sum4(magnitude, _mm512_mask_sub_epi8(v, negative, zero, v));
    const __m512 d = _mm512_insertf32x8(_mm512_set1_ps(y[0].d), _mm256_set1_ps(y[1].d), 1);
    acc = _mm512_fmadd_ps(_mm512_mul_ps(d, scales), _mm512_cvtepi32_ps(sum), acc);
  }
  return tree16(acc);
}

// Q8_0 x Q8_0: two blocks a 512-bit product; each block's eight lanes then add into the one 8-lane sum in block order.
template <class Dot>
float q8_0_ggml512(const uint8_t* row, const ColdQ8* in, int cols) {
  const float* half = cold_half_values();
  const __m512i zero = _mm512_setzero_si512();
  __m256 acc = _mm256_setzero_ps();
  const int blocks = cols / 32;
  int b = 0;
  for (; b + 2 <= blocks; b += 2) {
    const uint8_t* s0 = row + size_t(b) * 34;
    const uint8_t* s1 = s0 + 34;
    uint16_t d0, d1;
    std::memcpy(&d0, s0, 2);
    std::memcpy(&d1, s1, 2);
    const float w0 = half[d0], w1 = half[d1];
    const __m512i w = pair512(s0 + 2, s1 + 2);
    const __m512i magnitude = _mm512_abs_epi8(w);  // -128 reads as 128 unsigned: exact
    const __mmask64 negative = _mm512_movepi8_mask(w);
    const ColdQ8* y = in + b;
    const __m512i v = pair512(y[0].q, y[1].q);
    const __m512 f = _mm512_cvtepi32_ps(Dot::sum4(magnitude, _mm512_mask_sub_epi8(v, negative, zero, v)));
    acc = _mm256_fmadd_ps(_mm256_set1_ps(w0 * y[0].d), _mm512_castps512_ps256(f), acc);
    acc = _mm256_fmadd_ps(_mm256_set1_ps(w1 * y[1].d), _mm512_extractf32x8_ps(f, 1), acc);
  }
  if (b < blocks) acc = q8_0_block<MaddDot>(row + size_t(b) * 34, in[b], half, acc);
  return tree8(acc);
}

// ---- split planes: the GPU's 32 streams, 16 groups a step into streams 16A..16A+15 (accumulator A) -------------------

// The group order of a step's sums from reduce4's chunks: groups 0, 2, 4, 6 then 1, 3, 5, 7 of each half of the step.
FLYX_SIMD_INLINE __m512i first_chunks() {
  return _mm512_setr_epi32(0, 8, 1, 9, 2, 10, 3, 11, 16, 24, 17, 25, 18, 26, 19, 27);
}
FLYX_SIMD_INLINE __m512i second_chunks() {
  return _mm512_setr_epi32(4, 12, 5, 13, 6, 14, 7, 15, 20, 28, 21, 29, 22, 30, 23, 31);
}

FLYX_SIMD_INLINE __m512 e4m3_half_gpu512(__m512i b) {
  const __m512i mag = _mm512_and_si512(b, _mm512_set1_epi32(127));
  const __m512i normal = _mm512_add_epi32(_mm512_slli_epi32(mag, 20), _mm512_set1_epi32(119 << 23));
  const __m512i small = _mm512_castps_si512(_mm512_mul_ps(_mm512_cvtepi32_ps(mag), _mm512_set1_ps(0.0009765625f)));
  const __m512i bits = _mm512_mask_blend_epi32(_mm512_cmpgt_epi32_mask(mag, _mm512_set1_epi32(7)), small, normal);
  return _mm512_castsi512_ps(_mm512_or_si512(bits, _mm512_slli_epi32(_mm512_and_si512(b, _mm512_set1_epi32(128)), 24)));
}

FLYX_SIMD_INLINE __m512i times12_512(__m512i s) {
  return _mm512_add_epi32(_mm512_slli_epi32(s, 3), _mm512_slli_epi32(s, 2));
}

// The scale bytes of groups u.. (2 a group), up to 16 groups, without reading past the row's last.
FLYX_SIMD_INLINE __m256i scale_bytes(const uint8_t* scales, int u, int units) {
  const int n = units - u;
  if (n >= 16) return load256(scales + 2 * size_t(u));
  return _mm256_maskz_loadu_epi8(__mmask32((1ull << (2 * n)) - 1), scales + 2 * size_t(u));
}

// One step of NVFP4 split planes: groups u..u+15 (eight 64-weight blocks, two groups a register), codes read as
// code + 12.
template <int M, class Dot, int A>
FLYX_SIMD_INLINE void nvfp4_split_step512(const uint8_t* codes, const uint8_t* scales, const Packed& in, int u,
                                          int units, __m512i table, __m512 (*acc)[2]) {
  const __m256i nibble = _mm256_set1_epi8(15);
  const bool whole = u + 16 <= units;
  __m512i w[8];
  for (int i = 0; i < 8; ++i) {
    if (!whole && u + 2 * i >= units) {
      w[i] = _mm512_setzero_si512();
      continue;
    }
    const __m256i q = load256(codes + 16 * size_t(u + 2 * i));
    const __m256i low = _mm256_and_si256(q, nibble), high = _mm256_and_si256(_mm256_srli_epi16(q, 4), nibble);
    const __m256i a = _mm256_unpacklo_epi8(low, high), c = _mm256_unpackhi_epi8(low, high);
    w[i] = _mm512_shuffle_epi8(table, _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_permute2x128_si256(a, c, 0x20)),
                                                         _mm256_permute2x128_si256(a, c, 0x31), 1));
  }
  const __m256i bytes = scale_bytes(scales, u, units);
  const __m512 f0 = e4m3_half_gpu512(_mm512_cvtepu8_epi32(_mm256_cvtepi16_epi8(_mm256_and_si256(bytes, _mm256_set1_epi16(255)))));
  const __m512 f1 = e4m3_half_gpu512(_mm512_cvtepu8_epi32(_mm256_cvtepi16_epi8(_mm256_srli_epi16(bytes, 8))));
  const __m512i first = first_chunks(), second = second_chunks();
  for (int r = 0; r < M; ++r) {
    const int8_t* y = in.q[r] + 32 * size_t(u);
    __m512i z[8];
    for (int i = 0; i < 8; ++i) z[i] = Dot::sum4(w[i], load512(y + 64 * i));
    const __m512i a = reduce4(z[0], z[1], z[2], z[3]), b = reduce4(z[4], z[5], z[6], z[7]);
    const __m512i s0 = _mm512_sub_epi32(_mm512_permutex2var_epi32(a, first, b), times12_512(load512(in.lo[r] + u)));
    const __m512i s1 = _mm512_sub_epi32(_mm512_permutex2var_epi32(a, second, b), times12_512(load512(in.hi[r] + u)));
    const __m512 d = _mm512_loadu_ps(in.d[r] + u);
    acc[r][A] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s0), _mm512_mul_ps(d, f0), acc[r][A]);
    acc[r][A] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s1), _mm512_mul_ps(d, f1), acc[r][A]);
  }
}

FLYX_SIMD_INLINE float tree32_warp512(__m512 lo, __m512 hi) {
  return tree32_warp(_mm512_castps512_ps256(lo), _mm512_extractf32x8_ps(lo, 1), _mm512_castps512_ps256(hi),
                     _mm512_extractf32x8_ps(hi, 1));
}

template <int M, class Dot>
void nvfp4_split512(const uint8_t* codes, const uint8_t* scales, const Packed& in, int cols, float* out) {
  const __m512i table = _mm512_add_epi8(
      _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4))), _mm512_set1_epi8(12));
  __m512 acc[M][2];
  for (int r = 0; r < M; ++r) acc[r][0] = acc[r][1] = _mm512_setzero_ps();
  const int units = cols / 32;
  int u = 0;
  for (; u + 32 <= units; u += 32) {
    nvfp4_split_step512<M, Dot, 0>(codes, scales, in, u, units, table, acc);
    nvfp4_split_step512<M, Dot, 1>(codes, scales, in, u + 16, units, table, acc);
  }
  if (u < units) nvfp4_split_step512<M, Dot, 0>(codes, scales, in, u, units, table, acc);
  if (u + 16 < units) nvfp4_split_step512<M, Dot, 1>(codes, scales, in, u + 16, units, table, acc);
  for (int r = 0; r < M; ++r) out[r] = tree32_warp512(acc[r][0], acc[r][1]);
}

// One step of Q8_0 split planes: groups u..u+15, two a register.  With 32-bit products (VNNI) the codes are read as
// code + 128 and 128 x each group's input sum comes off; otherwise their sign moves to the input.
template <int M, class Dot, int A>
FLYX_SIMD_INLINE void q8_0_split_step512(const uint8_t* codes, const uint8_t* scales, const Packed& in, int u, int units,
                                         __m512 (*acc)[2]) {
  const bool whole = u + 16 <= units;
  const __m512i zero = _mm512_setzero_si512();
  __m512i w[8], m[8];
  __mmask64 negative[8];
  for (int i = 0; i < 8; ++i) {
    const int g = u + 2 * i;
    if (whole || g + 1 < units)
      w[i] = load512(codes + 32 * size_t(g));
    else if (g < units)
      w[i] = _mm512_zextsi256_si512(load256(codes + 32 * size_t(g)));
    else
      w[i] = zero;
    if constexpr (Dot::kInt32) {
      m[i] = _mm512_xor_si512(w[i], _mm512_set1_epi8(char(0x80)));
      negative[i] = 0;
    } else {
      m[i] = _mm512_abs_epi8(w[i]);
      negative[i] = _mm512_movepi8_mask(w[i]);
    }
  }
  const __m512 dw = _mm512_cvtph_ps(scale_bytes(scales, u, units));
  const __m512i first = first_chunks(), second = second_chunks();
  for (int r = 0; r < M; ++r) {
    const int8_t* y = in.q[r] + 32 * size_t(u);
    __m512i z[8];
    for (int i = 0; i < 8; ++i) {
      const __m512i v = load512(y + 64 * i);
      z[i] = Dot::sum4(m[i], Dot::kInt32 ? v : _mm512_mask_sub_epi8(v, negative[i], zero, v));
    }
    const __m512i a = reduce4(z[0], z[1], z[2], z[3]), b = reduce4(z[4], z[5], z[6], z[7]);
    __m512i s = _mm512_add_epi32(_mm512_permutex2var_epi32(a, first, b), _mm512_permutex2var_epi32(a, second, b));
    if constexpr (Dot::kInt32)
      s = _mm512_sub_epi32(s, _mm512_slli_epi32(_mm512_add_epi32(load512(in.lo[r] + u), load512(in.hi[r] + u)), 7));
    const __m512 d = _mm512_loadu_ps(in.d[r] + u);
    acc[r][A] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), _mm512_mul_ps(d, dw), acc[r][A]);
  }
}

template <int M, class Dot>
void q8_0_split512(const uint8_t* codes, const uint8_t* scales, const Packed& in, int cols, float* out) {
  __m512 acc[M][2];
  for (int r = 0; r < M; ++r) acc[r][0] = acc[r][1] = _mm512_setzero_ps();
  const int units = cols / 32;
  int u = 0;
  for (; u + 32 <= units; u += 32) {
    q8_0_split_step512<M, Dot, 0>(codes, scales, in, u, units, acc);
    q8_0_split_step512<M, Dot, 1>(codes, scales, in, u + 16, units, acc);
  }
  if (u < units) q8_0_split_step512<M, Dot, 0>(codes, scales, in, u, units, acc);
  if (u + 16 < units) q8_0_split_step512<M, Dot, 1>(codes, scales, in, u + 16, units, acc);
  for (int r = 0; r < M; ++r) out[r] = tree32_warp512(acc[r][0], acc[r][1]);
}

// One step of MXFP4 split planes: groups u..u+15, two a register, codes read as code + 12, one bfloat16 scale a group.
template <int M, class Dot, int A>
FLYX_SIMD_INLINE void mxfp4_split_step512(const uint8_t* codes, const uint8_t* scales, const Packed& in, int u,
                                          int units, __m512i table, __m512 (*acc)[2]) {
  // A group's 16 code bytes twice: the low nibbles are its first 16 weights, the high ones its last 16.
  const __m512i twice = _mm512_setr_epi64(0, 1, 0, 1, 2, 3, 2, 3), high = _mm512_setr_epi64(0, 0, 4, 4, 0, 0, 4, 4);
  const __m512i nibble = _mm512_set1_epi8(15);
  __m512i w[8];
  for (int i = 0; i < 8; ++i) {
    const int g = u + 2 * i;
    const uint8_t* at = codes + 16 * size_t(g);
    __m512i q;
    if (g + 1 < units)
      q = _mm512_castsi256_si512(load256(at));
    else if (g < units)
      q = _mm512_zextsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i*>(at)));
    else
      q = _mm512_setzero_si512();
    const __m512i both = _mm512_srlv_epi64(_mm512_permutexvar_epi64(twice, q), high);
    w[i] = _mm512_shuffle_epi8(table, _mm512_and_si512(both, nibble));
  }
  const __m512 dw =
      _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(scale_bytes(scales, u, units)), 16));
  const __m512i first = first_chunks(), second = second_chunks();
  for (int r = 0; r < M; ++r) {
    const int8_t* y = in.q[r] + 32 * size_t(u);
    __m512i z[8];
    for (int i = 0; i < 8; ++i) z[i] = Dot::sum4(w[i], load512(y + 64 * i));
    const __m512i a = reduce4(z[0], z[1], z[2], z[3]), b = reduce4(z[4], z[5], z[6], z[7]);
    const __m512i sum =
        _mm512_add_epi32(_mm512_permutex2var_epi32(a, first, b), _mm512_permutex2var_epi32(a, second, b));
    const __m512i s =
        _mm512_sub_epi32(sum, times12_512(_mm512_add_epi32(load512(in.lo[r] + u), load512(in.hi[r] + u))));
    const __m512 d = _mm512_loadu_ps(in.d[r] + u);
    acc[r][A] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), _mm512_mul_ps(d, dw), acc[r][A]);
  }
}

template <int M, class Dot>
void mxfp4_split512(const uint8_t* codes, const uint8_t* scales, const Packed& in, int cols, float* out) {
  const __m512i table = _mm512_add_epi8(
      _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kvalues_mxfp4))), _mm512_set1_epi8(12));
  __m512 acc[M][2];
  for (int r = 0; r < M; ++r) acc[r][0] = acc[r][1] = _mm512_setzero_ps();
  const int units = cols / 32;
  int u = 0;
  for (; u + 32 <= units; u += 32) {
    mxfp4_split_step512<M, Dot, 0>(codes, scales, in, u, units, table, acc);
    mxfp4_split_step512<M, Dot, 1>(codes, scales, in, u + 16, units, table, acc);
  }
  if (u < units) mxfp4_split_step512<M, Dot, 0>(codes, scales, in, u, units, table, acc);
  if (u + 16 < units) mxfp4_split_step512<M, Dot, 1>(codes, scales, in, u + 16, units, table, acc);
  for (int r = 0; r < M; ++r) out[r] = tree32_warp512(acc[r][0], acc[r][1]);
}

template <class Dot, size_t... I>
constexpr SplitTiles nvfp4_split512_tiles(std::index_sequence<I...>) {
  return {&nvfp4_split512<int(I) + 1, Dot>...};
}
template <class Dot, size_t... I>
constexpr SplitTiles q8_0_split512_tiles(std::index_sequence<I...>) {
  return {&q8_0_split512<int(I) + 1, Dot>...};
}

template <class Dot, size_t... I>
constexpr SplitTiles mxfp4_split512_tiles(std::index_sequence<I...>) {
  return {&mxfp4_split512<int(I) + 1, Dot>...};
}

template <class Dot>
const Q8Set* avx512_set() {
  static constexpr SplitTiles nv_split = nvfp4_split512_tiles<Dot>(std::make_index_sequence<kMaxTile>());
  static constexpr SplitTiles q8_split = q8_0_split512_tiles<Dot>(std::make_index_sequence<kMaxTile>());
  static constexpr SplitTiles mx_split = mxfp4_split512_tiles<Dot>(std::make_index_sequence<kMaxTile>());
  static constexpr Q8Set set{&nvfp4_ggml512<Dot>, &q8_0_ggml512<Dot>, &nv_split, &q8_split, &mx_split, &pack_rows,
                             &situ_values, &relu2_rows};
  return &set;
}

}  // namespace
}  // namespace flyx::cuda::cold_simd
