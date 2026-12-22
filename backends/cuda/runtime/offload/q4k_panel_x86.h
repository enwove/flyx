// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// AVX2 / AVX-VNNI kernels for Q4_K: 16-row panel GEMM/GEMV and raw rows.
// Included only by q4k_panel_avx2.cpp and q4k_panel_avxvnni.cpp; internal linkage throughout (q4k_panel_simd.h).
#pragma once

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

#include "backends/cuda/runtime/offload/q4k_panel_simd.h"
#include "ops/dtype/ggml.h"

#if defined(_MSC_VER) && !defined(__clang__)
#define FLYX_Q4K_INLINE __forceinline
#define FLYX_Q4K_NOINLINE __declspec(noinline)
#else
#define FLYX_Q4K_INLINE inline __attribute__((always_inline))
#define FLYX_Q4K_NOINLINE __attribute__((noinline))
#endif

namespace flyx::cuda::q4k_simd {
namespace {

// 4-product dot operator on 8 rows (one YMM register):
// - AVX2 (Madd256): unsigned [0..15] x signed [-127..127] pair products have |pair| <= 3810, so summing all 8
//   chunks of a 32-weight sub-block in int16 stays in [-30480, +30480] (never saturates int16!).  A single
//   vpmaddwd(..., 1) at sub-block end yields the exact int32 dot product for all 8 rows.
// - AVX-VNNI (Vnni256): vpdpbusd directly accumulates 4 unsigned x signed products into int32.
struct Madd256 {
  static constexpr bool kWideProducts = false;  // int16 pair sums: unsigned operands at most 15
  static FLYX_Q4K_INLINE __m256i step(__m256i acc, __m256i u, __m256i s) {
    return _mm256_add_epi16(acc, _mm256_maddubs_epi16(u, s));
  }
  static FLYX_Q4K_INLINE __m256i combine(__m256i a, __m256i b) { return _mm256_add_epi16(a, b); }
  static FLYX_Q4K_INLINE __m256i finish(__m256i acc) {
    return _mm256_madd_epi16(acc, _mm256_set1_epi16(1));
  }
};

FLYX_Q4K_INLINE __m256i load256(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }

FLYX_Q4K_INLINE __m256i bcast_i32_256(const void* p) { return _mm256_broadcastd_epi32(_mm_loadu_si32(p)); }

FLYX_Q4K_INLINE void store_rows8(__m256 v, float* dst, int valid) {
  if (valid >= 8) {
    _mm256_storeu_ps(dst, v);
  } else if (valid > 0) {
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, v);
    std::memcpy(dst, tmp, size_t(valid) * sizeof(float));
  }
}

// Explicit-register 4-chunk sub-block dot product on 8 rows (one YMM per active input row m = 0..M-1).
// Uses at most 12-13 YMM registers out of 16 across M = 1..8 (8 dot + mask0f + packed + lo/hi + a + Madd temp).
#define FLYX_Q4K256_CHUNK(C)                                                                     \
  do {                                                                                           \
    const __m256i packed = load256(qg + (C) * 64);                                               \
    const __m256i lo = _mm256_and_si256(packed, mask0f);                                         \
    if constexpr (M == 1) {                                                                      \
      d0 = Dot::step(d0, lo, bcast_i32_256(ax0 + (C) * 8));                                      \
      const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f);                 \
      d1 = Dot::step(d1, hi, bcast_i32_256(ax0 + (C) * 8 + 4));                                  \
    } else if constexpr (M == 2) {                                                               \
      d0 = Dot::step(d0, lo, bcast_i32_256(ax0 + (C) * 8));                                      \
      d1 = Dot::step(d1, lo, bcast_i32_256(ax1 + (C) * 8));                                      \
      const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f);                 \
      d2 = Dot::step(d2, hi, bcast_i32_256(ax0 + (C) * 8 + 4));                                  \
      d3 = Dot::step(d3, hi, bcast_i32_256(ax1 + (C) * 8 + 4));                                  \
    } else {                                                                                     \
      d0 = Dot::step(d0, lo, bcast_i32_256(ax0 + (C) * 8));                                      \
      if constexpr (M > 1) d1 = Dot::step(d1, lo, bcast_i32_256(ax1 + (C) * 8));                 \
      if constexpr (M > 2) d2 = Dot::step(d2, lo, bcast_i32_256(ax2 + (C) * 8));                 \
      if constexpr (M > 3) d3 = Dot::step(d3, lo, bcast_i32_256(ax3 + (C) * 8));                 \
      if constexpr (M > 4) d4 = Dot::step(d4, lo, bcast_i32_256(ax4 + (C) * 8));                 \
      if constexpr (M > 5) d5 = Dot::step(d5, lo, bcast_i32_256(ax5 + (C) * 8));                 \
      if constexpr (M > 6) d6 = Dot::step(d6, lo, bcast_i32_256(ax6 + (C) * 8));                 \
      if constexpr (M > 7) d7 = Dot::step(d7, lo, bcast_i32_256(ax7 + (C) * 8));                 \
      const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask0f);                 \
      d0 = Dot::step(d0, hi, bcast_i32_256(ax0 + (C) * 8 + 4));                                  \
      if constexpr (M > 1) d1 = Dot::step(d1, hi, bcast_i32_256(ax1 + (C) * 8 + 4));             \
      if constexpr (M > 2) d2 = Dot::step(d2, hi, bcast_i32_256(ax2 + (C) * 8 + 4));             \
      if constexpr (M > 3) d3 = Dot::step(d3, hi, bcast_i32_256(ax3 + (C) * 8 + 4));             \
      if constexpr (M > 4) d4 = Dot::step(d4, hi, bcast_i32_256(ax4 + (C) * 8 + 4));             \
      if constexpr (M > 5) d5 = Dot::step(d5, hi, bcast_i32_256(ax5 + (C) * 8 + 4));             \
      if constexpr (M > 6) d6 = Dot::step(d6, hi, bcast_i32_256(ax6 + (C) * 8 + 4));             \
      if constexpr (M > 7) d7 = Dot::step(d7, hi, bcast_i32_256(ax7 + (C) * 8 + 4));             \
    }                                                                                            \
  } while (0)

// CUDA-exact 32-stream FQ4_K panel kernel on AVX2 / AVX-VNNI: 0 ULP identical to CUDA k_round_blocks_q8.
template <int M, class Dot, int H>
FLYX_Q4K_INLINE void panel_cuda_sb_half_256(const Q4KPanelSB& sb, const Q8CudaSB* a0, const Q8CudaSB* a1,
                                            const Q8CudaSB* a2, const Q8CudaSB* a3, const Q8CudaSB* a4,
                                            const Q8CudaSB* a5, const Q8CudaSB* a6, const Q8CudaSB* a7, int s_base,
                                            float (*streams)[M][8]) {
  const __m256i mask0f = _mm256_set1_epi8(0x0F);
  const __m256 sign_bit = _mm256_set1_ps(-0.f);
  const __m256 d0_w = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb.d + H * 8)));
  const __m256 neg_d1_w =
      _mm256_xor_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb.dmin + H * 8))), sign_bit);

  for (int g = 0; g < 8; ++g) {
    const int8_t* ax0 = a0->q[g];
    const int8_t* ax1 = (M > 1) ? a1->q[g] : nullptr;
    const int8_t* ax2 = (M > 2) ? a2->q[g] : nullptr;
    const int8_t* ax3 = (M > 3) ? a3->q[g] : nullptr;
    const int8_t* ax4 = (M > 4) ? a4->q[g] : nullptr;
    const int8_t* ax5 = (M > 5) ? a5->q[g] : nullptr;
    const int8_t* ax6 = (M > 6) ? a6->q[g] : nullptr;
    const int8_t* ax7 = (M > 7) ? a7->q[g] : nullptr;
    const uint8_t* qg = sb.qs[g][0] + H * 32;

    __m256i d0 = _mm256_setzero_si256(), d1 = _mm256_setzero_si256();
    __m256i d2 = _mm256_setzero_si256(), d3 = _mm256_setzero_si256();
    __m256i d4 = _mm256_setzero_si256(), d5 = _mm256_setzero_si256();
    __m256i d6 = _mm256_setzero_si256(), d7 = _mm256_setzero_si256();

    FLYX_Q4K256_CHUNK(0);
    FLYX_Q4K256_CHUNK(1);
    FLYX_Q4K256_CHUNK(2);
    FLYX_Q4K256_CHUNK(3);

    if constexpr (M == 1) {
      d0 = Dot::combine(d0, d1);
    } else if constexpr (M == 2) {
      d0 = Dot::combine(d0, d2);
      d1 = Dot::combine(d1, d3);
    }

    const __m256 sc_f = _mm256_cvtepi32_ps(
        _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sb.scales[g] + H * 8))));
    const __m256 mn_f = _mm256_cvtepi32_ps(
        _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sb.mins[g] + H * 8))));
    const __m256 f_vec = _mm256_mul_ps(d0_w, sc_f);
    const __m256 m_vec = _mm256_mul_ps(neg_d1_w, mn_f);
    const int l = s_base + g;

#define FLYX_Q4K256_CU_ST(IDX, DV, AP)                                                     \
  do {                                                                                     \
    const __m256 d32_f = _mm256_cvtepi32_ps(Dot::finish(DV));                              \
    const __m256 dx = _mm256_set1_ps((AP)->d[g]);                                          \
    const __m256 ds = _mm256_set1_ps((AP)->ds_sum[g]);                                     \
    __m256 st = _mm256_load_ps(streams[l][IDX]);                                           \
    st = _mm256_fmadd_ps(d32_f, _mm256_mul_ps(dx, f_vec), st);                             \
    st = _mm256_fmadd_ps(ds, m_vec, st);                                                   \
    _mm256_store_ps(streams[l][IDX], st);                                                  \
  } while (0)

    FLYX_Q4K256_CU_ST(0, d0, a0);
    if constexpr (M > 1) FLYX_Q4K256_CU_ST(1, d1, a1);
    if constexpr (M > 2) FLYX_Q4K256_CU_ST(2, d2, a2);
    if constexpr (M > 3) FLYX_Q4K256_CU_ST(3, d3, a3);
    if constexpr (M > 4) FLYX_Q4K256_CU_ST(4, d4, a4);
    if constexpr (M > 5) FLYX_Q4K256_CU_ST(5, d5, a5);
    if constexpr (M > 6) FLYX_Q4K256_CU_ST(6, d6, a6);
    if constexpr (M > 7) FLYX_Q4K256_CU_ST(7, d7, a7);
#undef FLYX_Q4K256_CU_ST
  }
}

#undef FLYX_Q4K256_CHUNK

template <int M>
FLYX_Q4K_INLINE void reduce_streams32_256(const float (*streams)[M][8], float* Y_base, int ld_y, int col_off,
                                          int valid) {
  for (int m = 0; m < M; ++m) {
    __m256 s[16];
    for (int i = 0; i < 16; ++i)
      s[i] = _mm256_add_ps(_mm256_load_ps(streams[2 * i][m]), _mm256_load_ps(streams[2 * i + 1][m]));
    for (int i = 0; i < 8; ++i) s[i] = _mm256_add_ps(s[2 * i], s[2 * i + 1]);
    for (int i = 0; i < 4; ++i) s[i] = _mm256_add_ps(s[2 * i], s[2 * i + 1]);
    for (int i = 0; i < 2; ++i) s[i] = _mm256_add_ps(s[2 * i], s[2 * i + 1]);
    store_rows8(_mm256_add_ps(s[0], s[1]), Y_base + size_t(m) * size_t(ld_y) + col_off, valid);
  }
}

template <int M, class Dot>
FLYX_Q4K_NOINLINE void panel_cuda_256(const Q4KPanelSB* __restrict panel, int n_sb,
                                      const Q8CudaSB* const* __restrict A, float* __restrict Y_base, int ld_y,
                                      int valid_rows) {
  const Q8CudaSB* a0 = A[0];
  const Q8CudaSB* a1 = (M > 1) ? A[1] : A[0];
  const Q8CudaSB* a2 = (M > 2) ? A[2] : A[0];
  const Q8CudaSB* a3 = (M > 3) ? A[3] : A[0];
  const Q8CudaSB* a4 = (M > 4) ? A[4] : A[0];
  const Q8CudaSB* a5 = (M > 5) ? A[5] : A[0];
  const Q8CudaSB* a6 = (M > 6) ? A[6] : A[0];
  const Q8CudaSB* a7 = (M > 7) ? A[7] : A[0];
  alignas(32) float streams_lo[32][M][8]{};
  alignas(32) float streams_hi[32][M][8]{};
  for (int sb = 0; sb < n_sb; ++sb) {
    const int s_base = (sb & 3) << 3;
    panel_cuda_sb_half_256<M, Dot, 0>(panel[sb], a0, a1, a2, a3, a4, a5, a6, a7, s_base, streams_lo);
    if (valid_rows > 8)
      panel_cuda_sb_half_256<M, Dot, 1>(panel[sb], a0, a1, a2, a3, a4, a5, a6, a7, s_base, streams_hi);
    ++a0;
    if constexpr (M > 1) ++a1;
    if constexpr (M > 2) ++a2;
    if constexpr (M > 3) ++a3;
    if constexpr (M > 4) ++a4;
    if constexpr (M > 5) ++a5;
    if constexpr (M > 6) ++a6;
    if constexpr (M > 7) ++a7;
  }
  const int lo_n = valid_rows < 8 ? valid_rows : 8;
  const int hi_n = valid_rows > 8 ? valid_rows - 8 : 0;
  reduce_streams32_256<M>(streams_lo, Y_base, ld_y, 0, lo_n);
  if (hi_n > 0) reduce_streams32_256<M>(streams_hi, Y_base, ld_y, 8, hi_n);
}

// Horizontal sum of 8 int32 lanes of a YMM register (exact).
FLYX_Q4K_INLINE int32_t hsum_epi32_256(__m256i v) {
  const __m128i lo = _mm256_castsi256_si128(v);
  const __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}

// CUDA-exact raw Q4_K rows (q4k_rows_cuda_exact): the GPU round kernel's warp gives lane l the groups u = l (mod 32)
// of a row, so block b's eight groups belong to lanes 8 (b % 4) + g, and stream vector s[b % 4] holds those eight
// lanes (lane g of the vector its group g).  A group's 32 products are an exact integer sum, then two fused
// multiply-adds into its lane, in the order of K; the 32 lanes end in the warp's xor tree.

// The eight 6-bit scales (sc) and minimums (mn) of a block's 12 scale bytes, as bytes g = 0..7 of two words.
FLYX_Q4K_INLINE void q4k_scale_bytes(const uint8_t* s12, uint64_t* sc, uint64_t* mn) {
  uint32_t a, b, c;
  std::memcpy(&a, s12, 4);
  std::memcpy(&b, s12 + 4, 4);
  std::memcpy(&c, s12 + 8, 4);
  const uint32_t lo6 = 0x3f3f3f3fu, lo4 = 0x0f0f0f0fu, lo2 = 0x03030303u;
  // groups 0..3: the low six bits of bytes 0..3 (scales) and 4..7 (minimums); groups 4..7: the nibbles of bytes
  // 8..11 under the top two bits of bytes 0..3 (scales) and 4..7 (minimums)
  const uint32_t sc_hi = (c & lo4) | (((a >> 6) & lo2) << 4);
  const uint32_t mn_hi = ((c >> 4) & lo4) | (((b >> 6) & lo2) << 4);
  *sc = uint64_t(a & lo6) | (uint64_t(sc_hi) << 32);
  *mn = uint64_t(b & lo6) | (uint64_t(mn_hi) << 32);
}

// The eight group sums of 8 int32 partial-sum vectors (one per group, in group order), as one vector (exact).
FLYX_Q4K_INLINE __m256i group_sums8(__m256i g0, __m256i g1, __m256i g2, __m256i g3, __m256i g4, __m256i g5,
                                     __m256i g6, __m256i g7) {
  const __m256i h01 = _mm256_hadd_epi32(g0, g1), h23 = _mm256_hadd_epi32(g2, g3);
  const __m256i h45 = _mm256_hadd_epi32(g4, g5), h67 = _mm256_hadd_epi32(g6, g7);
  const __m256i a = _mm256_hadd_epi32(h01, h23), b = _mm256_hadd_epi32(h45, h67);
  // a: [g0 g1 g2 g3 | g0 g1 g2 g3] halves, b the same of g4..g7
  return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
}

// One block (its stream vector P) of one row against MC input rows.
template <int MC, class Dot, int P>
FLYX_Q4K_INLINE void rows_cuda_block(const uint8_t* bp, const Q8CudaSB* const* A, int sb, __m256 (*s)[4]) {
  const __m256i mask0f = _mm256_set1_epi8(0x0F);
  uint16_t d16, m16;
  std::memcpy(&d16, bp, 2);
  std::memcpy(&m16, bp + 2, 2);
  uint64_t sc8, mn8;
  q4k_scale_bytes(bp + 4, &sc8, &mn8);
  const __m256 d0 = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(d16)))));
  const __m256 neg_d1 =
      _mm256_set1_ps(-_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(m16)))));
  // f = d0 sc, m = -d1 mn: the GPU's factors, each one product
  const __m256 f = _mm256_mul_ps(d0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(sc8)))));
  const __m256 mn = _mm256_mul_ps(neg_d1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(mn8)))));
  const uint8_t* qs = bp + 16;
  const __m256i q0 = load256(qs), q1 = load256(qs + 32), q2 = load256(qs + 64), q3 = load256(qs + 96);
  // group 2h: the low nibbles of 32 bytes qs[32h ..], group 2h + 1 their high nibbles
  const __m256i w0 = _mm256_and_si256(q0, mask0f), w1 = _mm256_and_si256(_mm256_srli_epi16(q0, 4), mask0f);
  const __m256i w2 = _mm256_and_si256(q1, mask0f), w3 = _mm256_and_si256(_mm256_srli_epi16(q1, 4), mask0f);
  const __m256i w4 = _mm256_and_si256(q2, mask0f), w5 = _mm256_and_si256(_mm256_srli_epi16(q2, 4), mask0f);
  const __m256i w6 = _mm256_and_si256(q3, mask0f), w7 = _mm256_and_si256(_mm256_srli_epi16(q3, 4), mask0f);
  const __m256i z = _mm256_setzero_si256();
  for (int m = 0; m < MC; ++m) {
    const Q8CudaSB& a = A[m][sb];
    const __m256i sums = group_sums8(
        Dot::finish(Dot::step(z, w0, load256(a.q[0]))), Dot::finish(Dot::step(z, w1, load256(a.q[1]))),
        Dot::finish(Dot::step(z, w2, load256(a.q[2]))), Dot::finish(Dot::step(z, w3, load256(a.q[3]))),
        Dot::finish(Dot::step(z, w4, load256(a.q[4]))), Dot::finish(Dot::step(z, w5, load256(a.q[5]))),
        Dot::finish(Dot::step(z, w6, load256(a.q[6]))), Dot::finish(Dot::step(z, w7, load256(a.q[7]))));
    __m256 st = s[m][P];
    st = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums), _mm256_mul_ps(_mm256_load_ps(a.d), f), st);
    st = _mm256_fmadd_ps(_mm256_load_ps(a.ds_sum), mn, st);
    s[m][P] = st;
  }
}

// The warp's xor tree (1, 2, 4, 8, 16) over the 32 lanes s[0..3] (lane 8 p + g = s[p][g]).
FLYX_Q4K_INLINE float rows_tree32(const __m256* s) {
  const __m256 a = _mm256_hadd_ps(s[0], s[1]), b = _mm256_hadd_ps(s[2], s[3]);  // xor 1
  const __m256 c = _mm256_hadd_ps(a, b);                                        // xor 2
  // c: [s0 s1 s2 s3 | s0 s1 s2 s3], the low four lanes' and the high four's: xor 4 adds the halves
  const __m128 d = _mm_add_ps(_mm256_castps256_ps128(c), _mm256_extractf128_ps(c, 1));
  const __m128 e = _mm_hadd_ps(d, d);  // xor 8: s0 + s1, s2 + s3
  return _mm_cvtss_f32(_mm_add_ss(e, _mm_movehdup_ps(e)));  // xor 16
}

template <int MC, class Dot>
FLYX_Q4K_INLINE void rows_cuda_row(const uint8_t* row, const Q8CudaSB* const* A, int n_sb, float* Y, size_t ldy) {
  __m256 s[MC][4];
  for (int m = 0; m < MC; ++m)
    for (int p = 0; p < 4; ++p) s[m][p] = _mm256_setzero_ps();
  int sb = 0;
  for (; sb + 4 <= n_sb; sb += 4) {
    const uint8_t* bp = row + size_t(sb) * 144;
    rows_cuda_block<MC, Dot, 0>(bp, A, sb, s);
    rows_cuda_block<MC, Dot, 1>(bp + 144, A, sb + 1, s);
    rows_cuda_block<MC, Dot, 2>(bp + 288, A, sb + 2, s);
    rows_cuda_block<MC, Dot, 3>(bp + 432, A, sb + 3, s);
  }
  if (sb < n_sb) rows_cuda_block<MC, Dot, 0>(row + size_t(sb) * 144, A, sb, s);
  if (sb + 1 < n_sb) rows_cuda_block<MC, Dot, 1>(row + size_t(sb + 1) * 144, A, sb + 1, s);
  if (sb + 2 < n_sb) rows_cuda_block<MC, Dot, 2>(row + size_t(sb + 2) * 144, A, sb + 2, s);
  for (int m = 0; m < MC; ++m) Y[size_t(m) * ldy] = rows_tree32(s[m]);
}

// Every input row against each weight row in turn: a row's bytes come from memory once, the input rows two at a time
// (their streams in registers) over the row's bytes in the first-level cache.
template <class Dot>
FLYX_Q4K_NOINLINE void rows_cuda_256(const uint8_t* __restrict W, size_t row_bytes, int n_rows,
                                     const Q8CudaSB* const* __restrict A, int M, int n_sb, float* __restrict Y,
                                     size_t ldy) {
  for (int r = 0; r < n_rows; ++r) {
    const uint8_t* row = W + size_t(r) * row_bytes;
    int m = 0;
    for (; m + 2 <= M; m += 2) rows_cuda_row<2, Dot>(row, A + m, n_sb, Y + size_t(m) * ldy + r, ldy);
    if (m < M) rows_cuda_row<1, Dot>(row, A + m, n_sb, Y + size_t(m) * ldy + r, ldy);
  }
}

// More than one input row: eight of them side by side (Q8CudaT8), lane m of every vector input row m.  A weight row's
// dword k of a group pair, broadcast, meets the eight rows' dword k of each of its two groups, so a group's sums come
// out one a lane with no horizontal sum; the warp's 32 lanes are 32 memory vectors of the eight rows' accumulators,
// their xor tree vertical adds.  Two sets of eight input rows share each weight dword's unpacking.
//
// With vpdpbusd (Dot::kWideProducts) a high nibble stays in place, 16 times its value, and its group's sum is divided
// by 16 at the end: every product a multiple of 16, the int32 sum exact.  vpmaddubsw's int16 pair sums would
// overflow, so there the nibbles are shifted down first.

// One block of a weight row (bp) against S sets of eight input rows: lane[s] + 8 g gets set s's terms of group g.
template <class Dot, int S>
FLYX_Q4K_INLINE void rows8_cuda_block(const uint8_t* bp, const Q8CudaT8* const (&t)[S], float* const (&lane)[S]) {
  static_assert(S == 1 || S == 2, "one or two sets of eight input rows");
  alignas(32) float fv[8], mv[8];
  {
    uint16_t d16, m16;
    std::memcpy(&d16, bp, 2);
    std::memcpy(&m16, bp + 2, 2);
    uint64_t sc8, mn8;
    q4k_scale_bytes(bp + 4, &sc8, &mn8);
    const __m256 d0 = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(d16)))));
    const __m256 neg_d1 = _mm256_set1_ps(-_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(m16)))));
    _mm256_store_ps(fv, _mm256_mul_ps(d0, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(sc8))))));
    _mm256_store_ps(mv,
                    _mm256_mul_ps(neg_d1, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(int64_t(mn8))))));
  }
  const __m256i mask_lo = _mm256_set1_epi8(0x0F), mask_hi = _mm256_set1_epi8(int8_t(0xF0));
  // groups g (the low nibbles) and g + 1 (the high ones) of set s, their scales in the GPU's order, into the lanes
  const auto add_pair = [&](int s, int g, __m256i lo, __m256i hi) {
    __m256i sum_hi = Dot::finish(hi);
    if constexpr (Dot::kWideProducts) sum_hi = _mm256_srai_epi32(sum_hi, 4);
    float* l = lane[s] + 8 * g;
    __m256 a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(Dot::finish(lo)),
                               _mm256_mul_ps(_mm256_load_ps(t[s]->d[g]), _mm256_set1_ps(fv[g])), _mm256_load_ps(l));
    _mm256_store_ps(l, _mm256_fmadd_ps(_mm256_load_ps(t[s]->ds_sum[g]), _mm256_set1_ps(mv[g]), a));
    __m256 b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum_hi),
                               _mm256_mul_ps(_mm256_load_ps(t[s]->d[g + 1]), _mm256_set1_ps(fv[g + 1])),
                               _mm256_load_ps(l + 8));
    _mm256_store_ps(l + 8, _mm256_fmadd_ps(_mm256_load_ps(t[s]->ds_sum[g + 1]), _mm256_set1_ps(mv[g + 1]), b));
  };
  for (int h = 0; h < 4; ++h) {
    const uint8_t* w = bp + 16 + 32 * h;  // groups 2h and 2h + 1
    const int g = 2 * h;
    __m256i lo0 = _mm256_setzero_si256(), hi0 = lo0, lo1 = lo0, hi1 = lo0;
    if constexpr (S == 2) {
      // Two sets: a loop over the dwords, each iteration a product for each of the four sums, so the four chains
      // advance side by side (written out, the compiler lays the sums' chains one after another and the core holds
      // one of them at a time in its queue).
      for (int k = 0; k < 8; ++k) {
        const __m256i wd = bcast_i32_256(w + 4 * k);
        const __m256i wl = _mm256_and_si256(wd, mask_lo);
        const __m256i wh = Dot::kWideProducts ? _mm256_and_si256(wd, mask_hi)
                                              : _mm256_and_si256(_mm256_srli_epi16(wd, 4), mask_lo);
        lo0 = Dot::step(lo0, wl, load256(t[0]->q[g][k]));
        hi0 = Dot::step(hi0, wh, load256(t[0]->q[g + 1][k]));
        lo1 = Dot::step(lo1, wl, load256(t[S - 1]->q[g][k]));
        hi1 = Dot::step(hi1, wh, load256(t[S - 1]->q[g + 1][k]));
      }
      add_pair(0, g, lo0, hi0);
      add_pair(S - 1, g, lo1, hi1);
    } else {
      // One set: dword k written out eight times, even and odd k in sums 0 and 1, two chains the core overlaps (the
      // sums in named variables: MSVC keeps an array of them in memory).
#define FLYX_ROWS8_DWORD(k)                                                                    \
  {                                                                                            \
    const __m256i wd = bcast_i32_256(w + 4 * (k));                                             \
    const __m256i wl = _mm256_and_si256(wd, mask_lo);                                          \
    const __m256i wh = Dot::kWideProducts ? _mm256_and_si256(wd, mask_hi)                      \
                                          : _mm256_and_si256(_mm256_srli_epi16(wd, 4), mask_lo); \
    if constexpr ((k) % 2 == 0) {                                                              \
      lo0 = Dot::step(lo0, wl, load256(t[0]->q[g][k]));                                        \
      hi0 = Dot::step(hi0, wh, load256(t[0]->q[g + 1][k]));                                    \
    } else {                                                                                   \
      lo1 = Dot::step(lo1, wl, load256(t[0]->q[g][k]));                                        \
      hi1 = Dot::step(hi1, wh, load256(t[0]->q[g + 1][k]));                                    \
    }                                                                                          \
  }
      FLYX_ROWS8_DWORD(0)
      FLYX_ROWS8_DWORD(1)
      FLYX_ROWS8_DWORD(2)
      FLYX_ROWS8_DWORD(3)
      FLYX_ROWS8_DWORD(4)
      FLYX_ROWS8_DWORD(5)
      FLYX_ROWS8_DWORD(6)
      FLYX_ROWS8_DWORD(7)
#undef FLYX_ROWS8_DWORD
      add_pair(0, g, Dot::combine(lo0, lo1), Dot::combine(hi0, hi1));
    }
  }
}

// The warp's xor tree over 32 lane vectors (pairs, then pairs of pairs: the order every lane of it adds in).
FLYX_Q4K_INLINE __m256 rows8_tree32(const float (*s)[8]) {
  __m256 v[16];
  for (int i = 0; i < 16; ++i) v[i] = _mm256_add_ps(_mm256_load_ps(s[2 * i]), _mm256_load_ps(s[2 * i + 1]));
  for (int i = 0; i < 8; ++i) v[i] = _mm256_add_ps(v[2 * i], v[2 * i + 1]);
  for (int i = 0; i < 4; ++i) v[i] = _mm256_add_ps(v[2 * i], v[2 * i + 1]);
  for (int i = 0; i < 2; ++i) v[i] = _mm256_add_ps(v[2 * i], v[2 * i + 1]);
  return _mm256_add_ps(v[0], v[1]);
}

// A tile of weight rows takes the input a chunk of blocks at a time: the chunk, read once from the second-level
// cache, serves every row of the tile from the first.  A row's lanes still take its blocks in order.  Eight rows and
// two blocks: with two sets, the chunk (10 KiB), the tile's lanes (16 KiB) and its weights (2.3 KiB) fit a 32 KiB
// first-level data cache (an efficiency core's).
inline constexpr int kRows8TileRows = 8, kRows8ChunkBlocks = 2;

// Up to kRows8TileRows weight rows (W, row_bytes apart) against S sets of eight input rows (set s's blocks from
// T + s n_sb, M input rows of them real): Y[m * ldy + r].
template <class Dot, int S>
FLYX_Q4K_INLINE void rows8_cuda_tile(const uint8_t* W, size_t row_bytes, int n_rows, const Q8CudaT8* T, int n_sb,
                                     float* Y, size_t ldy, int M) {
  alignas(32) float st[kRows8TileRows][S][32][8];
  for (int r = 0; r < n_rows; ++r)
    for (int s = 0; s < S; ++s)
      for (int l = 0; l < 32; ++l) _mm256_store_ps(st[r][s][l], _mm256_setzero_ps());
  for (int c = 0; c < n_sb; c += kRows8ChunkBlocks) {
    const int c_end = std::min(c + kRows8ChunkBlocks, n_sb);
    for (int r = 0; r < n_rows; ++r) {
      const uint8_t* row = W + size_t(r) * row_bytes;
      for (int sb = c; sb < c_end; ++sb) {
        const Q8CudaT8* t[S];
        float* lane[S];
        for (int s = 0; s < S; ++s) {
          t[s] = T + size_t(s) * size_t(n_sb) + size_t(sb);
          lane[s] = st[r][s][(sb & 3) * 8];  // block sb's groups: lanes 8 (sb % 4) + g
        }
        rows8_cuda_block<Dot, S>(row + size_t(sb) * 144, t, lane);
      }
    }
  }
  for (int r = 0; r < n_rows; ++r)
    for (int s = 0; s < S; ++s) {
      alignas(32) float y[8];
      _mm256_store_ps(y, rows8_tree32(st[r][s]));
      for (int m = 0; m < 8 && 8 * s + m < M; ++m) Y[size_t(8 * s + m) * ldy + size_t(r)] = y[m];
    }
}

template <class Dot>
FLYX_Q4K_NOINLINE void rows8_cuda_256(const uint8_t* __restrict W, size_t row_bytes, int n_rows,
                                      const Q8CudaT8* __restrict T, int M, int n_sb, float* __restrict Y, size_t ldy) {
  // Two sets of input rows at a time share each weight dword's unpacking.
  for (int r0 = 0; r0 < n_rows; r0 += kRows8TileRows) {
    const int tile = std::min(kRows8TileRows, n_rows - r0);
    const uint8_t* w = W + size_t(r0) * row_bytes;
    int s = 0;
    for (; 8 * s + 8 < M; s += 2)
      rows8_cuda_tile<Dot, 2>(w, row_bytes, tile, T + size_t(s) * size_t(n_sb), n_sb,
                              Y + size_t(8 * s) * ldy + size_t(r0), ldy, M - 8 * s);
    if (8 * s < M)
      rows8_cuda_tile<Dot, 1>(w, row_bytes, tile, T + size_t(s) * size_t(n_sb), n_sb,
                              Y + size_t(8 * s) * ldy + size_t(r0), ldy, M - 8 * s);
  }
}

template <class Dot, size_t... I>
constexpr PanelCudaTable make_panel_cuda_256(std::index_sequence<I...>) {
  return {&panel_cuda_256<int(I) + 1, Dot>...};
}
template <class Dot>
const IsaSet* build_avx2_set() {
  static constexpr PanelCudaTable pc = make_panel_cuda_256<Dot>(std::make_index_sequence<kQ4KPanelMaxM>());
  static constexpr IsaSet set{&pc, &rows_cuda_256<Dot>, &rows8_cuda_256<Dot>};
  return &set;
}

}  // namespace
}  // namespace flyx::cuda::q4k_simd
