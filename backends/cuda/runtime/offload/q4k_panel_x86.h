// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// AVX2 / AVX-VNNI kernels for Q4_K 16-row panel GEMM/GEMV and un-repacked Q4_K x Q8_K baseline.
// Included only by q4k_panel_avx2.cpp and q4k_panel_avxvnni.cpp; internal linkage throughout (q4k_panel_simd.h).
#pragma once

#include <immintrin.h>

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

// Compute 8 rows (half H in {0, 1}: rows 0..7 or 8..15) of one Q4_K panel super-block for M Q8K input rows.
template <int M, class Dot, int H>
FLYX_Q4K_INLINE void panel_q8k_sb_half_256(const Q4KPanelSB& sb, const Q8KBlock* a0, const Q8KBlock* a1,
                                           const Q8KBlock* a2, const Q8KBlock* a3, const Q8KBlock* a4,
                                           const Q8KBlock* a5, const Q8KBlock* a6, const Q8KBlock* a7,
                                           float (*acc_buf)[8]) {
  const __m256i mask0f = _mm256_set1_epi8(0x0F);
  __m256i sq0 = _mm256_setzero_si256(), sq1 = _mm256_setzero_si256();
  __m256i sq2 = _mm256_setzero_si256(), sq3 = _mm256_setzero_si256();
  alignas(32) int32_t sq_buf[M][8]{};

  for (int g = 0; g < 8; ++g) {
    const size_t goff = size_t(g) * 32;
    const int8_t* ax0 = a0->qs + goff;
    const int8_t* ax1 = (M > 1) ? a1->qs + goff : nullptr;
    const int8_t* ax2 = (M > 2) ? a2->qs + goff : nullptr;
    const int8_t* ax3 = (M > 3) ? a3->qs + goff : nullptr;
    const int8_t* ax4 = (M > 4) ? a4->qs + goff : nullptr;
    const int8_t* ax5 = (M > 5) ? a5->qs + goff : nullptr;
    const int8_t* ax6 = (M > 6) ? a6->qs + goff : nullptr;
    const int8_t* ax7 = (M > 7) ? a7->qs + goff : nullptr;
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

    const __m256i sc = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(sb.scales[g] + H * 8)));
#define FLYX_Q4K256_ADD_SQ(IDX, DV, SQR)                                                            \
  do {                                                                                              \
    const __m256i prod = _mm256_mullo_epi32(Dot::finish(DV), sc);                                   \
    if constexpr (M <= 4) {                                                                         \
      (SQR) = _mm256_add_epi32((SQR), prod);                                                        \
    } else {                                                                                        \
      const __m256i prev = _mm256_load_si256(reinterpret_cast<const __m256i*>(sq_buf[IDX]));        \
      _mm256_store_si256(reinterpret_cast<__m256i*>(sq_buf[IDX]), _mm256_add_epi32(prev, prod));    \
    }                                                                                               \
  } while (0)

    FLYX_Q4K256_ADD_SQ(0, d0, sq0);
    if constexpr (M > 1) FLYX_Q4K256_ADD_SQ(1, d1, sq1);
    if constexpr (M > 2) FLYX_Q4K256_ADD_SQ(2, d2, sq2);
    if constexpr (M > 3) FLYX_Q4K256_ADD_SQ(3, d3, sq3);
    if constexpr (M > 4) FLYX_Q4K256_ADD_SQ(4, d4, sq0);
    if constexpr (M > 5) FLYX_Q4K256_ADD_SQ(5, d5, sq0);
    if constexpr (M > 6) FLYX_Q4K256_ADD_SQ(6, d6, sq0);
    if constexpr (M > 7) FLYX_Q4K256_ADD_SQ(7, d7, sq0);
#undef FLYX_Q4K256_ADD_SQ
  }

  const __m256 dw = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb.d + H * 8)));
#define FLYX_Q4K256_ACC_Q(IDX, SQR, AP)                                                                  \
  do {                                                                                                   \
    const __m256i sq =                                                                                   \
        (M <= 4) ? (SQR) : _mm256_load_si256(reinterpret_cast<const __m256i*>(sq_buf[IDX]));             \
    const __m256 da = _mm256_set1_ps((AP)->d);                                                           \
    const __m256 ac =                                                                                    \
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(sq), _mm256_mul_ps(dw, da), _mm256_load_ps(acc_buf[IDX]));    \
    _mm256_store_ps(acc_buf[IDX], ac);                                                                   \
  } while (0)

  FLYX_Q4K256_ACC_Q(0, sq0, a0);
  if constexpr (M > 1) FLYX_Q4K256_ACC_Q(1, sq1, a1);
  if constexpr (M > 2) FLYX_Q4K256_ACC_Q(2, sq2, a2);
  if constexpr (M > 3) FLYX_Q4K256_ACC_Q(3, sq3, a3);
  if constexpr (M > 4) FLYX_Q4K256_ACC_Q(4, sq0, a4);
  if constexpr (M > 5) FLYX_Q4K256_ACC_Q(5, sq0, a5);
  if constexpr (M > 6) FLYX_Q4K256_ACC_Q(6, sq0, a6);
  if constexpr (M > 7) FLYX_Q4K256_ACC_Q(7, sq0, a7);
#undef FLYX_Q4K256_ACC_Q

  __m256i sm0 = _mm256_setzero_si256(), sm1 = _mm256_setzero_si256();
  __m256i sm2 = _mm256_setzero_si256(), sm3 = _mm256_setzero_si256();
  __m256i sm4 = _mm256_setzero_si256(), sm5 = _mm256_setzero_si256();
  __m256i sm6 = _mm256_setzero_si256(), sm7 = _mm256_setzero_si256();
  for (int p = 0; p < 4; ++p) {
    const __m128i m0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sb.mins[2 * p] + H * 8));
    const __m128i m1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(sb.mins[2 * p + 1] + H * 8));
    const __m256i mn_pair = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(m0, m1));
    sm0 = _mm256_add_epi32(sm0, _mm256_madd_epi16(mn_pair, bcast_i32_256(&a0->bsum32[2 * p])));
    if constexpr (M > 1)
      sm1 = _mm256_add_epi32(sm1, _mm256_madd_epi16(mn_pair, bcast_i32_256(&a1->bsum32[2 * p])));
    if constexpr (M > 2)
      sm2 = _mm256_add_epi32(sm2, _mm256_madd_epi16(mn_pair, bcast_i32_256(&a2->bsum32[2 * p])));
    if constexpr (M > 3)
      sm3 = _mm256_add_epi32(sm3, _mm256_madd_epi16(mn_pair, bcast_i32_256(&a3->bsum32[2 * p])));
    if constexpr (M > 4)
      sm4 = _mm256_add_epi32(sm4, _mm256_madd_epi16(mn_pair, bcast_i32_256(&a4->bsum32[2 * p])));
    if constexpr (M > 5)
      sm5 = _mm256_add_epi32(sm5, _mm256_madd_epi16(mn_pair, bcast_i32_256(&a5->bsum32[2 * p])));
    if constexpr (M > 6)
      sm6 = _mm256_add_epi32(sm6, _mm256_madd_epi16(mn_pair, bcast_i32_256(&a6->bsum32[2 * p])));
    if constexpr (M > 7)
      sm7 = _mm256_add_epi32(sm7, _mm256_madd_epi16(mn_pair, bcast_i32_256(&a7->bsum32[2 * p])));
  }

  const __m256 sign_bit = _mm256_set1_ps(-0.f);
  const __m256 neg_dm =
      _mm256_xor_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb.dmin + H * 8))), sign_bit);
#define FLYX_Q4K256_ACC_M(IDX, SM, AP)                                                                  \
  do {                                                                                                  \
    const __m256 da = _mm256_set1_ps((AP)->d);                                                          \
    const __m256 ac =                                                                                   \
        _mm256_fmadd_ps(_mm256_cvtepi32_ps(SM), _mm256_mul_ps(neg_dm, da), _mm256_load_ps(acc_buf[IDX])); \
    _mm256_store_ps(acc_buf[IDX], ac);                                                                  \
  } while (0)

  FLYX_Q4K256_ACC_M(0, sm0, a0);
  if constexpr (M > 1) FLYX_Q4K256_ACC_M(1, sm1, a1);
  if constexpr (M > 2) FLYX_Q4K256_ACC_M(2, sm2, a2);
  if constexpr (M > 3) FLYX_Q4K256_ACC_M(3, sm3, a3);
  if constexpr (M > 4) FLYX_Q4K256_ACC_M(4, sm4, a4);
  if constexpr (M > 5) FLYX_Q4K256_ACC_M(5, sm5, a5);
  if constexpr (M > 6) FLYX_Q4K256_ACC_M(6, sm6, a6);
  if constexpr (M > 7) FLYX_Q4K256_ACC_M(7, sm7, a7);
#undef FLYX_Q4K256_ACC_M
}

template <int M, class Dot>
FLYX_Q4K_NOINLINE void panel_q8k_256(const Q4KPanelSB* __restrict panel, int n_sb,
                                     const Q8KBlock* const* __restrict A, float* __restrict Y_base, int ld_y,
                                     int valid_rows) {
  const Q8KBlock* a0 = A[0];
  const Q8KBlock* a1 = (M > 1) ? A[1] : A[0];
  const Q8KBlock* a2 = (M > 2) ? A[2] : A[0];
  const Q8KBlock* a3 = (M > 3) ? A[3] : A[0];
  const Q8KBlock* a4 = (M > 4) ? A[4] : A[0];
  const Q8KBlock* a5 = (M > 5) ? A[5] : A[0];
  const Q8KBlock* a6 = (M > 6) ? A[6] : A[0];
  const Q8KBlock* a7 = (M > 7) ? A[7] : A[0];
  alignas(32) float acc_lo_buf[M][8]{};
  alignas(32) float acc_hi_buf[M][8]{};
  for (int sb = 0; sb < n_sb; ++sb) {
    panel_q8k_sb_half_256<M, Dot, 0>(panel[sb], a0, a1, a2, a3, a4, a5, a6, a7, acc_lo_buf);
    if (valid_rows > 8) panel_q8k_sb_half_256<M, Dot, 1>(panel[sb], a0, a1, a2, a3, a4, a5, a6, a7, acc_hi_buf);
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
  for (int m = 0; m < M; ++m) {
    float* row_out = Y_base + size_t(m) * size_t(ld_y);
    store_rows8(_mm256_load_ps(acc_lo_buf[m]), row_out, lo_n);
    if (hi_n > 0) store_rows8(_mm256_load_ps(acc_hi_buf[m]), row_out + 8, hi_n);
  }
}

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

// Un-repacked row-by-row Q4_K x Q8_K baseline on AVX2 / AVX-VNNI (same math as scalar & panel q8k_fast: 0 ULP!).
template <int M, class Dot>
FLYX_Q4K_NOINLINE void unrepacked_q8k_256(const uint8_t* __restrict raw_row, const Q8KBlock* const* __restrict A,
                                          int n_sb, float* __restrict out) {
  const __m256i mask0f = _mm256_set1_epi8(0x0F);
  float acc[M]{};
  for (int sb = 0; sb < n_sb; ++sb) {
    const uint8_t* bp = raw_row + size_t(sb) * 144;
    uint16_t d16, dm16;
    std::memcpy(&d16, bp, 2);
    std::memcpy(&dm16, bp + 2, 2);
    const float dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(d16))));
    const float neg_dm = -_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(dm16))));
    const uint8_t* sc_raw = bp + 4;
    const uint8_t* qs_raw = bp + 16;
    int32_t sc[8], mn[8];
    for (int g = 0; g < 4; ++g) {
      sc[g] = sc_raw[g] & 63;
      mn[g] = sc_raw[g + 4] & 63;
    }
    for (int g = 4; g < 8; ++g) {
      sc[g] = (sc_raw[g + 4] & 15) | ((sc_raw[g - 4] >> 6) << 4);
      mn[g] = (sc_raw[g + 4] >> 4) | ((sc_raw[g] >> 6) << 4);
    }
    int32_t sq[M]{};
    int32_t sm[M]{};
    for (int h = 0; h < 4; ++h) {
      const __m256i q32 = load256(qs_raw + h * 32);
      const __m256i w0 = _mm256_and_si256(q32, mask0f);
      const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask0f);
      const int g0 = 2 * h, g1 = 2 * h + 1;
      for (int m = 0; m < M; ++m) {
        const Q8KBlock& ax = A[m][sb];
        const __m256i a0 = load256(ax.qs + g0 * 32);
        const __m256i a1 = load256(ax.qs + g1 * 32);
        const int32_t d0 = hsum_epi32_256(Dot::finish(Dot::step(_mm256_setzero_si256(), w0, a0)));
        const int32_t d1 = hsum_epi32_256(Dot::finish(Dot::step(_mm256_setzero_si256(), w1, a1)));
        sq[m] += sc[g0] * d0 + sc[g1] * d1;
        sm[m] += mn[g0] * int32_t(ax.bsum32[g0]) + mn[g1] * int32_t(ax.bsum32[g1]);
      }
    }
    for (int m = 0; m < M; ++m) {
      const float da = A[m][sb].d;
      acc[m] = std::fma(float(sq[m]), dw * da, acc[m]);
      acc[m] = std::fma(float(sm[m]), neg_dm * da, acc[m]);
    }
  }
  for (int m = 0; m < M; ++m) out[m] = acc[m];
}

template <class Dot, size_t... I>
constexpr PanelQ8KTable make_panel_q8k_256(std::index_sequence<I...>) {
  return {&panel_q8k_256<int(I) + 1, Dot>...};
}
template <class Dot, size_t... I>
constexpr PanelCudaTable make_panel_cuda_256(std::index_sequence<I...>) {
  return {&panel_cuda_256<int(I) + 1, Dot>...};
}
template <class Dot, size_t... I>
constexpr UnrepackedQ8KTable make_unrepacked_q8k_256(std::index_sequence<I...>) {
  return {&unrepacked_q8k_256<int(I) + 1, Dot>...};
}

template <class Dot>
const IsaSet* build_avx2_set() {
  static constexpr PanelQ8KTable pq = make_panel_q8k_256<Dot>(std::make_index_sequence<kQ4KPanelMaxM>());
  static constexpr PanelCudaTable pc = make_panel_cuda_256<Dot>(std::make_index_sequence<kQ4KPanelMaxM>());
  static constexpr UnrepackedQ8KTable uq = make_unrepacked_q8k_256<Dot>(std::make_index_sequence<kQ4KPanelMaxM>());
  static constexpr IsaSet set{&pq, &pc, &uq};
  return &set;
}

}  // namespace
}  // namespace flyx::cuda::q4k_simd
