// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// AVX-512 BW / AVX-512 VNNI kernels for Q4_K 16-row panel GEMM/GEMV and un-repacked Q4_K x Q8_K baseline.
// Included only by q4k_panel_avx512.cpp and q4k_panel_avx512vnni.cpp; internal linkage throughout (q4k_panel_simd.h).
#pragma once

#include <immintrin.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

#include "backends/cuda/runtime/offload/q4k_panel_simd.h"

#if defined(_MSC_VER) && !defined(__clang__)
#define FLYX_Q4K512_INLINE __forceinline
#define FLYX_Q4K512_NOINLINE __declspec(noinline)
#else
#define FLYX_Q4K512_INLINE inline __attribute__((always_inline))
#define FLYX_Q4K512_NOINLINE __attribute__((noinline))
#endif

namespace flyx::cuda::q4k_simd {
namespace {

// 4-product dot operator on all 16 output rows simultaneously (one ZMM register):
// - AVX-512 BW (Madd512): accumulates 8 chunks in int16 (max |lane| = 30480 <= 32767, exact!), then 1 vpmaddwd.
// - AVX-512 VNNI (Vnni512): vpdpbusd accumulates directly into int32.
struct Madd512 {
  static FLYX_Q4K512_INLINE __m512i step(__m512i acc, __m512i u, __m512i s) {
    return _mm512_add_epi16(acc, _mm512_maddubs_epi16(u, s));
  }
  static FLYX_Q4K512_INLINE __m512i combine(__m512i a, __m512i b) { return _mm512_add_epi16(a, b); }
  static FLYX_Q4K512_INLINE __m512i finish(__m512i acc) {
    return _mm512_madd_epi16(acc, _mm512_set1_epi16(1));
  }
};

FLYX_Q4K512_INLINE __m512i load512(const void* p) { return _mm512_loadu_si512(p); }

// Load-port memory broadcast: folds directly into EVEX embedded broadcast (`vpdpbusd zmm, zmm, dword bcst [mem]`)
// on MSVC/GCC/Clang, eliminating scalar GPR loads and GPR->ZMM cross-domain broadcasts in the inner loop.
FLYX_Q4K512_INLINE __m512i bcast_i32_512(const void* p) { return _mm512_broadcastd_epi32(_mm_loadu_si32(p)); }

FLYX_Q4K512_INLINE void store_rows16(__m512 v, float* dst, int valid) {
  if (valid >= 16) {
    _mm512_storeu_ps(dst, v);
  } else if (valid > 0) {
    const __mmask16 mask = __mmask16((1u << valid) - 1u);
    _mm512_mask_storeu_ps(dst, mask, v);
  }
}

// Compute exact int32 dot product of one 32-weight sub-block (unpacked into 8 ZMM weight vectors w0..w7 for all
// 16 output rows) against one 32-byte Q8 activation slice `ax`, using two independent accumulator chains (da, db)
// to halve latency and keep both 512-bit VNNI/MADD pipes saturated.
template <class Dot>
FLYX_Q4K512_INLINE __m512i dot_sb32_512(__m512i w0, __m512i w1, __m512i w2, __m512i w3, __m512i w4, __m512i w5,
                                        __m512i w6, __m512i w7, const int8_t* ax) {
  __m512i da = Dot::step(_mm512_setzero_si512(), w0, bcast_i32_512(ax + 0));
  __m512i db = Dot::step(_mm512_setzero_si512(), w1, bcast_i32_512(ax + 4));
  da = Dot::step(da, w2, bcast_i32_512(ax + 8));
  db = Dot::step(db, w3, bcast_i32_512(ax + 12));
  da = Dot::step(da, w4, bcast_i32_512(ax + 16));
  db = Dot::step(db, w5, bcast_i32_512(ax + 20));
  da = Dot::step(da, w6, bcast_i32_512(ax + 24));
  db = Dot::step(db, w7, bcast_i32_512(ax + 28));
  return Dot::finish(Dot::combine(da, db));
}

// Fast 16-row panel Q4_K x Q8_K kernel on AVX-512 (BW or VNNI).
// Unpacks the 8 nibble chunks (w0..w7) of each sub-block once into 8 ZMMs and reuses them across all M input rows
// with EVEX embedded memory broadcasts (`vpdpbusd zmm, zmm, dword bcst [mem]`) and zero stack spills in the inner loop.
template <int M, class Dot>
FLYX_Q4K512_NOINLINE void panel_q8k_512(const Q4KPanelSB* __restrict panel, int n_sb,
                                        const Q8KBlock* const* __restrict A, float* __restrict Y_base, int ld_y,
                                        int valid_rows) {
  const __m512i mask0f = _mm512_set1_epi8(0x0F);
  const Q8KBlock* a0 = A[0];
  const Q8KBlock* a1 = (M > 1) ? A[1] : A[0];
  const Q8KBlock* a2 = (M > 2) ? A[2] : A[0];
  const Q8KBlock* a3 = (M > 3) ? A[3] : A[0];
  const Q8KBlock* a4 = (M > 4) ? A[4] : A[0];
  const Q8KBlock* a5 = (M > 5) ? A[5] : A[0];
  const Q8KBlock* a6 = (M > 6) ? A[6] : A[0];
  const Q8KBlock* a7 = (M > 7) ? A[7] : A[0];

  __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
  __m512 acc2 = _mm512_setzero_ps(), acc3 = _mm512_setzero_ps();
  __m512 acc4 = _mm512_setzero_ps(), acc5 = _mm512_setzero_ps();
  __m512 acc6 = _mm512_setzero_ps(), acc7 = _mm512_setzero_ps();

  for (int sb_idx = 0; sb_idx < n_sb; ++sb_idx) {
    const Q4KPanelSB& sb = panel[sb_idx];
    __m512i sq0 = _mm512_setzero_si512(), sq1 = _mm512_setzero_si512();
    __m512i sq2 = _mm512_setzero_si512(), sq3 = _mm512_setzero_si512();
    __m512i sq4 = _mm512_setzero_si512(), sq5 = _mm512_setzero_si512();
    __m512i sq6 = _mm512_setzero_si512(), sq7 = _mm512_setzero_si512();

    for (int g = 0; g < 8; ++g) {
      const __m512i p0 = load512(sb.qs[g][0]);
      const __m512i p1 = load512(sb.qs[g][1]);
      const __m512i p2 = load512(sb.qs[g][2]);
      const __m512i p3 = load512(sb.qs[g][3]);
      const __m512i w0 = _mm512_and_si512(p0, mask0f);
      const __m512i w1 = _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask0f);
      const __m512i w2 = _mm512_and_si512(p1, mask0f);
      const __m512i w3 = _mm512_and_si512(_mm512_srli_epi16(p1, 4), mask0f);
      const __m512i w4 = _mm512_and_si512(p2, mask0f);
      const __m512i w5 = _mm512_and_si512(_mm512_srli_epi16(p2, 4), mask0f);
      const __m512i w6 = _mm512_and_si512(p3, mask0f);
      const __m512i w7 = _mm512_and_si512(_mm512_srli_epi16(p3, 4), mask0f);
      const __m512i sc = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb.scales[g])));
      const size_t goff = size_t(g) * 32;

      sq0 = _mm512_add_epi32(sq0, _mm512_mullo_epi32(dot_sb32_512<Dot>(w0, w1, w2, w3, w4, w5, w6, w7, a0->qs + goff), sc));
      if constexpr (M > 1)
        sq1 = _mm512_add_epi32(sq1, _mm512_mullo_epi32(dot_sb32_512<Dot>(w0, w1, w2, w3, w4, w5, w6, w7, a1->qs + goff), sc));
      if constexpr (M > 2)
        sq2 = _mm512_add_epi32(sq2, _mm512_mullo_epi32(dot_sb32_512<Dot>(w0, w1, w2, w3, w4, w5, w6, w7, a2->qs + goff), sc));
      if constexpr (M > 3)
        sq3 = _mm512_add_epi32(sq3, _mm512_mullo_epi32(dot_sb32_512<Dot>(w0, w1, w2, w3, w4, w5, w6, w7, a3->qs + goff), sc));
      if constexpr (M > 4)
        sq4 = _mm512_add_epi32(sq4, _mm512_mullo_epi32(dot_sb32_512<Dot>(w0, w1, w2, w3, w4, w5, w6, w7, a4->qs + goff), sc));
      if constexpr (M > 5)
        sq5 = _mm512_add_epi32(sq5, _mm512_mullo_epi32(dot_sb32_512<Dot>(w0, w1, w2, w3, w4, w5, w6, w7, a5->qs + goff), sc));
      if constexpr (M > 6)
        sq6 = _mm512_add_epi32(sq6, _mm512_mullo_epi32(dot_sb32_512<Dot>(w0, w1, w2, w3, w4, w5, w6, w7, a6->qs + goff), sc));
      if constexpr (M > 7)
        sq7 = _mm512_add_epi32(sq7, _mm512_mullo_epi32(dot_sb32_512<Dot>(w0, w1, w2, w3, w4, w5, w6, w7, a7->qs + goff), sc));
    }

    __m512i sm0 = _mm512_setzero_si512(), sm1 = _mm512_setzero_si512();
    __m512i sm2 = _mm512_setzero_si512(), sm3 = _mm512_setzero_si512();
    __m512i sm4 = _mm512_setzero_si512(), sm5 = _mm512_setzero_si512();
    __m512i sm6 = _mm512_setzero_si512(), sm7 = _mm512_setzero_si512();
    for (int p = 0; p < 4; ++p) {
      const __m128i m0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb.mins[2 * p]));
      const __m128i m1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sb.mins[2 * p + 1]));
      const __m256i interleaved = _mm256_set_m128i(_mm_unpackhi_epi8(m0, m1), _mm_unpacklo_epi8(m0, m1));
      const __m512i mn_pair = _mm512_cvtepu8_epi16(interleaved);
      sm0 = _mm512_add_epi32(sm0, _mm512_madd_epi16(mn_pair, bcast_i32_512(&a0->bsum32[2 * p])));
      if constexpr (M > 1) sm1 = _mm512_add_epi32(sm1, _mm512_madd_epi16(mn_pair, bcast_i32_512(&a1->bsum32[2 * p])));
      if constexpr (M > 2) sm2 = _mm512_add_epi32(sm2, _mm512_madd_epi16(mn_pair, bcast_i32_512(&a2->bsum32[2 * p])));
      if constexpr (M > 3) sm3 = _mm512_add_epi32(sm3, _mm512_madd_epi16(mn_pair, bcast_i32_512(&a3->bsum32[2 * p])));
      if constexpr (M > 4) sm4 = _mm512_add_epi32(sm4, _mm512_madd_epi16(mn_pair, bcast_i32_512(&a4->bsum32[2 * p])));
      if constexpr (M > 5) sm5 = _mm512_add_epi32(sm5, _mm512_madd_epi16(mn_pair, bcast_i32_512(&a5->bsum32[2 * p])));
      if constexpr (M > 6) sm6 = _mm512_add_epi32(sm6, _mm512_madd_epi16(mn_pair, bcast_i32_512(&a6->bsum32[2 * p])));
      if constexpr (M > 7) sm7 = _mm512_add_epi32(sm7, _mm512_madd_epi16(mn_pair, bcast_i32_512(&a7->bsum32[2 * p])));
    }

    const __m512 sign_bit = _mm512_set1_ps(-0.f);
    const __m512 dw = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb.d)));
    const __m512 neg_dm =
        _mm512_xor_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb.dmin))), sign_bit);

#define FLYX_Q4K512_ACC_SB(ACC, SQ, SM, AP)                                      \
  do {                                                                           \
    const __m512 da = _mm512_set1_ps((AP)->d);                                   \
    (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(SQ), _mm512_mul_ps(dw, da), ACC); \
    (ACC) = _mm512_fmadd_ps(_mm512_cvtepi32_ps(SM), _mm512_mul_ps(neg_dm, da), ACC); \
  } while (0)

    FLYX_Q4K512_ACC_SB(acc0, sq0, sm0, a0);
    if constexpr (M > 1) FLYX_Q4K512_ACC_SB(acc1, sq1, sm1, a1);
    if constexpr (M > 2) FLYX_Q4K512_ACC_SB(acc2, sq2, sm2, a2);
    if constexpr (M > 3) FLYX_Q4K512_ACC_SB(acc3, sq3, sm3, a3);
    if constexpr (M > 4) FLYX_Q4K512_ACC_SB(acc4, sq4, sm4, a4);
    if constexpr (M > 5) FLYX_Q4K512_ACC_SB(acc5, sq5, sm5, a5);
    if constexpr (M > 6) FLYX_Q4K512_ACC_SB(acc6, sq6, sm6, a6);
    if constexpr (M > 7) FLYX_Q4K512_ACC_SB(acc7, sq7, sm7, a7);
#undef FLYX_Q4K512_ACC_SB

    ++a0;
    if constexpr (M > 1) ++a1;
    if constexpr (M > 2) ++a2;
    if constexpr (M > 3) ++a3;
    if constexpr (M > 4) ++a4;
    if constexpr (M > 5) ++a5;
    if constexpr (M > 6) ++a6;
    if constexpr (M > 7) ++a7;
  }

  store_rows16(acc0, Y_base, valid_rows);
  if constexpr (M > 1) store_rows16(acc1, Y_base + size_t(1) * size_t(ld_y), valid_rows);
  if constexpr (M > 2) store_rows16(acc2, Y_base + size_t(2) * size_t(ld_y), valid_rows);
  if constexpr (M > 3) store_rows16(acc3, Y_base + size_t(3) * size_t(ld_y), valid_rows);
  if constexpr (M > 4) store_rows16(acc4, Y_base + size_t(4) * size_t(ld_y), valid_rows);
  if constexpr (M > 5) store_rows16(acc5, Y_base + size_t(5) * size_t(ld_y), valid_rows);
  if constexpr (M > 6) store_rows16(acc6, Y_base + size_t(6) * size_t(ld_y), valid_rows);
  if constexpr (M > 7) store_rows16(acc7, Y_base + size_t(7) * size_t(ld_y), valid_rows);
}

// CUDA-exact 32-stream FQ4_K panel kernel on AVX-512 (BW or VNNI): 0 ULP identical to CUDA k_round_blocks_q8.
template <int M, class Dot>
FLYX_Q4K512_NOINLINE void panel_cuda_512(const Q4KPanelSB* __restrict panel, int n_sb,
                                         const Q8CudaSB* const* __restrict A, float* __restrict Y_base, int ld_y,
                                         int valid_rows) {
  const __m512i mask0f = _mm512_set1_epi8(0x0F);
  const Q8CudaSB* a0 = A[0];
  const Q8CudaSB* a1 = (M > 1) ? A[1] : A[0];
  const Q8CudaSB* a2 = (M > 2) ? A[2] : A[0];
  const Q8CudaSB* a3 = (M > 3) ? A[3] : A[0];
  const Q8CudaSB* a4 = (M > 4) ? A[4] : A[0];
  const Q8CudaSB* a5 = (M > 5) ? A[5] : A[0];
  const Q8CudaSB* a6 = (M > 6) ? A[6] : A[0];
  const Q8CudaSB* a7 = (M > 7) ? A[7] : A[0];
  alignas(64) float streams[32][M][16]{};

  for (int sb_idx = 0; sb_idx < n_sb; ++sb_idx) {
    const Q4KPanelSB& sb = panel[sb_idx];
    const __m512 sign_bit = _mm512_set1_ps(-0.f);
    const __m512 d0_w = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb.d)));
    const __m512 neg_d1_w =
        _mm512_xor_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sb.dmin))), sign_bit);
    const int s_base = (sb_idx & 3) << 3;

    for (int g = 0; g < 8; ++g) {
      const __m512i p0 = load512(sb.qs[g][0]);
      const __m512i p1 = load512(sb.qs[g][1]);
      const __m512i p2 = load512(sb.qs[g][2]);
      const __m512i p3 = load512(sb.qs[g][3]);
      const __m512i w0 = _mm512_and_si512(p0, mask0f);
      const __m512i w1 = _mm512_and_si512(_mm512_srli_epi16(p0, 4), mask0f);
      const __m512i w2 = _mm512_and_si512(p1, mask0f);
      const __m512i w3 = _mm512_and_si512(_mm512_srli_epi16(p1, 4), mask0f);
      const __m512i w4 = _mm512_and_si512(p2, mask0f);
      const __m512i w5 = _mm512_and_si512(_mm512_srli_epi16(p2, 4), mask0f);
      const __m512i w6 = _mm512_and_si512(p3, mask0f);
      const __m512i w7 = _mm512_and_si512(_mm512_srli_epi16(p3, 4), mask0f);

      const __m512 sc_f =
          _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb.scales[g]))));
      const __m512 mn_f =
          _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sb.mins[g]))));
      const __m512 f_vec = _mm512_mul_ps(d0_w, sc_f);
      const __m512 m_vec = _mm512_mul_ps(neg_d1_w, mn_f);
      const int l = s_base + g;

#define FLYX_Q4K512_CU_ST(IDX, AP)                                                                               \
  do {                                                                                                           \
    const __m512 d32_f = _mm512_cvtepi32_ps(dot_sb32_512<Dot>(w0, w1, w2, w3, w4, w5, w6, w7, (AP)->q[g]));      \
    const __m512 dx = _mm512_set1_ps((AP)->d[g]);                                                                \
    const __m512 ds = _mm512_set1_ps((AP)->ds_sum[g]);                                                           \
    __m512 st = _mm512_load_ps(streams[l][IDX]);                                                                 \
    st = _mm512_fmadd_ps(d32_f, _mm512_mul_ps(dx, f_vec), st);                                                   \
    st = _mm512_fmadd_ps(ds, m_vec, st);                                                                         \
    _mm512_store_ps(streams[l][IDX], st);                                                                        \
  } while (0)

      FLYX_Q4K512_CU_ST(0, a0);
      if constexpr (M > 1) FLYX_Q4K512_CU_ST(1, a1);
      if constexpr (M > 2) FLYX_Q4K512_CU_ST(2, a2);
      if constexpr (M > 3) FLYX_Q4K512_CU_ST(3, a3);
      if constexpr (M > 4) FLYX_Q4K512_CU_ST(4, a4);
      if constexpr (M > 5) FLYX_Q4K512_CU_ST(5, a5);
      if constexpr (M > 6) FLYX_Q4K512_CU_ST(6, a6);
      if constexpr (M > 7) FLYX_Q4K512_CU_ST(7, a7);
#undef FLYX_Q4K512_CU_ST
    }

    ++a0;
    if constexpr (M > 1) ++a1;
    if constexpr (M > 2) ++a2;
    if constexpr (M > 3) ++a3;
    if constexpr (M > 4) ++a4;
    if constexpr (M > 5) ++a5;
    if constexpr (M > 6) ++a6;
    if constexpr (M > 7) ++a7;
  }

  for (int m = 0; m < M; ++m) {
    __m512 s[16];
    for (int i = 0; i < 16; ++i)
      s[i] = _mm512_add_ps(_mm512_load_ps(streams[2 * i][m]), _mm512_load_ps(streams[2 * i + 1][m]));
    for (int i = 0; i < 8; ++i) s[i] = _mm512_add_ps(s[2 * i], s[2 * i + 1]);
    for (int i = 0; i < 4; ++i) s[i] = _mm512_add_ps(s[2 * i], s[2 * i + 1]);
    for (int i = 0; i < 2; ++i) s[i] = _mm512_add_ps(s[2 * i], s[2 * i + 1]);
    store_rows16(_mm512_add_ps(s[0], s[1]), Y_base + size_t(m) * size_t(ld_y), valid_rows);
  }
}

// Un-repacked row-by-row Q4_K x Q8_K baseline on AVX-512 (BW or VNNI): 0 ULP identical to scalar & panel q8k_fast.
template <int M, class Dot>
FLYX_Q4K512_NOINLINE void unrepacked_q8k_512(const uint8_t* __restrict raw_row,
                                             const Q8KBlock* const* __restrict A, int n_sb, float* __restrict out) {
  const __m512i mask0f = _mm512_set1_epi8(0x0F);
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
      const __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qs_raw + h * 32));
      const __m512i q64 = _mm512_inserti64x4(_mm512_castsi256_si512(q32), _mm256_srli_epi16(q32, 4), 1);
      const __m512i w64 = _mm512_and_si512(q64, mask0f);
      const int g0 = 2 * h, g1 = 2 * h + 1;
      for (int m = 0; m < M; ++m) {
        const Q8KBlock& ax = A[m][sb];
        const __m512i a64 = load512(ax.qs + g0 * 32);
        const __m512i p = Dot::finish(Dot::step(_mm512_setzero_si512(), w64, a64));
        const __m256i p0 = _mm512_castsi512_si256(p);
        const __m256i p1 = _mm512_extracti64x4_epi64(p, 1);
        const __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(p0), _mm256_extracti128_si256(p0, 1));
        const __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p1, 1));
        const __m128i h0 = _mm_hadd_epi32(s0, s1);
        const __m128i h1 = _mm_hadd_epi32(h0, h0);
        const int32_t d0 = _mm_cvtsi128_si32(h1);
        const int32_t d1 = _mm_extract_epi32(h1, 1);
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
constexpr PanelQ8KTable make_panel_q8k_512(std::index_sequence<I...>) {
  return {&panel_q8k_512<int(I) + 1, Dot>...};
}
template <class Dot, size_t... I>
constexpr PanelCudaTable make_panel_cuda_512(std::index_sequence<I...>) {
  return {&panel_cuda_512<int(I) + 1, Dot>...};
}
template <class Dot, size_t... I>
constexpr UnrepackedQ8KTable make_unrepacked_q8k_512(std::index_sequence<I...>) {
  return {&unrepacked_q8k_512<int(I) + 1, Dot>...};
}

template <class Dot>
const IsaSet* build_avx512_set() {
  static constexpr PanelQ8KTable pq = make_panel_q8k_512<Dot>(std::make_index_sequence<kQ4KPanelMaxM>());
  static constexpr PanelCudaTable pc = make_panel_cuda_512<Dot>(std::make_index_sequence<kQ4KPanelMaxM>());
  static constexpr UnrepackedQ8KTable uq = make_unrepacked_q8k_512<Dot>(std::make_index_sequence<kQ4KPanelMaxM>());
  static constexpr IsaSet set{&pq, &pc, &uq};
  return &set;
}

}  // namespace
}  // namespace flyx::cuda::q4k_simd
