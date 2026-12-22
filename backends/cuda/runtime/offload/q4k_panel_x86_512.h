// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// AVX-512 BW / AVX-512 VNNI kernels for Q4_K 16-row panel GEMM/GEMV.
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

template <class Dot, size_t... I>
constexpr PanelCudaTable make_panel_cuda_512(std::index_sequence<I...>) {
  return {&panel_cuda_512<int(I) + 1, Dot>...};
}
template <class Dot>
const IsaSet* build_avx512_set() {
  static constexpr PanelCudaTable pc = make_panel_cuda_512<Dot>(std::make_index_sequence<kQ4KPanelMaxM>());
  static constexpr IsaSet set{&pc};
  return &set;
}

}  // namespace
}  // namespace flyx::cuda::q4k_simd
