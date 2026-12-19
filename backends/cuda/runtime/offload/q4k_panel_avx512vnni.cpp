// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// AVX-512 VNNI (EVEX 512-bit vpdpbusd) kernels for Q4_K 16-row panel GEMM/GEMV.
// Built for AVX-512 F/BW/DQ/VL + VNNI (CMakeLists.txt); returns null where compiler lacks AVX-512 VNNI.
#include "backends/cuda/runtime/offload/q4k_panel_simd.h"

#ifdef FLYX_COLD_X86
#if defined(__AVX512VNNI__) || (defined(_MSC_VER) && !defined(__clang__))
#include "backends/cuda/runtime/offload/q4k_panel_x86_512.h"

namespace flyx::cuda::q4k_simd {
namespace {

struct Vnni512 {
  static FLYX_Q4K512_INLINE __m512i step(__m512i acc, __m512i u, __m512i s) {
    return _mm512_dpbusd_epi32(acc, u, s);
  }
  static FLYX_Q4K512_INLINE __m512i combine(__m512i a, __m512i b) { return _mm512_add_epi32(a, b); }
  static FLYX_Q4K512_INLINE __m512i finish(__m512i acc) { return acc; }
};

}  // namespace

const IsaSet* avx512vnni_set() { return build_avx512_set<Vnni512>(); }

}  // namespace flyx::cuda::q4k_simd
#else
namespace flyx::cuda::q4k_simd {
const IsaSet* avx512vnni_set() { return nullptr; }
}  // namespace flyx::cuda::q4k_simd
#endif
#endif
