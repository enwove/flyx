// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// AVX-VNNI (VEX 256-bit vpdpbusd) kernels for Q4_K 16-row panel GEMM/GEMV.
// Built for AVX2 + FMA + F16C + AVX-VNNI (CMakeLists.txt); returns null where compiler lacks AVX-VNNI.
#include "backends/cuda/runtime/offload/q4k_panel_simd.h"

#ifdef FLYX_COLD_X86
#if defined(__AVXVNNI__) || (defined(_MSC_VER) && !defined(__clang__) && _MSC_VER >= 1930)
#include "backends/cuda/runtime/offload/q4k_panel_x86.h"

namespace flyx::cuda::q4k_simd {
namespace {

struct Vnni256 {
  static constexpr bool kWideProducts = true;  // int32 sums of four products: unsigned operands up to 255
  static FLYX_Q4K_INLINE __m256i step(__m256i acc, __m256i u, __m256i s) {
    return _mm256_dpbusd_avx_epi32(acc, u, s);
  }
  static FLYX_Q4K_INLINE __m256i combine(__m256i a, __m256i b) { return _mm256_add_epi32(a, b); }
  static FLYX_Q4K_INLINE __m256i finish(__m256i acc) { return acc; }
};

}  // namespace

const IsaSet* avxvnni_set() { return build_avx2_set<Vnni256>(); }

}  // namespace flyx::cuda::q4k_simd
#else
namespace flyx::cuda::q4k_simd {
const IsaSet* avxvnni_set() { return nullptr; }
}  // namespace flyx::cuda::q4k_simd
#endif
#endif
