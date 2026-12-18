// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cold_q8.cpp's AVX-512 kernels with AVX-512 VNNI's vpdpbusd for their 4-product sums, built for AVX-512 F/BW/DQ/VL and
// VNNI (cold_simd.h).  A compiler without AVX-512 VNNI gives no set (null): the BW one then serves.
#include "backends/cuda/runtime/offload/cold_simd.h"

#ifdef FLYX_COLD_X86
#if defined(__AVX512VNNI__) || (defined(_MSC_VER) && !defined(__clang__))
#include "backends/cuda/runtime/offload/cold_q8_x86_512.h"

namespace flyx::cuda::cold_simd {
namespace {
struct VnniDot512 {
  static constexpr bool kInt32 = true;
  static FLYX_SIMD_INLINE __m512i sum4(__m512i u, __m512i s) {
    return _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, s);
  }
};
}  // namespace

const Q8Set* q8_avx512_vnni() { return avx512_set<VnniDot512>(); }
}  // namespace flyx::cuda::cold_simd
#else
namespace flyx::cuda::cold_simd {
const Q8Set* q8_avx512_vnni() { return nullptr; }
}  // namespace flyx::cuda::cold_simd
#endif
#endif
