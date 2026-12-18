// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cold_q8.cpp's AVX2 kernels with AVX-VNNI's vpdpbusd (VEX, 256-bit) for their 4-product sums, built for AVX2 with FMA,
// F16C and AVX-VNNI (cold_simd.h).  A compiler without AVX-VNNI gives no set (null): the AVX2 one then serves.
#include "backends/cuda/runtime/offload/cold_simd.h"

#ifdef FLYX_COLD_X86
#if defined(__AVXVNNI__) || (defined(_MSC_VER) && !defined(__clang__) && _MSC_VER >= 1930)
#include "backends/cuda/runtime/offload/cold_q8_x86.h"

namespace flyx::cuda::cold_simd {
namespace {
// vpdpbusd: four unsigned x signed byte products and the lane, in 32 bits (never saturates).
struct VnniDot {
  static constexpr bool kInt32 = true;
  static FLYX_SIMD_INLINE __m256i sum4(__m256i u, __m256i s) {
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
  }
};
}  // namespace

const Q8Set* q8_avxvnni() { return avx2_set<VnniDot>(); }

}  // namespace flyx::cuda::cold_simd
#else
namespace flyx::cuda::cold_simd {
const Q8Set* q8_avxvnni() { return nullptr; }
}  // namespace flyx::cuda::cold_simd
#endif
#endif
