// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cold_q8.cpp's AVX2 kernels (vpmaddubsw + vpmaddwd sums), built for AVX2 with FMA and F16C (cold_simd.h).
#include "backends/cuda/runtime/offload/cold_simd.h"

#ifdef FLYX_COLD_X86
#include "backends/cuda/runtime/offload/cold_q8_x86.h"

namespace flyx::cuda::cold_simd {

const Q8Set* q8_avx2() { return avx2_set<MaddDot>(); }

}  // namespace flyx::cuda::cold_simd
#endif
