// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cold_q8.cpp's AVX-512 BW kernels (vpmaddubsw + vpmaddwd sums), built for AVX-512 F/BW/DQ/VL (cold_simd.h).
#include "backends/cuda/runtime/offload/cold_simd.h"

#ifdef FLYX_COLD_X86
#include "backends/cuda/runtime/offload/cold_q8_x86_512.h"

namespace flyx::cuda::cold_simd {
const Q8Set* q8_avx512() { return avx512_set<MaddDot512>(); }
}  // namespace flyx::cuda::cold_simd
#endif
