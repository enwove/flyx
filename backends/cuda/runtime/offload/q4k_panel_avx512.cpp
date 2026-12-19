// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// AVX-512 BW kernels (vpmaddubsw + vpaddw + vpmaddwd) for Q4_K 16-row panel GEMM/GEMV.
// Built for AVX-512 F/BW/DQ/VL (CMakeLists.txt); no dynamic initializers.
#include "backends/cuda/runtime/offload/q4k_panel_simd.h"

#ifdef FLYX_COLD_X86
#include "backends/cuda/runtime/offload/q4k_panel_x86_512.h"

namespace flyx::cuda::q4k_simd {

const IsaSet* avx512_set() { return build_avx512_set<Madd512>(); }

}  // namespace flyx::cuda::q4k_simd
#endif
