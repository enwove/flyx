// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Builds without sm_120: no TMA prefill GEMM (gemm_tma.cu needs sm_120a).
#include <cstdlib>

#include "backends/cuda/kernels/gemm_internal.h"

namespace flyx::cuda {

bool gemm_tma_supported() { return false; }
int gemm_tma_blocks(int, int) { std::abort(); }
void gemm_tma(const bf16*, const bf16*, int, int, float*, int, int, bool, bf16*, cudaStream_t) { std::abort(); }

}  // namespace flyx::cuda
