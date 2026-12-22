// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Block Attention Residuals: a row mixed over the residual states before it (attn_res.cu; host-memory rows by pointer:
// attn_res_paged.h).
#pragma once

#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

// The states a mix reads at most, the bank's blocks and the current one (attn_res_mix, shortconv_res_mix_norm); a load
// checks it before it allocates (kernel_limits).
constexpr int kAttnResMaxStates = 64;

// Block Attention Residuals depth-wise mixing (ops/attnres/ref.h):
//   bank [n_blocks, rows, H] (may be null when n_blocks == 0), cur [rows, H], queries [n_queries, H]
//   -> out [n_queries, rows, H] (query-major so each query's output is contiguous [rows, H]).
// lean (option attn_res_lean, passes of more than 16 rows): groups of four queries the same bits from a kernel that
// fits two blocks an SM.
void attn_res_mix(const float* bank, int n_blocks, const float* cur, const float* queries, int n_queries, int rows,
                  int H, float* out, cudaStream_t st, bool lean = false);

}  // namespace flyx::cuda
