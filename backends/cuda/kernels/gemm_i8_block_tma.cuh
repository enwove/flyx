// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A prompt pass's GEMM on GGML's k- and i-quants with both operands in int8 (sm_120a, gemm_i8_block_tma.cu): a scale
// every 256 values of K, the block these types store.  One kernel reads the file's blocks, turns them into int8 beside
// its tensor cores and multiplies: no decoded copy of the weights in memory, and a row's bits are the same in a pass of
// any width.
#pragma once

#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

constexpr int kI8Block = 256;
// The scales a row of K values takes: one a block, padded to whole 16 bytes (a TMA box's row).
__host__ __device__ constexpr int i8_block_scales(int K) { return (K / kI8Block + 3) & ~3; }

// Whether the GEMM takes weights of this type at K inputs on this GPU (compute capability 12.0, the driver's tensor map
// encoder, the kernels' shared memory; probed once a device).  By the weights and the GPU alone, never a pass's rows.
bool gemm_i8_block_takes(int dtype, int K);

// y [rows][ldy] (= or +=) the sum over K's blocks j, in order, of fma(int32 sum over the block, a_scale[r][j] d[n][j]):
// a block's 256 products are exact in int32 and converted to float32 to nearest.  A [rows][K], a_scale
// [rows][i8_block_scales(K)], both 16-byte aligned.  W's block has d = q8_scale_of(its largest |weight|) and, for a
// weight f q + m (q its int8 code, f and m its sub-group's factors), the int8 value floor((q S + M) / 256 + 1/2) with
// S = 2 rint(128 f / d) and M = 2 rint(128 m / d): 1/256 of a step of the exact quotient a unit of q, so that one
// integer multiplication rounds two weights.  The same bits whatever the shape of the tiles (shape: 0 the launcher's
// choice, 256 or 128 rows to force one in tests), the grid or the pass's rows.
void gemm_i8_block_tma(const int8_t* A, const float* a_scale, const BlockMat& W, int K, float* y, int ldy, int rows,
                       bool accumulate, const Launch& L, int shape = 0);

}  // namespace flyx::cuda
