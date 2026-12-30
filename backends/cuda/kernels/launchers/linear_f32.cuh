// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Linears in float32 with exact weights: small projections and routers (linear_f32.cu).
#pragma once

#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

// A sparse MoE's router of more than 128 outputs as rounds run it: y[r][n] = sum_k W[n][k] x[r][k], linear_f32's sums
// (below: an output a warp) bit for bit from a kernel that is a programmatic dependent of the kernel before it where
// L's options say (pdl): with 8-element chunks (K a multiple of 8, aligned) a lane asks for the weights of its chunks
// at once, before it waits for the rows.  On 128 outputs or fewer its sums are not linear_f32's (eight warps an
// output there): gemm_router leaves those routers to linear_f32.
void router_f32(const float* x, int ldx, RoundWeight W, int N, int K, float* y, int ldy, int rows, const Launch& L);
// y[r][n] (+)= sum_k W[n][k] x[r][k] with the exact float32 values of W [N][K] (a sparse MoE's router, an
// attention sink, a dynamic-tap projection, as rounds run them): an output a warp, its lanes 32 values of K apart in
// order, then their tree; where N <= 128 an output 8 warps, each every 8th run of K, their trees summed in order.  A
// row has the same bits whatever rows run with it.
void linear_f32(const float* x, int ldx, RoundWeight W, int N, int K, float* y, int ldy, int rows, bool accumulate,
                cudaStream_t st, const Launch* L = nullptr);
// A prefill pass's float32 linear of any N (the routers of up to 128 experts moe_route_pass takes, and theirs with
// fusion=0): ops::linear on W as linear_f32 reads it, a row's bits the same in a pass of any length (numerics.md K), not
// linear_f32's.
void linear_f32_pass(const float* x, int ldx, RoundWeight W, int N, int K, float* y, int ldy, int rows, bool accumulate,
                     cudaStream_t st);
// A prefill pass's float32 linear of more than 128 outputs whose weights are all bf16 values (NemoChonk's routers) on
// bf16 tensor cores: each float32 input goes in as two bf16 parts, their sum within 2^-17 of it, into float32 sums, a
// row's bits the same in a pass of any length (numerics.md K), not linear_f32_pass's.  router_f32_pass_takes:
// whether it reads this weight and these rows (K a multiple of 32, aligned), whatever the pass's length.
bool router_f32_pass_takes(const float* x, int ldx, RoundWeight W, int N, int K);
void router_f32_pass(const float* x, int ldx, RoundWeight W, int N, int K, float* y, int ldy, int rows,
                     const Launch& L);

}  // namespace flyx::cuda
