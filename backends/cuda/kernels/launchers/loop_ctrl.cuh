// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The cross-pass loop controllers: a pass's and a round's (loop_ctrl.cu).
#pragma once

#include <cstddef>

#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

// Cross-pass loop gate controller prep and apply (ops/attnres/ref.h):
//   prep:  cat_out [rows, 2*H] = [rmsnorm(cur, 1e-6) | rmsnorm(msg, 1e-6)]
//   apply: out [rows, H] = cur - tanh(forget) * cur + tanh(gain) * msg  (out may alias cur)
//   apply_norm: fused prefill apply + downstream rmsnorm -> y (exact k_rmsnorm 512-thread sum order)
void loop_ctrl_prep(const float* cur, const float* msg, int rows, int H, float* cat_out, cudaStream_t st);
void loop_ctrl_prep_bf16(const float* cur, const float* msg, int rows, int H, bf16* cat_out, cudaStream_t st);
void loop_ctrl_apply(const float* cur, const float* msg, const float* gain, int ld_gain, const float* forget,
                     int ld_forget, int rows, int H, float* out, cudaStream_t st, bool fast = false);
void loop_ctrl_apply_norm(const float* cur, const float* msg, const float* gain, int ld_gain, const float* forget,
                          int ld_forget, const float* norm_w, float norm_offset, float norm_eps, int rows, int H,
                          float* y, int ldy, cudaStream_t st, bf16* abuf = nullptr);
// Option loop_ctrl_up_fuse (prompt passes): whether loop_ctrl_up_apply gives gemm's bits for this up projection (gemm
// takes k_gemm_tc for it: more than 16 rows, not a round's; rank % 32 == 0, up to 128; H % 64 == 0).
bool loop_ctrl_up_apply_takes(const float* gate, const bf16* W, const float* cur, const float* msg, const float* out,
                              int rank, int rows, int H, const Launch& L);
// The up projection gate [rows][rank] -> gain | forget (W: the stacked bf16 [2 H][rank]) and loop_ctrl_apply in one
// kernel: out [rows][H] (may alias cur), the bits of gemm + loop_ctrl_apply.
void loop_ctrl_up_apply(const float* gate, const bf16* W, int rank, const float* cur, const float* msg, int rows,
                        int H, float* out, cudaStream_t st);
// loop_ctrl_apply_norm's norm on rows v [rows][H] the apply already wrote: its bits.
void loop_ctrl_norm_rows(const float* v, const float* norm_w, float norm_offset, float norm_eps, int rows, int H,
                         float* y, int ldy, cudaStream_t st, bf16* abuf = nullptr);
// The unit-RMS rows (eps 1e-6) of n inputs src[i] [rows][H] in bf16 planes dst[i] [rows][H], each
// loop_ctrl_prep_bf16's half of its input: controllers that share an input share its plane.
struct LoopPlanes {
  const float* src[2 * kLoopCtrls] = {};
  bf16* dst[2 * kLoopCtrls] = {};
};
void loop_ctrl_prep_planes(const LoopPlanes& p, int n, int rows, int H, cudaStream_t st);
// The same controllers as rounds run them (ops/attnres/ref.h loop_control): up to kLoopGates of them over the same
// rows in two launches (an attention block's q, k and v at once), with float32 inputs, weights and sums:
//   gate = down . [rmsnorm(cur, 1e-6) | rmsnorm(msg, 1e-6)]            [rank]
//   out  = cur - tanh(forget . gate) * cur + tanh(gain . gate) * msg   [H]
// A gate output is a block's 128 threads, each its inputs 128 apart in order, then the block's tree (cur's half and
// msg's half apart, each times its norm's scale); an output a warp, its lanes 32 of the rank apart, then their tree.
// A row has the same bits whatever rows and controllers run with it, and whatever outputs a gate block takes
// (loop_gate_outs).  out may be its own controller's cur; no controller's out may be another's cur or msg.  The two
// kernels are programmatic dependents of the kernels before them where L's options say (pdl): in their 8-element
// forms (H and rank multiples of 8, the rank no more than 128, aligned) they ask for their weights before they wait.
constexpr int kLoopGates = 3;
struct LoopGate {
  const float *cur = nullptr, *msg = nullptr;  // [rows][H]
  RoundWeight down, gain, forget;              // [rank][2 H], [H][rank], [H][rank]
  float* out = nullptr;                        // [rows][H]
};
// Floats of scratch a row of one controller takes: the down projection's two half sums an output, the two norms'
// sums of squares.
__host__ __device__ constexpr size_t loop_row_floats(int rank) { return 2 * size_t(rank) + 2; }
// scratch: n * rows * loop_row_floats(rank) floats.
void loop_control(const LoopGate* g, int n, int rows, int H, int rank, float* scratch, const Launch& L);
// The outputs a block of loop_control's gate kernel takes for `rows` rows of `n` controllers of this rank (down_f32:
// a controller's down matrix is in float32), 1, 2 or 4, as loop_control launches it: KernelOptions::loop_gate_outs
// where it names a count; else by the products rows * n from which a block takes two and four outputs
// (KernelOptions::loop_gate_two and loop_gate_four: the GPU's own table's, loop_gate_two and loop_gate_four in
// variants/<arch>/tables/<sku>.toml), where neither names a count two for several controllers on four rows and
// more, else one, and of either rule two at most with a down matrix in float32.  No more outputs than the rank.
int loop_gate_outs(const Launch& L, int rows, int n, int rank, bool down_f32);

}  // namespace flyx::cuda
