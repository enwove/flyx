// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Per-row INT8 prefill GEMM (sm_120a, gemm_i8_row_tma.cu): y = A W^T with one float32 scale a row of A and one a row
// of W, so the whole of K adds up exactly in int32 on the tensor cores and each output is scaled once in the epilogue;
// and the kernels that put A and W in that form (from Q8_0's codes and scales, or from float32 rows).  Kept apart from
// launchers/gemm.cuh so its users alone rebuild.
#pragma once

#include <cstdint>

#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

// Whether this GPU runs gemm_i8_row_tma / gemm_i8_row_tma_bf16 (compute capability 12.0 exactly, the driver's tensor
// map encoder, the kernels' shared memory).  Per device, probed once.
bool gemm_i8_row_tma_supported();

// Whether a prompt pass's GEMM on Q8_0 weights W (rows of K values; more than 16 rows, not a round's) runs on the
// per-row INT8 kernels: by W's shape (gemm_i8_row_takes), the options and the GPU alone, never the pass's rows, so a
// row's bits are its layer's whatever its pass's width (numerics.md, class K).  staged: on rows blocks_stage left in
// q8, whose per-row form goes past them where q8 holds 2K + 4 bytes a row of the scratch's (Scratch::pass_rows).  A
// query.
bool gemm_blocks_i8_row_takes(const BlockMat& W, int K, bool staged, const Launch& L);
// The scratch's room a prompt pass's per-row INT8 GEMM may write past its rows (W's per-row form, its split's sums),
// [lo, hi): from past q8_scale's scales (staged rows: their scales are read), or from q8_scale itself (rows that come
// to per-row INT8 another way, whose GEMMs never read it), to the end of run_sums or glu, within the target's own
// budget (Gate 4); none where the scratch has no prompt pass's areas.
struct I8RowRoom {
  uintptr_t lo = 0, hi = 0;
};
I8RowRoom i8_row_room(const Scratch& sc, bool past_q8_scale);
// A pass's rows for a GEMM that takes them in int8: the codes [rows][K] and, blocks, a scale every 256 values
// [rows][i8_block_scales(K)] (gemm_i8_block_tma.cuh; K a multiple of 256), else one a row [rows].  Empty: the GEMM does
// not take them so.
struct I8Rows {
  int8_t* q = nullptr;
  float* scale = nullptr;
  bool blocks = false;
  explicit operator bool() const { return q != nullptr; }
};
// Whether W's prompt passes run on the int8 block GEMM (gemm_i8_block_takes, option i8_block): by its type and K, the
// options and the GPU alone, never a pass's rows, as gemm_blocks_i8_row_takes.
bool i8_block_weights(const KernelOptions& o, const BlockMat& W, int K);
// Whether gemm_blocks takes `rows` float32 rows of width K straight to INT8 for W, `runs` weights that lie one under
// the other, and where in L.scratch: past 16 rows, not a round's, where q8 holds K values a row of the scratch's
// (Scratch::pass_rows) under the target-only scratch bounds.  A scale a row for one run gemm_blocks_i8_row_takes takes;
// a scale every 256 values for runs that are all i8_block_weights.
I8Rows gemm_blocks_i8_rows(const BlockMat* W, int runs, int K, int rows, const Launch& L);
// That path's GEMM on rows a (gemm_blocks_i8_rows' for these weights) that i8_quant wrote, or a kernel that read x for
// something else: the same bits.
void gemm_blocks_i8(const BlockMat* W, int runs, int K, const I8Rows& a, float* y, int ldy, int rows, bool accumulate,
                    const Launch& L);
// gemm_blocks_staged's: blocks_stage's rows in q8 and q8_scale to their per-row form (i8_row_repack_a_q8_0), then the
// GEMM into y (= or +=) or, y16 given, rounded once to bf16 into y16.  false (nothing launched): no more than 16 rows,
// a round's, or weights gemm_blocks_i8_row_takes(W, K, true, L) does not take.
bool gemm_blocks_i8_row_q8(const BlockMat& W, int K, float* y, bf16* y16, int ldy, int rows, bool accumulate,
                           const Launch& L);

// ---- Q8_0 -> per-row INT8 (one pass over the codes) ----
// A row's per-row scale d = max over its blocks of |block scale|, and each code q' = rn(q * (s_b * rn(1 / d))) (each
// product rounded to nearest, ties to even), so |q'| <= |q| (|s_b / d| <= 1 to within one rounding): no code
// overflows int8 and nothing is read twice.  A zero row (d = 0) gives zero codes.  K a multiple of 32; one warp a row,
// 128 or 512 bytes a warp step; codes in and out 16-byte aligned.  false (nothing launched): the shape or alignment is
// not taken, or this build has no sm_120a kernels.
//
// W [N][K] Q8_0 codes, w_scale [N][K / 32] binary16 -> W_out [N][K] int8, w_row_scale [N].
bool i8_row_repack_w_q8_0(const uint8_t* W, const uint16_t* w_scale, int N, int K, int8_t* W_out, float* w_row_scale,
                          cudaStream_t st);
// A [M][K] codes, a_scale [M][K / 32] float32 (blocks_stage's layout) -> A_out [M][K], a_row_scale [M].  In place is
// safe (A_out == A): a row is one warp's, which reads all of its block scales before any code and then reads and
// writes each lane's own bytes only.  A_out must otherwise not overlap A, and a_row_scale must not overlap a_scale.
bool i8_row_repack_a_q8_0(const int8_t* A, const float* a_scale, int M, int K, int8_t* A_out, float* a_row_scale,
                          cudaStream_t st);
// x [M][K] float32 -> out [M][K] int8 with one scale a row: d = q8_scale_of(max |x|) (that magnitude / 127 to
// nearest) and q = q8_of(x, d) (rn(x / d), clamped to +-127; non-finite values 0), k_stage_q8's rounding with one
// group a row.  K a multiple of 4, x 16-byte aligned, out 4-byte aligned; out must not overlap x.  32 to 256
// threads a row by K.
bool i8_row_quant_f32(const float* x, int M, int K, int8_t* out, float* row_scale, cudaStream_t st);

// ---- a pass's float32 rows in int8 (I8Rows) ----
// The rows x [rows][ldx] so: i8_row_quant_f32's rounding on each row, or on each 256 values of one.
void i8_quant(const float* x, int ldx, int rows, int K, const I8Rows& out, const Launch& L);
// rmsnorm's rows, and swiglu's of a gated activation (no RELU2, not exact), straight to that form: i8_quant's bytes on
// the float32 rows those write, which these keep in registers.  out.q 4-byte aligned; x, w and gu 16-byte aligned, n,
// I, ldx and ld multiples of 4, n <= 8,192, I <= 32,768.  false (nothing launched): a shape or alignment not taken, or
// this build has no sm_120a kernels.
bool rmsnorm_i8(const float* x, int ldx, const float* w, float offset, float eps, int rows, int n, const I8Rows& out,
                const Launch& L);
bool swiglu_i8(const float* gu, int ld, int I, int rows, int act, const I8Rows& out, const Launch& L);

// ---- the GEMM ----
// y [M][ldy] (= or +=) a_row_scale[m] w_row_scale[n] sum_k A[m][k] W[n][k]: the sum exact in int32 (K <= 131,008:
// 16384 K fits), converted to float32 to nearest and multiplied by rn(a_row_scale * w_row_scale), rounded once; the
// same bits whatever the tile, the grid or the GPU's SM count.  Persistent, warp-specialized: a TMA producer warp
// (64-byte swizzle, 4 stages of 64 values of K, one mbarrier ring across all of a CTA's tiles) beside 8 consumer warps
// (128 x 256 tiles, 1 CTA/SM) or 4 (64 x 128 tiles, 2 CTAs/SM).  K a multiple of 64; A, W 16-byte aligned.  tile: 0
// the wave estimate's choice, 128 or 64 to force one (tests, benchmarks).  false (nothing launched): the shape, the
// alignment or the GPU is not taken.
bool gemm_i8_row_tma(const int8_t* A, const float* a_row_scale, const int8_t* W, const float* w_row_scale, int N, int K,
                     float* y, int ldy, int M, bool accumulate, cudaStream_t st, int tile = 0);
// The same products and bits on W's Q8_0 codes and binary16 block scales as they are (W [N][K], w_scale [N][K / 32],
// 4-byte aligned), into y (= or +=) or, y16 given, rounded once to bf16 into y16 (never onto it): 64 x 128 tiles, or
// 128 x 128 from 256 rows where K is 1024 or more, whose consumers take W's per-row scales and convert each fragment of
// W's codes in registers as i8_row_repack_w_q8_0 converts them, so W is read once.  Where the tiles leave SMs idle, K
// runs on CTAs of their own and their int32 sums meet in `split`: the same bits however K is split (into none where
// split has no room).  splits: 0 the launcher's choice, else that many runs (false where split cannot hold them); tile:
// 0 the launcher's choice, 64 or 128 to force one (tests, benchmarks).
struct I8RowSplit {
  void* parts = nullptr;  // 16-byte aligned: 32 or 64 KiB a run of a tile (its 64 or 128 x 128 int32 sums)
  size_t parts_bytes = 0;
  int* counts = nullptr;  // four a tile, zero before the call; each call leaves them zero
  int count_n = 0;
};
bool gemm_i8_row_tma_q8w(const int8_t* A, const float* a_row_scale, const uint8_t* W, const uint16_t* w_scale, int N,
                         int K, float* y, bf16* y16, int ldy, int M, bool accumulate, const I8RowSplit& split,
                         cudaStream_t st, int splits = 0, int tile = 0);
// The same products rounded once to bf16 (to nearest) into y16 [M][ld_y], never onto it.
bool gemm_i8_row_tma_bf16(const int8_t* A, const float* a_row_scale, const int8_t* W, const float* w_row_scale, bf16* y16,
                          int ld_y, int M, int N, int K, cudaStream_t st, int tile = 0);

// A Hyper-Connection's down/inject projection and hc_down_split on it: W [rank + streams][K] in Q8_0 codes and block
// scales (w_scale [rank + streams][K / 32]; rank rows first, then the inject rows), and val[r][c] the product
// gemm_i8_row_tma rounds.  For c < rank: act = silu(val / streams) (k_hc_down_split's arithmetic) into act_f32
// [M][rank] if given, and into act_i8 [M][rank] with act_row_scale [M] if given, as i8_row_quant_f32 would quantize
// act_f32's rows.  For c < streams: inject_out [M][streams] = val[r][rank + c], if given.  rank 256, 1 <= streams <= 8;
// K a multiple of 64; A, W 16-byte aligned, act_i8 4-byte aligned.  Where gemm_i8_row_tma_q8w's tiles fit one wave of
// the GPU's SMs, or w_row is null, that GEMM into proj [M][rank + streams] and the split on its rows after it; else W's
// per-row form into w_row (16-byte aligned) and w_row_scale, and the fused tile (one 10-warp CTA an SM over 128-row
// tiles of all rank + streams columns, A read once): the same bits.  split's parts may lie over w_row: one way reads
// one of them.  route: 0 the launcher's choice, 1 the fused tile, 2 the GEMM and the split (tests, benchmarks).  false
// (nothing launched): the shape, the alignment or the GPU is not taken, no act output is given, or the way chosen has
// nowhere to write (no proj; route 1, no w_row).
bool gemm_i8_row_tma_hc_down(const int8_t* A, const float* a_row_scale, const uint8_t* W, const uint16_t* w_scale,
                             int rank, int streams, int K, int8_t* w_row, float* w_row_scale, float* proj,
                             const I8RowSplit& split, float* act_f32, int8_t* act_i8, float* act_row_scale,
                             float* inject_out, int M, cudaStream_t st, int route = 0);

}  // namespace flyx::cuda
