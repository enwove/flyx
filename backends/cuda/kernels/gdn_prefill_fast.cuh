// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Fused prefill storage for gated delta products and wide gated delta net passes. The latter can write
// Q8_0 in-projection rows in bf16 (q8_tma) and keep q and k in bf16 between convolution and the chunked
// recurrence (the rounding the chunk kernels' products take anyway).
// Kept apart from launchers/gdn.cuh so its users alone rebuild.
#pragma once

#include <cstddef>

#include "backends/cuda/kernels/launchers/gdn.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

// Float offsets in the prefill set the two fused launches of a gated delta product share (gdp_conv_prep writes it,
// gdp_chunk reads it), which holds the updates `pseudo` has rows for.  Only the keys, values and betas need a row an
// update; q and the keys are bf16 planes, as the scan takes them, each 16-byte aligned.
struct GdpPackedLayout {
  size_t v, q, k, beta, g, floats;
};
inline GdpPackedLayout gdp_packed_rows(const GdnBufs& pseudo) {
  const GdnDims& d = pseudo.d;
  const size_t tokens = size_t(pseudo.rows_cap / kGdpUpdates), rows = tokens * kGdpUpdates, kd = size_t(d.nk) * d.dk;
  const auto bf16_span = [](size_t count) { return (count + 7) / 8 * 4; };
  GdpPackedLayout p;
  p.v = pseudo.o_v();
  p.q = (p.v + rows * d.nv * d.dv + 3) / 4 * 4;
  p.k = p.q + bf16_span(tokens * kd);
  p.beta = p.k + bf16_span(rows * kd);
  p.g = p.beta + rows * d.nv;
  p.floats = p.g + tokens * d.nv;
  return p;
}

// ---- Q8_0 GEMM with bf16 outputs (sm_120a; KernelOptions::q8_tma) ----
// y16 [M][ld_y] = bf16(A W^T): gemm_q8_0_tma's float32 sums at the same runs (not onto y), each rounded once to
// nearest as it is stored.  false (nothing launched): the shape, the alignment or the GPU is not taken.  tile: as
// gemm_q8_0_tma's (0 the wave estimate's; 64 or 128 for tests).
bool gemm_q8_0_tma_bf16(const int8_t* A, const float* a_scale, const uint8_t* W, const uint16_t* w_scale, bf16* y16,
                        int ld_y, int M, int N, int K, int runs, cudaStream_t st, int tile = 0);
// Whether gemm_blocks_staged_q8_0_bf16 takes W on `rows` rows (a pass of more than 16 rows, Q8_0 weights with 8-bit
// inputs, option q8_tma, K in whole windows, the TMA kernel's alignment and GPU).  A query: no launch.
bool gemm_blocks_q8_0_bf16_takes(const BlockMat& W, int K, int rows, const Launch& L);
// The rows blocks_stage (or a producer's 8-bit staging) left in the scratch on W into y16, rounded to bf16: the bits
// of gemm_blocks_staged (every route of a Q8_0 pass gives them) followed by round_rows_bf16.  false (nothing
// launched) where gemm_blocks_q8_0_bf16_takes says no.
bool gemm_blocks_staged_q8_0_bf16(const BlockMat& W, int K, bf16* y16, int ld_y, int rows, const Launch& L);

// ---- q and k in bf16 between the convolution and the chunked recurrence ----
// gdn_conv_prep (either input type) writing the normalised q and k as bf16 into the first half of their float32
// regions (bufs.o_qn(), bufs.o_kn(): the same offsets, half the bytes), each value the float32 one rounded to nearest;
// v, beta and g in float32 as gdn_conv_prep writes them.  Read only by gdn_chunk_in16.  false (nothing launched) where
// gdn_conv_prep would refuse the pass.
bool gdn_conv_prep_out16(const float* mixed, int ld_mixed, const float* b, const float* a, int ld_ba,
                         const float* conv_w, float* win, size_t win_stride, int win_sel, int win_out_sel,
                         GdnBufs bufs, int bufs_sel, const float* A_log, const float* dt_bias, const DevParams* P,
                         int rows, cudaStream_t st, int snap_sel = -1, int snap_row = -1, int r_step = 0);
bool gdn_conv_prep_out16(const bf16* mixed, int ld_mixed, const bf16* b, const bf16* a, int ld_ba,
                         const float* conv_w, float* win, size_t win_stride, int win_sel, int win_out_sel,
                         GdnBufs bufs, int bufs_sel, const float* A_log, const float* dt_bias, const DevParams* P,
                         int rows, cudaStream_t st, int snap_sel = -1, int snap_row = -1, int r_step = 0);
// Whether gdn_chunk (and gdn_chunk_in16, gdn_chunk_all16) take this pass: gdn_chunk's every condition, checked before
// anything is written, so a caller that writes bf16 q and k (or v) only where this holds never needs the float32
// recurrence on them.
bool gdn_chunk_fits(const float* S, size_t s_stride, const GdnBufs& bufs, const float* out, int rows);
// gdn_chunk on gdn_conv_prep_out16's bf16 q and k: the same bits as gdn_chunk on gdn_conv_prep's float32 ones (both
// round q and k to bf16 before every product).  false (nothing launched) where gdn_chunk_fits says no.
bool gdn_chunk_in16(float* S, size_t s_stride, int sel, GdnBufs bufs, const DevParams* P, int pos0, float* out,
                    int rows, cudaStream_t st, int snap_sel = -1, int snap_row = -1);

// ---- q, k, v and O in bf16, the scan's state a warp's alone ----
// gdn_conv_prep_out16 (bf16 rows) writing v as bf16 [rows][nv dv] into the first half of its float32 region too
// (bufs.o_v(): the same offset, half the bytes), each value the float32 one rounded once to nearest.  Read only by
// gdn_chunk_all16.  false (nothing launched) where gdn_conv_prep would refuse the pass.
bool gdn_conv_prep_all16(const bf16* mixed, int ld_mixed, const bf16* b, const bf16* a, int ld_ba,
                         const float* conv_w, float* win, size_t win_stride, int win_sel, int win_out_sel,
                         GdnBufs bufs, int bufs_sel, const float* A_log, const float* dt_bias, const DevParams* P,
                         int rows, cudaStream_t st, int snap_sel = -1, int snap_row = -1, int r_step = 0);
// gdn_chunk_in16 on gdn_conv_prep_all16's rows (bf16 q, k and v), its scan warp by warp: each warp holds the
// float32 state of 8 value columns over all 128 key dims in registers and computes every product of those columns
// itself (K S^T, Q S^T, T Y, A U, K^T (f U)), so a chunk takes one barrier (its inputs staged, double-buffered).  The
// products' operands are rounded to bf16 as gdn_chunk_in16 rounds them and summed over k in the same order; the
// differences are v's rounding (once, before the scan) and the zero blocks of T and A left out.  O as bf16
// [rows][nv dv] in the first half of out16's float32 buffer, each float32 value rounded once to nearest; the state
// and the snapshot in float32.  false (nothing launched) where gdn_chunk_fits says no.
bool gdn_chunk_all16(float* S, size_t s_stride, int sel, GdnBufs bufs, const DevParams* P, int pos0, bf16* out16,
                     int rows, cudaStream_t st, int snap_sel = -1, int snap_row = -1);
// Whether gdn_gated_norm_split_o16 takes these dims (dv a multiple of 32 up to 128: one warp a row's head).
bool gdn_gated_norm_o16_takes(const GdnDims& d);
// gdn_gated_norm_split (bf16 z) on gdn_chunk_all16's bf16 O: one warp a (row, head), no barrier; on the converted
// O values, the bits gdn_gated_norm_split writes from float32 O holding them (the same sums in the same order).
void gdn_gated_norm_split_o16(const bf16* o16, const bf16* z, int ld_z, const float* w, float eps, int rows, GdnDims d,
                              const Launch& L, bool q8 = false);
// Whether gdn_gated_norm_split_o16_row_i8 takes these dims and scratch: fused prefill (> FLYX_MAX_ROWS, not a
// round), dv in {32, 64, 96, 128}, 1 <= nv <= 64, and L.scratch q8 + row_scale sized for rows * nv * dv.
bool gdn_gated_norm_o16_row_i8_takes(const GdnDims& d, int rows, const Launch& L);
// k_gdn_gated_norm_o16 fused with per-row INT8 output into L.scratch->q8 [rows][nv * dv] and
// L.scratch->row_scale [rows] (1 CTA/row, 512 threads = 16 warps, zero q8_scale writes).
void gdn_gated_norm_split_o16_row_i8(const bf16* o16, const bf16* z, int ld_z, const float* w, float eps, int rows,
                                     GdnDims d, const Launch& L);

}  // namespace flyx::cuda
