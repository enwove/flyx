// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Hyper-Connection launchers of fused prefill passes (more than FLYX_MAX_ROWS rows, never a round): the streams in
// bf16 (ResState::hc_wide16, regions/layers.cpp hc_wide16_pass), one CTA a row for the scatter + per-stream norm, and
// a prefill MoE's sum folded into the scatter after it.  Kept outside launchers/hyper_connection.cuh so only the
// translation units that use them include it (hyper_connection.cu, ple.cu, gemm_q8_tma.cu, regions/layers.cpp,
// regions/plan.cpp).
//
// The streams in bf16: wide16 is [rows][streams][hidden] bf16 values from RowBufs::hc_wide's first byte (half the
// floats it holds).  A value is rounded to bf16 once where it is written (EXPAND's copy, SCATTER's sum, PLE's
// convolution add); every reader converts it back exactly and computes in float32 from there, as the float32 streams'
// kernels do (each launcher below names the float32 kernel whose arithmetic it repeats on the rounded values).
#pragma once

#include <cuda_fp16.h>

#include "backends/cuda/kernels/launchers/hyper_connection.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

// hc_rows' FLYX_HC_EXPAND (wide16 = x, each stream) and FLYX_HC_SCATTER (wide16 = wide16 + (2 / (1 + exp(-inject /
// streams))) x, the float32 sum rounded once; wide_copy, if non-null, the rounded values in float32) on bf16 streams.
// MIX and COLLAPSE read no streams (hc_rows reads hc_norm and the gains alone): hc_rows itself runs them.
void hc_rows_bf16(int phase, const float* x, bf16* wide16, const float* inject, int rows, int streams, int hidden,
                  cudaStream_t st, float* wide_copy = nullptr);
// hc_rmsnorm (k_hc_rmsnorm's arithmetic) on bf16 streams: ldx in elements of wide16.
void hc_rmsnorm_bf16(const bf16* wide16, int ldx, const float* w, float offset, float eps, float* y, int ldy, int rows,
                     int streams, int hidden, cudaStream_t st);
// tap_copy's HC mean (k_tap_hc_mean's arithmetic: the streams summed in ascending order, times 1 / streams) of bf16
// streams [rows][streams][H] into feats' slot.
void tap_hc_mean_bf16(const bf16* wide16, int H, int streams, float* feats, int ld_feats, int slot, int rows,
                      cudaStream_t st);
// ple_convolve on bf16 streams: wide16 = wide16 + (y + silu(conv)), the float32 sum rounded once.
void ple_convolve_bf16(flyx_ple_block b, PleWindow w, const float* weights, const float* y, float* u, bf16* wide16,
                       const int* tokens, int rows, const DevParams* p, const TreeRows* tree, bool round, int next,
                       int snap, int snap_rows, cudaStream_t st, const Launch* L = nullptr);

// The one-CTA-a-row scatter + per-stream norm (k_hc_row): a pass's rows (more than FLYX_MAX_ROWS, no round), up to
// kHcRowMaxStreams streams of a hidden width that is a multiple of 32 up to kHcRowMaxHidden.  A row's CTA reads its
// scatter source once for every stream (k_hc_scatter_rmsnorm's grid reads it once a stream) and runs the streams in
// ascending order; each stream's sums are k_hc_scatter_rmsnorm's (the same values a thread, in the same order, the
// same block512_sum), so on float32 streams it writes k_hc_scatter_rmsnorm's bits (hc_scatter_rmsnorm takes it there).
constexpr int kHcRowMaxStreams = 8, kHcRowMaxHidden = 4096;
bool hc_row_kernel_takes(int rows, int streams, int hidden, const Launch& L);
// hc_scatter_rmsnorm on bf16 streams (hc_row_kernel_takes must hold): the scatter's sum rounded to bf16 once, the norm
// from the rounded values (and inv_rms_out, which gemm_q8_0_tma_hc_mix_wide16 recomputes the normalized values from).
// wide_copy (optional): float32 copy of the rounded streams when an MTP layer needs them.
void hc_scatter_rmsnorm_bf16(const float* x_scat, const float* inject, bf16* wide16, const float* w, float offset,
                             float eps, float* hc_norm, int rows, int streams, int hidden, const Launch& L,
                             bool stage = false, bool q8 = false, float* inv_rms_out = nullptr,
                             float* wide_copy = nullptr);
// Whether hc_scatter_rmsnorm_bf16_row_i8 takes these arguments: fused prefill (> FLYX_MAX_ROWS, not a round),
// 1 <= streams <= 4, hidden multiple of 32 up to 2048, 16-byte/8-byte aligned pointers, and L.scratch q8 + row_scale
// sized for rows * streams * hidden.
bool hc_scatter_rmsnorm_bf16_row_i8_takes(const float* x_scat, const bf16* wide16, const float* w, int rows,
                                          int streams, int hidden, const Launch& L, const float* wide_copy = nullptr);
// Fused scatter (if x_scat non-null) + per-stream RMSNorm on bf16 streams writing per-row INT8 directly into
// L.scratch->q8 [rows][streams * hidden] and L.scratch->row_scale [rows] (one scale across all streams * hidden
// elements of the row, using q8_scale_of(max|y|) and q8_of_rcp / q8_of; zero q8_scale writes).
// Writes inv_rms_out [rows][streams] if non-null, and wide_copy if non-null.
void hc_scatter_rmsnorm_bf16_row_i8(const float* x_scat, const float* inject, bf16* wide16, const float* w,
                                    float offset, float eps, int rows, int streams, int hidden, const Launch& L,
                                    float* inv_rms_out = nullptr, float* wide_copy = nullptr);
// Widen bf16 streams [n] to float32 [n] (used once at mtp_context entry when a pass ran with hc_wide16).
void hc_widen_bf16(const bf16* src, float* dst, size_t n, cudaStream_t st);

// A prefill MoE's sum as moe_sum_slots_shared computes it (k_moe_weighted_sum_shared_vec4<true>'s arithmetic):
// x[r] = sum_k ew[r][k] down16[r][k] + sigmoid(dot(input[r], router)) expert[r], folded into the FLYX_HC_SCATTER after
// it: the streams take wide = wide + (2 / (1 + exp(-inject / streams))) x with no x written or read (the residual's
// round trip).  On float32 streams, the bits of moe_sum_slots_shared then hc_rows' SCATTER; on bf16 ones, the sum
// rounded once as hc_rows_bf16 rounds it.
struct HcMoeSum {
  const __half* down16 = nullptr;  // [rows][top_k][hidden] binary16 pairs
  const float* ew = nullptr;       // [rows][top_k]
  const float* input = nullptr;    // [rows][hidden] (16-byte aligned)
  const float* router = nullptr;   // [hidden] (16-byte aligned)
  const float* expert = nullptr;   // [rows][hidden]
  int top_k = 0;
};
bool hc_moe_scatter_takes(const HcMoeSum& moe, int rows, int streams, int hidden, const Launch& L);
// One of wide (float32 streams) and wide16 (bf16 streams) non-null.
void hc_moe_scatter(const HcMoeSum& moe, const float* inject, float* wide, bf16* wide16, int rows, int streams,
                    int hidden, const Launch& L);

// gemm_q8_0_tma_hc_mix on bf16 streams, the normalized values recomputed from wide16 and inv_rms (as
// hc_scatter_rmsnorm_bf16 rounds them: the converted stream value times inv_rms, times offset + norm_w): the gains and
// mix of the float32 kernel on those values.  false (nothing launched): the shapes or pointers do not fit it.
// q8_out non-null: x's rows also staged in 8 bits there as blocks_stage stages them for a prefill GEMM with options
// act_group <= 32 and act_fp4 = 0 (k_stage_q8's bits: codes [M][H] into q8_out, d [M][H / 32] into q8_scale_out),
// so the next block's GEMM reads them as staged (gemm_presplit); only on one run of K (runs == 1 or K == 256), H a
// multiple of 32, and outputs whose bytes are disjoint from A's and a_scale's (else false).
bool gemm_q8_0_tma_hc_mix_wide16(const int8_t* A, const float* a_scale, const uint8_t* W, const uint16_t* w_scale,
                                 const bf16* wide16, const float* norm_w, float norm_offset, const float* inv_rms,
                                 float* x, int M, int streams, int H, int K, int runs, cudaStream_t st,
                                 int8_t* q8_out = nullptr, float* q8_scale_out = nullptr);

// The same fused HC mix on per-row INT8 rows for K = 256 (gemm_q8_tma.cu): A [M][256] int8 with one float32 scale a
// row (a_row_scale [M]: hc_down's epilogue, i8_row_repack_a_q8_0 or i8_row_quant_f32), W_q8 / w_scale the up
// projection's Q8_0 codes [streams H][256] and binary16 block scales as they are.  The 64 x 64 TMA kernel accumulates
// exact int32 dots (eight k = 32 MMAs a stream) on W's per-row form and converts float(sum) * a_scale * d once per
// stream before the bf16-stream mix.  i8_row_repack_w_q8_0 writes that form into w_row [streams H][256] (16-byte
// aligned) and w_row_scale [streams H] first; with w_row null the kernel converts W's codes in registers as that
// does: the same bits.  route: 0 the launcher's choice, 1 W repacked, 2 converted in registers (tests, benchmarks).
// q8_out non-null stages x's rows in 8 bits as gemm_q8_0_tma_hc_mix_wide16 (x may then be null); false (nothing
// launched): the shapes or pointers do not fit it (K 256, A and W_q8 16-byte aligned, w_scale 8-byte; route 1, no
// w_row).
bool gemm_i8_row_tma_hc_mix_wide16(const int8_t* A, const float* a_row_scale, const uint8_t* W_q8,
                                   const uint16_t* w_scale, const bf16* wide16, const float* norm_w,
                                   float norm_offset, const float* inv_rms, float* x, int M, int streams, int H,
                                   int K, int8_t* w_row, float* w_row_scale, cudaStream_t st,
                                   int8_t* q8_out = nullptr, float* q8_scale_out = nullptr, int route = 0);

}  // namespace flyx::cuda
