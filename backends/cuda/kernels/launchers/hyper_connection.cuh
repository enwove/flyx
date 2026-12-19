// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Hyper-connections and the n-gram input (PLE) of their streams (hyper_connection.cu, ple.cu).
#pragma once

#include <cstddef>
#include <cstdint>

#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/backend_types.h"

namespace flyx::cuda {

struct MoeScratch;  // moe.cuh

struct PleWindow {
  float *win, *replay;
  size_t w_stride, r_stride;
};
void ple_hash(flyx_ple_block b, PleWindow w, const int* tokens, int* ids, int rows, const DevParams* p, const TreeRows* tree, cudaStream_t st);
void ple_decode(const uint8_t* table, size_t stride, int dtype, int width, const int* ids, int count, float* out, cudaStream_t st, float scale = 1.f);
void ple_gates(const float* key, const float* query, const float* value, int h, int streams, int rows, float* y, cudaStream_t st);
void ple_convolve(flyx_ple_block b, PleWindow w, const float* weights, const float* y, float* u, float* wide,
                  const int* tokens, int rows, const DevParams* p, const TreeRows* tree, bool round, int next,
                  int snap, int snap_rows, cudaStream_t st);
void ple_compact(PleWindow w, int channels, const DevParams* p, const TreeRows* tree, cudaStream_t st);
void hc_rows(int phase, float* x, float* wide, const float* norm, const float* inject, const float* gain,
             int rows, int streams, int hidden, cudaStream_t st, float* wide_copy = nullptr);
void hc_down_silu(float* x, int64_t elements, int streams, cudaStream_t st);
// Split stacked [down (rank) | inject (streams)] rows [rows, ld_src] into act[r, k] = silu(src[r, k] / streams)
// and inject[r, c] = src[r, rank + c] (inject may be null to discard it in FLYX_HC_COLLAPSE).
void hc_down_silu_split(const float* src, int ld_src, float* act, float* inject, int rows, int rank, int streams,
                        cudaStream_t st);
// Per-stream RMSNorm over [rows, streams, hidden] in one launch (bit-identical to `streams` rmsnorm calls).
void hc_rmsnorm(const float* x, int ldx, const float* w, float offset, float eps, float* y, int ldy, int rows,
                int streams, int hidden, cudaStream_t st);
// Optional HC scatter (wide += (2 / (1 + exp(-inject / streams))) * x_scat; wide_copy if non-null) fused with
// per-stream RMSNorm -> hc_norm [rows, streams * hidden], optionally staging into L.scratch (stage, q8) beside it.
// hc_norm may be null where stage is set (the staged rows alone).  inv_rms_out (or null): each (row, stream)'s
// 1 / rms [rows][streams], from which gemm_q8_0_tma_hc_mix recomputes hc_norm's values bit for bit.
void hc_scatter_rmsnorm(const float* x_scat, const float* inject, float* wide, float* wide_copy, const float* w,
                        float offset, float eps, float* hc_norm, int rows, int streams, int hidden, const Launch& L,
                        bool stage = false, bool q8 = false, float* inv_rms_out = nullptr);
// Fused MoE routed slot weighted sum + scalar-gated shared expert add + HC scatter (safe in-place when x == moe_input):
// updates both x and wide (and optional wide_copy), bit-identical to moe_sum_slots_shared + hc_rows(FLYX_HC_SCATTER).
void hc_moe_scatter(const float* down_buf, const float* ew, int top_k, const float* moe_input,
                    const float* shared_router, const float* shared_expert, float* x, const float* inject, float* wide,
                    float* wide_copy, int rows, int streams, int hidden, const Launch& L);
// Fused MoE routed slot weighted sum + scalar-gated shared expert add + HC scatter + per-stream RMSNorm (optional
// Q8 staging, wide_copy, inv_rms_out) for decode rounds (hidden <= 2048, hidden % 4 == 0, top_k <= kMoeRouteMaxTopK):
// eliminates the rv.b.x global write/4x-read round-trip and is bit-identical to moe_sum_slots_shared +
// hc_scatter_rmsnorm.
void hc_moe_scatter_rmsnorm(const float* down_buf, const float* ew, int top_k, const float* moe_input,
                            const float* shared_router, const float* shared_expert, const float* inject, float* wide,
                            float* wide_copy, const float* w, float offset, float eps, float* hc_norm, int rows,
                            int streams, int hidden, const Launch& L, bool stage = false, bool q8 = false,
                            float* inv_rms_out = nullptr);
// Fused Q8_0 HC down-projection + scaled SiLU(v / streams) + optional inject projection (stacked Q8_0, separate
// Q8_0, or BF16 reading float32 hc_norm) for 1..16 rows (W = streams * hidden multiple of 32).  Reads pre-staged
// Q8_0 activations from L.scratch (written by hc_scatter_rmsnorm or blocks_stage).
void hc_down_silu_q8(const BlockMat& down_q8, const BlockMat* inject_q8, const bf16* inject_bf16, const float* hc_norm,
                     float* act, float* inject_out, int rows, int streams, int hidden, int rank, const Launch& L);
// Fused HC up-projection + sigmoid mix + optional next-layer input staging for 1..16 rows (rank <= 1024):
//   x[r, i] = (1 / streams) * sum_c hc_norm[r, c*H + i] / (1 + exp(-dot(up_w[c*H + i], act[r]))).
// Optionally stages x into L.scratch (stage_lin, stage_q8) and/or moe_sc (contiguous Q8 for experts).
void hc_up_mix(const float* act, const bf16* up_w, const float* hc_norm, float* x, int rows, int streams, int hidden,
               int rank, const Launch& L, bool stage_lin = false, bool stage_q8 = false,
               const MoeScratch* moe_sc = nullptr, bool moe_mins = false);
// Q8_0 variant of hc_up_mix (up_q8.dtype == FLYX_DT_GGML_Q8_0, rank % 32 == 0): quantizes act rows to Q8_0 in shared
// memory and evaluates up-projection via dp4a before sigmoid stream mixing and optional next-layer input staging.
void hc_up_mix_q8(const float* act, const BlockMat& up_q8, const float* hc_norm, float* x, int rows, int streams,
                  int hidden, int rank, const Launch& L, bool stage_lin = false, bool stage_q8 = false,
                  const MoeScratch* moe_sc = nullptr, bool moe_mins = false);
// ---- ABI 142: HC READ/WRITE (NemoChonk) ----
// The wide residual's static read and write (hyper_connection.cu).
// ---- end of ABI 142: HC READ/WRITE ----
// x (or base) + sigmoid(input . router) expert a row; router null: the expert's rows added as they are
void shared_expert_add(float* x, const float* input, const float* router, const float* expert, int rows, int hidden,
                       cudaStream_t st, const float* base = nullptr, const Launch* L = nullptr);

}  // namespace flyx::cuda
