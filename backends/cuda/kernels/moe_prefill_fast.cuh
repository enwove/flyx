// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NVFP4 MoE prefill fast paths (sm_120a, option moe_nvfp4=2): the one-term 4over6 dynamic per-row quantizer, bf16
// activation rows between a fused gate|up GEMM and the down GEMM, and the explicit one/two-term grouped W4A4 GEMM.
// Kept apart from launchers/moe.cuh so its callers alone rebuild.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

// ---- NVFP4 input planes (one or two terms) ------------------------------------------------
// The row scale of the one-term 4over6 quantizer: 6 * 256 / max|x| leaves both block-scale candidates (bmax / 6 and
// 1.5 bmax / 6) inside e4m3, and a value is reconstructed as code * scale / gs.
inline constexpr float kNvfp4RowRange46 = 6.f * 256.f;
// Bytes of a `terms`-term plane buffer: codes [terms][rows][K/2], scales [terms][rows][K/16], each plane group at a
// 256-byte boundary, then inv [rows] = 1 / gs.  moe_a4_bytes(rows, K) is terms == kMoeA4Terms.
inline size_t moe_a4_fast_bytes(int rows, int K, int terms) {
  const size_t codes = size_t(terms) * rows * (K / 2), scales = size_t(terms) * rows * (K / 16);
  return (codes + 255) / 256 * 256 + (scales + 255) / 256 * 256 + size_t(rows) * sizeof(float);
}

// bf16 rows x [rows][ldx] -> two-term planes: the exact bytes moe_quant_a4 writes for the float32 values each bf16
// holds, under its contract (a boundary of four values is 8 bytes here).
void moe_quant_a4_bf16(const bf16* x, int ldx, int rows, int K, uint8_t* planes, const Launch& L);

// 4over6, one FP4 term per 16-value block: row scale gs = 6 * 256 / max|x|; for each block the candidate e4m3 scales
// s6 = scale(bmax / 6 * gs) and s4 = scale(1.5 bmax / 6 * gs) are both quantized and reconstructed, and whichever has
// the smaller squared error over the 16 values supplies the codes and scale.  Planes: codes [1][rows][K/2], scales
// [1][rows][K/16], inv [rows].  moe_quant_a4's contract on x, ldx and K.
void moe_quant_a4_4over6(const float* x, int ldx, int rows, int K, uint8_t* planes, const Launch& L);
void moe_quant_a4_4over6(const bf16* x, int ldx, int rows, int K, uint8_t* planes, const Launch& L);
// The same planes from float32 rows, and from the same read the rows' per-row INT8 form, the bytes of
// i8_row_quant_f32(x, rows, K, q8, q8_scale) (x's rows K values apart there): q8 [rows][K], 4-byte aligned, and
// q8_scale [rows], neither overlapping x or the planes.
void moe_quant_a4_4over6_i8(const float* x, int ldx, int rows, int K, uint8_t* planes, int8_t* q8, float* q8_scale,
                            const Launch& L);

// Grouped W4A4 prefill GEMM on `terms`-term planes (1 or 2; sm_120a, moe_nvfp4=2): one launch over every expert in gt,
// bit-identical to unified moe_w4a4 on two-term planes.  act16 (paired && fuse): write the activated columns as bf16
// [pairs][ld_out] into `out` (the float* points at the bf16 buffer; ld_out counts bf16 columns), each rounded once from
// the float32 activation; the paired && fuse staging buffer then takes half the bytes.  gt_up (paired && fuse,
// W.N == I_or_H): separately stored up experts, read beside W's gate ones in one launch (bit-identical to the gate and
// up GEMMs run apart, then moe_act_rows).  Gateless experts (FLYX_MOE_RELU2: W.N == I_or_H, K % 128 == 0) pass fuse
// and act16 without paired: up's relu^2 likewise.
void moe_w4a4_fast_grouped(bool paired, bool is_down, const uint8_t* planes, int a_rows, const ExpertMat& W,
                           const ExpertGroupTable& gt, int I_or_H, int K, int top_k, const MoeAct& mact, bool fuse,
                           float* out, int ld_out, const MoeScratch* sc, int max_tiles, const Launch& L, int terms,
                           bool act16 = false, bool out16 = false, int tile_rows = kMoeA4Rows,
                           const ExpertGroupTable* gt_up = nullptr);

// A prefill pass's router of 129 to 512 experts with bf16 weights (W.b16, no W.f32): rows >= 256, not a round's rows
// (Launch::round_rows false), top_k 1 .. min(n_experts, 32), K % 32 == 0, ldx % 4 == 0, x and W 16-byte aligned.
// k_moe_route_pass (and, up to 256 experts, k_moe_route_pass256_x64) computes the logits (the bits of rows_to_bf16 and
// k_gemm_tc's bf16 tensor-core sums) and routes as k_moe_route_512 in one launch over all the experts, 32 rows a block
// (64 on the x64 block), without logits scratch.
bool moe_route_pass256_takes(const float* x, int ldx, RoundWeight W, int rows, int n_experts, int K, int top_k,
                             const Launch& L);
bool moe_route_pass256(const float* x, int ldx, RoundWeight W, int rows, int n_experts, int K, int top_k,
                       const float* bias, bool gating_sigmoid, bool norm_weights, float norm_eps, float route_scale,
                       int* idx_out, float* w_out, const Launch& L, const float* logit_bias = nullptr);
// moe_route_pass's call shape, its logits scratch unused (the logits stay in shared memory).
inline bool moe_route_pass256(const float* x, int ldx, RoundWeight W, int rows, int n_experts, int K, int top_k,
                              const float* bias, bool gating_sigmoid, bool norm_weights, float norm_eps,
                              float route_scale, int* idx_out, float* w_out, float* /*logits*/, const Launch& L,
                              const float* logit_bias = nullptr) {
  return moe_route_pass256(x, ldx, W, rows, n_experts, K, top_k, bias, gating_sigmoid, norm_weights, norm_eps,
                           route_scale, idx_out, w_out, L, logit_bias);
}

// Whether a grouped NVFP4 prefill call will take the W4A4 prompt path on both gate|up (K = H) and down (K = I), so
// the caller can safely pass bf16 activations between moe_bank_gate_up_grouped_nvfp4_act16 and
// moe_bank_down_grouped_nvfp4_act16[_keep].
bool moe_nvfp4_act16_takes(const Launch& L, int rows, int n_experts, int top_k, int H, int I, const MoeScratch* sc,
                           int gu_terms, int dn_terms);
// Whether such a pass's grouped gate|up of `rows` rows stages them as `terms`-term planes of all of them in one chunk
// (MoeStaged::a4_one for one term), which a caller that staged those planes itself passes it as staged.
bool moe_nvfp4_gu_planes_whole(const Launch& L, int rows, int n_experts, int top_k, int H, const MoeScratch* sc,
                               int terms);

// A fused gate|up (or gateless experts' up) grouped NVFP4 prefill pass writing its I activation columns in bf16 into
// `out` [pairs][ld_out], and the down pass on those bf16 activation rows: terms == 1 quantizes with
// moe_quant_a4_4over6, terms == 2 with moe_quant_a4 (gate|up) or moe_quant_a4_bf16 (down).  Both keep
// moe_bank_*_grouped_nvfp4's float32 activations as the default: a caller takes these two together, as layers.cpp does
// its fused gate|up and down calls.
int moe_bank_gate_up_grouped_nvfp4_act16(const float* x, int ldx, const ExpertMat& W_meta, const ExpertGroupTable& gt,
                                         const int* eidx, int rows, int top_k, int I, int K, const MoeAct& mact,
                                         bf16* out, int ld_out, const MoeScratch* sc, const Launch& L,
                                         const ExpertGroupTable* gt_up = nullptr, MoeStaged* staged = nullptr,
                                         int grouped_in = 0, int terms = 1);

void moe_bank_down_grouped_nvfp4_act16(const bf16* act, int ld_act, const ExpertMat& W_meta, const ExpertGroupTable& gt,
                                       const int* eidx, const float* ew, int rows, int top_k, int H, int K, float* out,
                                       int ld_out, bool accumulate, const MoeScratch* sc, const Launch& L, int grouped,
                                       SharedExpertSum shared = {}, int terms = 1);

// moe_bank_down_grouped_nvfp4_keep's bf16-activation counterpart.
bool moe_bank_down_grouped_nvfp4_act16_keep(const bf16* act, int ld_act, const ExpertMat& W_meta,
                                            const ExpertGroupTable& gt, const int* eidx, const float* ew, int rows,
                                            int top_k, int H, int K, float* out, int ld_out, bool accumulate,
                                            const MoeScratch* sc, const Launch& L, int grouped, SharedExpertSum shared,
                                            int terms = 1);

}  // namespace flyx::cuda
