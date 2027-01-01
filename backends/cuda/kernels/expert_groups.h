// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Grouped-expert decode and gather kernel declarations for paged expert_group objects.
// Kept outside launchers/moe.cuh so only the MoE kernel translation units and MoE layer runner include it.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

struct GroupedGatherPlane {
  const uint8_t* const* group_base = nullptr;  // device array of [n_groups] host pointers
  size_t group_off = 0;                        // byte offset of this plane inside each group
  uint8_t* target = nullptr;                   // device gather scratch for this plane
  size_t stride = 0;                           // bytes per expert in this plane
  int blocks = 0;
};

struct GroupedGatherPlanes {
  static constexpr int kMaxPlanes = 6;  // a gate|up pair's data, scales and gains
  GroupedGatherPlane plane[kMaxPlanes]{};
  int count = 0, blocks = 0, group_experts = 0;
};

// Copies cold experts (copy_slot[p] >= 0) from their per-group pinned host buffers into contiguous gather scratch.
void gather_copy_grouped(GroupedGatherPlanes planes, const int* ids, const int* copy_slot, int pairs, cudaStream_t st);

// A prompt pass's copies of the experts pass_gather_plan ranked (regions/paged_pass_gather.h): ranks first ..
// first + slots - 1 (those under *count) into planes' targets, rank first + j at slot j.  A plane's group_base names
// each group's pinned host pages.
void pass_gather_copy(const GroupedGatherPlanes& planes, const int* order, const int* count, int first, int slots,
                      cudaStream_t st);

// ---- Experts in groups (ExpertMat::table): which kernels run a call ----------------------------------------------
// Every kernel takes the experts of all the groups in one launch, bit for bit those on the device; these tell the
// layer which one a projection runs on.  The dp4a tile, in rounds.
bool moe_grouped_dp4a_takes(const ExpertMat& W_meta, int rows, int top_k, int K, const MoeScratch* sc, const Launch& L);

// NVFP4 experts on the tensor cores (moe_w4a4 on sm_120a with moe_nvfp4=2, else with bf16 inputs).
bool moe_grouped_nvfp4_takes(const ExpertMat& W_meta, int rows, int top_k, int K, const MoeScratch* sc,
                             const Launch& L);

// MXFP4's own kernels (moe_mxfp4_*.cu): a pass on 8-bit inputs, a pass or round on bf16 ones, gpt-oss's biased experts
// and activations staged for the down GEMM (out16, out_q8) too.
bool moe_grouped_mxfp4_takes(const ExpertMat& W_meta, int rows, int top_k, int K, const MoeScratch* sc,
                             const Launch& L);

// The GGML block kernels on 8-bit inputs.  mxfp4: MXFP4 blocks too (gateless experts', moe_mxfp4_q8_pass in a pass
// among their kernels; the gated activations' MXFP4 layers, gpt-oss's, keep their own paths, moe_grouped_mxfp4_takes).
bool moe_grouped_blocks_takes(const ExpertMat& W_meta, int rows, int top_k, const MoeScratch* sc, bool mxfp4 = false);

// Whether a gate and an up of two matrices of one block type take the fused 64-row prompt kernel (MoeGateUp::W_up).
bool moe_separate_mmq_takes(const ExpertMat& gate, const ExpertMat& up, int rows, int top_k, int K,
                            const MoeScratch* sc, const Launch& L);

// Which of them multiplies a projection of the layer.  biased: the layer's experts have biases, which the dp4a, MXFP4
// and bf16 kernels alone take.  mxfp4: MXFP4 blocks as the block kernels' (moe_grouped_blocks_takes: gateless
// experts'), whose passes a gather and a shared expert's sum take, on moe_mxfp4_q8_pass too.  bf16: rows of bf16, which
// every pass and round over all the experts reads in groups, whatever the shape and scratch (a bank of them runs other
// kernels in a pass, moe_bf16_pass taking none).  wide: 8-bit inputs in a round of more rows than the dp4a kernels
// take, on the block kernels a round runs there, biases too.
enum class GroupedMoe { none, dp4a, mxfp4, nvfp4, blocks, bf16, wide };
// Whether a round of more than FLYX_MAX_ROWS rows runs these experts' block kernels on 8-bit inputs, which read the
// table whatever the format (an NVFP4 matrix as their view).
bool moe_wide_round_takes(const ExpertMat& w, int rows, int top_k, const MoeScratch* sc, const Launch& L);
inline GroupedMoe moe_grouped_kernel(const ExpertMat& w, int rows, int top_k, int K, const MoeScratch* sc,
                                     const Launch& L, bool biased, bool mxfp4 = false) {
  if (moe_grouped_dp4a_takes(w, rows, top_k, K, sc, L)) return GroupedMoe::dp4a;
  if (!mxfp4 && moe_grouped_mxfp4_takes(w, rows, top_k, K, sc, L)) return GroupedMoe::mxfp4;
  if (w.bf16_rows()) return GroupedMoe::bf16;
  if (!biased && moe_grouped_nvfp4_takes(w, rows, top_k, K, sc, L)) return GroupedMoe::nvfp4;
  if (!biased && moe_grouped_blocks_takes(w, rows, top_k, sc, mxfp4)) return GroupedMoe::blocks;
  return moe_wide_round_takes(w, rows, top_k, sc, L) ? GroupedMoe::wide : GroupedMoe::none;
}

// Whether a gate or up stored apart runs on the 8-bit block kernels, which take the two in one launch
// (MoeGateUp::W_up): packed blocks, an NVFP4 matrix as their view in rounds of 8-bit inputs, and MXFP4 blocks in wide
// ones.
inline bool moe_separate_pairs(const ExpertMat& w, int rows, int top_k, int K, const MoeScratch* sc, const Launch& L) {
  return (!w.packed() && w.q ? moe_grouped_dp4a_takes(w, rows, top_k, K, sc, L)
                             : moe_grouped_blocks_takes(w, rows, top_k, sc)) ||
         moe_wide_round_takes(w, rows, top_k, sc, L);
}

// Fused routed slot weighted sum + shared expert addition (bit-identical to moe_sum_slots(fast=true, accumulate,
// pairs16) + shared_expert_add(base=out when !accumulate)): when router != nullptr, gate = sigmoid(dot(input[r],
// router)); when router == nullptr, gate = 1.f (input unused).  When accumulate is true, x[r] is added to the routed
// sum before __fmaf_rn(gate, expert[r], total), eliminating the intermediate routed write/read and launch.
bool moe_sum_slots_shared_takes(const float* slots, const float* x, const float* input, const float* router,
                                const float* expert, int top_k, int hidden, const __half* pairs16 = nullptr);
void moe_sum_slots_shared(const float* slots, const float* weights, int rows, int top_k, int hidden, float* x,
                          const float* input, const float* router, const float* expert, const Launch& L,
                          const __half* pairs16 = nullptr, bool accumulate = false);

// The scratch of a down GEMM that reads activations in 8 bits outside it: sc, its staged inputs the M rows of I at
// `act`.
inline MoeScratch moe_down_scratch(const MoeScratch& sc, const MoeQ8Out& act, int M, int I) {
  MoeScratch down = sc;
  down.q8_a = act.q8_a;
  down.q8_d = act.q8_d;
  down.q8_s = act.q8_s;
  down.stage_elems = size_t(M) * size_t(I);
  down.prompt_q8_elems = 0;
  return down;
}
// Whether a round's gate|up (MoeGateUp::out_q8) writes them so on the dp4a tile.
bool moe_dp4a_q8out_takes(const ExpertMat& W_meta, int rows, int top_k, int I, int K, const MoeScratch* sc,
                          const Launch& L, const ExpertMat* W_up = nullptr, int act = FLYX_MOE_SWIGLU);
// Whether a prompt pass's gateless RELU2 experts write them so (k_moe_q8_0_mmq_fast's 128-column tiles).
bool moe_mmq_fast_q8out_takes(const ExpertMat& W_meta, int rows, int top_k, int I, int K, const MoeScratch* sc,
                              const Launch& L, int act);
// Fused top-k routing + saturating expert histogram increment for E <= 512 without slot remapping or logit bias:
// bit-identical to moe_route + moe_place_ids(slots=nullptr, counts=route_counts), each weight times its expert's
// scale where expert_scale gives them (Gemma 4's) as moe_route's.
// When group_sc && group_bm > 0 on small decode shapes (2 <= rows <= 16, E <= 256, top_k <= 16), also fuses
// k_moe_group_tasks into the same single-CTA launch and returns true so the downstream MoE GEMM skips grouping.
bool moe_route_counted(const float* logits, const float* bias, int rows, int n_experts, int top_k, bool gating_sigmoid,
                       bool norm_weights, float norm_eps, float route_scale, int* idx_out, float* w_out,
                       uint32_t* route_counts, const Launch& L, const MoeScratch* group_sc = nullptr,
                       int group_bm = 0, const float* expert_scale = nullptr);

}  // namespace flyx::cuda
