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

// Whether moe_bank_gate_up_grouped / moe_bank_down_grouped handle this layer & row count in a single dp4a launch.
bool moe_grouped_dp4a_takes(const ExpertMat& W_meta, int rows, int top_k, int K, const MoeScratch* sc, const Launch& L);

// Single-launch grouped-expert dp4a GEMMs for decode rounds (bit-identical to unified ExpertMat dp4a).  The experts'
// biases (gpt-oss's: the gate|up ones in mact, the down ones in bias [E, H]) are read by the layer's expert ids, so
// only a call over all the experts takes them (no bank, no gathered copies, no deferred reduction).
int moe_bank_gate_up_grouped(const float* x, int ldx, const ExpertMat& W_meta, const ExpertGroupTable& gt,
                             const int* eidx, int rows, int top_k, int I, int K, const MoeAct& mact, bool fuse_act,
                             float* out, int ld_out, const MoeScratch* sc, const Launch& L, bool q8_ready = false,
                             bf16* act_bf16 = nullptr, BankRange bank = {}, int grouped_in = 0);

void moe_bank_down_grouped(const float* act, int ld_act, const ExpertMat& W_meta, const ExpertGroupTable& gt,
                           const int* eidx, const float* ew, int rows, int top_k, int H, int K, float* out, int ld_out,
                           bool accumulate, const MoeScratch* sc, const Launch& L, const bf16* act_bf16 = nullptr,
                           int grouped = 0, BankDispatch dispatch = {}, bool q8_ready = false,
                           const float* bias = nullptr);

// Whether single-launch grouped NVFP4 prefill (W4A4 on sm_120a with moe_nvfp4=2, else BF16-MMA) handles this pass
// (all E experts in one launch, bit-identical to unified moe_gate_up / moe_down).
bool moe_grouped_nvfp4_takes(const ExpertMat& W_meta, int rows, int top_k, int K, const MoeScratch* sc,
                             const Launch& L);

int moe_bank_gate_up_grouped_nvfp4(const float* x, int ldx, const ExpertMat& W_meta, const ExpertGroupTable& gt,
                                   const int* eidx, int rows, int top_k, int I, int K, const MoeAct& mact,
                                   bool fuse_act, float* out, int ld_out, const MoeScratch* sc, const Launch& L,
                                   const ExpertGroupTable* gt_up = nullptr, MoeStaged* staged = nullptr,
                                   int grouped_in = 0, int terms = kMoeA4Terms);

// Scalar-gated shared expert addition fused into the per-chunk weighted sum of a grouped NVFP4 down pass
// (replaces the intermediate routed buffer write + shared_expert_add(x, input, router, expert, base=down_out)).
// Safe in-place when x == input: each row CTA finishes reading input[r] before block512_sum's barrier.
struct SharedExpertSum {
  float* x = nullptr;
  const float* input = nullptr;
  const float* router = nullptr;
  const float* expert = nullptr;
  explicit operator bool() const { return x || input || router || expert; }
  SharedExpertSum offset(size_t elements) const {
    return *this ? SharedExpertSum{x + elements, input + elements, router, expert + elements} : SharedExpertSum{};
  }
};

void moe_bank_down_grouped_nvfp4(const float* act, int ld_act, const ExpertMat& W_meta, const ExpertGroupTable& gt,
                                 const int* eidx, const float* ew, int rows, int top_k, int H, int K, float* out,
                                 int ld_out, bool accumulate, const MoeScratch* sc, const Launch& L, int grouped = 0,
                                 SharedExpertSum shared = {}, int terms = kMoeA4Terms);
// moe_bank_down_grouped_nvfp4 with `shared` for a prefill pass whose next node, in the same step, takes the sum
// (regions/layers.cpp: the HC SCATTER after the MoE, hc_moe_scatter): where one chunk of the W4A4 path holds every
// row, its binary16 pairs stay in sc->down16 and nothing is summed (true: the caller owes moe_sum_slots_shared's sum
// of them, or a fused consumer's of the same bits); else the sum is done as moe_bank_down_grouped_nvfp4 does it (false).
bool moe_bank_down_grouped_nvfp4_keep(const float* act, int ld_act, const ExpertMat& W_meta,
                                      const ExpertGroupTable& gt, const int* eidx, const float* ew, int rows, int top_k,
                                      int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc,
                                      const Launch& L, int grouped, SharedExpertSum shared);

// Whether single-launch grouped MXFP4 prefill/rounds (Q8 pass or BF16 pass/MMA) handles this shape through gt
// (bit-identical to unified moe_gate_up / moe_down, including biased gpt-oss experts and act8 / act_bf16 staging).
bool moe_grouped_mxfp4_takes(const ExpertMat& W_meta, int rows, int top_k, int K, const MoeScratch* sc,
                             const Launch& L);

// Whether same-dtype separate gate + up GGML blocks take the single-launch fused 64-row MMQ prompt kernel via gt_up.
bool moe_separate_mmq_takes(const ExpertMat& gate, const ExpertMat& up, int rows, int top_k, int K,
                            const MoeScratch* sc, const Launch& L);

// The grouped kernel (one launch over every expert group, through the groups' table) that multiplies a projection of the
// layer.  biased: the layer's experts have biases, which the dp4a, MXFP4 and bf16 kernels alone take.  mxfp4: MXFP4
// blocks as the block kernels' (moe_grouped_blocks_takes: gateless experts'), whose passes a gather and a shared
// expert's sum take, on moe_mxfp4_q8_pass too.  bf16: rows of bf16, which moe_bank_gate_up and moe_bank_down over all
// the experts read through the table in every pass and round, whatever the shape and scratch, on moe_gate_up's and
// moe_down's kernels (the same bits; a bank of them runs others in a pass, moe_bf16_pass taking none).  wide: 8-bit
// inputs in a round of more rows than the dp4a kernels take, on the block kernels moe_gate_up and moe_down run there,
// biases too.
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
  if (!biased && moe_grouped_blocks_takes(w, rows, top_k, K, sc, L, mxfp4)) return GroupedMoe::blocks;
  return moe_wide_round_takes(w, rows, top_k, sc, L) ? GroupedMoe::wide : GroupedMoe::none;
}

// Whether a gate or up stored apart reads its groups through their table: on the packed 8-bit block kernels alone, an
// NVFP4 matrix as their view in rounds of 8-bit inputs, and MXFP4 blocks in wide ones.
inline bool moe_separate_table_takes(const ExpertMat& w, int rows, int top_k, int K, const MoeScratch* sc,
                                     const Launch& L) {
  return (!w.packed() && w.q ? moe_grouped_dp4a_takes(w, rows, top_k, K, sc, L)
                             : moe_grouped_blocks_takes(w, rows, top_k, K, sc, L)) ||
         moe_wide_round_takes(w, rows, top_k, sc, L);
}

// moe_prefetch for NVFP4 experts in paged groups: the planes `planes` names (moe_prefetch's bits) of the n best-scored
// experts (0 or less: all top_k), each found through gt_gu/gt_dn (past group 0 an index names no expert's planes); an
// expert that `resident` marks absent is left out (null: none is).
void moe_prefetch_grouped(const float* scores, int E, int top_k, int H, int I, const ExpertMat& gate_up,
                          const ExpertMat& down, const ExpertGroupTable& gt_gu, const ExpertGroupTable& gt_dn,
                          const uint8_t* resident, int planes, int n, cudaStream_t st);

// Fused routed slot weighted sum + shared expert addition (bit-identical to moe_sum_slots(fast=true, accumulate,
// pairs16) + shared_expert_add(base=out when !accumulate)): when router != nullptr, gate = sigmoid(dot(input[r],
// router)); when router == nullptr, gate = 1.f (input unused).  When accumulate is true, x[r] is added to the routed
// sum before __fmaf_rn(gate, expert[r], total), eliminating the intermediate routed write/read and launch.
bool moe_sum_slots_shared_takes(const float* slots, const float* x, const float* input, const float* router,
                                const float* expert, int top_k, int hidden, const __half* pairs16 = nullptr);
void moe_sum_slots_shared(const float* slots, const float* weights, int rows, int top_k, int hidden, float* x,
                          const float* input, const float* router, const float* expert, const Launch& L,
                          const __half* pairs16 = nullptr, bool accumulate = false);

// Q8 activation output carved inside rv.b.moe_act (4 * M * I bytes) by a fused gate/up dp4a kernel, eliminating the
// float32 moe_act round-trip and separate k_moe_stage_q8 launch ahead of the down projection.
struct MoeQ8Out {
  int8_t* q8_a = nullptr;  // [M * I]
  float* q8_d = nullptr;   // [M * (I / 32)]
  float* q8_s = nullptr;   // [M * (I / 16)] when down takes minima (optional; null when MINS=false)
};
inline MoeQ8Out moe_q8_out_in(float* moe_act, int M, int I, bool mins) {
  auto* base = reinterpret_cast<uint8_t*>(moe_act);
  const size_t a_bytes = size_t(M) * size_t(I);
  const size_t d_off = (a_bytes + 15u) & ~size_t(15u);
  const size_t d_bytes = size_t(M) * size_t(I / 32) * sizeof(float);
  const size_t s_off = d_off + ((d_bytes + 15u) & ~size_t(15u));
  return {reinterpret_cast<int8_t*>(base), reinterpret_cast<float*>(base + d_off),
          mins ? reinterpret_cast<float*>(base + s_off) : nullptr};
}
// The scratch of the down GEMM that reads those activations: sc, its staged inputs the M rows of I at `act`.
inline MoeScratch moe_down_scratch(const MoeScratch& sc, const MoeQ8Out& act, int M, int I) {
  MoeScratch down = sc;
  down.q8_a = act.q8_a;
  down.q8_d = act.q8_d;
  down.q8_s = act.q8_s;
  down.stage_elems = size_t(M) * size_t(I);
  down.prompt_q8_elems = 0;
  return down;
}
bool moe_dp4a_q8out_takes(const ExpertMat& W_meta, int rows, int top_k, int I, int K, const MoeScratch* sc,
                          const Launch& L, const ExpertMat* W_up = nullptr, int act = FLYX_MOE_SWIGLU);
int moe_bank_gate_up_q8out(const float* x, int ldx, const ExpertMat& W_meta, const int* eidx, int rows, int top_k,
                           int I, int K, const MoeAct& mact, MoeQ8Out q8_out, const MoeScratch* sc, const Launch& L,
                           bool q8_ready = false, BankRange bank = {}, const ExpertMat* W_up = nullptr,
                           const ExpertGroupTable* gt = nullptr, const ExpertGroupTable* gt_up = nullptr,
                           int grouped_in = 0);

// Fused gateless RELU2 prompt MMQ -> Q8 activation output (k_moe_q8_0_mmq_fast contiguous 128-col epilogue writing
// int8 codes, per-32 scales, and optional half-group sums into MoeQ8Out inside rv.b.moe_act, 0-ULP bit-identical to
// unfused moe_gate_up + swiglu_moe_q8).  relu2_limit: the experts' act_limit (launchers/moe.cuh moe_relu2_limit; 0:
// the plain square).
bool moe_mmq_fast_q8out_takes(const ExpertMat& W_meta, int rows, int top_k, int I, int K, const MoeScratch* sc,
                              const Launch& L, int act);
int moe_bank_gate_up_mmq_q8out(const float* x, int ldx, const ExpertMat& W_meta, const int* eidx, int rows, int top_k,
                               int I, int K, MoeQ8Out q8_out, const MoeScratch* sc, const Launch& L,
                               const ExpertGroupTable* gt = nullptr, int grouped_in = 0, float relu2_limit = 0.f);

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
