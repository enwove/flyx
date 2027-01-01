// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Per-group dispatch table for GGML block sparse MoE kernels (moe_blocks_<group>.cu, from moe_blocks_impl.cuh):
// compiles the 21 GGML block types in four parallel translation units.  moe.cu chooses a call's kernels among these,
// NVFP4's (moe_nvfp4.cu) and bf16's (moe_bf16.cu).
#pragma once

#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/hybrid_mailbox.h"
#ifdef __CUDACC__
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/moe_act.cuh"
#endif
#include "backends/cuda/variants/moe_down.h"

#ifndef FLYX_TUNE_CANDIDATES
#define FLYX_TUNE_CANDIDATES 1
#endif

namespace flyx::cuda {

// Whether moe_dp4a configuration `cfg` (FLYX_MOE_DP4A) is compiled for block type `dtype`, op kind (`fused_gate_up`:
// fused gate|up, `is_down`: down projection, else unfused gate|up), row band (`rows == 1` vs `rows > 1`), and
// compute capability `cc` (0: any the build compiles).  Original tiles stay compiled everywhere; with
// FLYX_TUNE_CANDIDATES every configuration of kMoeDp4aTypes stays compiled for all ops and rows; else a release build
// compiles only fused gate|up and down configurations reached by tables on `cc`.
constexpr bool moe_dp4a_cfg_compiled(int dtype, int cfg, bool fused_gate_up = true, int rows = 2, int cc = 0,
                                     bool is_down = false) {
  if (cfg == tables::kMoeDp4aOriginal) return true;
  if (cfg < 0 || cfg >= FLYX_MOE_DP4A_COUNT || !has_moe_dp4a_variants(dtype)) return false;
#if FLYX_TUNE_CANDIDATES
  (void)fused_gate_up, (void)rows, (void)cc, (void)is_down;
  return true;
#else
  if (!fused_gate_up && !is_down) return false;
  const int di = tables::ggml_type_index(dtype);
  const auto& reach = fused_gate_up ? tables::kReachMoeDp4a : tables::kReachMoeDownDp4a;
  return di >= 0 && (reach[tables::arch_bucket(cc)][rows == 1 ? 0 : 1][di] & (1u << cfg)) != 0;
#endif
}

// Compile-time reachability predicate for a k_moe_blocks_q8_dp4a template instance on compute capability `cc`.
template <class F, int CFG, bool FUSE_ACT, bool IS_DOWN, bool DIRECT_R1>
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool moe_dp4a_kernel_active(int cc) {
  if constexpr (CFG == tables::kMoeDp4aOriginal) {
    (void)cc;
    return true;
  } else {
#if FLYX_TUNE_CANDIDATES
    (void)cc;
    return CFG >= 0 && CFG < FLYX_MOE_DP4A_COUNT && has_moe_dp4a_variants(F::kDtype);
#else
    if constexpr ((!FUSE_ACT && !IS_DOWN) || CFG < 0 || CFG >= FLYX_MOE_DP4A_COUNT ||
                  !has_moe_dp4a_variants(F::kDtype)) {
      (void)cc;
      return false;
    } else {
      constexpr int di = tables::ggml_type_index(F::kDtype);
      if constexpr (di < 0) return false;
      else {
        const int b = tables::arch_bucket(cc), band = DIRECT_R1 ? 0 : 1;
        const unsigned mask = FUSE_ACT ? tables::kReachMoeDp4a[b][band][di] : tables::kReachMoeDownDp4a[b][band][di];
        return (mask & (1u << CFG)) != 0;
      }
    }
#endif
  }
}

// Whether block type `dtype` supports k_moe_blocks_q8_dp4a_half (32-value tables-free types plus 256-value
// kMoeDp4aTypes whose <= 8-lane block/shuffle groups stay inside each 16-lane half-warp).
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool is_moe_dp4a_half_type(int dtype) {
  return is_moe_dp4a_half_default_type(dtype) || has_moe_dp4a_variants(dtype);
}

// Whether this build compiles k_moe_blocks_q8_dp4a_half with `c` output columns per half-warp (2 * c outputs per
// warp; c in {1, 2, 4}) for block type `dtype`, row band (`rows == 1` vs `rows > 1`), and compute capability `cc`
// (0: any the build compiles).  Default C = 2 on is_moe_dp4a_half_default_type stays compiled everywhere; with
// FLYX_TUNE_CANDIDATES=1 every C in {1, 2, 4} for is_moe_dp4a_half_type stays compiled for both row bands; else a
// release build compiles only half-warp configs reached by tables on `cc` (tables::kReachMoeDownHalf).
constexpr bool moe_dp4a_half_cfg_compiled(int dtype, int c, int rows = 2, int cc = 0) {
  if (c != 1 && c != 2 && c != 4) return false;
  if (!is_moe_dp4a_half_type(dtype)) return false;
  if (c == 2 && is_moe_dp4a_half_default_type(dtype)) return true;
#if FLYX_TUNE_CANDIDATES
  (void)rows, (void)cc;
  return true;
#else
  const int di = tables::ggml_type_index(dtype);
  return di >= 0 && (tables::kReachMoeDownHalf[tables::arch_bucket(cc)][rows == 1 ? 0 : 1][di] & (1u << c)) != 0;
#endif
}

// Compile-time reachability predicate for a k_moe_blocks_q8_dp4a_half template instance on compute capability `cc`.
template <class F, int C, bool DIRECT_R1>
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool moe_dp4a_half_kernel_active(int cc) {
  if constexpr ((C != 1 && C != 2 && C != 4) || !is_moe_dp4a_half_type(F::kDtype)) {
    (void)cc;
    return false;
  } else if constexpr (C == 2 && is_moe_dp4a_half_default_type(F::kDtype)) {
    (void)cc;
    return true;
  } else {
#if FLYX_TUNE_CANDIDATES
    (void)cc;
    return true;
#else
    constexpr int di = tables::ggml_type_index(F::kDtype);
    if constexpr (di < 0) {
      (void)cc;
      return false;
    } else {
      const int b = tables::arch_bucket(cc), band = DIRECT_R1 ? 0 : 1;
      return (tables::kReachMoeDownHalf[b][band][di] & (1u << C)) != 0;
    }
#endif
  }
}

// The rows of a task of the prompt passes' tensor-core kernel (k_moe_blocks_q8_mmq).
constexpr int kMoeMmqRows = 64;
// The block types it is compiled for: the experts of the GGUFs it is measured on (Inkling-2-Mini UD-Q2_K_XL and
// UD-IQ3_XXS: IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS gate|up, MXFP4, Q2_0, IQ4_NL down; NVFP4: Q8_0; Qwen4-35B-A3B
// UD-IQ4_XS: IQ4_XS gate|up, Q4_K down, Q5_K MTP; UD-Q4_K_XL: Q4_K and Q5_K gate|up, Q5_K and Q6_K down; Cascade-3
// Q4_K_M: Q5_0 and Q8_0 up and down, its widths no whole K-quant blocks; Nemotron-3-Nano IQ4_XS/Q4_0: Q4_0) and the K
// and I types next to them (Q2_K, Q3_K, IQ3_S); every type costs some 70 KB of the release EXE (sm_80/89/120).  The
// others' (Q4_1, Q5_1, IQ1_M) prompt passes keep the kernels with the rounds' bits (moe.cu's moe_mma_rows: in a dense
// chunk k_moe_blocks_q8_wide or k_moe_blocks_q8_mma on tasks of 16 or 32 rows, as moe_blocks_impl.cuh's launch_mma_q8
// picks, else dp4a); numerics class K holds either way.
constexpr bool moe_mmq_type(int dtype) {
  switch (dtype) {
    case FLYX_DT_GGML_IQ1_S:
    case FLYX_DT_GGML_IQ2_XXS:
    case FLYX_DT_GGML_IQ2_XS:
    case FLYX_DT_GGML_IQ2_S:
    case FLYX_DT_GGML_IQ3_XXS:
    case FLYX_DT_GGML_IQ3_S:
    case FLYX_DT_GGML_IQ4_NL:
    case FLYX_DT_GGML_IQ4_XS:
    case FLYX_DT_GGML_MXFP4:
    case FLYX_DT_GGML_Q2_0:
    case FLYX_DT_GGML_Q2_K:
    case FLYX_DT_GGML_Q3_K:
    case FLYX_DT_GGML_Q4_0:
    case FLYX_DT_GGML_Q4_K:
    case FLYX_DT_GGML_Q5_0:
    case FLYX_DT_GGML_Q5_K:
    case FLYX_DT_GGML_Q6_K:
    case FLYX_DT_GGML_Q8_0:
      return true;
    default:
      return false;
  }
}

// What moe.cu decided for a call's part on packed blocks, its rows staged and grouped in the scratch.
struct MoeBlockRun {
  // The rows of a tensor-core task (moe_mma_rows): 64 the prompt passes' kernel, 16 or 32 (the type's mma_rows) the
  // kernels with the rounds' bits; 0 the dp4a kernel.
  int mma = 0;
  int dp4a = 0;             // the dp4a kernel's configuration, one compiled for the type (moe_dp4a_cfg_compiled)
  int max_tiles = 0;        // the most tasks the scratch holds (0: none grouped, a row's experts by their ids)
  bool exact_situ = false;  // gate|up: moe_situ_exact's activation, of one its betas say alone (moe_act_base)
  bool preload = false;     // down: its weights may be read ahead of the launch's wait
};
struct MoeBlockOps {
  bool mins;  // F::kFlatRun != 0 (requires q8_s half-group sums during staging)
  bool mmq;   // moe_mmq_type: the prompt kernel is compiled for the type
  using GateUp = void(const MoeGateUp& p, const MoeScratch* sc, const MoeBlockRun& run, const Launch& L);
  GateUp* gu;
  // True: the pairs are in down_buf (down16), to be summed; false: summed in out.
  bool (*down)(const MoeDown& p, const MoeScratch* sc, const MoeBlockRun& run, const Launch& L);
  // The hybrid cold experts' finish (hybrid.cu), of the types the mailbox takes (moe_hybrid_type).
  void (*hybrid_finish)(const HybridFinish& a, bool fuse_act, int pairs, cudaStream_t st);
  // Whole-expert hybrid down finish (hybrid.cu; moe_hybrid_down_type): coalesced copy when in time, dp4a down when
  // late.
  void (*hybrid_finish_down)(const HybridFinish& a, int pairs, cudaStream_t st) = nullptr;
  // Only the staged dp4a kernels (NVFP4's planes in 8 bits, moe_blocks_nvfp4.cu): rounds and passes of 16 rows or
  // fewer, the dp4a tile's tasks whatever their density (moe_mma_rows does not apply).
  bool rounds_only = false;
  // The rows of a task of the tensor-core kernels with the rounds' bits for M (row, expert) pairs over n_experts,
  // rows of K values: 16, or 32 where the wide kernel takes two tiles a task (moe_blocks_impl.cuh, moe_wide_rows).
  // null: 16.
  int (*mma_rows)(int M, int n_experts, int K) = nullptr;
  // gu with out_q8 (I % 32 == 0), bit for bit gu then moe_stage_q8.  In a round: kNoLocalTable<F> types and the
  // 256-value kMoeDp4aTypes with Q8Local (IQ3_XXS, IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS).
  GateUp* gu_q8out = nullptr;
  // In a prompt pass (mma 64): gateless RELU2 experts of kMoeFastType<F>, K % 64 == 0.
  GateUp* gu_mmq_q8out = nullptr;
};

// The block types with a hybrid finish and a hybrid down finish: every one the mailbox takes (hybrid_mailbox.h), so
// that the GPU can compute any visit it handed over; bf16 rows (float32 inputs) have theirs in moe_bf16.cu.
constexpr bool moe_hybrid_type(int dtype) { return cold_split_dot_type(dtype) && !cold_split_f32_input(dtype); }
constexpr bool moe_hybrid_down_type(int dtype) { return cold_hybrid_down_type(dtype); }

const MoeBlockOps* moe_block_ops_legacy(int dtype);   // Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 MXFP4 Q2_0
const MoeBlockOps* moe_block_ops_k(int dtype);        // Q2_K Q3_K Q4_K Q5_K Q6_K
const MoeBlockOps* moe_block_ops_iq_low(int dtype);   // IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ2_S
const MoeBlockOps* moe_block_ops_iq_high(int dtype);  // IQ3_XXS IQ3_S IQ4_NL IQ4_XS
// FLYX_DT_GGML_NVFP4: NVFP4 experts' planes in 8 bits (moe_nvfp4_rounds=q8; moe.cu's nvfp4_q8_view), rounds only.
const MoeBlockOps* moe_block_ops_nvfp4(int dtype);

}  // namespace flyx::cuda
