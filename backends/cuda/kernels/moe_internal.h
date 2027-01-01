// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the sparse MoE kernel files share on the host: moe.cu chooses a layer's kernels and calls the others' launches.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/hybrid_mailbox.h"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

// ---- The routed pairs' tasks (moe_tasks.cu) ------------------------------------------------
constexpr int kMaxGridY = 65535;  // the hardware's blocks along y

// The most tasks of bm rows that M pairs over E experts make.
inline int max_work_tiles(int M, int E, int bm) {
  const int k_max = std::min(E, M);
  return k_max + (M - k_max) / bm;
}

// Maximum rows per MoE task group so max_work_tiles(rows * top_k, n_experts, bm) <= kMaxGridY and rows <= kMaxGridY
// (CUDA hardware limit maxGridSize[1] == 65,535).
inline int moe_grid_rows(int n_experts, int top_k, int bm) {
  const int tk = std::max(1, top_k);
  const size_t max_pairs =
      n_experts < kMaxGridY ? size_t(kMaxGridY - n_experts) * size_t(std::max(1, bm)) + size_t(n_experts)
                            : size_t(kMaxGridY);
  return std::max(1, int(std::min<size_t>(max_pairs / size_t(tk), size_t(kMaxGridY))));
}

// M pairs of E experts into tasks of bm rows, or a plan's (sc's pairs, tasks and n_tasks).  first >= 0: a bank's pairs
// alone, its experts from id first.  wide: a prompt pass's pairs by the kernels for many.  L: as a programmatic
// dependent of it; due: the experts still arriving, last.
void group_tasks(const int* eidx, int M, int E, int bm, const MoeScratch* sc, cudaStream_t st, int first,
                 bool wide = false, const Launch* L = nullptr, const uint32_t* due = nullptr);
void group_tasks(const int* eidx, int M, int E, const MoeTaskPlan& plan, const MoeScratch* sc, cudaStream_t st,
                 int first);
bool tiles_serve(int grouped, int bm, int rows);
MoeTaskPlan mxfp4_bf16_plan(bool pass, int tuning, int M, int E, int rows);
MoeScratch class_view(const MoeScratch& sc, const MoeTaskPlan& plan, int k);

// ---- The rows apart from the products (moe_rows.cu) ----------------------------------------
// Whether the GGML block (packed) path launches its 8-bit staging and its weighted sum as programmatic dependents
// (launch_dependent).  It pays under an NVFP4 expert file's q8 rounds (measured as q8x in f78df819, A5's K1).
// Elsewhere the early launches sit resident, waiting, beside the large dp4a gate|up kernels and take their SM slots:
// UD-Q2_K_XL's plain decoding lost 0.9% (IQ2_S's one-row gate|up +2.6%), so those launches stay plain there.  Either
// way the same bits.
inline bool packed_pdl(const Launch& L) { return opts(L).moe_nvfp4_rounds == kNvfp4RoundsQ8; }

// Whether a call stages its chunk of rc of its `rows` rows in form `kind`, updating the caller's record (BankRange::
// staged; null: always).  A call that takes its rows in one chunk skips the staging when an
// earlier bank call of the same projection left them whole in that form.  The stage buffer's views alias, so a
// staging in any form, or of a part of the rows, leaves the record saying only that.
bool stage_inputs(MoeStaged* staged, MoeStaged kind, int rc, int rows);
void stage_q8_dependent(const float* x, int ldx, int K, int rows, const MoeScratch& sc, bool mins, const Launch& L);
void stage_mxfp8(const float* x, int ldx, int K, int rows, const MoeScratch& sc, const Launch& L);
void stage_bf16(const float* x, int ldx, int K, int rows, bf16* out, const Launch& L);

// Chunks of down pairs to rows: launch_weighted_sum chooses the kernel (moe_rows.cu), weighted_sum is the plain one.
void launch_weighted_sum(const float* down_buf, const float* ew, int rows, int top_k, int H, float* out, int ld_out,
                         bool accumulate, const Launch& L, bool pdl = true, const __half* down16 = nullptr,
                         const int* eidx = nullptr, const float* bias = nullptr);
void weighted_sum(const float* down_buf, const float* ew, int rows, int top_k, int H, float* out, int ld_out,
                  bool accumulate, const int* eidx, const float* bias, cudaStream_t st);

// ---- NVFP4 experts on the tensor cores (moe_nvfp4.cu) ---------------------------------------
bool nvfp4_prompt(const Launch& L, int rows);
int nvfp4_group_rows(const MoeScratch* sc, int top_k);
bool nvfp4_a4_take(const Launch& L, int a_rows, int K, const MoeScratch* sc, int terms = kMoeA4Terms);
// moe_bank_gate_up's and moe_bank_down's calls on NVFP4 planes, or on the groups of gt (group_base set).  act16: the
// activations in bf16 (out points at them).  terms: the FP4 terms an input is quantized to.  first: BankRange::first.
int nvfp4_gate_up(const float* x, int ldx, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                  const MoeAct& mact, bool fuse_act, float* out, int ld_out, const MoeScratch* sc, const Launch& L,
                  int first, MoeStaged* staged = nullptr, const ExpertGroupTable& gt = {},
                  const ExpertGroupTable& gt_up = {}, int grouped_in = 0, int terms = kMoeA4Terms,
                  bool act16 = false);
// act_bf16: a round's activations already in bf16; act16: a pass's.  kept_pairs: moe_bank_down_grouped_nvfp4_keep.
void nvfp4_down(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows, int top_k,
                int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc, const Launch& L,
                const bf16* act_bf16, int grouped, int first, bool defer_reduce, MoeStaged* staged = nullptr,
                const float* bias = nullptr, const ExpertGroupTable& gt = {}, const SharedExpertSum& shared = {},
                bool* kept_pairs = nullptr, int terms = kMoeA4Terms, const bf16* act16 = nullptr);

// ---- bf16 experts (moe_bf16.cu) -------------------------------------------------------------
int bf16_gate_up(const float* x, int ldx, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                 const MoeAct& mact, bool fuse_act, float* out, int ld_out, const MoeScratch* sc, const Launch& L,
                 BankRange bank, const ExpertGroupTable* gt);
void bf16_down(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows, int top_k,
               int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc, const Launch& L,
               int grouped, BankDispatch dispatch, const float* bias, const ExpertGroupTable* gt);
void hybrid_finish_bf16(const HybridFinish& a, bool fuse_act, int pairs, cudaStream_t st);

}  // namespace flyx::cuda
