// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the sparse MoE kernel files share on the host: moe.cu chooses a layer's kernels and calls the others' launches.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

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

// M pairs of E experts (first >= 0: a bank's alone, its experts from id first) into the tasks of `plan`, in sc's pairs,
// tasks and n_tasks.  dependent: launched as a programmatic dependent of L; due: then the experts still arriving last.
void group_tasks(const int* eidx, int M, int E, const MoeTaskPlan& plan, const MoeScratch& sc, const Launch& L,
                 int first, bool dependent = false, const uint32_t* due = nullptr);
bool tiles_serve(int grouped, int code, int rows);
MoeScratch class_view(const MoeScratch& sc, const MoeTaskPlan& plan, int k);

// ---- A call, p a MoeGateUp or a MoeDown ----------------------------------------------------
// Whether a call of `rows` rows is a prefill pass's of more than FLYX_MAX_ROWS rows (the pass's, Launch::pass_rows,
// where a caller splits one).  A round of any width (Launch::round_rows: a wide lookup round's 17..64 rows too) takes a
// round's kernels and inputs, every row a 1..16-row round's bits.
inline bool prompt_pass(const Launch& L, int rows) {
  return !L.round_rows && (L.pass_rows > 0 ? L.pass_rows : rows) > FLYX_MAX_ROWS;
}

// Whether sc groups W's experts' pairs.
inline bool tiles_fit(const MoeScratch* sc, const ExpertMat& W, int top_k) {
  return sc && sc->tasks && sc->n_tasks && sc->pairs && W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
}

// run(part, its first row) for the call in parts of at most `chunk` rows, and the code of the tasks it leaves for every
// row at once: run's where one part holds them, else 0.
template <class Call, class Run>
int each_part(const Call& p, int chunk, Run&& run) {
  if (p.rows <= chunk) return p.rows > 0 ? run(p, 0) : 0;
  if (p.staged) *p.staged = MoeStaged::none;
  for (int r0 = 0; r0 < p.rows; r0 += chunk) run(p.part(r0, std::min(chunk, p.rows - r0)), r0);
  return 0;
}

// The scratch of a down call's part from row r0: a sum after the last bank reads every pair of the call's rows from
// down_buf, each part's at their own place.
inline MoeScratch part_scratch(const MoeDown& p, const MoeScratch& sc, int r0) {
  MoeScratch part = sc;
  const size_t at = p.defer_reduce ? size_t(r0) * p.top_k * p.H : 0;
  part.down_buf += at;
  if (part.down16) part.down16 += at;
  return part;
}

// Tasks of bm rows for a part's pairs, and the part's pairs in them unless those it was given serve (true: launched).
template <class Call>
MoeTaskPlan tasks_of(const Call& p, int bm) {
  return moe_task_plan(bm, max_work_tiles(p.rows * p.top_k, p.W.n_experts, bm));
}
template <class Call>
bool group_rows(const Call& p, const MoeTaskPlan& plan, const MoeScratch& sc, const Launch& L,
                bool dependent = false) {
  if (tiles_serve(p.grouped, moe_task_plan_code(plan), p.rows)) return false;
  const ExpertGroupTable& table = p.W.table;
  group_tasks(p.eidx, p.rows * p.top_k, p.W.n_experts, plan, sc, L, p.bank.first, dependent,
              table.group_experts == 1 ? table.arrivals.due : nullptr);
  return true;
}

// run(fused, own) with the constants a gate|up kernel's instances are told apart by: whether it applies the activation,
// and whether by its MoeAct and not SiTU's two betas (moe_act_base).
template <class Run>
void gate_up_instance(const MoeGateUp& p, Run&& run) {
  if (!p.fuse_act) run(std::false_type{}, std::false_type{});
  else if (moe_act_base(p.act)) run(std::true_type{}, std::false_type{});
  else run(std::true_type{}, std::true_type{});
}

// Whether a part stages its rows in form `kind`, the caller's record of the stage buffer updated.  The buffer's views
// alias, so a staging in any form leaves the record saying only that.
inline bool stage_inputs(MoeStaged* staged, MoeStaged kind) {
  if (staged && *staged == kind) return false;
  if (staged) *staged = kind;
  return true;
}

// ---- The rows apart from the products (moe_rows.cu) ----------------------------------------
// Whether the GGML block (packed) path launches its 8-bit staging and its weighted sum as programmatic dependents
// (launch_dependent).  It pays under an NVFP4 expert file's q8 rounds (measured as q8x in f78df819, A5's K1).
// Elsewhere the early launches sit resident, waiting, beside the large dp4a gate|up kernels and take their SM slots:
// UD-Q2_K_XL's plain decoding lost 0.9% (IQ2_S's one-row gate|up +2.6%), so those launches stay plain there.  Either
// way the same bits.
inline bool packed_pdl(const Launch& L) { return opts(L).moe_nvfp4_rounds == kNvfp4RoundsQ8; }
void stage_q8_dependent(const float* x, int ldx, int K, int rows, const MoeScratch& sc, bool mins, const Launch& L);
void stage_mxfp8(const float* x, int ldx, int K, int rows, const MoeScratch& sc, const Launch& L);
void stage_bf16(const float* x, int ldx, int K, int rows, bf16* out, const Launch& L);

// A part's down pairs in sc (down_buf, or down16) summed to its rows, with the shared expert's product where the call
// has one.
void sum_pairs(const MoeDown& p, const MoeScratch& sc, const Launch& L, bool dependent = true);

// ---- A format's kernels, the call checked (moe.cu) -------------------------------------------
int nvfp4_gate_up(const MoeGateUp& p, const MoeScratch* sc, const Launch& L);  // moe_nvfp4.cu: tensor cores
bool nvfp4_down(const MoeDown& p, const MoeScratch* sc, const Launch& L);      // moe_down's return
int bf16_gate_up(const MoeGateUp& p, const MoeScratch* sc, const Launch& L);   // moe_bf16.cu
void bf16_down(const MoeDown& p, const MoeScratch* sc, const Launch& L);

bool nvfp4_prompt(const Launch& L, int rows);
int nvfp4_group_rows(const MoeScratch* sc, int top_k);
bool nvfp4_a4_take(const Launch& L, int a_rows, int K, const MoeScratch* sc, int terms = kMoeA4Terms);
void hybrid_finish_bf16(const HybridFinish& a, bool fuse_act, int pairs, cudaStream_t st);

}  // namespace flyx::cuda
