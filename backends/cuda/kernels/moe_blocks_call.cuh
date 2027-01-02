// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the packed experts' kernels without tensor cores take (MoeCall), and how they read it: a launch's tasks, the
// columns of an expert by where their blocks start, and a column's units of 32 values.  moe_blocks_dp4a.cuh has the
// kernels on 8-bit inputs, moe_blocks_exact.cuh those on 16-bit ones.
#pragma once

#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/expert_base.cuh"
#include "backends/cuda/kernels/gemm_blocks_types.cuh"
#include "backends/cuda/kernels/gemm_internal.h"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/moe_act.cuh"

namespace flyx::cuda {
namespace {

// ---- What a launch takes ------------------------------------------------------------------------------------------

// A fused activation: of its two betas (moe_act_base), or with MACT (gpt-oss's instances) act's own.
struct MoeFusedAct {
  MoeAct act{};
  float beta = 0.f, linear_beta = 0.f;
  bool exact = false;
  template <bool MACT>
  __device__ __forceinline__ float of(float gate, float up, int e, int col, int I) const {
    return moe_act_of<MACT>(act, beta, linear_beta, gate, up, e, col, I, exact);
  }
};

template <class Rows>
struct MoeCall {
  Tables T;
  Rows x;
  ExpertMat w, up;  // gate | up in one matrix, a gate and its up, or the one matrix of raw columns
  int K = 0;
  int cols = 0;     // the outputs of a row: a fused activation's I, else w.N
  // One row: its experts' ids (of a bank those inside it).  More: the tasks.  A pair's row is the pair / row_div.
  const int* eidx = nullptr;
  const MoeTask* tasks = nullptr;
  const int *n_tasks = nullptr, *pairs = nullptr;
  int row_div = 1;
  BankRange bank{};
  MoeFusedAct act{};
};

// The tasks (none without scratch) and the activation of a gate|up launch on rows x (fused, or its matrix's raw
// columns), and a down's.
template <class Rows>
MoeCall<Rows> moe_call(const Rows& x, const MoeGateUp& p, const MoeScratch* sc, bool exact_situ) {
  MoeCall<Rows> a{block_tables(), x, p.W, p.W_up, p.K, p.fuse_act ? p.I : p.W.N, p.eidx};
  if (sc) a.tasks = sc->tasks, a.n_tasks = sc->n_tasks, a.pairs = sc->pairs;
  a.row_div = p.top_k, a.bank = p.bank;
  a.act = {p.act, moe_situ_beta(p.act), moe_situ_linear_beta(p.act), exact_situ};
  return a;
}
template <class Rows>
MoeCall<Rows> moe_call(const Rows& x, const MoeDown& p, const MoeScratch* sc) {
  MoeCall<Rows> a{block_tables(), x, p.W, {}, p.K, p.H, p.eidx};
  if (sc) a.tasks = sc->tasks, a.n_tasks = sc->n_tasks, a.pairs = sc->pairs;
  a.bank = p.bank;
  return a;
}

// Rows staged in 8 bits, units of 32 values: the values, a unit's scale and (types with minimums) the sums of its
// halves.
struct MoeQ8Rows {
  const int8_t* values = nullptr;
  const float *scales = nullptr, *sums = nullptr;
};
using MoeQ8Call = MoeCall<MoeQ8Rows>;
inline MoeQ8Rows moe_q8_rows(const MoeScratch& sc) { return {sc.q8_a, sc.q8_d, sc.q8_s}; }

// Block `at` of the launch's pairs: an expert of its one row (ONE_ROW), or a task.  False: none for this launch (past
// the tasks; outside the bank; an id below 0, a pair the CPU computes, hybrid_publish).
template <bool ONE_ROW, class Rows>
__device__ __forceinline__ bool moe_take_task(const MoeCall<Rows>& a, int at, MoeTask& t) {
  if constexpr (!ONE_ROW) {
    if (at >= *a.n_tasks) return false;
    t = a.tasks[at];
    return true;
  }
  t = {a.eidx[at], at, 1};
  if (t.expert < 0) return false;
  if (a.bank.first < 0) return true;
  t.expert -= a.bank.first;
  return t.expert >= 0 && t.expert < a.bank.count;
}
template <bool ONE_ROW, class Rows>
__device__ __forceinline__ int moe_task_pair(const MoeCall<Rows>& a, const MoeTask& t, int b) {
  return ONE_ROW ? t.p0 : a.pairs[t.p0 + b];
}

// ---- An expert's columns and their units ---------------------------------------------------------------------------

// A run of a matrix's columns (rows of its expert p) by where the first one's blocks start: a register for all of them,
// where pointers took four each.
struct MoeRun {
  ExpertPlanes<uint16_t> p;
  uint32_t first, blocks;  // of the first column, and a column's
  int last;                // the run's last column inside the matrix: one past it reads that, and is written nowhere
};
__device__ __forceinline__ MoeRun moe_run(const ExpertPlanes<uint16_t>& p, int N, int blocks, int n) {
  n = min(n, N - 1);
  return {p, (uint32_t(p.at) * N + n) * blocks, uint32_t(blocks), N - 1 - n};
}

// Column col's gate and up in expert e (raw columns: `gate` alone), a run of each.
struct MoeRuns {
  MoeRun gate, up;
};
template <class F, bool FUSED, class Rows>
__device__ __forceinline__ MoeRuns moe_runs(const MoeCall<Rows>& a, int e, int col) {
  const int N = a.w.N, blocks = a.K / F::kValues;
  const MoeRun gate = moe_run(expert_planes(a.w.table, e, a.w.blk.data, a.w.blk.scales, a.w.rs), N, blocks, col);
  MoeRun up = gate;
  if constexpr (FUSED) {
    if (a.up.table.group_base)
      up = moe_run(expert_up_planes(a.w.table, a.up.table, e, gate.p), N, blocks, col);
    else if (a.up.n_experts)
      up = moe_run({a.up.blk.data, a.up.blk.scales, a.up.rs, e}, N, blocks, col);
    else
      up = moe_run(gate.p, N, blocks, col + a.cols);
  }
  return {gate, up};
}

// A type whose unit holds its scales (FNvfp4Planes), the others' lying beside the blocks' codes.
template <class F, class = void>
constexpr bool kNoExternalScale = false;
template <class F>
constexpr bool kNoExternalScale<F, std::void_t<decltype(F::kNoExternalScale)>> = F::kNoExternalScale;

// A column's unit: its codes as signed bytes, their scales and minimums by sub-group.
struct MoeWeightUnit {
  uint32_t w[8];
  float f[2], m[2];
};

// The AHEAD units of its columns a lane has on their way.
template <class F, int AHEAD>
struct MoeUnits {
  static constexpr int GROUPS = F::kValues / 32;
  typename F::Unit unit[AHEAD];
  uint32_t scales[AHEAD];  // as stored, two a word

  // Unit u of column c of r, one of this lane's.
  __device__ __forceinline__ void load(int slot, const MoeRun& r, int c, int lane, uint32_t u) {
    const size_t at = r.first + uint32_t(min(c, r.last)) * r.blocks + u / uint32_t(GROUPS);
    unit[slot] = block_unit<F>(r.p.codes, r.p.scales, at, lane % GROUPS);
    if constexpr (!kNoExternalScale<F>) scales[slot] = block_scales_word<F>(r.p.codes, r.p.scales, at);
  }
  template <class Local>
  __device__ __forceinline__ MoeWeightUnit decode(const Tables& T, const Local& local, int slot, int lane) const {
    MoeWeightUnit d;
    float s0 = 0.f, s1 = 0.f;
    if constexpr (!kNoExternalScale<F>) {
      s0 = scale_bits<F>(scales[slot]);
      if constexpr (F::kScales > 1) s1 = scale_bits<F>(scales[slot] >> 16);
    }
    F::unit_codes(T, local, unit[slot], lane % GROUPS, d.w);
    F::unit_factors(unit[slot], lane % GROUPS, s0, s1, d.f, d.m);
    return d;
  }
};

// run(the tables F's units decode with): in the block's shared memory, or none.
template <class F, class Run>
__device__ __forceinline__ void moe_with_tables(const Tables& T, Run&& run) {
  using Local = typename F::Q8Local;
  if constexpr (std::is_same_v<Local, Q8EmptyLocal>) {
    run(Local{});
  } else {
    __shared__ Local local;
    F::q8_tables(T, local);
    __syncthreads();
    run(local);
  }
}

}  // namespace
}  // namespace flyx::cuda
