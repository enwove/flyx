// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The rounds' expert GEMMs on inputs staged in 8 bits, without tensor cores (dp4a), for GGML blocks and NVFP4 planes:
// one tile of a warp's columns for three kernels.  k_moe_blocks_q8_dp4a writes the outputs in float32 (a fused
// activation also in bf16), k_moe_blocks_q8_dp4a_q8out a fused activation in the 8 bits the down projection reads, and
// k_hybrid_finish what a visit's CPU was late with.  Included by moe_blocks_impl.cuh.
//
// A tile takes one row (rounds of a row: the row's experts by their ids) or a task's up to 4.  Lane l sums units l,
// l + 32, ... of a column (a unit: 32 values of K) in ascending order, each unit's products an exact integer times its
// scales in float32, and the warp adds its lanes' sums by the fixed tree (xor 1, 2, 4, 8, 16).  So a row's output has
// the same bits from every form of the tile and beside any other rows, as from the tensor-core kernels of
// moe_blocks_impl.cuh: the forms differ in what a lane has on its way and holds, which the variant tables choose by.
#pragma once

#include <stdexcept>
#include <string>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/int8_tile.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/expert_base.cuh"
#include "backends/cuda/kernels/gemm_blocks_types.cuh"
#include "backends/cuda/kernels/gemm_internal.h"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/moe_act.cuh"
#include "backends/cuda/kernels/moe_blocks_ops.h"
#include "backends/cuda/kernels/moe_blocks_scales.cuh"

namespace flyx::cuda {
namespace {

// ---- What a launch takes ------------------------------------------------------------------------------------------

// Rows staged in 8 bits, units of 32 values: the values, a unit's scale and (types with minimums) the sums of its
// halves.
struct MoeQ8Rows {
  const int8_t* values = nullptr;
  const float *scales = nullptr, *sums = nullptr;
};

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

struct MoeDp4aCall {
  Tables T;
  MoeQ8Rows x;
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

// The staged rows, tasks and activation of a gate|up launch (fused, or its matrix's raw columns) and of a down's.
inline MoeDp4aCall moe_dp4a_call(const MoeGateUp& p, const MoeScratch& sc, bool exact_situ) {
  MoeDp4aCall a{block_tables(), {sc.q8_a, sc.q8_d, sc.q8_s}, p.W, p.W_up, p.K, p.fuse_act ? p.I : p.W.N, p.eidx,
                sc.tasks, sc.n_tasks, sc.pairs, p.top_k, p.bank};
  a.act = {p.act, moe_situ_beta(p.act), moe_situ_linear_beta(p.act), exact_situ};
  return a;
}
inline MoeDp4aCall moe_dp4a_call(const MoeDown& p, const MoeScratch& sc) {
  return {block_tables(), {sc.q8_a, sc.q8_d, sc.q8_s}, p.W, {}, p.K, p.H, p.eidx,
          sc.tasks, sc.n_tasks, sc.pairs, 1, p.bank};
}

// Block `at` of the launch's pairs: an expert of its one row (ONE_ROW), or a task.  False: none for this launch (past
// the tasks; outside the bank; an id below 0, a pair the CPU computes, hybrid_publish).
template <bool ONE_ROW>
__device__ __forceinline__ bool moe_take_task(const MoeDp4aCall& a, int at, MoeTask& t) {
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
template <bool ONE_ROW>
__device__ __forceinline__ int moe_task_pair(const MoeDp4aCall& a, const MoeTask& t, int b) {
  return ONE_ROW ? t.p0 : a.pairs[t.p0 + b];
}

// ---- The tile ------------------------------------------------------------------------------------------------------

// A tile's form.  C columns a warp, each of them gate and up under their activation (FUSED), or raw; WARPS a block.
// HALF: where K <= 512 a column has 16 units at most and lanes 16..31 of its warp none, so each half of a warp takes C
// columns of its own (its tree: half_warp_tree_sum).  PRELOAD: the pairs were written before the kernel ahead of this
// one, so a lane sends for its first units before it waits for that kernel.
template <bool FUSED_, int C_, int WARPS_, bool HALF_ = false, bool PRELOAD_ = false, bool MACT_ = false>
struct MoeTile {
  static constexpr bool FUSED = FUSED_, HALF = HALF_, PRELOAD = PRELOAD_, MACT = MACT_;
  static constexpr int C = C_, WARPS = WARPS_;
};
// How a lane walks K: AHEAD units on their way behind the one it sums, in the order it takes them (column by column,
// then 32 units on).  HOLD: every row's values stay in registers over the columns, else each column reads them again.
template <int AHEAD_, bool HOLD_>
struct MoeWalk {
  static constexpr int AHEAD = AHEAD_;
  static constexpr bool HOLD = HOLD_;
};

// Unit `at` of the staged rows.
struct MoeQ8Unit {
  uint4 lo, hi;
  float scale;
  float2 sums;
};
template <bool MINS>
__device__ __forceinline__ MoeQ8Unit moe_q8_unit(const MoeQ8Rows& rows, uint32_t at) {
  const auto* v = reinterpret_cast<const uint4*>(rows.values + size_t(at) * 32);
  MoeQ8Unit x{v[0], v[1], rows.scales[at], {}};
  if constexpr (MINS) x.sums = reinterpret_cast<const float2*>(rows.sums)[at];
  return x;
}

// A column's unit: its codes as signed bytes, their scales and minimums by sub-group.
struct MoeWeightUnit {
  uint32_t w[8];
  float f[2], m[2];
};

// acc + the unit's product with the row's: the sub-groups' integer sums times their scales, one after the other.
template <class F>
__device__ __forceinline__ void moe_dp4a_dot(const MoeWeightUnit& d, const MoeQ8Unit& x, float& acc) {
  constexpr bool MINS = F::kFlatRun != 0;
  const int s0 = dot16(d.w, x.lo, 0);
  if constexpr (F::kSub == 32) {
    acc = fmaf(float(dot16(d.w + 4, x.hi, s0)), x.scale * d.f[0], acc);
    if constexpr (MINS) acc = fmaf(x.sums.x + x.sums.y, d.m[0], acc);
  } else {
    acc = fmaf(float(s0), x.scale * d.f[0], acc);
    if constexpr (MINS) acc = fmaf(x.sums.x, d.m[0], acc);
    acc = fmaf(float(dot16(d.w + 4, x.hi, 0)), x.scale * d.f[1], acc);
    if constexpr (MINS) acc = fmaf(x.sums.y, d.m[1], acc);
  }
}

// A type whose unit holds its scales (FNvfp4Planes), the others' lying beside the blocks' codes.
template <class F, class = void>
constexpr bool kNoExternalScale = false;
template <class F>
constexpr bool kNoExternalScale<F, std::void_t<decltype(F::kNoExternalScale)>> = F::kNoExternalScale;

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

// The AHEAD units of its columns a lane has on their way.
template <class F, int AHEAD>
struct MoeUnits {
  static constexpr int GROUPS = F::kValues / 32;
  typename F::Unit unit[AHEAD];
  uint32_t scales[AHEAD];  // up to two 16-bit scales per word

  // Unit u of column c of r, one of this lane's.
  __device__ __forceinline__ void load(int slot, const MoeRun& r, int c, int lane, uint32_t u) {
    const size_t at = r.first + uint32_t(min(c, r.last)) * r.blocks + u / uint32_t(GROUPS);
    const auto plane = MoeScaleRow<F>::at(r.p.scales, 0);
    unit[slot] = block_unit<F>(r.p.codes, plane.head(), at, lane % GROUPS);
    if constexpr (!kNoExternalScale<F>) scales[slot] = plane.word(r.p.codes, at);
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

// warp_tree_sum of 16 streams in a half-warp whose other 16 hold +0.f: the tree 1, 2, 4, 8 within the half (lanes
// 0..15 and 16..31 alike), then the xor-16 step's addition of the other half's +0.f sum (-0.f becomes +0.f there, as in
// warp_tree_sum).
__device__ __forceinline__ float half_warp_tree_sum(float v) {
#pragma unroll
  for (int o = 1; o < 16; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return __fadd_rn(v, 0.f);
}

// The outputs of task t's (at most BT) rows in column block `block`, each handed by a lane of its own to put(b, pair,
// column, value).
template <class F, class Tile, class Walk, int BT, bool ONE_ROW, class Local, class Put>
__device__ __forceinline__ void moe_dp4a_tile(const MoeDp4aCall& a, const Local& local, const MoeTask& t, int block,
                                              Put&& put) {
  constexpr int C = Tile::C, NC = Tile::FUSED ? 2 * C : C, LANES = Tile::HALF ? 16 : 32;
  constexpr int AHEAD = Walk::AHEAD, TURN = AHEAD > NC ? AHEAD / NC : 1;
  constexpr bool MINS = F::kFlatRun != 0;
  static_assert(AHEAD > NC ? AHEAD % NC == 0 : NC % AHEAD == 0);
  static_assert(BT * C <= LANES && LANES % (F::kValues / 32) == 0);
  const int lane = threadIdx.x % LANES, units = a.K / 32, nb = BT < 3 ? BT : opaque(t.nb);
  const int first = (block * Tile::WARPS + int(threadIdx.x / 32)) * (32 / LANES) * C;
  const int col = first + int(threadIdx.x % 32 / LANES) * C;
  const bool idle = first >= a.cols;  // the warp: where one lane stays, all take its shuffles

  const int N = a.w.N, blocks = a.K / F::kValues;
  const MoeRun gate =
      moe_run(expert_planes(a.w.table, t.expert, a.w.blk.data, a.w.blk.scales, a.w.rs), N, blocks, col);
  MoeRun up = gate;
  if constexpr (Tile::FUSED) {
    if (a.up.table.group_base)
      up = moe_run(expert_up_planes(a.w.table, a.up.table, t.expert, gate.p), N, blocks, col);
    else if (a.up.n_experts)
      up = moe_run({a.up.blk.data, a.up.blk.scales, a.up.rs, t.expert}, N, blocks, col);
    else
      up = moe_run(gate.p, N, blocks, col + a.cols);
  }
  MoeUnits<F, AHEAD> units_ahead;
  // The i-th unit the lane takes from group u0 on, where its column has it (HALF: a lane's first is its last).
  const auto load = [&](int i, int u0) {
    if (Tile::HALF && i >= NC) return;
    const int u = u0 + 32 * (i / NC), c = i % NC;
    if (u < units) units_ahead.load(i % AHEAD, c < C ? gate : up, c % C, lane, opaque(u));
  };
  if (!idle) {
#pragma unroll
    for (int i = 0; i < AHEAD; ++i) load(i, lane);
  }
  if constexpr (Tile::PRELOAD) {
    pdl_wait();
    pdl_trigger();
  }
  if (idle) return;

  const float gate_gain = gate.p.gain(), up_gain = Tile::FUSED ? up.p.gain() : 1.f;
  uint32_t row[BT];  // each row's unit 0
#pragma unroll
  for (int b = 0; b < BT; ++b) row[b] = b < nb ? uint32_t(moe_task_pair<ONE_ROW>(a, t, b) / a.row_div) * units : 0u;
  float acc[NC][BT];
#pragma unroll
  for (int c = 0; c < NC; ++c)
#pragma unroll
    for (int b = 0; b < BT; ++b) acc[c][b] = 0.f;

  for (int u0 = lane; u0 < units; u0 += 32 * TURN) {
#pragma unroll
    for (int i = 0; i < TURN; ++i) {
      const int u = u0 + 32 * i;
      if (u >= units) break;
      MoeQ8Unit held[Walk::HOLD ? BT : 1];
      if constexpr (Walk::HOLD) {
#pragma unroll
        for (int b = 0; b < BT; ++b)
          if (b < nb) held[b] = moe_q8_unit<MINS>(a.x, row[b] + opaque(u));
      }
#pragma unroll
      for (int c = 0; c < NC; ++c) {
        const int slot = i * NC + c, at = opaque(u);
        const MoeWeightUnit d = units_ahead.decode(a.T, local, slot % AHEAD, lane);
#pragma unroll
        for (int b = 0; b < BT; ++b) {
          if (b >= nb) break;
          moe_dp4a_dot<F>(d, Walk::HOLD ? held[b] : moe_q8_unit<MINS>(a.x, row[b] + at), acc[c][b]);
        }
        load(slot + AHEAD, u0);
      }
    }
    if constexpr (Tile::HALF) break;
  }

  // Every lane gets every sum; lane b C + c goes on with row b's column c.
  float gate_sum = 0.f, up_sum = 0.f;
#pragma unroll
  for (int b = 0; b < BT; ++b) {
    if (b >= nb) break;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float g = Tile::HALF ? half_warp_tree_sum(acc[c][b]) : warp_tree_sum(acc[c][b]);
      if (lane == b * C + c) gate_sum = g;
      if constexpr (Tile::FUSED) {
        const float v = warp_tree_sum(acc[C + c][b]);
        if (lane == b * C + c) up_sum = v;
      }
    }
  }
  const int b = lane / C, n = col + lane % C;
  if (b >= nb || n >= a.cols) return;
  float v = gate_sum * gate_gain;
  if constexpr (Tile::FUSED) v = a.act.of<Tile::MACT>(v, up_sum * up_gain, t.expert, n, a.cols);
  put(b, moe_task_pair<ONE_ROW>(a, t, b), n, v);
}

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
// run(BT): the tile for a task of nb rows: of one, of up to 4, and (TWO) of two.
template <bool ONE_ROW, bool TWO, class Run>
__device__ __forceinline__ void moe_with_rows(int nb, Run&& run) {
  if constexpr (!ONE_ROW) {
    if (nb > (TWO ? 2 : 1)) return run(std::integral_constant<int, 4>{});
    if constexpr (TWO)
      if (nb > 1) return run(std::integral_constant<int, 2>{});
  }
  run(std::integral_constant<int, 1>{});
}

// ---- The kernels ---------------------------------------------------------------------------------------------------

// A type whose units decode in registers (the 32-value blocks without codebooks, Q4_K, NVFP4 planes): its launches
// have the tasks on the grid's x, so that a column block's tasks run side by side, and one row takes blocks of 4 warps.
template <class F, class = void>
constexpr bool kNoLocalTable = false;
template <class F>
constexpr bool kNoLocalTable<F, std::void_t<decltype(F::kNoLocalTable)>> = F::kNoLocalTable;
constexpr int kMoeDp4aWarps = 8;
template <class F, bool ONE_ROW>
constexpr int kMoeTileWarps = kNoLocalTable<F> && ONE_ROW ? 4 : kMoeDp4aWarps;

// The tile every block type compiles (`columns = 0, units = 0`, candidates.toml), and whether the cubin of compute
// capability cc (0: any) holds the kernel of a tile: that one, those the tables reach, and with FLYX_TUNE_CANDIDATES
// every one.
template <class F, bool FUSED, bool ONE_ROW>
struct MoeDp4aDefault {
  static constexpr int C = FUSED || (kNoLocalTable<F> && ONE_ROW) ? 1 : 2;
  static constexpr int U = kNoLocalTable<F> ? (FUSED ? 1 : 2) : ONE_ROW && sizeof(typename F::Unit) <= 32 ? 2 : 1;
};
template <class F, class Tile, int U, bool ONE_ROW>
__host__ __device__ constexpr bool moe_dp4a_kernel_active(int cc) {
  using Default = MoeDp4aDefault<F, Tile::FUSED, ONE_ROW>;
  constexpr int rows = ONE_ROW ? 1 : 2;
  if (Tile::HALF) return moe_dp4a_half_cfg_compiled(F::kDtype, Tile::C, rows, cc);
  return (Tile::C == Default::C && U == Default::U) ||
         moe_dp4a_cfg_compiled(F::kDtype, moe_dp4a_cfg_of(Tile::C, U), Tile::FUSED, rows, cc, !Tile::FUSED);
}

// U units of each column on their way.  The rows' values are held where a lane has few units to sum (HALF) or few
// columns (MXFP4's raw ones), and a single row's always.
template <class F, class Tile, int U>
struct MoeUnitsAhead {
  static constexpr bool HOLD = Tile::HALF || (std::is_same_v<F, FMXFP4> && !Tile::FUSED);
  template <int BT>
  using Walk = MoeWalk<U * (Tile::FUSED ? 2 : 1) * Tile::C, BT == 1 || HOLD>;
};

// The preceding launch can still be writing the staged rows and the tasks: nothing may read them ahead of pdl_wait()
// (no __ldg, no const __restrict__; PRELOAD reads the tasks alone, written by an earlier one).
template <class F, class Tile, int U, bool ONE_ROW>
__global__ void __launch_bounds__(32 * Tile::WARPS)
    k_moe_blocks_q8_dp4a(MoeDp4aCall a, float* out, int ld_out, bf16* out16) {
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!moe_dp4a_kernel_active<F, Tile, U, ONE_ROW>(__CUDA_ARCH__ / 10)) __trap();
  else
#endif
  {
    constexpr bool TASKS_X = kNoLocalTable<F> || Tile::HALF;
    if constexpr (!Tile::PRELOAD) {
      pdl_wait();
      pdl_trigger();
    }
    MoeTask t;
    if (!moe_take_task<ONE_ROW>(a, int(TASKS_X ? blockIdx.x : blockIdx.y), t)) {
      if constexpr (Tile::PRELOAD) {
        pdl_wait();
        pdl_trigger();
      }
      return;
    }
    moe_with_tables<F>(a.T, [&](const auto& local) {
      using Ahead = MoeUnitsAhead<F, Tile, U>;
      moe_with_rows<ONE_ROW, Ahead::HOLD>(t.nb, [&](auto rows) {
        constexpr int BT = decltype(rows)::value;
        using Walk = typename Ahead::template Walk<BT>;
        moe_dp4a_tile<F, Tile, Walk, BT, ONE_ROW>(
            a, local, t, int(TASKS_X ? blockIdx.y : blockIdx.x), [&](int, int pair, int n, float v) {
              const size_t at = size_t(pair) * ld_out + n;
              if (Tile::FUSED && out16) out16[at] = __float2bfloat16_rn(v);
              else out[at] = v;
            });
      });
    });
  }
}

// ---- The activation straight into the down projection's 8 bits ------------------------------------------------------
// A block computes one group of 32 columns, turns it round in shared memory (a warp a row) and quantizes it as
// moe_stage_q8 does (put_q8).

// The block types with such a kernel: those that decode in registers, those whose tables leave room for two blocks an
// SM (4 KB at most), and MXFP4's gateless experts.
template <class F>
constexpr bool kMoeQ8OutType = kNoLocalTable<F> || std::is_same_v<F, FMXFP4> || has_moe_dp4a_variants(F::kDtype);
template <class F, bool ONE_ROW>
constexpr int kQ8OutWarps = !std::is_same_v<F, FMXFP4> ? 16 : ONE_ROW ? 8 : 4;

// Its tile for BT rows, 32 columns of 16 warps.  U = 1: what 64 registers hold, so that an SM runs two blocks of 512
// threads: for more rows than one, gate and up of a column a warp at a time (two turns).  U = 2: twice the units ahead
// of them, in the registers of one block.
template <class F, bool FUSED, int U, int BT>
struct MoeQ8OutForm {
  static constexpr int C = FUSED && BT > 1 ? 1 : 2, NC = FUSED ? 2 * C : C;
  static constexpr int UNIT = sizeof(typename F::Unit) / 4 + (kNoExternalScale<F> ? 0 : F::kScales);  // in registers
  static constexpr bool WIDE = UNIT > 6 || F::kFlatRun != 0;
  using Tile = MoeTile<FUSED, C, 16>;
  using Walk = MoeWalk<(BT == 1 ? (WIDE ? 2 : NC) : U > 1 ? 2 * NC : 1), (BT < 4)>;
};

// MXFP4's up (K <= 1024: at most four groups of eight units): an octet of lanes a column of a warp's four (one row) or
// two, each group's sums by the octet's tree and then the groups': warp_tree_sum's order.
template <class F, int WARPS, int BT, bool ONE_ROW, class Local, class Put>
__device__ __forceinline__ void moe_octet_tile(const MoeDp4aCall& a, const Local& local, const MoeTask& t, int block,
                                               Put&& put) {
  constexpr int C = 8 / WARPS;
  const int lane = threadIdx.x & 7, units = a.K / 32, nb = BT < 3 ? BT : opaque(t.nb);
  const int col = 32 * block + C * int(threadIdx.x / 8);
  const MoeRun run =
      moe_run(expert_planes(a.w.table, t.expert, a.w.blk.data, a.w.blk.scales, a.w.rs), a.w.N, units, col);
  uint32_t row[BT];  // each row's unit 0
#pragma unroll
  for (int b = 0; b < BT; ++b) row[b] = b < nb ? uint32_t(moe_task_pair<ONE_ROW>(a, t, b) / a.row_div) * units : 0u;
  float sums[4][C][BT]{};
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int u = g * 8 + lane;
    if (g * 8 >= units) break;
    MoeUnits<F, C> column;
    MoeWeightUnit d[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
      column.load(c, run, c, lane, u);
      d[c] = column.decode(a.T, local, c, lane);
    }
#pragma unroll
    for (int b = 0; b < BT; ++b) {
      if (b >= nb) break;
      const MoeQ8Unit x = moe_q8_unit<false>(a.x, row[b] + u);
#pragma unroll
      for (int c = 0; c < C; ++c) {
        float& s = sums[g][c][b];
        moe_dp4a_dot<F>(d[c], x, s);
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) s += __shfl_xor_sync(~0u, s, o);
      }
    }
  }
#pragma unroll
  for (int b = 0; b < BT; ++b) {
    if (b >= nb) break;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float v = (sums[0][c][b] + sums[1][c][b]) + (sums[2][c][b] + sums[3][c][b]);
      if (!lane) put(b, moe_task_pair<ONE_ROW>(a, t, b), col + c, v * run.p.gain());
    }
  }
}

template <class F, bool FUSED, int U, bool ONE_ROW>
__global__ void __launch_bounds__(32 * kQ8OutWarps<F, ONE_ROW>,
                                  U == 1 ? 2 : 1)
    k_moe_blocks_q8_dp4a_q8out(MoeDp4aCall a, MoeQ8Out out) {
  static_assert(kMoeQ8OutType<F> && sizeof(typename F::Q8Local) <= 4096);
  constexpr bool MXFP4 = std::is_same_v<F, FMXFP4>;
  constexpr int WARPS = kQ8OutWarps<F, ONE_ROW>;
  struct Row {
    float v[32];
    int pair, unused;
  };
  __shared__ Row turned[ONE_ROW ? 1 : 4];
  // The tables fill while the kernel before this one finishes.
  moe_with_tables<F>(a.T, [&](const auto& local) {
    pdl_wait();
    pdl_trigger();
    // One MXFP4 expert's columns side by side: those of resident experts go on while another's are on their way.
    const int at = int(MXFP4 ? blockIdx.y : blockIdx.x), block = int(MXFP4 ? blockIdx.x : blockIdx.y);
    MoeTask t;
    if (!moe_take_task<ONE_ROW>(a, at, t)) return;
    const auto put = [&](int b, int pair, int n, float v) {
      turned[b].v[n % 32] = v;
      turned[b].pair = pair;
    };
    moe_with_rows<ONE_ROW, !FUSED>(t.nb, [&](auto rows) {
      constexpr int BT = decltype(rows)::value;
      if constexpr (MXFP4) {
        moe_octet_tile<F, WARPS, BT, ONE_ROW>(a, local, t, block, put);
      } else {
        using Form = MoeQ8OutForm<F, FUSED, U, BT>;
        constexpr int TURNS = 2 / Form::C;
#pragma unroll 1
        for (int i = 0; i < TURNS; ++i)
          moe_dp4a_tile<F, typename Form::Tile, typename Form::Walk, BT, ONE_ROW>(a, local, t, TURNS * block + i, put);
      }
    });
    __syncthreads();
    const int b = threadIdx.x / 32;
    if (b >= t.nb) return;
    const float v = turned[b].v[threadIdx.x % 32];
    const Out q8{nullptr, nullptr, nullptr, nullptr, out.q8_a, out.q8_d, out.q8_s, a.cols};
    put_q8<true>(q8, turned[b].pair, block, FUSED ? v : relu2(v, a.act.act.b));
  });
}

// ---- Hybrid cold experts: a visit's CPU pairs into the GEMM's output (hybrid.cu, weight-offload.md) ----------------
// A timely answer needs one thread per output, a late one a warp per output: the same blocks of 8 warps copy the one
// across the entire grid and compute the other.  Each walks the visit's actual pairs: a graph replay need not know
// their count at capture time.
template <class F, bool FUSED, bool DOWN>
__global__ void __launch_bounds__(32 * kMoeDp4aWarps) k_hybrid_finish(MoeDp4aCall c, HybridFinish a) {
  const HybridVisit& v = *a.visit;
  const int count = v.count;
  if (!count) return;
  if (!v.late) {
    // A whole-expert answer skips gate/up but must still deliver its down row.
    if (!DOWN && a.only_if_late) return;
    const int i = int((blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x);
    if (i >= count * c.cols) return;
    const int q = i / c.cols, n = i - q * c.cols;
    // The CPU may have rewritten this host address since the last visit.
    const float* raw = a.box->out() + size_t(q) * a.box->ld_out;
    float& out = a.out[size_t(v.pair[q]) * a.ld_out + n];
    if constexpr (FUSED) out = c.act.of<false>(__ldcv(raw + n), __ldcv(raw + n + c.cols), 0, n, c.cols);
    else out = __ldcv(raw + (DOWN ? 0 : a.col_off) + n);
    return;
  }
  if (int(blockIdx.y) >= count) return;
  moe_with_tables<F>(c.T, [&](const auto& local) {
    for (int q = int(blockIdx.y); q < count; q += int(gridDim.y)) {
      const MoeTask t{v.slot[q], v.pair[q], 1};
      moe_dp4a_tile<F, MoeTile<FUSED, 1, kMoeDp4aWarps>, MoeWalk<FUSED ? 2 : 1, true>, 1, true>(
          c, local, t, int(blockIdx.x),
          [&](int, int pair, int n, float out) { a.out[size_t(pair) * a.ld_out + n] = out; });
    }
  });
}

template <class F, bool DOWN>
void launch_hybrid_finish(const HybridFinish& a, bool fuse_act, int pairs, cudaStream_t st) {
  MoeDp4aCall c;
  c.T = block_tables();
  c.x = {a.in.q8_a, a.in.q8_d, a.in.q8_s};
  c.w = a.w, c.up = a.up;
  c.K = a.K, c.cols = fuse_act ? hybrid_fused_cols(a) : a.w.N;
  c.row_div = DOWN ? 1 : a.top_k;
  c.act = {a.act, moe_situ_beta(a.act), moe_situ_linear_beta(a.act), a.exact_situ};
  const dim3 grid(ceil_div(c.cols, kMoeDp4aWarps), ceil_div(pairs, 32)), block(32 * kMoeDp4aWarps);
  if constexpr (!DOWN) {
    if (fuse_act) return k_hybrid_finish<F, true, false><<<grid, block, 0, st>>>(c, a);
  }
  k_hybrid_finish<F, false, DOWN><<<grid, block, 0, st>>>(c, a);
}
template <class F>
void moe_blocks_hybrid_finish(const HybridFinish& a, bool fuse_act, int pairs, cudaStream_t st) {
  launch_hybrid_finish<F, false>(a, fuse_act, pairs, st);
}
template <class F>
void moe_blocks_hybrid_finish_down(const HybridFinish& a, int pairs, cudaStream_t st) {
  launch_hybrid_finish<F, true>(a, false, pairs, st);
}

// ---- The launches ---------------------------------------------------------------------------------------------------

// A gate|up (FUSED: under its activation, MACT: gpt-oss's) or a down projection (DOWN) of p's rows, one or grouped into
// run.max_tiles tasks at most, in configuration run.dp4a (moe.cu's moe_dp4a_cfg: one this build compiles for the
// type, op and rows) or on the down projection's half-warp tile, where K and the tables take it (moe_down_tile_half).
template <class F, bool FUSED, bool DOWN, bool MACT = false>
void launch_dp4a_q8(const MoeDp4aCall& a, int rows, int top_k, const MoeBlockRun& run, const Launch& L, float* out,
                    int ld_out, bf16* out16 = nullptr) {
  const int tasks = rows == 1 ? top_k : run.max_tiles;
  const auto launch = [&](auto tile, auto units, auto one_row) {
    using Tile = decltype(tile);
    constexpr int U = decltype(units)::value;
    constexpr bool ONE_ROW = decltype(one_row)::value;
    if constexpr (moe_dp4a_kernel_active<F, Tile, U, ONE_ROW>(0)) {
      const int blocks = ceil_div(a.cols, Tile::WARPS * Tile::C * (Tile::HALF ? 2 : 1));
      launch_dependent(k_moe_blocks_q8_dp4a<F, Tile, U, ONE_ROW>,
                       kNoLocalTable<F> || Tile::HALF ? dim3(tasks, blocks) : dim3(blocks, tasks),
                       dim3(32 * Tile::WARPS), L, a, out, ld_out, out16);
      return true;
    }
    return false;
  };
  const auto with_row_band = [&](auto&& go) { return rows == 1 ? go(std::true_type{}) : go(std::false_type{}); };

  if constexpr (DOWN && is_moe_dp4a_half_type(F::kDtype)) {
    const auto half = [&](auto columns) {
      return with_row_band([&](auto one) {
        constexpr int C = decltype(columns)::value, WARPS = kMoeTileWarps<F, decltype(one)::value>;
        const std::integral_constant<int, 1> units{};
        return run.preload ? launch(MoeTile<false, C, WARPS, true, true>{}, units, one)
                           : launch(MoeTile<false, C, WARPS, true>{}, units, one);
      });
    };
    const int c = moe_down_tile_half(opts(L), F::kDtype, rows, a.K, run.dp4a);
    if (c == 1 ? half(std::integral_constant<int, 1>{}) : c == 2 ? half(std::integral_constant<int, 2>{})
                                                        : c == 4 && half(std::integral_constant<int, 4>{}))
      return;
  }
  const auto full = [&](auto columns, auto units) {
    return with_row_band([&](auto one) {
      constexpr bool ONE_ROW = decltype(one)::value;
      using Default = MoeDp4aDefault<F, FUSED, ONE_ROW>;
      constexpr int C = decltype(columns)::value, U = decltype(units)::value;
      return launch(MoeTile<FUSED, C ? C : Default::C, kMoeTileWarps<F, ONE_ROW>, false, false, MACT>{},
                    std::integral_constant<int, U ? U : Default::U>{}, one);
    });
  };
  switch (run.dp4a) {
#define X(i, C, U)                                                                                    \
  case i:                                                                                             \
    if (full(std::integral_constant<int, C>{}, std::integral_constant<int, U>{})) return;             \
    break;
    FLYX_MOE_DP4A(X)
#undef X
    default: break;
  }
  throw std::runtime_error("moe dp4a: configuration " + std::to_string(run.dp4a) +
                           " is not compiled for block type " + std::to_string(F::kDtype));
}

// A gate|up whose activation goes straight into 8 bits (p.out_q8; moe_dp4a_q8out_takes).  U: MoeQ8OutForm's.
template <class F, int U = 1>
void launch_dp4a_q8out(const MoeGateUp& p, const MoeScratch* sc, const MoeBlockRun& run, const Launch& L) {
  if (!p.W.blk.q8 || !sc || !sc->q8_a || !p.out_q8.q8_d || p.I % 32 != 0 || p.K <= 0 || p.K % F::kValues != 0 ||
      sc->q8_capacity() < size_t(p.rows) * size_t(p.K) || (p.rows > 1 && (!sc->tasks || run.max_tiles <= 0)))
    throw std::logic_error("moe_gate_up: 8-bit activations of staged rows, I % 32 == 0 and K whole blocks alone");
  const bool gateless = p.act.kind == FLYX_MOE_RELU2;
  if (!moe_act_base(p.act) && !gateless)
    throw std::logic_error("moe_gate_up: 8-bit activations of SwiGLU, SiTU or RELU2 without biases alone");
  MoeDp4aCall a = moe_dp4a_call(p, *sc, run.exact_situ);
  a.cols = p.I;
  constexpr bool MXFP4 = std::is_same_v<F, FMXFP4>;
  const int tasks = p.rows == 1 ? p.top_k : run.max_tiles;
  const dim3 grid = MXFP4 ? dim3(p.I / 32, tasks) : dim3(tasks, p.I / 32);
  const auto launch = [&](auto fused) {
    constexpr bool FUSED = decltype(fused)::value;
    if (p.rows == 1)
      launch_dependent(k_moe_blocks_q8_dp4a_q8out<F, FUSED, 1, true>, grid, dim3(32 * kQ8OutWarps<F, true>), L, a,
                       p.out_q8);
    else
      launch_dependent(k_moe_blocks_q8_dp4a_q8out<F, FUSED, U, false>, grid, dim3(32 * kQ8OutWarps<F, false>), L, a,
                       p.out_q8);
  };
  if constexpr (MXFP4) launch(std::false_type{});  // (moe_dp4a_q8out_takes: gateless experts alone)
  else gateless ? launch(std::false_type{}) : launch(std::true_type{});
}

}  // namespace
}  // namespace flyx::cuda
