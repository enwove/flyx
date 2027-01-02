// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The expert GEMMs of GGML blocks on 8-bit inputs with tensor cores (mma.m16n8k32): tasks of an expert's 16, 32 or 64
// rows against 8 columns a warp.  Three kernels from the same parts (rows staged by cp.async, a unit of 32 values
// decoded once into the MMA's B fragment, exact integer sums, then a fixed sequence of float32 FMAs):
//   * k_moe_blocks_q8_mma: 16 rows, the rounds' sums (the 32 streams and tree of moe_blocks_dp4a.cuh, the same bits), a
//     column's streams over 4 warps, a span of 32 units of K in shared memory and the next on its way.
//   * k_moe_blocks_q8_wide: the same sums of 16 or 32 rows staged over all of K once, the streams in turn in a warp.
//   * k_moe_blocks_q8_mmq: a prompt pass's 64 rows, each output its units in ascending K order into one float32 sum.
// A sum depends on its row, the shape and the K order alone, not on the task's other rows, the pass's length or where
// it starts (numerics classes R and K).  Included by moe_blocks_impl.cuh.
#pragma once

#include <stdexcept>
#include <string>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/gemm_blocks_types.cuh"
#include "backends/cuda/kernels/gemm_internal.h"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/moe_blocks_call.cuh"
#include "backends/cuda/kernels/moe_blocks_ops.h"

namespace flyx::cuda {
namespace {

// ---- A task's rows -------------------------------------------------------------------------------------------------

// Where a block stages its task's rows: their values, scales and (types with minimums) sums, a row's steps apart.
struct MoeStage {
  int8_t* rows;
  float *d, *sums;
  int row_step, d_step, sum_step;
};
// The task's pairs and the staged rows they read.
__device__ __forceinline__ void moe_task_rows(const MoeQ8Call& a, const MoeTask& t, int* pair, int* row) {
  const int b = threadIdx.x;
  if (b >= t.nb) return;
  pair[b] = moe_task_pair<false>(a, t, b);
  row[b] = pair[b] / a.row_div;
}
// Sends for units u0 .. u0 + n - 1 of the block's `slots` rows (those past the task's nb: zeros).
template <int THREADS, bool SUMS>
__device__ __forceinline__ void moe_stage_units(const MoeQ8Call& a, const int* row, int nb, int slots, int u0, int n,
                                                const MoeStage& to) {
  const int tid = threadIdx.x, units = a.K / 32, chunks = 2 * n;
  for (int i = tid; i < slots * chunks; i += THREADS) {
    const int r = i / chunks, c = i - r * chunks;
    const bool ok = r < nb;
    cp_async16(to.rows + size_t(opaque(r)) * to.row_step + 16 * c,
               a.x.values + (ok ? size_t(row[r]) * a.K + 32 * u0 + 16 * c : 0), ok);
  }
  for (int i = tid; i < slots * n; i += THREADS) {
    const int r = i / n, c = i - r * n;
    const bool ok = r < nb;
    cp_async4(to.d + opaque(r) * to.d_step + c, a.x.scales + (ok ? size_t(row[r]) * units + u0 + c : 0), ok);
  }
  if constexpr (SUMS) {
    for (int i = tid; i < slots * chunks; i += THREADS) {
      const int r = i / chunks, c = i - r * chunks;
      const bool ok = r < nb;
      cp_async4(to.sums + opaque(r) * to.sum_step + c,
                a.x.sums + (ok ? (size_t(row[r]) * units + u0) * 2 + c : 0), ok);
    }
  }
}

// This lane's share of unit u of rows r0 and r0 + 8 (its A fragment), the rows' scales, and the sums of their halves
// (SUMMED: of their wholes, one a unit, in x).
struct MoeTileUnit {
  uint2 x[2];
  float d[2];
  float2 sums[2];
};
template <class F, bool SUMMED = false>
__device__ __forceinline__ MoeTileUnit moe_tile_unit(const MoeStage& s, int r0, int u, int t4) {
  MoeTileUnit t;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = r0 + 8 * h;
    t.x[h] = *reinterpret_cast<const uint2*>(s.rows + r * s.row_step + 32 * u + 8 * t4);
    t.d[h] = s.d[r * s.d_step + u];
    t.sums[h] = make_float2(0.f, 0.f);
    if constexpr (F::kFlatRun != 0) {
      if constexpr (SUMMED) t.sums[h].x = s.sums[r * s.sum_step + u];
      else t.sums[h] = *reinterpret_cast<const float2*>(s.sums + r * s.sum_step + 2 * u);
    }
  }
  return t;
}

// ---- An expert's units ---------------------------------------------------------------------------------------------

// A column's blocks.
struct MoeColumn {
  const uint8_t* codes;
  const uint16_t* scales;
};
// Column n of a run.
template <class F>
__device__ __forceinline__ MoeColumn moe_column(const MoeRun& r, int n) {
  const size_t at = r.first + uint32_t(min(n, r.last)) * r.blocks;
  return {r.p.codes + at * F::kStride, r.p.scales + at * F::kScales};
}
// A block of a column: its words for this lane and its scales.
template <class F>
struct MoeBlock {
  typename F::Raw raw;
  float s0 = 0.f, s1 = 0.f;
};
template <class F>
__device__ __forceinline__ MoeBlock<F> moe_block(const MoeColumn& c, int blk, int t4) {
  MoeBlock<F> b;
  b.raw = block_load<F>(c.codes, c.scales, size_t(blk), t4);
  b.s0 = block_scale<F>(c.codes, c.scales, size_t(blk), 0);
  b.s1 = F::kScales > 1 ? block_scale<F>(c.codes, c.scales, size_t(blk), 1) : 0.f;
  return b;
}

// A unit of 8 columns: this lane's codes (column g of the B fragment) and the factors (and minimums) of the columns
// 2 t4 and 2 t4 + 1 its outputs are in, by sub-group, from the lanes that decode them.
// FOLD (the prompt kernel on kIntSub types: Q6_K): the integer scales of the two sub-groups beside the block's scale.
template <class F, bool FOLD = false>
struct MoeUnitWeights {
  uint32_t w[2];
  float fc[2][2], mc[2][2];
  int si[2][2];
};
template <class F, bool FOLD>
__device__ __forceinline__ MoeUnitWeights<F, FOLD> moe_unit_weights(const Tables& T, const typename F::Local& local,
                                                                    const typename F::Lane& ln, int G,
                                                                    const float (&scale)[2], int t4) {
  constexpr int SUB = F::kSub;
  MoeUnitWeights<F, FOLD> u;
  F::codes(T, local, ln, G, u.w);
  if constexpr (FOLD) {
    const int sub = F::sub_scale(ln, G);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      u.fc[c][0] = scale[c];
      u.si[c][0] = __shfl_sync(0xffffffffu, sub, 8 * t4 + 4 * c);
      u.si[c][1] = __shfl_sync(0xffffffffu, sub, 8 * t4 + 4 * c + 2);
    }
  } else {
    float f, m;
    F::factors(ln, G, scale[0], scale[1], &f, &m);
#pragma unroll
    for (int h = 0; h < 32 / SUB; ++h) {
      const int o = SUB == 16 ? 2 * h : 0;
      u.fc[0][h] = __shfl_sync(0xffffffffu, f, 8 * t4 + o);
      u.fc[1][h] = __shfl_sync(0xffffffffu, f, 8 * t4 + 4 + o);
      if constexpr (F::kFlatRun != 0) {
        u.mc[0][h] = __shfl_sync(0xffffffffu, m, 8 * t4 + o);
        u.mc[1][h] = __shfl_sync(0xffffffffu, m, 8 * t4 + 4 + o);
      }
    }
  }
  return u;
}

// v + that unit times 16 rows' (v: a C fragment).
template <class F, bool FOLD, bool SUMMED = false>
__device__ __forceinline__ void moe_unit_rows(const MoeUnitWeights<F, FOLD>& u, int t4, const MoeTileUnit& x,
                                              float (&v)[4]) {
  constexpr int SUB = F::kSub;
  constexpr bool MINS = F::kFlatRun != 0;
  const uint32_t a[4] = {x.x[0].x, x.x[1].x, x.x[0].y, x.x[1].y};
  int c0[4], c1[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
  constexpr bool from_zero = SUB == 32 || FOLD;
#else
  constexpr bool from_zero = FOLD;
#endif
  const auto mma = [&](int (&c)[4], const uint32_t (&b)[2]) {
    if constexpr (from_zero) {
      mma_s8_k32_zero(c, a, b);
    } else {
      c[0] = c[1] = c[2] = c[3] = kMagicBits;
      mma_s8_k32(c, a, b);
    }
  };
  if constexpr (SUB == 32) {
    mma(c0, u.w);
  } else {
    const uint32_t lo[2] = {t4 < 2 ? u.w[0] : 0u, t4 < 2 ? u.w[1] : 0u};
    const uint32_t hi[2] = {t4 < 2 ? 0u : u.w[0], t4 < 2 ? 0u : u.w[1]};
    mma(c0, lo);
    mma(c1, hi);
  }
  const auto exact = [](int c) { return from_zero ? __int2float_rn(c) : (__int_as_float(c) - kMagic); };
#pragma unroll
  for (int e4 = 0; e4 < 4; ++e4) {
    const int h = e4 >> 1, c = e4 & 1;
    if constexpr (FOLD) {
      // The two 16-value sums times their integer scales, added in int32 (|sum| <= 2 * 16 * 32 * 127 * 128 < 2^24: its
      // float32 is exact), then one float32 step a unit, as llama.cpp's MMQ.
      const int sum = c0[e4] * u.si[c][0] + c1[e4] * u.si[c][1];
      v[e4] = fmaf(__int2float_rn(sum), x.d[h] * u.fc[c][0], v[e4]);
    } else {
      v[e4] = fmaf(exact(c0[e4]), x.d[h] * u.fc[c][0], v[e4]);
      if constexpr (MINS)
        v[e4] = fmaf(SUB == 16 || SUMMED ? x.sums[h].x : (x.sums[h].x + x.sums[h].y), u.mc[c][0], v[e4]);
      if constexpr (SUB == 16) {
        v[e4] = fmaf(exact(c1[e4]), x.d[h] * u.fc[c][1], v[e4]);
        if constexpr (MINS) v[e4] = fmaf(x.sums[h].y, u.mc[c][1], v[e4]);
      }
    }
  }
}

// The 8 units from block `at` of N columns' (8 / GROUPS blocks, those the columns have), each block loaded once: the
// first by the caller (`cur`), the next while the one before is decoded.  unit(s, weights): the s-th, of every column.
template <class F, bool FOLD = false, int N, class Unit>
__device__ __forceinline__ void moe_unit_walk(const Tables& T, const typename F::Local& local,
                                              const MoeColumn (&column)[N], int at, int blocks, int t4, int lane,
                                              MoeBlock<F> (&cur)[N], Unit&& unit) {
  constexpr int GROUPS = F::kValues / 32, BLOCKS = 8 / GROUPS;
#pragma unroll
  for (int i = 0; i < BLOCKS; ++i) {
    if (at + i >= blocks) break;
    typename F::Lane ln[N];
    float scale[N][2];
#pragma unroll
    for (int p = 0; p < N; ++p) {
      ln[p] = F::share(cur[p].raw, t4, lane);
      scale[p][0] = FOLD ? __shfl_sync(0xffffffffu, cur[p].s0, 8 * t4) : cur[p].s0;
      scale[p][1] = FOLD ? __shfl_sync(0xffffffffu, cur[p].s0, 8 * t4 + 4) : cur[p].s1;
    }
    if (i + 1 < BLOCKS && at + i + 1 < blocks) {
#pragma unroll
      for (int p = 0; p < N; ++p) cur[p] = moe_block<F>(column[p], at + i + 1, t4);
    }
#pragma unroll
    for (int G = 0; G < GROUPS; ++G) {
      MoeUnitWeights<F, FOLD> w[N];
#pragma unroll
      for (int p = 0; p < N; ++p) w[p] = moe_unit_weights<F, FOLD>(T, local, ln[p], G, scale[p], t4);
      unit(i * GROUPS + G, w);
    }
  }
}
// The tree of a warp's 8 streams of a span, 4 outputs.
__device__ __forceinline__ float moe_tree8(const float (&acc)[8][4], int e4) {
  return ((acc[0][e4] + acc[1][e4]) + (acc[2][e4] + acc[3][e4])) +
         ((acc[4][e4] + acc[5][e4]) + (acc[6][e4] + acc[7][e4]));
}

// situ_val as one function a translation unit holds once, not inlined: the wide (one tile) and MMA kernels call it for
// each output after their loop over K, rather than holding a copy of its fast and exact forms an output (most of a
// fused instance's code).  The same operations on the same values: the same bits.  The dp4a, mmq, exact-input and
// two-tile wide kernels keep it inline: called, it took stack or registers there.
__device__ __noinline__ float situ_val_call(float g, float u, float beta, float linear_beta, bool exact) {
  return situ_val(g, u, beta, linear_beta, exact);
}
template <bool MACT>
__device__ __forceinline__ float moe_act_call(const MoeFusedAct& a, float gate, float up, int e, int col, int I) {
  if constexpr (MACT) return moe_act_val(a.act, gate, up, e, col, I);  // (MXFP4's instances alone: inline)
  else return situ_val_call(gate, up, a.beta, a.linear_beta, a.exact);
}

// ---- The rounds' sums, a span of K at a time: k_moe_blocks_q8_mma --------------------------------------------------
// Tasks of 16 rows; CT sets of 8 columns a block (kMoeMmaCT).

constexpr int kMoeMmaTileWarps = 4;
constexpr int kMoeMmaSpan = 32;                         // units
constexpr int kMoeMmaSpanRow = 32 * kMoeMmaSpan + 32;  // 1056 bytes: 8 rows' uint2 loads without bank conflicts
template <class F, int CT>
struct MoeMmaSmem {
  static constexpr bool MINS = F::kFlatRun != 0;
  alignas(16) int8_t rows[2][16][kMoeMmaSpanRow];
  float d[2][16][kMoeMmaSpan + 1];
  alignas(8) float sums[MINS ? 2 : 1][MINS ? 16 : 1][2 * kMoeMmaSpan + 2];
  float tree[CT][kMoeMmaTileWarps][32][4];
  int pids[16];
  int rids[16];
  typename F::Local local;
  __device__ __forceinline__ MoeStage stage(int buf) {
    return {&rows[buf][0][0], &d[buf][0][0], &sums[MINS ? buf : 0][0][0], kMoeMmaSpanRow, kMoeMmaSpan + 1,
            2 * kMoeMmaSpan + 2};
  }
};

// FUSED: gate and up under their activation (MACT: gpt-oss's), else the matrix's raw columns.
template <class F, bool FUSED, int CT, bool MACT = false>
__global__ void __launch_bounds__(32 * kMoeMmaTileWarps * CT) k_moe_blocks_q8_mma(MoeQ8Call a, float* out, int ld_out) {
  static_assert(!MACT || FUSED);
  pdl_trigger();
  using S = MoeMmaSmem<F, CT>;
  constexpr int GROUPS = F::kValues / 32, THREADS = 32 * kMoeMmaTileWarps * CT;
  MoeTask t;
  if (!moe_take_task<false>(a, int(blockIdx.y), t)) return;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<S*>(smem_raw);
  moe_task_rows(a, t, sm.pids, sm.rids);
  F::tables(a.T, sm.local);
  __syncthreads();

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wi = warp % kMoeMmaTileWarps;
  const int ct = warp / kMoeMmaTileWarps, g = lane >> 2, t4 = lane & 3;
  const int units = a.K / 32, spans = ceil_div(units, kMoeMmaSpan), blocks = a.K / F::kValues;
  const int n0 = (int(blockIdx.x) * CT + ct) * 8;
  const bool live = n0 < a.cols;
  const MoeRuns runs = moe_runs<F, FUSED>(a, t.expert, n0 + g);

  const auto stage = [&](int j) {
    const int u0 = kMoeMmaSpan * j;
    moe_stage_units<THREADS, S::MINS>(a, sm.rids, t.nb, 16, u0, min(kMoeMmaSpan, units - u0), sm.stage(j & 1));
    cp_async_commit();
  };
  // The warp's first block of span j, loaded a span ahead: its global load is on its way while the span before computes
  // (and while the block waits at the span's barrier), not after.
  MoeBlock<F> ahead{};
  const auto first_block = [&](int j) { return (kMoeMmaSpan * j + 8 * wi) / GROUPS; };
  const auto load_ahead = [&](int j, const MoeColumn& c) {
    if (j < spans && first_block(j) < blocks) ahead = moe_block<F>(c, first_block(j), t4);
  };
  float acc[8][4];  // the warp's streams: one set for the gate, then the up, so that two blocks' registers fit an SM
  const auto compute = [&](int j, const MoeColumn (&c)[1]) {
    if (first_block(j) >= blocks) return;
    MoeBlock<F> cur[1] = {ahead};
    load_ahead(j + 1, c[0]);
    moe_unit_walk<F>(a.T, sm.local, c, first_block(j), blocks, t4, lane, cur, [&](int s, const auto (&w)[1]) {
      moe_unit_rows(w[0], t4, moe_tile_unit<F>(sm.stage(j & 1), g, 8 * wi + s, t4), acc[s]);
    });
  };

  // The gate's columns, then the up's, through one copy of the span loop (a loop of two, not unrolled): the instance
  // half as long.  The up's pass where K is one span keeps the rows staged.  MACT's (MXFP4's, 64 registers a thread)
  // two passes unrolled, the up's on one span apart: in the loop they kept more on the stack.
  float gate[4];
  const auto pass = [&](int part) {
    const MoeRun& run = part ? runs.up : runs.gate;
    const MoeColumn column[1] = {moe_column<F>(run, 0)};
    if (part) __syncthreads();
#pragma unroll
    for (int s = 0; s < 8; ++s) acc[s][0] = acc[s][1] = acc[s][2] = acc[s][3] = 0.f;
    if (live) load_ahead(0, column[0]);
    const bool restage = !part || spans > 1;
    if (MACT && !restage) {
      if (live) compute(0, column);
    } else {
      if (restage) stage(0);
      for (int j = 0; j < spans; ++j) {
        if (restage) {
          cp_async_wait<0>();
          __syncthreads();
        }
        if (j + 1 < spans) stage(j + 1);
        if (live) compute(j, column);
      }
    }
#pragma unroll
    for (int e4 = 0; e4 < 4; ++e4) sm.tree[ct][wi][lane][e4] = moe_tree8(acc, e4);
    __syncthreads();
    if (wi) return;
    const float gain = run.p.gain();
#pragma unroll
    for (int e4 = 0; e4 < 4; ++e4) {
      const auto& tree = sm.tree[ct];
      float v = ((tree[0][lane][e4] + tree[1][lane][e4]) + (tree[2][lane][e4] + tree[3][lane][e4])) * gain;
      if (FUSED && !part) {
        gate[e4] = v;
        continue;
      }
      const int r = g + 8 * (e4 >> 1), col = n0 + 2 * t4 + (e4 & 1);
      if (r >= t.nb || col >= a.cols) continue;
      if constexpr (FUSED) v = moe_act_call<MACT>(a.act, gate[e4], v, t.expert, col, a.cols);
      out[size_t(sm.pids[r]) * ld_out + col] = v;
    }
  };
  if constexpr (MACT || !FUSED) {
    pass(0);
    if constexpr (FUSED) pass(1);
  } else {
#pragma unroll 1
    for (int part = 0; part < 2; ++part) pass(part);
  }
}

// ---- The same sums from all of K at once: k_moe_blocks_q8_wide -----------------------------------------------------
// A block stages its task's 16 MT rows over the whole of K once, and its 16 / MT warps take 8 columns at a time, `sets`
// times: a warp takes the four warps' stream groups of the kernel above in turn (their trees in registers, then the
// tree's last two steps), a unit's weights decoded once for its MT tiles of 16 rows.  So the rows are staged once for
// 128 sets / MT columns, not once a span for 16, with no barrier a span.  K as long as the rows' values, scales and
// sums fit a block's shared memory (moe_wide_layout; moe_wide_room).
struct MoeWideLayout {
  int lda, dld, sld;  // a row's bytes of values (K rounded up to 128 and 32 more: 8 rows' uint2 loads avoid
                      // bank conflicts), words of scales (odd), of sums (twice odd)
  size_t ids, rows, d, sums, bytes;
};
template <class F>
inline MoeWideLayout moe_wide_layout(int K, int R) {
  const int units = K / 32;
  MoeWideLayout l;
  l.lda = (K + 127) / 128 * 128 + 32;
  l.dld = units | 1;
  l.sld = 2 * (units | 1);
  l.ids = (sizeof(typename F::Local) + 15) / 16 * 16;
  l.rows = l.ids + (2 * R * sizeof(int) + 15) / 16 * 16;
  l.d = l.rows + size_t(R) * l.lda;
  l.sums = (l.d + size_t(R) * l.dld * sizeof(float) + 15) / 16 * 16;
  l.bytes = l.sums + (F::kFlatRun != 0 ? size_t(R) * l.sld * sizeof(float) : 0);
  return l;
}

template <class F, bool FUSED, int MT, bool MACT = false>
__global__ void __launch_bounds__(512 / MT)
    k_moe_blocks_q8_wide(MoeQ8Call a, MoeWideLayout lay, int sets, float* out, int ld_out) {
  static_assert(!MACT || FUSED);
  pdl_trigger();
  constexpr int GROUPS = F::kValues / 32, WARPS = 16 / MT, R = 16 * MT;
  MoeTask t;
  if (!moe_take_task<false>(a, int(blockIdx.y), t)) return;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& local = *reinterpret_cast<typename F::Local*>(smem_raw);
  int* pids = reinterpret_cast<int*>(smem_raw + lay.ids);
  int* rids = pids + R;
  const MoeStage rows{reinterpret_cast<int8_t*>(smem_raw + lay.rows), reinterpret_cast<float*>(smem_raw + lay.d),
                      reinterpret_cast<float*>(smem_raw + lay.sums), lay.lda, lay.dld, lay.sld};
  moe_task_rows(a, t, pids, rids);
  F::tables(a.T, local);
  __syncthreads();
  const int units = a.K / 32, spans = ceil_div(units, 32), blocks = a.K / F::kValues;
  moe_stage_units<32 * WARPS, F::kFlatRun != 0>(a, rids, t.nb, R, 0, units, rows);
  cp_async_commit();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t4 = lane & 3;
  const MoeRuns runs = moe_runs<F, FUSED>(a, t.expert, g);
  // This lane's outputs of columns n0 .. n0 + 7 of a run, 4 in each tile of 16 rows: each stream group's tree, then
  // ((0 + 1) + (2 + 3)).
  const auto columns = [&](const MoeRun& run, int n0, float (&v)[MT][4]) {
    const MoeColumn c[1] = {moe_column<F>(run, n0)};
    float t01[MT][4], t2[MT][4];
#pragma unroll
    for (int sg = 0; sg < 4; ++sg) {
      float acc[MT][8][4];
#pragma unroll
      for (int mi = 0; mi < MT; ++mi)
#pragma unroll
        for (int s = 0; s < 8; ++s) acc[mi][s][0] = acc[mi][s][1] = acc[mi][s][2] = acc[mi][s][3] = 0.f;
      for (int j = 0; j < spans; ++j) {
        const int at = (32 * j + 8 * sg) / GROUPS;
        if (at >= blocks) break;
        MoeBlock<F> cur[1] = {moe_block<F>(c[0], at, t4)};
        moe_unit_walk<F>(a.T, local, c, at, blocks, t4, lane, cur, [&](int s, const auto (&w)[1]) {
#pragma unroll
          for (int mi = 0; mi < MT; ++mi)
            moe_unit_rows(w[0], t4, moe_tile_unit<F>(rows, 16 * mi + g, 32 * j + 8 * sg + s, t4), acc[mi][s]);
        });
      }
#pragma unroll
      for (int mi = 0; mi < MT; ++mi)
#pragma unroll
        for (int e4 = 0; e4 < 4; ++e4) {
          const float tree = moe_tree8(acc[mi], e4);
          if (sg == 0) t01[mi][e4] = tree;
          else if (sg == 1) t01[mi][e4] = t01[mi][e4] + tree;
          else if (sg == 2) t2[mi][e4] = tree;
          else v[mi][e4] = t01[mi][e4] + (t2[mi][e4] + tree);
        }
    }
    const float gain = run.p.gain();
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
      for (int e4 = 0; e4 < 4; ++e4) v[mi][e4] *= gain;
  };
  cp_async_wait<0>();
  __syncthreads();  // (the last barrier)
  for (int set = 0; set < sets; ++set) {
    const int n0 = ((int(blockIdx.x) * sets + set) * WARPS + warp) * 8;
    if (n0 >= a.cols) return;
    float v[FUSED ? 2 : 1][MT][4];
    if constexpr (FUSED && MT == 1) {
      // The gate's columns, then the up's, through one copy of the columns' code (a loop of two, not unrolled): the
      // instance half as long.
#pragma unroll 1
      for (int part = 0; part < 2; ++part) {
        float one[MT][4];
        columns(part ? runs.up : runs.gate, n0, one);
#pragma unroll
        for (int e4 = 0; e4 < 4; ++e4) {
          if (part) v[1][0][e4] = one[0][e4];
          else v[0][0][e4] = one[0][e4];
        }
      }
    } else {
      // Two tiles' (256 threads) unrolled, the activation inline: the loop above and the called activation took more
      // than 128 registers or a stack there (two blocks an SM where K leaves room for them).
      columns(runs.gate, n0, v[0]);
      if constexpr (FUSED) columns(runs.up, n0, v[1]);
    }
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
      for (int e4 = 0; e4 < 4; ++e4) {
        const int r = 16 * mi + g + 8 * (e4 >> 1), col = n0 + 2 * t4 + (e4 & 1);
        if (r >= t.nb || col >= a.cols) continue;
        float o = v[0][mi][e4];
        if constexpr (FUSED && MT == 2) o = a.act.template of<MACT>(o, v[1][mi][e4], t.expert, col, a.cols);
        else if constexpr (FUSED) o = moe_act_call<MACT>(a.act, o, v[1][mi][e4], t.expert, col, a.cols);
        out[size_t(pids[r]) * ld_out + col] = o;
      }
  }
}

// The column sets of 8 a block of the MMA kernel takes (a wide round's 17..64 rows, a pass's with option moe_mmq=0): a
// wider block stages its tile's rows once for more columns.  MXFP4: 8 (1024 threads, a block's most: 16 sets would take
// 2,048; its units decode within the 64 registers that leaves; gpt-oss-20b's 145-token prefill pass on this kernel, an
// RTX PRO 6000: 21 ms against 28 with 2 sets, an expert GEMM 291 us against 381 with 4 and 437 with 2); the other types
// 2, whose units spill at 64 registers.  gpt-oss-20b's prompt passes on this kernel (flyx bench --activations q8
// --backend-opt moe_mmq=0 -n 1 --no-spec, builds alternating; driver 620.70.06 but where named), ms with 8 / 4 / 2
// sets: the 145-token pass (two prompts, 5 runs) 19.2 / 22.1 / 24.8 on an RTX PRO 6000 Server, 32.2 / 33.0 / 35.5 on
// an L40S, 105.7 / 108.6 / 121.0 on an L4; GSM8K's 30 prompts in all (3 runs) 553.0 / 646.4 / 721.3, 894.0 / 926.5 /
// 989.1, 2,925.5 / 3,001.6 / 3,345.6.  8 / 4 sets, 6 runs: an RTX 5090 (driver 595.112.07) GSM8K 525.3 / 610.5, six
// 145-token prompts 109.0 / 126.0; the RTX PRO 6000 552.4 / 645.7 and 113.4 / 132.7; decode (-n 128, 4 runs) the
// same, 444.1 against 444.0 tok/s and 400.7 against 400.0.
template <class F>
constexpr int kMoeMmaCT = std::is_same_v<F, FMXFP4> ? 8 : 2;

// The rows of a task of the tensor-core kernels with the rounds' bits (MoeBlockOps::mma_rows): 32, two tiles a task
// in the wide kernel (a unit's weights decoded once for both), where the experts average 32 rows or more and the wide
// kernel holds 32 rows of K (measured to K 1536: an RTX 5060 Ti, 26B-A4B's Q5_1 down projection in a pass of 4096
// rows, 14 -> 19 TOPS), else 16.  The same bits at every height: a row's sums are its own.
// On a type with the prompt kernel (moe_mmq_type) only wide rounds take these kernels, 17 to 64 rows, unless option
// moe_mmq=0 gives them the passes, and there a release build leaves out what the rounds do not reach: the tasks of 32
// rows, and the MMA kernel of a type that decodes dearly, which it takes only over K past the wide kernel's shared
// memory (0 rows: the dp4a tiles).  The same bits, whichever runs.
template <class F>
constexpr bool kMoeCheapDecode = F::kValues == 32 && F::kFlatRun == 0;  // 32 values a block, no minimum
template <class F>
constexpr bool kMoeWide32Compiled = FLYX_TUNE_CANDIDATES || !moe_mmq_type(F::kDtype);
template <class F>
constexpr bool kMoeMmaCompiled = kMoeWide32Compiled<F> || kMoeCheapDecode<F>;
template <class F>
int moe_wide_rows(int M, int n_experts, int K) {
  const size_t room = device_max_smem_optin();
  if (kMoeWide32Compiled<F> && M >= 32 * n_experts && K <= 1536 && moe_wide_layout<F>(K, 32).bytes <= room) return 32;
  return kMoeMmaCompiled<F> || moe_wide_layout<F>(K, 16).bytes <= room ? 16 : 0;
}

// The dynamic shared memory an instance of the wide kernel may take: the device's opt-in limit for a block
// (cudaDevAttrMaxSharedMemoryPerBlockOptin, device_max_smem_optin: 99 KB on sm_86, sm_89 and sm_120, 163 KB on A100,
// 227 KB on H100 and B200; the kernel declares no static shared memory), opted in once, else a block's default 48 KB.
// A task's rows of K past 4,096 thus stay on the wide kernel where the device holds them (H100's and B200's rows of
// 6,144 and 7,168 values), the MMA kernel past it: the same bits either way.
template <class F, bool FUSED, int MT, bool MACT>
size_t moe_wide_room() {
  static const size_t room = [] {
    const size_t optin = device_max_smem_optin();
    return set_dynamic_smem(k_moe_blocks_q8_wide<F, FUSED, MT, MACT>, optin) ? optin : size_t(48 * 1024);
  }();
  return room;
}

// The kernels above on tasks of `rows` rows (16, or 32 where moe_wide_rows gives them: always the wide kernel's two
// tiles a task): a wide round's 17..64 rows, a pass's on a type without the prompt kernel or with option moe_mmq=0.
template <class F, bool FUSED, bool MACT = false>
void launch_mma_q8(const MoeQ8Call& a, int rows, int max_tiles, cudaStream_t st, float* out, int ld_out) {
  const MoeWideLayout lay = moe_wide_layout<F>(a.K, rows);
  // The wide kernel where it is faster: always, but for the types that decode cheaply (32 values a block, no minimum:
  // Q4_0, Q5_0, Q8_0, IQ4_NL, MXFP4) over K past one span on 16-row tasks whose experts average fewer than 49 rows
  // (max_tiles under 4 n_experts: M < 49 n_experts), where the MMA kernel's four warps a column keep more loads in
  // flight (an RTX 5060 Ti, 26B-A4B's Q8_0 gate|up: the wide kernel faster from about 768 rows, 48 an expert; its
  // Q4_K and Q5_1 projections: 2-4x faster from 48 rows on).  MXFP4's 16-row tasks over K past one span keep the MMA
  // kernel however many rows its experts average: its 8 column sets (kMoeMmaCT) are what such passes are measured
  // on, the wide kernel is not.  Tasks of 32 rows (moe_wide_rows: 32 rows or more an expert, K up to 1536) are the
  // wide kernel's on every type, the cheap ones' and MXFP4's over K of 1025 to 1536 too: the MMA kernel takes tasks
  // of 16 rows alone.  The same bits either way.
  const bool dense = kMoeMmaCT<F> == 2 && max_tiles >= 4 * a.w.n_experts;
  const bool wide = !kMoeCheapDecode<F> || a.K <= 1024 || rows == 32 || dense;
  size_t room = 0;
  if (rows != 32) room = moe_wide_room<F, FUSED, 1, MACT>();
  else if constexpr (kMoeWide32Compiled<F>) room = moe_wide_room<F, FUSED, 2, MACT>();
  if (wide && lay.bytes <= room) {
    // A warp's column sets: 4 where there are many tasks (an RTX 5060 Ti, 26B-A4B's experts in a pass of 4096 rows:
    // 26 -> 28 TOPS gate|up, 13 -> 14 down; at 256 rows one is as fast), so its block stages its rows for 512 columns
    const int sets = max_tiles >= 1024 ? 4 : 1;
    const auto run = [&](auto mt) {
      constexpr int MT = decltype(mt)::value;
      k_moe_blocks_q8_wide<F, FUSED, MT, MACT>
          <<<dim3(ceil_div(a.cols, 128 / MT * sets), max_tiles), 512 / MT, lay.bytes, st>>>(a, lay, sets, out, ld_out);
    };
    if constexpr (kMoeWide32Compiled<F>) {
      if (rows == 32) return run(std::integral_constant<int, 2>{});
    }
    return run(std::integral_constant<int, 1>{});
  }
  if constexpr (kMoeMmaCompiled<F>) {
    if (rows != 16) throw std::logic_error("moe: tasks of " + std::to_string(rows) + " rows for the 16-row MMA kernel");
    constexpr int CT = kMoeMmaCT<F>;
    constexpr size_t smem = sizeof(MoeMmaSmem<F, CT>);
    static const bool ready = set_dynamic_smem(k_moe_blocks_q8_mma<F, FUSED, CT, MACT>, smem);
    (void)ready;
    k_moe_blocks_q8_mma<F, FUSED, CT, MACT>
        <<<dim3(ceil_div(a.cols, 8 * CT), max_tiles), 32 * kMoeMmaTileWarps * CT, smem, st>>>(a, out, ld_out);
  } else {
    throw std::logic_error("moe: no tensor-core kernel of the rounds' bits for " + std::to_string(rows) +
                           "-row tasks over K " + std::to_string(a.K) + " in this build (moe_wide_rows)");
  }
}

// ---- Prompt passes: k_moe_blocks_q8_mmq ----------------------------------------------------------------------------
// A task's up to 64 rows against 8 columns a warp (gate|up: their 8 up columns too, one launch whether it writes the
// activation or both raw columns: `fuse`).  Each warp runs the whole K of its columns: a unit's weights, decoded once,
// meet every 16-row slice of the task, and every output adds its units in ascending K order into one float32 sum.  It
// is not the rounds' 32-stream sum, so prompt passes and rounds agree within tolerance.
constexpr int kMmqRows = kMoeMmqRows, kMmqSlices = kMmqRows / 16, kMmqWarps = 8, kMmqUnits = 8;
constexpr int kMmqSpanRow = 32 * kMmqUnits + 32;  // 288 bytes: a row step of 8 banks, conflict-free 8-byte A loads

// A unit's minimum term reads its rows' activation sums: the two 16-value sums apart where the minimum is a 16-value
// one (Q2_K), their float32 sum where it is a 32-value one (SUM32), added once where they are staged.  One float a unit
// keeps a Q4_K block at 47.9 KB of shared memory: two blocks to an SM of 100 KB (sm_86, sm_89, sm_120).
template <class F>
struct MoeMmqSmem {
  static constexpr bool MINS = F::kFlatRun != 0;
  static constexpr bool SUM32 = MINS && F::kSub == 32;
  static constexpr int kSumCols = SUM32 ? kMmqUnits + 1 : 2 * kMmqUnits + 2;
  alignas(16) int8_t rows[2][kMmqRows][kMmqSpanRow];
  float d[2][kMmqRows][kMmqUnits + 1];
  alignas(8) float sums[MINS ? 2 : 1][MINS ? kMmqRows : 1][kSumCols];
  int pids[kMmqRows];
  int rids[kMmqRows];
  typename F::Local local;
  __device__ __forceinline__ MoeStage stage(int buf) {
    return {&rows[buf][0][0], &d[buf][0][0], &sums[MINS ? buf : 0][0][0], kMmqSpanRow, kMmqUnits + 1, kSumCols};
  }
};

// Two blocks an SM where the shared memory allows them hold the registers to 128 (a few spill), measured faster on
// sm_89 and sm_120. Other archs keep the compiler's own register count (on sm_86 the cap adds spills sm_120 does not
// have): the bound names no minimum there, 0, as a minimum of one block would let the compiler take more registers.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
constexpr bool kMmqTwoBlocks = true;
#else
constexpr bool kMmqTwoBlocks = false;
#endif


// fuse (gate|up): the activation of the two (MACT: gpt-oss's), else both raw, a.cols apart.
template <class F, bool DOWN, bool MACT = false>
__global__ void __launch_bounds__(32 * kMmqWarps, kMmqTwoBlocks && sizeof(MoeMmqSmem<F>) <= kSmemOfTwo ? 2 : 0)
    k_moe_blocks_q8_mmq(MoeQ8Call a, float* out, int ld_out, bool fuse) {
  static_assert(!(MACT && DOWN));
  pdl_trigger();
  using S = MoeMmqSmem<F>;
  constexpr int GROUPS = F::kValues / 32, THREADS = 32 * kMmqWarps, N = DOWN ? 1 : 2;
  constexpr bool SUM32 = S::SUM32, FOLD = kIntSub<F>;
  static_assert(kMmqUnits % GROUPS == 0, "a span holds whole blocks");
  static_assert(!FOLD || (F::kSub == 16 && !S::MINS), "kIntSub: two sub-groups of 16, no minimum");
  MoeTask t;
  if (!moe_take_task<false>(a, int(blockIdx.y), t)) return;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<S*>(smem_raw);
  moe_task_rows(a, t, sm.pids, sm.rids);
  F::tables(a.T, sm.local);
  __syncthreads();

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
  const int units = a.K / 32, spans = ceil_div(units, kMmqUnits), blocks = a.K / F::kValues;
  const int n0 = (int(blockIdx.x) * kMmqWarps + warp) * 8;
  const bool live = n0 < a.cols;
  const int slices = (t.nb + 15) / 16, staged = 16 * slices;
  const MoeRuns runs = moe_runs<F, !DOWN>(a, t.expert, n0 + g);
  MoeColumn column[N];
  column[0] = moe_column<F>(runs.gate, 0);
  if constexpr (!DOWN) column[1] = moe_column<F>(runs.up, 0);

  // SUM32: a span's sums, read with its other loads and written after the span before it is computed.
  constexpr int kSumReads = SUM32 ? ceil_div(kMmqRows * kMmqUnits, THREADS) : 1;
  float2 sum_pend[kSumReads];
  int sum_span = 1;
  const auto stage = [&](int j) {
    const int u0 = kMmqUnits * j, n = min(kMmqUnits, units - u0);
    moe_stage_units<THREADS, S::MINS && !SUM32>(a, sm.rids, t.nb, staged, u0, n, sm.stage(j & 1));
    if constexpr (SUM32) {
#pragma unroll
      for (int k = 0; k < kSumReads; ++k) {
        const int i = tid + k * THREADS, r = i / n, c = i - r * n;
        sum_pend[k] = i < staged * n && r < t.nb ? *reinterpret_cast<const float2*>(
                                                       a.x.sums + (size_t(sm.rids[r]) * units + u0 + c) * 2)
                                                 : make_float2(0.f, 0.f);
      }
      sum_span = n;
    }
    cp_async_commit();
  };
  const auto put_sums = [&](int buf) {
#pragma unroll
    for (int k = 0; k < kSumReads; ++k) {
      const int i = tid + k * THREADS, r = i / sum_span, c = i - r * sum_span;
      if (i < staged * sum_span) sm.sums[buf][r][c] = sum_pend[k].x + sum_pend[k].y;
    }
  };

  float acc[N][kMmqSlices][4];
#pragma unroll
  for (int p = 0; p < N; ++p)
#pragma unroll
    for (int s = 0; s < kMmqSlices; ++s) acc[p][s][0] = acc[p][s][1] = acc[p][s][2] = acc[p][s][3] = 0.f;

  MoeBlock<F> ahead[N];  // each projection's first block of the next span, as k_moe_blocks_q8_mma's
  const auto load_ahead = [&](int j) {
    const int at = kMmqUnits * j / GROUPS;
    if (j >= spans || at >= blocks) return;
#pragma unroll
    for (int p = 0; p < N; ++p) ahead[p] = moe_block<F>(column[p], at, t4);
  };
  const auto compute = [&](int j) {
    MoeBlock<F> cur[N];
#pragma unroll
    for (int p = 0; p < N; ++p) cur[p] = ahead[p];
    load_ahead(j + 1);
    moe_unit_walk<F, FOLD>(a.T, sm.local, column, kMmqUnits * j / GROUPS, blocks, t4, lane, cur,
                           [&](int s, const auto (&w)[N]) {
#pragma unroll
      for (int sl = 0; sl < kMmqSlices; ++sl) {
        if (sl >= slices) break;
        const MoeTileUnit x = moe_tile_unit<F, SUM32>(sm.stage(j & 1), 16 * sl + g, s, t4);
#pragma unroll
        for (int p = 0; p < N; ++p) moe_unit_rows<F, FOLD, SUM32>(w[p], t4, x, acc[p][sl]);
      }
    });
  };

  if (live) load_ahead(0);
  stage(0);
  if constexpr (SUM32) put_sums(0);
  for (int j = 0; j < spans; ++j) {
    cp_async_wait<0>();
    __syncthreads();
    if (j + 1 < spans) stage(j + 1);
    if (live) compute(j);
    // Buffer (j + 1) & 1 was last read by span j - 1, before the barrier above; the next one publishes it.
    if constexpr (SUM32)
      if (j + 1 < spans) put_sums((j + 1) & 1);
  }
  if (!live) return;
  const float gate_gain = runs.gate.p.gain(), up_gain = DOWN ? 1.f : runs.up.p.gain();
#pragma unroll
  for (int sl = 0; sl < kMmqSlices; ++sl) {
    if (sl >= slices) break;
#pragma unroll
    for (int e4 = 0; e4 < 4; ++e4) {
      const int r = 16 * sl + g + 8 * (e4 >> 1), col = n0 + 2 * t4 + (e4 & 1);
      if (r >= t.nb || col >= a.cols) continue;
      float* o = out + size_t(sm.pids[r]) * ld_out + col;
      const float v = acc[0][sl][e4] * gate_gain;
      if constexpr (DOWN) {
        *o = v;
      } else if (const float up = acc[1][sl][e4] * up_gain; fuse) {
        *o = a.act.template of<MACT>(v, up, t.expert, col, a.cols);
      } else {
        *o = v;
        if (col + a.cols < a.w.N) o[a.cols] = up;  // an odd count's last half is short
      }
    }
  }
}

template <class F, bool DOWN, bool MACT = false>
void launch_mmq_q8(const MoeQ8Call& a, int max_tiles, bool fuse, cudaStream_t st, float* out, int ld_out) {
  constexpr size_t smem = sizeof(MoeMmqSmem<F>);
  static const bool ready = set_dynamic_smem(k_moe_blocks_q8_mmq<F, DOWN, MACT>, smem);
  (void)ready;
  k_moe_blocks_q8_mmq<F, DOWN, MACT>
      <<<dim3(ceil_div(a.cols, 8 * kMmqWarps), max_tiles), 32 * kMmqWarps, smem, st>>>(a, out, ld_out, fuse);
}

}  // namespace
}  // namespace flyx::cuda
