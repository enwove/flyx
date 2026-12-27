// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The kernels of rounds (1..16 rows: decoding, verifying drafts) on GGML block weights whose
// inputs are 8 bits (FLYX_ACT_Q8): the rows as
// k_stage_q8_round leaves them, integers p with a scale d per 32 values.
//
// A warp computes a column over the whole of K: lane l takes the column's
// groups of 32 weights l, l + 32, l + 64, ... (group u is group u % G of
// block u / G, G groups a block), so the warp reads the column's bytes in
// order, and a group's 32 codes are one lane's (the types' unit_codes).
// Per group and row, the 32 products of two 8-bit integers are added up
// exactly (dp4a, from the bits of 1.5 x 2^23 as the prefill kernel's tensor
// cores do), then in float32, sub-group by sub-group as the prefill kernel
// does:  acc = fma(sum, d f, acc)  and, for a type with a minimum,
// acc = fma(d sum p, m, acc).  A lane adds its groups in the order of K: a
// column's sum is 32 "streams", lane l's being the groups l, l + 32, ...;
// the streams are added by a fixed tree (xor 1, 2, 4, 8, 16).  None of it
// depends on how many rows the round has, how many warps a block has or how
// many blocks there are: a row's result is the same in every round.
//
// Three kernels compute that, and give the same bits:
// * k_round_blocks_q8 (a few rows): dp4a, a warp a few columns at once.  A
//   column's codes are decoded once for all rows, but every row has its own
//   products, so it costs more the more rows the round has.  The blocks of
//   threads stay (as many as fit the GPU at once) and take columns in turn,
//   so the type's tables go to shared memory once per block; the rows are
//   read from global memory (the first-level cache holds them: every warp
//   reads the same), once for all the warp's columns; a lane has its next
//   groups' bytes on their way while it multiplies.  How many columns and
//   groups ahead: variants/candidates.toml (blocks_round), by the type, the
//   round's rows and the layer's columns.
// * k_round_blocks_mma (more rows): the integer tensor cores, one
//   mma.m16n8k32 for 16 rows x 8 columns of a group; see there.
// * k_round_blocks_cols: the integer tensor cores the other way round, one
//   mma.m16n8k32 for 16 columns x 8 rows of a group; see there.
//
// Compiled per group of block types (gemm_blocks_round_<group>.cu, gemm_blocks_ops.h), side by side;
// gemm_blocks_round.cu picks the kernel and configuration and dispatches.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>

#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/situ_exact.h"
#include "backends/cuda/kernels/gemm_blocks_ops.h"
#include "backends/cuda/kernels/gemm_blocks_types.cuh"
#include "backends/cuda/kernels/launchers/gemm_blocks.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/gemm_tables.inc"

#ifndef FLYX_TUNE_CANDIDATES
#define FLYX_TUNE_CANDIDATES 1
#endif

namespace flyx::cuda {

namespace {

constexpr int kRoundWarps = 8;  // warps a block of threads

// A configuration's columns a warp takes at once (a row's 8-bit values are loaded once for all of them) and groups a
// lane loads ahead per column; 0 takes them by the type's unit: 4 columns (2 for units over 32 bytes), and as many
// groups ahead as registers hold 4 units of 16 bytes or 2 of more.  Every choice gives the same bits: a column's sums
// depend neither on its neighbours nor on when its bytes arrive.
template <class F, int C>
constexpr int kRoundColumns = C ? C : sizeof(typename F::Unit) > 32 ? 2 : 4;
template <class F, int C, int U>
constexpr int kUnitsAhead = U ? U : std::max(1, (sizeof(typename F::Unit) <= 16 ? 4 : 2) / kRoundColumns<F, C>);

// Per-type shared-memory tables actually read by Q8 round kernels (codes / unit_codes): Q8EmptyLocal (0 bytes, no
// copy, no barrier) for types whose int8 decode is register-only, and compact Q8 tables (without binary16 scales) for
// codebook types.
template <class F>
struct Q8LocalOf {
  using type = typename F::Q8Local;
  static constexpr bool kUses = !std::is_same_v<type, Q8EmptyLocal>;
  static constexpr size_t kBytes = kUses ? sizeof(type) : 0;
  static __device__ __forceinline__ void fill(const Tables& T, type& L) {
    if constexpr (kUses) F::q8_tables(T, L);
  }
};
template <>
struct Q8LocalOf<void> {
  using type = Q8EmptyLocal;
  static constexpr bool kUses = false;
  static constexpr size_t kBytes = 0;
  static __device__ __forceinline__ void fill(const Tables&, type&) {}
};

// Bind a shared-memory local table only when Uses is true; otherwise return an empty stack placeholder (0 SMEM bytes,
// never dereferencing past the end of dynamic SMEM).
template <class T, bool Uses>
struct SmemLocalBind {
  static __device__ __forceinline__ T& get(unsigned char* base, size_t off, Q8EmptyLocal&) {
    return *reinterpret_cast<T*>(base + off);
  }
};
template <class T>
struct SmemLocalBind<T, false> {
  static __device__ __forceinline__ Q8EmptyLocal& get(unsigned char*, size_t, Q8EmptyLocal& empty) { return empty; }
};

// Packed 16-byte-aligned static SMEM buffer for up to three stacked types' non-empty Q8Local tables (instantiated only
// when at least one type uses SMEM).
template <class F0, class F1, class F2>
struct RoundLocalPack {
  static constexpr bool U0 = Q8LocalOf<F0>::kUses;
  static constexpr bool U1 = Q8LocalOf<F1>::kUses;
  static constexpr bool U2 = Q8LocalOf<F2>::kUses;
  static constexpr size_t off0 = 0;
  static constexpr size_t off1 = U0 ? (sizeof(typename Q8LocalOf<F0>::type) + 15) / 16 * 16 : 0;
  static constexpr size_t off2 = off1 + (U1 ? (sizeof(typename Q8LocalOf<F1>::type) + 15) / 16 * 16 : 0);
  static constexpr size_t kBytes = off2 + (U2 ? sizeof(typename Q8LocalOf<F2>::type) : 0);
  alignas(16) unsigned char buf[kBytes ? kBytes : 1];
};

// A warp's C columns of block type F in a round of the dp4a kernel: each slot's first groups on their way (start),
// then every row's sums over K and the column's tree, written out (finish).  U groups a lane loads ahead per column.
template <class F, int R, int C, int U>
struct RoundColumns {
  static constexpr int GROUPS = F::kValues / 32, SUB = F::kSub;
  static constexpr bool MINS = F::kFlatRun != 0;  // the types with a minimum
  const uint8_t* wn[C];
  const uint16_t* dn[C];
  typename F::Unit raw[U][C];
  // The scales as loaded (binary16), converted where they are used: converting them here would wait for the load
  // and leave nothing on its way (cuda_bench round, RTX 5090: 2 to 6% at 2..8 rows).
  uint32_t d0[U][C], d1[U][C];

  __device__ __forceinline__ void load(int i, int u) {
    const int G = (threadIdx.x & 31) % GROUPS;  // the group of every block the lane takes (32 is a multiple of GROUPS)
    const size_t b = size_t(u / GROUPS);
#pragma unroll
    for (int c = 0; c < C; ++c) {
      raw[i][c] = block_unit<F>(wn[c], dn[c], b, G);
      d0[i][c] = block_scales<F>(wn[c], dn[c], b)[0];
      d1[i][c] = F::kScales > 1 ? block_scales<F>(wn[c], dn[c], b)[1] : 0u;
    }
  }
  // Columns n0 .. n0 + C - 1 of W [N][K] (units = K / 32), and each slot's first group of them on its way.
  __device__ __forceinline__ void start(const uint8_t* W, const uint16_t* D, int N, int units, int n0) {
    const int lane = threadIdx.x & 31, blocks = units / GROUPS;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const int n = min(n0 + c, N - 1);  // a column past N reads the last one's bytes and writes nothing
      wn[c] = W + size_t(n) * blocks * F::kStride;
      dn[c] = D + size_t(n) * blocks * F::kScales;
    }
#pragma unroll
    for (int i = 0; i < U; ++i)
      if (lane + 32 * i < units) load(i, lane + 32 * i);
  }
  float acc[R][C];
  __device__ __forceinline__ void zero() {
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int c = 0; c < C; ++c) acc[r][c] = 0.f;
  }
  // The columns' sums with the round's rows (a: their 8-bit values [rows][K], da: the scales [rows][K / 32], sa: the
  // sums [rows][K / 16]), into y [rows][ldy] at columns n0 .. (those below N).
  // sm: the columns' sums also to sm[r 64 + sj + c] (a GLU's group, round_glu).
  __device__ __forceinline__ void finish(const Tables& T, const typename Q8LocalOf<F>::type& local, const int8_t* a,
                                         const float* da, const float* sa, int K, int units, int rows, int n0, int N,
                                         float* y, int ldy, int accumulate, float* sm = nullptr, int sj = 0) {
    zero();
    sums(T, local, a, size_t(K), da, sa, units, 0, units, rows, 0, units, units);
    write(rows, n0, N, y, ldy, accumulate, sm, sj);
  }
  // Groups ub .. ue - 1 into the sums; the rows' values of group u at a + r a_stride + round_q8_at(u) - 32 ubase, its
  // scale at da[r d_stride + u - ubase] (sums: sa, two a group), so a window of K from group ubase on reads as all of
  // K; the slots' next groups loaded while below pf.
  __device__ __forceinline__ void sums(const Tables& T, const typename Q8LocalOf<F>::type& local, const int8_t* a,
                                       size_t a_stride, const float* da, const float* sa, int d_stride, int ubase,
                                       int units, int rows, int ub, int ue, int pf) {
    const int lane = threadIdx.x & 31, G = lane % GROUPS;
    for (int u0 = ub + lane; u0 < ue; u0 += 32 * U) {
#pragma unroll
      for (int i = 0; i < U; ++i) {
        const int u = u0 + 32 * i;
        if (u >= ue) break;
        uint32_t w[C][8];
        float f[C][2], m[C][2];
#pragma unroll
        for (int c = 0; c < C; ++c) {
          F::unit_codes(T, local, raw[i][c], G, w[c]);
          F::unit_factors(raw[i][c], G, scale_bits<F>(d0[i][c]), F::kScales > 1 ? scale_bits<F>(d1[i][c]) : 0.f, f[c], m[c]);
        }
        if (u + 32 * U < pf) load(i, u + 32 * U);  // the slot's next group, on its way meanwhile
        const int at0 = round_q8_at(u, units, 0) - 32 * ubase, at1 = round_q8_at(u, units, 1) - 32 * ubase;
#pragma unroll
        for (int r = 0; r < R; ++r) {
          if (r >= rows) break;
          const int8_t* ar = a + size_t(r) * a_stride;
          const uint4 x0 = *reinterpret_cast<const uint4*>(ar + at0), x1 = *reinterpret_cast<const uint4*>(ar + at1);
          const float dx = da[size_t(r) * d_stride + u - ubase];
          float2 ds = make_float2(0.f, 0.f);
          if constexpr (MINS) {
            ds = *reinterpret_cast<const float2*>(sa + (size_t(r) * d_stride + u - ubase) * 2);
          }
#pragma unroll
          for (int c = 0; c < C; ++c) {
            // the first 16 values; the last 16 go on in the same sum, or, sub-groups of 16, in a sum of their own
            int s0 = kMagicBits;
            s0 = __dp4a(int(w[c][0]), int(x0.x), s0);
            s0 = __dp4a(int(w[c][1]), int(x0.y), s0);
            s0 = __dp4a(int(w[c][2]), int(x0.z), s0);
            s0 = __dp4a(int(w[c][3]), int(x0.w), s0);
            int s1 = SUB == 32 ? s0 : kMagicBits;
            s1 = __dp4a(int(w[c][4]), int(x1.x), s1);
            s1 = __dp4a(int(w[c][5]), int(x1.y), s1);
            s1 = __dp4a(int(w[c][6]), int(x1.z), s1);
            s1 = __dp4a(int(w[c][7]), int(x1.w), s1);
            if constexpr (SUB == 32) {
              s0 = s1;
            }
            float& ac = acc[r][c];
            ac = fmaf(__int_as_float(s0) - kMagic, dx * f[c][0], ac);
            if constexpr (MINS) {
              ac = fmaf(SUB == 16 ? ds.x : ds.x + ds.y, m[c][0], ac);
            }
            if constexpr (SUB == 16) {
              ac = fmaf(__int_as_float(s1) - kMagic, dx * f[c][1], ac);
              if constexpr (MINS) ac = fmaf(ds.y, m[c][1], ac);
            }
          }
        }
      }
    }
  }
  // Every row's sums by the tree, into y.
  __device__ __forceinline__ void write(int rows, int n0, int N, float* y, int ldy, int accumulate,
                                        float* sm = nullptr, int sj = 0) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r >= rows) break;
#pragma unroll
      for (int c = 0; c < C; ++c) {
        float v = acc[r][c];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);  // every lane: the same sum
        if (lane == (r * C + c) % 32 && n0 + c < N) {
          float* dst = y + size_t(r) * ldy + n0 + c;
          *dst = accumulate ? *dst + v : v;
          if (sm) sm[r * 64 + sj + c] = v;
        }
      }
    }
  }
};

// A round's GLU in its gate|up GEMM (Launch::glu): the launch's y is column col0 of the gate|up rows gu [rows][ld]
// (gate 0..I-1, up I..2I-1), all of them (N = 2 I) or the up run's alone (col0 = I; the gate's launch before has
// written the gate's).  act(gate) * up goes to o in 8 bits as swiglu_split leaves it: put_q8 gives put_q8_pairs's
// bits (the same largest magnitude, integers and sums).
struct RoundGluArgs {
  const float* gu = nullptr;  // null: no GLU
  int ld = 0, I = 0, col0 = 0;
  Out o{nullptr, nullptr, nullptr, nullptr};
  int act = FLYX_MOE_SWIGLU;  // the gate's activation (RoundGlu::act)
  bool exact = false;         // RoundGlu::exact (situ_exact::situ for SwiGLU)
};

// The launch's column of a GLU's group g whose j-th column (0..63: 32 of gate, then 32 of up; the up run alone:
// 0..31) a warp takes; N where j is past the group's (a block of 64 columns a pass on the up run alone).
__device__ __forceinline__ int glu_column(const RoundGluArgs& g, int N, int grp, int j) {
  if (N == 2 * g.I) return j < 32 ? 32 * grp + j : g.I + 32 * grp + j - 32;
  return j < 32 ? 32 * grp + j : N;
}

// The runs after the first in the same launch (a stack's next projections on the same rows, regions/linear.cpp;
// gemm_blocks_staged_runs): each run's N columns are written after the run's before it.  None: N = 0.
struct RoundNext {
  const uint8_t* W = nullptr;
  const uint16_t* D = nullptr;
  int N = 0;
};
constexpr int kRoundMore = 2;  // the most runs after the first
struct RoundMore {
  RoundNext run[kRoundMore];
};
// The runs of a group launch (gemm_blocks_round_group) as its kernels take them: each run's weights, the rows its
// columns go to, which of the launch's inputs its rows are, and its first turn (the dp4a kernel: a warp's columns a
// turn; the split kernel: a tile), a run's turns after those of the run before it.  The staged rows hold the inputs
// one after the other: input g's row r is row g rows + r of a round of inputs x rows rows.
// early: the kernel sends its first weights before it waits for the kernel before it (as a launch of one run does);
// 0 where the weights were asked of L2 ahead (blocks_ahead): they are there or on their way, and loads of bytes on
// their way hold up the memory traffic of the SMs they come from, the kernel before's with it.
struct GroupRun {
  const uint8_t* W = nullptr;
  const uint16_t* D = nullptr;
  float* y = nullptr;
  int N = 0, ldy = 0, input = 0, turn0 = 0;
};
struct GroupRuns {
  GroupRun run[kRoundGroupRuns];
  int n = 0, turns = 0, inputs = 1, early = 1;
};
struct NoRuns {};  // a launch of one run: its weights and its rows are the kernel's own parameters
// The inputs a launch reads and the tiles of TW columns it takes: one run's of N columns, or a group's.
__device__ __forceinline__ int runs_inputs(const NoRuns&) { return 1; }
__device__ __forceinline__ int runs_inputs(const GroupRuns& G) { return G.inputs; }
__device__ __forceinline__ int runs_tiles(const NoRuns&, int N, int TW) { return (N + TW - 1) / TW; }
__device__ __forceinline__ int runs_tiles(const GroupRuns& G, int, int) { return G.turns; }
template <class F>
constexpr bool kTypeMins = F::kFlatRun != 0;  // a type with a minimum: the rows' sums are staged too
template <>
constexpr bool kTypeMins<void> = false;

// A run after the first: its columns are turns t0 .. t0 + N - 1 of the grid's (turn t is warp t % warps's), one
// column each, as RoundColumns computes any column.
template <class F, int R>
__device__ __forceinline__ void round_more(const Tables& T, const typename Q8LocalOf<F>::type& local, const int8_t* a,
                                           const float* da, const float* sa, int K, int units, int rows, int warp,
                                           int warps, int t0, const RoundNext& run, float* y, int ldy,
                                           int accumulate) {
  if (rows <= 0) return;
  int t = warp;
  if (t < t0) t += (t0 - t + warps - 1) / warps * warps;
  RoundColumns<F, R, 1, kUnitsAhead<F, 1, 0>> cols;
  for (; t < t0 + run.N; t += warps) {
    cols.start(run.W, run.D, run.N, units, t - t0);
    cols.finish(T, local, a, da, sa, K, units, rows, t - t0, run.N, y, ldy, accumulate);
  }
}

// The rows through shared memory a window of kRoundWindow groups of K at a time (STAGED == 2), in two buffers: the
// block's warps take a window (each its columns, the same chains as ever: the same bits) while the next is copied in.
// The warps of a block walk the windows together, a pass of the block's columns at a time.
constexpr int kRoundWindow = 64;  // groups of 32 (two spans of round_q8_at); the sums' slots ahead stay within one
template <int U>
constexpr int kWindowUnitsAhead = kRoundWindow % (32 * U) == 0 ? U : kRoundWindow / 32;

template <class F, int R>
__host__ __device__ constexpr size_t round_window_bytes(bool mins) {
  return size_t(R) * kRoundWindow * 32 + size_t(R) * kRoundWindow * 4 + (mins ? size_t(R) * kRoundWindow * 8 : 0);
}
// Whether the two windows of a round of R rows, with the type's tables, fit in a block's shared memory on every GPU a
// release has code for (99 KB opt-in, the least any of them gives: GA10x, AD10x, GB20x).  There a staged
// configuration of one run is never left with rows in global memory, and a release build has no kernel for it.
template <class F, int R>
__host__ __device__ constexpr bool round_windows_fit() {
  return 2 * round_window_bytes<F, R>(F::kFlatRun != 0) + Q8LocalOf<F>::kBytes <= 99 * 1024;
}

// Exact reachability check for a compiled dp4a kernel instance on compute capability `cc` (0: any of the built ones).
template <class F, int R, int C, int U, int NW, int STAGED, int P, bool HAS_MORE, bool GLU, bool GROUP>
__host__ __device__ constexpr bool round_kernel_active(int cc) {
#if FLYX_TUNE_CANDIDATES
  (void)cc;
  return true;
#else
  const int di = tables::ggml_type_index(F::kDtype);
  if (di < 0) return false;
  const int b = tables::arch_bucket(cc);
  const unsigned mask = GLU        ? tables::kReachRoundGlu[b][di]
                        : HAS_MORE ? tables::kReachRoundStack[b][di]
                                   : tables::kReachRoundDp4a[b][di];
  bool hit = false;
#define X(i, CR, CC, CU, CNW, CS, CP)                                                                         \
  if (mask & (1u << i)) {                                                                                     \
    constexpr int ec = kRoundColumns<F, CC>, eu = kUnitsAhead<F, CC, CU>;                                     \
    if (CR == R && ec == C && eu == U && CNW == NW && CS == STAGED && CP == P) hit = true;                    \
    if (!HAS_MORE && !GLU && CS == 1 && CR == R && ec == C && kWindowUnitsAhead<eu> == U && CNW == NW &&      \
        STAGED == 2 && CP == P)                                                                               \
      hit = true;                                                                                             \
    if ((CS == 1 || CS == 2) && CR == R && ec == C && eu == U && kRoundWarps == NW && STAGED == 0 &&          \
        CP == P && (HAS_MORE || GLU || GROUP || !round_windows_fit<F, R>()))                                  \
      hit = true;                                                                                             \
  }
  FLYX_BLOCKS_ROUND(X)
#undef X
  return hit;
#endif
}

template <class F, int Bit>
__host__ __device__ constexpr bool round_tc_active(int cc) {
#if FLYX_TUNE_CANDIDATES
  (void)cc;
  return true;
#else
  const int di = tables::ggml_type_index(F::kDtype);
  if (di < 0) return false;
  return (tables::kReachRoundTc[tables::arch_bucket(cc)][di] & (1u << Bit)) != 0;
#endif
}

template <class F, int R, int C, int U, int NW, int P, class Cols>
__device__ __forceinline__ void round_windows(const Tables& T, const typename Q8LocalOf<F>::type& local, const int8_t* A,
                                              const float* dA, const float* sA, const uint8_t* W, const uint16_t* D,
                                              int N, int K, float* y, int ldy, int rows, int accumulate, Cols& cols,
                                              int warp, int warps, int row0, int my_rows, int first, bool early,
                                              unsigned char* smem) {
  static_assert(kRoundWindow % (32 * U) == 0, "a window holds whole turns of a lane's slots");
  constexpr bool MINS = F::kFlatRun != 0;
  constexpr int RP = R / P;
  const int units = K / 32, windows = (units + kRoundWindow - 1) / kRoundWindow, nr = min(rows, R);
  const size_t buf = round_window_bytes<F, R>(MINS);
  auto stage = [&](int w, int b) {  // window w's rows into buffer b
    unsigned char* base = smem + b * buf;
    int8_t* xa = reinterpret_cast<int8_t*>(base);
    float* xd = reinterpret_cast<float*>(base + size_t(R) * kRoundWindow * 32);
    float* xs = xd + size_t(R) * kRoundWindow;
    const int u0 = w * kRoundWindow, wu = min(kRoundWindow, units - u0);
    for (int i = threadIdx.x; i < nr * wu * 2; i += blockDim.x) {  // 16 bytes a piece
      const int r = i / (wu * 2), j = i % (wu * 2);
      cp_async16(xa + size_t(r) * kRoundWindow * 32 + 16 * j, A + size_t(r) * K + size_t(u0) * 32 + 16 * j);
    }
    for (int i = threadIdx.x; i < nr * wu; i += blockDim.x) {
      const int r = i / wu, j = i % wu;
      cp_async4(xd + size_t(r) * kRoundWindow + j, dA + size_t(r) * units + u0 + j);
    }
    if constexpr (MINS) {
      for (int i = threadIdx.x; i < nr * wu * 2; i += blockDim.x) {
        const int r = i / (wu * 2), j = i % (wu * 2);
        cp_async4(xs + size_t(r) * kRoundWindow * 2 + j, sA + size_t(r) * units * 2 + size_t(u0) * 2 + j);
      }
    }
    cp_async_commit();
  };
  const int block_first = (blockIdx.x * (NW / P)) * C;  // the block's first warp's first column
  for (int pass = 0;; ++pass) {
    const int n0 = first + pass * warps * C;
    if (block_first + pass * warps * C >= N) break;  // the same for every warp of the block
    const bool active = n0 < N && my_rows > 0;
    if (active) {
      if (!early || pass > 0) cols.start(W, D, N, units, n0);
      cols.zero();
    }
    stage(0, 0);
    for (int w = 0; w < windows; ++w) {
      if (w + 1 < windows) {
        stage(w + 1, (w + 1) & 1);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();  // window w is in for every warp
      if (active) {
        const unsigned char* base = smem + (w & 1) * buf;
        const int8_t* xa = reinterpret_cast<const int8_t*>(base) + size_t(row0) * kRoundWindow * 32;
        const float* xd = reinterpret_cast<const float*>(base + size_t(R) * kRoundWindow * 32);
        const float* xs = xd + size_t(R) * kRoundWindow;
        const int u0 = w * kRoundWindow;
        cols.sums(T, local, xa, size_t(kRoundWindow) * 32, xd + size_t(row0) * kRoundWindow,
                  xs + size_t(row0) * kRoundWindow * 2, kRoundWindow, u0, units, my_rows, u0,
                  min(units, u0 + kRoundWindow), units);
      }
      __syncthreads();  // every warp is done with buffer w & 1 before window w + 2 goes there
    }
    if (active) cols.write(my_rows, n0, N, y + size_t(row0) * ldy, ldy, accumulate);
  }
  (void)RP;
}

// The columns of a round's gate|up GEMM that also writes its GLU (k_round_blocks_q8, GLU): block b takes the groups of
// 32 outputs b, b + gridDim.x, ..., a group's 64 columns (32 of gate, then 32 of up; the up run alone: its 32) NW C a
// pass, each warp C of them as ever (the same sums, into y), and their sums also in shared memory; once the block's
// warps are done with a group (a barrier), one warp (the group's turn) writes act(gate) * up (RoundGluArgs::act) in
// 8 bits, the gate's from shared memory or, the up run alone, from y.  No warp waits on another block: a group's
// columns are one block's.
template <class F, int R, int C, int U, int NW>
__device__ __forceinline__ void round_glu(const Tables& T, const typename Q8LocalOf<F>::type& local, const int8_t* a,
                                          const float* da, const float* sa, int K, int units, int rows,
                                          const uint8_t* W, const uint16_t* D, int N, float* y, int ldy,
                                          const RoundGluArgs& glu, RoundColumns<F, R, C, U>& cols, bool early) {
  static_assert(64 % (NW * C) == 0, "a block's pass within a group (the up run alone: 32 columns, some warps idle)");
  __shared__ float group_sums[2][R][64];  // a group's in turn: the warp that writes one reads it while the next fills
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, groups = glu.I / 32;
  const bool both = N == 2 * glu.I;
  const int passes = ((both ? 64 : 32) + NW * C - 1) / (NW * C);
  if (int(blockIdx.x) >= groups) pdl_trigger();
  for (int g = blockIdx.x, k = 0; g < groups; g += gridDim.x, ++k) {
    float* s = &group_sums[k & 1][0][0];
    for (int q = 0; q < passes; ++q) {
      const int j = q * NW * C + w * C, n0 = glu_column(glu, N, g, j);
      // The kernel after (the down GEMM) may launch once every block is at its last pass: launched from the start,
      // its blocks share the SMs this launch leaves free (a group a block: fewer blocks than turns) and their early
      // weights took this launch's bandwidth (2 rows, IQ3_XXS gate|up: 48 -> 57 us).
      if (g + int(gridDim.x) >= groups && q + 1 == passes) pdl_trigger();
      if (n0 >= N) continue;  // none of the group's for this warp
      if (!early || k || q) cols.start(W, D, N, units, n0);
      cols.finish(T, local, a, da, sa, K, units, rows, n0, N, y, ldy, 0, s, both ? j : 32 + j);
    }
    __syncthreads();  // the group's sums are in
    if (w == k % NW) {
      for (int r = 0; r < rows; ++r) {
        const float gate = both ? s[r * 64 + lane] : __ldcg(glu.gu + size_t(r) * glu.ld + 32 * g + lane);
        const float up_v = s[r * 64 + 32 + lane];
        const float act_v = (glu.exact && glu.act == FLYX_MOE_SWIGLU) ? situ_exact::situ(gate, up_v, 0.f, 0.f)
                                                                      : glu_act(glu.act, gate) * up_v;
        put_q8<false, true>(glu.o, r, g, act_v);
      }
    }
  }
}

// STAGED: the block first copies the round's rows to shared memory and reads them there (the dynamic shared memory
// round_rows_bytes gives).  Read from global memory, the rows of a wide layer come back from L2 for every column a
// warp takes, each row's after the row before has been used (the registers are the same): at 8 rows two thirds of
// the row loop is waiting for them.
// Fn, Fn2: the block types of the runs after the first (RoundMore), or void.  Their columns are turns of their own,
// one column each, after the first run's ceil(N / C) (a column of K takes a lane about as many loads as C columns of
// the first run: the same groups ahead in all), so the first run's columns go as they would alone and the others'
// even out the last turn.  Which warp takes a column changes no bits.
// P: neighbouring warps that take the same columns, each R / P of the rows (part p rows p R / P ..): more warps on
// a layer of few columns, each with a shorter row loop between its loads; a row's sums are the same 32 chains.
// GLU: the launch also writes a round's GLU (glu; round_glu takes the columns a block a group at a time).
// GROUP: a group launch's runs (runs; W, D, N, y, ldy, accumulate and more unused): the grid's turns are the runs' in
// order, ceil(N / C) of each, a turn the warp's C columns of its run, on the rows of the run's input, into the run's
// own rows.  STAGED: every input's rows in shared memory, one input after the other as the scratch holds them.  A
// column's sums are those of its run alone: the same bits.
template <class F, int R, int C, int U, int NW, int STAGED, int P, class Fn, class Fn2, bool GLU, bool GROUP>
__device__ __forceinline__ void round_blocks_q8_body(const Tables& T, const typename Q8LocalOf<F>::type& local,
                                                     const typename Q8LocalOf<Fn>::type& local_next,
                                                     const typename Q8LocalOf<Fn2>::type& local_next2,
                                                     unsigned char* staged_rows, const int8_t* A, const float* dA,
                                                     const float* sA, const uint8_t* __restrict__ W,
                                                     const uint16_t* __restrict__ D, int N, int K,
                                                     float* __restrict__ y, int ldy, int rows, int accumulate,
                                                     const RoundMore& more, const RoundGluArgs& glu,
                                                     std::conditional_t<GROUP, const GroupRuns&, NoRuns> runs) {
  constexpr bool MINS = kTypeMins<F> || kTypeMins<Fn> || kTypeMins<Fn2>;
  const int units = K / 32;
  // The inputs whose rows the block stages: a group's runs' (read here, not by runs_inputs: a reference to the
  // argument changes the code nvcc makes of the one-run instances).
  int inputs = 1;
  if constexpr (GROUP) inputs = runs.inputs;
  int8_t* const xa = reinterpret_cast<int8_t*>(staged_rows);
  float* const xd = reinterpret_cast<float*>(staged_rows + size_t(inputs) * R * K);
  float* const xs = xd + size_t(inputs) * R * units;
  constexpr int RP = R / P;  // the rows a warp holds
  const int wid = blockIdx.x * NW + int(threadIdx.x >> 5);
  const int warp = wid / P, warps = gridDim.x * (NW / P), row0 = (wid % P) * RP;
  const int my_rows = min(rows - row0, RP);  // this warp's rows (none: the round has fewer than its part's first)
  int first = my_rows > 0 ? warp * C : N;  // the warp's first column (GROUP: its first turn)
  if constexpr (GLU) first = int(blockIdx.x) < glu.I / 32 ? glu_column(glu, N, blockIdx.x, int(threadIdx.x >> 5) * C) : N;
  if constexpr (GROUP) first = my_rows > 0 ? warp : runs.turns;
  [[maybe_unused]] int s = 0;  // GROUP: the run of the warp's turn (its turns go up)
  RoundColumns<F, RP, C, U> cols;
  // The weights are not the kernel before's: in rounds of up to 4 rows the first ones go out before waiting for it,
  // and arrive while it finishes (programmatic dependent launch; rounds of 8 rows lost by it); the next columns' at
  // the top of their pass, as their registers free.  A group asked ahead: after it (GroupRuns::early).
  constexpr bool EARLY = R <= 4;
  bool early = EARLY;
  if constexpr (GROUP) {
    early = EARLY && runs.early;
    if (early && first < runs.turns) {
      while (s + 1 < runs.n && first >= runs.run[s + 1].turn0) ++s;
      cols.start(runs.run[s].W, runs.run[s].D, runs.run[s].N, units, (first - runs.run[s].turn0) * C);
    }
  } else if (early && first < N) {
    cols.start(W, D, N, units, first);
  }
  pdl_wait();  // the rows come from the kernel before
  if constexpr (!GLU) pdl_trigger();  // round_glu: at its block's last pass
  if constexpr (STAGED == 2) {  // the rows a window of K at a time (this function returns from in there)
    static_assert(std::is_void_v<Fn>, "windows: one run");
    round_windows<F, R, C, U, NW, P>(T, local, A, dA, sA, W, D, N, K, y, ldy, rows, accumulate, cols, warp, warps,
                                     row0, my_rows, first, early, staged_rows);
    return;
  }
  if constexpr (STAGED == 1) {
    const int nr = inputs * min(rows, R);  // the rows of every input
    for (int i = threadIdx.x; i < nr * K / 16; i += blockDim.x) cp_async16(xa + 16 * size_t(i), A + 16 * size_t(i));
    for (int i = threadIdx.x; i < nr * units; i += blockDim.x) cp_async4(xd + i, dA + i);
    if constexpr (MINS) {
      for (int i = threadIdx.x; i < nr * units * 2; i += blockDim.x) cp_async4(xs + i, sA + i);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
  }
  const int8_t* const a = (STAGED == 1 ? xa : A) + size_t(row0) * K;
  const float* const da = (STAGED == 1 ? xd : dA) + size_t(row0) * units;
  const float* const sa = (STAGED == 1 ? xs : sA) + size_t(row0) * units * 2;
  if constexpr (GLU) {
    round_glu<F, RP, C, U, NW>(T, local, a, da, sa, K, units, my_rows, W, D, N, y, ldy, glu, cols, early);
  } else if constexpr (GROUP) {
    for (int t = first; t < runs.turns; t += warps) {
      while (s + 1 < runs.n && t >= runs.run[s + 1].turn0) ++s;
      const GroupRun run = runs.run[s];
      const int n0 = (t - run.turn0) * C;
      if (!early || t != first) cols.start(run.W, run.D, run.N, units, n0);
      const size_t in = size_t(run.input) * rows;  // the run's input's first row among the staged ones
      cols.finish(T, local, a + in * K, da + in * units, sa + in * units * 2, K, units, my_rows, n0, run.N,
                  run.y + size_t(row0) * run.ldy, run.ldy, 0);
    }
  } else {  // (not after a return: nvcc calls the loop below unreachable in every GLU instance)
    float* const yr = y + size_t(row0) * ldy;
    for (int n0 = first; n0 < N; n0 += warps * C) {
      if (!early || n0 != first) cols.start(W, D, N, units, n0);
      cols.finish(T, local, a, da, sa, K, units, my_rows, n0, N, yr, ldy, accumulate);
    }
    const int turns = (N + C - 1) / C;  // the first run's
    if constexpr (!std::is_void_v<Fn>) {
      round_more<Fn, RP>(T, local_next, a, da, sa, K, units, my_rows, warp, warps, turns, more.run[0], yr + N, ldy,
                         accumulate);
    }
    if constexpr (!std::is_void_v<Fn2>) {
      round_more<Fn2, RP>(T, local_next2, a, da, sa, K, units, my_rows, warp, warps, turns + more.run[0].N,
                          more.run[1], yr + N + more.run[0].N, ldy, accumulate);
    }
  }
}

template <class F, int R, int C, int U, int NW, int STAGED, int P = 1, class Fn = void, class Fn2 = void,
          bool GLU = false, bool GROUP = false>
__global__ void __launch_bounds__(32 * NW) k_round_blocks_q8(Tables T, const int8_t* A, const float* dA, const float* sA,
                                                             const uint8_t* __restrict__ W,
                                                             const uint16_t* __restrict__ D, int N, int K,
                                                             float* __restrict__ y, int ldy, int rows, int accumulate,
                                                             RoundMore more, RoundGluArgs glu,
                                                             std::conditional_t<GROUP, GroupRuns, NoRuns> runs) {
  static_assert(!GLU || (P == 1 && STAGED != 2 && std::is_void_v<Fn>), "a GLU: one part of the rows, one run");
  static_assert(!GROUP || (!GLU && STAGED != 2 && std::is_void_v<Fn>), "a group: its own runs, not in windows");
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!round_kernel_active<F, R, C, U, NW, STAGED, P, !std::is_void_v<Fn>, GLU, GROUP>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  extern __shared__ __align__(16) unsigned char staged_rows[];  // [inputs R][K] values, their scales and sums
  constexpr bool kAnyLocal = Q8LocalOf<F>::kUses || Q8LocalOf<Fn>::kUses || Q8LocalOf<Fn2>::kUses;
  if constexpr (!kAnyLocal) {
    const Q8EmptyLocal empty{};
    round_blocks_q8_body<F, R, C, U, NW, STAGED, P, Fn, Fn2, GLU, GROUP>(
        T, empty, empty, empty, staged_rows, A, dA, sA, W, D, N, K, y, ldy, rows, accumulate, more, glu, runs);
  } else {
    using Pack = RoundLocalPack<F, Fn, Fn2>;
    __shared__ Pack locals;
    Q8EmptyLocal empty{};
    auto& local = SmemLocalBind<typename Q8LocalOf<F>::type, Q8LocalOf<F>::kUses>::get(locals.buf, Pack::off0, empty);
    auto& local_next =
        SmemLocalBind<typename Q8LocalOf<Fn>::type, Q8LocalOf<Fn>::kUses>::get(locals.buf, Pack::off1, empty);
    auto& local_next2 =
        SmemLocalBind<typename Q8LocalOf<Fn2>::type, Q8LocalOf<Fn2>::kUses>::get(locals.buf, Pack::off2, empty);
    Q8LocalOf<F>::fill(T, local);
    Q8LocalOf<Fn>::fill(T, local_next);
    Q8LocalOf<Fn2>::fill(T, local_next2);
    __syncthreads();
    round_blocks_q8_body<F, R, C, U, NW, STAGED, P, Fn, Fn2, GLU, GROUP>(
        T, local, local_next, local_next2, staged_rows, A, dA, sA, W, D, N, K, y, ldy, rows, accumulate, more, glu,
        runs);
  }
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  }
#endif
}

// ---- rounds of more rows: the integer tensor cores ------------------------------------------------
// The same sums, the 16 rows of a group at once.  A tile of 8 columns takes 4 warps: warp w keeps the streams
// 8 w .. 8 w + 7 of its columns, which in every span of 32 groups are one block of 256 weights (or 8 blocks of
// 32).  Its lanes decode them as the prefill kernel's do (lane t of column g: weights 8 t .. 8 t + 7 of a group,
// the types' load / share / codes / factors), and mma.m16n8k32 multiplies them by the group's 16 rows into exact
// int32 sums from the bits of 1.5 x 2^23, one per sub-group (for a sub-group of 16 the other half's codes are
// zero).  Then the dp4a kernel's float32 steps, element by element, into the stream's own sums; at the end its
// tree: xor 1, 2 and 4 within the warp's 8 streams, xor 8 and 16 among the tile's 4 warps.  So a row's result is
// k_round_blocks_q8's, bit for bit (cuda_ops checks it).
//
// The rows go through shared memory a span at a time (every row's 32 groups; cp.async into a ring of three, two
// spans ahead, so one barrier a span both says a span is in and frees the buffer of the span before it), a
// group's 32 values in 32 bytes, a row padded so that the eight rows one load reads are in different banks.  Every
// block of threads re-reads the rows for its columns, so a block takes many (CT tiles); the blocks stay and take
// the tiles in turn.
constexpr int kTileWarps = 4;           // warps a tile of 8 columns: 32 streams, 8 a warp
constexpr int kSpanRow = 32 * 32 + 32;  // bytes of a row's span in shared memory: 32 groups, and 32 of padding
constexpr int kRowBuffers = 3;

template <class F, int R, int CT, bool Cols = false>
struct MmaSmemBase {
  static constexpr int E = Cols ? R / 2 : R / 4;
  static constexpr bool MINS = F::kFlatRun != 0;  // the types with a minimum
  alignas(16) int8_t rows[kRowBuffers][R][kSpanRow];
  float d[kRowBuffers][R][33];
  alignas(8) float sums[MINS ? kRowBuffers : 1][MINS ? R : 1][66];
  float tree[CT][kTileWarps][32][E];  // a warp's 8 streams added up, for the tile's first warp

  template <int SLOTS, class Raw, class Scales, class Load, class Compute>
  __device__ __forceinline__ void run_spans(const int8_t* A, const float* dA, const float* sA, int K, int valid_rows,
                                             Raw (&raw)[SLOTS], Scales (&rs)[SLOTS], Load load, Compute compute) {
    constexpr int THREADS = 32 * kTileWarps * CT;
    const int tid = threadIdx.x, units = K / 32, spans = (units + 31) / 32;
    auto stage = [&](int j, int b) {  // span j of the rows into buffer b, on its way (absent rows: zeros)
      const int n_s = min(32, units - 32 * j);
      for (int i = tid; i < R * 2 * n_s; i += THREADS) {  // a span is its groups' first halves, then their second
        const int r = i / (2 * n_s), c = i - r * 2 * n_s, at = c < n_s ? 32 * c : 32 * (c - n_s) + 16;
        cp_async16(&rows[b][r][at], A + size_t(r < valid_rows ? r : 0) * K + size_t(j) * 1024 + 16 * c, r < valid_rows);
      }
      for (int i = tid; i < R * n_s; i += THREADS) {
        const int r = i / n_s, c = i - r * n_s;
        cp_async4(&d[b][r][c], dA + size_t(r < valid_rows ? r : 0) * units + 32 * j + c, r < valid_rows);
      }
      if constexpr (MINS) {
        for (int i = tid; i < R * 2 * n_s; i += THREADS) {
          const int r = i / (2 * n_s), c = i - r * 2 * n_s;
          cp_async4(&sums[b][r][c], sA + (size_t(r < valid_rows ? r : 0) * units + 32 * j) * 2 + c, r < valid_rows);
        }
      }
      // (Braces above: without them nvcc 13 dropped this commit where MINS is false, and the copies raced the reads.)
      cp_async_commit();
    };
#pragma unroll
    for (int k = 0; k + 1 < SLOTS; ++k) {
      if (k < spans) load(k, raw[k], rs[k]);
    }
    stage(0, 0);
    if (spans > 1) stage(1, 1);
#pragma unroll 1
    for (int j0 = 0; j0 < spans; j0 += SLOTS) {
#pragma unroll
      for (int k = 0; k < SLOTS; ++k) {
        const int j = j0 + k;
        if (j >= spans) break;
        if (j + 1 < spans) cp_async_wait<1>();  // span j's rows; the next span's may still be on their way
        else cp_async_wait<0>();
        // Span j's rows are in for every warp, and every warp is done with span j - 1 (the first time: the tables
        // are in too): its buffer takes span j + 2.
        __syncthreads();
        if (j + 2 < spans) stage(j + 2, (j + 2) % kRowBuffers);
        if (j + SLOTS - 1 < spans) load(j + SLOTS - 1, raw[(k + SLOTS - 1) % SLOTS], rs[(k + SLOTS - 1) % SLOTS]);
        compute(j, j % kRowBuffers, raw[k], rs[k]);
      }
    }
  }

  __device__ __forceinline__ void store(const float (&acc)[8][E], int n0, int N, float* __restrict__ y, int ldy,
                                        int valid_rows, int accumulate, int ct, int wi, int lane) {
    const int g = lane >> 2, t = lane & 3;
    // The tree: xor 1, 2, 4 within the warp's streams; xor 8, 16 among the tile's warps.
#pragma unroll
    for (int e = 0; e < E; ++e)
      tree[ct][wi][lane][e] =
          ((acc[0][e] + acc[1][e]) + (acc[2][e] + acc[3][e])) + ((acc[4][e] + acc[5][e]) + (acc[6][e] + acc[7][e]));
    __syncthreads();
    if (wi == 0) {
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const float v = (tree[ct][0][lane][e] + tree[ct][1][lane][e]) +
                        (tree[ct][2][lane][e] + tree[ct][3][lane][e]);
        const int r = Cols ? 8 * (e >> 2) + 2 * t + (e & 1) : g + 8 * (e >> 1);
        const int col = n0 + (Cols ? g + 8 * ((e >> 1) & 1) : 2 * t + (e & 1));
        if (r < valid_rows && col < N) {
          float* dst = y + size_t(r) * ldy + col;
          *dst = accumulate ? *dst + v : v;
        }
      }
    }
  }
};

template <class F, int R, int CT, bool Cols = false, bool HasLocal = Q8LocalOf<F>::kUses>
struct MmaSmem : MmaSmemBase<F, R, CT, Cols> {
  typename Q8LocalOf<F>::type local;
  __device__ __forceinline__ void fill_local(const Tables& T) { Q8LocalOf<F>::fill(T, local); }
  __device__ __forceinline__ const typename Q8LocalOf<F>::type& get_local() const { return local; }
};
template <class F, int R, int CT, bool Cols>
struct MmaSmem<F, R, CT, Cols, false> : MmaSmemBase<F, R, CT, Cols> {
  __device__ __forceinline__ void fill_local(const Tables&) {}
  __device__ __forceinline__ Q8EmptyLocal get_local() const { return Q8EmptyLocal{}; }
};

template <class F, int R, int CT>
__global__ void __launch_bounds__(32 * kTileWarps * CT)
k_round_blocks_mma(Tables T, const int8_t* A, const float* dA, const float* sA, const uint8_t* __restrict__ W,
                   const uint16_t* __restrict__ D, int N, int K, float* __restrict__ y, int ldy, int rows, int accumulate) {
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!round_tc_active<F, R == 8 ? 0 : 1>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  using S = MmaSmem<F, R, CT>;
  // BPW: blocks a warp takes a span; E: the sums a lane holds a stream (rows g, g + 8 with R 16; columns 2 t, 2 t + 1)
  constexpr int GROUPS = F::kValues / 32, BPW = 8 / GROUPS, SUB = F::kSub, E = S::E;
  constexpr bool MINS = S::MINS;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<S*>(smem_raw);
  sm.fill_local(T);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wi = warp % kTileWarps, ct = warp / kTileWarps;
  const int g = lane >> 2, t = lane & 3;
  const int blocks = K / F::kValues, tiles = (N + 8 * CT - 1) / (8 * CT);
  pdl_wait();  // the rows come from the kernel before
  pdl_trigger();
  for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const int n0 = tile * 8 * CT + ct * 8, n = min(n0 + g, N - 1);  // a column past N: the last one's bytes, not written
    const uint8_t* wn = W + size_t(n) * blocks * F::kStride;
    const uint16_t* dn = D + size_t(n) * blocks * F::kScales;
    // The warp's weights a span: SLOTS spans of them in registers, a span's loaded SLOTS - 1 spans ahead into the
    // slot the span before it left (no copies between slots: a load is waited for where it is used).
    constexpr int SLOTS = BPW == 1 ? 3 : 2;
    typename F::Raw raw[SLOTS][BPW];
    float rs[SLOTS][BPW][2];
    auto load = [&](int j, typename F::Raw* r, float (*s)[2]) {
#pragma unroll
      for (int bi = 0; bi < BPW; ++bi) {
        const int b0 = (32 * j + 8 * wi) / GROUPS + bi, b = b0 < blocks ? b0 : blocks - 1;
        r[bi] = block_load<F>(wn, dn, size_t(b), t);
        s[bi][0] = block_scale<F>(wn, dn, size_t(b), 0);
        s[bi][1] = F::kScales > 1 ? block_scale<F>(wn, dn, size_t(b), 1) : 0.f;
      }
    };
    float acc[8][E];
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
      for (int e = 0; e < E; ++e) acc[s][e] = 0.f;
    // Span j: the warp's 8 streams, its weights in r, s; the rows in buffer buf.
    auto compute = [&](int j, int buf, const typename F::Raw* r, const float (*sc)[2]) {
#pragma unroll
      for (int bi = 0; bi < BPW; ++bi) {
        if ((32 * j + 8 * wi) / GROUPS + bi >= blocks) continue;  // past K: the same for the whole warp
        const typename F::Lane ln = F::share(r[bi], t, lane);
#pragma unroll
        for (int G = 0; G < GROUPS; ++G) {
          const int s = bi * GROUPS + G, ul = 8 * wi + s;  // the warp's stream; the group within the span
          uint32_t w[2];
          float f, m;
          F::codes(T, sm.get_local(), ln, G, w);
          F::factors(ln, G, sc[bi][0], sc[bi][1], &f, &m);
          // The factors of columns 2 t and 2 t + 1 (of each sub-group: lanes 0, 1 and 2, 3 of a column hold one each).
          float fc[2][2], mc[2][2];
#pragma unroll
          for (int h = 0; h < 32 / SUB; ++h) {
            const int o = SUB == 16 ? 2 * h : 0;
            fc[0][h] = __shfl_sync(0xffffffffu, f, 8 * t + o);
            fc[1][h] = __shfl_sync(0xffffffffu, f, 8 * t + 4 + o);
            if constexpr (MINS) {
              mc[0][h] = __shfl_sync(0xffffffffu, m, 8 * t + o);
              mc[1][h] = __shfl_sync(0xffffffffu, m, 8 * t + 4 + o);
            }
          }
          // rows g and g + 8 (R 8: zeros), the lane's 8 values of the group: k 4 t .. and 16 + 4 t .. of the MMA
          const uint2 x0 = *reinterpret_cast<const uint2*>(&sm.rows[buf][g][32 * ul + 8 * t]);
          uint2 x8 = make_uint2(0u, 0u);
          float dr[2] = {sm.d[buf][g][ul], 0.f};
          float2 sr[2] = {make_float2(0.f, 0.f), make_float2(0.f, 0.f)};
          if constexpr (MINS) {
            sr[0] = *reinterpret_cast<const float2*>(&sm.sums[buf][g][2 * ul]);
          }
          if constexpr (R == 16) {
            x8 = *reinterpret_cast<const uint2*>(&sm.rows[buf][g + 8][32 * ul + 8 * t]);
            dr[1] = sm.d[buf][g + 8][ul];
            if constexpr (MINS) sr[1] = *reinterpret_cast<const float2*>(&sm.sums[buf][g + 8][2 * ul]);
          }
          const uint32_t a[4] = {x0.x, x8.x, x0.y, x8.y};
          int c0[4], c1[4];
          if constexpr (SUB == 32) {
            mma_s8_k32_sums(c0, a, w);
          } else {  // the first 16 weights are lanes 0, 1's, the last 16 lanes 2, 3's
            const uint32_t lo[2] = {t < 2 ? w[0] : 0u, t < 2 ? w[1] : 0u}, hi[2] = {t < 2 ? 0u : w[0], t < 2 ? 0u : w[1]};
            mma_s8_k32_sums(c0, a, lo);
            mma_s8_k32_sums(c1, a, hi);
          }
#pragma unroll
          for (int e = 0; e < E; ++e) {
            const int h = e >> 1, c = e & 1;  // row g (+ 8 h), column 2 t + c
            float& v = acc[s][e];
            v = fmaf(mma_sum_float(c0[e]), dr[h] * fc[c][0], v);
            if constexpr (MINS) {
              v = fmaf(SUB == 16 ? sr[h].x : sr[h].x + sr[h].y, mc[c][0], v);
            }
            if constexpr (SUB == 16) {
              v = fmaf(mma_sum_float(c1[e]), dr[h] * fc[c][1], v);
              if constexpr (MINS) v = fmaf(sr[h].y, mc[c][1], v);
            }
          }
        }
      }
    };
    sm.run_spans(A, dA, sA, K, rows, raw, rs, load, compute);
    sm.store(acc, n0, N, y, ldy, rows, accumulate, ct, wi, lane);
  }
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  }
#endif
}

// ---- rounds of a few rows on the tensor cores, the columns in the MMA's first operand ----------------
// The same sums once more, with the weights as the MMA's first operand: mma.m16n8k32 takes 16 columns x 32 values
// of a group and the group's values of 8 rows, so a round of up to 8 rows fills it (two MMAs for 16), where
// k_round_blocks_mma, its rows the first operand, leaves half of it empty with 8 and decodes a column for every 8
// columns of output.  Lane t of quad g decodes the values 8 t .. 8 t + 7 of the group for columns g and g + 8 (the
// types' load / share / codes / factors, once a column; the rows' values in the same order of k, so the integer
// sums are exact as before), and its sums are those two columns' for rows 2 t and 2 t + 1: the factors are the
// lane's own (sub-groups of 16: the other half's from lane t ^ 2).  The streams, the rows in shared memory and the
// tree are k_round_blocks_mma's: a row's result is k_round_blocks_q8's, bit for bit (cuda_ops checks it).
// SLOTS: spans of a warp's weights in registers (loads in flight: SLOTS - 1 spans ahead).
template <class F, int R, int CT, int SLOTS>
__global__ void __launch_bounds__(32 * kTileWarps * CT)
k_round_blocks_cols(Tables T, const int8_t* A, const float* dA, const float* sA, const uint8_t* __restrict__ W,
                    const uint16_t* __restrict__ D, int N, int K, float* __restrict__ y, int ldy, int rows,
                    int accumulate) {
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!round_tc_active<F, 2>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  using S = MmaSmem<F, R, CT, true>;
  // BPW: blocks a warp takes a span; NT: MMAs of 8 rows; E: the sums a lane holds a stream (columns g, g + 8 x rows
  // 2 t, 2 t + 1, of each 8 rows)
  constexpr int GROUPS = F::kValues / 32, BPW = 8 / GROUPS, SUB = F::kSub, NT = R / 8, E = S::E;
  constexpr bool MINS = S::MINS;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<S*>(smem_raw);
  sm.fill_local(T);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wi = warp % kTileWarps, ct = warp / kTileWarps;
  const int g = lane >> 2, t = lane & 3;
  const int blocks = K / F::kValues, tiles = (N + 16 * CT - 1) / (16 * CT);
  pdl_wait();  // the rows come from the kernel before
  pdl_trigger();
  for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    const int n0 = tile * 16 * CT + ct * 16;
    // columns g and g + 8 (a column past N: the last one's bytes, not written)
    const uint8_t* wn[2];
    const uint16_t* dn[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int n = min(n0 + g + 8 * h, N - 1);
      wn[h] = W + size_t(n) * blocks * F::kStride;
      dn[h] = D + size_t(n) * blocks * F::kScales;
    }
    // The warp's weights a span (both columns): SLOTS spans of them in registers, as k_round_blocks_mma keeps them.
    typename F::Raw raw[SLOTS][BPW][2];
    float rs[SLOTS][BPW][2][2];
    auto load = [&](int j, typename F::Raw (*r)[2], float (*s)[2][2]) {
#pragma unroll
      for (int bi = 0; bi < BPW; ++bi) {
        const int b0 = (32 * j + 8 * wi) / GROUPS + bi, b = b0 < blocks ? b0 : blocks - 1;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          r[bi][h] = block_load<F>(wn[h], dn[h], size_t(b), t);
          s[bi][h][0] = block_scale<F>(wn[h], dn[h], size_t(b), 0);
          s[bi][h][1] = F::kScales > 1 ? block_scale<F>(wn[h], dn[h], size_t(b), 1) : 0.f;
        }
      }
    };
    float acc[8][E];
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
      for (int e = 0; e < E; ++e) acc[s][e] = 0.f;
    // Span j: the warp's 8 streams, its weights in r, s; the rows in buffer buf.
    auto compute = [&](int j, int buf, const typename F::Raw (*r)[2], const float (*sc)[2][2]) {
#pragma unroll
      for (int bi = 0; bi < BPW; ++bi) {
        if ((32 * j + 8 * wi) / GROUPS + bi >= blocks) continue;  // past K: the same for the whole warp
        const typename F::Lane ln[2] = {F::share(r[bi][0], t, lane), F::share(r[bi][1], t, lane)};
#pragma unroll
        for (int G = 0; G < GROUPS; ++G) {
          const int s = bi * GROUPS + G, ul = 8 * wi + s;  // the warp's stream; the group within the span
          uint32_t w[2][2];
          float fc[2][2], mc[2][2];  // [column g, g + 8][sub-group]
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            float f, m;
            F::codes(T, sm.get_local(), ln[h], G, w[h]);
            F::factors(ln[h], G, sc[bi][h][0], sc[bi][h][1], &f, &m);
            if constexpr (SUB == 32) {
              fc[h][0] = f;
              mc[h][0] = m;
            } else {  // lanes t < 2 hold the first sub-group's, t >= 2 the second's
              const float fo = __shfl_xor_sync(0xffffffffu, f, 2);
              fc[h][0] = t < 2 ? f : fo;
              fc[h][1] = t < 2 ? fo : f;
              if constexpr (MINS) {
                const float mo = __shfl_xor_sync(0xffffffffu, m, 2);
                mc[h][0] = t < 2 ? m : mo;
                mc[h][1] = t < 2 ? mo : m;
              }
            }
          }
          // columns g and g + 8: k 4 t .. and 16 + 4 t .. of the MMA are the lane's 8 values of the group
          const uint32_t a[4] = {w[0][0], w[1][0], w[0][1], w[1][1]};
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            // the second operand: row 8 nt + g's same 8 values
            const uint2 x = *reinterpret_cast<const uint2*>(&sm.rows[buf][8 * nt + g][32 * ul + 8 * t]);
            // the scales (and sums) of the lane's rows 8 nt + 2 t, + 1
            float dr[2];
            float2 sr[2] = {make_float2(0.f, 0.f), make_float2(0.f, 0.f)};
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              dr[i] = sm.d[buf][8 * nt + 2 * t + i][ul];
              if constexpr (MINS) sr[i] = *reinterpret_cast<const float2*>(&sm.sums[buf][8 * nt + 2 * t + i][2 * ul]);
            }
            int c0[4], c1[4];
            if constexpr (SUB == 32) {
              const uint32_t b[2] = {x.x, x.y};
              mma_s8_k32_sums(c0, a, b);
            } else {  // the first 16 values are lanes 0, 1's, the last 16 lanes 2, 3's
              const uint32_t lo[2] = {t < 2 ? x.x : 0u, t < 2 ? x.y : 0u}, hi[2] = {t < 2 ? 0u : x.x, t < 2 ? 0u : x.y};
              mma_s8_k32_sums(c0, a, lo);
              mma_s8_k32_sums(c1, a, hi);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int h = e >> 1, i = e & 1;  // column g (+ 8 h), row 8 nt + 2 t + i
              float& v = acc[s][4 * nt + e];
              v = fmaf(mma_sum_float(c0[e]), dr[i] * fc[h][0], v);
              if constexpr (MINS) {
                v = fmaf(SUB == 16 ? sr[i].x : sr[i].x + sr[i].y, mc[h][0], v);
              }
              if constexpr (SUB == 16) {
                v = fmaf(mma_sum_float(c1[e]), dr[i] * fc[h][1], v);
                if constexpr (MINS) v = fmaf(sr[i].y, mc[h][1], v);
              }
            }
          }
        }
      }
    };
    sm.run_spans(A, dA, sA, K, rows, raw, rs, load, compute);
    sm.store(acc, n0, N, y, ldy, rows, accumulate, ct, wi, lane);
  }
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  }
#endif
}

// ---- rounds on the tensor cores with the rows held: the streams split among blocks of threads ----------------
// k_round_blocks_mma's blocks copy the whole of the round's rows again for every 32 columns they take (a tile's 4
// warps take its 32 streams, 8 each, and a block holds 4 tiles' sums): with 16 rows those copies are about as many
// bytes as the weights (RTX 5090, Q4_K 17408 x 5120: 42 us with 1 row, 72 with 16; dp4a 32 with 1 row).  Here the
// streams go to kSplitSets blocks of threads, 8 each (set q: groups 8 q .. 8 q + 7 of every span), and a block holds
// its set's share of the rows in shared memory for the whole launch (a quarter of them: up to 16 rows of K 17408 fit)
// while its warps take tiles of 8 columns in turn, each warp all of a tile's 8 streams of the set on its own: after
// the rows are in, no barrier.  A warp computes its streams as k_round_blocks_mma's warp of the same streams does (the
// same MMAs and sums in the same order), adds them up (xor 1, 2, 4) and leaves that in the scratch (round_parts); the
// last of a tile's kSplitSets warps to arrive adds the sets (xor 8, 16: (P0 + P1) + (P2 + P3)), writes the tile and
// sets its counter (round_count) back to zero.  The same bits as k_round_blocks_mma and k_round_blocks_q8.
constexpr int kSplitSets = 4;

// The tables k_round_blocks_split decodes with: with BIG a type's MmaLocal where it has one, else its Q8Local
// (Q8EmptyLocal, 0 bytes, for register-only types).
template <class F, bool BIG, class = void>
struct SplitTables {
  using type = typename Q8LocalOf<F>::type;
  static constexpr bool kUses = Q8LocalOf<F>::kUses;
  static constexpr size_t kBytes = Q8LocalOf<F>::kBytes;
  static __device__ __forceinline__ void fill(const Tables& T, type& L) { Q8LocalOf<F>::fill(T, L); }
};
template <class F>
struct SplitTables<F, true, std::void_t<typename F::MmaLocal>> {
  using type = typename F::MmaLocal;
  static constexpr bool kUses = true;
  static constexpr size_t kBytes = sizeof(type);
  static __device__ __forceinline__ void fill(const Tables& T, type& L) { F::mma_tables(T, L); }
};
template <class F, class = void>
constexpr bool kHasMmaLocal = false;
template <class F>
constexpr bool kHasMmaLocal<F, std::void_t<typename F::MmaLocal>> = true;

// The shared memory of k_round_blocks_split for R rows of K: the set's rows (8 groups of 32 a span, each row padded
// by 32 bytes so that the eight rows a load reads are in different banks), their scales and (types with a minimum)
// their sums: a group's two, or (sub-groups of 32) the two added as the kernels add them where they are used.
// inputs: a group launch's (GroupRuns), R rows of each, one input after the other.
// Where wide K (e.g. K = 19968 at R = 16 on 99 KiB SMEM GPUs) overflows opt-in SMEM with all three staged, fit()
// drops s (reading sA from L1/L2) first, then d (reading dA from L1/L2), preserving identical float32 operations.
template <class F, int R, bool BIG>
struct SplitLayout {
  static constexpr bool MINS = F::kFlatRun != 0;
  static constexpr int SUMS = F::kSub == 16 ? 2 : 1;  // sums a group
  static constexpr size_t kLocalBytes = SplitTables<F, BIG>::kBytes;
  int spans = 0, row_stride = 0, d_stride = 0, s_stride = 0;  // bytes; floats; floats
  bool stage_d = true, stage_s = MINS;
  size_t rows_at = 0, d_at = 0, s_at = 0, local_at = 0, bytes = 0;
  __host__ __device__ constexpr explicit SplitLayout(int K, bool use_d = true, bool use_s = MINS, int inputs = 1)
      : stage_d(use_d), stage_s(MINS && use_s) {
    const int units = K / 32;
    const size_t held = size_t(inputs) * R;
    spans = (units + 31) / 32;
    row_stride = spans * 256 + 32;
    d_stride = spans * 8 + 2;  // two groups' scales a load (8-byte aligned), the eight rows a load reads in other banks
    s_stride = spans * 8 * SUMS + 2;
    rows_at = 0;
    d_at = rows_at + held * row_stride;
    s_at = d_at + (stage_d ? held * d_stride * 4 : 0);
    local_at = (s_at + (stage_s ? held * s_stride * 4 : 0) + 15) / 16 * 16;
    bytes = local_at + kLocalBytes;
  }
  __host__ __device__ static constexpr SplitLayout fit(int K, size_t limit, int inputs = 1) {
    const SplitLayout full(K, true, MINS, inputs);
    if (full.bytes <= limit) return full;
    if constexpr (MINS) {
      const SplitLayout no_s(K, true, false, inputs);
      if (no_s.bytes <= limit) return no_s;
    }
    return SplitLayout(K, false, false, inputs);
  }
};

// Compile-time SMEM budget checks (99 KiB = 101,376 B opt-in limit on sm_89 / sm_120).
static_assert(SplitLayout<FQ4_K, 16, true>::kLocalBytes == 0, "Q4_K Q8 split uses 0 B local table");
static_assert(SplitLayout<FQ5_K, 16, true>::kLocalBytes == 0, "Q5_K Q8 split uses 0 B local table");
static_assert(SplitLayout<FQ6_K, 16, true>::kLocalBytes == 0, "Q6_K Q8 split uses 0 B local table");
static_assert(SplitLayout<FQ3_K, 16, true>::kLocalBytes == 0, "Q3_K Q8 split uses 0 B local table");
static_assert(SplitLayout<FQ2_K, 16, true>::kLocalBytes == 0, "Q2_K Q8 split uses 0 B local table");
static_assert(SplitLayout<FQ8_0, 16, true>::kLocalBytes == 0, "Q8_0 Q8 split uses 0 B local table");
static_assert(Q8LocalOf<FIQ3_XXS>::kBytes == 1024, "IQ3_XXS Q8Local is 1 KB UnitLocal");
static_assert(Q8LocalOf<FIQ3_S>::kBytes == 2048, "IQ3_S Q8Local is 2 KB u32_rows");
static_assert(Q8LocalOf<FIQ2_S>::kBytes == 4096, "IQ2_S Q8Local is 4 KB rows (no signs table)");
static_assert(SplitLayout<FQ4_K, 16, true>(17408).bytes == 87808, "Q4_K R=16 K=17408 split SMEM");
static_assert(SplitLayout<FQ4_K, 16, true>::fit(19968, 101376).bytes == 92800,
              "Q4_K R=16 K=19968 split fits under 99 KiB");
static_assert(SplitLayout<FQ6_K, 16, true>(19968).bytes == 92800, "Q6_K R=16 K=19968 split fits under 99 KiB");
static_assert(SplitLayout<FIQ3_XXS, 16, false>(19968).bytes == 93824, "IQ3_XXS Q8Local R=16 K=19968 split SMEM");
static_assert(SplitLayout<FIQ3_XXS, 16, true>::fit(19968, 101376).bytes == 98816,
              "IQ3_XXS MmaLocal R=16 K=19968 split fits under 99 KiB");
static_assert(SplitLayout<FIQ3_S, 16, false>(19968).bytes == 94848, "IQ3_S Q8Local R=16 K=19968 split SMEM");
static_assert(SplitLayout<FIQ2_S, 16, true>(19968).bytes == 96896, "IQ2_S Q8Local R=16 K=19968 split SMEM");

// COLS (rounds of up to 8 rows): the columns in the MMA's first operand, 16 a tile (lane g, t: columns g and g + 8,
// the same 8 weights of a group as with the rows there), the rows its second (the round's 8, row g a lane's): no
// MMA multiplies rows of zeros, and a lane's sums are its own columns', whose factors it decoded itself (no
// shuffles).  Every sum is a stream's of the same groups in the same order, so the bits are the same.
// GROUP: a group launch's runs (runs; W, D, N, y and ldy unused): the tiles are the runs' in order, ceil(N / TW) of
// each, a tile's columns its run's, on the rows of the run's input (the block holds its set's share of every
// input's rows), into the run's own rows.  A tile's sums are those of its run's own launch: the same bits.
// R 32 and more (a wide round's rows, 16 a slice): a group's codes are decoded once and multiplied by each slice's 16
// rows in an MMA of its own, a row's sums the streams' of the same groups in the same order, by the same tree: every
// row the bits of its launch among 1 to 16 rows, the weights read once for all of them.  A lane then holds R / 4
// sums a stream, so a block has fewer warps (kSplitWideWarps).
template <class F, int R, int NW, bool BIG, bool COLS = false, int SLOTS_P = 2, bool GROUP = false>
__global__ void __launch_bounds__(32 * NW, 1)
k_round_blocks_split(Tables T, const int8_t* A, const float* dA, const float* sA, const uint8_t* __restrict__ W,
                     const uint16_t* __restrict__ D, int N, int K, float* __restrict__ y, int ldy, int rows,
                     int accumulate, float* __restrict__ parts, int* __restrict__ count, int stage_flags,
                     std::conditional_t<GROUP, GroupRuns, NoRuns> runs) {
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!round_tc_active<F, COLS ? 5
                                       : (R > 16) ? kRoundWideTcBit
                                       : SLOTS_P == 1 ? (R == 8 ? 8 : 9)
                                                      : (R == 8 ? 3 : 4)>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  static_assert(!COLS || R == 8, "the columns' kernel: rounds of up to 8 rows");
  static_assert(R == 8 || R % 16 == 0, "the rows a block holds: 8, or slices of 16");
  // BPW: blocks a warp takes a span; E: the sums a lane holds a stream (rows g, g + 8 with R 16, of each slice of 16
  // with more; columns 2 t, 2 t + 1; COLS: columns g, g + 8, rows 2 t, 2 t + 1); TW: a tile's columns; SL: the
  // slices of 16 rows, each an MMA's first operand
  constexpr int GROUPS = F::kValues / 32, BPW = 8 / GROUPS, SUB = F::kSub, E = COLS ? 4 : R / 4, TW = COLS ? 16 : 8;
  constexpr int SL = R > 16 ? R / 16 : 1;
  // Spans of the warp's weights in registers, loads one span ahead.  Three (two ahead) where a span is one block of 256
  // values lost on the RTX 5090: alone some layers' launches were faster (IQ4_XS, IQ3_S), others slower (Q5_K, Q6_K),
  // but rounds were faster with two for every type (tree_bench, 16 rows: UD-IQ3_XXS 15.84 -> 15.23 ms, UD-Q4_K_XL
  // 18.63 -> 17.81).
  constexpr int SLOTS = SLOTS_P;
  using Lay = SplitLayout<F, R, BIG>;
  constexpr bool MINS = Lay::MINS;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int inputs = runs_inputs(runs), tiles = runs_tiles(runs, N, TW);
  const Lay lay(K, (stage_flags & 1) != 0, (stage_flags & 2) != 0, inputs);
  int8_t* srows = reinterpret_cast<int8_t*>(smem_raw + lay.rows_at);
  float* sd = reinterpret_cast<float*>(smem_raw + lay.d_at);
  float* ss = reinterpret_cast<float*>(smem_raw + lay.s_at);
  Q8EmptyLocal empty_local{};
  auto& local =
      SmemLocalBind<typename SplitTables<F, BIG>::type, SplitTables<F, BIG>::kUses>::get(smem_raw, lay.local_at, empty_local);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int q = blockIdx.x % kSplitSets, m = blockIdx.x / kSplitSets, M = gridDim.x / kSplitSets;
  const int units = K / 32, spans = lay.spans, blocks = K / F::kValues;
  // The warp's tiles: first, first + stride, ...; its items: (tile, span) in that order.
  const int first = m * NW + warp, stride = M * NW;
  const int my_tiles = first < tiles ? (tiles - first + stride - 1) / stride : 0, items = my_tiles * spans;
  constexpr int NC = COLS ? 2 : 1;  // the columns a lane decodes: g (and g + 8)
  typename F::Raw raw[SLOTS][NC][BPW];
  float rs[SLOTS][NC][BPW][2];
  // A group's runs: that of the tile last loaded and that of the tile being computed (a warp's tiles go up).
  int run_l = 0, run_c = 0;
  // Item (ti, j): the warp's tile ti, span j.
  auto load = [&](int ti, int j, typename F::Raw (*r)[BPW], float (*s)[BPW][2]) {
    const uint8_t* Wt = W;  // the tile's run: its weights, its columns and the tile's first of them
    const uint16_t* Dt = D;
    int Nt = N, col0 = (first + ti * stride) * TW;
    if constexpr (GROUP) {
      const int tile = first + ti * stride;
      while (run_l + 1 < runs.n && tile >= runs.run[run_l + 1].turn0) ++run_l;
      Wt = runs.run[run_l].W, Dt = runs.run[run_l].D, Nt = runs.run[run_l].N;
      col0 = (tile - runs.run[run_l].turn0) * TW;
    }
#pragma unroll
    for (int h = 0; h < NC; ++h) {
      const int n = min(col0 + 8 * h + g, Nt - 1);
      const uint8_t* wn = Wt + size_t(n) * blocks * F::kStride;
      const uint16_t* dn = Dt + size_t(n) * blocks * F::kScales;
#pragma unroll
      for (int bi = 0; bi < BPW; ++bi) {
        const int b0 = (32 * j + 8 * q) / GROUPS + bi, b = b0 < blocks ? b0 : blocks - 1;
        r[h][bi] = block_load<F>(wn, dn, size_t(b), t);
        s[h][bi][0] = block_scale<F>(wn, dn, size_t(b), 0);
        s[h][bi][1] = F::kScales > 1 ? block_scale<F>(wn, dn, size_t(b), 1) : 0.f;
      }
    }
  };
  // The weights do not depend on the kernel before: the first ones on their way before the wait (a group asked
  // ahead: after it, GroupRuns::early).
  bool early = true;
  if constexpr (GROUP) early = runs.early != 0;
  if (early) {
#pragma unroll
    for (int k = 0; k + 1 < SLOTS; ++k)
      if (k < items) load(k / spans, k % spans, raw[k], rs[k]);
  }
  SplitTables<F, BIG>::fill(T, local);
  pdl_wait();  // the rows come from the kernel before
  pdl_trigger();
  if (!early) {
#pragma unroll
    for (int k = 0; k + 1 < SLOTS; ++k)
      if (k < items) load(k / spans, k % spans, raw[k], rs[k]);
  }
  // The set's rows, once: span j's groups 8 q .. 8 q + 7 (their first halves, then their second, as k_stage_q8_round
  // lays a span out: round_q8_at); absent rows and groups past K: zeros (their sums are never written).  A group's:
  // every input's (held row r: row r % R of input r / R, the staged row (r / R) rows + r % R).
  for (int i = tid; i < inputs * R * spans * 16; i += 32 * NW) {
    const int r = i / (spans * 16), rest = i - r * spans * 16, j = rest >> 4, c = rest & 15, s = c & 7;
    const int n_s = min(32, units - 32 * j), u = 8 * q + s;
    const int at = 32 * j * 32 + (c < 8 ? 16 * u : 16 * n_s + 16 * u);
    int row = r, from = r;  // the row within its input; the staged row
    if constexpr (GROUP) row = r % R, from = (r / R) * rows + row;
    const bool in = row < rows && u < n_s;
    cp_async16(srows + size_t(r) * lay.row_stride + j * 256 + 32 * s + (c < 8 ? 0 : 16),
               A + size_t(in ? from : 0) * K + (in ? at : 0), in);
  }
  if (lay.stage_d || (MINS && lay.stage_s)) {
    for (int i = tid; i < inputs * R * spans * 8; i += 32 * NW) {
      const int r = i / (spans * 8), rest = i - r * spans * 8, j = rest >> 3, s = rest & 7;
      const int u = 32 * j + 8 * q + s;
      int row = r, from = r;
      if constexpr (GROUP) row = r % R, from = (r / R) * rows + row;
      const bool in = row < rows && u < units;
      if (lay.stage_d) cp_async4(sd + r * lay.d_stride + rest, dA + (in ? size_t(from) * units + u : 0), in);
      if constexpr (MINS) {
        if (lay.stage_s) {
          float2 v = make_float2(0.f, 0.f);
          if (in) v = *reinterpret_cast<const float2*>(sA + (size_t(from) * units + u) * 2);
          if constexpr (Lay::SUMS == 2) {
            *reinterpret_cast<float2*>(ss + r * lay.s_stride + 2 * rest) = v;
          } else {
            ss[r * lay.s_stride + rest] = v.x + v.y;
          }
        }
      }
    }
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  float acc[8][E];
  // A group's rows held, of every input: srows, sd and ss go on to the input's of the tile being computed, and
  // gd and gs to its scales and sums where they lie (for those that the block does not hold: SplitLayout::fit).
  int8_t* const held_rows = srows;
  float *const held_d = sd, *const held_s = ss;
  [[maybe_unused]] const float *gd = dA, *gs = sA;
  // Span j of the warp's tile: its 8 streams, its weights in r, sc (COLS: columns g and g + 8).
  auto compute = [&](int j, const typename F::Raw (*r)[BPW], const float (*sc)[BPW][2]) {
#pragma unroll
    for (int bi = 0; bi < BPW; ++bi) {
      if ((32 * j + 8 * q) / GROUPS + bi >= blocks) continue;  // past K: the same for the whole warp
      typename F::Lane ln[NC];
#pragma unroll
      for (int h = 0; h < NC; ++h) ln[h] = F::share(r[h][bi], t, lane);
      float2 dpair[SL][2];  // the rows' scales of groups s and s + 1 (COLS: of rows 2 t and 2 t + 1)
#pragma unroll
      for (int G = 0; G < GROUPS; ++G) {
        const int s = bi * GROUPS + G, col = j * 8 + s;  // the warp's stream; the group among the set's
        uint32_t w[NC][2];
        float f[NC], mn[NC];
#pragma unroll
        for (int h = 0; h < NC; ++h) {
          F::codes(T, local, ln[h], G, w[h]);
          F::factors(ln[h], G, sc[h][bi][0], sc[h][bi][1], &f[h], &mn[h]);
        }
        if constexpr (COLS) {
          // A column's factors are the lane's own (SUB 16: lanes t < 2 decode a group's first 16 weights, t >= 2 its
          // last; the other half's factor from lane t ^ 2, which decodes the same column).
          float fc[2][2], mc[2][2];
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            if constexpr (SUB == 16) {
              const float of = __shfl_xor_sync(0xffffffffu, f[c], 2);
              fc[c][0] = t < 2 ? f[c] : of;
              fc[c][1] = t < 2 ? of : f[c];
              if constexpr (MINS) {
                const float om = __shfl_xor_sync(0xffffffffu, mn[c], 2);
                mc[c][0] = t < 2 ? mn[c] : om;
                mc[c][1] = t < 2 ? om : mn[c];
              }
            } else {
              fc[c][0] = f[c];
              if constexpr (MINS) mc[c][0] = mn[c];
            }
          }
          // Row g's values (the MMA's second operand); rows 2 t and 2 t + 1's scales and sums (its sums' rows).
          const int u = 32 * j + 8 * q + s;
          const uint2 x0 =
              *reinterpret_cast<const uint2*>(srows + size_t(g) * lay.row_stride + j * 256 + 32 * s + 8 * t);
          if (lay.stage_d && (G & 1) == 0 && GROUPS > 1) {
            dpair[0][0] = *reinterpret_cast<const float2*>(sd + (2 * t) * lay.d_stride + col);
            dpair[0][1] = *reinterpret_cast<const float2*>(sd + (2 * t + 1) * lay.d_stride + col);
          }
          float dr[2];
          float2 sr[2] = {make_float2(0.f, 0.f), make_float2(0.f, 0.f)};
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const int rk = 2 * t + k;
            dr[k] = lay.stage_d
                        ? (GROUPS > 1 ? ((G & 1) ? dpair[0][k].y : dpair[0][k].x) : sd[rk * lay.d_stride + col])
                        : (rk < rows ? gd[size_t(rk) * units + u] : 0.f);
            if constexpr (MINS) {
              if (lay.stage_s) {
                if constexpr (Lay::SUMS == 2)
                  sr[k] = *reinterpret_cast<const float2*>(ss + rk * lay.s_stride + 2 * col);
                else
                  sr[k].x = ss[rk * lay.s_stride + col];
              } else if (rk < rows) {
                const float2 sv = *reinterpret_cast<const float2*>(gs + (size_t(rk) * units + u) * 2);
                if constexpr (Lay::SUMS == 2) sr[k] = sv;
                else sr[k].x = sv.x + sv.y;
              }
            }
          }
          const uint32_t b[2] = {x0.x, x0.y};
          int c0[4], c1[4];
          if constexpr (SUB == 32) {
            const uint32_t a[4] = {w[0][0], w[1][0], w[0][1], w[1][1]};
            mma_s8_k32_sums(c0, a, b);
          } else {  // the first 16 weights are lanes 0, 1's, the last 16 lanes 2, 3's
            const bool lo = t < 2;
            const uint32_t a_lo[4] = {lo ? w[0][0] : 0u, lo ? w[1][0] : 0u, lo ? w[0][1] : 0u, lo ? w[1][1] : 0u};
            const uint32_t a_hi[4] = {lo ? 0u : w[0][0], lo ? 0u : w[1][0], lo ? 0u : w[0][1], lo ? 0u : w[1][1]};
            mma_s8_k32_sums(c0, a_lo, b);
            mma_s8_k32_sums(c1, a_hi, b);
          }
#pragma unroll
          for (int e = 0; e < E; ++e) {
            const int c = e >> 1, k = e & 1;  // column g (+ 8 c), row 2 t + k
            float& v = acc[s][e];
            v = fmaf(mma_sum_float(c0[e]), dr[k] * fc[c][0], v);
            if constexpr (MINS) {
              v = fmaf(sr[k].x, mc[c][0], v);  // SUB 32: the two sums as the other kernels add them
            }
            if constexpr (SUB == 16) {
              v = fmaf(mma_sum_float(c1[e]), dr[k] * fc[c][1], v);
              if constexpr (MINS) v = fmaf(sr[k].y, mc[c][1], v);
            }
          }
        } else {
          float fc[2][2], mc[2][2];
#pragma unroll
          for (int h = 0; h < 32 / SUB; ++h) {
            const int o = SUB == 16 ? 2 * h : 0;
            fc[0][h] = __shfl_sync(0xffffffffu, f[0], 8 * t + o);
            fc[1][h] = __shfl_sync(0xffffffffu, f[0], 8 * t + 4 + o);
            if constexpr (MINS) {
              mc[0][h] = __shfl_sync(0xffffffffu, mn[0], 8 * t + o);
              mc[1][h] = __shfl_sync(0xffffffffu, mn[0], 8 * t + 4 + o);
            }
          }
          const int u = 32 * j + 8 * q + s;
#pragma unroll
          for (int sl = 0; sl < SL; ++sl) {  // the slice's rows g0 and g0 + 8
            const int g0 = 16 * sl + g;
            const int8_t* row0 = srows + size_t(g0) * lay.row_stride + j * 256 + 32 * s + 8 * t;
            const uint2 x0 = *reinterpret_cast<const uint2*>(row0);
            uint2 x8 = make_uint2(0u, 0u);
            // The rows' scales of groups s and s + 1 in one load, at the even one.
            if (lay.stage_d && (G & 1) == 0 && GROUPS > 1) {
              dpair[sl][0] = *reinterpret_cast<const float2*>(sd + g0 * lay.d_stride + col);
              if constexpr (R >= 16)
                dpair[sl][1] = *reinterpret_cast<const float2*>(sd + (g0 + 8) * lay.d_stride + col);
            }
            float dr[2] = {
                lay.stage_d ? (GROUPS > 1 ? ((G & 1) ? dpair[sl][0].y : dpair[sl][0].x) : sd[g0 * lay.d_stride + col])
                            : (g0 < rows ? gd[size_t(g0) * units + u] : 0.f),
                0.f};
            float2 sr[2] = {make_float2(0.f, 0.f), make_float2(0.f, 0.f)};
            if constexpr (MINS) {
              if (lay.stage_s) {
                if constexpr (Lay::SUMS == 2)
                  sr[0] = *reinterpret_cast<const float2*>(ss + g0 * lay.s_stride + 2 * col);
                else
                  sr[0].x = ss[g0 * lay.s_stride + col];
              } else if (g0 < rows) {
                const float2 sv = *reinterpret_cast<const float2*>(gs + (size_t(g0) * units + u) * 2);
                if constexpr (Lay::SUMS == 2) sr[0] = sv;
                else sr[0].x = sv.x + sv.y;
              }
            }
            if constexpr (R >= 16) {
              x8 = *reinterpret_cast<const uint2*>(row0 + 8 * lay.row_stride);
              dr[1] = lay.stage_d
                          ? (GROUPS > 1 ? ((G & 1) ? dpair[sl][1].y : dpair[sl][1].x)
                                        : sd[(g0 + 8) * lay.d_stride + col])
                          : (g0 + 8 < rows ? gd[size_t(g0 + 8) * units + u] : 0.f);
              if constexpr (MINS) {
                if (lay.stage_s) {
                  if constexpr (Lay::SUMS == 2)
                    sr[1] = *reinterpret_cast<const float2*>(ss + (g0 + 8) * lay.s_stride + 2 * col);
                  else
                    sr[1].x = ss[(g0 + 8) * lay.s_stride + col];
                } else if (g0 + 8 < rows) {
                  const float2 sv = *reinterpret_cast<const float2*>(gs + (size_t(g0 + 8) * units + u) * 2);
                  if constexpr (Lay::SUMS == 2) sr[1] = sv;
                  else sr[1].x = sv.x + sv.y;
                }
              }
            }
            const uint32_t a[4] = {x0.x, x8.x, x0.y, x8.y};
            int c0[4], c1[4];
            if constexpr (SUB == 32) {
              mma_s8_k32_sums(c0, a, w[0]);
            } else {  // the first 16 weights are lanes 0, 1's, the last 16 lanes 2, 3's
              const uint32_t lo[2] = {t < 2 ? w[0][0] : 0u, t < 2 ? w[0][1] : 0u};
              const uint32_t hi[2] = {t < 2 ? 0u : w[0][0], t < 2 ? 0u : w[0][1]};
              mma_s8_k32_sums(c0, a, lo);
              mma_s8_k32_sums(c1, a, hi);
            }
#pragma unroll
            for (int e = 0; e < E / SL; ++e) {
              const int h = e >> 1, c = e & 1;  // row g0 (+ 8 h), column 2 t + c
              float& v = acc[s][(E / SL) * sl + e];
              v = fmaf(mma_sum_float(c0[e]), dr[h] * fc[c][0], v);
              if constexpr (MINS) {
                v = fmaf(sr[h].x, mc[c][0], v);  // SUB 32: the two sums as the other kernels add them
              }
              if constexpr (SUB == 16) {
                v = fmaf(mma_sum_float(c1[e]), dr[h] * fc[c][1], v);
                if constexpr (MINS) v = fmaf(sr[h].y, mc[c][1], v);
              }
            }
          }
        }
      }
    }
  };
  // The tile's end: the warp's streams added up (xor 1, 2, 4) into the scratch; the last set's warp adds the sets.
  // A lane's sums go there four at a time (two where it has two), the lanes' fours side by side: one store of the
  // warp is whole lines of the scratch, and so is one load of the warp that adds the sets (a sum a store would touch
  // every line of the warp's sums once for each of a lane's sums).
  auto finish = [&](int tile) {
    constexpr int V = E >= 4 ? 4 : E, NV = E / V;  // the sums a store takes; a lane's stores
    using Vec = std::conditional_t<V == 4, float4, float2>;
    auto pack = [](const float* v) {
      if constexpr (V == 4) return make_float4(v[0], v[1], v[2], v[3]);
      else return make_float2(v[0], v[1]);
    };
    float p[E];
#pragma unroll
    for (int e = 0; e < E; ++e)
      p[e] = ((acc[0][e] + acc[1][e]) + (acc[2][e] + acc[3][e])) + ((acc[4][e] + acc[5][e]) + (acc[6][e] + acc[7][e]));
    Vec* slot = reinterpret_cast<Vec*>(parts) + size_t(tile) * kSplitSets * NV * 32;
#pragma unroll
    for (int c = 0; c < NV; ++c) slot[(q * NV + c) * 32 + lane] = pack(p + V * c);
    __threadfence();
    __syncwarp();
    int arrived = 0;
    if (lane == 0) arrived = atomicAdd(count + tile, 1);
    arrived = __shfl_sync(0xffffffffu, arrived, 0);
    if (arrived != kSplitSets - 1) return;
    __threadfence();
    float set[kSplitSets][E];
#pragma unroll
    for (int o = 0; o < kSplitSets; ++o)
#pragma unroll
      for (int c = 0; c < NV; ++c) {
        Vec v = pack(p + V * c);
        if (o != q) v = __ldcg(slot + (o * NV + c) * 32 + lane);
        set[o][V * c] = v.x, set[o][V * c + 1] = v.y;
        if constexpr (V == 4) set[o][V * c + 2] = v.z, set[o][V * c + 3] = v.w;
      }
    float* yt = y;  // the tile's run: its rows, its columns and the tile's first of them
    int ldt = ldy, Nt = N, col0 = tile * TW;
    if constexpr (GROUP) {
      yt = runs.run[run_c].y, ldt = runs.run[run_c].ldy, Nt = runs.run[run_c].N;
      col0 = (tile - runs.run[run_c].turn0) * TW;
    }
    if constexpr (COLS) {
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const float v = (set[0][e] + set[1][e]) + (set[2][e] + set[3][e]);
        const int r = 2 * t + (e & 1), col = col0 + g + 8 * (e >> 1);
        if (r < rows && col < Nt) {
          float* dst = yt + size_t(r) * ldt + col;
          *dst = accumulate ? *dst + v : v;
        }
      }
    } else {
      // A lane's two columns of a row (2 t and 2 t + 1) in one store where the rows lie on 8 bytes.
      const bool pairs = !accumulate && (reinterpret_cast<uintptr_t>(yt) & 7) == 0 && (ldt & 1) == 0;
#pragma unroll
      for (int e = 0; e < E; e += 2) {
        const float v0 = (set[0][e] + set[1][e]) + (set[2][e] + set[3][e]);
        const float v1 = (set[0][e + 1] + set[1][e + 1]) + (set[2][e + 1] + set[3][e + 1]);
        // (a slice's sums: rows g and g + 8 of its 16)
        const int r = 16 * (e / (E / SL)) + g + 8 * ((e % (E / SL)) >> 1), col = col0 + 2 * t;
        if (r < rows && col < Nt) {
          float* dst = yt + size_t(r) * ldt + col;
          if (pairs && col + 1 < Nt) {
            *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
          } else {
            dst[0] = accumulate ? dst[0] + v0 : v0;
            if (col + 1 < Nt) dst[1] = accumulate ? dst[1] + v1 : v1;
          }
        }
      }
    }
    if (lane == 0) count[tile] = 0;
  };
  static_assert(kSplitSets == 4, "the sets' tree above is for four");
  // The item's tile and span, and the loaded item's, as running counters: an item's two divisions by spans took
  // 2 to 5% of the rounds of 16 rows of the IQ types.
  int ti = 0, j = 0, tl = (SLOTS - 1) / spans, jl = (SLOTS - 1) % spans;
#pragma unroll 1
  for (int i0 = 0; i0 < items; i0 += SLOTS) {
#pragma unroll
    for (int k = 0; k < SLOTS; ++k) {
      const int i = i0 + k;
      if (i >= items) break;
      if (j == 0) {
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
          for (int e = 0; e < E; ++e) acc[s][e] = 0.f;
        if constexpr (GROUP) {  // the tile's run, and its input's rows among those held
          const int tile = first + ti * stride;
          while (run_c + 1 < runs.n && tile >= runs.run[run_c + 1].turn0) ++run_c;
          const size_t at = size_t(runs.run[run_c].input) * R;
          srows = held_rows + at * lay.row_stride, sd = held_d + at * lay.d_stride, ss = held_s + at * lay.s_stride;
          const size_t in = size_t(runs.run[run_c].input) * rows;  // the input's first row among the staged ones
          gd = dA + in * units, gs = sA + in * units * 2;
        }
      }
      if (i + SLOTS - 1 < items) load(tl, jl, raw[(k + SLOTS - 1) % SLOTS], rs[(k + SLOTS - 1) % SLOTS]);
      if (++jl == spans) jl = 0, ++tl;
      compute(j, raw[k], rs[k]);
      if (j == spans - 1) finish(first + ti * stride);
      if (++j == spans) j = 0, ++ti;
    }
  }
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  }
#endif
}

// ---- rounds on the tensor cores, the streams split among a block's warps ------------------------------------
// The same sums once more, with no shared memory until a tile's end.  A block of threads takes a tile of 16 columns
// at a time (the blocks stay and take the tiles in turn) and its 32 / Q warps Q streams each: warp p the streams
// Q p .. Q p + Q - 1, which are groups G0 .. G0 + Q - 1 of block q = Q p / 8 of every span (G0 = Q p % 8; blocks
// of 256).  The columns are the MMA's first operand as in
// k_round_blocks_cols (lane g, t: columns g and g + 8), the rows its second (8 a pack, two packs for 16 rows, row g a
// lane's), read where k_stage_q8_round left them (two 4-byte loads a row and group: the first-level cache holds the
// rows for the tile's warps).  A lane keeps its Q streams' sums of its outputs (columns g, g + 8 by rows 2 t, 2 t + 1
// of each pack): 16 floats with Q 4 and 16 rows, so many warps fit.  It adds them by the tree's first levels (xor 1,
// 2 with Q 4), the block's warps then by its last levels, in the warps' order, through shared memory.  A lane's
// bytes of a span are together in the type's payload (IQ4_XS lane-major: its codes 4 t .. 4 t + 3 of Q groups in one
// load), decoded in registers.  The same bits as k_round_blocks_q8: every sum is a stream's of the same groups in the
// same order, the same tree.  RTX 5070 Ti, IQ4_XS 12288 x 5120: 8 rows 45 us (the rules before: 59-69), 16 rows 54-65
// (85-95)

// iq4_codes is defined in gemm_blocks_types.cuh (shared by FIQ4_NL and WarpsType<FIQ4_XS>).

// A type's decoding for k_round_blocks_warps (kTakes false: the kernel does not take it; kernel 5 runs the split
// kernel instead).  Raw<Q>: what a lane loads of a block for groups G0 .. G0 + Q - 1 of its column (load); codes:
// group G0 + i's two words of the column, w[0] for the MMA's k slots 4 t .. 4 t + 3, w[1] for 16 + 4 t .. 16 + 4 t + 3;
// factors: the group's f and m (two of each for sub-groups of 16), as the type's factors give them.  kRows8t: which
// values of a group a lane's slots hold, so which of a row's the kernel loads for them: values 8 t .. 8 t + 7 (the
// other tensor-core kernels' order, one 8-byte load from k_stage_q8_round's layout), or 4 t .. 4 t + 3 and
// 16 + 4 t .. 16 + 4 t + 3 (IQ4_XS: a code byte holds values j and j + 16; two 4-byte loads).
template <class F>
struct WarpsType {
  static constexpr bool kTakes = false;
  static constexpr bool kUsesLocal = false;
};
template <>
struct WarpsType<FIQ4_XS> {
  static constexpr bool kTakes = true, kRows8t = false, kUsesLocal = false;
  template <int Q>
  struct Raw {
    uint32_t q[Q];
    uint2 head;
  };
  template <int Q>
  static __device__ __forceinline__ Raw<Q> load(const uint8_t* W, const uint16_t* D, size_t at, int G0, int t) {
    Raw<Q> r;
    const uint8_t* p = W + at * FIQ4_XS::kStride + 32 * t + 4 * G0;  // lane-major: one load
    if constexpr (Q == 8) {
      put(r.q, ld128(p));
      put(r.q + 4, ld128(p + 16));
    } else if constexpr (Q == 4) {
      put(r.q, ld128(p));
    } else {
      static_assert(Q == 2, "IQ4_XS: 2, 4 or 8 streams a warp");
      put(r.q, ld64(p));
    }
    r.head = *reinterpret_cast<const uint2*>(D + at * FIQ4_XS::kScales);
    return r;
  }
  template <int Q, class L>
  static __device__ __forceinline__ void codes(const Tables& T, const L&, const Raw<Q>& r, int i, int, uint32_t* w) {
    iq4_codes(r.q[i], T.iq4_s8, &w[0], &w[1]);
  }
  template <int Q>
  static __device__ __forceinline__ void factors(const Raw<Q>& r, int, int G, float* f, float* m) {  // FIQ4_XS's
    const uint32_t s6 = ((byte_of(r.head.y, G >> 1) >> (4 * (G & 1))) & 15u) | ((r.head.x >> (16 + 2 * G)) & 3u) << 4;
    f[0] = half_of(r.head.x & 0xFFFFu) * float(int(s6) - 32), m[0] = 0.f;
  }
};
// Q4_K and Q5_K (FIVE: the fifth code bits): the nibbles of the group pair c (low: group 2 c) at QS + 32 c, a lane's
// 8 bytes of each pair it needs; Q5_K's fifth bits (bit G of byte j: value j of group G) at 16, a lane's 8 bytes; the
// block's first 16 bytes: d, dmin and the packed scales and minimums.
template <class F, bool FIVE, int QS>
struct WarpsTypeK4 {
  static constexpr bool kTakes = true, kRows8t = true, kUsesLocal = false;
  template <int Q>
  struct Raw {
    uint32_t q[Q], high[2], groups[Q / 2];
    float d0, d1;
  };
  template <int Q>
  static __device__ __forceinline__ Raw<Q> load(const uint8_t* W, const uint16_t*, size_t at, int G0, int t) {
    static_assert(Q % 4 == 0, "the K types: whole halves of a block a warp");
    static_assert(kScalesInBlock<F> && F::kS0 == 0 && F::kS1 == 2, "d and dmin lead the block");
    Raw<Q> r;
    const uint8_t* p = W + at * F::kStride;
    uint32_t head[4];
    put(head, ld128(p));
#pragma unroll
    for (int k = 0; k < Q / 2; ++k) {
      const int c = G0 / 2 + k;
      put(r.q + 2 * k, ld64(p + QS + 32 * c + 8 * t));
      r.groups[k] = k_groups(head, c);
    }
    if constexpr (FIVE) put(r.high, ld64(p + 16 + 8 * t));
    else r.high[0] = r.high[1] = 0u;
    r.d0 = half_of(head[0] & 0xFFFFu), r.d1 = half_of(head[0] >> 16);
    return r;
  }
  template <int Q, class L>
  static __device__ __forceinline__ void codes(const Tables&, const L&, const Raw<Q>& r, int i, int G, uint32_t* w) {  // F's
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      w[k] = (r.q[2 * (i >> 1) + k] >> (4 * (G & 1))) & 0x0F0F0F0Fu;
      if constexpr (FIVE) w[k] |= ((r.high[k] >> G) & 0x01010101u) << 4;
    }
  }
  template <int Q>
  static __device__ __forceinline__ void factors(const Raw<Q>& r, int i, int G, float* f, float* m) {  // F's
    const uint32_t g = r.groups[i >> 1];
    f[0] = r.d0 * float(byte_of(g, G & 1)), m[0] = -r.d1 * float(byte_of(g, 2 + (G & 1)));
  }
};
template <>
struct WarpsType<FQ4_K> : WarpsTypeK4<FQ4_K, false, 16> {};
template <>
struct WarpsType<FQ5_K> : WarpsTypeK4<FQ5_K, true, 48> {};
// Q6_K: the groups of a half block h (4 of them: Q 4) take its low nibbles' rows 2 h and 2 h + 1 (groups c and c + 2
// in one byte, groups c & 1 in the two rows; pair-major: a lane's 8 bytes of each in one load), its high bits at
// 128 + 32 h (two a group), the signed scales of their 8 sub-groups of 16 at 192 + 8 h; d in the scales plane.
template <>
struct WarpsType<FQ6_K> {
  static constexpr bool kTakes = true, kRows8t = true, kUsesLocal = false;
  template <int Q>
  struct Raw {
    uint32_t low[4], high[2], scales[2];
    float d0;
  };
  template <int Q>
  static __device__ __forceinline__ Raw<Q> load(const uint8_t* W, const uint16_t* D, size_t at, int G0, int t) {
    static_assert(Q == 4, "Q6_K: a half block a warp");
    Raw<Q> r;
    const uint8_t* p = W + at * FQ6_K::kStride;
    const int h = G0 >> 2;
    put(r.low, ld128(p + 64 * h + 16 * t));
    put(r.high, ld64(p + 128 + 32 * h + 8 * t));
    put(r.scales, ld64(p + 192 + 8 * h));
    r.d0 = scale_at(D, at * FQ6_K::kScales);
    return r;
  }
  template <int Q, class L>
  static __device__ __forceinline__ void codes(const Tables&, const L&, const Raw<Q>& r, int, int G, uint32_t* w) {  // FQ6_K's
    const int c = G & 3;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const uint32_t x = (r.low[2 * (c & 1) + k] >> (4 * (c >> 1))) & 0x0F0F0F0Fu;
      w[k] = __vsub4(x | ((r.high[k] >> (2 * c)) & 0x03030303u) << 4, 0x20202020u);
    }
  }
  template <int Q>
  static __device__ __forceinline__ void factors(const Raw<Q>& r, int i, int, float* f, float* m) {  // FQ6_K's
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int s = 2 * i + k;  // of the half block's
      f[k] = r.d0 * float(int(int8_t(byte_of(r.scales[s >> 2], s & 3)))), m[k] = 0.f;
    }
  }
};
// IQ2_S: quad-cooperative coalesced loads of row and sign words per half-block (Q = 4) or full block (Q = 8),
// decoded with Q8Local's 4 KB rows table and register iq2_sign_sel (0 row SMEM).
template <>
struct WarpsType<FIQ2_S> {
  static constexpr bool kTakes = true, kRows8t = true, kUsesLocal = true;
  template <int Q>
  struct Raw {
    uint32_t rows[Q / 4], signs[Q / 4], qh[Q / 4], scales[Q / 4];
    float d0;
  };
  template <int Q>
  static __device__ __forceinline__ Raw<Q> load(const uint8_t* W, const uint16_t* D, size_t at, int G0, int t) {
    static_assert(Q == 4 || Q == 8, "IQ2_S: 4 or 8 streams a warp");
    Raw<Q> r;
    const uint8_t* p = W + at * FIQ2_S::kStride;
    if constexpr (Q == 4) {
      r.rows[0] = ld32(p + 4 * G0 + 4 * t);
      r.signs[0] = ld32(p + 32 + 4 * G0 + 4 * t);
      r.qh[0] = ld32(p + 64 + G0);
      r.scales[0] = ld32(p + 72 + G0);
    } else {
      r.rows[0] = ld32(p + 4 * t);
      r.rows[1] = ld32(p + 16 + 4 * t);
      r.signs[0] = ld32(p + 32 + 4 * t);
      r.signs[1] = ld32(p + 48 + 4 * t);
      const uint4 tail = ld128(p + 64);
      r.qh[0] = tail.x, r.qh[1] = tail.y, r.scales[0] = tail.z, r.scales[1] = tail.w;
    }
    r.d0 = 0.125f * scale_at(D, at * FIQ2_S::kScales);
    return r;
  }
  template <int Q>
  static __device__ __forceinline__ void codes(const Tables& T, const typename FIQ2_S::Q8Local& L, const Raw<Q>& r,
                                               int i, int, uint32_t* w) {
    const int lane = threadIdx.x & 31, t = lane & 3, src = (lane & ~3) | (i & 3);
    const uint32_t rw = __shfl_sync(0xffffffffu, r.rows[i >> 2], src);
    const uint32_t sw = __shfl_sync(0xffffffffu, r.signs[i >> 2], src);
    const uint32_t row = ((rw >> (8 * t)) & 255u) | ((byte_of(r.qh[i >> 2], i & 3) >> (2 * t)) & 3u) << 8;
    const uint32_t sel = L.rows[row] | iq2_sign_sel(sw >> (8 * t));
    w[0] = pick(T.iq2_s8[2][0], T.iq2_s8[2][1], sel);
    w[1] = pick(T.iq2_s8[2][0], T.iq2_s8[2][1], sel >> 16);
  }
  template <int Q>
  static __device__ __forceinline__ void factors(const Raw<Q>& r, int i, int, float* f, float* m) {
    const uint32_t sc = byte_of(r.scales[i >> 2], i & 3);
    f[0] = r.d0 * float(2 * (sc & 15u) + 1), m[0] = 0.f;
    f[1] = r.d0 * float(2 * (sc >> 4) + 1), m[1] = 0.f;
  }
};
// IQ2_XS: quad-cooperative 64-bit loads per group (8-byte-aligned payload, 2.5 KB Q8Local, 0 row SMEM).
template <>
struct WarpsType<FIQ2_XS> {
  static constexpr bool kTakes = true, kRows8t = true, kUsesLocal = true;
  template <int Q>
  struct Raw {
    uint32_t q[Q / 2], scales[Q / 4];
    float d0;
  };
  template <int Q>
  static __device__ __forceinline__ Raw<Q> load(const uint8_t* W, const uint16_t* D, size_t at, int G0, int t) {
    static_assert(Q == 4 || Q == 8, "IQ2_XS: 4 or 8 streams a warp");
    Raw<Q> r;
    const uint8_t* p = W + at * FIQ2_XS::kStride;
    if constexpr (Q == 4) {
      put(r.q, ld64(p + 8 * G0 + 8 * t));
      r.scales[0] = ld32(p + 64 + G0);
    } else {
      put(r.q, ld64(p + 8 * t));
      put(r.q + 2, ld64(p + 32 + 8 * t));
      put(r.scales, ld64(p + 64));
    }
    r.d0 = 0.125f * scale_at(D, at * FIQ2_XS::kScales);
    return r;
  }
  template <int Q>
  static __device__ __forceinline__ void codes(const Tables& T, const typename FIQ2_XS::Q8Local& L, const Raw<Q>& r,
                                               int i, int, uint32_t* w) {
    const int lane = threadIdx.x & 31, t = lane & 3, src = (lane & ~3) | (i & 3);
    const uint32_t q0 = __shfl_sync(0xffffffffu, r.q[2 * (i >> 2)], src);
    const uint32_t q1 = __shfl_sync(0xffffffffu, r.q[2 * (i >> 2) + 1], src);
    const uint32_t v = (((t & 2) ? q1 : q0) >> (16 * (t & 1))) & 0xFFFFu;
    const uint32_t sel = L.rows[v & 511u] | L.signs[v >> 9];
    w[0] = pick(T.iq2_s8[1][0], T.iq2_s8[1][1], sel);
    w[1] = pick(T.iq2_s8[1][0], T.iq2_s8[1][1], sel >> 16);
  }
  template <int Q>
  static __device__ __forceinline__ void factors(const Raw<Q>& r, int i, int, float* f, float* m) {
    const uint32_t sc = byte_of(r.scales[i >> 2], i & 3);
    f[0] = r.d0 * float(2 * (sc & 15u) + 1), m[0] = 0.f;
    f[1] = r.d0 * float(2 * (sc >> 4) + 1), m[1] = 0.f;
  }
};
// IQ3_XXS: quad-cooperative row loads + 128-bit aux broadcast, decoded with 1 KB UnitLocal + negate_bits4.
template <>
struct WarpsType<FIQ3_XXS> {
  static constexpr bool kTakes = true, kRows8t = true, kUsesLocal = true;
  template <int Q>
  struct Raw {
    uint32_t rows[Q / 2], aux[Q];
    float d0;
  };
  template <int Q>
  static __device__ __forceinline__ Raw<Q> load(const uint8_t* W, const uint16_t* D, size_t at, int G0, int t) {
    static_assert(Q == 4 || Q == 8, "IQ3_XXS: 4 or 8 streams a warp");
    Raw<Q> r;
    const uint8_t* p = W + at * FIQ3_XXS::kStride;
    if constexpr (Q == 4) {
      put(r.rows, ld64(p + 8 * G0 + 8 * t));
      put(r.aux, ld128(p + 64 + 4 * G0));
    } else {
      put(r.rows, ld64(p + 8 * t));
      put(r.rows + 2, ld64(p + 32 + 8 * t));
      put(r.aux, ld128(p + 64));
      put(r.aux + 4, ld128(p + 80));
    }
    r.d0 = 0.25f * scale_at(D, at * FIQ3_XXS::kScales);
    return r;
  }
  template <int Q>
  static __device__ __forceinline__ void codes(const Tables&, const typename FIQ3_XXS::Q8Local& L, const Raw<Q>& r,
                                               int i, int, uint32_t* w) {
    const int lane = threadIdx.x & 31, t = lane & 3, src = (lane & ~3) | (i & 3);
    const uint32_t r0 = __shfl_sync(0xffffffffu, r.rows[2 * (i >> 2)], src);
    const uint32_t r1 = __shfl_sync(0xffffffffu, r.rows[2 * (i >> 2) + 1], src);
    const uint32_t rb = ((t & 2) ? r1 : r0) >> (16 * (t & 1));
    const uint32_t code = (r.aux[i] >> (7 * t)) & 127u;
    const uint32_t signs = code | (__popc(code) & 1u) << 7;
    w[0] = negate_bits4(L.u32_rows[rb & 0xFFu], signs & 15u);
    w[1] = negate_bits4(L.u32_rows[(rb >> 8) & 0xFFu], signs >> 4);
  }
  template <int Q>
  static __device__ __forceinline__ void factors(const Raw<Q>& r, int i, int, float* f, float* m) {
    f[0] = r.d0 * float(2 * (r.aux[i] >> 28) + 1), m[0] = 0.f;
  }
};
// IQ3_S: quad-cooperative row and sign loads, decoded with 2 KB Q8Local u32_rows + negate_bits4 (0 row SMEM).
template <>
struct WarpsType<FIQ3_S> {
  static constexpr bool kTakes = true, kRows8t = true, kUsesLocal = true;
  template <int Q>
  struct Raw {
    uint32_t rows[Q / 2], signs[Q / 4], ninth[Q / 4], scales;
    float d0;
  };
  template <int Q>
  static __device__ __forceinline__ Raw<Q> load(const uint8_t* W, const uint16_t* D, size_t at, int G0, int t) {
    static_assert(Q == 4 || Q == 8, "IQ3_S: 4 or 8 streams a warp");
    Raw<Q> r;
    const uint8_t* p = W + at * FIQ3_S::kStride;
    if constexpr (Q == 4) {
      put(r.rows, ld64(p + 8 * G0 + 8 * t));
      r.signs[0] = ld32(p + 72 + 4 * G0 + 4 * t);
      r.ninth[0] = ld32(p + 64 + G0);
    } else {
      put(r.rows, ld64(p + 8 * t));
      put(r.rows + 2, ld64(p + 32 + 8 * t));
      r.signs[0] = ld32(p + 72 + 4 * t);
      r.signs[1] = ld32(p + 88 + 4 * t);
      put(r.ninth, ld64(p + 64));
    }
    r.scales = ld32(p + 104);
    r.d0 = scale_at(D, at * FIQ3_S::kScales);
    return r;
  }
  template <int Q>
  static __device__ __forceinline__ void codes(const Tables&, const typename FIQ3_S::Q8Local& L, const Raw<Q>& r, int i,
                                               int, uint32_t* w) {
    const int lane = threadIdx.x & 31, t = lane & 3, src = (lane & ~3) | (i & 3);
    const uint32_t r0 = __shfl_sync(0xffffffffu, r.rows[2 * (i >> 2)], src);
    const uint32_t r1 = __shfl_sync(0xffffffffu, r.rows[2 * (i >> 2) + 1], src);
    const uint32_t sw = __shfl_sync(0xffffffffu, r.signs[i >> 2], src);
    const uint32_t rb = ((t & 2) ? r1 : r0) >> (16 * (t & 1));
    const uint32_t ninth = byte_of(r.ninth[i >> 2], i & 3) >> (2 * t);
    const uint32_t sb = (sw >> (8 * t)) & 255u;
    w[0] = negate_bits4(L.u32_rows[(rb & 0xFFu) | (ninth & 1u) << 8], sb & 15u);
    w[1] = negate_bits4(L.u32_rows[((rb >> 8) & 0xFFu) | (ninth & 2u) << 7], sb >> 4);
  }
  template <int Q>
  static __device__ __forceinline__ void factors(const Raw<Q>& r, int, int G, float* f, float* m) {
    f[0] = r.d0 * float(2 * ((r.scales >> (4 * G)) & 15u) + 1), m[0] = 0.f;
  }
};

// The first levels of the streams' tree over a lane's Q neighbouring streams.
template <int Q>
__device__ __forceinline__ float streams_tree(const float* s) {
  if constexpr (Q == 1) return s[0];
  else if constexpr (Q == 2) return s[0] + s[1];
  else if constexpr (Q == 4) return (s[0] + s[1]) + (s[2] + s[3]);
  else return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

template <class F, int R, int Q, class Local>
__device__ __forceinline__ void round_blocks_warps_body(const Tables& T, Local& local, const int8_t* A, const float* dA,
                                                        const float* sA, const uint8_t* __restrict__ W,
                                                        const uint16_t* __restrict__ D, int N, int K,
                                                        float* __restrict__ y, int ldy, int rows, int accumulate) {
  using WT = WarpsType<F>;
  constexpr int PARTS = 32 / Q, PACKS = R / 8, E = 4 * PACKS, SUB = F::kSub;
  constexpr bool MINS = F::kFlatRun != 0;  // the types with a minimum
  // The other warps' trees of their streams for the first warp, a lane's outputs (lane-fastest: no bank shares).
  // As little as that: the shared memory a block takes is first-level cache the rows lose (RTX 5070 Ti, 16 rows of
  // 12288 x 5120: 19 KB a block, 108 us; 10 KB, 57 us).
  __shared__ float sums[PARTS - 1][E][32];
  const int lane = threadIdx.x & 31, part = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int q = Q * part / 8, G0 = Q * part % 8;
  const int units = K / 32, blocks = K / F::kValues, spans = (units + 31) / 32, tiles = (N + 15) / 16;
  // A column's first block (a column past N reads the last one's and writes nothing).
  auto col_at = [&](int tile, int h) { return size_t(min(tile * 16 + g + 8 * h, N - 1)) * blocks; };
  typename WT::template Raw<Q> w[2];
  // The first tile's first weights do not depend on the kernel before: on their way before the wait.
  if (blockIdx.x < tiles && q < blocks) {
#pragma unroll
    for (int h = 0; h < 2; ++h) w[h] = WT::template load<Q>(W, D, col_at(blockIdx.x, h) + q, G0, t);
  }
  if constexpr (WT::kUsesLocal) {
    Q8LocalOf<F>::fill(T, local);
    __syncthreads();
  }
  pdl_wait();  // the rows come from the kernel before
  pdl_trigger();
  // The blocks stay and take the tiles in turn (round_grid).
#pragma unroll 1
  for (int tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    float acc[Q][PACKS][4];
#pragma unroll
    for (int i = 0; i < Q; ++i)
#pragma unroll
      for (int P = 0; P < PACKS; ++P)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][P][e] = 0.f;
    const size_t at0 = col_at(tile, 0), at1 = col_at(tile, 1);
#pragma unroll 1
    for (int j = 0, b = q; j < spans && b < blocks; ++j, b += 4) {
      if (j > 0 || tile != int(blockIdx.x)) {
        w[0] = WT::template load<Q>(W, D, at0 + b, G0, t);
        w[1] = WT::template load<Q>(W, D, at1 + b, G0, t);
      }
      // Rows 2 t, 2 t + 1 of each pack: the scales of the span's Q groups and (a minimum) their sums as the other
      // kernels add them, in vector loads (a group's own loads: 5 a pack and group with a minimum, most of the time).
      float dq[PACKS][2][Q];
      float2 sq[PACKS][2][MINS ? Q : 1];
#pragma unroll
      for (int P = 0; P < PACKS; ++P)
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int r = 8 * P + 2 * t + k;
          const bool in = r < rows;
          const size_t at = size_t(in ? r : 0) * units + 8 * b + G0;
#pragma unroll
          for (int v = 0; v < Q / 4; ++v) {
            const float4 x = in ? reinterpret_cast<const float4*>(dA + at)[v] : make_float4(0.f, 0.f, 0.f, 0.f);
            dq[P][k][4 * v] = x.x, dq[P][k][4 * v + 1] = x.y, dq[P][k][4 * v + 2] = x.z, dq[P][k][4 * v + 3] = x.w;
          }
          if constexpr (MINS) {
#pragma unroll
            for (int v = 0; v < Q / 2; ++v) {
              const float4 x =
                  in ? reinterpret_cast<const float4*>(sA + 2 * at)[v] : make_float4(0.f, 0.f, 0.f, 0.f);
              sq[P][k][2 * v] = SUB == 16 ? make_float2(x.x, x.y) : make_float2(x.x + x.y, 0.f);
              sq[P][k][2 * v + 1] = SUB == 16 ? make_float2(x.z, x.w) : make_float2(x.z + x.w, 0.f);
            }
          } else {
            sq[P][k][0] = make_float2(0.f, 0.f);
          }
        }
#pragma unroll
      for (int i = 0; i < Q; ++i) {
        const int G = G0 + i, u = 8 * b + G;
        uint32_t w0[2], w1[2];  // columns g and g + 8
        WT::template codes<Q>(T, local, w[0], i, G, w0);
        WT::template codes<Q>(T, local, w[1], i, G, w1);
        const uint32_t a[4] = {w0[0], w1[0], w0[1], w1[1]};
        float f0[2], m0[2], f1[2], m1[2];
        WT::template factors<Q>(w[0], i, G, f0, m0);
        WT::template factors<Q>(w[1], i, G, f1, m1);
        // Sub-groups of 16: the MMA's slots that hold a group's first 16 values, and its last.
        uint32_t a_lo[4] = {a[0], a[1], a[2], a[3]}, a_hi[4] = {0u, 0u, 0u, 0u};
        if constexpr (SUB == 16) {
          const bool first = !WT::kRows8t || t < 2;  // values 8 t ..: lanes t < 2 the first 16; else slots 4 t ..
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const bool in_first = WT::kRows8t ? first : k < 2;
            a_lo[k] = in_first ? a[k] : 0u;
            a_hi[k] = in_first ? 0u : a[k];
          }
        }
        // A row's values for the lane's slots, where k_stage_q8_round left them.
        const int ra0 = WT::kRows8t ? round_q8_at(u, units, t >> 1) + 8 * (t & 1) : round_q8_at(u, units, 0) + 4 * t;
        const int ra1 = round_q8_at(u, units, 1) + 4 * t;
#pragma unroll
        for (int P = 0; P < PACKS; ++P) {
          const int rg = 8 * P + g;
          uint32_t b2[2] = {0u, 0u};
          if (rg < rows) {
            const int8_t* row = A + size_t(rg) * K;
            if constexpr (WT::kRows8t) {
              const uint2 v = *reinterpret_cast<const uint2*>(row + ra0);
              b2[0] = v.x, b2[1] = v.y;
            } else {
              b2[0] = *reinterpret_cast<const uint32_t*>(row + ra0);
              b2[1] = *reinterpret_cast<const uint32_t*>(row + ra1);
            }
          }
          const float dr[2] = {dq[P][0][i], dq[P][1][i]};
          const float2 sr[2] = {sq[P][0][MINS ? i : 0], sq[P][1][MINS ? i : 0]};
          int c0[4], c1[4];
          mma_s8_k32_sums(c0, a_lo, b2);
          if constexpr (SUB == 16) mma_s8_k32_sums(c1, a_hi, b2);
#pragma unroll
          for (int e = 0; e < 4; ++e) {  // column g (+ 8 (e >> 1)), row 2 t + (e & 1): the split kernel's steps
            const int k = e & 1;
            const bool g8 = e >> 1;
            float& v = acc[i][P][e];
            v = fmaf(mma_sum_float(c0[e]), dr[k] * (g8 ? f1[0] : f0[0]), v);
            if constexpr (MINS) v = fmaf(sr[k].x, g8 ? m1[0] : m0[0], v);
            if constexpr (SUB == 16) {
              v = fmaf(mma_sum_float(c1[e]), dr[k] * (g8 ? f1[1] : f0[1]), v);
              if constexpr (MINS) v = fmaf(sr[k].y, g8 ? m1[1] : m0[1], v);
            }
          }
        }
      }
    }
    float mine[E];  // the warp's streams by the tree's first levels
#pragma unroll
    for (int P = 0; P < PACKS; ++P)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float s4[Q];
#pragma unroll
        for (int i = 0; i < Q; ++i) s4[i] = acc[i][P][e];
        mine[4 * P + e] = streams_tree<Q>(s4);
      }
    if (part > 0)
#pragma unroll
      for (int e = 0; e < E; ++e) sums[part - 1][e][lane] = mine[e];
    __syncthreads();
    if (part == 0) {  // the parts by the tree's last levels, in the parts' order
#pragma unroll
      for (int e = 0; e < E; ++e) {
        float v[PARTS];
        v[0] = mine[e];
#pragma unroll
        for (int p = 1; p < PARTS; ++p) v[p] = sums[p - 1][e][lane];
#pragma unroll
        for (int width = PARTS; width > 1; width >>= 1)
#pragma unroll
          for (int p = 0; p < width / 2; ++p) v[p] = v[2 * p] + v[2 * p + 1];
        const int r = 8 * (e >> 2) + 2 * t + (e & 1), col = tile * 16 + g + 8 * ((e >> 1) & 1);
        if (r < rows && col < N) {
          float* dst = y + size_t(r) * ldy + col;
          *dst = accumulate ? *dst + v[0] : v[0];
        }
      }
    }
    __syncthreads();  // the sums read before the next tile's are written
  }
}

template <class F, int R, int Q>
__global__ void __launch_bounds__(32 * (32 / Q))
k_round_blocks_warps(Tables T, const int8_t* A, const float* dA, const float* sA, const uint8_t* __restrict__ W,
                     const uint16_t* __restrict__ D, int N, int K, float* __restrict__ y, int ldy, int rows,
                     int accumulate) {
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!round_tc_active<F, Q == 8 ? (R == 8 ? 10 : 11) : (R == 8 ? 6 : 7)>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  using WT = WarpsType<F>;
  static_assert(WT::kTakes && F::kValues == 256 && Q % 4 == 0, "k_round_blocks_warps: blocks of 256, 4 or 8 streams");
  if constexpr (!WT::kUsesLocal) {
    Q8EmptyLocal empty{};
    round_blocks_warps_body<F, R, Q>(T, empty, A, dA, sA, W, D, N, K, y, ldy, rows, accumulate);
  } else {
    __shared__ typename Q8LocalOf<F>::type local;
    round_blocks_warps_body<F, R, Q>(T, local, A, dA, sA, W, D, N, K, y, ldy, rows, accumulate);
  }
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  }
#endif
}

// The dynamic shared memory a staged block of the dp4a kernel takes for a round of at most R rows of K values (and
// runs after the first of types Fn, Fn2).
template <class F, int R, class Fn = void, class Fn2 = void>
size_t round_rows_bytes(int K) {
  constexpr bool mins = kTypeMins<F> || kTypeMins<Fn> || kTypeMins<Fn2>;
  return size_t(R) * K + size_t(R) * (K / 32) * 4 + (mins ? size_t(R) * (K / 32) * 8 : 0);
}

// The GLU a launch of the dp4a kernel on W into y (rows of ldy) writes as well (Launch::glu): none (gu null) without
// one, and in the gate's launch of a layer whose gate and up are runs of their own (the up's launch writes it).
inline RoundGluArgs round_glu_args(const Launch& L, const BlockMat& W, const float* y, int ldy, int rows,
                                   bool accumulate) {
  RoundGluArgs g;
  if (!L.glu) return g;
  const Scratch& sc = scratch(L);
  const RoundGlu& u = *L.glu;
  const ptrdiff_t col0 = y - u.gu;
  const bool gate = col0 == 0 && W.rows == u.I, both = col0 == 0 && W.rows == 2 * u.I,
             up = col0 == u.I && W.rows == u.I;
  if (ldy != u.ld || !(gate || both || up) || accumulate || u.I % 64 || rows < 1 || rows > kRoundGluRows ||
      size_t(rows) * u.I > sc.q8_glu_cap) {
    std::fprintf(stderr, "flyx-cuda: a round's GLU in its GEMM takes 1..%d rows of the whole gate|up layer or of "
                         "its gate or up run, I %% 64 == 0, no accumulation (I %d, rows %d)\n", kRoundGluRows, u.I,
                 rows);
    std::abort();
  }
  if (gate) return g;
  g.gu = u.gu;
  g.ld = u.ld;
  g.I = u.I;
  g.col0 = int(col0);
  g.act = u.act;
  g.exact = u.exact;
  g.o.q8 = sc.q8_glu;
  g.o.q8_d = sc.q8_glu_scale;
  g.o.q8_sums = sc.q8_glu_sums;
  g.o.q8_k = u.I;
  g.o.also = u.also;
  return g;
}

// A launch of the dp4a kernel that writes a GLU too: as launch_round's, a block a group of 32 outputs at a time.
template <class F, int R, int C, int U, int NW, int S>
void launch_round_glu(const BlockMat& W, int K, float* y, int ldy, int rows, const Launch& L, const RoundGluArgs& glu) {
  const Scratch& sc = scratch(L);
  const int groups = glu.I / 32;
  if constexpr (S != 0) {
    static const int limit = optin_dynamic_smem(k_round_blocks_q8<F, R, C, U, NW, 1, 1, void, void, true>);
    const size_t smem = round_rows_bytes<F, R>(K);
    if (smem <= size_t(limit)) {
      static ResidentCache cache;
      const int resident = cache.get(k_round_blocks_q8<F, R, C, U, NW, 1, 1, void, void, true>, 32 * NW, smem);
      launch_dependent_smem(k_round_blocks_q8<F, R, C, U, NW, 1, 1, void, void, true>,
                            dim3(balanced_grid(groups, 1, resident)), dim3(32 * NW), smem, L, block_tables(), sc.q8,
                            sc.q8_scale, sc.q8_sums, W.data, W.scales, W.rows, K, y, ldy, rows, 0, RoundMore{}, glu,
                            NoRuns{});
      return;
    }
  }
  constexpr int GW = S ? kRoundWarps : NW;
  static const int resident = resident_blocks(k_round_blocks_q8<F, R, C, U, GW, 0, 1, void, void, true>, 32 * GW, 0);
  launch_dependent(k_round_blocks_q8<F, R, C, U, GW, 0, 1, void, void, true>, dim3(balanced_grid(groups, 1, resident)),
                   dim3(32 * GW), L, block_tables(), sc.q8, sc.q8_scale, sc.q8_sums, W.data, W.scales, W.rows, K, y,
                   ldy, rows, 0, RoundMore{}, glu, NoRuns{});
}

// A configuration of the dp4a kernel (variants: blocks_round): R rows held, columns and groups ahead as it names them,
// NW warps a block, and S: the rows staged in shared memory where they fit (where they do not, K too long: S = 1 in a
// launch of one run stages them a window of K at a time, as S = 2 does, with kWindowUnitsAhead groups ahead, where two
// windows fit; else the same configuration on 8 warps reading them from global memory, which a release build has only
// where the windows may not fit, round_windows_fit; each gives the same bits).
// Fn, Fn2: the types of the runs after the first in the same launch (more), or void.  The grid's turns: ceil(N / C) of
// the first run, a column each of the others'.
template <class F, int R, int CC, int CU, int NW, int S, int P = 1, class Fn = void, class Fn2 = void>
void launch_round(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L,
                  RoundMore more = {}) {
  // static: the launch-once lambdas below name them in template arguments (MSVC treats a captured constant as a
  // variable there)
  static constexpr int C = kRoundColumns<F, CC>, U = kUnitsAhead<F, CC, CU>;
  const Scratch& sc = scratch(L);
  const int turns = ceil_div(W.rows, C) + more.run[0].N + more.run[1].N;
  if (more.run[0].N && L.glu) {  // the GLU's launches are round_glu's (gemm_blocks_round_glu.cu); a stack takes none
    std::fprintf(stderr, "flyx-cuda: a round's GLU in a stack\n");
    std::abort();
  }
  if constexpr (S == 2) {
    static constexpr size_t smem = 2 * round_window_bytes<F, R>(F::kFlatRun != 0);
    static const int limit = optin_dynamic_smem(k_round_blocks_q8<F, R, C, U, NW, 2, P, Fn, Fn2>);
    if (smem <= size_t(limit)) {
      static const int resident = resident_blocks(k_round_blocks_q8<F, R, C, U, NW, 2, P, Fn, Fn2>, 32 * NW, smem);
      const int grid = balanced_grid(turns, NW / P, resident);
      launch_dependent_smem(k_round_blocks_q8<F, R, C, U, NW, 2, P, Fn, Fn2>, dim3(grid), dim3(32 * NW), smem, L,
                            block_tables(), sc.q8, sc.q8_scale, sc.q8_sums, W.data, W.scales, W.rows, K, y, ldy, rows,
                            int(accumulate), more, RoundGluArgs{}, NoRuns{});
      return;
    }
  } else if constexpr (S != 0) {
    static const int limit = optin_dynamic_smem(k_round_blocks_q8<F, R, C, U, NW, 1, P, Fn, Fn2>);
    const size_t smem = round_rows_bytes<F, R, Fn, Fn2>(K);
    if (smem <= size_t(limit)) {
      static ResidentCache cache;
      const int resident = cache.get(k_round_blocks_q8<F, R, C, U, NW, 1, P, Fn, Fn2>, 32 * NW, smem);
      const int grid = balanced_grid(turns, NW / P, resident);
      launch_dependent_smem(k_round_blocks_q8<F, R, C, U, NW, 1, P, Fn, Fn2>, dim3(grid), dim3(32 * NW), smem, L,
                            block_tables(), sc.q8, sc.q8_scale, sc.q8_sums, W.data, W.scales, W.rows, K, y, ldy, rows,
                            int(accumulate), more, RoundGluArgs{}, NoRuns{});
      return;
    }
    // Full-K row staging overflowed opt-in SMEM: fall back to windowed SMEM staging (S = 2, identical 32-stream DP4A
    // order) before dropping to unstaged global reads (S = 0).
    if constexpr (std::is_void_v<Fn>) {
      static constexpr int WU = kWindowUnitsAhead<U>;
      static constexpr size_t smem2 = 2 * round_window_bytes<F, R>(F::kFlatRun != 0);
      static const int limit2 = optin_dynamic_smem(k_round_blocks_q8<F, R, C, WU, NW, 2, P>);
      if (smem2 <= size_t(limit2)) {
        static const int resident2 = resident_blocks(k_round_blocks_q8<F, R, C, WU, NW, 2, P>, 32 * NW, smem2);
        const int grid = balanced_grid(turns, NW / P, resident2);
        launch_dependent_smem(k_round_blocks_q8<F, R, C, WU, NW, 2, P>, dim3(grid), dim3(32 * NW), smem2, L,
                              block_tables(), sc.q8, sc.q8_scale, sc.q8_sums, W.data, W.scales, W.rows, K, y, ldy, rows,
                              int(accumulate), more, RoundGluArgs{}, NoRuns{});
        return;
      }
    }
  }
  if constexpr (!FLYX_TUNE_CANDIDATES && S != 0 && std::is_void_v<Fn> && round_windows_fit<F, R>()) {
    std::fprintf(stderr, "flyx-cuda: a round of %d rows staged in shared memory needs %zu bytes of it a block\n", R,
                 2 * round_window_bytes<F, R>(F::kFlatRun != 0));
    std::abort();
  } else {
    constexpr int GW = S ? kRoundWarps : NW;  // the rows from global memory (P divides 8 as it divides NW)
    static const int resident = resident_blocks(k_round_blocks_q8<F, R, C, U, GW, 0, P, Fn, Fn2>, 32 * GW, 0);
    const int grid = balanced_grid(turns, GW / P, resident);
    launch_dependent(k_round_blocks_q8<F, R, C, U, GW, 0, P, Fn, Fn2>, dim3(grid), dim3(32 * GW), L, block_tables(),
                     sc.q8, sc.q8_scale, sc.q8_sums, W.data, W.scales, W.rows, K, y, ldy, rows, int(accumulate), more,
                     RoundGluArgs{}, NoRuns{});
  }
}

template <class F>
void launch_round_cfg(int cfg, const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L) {
  constexpr int di = tables::ggml_type_index(F::kDtype);
  switch (cfg) {
#define X(i, R, C, U, NW, S, P)                                                                                  \
  case i:                                                                                                        \
    if constexpr (FLYX_TUNE_CANDIDATES || (di >= 0 && (tables::kReachRoundDp4a[tables::kArchBucketAny][di] &     \
                                                       (1u << i)))) {                                            \
      return launch_round<F, R, C, U, NW, S, P>(W, K, y, ldy, rows, accumulate, L);                              \
    }                                                                                                            \
    break;
    FLYX_BLOCKS_ROUND(X)
#undef X
    default:
      break;
  }
  std::fprintf(stderr, "flyx-cuda: no round configuration %d\n", cfg);
  std::abort();
}

// Tiles of 8 columns a block of the tensor-core kernel takes at once: every block reads the rows again for its
// columns, so a block takes as many as its registers allow (4: 16 warps of 128 registers fill an SM; at 16 rows on
// the 27B's layers 4 ran 1.3 to 1.5 times 2).
constexpr int kMmaTiles = 4;

template <class F, int R>
void launch_round_mma(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L) {
  using S = MmaSmem<F, R, kMmaTiles>;
  constexpr int threads = 32 * kTileWarps * kMmaTiles;
  static const int resident = [&] {
    if (sizeof(S) > device_max_smem_optin()) {
      std::fprintf(stderr, "flyx-cuda: a round on block weights on the tensor cores needs %zu bytes of shared memory "
                           "a block\n", sizeof(S));
      std::abort();
    }
    set_dynamic_smem(k_round_blocks_mma<F, R, kMmaTiles>, sizeof(S));
    return resident_blocks(k_round_blocks_mma<F, R, kMmaTiles>, threads, sizeof(S));
  }();
  const Scratch& sc = scratch(L);
  const int grid = balanced_grid(W.rows, 8 * kMmaTiles, resident);
  launch_dependent_smem(k_round_blocks_mma<F, R, kMmaTiles>, dim3(grid), dim3(threads), sizeof(S), L, block_tables(),
                        sc.q8, sc.q8_scale, sc.q8_sums, W.data, W.scales, W.rows, K, y, ldy, rows, int(accumulate));
}

// The kernel with the columns in the MMA's first operand: CT tiles of 16 columns a block, SLOTS spans of weights in
// registers.
template <class F, int R, int CT, int SLOTS>
void launch_round_cols(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L) {
  using S = MmaSmem<F, R, CT, true>;
  constexpr int threads = 32 * kTileWarps * CT;
  static const int resident = [&] {
    if (sizeof(S) > device_max_smem_optin()) {
      std::fprintf(stderr, "flyx-cuda: a round on block weights on the tensor cores needs %zu bytes of shared memory "
                           "a block\n", sizeof(S));
      std::abort();
    }
    set_dynamic_smem(k_round_blocks_cols<F, R, CT, SLOTS>, sizeof(S));
    return resident_blocks(k_round_blocks_cols<F, R, CT, SLOTS>, threads, sizeof(S));
  }();
  const Scratch& sc = scratch(L);
  const int grid = balanced_grid(W.rows, 16 * CT, resident);
  launch_dependent_smem(k_round_blocks_cols<F, R, CT, SLOTS>, dim3(grid), dim3(threads), sizeof(S), L, block_tables(),
                        sc.q8, sc.q8_scale, sc.q8_sums, W.data, W.scales, W.rows, K, y, ldy, rows, int(accumulate));
}

// The streams split among a block's warps, Q a warp (k_round_blocks_warps): the blocks stay and take tiles of 16
// columns in turn.
template <class F, int R, int Q>
void launch_round_warps(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L) {
  constexpr int threads = 32 * (32 / Q);
  static const int resident = resident_blocks(k_round_blocks_warps<F, R, Q>, threads);
  const Scratch& sc = scratch(L);
  launch_dependent(k_round_blocks_warps<F, R, Q>, dim3(balanced_grid(W.rows, 16, resident)), dim3(threads), L,
                   block_tables(), sc.q8, sc.q8_scale, sc.q8_sums, W.data, W.scales, W.rows, K, y, ldy, rows,
                   int(accumulate));
}

// The streams split among kSplitSets blocks of threads of NW warps (k_round_blocks_split): false, nothing run, where
// the scratch has no room for partial sums or a block's rows do not fit in its shared memory.  A layer wider than
// the scratch's partial sums take (an output head) goes a slice of columns a launch.
template <class F, int R, int NW, bool BIG, bool COLS = false, int SLOTS_P = 2>
bool launch_round_split_as(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L) {
  constexpr int E = COLS ? 4 : R / 4, TW = COLS ? 16 : 8;  // a lane's sums a stream; a tile's columns
  const Scratch& sc = scratch(L);
  const int slice = int(std::min(sc.round_parts_cap / (kSplitSets * 32 * E), sc.round_count_cap)) * TW;
  if (!sc.round_parts || slice < TW) return false;
  static const int limit = optin_dynamic_smem(k_round_blocks_split<F, R, NW, BIG, COLS, SLOTS_P>);
  const SplitLayout<F, R, BIG> lay = SplitLayout<F, R, BIG>::fit(K, size_t(limit));
  if (lay.bytes > size_t(limit)) return false;
  static ResidentCache cache;
  const int resident = cache.get(k_round_blocks_split<F, R, NW, BIG, COLS, SLOTS_P>, 32 * NW, lay.bytes);
  const int stage_flags = int(lay.stage_d) | (int(lay.stage_s) << 1);
  const size_t blocks = size_t(K / F::kValues);
  for (int n0 = 0; n0 < W.rows; n0 += slice) {
    const int N = std::min(slice, W.rows - n0);
    const int per_set = balanced_grid(ceil_div(N, TW), NW, std::max(1, resident / kSplitSets));
    launch_dependent_smem(k_round_blocks_split<F, R, NW, BIG, COLS, SLOTS_P>, dim3(per_set * kSplitSets), dim3(32 * NW), lay.bytes, L,
                          block_tables(), sc.q8, sc.q8_scale, sc.q8_sums, W.data + size_t(n0) * blocks * F::kStride,
                          kScalesInBlock<F> ? nullptr : W.scales + size_t(n0) * blocks * F::kScales, N, K, y + n0,
                          ldy, rows, int(accumulate), sc.round_parts, sc.round_count, stage_flags, NoRuns{});
  }
  return true;
}
// The split kernel with a type's larger tables (MmaLocal) where the rows leave room for them, else with its Local.
template <class F, int R, int NW, bool COLS = false, int SLOTS_P = 2>
bool launch_round_split(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L) {
  if (launch_round_split_as<F, R, NW, true, COLS, SLOTS_P>(W, K, y, ldy, rows, accumulate, L)) return true;
  if constexpr (kHasMmaLocal<F>) return launch_round_split_as<F, R, NW, false, COLS, SLOTS_P>(W, K, y, ldy, rows, accumulate, L);
  return false;
}
constexpr int kSplitWarps = 16;
// The warps of a block that holds a wide round's rows (kRoundWideRows): a lane keeps twice the sums of a round of 16
// rows, and 16 warps of them do not fit an SM's registers.
constexpr int kSplitWideWarps = 12;

// Blocks of the kernel with the columns in the MMA's first operand: 4 tiles of 16 columns, 2 spans of weights in
// registers.  (2 tiles and 2 or 3 spans, 255 registers a thread: slower on most of the 27B's layers; with 16 rows
// it spills, so rounds of more than 8 rows take the kernel with the rows there.)
constexpr int kColsTiles = 4, kColsSpans = 2;

// A round of type F: kernel 0 dp4a in configuration cfg, 1 the tensor cores with the rows in the MMA's first operand
// (the fewest of 8, 16 rows that take the round's), 2 with the columns there (8 rows; more: kernel 1), 3 and 4 the
// streams split among blocks of threads (the rows, the columns in the MMA's first operand), 5 the streams split among
// a block's warps (the types WarpsType takes; else kernel 3).
template <class F>
void launch_round_kernel(int kernel, int cfg, const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate,
                         const Launch& L) {
  if (kernel == 7) {
    if constexpr (WarpsType<F>::kTakes && F::kDtype != FQ6_K::kDtype) {
      if (rows <= 8) {
        if constexpr (round_tc_active<F, 10>(0)) {
          launch_round_warps<F, 8, 8>(W, K, y, ldy, rows, accumulate, L);
          return;
        }
      } else {
        if constexpr (round_tc_active<F, 11>(0)) {
          launch_round_warps<F, 16, 8>(W, K, y, ldy, rows, accumulate, L);
          return;
        }
      }
    }
    kernel = 3;
  }
  if (kernel == 5) {
    if constexpr (WarpsType<F>::kTakes) {
      if (rows <= 8) {
        if constexpr (round_tc_active<F, 6>(0)) {
          launch_round_warps<F, 8, 4>(W, K, y, ldy, rows, accumulate, L);
          return;
        }
      } else {
        if constexpr (round_tc_active<F, 7>(0)) {
          launch_round_warps<F, 16, 4>(W, K, y, ldy, rows, accumulate, L);
          return;
        }
      }
    }
    kernel = 3;
  }
  if (kernel == 4) {  // the streams split among blocks, the columns in the MMA's first operand; else kernel 3
    if constexpr (round_tc_active<F, 5>(0)) {
      if (rows <= 8 && launch_round_split<F, 8, kSplitWarps, true>(W, K, y, ldy, rows, accumulate, L)) return;
    }
    kernel = 3;
  }
  if (kernel == 6) {
    bool done = false;
    if (rows <= 8) {
      if constexpr (round_tc_active<F, 8>(0))
        done = launch_round_split<F, 8, kSplitWarps, false, 1>(W, K, y, ldy, rows, accumulate, L);
    } else {
      if constexpr (round_tc_active<F, 9>(0))
        done = launch_round_split<F, 16, kSplitWarps, false, 1>(W, K, y, ldy, rows, accumulate, L);
    }
    if (done) return;
    kernel = 3;
  }
  if (kernel == 3) {  // the streams split among blocks; where that does not fit, kernel 1
    bool done = false;
    if (rows <= 8) {
      if constexpr (round_tc_active<F, 3>(0))
        done = launch_round_split<F, 8, kSplitWarps>(W, K, y, ldy, rows, accumulate, L);
    } else {
      if constexpr (round_tc_active<F, 4>(0))
        done = launch_round_split<F, 16, kSplitWarps>(W, K, y, ldy, rows, accumulate, L);
    }
    if (done) return;
    kernel = 1;
  }
  if (kernel == 2 && rows <= 8) {
    if constexpr (round_tc_active<F, 2>(0)) {
      launch_round_cols<F, 8, kColsTiles, kColsSpans>(W, K, y, ldy, rows, accumulate, L);
      return;
    }
    std::abort();
  } else if (kernel == 1 || kernel == 2) {
    if (rows <= 8) {
      if constexpr (round_tc_active<F, 0>(0)) {
        launch_round_mma<F, 8>(W, K, y, ldy, rows, accumulate, L);
        return;
      }
    } else {
      if constexpr (round_tc_active<F, 1>(0)) {
        launch_round_mma<F, 16>(W, K, y, ldy, rows, accumulate, L);
        return;
      }
    }
    std::abort();
  } else {
    launch_round_cfg<F>(cfg, W, K, y, ldy, rows, accumulate, L);
  }
}

// A wide round's 17..kRoundWideRows rows in one launch of the split kernel, the weights read once; false, nothing
// run: in a pruned build no table that the any bucket runs (tables::bucket_runs) names the kernel for the type; or
// the scratch has no room for its partial sums, or a block's share of the rows does not fit its shared memory.  The
// caller asks first whether the loaded code's architecture has the kernel (gemm_blocks_round_kernel_compiled): a
// pruned build's instance for another one traps.
template <class F>
bool launch_round_wide(const BlockMat& W, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L) {
  if constexpr (round_tc_active<F, kRoundWideTcBit>(0)) {
    return launch_round_split<F, kRoundWideRows, kSplitWideWarps>(W, K, y, ldy, rows, accumulate, L);
  }
  return false;
}

// The wide launcher of whichever of Fs has this dtype; nullptr if none does.
template <class... Fs>
RoundWideFn round_wide_of(int dtype) {
  RoundWideFn found = nullptr;
  ((found = !found && dtype == Fs::kDtype ? &launch_round_wide<Fs> : found), ...);
  return found;
}

// The round launcher of whichever of Fs has this dtype; nullptr if none does.
template <class... Fs>
RoundFn round_ops_of(int dtype) {
  RoundFn found = nullptr;
  ((found = !found && dtype == Fs::kDtype ? &launch_round_kernel<Fs> : found), ...);
  return found;
}

// Whether kernel 5 takes whichever of Fs has this dtype.
template <class... Fs>
bool round_warps_of(int dtype) {
  return ((dtype == Fs::kDtype && WarpsType<Fs>::kTakes) || ...);
}

// Whether a rule of a table this build's cubins run (or the defaults) dispatches a stack (2048 < N <= 65536, a round
// of at most tables::kRoundStackRows rows) on type `dtype` to dp4a configuration cfg (exact first-match reachability
// from gen_gemm_tables.py, excluding windowed S == 2).
constexpr bool round_cfg_ruled(int dtype, int cfg) {
  const int di = tables::ggml_type_index(dtype);
  return di >= 0 && (tables::kReachRoundStack[tables::kArchBucketAny][di] & (1u << cfg)) != 0;
}

// A stack's runs W[0 .. n - 1] of types F, Fn (and Fn2) in one launch of the dp4a kernel, in the first run's
// configuration cfg; false, nothing run, for a configuration no rule gives F (not compiled for several runs).
template <class F, class Fn, class Fn2>
bool launch_round_stack(int cfg, const BlockMat* W, int K, float* y, int ldy, int rows, bool accumulate,
                        const Launch& L) {
#if !FLYX_TUNE_CANDIDATES
  const int arch = compiled_arch();
  constexpr int di = tables::ggml_type_index(F::kDtype);
  if (arch <= 0 || di < 0 || !(tables::kReachRoundStack[tables::arch_bucket(arch)][di] & (1u << cfg))) return false;
#endif
  RoundMore more;
  more.run[0] = {W[1].data, W[1].scales, W[1].rows};
  if constexpr (!std::is_void_v<Fn2>) more.run[1] = {W[2].data, W[2].scales, W[2].rows};
  switch (cfg) {
#define X(i, R, C, U, NW, S, P)                                                                \
  case i:                                                                                      \
    if constexpr (S != 2 && round_cfg_ruled(F::kDtype, i)) {                                   \
      launch_round<F, R, C, U, NW, S, P, Fn, Fn2>(W[0], K, y, ldy, rows, accumulate, L, more); \
      return true;                                                                             \
    }                                                                                          \
    return false;
    FLYX_BLOCKS_ROUND(X)
#undef X
    default:
      return false;
  }
}
// ---- a group's runs in one launch (gemm_blocks_round_group) ---------------------------------------------------------
// The runs as the kernels take them, each run's first turn where a turn takes `per` columns of it.
inline GroupRuns group_runs(const RoundGroupRun* runs, int n, int inputs, int per, bool asked) {
  GroupRuns g;
  g.n = n;
  g.inputs = inputs;
  g.early = !asked;
  for (int i = 0; i < n; ++i) {
    g.run[i] = {runs[i].W.data, runs[i].W.scales, runs[i].y, runs[i].W.rows, runs[i].ldy, runs[i].input, g.turns};
    g.turns += ceil_div(runs[i].W.rows, per);
  }
  return g;
}

// A configuration of the dp4a kernel over the runs (launch_round's choices but its windows: S, the inputs' rows
// staged in shared memory where they fit, else the same configuration on 8 warps reading them from global
// memory).
template <class F, int R, int CC, int CU, int NW, int S, int P = 1>
void launch_group(const RoundGroupRun* runs, int n, int inputs, int K, int rows, const Launch& L, bool asked) {
  static constexpr int C = kRoundColumns<F, CC>, U = kUnitsAhead<F, CC, CU>;
  const Scratch& sc = scratch(L);
  const GroupRuns g = group_runs(runs, n, inputs, C, asked);
  if constexpr (S != 0) {
    auto* const kernel = k_round_blocks_q8<F, R, C, U, NW, 1, P, void, void, false, true>;
    static const int limit = optin_dynamic_smem(kernel);
    const size_t smem = size_t(inputs) * round_rows_bytes<F, R>(K);
    if (smem <= size_t(limit)) {
      static ResidentCache cache;
      const int resident = cache.get(kernel, 32 * NW, smem);
      const int grid = balanced_grid(g.turns, NW / P, resident);
      launch_dependent_smem(kernel, dim3(grid), dim3(32 * NW), smem, L, block_tables(), sc.q8, sc.q8_scale,
                            sc.q8_sums, nullptr, nullptr, 0, K, nullptr, 0, rows, 0, RoundMore{}, RoundGluArgs{}, g);
      return;
    }
  }
  constexpr int GW = S ? kRoundWarps : NW;  // the rows from global memory (P divides 8 as it divides NW)
  auto* const kernel = k_round_blocks_q8<F, R, C, U, GW, 0, P, void, void, false, true>;
  static const int resident = resident_blocks(kernel, 32 * GW, 0);
  const int grid = balanced_grid(g.turns, GW / P, resident);
  launch_dependent(kernel, dim3(grid), dim3(32 * GW), L, block_tables(), sc.q8, sc.q8_scale, sc.q8_sums, nullptr,
                   nullptr, 0, K, nullptr, 0, rows, 0, RoundMore{}, RoundGluArgs{}, g);
}

// The runs in dp4a configuration cfg; false, nothing run: a configuration in windows, or one not compiled for F.
template <class F>
bool launch_group_cfg(int cfg, const RoundGroupRun* runs, int n, int inputs, int K, int rows, const Launch& L,
                      bool asked) {
  constexpr int di = tables::ggml_type_index(F::kDtype);
  switch (cfg) {
#define X(i, R, C, U, NW, S, P)                                                                                 \
  case i:                                                                                                       \
    if constexpr (S != 2 &&                                                                                     \
                  (FLYX_TUNE_CANDIDATES ||                                                                      \
                   (di >= 0 && (tables::kReachRoundDp4a[tables::kArchBucketAny][di] & (1u << i))))) {           \
      launch_group<F, R, C, U, NW, S, P>(runs, n, inputs, K, rows, L, asked);                                   \
      return true;                                                                                              \
    }                                                                                                           \
    return false;
    FLYX_BLOCKS_ROUND(X)
#undef X
    default:
      return false;
  }
}

// The runs on the kernel that splits the streams among blocks (launch_round_split_as's choices); false, nothing run:
// the scratch has no partial sums for every tile, or a block's share of the inputs' rows does not fit its shared
// memory.
template <class F, int R, int NW, bool BIG, bool COLS = false>
bool launch_group_split_as(const RoundGroupRun* runs, int n, int inputs, int K, int rows, const Launch& L,
                           bool asked) {
  constexpr int E = COLS ? 4 : R / 4, TW = COLS ? 16 : 8;  // a lane's sums a stream; a tile's columns
  const Scratch& sc = scratch(L);
  const GroupRuns g = group_runs(runs, n, inputs, TW, asked);
  if (!sc.round_parts || size_t(g.turns) > std::min(sc.round_parts_cap / (kSplitSets * 32 * E), sc.round_count_cap))
    return false;
  static const int limit = optin_dynamic_smem(k_round_blocks_split<F, R, NW, BIG, COLS, 2, true>);
  const SplitLayout<F, R, BIG> lay = SplitLayout<F, R, BIG>::fit(K, size_t(limit), inputs);
  if (lay.bytes > size_t(limit)) return false;
  static ResidentCache cache;
  const int resident = cache.get(k_round_blocks_split<F, R, NW, BIG, COLS, 2, true>, 32 * NW, lay.bytes);
  const int stage_flags = int(lay.stage_d) | (int(lay.stage_s) << 1);
  const int per_set = balanced_grid(g.turns, NW, std::max(1, resident / kSplitSets));
  launch_dependent_smem(k_round_blocks_split<F, R, NW, BIG, COLS, 2, true>, dim3(per_set * kSplitSets), dim3(32 * NW),
                        lay.bytes, L, block_tables(), sc.q8, sc.q8_scale, sc.q8_sums, nullptr, nullptr, 0, K, nullptr,
                        0, rows, 0, sc.round_parts, sc.round_count, stage_flags, g);
  return true;
}
template <class F, int R, int NW, bool COLS = false>
bool launch_group_split(const RoundGroupRun* runs, int n, int inputs, int K, int rows, const Launch& L, bool asked) {
  if (launch_group_split_as<F, R, NW, true, COLS>(runs, n, inputs, K, rows, L, asked)) return true;
  if constexpr (kHasMmaLocal<F>) {
    return launch_group_split_as<F, R, NW, false, COLS>(runs, n, inputs, K, rows, L, asked);
  }
  return false;
}

// A group's runs of type F in one launch: kernel 0 dp4a in configuration cfg, 3 the streams split among blocks, 4
// the same with the columns in the MMA's first operand (up to 8 rows; more: kernel 3; a launch without room: kernel
// 3 where the loaded code's architecture has it).  A wide round's 17 to kRoundWideRows rows: kernel 3 alone.  The
// caller asks gemm_blocks_round_kernel_compiled for kernel 3 or 4 first (as for launch_round_wide): a pruned
// build's instance for another architecture traps.  false: nothing run.
template <class F>
bool launch_group_kernel(int kernel, int cfg, const RoundGroupRun* runs, int n, int inputs, int K, int rows,
                         const Launch& L, bool asked) {
  if (rows > 16) {
    if constexpr (round_tc_active<F, kRoundWideTcBit>(0)) {
      if (kernel == 3 && rows <= kRoundWideRows)
        return launch_group_split<F, kRoundWideRows, kSplitWideWarps>(runs, n, inputs, K, rows, L, asked);
    }
    return false;
  }
  if (kernel == 0) return launch_group_cfg<F>(cfg, runs, n, inputs, K, rows, L, asked);
  if (kernel != 3 && kernel != 4) return false;
  if (kernel == 4 && rows <= 8) {
    if constexpr (round_tc_active<F, 5>(0)) {
      if (launch_group_split<F, 8, kSplitWarps, true>(runs, n, inputs, K, rows, L, asked)) return true;
    }
    // (kernel 3 in its place: the caller asked for kernel 4 alone)
    if (!gemm_blocks_round_kernel_compiled(F::kDtype, 3, rows)) return false;
  }
  if (rows <= 8) {
    if constexpr (round_tc_active<F, 3>(0)) {
      return launch_group_split<F, 8, kSplitWarps>(runs, n, inputs, K, rows, L, asked);
    }
  } else {
    if constexpr (round_tc_active<F, 4>(0)) {
      return launch_group_split<F, 16, kSplitWarps>(runs, n, inputs, K, rows, L, asked);
    }
  }
  return false;
}

// The group launcher of whichever of Fs has this dtype; nullptr if none does.
template <class... Fs>
RoundGroupFn round_group_of(int dtype) {
  RoundGroupFn found = nullptr;
  ((found = !found && dtype == Fs::kDtype ? &launch_group_kernel<Fs> : found), ...);
  return found;
}

// The types of a stack compiled to run in one launch: F, then Fn, then Fn2 (void: two runs).
template <class F, class Fn, class Fn2 = void>
struct RoundStack {
  using First = F;
  using Next = Fn;
  using Next2 = Fn2;
};
// The launcher of whichever of Ss (RoundStack) has these n types (2 or 3); nullptr if none does.
template <class... Ss>
RoundStackFn round_stacks_of(const int* dtype, int n) {
  RoundStackFn found = nullptr;
  auto one = [&](auto stack) {
    using S = decltype(stack);
    constexpr int runs = std::is_void_v<typename S::Next2> ? 2 : 3;
    if (found || n != runs || dtype[0] != S::First::kDtype || dtype[1] != S::Next::kDtype) return;
    if constexpr (runs == 3) {
      if (dtype[2] != S::Next2::kDtype) return;
    }
    found = &launch_round_stack<typename S::First, typename S::Next, typename S::Next2>;
  };
  (one(Ss{}), ...);
  return found;
}

}  // namespace

}  // namespace flyx::cuda
