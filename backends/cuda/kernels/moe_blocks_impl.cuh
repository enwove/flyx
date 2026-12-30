// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Templated GGML block sparse MoE kernels, included by four per-group translation units (moe_blocks_<group>.cu).
//
// Strict Gate 4 bit-identity (0.00e+00 across R=1, R=2..16, R=256, fused vs unfused, sc vs nullptr):
//   Every q8 path splits a column's K/32 groups into 32 fixed streams (stream s = groups s, s+32, s+64, ...),
//   accumulating each group in ascending K order with exact integer products and identical float32 fmaf order,
//   then combines the 32 streams via the fixed balanced binary tree (xor 1, 2, 4, 8, 16):
//     * k_moe_blocks_q8_dp4a: 8 warps/block, C=1,2,4 columns/warp, U=1,2 prefetched units, pre-staged q8.
//     * k_moe_blocks_q8_dp4a_half: half-warp down tile where K <= 512 (default C=2 on original 32-value blocks
//       without shared tables: Q4_0, Q5_0, Q8_0, IQ4_NL, NVFP4; table-selectable C=1,2,4 via [rules] moe_down
//       `half = 1|2|4` and tunable via moe_down_half across those and 256-value kMoeDp4aTypes): a half-warp a column
//       group, lane l of a half the full tile's lane l (unit l, block l / GROUPS, group l % GROUPS); the tree
//       1, 2, 4, 8 within the half, then + 0.f for the xor-16 step whose other lanes hold no unit (+0.f sums).
//     * k_moe_blocks_q8_mma:  INT8 tensor cores (mma.m16n8k32), 16 rows x 8 cols per 4-warp tile, 2-buffer
//       cp.async span pipeline, compacted per-expert 16-row work tiles in sufficiently dense prefill.
//     * k_moe_blocks_q8_wide: the same MMAs, FMAs and tree from a task's 16 or 32 rows staged over all of K once.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/expert_base.cuh"
#include "backends/cuda/kernels/gemm_blocks_types.cuh"
#include "backends/cuda/kernels/gemm_internal.h"
#include "backends/cuda/kernels/common/situ_exact.h"
#include "backends/cuda/kernels/launchers/gemm.cuh"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/moe_blocks_ops.h"

namespace flyx::cuda {
namespace {

constexpr int kMoeBlkKT = 1024;
constexpr int kMoeDp4aWarps = 8;
constexpr int kMoeMmaTileWarps = 4;
constexpr int kMoeMmaSpanRow = 32 * 32 + 32;  // 1056 bytes: 8-row bank-conflict-free uint2 loads
constexpr int kMoeMmaRowBufs = 2;

// GELU's tanh form of the gate with no biases (FLYX_MOE_GELU_TANH: Gemma 4's experts) on the instances without a
// MoeAct: SiTU has no beta below zero, so kMoeGeluBeta in its place says it (moe_blocks_beta, read by moe_situ) and
// every block type takes it in the instances it compiles already.
constexpr float kMoeGeluBeta = -1.f;
inline bool moe_blocks_gelu(const MoeAct& a) { return a.kind == FLYX_MOE_GELU_TANH && !a.bias; }
inline float moe_blocks_beta(const MoeAct& a) { return moe_blocks_gelu(a) ? kMoeGeluBeta : moe_situ_beta(a); }

__device__ __forceinline__ float moe_situ(float g, float u, float beta, float linear_beta) {
  if (beta < 0.f) return gelu_tanh(g) * u;  // kMoeGeluBeta, as moe_act_val's FLYX_MOE_GELU_TANH
  if (beta > 0.f) {
    const float act = beta * tanhf(g / beta) * sigm(g);
    const float lin = linear_beta > 0.f ? (linear_beta * tanhf(u / linear_beta)) : u;
    return act * lin;
  }
  return silu(g) * u;
}
// The rounds' activation: moe_situ, or with moe_situ=exact the sequence of rounded operations a CPU reproduces.
__device__ __forceinline__ float moe_situ(float g, float u, float beta, float linear_beta, bool exact) {
  return exact ? situ_exact::situ(g, u, beta, linear_beta) : moe_situ(g, u, beta, linear_beta);
}
// The rounds' activation by instance: MACT (gpt-oss's instances, launchers/moe.cuh moe_act_base false) mact's
// (moe_act.cuh moe_act_val, which has no exact form), else moe_situ's of SiTU's two betas (kMoeGeluBeta: GELU), exact
// as asked.
template <bool MACT>
__device__ __forceinline__ float moe_act_round(const MoeAct& mact, float situ_beta, float situ_linear_beta, float g,
                                               float u, int e, int col, int I, bool exact) {
  if constexpr (MACT) return moe_act_val(mact, g, u, e, col, I);
  else return moe_situ(g, u, situ_beta, situ_linear_beta, exact);
}
// moe_situ as one function a translation unit holds once, not inlined: the wide (one tile), MMA and gu_nostage kernels
// call it for each output after their loop over K, rather than holding a copy of its fast and exact forms an output
// (most of a fused instance's code).  The same operations on the same values: the same bits.  The dp4a, mmq, a16h and
// two-tile wide kernels keep it inline: called, it took stack or registers there.
__device__ __noinline__ float moe_situ_call(float g, float u, float beta, float linear_beta, bool exact) {
  return moe_situ(g, u, beta, linear_beta, exact);
}
// moe_act_round through moe_situ_call (MACT's mact activation stays inline: MXFP4's instances alone have it).
template <bool MACT>
__device__ __forceinline__ float moe_act_round_call(const MoeAct& mact, float situ_beta, float situ_linear_beta,
                                                    float g, float u, int e, int col, int I, bool exact) {
  if constexpr (MACT) return moe_act_val(mact, g, u, e, col, I);
  else return moe_situ_call(g, u, situ_beta, situ_linear_beta, exact);
}

__device__ __forceinline__ float moe_a16h_scale(float m) {
  if (!(m > 0.f) || !isfinite(m)) return 1.f;
  const uint32_t u = __float_as_uint(m);
  const int e = int((u >> 23) & 0xFFu) - 127;
  const int se = max(e, -111) - 15;
  return __uint_as_float(uint32_t(se + 127) << 23);
}

// Fixed balanced binary tree over 32 streams: (((0+1)+(2+3))+((4+5)+(6+7))) + ... (matches k_moe_blocks_q8_mma).
__device__ __forceinline__ float warp_tree_sum(float v) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
// warp_tree_sum of 16 streams in a half-warp whose other 16 hold +0.f: the tree 1, 2, 4, 8 within the half (lanes
// 0..15 and 16..31 alike), then the xor-16 step's addition of the other half's +0.f sum (-0.f becomes +0.f there, as in
// warp_tree_sum), so moe_dp4a_tile_half gives moe_dp4a_tile's bits.
__device__ __forceinline__ float half_warp_tree_sum(float v) {
#pragma unroll
  for (int o = 1; o < 16; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return __fadd_rn(v, 0.f);
}

template <class F, class = void>
constexpr bool kNoLocalTable = false;
template <class F>
constexpr bool kNoLocalTable<F, std::void_t<decltype(F::kNoLocalTable)>> = F::kNoLocalTable;

template <class F, class = void>
struct UnitLocalType {
  using type = typename F::Local;
  static constexpr bool custom = false;
};
template <class F>
struct UnitLocalType<F, std::void_t<typename F::UnitLocal>> {
  using type = typename F::UnitLocal;
  static constexpr bool custom = true;
};

template <class F, class = void>
constexpr bool kNoExternalScale = false;
template <class F>
constexpr bool kNoExternalScale<F, std::void_t<decltype(F::kNoExternalScale)>> = F::kNoExternalScale;

// ---- Fast pre-staged Q8 dp4a MoE kernel (R=1 direct or R>=2 compacted tasks, BT <= 4) ----------
// MACT: the fused activation mact's (moe_act_round: gpt-oss's instances), else SiTU's of the two betas.
template <class F, bool FUSE_ACT, int C, int U, int BT, bool SWAP_GRID = false, int WARPS = kMoeDp4aWarps,
          bool MACT = false, class Local = typename F::Local>
__device__ __forceinline__ void moe_dp4a_tile(
    const Tables& T, const Local& local, const int8_t* __restrict__ q8_a, const float* __restrict__ q8_d,
    const float* __restrict__ q8_s, const uint8_t* __restrict__ W, const uint16_t* __restrict__ D,
    const float* __restrict__ RS, const uint8_t* __restrict__ W_up, const uint16_t* __restrict__ D_up,
    const float* __restrict__ RS_up, int N_exp, int I_or_H, int K, int e, int nb, const int* s_pids, const int* s_rids,
    float situ_beta, float situ_linear_beta, float* __restrict__ out, int ld_out, bf16* __restrict__ act_bf16,
    bool exact_situ, const MoeAct& mact) {
  static constexpr int GROUPS = F::kValues / 32, SUB = F::kSub;
  static constexpr bool MINS = F::kFlatRun != 0;
  static constexpr bool EXT_SCALE = !kNoExternalScale<F>;
  static constexpr int NC = FUSE_ACT ? 2 * C : C;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const int col0 = (int(SWAP_GRID ? blockIdx.y : blockIdx.x) * WARPS + warp) * C;
  if (col0 >= N_work) return;

  const float rs = RS ? RS[e] : 1.f;
  const float rs_u = W_up ? (RS_up ? RS_up[e] : 1.f) : rs;
  const int units = K >> 5;
  const size_t blocks = size_t(K / F::kValues);
  const int G = lane % GROUPS;

  const uint8_t* wn[NC];
  const uint16_t* dn[NC];
#pragma unroll
  for (int c = 0; c < C; ++c) {
    const int n0 = min(col0 + c, N_exp - 1);
    const size_t r0 = size_t(e) * N_exp + n0;
    wn[c] = W + r0 * blocks * F::kStride;
    dn[c] = D + r0 * blocks * F::kScales;
    if constexpr (FUSE_ACT) {
      if (W_up) {
        wn[C + c] = W_up + r0 * blocks * F::kStride;
        dn[C + c] = D_up + r0 * blocks * F::kScales;
      } else {
        const int n1 = min(col0 + c + I_or_H, N_exp - 1);
        const size_t r1 = size_t(e) * N_exp + n1;
        wn[C + c] = W + r1 * blocks * F::kStride;
        dn[C + c] = D + r1 * blocks * F::kScales;
      }
    }
  }

  int rids[BT];
#pragma unroll
  for (int b = 0; b < BT; ++b) rids[b] = b < nb ? s_rids[b] : 0;

  typename F::Unit raw[U][NC];
  uint32_t d0[EXT_SCALE ? U : 1][EXT_SCALE ? NC : 1];
  uint32_t d1[EXT_SCALE && F::kScales > 1 ? U : 1][EXT_SCALE && F::kScales > 1 ? NC : 1];
  auto load = [&](int slot, int u) {
    const size_t blk = size_t(u / GROUPS);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
      raw[slot][c] = block_unit<F>(wn[c], dn[c], blk, G);
      if constexpr (EXT_SCALE) {
        d0[slot][c] = block_scales<F>(wn[c], dn[c], blk)[0];
        if constexpr (F::kScales > 1) d1[slot][c] = block_scales<F>(wn[c], dn[c], blk)[1];
      }
    }
  };
#pragma unroll
  for (int i = 0; i < U; ++i)
    if (lane + 32 * i < units) load(i, lane + 32 * i);

  struct Activation {
    uint4 lo, hi;
    float dx;
    float2 ds;
  };
  auto activation = [&](int rid, int u) {
    const size_t group = size_t(rid) * units + u;
    const int8_t* ar = q8_a + size_t(rid) * K + size_t(u) * 32;
    Activation x{*reinterpret_cast<const uint4*>(ar), *reinterpret_cast<const uint4*>(ar + 16), q8_d[group], {}};
    if constexpr (MINS) x.ds = *reinterpret_cast<const float2*>(q8_s + group * 2);
    return x;
  };

  float acc[BT][NC];
#pragma unroll
  for (int b = 0; b < BT; ++b)
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[b][c] = 0.f;

  for (int u0 = lane; u0 < units; u0 += 32 * U) {
#pragma unroll
    for (int i = 0; i < U; ++i) {
      const int u = u0 + 32 * i;
      if (u >= units) break;
      // A one-row tile loads the two vectors and scale once for all NC dots. For longer tiles,
      // hold one column's decoded weights across rows, bounding the live activation registers.
      Activation single{};
      if constexpr (BT == 1) single = activation(rids[0], u);
#pragma unroll
      for (int c = 0; c < NC; ++c) {
        uint32_t w[8];
        float f[2], m[2];
        F::unit_codes(T, local, raw[i][c], G, w);
        float sd0 = 0.f, sd1 = 0.f;
        if constexpr (EXT_SCALE) {
          sd0 = scale_bits<F>(d0[i][c]);
          if constexpr (F::kScales > 1) sd1 = scale_bits<F>(d1[i][c]);
        }
        F::unit_factors(raw[i][c], G, sd0, sd1, f, m);
#pragma unroll
        for (int b = 0; b < BT; ++b) {
          if (b >= nb) break;
          const Activation x = BT == 1 ? single : activation(rids[b], u);
          int s0 = 0;
          s0 = __dp4a(int(w[0]), int(x.lo.x), s0);
          s0 = __dp4a(int(w[1]), int(x.lo.y), s0);
          s0 = __dp4a(int(w[2]), int(x.lo.z), s0);
          s0 = __dp4a(int(w[3]), int(x.lo.w), s0);
          int s1 = (SUB == 32) ? s0 : 0;
          s1 = __dp4a(int(w[4]), int(x.hi.x), s1);
          s1 = __dp4a(int(w[5]), int(x.hi.y), s1);
          s1 = __dp4a(int(w[6]), int(x.hi.z), s1);
          s1 = __dp4a(int(w[7]), int(x.hi.w), s1);
          if constexpr (SUB == 32) s0 = s1;
          float& ac = acc[b][c];
          ac = fmaf(float(s0), x.dx * f[0], ac);
          if constexpr (MINS) ac = fmaf(SUB == 16 ? x.ds.x : (x.ds.x + x.ds.y), m[0], ac);
          if constexpr (SUB == 16) {
            ac = fmaf(float(s1), x.dx * f[1], ac);
            if constexpr (MINS) ac = fmaf(x.ds.y, m[1], ac);
          }
        }
      }
      if (u + 32 * U < units) load(i, u + 32 * U);
    }
  }

#pragma unroll
  for (int b = 0; b < BT; ++b) {
    if (b >= nb) break;
    const size_t out_row = size_t(s_pids[b]) * ld_out;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float g = warp_tree_sum(acc[b][c]) * rs;
      if constexpr (FUSE_ACT) {
        const float u = warp_tree_sum(acc[b][C + c]) * rs_u;
        if (lane == 0 && col0 + c < N_work) {
          const float v =
              moe_act_round<MACT>(mact, situ_beta, situ_linear_beta, g, u, e, col0 + c, I_or_H, exact_situ);
          if (act_bf16) act_bf16[out_row + col0 + c] = __float2bfloat16_rn(v);
          else out[out_row + col0 + c] = v;
        }
      } else {
        if (lane == 0 && col0 + c < N_work) out[out_row + col0 + c] = g;
      }
    }
  }
}

__device__ __forceinline__ void resolve_expert_group(const ExpertGroupTable& gt, int& e, const uint8_t* __restrict__& W,
                                                     const uint16_t* __restrict__& D, const float* __restrict__& RS) {
  if (gt.group_base) {
    const int g = e / gt.group_experts;
    const uint8_t* gb = expert_group_base(gt, g);
    W = gb + gt.data_off;
    D = reinterpret_cast<const uint16_t*>(gb + gt.scales_off);
    RS = gt.has_rs ? reinterpret_cast<const float*>(gb + gt.rs_off) : nullptr;
    e -= g * gt.group_experts;
  }
}
// ... and of the activation's expert biases (MoeAct::bias [E, 2 I], gpt-oss's gate|up biases): their rows are the
// layer's experts', so where the table makes e its group's own index they are read from the group's first expert on.
template <bool MACT>
__device__ __forceinline__ void resolve_expert_group(const ExpertGroupTable& gt, int& e, const uint8_t* __restrict__& W,
                                                     const uint16_t* __restrict__& D, const float* __restrict__& RS,
                                                     MoeAct& mact, int I) {
  const int layer_e = e;
  resolve_expert_group(gt, e, W, D, RS);
  if constexpr (MACT) {
    if (mact.bias) mact.bias += size_t(layer_e - e) * 2 * I;
  }
}
template <bool MACT, bool FUSE_ACT>
__device__ __forceinline__ void resolve_expert_group_gu(const ExpertGroupTable& gt, const ExpertGroupTable& gt_up,
                                                        int& e, const uint8_t* __restrict__& W,
                                                        const uint16_t* __restrict__& D, const float* __restrict__& RS,
                                                        const uint8_t* __restrict__& W_up,
                                                        const uint16_t* __restrict__& D_up,
                                                        const float* __restrict__& RS_up, MoeAct& mact, int I) {
  if (gt.group_base) {
    const int layer_e = e;
    const int g = e / gt.group_experts;
    const uint8_t* gb = expert_group_base(gt, g);
    W = gb + gt.data_off;
    D = reinterpret_cast<const uint16_t*>(gb + gt.scales_off);
    RS = gt.has_rs ? reinterpret_cast<const float*>(gb + gt.rs_off) : nullptr;
    if constexpr (FUSE_ACT) {
      if (gt_up.group_base) {
        const uint8_t* gb_up = (gt_up.group_base == gt.group_base && gt_up.group_experts == gt.group_experts)
                                   ? gb
                                   : expert_group_base(gt_up, e / gt_up.group_experts);
        W_up = gb_up + gt_up.data_off;
        D_up = reinterpret_cast<const uint16_t*>(gb_up + gt_up.scales_off);
        RS_up = gt_up.has_rs ? reinterpret_cast<const float*>(gb_up + gt_up.rs_off) : nullptr;
      }
    }
    e -= g * gt.group_experts;
    if constexpr (MACT) {
      if (mact.bias) mact.bias += size_t(layer_e - e) * 2 * I;
    }
  }
}

struct EmptyLocal {};

// MACT: gpt-oss's fused activation (moe_dp4a_tile), mact at the end where the other instances read no MoeAct.
template <class F, bool FUSE_ACT, bool IS_DOWN, bool DIRECT_R1, int CFG, int C, int U, bool EXPLICIT_CONFIG,
          bool MACT = false>
__global__ void __launch_bounds__(32 * (kNoLocalTable<F> && DIRECT_R1 ? 4 : kMoeDp4aWarps))
    k_moe_blocks_q8_dp4a(Tables T, const int8_t* __restrict__ q8_a, const float* __restrict__ q8_d,
                         const float* __restrict__ q8_s, const uint8_t* __restrict__ W,
                         const uint16_t* __restrict__ D, const float* __restrict__ RS,
                         const uint8_t* __restrict__ W_up, const uint16_t* __restrict__ D_up,
                         const float* __restrict__ RS_up, int N_exp, int I_or_H, int K,
                         const int* __restrict__ eidx, const MoeTask* __restrict__ tasks,
                         const int* __restrict__ n_tasks, const int* __restrict__ pairs, int top_k, float situ_beta,
                         float situ_linear_beta, float* __restrict__ out, int ld_out, bf16* __restrict__ act_bf16,
                         int exact_situ, int bank_first, int bank_count, MoeAct mact, ExpertGroupTable gt,
                         ExpertGroupTable gt_up) {
  static_assert(!MACT || (FUSE_ACT && !IS_DOWN));
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!moe_dp4a_kernel_active<F, CFG, FUSE_ACT, IS_DOWN, DIRECT_R1>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  pdl_wait();
  pdl_trigger();
  constexpr int BT = DIRECT_R1 ? 1 : 4;
  if constexpr (kNoLocalTable<F>) {
    constexpr int WARPS = DIRECT_R1 ? 4 : kMoeDp4aWarps;
    EmptyLocal local{};
    int pids[BT], rids[BT];
    int e, nb;
    if constexpr (DIRECT_R1) {
      const int by = int(blockIdx.x);
      e = eidx[by];
      if (e < 0) return;  // a pair the hybrid cold experts hand the CPU (hybrid_publish)
      if (bank_count > 0) {
        e -= bank_first;
        if (e < 0 || e >= bank_count) return;
      }
      nb = 1;
      pids[0] = by;
      rids[0] = IS_DOWN ? by : 0;
      resolve_expert_group_gu<MACT, FUSE_ACT>(gt, gt_up, e, W, D, RS, W_up, D_up, RS_up, mact, I_or_H);
    } else {
      const int tid_y = int(blockIdx.x);
      if (tid_y >= *n_tasks) return;
      const MoeTask tk = tasks[tid_y];
      e = tk.expert;
      nb = tk.nb;
      resolve_expert_group_gu<MACT, FUSE_ACT>(gt, gt_up, e, W, D, RS, W_up, D_up, RS_up, mact, I_or_H);
      if (nb == 1) {
        const int pid = __ldg(pairs + tk.p0);
        pids[0] = pid;
        rids[0] = IS_DOWN ? pid : (pid / top_k);
        moe_dp4a_tile<F, FUSE_ACT, C, U, 1, true, WARPS, MACT>(T, local, q8_a, q8_d, q8_s, W, D, RS, W_up, D_up, RS_up,
                                                               N_exp, I_or_H, K, e, 1, pids, rids, situ_beta,
                                                               situ_linear_beta, out, ld_out, act_bf16, exact_situ != 0,
                                                               mact);
        return;
      }
#pragma unroll
      for (int b = 0; b < BT; ++b) {
        const int pid = b < nb ? __ldg(pairs + tk.p0 + b) : 0;
        pids[b] = pid;
        rids[b] = IS_DOWN ? pid : (pid / top_k);
      }
    }
    moe_dp4a_tile<F, FUSE_ACT, C, U, BT, true, WARPS, MACT>(T, local, q8_a, q8_d, q8_s, W, D, RS, W_up, D_up, RS_up,
                                                            N_exp, I_or_H, K, e, nb, pids, rids, situ_beta,
                                                            situ_linear_beta, out, ld_out, act_bf16, exact_situ != 0,
                                                            mact);
    return;
  } else {
    int e, nb;
    __shared__ typename UnitLocalType<F>::type local;
    __shared__ int s_pids[BT];
    __shared__ int s_rids[BT];

    if constexpr (DIRECT_R1) {
      e = eidx[blockIdx.y];
      if (e < 0) return;  // a pair the hybrid cold experts hand the CPU (hybrid_publish)
      if (bank_count > 0) {
        e -= bank_first;
        if (e < 0 || e >= bank_count) return;
      }
      nb = 1;
      if (threadIdx.x == 0) {
        s_pids[0] = int(blockIdx.y);
        s_rids[0] = IS_DOWN ? int(blockIdx.y) : 0;
      }
    } else {
      const int tid_y = int(blockIdx.y);
      if (tid_y >= *n_tasks) return;
      const MoeTask tk = tasks[tid_y];
      e = tk.expert;
      nb = tk.nb;
      if (int(threadIdx.x) < nb) {
        const int pid = pairs[tk.p0 + int(threadIdx.x)];
        s_pids[threadIdx.x] = pid;
        s_rids[threadIdx.x] = IS_DOWN ? pid : (pid / top_k);
      }
    }
    if constexpr (UnitLocalType<F>::custom || EXPLICIT_CONFIG) F::unit_tables(T, local);
    else F::tables(T, local);
    __syncthreads();  // the block's rows (s_pids, s_rids), and its tables
    resolve_expert_group_gu<MACT, FUSE_ACT>(gt, gt_up, e, W, D, RS, W_up, D_up, RS_up, mact, I_or_H);

    if constexpr (EXPLICIT_CONFIG && !DIRECT_R1) {
      if (nb == 1) {
        moe_dp4a_tile<F, FUSE_ACT, C, U, 1, false, kMoeDp4aWarps, MACT>(
            T, local, q8_a, q8_d, q8_s, W, D, RS, W_up, D_up, RS_up, N_exp, I_or_H, K, e, 1, s_pids, s_rids, situ_beta,
            situ_linear_beta, out, ld_out, act_bf16, exact_situ != 0, mact);
        return;
      }
    }
    moe_dp4a_tile<F, FUSE_ACT, C, U, BT, false, kMoeDp4aWarps, MACT>(
        T, local, q8_a, q8_d, q8_s, W, D, RS, W_up, D_up, RS_up, N_exp, I_or_H, K, e, nb, s_pids, s_rids, situ_beta,
        situ_linear_beta, out, ld_out, act_bf16, exact_situ != 0, mact);
  }
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  }
#endif
}

// Compact Q8 shared-memory lookup table for k_moe_blocks_q8_dp4a_q8out: EmptyLocal (0 SMEM bytes, no fill, no barrier)
// for kNoLocalTable<F> types (Q4_0, Q5_0, Q8_0, IQ4_NL, Q4_K, FNvfp4Planes), and F::Q8Local (1-4 KB, filled before
// pdl_wait()) for 256-value kMoeDp4aTypes (IQ3_XXS, IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS).
template <class F, class = void>
struct MoeQ8Local {
  using type = EmptyLocal;
  static constexpr bool kUses = false;
  static __device__ __forceinline__ void fill(const Tables&, type&) {}
};
template <class F>
struct MoeQ8Local<F, std::void_t<typename F::Q8Local>> {
  static constexpr bool kUses = !kNoLocalTable<F> && !std::is_same_v<typename F::Q8Local, Q8EmptyLocal>;
  using type = std::conditional_t<kUses, typename F::Q8Local, EmptyLocal>;
  static __device__ __forceinline__ void fill(const Tables& T, type& L) {
    if constexpr (kUses) F::q8_tables(T, L);
  }
};

// Block types supported by k_moe_blocks_q8_dp4a_q8out: all kNoLocalTable<F> types plus the 256-value kMoeDp4aTypes
// with compact Unit (<= 20 B) and Q8Local (<= 4 KB): IQ3_XXS, IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS.
template <class F>
constexpr bool kMoeQ8OutType = kNoLocalTable<F> || has_moe_dp4a_variants(F::kDtype);

struct MoeQ8Act {
  uint4 lo, hi;
  float dx;
  float2 ds;
};

struct MoeDecodedCol {
  uint32_t w[8];
  float f[2], m[2];
};

template <bool MINS>
__device__ __forceinline__ MoeQ8Act moe_load_q8_act(const int8_t* qa_row, const float* qd_row,
                                                    [[maybe_unused]] const float* qs_row, uint32_t u_idx) {
  const int8_t* ar = qa_row + size_t(u_idx) * 32;
  MoeQ8Act x{*reinterpret_cast<const uint4*>(ar), *reinterpret_cast<const uint4*>(ar + 16), qd_row[size_t(u_idx)], {}};
  if constexpr (MINS) x.ds = *reinterpret_cast<const float2*>(qs_row + size_t(u_idx) * 2);
  return x;
}

template <class F, class Local>
__device__ __forceinline__ MoeDecodedCol moe_decode_unit(const Tables& T, const Local& local,
                                                         const typename F::Unit& unit_val,
                                                         [[maybe_unused]] uint32_t sc_word, int G) {
  static constexpr bool EXT_SCALE = !kNoExternalScale<F>;
  MoeDecodedCol d;
  F::unit_codes(T, local, unit_val, G, d.w);
  float sd0 = 0.f, sd1 = 0.f;
  if constexpr (EXT_SCALE) {
    sd0 = scale_bits<F>(sc_word);
    if constexpr (F::kScales > 1) sd1 = scale_bits<F>(sc_word >> 16);
  }
  F::unit_factors(unit_val, G, sd0, sd1, d.f, d.m);
  return d;
}

template <class F>
__device__ __forceinline__ void moe_dp4a_dot_one(const MoeDecodedCol& d, const MoeQ8Act& x, float& ac) {
  static constexpr int SUB = F::kSub;
  static constexpr bool MINS = F::kFlatRun != 0;
  int s0 = 0;
  s0 = __dp4a(int(d.w[0]), int(x.lo.x), s0);
  s0 = __dp4a(int(d.w[1]), int(x.lo.y), s0);
  s0 = __dp4a(int(d.w[2]), int(x.lo.z), s0);
  s0 = __dp4a(int(d.w[3]), int(x.lo.w), s0);
  int s1 = (SUB == 32) ? s0 : 0;
  s1 = __dp4a(int(d.w[4]), int(x.hi.x), s1);
  s1 = __dp4a(int(d.w[5]), int(x.hi.y), s1);
  s1 = __dp4a(int(d.w[6]), int(x.hi.z), s1);
  s1 = __dp4a(int(d.w[7]), int(x.hi.w), s1);
  if constexpr (SUB == 32) s0 = s1;
  ac = fmaf(float(s0), x.dx * d.f[0], ac);
  if constexpr (MINS) ac = fmaf(SUB == 16 ? x.ds.x : (x.ds.x + x.ds.y), d.m[0], ac);
  if constexpr (SUB == 16) {
    ac = fmaf(float(s1), x.dx * d.f[1], ac);
    if constexpr (MINS) ac = fmaf(x.ds.y, d.m[1], ac);
  }
}

template <class F, int BT, class Local>
__device__ __forceinline__ void moe_dp4a_accum_col_cached(const Tables& T, const Local& local,
                                                          const typename F::Unit& unit_val,
                                                          [[maybe_unused]] uint32_t sc_word, int G,
                                                          [[maybe_unused]] int nb, const MoeQ8Act (&xs)[BT],
                                                          float (&ac)[BT]) {
  const MoeDecodedCol d = moe_decode_unit<F>(T, local, unit_val, sc_word, G);
#pragma unroll
  for (int b = 0; b < BT; ++b) {
    if constexpr (BT > 2) {
      if (b >= nb) break;
    }
    moe_dp4a_dot_one<F>(d, xs[b], ac[b]);
  }
}

// Stream BT rows one row at a time (lo consumed before hi) against a decoded column pair (gate/up or col0/col1).
// Each row's Q8 block is loaded once per column pair and discarded immediately, preventing NVVM/ptxas from hoisting
// all BT rows (36-44 GPRs for BT=4) live across columns under the 64-reg (2 CTAs/SM) launch-bounds cap.
template <class F, int BT>
__device__ __forceinline__ void moe_dp4a_dot_pair(const MoeDecodedCol& d0, const MoeDecodedCol& d1,
                                                  const int8_t* const (&qa_base)[BT],
                                                  const float* const (&qd_base)[BT],
                                                  [[maybe_unused]] const float* const (&qs_base)[BT], int nb,
                                                  uint32_t u_idx, float (&ac0)[BT], float (&ac1)[BT]) {
  static constexpr int SUB = F::kSub;
  static constexpr bool MINS = F::kFlatRun != 0;
#pragma unroll
  for (int b = 0; b < BT; ++b) {
    if (b >= nb) break;
    const int8_t* ar = qa_base[b] + size_t(u_idx) * 32;
    const uint4 lo = *reinterpret_cast<const uint4*>(ar);
    int s0_0 = 0;
    s0_0 = __dp4a(int(d0.w[0]), int(lo.x), s0_0);
    s0_0 = __dp4a(int(d0.w[1]), int(lo.y), s0_0);
    s0_0 = __dp4a(int(d0.w[2]), int(lo.z), s0_0);
    s0_0 = __dp4a(int(d0.w[3]), int(lo.w), s0_0);
    int s1_0 = 0;
    s1_0 = __dp4a(int(d1.w[0]), int(lo.x), s1_0);
    s1_0 = __dp4a(int(d1.w[1]), int(lo.y), s1_0);
    s1_0 = __dp4a(int(d1.w[2]), int(lo.z), s1_0);
    s1_0 = __dp4a(int(d1.w[3]), int(lo.w), s1_0);

    const float dx = qd_base[b][size_t(u_idx)];
    if constexpr (SUB == 16) {
      ac0[b] = fmaf(float(s0_0), dx * d0.f[0], ac0[b]);
      ac1[b] = fmaf(float(s1_0), dx * d1.f[0], ac1[b]);
      if constexpr (MINS) {
        const float2 ds = *reinterpret_cast<const float2*>(qs_base[b] + size_t(u_idx) * 2);
        ac0[b] = fmaf(ds.x, d0.m[0], ac0[b]);
        ac1[b] = fmaf(ds.x, d1.m[0], ac1[b]);
      }
      const uint4 hi = *reinterpret_cast<const uint4*>(ar + 16);
      int s0_1 = 0;
      s0_1 = __dp4a(int(d0.w[4]), int(hi.x), s0_1);
      s0_1 = __dp4a(int(d0.w[5]), int(hi.y), s0_1);
      s0_1 = __dp4a(int(d0.w[6]), int(hi.z), s0_1);
      s0_1 = __dp4a(int(d0.w[7]), int(hi.w), s0_1);
      int s1_1 = 0;
      s1_1 = __dp4a(int(d1.w[4]), int(hi.x), s1_1);
      s1_1 = __dp4a(int(d1.w[5]), int(hi.y), s1_1);
      s1_1 = __dp4a(int(d1.w[6]), int(hi.z), s1_1);
      s1_1 = __dp4a(int(d1.w[7]), int(hi.w), s1_1);
      ac0[b] = fmaf(float(s0_1), dx * d0.f[1], ac0[b]);
      ac1[b] = fmaf(float(s1_1), dx * d1.f[1], ac1[b]);
      if constexpr (MINS) {
        const float2 ds = *reinterpret_cast<const float2*>(qs_base[b] + size_t(u_idx) * 2);
        ac0[b] = fmaf(ds.y, d0.m[1], ac0[b]);
        ac1[b] = fmaf(ds.y, d1.m[1], ac1[b]);
      }
    } else {
      const uint4 hi = *reinterpret_cast<const uint4*>(ar + 16);
      s0_0 = __dp4a(int(d0.w[4]), int(hi.x), s0_0);
      s0_0 = __dp4a(int(d0.w[5]), int(hi.y), s0_0);
      s0_0 = __dp4a(int(d0.w[6]), int(hi.z), s0_0);
      s0_0 = __dp4a(int(d0.w[7]), int(hi.w), s0_0);
      s1_0 = __dp4a(int(d1.w[4]), int(hi.x), s1_0);
      s1_0 = __dp4a(int(d1.w[5]), int(hi.y), s1_0);
      s1_0 = __dp4a(int(d1.w[6]), int(hi.z), s1_0);
      s1_0 = __dp4a(int(d1.w[7]), int(hi.w), s1_0);
      ac0[b] = fmaf(float(s0_0), dx * d0.f[0], ac0[b]);
      ac1[b] = fmaf(float(s1_0), dx * d1.f[0], ac1[b]);
      if constexpr (MINS) {
        const float2 ds = *reinterpret_cast<const float2*>(qs_base[b] + size_t(u_idx) * 2);
        const float ds_sum = ds.x + ds.y;
        ac0[b] = fmaf(ds_sum, d0.m[0], ac0[b]);
        ac1[b] = fmaf(ds_sum, d1.m[0], ac1[b]);
      }
    }
  }
}

// Fused gate|up (or gateless up with FLYX_MOE_RELU2) dp4a -> Q8 activation output for kMoeQ8OutType<F> types
// (32 cols/CTA = 1 Q8_0 group/CTA, I % 32 == 0; kNoLocalTable<F> uses 0 B LUT SMEM while 256-value kMoeDp4aTypes
// IQ3_XXS, IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS stage 1-4 KB Q8Local into static SMEM before pdl_wait()).  Zero-spill hybrid
// schedules across task widths (<= 64 regs/thread, 2 CTAs/SM for U == 1 and DIRECT_R1 gateless compact U == 2;
// 128 regs/thread for multi-row U > 1):
//   - BT == 1 (nb == 1, including DIRECT_R1 and multi-row nb == 1 tasks): 2-pass C = 1 (PASSES = 2).  For
//     units <= 32 * CACHE_U (K <= 2048 gated or MINS, K <= 3072 gateless non-MINS), row 0's per-lane Q8 activation
//     blocks stay in cached[CACHE_U] and are consumed directly in an unrolled loop (no copy/SEL, dead q8_a/d);
//     larger K streams row 0 on the fly without allocating cached[].
//   - BT == 2 (nb == 2): single-pass C = 2 (PASSES = 1), loading both rows' Q8 blocks once per u step with
//     opaque(u) keeping all row/weight base pointers warp-uniform in UR registers.  Under U == 1 (64-reg cap) gated
//     tiles use 2-slot column PING_PONG on compact units (!MINS && kUnitRegs <= 6) and 1-slot on wide/MINS units
//     (Q4_K, Q8_0); under U > 1 (128-reg cap) tiles keep full raw[U][NC] software pipelining.
//   - BT == 4 (nb == 3, 4): gateless (single-pass C = 2, U_EFF = 1) and gated U == 1 (2-pass C = 1) use pair-column
//     decode + moe_dp4a_dot_pair streaming one row at a time (lo before hi) with next-unit pair prefetch on compact
//     units so x[0..3] can never be CSE'd across columns (<= 51 peak GPRs, 0 spills, 2 CTAs/SM).  Gated U > 1
//     (128-reg cap) keeps single-pass C = 2 with 2-slot column PING_PONG (U_EFF = 1).
// All paths write padded s_act[BT][34] and share the 0-ULP Q8 quantization epilogue (reading pids from s_pids[BT]).
template <class F, int U, int BT, int WARPS, bool GATELESS = false, class Local = EmptyLocal>
__device__ __forceinline__ void moe_dp4a_tile_q8out(
    const Tables& T, const Local& local, const int8_t* q8_a, const float* q8_d, const float* q8_s,
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ D, const float* __restrict__ RS,
    const uint8_t* __restrict__ W_up, const uint16_t* __restrict__ D_up, const float* __restrict__ RS_up, int N_exp,
    int I, int K, int e, int nb, const int* s_pids, const int* rids_in, float situ_beta, float situ_linear_beta,
    MoeQ8Out q8_out, bool exact_situ, const MoeAct& mact, float (*s_act)[34]) {
  static_assert(WARPS == 16 && WARPS >= BT && kMoeQ8OutType<F>,
                "q8out CTA covers one 32-column Q8 group with 16 warps for kMoeQ8OutType<F>");
  static_assert(F::kValues % 32 == 0 && (32 % (F::kValues / 32) == 0), "q8out requires F::kValues / 32 to divide 32");
  static_assert(kNoExternalScale<F> || F::kScales <= 2, "q8out block_scales_word packs at most two 16-bit scales");
  static_assert(!MoeQ8Local<F>::kUses || sizeof(typename MoeQ8Local<F>::type) <= 4096,
                "q8out static Q8Local must fit 2 CTAs/SM");
  static constexpr int GROUPS = F::kValues / 32;
  static constexpr bool MINS = F::kFlatRun != 0;
  static constexpr bool EXT_SCALE = !kNoExternalScale<F>;
  static constexpr int kUnitRegs = (int(sizeof(typename F::Unit)) + 3) / 4 + (EXT_SCALE ? F::kScales : 0);

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int grp = int(blockIdx.y);
  const int col_base = grp * 32;
  const float rs = RS ? RS[e] : 1.f;
  [[maybe_unused]] const float rs_u = (!GATELESS && W_up) ? (RS_up ? RS_up[e] : 1.f) : rs;
  const int units = K >> 5;
  const size_t blocks = size_t(K / F::kValues);
  const int G = lane % GROUPS;
  const size_t q_row_stride = blocks * F::kStride;
  const size_t d_row_stride = blocks * F::kScales;

  const int8_t* qa_base[BT];
  const float* qd_base[BT];
  [[maybe_unused]] const float* qs_base[BT];
#pragma unroll
  for (int b = 0; b < BT; ++b) {
    const int rid = (BT == 1 || b < nb) ? rids_in[b] : 0;
    qa_base[b] = q8_a + size_t(rid) * K;
    qd_base[b] = q8_d + size_t(rid) * units;
    if constexpr (MINS) qs_base[b] = q8_s + size_t(rid) * units * 2;
    else qs_base[b] = nullptr;
  }

  auto load_unit = [&](typename F::Unit& dst, [[maybe_unused]] uint32_t& dst_sc, const uint8_t* wn_p,
                       const uint16_t* dn_p, uint32_t u_idx) {
    const size_t blk = size_t(u_idx / uint32_t(GROUPS));
    dst = block_unit<F>(wn_p, dn_p, blk, G);
    if constexpr (EXT_SCALE) dst_sc = block_scales_word<F>(wn_p, dn_p, blk);
  };

  if constexpr (BT == 1) {
    static constexpr int PASSES = 32 / WARPS;
    static_assert(WARPS * PASSES == 32 && PASSES == 2, "BT == 1 q8out uses 2-pass C = 1");
    static constexpr int NC = GATELESS ? 1 : 2;
    // Cache row 0's per-lane Q8 activation blocks in registers across both passes (K <= 2048 gated or MINS,
    // K <= 3072 gateless non-MINS so gateless U = 2 keeps <= 64 regs/thread under 2 CTAs/SM launch bounds).
    static constexpr int CACHE_U = (GATELESS && !MINS) ? 3 : 2;

    const size_t r0 = size_t(e) * N_exp + (col_base + warp);
    const uint8_t* wn[NC];
    const uint16_t* dn[NC];
    wn[0] = W + r0 * q_row_stride;
    dn[0] = D + r0 * d_row_stride;
    if constexpr (!GATELESS) {
      if (W_up) {
        wn[1] = W_up + r0 * q_row_stride;
        dn[1] = D_up + r0 * d_row_stride;
      } else {
        wn[1] = wn[0] + size_t(I) * q_row_stride;
        dn[1] = dn[0] + size_t(I) * d_row_stride;
      }
    }

    auto finish_pass = [&](int pass, const float (&acc)[NC]) {
      const int local_col = pass * WARPS + warp;
      const float g = warp_tree_sum(acc[0]) * rs;
      if constexpr (GATELESS) {
        if (lane == 0) s_act[0][local_col] = relu2(g, mact.b);  // mact RELU2's: b its limit
      } else {
        const float u_val = warp_tree_sum(acc[1]) * rs_u;
        if (lane == 0) {
          s_act[0][local_col] =
              moe_act_round<false>(mact, situ_beta, situ_linear_beta, g, u_val, e, col_base + local_col, I, exact_situ);
        }
      }
      if (pass + 1 < PASSES) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
          wn[c] += size_t(WARPS) * q_row_stride;
          dn[c] += size_t(WARPS) * d_row_stride;
        }
      }
    };

    if (units <= 32 * CACHE_U) {
      MoeQ8Act cached[CACHE_U];
#pragma unroll
      for (int ci = 0; ci < CACHE_U; ++ci) {
        if (lane + 32 * ci < units)
          cached[ci] = moe_load_q8_act<MINS>(qa_base[0], qd_base[0], qs_base[0], uint32_t(lane + 32 * ci));
      }

      static constexpr int U_CACHED = U < CACHE_U ? U : CACHE_U;
#pragma unroll 1
      for (int pass = 0; pass < PASSES; ++pass) {
        typename F::Unit raw[U_CACHED][NC];
        [[maybe_unused]] uint32_t sc[EXT_SCALE ? U_CACHED : 1][EXT_SCALE ? NC : 1]{};
#pragma unroll
        for (int i = 0; i < U_CACHED; ++i) {
          if (lane + 32 * i < units) {
            const uint32_t u_i = uint32_t(lane + 32 * i);
#pragma unroll
            for (int c = 0; c < NC; ++c)
              load_unit(raw[i][c], sc[EXT_SCALE ? i : 0][EXT_SCALE ? c : 0], wn[c], dn[c], u_i);
          }
        }

        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.f;

        static_assert(CACHE_U == 2 || CACHE_U == 3, "BT == 1 cached-act fast path expects CACHE_U in {2, 3}");
        auto step = [&](auto ci_tag) {
          constexpr int CI = decltype(ci_tag)::value;
          if (lane + 32 * CI < units) {
            constexpr int slot = CI % U_CACHED;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
              uint32_t sc_w = 0u;
              if constexpr (EXT_SCALE) sc_w = sc[slot][c];
              const MoeDecodedCol d = moe_decode_unit<F>(T, local, raw[slot][c], sc_w, G);
              moe_dp4a_dot_one<F>(d, cached[CI], acc[c]);
            }
            if constexpr (CI + U_CACHED < CACHE_U) {
              if (lane + 32 * (CI + U_CACHED) < units) {
                const uint32_t u_n = uint32_t(lane + 32 * (CI + U_CACHED));
#pragma unroll
                for (int c = 0; c < NC; ++c)
                  load_unit(raw[slot][c], sc[EXT_SCALE ? slot : 0][EXT_SCALE ? c : 0], wn[c], dn[c], u_n);
              }
            }
          }
        };
        step(std::integral_constant<int, 0>{});
        step(std::integral_constant<int, 1>{});
        if constexpr (CACHE_U > 2) step(std::integral_constant<int, 2>{});
        finish_pass(pass, acc);
      }
    } else {
#pragma unroll 1
      for (int pass = 0; pass < PASSES; ++pass) {
        typename F::Unit raw[U][NC];
        [[maybe_unused]] uint32_t sc[EXT_SCALE ? U : 1][EXT_SCALE ? NC : 1]{};
#pragma unroll
        for (int i = 0; i < U; ++i) {
          if (lane + 32 * i < units) {
            const uint32_t u_i = uint32_t(opaque(lane + 32 * i));
#pragma unroll
            for (int c = 0; c < NC; ++c)
              load_unit(raw[i][c], sc[EXT_SCALE ? i : 0][EXT_SCALE ? c : 0], wn[c], dn[c], u_i);
          }
        }

        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.f;

        for (int u0 = lane; u0 < units; u0 += 32 * U) {
#pragma unroll
          for (int i = 0; i < U; ++i) {
            const int u = u0 + 32 * i;
            if (u >= units) break;
            const uint32_t u_op = uint32_t(opaque(u));
            const MoeQ8Act x = moe_load_q8_act<MINS>(qa_base[0], qd_base[0], qs_base[0], u_op);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
              uint32_t sc_w = 0u;
              if constexpr (EXT_SCALE) sc_w = sc[i][c];
              const MoeDecodedCol d = moe_decode_unit<F>(T, local, raw[i][c], sc_w, G);
              moe_dp4a_dot_one<F>(d, x, acc[c]);
            }
            if (u + 32 * U < units) {
              const uint32_t u_n = uint32_t(opaque(u + 32 * U));
#pragma unroll
              for (int c = 0; c < NC; ++c)
                load_unit(raw[i][c], sc[EXT_SCALE ? i : 0][EXT_SCALE ? c : 0], wn[c], dn[c], u_n);
            }
          }
        }
        finish_pass(pass, acc);
      }
    }
  } else if constexpr (BT == 4 && (GATELESS || U == 1)) {
    // Pair-streaming K-loop: decode 2 columns (gate+up for gated 2-pass C=1; col0+col1 for gateless single-pass C=2)
    // and stream BT=4 rows one at a time (lo consumed before hi).  Each row's Q8 block is loaded once per column pair
    // and discarded immediately, preventing NVVM/ptxas from CSE-hoisting x[0..3] across columns (<= 51 GPRs, 0 spills).
    static constexpr int PASSES = GATELESS ? 1 : 2;
    static constexpr bool PREFETCH_PAIR = !MINS && (kUnitRegs <= 6);

    const size_t r0 = size_t(e) * N_exp + (col_base + (GATELESS ? 2 * warp : warp));
    const uint8_t* wn0 = W + r0 * q_row_stride;
    const uint16_t* dn0 = D + r0 * d_row_stride;
    const uint8_t* wn1;
    const uint16_t* dn1;
    if constexpr (GATELESS) {
      wn1 = wn0 + q_row_stride;
      dn1 = dn0 + d_row_stride;
    } else {
      if (W_up) {
        wn1 = W_up + r0 * q_row_stride;
        dn1 = D_up + r0 * d_row_stride;
      } else {
        wn1 = wn0 + size_t(I) * q_row_stride;
        dn1 = dn0 + size_t(I) * d_row_stride;
      }
    }

#pragma unroll 1
    for (int pass = 0; pass < PASSES; ++pass) {
      float acc0[BT], acc1[BT];
#pragma unroll
      for (int b = 0; b < BT; ++b) acc0[b] = 0.f, acc1[b] = 0.f;

      typename F::Unit raw0{}, raw1{};
      [[maybe_unused]] uint32_t sc0 = 0u, sc1 = 0u;
      if constexpr (PREFETCH_PAIR) {
        if (lane < units) {
          const uint32_t u_init = uint32_t(opaque(lane));
          load_unit(raw0, sc0, wn0, dn0, u_init);
          load_unit(raw1, sc1, wn1, dn1, u_init);
        }
      }

      for (int u = lane; u < units; u += 32) {
        const uint32_t u_op = uint32_t(opaque(u));
        if constexpr (!PREFETCH_PAIR) {
          load_unit(raw0, sc0, wn0, dn0, u_op);
          load_unit(raw1, sc1, wn1, dn1, u_op);
        }
        const MoeDecodedCol d0 = moe_decode_unit<F>(T, local, raw0, sc0, G);
        const MoeDecodedCol d1 = moe_decode_unit<F>(T, local, raw1, sc1, G);
        if constexpr (PREFETCH_PAIR) {
          if (u + 32 < units) {
            const uint32_t u_n = uint32_t(opaque(u + 32));
            load_unit(raw0, sc0, wn0, dn0, u_n);
            load_unit(raw1, sc1, wn1, dn1, u_n);
          }
        }
        moe_dp4a_dot_pair<F, BT>(d0, d1, qa_base, qd_base, qs_base, nb, u_op, acc0, acc1);
      }

      if constexpr (GATELESS) {
        float my_g = 0.f;
#pragma unroll
        for (int b = 0; b < BT; ++b) {
          if (b >= nb) break;
          const float g0 = warp_tree_sum(acc0[b]) * rs;
          const float g1 = warp_tree_sum(acc1[b]) * rs;
          if (lane == 2 * b) my_g = g0;
          if (lane == 2 * b + 1) my_g = g1;
        }
        if (lane < nb * 2) s_act[lane >> 1][2 * warp + (lane & 1)] = relu2(my_g, mact.b);
      } else {
        float my_g = 0.f, my_u = 0.f;
#pragma unroll
        for (int b = 0; b < BT; ++b) {
          if (b >= nb) break;
          const float g = warp_tree_sum(acc0[b]) * rs;
          const float u_val = warp_tree_sum(acc1[b]) * rs_u;
          if (lane == b) my_g = g, my_u = u_val;
        }
        if (lane < nb) {
          const int local_col = pass * WARPS + warp;
          s_act[lane][local_col] = moe_act_round<false>(mact, situ_beta, situ_linear_beta, my_g, my_u, e,
                                                        col_base + local_col, I, exact_situ);
        }
        if (pass + 1 < PASSES) {
          wn0 += size_t(WARPS) * q_row_stride;
          dn0 += size_t(WARPS) * d_row_stride;
          wn1 += size_t(WARPS) * q_row_stride;
          dn1 += size_t(WARPS) * d_row_stride;
        }
      }
    }
  } else {
    static constexpr int C = 32 / WARPS;
    static_assert(WARPS * C == 32 && C == 2, "BT >= 2 single-pass q8out uses C = 2");
    static constexpr int NC = GATELESS ? C : 2 * C;
    static constexpr int U_EFF = (BT == 4) ? 1 : U;
    // Under U == 1 (64-reg cap, 2 CTAs/SM), gated BT == 2 uses 2-slot column PING_PONG on compact non-MINS units
    // (<= 6 regs/col: NVFP4, Q4_0, IQ4_NL, Q5_0) and 1-slot on wide/MINS units (Q4_K, Q8_0), while U > 1 (128-reg
    // cap) keeps PING_PONG on BT == 4 (U_EFF == 1) and full raw[U][NC] pipelining on BT == 2.
    static constexpr bool SINGLE_SLOT = !GATELESS && (U == 1) && (MINS || kUnitRegs > 6);
    static constexpr bool PING_PONG = !GATELESS && (U_EFF == 1) && !SINGLE_SLOT;

    const size_t r0 = size_t(e) * N_exp + (col_base + C * warp);
    const uint8_t* wn[NC];
    const uint16_t* dn[NC];
#pragma unroll
    for (int c = 0; c < C; ++c) {
      wn[c] = W + (r0 + c) * q_row_stride;
      dn[c] = D + (r0 + c) * d_row_stride;
      if constexpr (!GATELESS) {
        if (W_up) {
          wn[C + c] = W_up + (r0 + c) * q_row_stride;
          dn[C + c] = D_up + (r0 + c) * d_row_stride;
        } else {
          wn[C + c] = wn[c] + size_t(I) * q_row_stride;
          dn[C + c] = dn[c] + size_t(I) * d_row_stride;
        }
      }
    }

    float acc[NC][BT];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
      for (int b = 0; b < BT; ++b) acc[c][b] = 0.f;

    auto load_xs = [&](MoeQ8Act (&xs)[BT], uint32_t u_op) {
#pragma unroll
      for (int b = 0; b < BT; ++b) {
        if constexpr (BT > 2) {
          if (b >= nb) break;
        }
        xs[b] = moe_load_q8_act<MINS>(qa_base[b], qd_base[b], qs_base[b], u_op);
      }
    };

    if constexpr (SINGLE_SLOT) {
      static_assert(NC == 4 && U_EFF == 1, "single-slot covers 4 gated columns with U_EFF == 1");
      for (int u = lane; u < units; u += 32) {
        const uint32_t u_op = uint32_t(opaque(u));
        MoeQ8Act xs[BT];
        load_xs(xs, u_op);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
          typename F::Unit raw_c{};
          [[maybe_unused]] uint32_t sc_c = 0u;
          load_unit(raw_c, sc_c, wn[c], dn[c], u_op);
          moe_dp4a_accum_col_cached<F, BT>(T, local, raw_c, sc_c, G, nb, xs, acc[c]);
        }
      }
    } else if constexpr (PING_PONG) {
      static_assert(NC == 4 && U_EFF == 1, "column ping-pong covers 4 gated columns with U_EFF == 1");
      typename F::Unit raw0{}, raw1{};
      [[maybe_unused]] uint32_t sc0 = 0u, sc1 = 0u;
      if (lane < units) {
        const uint32_t u_init = uint32_t(opaque(lane));
        load_unit(raw0, sc0, wn[0], dn[0], u_init);
        load_unit(raw1, sc1, wn[1], dn[1], u_init);
      }
      for (int u = lane; u < units; u += 32) {
        const uint32_t u_op = uint32_t(opaque(u));
        MoeQ8Act xs[BT];
        load_xs(xs, u_op);

        moe_dp4a_accum_col_cached<F, BT>(T, local, raw0, sc0, G, nb, xs, acc[0]);
        load_unit(raw0, sc0, wn[2], dn[2], u_op);

        moe_dp4a_accum_col_cached<F, BT>(T, local, raw1, sc1, G, nb, xs, acc[1]);
        load_unit(raw1, sc1, wn[3], dn[3], u_op);

        moe_dp4a_accum_col_cached<F, BT>(T, local, raw0, sc0, G, nb, xs, acc[2]);
        if (u + 32 < units) load_unit(raw0, sc0, wn[0], dn[0], uint32_t(opaque(u + 32)));

        moe_dp4a_accum_col_cached<F, BT>(T, local, raw1, sc1, G, nb, xs, acc[3]);
        if (u + 32 < units) load_unit(raw1, sc1, wn[1], dn[1], uint32_t(opaque(u + 32)));
      }
    } else {
      typename F::Unit raw[U_EFF][NC];
      [[maybe_unused]] uint32_t sc[EXT_SCALE ? U_EFF : 1][EXT_SCALE ? NC : 1]{};
#pragma unroll
      for (int i = 0; i < U_EFF; ++i) {
        if (lane + 32 * i < units) {
          const uint32_t u_i = uint32_t(opaque(lane + 32 * i));
#pragma unroll
          for (int c = 0; c < NC; ++c)
            load_unit(raw[i][c], sc[EXT_SCALE ? i : 0][EXT_SCALE ? c : 0], wn[c], dn[c], u_i);
        }
      }

      for (int u0 = lane; u0 < units; u0 += 32 * U_EFF) {
#pragma unroll
        for (int i = 0; i < U_EFF; ++i) {
          const int u = u0 + 32 * i;
          if (u >= units) break;
          const uint32_t u_op = uint32_t(opaque(u));
          MoeQ8Act xs[BT];
          load_xs(xs, u_op);
#pragma unroll
          for (int c = 0; c < NC; ++c) {
            uint32_t sc_w = 0u;
            if constexpr (EXT_SCALE) sc_w = sc[i][c];
            moe_dp4a_accum_col_cached<F, BT>(T, local, raw[i][c], sc_w, G, nb, xs, acc[c]);
            if (u + 32 * U_EFF < units) {
              const uint32_t u_n = uint32_t(opaque(u + 32 * U_EFF));
              load_unit(raw[i][c], sc[EXT_SCALE ? i : 0][EXT_SCALE ? c : 0], wn[c], dn[c], u_n);
            }
          }
        }
      }
    }

    // Parallel epilogue: warp_tree_sum broadcasts bit-identical reduced sums to every lane; lanes 0 .. nb*C - 1
    // capture their (b, c) pair and evaluate the activation in one parallel warp step into padded s_act[BT][34].
    float my_g = 0.f;
    [[maybe_unused]] float my_u = 0.f;
#pragma unroll
    for (int b = 0; b < BT; ++b) {
      if constexpr (BT > 2) {
        if (b >= nb) break;
      }
#pragma unroll
      for (int c = 0; c < C; ++c) {
        const float g = warp_tree_sum(acc[c][b]) * rs;
        if (lane == b * C + c) my_g = g;
        if constexpr (!GATELESS) {
          const float u_val = warp_tree_sum(acc[C + c][b]) * rs_u;
          if (lane == b * C + c) my_u = u_val;
        }
      }
    }
    if (lane < nb * C) {
      const int b = lane >> 1;
      const int c = lane & 1;
      const int local_col = C * warp + c;
      if constexpr (GATELESS) {
        s_act[b][local_col] = relu2(my_g, mact.b);  // mact RELU2's: b its limit
      } else {
        s_act[b][local_col] = moe_act_round<false>(mact, situ_beta, situ_linear_beta, my_g, my_u, e,
                                                   col_base + local_col, I, exact_situ);
      }
    }
  }
  __syncthreads();

  if (warp < nb) {
    const int pid = s_pids[warp];
    const int i_units = I >> 5;
    const float v = s_act[warp][lane];
    float mx = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float dg = mx / 127.f;
    const int q = q8_of(v, dg);
    q8_out.q8_a[size_t(pid) * I + col_base + lane] = int8_t(q);
    if (lane == 0) q8_out.q8_d[size_t(pid) * i_units + grp] = dg;
    if (q8_out.q8_s) {
      int s16 = q;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) s16 += __shfl_xor_sync(0xffffffffu, s16, o);
      if ((lane & 15) == 0) q8_out.q8_s[(size_t(pid) * i_units + grp) * 2 + (lane >> 4)] = dg * float(s16);
    }
  }
}

template <class F, bool DIRECT_R1, int U, bool GATELESS, class Local>
__device__ __forceinline__ void moe_dp4a_q8out_body(
    const Tables& T, const Local& local, const int8_t* q8_a, const float* q8_d, const float* q8_s,
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ D, const float* __restrict__ RS,
    const uint8_t* __restrict__ W_up, const uint16_t* __restrict__ D_up, const float* __restrict__ RS_up, int N_exp,
    int I, int K, const int* eidx, const MoeTask* tasks, const int* n_tasks, const int* pairs, int top_k,
    float situ_beta, float situ_linear_beta, MoeQ8Out q8_out, int exact_situ, int bank_first, int bank_count,
    MoeAct mact, ExpertGroupTable gt, ExpertGroupTable gt_up, float (*s_act)[34], int* s_pids) {
  constexpr int BT = DIRECT_R1 ? 1 : 4;
  constexpr int WARPS = 16;
  if constexpr (DIRECT_R1) {
    const int by = int(blockIdx.x);
    int e = eidx[by];
    if (e < 0) return;
    if (bank_count > 0) {
      e -= bank_first;
      if (e < 0 || e >= bank_count) return;
    }
    if (threadIdx.x == 0) s_pids[0] = by;
    const int rids[1] = {0};
    resolve_expert_group_gu<false, !GATELESS>(gt, gt_up, e, W, D, RS, W_up, D_up, RS_up, mact, I);
    moe_dp4a_tile_q8out<F, U, 1, WARPS, GATELESS>(T, local, q8_a, q8_d, q8_s, W, D, RS, W_up, D_up, RS_up, N_exp, I, K,
                                                  e, 1, s_pids, rids, situ_beta, situ_linear_beta, q8_out,
                                                  exact_situ != 0, mact, s_act);
  } else {
    const int tid_y = int(blockIdx.x);
    if (tid_y >= *n_tasks) return;
    const MoeTask tk = tasks[tid_y];
    int e = tk.expert;
    const int nb = tk.nb;
    if (int(threadIdx.x) < nb) s_pids[threadIdx.x] = pairs[tk.p0 + int(threadIdx.x)];
    resolve_expert_group_gu<false, !GATELESS>(gt, gt_up, e, W, D, RS, W_up, D_up, RS_up, mact, I);
    if (nb == 1) {
      const int rids[1] = {pairs[tk.p0] / top_k};
      moe_dp4a_tile_q8out<F, U, 1, WARPS, GATELESS>(T, local, q8_a, q8_d, q8_s, W, D, RS, W_up, D_up, RS_up, N_exp, I,
                                                    K, e, 1, s_pids, rids, situ_beta, situ_linear_beta, q8_out,
                                                    exact_situ != 0, mact, s_act);
      return;
    }
    if (nb == 2) {
      const int rids[2] = {pairs[tk.p0] / top_k, pairs[tk.p0 + 1] / top_k};
      moe_dp4a_tile_q8out<F, U, 2, WARPS, GATELESS>(T, local, q8_a, q8_d, q8_s, W, D, RS, W_up, D_up, RS_up, N_exp, I,
                                                    K, e, 2, s_pids, rids, situ_beta, situ_linear_beta, q8_out,
                                                    exact_situ != 0, mact, s_act);
      return;
    }
    int rids[BT];
#pragma unroll
    for (int b = 0; b < BT; ++b) rids[b] = b < nb ? (pairs[tk.p0 + b] / top_k) : 0;
    moe_dp4a_tile_q8out<F, U, BT, WARPS, GATELESS>(T, local, q8_a, q8_d, q8_s, W, D, RS, W_up, D_up, RS_up, N_exp, I,
                                                   K, e, nb, s_pids, rids, situ_beta, situ_linear_beta, q8_out,
                                                   exact_situ != 0, mact, s_act);
  }
}

// Producer-written pointers (q8_a, q8_d, q8_s, eidx, tasks, n_tasks, pairs) intentionally omit __restrict__ and __ldg
// (device.cuh PDL Rule 5).  When MoeQ8Local<F>::kUses, immutable Q8 LUTs are staged into static SMEM before pdl_wait()
// so the fill overlaps the upstream router/grouping/staging kernel via PDL.  pdl_wait() precedes pdl_trigger() so the
// downstream half-warp down kernel never reads stale eidx or tasks.
template <class F, bool DIRECT_R1, int U = 1, bool GATELESS = false>
__global__ void __launch_bounds__(32 * 16,
                                  (U == 1 || (DIRECT_R1 && GATELESS && sizeof(typename F::Unit) <= 20)) ? 2 : 1)
    k_moe_blocks_q8_dp4a_q8out(Tables T, const int8_t* q8_a, const float* q8_d, const float* q8_s,
                               const uint8_t* __restrict__ W, const uint16_t* __restrict__ D,
                               const float* __restrict__ RS, const uint8_t* __restrict__ W_up,
                               const uint16_t* __restrict__ D_up, const float* __restrict__ RS_up, int N_exp, int I,
                               int K, const int* eidx, const MoeTask* tasks, const int* n_tasks, const int* pairs,
                               int top_k, float situ_beta, float situ_linear_beta, MoeQ8Out q8_out, int exact_situ,
                               int bank_first, int bank_count, MoeAct mact, ExpertGroupTable gt,
                               ExpertGroupTable gt_up) {
  static_assert(kMoeQ8OutType<F>, "k_moe_blocks_q8_dp4a_q8out requires kMoeQ8OutType<F>");
  constexpr int BT = DIRECT_R1 ? 1 : 4;
  __shared__ float s_act[BT][34];
  __shared__ int s_pids[BT];
  if constexpr (MoeQ8Local<F>::kUses) {
    __shared__ typename MoeQ8Local<F>::type s_local;
    MoeQ8Local<F>::fill(T, s_local);
    __syncthreads();
    pdl_wait();
    pdl_trigger();
    moe_dp4a_q8out_body<F, DIRECT_R1, U, GATELESS>(T, s_local, q8_a, q8_d, q8_s, W, D, RS, W_up, D_up, RS_up, N_exp, I,
                                                   K, eidx, tasks, n_tasks, pairs, top_k, situ_beta, situ_linear_beta,
                                                   q8_out, exact_situ, bank_first, bank_count, mact, gt, gt_up, s_act,
                                                   s_pids);
  } else {
    pdl_wait();
    pdl_trigger();
    const EmptyLocal local{};
    moe_dp4a_q8out_body<F, DIRECT_R1, U, GATELESS>(T, local, q8_a, q8_d, q8_s, W, D, RS, W_up, D_up, RS_up, N_exp, I, K,
                                                   eidx, tasks, n_tasks, pairs, top_k, situ_beta, situ_linear_beta,
                                                   q8_out, exact_situ, bank_first, bank_count, mact, gt, gt_up, s_act,
                                                   s_pids);
  }
}

// ---- Half-warp down tile (K <= 512: at most 16 units a column) ------------------------------
// moe_dp4a_tile's lane l takes units l, l + 32, ...: where K <= 512 lane l < 16 one unit and lanes 16..31 none, so half
// of every warp idles and its xor-16 step adds a tree of +0.f to lanes 0..15's sums.  Here a warp takes 2 C columns,
// C a half: lane l of a half takes unit l (block l / GROUPS, group l % GROUPS) with moe_dp4a_tile's codes, factors,
// dp4a and fmaf (the same order, a row's sum alone as in every tile), then half_warp_tree_sum, the full tree's bits.
// Default (original config): C = 2 on 32-value blocks without shared tables (Q4_0, Q5_0, Q8_0, IQ4_NL, NVFP4).
// Also supports C in {1, 2, 4} via per-SKU [rules] moe_down `half = 1|2|4` (compiled per arch/band reachability
// in release builds, tables::kReachMoeDownHalf) or moe_down_half in {1, 2, 4} across those types and 256-value
// kMoeDp4aTypes (Q4_K, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S) whose block/shuffle groups (<= 8 lanes) stay inside
// each 16-lane half-warp.
template <class F, int C, int BT, int WARPS, bool PDL_PRELOAD = false, class Local = EmptyLocal>
__device__ __forceinline__ void moe_dp4a_tile_half(const Tables& T, const Local& local, const int8_t* q8_a,
                                                   const float* q8_d, const float* q8_s,
                                                   const uint8_t* __restrict__ W, const uint16_t* __restrict__ D,
                                                   const float* __restrict__ RS, int N_exp, int K, int e, int nb,
                                                   const int* pids, float* __restrict__ out, int ld_out) {
  static constexpr int GROUPS = F::kValues / 32, SUB = F::kSub;
  static constexpr bool MINS = F::kFlatRun != 0;
  static constexpr bool EXT_SCALE = !kNoExternalScale<F>;
  static constexpr int CS = (BT > 1 && C > 2) ? 2 : C;
  static_assert(16 % GROUPS == 0, "half-warp requires F::kValues / 32 to divide 16");
  static_assert(C % CS == 0, "moe_dp4a_tile_half sub-chunk must divide C");

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int half = lane >> 4, hlane = lane & 15;
  const int warp_col0 = (int(blockIdx.y) * WARPS + warp) * (2 * C);
  const int col0 = warp_col0 + half * C;
  const int units = K >> 5;
  const size_t blocks = size_t(K / F::kValues);
  const int G = hlane % GROUPS;
  const size_t blk = size_t(hlane / GROUPS);
  const float rs = RS ? RS[e] : 1.f;

  struct HalfChunk {
    typename F::Unit raw[CS];
    uint32_t d0[EXT_SCALE ? CS : 1];
    uint32_t d1[EXT_SCALE && F::kScales > 1 ? CS : 1];
  };

  auto load_into = [&](int cg, HalfChunk& dst) {
#pragma unroll
    for (int c = 0; c < CS; ++c) {
      const int n0 = min(col0 + cg + c, N_exp - 1);
      const size_t r0 = size_t(e) * N_exp + n0;
      const uint8_t* wn = W + r0 * blocks * F::kStride;
      const uint16_t* dn = D + r0 * blocks * F::kScales;
      dst.raw[c] = block_unit<F>(wn, dn, blk, G);
      if constexpr (EXT_SCALE) {
        dst.d0[c] = block_scales<F>(wn, dn, blk)[0];
        if constexpr (F::kScales > 1) dst.d1[c] = block_scales<F>(wn, dn, blk)[1];
      }
    }
  };

  [[maybe_unused]] std::conditional_t<PDL_PRELOAD, HalfChunk, EmptyLocal> pre;
  if constexpr (PDL_PRELOAD) {
    if (warp_col0 < N_exp && hlane < units) load_into(0, pre);
    pdl_wait();
    pdl_trigger();
  }
  if (warp_col0 >= N_exp) return;  // the whole warp: every lane that stays takes the shuffles below

  struct Activation {
    uint4 lo, hi;
    float dx;
    float2 ds;
  };
  Activation xs[BT];
  if (hlane < units) {
    const int u = hlane;
#pragma unroll
    for (int b = 0; b < BT; ++b) {
      if (b >= nb) break;
      const int rid = pids[b];
      const size_t group = size_t(rid) * units + u;
      const int8_t* ar = q8_a + size_t(rid) * K + size_t(u) * 32;
      xs[b] = {*reinterpret_cast<const uint4*>(ar), *reinterpret_cast<const uint4*>(ar + 16), q8_d[group], {}};
      if constexpr (MINS) xs[b].ds = *reinterpret_cast<const float2*>(q8_s + group * 2);
    }
  }

  auto run_chunk = [&](int cg, const HalfChunk& cur) {
    float acc[BT][CS];
#pragma unroll
    for (int b = 0; b < BT; ++b)
#pragma unroll
      for (int c = 0; c < CS; ++c) acc[b][c] = 0.f;

    if (hlane < units) {  // a lane past K's units keeps +0.f sums, as moe_dp4a_tile's lanes past them do
#pragma unroll
      for (int c = 0; c < CS; ++c) {
        uint32_t w[8];
        float f[2], m[2];
        F::unit_codes(T, local, cur.raw[c], G, w);
        float sd0 = 0.f, sd1 = 0.f;
        if constexpr (EXT_SCALE) {
          sd0 = scale_bits<F>(cur.d0[c]);
          if constexpr (F::kScales > 1) sd1 = scale_bits<F>(cur.d1[c]);
        }
        F::unit_factors(cur.raw[c], G, sd0, sd1, f, m);
#pragma unroll
        for (int b = 0; b < BT; ++b) {
          if (b >= nb) break;
          const Activation& x = xs[b];
          int s0 = 0;
          s0 = __dp4a(int(w[0]), int(x.lo.x), s0);
          s0 = __dp4a(int(w[1]), int(x.lo.y), s0);
          s0 = __dp4a(int(w[2]), int(x.lo.z), s0);
          s0 = __dp4a(int(w[3]), int(x.lo.w), s0);
          int s1 = (SUB == 32) ? s0 : 0;
          s1 = __dp4a(int(w[4]), int(x.hi.x), s1);
          s1 = __dp4a(int(w[5]), int(x.hi.y), s1);
          s1 = __dp4a(int(w[6]), int(x.hi.z), s1);
          s1 = __dp4a(int(w[7]), int(x.hi.w), s1);
          if constexpr (SUB == 32) s0 = s1;
          float& ac = acc[b][c];
          ac = fmaf(float(s0), x.dx * f[0], ac);
          if constexpr (MINS) ac = fmaf(SUB == 16 ? x.ds.x : (x.ds.x + x.ds.y), m[0], ac);
          if constexpr (SUB == 16) {
            ac = fmaf(float(s1), x.dx * f[1], ac);
            if constexpr (MINS) ac = fmaf(x.ds.y, m[1], ac);
          }
        }
      }
    }

#pragma unroll
    for (int b = 0; b < BT; ++b) {
      if (b >= nb) break;
      const size_t out_row = size_t(pids[b]) * ld_out;
#pragma unroll
      for (int c = 0; c < CS; ++c) {
        const float g = half_warp_tree_sum(acc[b][c]) * rs;
        if (hlane == 0 && col0 + cg + c < N_exp) out[out_row + col0 + cg + c] = g;
      }
    }
  };

  if constexpr (PDL_PRELOAD) {
    run_chunk(0, pre);
  }
  constexpr int kCgStart = PDL_PRELOAD ? CS : 0;
  if constexpr (kCgStart < C) {
#pragma unroll
    for (int cg = kCgStart; cg < C; cg += CS) {
      HalfChunk cur;
      if (hlane < units) load_into(cg, cur);
      run_chunk(cg, cur);
    }
  }
}

template <class F, bool DIRECT_R1, int C, bool PDL_PRELOAD, class Local>
__device__ __forceinline__ void moe_dp4a_half_body(const Tables& T, const Local& local, const int8_t* q8_a,
                                                   const float* q8_d, const float* q8_s, const uint8_t* __restrict__ W,
                                                   const uint16_t* __restrict__ D, const float* __restrict__ RS,
                                                   int N_exp, int K, int e, const MoeTask& tk, int pid_r1,
                                                   const int* pairs, float* __restrict__ out, int ld_out) {
  constexpr int WARPS = kNoLocalTable<F> && DIRECT_R1 ? 4 : kMoeDp4aWarps;
  (void)tk;
  (void)pid_r1;
  if constexpr (DIRECT_R1) {
    moe_dp4a_tile_half<F, C, 1, WARPS, PDL_PRELOAD>(T, local, q8_a, q8_d, q8_s, W, D, RS, N_exp, K, e, 1, &pid_r1, out,
                                                    ld_out);
  } else {
    const int nb = tk.nb;
    if (nb == 1) {
      const int pid = pairs[tk.p0];
      moe_dp4a_tile_half<F, C, 1, WARPS, PDL_PRELOAD>(T, local, q8_a, q8_d, q8_s, W, D, RS, N_exp, K, e, 1, &pid, out,
                                                      ld_out);
      return;
    }
    if (nb == 2) {
      const int pids2[2] = {pairs[tk.p0], pairs[tk.p0 + 1]};
      moe_dp4a_tile_half<F, C, 2, WARPS, PDL_PRELOAD>(T, local, q8_a, q8_d, q8_s, W, D, RS, N_exp, K, e, 2, pids2, out,
                                                      ld_out);
      return;
    }
    constexpr int BT = 4;
    int pids[BT];
#pragma unroll
    for (int b = 0; b < BT; ++b) pids[b] = b < nb ? pairs[tk.p0 + b] : 0;
    moe_dp4a_tile_half<F, C, BT, WARPS, PDL_PRELOAD>(T, local, q8_a, q8_d, q8_s, W, D, RS, N_exp, K, e, nb, pids, out,
                                                     ld_out);
  }
}

// The down projection's half-warp tile where K <= 512 (launch_dp4a_q8): grid (pairs or tasks, column groups of
// WARPS x 2 C), as k_moe_blocks_q8_dp4a's tables-free instances; a down pair's staged row is the pair itself.
// PDL_PRELOAD: tasks/pairs/eidx were written before the immediately preceding gate|up or q8-stage kernel, so the
// CTA resolves its expert and issues the first CS columns' W/D/RS loads into registers before pdl_wait().
template <class F, bool DIRECT_R1, int C, bool PDL_PRELOAD = false>
__global__ void __launch_bounds__(32 * (kNoLocalTable<F> && DIRECT_R1 ? 4 : kMoeDp4aWarps))
    k_moe_blocks_q8_dp4a_half(Tables T, const int8_t* q8_a, const float* q8_d, const float* q8_s,
                              const uint8_t* __restrict__ W, const uint16_t* __restrict__ D,
                              const float* __restrict__ RS, int N_exp, int K, const int* eidx, const MoeTask* tasks,
                              const int* n_tasks, const int* pairs, float* __restrict__ out, int ld_out,
                              int bank_first, int bank_count, ExpertGroupTable gt) {
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  if constexpr (!moe_dp4a_half_kernel_active<F, C, DIRECT_R1>(__CUDA_ARCH__ / 10)) {
    __trap();
  } else {
#endif
  if constexpr (!PDL_PRELOAD) {
    pdl_wait();
    pdl_trigger();
  }
  auto done_early = [&]() {
    if constexpr (PDL_PRELOAD) {
      pdl_wait();
      pdl_trigger();
    }
  };
  int e = 0, pid_r1 = 0;
  MoeTask tk{};
  if constexpr (DIRECT_R1) {
    pid_r1 = int(blockIdx.x);
    e = eidx[pid_r1];
    if (e < 0) {
      done_early();
      return;  // a pair the hybrid cold experts hand the CPU (hybrid_publish)
    }
    if (bank_count > 0) {
      e -= bank_first;
      if (e < 0 || e >= bank_count) {
        done_early();
        return;
      }
    }
  } else {
    const int task = int(blockIdx.x);
    if (task >= *n_tasks) {
      done_early();
      return;
    }
    tk = tasks[task];
    e = tk.expert;
  }
  resolve_expert_group(gt, e, W, D, RS);
  if constexpr (kNoLocalTable<F>) {
    const EmptyLocal local{};
    moe_dp4a_half_body<F, DIRECT_R1, C, PDL_PRELOAD>(T, local, q8_a, q8_d, q8_s, W, D, RS, N_exp, K, e, tk, pid_r1,
                                                     pairs, out, ld_out);
  } else {
    __shared__ typename UnitLocalType<F>::type local;
    F::unit_tables(T, local);
    __syncthreads();
    moe_dp4a_half_body<F, DIRECT_R1, C, PDL_PRELOAD>(T, local, q8_a, q8_d, q8_s, W, D, RS, N_exp, K, e, tk, pid_r1,
                                                     pairs, out, ld_out);
  }
#if defined(__CUDA_ARCH__) && !FLYX_TUNE_CANDIDATES
  }
#endif
}

// ---- INT8 Tensor Core mma.m16n8k32 grouped MoE kernel (BM = 16 rows/task, CT sets of 8 cols/block: kMoeMmaCT) ----
// One unit (32 values) of a block's group G for the MMA kernels: this lane's codes (column g of the B fragment) and
// the factors (and minima) of the columns 2 t4 and 2 t4 + 1 its outputs are in, from the lanes that decode them.
template <class F>
struct MoeUnitWeights {
  uint32_t w[2];
  float fc[2][2], mc[2][2];
};
template <class F>
__device__ __forceinline__ MoeUnitWeights<F> moe_unit_weights(const Tables& T, const typename F::Local& local,
                                                              const typename F::Lane& ln, int G, float sc0, float sc1,
                                                              int t4) {
  constexpr int SUB = F::kSub;
  constexpr bool MINS = F::kFlatRun != 0;
  MoeUnitWeights<F> u;
  float f, m;
  F::codes(T, local, ln, G, u.w);
  F::factors(ln, G, sc0, sc1, &f, &m);
#pragma unroll
  for (int h = 0; h < 32 / SUB; ++h) {
    const int o = SUB == 16 ? 2 * h : 0;
    u.fc[0][h] = __shfl_sync(0xffffffffu, f, 8 * t4 + o);
    u.fc[1][h] = __shfl_sync(0xffffffffu, f, 8 * t4 + 4 + o);
    if constexpr (MINS) {
      u.mc[0][h] = __shfl_sync(0xffffffffu, m, 8 * t4 + o);
      u.mc[1][h] = __shfl_sync(0xffffffffu, m, 8 * t4 + 4 + o);
    }
  }
  return u;
}
// That unit on 16 rows onto a stream's C fragment v: x0 and x8 the lane's 8 values of rows g and g + 8, dr their
// scales, sr their scales times the sums of each 16 (formats with a minimum); mma.m16n8k32's exact integer sums, then
// a fixed sequence of float32 FMAs.
template <class F>
__device__ __forceinline__ void moe_unit_rows(const MoeUnitWeights<F>& u, int t4, uint2 x0, uint2 x8,
                                              const float (&dr)[2], const float2 (&sr)[2], float (&v)[4]) {
  constexpr int SUB = F::kSub;
  constexpr bool MINS = F::kFlatRun != 0;
  const uint32_t a[4] = {x0.x, x8.x, x0.y, x8.y};
  int c0[4], c1[4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
  constexpr bool from_zero = SUB == 32;
#else
  constexpr bool from_zero = false;
#endif
  if constexpr (from_zero) {
    mma_s8_k32_zero(c0, a, u.w);
  } else {
    c0[0] = c0[1] = c0[2] = c0[3] = kMagicBits;
    if constexpr (SUB == 32) {
      mma_s8_k32(c0, a, u.w);
    } else {
      c1[0] = c1[1] = c1[2] = c1[3] = kMagicBits;
      const uint32_t lo[2] = {t4 < 2 ? u.w[0] : 0u, t4 < 2 ? u.w[1] : 0u};
      const uint32_t hi[2] = {t4 < 2 ? 0u : u.w[0], t4 < 2 ? 0u : u.w[1]};
      mma_s8_k32(c0, a, lo);
      mma_s8_k32(c1, a, hi);
    }
  }
#pragma unroll
  for (int e4 = 0; e4 < 4; ++e4) {
    const int h = e4 >> 1, c = e4 & 1;
    const float s0f = from_zero ? __int2float_rn(c0[e4]) : (__int_as_float(c0[e4]) - kMagic);
    v[e4] = fmaf(s0f, dr[h] * u.fc[c][0], v[e4]);
    if constexpr (MINS) v[e4] = fmaf(SUB == 16 ? sr[h].x : (sr[h].x + sr[h].y), u.mc[c][0], v[e4]);
    if constexpr (SUB == 16) {
      v[e4] = fmaf(__int_as_float(c1[e4]) - kMagic, dr[h] * u.fc[c][1], v[e4]);
      if constexpr (MINS) v[e4] = fmaf(sr[h].y, u.mc[c][1], v[e4]);
    }
  }
}
// A block of a weight row as the MMA kernels load it: its words for this lane and its scales.
template <class F>
struct MoeBlockAhead {
  typename F::Raw raw;
  float s0 = 0.f, s1 = 0.f;
};
template <class F>
__device__ __forceinline__ MoeBlockAhead<F> moe_block_ahead(const uint8_t* __restrict__ wn,
                                                            const uint16_t* __restrict__ dn, int blk, int t4) {
  MoeBlockAhead<F> a;
  a.raw = block_load<F>(wn, dn, size_t(blk), t4);
  a.s0 = block_scale<F>(wn, dn, size_t(blk), 0);
  a.s1 = F::kScales > 1 ? block_scale<F>(wn, dn, size_t(blk), 1) : 0.f;
  return a;
}
// The 8 units of a span a stream group takes (8 sg + s, s < 8, of span j: 8 / GROUPS blocks from base_blk, those
// within the matrix), each block loaded once (`first` by the caller: base_blk's, which k_moe_blocks_q8_mma loads a
// span ahead; the next while this one is decoded), every unit's weights handed to unit(s, weights).
template <class F, class Unit>
__device__ __forceinline__ void moe_unit_walk(const Tables& T, const typename F::Local& local,
                                              const uint8_t* __restrict__ wn, const uint16_t* __restrict__ dn,
                                              int base_blk, int blocks, int t4, int lane,
                                              const MoeBlockAhead<F>& first, Unit&& unit) {
  constexpr int GROUPS = F::kValues / 32, BPW = 8 / GROUPS;
  typename F::Raw cur = first.raw;
  float s0_cur = first.s0;
  float s1_cur = first.s1;
#pragma unroll
  for (int bi = 0; bi < BPW; ++bi) {
    const int b_idx = base_blk + bi;
    if (b_idx >= blocks) break;
    const typename F::Lane ln = F::share(cur, t4, lane);
    const float sc0 = s0_cur, sc1 = s1_cur;
    if constexpr (BPW > 1) {
      if (bi + 1 < BPW && b_idx + 1 < blocks) {
        cur = block_load<F>(wn, dn, size_t(b_idx + 1), t4);
        s0_cur = block_scale<F>(wn, dn, size_t(b_idx + 1), 0);
        s1_cur = F::kScales > 1 ? block_scale<F>(wn, dn, size_t(b_idx + 1), 1) : 0.f;
      }
    }
#pragma unroll
    for (int G = 0; G < GROUPS; ++G) unit(bi * GROUPS + G, moe_unit_weights<F>(T, local, ln, G, sc0, sc1, t4));
  }
}
template <class F, int CT>
struct MoeMmaSmem {
  static constexpr bool MINS = F::kFlatRun != 0;
  alignas(16) int8_t rows[kMoeMmaRowBufs][16][kMoeMmaSpanRow];
  float d[kMoeMmaRowBufs][16][33];
  alignas(8) float sums[MINS ? kMoeMmaRowBufs : 1][MINS ? 16 : 1][66];
  float tree[CT][kMoeMmaTileWarps][32][4];
  int pids[16];
  int rids[16];
  typename F::Local local;
};

// MACT: gpt-oss's fused activation (moe_act_round), mact at the end where the other instances read none.  row_div: a
// pair's staged row is the pair over it (top_k on gate|up, 1 on the down projection, whose rows are its pairs), so
// unfused gate|up and down share an instance (launch_mma_q8).
template <class F, bool FUSE_ACT, int CT, bool MACT = false>
__global__ void __launch_bounds__(32 * kMoeMmaTileWarps * CT)
    k_moe_blocks_q8_mma(Tables T, const int8_t* __restrict__ q8_a, const float* __restrict__ q8_d,
                        const float* __restrict__ q8_s, const uint8_t* __restrict__ W,
                        const uint16_t* __restrict__ D, const float* __restrict__ RS, int N_exp, int I_or_H, int K,
                        const MoeTask* __restrict__ tasks, const int* __restrict__ n_tasks,
                        const int* __restrict__ pairs, int row_div, float situ_beta, float situ_linear_beta,
                        float* __restrict__ out, int ld_out, int exact_situ, MoeAct mact, ExpertGroupTable gt) {
  static_assert(!MACT || FUSE_ACT);
  pdl_trigger();
  using S = MoeMmaSmem<F, CT>;
  static constexpr int GROUPS = F::kValues / 32;
  static constexpr int THREADS = 32 * kMoeMmaTileWarps * CT;
  static constexpr bool MINS = S::MINS;

  const int tid_y = int(blockIdx.y);
  if (tid_y >= *n_tasks) return;
  const MoeTask tk = tasks[tid_y];
  int e = tk.expert;
  const int e_global = e, nb = tk.nb;
  resolve_expert_group(gt, e, W, D, RS);

  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<S*>(smem_raw);
  const int tid = threadIdx.x;
  if (tid < nb) {
    const int pid = pairs[tk.p0 + tid];
    sm.pids[tid] = pid;
    sm.rids[tid] = pid / row_div;
  }
  F::tables(T, sm.local);
  __syncthreads();

  const int lane = tid & 31, warp = tid >> 5, wi = warp % kMoeMmaTileWarps, ct = warp / kMoeMmaTileWarps;
  const int g = lane >> 2, t4 = lane & 3;
  const int units = K >> 5, spans = (units + 31) >> 5, blocks = K / F::kValues;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const int n0 = (int(blockIdx.x) * CT + ct) * 8;
  const float rs = RS ? RS[e] : 1.f;

  auto stage = [&](int j, int buf) {
    const int n_s = min(32, units - 32 * j);
    const int chunks = 2 * n_s;
    for (int i = tid; i < 16 * chunks; i += THREADS) {
      const int r = i / chunks, c = i - r * chunks;
      const bool ok = r < nb;
      const size_t src = ok ? (size_t(sm.rids[r]) * K + size_t(j) * 1024 + 16 * c) : 0;
      cp_async16(&sm.rows[buf][opaque(r)][16 * c], q8_a + src, ok);
    }
    for (int i = tid; i < 16 * n_s; i += THREADS) {
      const int r = i / n_s, c = i - r * n_s;
      const bool ok = r < nb;
      const size_t src = ok ? (size_t(sm.rids[r]) * units + 32 * j + c) : 0;
      cp_async4(&sm.d[buf][opaque(r)][c], q8_d + src, ok);
    }
    if constexpr (MINS) {
      for (int i = tid; i < 16 * chunks; i += THREADS) {
        const int r = i / chunks, c = i - r * chunks;
        const bool ok = r < nb;
        const size_t src = ok ? ((size_t(sm.rids[r]) * units + 32 * j) * 2 + c) : 0;
        cp_async4(&sm.sums[buf][opaque(r)][c], q8_s + src, ok);
      }
    }
    cp_async_commit();
  };

  // Single 32-float accumulator reused sequentially for gate then up when FUSE_ACT=true:
  // cuts register usage from ~172 to ~100, doubling occupancy on sm_120 while keeping exact 32-stream tree bits.
  float acc[8][4];
  auto zero_acc = [&]() {
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
      for (int e4 = 0; e4 < 4; ++e4) acc[s][e4] = 0.f;
  };
  zero_acc();

  // A warp's first block of span j, loaded a span ahead: its global load is in flight while the span before computes
  // (and while the block waits at the span's barrier), not after.
  using Ahead = MoeBlockAhead<F>;
  auto load_ahead = [&](Ahead& a, int j, const uint8_t* wn, const uint16_t* dn) {
    const int base_blk = (32 * j + 8 * wi) / GROUPS;
    if (j >= spans || base_blk >= blocks) return;
    a = moe_block_ahead<F>(wn, dn, base_blk, t4);
  };
  auto compute_half = [&](int j, int buf, const uint8_t* wn, const uint16_t* dn, Ahead& ahead) {
    const int base_blk = (32 * j + 8 * wi) / GROUPS;
    if (base_blk >= blocks) return;
    const Ahead first = ahead;
    load_ahead(ahead, j + 1, wn, dn);
    auto unit = [&](int s, const MoeUnitWeights<F>& uw) {
      const int ul = 8 * wi + s;
      const uint2 x0 = *reinterpret_cast<const uint2*>(&sm.rows[buf][g][32 * ul + 8 * t4]);
      const uint2 x8 = *reinterpret_cast<const uint2*>(&sm.rows[buf][g + 8][32 * ul + 8 * t4]);
      const float dr[2] = {sm.d[buf][g][ul], sm.d[buf][g + 8][ul]};
      float2 sr[2] = {make_float2(0.f, 0.f), make_float2(0.f, 0.f)};
      if constexpr (MINS) {
        sr[0] = *reinterpret_cast<const float2*>(&sm.sums[buf][g][2 * ul]);
        sr[1] = *reinterpret_cast<const float2*>(&sm.sums[buf][g + 8][2 * ul]);
      }
      moe_unit_rows<F>(uw, t4, x0, x8, dr, sr, acc[s]);
    };
    moe_unit_walk<F>(T, sm.local, wn, dn, base_blk, blocks, t4, lane, first, unit);
  };

  Ahead ahead;
  if constexpr (FUSE_ACT) {
    // The gate's columns, then the up's, through one copy of the span loop (a loop of two, not unrolled): each
    // column's sums as before, the instance half as long.  The up's pass where K is one span keeps the rows staged.
    // MACT's (MXFP4's, 64 registers a thread) two passes unrolled, the up's on one span apart: in the loop they kept
    // more on the stack.
    float vg[4];
    auto run_part = [&](int part) {
      const size_t ri = size_t(e) * N_exp + min(n0 + g + part * I_or_H, N_exp - 1);
      const uint8_t* wn = W + ri * blocks * F::kStride;
      const uint16_t* dn = D + ri * blocks * F::kScales;
      if (part) {
        __syncthreads();
        zero_acc();
      }
      if (n0 < N_work) load_ahead(ahead, 0, wn, dn);
      const bool restage = !part || spans > 1;
      if (MACT && !restage) {
        if (n0 < N_work) compute_half(0, 0, wn, dn, ahead);
      } else {
        if (restage) stage(0, 0);
        for (int j = 0; j < spans; ++j) {
          if (restage) {
            cp_async_wait<0>();
            __syncthreads();
          }
          if (j + 1 < spans) stage(j + 1, (j + 1) & 1);
          if (n0 < N_work) compute_half(j, j & 1, wn, dn, ahead);
        }
      }
      // Exact same 32-stream balanced binary tree as k_moe_blocks_q8_dp4a.
#pragma unroll
      for (int e4 = 0; e4 < 4; ++e4)
        sm.tree[ct][wi][lane][e4] =
            ((acc[0][e4] + acc[1][e4]) + (acc[2][e4] + acc[3][e4])) +
            ((acc[4][e4] + acc[5][e4]) + (acc[6][e4] + acc[7][e4]));
      __syncthreads();
      if (wi == 0) {
#pragma unroll
        for (int e4 = 0; e4 < 4; ++e4) {
          const float v = ((sm.tree[ct][0][lane][e4] + sm.tree[ct][1][lane][e4]) +
                           (sm.tree[ct][2][lane][e4] + sm.tree[ct][3][lane][e4])) *
                          rs;
          if (!part) {
            vg[e4] = v;
            continue;
          }
          const int r = g + 8 * (e4 >> 1), col = n0 + 2 * t4 + (e4 & 1);
          if (r < nb && col < N_work)
            out[size_t(sm.pids[r]) * ld_out + col] = moe_act_round_call<MACT>(
                mact, situ_beta, situ_linear_beta, vg[e4], v, e_global, col, I_or_H, exact_situ != 0);
        }
      }
    };
    if constexpr (MACT) {
      run_part(0);
      run_part(1);
    } else {
#pragma unroll 1
      for (int part = 0; part < 2; ++part) run_part(part);
    }
  } else {
    const size_t r0_idx = size_t(e) * N_exp + min(n0 + g, N_exp - 1);
    const uint8_t* wn0 = W + r0_idx * blocks * F::kStride;
    const uint16_t* dn0 = D + r0_idx * blocks * F::kScales;
    if (n0 < N_work) load_ahead(ahead, 0, wn0, dn0);
    stage(0, 0);
    for (int j = 0; j < spans; ++j) {
      cp_async_wait<0>();
      __syncthreads();
      if (j + 1 < spans) stage(j + 1, (j + 1) & 1);
      if (n0 < N_work) compute_half(j, j & 1, wn0, dn0, ahead);
    }

    // Exact same 32-stream balanced binary tree as k_moe_blocks_q8_dp4a.
#pragma unroll
    for (int e4 = 0; e4 < 4; ++e4)
      sm.tree[ct][wi][lane][e4] =
          ((acc[0][e4] + acc[1][e4]) + (acc[2][e4] + acc[3][e4])) +
          ((acc[4][e4] + acc[5][e4]) + (acc[6][e4] + acc[7][e4]));
    __syncthreads();
    if (wi == 0) {
#pragma unroll
      for (int e4 = 0; e4 < 4; ++e4) {
        const int r = g + 8 * (e4 >> 1), col = n0 + 2 * t4 + (e4 & 1);
        const float vg = ((sm.tree[ct][0][lane][e4] + sm.tree[ct][1][lane][e4]) +
                          (sm.tree[ct][2][lane][e4] + sm.tree[ct][3][lane][e4])) *
                         rs;
        if (r < nb && col < N_work) out[size_t(sm.pids[r]) * ld_out + col] = vg;
      }
    }
  }
}

// ---- The same sums from all of K at once (prefill): k_moe_blocks_q8_wide -------------------------------------------
// The MMA kernel's sums, bit for bit (a column's 32 streams, a unit's mma.m16n8k32 then the same float32 FMAs, units
// in K's order, the same tree), from a block that stages its task's 16 MT rows over the whole of K once and whose
// 16 / MT warps take 8 columns at a time, `sets` times: a warp takes the MMA kernel's four warps' stream groups in
// turn (their trees in registers, then the tree's last two steps), a unit's weights decoded once for its MT tiles of
// 16 rows, so the rows are staged once for 128 sets / MT columns, not once a span for 16, with no barrier a span.  K
// as long as the rows' values, scales and sums fit a block's shared memory (moe_wide_layout; moe_wide_room).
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

// MACT: gpt-oss's fused activation (moe_act_round), mact at the end where the other instances read none.  row_div:
// as k_moe_blocks_q8_mma's.
template <class F, bool FUSE_ACT, int MT, bool MACT = false>
__global__ void __launch_bounds__(512 / MT)
    k_moe_blocks_q8_wide(Tables T, const int8_t* __restrict__ q8_a, const float* __restrict__ q8_d,
                         const float* __restrict__ q8_s, const uint8_t* __restrict__ W,
                         const uint16_t* __restrict__ D, const float* __restrict__ RS, int N_exp, int I_or_H, int K,
                         const MoeTask* __restrict__ tasks, const int* __restrict__ n_tasks,
                         const int* __restrict__ pairs, int row_div, float situ_beta, float situ_linear_beta,
                         MoeWideLayout lay, int sets, float* __restrict__ out, int ld_out, int exact_situ,
                         MoeAct mact, ExpertGroupTable gt) {
  static_assert(!MACT || FUSE_ACT);
  pdl_trigger();
  constexpr int GROUPS = F::kValues / 32, NW = 16 / MT, THREADS = 32 * NW, R = 16 * MT;
  constexpr bool MINS = F::kFlatRun != 0;
  if (int(blockIdx.y) >= *n_tasks) return;
  const MoeTask tk = tasks[blockIdx.y];
  int e = tk.expert;
  const int e_global = e, nb = tk.nb;
  resolve_expert_group(gt, e, W, D, RS);
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& local = *reinterpret_cast<typename F::Local*>(smem_raw);
  int* pids = reinterpret_cast<int*>(smem_raw + lay.ids);
  int* rids = pids + R;
  int8_t* rows = reinterpret_cast<int8_t*>(smem_raw + lay.rows);
  float* rd = reinterpret_cast<float*>(smem_raw + lay.d);
  float* rsum = reinterpret_cast<float*>(smem_raw + lay.sums);
  const int tid = threadIdx.x;
  if (tid < nb) {
    const int pid = pairs[tk.p0 + tid];
    pids[tid] = pid;
    rids[tid] = pid / row_div;
  }
  F::tables(T, local);
  __syncthreads();
  const int units = K >> 5, spans = (units + 31) >> 5, blocks = K / F::kValues, chunks = K / 16;
  for (int i = tid; i < R * chunks; i += THREADS) {
    const int r = i / chunks, c = i - r * chunks;
    const bool ok = r < nb;
    cp_async16(rows + size_t(r) * lay.lda + 16 * c, q8_a + (ok ? size_t(rids[r]) * K + 16 * c : 0), ok);
  }
  for (int i = tid; i < R * units; i += THREADS) {
    const int r = i / units, c = i - r * units;
    const bool ok = r < nb;
    cp_async4(rd + r * lay.dld + c, q8_d + (ok ? size_t(rids[r]) * units + c : 0), ok);
  }
  if constexpr (MINS) {
    for (int i = tid; i < 2 * R * units; i += THREADS) {
      const int r = i / (2 * units), c = i - r * 2 * units;
      const bool ok = r < nb;
      cp_async4(rsum + r * lay.sld + c, q8_s + (ok ? size_t(rids[r]) * units * 2 + c : 0), ok);
    }
  }
  cp_async_commit();
  const int lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const float rs = RS ? RS[e] : 1.f;
  // The tree of a column's 32 streams for this lane's outputs (the expert's weight row n0 + g + off; 4 in each tile of
  // 16 rows), times the expert's scale: each stream group's tree, then ((0 + 1) + (2 + 3)).
  auto column = [&](int n0, int off, float (&v)[MT][4]) {
    const size_t ri = size_t(e) * N_exp + min(n0 + g + off, N_exp - 1);
    const uint8_t* wn = W + ri * blocks * F::kStride;
    const uint16_t* dn = D + ri * blocks * F::kScales;
    float t01[MT][4], t2[MT][4];
#pragma unroll
    for (int sg = 0; sg < 4; ++sg) {
      float acc[8][MT][4];
#pragma unroll
      for (int s = 0; s < 8; ++s)
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) acc[s][mi][0] = acc[s][mi][1] = acc[s][mi][2] = acc[s][mi][3] = 0.f;
      for (int j = 0; j < spans; ++j) {
        const int base_blk = (32 * j + 8 * sg) / GROUPS;
        if (base_blk >= blocks) break;
        auto unit = [&](int s, const MoeUnitWeights<F>& uw) {
          const int u = 32 * j + 8 * sg + s;
#pragma unroll
          for (int mi = 0; mi < MT; ++mi) {
            const int r0 = 16 * mi + g, r8 = r0 + 8;
            const uint2 x0 = *reinterpret_cast<const uint2*>(rows + size_t(r0) * lay.lda + 32 * u + 8 * t4);
            const uint2 x8 = *reinterpret_cast<const uint2*>(rows + size_t(r8) * lay.lda + 32 * u + 8 * t4);
            const float dr[2] = {rd[r0 * lay.dld + u], rd[r8 * lay.dld + u]};
            float2 sr[2] = {make_float2(0.f, 0.f), make_float2(0.f, 0.f)};
            if constexpr (MINS) {
              sr[0] = *reinterpret_cast<const float2*>(rsum + r0 * lay.sld + 2 * u);
              sr[1] = *reinterpret_cast<const float2*>(rsum + r8 * lay.sld + 2 * u);
            }
            moe_unit_rows<F>(uw, t4, x0, x8, dr, sr, acc[s][mi]);
          }
        };
        moe_unit_walk<F>(T, local, wn, dn, base_blk, blocks, t4, lane, moe_block_ahead<F>(wn, dn, base_blk, t4), unit);
      }
#pragma unroll
      for (int mi = 0; mi < MT; ++mi)
#pragma unroll
        for (int e4 = 0; e4 < 4; ++e4) {
          const float t = ((acc[0][mi][e4] + acc[1][mi][e4]) + (acc[2][mi][e4] + acc[3][mi][e4])) +
                          ((acc[4][mi][e4] + acc[5][mi][e4]) + (acc[6][mi][e4] + acc[7][mi][e4]));
          if (sg == 0) t01[mi][e4] = t;
          else if (sg == 1) t01[mi][e4] = t01[mi][e4] + t;
          else if (sg == 2) t2[mi][e4] = t;
          else v[mi][e4] = (t01[mi][e4] + (t2[mi][e4] + t)) * rs;
        }
    }
  };
  cp_async_wait<0>();
  __syncthreads();  // (the last barrier)
  for (int set = 0; set < sets; ++set) {
    const int n0 = ((int(blockIdx.x) * sets + set) * NW + warp) * 8;
    if (n0 >= N_work) return;
    float vg[MT][4], vu[MT][4];
    if constexpr (FUSE_ACT && MT == 2) {
      // Two tiles' (256 threads): unrolled, the activation inline: the loop below and the called activation took
      // more than 128 registers or a stack there (two blocks an SM where K leaves room for them).
      column(n0, 0, vg);
      column(n0, I_or_H, vu);
    } else if constexpr (FUSE_ACT) {
      // The gate's columns, then the up's, through one copy of the column code (a loop of two, not unrolled): each
      // column's sums as before, the instance half as long.
#pragma unroll 1
      for (int part = 0; part < 2; ++part) {
        float v[MT][4];
        column(n0, part * I_or_H, v);
#pragma unroll
        for (int mi = 0; mi < MT; ++mi)
#pragma unroll
          for (int e4 = 0; e4 < 4; ++e4) {
            if (part) vu[mi][e4] = v[mi][e4];
            else vg[mi][e4] = v[mi][e4];
          }
      }
    } else {
      column(n0, 0, vg);
    }
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
      for (int e4 = 0; e4 < 4; ++e4) {
        const int r = 16 * mi + g + 8 * (e4 >> 1), col = n0 + 2 * t4 + (e4 & 1);
        if (r >= nb || col >= N_work) continue;
        float& o = out[size_t(pids[r]) * ld_out + col];
        if constexpr (FUSE_ACT && MT == 2)
          o = moe_act_round<MACT>(mact, situ_beta, situ_linear_beta, vg[mi][e4], vu[mi][e4], e_global, col, I_or_H,
                                  exact_situ != 0);
        else if constexpr (FUSE_ACT)
          o = moe_act_round_call<MACT>(mact, situ_beta, situ_linear_beta, vg[mi][e4], vu[mi][e4], e_global, col,
                                       I_or_H, exact_situ != 0);
        else
          o = vg[mi][e4];
      }
  }
}

// ---- Exact a16h kernels (W.blk.q8 == false) ----
template <int BT>
__device__ __forceinline__ void stage_a16h_smem(const float* __restrict__ x, int ldx, const int* row_ids,
                                                const float* row_sc, int nb, int k0, int kt,
                                                float sm[BT][kMoeBlkKT]) {
  for (int idx = threadIdx.x; idx < nb * kt; idx += blockDim.x) {
    const int b = idx / kt, j = idx - b * kt;
    const float bf = __bfloat162float(__float2bfloat16(x[size_t(row_ids[b]) * ldx + k0 + j]));
    const float sc = row_sc[b];
    sm[b][j] = __half2float(__float2half_rn(bf / sc)) * sc;
  }
}

template <class F, int BT>
__device__ __forceinline__ void step_a16h_smem(const Tables& T, const typename F::Local& local,
                                               const uint8_t* __restrict__ w_row, const uint16_t* __restrict__ d_row,
                                               int k0, int kt, int lane, int nb, const float sm[BT][kMoeBlkKT],
                                               float acc[BT]) {
  static constexpr int GROUPS = F::kValues / 32, SUB = F::kSub;
  static constexpr bool MINS = F::kFlatRun != 0;
  if (lane * 32 >= kt) return;
  const int u = (k0 >> 5) + lane;
  const int G = lane % GROUPS;
  const size_t blk = size_t(u / GROUPS);
  const typename F::Unit raw = block_unit<F>(w_row, d_row, blk, G);
  const float d0 = scale_bits<F>(block_scales<F>(w_row, d_row, blk)[0]);
  const float d1 = F::kScales > 1 ? scale_bits<F>(block_scales<F>(w_row, d_row, blk)[1]) : 0.f;
  uint32_t w[8];
  float f[2], m[2];
  F::unit_codes(T, local, raw, G, w);
  F::unit_factors(raw, G, d0, d1, f, m);
  float wf[32];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int sub = (SUB == 16 && i >= 4) ? 1 : 0;
    const float fs = f[sub], ms = MINS ? m[sub] : 0.f;
    const uint32_t word = w[i];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int8_t c = int8_t((word >> (8 * j)) & 0xFFu);
      wf[i * 4 + j] = MINS ? fmaf(float(c), fs, ms) : (float(c) * fs);
    }
  }
#pragma unroll
  for (int b = 0; b < BT; ++b) {
    if (b >= nb) break;
    const float* xr = &sm[b][lane * 32];
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) s = __fmaf_rn(xr[j], wf[j], s);
    acc[b] += s;
  }
}

template <class F, bool FUSE_ACT, bool MACT = false>
__global__ void __launch_bounds__(128)
    k_moe_blocks_gu_nostage(Tables T, const float* __restrict__ x, int ldx, const uint8_t* __restrict__ W,
                            const uint16_t* __restrict__ D, const float* __restrict__ RS, int N_exp, int I, int K,
                            const int* __restrict__ eidx, int top_k, float situ_beta, float situ_linear_beta,
                            float* __restrict__ out, int ld_out, MoeAct mact) {
  static_assert(!MACT || FUSE_ACT);
  pdl_trigger();
  __shared__ typename F::Local local;
  F::tables(T, local);
  __shared__ float sm_f[1][kMoeBlkKT];
  __syncthreads();

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col = int(blockIdx.x) * 4 + warp;
  const int N_work = FUSE_ACT ? I : N_exp;
  const int k_slot = blockIdx.y, r = blockIdx.z;
  const int e = eidx[r * top_k + k_slot];
  const float rs = RS ? RS[e] : 1.f;
  const size_t bpr = size_t(K / F::kValues);
  const size_t r0_idx = size_t(e) * N_exp + min(col, N_exp - 1);
  const size_t r1_idx = FUSE_ACT ? (size_t(e) * N_exp + min(col + I, N_exp - 1)) : 0;
  const uint8_t* w0 = W + r0_idx * bpr * F::kStride;
  const uint16_t* d0 = D + r0_idx * bpr * F::kScales;
  const uint8_t* w1 = FUSE_ACT ? (W + r1_idx * bpr * F::kStride) : nullptr;
  const uint16_t* d1 = FUSE_ACT ? (D + r1_idx * bpr * F::kScales) : nullptr;

  float rm = 0.f;
  for (int k = threadIdx.x; k < K; k += blockDim.x)
    rm = fmaxf(rm, fabsf(__bfloat162float(__float2bfloat16(x[size_t(r) * ldx + k]))));
  const float row_sc[1] = {moe_a16h_scale(block_max(rm))};
  float ag[1] = {0.f}, au[1] = {0.f};
  const int rids[1] = {r};
  for (int k0 = 0; k0 < K; k0 += kMoeBlkKT) {
    const int kt = min(kMoeBlkKT, K - k0);
    stage_a16h_smem<1>(x, ldx, rids, row_sc, 1, k0, kt, sm_f);
    __syncthreads();
    if (col < N_work) {
      step_a16h_smem<F, 1>(T, local, w0, d0, k0, kt, lane, 1, sm_f, ag);
      if constexpr (FUSE_ACT) step_a16h_smem<F, 1>(T, local, w1, d1, k0, kt, lane, 1, sm_f, au);
    }
    __syncthreads();
  }
  if (col < N_work) {
    const float g = warp_tree_sum(ag[0]) * rs;
    if constexpr (FUSE_ACT) {
      const float u = warp_tree_sum(au[0]) * rs;
      if (lane == 0)
        out[size_t(r * top_k + k_slot) * ld_out + col] =
            moe_act_round_call<MACT>(mact, situ_beta, situ_linear_beta, g, u, e, col, I, false);
    } else if (lane == 0) {
      out[size_t(r * top_k + k_slot) * ld_out + col] = g;
    }
  }
}

// BIAS: the down biases (bias [E, H]) added to each expert's row before its weight, as k_moe_weighted_sum adds them
// (gpt-oss's instances); the others read no bias.
template <class F, bool BIAS = false>
__global__ void __launch_bounds__(128)
    k_moe_blocks_down_nostage(Tables T, const float* __restrict__ act, int ld_act, const uint8_t* __restrict__ W,
                              const uint16_t* __restrict__ D, const float* __restrict__ RS, int H, int K,
                              const int* __restrict__ eidx, const float* __restrict__ ew, int top_k,
                              float* __restrict__ out, int ld_out, int accumulate, const float* __restrict__ bias) {
  pdl_trigger();
  __shared__ typename F::Local local;
  F::tables(T, local);
  __shared__ float sm_f[1][kMoeBlkKT];
  __syncthreads();

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col = int(blockIdx.x) * 4 + warp;
  const int r = blockIdx.y;
  const size_t bpr = size_t(K / F::kValues);
  float total = 0.f;
  for (int k_slot = 0; k_slot < top_k; ++k_slot) {
    const int e = eidx[r * top_k + k_slot];
    const float rs = RS ? RS[e] : 1.f;
    const size_t r0_idx = size_t(e) * H + min(col, H - 1);
    const uint8_t* w0 = W + r0_idx * bpr * F::kStride;
    const uint16_t* d0 = D + r0_idx * bpr * F::kScales;
    const int rids[1] = {r * top_k + k_slot};
    float rm = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x)
      rm = fmaxf(rm, fabsf(__bfloat162float(__float2bfloat16(act[size_t(rids[0]) * ld_act + k]))));
    const float row_sc[1] = {moe_a16h_scale(block_max(rm))};
    float acc[1] = {0.f};
    for (int k0 = 0; k0 < K; k0 += kMoeBlkKT) {
      const int kt = min(kMoeBlkKT, K - k0);
      stage_a16h_smem<1>(act, ld_act, rids, row_sc, 1, k0, kt, sm_f);
      __syncthreads();
      if (col < H) step_a16h_smem<F, 1>(T, local, w0, d0, k0, kt, lane, 1, sm_f, acc);
      __syncthreads();
    }
    if (col < H) {
      float v = warp_tree_sum(acc[0]) * rs;
      if (BIAS && bias) v += bias[size_t(e) * H + col];  // as k_moe_weighted_sum adds it
      if (lane == 0) total = __fmaf_rn(ew[r * top_k + k_slot], v, total);
    }
  }
  if (col < H && lane == 0) {
    float* dst = out + size_t(r) * ld_out + col;
    *dst = accumulate ? (*dst + total) : total;
  }
}

// row_div: as k_moe_blocks_q8_mma's (1 on the down projection).
template <class F, bool FUSE_ACT, bool MACT = false>
__global__ void __launch_bounds__(128)
    k_moe_blocks_a16h_grouped(Tables T, const float* __restrict__ x, int ldx, const uint8_t* __restrict__ W,
                              const uint16_t* __restrict__ D, const float* __restrict__ RS, int N_exp, int I_or_H,
                              int K, const MoeTask* __restrict__ tasks, const int* __restrict__ n_tasks,
                              const int* __restrict__ pairs, int row_div, float situ_beta, float situ_linear_beta,
                              float* __restrict__ out, int ld_out, MoeAct mact) {
  static_assert(!MACT || FUSE_ACT);
  constexpr int BT = 4;
  const int tid_y = int(blockIdx.y);
  if (tid_y >= *n_tasks) return;
  const MoeTask tk = tasks[tid_y];
  const int e = tk.expert, nb_tot = tk.nb;

  __shared__ typename F::Local local;
  __shared__ float sm_f[BT][kMoeBlkKT];
  F::tables(T, local);
  __syncthreads();

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col = int(blockIdx.x) * 4 + warp;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const float rs = RS ? RS[e] : 1.f;
  const size_t bpr = size_t(K / F::kValues);
  const size_t r0_idx = size_t(e) * N_exp + min(col, N_exp - 1);
  const size_t r1_idx = FUSE_ACT ? (size_t(e) * N_exp + min(col + I_or_H, N_exp - 1)) : 0;
  const uint8_t* w0 = W + r0_idx * bpr * F::kStride;
  const uint16_t* d0 = D + r0_idx * bpr * F::kScales;
  const uint8_t* w1 = FUSE_ACT ? (W + r1_idx * bpr * F::kStride) : nullptr;
  const uint16_t* d1 = FUSE_ACT ? (D + r1_idx * bpr * F::kScales) : nullptr;

  for (int off = 0; off < nb_tot; off += BT) {
    const int nb = min(BT, nb_tot - off);
    int rids[BT], pids[BT];
#pragma unroll
    for (int b = 0; b < BT; ++b) {
      pids[b] = b < nb ? pairs[tk.p0 + off + b] : 0;
      rids[b] = pids[b] / row_div;
    }
    float row_sc[BT] = {};
    for (int b = 0; b < nb; ++b) {
      float rm = 0.f;
      for (int k = threadIdx.x; k < K; k += blockDim.x)
        rm = fmaxf(rm, fabsf(__bfloat162float(__float2bfloat16(x[size_t(rids[b]) * ldx + k]))));
      row_sc[b] = moe_a16h_scale(block_max(rm));
    }
    float ag[BT] = {}, au[BT] = {};
    for (int k0 = 0; k0 < K; k0 += kMoeBlkKT) {
      const int kt = min(kMoeBlkKT, K - k0);
      stage_a16h_smem<BT>(x, ldx, rids, row_sc, nb, k0, kt, sm_f);
      __syncthreads();
      if (col < N_work) {
        step_a16h_smem<F, BT>(T, local, w0, d0, k0, kt, lane, nb, sm_f, ag);
        if constexpr (FUSE_ACT) step_a16h_smem<F, BT>(T, local, w1, d1, k0, kt, lane, nb, sm_f, au);
      }
      __syncthreads();
    }
    if (col < N_work) {
#pragma unroll
      for (int b = 0; b < BT; ++b) {
        if (b >= nb) break;
        const float g = warp_tree_sum(ag[b]) * rs;
        if constexpr (FUSE_ACT) {
          const float u = warp_tree_sum(au[b]) * rs;
          if (lane == 0)
            out[size_t(pids[b]) * ld_out + col] =
                moe_act_round<MACT>(mact, situ_beta, situ_linear_beta, g, u, e, col, I_or_H, false);
        } else if (lane == 0) {
          out[size_t(pids[b]) * ld_out + col] = g;
        }
      }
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
template <class F, bool FUSE_ACT, int MT, bool MACT>
size_t moe_wide_room() {
  static const size_t room = [] {
    const size_t optin = device_max_smem_optin();
    return set_dynamic_smem(k_moe_blocks_q8_wide<F, FUSE_ACT, MT, MACT>, optin) ? optin : size_t(48 * 1024);
  }();
  return room;
}

// The MMA kernels on tasks of `rows` rows (16, or 32 where moe_wide_rows gives them: always the wide kernel's two
// tiles a task): a wide round's 17..64 rows, a pass's on a type without the prompt kernel or with option moe_mmq=0.
// mact: the block's activation, as SiTU's two betas (moe.cuh moe_situ_beta; moe_blocks_beta) where MACT is not
// set.
template <class F, bool FUSE_ACT, bool IS_DOWN, bool MACT = false>
void launch_mma_q8(const ExpertMat& W, int I_or_H, int K, int top_k, MoeAct mact, float* out, int ld_out,
                   const MoeScratch* sc, int max_tiles, int rows, cudaStream_t st, bool exact_situ = false,
                   const ExpertGroupTable* gt = nullptr) {
  const ExpertGroupTable gt_val = gt ? *gt : ExpertGroupTable{};
  const float beta = moe_blocks_beta(mact), lbeta = moe_situ_linear_beta(mact);
  // A pair's staged row: the pair over top_k on gate|up, the pair itself on the down projection (its rows are the
  // pairs: a divisor of 1), so unfused gate|up and down share each kernel's instance.
  const int row_div = IS_DOWN ? 1 : top_k;
  const MoeWideLayout lay = moe_wide_layout<F>(K, rows);
  // The wide kernel where it is faster: always, but for the types that decode cheaply (32 values a block, no minimum:
  // Q4_0, Q5_0, Q8_0, IQ4_NL, MXFP4) over K past one span on 16-row tasks whose experts average fewer than 49 rows
  // (max_tiles under 4 n_experts: M < 49 n_experts), where the MMA kernel's four warps a column keep more loads in
  // flight (an RTX 5060 Ti, 26B-A4B's Q8_0 gate|up: the wide kernel faster from about 768 rows, 48 an expert; its
  // Q4_K and Q5_1 projections: 2-4x faster from 48 rows on).  MXFP4's 16-row tasks over K past one span keep the MMA
  // kernel however many rows its experts average: its 8 column sets (kMoeMmaCT) are what such passes are measured
  // on, the wide kernel is not.  Tasks of 32 rows (moe_wide_rows: 32 rows or more an expert, K up to 1536) are the
  // wide kernel's on every type, the cheap ones' and MXFP4's over K of 1025 to 1536 too: the MMA kernel takes tasks
  // of 16 rows alone.  The same bits either way.
  const bool dense = kMoeMmaCT<F> == 2 && max_tiles >= 4 * W.n_experts;
  const bool wide = !kMoeCheapDecode<F> || K <= 1024 || rows == 32 || dense;
  size_t room = 0;
  if (rows != 32) room = moe_wide_room<F, FUSE_ACT, 1, MACT>();
  else if constexpr (kMoeWide32Compiled<F>) room = moe_wide_room<F, FUSE_ACT, 2, MACT>();
  if (wide && lay.bytes <= room) {
    // A warp's column sets: 4 where there are many tasks (an RTX 5060 Ti, 26B-A4B's experts in a pass of 4096 rows:
    // 26 -> 28 TOPS gate|up, 13 -> 14 down; at 256 rows one is as fast), so its block stages its rows for 512 columns
    const int N_work = FUSE_ACT ? I_or_H : W.N, sets = max_tiles >= 1024 ? 4 : 1;
    auto run = [&](auto mt) {
      constexpr int MT = decltype(mt)::value;
      k_moe_blocks_q8_wide<F, FUSE_ACT, MT, MACT>
          <<<dim3(ceil_div(N_work, 128 / MT * sets), max_tiles), 512 / MT, lay.bytes, st>>>(
              block_tables(), sc->q8_a, sc->q8_d, sc->q8_s, W.blk.data, W.blk.scales, W.rs, W.N, I_or_H, K, sc->tasks,
              sc->n_tasks, sc->pairs, row_div, beta, lbeta, lay, sets, out, ld_out, int(exact_situ), mact, gt_val);
    };
    if constexpr (kMoeWide32Compiled<F>) {
      if (rows == 32) return run(std::integral_constant<int, 2>{});
    }
    return run(std::integral_constant<int, 1>{});
  }
  if constexpr (kMoeMmaCompiled<F>) {
    if (rows != 16) throw std::logic_error("moe: tasks of " + std::to_string(rows) + " rows for the 16-row MMA kernel");
    constexpr size_t smem = sizeof(MoeMmaSmem<F, kMoeMmaCT<F>>);
    static const bool ready = set_dynamic_smem(k_moe_blocks_q8_mma<F, FUSE_ACT, kMoeMmaCT<F>, MACT>, smem);
    (void)ready;
    const int N_work = FUSE_ACT ? I_or_H : W.N;
    const dim3 grid(ceil_div(N_work, 8 * kMoeMmaCT<F>), max_tiles);
    k_moe_blocks_q8_mma<F, FUSE_ACT, kMoeMmaCT<F>, MACT>
        <<<grid, 32 * kMoeMmaTileWarps * kMoeMmaCT<F>, smem, st>>>(
            block_tables(), sc->q8_a, sc->q8_d, sc->q8_s, W.blk.data, W.blk.scales, W.rs, W.N, I_or_H, K, sc->tasks,
            sc->n_tasks, sc->pairs, row_div, beta, lbeta, out, ld_out, int(exact_situ), mact, gt_val);
  } else {
    throw std::logic_error("moe: no tensor-core kernel of the rounds' bits for " + std::to_string(rows) +
                           "-row tasks over K " + std::to_string(K) + " in this build (moe_wide_rows)");
  }
}

// ---- Prompt passes of more than 16 rows: 64-row tiles (moe_mmq) -------------------------------------------------
// A task's up to 64 rows of one expert against 8 columns a warp (gate|up: their 8 up columns too, one launch whether
// it writes SiTU or both raw columns: `fuse`).  Each warp runs
// the whole K of its columns: a group's weights, decoded once into the MMA's B fragment, meet every 16-row slice of
// the task, and every output adds its groups in ascending K order into one float32 sum (the 8-bit inputs' own
// rounding, staged by moe_stage_q8 as for every q8 kernel).  A sum depends on its row, the shape and the K order only,
// not on the task's other rows, the pass's length or where it starts (numerics classes R and K); it is not the
// rounds' 32-stream sum, so prompt passes and rounds agree within tolerance.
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
};

// Two blocks an SM where the shared memory allows them hold the registers to 128 (a few spill), measured faster on
// sm_89 and sm_120. Other archs keep the compiler's own register count (on sm_86 the cap adds spills sm_120 does not
// have): the bound names no minimum there, 0, as a minimum of one block would let the compiler take more registers.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
constexpr bool kMmqTwoBlocks = true;
#else
constexpr bool kMmqTwoBlocks = false;
#endif

// MACT: gpt-oss's activation where it fuses one (moe_act_round), mact at the end where the other instances read none.
template <class F, bool IS_DOWN, bool MACT = false>
__global__ void __launch_bounds__(32 * kMmqWarps, kMmqTwoBlocks && sizeof(MoeMmqSmem<F>) <= kSmemOfTwo ? 2 : 0)
    k_moe_blocks_q8_mmq(Tables T, const int8_t* __restrict__ q8_a, const float* __restrict__ q8_d,
                        const float* __restrict__ q8_s, const uint8_t* __restrict__ W,
                        const uint16_t* __restrict__ D, const float* __restrict__ RS,
                        const uint8_t* __restrict__ W_up, const uint16_t* __restrict__ D_up,
                        const float* __restrict__ RS_up, int N_exp, int I_or_H, int K,
                        const MoeTask* __restrict__ tasks, const int* __restrict__ n_tasks,
                        const int* __restrict__ pairs, int top_k, float situ_beta, float situ_linear_beta,
                        float* __restrict__ out, int ld_out, int fuse, MoeAct mact, ExpertGroupTable gt,
                        ExpertGroupTable gt_up) {
  static_assert(!(MACT && IS_DOWN));
  pdl_trigger();
  using S = MoeMmqSmem<F>;
  static constexpr int GROUPS = F::kValues / 32, BPS = kMmqUnits / GROUPS, SUB = F::kSub;
  static_assert(kMmqUnits % GROUPS == 0, "a span holds whole blocks");
  static constexpr int THREADS = 32 * kMmqWarps, NP = IS_DOWN ? 1 : 2;
  static constexpr bool MINS = S::MINS, SUM32 = S::SUM32;
  // kIntSub types (Q6_K): a group's two 16-value sums times their integer sub-group scales, added in int32 (|sum| <=
  // 2 * 16 * 32 * 127 * 128 < 2^24, so its float32 is exact), then one float32 step a group, as llama.cpp's MMQ.
  static constexpr bool FOLD = kIntSub<F>;
  static_assert(!FOLD || (SUB == 16 && !MINS), "kIntSub: two sub-groups of 16, no minimum");

  const int task = int(blockIdx.y);
  if (task >= *n_tasks) return;
  const MoeTask tk = tasks[task];
  int e = tk.expert;
  const int e_global = e, nb = tk.nb;
  {
    MoeAct no_shift{};
    resolve_expert_group_gu<false, !IS_DOWN>(gt, gt_up, e, W, D, RS, W_up, D_up, RS_up, no_shift, I_or_H);
  }

  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<S*>(smem_raw);
  const int tid = threadIdx.x;
  if (tid < nb) {
    const int pid = pairs[tk.p0 + tid];
    sm.pids[tid] = pid;
    sm.rids[tid] = IS_DOWN ? pid : (pid / top_k);
  }
  F::tables(T, sm.local);
  __syncthreads();

  const int lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t4 = lane & 3;
  const int units = K >> 5, spans = (units + kMmqUnits - 1) / kMmqUnits, blocks = K / F::kValues;
  const int N_work = IS_DOWN ? N_exp : I_or_H;
  const int n0 = (int(blockIdx.x) * kMmqWarps + warp) * 8;
  const bool live = n0 < N_work;
  const int slices = (nb + 15) >> 4, staged = 16 * slices;
  const float rs = RS ? RS[e] : 1.f;
  const float rs_u = (!IS_DOWN && W_up) ? (RS_up ? RS_up[e] : 1.f) : rs;

  const uint8_t* wn[NP];
  const uint16_t* dn[NP];
#pragma unroll
  for (int p = 0; p < NP; ++p) {
    if constexpr (!IS_DOWN) {
      if (p == 1 && W_up) {
        const size_t r = size_t(e) * N_exp + min(n0 + g, N_exp - 1);
        wn[1] = W_up + r * blocks * F::kStride;
        dn[1] = D_up + r * blocks * F::kScales;
        continue;
      }
    }
    const size_t r = size_t(e) * N_exp + min(n0 + g + (p ? I_or_H : 0), N_exp - 1);
    wn[p] = W + r * blocks * F::kStride;
    dn[p] = D + r * blocks * F::kScales;
  }

  // SUM32: a span's sums, read with its other loads and written after the span before it is computed.
  static constexpr int kSumReads = SUM32 ? (kMmqRows * kMmqUnits + THREADS - 1) / THREADS : 1;
  float2 sum_pend[kSumReads];
  int sum_span = 1;
  auto stage = [&](int j, int buf) {
    const int n_s = min(kMmqUnits, units - kMmqUnits * j);
    const int chunks = 2 * n_s;
    for (int i = tid; i < staged * chunks; i += THREADS) {
      const int r = i / chunks, c = i - r * chunks;
      const bool ok = r < nb;
      const size_t src = ok ? (size_t(sm.rids[r]) * K + size_t(j) * (32 * kMmqUnits) + 16 * c) : 0;
      cp_async16(&sm.rows[buf][r][16 * c], q8_a + src, ok);
    }
    for (int i = tid; i < staged * n_s; i += THREADS) {
      const int r = i / n_s, c = i - r * n_s;
      const bool ok = r < nb;
      const size_t src = ok ? (size_t(sm.rids[r]) * units + kMmqUnits * j + c) : 0;
      cp_async4(&sm.d[buf][r][c], q8_d + src, ok);
    }
    if constexpr (SUM32) {
#pragma unroll
      for (int k = 0; k < kSumReads; ++k) {
        const int i = tid + k * THREADS, r = i / n_s, c = i - r * n_s;
        sum_pend[k] = i < staged * n_s && r < nb ? *reinterpret_cast<const float2*>(
                                                       q8_s + (size_t(sm.rids[r]) * units + kMmqUnits * j + c) * 2)
                                                 : make_float2(0.f, 0.f);
      }
      sum_span = n_s;
    } else if constexpr (MINS) {
      for (int i = tid; i < staged * chunks; i += THREADS) {
        const int r = i / chunks, c = i - r * chunks;
        const bool ok = r < nb;
        const size_t src = ok ? ((size_t(sm.rids[r]) * units + kMmqUnits * j) * 2 + c) : 0;
        cp_async4(&sm.sums[buf][r][c], q8_s + src, ok);
      }
    }
    cp_async_commit();
  };
  auto put_sums = [&](int buf) {
#pragma unroll
    for (int k = 0; k < kSumReads; ++k) {
      const int i = tid + k * THREADS, r = i / sum_span, c = i - r * sum_span;
      if (i < staged * sum_span) sm.sums[buf][r][c] = sum_pend[k].x + sum_pend[k].y;
    }
  };

  float acc[NP][kMmqSlices][4];
#pragma unroll
  for (int p = 0; p < NP; ++p)
#pragma unroll
    for (int s = 0; s < kMmqSlices; ++s)
#pragma unroll
      for (int e4 = 0; e4 < 4; ++e4) acc[p][s][e4] = 0.f;

  // A projection's first block of span j, loaded a span ahead, as k_moe_blocks_q8_mma's.
  struct Ahead {
    typename F::Raw raw;
    float s0 = 0.f, s1 = 0.f;
  };
  Ahead ahead[NP];
  auto load_ahead = [&](int j) {
    const int blk = kMmqUnits * j / GROUPS;
    if (j >= spans || blk >= blocks) return;
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      ahead[p].raw = block_load<F>(wn[p], dn[p], size_t(blk), t4);
      ahead[p].s0 = block_scale<F>(wn[p], dn[p], size_t(blk), 0);
      ahead[p].s1 = F::kScales > 1 ? block_scale<F>(wn[p], dn[p], size_t(blk), 1) : 0.f;
    }
  };
  auto compute = [&](int j, int buf) {
    const int base_blk = kMmqUnits * j / GROUPS;
    typename F::Raw cur[NP];
    float s0[NP], s1[NP];
#pragma unroll
    for (int p = 0; p < NP; ++p) {
      cur[p] = ahead[p].raw;
      s0[p] = ahead[p].s0;
      s1[p] = ahead[p].s1;
    }
    load_ahead(j + 1);
#pragma unroll
    for (int bi = 0; bi < BPS; ++bi) {
      const int b_idx = base_blk + bi;
      if (b_idx >= blocks) break;
      typename F::Lane ln[NP];
      float sc0[NP], sc1[NP];
#pragma unroll
      for (int p = 0; p < NP; ++p) {
        ln[p] = F::share(cur[p], t4, lane);
        sc0[p] = s0[p];
        sc1[p] = s1[p];
      }
      float dc[NP][2];  // FOLD: the block scale d0 of the accumulators' columns 2 t4 and 2 t4 + 1
      if constexpr (FOLD) {
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          dc[p][0] = __shfl_sync(0xffffffffu, sc0[p], 8 * t4);
          dc[p][1] = __shfl_sync(0xffffffffu, sc0[p], 8 * t4 + 4);
        }
      }
      if constexpr (BPS > 1) {
        if (bi + 1 < BPS && b_idx + 1 < blocks) {
#pragma unroll
          for (int p = 0; p < NP; ++p) {
            cur[p] = block_load<F>(wn[p], dn[p], size_t(b_idx + 1), t4);
            s0[p] = block_scale<F>(wn[p], dn[p], size_t(b_idx + 1), 0);
            s1[p] = F::kScales > 1 ? block_scale<F>(wn[p], dn[p], size_t(b_idx + 1), 1) : 0.f;
          }
        }
      }
#pragma unroll
      for (int G = 0; G < GROUPS; ++G) {
        const int ul = bi * GROUPS + G;
        uint32_t w[NP][2];
        float fc[NP][2][2], mc[NP][2][2];
        int si[NP][2][2];  // FOLD: the integer sub-group scales, as fc
#pragma unroll
        for (int p = 0; p < NP; ++p) {
          F::codes(T, sm.local, ln[p], G, w[p]);
          if constexpr (FOLD) {
            const int sub = F::sub_scale(ln[p], G);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              si[p][0][h] = __shfl_sync(0xffffffffu, sub, 8 * t4 + 2 * h);
              si[p][1][h] = __shfl_sync(0xffffffffu, sub, 8 * t4 + 4 + 2 * h);
            }
            continue;
          }
          float f, m;
          F::factors(ln[p], G, sc0[p], sc1[p], &f, &m);
#pragma unroll
          for (int h = 0; h < 32 / SUB; ++h) {
            const int o = SUB == 16 ? 2 * h : 0;
            fc[p][0][h] = __shfl_sync(0xffffffffu, f, 8 * t4 + o);
            fc[p][1][h] = __shfl_sync(0xffffffffu, f, 8 * t4 + 4 + o);
            if constexpr (MINS) {
              mc[p][0][h] = __shfl_sync(0xffffffffu, m, 8 * t4 + o);
              mc[p][1][h] = __shfl_sync(0xffffffffu, m, 8 * t4 + 4 + o);
            }
          }
        }
#pragma unroll
        for (int sl = 0; sl < kMmqSlices; ++sl) {
          if (sl >= slices) break;
          const int r0 = 16 * sl + g;
          const uint2 x0 = *reinterpret_cast<const uint2*>(&sm.rows[buf][r0][32 * ul + 8 * t4]);
          const uint2 x8 = *reinterpret_cast<const uint2*>(&sm.rows[buf][r0 + 8][32 * ul + 8 * t4]);
          const float dr[2] = {sm.d[buf][r0][ul], sm.d[buf][r0 + 8][ul]};
          float2 sr[2] = {make_float2(0.f, 0.f), make_float2(0.f, 0.f)};
          if constexpr (SUM32) {
            sr[0].x = sm.sums[buf][r0][ul];
            sr[1].x = sm.sums[buf][r0 + 8][ul];
          } else if constexpr (MINS) {
            sr[0] = *reinterpret_cast<const float2*>(&sm.sums[buf][r0][2 * ul]);
            sr[1] = *reinterpret_cast<const float2*>(&sm.sums[buf][r0 + 8][2 * ul]);
          }
          const uint32_t a[4] = {x0.x, x8.x, x0.y, x8.y};
#pragma unroll
          for (int p = 0; p < NP; ++p) {
            int c0[4], c1[4];
            if constexpr (FOLD) {
              const uint32_t lo[2] = {t4 < 2 ? w[p][0] : 0u, t4 < 2 ? w[p][1] : 0u};
              const uint32_t hi[2] = {t4 < 2 ? 0u : w[p][0], t4 < 2 ? 0u : w[p][1]};
              mma_s8_k32_zero(c0, a, lo);
              mma_s8_k32_zero(c1, a, hi);
#pragma unroll
              for (int e4 = 0; e4 < 4; ++e4) {
                const int h = e4 >> 1, c = e4 & 1;
                const int sum = c0[e4] * si[p][c][0] + c1[e4] * si[p][c][1];
                acc[p][sl][e4] = fmaf(__int2float_rn(sum), dr[h] * dc[p][c], acc[p][sl][e4]);
              }
              continue;
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
            constexpr bool from_zero = SUB == 32;
#else
            constexpr bool from_zero = false;
#endif
            if constexpr (from_zero) {
              mma_s8_k32_zero(c0, a, w[p]);
            } else {
              c0[0] = c0[1] = c0[2] = c0[3] = kMagicBits;
              if constexpr (SUB == 32) {
                mma_s8_k32(c0, a, w[p]);
              } else {
                c1[0] = c1[1] = c1[2] = c1[3] = kMagicBits;
                const uint32_t lo[2] = {t4 < 2 ? w[p][0] : 0u, t4 < 2 ? w[p][1] : 0u};
                const uint32_t hi[2] = {t4 < 2 ? 0u : w[p][0], t4 < 2 ? 0u : w[p][1]};
                mma_s8_k32(c0, a, lo);
                mma_s8_k32(c1, a, hi);
              }
            }
#pragma unroll
            for (int e4 = 0; e4 < 4; ++e4) {
              const int h = e4 >> 1, c = e4 & 1;
              float& v = acc[p][sl][e4];
              const float s0f = from_zero ? __int2float_rn(c0[e4]) : (__int_as_float(c0[e4]) - kMagic);
              v = fmaf(s0f, dr[h] * fc[p][c][0], v);
              if constexpr (MINS) v = fmaf(sr[h].x, mc[p][c][0], v);  // SUB 32: the staged sum (SUM32)
              if constexpr (SUB == 16) {
                v = fmaf(__int_as_float(c1[e4]) - kMagic, dr[h] * fc[p][c][1], v);
                if constexpr (MINS) v = fmaf(sr[h].y, mc[p][c][1], v);
              }
            }
          }
        }
      }
    }
  };

  if (live) load_ahead(0);
  stage(0, 0);
  if constexpr (SUM32) put_sums(0);
  for (int j = 0; j < spans; ++j) {
    cp_async_wait<0>();
    __syncthreads();
    if (j + 1 < spans) stage(j + 1, (j + 1) & 1);
    if (live) compute(j, j & 1);
    // Buffer (j + 1) & 1 was last read by span j - 1, before the barrier above; the next one publishes it.
    if constexpr (SUM32)
      if (j + 1 < spans) put_sums((j + 1) & 1);
  }
  if (!live) return;
#pragma unroll
  for (int sl = 0; sl < kMmqSlices; ++sl) {
    if (sl >= slices) break;
#pragma unroll
    for (int e4 = 0; e4 < 4; ++e4) {
      const int r = 16 * sl + g + 8 * (e4 >> 1), col = n0 + 2 * t4 + (e4 & 1);
      if (r >= nb || col >= N_work) continue;
      float* o = out + size_t(sm.pids[r]) * ld_out;
      const float v = acc[0][sl][e4] * rs;
      if constexpr (IS_DOWN) {
        o[col] = v;
      } else if (fuse) {
        o[col] = moe_act_round<MACT>(mact, situ_beta, situ_linear_beta, v, acc[NP - 1][sl][e4] * rs_u, e_global, col,
                                     I_or_H, false);
      } else {
        o[col] = v;
        if (col + I_or_H < N_exp) o[col + I_or_H] = acc[NP - 1][sl][e4] * rs_u;  // an odd count's last half is short
      }
    }
  }
}

// fuse (gate|up): mact's activation of the pair into `out`, else the raw gate and up columns (I_or_H apart).
template <class F, bool IS_DOWN, bool MACT = false>
void launch_mmq_q8(const ExpertMat& W, int I_or_H, int K, int top_k, MoeAct mact, float* out, int ld_out,
                   const MoeScratch* sc, int max_tiles, bool fuse, cudaStream_t st,
                   const ExpertGroupTable* gt = nullptr, const ExpertMat* W_up = nullptr,
                   const ExpertGroupTable* gt_up = nullptr) {
  const ExpertGroupTable gt_val = gt ? *gt : ExpertGroupTable{};
  const ExpertGroupTable gt_up_val = gt_up ? *gt_up : ExpertGroupTable{};
  const uint8_t* w_up_d = W_up ? W_up->blk.data : nullptr;
  const uint16_t* d_up_d = W_up ? W_up->blk.scales : nullptr;
  const float* rs_up_d = W_up ? W_up->rs : nullptr;
  constexpr size_t smem = sizeof(MoeMmqSmem<F>);
  static const bool ready = set_dynamic_smem(k_moe_blocks_q8_mmq<F, IS_DOWN, MACT>, smem);
  (void)ready;
  const int N_work = IS_DOWN ? W.N : I_or_H;
  const dim3 grid(ceil_div(N_work, 8 * kMmqWarps), max_tiles);
  k_moe_blocks_q8_mmq<F, IS_DOWN, MACT><<<grid, 32 * kMmqWarps, smem, st>>>(
      block_tables(), sc->q8_a, sc->q8_d, sc->q8_s, W.blk.data, W.blk.scales, W.rs, w_up_d, d_up_d, rs_up_d, W.N,
      I_or_H, K, sc->tasks, sc->n_tasks, sc->pairs, top_k, moe_blocks_beta(mact), moe_situ_linear_beta(mact), out,
      ld_out, int(fuse), mact, gt_val, gt_up_val);
}

// Fast FQ8_0, FQ5_0, FQ4_0, and FIQ4_NL prompt MoE MMQ kernel (option moe_q8_fast): 64x128x64 tiles, 3-stage cp.async
// pipeline for both A and B, XOR-swizzled ldmatrix_x4 operands, 2x4 warp layout (2 CTAs/SM, or 1 by moe_q8_l1).
// Strictly ascending 32-value K accumulation matching k_moe_blocks_q8_mmq<F> bit-for-bit.  Packed types stage the
// file's packed blocks and decode in registers on the lane that multiplies them.
constexpr int kQ8FastBN = 128;
constexpr int kQ8FastBK = 64;
constexpr int kQ8FastStages = 3;
constexpr int kQ8FastWarps = 8;
constexpr int kQ8FastThreads = 32 * kQ8FastWarps;

template <class F>
constexpr bool kMoeFastType =
    std::is_same_v<F, FQ8_0> || std::is_same_v<F, FQ5_0> || std::is_same_v<F, FQ4_0> || std::is_same_v<F, FIQ4_NL>;

// B's staging of a column and a stage: bytes of weights, the copy that fits their alignment (a Q5_0 row is whole pairs
// of 20-byte blocks: 8; a Q4_0 or IQ4_NL row is whole pairs of 16-byte blocks: 16), and the row step.  48 bytes = 12
// banks: 8 columns' words of nibbles never share a bank.
template <class F>
struct MoeFastB {
  static constexpr int kBytes = kQ8FastBK, kChunk = 16, kRow = kQ8FastBK;
};
template <>
struct MoeFastB<FQ5_0> {
  static constexpr int kBytes = kQ8FastBK / FQ5_0::kValues * FQ5_0::kStride, kChunk = 8, kRow = 48;
};
template <>
struct MoeFastB<FQ4_0> {
  static constexpr int kBytes = kQ8FastBK / FQ4_0::kValues * FQ4_0::kStride, kChunk = 16, kRow = 48;
};
template <>
struct MoeFastB<FIQ4_NL> {
  static constexpr int kBytes = kQ8FastBK / FIQ4_NL::kValues * FIQ4_NL::kStride, kChunk = 16, kRow = 48;
};

template <class F>
struct MoeQ8FastSmem {
  alignas(16) int8_t a[kQ8FastStages][kMmqRows][kQ8FastBK];
  alignas(16) int8_t b[kQ8FastStages][kQ8FastBN][MoeFastB<F>::kRow];
  alignas(16) float da[kQ8FastStages][kMmqRows][2];
  alignas(16) uint16_t db[kQ8FastStages][kQ8FastBN][2];
  int pids[kMmqRows];
  int rids[kMmqRows];
};

__device__ __forceinline__ int q8_swz(int r, int c) { return (c ^ ((r >> 1) & 3)) << 4; }

// OUT16 (down, option moe_pairs_f16): the pairs in binary16 at out (MoeScratch::down16), each rounded once.
// Q8_RELU2 (gateless up, FLYX_MOE_RELU2): contiguous 128-column tile (32 cols/warp = 1 Q8_0 group, I % 32 == 0)
// applying relu2 and warp-shuffle Q8 quantization with zero SMEM straight into q8_out (0-ULP bit-identical to
// unfused k_moe_q8_0_mmq_fast + swiglu_moe_q8), relu2 at relu2_limit (the experts' act_limit; 0: the plain square).
template <class F, bool IS_DOWN, bool OUT16 = false, bool Q8_RELU2 = false>
__global__ void __launch_bounds__(kQ8FastThreads, 2)
    k_moe_q8_0_mmq_fast(const int8_t* q8_a, const float* q8_d, const uint8_t* __restrict__ W,
                        const uint16_t* __restrict__ D, const float* __restrict__ RS,
                        const uint8_t* __restrict__ W_up, const uint16_t* __restrict__ D_up,
                        const float* __restrict__ RS_up, int N_exp, int I_or_H, int K, const MoeTask* tasks,
                        const int* n_tasks, const int* pairs, int top_k, float situ_beta, float situ_linear_beta,
                        float relu2_limit, float* __restrict__ out, int ld_out, int fuse, ExpertGroupTable gt,
                        ExpertGroupTable gt_up, MoeQ8Out q8_out = {}) {
  static_assert(kMoeFastType<F>);
  static_assert(!(IS_DOWN && Q8_RELU2));
  static_assert(!(OUT16 && !IS_DOWN));
  static constexpr bool CONTIG = IS_DOWN || Q8_RELU2;
  static constexpr bool PACKED = !std::is_same_v<F, FQ8_0>;
  static constexpr int BB = MoeFastB<F>::kBytes, BC = MoeFastB<F>::kChunk, BCH = BB / BC;
  static constexpr int BL = (kQ8FastBN * BCH + kQ8FastThreads - 1) / kQ8FastThreads;  // B copies a thread and stage
  static_assert(BB % BC == 0);
  pdl_trigger();
  pdl_wait();
  const int task = int(blockIdx.y);
  if (task >= *n_tasks) return;
  const MoeTask tk = tasks[task];
  int e = tk.expert;
  const int nb = tk.nb;
  {
    MoeAct no_shift{};
    resolve_expert_group_gu<false, !CONTIG>(gt, gt_up, e, W, D, RS, W_up, D_up, RS_up, no_shift, I_or_H);
  }

  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& sm = *reinterpret_cast<MoeQ8FastSmem<F>*>(smem_raw);
  const int tid = int(threadIdx.x), lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
  if (tid < kMmqRows) {
    const int pid = tid < nb ? pairs[tk.p0 + tid] : -1;
    sm.pids[tid] = pid;
    sm.rids[tid] = pid < 0 ? -1 : (IS_DOWN ? pid : (pid / top_k));
  }
  __syncthreads();

  const int N_work = CONTIG ? N_exp : I_or_H;
  const int n0 = int(blockIdx.x) * (CONTIG ? kQ8FastBN : (kQ8FastBN / 2));
  const int warp_m = warp >> 2;  // 0..1 (32 rows each: 2 slices of 16)
  const int warp_n = warp & 3;   // 0..3 (32 cols contiguous for down/Q8_RELU2, or 16 gate + 16 up)
  const int w_col = CONTIG ? (32 * warp_n) : (16 * warp_n);
  const int slices = (nb + 15) >> 4, staged = 16 * slices;
  const bool live = (n0 + w_col < N_work) && (2 * warp_m < slices);
  const int units = K >> 5, ktiles = K / kQ8FastBK;

  auto b_row = [&](int br, bool* ok, bool* is_up) {
    const bool up_half = !CONTIG && br >= kQ8FastBN / 2;
    const int oc = n0 + (CONTIG ? br : (br & (kQ8FastBN / 2 - 1)));
    const int col = (up_half && !W_up) ? (I_or_H + oc) : oc;
    *ok = oc < N_work && col < N_exp;
    *is_up = up_half && W_up != nullptr;
    return size_t(e) * N_exp + min(col, N_exp - 1);
  };

  // Precompute per-thread cp.async addresses once outside the K loop.
  const int a_chunks = staged * 4;  // <= 256 == kQ8FastThreads
  const int ar_ld = tid >> 2, ac_ld = tid & 3;
  const int a_swz_ld = q8_swz(ar_ld, ac_ld);
  const int a_rid_ld = tid < a_chunks ? sm.rids[ar_ld] : -1;
  const int8_t* const a_src0 = a_rid_ld >= 0 ? q8_a + size_t(a_rid_ld) * K + 16 * ac_ld : q8_a;

  const size_t b_row_bytes = size_t(K / F::kValues) * F::kStride;
  const uint8_t* b_src0[BL];
  int b_dst[BL];  // -1: none (the last stripe of a tile that is no multiple of the threads)
  bool b_ok[BL];
#pragma unroll
  for (int j = 0; j < BL; ++j) {
    const int i = tid + kQ8FastThreads * j, br = i / BCH, c = i % BCH;
    const bool in = kQ8FastBN * BCH % kQ8FastThreads == 0 || br < kQ8FastBN;
    bool b_up = false;
    const size_t wr = b_row(in ? br : 0, &b_ok[j], &b_up);
    b_src0[j] = b_ok[j] ? ((b_up ? W_up : W) + wr * b_row_bytes + BC * c) : W;
    b_dst[j] = in ? br * MoeFastB<F>::kRow + (PACKED ? BC * c : q8_swz(br, c)) : -1;
  }

  const int da_rid_ld = tid < staged ? sm.rids[tid] : -1;
  const float* const da_src0 = da_rid_ld >= 0 ? q8_d + size_t(da_rid_ld) * units : q8_d;
  bool db_ok = false, db_up = false;
  const int db_br = tid - 64;
  const size_t db_wr = (tid >= 64 && tid < 64 + kQ8FastBN) ? b_row(db_br, &db_ok, &db_up) : 0;
  const uint16_t* const db_src0 = db_ok ? ((db_up ? D_up : D) + db_wr * units) : D;

  auto load_stage = [&](int st, int kt) {
    const size_t k_off = size_t(kt) * kQ8FastBK;
    const size_t u_off = size_t(kt) * 2;
    if (tid < a_chunks) {
      cp_async16(&sm.a[st][ar_ld][a_swz_ld], a_rid_ld >= 0 ? a_src0 + k_off : q8_a, a_rid_ld >= 0);
    }
#pragma unroll
    for (int j = 0; j < BL; ++j) {
      const uint8_t* src = b_ok[j] ? b_src0[j] + size_t(kt) * BB : W;
      if constexpr (PACKED) {
        if (b_dst[j] >= 0) {
          if constexpr (BC == 8) cp_async8(&sm.b[st][0][0] + b_dst[j], src, b_ok[j]);
          else cp_async16(&sm.b[st][0][0] + b_dst[j], src, b_ok[j]);
        }
      } else {
        cp_async16(&sm.b[st][0][0] + b_dst[j], src, b_ok[j]);
      }
    }
    if (tid < staged) {
      cp_async8(&sm.da[st][tid][0], da_rid_ld >= 0 ? da_src0 + u_off : q8_d, da_rid_ld >= 0);
    } else if (tid >= 64 && tid < 64 + kQ8FastBN) {
      cp_async4(&sm.db[st][db_br][0], db_ok ? db_src0 + u_off : D, db_ok);
    }
  };

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  const int bt[2] = {w_col, CONTIG ? (w_col + 16) : (kQ8FastBN / 2 + w_col)};

#pragma unroll
  for (int s = 0; s < kQ8FastStages - 1; ++s) {
    if (s < ktiles) load_stage(s, s);
    cp_async_commit();
  }
  for (int kt = 0; kt < ktiles; ++kt) {
    const int st = kt % kQ8FastStages;
    cp_async_wait<kQ8FastStages - 2>();
    __syncthreads();
    {
      const int nk = kt + kQ8FastStages - 1;
      if (nk < ktiles) load_stage(nk % kQ8FastStages, nk);
      cp_async_commit();
    }
    if (!live) continue;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t bf[4][2];
      float dw[4][2];
      if constexpr (PACKED) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          const int8_t* blk = &sm.b[st][bt[ni >> 1] + 8 * (ni & 1) + g][ks * F::kStride];
          if constexpr (std::is_same_v<F, FQ5_0>)
            fragment_of_fifths(reinterpret_cast<const uint8_t*>(blk), t4, 0x10101010u, bf[ni]);
          else if constexpr (std::is_same_v<F, FIQ4_NL>)
            fragment_of_iq4_nl(reinterpret_cast<const uint8_t*>(blk), t4, bf[ni]);
          else
            fragment_of_nibbles(reinterpret_cast<const uint8_t*>(blk), t4, 0x08080808u, bf[ni]);
        }
      } else {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int r = bt[p] + (lane & 7) + 8 * (lane >> 4);
          const int c = 2 * ks + ((lane >> 3) & 1);
          uint32_t b4[4];
          ldmatrix_x4(b4, &sm.b[st][r][q8_swz(r, c)]);
          bf[2 * p][0] = b4[0], bf[2 * p][1] = b4[1];
          bf[2 * p + 1][0] = b4[2], bf[2 * p + 1][1] = b4[3];
        }
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int br = bt[ni >> 1] + 8 * (ni & 1) + 2 * t4;
        dw[ni][0] = half_of(sm.db[st][br][ks]);
        dw[ni][1] = half_of(sm.db[st][br + 1][ks]);
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int sl = 2 * warp_m + mi;
        if (sl >= slices) break;
        uint32_t af[4];
        const int ar = sl * 16 + (lane & 15), ac = 2 * ks + (lane >> 4);
        ldmatrix_x4(af, &sm.a[st][ar][q8_swz(ar, ac)]);
        const float dr[2] = {sm.da[st][sl * 16 + g][ks], sm.da[st][sl * 16 + g + 8][ks]};
        int c0[4][4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
          mma_s8_k32_zero(c0[ni], af, bf[ni]);
#else
          c0[ni][0] = c0[ni][1] = c0[ni][2] = c0[ni][3] = kMagicBits;
          mma_s8_k32(c0[ni], af, bf[ni]);
#endif
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
          for (int e4 = 0; e4 < 4; ++e4) {
            const int h = e4 >> 1, c = e4 & 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
            const float s0f = __int2float_rn(c0[ni][e4]);
#else
            const float s0f = __int_as_float(c0[ni][e4]) - kMagic;
#endif
            acc[mi][ni][e4] = fmaf(s0f, dr[h] * dw[ni][c], acc[mi][ni][e4]);
          }
        }
      }
    }
  }
  cp_async_wait<0>();
  if (!live) return;

  const float rs = RS ? RS[e] : 1.f;
  if constexpr (Q8_RELU2) {
    const int grp = (n0 + w_col) >> 5;
    const int i_units = I_or_H >> 5;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int sl = 2 * warp_m + mi;
      if (sl >= slices) break;
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int r = sl * 16 + g + 8 * hr;
        const bool valid = r < nb;
        float rv0[4], rv1[4];
        float mx = 0.f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          rv0[ni] = valid ? relu2(acc[mi][ni][2 * hr] * rs, relu2_limit) : 0.f;
          rv1[ni] = valid ? relu2(acc[mi][ni][2 * hr + 1] * rs, relu2_limit) : 0.f;
          mx = fmaxf(mx, fmaxf(fabsf(rv0[ni]), fabsf(rv1[ni])));
        }
        // All 32 warp lanes execute shuffles; each 4-lane t4 group shares row r and reduces all 32 cols of grp.
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float dg = mx / 127.f;
        int q0[4], q1[4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          q0[ni] = q8_of(rv0[ni], dg);
          q1[ni] = q8_of(rv1[ni], dg);
        }
        int s0 = 0, s1 = 0;
        if (q8_out.q8_s) {
          s0 = q0[0] + q1[0] + q0[1] + q1[1];
          s1 = q0[2] + q1[2] + q0[3] + q1[3];
          s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
          s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
          s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
          s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
        }
        if (valid) {
          const size_t pid = size_t(sm.pids[r]);
          int8_t* dst = q8_out.q8_a + pid * I_or_H + n0 + w_col;
#pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            const uint16_t pair =
                uint16_t(uint8_t(int8_t(q0[ni]))) | (uint16_t(uint8_t(int8_t(q1[ni]))) << 8);
            *reinterpret_cast<uint16_t*>(dst + 8 * ni + 2 * t4) = pair;
          }
          if (t4 == 0) {
            q8_out.q8_d[pid * i_units + grp] = dg;
            if (q8_out.q8_s) {
              const size_t s_at = (pid * i_units + grp) * 2;
              q8_out.q8_s[s_at] = dg * float(s0);
              q8_out.q8_s[s_at + 1] = dg * float(s1);
            }
          }
        }
      }
    }
    return;
  }
  const float rs_u = (!IS_DOWN && W_up) ? (RS_up ? RS_up[e] : 1.f) : rs;
  const bool vec2 = (ld_out & 1) == 0 && (reinterpret_cast<uintptr_t>(out) & 7u) == 0;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int sl = 2 * warp_m + mi;
    if (sl >= slices) break;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = sl * 16 + g + 8 * hr;
      if (r >= nb) continue;
      float* o = out + size_t(sm.pids[r]) * ld_out;
#pragma unroll
      for (int ni = 0; ni < (IS_DOWN ? 4 : 2); ++ni) {
        const int col0 = n0 + w_col + 8 * ni + 2 * t4;
        if (col0 >= N_work) continue;
        const float v0 = acc[mi][ni][2 * hr] * rs;
        const float v1 = acc[mi][ni][2 * hr + 1] * rs;
        if constexpr (IS_DOWN && OUT16) {
          auto clamp_f16 = [](float x) { return isfinite(x) ? fminf(fmaxf(x, -65504.f), 65504.f) : x; };
          const float c0 = clamp_f16(v0), c1 = clamp_f16(v1);
          __half* o16 = reinterpret_cast<__half*>(out) + size_t(sm.pids[r]) * ld_out;
          if (col0 + 1 < N_work && ((size_t(sm.pids[r]) * ld_out + col0) & 1) == 0) {
            *reinterpret_cast<__half2*>(o16 + col0) = __floats2half2_rn(c0, c1);
          } else {
            o16[col0] = __float2half_rn(c0);
            if (col0 + 1 < N_work) o16[col0 + 1] = __float2half_rn(c1);
          }
        } else if constexpr (IS_DOWN) {
          if (vec2 && col0 + 1 < N_work) {
            *reinterpret_cast<float2*>(o + col0) = make_float2(v0, v1);
          } else {
            o[col0] = v0;
            if (col0 + 1 < N_work) o[col0 + 1] = v1;
          }
        } else if (fuse) {
          const float r0 = moe_situ(v0, acc[mi][ni + 2][2 * hr] * rs_u, situ_beta, situ_linear_beta);
          if (col0 + 1 < N_work) {
            const float r1 = moe_situ(v1, acc[mi][ni + 2][2 * hr + 1] * rs_u, situ_beta, situ_linear_beta);
            if (vec2) *reinterpret_cast<float2*>(o + col0) = make_float2(r0, r1);
            else o[col0] = r0, o[col0 + 1] = r1;
          } else {
            o[col0] = r0;
          }
        } else {
          const float u0 = acc[mi][ni + 2][2 * hr] * rs_u;
          const float u1 = acc[mi][ni + 2][2 * hr + 1] * rs_u;
          if (vec2 && col0 + 1 < N_work && (I_or_H & 1) == 0 && col0 + 1 + I_or_H < N_exp) {
            *reinterpret_cast<float2*>(o + col0) = make_float2(v0, v1);
            *reinterpret_cast<float2*>(o + col0 + I_or_H) = make_float2(u0, u1);
          } else {
            o[col0] = v0;
            if (col0 + I_or_H < N_exp) o[col0 + I_or_H] = u0;
            if (col0 + 1 < N_work) {
              o[col0 + 1] = v1;
              if (col0 + 1 + I_or_H < N_exp) o[col0 + 1 + I_or_H] = u1;
            }
          }
        }
      }
    }
  }
}

template <class F, bool IS_DOWN>
void launch_mmq_q8_0_fast(const ExpertMat& W, int I_or_H, int K, int top_k, float situ_beta, float situ_linear_beta,
                          float* out, int ld_out, const MoeScratch* sc, int max_tiles, bool fuse, const Launch& L,
                          bool out16 = false, const ExpertGroupTable* gt = nullptr, const ExpertMat* W_up = nullptr,
                          const ExpertGroupTable* gt_up = nullptr) {
  const ExpertGroupTable gt_val = gt ? *gt : ExpertGroupTable{};
  const ExpertGroupTable gt_up_val = gt_up ? *gt_up : ExpertGroupTable{};
  const uint8_t* w_up_d = W_up ? W_up->blk.data : nullptr;
  const uint16_t* d_up_d = W_up ? W_up->blk.scales : nullptr;
  const float* rs_up_d = W_up ? W_up->rs : nullptr;
  constexpr size_t smem = sizeof(MoeQ8FastSmem<F>);
  static const bool ready = set_dynamic_smem(k_moe_q8_0_mmq_fast<F, IS_DOWN>, smem);
  (void)ready;
  const int N_work = IS_DOWN ? W.N : I_or_H;
  const dim3 grid(ceil_div(N_work, IS_DOWN ? kQ8FastBN : (kQ8FastBN / 2)), max_tiles);
  // The GPU table's moe_q8_l1: shared memory for one block an SM, the rest of it L1 (the driver's choice holds two).
  const int carveout = gemm_tuning_moe_q8_l1(opts(L).tuning) ? one_block_carveout(smem) : -1;
  if constexpr (IS_DOWN && kMoeFastType<F>) {
    if (out16) {  // option moe_pairs_f16
      static const bool ready16 = set_dynamic_smem(k_moe_q8_0_mmq_fast<F, true, true>, smem);
      (void)ready16;
      launch_dependent_carved(k_moe_q8_0_mmq_fast<F, true, true>, grid, dim3(kQ8FastThreads), smem, carveout, L,
                              sc->q8_a, sc->q8_d, W.blk.data, W.blk.scales, W.rs, (const uint8_t*)nullptr,
                              (const uint16_t*)nullptr, (const float*)nullptr, W.N, I_or_H, K, sc->tasks, sc->n_tasks,
                              sc->pairs, top_k, situ_beta, situ_linear_beta, 0.f, out, ld_out, int(fuse), gt_val,
                              ExpertGroupTable{}, MoeQ8Out{});
      return;
    }
  }
  launch_dependent_carved(k_moe_q8_0_mmq_fast<F, IS_DOWN>, grid, dim3(kQ8FastThreads), smem, carveout, L, sc->q8_a,
                          sc->q8_d, W.blk.data, W.blk.scales, W.rs, w_up_d, d_up_d, rs_up_d, W.N, I_or_H, K, sc->tasks,
                          sc->n_tasks, sc->pairs, top_k, situ_beta, situ_linear_beta, 0.f, out, ld_out, int(fuse),
                          gt_val, gt_up_val, MoeQ8Out{});
}

template <class F>
void moe_blocks_gu_mmq_q8out(const ExpertMat& W, int I, int K, int top_k, MoeQ8Out q8_out, const MoeScratch* sc,
                             int max_tiles, const Launch& L, const ExpertGroupTable* gt, float relu2_limit) {
  static_assert(kMoeFastType<F>, "moe_blocks_gu_mmq_q8out requires kMoeFastType<F>");
  if (!W.blk.q8 || !sc || !sc->q8_a || !sc->tasks || !sc->n_tasks || !sc->pairs || !q8_out.q8_a || !q8_out.q8_d ||
      (I % 32 != 0) || (K % kQ8FastBK != 0) || max_tiles <= 0)
    throw std::logic_error("moe_gate_up_mmq_q8out: invalid shape or scratch");
  const ExpertGroupTable gt_val = gt ? *gt : ExpertGroupTable{};
  constexpr size_t smem = sizeof(MoeQ8FastSmem<F>);
  static const bool ready = set_dynamic_smem(k_moe_q8_0_mmq_fast<F, false, false, true>, smem);
  (void)ready;
  const dim3 grid(ceil_div(W.N, kQ8FastBN), max_tiles);
  const int carveout = gemm_tuning_moe_q8_l1(opts(L).tuning) ? one_block_carveout(smem) : -1;
  launch_dependent_carved(k_moe_q8_0_mmq_fast<F, false, false, true>, grid, dim3(kQ8FastThreads), smem, carveout, L,
                          sc->q8_a, sc->q8_d, W.blk.data, W.blk.scales, W.rs, (const uint8_t*)nullptr,
                          (const uint16_t*)nullptr, (const float*)nullptr, W.N, I, K, sc->tasks, sc->n_tasks,
                          sc->pairs, top_k, 0.f, 0.f, relu2_limit, (float*)nullptr, 0, 0, gt_val,
                          ExpertGroupTable{}, q8_out);
}

// A moe_dp4a configuration's tile: C output columns a warp (gate/up pairs fused), U units a lane has in flight; 0 and
// 0, the original tiles: one pair a warp fused, two columns otherwise, the original prefetch depth and grouped loop.
template <int CFG, int C, int U>
struct MoeDp4aTile {
  static constexpr int cfg = CFG;
  static constexpr int columns = C;
  static constexpr int units = U;
};

// The dp4a kernel in configuration `cfg` (moe.cu's moe_dp4a_cfg: the options', the rules' or the original tiles;
// always one this build compiles for the type, op and row band, moe_dp4a_cfg_compiled).
template <class F, bool FUSE_ACT, bool IS_DOWN, bool MACT = false>
void launch_dp4a_q8(int cfg, const Tables& T, const ExpertMat& W, int I_or_H, int K, const int* eidx, int rows,
                    int top_k, MoeAct mact, float* out, int ld_out, const MoeScratch* sc, int max_tiles,
                    const Launch& L, bf16* act_bf16, bool exact_situ = false, BankRange bank = {},
                    const ExpertMat* W_up = nullptr, const ExpertGroupTable* gt = nullptr,
                    const ExpertGroupTable* gt_up = nullptr, bool pdl_preload = false) {
  const int N_exp = IS_DOWN ? I_or_H : W.N;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const uint8_t* w_up_d = W_up ? W_up->blk.data : nullptr;
  const uint16_t* d_up_d = W_up ? W_up->blk.scales : nullptr;
  const float* rs_up_d = W_up ? W_up->rs : nullptr;
  const int bank_first = bank.first >= 0 ? bank.first : 0;
  const int bank_count = bank.first >= 0 ? bank.count : 0;
  const ExpertGroupTable gt_val = gt ? *gt : ExpertGroupTable{};
  const ExpertGroupTable gt_up_val = gt_up ? *gt_up : ExpertGroupTable{};
  static_assert(is_moe_dp4a_half_default_type(F::kDtype) == (F::kValues == 32 && kNoLocalTable<F>),
                "is_moe_dp4a_half_default_type must match F::kValues == 32 && kNoLocalTable<F>");
  // Half-warp down tile where K <= 512 (k_moe_blocks_q8_dp4a_half, 0-ULP bit-identical to full-warp moe_dp4a_tile):
  // default (moe_down_half == -1) consults the SKU [rules] moe_down table (keeping C = 2 on original 32-value
  // tables-free types and full-warp elsewhere, unless an explicit moe_dp4a override forced a full-warp config);
  // moe_down_half == 0 forces full-warp; moe_down_half in {1, 2, 4} runs half-warp C outputs/half-warp (2*C/warp)
  // whenever compiled for this type, row band, and loaded architecture.
  if constexpr (!FUSE_ACT && IS_DOWN && !MACT) {
    const KernelOptions& o = opts(L);
    if (K > 0 && K <= tables::kMoeDownHalfMaxK && o.moe_down_half != 0) {
      bool dp4a_forced = false;
      if (o.moe_dp4a >= 0) {
#if FLYX_TUNE_CANDIDATES
        dp4a_forced = moe_dp4a_cfg_compiled(F::kDtype, o.moe_dp4a, false, rows, 0, true);
#else
        dp4a_forced = o.moe_dp4a == tables::kMoeDp4aOriginal ||
                      (compiled_arch() > 0 &&
                       moe_dp4a_cfg_compiled(F::kDtype, o.moe_dp4a, false, rows, compiled_arch(), true));
#endif
      }
      const int half_c = moe_down_resolve_half(tables::kMoeDown, static_cast<size_t>(tables::kMoeDownCount),
                                               tables::rules_sku(o.tuning, tables::kFamilyMoeDown), F::kDtype, rows, K,
                                               o.moe_down_half, dp4a_forced, cfg);
      auto launch_half = [&](auto c_tag, auto direct_tag) {
        constexpr int C = decltype(c_tag)::value;
        constexpr bool DIRECT_R1 = decltype(direct_tag)::value;
        if constexpr (moe_dp4a_half_cfg_compiled(F::kDtype, C, DIRECT_R1 ? 1 : 2, 0)) {
#if !FLYX_TUNE_CANDIDATES
          if constexpr (!(C == 2 && is_moe_dp4a_half_default_type(F::kDtype))) {
            const int arch = compiled_arch();
            if (arch <= 0 || !moe_dp4a_half_cfg_compiled(F::kDtype, C, DIRECT_R1 ? 1 : 2, arch)) return false;
          }
#endif
          constexpr int WARPS = kNoLocalTable<F> && DIRECT_R1 ? 4 : kMoeDp4aWarps;
          const int nx = ceil_div(N_exp, WARPS * 2 * C), ny = DIRECT_R1 ? top_k : max_tiles;
          if (pdl_preload)
            launch_dependent(k_moe_blocks_q8_dp4a_half<F, DIRECT_R1, C, true>, dim3(ny, nx), dim3(32 * WARPS), L, T,
                             sc->q8_a, sc->q8_d, sc->q8_s, W.blk.data, W.blk.scales, W.rs, N_exp, K, eidx, sc->tasks,
                             sc->n_tasks, sc->pairs, out, ld_out, bank_first, bank_count, gt_val);
          else
            launch_dependent(k_moe_blocks_q8_dp4a_half<F, DIRECT_R1, C, false>, dim3(ny, nx), dim3(32 * WARPS), L, T,
                             sc->q8_a, sc->q8_d, sc->q8_s, W.blk.data, W.blk.scales, W.rs, N_exp, K, eidx, sc->tasks,
                             sc->n_tasks, sc->pairs, out, ld_out, bank_first, bank_count, gt_val);
          return true;
        } else {
          return false;
        }
      };
      auto try_half = [&](auto c_tag) {
        return rows == 1 ? launch_half(c_tag, std::true_type{}) : launch_half(c_tag, std::false_type{});
      };
      switch (half_c) {
        case 1:
          if (try_half(std::integral_constant<int, 1>{})) return;
          break;
        case 2:
          if (try_half(std::integral_constant<int, 2>{})) return;
          break;
        case 4:
          if (try_half(std::integral_constant<int, 4>{})) return;
          break;
        default: break;
      }
    }
  }
  auto run = [&](auto tile, auto direct) {
    constexpr bool DIRECT_R1 = decltype(direct)::value;
    constexpr int CFG = decltype(tile)::cfg;
    if constexpr (moe_dp4a_cfg_compiled(F::kDtype, CFG, FUSE_ACT, DIRECT_R1 ? 1 : 2, 0, IS_DOWN)) {
      constexpr int requested_c = decltype(tile)::columns, requested_u = decltype(tile)::units;
      constexpr int default_c = FUSE_ACT ? 1 : (kNoLocalTable<F> && DIRECT_R1 ? 1 : 2);
      constexpr int C = requested_c ? requested_c : default_c;
      constexpr int default_u =
          kNoLocalTable<F> ? (!FUSE_ACT ? 2 : 1) : (DIRECT_R1 && sizeof(typename F::Unit) <= 32 ? 2 : 1);
      constexpr int U = requested_u ? requested_u : default_u;
      constexpr bool EXPLICIT_CONFIG = requested_c != 0 || requested_u != 0;
      constexpr int WARPS = kNoLocalTable<F> && DIRECT_R1 ? 4 : kMoeDp4aWarps;
      const int nx = ceil_div(N_work, WARPS * C), ny = DIRECT_R1 ? top_k : max_tiles;
      const dim3 grid = kNoLocalTable<F> ? dim3(ny, nx) : dim3(nx, ny);
      launch_dependent(k_moe_blocks_q8_dp4a<F, FUSE_ACT, IS_DOWN, DIRECT_R1, CFG, C, U, EXPLICIT_CONFIG, MACT>, grid,
                       dim3(32 * WARPS), L, T, sc->q8_a, sc->q8_d, sc->q8_s, W.blk.data, W.blk.scales, W.rs,
                       w_up_d, d_up_d, rs_up_d, N_exp, I_or_H, K, eidx, sc->tasks, sc->n_tasks, sc->pairs, top_k,
                       moe_blocks_beta(mact), moe_situ_linear_beta(mact), out, ld_out, act_bf16, int(exact_situ),
                       bank_first, bank_count, mact, gt_val, gt_up_val);
      return true;
    } else {
      return false;
    }
  };
  auto launch = [&](auto tile) { return rows == 1 ? run(tile, std::true_type{}) : run(tile, std::false_type{}); };
  switch (cfg) {
#define X(i, C, U)                                        \
  case i:                                                 \
    if (launch(MoeDp4aTile<i, C, U>{})) return;           \
    break;
    FLYX_MOE_DP4A(X)
#undef X
    default: break;
  }
  throw std::runtime_error("moe dp4a: configuration " + std::to_string(cfg) + " is not compiled for block type " +
                           std::to_string(F::kDtype));
}

template <class F, int U = 1, int U_MULTI = U>
void launch_dp4a_q8_q8out(const Tables& T, const ExpertMat& W, int I, int K, const int* eidx, int rows, int top_k,
                          MoeAct mact, MoeQ8Out q8_out, const MoeScratch* sc, int max_tiles, const Launch& L,
                          bool exact_situ = false, BankRange bank = {}, const ExpertMat* W_up = nullptr,
                          const ExpertGroupTable* gt = nullptr, const ExpertGroupTable* gt_up = nullptr) {
  static_assert(kMoeQ8OutType<F>, "launch_dp4a_q8_q8out requires kMoeQ8OutType<F>");
  const int N_exp = W.N;
  const uint8_t* w_up_d = W_up ? W_up->blk.data : nullptr;
  const uint16_t* d_up_d = W_up ? W_up->blk.scales : nullptr;
  const float* rs_up_d = W_up ? W_up->rs : nullptr;
  const int bank_first = bank.first >= 0 ? bank.first : 0;
  const int bank_count = bank.first >= 0 ? bank.count : 0;
  const ExpertGroupTable gt_val = gt ? *gt : ExpertGroupTable{};
  const ExpertGroupTable gt_up_val = gt_up ? *gt_up : ExpertGroupTable{};
  const int nx = I >> 5;
  const bool gateless = mact.kind == FLYX_MOE_RELU2;
  auto dispatch = [&](auto gl_tag) {
    constexpr bool GL = decltype(gl_tag)::value;
    constexpr int U_R1 = (GL && kNoLocalTable<F> && sizeof(typename F::Unit) <= 20) ? 2 : U;
    if (rows == 1) {
      launch_dependent(k_moe_blocks_q8_dp4a_q8out<F, true, U_R1, GL>, dim3(top_k, nx), dim3(32 * 16), L, T, sc->q8_a,
                       sc->q8_d, sc->q8_s, W.blk.data, W.blk.scales, W.rs, w_up_d, d_up_d, rs_up_d, N_exp, I, K, eidx,
                       sc->tasks, sc->n_tasks, sc->pairs, top_k, moe_blocks_beta(mact), moe_situ_linear_beta(mact),
                       q8_out, int(exact_situ), bank_first, bank_count, mact, gt_val, gt_up_val);
    } else {
      launch_dependent(k_moe_blocks_q8_dp4a_q8out<F, false, U_MULTI, GL>, dim3(max_tiles, nx), dim3(32 * 16), L, T,
                       sc->q8_a, sc->q8_d, sc->q8_s, W.blk.data, W.blk.scales, W.rs, w_up_d, d_up_d, rs_up_d, N_exp, I,
                       K, eidx, sc->tasks, sc->n_tasks, sc->pairs, top_k, moe_blocks_beta(mact),
                       moe_situ_linear_beta(mact), q8_out, int(exact_situ), bank_first, bank_count, mact, gt_val,
                       gt_up_val);
    }
  };
  if (gateless) dispatch(std::true_type{});
  else dispatch(std::false_type{});
}

template <class F>
void moe_blocks_gu_q8out(const float*, int, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                         MoeAct mact, MoeQ8Out q8_out, const MoeScratch* sc, int max_tiles, const Launch& L,
                         bool exact_situ, BankRange bank, const ExpertMat* W_up, const ExpertGroupTable* gt,
                         const ExpertGroupTable* gt_up) {
  static_assert(kMoeQ8OutType<F>, "moe_blocks_gu_q8out requires kMoeQ8OutType<F>");
  if (!W.blk.q8 || !sc || !sc->q8_a || !q8_out.q8_a || !q8_out.q8_d || (I % 32 != 0) || (K <= 0) ||
      (K % F::kValues != 0) || sc->q8_capacity() < size_t(rows) * size_t(K) ||
      (rows > 1 && (!sc->tasks || max_tiles <= 0)))
    throw std::logic_error("moe_gate_up_q8out: packed Q8 blocks require staged rows with I % 32 == 0 and whole blocks");
  if (!moe_act_base(mact) && mact.kind != FLYX_MOE_RELU2)
    throw std::logic_error("moe_gate_up_q8out: requires SwiGLU, SiTU, or RELU2 without biases");
  // R = 1 (BT == 1) uses 2-pass C = 1 with cached activations: tables-free (kNoLocalTable<F>) compact units (<= 20 B)
  // prefetch U = 2 units (4 weight blocks/warp) to hide DRAM/PCIe latency, while UnitLocal (!kNoLocalTable<F>) types
  // keep U = 1 (<= 64 regs/thread, 2 CTAs/SM, 0 spills); multi-row rounds keep U_MULTI = 1 (BT == 1 2-pass C = 1,
  // BT == 2 single-pass C = 2, and BT == 4 pair-streaming at <= 64 regs/thread, 2 CTAs/SM, 0 spills).
  constexpr int U_GATED_R1 = (kNoLocalTable<F> && sizeof(typename F::Unit) <= 20) ? 2 : 1;
  launch_dp4a_q8_q8out<F, U_GATED_R1, 1>(block_tables(), W, I, K, eidx, rows, top_k, mact, q8_out, sc, max_tiles, L,
                                         exact_situ, bank, W_up, gt, gt_up);
}

// run(std::bool_constant<own>): an expert kernel's launch, own for the instances that read a MoeAct or down biases
// (the clamped SwiGLU and expert biases, gpt-oss's; GELU with gate|up biases), which MXFP4 blocks alone compile
// (bind.cpp refuses them on the other types).  GELU with no biases (moe_blocks_gelu: Gemma 4's) is not theirs: every
// type's other instances take it as a beta (moe_blocks_beta), so its launches pass own false.
template <class F, class Run>
void moe_blocks_own(bool own, const char* what, Run&& run) {
  if (!own) return run(std::false_type{});
  if constexpr (std::is_same_v<F, FMXFP4>) run(std::true_type{});
  else throw std::logic_error(std::string(what) + ": the clamped SwiGLU and expert biases on MXFP4 blocks alone");
}

template <class F>
void moe_blocks_gu(const float* x, int ldx, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                   MoeAct mact, bool fuse_act, float* out, int ld_out, const MoeScratch* sc, int max_tiles, int mma,
                   int dp4a, const Launch& L, bf16* act_bf16, bool exact_situ, BankRange bank,
                   const ExpertMat* W_up, const ExpertGroupTable* gt, const ExpertGroupTable* gt_up) {
  cudaStream_t st = L.st;
  const Tables T = block_tables();
  const int N_work = fuse_act ? I : W.N;
  // The fused activation gpt-oss's (launchers/moe.cuh moe_act_base): the kernels' instances of their own; GELU with no
  // biases (moe_blocks_gelu: Gemma 4's) the other instances', as a beta (moe_blocks_beta)
  const bool own = fuse_act && !moe_act_base(mact) && !moe_blocks_gelu(mact);
  const bool has_q8 = W.blk.q8 && sc && sc->q8_a && sc->q8_capacity() >= size_t(rows) * size_t(K);
  // Only the dp4a kernels that apply the activation write it in bf16: a round's, which moe_round_q8 promises.
  if (act_bf16 && !(fuse_act && has_q8 && !mma && (rows == 1 || (sc->tasks && max_tiles > 0))))
    throw std::runtime_error("moe_gate_up: bf16 activations asked of a kernel that writes float32");
  if (has_q8 && (rows == 1 || (sc->tasks && max_tiles > 0))) {
    if (mma == kMmqRows) {  // a prompt pass's chunk, one of a single row too (moe_mma_rows)
      if constexpr (kMoeFastType<F>) {
        // Its fused activation SiTU's of two betas: gpt-oss's (own) has no instance of it.
        if (opts(L).moe_q8_fast && K % kQ8FastBK == 0 && !own) {
          launch_mmq_q8_0_fast<F, false>(W, fuse_act ? I : (W.N + 1) / 2, K, top_k, moe_blocks_beta(mact),
                                      moe_situ_linear_beta(mact), out, ld_out, sc, max_tiles, fuse_act, L, false, gt,
                                      fuse_act ? W_up : nullptr, fuse_act ? gt_up : nullptr);
          return;
        }
      }
      if constexpr (moe_mmq_type(F::kDtype))
        // Raw columns: the matrix's W.N columns as two halves a warp computes side by side, the stacked gate|up's I
        // and I, a separate gate's or up's (W.N + 1) / 2 and the rest; each column the same sum either way.
        moe_blocks_own<F>(own, "moe_gate_up", [&](auto o) {
          launch_mmq_q8<F, false, o.value>(W, fuse_act ? I : (W.N + 1) / 2, K, top_k, mact, out, ld_out, sc,
                                           max_tiles, fuse_act, st, gt, fuse_act ? W_up : nullptr,
                                           fuse_act ? gt_up : nullptr);
        });
      else
        throw std::runtime_error("moe_gate_up: no prompt kernel for this block type");
    } else if (rows > 1 && mma) {
      if (fuse_act)
        moe_blocks_own<F>(own, "moe_gate_up", [&](auto o) {
          launch_mma_q8<F, true, false, o.value>(W, I, K, top_k, mact, out, ld_out, sc, max_tiles, mma, st,
                                                 exact_situ, gt);
        });
      else
        launch_mma_q8<F, false, false>(W, I, K, top_k, mact, out, ld_out, sc, max_tiles, mma, st, false, gt);
    } else if (fuse_act) {
      moe_blocks_own<F>(own, "moe_gate_up", [&](auto o) {
        launch_dp4a_q8<F, true, false, o.value>(dp4a, T, W, I, K, eidx, rows, top_k, mact, out, ld_out, sc, max_tiles,
                                                L, act_bf16, exact_situ, bank, W_up, gt, gt_up);
      });
    } else {
      launch_dp4a_q8<F, false, false>(dp4a, T, W, I, K, eidx, rows, top_k, mact, out, ld_out, sc, max_tiles, L,
                                      nullptr, false, bank, nullptr, gt);
    }
    return;
  }
  if (W.blk.q8) throw std::runtime_error("moe_gate_up: Q8 block experts require Q8 staging scratch");
  if (W_up) throw std::runtime_error("moe_gate_up: separate W_up requires Q8 staging scratch");
  const float beta = moe_blocks_beta(mact), lbeta = moe_situ_linear_beta(mact);
  if ((rows > 1 || bank.first >= 0) && sc && sc->tasks && max_tiles > 0) {
    const dim3 grid(ceil_div(N_work, 4), max_tiles);
    if (fuse_act)
      moe_blocks_own<F>(own, "moe_gate_up", [&](auto o) {
        k_moe_blocks_a16h_grouped<F, true, o.value><<<grid, 128, 0, st>>>(
            T, x, ldx, W.blk.data, W.blk.scales, W.rs, W.N, I, K, sc->tasks, sc->n_tasks, sc->pairs, top_k, beta,
            lbeta, out, ld_out, mact);
      });
    else
      k_moe_blocks_a16h_grouped<F, false><<<grid, 128, 0, st>>>(
          T, x, ldx, W.blk.data, W.blk.scales, W.rs, W.N, I, K, sc->tasks, sc->n_tasks, sc->pairs, top_k, beta, lbeta,
          out, ld_out, mact);
    return;
  }
  const dim3 grid(ceil_div(N_work, 4), top_k, rows);
  auto nostage = [&](auto fuse, auto o) {
    k_moe_blocks_gu_nostage<F, fuse.value, o.value><<<grid, 128, 0, st>>>(
        T, x, ldx, W.blk.data, W.blk.scales, W.rs, W.N, I, K, eidx, top_k, beta, lbeta, out, ld_out, mact);
  };
  if (fuse_act) moe_blocks_own<F>(own, "moe_gate_up", [&](auto o) { nostage(std::true_type{}, o); });
  else nostage(std::false_type{}, std::false_type{});
}

template <class F>
bool moe_blocks_down(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows,
                     int top_k, int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc,
                     int max_tiles, int mma, int dp4a, const Launch& L, BankRange bank, const float* bias,
                     const ExpertGroupTable* gt, bool pdl_preload) {
  cudaStream_t st = L.st;
  const Tables T = block_tables();
  const bool has_q8 =
      W.blk.q8 && sc && sc->q8_a && sc->down_buf && sc->q8_capacity() >= size_t(rows) * size_t(top_k) * size_t(K);
  if (sc && sc->down16) {  // option moe_pairs_f16: kMoeFastType prompt kernels (Q8_0, Q5_0, Q4_0) write binary16 pairs
    if constexpr (kMoeFastType<F>) {
      if (has_q8 && sc->tasks && max_tiles > 0 && mma == kMmqRows && opts(L).moe_q8_fast && K % kQ8FastBK == 0) {
        launch_mmq_q8_0_fast<F, true>(W, H, K, top_k, 0.f, 0.f, reinterpret_cast<float*>(sc->down16), H, sc, max_tiles,
                                   false, L, true, gt);
        return true;
      }
    }
    throw std::logic_error("moe_pairs_f16: a prompt pass's down GEMM on blocks that cannot write binary16 pairs");
  }
  if (has_q8 && (rows == 1 || (sc->tasks && max_tiles > 0))) {
    if (mma == kMmqRows) {  // a prompt pass's chunk, one of a single row too (moe_mma_rows)
      if constexpr (kMoeFastType<F>) {
        if (opts(L).moe_q8_fast && K % kQ8FastBK == 0) {
          launch_mmq_q8_0_fast<F, true>(W, H, K, top_k, 0.f, 0.f, sc->down_buf, H, sc, max_tiles, false, L, false, gt);
          return true;
        }
      }
      if constexpr (moe_mmq_type(F::kDtype))
        launch_mmq_q8<F, true>(W, H, K, top_k, MoeAct{}, sc->down_buf, H, sc, max_tiles, false, st, gt);
      else
        throw std::runtime_error("moe_down: no prompt kernel for this block type");
    } else if (rows > 1 && mma) {
      launch_mma_q8<F, false, true>(W, H, K, top_k, MoeAct{}, sc->down_buf, H, sc, max_tiles, mma, st, false, gt);
    } else {
      launch_dp4a_q8<F, false, true>(dp4a, T, W, H, K, eidx, rows, top_k, MoeAct{}, sc->down_buf, H, sc,
                                     max_tiles, L, nullptr, false, bank, nullptr, gt, nullptr, pdl_preload);
    }
    return true;
  }
  if (W.blk.q8) throw std::runtime_error("moe_down: Q8 block experts require Q8 staging scratch");
  if ((rows > 1 || bank.first >= 0) && sc && sc->tasks && sc->down_buf && max_tiles > 0) {
    k_moe_blocks_a16h_grouped<F, false><<<dim3(ceil_div(H, 4), max_tiles), 128, 0, st>>>(
        T, act, ld_act, W.blk.data, W.blk.scales, W.rs, H, H, K, sc->tasks, sc->n_tasks, sc->pairs, 1, 0.f, 0.f,
        sc->down_buf, H, MoeAct{});
    return true;
  }
  // Exact a16h fallback (rows == 1 or no tasks/down_buf): writes directly to out with weighted sum (the down biases
  // gpt-oss's instances add).
  const dim3 grid(ceil_div(H, 4), rows);
  moe_blocks_own<F>(bias != nullptr, "moe_down", [&](auto b) {
    k_moe_blocks_down_nostage<F, b.value><<<grid, 128, 0, st>>>(
        T, act, ld_act, W.blk.data, W.blk.scales, W.rs, H, K, eidx, ew, top_k, out, ld_out, int(accumulate), bias);
  });
  return false;
}

// ---- Hybrid cold experts: a visit's CPU pairs into the gate|up GEMM's output (hybrid.cu, weight-offload.md) ----
// A block a pair and 8 columns (the dp4a kernel's warps).  In time: the CPU's raw sums (__ldcv: host memory the CPU
// wrote after this kernel's last visit read it), then SiTU as moe_dp4a_tile applies it, written as it writes, fused or
// not.  Late: the pair's columns by moe_dp4a_tile itself, one column a warp, from the expert's pages: the GPU kernel's
// own bits, whichever way.
template <class F, bool FUSE_ACT>
__global__ void __launch_bounds__(32 * kMoeDp4aWarps) k_hybrid_finish(Tables T, HybridFinish a) {
  const HybridVisit& v = *a.visit;
  const int q = int(blockIdx.y);
  if (q >= v.count) return;
  const int pair = v.pair[q], slot = v.slot[q];
  if (!v.late) {
    if (a.only_if_late) return;
    const int N_work = FUSE_ACT ? a.I : a.N;
    const int col = int(blockIdx.x) * kMoeDp4aWarps + int(threadIdx.x);
    if (int(threadIdx.x) >= kMoeDp4aWarps || col >= N_work) return;
    const float* raw = a.box->out() + size_t(q) * a.box->ld_out;
    const size_t at = size_t(pair) * a.ld_out + col;
    if constexpr (FUSE_ACT) {
      const float value =
          moe_situ(__ldcv(raw + col), __ldcv(raw + col + a.I), a.situ_beta, a.situ_linear_beta, a.exact_situ);
      if (a.act_bf16) a.act_bf16[at] = __float2bfloat16_rn(value);
      else a.out[at] = value;
    } else {
      a.out[at] = __ldcv(raw + a.col_off + col);
    }
    return;
  }
  __shared__ typename F::Local local;
  __shared__ int s_pid[1], s_rid[1];
  F::tables(T, local);
  if (threadIdx.x == 0) {
    s_pid[0] = pair;
    s_rid[0] = pair / a.top_k;
  }
  __syncthreads();
  const uint8_t* W = a.W;
  const uint16_t* D = a.D;
  const float* RS = a.RS;
  const uint8_t* W_up = a.W_up;
  const uint16_t* D_up = a.D_up;
  const float* RS_up = a.RS_up;
  int local_slot = slot;
  if (a.gt.group_base && a.gt.group_experts > 0) {
    const int g = slot / a.gt.group_experts;
    local_slot = slot - g * a.gt.group_experts;
    const uint8_t* base = expert_group_base(a.gt, g);
    W = base + a.gt.data_off;
    D = reinterpret_cast<const uint16_t*>(base + a.gt.scales_off);
    RS = a.gt.has_rs ? reinterpret_cast<const float*>(base + a.gt.rs_off) : nullptr;
    if (a.gt_up.group_base && a.gt_up.group_experts > 0) {
      const uint8_t* base_up = expert_group_base(a.gt_up, g);
      W_up = base_up + a.gt_up.data_off;
      D_up = reinterpret_cast<const uint16_t*>(base_up + a.gt_up.scales_off);
      RS_up = a.gt_up.has_rs ? reinterpret_cast<const float*>(base_up + a.gt_up.rs_off) : nullptr;
    }
  }
  moe_dp4a_tile<F, FUSE_ACT, 1, 1, 1>(T, local, a.q8_a, a.q8_d, a.q8_s, W, D, RS, W_up, D_up, RS_up,
                                      a.N, a.I, a.K, local_slot, 1, s_pid, s_rid, a.situ_beta, a.situ_linear_beta,
                                      a.out, a.ld_out, a.act_bf16, a.exact_situ, MoeAct{});
}

template <class F>
void moe_blocks_hybrid_finish(const HybridFinish& a, bool fuse_act, int pairs, cudaStream_t st) {
  const Tables T = block_tables();
  const dim3 grid(ceil_div(fuse_act ? a.I : a.N, kMoeDp4aWarps), pairs);
  if (fuse_act) k_hybrid_finish<F, true><<<grid, 32 * kMoeDp4aWarps, 0, st>>>(T, a);
  else k_hybrid_finish<F, false><<<grid, 32 * kMoeDp4aWarps, 0, st>>>(T, a);
}

// Whole-expert hybrid down finish: coalesced host->device copy when in time, or dp4a down from late-staged activations.
template <class F>
__global__ void __launch_bounds__(32 * kMoeDp4aWarps) k_hybrid_finish_down(Tables T, HybridFinish a) {
  const HybridVisit& v = *a.visit;
  const int q = int(blockIdx.y);
  if (q >= v.count) return;
  const int pair = v.pair[q], slot = v.slot[q];
  if (!v.late) {
    const int col = int(blockIdx.x) * (32 * kMoeDp4aWarps) + int(threadIdx.x);
    if (col >= a.N) return;
    const float* raw = a.box->out() + size_t(q) * a.box->ld_out;
    a.out[size_t(pair) * a.ld_out + col] = __ldcv(raw + col);
    return;
  }
  __shared__ typename F::Local local;
  __shared__ int s_pid[1], s_rid[1];
  F::tables(T, local);
  if (threadIdx.x == 0) {
    s_pid[0] = pair;
    s_rid[0] = pair;
  }
  __syncthreads();
  const uint8_t* W = a.W;
  const uint16_t* D = a.D;
  const float* RS = a.RS;
  int local_slot = slot;
  if (a.gt.group_base && a.gt.group_experts > 0) {
    const int g = slot / a.gt.group_experts;
    local_slot = slot - g * a.gt.group_experts;
    const uint8_t* base = expert_group_base(a.gt, g);
    W = base + a.gt.data_off;
    D = reinterpret_cast<const uint16_t*>(base + a.gt.scales_off);
    RS = a.gt.has_rs ? reinterpret_cast<const float*>(base + a.gt.rs_off) : nullptr;
  }
  moe_dp4a_tile<F, false, 1, 1, 1>(T, local, a.q8_a, a.q8_d, a.q8_s, W, D, RS, nullptr, nullptr, nullptr, a.N,
                                   a.N, a.K, local_slot, 1, s_pid, s_rid, 0.f, 0.f, a.out, a.ld_out, nullptr, false,
                                   MoeAct{});
}

template <class F>
void moe_blocks_hybrid_finish_down(const HybridFinish& a, int pairs, cudaStream_t st) {
  const Tables T = block_tables();
  const dim3 grid(ceil_div(a.N, kMoeDp4aWarps), pairs);
  k_hybrid_finish_down<F><<<grid, 32 * kMoeDp4aWarps, 0, st>>>(T, a);
}

template <class F>
const MoeBlockOps* moe_block_ops_one() {
  void (*finish)(const HybridFinish&, bool, int, cudaStream_t) = nullptr;
  void (*finish_down)(const HybridFinish&, int, cudaStream_t) = nullptr;
  void (*gu_q8out)(const float*, int, const ExpertMat&, const int*, int, int, int, int, MoeAct, MoeQ8Out,
                   const MoeScratch*, int, const Launch&, bool, BankRange, const ExpertMat*,
                   const ExpertGroupTable*, const ExpertGroupTable*) = nullptr;
  void (*gu_mmq_q8out)(const ExpertMat&, int, int, int, MoeQ8Out, const MoeScratch*, int, const Launch&,
                       const ExpertGroupTable*, float) = nullptr;
  if constexpr (moe_hybrid_type(F::kDtype)) finish = &moe_blocks_hybrid_finish<F>;
  if constexpr (moe_hybrid_down_type(F::kDtype)) finish_down = &moe_blocks_hybrid_finish_down<F>;
  if constexpr (kMoeQ8OutType<F>) gu_q8out = &moe_blocks_gu_q8out<F>;
  if constexpr (kMoeFastType<F>) gu_mmq_q8out = &moe_blocks_gu_mmq_q8out<F>;
  static const MoeBlockOps ops{F::kFlatRun != 0, moe_mmq_type(F::kDtype), &moe_blocks_gu<F>, &moe_blocks_down<F>,
                               finish, finish_down, false, &moe_wide_rows<F>, gu_q8out, gu_mmq_q8out};
  return &ops;
}

template <class... Fs>
const MoeBlockOps* moe_block_ops_of(int dtype) {
  const MoeBlockOps* found = nullptr;
  ((found = !found && dtype == Fs::kDtype ? moe_block_ops_one<Fs>() : found), ...);
  return found;
}

}  // namespace
}  // namespace flyx::cuda
