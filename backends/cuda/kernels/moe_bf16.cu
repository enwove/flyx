// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Sparse MoE experts of bf16 rows on float32 activations: one fixed K tile of kMoeKT values and the warp's xor tree, a
// row's bits the same alone and in any task (prompt passes: moe_bf16_pass, on the tensor cores).
#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/expert_base.cuh"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/gemm_internal.h"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/rows.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/moe_act.cuh"
#include "backends/cuda/kernels/moe_bf16_expert.cuh"
#include "backends/cuda/kernels/moe_blocks_ops.h"
#include "backends/cuda/kernels/moe_internal.h"

namespace flyx::cuda {

namespace {

constexpr int kMoeWarps = 4;
constexpr int kMoeKT = 1024;

// ---- BF16 Expert Kernels (float32 activations, compacted work tiles + xor tree) -----------
template <int BT>
__device__ __forceinline__ void stage_f32_tile(const float* __restrict__ x, int ldx, const int* row_ids, int nb, int k0,
                                               int kt, float sm[BT][kMoeKT]) {
  for (int idx = threadIdx.x; idx < nb * kt; idx += blockDim.x) {
    const int b = idx / kt, j = idx - b * kt;
    sm[b][j] = x[size_t(row_ids[b]) * ldx + k0 + j];
  }
}

// Columns a warp of the bf16 expert kernels takes: a row alone's one (blocks enough for every SM), a grouped launch's
// (rounds, and the passes moe_bf16_pass does not take) gate|up two (two rows each, gate and up, where fused) and down
// four, whose rows (an expert's inner width) are short.
// A column's sums are the same at any width.
constexpr int kBf16RowCols = 1, kBf16GuCols = 2, kBf16DownCols = 4;

// 8 values of a weight row's tile at j: one 16-byte load where aligned and whole, else one at a time (0 past kt).
__device__ __forceinline__ void bf16_load8(const bf16* __restrict__ w, int j, int kt, bool aligned, float wv[8]) {
  if (aligned && j + 8 <= kt) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(w + j));
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(h[q]);
      wv[2 * q] = f.x;
      wv[2 * q + 1] = f.y;
    }
  } else {
#pragma unroll
    for (int q = 0; q < 8; ++q) wv[q] = j + q < kt ? __bfloat162float(w[j + q]) : 0.f;
  }
}

// NW weight rows' tiles [k0, k0 + kt) against up to BT staged rows: lane l takes the 8 values at 8 l + 256 i of each,
// ascending, the NW rows' loads issued together; each (row, staged row) sum is the same whatever NW and BT are and
// whether a load is one of 16 bytes or eight of one value (a row's bits do not depend on the rows taken with it).
template <int BT, int NW>
__device__ __forceinline__ void bf16_rows_step(const bf16* const (&w_rows)[NW], int k0, int kt, int lane, int nb,
                                               const float sm[BT][kMoeKT], float (&acc)[NW][BT]) {
  const bf16* w[NW];
  bool aligned[NW];
#pragma unroll
  for (int c = 0; c < NW; ++c) {
    w[c] = w_rows[c] + k0;
    aligned[c] = (reinterpret_cast<uintptr_t>(w[c]) & 15) == 0;
  }
#pragma unroll 2
  for (int j = 8 * lane; j < kt; j += 256) {
    float wv[NW][8];
#pragma unroll
    for (int c = 0; c < NW; ++c) bf16_load8(w[c], j, kt, aligned[c], wv[c]);
    if (j + 8 <= kt) {
#pragma unroll
      for (int b = 0; b < BT; ++b) {
        if (b >= nb) break;
        const float4 x0 = *reinterpret_cast<const float4*>(&sm[b][j]);
        const float4 x1 = *reinterpret_cast<const float4*>(&sm[b][j + 4]);
#pragma unroll
        for (int c = 0; c < NW; ++c) {
          float a = acc[c][b];
          a = __fmaf_rn(x0.x, wv[c][0], a);
          a = __fmaf_rn(x0.y, wv[c][1], a);
          a = __fmaf_rn(x0.z, wv[c][2], a);
          a = __fmaf_rn(x0.w, wv[c][3], a);
          a = __fmaf_rn(x1.x, wv[c][4], a);
          a = __fmaf_rn(x1.y, wv[c][5], a);
          a = __fmaf_rn(x1.z, wv[c][6], a);
          a = __fmaf_rn(x1.w, wv[c][7], a);
          acc[c][b] = a;
        }
      }
    } else {
#pragma unroll
      for (int b = 0; b < BT; ++b) {
        if (b >= nb) break;
#pragma unroll
        for (int c = 0; c < NW; ++c)
          for (int q = 0; q < 8 && j + q < kt; ++q) acc[c][b] = __fmaf_rn(sm[b][j + q], wv[c][q], acc[c][b]);
      }
    }
  }
}

// The bf16 round kernels.  MACT: gpt-oss's fused activation (moe_act_of), mact at the end where the other instances
// read none.
template <bool FUSE_ACT, bool MACT = false>
__global__ void __launch_bounds__(32 * kMoeWarps)
    k_moe_bf16_gu_decode(const float* __restrict__ x, int ldx, const bf16* __restrict__ W, const float* __restrict__ RS,
                         int N_exp, int I, int K, const int* __restrict__ eidx, int top_k, float situ_beta,
                         float situ_linear_beta, int exact_situ, float* __restrict__ out, int ld_out, MoeAct mact,
                         ExpertGroupTable gt) {
  static_assert(!MACT || FUSE_ACT);
  pdl_trigger();
  constexpr int CW = kBf16RowCols, NW = FUSE_ACT ? 2 * CW : CW;
  __shared__ __align__(16) float sm[1][kMoeKT];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col0 = (blockIdx.x * kMoeWarps + warp) * CW;
  const int N_work = FUSE_ACT ? I : N_exp;
  const int k_slot = blockIdx.y, r = blockIdx.z;
  const int e = eidx[r * top_k + k_slot];
  if (e < 0) return;  // a pair the hybrid cold experts hand the CPU (hybrid_publish)
  const Bf16Expert ex = bf16_expert(gt, W, RS, e, N_exp, K);
  const float rs = ex.scale;
  const bf16* rows[NW];
#pragma unroll
  for (int c = 0; c < CW; ++c) {
    rows[c] = ex.w + size_t(min(col0 + c, N_exp - 1)) * K;
    if constexpr (FUSE_ACT) rows[CW + c] = ex.w + size_t(min(col0 + c + I, N_exp - 1)) * K;
  }
  float acc[NW][1] = {};
  const int rids[1] = {r};
  for (int k0 = 0; k0 < K; k0 += kMoeKT) {
    const int kt = min(kMoeKT, K - k0);
    stage_f32_tile<1>(x, ldx, rids, 1, k0, kt, sm);
    __syncthreads();
    if (col0 < N_work) bf16_rows_step<1, NW>(rows, k0, kt, lane, 1, sm, acc);
    __syncthreads();
  }
#pragma unroll
  for (int c = 0; c < CW; ++c) {
    const int col = col0 + c;
    if (col >= N_work) break;
    const float g = warp_tree_sum(acc[c][0]) * rs;
    if constexpr (FUSE_ACT) {
      const float u = warp_tree_sum(acc[CW + c][0]) * rs;
      if (lane == 0)
        out[size_t(r * top_k + k_slot) * ld_out + col] =
            moe_act_of<MACT>(mact, situ_beta, situ_linear_beta, g, u, e, col, I, exact_situ != 0);
    } else if (lane == 0) {
      out[size_t(r * top_k + k_slot) * ld_out + col] = g;
    }
  }
}

// BIAS: the down biases added as k_moe_weighted_sum adds them (gpt-oss's instance); the other reads no bias.
template <bool BIAS>
__global__ void __launch_bounds__(32 * kMoeWarps)
    k_moe_bf16_down_decode(const float* __restrict__ act, int ld_act, const bf16* __restrict__ W,
                           const float* __restrict__ RS, int H, int K, const int* __restrict__ eidx,
                           const float* __restrict__ ew, int top_k, float* __restrict__ out, int ld_out,
                           int accumulate, const float* __restrict__ bias, ExpertGroupTable gt) {
  pdl_trigger();
  constexpr int CW = kBf16RowCols;
  __shared__ __align__(16) float sm[1][kMoeKT];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col0 = (blockIdx.x * kMoeWarps + warp) * CW;
  const int r = blockIdx.y;
  float total[CW] = {};
  // The row's experts, found a slot a lane: their reads of the table wait together, not one after another.
  Bf16Expert found{};
  for (int k_slot = 0; k_slot < top_k; ++k_slot) {
    if (k_slot % 32 == 0 && k_slot + lane < top_k)
      found = bf16_expert(gt, W, RS, eidx[r * top_k + k_slot + lane], H, K);
    const Bf16Expert ex = bf16_expert_of_lane(found, k_slot % 32);
    const float rs = ex.scale;
    const bf16* rows[CW];
#pragma unroll
    for (int c = 0; c < CW; ++c) rows[c] = ex.w + size_t(min(col0 + c, H - 1)) * K;
    const int rids[1] = {r * top_k + k_slot};
    float acc[CW][1] = {};
    for (int k0 = 0; k0 < K; k0 += kMoeKT) {
      const int kt = min(kMoeKT, K - k0);
      stage_f32_tile<1>(act, ld_act, rids, 1, k0, kt, sm);
      __syncthreads();
      if (col0 < H) bf16_rows_step<1, CW>(rows, k0, kt, lane, 1, sm, acc);
      __syncthreads();
    }
#pragma unroll
    for (int c = 0; c < CW; ++c) {
      const int col = col0 + c;
      if (col >= H) break;
      float v = warp_tree_sum(acc[c][0]) * rs;
      if (BIAS && bias) v += bias[size_t(eidx[r * top_k + k_slot]) * H + col];  // as k_moe_weighted_sum adds it
      if (lane == 0) total[c] = __fmaf_rn(ew[r * top_k + k_slot], v, total[c]);
    }
  }
#pragma unroll
  for (int c = 0; c < CW; ++c) {
    const int col = col0 + c;
    if (col >= H || lane != 0) break;
    float* dst = out + size_t(r) * ld_out + col;
    *dst = accumulate ? (*dst + total[c]) : total[c];
  }
}

template <bool FUSE_ACT, bool IS_DOWN, bool MACT = false>
__global__ void __launch_bounds__(32 * kMoeWarps)
    k_moe_bf16_grouped(const float* __restrict__ x, int ldx, const bf16* __restrict__ W, const float* __restrict__ RS,
                       int N_exp, int I_or_H, int K, const MoeTask* __restrict__ tasks, const int* __restrict__ n_tasks,
                       const int* __restrict__ pairs, int top_k, float situ_beta, float situ_linear_beta,
                       int exact_situ, float* __restrict__ out, int ld_out, MoeAct mact, ExpertGroupTable gt) {
  static_assert(!MACT || (FUSE_ACT && !IS_DOWN));
  constexpr int BT = 8, CW = IS_DOWN ? kBf16DownCols : kBf16GuCols, NW = FUSE_ACT ? 2 * CW : CW;
  const int tid_y = int(blockIdx.y);
  if (tid_y >= *n_tasks) return;
  const MoeTask tk = tasks[tid_y];
  const int e = tk.expert, nb = tk.nb;

  __shared__ __align__(16) float sm[BT][kMoeKT];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col0 = (blockIdx.x * kMoeWarps + warp) * CW;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const Bf16Expert ex = bf16_expert(gt, W, RS, e, N_exp, K);
  const float rs = ex.scale;
  const bf16* rows[NW];
#pragma unroll
  for (int c = 0; c < CW; ++c) {
    rows[c] = ex.w + size_t(min(col0 + c, N_exp - 1)) * K;
    if constexpr (FUSE_ACT) rows[CW + c] = ex.w + size_t(min(col0 + c + I_or_H, N_exp - 1)) * K;
  }

  int rids[BT], pids[BT];
#pragma unroll
  for (int b = 0; b < BT; ++b) {
    pids[b] = b < nb ? pairs[tk.p0 + b] : 0;
    rids[b] = IS_DOWN ? pids[b] : (pids[b] / top_k);
  }
  float acc[NW][BT] = {};
  for (int k0 = 0; k0 < K; k0 += kMoeKT) {
    const int kt = min(kMoeKT, K - k0);
    stage_f32_tile<BT>(x, ldx, rids, nb, k0, kt, sm);
    __syncthreads();
    if (col0 < N_work) bf16_rows_step<BT, NW>(rows, k0, kt, lane, nb, sm, acc);
    __syncthreads();
  }
#pragma unroll
  for (int c = 0; c < CW; ++c) {
    const int col = col0 + c;
    if (col >= N_work) break;
#pragma unroll
    for (int b = 0; b < BT; ++b) {
      if (b >= nb) break;
      const float g = warp_tree_sum(acc[c][b]) * rs;
      if constexpr (FUSE_ACT) {
        const float u = warp_tree_sum(acc[CW + c][b]) * rs;
        if (lane == 0)
          out[size_t(pids[b]) * ld_out + col] =
              moe_act_of<MACT>(mact, situ_beta, situ_linear_beta, g, u, e, col, I_or_H, exact_situ != 0);
      } else if (lane == 0) {
        out[size_t(pids[b]) * ld_out + col] = g;
      }
    }
  }
}

// The hybrid cold experts' bf16 pairs (hybrid.cu, weight-offload.md), a block a pair and its warps' columns.  In time:
// the CPU's sums (__ldcv: host memory the CPU wrote after this kernel's last visit read it; cold_bf16.cpp gives this
// kernel's bits) as they are, or activated.  Late or refused: the same sums from the expert's rows and a.xf, whose row
// is the pair's (a.pair_rows: down, on the pairs' activations) or its round row's.
template <bool FUSE_ACT>
__global__ void __launch_bounds__(32 * kMoeWarps) k_hybrid_finish_bf16(HybridFinish a) {
  constexpr int CW = FUSE_ACT ? kBf16GuCols : kBf16DownCols, NW = FUSE_ACT ? 2 * CW : CW;
  const HybridVisit& v = *a.visit;
  const int q = int(blockIdx.y);
  if (q >= v.count) return;
  const int pair = v.pair[q], N_work = FUSE_ACT ? a.I : a.N;
  float* orow = a.out + size_t(pair) * a.ld_out;
  if (!v.late) {
    const int col = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (a.only_if_late || col >= N_work) return;
    const float* raw = a.box->out() + size_t(q) * a.box->ld_out;
    if constexpr (FUSE_ACT)
      orow[col] = situ_val(__ldcv(raw + col), __ldcv(raw + col + a.I), a.situ_beta, a.situ_linear_beta, a.exact_situ);
    else
      orow[col] = __ldcv(raw + a.col_off + col);
    return;
  }
  __shared__ __align__(16) float sm[1][kMoeKT];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col0 = (int(blockIdx.x) * kMoeWarps + warp) * CW;
  const Bf16Expert ex = bf16_expert(a.gt, reinterpret_cast<const bf16*>(a.W), a.RS, v.slot[q], a.N, a.K);
  Bf16Expert up = ex;  // its own matrix where stored apart, else the rows after gate's
  if constexpr (FUSE_ACT) {
    if (a.W_up || a.gt_up.group_base)
      up = bf16_expert(a.gt_up, reinterpret_cast<const bf16*>(a.W_up), a.RS_up, v.slot[q], a.N, a.K);
    else
      up.w += size_t(a.I) * a.K;
  }
  const bf16* rows[NW];
#pragma unroll
  for (int c = 0; c < CW; ++c) {
    const size_t at = size_t(min(col0 + c, N_work - 1)) * a.K;
    rows[c] = ex.w + at;
    if constexpr (FUSE_ACT) rows[CW + c] = up.w + at;
  }
  const int rids[1] = {a.pair_rows ? pair : pair / a.top_k};
  float acc[NW][1] = {};
  for (int k0 = 0; k0 < a.K; k0 += kMoeKT) {
    const int kt = min(kMoeKT, a.K - k0);
    stage_f32_tile<1>(a.xf, a.K, rids, 1, k0, kt, sm);
    __syncthreads();
    if (col0 < N_work) bf16_rows_step<1, NW>(rows, k0, kt, lane, 1, sm, acc);
    __syncthreads();
  }
#pragma unroll
  for (int c = 0; c < CW; ++c) {
    const int col = col0 + c;
    if (col >= N_work) break;
    const float g = warp_tree_sum(acc[c][0]) * ex.scale;
    if constexpr (FUSE_ACT) {
      const float u = warp_tree_sum(acc[CW + c][0]) * up.scale;
      if (lane == 0)
        orow[col] = situ_val(g, u, a.situ_beta, a.situ_linear_beta, a.exact_situ);
    } else if (lane == 0) {
      orow[col] = g;
    }
  }
}

}  // namespace

void hybrid_finish_bf16(const HybridFinish& a, bool fuse_act, int pairs, cudaStream_t st) {
  if (!a.xf || !a.out || (!a.gt.group_base && !a.W))
    throw std::logic_error("hybrid_finish: bf16 experts take and give float32 rows");
  if (pairs <= 0) return;
  const dim3 grid(ceil_div(fuse_act ? a.I : a.N, kMoeWarps * (fuse_act ? kBf16GuCols : kBf16DownCols)), pairs);
  if (fuse_act) k_hybrid_finish_bf16<true><<<grid, 32 * kMoeWarps, 0, st>>>(a);
  else k_hybrid_finish_bf16<false><<<grid, 32 * kMoeWarps, 0, st>>>(a);
}

int bf16_gate_up(const float* x, int ldx, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                 const MoeAct& mact, bool fuse_act, float* out, int ld_out, const MoeScratch* sc, const Launch& L,
                 BankRange bank, const ExpertGroupTable* gt) {
  cudaStream_t st = L.st;
  const int first = bank.first, N_work = fuse_act ? I : W.N;
  // A fused activation its two betas do not say (moe.cuh moe_act_base: gpt-oss's clamped SwiGLU and biases): the
  // bf16 kernels' instances of its own; the others read the betas
  const bool own = fuse_act && !moe_act_base(mact);
  const float beta = moe_situ_beta(mact), lbeta = moe_situ_linear_beta(mact);
  const int exact = moe_situ_exact(L, rows, W);
  const ExpertGroupTable table = gt ? *gt : ExpertGroupTable{};
  const bool tiled = (rows > 1 || first >= 0) && sc && sc->tasks && sc->pairs && W.n_experts <= sc->max_experts &&
                     top_k <= sc->max_top_k;
  if (!tiled) {
    const dim3 grid(ceil_div(N_work, kMoeWarps * kBf16RowCols), top_k, rows);
    if (own)
      k_moe_bf16_gu_decode<true, true><<<grid, 32 * kMoeWarps, 0, st>>>(x, ldx, W.w, W.rs, W.N, I, K, eidx, top_k,
                                                                        beta, lbeta, 0, out, ld_out, mact, table);
    else if (fuse_act)
      k_moe_bf16_gu_decode<true><<<grid, 32 * kMoeWarps, 0, st>>>(x, ldx, W.w, W.rs, W.N, I, K, eidx, top_k, beta,
                                                                  lbeta, exact, out, ld_out, mact, table);
    else
      k_moe_bf16_gu_decode<false><<<grid, 32 * kMoeWarps, 0, st>>>(x, ldx, W.w, W.rs, W.N, I, K, eidx, top_k, beta,
                                                                   lbeta, 0, out, ld_out, mact, table);
    return 0;
  }
  const int chunk = std::max(1, sc->chunk_rows), pass_rows = L.pass_rows ? L.pass_rows : rows;
  const bool pass = pass_rows > FLYX_MAX_ROWS && !L.round_rows;  // as moe_gate_up
  // A prefill pass (not a round: a wide round's rows keep a round's kernels and float32 inputs) on bf16 tensor cores,
  // as a dense bf16 weight's: the rows rounded once to bf16, gate | up from them (into the down buffer, free until
  // moe_down, where the activation is fused), then the activation (RTX PRO 6000, 26B-A4B's BF16 experts, a
  // 200K-token prompt: 129 -> 23 s in all).  Not a bank's call (first >= 0): its pairs are a part of the rows', and
  // the activation here takes every row's.
  if (pass && first < 0 && moe_bf16_pass_takes(K) && sc->bf16_a &&
      sc->stage_elems >= size_t(std::min(rows, chunk)) * size_t(K) && (!fuse_act || sc->down_buf)) {
    int grouped = 0;
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      const int* ec = eidx + size_t(r0) * top_k;
      float* oc = out + size_t(r0) * top_k * ld_out;
      float* raw = fuse_act ? sc->down_buf : oc;
      if (stage_inputs(bank.staged, MoeStaged::bf16, rc, rows))
        rows_to_bf16(x + size_t(r0) * ldx, ldx, rc, K, sc->bf16_a, st);
      group_tasks(ec, M, W.n_experts, kMoeBf16PassRows, sc, st, first, opts(L).moe_group_wide);
      grouped = rc == rows ? kMoeBf16PassRows : 0;
      moe_bf16_pass(false, sc->bf16_a, W, W.N, K, *sc, max_work_tiles(M, W.n_experts, kMoeBf16PassRows), top_k, raw,
                    fuse_act ? W.N : ld_out, L, gt);
      if (fuse_act) moe_act_rows(raw, W.N, I, mact, ec, oc, ld_out, M, st);
    }
    return grouped;
  }
  // k_moe_bf16_grouped's tasks of 8 rows within grid.y (moe_grid_rows), where the chunk is a whole pass: a pass of
  // kMaxPrefillRows whole up to a top_k of 30, a row's bits the same in any chunk
  const int chunk8 = std::min(chunk, moe_grid_rows(W.n_experts, top_k, 8));
  for (int r0 = 0; r0 < rows; r0 += chunk8) {
    const int rc = std::min(chunk8, rows - r0);
    const int M = rc * top_k;
    const int mt = max_work_tiles(M, W.n_experts, 8);
    group_tasks(eidx + size_t(r0) * top_k, M, W.n_experts, 8, sc, st, first, opts(L).moe_group_wide);
    const dim3 grid(ceil_div(N_work, kMoeWarps * kBf16GuCols), mt);
    const float* xc = x + size_t(r0) * ldx;
    float* oc = out + size_t(r0) * top_k * ld_out;
    if (own)
      k_moe_bf16_grouped<true, false, true><<<grid, 32 * kMoeWarps, 0, st>>>(
          xc, ldx, W.w, W.rs, W.N, I, K, sc->tasks, sc->n_tasks, sc->pairs, top_k, beta, lbeta, 0, oc, ld_out, mact,
          table);
    else if (fuse_act)
      k_moe_bf16_grouped<true, false><<<grid, 32 * kMoeWarps, 0, st>>>(
          xc, ldx, W.w, W.rs, W.N, I, K, sc->tasks, sc->n_tasks, sc->pairs, top_k, beta, lbeta, exact, oc, ld_out,
          mact, table);
    else
      k_moe_bf16_grouped<false, false><<<grid, 32 * kMoeWarps, 0, st>>>(
          xc, ldx, W.w, W.rs, W.N, I, K, sc->tasks, sc->n_tasks, sc->pairs, top_k, beta, lbeta, 0, oc, ld_out, mact,
          table);
  }
  return rows <= chunk8 ? 8 : 0;
}

void bf16_down(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows, int top_k,
               int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc, const Launch& L,
               int grouped, BankDispatch dispatch, const float* bias, const ExpertGroupTable* gt) {
  cudaStream_t st = L.st;
  const int first = dispatch.range.first;
  if (sc && sc->down16) throw std::logic_error("moe_pairs_f16: bf16 experts write float32 pairs");
  const bool tiled = (rows > 1 || first >= 0) && sc && sc->tasks && sc->pairs && sc->down_buf &&
                     W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
  const ExpertGroupTable table = gt ? *gt : ExpertGroupTable{};
  if (!tiled) {
    const dim3 grid(ceil_div(H, kMoeWarps * kBf16RowCols), rows);
    if (bias)
      k_moe_bf16_down_decode<true><<<grid, 32 * kMoeWarps, 0, st>>>(act, ld_act, W.w, W.rs, H, K, eidx, ew, top_k, out,
                                                                   ld_out, int(accumulate), bias, table);
    else
      k_moe_bf16_down_decode<false><<<grid, 32 * kMoeWarps, 0, st>>>(act, ld_act, W.w, W.rs, H, K, eidx, ew, top_k, out,
                                                                    ld_out, int(accumulate), bias, table);
    return;
  }
  const int chunk = std::max(1, sc->chunk_rows), pass_rows = L.pass_rows ? L.pass_rows : rows;
  const bool pass = pass_rows > FLYX_MAX_ROWS && !L.round_rows;  // as moe_gate_up
  // as moe_gate_up's pass: not a bank's call, whose reduction may be deferred to the last bank's
  if (pass && first < 0 && !dispatch.defer_reduce && moe_bf16_pass_takes(K) && sc->bf16_a &&
      sc->stage_elems >= size_t(std::min(rows, chunk)) * size_t(top_k) * size_t(K)) {
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      const int* ec = eidx + size_t(r0) * top_k;
      if (stage_inputs(dispatch.range.staged, MoeStaged::bf16, rc, rows))
        rows_to_bf16(act + size_t(r0) * top_k * ld_act, ld_act, M, K, sc->bf16_a, st);
      if (rc != rows || !tiles_serve(grouped, kMoeBf16PassRows, rc))
        group_tasks(ec, M, W.n_experts, kMoeBf16PassRows, sc, st, first, opts(L).moe_group_wide);
      moe_bf16_pass(true, sc->bf16_a, W, H, K, *sc, max_work_tiles(M, W.n_experts, kMoeBf16PassRows), top_k,
                    sc->down_buf, H, L, gt);
      launch_weighted_sum(sc->down_buf, ew + size_t(r0) * top_k, rc, top_k, H, out + size_t(r0) * ld_out, ld_out,
                          accumulate, L, true, nullptr, ec, bias);
    }
    return;
  }
  const int chunk8 = std::min(chunk, moe_grid_rows(W.n_experts, top_k, 8));  // as moe_gate_up's grouped loop
  for (int r0 = 0; r0 < rows; r0 += chunk8) {
    const int rc = std::min(chunk8, rows - r0);
    const int M = rc * top_k;
    const int mt = max_work_tiles(M, W.n_experts, 8);
    if (rc != rows || !tiles_serve(grouped, 8, rc))
      group_tasks(eidx + size_t(r0) * top_k, M, W.n_experts, 8, sc, st, first, opts(L).moe_group_wide);
    const dim3 grid(ceil_div(H, kMoeWarps * kBf16DownCols), mt);
    k_moe_bf16_grouped<false, true><<<grid, 32 * kMoeWarps, 0, st>>>(
        act + size_t(r0) * top_k * ld_act, ld_act, W.w, W.rs, H, H, K, sc->tasks, sc->n_tasks, sc->pairs, top_k, 0.f,
        0.f, 0, dispatch.defer_reduce ? sc->down_buf + size_t(r0) * top_k * H : sc->down_buf, H, MoeAct{}, table);
    if (!dispatch.defer_reduce)
      launch_weighted_sum(sc->down_buf, ew + size_t(r0) * top_k, rc, top_k, H, out + size_t(r0) * ld_out, ld_out,
                          accumulate, L, true, nullptr, eidx + size_t(r0) * top_k, bias);
  }
}

}  // namespace flyx::cuda
