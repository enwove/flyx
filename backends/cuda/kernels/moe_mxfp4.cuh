// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// MXFP4 expert rounds and prefill passes share the same weight layout and output order.
#pragma once

#include "backends/cuda/kernels/expert_base.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/moe_act.cuh"

namespace flyx::cuda {

// The weight pointers use the local expert index. Activation parameters still use the global one.
struct Mxfp4Expert {
  int local;
  const uint8_t* codes;
  const uint16_t* scales;
  const float* gains;

  __device__ __forceinline__ float gain() const { return gains ? gains[local] : 1.f; }
};

__device__ __forceinline__ Mxfp4Expert mxfp4_expert(int e, const ExpertGroupTable& gt, const uint8_t* W,
                                                    const uint16_t* D, const float* RS) {
  if (!gt.group_base) return {e, W, D, RS};
  const int g = e / gt.group_experts;
  const uint8_t* base = expert_group_base(gt, g);
  return {e - g * gt.group_experts, base + gt.data_off, reinterpret_cast<const uint16_t*>(base + gt.scales_off),
          gt.has_rs ? reinterpret_cast<const float*>(base + gt.rs_off) : nullptr};
}

// What a pass kernel does with its sums: nothing (the down GEMM, a gate|up GEMM's raw rows), the activation of a gate
// and an up row (MoeAct), or a gateless expert's, relu2 of an up row (FLYX_MOE_RELU2; staged for the down pass alone).
enum class PassAct { none, glu, relu2 };

// The floats of moe_act8_store's red: none where a warp holds a block of 32 columns (CT eights of them).
template <bool ACT8, int CT, int WM, int BN>
constexpr int kAct8Red = ACT8 && CT < 4 ? WM * BN : 0;

// A round's four warps per column set always add their partial sums in this order.
template <bool FUSE_ACT, int T, class Smem, class Stage, class Mul>
__device__ __forceinline__ void mxfp4_round(Smem& sm, float (&acc)[T][4], int spans, Stage stage, Mul mul,
                                            int ct, int wi, int c0, int nb, int N_work, float rs, MoeAct mact,
                                            int e_global, float* out, int ld_out) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  auto pass = [&](int row0) {
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
    stage(row0, 0);
    for (int j = 0; j < spans; ++j) {
      cp_async_wait<0>();
      __syncthreads();
      if (j + 1 < spans) stage(row0, j + 1);
      mul(j);
    }
    __syncthreads();  // the stages free: the tree overlays them
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int e4 = 0; e4 < 4; ++e4) sm.tree[ct][wi][lane][4 * t + e4] = acc[t][e4];
    __syncthreads();
  };
  auto from_tree = [&](int k) {
    return ((sm.tree[ct][0][lane][k] + sm.tree[ct][1][lane][k]) + (sm.tree[ct][2][lane][k] + sm.tree[ct][3][lane][k])) *
           rs;
  };
  const int n0 = c0 + ct * 8;
  pass(0);
  float vg[4 * T];
  if (wi == 0)
#pragma unroll
    for (int k = 0; k < 4 * T; ++k) vg[k] = from_tree(k);
  if constexpr (FUSE_ACT) {
    __syncthreads();
    pass(N_work);
  }
  if (wi == 0) {
#pragma unroll
    for (int k = 0; k < 4 * T; ++k) {
      const int r = 16 * (k >> 2) + g + 8 * ((k & 3) >> 1), col = n0 + 2 * t4 + (k & 1);
      if (r >= nb || col >= N_work) continue;
      float v = vg[k];
      if constexpr (FUSE_ACT) v = moe_act_val(mact, v, from_tree(k), e_global, col, N_work);
      out[size_t(sm.pids[r]) * ld_out + col] = v;
    }
  }
}

// A fused pass interleaves the gate and up weights in groups of eight columns.
template <bool FUSE_ACT>
struct Mxfp4Rows {
  int c0, cols;
  __device__ __forceinline__ int operator()(int s) const {
    if constexpr (FUSE_ACT) {
      const int col = min(c0 + 8 * (s >> 4) + (s & 7), cols - 1);
      return (s & 8) ? cols + col : col;
    } else {
      return min(c0 + s, cols - 1);
    }
  }
};

// BF16 and Q8 stage their inputs differently but copy the same weight blocks and scale pairs each stage.
template <bool FUSE_ACT, int BM, int SU, int NTH, int WR, int SR>
struct Mxfp4PassWeights {
  Mxfp4Rows<FUSE_ACT> wrow;
  int e, N_exp, units;
  static constexpr int WC = BM * SU, WQ = (WC + NTH - 1) / NTH;
  uint32_t wsrc[WQ], wdst[WQ];
  int wu[WQ];
  static constexpr int SC = BM * SU / 2, SQ = (SC + NTH - 1) / NTH;
  uint32_t ssrc[SQ], sdst[SQ];
  int su[SQ];

  __device__ __forceinline__ Mxfp4PassWeights(int expert, int rows, int k_units, int c0, int cols)
      : wrow{c0, cols}, e(expert), N_exp(rows), units(k_units) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int q = 0; q < WQ; ++q) {
      const int i = min(tid + q * NTH, WC - 1), s = i / SU;
      wu[q] = i % SU;
      wsrc[q] = (uint32_t(e) * uint32_t(N_exp) + uint32_t(wrow(s))) * uint32_t(units) + uint32_t(wu[q]);
      wdst[q] = uint32_t(s * WR + 16 * (SU == 2 ? (wu[q] ^ ((s >> 2) & 1)) : wu[q]));
    }
#pragma unroll
    for (int q = 0; q < SQ; ++q) {
      const int i = min(tid + q * NTH, SC - 1), s = i / (SU / 2);
      su[q] = 2 * (i % (SU / 2));
      ssrc[q] = (uint32_t(e) * uint32_t(N_exp) + uint32_t(wrow(s))) * uint32_t(units) + uint32_t(su[q]);
      sdst[q] = uint32_t(s * SR + su[q]);
    }
  }

  template <class Stage>
  __device__ __forceinline__ void copy(Stage& S, const uint8_t* W, const uint16_t* D, int u0, int n_s) const {
    const int tid = threadIdx.x;
#pragma unroll
    for (int q = 0; q < WQ; ++q) {
      if (WC % NTH == 0 || tid + q * NTH < WC) {
        const bool ok = wu[q] < n_s;
        cp_async16(S.w + wdst[q], W + size_t(ok ? wsrc[q] + uint32_t(u0) : wsrc[q] - uint32_t(wu[q])) * 16, ok);
      }
    }
    if ((units & 1) == 0) {
#pragma unroll
      for (int q = 0; q < SQ; ++q) {
        if (SC % NTH == 0 || tid + q * NTH < SC) {
          const bool ok = su[q] < n_s;
          cp_async4(S.s + sdst[q], D + (ok ? ssrc[q] + uint32_t(u0) : ssrc[q] - uint32_t(su[q])), ok);
        }
      }
    } else {
      for (int i = tid; i < BM * n_s; i += NTH) {
        const int s = i / n_s, u = i - s * n_s;
        S.s[s * SR + u] = D[(size_t(e) * N_exp + wrow(s)) * size_t(units) + u0 + u];
      }
    }
  }
};

}  // namespace flyx::cuda
