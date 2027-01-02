// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// An MoE block's activation of its experts' gate and up values (launchers/moe.cuh MoeAct), for every expert kernel.
#pragma once

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/situ_exact.h"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

// The activation of gate value g and up value u by its two betas (moe.cuh moe_act_base; moe_situ_beta and
// moe_situ_linear_beta give a MoeAct's): SiTU (beta > 0), GELU's tanh form (beta < 0) or SwiGLU.
__device__ __forceinline__ float situ_val(float g, float u, float beta, float linear_beta) {
  if (beta < 0.f) return gelu_tanh(g) * u;
  if (beta > 0.f) {
    const float act = beta * tanhf(g / beta) * sigm(g);
    const float lin = linear_beta > 0.f ? (linear_beta * tanhf(u / linear_beta)) : u;
    return act * lin;
  }
  return silu(g) * u;
}
// The same, or with moe_situ=exact the sequence of rounded operations a CPU reproduces.
__device__ __forceinline__ float situ_val(float g, float u, float beta, float linear_beta, bool exact) {
  return exact ? situ_exact::situ(g, u, beta, linear_beta) : situ_val(g, u, beta, linear_beta);
}

// mact's activation (launchers/moe.cuh MoeAct) of expert e's gate value g and up value u at column col of I, its biases
// added first where it has them; SITU with no beta is SWIGLU; RELU2 (an expert with no gate) takes its up as g, b its
// limit.
__device__ __forceinline__ float moe_act_val(const MoeAct& mact, float g, float u, int e, int col, int I) {
  // The biases in roundings of their own, as moe_act_rows adds them to the stored rows: a caller's product (an NVFP4
  // GEMM's acc * rs) is not fused into an fma with them.
  if (mact.bias) {
    const float* br = mact.bias + size_t(e) * 2 * I;
    g = __fadd_rn(g, br[col]);
    u = __fadd_rn(u, br[I + col]);
  }
  if (mact.kind == FLYX_MOE_SWIGLU_OAI) {
    const float gc = fminf(g, mact.b), uc = fminf(fmaxf(u, -mact.b), mact.b);
    return (uc + 1.f) * gc * sigm(mact.a * gc);
  }
  if (mact.kind == FLYX_MOE_GELU_TANH) return gelu_tanh(g) * u;
  if (mact.kind == FLYX_MOE_RELU2) return relu2(g, mact.b);
  if (mact.kind == FLYX_MOE_SITU && mact.a > 0.f) {
    const float act = mact.a * tanhf(g / mact.a) * sigm(g);
    return act * (mact.b > 0.f ? mact.b * tanhf(u / mact.b) : u);
  }
  return silu(g) * u;
}

// An expert kernel's activation by its instance: MACT (gpt-oss's instances, moe_act_base false) mact's (moe_act_val,
// which has no exact form), else the two betas' (situ_val), exact as asked.
template <bool MACT>
__device__ __forceinline__ float moe_act_of(const MoeAct& mact, float beta, float linear_beta, float g, float u, int e,
                                            int col, int I, bool exact) {
  if constexpr (MACT) return moe_act_val(mact, g, u, e, col, I);
  else return situ_val(g, u, beta, linear_beta, exact);
}

// The down GEMM's 8-bit inputs from a swap-AB pass kernel's fused gate|up tile (moe_mxfp4_mxfp8.cu, moe_mxfp4_q8.cu):
// the bits its staging kernel makes of the float32 activations (MXFP8: k_moe_stage_mxfp8's e4m3 codes and a ue8m0
// exponent a block of 32; else k_moe_stage_q8's int8 values and a float32 scale a block).  sa: the activations in
// shared memory, thread t's of column cw + 8 mt + g (its warp's 8 MT columns from cw, inside one block of 32) for row
// tr0 + 8 nt + 2 t4 + k of the task at ((mt NT + nt) 2 + k) NTH + t (pids: the task's pairs, nb of them); q [pairs][N]
// and s [pairs][N / 32]: the down GEMM's rows and their scales.  A block's largest magnitude: over the lanes of a row
// (one t4) in registers, then where the block is 4 / MT warps' over theirs in red ([WMW][TOK]); the block's every
// thread calls this.  Columns past N (whole blocks) and rows past nb are left out.  Not inlined, so that its registers
// do not weigh on the pass kernel's loop over K.
template <bool MXFP8, int MT, int NT, int TOK, int NTH>
__device__ __noinline__ void moe_act8_store(const float* sa, int cw, int N, int tr0, int nb, const int* pids,
                                            float* red, int ww, uint8_t* q, void* s) {
  static_assert(MT == 1 || MT == 2 || MT == 4);
  const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  float a[MT][NT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int k = 0; k < 2; ++k) a[mt][nt][k] = sa[((mt * NT + nt) * 2 + k) * NTH + threadIdx.x];
  float m[NT][2];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      float x = fabsf(a[0][nt][k]);
#pragma unroll
      for (int mt = 1; mt < MT; ++mt) x = fmaxf(x, fabsf(a[mt][nt][k]));
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
      m[nt][k] = x;
    }
  if constexpr (MT < 4) {
    constexpr int GW = 4 / MT;  // warps a block of 32
    if (g == 0)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int k = 0; k < 2; ++k) red[ww * TOK + tr0 + 8 * nt + 2 * t4 + k] = m[nt][k];
    __syncthreads();
    const int w0 = ww & ~(GW - 1);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int tr = tr0 + 8 * nt + 2 * t4 + k;
        float x = red[w0 * TOK + tr];
#pragma unroll
        for (int i = 1; i < GW; ++i) x = fmaxf(x, red[(w0 + i) * TOK + tr]);
        m[nt][k] = x;
      }
  }
  // lane g's word: columns 4 g .. 4 g + 3, bytes g / 2 of the words of lanes 4 (g % 2) .. + 3 (lanes g < 2 MT)
  const int src = 16 * (g & 1) + t4;
  const uint32_t sel = uint32_t(g >> 1) | (uint32_t(4 + (g >> 1)) << 4);
  const bool cols = cw < N;
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      uint32_t p = 0, sb;  // p's byte mt: column cw + 8 mt + g; sb: the block's scale (its byte, or float32 bits)
      if constexpr (MXFP8) {
        const int se = mxfp8_exp_of(m[nt][k]);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) p |= mxfp8_of(a[mt][nt][k], se) << (8 * mt);
        sb = uint32_t(se);
      } else {
        const float dg = q8_scale_of(m[nt][k]), r = __frcp_rn(dg);
        int n[MT];
        bool ok = true;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) n[mt] = q8_of_rcp(a[mt][nt][k], r, ok);
        if (!ok)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) n[mt] = q8_of(a[mt][nt][k], dg);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) p |= uint32_t(uint8_t(int8_t(n[mt]))) << (8 * mt);
        sb = __float_as_uint(dg);
      }
      const uint32_t v0 = __shfl_sync(0xffffffffu, p, src), v1 = __shfl_sync(0xffffffffu, p, src + 4);
      const uint32_t v2 = __shfl_sync(0xffffffffu, p, src + 8), v3 = __shfl_sync(0xffffffffu, p, src + 12);
      const uint32_t w = __byte_perm(__byte_perm(v0, v1, sel), __byte_perm(v2, v3, sel), 0x5410);
      const int tr = tr0 + 8 * nt + 2 * t4 + k;
      if (!cols || tr >= nb) continue;
      const size_t row = size_t(pids[tr]);
      if (g < 2 * MT) *reinterpret_cast<uint32_t*>(q + row * N + cw + 4 * g) = w;
      if (g == 0 && (cw & 31) == 0) {
        if constexpr (MXFP8) static_cast<uint8_t*>(s)[row * (N / 32) + cw / 32] = uint8_t(sb);
        else static_cast<uint32_t*>(s)[row * (N / 32) + cw / 32] = sb;
      }
    }
}

}  // namespace flyx::cuda
