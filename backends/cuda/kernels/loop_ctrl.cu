// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The cross-pass loop controllers: a prompt pass's prep and apply, and loop_control's kernels for rounds.
#include <algorithm>
#include <stdexcept>
#include <utility>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/loop_ctrl.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/round_weight.cuh"

namespace flyx::cuda {
namespace {

// ---- loop_ctrl_prep, loop_ctrl_apply & loop_ctrl_apply_norm --------------------------------
constexpr int kLoopNormCache = 10;

// Element i of an array in a kernel's parameters, its elements read by constant index and selected: an index known
// only at run time makes every thread copy the parameter to its stack first.
template <class T, int N, int... K>
__device__ __forceinline__ T param_at(T const (&a)[N], int i, std::integer_sequence<int, K...>) {
  T v = a[0];
  ((i == K + 1 ? void(v = a[K + 1]) : void()), ...);
  return v;
}
template <class T, int N>
__device__ __forceinline__ T param_at(T const (&a)[N], int i) {
  return param_at(a, i, std::make_integer_sequence<int, N - 1>());
}

__global__ void __launch_bounds__(512) k_loop_ctrl_prep(const float* __restrict__ cur, const float* __restrict__ msg,
                                                        int H, float* __restrict__ cat_out) {
  pdl_trigger();
  const int r = blockIdx.x, which = blockIdx.y, tid = threadIdx.x;
  const float* src = (which == 0 ? cur : msg) + size_t(r) * H;
  float* dst = cat_out + size_t(r) * (2 * H) + (which == 0 ? 0 : H);
  float ss = 0.f;
  for (int i = tid; i < H; i += 512) {
    const float v = src[i];
    ss = __fmaf_rn(v, v, ss);
  }
  const float inv = rsqrtf(block512_sum(ss) / float(H) + 1e-6f);
  for (int i = tid; i < H; i += 512) dst[i] = src[i] * inv;
}

// One input row's unit-RMS values (eps 1e-6) in bf16: each thread its values tid, tid + 512, ... in order, then
// block512_sum (k_loop_ctrl_prep's sum), each product rounded once.
__device__ __forceinline__ void loop_prep_row_bf16(const float* __restrict__ src, bf16* __restrict__ dst, int H) {
  const int tid = threadIdx.x;
  float xv[kLoopNormCache];
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < kLoopNormCache; ++u) {
    const int i = tid + u * 512;
    if (i < H) {
      const float v = src[i];
      xv[u] = v;
      ss = __fmaf_rn(v, v, ss);
    }
  }
  for (int i = tid + kLoopNormCache * 512; i < H; i += 512) {
    const float v = src[i];
    ss = __fmaf_rn(v, v, ss);
  }
  const float inv = rsqrtf(block512_sum(ss) / float(H) + 1e-6f);
#pragma unroll
  for (int u = 0; u < kLoopNormCache; ++u) {
    const int i = tid + u * 512;
    if (i < H) dst[i] = __float2bfloat16_rn(__fmul_rn(xv[u], inv));
  }
  for (int i = tid + kLoopNormCache * 512; i < H; i += 512) dst[i] = __float2bfloat16_rn(__fmul_rn(src[i], inv));
}

__global__ void __launch_bounds__(512, 2)
    k_loop_ctrl_prep_bf16(const float* __restrict__ cur, const float* __restrict__ msg, int H,
                          bf16* __restrict__ cat_out) {
  pdl_trigger();
  const int r = blockIdx.x, which = blockIdx.y;
  loop_prep_row_bf16((which == 0 ? cur : msg) + size_t(r) * H,
                     cat_out + size_t(r) * (2 * H) + (which == 0 ? 0 : H), H);
}

// Option loop_ctrl_stack: a block's distinct controller inputs, each into a bf16 plane of its own (grid (rows, n)).
__global__ void __launch_bounds__(512, 2) k_loop_ctrl_prep_planes(LoopPlanes p, int H) {
  pdl_trigger();
  const int r = blockIdx.x, i = blockIdx.y;
  loop_prep_row_bf16(param_at(p.src, i) + size_t(r) * H, param_at(p.dst, i) + size_t(r) * H, H);
}

__global__ void k_loop_ctrl_apply(const float* __restrict__ cur, const float* __restrict__ msg,
                                  const float* __restrict__ gain, int ld_gain, const float* __restrict__ forget,
                                  int ld_forget, int H, float* __restrict__ out) {
  pdl_trigger();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (i >= H) return;
  const size_t at = size_t(r) * H + i;
  const float c = cur[at];
  const float m = msg[at];
  const float gn = tanhf(gain[size_t(r) * ld_gain + i]);
  const float fg = tanhf(forget[size_t(r) * ld_forget + i]);
  out[at] = __fmaf_rn(gn, m, __fmaf_rn(-fg, c, c));
}

__global__ void k_loop_ctrl_apply_vec4(const float* __restrict__ cur, const float* __restrict__ msg,
                                       const float* __restrict__ gain, int ld_gain, const float* __restrict__ forget,
                                       int ld_forget, int H4, float* __restrict__ out) {
  pdl_trigger();
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (i4 >= H4) return;
  const size_t at4 = size_t(r) * H4 + i4;
  const float4 c = reinterpret_cast<const float4*>(cur)[at4];
  const float4 m = reinterpret_cast<const float4*>(msg)[at4];
  const float4 g = reinterpret_cast<const float4*>(gain)[size_t(r) * (ld_gain >> 2) + i4];
  const float4 f = reinterpret_cast<const float4*>(forget)[size_t(r) * (ld_forget >> 2) + i4];
  reinterpret_cast<float4*>(out)[at4] =
      make_float4(__fmaf_rn(tanhf(g.x), m.x, __fmaf_rn(-tanhf(f.x), c.x, c.x)),
                  __fmaf_rn(tanhf(g.y), m.y, __fmaf_rn(-tanhf(f.y), c.y, c.y)),
                  __fmaf_rn(tanhf(g.z), m.z, __fmaf_rn(-tanhf(f.z), c.z, c.z)),
                  __fmaf_rn(tanhf(g.w), m.w, __fmaf_rn(-tanhf(f.w), c.w, c.w)));
}

__global__ void __launch_bounds__(512, 2)
    k_loop_ctrl_apply_norm(const float* __restrict__ cur, const float* __restrict__ msg, const float* __restrict__ gain,
                           int ld_gain, const float* __restrict__ forget, int ld_forget,
                           const float* __restrict__ norm_w, float norm_offset, float norm_eps, int H,
                           float* __restrict__ y, int ldy, bf16* __restrict__ abuf) {
  pdl_trigger();
  const int r = blockIdx.x, tid = threadIdx.x;
  const float* cr = cur + size_t(r) * H;
  const float* mr = msg + size_t(r) * H;
  const float* gr = gain + size_t(r) * ld_gain;
  const float* fr = forget + size_t(r) * ld_forget;
  float* yr = y + size_t(r) * ldy;
  bf16* ar = abuf ? abuf + size_t(r) * H : nullptr;
  float xv[kLoopNormCache], wv[kLoopNormCache];
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < kLoopNormCache; ++u) {
    const int i = tid + u * 512;
    if (i < H) {
      const float c = cr[i], m = mr[i];
      const float gn = tanhf(gr[i]), fg = tanhf(fr[i]);
      const float v = __fmaf_rn(gn, m, __fmaf_rn(-fg, c, c));
      xv[u] = v;
      wv[u] = norm_w[i];
      ss = __fmaf_rn(v, v, ss);
    }
  }
  for (int i = tid + kLoopNormCache * 512; i < H; i += 512) {
    const float c = cr[i], m = mr[i];
    const float gn = tanhf(gr[i]), fg = tanhf(fr[i]);
    const float v = __fmaf_rn(gn, m, __fmaf_rn(-fg, c, c));
    ss = __fmaf_rn(v, v, ss);
  }
  const float inv = rsqrtf(block512_sum(ss) / float(H) + norm_eps);
#pragma unroll
  for (int u = 0; u < kLoopNormCache; ++u) {
    const int i = tid + u * 512;
    if (i < H) {
      const float v = (xv[u] * inv) * (norm_offset + wv[u]);
      yr[i] = v;
      if (ar) ar[i] = __float2bfloat16_rn(v);
    }
  }
  for (int i = tid + kLoopNormCache * 512; i < H; i += 512) {
    const float c = cr[i], m = mr[i];
    const float gn = tanhf(gr[i]), fg = tanhf(fr[i]);
    const float v = __fmaf_rn(gn, m, __fmaf_rn(-fg, c, c));
    const float out_v = (v * inv) * (norm_offset + norm_w[i]);
    yr[i] = out_v;
    if (ar) ar[i] = __float2bfloat16_rn(out_v);
  }
}

// ---- loop_ctrl_up_apply (option loop_ctrl_up_fuse) ------------------------------------------------------------
// A prompt pass's LoopCtrl up projection (the gate [rows][rank] -> gain | forget, the stacked bf16 weight [2 H][rank])
// and its apply in one kernel.  An output's gain and forget come from k_gemm_tc's arithmetic: the gate rounded to
// bf16 as rows_to_bf16 rounds it, mma.m16n8k16 over 16 values of the rank at a time from zero, in order; so the
// float32 values gemm writes.  Then k_loop_ctrl_apply's operations: out = fma(tanh(gain), msg, fma(-tanh(forget),
// cur, cur)), the bits of gemm + loop_ctrl_apply without the 2 H floats a row written and read back.  A block 64 rows x
// 64 columns of H, a warp 16 rows; rank % 32 == 0 (gemm's k-tiles), up to kLcMaxRank.  out may alias cur.
constexpr int kLcRows = 64, kLcCols = 64, kLcMaxRank = 128, kLcEpiLd = kLcCols + 8;
constexpr size_t lc_smem(int rank) {
  const size_t mma = size_t(kLcRows + 2 * kLcCols) * (rank + 8) * sizeof(bf16);
  const size_t epi = size_t(4) * 2 * 8 * kLcEpiLd * sizeof(float);
  return mma > epi ? mma : epi;
}

__global__ void __launch_bounds__(128)
    k_loop_ctrl_up_apply(const float* __restrict__ gate, const bf16* __restrict__ W, int rank, const float* cur,
                         const float* __restrict__ msg, int rows, int H, float* out) {
  pdl_trigger();
  extern __shared__ __align__(16) unsigned char lc_raw[];
  const int ld = rank + 8;
  bf16* sa = reinterpret_cast<bf16*>(lc_raw);
  bf16* sg = sa + kLcRows * ld;
  bf16* sf = sg + kLcCols * ld;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.y * kLcRows, n0 = blockIdx.x * kLcCols;
  for (int i = tid; i < kLcRows * rank / 2; i += 128) {  // the gate rows in bf16 (rows past the pass: zeros)
    const int r = i / (rank / 2), c = 2 * (i % (rank / 2));
    float2 v = make_float2(0.f, 0.f);
    if (m0 + r < rows) v = *reinterpret_cast<const float2*>(gate + size_t(m0 + r) * rank + c);
    *reinterpret_cast<__nv_bfloat162*>(sa + r * ld + c) = __floats2bfloat162_rn(v.x, v.y);
  }
  for (int i = tid; i < kLcCols * rank / 8; i += 128) {  // the gain and forget rows of these columns
    const int r = i / (rank / 8), c = 8 * (i % (rank / 8));
    uint4 vg = make_uint4(0u, 0u, 0u, 0u), vf = vg;
    if (n0 + r < H) {
      vg = *reinterpret_cast<const uint4*>(W + size_t(n0 + r) * rank + c);
      vf = *reinterpret_cast<const uint4*>(W + size_t(H + n0 + r) * rank + c);
    }
    *reinterpret_cast<uint4*>(sg + r * ld + c) = vg;
    *reinterpret_cast<uint4*>(sf + r * ld + c) = vf;
  }
  __syncthreads();
  float ag[8][4], af[8][4];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni)
#pragma unroll
    for (int e = 0; e < 4; ++e) ag[ni][e] = af[ni][e] = 0.f;
  for (int kk = 0; kk < rank; kk += 16) {
    uint32_t a[4];
    ldmatrix_x4(a, sa + (warp * 16 + (lane & 15)) * ld + kk + (lane >> 4) * 8);
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      uint32_t b[2];
      ldmatrix_x2(b, sg + (ni * 8 + (lane & 7)) * ld + kk + ((lane >> 3) & 1) * 8);
      mma_bf16(ag[ni], a, b);
      ldmatrix_x2(b, sf + (ni * 8 + (lane & 7)) * ld + kk + ((lane >> 3) & 1) * 8);
      mma_bf16(af[ni], a, b);
    }
  }
  // Transpose each warp's 8-row tanh(gain) and tanh(forget) through the now-free MMA SMEM so every warp streams
  // cur, msg, and out in 256-byte coalesced float2 lines instead of 8-row-scattered 32-byte sectors.
  __syncthreads();
  float* eg = reinterpret_cast<float*>(lc_raw) + warp * (2 * 8 * kLcEpiLd);
  float* ef = eg + 8 * kLcEpiLd;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const int c0 = ni * 8 + 2 * t;
      *reinterpret_cast<float2*>(eg + g * kLcEpiLd + c0) =
          make_float2(tanhf(ag[ni][2 * h]), tanhf(ag[ni][2 * h + 1]));
      *reinterpret_cast<float2*>(ef + g * kLcEpiLd + c0) =
          make_float2(tanhf(af[ni][2 * h]), tanhf(af[ni][2 * h + 1]));
    }
    __syncwarp();
    const int c_off = 2 * lane;
    const int c = n0 + c_off;
    if (c < H) {
#pragma unroll
      for (int rr = 0; rr < 8; ++rr) {
        const int r = m0 + warp * 16 + h * 8 + rr;
        if (r >= rows) break;
        const size_t at = size_t(r) * H + c;
        const float2 cv = *reinterpret_cast<const float2*>(cur + at);
        const float2 mv = *reinterpret_cast<const float2*>(msg + at);
        const float2 gn = *reinterpret_cast<const float2*>(eg + rr * kLcEpiLd + c_off);
        const float2 fg = *reinterpret_cast<const float2*>(ef + rr * kLcEpiLd + c_off);
        const float v0 = __fmaf_rn(gn.x, mv.x, __fmaf_rn(-fg.x, cv.x, cv.x));
        const float v1 = __fmaf_rn(gn.y, mv.y, __fmaf_rn(-fg.y, cv.y, cv.y));
        *reinterpret_cast<float2*>(out + at) = make_float2(v0, v1);
      }
    }
    __syncwarp();
  }
}

// k_loop_ctrl_apply_norm's norm of rows k_loop_ctrl_up_apply applied: the same values in the same order (each thread
// its kLoopNormCache values, then the rest, block512_sum), so its bits.
__global__ void __launch_bounds__(512, 2)
    k_loop_ctrl_norm_rows(const float* __restrict__ v_in, const float* __restrict__ norm_w, float norm_offset,
                          float norm_eps, int H, float* __restrict__ y, int ldy, bf16* __restrict__ abuf) {
  pdl_trigger();
  const int r = blockIdx.x, tid = threadIdx.x;
  const float* vr = v_in + size_t(r) * H;
  float* yr = y + size_t(r) * ldy;
  bf16* ar = abuf ? abuf + size_t(r) * H : nullptr;
  float xv[kLoopNormCache], wv[kLoopNormCache];
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < kLoopNormCache; ++u) {
    const int i = tid + u * 512;
    if (i < H) {
      const float v = vr[i];
      xv[u] = v;
      wv[u] = norm_w[i];
      ss = __fmaf_rn(v, v, ss);
    }
  }
  for (int i = tid + kLoopNormCache * 512; i < H; i += 512) {
    const float v = vr[i];
    ss = __fmaf_rn(v, v, ss);
  }
  const float inv = rsqrtf(block512_sum(ss) / float(H) + norm_eps);
#pragma unroll
  for (int u = 0; u < kLoopNormCache; ++u) {
    const int i = tid + u * 512;
    if (i < H) {
      const float v = (xv[u] * inv) * (norm_offset + wv[u]);
      yr[i] = v;
      if (ar) ar[i] = __float2bfloat16_rn(v);
    }
  }
  for (int i = tid + kLoopNormCache * 512; i < H; i += 512) {
    const float out_v = (vr[i] * inv) * (norm_offset + norm_w[i]);
    yr[i] = out_v;
    if (ar) ar[i] = __float2bfloat16_rn(out_v);
  }
}

// ---- loop_control & linear_f32: the controllers and the control projections as rounds run them -------------
// The weights are read cold from device memory each time (a token passes gigabytes of weights between two uses).
// A matrix with exact bf16 values needs only its high words. Many small blocks each read their share at once.
// A block takes NR rows (1, 2 or 4: a template, avoiding NR=8 register spills on multi-row rounds while reading
// weights once per tile of rows). Rows past the last repeat it and are not written.
// A thread asks for the weights of several of its chunks at once and takes them in order (Weights8), so its sums wait
// for one round trip to memory, not for one a chunk: the sums and their order are those of a load a chunk.  The
// weights are no kernel's output: a kernel launched as a programmatic dependent (loop_control, router_f32) asks for
// them before it waits for the kernel before it.
struct LoopGates {
  LoopGate g[kLoopGates];
};

constexpr int kLoopGateThreads = 128, kLoopApplyBlock = 256;

// A block: NO outputs (1, 2 or 4) of one controller's down projection for NR rows, 128 threads (4 warps), each thread
// its inputs 128 apart in order, then the block's tree.  The rows' squares for cur's and msg's norms (raw[2 rank],
// raw[2 rank + 1]) are summed by the blocks of output 0 in the same pass, in the same order.
// When H % 8 == 0 (and pointers are aligned), a thread takes 8 weights and 8 activations at a time (uint4 / 2x float4)
// in identical order for bf16 and f32 weights, the weights of kLoopGateAhead of its chunks asked for at once.
constexpr int kLoopGateAhead = 3;  // Inkling-2-Mini's H = 2304: a thread's 2 or 3 chunks of 8
template <int NR, int NO, class W>
__device__ __forceinline__ void loop_gate_block(const LoopGate& g, const W* wbase, bool vec8, int H, int rank,
                                                int rows, float* raw, int c) {
  constexpr int kWarps = kLoopGateThreads / 32;
  const int o0 = blockIdx.x * NO, r0 = blockIdx.y * NR, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5, H8 = H >> 3;
  Weights8<W> wc[NO][kLoopGateAhead], wm[NO][kLoopGateAhead];
  if (vec8) {
#pragma unroll
    for (int k = 0; k < kLoopGateAhead; ++k) {
      const int i = tid + k * kLoopGateThreads;
#pragma unroll
      for (int p = 0; p < NO; ++p) {
        if (i >= H8 || o0 + p >= rank) continue;
        const W* wr = wbase + size_t(o0 + p) * size_t(2 * H);
        wc[p][k].load(wr, i);
        wm[p][k].load(wr + H, i);
      }
    }
  }
  pdl_wait();  // cur and msg: the kernels before
  const float *cur[NR], *msg[NR];
  float acc[NO][2 * NR], ss[2 * NR];
#pragma unroll
  for (int j = 0; j < NR; ++j) {
    const int r = min(r0 + j, rows - 1);
    cur[j] = g.cur + size_t(r) * H;
    msg[j] = g.msg + size_t(r) * H;
    ss[2 * j] = ss[2 * j + 1] = 0.f;
  }
#pragma unroll
  for (int p = 0; p < NO; ++p)
#pragma unroll
    for (int j = 0; j < 2 * NR; ++j) acc[p][j] = 0.f;

  if (vec8) {
    for (int k0 = 0; tid + k0 * kLoopGateThreads < H8; k0 += kLoopGateAhead) {
      if (k0) {  // (a wider model's further chunks)
#pragma unroll
        for (int k = 0; k < kLoopGateAhead; ++k) {
          const int i = tid + (k0 + k) * kLoopGateThreads;
#pragma unroll
          for (int p = 0; p < NO; ++p) {
            if (i >= H8 || o0 + p >= rank) continue;
            const W* wr = wbase + size_t(o0 + p) * size_t(2 * H);
            wc[p][k].load(wr, i);
            wm[p][k].load(wr + H, i);
          }
        }
      }
#pragma unroll
      for (int k = 0; k < kLoopGateAhead; ++k) {
        const int i = tid + (k0 + k) * kLoopGateThreads;
        if (i >= H8) continue;
        float xc[NR][8], xm[NR][8];
#pragma unroll
        for (int j = 0; j < NR; ++j) {
          const float4 c0 = reinterpret_cast<const float4*>(cur[j])[2 * i];
          const float4 c1 = reinterpret_cast<const float4*>(cur[j])[2 * i + 1];
          const float4 m0 = reinterpret_cast<const float4*>(msg[j])[2 * i];
          const float4 m1 = reinterpret_cast<const float4*>(msg[j])[2 * i + 1];
          xc[j][0] = c0.x; xc[j][1] = c0.y; xc[j][2] = c0.z; xc[j][3] = c0.w;
          xc[j][4] = c1.x; xc[j][5] = c1.y; xc[j][6] = c1.z; xc[j][7] = c1.w;
          xm[j][0] = m0.x; xm[j][1] = m0.y; xm[j][2] = m0.z; xm[j][3] = m0.w;
          xm[j][4] = m1.x; xm[j][5] = m1.y; xm[j][6] = m1.z; xm[j][7] = m1.w;
        }
#pragma unroll
        for (int p = 0; p < NO; ++p) {
          if (o0 + p >= rank) continue;
          float wcv[8], wmv[8];
          wc[p][k].widen(wcv);
          wm[p][k].widen(wmv);
#pragma unroll
          for (int j = 0; j < NR; ++j) {
            float a0 = acc[p][2 * j], a1 = acc[p][2 * j + 1];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              a0 = __fmaf_rn(wcv[e], xc[j][e], a0);
              a1 = __fmaf_rn(wmv[e], xm[j][e], a1);
            }
            acc[p][2 * j] = a0;
            acc[p][2 * j + 1] = a1;
          }
        }
        if (o0 == 0) {
#pragma unroll
          for (int j = 0; j < NR; ++j) {
            float a0 = ss[2 * j], a1 = ss[2 * j + 1];
#pragma unroll
            for (int e = 0; e < 8; ++e) a0 = __fmaf_rn(xc[j][e], xc[j][e], a0);
#pragma unroll
            for (int e = 0; e < 8; ++e) a1 = __fmaf_rn(xm[j][e], xm[j][e], a1);
            ss[2 * j] = a0;
            ss[2 * j + 1] = a1;
          }
        }
      }
    }
  } else {
    for (int i = tid; i < H; i += kLoopGateThreads) {
      float xc[NR], xm[NR];
#pragma unroll
      for (int j = 0; j < NR; ++j) xc[j] = cur[j][i], xm[j] = msg[j][i];
#pragma unroll
      for (int p = 0; p < NO; ++p) {
        const int o = o0 + p;
        if (o >= rank) continue;
        const W* wr = wbase + size_t(o) * size_t(2 * H);
        const float wcv = in_value(wr + i), wmv = in_value(wr + H + i);
#pragma unroll
        for (int j = 0; j < NR; ++j) {
          acc[p][2 * j] = __fmaf_rn(wcv, xc[j], acc[p][2 * j]);
          acc[p][2 * j + 1] = __fmaf_rn(wmv, xm[j], acc[p][2 * j + 1]);
        }
      }
      if (o0 == 0) {
#pragma unroll
        for (int j = 0; j < NR; ++j) {
          ss[2 * j] = __fmaf_rn(xc[j], xc[j], ss[2 * j]);
          ss[2 * j + 1] = __fmaf_rn(xm[j], xm[j], ss[2 * j + 1]);
        }
      }
    }
  }

  __shared__ float sh[NO * 2 * NR][kWarps];
#pragma unroll
  for (int p = 0; p < NO; ++p) {
#pragma unroll
    for (int j = 0; j < 2 * NR; ++j) {
      const float v = warp_sum(acc[p][j]);
      if (lane == 0) sh[p * 2 * NR + j][warp] = v;
    }
  }
  __syncthreads();
  float* row0 = raw + (size_t(c) * rows + r0) * loop_row_floats(rank);
  if (tid < NO * 2 * NR) {
    const int p = tid / (2 * NR), j = tid - p * (2 * NR), o = o0 + p;
    const float s = (sh[tid][0] + sh[tid][2]) + (sh[tid][1] + sh[tid][3]);
    if (o < rank && r0 + (j >> 1) < rows)
      row0[size_t(j >> 1) * loop_row_floats(rank) + 2 * o + (j & 1)] = s;
  }
  if (o0 != 0) return;

  __syncthreads();  // finish reading sh above before reusing it for norms
#pragma unroll
  for (int j = 0; j < 2 * NR; ++j) {
    const float v = warp_sum(ss[j]);
    if (lane == 0) sh[j][warp] = v;
  }
  __syncthreads();
  if (tid < 2 * NR) {
    const float s = (sh[tid][0] + sh[tid][2]) + (sh[tid][1] + sh[tid][3]);
    if (r0 + (tid >> 1) < rows) row0[size_t(tid >> 1) * loop_row_floats(rank) + 2 * rank + (tid & 1)] = s;
  }
}

template <int NR, int NO>
__global__ void __launch_bounds__(kLoopGateThreads) k_loop_gate(LoopGates G, int H, int rank, int rows, float* raw) {
  pdl_trigger();
  const int c = blockIdx.z;
  const LoopGate g = param_at(G.g, c);
  with_weight_row(g.down, 0, [&](const auto* w) {
    const bool vec8 = (H & 7) == 0 && (reinterpret_cast<uintptr_t>(w) & 15u) == 0 &&
                      (reinterpret_cast<uintptr_t>(g.cur) & 15u) == 0 &&
                      (reinterpret_cast<uintptr_t>(g.msg) & 15u) == 0;
    loop_gate_block<NR, NO>(g, w, vec8, H, rank, rows, raw, c);
  });
}

// Fast path for rank % 8 == 0 && rank <= kLoopApplyMaxRank (Inkling-2 rank = 64): precompute normalized gates
// s_gi[NR][rank] once per block in shared memory (only 2*NR rsqrtf calls per block), then 8 lanes per output channel h
// (32 channels per 256-thread block) read 8 weights per lane (uint4 for bf16 / 2x float4 for f32) in identical order:
// a lane's one or two chunks of each weight row, asked for before the wait.
constexpr int kLoopApplyMaxRank = 128;  // 16 chunks of 8, a lane every eighth: kLoopApplyAhead of them
constexpr int kLoopApplyAhead = 2;
static_assert(8 * 8 * kLoopApplyAhead >= kLoopApplyMaxRank, "a lane asks for every chunk it sums");
template <int NR, class WG, class WF>
__device__ __forceinline__ void loop_apply_block(const LoopGate& g, const WG* gain, const WF* forget, int H, int rank,
                                                 int rows, const float* raw, int c) {
  const int tid = threadIdx.x;
  const int r0 = blockIdx.y * NR;
  const int sub = tid & 7;
  const int h = blockIdx.x * (kLoopApplyBlock / 8) + (tid >> 3);
  const int chunks = rank >> 3;
  Weights8<WG> wg[kLoopApplyAhead];
  Weights8<WF> wf[kLoopApplyAhead];
  if (h < H) {
#pragma unroll
    for (int u = 0; u < kLoopApplyAhead; ++u) {
      const int ch = sub + 8 * u;
      if (ch >= chunks) continue;
      wg[u].load(gain + size_t(h) * rank, ch);
      wf[u].load(forget + size_t(h) * rank, ch);
    }
  }
  pdl_wait();  // raw: the gate's kernel; cur and msg: the kernels before it
  const size_t stride = loop_row_floats(rank);
  __shared__ float s_inv[2 * NR];
  __shared__ float s_gi[NR][kLoopApplyMaxRank];
  if (tid < 2 * NR) {
    const int j = tid >> 1, half = tid & 1;
    const float* rptr = raw + (size_t(c) * rows + min(r0 + j, rows - 1)) * stride;
    s_inv[tid] = rsqrtf(rptr[2 * rank + half] / float(H) + 1e-6f);
  }
  __syncthreads();
  for (int idx = tid; idx < NR * rank; idx += kLoopApplyBlock) {
    const int j = idx / rank, i = idx - j * rank;
    const float* rptr = raw + (size_t(c) * rows + min(r0 + j, rows - 1)) * stride;
    s_gi[j][i] = __fmaf_rn(rptr[2 * i], s_inv[2 * j], __fmul_rn(rptr[2 * i + 1], s_inv[2 * j + 1]));
  }
  __syncthreads();

  if (h >= H) return;
  float gn[NR], fg[NR];
#pragma unroll
  for (int j = 0; j < NR; ++j) gn[j] = fg[j] = 0.f;
#pragma unroll
  for (int u = 0; u < kLoopApplyAhead; ++u) {
    const int ch = sub + 8 * u;
    if (ch >= chunks) continue;
    float wgv[8], wfv[8];
    wg[u].widen(wgv);
    wf[u].widen(wfv);
    const int k0 = ch * 8;
#pragma unroll
    for (int j = 0; j < NR; ++j) {
      const float* gp = s_gi[j] + k0;
      float gg = gn[j], f = fg[j];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        gg = __fmaf_rn(wgv[e], gp[e], gg);
        f = __fmaf_rn(wfv[e], gp[e], f);
      }
      gn[j] = gg;
      fg[j] = f;
    }
  }
#pragma unroll
  for (int j = 0; j < NR; ++j) {
    float gg = gn[j], f = fg[j];
    gg += __shfl_xor_sync(0xffffffffu, gg, 4);
    gg += __shfl_xor_sync(0xffffffffu, gg, 2);
    gg += __shfl_xor_sync(0xffffffffu, gg, 1);
    f += __shfl_xor_sync(0xffffffffu, f, 4);
    f += __shfl_xor_sync(0xffffffffu, f, 2);
    f += __shfl_xor_sync(0xffffffffu, f, 1);
    if (sub == 0 && r0 + j < rows) {
      const size_t at = (size_t(r0) + j) * H + h;
      const float cv = g.cur[at], mv = g.msg[at];
      g.out[at] = __fmaf_rn(tanhf(gg), mv, __fmaf_rn(-tanhf(f), cv, cv));
    }
  }
}

template <int NR>
__global__ void __launch_bounds__(kLoopApplyBlock)
    k_loop_apply_vec8(LoopGates G, int H, int rank, int rows, const float* raw) {
  pdl_trigger();
  const int c = blockIdx.z;
  const LoopGate g = param_at(G.g, c);
  with_weight_row(g.gain, 0, [&](const auto* gain) {
    with_weight_row(g.forget, 0, [&](const auto* forget) {
      loop_apply_block<NR>(g, gain, forget, H, rank, rows, raw, c);
    });
  });
}

// General fallback for arbitrary rank (not a multiple of 8 or > kLoopApplyMaxRank): one warp per output h, still
// caching inv scales.
template <int NR>
__global__ void __launch_bounds__(kLoopApplyBlock)
    k_loop_apply(LoopGates G, int H, int rank, int rows, const float* raw) {
  pdl_trigger();
  pdl_wait();  // raw: the gate's kernel; cur and msg: the kernels before it
  const int tid = threadIdx.x, lane = tid & 31, h = blockIdx.x * (kLoopApplyBlock / 32) + (tid >> 5);
  const int r0 = blockIdx.y * NR, c = blockIdx.z;
  const LoopGate g = param_at(G.g, c);
  const size_t stride = loop_row_floats(rank);
  __shared__ float s_inv[2 * NR];
  if (tid < 2 * NR) {
    const int j = tid >> 1, half = tid & 1;
    const float* rptr = raw + (size_t(c) * rows + min(r0 + j, rows - 1)) * stride;
    s_inv[tid] = rsqrtf(rptr[2 * rank + half] / float(H) + 1e-6f);
  }
  __syncthreads();
  if (h >= H) return;
  const float* row[NR];
  float gn[NR], fg[NR];
#pragma unroll
  for (int j = 0; j < NR; ++j) {
    row[j] = raw + (size_t(c) * rows + min(r0 + j, rows - 1)) * stride;
    gn[j] = fg[j] = 0.f;
  }
  const size_t offset = size_t(h) * rank;
  with_weight_row(g.gain, offset, [&](const auto* gain) {
    with_weight_row(g.forget, offset, [&](const auto* forget) {
      for (int i = lane; i < rank; i += 32) {
        const float wg = in_value(gain + i), wf = in_value(forget + i);
#pragma unroll
        for (int j = 0; j < NR; ++j) {
          const float gi = __fmaf_rn(row[j][2 * i], s_inv[2 * j], __fmul_rn(row[j][2 * i + 1], s_inv[2 * j + 1]));
          gn[j] = __fmaf_rn(wg, gi, gn[j]);
          fg[j] = __fmaf_rn(wf, gi, fg[j]);
        }
      }
    });
  });
#pragma unroll
  for (int j = 0; j < NR; ++j) {
    const float gv = warp_sum(gn[j]), f = warp_sum(fg[j]);
    if (lane == 0 && r0 + j < rows) {
      const size_t at = (size_t(r0) + j) * H + h;
      const float cv = g.cur[at], mv = g.msg[at];
      g.out[at] = __fmaf_rn(tanhf(gv), mv, __fmaf_rn(-tanhf(f), cv, cv));
    }
  }
}

}  // namespace

void loop_ctrl_prep(const float* cur, const float* msg, int rows, int H, float* cat_out, cudaStream_t st) {
  k_loop_ctrl_prep<<<dim3(rows, 2), 512, 0, st>>>(cur, msg, H, cat_out);
}

void loop_ctrl_prep_bf16(const float* cur, const float* msg, int rows, int H, bf16* cat_out, cudaStream_t st) {
  if (rows <= 0 || H <= 0) return;
  k_loop_ctrl_prep_bf16<<<dim3(rows, 2), 512, 0, st>>>(cur, msg, H, cat_out);
}

void loop_ctrl_prep_planes(const LoopPlanes& p, int n, int rows, int H, cudaStream_t st) {
  if (n < 1 || n > 2 * kLoopCtrls) throw std::invalid_argument("loop_ctrl_prep_planes: 1 to 2 kLoopCtrls inputs");
  if (rows <= 0 || H <= 0) return;
  k_loop_ctrl_prep_planes<<<dim3(rows, n), 512, 0, st>>>(p, H);
}

void loop_ctrl_apply(const float* cur, const float* msg, const float* gain, int ld_gain, const float* forget,
                     int ld_forget, int rows, int H, float* out, cudaStream_t st, bool fast) {
  if (rows <= 0 || H <= 0) return;
  const bool vec4 = fast && (H & 3) == 0 && (ld_gain & 3) == 0 && (ld_forget & 3) == 0 &&
                    ((reinterpret_cast<uintptr_t>(cur) | reinterpret_cast<uintptr_t>(msg) |
                      reinterpret_cast<uintptr_t>(gain) | reinterpret_cast<uintptr_t>(forget) |
                      reinterpret_cast<uintptr_t>(out)) & 15u) == 0;
  if (vec4) {
    const int H4 = H >> 2;
    k_loop_ctrl_apply_vec4<<<dim3(ceil_div(H4, 256), rows), 256, 0, st>>>(cur, msg, gain, ld_gain, forget, ld_forget,
                                                                          H4, out);
    return;
  }
  k_loop_ctrl_apply<<<dim3(ceil_div(H, 256), rows), 256, 0, st>>>(cur, msg, gain, ld_gain, forget, ld_forget, H, out);
}

void loop_ctrl_apply_norm(const float* cur, const float* msg, const float* gain, int ld_gain, const float* forget,
                          int ld_forget, const float* norm_w, float norm_offset, float norm_eps, int rows, int H,
                          float* y, int ldy, cudaStream_t st, bf16* abuf) {
  if (rows <= 0 || H <= 0) return;
  k_loop_ctrl_apply_norm<<<rows, 512, 0, st>>>(cur, msg, gain, ld_gain, forget, ld_forget, norm_w, norm_offset,
                                               norm_eps, H, y, ldy, abuf);
}

bool loop_ctrl_up_apply_takes(const float* gate, const bf16* W, const float* cur, const float* msg, const float* out,
                              int rank, int rows, int H, const Launch& L) {
  // where gemm takes k_gemm_tc for the up projection (gemm.cu: more than 16 rows, not a round's, no
  // row_gemms, tc_fits), the stacked weight's halves 64-column tiles
  return opts(L).loop_ctrl_up_fuse && rows > 16 && !L.round_rows && !opts(L).row_gemms &&
         rank % 32 == 0 && rank <= kLcMaxRank && H % kLcCols == 0 && (reinterpret_cast<uintptr_t>(gate) % 8) == 0 &&
         (reinterpret_cast<uintptr_t>(W) % 16) == 0 && (reinterpret_cast<uintptr_t>(cur) % 8) == 0 &&
         (reinterpret_cast<uintptr_t>(msg) % 8) == 0 && (reinterpret_cast<uintptr_t>(out) % 8) == 0;
}

void loop_ctrl_up_apply(const float* gate, const bf16* W, int rank, const float* cur, const float* msg, int rows,
                        int H, float* out, cudaStream_t st) {
  static const bool ready = set_dynamic_smem(k_loop_ctrl_up_apply, lc_smem(kLcMaxRank));
  (void)ready;
  k_loop_ctrl_up_apply<<<dim3(H / kLcCols, ceil_div(rows, kLcRows)), 128, lc_smem(rank), st>>>(gate, W, rank, cur, msg,
                                                                                              rows, H, out);
}

void loop_ctrl_norm_rows(const float* v, const float* norm_w, float norm_offset, float norm_eps, int rows, int H,
                         float* y, int ldy, cudaStream_t st, bf16* abuf) {
  if (rows <= 0 || H <= 0) return;
  k_loop_ctrl_norm_rows<<<rows, 512, 0, st>>>(v, norm_w, norm_offset, norm_eps, H, y, ldy, abuf);
}

int loop_gate_outs(const Launch& L, int rows, int n, int rank, bool down_f32) {
  const KernelOptions& o = opts(L);
  int want = o.loop_gate_outs;
  if (want <= 0) {
    const int two = o.loop_gate_two, four = o.loop_gate_four;
    if (two > 0 || four > 0) want = four > 0 && rows * n >= four ? 4 : two > 0 && rows * n >= two ? 2 : 1;
    else want = rows >= 4 && n > 1 ? 2 : 1;
    // The rule takes two at most where a controller's down matrix is in float32: four outputs' weights of four rows,
    // at twice bf16's words, are more than a thread's registers hold, so a block of four outputs spills and is slower
    // than two (`cuda_bench loopctl ROWS 200 300 f32` times both).
    if (down_f32) want = std::min(want, 2);
  }
  return want >= 4 && rank >= 4 ? 4 : want >= 2 && rank >= 2 ? 2 : 1;
}

void loop_control(const LoopGate* g, int n, int rows, int H, int rank, float* scratch, const Launch& L) {
  if (n < 1 || n > kLoopGates) throw std::invalid_argument("loop_control: 1 to kLoopGates controllers");
  if (rows <= 0 || H <= 0 || rank <= 0) return;
  LoopGates G{};
  bool apply_vec8 = (rank & 7) == 0 && rank <= kLoopApplyMaxRank, down_f32 = false;
  for (int c = 0; c < n; ++c) {
    G.g[c] = g[c];
    down_f32 = down_f32 || !g[c].down.b16;
    const uintptr_t pg = g[c].gain.b16 ? reinterpret_cast<uintptr_t>(g[c].gain.b16)
                                       : reinterpret_cast<uintptr_t>(g[c].gain.f32);
    const uintptr_t pf = g[c].forget.b16 ? reinterpret_cast<uintptr_t>(g[c].forget.b16)
                                         : reinterpret_cast<uintptr_t>(g[c].forget.f32);
    if ((pg & 15u) != 0 || (pf & 15u) != 0) apply_vec8 = false;
  }
  const int nr = loop_rows(rows);
  // Every gate block reads its rows of cur and msg, so a launch's time goes with its blocks, and a block's with the
  // weights it asks for: the outputs a block takes are the option's count, else the rule's (loop_gate_outs).
  const int no = loop_gate_outs(L, rows, n, rank, down_f32);
  const dim3 gate_grid(ceil_div(rank, no), ceil_div(rows, nr), n);
  const dim3 apply_grid(ceil_div(H, apply_vec8 ? (kLoopApplyBlock / 8) : (kLoopApplyBlock / 32)),
                        ceil_div(rows, nr), n);
  // Programmatic dependents (KernelOptions::pdl): the gate asks for its weights while the kernel before it runs, the
  // apply while the gate does.
#define FLYX_LOOP_LAUNCH(NR)                                                                                     \
  case NR:                                                                                                       \
    if (no == 4) launch_dependent(k_loop_gate<NR, 4>, gate_grid, dim3(kLoopGateThreads), L, G, H, rank, rows, scratch); \
    else if (no == 2)                                                                                            \
      launch_dependent(k_loop_gate<NR, 2>, gate_grid, dim3(kLoopGateThreads), L, G, H, rank, rows, scratch);    \
    else launch_dependent(k_loop_gate<NR, 1>, gate_grid, dim3(kLoopGateThreads), L, G, H, rank, rows, scratch); \
    if (apply_vec8)                                                                                              \
      launch_dependent(k_loop_apply_vec8<NR>, apply_grid, dim3(kLoopApplyBlock), L, G, H, rank, rows, scratch); \
    else launch_dependent(k_loop_apply<NR>, apply_grid, dim3(kLoopApplyBlock), L, G, H, rank, rows, scratch);   \
    break;
  switch (nr) {
    FLYX_LOOP_LAUNCH(1)
    FLYX_LOOP_LAUNCH(2)
    FLYX_LOOP_LAUNCH(4)
    default: throw std::logic_error("loop_control: rows a block");
  }
#undef FLYX_LOOP_LAUNCH
}

}  // namespace flyx::cuda
