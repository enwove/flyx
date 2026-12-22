// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Linears in float32 with the exact weights: a round's projections and routers, and a prompt pass's.
#include <algorithm>
#include <stdexcept>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/linear_f32.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/round_weight.cuh"

namespace flyx::cuda {
namespace {

// A row's sum of an 8-element chunk: its eight products added in order.
__device__ __forceinline__ float linear_f32_chunk(float a, const float (&wv)[8], float4 x0, float4 x1) {
  a = __fmaf_rn(wv[0], x0.x, a); a = __fmaf_rn(wv[1], x0.y, a);
  a = __fmaf_rn(wv[2], x0.z, a); a = __fmaf_rn(wv[3], x0.w, a);
  a = __fmaf_rn(wv[4], x1.x, a); a = __fmaf_rn(wv[5], x1.y, a);
  a = __fmaf_rn(wv[6], x1.z, a); a = __fmaf_rn(wv[7], x1.w, a);
  return a;
}

// 8-element chunks of K: K % 8 == 0, x's rows and the weights aligned to 16 bytes.
__host__ __device__ __forceinline__ bool linear_f32_vec8(const float* x, int ldx, const void* W, int K) {
  return (K & 7) == 0 && (ldx & 3) == 0 && (reinterpret_cast<uintptr_t>(W) & 15u) == 0 &&
         (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
}

// Shared inner dot-product helper for k_linear_f32 (S=1) and k_linear_f32_split (S=kWarps), preserving exact FMA
// order for both bf16 and f32 weights with zero shared-memory overhead when S == 1.
template <int NR, int S, typename Weight>
__device__ __forceinline__ void linear_f32_accum(const float* x, int ldx, const Weight* __restrict__ W, int n, int K,
                                                 int r0, int rows, int lane, int part, float (&acc)[NR]) {
  const Weight* w = W + size_t(n) * K;
  const float* xr[NR];
#pragma unroll
  for (int j = 0; j < NR; ++j) {
    xr[j] = x + size_t(min(r0 + j, rows - 1)) * ldx;
    acc[j] = 0.f;
  }
  if (linear_f32_vec8(x, ldx, W, K)) {
    const int K8 = K >> 3;
    const int k_start = part * 32 + lane;
    Weights8<Weight> w_cur{};
    if (k_start < K8) w_cur.load(w, k_start);
    pdl_wait();
    for (int k = k_start; k < K8; k += 32 * S) {
      const int k_next = k + 32 * S;
      Weights8<Weight> w_next{};
      if (k_next < K8) w_next.load(w, k_next);
      float wv[8];
      w_cur.widen(wv);
#pragma unroll
      for (int j = 0; j < NR; ++j) {
        const float4 x0 = reinterpret_cast<const float4*>(xr[j])[2 * k];
        const float4 x1 = reinterpret_cast<const float4*>(xr[j])[2 * k + 1];
        acc[j] = linear_f32_chunk(acc[j], wv, x0, x1);
      }
      w_cur = w_next;
    }
  } else {
    pdl_wait();
    for (int k = part * 32 + lane; k < K; k += 32 * S) {
      const float wk = in_value(w + k);
#pragma unroll
      for (int j = 0; j < NR; ++j) acc[j] = __fmaf_rn(wk, xr[j][k], acc[j]);
    }
  }
}

// Shared-memory activation-reusing linear_f32 for vec8-aligned shapes (N > 128): WARPS outputs per CTA share
// cooperatively loaded [NR][256] float tiles of x via bank-conflict-free sx0/sx1[NR][32] float4 arrays while
// double-buffering the next 8-element weight vector in registers.  Exact same FMA order and warp_sum as k_linear_f32
// (0-ULP bit-identical across NR = 1, 2, 4, 8 and bf16/f32 weights).
template <int NR, int WARPS, typename Weight>
__global__ void __launch_bounds__(WARPS * 32)
    k_linear_f32_smem(const float* x, int ldx, const Weight* __restrict__ W, int N, int K, float* y, int ldy, int rows,
                      int accumulate) {
  constexpr int kThreads = WARPS * 32;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n = int(blockIdx.x) * WARPS + warp;
  const int r0 = int(blockIdx.y) * NR;
  const int K8 = K >> 3;
  const Weight* w = (n < N) ? (W + size_t(n) * K) : nullptr;

  Weights8<Weight> w_cur{};
  if (w && lane < K8) w_cur.load(w, lane);
  pdl_wait();
  pdl_trigger();

  __shared__ float4 sx0[2][NR][32];
  __shared__ float4 sx1[2][NR][32];
  float acc[NR];
#pragma unroll
  for (int j = 0; j < NR; ++j) acc[j] = 0.f;

  int buf = 0;
  for (int k0 = 0; k0 < K8; k0 += 32) {
    const int tile_f4 = min(64, 2 * (K8 - k0));
#pragma unroll
    for (int idx = tid; idx < NR * 64; idx += kThreads) {
      const int j = idx >> 6;
      const int c = idx & 63;
      if (c < tile_f4) {
        const int rr = min(r0 + j, rows - 1);
        const float4 v = reinterpret_cast<const float4*>(x + size_t(rr) * ldx)[2 * k0 + c];
        if ((c & 1) == 0) sx0[buf][j][c >> 1] = v;
        else sx1[buf][j][c >> 1] = v;
      }
    }
    __syncthreads();

    const int k = k0 + lane;
    const int k_next = k + 32;
    Weights8<Weight> w_next{};
    if (w && k_next < K8) w_next.load(w, k_next);
    if (w && k < K8) {
      float wv[8];
      w_cur.widen(wv);
#pragma unroll
      for (int j = 0; j < NR; ++j) acc[j] = linear_f32_chunk(acc[j], wv, sx0[buf][j][lane], sx1[buf][j][lane]);
    }
    w_cur = w_next;
    buf ^= 1;
  }

  if (n >= N) return;
#pragma unroll
  for (int j = 0; j < NR; ++j) {
    const float v = warp_sum(acc[j]);
    if (lane == 0 && r0 + j < rows) {
      float* out = y + (size_t(r0) + j) * ldy + n;
      *out = accumulate ? *out + v : v;
    }
  }
}

// A warp: one output for NR rows; vectorized 8-element chunks when K % 8 == 0 and aligned (identical order for bf16/f32).
template <int NR, typename Weight>
__global__ void __launch_bounds__(kLoopLinearBlock)
    k_linear_f32(const float* x, int ldx, const Weight* __restrict__ W, int N, int K, float* y, int ldy, int rows,
                 int accumulate) {
  pdl_trigger();
  const int lane = threadIdx.x & 31, n = blockIdx.x * int(blockDim.x >> 5) + (threadIdx.x >> 5);
  const int r0 = blockIdx.y * NR;
  if (n >= N) return;
  float acc[NR];
  linear_f32_accum<NR, 1>(x, ldx, W, n, K, r0, rows, lane, 0, acc);
#pragma unroll
  for (int j = 0; j < NR; ++j) {
    const float v = warp_sum(acc[j]);
    if (lane == 0 && r0 + j < rows) {
      float* out = y + (size_t(r0) + j) * ldy + n;
      *out = accumulate ? *out + v : v;
    }
  }
}

// A sparse MoE's router as rounds run it (router_f32, by launch_dependent): k_linear_f32's sums in k_linear_f32's
// order (a warp one output n for NR rows, a lane's chunks lane, lane + 32, ... in order, then the warp's tree;
// gemm_router counts on it).  With 8-element chunks (linear_f32_vec8) a lane asks for the weights of kRouterAhead of
// its chunks at once, before the wait for the rows, and for the rows' chunks two ahead of the sums that take them;
// else single values, read after the wait.
constexpr int kRouterAhead = 10;  // a lane's chunks of K = 2304 (9) and 2560 (10): Inkling-2-Mini's, Qwen4Exp's
static_assert(kRouterAhead % 2 == 0, "a lane's chunks take the rows' two slots in turn, past kRouterAhead too");
template <int NR, typename Weight>
__global__ void __launch_bounds__(kLoopLinearBlock)
    k_router_f32(const float* x, int ldx, const Weight* __restrict__ W, int N, int K, float* y, int ldy, int rows) {
  pdl_trigger();
  const int lane = threadIdx.x & 31, n = blockIdx.x * (kLoopLinearBlock / 32) + (threadIdx.x >> 5);
  const int r0 = blockIdx.y * NR;
  const int K8 = K >> 3;
  const bool vec8 = linear_f32_vec8(x, ldx, W, K);
  const Weight* w = W + size_t(n < N ? n : 0) * K;
  Weights8<Weight> wq[kRouterAhead];
  if (vec8 && n < N) {
#pragma unroll
    for (int c = 0; c < kRouterAhead; ++c)
      if (lane + 32 * c < K8) wq[c].load(w, lane + 32 * c);
  }
  pdl_wait();  // x: the kernel before
  if (n >= N) return;
  const float* xr[NR];
  float acc[NR];
#pragma unroll
  for (int j = 0; j < NR; ++j) {
    xr[j] = x + size_t(min(r0 + j, rows - 1)) * ldx;
    acc[j] = 0.f;
  }
  if (vec8) {
    float4 xq[2][NR][2];  // the rows' chunks in flight: the chunk about to be summed and the one after it
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int k = lane + 32 * c;
      if (k >= K8) continue;
#pragma unroll
      for (int j = 0; j < NR; ++j) {
        xq[c][j][0] = reinterpret_cast<const float4*>(xr[j])[2 * k];
        xq[c][j][1] = reinterpret_cast<const float4*>(xr[j])[2 * k + 1];
      }
    }
    for (int c0 = 0; lane + 32 * c0 < K8; c0 += kRouterAhead) {
      if (c0) {  // (a longer row's further chunks)
#pragma unroll
        for (int c = 0; c < kRouterAhead; ++c)
          if (lane + 32 * (c0 + c) < K8) wq[c].load(w, lane + 32 * (c0 + c));
      }
#pragma unroll
      for (int c = 0; c < kRouterAhead; ++c) {
        const int k = lane + 32 * (c0 + c);
        if (k >= K8) continue;
        float4 x0[NR], x1[NR];
#pragma unroll
        for (int j = 0; j < NR; ++j) {
          x0[j] = xq[c & 1][j][0];
          x1[j] = xq[c & 1][j][1];
        }
        const int k2 = k + 64;
        if (k2 < K8) {
#pragma unroll
          for (int j = 0; j < NR; ++j) {
            xq[c & 1][j][0] = reinterpret_cast<const float4*>(xr[j])[2 * k2];
            xq[c & 1][j][1] = reinterpret_cast<const float4*>(xr[j])[2 * k2 + 1];
          }
        }
        float wv[8];
        wq[c].widen(wv);
#pragma unroll
        for (int j = 0; j < NR; ++j) acc[j] = linear_f32_chunk(acc[j], wv, x0[j], x1[j]);
      }
    }
  } else {
    for (int k = lane; k < K; k += 32) {
      const float wk = in_value(w + k);
#pragma unroll
      for (int j = 0; j < NR; ++j) acc[j] = __fmaf_rn(wk, xr[j][k], acc[j]);
    }
  }
#pragma unroll
  for (int j = 0; j < NR; ++j) {
    const float v = warp_sum(acc[j]);
    if (lane == 0 && r0 + j < rows) y[(size_t(r0) + j) * ldy + n] = v;
  }
}

// Few outputs (N <= 128: a router's): the block's 8 warps on one output for NR rows, warp p taking K's runs of 32
// 8-element chunks p, p + 8, ... (lane l: chunks 32 p + l, 32 (p + 8) + l, ..., in order), then the 8 warps' trees in
// order; vectorized 8-element chunks when K % 8 == 0 and aligned, else single values in their place (identical order
// for bf16/f32).
template <int NR, typename Weight>
__global__ void __launch_bounds__(kLoopLinearBlock)
    k_linear_f32_split(const float* x, int ldx, const Weight* __restrict__ W, int N, int K, float* y, int ldy,
                       int rows, int accumulate) {
  pdl_trigger();
  constexpr int kWarps = kLoopLinearBlock / 32, S = kWarps;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, part = warp % S;
  const int n = blockIdx.x * (kWarps / S) + warp / S;
  const int r0 = blockIdx.y * NR;
  float acc[NR];
#pragma unroll
  for (int j = 0; j < NR; ++j) acc[j] = 0.f;
  if (n < N) linear_f32_accum<NR, S>(x, ldx, W, n, K, r0, rows, lane, part, acc);
  float v[NR];
#pragma unroll
  for (int j = 0; j < NR; ++j) v[j] = warp_sum(acc[j]);
  __shared__ float parts[kWarps][NR];
  if (lane == 0)
#pragma unroll
    for (int j = 0; j < NR; ++j) parts[warp][j] = v[j];
  __syncthreads();
  if (part != 0 || n >= N) return;
#pragma unroll
  for (int j = 0; j < NR; ++j)
#pragma unroll
    for (int p = 1; p < S; ++p) v[j] += parts[warp + p][j];
#pragma unroll
  for (int j = 0; j < NR; ++j) {
    if (lane == 0 && r0 + j < rows) {
      float* out = y + (size_t(r0) + j) * ldy + n;
      *out = accumulate ? *out + v[j] : v[j];
    }
  }
}

// A prefill pass's float32 linear of few outputs (linear_f32_pass): a lane an output, 32 a block, the block's 8 warps
// over K's 8-element chunks (warp p: chunks p, p + 8, ..., 8 FMAs a chunk in K's order), the warps' sums then added in
// order; TR rows a block read each weight once.  An output's sums are the same whatever TR, the block and the pass's
// rows: a row has the same bits in a pass of any length.  VEC: K % 8 == 0 and the rows and weights 16-byte aligned
// (the same order, wider loads).
constexpr int kPassLinearWarps = 8;
__device__ __forceinline__ void load_w8_at(const float* w, int k, int K, bool vec, float (&out)[8]) {
  if (vec) {
    load_w8(w, k >> 3, out);
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = k + i < K ? __ldg(w + k + i) : 0.f;
  }
}
__device__ __forceinline__ void load_w8_at(const bf16* w, int k, int K, bool vec, float (&out)[8]) {
  if (vec) {
    load_w8(w, k >> 3, out);
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = k + i < K ? in_value(w + k + i) : 0.f;
  }
}
template <int TR, bool VEC, typename Weight>
__global__ void __launch_bounds__(32 * kPassLinearWarps)
    k_linear_f32_pass(const float* x, int ldx, const Weight* __restrict__ W, int N, int K, float* y, int ldy, int rows,
                      int accumulate) {
  pdl_trigger();
  __shared__ float parts[kPassLinearWarps][TR][32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int n = int(blockIdx.x) * 32 + lane, r0 = int(blockIdx.y) * TR;
  const Weight* w = W + size_t(min(n, N - 1)) * K;
  float acc[TR];
#pragma unroll
  for (int j = 0; j < TR; ++j) acc[j] = 0.f;
  const int chunks = (K + 7) >> 3;
#pragma unroll 2
  for (int c = warp; c < chunks; c += kPassLinearWarps) {
    const int k = 8 * c;
    float wv[8];
    load_w8_at(w, k, K, VEC, wv);
#pragma unroll
    for (int j = 0; j < TR; ++j) {
      const float* xr = x + size_t(min(r0 + j, rows - 1)) * ldx + k;
      float xv[8];
      if constexpr (VEC) {
        const float4 a = *reinterpret_cast<const float4*>(xr), b = *reinterpret_cast<const float4*>(xr + 4);
        xv[0] = a.x, xv[1] = a.y, xv[2] = a.z, xv[3] = a.w, xv[4] = b.x, xv[5] = b.y, xv[6] = b.z, xv[7] = b.w;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = k + i < K ? xr[i] : 0.f;
      }
      float a = acc[j];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (VEC || k + i < K) a = __fmaf_rn(wv[i], xv[i], a);
      acc[j] = a;
    }
  }
#pragma unroll
  for (int j = 0; j < TR; ++j) parts[warp][j][lane] = acc[j];
  __syncthreads();
  for (int i = threadIdx.x; i < TR * 32; i += 32 * kPassLinearWarps) {
    const int j = i >> 5, col = int(blockIdx.x) * 32 + (i & 31);
    if (r0 + j >= rows || col >= N) continue;
    float v = parts[0][j][i & 31];
#pragma unroll
    for (int p = 1; p < kPassLinearWarps; ++p) v += parts[p][j][i & 31];
    float* out = y + size_t(r0 + j) * ldy + col;
    *out = accumulate ? *out + v : v;
  }
}

}  // namespace

void router_f32(const float* x, int ldx, RoundWeight W, int N, int K, float* y, int ldy, int rows, const Launch& L) {
  if (rows <= 0 || N <= 0) return;
  const int nr = loop_rows(rows);
  const dim3 grid(ceil_div(N, kLoopLinearBlock / 32), ceil_div(rows, nr));
  // A programmatic dependent (KernelOptions::pdl): its warps ask for their weights while the kernel before it runs.
  auto launch = [&](const auto* w) {
    using Weight = std::remove_cv_t<std::remove_pointer_t<decltype(w)>>;
    switch (nr) {
      case 1:
        launch_dependent(k_router_f32<1, Weight>, grid, dim3(kLoopLinearBlock), L, x, ldx, w, N, K, y, ldy, rows);
        break;
      case 2:
        launch_dependent(k_router_f32<2, Weight>, grid, dim3(kLoopLinearBlock), L, x, ldx, w, N, K, y, ldy, rows);
        break;
      default:
        launch_dependent(k_router_f32<4, Weight>, grid, dim3(kLoopLinearBlock), L, x, ldx, w, N, K, y, ldy, rows);
        break;
    }
  };
  if (W.b16) launch(W.b16);
  else launch(W.f32);
}

void linear_f32(const float* x, int ldx, RoundWeight W, int N, int K, float* y, int ldy, int rows, bool accumulate,
                cudaStream_t st, const Launch* L) {
  if (rows <= 0 || N <= 0) return;
  const int acc = accumulate ? 1 : 0;
  // Few outputs (a router's): a block's 8 warps on one (k_linear_f32_split), else a few blocks would read all of W one
  // warp at a time (gpt-oss's router, 32 x 2880: 32 blocks, where a warp an output makes 4).  N alone decides, so a
  // row's bits are the same in every row count.  For N > 128 and 5..8 rows, NR = 8 reads W once instead of twice.
  const bool split = N <= 128;
  const void* wp = W.b16 ? static_cast<const void*>(W.b16) : static_cast<const void*>(W.f32);
  const bool vec8 = !split && linear_f32_vec8(x, ldx, wp, K);
  if (vec8 && rows >= 3) {
    const int nr = rows <= 4 ? 4 : 8;
    const int warps = N <= 512 ? 4 : 8;
    const dim3 grid(ceil_div(N, warps), ceil_div(rows, nr));
    const dim3 block(warps * 32);
    auto run_s = [&](auto kernel, const auto* w) {
      if (L) launch_dependent(kernel, grid, block, *L, x, ldx, w, N, K, y, ldy, rows, acc);
      else kernel<<<grid, block, 0, st>>>(x, ldx, w, N, K, y, ldy, rows, acc);
    };
    auto launch_s = [&](const auto* w) {
      using Weight = std::remove_cv_t<std::remove_pointer_t<decltype(w)>>;
      if (warps == 4) {
        if (nr == 4) run_s(k_linear_f32_smem<4, 4, Weight>, w);
        else run_s(k_linear_f32_smem<8, 4, Weight>, w);
      } else {
        if (nr == 4) run_s(k_linear_f32_smem<4, 8, Weight>, w);
        else run_s(k_linear_f32_smem<8, 8, Weight>, w);
      }
    };
    if (W.b16) launch_s(W.b16);
    else launch_s(W.f32);
    return;
  }
  const int nr = loop_rows(rows);
  const int warps = (!split && N <= 512) ? 2 : (kLoopLinearBlock / 32);
  const int threads = split ? kLoopLinearBlock : (warps * 32);
  const dim3 grid(split ? N : ceil_div(N, warps), ceil_div(rows, nr));
  auto run = [&](auto kernel, const auto* w) {
    if (L) launch_dependent(kernel, grid, dim3(threads), *L, x, ldx, w, N, K, y, ldy, rows, acc);
    else kernel<<<grid, threads, 0, st>>>(x, ldx, w, N, K, y, ldy, rows, acc);
  };
  auto launch = [&](const auto* w) {
    using Weight = std::remove_cv_t<std::remove_pointer_t<decltype(w)>>;
    if (split) {
      switch (nr) {
        case 1: run(k_linear_f32_split<1, Weight>, w); break;
        case 2: run(k_linear_f32_split<2, Weight>, w); break;
        default: run(k_linear_f32_split<4, Weight>, w); break;
      }
      return;
    }
    switch (nr) {
      case 1: run(k_linear_f32<1, Weight>, w); break;
      case 2: run(k_linear_f32<2, Weight>, w); break;
      default: run(k_linear_f32<4, Weight>, w); break;
    }
  };
  if (W.b16) launch(W.b16);
  else launch(W.f32);
}

void linear_f32_pass(const float* x, int ldx, RoundWeight W, int N, int K, float* y, int ldy, int rows, bool accumulate,
                     cudaStream_t st) {
  if (rows <= 0 || N <= 0) return;
  const int acc = accumulate ? 1 : 0;
  auto launch = [&](const auto* w) {
    using Weight = std::remove_cv_t<std::remove_pointer_t<decltype(w)>>;
    const bool vec = linear_f32_vec8(x, ldx, w, K);
    auto run = [&](auto tr, auto v) {
      constexpr int TR = decltype(tr)::value;
      const dim3 grid(ceil_div(N, 32), ceil_div(rows, TR));
      k_linear_f32_pass<TR, decltype(v)::value><<<grid, 32 * kPassLinearWarps, 0, st>>>(x, ldx, w, N, K, y, ldy, rows,
                                                                                        acc);
    };
    // rows a block: enough blocks for the GPU at short passes, the weights read fewer times at long ones.  Outputs in
    // more than one block of 32: 2 rows up to 96, 4 up to 160, 8 above; in one: 2 up to 224, 4 up to 512, 8 above;
    // float32 weights 32 past 4,096 rows (bf16 ones stay at 8, faster there); the scalar loads (K % 8, or rows or
    // weights off 16 bytes) 2 alone.  us of this alone with 2 / 4 / 8 rows a block, driver 620.70.06, 3 runs, the same
    // bits: gpt-oss-120b's router (128 bf16 outputs over 2,880) at 128 rows RTX PRO 6000 23.2 / 21.9 / 23.1, L40S 29.2
    // / 19.9 / 27.8, L4 46.0 / 38.2 / 40.3, at 256 rows 28.3 / 29.6 / 24.2, 44.7 / 33.5 / 28.7, 107.9 / 78.0 / 56.6;
    // Inkling-2-Mini's (128 float32 over 2,304) at 192 rows 34.5 / 28.9 / 26.7, 42.2 / 34.5 / 24.5, 119.7 / 73.8 /
    // 43.3; 64 float32 outputs at 96 rows 17.7 / 19.1 / 26.0 on the RTX PRO 6000; 32 bf16 outputs at 384 rows 30.8 /
    // 23.5 / 23.1, 23.4 / 19.8 / 27.7, 36.4 / 27.2 / 32.1.  This and moe_route on gpt-oss-120b's router (cuda_bench
    // route 128 2880 4 softmax), an RTX 5090 (driver 620.70.06) at 384 and 512 rows 43.7 and 64.1 with 2 rows a block
    // against 33.3 and 34.2 with 8 (the RTX PRO 6000 41.4 and 51.9 against 36.5 and 38.5).  The float32 weights' cut at
    // 4,096 rows: no other as fast on every shape and GPU measured.  us with 8 / 32 rows a block: the RTX PRO 6000's 64
    // float32 outputs at 2,048 and 3,072 rows 54.7 / 56.4 and 103.9 / 105.0, at 16,384 438.6 / 547.5, where
    // gpt-oss-120b's router in float32 with moe_route takes 221.1 / 204.3 at 3,072 rows and 293.6 / 215.0 at 4,096 (an
    // RTX 5090, driver 595.112.07: 225.1 / 170.0 and 292.5 / 219.2); an L40S and an L4 faster with 16 or 32 rows a
    // block from 1,024 and 2,048 rows.  In Inkling-2-Mini's prefill passes (UD-IQ3_XXS; kernel traces, its router's 48
    // launches' us with 2 rows a block / this rule's) on an L40S: 128 rows 1,128 / 1,031 (4), 160 1,013 / 1,079 (4),
    // 192 1,222 / 1,321 (8), 224 1,494 / 1,330 (8), 256 1,647 / 1,334 (8); its prefill end to end against 2 rows a
    // block up to 512 (flyx bench -n 1 --no-spec, alternating, 3 runs) on the L40S 0.4% and 0.2% slower at 160 and
    // 192 tokens, past the runs' spread, and within 0.2% at 96 to 128; 0.4-2.4% faster at 128 to 224 on an RTX PRO
    // 6000, gpt-oss-120b's there within 1% at 96 to 224.  Passes of more than 256 rows come here with option fusion=0
    // alone.
    if (!vec) run(std::integral_constant<int, 2>{}, std::false_type{});
    else if (rows <= (N > 32 ? 96 : 224)) run(std::integral_constant<int, 2>{}, std::true_type{});
    else if (rows <= (N > 32 ? 160 : 512)) run(std::integral_constant<int, 4>{}, std::true_type{});
    else if constexpr (std::is_same_v<Weight, float>) {
      if (rows > 4096) run(std::integral_constant<int, 32>{}, std::true_type{});
      else run(std::integral_constant<int, 8>{}, std::true_type{});
    } else {
      run(std::integral_constant<int, 8>{}, std::true_type{});
    }
  };
  if (W.b16) launch(W.b16);
  else launch(W.f32);
}

}  // namespace flyx::cuda
