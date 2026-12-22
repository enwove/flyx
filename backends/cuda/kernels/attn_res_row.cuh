// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// One row of Block Attention Residuals over 512 threads (attn_res.cu; shortconv.cu's sublayer boundary): the states'
// dot products, their softmax and the mix.
#pragma once

#include <type_traits>

#include <cooperative_groups.h>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/launchers/attn_res.cuh"

namespace flyx::cuda {

// ---- attn_res_mix -------------------------------------------------------------------------
// A 512-thread block computes one row for one or more queries over M = n_blocks + 1
// states (bank[0..n_blocks-1] and cur), each RMS-normalized (no gamma, eps = 1e-6).
// One warp owns a state's dot products, one warp owns a query's softmax, and all threads mix the channels.
constexpr int kMaxResStates = kAttnResMaxStates;

// The 512-thread row spread over a cluster of CL blocks of 512 / CL threads (block rank b holds the row's warps
// [b 16 / CL, (b + 1) 16 / CL)): a thread's row index, warp and barrier, so a kernel written for the 512-thread row
// runs the same per-thread work across CL SMs.  CL == 1 is the one-block row (grid: rows; __syncthreads).
template <int CL>
struct RowSpan {
  static constexpr int kThreads = 512 / CL, kWarps = 16 / CL;
  __device__ static int tid() {
    if constexpr (CL == 1) return threadIdx.x;
    else return int(blockIdx.x) * kThreads + int(threadIdx.x);
  }
  __device__ static int row() {
    if constexpr (CL == 1) return blockIdx.x;
    else return blockIdx.y;  // grid (CL, rows)
  }
  // Every thread of the row; orders global and shared stores before the loads after it (release / acquire).
  __device__ static void sync() {
    if constexpr (CL == 1) __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    else cooperative_groups::this_cluster().sync();
#endif
  }
  // The copy of the shared array a in the row's block b.
  template <class T>
  __device__ static T* of_block(T* a, int b) {
    if constexpr (CL == 1) return a;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    else return cooperative_groups::this_cluster().map_shared_rank(a, b);
#else
    else return a;  // CL > 1 kernels are stubs in this image.
#endif
  }
};

// block512_sum over the row of RowSpan<CL>: the same warp sums added in the same order.  A warp writes its sum to
// every block's copy before the barrier, so no block reads another's shared memory after it.
template <int CL>
__device__ __forceinline__ float row512_sum(float v) {
  if constexpr (CL == 1) {
    return block512_sum(v);
  } else {
    __shared__ float sh[16];
    const int lane = threadIdx.x & 31, warp = RowSpan<CL>::tid() >> 5;
    v = warp_sum(v);
    if (lane < CL) RowSpan<CL>::of_block(sh, lane)[warp] = v;
    RowSpan<CL>::sync();
    const float t = lane < 16 ? sh[lane] : 0.f;
    return warp_sum(t);
  }
}

// A fused push reads its old residual directly from x_src. The current state can be the
// ShortConv result in shared memory. The bank and standalone inputs are global.
struct AttnResRow {
  const float* bank;
  size_t stride;
  int n_blocks;
  const float* pushed;
  const float* cur;

  __device__ __forceinline__ const float* state(int m) const {
    if (m < n_blocks) return bank + size_t(m) * stride;
    return pushed && m == n_blocks ? pushed : cur;
  }
};

__device__ __forceinline__ float attn_res_dot(float a, float b, float sum) {
  return __fmaf_rn(a, b, sum);
}

__device__ __forceinline__ float attn_res_dot(float4 a, float4 b, float sum) {
  sum = __fmaf_rn(a.x, b.x, sum);
  sum = __fmaf_rn(a.y, b.y, sum);
  sum = __fmaf_rn(a.z, b.z, sum);
  return __fmaf_rn(a.w, b.w, sum);
}

// Only the loads cross iterations. Each accumulator still visits i, i+32, ... in order,
// with x/y/z/w consecutive in the vector path. A short batch never adds padding FMAs.
template <int Batch, class T, int NQ>
__device__ __forceinline__ void attn_res_dot_batch(const T* src, const T* queries, int stride, int i,
                                                   float& ss, float (&dq)[NQ]) {
  T v[Batch], w[NQ][Batch];
#pragma unroll
  for (int b = 0; b < Batch; ++b) v[b] = src[i + 32 * b];
#pragma unroll
  for (int q = 0; q < NQ; ++q)
#pragma unroll
    for (int b = 0; b < Batch; ++b) w[q][b] = __ldg(queries + size_t(q) * stride + i + 32 * b);
#pragma unroll
  for (int b = 0; b < Batch; ++b) {
    ss = attn_res_dot(v[b], v[b], ss);
#pragma unroll
    for (int q = 0; q < NQ; ++q) dq[q] = attn_res_dot(v[b], w[q][b], dq[q]);
  }
}

// The loads a lane has in flight at once (the batch groups loads only: the same sums in the same order).  Lean
// (option attn_res_lean, four queries): one load a lane at a time, so that two blocks of 512 threads fit an SM.
// Else few enough to bound the live float4s when several queries share the same state load; more in a round's
// fused boundary (Fused), where a batch is a memory round trip the whole round waits for.
template <int NQ, bool Lean, bool Fused>
constexpr int kAttnResDotBatch = Lean ? 1 : Fused ? (NQ == 4 ? 6 : 9) : NQ == 1 ? 6 : 3;

template <int Batch, class T, int NQ>
__device__ __forceinline__ void attn_res_state_dots(const T* src, const T* queries, int count, int lane,
                                                    float& ss, float (&dq)[NQ]) {
  int i = lane;
  for (; i < count - 32 * (Batch - 1); i += 32 * Batch)
    attn_res_dot_batch<Batch>(src, queries, count, i, ss, dq);
  for (; i < count; i += 32) attn_res_dot_batch<1>(src, queries, count, i, ss, dq);
}

// CL > 1 (RowSpan): the warp that took a state writes its values to every block's copy before the barrier, so each
// block takes the same softmax from its own shared memory and none reads another's after the barrier.  Fused: the
// fused boundary's load batches (kAttnResDotBatch).
template <int NQ, int CL = 1, bool Lean = false, bool Fused = false, class RowT = AttnResRow>
__device__ __forceinline__ void attn_res_weights(const RowT& row, int M, const float* queries, int H,
                                                 bool vec4, float (&alpha)[NQ][kMaxResStates]) {
  const int lane = threadIdx.x & 31, warp = RowSpan<CL>::tid() >> 5;
  __shared__ float inv[kMaxResStates];
  constexpr int batch = kAttnResDotBatch<NQ, Lean, Fused>;
  const float inv_sqrt_h = rsqrtf(float(H));
  for (int m = warp; m < M; m += 16) {
    const float* src = row.state(m);
    float ss = 0.f, dq[NQ]{};
    if (vec4)
      attn_res_state_dots<batch>(reinterpret_cast<const float4*>(src), reinterpret_cast<const float4*>(queries),
                                 H / 4, lane, ss, dq);
    else
      attn_res_state_dots<batch>(src, queries, H, lane, ss, dq);
    const float inv_rms = rsqrtf(warp_sum(ss) / float(H) + 1e-6f);
    const float scale = inv_rms * inv_sqrt_h;
    if constexpr (CL == 1) {
      if (lane == 0) inv[m] = inv_rms;
    } else {
      if (lane < CL) RowSpan<CL>::of_block(inv, lane)[m] = inv_rms;
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      const float dot = warp_sum(dq[q]) * scale;
      if constexpr (CL == 1) {
        if (lane == 0) alpha[q][m] = dot;
      } else {
        if (lane < CL) RowSpan<CL>::of_block(&alpha[0][0], lane)[q * kMaxResStates + m] = dot;
      }
    }
  }
  RowSpan<CL>::sync();

  // One warp per query evaluates the independent exponentials together. Both folds broadcast
  // exactly the M real states in ascending order, including when a lane owns a second state.
  for (int w = threadIdx.x >> 5; w < NQ; w += blockDim.x >> 5) {
    static_assert(kMaxResStates == 64);
    const int first = min(M, 32);
    const float d0 = lane < first ? alpha[w][lane] : 0.f;
    const float d1 = lane + 32 < M ? alpha[w][lane + 32] : 0.f;
    float mx = -INFINITY;
    for (int m = 0; m < first; ++m) mx = fmaxf(mx, __shfl_sync(0xffffffffu, d0, m));
    for (int m = 0; m < M - 32; ++m) mx = fmaxf(mx, __shfl_sync(0xffffffffu, d1, m));
    const float e0 = lane < first ? expf(d0 - mx) : 0.f;
    const float e1 = lane + 32 < M ? expf(d1 - mx) : 0.f;
    float z = 0.f;
    for (int m = 0; m < first; ++m) z += __shfl_sync(0xffffffffu, e0, m);
    for (int m = 0; m < M - 32; ++m) z += __shfl_sync(0xffffffffu, e1, m);
    const float inv_z = 1.f / z;
    if (lane < first) alpha[w][lane] = (e0 * inv_z) * inv[lane];
    if (lane + 32 < M) alpha[w][lane + 32] = (e1 * inv_z) * inv[lane + 32];
  }
  __syncthreads();
}

__device__ __forceinline__ void attn_res_add(float a, float v, float& sum) {
  sum = __fmaf_rn(a, v, sum);
}

__device__ __forceinline__ void attn_res_add(float a, float4 v, float4& sum) {
  sum.x = __fmaf_rn(a, v.x, sum.x);
  sum.y = __fmaf_rn(a, v.y, sum.y);
  sum.z = __fmaf_rn(a, v.z, sum.z);
  sum.w = __fmaf_rn(a, v.w, sum.w);
}

// Every query's mix of the row's values tid + 512 k (T float4: four channels a value): a thread sums its values
// over the M states in order, the first query's to out0, the others' to out (a query's rows query_stride values
// apart; null: nowhere).
// batch: the states whose loads a thread has in flight at once (the same sums in the same order).
template <int CL, int batch, class T, int NQ, class RowT = AttnResRow>
__device__ __forceinline__ void attn_res_mix_channels(const RowT& row, int M, int count,
                                                      const float (&alpha)[NQ][kMaxResStates],
                                                      T* out0, T* out, size_t query_stride) {
  for (int i = RowSpan<CL>::tid(); i < count; i += 512) {
    T mix[NQ]{};
    for (int m = 0; m < M; m += batch) {
      T v[batch];
      float a[batch][NQ];
#pragma unroll
      for (int b = 0; b < batch; ++b) {
        if (m + b < M) {
          v[b] = reinterpret_cast<const T*>(row.state(m + b))[i];
#pragma unroll
          for (int q = 0; q < NQ; ++q) a[b][q] = alpha[q][m + b];
        }
      }
#pragma unroll
      for (int b = 0; b < batch; ++b) {
        if (m + b < M) {
#pragma unroll
          for (int q = 0; q < NQ; ++q) attn_res_add(a[b][q], v[b], mix[q]);
        }
      }
    }
    out0[i] = mix[0];
    if constexpr (NQ > 1) {
      if (out) {
#pragma unroll
        for (int q = 1; q < NQ; ++q) out[size_t(q) * query_stride + i] = mix[q];
      }
    }
  }
}

// A norm's mixes (the fused boundary's): every query's mix of the row's channels tid + 512 u, the channels rmsnorm
// gives the thread, so the thread that squares a channel has mixed it: no barrier and no read of another thread's
// values between the mix and the row's sum.  The first query's stay in mix0; the others' go to out (a query's rows
// row.stride apart; null: nowhere).  attn_res_mix_channels' sums, a channel at a time.
template <int NQ, int U, int CL>
__device__ __forceinline__ void attn_res_mix_own(const AttnResRow& row, int M, int H,
                                                 const float (&alpha)[NQ][kMaxResStates], float (&mix0)[U],
                                                 float* out) {
  constexpr int batch = U > 5 ? 4 : 8;  // the states in flight at once: 40 values a thread at either unroll
  const int tid = RowSpan<CL>::tid();
  float mix[NQ][U];
#pragma unroll
  for (int q = 0; q < NQ; ++q)
#pragma unroll
    for (int u = 0; u < U; ++u) mix[q][u] = 0.f;
  for (int m = 0; m < M; m += batch) {
    float v[batch][U], a[batch][NQ];
#pragma unroll
    for (int b = 0; b < batch; ++b) {
      if (m + b < M) {
        const float* src = row.state(m + b);
#pragma unroll
        for (int u = 0; u < U; ++u)
          if (tid + u * 512 < H) v[b][u] = src[tid + u * 512];
#pragma unroll
        for (int q = 0; q < NQ; ++q) a[b][q] = alpha[q][m + b];
      }
    }
#pragma unroll
    for (int b = 0; b < batch; ++b) {
      if (m + b < M) {
#pragma unroll
        for (int q = 0; q < NQ; ++q)
#pragma unroll
          for (int u = 0; u < U; ++u)
            if (tid + u * 512 < H) attn_res_add(a[b][q], v[b][u], mix[q][u]);
      }
    }
  }
#pragma unroll
  for (int u = 0; u < U; ++u) mix0[u] = mix[0][u];
  if constexpr (NQ > 1) {
    if (out) {
#pragma unroll
      for (int q = 1; q < NQ; ++q)
#pragma unroll
        for (int u = 0; u < U; ++u)
          if (tid + u * 512 < H) out[size_t(q) * row.stride + tid + u * 512] = mix[q][u];
    }
  }
}

}  // namespace flyx::cuda
