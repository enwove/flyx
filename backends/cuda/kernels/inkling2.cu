// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Inkling-2 target kernels: logit softcapping, Block Attention Residuals, cross-pass loop control,
// causal depthwise ShortConv (with optional per-head dynamic taps), and relative-position-bias attention.
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

#include <cooperative_groups.h>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/inkling2_paged.h"
#include "backends/cuda/kernels/kernels.cuh"
#include "backends/cuda/variants/prefill_shapes.h"

namespace flyx::cuda {

bool rel_far_pass(const Launch& L, int position, int rows, int rel_extent, int window) {
  const long long far_keys = (long long)position + rows - rel_extent, pairs = opts(L).attn_far_pairs;
  return window <= 0 && rel_extent > 0 && far_keys > 0 && pairs > 0 && rows * far_keys >= pairs;
}

namespace {

// ---- softcap_rows -------------------------------------------------------------------------
__global__ void k_softcap_rows(float* logits, int ld, int V, float cap) {
  pdl_trigger();
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (v >= V) return;
  float* p = logits + size_t(r) * ld + v;
  const float x = *p;
  if (isfinite(x)) *p = cap * tanhf(x / cap);
}

// ---- attn_res_mix -------------------------------------------------------------------------
// A 512-thread block computes one row for one or more queries over M = n_blocks + 1
// states (bank[0..n_blocks-1] and cur), each RMS-normalized (no gamma, eps = 1e-6).
// One warp owns a state's dot products, one warp owns a query's softmax, and all threads mix the channels.
constexpr int kMaxResStates = kAttnResMaxStates;

// Exact block_sum order for 512-thread (16-warp) blocks in a single barrier (matches rows.cu::block512_sum).
__device__ __forceinline__ float block512_sum(float v) {
  __shared__ float sh[16];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  const float t = lane < 16 ? sh[lane] : 0.f;
  return warp_sum(t);
}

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

// Zero-copy AttnRes bank reader for paged row-result objects (Class 5): each bank entry points directly
// to its producer visit's active row-result slice (streaming arena or fixed VA) rather than a contiguous copy.
struct AttnResRowPaged {
  const float* const* ptrs;
  size_t row_offset;
  size_t stride;
  int n_blocks;
  static constexpr const float* pushed = nullptr;
  const float* cur;

  __device__ __forceinline__ const float* state(int m) const {
    return m < n_blocks ? ptrs[m] + row_offset : cur;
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
constexpr int kAttnResDotBatch = Lean ? (NQ == 4 ? 1 : 2) : Fused ? (NQ == 4 ? 6 : 9) : NQ == 1 ? 6 : 3;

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
// also: the same mixed values in shared memory too, query q's at also + q count (null: not).
template <int CL, int batch, class T, int NQ, class RowT = AttnResRow>
__device__ __forceinline__ void attn_res_mix_channels(const RowT& row, int M, int count,
                                                      const float (&alpha)[NQ][kMaxResStates],
                                                      T* out0, T* out, size_t query_stride, T* also = nullptr) {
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
    if (also) {
#pragma unroll
      for (int q = 0; q < NQ; ++q) also[q * count + i] = mix[q];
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

template <int NQ, bool Lean = false, class RowT = AttnResRow>
__device__ __forceinline__ void attn_res_mix_row(const RowT& row, const float* queries, int H, bool vec4,
                                                 float* out0, float* out) {
  const int M = row.n_blocks + int(row.pushed != nullptr) + 1;
  __shared__ float alpha[NQ][kMaxResStates];
  attn_res_weights<NQ, 1, Lean>(row, M, queries, H, vec4, alpha);
  if (vec4 && ((reinterpret_cast<uintptr_t>(out0) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0)
    attn_res_mix_channels<1, 4>(row, M, H / 4, alpha, reinterpret_cast<float4*>(out0),
                                reinterpret_cast<float4*>(out), row.stride / 4);
  else
    attn_res_mix_channels<1, 4>(row, M, H, alpha, out0, out, row.stride);
}

template <int NQ, bool Lean>
__device__ __forceinline__ void attn_res_mix_block(const float* __restrict__ bank, int n_blocks,
                                                   const float* __restrict__ cur, const float* __restrict__ queries,
                                                   int q0, int rows, int H, float* __restrict__ out) {
  pdl_trigger();
  const size_t offset = size_t(blockIdx.x) * H, stride = size_t(rows) * H;
  const AttnResRow row{n_blocks ? bank + offset : nullptr, stride, n_blocks, nullptr, cur + offset};
  const bool vec4 = (H & 3) == 0 && ((reinterpret_cast<uintptr_t>(bank) | reinterpret_cast<uintptr_t>(cur) |
                                      reinterpret_cast<uintptr_t>(queries)) & 15u) == 0;
  const int query = q0 + int(blockIdx.y);
  float* dest = out + size_t(query) * stride + offset;
  attn_res_mix_row<NQ, Lean>(row, queries + size_t(query) * H, H, vec4, dest, dest);
}

template <int NQ>
__global__ void __launch_bounds__(512) k_attn_res_mix(const float* __restrict__ bank, int n_blocks,
                                                      const float* __restrict__ cur, const float* __restrict__ queries,
                                                      int q0, int rows, int H, float* __restrict__ out) {
  attn_res_mix_block<NQ, false>(bank, n_blocks, cur, queries, q0, rows, H, out);
}

// Option attn_res_lean: four queries in two blocks an SM (k_attn_res_mix<4> takes 86 registers: one block).  Measured
// on fewer queries the same way, the one-query mix was slower at three blocks and the three-query one no faster.
__global__ void __launch_bounds__(512, 2)
    k_attn_res_mix_lean4(const float* __restrict__ bank, int n_blocks, const float* __restrict__ cur,
                         const float* __restrict__ queries, int q0, int rows, int H, float* __restrict__ out) {
  attn_res_mix_block<4, true>(bank, n_blocks, cur, queries, q0, rows, H, out);
}

template <int NQ, bool Lean>
__device__ __forceinline__ void attn_res_mix_ptrs_block(const PagedBankPtrs& bank_ptrs, int n_blocks,
                                                        const float* __restrict__ cur,
                                                        const float* __restrict__ queries, int q0, int rows, int H,
                                                        bool vec4, float* __restrict__ out) {
  pdl_trigger();
  const size_t offset = size_t(blockIdx.x) * H, stride = size_t(rows) * H;
  const AttnResRowPaged row{bank_ptrs.ptr, offset, stride, n_blocks, cur + offset};
  const int query = q0 + int(blockIdx.y);
  float* dest = out + size_t(query) * stride + offset;
  attn_res_mix_row<NQ, Lean>(row, queries + size_t(query) * H, H, vec4, dest, dest);
}

template <int NQ>
__global__ void __launch_bounds__(512)
    k_attn_res_mix_ptrs(PagedBankPtrs bank_ptrs, int n_blocks, const float* __restrict__ cur,
                        const float* __restrict__ queries, int q0, int rows, int H, bool vec4,
                        float* __restrict__ out) {
  attn_res_mix_ptrs_block<NQ, false>(bank_ptrs, n_blocks, cur, queries, q0, rows, H, vec4, out);
}

__global__ void __launch_bounds__(512, 2)
    k_attn_res_mix_ptrs_lean4(PagedBankPtrs bank_ptrs, int n_blocks, const float* __restrict__ cur,
                              const float* __restrict__ queries, int q0, int rows, int H, bool vec4,
                              float* __restrict__ out) {
  attn_res_mix_ptrs_block<4, true>(bank_ptrs, n_blocks, cur, queries, q0, rows, H, vec4, out);
}

struct PagedPtrChunk {
  const uint8_t* ptr[kPagedPtrChunkMax]{};
};

__global__ void k_write_paged_ptr_table(const uint8_t** __restrict__ dst, PagedPtrChunk chunk, int n) {
  const int i = threadIdx.x;
  if (i < n) dst[i] = chunk.ptr[i];
}

// ---- loop_ctrl_prep, loop_ctrl_apply & loop_ctrl_apply_norm --------------------------------
constexpr int kLoopNormCache = 10;

// Element i of an array in a kernel's parameters, its elements read by constant index and selected: an index known
// only at run time makes every thread copy the parameter to its stack first.
template <class T, int N>
__device__ __forceinline__ T param_at(T const (&a)[N], int i) {
  T v = a[0];
#pragma unroll
  for (int k = 1; k < N; ++k) v = i == k ? a[k] : v;
  return v;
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

// ---- attn_res_mix_planes (option attn_res_planes) ------------------------------------------------------------
// A prompt pass's mix that also writes its rows' unit-RMS planes in bf16 (eps 1e-6: loop_ctrl_prep_bf16's half of a
// row), which a looped block's controllers read.  The mix is attn_res_mix's on float4 rows (the same FMAs in the same
// order); each mixed value goes to shared memory too (NQ rows of H floats), from where every thread takes its values
// tid, tid + 512, ... as k_loop_ctrl_prep_bf16 does, so the same sum of squares in the same order, the same 1 / rms
// and the same rounded products.  A query without a plane (planes.unit[q] null) is only mixed.  H % 4 == 0,
// H <= 512 U.
template <int NQ, bool Lean, int U>
__global__ void __launch_bounds__(512, Lean ? 2 : 1)
    k_attn_res_mix_planes(const float* __restrict__ bank, int n_blocks, const float* __restrict__ cur,
                          const float* __restrict__ queries, int rows, int H, float* __restrict__ out,
                          MixPlanes planes) {
  pdl_trigger();
  extern __shared__ float4 mix_rows[];
  const int tid = threadIdx.x, r = blockIdx.x;
  const size_t offset = size_t(r) * H, stride = size_t(rows) * H;
  const AttnResRow row{n_blocks ? bank + offset : nullptr, stride, n_blocks, nullptr, cur + offset};
  const int M = n_blocks + 1;
  __shared__ float alpha[NQ][kMaxResStates];
  attn_res_weights<NQ, 1, Lean>(row, M, queries, H, true, alpha);
  float4* dest = reinterpret_cast<float4*>(out + offset);
  attn_res_mix_channels<1, 4>(row, M, H / 4, alpha, dest, dest, stride / 4, mix_rows);
  __syncthreads();  // a thread's values of the norm were mixed by other threads
  const float* sh = reinterpret_cast<const float*>(mix_rows);
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    bf16* p = planes.unit[q];
    if (!p) continue;
    p += offset;
    const float* v = sh + size_t(q) * H;
    float xv[U];
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int i = tid + u * 512;
      if (i < H) {
        xv[u] = v[i];
        ss = __fmaf_rn(xv[u], xv[u], ss);
      }
    }
    const float inv = rsqrtf(block512_sum(ss) / float(H) + 1e-6f);
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int i = tid + u * 512;
      if (i < H) p[i] = __float2bfloat16_rn(__fmul_rn(xv[u], inv));
    }
    __syncthreads();  // every warp has read block512_sum's sums before the next query's are written
  }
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
constexpr int kLoopGateThreads = 128, kLoopApplyBlock = 256, kLoopLinearBlock = 256;
inline int loop_rows(int rows) { return rows == 1 ? 1 : rows == 2 ? 2 : 4; }

// Load 8 contiguous values from a bf16 or float32 weight row at element offset (aligned 16B for bf16, 16B for f32).
__device__ __forceinline__ void load_w8(const bf16* w, int idx8, float (&out)[8]) {
  unpack8(__ldg(reinterpret_cast<const uint4*>(w) + idx8), out);
}
__device__ __forceinline__ void load_w8(const float* w, int idx8, float (&out)[8]) {
  const float4 a = __ldg(reinterpret_cast<const float4*>(w) + 2 * idx8);
  const float4 b = __ldg(reinterpret_cast<const float4*>(w) + 2 * idx8 + 1);
  out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
  out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}

// Eight contiguous values of a bf16 or float32 weight row as they lie in memory (aligned 16B), widened where they are
// summed: load_w8's values, asked for ahead of the sums that take them.
template <class W>
struct Weights8;
template <>
struct Weights8<bf16> {
  uint4 raw;
  __device__ __forceinline__ void load(const bf16* w, int idx8) {
    raw = __ldg(reinterpret_cast<const uint4*>(w) + idx8);
  }
  __device__ __forceinline__ void widen(float (&out)[8]) const { unpack8(raw, out); }
};
template <>
struct Weights8<float> {
  float4 a, b;
  __device__ __forceinline__ void load(const float* w, int idx8) {
    a = __ldg(reinterpret_cast<const float4*>(w) + 2 * idx8);
    b = __ldg(reinterpret_cast<const float4*>(w) + 2 * idx8 + 1);
  }
  __device__ __forceinline__ void widen(float (&out)[8]) const {
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
  }
};

// A controller owns a grid plane, so the choice of width is uniform across a block and made outside the dot product.
template <typename Dot>
__device__ __forceinline__ void with_weight_row(RoundWeight w, size_t offset, Dot dot) {
  if (w.b16) dot(w.b16 + offset);
  else dot(w.f32 + offset);
}

// The launch's controller c, its members picked in registers: an index into the kernel's by-value argument would have
// every thread copy the controllers to its stack first.
__device__ __forceinline__ LoopGate loop_gate_of(const LoopGates& G, int c) {
  static_assert(kLoopGates == 3);
  LoopGate g = G.g[0];
  if (c == 1) g = G.g[1];
  if (c == 2) g = G.g[2];
  return g;
}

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
  const LoopGate g = loop_gate_of(G, c);
  const bool vec8 =
      (H & 7) == 0 &&
      ((g.down.b16 ? reinterpret_cast<uintptr_t>(g.down.b16) : reinterpret_cast<uintptr_t>(g.down.f32)) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(g.cur) & 15u) == 0 && (reinterpret_cast<uintptr_t>(g.msg) & 15u) == 0;
  if (g.down.b16) loop_gate_block<NR, NO>(g, g.down.b16, vec8, H, rank, rows, raw, c);
  else loop_gate_block<NR, NO>(g, g.down.f32, vec8, H, rank, rows, raw, c);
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
  const LoopGate g = loop_gate_of(G, c);
  if (g.gain.b16) {
    if (g.forget.b16) loop_apply_block<NR>(g, g.gain.b16, g.forget.b16, H, rank, rows, raw, c);
    else loop_apply_block<NR>(g, g.gain.b16, g.forget.f32, H, rank, rows, raw, c);
  } else {
    if (g.forget.b16) loop_apply_block<NR>(g, g.gain.f32, g.forget.b16, H, rank, rows, raw, c);
    else loop_apply_block<NR>(g, g.gain.f32, g.forget.f32, H, rank, rows, raw, c);
  }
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
  const LoopGate g = loop_gate_of(G, c);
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

// A row's sum of an 8-element chunk: its eight products added in order.
__device__ __forceinline__ float linear_f32_chunk(float a, const float (&wv)[8], float4 x0, float4 x1) {
  a = __fmaf_rn(wv[0], x0.x, a); a = __fmaf_rn(wv[1], x0.y, a);
  a = __fmaf_rn(wv[2], x0.z, a); a = __fmaf_rn(wv[3], x0.w, a);
  a = __fmaf_rn(wv[4], x1.x, a); a = __fmaf_rn(wv[5], x1.y, a);
  a = __fmaf_rn(wv[6], x1.z, a); a = __fmaf_rn(wv[7], x1.w, a);
  return a;
}

// 8-element chunks of K: K % 8 == 0, x's rows and the weights aligned to 16 bytes.
template <typename Weight>
__device__ __forceinline__ bool linear_f32_vec8(const float* x, int ldx, const Weight* W, int K) {
  return (K & 7) == 0 && (ldx & 3) == 0 && (reinterpret_cast<uintptr_t>(W) & 15u) == 0 &&
         (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
}

// A warp: one output n for NR rows, a lane's chunks lane, lane + 32, ... in order, then the warp's tree; vectorized
// 8-element chunks when K % 8 == 0 and aligned (identical order for bf16/f32), else single values.  Ahead
// (k_router_f32, a programmatic dependent): with 8-element chunks a lane asks for the weights of kRouterAhead of its
// chunks at once, before the wait for the rows, and for the rows' chunks two ahead of the sums that take them; the
// same sums in the same order (gemm_router counts on it).  The router takes K8, vec8 and w before its wait,
// k_linear_f32 after its early exit, each where it first needs them.  The kernel reads lane and n from its thread
// index, whose range its launch bounds give it (read here, the index would have any block's range).
constexpr int kRouterAhead = 10;  // a lane's chunks of K = 2304 (9) and 2560 (10): Inkling-2-Mini's, Qwen4Exp's
static_assert(kRouterAhead % 2 == 0, "a lane's chunks take the rows' two slots in turn, past kRouterAhead too");
template <int NR, typename Weight, bool Ahead>
__device__ __forceinline__ void linear_f32_warp(const float* x, int ldx, const Weight* __restrict__ W, int N, int K,
                                                float* y, int ldy, int rows, int accumulate, int lane, int n) {
  const int r0 = blockIdx.y * NR;
  int K8;
  bool vec8;
  const Weight* w;
  Weights8<Weight> wq[kRouterAhead];
  if constexpr (Ahead) {
    K8 = K >> 3;
    vec8 = linear_f32_vec8(x, ldx, W, K);
    w = W + size_t(n < N ? n : 0) * K;
    if (vec8 && n < N) {
#pragma unroll
      for (int c = 0; c < kRouterAhead; ++c)
        if (lane + 32 * c < K8) wq[c].load(w, lane + 32 * c);
    }
    pdl_wait();  // x: the kernel before
  }
  if (n >= N) return;
  if constexpr (!Ahead) w = W + size_t(n) * K;
  const float* xr[NR];
  float acc[NR];
#pragma unroll
  for (int j = 0; j < NR; ++j) {
    xr[j] = x + size_t(min(r0 + j, rows - 1)) * ldx;
    acc[j] = 0.f;
  }
  if constexpr (!Ahead) vec8 = linear_f32_vec8(x, ldx, W, K);
  if (vec8) {
    if constexpr (!Ahead) {
      K8 = K >> 3;
      for (int k = lane; k < K8; k += 32) {
        float wv[8];
        load_w8(w, k, wv);
#pragma unroll
        for (int j = 0; j < NR; ++j) {
          const float4 x0 = reinterpret_cast<const float4*>(xr[j])[2 * k];
          const float4 x1 = reinterpret_cast<const float4*>(xr[j])[2 * k + 1];
          acc[j] = linear_f32_chunk(acc[j], wv, x0, x1);
        }
      }
    } else {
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
    if (lane == 0 && r0 + j < rows) {
      float* out = y + (size_t(r0) + j) * ldy + n;
      *out = accumulate ? *out + v : v;
    }
  }
}

// A sparse MoE's router as rounds run it (router_f32): linear_f32_warp's weights ahead, k_linear_f32's sums.
template <int NR, typename Weight>
__global__ void __launch_bounds__(kLoopLinearBlock)
    k_router_f32(const float* x, int ldx, const Weight* __restrict__ W, int N, int K, float* y, int ldy, int rows) {
  pdl_trigger();
  linear_f32_warp<NR, Weight, true>(x, ldx, W, N, K, y, ldy, rows, 0, threadIdx.x & 31,
                                    blockIdx.x * (kLoopLinearBlock / 32) + (threadIdx.x >> 5));
}

// linear_f32's kernel for more than 128 outputs: linear_f32_warp, an ordinary launch.
template <int NR, typename Weight>
__global__ void __launch_bounds__(kLoopLinearBlock)
    k_linear_f32(const float* x, int ldx, const Weight* __restrict__ W, int N, int K, float* y, int ldy, int rows,
                 int accumulate) {
  pdl_trigger();
  linear_f32_warp<NR, Weight, false>(x, ldx, W, N, K, y, ldy, rows, accumulate, threadIdx.x & 31,
                                     blockIdx.x * (kLoopLinearBlock / 32) + (threadIdx.x >> 5));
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
  const Weight* w = W + size_t(min(n, N - 1)) * K;
  const float* xr[NR];
  float acc[NR];
#pragma unroll
  for (int j = 0; j < NR; ++j) {
    xr[j] = x + size_t(min(r0 + j, rows - 1)) * ldx;
    acc[j] = 0.f;
  }
  const bool vec8 =
      (K & 7) == 0 && (ldx & 3) == 0 && (reinterpret_cast<uintptr_t>(W) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
  if (n < N) {
    if (vec8) {
      const int K8 = K >> 3;
      for (int k = part * 32 + lane; k < K8; k += 32 * S) {
        float wv[8];
        load_w8(w, k, wv);
#pragma unroll
        for (int j = 0; j < NR; ++j) {
          const float4 x0 = reinterpret_cast<const float4*>(xr[j])[2 * k];
          const float4 x1 = reinterpret_cast<const float4*>(xr[j])[2 * k + 1];
          float a = acc[j];
          a = __fmaf_rn(wv[0], x0.x, a); a = __fmaf_rn(wv[1], x0.y, a);
          a = __fmaf_rn(wv[2], x0.z, a); a = __fmaf_rn(wv[3], x0.w, a);
          a = __fmaf_rn(wv[4], x1.x, a); a = __fmaf_rn(wv[5], x1.y, a);
          a = __fmaf_rn(wv[6], x1.z, a); a = __fmaf_rn(wv[7], x1.w, a);
          acc[j] = a;
        }
      }
    } else {
      for (int k = part * 32 + lane; k < K; k += 32 * S) {
        const float wk = in_value(w + k);
#pragma unroll
        for (int j = 0; j < NR; ++j) acc[j] = __fmaf_rn(wk, xr[j][k], acc[j]);
      }
    }
  }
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

// ---- shortconv_pass & shortconv_fold ------------------------------------------------------
constexpr int kMaxShortConv = 64;

// The standalone convolution stores this float before a residual add. Preserve that rounding in fused paths.
__device__ __forceinline__ float shortconv_output(float x, float taps, float inv_scale) {
  return __fmul_rn(x + taps, inv_scale);
}

// k_shortconv_pass's block: channel c of the rows of tile `tile` (tile_rows rows a tile), the code of
// k_shortconv_pass and of k_shortconv_pass_seqs for its sequence (the same in both kernels).
__device__ __forceinline__ void shortconv_pass_block(const float* __restrict__ x, int ldx, const float* __restrict__ w,
                                                     const float* __restrict__ dyn, float* __restrict__ win,
                                                     size_t win_stride, int in_sel, int next_sel, int skip,
                                                     float* __restrict__ replay, size_t replay_stride, int replay_sel,
                                                     int ch_off, int ch_total, int C, int conv, int n_heads,
                                                     const DevParams* P, int rows, int tile_rows,
                                                     float* __restrict__ out, int ldo, int accumulate,
                                                     const float* __restrict__ res_src, int c, int tile) {
  pdl_trigger();
  const bool skip_state = (skip == kSkipIfStopped && P->stopped) || (skip == kSkipIfNoop && P->noop);
  if (c >= C) return;
  const int hist = conv - 1;
  const int r0 = tile * tile_rows;
  const int r1 = min(rows, r0 + tile_rows);
  const float inv_scale = rsqrtf(float((dyn ? 2 : 1) * conv + 1));
  const int head_idx = dyn ? (c / (C / n_heads)) : 0;

  float wc[kMaxShortConv];
  const float* wrow = w + size_t(c) * conv;
  for (int k = 0; k < conv; ++k) wc[k] = wrow[k];

  float old_h[kMaxShortConv];
  if (tile == 0) {
    const float* win_in = win + size_t(slot_of(P, in_sel)) * win_stride;
    for (int k = 0; k < hist; ++k) old_h[k] = win_in[size_t(k) * ch_total + ch_off + c];
  }

  float* rep_base = replay ? (replay + size_t(replay_slot_of(P, replay_sel)) * replay_stride) : nullptr;
  for (int r = r0; r < r1; ++r) {
    const float xr = x[size_t(r) * ldx + c];
    if (!skip_state && rep_base) rep_base[size_t(r) * ch_total + ch_off + c] = xr;
    float acc = 0.f;
    for (int k = 0; k < hist; ++k) {
      const int t = r - hist + k;
      const float hv = t < 0 ? old_h[hist + t] : x[size_t(t) * ldx + c];
      acc = __fmaf_rn(hv, wc[k], acc);
    }
    acc = __fmaf_rn(xr, wc[hist], acc);
    if (dyn) {
      const float* dh = dyn + (size_t(r) * n_heads + head_idx) * conv;
      acc = __fmaf_rn(xr, dh[0], acc);
      for (int lag = 1; lag < conv; ++lag) {
        const int t = r - lag;
        const float hv = t < 0 ? old_h[hist + t] : x[size_t(t) * ldx + c];
        acc = __fmaf_rn(hv, dh[lag], acc);
      }
    }
    const float y = shortconv_output(xr, acc, inv_scale);
    float* dst = out + size_t(r) * ldo + c;
    const float base = res_src ? res_src[size_t(r) * ldo + c] : *dst;
    *dst = accumulate ? (base + y) : y;
  }

  // Only tile 0 reads win_in (tile_rows >= hist), so writing win_out after computing its tile is race-free
  // even when next_sel == in_sel (prefill in-place update).
  if (!skip_state && next_sel >= 0 && tile == 0) {
    float* win_out = win + size_t(slot_of(P, next_sel)) * win_stride;
    for (int k = 0; k < hist; ++k) {
      const int src_r = rows - hist + k;
      const float v = src_r < 0 ? old_h[hist + src_r] : x[size_t(src_r) * ldx + c];
      win_out[size_t(k) * ch_total + ch_off + c] = v;
    }
  }
}

__global__ void k_shortconv_pass(const float* __restrict__ x, int ldx, const float* __restrict__ w,
                                 const float* __restrict__ dyn, float* __restrict__ win, size_t win_stride, int in_sel,
                                 int next_sel, int skip, float* __restrict__ replay, size_t replay_stride,
                                 int replay_sel, int ch_off, int ch_total, int C, int conv, int n_heads,
                                 const DevParams* P, int rows, int tile_rows, float* __restrict__ out, int ldo,
                                 int accumulate, const float* __restrict__ res_src) {
  shortconv_pass_block(x, ldx, w, dyn, win, win_stride, in_sel, next_sel, skip, replay, replay_stride, replay_sel,
                       ch_off, ch_total, C, conv, n_heads, P, rows, tile_rows, out, ldo, accumulate, res_src,
                       int(blockIdx.x * blockDim.x + threadIdx.x), int(blockIdx.y));
}

// shortconv_pass_seqs: grid (C / 256, the launch's rows).  The blocks of a sequence's first row are k_shortconv_pass's
// of the sequence's own launch (a round's rows: one tile): its rows of x, dyn, out and res_src from its first, its
// window and replay, its next_sel and skip, its parameters.  The other rows' blocks do nothing.
__global__ void k_shortconv_pass_seqs(const RelSeq* seqs, const float* __restrict__ x, int ldx,
                                      const float* __restrict__ w, const float* __restrict__ dyn, size_t win_stride,
                                      int in_sel, size_t replay_stride, int replay_sel, int ch_off, int ch_total, int C,
                                      int conv, int n_heads, int tile_rows, float* __restrict__ out, int ldo,
                                      int accumulate, const float* __restrict__ res_src) {
  const RelSeq s = seqs[blockIdx.y];
  if (s.rows <= 0 || s.first != int(blockIdx.y)) {
    pdl_trigger();
    return;
  }
  const size_t first = size_t(s.first);
  shortconv_pass_block(x + first * ldx, ldx, w, dyn ? dyn + first * n_heads * conv : nullptr, s.win, win_stride, in_sel,
                       s.next_sel, s.skip, s.replay, replay_stride, replay_sel, ch_off, ch_total, C, conv, n_heads, s.P,
                       s.rows, tile_rows, out + first * ldo, ldo, accumulate,
                       res_src ? res_src + first * ldo : nullptr, int(blockIdx.x * blockDim.x + threadIdx.x), 0);
}

// Prefill conv==4 ShortConv: 4 channels per thread with float4 loads/stores and a 3-row sliding register window
// (1 load of x per row instead of 4), preserving k_shortconv_pass's exact FMA order and race-free win_out update.
__global__ void k_shortconv_pass_conv4_vec4(const float* __restrict__ x, int ldx4, const float* __restrict__ w,
                                            const float* __restrict__ dyn, float* __restrict__ win, size_t win_stride4,
                                            int in_sel, int next_sel, int skip, float* __restrict__ replay,
                                            size_t replay_stride4, int replay_sel, int ch_off4, int ch_total4, int C4,
                                            int n_heads, int head_dim4, const DevParams* P, int rows, int tile_rows,
                                            float* __restrict__ out, int ldo4, int accumulate,
                                            const float* __restrict__ res_src) {
  pdl_trigger();
  const bool skip_state = (skip == kSkipIfStopped && P->stopped) || (skip == kSkipIfNoop && P->noop);
  const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (c4 >= C4) return;
  const int r0 = blockIdx.y * tile_rows;
  const int r1 = min(rows, r0 + tile_rows);
  const float inv_scale = rsqrtf(float((dyn ? 8 : 4) + 1));
  const int head_idx = dyn ? (c4 / head_dim4) : 0;

  const float4* w4 = reinterpret_cast<const float4*>(w) + size_t(c4) * 4;
  const float4 wt0 = w4[0], wt1 = w4[1], wt2 = w4[2], wt3 = w4[3];
  const float4 wc0 = make_float4(wt0.x, wt1.x, wt2.x, wt3.x);
  const float4 wc1 = make_float4(wt0.y, wt1.y, wt2.y, wt3.y);
  const float4 wc2 = make_float4(wt0.z, wt1.z, wt2.z, wt3.z);
  const float4 wc3 = make_float4(wt0.w, wt1.w, wt2.w, wt3.w);

  const float4* x4 = reinterpret_cast<const float4*>(x);
  float4* out4 = reinterpret_cast<float4*>(out);
  const float4* res4 = reinterpret_cast<const float4*>(res_src);
  float4* rep4 = replay ? (reinterpret_cast<float4*>(replay) + size_t(replay_slot_of(P, replay_sel)) * replay_stride4)
                        : nullptr;

  float4 h0, h1, h2;
  if (blockIdx.y == 0) {
    const float4* win_in = reinterpret_cast<const float4*>(win) + size_t(slot_of(P, in_sel)) * win_stride4 + ch_off4;
    h0 = win_in[size_t(0) * ch_total4 + c4];
    h1 = win_in[size_t(1) * ch_total4 + c4];
    h2 = win_in[size_t(2) * ch_total4 + c4];
  } else {
    h0 = x4[size_t(r0 - 3) * ldx4 + c4];
    h1 = x4[size_t(r0 - 2) * ldx4 + c4];
    h2 = x4[size_t(r0 - 1) * ldx4 + c4];
  }

  for (int r = r0; r < r1; ++r) {
    const float4 xr = x4[size_t(r) * ldx4 + c4];
    if (!skip_state && rep4) rep4[size_t(r) * ch_total4 + ch_off4 + c4] = xr;
    float ax = __fmaf_rn(h0.x, wc0.x, 0.f);
    float ay = __fmaf_rn(h0.y, wc0.y, 0.f);
    float az = __fmaf_rn(h0.z, wc0.z, 0.f);
    float aw = __fmaf_rn(h0.w, wc0.w, 0.f);
    ax = __fmaf_rn(h1.x, wc1.x, ax); ay = __fmaf_rn(h1.y, wc1.y, ay);
    az = __fmaf_rn(h1.z, wc1.z, az); aw = __fmaf_rn(h1.w, wc1.w, aw);
    ax = __fmaf_rn(h2.x, wc2.x, ax); ay = __fmaf_rn(h2.y, wc2.y, ay);
    az = __fmaf_rn(h2.z, wc2.z, az); aw = __fmaf_rn(h2.w, wc2.w, aw);
    ax = __fmaf_rn(xr.x, wc3.x, ax); ay = __fmaf_rn(xr.y, wc3.y, ay);
    az = __fmaf_rn(xr.z, wc3.z, az); aw = __fmaf_rn(xr.w, wc3.w, aw);
    if (dyn) {
      const float4 dh = reinterpret_cast<const float4*>(dyn)[size_t(r) * n_heads + head_idx];
      ax = __fmaf_rn(xr.x, dh.x, ax); ay = __fmaf_rn(xr.y, dh.x, ay);
      az = __fmaf_rn(xr.z, dh.x, az); aw = __fmaf_rn(xr.w, dh.x, aw);
      ax = __fmaf_rn(h2.x, dh.y, ax); ay = __fmaf_rn(h2.y, dh.y, ay);
      az = __fmaf_rn(h2.z, dh.y, az); aw = __fmaf_rn(h2.w, dh.y, aw);
      ax = __fmaf_rn(h1.x, dh.z, ax); ay = __fmaf_rn(h1.y, dh.z, ay);
      az = __fmaf_rn(h1.z, dh.z, az); aw = __fmaf_rn(h1.w, dh.z, aw);
      ax = __fmaf_rn(h0.x, dh.w, ax); ay = __fmaf_rn(h0.y, dh.w, ay);
      az = __fmaf_rn(h0.z, dh.w, az); aw = __fmaf_rn(h0.w, dh.w, aw);
    }
    const float yx = shortconv_output(xr.x, ax, inv_scale);
    const float yy = shortconv_output(xr.y, ay, inv_scale);
    const float yz = shortconv_output(xr.z, az, inv_scale);
    const float yw = shortconv_output(xr.w, aw, inv_scale);
    const size_t dst_at = size_t(r) * ldo4 + c4;
    if (accumulate) {
      const float4 b = res4 ? res4[dst_at] : out4[dst_at];
      out4[dst_at] = make_float4(b.x + yx, b.y + yy, b.z + yz, b.w + yw);
    } else {
      out4[dst_at] = make_float4(yx, yy, yz, yw);
    }
    h0 = h1;
    h1 = h2;
    h2 = xr;
  }

  if (!skip_state && next_sel >= 0 && blockIdx.y == 0) {
    float4* win_out = reinterpret_cast<float4*>(win) + size_t(slot_of(P, next_sel)) * win_stride4 + ch_off4;
    win_out[size_t(0) * ch_total4 + c4] = x4[size_t(rows - 3) * ldx4 + c4];
    win_out[size_t(1) * ch_total4 + c4] = x4[size_t(rows - 2) * ldx4 + c4];
    win_out[size_t(2) * ch_total4 + c4] = x4[size_t(rows - 1) * ldx4 + c4];
  }
}

// put_q8 for a warp's groups grp0 + 16 u (u < U; in[u]: the row holds the group, v[u] its lane's value): each
// group's steps as put_q8 takes them, the groups side by side, so that one group's shuffles do not wait for the
// one before it.  The rounding and the stores are put_q8's (device.cuh) step for step: the two change together.
template <bool CONTIGUOUS, int U>
__device__ __forceinline__ void put_q8_groups(const Out& o, int row, int grp0, const float (&v)[U],
                                              const bool (&in)[U]) {
  const int lane = threadIdx.x & 31;
  float m[U], dg[U];
  int p[U], s16[U];
#pragma unroll
  for (int u = 0; u < U; ++u) m[u] = fabsf(v[u]);
#pragma unroll
  for (int s = 16; s; s >>= 1) {
#pragma unroll
    for (int u = 0; u < U; ++u) m[u] = fmaxf(m[u], __shfl_xor_sync(0xffffffffu, m[u], s));
  }
#pragma unroll
  for (int u = 0; u < U; ++u) {
    dg[u] = m[u] / 127.f;
    p[u] = q8_of(v[u], dg[u]);
    s16[u] = p[u];
  }
  if (!o.q8_sums) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (in[u]) {
        const int grp = grp0 + 16 * u;
        o.q8[size_t(row) * o.q8_k + 32 * grp + lane] = int8_t(p[u]);
        if (!lane) o.q8_d[size_t(row) * (o.q8_k / 32) + grp] = dg[u];
      }
    }
    return;
  }
#pragma unroll
  for (int s = 8; s; s >>= 1) {
#pragma unroll
    for (int u = 0; u < U; ++u) s16[u] += __shfl_xor_sync(0xffffffffu, s16[u], s);
  }
#pragma unroll
  for (int u = 0; u < U; ++u)
    if (in[u]) q8_store<CONTIGUOUS>(o, row, grp0 + 16 * u, lane, p[u], dg[u], s16[u], !(lane & 15), !lane);
}

// ---- shortconv_res_mix_norm ---------------------------------------------------------------
// Fused sublayer boundary for rounds (a round's rows, H <= 5120, n_blocks + res_push + 1 <= kMaxResStates):
//   shortconv_pass(post_raw) + residual(+res_push to bank) + attn_res_mix + optional rmsnorm
//   (F32/MoeQ8/AttnQ8Split/AttnQ8).
// One block a row: the H-float shared row forwards the rounded residual to AttnRes.
// CL > 1: the row over a cluster of CL blocks (RowSpan), each thread the one-block row's thread tid, the residual
// read back from x_dst; the host picks it for float4 rows only, so every sum is the one-block row's.  What one
// block's threads compute for all (a state's dot products, the row sum's warp sums) they write to every block's
// shared memory before the barrier the others wait at: no block reads another's memory, and none waits for the
// others at its end.
// A norm takes the first query's mix in the threads that mixed it (attn_res_mix_own), and its row's 8-bit groups
// side by side (put_q8_groups).
// The row's work, the code of k_shortconv_res_mix_norm and of k_shortconv_res_mix_norm_seqs for its sequence (the
// same in both kernels).  Row r of the launch's `all` rows is row r - first of its sequence's seq_rows: the launch's
// row and row count address the row buffers (post_raw, x_src, x_dst, mix_out, the norm's outputs), the bank's blocks
// and mix_out's queries (all rows apart); the row within the sequence and the sequence's row count its ShortConv
// (the history before its first row from the window, the replay row, the next window after its last row), with the
// sequence's parameters P and the window, replay, next_sel and skip sc holds.
template <SublayerNorm NORM, int NQ, int U, int CL = 1>
__device__ __forceinline__ void
    shortconv_res_mix_norm_row(SublayerPostConv sc, const float* __restrict__ x_src, float* __restrict__ x_dst,
                             float* __restrict__ bank, int n_blocks, const float* __restrict__ queries,
                             float* __restrict__ mix_out, const float* __restrict__ norm_w, float norm_offset,
                             float norm_eps, Out norm_o, int ldy, const DevParams* P, int r, int first, int seq_rows,
                             int all, int H) {
  pdl_trigger();
  const int tid = RowSpan<CL>::tid();
  const int j = r - first;
  const int warp = tid >> 5;
  extern __shared__ float4 sublayer_row[];
  float* shared_row = reinterpret_cast<float*>(sublayer_row);
  const int hist = sc.conv - 1;
  const float inv_scale = rsqrtf(float(sc.conv + 1));
  const bool skip_sc = (sc.skip == kSkipIfStopped && P->stopped) || (sc.skip == kSkipIfNoop && P->noop);
  const float* __restrict__ post_raw = sc.post_raw;
  const float* __restrict__ conv_w = sc.conv_w;
  const float* __restrict__ win_in = sc.win + size_t(slot_of(P, sc.in_sel)) * sc.win_stride;
  float* __restrict__ win_out = (!skip_sc && sc.next_sel >= 0 && j == 0)
                                    ? (sc.win + size_t(slot_of(P, sc.next_sel)) * sc.win_stride)
                                    : nullptr;
  float* __restrict__ rep_base =
      (!skip_sc && sc.replay) ? (sc.replay + size_t(replay_slot_of(P, sc.replay_sel)) * sc.replay_stride) : nullptr;
  const int ch_off = sc.ch_off, ch_total = sc.ch_total, conv = sc.conv;
  const bool push = sc.res_push;
  const float* __restrict__ seq_raw = post_raw + size_t(first) * H;  // the sequence's rows of post_raw

  // conv 4 (Inkling-2's): a thread's channels' loads all go out before any of their sums, one memory latency for
  // all of them where the loop below waits for each channel's in turn; the same products in the same order.
  constexpr int kConvAhead = 5;
  const bool conv4_ahead = conv == 4 && H <= 512 * kConvAhead;
  if (conv4_ahead) {
    float xr[kConvAhead], hv[kConvAhead][3], wv[kConvAhead][4], xs[kConvAhead];
#pragma unroll
    for (int u = 0; u < kConvAhead; ++u) {
      const int c = tid + u * 512;
      if (c < H) {
        xr[u] = post_raw[size_t(r) * H + c];
        xs[u] = x_src[size_t(r) * H + c];
#pragma unroll
        for (int k = 0; k < 4; ++k) wv[u][k] = __ldg(conv_w + size_t(c) * 4 + k);
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const int t = j - 3 + k;
          hv[u][k] = t < 0 ? win_in[size_t(3 + t) * ch_total + ch_off + c] : seq_raw[size_t(t) * H + c];
        }
      }
    }
#pragma unroll
    for (int u = 0; u < kConvAhead; ++u) {
      const int c = tid + u * 512;
      if (c < H) {
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 3; ++k) acc = __fmaf_rn(hv[u][k], wv[u][k], acc);
        acc = __fmaf_rn(xr[u], wv[u][3], acc);
        const float y = shortconv_output(xr[u], acc, inv_scale);
        const float xnew = push ? y : (xs[u] + y);
        if (push) bank[(size_t(n_blocks) * all + r) * H + c] = xs[u];
        x_dst[size_t(r) * H + c] = xnew;
        if constexpr (CL == 1) shared_row[c] = xnew;
        if (rep_base) rep_base[size_t(j) * ch_total + ch_off + c] = xr[u];
        if (win_out) {
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            const int src_r = seq_rows - 3 + k;
            win_out[size_t(k) * ch_total + ch_off + c] =
                src_r < 0 ? win_in[size_t(3 + src_r) * ch_total + ch_off + c] : seq_raw[size_t(src_r) * H + c];
          }
        }
      }
    }
  }
  for (int c = conv4_ahead ? H : tid; c < H; c += 512) {
    const float* wrow = conv_w + size_t(c) * conv;
    const float xr = post_raw[size_t(r) * H + c];
    float acc = 0.f;
    if (conv == 4) {
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int t = j - 3 + k;
        const float hv = t < 0 ? win_in[size_t(3 + t) * ch_total + ch_off + c] : seq_raw[size_t(t) * H + c];
        acc = __fmaf_rn(hv, __ldg(wrow + k), acc);
      }
      acc = __fmaf_rn(xr, __ldg(wrow + 3), acc);
    } else {
      for (int k = 0; k < hist; ++k) {
        const int t = j - hist + k;
        const float hv = t < 0 ? win_in[size_t(hist + t) * ch_total + ch_off + c] : seq_raw[size_t(t) * H + c];
        acc = __fmaf_rn(hv, __ldg(wrow + k), acc);
      }
      acc = __fmaf_rn(xr, __ldg(wrow + hist), acc);
    }
    const float y = shortconv_output(xr, acc, inv_scale);
    const float xs = x_src[size_t(r) * H + c];
    const float xnew = push ? y : (xs + y);
    if (push) bank[(size_t(n_blocks) * all + r) * H + c] = xs;
    x_dst[size_t(r) * H + c] = xnew;
    if constexpr (CL == 1) shared_row[c] = xnew;
    if (rep_base) rep_base[size_t(j) * ch_total + ch_off + c] = xr;
    if (win_out) {
      for (int k = 0; k < hist; ++k) {
        const int src_r = seq_rows - hist + k;
        win_out[size_t(k) * ch_total + ch_off + c] =
            src_r < 0 ? win_in[size_t(hist + src_r) * ch_total + ch_off + c] : seq_raw[size_t(src_r) * H + c];
      }
    }
  }
  RowSpan<CL>::sync();  // the state warp reads channels produced by other warps

  const size_t offset = size_t(r) * H;
  const AttnResRow row{n_blocks ? bank + offset : nullptr, size_t(all) * H, n_blocks,
                       push ? x_src + offset : nullptr, CL == 1 ? shared_row : x_dst + offset};
  const bool vec4 = (H & 3) == 0 && ((reinterpret_cast<uintptr_t>(bank) | reinterpret_cast<uintptr_t>(x_src) |
                                      reinterpret_cast<uintptr_t>(queries)) &
                                     15u) == 0;
  float* dest = mix_out ? mix_out + offset : nullptr;
  const int M = n_blocks + int(push) + 1;
  __shared__ float alpha[NQ][kMaxResStates];
  attn_res_weights<NQ, CL, false, true>(row, M, queries, H, vec4, alpha);

  if constexpr (NORM == SublayerNorm::None) {
    // up to 8 states' loads at once: a bank of Inkling-2's depth in one memory round trip
    if (vec4 && (reinterpret_cast<uintptr_t>(dest) & 15u) == 0)
      attn_res_mix_channels<CL, 8>(row, M, H / 4, alpha, reinterpret_cast<float4*>(dest),
                                   reinterpret_cast<float4*>(dest), row.stride / 4);
    else
      attn_res_mix_channels<CL, 8>(row, M, H, alpha, dest, dest, row.stride);
  } else {
    float weight[U], mix0[U];
    bool in[U];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int c = tid + u * 512;
      in[u] = c < H;
      weight[u] = in[u] ? __ldg(norm_w + c) : 0.f;
    }
    // The mix in rmsnorm's tid + 512 * u ownership, so block512_sum and the Q8 groups see exactly the generic
    // kernel's inputs.
    attn_res_mix_own<NQ, U, CL>(row, M, H, alpha, mix0, dest);
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < U; ++u)
      if (in[u]) ss = __fmaf_rn(mix0[u], mix0[u], ss);
    const float inv_rms = rsqrtf(row512_sum<CL>(ss) / float(H) + norm_eps);
    if constexpr (NORM == SublayerNorm::F32) {
#pragma unroll
      for (int u = 0; u < U; ++u)
        if (in[u]) norm_o.y[size_t(r) * ldy + tid + u * 512] = (mix0[u] * inv_rms) * (norm_offset + weight[u]);
    } else {
      float v[U];
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int c = tid + u * 512;
        const float unit = mix0[u] * inv_rms;
        const float gain = norm_offset + weight[u];
        if constexpr (NORM == SublayerNorm::MoeQ8) {
          v[u] = in[u] ? unit * gain : 0.f;
          if (in[u]) norm_o.y[size_t(r) * ldy + c] = v[u];
        } else {
          v[u] = in[u] ? __fmul_rn(unit, gain) : 0.f;
          if constexpr (NORM == SublayerNorm::AttnQ8Split) {
            const size_t at = size_t(r) * H + c;
            if (in[u]) put(norm_o, at, at, v[u]);
          }
        }
      }
      put_q8_groups<NORM == SublayerNorm::MoeQ8, U>(norm_o, r, warp, v, in);
    }
  }
}

template <SublayerNorm NORM, int NQ, int U, int CL = 1>
__global__ void __launch_bounds__(512 / CL)
    k_shortconv_res_mix_norm(SublayerPostConv sc, const float* __restrict__ x_src, float* __restrict__ x_dst,
                             float* __restrict__ bank, int n_blocks, const float* __restrict__ queries,
                             float* __restrict__ mix_out, const float* __restrict__ norm_w, float norm_offset,
                             float norm_eps, Out norm_o, int ldy, const DevParams* P, int rows, int H) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 900
  if constexpr (CL > 1) {
    __trap();  // The host selects only CL=1 for this image.
  } else
#endif
  {
    shortconv_res_mix_norm_row<NORM, NQ, U, CL>(sc, x_src, x_dst, bank, n_blocks, queries, mix_out, norm_w,
                                                norm_offset, norm_eps, norm_o, ldy, P, RowSpan<CL>::row(), 0, rows,
                                                rows, H);
  }
}

// shortconv_res_mix_norm_seqs: k_shortconv_res_mix_norm's grid over the launch's rows.  A row's blocks read its
// sequence in the table (entry r: the RelSeq of row r's sequence) and do k_shortconv_res_mix_norm's work for that row
// in a launch of the sequence's own: its window, replay, next_sel, skip and parameters, the row's index among the
// sequence's rows.  The blocks of a row of no sequence do nothing.
template <SublayerNorm NORM, int NQ, int U, int CL = 1>
__global__ void __launch_bounds__(512 / CL)
    k_shortconv_res_mix_norm_seqs(const RelSeq* seqs, SublayerPostConv sc, const float* __restrict__ x_src,
                                  float* __restrict__ x_dst, float* __restrict__ bank, int n_blocks,
                                  const float* __restrict__ queries, float* __restrict__ mix_out,
                                  const float* __restrict__ norm_w, float norm_offset, float norm_eps, Out norm_o,
                                  int ldy, int rows, int H) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 900
  if constexpr (CL > 1) {
    __trap();  // The host selects only CL=1 for this image.
  } else
#endif
  {
    const int r = RowSpan<CL>::row();
    const RelSeq* e = seqs + r;
    const int seq_rows = e->rows;
    if (seq_rows <= 0) {
      pdl_trigger();
      return;
    }
    sc.win = e->win;
    sc.replay = e->replay;
    sc.next_sel = e->next_sel;
    sc.skip = e->skip;
    shortconv_res_mix_norm_row<NORM, NQ, U, CL>(sc, x_src, x_dst, bank, n_blocks, queries, mix_out, norm_w,
                                                norm_offset, norm_eps, norm_o, ldy, e->P, r, e->first, seq_rows, rows,
                                                H);
  }
}

// A norm mode, query count and unroll's kernels: for one sequence and for the rows of several (seqs), each a block a
// row and, where the device takes this cluster size for it, a cluster a row.
struct SublayerVariant {
  using Kernel = decltype(&k_shortconv_res_mix_norm<SublayerNorm::None, 1, 1, 1>);
  using SeqsKernel = decltype(&k_shortconv_res_mix_norm_seqs<SublayerNorm::None, 1, 1, 1>);
  SublayerNorm norm;
  int queries, unroll, cluster;
  Kernel single, clustered;
  int seqs_cluster;
  SeqsKernel seqs, seqs_clustered;
};

// Whether the device runs `kernel` over a cluster of `requested` blocks (a clustered row takes no shared row).
template <class Kernel>
bool sublayer_cluster_fits(Kernel kernel, int requested) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(requested);
  cfg.blockDim = dim3(512 / requested);
  int limit = 0;
  if (cudaOccupancyMaxPotentialClusterSize(&limit, kernel, &cfg) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return limit >= requested;
}

template <SublayerNorm N, int Q, int U>
SublayerVariant sublayer_variant(int requested) {
  SublayerVariant v{N, Q, U, 1, k_shortconv_res_mix_norm<N, Q, U, 1>, nullptr,
                    1, k_shortconv_res_mix_norm_seqs<N, Q, U, 1>, nullptr};
  if (requested != 4 && requested != 8) return v;
  auto kernel = requested == 4 ? k_shortconv_res_mix_norm<N, Q, U, 4> : k_shortconv_res_mix_norm<N, Q, U, 8>;
  if (sublayer_cluster_fits(kernel, requested)) {
    v.cluster = requested;
    v.clustered = kernel;
  }
  auto seqs = requested == 4 ? k_shortconv_res_mix_norm_seqs<N, Q, U, 4> : k_shortconv_res_mix_norm_seqs<N, Q, U, 8>;
  if (sublayer_cluster_fits(seqs, requested)) {
    v.seqs_cluster = requested;
    v.seqs_clustered = seqs;
  }
  return v;
}

using SublayerVariants = std::array<SublayerVariant, 16>;

SublayerVariants make_sublayer_variants(int cl) {
  using N = SublayerNorm;
  return {sublayer_variant<N::None, 1, 1>(cl), sublayer_variant<N::None, 2, 1>(cl),
          sublayer_variant<N::None, 3, 1>(cl), sublayer_variant<N::None, 4, 1>(cl),
          sublayer_variant<N::F32, 1, 5>(cl), sublayer_variant<N::F32, 1, 10>(cl),
          sublayer_variant<N::MoeQ8, 1, 5>(cl), sublayer_variant<N::MoeQ8, 1, 10>(cl),
          sublayer_variant<N::AttnQ8, 1, 5>(cl), sublayer_variant<N::AttnQ8, 1, 10>(cl),
          sublayer_variant<N::AttnQ8, 3, 5>(cl), sublayer_variant<N::AttnQ8, 3, 10>(cl),
          sublayer_variant<N::AttnQ8Split, 1, 5>(cl), sublayer_variant<N::AttnQ8Split, 1, 10>(cl),
          sublayer_variant<N::AttnQ8Split, 3, 5>(cl), sublayer_variant<N::AttnQ8Split, 3, 10>(cl)};
}

// The variants for a requested cluster size (KernelOptions::sc_cluster: 4 or 8, else one block), each size's
// feasibility on this device asked once for the process: the device stays, the models' options may differ.
const SublayerVariants& sublayer_variants(int requested) {
  const int cl = sm90_or_newer() && (requested == 4 || requested == 8) ? requested : 1;
  if (cl == 8) {
    static const SublayerVariants eight = make_sublayer_variants(8);
    return eight;
  }
  if (cl == 4) {
    static const SublayerVariants four = make_sublayer_variants(4);
    return four;
  }
  static const SublayerVariants one = make_sublayer_variants(1);
  return one;
}

// The kernels of a norm mode and query count on rows of H values for a requested cluster size (null: none).
const SublayerVariant* sublayer_variant_of(SublayerNorm norm_mode, int n_queries, int H, int requested) {
  const int unroll = norm_mode == SublayerNorm::None ? 1 : H <= 2560 ? 5 : 10;
  for (const auto& v : sublayer_variants(requested))
    if (v.norm == norm_mode && v.queries == n_queries && v.unroll == unroll) return &v;
  return nullptr;
}

// A block's fold of 256 channels of layer blockIdx.y of a sequence's layers: k_shortconv_fold's, and
// k_shortconv_fold_seqs' for its sequence (the same code in both kernels).
__device__ __forceinline__ void shortconv_fold_block(const ShortConvLayer* __restrict__ layers, size_t win_stride,
                                                     size_t replay_stride, int in_sel, int out_sel, int replay_sel,
                                                     int channels, int conv, const DevParams* P, int rows,
                                                     const int* rows_dev, int skip_if_noop) {
  if (skip_if_noop && P->noop) return;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  const ShortConvLayer L = layers[blockIdx.y];
  const int nr = rows_dev ? (*rows_dev + 1) : rows;
  const int hist = conv - 1;
  const float* win_in = L.win + size_t(slot_of(P, in_sel)) * win_stride;
  float* win_out = L.win + size_t(slot_of(P, out_sel)) * win_stride;
  const float* rep = L.replay + size_t(replay_slot_of(P, replay_sel)) * replay_stride;
  float old_h[kMaxShortConv];
  for (int k = 0; k < hist; ++k) old_h[k] = win_in[size_t(k) * channels + c];
  for (int k = 0; k < hist; ++k) {
    const int src_r = nr - hist + k;
    win_out[size_t(k) * channels + c] = src_r < 0 ? old_h[hist + src_r] : rep[size_t(src_r) * channels + c];
  }
}

__global__ void k_shortconv_fold(const ShortConvLayer* __restrict__ layers, size_t win_stride, size_t replay_stride,
                                 int in_sel, int out_sel, int replay_sel, int channels, int conv, const DevParams* P,
                                 int rows, const int* rows_dev, int skip_if_noop) {
  pdl_trigger();
  shortconv_fold_block(layers, win_stride, replay_stride, in_sel, out_sel, replay_sel, channels, conv, P, rows,
                       rows_dev, skip_if_noop);
}

// grid (channels / 256, layers, sequences): sequence blockIdx.z's fold to the rows its last round accepted.
__global__ void k_shortconv_fold_seqs(const __grid_constant__ FoldSeqs t, size_t win_stride, size_t replay_stride,
                                      int in_sel, int out_sel, int replay_sel, int channels, int conv,
                                      int skip_if_noop) {
  pdl_trigger();
  const FoldSeq& q = t.e[blockIdx.z];
  shortconv_fold_block(q.layers, win_stride, replay_stride, in_sel, out_sel, replay_sel, channels, conv, q.P, 0,
                       &q.P->last_n, skip_if_noop);
}

// Shared FWHT + uniform quantization + StrataLayout packing helper used by both eager k_rel_attn_prep and lazy
// k_materialize_strata_from_kv so both paths produce bit-identical Strata codes and grids.  Every sum, difference,
// product and quotient rounds on its own (none fuses into a multiply-add, a caller's dequantizing product included):
// write_strata_codes_warp128 gives the same bits from the same values whatever its callers' code fuses.  The
// transform's scale is 1 / sqrt(hd) by two correctly rounded operations, not rsqrtf: the GPU's rsqrtf of a run-time
// 128 is an ulp below the value a compiler folds rsqrtf(128.f) to (nvcc 13.5, sm_120), which moved a few codes of
// one path against the other.
template <bool Compact>
__device__ __forceinline__ void write_strata_codes(KvRef kv, int nkv, int hd, int pos, int kh, int d, int strata_base,
                                                   float ko, float vo, float* sh) {
  float* xk = sh;
  float* xv = xk + hd;
  float fk = d < hd ? ko : 0.f, fv = d < hd ? vo : 0.f;
#pragma unroll
  for (int len = 1; len < 32; len <<= 1) {
    const float ok = __shfl_xor_sync(0xffffffffu, fk, len);
    const float ov = __shfl_xor_sync(0xffffffffu, fv, len);
    fk = (d & len) ? __fsub_rn(ok, fk) : __fadd_rn(fk, ok);
    fv = (d & len) ? __fsub_rn(ov, fv) : __fadd_rn(fv, ov);
  }
  if (hd > 32) {
    if (d < hd) {
      xk[d] = fk;
      xv[d] = fv;
    }
    __syncthreads();
    const int half_hd = hd >> 1;
    for (int len = 32; len < half_hd; len <<= 1) {
      if (d < half_hd) {
        const int lo = ((d & ~(len - 1)) << 1) | (d & (len - 1));
        const float ak = xk[lo], bk = xk[lo + len];
        xk[lo] = __fadd_rn(ak, bk);
        xk[lo + len] = __fsub_rn(ak, bk);
        const float av = xv[lo], bv = xv[lo + len];
        xv[lo] = __fadd_rn(av, bv);
        xv[lo + len] = __fsub_rn(av, bv);
      }
      __syncthreads();
    }
    if (d < hd) {
      const float sk = xk[d], pk = xk[d ^ half_hd];
      fk = (d & half_hd) ? __fsub_rn(pk, sk) : __fadd_rn(sk, pk);
      const float sv = xv[d], pv = xv[d ^ half_hd];
      fv = (d & half_hd) ? __fsub_rn(pv, sv) : __fadd_rn(sv, pv);
    }
  }
  const float inv_s = __fdiv_rn(1.f, __fsqrt_rn(float(hd)));
  const float xrk = d < hd ? __fmul_rn(fk, inv_s) : 0.f, xrv = d < hd ? __fmul_rn(fv, inv_s) : 0.f;
  const int top = (1 << kv.bits) - 1;
  float lok, stepk, lov, stepv;
  if (kv.grid) {
    float ms[2] = {xrk, xrv};
    block_sum_n(ms);
    const float mk = __fdiv_rn(ms[0], float(hd)), mv = __fdiv_rn(ms[1], float(hd));
    const float ek = __fsub_rn(xrk, mk), ev = __fsub_rn(xrv, mv);
    float vs[2] = {d < hd ? __fmul_rn(ek, ek) : 0.f, d < hd ? __fmul_rn(ev, ev) : 0.f};
    block_sum_n(vs);
    const float c = kv.bits == 2 ? 0.9957f : kv.bits == 3 ? 0.5860f : 0.3352f;
    stepk = __fmul_rn(c, sqrtf(__fdiv_rn(vs[0], float(hd))));
    stepv = __fmul_rn(c, sqrtf(__fdiv_rn(vs[1], float(hd))));
    lok = __fsub_rn(mk, __fmul_rn(float((top + 1) / 2), stepk));
    lov = __fsub_rn(mv, __fmul_rn(float((top + 1) / 2), stepv));
  } else {
    float mm[4] = {d < hd ? xrk : -INFINITY, d < hd ? -xrk : -INFINITY, d < hd ? xrv : -INFINITY,
                   d < hd ? -xrv : -INFINITY};
    block_max_n(mm);
    lok = -mm[1];
    stepk = __fdiv_rn(__fsub_rn(mm[0], lok), float(top + 1));
    lov = -mm[3];
    stepv = __fdiv_rn(__fsub_rn(mm[2], lov), float(top + 1));
  }
  const __half2 gridk = __floats2half2_rn(lok, stepk);
  const __half2 gridv = __floats2half2_rn(lov, stepv);
  lok = __low2float(gridk);
  stepk = __high2float(gridk);
  lov = __low2float(gridv);
  stepv = __high2float(gridv);
  uint8_t* codes_k = reinterpret_cast<uint8_t*>(xk);
  uint8_t* codes_v = codes_k + hd;
  if (d < hd) {
    codes_k[d] = uint8_t(stepk > 0.f ? min(top, max(0, int(floorf(__fdiv_rn(__fsub_rn(xrk, lok), stepk))))) : 0);
    codes_v[d] = uint8_t(stepv > 0.f ? min(top, max(0, int(floorf(__fdiv_rn(__fsub_rn(xrv, lov), stepv))))) : 0);
  }
  __syncthreads();
  if (d >= hd) return;
  const StrataLayout L(hd, kv.bits);
  const int sslot = pos - strata_base;
  const size_t woff = strata_words_at(sslot, kh, nkv, kv.words);
  const int p16 = sslot & 15;
  const int kw = Compact ? 24 : L.kwords();
  const int vw = Compact ? 24 : L.vwords();
  const int vbase = hd >= 64 ? ((kv.words + 31) & ~31) : kv.words;
  if (d < kw) {
    uint32_t w = 0;
    if (d < 4 * L.kown) {
      const int t = d / L.kown, j0 = (d % L.kown) * L.cph;
      for (int s = 0; s < L.cph; ++s) {
        const int first = 8 * (j0 + s) + 2 * t;
        w |= uint32_t(codes_k[first]) << (s * kv.bits);
        w |= uint32_t(codes_k[first + 1]) << (16 + s * kv.bits);
      }
    } else {
      const int t0 = (d - 4 * L.kown) * L.kgpw, t_end = min(4, t0 + L.kgpw);
      for (int t = t0; t < t_end; ++t) {
        for (int rr = 0; rr < L.kleft; ++rr) {
          const int s = (t - t0) * L.kleft + rr;
          const int first = 8 * (L.kown * L.cph + rr) + 2 * t;
          w |= uint32_t(codes_k[first]) << (s * kv.bits);
          w |= uint32_t(codes_k[first + 1]) << (16 + s * kv.bits);
        }
      }
    }
    if constexpr (Compact) {
      const int i = d % 6, bit = i % 3;
      const int first = 2 * (4 * (30 + i / 3) + d / 6);
      w |= uint32_t((codes_k[first] >> bit) & 1) << 15;
      w |= uint32_t((codes_k[first + 1] >> bit) & 1) << 31;
    }
    kv.kq[woff + L.k_index(p16, d)] = w;
  } else if (d < kv.words) {
    kv.kq[woff + d * 16 + p16] = 0u;
  } else if (d >= vbase && d < vbase + vw) {
    const int vd = d - vbase;
    uint32_t w = 0;
    if (vd < 8 * L.vown) {
      const int g = vd / L.vown, m0 = (vd % L.vown) * L.cph;
      for (int s = 0; s < L.cph; ++s) {
        const int first = 16 * (m0 + s) + g;
        w |= uint32_t(codes_v[first]) << (s * kv.bits);
        w |= uint32_t(codes_v[first + 8]) << (16 + s * kv.bits);
      }
    } else {
      const int g0 = (vd - 8 * L.vown) * L.vgpw, g_end = min(8, g0 + L.vgpw);
      for (int g = g0; g < g_end; ++g) {
        for (int rr = 0; rr < L.vleft; ++rr) {
          const int s = (g - g0) * L.vleft + rr;
          const int first = 16 * (L.vown * L.cph + rr) + g;
          w |= uint32_t(codes_v[first]) << (s * kv.bits);
          w |= uint32_t(codes_v[first + 8]) << (16 + s * kv.bits);
        }
      }
    }
    if constexpr (Compact) {
      const int i = vd % 3, bit = i;
      const int first = 240 + vd / 3;
      w |= uint32_t((codes_v[first] >> bit) & 1) << 15;
      w |= uint32_t((codes_v[first + 8] >> bit) & 1) << 31;
    }
    kv.vq[woff + L.v_index(p16, vd)] = w;
  } else if (d >= vbase + vw && d < vbase + kv.words) {
    kv.vq[woff + (d - vbase) * 16 + p16] = 0u;
  }
  if (d == 0) {
    kv.kqs[size_t(sslot) * nkv + kh] = gridk;
    kv.vqs[size_t(sslot) * nkv + kh] = gridv;
  }
}

// Lazy on-demand Strata materialization: reads exact K/V for [pos_begin, pos_end) from resident GPU or
// GPU-accessible pinned host memory and packs Strata codes + grids via write_strata_codes.
// grid: (pos_end - pos_begin, nkv) so arbitrarily long contexts (> 65535 tokens) launch in one call.
template <bool Compact = false>
__global__ void __launch_bounds__(256)
    k_materialize_strata_from_kv(KvRef kv, int nkv, int hd, int pos_begin, int src_base) {
  extern __shared__ float sh[];
  const int pos = pos_begin + int(blockIdx.x);
  const int kh = int(blockIdx.y);
  const int d = int(threadIdx.x);
  const int cell = kv.slot_of(pos - src_base);
  const size_t at = (size_t(cell) * nkv + kh) * hd + d;
  float ko = 0.f, vo = 0.f;
  if (d < hd) {
    if (kv.fp8()) {
      const float ksc = kv.kscales(cell)[size_t(cell) * nkv + kh];
      const float vsc = kv.vscales(cell)[size_t(cell) * nkv + kh];
      ko = __half2float(__nv_cvt_fp8_to_halfraw(static_cast<const uint8_t*>(kv.k)[at], __NV_E4M3)) * ksc;
      vo = __half2float(__nv_cvt_fp8_to_halfraw(static_cast<const uint8_t*>(kv.v)[at], __NV_E4M3)) * vsc;
    } else {
      ko = __half2float(static_cast<const kv16*>(kv.k)[at]);
      vo = __half2float(static_cast<const kv16*>(kv.v)[at]);
    }
  }
  write_strata_codes<Compact>(kv, nkv, hd, pos, kh, d, 0, ko, vo, sh);
  if (kv.host_writes) host_writes_done();
}

// Tile-vectorized lazy Strata materialization: one block owns a 16-position Strata tile across all nkv heads,
// bulk-streaming exact K/V from pinned host RAM (or GPU VRAM) with coalesced 128-bit uint4 loads into shared
// memory and loading tile scales once per tile (saturates PCIe Gen5 x16 and avoids cross-block tile writes).
// Preconditions (enforced by caller): kv.ring == 0, blockDim.x == hd (hd % 32 == 0), row_bytes % 16 == 0,
// kv.k & kv.v 16-byte aligned, and [pos_begin, pos_end) does not straddle kv.split.
template <bool Compact = false>
__global__ void __launch_bounds__(256)
    k_materialize_strata_from_kv_tiled(KvRef kv, int nkv, int hd, int pos_begin, int pos_end, int chunk_pos,
                                       int src_base) {
  extern __shared__ uint4 sh_raw[];
  const int d = int(threadIdx.x);
  const int tile_pos = pos_begin + int(blockIdx.x) * 16;
  const int tile_len = min(16, pos_end - tile_pos);
  if (tile_len <= 0) return;

  const int src_tile = tile_pos - src_base;
  const bool is_fp8 = kv.fp8();
  const size_t row_bytes = size_t(nkv) * size_t(hd) * (is_fp8 ? 1u : 2u);
  const size_t row_u4 = row_bytes >> 4;
  uint4* sh_k = sh_raw;
  uint4* sh_v = sh_k + size_t(chunk_pos) * row_u4;
  float* sh_fwht = reinterpret_cast<float*>(sh_v + size_t(chunk_pos) * row_u4);
  float* sh_ks = sh_fwht + 2 * hd;
  float* sh_vs = sh_ks + 16 * nkv;

  if (is_fp8) {
    const int n_sc = tile_len * nkv;
    const float* ks_src = kv.kscales(src_tile) + size_t(src_tile) * nkv;
    const float* vs_src = kv.vscales(src_tile) + size_t(src_tile) * nkv;
    for (int i = d; i < n_sc; i += blockDim.x) {
      sh_ks[i] = ks_src[i];
      sh_vs[i] = vs_src[i];
    }
  }

  for (int t0 = 0; t0 < tile_len; t0 += chunk_pos) {
    const int cur_p = min(chunk_pos, tile_len - t0);
    const size_t total_u4 = size_t(cur_p) * row_u4;
    const uint4* k_src = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.k) +
                                                        size_t(src_tile + t0) * row_bytes);
    const uint4* v_src = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.v) +
                                                        size_t(src_tile + t0) * row_bytes);
    for (size_t i = size_t(d); i < total_u4; i += size_t(blockDim.x)) {
      sh_k[i] = k_src[i];
      sh_v[i] = v_src[i];
    }
    __syncthreads();

    for (int dt = 0; dt < cur_p; ++dt) {
      const int pos = tile_pos + t0 + dt;
      for (int kh = 0; kh < nkv; ++kh) {
        const size_t idx = (size_t(dt) * nkv + kh) * hd + d;
        float ko, vo;
        if (is_fp8) {
          const float ksc = sh_ks[(t0 + dt) * nkv + kh];
          const float vsc = sh_vs[(t0 + dt) * nkv + kh];
          ko = __half2float(__nv_cvt_fp8_to_halfraw(reinterpret_cast<const uint8_t*>(sh_k)[idx], __NV_E4M3)) * ksc;
          vo = __half2float(__nv_cvt_fp8_to_halfraw(reinterpret_cast<const uint8_t*>(sh_v)[idx], __NV_E4M3)) * vsc;
        } else {
          ko = __half2float(reinterpret_cast<const kv16*>(sh_k)[idx]);
          vo = __half2float(reinterpret_cast<const kv16*>(sh_v)[idx]);
        }
        write_strata_codes<Compact>(kv, nkv, hd, pos, kh, d, 0, ko, vo, sh_fwht);
        __syncthreads();
      }
    }
  }
  if (kv.host_writes) host_writes_done();
}

// ---- rel_attn_prep ------------------------------------------------------------------------
// grid (nh + nkv, rows); block size = round_up_32(max(hd, d_rel)).
// When HasKvSc is true (rounds), KV blocks run exact K & V ShortConv (static + optional dynamic taps)
// on k_in/v_in, update replay/win_out, and immediately perform K L2 clip, V RMSNorm, and KV cache write.
// A block's work for head hidx (the q heads, then the k heads) of row r of nrows: k_rel_attn_prep's, and
// k_rel_attn_prep_seqs' for its sequence (the same code in both kernels).
template <bool Compact, bool HasKvSc>
__device__ __forceinline__ void rel_attn_prep_block(
    const float* __restrict__ q_in, int ldq, const float* __restrict__ k_in, int ldk, const float* __restrict__ v_in,
    int ldv, const float* __restrict__ r_in, int ldr, const float* __restrict__ q_clip_w,
    const float* __restrict__ r_clip_w, float qk_clip, float rel_clip, float v_eps, int log_floor, float log_alpha,
    int nh, int nkv, int hd, int d_rel, const DevParams* P, int pos_sel, int is_swa, float* __restrict__ q_out,
    float* __restrict__ r_out, const KvRef& kv, int pos_add, int strata_base, const KvShortConv& kv_sc, int hidx, int r,
    int nrows) {
  pdl_trigger();
  extern __shared__ float sh[];
  const int d = threadIdx.x;
  const int base = (pos_sel == kPosStart ? P->start : P->position) + pos_add;
  const int pos = base + r;

  if (hidx < nh) {
    const int hh = hidx;
    __shared__ float sm_tau;
    if (d == 0) {
      sm_tau = (!is_swa && log_floor > 0 && log_alpha > 0.f && pos + 1 > log_floor)
                   ? float(1.0 + double(log_alpha) * log(double(pos + 1) / double(log_floor)))
                   : 1.f;
    }
    __syncthreads();
    const float tau = sm_tau;
    // Q head: L2 clip with q_clip_w, then * tau.
    const float qv = d < hd ? q_in[size_t(r) * ldq + hh * hd + d] * q_clip_w[size_t(hh) * hd + d] : 0.f;
    const float qsq = block_sum(qv * qv);
    const float qfac = fminf(1.f, fmaxf(0.f, qk_clip / (sqrtf(qsq) + 1e-6f))) * tau;
    if (d < hd) q_out[(size_t(r) * nh + hh) * hd + d] = qv * qfac;

    // R head: L2 clip with r_clip_w, then * tau.
    const float rv = d < d_rel ? r_in[size_t(r) * ldr + hh * d_rel + d] * r_clip_w[size_t(hh) * d_rel + d] : 0.f;
    const float rsq = block_sum(rv * rv);
    const float rfac = fminf(1.f, fmaxf(0.f, rel_clip / (sqrtf(rsq) + 1e-6f))) * tau;
    if (d < d_rel) r_out[(size_t(r) * nh + hh) * d_rel + d] = rv * rfac;
    return;
  }

  // KV head: optional fused K/V ShortConv, then K L2 clip (no scale), V no-gamma RMSNorm, write to kv.slot_of(pos).
  const int kh = hidx - nh;
  float kv_val = 0.f, vv_val = 0.f;
  if constexpr (HasKvSc) {
    if (d < hd) {
      const int c = kh * hd + d;
      const int kv_dim = nkv * hd;
      const int hist = kv_sc.conv - 1;
      const bool skip_sc = (kv_sc.skip == kSkipIfStopped && P->stopped) || (kv_sc.skip == kSkipIfNoop && P->noop);
      const float* win_in = kv_sc.win + size_t(slot_of(P, kv_sc.in_sel)) * kv_sc.win_stride;
      float* rep_base =
          kv_sc.replay ? (kv_sc.replay + size_t(replay_slot_of(P, kv_sc.replay_sel)) * kv_sc.replay_stride) : nullptr;
      if (kv_sc.conv == 4) {
        // conv 4 (Inkling-2's): K's and V's loads all go out before any of their sums (one memory latency, where the
        // loops below wait for each tap in turn); the same products in the same order, the dynamic taps' window
        // values the static taps' (lag l is tap 3 - l).
        const float* kd = kv_sc.k_dyn ? kv_sc.k_dyn + (size_t(r) * nkv + kh) * 4 : nullptr;
        const float* vd = kv_sc.v_dyn ? kv_sc.v_dyn + (size_t(r) * nkv + kh) * 4 : nullptr;
        float kx[4], vx[4], kw[4], vw[4], kdv[4] = {0.f, 0.f, 0.f, 0.f}, vdv[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const int t = r - 3 + k;
          kx[k] = t < 0 ? win_in[size_t(3 + t) * kv_sc.ch_total + c] : k_in[size_t(t) * ldk + c];
          vx[k] = t < 0 ? win_in[size_t(3 + t) * kv_sc.ch_total + kv_dim + c] : v_in[size_t(t) * ldv + c];
        }
        kx[3] = k_in[size_t(r) * ldk + c];
        vx[3] = v_in[size_t(r) * ldv + c];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          kw[k] = __ldg(kv_sc.k_w + size_t(c) * 4 + k);
          vw[k] = __ldg(kv_sc.v_w + size_t(c) * 4 + k);
          if (kd) kdv[k] = kd[k];
          if (vd) vdv[k] = vd[k];
        }
        if (!skip_sc && rep_base) {
          rep_base[size_t(r) * kv_sc.ch_total + c] = kx[3];
          rep_base[size_t(r) * kv_sc.ch_total + kv_dim + c] = vx[3];
        }
        auto conv4 = [](const float (&x)[4], const float (&w)[4], const float* dyn, const float (&dv)[4]) {
          float acc = 0.f;
#pragma unroll
          for (int k = 0; k < 3; ++k) acc = __fmaf_rn(x[k], w[k], acc);
          acc = __fmaf_rn(x[3], w[3], acc);
          if (dyn) {
            acc = __fmaf_rn(x[3], dv[0], acc);
#pragma unroll
            for (int lag = 1; lag < 4; ++lag) acc = __fmaf_rn(x[3 - lag], dv[lag], acc);
          }
          return (x[3] + acc) * rsqrtf(float((dyn ? 2 : 1) * 4 + 1));
        };
        kv_val = conv4(kx, kw, kd, kdv);
        vv_val = conv4(vx, vw, vd, vdv);
      } else {
        // K ShortConv (ch_off = 0)
        {
          const float xr = k_in[size_t(r) * ldk + c];
          if (!skip_sc && rep_base) rep_base[size_t(r) * kv_sc.ch_total + c] = xr;
          const float* wrow = kv_sc.k_w + size_t(c) * kv_sc.conv;
          float acc = 0.f;
          for (int k = 0; k < hist; ++k) {
            const int t = r - hist + k;
            const float hv = t < 0 ? win_in[size_t(hist + t) * kv_sc.ch_total + c] : k_in[size_t(t) * ldk + c];
            acc = __fmaf_rn(hv, __ldg(wrow + k), acc);
          }
          acc = __fmaf_rn(xr, __ldg(wrow + hist), acc);
          if (kv_sc.k_dyn) {
            const float* dh = kv_sc.k_dyn + (size_t(r) * nkv + kh) * kv_sc.conv;
            acc = __fmaf_rn(xr, dh[0], acc);
            for (int lag = 1; lag < kv_sc.conv; ++lag) {
              const int t = r - lag;
              const float hv = t < 0 ? win_in[size_t(hist + t) * kv_sc.ch_total + c] : k_in[size_t(t) * ldk + c];
              acc = __fmaf_rn(hv, dh[lag], acc);
            }
          }
          kv_val = (xr + acc) * rsqrtf(float((kv_sc.k_dyn ? 2 : 1) * kv_sc.conv + 1));
        }
        // V ShortConv (ch_off = kv_dim)
        {
          const float xr = v_in[size_t(r) * ldv + c];
          if (!skip_sc && rep_base) rep_base[size_t(r) * kv_sc.ch_total + kv_dim + c] = xr;
          const float* wrow = kv_sc.v_w + size_t(c) * kv_sc.conv;
          float acc = 0.f;
          for (int k = 0; k < hist; ++k) {
            const int t = r - hist + k;
            const float hv = t < 0 ? win_in[size_t(hist + t) * kv_sc.ch_total + kv_dim + c] : v_in[size_t(t) * ldv + c];
            acc = __fmaf_rn(hv, __ldg(wrow + k), acc);
          }
          acc = __fmaf_rn(xr, __ldg(wrow + hist), acc);
          if (kv_sc.v_dyn) {
            const float* dh = kv_sc.v_dyn + (size_t(r) * nkv + kh) * kv_sc.conv;
            acc = __fmaf_rn(xr, dh[0], acc);
            for (int lag = 1; lag < kv_sc.conv; ++lag) {
              const int t = r - lag;
              const float hv =
                  t < 0 ? win_in[size_t(hist + t) * kv_sc.ch_total + kv_dim + c] : v_in[size_t(t) * ldv + c];
              acc = __fmaf_rn(hv, dh[lag], acc);
            }
          }
          vv_val = (xr + acc) * rsqrtf(float((kv_sc.v_dyn ? 2 : 1) * kv_sc.conv + 1));
        }
      }
      // Ascending k guarantees hist + src_r = k + 1 > k when nrows == 1 (race-free even if next_sel == in_sel;
      // launcher rejects next_sel == in_sel when nrows > 1).
      if (!skip_sc && kv_sc.next_sel >= 0 && r == 0) {
        float* win_out = kv_sc.win + size_t(slot_of(P, kv_sc.next_sel)) * kv_sc.win_stride;
        for (int k = 0; k < hist; ++k) {
          const int src_r = nrows - hist + k;
          win_out[size_t(k) * kv_sc.ch_total + c] =
              src_r < 0 ? win_in[size_t(hist + src_r) * kv_sc.ch_total + c] : k_in[size_t(src_r) * ldk + c];
          win_out[size_t(k) * kv_sc.ch_total + kv_dim + c] =
              src_r < 0 ? win_in[size_t(hist + src_r) * kv_sc.ch_total + kv_dim + c] : v_in[size_t(src_r) * ldv + c];
        }
      }
    }
    if (pos < 0) return;
  } else {
    if (pos < 0) return;
    kv_val = d < hd ? k_in[size_t(r) * ldk + kh * hd + d] : 0.f;
    vv_val = d < hd ? v_in[size_t(r) * ldv + kh * hd + d] : 0.f;
  }
  float sq[2] = {kv_val * kv_val, vv_val * vv_val};
  block_sum_n(sq);
  const float kfac = fminf(1.f, fmaxf(0.f, qk_clip / (sqrtf(sq[0]) + 1e-6f)));
  const float vinv = rsqrtf(sq[1] / float(hd) + v_eps);
  const float ko = kv_val * kfac;
  const float vo = vv_val * vinv;

  const int cell = kv.slot_of(pos);
  const size_t at = (size_t(cell) * nkv + kh) * hd + d;
  float ko_s = ko, vo_s = vo;
  if (kv.fp8()) {
    float amax[2] = {d < hd ? fabsf(ko) : 0.f, d < hd ? fabsf(vo) : 0.f};
    block_max_n(amax);
    const float ksc = amax[0] / 448.f, vsc = amax[1] / 448.f;
    if (d < hd) {
      const uint8_t kc = ksc > 0.f ? __nv_cvt_float_to_fp8(ko / ksc, __NV_SATFINITE, __NV_E4M3) : 0;
      const uint8_t vc = vsc > 0.f ? __nv_cvt_float_to_fp8(vo / vsc, __NV_SATFINITE, __NV_E4M3) : 0;
      static_cast<uint8_t*>(kv.k)[at] = kc;
      static_cast<uint8_t*>(kv.v)[at] = vc;
      ko_s = __half2float(__nv_cvt_fp8_to_halfraw(kc, __NV_E4M3)) * ksc;
      vo_s = __half2float(__nv_cvt_fp8_to_halfraw(vc, __NV_E4M3)) * vsc;
    }
    if (d == 0) {
      kv.kscales(cell)[size_t(cell) * nkv + kh] = ksc;
      kv.vscales(cell)[size_t(cell) * nkv + kh] = vsc;
    }
  } else if (d < hd) {
    const kv16 kh16 = __float2half_rn(ko);
    const kv16 vh16 = __float2half_rn(vo);
    static_cast<kv16*>(kv.k)[at] = kh16;
    static_cast<kv16*>(kv.v)[at] = vh16;
    ko_s = __half2float(kh16);
    vo_s = __half2float(vh16);
  }

  // Low-bit Strata copy (FWHT + uniform quantization + StrataLayout packing on the exact stored K/V value so eager
  // rel_attn_prep and lazy materialize_strata_from_kv produce bit-identical Strata codes and grids).
  if (kv.kq) {
    write_strata_codes<Compact>(kv, nkv, hd, pos, kh, d, strata_base, ko_s, vo_s, sh);
  }
  if (kv.host_writes) host_writes_done();  // as k_attn_prep
}

template <bool Compact = false, bool HasKvSc = false>
__global__ void k_rel_attn_prep(const float* __restrict__ q_in, int ldq, const float* __restrict__ k_in, int ldk,
                                const float* __restrict__ v_in, int ldv, const float* __restrict__ r_in, int ldr,
                                const float* __restrict__ q_clip_w, const float* __restrict__ r_clip_w, float qk_clip,
                                float rel_clip, float v_eps, int log_floor, float log_alpha, int nh, int nkv, int hd,
                                int d_rel, const DevParams* P, int pos_sel, int is_swa, float* __restrict__ q_out,
                                float* __restrict__ r_out, KvRef kv, int pos_add, int strata_base, KvShortConv kv_sc) {
  rel_attn_prep_block<Compact, HasKvSc>(q_in, ldq, k_in, ldk, v_in, ldv, r_in, ldr, q_clip_w, r_clip_w, qk_clip,
                                        rel_clip, v_eps, log_floor, log_alpha, nh, nkv, hd, d_rel, P, pos_sel, is_swa,
                                        q_out, r_out, kv, pos_add, strata_base, kv_sc, blockIdx.x, blockIdx.y,
                                        int(gridDim.y));
}

// rel_attn_prep_seqs: grid (nh + nkv, the launch's rows); a row's blocks k_rel_attn_prep's of its sequence's own
// launch: its sequence's rows of the row buffers from the sequence's first, the row's index among them, the
// sequence's position, cache, K/V ShortConv window and replay (a round's rows: positions from P->position).
template <bool Compact, bool HasKvSc>
__global__ void k_rel_attn_prep_seqs(const RelSeq* seqs, const float* __restrict__ q_in, int ldq,
                                     const float* __restrict__ k_in, int ldk, const float* __restrict__ v_in, int ldv,
                                     const float* __restrict__ r_in, int ldr, const float* __restrict__ q_clip_w,
                                     const float* __restrict__ r_clip_w, float qk_clip, float rel_clip, float v_eps,
                                     int log_floor, float log_alpha, int nh, int nkv, int hd, int d_rel, int is_swa,
                                     float* __restrict__ q_out, float* __restrict__ r_out, KvShortConv kv_sc) {
  const RelSeq s = seqs[blockIdx.y];
  if (s.rows <= 0) {
    pdl_trigger();
    return;
  }
  const size_t first = size_t(s.first);
  kv_sc.win = s.win;
  kv_sc.replay = s.replay;
  kv_sc.next_sel = s.next_sel;
  kv_sc.skip = s.skip;
  if (kv_sc.k_dyn) kv_sc.k_dyn += first * nkv * kv_sc.conv;
  if (kv_sc.v_dyn) kv_sc.v_dyn += first * nkv * kv_sc.conv;
  rel_attn_prep_block<Compact, HasKvSc>(q_in + first * ldq, ldq, k_in + first * ldk, ldk, v_in + first * ldv, ldv,
                                        r_in + first * ldr, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, v_eps,
                                        log_floor, log_alpha, nh, nkv, hd, d_rel, s.P, kPosPosition, is_swa,
                                        q_out + first * nh * hd, r_out + first * nh * d_rel, s.kv, 0, 0, kv_sc,
                                        blockIdx.x, int(blockIdx.y) - s.first, s.rows);
}

// ---- rel_bias_table -----------------------------------------------------------------------
// Precomputes out[(r * nh + h) * extent + dist] = dot(rel_bias[dist], r_q[r, h]).
__global__ void __launch_bounds__(128) k_rel_bias_table(const float* __restrict__ r_q,
                                                        const float* __restrict__ rel_bias, int nh, int d_rel,
                                                        int rel_extent, float* __restrict__ out) {
  pdl_trigger();
  const int dist = blockIdx.x * blockDim.x + threadIdx.x;
  const int h = blockIdx.y, r = blockIdx.z;
  extern __shared__ float sr[];
  const float* rq = r_q + (size_t(r) * nh + h) * d_rel;
  for (int m = threadIdx.x; m < d_rel; m += blockDim.x) sr[m] = rq[m];
  __syncthreads();
  if (dist >= rel_extent) return;
  const float* br = rel_bias + size_t(dist) * d_rel;
  float acc = 0.f;
  for (int m = 0; m < d_rel; ++m) acc = __fmaf_rn(__ldg(br + m), sr[m], acc);
  out[(size_t(r) * nh + h) * rel_extent + dist] = acc;
}

// ---- rel_attention: FlashAttention prefill (tensor cores) + GQA/split float32 decode ------
__device__ __forceinline__ int rel_splits_used(int span, int max_splits) {
  return min(max_splits, max(1, (span + 63) / 64));
}

__device__ __forceinline__ void rel_ldmatrix_x2_trans(uint32_t* r, const void* smem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(s));
}

template <int HD>
__host__ __device__ constexpr int rel_flash_kt() {
  return HD >= 128 ? 32 : 64;
}

// The far key tiles of a group of 16 rows that starts at pass row wrow0 (the pass's first row at position base): the
// keys [0, rel_far_keys), a multiple of the key tile KT, each at least the bias extent before every row of the group,
// so none of their pairs takes a bias or a mask.  The far kernel (k_rel_flash_prefill_far) computes them and the
// pass's other kernel the rest: both by this one rule.
__device__ __forceinline__ int rel_far_keys(int base, int wrow0, int rel_extent, int KT) {
  return max(0, (base + wrow0 - rel_extent + 1) & ~(KT - 1));
}

// Option attn_rb_stage: a key tile's relative-bias rows (d_rel 16) staged in shared memory, one row a distance the
// tile's 64 queries and KT keys span, padded to 20 floats so a quarter warp's eight distances fall in distinct banks.
constexpr int kRelRbLd = 20;
// HG: the query heads a block takes (option attn_gqa_block: a key/value head's whole group, so each key tile is read
// and converted once for all of them), 64 rows each.
template <int HD>
constexpr size_t rel_flash_smem(int d_rel, bool rb_stage = false, int HG = 1) {
  const int rs_ld = d_rel > 0 ? ((d_rel + 3) / 4) * 4 : 0;
  return size_t(64 * HG + 2 * rel_flash_kt<HD>()) * (HD + 8) * sizeof(kv16) + size_t(64 * HG) * rs_ld * sizeof(float) +
         (rb_stage ? size_t(64 + rel_flash_kt<HD>() - 1) * kRelRbLd * sizeof(float) : 0);
}

// Option attn_kv_prefetch (FP8 caches): a key tile's FP8 rows and scales, read into registers while the tile before it
// is computed (thread tid holds the tile's 8-value pieces tid, tid + 128, ...; zeros where the key is out of range).
template <int PER>
struct RelKvRegs {
  uint2 k[PER], v[PER];
  float ks[PER], vs[PER];
};

// A row's relative bias at one distance, d_rel 16: its r_q (rq0..rq3) dotted with the distance's bias row (b0..b3) in
// this one order of roundings (every prefill path of k_rel_flash_prefill takes it).
__device__ __forceinline__ float rel_bias_dot16(float4 rq0, float4 rq1, float4 rq2, float4 rq3, float4 b0, float4 b1,
                                                float4 b2, float4 b3) {
  float rb = __fmaf_rn(rq0.x, b0.x, __fmaf_rn(rq0.y, b0.y, __fmaf_rn(rq0.z, b0.z, __fmul_rn(rq0.w, b0.w))));
  rb = __fmaf_rn(rq1.x, b1.x, __fmaf_rn(rq1.y, b1.y, __fmaf_rn(rq1.z, b1.z, __fmaf_rn(rq1.w, b1.w, rb))));
  rb = __fmaf_rn(rq2.x, b2.x, __fmaf_rn(rq2.y, b2.y, __fmaf_rn(rq2.z, b2.z, __fmaf_rn(rq2.w, b2.w, rb))));
  return __fmaf_rn(rq3.x, b3.x, __fmaf_rn(rq3.y, b3.y, __fmaf_rn(rq3.z, b3.z, __fmaf_rn(rq3.w, b3.w, rb))));
}

// The flash kernel's output rows in 8 bits (option attn_out_q8): blocks_stage's groups of 32 columns of a row, its
// scale the group's largest |value| / 127 and each value rint(v / scale), here from the same float32 values the
// float32 epilogue writes (v = o / l, times the gate's sigmoid).  A head's group G is the warp's n-tiles 4G .. 4G + 3:
// eight values in each of the four lanes of a row, whose maximum two shuffles finish.
template <int NT>
__device__ __forceinline__ void rel_flash_q8_out(const Out& out, const float (&o)[NT][4], const float (&l)[2],
                                                 int wrow0, int rows, int col0, int g, int t,
                                                 const float* __restrict__ gate, int ld_gate) {
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float sum = l[half];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    const int row = wrow0 + g + 8 * half;
    const bool live = row < rows;
    const float inv = sum > 0.f ? 1.f / sum : 0.f;
#pragma unroll
    for (int G = 0; G < NT / 4; ++G) {
      float v[4][2];
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int d = (4 * G + j) * 8 + 2 * t + e;
          float x = o[4 * G + j][2 * half + e] * inv;
          if (gate && live) x *= sigm(gate[size_t(row) * ld_gate + col0 + d]);
          v[j][e] = x;
        }
      float mx = fabsf(v[0][0]);
#pragma unroll
      for (int j = 0; j < 4; ++j) mx = fmaxf(mx, fmaxf(fabsf(v[j][0]), fabsf(v[j][1])));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float dg = mx / 127.f;
      if (!live) continue;
      int8_t* q = out.q8 + size_t(row) * out.q8_k + col0 + 32 * G;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int p0 = q8_of(v[j][0], dg), p1 = q8_of(v[j][1], dg);
        *reinterpret_cast<uint16_t*>(q + 8 * j + 2 * t) =
            uint16_t(uint8_t(int8_t(p0))) | uint16_t(uint16_t(uint8_t(int8_t(p1))) << 8);
      }
      if (t == 0) out.q8_d[size_t(row) * (out.q8_k / 32) + (col0 >> 5) + G] = dg;
    }
  }
}

template <int NT>
__device__ __forceinline__ void rel_flash_state(bool store, float* state, int nh, int h, int wrow0, int rows, int g,
                                                int t, float (&o)[NT][4], float (&m)[2], float (&l)[2]) {
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = wrow0 + g + 8 * half;
    if (row >= rows) continue;
    float* p = state + (size_t(row) * nh + h) * kFlashStateFloats(NT * 8);
    if (store) {
      if (t == 0) p[0] = m[half];
      p[1 + t] = l[half];
    } else {
      m[half] = p[0];
      l[half] = p[1 + t];
    }
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float& x = p[8 + n * 8 + 2 * t + e];
        if (store) x = o[n][2 * half + e];
        else o[n][2 * half + e] = x;
      }
  }
}

// Prefill relative-position-bias attention on tensor cores (mma.m16n8k16 binary16 in, fp32 accumulate).
// Supports linear and SWA ring caches (kv.slot_of), binary16 and FP8 caches, windowed prefill (RelWindow),
// exact fp32 relative-bias dot products, virtual 0 sink (m=0, l=(t==0?1:0)), and output sigmoid gate.
// A block takes 64 positions of HG query heads (HG = 1, or a key/value head's whole group with option attn_gqa_block),
// four warps a head, warp w the head's 16 rows (w % 4); every warp's rows go through the same key tiles and the same
// arithmetic whatever HG is, so HG changes no bit.  A pair's logit and the online softmax round each operation on its
// own (__fmaf_rn, __fsub_rn, __fmul_rn, __fadd_rn: no product is fused into a sum), the one sequence that
// k_rel_flash_prefill_gqa3, k_rel_flash_prefill_hd128_fast and k_rel_flash_prefill_far compute too, whatever the
// compiler and the architecture.  FT: option attn_full_tiles (below), its own instances so that the kernels without it
// keep their registers.  far_on: the far kernel took each 16-row group's far key tiles (rel_far_keys) and left the
// group's softmax state in `state`: a group that has such tiles starts from that state at its first key past them.
template <int HD, bool FP8, int HG = 1, bool FT = false>
__global__ void __launch_bounds__(128 * HG)
    k_rel_flash_prefill(const float* __restrict__ q, const float* __restrict__ r_q, KvRef kv,
                        const float* __restrict__ rel_bias, const float* __restrict__ sink, int ld_sink,
                        const float* __restrict__ gate, int ld_gate, int nh, int nkv, int d_rel, int rel_extent,
                        int window, int rows, float scale, const DevParams* P, int pos_add, int k_lo, int k_hi,
                        int first_win, int last_win, float* __restrict__ state, Out out, int ld_out,
                        int rb_stage, int kv_prefetch, int far_on) {
  pdl_trigger();
  constexpr int KT = rel_flash_kt<HD>(), LD = HD + 8, NT = HD / 8, ST = KT / 8;
  constexpr int kThreads = 128 * HG, kRows = 64 * HG;  // a block's threads, and its (head, position) rows
  constexpr float kLog2e = 1.4426950408889634f;
  const int rs_ld = d_rel > 0 ? ((d_rel + 3) / 4) * 4 : 0;

  // Qs and Rs hold the block's heads one after another, 64 rows each: warp w's 16 rows start at row 16 w.
  extern __shared__ __align__(16) unsigned char sm_raw[];
  kv16(*Qs)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw);
  kv16(*Ks)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw + size_t(kRows) * LD * sizeof(kv16));
  kv16(*Vs)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw + size_t(kRows + KT) * LD * sizeof(kv16));
  float* Rs = reinterpret_cast<float*>(sm_raw + size_t(kRows + 2 * KT) * LD * sizeof(kv16));

  const int r0 = blockIdx.y * 64, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = blockIdx.x * HG + (warp >> 2);  // the warp's query head
  const int g = lane >> 2, t = lane & 3;
  const int kvh = h / (nh / nkv);
  const int base = P->position + pos_add;

  for (int i = tid; i < kRows * HD / 2; i += kThreads) {
    const int rr = i / (HD / 2), c = 2 * (i % (HD / 2)), r = rr % 64, hh = blockIdx.x * HG + rr / 64;
    float2 v = make_float2(0.f, 0.f);
    if (r0 + r < rows) v = *reinterpret_cast<const float2*>(q + (size_t(r0 + r) * nh + hh) * HD + c);
    *reinterpret_cast<__half2*>(&Qs[rr][c]) = __floats2half2_rn(v.x, v.y);
  }
  const bool use_rel = d_rel > 0 && rel_extent > 0 && rel_bias != nullptr;
  if (use_rel) {
    for (int i = tid; i < kRows * d_rel; i += kThreads) {
      const int rr = i / d_rel, dm = i - rr * d_rel, r = rr % 64, hh = blockIdx.x * HG + rr / 64;
      Rs[rr * rs_ld + dm] = (r0 + r < rows) ? r_q[(size_t(r0 + r) * nh + hh) * d_rel + dm] : 0.f;
    }
  }

  const int wrow0 = r0 + (warp & 3) * 16;
  const int last_row = min(rows, r0 + 64) - 1;
  const int w_first = window > 0 ? max(0, base + r0 - window + 1) : 0;
  // This warp's first key after its far key tiles; the block's first tile is its first group's.
  const int far_k = far_on ? rel_far_keys(base, wrow0, rel_extent, KT) : 0;
  // Skip whole key tiles so moving a row to another query block preserves its online softmax groups.
  const int kstart = max(max(k_lo, w_first & ~(KT - 1)), far_on ? rel_far_keys(base, r0, rel_extent, KT) : 0);
  const int kwin = min(base + last_row + 1, k_hi);

  float o[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  // Virtual 0 sink: logit 0 (0 in log2 units) with value 0 -> exp2(0 - 0) = 1 summed across the 4 lanes (t==0 holds 1).
  float m[2] = {0.f, 0.f};
  float l[2] = {t == 0 ? 1.f : 0.f, t == 0 ? 1.f : 0.f};
  if (state && (far_on ? far_k > 0 : !first_win)) rel_flash_state<NT>(false, state, nh, h, wrow0, rows, g, t, o, m, l);

  float sv_half[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = wrow0 + g + 8 * half;
    sv_half[half] = row < rows ? sink[size_t(row) * ld_sink + h] : 0.f;
  }
  const bool rb_aligned16 = use_rel && d_rel == 16 && (reinterpret_cast<uintptr_t>(rel_bias) & 15u) == 0;
  // rb_stage (option attn_rb_stage, the launcher's smem has room): each key tile's bias rows read once into RBs, the
  // same values the global loads below read, so the same FMAs.
  const bool stage_rb = rb_stage && rb_aligned16;
  float* RBs = Rs + size_t(kRows) * rs_ld;

  // kv_prefetch: the FP8 tile's loads for k0 + KT go out before tile k0 is computed, and are converted and stored at
  // the top of their own turn, as the direct loads below convert them (an out-of-range key reads as zeros either way).
  constexpr int kPieces = KT * HD / 8, kPer = (kPieces + kThreads - 1) / kThreads;
  RelKvRegs<kPer> nx;
  auto fetch_kv = [&](int kn) {
#pragma unroll
    for (int u = 0; u < kPer; ++u) {
      const int i = tid + u * kThreads, r = i / (HD / 8), c = 8 * (i % (HD / 8)), pos = kn + r;
      nx.k[u] = nx.v[u] = make_uint2(0, 0);
      nx.ks[u] = nx.vs[u] = 0.f;
      if (i < kPieces && pos >= w_first && pos < kwin) {
        const int cell = kv.slot_of(pos);
        const size_t at = (size_t(cell) * nkv + kvh) * HD + c;
        nx.k[u] = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(kv.k) + at);
        nx.v[u] = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(kv.v) + at);
        nx.ks[u] = kv.kscales(cell)[size_t(cell) * nkv + kvh];
        nx.vs[u] = kv.vscales(cell)[size_t(cell) * nkv + kvh];
      }
    }
  };
  if (FP8 && kv_prefetch && kstart < kwin) fetch_kv(kstart);

  for (int k0 = kstart; k0 < kwin; k0 += KT) {
    __syncthreads();
    if (FP8 && kv_prefetch) {
#pragma unroll
      for (int u = 0; u < kPer; ++u) {
        const int i = tid + u * kThreads, r = i / (HD / 8), c = 8 * (i % (HD / 8));
        if (i >= kPieces) break;
        float kf[8], vf[8];
        e4m3x4_to_float(nx.k[u].x, kf);
        e4m3x4_to_float(nx.k[u].y, kf + 4);
        e4m3x4_to_float(nx.v[u].x, vf);
        e4m3x4_to_float(nx.v[u].y, vf + 4);
        const float ksc = nx.ks[u], vsc = nx.vs[u];
        *reinterpret_cast<uint4*>(&Ks[r][c]) =
            make_uint4(pack_f16(kf[0] * ksc, kf[1] * ksc), pack_f16(kf[2] * ksc, kf[3] * ksc),
                       pack_f16(kf[4] * ksc, kf[5] * ksc), pack_f16(kf[6] * ksc, kf[7] * ksc));
        *reinterpret_cast<uint4*>(&Vs[r][c]) =
            make_uint4(pack_f16(vf[0] * vsc, vf[1] * vsc), pack_f16(vf[2] * vsc, vf[3] * vsc),
                       pack_f16(vf[4] * vsc, vf[5] * vsc), pack_f16(vf[6] * vsc, vf[7] * vsc));
      }
      if (k0 + KT < kwin) fetch_kv(k0 + KT);
    } else if constexpr (FP8) {
      for (int i = tid; i < KT * HD / 8; i += kThreads) {
        const int r = i / (HD / 8), c = 8 * (i % (HD / 8)), pos = k0 + r;
        uint4 kb = make_uint4(0, 0, 0, 0), vb = kb;
        if (pos >= w_first && pos < kwin) {
          const int cell = kv.slot_of(pos);
          const size_t at = (size_t(cell) * nkv + kvh) * HD + c;
          const uint2 kq = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(kv.k) + at);
          const uint2 vq = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(kv.v) + at);
          const float ksc = kv.kscales(cell)[size_t(cell) * nkv + kvh];
          const float vsc = kv.vscales(cell)[size_t(cell) * nkv + kvh];
          float kf[8], vf[8];
          e4m3x4_to_float(kq.x, kf);
          e4m3x4_to_float(kq.y, kf + 4);
          e4m3x4_to_float(vq.x, vf);
          e4m3x4_to_float(vq.y, vf + 4);
          kb = make_uint4(pack_f16(kf[0] * ksc, kf[1] * ksc), pack_f16(kf[2] * ksc, kf[3] * ksc),
                          pack_f16(kf[4] * ksc, kf[5] * ksc), pack_f16(kf[6] * ksc, kf[7] * ksc));
          vb = make_uint4(pack_f16(vf[0] * vsc, vf[1] * vsc), pack_f16(vf[2] * vsc, vf[3] * vsc),
                          pack_f16(vf[4] * vsc, vf[5] * vsc), pack_f16(vf[6] * vsc, vf[7] * vsc));
        }
        *reinterpret_cast<uint4*>(&Ks[r][c]) = kb;
        *reinterpret_cast<uint4*>(&Vs[r][c]) = vb;
      }
    } else {
      const kv16* Kc = static_cast<const kv16*>(kv.k);
      const kv16* Vc = static_cast<const kv16*>(kv.v);
      for (int i = tid; i < KT * HD / 8; i += kThreads) {
        const int r = i / (HD / 8), c = 8 * (i % (HD / 8)), pos = k0 + r;
        const bool ok = pos >= w_first && pos < kwin;
        const int cell = ok ? kv.slot_of(pos) : 0;
        const size_t at = (size_t(cell) * nkv + kvh) * HD + c;
        cp_async16(&Ks[r][c], Kc + at, ok);
        cp_async16(&Vs[r][c], Vc + at, ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
    }
    // The tile's distances qpos - key run from d_lo (the first query, the last key) over 64 + KT - 1 values.
    const int d_lo = base + r0 - (k0 + KT - 1);
    if (stage_rb) {
      for (int i = tid; i < (64 + KT - 1) * 4; i += kThreads) {
        const int dd = i >> 2, c4 = i & 3, dist = d_lo + dd;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (dist >= 0 && dist < rel_extent)
          v = __ldg(reinterpret_cast<const float4*>(rel_bias + size_t(dist) * 16) + c4);
        *reinterpret_cast<float4*>(RBs + dd * kRelRbLd + 4 * c4) = v;
      }
    }
    __syncthreads();
    if (wrow0 >= rows || k0 < far_k || base + wrow0 + 15 < k0 ||
        (window > 0 && k0 + KT - 1 < base + wrow0 - window + 1))
      continue;

    // FT (option attn_full_tiles): where every (row, key) pair of this warp's tile is in range and the bias applies to
    // all of them (from the staged rows) or to none, the logits below are computed without a branch per pair: the same
    // operations on the same values, so the same bits, but the pairs' bias chains can interleave.  Only the pass's own
    // rows have to be in range: a pass's last warp may hold rows past its end, whose values no one reads (their queries
    // are zeros, their outputs are not written), and one branchy warp would hold its whole block at its pace.
    const int q_lo = base + wrow0, q_hi = base + min(wrow0 + 15, rows - 1);
    const bool full = FT && k0 + KT - 1 <= q_lo && k0 + KT - 1 < kwin && (window <= 0 || k0 >= q_hi - window + 1);
    const bool full_bias = full && use_rel && stage_rb && q_hi - k0 < rel_extent;
    const bool full_plain = full && (!use_rel || q_lo - (k0 + KT - 1) >= rel_extent);

    float s[ST][4];
#pragma unroll
    for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < HD; kk += 16) {
      uint32_t a[4];
      ldmatrix_x4(a, &Qs[warp * 16 + (lane & 15)][kk + (lane >> 4) * 8]);
#pragma unroll
      for (int j = 0; j < ST; ++j) {
        uint32_t b[2];
        ldmatrix_x2(b, &Ks[j * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]);
        mma_f16(s[j], a, b);
      }
    }

    const bool tile_has_rel =
        use_rel && (base + wrow0) < (k0 + KT - 1 + rel_extent) && (base + wrow0 + 15) >= k0;
    // every pair of the warp's own rows (FT: those of the pass alone, as above)
    const bool tile_full_causal = (FT || wrow0 + 15 < rows) &&
                                  (k0 >= (window > 0 ? max(0, q_hi - window + 1) : 0)) && (k0 + KT - 1 <= q_lo) &&
                                  (k0 + KT <= kwin);

#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int row = wrow0 + g + 8 * half, qpos = base + row;
      const int row_first = window > 0 ? max(0, qpos - window + 1) : 0;
      const float sv = sv_half[half];
      float mx = -INFINITY;
      if (full_bias) {
        const float* rq_ptr = &Rs[(warp * 16 + g + 8 * half) * rs_ld];
        const float4 rq0 = *reinterpret_cast<const float4*>(rq_ptr);
        const float4 rq1 = *reinterpret_cast<const float4*>(rq_ptr + 4);
        const float4 rq2 = *reinterpret_cast<const float4*>(rq_ptr + 8);
        const float4 rq3 = *reinterpret_cast<const float4*>(rq_ptr + 12);
        // the staged bias row of distance qpos - key is RBs row qpos - key - d_lo
        const float* rb_row = RBs + (qpos - d_lo - k0) * kRelRbLd;
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float4* s4 = reinterpret_cast<const float4*>(rb_row - (j * 8 + 2 * t + e) * kRelRbLd);
            const float4 b0 = s4[0], b1 = s4[1], b2 = s4[2], b3 = s4[3];
            const float rb = rel_bias_dot16(rq0, rq1, rq2, rq3, b0, b1, b2, b3);
            float& v = s[j][2 * half + e];
            v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, rb), sv), kLog2e);
            mx = fmaxf(mx, v);
          }
      } else if ((tile_full_causal && !tile_has_rel) || full_plain) {
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float& v = s[j][2 * half + e];
            v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, 0.f), sv), kLog2e);
            mx = fmaxf(mx, v);
          }
      } else {
        // A pass's padding rows (row >= rows) have no query to load: their registers are zero and they take no bias
        // (tile_full_causal holds for them too, so they reach the pair loop below).
        float4 rq0 = make_float4(0.f, 0.f, 0.f, 0.f), rq1 = rq0, rq2 = rq0, rq3 = rq0;
        const float* rq_ptr = tile_has_rel ? &Rs[(warp * 16 + g + 8 * half) * rs_ld] : nullptr;
        if (tile_has_rel && rb_aligned16 && row < rows) {
          rq0 = *reinterpret_cast<const float4*>(rq_ptr);
          rq1 = *reinterpret_cast<const float4*>(rq_ptr + 4);
          rq2 = *reinterpret_cast<const float4*>(rq_ptr + 8);
          rq3 = *reinterpret_cast<const float4*>(rq_ptr + 12);
        }
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int key = k0 + j * 8 + 2 * t + e;
            float& v = s[j][2 * half + e];
            if (tile_full_causal || (row < rows && key >= row_first && key <= qpos && key < kwin)) {
              float rb = 0.f;
              if (tile_has_rel && row < rows) {
                const int dist = qpos - key;
                if (dist >= 0 && dist < rel_extent) {
                  const float* br = rel_bias + size_t(dist) * d_rel;
                  if (rb_aligned16) {
                    float4 b0, b1, b2, b3;
                    if (stage_rb) {
                      const float4* s4 = reinterpret_cast<const float4*>(RBs + (dist - d_lo) * kRelRbLd);
                      b0 = s4[0], b1 = s4[1], b2 = s4[2], b3 = s4[3];
                    } else {
                      b0 = __ldg(reinterpret_cast<const float4*>(br));
                      b1 = __ldg(reinterpret_cast<const float4*>(br + 4));
                      b2 = __ldg(reinterpret_cast<const float4*>(br + 8));
                      b3 = __ldg(reinterpret_cast<const float4*>(br + 12));
                    }
                    rb = __fmaf_rn(rq0.x, b0.x, __fmaf_rn(rq0.y, b0.y, __fmaf_rn(rq0.z, b0.z, __fmul_rn(rq0.w, b0.w))));
                    rb = __fmaf_rn(rq1.x, b1.x,
                                   __fmaf_rn(rq1.y, b1.y, __fmaf_rn(rq1.z, b1.z, __fmaf_rn(rq1.w, b1.w, rb))));
                    rb = __fmaf_rn(rq2.x, b2.x,
                                   __fmaf_rn(rq2.y, b2.y, __fmaf_rn(rq2.z, b2.z, __fmaf_rn(rq2.w, b2.w, rb))));
                    rb = __fmaf_rn(rq3.x, b3.x,
                                   __fmaf_rn(rq3.y, b3.y, __fmaf_rn(rq3.z, b3.z, __fmaf_rn(rq3.w, b3.w, rb))));
                  } else {
                    for (int dm = 0; dm < d_rel; ++dm) rb = __fmaf_rn(rq_ptr[dm], __ldg(br + dm), rb);
                  }
                }
              }
              v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, rb), sv), kLog2e);
            } else {
              v = -INFINITY;
            }
            mx = fmaxf(mx, v);
          }
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float mnew = fmaxf(m[half], mx);
      if (mnew > m[half]) {
        const float alpha = exp2f(__fsub_rn(m[half], mnew));
        m[half] = mnew;
        l[half] = __fmul_rn(l[half], alpha);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          o[n][2 * half] = __fmul_rn(o[n][2 * half], alpha);
          o[n][2 * half + 1] = __fmul_rn(o[n][2 * half + 1], alpha);
        }
      }
      if (tile_full_causal) {
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float& v = s[j][2 * half + e];
            v = exp2f(__fsub_rn(v, mnew));
            l[half] = __fadd_rn(l[half], v);
          }
      } else {
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float& v = s[j][2 * half + e];
            v = v == -INFINITY ? 0.f : exp2f(__fsub_rn(v, mnew));
            l[half] = __fadd_rn(l[half], v);
          }
      }
    }

#pragma unroll
    for (int kk = 0; kk < KT; kk += 16) {
      const int j = kk / 8;
      const uint32_t a[4] = {pack_f16(s[j][0], s[j][1]), pack_f16(s[j][2], s[j][3]),
                             pack_f16(s[j + 1][0], s[j + 1][1]), pack_f16(s[j + 1][2], s[j + 1][3])};
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        uint32_t b[2];
        rel_ldmatrix_x2_trans(b, &Vs[kk + (lane & 15)][n * 8]);
        mma_f16(o[n], a, b);
      }
    }
  }

  if (state && !last_win) {
    rel_flash_state<NT>(true, state, nh, h, wrow0, rows, g, t, o, m, l);
    return;
  }
  if constexpr (HD % 32 == 0 && FP8) {  // FP8 caches only: the epilogue is about +54 KB of code an instance
    if (out.q8) {  // option attn_out_q8: the output projection's 8-bit rows, as blocks_stage writes them
      rel_flash_q8_out<NT>(out, o, l, wrow0, rows, h * HD, g, t, gate, ld_gate);
      return;
    }
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float sum = l[half];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    const int row = wrow0 + g + 8 * half;
    if (row >= rows) continue;
    const float inv = sum > 0.f ? 1.f / sum : 0.f;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int d = n * 8 + 2 * t + e;
        float v = o[n][2 * half + e] * inv;
        if (gate) v *= sigm(gate[size_t(row) * ld_gate + h * HD + d]);
        put(out, size_t(row) * ld_out + h * HD + d, size_t(row) * nh * HD + h * HD + d, v);
      }
  }
}

// Bank-conflict-free 16-byte chunk swizzle for HD=128 KV tiles (16 chunks/row).
__device__ __forceinline__ int rel_swz_kv(int r, int c8) { return (c8 ^ (r & 7)) << 3; }

// Interleaved 2-way and 4-way d_rel=16 dot products: identical rounding order to rel_bias_dot16 (w->z->y->x per float4)
// so every bit matches while filling Blackwell's 4-cycle FP32 FMA pipeline with independent chains.
__device__ __forceinline__ void rel_bias_dot16_x2(float4 rq0, float4 rq1, float4 rq2, float4 rq3, float4 b0, float4 b1,
                                                  float4 b2, float4 b3, float4 d0, float4 d1, float4 d2, float4 d3,
                                                  float& o0, float& o1) {
  float r0 = __fmul_rn(rq0.w, b0.w), r1 = __fmul_rn(rq0.w, d0.w);
  r0 = __fmaf_rn(rq0.z, b0.z, r0); r1 = __fmaf_rn(rq0.z, d0.z, r1);
  r0 = __fmaf_rn(rq0.y, b0.y, r0); r1 = __fmaf_rn(rq0.y, d0.y, r1);
  r0 = __fmaf_rn(rq0.x, b0.x, r0); r1 = __fmaf_rn(rq0.x, d0.x, r1);
  r0 = __fmaf_rn(rq1.w, b1.w, r0); r1 = __fmaf_rn(rq1.w, d1.w, r1);
  r0 = __fmaf_rn(rq1.z, b1.z, r0); r1 = __fmaf_rn(rq1.z, d1.z, r1);
  r0 = __fmaf_rn(rq1.y, b1.y, r0); r1 = __fmaf_rn(rq1.y, d1.y, r1);
  r0 = __fmaf_rn(rq1.x, b1.x, r0); r1 = __fmaf_rn(rq1.x, d1.x, r1);
  r0 = __fmaf_rn(rq2.w, b2.w, r0); r1 = __fmaf_rn(rq2.w, d2.w, r1);
  r0 = __fmaf_rn(rq2.z, b2.z, r0); r1 = __fmaf_rn(rq2.z, d2.z, r1);
  r0 = __fmaf_rn(rq2.y, b2.y, r0); r1 = __fmaf_rn(rq2.y, d2.y, r1);
  r0 = __fmaf_rn(rq2.x, b2.x, r0); r1 = __fmaf_rn(rq2.x, d2.x, r1);
  r0 = __fmaf_rn(rq3.w, b3.w, r0); r1 = __fmaf_rn(rq3.w, d3.w, r1);
  r0 = __fmaf_rn(rq3.z, b3.z, r0); r1 = __fmaf_rn(rq3.z, d3.z, r1);
  r0 = __fmaf_rn(rq3.y, b3.y, r0); r1 = __fmaf_rn(rq3.y, d3.y, r1);
  o0 = __fmaf_rn(rq3.x, b3.x, r0); o1 = __fmaf_rn(rq3.x, d3.x, r1);
}

__device__ __forceinline__ void rel_bias_dot16_x4(float4 a0, float4 a1, float4 a2, float4 a3, float4 c0, float4 c1,
                                                  float4 c2, float4 c3, float4 b0, float4 b1, float4 b2, float4 b3,
                                                  float4 d0, float4 d1, float4 d2, float4 d3, float& oa0, float& oa1,
                                                  float& oc0, float& oc1) {
  float r0 = __fmul_rn(a0.w, b0.w), r1 = __fmul_rn(a0.w, d0.w), s0 = __fmul_rn(c0.w, b0.w), s1 = __fmul_rn(c0.w, d0.w);
  r0 = __fmaf_rn(a0.z, b0.z, r0); r1 = __fmaf_rn(a0.z, d0.z, r1); s0 = __fmaf_rn(c0.z, b0.z, s0); s1 = __fmaf_rn(c0.z, d0.z, s1);
  r0 = __fmaf_rn(a0.y, b0.y, r0); r1 = __fmaf_rn(a0.y, d0.y, r1); s0 = __fmaf_rn(c0.y, b0.y, s0); s1 = __fmaf_rn(c0.y, d0.y, s1);
  r0 = __fmaf_rn(a0.x, b0.x, r0); r1 = __fmaf_rn(a0.x, d0.x, r1); s0 = __fmaf_rn(c0.x, b0.x, s0); s1 = __fmaf_rn(c0.x, d0.x, s1);
  r0 = __fmaf_rn(a1.w, b1.w, r0); r1 = __fmaf_rn(a1.w, d1.w, r1); s0 = __fmaf_rn(c1.w, b1.w, s0); s1 = __fmaf_rn(c1.w, d1.w, s1);
  r0 = __fmaf_rn(a1.z, b1.z, r0); r1 = __fmaf_rn(a1.z, d1.z, r1); s0 = __fmaf_rn(c1.z, b1.z, s0); s1 = __fmaf_rn(c1.z, d1.z, s1);
  r0 = __fmaf_rn(a1.y, b1.y, r0); r1 = __fmaf_rn(a1.y, d1.y, r1); s0 = __fmaf_rn(c1.y, b1.y, s0); s1 = __fmaf_rn(c1.y, d1.y, s1);
  r0 = __fmaf_rn(a1.x, b1.x, r0); r1 = __fmaf_rn(a1.x, d1.x, r1); s0 = __fmaf_rn(c1.x, b1.x, s0); s1 = __fmaf_rn(c1.x, d1.x, s1);
  r0 = __fmaf_rn(a2.w, b2.w, r0); r1 = __fmaf_rn(a2.w, d2.w, r1); s0 = __fmaf_rn(c2.w, b2.w, s0); s1 = __fmaf_rn(c2.w, d2.w, s1);
  r0 = __fmaf_rn(a2.z, b2.z, r0); r1 = __fmaf_rn(a2.z, d2.z, r1); s0 = __fmaf_rn(c2.z, b2.z, s0); s1 = __fmaf_rn(c2.z, d2.z, s1);
  r0 = __fmaf_rn(a2.y, b2.y, r0); r1 = __fmaf_rn(a2.y, d2.y, r1); s0 = __fmaf_rn(c2.y, b2.y, s0); s1 = __fmaf_rn(c2.y, d2.y, s1);
  r0 = __fmaf_rn(a2.x, b2.x, r0); r1 = __fmaf_rn(a2.x, d2.x, r1); s0 = __fmaf_rn(c2.x, b2.x, s0); s1 = __fmaf_rn(c2.x, d2.x, s1);
  r0 = __fmaf_rn(a3.w, b3.w, r0); r1 = __fmaf_rn(a3.w, d3.w, r1); s0 = __fmaf_rn(c3.w, b3.w, s0); s1 = __fmaf_rn(c3.w, d3.w, s1);
  r0 = __fmaf_rn(a3.z, b3.z, r0); r1 = __fmaf_rn(a3.z, d3.z, r1); s0 = __fmaf_rn(c3.z, b3.z, s0); s1 = __fmaf_rn(c3.z, d3.z, s1);
  r0 = __fmaf_rn(a3.y, b3.y, r0); r1 = __fmaf_rn(a3.y, d3.y, r1); s0 = __fmaf_rn(c3.y, b3.y, s0); s1 = __fmaf_rn(c3.y, d3.y, s1);
  oa0 = __fmaf_rn(a3.x, b3.x, r0); oa1 = __fmaf_rn(a3.x, d3.x, r1); oc0 = __fmaf_rn(c3.x, b3.x, s0); oc1 = __fmaf_rn(c3.x, d3.x, s1);
}

template <int WARPS>
constexpr size_t rel_flash_hd128_fast_smem(int d_rel, bool rb_stage) {
  constexpr int kRows = WARPS * 16;
  constexpr int kRbRows = kRows + 32;
  const int rs_ld = d_rel > 0 ? ((d_rel + 3) / 4) * 4 : 0;
  constexpr size_t kv_p1 = size_t(WARPS == 8 ? 8 * 32 : 4 * 32) * 128 * sizeof(kv16);  // 64 KiB (W8) or 32 KiB (W4)
  constexpr size_t kv_p2 = size_t(4 * 32) * 128 * sizeof(kv16);                        // 32 KiB
  if (rb_stage) {
    // When rb_stage is active (d_rel == 16), r_q is hoisted to registers during prolog so Rs aliases Ks/Vs.
    // Padded stride kRelRbLd (20 floats) eliminates all SMEM bank conflicts on RBs reads.
    const size_t p2 = kv_p2 + size_t(2 * kRbRows) * kRelRbLd * sizeof(float);
    return kv_p1 > p2 ? kv_p1 : p2;
  }
  return kv_p1 + size_t(kRows) * size_t(rs_ld) * sizeof(float);
}

// Fast HD=128, 1-head-per-block FlashAttention for attn_full_tiles:
// - WARPS=8 (128 Q-rows, 256 threads, 1 CTA/SM, 64 KiB SMEM): full-context prefill. Stages 64 keys (2x32 sub-tiles)
//   per __syncthreads() in Phase 1 to halve barrier overhead and overlap warp softmax with Tensor Core MMA, with
//   1 FP8 chunk/thread interleaved directly inside Q@K^T and P@V.
// - WARPS=4 (64 Q-rows, 128 threads, 2 CTAs/SM, 47 KiB SMEM): SWA (window <= 1024) and short prompts. Hoists r_q into
//   registers so Rs aliases prolog SMEM, leaving room for bank-conflict-free kRelRbLd=20 double-buffered RBs[2],
//   4-way interleaved rel_bias_dot16 inside Q@K^T, and overlapped V dequant inside P@V.
// Produces bit-identical outputs to k_rel_flash_prefill<128, FP8>: a pair's logit and the online softmax round each
// operation on its own as there.  far_on: as k_rel_flash_prefill's; each warp skips the compute of its own 16 rows'
// far tiles while the block's loads and barriers stay as they are.
template <bool FP8, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 4 ? 2 : 1)
    k_rel_flash_prefill_hd128_fast(const float* __restrict__ q, const float* __restrict__ r_q, KvRef kv,
                                   const float* __restrict__ rel_bias, const float* __restrict__ sink, int ld_sink,
                                   const float* __restrict__ gate, int ld_gate, int nh, int nkv, int d_rel,
                                   int rel_extent, int window, int rows, float scale, const DevParams* P, int pos_add,
                                   int k_lo, int k_hi, int first_win, int last_win, float* __restrict__ state, Out out,
                                   int ld_out, int rb_stage, int kv_prefetch, int far_on) {
  static_assert(WARPS == 4 || WARPS == 8);
  pdl_trigger();
  constexpr int HD = 128, KT = 32, NT = HD / 8, ST = KT / 8;
  constexpr int kThreads = WARPS * 32, kRows = WARPS * 16, kRbRows = kRows + KT;
  constexpr int kFp8Chunks = 256 / kThreads;  // 1 for WARPS=8, 2 for WARPS=4
  constexpr bool kStage64 = (WARPS == 8);
  constexpr float kLog2e = 1.4426950408889634f;
  const int rs_ld = d_rel > 0 ? ((d_rel + 3) / 4) * 4 : 0;
  const bool use_rel = d_rel > 0 && rel_extent > 0 && rel_bias != nullptr;
  const bool rb_aligned16 = use_rel && d_rel == 16 && (reinterpret_cast<uintptr_t>(rel_bias) & 15u) == 0;
  const bool stage_rb = rb_stage && rb_aligned16;

  extern __shared__ __align__(16) unsigned char sm_raw[];
  // Prolog layout: Qs_tmp[kRows][128] at offset 0 (<= 32 KiB).
  // If stage_rb (d_rel == 16), Rs_prolog sits at 32 KiB (or 16 KiB for W4) and is hoisted to registers before K-loop.
  // Otherwise Rs persists past Phase 1 KV buffers (64 KiB for W8, 32 KiB for W4).
  constexpr size_t kP1KvBytes = size_t(kStage64 ? 8 * KT : 4 * KT) * HD * sizeof(kv16);
  kv16(*Qs_tmp)[HD] = reinterpret_cast<kv16(*)[HD]>(sm_raw);
  // Phase 1 (WARPS=8 uses 64-key stages: Ks64[2][64][128], Vs64[2][64][128]; WARPS=4 uses 32-key stages).
  kv16(*Ks64)[2 * KT][HD] = reinterpret_cast<kv16(*)[2 * KT][HD]>(sm_raw);
  kv16(*Vs64)[2 * KT][HD] = reinterpret_cast<kv16(*)[2 * KT][HD]>(sm_raw + size_t(4 * KT) * HD * sizeof(kv16));
  // Phase 2 (and WARPS=4 Phase 1): 32-key double-buffered Ks, Vs, and bank-conflict-free RBs[2][kRbRows][kRelRbLd].
  kv16(*Ks)[KT][HD] = reinterpret_cast<kv16(*)[KT][HD]>(sm_raw);
  kv16(*Vs)[KT][HD] = reinterpret_cast<kv16(*)[KT][HD]>(sm_raw + size_t(2 * KT) * HD * sizeof(kv16));
  float(*RBs)[kRbRows][kRelRbLd] =
      reinterpret_cast<float(*)[kRbRows][kRelRbLd]>(sm_raw + size_t(4 * KT) * HD * sizeof(kv16));
  float* Rs = reinterpret_cast<float*>(sm_raw + (stage_rb ? size_t(kRows) * HD * sizeof(kv16) : kP1KvBytes));

  // Schedule longest causal row-blocks first so short blocks fill the tail wave.
  const int h = blockIdx.x;
  const int r0 = int(gridDim.y - 1 - blockIdx.y) * kRows;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int kvh = h / (nh / nkv);
  const int base = P->position + pos_add;
  const int wrow0 = r0 + warp * 16;

  // Stage Q rows into swizzled Qs_tmp (and r_q into Rs when d_rel != 16), then load Q permanently into registers.
  for (int i = tid; i < kRows * (HD / 2); i += kThreads) {
    const int r = i >> 6, c = (i & 63) << 1;
    float2 v = make_float2(0.f, 0.f);
    if (r0 + r < rows) v = *reinterpret_cast<const float2*>(q + (size_t(r0 + r) * nh + h) * HD + c);
    *reinterpret_cast<__half2*>(&Qs_tmp[r][rel_swz_kv(r, c >> 3) + (c & 7)]) = __floats2half2_rn(v.x, v.y);
  }
  if (use_rel && !rb_aligned16) {
    for (int i = tid; i < kRows * d_rel; i += kThreads) {
      const int r = i / d_rel, dm = i - r * d_rel;
      Rs[r * rs_ld + dm] = (r0 + r < rows) ? r_q[(size_t(r0 + r) * nh + h) * d_rel + dm] : 0.f;
    }
  }
  __syncthreads();

  uint32_t q_reg[HD / 16][4];
#pragma unroll
  for (int kk = 0; kk < HD; kk += 16) {
    const int qr = warp * 16 + (lane & 15);
    const int qc8 = (kk >> 3) + (lane >> 4);
    ldmatrix_x4(q_reg[kk / 16], &Qs_tmp[qr][rel_swz_kv(qr, qc8)]);
  }
  __syncthreads();

  const int last_row = min(rows, r0 + kRows) - 1;
  const int w_first = window > 0 ? max(0, base + r0 - window + 1) : 0;
  // This warp's first key after its far key tiles; the block's first tile is its first group's.
  const int far_k = far_on ? rel_far_keys(base, wrow0, rel_extent, KT) : 0;
  const int kstart = max(max(k_lo, w_first & ~(KT - 1)), far_on ? rel_far_keys(base, r0, rel_extent, KT) : 0);
  const int kwin = min(base + last_row + 1, k_hi);
  const int n_tiles = kstart < kwin ? (kwin - kstart + KT - 1) / KT : 0;

  // Leading tiles where every row in the CTA is strictly causal, inside window, and beyond rel_extent (zero bias/mask).
  // far_on: none (the far kernel took the first group's, and kstart ends within a tile of plain_k_limit), so every
  // tile goes through compute_general_tile, which skips a warp's own far tiles.
  const int plain_k_limit = min(kwin, base + r0 + 1 - (use_rel ? rel_extent : 0));
  const int n_plain_raw =
      (window <= 0 && !far_on && plain_k_limit > kstart) ? min(n_tiles, (plain_k_limit - kstart) / KT) : 0;
  const int n_plain = kStage64 ? (n_plain_raw & ~1) : n_plain_raw;

  float o[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m[2] = {0.f, 0.f};
  float l[2] = {t == 0 ? 1.f : 0.f, t == 0 ? 1.f : 0.f};
  if (state && (far_on ? far_k > 0 : !first_win)) rel_flash_state<NT>(false, state, nh, h, wrow0, rows, g, t, o, m, l);

  float sv_half[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = wrow0 + g + 8 * half;
    sv_half[half] = row < rows ? sink[size_t(row) * ld_sink + h] : 0.f;
  }

  auto load_rb_tile = [&](int k0, int buf) {
    if (!stage_rb) return;
    const int d_lo = base + r0 - (k0 + KT - 1);
    if (d_lo >= rel_extent || d_lo + kRows + KT - 2 < 0) return;
    for (int i = tid; i < (kRows + KT - 1) * 4; i += kThreads) {
      const int dd = i >> 2, c4 = i & 3, dist = d_lo + dd;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (dist >= 0 && dist < rel_extent)
        v = __ldg(reinterpret_cast<const float4*>(rel_bias + size_t(dist) * 16) + c4);
      *reinterpret_cast<float4*>(&RBs[buf][dd][c4 << 2]) = v;
    }
  };

  // Pipelined P@V with 2-stage ldmatrix_x2_trans register double-buffering (zero SMEM load stalls).
  auto compute_pv_ptr = [&](const kv16 (*V_tile)[HD], const float (&s)[ST][4]) {
#pragma unroll
    for (int kk = 0; kk < KT; kk += 16) {
      const int j = kk / 8;
      const uint32_t a[4] = {pack_f16(s[j][0], s[j][1]), pack_f16(s[j][2], s[j][3]),
                             pack_f16(s[j + 1][0], s[j + 1][1]), pack_f16(s[j + 1][2], s[j + 1][3])};
      const int vr = kk + (lane & 15);
      uint32_t b_cur[2], b_nxt[2];
      rel_ldmatrix_x2_trans(b_cur, &V_tile[vr][rel_swz_kv(vr, 0)]);
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        if (n + 1 < NT) rel_ldmatrix_x2_trans(b_nxt, &V_tile[vr][rel_swz_kv(vr, n + 1)]);
        mma_f16(o[n], a, b_cur);
        b_cur[0] = b_nxt[0];
        b_cur[1] = b_nxt[1];
      }
    }
  };

  // Pipelined Q@K^T: preload all 4 K-fragments for the next kk step before issuing MMAs.
  auto compute_qk_ptr = [&](const kv16 (*K_tile)[HD], float (&s)[ST][4]) {
#pragma unroll
    for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
    uint32_t b_cur[ST][2];
#pragma unroll
    for (int j = 0; j < ST; ++j) {
      const int kr = j * 8 + (lane & 7);
      const int kc8 = (lane >> 3) & 1;
      ldmatrix_x2(b_cur[j], &K_tile[kr][rel_swz_kv(kr, kc8)]);
    }
#pragma unroll
    for (int kk = 0; kk < HD; kk += 16) {
      uint32_t b_nxt[ST][2];
      if (kk + 16 < HD) {
#pragma unroll
        for (int j = 0; j < ST; ++j) {
          const int kr = j * 8 + (lane & 7);
          const int kc8 = ((kk + 16) >> 3) + ((lane >> 3) & 1);
          ldmatrix_x2(b_nxt[j], &K_tile[kr][rel_swz_kv(kr, kc8)]);
        }
      }
#pragma unroll
      for (int j = 0; j < ST; ++j) mma_f16(s[j], q_reg[kk / 16], b_cur[j]);
      if (kk + 16 < HD) {
#pragma unroll
        for (int j = 0; j < ST; ++j) b_cur[j][0] = b_nxt[j][0], b_cur[j][1] = b_nxt[j][1];
      }
    }
  };

  auto compute_plain_subtile = [&](const kv16 (*K_tile)[HD], const kv16 (*V_tile)[HD]) {
    if (wrow0 >= rows) return;
    float s[ST][4];
    compute_qk_ptr(K_tile, s);
    float mx_h[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const float sv = sv_half[half];
#pragma unroll
      for (int j = 0; j < ST; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& v = s[j][2 * half + e];
          v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, 0.f), sv), kLog2e);
          mx_h[half] = fmaxf(mx_h[half], v);
        }
      mx_h[half] = fmaxf(mx_h[half], __shfl_xor_sync(0xffffffffu, mx_h[half], 1));
      mx_h[half] = fmaxf(mx_h[half], __shfl_xor_sync(0xffffffffu, mx_h[half], 2));
    }
    float mnew_h[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const float mnew = fmaxf(m[half], mx_h[half]);
      mnew_h[half] = mnew;
      if (mnew > m[half]) {
        const float alpha = exp2f(__fsub_rn(m[half], mnew));
        m[half] = mnew;
        l[half] = __fmul_rn(l[half], alpha);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          o[n][2 * half] = __fmul_rn(o[n][2 * half], alpha);
          o[n][2 * half + 1] = __fmul_rn(o[n][2 * half + 1], alpha);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < ST; ++j) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        s[j][e] = exp2f(__fsub_rn(s[j][e], mnew_h[0]));
        l[0] = __fadd_rn(l[0], s[j][e]);
        s[j][2 + e] = exp2f(__fsub_rn(s[j][2 + e], mnew_h[1]));
        l[1] = __fadd_rn(l[1], s[j][2 + e]);
      }
    }
    compute_pv_ptr(V_tile, s);
  };

  auto compute_general_tile = [&](int k0, int buf, float4 rq0_0, float4 rq1_0, float4 rq2_0, float4 rq3_0,
                                  float4 rq0_1, float4 rq1_1, float4 rq2_1, float4 rq3_1) {
    if (wrow0 >= rows || k0 < far_k || base + wrow0 + 15 < k0 ||
        (window > 0 && k0 + KT - 1 < base + wrow0 - window + 1))
      return;
    const int d_lo = base + r0 - (k0 + KT - 1);
    const int q_lo = base + wrow0, q_hi = base + min(wrow0 + 15, rows - 1);
    const bool full = k0 + KT - 1 <= q_lo && k0 + KT - 1 < kwin && (window <= 0 || k0 >= q_hi - window + 1);
    const bool full_bias = full && use_rel && stage_rb && q_hi - k0 < rel_extent;
    const bool full_plain = full && (!use_rel || q_lo - (k0 + KT - 1) >= rel_extent);

    float s[ST][4];
    compute_qk_ptr(Ks[buf], s);
    float mx_h[2] = {-INFINITY, -INFINITY};
    bool tile_full_causal = full;

    if (full_bias) {
      // Bank-conflict-free RBs[buf][dd][0..15] (stride kRelRbLd=20) with 4-way interleaved rel_bias_dot16_x4
      // sharing RBs loads across half=0 and half=1 (-37.5% SMEM loads, 4x FMA ILP, zero rb_acc regs).
      const int dd_hi = (base + wrow0 + g + 8) - d_lo - k0 - 2 * t;
#pragma unroll
      for (int step = 0; step <= ST; ++step) {
        const int dd0 = dd_hi - step * 8;
        const int dd1 = dd0 - 1;
        const float* rb0p = RBs[buf][dd0];
        const float* rb1p = RBs[buf][dd1];
        const float4 p0 = *reinterpret_cast<const float4*>(rb0p);
        const float4 p1 = *reinterpret_cast<const float4*>(rb0p + 4);
        const float4 p2 = *reinterpret_cast<const float4*>(rb0p + 8);
        const float4 p3 = *reinterpret_cast<const float4*>(rb0p + 12);
        const float4 q0 = *reinterpret_cast<const float4*>(rb1p);
        const float4 q1 = *reinterpret_cast<const float4*>(rb1p + 4);
        const float4 q2 = *reinterpret_cast<const float4*>(rb1p + 8);
        const float4 q3 = *reinterpret_cast<const float4*>(rb1p + 12);
        if (step == 0) {
          float b10, b11;
          rel_bias_dot16_x2(rq0_1, rq1_1, rq2_1, rq3_1, p0, p1, p2, p3, q0, q1, q2, q3, b10, b11);
          s[0][2] = __fmul_rn(__fsub_rn(__fmaf_rn(s[0][2], scale, b10), sv_half[1]), kLog2e);
          s[0][3] = __fmul_rn(__fsub_rn(__fmaf_rn(s[0][3], scale, b11), sv_half[1]), kLog2e);
          mx_h[1] = fmaxf(mx_h[1], fmaxf(s[0][2], s[0][3]));
        } else if (step < ST) {
          float b10, b11, b00, b01;
          rel_bias_dot16_x4(rq0_1, rq1_1, rq2_1, rq3_1, rq0_0, rq1_0, rq2_0, rq3_0, p0, p1, p2, p3, q0, q1, q2, q3,
                            b10, b11, b00, b01);
          s[step][2] = __fmul_rn(__fsub_rn(__fmaf_rn(s[step][2], scale, b10), sv_half[1]), kLog2e);
          s[step][3] = __fmul_rn(__fsub_rn(__fmaf_rn(s[step][3], scale, b11), sv_half[1]), kLog2e);
          mx_h[1] = fmaxf(mx_h[1], fmaxf(s[step][2], s[step][3]));
          s[step - 1][0] = __fmul_rn(__fsub_rn(__fmaf_rn(s[step - 1][0], scale, b00), sv_half[0]), kLog2e);
          s[step - 1][1] = __fmul_rn(__fsub_rn(__fmaf_rn(s[step - 1][1], scale, b01), sv_half[0]), kLog2e);
          mx_h[0] = fmaxf(mx_h[0], fmaxf(s[step - 1][0], s[step - 1][1]));
        } else {
          float b00, b01;
          rel_bias_dot16_x2(rq0_0, rq1_0, rq2_0, rq3_0, p0, p1, p2, p3, q0, q1, q2, q3, b00, b01);
          s[ST - 1][0] = __fmul_rn(__fsub_rn(__fmaf_rn(s[ST - 1][0], scale, b00), sv_half[0]), kLog2e);
          s[ST - 1][1] = __fmul_rn(__fsub_rn(__fmaf_rn(s[ST - 1][1], scale, b01), sv_half[0]), kLog2e);
          mx_h[0] = fmaxf(mx_h[0], fmaxf(s[ST - 1][0], s[ST - 1][1]));
        }
      }
    } else {
      const bool tile_has_rel =
          use_rel && (base + wrow0) < (k0 + KT - 1 + rel_extent) && (base + wrow0 + 15) >= k0;
      tile_full_causal =
          (k0 >= (window > 0 ? max(0, q_hi - window + 1) : 0)) && (k0 + KT - 1 <= q_lo) && (k0 + KT <= kwin);
      if ((tile_full_causal && !tile_has_rel) || full_plain) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const float sv = sv_half[half];
#pragma unroll
          for (int j = 0; j < ST; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              float& v = s[j][2 * half + e];
              v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, 0.f), sv), kLog2e);
              mx_h[half] = fmaxf(mx_h[half], v);
            }
        }
      } else {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int row = wrow0 + g + 8 * half, qpos = base + row;
          const int row_first = window > 0 ? max(0, qpos - window + 1) : 0;
          const float sv = sv_half[half];
          const float* rq_ptr = tile_has_rel ? &Rs[(warp * 16 + g + 8 * half) * rs_ld] : nullptr;
          const float4 r0_v = half == 0 ? rq0_0 : rq0_1, r1_v = half == 0 ? rq1_0 : rq1_1;
          const float4 r2_v = half == 0 ? rq2_0 : rq2_1, r3_v = half == 0 ? rq3_0 : rq3_1;
#pragma unroll
          for (int j = 0; j < ST; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int key = k0 + j * 8 + 2 * t + e;
              float& v = s[j][2 * half + e];
              if (tile_full_causal || (row < rows && key >= row_first && key <= qpos && key < kwin)) {
                float rb = 0.f;
                if (tile_has_rel && row < rows) {
                  const int dist = qpos - key;
                  if (dist >= 0 && dist < rel_extent) {
                    const float* br = rel_bias + size_t(dist) * d_rel;
                    if (rb_aligned16) {
                      float4 b0, b1, b2, b3;
                      if (stage_rb) {
                        const float* rbp = RBs[buf][dist - d_lo];
                        b0 = *reinterpret_cast<const float4*>(rbp);
                        b1 = *reinterpret_cast<const float4*>(rbp + 4);
                        b2 = *reinterpret_cast<const float4*>(rbp + 8);
                        b3 = *reinterpret_cast<const float4*>(rbp + 12);
                      } else {
                        b0 = __ldg(reinterpret_cast<const float4*>(br));
                        b1 = __ldg(reinterpret_cast<const float4*>(br + 4));
                        b2 = __ldg(reinterpret_cast<const float4*>(br + 8));
                        b3 = __ldg(reinterpret_cast<const float4*>(br + 12));
                      }
                      rb = rel_bias_dot16(r0_v, r1_v, r2_v, r3_v, b0, b1, b2, b3);
                    } else {
                      for (int dm = 0; dm < d_rel; ++dm) rb = __fmaf_rn(rq_ptr[dm], __ldg(br + dm), rb);
                    }
                  }
                }
                v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, rb), sv), kLog2e);
              } else {
                v = -INFINITY;
              }
              mx_h[half] = fmaxf(mx_h[half], v);
            }
        }
      }
    }

#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float mx = mx_h[half];
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float mnew = fmaxf(m[half], mx);
      if (mnew > m[half]) {
        const float alpha = exp2f(__fsub_rn(m[half], mnew));
        m[half] = mnew;
        l[half] = __fmul_rn(l[half], alpha);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          o[n][2 * half] = __fmul_rn(o[n][2 * half], alpha);
          o[n][2 * half + 1] = __fmul_rn(o[n][2 * half + 1], alpha);
        }
      }
      if (tile_full_causal) {
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float& v = s[j][2 * half + e];
            v = exp2f(__fsub_rn(v, mnew));
            l[half] = __fadd_rn(l[half], v);
          }
      } else {
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float& v = s[j][2 * half + e];
            v = v == -INFINITY ? 0.f : exp2f(__fsub_rn(v, mnew));
            l[half] = __fadd_rn(l[half], v);
          }
      }
    }

    compute_pv_ptr(Vs[buf], s);
  };

  auto load_rq_global = [&](float4& a0, float4& a1, float4& a2, float4& a3, float4& b0, float4& b1, float4& b2,
                            float4& b3) {
    a0 = a1 = a2 = a3 = b0 = b1 = b2 = b3 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (!rb_aligned16) return;
    const int row0 = wrow0 + g, row1 = wrow0 + g + 8;
    const bool r_al16 = (reinterpret_cast<uintptr_t>(r_q) & 15u) == 0;
    auto ld4 = [&](const float* p, float4& v0, float4& v1, float4& v2, float4& v3) {
      if (r_al16) {
        v0 = __ldg(reinterpret_cast<const float4*>(p));
        v1 = __ldg(reinterpret_cast<const float4*>(p + 4));
        v2 = __ldg(reinterpret_cast<const float4*>(p + 8));
        v3 = __ldg(reinterpret_cast<const float4*>(p + 12));
      } else {
        v0 = make_float4(p[0], p[1], p[2], p[3]);
        v1 = make_float4(p[4], p[5], p[6], p[7]);
        v2 = make_float4(p[8], p[9], p[10], p[11]);
        v3 = make_float4(p[12], p[13], p[14], p[15]);
      }
    };
    if (row0 < rows) ld4(r_q + (size_t(row0) * nh + h) * 16, a0, a1, a2, a3);
    if (row1 < rows) ld4(r_q + (size_t(row1) * nh + h) * 16, b0, b1, b2, b3);
  };

  if (n_tiles > 0) {
    if constexpr (FP8) {
      // 16-byte FP8 chunks: 256 chunks / kThreads (1 chunk/thread for WARPS=8, 2 for WARPS=4).
      struct Fp8Chunk16 {
        uint4 k, v;
        float ks, vs;
        bool ok_k, ok_v;
      };
      auto fetch_fp8_k = [&](int k0, Fp8Chunk16 (&c)[kFp8Chunks], bool unchecked) {
#pragma unroll
        for (int u = 0; u < kFp8Chunks; ++u) {
          const int i = tid + u * kThreads;
          const int r = i >> 3, col = (i & 7) << 4, pos = k0 + r;
          const bool ok = unchecked || (pos >= w_first && pos < kwin);
          c[u].ok_k = ok;
          if (ok) {
            const int cell = kv.slot_of(pos);
            const size_t at = (size_t(cell) * nkv + kvh) * HD + col;
            c[u].k = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.k) + at);
            c[u].ks = kv.kscales(cell)[size_t(cell) * nkv + kvh];
          }
        }
      };
      auto fetch_fp8_v = [&](int k0, Fp8Chunk16 (&c)[kFp8Chunks], bool unchecked) {
#pragma unroll
        for (int u = 0; u < kFp8Chunks; ++u) {
          const int i = tid + u * kThreads;
          const int r = i >> 3, col = (i & 7) << 4, pos = k0 + r;
          const bool ok = unchecked || (pos >= w_first && pos < kwin);
          c[u].ok_v = ok;
          if (ok) {
            const int cell = kv.slot_of(pos);
            const size_t at = (size_t(cell) * nkv + kvh) * HD + col;
            c[u].v = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.v) + at);
            c[u].vs = kv.vscales(cell)[size_t(cell) * nkv + kvh];
          }
        }
      };
      auto fetch_fp8 = [&](int k0, Fp8Chunk16 (&c)[kFp8Chunks], bool unchecked) {
#pragma unroll
        for (int u = 0; u < kFp8Chunks; ++u) {
          const int i = tid + u * kThreads;
          const int r = i >> 3, col = (i & 7) << 4, pos = k0 + r;
          const bool ok = unchecked || (pos >= w_first && pos < kwin);
          c[u].ok_k = ok;
          c[u].ok_v = ok;
          if (ok) {
            const int cell = kv.slot_of(pos);
            const size_t at = (size_t(cell) * nkv + kvh) * HD + col;
            c[u].k = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.k) + at);
            c[u].v = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.v) + at);
            c[u].ks = kv.kscales(cell)[size_t(cell) * nkv + kvh];
            c[u].vs = kv.vscales(cell)[size_t(cell) * nkv + kvh];
          }
        }
      };
      auto store_fp8_k_dst = [&](kv16 (*K_dst)[HD], const Fp8Chunk16 (&c)[kFp8Chunks], bool unchecked, int part) {
#pragma unroll
        for (int u = 0; u < kFp8Chunks; ++u) {
          const int i = tid + u * kThreads;
          const int r = i >> 3, c8_0 = (i & 7) << 1;
          uint4 kb = make_uint4(0, 0, 0, 0);
          if (unchecked || c[u].ok_k) {
            const float ksc = c[u].ks;
            float kf[8];
            if (part == 0) {
              e4m3x4_to_float(c[u].k.x, kf);
              e4m3x4_to_float(c[u].k.y, kf + 4);
            } else {
              e4m3x4_to_float(c[u].k.z, kf);
              e4m3x4_to_float(c[u].k.w, kf + 4);
            }
            kb = make_uint4(pack_f16(kf[0] * ksc, kf[1] * ksc), pack_f16(kf[2] * ksc, kf[3] * ksc),
                            pack_f16(kf[4] * ksc, kf[5] * ksc), pack_f16(kf[6] * ksc, kf[7] * ksc));
          }
          *reinterpret_cast<uint4*>(&K_dst[r][rel_swz_kv(r, c8_0 + part)]) = kb;
        }
      };
      auto store_fp8_v_dst = [&](kv16 (*V_dst)[HD], const Fp8Chunk16 (&c)[kFp8Chunks], bool unchecked, int part) {
#pragma unroll
        for (int u = 0; u < kFp8Chunks; ++u) {
          const int i = tid + u * kThreads;
          const int r = i >> 3, c8_0 = (i & 7) << 1;
          uint4 vb = make_uint4(0, 0, 0, 0);
          if (unchecked || c[u].ok_v) {
            const float vsc = c[u].vs;
            float vf[8];
            if (part == 0) {
              e4m3x4_to_float(c[u].v.x, vf);
              e4m3x4_to_float(c[u].v.y, vf + 4);
            } else {
              e4m3x4_to_float(c[u].v.z, vf);
              e4m3x4_to_float(c[u].v.w, vf + 4);
            }
            vb = make_uint4(pack_f16(vf[0] * vsc, vf[1] * vsc), pack_f16(vf[2] * vsc, vf[3] * vsc),
                            pack_f16(vf[4] * vsc, vf[5] * vsc), pack_f16(vf[6] * vsc, vf[7] * vsc));
          }
          *reinterpret_cast<uint4*>(&V_dst[r][rel_swz_kv(r, c8_0 + part)]) = vb;
        }
      };
      auto store_fp8_dst = [&](kv16 (*K_dst)[HD], kv16 (*V_dst)[HD], const Fp8Chunk16 (&c)[kFp8Chunks], bool unchecked) {
        store_fp8_k_dst(K_dst, c, unchecked, 0);
        store_fp8_k_dst(K_dst, c, unchecked, 1);
        store_fp8_v_dst(V_dst, c, unchecked, 0);
        store_fp8_v_dst(V_dst, c, unchecked, 1);
      };

      // Phase 1: unmasked plain tiles (zero bias/RBs/Rs/masking), interleaving next tile's FP8 K/V dequant &
      // prefetch directly inside Q@K^T and P@V Tensor Core MMA loops.
      if (n_plain > 0) {
        auto run_plain_step = [&](const kv16 (*K_cur)[HD], const kv16 (*V_cur)[HD], kv16 (*K_nxt)[HD],
                                  kv16 (*V_nxt)[HD], Fp8Chunk16 (&c)[kFp8Chunks], bool do_store, bool do_fetch,
                                  int fetch_k0) {
          if (wrow0 < rows) {
            float s[ST][4];
#pragma unroll
            for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
            uint32_t b_cur[ST][2];
#pragma unroll
            for (int j = 0; j < ST; ++j) {
              const int kr = j * 8 + (lane & 7);
              const int kc8 = (lane >> 3) & 1;
              ldmatrix_x2(b_cur[j], &K_cur[kr][rel_swz_kv(kr, kc8)]);
            }
#pragma unroll
            for (int kk = 0; kk < HD; kk += 16) {
              uint32_t b_nxt[ST][2];
              if (kk + 16 < HD) {
#pragma unroll
                for (int j = 0; j < ST; ++j) {
                  const int kr = j * 8 + (lane & 7);
                  const int kc8 = ((kk + 16) >> 3) + ((lane >> 3) & 1);
                  ldmatrix_x2(b_nxt[j], &K_cur[kr][rel_swz_kv(kr, kc8)]);
                }
              }
#pragma unroll
              for (int j = 0; j < ST; ++j) mma_f16(s[j], q_reg[kk / 16], b_cur[j]);
              if (do_store) {
                if (kk == 0) store_fp8_k_dst(K_nxt, c, true, 0);
                else if (kk == 32) store_fp8_k_dst(K_nxt, c, true, 1);
                else if (kk == 64 && do_fetch) fetch_fp8_k(fetch_k0, c, true);
              }
              if (kk + 16 < HD) {
#pragma unroll
                for (int j = 0; j < ST; ++j) b_cur[j][0] = b_nxt[j][0], b_cur[j][1] = b_nxt[j][1];
              }
            }

            float mx_h[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int half = 0; half < 2; ++half) {
              const float sv = sv_half[half];
#pragma unroll
              for (int j = 0; j < ST; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                  float& v = s[j][2 * half + e];
                  v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, 0.f), sv), kLog2e);
                  mx_h[half] = fmaxf(mx_h[half], v);
                }
              mx_h[half] = fmaxf(mx_h[half], __shfl_xor_sync(0xffffffffu, mx_h[half], 1));
              mx_h[half] = fmaxf(mx_h[half], __shfl_xor_sync(0xffffffffu, mx_h[half], 2));
            }
            float mnew_h[2];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
              const float mnew = fmaxf(m[half], mx_h[half]);
              mnew_h[half] = mnew;
              if (mnew > m[half]) {
                const float alpha = exp2f(__fsub_rn(m[half], mnew));
                m[half] = mnew;
                l[half] = __fmul_rn(l[half], alpha);
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                  o[n][2 * half] = __fmul_rn(o[n][2 * half], alpha);
                  o[n][2 * half + 1] = __fmul_rn(o[n][2 * half + 1], alpha);
                }
              }
            }
#pragma unroll
            for (int j = 0; j < ST; ++j) {
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                s[j][e] = exp2f(__fsub_rn(s[j][e], mnew_h[0]));
                l[0] = __fadd_rn(l[0], s[j][e]);
                s[j][2 + e] = exp2f(__fsub_rn(s[j][2 + e], mnew_h[1]));
                l[1] = __fadd_rn(l[1], s[j][2 + e]);
              }
            }

#pragma unroll
            for (int kk = 0; kk < KT; kk += 16) {
              const int j = kk / 8;
              const uint32_t a[4] = {pack_f16(s[j][0], s[j][1]), pack_f16(s[j][2], s[j][3]),
                                     pack_f16(s[j + 1][0], s[j + 1][1]), pack_f16(s[j + 1][2], s[j + 1][3])};
              const int vr = kk + (lane & 15);
              uint32_t vb_cur[2], vb_nxt[2];
              rel_ldmatrix_x2_trans(vb_cur, &V_cur[vr][rel_swz_kv(vr, 0)]);
#pragma unroll
              for (int n = 0; n < NT; ++n) {
                if (n + 1 < NT) rel_ldmatrix_x2_trans(vb_nxt, &V_cur[vr][rel_swz_kv(vr, n + 1)]);
                mma_f16(o[n], a, vb_cur);
                if (do_store) {
                  if (kk == 0 && n == 0) store_fp8_v_dst(V_nxt, c, true, 0);
                  else if (kk == 0 && n == 8) store_fp8_v_dst(V_nxt, c, true, 1);
                  else if (kk == 16 && n == 0 && do_fetch) fetch_fp8_v(fetch_k0, c, true);
                }
                vb_cur[0] = vb_nxt[0];
                vb_cur[1] = vb_nxt[1];
              }
            }
          } else if (do_store) {
            store_fp8_dst(K_nxt, V_nxt, c, true);
            if (do_fetch) fetch_fp8(fetch_k0, c, true);
          }
        };

        if constexpr (kStage64) {
          // 64-key stages (2x32 sub-tiles per __syncthreads()): halves barrier stalls and allows warps to overlap
          // softmax/SFU with Tensor Core MMA across sub-tiles 0 and 1.
          const int n_pairs = n_plain >> 1;
          Fp8Chunk16 cur_c[kFp8Chunks];
          fetch_fp8(kstart, cur_c, true);
          store_fp8_dst(Ks64[0], Vs64[0], cur_c, true);
          fetch_fp8(kstart + KT, cur_c, true);
          store_fp8_dst(Ks64[0] + KT, Vs64[0] + KT, cur_c, true);
          if (kv_prefetch && n_pairs > 1) fetch_fp8(kstart + 2 * KT, cur_c, true);
          __syncthreads();

          for (int pi = 0; pi < n_pairs; ++pi) {
            const int buf = pi & 1, next = buf ^ 1;
            const int k0 = kstart + (pi * 2) * KT;
            const bool has_next = (pi + 1 < n_pairs);
            if (has_next && !kv_prefetch) fetch_fp8(k0 + 2 * KT, cur_c, true);
            // Sub-tile 0: stores next stage's first 32 keys, then prefetches next stage's second 32 keys.
            run_plain_step(Ks64[buf], Vs64[buf], Ks64[next], Vs64[next], cur_c, has_next, kv_prefetch && has_next,
                           k0 + 3 * KT);
            if (has_next && !kv_prefetch) fetch_fp8(k0 + 3 * KT, cur_c, true);
            // Sub-tile 1: stores next stage's second 32 keys, then prefetches stage pi+2's first 32 keys.
            run_plain_step(Ks64[buf] + KT, Vs64[buf] + KT, Ks64[next] + KT, Vs64[next] + KT, cur_c, has_next,
                           kv_prefetch && (pi + 2 < n_pairs), k0 + 4 * KT);
            if (has_next) __syncthreads();
          }
          if (n_plain < n_tiles) __syncthreads();  // cleanly release Ks64/Vs64 before Phase 2 aliases RBs
        } else {
          Fp8Chunk16 cur_c[kFp8Chunks];
          fetch_fp8(kstart, cur_c, true);
          store_fp8_dst(Ks[0], Vs[0], cur_c, true);
          if (kv_prefetch && n_plain > 1) fetch_fp8(kstart + KT, cur_c, true);
          __syncthreads();
          for (int ti = 0; ti < n_plain; ++ti) {
            const int buf = ti & 1, next = buf ^ 1, k0 = kstart + ti * KT;
            const bool has_next = (ti + 1 < n_plain);
            if (has_next && !kv_prefetch) fetch_fp8(k0 + KT, cur_c, true);
            run_plain_step(Ks[buf], Vs[buf], Ks[next], Vs[next], cur_c, has_next, kv_prefetch && (ti + 2 < n_plain),
                           k0 + 2 * KT);
            if (has_next) __syncthreads();
          }
          if (n_plain < n_tiles) __syncthreads();
        }
      }

      if (n_plain < n_tiles) {
        // Phase 2: biased and/or causal/window tiles (and all tiles for SWA).
        float4 rq0_0, rq1_0, rq2_0, rq3_0, rq0_1, rq1_1, rq2_1, rq3_1;
        load_rq_global(rq0_0, rq1_0, rq2_0, rq3_0, rq0_1, rq1_1, rq2_1, rq3_1);
        Fp8Chunk16 cur_c[kFp8Chunks];
        const int p2_start = kstart + n_plain * KT;
        const int p2_tiles = n_tiles - n_plain;
        fetch_fp8(p2_start, cur_c, false);
        store_fp8_dst(Ks[0], Vs[0], cur_c, false);
        load_rb_tile(p2_start, 0);
        if (kv_prefetch && p2_tiles > 1) fetch_fp8(p2_start + KT, cur_c, false);
        __syncthreads();

        for (int ti = 0; ti < p2_tiles; ++ti) {
          const int buf = ti & 1, next = buf ^ 1, k0 = p2_start + ti * KT;
          const bool has_next = (ti + 1 < p2_tiles);
          if (has_next) {
            if (!kv_prefetch) fetch_fp8(k0 + KT, cur_c, false);
            store_fp8_dst(Ks[next], Vs[next], cur_c, false);
            load_rb_tile(k0 + KT, next);
            if (kv_prefetch && ti + 2 < p2_tiles) fetch_fp8(k0 + 2 * KT, cur_c, false);
          }
          compute_general_tile(k0, buf, rq0_0, rq1_0, rq2_0, rq3_0, rq0_1, rq1_1, rq2_1, rq3_1);
          if (has_next) __syncthreads();
        }
      }
    } else {
      const kv16* Kc = static_cast<const kv16*>(kv.k);
      const kv16* Vc = static_cast<const kv16*>(kv.v);
      auto issue_kv16_dst = [&](kv16 (*K_dst)[HD], kv16 (*V_dst)[HD], int k0) {
        for (int i = tid; i < KT * (HD / 8); i += kThreads) {
          const int r = i >> 4, c8 = i & 15, pos = k0 + r;
          const bool ok = pos >= w_first && pos < kwin;
          const int cell = ok ? kv.slot_of(pos) : 0;
          const size_t at = (size_t(cell) * nkv + kvh) * HD + (c8 << 3);
          cp_async16(&K_dst[r][rel_swz_kv(r, c8)], Kc + at, ok);
          cp_async16(&V_dst[r][rel_swz_kv(r, c8)], Vc + at, ok);
        }
        cp_async_commit();
      };
      if (n_plain > 0) {
        if constexpr (kStage64) {
          const int n_pairs = n_plain >> 1;
          issue_kv16_dst(Ks64[0], Vs64[0], kstart);
          issue_kv16_dst(Ks64[0] + KT, Vs64[0] + KT, kstart + KT);
          cp_async_wait<0>();
          __syncthreads();
          for (int pi = 0; pi < n_pairs; ++pi) {
            const int buf = pi & 1, next = buf ^ 1, k0 = kstart + (pi * 2) * KT;
            if (pi + 1 < n_pairs) {
              issue_kv16_dst(Ks64[next], Vs64[next], k0 + 2 * KT);
              issue_kv16_dst(Ks64[next] + KT, Vs64[next] + KT, k0 + 3 * KT);
            }
            compute_plain_subtile(Ks64[buf], Vs64[buf]);
            compute_plain_subtile(Ks64[buf] + KT, Vs64[buf] + KT);
            if (pi + 1 < n_pairs) {
              cp_async_wait<0>();
              __syncthreads();
            }
          }
          if (n_plain < n_tiles) __syncthreads();
        } else {
          issue_kv16_dst(Ks[0], Vs[0], kstart);
          cp_async_wait<0>();
          __syncthreads();
          for (int ti = 0; ti < n_plain; ++ti) {
            const int buf = ti & 1, next = buf ^ 1, k0 = kstart + ti * KT;
            if (ti + 1 < n_plain) issue_kv16_dst(Ks[next], Vs[next], k0 + KT);
            compute_plain_subtile(Ks[buf], Vs[buf]);
            if (ti + 1 < n_plain) {
              cp_async_wait<0>();
              __syncthreads();
            }
          }
          if (n_plain < n_tiles) __syncthreads();
        }
      }
      if (n_plain < n_tiles) {
        float4 rq0_0, rq1_0, rq2_0, rq3_0, rq0_1, rq1_1, rq2_1, rq3_1;
        load_rq_global(rq0_0, rq1_0, rq2_0, rq3_0, rq0_1, rq1_1, rq2_1, rq3_1);
        const int p2_start = kstart + n_plain * KT;
        const int p2_tiles = n_tiles - n_plain;
        issue_kv16_dst(Ks[0], Vs[0], p2_start);
        load_rb_tile(p2_start, 0);
        cp_async_wait<0>();
        __syncthreads();
        for (int ti = 0; ti < p2_tiles; ++ti) {
          const int buf = ti & 1, next = buf ^ 1, k0 = p2_start + ti * KT;
          if (ti + 1 < p2_tiles) {
            issue_kv16_dst(Ks[next], Vs[next], k0 + KT);
            load_rb_tile(k0 + KT, next);
          }
          compute_general_tile(k0, buf, rq0_0, rq1_0, rq2_0, rq3_0, rq0_1, rq1_1, rq2_1, rq3_1);
          if (ti + 1 < p2_tiles) {
            cp_async_wait<0>();
            __syncthreads();
          }
        }
      }
    }
  }

  if (state && !last_win) {
    rel_flash_state<NT>(true, state, nh, h, wrow0, rows, g, t, o, m, l);
    return;
  }
  if constexpr (FP8) {
    if (out.q8) {
      rel_flash_q8_out<NT>(out, o, l, wrow0, rows, h * HD, g, t, gate, ld_gate);
      return;
    }
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float sum = l[half];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    const int row = wrow0 + g + 8 * half;
    if (row >= rows) continue;
    const float inv = sum > 0.f ? 1.f / sum : 0.f;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int d = n * 8 + 2 * t + e;
        float v = o[n][2 * half + e] * inv;
        if (gate) v *= sigm(gate[size_t(row) * ld_gate + h * HD + d]);
        put(out, size_t(row) * ld_out + h * HD + d, size_t(row) * nh * HD + h * HD + d, v);
      }
  }
}

template <int ROW_WARPS = 2>
constexpr size_t rel_flash_gqa3_smem(int d_rel) {
  constexpr int HD = 128, KT = 32, LD = HD + 8, Q_ROWS = ROW_WARPS * 16;
  const int rs_ld = d_rel > 0 ? ((d_rel + 3) / 4) * 4 : 0;
  // Double-buffered Ks[2] + Vs[2] (34.8 KB) + optional double-buffered RBs[2][Q_ROWS+KT][16] (<= 12.3 KB),
  // aliased by Qs_tmp[3 * Q_ROWS][LD] in prolog, followed by Rs[3 * Q_ROWS][rs_ld].
  const size_t q_bytes = size_t(3 * Q_ROWS) * LD * sizeof(kv16);
  const size_t kv_bytes = size_t(4 * KT) * LD * sizeof(kv16);
  const size_t rb_bytes = (d_rel == 16) ? size_t(2 * (Q_ROWS + KT)) * 16 * sizeof(float) : 0;
  const size_t kv_rb_bytes = kv_bytes + rb_bytes;
  const size_t base_bytes = q_bytes > kv_rb_bytes ? q_bytes : kv_rb_bytes;
  return base_bytes + size_t(3 * Q_ROWS) * rs_ld * sizeof(float);
}

// GQA-3 (nh == 3 * nkv, HD == 128) prefill FlashAttention: shares one double-buffered KV load across all 3 Q-heads
// and ROW_WARPS*16 Q-rows (Q held in registers via prolog SMEM alias, bit-identical to k_rel_flash_prefill).
// ROW_WARPS=4 (12 warps = 384 threads, 64 Q-rows) doubles SM occupancy, halves KV/FP8-unpack traffic per Q-row,
// drops per-thread FP8 prefetch state to 1 chunk, stages double-buffered rel_bias in SMEM, and schedules longest
// causal tiles first (reverse blockIdx.y) to eliminate tail-wave imbalance.  far_on: as k_rel_flash_prefill's.
template <bool FP8, int ROW_WARPS = 2>
__global__ void __launch_bounds__(3 * ROW_WARPS * 32, 1)
    k_rel_flash_prefill_gqa3(const float* __restrict__ q, const float* __restrict__ r_q, KvRef kv,
                             const float* __restrict__ rel_bias, const float* __restrict__ sink, int ld_sink,
                             const float* __restrict__ gate, int ld_gate, int nh, int nkv, int d_rel, int rel_extent,
                             int window, int rows, float scale, const DevParams* P, int pos_add, int k_lo, int k_hi,
                             int first_win, int last_win, float* __restrict__ state, Out out, int ld_out,
                             int far_on) {
  pdl_trigger();
  constexpr int HD = 128, KT = 32, LD = HD + 8, NT = HD / 8, ST = KT / 8;
  constexpr int Q_ROWS = ROW_WARPS * 16;
  constexpr int kThreads = 3 * ROW_WARPS * 32;
  constexpr int kFp8Chunks = (256 + kThreads - 1) / kThreads;
  constexpr int kRbRows = Q_ROWS + KT;
  constexpr float kLog2e = 1.4426950408889634f;
  const int rs_ld = d_rel > 0 ? ((d_rel + 3) / 4) * 4 : 0;

  const size_t q_bytes = size_t(3 * Q_ROWS) * LD * sizeof(kv16);
  const size_t kv_bytes = size_t(4 * KT) * LD * sizeof(kv16);
  const size_t rb_bytes = (d_rel == 16) ? size_t(2 * kRbRows) * 16 * sizeof(float) : 0;
  const size_t rs_off = (q_bytes > kv_bytes + rb_bytes) ? q_bytes : (kv_bytes + rb_bytes);

  extern __shared__ __align__(16) unsigned char sm_raw[];
  kv16(*Qs_tmp)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw);
  kv16(*Ks)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw);
  kv16(*Vs)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw + size_t(2 * KT) * LD * sizeof(kv16));
  float(*RBs)[kRbRows][16] = reinterpret_cast<float(*)[kRbRows][16]>(sm_raw + kv_bytes);
  float* Rs = reinterpret_cast<float*>(sm_raw + rs_off);

  // Schedule longest causal row-blocks first so short blocks fill the tail wave.
  const int kvh = blockIdx.x;
  const int r0 = int(gridDim.y - 1 - blockIdx.y) * Q_ROWS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g_head = warp / ROW_WARPS, w_row = warp - g_head * ROW_WARPS, h = kvh * 3 + g_head;
  const int g = lane >> 2, t = lane & 3;
  const int base = P->position + pos_add;

  // Stage 3 * Q_ROWS Q rows into Qs_tmp (aliasing Ks/Vs/RBs before KV loads), then pull into per-warp MMA registers.
  for (int i = tid; i < 3 * Q_ROWS * (HD / 2); i += kThreads) {
    const int row_idx = i / (HD / 2), c = 2 * (i % (HD / 2));
    const int gh = row_idx / Q_ROWS, r = row_idx - gh * Q_ROWS;
    float2 v = make_float2(0.f, 0.f);
    if (r0 + r < rows) v = *reinterpret_cast<const float2*>(q + (size_t(r0 + r) * nh + kvh * 3 + gh) * HD + c);
    *reinterpret_cast<__half2*>(&Qs_tmp[row_idx][c]) = __floats2half2_rn(v.x, v.y);
  }
  const bool use_rel = d_rel > 0 && rel_extent > 0 && rel_bias != nullptr;
  if (use_rel) {
    for (int i = tid; i < 3 * Q_ROWS * d_rel; i += kThreads) {
      const int row_idx = i / d_rel, dm = i - row_idx * d_rel;
      const int gh = row_idx / Q_ROWS, r = row_idx - gh * Q_ROWS;
      Rs[row_idx * rs_ld + dm] =
          (r0 + r < rows) ? r_q[(size_t(r0 + r) * nh + kvh * 3 + gh) * d_rel + dm] : 0.f;
    }
  }
  __syncthreads();

  uint32_t q_reg[HD / 16][4];
#pragma unroll
  for (int kk = 0; kk < HD; kk += 16)
    ldmatrix_x4(q_reg[kk / 16], &Qs_tmp[warp * 16 + (lane & 15)][kk + (lane >> 4) * 8]);
  __syncthreads();

  const int wrow0 = r0 + w_row * 16;
  const int last_row = min(rows, r0 + Q_ROWS) - 1;
  const int w_first = window > 0 ? max(0, base + r0 - window + 1) : 0;
  const int far_k = far_on ? rel_far_keys(base, wrow0, rel_extent, KT) : 0;
  const int kstart = max(max(k_lo, w_first & ~(KT - 1)), far_on ? rel_far_keys(base, r0, rel_extent, KT) : 0);
  const int kwin = min(base + last_row + 1, k_hi);
  const int n_tiles = kstart < kwin ? (kwin - kstart + KT - 1) / KT : 0;

  float o[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m[2] = {0.f, 0.f};
  float l[2] = {t == 0 ? 1.f : 0.f, t == 0 ? 1.f : 0.f};
  if (state && (far_on ? far_k > 0 : !first_win)) rel_flash_state<NT>(false, state, nh, h, wrow0, rows, g, t, o, m, l);

  float sv_half[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = wrow0 + g + 8 * half;
    sv_half[half] = row < rows ? sink[size_t(row) * ld_sink + h] : 0.f;
  }
  const bool rb_aligned16 = use_rel && d_rel == 16 && (reinterpret_cast<uintptr_t>(rel_bias) & 15u) == 0;
  const bool stage_rb = rb_aligned16;

  auto load_rb_tile = [&](int k0, int buf) {
    if (!stage_rb) return;
    const int d_lo = max(0, base + r0 - (k0 + KT - 1));
    const int d_hi = min(rel_extent - 1, base + last_row - k0);
    if (d_lo > d_hi) return;
    const int n_rows = d_hi - d_lo + 1;
    for (int i = tid; i < n_rows * 4; i += kThreads) {
      const int rr = i >> 2, c4 = (i & 3) << 2;
      *reinterpret_cast<float4*>(&RBs[buf][rr][c4]) =
          __ldg(reinterpret_cast<const float4*>(rel_bias + size_t(d_lo + rr) * 16 + c4));
    }
  };

  auto run_tile = [&](int k0, int buf) {
    if (wrow0 >= rows || k0 < far_k || base + wrow0 + 15 < k0 ||
        (window > 0 && k0 + KT - 1 < base + wrow0 - window + 1))
      return;
    float s[ST][4];
#pragma unroll
    for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < HD; kk += 16) {
#pragma unroll
      for (int j = 0; j < ST; ++j) {
        uint32_t b[2];
        ldmatrix_x2(b, &Ks[buf][j * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]);
        mma_f16(s[j], q_reg[kk / 16], b);
      }
    }

    const bool tile_has_rel =
        use_rel && (base + wrow0) < (k0 + KT - 1 + rel_extent) && (base + wrow0 + 15) >= k0;
    const bool tile_full_causal =
        (wrow0 + 15 < rows) && (k0 >= (window > 0 ? max(0, base + wrow0 + 15 - window + 1) : 0)) &&
        (k0 + KT - 1 <= base + wrow0) && (k0 + KT <= kwin);
    const int rb_d_lo = stage_rb ? max(0, base + r0 - (k0 + KT - 1)) : 0;
    const bool tile_all_rel_smem =
        tile_full_causal && tile_has_rel && stage_rb && (base + wrow0 + 15 - k0 < rel_extent);

#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int row = wrow0 + g + 8 * half, qpos = base + row;
      const int row_first = window > 0 ? max(0, qpos - window + 1) : 0;
      const float sv = sv_half[half];
      float mx = -INFINITY;
      if (tile_full_causal && !tile_has_rel) {
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float& v = s[j][2 * half + e];
            v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, 0.f), sv), kLog2e);
            mx = fmaxf(mx, v);
          }
      } else if (tile_all_rel_smem) {
        const float* rq_ptr = &Rs[(warp * 16 + g + 8 * half) * rs_ld];
        const float4 rq0 = *reinterpret_cast<const float4*>(rq_ptr);
        const float4 rq1 = *reinterpret_cast<const float4*>(rq_ptr + 4);
        const float4 rq2 = *reinterpret_cast<const float4*>(rq_ptr + 8);
        const float4 rq3 = *reinterpret_cast<const float4*>(rq_ptr + 12);
        const int dist0 = qpos - (k0 + 2 * t) - rb_d_lo;
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float* br = RBs[buf][dist0 - j * 8 - e];
            const float4 b0 = *reinterpret_cast<const float4*>(br);
            const float4 b1 = *reinterpret_cast<const float4*>(br + 4);
            const float4 b2 = *reinterpret_cast<const float4*>(br + 8);
            const float4 b3 = *reinterpret_cast<const float4*>(br + 12);
            float rb = __fmaf_rn(rq0.x, b0.x, __fmaf_rn(rq0.y, b0.y, __fmaf_rn(rq0.z, b0.z, __fmul_rn(rq0.w, b0.w))));
            rb = __fmaf_rn(rq1.x, b1.x, __fmaf_rn(rq1.y, b1.y, __fmaf_rn(rq1.z, b1.z, __fmaf_rn(rq1.w, b1.w, rb))));
            rb = __fmaf_rn(rq2.x, b2.x, __fmaf_rn(rq2.y, b2.y, __fmaf_rn(rq2.z, b2.z, __fmaf_rn(rq2.w, b2.w, rb))));
            rb = __fmaf_rn(rq3.x, b3.x, __fmaf_rn(rq3.y, b3.y, __fmaf_rn(rq3.z, b3.z, __fmaf_rn(rq3.w, b3.w, rb))));
            float& v = s[j][2 * half + e];
            v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, rb), sv), kLog2e);
            mx = fmaxf(mx, v);
          }
      } else {
        float4 rq0, rq1, rq2, rq3;
        const float* rq_ptr = tile_has_rel ? &Rs[(warp * 16 + g + 8 * half) * rs_ld] : nullptr;
        if (tile_has_rel && rb_aligned16 && row < rows) {
          rq0 = *reinterpret_cast<const float4*>(rq_ptr);
          rq1 = *reinterpret_cast<const float4*>(rq_ptr + 4);
          rq2 = *reinterpret_cast<const float4*>(rq_ptr + 8);
          rq3 = *reinterpret_cast<const float4*>(rq_ptr + 12);
        }
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int key = k0 + j * 8 + 2 * t + e;
            float& v = s[j][2 * half + e];
            if (tile_full_causal || (row < rows && key >= row_first && key <= qpos && key < kwin)) {
              float rb = 0.f;
              if (tile_has_rel) {
                const int dist = qpos - key;
                if (dist >= 0 && dist < rel_extent) {
                  if (stage_rb) {
                    const float* br = RBs[buf][dist - rb_d_lo];
                    const float4 b0 = *reinterpret_cast<const float4*>(br);
                    const float4 b1 = *reinterpret_cast<const float4*>(br + 4);
                    const float4 b2 = *reinterpret_cast<const float4*>(br + 8);
                    const float4 b3 = *reinterpret_cast<const float4*>(br + 12);
                    rb = __fmaf_rn(rq0.x, b0.x, __fmaf_rn(rq0.y, b0.y, __fmaf_rn(rq0.z, b0.z, __fmul_rn(rq0.w, b0.w))));
                    rb = __fmaf_rn(rq1.x, b1.x,
                                   __fmaf_rn(rq1.y, b1.y, __fmaf_rn(rq1.z, b1.z, __fmaf_rn(rq1.w, b1.w, rb))));
                    rb = __fmaf_rn(rq2.x, b2.x,
                                   __fmaf_rn(rq2.y, b2.y, __fmaf_rn(rq2.z, b2.z, __fmaf_rn(rq2.w, b2.w, rb))));
                    rb = __fmaf_rn(rq3.x, b3.x,
                                   __fmaf_rn(rq3.y, b3.y, __fmaf_rn(rq3.z, b3.z, __fmaf_rn(rq3.w, b3.w, rb))));
                  } else {
                    const float* br = rel_bias + size_t(dist) * d_rel;
                    for (int dm = 0; dm < d_rel; ++dm) rb = __fmaf_rn(rq_ptr[dm], __ldg(br + dm), rb);
                  }
                }
              }
              v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, rb), sv), kLog2e);
            } else {
              v = -INFINITY;
            }
            mx = fmaxf(mx, v);
          }
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float mnew = fmaxf(m[half], mx);
      if (mnew > m[half]) {
        const float alpha = exp2f(__fsub_rn(m[half], mnew));
        m[half] = mnew;
        l[half] = __fmul_rn(l[half], alpha);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          o[n][2 * half] = __fmul_rn(o[n][2 * half], alpha);
          o[n][2 * half + 1] = __fmul_rn(o[n][2 * half + 1], alpha);
        }
      }
      if (tile_full_causal) {
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float& v = s[j][2 * half + e];
            v = exp2f(__fsub_rn(v, mnew));
            l[half] = __fadd_rn(l[half], v);
          }
      } else {
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float& v = s[j][2 * half + e];
            v = v == -INFINITY ? 0.f : exp2f(__fsub_rn(v, mnew));
            l[half] = __fadd_rn(l[half], v);
          }
      }
    }

#pragma unroll
    for (int kk = 0; kk < KT; kk += 16) {
      const int j = kk / 8;
      const uint32_t a[4] = {pack_f16(s[j][0], s[j][1]), pack_f16(s[j][2], s[j][3]),
                             pack_f16(s[j + 1][0], s[j + 1][1]), pack_f16(s[j + 1][2], s[j + 1][3])};
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        uint32_t b[2];
        rel_ldmatrix_x2_trans(b, &Vs[buf][kk + (lane & 15)][n * 8]);
        mma_f16(o[n], a, b);
      }
    }
  };

  if (n_tiles > 0) {
    if constexpr (FP8) {
      struct Fp8Chunk {
        uint4 k, v;
        float ks, vs;
        bool ok;
      };
      auto prefetch_fp8 = [&](int k0, Fp8Chunk (&c)[kFp8Chunks]) {
#pragma unroll
        for (int u = 0; u < kFp8Chunks; ++u) {
          const int i = tid + u * kThreads;
          if (i < 256) {
            const int r = i >> 3, col = (i & 7) << 4, pos = k0 + r;
            const bool ok = pos >= w_first && pos < kwin;
            c[u].ok = ok;
            if (ok) {
              const int cell = kv.slot_of(pos);
              const size_t at = (size_t(cell) * nkv + kvh) * HD + col;
              c[u].k = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.k) + at);
              c[u].v = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.v) + at);
              c[u].ks = kv.kscales(cell)[size_t(cell) * nkv + kvh];
              c[u].vs = kv.vscales(cell)[size_t(cell) * nkv + kvh];
            }
          }
        }
      };
      auto unpack_fp8 = [&](const Fp8Chunk (&c)[kFp8Chunks], int buf) {
#pragma unroll
        for (int u = 0; u < kFp8Chunks; ++u) {
          const int i = tid + u * kThreads;
          if (i < 256) {
            const int r = i >> 3, col = (i & 7) << 4;
            uint4 kb0 = make_uint4(0, 0, 0, 0), kb1 = kb0, vb0 = kb0, vb1 = kb0;
            if (c[u].ok) {
              const float ksc = c[u].ks, vsc = c[u].vs;
              float kf[8], vf[8];
              e4m3x4_to_float(c[u].k.x, kf);
              e4m3x4_to_float(c[u].k.y, kf + 4);
              e4m3x4_to_float(c[u].v.x, vf);
              e4m3x4_to_float(c[u].v.y, vf + 4);
              kb0 = make_uint4(pack_f16(kf[0] * ksc, kf[1] * ksc), pack_f16(kf[2] * ksc, kf[3] * ksc),
                               pack_f16(kf[4] * ksc, kf[5] * ksc), pack_f16(kf[6] * ksc, kf[7] * ksc));
              vb0 = make_uint4(pack_f16(vf[0] * vsc, vf[1] * vsc), pack_f16(vf[2] * vsc, vf[3] * vsc),
                               pack_f16(vf[4] * vsc, vf[5] * vsc), pack_f16(vf[6] * vsc, vf[7] * vsc));
              e4m3x4_to_float(c[u].k.z, kf);
              e4m3x4_to_float(c[u].k.w, kf + 4);
              e4m3x4_to_float(c[u].v.z, vf);
              e4m3x4_to_float(c[u].v.w, vf + 4);
              kb1 = make_uint4(pack_f16(kf[0] * ksc, kf[1] * ksc), pack_f16(kf[2] * ksc, kf[3] * ksc),
                               pack_f16(kf[4] * ksc, kf[5] * ksc), pack_f16(kf[6] * ksc, kf[7] * ksc));
              vb1 = make_uint4(pack_f16(vf[0] * vsc, vf[1] * vsc), pack_f16(vf[2] * vsc, vf[3] * vsc),
                               pack_f16(vf[4] * vsc, vf[5] * vsc), pack_f16(vf[6] * vsc, vf[7] * vsc));
            }
            *reinterpret_cast<uint4*>(&Ks[buf][r][col]) = kb0;
            *reinterpret_cast<uint4*>(&Ks[buf][r][col + 8]) = kb1;
            *reinterpret_cast<uint4*>(&Vs[buf][r][col]) = vb0;
            *reinterpret_cast<uint4*>(&Vs[buf][r][col + 8]) = vb1;
          }
        }
      };
      {
        Fp8Chunk first_c[kFp8Chunks];
        prefetch_fp8(kstart, first_c);
        load_rb_tile(kstart, 0);
        unpack_fp8(first_c, 0);
      }
      __syncthreads();
      Fp8Chunk nxt_c[kFp8Chunks];
      for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1, nxt = cur ^ 1, k0 = kstart + ti * KT;
        if (ti + 1 < n_tiles) prefetch_fp8(k0 + KT, nxt_c);
        run_tile(k0, cur);
        if (ti + 1 < n_tiles) {
          load_rb_tile(k0 + KT, nxt);
          unpack_fp8(nxt_c, nxt);
          __syncthreads();
        }
      }
    } else {
      const kv16* Kc = static_cast<const kv16*>(kv.k);
      const kv16* Vc = static_cast<const kv16*>(kv.v);
      auto issue_f16 = [&](int k0, int buf) {
        for (int i = tid; i < KT * (HD / 8); i += kThreads) {
          const int r = i >> 4, c = (i & 15) << 3, pos = k0 + r;
          const bool ok = pos >= w_first && pos < kwin;
          const int cell = ok ? kv.slot_of(pos) : 0;
          const size_t at = (size_t(cell) * nkv + kvh) * HD + c;
          cp_async16(&Ks[buf][r][c], Kc + at, ok);
          cp_async16(&Vs[buf][r][c], Vc + at, ok);
        }
        cp_async_commit();
      };
      issue_f16(kstart, 0);
      load_rb_tile(kstart, 0);
      for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1, nxt = cur ^ 1, k0 = kstart + ti * KT;
        if (ti + 1 < n_tiles) {
          issue_f16(k0 + KT, nxt);
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
        __syncthreads();
        run_tile(k0, cur);
        if (ti + 1 < n_tiles) {
          load_rb_tile(k0 + KT, nxt);
          __syncthreads();
        }
      }
    }
  }

  if (state && !last_win) {
    rel_flash_state<NT>(true, state, nh, h, wrow0, rows, g, t, o, m, l);
    return;
  }
  if constexpr (FP8) {
    if (out.q8) {  // option attn_out_q8: the output projection's 8-bit rows, as blocks_stage writes them
      rel_flash_q8_out<NT>(out, o, l, wrow0, rows, h * HD, g, t, gate, ld_gate);
      return;
    }
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float sum = l[half];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    const int row = wrow0 + g + 8 * half;
    if (row >= rows) continue;
    const float inv = sum > 0.f ? 1.f / sum : 0.f;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int d = n * 8 + 2 * t + e;
        float v = o[n][2 * half + e] * inv;
        if (gate) v *= sigm(gate[size_t(row) * ld_gate + h * HD + d]);
        put(out, size_t(row) * ld_out + h * HD + d, size_t(row) * nh * HD + h * HD + d, v);
      }
  }
}

// A block of the far kernel: a KV head's three query heads, 64 rows each, a warp a head's 16 rows.
constexpr int kRelFarRows = 64, kRelFarThreads = 3 * 2 * kRelFarRows;

// The key tiles the far kernel computes between two barriers: two of a binary16 cache; one of an FP8 cache, whose
// next tile's bytes wait in registers.
__host__ __device__ constexpr int rel_far_tiles(bool fp8) { return fp8 ? 1 : 2; }

constexpr size_t rel_flash_far_smem(bool fp8) {
  constexpr int HD = 128, KT = 32, LD = HD + 8;
  // The queries' staging (read into registers before the first key tile) lies over the K and V tiles' buffers.
  const size_t queries = size_t(3 * kRelFarRows) * LD * sizeof(kv16);
  const size_t tiles = size_t(4 * rel_far_tiles(fp8) * KT) * LD * sizeof(kv16);
  return queries > tiles ? queries : tiles;
}

// The far key tiles of a prompt pass (option attn_far_tiles; head dim 128, three query heads a KV head, no sliding
// window, a cache of a slot a position): for each group of 16 rows the key tiles rel_far_keys names, which take no
// bias and no mask.  The tiles, their order and every operation on a row are k_rel_flash_prefill's on such a tile
// (each rounding written out, so that no product is fused into a sum), so the softmax state this kernel leaves in
// `state` (rel_flash_state's layout) is to the bit what that kernel holds after them, and the pass's other kernel
// goes on from it (its `far_on`).
// Without the bias a thread keeps within the 170 registers a block of 12 warps leaves it (the queries in
// registers), on every architecture, where a kernel that carries the bias has the warps its registers allow (on
// sm_100 and sm_120 6 to 8 an SM; on sm_80 to sm_90 the group kernel 6, the per-head kernel over binary16 caches
// up to 12): a warp scheduler's tensor cores take one MMA every 16 cycles (cuda_bench relflash probe), and a warp's
// 64 MMAs a tile leave them idle most of the tile unless other warps of its scheduler have theirs ready.  One
// barrier every TS tiles (rel_far_tiles): K and V of the next TS tiles arrive (cp.async; an FP8 tile's bytes
// through registers, converted as the other kernels convert them) while the warps compute these.
template <bool FP8>
__global__ void __launch_bounds__(kRelFarThreads)
    k_rel_flash_prefill_far(const float* __restrict__ q, KvRef kv, const float* __restrict__ sink, int ld_sink,
                            int nh, int nkv, int rel_extent, int rows, float scale, const DevParams* P, int pos_add,
                            float* __restrict__ state) {
  pdl_trigger();
  constexpr int HD = 128, KT = 32, LD = HD + 8, NT = HD / 8, ST = KT / 8, TS = rel_far_tiles(FP8);
  constexpr float kLog2e = 1.4426950408889634f;
  extern __shared__ __align__(16) unsigned char sm_raw[];
  kv16(*Qs_tmp)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw);
  // Two sets of TS tiles each of K and V: tile i in set (i / TS) & 1.
  kv16(*Ks)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw);
  kv16(*Vs)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw + size_t(2 * TS * KT) * LD * sizeof(kv16));

  const int kvh = blockIdx.x, r0 = blockIdx.y * kRelFarRows, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = kvh * 3 + (warp >> 2), wrow0 = r0 + (warp & 3) * 16;
  const int g = lane >> 2, t = lane & 3;
  const int base = P->position + pos_add;
  // This warp's far key tiles, and the block's: its last group of rows has the most.
  const int wn = wrow0 < rows ? rel_far_keys(base, wrow0, rel_extent, KT) / KT : 0;
  const int n = rel_far_keys(base, min(r0 + kRelFarRows - 16, (rows - 1) & ~15), rel_extent, KT) / KT;
  if (n <= 0) return;

  // The block's queries in binary16, head after head, then each warp's 16 rows into its registers.
  for (int i = tid; i < 3 * kRelFarRows * (HD / 2); i += kRelFarThreads) {
    const int rr = i / (HD / 2), c = 2 * (i % (HD / 2)), r = rr % kRelFarRows, hh = kvh * 3 + rr / kRelFarRows;
    float2 v = make_float2(0.f, 0.f);
    if (r0 + r < rows) v = *reinterpret_cast<const float2*>(q + (size_t(r0 + r) * nh + hh) * HD + c);
    *reinterpret_cast<__half2*>(&Qs_tmp[rr][c]) = __floats2half2_rn(v.x, v.y);
  }
  __syncthreads();
  uint32_t q_reg[HD / 16][4];
#pragma unroll
  for (int kk = 0; kk < HD; kk += 16)
    ldmatrix_x4(q_reg[kk / 16], &Qs_tmp[warp * 16 + (lane & 15)][kk + (lane >> 4) * 8]);
  __syncthreads();

  float o[NT][4];
#pragma unroll
  for (int nn = 0; nn < NT; ++nn) o[nn][0] = o[nn][1] = o[nn][2] = o[nn][3] = 0.f;
  // Virtual 0 sink, as k_rel_flash_prefill starts a row.
  float m[2] = {0.f, 0.f};
  float l[2] = {t == 0 ? 1.f : 0.f, t == 0 ? 1.f : 0.f};
  float sv_half[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = wrow0 + g + 8 * half;
    sv_half[half] = row < rows ? sink[size_t(row) * ld_sink + h] : 0.f;
  }

  auto tile_set = [](int ti) { return ((ti / TS) & 1) * TS + ti % TS; };
  // One key tile for this warp's 16 rows: QK^T, the online softmax, PV.
  auto run_tile = [&](int ti) {
    const int buf = tile_set(ti);
    float s[ST][4];
#pragma unroll
    for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < HD; kk += 16) {
#pragma unroll
      for (int j = 0; j < ST; ++j) {
        uint32_t b[2];
        ldmatrix_x2(b, &Ks[buf][j * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]);
        mma_f16(s[j], q_reg[kk / 16], b);
      }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const float sv = sv_half[half];
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < ST; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& v = s[j][2 * half + e];
          v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, 0.f), sv), kLog2e);
          mx = fmaxf(mx, v);
        }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float mnew = fmaxf(m[half], mx);
      if (mnew > m[half]) {
        const float alpha = exp2f(__fsub_rn(m[half], mnew));
        m[half] = mnew;
        l[half] = __fmul_rn(l[half], alpha);
#pragma unroll
        for (int nn = 0; nn < NT; ++nn) {
          o[nn][2 * half] = __fmul_rn(o[nn][2 * half], alpha);
          o[nn][2 * half + 1] = __fmul_rn(o[nn][2 * half + 1], alpha);
        }
      }
#pragma unroll
      for (int j = 0; j < ST; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& v = s[j][2 * half + e];
          v = exp2f(__fsub_rn(v, mnew));
          l[half] = __fadd_rn(l[half], v);
        }
    }
#pragma unroll
    for (int kk = 0; kk < KT; kk += 16) {
      const int j = kk / 8;
      const uint32_t a[4] = {pack_f16(s[j][0], s[j][1]), pack_f16(s[j][2], s[j][3]),
                             pack_f16(s[j + 1][0], s[j + 1][1]), pack_f16(s[j + 1][2], s[j + 1][3])};
#pragma unroll
      for (int nn = 0; nn < NT; ++nn) {
        uint32_t b[2];
        rel_ldmatrix_x2_trans(b, &Vs[buf][kk + (lane & 15)][nn * 8]);
        mma_f16(o[nn], a, b);
      }
    }
  };

  if constexpr (FP8) {
    // A tile's bytes: 256 pieces of 16 dims of K and of V, a piece a thread.
    struct Fp8Piece {
      uint4 k, v;
      float ks, vs;
    };
    auto fetch = [&](int ti, Fp8Piece& c) {
      if (tid >= KT * (HD / 16)) return;
      const int pos = ti * KT + (tid >> 3);
      const size_t at = (size_t(pos) * nkv + kvh) * HD + ((tid & 7) << 4);
      c.k = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.k) + at);
      c.v = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.v) + at);
      c.ks = kv.kscales(pos)[size_t(pos) * nkv + kvh];
      c.vs = kv.vscales(pos)[size_t(pos) * nkv + kvh];
    };
    auto unpack = [&](int ti, const Fp8Piece& c) {
      if (tid >= KT * (HD / 16)) return;
      const int buf = tile_set(ti), r = tid >> 3, col = (tid & 7) << 4;
      const float ksc = c.ks, vsc = c.vs;
      float kf[8], vf[8];
      e4m3x4_to_float(c.k.x, kf);
      e4m3x4_to_float(c.k.y, kf + 4);
      e4m3x4_to_float(c.v.x, vf);
      e4m3x4_to_float(c.v.y, vf + 4);
      *reinterpret_cast<uint4*>(&Ks[buf][r][col]) =
          make_uint4(pack_f16(kf[0] * ksc, kf[1] * ksc), pack_f16(kf[2] * ksc, kf[3] * ksc),
                     pack_f16(kf[4] * ksc, kf[5] * ksc), pack_f16(kf[6] * ksc, kf[7] * ksc));
      *reinterpret_cast<uint4*>(&Vs[buf][r][col]) =
          make_uint4(pack_f16(vf[0] * vsc, vf[1] * vsc), pack_f16(vf[2] * vsc, vf[3] * vsc),
                     pack_f16(vf[4] * vsc, vf[5] * vsc), pack_f16(vf[6] * vsc, vf[7] * vsc));
      e4m3x4_to_float(c.k.z, kf);
      e4m3x4_to_float(c.k.w, kf + 4);
      e4m3x4_to_float(c.v.z, vf);
      e4m3x4_to_float(c.v.w, vf + 4);
      *reinterpret_cast<uint4*>(&Ks[buf][r][col + 8]) =
          make_uint4(pack_f16(kf[0] * ksc, kf[1] * ksc), pack_f16(kf[2] * ksc, kf[3] * ksc),
                     pack_f16(kf[4] * ksc, kf[5] * ksc), pack_f16(kf[6] * ksc, kf[7] * ksc));
      *reinterpret_cast<uint4*>(&Vs[buf][r][col + 8]) =
          make_uint4(pack_f16(vf[0] * vsc, vf[1] * vsc), pack_f16(vf[2] * vsc, vf[3] * vsc),
                     pack_f16(vf[4] * vsc, vf[5] * vsc), pack_f16(vf[6] * vsc, vf[7] * vsc));
    };
    Fp8Piece next;
    fetch(0, next);
    unpack(0, next);
    for (int ti = 0; ti < n; ++ti) {
      __syncthreads();  // tile ti is in its set, and no warp reads the other set any more
      if (ti + 1 < n) fetch(ti + 1, next);
      if (ti < wn) run_tile(ti);
      if (ti + 1 < n) unpack(ti + 1, next);
    }
  } else {
    const kv16* Kc = static_cast<const kv16*>(kv.k);
    const kv16* Vc = static_cast<const kv16*>(kv.v);
    auto issue = [&](int first) {  // the TS tiles from `first` on, those the block has
      for (int i = tid; i < TS * KT * (HD / 8); i += kRelFarThreads) {
        const int ti = first + i / (KT * (HD / 8)), r = (i >> 4) % KT, c = (i & 15) << 3;
        if (ti >= n) break;
        const size_t at = (size_t(ti * KT + r) * nkv + kvh) * HD + c;
        cp_async16(&Ks[tile_set(ti)][r][c], Kc + at);
        cp_async16(&Vs[tile_set(ti)][r][c], Vc + at);
      }
      cp_async_commit();
    };
    issue(0);
    for (int first = 0; first < n; first += TS) {
      cp_async_wait<0>();
      __syncthreads();  // these TS tiles are in their set, and no warp reads the other set any more
      if (first + TS < n) issue(first + TS);
#pragma unroll
      for (int u = 0; u < TS; ++u)
        if (first + u < wn) run_tile(first + u);
    }
  }

  if (wn > 0) rel_flash_state<NT>(true, state, nh, h, wrow0, rows, g, t, o, m, l);
}

template <int DPL, bool FP8>
__device__ __forceinline__ void rel_load_kv(const KvRef& kv, int cell, int kvh, int nkv, int HD, int lane,
                                            float (&kf)[DPL], float (&vf)[DPL]) {
  const size_t at = (size_t(cell) * nkv + kvh) * HD + lane * DPL;
  if constexpr (FP8) {
    const float ksc = kv.kscales(cell)[size_t(cell) * nkv + kvh];
    const float vsc = kv.vscales(cell)[size_t(cell) * nkv + kvh];
    const uint8_t* kp = static_cast<const uint8_t*>(kv.k) + at;
    const uint8_t* vp = static_cast<const uint8_t*>(kv.v) + at;
    if constexpr (DPL == 4) {
      e4m3x4_to_float(*reinterpret_cast<const uint32_t*>(kp), kf);
      e4m3x4_to_float(*reinterpret_cast<const uint32_t*>(vp), vf);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        kf[e] *= ksc;
        vf[e] *= vsc;
      }
    } else if constexpr (DPL == 8) {
      const uint2 kq = *reinterpret_cast<const uint2*>(kp);
      const uint2 vq = *reinterpret_cast<const uint2*>(vp);
      e4m3x4_to_float(kq.x, kf);
      e4m3x4_to_float(kq.y, kf + 4);
      e4m3x4_to_float(vq.x, vf);
      e4m3x4_to_float(vq.y, vf + 4);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        kf[e] *= ksc;
        vf[e] *= vsc;
      }
    } else {
#pragma unroll
      for (int e = 0; e < DPL; ++e) {
        kf[e] = e4m3_to_float(kp[e]) * ksc;
        vf[e] = e4m3_to_float(vp[e]) * vsc;
      }
    }
  } else {
    const kv16* kp = static_cast<const kv16*>(kv.k) + at;
    const kv16* vp = static_cast<const kv16*>(kv.v) + at;
    if constexpr (DPL == 4) {
      const uint2 kr = *reinterpret_cast<const uint2*>(kp);
      const uint2 vr = *reinterpret_cast<const uint2*>(vp);
      const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
      const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
      const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
      const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
      kf[0] = k0.x; kf[1] = k0.y; kf[2] = k1.x; kf[3] = k1.y;
      vf[0] = v0.x; vf[1] = v0.y; vf[2] = v1.x; vf[3] = v1.y;
    } else if constexpr (DPL == 8) {
      const uint4 kr = *reinterpret_cast<const uint4*>(kp);
      const uint4 vr = *reinterpret_cast<const uint4*>(vp);
      const uint32_t kwords[4] = {kr.x, kr.y, kr.z, kr.w};
      const uint32_t vwords[4] = {vr.x, vr.y, vr.z, vr.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 kf2 = __half22float2(*reinterpret_cast<const __half2*>(&kwords[q]));
        const float2 vf2 = __half22float2(*reinterpret_cast<const __half2*>(&vwords[q]));
        kf[2 * q] = kf2.x; kf[2 * q + 1] = kf2.y;
        vf[2 * q] = vf2.x; vf[2 * q + 1] = vf2.y;
      }
    } else if constexpr (DPL == 2) {
      const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(kp));
      const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(vp));
      kf[0] = k0.x; kf[1] = k0.y;
      vf[0] = v0.x; vf[1] = v0.y;
    } else {
#pragma unroll
      for (int e = 0; e < DPL; ++e) {
        kf[e] = __half2float(kp[e]);
        vf[e] = __half2float(vp[e]);
      }
    }
  }
}

// GQA-grouped exact float32 decode/verify kernel: 1 row x G query heads per block (100% row-count independent).
// Reads K, V, and rel_bias once per KV head and shares them across all G query heads.
// A block's work for row r, KV head kvh and split sp: k_rel_attention_gqa's, and k_rel_attention_gqa_seqs' for its
// sequence (the same code in both kernels).
template <int HD, int G, bool FP8>
__device__ __forceinline__ void rel_attention_gqa_block(
    const float* __restrict__ q, const float* __restrict__ r_q, const KvRef& kv, const float* __restrict__ rel_bias,
    const float* __restrict__ sink, int ld_sink, int nh, int nkv, int d_rel, int rel_extent, int window, float scale,
    const DevParams* P, float* __restrict__ part, int pos_add, int splits, int k_lo, int k_hi, int r, int kvh,
    int sp) {
  pdl_trigger();
  constexpr int DPL = HD / 32;
  const int p = P->position + pos_add + r;
  const int w_first = window > 0 ? max(0, p - window + 1) : 0;
  const int first = max(w_first, k_lo);
  const int total = min(p + 1, k_hi);
  const int span = max(0, total - first);
  const int used = span > 0 ? rel_splits_used(span, splits) : 0;
  if (sp >= used) return;

  const int chunk = (span + used - 1) / used;
  const int ks = min(total, first + sp * chunk);
  const int ke = min(total, ks + chunk);

  __shared__ float s_m[4][G], s_l[4][G];
  __shared__ float s_acc[4][G][HD];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int h0 = kvh * G;

  float qv[G][DPL], acc[G][DPL], m[G], l[G], sink_v[G], rv_lane[G];
#pragma unroll
  for (int hi = 0; hi < G; ++hi) {
    const int h = h0 + hi;
    m[hi] = -INFINITY;
    l[hi] = 0.f;
    sink_v[hi] = sink[size_t(r) * ld_sink + h];
    rv_lane[hi] = lane < d_rel ? r_q[(size_t(r) * nh + h) * d_rel + lane] : 0.f;
#pragma unroll
    for (int e = 0; e < DPL; ++e) {
      acc[hi][e] = 0.f;
      qv[hi][e] = q[(size_t(r) * nh + h) * HD + lane * DPL + e];
    }
  }

  for (int j = ks < ke ? ks + ((warp - ks) & 3) : ke; j < ke; j += 4) {
    const int cell = kv.slot_of(j);
    float kf[DPL], vf[DPL];
    rel_load_kv<DPL, FP8>(kv, cell, kvh, nkv, HD, lane, kf, vf);
    const int dist = p - j;
    const bool has_rb = dist >= 0 && dist < rel_extent;
    const float* br = has_rb ? (rel_bias + size_t(dist) * d_rel) : nullptr;
    const float br_lane = (has_rb && d_rel <= 32 && lane < d_rel) ? __ldg(br + lane) : 0.f;
#pragma unroll
    for (int hi = 0; hi < G; ++hi) {
      float d = 0.f;
#pragma unroll
      for (int e = 0; e < DPL; ++e) d = __fmaf_rn(qv[hi][e], kf[e], d);
      float rb = 0.f;
      if (has_rb) {
        if (d_rel <= 32) {
          if (lane < d_rel) rb = __fmul_rn(br_lane, rv_lane[hi]);
        } else {
          const float* rr = r_q + (size_t(r) * nh + h0 + hi) * d_rel;
          for (int di = lane; di < d_rel; di += 32) rb = __fmaf_rn(__ldg(br + di), rr[di], rb);
        }
      }
      const float s = __fsub_rn(__fmaf_rn(warp_sum(d), scale, warp_sum(rb)), sink_v[hi]);
      const float nm = fmaxf(m[hi], s);
      const float ew = m[hi] == -INFINITY ? 0.f : __expf(__fsub_rn(m[hi], nm));
      const float w = __expf(__fsub_rn(s, nm));
      l[hi] = __fmaf_rn(l[hi], ew, w);
#pragma unroll
      for (int e = 0; e < DPL; ++e) acc[hi][e] = __fmaf_rn(w, vf[e], __fmul_rn(acc[hi][e], ew));
      m[hi] = nm;
    }
  }

#pragma unroll
  for (int hi = 0; hi < G; ++hi) {
    if (lane == 0) {
      s_m[warp][hi] = m[hi];
      s_l[warp][hi] = l[hi];
    }
#pragma unroll
    for (int e = 0; e < DPL; ++e) s_acc[warp][hi][lane * DPL + e] = acc[hi][e];
  }
  __syncthreads();

  if (warp == 0) {
#pragma unroll
    for (int hi = 0; hi < G; ++hi) {
      float M = -INFINITY;
#pragma unroll
      for (int w = 0; w < 4; ++w) M = fmaxf(M, s_m[w][hi]);
      float L = 0.f;
      float out_v[DPL];
#pragma unroll
      for (int e = 0; e < DPL; ++e) out_v[e] = 0.f;
      if (M != -INFINITY) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          if (s_m[w][hi] == -INFINITY) continue;
          const float f = __expf(__fsub_rn(s_m[w][hi], M));
          L = __fmaf_rn(s_l[w][hi], f, L);
#pragma unroll
          for (int e = 0; e < DPL; ++e) out_v[e] = __fmaf_rn(s_acc[w][hi][lane * DPL + e], f, out_v[e]);
        }
      }
      float* dst = part + ((size_t(r) * nh + h0 + hi) * splits + sp) * (HD + 2);
      if (lane == 0) {
        dst[0] = M;
        dst[1] = L;
      }
#pragma unroll
      for (int e = 0; e < DPL; ++e) dst[2 + lane * DPL + e] = out_v[e];
    }
  }
}

template <int HD, int G, bool FP8>
__global__ void __launch_bounds__(128)
    k_rel_attention_gqa(const float* __restrict__ q, const float* __restrict__ r_q, KvRef kv,
                        const float* __restrict__ rel_bias, const float* __restrict__ sink, int ld_sink, int nh,
                        int nkv, int d_rel, int rel_extent, int window, float scale, const DevParams* P,
                        float* __restrict__ part, int pos_add, int splits, int k_lo, int k_hi) {
  rel_attention_gqa_block<HD, G, FP8>(q, r_q, kv, rel_bias, sink, ld_sink, nh, nkv, d_rel, rel_extent, window, scale,
                                      P, part, pos_add, splits, k_lo, k_hi, blockIdx.x, blockIdx.y, blockIdx.z);
}

// rel_attention_seqs' grouped kernel: grid (the launch's rows, nkv, splits); a row's blocks k_rel_attention_gqa's of
// its sequence's own launch (the launch's row of q, r_q, sink and the partials; the sequence's position and cache).
template <int HD, int G, bool FP8>
__global__ void __launch_bounds__(128)
    k_rel_attention_gqa_seqs(const RelSeq* seqs, const float* __restrict__ q, const float* __restrict__ r_q,
                             const float* __restrict__ rel_bias, const float* __restrict__ sink, int ld_sink, int nh,
                             int nkv, int d_rel, int rel_extent, int window, float scale, float* __restrict__ part,
                             int splits) {
  const RelSeq s = seqs[blockIdx.x];
  if (s.rows <= 0) {
    pdl_trigger();
    return;
  }
  rel_attention_gqa_block<HD, G, FP8>(q, r_q, s.kv, rel_bias, sink, ld_sink, nh, nkv, d_rel, rel_extent, window,
                                      scale, s.P, part, -s.first, splits, 0, INT_MAX, blockIdx.x, blockIdx.y,
                                      blockIdx.z);
}

// A block's work for head h, split sp and the rows from r0: k_rel_attention_split's, and k_rel_attention_split_seqs'
// for its sequence (the same code in both kernels).
template <int HD, int RT>
__device__ __forceinline__ void rel_attention_split_block(
    const float* __restrict__ q, const float* __restrict__ r_q, const KvRef& kv, const float* __restrict__ rel_bias,
    const float* __restrict__ sink, int ld_sink, int nh, int nkv, int d_rel, int rel_extent, int window, int rows,
    float scale, const DevParams* P, float* __restrict__ part, int pos_add, int splits, int k_lo, int k_hi, int h,
    int sp, int r0) {
  pdl_trigger();
  constexpr int DPL = HD / 32;
  __shared__ float s_m[4][RT], s_l[4][RT];
  __shared__ float s_acc[4][RT][HD];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int kvh = h / (nh / nkv);
  const int base = P->position + pos_add;
  const int nrows = min(RT, rows - r0);

  int p[RT], ks[RT], ke[RT], lo = INT_MAX, hi = 0;
  float sink_v[RT];
  bool any_used = false;
#pragma unroll
  for (int i = 0; i < RT; ++i) {
    p[i] = base + r0 + i;
    const int w_first = window > 0 ? max(0, p[i] - window + 1) : 0;
    const int first = max(w_first, k_lo);
    const int total = min(p[i] + 1, k_hi);
    const int span = max(0, total - first);
    const int used = span > 0 ? rel_splits_used(span, splits) : 0;
    if (i < nrows && sp < used) {
      any_used = true;
      const int chunk = (span + used - 1) / used;
      ks[i] = min(total, first + sp * chunk);
      ke[i] = min(total, ks[i] + chunk);
      if (ks[i] < ke[i]) {
        lo = min(lo, ks[i]);
        hi = max(hi, ke[i]);
      }
      sink_v[i] = sink[size_t(r0 + i) * ld_sink + h];
    } else {
      ks[i] = ke[i] = 0;
      sink_v[i] = 0.f;
    }
  }
  if (!any_used) return;

  float qv[RT][DPL], acc[RT][DPL], m[RT], l[RT];
  float rv_lane[RT];  // holds r_q[row, h, lane] when d_rel <= 32
#pragma unroll
  for (int i = 0; i < RT; ++i) {
    m[i] = -INFINITY;
    l[i] = 0.f;
    rv_lane[i] = (i < nrows && lane < d_rel) ? r_q[(size_t(r0 + i) * nh + h) * d_rel + lane] : 0.f;
#pragma unroll
    for (int e = 0; e < DPL; ++e) {
      acc[i][e] = 0.f;
      qv[i][e] = i < nrows ? q[(size_t(r0 + i) * nh + h) * HD + lane * DPL + e] : 0.f;
    }
  }

  const bool is_fp8 = kv.fp8();
  for (int j = lo < hi ? lo + ((warp - lo) & 3) : hi; j < hi; j += 4) {
    const int cell = kv.slot_of(j);
    float kf[DPL], vf[DPL];
    if (is_fp8) rel_load_kv<DPL, true>(kv, cell, kvh, nkv, HD, lane, kf, vf);
    else rel_load_kv<DPL, false>(kv, cell, kvh, nkv, HD, lane, kf, vf);

#pragma unroll
    for (int i = 0; i < RT; ++i) {
      if (i >= nrows) break;
      if (j < ks[i] || j >= ke[i]) continue;
      float d = 0.f;
#pragma unroll
      for (int e = 0; e < DPL; ++e) d = __fmaf_rn(qv[i][e], kf[e], d);
      float rb = 0.f;
      const int dist = p[i] - j;
      if (dist >= 0 && dist < rel_extent) {
        const float* br = rel_bias + size_t(dist) * d_rel;
        if (d_rel <= 32) {
          if (lane < d_rel) rb = __fmul_rn(__ldg(br + lane), rv_lane[i]);
        } else {
          const float* rr = r_q + (size_t(r0 + i) * nh + h) * d_rel;
          for (int di = lane; di < d_rel; di += 32) rb = __fmaf_rn(__ldg(br + di), rr[di], rb);
        }
      }
      const float s = __fsub_rn(__fmaf_rn(warp_sum(d), scale, warp_sum(rb)), sink_v[i]);
      const float nm = fmaxf(m[i], s);
      const float ew = m[i] == -INFINITY ? 0.f : __expf(__fsub_rn(m[i], nm));
      const float w = __expf(__fsub_rn(s, nm));
      l[i] = __fmaf_rn(l[i], ew, w);
#pragma unroll
      for (int e = 0; e < DPL; ++e) acc[i][e] = __fmaf_rn(w, vf[e], __fmul_rn(acc[i][e], ew));
      m[i] = nm;
    }
  }

  // Fixed warp order 0..3 -> split partial.
#pragma unroll
  for (int i = 0; i < RT; ++i) {
    if (i >= nrows) break;
    if (lane == 0) {
      s_m[warp][i] = m[i];
      s_l[warp][i] = l[i];
    }
#pragma unroll
    for (int e = 0; e < DPL; ++e) s_acc[warp][i][lane * DPL + e] = acc[i][e];
  }
  __syncthreads();

  if (warp == 0) {
#pragma unroll
    for (int i = 0; i < RT; ++i) {
      if (i >= nrows) break;
      const int w_first = window > 0 ? max(0, p[i] - window + 1) : 0;
      const int first = max(w_first, k_lo);
      const int total = min(p[i] + 1, k_hi);
      const int span = max(0, total - first);
      const int used = span > 0 ? rel_splits_used(span, splits) : 0;
      if (sp >= used) continue;
      float M = -INFINITY;
#pragma unroll
      for (int w = 0; w < 4; ++w) M = fmaxf(M, s_m[w][i]);
      float L = 0.f;
      float out_v[DPL];
#pragma unroll
      for (int e = 0; e < DPL; ++e) out_v[e] = 0.f;
      if (M != -INFINITY) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          if (s_m[w][i] == -INFINITY) continue;
          const float f = __expf(__fsub_rn(s_m[w][i], M));
          L = __fmaf_rn(s_l[w][i], f, L);
#pragma unroll
          for (int e = 0; e < DPL; ++e) out_v[e] = __fmaf_rn(s_acc[w][i][lane * DPL + e], f, out_v[e]);
        }
      }
      float* dst = part + ((size_t(r0 + i) * nh + h) * splits + sp) * (HD + 2);
      if (lane == 0) {
        dst[0] = M;
        dst[1] = L;
      }
#pragma unroll
      for (int e = 0; e < DPL; ++e) dst[2 + lane * DPL + e] = out_v[e];
    }
  }
}

template <int HD, int RT>
__global__ void __launch_bounds__(128) k_rel_attention_split(const float* __restrict__ q, const float* __restrict__ r_q,
                                                             KvRef kv, const float* __restrict__ rel_bias,
                                                             const float* __restrict__ sink, int ld_sink, int nh,
                                                             int nkv, int d_rel, int rel_extent, int window, int rows,
                                                             float scale, const DevParams* P, float* __restrict__ part,
                                                             int pos_add, int splits, int k_lo, int k_hi) {
  rel_attention_split_block<HD, RT>(q, r_q, kv, rel_bias, sink, ld_sink, nh, nkv, d_rel, rel_extent, window, rows,
                                    scale, P, part, pos_add, splits, k_lo, k_hi, blockIdx.x, blockIdx.y,
                                    blockIdx.z * RT);
}

// rel_attention_seqs' per-head kernel: grid (nh, splits, the launch's rows); a row's blocks k_rel_attention_split's
// with one row a block (which gives a row the bits its sequence's own launch does, four rows a block there), the
// launch's row of q, r_q, sink and the partials, the sequence's position and cache.
template <int HD>
__global__ void __launch_bounds__(128)
    k_rel_attention_split_seqs(const RelSeq* seqs, const float* __restrict__ q, const float* __restrict__ r_q,
                               const float* __restrict__ rel_bias, const float* __restrict__ sink, int ld_sink, int nh,
                               int nkv, int d_rel, int rel_extent, int window, int rows, float scale,
                               float* __restrict__ part, int splits) {
  const RelSeq s = seqs[blockIdx.z];
  if (s.rows <= 0) {
    pdl_trigger();
    return;
  }
  rel_attention_split_block<HD, 1>(q, r_q, s.kv, rel_bias, sink, ld_sink, nh, nkv, d_rel, rel_extent, window, rows,
                                   scale, s.P, part, -s.first, splits, 0, INT_MAX, blockIdx.x, blockIdx.y,
                                   blockIdx.z);
}

// A block's work for head h of row r: k_rel_attention_combine's, and k_rel_attention_combine_seqs' for its sequence
// (the same code in both kernels).
template <bool Q8>
__device__ __forceinline__ void rel_attention_combine_block(const float* __restrict__ part,
                                                            const float* __restrict__ gate, int ld_gate, int nh,
                                                            int hd, int window, int splits, const DevParams* P,
                                                            int pos_add, const Out& out, int ld_out, int h, int r) {
  pdl_trigger();
  const int d = threadIdx.x;
  const int p = P->position + pos_add + r;
  const int first = window > 0 ? max(0, p - window + 1) : 0;
  const int used = rel_splits_used(max(0, p + 1 - first), splits);
  const float* pr = part + (size_t(r) * nh + h) * splits * (hd + 2);
  const float g = gate ? gate[size_t(r) * ld_gate + h * hd + d] : 0.f;

  // Virtual sink sits at logit 0 with zero value contribution.
  float M = 0.f;
  for (int s = 0; s < used; ++s) M = fmaxf(M, pr[s * (hd + 2)]);
  float L = __expf(__fsub_rn(0.f, M));
  float A = 0.f;
  for (int s = 0; s < used; ++s) {
    const float ms = pr[s * (hd + 2)];
    if (ms == -INFINITY) continue;
    const float f = __expf(__fsub_rn(ms, M));
    L = __fmaf_rn(pr[s * (hd + 2) + 1], f, L);
    A = __fmaf_rn(pr[s * (hd + 2) + 2 + d], f, A);
  }
  float o = L > 0.f ? A / L : 0.f;
  if (gate) o *= sigm(g);
  if constexpr (Q8) {
    put_q8(out, r, (h * hd + d) / 32, o);  // each warp owns a complete group within its head
  } else {
    put(out, size_t(r) * ld_out + h * hd + d, size_t(r) * nh * hd + h * hd + d, o);
  }
}

template <bool Q8>
__global__ void k_rel_attention_combine(const float* __restrict__ part, const float* __restrict__ gate, int ld_gate,
                                        int nh, int hd, int window, int splits, const DevParams* P, int pos_add,
                                        Out out, int ld_out) {
  rel_attention_combine_block<Q8>(part, gate, ld_gate, nh, hd, window, splits, P, pos_add, out, ld_out, blockIdx.x,
                                  blockIdx.y);
}

// rel_attention_seqs' combine: grid (nh, the launch's rows); a row's blocks k_rel_attention_combine's of its
// sequence's own launch (the launch's row of the partials, gate and out; the sequence's position).
template <bool Q8>
__global__ void k_rel_attention_combine_seqs(const RelSeq* seqs, const float* __restrict__ part,
                                             const float* __restrict__ gate, int ld_gate, int nh, int hd, int window,
                                             int splits, Out out, int ld_out) {
  const RelSeq s = seqs[blockIdx.y];
  if (s.rows <= 0) {
    pdl_trigger();
    return;
  }
  rel_attention_combine_block<Q8>(part, gate, ld_gate, nh, hd, window, splits, s.P, -s.first, out, ld_out,
                                  blockIdx.x, blockIdx.y);
}

__global__ void k_rel_attention_combine_win(const float* __restrict__ part, const float* __restrict__ gate, int ld_gate,
                                            int nh, int hd, int window, int splits, const DevParams* P, int pos_add,
                                            int k_lo, int k_hi, int first_win, int last_win, float* __restrict__ state,
                                            Out out, int ld_out) {
  pdl_trigger();
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int p = P->position + pos_add + r;
  const int w_first = window > 0 ? max(0, p - window + 1) : 0;
  const int first = max(w_first, k_lo);
  const int total = min(p + 1, k_hi);
  const int span = max(0, total - first);
  const int used = span > 0 ? rel_splits_used(span, splits) : 0;
  const float* pr = part + (size_t(r) * nh + h) * splits * (hd + 2);
  float* st = state + (size_t(r) * nh + h) * kFlashStateFloats(hd);

  float M = first_win ? -INFINITY : st[0];
  for (int s = 0; s < used; ++s) M = fmaxf(M, pr[s * (hd + 2)]);
  if (last_win) M = fmaxf(M, 0.f);  // virtual sink at logit 0

  float L = last_win ? __expf(__fsub_rn(0.f, M)) : 0.f;
  float A = 0.f;
  if (!first_win && st[0] != -INFINITY) {
    const float fp = __expf(__fsub_rn(st[0], M));
    L = __fmaf_rn(st[1], fp, L);
    A = __fmaf_rn(st[2 + d], fp, A);
  }
  for (int s = 0; s < used; ++s) {
    const float ms = pr[s * (hd + 2)];
    if (ms == -INFINITY) continue;
    const float f = __expf(__fsub_rn(ms, M));
    L = __fmaf_rn(pr[s * (hd + 2) + 1], f, L);
    A = __fmaf_rn(pr[s * (hd + 2) + 2 + d], f, A);
  }

  if (!last_win) {
    if (d == 0) {
      st[0] = M;
      st[1] = L;
    }
    st[2 + d] = A;
    return;
  }
  float o = L > 0.f ? A / L : 0.f;
  if (gate) o *= sigm(gate[size_t(r) * ld_gate + h * hd + d]);
  put(out, size_t(r) * ld_out + h * hd + d, size_t(r) * nh * hd + h * hd + d, o);
}

constexpr int kRelRoundTile = 16, kRelRoundWarps = 8, kRelRoundAhead = 4;
// A row whose splits each hold this many key tiles or more is a long row of k_rel_round_gqa: its blocks' time is
// the keys they read, not their latency (RelRoundCtas).
constexpr int kRelRoundLongTiles = 8;

__device__ __forceinline__ int rel_round_used(int first, int p, int splits) {
  return min(splits, p / kRelRoundTile - first / kRelRoundTile + 1);
}

// The blocks k_rel_round_gqa deals a row's splits of one KV head over: `brief` for a row of short splits, `stream`
// for a long row (kRelRoundLongTiles); the grid's z is the larger (rel_round_ctas).
struct RelRoundCtas {
  int brief, stream;
};

// The far keys of a round's row (option attn_round_far): the key tiles of kRelRoundFarTile keys of a layer without
// a sliding window that lie wholly beyond the bias extent of a row at position p, the tiles [0,
// rel_round_far_tiles), none of whose pairs with the row takes a bias.  The row takes them on tensor cores
// (k_rel_round_far) where they number `least` or more, and no key that way otherwise: by its own position alone,
// so its keys divide the same way in a round of any rows, in a round of several sequences and in a round of its
// own.  least 0: no row of the launch takes any.
constexpr int kRelRoundFarTile = 32;
__host__ __device__ inline int rel_round_far_tiles(int p, int rel_extent, int least) {
  const int n = (p - rel_extent + 1) / kRelRoundFarTile;
  return least > 0 && n >= least ? n : 0;
}

// A row's far tiles are dealt to kRelRoundFarSplits far splits, tile i to split i % kRelRoundFarSplits, each split's
// tiles in their order one online softmax, whatever the GPU and the launch's rows.  RelRoundFar: where a launch's far
// partials are (a row's kRelRoundFarSplits for each head: [maxima][sums][numerators: split x 128]; after the near
// partials in the round's buffer) and its `least`; null and 0 in a launch without the far kernel.
constexpr int kRelRoundFarSplits = 16;
struct RelRoundFar {
  float* part;
  int least;
};

// A row's first near key (the key after its far tiles, or its window's first) and the far splits that hold its far
// tiles.
struct RelRoundSpan {
  int first, far_used;
};
__device__ __forceinline__ RelRoundSpan rel_round_span(int p, int rel_extent, int window, int least) {
  if (window > 0) return {max(0, p - window + 1), 0};
  const int tiles = rel_round_far_tiles(p, rel_extent, least);
  return {tiles * kRelRoundFarTile, min(tiles, kRelRoundFarSplits)};
}

// One warp finishes a head. Read the published partials through L2, including when a different CTA wrote them
// earlier in this launch. The same lane owns splits {lane, lane + 32} irrespective of the finishing CTA or round size;
// the lanes 16..31, whose second split no launch has (kAttnRelMaxSplits), own the row's far split lane - 16 as
// theirs (k_rel_round_far's partials, complete before a warp gets here): the near partials in their order, then
// the far ones in theirs.
__device__ __forceinline__ void rel_round_output(const float* part, const float* gate, int ld_gate, int nh, int row,
                                                 int h, int splits, int used, const float* far_part, int far_used,
                                                 Out out, int ld_out) {
  constexpr int hd = 128;
  const int lane = threadIdx.x & 31;
  const float* pr = part + (size_t(row) * nh + h) * splits * (hd + 2);
  const float* fr = far_used > 0 ? far_part + (size_t(row) * nh + h) * kRelRoundFarSplits * (hd + 2) : nullptr;
  const float ms0 = lane < used ? __ldcg(pr + lane) : -INFINITY;
  const float ls0 = lane < used ? __ldcg(pr + splits + lane) : 0.f;
  const int lane1 = lane + 32, far1 = lane - 16;
  const bool has_far = far1 >= 0 && far1 < far_used;
  const float ms1 = lane1 < used ? __ldcg(pr + lane1) : has_far ? __ldcg(fr + far1) : -INFINITY;
  const float ls1 = lane1 < used ? __ldcg(pr + splits + lane1) : has_far ? __ldcg(fr + kRelRoundFarSplits + far1) : 0.f;
  float M = fmaxf(0.f, fmaxf(ms0, ms1));  // virtual zero-valued sink at logit 0
#pragma unroll
  for (int k = 16; k; k >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, k));
  const float w0 = lane < used ? __expf(__fsub_rn(ms0, M)) : 0.f;
  const float w1 = lane1 < used || has_far ? __expf(__fsub_rn(ms1, M)) : 0.f;
  const float L = __fadd_rn(warp_sum(__fadd_rn(__fmul_rn(ls0, w0), __fmul_rn(ls1, w1))), __expf(-M));
  float acc[4] = {};
  const int n0 = min(used, 32);
#pragma unroll 4
  for (int s = 0; s < n0; ++s) {
    const float f = __shfl_sync(0xffffffffu, w0, s);
    const float* a = pr + 2 * splits + s * hd + lane;
#pragma unroll
    for (int g = 0; g < 4; ++g) acc[g] = __fmaf_rn(__ldcg(a + g * 32), f, acc[g]);
  }
#pragma unroll 4
  for (int s = 32; s < used; ++s) {
    const float f = __shfl_sync(0xffffffffu, w1, s - 32);
    const float* a = pr + 2 * splits + s * hd + lane;
#pragma unroll
    for (int g = 0; g < 4; ++g) acc[g] = __fmaf_rn(__ldcg(a + g * 32), f, acc[g]);
  }
#pragma unroll 4
  for (int s = 0; s < far_used; ++s) {
    const float f = __shfl_sync(0xffffffffu, w1, 16 + s);
    const float* a = fr + 2 * kRelRoundFarSplits + s * hd + lane;
#pragma unroll
    for (int g = 0; g < 4; ++g) acc[g] = __fmaf_rn(__ldcg(a + g * 32), f, acc[g]);
  }
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int col = h * hd + g * 32 + lane;
    float o = L > 0.f ? acc[g] / L : 0.f;
    if (gate) o *= sigm(gate[size_t(row) * ld_gate + col]);
    if (out.q8) put_q8(out, row, col / 32, o);
    else put(out, size_t(row) * ld_out + col, size_t(row) * nh * hd + col, o);
  }
}

__global__ void k_rel_round_combine(const float* part, const float* gate, int ld_gate, int nh, int rel_extent,
                                    int window, int splits, const DevParams* P, int pos_add, RelRoundFar round_far,
                                    Out out, int ld_out) {
  pdl_trigger();
  const int row = blockIdx.y, warp = threadIdx.x >> 5;
  const int p = P->position + pos_add + row;
  const RelRoundSpan span = rel_round_span(p, rel_extent, window, round_far.least);
  rel_round_output(part, gate, ld_gate, nh, row, blockIdx.x * 3 + warp, splits,
                   rel_round_used(span.first, p, splits), round_far.part, span.far_used, out, ld_out);
}

// rel_attention_seqs' reducer where the launch has no counters: grid (nkv, the launch's rows); a row's blocks
// k_rel_round_combine's of its sequence's own launch (the launch's row of the partials, gate and out; the
// sequence's position).
__global__ void k_rel_round_combine_seqs(const RelSeq* seqs, const float* part, const float* gate, int ld_gate, int nh,
                                         int rel_extent, int window, int splits, RelRoundFar round_far, Out out,
                                         int ld_out) {
  pdl_trigger();
  const int row = blockIdx.y, warp = threadIdx.x >> 5;
  const RelSeq s = seqs[row];
  if (s.rows <= 0) return;
  const int p = s.P->position + row - s.first;
  const RelRoundSpan span = rel_round_span(p, rel_extent, window, round_far.least);
  rel_round_output(part, gate, ld_gate, nh, row, blockIdx.x * 3 + warp, splits,
                   rel_round_used(span.first, p, splits), round_far.part, span.far_used, out, ld_out);
}

// A lane's four values of a key's K and V as loaded; rel_round_widen makes of them what rel_load_kv<4, FP8> does.
template <bool FP8>
struct RelRoundRaw {
  uint32_t k, v;
  float ks, vs;
};
template <>
struct RelRoundRaw<false> {
  uint2 k, v;
};

template <bool FP8>
__device__ __forceinline__ void rel_round_load(const KvRef& kv, int cell, int kvh, int nkv, int lane,
                                               RelRoundRaw<FP8>& w) {
  const size_t at = (size_t(cell) * nkv + kvh) * 128 + lane * 4;
  if constexpr (FP8) {
    w.ks = kv.kscales(cell)[size_t(cell) * nkv + kvh];
    w.vs = kv.vscales(cell)[size_t(cell) * nkv + kvh];
    w.k = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(kv.k) + at);
    w.v = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(kv.v) + at);
  } else {
    w.k = *reinterpret_cast<const uint2*>(static_cast<const kv16*>(kv.k) + at);
    w.v = *reinterpret_cast<const uint2*>(static_cast<const kv16*>(kv.v) + at);
  }
}

template <bool FP8>
__device__ __forceinline__ void rel_round_widen(const RelRoundRaw<FP8>& w, float (&k)[4], float (&v)[4]) {
  if constexpr (FP8) {
    e4m3x4_to_float(w.k, k);
    e4m3x4_to_float(w.v, v);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      k[e] *= w.ks;
      v[e] *= w.vs;
    }
  } else {
    const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&w.k.x));
    const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&w.k.y));
    const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&w.v.x));
    const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&w.v.y));
    k[0] = k0.x, k[1] = k0.y, k[2] = k1.x, k[3] = k1.y;
    v[0] = v0.x, v[1] = v0.y, v[2] = v1.x, v[3] = v1.y;
  }
}

__device__ __forceinline__ void rel_round_acc_add(float (&a)[4], float& m, float& l, const float (&q)[4], float r,
                                                  float sink, const float (&k)[4], const float (&v)[4], float bias,
                                                  float scale) {
  float d = 0.f;
#pragma unroll
  for (int e = 0; e < 4; ++e) d = __fmaf_rn(q[e], k[e], d);
  // Scale each lane's QK contribution before adding its relative term: one FP32 warp sum for the whole logit.
  const float s = __fsub_rn(warp_sum(__fmaf_rn(d, scale, __fmul_rn(r, bias))), sink);
  // At short contexts a stripe has just one or two keys. Its first key needs no exponential or rescale.
  if (m == -INFINITY) {
    m = s;
    l = 1.f;
#pragma unroll
    for (int e = 0; e < 4; ++e) a[e] = v[e];
  } else if (s > m) {
    const float f = __expf(__fsub_rn(m, s));
    l = __fmaf_rn(l, f, 1.f);
#pragma unroll
    for (int e = 0; e < 4; ++e) a[e] = __fmaf_rn(a[e], f, v[e]);
    m = s;
  } else {
    const float f = __expf(__fsub_rn(s, m));
    l = __fadd_rn(l, f);
#pragma unroll
    for (int e = 0; e < 4; ++e) a[e] = __fmaf_rn(v[e], f, a[e]);
  }
}

// rel_round_acc_add in parts, for the lean key loop (option attn_round_lean), which sums the logits of several
// (key, head) pairs at a time: each part the operations of rel_round_acc_add on the same values.
//
// warp_sum of each of x[0..N), the trees level by level and two trees to a register after their first level: a
// tree's lanes i and i ^ 16 hold the same value then, so x[2i]'s goes on in lanes 0..15 and x[2i + 1]'s in lanes
// 16..31 (the adds a lane does are those warp_sum does in that lane, and warp_sum leaves every lane the same sum);
// a last shuffle hands each half the other's sum.
template <int N>
__device__ __forceinline__ void rel_round_sums(float (&x)[N], int lane) {
  constexpr int P = (N + 1) / 2;
  float y[N], z[P], t[P];
#pragma unroll
  for (int i = 0; i < N; ++i) y[i] = __shfl_xor_sync(0xffffffffu, x[i], 16);
#pragma unroll
  for (int i = 0; i < N; ++i) x[i] = __fadd_rn(x[i], y[i]);
#pragma unroll
  for (int p = 0; p < P; ++p) z[p] = (2 * p + 1 < N && lane >= 16) ? x[2 * p + 1 < N ? 2 * p + 1 : 2 * p] : x[2 * p];
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
#pragma unroll
    for (int p = 0; p < P; ++p) t[p] = __shfl_xor_sync(0xffffffffu, z[p], o);
#pragma unroll
    for (int p = 0; p < P; ++p) z[p] = __fadd_rn(z[p], t[p]);
  }
#pragma unroll
  for (int p = 0; p < P; ++p) {
    if (2 * p + 1 < N) {
      const float other = __shfl_xor_sync(0xffffffffu, z[p], 16);
      x[2 * p] = lane < 16 ? z[p] : other;
      x[2 * p + 1] = lane < 16 ? other : z[p];
    } else {
      x[2 * p] = z[p];
    }
  }
}
// The exponential of the update of a head at running maximum m by a key of logit s: of the smaller minus the larger,
// which is the rounded difference with a minus sign either way (a rounded difference changes sign with its operands'
// order, and a difference of zero has the exponential 1 with either sign).
__device__ __forceinline__ float rel_round_factor(float m, float s) { return __expf(-fabsf(__fsub_rn(s, m))); }
// The update of a head that has had a key (m is not -INFINITY) by a key of logit s and f = rel_round_factor(m, s):
// the operations of rel_round_acc_add's two last branches, those of the branch that applies kept.
__device__ __forceinline__ void rel_round_take(float (&a)[4], float& m, float& l, float s, float f,
                                               const float (&v)[4]) {
  const bool up = s > m;
  l = up ? __fmaf_rn(l, f, 1.f) : __fadd_rn(l, f);
#pragma unroll
  for (int e = 0; e < 4; ++e) a[e] = up ? __fmaf_rn(a[e], f, v[e]) : __fmaf_rn(v[e], f, a[e]);
  m = up ? s : m;
}

// A lane holds four adjacent head dimensions and one component of the 16-dimensional relative query.
struct RelRoundHead {
  float q[4], a[4], r, sink, m, l;

  __device__ __forceinline__ void add(const float (&k)[4], const float (&v)[4], float bias, float scale) {
    rel_round_acc_add(a, m, l, q, r, sink, k, v, bias, scale);
  }
  // The lane's term of a key's logit: what rel_round_acc_add sums over the warp.
  __device__ __forceinline__ float term(const float (&k)[4], float bias, float scale) const {
    float d = 0.f;
#pragma unroll
    for (int e = 0; e < 4; ++e) d = __fmaf_rn(q[e], k[e], d);
    return __fmaf_rn(d, scale, __fmul_rn(r, bias));
  }
};

// The lean key loop's step for N keys in a row (1 or 2) of heads that have each had a key: the keys' N x 3 logits
// summed abreast, then the keys in their order, a key's three exponentials abreast.  rel_round_acc_add's values.
template <int N>
__device__ __forceinline__ void rel_round_keys(RelRoundHead (&head)[3], const float (&k)[N][4],
                                               const float (&v)[N][4], const float (&bias)[N], float scale,
                                               int lane) {
  constexpr int heads = 3;
  float s[N * heads];
#pragma unroll
  for (int u = 0; u < N; ++u) {
#pragma unroll
    for (int h = 0; h < heads; ++h) s[u * heads + h] = head[h].term(k[u], bias[u], scale);
  }
  rel_round_sums<N * heads>(s, lane);
#pragma unroll
  for (int u = 0; u < N; ++u) {
    float f[heads];
#pragma unroll
    for (int h = 0; h < heads; ++h) {
      s[u * heads + h] = __fsub_rn(s[u * heads + h], head[h].sink);
      f[h] = rel_round_factor(head[h].m, s[u * heads + h]);
    }
#pragma unroll
    for (int h = 0; h < heads; ++h) rel_round_take(head[h].a, head[h].m, head[h].l, s[u * heads + h], f[h], v[u]);
  }
}

// A CTA shares one load/dequantization of K and V between three query heads for a single row (2 CTAs/SM, zero
// spills, zero inner-loop SMEM reads). For multi-row rounds (DSpark R=2..8), grid.x = rows runs identical
// independent per-row CTAs sharing KV through L2 while guaranteeing bit-identical math to R=1 (Gate 4).
// A row owns absolute 16-key tiles starting with the tile containing its first visible key. Tile i goes to
// slot i % splits (i relative to that first tile), and key j goes to warp j % 8.
// A block's work for row `row` and KV head kvh: k_rel_round_gqa's, and k_rel_round_gqa_seqs' for its sequence (the
// same code in both kernels).  The row's splits are dealt over blocks: of n blocks, block cta takes the splits cta,
// cta + n, ... one after the other, each split's partial what a block of its own makes of it; n is the launch's
// count for the row's kind, a long row's (kRelRoundLongTiles) or a short one's (RelRoundCtas: any count gives the
// same partials), and the grid's blocks past n do nothing.
// Lean (option attn_round_lean): the key loop without a test a key.  A split's keys in range are a run of the
// warp's keys (only the row's first tile has keys before its first, only its last tile keys after its position), so
// the loop takes that run: its first key by rel_round_acc_add as it is (a head's first key takes no exponential),
// the others two at a time by rel_round_keys, their slots in the cache stepped from key to key instead of divided
// out (caches whose slots step so: rel_round_steps).  The same operations on the same values in the same order as
// the loop with its tests: the same bits.
// round_far: in a launch with the far kernel (option attn_round_far) a row whose far tiles that kernel took starts at
// the key after them (rel_round_span), and the warps that finish it merge its far partials after these
// (rel_round_output); where the launch is a programmatic dependent of the far kernel's, they wait for that kernel
// first (pdl_wait).
// Everything a block reads before that wait is written before the far kernel starts (dispatch_rel_attention: the
// far kernel is an ordinary launch after the prep), and the far partials are read after it alone.
template <bool FP8, bool Lean>
__device__ __forceinline__ void rel_round_gqa_block(const float* q, const float* r_q, const KvRef& kv,
                                                    const float* rel_bias, const float* sink, int ld_sink,
                                                    const float* gate, int ld_gate, int nh, int nkv, int rel_extent,
                                                    int window, float scale, const DevParams* P, int pos_add,
                                                    float* part, int splits, int* counts, const Out& out, int ld_out,
                                                    int row, int kvh, int cta, RelRoundCtas dealt,
                                                    RelRoundFar round_far) {
  pdl_trigger();
  constexpr int hd = 128, heads = 3;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int p = P->position + pos_add + row;
  const RelRoundSpan span = rel_round_span(p, rel_extent, window, round_far.least);
  const int first = span.first, first_tile = first / kRelRoundTile;
  const int used = rel_round_used(first, p, splits);
  const int ctas = p / kRelRoundTile - first_tile + 1 >= splits * kRelRoundLongTiles ? dealt.stream : dealt.brief;
  if (cta >= min(used, ctas)) return;

  __shared__ float2 s_ml[heads][kRelRoundWarps];
  __shared__ alignas(16) float s_numer[heads][kRelRoundWarps][hd];

  RelRoundHead head[heads];
#pragma unroll
  for (int h = 0; h < heads; ++h) {
    const int hh = kvh * heads + h;
    const size_t at = size_t(row) * nh + hh;
    auto& z = head[h];
    z.r = lane < 16 ? r_q[at * 16 + lane] : 0.f;
    z.sink = sink[size_t(row) * ld_sink + hh];
#pragma unroll
    for (int e = 0; e < 4; ++e) z.q[e] = q[at * hd + lane * 4 + e];
  }

  // The warp's keys n = 0, 1, ... of split sp: tile first_tile + sp + (n / 2) splits, offset (n % 2) 8, in the order
  // of the tiles and their offsets. kRelRoundAhead keys' loads are in flight while a key's sums run.
  static_assert(kRelRoundTile == 2 * kRelRoundWarps, "a tile is two keys a warp");
  const int last_tile = p / kRelRoundTile;
  auto keys_of = [&](int sp) { return 2 * ((last_tile - first_tile - sp) / splits + 1); };  // sp < used
  auto key_at = [&](int sp, int n) {
    return (first_tile + sp + (n >> 1) * splits) * kRelRoundTile + (n & 1) * kRelRoundWarps + warp;
  };
  auto bias_of = [&](int j) {
    const int dist = p - j;
    return dist < rel_extent && lane < 16 ? __ldg(rel_bias + size_t(dist) * 16 + lane) : 0.f;
  };
  RelRoundRaw<FP8> ahead[kRelRoundAhead]{};
  float bias_ahead[kRelRoundAhead] = {};

  // The lean loop's run of a split: `count` keys in range from the warp's key n_lo on, and the next of them to
  // load: its position jn, its slot sn, whether it is its tile's second key of the warp, and how many are left.
  // From a tile's first key of the warp to its second is 8 positions, from there to the first of the split's next
  // tile `hop`; a ring's slot past its end is `ring_mod` slots too far (KvRef::slot_of; rel_round_steps: the
  // caches whose slots step so).
  const int hop = splits * kRelRoundTile - kRelRoundWarps;
  const int ring_mod = kv.ring - kv.ring_pad;
  int n_lo = 0, count = 0, jn = 0, sn = 0, odd = 0, left = 0;
  auto load_next = [&](RelRoundRaw<FP8>& w, float& bias) {
    if (left <= 0) return;
    rel_round_load<FP8>(kv, sn, kvh, nkv, lane, w);
    bias = bias_of(jn);
    const int step = odd ? hop : kRelRoundWarps;
    jn += step;
    sn += step;
    if (kv.ring > 0 && sn >= kv.ring) sn -= ring_mod;
    odd ^= 1;
    --left;
  };
  // A split's first loads.
  auto begin = [&](int sp) {
    const int n_keys = keys_of(sp);
    if constexpr (Lean) {
      int n_hi = n_keys - 1;
      n_lo = key_at(sp, 0) >= first ? 0 : key_at(sp, 1) >= first ? 1 : 2;
      if (key_at(sp, n_hi) > p) n_hi -= key_at(sp, n_hi - 1) > p ? 2 : 1;
      count = max(0, n_hi - n_lo + 1);
      left = count;
      jn = key_at(sp, n_lo);
      sn = kv.slot_of(jn);
      odd = n_lo & 1;
#pragma unroll
      for (int d = 0; d < kRelRoundAhead; ++d) load_next(ahead[d], bias_ahead[d]);
    } else {
#pragma unroll
      for (int d = 0; d < kRelRoundAhead; ++d) {
        const int j = key_at(sp, d);
        if (d < n_keys && j >= first && j <= p) rel_round_load<FP8>(kv, kv.slot_of(j), kvh, nkv, lane, ahead[d]);
      }
    }
  };
  // The lean loop's next two keys, or its last one, out of their places in the lookahead (which take the next keys
  // to load).
  auto pair = [&](RelRoundRaw<FP8>& a0, float& b0, RelRoundRaw<FP8>& a1, float& b1) {
    float k[2][4], v[2][4];
    rel_round_widen<FP8>(a0, k[0], v[0]);
    rel_round_widen<FP8>(a1, k[1], v[1]);
    const float bias[2] = {b0, b1};
    load_next(a0, b0);
    load_next(a1, b1);
    rel_round_keys<2>(head, k, v, bias, scale, lane);
  };
  auto single = [&](const RelRoundRaw<FP8>& a0, float b0) {
    float k[1][4], v[1][4];
    rel_round_widen<FP8>(a0, k[0], v[0]);
    const float bias[1] = {b0};
    rel_round_keys<1>(head, k, v, bias, scale, lane);
  };

  begin(cta);
  for (int sp = cta;;) {
#pragma unroll
    for (int h = 0; h < heads; ++h) {
      head[h].m = -INFINITY;
      head[h].l = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) head[h].a[e] = 0.f;
    }
    if constexpr (Lean) {
      if (count > 0) {
        {
          const RelRoundRaw<FP8> w = ahead[0];
          const float bias = bias_ahead[0];
          load_next(ahead[0], bias_ahead[0]);
          float k[4], v[4];
          rel_round_widen<FP8>(w, k, v);
#pragma unroll
          for (int h = 0; h < heads; ++h) head[h].add(k, v, bias, scale);
        }
        if (head[0].m == -INFINITY || head[1].m == -INFINITY || head[2].m == -INFINITY) {
          // A first logit of -INFINITY leaves its head without a key: the split's other keys by rel_round_acc_add.
          for (int u = 1; u < count; ++u) {
            const int j = key_at(sp, n_lo + u);
            RelRoundRaw<FP8> w;
            rel_round_load<FP8>(kv, kv.slot_of(j), kvh, nkv, lane, w);
            float k[4], v[4];
            rel_round_widen<FP8>(w, k, v);
            const float bias = bias_of(j);
#pragma unroll
            for (int h = 0; h < heads; ++h) head[h].add(k, v, bias, scale);
          }
        } else {
          // Key u of the run waits in the lookahead's place u % 4.
          int u = 1;
          for (; u + 3 < count; u += 4) {
            pair(ahead[1], bias_ahead[1], ahead[2], bias_ahead[2]);
            pair(ahead[3], bias_ahead[3], ahead[0], bias_ahead[0]);
          }
          const int rest = count - u;
          if (rest >= 2) pair(ahead[1], bias_ahead[1], ahead[2], bias_ahead[2]);
          if (rest == 3) single(ahead[3], bias_ahead[3]);
          else if (rest == 1) single(ahead[1], bias_ahead[1]);
        }
      }
    } else {
      const int n_keys = keys_of(sp);
      for (int n0 = 0; n0 < n_keys; n0 += kRelRoundAhead) {
#pragma unroll
        for (int d = 0; d < kRelRoundAhead; ++d) {
          const int n = n0 + d, j = key_at(sp, n), jn2 = key_at(sp, n + kRelRoundAhead);
          if (n >= n_keys) break;
          const RelRoundRaw<FP8> w = ahead[d];
          if (n + kRelRoundAhead < n_keys && jn2 >= first && jn2 <= p)
            rel_round_load<FP8>(kv, kv.slot_of(jn2), kvh, nkv, lane, ahead[d]);
          if (j < first || j > p) continue;
          float k[4], v[4];
          rel_round_widen<FP8>(w, k, v);
          const float bias = bias_of(j);
#pragma unroll
          for (int h = 0; h < heads; ++h) head[h].add(k, v, bias, scale);
        }
      }
    }
    // The block's next split: its first keys' loads in flight while this split's stripes are reduced.
    const int next = sp + ctas;
    if (next < used) begin(next);

#pragma unroll
    for (int h = 0; h < heads; ++h) {
      const auto& z = head[h];
      if (!lane) s_ml[h][warp] = make_float2(z.m, z.l);
      reinterpret_cast<float4*>(s_numer[h][warp])[lane] = make_float4(z.a[0], z.a[1], z.a[2], z.a[3]);
    }
    __syncthreads();

    // One warp per query head publishes its partial. Transpose the eight key stripes back to consecutive columns.
    if (warp < heads) {
      const int h = warp, hh = kvh * heads + h;
      const float2 stripe = s_ml[h][lane % kRelRoundWarps];
      float M = stripe.x;
#pragma unroll
      for (int k = kRelRoundWarps / 2; k; k >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, k));
      const float weight = M == -INFINITY ? 0.f : __expf(__fsub_rn(stripe.x, M));
      float L = __fmul_rn(stripe.y, weight);
#pragma unroll
      for (int k = kRelRoundWarps / 2; k; k >>= 1) L += __shfl_xor_sync(0xffffffffu, L, k);
      float* pr = part + (size_t(row) * nh + hh) * splits * (hd + 2);
      if (!lane) {
        pr[sp] = M;
        pr[splits + sp] = L;
      }
      float acc[4] = {};
#pragma unroll
      for (int w = 0; w < kRelRoundWarps; ++w) {
        const float f = __shfl_sync(0xffffffffu, weight, w);
#pragma unroll
        for (int g = 0; g < 4; ++g) acc[g] = __fmaf_rn(s_numer[h][w][g * 32 + lane], f, acc[g]);
      }
#pragma unroll
      for (int g = 0; g < 4; ++g) pr[2 * splits + sp * hd + g * 32 + lane] = acc[g];
    }
    if (next >= used) break;
    __syncthreads();  // the next split's stripes go where this one's were read
    sp = next;
  }
  if (!counts) return;

  // Every writer fences its partial stores device-wide before the block arrives; the block that arrives last fences
  // again before its warps read the others' partials (through L2: __ldcg). No block waits for another. Plain
  // atomics and fences, not <cuda/atomic>: on Windows that header brings in <windows.h>, whose macros collide.
  __threadfence();
  __syncthreads();
  __shared__ int finish;
  if (tid == 0) {
    int* count_all = counts + size_t(row) * nkv + kvh;
    const int took = (used - 1 - cta) / ctas + 1;  // the block's splits
    finish = atomicAdd(count_all, took) + took == used;
    if (finish) {
      __threadfence();
      *count_all = 0;  // zero between stream-ordered calls and graph replays
    }
  }
  __syncthreads();
  if (finish && warp < heads) {
    // Launched abreast of the far kernel (dispatch_rel_attention), the row's far partials are complete once that
    // kernel is: no other block of this one waits.
    pdl_wait();
    rel_round_output(part, gate, ld_gate, nh, row, kvh * heads + warp, splits, used, round_far.part, span.far_used, out,
                     ld_out);
  }
}

// grid (rows, nkv, the larger of dealt's counts): a row's splits dealt over blocks (rel_round_gqa_block).
template <bool FP8, bool Lean>
__global__ void __launch_bounds__(32 * kRelRoundWarps, 2)
    k_rel_round_gqa(const float* q, const float* r_q, KvRef kv, const float* rel_bias, const float* sink, int ld_sink,
                    const float* gate, int ld_gate, int nh, int nkv, int rel_extent, int window, float scale,
                    const DevParams* P, int pos_add, float* part, int splits, int* counts, Out out, int ld_out,
                    RelRoundCtas dealt, RelRoundFar round_far) {
  rel_round_gqa_block<FP8, Lean>(q, r_q, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, rel_extent, window,
                                 scale, P, pos_add, part, splits, counts, out, ld_out, blockIdx.x, blockIdx.y,
                                 blockIdx.z, dealt, round_far);
}

// rel_attention_seqs' kernel at head dim 128, three query heads a KV head and relative dim 16: grid (the launch's
// rows, nkv, the larger of dealt's counts); a row's blocks k_rel_round_gqa's of its sequence's own launch (the
// launch's row of q, r_q, sink, gate, the partials, the counters and out; the sequence's position and cache).
template <bool FP8, bool Lean>
__global__ void __launch_bounds__(32 * kRelRoundWarps, 2)
    k_rel_round_gqa_seqs(const RelSeq* seqs, const float* q, const float* r_q, const float* rel_bias,
                         const float* sink, int ld_sink, const float* gate, int ld_gate, int nh, int nkv,
                         int rel_extent, int window, float scale, float* part, int splits, int* counts, Out out,
                         int ld_out, RelRoundCtas dealt, RelRoundFar round_far) {
  const RelSeq s = seqs[blockIdx.x];
  if (s.rows <= 0) {
    pdl_trigger();
    return;
  }
  rel_round_gqa_block<FP8, Lean>(q, r_q, s.kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, rel_extent, window,
                                 scale, s.P, -s.first, part, splits, counts, out, ld_out, blockIdx.x, blockIdx.y,
                                 blockIdx.z, dealt, round_far);
}

// A block of the far kernel: a KV head's three query heads, a warp a head's rows, kRelRoundFarRows of them; over an
// FP8 cache five warps more, which take the tiles' bytes to binary16 while the three compute (a tile's conversion is
// as long as its tensor-core work, so three warps doing both would take a tile twice as long).
constexpr int kRelRoundFarRows = 16;
__host__ __device__ constexpr int rel_round_far_threads(bool fp8) { return (fp8 ? 8 : 3) * 32; }

// The far kernel's shared memory: two sets of a K and a V tile, and the queries' staging.
constexpr size_t rel_round_far_smem() {
  constexpr int HD = 128, LD = HD + 8;
  return size_t(4 * kRelRoundFarTile + 3 * kRelRoundFarRows) * LD * sizeof(kv16);
}
static_assert(rel_round_far_smem() <= 48 * 1024,
              "the far kernel's dynamic shared memory is what every device gives a kernel that asks for no more");

// The far tiles of a round's rows (option attn_round_far; head dim 128, three query heads a KV head, no sliding
// window, a cache of a slot a position): a block's work for the rows [row0, row0 + nrows) of one sequence (16 at
// most), a KV head and one far split, k_rel_round_far's and k_rel_round_far_seqs' (the same code in both kernels).
// A warp holds a query head's rows, rounded to binary16, in registers; the block takes the split's tiles split,
// split + kRelRoundFarSplits, ... in their order, K and V of the next one arriving (cp.async; an FP8 tile's bytes
// through the registers of the block's other warps, which convert them as the prompt passes' kernels do, the bytes
// of the tile after it in flight meanwhile) while the three warps compute this one: QK^T
// on mma.m16n8k16 (binary16 values, float32 sums), each logit fma(sum, scale, -sink), the row's running maximum, the
// weights __expf(logit - maximum) summed in float32 and rounded to binary16 for PV on the tensor cores.  A row takes
// the tiles its own position gives it (rel_round_far_tiles): in a tile another row of the group has and it has not,
// its weights are zero and its maximum, sum and numerators stay as they were, so a row's partial is the same
// whatever rows share its block (an MMA's sum for a row and a key reads that row and that key alone).  The block
// leaves each of its rows that has a tile of the split one partial a head in `round_far` (maximum, sum, 128
// numerators); rel_round_output merges them after the near keys' partials.
template <bool FP8>
__device__ __forceinline__ void rel_round_far_block(unsigned char* sm_raw, const float* q, const KvRef& kv,
                                                    const float* sink, int ld_sink, int nh, int nkv, int rel_extent,
                                                    float scale, const DevParams* P, int pos_add, RelRoundFar round_far,
                                                    int row0, int nrows, int kvh, int split) {
  pdl_trigger();
  constexpr int HD = 128, KT = kRelRoundFarTile, LD = HD + 8, NT = HD / 8, ST = KT / 8, F = kRelRoundFarSplits;
  constexpr int RG = kRelRoundFarRows, TH = rel_round_far_threads(FP8);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bool head = warp < 3;  // a warp with a query head's rows; the others only move K and V
  const int h = kvh * 3 + warp;
  const int p0 = P->position + pos_add + row0;
  // The far tiles of this lane's two rows (g and g + 8 of the group), and the block's: the group's last row has the
  // most.
  int tiles[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int r = g + 8 * half;
    tiles[half] = r < nrows ? rel_round_far_tiles(p0 + r, rel_extent, round_far.least) : 0;
  }
  const int most = rel_round_far_tiles(p0 + nrows - 1, rel_extent, round_far.least);
  const int n = most > split ? (most - 1 - split) / F + 1 : 0;
  if (n <= 0) return;

  // Tile i of the block in set i & 1.
  kv16(*Ks)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw);
  kv16(*Vs)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw + size_t(2 * KT) * LD * sizeof(kv16));
  kv16(*Qs)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw + size_t(4 * KT) * LD * sizeof(kv16));

  // An FP8 tile's bytes: 256 pieces of 16 dims of K and of V with their scales, in the registers of the warps
  // without a head (PER pieces a thread at most).
  constexpr int PIECES = KT * (HD / 16), MOVERS = TH > 96 ? TH - 96 : 1;
  constexpr int PER = FP8 ? (PIECES + MOVERS - 1) / MOVERS : 1;
  struct Piece {
    uint4 k, v;
    float ks, vs;
  };
  [[maybe_unused]] Piece next[PER];
  [[maybe_unused]] auto fetch = [&](int i) {
    const int ti = split + i * F;
#pragma unroll
    for (int u = 0; u < PER; ++u) {
      const int x = tid - 96 + u * MOVERS;
      if (x >= PIECES) break;
      const int pos = ti * KT + (x >> 3);
      const size_t at = (size_t(pos) * nkv + kvh) * HD + ((x & 7) << 4);
      next[u].k = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.k) + at);
      next[u].v = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.v) + at);
      next[u].ks = kv.kscales(pos)[size_t(pos) * nkv + kvh];
      next[u].vs = kv.vscales(pos)[size_t(pos) * nkv + kvh];
    }
  };
  [[maybe_unused]] auto unpack = [&](int i) {
    const int buf = i & 1;
#pragma unroll
    for (int u = 0; u < PER; ++u) {
      const int x = tid - 96 + u * MOVERS;
      if (x >= PIECES) break;
      const int r = x >> 3, col = (x & 7) << 4;
      const float ksc = next[u].ks, vsc = next[u].vs;
      float kf[8], vf[8];
      e4m3x4_to_float(next[u].k.x, kf);
      e4m3x4_to_float(next[u].k.y, kf + 4);
      e4m3x4_to_float(next[u].v.x, vf);
      e4m3x4_to_float(next[u].v.y, vf + 4);
      *reinterpret_cast<uint4*>(&Ks[buf][r][col]) =
          make_uint4(pack_f16(kf[0] * ksc, kf[1] * ksc), pack_f16(kf[2] * ksc, kf[3] * ksc),
                     pack_f16(kf[4] * ksc, kf[5] * ksc), pack_f16(kf[6] * ksc, kf[7] * ksc));
      *reinterpret_cast<uint4*>(&Vs[buf][r][col]) =
          make_uint4(pack_f16(vf[0] * vsc, vf[1] * vsc), pack_f16(vf[2] * vsc, vf[3] * vsc),
                     pack_f16(vf[4] * vsc, vf[5] * vsc), pack_f16(vf[6] * vsc, vf[7] * vsc));
      e4m3x4_to_float(next[u].k.z, kf);
      e4m3x4_to_float(next[u].k.w, kf + 4);
      e4m3x4_to_float(next[u].v.z, vf);
      e4m3x4_to_float(next[u].v.w, vf + 4);
      *reinterpret_cast<uint4*>(&Ks[buf][r][col + 8]) =
          make_uint4(pack_f16(kf[0] * ksc, kf[1] * ksc), pack_f16(kf[2] * ksc, kf[3] * ksc),
                     pack_f16(kf[4] * ksc, kf[5] * ksc), pack_f16(kf[6] * ksc, kf[7] * ksc));
      *reinterpret_cast<uint4*>(&Vs[buf][r][col + 8]) =
          make_uint4(pack_f16(vf[0] * vsc, vf[1] * vsc), pack_f16(vf[2] * vsc, vf[3] * vsc),
                     pack_f16(vf[4] * vsc, vf[5] * vsc), pack_f16(vf[6] * vsc, vf[7] * vsc));
    }
  };
  // A binary16 tile: 512 pieces of 8 values of K and of V, straight into its set.
  [[maybe_unused]] auto issue = [&](int i) {
    const kv16* Kc = static_cast<const kv16*>(kv.k);
    const kv16* Vc = static_cast<const kv16*>(kv.v);
    const int ti = split + i * F, buf = i & 1;
    for (int x = tid; x < KT * (HD / 8); x += TH) {
      const int r = x >> 4, c = (x & 15) << 3;
      const size_t at = (size_t(ti * KT + r) * nkv + kvh) * HD + c;
      cp_async16(&Ks[buf][r][c], Kc + at);
      cp_async16(&Vs[buf][r][c], Vc + at);
    }
    cp_async_commit();
  };
  // The first tile's bytes on their way while the queries are staged.
  if constexpr (FP8) {
    if (!head) fetch(0);
  } else {
    issue(0);
  }

  // The block's queries in binary16, head after head, then each warp's rows into its registers.
  for (int i = tid; i < 3 * RG * (HD / 2); i += TH) {
    const int rr = i / (HD / 2), c = 2 * (i % (HD / 2)), r = rr % RG, hh = kvh * 3 + rr / RG;
    float2 v = make_float2(0.f, 0.f);
    if (r < nrows) v = *reinterpret_cast<const float2*>(q + (size_t(row0 + r) * nh + hh) * HD + c);
    *reinterpret_cast<__half2*>(&Qs[rr][c]) = __floats2half2_rn(v.x, v.y);
  }
  __syncthreads();
  uint32_t q_reg[HD / 16][4];
  if (head) {
#pragma unroll
    for (int kk = 0; kk < HD; kk += 16)
      ldmatrix_x4(q_reg[kk / 16], &Qs[warp * RG + (lane & 15)][kk + (lane >> 4) * 8]);
  }

  float o[NT][4];
#pragma unroll
  for (int nn = 0; nn < NT; ++nn) o[nn][0] = o[nn][1] = o[nn][2] = o[nn][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f}, sv[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int r = g + 8 * half;
    sv[half] = head && r < nrows ? sink[size_t(row0 + r) * ld_sink + h] : 0.f;
  }

  // The block's tile i for this warp's rows: QK^T, the online softmax, PV.
  auto run_tile = [&](int i) {
    const int ti = split + i * F, buf = i & 1;
    float s[ST][4];
#pragma unroll
    for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < HD; kk += 16) {
#pragma unroll
      for (int j = 0; j < ST; ++j) {
        uint32_t b[2];
        ldmatrix_x2(b, &Ks[buf][j * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]);
        mma_f16(s[j], q_reg[kk / 16], b);
      }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const bool on = ti < tiles[half];
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < ST; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& v = s[j][2 * half + e];
          v = __fmaf_rn(v, scale, -sv[half]);
          mx = fmaxf(mx, v);
        }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float mnew = on ? fmaxf(m[half], mx) : m[half];
      if (mnew > m[half]) {
        const float alpha = __expf(__fsub_rn(m[half], mnew));
        m[half] = mnew;
        l[half] = __fmul_rn(l[half], alpha);
#pragma unroll
        for (int nn = 0; nn < NT; ++nn) {
          o[nn][2 * half] = __fmul_rn(o[nn][2 * half], alpha);
          o[nn][2 * half + 1] = __fmul_rn(o[nn][2 * half + 1], alpha);
        }
      }
      // A row without the tile, or whose logits have all been -INFINITY so far: no weight.
      const bool live = on && mnew > -INFINITY;
#pragma unroll
      for (int j = 0; j < ST; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& v = s[j][2 * half + e];
          v = live ? __expf(__fsub_rn(v, mnew)) : 0.f;
          l[half] = __fadd_rn(l[half], v);
        }
    }
#pragma unroll
    for (int kk = 0; kk < KT; kk += 16) {
      const int j = kk / 8;
      const uint32_t a[4] = {pack_f16(s[j][0], s[j][1]), pack_f16(s[j][2], s[j][3]),
                             pack_f16(s[j + 1][0], s[j + 1][1]), pack_f16(s[j + 1][2], s[j + 1][3])};
#pragma unroll
      for (int nn = 0; nn < NT; ++nn) {
        uint32_t b[2];
        rel_ldmatrix_x2_trans(b, &Vs[buf][kk + (lane & 15)][nn * 8]);
        mma_f16(o[nn], a, b);
      }
    }
  };

  if constexpr (FP8) {
    // The warps without a head keep a tile ahead of the three: tile i + 1 into its set out of the registers, the
    // bytes of tile i + 2 into the registers, while those compute tile i.
    if (!head) {
      unpack(0);
      if (1 < n) fetch(1);
    }
    for (int i = 0; i < n; ++i) {
      __syncthreads();  // tile i is in its set, and no warp reads the other set any more
      if (head) {
        run_tile(i);
      } else if (i + 1 < n) {
        unpack(i + 1);
        if (i + 2 < n) fetch(i + 2);
      }
    }
  } else {
    for (int i = 0; i < n; ++i) {
      cp_async_wait<0>();
      __syncthreads();  // tile i is in its set, and no warp reads the other set any more
      if (i + 1 < n) issue(i + 1);
      run_tile(i);
    }
  }

  if (!head) return;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float sum = l[half];
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 1));
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 2));
    if (tiles[half] <= split) continue;  // a row without a tile of this split: no partial
    float* fr = round_far.part + (size_t(row0 + g + 8 * half) * nh + h) * F * (HD + 2);
    if (t == 0) {
      fr[split] = m[half];
      fr[F + split] = sum;
    }
#pragma unroll
    for (int nn = 0; nn < NT; ++nn)
      *reinterpret_cast<float2*>(fr + 2 * F + split * HD + nn * 8 + 2 * t) =
          make_float2(o[nn][2 * half], o[nn][2 * half + 1]);
  }
}

// grid (the launch's groups of kRelRoundFarRows rows, nkv, kRelRoundFarSplits): rel_round_far_block.
template <bool FP8>
__global__ void __launch_bounds__(rel_round_far_threads(FP8))
    k_rel_round_far(const float* q, KvRef kv, const float* sink, int ld_sink, int nh, int nkv, int rel_extent,
                    float scale, const DevParams* P, int pos_add, RelRoundFar round_far, int rows) {
  extern __shared__ __align__(16) unsigned char sm_raw[];
  const int row0 = blockIdx.x * kRelRoundFarRows;
  rel_round_far_block<FP8>(sm_raw, q, kv, sink, ld_sink, nh, nkv, rel_extent, scale, P, pos_add, round_far, row0,
                           min(kRelRoundFarRows, rows - row0), blockIdx.y, blockIdx.z);
}

// rel_attention_seqs' far kernel: grid (the launch's rows, nkv, kRelRoundFarSplits); the blocks of a sequence's
// rows first, first + kRelRoundFarRows, ... are k_rel_round_far's of the sequence's own launch for the group of rows
// that starts there (the launch's rows of q, sink and the far partials; the sequence's position and cache), the
// other rows' blocks do nothing.
template <bool FP8>
__global__ void __launch_bounds__(rel_round_far_threads(FP8))
    k_rel_round_far_seqs(const RelSeq* seqs, const float* q, const float* sink, int ld_sink, int nh, int nkv,
                         int rel_extent, float scale, RelRoundFar round_far) {
  extern __shared__ __align__(16) unsigned char sm_raw[];
  const int row = blockIdx.x;
  const RelSeq s = seqs[row];
  const int at = row - s.first;
  if (s.rows <= 0 || at % kRelRoundFarRows != 0) {
    pdl_trigger();
    return;
  }
  rel_round_far_block<FP8>(sm_raw, q, s.kv, sink, ld_sink, nh, nkv, rel_extent, scale, s.P, -s.first, round_far, row,
                           min(kRelRoundFarRows, s.rows - at), blockIdx.y, blockIdx.z);
}

template <int HD, bool FP8>
bool launch_rel_flash(const float* q, const float* r, KvRef kv, const float* rel_bias, const float* sink, int ld_sink,
                      const float* gate, int ld_gate, int nh, int nkv, int d_rel, int rel_extent, int window, int rows,
                      float scale, const DevParams* P, float* out, int ld_out, const Launch& L, int pos_add,
                      const RelWindow& win, bool q8 = false) {
  if (d_rel > 64 || (q8 && (out || win.state || HD % 32 || !FP8))) return false;
  // Option attn_far_tiles: where the caller lends the pass a softmax state (RelWindow::far_state), the far kernel
  // takes the key tiles beyond the bias extent first, and the pass's other kernel goes on from the state it leaves.
  float* state = win.state;
  int far_on = 0;
  if constexpr (HD == 128) {
    if (win.far_state && !win.state && opts(L).attn_far_tiles && nkv > 0 && nh == 3 * nkv && window <= 0 &&
        kv.ring <= 0 && rel_bias && d_rel > 0 && rel_extent > 0) {
      static const bool ready_far = set_dynamic_smem(k_rel_flash_prefill_far<FP8>, rel_flash_far_smem(FP8));
      if (ready_far) {
        const dim3 grid(nkv, ceil_div(rows, kRelFarRows));
        k_rel_flash_prefill_far<FP8><<<grid, kRelFarThreads, rel_flash_far_smem(FP8), L.st>>>(
            q, kv, sink, ld_sink, nh, nkv, rel_extent, rows, scale, P, pos_add, win.far_state);
        state = win.far_state;
        far_on = 1;
      }
    }
  }
  const int k_lo = win.state ? win.k_lo : 0;
  const int k_hi = win.state ? win.k_hi : INT_MAX;
  const int first_win = win.state ? int(win.first) : 1;
  const int last_win = win.state ? int(win.last) : 1;
  const Out dst = (!win.state || win.last) ? (out ? Out{out, nullptr, nullptr} : split_out(L, rows, nh * HD, q8))
                                           : Out{nullptr, nullptr, nullptr};
  if constexpr (HD == 128) {
    // The pass's block, as option attn_gqa_block counts them: 0 a head (the kernels below), 1 a KV head's query group
    // with 32 rows of each head, 2 the group with 64 rows of each.  The option's default (-1) takes the block this
    // GPU's table gives the pass (rel_flash_block: the group's 64 rows without a rule).  The group's 64 rows run where
    // their shared memory holds the bias rows (d_rel <= 32) and the pass has more than 32 rows; elsewhere the group's 32.
    const KernelOptions& o = opts(L);
    const int block = !(nkv > 0 && nh == 3 * nkv) ? 0
                      : o.attn_gqa_block >= 0     ? o.attn_gqa_block
                      : rel_flash_block(o.tuning, own_table(o), nh, nkv, HD, FP8, d_rel, rel_extent, window, rows);
    if (block == 2) {
      static const bool ready_gqa3_w4 =
          set_dynamic_smem(k_rel_flash_prefill_gqa3<FP8, 4>, rel_flash_gqa3_smem<4>(32));
      if (ready_gqa3_w4 && d_rel <= 32 && rows > 32) {
        const size_t smem = rel_flash_gqa3_smem<4>(d_rel);
        k_rel_flash_prefill_gqa3<FP8, 4><<<dim3(nkv, ceil_div(rows, 64)), 384, smem, L.st>>>(
            q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window, rows, scale, P,
            pos_add, k_lo, k_hi, first_win, last_win, state, dst, ld_out, far_on);
        return true;
      }
    }
    if (block != 0) {
      const size_t smem = rel_flash_gqa3_smem<2>(d_rel);
      static const bool ready_gqa3 = set_dynamic_smem(k_rel_flash_prefill_gqa3<FP8, 2>, rel_flash_gqa3_smem<2>(64));
      (void)ready_gqa3;
      k_rel_flash_prefill_gqa3<FP8, 2><<<dim3(nkv, ceil_div(rows, 32)), 192, smem, L.st>>>(
          q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window, rows, scale, P, pos_add,
          k_lo, k_hi, first_win, last_win, state, dst, ld_out, far_on);
      return true;
    }
  }
  const bool rb_stage = opts(L).attn_rb_stage && d_rel == 16;
  const bool kv_prefetch = FP8 && opts(L).attn_kv_prefetch;
  static const bool ready = set_dynamic_smem(k_rel_flash_prefill<HD, FP8>, rel_flash_smem<HD>(64, true));
  (void)ready;
  auto run = [&](auto kernel, int blocks_x, int threads, size_t smem) {
    kernel<<<dim3(blocks_x, ceil_div(rows, 64)), threads, smem, L.st>>>(
        q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window, rows, scale, P, pos_add,
        k_lo, k_hi, first_win, last_win, state, dst, ld_out, int(rb_stage), int(kv_prefetch), far_on);
  };
  if constexpr (HD == 128) {
    if (opts(L).attn_full_tiles) {
      const bool rb_stage_eff =
          rb_stage && d_rel == 16 && rel_extent > 0 && rel_bias != nullptr &&
          (reinterpret_cast<uintptr_t>(rel_bias) & 15u) == 0;
      if (rows > 64 && (window <= 0 || window > 1024)) {
        static const bool ready_w8 = set_dynamic_smem(
            k_rel_flash_prefill_hd128_fast<FP8, 8>,
            std::max(rel_flash_hd128_fast_smem<8>(64, false), rel_flash_hd128_fast_smem<8>(16, true)));
        const size_t smem8 = rel_flash_hd128_fast_smem<8>(d_rel, rb_stage_eff);
        if (ready_w8) {
          k_rel_flash_prefill_hd128_fast<FP8, 8><<<dim3(nh, ceil_div(rows, 128)), 256, smem8, L.st>>>(
              q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window, rows, scale, P,
              pos_add, k_lo, k_hi, first_win, last_win, state, dst, ld_out, int(rb_stage_eff), int(kv_prefetch),
              far_on);
          return true;
        }
      }
      static const bool ready_w4 = set_dynamic_smem(
          k_rel_flash_prefill_hd128_fast<FP8, 4>,
          std::max(rel_flash_hd128_fast_smem<4>(64, false), rel_flash_hd128_fast_smem<4>(16, true)));
      const size_t smem4 = rel_flash_hd128_fast_smem<4>(d_rel, rb_stage_eff);
      if (ready_w4) {
        k_rel_flash_prefill_hd128_fast<FP8, 4><<<dim3(nh, ceil_div(rows, 64)), 128, smem4, L.st>>>(
            q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window, rows, scale, P,
            pos_add, k_lo, k_hi, first_win, last_win, state, dst, ld_out, int(rb_stage_eff), int(kv_prefetch), far_on);
        return true;
      }
    }
  }
  run(k_rel_flash_prefill<HD, FP8>, nh, 128, rel_flash_smem<HD>(d_rel, rb_stage));
  return true;
}

template <int HD>
bool launch_rel_gqa(const float* q, const float* r, KvRef kv, const float* rel_bias, const float* sink, int ld_sink,
                    int nh, int nkv, int d_rel, int rel_extent, int window, int rows, float scale, const DevParams* P,
                    float* partial, int eff_splits, cudaStream_t st, int pos_add, int k_lo, int k_hi) {
  if (nkv <= 0 || nh % nkv != 0) return false;
  const int G = nh / nkv;
  const dim3 grid(rows, nkv, eff_splits);
#define FLYX_REL_GQA(G_)                                                                                               \
  if (G == (G_)) {                                                                                                     \
    if (kv.fp8())                                                                                                      \
      k_rel_attention_gqa<HD, G_, true><<<grid, 128, 0, st>>>(q, r, kv, rel_bias, sink, ld_sink, nh, nkv, d_rel,       \
                                                              rel_extent, window, scale, P, partial, pos_add,          \
                                                              eff_splits, k_lo, k_hi);                                 \
    else                                                                                                               \
      k_rel_attention_gqa<HD, G_, false><<<grid, 128, 0, st>>>(q, r, kv, rel_bias, sink, ld_sink, nh, nkv, d_rel,      \
                                                               rel_extent, window, scale, P, partial, pos_add,         \
                                                               eff_splits, k_lo, k_hi);                                \
    return true;                                                                                                       \
  }
  FLYX_REL_GQA(1) FLYX_REL_GQA(2) FLYX_REL_GQA(3) FLYX_REL_GQA(4)
  if constexpr (HD <= 128) {
    FLYX_REL_GQA(6) FLYX_REL_GQA(8)
  }
#undef FLYX_REL_GQA
  return false;
}

// k_rel_round_gqa's split cap, fixed whatever the GPU and the rows of a launch (up to 2 splits/lane in
// rel_round_output): identical reduction order across GPUs and across plain vs speculative rounds (Gate 4).
constexpr int kAttnRelMaxSplits = 48;
static_assert(kAttnRelMaxSplits <= 48 && kRelRoundFarSplits <= 16,
              "rel_round_output: the lanes 16..31 have no near split lane + 32 and own a far split each");
static_assert(kAttnRelMaxSplits + kRelRoundFarSplits == kRelRoundPartSplits,
              "the splits a caller's partials hold for the near and the far partials (kernels.cuh)");

// Whether a launch at this head shape is the grouped round kernel's (k_rel_round_gqa: both dispatchers' branch).
bool rel_round_shape(const Launch& L, int hd, int nh, int nkv, int d_rel) {
  return hd == 128 && nkv > 0 && nh == 3 * nkv && d_rel == 16 && opts(L).attention != kAttnPerHead;
}

// Option attn_round_far: the far rule's `least` for a round's launch over cache `kv` (0: the launch has no far
// kernel): a layer without a sliding window over a cache of a slot a position, in a launch whose partial buffer
// holds the far partials after `slots` near splits (kRelRoundPartSplits: a round's; a prompt pass's last rows have
// fewer).
int rel_round_far_least(const Launch& L, bool slot_a_position, int rel_extent, int window, int splits, int slots) {
  return window <= 0 && slot_a_position && rel_extent > 0 && splits >= slots + kRelRoundFarSplits
             ? std::max(0, opts(L).attn_round_far)
             : 0;
}
// The far kernel's launch before the near kernel's on the same stream, and what the near kernel takes of it.
template <bool FP8>
RelRoundFar launch_rel_round_far(const float* q, const KvRef& kv, const float* sink, int ld_sink, int nh, int nkv,
                                 int rel_extent, int rows, float scale, const DevParams* P, int pos_add,
                                 float* partial, int slots, int least, const Launch& L) {
  if (least <= 0) return {nullptr, 0};
  const RelRoundFar round_far{partial + attention_partial_floats(rows, nh, 128, slots), least};
  k_rel_round_far<FP8><<<dim3(ceil_div(rows, kRelRoundFarRows), nkv, kRelRoundFarSplits), rel_round_far_threads(FP8),
                         rel_round_far_smem(), L.st>>>(q, kv, sink, ld_sink, nh, nkv, rel_extent, scale, P, pos_add,
                                                       round_far, rows);
  return round_far;
}
template <bool FP8>
RelRoundFar launch_rel_round_far_seqs(const RelSeq* seqs, const float* q, const float* sink, int ld_sink, int nh,
                                      int nkv, int rel_extent, int rows, float scale, float* partial, int slots,
                                      int least, const Launch& L) {
  if (least <= 0) return {nullptr, 0};
  const RelRoundFar round_far{partial + attention_partial_floats(rows, nh, 128, slots), least};
  k_rel_round_far_seqs<FP8><<<dim3(rows, nkv, kRelRoundFarSplits), rel_round_far_threads(FP8), rel_round_far_smem(),
                              L.st>>>(seqs, q, sink, ld_sink, nh, nkv, rel_extent, scale, round_far);
  return round_far;
}

// Whether the lean key loop takes a cache: its slots step from one key of a warp to its next (a slot a position; or
// a ring without a sink that no step of a split laps).  Other caches take the loop with its tests.
bool rel_round_steps(const KvRef& kv, int slots) {
  return kv.ring <= 0 || (kv.sink == 0 && slots * kRelRoundTile - kRelRoundWarps < kv.ring - kv.ring_pad);
}

// The blocks k_rel_round_gqa deals a row's `slots` splits of one KV head over, by the row's kind (RelRoundCtas), in a
// launch of `rows` rows.  A count changes where and when a split's sums run, never a partial; option attn_round_ctas
// names one count for both kinds.  Otherwise, from the blocks of the kernel the GPU runs at once (its occupancy):
// - a row of short splits (a sliding window, a short context): a block's time is its latency, not its keys, and the
//   launch's time the waves of blocks it takes: no more blocks than kRelRoundWaves waves of them.  (Sixteen rows of
//   Inkling-2-Mini over full windows on an RTX PRO 6000 Blackwell, us a visit: 52 with a block a split, 16 waves; 40
//   with 8 blocks a row and KV head.)
// - a long row (kRelRoundLongTiles): a block a split, as the blocks' work is what bounds a launch of several rows.
//   But one or two rows (kRelRoundStreamRows) over a binary16 cache read their keys faster than memory delivers
//   them, and the blocks that wait for a slot (a row's 384 where 376 run at once) would read alone at the end: there
//   the largest number of blocks that divides the splits and runs at once (24 for one row, 16 a row for two: 150K
//   keys in 420 us instead of 512, 96 percent of the memory's rate).  An FP8 cache's keys are half the bytes and
//   more work: its rows keep a block a split.
// The waves, the rows and kRelRoundLongTiles hold on the GPUs measured (cuda_bench relround CTX 0 200
// L0C48F0,L1C0F0: the lean loop with these counts against the loop with its tests and a block a split, no cell
// slower): the RTX PRO 6000 Blackwell above (188 SMs, driver 620.70.06) and an RTX 5090 (170 SMs, 595.112.07:
// sixteen rows over full windows 66 -> 37 us a visit, one row over 150K keys 522 -> 377) at positions 300, 37000
// and 150000, an H100 (132 SMs, 620.70.06: sixteen rows over 301 keys 46 -> 30, one row over 37K keys 142 -> 93)
// at 300 and 37000.
constexpr int kRelRoundWaves = 3, kRelRoundStreamRows = 2;
RelRoundCtas rel_round_ctas(const Launch& L, bool fp8, bool lean, int rows, int nkv, int slots) {
  if (opts(L).attn_round_ctas > 0) {
    const int n = std::min(slots, opts(L).attn_round_ctas);
    return {n, n};
  }
  static const int resident[2][2] = {
      {resident_blocks(k_rel_round_gqa<false, false>, 32 * kRelRoundWarps),
       resident_blocks(k_rel_round_gqa<false, true>, 32 * kRelRoundWarps)},
      {resident_blocks(k_rel_round_gqa<true, false>, 32 * kRelRoundWarps),
       resident_blocks(k_rel_round_gqa<true, true>, 32 * kRelRoundWarps)}};
  const long long at_once = resident[fp8][lean], per_cta = (long long)rows * nkv;
  // A wide round's rows (more than FLYX_MAX_ROWS) where the options say how many waves of blocks its launch takes
  // (rel_wide_waves: the GPU's own table's) and the least it gives a row and KV head (rel_wide_least): both kinds of
  // row as many blocks a row and KV head as so many waves hold, and no block of the grid beyond them (with the short
  // rows' count as the grid's z, the grid of a block a split leaves most of its blocks with nothing to do; a long
  // row's splits go several to a block, whose work bounds such a launch whatever their number).  The tables' heads
  // say how each GPU's values were measured.
  if (rows > FLYX_MAX_ROWS) {
    if (const int waves = opts(L).rel_wide_waves; waves > 0) {
      const int least = std::clamp(opts(L).rel_wide_least, 1, slots);
      const int n = int(std::clamp<long long>(waves * at_once / per_cta, least, slots));
      return {n, n};
    }
  }
  RelRoundCtas dealt{int(std::clamp<long long>(kRelRoundWaves * at_once / per_cta, 1, slots)), slots};
  if (!fp8 && rows <= kRelRoundStreamRows && per_cta * slots > at_once)
    for (int n = slots; n >= 1; --n)
      if (slots % n == 0 && per_cta * n <= at_once) {
        dealt.stream = n;
        break;
      }
  return dealt;
}

// The near splits of a round's launch (k_rel_round_gqa): the caller's, at most kAttnRelMaxSplits.
int rel_round_slots(int splits) { return std::min(std::max(1, splits), kAttnRelMaxSplits); }

// What a launch of the grouped round kernel settles on the host before its kernels go out, the same for one
// sequence's rows (dispatch_rel_attention) and for the rows of several (dispatch_rel_attention_seqs): the near
// splits; the counters its blocks merge a row by; whether the key loop is the lean one; the blocks a row's splits
// are dealt over and the grid; and the far rule's `least` (rel_round_far_least).  steps: the launch's caches take
// the lean key loop (rel_round_steps); slot_a_position: none of them is a ring.
struct RelRoundLaunch {
  int slots = 1;
  // Split GEMMs and attention use these zero-between-launch counters on the same stream.  Some scratch layouts
  // omit them (nullptr): in that case the identical warp reduction runs in a stream-ordered second kernel.
  int* counts = nullptr;
  bool lean = false;
  RelRoundCtas dealt{};
  dim3 grid;
  int least = 0;
  // Whether the near kernel goes abreast of the far kernel, as a programmatic dependent of it, where dependent
  // launches are on (KernelOptions::pdl: the GPU's table, or the option): the blocks that merge a row wait for
  // that kernel (rel_round_gqa_block).  The far kernel itself is an ordinary launch, so the rows the prep wrote (q,
  // r, the sink, this round's K/V) are complete before either kernel starts: the near kernel reads them before its
  // wait.  With the reducer kernel, and without dependent launches, the launches go one after the other.
  bool abreast(const RelRoundFar& round_far, const Launch& L) const {
    return round_far.least > 0 && counts && opts(L).pdl;
  }
};
RelRoundLaunch rel_round_launch(const Launch& L, bool fp8, bool steps, bool slot_a_position, int rows, int nkv,
                                int rel_extent, int window, int splits) {
  RelRoundLaunch s;
  s.slots = rel_round_slots(splits);
  const bool on_side = L.side && L.st == L.side->st;
  if (!on_side && L.scratch && L.scratch->round_count_cap >= size_t(rows) * nkv) s.counts = L.scratch->round_count;
  s.lean = opts(L).attn_round_lean && steps;
  s.dealt = rel_round_ctas(L, fp8, s.lean, rows, nkv, s.slots);
  s.grid = dim3(rows, nkv, std::max(s.dealt.brief, s.dealt.stream));
  s.least = rel_round_far_least(L, slot_a_position, rel_extent, window, splits, s.slots);
  return s;
}

template <int HD>
void dispatch_rel_attention(const float* q, const float* r, KvRef kv, const float* rel_bias, const float* sink,
                            int ld_sink, const float* gate, int ld_gate, int nh, int nkv, int d_rel, int rel_extent,
                            int window, int rows, float scale, const DevParams* P, float* out, int ld_out,
                            float* partial, int splits, const Launch& L, int pos_add, const RelWindow& win, bool q8) {
  // Prefill (more causal rows than a round): tensor-core FlashAttention unless kAttnSplit is forced.
  if (rows > FLYX_MAX_ROWS && !L.round_rows && opts(L).attention != kAttnSplit) {
    const bool ok = kv.fp8()
                        ? launch_rel_flash<HD, true>(q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel,
                                                     rel_extent, window, rows, scale, P, out, ld_out, L, pos_add, win,
                                                     q8)
                        : launch_rel_flash<HD, false>(q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel,
                                                      rel_extent, window, rows, scale, P, out, ld_out, L, pos_add, win,
                                                      q8);
    if (ok) return;
    if (q8) throw std::invalid_argument("rel_attention: 8-bit output rows of a prompt pass need the flash kernel");
  }
  const int eff_splits = std::min(std::max(1, splits), kAttnCoresSplits);
  const int k_lo = win.state ? win.k_lo : 0;
  const int k_hi = win.state ? win.k_hi : INT_MAX;
  const Out dst = (!win.state || win.last) ? (out ? Out{out, nullptr, nullptr} : split_out(L, rows, nh * HD, q8))
                                           : Out{nullptr, nullptr, nullptr};
  if constexpr (HD == 128) {
    if (!win.state && rel_round_shape(L, HD, nh, nkv, d_rel)) {
      const RelRoundLaunch rl =
          rel_round_launch(L, kv.fp8(), rel_round_steps(kv, rel_round_slots(splits)), kv.ring <= 0, rows, nkv,
                           rel_extent, window, splits);
      const RelRoundFar round_far =
          kv.fp8() ? launch_rel_round_far<true>(q, kv, sink, ld_sink, nh, nkv, rel_extent, rows, scale, P, pos_add,
                                                partial, rl.slots, rl.least, L)
                   : launch_rel_round_far<false>(q, kv, sink, ld_sink, nh, nkv, rel_extent, rows, scale, P, pos_add,
                                                 partial, rl.slots, rl.least, L);
      const bool abreast = rl.abreast(round_far, L);
#define FLYX_REL_ROUND(FP8_, LEAN_)                                                                                    \
  launch_dependent_if(abreast, k_rel_round_gqa<FP8_, LEAN_>, rl.grid, dim3(32 * kRelRoundWarps), 0, -1, L.st, q, r,    \
                      kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, rel_extent, window, scale, P, pos_add,      \
                      partial, rl.slots, rl.counts, dst, ld_out, rl.dealt, round_far)
      if (kv.fp8()) {
        if (rl.lean) FLYX_REL_ROUND(true, true);
        else FLYX_REL_ROUND(true, false);
      } else {
        if (rl.lean) FLYX_REL_ROUND(false, true);
        else FLYX_REL_ROUND(false, false);
      }
#undef FLYX_REL_ROUND
      if (!rl.counts)
        k_rel_round_combine<<<dim3(nkv, rows), 96, 0, L.st>>>(partial, gate, ld_gate, nh, rel_extent, window, rl.slots,
                                                              P, pos_add, round_far, dst, ld_out);
      return;
    }
  }
  const bool gqa_ok = opts(L).attention != kAttnPerHead &&
                      launch_rel_gqa<HD>(q, r, kv, rel_bias, sink, ld_sink, nh, nkv, d_rel, rel_extent, window, rows,
                                         scale, P, partial, eff_splits, L.st, pos_add, k_lo, k_hi);
  if (!gqa_ok) {
    if (rows == 1) {
      k_rel_attention_split<HD, 1><<<dim3(nh, eff_splits, 1), 128, 0, L.st>>>(
          q, r, kv, rel_bias, sink, ld_sink, nh, nkv, d_rel, rel_extent, window, rows, scale, P, partial, pos_add,
          eff_splits, k_lo, k_hi);
    } else {
      k_rel_attention_split<HD, 4><<<dim3(nh, eff_splits, ceil_div(rows, 4)), 128, 0, L.st>>>(
          q, r, kv, rel_bias, sink, ld_sink, nh, nkv, d_rel, rel_extent, window, rows, scale, P, partial, pos_add,
          eff_splits, k_lo, k_hi);
    }
  }
  if (win.state) {
    k_rel_attention_combine_win<<<dim3(nh, rows), HD, 0, L.st>>>(partial, gate, ld_gate, nh, HD, window, eff_splits, P,
                                                                 pos_add, k_lo, k_hi, int(win.first), int(win.last),
                                                                 win.state, dst, ld_out);
  } else if (q8) {
    k_rel_attention_combine<true><<<dim3(nh, rows), HD, 0, L.st>>>(partial, gate, ld_gate, nh, HD, window, eff_splits,
                                                                   P, pos_add, dst, ld_out);
  } else {
    k_rel_attention_combine<false><<<dim3(nh, rows), HD, 0, L.st>>>(partial, gate, ld_gate, nh, HD, window, eff_splits,
                                                                    P, pos_add, dst, ld_out);
  }
}

template <int HD>
bool launch_rel_gqa_seqs(const RelSeq* seqs, bool fp8, const float* q, const float* r, const float* rel_bias,
                         const float* sink, int ld_sink, int nh, int nkv, int d_rel, int rel_extent, int window,
                         int rows, float scale, float* partial, int eff_splits, cudaStream_t st) {
  if (nkv <= 0 || nh % nkv != 0) return false;
  const int G = nh / nkv;
  const dim3 grid(rows, nkv, eff_splits);
#define FLYX_REL_GQA_SEQS(G_)                                                                                         \
  if (G == (G_)) {                                                                                                    \
    if (fp8)                                                                                                          \
      k_rel_attention_gqa_seqs<HD, G_, true><<<grid, 128, 0, st>>>(seqs, q, r, rel_bias, sink, ld_sink, nh, nkv,      \
                                                                   d_rel, rel_extent, window, scale, partial,         \
                                                                   eff_splits);                                       \
    else                                                                                                              \
      k_rel_attention_gqa_seqs<HD, G_, false><<<grid, 128, 0, st>>>(seqs, q, r, rel_bias, sink, ld_sink, nh, nkv,     \
                                                                    d_rel, rel_extent, window, scale, partial,        \
                                                                    eff_splits);                                      \
    return true;                                                                                                      \
  }
  FLYX_REL_GQA_SEQS(1) FLYX_REL_GQA_SEQS(2) FLYX_REL_GQA_SEQS(3) FLYX_REL_GQA_SEQS(4)
  if constexpr (HD <= 128) {
    FLYX_REL_GQA_SEQS(6) FLYX_REL_GQA_SEQS(8)
  }
#undef FLYX_REL_GQA_SEQS
  return false;
}

// dispatch_rel_attention's kernels for a round's rows (no prompt pass's, no key windows), each a launch for the
// rows of every sequence: the table `seqs` (device memory) says whose a row is.  steps: every sequence's cache takes
// the lean key loop (rel_round_steps); slot_a_position: none is a ring (rel_round_far_least).
template <int HD>
void dispatch_rel_attention_seqs(const RelSeq* seqs, bool fp8, const float* q, const float* r, const float* rel_bias,
                                 const float* sink, int ld_sink, const float* gate, int ld_gate, int nh, int nkv,
                                 int d_rel, int rel_extent, int window, int rows, float scale, float* out, int ld_out,
                                 float* partial, int splits, const Launch& L, bool q8, bool steps,
                                 bool slot_a_position) {
  const int eff_splits = std::min(std::max(1, splits), kAttnCoresSplits);
  Out dst{};
  if (out) dst.y = out;
  else dst = split_out(L, rows, nh * HD, q8);
  if constexpr (HD == 128) {
    if (rel_round_shape(L, HD, nh, nkv, d_rel)) {
      const RelRoundLaunch rl =
          rel_round_launch(L, fp8, steps, slot_a_position, rows, nkv, rel_extent, window, splits);
      const RelRoundFar round_far =
          fp8 ? launch_rel_round_far_seqs<true>(seqs, q, sink, ld_sink, nh, nkv, rel_extent, rows, scale, partial,
                                                rl.slots, rl.least, L)
              : launch_rel_round_far_seqs<false>(seqs, q, sink, ld_sink, nh, nkv, rel_extent, rows, scale, partial,
                                                 rl.slots, rl.least, L);
      const bool abreast = rl.abreast(round_far, L);
#define FLYX_REL_ROUND_SEQS(FP8_, LEAN_)                                                                               \
  launch_dependent_if(abreast, k_rel_round_gqa_seqs<FP8_, LEAN_>, rl.grid, dim3(32 * kRelRoundWarps), 0, -1, L.st,     \
                      seqs, q, r, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, rel_extent, window, scale, partial, \
                      rl.slots, rl.counts, dst, ld_out, rl.dealt, round_far)
      if (fp8) {
        if (rl.lean) FLYX_REL_ROUND_SEQS(true, true);
        else FLYX_REL_ROUND_SEQS(true, false);
      } else {
        if (rl.lean) FLYX_REL_ROUND_SEQS(false, true);
        else FLYX_REL_ROUND_SEQS(false, false);
      }
#undef FLYX_REL_ROUND_SEQS
      if (!rl.counts)
        k_rel_round_combine_seqs<<<dim3(nkv, rows), 96, 0, L.st>>>(seqs, partial, gate, ld_gate, nh, rel_extent,
                                                                   window, rl.slots, round_far, dst, ld_out);
      return;
    }
  }
  const bool gqa_ok = opts(L).attention != kAttnPerHead &&
                      launch_rel_gqa_seqs<HD>(seqs, fp8, q, r, rel_bias, sink, ld_sink, nh, nkv, d_rel, rel_extent,
                                              window, rows, scale, partial, eff_splits, L.st);
  if (!gqa_ok)
    k_rel_attention_split_seqs<HD><<<dim3(nh, eff_splits, rows), 128, 0, L.st>>>(
        seqs, q, r, rel_bias, sink, ld_sink, nh, nkv, d_rel, rel_extent, window, rows, scale, partial, eff_splits);
  if (q8) {
    k_rel_attention_combine_seqs<true><<<dim3(nh, rows), HD, 0, L.st>>>(seqs, partial, gate, ld_gate, nh, HD, window,
                                                                        eff_splits, dst, ld_out);
  } else {
    k_rel_attention_combine_seqs<false><<<dim3(nh, rows), HD, 0, L.st>>>(seqs, partial, gate, ld_gate, nh, HD, window,
                                                                         eff_splits, dst, ld_out);
  }
}

}  // namespace

void softcap_rows(float* logits, int ld, int V, int rows, float cap, cudaStream_t st) {
  if (!(cap > 0.f) || V <= 0 || rows <= 0) return;
  k_softcap_rows<<<dim3(ceil_div(V, 256), rows), 256, 0, st>>>(logits, ld, V, cap);
}

void attn_res_mix(const float* bank, int n_blocks, const float* cur, const float* queries, int n_queries, int rows,
                  int H, float* out, cudaStream_t st, bool lean) {
  if (n_blocks < 0 || n_blocks >= kMaxResStates)
    throw std::runtime_error("attn_res_mix: bank depth exceeds kMaxResStates");
  if (rows <= 0 || n_queries <= 0) return;
  if (rows <= FLYX_MAX_ROWS) {
    // Round queries have independent outputs. One block per (row, query) duplicates only reads and
    // the state RMS, with the same lane order as the grouped queries of a longer pass.
    k_attn_res_mix<1><<<dim3(rows, n_queries), 512, 0, st>>>(bank, n_blocks, cur, queries, 0, rows, H, out);
    return;
  }
  for (int q0 = 0; q0 < n_queries; q0 += 4) {
    const int nq = std::min(4, n_queries - q0);
    if (lean && nq == 4) {  // option attn_res_lean
      k_attn_res_mix_lean4<<<rows, 512, 0, st>>>(bank, n_blocks, cur, queries, q0, rows, H, out);
      continue;
    }
    switch (nq) {
      case 1: k_attn_res_mix<1><<<rows, 512, 0, st>>>(bank, n_blocks, cur, queries, q0, rows, H, out); break;
      case 2: k_attn_res_mix<2><<<rows, 512, 0, st>>>(bank, n_blocks, cur, queries, q0, rows, H, out); break;
      case 3: k_attn_res_mix<3><<<rows, 512, 0, st>>>(bank, n_blocks, cur, queries, q0, rows, H, out); break;
      default: k_attn_res_mix<4><<<rows, 512, 0, st>>>(bank, n_blocks, cur, queries, q0, rows, H, out); break;
    }
  }
}

bool attn_res_mix_planes_takes(const float* bank, const float* cur, const float* queries, const float* out, int rows,
                               int H, const Launch& L) {
  // (the dynamic shared memory launch_mix_planes asks for four queries' mixed rows, beside the kernel's static arrays)
  const size_t smem = size_t(4) * 512 * (H <= 512 * 5 ? 5 : kLoopNormCache) * sizeof(float) + 2048;
  return opts(L).attn_res_planes && rows > FLYX_MAX_ROWS && H > 0 && (H & 3) == 0 && H <= 512 * kLoopNormCache &&
         smem <= device_max_smem_optin() &&
         ((reinterpret_cast<uintptr_t>(bank) | reinterpret_cast<uintptr_t>(cur) |
           reinterpret_cast<uintptr_t>(queries) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0;
}

namespace {
template <int NQ, bool Lean, int U>
void launch_mix_planes(const float* bank, int n_blocks, const float* cur, const float* queries, int rows, int H,
                       float* out, const MixPlanes& planes, cudaStream_t st) {
  static const bool attr = set_dynamic_smem(k_attn_res_mix_planes<NQ, Lean, U>, size_t(NQ) * 512 * U * sizeof(float));
  (void)attr;
  k_attn_res_mix_planes<NQ, Lean, U><<<rows, 512, size_t(NQ) * H * sizeof(float), st>>>(bank, n_blocks, cur, queries,
                                                                                   rows, H, out, planes);
}
template <int NQ, bool Lean>
void launch_mix_planes(const float* bank, int n_blocks, const float* cur, const float* queries, int rows, int H,
                       float* out, const MixPlanes& planes, cudaStream_t st) {
  if (H <= 512 * 5) launch_mix_planes<NQ, Lean, 5>(bank, n_blocks, cur, queries, rows, H, out, planes, st);
  else launch_mix_planes<NQ, Lean, kLoopNormCache>(bank, n_blocks, cur, queries, rows, H, out, planes, st);
}
}  // namespace

void attn_res_mix_planes(const float* bank, int n_blocks, const float* cur, const float* queries, int n_queries,
                         int rows, int H, float* out, const MixPlanes& planes, cudaStream_t st, bool lean) {
  if (n_blocks < 0 || n_blocks >= kMaxResStates)
    throw std::runtime_error("attn_res_mix_planes: bank depth exceeds kMaxResStates");
  if (n_queries < 1 || n_queries > 4) throw std::invalid_argument("attn_res_mix_planes: 1 to 4 queries");
  switch (n_queries) {
    case 1: launch_mix_planes<1, false>(bank, n_blocks, cur, queries, rows, H, out, planes, st); break;
    case 2: launch_mix_planes<2, false>(bank, n_blocks, cur, queries, rows, H, out, planes, st); break;
    case 3: launch_mix_planes<3, false>(bank, n_blocks, cur, queries, rows, H, out, planes, st); break;
    default:
      if (lean) launch_mix_planes<4, true>(bank, n_blocks, cur, queries, rows, H, out, planes, st);
      else launch_mix_planes<4, false>(bank, n_blocks, cur, queries, rows, H, out, planes, st);
      break;
  }
}

void attn_res_mix_ptrs(const PagedBankPtrs& bank_ptrs, int n_blocks, const float* cur, const float* queries,
                       int n_queries, int rows, int H, float* out, cudaStream_t st, bool lean) {
  static_assert(kPagedBankMaxStates == kMaxResStates);
  if (n_blocks < 0 || n_blocks >= kMaxResStates)
    throw std::runtime_error("attn_res_mix_ptrs: bank depth exceeds kMaxResStates");
  if (rows <= 0 || n_queries <= 0) return;
  uintptr_t align_bits = reinterpret_cast<uintptr_t>(cur) | reinterpret_cast<uintptr_t>(queries);
  for (int m = 0; m < n_blocks; ++m) align_bits |= reinterpret_cast<uintptr_t>(bank_ptrs.ptr[m]);
  const bool vec4 = (H & 3) == 0 && (align_bits & 15u) == 0;
  if (rows <= FLYX_MAX_ROWS) {
    k_attn_res_mix_ptrs<1><<<dim3(rows, n_queries), 512, 0, st>>>(bank_ptrs, n_blocks, cur, queries, 0, rows, H, vec4,
                                                                  out);
    return;
  }
  for (int q0 = 0; q0 < n_queries; q0 += 4) {
    const int nq = std::min(4, n_queries - q0);
    if (lean && nq == 4) {
      k_attn_res_mix_ptrs_lean4<<<rows, 512, 0, st>>>(bank_ptrs, n_blocks, cur, queries, q0, rows, H, vec4, out);
      continue;
    }
    switch (nq) {
      case 1:
        k_attn_res_mix_ptrs<1><<<rows, 512, 0, st>>>(bank_ptrs, n_blocks, cur, queries, q0, rows, H, vec4, out);
        break;
      case 2:
        k_attn_res_mix_ptrs<2><<<rows, 512, 0, st>>>(bank_ptrs, n_blocks, cur, queries, q0, rows, H, vec4, out);
        break;
      case 3:
        k_attn_res_mix_ptrs<3><<<rows, 512, 0, st>>>(bank_ptrs, n_blocks, cur, queries, q0, rows, H, vec4, out);
        break;
      default:
        k_attn_res_mix_ptrs<4><<<rows, 512, 0, st>>>(bank_ptrs, n_blocks, cur, queries, q0, rows, H, vec4, out);
        break;
    }
  }
}

void write_paged_ptr_table(const uint8_t** dst, const uint8_t* const* src, int n, cudaStream_t st) {
  if (!dst || !src || n <= 0) return;
  for (int off = 0; off < n; off += kPagedPtrChunkMax) {
    const int cnt = std::min(kPagedPtrChunkMax, n - off);
    PagedPtrChunk chunk{};
    for (int i = 0; i < cnt; ++i) chunk.ptr[i] = src[off + i];
    const int threads = ((cnt + 31) / 32) * 32;
    k_write_paged_ptr_table<<<1, threads, 0, st>>>(dst + off, chunk, cnt);
  }
}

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
  // where gemm takes k_gemm_tc for the up projection (gemm.cu: more than 16 rows, not a round's or a draft's, no
  // row_gemms, tc_fits), the stacked weight's halves 64-column tiles
  return opts(L).loop_ctrl_up_fuse && rows > 16 && !L.round_rows && !L.draft && !opts(L).row_gemms &&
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
    // at twice bf16's words, are more than a thread's registers hold (cuda_bench loopctl 16 200 300 f32, three
    // controllers on 16 rows, us a visit with two outputs a block and with four: RTX PRO 6000 Blackwell Server
    // Edition, driver 620.70.06: 17.4, 20.0; RTX 5090, driver 595.112.07: 16.2, 19.9).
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
                cudaStream_t st) {
  if (rows <= 0 || N <= 0) return;
  const int nr = loop_rows(rows), acc = accumulate ? 1 : 0;
  // Few outputs (a router's): a block's 8 warps on one (k_linear_f32_split), else a few blocks would read all of W one
  // warp at a time (gpt-oss's router, 32 x 2880: 32 blocks, where a warp an output makes 4).  N alone decides, so a
  // row's bits are the same in every row count.
  const bool split = N <= 128;
  const dim3 grid(split ? N : ceil_div(N, kLoopLinearBlock / 32), ceil_div(rows, nr));
  auto launch = [&](const auto* w) {
    if (split) {
      switch (nr) {
        case 1: k_linear_f32_split<1><<<grid, kLoopLinearBlock, 0, st>>>(x, ldx, w, N, K, y, ldy, rows, acc); break;
        case 2: k_linear_f32_split<2><<<grid, kLoopLinearBlock, 0, st>>>(x, ldx, w, N, K, y, ldy, rows, acc); break;
        default: k_linear_f32_split<4><<<grid, kLoopLinearBlock, 0, st>>>(x, ldx, w, N, K, y, ldy, rows, acc); break;
      }
      return;
    }
    switch (nr) {
      case 1: k_linear_f32<1><<<grid, kLoopLinearBlock, 0, st>>>(x, ldx, w, N, K, y, ldy, rows, acc); break;
      case 2: k_linear_f32<2><<<grid, kLoopLinearBlock, 0, st>>>(x, ldx, w, N, K, y, ldy, rows, acc); break;
      default: k_linear_f32<4><<<grid, kLoopLinearBlock, 0, st>>>(x, ldx, w, N, K, y, ldy, rows, acc); break;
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
    const bool vec = (K & 7) == 0 && (ldx & 3) == 0 && (reinterpret_cast<uintptr_t>(w) & 15u) == 0 &&
                     (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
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

void shortconv_pass(const float* x, int ldx, const float* w, const float* dyn, float* win, size_t win_stride,
                    int in_sel, int next_sel, int skip, float* replay, size_t replay_stride, int replay_sel,
                    int ch_off, int ch_total, int C, int conv, int n_heads, const DevParams* P, int rows, float* out,
                    int ldo, cudaStream_t st, bool accumulate, const float* res_src, bool fast) {
  if (conv < 2 || conv > kMaxShortConv) throw std::runtime_error("shortconv_pass: conv out of range");
  if (rows <= 0 || C <= 0) return;
  const bool dyn_ok =
      !dyn || (n_heads > 0 && (C % (n_heads * 4)) == 0 && (reinterpret_cast<uintptr_t>(dyn) & 15u) == 0);
  const bool vec4 = fast && conv == 4 && rows > 16 && (C & 3) == 0 && (ldx & 3) == 0 && (ldo & 3) == 0 &&
                    (ch_off & 3) == 0 && (ch_total & 3) == 0 && (win_stride & 3) == 0 &&
                    (!replay || (replay_stride & 3) == 0) && dyn_ok &&
                    ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w) |
                      reinterpret_cast<uintptr_t>(win) | reinterpret_cast<uintptr_t>(out) |
                      reinterpret_cast<uintptr_t>(res_src) | reinterpret_cast<uintptr_t>(replay)) & 15u) == 0;
  if (vec4) {
    const int C4 = C >> 2;
    const int tile_rows = C4 <= 128 ? 32 : 64;
    const int head_dim4 = dyn ? (C4 / n_heads) : 1;
    k_shortconv_pass_conv4_vec4<<<dim3(ceil_div(C4, 128), ceil_div(rows, tile_rows)), 128, 0, st>>>(
        x, ldx >> 2, w, dyn, win, win_stride >> 2, in_sel, next_sel, skip, replay, replay_stride >> 2, replay_sel,
        ch_off >> 2, ch_total >> 2, C4, n_heads, head_dim4, P, rows, tile_rows, out, ldo >> 2, int(accumulate),
        res_src);
    return;
  }
  const int tile_rows = std::max(16, conv - 1);
  k_shortconv_pass<<<dim3(ceil_div(C, 256), ceil_div(rows, tile_rows)), 256, 0, st>>>(
      x, ldx, w, dyn, win, win_stride, in_sel, next_sel, skip, replay, replay_stride, replay_sel, ch_off, ch_total, C,
      conv, n_heads, P, rows, tile_rows, out, ldo, int(accumulate), res_src);
}

namespace {
// Whether entry r of a round's table (entry r the sequence of row r) is a whole sequence's: the sequence's rows lie
// in the round's, row r among them, and every one of them names the same sequence, with the same fields as `same`
// compares them.
template <class Same>
bool whole_seq_rows(const RelSeq* seqs, int rows, int r, Same same) {
  const RelSeq& e = seqs[r];
  bool whole = e.first >= 0 && e.first <= r && r < e.first + e.rows && e.first + e.rows <= rows;
  for (int i = 0; whole && i < e.rows; ++i) {
    const RelSeq& o = seqs[e.first + i];
    whole = o.first == e.first && o.rows == e.rows && same(o, e);
  }
  return whole;
}
// What a ShortConv launch reads of a row's sequence.
bool same_conv_seq(const RelSeq& o, const RelSeq& e) {
  return o.P == e.P && o.win == e.win && o.replay == e.replay && o.next_sel == e.next_sel && o.skip == e.skip;
}
}  // namespace

void shortconv_pass_seqs(const RelSeq* seqs, const RelSeq* dev, int rows, const float* x, int ldx, const float* w,
                         const float* dyn, size_t win_stride, int in_sel, size_t replay_stride, int replay_sel,
                         int ch_off, int ch_total, int C, int conv, int n_heads, float* out, int ldo, cudaStream_t st,
                         bool accumulate, const float* res_src) {
  if (conv < 2 || conv > kMaxShortConv) throw std::invalid_argument("shortconv_pass_seqs: conv out of range");
  if (!seqs || !dev || rows < 1 || rows > FLYX_MAX_WIDE_ROWS)
    throw std::invalid_argument("shortconv_pass_seqs: a round's rows, with their table");
  if (C <= 0) return;
  for (int r = 0; r < rows; ++r) {  // every row of a sequence names it, and it has a window
    const RelSeq& e = seqs[r];
    if (e.rows <= 0) continue;
    if (!e.P || !e.win || !whole_seq_rows(seqs, rows, r, same_conv_seq))
      throw std::invalid_argument("shortconv_pass_seqs: the table's entries are not whole sequences' rows");
  }
  const int tile_rows = std::max(16, conv - 1);  // shortconv_pass's: a round's rows are one tile
  k_shortconv_pass_seqs<<<dim3(ceil_div(C, 256), rows), 256, 0, st>>>(
      dev, x, ldx, w, dyn, win_stride, in_sel, replay_stride, replay_sel, ch_off, ch_total, C, conv, n_heads, tile_rows,
      out, ldo, int(accumulate), res_src);
}

void prepare_sublayer_clusters(int cluster) { (void)sublayer_variants(cluster); }

int sublayer_cluster(SublayerNorm norm_mode, int n_queries, int H, int requested, bool seqs) {
  const SublayerVariant* v = sublayer_variant_of(norm_mode, n_queries, H, requested);
  return !v ? 1 : seqs ? v->seqs_cluster : v->cluster;
}

namespace {

// shortconv_res_mix_norm's launch (seqs == nullptr: one sequence's rows, its parameters P) and
// shortconv_res_mix_norm_seqs' (seqs: the device's table of the launch's rows; sc without a sequence's state).
void launch_sublayer(const RelSeq* seqs, const SublayerPostConv& sc, const float* x_src, float* x_dst, float* bank,
                     int n_blocks, const float* queries, int n_queries, float* mix_out, SublayerNorm norm_mode,
                     const float* norm_w, float norm_offset, float norm_eps, float* norm_y, int ldy,
                     const MoeScratch* msc, bool moe_mins, const DevParams* P, int rows, int H, const Launch& L) {
  if (rows < 1 || rows > (L.round_rows ? FLYX_MAX_WIDE_ROWS : FLYX_MAX_ROWS) || H <= 0 || H > 5120)
    throw std::invalid_argument("shortconv_res_mix_norm: expects a round's rows and H <= 5120");
  if (rows > FLYX_MAX_ROWS && norm_mode == SublayerNorm::AttnQ8Split)
    throw std::invalid_argument("shortconv_res_mix_norm: the norm in three bf16 parts takes 1..16 rows");
  if (sc.conv < 2 || sc.conv > kMaxShortConv) throw std::invalid_argument("shortconv_res_mix_norm: conv out of range");
  if (sc.next_sel >= 0 && sc.next_sel == sc.in_sel)
    throw std::invalid_argument("shortconv_res_mix_norm: next_sel must not alias in_sel");
  if (x_src == x_dst) throw std::invalid_argument("shortconv_res_mix_norm: x_dst must not alias x_src");
  if (n_queries < 1 || n_queries > 4) throw std::invalid_argument("shortconv_res_mix_norm: expects 1..4 queries");
  if (n_blocks < 0 || n_blocks + int(sc.res_push) + 1 > kMaxResStates)
    throw std::invalid_argument("shortconv_res_mix_norm: bank depth exceeds kMaxResStates");
  Out o{};
  if (norm_mode == SublayerNorm::F32) {
    o = Out{norm_y, nullptr, nullptr};
  } else if (norm_mode == SublayerNorm::MoeQ8) {
    if (!msc || H % 32 != 0) throw std::invalid_argument("shortconv_res_mix_norm: MoeQ8 needs scratch and H % 32 == 0");
    o = Out{norm_y, nullptr, nullptr, nullptr, msc->q8_a, msc->q8_d, moe_mins ? msc->q8_s : nullptr, H};
  } else if (norm_mode == SublayerNorm::AttnQ8) {
    if (H % 32 != 0) throw std::invalid_argument("shortconv_res_mix_norm: AttnQ8 needs H % 32 == 0");
    o = split_out(L, rows, H, true);
  } else if (norm_mode == SublayerNorm::AttnQ8Split) {
    if (H % 32 != 0) throw std::invalid_argument("shortconv_res_mix_norm: AttnQ8Split needs H % 32 == 0");
    o = split_out(L, rows, H, true);
    const Out parts = split_out(L, rows, H, false);
    o.hi = parts.hi;
    o.mid = parts.mid;
    o.lo = parts.lo;
  }
  // A row over a cluster of 8 SMs (float4 rows only: the one-block row's sums); option sc_cluster=1 keeps the
  // one-block row (4: 4 blocks).  RTX PRO 6000 Blackwell Server Edition, cuda_bench sublayer 1 with
  // FLYX_BENCH_SC_CLUSTER 8 / 4 / 1, a row without a norm: 5.6 / 5.8 / 8.0 us a visit.
  const bool vec4 = (H & 3) == 0 && ((reinterpret_cast<uintptr_t>(bank) | reinterpret_cast<uintptr_t>(x_src) |
                                      reinterpret_cast<uintptr_t>(x_dst) | reinterpret_cast<uintptr_t>(queries) |
                                      reinterpret_cast<uintptr_t>(mix_out)) & 15u) == 0;
  const SublayerVariant* v = sublayer_variant_of(norm_mode, n_queries, H, opts(L).sc_cluster);
  if (!v) throw std::invalid_argument("shortconv_res_mix_norm: unsupported norm and query count");
  const int cl = vec4 ? (seqs ? v->seqs_cluster : v->cluster) : 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = cl == 1 ? dim3(rows) : dim3(cl, rows);
  cfg.blockDim = dim3(512 / cl);
  cfg.dynamicSmemBytes = cl == 1 ? size_t(H) * sizeof(float) : 0;  // the one-block row's shared row
  cfg.stream = L.st;
  cudaLaunchAttribute at{};
  if (cl > 1) {
    at.id = cudaLaunchAttributeClusterDimension;
    at.val.clusterDim = {unsigned(cl), 1, 1};
    cfg.attrs = &at;
    cfg.numAttrs = 1;
  }
  const auto err =
      seqs ? cudaLaunchKernelEx(&cfg, cl == 1 ? v->seqs : v->seqs_clustered, seqs, sc, x_src, x_dst, bank, n_blocks,
                                queries, mix_out, norm_w, norm_offset, norm_eps, o, ldy, rows, H)
           : cudaLaunchKernelEx(&cfg, cl == 1 ? v->single : v->clustered, sc, x_src, x_dst, bank, n_blocks, queries,
                                mix_out, norm_w, norm_offset, norm_eps, o, ldy, P, rows, H);
  if (err != cudaSuccess) throw std::runtime_error(std::string("shortconv_res_mix_norm: ") + cudaGetErrorString(err));
}

}  // namespace

void shortconv_res_mix_norm(const SublayerPostConv& sc, const float* x_src, float* x_dst, float* bank, int n_blocks,
                            const float* queries, int n_queries, float* mix_out, SublayerNorm norm_mode,
                            const float* norm_w, float norm_offset, float norm_eps, float* norm_y, int ldy,
                            const MoeScratch* msc, bool moe_mins, const DevParams* P, int rows, int H,
                            const Launch& L) {
  launch_sublayer(nullptr, sc, x_src, x_dst, bank, n_blocks, queries, n_queries, mix_out, norm_mode, norm_w,
                  norm_offset, norm_eps, norm_y, ldy, msc, moe_mins, P, rows, H, L);
}

void shortconv_res_mix_norm_seqs(const RelSeq* seqs, const RelSeq* dev, int rows, const SublayerPostConv& sc,
                                 const float* x_src, float* x_dst, float* bank, int n_blocks, const float* queries,
                                 int n_queries, float* mix_out, SublayerNorm norm_mode, const float* norm_w,
                                 float norm_offset, float norm_eps, float* norm_y, int ldy, const MoeScratch* msc,
                                 bool moe_mins, int H, const Launch& L) {
  if (!seqs || !dev || rows < 1 || rows > FLYX_MAX_WIDE_ROWS)
    throw std::invalid_argument("shortconv_res_mix_norm_seqs: a round's rows, with their table");
  // Every row of a sequence names it; it has its parameters and a window, and reads another window than it writes.
  for (int r = 0; r < rows; ++r) {
    const RelSeq& e = seqs[r];
    if (e.rows <= 0) continue;
    if (!whole_seq_rows(seqs, rows, r, same_conv_seq))
      throw std::invalid_argument("shortconv_res_mix_norm_seqs: the table's entries are not whole sequences' rows");
    if (!e.P || !e.win)
      throw std::invalid_argument("shortconv_res_mix_norm_seqs: a sequence without its parameters or its window");
    if (e.next_sel >= 0 && e.next_sel == sc.in_sel)
      throw std::invalid_argument("shortconv_res_mix_norm_seqs: next_sel must not alias in_sel");
  }
  SublayerPostConv rows_sc = sc;  // each row's block takes its sequence's from the table
  rows_sc.win = nullptr;
  rows_sc.replay = nullptr;
  rows_sc.next_sel = -1;
  rows_sc.skip = kSkipNever;
  launch_sublayer(dev, rows_sc, x_src, x_dst, bank, n_blocks, queries, n_queries, mix_out, norm_mode, norm_w,
                  norm_offset, norm_eps, norm_y, ldy, msc, moe_mins, nullptr, rows, H, L);
}

namespace {

// Option attn_prep_warp (prompt passes; head dim 128, d_rel <= 128, no fused K/V ShortConv): a warp per (row, head),
// four heads a block, lane l holding a head's values l, l + 32, l + 64 and l + 96, and no cross-warp barrier.
// Its sums are k_rel_attn_prep's block sums over 128 threads to the bit: each 32-value quarter by warp_sum's xor tree
// (as each warp there), then the quarters as block_sum's second level adds them, (s0 + s2) + (s1 + s3); maxima are
// exact in any order.  When WriteStrata is true (hd == 128, non-compact low-bit K/V copy), the 128-point FWHT runs
// purely in registers (5 in-warp xor stages + 2 cross-quarter register butterflies, bit-identical to write_strata_codes)
// and packs codes through per-warp scratch with __syncwarp() only.  Every sum, difference, product and quotient of
// the low-bit copy rounds on its own, as write_strata_codes' do: no fused multiply-add can tell the two apart.
__device__ __forceinline__ float prep_quarter_sum(const float (&x)[4]) {
  float s[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) s[j] = warp_sum(x[j]);
  return (s[0] + s[2]) + (s[1] + s[3]);
}

__device__ __forceinline__ void write_strata_codes_warp128(KvRef kv, int nkv, int pos, int kh, int lane,
                                                           int strata_base, const float (&ko)[4], const float (&vo)[4],
                                                           uint8_t* codes_k, uint8_t* codes_v,
                                                           uint32_t* kq_tile = nullptr, uint32_t* vq_tile = nullptr) {
  float fk[4] = {ko[0], ko[1], ko[2], ko[3]};
  float fv[4] = {vo[0], vo[1], vo[2], vo[3]};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
      const float ok = __shfl_xor_sync(0xffffffffu, fk[j], len);
      const float ov = __shfl_xor_sync(0xffffffffu, fv[j], len);
      fk[j] = (lane & len) ? __fsub_rn(ok, fk[j]) : __fadd_rn(fk[j], ok);
      fv[j] = (lane & len) ? __fsub_rn(ov, fv[j]) : __fadd_rn(fv[j], ov);
    }
  }
  // Cross-quarter stages len = 32 and len = 64 in registers (exact match to write_strata_codes for hd = 128).
  const float k01p = __fadd_rn(fk[0], fk[1]), k01m = __fsub_rn(fk[0], fk[1]);
  const float k23p = __fadd_rn(fk[2], fk[3]), k23m = __fsub_rn(fk[2], fk[3]);
  const float v01p = __fadd_rn(fv[0], fv[1]), v01m = __fsub_rn(fv[0], fv[1]);
  const float v23p = __fadd_rn(fv[2], fv[3]), v23m = __fsub_rn(fv[2], fv[3]);
  fk[0] = __fadd_rn(k01p, k23p), fk[2] = __fsub_rn(k01p, k23p);
  fk[1] = __fadd_rn(k01m, k23m), fk[3] = __fsub_rn(k01m, k23m);
  fv[0] = __fadd_rn(v01p, v23p), fv[2] = __fsub_rn(v01p, v23p);
  fv[1] = __fadd_rn(v01m, v23m), fv[3] = __fsub_rn(v01m, v23m);

  const float inv_s = __fdiv_rn(1.f, __fsqrt_rn(128.f));  // write_strata_codes' scale, folded or not: the same bits
  float xrk[4], xrv[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) xrk[j] = __fmul_rn(fk[j], inv_s), xrv[j] = __fmul_rn(fv[j], inv_s);

  const int top = (1 << kv.bits) - 1;
  float lok, stepk, lov, stepv;
  if (kv.grid) {
    const float mk = __fdiv_rn(prep_quarter_sum(xrk), 128.f);
    const float mv = __fdiv_rn(prep_quarter_sum(xrv), 128.f);
    float vk[4], vv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float ek = __fsub_rn(xrk[j], mk), ev = __fsub_rn(xrv[j], mv);
      vk[j] = __fmul_rn(ek, ek), vv[j] = __fmul_rn(ev, ev);
    }
    const float c = kv.bits == 2 ? 0.9957f : kv.bits == 3 ? 0.5860f : 0.3352f;
    stepk = __fmul_rn(c, sqrtf(__fdiv_rn(prep_quarter_sum(vk), 128.f)));
    stepv = __fmul_rn(c, sqrtf(__fdiv_rn(prep_quarter_sum(vv), 128.f)));
    lok = __fsub_rn(mk, __fmul_rn(float((top + 1) / 2), stepk));
    lov = __fsub_rn(mv, __fmul_rn(float((top + 1) / 2), stepv));
  } else {
    float kmax = -INFINITY, knmax = -INFINITY, vmax = -INFINITY, vnmax = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      kmax = fmaxf(kmax, xrk[j]), knmax = fmaxf(knmax, -xrk[j]);
      vmax = fmaxf(vmax, xrv[j]), vnmax = fmaxf(vnmax, -xrv[j]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffffu, kmax, o));
      knmax = fmaxf(knmax, __shfl_xor_sync(0xffffffffu, knmax, o));
      vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
      vnmax = fmaxf(vnmax, __shfl_xor_sync(0xffffffffu, vnmax, o));
    }
    lok = -knmax;
    stepk = __fdiv_rn(__fsub_rn(kmax, lok), float(top + 1));
    lov = -vnmax;
    stepv = __fdiv_rn(__fsub_rn(vmax, lov), float(top + 1));
  }
  const __half2 gridk = __floats2half2_rn(lok, stepk);
  const __half2 gridv = __floats2half2_rn(lov, stepv);
  lok = __low2float(gridk);
  stepk = __high2float(gridk);
  lov = __low2float(gridv);
  stepv = __high2float(gridv);

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    codes_k[lane + 32 * j] =
        uint8_t(stepk > 0.f ? min(top, max(0, int(floorf(__fdiv_rn(__fsub_rn(xrk[j], lok), stepk))))) : 0);
    codes_v[lane + 32 * j] =
        uint8_t(stepv > 0.f ? min(top, max(0, int(floorf(__fdiv_rn(__fsub_rn(xrv[j], lov), stepv))))) : 0);
  }
  __syncwarp();

  const StrataLayout L(128, kv.bits);
  const int sslot = pos - strata_base;
  const size_t woff = strata_words_at(sslot, kh, nkv, kv.words);
  uint32_t* kq_dst = kq_tile ? kq_tile : (kv.kq + woff);
  uint32_t* vq_dst = vq_tile ? vq_tile : (kv.vq + woff);
  const int p16 = sslot & 15;
  const int kw = L.kwords();
  const int vw = L.vwords();
  // Lanes [0..kv.words) pack and store K words; lanes [16..16+kv.words) pack and store V words in parallel
  // (kv.words <= 16 for hd == 128 and bits <= 4).
  if (lane < kw) {
    uint32_t w = 0;
    if (lane < 4 * L.kown) {
      const int t = lane / L.kown, j0 = (lane % L.kown) * L.cph;
      for (int s = 0; s < L.cph; ++s) {
        const int first = 8 * (j0 + s) + 2 * t;
        w |= uint32_t(codes_k[first]) << (s * kv.bits);
        w |= uint32_t(codes_k[first + 1]) << (16 + s * kv.bits);
      }
    } else {
      const int t0 = (lane - 4 * L.kown) * L.kgpw, t_end = min(4, t0 + L.kgpw);
      for (int t = t0; t < t_end; ++t) {
        for (int rr = 0; rr < L.kleft; ++rr) {
          const int s = (t - t0) * L.kleft + rr;
          const int first = 8 * (L.kown * L.cph + rr) + 2 * t;
          w |= uint32_t(codes_k[first]) << (s * kv.bits);
          w |= uint32_t(codes_k[first + 1]) << (16 + s * kv.bits);
        }
      }
    }
    kq_dst[L.k_index(p16, lane)] = w;
  } else if (lane < kv.words) {
    kq_dst[lane * 16 + p16] = 0u;
  } else if (lane >= 16 && lane < 16 + vw) {
    const int vd = lane - 16;
    uint32_t w = 0;
    if (vd < 8 * L.vown) {
      const int g = vd / L.vown, m0 = (vd % L.vown) * L.cph;
      for (int s = 0; s < L.cph; ++s) {
        const int first = 16 * (m0 + s) + g;
        w |= uint32_t(codes_v[first]) << (s * kv.bits);
        w |= uint32_t(codes_v[first + 8]) << (16 + s * kv.bits);
      }
    } else {
      const int g0 = (vd - 8 * L.vown) * L.vgpw, g_end = min(8, g0 + L.vgpw);
      for (int g = g0; g < g_end; ++g) {
        for (int rr = 0; rr < L.vleft; ++rr) {
          const int s = (g - g0) * L.vleft + rr;
          const int first = 16 * (L.vown * L.cph + rr) + g;
          w |= uint32_t(codes_v[first]) << (s * kv.bits);
          w |= uint32_t(codes_v[first + 8]) << (16 + s * kv.bits);
        }
      }
    }
    vq_dst[L.v_index(p16, vd)] = w;
  } else if (lane >= 16 + vw && lane < 16 + kv.words) {
    vq_dst[(lane - 16) * 16 + p16] = 0u;
  }
  if (lane == 0) {
    kv.kqs[size_t(sslot) * nkv + kh] = gridk;
    kv.vqs[size_t(sslot) * nkv + kh] = gridv;
  }
}

// Q/R-only warp kernel for Strata passes: avoids compiling Strata FWHT register state into the 75% Q/R CTAs.
__global__ void __launch_bounds__(128)
    k_rel_attn_prep_qr_warp(const float* __restrict__ q_in, int ldq, const float* __restrict__ r_in, int ldr,
                            const float* __restrict__ q_clip_w, const float* __restrict__ r_clip_w, float qk_clip,
                            float rel_clip, int log_floor, float log_alpha, int nh, int hd, int d_rel,
                            const DevParams* P, int pos_sel, int is_swa, float* __restrict__ q_out,
                            float* __restrict__ r_out, int pos_add) {
  pdl_trigger();
  __shared__ float sm_tau;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, hh = blockIdx.x * 4 + warp, r = blockIdx.y;
  if (threadIdx.x == 0) {
    const int base = (pos_sel == kPosStart ? P->start : P->position) + pos_add;
    const int pos = base + r;
    sm_tau = (!is_swa && log_floor > 0 && log_alpha > 0.f && pos + 1 > log_floor)
                 ? float(1.0 + double(log_alpha) * log(double(pos + 1) / double(log_floor)))
                 : 1.f;
  }
  __syncthreads();
  if (hh >= nh) return;
  const float tau = sm_tau;
  float x[4], sq[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j;
    x[j] = d < hd ? q_in[size_t(r) * ldq + hh * hd + d] * q_clip_w[size_t(hh) * hd + d] : 0.f;
    sq[j] = x[j] * x[j];
  }
  const float qfac = fminf(1.f, fmaxf(0.f, qk_clip / (sqrtf(prep_quarter_sum(sq)) + 1e-6f))) * tau;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    if (lane + 32 * j < hd) q_out[(size_t(r) * nh + hh) * hd + lane + 32 * j] = x[j] * qfac;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j;
    x[j] = d < d_rel ? r_in[size_t(r) * ldr + hh * d_rel + d] * r_clip_w[size_t(hh) * d_rel + d] : 0.f;
    sq[j] = x[j] * x[j];
  }
  const float rfac = fminf(1.f, fmaxf(0.f, rel_clip / (sqrtf(prep_quarter_sum(sq)) + 1e-6f))) * tau;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    if (lane + 32 * j < d_rel) r_out[(size_t(r) * nh + hh) * d_rel + lane + 32 * j] = x[j] * rfac;
}

// 16-position Strata-aligned K/V prep kernel: each 4-warp CTA owns one (kh, 16-pos strata block), stages full tiles
// in 2 KiB SMEM, and flushes kv.kq / kv.vq in contiguous coalesced writes instead of 16-way 64-byte scattered sectors.
__global__ void __launch_bounds__(128)
    k_rel_attn_prep_kv_strata16(const float* __restrict__ k_in, int ldk, const float* __restrict__ v_in, int ldv,
                                float qk_clip, float v_eps, int nkv, int hd, int rows, const DevParams* P, int pos_sel,
                                KvRef kv, int pos_add, int strata_base) {
  pdl_trigger();
  __shared__ uint8_t strata_codes[4][2][128];
  __shared__ uint32_t sm_kq[256], sm_vq[256];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int kh = blockIdx.x;
  if (kh >= nkv) return;
  const int base = (pos_sel == kPosStart ? P->start : P->position) + pos_add;
  const int s0 = base - strata_base;
  const int first_blk = s0 >= 0 ? (s0 >> 4) : -((-s0 + 15) >> 4);
  const int s_tile0 = (first_blk + int(blockIdx.y)) << 4;
  const int r_tile0 = s_tile0 - s0;
  if (r_tile0 >= rows || r_tile0 + 16 <= 0) return;
  const bool full_tile = (r_tile0 >= 0) && (r_tile0 + 16 <= rows) && (s_tile0 >= 0) && (s_tile0 + strata_base >= 0);

  for (int g = 0; g < 4; ++g) {
    const int p16 = g * 4 + warp;
    const int r = r_tile0 + p16;
    if (r < 0 || r >= rows) continue;
    const int pos = base + r;
    if (pos < 0) continue;
    float kx[4], vx[4], ks[4], vs[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int d = lane + 32 * j;
      kx[j] = k_in[size_t(r) * ldk + kh * hd + d];
      vx[j] = v_in[size_t(r) * ldv + kh * hd + d];
      ks[j] = kx[j] * kx[j];
      vs[j] = vx[j] * vx[j];
    }
    const float kfac = fminf(1.f, fmaxf(0.f, qk_clip / (sqrtf(prep_quarter_sum(ks)) + 1e-6f)));
    const float vinv = rsqrtf(prep_quarter_sum(vs) / float(hd) + v_eps);
    float ko[4], vo[4], ko_s[4], vo_s[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) ko[j] = kx[j] * kfac, vo[j] = vx[j] * vinv;
    const int cell = kv.slot_of(pos);
    const size_t at = (size_t(cell) * nkv + kh) * hd + lane;
    if (kv.fp8()) {
      float ka = 0.f, va = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) ka = fmaxf(ka, fabsf(ko[j])), va = fmaxf(va, fabsf(vo[j]));
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, o));
        va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, o));
      }
      const float ksc = ka / 448.f, vsc = va / 448.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint8_t kc = ksc > 0.f ? __nv_cvt_float_to_fp8(ko[j] / ksc, __NV_SATFINITE, __NV_E4M3) : 0;
        const uint8_t vc = vsc > 0.f ? __nv_cvt_float_to_fp8(vo[j] / vsc, __NV_SATFINITE, __NV_E4M3) : 0;
        static_cast<uint8_t*>(kv.k)[at + 32 * j] = kc;
        static_cast<uint8_t*>(kv.v)[at + 32 * j] = vc;
        ko_s[j] = __half2float(__nv_cvt_fp8_to_halfraw(kc, __NV_E4M3)) * ksc;
        vo_s[j] = __half2float(__nv_cvt_fp8_to_halfraw(vc, __NV_E4M3)) * vsc;
      }
      if (lane == 0) {
        kv.kscales(cell)[size_t(cell) * nkv + kh] = ksc;
        kv.vscales(cell)[size_t(cell) * nkv + kh] = vsc;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const kv16 kh16 = __float2half_rn(ko[j]);
        const kv16 vh16 = __float2half_rn(vo[j]);
        static_cast<kv16*>(kv.k)[at + 32 * j] = kh16;
        static_cast<kv16*>(kv.v)[at + 32 * j] = vh16;
        ko_s[j] = __half2float(kh16);
        vo_s[j] = __half2float(vh16);
      }
    }
    write_strata_codes_warp128(kv, nkv, pos, kh, lane, strata_base, ko_s, vo_s, strata_codes[warp][0],
                               strata_codes[warp][1], full_tile ? sm_kq : nullptr, full_tile ? sm_vq : nullptr);
  }
  if (full_tile) {
    __syncthreads();
    const size_t woff = strata_words_at(s_tile0, kh, nkv, kv.words);
    const int total_words = kv.words * 16;
    for (int i = tid; i < total_words; i += 128) {
      kv.kq[woff + i] = sm_kq[i];
      kv.vq[woff + i] = sm_vq[i];
    }
  }
  if (kv.host_writes) host_writes_done();
}

template <bool WriteStrata = false>
__global__ void __launch_bounds__(128)
    k_rel_attn_prep_warp(const float* __restrict__ q_in, int ldq, const float* __restrict__ k_in, int ldk,
                         const float* __restrict__ v_in, int ldv, const float* __restrict__ r_in, int ldr,
                         const float* __restrict__ q_clip_w, const float* __restrict__ r_clip_w, float qk_clip,
                         float rel_clip, float v_eps, int log_floor, float log_alpha, int nh, int nkv, int hd,
                         int d_rel, const DevParams* P, int pos_sel, int is_swa, float* __restrict__ q_out,
                         float* __restrict__ r_out, KvRef kv, int pos_add, int strata_base) {
  pdl_trigger();
  __shared__ uint8_t strata_codes[WriteStrata ? 4 : 1][2][WriteStrata ? 128 : 1];
  __shared__ float sm_tau;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, hidx = blockIdx.x * 4 + warp, r = blockIdx.y;
  const int base = (pos_sel == kPosStart ? P->start : P->position) + pos_add;
  const int pos = base + r;
  if (threadIdx.x == 0) {
    sm_tau = (!is_swa && log_floor > 0 && log_alpha > 0.f && pos + 1 > log_floor)
                 ? float(1.0 + double(log_alpha) * log(double(pos + 1) / double(log_floor)))
                 : 1.f;
  }
  __syncthreads();
  if (hidx >= nh + nkv) return;

  if (hidx < nh) {
    const int hh = hidx;
    const float tau = sm_tau;
    float x[4], sq[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {  // Q: L2 clip with q_clip_w, then * tau
      const int d = lane + 32 * j;
      x[j] = d < hd ? q_in[size_t(r) * ldq + hh * hd + d] * q_clip_w[size_t(hh) * hd + d] : 0.f;
      sq[j] = x[j] * x[j];
    }
    const float qfac = fminf(1.f, fmaxf(0.f, qk_clip / (sqrtf(prep_quarter_sum(sq)) + 1e-6f))) * tau;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (lane + 32 * j < hd) q_out[(size_t(r) * nh + hh) * hd + lane + 32 * j] = x[j] * qfac;
#pragma unroll
    for (int j = 0; j < 4; ++j) {  // R: L2 clip with r_clip_w, then * tau
      const int d = lane + 32 * j;
      x[j] = d < d_rel ? r_in[size_t(r) * ldr + hh * d_rel + d] * r_clip_w[size_t(hh) * d_rel + d] : 0.f;
      sq[j] = x[j] * x[j];
    }
    const float rfac = fminf(1.f, fmaxf(0.f, rel_clip / (sqrtf(prep_quarter_sum(sq)) + 1e-6f))) * tau;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (lane + 32 * j < d_rel) r_out[(size_t(r) * nh + hh) * d_rel + lane + 32 * j] = x[j] * rfac;
    return;
  }

  // K and V of a key/value head: K L2 clip (no scale), V no-gamma RMSNorm, written to kv.slot_of(pos)
  if (pos < 0) return;
  const int kh = hidx - nh;
  float kx[4], vx[4], ks[4], vs[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j;
    kx[j] = d < hd ? k_in[size_t(r) * ldk + kh * hd + d] : 0.f;
    vx[j] = d < hd ? v_in[size_t(r) * ldv + kh * hd + d] : 0.f;
    ks[j] = kx[j] * kx[j];
    vs[j] = vx[j] * vx[j];
  }
  const float kfac = fminf(1.f, fmaxf(0.f, qk_clip / (sqrtf(prep_quarter_sum(ks)) + 1e-6f)));
  const float vinv = rsqrtf(prep_quarter_sum(vs) / float(hd) + v_eps);
  float ko[4], vo[4], ko_s[4], vo_s[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) ko[j] = kx[j] * kfac, vo[j] = vx[j] * vinv;
  const int cell = kv.slot_of(pos);
  const size_t at = (size_t(cell) * nkv + kh) * hd + lane;
  if (kv.fp8()) {
    float ka = 0.f, va = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (lane + 32 * j < hd) ka = fmaxf(ka, fabsf(ko[j])), va = fmaxf(va, fabsf(vo[j]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      ka = fmaxf(ka, __shfl_xor_sync(0xffffffffu, ka, o));
      va = fmaxf(va, __shfl_xor_sync(0xffffffffu, va, o));
    }
    const float ksc = ka / 448.f, vsc = va / 448.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (lane + 32 * j >= hd) {
        ko_s[j] = 0.f, vo_s[j] = 0.f;
        continue;
      }
      const uint8_t kc = ksc > 0.f ? __nv_cvt_float_to_fp8(ko[j] / ksc, __NV_SATFINITE, __NV_E4M3) : 0;
      const uint8_t vc = vsc > 0.f ? __nv_cvt_float_to_fp8(vo[j] / vsc, __NV_SATFINITE, __NV_E4M3) : 0;
      static_cast<uint8_t*>(kv.k)[at + 32 * j] = kc;
      static_cast<uint8_t*>(kv.v)[at + 32 * j] = vc;
      if constexpr (WriteStrata) {
        ko_s[j] = __half2float(__nv_cvt_fp8_to_halfraw(kc, __NV_E4M3)) * ksc;
        vo_s[j] = __half2float(__nv_cvt_fp8_to_halfraw(vc, __NV_E4M3)) * vsc;
      }
    }
    if (lane == 0) {
      kv.kscales(cell)[size_t(cell) * nkv + kh] = ksc;
      kv.vscales(cell)[size_t(cell) * nkv + kh] = vsc;
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (lane + 32 * j >= hd) {
        ko_s[j] = 0.f, vo_s[j] = 0.f;
        continue;
      }
      const kv16 kh16 = __float2half_rn(ko[j]);
      const kv16 vh16 = __float2half_rn(vo[j]);
      static_cast<kv16*>(kv.k)[at + 32 * j] = kh16;
      static_cast<kv16*>(kv.v)[at + 32 * j] = vh16;
      if constexpr (WriteStrata) {
        ko_s[j] = __half2float(kh16);
        vo_s[j] = __half2float(vh16);
      }
    }
  }
  if constexpr (WriteStrata) {
    write_strata_codes_warp128(kv, nkv, pos, kh, lane, strata_base, ko_s, vo_s, strata_codes[warp][0],
                               strata_codes[warp][1]);
  }
  if (kv.host_writes) host_writes_done();
}

}  // namespace

void shortconv_fold(const ShortConvLayer* layers, int n, size_t win_stride, size_t replay_stride, int in_sel,
                    int out_sel, int replay_sel, int channels, int conv, const DevParams* P, int rows,
                    const int* rows_dev, bool skip_if_noop, cudaStream_t st) {
  if (n <= 0 || channels <= 0) return;
  if (conv < 2 || conv > kMaxShortConv) throw std::runtime_error("shortconv_fold: conv out of range");
  k_shortconv_fold<<<dim3(ceil_div(channels, 256), n), 256, 0, st>>>(layers, win_stride, replay_stride, in_sel, out_sel,
                                                                     replay_sel, channels, conv, P, rows, rows_dev,
                                                                     int(skip_if_noop));
}

void shortconv_fold_seqs(const FoldSeq* seqs, int n_seqs, int n, size_t win_stride, size_t replay_stride, int in_sel,
                         int out_sel, int replay_sel, int channels, int conv, bool skip_if_noop, cudaStream_t st) {
  if (n_seqs <= 0 || n <= 0 || channels <= 0) return;
  if (conv < 2 || conv > kMaxShortConv) throw std::runtime_error("shortconv_fold_seqs: conv out of range");
  for (int at = 0; at < n_seqs; at += kFoldSeqs) {
    const int m = std::min(kFoldSeqs, n_seqs - at);
    FoldSeqs t{};
    std::copy(seqs + at, seqs + at + m, t.e);
    k_shortconv_fold_seqs<<<dim3(ceil_div(channels, 256), n, m), 256, 0, st>>>(
        t, win_stride, replay_stride, in_sel, out_sel, replay_sel, channels, conv, int(skip_if_noop));
  }
}

void rel_attn_prep(const float* q_in, int ldq, const float* k_in, int ldk, const float* v_in, int ldv,
                   const float* r_in, int ldr, const float* q_clip_w, const float* r_clip_w, float qk_clip,
                   float rel_clip, float v_eps, int log_floor, float log_alpha, int nh, int nkv, int hd, int d_rel,
                   int rows, const DevParams* P, int pos_sel, bool is_swa, float* q_out, float* r_out, KvRef kv,
                   cudaStream_t st, int pos_add, int strata_base, const KvShortConv* kv_sc, bool warp_heads) {
  const int threads = std::max(32, ((std::max(hd, d_rel) + 31) / 32) * 32);
  const bool has_sc = kv_sc && kv_sc->k_w && kv_sc->v_w;
  if (warp_heads && threads == 128 && !has_sc) {  // option attn_prep_warp
    if (!kv.kq) {
      k_rel_attn_prep_warp<false><<<dim3(ceil_div(nh + nkv, 4), rows), 128, 0, st>>>(
          q_in, ldq, k_in, ldk, v_in, ldv, r_in, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, v_eps, log_floor,
          log_alpha, nh, nkv, hd, d_rel, P, pos_sel, int(is_swa), q_out, r_out, kv, pos_add, strata_base);
      return;
    }
    if (hd == 128 && kv.words > 0 && kv.words <= 16) {
      if (rows >= 16) {
        k_rel_attn_prep_qr_warp<<<dim3(ceil_div(nh, 4), rows), 128, 0, st>>>(
            q_in, ldq, r_in, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, log_floor, log_alpha, nh, hd, d_rel, P,
            pos_sel, int(is_swa), q_out, r_out, pos_add);
        k_rel_attn_prep_kv_strata16<<<dim3(nkv, ceil_div(rows, 16) + 1), 128, 0, st>>>(
            k_in, ldk, v_in, ldv, qk_clip, v_eps, nkv, hd, rows, P, pos_sel, kv, pos_add, strata_base);
      } else {
        k_rel_attn_prep_warp<true><<<dim3(ceil_div(nh + nkv, 4), rows), 128, 0, st>>>(
            q_in, ldq, k_in, ldk, v_in, ldv, r_in, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, v_eps, log_floor,
            log_alpha, nh, nkv, hd, d_rel, P, pos_sel, int(is_swa), q_out, r_out, kv, pos_add, strata_base);
      }
      return;
    }
  }
  const size_t smem = kv.kq ? size_t(2) * size_t(hd) * sizeof(float) : 0;
  const bool compact = kv.kq && hd == 256 && kv.bits == 3 && kv.words == 24;
  KvShortConv sc{};
  if (has_sc) {
    sc = *kv_sc;
    if (sc.conv < 2 || sc.conv > kMaxShortConv) throw std::invalid_argument("rel_attn_prep: kv_sc conv out of range");
    if (sc.next_sel >= 0 && sc.next_sel == sc.in_sel && rows > 1)
      throw std::invalid_argument("rel_attn_prep: kv_sc next_sel aliases in_sel for multi-row launch");
  }
  const dim3 grid(nh + nkv, rows);
  if (has_sc) {
    if (compact)
      k_rel_attn_prep<true, true><<<grid, threads, smem, st>>>(
          q_in, ldq, k_in, ldk, v_in, ldv, r_in, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, v_eps, log_floor,
          log_alpha, nh, nkv, hd, d_rel, P, pos_sel, int(is_swa), q_out, r_out, kv, pos_add, strata_base, sc);
    else
      k_rel_attn_prep<false, true><<<grid, threads, smem, st>>>(
          q_in, ldq, k_in, ldk, v_in, ldv, r_in, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, v_eps, log_floor,
          log_alpha, nh, nkv, hd, d_rel, P, pos_sel, int(is_swa), q_out, r_out, kv, pos_add, strata_base, sc);
  } else {
    if (compact)
      k_rel_attn_prep<true, false><<<grid, threads, smem, st>>>(
          q_in, ldq, k_in, ldk, v_in, ldv, r_in, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, v_eps, log_floor,
          log_alpha, nh, nkv, hd, d_rel, P, pos_sel, int(is_swa), q_out, r_out, kv, pos_add, strata_base, sc);
    else
      k_rel_attn_prep<false, false><<<grid, threads, smem, st>>>(
          q_in, ldq, k_in, ldk, v_in, ldv, r_in, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, v_eps, log_floor,
          log_alpha, nh, nkv, hd, d_rel, P, pos_sel, int(is_swa), q_out, r_out, kv, pos_add, strata_base, sc);
  }
}

void materialize_strata_from_kv(KvRef kv, int nkv, int hd, int pos_begin, int pos_end, cudaStream_t st, int src_base) {
  if (!kv.kq || !kv.k || !kv.v || nkv <= 0 || hd <= 0 || pos_end <= pos_begin) return;
  const int count = pos_end - pos_begin;
  const int threads = std::max(32, ((hd + 31) / 32) * 32);
  const bool compact = (hd == 256 && kv.bits == 3 && kv.words == 24);
  const size_t row_bytes = size_t(nkv) * size_t(hd) * (kv.fp8() ? 1u : 2u);
  const bool aligned16 = (row_bytes % 16u) == 0u &&
                         (reinterpret_cast<uintptr_t>(kv.k) & 15u) == 0u &&
                         (reinterpret_cast<uintptr_t>(kv.v) & 15u) == 0u;
  const int src_begin = pos_begin - src_base;
  const int src_end = pos_end - src_base;
  const bool no_split_cross = (!kv.fp8()) || (kv.scale_split <= 0) || (src_end <= kv.scale_split) ||
                              (src_begin >= kv.scale_split);
  const bool can_tile = (kv.ring == 0) && (hd == threads) && (hd <= 256) && (nkv <= 32) && aligned16 && no_split_cross;
  if (can_tile) {
    int chunk_pos = 8;
    while (chunk_pos > 1 && size_t(2) * size_t(chunk_pos) * row_bytes > 16384u) chunk_pos >>= 1;
    const size_t kv_stage = size_t(2) * size_t(chunk_pos) * row_bytes;
    const size_t fwht_b = size_t(2) * size_t(hd) * sizeof(float);
    const size_t sc_b = kv.fp8() ? size_t(2) * 16u * size_t(nkv) * sizeof(float) : 0u;
    const size_t smem = kv_stage + fwht_b + sc_b;
    if (smem <= 32768u) {
      const dim3 grid(ceil_div(count, 16));
      if (compact)
        k_materialize_strata_from_kv_tiled<true><<<grid, threads, smem, st>>>(kv, nkv, hd, pos_begin, pos_end, chunk_pos,
                                                                              src_base);
      else
        k_materialize_strata_from_kv_tiled<false><<<grid, threads, smem, st>>>(kv, nkv, hd, pos_begin, pos_end, chunk_pos,
                                                                               src_base);
      return;
    }
  }
  const size_t smem = size_t(2) * size_t(hd) * sizeof(float);
  const dim3 grid(count, nkv);
  if (compact)
    k_materialize_strata_from_kv<true><<<grid, threads, smem, st>>>(kv, nkv, hd, pos_begin, src_base);
  else
    k_materialize_strata_from_kv<false><<<grid, threads, smem, st>>>(kv, nkv, hd, pos_begin, src_base);
}

void rel_bias_table(const float* r_q, const float* rel_bias, int nh, int d_rel, int rel_extent, int rows, float* out,
                    cudaStream_t st) {
  if (rows <= 0 || nh <= 0 || rel_extent <= 0) return;
  k_rel_bias_table<<<dim3(ceil_div(rel_extent, 128), nh, rows), 128, size_t(d_rel) * sizeof(float), st>>>(
      r_q, rel_bias, nh, d_rel, rel_extent, out);
}

void rel_attention(const float* q, const float* r, KvRef kv, const float* rel_bias, const float* sink, int ld_sink,
                   const float* gate, int ld_gate, int nh, int nkv, int hd, int d_rel, int rel_extent, int window,
                   int rows, const DevParams* P, float* out, int ld_out, float* partial, int splits, const Launch& L,
                   int pos_add, const RelWindow& win, bool q8) {
  if (q8 && (out || win.state || rows < 1))
    throw std::invalid_argument("rel_attention: Q8 output needs null out and no prefill window state");
  const float scale = 1.f / std::sqrt(float(hd));
  switch (hd) {
    case 32:
      dispatch_rel_attention<32>(q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window,
                                 rows, scale, P, out, ld_out, partial, splits, L, pos_add, win, q8);
      return;
    case 64:
      dispatch_rel_attention<64>(q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window,
                                 rows, scale, P, out, ld_out, partial, splits, L, pos_add, win, q8);
      return;
    case 128:
      dispatch_rel_attention<128>(q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window,
                                  rows, scale, P, out, ld_out, partial, splits, L, pos_add, win, q8);
      return;
    case 256:
      dispatch_rel_attention<256>(q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window,
                                  rows, scale, P, out, ld_out, partial, splits, L, pos_add, win, q8);
      return;
    default: throw std::runtime_error("rel_attention: unsupported head dim " + std::to_string(hd));
  }
}

namespace {
// What the host's copy of a launch's table says of its sequences (entry r the sequence of row r; RelSeq::rows 0:
// none): whether there is one, their caches' kind, and whether they differ in what picks a kernel (FP8 or binary16;
// the low-bit copies' layout).  Throws where the entries are not whole sequences' rows.
// rel_attn_prep_seqs and rel_attention_seqs read the host's table for this and for RelSeqsRound, and decide by
// their fields alone which kernels they launch for it and with which launch parameters; rel_seqs_kernels gives the
// two as one number (number(): every such field a bit of it), by which a caller keeps the launches for other tables.
struct RelSeqsKind {
  bool any = false, fp8 = false, copy = false, compact = false, mixed_fp8 = false, mixed_copy = false;
  static constexpr int kBits = 4;  // number()'s
  int number() const { return int(any) | int(fp8) << 1 | int(copy) << 2 | int(compact) << 3; }
};
RelSeqsKind rel_seqs_kind(const RelSeq* seqs, int rows, int hd, const char* what) {
  if (!seqs || rows < 1) throw std::invalid_argument(std::string(what) + ": no rows");
  RelSeqsKind k;
  for (int r = 0; r < rows; ++r) {
    const RelSeq& e = seqs[r];
    if (e.rows <= 0) continue;
    const auto same_cache = [](const RelSeq& o, const RelSeq& s) {
      return o.P == s.P && o.kv.k == s.kv.k && o.kv.v == s.kv.v;
    };
    if (!e.P || !whole_seq_rows(seqs, rows, r, same_cache))
      throw std::invalid_argument(std::string(what) + ": the table's entries are not whole sequences' rows");
    const bool fp8 = e.kv.fp8(), copy = e.kv.kq != nullptr;
    const bool compact = copy && hd == 256 && e.kv.bits == 3 && e.kv.words == 24;
    if (k.any && fp8 != k.fp8) k.mixed_fp8 = true;
    if (copy && k.copy && compact != k.compact) k.mixed_copy = true;
    k.any = true;
    k.fp8 = fp8;
    if (copy) k.copy = true, k.compact = compact;
  }
  return k;
}
// What of a table's caches picks rel_attention_seqs' round kernels for `slots` splits a row: whether the lean key
// loop takes every one (rel_round_steps), whether every one holds a slot a position (rel_round_far_least), and
// whether some do and others are rings (`mixed`).
struct RelSeqsRound {
  bool steps = true, slot_a_position = true, mixed = false;
  static constexpr int kBits = 3;  // number()'s
  int number() const { return int(steps) | int(slot_a_position) << 1 | int(mixed) << 2; }
};
// rel_seqs_kernels' value: a caller keeps it in a signed char, -1 beside it.
static_assert(RelSeqsKind::kBits + RelSeqsRound::kBits <= 7);
RelSeqsRound rel_seqs_round(const RelSeq* seqs, int rows, int slots) {
  RelSeqsRound k;
  bool any_slot_a_position = false;
  for (int r = 0; r < rows; ++r) {
    if (seqs[r].rows <= 0) continue;
    k.steps = k.steps && rel_round_steps(seqs[r].kv, slots);
    k.slot_a_position = k.slot_a_position && seqs[r].kv.ring <= 0;
    any_slot_a_position = any_slot_a_position || seqs[r].kv.ring <= 0;
  }
  k.mixed = any_slot_a_position && !k.slot_a_position;
  return k;
}
}  // namespace

int rel_seqs_kernels(const RelSeq* seqs, int rows, int hd, int splits) {
  const RelSeqsKind kind = rel_seqs_kind(seqs, rows, hd, "rel_seqs_kernels");
  if (kind.mixed_fp8 || kind.mixed_copy) return -1;
  const RelSeqsRound round = rel_seqs_round(seqs, rows, rel_round_slots(splits));
  return kind.number() | round.number() << RelSeqsKind::kBits;
}

bool rel_attn_prep_seqs(const RelSeq* seqs, const RelSeq* dev, int rows, const float* q_in, int ldq, const float* k_in,
                        int ldk, const float* v_in, int ldv, const float* r_in, int ldr, const float* q_clip_w,
                        const float* r_clip_w, float qk_clip, float rel_clip, float v_eps, int log_floor,
                        float log_alpha, int nh, int nkv, int hd, int d_rel, bool is_swa, float* q_out, float* r_out,
                        cudaStream_t st, const KvShortConv* kv_sc) {
  const RelSeqsKind kind = rel_seqs_kind(seqs, rows, hd, "rel_attn_prep_seqs");
  if (kind.mixed_fp8 || kind.mixed_copy) return false;
  if (!kind.any) return true;
  const int threads = std::max(32, ((std::max(hd, d_rel) + 31) / 32) * 32);
  const size_t smem = kind.copy ? size_t(2) * size_t(hd) * sizeof(float) : 0;
  const bool has_sc = kv_sc && kv_sc->k_w && kv_sc->v_w;
  KvShortConv sc{};
  if (has_sc) {
    sc = *kv_sc;
    if (sc.conv < 2 || sc.conv > kMaxShortConv)
      throw std::invalid_argument("rel_attn_prep_seqs: kv_sc conv out of range");
    for (int r = 0; r < rows; ++r) {
      const RelSeq& e = seqs[r];
      if (e.rows <= 0) continue;
      if (!e.win) throw std::invalid_argument("rel_attn_prep_seqs: a sequence without a K/V ShortConv window");
      if (e.next_sel >= 0 && e.next_sel == sc.in_sel && e.rows > 1)
        throw std::invalid_argument("rel_attn_prep_seqs: next_sel aliases in_sel for a sequence of several rows");
    }
  }
  const dim3 grid(nh + nkv, rows);
  if (has_sc) {
    if (kind.compact)
      k_rel_attn_prep_seqs<true, true><<<grid, threads, smem, st>>>(
          dev, q_in, ldq, k_in, ldk, v_in, ldv, r_in, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, v_eps, log_floor,
          log_alpha, nh, nkv, hd, d_rel, int(is_swa), q_out, r_out, sc);
    else
      k_rel_attn_prep_seqs<false, true><<<grid, threads, smem, st>>>(
          dev, q_in, ldq, k_in, ldk, v_in, ldv, r_in, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, v_eps, log_floor,
          log_alpha, nh, nkv, hd, d_rel, int(is_swa), q_out, r_out, sc);
  } else {
    if (kind.compact)
      k_rel_attn_prep_seqs<true, false><<<grid, threads, smem, st>>>(
          dev, q_in, ldq, k_in, ldk, v_in, ldv, r_in, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, v_eps, log_floor,
          log_alpha, nh, nkv, hd, d_rel, int(is_swa), q_out, r_out, sc);
    else
      k_rel_attn_prep_seqs<false, false><<<grid, threads, smem, st>>>(
          dev, q_in, ldq, k_in, ldk, v_in, ldv, r_in, ldr, q_clip_w, r_clip_w, qk_clip, rel_clip, v_eps, log_floor,
          log_alpha, nh, nkv, hd, d_rel, int(is_swa), q_out, r_out, sc);
  }
  return true;
}

bool rel_attention_seqs(const RelSeq* seqs, const RelSeq* dev, int rows, const float* q, const float* r,
                        const float* rel_bias, const float* sink, int ld_sink, const float* gate, int ld_gate, int nh,
                        int nkv, int hd, int d_rel, int rel_extent, int window, float* out, int ld_out, float* partial,
                        int splits, const Launch& L, bool q8) {
  if (q8 && out) throw std::invalid_argument("rel_attention_seqs: Q8 output needs null out");
  const RelSeqsKind kind = rel_seqs_kind(seqs, rows, hd, "rel_attention_seqs");
  if (kind.mixed_fp8 || (hd != 32 && hd != 64 && hd != 128 && hd != 256)) return false;
  if (!kind.any) return true;
  const float scale = 1.f / std::sqrt(float(hd));
  const int slots = rel_round_slots(splits);
  const RelSeqsRound round = rel_seqs_round(seqs, rows, slots);
  // The far kernel is a launch's for every sequence or for none: where a sequence over a cache of a slot a position
  // would take far tiles in a launch of its own and another's cache is a ring, the sequences are not taken together
  // (each row keeps its own launch's bits).
  if (round.mixed && rel_round_shape(L, hd, nh, nkv, d_rel) &&
      rel_round_far_least(L, true, rel_extent, window, splits, slots) > 0)
    return false;
  const bool steps = round.steps, slot_a_position = round.slot_a_position;
  switch (hd) {
    case 32:
      dispatch_rel_attention_seqs<32>(dev, kind.fp8, q, r, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel,
                                      rel_extent, window, rows, scale, out, ld_out, partial, splits, L, q8, steps,
                                      slot_a_position);
      break;
    case 64:
      dispatch_rel_attention_seqs<64>(dev, kind.fp8, q, r, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel,
                                      rel_extent, window, rows, scale, out, ld_out, partial, splits, L, q8, steps,
                                      slot_a_position);
      break;
    case 128:
      dispatch_rel_attention_seqs<128>(dev, kind.fp8, q, r, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel,
                                       rel_extent, window, rows, scale, out, ld_out, partial, splits, L, q8, steps,
                                       slot_a_position);
      break;
    default:
      dispatch_rel_attention_seqs<256>(dev, kind.fp8, q, r, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel,
                                       rel_extent, window, rows, scale, out, ld_out, partial, splits, L, q8, steps,
                                       slot_a_position);
      break;
  }
  return true;
}

}  // namespace flyx::cuda
