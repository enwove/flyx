// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Normalized block-wise Sylvester Walsh-Hadamard transform (FWHT) kernels.
//
// Matches ops/fwht/ref.h in canonical butterfly order (stride = 1, 2, ..., B/2):
//   - Forward (!inverse): y = H_B(D(P x))
//   - Inverse (inverse):  y = D(H_B x)
// Every row is transformed independently (row-count invariant for Gate 4) with
// zero dynamic allocations and CUDA-graph safe launches.
#include "backends/cuda/kernels/common/launch.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace flyx::cuda {
namespace {

template <class T>
__device__ __forceinline__ float fwht_load(T v);
template <>
__device__ __forceinline__ float fwht_load<float>(float v) {
  return v;
}
template <>
__device__ __forceinline__ float fwht_load<bf16>(bf16 v) {
  return __bfloat162float(v);
}
template <>
__device__ __forceinline__ float fwht_load<__half>(__half v) {
  return __half2float(v);
}

template <class T>
__device__ __forceinline__ T fwht_store(float v);
template <>
__device__ __forceinline__ float fwht_store<float>(float v) {
  return v;
}
template <>
__device__ __forceinline__ bf16 fwht_store<bf16>(float v) {
  return __float2bfloat16_rn(v);
}
template <>
__device__ __forceinline__ __half fwht_store<__half>(float v) {
  return __float2half_rn(v);
}

__device__ __forceinline__ int gdn_tiled_index(int grouped_c, int nk, int rep, int dv) {
  const int d = grouped_c % dv;
  const int vh = grouped_c / dv;
  const int k = vh / rep;
  const int i = vh - k * rep;
  return (i * nk + k) * dv + d;
}

// Register-only warp-shuffle FWHT for power-of-two B in {2, 4, 8, 16, 32}.
// Zero shared memory; every warp thread participates in __shfl_xor_sync.
template <class T>
__global__ void k_fwht_warp(const T* x, int ldx, T* y, int ldy, int rows, int K, int B,
                            float inv_sqrt_b, const int8_t* __restrict__ signs, int inverse, int gdn_nk, int gdn_rep,
                            int gdn_dv) {
  pdl_trigger();
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = rows * K;
  const int lane = threadIdx.x & 31;
  const bool active = gid < total;

  int r = 0, c = 0;
  float v = 0.f;
  if (active) {
    r = gid / K;
    c = gid - r * K;
    const int src_c = (!inverse && gdn_rep > 1) ? gdn_tiled_index(c, gdn_nk, gdn_rep, gdn_dv) : c;
    v = fwht_load(x[size_t(r) * size_t(ldx) + size_t(src_c)]);
    if (!inverse && signs) v *= float(signs[c]);
  }

  for (int s = 1; s < B; s <<= 1) {
    const float peer = __shfl_xor_sync(0xffffffffu, v, s);
    v = ((lane & s) == 0) ? (v + peer) : (peer - v);
  }

  if (active) {
    v *= inv_sqrt_b;
    if (inverse && signs) v *= float(signs[c]);
    y[size_t(r) * size_t(ldy) + size_t(c)] = fwht_store<T>(v);
  }
}

// Block-level FWHT for power-of-two B in {64, 128, 256, 512, 1024, 2048, 4096}.
// One CTA per (row, block); canonical butterfly order:
//   - stages 1..16:       warp shuffle in registers
//   - stages 32..T_cta/2: transposed warp shuffle via padded shared memory
//   - stages 256..B/2:    in-register butterflies across E = B / T_cta elements
template <class T>
__global__ void k_fwht_block(const T* x, int ldx, T* y, int ldy, int K, int B,
                             float inv_sqrt_b, const int8_t* __restrict__ signs, int inverse, int gdn_nk, int gdn_rep,
                             int gdn_dv) {
  pdl_trigger();
  extern __shared__ float smem[];

  const int blocks_per_row = K / B;
  const int r = blockIdx.x / blocks_per_row;
  const int blk = blockIdx.x - r * blocks_per_row;
  const int c_base = blk * B;

  const int T_cta = blockDim.x;  // 64, 128, or 256
  const int W_cta = T_cta >> 5;  // 2, 4, or 8 warps
  const int E = B / T_cta;       // 1..16
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Step 1: Coalesced load + forward permute/sign + warp stages 1, 2, 4, 8, 16.
  for (int e = 0; e < E; ++e) {
    const int c = c_base + e * T_cta + tid;
    const int src_c = (!inverse && gdn_rep > 1) ? gdn_tiled_index(c, gdn_nk, gdn_rep, gdn_dv) : c;
    float val = fwht_load(x[size_t(r) * size_t(ldx) + size_t(src_c)]);
    if (!inverse && signs) val *= float(signs[c]);
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
      const float peer = __shfl_xor_sync(0xffffffffu, val, s);
      val = ((lane & s) == 0) ? (val + peer) : (peer - val);
    }
    smem[(e * W_cta + warp) * 33 + lane] = val;
  }
  __syncthreads();

  // Step 2: Transpose load so each warp holds W_cta partners for strides 32, 64, 128.
  const int w_idx = tid & (W_cta - 1);
  const int col = tid / W_cta;
  float v[16];
  for (int e = 0; e < E; ++e) {
    float val = smem[(e * W_cta + w_idx) * 33 + col];
    for (int sw = 1; sw < W_cta; sw <<= 1) {
      const float peer = __shfl_xor_sync(0xffffffffu, val, sw);
      val = ((w_idx & sw) == 0) ? (val + peer) : (peer - val);
    }
    v[e] = val;
  }

  // Step 3: In-register butterflies for strides 256, 512, 1024, 2048 (when E > 1).
  for (int step = 1; step < E; step <<= 1) {
    for (int base = 0; base < E; base += 2 * step) {
      for (int j = 0; j < step; ++j) {
        const float a = v[base + j];
        const float b = v[base + j + step];
        v[base + j] = a + b;
        v[base + j + step] = a - b;
      }
    }
  }

  // Step 4: Transpose back through smem for coalesced global stores.
  __syncthreads();
  for (int e = 0; e < E; ++e) smem[(e * W_cta + w_idx) * 33 + col] = v[e];
  __syncthreads();

  for (int e = 0; e < E; ++e) {
    const int c = c_base + e * T_cta + tid;
    float val = smem[(e * W_cta + warp) * 33 + lane] * inv_sqrt_b;
    if (inverse && signs) val *= float(signs[c]);
    y[size_t(r) * size_t(ldy) + size_t(c)] = fwht_store<T>(val);
  }
}

template <class T>
void launch_fwht(const T* x, int ldx, T* y, int ldy, int rows, int K, int B, const int8_t* signs, bool inverse,
                 cudaStream_t st, int gdn_nk, int gdn_rep, int gdn_dv) {
  if (rows <= 0 || K <= 0) return;
  if (B < 2 || B > 4096 || (B & (B - 1)) != 0 || (K % B) != 0) {
    std::fprintf(stderr, "flyx-cuda: invalid fwht parameters (K=%d, B=%d)\n", K, B);
    std::abort();
  }
  const float inv_sqrt_b = float(1.0 / std::sqrt(double(B)));
  const int inv_flag = inverse ? 1 : 0;
  if (B <= 32) {
    constexpr int kThreads = 256;
    const int blocks = ceil_div(rows * K, kThreads);
    k_fwht_warp<T><<<blocks, kThreads, 0, st>>>(x, ldx, y, ldy, rows, K, B, inv_sqrt_b, signs, inv_flag, gdn_nk,
                                                gdn_rep, gdn_dv);
  } else {
    const int threads = B <= 128 ? B : 256;
    const int grid = rows * (K / B);
    const size_t smem_bytes = size_t(B / 32) * 33 * sizeof(float);
    k_fwht_block<T><<<grid, threads, smem_bytes, st>>>(x, ldx, y, ldy, K, B, inv_sqrt_b, signs, inv_flag, gdn_nk,
                                                       gdn_rep, gdn_dv);
  }
}

}  // namespace

void fwht_f32(const float* x, int ldx, float* y, int ldy, int rows, int K, int B, const int8_t* signs, bool inverse,
              cudaStream_t st, int gdn_nk, int gdn_rep, int gdn_dv) {
  launch_fwht(x, ldx, y, ldy, rows, K, B, signs, inverse, st, gdn_nk, gdn_rep, gdn_dv);
}

void fwht_bf16(const bf16* x, int ldx, bf16* y, int ldy, int rows, int K, int B, const int8_t* signs, bool inverse,
               cudaStream_t st) {
  launch_fwht(x, ldx, y, ldy, rows, K, B, signs, inverse, st, 0, 0, 0);
}

void fwht_f16(const __half* x, int ldx, __half* y, int ldy, int rows, int K, int B, const int8_t* signs, bool inverse,
              cudaStream_t st) {
  launch_fwht(x, ldx, y, ldy, rows, K, B, signs, inverse, st, 0, 0, 0);
}

}  // namespace flyx::cuda
