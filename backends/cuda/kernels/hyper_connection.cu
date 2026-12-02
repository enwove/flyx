// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/kernels.cuh"

namespace flyx::cuda {
namespace {

constexpr int kHcNormCache = 10;

// Exact block_sum order for 512-thread (16-warp) blocks (matches rows.cu block512_sum bit-for-bit).
__device__ __forceinline__ float hc_block512_sum(float v) {
  __shared__ float sh[16];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  const float t = lane < 16 ? sh[lane] : 0.f;
  return warp_sum(t);
}

__global__ void k_hc_rows(int phase, float* x, float* wide, const float* norm, const float* inject, const float* gain,
                          int streams, int hidden, float* wide_copy) {
  pdl_trigger();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (i >= hidden) return;
  const size_t x_at = size_t(r) * hidden + i;
  float sum = 0;
  for (int c = 0; c < streams; ++c) {
    const size_t stream = size_t(r) * streams + c, j = stream * hidden + i;
    if (phase == FLYX_HC_EXPAND) {
      wide[j] = x[x_at];
    } else if (phase == FLYX_HC_SCATTER) {
      const float v = wide[j] + (2.f / (1.f + expf(-inject[stream] / streams))) * x[x_at];
      wide[j] = v;
      if (wide_copy) wide_copy[j] = v;
    } else {
      sum += norm[j] / (1.f + expf(-gain[j]));
    }
  }
  if (phase == FLYX_HC_MIX || phase == FLYX_HC_COLLAPSE) x[x_at] = sum / streams;
}

__global__ void k_hc_down(float* x, int64_t n, int streams) {
  pdl_trigger();
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] = silu(x[i] / streams);
}

__global__ void k_hc_down_split(const float* src, int ld_src, float* act, float* inject, int rank, int streams) {
  pdl_trigger();
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  const float* sr = src + size_t(r) * ld_src;
  if (k < rank) {
    act[size_t(r) * rank + k] = silu(sr[k] / streams);
  } else if (inject && k < rank + streams) {
    inject[size_t(r) * streams + (k - rank)] = sr[k];
  }
}

__global__ void __launch_bounds__(512, 2)
    k_hc_rmsnorm(const float* x, int ldx, const float* w, float offset, float eps, float* y, int ldy, int hidden) {
  pdl_trigger();
  const int c = blockIdx.x, r = blockIdx.y;
  const float* xr = x + size_t(r) * ldx + size_t(c) * hidden;
  const float* wr = w + size_t(c) * hidden;
  float* yr = y + size_t(r) * ldy + size_t(c) * hidden;
  float xv[kHcNormCache], wv[kHcNormCache];
#pragma unroll
  for (int u = 0; u < kHcNormCache; ++u) {
    const int i = threadIdx.x + u * 512;
    if (i < hidden) xv[u] = xr[i], wv[u] = wr[i];
  }
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < kHcNormCache; ++u)
    if (threadIdx.x + u * 512 < hidden) ss = __fmaf_rn(xv[u], xv[u], ss);
  for (int i = threadIdx.x + kHcNormCache * 512; i < hidden; i += 512) {
    const float v = xr[i];
    ss = __fmaf_rn(v, v, ss);
  }
  const float inv = rsqrtf(hc_block512_sum(ss) / hidden + eps);
#pragma unroll
  for (int u = 0; u < kHcNormCache; ++u) {
    const int i = threadIdx.x + u * 512;
    if (i < hidden) yr[i] = __fmul_rn(xv[u] * inv, offset + wv[u]);
  }
  for (int i = threadIdx.x + kHcNormCache * 512; i < hidden; i += 512) yr[i] = __fmul_rn(xr[i] * inv, offset + wr[i]);
}

__global__ void __launch_bounds__(512, 2)
    k_hc_scatter_rmsnorm(const float* x_scat, const float* inject, float* wide, float* wide_copy, const float* w,
                         float offset, float eps, Out o, int streams, int hidden) {
  pdl_trigger();
  const int c = blockIdx.x, r = blockIdx.y;
  const int W = streams * hidden;
  const size_t base = size_t(r) * W + size_t(c) * hidden;
  const float* wr = w + size_t(c) * hidden;
  const float* xr = x_scat ? (x_scat + size_t(r) * hidden) : nullptr;
  const float inj_scale = xr ? (2.f / (1.f + expf(-inject[size_t(r) * streams + c] / streams))) : 0.f;

  float xv[kHcNormCache], wv[kHcNormCache];
#pragma unroll
  for (int u = 0; u < kHcNormCache; ++u) {
    const int i = threadIdx.x + u * 512;
    if (i < hidden) {
      float v = wide[base + i];
      if (xr) {
        v += inj_scale * xr[i];
        wide[base + i] = v;
        if (wide_copy) wide_copy[base + i] = v;
      }
      xv[u] = v;
      wv[u] = wr[i];
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < kHcNormCache; ++u)
    if (threadIdx.x + u * 512 < hidden) ss = __fmaf_rn(xv[u], xv[u], ss);
  for (int i = threadIdx.x + kHcNormCache * 512; i < hidden; i += 512) {
    float v = wide[base + i];
    if (xr) {
      v += inj_scale * xr[i];
      wide[base + i] = v;
      if (wide_copy) wide_copy[base + i] = v;
    }
    ss = __fmaf_rn(v, v, ss);
  }
  const float inv = rsqrtf(hc_block512_sum(ss) / hidden + eps);
  if (o.q8) {
#pragma unroll
    for (int u = 0; u < kHcNormCache; ++u) {
      const int i = threadIdx.x + u * 512;
      if (i < hidden) put_q8<false, true>(o, r, (c * hidden + i) >> 5, __fmul_rn(xv[u] * inv, offset + wv[u]));
    }
    for (int i = threadIdx.x + kHcNormCache * 512; i < hidden; i += 512)
      put_q8<false, true>(o, r, (c * hidden + i) >> 5, __fmul_rn(wide[base + i] * inv, offset + wr[i]));
    return;
  }
#pragma unroll
  for (int u = 0; u < kHcNormCache; ++u) {
    const int i = threadIdx.x + u * 512;
    if (i < hidden) put<true>(o, base + i, base + i, __fmul_rn(xv[u] * inv, offset + wv[u]));
  }
  for (int i = threadIdx.x + kHcNormCache * 512; i < hidden; i += 512)
    put<true>(o, base + i, base + i, __fmul_rn(wide[base + i] * inv, offset + wr[i]));
}

// 256 threads (8 warps) per block, 32 consecutive output columns i = i0..i0+31 per block, 1 row per blockIdx.y.
// Each warp handles 4 columns sequentially across all `streams`; warp 0 writes x and optional staged scratch/MoE Q8.
__global__ void __launch_bounds__(256)
    k_hc_up_mix_bf16(const float* act, const bf16* up_w, const float* hc_norm, float* x, int streams, int hidden,
                     int rank, Out o, Out moe_o) {
  pdl_trigger();
  extern __shared__ float smem[];
  float* s_act = smem;
  float* sx = smem + rank;
  const int r = blockIdx.y;
  const int i0 = int(blockIdx.x) * 32;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float* ar = act + size_t(r) * rank;
  for (int k = threadIdx.x; k < rank; k += 256) s_act[k] = ar[k];
  __syncthreads();

  const int W = streams * hidden;
  const float* nr = hc_norm + size_t(r) * W;
  const bool even_rank = (rank & 1) == 0;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int col = warp * 4 + t;
    const int i = i0 + col;
    if (i >= hidden) continue;
    float sum = 0.f;
    for (int c = 0; c < streams; ++c) {
      const bf16* wr = up_w + size_t(c * hidden + i) * rank;
      float acc = 0.f;
      if (even_rank) {
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(wr);
        for (int k2 = lane; k2 < (rank >> 1); k2 += 32) {
          const float2 wf = __bfloat1622float2(w2[k2]);
          acc = __fmaf_rn(s_act[2 * k2], wf.x, acc);
          acc = __fmaf_rn(s_act[2 * k2 + 1], wf.y, acc);
        }
      } else {
        for (int k = lane; k < rank; k += 32) acc = __fmaf_rn(s_act[k], __bfloat162float(wr[k]), acc);
      }
      const float gain = warp_sum(acc);
      if (lane == 0) sum += nr[size_t(c) * hidden + i] / (1.f + expf(-gain));
    }
    if (lane == 0) sx[col] = sum / float(streams);
  }
  __syncthreads();

  if (warp == 0) {
    const int i = i0 + lane;
    if (i < hidden) {
      const float v = sx[lane];
      const size_t at = size_t(r) * hidden + i;
      x[at] = v;
      if (o.q8) {
        put_q8<false, false>(o, r, i0 >> 5, v);
      } else if (o.hi || o.f32) {
        put<false>(o, at, at, v);
      }
      if (moe_o.q8) put_q8<true, false>(moe_o, r, i0 >> 5, v);
    }
  }
}

// Q8_0 up-projection fused with sigmoid stream mix + optional next-layer staging (rank % 32 == 0, rank <= 1024).
// Warps quantize act[r, 0..rank-1] into shared memory in exact blocks_stage Q8_0 format, then evaluate Q8_0 dp4a
// dots across all `streams`, matching unfused gemm_blocks_round_q8 + hc_rows to float32 accumulation order.
__global__ void __launch_bounds__(256)
    k_hc_up_mix_q8(const float* act, const uint8_t* up_data, const uint16_t* up_scales, const float* hc_norm, float* x,
                   int streams, int hidden, int rank, Out o, Out moe_o) {
  pdl_trigger();
  extern __shared__ uint32_t smem_u32[];
  const int nblk = rank >> 5;
  int32_t* s_q4 = reinterpret_cast<int32_t*>(smem_u32);
  int8_t* s_q = reinterpret_cast<int8_t*>(s_q4);
  float* s_d = reinterpret_cast<float*>(smem_u32 + (rank >> 2));
  float* sx = s_d + nblk;
  const int r = blockIdx.y;
  const int i0 = int(blockIdx.x) * 32;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float* ar = act + size_t(r) * rank;
  for (int g = warp; g < nblk; g += 8) {
    const float v = ar[32 * g + lane];
    float m = fabsf(v);
#pragma unroll
    for (int s = 16; s; s >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
    const float dg = m / 127.f;
    s_q[32 * g + lane] = int8_t(q8_of(v, dg));
    if (lane == 0) s_d[g] = dg;
  }
  __syncthreads();

  const int W = streams * hidden;
  const float* nr = hc_norm + size_t(r) * W;
  const int n4 = rank >> 2;
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int col = warp * 4 + t;
    const int i = i0 + col;
    if (i >= hidden) continue;
    float sum = 0.f;
    for (int c = 0; c < streams; ++c) {
      const size_t row = size_t(c) * hidden + i;
      const int32_t* w4 = reinterpret_cast<const int32_t*>(up_data + row * rank);
      const uint16_t* sc = up_scales + row * nblk;
      float acc = 0.f;
      for (int k4 = lane; k4 < n4; k4 += 32) {
        const int g = k4 >> 3;
        const int dp = __dp4a(w4[k4], s_q4[k4], 0);
        const float d = __half2float(__ushort_as_half(sc[g])) * s_d[g];
        acc = __fmaf_rn(float(dp), d, acc);
      }
      const float gain = warp_sum(acc);
      if (lane == 0) sum += nr[row] / (1.f + expf(-gain));
    }
    if (lane == 0) sx[col] = sum / float(streams);
  }
  __syncthreads();

  if (warp == 0) {
    const int i = i0 + lane;
    if (i < hidden) {
      const float v = sx[lane];
      const size_t at = size_t(r) * hidden + i;
      x[at] = v;
      if (o.q8) {
        put_q8<false, false>(o, r, i0 >> 5, v);
      } else if (o.hi || o.f32) {
        put<false>(o, at, at, v);
      }
      if (moe_o.q8) put_q8<true, false>(moe_o, r, i0 >> 5, v);
    }
  }
}

__global__ void k_shared_add(float* x, const float* input, const float* router, const float* expert, const float* base,
                             int hidden) {
  pdl_trigger();
  const size_t row = size_t(blockIdx.x) * hidden;
  float dot = 0;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) dot += input[row + i] * router[i];
  const float gate = 1.f / (1.f + expf(-block_sum(dot)));
  const float* src = base ? base : x;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) x[row + i] = src[row + i] + gate * expert[row + i];
}

}  // namespace

void hc_rows(int phase, float* x, float* wide, const float* norm, const float* inject, const float* gain, int rows,
             int streams, int hidden, cudaStream_t st, float* wide_copy) {
  k_hc_rows<<<dim3((hidden + 255) / 256, rows), 256, 0, st>>>(phase, x, wide, norm, inject, gain, streams, hidden,
                                                              wide_copy);
}

void hc_down_silu(float* x, int64_t elements, int streams, cudaStream_t st) {
  k_hc_down<<<(elements + 255) / 256, 256, 0, st>>>(x, elements, streams);
}

void hc_down_silu_split(const float* src, int ld_src, float* act, float* inject, int rows, int rank, int streams,
                        cudaStream_t st) {
  const int n = inject ? (rank + streams) : rank;
  k_hc_down_split<<<dim3((n + 255) / 256, rows), 256, 0, st>>>(src, ld_src, act, inject, rank, streams);
}

void hc_rmsnorm(const float* x, int ldx, const float* w, float offset, float eps, float* y, int ldy, int rows,
                int streams, int hidden, cudaStream_t st) {
  k_hc_rmsnorm<<<dim3(streams, rows), 512, 0, st>>>(x, ldx, w, offset, eps, y, ldy, hidden);
}

void hc_scatter_rmsnorm(const float* x_scat, const float* inject, float* wide, float* wide_copy, const float* w,
                        float offset, float eps, float* hc_norm, int rows, int streams, int hidden, const Launch& L,
                        bool stage, bool q8) {
  if (stage && q8 && hidden % 32 != 0)
    throw std::runtime_error("hc_scatter_rmsnorm: Q8 staging requires hidden multiple of 32");
  Out o{};
  if (stage) {
    o = split_out(L, rows, streams * hidden, q8);
    o.also = hc_norm;
  } else {
    o.y = hc_norm;
  }
  k_hc_scatter_rmsnorm<<<dim3(streams, rows), 512, 0, L.st>>>(x_scat, inject, wide, wide_copy, w, offset, eps, o,
                                                               streams, hidden);
}

void hc_up_mix(const float* act, const bf16* up_w, const float* hc_norm, float* x, int rows, int streams, int hidden,
               int rank, const Launch& L, bool stage_lin, bool stage_q8, const MoeScratch* moe_sc, bool moe_mins) {
  if (((stage_lin && stage_q8) || (moe_sc && moe_sc->q8_a)) && hidden % 32 != 0)
    throw std::runtime_error("hc_up_mix: Q8 staging requires hidden multiple of 32");
  Out o{};
  if (stage_lin) o = split_out(L, rows, hidden, stage_q8);
  Out moe_o{};
  if (moe_sc && moe_sc->q8_a) {
    moe_o.q8 = moe_sc->q8_a;
    moe_o.q8_d = moe_sc->q8_d;
    moe_o.q8_sums = moe_mins ? moe_sc->q8_s : nullptr;
    moe_o.q8_k = hidden;
  }
  const size_t smem = size_t(rank + 32) * sizeof(float);
  k_hc_up_mix_bf16<<<dim3((hidden + 31) / 32, rows), 256, smem, L.st>>>(act, up_w, hc_norm, x, streams, hidden, rank, o,
                                                                        moe_o);
}

void hc_up_mix_q8(const float* act, const BlockMat& up_q8, const float* hc_norm, float* x, int rows, int streams,
                  int hidden, int rank, const Launch& L, bool stage_lin, bool stage_q8, const MoeScratch* moe_sc,
                  bool moe_mins) {
  if (rank <= 0 || rank % 32 != 0)
    throw std::runtime_error("hc_up_mix_q8: rank must be a positive multiple of 32");
  if (((stage_lin && stage_q8) || (moe_sc && moe_sc->q8_a)) && hidden % 32 != 0)
    throw std::runtime_error("hc_up_mix_q8: Q8 staging requires hidden multiple of 32");
  Out o{};
  if (stage_lin) o = split_out(L, rows, hidden, stage_q8);
  Out moe_o{};
  if (moe_sc && moe_sc->q8_a) {
    moe_o.q8 = moe_sc->q8_a;
    moe_o.q8_d = moe_sc->q8_d;
    moe_o.q8_sums = moe_mins ? moe_sc->q8_s : nullptr;
    moe_o.q8_k = hidden;
  }
  const size_t smem = size_t(rank) + (size_t(rank / 32) + 32) * sizeof(float);
  k_hc_up_mix_q8<<<dim3((hidden + 31) / 32, rows), 256, smem, L.st>>>(act, up_q8.data, up_q8.scales, hc_norm, x,
                                                                      streams, hidden, rank, o, moe_o);
}

void shared_expert_add(float* x, const float* input, const float* router, const float* expert, int rows, int hidden,
                       cudaStream_t st, const float* base) {
  k_shared_add<<<rows, 256, 0, st>>>(x, input, router, expert, base, hidden);
}
}  // namespace flyx::cuda
