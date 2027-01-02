// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The hyper-connections of a prompt pass (hc_prefill_fast.cuh): a row's streams scattered into, normed and staged by
// one block, on float32 streams or bf16 ones.

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/hc_base.cuh"
#include "backends/cuda/kernels/hc_prefill_fast.cuh"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/norm.cuh"

namespace flyx::cuda {
namespace {

// block512_sum's arithmetic (the same warp_sum trees, the same 16 partials) for a kernel that sums more than once:
// the partials alternate between two arrays, so a call's stores never meet the reads of the call before it (a thread
// stores into sh[p] again two calls later, past the barrier of the call between, which every thread reaches only
// after its reads of sh[p]).
__device__ __forceinline__ float row512_sum(float v, float (&sh)[2][16], int& parity) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) sh[parity][warp] = v;
  __syncthreads();
  const float t = lane < 16 ? sh[parity][lane] : 0.f;
  parity ^= 1;
  return warp_sum(t);
}
// row512_sum's two-barrier maximum: warp shuffle maximum, per-warp partials in sh[buf], warp 0 reduces the 16 warps
// and broadcasts through sh[buf][0].  All threads of the 512-thread CTA get the result.
__device__ __forceinline__ float row512_max(float v, float (&sh)[2][16], int& parity) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int buf = parity;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  if (lane == 0) sh[buf][warp] = v;
  __syncthreads();
  if (warp == 0) {
    float t = lane < 16 ? sh[buf][lane] : 0.f;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
    if (lane == 0) sh[buf][0] = t;
  }
  __syncthreads();
  const float m = sh[buf][0];
  parity ^= 1;
  return m;
}

struct HcRowArgs {
  const float* x_scat;  // [rows][hidden], or null (MOE: computed in the CTA)
  const float* inject;  // [rows][streams]
  void* wide;           // [rows][streams][hidden]: float (k_hc_row) or bf16 (k_hc_row16)
  float* wide_copy;     // or null
  const float* w;       // [streams][hidden] (NORM)
  float offset, eps;
  Out o;                // NORM: where the normalized values go (hc_scatter_rmsnorm's Out)
  float* inv_rms_out;   // NORM: [rows][streams], or null
  HcMoeSum moe;         // MOE
  int streams, hidden;
};

// Float32 streams, one CTA (512 threads, 16 warps) a row.  Thread t owns the row's elements i = t + 512 u (u < Cache,
// i < hidden), as the virtual lanes of k_hc_scatter_rmsnorm own a stream's: the scatter source x (x_scat's row, or MOE:
// the MoE's sum, which k_moe_weighted_sum_shared_vec4 computes element by element) is read or computed once into
// registers, then each stream c in ascending order: wide's values (prefetched while the stream before is reduced), the
// scatter's sum v = wide + (2 / (1 + exp(-inject / streams))) x stored, and NORM:
// ss = fma chain of v v over u, block512_sum's tree, inv = rsqrt(ss / hidden + eps), each value
// (v inv) * (offset + w) written as k_hc_scatter_rmsnorm writes it (put_q8 a warp's 32 values a group, or put).
// MOE: the shared expert's gate from float4 partials of input . router over i4 = t + 512 k (the vec4 kernel's).
template <bool MOE, bool NORM, int Cache>
__global__ void __launch_bounds__(512, 2) k_hc_row(const HcRowArgs a) {
  pdl_trigger();
  const int r = int(blockIdx.x), tid = int(threadIdx.x);
  const int H = a.hidden, C = a.streams;
  __shared__ float sh[2][16];
  int parity = 0;
  float4 router0 = make_float4(0.f, 0.f, 0.f, 0.f);
  if constexpr (MOE) {
    if (tid < (H >> 2)) router0 = reinterpret_cast<const float4*>(a.moe.router)[tid];
  }
  pdl_wait();

  float xv[Cache];
#pragma unroll
  for (int u = 0; u < Cache; ++u) xv[u] = 0.f;
  const bool has_x = MOE || a.x_scat != nullptr;
  if constexpr (MOE) {
    __shared__ float s_w[kMoeRouteMaxTopK];
    const int top_k = a.moe.top_k;
    if (tid < top_k) s_w[tid] = a.moe.ew[size_t(r) * top_k + tid];
    const int H4 = H >> 2;
    const float4* in4 = reinterpret_cast<const float4*>(a.moe.input) + size_t(r) * H4;
    const float4* r4 = reinterpret_cast<const float4*>(a.moe.router);
    float dot = 0.f;
    for (int i4 = tid; i4 < H4; i4 += 512) {
      const float4 iv = in4[i4];
      const float4 rv = i4 == tid ? router0 : r4[i4];
      dot = __fmaf_rn(iv.x, rv.x, dot);
      dot = __fmaf_rn(iv.y, rv.y, dot);
      dot = __fmaf_rn(iv.z, rv.z, dot);
      dot = __fmaf_rn(iv.w, rv.w, dot);
    }
    // row512_sum's barrier makes s_w visible to every thread before the weighted sums.
    const float gate = 1.f / (1.f + expf(-row512_sum(dot, sh, parity)));
    const __half* dr = a.moe.down16 + size_t(r) * top_k * H;
    const float* er = a.moe.expert + size_t(r) * H;
#pragma unroll
    for (int u = 0; u < Cache; ++u) {
      const int i = tid + u * 512;
      if (i < H) {
        float total = 0.f;
        for (int k = 0; k < top_k; ++k) total = __fmaf_rn(s_w[k], __half2float(dr[size_t(k) * H + i]), total);
        xv[u] = __fmaf_rn(gate, er[i], total);
      }
    }
  } else if (has_x) {
    const float* xr = a.x_scat + size_t(r) * H;
#pragma unroll
    for (int u = 0; u < Cache; ++u) {
      const int i = tid + u * 512;
      if (i < H) xv[u] = xr[i];
    }
  }

  float* wide = static_cast<float*>(a.wide);
  const size_t row_base = size_t(r) * size_t(C) * size_t(H);
  float nxt[Cache];
#pragma unroll
  for (int u = 0; u < Cache; ++u) {
    const int i = tid + u * 512;
    nxt[u] = i < H ? wide[row_base + i] : 0.f;
  }
  for (int c = 0; c < C; ++c) {
    const size_t base = row_base + size_t(c) * size_t(H);
    float v[Cache];
#pragma unroll
    for (int u = 0; u < Cache; ++u) v[u] = nxt[u];
    if (c + 1 < C) {
#pragma unroll
      for (int u = 0; u < Cache; ++u) {
        const int i = tid + u * 512;
        if (i < H) nxt[u] = wide[base + size_t(H) + i];
      }
    }
    if (has_x) {
      const float inj_scale = 2.f / (1.f + expf(-a.inject[size_t(r) * C + c] / C));
#pragma unroll
      for (int u = 0; u < Cache; ++u) {
        const int i = tid + u * 512;
        if (i < H) {
          float t = v[u];
          t += inj_scale * xv[u];
          wide[base + i] = t;
          if (a.wide_copy) a.wide_copy[base + i] = t;
          v[u] = t;
        }
      }
    }
    if constexpr (NORM) {
      float ss = 0.f;
#pragma unroll
      for (int u = 0; u < Cache; ++u)
        if (tid + u * 512 < H) ss = __fmaf_rn(v[u], v[u], ss);
      const float inv = rsqrtf(row512_sum(ss, sh, parity) / H + a.eps);
      if (a.inv_rms_out && tid == 0) a.inv_rms_out[size_t(r) * C + c] = inv;
      const float* wr = a.w + size_t(c) * H;
      if (a.o.q8) {
        // hidden % 32 == 0 (hc_row_kernel_takes): each warp's 32 values are one whole group, in bounds or not.
#pragma unroll
        for (int u = 0; u < Cache; ++u) {
          const int i = tid + u * 512;
          if (i < H) put_q8<false, true>(a.o, r, (c * H + i) >> 5, __fmul_rn(v[u] * inv, a.offset + wr[i]));
        }
      } else {
#pragma unroll
        for (int u = 0; u < Cache; ++u) {
          const int i = tid + u * 512;
          if (i < H) put<true>(a.o, base + i, base + i, __fmul_rn(v[u] * inv, a.offset + wr[i]));
        }
      }
    }
  }
}

// Four bf16 values (8 bytes, a uint2) to float32, exactly, and four float32 values to bf16 (each rounded to nearest).
__device__ __forceinline__ float4 bf16x4_to_float4(uint2 raw) {
  const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}
__device__ __forceinline__ uint2 float4_to_bf16x4(float4 v) {
  return make_uint2(pack_bf16(v.x, v.y), pack_bf16(v.z, v.w));
}

// Bf16 streams, one CTA a row: thread t owns elements 4 i4 .. 4 i4 + 3, i4 = t + 512 k (k < K4, i4 < hidden / 4), read
// and written 8 bytes (streams), 16 bytes (x, weights, also) at a time.  Every value is k_hc_row's but for the
// scatter's sum, rounded once to bf16 where it is stored and the rounded value kept: the scatter source, the normalized
// (v inv) * (offset + w), put_q8's d = m / 127 and q8_of.  NORM: a stream's ss is an fma chain over the thread's values
// in ascending order, then block512_sum's tree (a prefill pass of more than FLYX_MAX_ROWS rows only, whatever rows
// share it: Gate 4 holds).  8-bit rows (prefill layout, q8_sums null): lanes 8 q .. 8 q + 7 hold one whole group of 32,
// its largest magnitude by three shuffles inside them, one 4-byte store of integers a lane and the group's d from its
// first lane.
template <bool MOE, bool NORM, int K4>
__global__ void __launch_bounds__(512, 2) k_hc_row16(const HcRowArgs a) {
  pdl_trigger();
  const int r = int(blockIdx.x), tid = int(threadIdx.x), lane = tid & 31;
  const int H = a.hidden, C = a.streams, H4 = H >> 2;
  __shared__ float sh[2][16];
  int parity = 0;
  float4 router0 = make_float4(0.f, 0.f, 0.f, 0.f);
  if constexpr (MOE) {
    if (tid < H4) router0 = reinterpret_cast<const float4*>(a.moe.router)[tid];
  }
  pdl_wait();

  float4 xv[K4];
#pragma unroll
  for (int k = 0; k < K4; ++k) xv[k] = make_float4(0.f, 0.f, 0.f, 0.f);
  const bool has_x = MOE || a.x_scat != nullptr;
  if constexpr (MOE) {
    __shared__ float s_w[kMoeRouteMaxTopK];
    const int top_k = a.moe.top_k;
    if (tid < top_k) s_w[tid] = a.moe.ew[size_t(r) * top_k + tid];
    const float4* in4 = reinterpret_cast<const float4*>(a.moe.input) + size_t(r) * H4;
    const float4* r4 = reinterpret_cast<const float4*>(a.moe.router);
    float dot = 0.f;
    for (int i4 = tid; i4 < H4; i4 += 512) {
      const float4 iv = in4[i4];
      const float4 rv = i4 == tid ? router0 : r4[i4];
      dot = __fmaf_rn(iv.x, rv.x, dot);
      dot = __fmaf_rn(iv.y, rv.y, dot);
      dot = __fmaf_rn(iv.z, rv.z, dot);
      dot = __fmaf_rn(iv.w, rv.w, dot);
    }
    // row512_sum's barrier makes s_w visible to every thread before the weighted sums.
    const float gate = 1.f / (1.f + expf(-row512_sum(dot, sh, parity)));
    const __half* dr = a.moe.down16 + size_t(r) * top_k * H;
    const float4* er4 = reinterpret_cast<const float4*>(a.moe.expert + size_t(r) * H);
#pragma unroll
    for (int k = 0; k < K4; ++k) {
      const int i4 = tid + k * 512;
      if (i4 < H4) {
        float4 total = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int e = 0; e < top_k; ++e) {
          const uint2 raw = *reinterpret_cast<const uint2*>(dr + size_t(e) * H + 4 * i4);
          const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
          const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
          const float we = s_w[e];
          total.x = __fmaf_rn(we, lo.x, total.x);
          total.y = __fmaf_rn(we, lo.y, total.y);
          total.z = __fmaf_rn(we, hi.x, total.z);
          total.w = __fmaf_rn(we, hi.y, total.w);
        }
        const float4 ev = er4[i4];
        xv[k] = make_float4(__fmaf_rn(gate, ev.x, total.x), __fmaf_rn(gate, ev.y, total.y),
                            __fmaf_rn(gate, ev.z, total.z), __fmaf_rn(gate, ev.w, total.w));
      }
    }
  } else if (has_x) {
    const float4* xr4 = reinterpret_cast<const float4*>(a.x_scat + size_t(r) * H);
#pragma unroll
    for (int k = 0; k < K4; ++k) {
      const int i4 = tid + k * 512;
      if (i4 < H4) xv[k] = xr4[i4];
    }
  }

  bf16* wide = static_cast<bf16*>(a.wide);
  const size_t row_base = size_t(r) * size_t(C) * size_t(H);
  uint2 nxt[K4];
#pragma unroll
  for (int k = 0; k < K4; ++k) {
    const int i4 = tid + k * 512;
    nxt[k] = i4 < H4 ? reinterpret_cast<const uint2*>(wide + row_base)[i4] : make_uint2(0u, 0u);
  }
  for (int c = 0; c < C; ++c) {
    const size_t base = row_base + size_t(c) * size_t(H);
    uint2* w4 = reinterpret_cast<uint2*>(wide + base);  // base: a multiple of 32 values, 8-byte aligned (launcher)
    float4 v[K4];
#pragma unroll
    for (int k = 0; k < K4; ++k) v[k] = bf16x4_to_float4(nxt[k]);
    if (c + 1 < C) {
#pragma unroll
      for (int k = 0; k < K4; ++k) {
        const int i4 = tid + k * 512;
        if (i4 < H4) nxt[k] = reinterpret_cast<const uint2*>(wide + base + size_t(H))[i4];
      }
    }
    if (has_x) {
      const float inj_scale = 2.f / (1.f + expf(-a.inject[size_t(r) * C + c] / C));
#pragma unroll
      for (int k = 0; k < K4; ++k) {
        const int i4 = tid + k * 512;
        if (i4 < H4) {
          const uint2 packed = float4_to_bf16x4(hc_scatter4(v[k], inj_scale, xv[k]));
          w4[i4] = packed;
          v[k] = bf16x4_to_float4(packed);  // the rounded values
          if (a.wide_copy) reinterpret_cast<float4*>(a.wide_copy + base)[i4] = v[k];
        }
      }
    }
    if constexpr (NORM) {
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < K4; ++k)
        if (tid + k * 512 < H4) {
          ss = __fmaf_rn(v[k].x, v[k].x, ss);
          ss = __fmaf_rn(v[k].y, v[k].y, ss);
          ss = __fmaf_rn(v[k].z, v[k].z, ss);
          ss = __fmaf_rn(v[k].w, v[k].w, ss);
        }
      const float inv = rsqrtf(row512_sum(ss, sh, parity) / H + a.eps);
      if (a.inv_rms_out && tid == 0) a.inv_rms_out[size_t(r) * C + c] = inv;
      const float4* wr4 = reinterpret_cast<const float4*>(a.w + size_t(c) * H);
#pragma unroll
      for (int k = 0; k < K4; ++k) {
        const int i4 = tid + k * 512;
        const bool in = i4 < H4;  // whole groups of 8 lanes (hidden % 32 == 0); every lane runs the shuffles
        const float4 wv = in ? __ldg(wr4 + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 yv =
            make_float4(__fmul_rn(v[k].x * inv, a.offset + wv.x), __fmul_rn(v[k].y * inv, a.offset + wv.y),
                        __fmul_rn(v[k].z * inv, a.offset + wv.z), __fmul_rn(v[k].w * inv, a.offset + wv.w));
        const int i = c * H + 4 * i4;  // the value's place in the row's streams x hidden
        if (a.o.q8) {
          float m = fmaxf(fmaxf(fabsf(yv.x), fabsf(yv.y)), fmaxf(fabsf(yv.z), fabsf(yv.w)));
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
          m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
          if (in) {
            const float dg = q8_scale_of(m);
            const float rcp_d = (dg > 0.f && dg <= 3.402823466e38f) ? __frcp_rn(dg) : 0.f;
            bool ok = rcp_d > 0.f;
            int q0 = q8_of_rcp(yv.x, rcp_d, ok), q1 = q8_of_rcp(yv.y, rcp_d, ok);
            int q2 = q8_of_rcp(yv.z, rcp_d, ok), q3 = q8_of_rcp(yv.w, rcp_d, ok);
            if (!ok) {
              q0 = q8_of(yv.x, dg), q1 = q8_of(yv.y, dg);
              q2 = q8_of(yv.z, dg), q3 = q8_of(yv.w, dg);
            }
            const uint32_t q = uint32_t(uint8_t(int8_t(q0))) | (uint32_t(uint8_t(int8_t(q1))) << 8) |
                               (uint32_t(uint8_t(int8_t(q2))) << 16) | (uint32_t(uint8_t(int8_t(q3))) << 24);
            const size_t at = size_t(r) * a.o.q8_k + i;
            *reinterpret_cast<uint32_t*>(a.o.q8 + at) = q;
            if (!(lane & 7)) a.o.q8_d[size_t(r) * (a.o.q8_k / 32) + (i >> 5)] = dg;
            if (a.o.also) *reinterpret_cast<float4*>(a.o.also + at) = yv;
          }
        } else if (in) {
          put<true>(a.o, base + 4 * i4, base + 4 * i4, yv.x);
          put<true>(a.o, base + 4 * i4 + 1, base + 4 * i4 + 1, yv.y);
          put<true>(a.o, base + 4 * i4 + 2, base + 4 * i4 + 2, yv.z);
          put<true>(a.o, base + 4 * i4 + 3, base + 4 * i4 + 3, yv.w);
        }
      }
    }
  }
}

// k_hc_row16 on a prefill pass's rows writing the per-row INT8 input the per-row TMA GEMMs read: one float scale a
// row (q8_scale_of of the largest |y| across its streams * hidden values) and an int8 code a value (q8_of_rcp from
// __frcp_rn(dg), q8_of where ok clears), stored in q8_out [rows][streams * hidden] and row_scale [rows] (no q8_scale).
// A thread owns one float4 of each stream (hidden <= 2048, 512 threads), the stream's values yv from k_hc_row16's
// arithmetic; up to 4 streams (streams <= 4).  The stream loops unroll over four slots so yv stays in registers; a
// skipped slot is uniform across the CTA (the barrier in row512_sum is reached by every thread or by none).
__global__ void __launch_bounds__(512, 2)
    k_hc_row16_i8(const float* x_scat, const float* inject, bf16* wide16, const float* w, float offset, float eps,
                        float* inv_rms_out, float* wide_copy, int streams, int hidden, int8_t* q8_out,
                        float* row_scale) {
  pdl_trigger();
  const int r = int(blockIdx.x), tid = int(threadIdx.x);
  const int H = hidden, C = streams, H4 = H >> 2;
  __shared__ float sh[2][16];
  int parity = 0;
  const bool in = tid < H4;
  pdl_wait();

  float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
  if (x_scat != nullptr && in) xv = reinterpret_cast<const float4*>(x_scat + size_t(r) * H)[tid];
  const size_t row_base = size_t(r) * size_t(C) * size_t(H);
  uint2 nxt = make_uint2(0u, 0u);
  if (in) nxt = reinterpret_cast<const uint2*>(wide16 + row_base)[tid];
  float4 yv[4];
  float rmax = 0.f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    if (c < C) {
      const size_t base = row_base + size_t(c) * size_t(H);
      uint2* w4 = reinterpret_cast<uint2*>(wide16 + base);
      float4 v = bf16x4_to_float4(nxt);
      if (c + 1 < C && in) nxt = reinterpret_cast<const uint2*>(wide16 + base + size_t(H))[tid];
      if (x_scat != nullptr && in) {
        const float inj_scale = 2.f / (1.f + expf(-inject[size_t(r) * C + c] / C));
        const uint2 packed = float4_to_bf16x4(hc_scatter4(v, inj_scale, xv));
        w4[tid] = packed;
        v = bf16x4_to_float4(packed);
        if (wide_copy) reinterpret_cast<float4*>(wide_copy + base)[tid] = v;
      }
      float ss = 0.f;
      if (in) {
        ss = __fmaf_rn(v.x, v.x, ss);
        ss = __fmaf_rn(v.y, v.y, ss);
        ss = __fmaf_rn(v.z, v.z, ss);
        ss = __fmaf_rn(v.w, v.w, ss);
      }
      const float inv = rsqrtf(row512_sum(ss, sh, parity) / H + eps);
      if (inv_rms_out && tid == 0) inv_rms_out[size_t(r) * C + c] = inv;
      const float4* wr4 = reinterpret_cast<const float4*>(w + size_t(c) * H);
      float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
      if (in) {
        const float4 wv = __ldg(wr4 + tid);
        y = make_float4(__fmul_rn(v.x * inv, offset + wv.x), __fmul_rn(v.y * inv, offset + wv.y),
                        __fmul_rn(v.z * inv, offset + wv.z), __fmul_rn(v.w * inv, offset + wv.w));
        rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w))));
      }
      yv[c] = y;
    }
  }
  const float row_max = row512_max(rmax, sh, parity);
  const float dg = q8_scale_of(row_max);
  if (tid == 0) row_scale[r] = dg;
  const float rcp_d = (dg > 0.f && dg <= 3.402823466e38f) ? __frcp_rn(dg) : 0.f;
  if (in) {
    const size_t row_at = size_t(r) * size_t(C * H);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (c < C) {
        const float4 y = yv[c];
        bool ok = rcp_d > 0.f;
        int q0 = q8_of_rcp(y.x, rcp_d, ok), q1 = q8_of_rcp(y.y, rcp_d, ok);
        int q2 = q8_of_rcp(y.z, rcp_d, ok), q3 = q8_of_rcp(y.w, rcp_d, ok);
        if (!ok) {
          q0 = q8_of(y.x, dg), q1 = q8_of(y.y, dg);
          q2 = q8_of(y.z, dg), q3 = q8_of(y.w, dg);
        }
        const uint32_t q = uint32_t(uint8_t(int8_t(q0))) | (uint32_t(uint8_t(int8_t(q1))) << 8) |
                           (uint32_t(uint8_t(int8_t(q2))) << 16) | (uint32_t(uint8_t(int8_t(q3))) << 24);
        *reinterpret_cast<uint32_t*>(q8_out + row_at + size_t(c) * H + 4 * tid) = q;
      }
    }
  }
}

// hc_rows' EXPAND and SCATTER on bf16 streams (k_hc_rows' arithmetic, each sum rounded once where it is stored), four
// consecutive values a thread.
__global__ void k_hc_rows16(int phase, const float* x, bf16* wide, const float* inject, int streams, int hidden,
                             float* wide_copy) {
  pdl_trigger();
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y, H4 = hidden >> 2;
  if (i4 >= H4) return;
  const float4 xv = reinterpret_cast<const float4*>(x + size_t(r) * hidden)[i4];
  for (int c = 0; c < streams; ++c) {
    const size_t stream = size_t(r) * streams + c, j = stream * hidden;
    uint2* w4 = reinterpret_cast<uint2*>(wide + j);
    if (phase == FLYX_HC_EXPAND) {
      w4[i4] = float4_to_bf16x4(xv);
    } else {
      const float s = 2.f / (1.f + expf(-inject[stream] / streams));
      const uint2 packed = float4_to_bf16x4(hc_scatter4(bf16x4_to_float4(w4[i4]), s, xv));
      w4[i4] = packed;
      if (wide_copy) reinterpret_cast<float4*>(wide_copy + j)[i4] = bf16x4_to_float4(packed);
    }
  }
}

// k_tap_hc_mean (draft.cu) on bf16 streams.
__global__ void k_tap_hc_mean16(const bf16* x, int H, int streams, float* feats, int ld, int slot) {
  pdl_trigger();
  const bf16* row = x + size_t(blockIdx.x) * size_t(streams) * H;
  float* dst = feats + size_t(blockIdx.x) * ld + size_t(slot) * H;
  const float inv = 1.f / float(streams);
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    float s = 0.f;
    for (int c = 0; c < streams; ++c) s += __bfloat162float(row[size_t(c) * H + i]);
    dst[i] = s * inv;
  }
}

// A pass's rows (hc_row_kernel_takes: hidden a multiple of 32 up to 4096) on float32 streams, or bf16 ones (WIDE16).
template <bool WIDE16, bool MOE, bool NORM>
void launch_hc_row(const HcRowArgs& a, int rows, const Launch& L) {
  const auto run = [&](auto kernel) { launch_dependent(kernel, dim3(rows), dim3(512), L, a); };
  if constexpr (WIDE16) {
    need_fours("a pass's rows on bf16 streams", a.hidden,
               {a.x_scat, a.wide_copy, a.w, a.moe.expert, a.moe.input, a.moe.router, a.o.also}, {a.wide, a.moe.down16});
    if (a.o.q8 && (a.o.q8_sums || a.o.q8_k != a.streams * a.hidden || !norm_aligned(a.o.q8, 4)))
      throw std::logic_error("flyx-cuda: a pass's 8-bit rows off the prefill layout");
    if (a.hidden <= 2048) run(k_hc_row16<MOE, NORM, 1>);
    else run(k_hc_row16<MOE, NORM, 2>);
  } else {
    if (a.hidden <= 2048) run(k_hc_row<MOE, NORM, 4>);
    else run(k_hc_row<MOE, NORM, 8>);
  }
}
// The scatter (x_scat non-null) and norm of a pass's rows on float32 streams (wide) or bf16 ones (wide16).
template <class WT>
void launch_hc_row_norm(const float* x_scat, const float* inject, WT* wide, float* wide_copy, const float* w,
                        float offset, float eps, const Out& o, float* inv_rms_out, int rows, int streams, int hidden,
                        const Launch& L) {
  HcRowArgs a{};
  a.x_scat = x_scat;
  a.inject = inject;
  a.wide = wide;
  a.wide_copy = wide_copy;
  a.w = w;
  a.offset = offset;
  a.eps = eps;
  a.o = o;
  a.inv_rms_out = inv_rms_out;
  a.streams = streams;
  a.hidden = hidden;
  launch_hc_row<std::is_same_v<WT, bf16>, false, true>(a, rows, L);
}

}  // namespace

void hc_row_norm(const float* x_scat, const float* inject, float* wide, float* wide_copy, const float* w, float offset,
                 float eps, const Out& o, float* inv_rms_out, int rows, int streams, int hidden, const Launch& L) {
  launch_hc_row_norm(x_scat, inject, wide, wide_copy, w, offset, eps, o, inv_rms_out, rows, streams, hidden, L);
}

bool hc_row_kernel_takes(int rows, int streams, int hidden, const Launch& L) {
  return rows > FLYX_MAX_ROWS && !L.round_rows && streams >= 1 && streams <= kHcRowMaxStreams && hidden > 0 &&
         hidden % 32 == 0 && hidden <= kHcRowMaxHidden;
}

void hc_scatter_rmsnorm_bf16(const float* x_scat, const float* inject, bf16* wide16, const float* w, float offset,
                             float eps, float* hc_norm, int rows, int streams, int hidden, const Launch& L, bool stage,
                             bool q8, float* inv_rms_out, float* wide_copy) {
  if (!hc_row_kernel_takes(rows, streams, hidden, L) || !wide16)
    throw std::logic_error("hc_scatter_rmsnorm_bf16: bf16 streams outside a pass's row kernel");
  const Out o = hc_norm_out("hc_scatter_rmsnorm_bf16", L, rows, streams, hidden, stage, q8, hc_norm);
  launch_hc_row_norm(x_scat, inject, wide16, wide_copy, w, offset, eps, o, inv_rms_out, rows, streams, hidden, L);
}

bool hc_scatter_rmsnorm_bf16_row_i8_takes(const float* x_scat, const bf16* wide16, const float* w, int rows,
                                          int streams, int hidden, const Launch& L, const float* wide_copy) {
  auto mis = [](const void* p, uintptr_t m) { return (reinterpret_cast<uintptr_t>(p) & (m - 1)) != 0; };
  if (!hc_row_kernel_takes(rows, streams, hidden, L) || streams > 4 || hidden > 2048) return false;
  if (!wide16 || !w || !L.scratch || !L.scratch->q8 || !L.scratch->row_scale ||
      size_t(rows) * size_t(streams) * size_t(hidden) > L.scratch->dispatch_abuf_cap())
    return false;
  if (mis(wide16, 8) || mis(w, 16) || mis(L.scratch->q8, 16)) return false;
  if (x_scat && mis(x_scat, 16)) return false;
  if (wide_copy && mis(wide_copy, 16)) return false;
  return true;
}

void hc_scatter_rmsnorm_bf16_row_i8(const float* x_scat, const float* inject, bf16* wide16, const float* w,
                                    float offset, float eps, int rows, int streams, int hidden, const Launch& L,
                                    float* inv_rms_out, float* wide_copy) {
  if (!hc_scatter_rmsnorm_bf16_row_i8_takes(x_scat, wide16, w, rows, streams, hidden, L, wide_copy) ||
      (x_scat != nullptr && inject == nullptr))
    throw std::logic_error("hc_scatter_rmsnorm_bf16_row_i8: shapes, pointers or streams it does not take");
  launch_dependent(k_hc_row16_i8, dim3(rows), dim3(512), L, x_scat, inject, wide16, w, offset, eps, inv_rms_out,
                   wide_copy, streams, hidden, L.scratch->q8, L.scratch->row_scale);
}

namespace {
__global__ void k_hc_widen_bf16(const bf16* __restrict__ src, float* __restrict__ dst, size_t n) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __bfloat162float(src[i]);
}
}  // namespace

void hc_widen_bf16(const bf16* src, float* dst, size_t n, cudaStream_t st) {
  if (n == 0) return;
  const int blocks = int((n + 255) / 256);
  k_hc_widen_bf16<<<blocks, 256, 0, st>>>(src, dst, n);
}

bool hc_moe_scatter_takes(const HcMoeSum& moe, int rows, int streams, int hidden, const Launch& L) {
  const uintptr_t vec = reinterpret_cast<uintptr_t>(moe.input) | reinterpret_cast<uintptr_t>(moe.router);
  return hc_row_kernel_takes(rows, streams, hidden, L) && moe.down16 && moe.ew && moe.input && moe.router &&
         moe.expert && moe.top_k >= 1 && moe.top_k <= kMoeRouteMaxTopK && (hidden & 3) == 0 && (vec & 15u) == 0;
}

void hc_moe_scatter(const HcMoeSum& moe, const float* inject, float* wide, bf16* wide16, int rows, int streams,
                    int hidden, const Launch& L) {
  if (!hc_moe_scatter_takes(moe, rows, streams, hidden, L) || !inject || (wide != nullptr) == (wide16 != nullptr))
    throw std::logic_error("hc_moe_scatter: shapes, pointers or streams it does not take");
  HcRowArgs a{};
  a.inject = inject;
  a.moe = moe;
  a.streams = streams;
  a.hidden = hidden;
  if (wide16) {
    a.wide = wide16;
    launch_hc_row<true, true, false>(a, rows, L);
  } else {
    a.wide = wide;
    launch_hc_row<false, true, false>(a, rows, L);
  }
}

void hc_rows_bf16(int phase, const float* x, bf16* wide16, const float* inject, int rows, int streams, int hidden,
                  cudaStream_t st, float* wide_copy) {
  if (phase != FLYX_HC_EXPAND && phase != FLYX_HC_SCATTER)
    throw std::logic_error("hc_rows_bf16: MIX and COLLAPSE read no streams (hc_rows runs them)");
  if (rows <= 0) return;
  need_fours("hc_rows_bf16", hidden, {x, wide_copy}, {wide16});
  for (int at = 0; at < rows;) {
    const int count = std::min(rows - at, kMaxGridY);
    const size_t wide_at = size_t(at) * size_t(streams) * size_t(hidden);
    k_hc_rows16<<<dim3(ceil_div(hidden, 1024), count), 256, 0, st>>>(
        phase, x + size_t(at) * hidden, wide16 + wide_at, inject ? inject + size_t(at) * streams : nullptr, streams,
        hidden, wide_copy ? wide_copy + wide_at : nullptr);
    at += count;
  }
}

void tap_hc_mean_bf16(const bf16* wide16, int H, int streams, float* feats, int ld_feats, int slot, int rows,
                      cudaStream_t st) {
  if (rows <= 0) return;
  k_tap_hc_mean16<<<rows, 256, 0, st>>>(wide16, H, streams, feats, ld_feats, slot);
}

}  // namespace flyx::cuda
