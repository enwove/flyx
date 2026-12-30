// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/hc_prefill_fast.cuh"
#include "backends/cuda/kernels/launchers/hyper_connection.cuh"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/norm.cuh"

namespace flyx::cuda {
namespace {

constexpr int kMaxGridY = 65535;

template <bool FAST_MIX>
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
      sum += FAST_MIX ? hc_mix_term_fast(norm[j], gain[j]) : hc_mix_term(norm[j], gain[j]);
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
    k_hc_rmsnorm(const float* x, int ldx, const float* __restrict__ w, float offset, float eps, float* y, int ldy,
                 int hidden) {
  const int c = blockIdx.x, r = blockIdx.y;
  const float* xr = x + size_t(r) * ldx + size_t(c) * hidden;
  const float* wr = w + size_t(c) * hidden;
  float* yr = y + size_t(r) * ldy + size_t(c) * hidden;
  // Preload static norm weights while the previous kernel finishes (PDL overlap).
  float wv[kNormCache];
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = threadIdx.x + u * 512;
    if (i < hidden) wv[u] = wr[i];
  }
  pdl_wait();
  pdl_trigger();
  float xv[kNormCache];
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = threadIdx.x + u * 512;
    if (i < hidden) xv[u] = xr[i];
  }
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < kNormCache; ++u)
    if (threadIdx.x + u * 512 < hidden) ss = __fmaf_rn(xv[u], xv[u], ss);
  for (int i = threadIdx.x + kNormCache * 512; i < hidden; i += 512) {
    const float v = xr[i];
    ss = __fmaf_rn(v, v, ss);
  }
  const float inv = rsqrtf(block512_sum(ss) / hidden + eps);
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = threadIdx.x + u * 512;
    if (i < hidden) yr[i] = __fmul_rn(xv[u] * inv, offset + wv[u]);
  }
  for (int i = threadIdx.x + kNormCache * 512; i < hidden; i += 512) yr[i] = __fmul_rn(xr[i] * inv, offset + wr[i]);
}

// v = wide + s x, element by element (k_hc_row's `t += inj_scale * x`, k_hc_rows16's `wide + s * x`).
__device__ __forceinline__ float4 hc_scatter4(float4 v, float s, float4 x) {
  v.x += s * x.x;
  v.y += s * x.y;
  v.z += s * x.z;
  v.w += s * x.w;
  return v;
}

template <int Cache>
__global__ void __launch_bounds__(512, 2)
    k_hc_scatter_rmsnorm(const float* x_scat, const float* inject, float* wide, float* wide_copy,
                         const float* __restrict__ w, float offset, float eps, Out o, int streams, int hidden,
                         float* inv_rms_out) {
  const int c = blockIdx.x, r = blockIdx.y;
  const int W = streams * hidden;
  const size_t base = size_t(r) * W + size_t(c) * hidden;
  const float* wr = w + size_t(c) * hidden;

  // Preload static norm weights while the previous kernel finishes (PDL overlap).
  float wv[Cache];
#pragma unroll
  for (int u = 0; u < Cache; ++u) {
    const int i = threadIdx.x + u * 512;
    if (i < hidden) wv[u] = wr[i];
  }
  pdl_wait();
  pdl_trigger();

  // The row's reads all in flight at once, then its stores: the compiler cannot tell wide, wide_copy and x_scat apart,
  // and would otherwise hold each element's reads behind the stores of the element before.
  const float* xr = x_scat ? (x_scat + size_t(r) * hidden) : nullptr;
  const float inj = xr ? inject[size_t(r) * streams + c] : 0.f;
  float xv[Cache], sv[Cache];
#pragma unroll
  for (int u = 0; u < Cache; ++u) {
    const int i = threadIdx.x + u * 512;
    xv[u] = i < hidden ? wide[base + i] : 0.f;
    sv[u] = xr && i < hidden ? xr[i] : 0.f;
  }
  const float inj_scale = xr ? (2.f / (1.f + expf(-inj / streams))) : 0.f;
  if (xr) {
#pragma unroll
    for (int u = 0; u < Cache; ++u) {
      const int i = threadIdx.x + u * 512;
      if (i < hidden) {
        float v = xv[u];
        v += inj_scale * sv[u];
        wide[base + i] = v;
        if (wide_copy) wide_copy[base + i] = v;
        xv[u] = v;
      }
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < Cache; ++u)
    if (threadIdx.x + u * 512 < hidden) ss = __fmaf_rn(xv[u], xv[u], ss);
  if constexpr (Cache >= kNormCache) {
    for (int i = threadIdx.x + Cache * 512; i < hidden; i += 512) {
      float v = wide[base + i];
      if (xr) {
        v += inj_scale * xr[i];
        wide[base + i] = v;
        if (wide_copy) wide_copy[base + i] = v;
      }
      ss = __fmaf_rn(v, v, ss);
    }
  }
  const float inv = rsqrtf(block512_sum(ss) / hidden + eps);
  if (inv_rms_out && threadIdx.x == 0) inv_rms_out[size_t(r) * streams + c] = inv;
  if (o.q8) {
    // put_q8's groups side by side (put_q8_groups): element threadIdx.x + 512 u is in group grp0 + 16 u.
    float yv[Cache];
    bool in[Cache];
#pragma unroll
    for (int u = 0; u < Cache; ++u) {
      const int i = threadIdx.x + u * 512;
      in[u] = i < hidden;
      yv[u] = in[u] ? __fmul_rn(xv[u] * inv, offset + wv[u]) : 0.f;
    }
    put_q8_groups<false, Cache, true>(o, r, (c * hidden + int(threadIdx.x)) >> 5, 16, yv, in);
    if constexpr (Cache >= kNormCache) {
      for (int i = threadIdx.x + Cache * 512; i < hidden; i += 512)
        put_q8<false, true>(o, r, (c * hidden + i) >> 5, __fmul_rn(wide[base + i] * inv, offset + wr[i]));
    }
    return;
  }
#pragma unroll
  for (int u = 0; u < Cache; ++u) {
    const int i = threadIdx.x + u * 512;
    if (i < hidden) put<true>(o, base + i, base + i, __fmul_rn(xv[u] * inv, offset + wv[u]));
  }
  if constexpr (Cache >= kNormCache) {
    for (int i = threadIdx.x + Cache * 512; i < hidden; i += 512)
      put<true>(o, base + i, base + i, __fmul_rn(wide[base + i] * inv, offset + wr[i]));
  }
}

// 128-thread float4 form of k_hc_scatter_rmsnorm: thread tid owns elements 4*tid + 512*u + {0,1,2,3} (exact
// virtual lanes 4*tid + {0,1,2,3} of the 512-thread scalar kernel), reducing via block512_sum_from128 and staging
// via store_norm_vec4<STAGE> (4x fewer memory transactions, 4-warp barrier, 0-ULP bit-identical).
// Cache = 4 (hidden <= 2048), 5 (hidden <= 2560), or 8 (hidden > 2560, streaming tail past 4096).
// PDL Rule 5: only static norm weights w carry __restrict__; producer-written buffers (x_scat, inject, wide) are
// plain pointers read strictly after pdl_wait().
template <NormStage STAGE, int Cache>
__global__ void __launch_bounds__(128, 2)
    k_hc_scatter_rmsnorm_vec4(const float* x_scat, const float* inject, float* wide, float* wide_copy,
                              const float* __restrict__ w, float offset, float eps, Out o, int streams, int hidden,
                              float* inv_rms_out) {
  const int tid = int(threadIdx.x);
  const int c = int(blockIdx.x), r = int(blockIdx.y);
  const int W = streams * hidden;
  const size_t base = size_t(r) * W + size_t(c) * hidden;
  const float* wr = w + size_t(c) * hidden;
  const int base_off = 4 * tid;

  // Preload static norm weights and fold offset + w while the previous kernel finishes (PDL overlap).
  float4 wg[Cache];
#pragma unroll
  for (int u = 0; u < Cache; ++u) {
    const int i = base_off + u * 512;
    if (i < hidden) {
      const float4 wf = *reinterpret_cast<const float4*>(wr + i);
      wg[u] = make_float4(__fadd_rn(offset, wf.x), __fadd_rn(offset, wf.y), __fadd_rn(offset, wf.z),
                          __fadd_rn(offset, wf.w));
    }
  }
  pdl_wait();
  pdl_trigger();

  // Issue all cached row reads in flight before any scatter stores (the compiler cannot prove wide, wide_copy and
  // x_scat do not alias).
  const float* xr = x_scat ? (x_scat + size_t(r) * hidden) : nullptr;
  const float inj = xr ? inject[size_t(r) * streams + c] : 0.f;
  const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 xv[Cache], sv[Cache];
#pragma unroll
  for (int u = 0; u < Cache; ++u) {
    const int i = base_off + u * 512;
    const bool in = i < hidden;
    xv[u] = in ? *reinterpret_cast<const float4*>(wide + base + i) : zero;
    sv[u] = (xr && in) ? *reinterpret_cast<const float4*>(xr + i) : zero;
  }
  const float inj_scale = xr ? (2.f / (1.f + expf(-inj / streams))) : 0.f;
  if (xr) {
#pragma unroll
    for (int u = 0; u < Cache; ++u) {
      const int i = base_off + u * 512;
      if (i < hidden) {
        const float4 v = hc_scatter4(xv[u], inj_scale, sv[u]);
        *reinterpret_cast<float4*>(wide + base + i) = v;
        if (wide_copy) *reinterpret_cast<float4*>(wide_copy + base + i) = v;
        xv[u] = v;
      }
    }
  }
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
  for (int u = 0; u < Cache; ++u) {
    if (base_off + u * 512 < hidden) {
      const float4 v = xv[u];
      s0 = __fmaf_rn(v.x, v.x, s0);
      s1 = __fmaf_rn(v.y, v.y, s1);
      s2 = __fmaf_rn(v.z, v.z, s2);
      s3 = __fmaf_rn(v.w, v.w, s3);
    }
  }
  if constexpr (Cache >= 8) {
    for (int i = base_off + Cache * 512; i < hidden; i += 512) {
      float4 v = *reinterpret_cast<const float4*>(wide + base + i);
      if (xr) {
        v = hc_scatter4(v, inj_scale, *reinterpret_cast<const float4*>(xr + i));
        *reinterpret_cast<float4*>(wide + base + i) = v;
        if (wide_copy) *reinterpret_cast<float4*>(wide_copy + base + i) = v;
      }
      s0 = __fmaf_rn(v.x, v.x, s0);
      s1 = __fmaf_rn(v.y, v.y, s1);
      s2 = __fmaf_rn(v.z, v.z, s2);
      s3 = __fmaf_rn(v.w, v.w, s3);
    }
  }
  __shared__ float sh[16];
  const float inv = rsqrtf(block512_sum_from128(s0, s1, s2, s3, sh) / hidden + eps);
  if (inv_rms_out && tid == 0) inv_rms_out[size_t(r) * streams + c] = inv;
  const int col_base = c * hidden;
#pragma unroll
  for (int u = 0; u < Cache; ++u) {
    if (u * 512 < hidden) {
      const int i = base_off + u * 512;
      const bool active = i < hidden;
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
      if (active) {
        a0 = rms_value_gain(xv[u].x, inv, wg[u].x);
        a1 = rms_value_gain(xv[u].y, inv, wg[u].y);
        a2 = rms_value_gain(xv[u].z, inv, wg[u].z);
        a3 = rms_value_gain(xv[u].w, inv, wg[u].w);
      }
      store_norm_vec4<STAGE>(o, r, W, W, col_base + i, a0, a1, a2, a3, active);
    }
  }
  if constexpr (Cache >= 8) {
    for (int stride = Cache * 512; stride < hidden; stride += 512) {
      const int i = stride + base_off;
      const bool active = i < hidden;
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
      if (active) {
        const float4 v = *reinterpret_cast<const float4*>(wide + base + i);
        const float4 wf = *reinterpret_cast<const float4*>(wr + i);
        a0 = rms_value<true>(v.x, inv, offset, wf.x);
        a1 = rms_value<true>(v.y, inv, offset, wf.y);
        a2 = rms_value<true>(v.z, inv, offset, wf.z);
        a3 = rms_value<true>(v.w, inv, offset, wf.w);
      }
      store_norm_vec4<STAGE>(o, r, W, W, col_base + i, a0, a1, a2, a3, active);
    }
  }
}

// Fused MoE routed weighted sum + scalar-gated shared expert add + HC scatter (safe in-place when x == moe_input):
// computes x[r] = sum_k ew[r, k] * down_buf[r, k] + sigmoid(dot(moe_input[r], shared_router)) * shared_expert[r],
// writes x[r], and scatters into all C streams of wide (and optional wide_copy), bit-identical to
// k_moe_weighted_sum_shared_vec4<false> followed by k_hc_rows(FLYX_HC_SCATTER).
__global__ void __launch_bounds__(512)
    k_hc_moe_scatter(const float* down_buf, const float* ew, int top_k, int H4, float* x, const float* moe_input,
                     const float* __restrict__ shared_router, const float* shared_expert, const float* inject,
                     float* wide, float* wide_copy, int streams) {
  pdl_trigger();
  const int tid = threadIdx.x;
  const int r = int(blockIdx.x);
  const float4* r4 = reinterpret_cast<const float4*>(shared_router);
  const float4 r0 = tid < H4 ? r4[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
  pdl_wait();

  __shared__ float s_w[kMoeRouteMaxTopK];
  if (tid < top_k) s_w[tid] = ew[size_t(r) * top_k + tid];

  const size_t row4 = size_t(r) * H4;
  const float4* in4 = reinterpret_cast<const float4*>(moe_input) + row4;
  float dot = 0.f;
  for (int i4 = tid; i4 < H4; i4 += 512) {
    const float4 iv = in4[i4];
    const float4 rv = i4 == tid ? r0 : r4[i4];
    dot = __fmaf_rn(iv.x, rv.x, dot);
    dot = __fmaf_rn(iv.y, rv.y, dot);
    dot = __fmaf_rn(iv.z, rv.z, dot);
    dot = __fmaf_rn(iv.w, rv.w, dot);
  }
  // block512_sum synchronizes the CTA, making s_w visible to all threads before weighted accumulation.
  const float gate = 1.f / (1.f + expf(-block512_sum(dot)));
  const size_t db_row4 = size_t(r) * top_k * H4;
  const float4* exp4 = reinterpret_cast<const float4*>(shared_expert) + row4;
  float4* dst4 = reinterpret_cast<float4*>(x) + row4;
  const size_t w_row4 = size_t(r) * streams * H4;
  for (int i4 = tid; i4 < H4; i4 += 512) {
    float4 total = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < top_k; ++k) {
      const float wk = s_w[k];
      const float4 v = reinterpret_cast<const float4*>(down_buf)[db_row4 + size_t(k) * H4 + i4];
      total.x = __fmaf_rn(wk, v.x, total.x);
      total.y = __fmaf_rn(wk, v.y, total.y);
      total.z = __fmaf_rn(wk, v.z, total.z);
      total.w = __fmaf_rn(wk, v.w, total.w);
    }
    const float4 ev = exp4[i4];
    const float4 xv = make_float4(__fmaf_rn(gate, ev.x, total.x), __fmaf_rn(gate, ev.y, total.y),
                                  __fmaf_rn(gate, ev.z, total.z), __fmaf_rn(gate, ev.w, total.w));
    dst4[i4] = xv;
    for (int c = 0; c < streams; ++c) {
      const float inj_scale = 2.f / (1.f + expf(-inject[size_t(r) * streams + c] / streams));
      const size_t j4 = w_row4 + size_t(c) * H4 + i4;
      const float4 wv = reinterpret_cast<const float4*>(wide)[j4];
      const float4 nv = make_float4(wv.x + inj_scale * xv.x, wv.y + inj_scale * xv.y, wv.z + inj_scale * xv.z,
                                    wv.w + inj_scale * xv.w);
      reinterpret_cast<float4*>(wide)[j4] = nv;
      if (wide_copy) reinterpret_cast<float4*>(wide_copy)[j4] = nv;
    }
  }
}

// Fused MoE routed weighted sum + scalar-gated shared expert add + HC scatter + per-stream RMSNorm (optional Q8
// staging) for hidden <= 2048 (H4 <= 512): each (stream, row) CTA computes x[r] in shared s_x[2048] (never writing
// rv.b.x), scatters into wide[r, c], and normalizes/stages in exact k_moe_weighted_sum_shared_vec4<false> +
// k_hc_scatter_rmsnorm<4> FMA order (0-ULP bit-identical, strictly R-independent).
// AHEAD (hc_moe_scatter_rmsnorm's inputs_ahead: nothing this launch follows still writes them once it can start):
// the row's reads the experts do not write (the routing's weights, the gate's input, the inject and this stream's
// slice of wide) and the shared expert's gate before pdl_wait, beside the routed experts' down projection.  The same
// operations in the same order either way.
template <bool AHEAD>
__global__ void __launch_bounds__(512, 2)
    k_hc_moe_scatter_rmsnorm(const float* down_buf, const float* ew, int top_k, const float* moe_input,
                             const float* __restrict__ shared_router, const float* shared_expert, const float* inject,
                             float* wide, float* wide_copy, const float* __restrict__ w, float offset, float eps, Out o,
                             int streams, int hidden, float* inv_rms_out) {
  const int tid = threadIdx.x;
  const int c = blockIdx.x, r = blockIdx.y;
  const int H4 = hidden >> 2;
  const int W = streams * hidden;
  const size_t base = size_t(r) * W + size_t(c) * hidden;
  const float* wr = w + size_t(c) * hidden;
  const float4* r4 = reinterpret_cast<const float4*>(shared_router);

  // Preload static norm and shared-router weights while the preceding MoE/shared kernels complete (PDL overlap).
  float wv[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int i = tid + u * 512;
    if (i < hidden) wv[u] = wr[i];
  }
  const float4 r0 = tid < H4 ? r4[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
  if constexpr (!AHEAD) {
    pdl_wait();
    pdl_trigger();
  }

  __shared__ float s_w[kMoeRouteMaxTopK];
  __shared__ float s_x[2048];
  if (tid < top_k) s_w[tid] = ew[size_t(r) * top_k + tid];

  // Every read of the row in flight before the first barrier (a read after it would wait for it): the gate's input,
  // the first kAhead experts' rows, the shared expert's, the inject and this stream's slice of wide (AHEAD: the
  // experts' and the shared expert's rows after the gate, once pdl_wait returns).
  constexpr int kAhead = 8;
  const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
  const size_t row4 = size_t(r) * H4;
  const size_t db_at = size_t(r) * top_k * H4 + tid;
  const float4* down4 = reinterpret_cast<const float4*>(down_buf);
  float4 iv = zero, ev = zero, dv[kAhead];
#pragma unroll
  for (int k = 0; k < kAhead; ++k) dv[k] = zero;
  const auto experts_rows = [&] {
    if (tid < H4) {
      ev = reinterpret_cast<const float4*>(shared_expert)[row4 + tid];
#pragma unroll
      for (int k = 0; k < kAhead; ++k)
        if (k < top_k) dv[k] = down4[db_at + size_t(k) * H4];
    }
  };
  if (tid < H4) iv = reinterpret_cast<const float4*>(moe_input)[row4 + tid];
  if constexpr (!AHEAD) experts_rows();
  const float inj = inject[size_t(r) * streams + c];
  float xv[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int i = tid + u * 512;
    xv[u] = i < hidden ? wide[base + i] : 0.f;
  }

  float dot = 0.f;
  if (tid < H4) {
    dot = __fmaf_rn(iv.x, r0.x, dot);
    dot = __fmaf_rn(iv.y, r0.y, dot);
    dot = __fmaf_rn(iv.z, r0.z, dot);
    dot = __fmaf_rn(iv.w, r0.w, dot);
  }
  // block512_sum synchronizes the CTA, making s_w visible to all threads before weighted accumulation.
  const float gate = 1.f / (1.f + expf(-block512_sum(dot)));
  if constexpr (AHEAD) {
    pdl_wait();
    pdl_trigger();
    experts_rows();
  }
  if (tid < H4) {
    float4 total = zero;
    const auto add = [&](float wk, float4 v) {
      total.x = __fmaf_rn(wk, v.x, total.x);
      total.y = __fmaf_rn(wk, v.y, total.y);
      total.z = __fmaf_rn(wk, v.z, total.z);
      total.w = __fmaf_rn(wk, v.w, total.w);
    };
#pragma unroll
    for (int k = 0; k < kAhead; ++k)
      if (k < top_k) add(s_w[k], dv[k]);
    for (int k = kAhead; k < top_k; ++k) add(s_w[k], down4[db_at + size_t(k) * H4]);
    reinterpret_cast<float4*>(s_x)[tid] = make_float4(
        __fmaf_rn(gate, ev.x, total.x), __fmaf_rn(gate, ev.y, total.y), __fmaf_rn(gate, ev.z, total.z),
        __fmaf_rn(gate, ev.w, total.w));
  }
  __syncthreads();

  const float inj_scale = 2.f / (1.f + expf(-inj / streams));
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int i = tid + u * 512;
    if (i < hidden) {
      float v = xv[u];
      v += inj_scale * s_x[i];
      wide[base + i] = v;
      if (wide_copy) wide_copy[base + i] = v;
      xv[u] = v;
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < 4; ++u)
    if (tid + u * 512 < hidden) ss = __fmaf_rn(xv[u], xv[u], ss);
  const float inv = rsqrtf(block512_sum(ss) / hidden + eps);
  if (inv_rms_out && tid == 0) inv_rms_out[size_t(r) * streams + c] = inv;
  if (o.q8) {
    // put_q8's groups side by side (put_q8_groups): element tid + 512 u is in group grp0 + 16 u.
    float yv[4];
    bool in[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * 512;
      in[u] = i < hidden;
      yv[u] = in[u] ? __fmul_rn(xv[u] * inv, offset + wv[u]) : 0.f;
    }
    put_q8_groups<false, 4, true>(o, r, (c * hidden + tid) >> 5, 16, yv, in);
    return;
  }
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int i = tid + u * 512;
    if (i < hidden) put<true>(o, base + i, base + i, __fmul_rn(xv[u] * inv, offset + wv[u]));
  }
}

// 128-thread float4 form of k_hc_moe_scatter_rmsnorm (hidden <= 2048, H4 <= 512, 4 warps, ZERO s_x[2048] SMEM):
// thread tid (warp w = tid >> 5, lane l = tid & 31) owns the 4 float4 stripes i4 = tid + 128*u (u = 0..3), which are:
// - virtual dot lanes i4 = 32*(4*u + w) + l of k_moe_weighted_sum_shared_vec4 / k_hc_moe_scatter_rmsnorm, so
//   warp_sum on each stripe u writes sh_dot[4*u + w] identically to 512-thread block512_sum (100% coalesced, 0-ULP);
// - elements 4*tid + 512*u + {0,1,2,3} of both the MoE sum and the scatter/RMSNorm, keeping x_moe in registers
//   (zero s_x[2048] SMEM, zero transpose barrier), reducing RMS via block512_sum_from128 and staging via
//   store_norm_vec4<STAGE> (0-ULP bit-identical, strictly R-independent).
// PDL Rule 5: only static weights (shared_router, w) carry __restrict__; all producer-written buffers (down_buf, ew,
// moe_input, shared_expert, inject, wide) are plain pointers, and AHEAD reads only the exact subset
// k_hc_moe_scatter_rmsnorm<true> reads before pdl_wait() (ew, moe_input, inject, wide).
template <bool AHEAD, NormStage STAGE>
__global__ void __launch_bounds__(128, 2)
    k_hc_moe_scatter_rmsnorm_vec4(const float* down_buf, const float* ew, int top_k, const float* moe_input,
                                  const float* __restrict__ shared_router, const float* shared_expert,
                                  const float* inject, float* wide, float* wide_copy, const float* __restrict__ w,
                                  float offset, float eps, Out o, int streams, int hidden, float* inv_rms_out) {
  static_assert(kMoeRouteMaxTopK <= 128, "128-thread CTA loads all top_k weights in one step");
  const int tid = int(threadIdx.x);
  const int lane = tid & 31, warp = tid >> 5;
  const int c = int(blockIdx.x), r = int(blockIdx.y);
  const int H4 = hidden >> 2;
  const int W = streams * hidden;
  const size_t base = size_t(r) * W + size_t(c) * hidden;
  const float* wr = w + size_t(c) * hidden;
  const float4* r4 = reinterpret_cast<const float4*>(shared_router);
  const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
  const int base_off = 4 * tid;

  // Preload static norm weights (folded with offset) and shared-router weights before pdl_wait (PDL overlap).
  float4 wg[4], rv[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int i4 = tid + u * 128;
    if (i4 < H4) {
      const float4 wf = *reinterpret_cast<const float4*>(wr + 4 * i4);
      wg[u] = make_float4(__fadd_rn(offset, wf.x), __fadd_rn(offset, wf.y), __fadd_rn(offset, wf.z),
                          __fadd_rn(offset, wf.w));
      rv[u] = r4[i4];
    } else {
      rv[u] = zero;
    }
  }
  if constexpr (!AHEAD) {
    pdl_wait();
    pdl_trigger();
  }

  __shared__ float s_w[kMoeRouteMaxTopK];
  __shared__ float sh_dot[16];
  __shared__ float sh_rms[16];
  if (tid < top_k) s_w[tid] = ew[size_t(r) * top_k + tid];

  const size_t row4 = size_t(r) * H4;
  const size_t db_row4 = size_t(r) * top_k * H4;
  const float4* in4 = reinterpret_cast<const float4*>(moe_input) + row4;
  const float4* exp4 = reinterpret_cast<const float4*>(shared_expert) + row4;
  const float4* down4 = reinterpret_cast<const float4*>(down_buf) + db_row4;

  // Issue inputs in flight before the gate barrier: moe_input, inject, wide (and when !AHEAD, shared_expert too).
  float4 iv[4], xv[4], ev[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int i4 = tid + u * 128;
    const bool in = i4 < H4;
    iv[u] = in ? in4[i4] : zero;
    xv[u] = in ? *reinterpret_cast<const float4*>(wide + base + 4 * i4) : zero;
    if constexpr (!AHEAD) ev[u] = in ? exp4[i4] : zero;
  }
  const float inj = inject[size_t(r) * streams + c];
  const float inj_scale = 2.f / (1.f + expf(-inj / streams));

  // 0-ULP shared_router . moe_input reduction in exact 512-thread block512_sum order:
  // stripe u on physical warp `warp` is virtual warp `4 * u + warp` (lanes 0..31 match 1-to-1).
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    float d = 0.f;
    if (tid + u * 128 < H4) {
      d = __fmaf_rn(iv[u].x, rv[u].x, d);
      d = __fmaf_rn(iv[u].y, rv[u].y, d);
      d = __fmaf_rn(iv[u].z, rv[u].z, d);
      d = __fmaf_rn(iv[u].w, rv[u].w, d);
    }
    d = warp_sum(d);
    if (lane == 0) sh_dot[4 * u + warp] = d;
  }
  // Synchronizes both sh_dot and s_w before weighted expert accumulation.
  __syncthreads();
  const float gate = 1.f / (1.f + expf(-warp_sum(lane < 16 ? sh_dot[lane] : 0.f)));

  if constexpr (AHEAD) {
    pdl_wait();
    pdl_trigger();
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i4 = tid + u * 128;
      ev[u] = i4 < H4 ? exp4[i4] : zero;
    }
  }

  // Exact k = 0..top_k-1 FMA order per element across all 4 stripes (in registers; zero s_x[2048] SMEM).
  float4 total[4] = {zero, zero, zero, zero};
  int k = 0;
  for (; k + 1 < top_k; k += 2) {
    const float wk0 = s_w[k], wk1 = s_w[k + 1];
    const float4* dk0 = down4 + size_t(k) * H4;
    const float4* dk1 = down4 + size_t(k + 1) * H4;
    float4 d0[4], d1[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i4 = tid + u * 128;
      const bool in = i4 < H4;
      d0[u] = in ? dk0[i4] : zero;
      d1[u] = in ? dk1[i4] : zero;
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      total[u].x = __fmaf_rn(wk0, d0[u].x, total[u].x);
      total[u].y = __fmaf_rn(wk0, d0[u].y, total[u].y);
      total[u].z = __fmaf_rn(wk0, d0[u].z, total[u].z);
      total[u].w = __fmaf_rn(wk0, d0[u].w, total[u].w);
      total[u].x = __fmaf_rn(wk1, d1[u].x, total[u].x);
      total[u].y = __fmaf_rn(wk1, d1[u].y, total[u].y);
      total[u].z = __fmaf_rn(wk1, d1[u].z, total[u].z);
      total[u].w = __fmaf_rn(wk1, d1[u].w, total[u].w);
    }
  }
  if (k < top_k) {
    const float wk = s_w[k];
    const float4* dk = down4 + size_t(k) * H4;
    float4 d0[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i4 = tid + u * 128;
      d0[u] = i4 < H4 ? dk[i4] : zero;
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      total[u].x = __fmaf_rn(wk, d0[u].x, total[u].x);
      total[u].y = __fmaf_rn(wk, d0[u].y, total[u].y);
      total[u].z = __fmaf_rn(wk, d0[u].z, total[u].z);
      total[u].w = __fmaf_rn(wk, d0[u].w, total[u].w);
    }
  }

  // Add gated shared expert, scatter into wide (and optional wide_copy), and accumulate RMS sum-of-squares.
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int i = base_off + u * 512;
    if (i < hidden) {
      const float4 x_moe = make_float4(__fmaf_rn(gate, ev[u].x, total[u].x), __fmaf_rn(gate, ev[u].y, total[u].y),
                                       __fmaf_rn(gate, ev[u].z, total[u].z), __fmaf_rn(gate, ev[u].w, total[u].w));
      const float4 v = hc_scatter4(xv[u], inj_scale, x_moe);
      *reinterpret_cast<float4*>(wide + base + i) = v;
      if (wide_copy) *reinterpret_cast<float4*>(wide_copy + base + i) = v;
      xv[u] = v;
      s0 = __fmaf_rn(v.x, v.x, s0);
      s1 = __fmaf_rn(v.y, v.y, s1);
      s2 = __fmaf_rn(v.z, v.z, s2);
      s3 = __fmaf_rn(v.w, v.w, s3);
    }
  }
  const float inv = rsqrtf(block512_sum_from128(s0, s1, s2, s3, sh_rms) / hidden + eps);
  if (inv_rms_out && tid == 0) inv_rms_out[size_t(r) * streams + c] = inv;
  const int col_base = c * hidden;
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    if (u * 512 < hidden) {
      const int i = base_off + u * 512;
      const bool active = i < hidden;
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
      if (active) {
        a0 = rms_value_gain(xv[u].x, inv, wg[u].x);
        a1 = rms_value_gain(xv[u].y, inv, wg[u].y);
        a2 = rms_value_gain(xv[u].z, inv, wg[u].z);
        a3 = rms_value_gain(xv[u].w, inv, wg[u].w);
      }
      store_norm_vec4<STAGE>(o, r, W, W, col_base + i, a0, a1, a2, a3, active);
    }
  }
}

// 128-thread float4 form of k_hc_rmsnorm_spread (no-scatter decode path: 4x fewer LDGs, 4-warp barrier,
// block512_sum_from128 + store_norm_vec4<STAGE>, 0-ULP bit-identical).
// PDL Rule 5: only static norm weights w carry __restrict__; producer-written wide is read strictly after pdl_wait().
template <NormStage STAGE>
__global__ void __launch_bounds__(128, 2)
    k_hc_rmsnorm_spread_vec4(const float* wide, const float* __restrict__ w, float offset, float eps, Out o,
                             int streams, int hidden, float* inv_rms_out) {
  const int tid = int(threadIdx.x);
  const int c = int(blockIdx.x), seg = int(blockIdx.y), r = int(blockIdx.z);
  const int base_off = 4 * tid;
  const int i = seg * 512 + base_off;
  const int W = streams * hidden;
  const size_t base = size_t(r) * W + size_t(c) * hidden;
  const bool active = i < hidden;
  float4 wg = make_float4(0.f, 0.f, 0.f, 0.f);
  if (active) {
    const float4 wf = *reinterpret_cast<const float4*>(w + size_t(c) * hidden + i);
    wg = make_float4(__fadd_rn(offset, wf.x), __fadd_rn(offset, wf.y), __fadd_rn(offset, wf.z),
                     __fadd_rn(offset, wf.w));
  }
  pdl_wait();
  pdl_trigger();

  const float* xr = wide + base;
  constexpr int kSpreadCache = 8;
  float4 xv[kSpreadCache];
#pragma unroll
  for (int u = 0; u < kSpreadCache; ++u) {
    const int j = base_off + u * 512;
    if (j < hidden) xv[u] = *reinterpret_cast<const float4*>(xr + j);
  }
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  float4 xval = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int u = 0; u < kSpreadCache; ++u) {
    if (base_off + u * 512 < hidden) {
      const float4 v = xv[u];
      s0 = __fmaf_rn(v.x, v.x, s0);
      s1 = __fmaf_rn(v.y, v.y, s1);
      s2 = __fmaf_rn(v.z, v.z, s2);
      s3 = __fmaf_rn(v.w, v.w, s3);
      if (u == seg) xval = v;
    }
  }
  for (int j = base_off + kSpreadCache * 512; j < hidden; j += 512) {
    const float4 v = *reinterpret_cast<const float4*>(xr + j);
    s0 = __fmaf_rn(v.x, v.x, s0);
    s1 = __fmaf_rn(v.y, v.y, s1);
    s2 = __fmaf_rn(v.z, v.z, s2);
    s3 = __fmaf_rn(v.w, v.w, s3);
    if (j == i) xval = v;
  }
  __shared__ float sh[16];
  const float inv = rsqrtf(block512_sum_from128(s0, s1, s2, s3, sh) / hidden + eps);
  if (inv_rms_out && seg == 0 && tid == 0) inv_rms_out[size_t(r) * streams + c] = inv;
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  if (active) {
    a0 = rms_value_gain(xval.x, inv, wg.x);
    a1 = rms_value_gain(xval.y, inv, wg.y);
    a2 = rms_value_gain(xval.z, inv, wg.z);
    a3 = rms_value_gain(xval.w, inv, wg.w);
  }
  store_norm_vec4<STAGE>(o, r, W, W, c * hidden + i, a0, a1, a2, a3, active);
}

// Multi-CTA per-stream RMSNorm when no in-place scatter writes to `wide` (race-free, bit-identical to k_hc_rmsnorm).
__global__ void __launch_bounds__(512, 2)
    k_hc_rmsnorm_spread(const float* wide, const float* __restrict__ w, float offset, float eps, Out o, int streams,
                        int hidden, float* inv_rms_out) {
  const int c = blockIdx.x, seg = blockIdx.y, r = blockIdx.z;
  const int i = seg * 512 + threadIdx.x;
  const int W = streams * hidden;
  const size_t base = size_t(r) * W + size_t(c) * hidden;
  const float wval = i < hidden ? w[size_t(c) * hidden + i] : 0.f;
  pdl_wait();
  pdl_trigger();

  float ss = 0.f, xval = 0.f;
  for (int j = threadIdx.x; j < hidden; j += 512) {
    const float v = wide[base + j];
    if (j == i) xval = v;
    ss = __fmaf_rn(v, v, ss);
  }
  const float inv = rsqrtf(block512_sum(ss) / hidden + eps);
  if (inv_rms_out && seg == 0 && threadIdx.x == 0) inv_rms_out[size_t(r) * streams + c] = inv;
  if (o.q8) {
    // Launcher guarantees hidden % 32 == 0 when o.q8 is set, so every warp is wholly in-bounds or out-of-bounds.
    if (i < hidden) put_q8<false, true>(o, r, (c * hidden + i) >> 5, __fmul_rn(xval * inv, offset + wval));
    return;
  }
  if (i < hidden) put<true>(o, base + i, base + i, __fmul_rn(xval * inv, offset + wval));
}

// Sums v[q] (q < N, N a power of two) over each aligned group of 2 M lanes by the butterfly pairs of __shfl_xor at
// masks M, M / 2, ..., 1 (warp_sum's tree for M = 16), halving the values a lane carries at every mask while it carries
// more than one: lane l ends with the sum of q = hc_tree_index<N, M>(l) in v[0], which the lanes with
// hc_tree_owner<N, M>(l) hold alone.  Every pair sum is a + b of the same two partials whatever N is (float addition
// commutes), so q's bits are those of warp_sum over its own partials: a row's result never depends on how many rows
// or columns share the reduction (Gate 4).
template <int S, int N, int M>
__device__ __forceinline__ void hc_tree_sum(float (&v)[S], int lane) {
  if constexpr (M > 0) {
    if constexpr (N >= 2) {
      constexpr int H = N / 2;
      const bool upper = (lane & M) != 0;
#pragma unroll
      for (int k = 0; k < H; ++k) {
        const float send = upper ? v[k] : v[k + H];
        const float keep = upper ? v[k + H] : v[k];
        v[k] = keep + __shfl_xor_sync(0xffffffffu, send, M);
      }
      hc_tree_sum<S, H, M / 2>(v, lane);
    } else {
      v[0] += __shfl_xor_sync(0xffffffffu, v[0], M);
      hc_tree_sum<S, 1, M / 2>(v, lane);
    }
  }
}
template <int N, int M>
__device__ __forceinline__ int hc_tree_index(int lane) {
  int q = 0, n = N;
#pragma unroll
  for (int m = M; m > 0; m >>= 1)
    if (n >= 2) {
      n >>= 1;
      if (lane & m) q += n;
    }
  return q;
}
template <int N, int M>
__device__ __forceinline__ bool hc_tree_owner(int lane) {
  return (lane & (2 * M / N - 1)) == 0;
}

// Fused HC Q8_0 down projection + silu(v / streams) + optional inject projection (stacked Q8_0, separate Q8_0,
// or separate BF16 reading hc_norm).  A 256-thread (8-warp) CTA computes NC output columns for up to RB rows: blocks
// [0, act_ctas) the down projection's columns, the rest the inject columns (NC per block in Q8_0, one in BF16).  Thread
// (g0, h) = (tid / 2, tid % 2) takes half h of the groups g0, g0 + 128, ... of each column in that order; each 16-byte
// load of a row's staged Q8 inputs feeds all NC columns (an NC-th of the L2 reads of one column per block), and every
// weight of a thread's first two groups is in flight before pdl_wait.  A column's sum per row: the thread's sequential
// partial, warp_sum's tree over the warp (hc_tree_sum), then ((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7)) over
// the warps: the same for every RB and NC (strictly R-independent, Gate 4).
template <int RB, int NC>
__global__ void __launch_bounds__(256, 2)
    k_hc_down_silu_q8(const int8_t* q8_a, const float* q8_d, const float* hc_norm,
                      const uint8_t* __restrict__ down_data, const uint16_t* __restrict__ down_scales,
                      const uint8_t* __restrict__ inj_data, const uint16_t* __restrict__ inj_scales,
                      const bf16* __restrict__ inj_bf16, float* __restrict__ act_out, float* __restrict__ inj_out,
                      int rows, int streams, int W, int rank, int act_ctas) {
  static_assert((NC * RB & (NC * RB - 1)) == 0 && NC * RB <= 32, "NC * RB: a power of two up to 32");
  constexpr int NV = NC * RB;
  const int r0 = int(blockIdx.y) * RB;
  const int nb = min(RB, rows - r0);
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const bool inj_cta = int(blockIdx.x) >= act_ctas;
  const bool use_bf16_inj = inj_cta && inj_bf16 != nullptr;
  // first: the block's first column among the down projection's (or the inject's) columns; ncols of them are real.
  const int first = inj_cta ? (int(blockIdx.x) - act_ctas) * (use_bf16_inj ? 1 : NC) : int(blockIdx.x) * NC;
  const int ncols = use_bf16_inj ? 1 : min(NC, (inj_cta ? streams : rank) - first);

  float acc[NV];
#pragma unroll
  for (int v = 0; v < NV; ++v) acc[v] = 0.f;

  if (use_bf16_inj) {
    const int n8 = W >> 3;
    const uint4* w16 = reinterpret_cast<const uint4*>(inj_bf16 + size_t(first) * W);
    uint4 w_cur = tid < n8 ? w16[tid] : make_uint4(0u, 0u, 0u, 0u);
    pdl_wait();
    pdl_trigger();
    for (int k8 = tid; k8 < n8; k8 += 256) {
      const int k8_next = k8 + 256;
      const uint4 w_next = k8_next < n8 ? w16[k8_next] : make_uint4(0u, 0u, 0u, 0u);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_cur.w));
#pragma unroll
      for (int b = 0; b < RB; ++b) {
        if (b < nb) {
          const float4* xr4 = reinterpret_cast<const float4*>(hc_norm + size_t(r0 + b) * W);
          const float4 x0 = xr4[2 * k8];
          const float4 x1 = xr4[2 * k8 + 1];
          float a = acc[b];
          a = __fmaf_rn(x0.x, f0.x, a);
          a = __fmaf_rn(x0.y, f0.y, a);
          a = __fmaf_rn(x0.z, f1.x, a);
          a = __fmaf_rn(x0.w, f1.y, a);
          a = __fmaf_rn(x1.x, f2.x, a);
          a = __fmaf_rn(x1.y, f2.y, a);
          a = __fmaf_rn(x1.z, f3.x, a);
          a = __fmaf_rn(x1.w, f3.y, a);
          acc[b] = a;  // column 0's row b: acc[0 * RB + b]
        }
      }
      w_cur = w_next;
    }
  } else {
    const int nblk = W >> 5;
    const uint4* w16[NC];
    const uint16_t* wsc[NC];
#pragma unroll
    for (int n = 0; n < NC; ++n) {
      // Columns past the block's last real one read its weights again (L1 hits): their sums are never stored.
      const size_t row = size_t(first + min(n, ncols - 1));
      const bool sep = inj_cta && inj_data != nullptr;
      const size_t w_row = inj_cta && !sep ? size_t(rank) + row : row;
      w16[n] = reinterpret_cast<const uint4*>((sep ? inj_data : down_data) + w_row * W);
      wsc[n] = (sep ? inj_scales : down_scales) + w_row * nblk;
    }
    const int g0 = tid >> 1, h = tid & 1;
    uint4 wa[NC], wb[NC];
    float sa[NC], sb[NC];
    auto load = [&](uint4 (&w)[NC], float (&s)[NC], int g) {
#pragma unroll
      for (int n = 0; n < NC; ++n) {
        w[n] = g < nblk ? w16[n][2 * g + h] : make_uint4(0u, 0u, 0u, 0u);
        s[n] = g < nblk ? __half2float(__ushort_as_half(wsc[n][g])) : 0.f;
      }
    };
    load(wa, sa, g0);
    load(wb, sb, g0 + 128);
    pdl_wait();
    pdl_trigger();
    for (int g = g0; g < nblk; g += 256) {
      const int g1 = g + 128;
      const bool has1 = g1 < nblk;
      const int offa = round_q8_at(g, nblk, h), offb = has1 ? round_q8_at(g1, nblk, h) : 0;
      // The staged rows four at a time, each four's reads all in flight before their products (rows one after another
      // would wait for each row's reads in turn).
      constexpr int kRowsAhead = RB < 4 ? RB : 4;
#pragma unroll
      for (int rb0 = 0; rb0 < RB; rb0 += kRowsAhead) {
        uint4 xa[kRowsAhead], xb[kRowsAhead];
        float da[kRowsAhead], db[kRowsAhead];
#pragma unroll
        for (int j = 0; j < kRowsAhead; ++j) {
          const int rb = rb0 + j;
          xa[j] = xb[j] = make_uint4(0u, 0u, 0u, 0u);
          da[j] = db[j] = 0.f;
          if (rb < nb) {
            const int8_t* xr = q8_a + size_t(r0 + rb) * W;
            const float* dr = q8_d + size_t(r0 + rb) * nblk;
            xa[j] = *reinterpret_cast<const uint4*>(xr + offa);
            da[j] = dr[g];
            if (has1) {
              xb[j] = *reinterpret_cast<const uint4*>(xr + offb);
              db[j] = dr[g1];
            }
          }
        }
#pragma unroll
        for (int j = 0; j < kRowsAhead; ++j) {
          const int rb = rb0 + j;
          if (rb < nb) {
#pragma unroll
            for (int n = 0; n < NC; ++n) {
              int dp = 0;
              dp = __dp4a(int(wa[n].x), int(xa[j].x), dp);
              dp = __dp4a(int(wa[n].y), int(xa[j].y), dp);
              dp = __dp4a(int(wa[n].z), int(xa[j].z), dp);
              dp = __dp4a(int(wa[n].w), int(xa[j].w), dp);
              float a = __fmaf_rn(float(dp), sa[n] * da[j], acc[n * RB + rb]);
              if (has1) {
                int dq = 0;
                dq = __dp4a(int(wb[n].x), int(xb[j].x), dq);
                dq = __dp4a(int(wb[n].y), int(xb[j].y), dq);
                dq = __dp4a(int(wb[n].z), int(xb[j].z), dq);
                dq = __dp4a(int(wb[n].w), int(xb[j].w), dq);
                a = __fmaf_rn(float(dq), sb[n] * db[j], a);
              }
              acc[n * RB + rb] = a;
            }
          }
        }
      }
      if (g + 256 < nblk) {
        load(wa, sa, g + 256);
        load(wb, sb, g + 384);
      }
    }
  }

  __shared__ float sh[NV][8];
  hc_tree_sum<NV, NV, 16>(acc, lane);
  if (hc_tree_owner<NV, 16>(lane)) sh[hc_tree_index<NV, 16>(lane)][warp] = acc[0];
  __syncthreads();
  if (tid < NV) {
    const int n = tid / RB, rb = tid % RB;
    if (n < ncols && rb < nb) {
      const float s0 = (sh[tid][0] + sh[tid][1]) + (sh[tid][2] + sh[tid][3]);
      const float s1 = (sh[tid][4] + sh[tid][5]) + (sh[tid][6] + sh[tid][7]);
      const float sum = s0 + s1;
      const int r = r0 + rb;
      if (inj_cta) inj_out[size_t(r) * streams + first + n] = sum;
      else act_out[size_t(r) * rank + first + n] = silu(sum / float(streams));
    }
  }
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

// The 2-CTA cluster barrier's halves for k_hc_up_mix_q8 (sm_90+): every thread of both CTAs arrives once at the
// kernel's start, without ordering anything, and waits once before its first store into the peer's shared memory
// (which needs the peer running).
__device__ __forceinline__ void hc_cluster_arrive_relaxed() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
  __cluster_barrier_arrive_relaxed();
#endif
}

// 2-CTA cluster Q8 epilogue for 16-column k_hc_up_mix_q8 (sm_90+): each CTA holds 16 consecutive outputs of a
// 32-element Q8 group (rank 0: lanes 0..15, rank 1: lanes 16..31).  Each CTA reduces its 16-lane max, stores it into
// the peer's s_max across DSMEM, and after one cluster barrier (its release orders those stores; the CTA has no
// global store outstanding yet, so it waits on nothing else) reads the peer's from its own s_max and writes identical
// q8 / q8_d / q8_sums to 32-lane put_q8 (0-ULP).  Nothing reads the peer's shared memory after the barrier, so either
// CTA may exit at once.  Every thread of both CTAs calls it, after hc_cluster_arrive_relaxed.
__device__ __forceinline__ void hc_up_mix_cluster_q8(float v, int nb, int r0, const Out& o, const Out& moe_o,
                                                     float* s_max) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  (void)v;
  (void)nb;
  (void)r0;
  (void)o;
  (void)moe_o;
  (void)s_max;
  __trap();
#else
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const unsigned rank = static_cast<unsigned>(blockIdx.x) & 1u;
  float m_half = 0.f;
  if (warp < nb) {
    m_half = lane < 16 ? fabsf(v) : 0.f;
#pragma unroll
    for (int s = 8; s; s >>= 1) m_half = fmaxf(m_half, __shfl_xor_sync(0xffffffffu, m_half, s));
  }
  __cluster_barrier_wait();  // the peer runs (its arrival at the start)
  if (warp < nb && lane == 0) *static_cast<float*>(__cluster_map_shared_rank(&s_max[warp], rank ^ 1u)) = m_half;
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (warp < nb) {
    const float m_peer = s_max[warp];
    const float dg = fmaxf(m_half, m_peer) / 127.f;
    const int p = lane < 16 ? q8_of(v, dg) : 0;
    int s16 = p;
#pragma unroll
    for (int s = 8; s; s >>= 1) s16 += __shfl_xor_sync(0xffffffffu, s16, s);
    if (lane < 16) {
      const int r = r0 + warp;
      const int grp = int(blockIdx.x) >> 1;
      const int at = (int(rank) << 4) | lane;
      const bool first16 = (lane == 0);
      const bool first = (rank == 0u && lane == 0);
      if (o.q8) q8_store<false>(o, r, grp, at, p, dg, s16, first16, first);
      if (moe_o.q8) q8_store<true>(moe_o, r, grp, at, p, dg, s16, first16, first);
    }
  }
#endif
}

// k_hc_down_silu_q8's sums for Q8_0 down (and Q8_0 inject) weights over clusters of 8 blocks (sm_90+): block s of a
// cluster (its rank) takes K slice s, the groups warp s of k_hc_down_silu_q8 takes (lane l: half l % 2 of groups
// 16 s + l / 2 + 128 m, m = 0, 1, ... in that order), for each of the cluster's 8 columns, a warp a column, over up to
// RB rows of inputs staged once in shared memory: a block reads an eighth of each row.  A lane's partial and the warp's
// tree (hc_tree_sum) are that warp's; each warp's sums go over distributed shared memory to the block of its column
// (the cluster's block c finishes its column c), which adds the 8 slices in k_hc_down_silu_q8's tree over its warps:
// the same bits at every RB.
template <int RB>
__global__ void __launch_bounds__(256)
    k_hc_down_silu_q8_sliced(const int8_t* q8_a, const float* q8_d, const uint8_t* __restrict__ down_data,
                             const uint16_t* __restrict__ down_scales, const uint8_t* __restrict__ inj_data,
                             const uint16_t* __restrict__ inj_scales, float* __restrict__ act_out,
                             float* __restrict__ inj_out, int rows, int streams, int W, int rank, int act_clusters) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  __trap();
#else
  static_assert(RB >= 1 && RB <= 32 && (RB & (RB - 1)) == 0, "RB: a power of two up to 32");
  extern __shared__ uint4 s_in[];  // [RB][slots][32 lanes] the slice's inputs, then [RB][slots][16] their scales
  __shared__ float s_part[8][RB];  // the column this block finishes: slice s's sum of row rb at [s][rb]
  hc_cluster_arrive_relaxed();
  const int s = int(blockIdx.x) & 7;
  const int cl = int(blockIdx.x) >> 3;
  const int r0 = int(blockIdx.y) * RB;
  const int nb = min(RB, rows - r0);
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const bool inj_cl = cl >= act_clusters;
  // first: the cluster's first column among the down projection's (or the inject's); ncols of its 8 are real.
  const int first = inj_cl ? (cl - act_clusters) * 8 : cl * 8;
  const int ncols = min(8, (inj_cl ? streams : rank) - first);
  const int nblk = W >> 5;
  const int slots = (nblk + 127) >> 7;  // groups a lane takes at most (g0 < 128)
  const int g0 = 16 * s + (lane >> 1), h = lane & 1;
  const bool col = warp < ncols;
  const uint4* w16 = nullptr;
  const uint16_t* wsc = nullptr;
  if (col) {
    const bool sep = inj_cl && inj_data != nullptr;
    const size_t w_row = inj_cl && !sep ? size_t(rank) + size_t(first + warp) : size_t(first + warp);
    w16 = reinterpret_cast<const uint4*>((sep ? inj_data : down_data) + w_row * W);
    wsc = (sep ? inj_scales : down_scales) + w_row * nblk;
  }
  // The lane's weights of its first two groups in flight before pdl_wait.
  uint4 wa = make_uint4(0u, 0u, 0u, 0u), wb = wa;
  float sa = 0.f, sb = 0.f;
  if (col && g0 < nblk) {
    wa = w16[2 * g0 + h];
    sa = __half2float(__ushort_as_half(wsc[g0]));
    if (g0 + 128 < nblk) {
      wb = w16[2 * (g0 + 128) + h];
      sb = __half2float(__ushort_as_half(wsc[g0 + 128]));
    }
  }
  pdl_wait();
  pdl_trigger();

  float* s_d = reinterpret_cast<float*>(s_in + size_t(RB) * slots * 32);
  for (int e = tid; e < RB * slots * 32; e += 256) {
    const int l = e & 31, m = (e >> 5) % slots, rb = (e >> 5) / slots;
    const int g = 16 * s + (l >> 1) + 128 * m;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (rb < nb && g < nblk) v = *reinterpret_cast<const uint4*>(q8_a + size_t(r0 + rb) * W + round_q8_at(g, nblk, l & 1));
    s_in[e] = v;
  }
  for (int e = tid; e < RB * slots * 16; e += 256) {
    const int j = e & 15, m = (e >> 4) % slots, rb = (e >> 4) / slots;
    const int g = 16 * s + j + 128 * m;
    s_d[e] = rb < nb && g < nblk ? q8_d[size_t(r0 + rb) * nblk + g] : 0.f;
  }
  __syncthreads();

  float acc[RB];
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) acc[rb] = 0.f;
  if (col) {
    for (int m = 0; m < slots; ++m) {
      const int g = g0 + 128 * m;
      if (g >= nblk) break;
      uint4 w;
      float sw;
      if (m == 0) {
        w = wa;
        sw = sa;
      } else if (m == 1) {
        w = wb;
        sw = sb;
      } else {
        w = w16[2 * g + h];
        sw = __half2float(__ushort_as_half(wsc[g]));
      }
#pragma unroll
      for (int rb = 0; rb < RB; ++rb) {
        if (rb < nb) {
          const uint4 x = s_in[(rb * slots + m) * 32 + lane];
          const float dx = s_d[(rb * slots + m) * 16 + (lane >> 1)];
          int dp = 0;
          dp = __dp4a(int(w.x), int(x.x), dp);
          dp = __dp4a(int(w.y), int(x.y), dp);
          dp = __dp4a(int(w.z), int(x.z), dp);
          dp = __dp4a(int(w.w), int(x.w), dp);
          acc[rb] = __fmaf_rn(float(dp), sw * dx, acc[rb]);
        }
      }
    }
  }
  hc_tree_sum<RB, RB, 16>(acc, lane);
  __cluster_barrier_wait();  // every block of the cluster runs (their arrivals at the start)
  if (col && hc_tree_owner<RB, 16>(lane)) {
    const int q = hc_tree_index<RB, 16>(lane);
    *static_cast<float*>(__cluster_map_shared_rank(&s_part[s][q], unsigned(warp))) = acc[0];
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (s < ncols && tid < nb) {
    const float s0 = (s_part[0][tid] + s_part[1][tid]) + (s_part[2][tid] + s_part[3][tid]);
    const float s1 = (s_part[4][tid] + s_part[5][tid]) + (s_part[6][tid] + s_part[7][tid]);
    const float sum = s0 + s1;
    const int r = r0 + tid;
    if (inj_cl) inj_out[size_t(r) * streams + first + s] = sum;
    else act_out[size_t(r) * rank + first + s] = silu(sum / float(streams));
  }
#endif
}

// Q8_0 up-projection fused with sigmoid stream mix + optional next-layer staging (rank % 32 == 0).
// NW warps (16 or 32) cover COLS (16 or 32) output columns i = blockIdx.x * COLS .. +(COLS - 1) across up to RB
// rows (up to 8) per blockIdx.y.  For rows <= 4, COLS = 16 and NW = 16 (512 threads/CTA, 2 CTAs/SM, H / 16 CTAs)
// assigns 1 col/warp with full rank <= 256 weight preload before pdl_wait(); when Q8 staging is requested on sm_90+,
// CLUSTER_Q8 pairs adjacent 16-column CTAs into a 2-CTA cluster for bit-exact 32-element Q8 quantization.  For
// rows >= 5 (and pre-sm_90 Q8-staged rounds), COLS = 32 keeps 32-column CTAs with RB up to 8 (4 up to
// KernelOptions::hc_up_rows4 rows).  Within each warp,
// 4 8-lane sub-warps cover up to 4 streams simultaneously with coalesced 128-byte uint4 loads, preloading b = 0 and
// b = 4 before pdl_wait() and pipelining subsequent slices across the RB rows in registers.  For SINGLE_C (streams <=
// 4), sub-warps stage warp-reduced gains into padded shared memory (stride COLS + 1, bank-conflict-free) so warps
// 0..nb-1 load hc_norm coalesced, evaluate the sigmoid mix in parallel, and write x plus linear/MoE Q8 staging
// (strictly R-independent, Gate 4).
template <int RB, bool SINGLE_C = false, int NW = 16, int COLS = 16, bool CLUSTER_Q8 = false, bool SKIP_NORM = false>
__global__ void __launch_bounds__(NW * 32, NW == 32 ? 1 : 2)
    k_hc_up_mix_q8(const float* act, const uint8_t* __restrict__ up_data, const uint16_t* __restrict__ up_scales,
                   const float* hc_norm, const float* hc_wide, const float* __restrict__ norm_w, float norm_offset,
                   const float* inv_rms, float* __restrict__ x, int rows, int streams, int hidden, int rank, Out o,
                   Out moe_o) {
  static_assert(NW == 16 || NW == 32, "NW must be 16 or 32");
  static_assert(COLS == 16 || COLS == 32, "COLS must be 16 or 32");
  static_assert(COLS >= NW && COLS % NW == 0, "COLS must be a multiple of NW");
  static_assert(SINGLE_C || COLS == NW, "multi-stream path assigns one warp per column");
  static_assert(!CLUSTER_Q8 || (COLS == 16 && NW == 16), "2-CTA cluster Q8 path uses 16 warps and 16 columns");
  static_assert(RB <= NW, "epilogue assigns one warp per row");
  constexpr int CPW = COLS / NW;
  constexpr int GAIN_STRIDE = COLS + 1;
  extern __shared__ uint4 smem_u4[];
  __shared__ float s_max[CLUSTER_Q8 ? RB : 1];
  const int nblk = rank >> 5;
  const int row_u4 = rank >> 4;
  uint4* s_q16 = smem_u4;
  int8_t* s_q = reinterpret_cast<int8_t*>(s_q16);
  float* s_d = reinterpret_cast<float*>(smem_u4 + size_t(RB) * row_u4);
  float* s_tail = s_d + size_t(RB) * nblk;

  const int r0 = int(blockIdx.y) * RB;
  const int nb = min(RB, rows - r0);
  const int i0 = int(blockIdx.x) * COLS;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int c0 = lane >> 3;   // 0..3
  const int sub = lane & 7;   // 0..7 (4 blocks x 2 uint4 halves)
  const int g0 = sub >> 1;    // 0..3
  const int h = sub & 1;      // 0..1

  if constexpr (CLUSTER_Q8) hc_cluster_arrive_relaxed();

  // Preload static weights for column t = 0 (both b = 0 and b = 4 for SINGLE_C) while the previous kernel finishes.
  const int i_t0 = i0 + warp;
  const bool valid_t0 = i_t0 < hidden;
  uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 w1 = make_uint4(0u, 0u, 0u, 0u);
  uint16_t ws0 = 0, ws1 = 0;
  if (valid_t0 && c0 < streams) {
    const size_t row0 = size_t(c0) * hidden + i_t0;
    const uint4* w16_0 = reinterpret_cast<const uint4*>(up_data + row0 * rank);
    const uint16_t* sc_0 = up_scales + row0 * nblk;
    if (g0 < nblk) {
      w0 = ldg_stream(w16_0 + sub);
      ws0 = __ldg(sc_0 + g0);
    }
    if constexpr (SINGLE_C) {
      if (4 + g0 < nblk) {
        w1 = ldg_stream(w16_0 + 8 + sub);
        ws1 = __ldg(sc_0 + 4 + g0);
      }
    }
  }
  pdl_wait();
  pdl_trigger();

  // SINGLE_C: the normalized stream values the mix reads (warp rb's lane: column i0 + lane of row r0 + rb in each
  // stream), in flight with act's.  With SKIP_NORM, recompute __fmul_rn(hc_wide * inv_rms, norm_offset + norm_w) in
  // registers (0-ULP bit-identical to k_hc_scatter_rmsnorm / k_hc_moe_scatter_rmsnorm / k_hc_rmsnorm_spread).
  const int W = streams * hidden;
  const int out_i = i0 + lane;
  const bool mixes = warp < nb && lane < COLS && out_i < hidden;
  float nrm[4] = {0.f, 0.f, 0.f, 0.f};
  if constexpr (SINGLE_C) {
    if (mixes) {
      if constexpr (SKIP_NORM) {
        const float* wr = hc_wide + size_t(r0 + warp) * W + out_i;
        const float* ir = inv_rms + size_t(r0 + warp) * streams;
        float wv[4] = {0.f, 0.f, 0.f, 0.f}, iv[4] = {0.f, 0.f, 0.f, 0.f}, nw[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int c = 0; c < 4; ++c)
          if (c < streams) {
            wv[c] = wr[size_t(c) * hidden];
            iv[c] = ir[c];
            nw[c] = __ldg(norm_w + size_t(c) * hidden + out_i);
          }
#pragma unroll
        for (int c = 0; c < 4; ++c)
          if (c < streams) nrm[c] = __fmul_rn(wv[c] * iv[c], norm_offset + nw[c]);
      } else {
        const float* nr = hc_norm + size_t(r0 + warp) * W + out_i;
#pragma unroll
        for (int c = 0; c < 4; ++c)
          if (c < streams) nrm[c] = nr[size_t(c) * hidden];
      }
    }
  }

  // act in 8 bits, group idx (row idx / nblk, its 32 values from 32 (idx % nblk)) a warp's, two groups at a time with
  // both reads in flight.
  const int total_blks = nb * nblk;
  const float* act_r0 = act + size_t(r0) * rank;
  for (int idx = warp; idx < total_blks; idx += 2 * NW) {
    const int idx1 = idx + NW;
    const bool has1 = idx1 < total_blks;
    const float v0 = act_r0[32 * idx + lane];
    const float v1 = has1 ? act_r0[32 * idx1 + lane] : 0.f;
    float m0 = fabsf(v0), m1 = fabsf(v1);
#pragma unroll
    for (int s = 16; s; s >>= 1) {
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, s));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, s));
    }
    const float dg0 = m0 / 127.f, dg1 = m1 / 127.f;
    s_q[32 * idx + lane] = int8_t(q8_of(v0, dg0));
    if (lane == 0) s_d[idx] = dg0;
    if (has1) {
      s_q[32 * idx1 + lane] = int8_t(q8_of(v1, dg1));
      if (lane == 0) s_d[idx1] = dg1;
    }
  }
  __syncthreads();

  if constexpr (SINGLE_C) {
    float* s_gain = s_tail;  // [RB][4][GAIN_STRIDE] padded to avoid bank conflicts across streams and lanes
    const int c = c0;
#pragma unroll
    for (int t = 0; t < CPW; ++t) {
      const int col = warp + t * NW;
      const int i = i0 + col;
      const bool active = i < hidden && c < streams;
      float acc[RB];
#pragma unroll
      for (int rb = 0; rb < RB; ++rb) acc[rb] = 0.f;
      if (active) {
        const size_t row = size_t(c) * hidden + i;
        const uint4* w16 = reinterpret_cast<const uint4*>(up_data + row * rank);
        const uint16_t* sc = up_scales + row * nblk;
        uint4 w_cur = (t == 0) ? w0 : (g0 < nblk ? ldg_stream(w16 + sub) : make_uint4(0u, 0u, 0u, 0u));
        uint16_t ws_cur = (t == 0) ? ws0 : (g0 < nblk ? __ldg(sc + g0) : uint16_t(0));
        uint4 w_nxt = (t == 0) ? w1 : (4 + g0 < nblk ? ldg_stream(w16 + 8 + sub) : make_uint4(0u, 0u, 0u, 0u));
        uint16_t ws_nxt = (t == 0) ? ws1 : (4 + g0 < nblk ? __ldg(sc + 4 + g0) : uint16_t(0));
#pragma unroll 4
        for (int b = 0; b < nblk; b += 4) {
          const int g = b + g0;
          if (g < nblk) {
            const float ws = __half2float(__ushort_as_half(ws_cur));
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) {
              if (rb >= nb) break;
              const uint4 xv = s_q16[size_t(rb) * row_u4 + 2 * g + h];
              int dp = 0;
              dp = __dp4a(int(w_cur.x), int(xv.x), dp);
              dp = __dp4a(int(w_cur.y), int(xv.y), dp);
              dp = __dp4a(int(w_cur.z), int(xv.z), dp);
              dp = __dp4a(int(w_cur.w), int(xv.w), dp);
              acc[rb] = __fmaf_rn(float(dp), ws * s_d[rb * nblk + g], acc[rb]);
            }
          }
          w_cur = w_nxt;
          ws_cur = ws_nxt;
          const int g_pf = b + 8 + g0;
          if (g_pf < nblk) {
            w_nxt = ldg_stream(w16 + 2 * g_pf + h);
            ws_nxt = __ldg(sc + g_pf);
          }
        }
      }
#pragma unroll
      for (int rb = 0; rb < RB; ++rb) {
        if (rb >= nb) break;
        float a = acc[rb];
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        a += __shfl_xor_sync(0xffffffffu, a, 4);
        if (sub == 0 && active) s_gain[(rb * 4 + c) * GAIN_STRIDE + col] = a;
      }
    }
    __syncthreads();

    float v = 0.f;
    if (mixes) {
      const float* gain = s_gain + warp * 4 * GAIN_STRIDE + lane;
      const float p0 = 0 < streams ? (nrm[0] / (1.f + expf(-gain[0]))) : 0.f;
      const float p1 = 1 < streams ? (nrm[1] / (1.f + expf(-gain[GAIN_STRIDE]))) : 0.f;
      const float p2 = 2 < streams ? (nrm[2] / (1.f + expf(-gain[2 * GAIN_STRIDE]))) : 0.f;
      const float p3 = 3 < streams ? (nrm[3] / (1.f + expf(-gain[3 * GAIN_STRIDE]))) : 0.f;
      v = ((p0 + p1) + (p2 + p3)) / float(streams);
    }
    // The cluster's exchange before this kernel's first global store (its barrier's release would wait for them).
    if constexpr (CLUSTER_Q8) hc_up_mix_cluster_q8(v, nb, r0, o, moe_o, s_max);
    if (mixes) {
      const size_t at = size_t(r0 + warp) * hidden + out_i;
      x[at] = v;
      if (!o.q8 && (o.hi || o.f32)) put<false>(o, at, at, v);
    }
    if constexpr (!CLUSTER_Q8 && COLS == 32) {
      // Launcher guarantees hidden % 32 == 0 whenever o.q8 or moe_o.q8 is set.
      if (warp < nb) {
        if (o.q8) put_q8<false, false>(o, r0 + warp, i0 >> 5, v);
        if (moe_o.q8) put_q8<true, false>(moe_o, r0 + warp, i0 >> 5, v);
      }
    }
    return;
  }

  float* s_out = s_tail;  // RB * COLS output floats for warps 0..nb-1 staging
  const int i = i_t0;
  const bool valid = valid_t0;
  float part[RB];
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) part[rb] = 0.f;
  for (int c_base = 0; c_base < streams; c_base += 4) {
    const int c = c_base + c0;
    const bool active = valid && c < streams;
    float acc[RB];
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) acc[rb] = 0.f;
    if (active) {
      const size_t row = size_t(c) * hidden + i;
      const uint4* w16 = reinterpret_cast<const uint4*>(up_data + row * rank);
      const uint16_t* sc = up_scales + row * nblk;
#pragma unroll 4
      for (int b = 0; b < nblk; b += 4) {
        const int g = b + g0;
        if (g < nblk) {
          const uint4 wv = (c_base == 0 && b == 0) ? w0 : w16[2 * g + h];
          const float ws = __half2float(__ushort_as_half((c_base == 0 && b == 0) ? ws0 : sc[g]));
#pragma unroll
          for (int rb = 0; rb < RB; ++rb) {
            if (rb >= nb) break;
            const uint4 xv = s_q16[size_t(rb) * row_u4 + 2 * g + h];
            int dp = 0;
            dp = __dp4a(int(wv.x), int(xv.x), dp);
            dp = __dp4a(int(wv.y), int(xv.y), dp);
            dp = __dp4a(int(wv.z), int(xv.z), dp);
            dp = __dp4a(int(wv.w), int(xv.w), dp);
            acc[rb] = __fmaf_rn(float(dp), ws * s_d[rb * nblk + g], acc[rb]);
          }
        }
      }
    }
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
      if (rb >= nb) break;
      float a = acc[rb];
      a += __shfl_xor_sync(0xffffffffu, a, 1);
      a += __shfl_xor_sync(0xffffffffu, a, 2);
      a += __shfl_xor_sync(0xffffffffu, a, 4);
      if (sub == 0 && active) {
        float nval;
        if constexpr (SKIP_NORM) {
          const float wv = hc_wide[size_t(r0 + rb) * W + size_t(c) * hidden + i];
          const float iv = inv_rms[size_t(r0 + rb) * streams + c];
          const float nw = __ldg(norm_w + size_t(c) * hidden + i);
          nval = __fmul_rn(wv * iv, norm_offset + nw);
        } else {
          nval = hc_norm[size_t(r0 + rb) * W + size_t(c) * hidden + i];
        }
        part[rb] += nval / (1.f + expf(-a));
      }
    }
  }
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
    if (rb >= nb) break;
    const float p0 = __shfl_sync(0xffffffffu, part[rb], 0);
    const float p1 = __shfl_sync(0xffffffffu, part[rb], 8);
    const float p2 = __shfl_sync(0xffffffffu, part[rb], 16);
    const float p3 = __shfl_sync(0xffffffffu, part[rb], 24);
    if (lane == 0) s_out[rb * COLS + warp] = valid ? (((p0 + p1) + (p2 + p3)) / float(streams)) : 0.f;
  }
  __syncthreads();

  const bool owns = warp < nb && lane < COLS;
  const float v = owns ? s_out[warp * COLS + lane] : 0.f;
  // The cluster's exchange before this kernel's first global store (its barrier's release would wait for them).
  if constexpr (CLUSTER_Q8) hc_up_mix_cluster_q8(v, nb, r0, o, moe_o, s_max);
  if (owns && out_i < hidden) {
    const size_t at = size_t(r0 + warp) * hidden + out_i;
    x[at] = v;
    if (!o.q8 && (o.hi || o.f32)) put<false>(o, at, at, v);
  }
  if constexpr (!CLUSTER_Q8 && COLS == 32) {
    // Launcher guarantees hidden % 32 == 0 whenever o.q8 or moe_o.q8 is set.
    if (warp < nb) {
      if (o.q8) put_q8<false, false>(o, r0 + warp, i0 >> 5, v);
      if (moe_o.q8) put_q8<true, false>(moe_o, r0 + warp, i0 >> 5, v);
    }
  }
}

// router null: the shared expert's rows added as they are (weight 1)
template <bool SPREAD>
__global__ void __launch_bounds__(512)
    k_shared_add_vec4(float* x, const float* input, const float* __restrict__ router, const float* expert,
                      const float* base, int hidden) {
  pdl_trigger();
  const int tid = threadIdx.x;
  const int r = SPREAD ? int(blockIdx.y) : int(blockIdx.x);
  const int h4 = hidden >> 2;
  const float4* r4 = reinterpret_cast<const float4*>(router);
  const float4 r0 = router && tid < h4 ? r4[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
  pdl_wait();

  const size_t row4 = size_t(r) * h4;
  float gate = 1.f;
  if (router) {
    const float4* in4 = reinterpret_cast<const float4*>(input) + row4;
    float dot = 0.f;
    for (int i4 = tid; i4 < h4; i4 += 512) {
      const float4 iv = in4[i4];
      const float4 rv = i4 == tid ? r0 : r4[i4];
      dot = __fmaf_rn(iv.x, rv.x, dot);
      dot = __fmaf_rn(iv.y, rv.y, dot);
      dot = __fmaf_rn(iv.z, rv.z, dot);
      dot = __fmaf_rn(iv.w, rv.w, dot);
    }
    gate = 1.f / (1.f + expf(-block512_sum(dot)));
  }
  const float4* src4 = reinterpret_cast<const float4*>(base ? base : x) + row4;
  const float4* exp4 = reinterpret_cast<const float4*>(expert) + row4;
  float4* dst4 = reinterpret_cast<float4*>(x) + row4;
  if constexpr (SPREAD) {
    const int i4 = int(blockIdx.x) * 512 + tid;
    if (i4 < h4) {
      const float4 sv = src4[i4], ev = exp4[i4];
      dst4[i4] = make_float4(__fmaf_rn(gate, ev.x, sv.x), __fmaf_rn(gate, ev.y, sv.y), __fmaf_rn(gate, ev.z, sv.z),
                             __fmaf_rn(gate, ev.w, sv.w));
    }
  } else {
    for (int i4 = tid; i4 < h4; i4 += 512) {
      const float4 sv = src4[i4], ev = exp4[i4];
      dst4[i4] = make_float4(__fmaf_rn(gate, ev.x, sv.x), __fmaf_rn(gate, ev.y, sv.y), __fmaf_rn(gate, ev.z, sv.z),
                             __fmaf_rn(gate, ev.w, sv.w));
    }
  }
}

__global__ void __launch_bounds__(512)
    k_shared_add_scalar(float* x, const float* input, const float* __restrict__ router, const float* expert,
                        const float* base, int hidden) {
  pdl_trigger();
  pdl_wait();
  const size_t row = size_t(blockIdx.x) * hidden;
  float gate = 1.f;
  if (router) {
    float dot = 0.f;
    for (int i = threadIdx.x; i < hidden; i += 512) dot = __fmaf_rn(input[row + i], router[i], dot);
    gate = 1.f / (1.f + expf(-block512_sum(dot)));
  }
  const float* src = base ? base : x;
  for (int i = threadIdx.x; i < hidden; i += 512) x[row + i] = __fmaf_rn(gate, expert[row + i], src[row + i]);
}

// ---- fused prefill passes (hc_prefill_fast.cuh) -------------------------------------------------------------------

__device__ __forceinline__ float wide_ld(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ float wide_ld(const bf16* p, size_t i) { return __bfloat162float(p[i]); }
// Stores v and returns the value stored, as a float (bf16: v rounded to nearest once).
__device__ __forceinline__ float wide_st(float* p, size_t i, float v) {
  p[i] = v;
  return v;
}
__device__ __forceinline__ float wide_st(bf16* p, size_t i, float v) {
  const bf16 h = __float2bfloat16_rn(v);
  p[i] = h;
  return __bfloat162float(h);
}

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
  void* wide;           // [rows][streams][hidden]: float, or bf16 (WIDE16)
  float* wide_copy;     // or null
  const float* w;       // [streams][hidden] (NORM)
  float offset, eps;
  Out o;                // NORM: where the normalized values go (hc_scatter_rmsnorm's Out)
  float* inv_rms_out;   // NORM: [rows][streams], or null
  HcMoeSum moe;         // MOE
  int streams, hidden;
};

// One CTA (512 threads, 16 warps) a row.  Thread t owns the row's elements i = t + 512 u (u < Cache, i < hidden), as
// k_hc_scatter_rmsnorm's threads own a stream's: the scatter source x (x_scat's row, or MOE: the MoE's sum, which
// k_moe_weighted_sum_shared_vec4 computes element by element) is read or computed once into registers, then each
// stream c in ascending order: wide's values (prefetched while the stream before is reduced), the scatter's sum
// v = wide + (2 / (1 + exp(-inject / streams))) x stored (WIDE16: rounded to bf16, the rounded value kept), and NORM:
// ss = fma chain of v v over u, block512_sum's tree, inv = rsqrt(ss / hidden + eps), each value
// (v inv) * (offset + w) written as k_hc_scatter_rmsnorm writes it (put_q8 a warp's 32 values a group, or put).
// MOE: the shared expert's gate from float4 partials of input . router over i4 = t + 512 k (the vec4 kernel's).
template <bool WIDE16, bool MOE, bool NORM, int Cache>
__global__ void __launch_bounds__(512, 2) k_hc_row(const HcRowArgs a) {
  using WT = std::conditional_t<WIDE16, bf16, float>;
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

  WT* wide = static_cast<WT*>(a.wide);
  const size_t row_base = size_t(r) * size_t(C) * size_t(H);
  float nxt[Cache];
#pragma unroll
  for (int u = 0; u < Cache; ++u) {
    const int i = tid + u * 512;
    nxt[u] = i < H ? wide_ld(wide, row_base + i) : 0.f;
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
        if (i < H) nxt[u] = wide_ld(wide, base + size_t(H) + i);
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
          t = wide_st(wide, base + i, t);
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

// k_hc_row on bf16 streams with each thread's values four consecutive ones: thread t owns elements 4 i4 .. 4 i4 + 3,
// i4 = t + 512 k (k < K4, i4 < hidden / 4), read and written 8 bytes (streams), 16 bytes (x, weights, also) at a
// time.  Every value is k_hc_row's (the scatter source, the scatter's sum rounded once to bf16, the normalized
// (v inv) * (offset + w), put_q8's d = m / 127 and q8_of), so MOE (no norm) writes k_hc_row's bits.  NORM: a stream's
// ss is an fma chain over the thread's values in ascending order, then block512_sum's tree: the sum k_hc_row takes in
// another order (a prefill pass of more than FLYX_MAX_ROWS rows only, whatever rows share it: Gate 4 holds).  8-bit
// rows (prefill layout, q8_sums null): lanes 8 q .. 8 q + 7 hold one whole group of 32, its largest magnitude by three
// shuffles inside them, one 4-byte store of integers a lane and the group's d from its first lane.
template <bool MOE, bool NORM, int K4>
__global__ void __launch_bounds__(512, 2) k_hc_row16v(const HcRowArgs a) {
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
          v[k] = bf16x4_to_float4(packed);  // the rounded values, as wide_st keeps them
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

// k_hc_row16v on a prefill pass's rows writing the per-row INT8 input the per-row TMA GEMMs read: one float scale a
// row (q8_scale_of of the largest |y| across its streams * hidden values) and an int8 code a value (q8_of_rcp from
// __frcp_rn(dg), q8_of where ok clears), stored in q8_out [rows][streams * hidden] and row_scale [rows] (no q8_scale).
// A thread owns one float4 of each stream (hidden <= 2048, 512 threads), the stream's values yv from k_hc_row16v's
// arithmetic; up to 4 streams (streams <= 4).  The stream loops unroll over four slots so yv stays in registers; a
// skipped slot is uniform across the CTA (the barrier in row512_sum is reached by every thread or by none).
__global__ void __launch_bounds__(512, 2)
    k_hc_row16v_row_i8(const float* x_scat, const float* inject, bf16* wide16, const float* w, float offset, float eps,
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

// k_hc_rows16 four consecutive values a thread (x and wide_copy 16 bytes, the streams 8 bytes at a time): the same
// arithmetic value by value, the same bits.
__global__ void k_hc_rows16v(int phase, const float* x, bf16* wide, const float* inject, int streams, int hidden,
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

// hc_rows' EXPAND and SCATTER on bf16 streams (k_hc_rows' arithmetic, each sum rounded once where it is stored).
__global__ void k_hc_rows16(int phase, const float* x, bf16* wide, const float* inject, int streams, int hidden,
                            float* wide_copy) {
  pdl_trigger();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (i >= hidden) return;
  const size_t x_at = size_t(r) * hidden + i;
  for (int c = 0; c < streams; ++c) {
    const size_t stream = size_t(r) * streams + c, j = stream * hidden + i;
    if (phase == FLYX_HC_EXPAND) {
      wide[j] = __float2bfloat16_rn(x[x_at]);
    } else {
      const float v = __bfloat162float(wide[j]) + (2.f / (1.f + expf(-inject[stream] / streams))) * x[x_at];
      const float stored = wide_st(wide, j, v);
      if (wide_copy) wide_copy[j] = stored;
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

// Whether k_hc_row16v takes these arguments: bf16 streams with no float32 copy, hidden a multiple of 32 (so of 4) up
// to 4096, and every pointer it reads or writes in wide pieces aligned for them (8-byte streams and binary16 pairs,
// 16-byte x, weights, MoE inputs and float32 copies, 4-byte 8-bit rows; their row strides keep that: hidden % 32 == 0);
// 8-bit rows in the prefill layout (no half sums).
bool hc_row16v_takes(const HcRowArgs& a, bool moe, bool norm) {
  auto mis = [](const void* p, uintptr_t m) { return (reinterpret_cast<uintptr_t>(p) & (m - 1)) != 0; };
  if (mis(a.wide_copy, 16) || a.hidden % 32 != 0 || a.hidden > 8 * 512 || mis(a.wide, 8)) return false;
  if (moe) {
    if (mis(a.moe.down16, 8) || mis(a.moe.expert, 16) || mis(a.moe.input, 16) || mis(a.moe.router, 16)) return false;
  } else if (mis(a.x_scat, 16)) {
    return false;
  }
  if (norm) {
    if (mis(a.w, 16)) return false;
    if (a.o.q8) {
      if (a.o.q8_sums || a.o.q8_k != a.streams * a.hidden || mis(a.o.q8, 4) || mis(a.o.also, 16)) return false;
    }
  }
  return true;
}

template <bool WIDE16, bool MOE, bool NORM>
void launch_hc_row(const HcRowArgs& a, int rows, const Launch& L) {
  if constexpr (WIDE16) {
    if (hc_row16v_takes(a, MOE, NORM)) {  // four consecutive values a thread (k_hc_row16v)
      if (a.hidden <= 2048) launch_dependent(k_hc_row16v<MOE, NORM, 1>, dim3(rows), dim3(512), L, a);
      else launch_dependent(k_hc_row16v<MOE, NORM, 2>, dim3(rows), dim3(512), L, a);
      return;
    }
  }
  if (a.hidden <= 2048) launch_dependent(k_hc_row<WIDE16, MOE, NORM, 4>, dim3(rows), dim3(512), L, a);
  else launch_dependent(k_hc_row<WIDE16, MOE, NORM, 8>, dim3(rows), dim3(512), L, a);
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

void hc_rows(int phase, float* x, float* wide, const float* norm, const float* inject, const float* gain, int rows,
             int streams, int hidden, cudaStream_t st, float* wide_copy, bool fast_mix) {
  const auto kernel = fast_mix ? k_hc_rows<true> : k_hc_rows<false>;
  kernel<<<dim3((hidden + 255) / 256, rows), 256, 0, st>>>(phase, x, wide, norm, inject, gain, streams, hidden,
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
                int streams, int hidden, cudaStream_t st, const Launch* L) {
  launch_dependent_if(L && pdl_on(*L), k_hc_rmsnorm, dim3(streams, rows), dim3(512), 0, -1, st, x, ldx, w, offset, eps,
                      y, ldy, hidden);
}

void hc_scatter_rmsnorm(const float* x_scat, const float* inject, float* wide, float* wide_copy, const float* w,
                        float offset, float eps, float* hc_norm, int rows, int streams, int hidden, const Launch& L,
                        bool stage, bool q8, float* inv_rms_out) {
  if (stage && q8 && hidden % 32 != 0)
    throw std::runtime_error("hc_scatter_rmsnorm: Q8 staging requires hidden multiple of 32");
  if (!stage && !hc_norm) throw std::runtime_error("hc_scatter_rmsnorm: no output (hc_norm null and nothing staged)");
  if (rows <= 0) return;
  Out o{};
  if (stage) {
    o = split_out(L, rows, streams * hidden, q8);
    o.also = hc_norm;
  } else {
    o.y = hc_norm;
  }
  const NormStage st = norm_stage_of(o);
  const bool out_vec4 = hidden > 0 && norm_aligned(wide, 16) && norm_aligned(w, 16) &&
                        norm_out_aligned_vec4(o, st, streams * hidden, hidden);
  if (!x_scat && rows <= 16) {
    const dim3 grid(streams, ceil_div(hidden, 512), rows);
    if (out_vec4) {
      norm_stage_visit(st, [&](auto s_tag) {
        launch_dependent(k_hc_rmsnorm_spread_vec4<decltype(s_tag)::value>, grid, dim3(128), L, wide, w, offset, eps, o,
                         streams, hidden, inv_rms_out);
      });
    } else {
      launch_dependent(k_hc_rmsnorm_spread, grid, dim3(512), L, wide, w, offset, eps, o, streams, hidden, inv_rms_out);
    }
    return;
  }
  if (hc_row_kernel_takes(rows, streams, hidden, L)) {  // a pass's rows: one CTA a row, the same bits
    launch_hc_row_norm(x_scat, inject, wide, wide_copy, w, offset, eps, o, inv_rms_out, rows, streams, hidden, L);
    return;
  }
  if (out_vec4 && norm_aligned(x_scat, 16) && norm_aligned(wide_copy, 16)) {
    norm_stage_visit(st, [&](auto s_tag) {
      constexpr NormStage S = decltype(s_tag)::value;
      if (hidden <= 2048) {
        launch_dependent(k_hc_scatter_rmsnorm_vec4<S, 4>, dim3(streams, rows), dim3(128), L, x_scat, inject, wide,
                         wide_copy, w, offset, eps, o, streams, hidden, inv_rms_out);
      } else if (hidden <= 2560) {
        launch_dependent(k_hc_scatter_rmsnorm_vec4<S, 5>, dim3(streams, rows), dim3(128), L, x_scat, inject, wide,
                         wide_copy, w, offset, eps, o, streams, hidden, inv_rms_out);
      } else {
        launch_dependent(k_hc_scatter_rmsnorm_vec4<S, 8>, dim3(streams, rows), dim3(128), L, x_scat, inject, wide,
                         wide_copy, w, offset, eps, o, streams, hidden, inv_rms_out);
      }
    });
    return;
  }
  if (hidden <= 2048) {
    launch_dependent(k_hc_scatter_rmsnorm<4>, dim3(streams, rows), dim3(512), L, x_scat, inject, wide, wide_copy, w,
                     offset, eps, o, streams, hidden, inv_rms_out);
  } else if (hidden <= 2560) {
    launch_dependent(k_hc_scatter_rmsnorm<5>, dim3(streams, rows), dim3(512), L, x_scat, inject, wide, wide_copy, w,
                     offset, eps, o, streams, hidden, inv_rms_out);
  } else {
    launch_dependent(k_hc_scatter_rmsnorm<kNormCache>, dim3(streams, rows), dim3(512), L, x_scat, inject, wide,
                     wide_copy, w, offset, eps, o, streams, hidden, inv_rms_out);
  }
}

void hc_moe_scatter(const float* down_buf, const float* ew, int top_k, const float* moe_input,
                    const float* shared_router, const float* shared_expert, float* x, const float* inject, float* wide,
                    float* wide_copy, int rows, int streams, int hidden, const Launch& L) {
  if (rows <= 0) return;
  const uintptr_t bits = reinterpret_cast<uintptr_t>(down_buf) | reinterpret_cast<uintptr_t>(moe_input) |
                         reinterpret_cast<uintptr_t>(shared_router) | reinterpret_cast<uintptr_t>(shared_expert) |
                         reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(wide) |
                         reinterpret_cast<uintptr_t>(wide_copy);
  if (!down_buf || !ew || !moe_input || !shared_router || !shared_expert || !x || !inject || !wide || streams <= 0 ||
      hidden <= 0 || (hidden & 3) != 0 || top_k <= 0 || top_k > kMoeRouteMaxTopK || (bits & 15u) != 0)
    throw std::invalid_argument("hc_moe_scatter: unaligned pointers or unsupported dimensions");
  const int H4 = hidden >> 2;
  for (int at = 0; at < rows;) {
    const int count = std::min(rows - at, kMaxGridY);
    const size_t first = size_t(at) * top_k;
    const size_t off = size_t(at) * hidden;
    const size_t w_off = size_t(at) * streams * hidden;
    launch_dependent(k_hc_moe_scatter, dim3(count), dim3(512), L, down_buf + first * hidden, ew + first, top_k, H4,
                     x + off, moe_input + off, shared_router, shared_expert + off, inject + size_t(at) * streams,
                     wide + w_off, wide_copy ? (wide_copy + w_off) : nullptr, streams);
    at += count;
  }
}

void hc_moe_scatter_rmsnorm(const float* down_buf, const float* ew, int top_k, const float* moe_input,
                            const float* shared_router, const float* shared_expert, const float* inject, float* wide,
                            float* wide_copy, const float* w, float offset, float eps, float* hc_norm, int rows,
                            int streams, int hidden, const Launch& L, bool stage, bool q8, float* inv_rms_out,
                            bool inputs_ahead) {
  if (rows <= 0) return;
  const uintptr_t bits = reinterpret_cast<uintptr_t>(down_buf) | reinterpret_cast<uintptr_t>(moe_input) |
                         reinterpret_cast<uintptr_t>(shared_router) | reinterpret_cast<uintptr_t>(shared_expert);
  if (!down_buf || !ew || !moe_input || !shared_router || !shared_expert || !inject || !wide || !w || streams <= 0 ||
      hidden <= 0 || hidden > 2048 || (hidden & 3) != 0 || top_k <= 0 || top_k > kMoeRouteMaxTopK ||
      (bits & 15u) != 0)
    throw std::invalid_argument("hc_moe_scatter_rmsnorm: unaligned pointers or unsupported dimensions");
  if (stage && q8 && hidden % 32 != 0)
    throw std::runtime_error("hc_moe_scatter_rmsnorm: Q8 staging requires hidden multiple of 32");
  if (!stage && !hc_norm)
    throw std::runtime_error("hc_moe_scatter_rmsnorm: no output (hc_norm null and nothing staged)");
  Out o{};
  if (stage) {
    o = split_out(L, rows, streams * hidden, q8);
    o.also = hc_norm;
  } else {
    o.y = hc_norm;
  }
  const NormStage st = norm_stage_of(o);
  if (norm_aligned(wide, 16) && norm_aligned(wide_copy, 16) && norm_aligned(w, 16) &&
      norm_out_aligned_vec4(o, st, streams * hidden, hidden)) {
    norm_stage_visit(st, [&](auto s_tag) {
      constexpr NormStage S = decltype(s_tag)::value;
      launch_dependent(inputs_ahead ? k_hc_moe_scatter_rmsnorm_vec4<true, S> : k_hc_moe_scatter_rmsnorm_vec4<false, S>,
                       dim3(streams, rows), dim3(128), L, down_buf, ew, top_k, moe_input, shared_router, shared_expert,
                       inject, wide, wide_copy, w, offset, eps, o, streams, hidden, inv_rms_out);
    });
    return;
  }
  launch_dependent(inputs_ahead ? k_hc_moe_scatter_rmsnorm<true> : k_hc_moe_scatter_rmsnorm<false>,
                   dim3(streams, rows), dim3(512), L, down_buf, ew, top_k, moe_input, shared_router, shared_expert,
                   inject, wide, wide_copy, w, offset, eps, o, streams, hidden, inv_rms_out);
}

void hc_down_silu_q8(const BlockMat& down_q8, const BlockMat* inject_q8, const bf16* inject_bf16, const float* hc_norm,
                     float* act, float* inject_out, int rows, int streams, int hidden, int rank, const Launch& L) {
  if (rows <= 0 || rows > FLYX_MAX_ROWS || streams <= 0 || hidden <= 0 || rank <= 0)
    throw std::runtime_error("hc_down_silu_q8: invalid dimensions");
  const int W = streams * hidden;
  if (W % 32 != 0) throw std::runtime_error("hc_down_silu_q8: streams * hidden must be a multiple of 32");
  if (!L.scratch || !L.scratch->q8 || !L.scratch->q8_scale || !L.scratch->q8_sums ||
      size_t(rows) * size_t(W) > L.scratch->q8_round_cap)
    throw std::runtime_error("hc_down_silu_q8: requires pre-staged round Q8 scratch");
  if (down_q8.dtype != FLYX_DT_GGML_Q8_0 || !down_q8.q8 || !down_q8.data || !down_q8.scales ||
      (reinterpret_cast<uintptr_t>(down_q8.data) & 15u) != 0 ||
      (reinterpret_cast<uintptr_t>(L.scratch->q8) & 15u) != 0)
    throw std::runtime_error("hc_down_silu_q8: down weights and Q8 scratch must be 16-byte aligned Q8_0");
  const uint8_t* inj_data = nullptr;
  const uint16_t* inj_scales = nullptr;
  if (inject_out) {
    if (inject_q8 && inject_bf16)
      throw std::runtime_error("hc_down_silu_q8: cannot pass both Q8_0 and BF16 inject weights");
    if (inject_q8) {
      if (inject_q8->dtype != FLYX_DT_GGML_Q8_0 || !inject_q8->q8 || !inject_q8->data || !inject_q8->scales ||
          inject_q8->rows < streams || (reinterpret_cast<uintptr_t>(inject_q8->data) & 15u) != 0 ||
          down_q8.rows < rank)
        throw std::runtime_error("hc_down_silu_q8: invalid Q8_0 inject weights");
      inj_data = inject_q8->data;
      inj_scales = inject_q8->scales;
    } else if (inject_bf16) {
      if (!hc_norm || (reinterpret_cast<uintptr_t>(inject_bf16) & 15u) != 0 ||
          (reinterpret_cast<uintptr_t>(hc_norm) & 15u) != 0 || down_q8.rows < rank)
        throw std::runtime_error("hc_down_silu_q8: BF16 inject requires 16-byte aligned weights and hc_norm");
    } else if (down_q8.rows < rank + streams) {
      throw std::runtime_error("hc_down_silu_q8: stacked down_inject requires rank + streams rows");
    }
  } else if (down_q8.rows < rank) {
    throw std::runtime_error("hc_down_silu_q8: down weights have fewer than rank rows");
  }
  // A round of KernelOptions::hc_down_slices rows or more (the GPU's own table's) on sm_90 and later, its inject
  // weights Q8_0 or none: K in 8 slices over clusters of 8 blocks (k_hc_down_silu_q8_sliced), 1, 2, 4, 8 or 16 rows a
  // block (a round's rows in one); where a block's staged inputs would pass 48 KB, the blocks below.  The same bits.
  if (const int from = opts(L).hc_down_slices;
      from > 0 && rows >= from && !(inject_out && inject_bf16) && sm90_or_newer()) {
    auto sliced = [&](auto rb_tag) {
      constexpr int RB = decltype(rb_tag)::value;
      const int nblk = W >> 5, slots = (nblk + 127) >> 7;
      const size_t smem = size_t(RB) * slots * (32 * sizeof(uint4) + 16 * sizeof(float));
      if (smem > 48u * 1024u) return false;
      const int act_clusters = ceil_div(rank, 8), inj_clusters = inject_out ? ceil_div(streams, 8) : 0;
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = dim3(8 * (act_clusters + inj_clusters), ceil_div(rows, RB));
      cfg.blockDim = dim3(256);
      cfg.dynamicSmemBytes = smem;
      cfg.stream = L.st;
      cudaLaunchAttribute at[2]{};
      unsigned n = 0;
      at[n].id = cudaLaunchAttributeClusterDimension;
      at[n].val.clusterDim.x = 8;
      at[n].val.clusterDim.y = 1;
      at[n].val.clusterDim.z = 1;
      ++n;
      if (opts(L).pdl) {
        at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[n++].val.programmaticStreamSerializationAllowed = 1;
      }
      cfg.attrs = at;
      cfg.numAttrs = n;
      const auto err = cudaLaunchKernelEx(&cfg, k_hc_down_silu_q8_sliced<RB>, L.scratch->q8, L.scratch->q8_scale,
                                          down_q8.data, down_q8.scales, inj_data, inj_scales, act, inject_out, rows,
                                          streams, W, rank, act_clusters);
      if (err != cudaSuccess) throw std::runtime_error(std::string("cudaLaunchKernelEx: ") + cudaGetErrorString(err));
      return true;
    };
    if (rows == 1   ? sliced(std::integral_constant<int, 1>{})
        : rows == 2 ? sliced(std::integral_constant<int, 2>{})
        : rows <= 4 ? sliced(std::integral_constant<int, 4>{})
        : rows <= 8 ? sliced(std::integral_constant<int, 8>{})
                    : sliced(std::integral_constant<int, 16>{}))
      return;
  }
  // RB rows and NC columns a block: NC * RB accumulators a thread (at most 16 there, no spills), each row's Q8 inputs
  // read once for NC columns; rounds past 8 rows take more blocks in y (the weights then come from L2).
  auto run = [&](auto rb_tag, auto nc_tag) {
    constexpr int RB = decltype(rb_tag)::value;
    constexpr int NC = decltype(nc_tag)::value;
    const int act_ctas = ceil_div(rank, NC);
    const int inj_ctas = !inject_out ? 0 : inject_bf16 ? streams : ceil_div(streams, NC);
    launch_dependent(k_hc_down_silu_q8<RB, NC>, dim3(act_ctas + inj_ctas, ceil_div(rows, RB)), dim3(256), L,
                     L.scratch->q8, L.scratch->q8_scale, hc_norm, down_q8.data, down_q8.scales, inj_data, inj_scales,
                     inject_out ? inject_bf16 : nullptr, act, inject_out, rows, streams, W, rank, act_ctas);
  };
  if (rows == 1) run(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
  else if (rows == 2) run(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
  else if (rows <= 4) run(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
  else run(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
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
                  bool moe_mins, const float* hc_wide, const float* norm_w, float norm_offset, const float* inv_rms) {
  if (rank <= 0 || rank % 32 != 0)
    throw std::runtime_error("hc_up_mix_q8: rank must be a positive multiple of 32");
  if (((stage_lin && stage_q8) || (moe_sc && moe_sc->q8_a)) && hidden % 32 != 0)
    throw std::runtime_error("hc_up_mix_q8: Q8 staging requires hidden multiple of 32");
  if (up_q8.dtype != FLYX_DT_GGML_Q8_0 || !up_q8.q8 || !up_q8.data || !up_q8.scales ||
      (reinterpret_cast<uintptr_t>(up_q8.data) & 15u) != 0)
    throw std::runtime_error("hc_up_mix_q8: up weights must be 16-byte aligned Q8_0");
  const bool skip_norm = inv_rms != nullptr;
  if (skip_norm) {
    if (!hc_wide || !norm_w)
      throw std::runtime_error("hc_up_mix_q8: skip_norm (inv_rms non-null) requires hc_wide and norm_w");
  } else if (!hc_norm) {
    throw std::runtime_error("hc_up_mix_q8: requires hc_norm or inv_rms");
  }
  Out o{};
  if (stage_lin) o = split_out(L, rows, hidden, stage_q8);
  Out moe_o{};
  if (moe_sc && moe_sc->q8_a) {
    moe_o.q8 = moe_sc->q8_a;
    moe_o.q8_d = moe_sc->q8_d;
    moe_o.q8_sums = moe_mins ? moe_sc->q8_s : nullptr;
    moe_o.q8_k = hidden;
  }
  // For small rounds (rows <= 4), 16 warps x 16 columns (512 threads/CTA, 2 CTAs/SM, H / 16 CTAs, 1 col/warp with full
  // rank <= 256 weight preload before pdl_wait) doubles SM concurrency; when Q8 staging is requested (hidden % 32 == 0),
  // sm_90+ pairs adjacent 16-column CTAs in a 2-CTA cluster for bit-exact 32-element Q8 groups (pre-sm_90 keeps the
  // 32-column path).  For rows >= 5, the 32-column NW = 32 RB = 8 path avoids doubling per-CTA act Q8 quantization and
  // cluster sync overhead while already filling SMs at R = 9..16 via grid.y = 2 with L2-resident up_q8 weights; up to
  // KernelOptions::hc_up_rows4 rows (the GPU's own table's) RB = 4 gives R = 5..8 two blocks in y as well.
  auto run = [&](auto rb_tag, auto sc_tag, auto nw_tag, auto cols_tag, auto cluster_tag, auto skip_tag, size_t rsm) {
    constexpr int RB = decltype(rb_tag)::value;
    constexpr bool SINGLE_C = decltype(sc_tag)::value;
    constexpr int NW = decltype(nw_tag)::value;
    constexpr int COLS = decltype(cols_tag)::value;
    constexpr bool CLUSTER_Q8 = decltype(cluster_tag)::value;
    constexpr bool SKIP_NORM = decltype(skip_tag)::value;
    const dim3 grid(ceil_div(hidden, COLS), ceil_div(rows, RB));
    const size_t smem = size_t(RB) * rsm;
    if constexpr (CLUSTER_Q8) {
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = grid;
      cfg.blockDim = dim3(NW * 32);
      cfg.dynamicSmemBytes = smem;
      cfg.stream = L.st;
      cudaLaunchAttribute at[2]{};
      unsigned n = 0;
      at[n].id = cudaLaunchAttributeClusterDimension;
      at[n].val.clusterDim.x = 2;
      at[n].val.clusterDim.y = 1;
      at[n].val.clusterDim.z = 1;
      ++n;
      if (opts(L).pdl && sm90_or_newer()) {
        at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[n++].val.programmaticStreamSerializationAllowed = 1;
      }
      cfg.attrs = at;
      cfg.numAttrs = n;
      const auto err = cudaLaunchKernelEx(&cfg, k_hc_up_mix_q8<RB, SINGLE_C, NW, COLS, CLUSTER_Q8, SKIP_NORM>, act,
                                          up_q8.data, up_q8.scales, hc_norm, hc_wide, norm_w, norm_offset, inv_rms, x,
                                          rows, streams, hidden, rank, o, moe_o);
      if (err != cudaSuccess) throw std::runtime_error(std::string("cudaLaunchKernelEx: ") + cudaGetErrorString(err));
    } else {
      launch_dependent_smem(k_hc_up_mix_q8<RB, SINGLE_C, NW, COLS, CLUSTER_Q8, SKIP_NORM>, grid, dim3(NW * 32), smem, L,
                            act, up_q8.data, up_q8.scales, hc_norm, hc_wide, norm_w, norm_offset, inv_rms, x, rows,
                            streams, hidden, rank, o, moe_o);
    }
  };
  auto dispatch_skip = [&](auto sc_tag, auto nw_tag, auto cols_tag, auto cluster_tag, auto skip_tag) {
    constexpr bool SINGLE_C = decltype(sc_tag)::value;
    constexpr int NW = decltype(nw_tag)::value;
    constexpr int COLS = decltype(cols_tag)::value;
    constexpr bool CLUSTER_Q8 = decltype(cluster_tag)::value;
    const size_t rsm = SINGLE_C ? (size_t(rank) + (size_t(rank / 32) + 4u * size_t(COLS + 1)) * sizeof(float))
                                : (size_t(rank) + (size_t(rank / 32) + size_t(COLS)) * sizeof(float));
    constexpr size_t kMaxStaticSmem = CLUSTER_Q8 ? (48u * 1024u - 256u) : (48u * 1024u);
    if (rows == 1) {
      run(std::integral_constant<int, 1>{}, sc_tag, nw_tag, cols_tag, cluster_tag, skip_tag, rsm);
      return;
    }
    if constexpr (COLS == 16 || NW == 32) {
      if constexpr (SINGLE_C) {
        if (rows == 2 && 2u * rsm <= kMaxStaticSmem) {
          run(std::integral_constant<int, 2>{}, sc_tag, nw_tag, cols_tag, cluster_tag, skip_tag, rsm);
          return;
        }
      }
      if (rows <= 4 && 4u * rsm <= kMaxStaticSmem) {
        run(std::integral_constant<int, 4>{}, sc_tag, nw_tag, cols_tag, cluster_tag, skip_tag, rsm);
        return;
      }
      if constexpr (COLS == 32) {
        if (rows <= opts(L).hc_up_rows4 && 4u * rsm <= kMaxStaticSmem) {
          run(std::integral_constant<int, 4>{}, sc_tag, nw_tag, cols_tag, cluster_tag, skip_tag, rsm);
          return;
        }
        if (8u * rsm <= kMaxStaticSmem) {
          run(std::integral_constant<int, 8>{}, sc_tag, nw_tag, cols_tag, cluster_tag, skip_tag, rsm);
          return;
        }
        if (4u * rsm <= kMaxStaticSmem) {
          run(std::integral_constant<int, 4>{}, sc_tag, nw_tag, cols_tag, cluster_tag, skip_tag, rsm);
          return;
        }
      }
    }
    run(std::integral_constant<int, 1>{}, sc_tag, nw_tag, cols_tag, cluster_tag, skip_tag, rsm);
  };
  auto dispatch = [&](auto sc_tag, auto nw_tag, auto cols_tag, auto cluster_tag) {
    if (skip_norm) dispatch_skip(sc_tag, nw_tag, cols_tag, cluster_tag, std::true_type{});
    else dispatch_skip(sc_tag, nw_tag, cols_tag, cluster_tag, std::false_type{});
  };
  const bool need_q8 = (o.q8 != nullptr) || (moe_o.q8 != nullptr);
  const bool use_c16 = rows <= 4 && (!need_q8 || sm90_or_newer());
  if (streams <= 4) {
    if (use_c16) {
      if (need_q8)
        dispatch(std::true_type{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 16>{},
                 std::true_type{});
      else
        dispatch(std::true_type{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 16>{},
                 std::false_type{});
    } else if (rows == 1) {
      // Pre-sm_90 Q8-staged R = 1: 16 warps (512 threads) leaves SM room for PDL co-scheduling behind hc_down_silu_q8.
      dispatch(std::true_type{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 32>{},
               std::false_type{});
    } else {
      dispatch(std::true_type{}, std::integral_constant<int, 32>{}, std::integral_constant<int, 32>{},
               std::false_type{});
    }
  } else {
    if (use_c16) {
      if (need_q8)
        dispatch(std::false_type{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 16>{},
                 std::true_type{});
      else
        dispatch(std::false_type{}, std::integral_constant<int, 16>{}, std::integral_constant<int, 16>{},
                 std::false_type{});
    } else {
      dispatch(std::false_type{}, std::integral_constant<int, 32>{}, std::integral_constant<int, 32>{},
               std::false_type{});
    }
  }
}

void shared_expert_add(float* x, const float* input, const float* router, const float* expert, int rows, int hidden,
                       cudaStream_t st, const float* base, const Launch* L) {
  if (rows <= 0 || hidden <= 0) return;
  const uintptr_t px = reinterpret_cast<uintptr_t>(x);
  const uintptr_t pi = reinterpret_cast<uintptr_t>(input);
  const uintptr_t pr = reinterpret_cast<uintptr_t>(router);
  const uintptr_t pe = reinterpret_cast<uintptr_t>(expert);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(base);
  const bool vec4 = (hidden & 3) == 0 && ((px | pi | pr | pe | pb) & 15u) == 0;
  const size_t span = size_t(rows) * size_t(hidden) * sizeof(float);
  const bool disjoint = (px + span <= pi) || (pi + span <= px);
  auto run = [&](auto kernel, dim3 grid, float* xr, const float* ir, const float* er, const float* br) {
    if (L) launch_dependent(kernel, grid, dim3(512), *L, xr, ir, router, er, br, hidden);
    else kernel<<<grid, 512, 0, st>>>(xr, ir, router, er, br, hidden);
  };
  if (vec4) {
    if (disjoint && hidden > 2048) {
      const int gx = ceil_div(hidden, 2048);
      for (int at = 0; at < rows;) {
        const int count = std::min(rows - at, kMaxGridY);
        const size_t off = size_t(at) * size_t(hidden);
        run(k_shared_add_vec4<true>, dim3(gx, count), x + off, input + off, expert + off, base ? base + off : nullptr);
        at += count;
      }
    } else {
      run(k_shared_add_vec4<false>, dim3(rows), x, input, expert, base);
    }
    return;
  }
  run(k_shared_add_scalar, dim3(rows), x, input, expert, base);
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
  if (!stage && !hc_norm)
    throw std::runtime_error("hc_scatter_rmsnorm_bf16: no output (hc_norm null and nothing staged)");
  Out o{};
  if (stage) {
    o = split_out(L, rows, streams * hidden, q8);
    o.also = hc_norm;
  } else {
    o.y = hc_norm;
  }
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
  launch_dependent(k_hc_row16v_row_i8, dim3(rows), dim3(512), L, x_scat, inject, wide16, w, offset, eps, inv_rms_out,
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
  // Four values a thread where hidden % 4 == 0 and x (16 bytes), the streams (8) and wide_copy (16) are aligned for
  // them (every row's start then is too).
  const bool vec = hidden % 4 == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0 &&
                   (reinterpret_cast<uintptr_t>(wide16) & 7u) == 0 &&
                   (reinterpret_cast<uintptr_t>(wide_copy) & 15u) == 0;
  for (int at = 0; at < rows;) {
    const int count = std::min(rows - at, kMaxGridY);
    const size_t wide_at = size_t(at) * size_t(streams) * size_t(hidden);
    if (vec) {
      k_hc_rows16v<<<dim3((hidden / 4 + 255) / 256, count), 256, 0, st>>>(
          phase, x + size_t(at) * hidden, wide16 + wide_at, inject ? inject + size_t(at) * streams : nullptr, streams,
          hidden, wide_copy ? wide_copy + wide_at : nullptr);
      at += count;
      continue;
    }
    k_hc_rows16<<<dim3((hidden + 255) / 256, count), 256, 0, st>>>(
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

// ---- HC READ and WRITE (NemoChonk's wide residual) ------------------------------------------------------------------
// Every read and write runs one helper for a value's term and one for a row's norm, so hc_write_read gives each value
// and row the instructions of hc_write and hc_read.
namespace {

// A read's next term: m + w x, the product rounded once into the sum.  A value's streams are summed in order from -0.
__device__ __forceinline__ float hc_read_term(float w, float x, float m) { return __fmaf_rn(w, x, m); }
// A write's stream value: w x + r X, the product r X rounded first.
__device__ __forceinline__ float hc_write_value(float w, float x, float r, float X) {
  return __fmaf_rn(w, x, __fmul_rn(r, X));
}

// block512_sum's tree on a reduction's own shared array (two reductions of a block need no barrier between them).
__device__ __forceinline__ float hc_block512_sum(float v, float (&sh)[16]) {
  const int lane = int(threadIdx.x) & 31, warp = int(threadIdx.x) >> 5;
  v = warp_sum(v);
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  return warp_sum(lane < 16 ? sh[lane] : 0.f);
}

// 1 / rms of a row's n values in rows.cu's rms_inv order: a thread's values at threadIdx.x + 512 u, the first
// kNormCache of them held in m, the rest (n > kNormCache * 512) from tail(i); then block512_sum's tree.
template <class Tail>
__device__ __forceinline__ float hc_rms_inv(const float (&m)[kNormCache], int n, float eps, float (&sh)[16],
                                            Tail tail) {
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < kNormCache; ++u)
    if (int(threadIdx.x) + u * 512 < n) ss = __fmaf_rn(m[u], m[u], ss);
  for (int i = int(threadIdx.x) + kNormCache * 512; i < n; i += 512) {
    const float v = tail(i);
    ss = __fmaf_rn(v, v, ss);
  }
  return rsqrtf(hc_block512_sum(ss, sh) / n + eps);
}

// A read on the device: its weights and norm (HcRead's), and where its rows go (out, and stage: split_out's Out).
struct HcReadArgs {
  const float* w = nullptr;
  const float* norm_w = nullptr;
  float offset = 0.f, eps = 0.f;
  float* out = nullptr;
  int ld_out = 0;
  bool stage = false;
  Out o{nullptr, nullptr, nullptr, nullptr};
  int8_t* codes = nullptr;     // [rows][n] with row_scale [rows]: the rows in per-row INT8 (HcRead::i8_row)
  float* row_scale = nullptr;
};

// Value i of row r of a read, m its sum and inv its row's 1 / rms (w: its norm weight there), to the read's rows.  A
// warp's 32 lanes put 32 consecutive values together (put_q8's groups).
__device__ __forceinline__ void hc_read_put(const HcReadArgs& d, int r, int i, int n, float m, float inv, float w) {
  const float y = d.norm_w ? rms_value<true>(m, inv, d.offset, w) : m;
  if (d.out) d.out[size_t(r) * d.ld_out + i] = y;
  if (!d.stage) return;
  if (d.o.q8) {
    put_q8(d.o, r, i >> 5, y);
  } else {
    const size_t at = size_t(r) * n + i;
    put(d.o, at, at, y);
  }
}

// The norms' weights while the kernel before ends (no kernel writes them), the value u of a thread at threadIdx.x +
// 512 u.
template <bool SIDE>
__device__ __forceinline__ void hc_read_weights(const HcReadArgs& a, const HcReadArgs& b, int n,
                                                float (&wa)[kNormCache], float (&wb)[kNormCache]) {
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = int(threadIdx.x) + u * 512;
    wa[u] = a.norm_w && i < n ? a.norm_w[i] : 0.f;
    if constexpr (SIDE) wb[u] = b.norm_w && i < n ? b.norm_w[i] : 0.f;
  }
}

// A row's reads from its sums (ma, mb: the first kNormCache values a thread; tail_a, tail_b the rest's), out and
// staged, their norms' reductions ahead of the dependent's start.
template <bool SIDE, class TailA, class TailB>
__device__ __forceinline__ void hc_read_finish(const HcReadArgs& a, const HcReadArgs& b, int r, int n,
                                               const float (&ma)[kNormCache], const float (&mb)[kNormCache],
                                               const float (&wa)[kNormCache], const float (&wb)[kNormCache],
                                               TailA tail_a, TailB tail_b) {
  __shared__ float sh_a[16], sh_b[16];
  const float inv_a = a.norm_w ? hc_rms_inv(ma, n, a.eps, sh_a, tail_a) : 1.f;
  float inv_b = 1.f;
  if constexpr (SIDE) inv_b = b.norm_w ? hc_rms_inv(mb, n, b.eps, sh_b, tail_b) : 1.f;
  pdl_trigger();  // the next kernel's launch overlaps the stores, its pdl_wait their end
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = int(threadIdx.x) + u * 512;
    if (i < n) {
      hc_read_put(a, r, i, n, ma[u], inv_a, wa[u]);
      if constexpr (SIDE) hc_read_put(b, r, i, n, mb[u], inv_b, wb[u]);
    }
  }
  for (int i = int(threadIdx.x) + kNormCache * 512; i < n; i += 512) {
    hc_read_put(a, r, i, n, tail_a(i), inv_a, a.norm_w ? a.norm_w[i] : 0.f);
    if constexpr (SIDE) hc_read_put(b, r, i, n, tail_b(i), inv_b, b.norm_w ? b.norm_w[i] : 0.f);
  }
}

// hc_read of any width and alignment: a block of 512 a row (blockIdx.x), the streams read once for both reads (b:
// has_side's).
template <bool SIDE>
__global__ void __launch_bounds__(512) k_hc_read(const float* wide, int streams, int n, HcReadArgs a, HcReadArgs b) {
  const int r = int(blockIdx.x);
  const float* row = wide + size_t(r) * streams * n;
  float wa[kNormCache], wb[kNormCache];
  hc_read_weights<SIDE>(a, b, n, wa, wb);
  pdl_wait();
  float ma[kNormCache], mb[kNormCache];
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) ma[u] = mb[u] = -0.f;
  for (int s = 0; s < streams; ++s) {
    const float* xs = row + size_t(s) * n;
    const float w_a = a.w[s], w_b = SIDE ? b.w[s] : 0.f;
#pragma unroll
    for (int u = 0; u < kNormCache; ++u) {
      const int i = int(threadIdx.x) + u * 512;
      if (i < n) {
        const float x = xs[i];
        ma[u] = hc_read_term(w_a, x, ma[u]);
        if constexpr (SIDE) mb[u] = hc_read_term(w_b, x, mb[u]);
      }
    }
  }
  // values past kNormCache * 512 (hidden > 8192): summed again where they are needed
  auto sum_at = [&](const float* w, int i) {
    float m = -0.f;
    for (int s = 0; s < streams; ++s) m = hc_read_term(w[s], row[size_t(s) * n + i], m);
    return m;
  };
  hc_read_finish<SIDE>(a, b, r, n, ma, mb, wa, wb, [&](int i) { return sum_at(a.w, i); },
                       [&](int i) { return sum_at(b.w, i); });
}

// hc_write: a value of a row a thread (blockIdx.y the row), its streams in order.
__global__ void k_hc_write(float* wide, const float* x, int ldx, const float* w, const float* r, int streams, int n) {
  pdl_trigger();
  const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x), row = int(blockIdx.y);
  if (i >= n) return;
  const float xi = x[size_t(row) * ldx + i];
  float* X = wide + size_t(row) * streams * n + i;
  for (int s = 0; s < streams; ++s) X[size_t(s) * n] = hc_write_value(w[s], xi, r[s], X[size_t(s) * n]);
}

// k_hc_write's values (the same bits) for n % 4 == 0 and rows aligned in fours: a thread four consecutive values, those
// of kHcWriteAhead streams asked for together; the weights, which no kernel of a round writes, while the kernel before
// still runs.
constexpr int kHcWriteAhead = 4;
__global__ void __launch_bounds__(256) k_hc_write4(float* wide, const float* x, int ldx, const float* __restrict__ w,
                                                   const float* __restrict__ r, int streams, int n) {
  const int i = 4 * (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)), row = int(blockIdx.y);
  float wv[kHcWriteAhead], rv[kHcWriteAhead];
  auto stream_weights = [&](int s0) {
#pragma unroll
    for (int k = 0; k < kHcWriteAhead; ++k) {
      const int s = min(s0 + k, streams - 1);
      wv[k] = w[s], rv[k] = r[s];
    }
  };
  stream_weights(0);
  pdl_wait();
  pdl_trigger();
  if (i >= n) return;
  const float4 xi = *reinterpret_cast<const float4*>(x + size_t(row) * ldx + i);
  float* X = wide + size_t(row) * streams * n + i;
  for (int s0 = 0; s0 < streams; s0 += kHcWriteAhead) {
    if (s0) stream_weights(s0);
    float4 v[kHcWriteAhead];
#pragma unroll
    for (int k = 0; k < kHcWriteAhead; ++k)
      if (s0 + k < streams) v[k] = *reinterpret_cast<const float4*>(X + size_t(s0 + k) * n);
#pragma unroll
    for (int k = 0; k < kHcWriteAhead; ++k)
      if (s0 + k < streams)
        *reinterpret_cast<float4*>(X + size_t(s0 + k) * n) =
            make_float4(hc_write_value(wv[k], xi.x, rv[k], v[k].x), hc_write_value(wv[k], xi.y, rv[k], v[k].y),
                        hc_write_value(wv[k], xi.z, rv[k], v[k].z), hc_write_value(wv[k], xi.w, rv[k], v[k].w));
  }
}

// hc_write_read of any width and alignment: k_hc_read's blocks, each value of a row written into the streams before
// the reads sum it.  x may be a's out: a thread reads its values of x before it writes them, and no other thread reads
// them.
template <bool SIDE>
__global__ void __launch_bounds__(512) k_hc_write_read(float* wide, const float* x, int ldx, const float* ww,
                                                       const float* rr, int streams, int n, HcReadArgs a,
                                                       HcReadArgs b) {
  const int r = int(blockIdx.x);
  float* row = wide + size_t(r) * streams * n;
  float wa[kNormCache], wb[kNormCache];
  hc_read_weights<SIDE>(a, b, n, wa, wb);
  pdl_wait();
  float xv[kNormCache], ma[kNormCache], mb[kNormCache];
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = int(threadIdx.x) + u * 512;
    xv[u] = i < n ? x[size_t(r) * ldx + i] : 0.f;
    ma[u] = mb[u] = -0.f;
  }
  for (int s = 0; s < streams; ++s) {
    float* xs = row + size_t(s) * n;
    const float w_s = ww[s], r_s = rr[s], w_a = a.w[s], w_b = SIDE ? b.w[s] : 0.f;
#pragma unroll
    for (int u = 0; u < kNormCache; ++u) {
      const int i = int(threadIdx.x) + u * 512;
      if (i < n) {
        const float v = hc_write_value(w_s, xv[u], r_s, xs[i]);
        xs[i] = v;
        ma[u] = hc_read_term(w_a, v, ma[u]);
        if constexpr (SIDE) mb[u] = hc_read_term(w_b, v, mb[u]);
      }
    }
  }
  auto none = [](int) { return 0.f; };  // n <= kNormCache * 512: no value past the held ones
  hc_read_finish<SIDE>(a, b, r, n, ma, mb, wa, wb, none, none);
}

// ---- the reads four values a thread ----

// Where a read's rows go beside `out`: nowhere, in 8 bits, in put's other forms, or in 8 bits with one scale a row.
enum class HcStage { None, Q8, Parts, Row };

// The streams a read reads, and for a write before it the written rows ([rows][ldx]), weights and retentions.
struct HcStreams {
  float* wide = nullptr;
  int streams = 0, n = 0;
  const float* x = nullptr;
  int ldx = 0;
  const float *w = nullptr, *r = nullptr;
};

struct Hc4 {
  float v[4];
};
__device__ __forceinline__ Hc4 hc_load4(const float* p) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  return {{a.x, a.y, a.z, a.w}};
}
__device__ __forceinline__ void hc_store4(float* p, const Hc4& a) {
  *reinterpret_cast<float4*>(p) = make_float4(a.v[0], a.v[1], a.v[2], a.v[3]);
}

// hc_read (WRITE false) and hc_write_read (WRITE) of a row by a block of 128 Q threads (Q 2 or 4) of four consecutive
// values: the operations of k_hc_read and k_hc_write_read on each value, in their order, and block512_sum's tree, so
// their bits.  Eight threads hold 32 values side by side, a part of one of the tree's 16 virtual warps (a strand); its
// part p the values of units U p .. U p + U - 1 (unit u: the row's values 512 u ..), n <= 512 U Q.  A thread asks for
// the values of AHEAD streams at once and then sums them stream by stream; what no kernel of a round writes (the read
// weights, the norms') it asks for while the kernel before still runs.
template <bool WRITE, bool SIDE, HcStage STAGE, int Q, int U, int AHEAD>
__global__ void __launch_bounds__(128 * Q) k_hc_read4(HcStreams d, HcReadArgs a, HcReadArgs b) {
  static_assert(Q == 2 || Q == 4);
  const int r = int(blockIdx.x), lane = int(threadIdx.x) & 31, part = (lane >> 3) & (Q - 1);
  const int strand = int(threadIdx.x) / (8 * Q), n = d.n, streams = d.streams;
  const int at = 32 * strand + 4 * (lane & 7) + 512 * U * part;
  auto has = [&](int u) { return at + 512 * u < n; };
  // a unit's four values; past n the row's first (its sums take none of them)
  auto load = [&](const float* p, int u) { return hc_load4(p + (has(u) ? at + 512 * u : 0)); };

  Hc4 ga[U], gb[U];  // the norms' weights
  auto norm_weights = [&](const HcReadArgs& a, Hc4(&g)[U]) {
#pragma unroll
    for (int u = 0; u < U; ++u)
      if (a.norm_w) g[u] = load(a.norm_w, u);
  };
  norm_weights(a, ga);
  if constexpr (SIDE) norm_weights(b, gb);
  float wa[AHEAD], wb[AHEAD], ww[AHEAD], wr[AHEAD];
  auto stream_weights = [&](int s0) {
#pragma unroll
    for (int k = 0; k < AHEAD; ++k) {
      const int s = min(s0 + k, streams - 1);
      wa[k] = a.w[s];
      if constexpr (SIDE) wb[k] = b.w[s];
      if constexpr (WRITE) ww[k] = d.w[s], wr[k] = d.r[s];
    }
  };
  stream_weights(0);
  pdl_wait();
  pdl_trigger();

  float* row = d.wide + size_t(r) * streams * n;
  Hc4 xv[U], ma[U], mb[U];
#pragma unroll
  for (int u = 0; u < U; ++u) {
    ma[u] = mb[u] = {{-0.f, -0.f, -0.f, -0.f}};
    if constexpr (WRITE) xv[u] = load(d.x + size_t(r) * d.ldx, u);
  }
  for (int s0 = 0; s0 < streams; s0 += AHEAD) {
    if (s0) stream_weights(s0);
    Hc4 X[AHEAD][U];
#pragma unroll
    for (int k = 0; k < AHEAD; ++k)
#pragma unroll
      for (int u = 0; u < U; ++u) X[k][u] = load(row + size_t(min(s0 + k, streams - 1)) * n, u);
#pragma unroll
    for (int k = 0; k < AHEAD; ++k) {
      if (s0 + k >= streams) break;
#pragma unroll
      for (int u = 0; u < U; ++u) {
        Hc4 v = X[k][u];
        if constexpr (WRITE) {
#pragma unroll
          for (int e = 0; e < 4; ++e) v.v[e] = hc_write_value(ww[k], xv[u].v[e], wr[k], v.v[e]);
          if (has(u)) hc_store4(row + size_t(s0 + k) * n + at + 512 * u, v);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          ma[u].v[e] = hc_read_term(wa[k], v.v[e], ma[u].v[e]);
          if constexpr (SIDE) mb[u].v[e] = hc_read_term(wb[k], v.v[e], mb[u].v[e]);
        }
      }
    }
  }

  float inv_a = 1.f, inv_b = 1.f;
  if (a.norm_w || (SIDE && b.norm_w)) {
    constexpr int R = SIDE ? 2 : 1;
    __shared__ float sh[R][16];
    float ss[R][4] = {};
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int e = 0; e < 4; ++e) {  // a value past n adds nothing
        if (!has(u)) ma[u].v[e] = 0.f;
        if constexpr (SIDE)
          if (!has(u)) mb[u].v[e] = 0.f;
      }
    // a virtual lane's sum over its units in order: each part goes on from the one before it (after step q part q's
    // sums are right, the others' of no use)
#pragma unroll
    for (int q = 0; q < Q; ++q)
#pragma unroll
      for (int k = 0; k < R; ++k)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          if (q) ss[k][e] = __shfl_sync(0xffffffffu, ss[k][e], lane - 8);
#pragma unroll
          for (int u = 0; u < U; ++u) {
            const float m = k ? mb[u].v[e] : ma[u].v[e];
            ss[k][e] = __fmaf_rn(m, m, ss[k][e]);
          }
        }
#pragma unroll
    for (int k = 0; k < R; ++k) {  // block512_sum's tree: lane xors 4, 2, 1, then a thread's own four lanes
#pragma unroll
      for (int off = 4; off >= 1; off >>= 1)
#pragma unroll
        for (int e = 0; e < 4; ++e) ss[k][e] = __fadd_rn(ss[k][e], __shfl_xor_sync(0xffffffffu, ss[k][e], off));
      if (part == Q - 1 && (lane & 7) == 0)
        sh[k][strand] = __fadd_rn(__fadd_rn(ss[k][0], ss[k][2]), __fadd_rn(ss[k][1], ss[k][3]));
    }
    __syncthreads();
    auto inverse = [&](const float(&sums)[16], float eps) {
      return rsqrtf(warp_sum(lane < 16 ? sums[lane] : 0.f) / n + eps);
    };
    if (a.norm_w) inv_a = inverse(sh[0], a.eps);
    if constexpr (SIDE)
      if (b.norm_w) inv_b = inverse(sh[1], b.eps);
  }

  auto normed = [](Hc4 m, float inv, const HcReadArgs& a, const Hc4& g) {
    if (!a.norm_w) return m;
#pragma unroll
    for (int e = 0; e < 4; ++e) m.v[e] = rms_value<true>(m.v[e], inv, a.offset, g.v[e]);
    return m;
  };
  Hc4 ya[U];
#pragma unroll
  for (int u = 0; u < U; ++u) ya[u] = normed(ma[u], inv_a, a, ga[u]);
  if constexpr (STAGE == HcStage::Row) {  // k_i8_row_quant_f32's steps: the row's largest magnitude, then the codes
    __shared__ float most[4 * Q];
    float m = 0.f;
#pragma unroll
    for (int u = 0; u < U; ++u)
      if (has(u))
#pragma unroll
        for (int e = 0; e < 4; ++e) m = fmaxf(m, fabsf(ya[u].v[e]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) most[int(threadIdx.x) >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 4 * Q; ++w) m = fmaxf(m, most[w]);
    const float dg = q8_scale_of(m);
    if (threadIdx.x == 0) a.row_scale[r] = dg;
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (!has(u)) continue;
      int p[4];
      q8_of_group(ya[u].v, dg, p);
      uint32_t word = 0;
#pragma unroll
      for (int e = 0; e < 4; ++e) word |= uint32_t(uint8_t(int8_t(p[e]))) << (8 * e);
      *reinterpret_cast<uint32_t*>(a.codes + size_t(r) * n + at + 512 * u) = word;
    }
  }
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const int i = at + 512 * u;
    const Hc4& y = ya[u];
    if (a.out && has(u)) hc_store4(a.out + size_t(r) * a.ld_out + i, y);
    if constexpr (STAGE == HcStage::Q8) {
      put_q8_quad_norm<false, false>(a.o, r, i >> 5, y.v[0], y.v[1], y.v[2], y.v[3], has(u));
    } else if constexpr (STAGE == HcStage::Parts) {
      if (has(u)) {
        const size_t p = size_t(r) * n + i;
#pragma unroll
        for (int e = 0; e < 4; ++e) put(a.o, p + e, p + e, y.v[e]);
      }
    }
    if constexpr (SIDE)
      if (has(u)) hc_store4(b.out + size_t(r) * b.ld_out + i, normed(mb[u], inv_b, b, gb[u]));
  }
}

// Whether k_hc_read4 takes the shape: n % 4 == 0 and at most 8192, fours aligned to 16 bytes in every row (x, the
// streams, out, the norm weights; 8-bit rows of 32 n' to 4), no side read after a write.
template <bool WRITE>
bool hc_read4_takes(const HcStreams& d, const HcReadArgs& a, const HcReadArgs& b, bool side) {
  auto fours = [](const float* p, int ld) { return norm_aligned(p, 16) && ld % 4 == 0; };
  return !(d.n % 4 || d.n > 8192 || !fours(d.wide, 0) || !fours(a.norm_w, 0) || !fours(a.out, a.ld_out) ||
           (WRITE && (side || !fours(d.x, d.ldx))) || (a.stage && a.o.q8 && (d.n % 32 || !norm_aligned(a.o.q8, 4))) ||
           !norm_aligned(a.codes, 4) || (side && (!fours(b.norm_w, 0) || !fours(b.out, b.ld_out))));
}

// Launches k_hc_read4 where it takes the shape.  False: nothing launched, the kernels of a value a thread take it
// (never a read with codes: hc_read_i8_row_takes).
template <bool WRITE>
bool launch_hc_read4(const HcStreams& d, const HcReadArgs& a, const HcReadArgs& b, bool side, int rows,
                     const Launch& L) {
  if (!hc_read4_takes<WRITE>(d, a, b, side)) {
    if (a.codes) throw std::logic_error("flyx-cuda: a hyper-connection read's per-row INT8 rows, not taken");
    return false;
  }
  auto launch = [&](auto has_side, auto stage) {
    constexpr bool SIDE = decltype(has_side)::value;
    constexpr HcStage STAGE = decltype(stage)::value;
    auto run = [&](auto kernel, int threads) { launch_dependent(kernel, dim3(rows), dim3(threads), L, d, a, b); };
    // three units a thread; 8192 values: four, and fewer streams in flight (its registers)
    if (d.n <= 3072) run(k_hc_read4<WRITE, SIDE, STAGE, 2, 3, 3>, 256);
    else if (d.n <= 6144) run(k_hc_read4<WRITE, SIDE, STAGE, 4, 3, 3>, 512);
    else run(k_hc_read4<WRITE, SIDE, STAGE, 4, 4, 2>, 512);
  };
  auto staged = [&](auto has_side) {
    if (a.codes) launch(has_side, std::integral_constant<HcStage, HcStage::Row>{});
    else if (!a.stage) launch(has_side, std::integral_constant<HcStage, HcStage::None>{});
    else if (a.o.q8) launch(has_side, std::integral_constant<HcStage, HcStage::Q8>{});
    else launch(has_side, std::integral_constant<HcStage, HcStage::Parts>{});
  };
  if constexpr (!WRITE)
    if (side) return staged(std::true_type{}), true;
  return staged(std::false_type{}), true;
}

HcReadArgs hc_read_args(const HcRead& d, int rows, int n, const Launch& L, const char* what) {
  if (!d.w || (!d.out && !d.stage && !d.i8_row))
    throw std::runtime_error(std::string(what) + ": a read without weights or rows");
  if (d.stage && d.i8_row) throw std::runtime_error(std::string(what) + ": a read staged both ways");
  if (d.stage && d.q8 && n % 32) throw std::runtime_error(std::string(what) + ": 8-bit staging needs hidden % 32 == 0");
  HcReadArgs a;
  a.w = d.w;
  a.norm_w = d.norm_w;
  a.offset = d.offset;
  a.eps = d.eps;
  a.out = d.out;
  a.ld_out = d.ld_out;
  a.stage = d.stage;
  if (d.stage) a.o = split_out(L, rows, n, d.q8);
  if (d.i8_row) a.codes = L.scratch->q8, a.row_scale = L.scratch->row_scale;
  return a;
}
HcReadArgs hc_side_args(const HcRead* side, int rows, int n, const Launch& L, const char* what) {
  if (!side) return HcReadArgs{};
  HcRead s = *side;
  s.stage = s.i8_row = false;  // the side rows' reader (an MoE's routed experts) stages them itself
  return hc_read_args(s, rows, n, L, what);
}

}  // namespace

void hc_read(const float* wide, int rows, int streams, int hidden, const HcRead& main, const HcRead* side,
             const Launch& L) {
  if (rows <= 0 || hidden <= 0) return;
  if (streams < 1) throw std::runtime_error("hc_read: no streams");
  const HcReadArgs a = hc_read_args(main, rows, hidden, L, "hc_read");
  const HcReadArgs b = hc_side_args(side, rows, hidden, L, "hc_read (side)");
  HcStreams d;
  d.wide = const_cast<float*>(wide);  // read alone
  d.streams = streams;
  d.n = hidden;
  if (launch_hc_read4<false>(d, a, b, side != nullptr, rows, L)) return;
  if (side) launch_dependent(k_hc_read<true>, dim3(rows), dim3(512), L, wide, streams, hidden, a, b);
  else launch_dependent(k_hc_read<false>, dim3(rows), dim3(512), L, wide, streams, hidden, a, b);
}

bool hc_read_i8_row_takes(const float* wide, const float* x, int ldx, int hidden, const HcRead& main,
                          const HcRead* side, const Launch& L) {
  if (!main.i8_row || !L.scratch || !L.scratch->q8 || !L.scratch->row_scale) return false;
  const HcReadArgs a = hc_read_args(main, 1, hidden, L, "hc_read"), b = hc_side_args(side, 1, hidden, L, "hc_read");
  const HcStreams d{const_cast<float*>(wide), 1, hidden, x, ldx, nullptr, nullptr};
  return x ? hc_read4_takes<true>(d, a, b, side != nullptr) : hc_read4_takes<false>(d, a, b, side != nullptr);
}

void hc_write(float* wide, const float* x, int ldx, const float* w, const float* r, int rows, int streams, int hidden,
              cudaStream_t st, const Launch* L) {
  if (rows <= 0 || hidden <= 0 || streams <= 0) return;
  const bool fours = hidden % 4 == 0 && ldx % 4 == 0 && norm_aligned(wide, 16) && norm_aligned(x, 16);
  for (int at = 0; at < rows;) {
    const int count = std::min(rows - at, kMaxGridY);
    float* X = wide + size_t(at) * streams * hidden;
    const float* row = x + size_t(at) * ldx;
    if (fours)
      launch_dependent_if(L && opts(*L).pdl, k_hc_write4, dim3(ceil_div(hidden, 1024), count), dim3(256), 0, -1, st, X,
                          row, ldx, w, r, streams, hidden);
    else
      k_hc_write<<<dim3(ceil_div(hidden, 256), count), 256, 0, st>>>(X, row, ldx, w, r, streams, hidden);
    at += count;
  }
}

bool hc_write_read(float* wide, const float* x, int ldx, const float* w, const float* r, int rows, int streams,
                   int hidden, const HcRead& main, const HcRead* side, const Launch& L) {
  if (hidden > kNormCache * 512 || streams < 1) return false;
  if (rows <= 0 || hidden <= 0) return true;
  const HcReadArgs a = hc_read_args(main, rows, hidden, L, "hc_write_read");
  const HcReadArgs b = hc_side_args(side, rows, hidden, L, "hc_write_read (side)");
  const HcStreams d{wide, streams, hidden, x, ldx, w, r};
  if (launch_hc_read4<true>(d, a, b, side != nullptr, rows, L)) return true;
  if (side)
    launch_dependent(k_hc_write_read<true>, dim3(rows), dim3(512), L, wide, x, ldx, w, r, streams, hidden, a, b);
  else
    launch_dependent(k_hc_write_read<false>, dim3(rows), dim3(512), L, wide, x, ldx, w, r, streams, hidden, a, b);
  return true;
}
}  // namespace flyx::cuda
