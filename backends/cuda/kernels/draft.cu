// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Drafting kernels: MTP inputs and hidden ring, the DFlash2 grouped convs, selector walk and tree, context K/V.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include "backends/cuda/kernels/attn_prep.cuh"
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/draft.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/norm.cuh"
#include "ops/draft/ref.h"
#include "ops/sampling/sampling.h"

namespace flyx::cuda {
namespace {

inline int pow2_shift(int v) {
  if (v <= 0 || (v & (v - 1)) != 0) return -1;
  int s = 0;
  while ((1 << s) < v) ++s;
  return s;
}

__global__ void k_grouped_conv(const float* x, int ldx, const float* delta, int ld_delta,
                               const float* __restrict__ base, int H, int taps, int group, int group_shift, float* y,
                               int ldy, int accumulate) {
  pdl_trigger();
  const int r = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= H) return;
  const int G = H / group;
  const int g = group_shift >= 0 ? (c >> group_shift) : (c / group);
  const int ntaps = r + 1 < taps ? r + 1 : taps;
  const float* dr = delta + size_t(r) * ld_delta + g;
  float acc = 0.f;
  for (int t = 0; t < ntaps; ++t)
    acc = __fmaf_rn(__fadd_rn(base[size_t(t) * H + c], dr[size_t(t) * G]), x[size_t(r - t) * ldx + c], acc);
  float* dst = y + size_t(r) * ldy + c;
  *dst = accumulate ? __fadd_rn(*dst, acc) : acc;
}

template <int VEC = 1>
__global__ void k_grouped_conv_split(const float* x, int ldx, const float* delta, int ld_delta,
                                     const float* __restrict__ base, int H, int taps, int group, int group_shift,
                                     Out out) {
  const int r = blockIdx.y;
  const int c = VEC * (blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= H) return;
  const int G = H / group;
  const int g = group_shift >= 0 ? (c >> group_shift) : (c / group);
  const int ntaps = r + 1 < taps ? r + 1 : taps;
  if constexpr (VEC == 2) {
    // Preload static base tap weights ahead of pdl_wait() during PDL overlap with the preceding GEMM.
    const float2 b0 = ntaps >= 1 ? *reinterpret_cast<const float2*>(base + c) : make_float2(0.f, 0.f);
    const float2 b1 = ntaps >= 2 ? *reinterpret_cast<const float2*>(base + size_t(H) + c) : make_float2(0.f, 0.f);
    pdl_wait();
    pdl_trigger();
    const float* dr = delta + size_t(r) * ld_delta + g;
    float a0 = 0.f, a1 = 0.f;
    if (ntaps >= 1) {
      const float d0 = dr[0];
      const float2 x0 = *reinterpret_cast<const float2*>(x + size_t(r) * ldx + c);
      a0 = __fmaf_rn(__fadd_rn(b0.x, d0), x0.x, a0);
      a1 = __fmaf_rn(__fadd_rn(b0.y, d0), x0.y, a1);
    }
    if (ntaps >= 2) {
      const float d1 = dr[G];
      const float2 x1 = *reinterpret_cast<const float2*>(x + size_t(r - 1) * ldx + c);
      a0 = __fmaf_rn(__fadd_rn(b1.x, d1), x1.x, a0);
      a1 = __fmaf_rn(__fadd_rn(b1.y, d1), x1.y, a1);
    }
    for (int t = 2; t < ntaps; ++t) {
      const float dt = dr[size_t(t) * G];
      const float2 bt = *reinterpret_cast<const float2*>(base + size_t(t) * H + c);
      const float2 xt = *reinterpret_cast<const float2*>(x + size_t(r - t) * ldx + c);
      a0 = __fmaf_rn(__fadd_rn(bt.x, dt), xt.x, a0);
      a1 = __fmaf_rn(__fadd_rn(bt.y, dt), xt.y, a1);
    }
    const size_t at = size_t(r) * H + c;
    if (out.f32) {
      *reinterpret_cast<float2*>(out.f32 + at) = make_float2(a0, a1);
    } else if (out.hi) {
      if (out.mid) {
        uint32_t h, m, l;
        split3(a0, a1, &h, &m, &l);
        *reinterpret_cast<uint32_t*>(out.hi + at) = h;
        *reinterpret_cast<uint32_t*>(out.mid + at) = m;
        *reinterpret_cast<uint32_t*>(out.lo + at) = l;
      } else {
        *reinterpret_cast<uint32_t*>(out.hi + at) = pack_bf16(a0, a1);
      }
    } else {
      *reinterpret_cast<float2*>(out.y + at) = make_float2(a0, a1);
    }
    return;
  }
  const float b0 = ntaps >= 1 ? base[c] : 0.f;
  const float b1 = ntaps >= 2 ? base[size_t(H) + c] : 0.f;
  pdl_wait();
  pdl_trigger();
  const float* dr = delta + size_t(r) * ld_delta + g;
  float acc = 0.f;
  if (ntaps >= 1) acc = __fmaf_rn(__fadd_rn(b0, dr[0]), x[size_t(r) * ldx + c], acc);
  if (ntaps >= 2) acc = __fmaf_rn(__fadd_rn(b1, dr[G]), x[size_t(r - 1) * ldx + c], acc);
  for (int t = 2; t < ntaps; ++t)
    acc = __fmaf_rn(__fadd_rn(base[size_t(t) * H + c], dr[size_t(t) * G]), x[size_t(r - t) * ldx + c], acc);
  if (out.q8) {
    put_q8(out, r, c >> 5, acc);
  } else {
    const size_t at = size_t(r) * H + c;
    put(out, at, at, acc);
  }
}

// Fused DFlash2 post-attention / post-MLP accumulating grouped_conv + downstream RMSNorm (+ optional GEMM staging):
// updates residual y[r, :] += conv(x)[r, :] for all r in [0, rows), and for r in [norm_from, norm_from + norm_rows)
// computes RMSNorm in k_rmsnorm's exact 512-lane kNormCache + block512_sum order directly from registers (zero DRAM
// re-read of y), writing row out_r = r - norm_from to Out o (float32 norm_y, or split/q8 staging with optional o.also).
// Static weights (norm_w with norm_offset pre-added, plus the first two conv base taps) are preloaded ahead of
// pdl_wait(); VEC == 4 (128 threads, float4, CACHE == 8, H <= 4096) and VEC == 2 (256 threads, float2, CACHE == 16)
// keep <= ~158 regs/thread (zero spills) and match grouped_conv(accumulate=true) + rmsnorm/rmsnorm_split bit-for-bit.
template <NormStage STAGE, int VEC, int CACHE>
__global__ void __launch_bounds__(512 / VEC, VEC == 4 ? 2 : 1)
k_grouped_conv_add_rmsnorm(const float* x, int ldx, const float* delta, int ld_delta, const float* __restrict__ base,
                           int H, int taps, int group, int group_shift, float* y, int ldy,
                           const float* __restrict__ norm_w, float norm_offset, float norm_eps, int norm_from,
                           int norm_rows, Out o, int ld_norm) {
  const int r = int(blockIdx.x);
  const int tid = int(threadIdx.x);
  const int G = H / group;
  const int ntaps = r + 1 < taps ? r + 1 : taps;
  const bool do_norm = r >= norm_from && r < norm_from + norm_rows;

  if constexpr (VEC == 4) {
    __shared__ float sh[16];
    const int base_off = 4 * tid;
    float4 ng[CACHE], b0[CACHE], b1[CACHE];
    if (do_norm) {
#pragma unroll
      for (int u = 0; u < CACHE; ++u) {
        const int c = base_off + u * 512;
        if (c < H) {
          const float4 nw = *reinterpret_cast<const float4*>(norm_w + c);
          ng[u] = make_float4(__fadd_rn(norm_offset, nw.x), __fadd_rn(norm_offset, nw.y),
                              __fadd_rn(norm_offset, nw.z), __fadd_rn(norm_offset, nw.w));
        }
      }
    }
    if (ntaps >= 1) {
#pragma unroll
      for (int u = 0; u < CACHE; ++u) {
        const int c = base_off + u * 512;
        if (c < H) b0[u] = *reinterpret_cast<const float4*>(base + c);
      }
    }
    if (ntaps >= 2) {
#pragma unroll
      for (int u = 0; u < CACHE; ++u) {
        const int c = base_off + u * 512;
        if (c < H) b1[u] = *reinterpret_cast<const float4*>(base + size_t(H) + c);
      }
    }
    pdl_wait();
    pdl_trigger();

    float* yr = y + size_t(r) * ldy;
    const float* delta_r = delta + size_t(r) * ld_delta;
    const float* x_r0 = x + size_t(r) * ldx;
    const float* x_r1 = ntaps >= 2 ? (x + size_t(r - 1) * ldx) : nullptr;
    float4 xv[CACHE];

#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      const int c = base_off + u * 512;
      if (c < H) {
        const int g = group_shift >= 0 ? (c >> group_shift) : (c / group);
        const float* dr = delta_r + g;
        const float4 yv = *reinterpret_cast<const float4*>(yr + c);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        if (ntaps >= 1) {
          const float d0 = dr[0];
          const float4 x0 = *reinterpret_cast<const float4*>(x_r0 + c);
          a0 = __fmaf_rn(__fadd_rn(b0[u].x, d0), x0.x, a0);
          a1 = __fmaf_rn(__fadd_rn(b0[u].y, d0), x0.y, a1);
          a2 = __fmaf_rn(__fadd_rn(b0[u].z, d0), x0.z, a2);
          a3 = __fmaf_rn(__fadd_rn(b0[u].w, d0), x0.w, a3);
        }
        if (ntaps >= 2) {
          const float d1 = dr[G];
          const float4 x1 = *reinterpret_cast<const float4*>(x_r1 + c);
          a0 = __fmaf_rn(__fadd_rn(b1[u].x, d1), x1.x, a0);
          a1 = __fmaf_rn(__fadd_rn(b1[u].y, d1), x1.y, a1);
          a2 = __fmaf_rn(__fadd_rn(b1[u].z, d1), x1.z, a2);
          a3 = __fmaf_rn(__fadd_rn(b1[u].w, d1), x1.w, a3);
        }
        for (int t = 2; t < ntaps; ++t) {
          const float dt = dr[size_t(t) * G];
          const float4 bt = *reinterpret_cast<const float4*>(base + size_t(t) * H + c);
          const float4 xt = *reinterpret_cast<const float4*>(x + size_t(r - t) * ldx + c);
          a0 = __fmaf_rn(__fadd_rn(bt.x, dt), xt.x, a0);
          a1 = __fmaf_rn(__fadd_rn(bt.y, dt), xt.y, a1);
          a2 = __fmaf_rn(__fadd_rn(bt.z, dt), xt.z, a2);
          a3 = __fmaf_rn(__fadd_rn(bt.w, dt), xt.w, a3);
        }
        const float4 v = make_float4(__fadd_rn(yv.x, a0), __fadd_rn(yv.y, a1), __fadd_rn(yv.z, a2), __fadd_rn(yv.w, a3));
        *reinterpret_cast<float4*>(yr + c) = v;
        xv[u] = v;
      }
    }
    if (!do_norm) return;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      if (base_off + u * 512 < H) {
        s0 = __fmaf_rn(xv[u].x, xv[u].x, s0);
        s1 = __fmaf_rn(xv[u].y, xv[u].y, s1);
        s2 = __fmaf_rn(xv[u].z, xv[u].z, s2);
        s3 = __fmaf_rn(xv[u].w, xv[u].w, s3);
      }
    }
    const float inv = rsqrtf(block512_sum_from128(s0, s1, s2, s3, sh) / H + norm_eps);
    const int out_r = r - norm_from;
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      if (u * 512 < H) {
        const int c = base_off + u * 512;
        const bool active = c < H;
        float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
        if (active) {
          v0 = rms_value_gain(xv[u].x, inv, ng[u].x);
          v1 = rms_value_gain(xv[u].y, inv, ng[u].y);
          v2 = rms_value_gain(xv[u].z, inv, ng[u].z);
          v3 = rms_value_gain(xv[u].w, inv, ng[u].w);
        }
        store_norm_vec4<STAGE>(o, out_r, ld_norm, H, c, v0, v1, v2, v3, active);
      }
    }
    return;
  }

  if constexpr (VEC == 2) {
    __shared__ float sh[16];
    const int base_off = 2 * tid;
    float2 ng[CACHE], b0[CACHE], b1[CACHE];
    if (do_norm) {
#pragma unroll
      for (int u = 0; u < CACHE; ++u) {
        const int c = base_off + u * 512;
        if (c < H) {
          const float2 nw = *reinterpret_cast<const float2*>(norm_w + c);
          ng[u] = make_float2(__fadd_rn(norm_offset, nw.x), __fadd_rn(norm_offset, nw.y));
        }
      }
    }
    if (ntaps >= 1) {
#pragma unroll
      for (int u = 0; u < CACHE; ++u) {
        const int c = base_off + u * 512;
        if (c < H) b0[u] = *reinterpret_cast<const float2*>(base + c);
      }
    }
    if (ntaps >= 2) {
#pragma unroll
      for (int u = 0; u < CACHE; ++u) {
        const int c = base_off + u * 512;
        if (c < H) b1[u] = *reinterpret_cast<const float2*>(base + size_t(H) + c);
      }
    }
    pdl_wait();
    pdl_trigger();

    float* yr = y + size_t(r) * ldy;
    const float* delta_r = delta + size_t(r) * ld_delta;
    const float* x_r0 = x + size_t(r) * ldx;
    const float* x_r1 = ntaps >= 2 ? (x + size_t(r - 1) * ldx) : nullptr;
    float2 xv[CACHE];

#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      const int c = base_off + u * 512;
      if (c < H) {
        const int g = group_shift >= 0 ? (c >> group_shift) : (c / group);
        const float* dr = delta_r + g;
        const float2 yv = *reinterpret_cast<const float2*>(yr + c);
        float a0 = 0.f, a1 = 0.f;
        if (ntaps >= 1) {
          const float d0 = dr[0];
          const float2 x0 = *reinterpret_cast<const float2*>(x_r0 + c);
          a0 = __fmaf_rn(__fadd_rn(b0[u].x, d0), x0.x, a0);
          a1 = __fmaf_rn(__fadd_rn(b0[u].y, d0), x0.y, a1);
        }
        if (ntaps >= 2) {
          const float d1 = dr[G];
          const float2 x1 = *reinterpret_cast<const float2*>(x_r1 + c);
          a0 = __fmaf_rn(__fadd_rn(b1[u].x, d1), x1.x, a0);
          a1 = __fmaf_rn(__fadd_rn(b1[u].y, d1), x1.y, a1);
        }
        for (int t = 2; t < ntaps; ++t) {
          const float dt = dr[size_t(t) * G];
          const float2 bt = *reinterpret_cast<const float2*>(base + size_t(t) * H + c);
          const float2 xt = *reinterpret_cast<const float2*>(x + size_t(r - t) * ldx + c);
          a0 = __fmaf_rn(__fadd_rn(bt.x, dt), xt.x, a0);
          a1 = __fmaf_rn(__fadd_rn(bt.y, dt), xt.y, a1);
        }
        const float2 v = make_float2(__fadd_rn(yv.x, a0), __fadd_rn(yv.y, a1));
        *reinterpret_cast<float2*>(yr + c) = v;
        xv[u] = v;
      }
    }
    float s0 = 0.f, s1 = 0.f;
    if (do_norm) {
#pragma unroll
      for (int u = 0; u < CACHE; ++u) {
        if (base_off + u * 512 < H) {
          s0 = __fmaf_rn(xv[u].x, xv[u].x, s0);
          s1 = __fmaf_rn(xv[u].y, xv[u].y, s1);
        }
      }
    }
    for (int base_c = CACHE * 512; base_c < H; base_c += 512) {
      const int c = base_c + base_off;
      if (c < H) {
        const int g = group_shift >= 0 ? (c >> group_shift) : (c / group);
        const float* dr = delta_r + g;
        const float2 yv = *reinterpret_cast<const float2*>(yr + c);
        float a0 = 0.f, a1 = 0.f;
        for (int t = 0; t < ntaps; ++t) {
          const float dt = dr[size_t(t) * G];
          const float2 bt = *reinterpret_cast<const float2*>(base + size_t(t) * H + c);
          const float2 xt = *reinterpret_cast<const float2*>(x + size_t(r - t) * ldx + c);
          a0 = __fmaf_rn(__fadd_rn(bt.x, dt), xt.x, a0);
          a1 = __fmaf_rn(__fadd_rn(bt.y, dt), xt.y, a1);
        }
        const float2 v = make_float2(__fadd_rn(yv.x, a0), __fadd_rn(yv.y, a1));
        *reinterpret_cast<float2*>(yr + c) = v;
        if (do_norm) {
          s0 = __fmaf_rn(v.x, v.x, s0);
          s1 = __fmaf_rn(v.y, v.y, s1);
        }
      }
    }
    if (!do_norm) return;
    const float inv = rsqrtf(block512_sum_from256(s0, s1, sh) / H + norm_eps);
    const int out_r = r - norm_from;
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      if (u * 512 < H) {
        const int c = base_off + u * 512;
        const bool active = c < H;
        float v0 = 0.f, v1 = 0.f;
        if (active) {
          v0 = rms_value_gain(xv[u].x, inv, ng[u].x);
          v1 = rms_value_gain(xv[u].y, inv, ng[u].y);
        }
        store_norm_vec2<STAGE>(o, out_r, ld_norm, H, c, v0, v1, active);
      }
    }
    for (int base_c = CACHE * 512; base_c < H; base_c += 512) {
      const int c = base_c + base_off;
      const bool active = c < H;
      float v0 = 0.f, v1 = 0.f;
      if (active) {
        const float2 yv = *reinterpret_cast<const float2*>(yr + c);
        const float2 nw = *reinterpret_cast<const float2*>(norm_w + c);
        v0 = rms_value<true>(yv.x, inv, norm_offset, nw.x);
        v1 = rms_value<true>(yv.y, inv, norm_offset, nw.y);
      }
      store_norm_vec2<STAGE>(o, out_r, ld_norm, H, c, v0, v1, active);
    }
    return;
  }

  // Scalar 512-thread fallback (odd H/group or unaligned pointers): preloads norm_w and base[0] ahead of pdl_wait()
  // and runs at 1 CTA/SM (no 64-reg spill cap).
  float ng[kNormCache], b0[kNormCache];
  if (do_norm) {
#pragma unroll
    for (int u = 0; u < kNormCache; ++u) {
      const int c = tid + u * 512;
      if (c < H) ng[u] = __fadd_rn(norm_offset, norm_w[c]);
    }
  }
  if (ntaps >= 1) {
#pragma unroll
    for (int u = 0; u < kNormCache; ++u) {
      const int c = tid + u * 512;
      if (c < H) b0[u] = base[c];
    }
  }
  pdl_wait();
  pdl_trigger();

  float* yr = y + size_t(r) * ldy;
  const float* delta_r = delta + size_t(r) * ld_delta;
  float xv[kNormCache];
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int c = tid + u * 512;
    if (c < H) {
      const int g = group_shift >= 0 ? (c >> group_shift) : (c / group);
      const float* dr = delta_r + g;
      float acc = 0.f;
      if (ntaps >= 1) acc = __fmaf_rn(__fadd_rn(b0[u], dr[0]), x[size_t(r) * ldx + c], acc);
      for (int t = 1; t < ntaps; ++t)
        acc = __fmaf_rn(__fadd_rn(base[size_t(t) * H + c], dr[size_t(t) * G]), x[size_t(r - t) * ldx + c], acc);
      const float v = __fadd_rn(yr[c], acc);
      yr[c] = v;
      xv[u] = v;
    }
  }
  float ss = 0.f;
  if (do_norm) {
#pragma unroll
    for (int u = 0; u < kNormCache; ++u)
      if (tid + u * 512 < H) ss = __fmaf_rn(xv[u], xv[u], ss);
  }
  for (int c = tid + kNormCache * 512; c < H; c += 512) {
    const int g = group_shift >= 0 ? (c >> group_shift) : (c / group);
    const float* dr = delta_r + g;
    float acc = 0.f;
    for (int t = 0; t < ntaps; ++t)
      acc = __fmaf_rn(__fadd_rn(base[size_t(t) * H + c], dr[size_t(t) * G]), x[size_t(r - t) * ldx + c], acc);
    const float v = __fadd_rn(yr[c], acc);
    yr[c] = v;
    if (do_norm) ss = __fmaf_rn(v, v, ss);
  }
  if (!do_norm) return;
  const float inv = rsqrtf(block512_sum(ss) / H + norm_eps);
  const int out_r = r - norm_from;
  if (o.q8) {
#pragma unroll
    for (int u = 0; u < kNormCache; ++u) {
      const int c = tid + u * 512;
      if (c < H) put_q8<false, true>(o, out_r, c >> 5, rms_value_gain(xv[u], inv, ng[u]));
    }
    for (int c = tid + kNormCache * 512; c < H; c += 512)
      put_q8<false, true>(o, out_r, c >> 5, rms_value<true>(yr[c], inv, norm_offset, norm_w[c]));
    return;
  }
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int c = tid + u * 512;
    if (c < H)
      put<true>(o, size_t(out_r) * ld_norm + c, size_t(out_r) * H + c, rms_value_gain(xv[u], inv, ng[u]));
  }
  for (int c = tid + kNormCache * 512; c < H; c += 512)
    put<true>(o, size_t(out_r) * ld_norm + c, size_t(out_r) * H + c,
              rms_value<true>(yr[c], inv, norm_offset, norm_w[c]));
}

__device__ __forceinline__ float dflash2_score(float u, float e, float softcap, int softcap_mode) {
  if (softcap > 0.f) {
    return softcap_mode == FLYX_DFLASH2_SOFTCAP_AFTER ? softcap * tanhf((u + e) / softcap)
                                                      : softcap * tanhf(u / softcap) + e;
  }
  return u + e;
}

// Maximum selector rank cached per step in k_selector_walk's dynamic shared memory (32 KiB of bf16, fitting beside
// score[kWalkMax] inside every GPU's default 48 KiB shared-memory budget without opt-in). Larger ranks fall back to
// reading pred directly from global/host-mapped memory.
constexpr int kMaxSelPredSmem = 16384;

// One block of 32 * min(k, 32) threads: warp w scores candidates w, w + 32, ...; thread 0 takes the best (the first
// on ties).  Sampling (G's temperature > 0): the scores coupled to the target's noise (ops::coupled_draft_score).
__global__ void k_selector_walk(const DevParams* P, const int* cand, const float* unary, int k, const float* hid,
                                int rank, const bf16* pred, const bf16* succ, int width, const int* oracle,
                                int* drafts, float softcap, int softcap_mode, const DevGen* G, float* prob_out,
                                float* margin_out) {
  pdl_trigger();
  const float T = G ? G->temperature : 0.f;
  extern __shared__ __align__(16) unsigned char walk_smem[];
  bf16* s_pr = reinterpret_cast<bf16*>(walk_smem);
  const bool cache_pr = rank > 0 && rank <= kMaxSelPredSmem && pred != nullptr;
  __shared__ float score[kWalkMax];
  __shared__ int prev;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = blockDim.x >> 5;
  if (P->oracle_len > 0) {
    if (threadIdx.x < width) {
      const int pos = P->position + 1 + threadIdx.x;
      drafts[threadIdx.x] = pos < P->oracle_len ? oracle[pos] : 0;
      if (threadIdx.x < FLYX_MAX_ROWS) {
        if (prob_out) prob_out[threadIdx.x] = 0.f;
        if (margin_out) margin_out[threadIdx.x] = 0.f;
      }
    }
    return;
  }
  if (threadIdx.x == 0) prev = P->anchor;
  __syncthreads();
  for (int s = 0; s < width; ++s) {
    // rank 0 (no selector): the candidates' logits alone, no selector weights read.
    // Otherwise load pred[prev] once per step into shared memory so all warps reuse it without redundant DRAM/PCIe reads.
    const bf16* pr = rank ? pred + size_t(prev) * rank : nullptr;
    if (cache_pr) {
      for (int i = threadIdx.x; i < rank; i += blockDim.x) s_pr[i] = pr[i];
      __syncthreads();
      pr = s_pr;
    }
    const float* hs = rank ? hid + size_t(s) * rank : nullptr;
    for (int c = warp; c < k; c += warps) {
      const int cid = cand[s * k + c];
      const bf16* sc = rank ? succ + size_t(cid) * rank : nullptr;
      float e = 0.f;
      for (int i = lane; i < rank; i += 32) e += __bfloat162float(pr[i]) * hs[i] * __bfloat162float(sc[i]);
      e = warp_sum(e);
      if (lane == 0) {
        const float sc = dflash2_score(unary[s * k + c], e, softcap, softcap_mode);
        score[c] = T > 0.f ? ops::coupled_draft_score(sc, T, G->seed, int64_t(P->position) + 1 + s, cid) : sc;
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int best = 0;
      for (int c = 1; c < k; ++c)
        if (score[c] > score[best]) best = c;
      prev = cand[s * k + best];
      drafts[s] = prev;
      if ((prob_out || margin_out) && s < FLYX_MAX_ROWS) {
        const float s1 = score[best];
        float zsum = 0.f, s2 = -INFINITY;
        for (int c = 0; c < k; ++c) {
          zsum += expf(score[c] - s1);
          if (c != best && score[c] > s2) s2 = score[c];
        }
        if (prob_out) prob_out[s] = zsum > 0.f ? (1.f / zsum) : 0.f;
        if (margin_out) margin_out[s] = (k > 1 && isfinite(s2)) ? fmaxf(0.f, s1 - s2) : 12.f;
      }
    }
    __syncthreads();
  }
}

// k_selector_pairs' blocks a step past the first, its shared memory where it stages rows (in the default 48 KB), and
// k_selector_take's for the largest table (kWalkPairMax candidates, FLYX_MAX_ROWS steps) and its candidates.
constexpr int kWalkPairGroups = 4;
constexpr size_t kWalkPairStaged = 40 * 1024;
constexpr size_t kWalkTakeBytes = walk_pair_floats(kWalkPairMax) * sizeof(float) +
                                  size_t(FLYX_MAX_ROWS) * kWalkPairMax * sizeof(int);

// The selector's score of every candidate of a step after every candidate of the step before (after the anchor at step
// 0), k_selector_walk's for the one it takes, bit for bit: the same products summed by the same lanes in the same
// order (lane l: i = l, l + 32, ...; then warp_sum), dflash2_score, the coupling.  rank > 0.  grid (width, groups),
// block 32 k (warp c: candidate c): block (s, g) the candidates p in [g per, (g + 1) per) of step s - 1, into row
// 1 + (s - 1) k + p of pairs ([walk_pair_rows][k]; step 0: row 0, the anchor's).  stage: the block's pred rows, the
// step's succ rows and its hidden row in shared memory first, each read once by the block.
__global__ void k_selector_pairs(const DevParams* P, const int* cand, const float* unary, int k, const float* hid,
                                 int rank, const bf16* pred, const bf16* succ, float softcap, int softcap_mode,
                                 const DevGen* G, float* pairs, int per, int stage) {
  pdl_trigger();
  if (P->oracle_len > 0) return;  // the oracle's tokens: k_selector_take's
  const int s = blockIdx.x, p0 = s ? int(blockIdx.y) * per : 0, p1 = s ? min(k, p0 + per) : (blockIdx.y ? 0 : 1);
  if (p0 >= p1) return;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c = warp;
  const float T = G ? G->temperature : 0.f;
  extern __shared__ __align__(16) unsigned char pair_smem[];
  float* s_hs = reinterpret_cast<float*>(pair_smem);
  bf16* s_sc = reinterpret_cast<bf16*>(s_hs + rank);
  bf16* s_pr = s_sc + size_t(k) * rank;
  const float* hs = hid + size_t(s) * rank;
  if (stage) {
    for (int i = threadIdx.x; i < rank; i += blockDim.x) s_hs[i] = hs[i];
    for (int j = warp; j < k; j += blockDim.x >> 5) {
      const bf16* row = succ + size_t(cand[s * k + j]) * rank;
      for (int i = lane; i < rank; i += 32) s_sc[size_t(j) * rank + i] = row[i];
    }
    for (int p = p0 + warp; p < p1; p += blockDim.x >> 5) {
      const bf16* row = pred + size_t(s ? cand[(s - 1) * k + p] : P->anchor) * rank;
      for (int i = lane; i < rank; i += 32) s_pr[size_t(p - p0) * rank + i] = row[i];
    }
    __syncthreads();
    hs = s_hs;
  }
  const int cid = cand[s * k + c];
  const bf16* sc = stage ? s_sc + size_t(c) * rank : succ + size_t(cid) * rank;
  const float u = unary[s * k + c];
  for (int p = p0; p < p1; ++p) {
    const bf16* pr =
        stage ? s_pr + size_t(p - p0) * rank : pred + size_t(s ? cand[(s - 1) * k + p] : P->anchor) * rank;
    float e = 0.f;
    for (int i = lane; i < rank; i += 32) e += __bfloat162float(pr[i]) * hs[i] * __bfloat162float(sc[i]);
    e = warp_sum(e);
    if (lane == 0) {
      const float v = dflash2_score(u, e, softcap, softcap_mode);
      pairs[(s ? 1 + size_t(s - 1) * k + p : 0) * k + c] =
          T > 0.f ? ops::coupled_draft_score(v, T, G->seed, int64_t(P->position) + 1 + s, cid) : v;
    }
  }
}

// The walk over k_selector_pairs' scores: the table and the candidates in shared memory, then thread 0 takes each
// step's best, its probability and margin as k_selector_walk's thread 0 does, from the row of the one it took before.
__global__ void k_selector_take(const DevParams* P, const int* cand, int k, const float* pairs, int width,
                                const int* oracle, int* drafts, float* prob_out, float* margin_out) {
  pdl_trigger();
  if (P->oracle_len > 0) {
    if (threadIdx.x < width) {
      const int pos = P->position + 1 + threadIdx.x;
      drafts[threadIdx.x] = pos < P->oracle_len ? oracle[pos] : 0;
      if (threadIdx.x < FLYX_MAX_ROWS) {
        if (prob_out) prob_out[threadIdx.x] = 0.f;
        if (margin_out) margin_out[threadIdx.x] = 0.f;
      }
    }
    return;
  }
  extern __shared__ __align__(16) unsigned char take_smem[];
  const int n = int(walk_pair_rows(width, k)) * k;
  float* tab = reinterpret_cast<float*>(take_smem);
  int* s_cand = reinterpret_cast<int*>(tab + n);
  for (int i = threadIdx.x; i < n; i += blockDim.x) tab[i] = pairs[i];
  for (int i = threadIdx.x; i < width * k; i += blockDim.x) s_cand[i] = cand[i];
  __syncthreads();
  if (threadIdx.x != 0) return;
  const float* score = tab;
  for (int s = 0; s < width; ++s) {
    int best = 0;
    for (int c = 1; c < k; ++c)
      if (score[c] > score[best]) best = c;
    drafts[s] = s_cand[s * k + best];
    if ((prob_out || margin_out) && s < FLYX_MAX_ROWS) {
      const float s1 = score[best];
      float zsum = 0.f, s2 = -INFINITY;
      for (int c = 0; c < k; ++c) {
        zsum += expf(score[c] - s1);
        if (c != best && score[c] > s2) s2 = score[c];
      }
      if (prob_out) prob_out[s] = zsum > 0.f ? (1.f / zsum) : 0.f;
      if (margin_out) margin_out[s] = (k > 1 && isfinite(s2)) ? fmaxf(0.f, s1 - s2) : 12.f;
    }
    if (s + 1 < width) score = tab + (1 + size_t(s) * k + best) * k;
  }
}

__device__ __forceinline__ float tree_calib_a(const flyx_tree_calibration* calib, int d) {
  const int at_d = d < FLYX_MAX_ROWS - 1 ? d : FLYX_MAX_ROWS - 1;
  return calib ? fminf(fmaxf(calib->a[at_d], FLYX_TREE_SLOPE_MIN), FLYX_TREE_SLOPE_MAX) : 1.f;
}

__device__ __forceinline__ float tree_calib_b(const flyx_tree_calibration* calib, int d) {
  const int at_d = d < FLYX_MAX_ROWS - 1 ? d : FLYX_MAX_ROWS - 1;
  return calib ? fminf(fmaxf(calib->b[at_d], -FLYX_TREE_BIAS_MAX), FLYX_TREE_BIAS_MAX) : 0.f;
}

__device__ __forceinline__ float tree_edge_from_lq(float lq, float ca, float cb) {
  float edge = -INFINITY;
  if (lq > -INFINITY) {  // tree_edge: log sigmoid(a x + b), x = logit(q) (q = 1: +inf, the edge 0)
    const float y = ca * (lq - log1pf(-expf(lq))) + cb;
    edge = y < 0.f ? y - log1pf(expf(y)) : -log1pf(expf(-y));
  }
  return edge;
}

__device__ __forceinline__ void tree_write_chain_first(int width, const int* row_tok, const int* row_parent,
                                                       const int* row_depth, const float* row_q, int* order, int* at,
                                                       int* drafts, TreeRows* tree, float* prob_out,
                                                       float* margin_out) {
  // Chain first (best_first_tree): from the anchor down each node's first child taken, then the rest as taken.
  for (int r = 0; r <= width; ++r) at[r] = -1;
  int n_order = 0;
  order[n_order] = 0;
  at[0] = n_order++;
  for (int u = 0;;) {
    int next = -1;
    for (int r = 1; r <= width && next < 0; ++r)
      if (row_parent[r] == u && at[r] < 0) next = r;
    if (next < 0) break;
    order[n_order] = next;
    at[next] = n_order++;
    u = next;
  }
  for (int r = 1; r <= width; ++r)
    if (at[r] < 0) {
      order[n_order] = r;
      at[r] = n_order++;
    }
  // as set_tree writes a given tree
  tree->n = width + 1;
  tree->n_taken = 0;
  tree->depth[0] = 0;
  for (int j = 1; j <= width; ++j) {
    const int r = order[j], p = at[row_parent[r]], dj = row_depth[r];
    drafts[j - 1] = row_tok[r];
    if (prob_out) prob_out[j - 1] = row_q[r];
    if (margin_out) margin_out[j - 1] = 0.f;
    tree->depth[j] = dj;
    for (int d = 0; d < dj; ++d) tree->path[j][d] = tree->path[p][d];
    tree->path[j][dj] = static_cast<unsigned char>(j);
  }
}

// ops/draft/ref.h's best_first_tree on the selector's scores: each edge rated by the launch's calibration (calib, a
// device copy of flyx_tree_calibration; null: the identity), every draft the most valuable child not yet taken, then
// the rows put chain first, the tree written as the round reads it (TreeRows).  One block of 32 * min(k, 32) threads:
// warp w scores candidates w, w + 32, ... of the node being expanded (as k_selector_walk does, coupled to the target's
// noise when sampling), the block normalises them into edges, warp 0 picks the next node.  prob_out[i]: draft i's own
// edge probability (inverted from its edge; 0 for a duplicate), margin_out 0.  With the test's drafts
// (P->oracle_len), a chain of them.
__global__ void k_selector_tree(const DevParams* P, const int* cand, const float* unary, int k, const float* hid,
                                int rank, const bf16* pred, const bf16* succ, int width, int depths,
                                const int* oracle, int* drafts, TreeRows* tree, float softcap, int softcap_mode,
                                const DevGen* G, bool cache_pr, const flyx_tree_calibration* calib, float* prob_out,
                                float* margin_out) {
  pdl_trigger();
  constexpr int kRows = FLYX_MAX_ROWS;
  extern __shared__ float tree_smem[];
  // [kRows * k]: the edge from node n to its child c at n * k + c; -inf: none (a node at depth `depths` and a
  // duplicate keep their rows -inf), or taken.  A child's value is its parent's (row_val) plus its edge.
  float* val = tree_smem;
  float* score = tree_smem + kRows * k;             // [k]: the node being expanded, its candidates' pick scores
  bf16* s_pr = reinterpret_cast<bf16*>(score + k);  // [rank] when cache_pr: cached pred[row_tok[n]]
  __shared__ int row_tok[kRows], row_parent[kRows], row_depth[kRows], order[kRows], at[kRows];
  __shared__ float row_val[kRows], row_q[kRows];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = blockDim.x >> 5;
  for (int i = threadIdx.x; i < kRows * k; i += blockDim.x) val[i] = -INFINITY;
  for (int i = threadIdx.x; i < kRows * kRows; i += blockDim.x) tree->path[i / kRows][i % kRows] = 0;
  if (threadIdx.x == 0) {
    row_tok[0] = P->anchor;
    row_parent[0] = -1;
    row_depth[0] = 0;
    row_val[0] = 0.f;
    row_q[0] = 0.f;
  }
  __syncthreads();
  if (P->oracle_len > 0) {
    if (threadIdx.x == 0)
      for (int i = 0; i < width; ++i) {
        const int pos = P->position + 1 + i;
        row_tok[i + 1] = pos < P->oracle_len ? oracle[pos] : 0;
        row_parent[i + 1] = i;
        row_depth[i + 1] = i + 1;
        row_q[i + 1] = 0.f;
      }
  } else {
    const float T = G ? G->temperature : 0.f;
    for (int n = 0; n < width; ++n) {
      const int d = row_depth[n];
      if (d < depths && row_val[n] > -INFINITY) {  // node n's children: their edges over the node's k candidates
        const bf16* pr = rank ? pred + size_t(row_tok[n]) * rank : nullptr;
        if (cache_pr) {
          for (int i = threadIdx.x; i < rank; i += blockDim.x) s_pr[i] = pr[i];
          __syncthreads();
          pr = s_pr;
        }
        const float* hs = rank ? hid + size_t(d) * rank : nullptr;
        for (int c = warp; c < k; c += warps) {
          const int cid = cand[d * k + c];
          const bf16* sc = rank ? succ + size_t(cid) * rank : nullptr;
          float e = 0.f;
          for (int i = lane; i < rank; i += 32) e += __bfloat162float(pr[i]) * hs[i] * __bfloat162float(sc[i]);
          e = warp_sum(e);
          if (lane == 0) {
            const float v = dflash2_score(unary[d * k + c], e, softcap, softcap_mode);
            score[c] = T > 0.f ? ops::coupled_draft_score(v, T, G->seed, int64_t(P->position) + 1 + d, cid) : v;
          }
        }
        __syncthreads();
        float m = -INFINITY;
        for (int c = threadIdx.x; c < k; c += blockDim.x) m = fmaxf(m, score[c]);
        m = block_max(m);
        float z = 0.f;
        for (int c = threadIdx.x; c < k; c += blockDim.x) z += expf(score[c] - m);
        z = block_sum(z);
        const float ca = tree_calib_a(calib, d);
        const float cb = tree_calib_b(calib, d);
        const float lz = logf(z);
        for (int c = threadIdx.x; c < k; c += blockDim.x) {
          const float lq = score[c] - m - lz;
          val[n * k + c] = tree_edge_from_lq(lq, ca, cb);
        }
      }
      __syncthreads();
      if (warp == 0) {  // the most valuable child: ties to the lower index (the earlier node, the lower candidate)
        float bv = -INFINITY;
        int bi = -1;
        for (int u = 0; u <= n; ++u) {
          const float base = row_val[u];
          for (int c = lane; c < k; c += 32) {
            const int i = u * k + c;
            if (val[i] > -INFINITY && (bi < 0 || base + val[i] > bv)) bv = base + val[i], bi = i;
          }
        }
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
          const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
          if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) bv = ov, bi = oi;
        }
        if (lane == 0) {
          const int r = n + 1;
          if (bi < 0) {  // no child left: the anchor's first candidate again
            row_parent[r] = 0;
            row_tok[r] = cand[0];
            row_val[r] = -INFINITY;
            row_q[r] = 0.f;
          } else {
            const int u = bi / k, du = row_depth[u];
            const float ca = tree_calib_a(calib, du);
            const float cb = tree_calib_b(calib, du);
            // The edge's own probability back from its value: y = e - log(1 - e^e), x = (y - b) / a, q = sigmoid(x).
            const float e = val[bi], miss = -expm1f(e);
            const float x = ((miss > 0.f ? e - logf(miss) : INFINITY) - cb) / ca;
            row_parent[r] = u;
            row_tok[r] = cand[du * k + bi % k];
            row_val[r] = bv;
            row_q[r] = 1.f / (1.f + expf(-x));
            val[bi] = -INFINITY;
          }
          row_depth[r] = row_depth[row_parent[r]] + 1;
        }
      }
      __syncthreads();
    }
  }
  __syncthreads();
  if (threadIdx.x == 0)
    tree_write_chain_first(width, row_tok, row_parent, row_depth, row_q, order, at, drafts, tree, prob_out, margin_out);
}

// Stage 1 of the parallel selector tree: for every depth d in [0, eff_depths) and every candidate parent p of the
// depth before (the anchor at d == 0, or cand[(d - 1) * k + p] for p in [0, k) at d >= 1), precomputes the k
// calibrated edge values matching k_selector_tree bit for bit into pairs[(d ? 1 + (d - 1) * k + p : 0) * k + c].
// rank > 0, k <= kWalkPairMax.  grid (eff_depths, kWalkPairGroups), block 32 * k (warp c scores candidate c).
__global__ void __launch_bounds__(32 * kWalkPairMax)
    k_selector_tree_pairs(const DevParams* P, const int* cand, const float* unary, int k, const float* hid, int rank,
                          const bf16* pred, const bf16* succ, float softcap, int softcap_mode, const DevGen* G,
                          const flyx_tree_calibration* calib, float* pairs, int per, int stage) {
  pdl_trigger();
  if (P->oracle_len > 0) return;  // the oracle's chain: k_selector_tree_take's
  const int d = int(blockIdx.x);
  const int p0 = d ? int(blockIdx.y) * per : 0;
  const int p1 = d ? min(k, p0 + per) : (blockIdx.y ? 0 : 1);
  if (p0 >= p1) return;
  const int warp = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31), c = warp;
  const int warps = int(blockDim.x >> 5);
  const float T = G ? G->temperature : 0.f;
  const float ca = tree_calib_a(calib, d);
  const float cb = tree_calib_b(calib, d);
  __shared__ float s_score[kWalkPairMax];
  extern __shared__ __align__(16) unsigned char pair_smem[];
  float* s_hs = stage ? reinterpret_cast<float*>(pair_smem) : nullptr;
  bf16* s_sc = stage ? reinterpret_cast<bf16*>(s_hs + rank) : nullptr;
  bf16* s_pr = stage ? s_sc + size_t(k) * rank : nullptr;
  const float* hs = hid + size_t(d) * rank;
  if (stage) {
    for (int i = int(threadIdx.x); i < rank; i += int(blockDim.x)) s_hs[i] = hs[i];
    for (int j = warp; j < k; j += warps) {
      const bf16* row = succ + size_t(cand[d * k + j]) * rank;
      for (int i = lane; i < rank; i += 32) s_sc[size_t(j) * rank + i] = row[i];
    }
    for (int p = p0 + warp; p < p1; p += warps) {
      const bf16* row = pred + size_t(d ? cand[(d - 1) * k + p] : P->anchor) * rank;
      for (int i = lane; i < rank; i += 32) s_pr[size_t(p - p0) * rank + i] = row[i];
    }
    __syncthreads();
    hs = s_hs;
  }
  const int cid = cand[d * k + c];
  const bf16* sc = stage ? s_sc + size_t(c) * rank : succ + size_t(cid) * rank;
  const float u = unary[d * k + c];
  for (int p = p0; p < p1; ++p) {
    const bf16* pr =
        stage ? s_pr + size_t(p - p0) * rank : pred + size_t(d ? cand[(d - 1) * k + p] : P->anchor) * rank;
    float e = 0.f;
    for (int i = lane; i < rank; i += 32) e += __bfloat162float(pr[i]) * hs[i] * __bfloat162float(sc[i]);
    e = warp_sum(e);
    if (lane == 0) {
      const float v = dflash2_score(u, e, softcap, softcap_mode);
      s_score[c] = T > 0.f ? ops::coupled_draft_score(v, T, G->seed, int64_t(P->position) + 1 + d, cid) : v;
    }
    __syncthreads();
    const float sc_val = (warp == 0 && lane < k) ? s_score[lane] : -INFINITY;
    if (p + 1 < p1) __syncthreads();
    if (warp == 0) {
      // Exact k_selector_tree reduction order for k <= 32 (where blockDim.x = 32 * k, so only warp 0 holds candidate
      // scores and warps 1..k-1 contribute -INFINITY / +0.f).
      float m = lane < k ? fmaxf(-INFINITY, sc_val) : -INFINITY;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
      float z = 0.f;
      if (lane < k) z += expf(sc_val - m);
      z = warp_sum(z);
      const float lz = logf(z);
      if (lane < k) {
        const float lq = sc_val - m - lz;
        pairs[(d ? 1 + size_t(d - 1) * k + p : 0) * k + lane] = tree_edge_from_lq(lq, ca, cb);
      }
    }
  }
}

// Stage 2 of the parallel selector tree: loads the precomputed calibrated edge table (`pairs`) and candidates into
// shared memory across 256 threads, then warp 0 runs k_selector_tree's exact best-first expansion (each expanded node
// copying its k edges into its own val[n * k + c] row so duplicate-token siblings never alias), tie-breaking,
// edge-probability inversion, and chain-first TreeRows write.
__global__ void __launch_bounds__(256)
    k_selector_tree_take(const DevParams* P, const int* cand, int k, const float* pairs, int width, int eff_depths,
                         const int* oracle, int* drafts, TreeRows* tree, const flyx_tree_calibration* calib,
                         float* prob_out, float* margin_out) {
  pdl_trigger();
  constexpr int kRows = FLYX_MAX_ROWS;
  __shared__ int row_tok[kRows], row_parent[kRows], row_depth[kRows], row_cand_p[kRows], order[kRows], at[kRows];
  __shared__ float row_val[kRows], row_q[kRows];
  extern __shared__ __align__(16) unsigned char take_smem[];
  const int n_tab = int(walk_pair_rows(eff_depths, k)) * k;
  const int n_val = width * k;
  const int n_cand = eff_depths * k;
  float* tab = reinterpret_cast<float*>(take_smem);
  float* val = tab + n_tab;
  int* s_cand = reinterpret_cast<int*>(val + n_val);

  for (int i = int(threadIdx.x); i < kRows * kRows; i += int(blockDim.x)) tree->path[i / kRows][i % kRows] = 0;
  const bool is_oracle = P->oracle_len > 0;
  if (!is_oracle) {
    for (int i = int(threadIdx.x); i < n_tab; i += int(blockDim.x)) tab[i] = pairs[i];
    for (int i = int(threadIdx.x); i < n_val; i += int(blockDim.x)) val[i] = -INFINITY;
    for (int i = int(threadIdx.x); i < n_cand; i += int(blockDim.x)) s_cand[i] = cand[i];
  }
  if (threadIdx.x == 0) {
    row_tok[0] = P->anchor;
    row_parent[0] = -1;
    row_depth[0] = 0;
    row_cand_p[0] = 0;
    row_val[0] = 0.f;
    row_q[0] = 0.f;
  }
  __syncthreads();
  if (threadIdx.x >= 32u) return;

  const int lane = int(threadIdx.x);
  if (is_oracle) {
    if (lane == 0)
      for (int i = 0; i < width; ++i) {
        const int pos = P->position + 1 + i;
        row_tok[i + 1] = pos < P->oracle_len ? oracle[pos] : 0;
        row_parent[i + 1] = i;
        row_depth[i + 1] = i + 1;
        row_q[i + 1] = 0.f;
      }
  } else {
    for (int n = 0; n < width; ++n) {
      const int d = row_depth[n];
      if (d < eff_depths && row_val[n] > -INFINITY) {
        const int tab_row = d ? 1 + (d - 1) * k + row_cand_p[n] : 0;
        if (lane < k) val[n * k + lane] = tab[tab_row * k + lane];
      }
      __syncwarp();
      float bv = -INFINITY;
      int bi = -1;
      for (int u = 0; u <= n; ++u) {
        const float base = row_val[u];
        if (lane < k) {
          const int i = u * k + lane;
          if (val[i] > -INFINITY && (bi < 0 || base + val[i] > bv)) bv = base + val[i], bi = i;
        }
      }
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) bv = ov, bi = oi;
      }
      if (lane == 0) {
        const int r = n + 1;
        if (bi < 0) {  // no child left: the anchor's first candidate again
          row_parent[r] = 0;
          row_tok[r] = s_cand[0];
          row_cand_p[r] = 0;
          row_val[r] = -INFINITY;
          row_q[r] = 0.f;
        } else {
          const int u = bi / k, du = row_depth[u], p = bi % k;
          const float ca = tree_calib_a(calib, du);
          const float cb = tree_calib_b(calib, du);
          // The edge's own probability back from its value: y = e - log(1 - e^e), x = (y - b) / a, q = sigmoid(x).
          const float e = val[bi], miss = -expm1f(e);
          const float x = ((miss > 0.f ? e - logf(miss) : INFINITY) - cb) / ca;
          row_parent[r] = u;
          row_tok[r] = s_cand[du * k + p];
          row_cand_p[r] = p;
          row_val[r] = bv;
          row_q[r] = 1.f / (1.f + expf(-x));
          val[bi] = -INFINITY;
        }
        row_depth[r] = row_depth[row_parent[r]] + 1;
      }
      __syncwarp();
    }
  }
  if (lane == 0)
    tree_write_chain_first(width, row_tok, row_parent, row_depth, row_q, order, at, drafts, tree, prob_out, margin_out);
}

template <class TIn>
__global__ void k_tap_copy(const TIn* x, int H, float* feats, int ld, int slot) {
  pdl_trigger();
  for (int i = threadIdx.x; i < H; i += blockDim.x)
    feats[size_t(blockIdx.x) * ld + size_t(slot) * H + i] = in_value(x + size_t(blockIdx.x) * H + i);
}

struct TapPackPtrs {
  const float* p[kMaxPagedTaps];
};

// The kept taps' copies: a block of kTapThreads threads a chunk of kTapChunk values of a row.
constexpr int kTapThreads = 256, kTapChunk = 4096, kTapPer = kTapChunk / kTapThreads;

// Chunk blockIdx.y of a row's F values, src to dst: a thread's kTapPer loads all issued before its first store (the
// stores may meet the loads' memory, so the compiler would keep each load behind the store before it: a chain of
// kTapPer round trips to memory).
__device__ __forceinline__ void load_taps_chunk(const float* src, int F, float (&v)[kTapPer]) {
  const int i0 = int(blockIdx.y) * kTapChunk + int(threadIdx.x);
#pragma unroll
  for (int k = 0; k < kTapPer; ++k)
    if (i0 + k * kTapThreads < F) v[k] = src[i0 + k * kTapThreads];
}
__device__ __forceinline__ void store_taps_chunk(float* dst, int F, const float (&v)[kTapPer]) {
  const int i0 = int(blockIdx.y) * kTapChunk + int(threadIdx.x);
#pragma unroll
  for (int k = 0; k < kTapPer; ++k)
    if (i0 + k * kTapThreads < F) dst[i0 + k * kTapThreads] = v[k];
}

// grid (rows, F chunks of kTapChunk): round row r at position P->start + r into kept row (position % kept).  The row's
// values are read before P (taps holds the round's rows whatever P says).
__global__ void __launch_bounds__(kTapThreads)
    k_keep_taps(const float* taps, int ld, int F, const DevParams* P, float* kept, int kept_rows) {
  pdl_trigger();
  const int r = blockIdx.x;
  float v[kTapPer];
  load_taps_chunk(taps + size_t(r) * ld, F, v);
  if (P->noop) return;
  store_taps_chunk(kept + size_t((P->start + r) % kept_rows) * F, F, v);
}

// grid (rows, F chunks of kTapChunk): row r of out the kept taps of position P->position - back + r; zeros below
// P->context_end (a row the context step ran on, or none).
__global__ void __launch_bounds__(kTapThreads) k_kept_taps_rows(const float* kept, int kept_rows, int F,
                                                                const DevParams* P, int back, float* out, int ld_out) {
  pdl_trigger();
  const int r = blockIdx.x, pos = P->position - back + r;
  float v[kTapPer];
  if (pos < P->context_end) {
#pragma unroll
    for (int k = 0; k < kTapPer; ++k) v[k] = 0.f;
  } else {
    load_taps_chunk(kept + size_t(pos % kept_rows) * F, F, v);
  }
  store_taps_chunk(out + size_t(r) * ld_out, F, v);
}

__global__ void k_kept_context_end(DevParams* P, int leave) {
  pdl_trigger();
  P->context_end = max(P->context_end, P->position - leave);
}

__global__ void k_kept_context_below(DevParams* P, int pos) {
  pdl_trigger();
  P->context_end = min(P->context_end, pos);
}

__global__ void k_tap_pack_rows(TapPackPtrs taps, int n_taps, int row_offset, int H, float* __restrict__ out,
                                  int ld_out) {
  pdl_trigger();
  const int r = blockIdx.x;
  const int t = blockIdx.y;
  const float* src = taps.p[t] + size_t(row_offset + r) * H;
  float* dst = out + size_t(r) * ld_out + size_t(t) * H;
  for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = src[i];
}

__global__ void k_tap_hc_mean(const float* x, int H, int streams, float* feats, int ld, int slot) {
  pdl_trigger();
  const float* row = x + size_t(blockIdx.x) * size_t(streams) * H;
  float* dst = feats + size_t(blockIdx.x) * ld + size_t(slot) * H;
  const float inv = 1.f / float(streams);
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    float s = 0.f;
    for (int c = 0; c < streams; ++c) s += row[size_t(c) * H + i];
    dst[i] = s * inv;
  }
}

// A block's head of row r of kv (layer and head by blockIdx.x) into a sequence's caches: k_draft_ctx_kv's, and
// k_draft_ctx_kv_seqs' for its sequence (the same code in both kernels).  FP8 and NVFP4 match k_attn_prep bit-for-bit.
// Preloads static k_norms and rotary inverse frequencies ahead of pdl_wait(); kv and P are never const __restrict__
// and never read before pdl_wait() (numerics.md rule 5).
template <kv_storage::KvFormat F>
__device__ __forceinline__ void draft_ctx_kv_block(bool active, const float* kv, int ld,
                                                   const float* __restrict__ k_norms, float eps, double theta, int nkv,
                                                   int hd, const DevParams* P, int pos_sel, int skip_if_noop, void* dK,
                                                   void* dV, float* dKs, float* dVs, size_t layer_bytes,
                                                   size_t scale_layer_stride, const double* __restrict__ rope, int ring,
                                                   bool host_writes, int r) {
  extern __shared__ float sh[];
  const int layer = blockIdx.x / nkv, kh = blockIdx.x - layer * nkv, d = threadIdx.x;
  const int half = hd / 2, i = d < half ? d : d - half;
  const float knw = (active && k_norms) ? k_norms[layer * hd + d] : 0.f;
  const double freq = active ? (rope ? rope[i] : rope_inv(i, hd, theta)) : 0.0;
  pdl_wait();
  pdl_trigger();
  if (!active) return;
  if (skip_if_noop && P->noop) return;
  const int pos = (pos_sel == kPosStart ? P->start : P->position) + r;
  if (pos_sel == kPosKept && pos < P->context_end) return;  // (the whole block: pos is the row's)
  const float* row = kv + size_t(r) * ld + size_t(layer) * 2 * nkv * hd;
  const float v = row[kh * hd + d];
  const float inv = rsqrtf(block_sum(v * v) / hd + eps);
  const float nv = v * inv * knw;
  sh[d] = nv;
  __syncthreads();
  float c, s;
  rope_cs_inv(pos, freq, &c, &s);
  const float out = d < half ? nv * c - sh[d + half] * s : nv * c + sh[d - half] * s;
  const float vv = row[nkv * hd + kh * hd + d];
  const int cell = ring > 0 ? pos % ring : pos;
  uint8_t* const k_layer = static_cast<uint8_t*>(dK) + size_t(layer) * layer_bytes;
  uint8_t* const v_layer = static_cast<uint8_t*>(dV) + size_t(layer) * layer_bytes;
  if constexpr (F == kv_storage::KvFormat::fp8) {  // e4m3 with the row's scale amax / 448
    float amax[2] = {fabsf(out), fabsf(vv)};
    block_max_n(amax);
    const float ksc = amax[0] / 448.f, vsc = amax[1] / 448.f;
    const size_t at = (size_t(cell) * nkv + kh) * hd + d;
    k_layer[at] = ksc > 0.f ? __nv_cvt_float_to_fp8(out / ksc, __NV_SATFINITE, __NV_E4M3) : 0;
    v_layer[at] = vsc > 0.f ? __nv_cvt_float_to_fp8(vv / vsc, __NV_SATFINITE, __NV_E4M3) : 0;
    if (d == 0) {
      const size_t sat = size_t(layer) * scale_layer_stride + size_t(cell) * nkv + kh;
      dKs[sat] = ksc;
      dVs[sat] = vsc;
    }
  } else if constexpr (F == kv_storage::KvFormat::nvfp4) {  // packed 32-bit e2m1 codes + e4m3 per-16 scale + row inv
    const size_t pr = size_t(kv_storage::row_bytes(nkv, hd, kv_storage::KvFormat::nvfp4));
    uint8_t* const krow = k_layer + size_t(cell) * pr;
    uint8_t* const vrow = v_layer + size_t(cell) * pr;
    const size_t sat = size_t(layer) * scale_layer_stride + size_t(cell) * nkv + kh;
    attn_prep_kv_nvfp4(krow, vrow, dKs + sat, dVs + sat, nkv, hd, kh, d, out, vv);
  } else {
    const size_t at = (size_t(cell) * nkv + kh) * hd + d;
    reinterpret_cast<kv16*>(k_layer)[at] = kv16_of(out);
    reinterpret_cast<kv16*>(v_layer)[at] = kv16_of(vv);
  }
  if (host_writes) host_writes_done();
}

// grid (layers * nkv, rows); block hd.
template <kv_storage::KvFormat F>
__global__ void k_draft_ctx_kv(const float* kv, int ld, const float* __restrict__ k_norms, float eps, double theta,
                               int nkv, int hd, const DevParams* P, int pos_sel, int skip_if_noop, void* dK, void* dV,
                               float* dKs, float* dVs, size_t layer_bytes, size_t scale_layer_stride,
                               const double* __restrict__ rope, int ring, bool host_writes) {
  draft_ctx_kv_block<F>(true, kv, ld, k_norms, eps, theta, nkv, hd, P, pos_sel, skip_if_noop, dK, dV, dKs, dVs,
                        layer_bytes, scale_layer_stride, rope, ring, host_writes, blockIdx.y);
}

// grid (layers * nkv, a sequence's rows at most, sequences); block hd.  Row blockIdx.y of sequence blockIdx.z.
__global__ void k_draft_ctx_kv_seqs(const __grid_constant__ CtxKvSeqs t, const float* kv, int ld,
                                    const float* __restrict__ k_norms, float eps, double theta, int nkv, int hd,
                                    int pos_sel, int skip_if_noop, const double* __restrict__ rope) {
  const CtxKvSeq& q = t.e[blockIdx.z];
  const bool active = int(blockIdx.y) < q.rows;
  draft_ctx_kv_block<kv_storage::KvFormat::binary16>(
      active, kv + size_t(q.first) * ld, ld, k_norms, eps, theta, nkv, hd, q.P, pos_sel, skip_if_noop, q.dK, q.dV,
      nullptr, nullptr, q.layer_stride * sizeof(kv16), 0, rope, q.ring, false, blockIdx.y);
}

constexpr int kMtpThreads = 512;
constexpr int kMtpCache = 10;  // 512 * 10 = 5120: single-pass register cache covers hidden_dim up to 5120

__device__ __forceinline__ void mtp_gather_row(const bf16* e, const float* ef, const float* h, const float* we,
                                              const float* wh, float offset, float eps, int H, float* out) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const bool cached = H <= kMtpThreads * kMtpCache;
  float ev[kMtpCache], hv[kMtpCache], wev[kMtpCache], whv[kMtpCache];
  float se = 0.f, sh = 0.f;
  if (cached) {
#pragma unroll
    for (int i = 0; i < kMtpCache; ++i) {
      const int c = tid + i * kMtpThreads;
      const bool in = c < H;
      const float ei = in ? (e ? __bfloat162float(e[c]) : ef[c]) : 0.f;
      const float hi = in ? h[c] : 0.f;
      ev[i] = ei;
      hv[i] = hi;
      wev[i] = in ? we[c] : 0.f;
      whv[i] = in ? wh[c] : 0.f;
      se += ei * ei;
      sh += hi * hi;
    }
  } else {
    for (int c = tid; c < H; c += kMtpThreads) {
      const float ei = e ? __bfloat162float(e[c]) : ef[c], hi = h[c];
      se += ei * ei;
      sh += hi * hi;
    }
  }
  __shared__ float s_e[kMtpThreads / 32], s_h[kMtpThreads / 32];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    se += __shfl_xor_sync(0xffffffffu, se, o);
    sh += __shfl_xor_sync(0xffffffffu, sh, o);
  }
  if (lane == 0) {
    s_e[warp] = se;
    s_h[warp] = sh;
  }
  __syncthreads();
  float be = s_e[lane & 15], bh = s_h[lane & 15];
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) {
    be += __shfl_xor_sync(0xffffffffu, be, o);
    bh += __shfl_xor_sync(0xffffffffu, bh, o);
  }
  const float ie = rsqrtf(be / H + eps);
  const float ih = rsqrtf(bh / H + eps);
  if (cached) {
#pragma unroll
    for (int i = 0; i < kMtpCache; ++i) {
      const int c = tid + i * kMtpThreads;
      if (c < H) {
        out[c] = ev[i] * ie * (offset + wev[i]);
        out[H + c] = hv[i] * ih * (offset + whv[i]);
      }
    }
  } else {
    for (int c = tid; c < H; c += kMtpThreads) {
      out[c] = (e ? __bfloat162float(e[c]) : ef[c]) * ie * (offset + we[c]);
      out[H + c] = h[c] * ih * (offset + wh[c]);
    }
  }
}

// A block's row r of a sequence's rows, which are the rows from `first` on of h0, hn, emb and cat (tokens: the
// sequence's): k_mtp_gather's (first 0) and k_mtp_gather_seqs' for its sequence (the same code in both kernels).
__device__ __forceinline__ void mtp_gather_block(const DevParams* P, int pos_sel, int skip_if_noop, const float* h0,
                                                const float* hring, const float* hn, int ldh, const int* tokens,
                                                const bf16* E, const float* emb, const float* we, const float* wh,
                                                float offset, float eps, int H, float* cat, int first, int r) {
  if (skip_if_noop && P->noop) return;
  const int base = pos_sel == kPosStart ? P->start : P->position;
  const size_t row = size_t(first) + r;
  const float* h = r > 0 ? hn + (row - 1) * ldh
                 : h0    ? h0 + row * ldh
                         : hring + size_t(((base - 1) % kHring + kHring) % kHring) * H;
  const bf16* e = E ? E + size_t(tokens[r]) * H : nullptr;
  const float* ef = e ? nullptr : emb + row * H;
  mtp_gather_row(e, ef, h, we, wh, offset, eps, H, cat + row * 2 * H);
}

__global__ void __launch_bounds__(kMtpThreads) k_mtp_gather(const DevParams* P, int pos_sel, int skip_if_noop,
                                                             const float* h0, const float* hring, const float* hn,
                                                             int ldh, const int* tokens, const bf16* E,
                                                             const float* emb, const float* we, const float* wh,
                                                             float offset, float eps, int H, float* cat) {
  pdl_trigger();
  mtp_gather_block(P, pos_sel, skip_if_noop, h0, hring, hn, ldh, tokens, E, emb, we, wh, offset, eps, H, cat, 0,
                   blockIdx.x);
}

// grid (a sequence's rows at most, sequences).  Row blockIdx.x of sequence blockIdx.y.
__global__ void __launch_bounds__(kMtpThreads) k_mtp_gather_seqs(const __grid_constant__ GatherSeqs t, int pos_sel,
                                                                  int skip_if_noop, const float* h0, const float* hn,
                                                                  int ldh, const bf16* E, const float* emb,
                                                                  const float* we, const float* wh, float offset,
                                                                  float eps, int H, float* cat) {
  pdl_trigger();
  const GatherSeq& q = t.e[blockIdx.y];
  if (int(blockIdx.x) >= q.rows) return;
  mtp_gather_block(q.P, pos_sel, skip_if_noop, h0, q.hring, hn, ldh, q.tokens, E, emb, we, wh, offset, eps, H, cat,
                   q.first, blockIdx.x);
}

__global__ void __launch_bounds__(kMtpThreads) k_mtp_gather_hc(const DevParams* P, int pos_sel, int skip_if_noop,
                                                                const float* h0, const float* hring, const float* hn,
                                                                int ldh, const int* tokens, const bf16* E,
                                                                const float* emb, const float* we, const float* wh,
                                                                float offset, float eps, int H, int streams,
                                                                int row_offset, float* cat) {
  pdl_trigger();
  if (skip_if_noop && P->noop) return;
  const int local_r = blockIdx.x / streams, stream_c = blockIdx.x - local_r * streams;
  const int r = row_offset + local_r;
  const int base = pos_sel == kPosStart ? P->start : P->position;
  const int W = streams * H;
  const float* h_wide = r > 0 ? hn + size_t(r - 1) * ldh
                      : h0    ? h0
                              : hring + size_t(((base - 1) % kHring + kHring) % kHring) * W;
  const float* h = h_wide + size_t(stream_c) * H;
  const float* wh_c = wh + size_t(stream_c) * H;
  const bf16* e = E ? E + size_t(tokens[r]) * H : nullptr;
  const float* ef = e ? nullptr : emb + size_t(r) * H;
  mtp_gather_row(e, ef, h, we, wh_c, offset, eps, H, cat + size_t(blockIdx.x) * 2 * H);
}

// A block's row r of a sequence's `rows` rows of hn into its ring: k_hring_put's, and k_hring_put_seqs' for its
// sequence (the same code in both kernels).
__device__ __forceinline__ void hring_put_block(const DevParams* P, int pos_sel, int skip_if_noop, const float* hn,
                                                int ldh, int rows, float* hring, int H, int r) {
  if (skip_if_noop && P->noop) return;
  if (r < rows - kHring) return;  // only the last kHring rows land in the ring
  const int base = pos_sel == kPosStart ? P->start : P->position;
  float* dst = hring + size_t((base + r) % kHring) * H;
  for (int c = threadIdx.x; c < H; c += blockDim.x) dst[c] = hn[size_t(r) * ldh + c];
}

__global__ void k_hring_put(const DevParams* P, int pos_sel, int skip_if_noop, const float* hn, int ldh, int rows,
                            float* hring, int H) {
  pdl_trigger();
  hring_put_block(P, pos_sel, skip_if_noop, hn, ldh, rows, hring, H, blockIdx.x);
}

// grid (a sequence's rows at most, sequences).  Row blockIdx.x of sequence blockIdx.y.
__global__ void k_hring_put_seqs(const __grid_constant__ HringSeqs t, int pos_sel, int skip_if_noop, const float* hn,
                                 int ldh, int H) {
  pdl_trigger();
  const HringSeq& q = t.e[blockIdx.y];
  if (int(blockIdx.x) >= q.rows) return;
  hring_put_block(q.P, pos_sel, skip_if_noop, hn + size_t(q.first) * ldh, ldh, q.rows, q.hring, H, blockIdx.x);
}

// The hidden row 0 of mtp_gather reads (h0, else the ring's at base - 1) copied to out: k_pair_hidden's, and
// k_pair_hidden_seqs' for its sequence (the same code in both kernels).
__device__ __forceinline__ void pair_hidden_block(const DevParams* P, int pos_sel, const float* h0,
                                                 const float* hring, int H, float* out) {
  const int base = pos_sel == kPosStart ? P->start : P->position;
  const float* h = h0 ? h0 : hring + size_t(((base - 1) % kHring + kHring) % kHring) * H;
  for (int c = threadIdx.x; c < H; c += blockDim.x) out[c] = h[c];
}

__global__ void k_pair_hidden(const DevParams* P, int pos_sel, const float* h0, const float* hring, int H, float* out) {
  pdl_trigger();
  pair_hidden_block(P, pos_sel, h0, hring, H, out);
}

// grid (sequences).  Sequence blockIdx.x: its row `first` of h0 and of out.
__global__ void k_pair_hidden_seqs(const __grid_constant__ GatherSeqs t, int pos_sel, const float* h0, int ldh, int H,
                                   float* out) {
  pdl_trigger();
  const GatherSeq& q = t.e[blockIdx.x];
  if (q.rows < 1) return;
  pair_hidden_block(q.P, pos_sel, h0 ? h0 + size_t(q.first) * ldh : nullptr, q.hring, H, out + size_t(q.first) * H);
}

// A sequence's token of draft step `step` where its oracle gives one: k_mtp_oracle's, and k_mtp_oracle_seqs' for its
// sequence (the same code in both kernels).
__device__ __forceinline__ void mtp_oracle_one(const DevParams* P, const int* oracle, int step, int* mtok) {
  if (P->oracle_len <= 0) return;
  const int pos = P->position + 1 + step;
  mtok[step + 1] = pos < P->oracle_len ? oracle[pos] : 0;
}

__global__ void k_mtp_oracle(const DevParams* P, const int* oracle, int step, int* mtok) {
  pdl_trigger();
  mtp_oracle_one(P, oracle, step, mtok);
}

// grid (sequences), a thread a sequence.
__global__ void k_mtp_oracle_seqs(const __grid_constant__ ChooseSeqs t, int step) {
  pdl_trigger();
  const ChooseSeq& q = t.e[blockIdx.x];
  mtp_oracle_one(q.P, q.oracle, step, q.mtok);
}

// A sequence's token of draft step `step` from its candidates: k_mtp_choose's, and k_mtp_choose_seqs' for its
// sequence (the same code in both kernels).
__device__ __forceinline__ void mtp_choose_one(const DevParams* P, const DevGen* G, const int* reply_count,
                                              const int* cand, const float* val, int k, int vocab, int step,
                                              int* mtok) {
  // each candidate's count as the row verifying this draft counts it: the reply's and the round's drafts before it
  // (a candidate outside the vocabulary is none: draft_choice skips it)
  int count[ops::kMtpCands];
  const bool pen = G->presence != 0.f || G->frequency != 0.f;
  for (int c = 0; pen && c < k; ++c) {
    if (cand[c] < 0 || cand[c] >= vocab) continue;
    count[c] = reply_count[cand[c]];
    for (int j = 1; j <= step; ++j) count[c] += mtok[j] == cand[c];
  }
  mtok[step + 1] = ops::draft_choice(cand, val, pen ? count : nullptr, k, vocab, G->temperature, G->top_p, G->top_k,
                                     G->presence, G->frequency, G->seed, int64_t(P->position) + 1 + step);
}

__global__ void k_mtp_choose(const DevParams* P, const DevGen* G, const int* reply_count, const int* cand,
                             const float* val, int k, int vocab, int step, int* mtok) {
  pdl_trigger();
  mtp_choose_one(P, G, reply_count, cand, val, k, vocab, step, mtok);
}

// grid (sequences), a thread a sequence.
__global__ void k_mtp_choose_seqs(const __grid_constant__ ChooseSeqs t, int k, int vocab, int step) {
  pdl_trigger();
  const ChooseSeq& q = t.e[blockIdx.x];
  mtp_choose_one(q.P, q.G, q.reply_count, q.cand, q.val, k, vocab, step, q.mtok);
}

__global__ void k_given_drafts(const DevParams* P, const int* oracle, int width, int* drafts) {
  pdl_trigger();
  const int i = threadIdx.x;
  if (i >= width) return;
  const int pos = P->position + 1 + i;
  drafts[i] = pos < P->oracle_len ? oracle[pos] : 0;
}

// A thread's int of a copy of n: k_copy_ints', and k_copy_ints_seqs' for its sequence (the same code in both kernels).
__device__ __forceinline__ void copy_ints_block(const int* src, int* dst, int n) {
  if (int(threadIdx.x) < n) dst[threadIdx.x] = src[threadIdx.x];
}

__global__ void k_copy_ints(const int* src, int* dst, int n) {
  pdl_trigger();
  copy_ints_block(src, dst, n);
}

// grid (sequences).
__global__ void k_copy_ints_seqs(const __grid_constant__ IntsSeqs t) {
  pdl_trigger();
  const IntsSeq& q = t.e[blockIdx.x];
  copy_ints_block(q.src, q.dst, q.n);
}

}  // namespace

void mtp_gather(const DevParams* P, int pos_sel, bool skip_if_noop, const float* h0, const float* hring,
                const float* hn, int ldh, const int* tokens, const bf16* E, const float* emb, const float* we,
                const float* wh, float offset, float eps, int H, int rows, float* cat, cudaStream_t st,
                int streams, int row_offset) {
  if (streams > 1 || row_offset != 0)
    k_mtp_gather_hc<<<rows * streams, kMtpThreads, 0, st>>>(P, pos_sel, skip_if_noop, h0, hring, hn, ldh, tokens, E,
                                                            emb, we, wh, offset, eps, H, streams, row_offset, cat);
  else
    k_mtp_gather<<<rows, kMtpThreads, 0, st>>>(P, pos_sel, skip_if_noop, h0, hring, hn, ldh, tokens, E, emb, we, wh,
                                               offset, eps, H, cat);
}

void mtp_gather_seqs(const GatherSeq* seqs, int n, int pos_sel, bool skip_if_noop, const float* h0, const float* hn,
                     int ldh, const bf16* E, const float* emb, const float* we, const float* wh, float offset,
                     float eps, int H, float* cat, cudaStream_t st) {
  if (n < 1) return;
  if (n > kRoundSeqs)
    throw std::invalid_argument("mtp_gather_seqs: " + std::to_string(kRoundSeqs) + " sequences a launch at most");
  GatherSeqs t{};
  std::copy(seqs, seqs + n, t.e);
  int rows = 0;
  for (int i = 0; i < n; ++i) rows = std::max(rows, t.e[i].rows);
  if (rows > 0)
    k_mtp_gather_seqs<<<dim3(rows, n), kMtpThreads, 0, st>>>(t, pos_sel, skip_if_noop, h0, hn, ldh, E, emb, we, wh,
                                                             offset, eps, H, cat);
}

void hring_put(const DevParams* P, int pos_sel, bool skip_if_noop, const float* hn, int ldh, int rows, float* hring,
               int H, cudaStream_t st) {
  k_hring_put<<<rows, 256, 0, st>>>(P, pos_sel, skip_if_noop, hn, ldh, rows, hring, H);
}

void hring_put_seqs(const HringSeq* seqs, int n, int pos_sel, bool skip_if_noop, const float* hn, int ldh, int H,
                    cudaStream_t st) {
  if (n < 1) return;
  if (n > kRoundSeqs)
    throw std::invalid_argument("hring_put_seqs: " + std::to_string(kRoundSeqs) + " sequences a launch at most");
  HringSeqs t{};
  std::copy(seqs, seqs + n, t.e);
  int rows = 0;
  for (int i = 0; i < n; ++i) rows = std::max(rows, t.e[i].rows);
  if (rows > 0) k_hring_put_seqs<<<dim3(rows, n), 256, 0, st>>>(t, pos_sel, skip_if_noop, hn, ldh, H);
}

void pair_hidden(const DevParams* P, int pos_sel, const float* h0, const float* hring, int H, float* out,
                 cudaStream_t st) {
  k_pair_hidden<<<1, 512, 0, st>>>(P, pos_sel, h0, hring, H, out);
}

void pair_hidden_seqs(const GatherSeq* seqs, int n, int pos_sel, const float* h0, int ldh, int H, float* out,
                      cudaStream_t st) {
  if (n < 1) return;
  if (n > kRoundSeqs)
    throw std::invalid_argument("pair_hidden_seqs: " + std::to_string(kRoundSeqs) + " sequences a launch at most");
  GatherSeqs t{};
  std::copy(seqs, seqs + n, t.e);
  k_pair_hidden_seqs<<<n, 512, 0, st>>>(t, pos_sel, h0, ldh, H, out);
}

void mtp_oracle(const DevParams* P, const int* oracle, int step, int* mtok, cudaStream_t st) {
  k_mtp_oracle<<<1, 1, 0, st>>>(P, oracle, step, mtok);
}

void mtp_oracle_seqs(const ChooseSeq* seqs, int n, int step, cudaStream_t st) {
  if (n < 1) return;
  if (n > kRoundSeqs)
    throw std::invalid_argument("mtp_oracle_seqs: " + std::to_string(kRoundSeqs) + " sequences a launch at most");
  ChooseSeqs t{};
  std::copy(seqs, seqs + n, t.e);
  k_mtp_oracle_seqs<<<n, 1, 0, st>>>(t, step);
}

void mtp_choose(const DevParams* P, const DevGen* G, const int* reply_count, const int* cand, const float* val, int k,
                int vocab, int step, int* mtok, cudaStream_t st) {
  if (k < 1 || k > ops::kMtpCands || k > vocab) throw std::runtime_error("mtp_choose: candidates out of range");
  k_mtp_choose<<<1, 1, 0, st>>>(P, G, reply_count, cand, val, k, vocab, step, mtok);
}

void mtp_choose_seqs(const ChooseSeq* seqs, int n, int k, int vocab, int step, cudaStream_t st) {
  if (k < 1 || k > ops::kMtpCands || k > vocab) throw std::runtime_error("mtp_choose_seqs: candidates out of range");
  if (n < 1) return;
  if (n > kRoundSeqs)
    throw std::invalid_argument("mtp_choose_seqs: " + std::to_string(kRoundSeqs) + " sequences a launch at most");
  ChooseSeqs t{};
  std::copy(seqs, seqs + n, t.e);
  k_mtp_choose_seqs<<<n, 1, 0, st>>>(t, k, vocab, step);
}

__global__ void k_shift_params(const DevParams* P, DevParams* dst, int add) {
  pdl_trigger();
  *dst = *P;
  dst->position += add;
}

void shift_params(const DevParams* P, DevParams* dst, int add, cudaStream_t st) {
  k_shift_params<<<1, 1, 0, st>>>(P, dst, add);
}

void given_drafts(const DevParams* P, const int* oracle, int width, int* drafts, cudaStream_t st) {
  k_given_drafts<<<1, FLYX_MAX_WIDE_ROWS, 0, st>>>(P, oracle, width, drafts);  // a wide round's drafts too
}

void copy_ints(const int* src, int* dst, int n, cudaStream_t st) { k_copy_ints<<<1, 32, 0, st>>>(src, dst, n); }

void copy_ints_seqs(const IntsSeq* seqs, int n, cudaStream_t st) {
  if (n < 1) return;
  if (n > kRoundSeqs)
    throw std::invalid_argument("copy_ints_seqs: " + std::to_string(kRoundSeqs) + " sequences a launch at most");
  IntsSeqs t{};
  std::copy(seqs, seqs + n, t.e);
  k_copy_ints_seqs<<<n, 32, 0, st>>>(t);
}

void grouped_conv(const float* x, int ldx, const float* delta, int ld_delta, const float* base, int H, int taps,
                  int group, float* y, int ldy, int rows, bool accumulate, cudaStream_t st) {
  const int group_shift = pow2_shift(group);
  k_grouped_conv<<<dim3(ceil_div(H, 256), rows), 256, 0, st>>>(x, ldx, delta, ld_delta, base, H, taps, group,
                                                               group_shift, y, ldy, accumulate);
}

void grouped_conv_split(const float* x, int ldx, const float* delta, int ld_delta, const float* base, int H, int taps,
                        int group, int rows, const Launch& L, bool q8, bool hi_only) {
  if (rows <= 0) return;
  if (q8 && H % 32 != 0) throw std::runtime_error("grouped_conv_split: q8 requires H % 32 == 0");
  Out out = split_out(L, rows, H, q8);
  if (hi_only && rows <= 16 && !q8) {
    out.mid = nullptr;
    out.lo = nullptr;
  }
  const int group_shift = pow2_shift(group);
  const NormStage st = norm_stage_of(out);
  const bool vec2 = !q8 && (H & 1) == 0 && (group & 1) == 0 && (ldx & 1) == 0 && norm_aligned(x, 8) &&
                    norm_aligned(base, 8) && norm_out_aligned_vec2(out, st, H, H);
  if (vec2) {
    launch_dependent(k_grouped_conv_split<2>, dim3(ceil_div(H / 2, 256), rows), dim3(256), L, x, ldx, delta, ld_delta,
                     base, H, taps, group, group_shift, out);
  } else {
    launch_dependent(k_grouped_conv_split<1>, dim3(ceil_div(H, 256), rows), dim3(256), L, x, ldx, delta, ld_delta,
                     base, H, taps, group, group_shift, out);
  }
}

void grouped_conv_add_rmsnorm(const float* x, int ldx, const float* delta, int ld_delta, const float* base, int H,
                              int taps, int group, float* y, int ldy, int rows, const float* norm_w, float norm_offset,
                              float norm_eps, int norm_from, int norm_rows, float* norm_y, int ld_norm,
                              const Launch& L, bool stage, bool q8, bool hi_only) {
  if (rows <= 0) return;
  if (stage && q8 && H % 32 != 0) throw std::runtime_error("grouped_conv_add_rmsnorm: q8 requires H % 32 == 0");
  if (stage && norm_y && ld_norm != H)
    throw std::runtime_error("grouped_conv_add_rmsnorm: staged norm_y requires ld_norm == H");
  Out o{norm_y, nullptr, nullptr, nullptr};
  if (stage && norm_rows > 0) {
    o = split_out(L, norm_rows, H, q8);
    if (hi_only && norm_rows <= 16 && !q8) {
      o.mid = nullptr;
      o.lo = nullptr;
    }
    o.also = norm_y;
  }
  const int group_shift = pow2_shift(group);
  const NormStage st = norm_stage_of(o);
  auto dispatch = [&](auto vec_tag, auto cache_tag) {
    constexpr int V = decltype(vec_tag)::value;
    constexpr int C = decltype(cache_tag)::value;
    const dim3 block(512 / V);
    switch (st) {
      case NormStage::HiOnly:
        launch_dependent(k_grouped_conv_add_rmsnorm<NormStage::HiOnly, V, C>, dim3(rows), block, L, x, ldx, delta,
                         ld_delta, base, H, taps, group, group_shift, y, ldy, norm_w, norm_offset, norm_eps, norm_from,
                         norm_rows, o, ld_norm);
        break;
      case NormStage::Split3:
        launch_dependent(k_grouped_conv_add_rmsnorm<NormStage::Split3, V, C>, dim3(rows), block, L, x, ldx, delta,
                         ld_delta, base, H, taps, group, group_shift, y, ldy, norm_w, norm_offset, norm_eps, norm_from,
                         norm_rows, o, ld_norm);
        break;
      case NormStage::F32:
        launch_dependent(k_grouped_conv_add_rmsnorm<NormStage::F32, V, C>, dim3(rows), block, L, x, ldx, delta,
                         ld_delta, base, H, taps, group, group_shift, y, ldy, norm_w, norm_offset, norm_eps, norm_from,
                         norm_rows, o, ld_norm);
        break;
      case NormStage::Q8:
        launch_dependent(k_grouped_conv_add_rmsnorm<NormStage::Q8, V, C>, dim3(rows), block, L, x, ldx, delta, ld_delta,
                         base, H, taps, group, group_shift, y, ldy, norm_w, norm_offset, norm_eps, norm_from,
                         norm_rows, o, ld_norm);
        break;
      case NormStage::Plain:
        launch_dependent(k_grouped_conv_add_rmsnorm<NormStage::Plain, V, C>, dim3(rows), block, L, x, ldx, delta,
                         ld_delta, base, H, taps, group, group_shift, y, ldy, norm_w, norm_offset, norm_eps, norm_from,
                         norm_rows, o, ld_norm);
        break;
    }
  };
  if (H <= 8 * 512 && (group & 3) == 0 && (ldx & 3) == 0 && (ldy & 3) == 0 && norm_aligned(x, 16) &&
      norm_aligned(base, 16) && norm_aligned(y, 16) && (!norm_w || norm_aligned(norm_w, 16)) &&
      norm_out_aligned_vec4(o, st, ld_norm, H)) {
    dispatch(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{});
  } else if ((group & 1) == 0 && (ldx & 1) == 0 && (ldy & 1) == 0 && norm_aligned(x, 8) && norm_aligned(base, 8) &&
             norm_aligned(y, 8) && (!norm_w || norm_aligned(norm_w, 8)) && norm_out_aligned_vec2(o, st, ld_norm, H)) {
    dispatch(std::integral_constant<int, 2>{}, std::integral_constant<int, kNormCache>{});
  } else {
    launch_dependent(k_grouped_conv_add_rmsnorm<NormStage::Plain, 1, kNormCache>, dim3(rows), dim3(512), L, x, ldx,
                     delta, ld_delta, base, H, taps, group, group_shift, y, ldy, norm_w, norm_offset, norm_eps,
                     norm_from, norm_rows, o, ld_norm);
  }
}

void selector_walk(const DevParams* P, const int* cand, const float* unary, int k, const float* hid, int rank,
                   const bf16* pred, const bf16* succ, int width, const int* oracle, int* drafts, cudaStream_t st,
                   float softcap, int softcap_mode, const DevGen* G, float* prob_out, float* margin_out,
                   float* pairs) {
  if (k < 1 || k > kWalkMax || width < 1 || width > FLYX_MAX_WIDE_ROWS)
    throw std::runtime_error("selector_walk: candidates or width out of range");
  if (pairs && rank > 0 && k <= kWalkPairMax && width <= FLYX_MAX_ROWS) {
    // Every step's scores at once, a block a step (kWalkPairGroups of them past step 0: the candidates before split
    // among them), then the walk over them: k_selector_walk's drafts, probabilities and margins.
    const int per = (k + kWalkPairGroups - 1) / kWalkPairGroups;
    const size_t staged = size_t(rank) * sizeof(float) + size_t(k + per) * rank * sizeof(bf16);
    const bool stage = staged <= kWalkPairStaged;
    k_selector_pairs<<<dim3(width, kWalkPairGroups), 32 * k, stage ? staged : 0, st>>>(
        P, cand, unary, k, hid, rank, pred, succ, softcap, softcap_mode, G, pairs, per, int(stage));
    static const bool room = set_dynamic_smem(k_selector_take, kWalkTakeBytes);
    if (!room) throw std::runtime_error("selector_walk: no room for the walk's table");
    k_selector_take<<<1, 256, walk_pair_rows(width, k) * k * sizeof(float) + size_t(width) * k * sizeof(int), st>>>(
        P, cand, k, pairs, width, oracle, drafts, prob_out, margin_out);
    return;
  }
  const size_t smem = (rank > 0 && rank <= kMaxSelPredSmem && pred != nullptr) ? size_t(rank) * sizeof(bf16) : 0;
  k_selector_walk<<<1, 32 * std::min(k, 32), smem, st>>>(P, cand, unary, k, hid, rank, pred, succ, width, oracle,
                                                         drafts, softcap, softcap_mode, G, prob_out, margin_out);
}

namespace {

// The dynamic shared memory a tree of k candidates a position takes (kWalkMax: 69 KB), plus rank bf16s for caching
// pred[row_tok[n]] once per expansion when it fits in the device's opt-in room beside static shared memory.
size_t tree_shared_bytes(int k, int rank, bool has_pred, bool* cache_pr) {
  static const int room = optin_dynamic_smem(k_selector_tree);
  const size_t base = (size_t(FLYX_MAX_ROWS) + 1) * size_t(k) * sizeof(float);
  if (base > size_t(room)) throw std::runtime_error("selector_tree: the device takes no tree this wide");
  const size_t pr_bytes = (rank > 0 && has_pred) ? size_t(rank) * sizeof(bf16) : 0;
  if (pr_bytes > 0 && pr_bytes <= size_t(room) - base) {
    if (cache_pr) *cache_pr = true;
    return base + pr_bytes;
  }
  if (cache_pr) *cache_pr = false;
  return base;
}

}  // namespace

void selector_tree(const DevParams* P, const int* cand, const float* unary, int k, const float* hid, int rank,
                   const bf16* pred, const bf16* succ, int width, int depths, const int* oracle, int* drafts,
                   TreeRows* tree, cudaStream_t st, float softcap, int softcap_mode, const DevGen* G,
                   const flyx_tree_calibration* calib, float* prob_out, float* margin_out, float* pairs) {
  if (k < 1 || k > kWalkMax || width < 1 || width >= FLYX_MAX_ROWS)
    throw std::runtime_error("selector_tree: candidates or width out of range");
  if (pairs && rank > 0 && k <= kWalkPairMax && depths > 0) {
    // Every depth's calibrated edges after every parent of the depth before in parallel (kWalkPairGroups blocks per
    // depth past depth 0, reusing the session's walk_pairs buffer), then best-first expansion over them: identical
    // drafts, TreeRows, probabilities and margins to k_selector_tree bit for bit.
    const int eff_depths = std::min(depths, width);
    static const int take_room = optin_dynamic_smem(k_selector_tree_take);
    const size_t take_smem =
        (walk_pair_rows(eff_depths, k) * size_t(k) + size_t(width) * size_t(k)) * sizeof(float) +
        size_t(eff_depths) * size_t(k) * sizeof(int);
    if (take_smem <= size_t(take_room)) {
      const int per = (k + kWalkPairGroups - 1) / kWalkPairGroups;
      const size_t staged = size_t(rank) * sizeof(float) + size_t(k + per) * size_t(rank) * sizeof(bf16);
      const bool stage = staged <= kWalkPairStaged;
      k_selector_tree_pairs<<<dim3(unsigned(eff_depths), unsigned(kWalkPairGroups)), 32 * k, stage ? staged : 0, st>>>(
          P, cand, unary, k, hid, rank, pred, succ, softcap, softcap_mode, G, calib, pairs, per, int(stage));
      k_selector_tree_take<<<1, 256, take_smem, st>>>(P, cand, k, pairs, width, eff_depths, oracle, drafts, tree, calib,
                                                      prob_out, margin_out);
      return;
    }
  }
  bool cache_pr = false;
  const size_t smem = tree_shared_bytes(k, rank, pred != nullptr, &cache_pr);
  k_selector_tree<<<1, 32 * std::min(k, 32), smem, st>>>(P, cand, unary, k, hid, rank, pred, succ, width, depths,
                                                         oracle, drafts, tree, softcap, softcap_mode, G, cache_pr,
                                                         calib, prob_out, margin_out);
}

void tap_copy(const float* x, int H, float* feats, int ld_feats, int slot, int rows, cudaStream_t st, int streams) {
  if (streams > 1) k_tap_hc_mean<<<rows, 256, 0, st>>>(x, H, streams, feats, ld_feats, slot);
  else k_tap_copy<<<rows, 256, 0, st>>>(x, H, feats, ld_feats, slot);
}

void tap_copy(const bf16* x, int H, float* feats, int ld_feats, int slot, int rows, cudaStream_t st) {
  k_tap_copy<<<rows, 256, 0, st>>>(x, H, feats, ld_feats, slot);
}

void tap_pack_rows(const float* const* taps, int n_taps, int row_offset, int rows, int H, float* out, int ld_out,
                   cudaStream_t st) {
  if (rows <= 0 || n_taps <= 0 || H <= 0) return;
  if (n_taps > kMaxPagedTaps) throw std::runtime_error("tap_pack_rows: tap count out of range");
  TapPackPtrs pt{};
  for (int t = 0; t < n_taps; ++t) pt.p[t] = taps[t];
  k_tap_pack_rows<<<dim3(rows, n_taps), 256, 0, st>>>(pt, n_taps, row_offset, H, out, ld_out);
}

void keep_taps(const float* taps, int ld, int F, int rows, const DevParams* P, float* kept, int kept_rows,
               cudaStream_t st) {
  k_keep_taps<<<dim3(rows, ceil_div(F, kTapChunk)), kTapThreads, 0, st>>>(taps, ld, F, P, kept, kept_rows);
}

void kept_taps_rows(const float* kept, int kept_rows, int F, const DevParams* P, int back, int rows, float* out,
                    int ld_out, cudaStream_t st) {
  k_kept_taps_rows<<<dim3(rows, ceil_div(F, kTapChunk)), kTapThreads, 0, st>>>(kept, kept_rows, F, P, back, out,
                                                                                ld_out);
}

void kept_context_end(DevParams* P, int leave, cudaStream_t st) { k_kept_context_end<<<1, 1, 0, st>>>(P, leave); }

void kept_context_below(DevParams* P, int pos, cudaStream_t st) { k_kept_context_below<<<1, 1, 0, st>>>(P, pos); }

void draft_ctx_kv(const float* kv, int ld, const float* k_norms, float eps, double theta, int layers, int nkv, int hd,
                  int rows, const DevParams* P, int pos_sel, bool skip_if_noop, const DraftCtxCache& dst,
                  cudaStream_t st, const Launch* L) {
  if (rows <= 0 || layers <= 0 || nkv <= 0) return;
  const dim3 grid(layers * nkv, rows);
  const size_t smem = size_t(hd) * sizeof(float);
  const double* rope = rope_table(theta, hd);
  const bool dep = L && pdl_on(*L);
  if (dst.fmt != kv_storage::KvFormat::binary16) {
    if (!dst.ks || !dst.vs)
      throw std::invalid_argument("draft_ctx_kv: scaled KV cache requires k and v scale planes");
    if (hd < 32 || hd > 1024 || (hd % 32) != 0)
      throw std::invalid_argument("draft_ctx_kv: scaled KV cache requires head_dim in [32, 1024] and a multiple of 32");
  }
  switch (dst.fmt) {
    case kv_storage::KvFormat::binary16:
      launch_dependent_if(dep, k_draft_ctx_kv<kv_storage::KvFormat::binary16>, grid, dim3(hd), smem, -1, st, kv, ld,
                          k_norms, eps, theta, nkv, hd, P, pos_sel, int(skip_if_noop), dst.k, dst.v,
                          static_cast<float*>(nullptr), static_cast<float*>(nullptr), dst.layer_bytes, size_t(0), rope,
                          dst.ring, dst.host_writes);
      break;
    case kv_storage::KvFormat::fp8:
      launch_dependent_if(dep, k_draft_ctx_kv<kv_storage::KvFormat::fp8>, grid, dim3(hd), smem, -1, st, kv, ld, k_norms,
                          eps, theta, nkv, hd, P, pos_sel, int(skip_if_noop), dst.k, dst.v, dst.ks, dst.vs,
                          dst.layer_bytes, dst.scale_layer_stride, rope, dst.ring, dst.host_writes);
      break;
    case kv_storage::KvFormat::nvfp4:
      launch_dependent_if(dep, k_draft_ctx_kv<kv_storage::KvFormat::nvfp4>, grid, dim3(hd), smem, -1, st, kv, ld,
                          k_norms, eps, theta, nkv, hd, P, pos_sel, int(skip_if_noop), dst.k, dst.v, dst.ks, dst.vs,
                          dst.layer_bytes, dst.scale_layer_stride, rope, dst.ring, dst.host_writes);
      break;
    default: throw std::invalid_argument("draft_ctx_kv: unsupported KV format");
  }
}

void draft_ctx_kv(const float* kv, int ld, const float* k_norms, float eps, double theta, int layers, int nkv, int hd,
                  int rows, const DevParams* P, int pos_sel, bool skip_if_noop, kv16* dK, kv16* dV,
                  size_t layer_stride, cudaStream_t st, int ring, const Launch* L) {
  DraftCtxCache dst;
  dst.k = dK;
  dst.v = dV;
  dst.layer_bytes = layer_stride * sizeof(kv16);
  dst.ring = ring;
  dst.fmt = kv_storage::KvFormat::binary16;
  draft_ctx_kv(kv, ld, k_norms, eps, theta, layers, nkv, hd, rows, P, pos_sel, skip_if_noop, dst, st, L);
}

void draft_ctx_kv_seqs(const CtxKvSeq* seqs, int n, const float* kv, int ld, const float* k_norms, float eps,
                       double theta, int layers, int nkv, int hd, int pos_sel, bool skip_if_noop, cudaStream_t st,
                       const Launch* L) {
  if (n < 1) return;
  if (n > kRoundSeqs)
    throw std::invalid_argument("draft_ctx_kv_seqs: " + std::to_string(kRoundSeqs) + " sequences a launch at most");
  CtxKvSeqs t{};
  std::copy(seqs, seqs + n, t.e);
  int rows = 0;
  for (int i = 0; i < n; ++i) rows = std::max(rows, t.e[i].rows);
  if (rows > 0)
    launch_dependent_if(L && pdl_on(*L), k_draft_ctx_kv_seqs, dim3(layers * nkv, rows, n), dim3(hd),
                        size_t(hd) * sizeof(float), -1, st, t, kv, ld, k_norms, eps, theta, nkv, hd, pos_sel,
                        int(skip_if_noop), rope_table(theta, hd));
}

}  // namespace flyx::cuda
