// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Row-wise kernels: RMS norm, embedding, round rows, SwiGLU, residual add.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/situ_exact.h"
#include "backends/cuda/kernels/launchers/gemm_blocks.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/rows.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/norm.cuh"

namespace flyx::cuda {
namespace {

// ---- small elementwise / row kernels ------------------------------------------------------

// (rms_inv, a row's 1 / rms in the order every rmsnorm kernel takes: norm.cuh, which norm_nvfp4.cu shares.)

// Same 1 / rms order for spread round kernels (one output tile blockIdx.y per block): issues all kNormCache loads of
// xr in parallel while loading only this block's single weight element wi (no wasted weights, zero post-barrier reads).
__device__ __forceinline__ float rms_inv_spread(const float* xr, int n, float eps, int tile_y, int want_i,
                                                float* x_out) {
  float xv[kNormCache];
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = threadIdx.x + u * 512;
    if (i < n) xv[u] = xr[i];
  }
  float ss = 0.f, xi = 0.f;
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    if (threadIdx.x + u * 512 < n) {
      ss = __fmaf_rn(xv[u], xv[u], ss);
      if (u == tile_y) xi = xv[u];
    }
  }
  for (int i = threadIdx.x + kNormCache * 512; i < n; i += 512) {
    const float v = xr[i];
    ss = __fmaf_rn(v, v, ss);
    if (i == want_i) xi = v;
  }
  *x_out = xi;
  return rsqrtf(block512_sum(ss) / n + eps);
}

// 128-thread float4 form of rms_inv_spread: each thread loads 4 consecutive values per 512-element stripe (4x fewer
// LDG instructions, 4-warp barrier) and reduces in exact block512_sum order (bit-identical to rms_inv_spread).
__device__ __forceinline__ float rms_inv_spread_128(const float* xr, int n, float eps, int tile_y, float4* x_out) {
  const int base_off = 4 * int(threadIdx.x);
  float4 xv[kNormCache];
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = base_off + u * 512;
    if (i < n) xv[u] = *reinterpret_cast<const float4*>(xr + i);
  }
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  float4 xi = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    if (base_off + u * 512 < n) {
      const float4 v = xv[u];
      s0 = __fmaf_rn(v.x, v.x, s0);
      s1 = __fmaf_rn(v.y, v.y, s1);
      s2 = __fmaf_rn(v.z, v.z, s2);
      s3 = __fmaf_rn(v.w, v.w, s3);
      if (u == tile_y) xi = v;
    }
  }
  const int want_i = tile_y * 512 + base_off;
  for (int i = base_off + kNormCache * 512; i < n; i += 512) {
    const float4 v = *reinterpret_cast<const float4*>(xr + i);
    s0 = __fmaf_rn(v.x, v.x, s0);
    s1 = __fmaf_rn(v.y, v.y, s1);
    s2 = __fmaf_rn(v.z, v.z, s2);
    s3 = __fmaf_rn(v.w, v.w, s3);
    if (i == want_i) xi = v;
  }
  *x_out = xi;
  __shared__ float sh[16];
  return rsqrtf(block512_sum_from128(s0, s1, s2, s3, sh) / n + eps);
}

// RMSNorm, one block a row (rows > 16, bf16 rows, or float32 rows normed in place):
// - VEC == 4 (128 threads, float4 / uint2 bf16 loads, specialized NormStage output): 4x fewer memory transactions,
//   4-warp barrier, bit-identical block512_sum order via block512_sum_from128, zero register spills (<= 152 regs).
// - VEC == 1 (512 threads, scalar fallback for unaligned pointers or n % 4 != 0).
template <class TIn = float, NormStage STAGE = NormStage::Plain, int VEC = 1, int CACHE = kNormCache>
__global__ void __launch_bounds__(512 / VEC, VEC == 4 ? 2 : 1)
    k_rmsnorm(const TIn* x, int ldx, const float* w, float offset, float eps, Out o, int ldy, int n) {
  pdl_trigger();
  const int r = int(blockIdx.x);
  const TIn* xr = x + size_t(r) * ldx;
  if constexpr (VEC == 4) {
    __shared__ float sh[16];
    const int base_off = 4 * int(threadIdx.x);
    float4 xv[CACHE], wg[CACHE];
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      const int i = base_off + u * 512;
      if (i < n) {
        xv[u] = load_norm_vec4<TIn>(xr + i);
        const float4 wf = *reinterpret_cast<const float4*>(w + i);
        wg[u] = make_float4(__fadd_rn(offset, wf.x), __fadd_rn(offset, wf.y), __fadd_rn(offset, wf.z),
                            __fadd_rn(offset, wf.w));
      }
    }
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      if (base_off + u * 512 < n) {
        const float4 v = xv[u];
        s0 = __fmaf_rn(v.x, v.x, s0);
        s1 = __fmaf_rn(v.y, v.y, s1);
        s2 = __fmaf_rn(v.z, v.z, s2);
        s3 = __fmaf_rn(v.w, v.w, s3);
      }
    }
    if constexpr (CACHE == kNormCache) {
      for (int base = CACHE * 512; base < n; base += 512) {
        const int i = base + base_off;
        if (i < n) {
          const float4 v = load_norm_vec4<TIn>(xr + i);
          s0 = __fmaf_rn(v.x, v.x, s0);
          s1 = __fmaf_rn(v.y, v.y, s1);
          s2 = __fmaf_rn(v.z, v.z, s2);
          s3 = __fmaf_rn(v.w, v.w, s3);
        }
      }
    }
    const float inv = rsqrtf(block512_sum_from128(s0, s1, s2, s3, sh) / n + eps);
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      if (u * 512 < n) {
        const int i = base_off + u * 512;
        const bool active = i < n;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        if (active) {
          a0 = rms_value_gain(xv[u].x, inv, wg[u].x);
          a1 = rms_value_gain(xv[u].y, inv, wg[u].y);
          a2 = rms_value_gain(xv[u].z, inv, wg[u].z);
          a3 = rms_value_gain(xv[u].w, inv, wg[u].w);
        }
        store_norm_vec4<STAGE>(o, r, ldy, n, i, a0, a1, a2, a3, active);
      }
    }
    if constexpr (CACHE == kNormCache) {
      for (int base = CACHE * 512; base < n; base += 512) {
        const int i = base + base_off;
        const bool active = i < n;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        if (active) {
          const float4 v = load_norm_vec4<TIn>(xr + i);
          const float4 wf = *reinterpret_cast<const float4*>(w + i);
          a0 = rms_value<true>(v.x, inv, offset, wf.x);
          a1 = rms_value<true>(v.y, inv, offset, wf.y);
          a2 = rms_value<true>(v.z, inv, offset, wf.z);
          a3 = rms_value<true>(v.w, inv, offset, wf.w);
        }
        store_norm_vec4<STAGE>(o, r, ldy, n, i, a0, a1, a2, a3, active);
      }
    }
    return;
  }
  float xv[kNormCache], wv[kNormCache];
  const float inv = rms_inv(xr, w, n, eps, xv, wv);
  if (o.q8) {  // 8-bit rows (n % 32 == 0) of a prefill pass: a warp holds 32 consecutive values, one group
#pragma unroll
    for (int u = 0; u < kNormCache; ++u) {
      const int i = threadIdx.x + u * 512;
      if (i < n) put_q8<false, true>(o, r, i >> 5, rms_value<true>(xv[u], inv, offset, wv[u]));
    }
    for (int i = threadIdx.x + kNormCache * 512; i < n; i += 512)
      put_q8<false, true>(o, r, i >> 5, rms_value<true>(in_value(xr + i), inv, offset, w[i]));
    return;
  }
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = threadIdx.x + u * 512;
    if (i < n) put<true>(o, size_t(r) * ldy + i, size_t(r) * n + i, rms_value<true>(xv[u], inv, offset, wv[u]));
  }
  for (int i = threadIdx.x + kNormCache * 512; i < n; i += 512)
    put<true>(o, size_t(r) * ldy + i, size_t(r) * n + i, rms_value<true>(in_value(xr + i), inv, offset, w[i]));
}

// The same rows in 8 bits (n % 32 == 0) for a round's few rows: grid (rows, ceil(n / 512)).  Every block finds the
// row's 1 / rms as k_rmsnorm does, then each of its 16 groups of 32 values writes one Q8 group, so a round's one row
// is spread over the GPU (one block a row ran the 27B's 160 groups one after another: 5.4 us against 2.3).  A prefill
// pass's rows fill the GPU anyway, and there every block would read its row again: k_rmsnorm writes them.
// ALSO: what the same launch writes of the same values for a second reader of the row, which a kernel of its own
// staged from a float32 row before.  Split: the three bf16 parts a bf16 GEMM reads (an attention block's sink or
// dynamic-tap projection beside its packed ones).  Float: the float32 row itself (y, ldy: a sparse MoE's router), the
// 8-bit row then laid out as the expert GEMMs read theirs.
enum class Q8Also { None, Split, Float };
// (One function for the kernel of one input and the kernel of several: xr, the block's part of it as output row
// `row`.)
template <Q8Also ALSO>
__device__ __forceinline__ void rmsnorm_q8_row(const float* xr, const float* w, float offset, float eps, Out o,
                                               int ldy, int n, int row) {
  const int grp = int(blockIdx.y) * 16 + int(threadIdx.x >> 5), i = 32 * grp + (threadIdx.x & 31);
  // Preload only this block's own weight element before the reduction so its latency overlaps with xr.
  const float wi = i < n ? w[i] : 0.f;
  float xi = 0.f;
  const float inv = rms_inv_spread(xr, n, eps, int(blockIdx.y), i, &xi);
  if (i < n) {
    const float v = rms_value<ALSO == Q8Also::Split>(xi, inv, offset, wi);
    if constexpr (ALSO == Q8Also::Float) o.y[size_t(row) * ldy + i] = v;
    put_q8<ALSO == Q8Also::Float, true>(o, row, grp, v);
    if constexpr (ALSO == Q8Also::Split) {
      const size_t at = size_t(row) * n + i;
      put<true>(o, at, at, v);
    }
  }
}

template <Q8Also ALSO>
__device__ __forceinline__ void rmsnorm_q8_row_128(const float* xr, const float* w, float offset, float eps, Out o,
                                                   int ldy, int n, int row) {
  const int tid = int(threadIdx.x);
  const int grp = int(blockIdx.y) * 16 + (tid >> 3);
  const int i = int(blockIdx.y) * 512 + 4 * tid;
  const bool active = i < n;
  const float4 wi = active ? *reinterpret_cast<const float4*>(w + i) : make_float4(0.f, 0.f, 0.f, 0.f);
  float4 xi;
  const float inv = rms_inv_spread_128(xr, n, eps, int(blockIdx.y), &xi);
  float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
  if (active) {
    v0 = rms_value<true>(xi.x, inv, offset, wi.x);
    v1 = rms_value<true>(xi.y, inv, offset, wi.y);
    v2 = rms_value<true>(xi.z, inv, offset, wi.z);
    v3 = rms_value<true>(xi.w, inv, offset, wi.w);
    if constexpr (ALSO == Q8Also::Float)
      *reinterpret_cast<float4*>(o.y + size_t(row) * ldy + i) = make_float4(v0, v1, v2, v3);
  }
  put_q8_quad_norm<ALSO == Q8Also::Float, true>(o, row, grp, v0, v1, v2, v3, active);
  if constexpr (ALSO == Q8Also::Split) {
    if (active) {
      const size_t at = size_t(row) * n + i;
      uint32_t h0, m0, l0, h1, m1, l1;
      split3(v0, v1, &h0, &m0, &l0);
      split3(v2, v3, &h1, &m1, &l1);
      *reinterpret_cast<uint2*>(o.hi + at) = make_uint2(h0, h1);
      *reinterpret_cast<uint2*>(o.mid + at) = make_uint2(m0, m1);
      *reinterpret_cast<uint2*>(o.lo + at) = make_uint2(l0, l1);
    }
  }
}

template <Q8Also ALSO, int VEC = 1>
__global__ void __launch_bounds__(512 / VEC, VEC == 4 ? 2 : 1)
    k_rmsnorm_q8(const float* x, int ldx, const float* w, float offset, float eps, Out o, int ldy, int n) {
  pdl_trigger();
  if constexpr (VEC == 4)
    rmsnorm_q8_row_128<ALSO>(x + size_t(blockIdx.x) * ldx, w, offset, eps, o, ldy, n, int(blockIdx.x));
  else rmsnorm_q8_row<ALSO>(x + size_t(blockIdx.x) * ldx, w, offset, eps, o, ldy, n, int(blockIdx.x));
}

// k_rmsnorm_q8<None> for the rows of up to kRoundGroupInputs inputs at once, grid (rows, ceil(n / 512), inputs): input
// blockIdx.z's row blockIdx.x through that input's norm, written as the staged row inputs' rows before it and its
// own (a group launch's layout, gemm_blocks_round_group).  A block's part of its row is k_rmsnorm_q8's: its bits.
struct NormInputs {
  const float* x[kRoundGroupInputs];
  const float* w[kRoundGroupInputs];
  int ldx[kRoundGroupInputs];
  float offset[kRoundGroupInputs], eps[kRoundGroupInputs];
};
template <int VEC = 1>
__global__ void __launch_bounds__(512 / VEC, VEC == 4 ? 2 : 1) k_rmsnorm_q8_inputs(NormInputs in, Out o, int n) {
  pdl_trigger();
  // The block's input, its members picked in registers: an index into the by-value argument would have every thread
  // copy the inputs to its stack first.
  static_assert(kRoundGroupInputs == 3);
  const int g = blockIdx.z;
  const float *x = in.x[0], *w = in.w[0];
  int ldx = in.ldx[0];
  float offset = in.offset[0], eps = in.eps[0];
  if (g == 1) x = in.x[1], w = in.w[1], ldx = in.ldx[1], offset = in.offset[1], eps = in.eps[1];
  if (g == 2) x = in.x[2], w = in.w[2], ldx = in.ldx[2], offset = in.offset[2], eps = in.eps[2];
  if constexpr (VEC == 4)
    rmsnorm_q8_row_128<Q8Also::None>(x + size_t(blockIdx.x) * ldx, w, offset, eps, o, 0, n,
                                     g * int(gridDim.x) + int(blockIdx.x));
  else
    rmsnorm_q8_row<Q8Also::None>(x + size_t(blockIdx.x) * ldx, w, offset, eps, o, 0, n,
                                 g * int(gridDim.x) + int(blockIdx.x));
}

// The same spread for a round's few rows in any other form (float32, or bf16 parts for the skinny GEMMs): grid (rows,
// ceil(n / 512)), every block the row's 1 / rms as k_rmsnorm does, then a value a thread (or 4 with VEC == 4): the
// bits of k_rmsnorm, which runs a row on one SM.  Every block reads its whole row, so no output overlaps x: rows
// normed in place take k_rmsnorm (rmsnorm).
// (One function for the kernel of consecutive rows and the kernel of rows picked from x: output row blockIdx.x
// from xr.)
__device__ __forceinline__ void rmsnorm_spread_row(const float* xr, const float* w, float offset, float eps, Out o,
                                                   int ldy, int n) {
  const int i = int(blockIdx.y) * 512 + int(threadIdx.x);
  const float wi = i < n ? w[i] : 0.f;
  float xi = 0.f;
  const float inv = rms_inv_spread(xr, n, eps, int(blockIdx.y), i, &xi);
  if (i < n)
    put<true>(o, size_t(blockIdx.x) * ldy + i, size_t(blockIdx.x) * n + i, rms_value<true>(xi, inv, offset, wi));
}
__device__ __forceinline__ void rmsnorm_spread_row_128(const float* xr, const float* w, float offset, float eps, Out o,
                                                       int ldy, int n) {
  const int i = int(blockIdx.y) * 512 + 4 * int(threadIdx.x);
  const bool active = i < n;
  const float4 wi = active ? *reinterpret_cast<const float4*>(w + i) : make_float4(0.f, 0.f, 0.f, 0.f);
  float4 xi;
  const float inv = rms_inv_spread_128(xr, n, eps, int(blockIdx.y), &xi);
  if (!active) return;
  const float a0 = rms_value<true>(xi.x, inv, offset, wi.x);
  const float a1 = rms_value<true>(xi.y, inv, offset, wi.y);
  const float a2 = rms_value<true>(xi.z, inv, offset, wi.z);
  const float a3 = rms_value<true>(xi.w, inv, offset, wi.w);
  const int row = int(blockIdx.x);
  const size_t at_split = size_t(row) * n + i;
  if (o.also) *reinterpret_cast<float4*>(o.also + at_split) = make_float4(a0, a1, a2, a3);
  if (o.f32) {
    *reinterpret_cast<float4*>(o.f32 + at_split) = make_float4(a0, a1, a2, a3);
  } else if (o.hi) {
    if (o.mid) {
      uint32_t h0, m0, l0, h1, m1, l1;
      split3(a0, a1, &h0, &m0, &l0);
      split3(a2, a3, &h1, &m1, &l1);
      *reinterpret_cast<uint2*>(o.hi + at_split) = make_uint2(h0, h1);
      *reinterpret_cast<uint2*>(o.mid + at_split) = make_uint2(m0, m1);
      *reinterpret_cast<uint2*>(o.lo + at_split) = make_uint2(l0, l1);
    } else {
      *reinterpret_cast<uint2*>(o.hi + at_split) = make_uint2(pack_bf16(a0, a1), pack_bf16(a2, a3));
    }
  } else {
    *reinterpret_cast<float4*>(o.y + size_t(row) * ldy + i) = make_float4(a0, a1, a2, a3);
  }
}
template <int VEC = 1>
__global__ void __launch_bounds__(512 / VEC, VEC == 4 ? 2 : 1)
    k_rmsnorm_spread(const float* x, int ldx, const float* w, float offset, float eps, Out o, int ldy, int n) {
  pdl_trigger();
  if constexpr (VEC == 4) rmsnorm_spread_row_128(x + size_t(blockIdx.x) * ldx, w, offset, eps, o, ldy, n);
  else rmsnorm_spread_row(x + size_t(blockIdx.x) * ldx, w, offset, eps, o, ldy, n);
}
// The same for rows picked from x: output row blockIdx.x is the norm of x's row at.row[blockIdx.x].
struct RowsAt {
  int row[kDraftGroupRows];
};
template <int VEC = 1>
__global__ void __launch_bounds__(512 / VEC, VEC == 4 ? 2 : 1)
    k_rmsnorm_spread_at(const float* x, int ldx, RowsAt at, const float* w, float offset, float eps, Out o, int ldy,
                        int n) {
  pdl_trigger();
  if constexpr (VEC == 4) rmsnorm_spread_row_128(x + size_t(at.row[blockIdx.x]) * ldx, w, offset, eps, o, ldy, n);
  else rmsnorm_spread_row(x + size_t(at.row[blockIdx.x]) * ldx, w, offset, eps, o, ldy, n);
}

__global__ void k_embed(const int* tokens, const bf16* E, int H, float* x) {
  pdl_trigger();
  const size_t row = size_t(tokens[blockIdx.x]) * H;
  float* xr = x + size_t(blockIdx.x) * H;
  if (H % 8 == 0 && (reinterpret_cast<uintptr_t>(E) & 15) == 0) {  // 16-byte reads: the table may be across PCIe
    const uint4* er = reinterpret_cast<const uint4*>(E + row);
    for (int i = threadIdx.x; i < H / 8; i += blockDim.x) {
      const uint4 u = er[i];
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
      float v[8];
#pragma unroll
      for (int e = 0; e < 4; ++e) v[2 * e] = __uint_as_float(w[e] << 16), v[2 * e + 1] = __uint_as_float(w[e] & 0xffff0000u);
      reinterpret_cast<float4*>(xr)[2 * i] = make_float4(v[0], v[1], v[2], v[3]);
      reinterpret_cast<float4*>(xr)[2 * i + 1] = make_float4(v[4], v[5], v[6], v[7]);
    }
    return;
  }
  for (int i = threadIdx.x; i < H; i += blockDim.x) xr[i] = __bfloat162float(E[row + i]);
}

// The table's bf16 rows as they are (a prefill pass's bf16 residual), 16 bytes at a time where they align.
__global__ void k_embed16(const int* tokens, const bf16* E, int H, bf16* x) {
  pdl_trigger();
  const bf16* er = E + size_t(tokens[blockIdx.x]) * H;
  bf16* xr = x + size_t(blockIdx.x) * H;
  if (H % 8 == 0 && (reinterpret_cast<uintptr_t>(E) & 15) == 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0) {
    for (int i = threadIdx.x; i < H / 8; i += blockDim.x)
      reinterpret_cast<uint4*>(xr)[i] = reinterpret_cast<const uint4*>(er)[i];
    return;
  }
  for (int i = threadIdx.x; i < H; i += blockDim.x) xr[i] = er[i];
}

__global__ void k_build_rows(const DevParams* P, const int* drafts, int fill, int* tokens, int rows) {
  pdl_trigger();
  for (int i = threadIdx.x; i < rows; i += blockDim.x)
    tokens[i] = i == 0 ? P->anchor : (fill >= 0 ? fill : drafts[i - 1]);
}

// An adapter's second product for one output across `nr` rows (r0 .. r0 + nr - 1, nr <= RT), reading each 8-element
// BF16 weight chunk of b_row ONCE for all `nr` rows.  Matches k_lora_up<G> to 0 ULP for every padded rank (including
// non-power-of-two ranks with predicated tail): lane `l` in [0, G) accumulates k8 = l, l + G, ... < rank / 8 in order,
// then reduces across l in the identical __fadd_rn butterfly tree.  Every index into p[r][l] is compile-time constant
// so nvcc keeps all accumulators in registers (zero local-memory spills).
template <int G, int RT>
__device__ __forceinline__ void lora_dot_rows(const float* u, int ldu, int u_col, const bf16* b_row, int rank,
                                              float scale, int r0, int nr, float (&out)[RT]) {
  float p[RT][G];
#pragma unroll
  for (int r = 0; r < RT; ++r) {
#pragma unroll
    for (int l = 0; l < G; ++l) p[r][l] = 0.f;
  }
  const int k8_end = rank >> 3;
  const uint4* b4 = reinterpret_cast<const uint4*>(b_row);
  for (int base = 0; base < k8_end; base += G) {
#pragma unroll
    for (int l = 0; l < G; ++l) {
      const int k8 = base + l;
      if (k8 >= k8_end) break;
      const uint4 w = b4[k8];
      const uint32_t q[4] = {w.x, w.y, w.z, w.w};
      float bv[8];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        bv[2 * e] = __uint_as_float(q[e] << 16);
        bv[2 * e + 1] = __uint_as_float(q[e] & 0xffff0000u);
      }
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        if (r >= nr) break;
        const float4* ur = reinterpret_cast<const float4*>(u + size_t(r0 + r) * ldu + u_col + 8 * k8);
        const float4 ua = ur[0], ub = ur[1];
        const float uv[8] = {ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) p[r][l] = __fmaf_rn(__fmul_rn(uv[e], scale), bv[e], p[r][l]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    if (r >= nr) break;
#pragma unroll
    for (int o = G / 2; o > 0; o >>= 1) {
      float nxt[G];
#pragma unroll
      for (int l = 0; l < G; ++l) nxt[l] = __fadd_rn(p[r][l], p[r][l ^ o]);
#pragma unroll
      for (int l = 0; l < G; ++l) p[r][l] = nxt[l];
    }
    out[r] = p[r][0];
  }
}

template <int MAX_G, int RT>
__device__ __forceinline__ void lora_dot_dispatch(int g, const float* u, int ldu, int u_col, const bf16* b_row,
                                                  int rank, float scale, int r0, int nr, float (&out)[RT]) {
  if constexpr (MAX_G >= 8) {
    if (g == 8) {
      lora_dot_rows<8, RT>(u, ldu, u_col, b_row, rank, scale, r0, nr, out);
      return;
    }
  }
  if constexpr (MAX_G >= 4) {
    if (g == 4) {
      lora_dot_rows<4, RT>(u, ldu, u_col, b_row, rank, scale, r0, nr, out);
      return;
    }
  }
  if constexpr (MAX_G >= 2) {
    if (g == 2) {
      lora_dot_rows<2, RT>(u, ldu, u_col, b_row, rank, scale, r0, nr, out);
      return;
    }
  }
  lora_dot_rows<1, RT>(u, ldu, u_col, b_row, rank, scale, r0, nr, out);
}

// Pair-oriented LoRA addition seam (Wave 159 future-proofing): adds gate and/or up adapter products to one pair of
// outputs (i, and i + 1 when `two`) across `nr` rows (r0 .. r0 + nr - 1), matching k_lora_up<G> to 0 ULP.
template <int MAX_G, int RT>
__device__ __forceinline__ void adapt_pair(const LoraGlu& lg, int g_gate, int g_up, int r0, int nr, int i, bool two,
                                           float (&g0)[RT], float (&g1)[RT], float (&u0)[RT], float (&u1)[RT]) {
  if (g_gate > 0) {
    float d0[RT];
    lora_dot_dispatch<MAX_G, RT>(g_gate, lg.u, lg.ldu, lg.gate_u_col, lg.gate_b + size_t(i) * lg.gate_rank,
                                 lg.gate_rank, lg.gate_scale, r0, nr, d0);
#pragma unroll
    for (int r = 0; r < RT; ++r)
      if (r < nr) g0[r] = __fadd_rn(g0[r], d0[r]);
    if (two) {
      float d1[RT];
      lora_dot_dispatch<MAX_G, RT>(g_gate, lg.u, lg.ldu, lg.gate_u_col, lg.gate_b + size_t(i + 1) * lg.gate_rank,
                                   lg.gate_rank, lg.gate_scale, r0, nr, d1);
#pragma unroll
      for (int r = 0; r < RT; ++r)
        if (r < nr) g1[r] = __fadd_rn(g1[r], d1[r]);
    }
  }
  if (g_up > 0) {
    float d0[RT];
    lora_dot_dispatch<MAX_G, RT>(g_up, lg.u, lg.ldu, lg.up_u_col, lg.up_b + size_t(i) * lg.up_rank, lg.up_rank,
                                 lg.up_scale, r0, nr, d0);
#pragma unroll
    for (int r = 0; r < RT; ++r)
      if (r < nr) u0[r] = __fadd_rn(u0[r], d0[r]);
    if (two) {
      float d1[RT];
      lora_dot_dispatch<MAX_G, RT>(g_up, lg.u, lg.ldu, lg.up_u_col, lg.up_b + size_t(i + 1) * lg.up_rank, lg.up_rank,
                                   lg.up_scale, r0, nr, d1);
#pragma unroll
      for (int r = 0; r < RT; ++r)
        if (r < nr) u1[r] = __fadd_rn(u1[r], d1[r]);
    }
  }
}

// Packed B^T [r, I] 8-way congruence-class partial-sum helper for k_swiglu_lora_packed: 1 CTA = 64 consecutive outputs
// (= 1 exact quantization block = 2 Q8_0 blocks), 8 warps (m = 0..7) of 32 lanes (2 outputs/lane).  Warp m accumulates
// k = m, m + 8, ... over rank4 then rank8 and stores into shared memory for canonical binary-tree reduction, matching
// k_lora_up_packed and k_lora_up_tile_packed to 0 ULP for arbitrary unpadded r4 + r8 (no rank cap).
template <int RT>
__device__ __forceinline__ void accum_half_packed(const float* u, int ldu, int I, int blk, int i, bool live0, bool two,
                                                  int r0, [[maybe_unused]] int nr, int warp, int lane,
                                                  const uint8_t* q4, const uint16_t* s4, int r4, int u_col4,
                                                  const int8_t* q8, const uint16_t* s8, int r8, int u_col8, float scale,
                                                  float (&sm)[RT][8][64]) {
  float acc0[RT], acc1[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) acc0[r] = 0.f, acc1[r] = 0.f;
  if (live0) {
    const int nb = (I + 63) >> 6;
    if (r4 > 0) {
      const float* u4 = u + size_t(r0) * ldu + u_col4;
      const int code_stride4 = (I + 1) >> 1;
      const uint8_t* qp = q4 + (i >> 1);
      const uint16_t* sp = s4 + blk;
#pragma unroll 2
      for (int k = warp; k < r4; k += 8) {
        const float bs = __uint_as_float(uint32_t(sp[size_t(k) * nb]) << 16);
        const uint32_t byte = qp[size_t(k) * code_stride4];
        const float w0 = __fmul_rn(__int2float_rn(bfe_s32(byte, 0u, 4u)), bs);
        const float w1 = two ? __fmul_rn(__int2float_rn(bfe_s32(byte, 4u, 4u)), bs) : 0.f;
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          if constexpr (RT > 1) {
            if (r >= nr) break;
          }
          const float us = __fmul_rn(u4[size_t(r) * ldu + k], scale);
          acc0[r] = __fmaf_rn(us, w0, acc0[r]);
          acc1[r] = __fmaf_rn(us, w1, acc1[r]);
        }
      }
    }
    if (r8 > 0) {
      const float* u8 = u + size_t(r0) * ldu + u_col8;
      const int8_t* qp = q8 + i;
      const uint16_t* sp = s8 + blk;
      for (int k = warp; k < r8; k += 8) {
        const float bs = __uint_as_float(uint32_t(sp[size_t(k) * nb]) << 16);
        const int8_t* qr = qp + size_t(k) * I;
        const float w0 = __fmul_rn(__int2float_rn(int(qr[0])), bs);
        const float w1 = two ? __fmul_rn(__int2float_rn(int(qr[1])), bs) : 0.f;
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          if constexpr (RT > 1) {
            if (r >= nr) break;
          }
          const float us = __fmul_rn(u8[size_t(r) * ldu + k], scale);
          acc0[r] = __fmaf_rn(us, w0, acc0[r]);
          acc1[r] = __fmaf_rn(us, w1, acc1[r]);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    if constexpr (RT > 1) {
      if (r >= nr) break;
    }
    sm[r][warp][lane] = acc0[r];
    sm[r][warp][32 + lane] = acc1[r];
  }
}

template <int RT>
__device__ __forceinline__ void reduce_sm_packed(const float (&sm)[RT][8][64], int r, int lane, bool two, float* d0,
                                                 float* d1) {
  const float q0_0 = __fadd_rn(sm[r][0][lane], sm[r][1][lane]);
  const float q1_0 = __fadd_rn(sm[r][2][lane], sm[r][3][lane]);
  const float q2_0 = __fadd_rn(sm[r][4][lane], sm[r][5][lane]);
  const float q3_0 = __fadd_rn(sm[r][6][lane], sm[r][7][lane]);
  *d0 = __fadd_rn(__fadd_rn(q0_0, q1_0), __fadd_rn(q2_0, q3_0));
  if (two) {
    const float q0_1 = __fadd_rn(sm[r][0][32 + lane], sm[r][1][32 + lane]);
    const float q1_1 = __fadd_rn(sm[r][2][32 + lane], sm[r][3][32 + lane]);
    const float q2_1 = __fadd_rn(sm[r][4][32 + lane], sm[r][5][32 + lane]);
    const float q3_1 = __fadd_rn(sm[r][6][32 + lane], sm[r][7][32 + lane]);
    *d1 = __fadd_rn(__fadd_rn(q0_1, q1_1), __fadd_rn(q2_1, q3_1));
  }
}

// One row's pair i, i + 1 (plain SwiGLU / GeGLU / RELU2 without adapters).
__device__ __forceinline__ void swiglu_row(const float* gu, int ld, int I, const Out& o, int ld_out, int row, int i,
                                           int act, bool exact, float limit) {
  const float* r = gu + size_t(row) * ld;
  const bool gated = act != FLYX_MOE_RELU2;  // RELU2: rows of I values, no second half to read
  if (i + 1 >= I) {
    const float g = r[i], u = gated ? r[I + i] : 0.f;
    put<true>(o, size_t(row) * ld_out + i, size_t(row) * I + i,
              gated ? eval_glu_act(act, exact, g, u) : relu2(g, limit));
    return;
  }
  float g0, g1, u0, u1;
  if (!gated) {
    g0 = r[i], g1 = r[i + 1], u0 = u1 = 0.f;
  } else if (((reinterpret_cast<uintptr_t>(r + i) | reinterpret_cast<uintptr_t>(r + I + i)) & 7) == 0) {
    const float2 gv = *reinterpret_cast<const float2*>(r + i);
    const float2 uv = *reinterpret_cast<const float2*>(r + I + i);
    g0 = gv.x, g1 = gv.y, u0 = uv.x, u1 = uv.y;
  } else {
    g0 = r[i], g1 = r[i + 1], u0 = r[I + i], u1 = r[I + i + 1];
  }
  const float a = gated ? eval_glu_act(act, exact, g0, u0) : relu2(g0, limit);
  const float b = gated ? eval_glu_act(act, exact, g1, u1) : relu2(g1, limit);
  if (o.also && !o.q8) {  // (put_q8_pairs writes its own)
    o.also[size_t(row) * I + i] = a;
    o.also[size_t(row) * I + i + 1] = b;
  }
  if (o.q8) {  // 8-bit rows (I % 64 == 0): a warp holds 64 consecutive values, two groups
    put_q8_pairs<true>(o, row, i >> 6, a, b);
  } else if (o.mid) {  // the three parts of the skinny GEMMs' input, as put() makes them
    uint32_t h, m, l;
    split3(a, b, &h, &m, &l);
    *reinterpret_cast<uint32_t*>(o.hi + size_t(row) * I + i) = h;
    *reinterpret_cast<uint32_t*>(o.mid + size_t(row) * I + i) = m;
    *reinterpret_cast<uint32_t*>(o.lo + size_t(row) * I + i) = l;
  } else if (o.f32) {
    *reinterpret_cast<float2*>(o.f32 + size_t(row) * I + i) = make_float2(a, b);
  } else if (o.hi) {
    *reinterpret_cast<uint32_t*>(o.hi + size_t(row) * I + i) = pack_bf16(a, b);
  } else {
    o.y[size_t(row) * ld_out + i] = a;
    o.y[size_t(row) * ld_out + i + 1] = b;
  }
}

// grid (rows, pairs / 256); block 256: plain SwiGLU / GeGLU / RELU2 fallback (unaligned or I % 4 != 0).
// Launched as a programmatic dependent where pdl_on(L): pdl_wait() precedes all reads of gu (non-__restrict__) and
// writes of o; pdl_trigger() fires right after so the dependent down GEMM can begin launching and preloading weights.
__global__ void k_swiglu(const float* gu, int ld, int I, Out o, int ld_out, int rows, int act, bool exact,
                         float limit) {
  const int i = 2 * (int(blockIdx.y) * int(blockDim.x) + int(threadIdx.x));
  const int row = int(blockIdx.x);
  pdl_wait();
  pdl_trigger();
  if (i >= I || row >= rows) return;
  swiglu_row(gu, ld, I, o, ld_out, row, i, act, exact, limit);
}

// grid (rows, ceil(I / 1024)); block 256: vectorized float4 SwiGLU / GeGLU (act != FLYX_MOE_RELU2; RELU2 uses
// k_relu2_4).  256 threads x 4 outputs = 1024 outputs/CTA via store_norm_vec4<STAGE> (coalesced uint32_t Q8 stores
// via put_q8_quad_norm, uint2 BF16 / float4 F32 / Plain stores).  Requires (I & 3) == 0, (ld & 3) == 0, 16-byte
// aligned gu, and norm_out_aligned_vec4(o, STAGE, ld_out, I) (which also enforces I % 32 == 0 for Q8 so all 8 threads
// of every Q8 group share one `active` flag and all 32 warp lanes execute shuffles unconditionally).  Bit-identical
// (0 ULP) to k_swiglu across all activations and Out stages.
template <NormStage STAGE>
__global__ void __launch_bounds__(256)
    k_swiglu_vec4(const float* gu, int ld, int I, Out o, int ld_out, int act, bool exact) {
  const int row = int(blockIdx.x);
  const int i = 4 * (int(blockIdx.y) * 256 + int(threadIdx.x));
  const bool active = i < I;
  pdl_wait();
  pdl_trigger();
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  if (active) {
    const float* r = gu + size_t(row) * ld;
    const float4 gv = *reinterpret_cast<const float4*>(r + i);
    const float4 uv = *reinterpret_cast<const float4*>(r + size_t(I) + i);
    a0 = eval_glu_act(act, exact, gv.x, uv.x);
    a1 = eval_glu_act(act, exact, gv.y, uv.y);
    a2 = eval_glu_act(act, exact, gv.z, uv.z);
    a3 = eval_glu_act(act, exact, gv.w, uv.w);
  }
  store_norm_vec4<STAGE>(o, row, ld_out, I, i, a0, a1, a2, a3, active);
}

// Fused SwiGLU / GeGLU + LoRA up-projection across RT rows a block (grid (ceil(rows / RT), ceil(I / 256)); block
// 128 = 256 outputs/block): reads each adapted weight row of B_gate / B_up ONCE for all RT rows, matching
// k_lora_up<G> + swiglu_split to 0 ULP for heterogeneous (rank, scale), one-sided adapters, and exact_glu.
template <int MAX_G, int RT>
__global__ void __launch_bounds__(128)
    k_swiglu_lora(const float* gu, int ld, int I, Out o, int ld_out, int rows, LoraGlu lg, int g_gate, int g_up,
                  int act, bool exact) {
  pdl_trigger();
  const int i = 2 * (int(blockIdx.y) * int(blockDim.x) + int(threadIdx.x));
  const int r0 = int(blockIdx.x) * RT;
  const int nr = min(RT, rows - r0);
  pdl_wait();
  if (i >= I || nr <= 0) return;
  const bool two = (i + 1) < I;
  float g0[RT], g1[RT], u0[RT], u1[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    if (r >= nr) break;
    const float* rr = gu + size_t(r0 + r) * ld;
    if (!two) {
      g0[r] = rr[i];
      u0[r] = rr[I + i];
      g1[r] = 0.f;
      u1[r] = 0.f;
    } else if (((reinterpret_cast<uintptr_t>(rr + i) | reinterpret_cast<uintptr_t>(rr + I + i)) & 7) == 0) {
      const float2 gv = *reinterpret_cast<const float2*>(rr + i);
      const float2 uv = *reinterpret_cast<const float2*>(rr + I + i);
      g0[r] = gv.x;
      g1[r] = gv.y;
      u0[r] = uv.x;
      u1[r] = uv.y;
    } else {
      g0[r] = rr[i];
      g1[r] = rr[i + 1];
      u0[r] = rr[I + i];
      u1[r] = rr[I + i + 1];
    }
  }
  adapt_pair<MAX_G, RT>(lg, g_gate, g_up, r0, nr, i, two, g0, g1, u0, u1);
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    if (r >= nr) break;
    const int row = r0 + r;
    if (!two) {
      put<true>(o, size_t(row) * ld_out + i, size_t(row) * I + i, eval_glu_act(act, exact, g0[r], u0[r]));
      continue;
    }
    const float a = eval_glu_act(act, exact, g0[r], u0[r]);
    const float b = eval_glu_act(act, exact, g1[r], u1[r]);
    if (o.also && !o.q8) {
      o.also[size_t(row) * I + i] = a;
      o.also[size_t(row) * I + i + 1] = b;
    }
    if (o.q8) {
      put_q8_pairs<true>(o, row, i >> 6, a, b);
    } else if (o.mid) {
      uint32_t h, m, l;
      split3(a, b, &h, &m, &l);
      *reinterpret_cast<uint32_t*>(o.hi + size_t(row) * I + i) = h;
      *reinterpret_cast<uint32_t*>(o.mid + size_t(row) * I + i) = m;
      *reinterpret_cast<uint32_t*>(o.lo + size_t(row) * I + i) = l;
    } else if (o.f32) {
      *reinterpret_cast<float2*>(o.f32 + size_t(row) * I + i) = make_float2(a, b);
    } else if (o.hi) {
      *reinterpret_cast<uint32_t*>(o.hi + size_t(row) * I + i) = pack_bf16(a, b);
    } else {
      o.y[size_t(row) * ld_out + i] = a;
      o.y[size_t(row) * ld_out + i + 1] = b;
    }
  }
}

// Fused SwiGLU / GeGLU + packed 4-bit/8-bit B^T LoRA up-projection: grid (ceil(rows / RT), ceil(I / 64)), block 256
// (= 8 warps x 32 lanes = 1 full 64-output quantization block = 2 Q8_0 blocks).  All 8 warps cooperate on the
// canonical 8-way congruence-class FMA and binary-tree reduction for gate then up, then each active warp (< nr) owns
// one row's 64 outputs in registers.  Handles ALL ranks with zero rank cap, heterogeneous/one-sided gate/up, and mixed
// r4 + r8; 0-ULP identical to k_lora_up_packed / k_lora_up_tile_packed + swiglu_split (Gate 2) and RT=1 vs RT=8 (Gate 4).
template <int RT>
__global__ void __launch_bounds__(256)
    k_swiglu_lora_packed(const float* gu, int ld, int I, Out o, int ld_out, int rows, LoraGlu lg, int act,
                         bool exact) {
  pdl_trigger();
  // Row-first [RT][8][64] keeps all 8 warps' partials for each row contiguous in a 2 KB slice and avoids a CUDA 13
  // cicc use-before-def codegen bug on warp-major [8][8][2][32] reassociation (warp * 2048 vs warp * 256).
  __shared__ float sm[RT][8][64];
  const int blk = int(blockIdx.y);
  const int warp = int(threadIdx.x >> 5);
  const int lane = int(threadIdx.x & 31);
  const int i = (blk << 6) + (lane << 1);
  const bool live0 = i < I;
  const bool two = (i + 1) < I;
  const int r0 = int(blockIdx.x) * RT;
  pdl_wait();
  if (r0 >= rows) return;  // CTA-uniform early exit
  const int nr = (RT == 1) ? 1 : min(RT, rows - r0);
  const int r_slot = (RT == 1) ? 0 : warp;
  const bool has_gate = lg.gate_rank4 > 0 || lg.gate_rank8 > 0;
  const bool has_up = lg.up_rank4 > 0 || lg.up_rank8 > 0;

  float dg0 = 0.f, dg1 = 0.f, du0 = 0.f, du1 = 0.f;
  if (has_gate) {
    accum_half_packed<RT>(lg.u, lg.ldu, I, blk, i, live0, two, r0, nr, warp, lane, lg.gate_q4, lg.gate_s4,
                          lg.gate_rank4, lg.gate_u_col4, lg.gate_q8, lg.gate_s8, lg.gate_rank8, lg.gate_u_col8,
                          lg.gate_scale, sm);
    __syncthreads();
    if (warp < nr && live0) reduce_sm_packed<RT>(sm, r_slot, lane, two, &dg0, &dg1);
    if (has_up) __syncthreads();
  }
  if (has_up) {
    accum_half_packed<RT>(lg.u, lg.ldu, I, blk, i, live0, two, r0, nr, warp, lane, lg.up_q4, lg.up_s4, lg.up_rank4,
                          lg.up_u_col4, lg.up_q8, lg.up_s8, lg.up_rank8, lg.up_u_col8, lg.up_scale, sm);
    __syncthreads();
    if (warp < nr && live0) reduce_sm_packed<RT>(sm, r_slot, lane, two, &du0, &du1);
  }
  if (warp >= nr || !live0) return;

  const int row = r0 + warp;
  const float* rr = gu + size_t(row) * ld;
  float g0, g1, u0, u1;
  if (!two) {
    g0 = rr[i];
    u0 = rr[I + i];
    g1 = 0.f;
    u1 = 0.f;
  } else if (((reinterpret_cast<uintptr_t>(rr + i) | reinterpret_cast<uintptr_t>(rr + I + i)) & 7) == 0) {
    const float2 gv = *reinterpret_cast<const float2*>(rr + i);
    const float2 uv = *reinterpret_cast<const float2*>(rr + I + i);
    g0 = gv.x;
    g1 = gv.y;
    u0 = uv.x;
    u1 = uv.y;
  } else {
    g0 = rr[i];
    g1 = rr[i + 1];
    u0 = rr[I + i];
    u1 = rr[I + i + 1];
  }
  if (has_gate) {
    g0 = __fadd_rn(g0, dg0);
    if (two) g1 = __fadd_rn(g1, dg1);
  }
  if (has_up) {
    u0 = __fadd_rn(u0, du0);
    if (two) u1 = __fadd_rn(u1, du1);
  }
  if (!two) {
    put<true>(o, size_t(row) * ld_out + i, size_t(row) * I + i, eval_glu_act(act, exact, g0, u0));
    return;
  }
  const float a = eval_glu_act(act, exact, g0, u0);
  const float b = eval_glu_act(act, exact, g1, u1);
  if (o.also && !o.q8) {
    o.also[size_t(row) * I + i] = a;
    o.also[size_t(row) * I + i + 1] = b;
  }
  if (o.q8) {
    put_q8_pairs<true>(o, row, blk, a, b);
  } else if (o.mid) {
    uint32_t h, m, l;
    split3(a, b, &h, &m, &l);
    *reinterpret_cast<uint32_t*>(o.hi + size_t(row) * I + i) = h;
    *reinterpret_cast<uint32_t*>(o.mid + size_t(row) * I + i) = m;
    *reinterpret_cast<uint32_t*>(o.lo + size_t(row) * I + i) = l;
  } else if (o.f32) {
    *reinterpret_cast<float2*>(o.f32 + size_t(row) * I + i) = make_float2(a, b);
  } else if (o.hi) {
    *reinterpret_cast<uint32_t*>(o.hi + size_t(row) * I + i) = pack_bf16(a, b);
  } else {
    o.y[size_t(row) * ld_out + i] = a;
    o.y[size_t(row) * ld_out + i + 1] = b;
  }
}

// swiglu_row's RELU2 values and rows (the same bits) for I % 4 == 0 and rows aligned in fours: up's rows of I values
// (ungated), a thread four consecutive ones, the output form a constant.  grid (rows, fours / 128).
template <NormStage STAGE>
__global__ void __launch_bounds__(128) k_relu2_4(const float* u, int ld, int I, float limit, Out o, int ld_out) {
  const int row = int(blockIdx.x), i = 4 * int(blockIdx.y * blockDim.x + threadIdx.x);
  const bool active = i < I;
  pdl_wait();
  pdl_trigger();
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  if (active) v = *reinterpret_cast<const float4*>(u + size_t(row) * ld + i);
  store_norm_vec4<STAGE>(o, row, ld_out, I, i, relu2(v.x, limit), relu2(v.y, limit), relu2(v.z, limit),
                         relu2(v.w, limit), active);
}

// x = (x + rmsnorm(y) (offset + w)) * scale, scale null: 1 (Gemma's norms after attention and the MLP, its layer
// scalar).  Exact rms_inv + block512_sum order across VEC = 4 (128 threads, float4, CACHE = 8 with post-cache tail),
// VEC = 2 (256 threads, float2, n % 4 == 2 or 8-byte aligned fallback), and VEC = 1 (512-thread scalar fallback); xr
// is issued in parallel with yr before the reduction so its L2/HBM latency overlaps Pass 1; sum and product not
// contracted (rule 2).
template <int VEC = 1, int CACHE = kNormCache>
__global__ void __launch_bounds__(512 / VEC, VEC >= 2 ? 2 : 1)
    k_norm_add(float* x, int ldx, const float* y, int ldy, const float* w, float offset, float eps, const float* scale,
               int n) {
  pdl_trigger();
  const float* yr = y + size_t(blockIdx.x) * ldy;
  float* xr = x + size_t(blockIdx.x) * ldx;
  if constexpr (VEC == 4) {
    __shared__ float sh[16];
    const int base_off = 4 * int(threadIdx.x);
    float4 yv[CACHE], wg[CACHE], xv[CACHE];
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      const int i = base_off + u * 512;
      if (i < n) {
        yv[u] = *reinterpret_cast<const float4*>(yr + i);
        const float4 wf = *reinterpret_cast<const float4*>(w + i);
        wg[u] = make_float4(__fadd_rn(offset, wf.x), __fadd_rn(offset, wf.y), __fadd_rn(offset, wf.z),
                            __fadd_rn(offset, wf.w));
        xv[u] = *reinterpret_cast<const float4*>(xr + i);
      }
    }
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      if (base_off + u * 512 < n) {
        const float4 v = yv[u];
        s0 = __fmaf_rn(v.x, v.x, s0);
        s1 = __fmaf_rn(v.y, v.y, s1);
        s2 = __fmaf_rn(v.z, v.z, s2);
        s3 = __fmaf_rn(v.w, v.w, s3);
      }
    }
    for (int base = CACHE * 512; base < n; base += 512) {
      const int i = base + base_off;
      if (i < n) {
        const float4 v = *reinterpret_cast<const float4*>(yr + i);
        s0 = __fmaf_rn(v.x, v.x, s0);
        s1 = __fmaf_rn(v.y, v.y, s1);
        s2 = __fmaf_rn(v.z, v.z, s2);
        s3 = __fmaf_rn(v.w, v.w, s3);
      }
    }
    const float inv = rsqrtf(block512_sum_from128(s0, s1, s2, s3, sh) / n + eps);
    const bool has_scale = scale != nullptr;
    const float s = has_scale ? *scale : 1.f;
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      const int i = base_off + u * 512;
      if (i < n) {
        const float n0 = rms_value_gain(yv[u].x, inv, wg[u].x);
        const float n1 = rms_value_gain(yv[u].y, inv, wg[u].y);
        const float n2 = rms_value_gain(yv[u].z, inv, wg[u].z);
        const float n3 = rms_value_gain(yv[u].w, inv, wg[u].w);
        const float a0 = __fadd_rn(xv[u].x, n0), a1 = __fadd_rn(xv[u].y, n1);
        const float a2 = __fadd_rn(xv[u].z, n2), a3 = __fadd_rn(xv[u].w, n3);
        *reinterpret_cast<float4*>(xr + i) =
            has_scale ? make_float4(__fmul_rn(a0, s), __fmul_rn(a1, s), __fmul_rn(a2, s), __fmul_rn(a3, s))
                      : make_float4(a0, a1, a2, a3);
      }
    }
    for (int base = CACHE * 512; base < n; base += 512) {
      const int i = base + base_off;
      if (i < n) {
        const float4 v = *reinterpret_cast<const float4*>(yr + i);
        const float4 wf = *reinterpret_cast<const float4*>(w + i);
        const float4 x0 = *reinterpret_cast<const float4*>(xr + i);
        const float a0 = __fadd_rn(x0.x, rms_value_gain(v.x, inv, __fadd_rn(offset, wf.x)));
        const float a1 = __fadd_rn(x0.y, rms_value_gain(v.y, inv, __fadd_rn(offset, wf.y)));
        const float a2 = __fadd_rn(x0.z, rms_value_gain(v.z, inv, __fadd_rn(offset, wf.z)));
        const float a3 = __fadd_rn(x0.w, rms_value_gain(v.w, inv, __fadd_rn(offset, wf.w)));
        *reinterpret_cast<float4*>(xr + i) =
            has_scale ? make_float4(__fmul_rn(a0, s), __fmul_rn(a1, s), __fmul_rn(a2, s), __fmul_rn(a3, s))
                      : make_float4(a0, a1, a2, a3);
      }
    }
    return;
  }
  if constexpr (VEC == 2) {
    __shared__ float sh[16];
    const int base_off = 2 * int(threadIdx.x);
    float2 yv[CACHE], wg[CACHE], xv[CACHE];
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      const int i = base_off + u * 512;
      if (i < n) {
        yv[u] = *reinterpret_cast<const float2*>(yr + i);
        const float2 wf = *reinterpret_cast<const float2*>(w + i);
        wg[u] = make_float2(__fadd_rn(offset, wf.x), __fadd_rn(offset, wf.y));
        xv[u] = *reinterpret_cast<const float2*>(xr + i);
      }
    }
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      if (base_off + u * 512 < n) {
        s0 = __fmaf_rn(yv[u].x, yv[u].x, s0);
        s1 = __fmaf_rn(yv[u].y, yv[u].y, s1);
      }
    }
    for (int base = CACHE * 512; base < n; base += 512) {
      const int i = base + base_off;
      if (i < n) {
        const float2 v = *reinterpret_cast<const float2*>(yr + i);
        s0 = __fmaf_rn(v.x, v.x, s0);
        s1 = __fmaf_rn(v.y, v.y, s1);
      }
    }
    const float inv = rsqrtf(block512_sum_from256(s0, s1, sh) / n + eps);
    const bool has_scale = scale != nullptr;
    const float s = has_scale ? *scale : 1.f;
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      const int i = base_off + u * 512;
      if (i < n) {
        const float n0 = rms_value_gain(yv[u].x, inv, wg[u].x);
        const float n1 = rms_value_gain(yv[u].y, inv, wg[u].y);
        const float a0 = __fadd_rn(xv[u].x, n0), a1 = __fadd_rn(xv[u].y, n1);
        *reinterpret_cast<float2*>(xr + i) =
            has_scale ? make_float2(__fmul_rn(a0, s), __fmul_rn(a1, s)) : make_float2(a0, a1);
      }
    }
    for (int base = CACHE * 512; base < n; base += 512) {
      const int i = base + base_off;
      if (i < n) {
        const float2 v = *reinterpret_cast<const float2*>(yr + i);
        const float2 wf = *reinterpret_cast<const float2*>(w + i);
        const float2 x0 = *reinterpret_cast<const float2*>(xr + i);
        const float a0 = __fadd_rn(x0.x, rms_value<true>(v.x, inv, offset, wf.x));
        const float a1 = __fadd_rn(x0.y, rms_value<true>(v.y, inv, offset, wf.y));
        *reinterpret_cast<float2*>(xr + i) =
            has_scale ? make_float2(__fmul_rn(a0, s), __fmul_rn(a1, s)) : make_float2(a0, a1);
      }
    }
    return;
  }
  float yv[kNormCache], wv[kNormCache];
  const float inv = rms_inv(yr, w, n, eps, yv, wv);
  const float s = scale ? *scale : 1.f;
  auto put_one = [&](int i, float v) {
    const float sum = __fadd_rn(xr[i], v);
    xr[i] = scale ? __fmul_rn(sum, s) : sum;
  };
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = threadIdx.x + u * 512;
    if (i < n) put_one(i, rms_value<true>(yv[u], inv, offset, wv[u]));
  }
  for (int i = threadIdx.x + kNormCache * 512; i < n; i += 512)
    put_one(i, rms_value<true>(yr[i], inv, offset, w[i]));
}

// Multi-CTA spread form of k_norm_add for a round's few rows (rows <= 16, n > 512, non-overlapping x and y):
// grid (rows, ceil(n / 512)).  Every block computes the row's 1 / rms in exact 512-lane block512_sum order
// (bit-identical to k_norm_add) while overlapping this tile's w and xr loads, then updates only its own disjoint
// 512-element slice of xr.
template <int VEC = 1>
__global__ void __launch_bounds__(512 / VEC, VEC == 4 ? 2 : 1)
    k_norm_add_spread(float* x, int ldx, const float* y, int ldy, const float* w, float offset, float eps,
                      const float* scale, int n) {
  pdl_trigger();
  const int row = int(blockIdx.x);
  const int tile = int(blockIdx.y);
  const float* yr = y + size_t(row) * ldy;
  float* xr = x + size_t(row) * ldx;
  const bool has_scale = scale != nullptr;
  const float s = has_scale ? *scale : 1.f;
  if constexpr (VEC == 4) {
    const int i = tile * 512 + 4 * int(threadIdx.x);
    const bool active = i < n;
    float4 wg = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (active) {
      const float4 wf = *reinterpret_cast<const float4*>(w + i);
      wg = make_float4(__fadd_rn(offset, wf.x), __fadd_rn(offset, wf.y), __fadd_rn(offset, wf.z),
                       __fadd_rn(offset, wf.w));
      xv = *reinterpret_cast<const float4*>(xr + i);
    }
    float4 yv;
    const float inv = rms_inv_spread_128(yr, n, eps, tile, &yv);
    if (!active) return;
    const float n0 = rms_value_gain(yv.x, inv, wg.x);
    const float n1 = rms_value_gain(yv.y, inv, wg.y);
    const float n2 = rms_value_gain(yv.z, inv, wg.z);
    const float n3 = rms_value_gain(yv.w, inv, wg.w);
    const float a0 = __fadd_rn(xv.x, n0), a1 = __fadd_rn(xv.y, n1);
    const float a2 = __fadd_rn(xv.z, n2), a3 = __fadd_rn(xv.w, n3);
    *reinterpret_cast<float4*>(xr + i) =
        has_scale ? make_float4(__fmul_rn(a0, s), __fmul_rn(a1, s), __fmul_rn(a2, s), __fmul_rn(a3, s))
                  : make_float4(a0, a1, a2, a3);
    return;
  }
  const int i = tile * 512 + int(threadIdx.x);
  const bool active = i < n;
  const float wg = active ? __fadd_rn(offset, w[i]) : 0.f;
  const float xv = active ? xr[i] : 0.f;
  float yv = 0.f;
  const float inv = rms_inv_spread(yr, n, eps, tile, i, &yv);
  if (!active) return;
  const float a = __fadd_rn(xv, rms_value_gain(yv, inv, wg));
  xr[i] = has_scale ? __fmul_rn(a, s) : a;
}

// Fused sandwich-norm: x = (x + rmsnorm(y, post_w, post_offset, post_eps)) * scale (scale null: 1), then stages
// rmsnorm(x, next_w, next_offset, next_eps) into Out o (as rmsnorm_split does) directly from registers without
// re-reading x, post_w, or next_w from DRAM (for n <= CACHE * 512, with L1-warm 512-lane tail loops beyond).  Both
// static weight vectors (post_w and next_w, with their offsets pre-added) are preloaded ahead of pdl_wait() during
// PDL overlap with the preceding GEMM; pdl_trigger() fires right after pdl_wait() so the dependent GEMM launches and
// preloads TMA weights across the free SMs while this block finishes.  xr is issued in parallel with yr in Pass 1 so
// Pass 2 has zero global loads in the cached prefix.
// VEC == 4 (128 threads, float4, CACHE == 8 with post-cache tail) and VEC == 2 (256 threads, float2, CACHE == 16 for
// n % 4 == 2 or 8-byte aligned fallback) stay well under the register budget (zero spills) and match 512-thread
// rms_inv + block512_sum bit-for-bit (rules 2 & 4).
template <NormStage STAGE, int VEC, int CACHE>
__global__ void __launch_bounds__(512 / VEC, VEC == 4 ? 2 : 1)
k_norm_add_rmsnorm(float* x, int ldx, const float* y, int ldy, const float* __restrict__ post_w, float post_offset,
                   float post_eps, const float* scale, const float* __restrict__ next_w, float next_offset,
                   float next_eps, Out o, int n) {
  __shared__ float sh1[16], sh2[16];
  const int row = int(blockIdx.x);
  const int tid = int(threadIdx.x);

  if constexpr (VEC == 4) {
    const int base_off = 4 * tid;
    float4 pg[CACHE], ng[CACHE];
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      const int i = base_off + u * 512;
      if (i < n) {
        const float4 pw = *reinterpret_cast<const float4*>(post_w + i);
        const float4 nw = *reinterpret_cast<const float4*>(next_w + i);
        pg[u] = make_float4(__fadd_rn(post_offset, pw.x), __fadd_rn(post_offset, pw.y), __fadd_rn(post_offset, pw.z),
                            __fadd_rn(post_offset, pw.w));
        ng[u] = make_float4(__fadd_rn(next_offset, nw.x), __fadd_rn(next_offset, nw.y), __fadd_rn(next_offset, nw.z),
                            __fadd_rn(next_offset, nw.w));
      }
    }
    pdl_wait();
    pdl_trigger();

    const float* yr = y + size_t(row) * ldy;
    float* xr = x + size_t(row) * ldx;

    // Pass 1: issue yr and xr loads together; accumulate ss1 in exact 512-lane order while xr arrives (+ tail).
    float4 v[CACHE], xv[CACHE];
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      const int i = base_off + u * 512;
      if (i < n) v[u] = *reinterpret_cast<const float4*>(yr + i);
    }
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      const int i = base_off + u * 512;
      if (i < n) xv[u] = *reinterpret_cast<const float4*>(xr + i);
    }
    const bool has_scale = scale != nullptr;
    const float s = has_scale ? *scale : 1.f;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      if (base_off + u * 512 < n) {
        const float4 a = v[u];
        s0 = __fmaf_rn(a.x, a.x, s0);
        s1 = __fmaf_rn(a.y, a.y, s1);
        s2 = __fmaf_rn(a.z, a.z, s2);
        s3 = __fmaf_rn(a.w, a.w, s3);
      }
    }
    for (int base = CACHE * 512; base < n; base += 512) {
      const int i = base + base_off;
      if (i < n) {
        const float4 a = *reinterpret_cast<const float4*>(yr + i);
        s0 = __fmaf_rn(a.x, a.x, s0);
        s1 = __fmaf_rn(a.y, a.y, s1);
        s2 = __fmaf_rn(a.z, a.z, s2);
        s3 = __fmaf_rn(a.w, a.w, s3);
      }
    }
    const float inv1 = rsqrtf(block512_sum_from128(s0, s1, s2, s3, sh1) / n + post_eps);

    // Pass 2: pure register residual update + coalesced float4 store; then register-only ss2 accumulation (+ tail).
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      const int i = base_off + u * 512;
      if (i < n) {
        const float n0 = rms_value_gain(v[u].x, inv1, pg[u].x);
        const float n1 = rms_value_gain(v[u].y, inv1, pg[u].y);
        const float n2 = rms_value_gain(v[u].z, inv1, pg[u].z);
        const float n3 = rms_value_gain(v[u].w, inv1, pg[u].w);
        const float a0 = __fadd_rn(xv[u].x, n0), a1 = __fadd_rn(xv[u].y, n1);
        const float a2 = __fadd_rn(xv[u].z, n2), a3 = __fadd_rn(xv[u].w, n3);
        const float4 xn =
            has_scale ? make_float4(__fmul_rn(a0, s), __fmul_rn(a1, s), __fmul_rn(a2, s), __fmul_rn(a3, s))
                      : make_float4(a0, a1, a2, a3);
        *reinterpret_cast<float4*>(xr + i) = xn;
        v[u] = xn;
      }
    }
    float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      if (base_off + u * 512 < n) {
        const float4 a = v[u];
        t0 = __fmaf_rn(a.x, a.x, t0);
        t1 = __fmaf_rn(a.y, a.y, t1);
        t2 = __fmaf_rn(a.z, a.z, t2);
        t3 = __fmaf_rn(a.w, a.w, t3);
      }
    }
    for (int base = CACHE * 512; base < n; base += 512) {
      const int i = base + base_off;
      if (i < n) {
        const float4 yv = *reinterpret_cast<const float4*>(yr + i);
        const float4 pw = *reinterpret_cast<const float4*>(post_w + i);
        const float4 x0 = *reinterpret_cast<const float4*>(xr + i);
        const float a0 = __fadd_rn(x0.x, rms_value_gain(yv.x, inv1, __fadd_rn(post_offset, pw.x)));
        const float a1 = __fadd_rn(x0.y, rms_value_gain(yv.y, inv1, __fadd_rn(post_offset, pw.y)));
        const float a2 = __fadd_rn(x0.z, rms_value_gain(yv.z, inv1, __fadd_rn(post_offset, pw.z)));
        const float a3 = __fadd_rn(x0.w, rms_value_gain(yv.w, inv1, __fadd_rn(post_offset, pw.w)));
        const float4 xn =
            has_scale ? make_float4(__fmul_rn(a0, s), __fmul_rn(a1, s), __fmul_rn(a2, s), __fmul_rn(a3, s))
                      : make_float4(a0, a1, a2, a3);
        *reinterpret_cast<float4*>(xr + i) = xn;
        t0 = __fmaf_rn(xn.x, xn.x, t0);
        t1 = __fmaf_rn(xn.y, xn.y, t1);
        t2 = __fmaf_rn(xn.z, xn.z, t2);
        t3 = __fmaf_rn(xn.w, xn.w, t3);
      }
    }
    const float inv2 = rsqrtf(block512_sum_from128(t0, t1, t2, t3, sh2) / n + next_eps);

    // Pass 3: register-only staging of rmsnorm(x, next_w) with specialized NormStage stores (+ tail).
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      if (u * 512 < n) {
        const int i = base_off + u * 512;
        const bool active = i < n;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        if (active) {
          a0 = rms_value_gain(v[u].x, inv2, ng[u].x);
          a1 = rms_value_gain(v[u].y, inv2, ng[u].y);
          a2 = rms_value_gain(v[u].z, inv2, ng[u].z);
          a3 = rms_value_gain(v[u].w, inv2, ng[u].w);
        }
        store_norm_vec4<STAGE>(o, row, n, n, i, a0, a1, a2, a3, active);
      }
    }
    for (int base = CACHE * 512; base < n; base += 512) {
      const int i = base + base_off;
      const bool active = i < n;
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
      if (active) {
        const float4 xn = *reinterpret_cast<const float4*>(xr + i);
        const float4 nw = *reinterpret_cast<const float4*>(next_w + i);
        a0 = rms_value_gain(xn.x, inv2, __fadd_rn(next_offset, nw.x));
        a1 = rms_value_gain(xn.y, inv2, __fadd_rn(next_offset, nw.y));
        a2 = rms_value_gain(xn.z, inv2, __fadd_rn(next_offset, nw.z));
        a3 = rms_value_gain(xn.w, inv2, __fadd_rn(next_offset, nw.w));
      }
      store_norm_vec4<STAGE>(o, row, n, n, i, a0, a1, a2, a3, active);
    }
    return;
  }

  if constexpr (VEC == 2) {
    const int base_off = 2 * tid;
    float2 pg[CACHE], ng[CACHE];
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      const int i = base_off + u * 512;
      if (i < n) {
        const float2 pw = *reinterpret_cast<const float2*>(post_w + i);
        const float2 nw = *reinterpret_cast<const float2*>(next_w + i);
        pg[u] = make_float2(__fadd_rn(post_offset, pw.x), __fadd_rn(post_offset, pw.y));
        ng[u] = make_float2(__fadd_rn(next_offset, nw.x), __fadd_rn(next_offset, nw.y));
      }
    }
    pdl_wait();
    pdl_trigger();

    const float* yr = y + size_t(row) * ldy;
    float* xr = x + size_t(row) * ldx;

    // Pass 1: issue yr and xr loads together; accumulate ss1 in exact 512-lane order while xr arrives.
    float2 v[CACHE], xv[CACHE];
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      const int i = base_off + u * 512;
      if (i < n) v[u] = *reinterpret_cast<const float2*>(yr + i);
    }
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      const int i = base_off + u * 512;
      if (i < n) xv[u] = *reinterpret_cast<const float2*>(xr + i);
    }
    const bool has_scale = scale != nullptr;
    const float s = has_scale ? *scale : 1.f;
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      if (base_off + u * 512 < n) {
        s0 = __fmaf_rn(v[u].x, v[u].x, s0);
        s1 = __fmaf_rn(v[u].y, v[u].y, s1);
      }
    }
    for (int base = CACHE * 512; base < n; base += 512) {
      const int i = base + base_off;
      if (i < n) {
        const float2 a = *reinterpret_cast<const float2*>(yr + i);
        s0 = __fmaf_rn(a.x, a.x, s0);
        s1 = __fmaf_rn(a.y, a.y, s1);
      }
    }
    const float inv1 = rsqrtf(block512_sum_from256(s0, s1, sh1) / n + post_eps);

    // Pass 2: pure register residual update + coalesced float2 store; then register-only ss2 accumulation (+ tail).
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      const int i = base_off + u * 512;
      if (i < n) {
        const float n0 = rms_value_gain(v[u].x, inv1, pg[u].x);
        const float n1 = rms_value_gain(v[u].y, inv1, pg[u].y);
        const float a0 = __fadd_rn(xv[u].x, n0), a1 = __fadd_rn(xv[u].y, n1);
        const float2 xn = has_scale ? make_float2(__fmul_rn(a0, s), __fmul_rn(a1, s)) : make_float2(a0, a1);
        *reinterpret_cast<float2*>(xr + i) = xn;
        v[u] = xn;
      }
    }
    float t0 = 0.f, t1 = 0.f;
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      if (base_off + u * 512 < n) {
        t0 = __fmaf_rn(v[u].x, v[u].x, t0);
        t1 = __fmaf_rn(v[u].y, v[u].y, t1);
      }
    }
    for (int base = CACHE * 512; base < n; base += 512) {
      const int i = base + base_off;
      if (i < n) {
        const float2 yv = *reinterpret_cast<const float2*>(yr + i);
        const float2 pw = *reinterpret_cast<const float2*>(post_w + i);
        const float2 x0 = *reinterpret_cast<const float2*>(xr + i);
        const float a0 = __fadd_rn(x0.x, rms_value<true>(yv.x, inv1, post_offset, pw.x));
        const float a1 = __fadd_rn(x0.y, rms_value<true>(yv.y, inv1, post_offset, pw.y));
        const float2 xn = has_scale ? make_float2(__fmul_rn(a0, s), __fmul_rn(a1, s)) : make_float2(a0, a1);
        *reinterpret_cast<float2*>(xr + i) = xn;
        t0 = __fmaf_rn(xn.x, xn.x, t0);
        t1 = __fmaf_rn(xn.y, xn.y, t1);
      }
    }
    const float inv2 = rsqrtf(block512_sum_from256(t0, t1, sh2) / n + next_eps);

    // Pass 3: register-only staging of rmsnorm(x, next_w) with specialized NormStage stores (+ tail).
#pragma unroll
    for (int u = 0; u < CACHE; ++u) {
      if (u * 512 < n) {
        const int i = base_off + u * 512;
        const bool active = i < n;
        float a0 = 0.f, a1 = 0.f;
        if (active) {
          a0 = rms_value_gain(v[u].x, inv2, ng[u].x);
          a1 = rms_value_gain(v[u].y, inv2, ng[u].y);
        }
        store_norm_vec2<STAGE>(o, row, n, n, i, a0, a1, active);
      }
    }
    for (int base = CACHE * 512; base < n; base += 512) {
      const int i = base + base_off;
      const bool active = i < n;
      float a0 = 0.f, a1 = 0.f;
      if (active) {
        const float2 xn = *reinterpret_cast<const float2*>(xr + i);
        const float2 nw = *reinterpret_cast<const float2*>(next_w + i);
        a0 = rms_value<true>(xn.x, inv2, next_offset, nw.x);
        a1 = rms_value<true>(xn.y, inv2, next_offset, nw.y);
      }
      store_norm_vec2<STAGE>(o, row, n, n, i, a0, a1, active);
    }
    return;
  }

  // Scalar 512-thread fallback (unaligned pointers or odd n/ldx/ldy): still preloads both weight vectors ahead of
  // pdl_wait(), fires pdl_trigger() right after pdl_wait(), overlaps xr with Pass 1, and uses 1 CTA/SM (no spills).
  float pg[kNormCache], ng[kNormCache];
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = tid + u * 512;
    if (i < n) {
      pg[u] = __fadd_rn(post_offset, post_w[i]);
      ng[u] = __fadd_rn(next_offset, next_w[i]);
    }
  }
  pdl_wait();
  pdl_trigger();

  const float* yr = y + size_t(row) * ldy;
  float* xr = x + size_t(row) * ldx;

  float v[kNormCache], xv[kNormCache];
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = tid + u * 512;
    if (i < n) v[u] = yr[i];
  }
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = tid + u * 512;
    if (i < n) xv[u] = xr[i];
  }
  const float s = scale ? *scale : 1.f;
  float ss1 = 0.f;
#pragma unroll
  for (int u = 0; u < kNormCache; ++u)
    if (tid + u * 512 < n) ss1 = __fmaf_rn(v[u], v[u], ss1);
  for (int i = tid + kNormCache * 512; i < n; i += 512) {
    const float val = yr[i];
    ss1 = __fmaf_rn(val, val, ss1);
  }
  const float inv1 = rsqrtf(block512_sum_sh(ss1, sh1) / n + post_eps);

#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = tid + u * 512;
    if (i < n) {
      const float normed = rms_value_gain(v[u], inv1, pg[u]);
      const float sum = __fadd_rn(xv[u], normed);
      const float xn = scale ? __fmul_rn(sum, s) : sum;
      xr[i] = xn;
      v[u] = xn;
    }
  }
  float ss2 = 0.f;
#pragma unroll
  for (int u = 0; u < kNormCache; ++u)
    if (tid + u * 512 < n) ss2 = __fmaf_rn(v[u], v[u], ss2);
  for (int i = tid + kNormCache * 512; i < n; i += 512) {
    const float normed = rms_value<true>(yr[i], inv1, post_offset, post_w[i]);
    const float sum = __fadd_rn(xr[i], normed);
    const float xn = scale ? __fmul_rn(sum, s) : sum;
    xr[i] = xn;
    ss2 = __fmaf_rn(xn, xn, ss2);
  }
  const float inv2 = rsqrtf(block512_sum_sh(ss2, sh2) / n + next_eps);

  if (o.q8) {
#pragma unroll
    for (int u = 0; u < kNormCache; ++u) {
      const int i = tid + u * 512;
      if (i < n) put_q8<false, true>(o, row, i >> 5, rms_value_gain(v[u], inv2, ng[u]));
    }
    for (int i = tid + kNormCache * 512; i < n; i += 512)
      put_q8<false, true>(o, row, i >> 5, rms_value<true>(xr[i], inv2, next_offset, next_w[i]));
    return;
  }
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = tid + u * 512;
    if (i < n) put<true>(o, size_t(row) * n + i, size_t(row) * n + i, rms_value_gain(v[u], inv2, ng[u]));
  }
  for (int i = tid + kNormCache * 512; i < n; i += 512)
    put<true>(o, size_t(row) * n + i, size_t(row) * n + i, rms_value<true>(xr[i], inv2, next_offset, next_w[i]));
}

// Multi-CTA spread form of k_norm_add_rmsnorm for a round's few rows (rows <= FLYX_MAX_ROWS, n > spread_from,
// 16-byte-aligned n % 4 == 0, provably disjoint x / y / Out / count): grid (rows, segs), block 128 (VEC == 4).
// Every block of `row` owns a disjoint contiguous range [t0, t1) of 512-element output tiles (partitioning
// [0, ceil(n / 512)) across `segs` blocks), preloads its first tile's static post_w and next_w ahead of pdl_wait()
// (so all `segs` blocks warm post_w and next_w into L2 in parallel during the preceding GEMM's epilogue; PDL rule 5:
// never x, y, scale, or count), fires pdl_trigger() right after pdl_wait(), computes inv1 and inv2 in exact
// 512-lane block512_sum order (keeping xr strictly read-only across Pass 1 and Pass 2 while caching the first
// CACHE * 512 elements of x_new in registers v[CACHE]), and stages its own disjoint [t0, t1) slice of Out o in
// parallel across SMs via store_norm_vec4<STAGE> (one single call site).  Then each block publishes completion via
// __syncthreads() + __threadfence() + atomicAdd(count + row, 1) (zero spin-wait, deadlock-free on every SM count,
// zero Cluster DSMEM, zero extra VRAM: reuses Scratch::round_count); non-last blocks exit immediately, while the
// last block of `row` fences, resets count[row] = 0 for stream-ordered calls and CUDA graph replays, and writes the
// updated residual xr directly from v[CACHE] (plus L1/L2-warm tail past CACHE * 512) with zero data race and 0-ULP
// bit identity to norm_add followed by rmsnorm_split.
template <NormStage STAGE, int CACHE>
__global__ void __launch_bounds__(128, 2)
k_norm_add_rmsnorm_spread(float* x, int ldx, const float* y, int ldy, const float* __restrict__ post_w,
                          float post_offset, float post_eps, const float* scale, const float* __restrict__ next_w,
                          float next_offset, float next_eps, Out o, int n, int* count) {
  __shared__ float sh1[16], sh2[16];
  __shared__ int s_last;
  const int row = int(blockIdx.x);
  const int seg = int(blockIdx.y);
  const int segs = int(gridDim.y);
  const int tiles = (n + 511) >> 9;
  const int t0 = (seg * tiles) / segs;
  const int t1 = ((seg + 1) * tiles) / segs;
  const int tid = int(threadIdx.x);
  const int base_off = 4 * tid;

  // Pre-pdl_wait(): preload only static weights for this block's first tile t0 (PDL rule 5).
  const int i0 = t0 * 512 + base_off;
  const bool act0 = i0 < n;
  float4 pg0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 ng0 = make_float4(0.f, 0.f, 0.f, 0.f);
  if (act0) {
    const float4 pw0 = *reinterpret_cast<const float4*>(post_w + i0);
    const float4 nw0 = *reinterpret_cast<const float4*>(next_w + i0);
    pg0 = make_float4(__fadd_rn(post_offset, pw0.x), __fadd_rn(post_offset, pw0.y), __fadd_rn(post_offset, pw0.z),
                      __fadd_rn(post_offset, pw0.w));
    ng0 = make_float4(__fadd_rn(next_offset, nw0.x), __fadd_rn(next_offset, nw0.y), __fadd_rn(next_offset, nw0.z),
                      __fadd_rn(next_offset, nw0.w));
  }
  pdl_wait();
  pdl_trigger();

  const float* yr = y + size_t(row) * ldy;
  float* xr = x + size_t(row) * ldx;

  // Pass 1: read yr in exact 512-lane order, caching first CACHE * 512 elements in registers.
  float4 v[CACHE];
#pragma unroll
  for (int u = 0; u < CACHE; ++u) {
    const int i = base_off + u * 512;
    if (i < n) v[u] = *reinterpret_cast<const float4*>(yr + i);
  }
  const bool has_scale = scale != nullptr;
  const float s = has_scale ? *scale : 1.f;
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
  for (int u = 0; u < CACHE; ++u) {
    if (base_off + u * 512 < n) {
      const float4 a = v[u];
      s0 = __fmaf_rn(a.x, a.x, s0);
      s1 = __fmaf_rn(a.y, a.y, s1);
      s2 = __fmaf_rn(a.z, a.z, s2);
      s3 = __fmaf_rn(a.w, a.w, s3);
    }
  }
  if constexpr (CACHE == kNormCache) {
    for (int base = CACHE * 512; base < n; base += 512) {
      const int i = base + base_off;
      if (i < n) {
        const float4 a = *reinterpret_cast<const float4*>(yr + i);
        s0 = __fmaf_rn(a.x, a.x, s0);
        s1 = __fmaf_rn(a.y, a.y, s1);
        s2 = __fmaf_rn(a.z, a.z, s2);
        s3 = __fmaf_rn(a.w, a.w, s3);
      }
    }
  }
  const float inv1 = rsqrtf(block512_sum_from128(s0, s1, s2, s3, sh1) / n + post_eps);

  // Pass 2: compute x_new without modifying xr (read-only across all blocks of `row`), overwrite v[u] = x_new in
  // registers, and accumulate ss2 in exact 512-lane order.
  float t0_sum = 0.f, t1_sum = 0.f, t2_sum = 0.f, t3_sum = 0.f;
#pragma unroll
  for (int u = 0; u < CACHE; ++u) {
    const int i = base_off + u * 512;
    if (i < n) {
      const float4 x0 = *reinterpret_cast<const float4*>(xr + i);
      float4 g;
      if (u == t0) {
        g = pg0;
      } else {
        const float4 pw = *reinterpret_cast<const float4*>(post_w + i);
        g = make_float4(__fadd_rn(post_offset, pw.x), __fadd_rn(post_offset, pw.y), __fadd_rn(post_offset, pw.z),
                        __fadd_rn(post_offset, pw.w));
      }
      const float a0 = __fadd_rn(x0.x, rms_value_gain(v[u].x, inv1, g.x));
      const float a1 = __fadd_rn(x0.y, rms_value_gain(v[u].y, inv1, g.y));
      const float a2 = __fadd_rn(x0.z, rms_value_gain(v[u].z, inv1, g.z));
      const float a3 = __fadd_rn(x0.w, rms_value_gain(v[u].w, inv1, g.w));
      const float4 xn =
          has_scale ? make_float4(__fmul_rn(a0, s), __fmul_rn(a1, s), __fmul_rn(a2, s), __fmul_rn(a3, s))
                    : make_float4(a0, a1, a2, a3);
      v[u] = xn;
      t0_sum = __fmaf_rn(xn.x, xn.x, t0_sum);
      t1_sum = __fmaf_rn(xn.y, xn.y, t1_sum);
      t2_sum = __fmaf_rn(xn.z, xn.z, t2_sum);
      t3_sum = __fmaf_rn(xn.w, xn.w, t3_sum);
    }
  }
  if constexpr (CACHE == kNormCache) {
    for (int base = CACHE * 512; base < n; base += 512) {
      const int i = base + base_off;
      if (i < n) {
        const float4 yv = *reinterpret_cast<const float4*>(yr + i);
        const float4 x0 = *reinterpret_cast<const float4*>(xr + i);
        float4 g;
        if (base == t0 * 512) {
          g = pg0;
        } else {
          const float4 pw = *reinterpret_cast<const float4*>(post_w + i);
          g = make_float4(__fadd_rn(post_offset, pw.x), __fadd_rn(post_offset, pw.y), __fadd_rn(post_offset, pw.z),
                          __fadd_rn(post_offset, pw.w));
        }
        const float a0 = __fadd_rn(x0.x, rms_value_gain(yv.x, inv1, g.x));
        const float a1 = __fadd_rn(x0.y, rms_value_gain(yv.y, inv1, g.y));
        const float a2 = __fadd_rn(x0.z, rms_value_gain(yv.z, inv1, g.z));
        const float a3 = __fadd_rn(x0.w, rms_value_gain(yv.w, inv1, g.w));
        const float4 xn =
            has_scale ? make_float4(__fmul_rn(a0, s), __fmul_rn(a1, s), __fmul_rn(a2, s), __fmul_rn(a3, s))
                      : make_float4(a0, a1, a2, a3);
        t0_sum = __fmaf_rn(xn.x, xn.x, t0_sum);
        t1_sum = __fmaf_rn(xn.y, xn.y, t1_sum);
        t2_sum = __fmaf_rn(xn.z, xn.z, t2_sum);
        t3_sum = __fmaf_rn(xn.w, xn.w, t3_sum);
      }
    }
  }
  const float inv2 = rsqrtf(block512_sum_from128(t0_sum, t1_sum, t2_sum, t3_sum, sh2) / n + next_eps);

  // Pass 3: stage this block's disjoint tile range [t0, t1) into Out o in parallel across SMs.
  auto get_v = [&](int idx) {
    float4 res = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int u = 0; u < CACHE; ++u)
      if (u == idx) res = v[u];
    return res;
  };
  for (int u = t0; u < t1; ++u) {
    const int i = base_off + u * 512;
    const bool active = i < n;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    if (active) {
      float4 xn;
      if constexpr (CACHE < kNormCache) {
        xn = get_v(u);
      } else {
        if (u < CACHE) {
          xn = get_v(u);
        } else {
          const float4 yv = *reinterpret_cast<const float4*>(yr + i);
          const float4 pw = *reinterpret_cast<const float4*>(post_w + i);
          const float4 x0 = *reinterpret_cast<const float4*>(xr + i);
          const float s0_v = __fadd_rn(x0.x, rms_value_gain(yv.x, inv1, __fadd_rn(post_offset, pw.x)));
          const float s1_v = __fadd_rn(x0.y, rms_value_gain(yv.y, inv1, __fadd_rn(post_offset, pw.y)));
          const float s2_v = __fadd_rn(x0.z, rms_value_gain(yv.z, inv1, __fadd_rn(post_offset, pw.z)));
          const float s3_v = __fadd_rn(x0.w, rms_value_gain(yv.w, inv1, __fadd_rn(post_offset, pw.w)));
          xn = has_scale ? make_float4(__fmul_rn(s0_v, s), __fmul_rn(s1_v, s), __fmul_rn(s2_v, s), __fmul_rn(s3_v, s))
                         : make_float4(s0_v, s1_v, s2_v, s3_v);
        }
      }
      float4 g;
      if (u == t0) {
        g = ng0;
      } else {
        const float4 nw = *reinterpret_cast<const float4*>(next_w + i);
        g = make_float4(__fadd_rn(next_offset, nw.x), __fadd_rn(next_offset, nw.y), __fadd_rn(next_offset, nw.z),
                        __fadd_rn(next_offset, nw.w));
      }
      a0 = rms_value_gain(xn.x, inv2, g.x);
      a1 = rms_value_gain(xn.y, inv2, g.y);
      a2 = rms_value_gain(xn.z, inv2, g.z);
      a3 = rms_value_gain(xn.w, inv2, g.w);
    }
    store_norm_vec4<STAGE>(o, row, n, n, i, a0, a1, a2, a3, active);
  }

  // Pass 4: zero-spin atomic arrive on Scratch::round_count[row].  Only the last block of `row` writes xr, after all
  // other segs - 1 blocks have finished reading xr and exited.
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    const bool is_last = atomicAdd(count + row, 1) + 1 == segs;
    if (is_last) {
      __threadfence();
      count[row] = 0;  // zero between stream-ordered launches and CUDA graph replays
    }
    s_last = is_last ? 1 : 0;
  }
  __syncthreads();
  if (!s_last) return;

#pragma unroll
  for (int u = 0; u < CACHE; ++u) {
    const int i = base_off + u * 512;
    if (i < n) *reinterpret_cast<float4*>(xr + i) = v[u];
  }
  if constexpr (CACHE == kNormCache) {
    for (int base = CACHE * 512; base < n; base += 512) {
      const int i = base + base_off;
      if (i < n) {
        const float4 yv = *reinterpret_cast<const float4*>(yr + i);
        const float4 pw = *reinterpret_cast<const float4*>(post_w + i);
        const float4 x0 = *reinterpret_cast<const float4*>(xr + i);
        const float a0 = __fadd_rn(x0.x, rms_value_gain(yv.x, inv1, __fadd_rn(post_offset, pw.x)));
        const float a1 = __fadd_rn(x0.y, rms_value_gain(yv.y, inv1, __fadd_rn(post_offset, pw.y)));
        const float a2 = __fadd_rn(x0.z, rms_value_gain(yv.z, inv1, __fadd_rn(post_offset, pw.z)));
        const float a3 = __fadd_rn(x0.w, rms_value_gain(yv.w, inv1, __fadd_rn(post_offset, pw.w)));
        *reinterpret_cast<float4*>(xr + i) =
            has_scale ? make_float4(__fmul_rn(a0, s), __fmul_rn(a1, s), __fmul_rn(a2, s), __fmul_rn(a3, s))
                      : make_float4(a0, a1, a2, a3);
      }
    }
  }
}

// Gemma 4's per-layer inputs (E2B, E4B): pli = (rmsnorm(y) (offset + w) + pli * table_scale) * mix over each of a
// row's dim-wide slices (blockIdx.y), y the scaled projection of the row, pli its table row.  A block of 512 a slice,
// rms_inv's order: a row's bits whatever the rows.
__global__ void __launch_bounds__(512, 2) k_per_layer_inputs(const float* y, int ldy, float* pli, int ldp, int dim,
                                                             const float* w, float offset, float eps,
                                                             float table_scale, float mix) {
  pdl_trigger();
  const float* yr = y + size_t(blockIdx.x) * ldy + size_t(blockIdx.y) * dim;
  float* pr = pli + size_t(blockIdx.x) * ldp + size_t(blockIdx.y) * dim;
  float yv[kNormCache], wv[kNormCache];
  const float inv = rms_inv(yr, w, dim, eps, yv, wv);
  auto put = [&](int i, float v) { pr[i] = __fmul_rn(__fadd_rn(v, __fmul_rn(pr[i], table_scale)), mix); };
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = threadIdx.x + u * 512;
    if (i < dim) put(i, rms_value<true>(yv[u], inv, offset, wv[u]));
  }
  for (int i = threadIdx.x + kNormCache * 512; i < dim; i += 512) put(i, rms_value<true>(yr[i], inv, offset, w[i]));
}

// g = act(g) * p, dim values a row (Gemma 4's per-layer gate; act as swiglu's)
__global__ void k_per_layer_gate(float* g, int ldg, const float* p, int ldp, int dim, int act) {
  pdl_trigger();
  float* gr = g + size_t(blockIdx.y) * ldg;
  const float* pr = p + size_t(blockIdx.y) * ldp;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < dim; i += gridDim.x * blockDim.x)
    gr[i] = __fmul_rn(glu_act(act, gr[i]), pr[i]);
}

// x *= s, each value one correctly rounded product.  Launched as a dependent (scale_rows on a Launch: lora_down's
// scale), it starts before the kernel that writes x has ended, so it waits for it first.
__global__ void k_scale_rows(float* x, int ld, int n, float s) {
  pdl_trigger();
  pdl_wait();
  float* r = x + size_t(blockIdx.y) * ld;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) r[i] = __fmul_rn(r[i], s);
}

// x (+ y, the sum not contracted), rounded to bf16 where BF16 (round_rows_bf16, add_rows_bf16), else kept in float32
// (add_rows).  grid (column blocks, row blocks): a block's rows y, y + gridDim.y, ... (a pass's rows past 65,535).
template <bool BF16>
__global__ void k_add_rows(float* x, int ld, int n, const float* y, int ldy, int rows) {
  pdl_trigger();
  for (int row = blockIdx.y; row < rows; row += gridDim.y) {
    float* r = x + size_t(row) * ld;
    const float* a = y ? y + size_t(row) * ldy : nullptr;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
      const float v = a ? __fadd_rn(r[i], a[i]) : r[i];
      r[i] = BF16 ? __bfloat162float(__float2bfloat16_rn(v)) : v;
    }
  }
}

// ---- softcap_rows -------------------------------------------------------------------------
__global__ void k_softcap_rows(float* logits, int ld, int V, float cap, float scale) {
  pdl_trigger();
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (v >= V) return;
  float* p = logits + size_t(r) * ld + v;
  const float x = *p * scale;
  if (isfinite(x)) *p = cap > 0.f ? cap * tanhf(x / cap) : x;
}

}  // namespace

namespace {

template <class TIn>
void launch_rmsnorm_block(const TIn* x, int ldx, const float* w, float offset, float eps, Out o, int ldy, int rows,
                          int n, cudaStream_t st) {
  constexpr uintptr_t kInAlign = std::is_same_v<TIn, float> ? 16 : 8;
  const NormStage stage = norm_stage_of(o);
  const bool vec4 = (n & 3) == 0 && (ldx & 3) == 0 && norm_aligned(x, kInAlign) && norm_aligned(w, 16) &&
                    norm_out_aligned_vec4(o, stage, ldy, n);
  if (vec4) {
    auto run = [&](auto cache_tag) {
      constexpr int C = decltype(cache_tag)::value;
      switch (stage) {
        case NormStage::Q8: k_rmsnorm<TIn, NormStage::Q8, 4, C><<<rows, 128, 0, st>>>(x, ldx, w, offset, eps, o, ldy, n); break;
        case NormStage::F32: k_rmsnorm<TIn, NormStage::F32, 4, C><<<rows, 128, 0, st>>>(x, ldx, w, offset, eps, o, ldy, n); break;
        case NormStage::HiOnly: k_rmsnorm<TIn, NormStage::HiOnly, 4, C><<<rows, 128, 0, st>>>(x, ldx, w, offset, eps, o, ldy, n); break;
        case NormStage::Split3: k_rmsnorm<TIn, NormStage::Split3, 4, C><<<rows, 128, 0, st>>>(x, ldx, w, offset, eps, o, ldy, n); break;
        case NormStage::Plain: k_rmsnorm<TIn, NormStage::Plain, 4, C><<<rows, 128, 0, st>>>(x, ldx, w, offset, eps, o, ldy, n); break;
      }
    };
    if (n <= 8 * 512) run(std::integral_constant<int, 8>{});
    else run(std::integral_constant<int, kNormCache>{});
    return;
  }
  k_rmsnorm<TIn, NormStage::Plain, 1, kNormCache><<<rows, 512, 0, st>>>(x, ldx, w, offset, eps, o, ldy, n);
}

void launch_rmsnorm_spread(const float* x, int ldx, const float* w, float offset, float eps, Out o, int ldy, int rows,
                           int n, cudaStream_t st) {
  const NormStage stage = norm_stage_of(o);
  const bool vec4 = (n & 3) == 0 && (ldx & 3) == 0 && norm_aligned(x, 16) && norm_aligned(w, 16) &&
                    norm_out_aligned_vec4(o, stage, ldy, n);
  const dim3 grid(rows, ceil_div(n, 512));
  if (vec4) k_rmsnorm_spread<4><<<grid, 128, 0, st>>>(x, ldx, w, offset, eps, o, ldy, n);
  else k_rmsnorm_spread<1><<<grid, 512, 0, st>>>(x, ldx, w, offset, eps, o, ldy, n);
}

template <Q8Also ALSO>
void launch_rmsnorm_q8(const float* x, int ldx, const float* w, float offset, float eps, Out o, int ldy, int rows,
                       int n, cudaStream_t st) {
  bool vec4 = (n % 32 == 0) && (ldx & 3) == 0 && norm_aligned(x, 16) && norm_aligned(w, 16) &&
              norm_aligned(o.q8, 4) && (!o.also || norm_aligned(o.also, 16));
  if constexpr (ALSO == Q8Also::Float) vec4 = vec4 && (ldy & 3) == 0 && norm_aligned(o.y, 16);
  if constexpr (ALSO == Q8Also::Split)
    vec4 = vec4 && norm_aligned(o.hi, 8) && norm_aligned(o.mid, 8) && norm_aligned(o.lo, 8);
  const dim3 grid(rows, ceil_div(n, 512));
  if (vec4) k_rmsnorm_q8<ALSO, 4><<<grid, 128, 0, st>>>(x, ldx, w, offset, eps, o, ldy, n);
  else k_rmsnorm_q8<ALSO, 1><<<grid, 512, 0, st>>>(x, ldx, w, offset, eps, o, ldy, n);
}

}  // namespace

void rmsnorm(const float* x, int ldx, const float* w, float offset, float eps, float* y, int ldy, int rows, int n,
             cudaStream_t st) {
  // Every path preserves the 512-lane block512_sum order: rmsnorm and rmsnorm_split give the same bits.  In place a
  // row's blocks of the spread would read what another of them wrote: one block a row reads it whole first.
  Out o{y, nullptr, nullptr};
  if (rows <= 16 && x != y) launch_rmsnorm_spread(x, ldx, w, offset, eps, o, ldy, rows, n, st);
  else launch_rmsnorm_block(x, ldx, w, offset, eps, o, ldy, rows, n, st);
}

void rmsnorm_rows(const float* x, int ldx, const int* at, const float* w, float offset, float eps, float* y, int ldy,
                  int rows, int n, cudaStream_t st) {
  if (rows < 1 || rows > kDraftGroupRows)
    throw std::runtime_error("rmsnorm_rows: expected 1.." + std::to_string(kDraftGroupRows) + " rows");
  RowsAt ra{};
  std::copy(at, at + rows, ra.row);
  Out o{};
  o.y = y;
  // The block size and the tiles of k_rmsnorm_spread, which rmsnorm launches for as many rows: the same sums.
  const bool vec4 = (n & 3) == 0 && (ldx & 3) == 0 && (ldy & 3) == 0 && norm_aligned(x, 16) && norm_aligned(w, 16) &&
                    norm_aligned(y, 16);
  const dim3 grid(rows, ceil_div(n, 512));
  if (vec4) k_rmsnorm_spread_at<4><<<grid, 128, 0, st>>>(x, ldx, ra, w, offset, eps, o, ldy, n);
  else k_rmsnorm_spread_at<1><<<grid, 512, 0, st>>>(x, ldx, ra, w, offset, eps, o, ldy, n);
}

void rmsnorm_split(const float* x, int ldx, const float* w, float offset, float eps, int rows, int n,
                   const Launch& L, bool q8, float* also, bool hi_only) {
  Out o = split_out(L, rows, n, q8);
  if (hi_only && rows <= 16 && !q8) {
    o.mid = nullptr;
    o.lo = nullptr;
  }
  o.also = also;
  if (q8 && (rows <= 16 || L.round_rows))  // a round's rows, a wide round's too: the round's layout
    launch_rmsnorm_q8<Q8Also::None>(x, ldx, w, offset, eps, o, n, rows, n, L.st);
  else if (rows <= 16) launch_rmsnorm_spread(x, ldx, w, offset, eps, o, n, rows, n, L.st);
  else launch_rmsnorm_block(x, ldx, w, offset, eps, o, n, rows, n, L.st);
}

void rmsnorm_q8_split(const float* x, int ldx, const float* w, float offset, float eps, int rows, int n,
                      const Launch& L) {
  if (rows < 1 || rows > 16 || n <= 0 || n % 32)
    throw std::runtime_error("rmsnorm_q8_split: expected 1..16 rows of complete Q8 groups");
  Out o = split_out(L, rows, n, true);
  const Out parts = split_out(L, rows, n);
  o.hi = parts.hi;
  o.mid = parts.mid;
  o.lo = parts.lo;
  launch_rmsnorm_q8<Q8Also::Split>(x, ldx, w, offset, eps, o, n, rows, n, L.st);
}

void rmsnorm_q8_inputs(const NormRows* in, int inputs, int rows, int n, const Launch& L) {
  if (inputs < 1 || inputs > kRoundGroupInputs || rows < 1 || rows > (L.round_rows ? FLYX_MAX_WIDE_ROWS : 16) ||
      n <= 0 || n % 32)
    throw std::runtime_error("rmsnorm_q8_inputs: expected a round's rows of complete Q8 groups of up to 3 inputs");
  // The inputs' rows one after the other, laid out as a round's (split_out's q8 rows of each input); a wide round's
  // rows a part after the other, a launch a part, as its group's launches read them (round_parts).
  const Scratch& sc = scratch(L);
  check_fits(size_t(inputs) * rows * n, sc.q8_round_cap, "a group's inputs in 8 bits");
  RoundPart parts[kRoundParts16];
  const int n_parts = round_parts(rows, L, parts);
  for (int p = 0; p < n_parts; ++p) {
    const size_t before = size_t(inputs) * parts[p].row0 * n;  // the values of the parts before
    NormInputs ni{};
    bool vec4 = (n % 32 == 0) && norm_aligned(sc.q8 + before, 4);
    for (int g = 0; g < inputs; ++g) {
      ni.x[g] = in[g].x + size_t(parts[p].row0) * in[g].ldx;
      ni.w[g] = in[g].w;
      ni.ldx[g] = in[g].ldx;
      ni.offset[g] = in[g].offset;
      ni.eps[g] = in[g].eps;
      vec4 = vec4 && (in[g].ldx & 3) == 0 && norm_aligned(ni.x[g], 16) && norm_aligned(ni.w[g], 16);
    }
    Out o{};  // the 8-bit rows alone, each member by its name
    o.q8 = sc.q8 + before;
    o.q8_d = sc.q8_scale + before / 32;
    o.q8_sums = sc.q8_sums + before / 16;
    o.q8_k = n;
    const dim3 grid(parts[p].rows, ceil_div(n, 512), inputs);
    if (vec4) k_rmsnorm_q8_inputs<4><<<grid, 128, 0, L.st>>>(ni, o, n);
    else k_rmsnorm_q8_inputs<1><<<grid, 512, 0, L.st>>>(ni, o, n);
  }
}

void rmsnorm_moe_q8(const float* x, int ldx, const float* w, float offset, float eps, float* y, int ldy, int rows,
                    int n, const MoeScratch& sc, bool mins, cudaStream_t st) {
  Out o{y, nullptr, nullptr, nullptr, sc.q8_a, sc.q8_d, mins ? sc.q8_s : nullptr, n};
  launch_rmsnorm_q8<Q8Also::Float>(x, ldx, w, offset, eps, o, ldy, rows, n, st);
}

void embed(const int* tokens, const bf16* E, int H, float* x, int rows, cudaStream_t st) {
  k_embed<<<rows, 256, 0, st>>>(tokens, E, H, x);
}

void embed(const int* tokens, const bf16* E, int H, bf16* x, int rows, cudaStream_t st) {
  k_embed16<<<rows, 256, 0, st>>>(tokens, E, H, x);
}

void rmsnorm(const bf16* x, int ldx, const float* w, float offset, float eps, float* y, int ldy, int rows, int n,
             cudaStream_t st) {
  launch_rmsnorm_block(x, ldx, w, offset, eps, Out{y, nullptr, nullptr}, ldy, rows, n, st);
}

void rmsnorm_split(const bf16* x, int ldx, const float* w, float offset, float eps, int rows, int n, const Launch& L,
                   bool q8) {
  if (rows <= 16) throw std::runtime_error("rmsnorm_split: bf16 rows are a prefill pass's (more than 16 rows)");
  launch_rmsnorm_block(x, ldx, w, offset, eps, split_out(L, rows, n, q8), n, rows, n, L.st);
}

void build_rows(const DevParams* P, const int* drafts, int fill, int* tokens, int rows, cudaStream_t st) {
  k_build_rows<<<1, 32, 0, st>>>(P, drafts, fill, tokens, rows);
}

namespace {
// RELU2's rows by k_relu2_4 where they and o are aligned in fours (false: not taken, k_swiglu's), a programmatic
// dependent of the kernel before where `dependent`.
bool relu2_rows4(const float* u, int ld, int I, float limit, const Out& o, int ld_out, int rows, bool dependent,
                 cudaStream_t st) {
  const NormStage stage = norm_stage_of(o);
  if (ld % 4 != 0 || !norm_aligned(u, 16) || !norm_out_aligned_vec4(o, stage, ld_out, I)) return false;
  norm_stage_visit(stage, [&](auto s) {
    launch_dependent_if(dependent, k_relu2_4<decltype(s)::value>, dim3(rows, ceil_div(I, 512)), dim3(128), 0, -1, st,
                        u, ld, I, limit, o, ld_out);
  });
  return true;
}

void launch_swiglu_plain(const float* gu, int ld, int I, const Out& o, int ld_out, int rows, int act, bool exact,
                         float limit, bool dependent, cudaStream_t st) {
  if (rows <= 0 || I <= 0) return;
  if (act == FLYX_MOE_RELU2) {
    if (relu2_rows4(gu, ld, I, limit, o, ld_out, rows, dependent, st)) return;
  } else {
    const NormStage stage = norm_stage_of(o);
    if ((I & 3) == 0 && (ld & 3) == 0 && norm_aligned(gu, 16) && norm_out_aligned_vec4(o, stage, ld_out, I)) {
      norm_stage_visit(stage, [&](auto s) {
        launch_dependent_if(dependent, k_swiglu_vec4<decltype(s)::value>, dim3(rows, ceil_div(I, 1024)), dim3(256), 0,
                            -1, st, gu, ld, I, o, ld_out, act, exact);
      });
      return;
    }
  }
  launch_dependent_if(dependent, k_swiglu, dim3(rows, ceil_div(I, 512)), dim3(256), 0, -1, st, gu, ld, I, o, ld_out,
                      rows, act, exact, limit);
}
}  // namespace

void swiglu(const float* gu, int ld, int I, float* out, int ld_out, int rows, cudaStream_t st, int act, bool exact,
            float limit) {
  launch_swiglu_plain(gu, ld, I, Out{out, nullptr, nullptr}, ld_out, rows, act, exact, limit, false, st);
}

void swiglu(const float* gu, int ld, int I, float* out, int ld_out, int rows, const Launch& L, int act, bool exact,
            float limit) {
  launch_swiglu_plain(gu, ld, I, Out{out, nullptr, nullptr}, ld_out, rows, act, exact, limit, pdl_on(L), L.st);
}

namespace {
bool spans_disjoint(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
  if (!a || !b || a_bytes == 0 || b_bytes == 0) return true;
  const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
  const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
  return (pa < pb && (pb - pa) >= a_bytes) || (pb < pa && (pa - pb) >= b_bytes);
}
}  // namespace

void norm_add(float* x, int ldx, const float* y, int ldy, const float* w, float offset, float eps,
              const float* scale, int rows, int n, cudaStream_t st) {
  if (rows <= 0 || n <= 0) return;
  const bool vec4 = (n & 3) == 0 && (ldx & 3) == 0 && (ldy & 3) == 0 && norm_aligned(x, 16) &&
                    norm_aligned(y, 16) && norm_aligned(w, 16);
  if (rows <= 16 && n > 512) {
    const bool disjoint = [&]() {
      if (rows > 1 && (ldx < 0 || ldy < 0)) return false;
      const size_t x_bytes = (rows > 1 ? size_t(rows - 1) * size_t(ldx) + size_t(n) : size_t(n)) * sizeof(float);
      const size_t y_bytes = (rows > 1 ? size_t(rows - 1) * size_t(ldy) + size_t(n) : size_t(n)) * sizeof(float);
      return spans_disjoint(x, x_bytes, y, y_bytes);
    }();
    if (disjoint) {
      const dim3 grid(rows, ceil_div(n, 512));
      if (vec4) k_norm_add_spread<4><<<grid, 128, 0, st>>>(x, ldx, y, ldy, w, offset, eps, scale, n);
      else k_norm_add_spread<1><<<grid, 512, 0, st>>>(x, ldx, y, ldy, w, offset, eps, scale, n);
      return;
    }
  }
  if (vec4) {
    k_norm_add<4, 8><<<rows, 128, 0, st>>>(x, ldx, y, ldy, w, offset, eps, scale, n);
  } else if ((n & 1) == 0 && (ldx & 1) == 0 && (ldy & 1) == 0 && norm_aligned(x, 8) && norm_aligned(y, 8) &&
             norm_aligned(w, 8)) {
    k_norm_add<2, kNormCache><<<rows, 256, 0, st>>>(x, ldx, y, ldy, w, offset, eps, scale, n);
  } else {
    k_norm_add<1, kNormCache><<<rows, 512, 0, st>>>(x, ldx, y, ldy, w, offset, eps, scale, n);
  }
}

bool sandwich_q8_takes(int n, int round_rows, [[maybe_unused]] int round_most) {
  if (n <= 0 || n % 32 != 0) return false;
  if (n <= kSandwichQ8) return true;
  return round_rows >= 1 && round_rows <= FLYX_MAX_ROWS;
}

void norm_add_rmsnorm_split(float* x, int ldx, const float* y, int ldy, const float* post_w, float post_offset,
                            float post_eps, const float* scale, const float* next_w, float next_offset,
                            float next_eps, int rows, int n, const Launch& L, bool q8, float* also, bool hi_only) {
  if (rows <= 0 || n <= 0) return;
  if (q8 && n % 32 != 0) throw std::runtime_error("norm_add_rmsnorm_split: q8 requires n % 32 == 0");
  Out o = split_out(L, rows, n, q8);
  if (hi_only && rows <= 16 && !q8) {
    o.mid = nullptr;
    o.lo = nullptr;
  }
  o.also = also;
  const NormStage stage = norm_stage_of(o);
  const bool vec4 = (n & 3) == 0 && (ldx & 3) == 0 && (ldy & 3) == 0 && norm_aligned(x, 16) && norm_aligned(y, 16) &&
                    norm_aligned(post_w, 16) && norm_aligned(next_w, 16) && norm_out_aligned_vec4(o, stage, n, n);
  const int spread_from = (stage == NormStage::Q8) ? kSandwichQ8 : (8 * 512);
  const Scratch& sc = scratch(L);
  if (vec4 && rows <= FLYX_MAX_ROWS && n > spread_from && stage != NormStage::Plain && sc.round_count &&
      sc.round_count_cap >= size_t(rows)) {
    const int tiles = ceil_div(n, 512);
    const int max_segs = std::min(tiles, device_sm_count() / rows);
    if (max_segs >= 2) {
      const bool disjoint = [&]() {
        if (rows > 1 && (ldx < n || ldy < 0)) return false;
        const size_t x_bytes = (rows > 1 ? size_t(rows - 1) * size_t(ldx) + size_t(n) : size_t(n)) * sizeof(float);
        const size_t y_bytes = (rows > 1 ? size_t(rows - 1) * size_t(ldy) + size_t(n) : size_t(n)) * sizeof(float);
        const size_t out_vals = size_t(rows) * size_t(n);
        if (!spans_disjoint(x, x_bytes, y, y_bytes)) return false;
        auto out_disjoint = [&](const void* p, size_t bytes) {
          return spans_disjoint(x, x_bytes, p, bytes) && spans_disjoint(y, y_bytes, p, bytes);
        };
        if (o.also && !out_disjoint(o.also, out_vals * sizeof(float))) return false;
        if (!out_disjoint(sc.round_count, size_t(rows) * sizeof(int))) return false;
        switch (stage) {
          case NormStage::Q8:
            return out_disjoint(o.q8, out_vals) && out_disjoint(o.q8_d, (out_vals / 32) * sizeof(float)) &&
                   (!o.q8_sums || out_disjoint(o.q8_sums, (out_vals / 16) * sizeof(float)));
          case NormStage::HiOnly: return out_disjoint(o.hi, out_vals * sizeof(bf16));
          case NormStage::Split3:
            return out_disjoint(o.hi, out_vals * sizeof(bf16)) && out_disjoint(o.mid, out_vals * sizeof(bf16)) &&
                   out_disjoint(o.lo, out_vals * sizeof(bf16));
          case NormStage::F32: return out_disjoint(o.f32, out_vals * sizeof(float));
          case NormStage::Plain: return false;
        }
        return false;
      }();
      if (disjoint) {
        const int per_cta = ceil_div(tiles, max_segs);
        const int segs = ceil_div(tiles, per_cta);
        auto run_spread = [&](auto cache_tag) {
          constexpr int C = decltype(cache_tag)::value;
          const dim3 grid(rows, segs);
          switch (stage) {
            case NormStage::HiOnly:
              launch_dependent(k_norm_add_rmsnorm_spread<NormStage::HiOnly, C>, grid, dim3(128), L, x, ldx, y, ldy,
                               post_w, post_offset, post_eps, scale, next_w, next_offset, next_eps, o, n,
                               sc.round_count);
              break;
            case NormStage::Split3:
              launch_dependent(k_norm_add_rmsnorm_spread<NormStage::Split3, C>, grid, dim3(128), L, x, ldx, y, ldy,
                               post_w, post_offset, post_eps, scale, next_w, next_offset, next_eps, o, n,
                               sc.round_count);
              break;
            case NormStage::F32:
              launch_dependent(k_norm_add_rmsnorm_spread<NormStage::F32, C>, grid, dim3(128), L, x, ldx, y, ldy,
                               post_w, post_offset, post_eps, scale, next_w, next_offset, next_eps, o, n,
                               sc.round_count);
              break;
            case NormStage::Q8:
              launch_dependent(k_norm_add_rmsnorm_spread<NormStage::Q8, C>, grid, dim3(128), L, x, ldx, y, ldy, post_w,
                               post_offset, post_eps, scale, next_w, next_offset, next_eps, o, n, sc.round_count);
              break;
            case NormStage::Plain: break;
          }
        };
        if (n <= 8 * 512) run_spread(std::integral_constant<int, 8>{});
        else run_spread(std::integral_constant<int, kNormCache>{});
        return;
      }
    }
  }
  auto dispatch = [&](auto vec_tag, auto cache_tag) {
    constexpr int V = decltype(vec_tag)::value;
    constexpr int C = decltype(cache_tag)::value;
    const dim3 block(512 / V);
    switch (stage) {
      case NormStage::HiOnly:
        launch_dependent(k_norm_add_rmsnorm<NormStage::HiOnly, V, C>, dim3(rows), block, L, x, ldx, y, ldy, post_w,
                         post_offset, post_eps, scale, next_w, next_offset, next_eps, o, n);
        break;
      case NormStage::Split3:
        launch_dependent(k_norm_add_rmsnorm<NormStage::Split3, V, C>, dim3(rows), block, L, x, ldx, y, ldy, post_w,
                         post_offset, post_eps, scale, next_w, next_offset, next_eps, o, n);
        break;
      case NormStage::F32:
        launch_dependent(k_norm_add_rmsnorm<NormStage::F32, V, C>, dim3(rows), block, L, x, ldx, y, ldy, post_w,
                         post_offset, post_eps, scale, next_w, next_offset, next_eps, o, n);
        break;
      case NormStage::Q8:
        launch_dependent(k_norm_add_rmsnorm<NormStage::Q8, V, C>, dim3(rows), block, L, x, ldx, y, ldy, post_w,
                         post_offset, post_eps, scale, next_w, next_offset, next_eps, o, n);
        break;
      case NormStage::Plain:
        launch_dependent(k_norm_add_rmsnorm<NormStage::Plain, 1, kNormCache>, dim3(rows), dim3(512), L, x, ldx, y, ldy,
                         post_w, post_offset, post_eps, scale, next_w, next_offset, next_eps, o, n);
        break;
    }
  };
  if (vec4) {
    dispatch(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{});
  } else if ((n & 1) == 0 && (ldx & 1) == 0 && (ldy & 1) == 0 && norm_aligned(x, 8) && norm_aligned(y, 8) &&
             norm_aligned(post_w, 8) && norm_aligned(next_w, 8) && norm_out_aligned_vec2(o, stage, n, n)) {
    dispatch(std::integral_constant<int, 2>{}, std::integral_constant<int, kNormCache>{});
  } else {
    launch_dependent(k_norm_add_rmsnorm<NormStage::Plain, 1, kNormCache>, dim3(rows), dim3(512), L, x, ldx, y, ldy,
                     post_w, post_offset, post_eps, scale, next_w, next_offset, next_eps, o, n);
  }
}

void per_layer_inputs(const float* y, int ldy, float* pli, int ldp, int layers, int dim, const float* w, float offset,
                      float eps, float table_scale, float mix, int rows, cudaStream_t st) {
  if (rows > 0 && layers > 0 && dim > 0)
    k_per_layer_inputs<<<dim3(rows, layers), 512, 0, st>>>(y, ldy, pli, ldp, dim, w, offset, eps, table_scale, mix);
}

void per_layer_gate(float* g, int ldg, const float* p, int ldp, int dim, int act, int rows, cudaStream_t st) {
  if (rows > 0 && dim > 0) k_per_layer_gate<<<dim3((dim + 255) / 256, rows), 256, 0, st>>>(g, ldg, p, ldp, dim, act);
}

void scale_rows(float* x, int ld, int n, float s, int rows, cudaStream_t st) {
  if (rows > 0 && n > 0 && s != 1.f)
    k_scale_rows<<<dim3(std::min(ceil_div(n, 256), 32), rows), 256, 0, st>>>(x, ld, n, s);
}

void scale_rows(float* x, int ld, int n, float s, int rows, const Launch& L) {
  if (rows > 0 && n > 0 && s != 1.f)
    launch_dependent(k_scale_rows, dim3(std::min(ceil_div(n, 256), 32), rows), dim3(256), L, x, ld, n, s);
}

// A row a block in grid.y, which holds 65,535: longer calls (a prompt pass's expert pairs, its rows times top_k) take
// the rows past it in strides of the grid (k_add_rows).  Each value is its own, so the stride changes no bit.
constexpr int kRoundRowsGridY = 65535;

void round_rows_bf16(float* x, int ld, int n, int rows, cudaStream_t st) {
  if (rows > 0 && n > 0)
    k_add_rows<true><<<dim3(std::min(ceil_div(n, 256), 32), std::min(rows, kRoundRowsGridY)), 256, 0, st>>>(
        x, ld, n, nullptr, 0, rows);
}

void add_rows_bf16(float* x, int ld, const float* y, int ldy, int n, int rows, cudaStream_t st) {
  if (rows > 0 && n > 0)
    k_add_rows<true><<<dim3(std::min(ceil_div(n, 256), 32), std::min(rows, kRoundRowsGridY)), 256, 0, st>>>(
        x, ld, n, y, ldy, rows);
}

void add_rows(float* x, int ld, const float* y, int ldy, int n, int rows, cudaStream_t st) {
  if (rows > 0 && n > 0)
    k_add_rows<false><<<dim3(std::min(ceil_div(n, 256), 32), std::min(rows, kRoundRowsGridY)), 256, 0, st>>>(
        x, ld, n, y, ldy, rows);
}

void swiglu_split(const float* gu, int ld, int I, int rows, const Launch& L, bool q8, float* also,
                  const LoraGlu& lora, int act, bool exact, float limit) {
  Out o = split_out(L, rows, I, q8);
  o.also = also;
  if (!lora.active()) {
    launch_swiglu_plain(gu, ld, I, o, I, rows, act, exact, limit, pdl_on(L), L.st);
    return;
  }
  if (act == FLYX_MOE_RELU2)
    throw std::logic_error("swiglu_split: an adapter's products require a gated activation (not RELU2)");
  if (lora.packed) {
    if (!lora.u || lora.gate_rank4 < 0 || lora.gate_rank8 < 0 || lora.up_rank4 < 0 || lora.up_rank8 < 0 ||
        (lora.gate_rank4 > 0 && (!lora.gate_q4 || !lora.gate_s4)) ||
        (lora.gate_rank8 > 0 && (!lora.gate_q8 || !lora.gate_s8)) ||
        (lora.up_rank4 > 0 && (!lora.up_q4 || !lora.up_s4)) ||
        (lora.up_rank8 > 0 && (!lora.up_q8 || !lora.up_s8)))
      throw std::logic_error("swiglu_split: invalid packed LoraGlu ranks or pointers");
    if (rows <= 0 || I <= 0) return;
    if (rows == 1) {
      launch_dependent(k_swiglu_lora_packed<1>, dim3(1, ceil_div(I, 64)), dim3(256), L, gu, ld, I, o, I, rows, lora,
                       act, exact);
    } else {
      launch_dependent(k_swiglu_lora_packed<8>, dim3(ceil_div(rows, 8), ceil_div(I, 64)), dim3(256), L, gu, ld, I, o,
                       I, rows, lora, act, exact);
    }
    return;
  }
  if (lora.gate_rank < 0 || lora.up_rank < 0 || (lora.gate_rank % 8) != 0 || (lora.up_rank % 8) != 0 ||
      (lora.gate_rank > 0 && (!lora.gate_b || (lora.gate_u_col % 4) != 0)) ||
      (lora.up_rank > 0 && (!lora.up_b || (lora.up_u_col % 4) != 0)) || !lora.u || (lora.ldu % 4) != 0 ||
      (reinterpret_cast<uintptr_t>(lora.u) % 16) != 0)
    throw std::logic_error("swiglu_split: invalid LoraGlu ranks, offsets, pointers, or u alignment");
  if (rows <= 0 || I <= 0) return;
  const int want = opts(L).lora_lanes;
  const int g_gate = lora_lanes(lora.gate_rank, want);
  const int g_up = lora_lanes(lora.up_rank, want);
  const int max_g = std::max(g_gate, g_up);
  // 128 threads/block (256 outputs/block) doubles CTA parallelism at rows == 1.  For multi-row rounds (e.g. 8-way
  // speculation), tiling RT rows per CTA reads B_gate / B_up ONCE across RT rows instead of RT times (0-ULP identical
  // to RT = 1).  MAX_G == 8 uses RT = 4 to keep registers well below spill thresholds.
  auto launch = [&](auto max_g_tag, auto rt_tag) {
    constexpr int kMaxG = decltype(max_g_tag)::value;
    constexpr int kRT = decltype(rt_tag)::value;
    const dim3 grid(ceil_div(rows, kRT), ceil_div(I, 256));
    launch_dependent(k_swiglu_lora<kMaxG, kRT>, grid, dim3(128), L, gu, ld, I, o, I, rows, lora, g_gate, g_up, act,
                     exact);
  };
  auto go_g = [&](auto max_g_tag) {
    constexpr int kMaxG = decltype(max_g_tag)::value;
    if (rows == 1) {
      launch(max_g_tag, std::integral_constant<int, 1>{});
    } else {
      if constexpr (kMaxG <= 4) launch(max_g_tag, std::integral_constant<int, 8>{});
      else launch(max_g_tag, std::integral_constant<int, 4>{});
    }
  };
  if (max_g <= 1) go_g(std::integral_constant<int, 1>{});
  else if (max_g <= 2) go_g(std::integral_constant<int, 2>{});
  else if (max_g <= 4) go_g(std::integral_constant<int, 4>{});
  else go_g(std::integral_constant<int, 8>{});
}

namespace {

// K/V in tiers: a part of positions [from, min(cap, P->position + pos_add + span)) of a layer's K and
// V (kv_stage), from where they are (page-locked host memory past the device part) to their views (the staging).
// Every thread keeps four loads of each in flight: the bus's latency, not the GPU, sets the speed.
__global__ void k_kv_stage(const uint4* k, uint4* vk, const uint4* v, uint4* vv, size_t row16, int from, int cap,
                           const DevParams* P, int pos_add, int span, KvStagePart part, int per_row,
                           KvStageScales sc) {
  const int at = P->position + pos_add;
  const int first = part == kStagePass ? max(from, at) : from;
  const int end = min(cap, part == kStageBefore ? at : at + span);
  if (end <= first) return;
  if (sc.ks) {  // the positions' scales
    const size_t lo = size_t(first) * sc.nkv, n = size_t(end - first) * sc.nkv;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
      sc.vks[lo + i] = sc.ks[lo + i];
      sc.vvs[lo + i] = sc.vs[lo + i];
    }
  }
  const int r0 = first / per_row, r1 = (end + per_row - 1) / per_row;  // the rows holding them
  const size_t lo = size_t(r0) * row16, n = size_t(r1 - r0) * row16;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += 4 * stride) {
    uint4 a[4], b[4];
#pragma unroll
    for (int u = 0; u < 4; ++u)
      if (i + u * stride < n) a[u] = k[lo + i + u * stride], b[u] = v[lo + i + u * stride];
#pragma unroll
    for (int u = 0; u < 4; ++u)
      if (i + u * stride < n) vk[lo + i + u * stride] = a[u], vv[lo + i + u * stride] = b[u];
  }
}

}  // namespace

void kv_stage(const void* k, void* vk, const void* v, void* vv, size_t row, int from, int cap, const DevParams* P,
              int pos_add, int span, KvStagePart part, int blocks, cudaStream_t st, int per_row,
              const KvStageScales& scales) {
  k_kv_stage<<<blocks, 256, 0, st>>>(static_cast<const uint4*>(k), static_cast<uint4*>(vk),
                                     static_cast<const uint4*>(v), static_cast<uint4*>(vv), row / 16, from, cap, P,
                                     pos_add, span, part, per_row, scales);
}

namespace {

__global__ void k_kv_stage_ring(const uint4* k, uint4* vk, const uint4* v, uint4* vv, size_t row16, int sink,
                                int ring_base, int ring, int from, int cap, const DevParams* P, int pos_add, int span,
                                KvStagePart part, KvStageScales sc) {
  const int at = P->position + pos_add;
  const int first = part == kStagePass ? max(from, at) : from;
  const int end = min(cap, part == kStageBefore ? at : at + span);
  if (end <= first) return;
  const int tail = ring - ring_base;
  auto slot_of = [&](int pos) { return ring <= 0 || pos < sink ? pos : ring_base + (pos - sink) % tail; };
  if (sc.ks) {
    const int npos = end - first;
    const size_t total = size_t(npos) * sc.nkv;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += size_t(gridDim.x) * blockDim.x) {
      const int pos = first + int(i / size_t(sc.nkv));
      const int h = int(i % size_t(sc.nkv));
      const int src = slot_of(pos);
      sc.vks[size_t(pos) * sc.nkv + h] = sc.ks[size_t(src) * sc.nkv + h];
      sc.vvs[size_t(pos) * sc.nkv + h] = sc.vs[size_t(src) * sc.nkv + h];
    }
  }
  const int npos = end - first;
  const size_t total = size_t(npos) * row16;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += size_t(gridDim.x) * blockDim.x) {
    const int pos = first + int(i / row16);
    const size_t col = i % row16;
    const int src = slot_of(pos);
    vk[size_t(pos) * row16 + col] = k[size_t(src) * row16 + col];
    vv[size_t(pos) * row16 + col] = v[size_t(src) * row16 + col];
  }
}

__global__ void k_kv_drain_pageable(const PageDrainLayer* layers, int n_layers, const DevParams* P,
                                    const flyx_round_result* ring_dev, int max_rows) {
  pdl_trigger();
  const int li = int(blockIdx.y);
  if (li >= n_layers) return;
  const unsigned long long seq = P->seq_no;
  const int rslot = int(seq % kRing);
  const flyx_round_result& e = ring_dev[rslot];
  const int n = e.n_tokens;
  const int r = int(blockIdx.x);
  if (n <= 0 || r >= n) return;
  const PageDrainLayer& L = layers[li];
  const int pos = e.position - n + r;
  if (pos < L.device_positions) return;
  const int cell = L.slot_of(pos);
  const size_t row16 = L.row_bytes / 16;
  const size_t dst_row = size_t(rslot) * size_t(max_rows) + size_t(r);
  const uint4* sk = reinterpret_cast<const uint4*>(L.k) + size_t(cell) * row16;
  const uint4* sv = reinterpret_cast<const uint4*>(L.v) + size_t(cell) * row16;
  uint4* dk = reinterpret_cast<uint4*>(L.drain_k) + dst_row * row16;
  uint4* dv = reinterpret_cast<uint4*>(L.drain_v) + dst_row * row16;
  for (size_t i = threadIdx.x; i < row16; i += blockDim.x) {
    dk[i] = sk[i];
    dv[i] = sv[i];
  }
  if (L.ks) {
    for (int h = int(threadIdx.x); h < L.nkv; h += int(blockDim.x)) {
      L.drain_ks[dst_row * size_t(L.nkv) + size_t(h)] = L.ks[size_t(cell) * size_t(L.nkv) + size_t(h)];
      L.drain_vs[dst_row * size_t(L.nkv) + size_t(h)] = L.vs[size_t(cell) * size_t(L.nkv) + size_t(h)];
    }
  }
  host_writes_done();  // the drain is page-locked host memory the host reads after the round
}

}  // namespace

void kv_stage_ring(const void* k, void* vk, const void* v, void* vv, size_t row, int sink, int ring_base, int ring,
                   int from, int cap, const DevParams* P, int pos_add, int span, KvStagePart part, int blocks,
                   cudaStream_t st, const KvStageScales& scales) {
  k_kv_stage_ring<<<blocks, 256, 0, st>>>(static_cast<const uint4*>(k), static_cast<uint4*>(vk),
                                          static_cast<const uint4*>(v), static_cast<uint4*>(vv), row / 16, sink,
                                          ring_base, ring, from, cap, P, pos_add, span, part, scales);
}

void kv_drain_pageable(const PageDrainLayer* layers, int n_layers, const DevParams* P, const flyx_round_result* ring_dev,
                       int max_rows, cudaStream_t st) {
  if (n_layers <= 0 || max_rows <= 0) return;
  k_kv_drain_pageable<<<dim3(max_rows, n_layers), 128, 0, st>>>(layers, n_layers, P, ring_dev, max_rows);
}

namespace {
constexpr int kRingEntryWords = int(sizeof(flyx_round_result) / sizeof(uint32_t));
static_assert(sizeof(flyx_round_result) % sizeof(uint32_t) == 0, "a ring entry is copied in 32-bit words");

// The pass's own entry only (new_entry wrote it at P->seq_no): the one before it, which the host may be reading while
// this pass runs (two in flight), is left alone.
__global__ void k_ring_publish(const DevParams* P, const uint32_t* __restrict__ ring, uint32_t* host) {
  const size_t at = size_t(P->seq_no % kRing) * kRingEntryWords;
  for (int i = threadIdx.x; i < kRingEntryWords; i += blockDim.x) host[at + i] = ring[at + i];
  __threadfence_system();  // the host reads the mirror once the pass's event has fired
}
}  // namespace

void ring_publish(const flyx_round_result* ring, flyx_round_result* host, const DevParams* P, cudaStream_t st) {
  k_ring_publish<<<1, 256, 0, st>>>(P, reinterpret_cast<const uint32_t*>(ring), reinterpret_cast<uint32_t*>(host));
}

// ---- tree compaction (docs/design/tree-verification.md) -----------------------------------
// After a tree round's accept: the accepted path's rows moved to rows 0 .. n, so the commit, the drafters' context and
// the next rounds see what a chain round leaves.  A path's rows come in order (taken[d] >= d), so moving them in that
// order reads every row before anything lands on it.
namespace {

// grid (ceil(most_row_bytes / 16 / 128), caches); block 128: a thread one 16-byte word of a position's keys and values.
__global__ void k_compact_kv(const KvRows* table, const DevParams* P, const TreeRows* tree) {
  pdl_trigger();
  if (!tree_on(tree) || P->noop) return;
  const KvRows c = table[blockIdx.y];
  const int i = blockIdx.x * blockDim.x + threadIdx.x, words = c.row_bytes / 16, base = P->start;
  uint4* K = static_cast<uint4*>(const_cast<void*>(c.where.k));
  uint4* V = static_cast<uint4*>(const_cast<void*>(c.where.v));
  for (int d = 1; d <= tree->n_taken; ++d) {
    const int from = c.where.slot_of(base + tree->taken[d]), to = c.where.slot_of(base + d);
    if (from == to) continue;
    if (i < words) {
      K[size_t(to) * words + i] = K[size_t(from) * words + i];
      V[size_t(to) * words + i] = V[size_t(from) * words + i];
    }
    if (c.where.scaled() && i < c.nkv) {
      c.where.kscales(to)[size_t(to) * c.nkv + i] = c.where.kscales(from)[size_t(from) * c.nkv + i];
      c.where.vscales(to)[size_t(to) * c.nkv + i] = c.where.vscales(from)[size_t(from) * c.nkv + i];
    }
  }
  if (c.where.host_writes) host_writes_done();  // rows past the device part: host memory the next kernel reads
}

// grid ceil(words / 256); block 256.
__global__ void k_compact_rows(uint32_t* rows, size_t ld, int words, const DevParams* P, const TreeRows* tree) {
  pdl_trigger();
  if (!tree_on(tree) || P->noop) return;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= words) return;
  for (int d = 1; d <= tree->n_taken; ++d) {
    const int from = tree->taken[d];
    if (from != d) rows[size_t(d) * ld + i] = rows[size_t(from) * ld + i];
  }
}

}  // namespace

void compact_kv(const KvRows* table, int n, int most_row_bytes, const DevParams* P, const TreeRows* tree,
                cudaStream_t st) {
  if (n <= 0) return;
  k_compact_kv<<<dim3(ceil_div(most_row_bytes / 16, 128), n), 128, 0, st>>>(table, P, tree);
}

void compact_rows(void* rows, size_t ld_words, int words, const DevParams* P, const TreeRows* tree, cudaStream_t st) {
  if (!rows || words <= 0) return;
  k_compact_rows<<<ceil_div(words, 256), 256, 0, st>>>(static_cast<uint32_t*>(rows), ld_words, words, P, tree);
}

void softcap_rows(float* logits, int ld, int V, int rows, float cap, cudaStream_t st, float scale) {
  if ((!(cap > 0.f) && scale == 1.f) || V <= 0 || rows <= 0) return;
  k_softcap_rows<<<dim3(ceil_div(V, 256), rows), 256, 0, st>>>(logits, ld, V, cap, scale);
}

namespace {
__global__ void k_gather_f32_rows(const float* src, int ld_src, int col_off, int cols, const int32_t* src_rows,
                                  const int32_t* dst_rows, int n_rows, float* dst) {
  const int r = int(blockIdx.y);
  const int c = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
  if (r >= n_rows || c >= cols) return;
  const size_t sr = size_t(src_rows[r]);
  const size_t dr = size_t(dst_rows[r]);
  dst[dr * size_t(cols) + size_t(c)] = src[sr * size_t(ld_src) + size_t(col_off) + size_t(c)];
}
}  // namespace

void gather_f32_rows(const float* src, int ld_src, int col_off, int cols, const int32_t* src_rows,
                     const int32_t* dst_rows, int n_rows, float* dst, cudaStream_t st) {
  if (!src || !dst || !src_rows || !dst_rows || n_rows <= 0 || cols <= 0) return;
  const int bx = ceil_div(cols, 256);
  for (int off = 0; off < n_rows; off += 65535) {
    const int chunk = std::min(n_rows - off, 65535);
    k_gather_f32_rows<<<dim3(bx, chunk), 256, 0, st>>>(src, ld_src, col_off, cols, src_rows + off, dst_rows + off,
                                                       chunk, dst);
  }
}

}  // namespace flyx::cuda
