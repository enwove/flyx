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
#include "backends/cuda/kernels/kernels.cuh"
#include "backends/cuda/kernels/norm.cuh"

namespace flyx::cuda {
namespace {

// ---- small elementwise / row kernels ------------------------------------------------------

// A row's 1 / rms in block_sum's exact order for blocks of 512 threads, each thread its values tid, tid + 512, ...:
// the first kNormCache of them loaded in parallel with their weights (xv, wv), then the rest.  Every rmsnorm kernel
// takes the same order: same bits.
template <class TIn>
__device__ __forceinline__ float rms_inv(const TIn* xr, const float* w, int n, float eps, float (&xv)[kNormCache],
                                         float (&wv)[kNormCache]) {
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = threadIdx.x + u * 512;
    if (i < n) xv[u] = in_value(xr + i), wv[u] = w[i];
  }
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < kNormCache; ++u)
    if (threadIdx.x + u * 512 < n) ss = __fmaf_rn(xv[u], xv[u], ss);
  for (int i = threadIdx.x + kNormCache * 512; i < n; i += 512) {
    const float v = in_value(xr + i);
    ss = __fmaf_rn(v, v, ss);
  }
  return rsqrtf(block512_sum(ss) / n + eps);
}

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

template <class TIn = float>
__global__ void __launch_bounds__(512, 2) k_rmsnorm(const TIn* x, int ldx, const float* w, float offset, float eps,
                                                    Out o, int ldy, int n) {
  pdl_trigger();
  const TIn* xr = x + size_t(blockIdx.x) * ldx;
  float xv[kNormCache], wv[kNormCache];
  const float inv = rms_inv(xr, w, n, eps, xv, wv);
  if (o.q8) {  // 8-bit rows (n % 32 == 0) of a prefill pass: a warp holds 32 consecutive values, one group
#pragma unroll
    for (int u = 0; u < kNormCache; ++u) {
      const int i = threadIdx.x + u * 512;
      if (i < n) put_q8<false, true>(o, blockIdx.x, i >> 5, rms_value(xv[u], inv, offset, wv[u]));
    }
    for (int i = threadIdx.x + kNormCache * 512; i < n; i += 512)
      put_q8<false, true>(o, blockIdx.x, i >> 5, rms_value(in_value(xr + i), inv, offset, w[i]));
    return;
  }
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = threadIdx.x + u * 512;
    if (i < n)
      put<true>(o, size_t(blockIdx.x) * ldy + i, size_t(blockIdx.x) * n + i, rms_value(xv[u], inv, offset, wv[u]));
  }
  for (int i = threadIdx.x + kNormCache * 512; i < n; i += 512)
    put<true>(o, size_t(blockIdx.x) * ldy + i, size_t(blockIdx.x) * n + i,
              rms_value(in_value(xr + i), inv, offset, w[i]));
}

// The same rows in 8 bits (n % 32 == 0) for a round's few rows: grid (rows, ceil(n / 512)).  Every block finds the
// row's 1 / rms as k_rmsnorm does, then each of its 16 warps writes one group of 32 values, so a round's one row is
// spread over the GPU (one block a row ran the 27B's 160 groups one after another: 5.4 us against 2.3).  A prefill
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
__global__ void __launch_bounds__(512) k_rmsnorm_q8(const float* x, int ldx, const float* w, float offset, float eps,
                                                    Out o, int ldy, int n) {
  pdl_trigger();
  rmsnorm_q8_row<ALSO>(x + size_t(blockIdx.x) * ldx, w, offset, eps, o, ldy, n, int(blockIdx.x));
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
__global__ void __launch_bounds__(512) k_rmsnorm_q8_inputs(NormInputs in, Out o, int n) {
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
  rmsnorm_q8_row<Q8Also::None>(x + size_t(blockIdx.x) * ldx, w, offset, eps, o, 0, n,
                                g * int(gridDim.x) + int(blockIdx.x));
}

// The same spread for a round's few rows in any other form (float32, or bf16 parts for the skinny GEMMs): grid (rows,
// ceil(n / 512)), every block the row's 1 / rms as k_rmsnorm does, then a value a thread: the bits of k_rmsnorm,
// which ran a round's one row on one SM.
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
__global__ void __launch_bounds__(512) k_rmsnorm_spread(const float* x, int ldx, const float* w, float offset,
                                                        float eps, Out o, int ldy, int n) {
  pdl_trigger();
  rmsnorm_spread_row(x + size_t(blockIdx.x) * ldx, w, offset, eps, o, ldy, n);
}
// The same for rows picked from x: output row blockIdx.x is the norm of x's row at.row[blockIdx.x].
struct RowsAt {
  int row[kDraftGroupRows];
};
__global__ void __launch_bounds__(512) k_rmsnorm_spread_at(const float* x, int ldx, RowsAt at, const float* w,
                                                           float offset, float eps, Out o, int ldy, int n) {
  pdl_trigger();
  rmsnorm_spread_row(x + size_t(at.row[blockIdx.x]) * ldx, w, offset, eps, o, ldy, n);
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

// An adapter's second product for one output, b its row, u the row's (unscaled) u: lora_up's G lanes' sums, each
// over k = 8 (l + G c) .. + 7 in order, then added as its shuffles add them, the same bits.
template <int G>
__device__ __forceinline__ float lora_dot(const float* u, const bf16* b, int rank, float scale) {
  float p[G];
  const int chunks = rank / (8 * G);
#pragma unroll
  for (int l = 0; l < G; ++l) {
    p[l] = 0.f;
    for (int c = 0; c < chunks; ++c) {
      const int k8 = l + G * c;
      const uint4 w = reinterpret_cast<const uint4*>(b)[k8];
      const float4 ua = reinterpret_cast<const float4*>(u + 8 * k8)[0], ub = reinterpret_cast<const float4*>(u + 8 * k8)[1];
      const uint32_t q[4] = {w.x, w.y, w.z, w.w};
      const float uv[8] = {ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        p[l] = __fmaf_rn(__fmul_rn(uv[2 * e], scale), __uint_as_float(q[e] << 16), p[l]);
        p[l] = __fmaf_rn(__fmul_rn(uv[2 * e + 1], scale), __uint_as_float(q[e] & 0xffff0000u), p[l]);
      }
    }
  }
#pragma unroll
  for (int o = G / 2; o > 0; o >>= 1) {
    float n[G];
#pragma unroll
    for (int l = 0; l < G; ++l) n[l] = p[l] + p[l ^ o];
#pragma unroll
    for (int l = 0; l < G; ++l) p[l] = n[l];
  }
  return p[0];
}

__device__ __forceinline__ float eval_glu_act(int act, bool exact, float g, float u) {
  if (exact && act == FLYX_MOE_SWIGLU) return situ_exact::situ(g, u, 0.f, 0.f);
  return glu_act(act, g) * u;
}

// One row's pair i, i + 1.  G > 0: the adapters' second products (LoraGlu) added to gate and up first, as lora_up adds
// them to the rows (y + its sum).
template <int G>
__device__ __forceinline__ void swiglu_row(const float* gu, int ld, int I, const Out& o, int ld_out, const LoraGlu& lg,
                                           int row, int i, int act, bool exact) {
  const float* r = gu + size_t(row) * ld;
  auto adapt = [&](float& g, float& u, int at) {
    if constexpr (G > 0) {
      const float* ur = lg.u + size_t(row) * lg.ldu;
      g = g + lora_dot<G>(ur, lg.gate + size_t(at) * lg.rank, lg.rank, lg.scale);
      u = u + lora_dot<G>(ur + lg.rank, lg.up + size_t(at) * lg.rank, lg.rank, lg.scale);
    }
  };
  const bool gated = act != FLYX_MOE_RELU2;  // RELU2: rows of I values, no second half to read
  if (i + 1 >= I) {
    float g = r[i], u = gated ? r[I + i] : 0.f;
    adapt(g, u, i);
    put<true>(o, size_t(row) * ld_out + i, size_t(row) * I + i, gated ? eval_glu_act(act, exact, g, u) : relu2(g));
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
  adapt(g0, u0, i);
  adapt(g1, u1, i + 1);
  const float a = gated ? eval_glu_act(act, exact, g0, u0) : relu2(g0);
  const float b = gated ? eval_glu_act(act, exact, g1, u1) : relu2(g1);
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

// grid (ceil(rows / RT), pairs / 256): RT rows a block (an adapter's b rows read once for them, from L1 after), one
// pair of values a thread a row.
template <int G = 0, int RT = 1>
__global__ void k_swiglu(const float* gu, int ld, int I, Out o, int ld_out, int rows, LoraGlu lg = {},
                         int act = FLYX_MOE_SWIGLU, bool exact = false) {
  pdl_trigger();
  const int i = 2 * (blockIdx.y * blockDim.x + threadIdx.x);
  if (i >= I) return;
  for (int t = 0; t < RT; ++t) {
    const int row = int(blockIdx.x) * RT + t;
    if (row >= rows) break;
    swiglu_row<G>(gu, ld, I, o, ld_out, lg, row, i, act, exact);
  }
}

// x = (x + rmsnorm(y) (offset + w)) * scale, scale null: 1 (Gemma's norms after attention and the MLP, its layer
// scalar).  A block of 512 a row, rms_inv's order: a row's bits whatever the rows; the sum and product not
// contracted (rule 2).
__global__ void __launch_bounds__(512, 2) k_norm_add(float* x, int ldx, const float* y, int ldy, const float* w,
                                                     float offset, float eps, const float* scale, int n) {
  pdl_trigger();
  const float* yr = y + size_t(blockIdx.x) * ldy;
  float* xr = x + size_t(blockIdx.x) * ldx;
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

// Exact block512_sum order using a caller-owned shared array so a kernel performing two reductions needs no extra
// barrier between them to avoid a shared-memory race.
__device__ __forceinline__ float block512_sum_sh(float v, float (&sh)[16]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_sum(v);
  if (lane == 0) sh[warp] = v;
  __syncthreads();
  return warp_sum(lane < 16 ? sh[lane] : 0.f);
}

// Fused sandwich-norm: x = (x + rmsnorm(y, post_w, post_offset, post_eps)) * scale (scale null: 1), then stages
// rmsnorm(x, next_w, next_offset, next_eps) into Out o (as rmsnorm_split does) directly from registers without
// re-reading x or next_w from DRAM (for n <= kNormCache * 512).  One 512-thread block per row, exact rms_inv and
// block512_sum order for both norms with non-contracted sum/scale (rules 2 & 4): bit-identical to norm_add followed
// by rmsnorm_split for every row count and width (including n > kNormCache * 512).
__global__ void __launch_bounds__(512, 2)
k_norm_add_rmsnorm(float* x, int ldx, const float* y, int ldy, const float* __restrict__ post_w, float post_offset,
                   float post_eps, const float* scale, const float* __restrict__ next_w, float next_offset,
                   float next_eps, Out o, int n) {
  __shared__ float sh1[16], sh2[16];
  const int tid = int(threadIdx.x);

  // Preload static post-norm weights while the preceding projection kernel finishes (PDL overlap).
  float wv[kNormCache];
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = tid + u * 512;
    if (i < n) wv[u] = post_w[i];
  }
  pdl_wait();

  const float* yr = y + size_t(blockIdx.x) * ldy;
  float* xr = x + size_t(blockIdx.x) * ldx;

  // Pass 1: exact rms_inv(yr, post_w, n, post_eps) in kNormCache + tail order.
  float v[kNormCache];
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = tid + u * 512;
    if (i < n) v[u] = yr[i];
  }
  float ss1 = 0.f;
#pragma unroll
  for (int u = 0; u < kNormCache; ++u)
    if (tid + u * 512 < n) ss1 = __fmaf_rn(v[u], v[u], ss1);
  for (int i = tid + kNormCache * 512; i < n; i += 512) {
    const float val = yr[i];
    ss1 = __fmaf_rn(val, val, ss1);
  }
  const float inv1 = rsqrtf(block512_sum_sh(ss1, sh1) / n + post_eps);
  const float s = scale ? *scale : 1.f;

  // Pass 2: update residual x in place, keep updated x in v[] and next_w in wv[], accumulate ss2 in rms_inv order.
  float ss2 = 0.f;
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = tid + u * 512;
    if (i < n) {
      const float normed = rms_value<true>(v[u], inv1, post_offset, wv[u]);
      const float sum = __fadd_rn(xr[i], normed);
      const float xn = scale ? __fmul_rn(sum, s) : sum;
      xr[i] = xn;
      v[u] = xn;
      wv[u] = next_w[i];
      ss2 = __fmaf_rn(xn, xn, ss2);
    }
  }
  for (int i = tid + kNormCache * 512; i < n; i += 512) {
    const float normed = rms_value<true>(yr[i], inv1, post_offset, post_w[i]);
    const float sum = __fadd_rn(xr[i], normed);
    const float xn = scale ? __fmul_rn(sum, s) : sum;
    xr[i] = xn;
    ss2 = __fmaf_rn(xn, xn, ss2);
  }
  const float inv2 = rsqrtf(block512_sum_sh(ss2, sh2) / n + next_eps);

  // Pass 3: stage rmsnorm(x, next_w) from registers (no DRAM re-read of x or next_w for i < kNormCache * 512).
  // Trigger the dependent GEMM only once inv2 is ready so it does not stall in pdl_wait() across Passes 1-2.
  pdl_trigger();
  if (o.q8) {
#pragma unroll
    for (int u = 0; u < kNormCache; ++u) {
      const int i = tid + u * 512;
      if (i < n) put_q8<false, true>(o, blockIdx.x, i >> 5, rms_value<true>(v[u], inv2, next_offset, wv[u]));
    }
    for (int i = tid + kNormCache * 512; i < n; i += 512)
      put_q8<false, true>(o, blockIdx.x, i >> 5, rms_value<true>(xr[i], inv2, next_offset, next_w[i]));
    return;
  }
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = tid + u * 512;
    if (i < n)
      put<true>(o, size_t(blockIdx.x) * n + i, size_t(blockIdx.x) * n + i,
                rms_value<true>(v[u], inv2, next_offset, wv[u]));
  }
  for (int i = tid + kNormCache * 512; i < n; i += 512)
    put<true>(o, size_t(blockIdx.x) * n + i, size_t(blockIdx.x) * n + i,
              rms_value<true>(xr[i], inv2, next_offset, next_w[i]));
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

__global__ void k_round_rows_bf16(float* x, int ld, int n, const float* y, int ldy) {
  pdl_trigger();
  float* r = x + size_t(blockIdx.y) * ld;
  const float* a = y ? y + size_t(blockIdx.y) * ldy : nullptr;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    r[i] = __bfloat162float(__float2bfloat16_rn(a ? __fadd_rn(r[i], a[i]) : r[i]));  // the sum not contracted
}

}  // namespace

void rmsnorm(const float* x, int ldx, const float* w, float offset, float eps, float* y, int ldy, int rows, int n,
             cudaStream_t st) {
  // The block size sets the order of the sum: rmsnorm_split uses the same, so both give the same bits.
  if (rows <= 16)
    k_rmsnorm_spread<<<dim3(rows, ceil_div(n, 512)), 512, 0, st>>>(x, ldx, w, offset, eps, Out{y, nullptr, nullptr},
                                                                   ldy, n);
  else k_rmsnorm<<<rows, 512, 0, st>>>(x, ldx, w, offset, eps, Out{y, nullptr, nullptr}, ldy, n);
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
  k_rmsnorm_spread_at<<<dim3(rows, ceil_div(n, 512)), 512, 0, st>>>(x, ldx, ra, w, offset, eps, o, ldy, n);
}

void rmsnorm_split(const float* x, int ldx, const float* w, float offset, float eps, int rows, int n,
                   const Launch& L, bool q8, float* also) {
  Out o = split_out(L, rows, n, q8);
  o.also = also;
  if (q8 && (rows <= 16 || L.round_rows))  // a round's rows, a wide round's too: the round's layout
    k_rmsnorm_q8<Q8Also::None><<<dim3(rows, ceil_div(n, 512)), 512, 0, L.st>>>(x, ldx, w, offset, eps, o, n, n);
  else if (rows <= 16)
    k_rmsnorm_spread<<<dim3(rows, ceil_div(n, 512)), 512, 0, L.st>>>(x, ldx, w, offset, eps, o, n, n);
  else k_rmsnorm<<<rows, 512, 0, L.st>>>(x, ldx, w, offset, eps, o, n, n);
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
  k_rmsnorm_q8<Q8Also::Split><<<dim3(rows, ceil_div(n, 512)), 512, 0, L.st>>>(x, ldx, w, offset, eps, o, n, n);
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
    for (int g = 0; g < inputs; ++g) {
      ni.x[g] = in[g].x + size_t(parts[p].row0) * in[g].ldx;
      ni.w[g] = in[g].w;
      ni.ldx[g] = in[g].ldx;
      ni.offset[g] = in[g].offset;
      ni.eps[g] = in[g].eps;
    }
    Out o{};  // the 8-bit rows alone, each member by its name
    o.q8 = sc.q8 + before;
    o.q8_d = sc.q8_scale + before / 32;
    o.q8_sums = sc.q8_sums + before / 16;
    o.q8_k = n;
    k_rmsnorm_q8_inputs<<<dim3(parts[p].rows, ceil_div(n, 512), inputs), 512, 0, L.st>>>(ni, o, n);
  }
}

void rmsnorm_moe_q8(const float* x, int ldx, const float* w, float offset, float eps, float* y, int ldy, int rows,
                    int n, const MoeScratch& sc, bool mins, cudaStream_t st) {
  Out o{y, nullptr, nullptr, nullptr, sc.q8_a, sc.q8_d, mins ? sc.q8_s : nullptr, n};
  k_rmsnorm_q8<Q8Also::Float><<<dim3(rows, ceil_div(n, 512)), 512, 0, st>>>(x, ldx, w, offset, eps, o, ldy, n);
}

void embed(const int* tokens, const bf16* E, int H, float* x, int rows, cudaStream_t st) {
  k_embed<<<rows, 256, 0, st>>>(tokens, E, H, x);
}

void embed(const int* tokens, const bf16* E, int H, bf16* x, int rows, cudaStream_t st) {
  k_embed16<<<rows, 256, 0, st>>>(tokens, E, H, x);
}

void rmsnorm(const bf16* x, int ldx, const float* w, float offset, float eps, float* y, int ldy, int rows, int n,
             cudaStream_t st) {
  k_rmsnorm<bf16><<<rows, 512, 0, st>>>(x, ldx, w, offset, eps, Out{y, nullptr, nullptr}, ldy, n);
}

void rmsnorm_split(const bf16* x, int ldx, const float* w, float offset, float eps, int rows, int n, const Launch& L,
                   bool q8) {
  if (rows <= 16) throw std::runtime_error("rmsnorm_split: bf16 rows are a prefill pass's (more than 16 rows)");
  k_rmsnorm<bf16><<<rows, 512, 0, L.st>>>(x, ldx, w, offset, eps, split_out(L, rows, n, q8), n, n);
}

void build_rows(const DevParams* P, const int* drafts, int fill, int* tokens, int rows, cudaStream_t st) {
  k_build_rows<<<1, 32, 0, st>>>(P, drafts, fill, tokens, rows);
}

void swiglu(const float* gu, int ld, int I, float* out, int ld_out, int rows, cudaStream_t st, int act, bool exact) {
  k_swiglu<0><<<dim3(rows, ceil_div(I, 512)), 256, 0, st>>>(gu, ld, I, Out{out, nullptr, nullptr}, ld_out, rows,
                                                            LoraGlu{}, act, exact);
}

void norm_add(float* x, int ldx, const float* y, int ldy, const float* w, float offset, float eps,
              const float* scale, int rows, int n, cudaStream_t st) {
  if (rows > 0 && n > 0) k_norm_add<<<rows, 512, 0, st>>>(x, ldx, y, ldy, w, offset, eps, scale, n);
}

void norm_add_rmsnorm_split(float* x, int ldx, const float* y, int ldy, const float* post_w, float post_offset,
                            float post_eps, const float* scale, const float* next_w, float next_offset,
                            float next_eps, int rows, int n, const Launch& L, bool q8, float* also) {
  if (rows <= 0 || n <= 0) return;
  if (q8 && n % 32 != 0) throw std::runtime_error("norm_add_rmsnorm_split: q8 requires n % 32 == 0");
  Out o = split_out(L, rows, n, q8);
  o.also = also;
  launch_dependent(k_norm_add_rmsnorm, dim3(rows), dim3(512), L, x, ldx, y, ldy, post_w, post_offset, post_eps,
                   scale, next_w, next_offset, next_eps, o, n);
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

void round_rows_bf16(float* x, int ld, int n, int rows, cudaStream_t st) {
  if (rows > 0 && n > 0)
    k_round_rows_bf16<<<dim3(std::min(ceil_div(n, 256), 32), rows), 256, 0, st>>>(x, ld, n, nullptr, 0);
}

void add_rows_bf16(float* x, int ld, const float* y, int ldy, int n, int rows, cudaStream_t st) {
  if (rows > 0 && n > 0)
    k_round_rows_bf16<<<dim3(std::min(ceil_div(n, 256), 32), rows), 256, 0, st>>>(x, ld, n, y, ldy);
}

void swiglu_split(const float* gu, int ld, int I, int rows, const Launch& L, bool q8, float* also,
                  const LoraGlu& lora, int act, bool exact) {
  Out o = split_out(L, rows, I, q8);
  o.also = also;
  if (!lora.rank) {
    k_swiglu<0><<<dim3(rows, ceil_div(I, 512)), 256, 0, L.st>>>(gu, ld, I, o, I, rows, LoraGlu{}, act, exact);
    return;
  }
  if (act != FLYX_MOE_SWIGLU)
    throw std::logic_error("swiglu_split: an adapter's products beside another activation than SiLU");
  if (lora.rank % 8 || lora.ldu % 4 || reinterpret_cast<uintptr_t>(lora.u) % 16)
    throw std::logic_error("swiglu_split: an adapter's rank no multiple of 8, or u rows not on 16 bytes");
  // a round's rows a block each; a prefill pass's 16 a block (b's rows reused from L1)
  constexpr int kTile = 16;
  const bool tile = rows > 16;
  const dim3 grid(tile ? ceil_div(rows, kTile) : rows, ceil_div(I, 512));
  auto go = [&](auto g) {
    constexpr int G = decltype(g)::value;
    if (tile) k_swiglu<G, kTile><<<grid, 256, 0, L.st>>>(gu, ld, I, o, I, rows, lora);
    else k_swiglu<G, 1><<<grid, 256, 0, L.st>>>(gu, ld, I, o, I, rows, lora);
  };
  switch (lora_lanes(lora.rank, opts(L).lora_lanes)) {
    case 8: go(std::integral_constant<int, 8>{}); break;
    case 4: go(std::integral_constant<int, 4>{}); break;
    case 2: go(std::integral_constant<int, 2>{}); break;
    default: go(std::integral_constant<int, 1>{});
  }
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
    if (c.where.fp8() && i < c.nkv) {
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

}  // namespace flyx::cuda
