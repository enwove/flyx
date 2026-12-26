// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Gated delta net: causal conv, q/k normalisation and gates, the recurrence, gated norm; one kernel for a round.
// Mamba-2 (GdnDims::ssm) takes the conv's and the recurrence's kernels (their SSM instances) and gates and a norm of
// its own.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/gdn_prefill_fast.cuh"
#include "backends/cuda/kernels/launchers/gdn.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/norm.cuh"
#include "backends/cuda/variants/gdn_tuning.h"
#include <type_traits>
#include <cooperative_groups.h>

namespace flyx::cuda {
namespace {

__device__ __forceinline__ float* slot_base(const GdnBufs& b, const DevParams* P, int sel) {
  return b.slot_stride ? b.base + size_t(replay_slot_of(P, sel)) * b.slot_stride : b.base;
}

// ---- gated delta net ----------------------------------------------------------------------
// The pieces below are shared by the per-step kernels and k_gdn_round, so both
// compute every value with the same operations in the same order.  Products
// that feed a sum are rounded explicitly (__fmul_rn / __fmaf_rn): left to
// contraction, the compiler may fuse differently in two kernels.

// Causal conv (+SiLU) of one channel over up to NR rows from r0.
// x[i] is the input at row r0 - (ck - 1) + i: `mixed`, or before row 0 the
// window w ([ck - 1][C]).  All loads are issued before any use (a loop that
// loads a row after storing the last one waits a round trip per row).  CK:
// the kernel width at compile time (registers instead of local arrays), 0 = ck.
// NR: the most rows (registers: k_gdn_round's 4 rows hold 7 values, not 19).
constexpr int kConvRows = 16;
template <int CK, int NR = kConvRows>
struct GdnConvIn {
  static constexpr int kMaxCk = CK > 0 ? CK : 8;
  float x[NR + kMaxCk - 1], cw[kMaxCk];
  template <class T>
  __device__ __forceinline__ void load(const T* mixed, int ld, const float* conv_w, const float* w, int C, int ck,
                                       int c, int r0, int n) {
    load_before(conv_w, w, C, ck, c, r0);
    load_rows(mixed, ld, ck, c, r0, n);
  }
  // What no kernel of the round writes (the weights, the window before row 0), and the rows from `mixed`: the
  // first may load before waiting for the kernel before (k_gdn_round).
  __device__ __forceinline__ void load_before(const float* conv_w, const float* w, int C, int ck, int c, int r0) {
#pragma unroll
    for (int j = 0; j < kMaxCk; ++j)
      if (j < ck) cw[j] = conv_w[size_t(c) * ck + j];
#pragma unroll
    for (int i = 0; i < kMaxCk - 1; ++i)
      if (i < ck - 1 && r0 - (ck - 1) + i < 0) x[i] = w[size_t(r0 + i) * C + c];
  }
  template <class T>
  __device__ __forceinline__ void load_rows(const T* mixed, int ld, int ck, int c, int r0, int n) {
#pragma unroll
    for (int i = 0; i < NR + kMaxCk - 1; ++i)
      if (i < ck - 1 + n) {
        const int r = r0 - (ck - 1) + i;
        if (r >= 0) x[i] = in_value(mixed + size_t(r) * ld + c);
      }
  }
  // The input and the output at row r0 + r (r a constant after unrolling).
  __device__ __forceinline__ float in(int r, int ck) const { return x[r + ck - 1]; }
  __device__ __forceinline__ float out(int r, int ck) const {
    float acc = __fmul_rn(x[r + ck - 1], cw[ck - 1]);
#pragma unroll
    for (int j = 0; j < kMaxCk - 1; ++j)
      if (j < ck - 1) acc = __fmaf_rn(x[r + j], cw[j], acc);
    return silu(acc);
  }
  // The window after row r0 + n - 1 (its last ck - 1 inputs) into w_out ([ck - 1][C]).
  __device__ __forceinline__ void advance(float* w_out, int C, int ck, int c, int n) const {
#pragma unroll
    for (int j = 0; j < kMaxCk - 1; ++j)
      if (j < ck - 1) {
        float v = 0.f;
#pragma unroll
        for (int i = 0; i < NR + kMaxCk - 1; ++i)
          if (i == n + j) v = x[i];
        w_out[size_t(j) * C + c] = v;
      }
  }
};

// Streaming causal conv (+SiLU) of one channel: keeps only ck weights and the
// (ck - 1)-tap sliding window in registers (7 floats for ck = 4, independent of
// row count), avoiding local-memory frames in k_gdn_conv and k_gdn_round while
// preserving the exact __fmul_rn / __fmaf_rn order of GdnConvIn::out.
template <int CK>
struct GdnConvStream {
  static constexpr int kMaxCk = CK > 0 ? CK : 8;
  float cw[kMaxCk], w[kMaxCk - 1];
  __device__ __forceinline__ void load_before(const float* conv_w, const float* w_cur, int C, int ck, int c) {
    if constexpr (CK > 0) {
#pragma unroll
      for (int j = 0; j < CK; ++j) cw[j] = conv_w[size_t(c) * CK + j];
#pragma unroll
      for (int j = 0; j < CK - 1; ++j) w[j] = w_cur[size_t(j) * C + c];
    } else {
      for (int j = 0; j < ck; ++j) cw[j] = conv_w[size_t(c) * ck + j];
      for (int j = 0; j < ck - 1; ++j) w[j] = w_cur[size_t(j) * C + c];
    }
  }
  // BIAS: b added to the sum before SiLU (Mamba-2's).
  template <bool FAST_SILU = false, bool BIAS = false>
  __device__ __forceinline__ float step(float x, int ck, float b = 0.f) {
    auto act = [](float a) {
      if constexpr (FAST_SILU) {
        float e, r;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-a * 1.4426950408889634f));
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + e));
        return a * r;
      } else {
        return silu(a);
      }
    };
    if constexpr (CK > 0) {
      float acc = __fmul_rn(x, cw[CK - 1]);
#pragma unroll
      for (int j = 0; j < CK - 1; ++j) acc = __fmaf_rn(w[j], cw[j], acc);
      if constexpr (BIAS) acc = __fadd_rn(acc, b);
#pragma unroll
      for (int j = 0; j < CK - 2; ++j) w[j] = w[j + 1];
      if constexpr (CK > 1) w[CK - 2] = x;
      return act(acc);
    } else {
      float acc = __fmul_rn(x, cw[ck - 1]);
      for (int j = 0; j < ck - 1; ++j) acc = __fmaf_rn(w[j], cw[j], acc);
      if constexpr (BIAS) acc = __fadd_rn(acc, b);
      for (int j = 0; j < ck - 2; ++j) w[j] = w[j + 1];
      if (ck > 1) w[ck - 2] = x;
      return act(acc);
    }
  }
  __device__ __forceinline__ void store_window(float* w_out, int C, int ck, int c) const {
    if constexpr (CK > 0) {
#pragma unroll
      for (int j = 0; j < CK - 1; ++j) w_out[size_t(j) * C + c] = w[j];
    } else {
      for (int j = 0; j < ck - 1; ++j) w_out[size_t(j) * C + c] = w[j];
    }
  }
};

// Channel c's stream at row r0 of a pass: the window before row 0 (r0 == 0), else the ck - 1 rows of `mixed` before
// r0 (a block of rows is never shorter than the window, so only the first block reads it).
template <int CK, class TIn>
__device__ __forceinline__ void gdn_conv_start(GdnConvStream<CK>& st, const TIn* mixed, int ld_mixed,
                                               const float* conv_w, const float* w, int C, int ck, int c, int r0) {
  if (r0 == 0) {
    st.load_before(conv_w, w, C, ck, c);
  } else if constexpr (CK > 0) {
#pragma unroll
    for (int j = 0; j < CK; ++j) st.cw[j] = conv_w[size_t(c) * CK + j];
#pragma unroll
    for (int j = 0; j < CK - 1; ++j) st.w[j] = in_value(mixed + size_t(r0 - (CK - 1) + j) * ld_mixed + c);
  } else {
    for (int j = 0; j < ck; ++j) st.cw[j] = conv_w[size_t(c) * ck + j];
    for (int j = 0; j < ck - 1; ++j) st.w[j] = in_value(mixed + size_t(r0 - (ck - 1) + j) * ld_mixed + c);
  }
}

// The window after a pass's last row into w_out, by the first block's stream: its own window when it took every row
// (rows <= r_step), else the last ck - 1 rows (rows > r_step >= ck - 1: all from `mixed`).
template <int CK, class TIn>
__device__ __forceinline__ void gdn_conv_advance(const GdnConvStream<CK>& st, float* w_out, const TIn* mixed,
                                                 int ld_mixed, int C, int ck, int c, int rows, int r_step) {
  if (rows <= r_step) {
    st.store_window(w_out, C, ck, c);
  } else {
    for (int j = 0; j < ck - 1; ++j)
      w_out[size_t(j) * C + c] = in_value(mixed + size_t(rows - (ck - 1) + j) * ld_mixed + c);
  }
}

// Where a conv channel's outputs go: row r's to at[r * stride].  The channels are q | k | v, Mamba-2's v | k | q; a
// gated delta product's q | its d.updates keys | its d.updates values (GdnDims::C()), a row's keys and values
// update-major.
struct GdnConvOut {
  float* at;
  size_t stride;
};
template <bool SSM>
__device__ __forceinline__ GdnConvOut gdn_conv_out(const GdnBufs& bufs, float* B, int c) {
  const int kd = bufs.d.nk * bufs.d.dk, vd = bufs.d.nv * bufs.d.dv;
  if constexpr (SSM) {
    if (c < vd) return {B + bufs.o_v() + c, size_t(vd)};
    if (c < vd + kd) return {B + bufs.o_kn() + (c - vd), size_t(kd)};
    return {bufs.qn_ptr(B) + (c - vd - kd), size_t(kd)};
  } else {
    const int ku = bufs.d.updates * kd;
    if (c < kd) return {bufs.qn_ptr(B) + c, size_t(kd)};
    if (c < kd + ku) return {B + bufs.o_kn() + (c - kd), size_t(ku)};
    return {B + bufs.o_v() + (c - kd - ku), size_t(bufs.d.updates) * vd};
  }
}

// beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias), floored at g_min where that is < 0 (GdnDims::g_min);
// a NaN g stays NaN, as the reference's std::max keeps it (ops/gdn/ref.h gdn_decay).
__device__ __forceinline__ void gdn_gates(float b, float a, float A_log, float dt_bias, float g_min, float* beta,
                                          float* g) {
  *beta = sigm(b);
  const float gv = -__expf(A_log) * softplus(a + dt_bias);
  *g = g_min < 0.f && gv < g_min ? g_min : gv;
}

// grid (ceil(C / 256), ceil(rows / kConvRows)): one thread per channel and
// block of rows.  The ck - 1 inputs before a block come from the window (first
// block) or from `mixed` (the others: kConvRows >= ck - 1, so only the first
// block reads the window).  The first block's thread also writes the advanced
// window to slot win_out_sel (>= 0; may be win_sel), unless skip says not to.
template <int CK, class TIn = float, bool SSM = false>
__global__ void k_gdn_conv(const TIn* __restrict__ mixed, int ld_mixed, const float* __restrict__ conv_w,
                           float* __restrict__ win, size_t win_stride, int win_sel, int win_out_sel, int skip,
                           GdnBufs bufs, int bufs_sel, const DevParams* P, int rows, int snap_sel, int snap_row) {
  pdl_trigger();
  if (bufs.slot_stride > 0 && P->stopped) return;  // noop in-flight round must not clobber a prior round's replay slot
  const int C = bufs.d.C(), ck = CK > 0 ? CK : bufs.d.ck;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int r0 = blockIdx.y * kConvRows, n = min(kConvRows, rows - r0);
  const float* w = win + size_t(slot_of(P, win_sel)) * win_stride;
  const bool advance = win_out_sel >= 0 && blockIdx.y == 0 && !(skip == kSkipIfStopped && P->stopped);
  float* __restrict__ B = slot_base(bufs, P, bufs_sel);
  const bool keep_rows = bufs.slot_stride > 0;  // rounds keep the pre-conv rows for a fold; prefill never folds
  const int snap_local = (snap_sel >= 0 && blockIdx.y == max(snap_row - 1, 0) / kConvRows) ? (snap_row - r0) : -1;
  float* ws = snap_local >= 0 ? win + size_t(slot_of(P, snap_sel)) * win_stride : nullptr;

  GdnConvStream<CK> st;
  gdn_conv_start(st, mixed, ld_mixed, conv_w, w, C, ck, c, r0);
  if (snap_local == 0) st.store_window(ws, C, ck, c);

  constexpr int kPipe = 4;
  const GdnConvOut dst = gdn_conv_out<SSM>(bufs, B, c);
  float* out_dst = dst.at;
  const size_t out_stride = dst.stride;
  const float bias = SSM && bufs.conv_b ? bufs.conv_b[c] : 0.f;
  for (int rb = 0; rb < n; rb += kPipe) {
    float xv[kPipe];
#pragma unroll
    for (int k = 0; k < kPipe; ++k)
      if (rb + k < n) xv[k] = in_value(mixed + size_t(r0 + rb + k) * ld_mixed + c);
#pragma unroll
    for (int k = 0; k < kPipe; ++k) {
      const int r = rb + k;
      if (r < n) {
        const float y = st.template step<false, SSM>(xv[k], ck, bias);
        out_dst[size_t(r0 + r) * out_stride] = y;
        if (keep_rows) B[size_t(r0 + r) * C + c] = xv[k];
        if (r + 1 == snap_local) st.store_window(ws, C, ck, c);
      }
    }
  }
  if (advance)
    gdn_conv_advance(st, win + size_t(slot_of(P, win_out_sel)) * win_stride, mixed, ld_mixed, C, ck, c, rows,
                     kConvRows);
}

// A tree round's rows (rows <= kConvRows; the window is folded at the commit): row r's inputs before it are its
// ancestors' at the depths above it, then the window's; the same products in the same order as GdnConvIn::out.  The
// loads go first as in k_gdn_conv; a thread's inputs then sit in shared memory, indexed by the path.  grid
// ceil(C / 256); block 256.
template <int CK, bool SSM = false>
__global__ void k_gdn_conv_tree(const float* mixed, int ld_mixed, const float* conv_w, const float* win,
                                size_t win_stride, int win_sel, GdnBufs bufs, int bufs_sel, const DevParams* P, int rows,
                                const TreeRows* tree) {
  pdl_trigger();
  if (bufs.slot_stride > 0 && P->stopped) return;
  constexpr int NX = kConvRows + GdnConvIn<CK>::kMaxCk - 1;
  __shared__ float xs[NX][256];
  __shared__ unsigned char t_depth[kConvRows], t_path[kConvRows][kConvRows];
  for (int i = threadIdx.x; i < kConvRows * kConvRows; i += blockDim.x)
    t_path[i / kConvRows][i % kConvRows] = tree->path[i / kConvRows][i % kConvRows];
  if (threadIdx.x < kConvRows) t_depth[threadIdx.x] = static_cast<unsigned char>(tree->depth[threadIdx.x]);
  __syncthreads();
  const int C = bufs.d.C(), ck = CK > 0 ? CK : bufs.d.ck;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int n = min(kConvRows, rows);
  GdnConvIn<CK> in;
  in.load(mixed, ld_mixed, conv_w, win + size_t(slot_of(P, win_sel)) * win_stride, C, ck, c, 0, n);
#pragma unroll
  for (int i = 0; i < NX; ++i) xs[i][threadIdx.x] = in.x[i];  // the thread's own column: no barrier
  float* B = slot_base(bufs, P, bufs_sel);
  const GdnConvOut dst = gdn_conv_out<SSM>(bufs, B, c);
  const float bias = SSM && bufs.conv_b ? bufs.conv_b[c] : 0.f;
  for (int r = 0; r < n; ++r) {
    const int depth = t_depth[r];
    float acc = __fmul_rn(xs[r + ck - 1][threadIdx.x], in.cw[ck - 1]);
#pragma unroll
    for (int j = 0; j < GdnConvIn<CK>::kMaxCk - 1; ++j)
      if (j < ck - 1) {
        const int e = depth - (ck - 1) + j;  // the input's depth; below 0: the window's
        acc = __fmaf_rn(xs[ck - 1 + (e >= 0 ? int(t_path[r][e]) : e)][threadIdx.x], in.cw[j], acc);
      }
    if constexpr (SSM) acc = __fadd_rn(acc, bias);
    dst.at[size_t(r) * dst.stride] = silu(acc);
    if (bufs.slot_stride > 0) B[size_t(r) * C + c] = xs[r + ck - 1][threadIdx.x];
  }
}

// layers non-null: layer blockIdx.y of them (gdn_fold_layers), its window and replay buffers in place of win's and
// bufs'.  Direct O(ck) copy of only the surviving tail (ck - 1 rows): avoids dead reads of evicted history and
// eliminates the local-memory shift buffer on the common CK == 4 path.
template <int CK = 0>
__global__ void k_gdn_conv_fold(float* win, size_t win_stride, int in_sel, int out_sel, GdnBufs bufs, int bufs_sel,
                                const DevParams* P, int rows, const int* rows_dev, int skip, const GdnLayer* layers) {
  pdl_trigger();
  if ((skip == kSkipIfNoop && P->noop) || (skip == kSkipUnlessFoldDue && !P->fold_due)) return;
  if (layers) {
    win = layers[blockIdx.y].win;
    bufs.base = layers[blockIdx.y].replay;
  }
  const int C = bufs.d.C(), ck = CK > 0 ? CK : bufs.d.ck;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  if (rows_dev) rows = *rows_dev + 1;
  if (rows < 0) rows = 0;
  const float* wi = win + size_t(slot_of(P, in_sel)) * win_stride;
  float* wo = win + size_t(slot_of(P, out_sel)) * win_stride;
  const float* mixed = slot_base(bufs, P, bufs_sel);
  if constexpr (CK == 4) {
    const int p0 = rows - 3, p1 = rows - 2, p2 = rows - 1;
    const float v0 = p0 >= 0 ? mixed[size_t(p0) * C + c] : wi[size_t(3 + p0) * C + c];
    const float v1 = p1 >= 0 ? mixed[size_t(p1) * C + c] : wi[size_t(3 + p1) * C + c];
    const float v2 = p2 >= 0 ? mixed[size_t(p2) * C + c] : wi[size_t(3 + p2) * C + c];
    wo[size_t(0) * C + c] = v0;
    wo[size_t(1) * C + c] = v1;
    wo[size_t(2) * C + c] = v2;
  } else {
    const int w = ck - 1;
    float hist[7];
    for (int j = 0; j < w; ++j) {
      const int pos = rows - w + j;
      hist[j] = pos >= 0 ? mixed[size_t(pos) * C + c] : wi[size_t(w + pos) * C + c];
    }
    for (int j = 0; j < w; ++j) wo[size_t(j) * C + c] = hist[j];
  }
}

// After gdn_fold_due's kernels, which read P->fold_due: the fold done.
__global__ void k_fold_done(DevParams* P) {
  pdl_trigger();
  P->fold_due = 0;
}

// grid (u nk + 1, ceil(rows / r_step)) at u = d.updates; block 128.  Block x < u nk normalises key head x % nk of
// step x / nk (and, at step 0, q's head x); the last computes the betas and g.
template <class TIn = float>
__global__ void k_gdn_prep(GdnBufs bufs, int bufs_sel, const TIn* b, const TIn* a, int ld_ba, const float* A_log,
                           const float* dt_bias, const DevParams* P, int rows, int r_step) {
  pdl_trigger();
  if (bufs.slot_stride > 0 && P->stopped) return;
  const GdnDims d = bufs.d;
  const int r0 = int(blockIdx.y) * r_step, r1 = min(rows, r0 + r_step);
  const int x = blockIdx.x, i = threadIdx.x, keys = d.updates * d.nk;
  float* B = slot_base(bufs, P, bufs_sel);
  if (x < keys) {
    // Block is always 128 threads (4 warps): double-buffered sw buffers keep 1 barrier per row in block_sum's order.
    __shared__ float sq[2][4], sk[2][4];
    const int lane = i & 31, warp = i >> 5;
    const bool with_q = x < d.nk;  // a row's q, beside its first step's key of the same head
    const float inv_sq_dk = __frsqrt_rn(float(d.dk));
    float* q0 = bufs.qn_ptr(B) + (size_t(r0) * d.nk + x) * d.dk;
    float* k0 = B + bufs.o_kn() + (size_t(r0) * keys + x) * d.dk;
    const size_t q_stride = size_t(d.nk) * d.dk, k_stride = size_t(keys) * d.dk;
    float q = with_q && i < d.dk ? q0[i] : 0.f;
    float k = i < d.dk ? k0[i] : 0.f;
    for (int r = r0; r < r1; ++r) {
      const int b = (r - r0) & 1;
      float* qp = q0 + size_t(r - r0) * q_stride;
      float* kp = k0 + size_t(r - r0) * k_stride;
      const float wq = warp_sum(__fmul_rn(q, q));
      const float wk = warp_sum(__fmul_rn(k, k));
      float q_nxt = 0.f, k_nxt = 0.f;
      if (r + 1 < r1 && i < d.dk) {
        if (with_q) q_nxt = qp[q_stride + i];
        k_nxt = kp[k_stride + i];
      }
      if (lane == 0) sq[b][warp] = wq, sk[b][warp] = wk;
      __syncthreads();
      const float iq = rsqrtf(((sq[b][0] + sq[b][2]) + (sq[b][1] + sq[b][3])) + 1e-6f);
      const float ik = rsqrtf(((sk[b][0] + sk[b][2]) + (sk[b][1] + sk[b][3])) + 1e-6f);
      if (i < d.dk) {
        if (with_q) qp[i] = q * iq * inv_sq_dk;
        kp[i] = k * ik;
      }
      q = q_nxt;
      k = k_nxt;
    }
  } else {
    // a row's betas [u][nv] from b's u nv columns (update-major), its g [nv]
    for (int h = i; h < d.nv; h += blockDim.x) {
      const float al = A_log[h], dtb = dt_bias[h];
      for (int r = r0; r < r1; ++r) {
        const size_t beta_r = bufs.o_beta() + size_t(r) * d.updates * d.nv + h;
        gdn_gates(in_value(b + size_t(r) * ld_ba + h), in_value(a + size_t(r) * ld_ba + h), al, dtb, d.g_min,
                  &B[beta_r], &B[bufs.o_g() + size_t(r) * d.nv + h]);
        for (int j = 1; j < d.updates; ++j)
          B[beta_r + size_t(j) * d.nv] = sigm(in_value(b + size_t(r) * ld_ba + size_t(j) * d.nv + h));
      }
    }
  }
}

// Mamba-2's gates, in beta's and g's places: dt = softplus(b + dt_bias), g = -exp(A_log) dt.  A thread a head of a
// row; grid ceil(rows nv / 256), block 256.
template <class TIn>
__global__ void k_ssm_gates(GdnBufs bufs, int bufs_sel, const TIn* b, int ld_b, const float* A_log,
                            const float* dt_bias, const DevParams* P, int rows) {
  pdl_trigger();
  if (bufs.slot_stride > 0 && P->stopped) return;
  const int nv = bufs.d.nv;
  const size_t at = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (at >= size_t(rows) * nv) return;
  const int r = int(at / nv), h = int(at % nv);
  float* B = slot_base(bufs, P, bufs_sel);
  const float dt = softplus(in_value(b + size_t(r) * ld_b + h) + dt_bias[h]);
  B[bufs.o_beta() + at] = dt;
  B[bufs.o_g() + at] = __fmul_rn(-__expf(A_log[h]), dt);
}

// Fused Mamba-2 prefill causal conv (+ conv_b + SiLU) + gates (dt = softplus(b + dt_bias), g = -exp(A_log) * dt)
// in one pass (slot_stride == 0): 0-ULP bit-identical to k_gdn_conv<CK, TIn, true> + k_ssm_gates<TIn>.
// grid (ceil(C / 256) + 1, ceil(rows / r_step)), block 256: blocks < ceil(C / 256) run 256 conv channels over rows
// [r0, r0 + n) (advancing window from blockIdx.y == 0 and writing optional snapshot at snap_row); the last block
// computes (dt, g) over rows [r0, r0 + n) x [0, nv).
template <int CK, class TIn = float>
__global__ void __launch_bounds__(256)
    k_ssm_conv_gates(const TIn* __restrict__ mixed, int ld_mixed, const TIn* __restrict__ b, int ld_b,
                     const float* __restrict__ conv_w, float* __restrict__ win, size_t win_stride, int win_sel,
                     int win_out_sel, GdnBufs bufs, int bufs_sel, const float* __restrict__ A_log,
                     const float* __restrict__ dt_bias, const DevParams* P, int rows, int r_step, int snap_sel,
                     int snap_row) {
  pdl_trigger();
  constexpr int kPipe = 4;
  const GdnDims d = bufs.d;
  const int C = d.C(), ck = CK > 0 ? CK : d.ck;
  const int c_blocks = (C + 255) / 256;
  const int bx = int(blockIdx.x), i = int(threadIdx.x);
  const int r0 = int(blockIdx.y) * r_step, n = min(r_step, rows - r0);
  float* __restrict__ B = slot_base(bufs, P, bufs_sel);
  if (bx == c_blocks) {
    for (int e = i; e < n * d.nv; e += 256) {
      const int r = r0 + e / d.nv, h = e % d.nv;
      const float dt = softplus(in_value(b + size_t(r) * ld_b + h) + dt_bias[h]);
      B[bufs.o_beta() + size_t(r) * d.nv + h] = dt;
      B[bufs.o_g() + size_t(r) * d.nv + h] = __fmul_rn(-__expf(A_log[h]), dt);
    }
    return;
  }
  const int c = bx * 256 + i;
  if (c >= C) return;
  const float* w = win + size_t(slot_of(P, win_sel)) * win_stride;
  float* w_out = win_out_sel >= 0 && blockIdx.y == 0 ? win + size_t(slot_of(P, win_out_sel)) * win_stride : nullptr;
  const int snap_local = (snap_sel >= 0 && int(blockIdx.y) == max(snap_row - 1, 0) / r_step) ? (snap_row - r0) : -1;
  float* ws = snap_local >= 0 ? win + size_t(slot_of(P, snap_sel)) * win_stride : nullptr;

  GdnConvStream<CK> st;
  gdn_conv_start(st, mixed, ld_mixed, conv_w, w, C, ck, c, r0);
  if (snap_local == 0) st.store_window(ws, C, ck, c);

  const GdnConvOut dst = gdn_conv_out<true>(bufs, B, c);
  float* out_dst = dst.at;
  const size_t out_stride = dst.stride;
  const float bias = bufs.conv_b ? bufs.conv_b[c] : 0.f;
  float xv[kPipe];
#pragma unroll
  for (int k = 0; k < kPipe; ++k)
    if (k < n) xv[k] = in_value(mixed + size_t(r0 + k) * ld_mixed + c);
  for (int rb = 0; rb < n; rb += kPipe) {
    float nx[kPipe];
#pragma unroll
    for (int k = 0; k < kPipe; ++k)
      if (rb + kPipe + k < n) nx[k] = in_value(mixed + size_t(r0 + rb + kPipe + k) * ld_mixed + c);
#pragma unroll
    for (int k = 0; k < kPipe; ++k) {
      const int r = rb + k;
      if (r < n) {
        out_dst[size_t(r0 + r) * out_stride] = st.template step<false, true>(xv[k], ck, bias);
        if (r + 1 == snap_local) st.store_window(ws, C, ck, c);
      }
    }
#pragma unroll
    for (int k = 0; k < kPipe; ++k) xv[k] = nx[k];
  }
  if (w_out) gdn_conv_advance(st, w_out, mixed, ld_mixed, C, ck, c, rows, r_step);
}

// k_gdn_conv then k_gdn_prep in one kernel, for a prefill pass (slot_stride 0, dk <= 128): q and k stay in registers
// between the conv and their normalisation, so the raw rows never go to memory and back.  Each value comes from the
// same operations in the same order as in the two kernels (the shared stream and gates, prep's sums), so the bits are
// theirs; a row does not depend on the strip it falls in.  grid (nk + ceil(vd / 128) + 1, ceil(rows / r_step)),
// block 128: blocks < nk take a key head's q and k channels (thread i: dim i), the next ceil(vd / 128) the value
// channels, the last beta and g; each over rows [r0, r0 + r_step).
// 8 blocks an SM (64 registers) for ck = 4, 6 (80) for the generic instance (its runtime-indexed windows): no spills
// either way (sm_120, CUDA 13.0); 8 blocks spill the generic one.  OUT16 (gdn_conv_prep_out16): q and k stored as bf16
// (the float32 values rounded to nearest, as gdn_chunk's products round them) in the first half of their regions.
// V16 (gdn_conv_prep_all16, with OUT16): v stored so too, [rows][nv dv] bf16 in the first half of its region.
template <int CK, class TIn = float, bool OUT16 = false, bool V16 = false>
__global__ void __launch_bounds__(128, CK > 0 ? 8 : 6)
    k_gdn_conv_prep(const TIn* __restrict__ mixed, int ld_mixed, const TIn* __restrict__ b, const TIn* __restrict__ a,
                    int ld_ba, const float* __restrict__ conv_w, float* __restrict__ win, size_t win_stride,
                    int win_sel, int win_out_sel, GdnBufs bufs, int bufs_sel, const float* __restrict__ A_log,
                    const float* __restrict__ dt_bias, const DevParams* P, int rows, int r_step, int snap_sel,
                    int snap_row) {
  static_assert(OUT16 || !V16, "bf16 v is written beside bf16 q and k only");
  pdl_trigger();
  constexpr int kPipe = 4;  // rows whose inputs load together
  const GdnDims d = bufs.d;
  const int C = d.C(), ck = CK > 0 ? CK : d.ck;
  const int kd = d.nk * d.dk, vd = d.nv * d.dv, v_blocks = (vd + 127) / 128;
  const int bx = blockIdx.x, i = threadIdx.x;
  const int r0 = int(blockIdx.y) * r_step, n = min(r_step, rows - r0);
  float* __restrict__ B = slot_base(bufs, P, bufs_sel);
  if (bx == d.nk + v_blocks) {  // gates: (row, head) pairs across the block
    for (int e = i; e < n * d.nv; e += blockDim.x) {
      const int r = r0 + e / d.nv, h = e % d.nv;
      gdn_gates(in_value(b + size_t(r) * ld_ba + h), in_value(a + size_t(r) * ld_ba + h), A_log[h], dt_bias[h],
                d.g_min, &B[bufs.o_beta() + size_t(r) * d.nv + h], &B[bufs.o_g() + size_t(r) * d.nv + h]);
    }
    return;
  }
  const float* w = win + size_t(slot_of(P, win_sel)) * win_stride;
  float* w_out = win_out_sel >= 0 && blockIdx.y == 0 ? win + size_t(slot_of(P, win_out_sel)) * win_stride : nullptr;
  const int snap_local = (snap_sel >= 0 && int(blockIdx.y) == max(snap_row - 1, 0) / r_step) ? (snap_row - r0) : -1;
  float* ws = snap_local >= 0 ? win + size_t(slot_of(P, snap_sel)) * win_stride : nullptr;

  if (bx >= d.nk) {  // value channels: k_gdn_conv's loop
    const int v = (bx - d.nk) * 128 + i, c = 2 * kd + v;
    if (v >= vd) return;
    GdnConvStream<CK> st;
    gdn_conv_start(st, mixed, ld_mixed, conv_w, w, C, ck, c, r0);
    if (snap_local == 0) st.store_window(ws, C, ck, c);
    using VOut = std::conditional_t<V16, bf16, float>;
    VOut* out = reinterpret_cast<VOut*>(B + bufs.o_v()) + size_t(r0) * vd + v;
    float xv[kPipe];
#pragma unroll
    for (int k = 0; k < kPipe; ++k)
      if (k < n) xv[k] = in_value(mixed + size_t(r0 + k) * ld_mixed + c);
    for (int rb = 0; rb < n; rb += kPipe) {
      float nx[kPipe];  // the next rows' inputs load while these compute
#pragma unroll
      for (int k = 0; k < kPipe; ++k)
        if (rb + kPipe + k < n) nx[k] = in_value(mixed + size_t(r0 + rb + kPipe + k) * ld_mixed + c);
#pragma unroll
      for (int k = 0; k < kPipe; ++k) {
        const int r = rb + k;
        if (r < n) {
          if constexpr (V16) out[size_t(r) * vd] = __float2bfloat16_rn(st.template step<true>(xv[k], ck));
          else out[size_t(r) * vd] = st.step(xv[k], ck);
          if (r + 1 == snap_local) st.store_window(ws, C, ck, c);
        }
      }
#pragma unroll
      for (int k = 0; k < kPipe; ++k) xv[k] = nx[k];
    }
    if (w_out) gdn_conv_advance(st, w_out, mixed, ld_mixed, C, ck, c, rows, r_step);
    return;
  }

  // Key head bx: q and k dim i, normalised as k_gdn_prep (4 warps, double-buffered partial sums: 1 barrier per kPipe
  // rows, the same bits).
  __shared__ float sq[2][kPipe][4], sk[2][kPipe][4];
  const int lane = i & 31, warp = i >> 5;
  const bool dim = i < d.dk;
  const int cq = bx * d.dk + i, ckey = kd + cq;
  const float inv_sq_dk = __frsqrt_rn(float(d.dk));
  GdnConvStream<CK> sq_st, sk_st;
  if (dim) {
    gdn_conv_start(sq_st, mixed, ld_mixed, conv_w, w, C, ck, cq, r0);
    gdn_conv_start(sk_st, mixed, ld_mixed, conv_w, w, C, ck, ckey, r0);
    if (snap_local == 0) {
      sq_st.store_window(ws, C, ck, cq);
      sk_st.store_window(ws, C, ck, ckey);
    }
  }
  using TOut = std::conditional_t<OUT16, bf16, float>;
  TOut* qn = reinterpret_cast<TOut*>(bufs.qn_ptr(B)) + size_t(r0) * kd + cq;
  TOut* kn = reinterpret_cast<TOut*>(B + bufs.o_kn()) + size_t(r0) * kd + cq;
  float xq[kPipe] = {}, xk[kPipe] = {};
#pragma unroll
  for (int k = 0; k < kPipe; ++k)
    if (dim && k < n) {
      xq[k] = in_value(mixed + size_t(r0 + k) * ld_mixed + cq);
      xk[k] = in_value(mixed + size_t(r0 + k) * ld_mixed + ckey);
    }
  for (int rb = 0; rb < n; rb += kPipe) {
    float nq[kPipe] = {}, nk[kPipe] = {};
#pragma unroll
    for (int k = 0; k < kPipe; ++k)
      if (dim && rb + kPipe + k < n) {
        nq[k] = in_value(mixed + size_t(r0 + rb + kPipe + k) * ld_mixed + cq);
        nk[k] = in_value(mixed + size_t(r0 + rb + kPipe + k) * ld_mixed + ckey);
      }
    const int sb = (rb / kPipe) & 1;
#pragma unroll
    for (int k = 0; k < kPipe; ++k) {
      const int r = rb + k;
      if (r < n) {
        float q = 0.f, kv = 0.f;
        if (dim) {
          q = sq_st.template step<V16>(xq[k], ck);
          kv = sk_st.template step<V16>(xk[k], ck);
          if (r + 1 == snap_local) {
            sq_st.store_window(ws, C, ck, cq);
            sk_st.store_window(ws, C, ck, ckey);
          }
        }
        xq[k] = q;
        xk[k] = kv;
        const float wq = warp_sum(__fmul_rn(q, q));
        const float wk = warp_sum(__fmul_rn(kv, kv));
        if (lane == 0) sq[sb][k][warp] = wq, sk[sb][k][warp] = wk;
      }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kPipe; ++k) {
      const int r = rb + k;
      if (dim && r < n) {
        const float iq = rsqrtf(((sq[sb][k][0] + sq[sb][k][2]) + (sq[sb][k][1] + sq[sb][k][3])) + 1e-6f);
        const float ik = rsqrtf(((sk[sb][k][0] + sk[sb][k][2]) + (sk[sb][k][1] + sk[sb][k][3])) + 1e-6f);
        const float qv = xq[k] * iq * inv_sq_dk, kv = xk[k] * ik;
        if constexpr (OUT16) {
          qn[size_t(r) * kd] = __float2bfloat16_rn(qv);
          kn[size_t(r) * kd] = __float2bfloat16_rn(kv);
        } else {
          qn[size_t(r) * kd] = qv;
          kn[size_t(r) * kd] = kv;
        }
      }
    }
#pragma unroll
    for (int k = 0; k < kPipe; ++k) xq[k] = nq[k], xk[k] = nk[k];
  }
  if (w_out && dim) {
    gdn_conv_advance(sq_st, w_out, mixed, ld_mixed, C, ck, cq, rows, r_step);
    gdn_conv_advance(sk_st, w_out, mixed, ld_mixed, C, ck, ckey, rows, r_step);
  }
}

// One tree-round conv row for a single channel: exact __fmul_rn / __fmaf_rn / silu order of k_gdn_conv_tree.
template <int CK, int NX, int COLS, int NT>
__device__ __forceinline__ float gdn_tree_conv_row(const GdnConvStream<CK>& st, const float (&xs)[NX][COLS],
                                                   const unsigned char (&t_depth)[NT],
                                                   const unsigned char (&t_path)[NT][NT], int r, int ck, int col) {
  const int depth = t_depth[r];
  float acc = __fmul_rn(xs[ck - 1 + r][col], st.cw[CK > 0 ? CK - 1 : ck - 1]);
#pragma unroll
  for (int j = 0; j < GdnConvIn<CK>::kMaxCk - 1; ++j)
    if (j < ck - 1) {
      const int e = depth - (ck - 1) + j;
      acc = __fmaf_rn(xs[ck - 1 + (e >= 0 ? int(t_path[r][e]) : e)][col], st.cw[j], acc);
    }
  return silu(acc);
}

// Fused causal conv (+SiLU) + q/k L2 normalisation + gates for rounds (rows <= kConvRows, chain or TreeRows):
// supports replay-slot writes (bufs.slot_stride > 0), optional window advance, P->stopped, and PDL overlap.
// Preloads static weights (conv_w, A_log, dt_bias) and prior-round conv window win[win_sel] ahead of pdl_wait(),
// then calls pdl_trigger() right after pdl_wait() so k_gdn_recur_lanes overlaps its DRAM state read behind this
// kernel.  0-ULP bit-identical to k_gdn_conv / k_gdn_conv_tree followed by k_gdn_prep.
// PDL Rule 5: producer-written inputs (mixed, b, a, P, tree) and mutable win/bufs never use const __restrict__ / __ldg.
// grid (nk + ceil(nv * dv / 128) + 1), block 128.
template <int CK, bool TREE>
__global__ void __launch_bounds__(128, !TREE ? (CK > 0 ? 8 : 6) : 2)
    k_gdn_conv_prep_round(const float* mixed, int ld_mixed, const float* b, const float* a, int ld_ba,
                          const float* __restrict__ conv_w, float* win, size_t win_stride, int win_sel,
                          int win_out_sel, int skip, GdnBufs bufs, int bufs_sel, const float* __restrict__ A_log,
                          const float* __restrict__ dt_bias, const DevParams* P, int rows, const TreeRows* tree) {
  constexpr int kPipe = 4;
  constexpr int kMaxCk = GdnConvIn<CK>::kMaxCk;
  constexpr int NX = kConvRows + kMaxCk - 1;
  const GdnDims d = bufs.d;
  const int C = d.C(), ck = CK > 0 ? CK : d.ck;
  const int kd = d.nk * d.dk, vd = d.nv * d.dv, v_blocks = (vd + 127) / 128;
  const int bx = int(blockIdx.x), i = int(threadIdx.x);

  __shared__ float s_al[128], s_dtb[128];
  __shared__ float xs[TREE ? NX : 1][TREE ? 128 : 1];
  __shared__ float sm_out[TREE ? kConvRows : 1][TREE ? 128 : 1];
  __shared__ float sq_t[TREE ? kConvRows : 1][TREE ? 4 : 1];
  __shared__ float sk_t[TREE ? kConvRows : 1][TREE ? 4 : 1];
  __shared__ float sq_p[TREE ? 1 : 2][TREE ? 1 : kPipe][TREE ? 1 : 4];
  __shared__ float sk_p[TREE ? 1 : 2][TREE ? 1 : kPipe][TREE ? 1 : 4];
  __shared__ unsigned char t_depth[TREE ? kConvRows : 1];
  __shared__ unsigned char t_path[TREE ? kConvRows : 1][TREE ? kConvRows : 1];

  if (bx == d.nk + v_blocks) {  // gates: preload static A_log / dt_bias ahead of pdl_wait()
    if (i < d.nv) {
      s_al[i] = A_log[i];
      s_dtb[i] = dt_bias[i];
    }
    __syncthreads();
    pdl_wait();
    pdl_trigger();
    if (bufs.slot_stride > 0 && P->stopped) return;
    float* B = slot_base(bufs, P, bufs_sel);
    for (int e = i; e < rows * d.nv; e += 128) {
      const int r = e / d.nv, h = e - r * d.nv;
      const float al = h < 128 ? s_al[h] : A_log[h];
      const float dtb = h < 128 ? s_dtb[h] : dt_bias[h];
      gdn_gates(b[size_t(r) * ld_ba + h], a[size_t(r) * ld_ba + h], al, dtb, d.g_min,
                &B[bufs.o_beta() + size_t(r) * d.nv + h], &B[bufs.o_g() + size_t(r) * d.nv + h]);
    }
    return;
  }

  const float* w = win + size_t(slot_of(P, win_sel)) * win_stride;
  if (bx >= d.nk) {  // value channels
    const int v = (bx - d.nk) * 128 + i, c = 2 * kd + v;
    GdnConvStream<CK> st;
    if (v < vd) st.load_before(conv_w, w, C, ck, c);
    pdl_wait();
    pdl_trigger();
    if (bufs.slot_stride > 0 && P->stopped) return;
    float* B = slot_base(bufs, P, bufs_sel);
    const bool keep_rows = bufs.slot_stride > 0;
    if constexpr (TREE) {
      for (int k = i; k < kConvRows * kConvRows; k += 128)
        t_path[k / kConvRows][k % kConvRows] = tree->path[k / kConvRows][k % kConvRows];
      if (i < kConvRows) t_depth[i] = static_cast<unsigned char>(tree->depth[i]);
      __syncthreads();
      if (v >= vd) return;
      if constexpr (CK > 0) {
#pragma unroll
        for (int j = 0; j < CK - 1; ++j) xs[j][i] = st.w[j];
      } else {
        for (int j = 0; j < ck - 1; ++j) xs[j][i] = st.w[j];
      }
      for (int r = 0; r < rows; ++r) {
        const float x = mixed[size_t(r) * ld_mixed + c];
        xs[ck - 1 + r][i] = x;
        if (keep_rows) B[size_t(r) * C + c] = x;
      }
      float* v_out = B + bufs.o_v() + v;
      for (int r = 0; r < rows; ++r)
        v_out[size_t(r) * vd] = gdn_tree_conv_row<CK>(st, xs, t_depth, t_path, r, ck, i);
      return;
    } else {
      if (v >= vd) return;
      float* v_out = B + bufs.o_v() + v;
      float xv[kPipe];
#pragma unroll
      for (int k = 0; k < kPipe; ++k)
        if (k < rows) xv[k] = mixed[size_t(k) * ld_mixed + c];
      for (int rb = 0; rb < rows; rb += kPipe) {
        float nx[kPipe];
#pragma unroll
        for (int k = 0; k < kPipe; ++k)
          if (rb + kPipe + k < rows) nx[k] = mixed[size_t(rb + kPipe + k) * ld_mixed + c];
#pragma unroll
        for (int k = 0; k < kPipe; ++k) {
          const int r = rb + k;
          if (r < rows) {
            v_out[size_t(r) * vd] = st.step(xv[k], ck);
            if (keep_rows) B[size_t(r) * C + c] = xv[k];
          }
        }
#pragma unroll
        for (int k = 0; k < kPipe; ++k) xv[k] = nx[k];
      }
      if (win_out_sel >= 0 && !(skip == kSkipIfStopped && P->stopped))
        st.store_window(win + size_t(slot_of(P, win_out_sel)) * win_stride, C, ck, c);
      return;
    }
  }

  // Key head bx: q and k dim i, normalised in k_gdn_prep's exact warp/block4 order.
  const int lane = i & 31, warp = i >> 5;
  const bool dim = i < d.dk;
  const int cq = bx * d.dk + i, ckey = kd + cq;
  const float inv_sq_dk = __frsqrt_rn(float(d.dk));
  GdnConvStream<CK> sq_st, sk_st;
  if (dim) {
    sq_st.load_before(conv_w, w, C, ck, cq);
    sk_st.load_before(conv_w, w, C, ck, ckey);
  }
  pdl_wait();
  pdl_trigger();
  if (bufs.slot_stride > 0 && P->stopped) return;
  float* B = slot_base(bufs, P, bufs_sel);
  const bool keep_rows = bufs.slot_stride > 0;
  float* qn = bufs.qn_ptr(B) + cq;
  float* kn = B + bufs.o_kn() + cq;
  if constexpr (TREE) {
    for (int k = i; k < kConvRows * kConvRows; k += 128)
      t_path[k / kConvRows][k % kConvRows] = tree->path[k / kConvRows][k % kConvRows];
    if (i < kConvRows) t_depth[i] = static_cast<unsigned char>(tree->depth[i]);
    __syncthreads();
    if (dim) {
      if constexpr (CK > 0) {
#pragma unroll
        for (int j = 0; j < CK - 1; ++j) xs[j][i] = sq_st.w[j];
      } else {
        for (int j = 0; j < ck - 1; ++j) xs[j][i] = sq_st.w[j];
      }
      for (int r = 0; r < rows; ++r) {
        const float x = mixed[size_t(r) * ld_mixed + cq];
        xs[ck - 1 + r][i] = x;
        if (keep_rows) B[size_t(r) * C + cq] = x;
      }
    }
    for (int r = 0; r < rows; ++r) {
      float q = 0.f;
      if (dim) {
        q = gdn_tree_conv_row<CK>(sq_st, xs, t_depth, t_path, r, ck, i);
        sm_out[r][i] = q;
      }
      const float wq = warp_sum(__fmul_rn(q, q));
      if (lane == 0) sq_t[r][warp] = wq;
    }
    __syncthreads();
    if (dim) {
      for (int r = 0; r < rows; ++r) {
        const float iq = rsqrtf(((sq_t[r][0] + sq_t[r][2]) + (sq_t[r][1] + sq_t[r][3])) + 1e-6f);
        qn[size_t(r) * kd] = sm_out[r][i] * iq * inv_sq_dk;
      }
      // Thread-private columns xs[*][i] and sm_out[*][i] and disjoint sk_t need no barrier between Q and K.
      if constexpr (CK > 0) {
#pragma unroll
        for (int j = 0; j < CK - 1; ++j) xs[j][i] = sk_st.w[j];
      } else {
        for (int j = 0; j < ck - 1; ++j) xs[j][i] = sk_st.w[j];
      }
      for (int r = 0; r < rows; ++r) {
        const float x = mixed[size_t(r) * ld_mixed + ckey];
        xs[ck - 1 + r][i] = x;
        if (keep_rows) B[size_t(r) * C + ckey] = x;
      }
    }
    for (int r = 0; r < rows; ++r) {
      float kv = 0.f;
      if (dim) {
        kv = gdn_tree_conv_row<CK>(sk_st, xs, t_depth, t_path, r, ck, i);
        sm_out[r][i] = kv;
      }
      const float wk = warp_sum(__fmul_rn(kv, kv));
      if (lane == 0) sk_t[r][warp] = wk;
    }
    __syncthreads();
    if (dim) {
      for (int r = 0; r < rows; ++r) {
        const float ik = rsqrtf(((sk_t[r][0] + sk_t[r][2]) + (sk_t[r][1] + sk_t[r][3])) + 1e-6f);
        kn[size_t(r) * kd] = sm_out[r][i] * ik;
      }
    }
  } else {
    float xq[kPipe] = {}, xk[kPipe] = {};
#pragma unroll
    for (int k = 0; k < kPipe; ++k)
      if (dim && k < rows) {
        xq[k] = mixed[size_t(k) * ld_mixed + cq];
        xk[k] = mixed[size_t(k) * ld_mixed + ckey];
      }
    for (int rb = 0; rb < rows; rb += kPipe) {
      float nq[kPipe] = {}, nk[kPipe] = {};
#pragma unroll
      for (int k = 0; k < kPipe; ++k)
        if (dim && rb + kPipe + k < rows) {
          nq[k] = mixed[size_t(rb + kPipe + k) * ld_mixed + cq];
          nk[k] = mixed[size_t(rb + kPipe + k) * ld_mixed + ckey];
        }
      const int sb = (rb / kPipe) & 1;
#pragma unroll
      for (int k = 0; k < kPipe; ++k) {
        const int r = rb + k;
        if (r < rows) {
          float q = 0.f, kv = 0.f;
          if (dim) {
            if (keep_rows) {
              B[size_t(r) * C + cq] = xq[k];
              B[size_t(r) * C + ckey] = xk[k];
            }
            q = sq_st.step(xq[k], ck);
            kv = sk_st.step(xk[k], ck);
          }
          xq[k] = q;
          xk[k] = kv;
          const float wq = warp_sum(__fmul_rn(q, q));
          const float wk = warp_sum(__fmul_rn(kv, kv));
          if (lane == 0) sq_p[sb][k][warp] = wq, sk_p[sb][k][warp] = wk;
        }
      }
      __syncthreads();
#pragma unroll
      for (int k = 0; k < kPipe; ++k) {
        const int r = rb + k;
        if (dim && r < rows) {
          const float iq = rsqrtf(((sq_p[sb][k][0] + sq_p[sb][k][2]) + (sq_p[sb][k][1] + sq_p[sb][k][3])) + 1e-6f);
          const float ik = rsqrtf(((sk_p[sb][k][0] + sk_p[sb][k][2]) + (sk_p[sb][k][1] + sk_p[sb][k][3])) + 1e-6f);
          qn[size_t(r) * kd] = xq[k] * iq * inv_sq_dk;
          kn[size_t(r) * kd] = xk[k] * ik;
        }
      }
#pragma unroll
      for (int k = 0; k < kPipe; ++k) xq[k] = nq[k], xk[k] = nk[k];
    }
    if (win_out_sel >= 0 && !(skip == kSkipIfStopped && P->stopped) && dim) {
      float* w_out = win + size_t(slot_of(P, win_out_sel)) * win_stride;
      sq_st.store_window(w_out, C, ck, cq);
      sk_st.store_window(w_out, C, ck, ckey);
    }
  }
}

// grid (nv, ceil(dv / 8)); block 256: one warp per state column, 4 key dims per lane (dk <= 128).  U: bufs.d.updates,
// the delta steps a row (the decay before the first, the output after the last).
template <int U = 1>
__global__ void __launch_bounds__(256) k_gdn_recur(float* S, size_t s_stride, int in_sel, int out_sel, GdnBufs bufs,
                                                   int bufs_sel, const DevParams* P, float* out, int rows,
                                                   const int* rows_dev, int skip) {
  pdl_trigger();
  if ((skip == kSkipIfNoop && P->noop) || (skip == kSkipIfStopped && P->stopped)) return;
  const GdnDims d = bufs.d;
  const int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int j = blockIdx.y * 8 + warp;
  if (j >= d.dv) return;
  if (rows_dev) rows = *rows_dev + 1;
  const int kh = d.key_head(h);
  const float* sin_ = S + size_t(slot_of(P, in_sel)) * s_stride + (size_t(h) * d.dv + j) * d.dk;
  const float* B = slot_base(bufs, P, bufs_sel);
  const float* vbuf = B + bufs.o_v();
  const int vd = d.nv * d.dv;
  float s[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int i = lane + 32 * e;
    s[e] = i < d.dk ? sin_[i] : 0.f;
  }
  for (int r = 0; r < rows; ++r) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const size_t sr = size_t(r) * U + u;  // the row's step u
      const bool last = u == U - 1;
      const float* kn = B + bufs.o_kn() + (sr * d.nk + kh) * d.dk;
      const float* qn = bufs.qn_ptr(B) + (size_t(r) * d.nk + kh) * d.dk;
      const float decay = __expf(B[bufs.o_g() + size_t(r) * d.nv + h]);
      const float beta = B[bufs.o_beta() + sr * d.nv + h];
      const float vj = vbuf[sr * vd + h * d.dv + j];
      float kk[4], mem = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = lane + 32 * e;
        kk[e] = i < d.dk ? kn[i] : 0.f;
        if (u == 0) s[e] *= decay;
        mem += s[e] * kk[e];
      }
      const float delta = (vj - warp_sum(mem)) * beta;
      float o = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = lane + 32 * e;
        s[e] += kk[e] * delta;
        if (out && last) o += s[e] * (i < d.dk ? qn[i] : 0.f);
      }
      if (out && last) {
        o = warp_sum(o);
        if (lane == 0) out[(size_t(r) * d.nv + h) * d.dv + j] = o;
      }
    }
  }
  if (out_sel >= 0) {
    float* so = S + size_t(slot_of(P, out_sel)) * s_stride + (size_t(h) * d.dv + j) * d.dk;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int i = lane + 32 * e;
      if (i < d.dk) so[i] = s[e];
    }
  }
}

// The recurrence with four lanes per state row j: lane p of the group holds
// the key dims i = 16 m + 4 p + e (DK / 4 of them, float4 e).  Per row, both
// sums over i run on the old state in one pass, (S k) and (S q), each a
// per-lane sum ((e0 + e1) + (e2 + e3)) and two shuffles that leave the same
// value in all four lanes; then
//   mem = decay (S k),  delta = (v - mem) beta,
//   o = decay (S q) + delta (k . q),  S = decay S + delta k^T,
// which is S <- decay S, S += delta k^T, o = S q with o off the path to the
// next row.  Every rounding is spelled out (__fmaf_rn / __fmul_rn): left to
// contraction, the compiler may fuse a different product in the copy that
// writes outputs than in the one that does not, and a fold would then leave
// other bits than the verification that produced the outputs.  A row's
// arithmetic does not depend on how many rows run together: prefill,
// verification, fold and decode give the same bits for the same inputs.
constexpr int kGdnJB = 32, kGdnRT = 16;
// The most rows k_gdn_round takes; more go through the four kernels (cuda_bench gdn, RTX 5090: 16 rows 12.7 us a layer
// there, 14.6 in one kernel).  It has an instance for each row count: the steps up to the recurrence take all of an
// instance's rows side by side; a bigger one pays for rows a round lacks (1 row: 4.3 us in the 4-row one, 2.9 alone).
constexpr int kGdnRoundRows = 8;

// A round's inputs from the in-projection's rows, every row's loaded at once (k_gdn_round, k_gdn_round_nocluster):
// the thread's conv channels of q, k and v, the gates' b and a of one row, and the gated norm's z of the warp's rows
// warp, warp + 4, ... below RT (kWarpRows at most).  Rows past `rows` hold zeros.
template <int RT>
struct GdnRoundIn {
  static constexpr int kWarpRows = (RT + 3) / 4;
  float q[RT], k[RT], v[RT], z[kWarpRows], b = 0.f, a = 0.f;
  // qk: the thread takes q and k channels cq and cx; vt: value channel cv; g: the row whose gates it takes (-1: none),
  // b at column gc and a nv columns after it; zt: it takes z at column zc.
  __device__ __forceinline__ void load(const float* proj, int ld, int rows, bool qk, int cq, int cx, bool vt, int cv,
                                       int g, int gc, int nv, int warp, bool zt, int zc) {
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const float* pr = proj + size_t(r) * ld;
      q[r] = r < rows && qk ? pr[cq] : 0.f;
      k[r] = r < rows && qk ? pr[cx] : 0.f;
      v[r] = r < rows && vt ? pr[cv] : 0.f;
    }
    if (g >= 0 && g < rows) {
      const float* pg = proj + size_t(g) * ld + gc;
      b = pg[0];
      a = pg[nv];
    }
#pragma unroll
    for (int i = 0; i < kWarpRows; ++i) {
      const int r = warp + 4 * i;
      z[i] = r < rows && zt ? proj[size_t(r) * ld + zc] : 0.f;
    }
  }
};

// k . q of one row (normalised, in shared memory), summed by one warp; every lane gets it.
template <int DK>
__device__ __forceinline__ float gdn_kq(const float* k, const float* q, int lane) {
  float a = 0.f;
#pragma unroll
  for (int i = lane; i < DK; i += 32) a = __fmaf_rn(k[i], q[i], a);
  return warp_sum(a);
}

// One delta step for the lane group of state row j (lane p of the group), the
// state decayed by `decay` first: updates s, returns o_j when OUTPUT.  k, q:
// the step's normalised key and the row's query (shared memory, 16-byte
// aligned); kq = gdn_kq(k, q).  SSM: Mamba-2's step, the same without mem
// (delta = v beta, beta its dt): S = decay S + delta k^T, o = decay (S q) +
// delta (k . q).
template <int DK, bool OUTPUT, bool SSM = false>
__device__ __forceinline__ float gdn_lanes_decayed(float (&s)[DK / 16][4], const float* k, const float* q, float v,
                                                   float beta, float decay, float kq, int p) {
  constexpr int M = DK / 16;
  float4 kk[M];
#pragma unroll
  for (int m = 0; m < M; ++m) kk[m] = *reinterpret_cast<const float4*>(k + 16 * m + 4 * p);
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
#pragma unroll
  for (int m = 0; m < M; ++m) {
    if constexpr (!SSM) {
      a0 = __fmaf_rn(s[m][0], kk[m].x, a0);
      a1 = __fmaf_rn(s[m][1], kk[m].y, a1);
      a2 = __fmaf_rn(s[m][2], kk[m].z, a2);
      a3 = __fmaf_rn(s[m][3], kk[m].w, a3);
    }
    if (OUTPUT) {
      const float4 qq = *reinterpret_cast<const float4*>(q + 16 * m + 4 * p);
      b0 = __fmaf_rn(s[m][0], qq.x, b0);
      b1 = __fmaf_rn(s[m][1], qq.y, b1);
      b2 = __fmaf_rn(s[m][2], qq.z, b2);
      b3 = __fmaf_rn(s[m][3], qq.w, b3);
    }
  }
  float sk = (a0 + a1) + (a2 + a3), sq = (b0 + b1) + (b2 + b3);
  if constexpr (!SSM) {
    sk += __shfl_xor_sync(0xffffffffu, sk, 1);
    sk += __shfl_xor_sync(0xffffffffu, sk, 2);
  }
  if (OUTPUT) {
    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
  }
  const float delta = SSM ? __fmul_rn(v, beta) : __fmul_rn(__fmaf_rn(-decay, sk, v), beta);
#pragma unroll
  for (int m = 0; m < M; ++m) {
    s[m][0] = __fmaf_rn(kk[m].x, delta, __fmul_rn(s[m][0], decay));
    s[m][1] = __fmaf_rn(kk[m].y, delta, __fmul_rn(s[m][1], decay));
    s[m][2] = __fmaf_rn(kk[m].z, delta, __fmul_rn(s[m][2], decay));
    s[m][3] = __fmaf_rn(kk[m].w, delta, __fmul_rn(s[m][3], decay));
  }
  return OUTPUT ? __fmaf_rn(delta, kq, __fmul_rn(decay, sq)) : 0.f;
}

// One row of the gated delta net (Mamba-2's where SSM): its step after the decay exp(g).
template <int DK, bool OUTPUT, bool SSM = false>
__device__ __forceinline__ float gdn_lanes_step(float (&s)[DK / 16][4], const float* k, const float* q, float v,
                                                float beta, float g, float kq, int p) {
  return gdn_lanes_decayed<DK, OUTPUT, SSM>(s, k, q, v, beta, __expf(g), kq, p);
}

// A state row (DK floats, 16-byte aligned) into the lane group's registers, and back.
template <int DK>
__device__ __forceinline__ void gdn_state_load(float (&s)[DK / 16][4], const float* row, int p) {
#pragma unroll
  for (int m = 0; m < DK / 16; ++m) {
    const float4 v = *reinterpret_cast<const float4*>(row + 16 * m + 4 * p);
    s[m][0] = v.x;
    s[m][1] = v.y;
    s[m][2] = v.z;
    s[m][3] = v.w;
  }
}
template <int DK>
__device__ __forceinline__ void gdn_state_store(const float (&s)[DK / 16][4], float* row, int p) {
#pragma unroll
  for (int m = 0; m < DK / 16; ++m)
    *reinterpret_cast<float4*>(row + 16 * m + 4 * p) = make_float4(s[m][0], s[m][1], s[m][2], s[m][3]);
}

// grid (nv, ceil(dv / kGdnJB)); block 128.  The per-row inputs (normalised k
// and q, v, beta, g; a row's U keys, values and betas) stream through shared
// memory RT rows at a time, double-buffered with cp.async; k . q (with the
// row's last key) is computed once per row while staging.
template <int DK, bool FOLD = false, int U = 1, int RT = kGdnRT>
struct GdnStage {
  float k[RT * U][DK], q[RT][DK], v[RT * U][kGdnJB], beta[RT * U], g[RT], kq[RT];
};
template <int DK, int U, int RT>
struct GdnStage<DK, true, U, RT> {
  float k[RT * U][DK], v[RT * U][kGdnJB], beta[RT * U], g[RT];
};
// Rows a stage of k_gdn_recur_lanes holds, and its stages: a tree's rows in one stage (a row replays its ancestors'
// steps from it); a gated delta product's three steps a row fit the 48 KB of static shared memory as two stages of 8
// rows, or a tree's 16 rows in one.
template <bool TREE, int U>
__host__ __device__ constexpr int gdn_stage_rows() {
  return U == 1 || TREE ? kGdnRT : kGdnRT / 2;
}
template <bool TREE, int U, bool PDL = false>
__host__ __device__ constexpr int gdn_stages() {
  return (TREE && U > 1) || (PDL && U == 1) ? 1 : 2;
}

// Row rr of a stage for the lane group: the state decayed by exp(g) once, then the row's U delta steps
// (gdn_lanes_decayed); o_j after the last step when OUTPUT.  At U = 1, gdn_lanes_step.
template <int DK, int U, bool OUTPUT, bool SSM, class Stage>
__device__ __forceinline__ float gdn_lanes_row(float (&s)[DK / 16][4], const Stage& t, int rr, int jl, int p) {
  float o = 0.f;
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const int sr = rr * U + u;
    const float decay = u == 0 ? __expf(t.g[rr]) : 1.f;
    if constexpr (OUTPUT) {
      if (u == U - 1) {
        o = gdn_lanes_decayed<DK, true, SSM>(s, t.k[sr], t.q[rr], t.v[sr][jl], t.beta[sr], decay, t.kq[rr], p);
        continue;
      }
    }
    gdn_lanes_decayed<DK, false, SSM>(s, t.k[sr], nullptr, t.v[sr][jl], t.beta[sr], decay, 0.f, p);
  }
  return o;
}

// layers non-null: layer blockIdx.z of them (gdn_fold_layers), its state and replay buffers in place of S and bufs'.
// TREE (a round's tree, rows <= kGdnRT, no state written): row r goes on from its parent's state; where the parent is
// not the row before, the start state is loaded again and the parent's path replayed (the same steps), so each row
// gets the bits of its path decoded alone.
// FOLD (out == nullptr: commit fold): omits q/kq from shared memory (37 KB -> 20.7 KB) and compiles only the
// no-output step so 4 blocks/SM fit.
// SSM: Mamba-2's step, its output with D v added (bufs.D; a fold has no output and reads none); one update a row.
// U: bufs.d.updates, the delta steps a row.
// PDL: programmatic dependent launch for output rounds (rows <= kGdnRT): preloads prior-round state S from DRAM
// ahead of pdl_wait(), then fires pdl_trigger() right after pdl_wait() before staging B/Q/tree (PDL Rule 5: no
// const __restrict__ / __ldg on any producer-written buffer).  Uses NS = 1 (18.2 KB SMEM) at U = 1.
template <int DK, bool TREE = false, bool FOLD = false, bool SSM = false, int U = 1, bool PDL = false>
__global__ void __launch_bounds__(128) k_gdn_recur_lanes(float* S, size_t s_stride, int in_sel, int out_sel,
                                                         GdnBufs bufs, int bufs_sel, const DevParams* P, float* out,
                                                         int rows, const int* rows_dev, int skip,
                                                         const GdnLayer* layers, const TreeRows* tree = nullptr) {
  constexpr int RT = gdn_stage_rows<TREE, U>(), NS = gdn_stages<TREE, U, PDL>();
  static_assert(!SSM || U == 1, "Mamba-2 takes one update a row");
  static_assert(!PDL || !FOLD, "PDL state preload is for output recurrence launches, not folds");
  if constexpr (!PDL) {
    pdl_trigger();
    if ((skip == kSkipIfNoop && P->noop) || (skip == kSkipIfStopped && P->stopped) ||
        (skip == kSkipUnlessFoldDue && !P->fold_due))
      return;
  }
  if (layers) {
    S = layers[blockIdx.z].S;
    bufs.base = layers[blockIdx.z].replay;
  }
  __shared__ __align__(16) GdnStage<DK, FOLD, U, RT> sm[NS];
  // TREE: each row's depth and path, read from the tree table once (not two dependent loads between steps).
  __shared__ unsigned char t_depth[TREE ? kGdnRT : 1], t_path[TREE ? kGdnRT : 1][TREE ? kGdnRT : 1];
  const GdnDims d = bufs.d;
  const int h = blockIdx.x, tid = threadIdx.x, p = tid & 3, jl = tid >> 2, warp = tid >> 5, lane = tid & 31;
  const int j0 = blockIdx.y * kGdnJB, j = j0 + jl;
  const bool live = j < d.dv;  // all four lanes of a group agree; dead groups still shuffle
  const int kh = d.key_head(h), vd = d.nv * d.dv;
  const int jn = min(kGdnJB, d.dv - j0);
  const float skip_w = SSM && !FOLD && bufs.D ? bufs.D[h] : 0.f;
  float s[DK / 16][4];
  const float* s_in = S + size_t(slot_of(P, in_sel)) * s_stride + (size_t(h) * d.dv + (live ? j : 0)) * DK;
  if constexpr (PDL) {
    // Load prior-round state S (2 MB/layer) from DRAM while conv_prep finishes writing q/k/v/beta/g.
    gdn_state_load<DK>(s, s_in, p);
    pdl_wait();
    pdl_trigger();
    if ((skip == kSkipIfNoop && P->noop) || (skip == kSkipIfStopped && P->stopped) ||
        (skip == kSkipUnlessFoldDue && !P->fold_due))
      return;
  }
  if constexpr (TREE) {  // made visible by the first chunk's barrier
    for (int i = tid; i < kGdnRT * kGdnRT; i += blockDim.x)
      t_path[i / kGdnRT][i % kGdnRT] = tree->path[i / kGdnRT][i % kGdnRT];
    if (tid < kGdnRT) t_depth[tid] = static_cast<unsigned char>(tree->depth[tid]);
  }
  if (rows_dev) rows = *rows_dev + 1;
  const float* B = slot_base(bufs, P, bufs_sel);
  const float* Q = bufs.qn_ptr(B);
  const bool b_aligned16 = (reinterpret_cast<uintptr_t>(B) & 15u) == 0;
  const bool k_aligned16 = b_aligned16 && ((bufs.o_kn() & 3u) == 0) &&
                           (FOLD || !out || (reinterpret_cast<uintptr_t>(Q) & 15u) == 0);
  const bool v_aligned16 = b_aligned16 && ((bufs.o_v() & 3u) == 0) && ((d.dv & 3) == 0) && ((jn & 3) == 0);

  // Copies rows [r0, r0 + n) of the inputs into buffer `buf` (only the rows that exist): the keys, values and betas
  // of their n U steps (step-rows r0 U ..), their queries and g.
  auto stage = [&](int buf, int r0, int n) {
    if (k_aligned16) {
      constexpr int DK4 = DK / 4;
      for (int idx = tid; idx < n * U * DK4; idx += 128) {
        const int r = idx / DK4, i = (idx % DK4) * 4;
        cp_async16(&sm[buf].k[r][i], B + bufs.o_kn() + (size_t(r0 * U + r) * d.nk + kh) * DK + i);
        if constexpr (!FOLD && U == 1)
          if (out) cp_async16(&sm[buf].q[r][i], Q + (size_t(r0 + r) * d.nk + kh) * DK + i);
      }
      if constexpr (!FOLD && U > 1) {
        if (out)
          for (int idx = tid; idx < n * DK4; idx += 128) {
            const int r = idx / DK4, i = (idx % DK4) * 4;
            cp_async16(&sm[buf].q[r][i], Q + (size_t(r0 + r) * d.nk + kh) * DK + i);
          }
      }
    } else {
      for (int idx = tid; idx < n * U * DK; idx += 128) {
        const int r = idx / DK, i = idx % DK;
        cp_async4(&sm[buf].k[r][i], B + bufs.o_kn() + (size_t(r0 * U + r) * d.nk + kh) * DK + i);
        if constexpr (!FOLD && U == 1)
          if (out) cp_async4(&sm[buf].q[r][i], Q + (size_t(r0 + r) * d.nk + kh) * DK + i);
      }
      if constexpr (!FOLD && U > 1) {
        if (out)
          for (int idx = tid; idx < n * DK; idx += 128) {
            const int r = idx / DK, i = idx % DK;
            cp_async4(&sm[buf].q[r][i], Q + (size_t(r0 + r) * d.nk + kh) * DK + i);
          }
      }
    }
    if (v_aligned16) {
      constexpr int JB4 = kGdnJB / 4;
      for (int idx = tid; idx < n * U * JB4; idx += 128) {
        const int r = idx / JB4, c = (idx % JB4) * 4;
        if (c < jn) cp_async16(&sm[buf].v[r][c], B + bufs.o_v() + size_t(r0 * U + r) * vd + h * d.dv + j0 + c);
      }
    } else {
      for (int idx = tid; idx < n * U * kGdnJB; idx += 128) {
        const int r = idx / kGdnJB, c = idx % kGdnJB;
        if (c < jn) cp_async4(&sm[buf].v[r][c], B + bufs.o_v() + size_t(r0 * U + r) * vd + h * d.dv + j0 + c);
      }
    }
    if (tid < n * U)
      cp_async4(&sm[buf].beta[tid], B + bufs.o_beta() + size_t(r0 * U + tid) * d.nv + h);
    else if (tid >= RT * U && tid < RT * U + n)
      cp_async4(&sm[buf].g[tid - RT * U], B + bufs.o_g() + size_t(r0 + tid - RT * U) * d.nv + h);
  };

  // Start chunk 0's async copy (non-PDL overlaps it with the DRAM state read; PDL already loaded S before pdl_wait()).
  const int chunks = (rows + RT - 1) / RT;
  if (chunks > 0) stage(0, 0, min(RT, rows));
  cp_async_commit();
  if constexpr (!PDL) gdn_state_load<DK>(s, s_in, p);
  for (int ch = 0; ch < chunks; ++ch) {
    const int buf = NS > 1 ? ch & 1 : 0, rn = min(RT, rows - ch * RT);
    if constexpr (NS > 1) {
      if (ch + 1 < chunks)  // buf ^ 1 was released by the barrier ending ch - 1
        stage(buf ^ 1, (ch + 1) * RT, min(RT, rows - (ch + 1) * RT));
      cp_async_commit();
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    GdnStage<DK, FOLD, U, RT>& t = sm[buf];
    if constexpr (!FOLD) {
      if (out) {  // k . q per row: warp w takes rows w, w + 4, ...
        for (int rr = warp; rr < rn; rr += 4) {
          const float a = gdn_kq<DK>(t.k[rr * U + U - 1], t.q[rr], lane);
          if (lane == 0) t.kq[rr] = a;
        }
        __syncthreads();
      }
    }
    for (int rr = 0; rr < rn; ++rr) {
      if constexpr (TREE) {  // rows < kGdnRT: rr is the row
        const int depth = t_depth[rr];
        if (rr > 0 && t_path[rr][depth - 1] != rr - 1) {
          gdn_state_load<DK>(s, s_in, p);
          for (int e = 0; e < depth; ++e) gdn_lanes_row<DK, U, false, SSM>(s, t, t_path[rr][e], jl, p);
        }
      }
      if constexpr (FOLD) {
        gdn_lanes_row<DK, U, false, SSM>(s, t, rr, jl, p);
      } else if (out) {
        float o = gdn_lanes_row<DK, U, true, SSM>(s, t, rr, jl, p);
        if constexpr (SSM) o = __fmaf_rn(skip_w, t.v[rr][jl], o);
        if (live && p == 0) out[(size_t(ch * RT + rr) * d.nv + h) * d.dv + j] = o;
      } else {
        gdn_lanes_row<DK, U, false, SSM>(s, t, rr, jl, p);
      }
    }
    __syncthreads();  // buf is restaged at ch + 1
  }
  if (out_sel >= 0 && live)
    gdn_state_store<DK>(s, S + size_t(slot_of(P, out_sel)) * s_stride + (size_t(h) * d.dv + j) * DK, p);
}

// After a tree round's accept: the accepted path's rows taken[1 ..] of the round's replay slot (kSlotLast) to rows
// 1 .. n_taken, where the commit's fold and a rewind read them: the conv inputs and outputs, the normalised k,
// beta and g.  Rows go in order (taken[d] >= d, so a row is read before anything lands on it).  layers non-null: layer
// blockIdx.y of them.
__global__ void k_gdn_compact(GdnBufs bufs, const GdnLayer* layers, const DevParams* P, const TreeRows* tree) {
  pdl_trigger();
  if (!tree_on(tree) || P->noop) return;
  if (layers) bufs.base = layers[blockIdx.y].replay;
  const GdnDims d = bufs.d;
  // a row's d.updates values, keys and betas, its g
  const int C = d.C(), kd = d.updates * d.nk * d.dk, vd = d.updates * d.nv * d.dv, nb = d.updates * d.nv;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  float* B = slot_base(bufs, P, kSlotLast);
  for (int e = 1; e <= tree->n_taken; ++e) {
    const int from = tree->taken[e];
    if (from == e) continue;
    if (i < C) B[size_t(e) * C + i] = B[size_t(from) * C + i];
    if (i < vd) B[bufs.o_v() + size_t(e) * vd + i] = B[bufs.o_v() + size_t(from) * vd + i];
    if (i < kd) B[bufs.o_kn() + size_t(e) * kd + i] = B[bufs.o_kn() + size_t(from) * kd + i];
    if (i < nb) B[bufs.o_beta() + size_t(e) * nb + i] = B[bufs.o_beta() + size_t(from) * nb + i];
    if (i < d.nv) B[bufs.o_g() + size_t(e) * d.nv + i] = B[bufs.o_g() + size_t(from) * d.nv + i];
  }
}

// grid (nv, ceil(rows / r_step)); block = dv threads.  o and z float32 or bf16 (each value converted as it is read).
template <class TZ = float, class TO = float>
__global__ void k_gdn_gated_norm(const TO* o, const TZ* z, int ld_z, const float* w, float eps, Out y, int nv,
                                 int dv, int rows, int r_step, bool sigmoid_output) {
  pdl_trigger();
  const int h = blockIdx.x, r0 = int(blockIdx.y) * r_step, r1 = min(rows, r0 + r_step);
  const int j = threadIdx.x;  // blockDim: dv rounded up to 32
  const float wj = j < dv ? w[j] : 0.f;
  const size_t o_stride = size_t(nv) * dv;
  if (blockDim.x == 128) {
    __shared__ float sw[2][4];
    const int lane = j & 31, warp = j >> 5;
    size_t at = size_t(r0) * o_stride + size_t(h) * dv + j;
    size_t zat = size_t(r0) * ld_z + size_t(h) * dv + j;
    float v = j < dv ? in_value(o + at) : 0.f;
    float zv = j < dv ? in_value(z + zat) : 0.f;
    for (int r = r0; r < r1; ++r) {
      const int b = (r - r0) & 1;
      const float ws = warp_sum(__fmul_rn(v, v));
      const float sz = j < dv ? (sigmoid_output ? 1.f / (1.f + expf(-zv)) : silu(zv)) : 0.f;
      // Prefetch next row's o and z before the barrier so their DRAM latency hides behind reduction + output store.
      float v_nxt = 0.f, z_nxt = 0.f;
      if (r + 1 < r1 && j < dv) {
        v_nxt = in_value(o + at + o_stride);
        z_nxt = in_value(z + zat + ld_z);
      }
      if (lane == 0) sw[b][warp] = ws;
      __syncthreads();
      const float inv = rsqrtf(((sw[b][0] + sw[b][2]) + (sw[b][1] + sw[b][3])) / dv + eps);
      const float val = __fmul_rn(__fmul_rn(__fmul_rn(v, inv), wj), sz);
      if (y.q8) {  // 8-bit rows (dv % 32 == 0): a warp holds 32 consecutive values of the row, one group
        put_q8<false, true>(y, r, (h * dv + j) >> 5, val);
      } else if (j < dv) {
        put<true>(y, at, at, val);
      }
      v = v_nxt;
      zv = z_nxt;
      at += o_stride;
      zat += ld_z;
    }
    return;
  }
  for (int r = r0; r < r1; ++r) {
    const size_t at = size_t(r) * o_stride + size_t(h) * dv + j;
    const float v = j < dv ? in_value(o + at) : 0.f;
    const float zv = j < dv ? in_value(z + size_t(r) * ld_z + size_t(h) * dv + j) : 0.f;
    const float sz = j < dv ? (sigmoid_output ? 1.f / (1.f + expf(-zv)) : silu(zv)) : 0.f;
    const float inv = rsqrtf(block_sum(__fmul_rn(v, v)) / dv + eps);
    const float val = __fmul_rn(__fmul_rn(__fmul_rn(v, inv), wj), sz);
    if (y.q8) {
      put_q8<false, true>(y, r, (h * dv + j) >> 5, val);
    } else if (j < dv) {
      put<true>(y, at, at, val);
    }
  }
}

// Mamba-2's output: t = o silu(z), y = w rmsnorm(t), the norm over each of nk groups of glen = nv dv / nk channels.
// grid (nk, ceil(rows / r_step)), one group a block; block glen rounded up to 32, at most 512: a thread holds every
// blockDim-th channel (at most kSsmNormHold), a warp 32 consecutive ones (put_q8).  The bound keeps a thread's
// registers to what a block of 512 has (CUDA 13.5 gives the kernel 140 without it, and the launch then fails).
constexpr int kSsmNormHold = 4, kSsmNormThreads = 512;
template <class TZ>
__global__ void __launch_bounds__(kSsmNormThreads)
    k_ssm_gated_norm(const float* o, const TZ* z, int ld_z, const float* w, float eps, Out y, int vd, int glen,
                     int rows, int r_step) {
  pdl_trigger();
  const int g0 = int(blockIdx.x) * glen, r0 = int(blockIdx.y) * r_step, r1 = min(rows, r0 + r_step);
  const int T = blockDim.x, tid = threadIdx.x;
  float wj[kSsmNormHold];
#pragma unroll
  for (int e = 0; e < kSsmNormHold; ++e) wj[e] = tid + e * T < glen ? w[g0 + tid + e * T] : 0.f;
  for (int r = r0; r < r1; ++r) {
    float t[kSsmNormHold], ss = 0.f;
#pragma unroll
    for (int e = 0; e < kSsmNormHold; ++e) {
      const int c = g0 + tid + e * T;
      t[e] = tid + e * T < glen ? __fmul_rn(o[size_t(r) * vd + c], silu(in_value(z + size_t(r) * ld_z + c))) : 0.f;
      ss = __fmaf_rn(t[e], t[e], ss);
    }
    const float inv = rsqrtf(block_sum(ss) / glen + eps);
#pragma unroll
    for (int e = 0; e < kSsmNormHold; ++e) {
      const int j = tid + e * T, c = g0 + j;
      if (y.q8) {  // whole groups of 32 (glen % 32 == 0): every lane of the warp, or none
        if (j < glen) put_q8<false, true>(y, r, c >> 5, t[e] * inv * wj[e]);
      } else if (j < glen) {
        put<true>(y, size_t(r) * vd + c, size_t(r) * vd + c, t[e] * inv * wj[e]);
      }
    }
  }
}

// block_sum's order for a block of 4 warps: warp 0 adds the per-warp sums
// with the same shuffles, which for values in lanes 0..3 (zeros above) is this.
__device__ __forceinline__ float block4_sum(const float (&w)[4]) { return (w[0] + w[2]) + (w[1] + w[3]); }

// k_gdn_gated_norm on bf16 o ([rows][nv dv], gdn_chunk_all16's), one warp a (row, head) and no barrier: lane l
// holds values l + 32 u (u < dv / 32), the values thread l + 32 u of k_gdn_gated_norm holds, so each u's warp_sum is
// that kernel's warp u's sum and block4_sum (zeros past dv / 32, which add nothing) its block_sum's order of the
// warps: on the converted o values, the float32 kernel's bits (the same inv, products and put_q8 groups).  Four warps a
// block, warp w the pair 4 blockIdx.x + w in row-major (row, head) order, so a block's warps read adjacent heads.
template <int U>
__global__ void __launch_bounds__(128)
    k_gdn_gated_norm_o16(const bf16* __restrict__ o, const bf16* __restrict__ z, int ld_z, const float* __restrict__ w,
                         float eps, Out y, int nv, int dv, int rows, bool sigmoid_output) {
  pdl_trigger();
  const int lane = threadIdx.x & 31;
  const int pair = int(blockIdx.x) * 4 + int(threadIdx.x >> 5);
  if (pair >= rows * nv) return;  // whole warps: every lane of a live warp reaches the shuffles below
  const int r = pair / nv, h = pair - r * nv;
  const size_t at = size_t(r) * nv * dv + size_t(h) * dv + lane;
  const size_t zat = size_t(r) * ld_z + size_t(h) * dv + lane;
  float v[U], zv[U], wj[U];
#pragma unroll
  for (int u = 0; u < U; ++u) {
    v[u] = __bfloat162float(o[at + 32 * u]);
    zv[u] = __bfloat162float(z[zat + 32 * u]);
    wj[u] = w[lane + 32 * u];
  }
  float part[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int u = 0; u < U; ++u) part[u] = warp_sum(__fmul_rn(v[u], v[u]));
  const float inv = rsqrtf(block4_sum(part) / dv + eps);
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const float sz = sigmoid_output ? 1.f / (1.f + expf(-zv[u])) : silu(zv[u]);  // k_gdn_gated_norm's
    const float val = v[u] * inv * wj[u] * sz;
    if (y.q8 && !y.q8_sums) {
      float m = fabsf(val);
#pragma unroll
      for (int s = 16; s; s >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
      const float dg = q8_scale_of(m);
      const float rcp_d = (dg > 0.f && dg <= 3.402823466e38f) ? __frcp_rn(dg) : 0.f;
      bool ok = rcp_d > 0.f;
      int qi = q8_of_rcp(val, rcp_d, ok);
      if (!ok) qi = q8_of(val, dg);
      const int grp = (h * dv + 32 * u) >> 5;
      y.q8[size_t(r) * y.q8_k + 32 * grp + lane] = int8_t(qi);
      if (!lane) y.q8_d[size_t(r) * (y.q8_k / 32) + grp] = dg;
    } else if (y.q8) {
      put_q8<false, true>(y, r, (h * dv + 32 * u) >> 5, val);
    } else {
      put<true>(y, at + 32 * u, at + 32 * u, val);
    }
  }
}

// Zero-barrier 1-warp-per-head PDL gated RMSNorm on float32 o (dv in {32, 64, 96, 128}, U = dv / 32):
// lane l holds values l + 32 u (u < U), matching k_gdn_gated_norm's warp_sum and block4_sum reduction order and
// product rounding (numerics.md rule 2) bit-for-bit across every Out mode (plain float32, split3, hi, f32, q8, also).
// Preloads static norm weights w[0..dv-1] (and z + act(z) when Z_READY, i.e. z finalized by w_in prior to the
// immediately preceding recurrence kernel) ahead of pdl_wait(), then fires pdl_trigger() right after pdl_wait() so
// gemm_presplit(w_out) overlaps cleanly.  PDL Rule 5: o and z never use const __restrict__ / __ldg.
template <int U, class TZ, bool Z_READY>
__global__ void __launch_bounds__(128)
    k_gdn_gated_norm_warp(const float* o, const TZ* z, int ld_z, const float* __restrict__ w, float eps, Out y, int nv,
                          int dv, int rows, bool sigmoid_output) {
  const int lane = int(threadIdx.x) & 31;
  const int pair = int(blockIdx.x) * int(blockDim.x >> 5) + int(threadIdx.x >> 5);
  const bool live = pair < rows * nv;
  const int r = live ? pair / nv : 0;
  const int h = live ? pair - r * nv : 0;
  const size_t at = size_t(r) * nv * dv + size_t(h) * dv + lane;
  const size_t zat = size_t(r) * ld_z + size_t(h) * dv + lane;

  float wj[U], sz[U];
  if (live) {
#pragma unroll
    for (int u = 0; u < U; ++u) wj[u] = w[lane + 32 * u];
    if constexpr (Z_READY) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const float zv = in_value(z + zat + 32 * u);
        sz[u] = sigmoid_output ? 1.f / (1.f + expf(-zv)) : silu(zv);
      }
    }
  }
  pdl_wait();
  pdl_trigger();
  if (!live) return;

  if constexpr (!Z_READY) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const float zv = in_value(z + zat + 32 * u);
      sz[u] = sigmoid_output ? 1.f / (1.f + expf(-zv)) : silu(zv);
    }
  }
  float v[U];
#pragma unroll
  for (int u = 0; u < U; ++u) v[u] = o[at + 32 * u];

  float part[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int u = 0; u < U; ++u) part[u] = warp_sum(__fmul_rn(v[u], v[u]));
  const float inv = rsqrtf(block4_sum(part) / dv + eps);

  float val[U];
#pragma unroll
  for (int u = 0; u < U; ++u) val[u] = __fmul_rn(__fmul_rn(__fmul_rn(v[u], inv), wj[u]), sz[u]);

  if (y.q8) {
    bool in[U];
#pragma unroll
    for (int u = 0; u < U; ++u) in[u] = true;
    put_q8_groups<false, U, true>(y, r, (h * dv) >> 5, 1, val, in);
  } else {
#pragma unroll
    for (int u = 0; u < U; ++u) put<true>(y, at + 32 * u, at + 32 * u, val[u]);
  }
}

// k_gdn_gated_norm_o16 for a prefill pass's rows with the per-row INT8 input the per-row TMA GEMMs read: one CTA a
// row (16 warps, 512 threads), a warp a head h = warp + 16 hp of up to MAX_HPW (2 for nv <= 32, 4 to 64), the head's
// U = dv / 32 values a lane as k_gdn_gated_norm_o16 computes them, then one scale a row (q8_scale_of of the largest
// |val| across nv * dv, row_scale[r]) and the int8 codes q8_of_rcp (q8_of where ok clears) in q8_out [rows][nv * dv]
// (no q8_scale).  The weights w[j] are static: loaded once with __ldg before pdl_wait; o and z come from the kernel
// before it.
template <int U, int MAX_HPW>
__global__ void __launch_bounds__(512, 2)
    k_gdn_gated_norm_o16_row_i8(const bf16* o, const bf16* z, int ld_z, const float* w, float eps, int nv, int dv,
                                bool sigmoid_output, int8_t* q8_out, float* row_scale) {
  pdl_trigger();
  const int r = int(blockIdx.x), warp = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31);
  float wj[U];
#pragma unroll
  for (int u = 0; u < U; ++u) wj[u] = __ldg(w + lane + 32 * u);
  pdl_wait();

  float val[MAX_HPW][U];
  float rmax = 0.f;
#pragma unroll
  for (int hp = 0; hp < MAX_HPW; ++hp) {
    const int h = warp + 16 * hp;
    if (h < nv) {
      const size_t at = size_t(r) * nv * dv + size_t(h) * dv + lane;
      const size_t zat = size_t(r) * ld_z + size_t(h) * dv + lane;
      float v[U], zv[U];
      float part[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int u = 0; u < U; ++u) {
        v[u] = __bfloat162float(o[at + 32 * u]);
        zv[u] = __bfloat162float(z[zat + 32 * u]);
      }
#pragma unroll
      for (int u = 0; u < U; ++u) part[u] = warp_sum(__fmul_rn(v[u], v[u]));
      const float inv = rsqrtf(block4_sum(part) / dv + eps);
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const float sz = sigmoid_output ? 1.f / (1.f + expf(-zv[u])) : silu(zv[u]);
        const float yv = v[u] * inv * wj[u] * sz;
        val[hp][u] = yv;
        rmax = fmaxf(rmax, fabsf(yv));
      }
    }
  }
#pragma unroll
  for (int s = 16; s; s >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, s));
  __shared__ float sh[16];
  if (lane == 0) sh[warp] = rmax;
  __syncthreads();
  if (warp == 0) {
    float m = lane < 16 ? sh[lane] : 0.f;
#pragma unroll
    for (int s = 8; s; s >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, s));
    if (lane == 0) {
      const float dg = q8_scale_of(m);
      sh[0] = dg;
      row_scale[r] = dg;
    }
  }
  __syncthreads();
  const float dg = sh[0];
  const float rcp_d = (dg > 0.f && dg <= 3.402823466e38f) ? __frcp_rn(dg) : 0.f;
  const size_t row_at = size_t(r) * (nv * dv);
#pragma unroll
  for (int hp = 0; hp < MAX_HPW; ++hp) {
    const int h = warp + 16 * hp;
    if (h < nv) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        bool ok = rcp_d > 0.f;
        int qi = q8_of_rcp(val[hp][u], rcp_d, ok);
        if (!ok) qi = q8_of(val[hp][u], dg);
        q8_out[row_at + size_t(h) * dv + 32 * u + lane] = int8_t(qi);
      }
    }
  }
}

// A round's conv of one q or k channel (k_gdn_conv's steps) over all RT rows: out[r] its output, also to dst[r][col];
// `end` the stream after row rows - 1 (its window the next slot's); row r < rows's input to replay[r C] (null: none).
// take false (a thread past the key head's channels): outputs zero, nothing written.
template <int RT, int CK, int W>
__device__ __forceinline__ void gdn_round_conv(GdnConvStream<CK>& st, GdnConvStream<CK>& end, const float (&x)[RT],
                                               float (&out)[RT], int ck, int rows, bool take, float (&dst)[RT][W],
                                               int col, float* replay, int C) {
#pragma unroll
  for (int r = 0; r < RT; ++r) out[r] = 0.f;
  if (!take) return;
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    out[r] = st.step(x[r], ck);
    dst[r][col] = out[r];
    if (r + 1 == rows) end = st;
    if (replay && r < rows) replay[size_t(r) * C] = x[r];
  }
}

// A round's q and k normalisation of one channel (k_gdn_prep's) over all RT rows: the conv outputs qo and ko scaled
// by the inverse norms of the per-warp sums of squares ssq and ssk (added as block_sum adds them) into sq[r][col] and
// sk[r][col]; row r < rows's normalised k to kn_out[r kn_ld] (null: none).
template <int DK, int RT>
__device__ __forceinline__ void gdn_round_norm(const float (&qo)[RT], const float (&ko)[RT], const float (&ssq)[RT][4],
                                               const float (&ssk)[RT][4], float (&sq)[RT][DK], float (&sk)[RT][DK],
                                               int col, int rows, float* kn_out, size_t kn_ld) {
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    const float iq = rsqrtf(block4_sum(ssq[r]) + 1e-6f), ik = rsqrtf(block4_sum(ssk[r]) + 1e-6f);
    const float qn = qo[r] * iq * __frsqrt_rn(float(DK)), kn = ko[r] * ik;
    sq[r][col] = qn;
    sk[r][col] = kn;
    if (kn_out && r < rows) kn_out[r * kn_ld] = kn;
  }
}

// A round of up to RT rows (gdn_round launches the instance of RT = rows) of one layer: k_gdn_conv, k_gdn_prep,
// k_gdn_recur_lanes and k_gdn_gated_norm in one kernel, every value from the
// same operations in the same order as there (the same bits; cuda_op_test
// checks).  grid (nv, ceil(dv / kGdnJB)) in clusters of gridDim.y blocks (one
// head); block 128.  Each block convolves and normalises its key head's q and
// k itself (all blocks of the key head do the same work; the first also
// writes them to the replay buffers).  The gated norm's sum over the head's dv
// outputs adds the cluster's per-block sums, read through distributed shared
// memory, as k_gdn_gated_norm's block_sum adds its warps' (block y of the
// cluster holds what warp y there holds).  next_sel >= 0 (plain decoding, one
// row): the advanced window and state go to that slot, unless P->stopped.
template <int DK, int CK, int RT>
__global__ void __launch_bounds__(128) k_gdn_round(const float* proj, int ld, const float* conv_w,
                                                   float* win, size_t win_stride, float* S, size_t s_stride,
                                                   int next_sel, const float* A_log, const float* dt_bias,
                                                   const float* gw, float eps, GdnBufs bufs, const DevParams* P,
                                                   int rows, Out y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  __trap();  // clusters are sm_90's: below it gdn_round_supported() runs the layer's kernels one by one instead
#else
  __shared__ __align__(16) float sq[RT][DK], sk[RT][DK];
  __shared__ float sv[RT][kGdnJB], so[RT][kGdnJB], sbeta[RT], sg[RT], skq[RT];
  __shared__ float ssq[RT][4], ssk[RT][4], spart[RT];
  namespace cg = cooperative_groups;
  cg::cluster_group cluster = cg::this_cluster();
  const GdnDims d = bufs.d;
  const int ck = CK > 0 ? CK : d.ck;
  const int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int kh = d.key_head(h), C = d.C(), kd = d.nk * DK, vd = d.nv * d.dv;
  const int j0 = blockIdx.y * kGdnJB, jn = min(kGdnJB, d.dv - j0);
  const bool lead = d.first_of_key(h) && blockIdx.y == 0;  // writes the key head's q and k
  const bool save_replay = !P->stopped;  // noop in-flight round must not clobber a prior round's replay slot
  const bool advance = next_sel >= 0 && !P->stopped;
  float* B = slot_base(bufs, P, kSlotCur);
  const float* w_cur = win + size_t(slot_of(P, kSlotCur)) * win_stride;
  float* w_next = advance ? win + size_t(slot_of(P, next_sel)) * win_stride : nullptr;

  // The state rows first: their loads overlap the conv.
  const int p = tid & 3, jl = tid >> 2, j = j0 + jl;
  const bool live = jl < jn;
  float s[DK / 16][4];
  gdn_state_load<DK>(s, S + size_t(slot_of(P, kSlotCur)) * s_stride + (size_t(h) * d.dv + (live ? j : j0)) * DK, p);
  // Nor are the weights, the conv window or the gates' parameters (the round's kernels write none of them): on their
  // way before the wait too, so that only the projection rows are left to come after it.
  // conv (k_gdn_conv): thread tid takes q and k dim tid, and value channel j0 + tid
  const int cq = kh * DK + tid, cx = kd + kh * DK + tid, cv = 2 * kd + h * d.dv + j0 + tid;
  GdnConvStream<CK> iq, ik, iv;
  if (tid < DK) {
    iq.load_before(conv_w, w_cur, C, ck, cq);
    ik.load_before(conv_w, w_cur, C, ck, cx);
  }
  if (tid < jn) iv.load_before(conv_w, w_cur, C, ck, cv);
  // The gated norm's weights for this block's outputs, and the gates' parameters of the head.
  const float gate_w = lane < jn ? gw[j0 + lane] : 0.f;
  const float a_log = A_log[h], dt_b = dt_bias[h];
  pdl_wait();  // the projection rows come from the kernel before
  pdl_trigger();
  // Every row's inputs at once (GdnRoundIn): loaded a row at a time between the stores below, each row would wait for
  // L2 in turn.  The steps up to the recurrence take all RT rows (those past `rows` from zeros, never read or written
  // out), so that the rows' sums go on side by side instead of each waiting for the one before.
  GdnRoundIn<RT> in;
  in.load(proj, ld, rows, tid < DK, cq, cx, tid < jn, cv, tid, C + vd + h, d.nv, warp, lane < jn,
          C + h * d.dv + j0 + lane);
  float qo[RT], ko[RT];
  GdnConvStream<CK> wq, wk, wv;  // the windows after the round's last row
  gdn_round_conv(iq, wq, in.q, qo, ck, rows, tid < DK, sq, tid, lead && save_replay ? B + cq : nullptr, C);
  gdn_round_conv(ik, wk, in.k, ko, ck, rows, tid < DK, sk, tid, lead && save_replay ? B + cx : nullptr, C);
  if (tid < jn) {
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const float vv = iv.step(in.v[r], ck);
      sv[r][tid] = vv;
      if (r + 1 == rows) wv = iv;
      if (r < rows && save_replay) {
        B[bufs.o_v() + size_t(r) * vd + h * d.dv + j0 + tid] = vv;
        B[size_t(r) * C + cv] = in.v[r];
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    // q and k per-warp sums of squares computed directly from registers (bit-identical to block_sum).
    const float a = warp_sum(__fmul_rn(qo[r], qo[r])), b = warp_sum(__fmul_rn(ko[r], ko[r]));
    if (lane == 0) ssq[r][warp] = a, ssk[r][warp] = b;
  }
  if (w_next) {
    if (tid < DK && lead) {
      wq.store_window(w_next, C, ck, cq);
      wk.store_window(w_next, C, ck, cx);
    }
    if (tid < jn) wv.store_window(w_next, C, ck, cv);
  }
  if (tid < rows) {  // gates (k_gdn_prep)
    gdn_gates(in.b, in.a, a_log, dt_b, d.g_min, &sbeta[tid], &sg[tid]);
    if (blockIdx.y == 0 && save_replay) {
      B[bufs.o_beta() + size_t(tid) * d.nv + h] = sbeta[tid];
      B[bufs.o_g() + size_t(tid) * d.nv + h] = sg[tid];
    }
  }
  __syncthreads();
  if (tid < DK)
    gdn_round_norm(qo, ko, ssq, ssk, sq, sk, tid, rows,
                   lead && save_replay ? B + bufs.o_kn() + size_t(kh) * DK + tid : nullptr, size_t(d.nk) * DK);
  __syncthreads();
#pragma unroll
  for (int i = 0; i < GdnRoundIn<RT>::kWarpRows; ++i) {
    const int r = warp + 4 * i;
    if (r >= RT) break;
    const float a = gdn_kq<DK>(sk[r], sq[r], lane);
    if (lane == 0) skq[r] = a;
  }
  __syncthreads();
  {  // the recurrence (k_gdn_recur_lanes)
    for (int r = 0; r < rows; ++r) {
      const float o = gdn_lanes_step<DK, true>(s, sk[r], sq[r], live ? sv[r][jl] : 0.f, sbeta[r], sg[r], skq[r], p);
      if (live && p == 0) so[r][jl] = o;
    }
    if (advance && live)
      gdn_state_store<DK>(s, S + size_t(slot_of(P, next_sel)) * s_stride + (size_t(h) * d.dv + j) * DK, p);
  }
  __syncthreads();
  // gated norm (k_gdn_gated_norm): this block's sum of squares per row, then the cluster's in block_sum's order
  float o[GdnRoundIn<RT>::kWarpRows];
#pragma unroll
  for (int i = 0; i < GdnRoundIn<RT>::kWarpRows; ++i) {
    const int r = warp + 4 * i;
    if (r >= RT) break;
    o[i] = r < rows && lane < jn ? so[r][lane] : 0.f;
    const float a = warp_sum(__fmul_rn(o[i], o[i]));
    if (lane == 0) spart[r] = a;
  }
  cluster.sync();
  const int nb = int(cluster.num_blocks());
#pragma unroll
  for (int i = 0; i < GdnRoundIn<RT>::kWarpRows; ++i) {
    const int r = warp + 4 * i;
    if (r >= RT) break;
    const float t = lane < nb ? *cluster.map_shared_rank(&spart[r], lane) : 0.f;
    const float inv = rsqrtf(warp_sum(t) / d.dv + eps);
    const float z = in.z[i];
    const float sz = d.sigmoid_output ? 1.f / (1.f + expf(-z)) : silu(z);
    if (r >= rows) continue;
    if (y.q8) {  // 8-bit rows (dv % 32 == 0, so jn == 32): the warp's 32 values, one group
      put_q8<false, true>(y, r, (h * d.dv + j0) >> 5, o[i] * inv * gate_w * sz);
    } else if (lane < jn) {
      const int j = j0 + lane;
      const size_t at = size_t(r) * vd + size_t(h) * d.dv + j;
      put<true>(y, at, at, o[i] * inv * gate_w * sz);
    }
  }
  cluster.sync();  // the other blocks have read spart
#endif
}

// k_gdn_round without clusters (every architecture; below sm_90 the only one): one CTA a head, of 128 threads for
// each of the cluster's gridDim.y blocks.  Threads [128 b, 128 b + 128) do what block y = b of a cluster does, with
// the same operations in the same order, so the bits are k_gdn_round's (and the four kernels'; cuda_op_test checks):
// the head's q and k conv, its normalisation, k . q and the gates, which every block of the cluster repeats, are made
// once by part 0 into shared memory; part b's gated-norm sum of squares lands in spart[b], and each warp adds the
// parts in lane order as the cluster's warps add map_shared_rank(&spart, lane).  dv <= kGdnRoundParts * kGdnJB.
constexpr int kGdnRoundParts = 4;
template <int DK, int CK, int RT>
__global__ void __launch_bounds__(128 * kGdnRoundParts)
    k_gdn_round_nocluster(const float* proj, int ld, const float* conv_w, float* win, size_t win_stride, float* S,
                          size_t s_stride, int next_sel, const float* A_log, const float* dt_bias, const float* gw,
                          float eps, GdnBufs bufs, const DevParams* P, int rows, Out y) {
  constexpr int NB = kGdnRoundParts, JW = NB * kGdnJB;
  __shared__ __align__(16) float sq[RT][DK], sk[RT][DK];
  __shared__ float sv[RT][JW], so[RT][JW], sbeta[RT], sg[RT], skq[RT];
  __shared__ float ssq[RT][4], ssk[RT][4], spart[NB][RT];
  const GdnDims d = bufs.d;
  const int ck = CK > 0 ? CK : d.ck;
  const int h = blockIdx.x, part = threadIdx.x >> 7, tid = threadIdx.x & 127, warp = tid >> 5, lane = tid & 31;
  const int nparts = int(blockDim.x) >> 7;
  const int kh = d.key_head(h), C = d.C(), kd = d.nk * DK, vd = d.nv * d.dv;
  const int j0 = part * kGdnJB, jn = min(kGdnJB, d.dv - j0);
  const bool first = part == 0;
  const bool lead = d.first_of_key(h) && first;  // writes the key head's q and k
  const bool save_replay = !P->stopped;
  const bool advance = next_sel >= 0 && !P->stopped;
  float* B = slot_base(bufs, P, kSlotCur);
  const float* w_cur = win + size_t(slot_of(P, kSlotCur)) * win_stride;
  float* w_next = advance ? win + size_t(slot_of(P, next_sel)) * win_stride : nullptr;

  const int p = tid & 3, jl = tid >> 2, j = j0 + jl;
  const bool live = jl < jn;
  float s[DK / 16][4];
  gdn_state_load<DK>(s, S + size_t(slot_of(P, kSlotCur)) * s_stride + (size_t(h) * d.dv + (live ? j : j0)) * DK, p);
  const int cq = kh * DK + tid, cx = kd + kh * DK + tid, cv = 2 * kd + h * d.dv + j0 + tid;
  const bool qk = first && tid < DK;
  GdnConvStream<CK> iq, ik, iv;
  if (qk) {
    iq.load_before(conv_w, w_cur, C, ck, cq);
    ik.load_before(conv_w, w_cur, C, ck, cx);
  }
  if (tid < jn) iv.load_before(conv_w, w_cur, C, ck, cv);
  const float gate_w = lane < jn ? gw[j0 + lane] : 0.f;
  const float a_log = A_log[h], dt_b = dt_bias[h];
  pdl_wait();  // the projection rows come from the kernel before
  pdl_trigger();
  GdnRoundIn<RT> in;  // every row's inputs at once, and all RT rows up to the recurrence, as k_gdn_round takes them
  in.load(proj, ld, rows, qk, cq, cx, tid < jn, cv, first ? tid : -1, C + vd + h, d.nv, warp, lane < jn,
          C + h * d.dv + j0 + lane);
  float qo[RT], ko[RT];
  GdnConvStream<CK> wq, wk, wv;  // the windows after the round's last row
  gdn_round_conv(iq, wq, in.q, qo, ck, rows, qk, sq, tid, lead && save_replay ? B + cq : nullptr, C);
  gdn_round_conv(ik, wk, in.k, ko, ck, rows, qk, sk, tid, lead && save_replay ? B + cx : nullptr, C);
  if (tid < jn) {
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const float vv = iv.step(in.v[r], ck);
      sv[r][j0 + tid] = vv;
      if (r + 1 == rows) wv = iv;
      if (r < rows && save_replay) {
        B[bufs.o_v() + size_t(r) * vd + h * d.dv + j0 + tid] = vv;
        B[size_t(r) * C + cv] = in.v[r];
      }
    }
  }
  if (first) {
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const float a = warp_sum(__fmul_rn(qo[r], qo[r])), b = warp_sum(__fmul_rn(ko[r], ko[r]));
      if (lane == 0) ssq[r][warp] = a, ssk[r][warp] = b;
    }
  }
  if (w_next) {
    if (qk && lead) {
      wq.store_window(w_next, C, ck, cq);
      wk.store_window(w_next, C, ck, cx);
    }
    if (tid < jn) wv.store_window(w_next, C, ck, cv);
  }
  if (first && tid < rows) {  // gates (k_gdn_prep)
    gdn_gates(in.b, in.a, a_log, dt_b, d.g_min, &sbeta[tid], &sg[tid]);
    if (save_replay) {
      B[bufs.o_beta() + size_t(tid) * d.nv + h] = sbeta[tid];
      B[bufs.o_g() + size_t(tid) * d.nv + h] = sg[tid];
    }
  }
  __syncthreads();
  if (qk)
    gdn_round_norm(qo, ko, ssq, ssk, sq, sk, tid, rows,
                   lead && save_replay ? B + bufs.o_kn() + size_t(kh) * DK + tid : nullptr, size_t(d.nk) * DK);
  __syncthreads();
  for (int r = int(threadIdx.x >> 5); r < rows; r += 4 * nparts) {
    const float a = gdn_kq<DK>(sk[r], sq[r], lane);
    if (lane == 0) skq[r] = a;
  }
  __syncthreads();
  for (int r = 0; r < rows; ++r) {  // the recurrence (k_gdn_recur_lanes)
    const float o = gdn_lanes_step<DK, true>(s, sk[r], sq[r], live ? sv[r][j] : 0.f, sbeta[r], sg[r], skq[r], p);
    if (live && p == 0) so[r][j] = o;
  }
  if (advance && live)
    gdn_state_store<DK>(s, S + size_t(slot_of(P, next_sel)) * s_stride + (size_t(h) * d.dv + j) * DK, p);
  __syncthreads();
  // gated norm (k_gdn_gated_norm): each part's sum of squares per row, then the parts' in block_sum's order
  float o[GdnRoundIn<RT>::kWarpRows];
#pragma unroll
  for (int i = 0; i < GdnRoundIn<RT>::kWarpRows; ++i) {
    const int r = warp + 4 * i;
    if (r >= RT) break;
    o[i] = r < rows && lane < jn ? so[r][j0 + lane] : 0.f;
    const float a = warp_sum(__fmul_rn(o[i], o[i]));
    if (lane == 0) spart[part][r] = a;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < GdnRoundIn<RT>::kWarpRows; ++i) {
    const int r = warp + 4 * i;
    if (r >= RT) break;
    const float t = lane < nparts ? spart[lane][r] : 0.f;
    const float inv = rsqrtf(warp_sum(t) / d.dv + eps);
    const float z = in.z[i];
    const float sz = d.sigmoid_output ? 1.f / (1.f + expf(-z)) : silu(z);
    if (r >= rows) continue;
    if (y.q8) {  // 8-bit rows (dv % 32 == 0, so jn == 32): the warp's 32 values, one group
      put_q8<false, true>(y, r, (h * d.dv + j0) >> 5, o[i] * inv * gate_w * sz);
    } else if (lane < jn) {
      const int jj = j0 + lane;
      const size_t at = size_t(r) * vd + size_t(h) * d.dv + jj;
      put<true>(y, at, at, o[i] * inv * gate_w * sz);
    }
  }
}

// ---- Mamba-2 (FLYX_GDN_RULE_SSM) fused decode rounds -----------------------------------------
// Tier A (k_ssm_round_recur, universal sm_80+): fuses causal conv (+ conv_b + SiLU), Mamba-2 gates
// (dt = softplus(b + dt_bias), g = -exp(A_log) * dt), and recurrence (gdn_lanes_step<DK, true, true> + D * v) into
// one PDL-overlapping kernel writing float32 out [rows, nv * dv] (followed by k_ssm_gated_norm).  All state rows,
// conv weights/biases/windows, gate parameters and skip weights preload into registers BEFORE pdl_wait() so DRAM
// state reads overlap behind w_in.
// Tier B (k_ssm_round, portable sm_90+ thread-block clusters of CS = nv / nk CTAs): additionally fuses grouped gated
// RMSNorm across the cluster's CS heads (spart exchanged via DSMEM in k_ssm_gated_norm's exact warp_sum lane order
// for 0-ULP parity when dv % 32 == 0 and CS * dv <= 512) and w_out Q8/split staging into 1 single kernel between
// w_in and w_out.  Both tiers support rows 1..16 (FLYX_MAX_ROWS), TreeRows, batched slices, and P->stopped.
constexpr int kSsmRoundRows = FLYX_MAX_ROWS, kSsmRoundFew = 4;
struct EmptyConv {};

template <int CK, int RT>
__device__ __forceinline__ void ssm_tree_conv_col(const GdnConvStream<CK>& st, float bias, const float* proj, int ld,
                                                  int ch, int rows, int ck, int col, float (&xbuf)[RT + GdnConvIn<CK>::kMaxCk - 1][128],
                                                  const unsigned char (&t_depth)[RT],
                                                  const unsigned char (&t_path)[RT][RT], float* dst_smem,
                                                  int smem_stride, float* B, int C, float* dst_replay,
                                                  size_t replay_stride, bool write_pre, bool write_post) {
  constexpr int kMaxCk = GdnConvIn<CK>::kMaxCk;
  if constexpr (CK > 0) {
#pragma unroll
    for (int t = 0; t < CK - 1; ++t) xbuf[t][col] = st.w[t];
  } else {
    for (int t = 0; t < ck - 1; ++t) xbuf[t][col] = st.w[t];
  }
  for (int r = 0; r < rows; ++r) {
    const float x = proj[size_t(r) * ld + ch];
    xbuf[ck - 1 + r][col] = x;
    if (write_pre) B[size_t(r) * C + ch] = x;
  }
  for (int r = 0; r < rows; ++r) {
    const int depth = t_depth[r];
    float acc = __fmul_rn(xbuf[ck - 1 + r][col], st.cw[CK > 0 ? CK - 1 : ck - 1]);
#pragma unroll
    for (int t = 0; t < kMaxCk - 1; ++t)
      if (t < ck - 1) {
        const int e = depth - (ck - 1) + t;
        acc = __fmaf_rn(xbuf[ck - 1 + (e >= 0 ? int(t_path[r][e]) : e)][col], st.cw[t], acc);
      }
    acc = __fadd_rn(acc, bias);
    const float y = silu(acc);
    dst_smem[r * smem_stride + col] = y;
    if (write_post) dst_replay[size_t(r) * replay_stride] = y;
  }
}

// Tier A: grid (nv, ceil(dv / kGdnJB)), block 128.  0-ULP bit-identical to gdn_conv + k_ssm_gates + k_gdn_recur_lanes.
template <int DK, int CK, int RT, bool TREE = false>
__global__ void __launch_bounds__(128)
    k_ssm_round_recur(const float* proj, int ld, const float* conv_w, float* win, size_t win_stride, float* S,
                      size_t s_stride, int next_sel, const float* A_log, const float* dt_bias, GdnBufs bufs,
                      const DevParams* P, float* out, int rows, const TreeRows* tree) {
  constexpr int kMaxCk = GdnConvIn<CK>::kMaxCk;
  __shared__ __align__(16) float sq[RT][DK], sk[RT][DK];
  __shared__ float sv[RT][kGdnJB], sbeta[RT], sg[RT], skq[RT];
  __shared__ float xbuf[TREE ? (RT + kMaxCk - 1) : 1][TREE ? 128 : 1];
  __shared__ unsigned char t_depth[TREE ? RT : 1], t_path[TREE ? RT : 1][TREE ? RT : 1];
  const GdnDims d = bufs.d;
  const int ck = CK > 0 ? CK : d.ck;
  const int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int kh = d.key_head(h), C = d.C(), kd = d.nk * DK, vd = d.nv * d.dv;
  const int j0 = blockIdx.y * kGdnJB, jn = min(kGdnJB, d.dv - j0);
  const bool lead = d.first_of_key(h) && blockIdx.y == 0;
  const bool save_replay = bufs.slot_stride > 0 && !P->stopped;
  const bool advance = !TREE && next_sel >= 0 && !P->stopped;
  float* B = slot_base(bufs, P, kSlotCur);
  const float* w_cur = win + size_t(slot_of(P, kSlotCur)) * win_stride;
  float* w_next = advance ? win + size_t(slot_of(P, next_sel)) * win_stride : nullptr;

  // Preload SSM state S, conv weights/biases/window, gate parameters and skip weight BEFORE pdl_wait().
  const int p = tid & 3, jl = tid >> 2, j = j0 + jl;
  const bool live = jl < jn;
  const float* s_in = S + size_t(slot_of(P, kSlotCur)) * s_stride + (size_t(h) * d.dv + (live ? j : j0)) * DK;
  float s[DK / 16][4];
  gdn_state_load<DK>(s, s_in, p);
  const int cv = h * d.dv + j0 + tid;
  const int cx = vd + kh * DK + tid;
  const int cq = vd + kd + kh * DK + tid;
  GdnConvStream<CK> ik, iq, iv;
  float cb_k = 0.f, cb_q = 0.f, cb_v = 0.f;
  if (tid < DK) {
    ik.load_before(conv_w, w_cur, C, ck, cx);
    iq.load_before(conv_w, w_cur, C, ck, cq);
    if (bufs.conv_b) cb_k = bufs.conv_b[cx], cb_q = bufs.conv_b[cq];
  }
  if (tid < jn) {
    iv.load_before(conv_w, w_cur, C, ck, cv);
    if (bufs.conv_b) cb_v = bufs.conv_b[cv];
  }
  const float a_log = A_log[h], dt_b = dt_bias[h];
  const float skip_w = bufs.D ? bufs.D[h] : 0.f;
  pdl_wait();
  pdl_trigger();

  if constexpr (TREE) {
    for (int i = tid; i < RT * RT; i += 128) t_path[i / RT][i % RT] = tree->path[i / RT][i % RT];
    if (tid < RT) t_depth[tid] = static_cast<unsigned char>(tree->depth[tid]);
    __syncthreads();
    if (tid < DK) {
      ssm_tree_conv_col<CK, RT>(ik, cb_k, proj, ld, cx, rows, ck, tid, xbuf, t_depth, t_path, &sk[0][0], DK, B, C,
                                B + bufs.o_kn() + size_t(kh) * DK + tid, kd, lead && save_replay, lead && save_replay);
      ssm_tree_conv_col<CK, RT>(iq, cb_q, proj, ld, cq, rows, ck, tid, xbuf, t_depth, t_path, &sq[0][0], DK, B, C,
                                nullptr, 0, lead && save_replay, false);
    }
    if (tid < jn) {
      ssm_tree_conv_col<CK, RT>(iv, cb_v, proj, ld, cv, rows, ck, tid, xbuf, t_depth, t_path, &sv[0][0], kGdnJB, B, C,
                                B + bufs.o_v() + cv, vd, save_replay, save_replay);
    }
  } else {
    for (int r = 0; r < rows; ++r) {
      const float* pr = proj + size_t(r) * ld;
      if (tid < DK) {
        const float xk = pr[cx], xq = pr[cq];
        const float kv = ik.template step<false, true>(xk, ck, cb_k);
        const float qv = iq.template step<false, true>(xq, ck, cb_q);
        sk[r][tid] = kv;
        sq[r][tid] = qv;
        if (lead && save_replay) {
          B[size_t(r) * C + cx] = xk;
          B[size_t(r) * C + cq] = xq;
          B[bufs.o_kn() + (size_t(r) * d.nk + kh) * DK + tid] = kv;
        }
      }
      if (tid < jn) {
        const float xv = pr[cv];
        const float vv = iv.template step<false, true>(xv, ck, cb_v);
        sv[r][tid] = vv;
        if (save_replay) {
          B[size_t(r) * C + cv] = xv;
          B[bufs.o_v() + size_t(r) * vd + cv] = vv;
        }
      }
    }
    if (w_next) {
      if (tid < DK && lead) {
        ik.store_window(w_next, C, ck, cx);
        iq.store_window(w_next, C, ck, cq);
      }
      if (tid < jn) iv.store_window(w_next, C, ck, cv);
    }
  }
  if (tid < rows) {
    const float dt = softplus(proj[size_t(tid) * ld + C + vd + h] + dt_b);
    const float gv = __fmul_rn(-__expf(a_log), dt);
    sbeta[tid] = dt;
    sg[tid] = gv;
    if (blockIdx.y == 0 && save_replay) {
      B[bufs.o_beta() + size_t(tid) * d.nv + h] = dt;
      B[bufs.o_g() + size_t(tid) * d.nv + h] = gv;
    }
  }
  __syncthreads();
  for (int r = warp; r < rows; r += 4) {
    const float a = gdn_kq<DK>(sk[r], sq[r], lane);
    if (lane == 0) skq[r] = a;
  }
  __syncthreads();
  for (int r = 0; r < rows; ++r) {
    if constexpr (TREE) {
      const int depth = t_depth[r];
      if (r > 0 && (depth == 0 || t_path[r][depth - 1] != r - 1)) {
        gdn_state_load<DK>(s, s_in, p);
        for (int e = 0; e < depth; ++e) {
          const int a = t_path[r][e];
          gdn_lanes_step<DK, false, true>(s, sk[a], nullptr, live ? sv[a][jl] : 0.f, sbeta[a], sg[a], 0.f, p);
        }
      }
    }
    const float vj = live ? sv[r][jl] : 0.f;
    float o = gdn_lanes_step<DK, true, true>(s, sk[r], sq[r], vj, sbeta[r], sg[r], skq[r], p);
    o = __fmaf_rn(skip_w, vj, o);
    if (live && p == 0) out[(size_t(r) * d.nv + h) * d.dv + j] = o;
  }
  if (advance && live)
    gdn_state_store<DK>(s, S + size_t(slot_of(P, next_sel)) * s_stride + (size_t(h) * d.dv + j) * DK, p);
}

// Tier B: grid (CS, nk) in clusters of (CS, 1, 1) (1 CTA per head, 1 cluster per group; CS = nv / nk in 1..8),
// block 128 * (dv / 32) threads (dv in {32, 64, 96, 128}, CS * dv <= 512).  0-ULP bit-identical to unfused
// gdn_conv + k_ssm_gates + k_gdn_recur_lanes + k_ssm_gated_norm (including put_q8 / split / also).
template <int DK, int CK, int RT, int MAX_PARTS, bool TREE = false>
__global__ void __launch_bounds__(128 * MAX_PARTS)
    k_ssm_round(const float* proj, int ld, const float* conv_w, float* win, size_t win_stride, float* S,
                size_t s_stride, int next_sel, const float* A_log, const float* dt_bias, const float* gw, float eps,
                GdnBufs bufs, const DevParams* P, int rows, Out y, const TreeRows* tree) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  __trap();  // clusters are sm_90's: below it gdn_round_fits() returns false and callers run k_ssm_round_recur
#else
  constexpr int kMaxCk = GdnConvIn<CK>::kMaxCk;
  constexpr int kMaxDv = MAX_PARTS * kGdnJB;
  __shared__ __align__(16) float sq[RT][DK], sk[RT][DK];
  __shared__ float sv[RT][kMaxDv], so[RT][kMaxDv], sbeta[RT], sg[RT], skq[RT];
  __shared__ float spart[RT][MAX_PARTS];
  __shared__ float xbuf[TREE ? (RT + kMaxCk - 1) : 1][TREE ? 128 : 1];
  __shared__ unsigned char t_depth[TREE ? RT : 1], t_path[TREE ? RT : 1][TREE ? RT : 1];
  namespace cg = cooperative_groups;
  cg::cluster_group cluster = cg::this_cluster();
  const GdnDims d = bufs.d;
  const int ck = CK > 0 ? CK : d.ck;
  const int W = MAX_PARTS <= 2 ? MAX_PARTS : (d.dv >> 5);  // dv / 32 (1, 2, 3, or 4)
  const int DV = W * kGdnJB;                               // == d.dv
  const int hv = blockIdx.x, kh = blockIdx.y, cs = gridDim.x;
  const int h = kh * cs + hv;
  const int part = threadIdx.x >> 7, tid = threadIdx.x & 127, warp = tid >> 5, lane = tid & 31;
  const int C = d.C(), kd = d.nk * DK, vd = d.nv * DV;
  const int j0 = part * kGdnJB;
  const int p = tid & 3, jl = tid >> 2, j = j0 + jl;
  const bool save_replay = bufs.slot_stride > 0 && !P->stopped;
  const bool advance = !TREE && next_sel >= 0 && !P->stopped;
  float* B = slot_base(bufs, P, kSlotCur);
  const float* w_cur = win + size_t(slot_of(P, kSlotCur)) * win_stride;
  float* w_next = advance ? win + size_t(slot_of(P, next_sel)) * win_stride : nullptr;

  // Preload SSM state S, conv weights/biases/window, norm weights, gate parameters and skip weight BEFORE pdl_wait().
  const float* s_in = S + size_t(slot_of(P, kSlotCur)) * s_stride + (size_t(h) * DV + j) * DK;
  float s[DK / 16][4];
  gdn_state_load<DK>(s, s_in, p);
  const int cv = h * DV + j0 + tid;
  const int cx = vd + kh * DK + tid;
  const int cq = vd + kd + kh * DK + tid;
  const bool do_v = tid < kGdnJB;
  GdnConvStream<CK> iv;
  float cb_v = 0.f;
  if (do_v) {
    iv.load_before(conv_w, w_cur, C, ck, cv);
    if (bufs.conv_b) cb_v = bufs.conv_b[cv];
  }
  // When MAX_PARTS >= 2, part 0 convolves k and part 1 convolves q using a single GdnConvStream (saves 8 regs/thread).
  const bool is_k = (part == 0) && (tid < DK);
  const bool is_q = (MAX_PARTS == 1 ? part == 0 : part == 1) && (tid < DK);
  GdnConvStream<CK> ik;
  std::conditional_t<MAX_PARTS == 1, GdnConvStream<CK>, EmptyConv> iq_only;
  float cb_k = 0.f, cb_q = 0.f;
  if constexpr (MAX_PARTS == 1) {
    if (is_k) {
      ik.load_before(conv_w, w_cur, C, ck, cx);
      iq_only.load_before(conv_w, w_cur, C, ck, cq);
      if (bufs.conv_b) cb_k = bufs.conv_b[cx], cb_q = bufs.conv_b[cq];
    }
  } else {
    if (is_k || is_q) {
      const int ch = is_k ? cx : cq;
      ik.load_before(conv_w, w_cur, C, ck, ch);
      if (bufs.conv_b) cb_k = bufs.conv_b[ch];
    }
  }
  const float gate_w = gw[size_t(h) * DV + j0 + lane];
  const float a_log = A_log[h], dt_b = dt_bias[h];
  const float skip_w = bufs.D ? bufs.D[h] : 0.f;
  pdl_wait();
  pdl_trigger();
  const float gate_z = warp < rows ? proj[size_t(warp) * ld + C + size_t(h) * DV + j0 + lane] : 0.f;

  if constexpr (TREE) {
    for (int i = threadIdx.x; i < RT * RT; i += blockDim.x) t_path[i / RT][i % RT] = tree->path[i / RT][i % RT];
    if (threadIdx.x < RT) t_depth[threadIdx.x] = static_cast<unsigned char>(tree->depth[threadIdx.x]);
    __syncthreads();
    if constexpr (MAX_PARTS == 1) {
      if (is_k) {
        ssm_tree_conv_col<CK, RT>(ik, cb_k, proj, ld, cx, rows, ck, tid, xbuf, t_depth, t_path, &sk[0][0], DK, B, C,
                                  B + bufs.o_kn() + size_t(kh) * DK + tid, kd, hv == 0 && save_replay,
                                  hv == 0 && save_replay);
        ssm_tree_conv_col<CK, RT>(iq_only, cb_q, proj, ld, cq, rows, ck, tid, xbuf, t_depth, t_path, &sq[0][0], DK,
                                  B, C, nullptr, 0, hv == 0 && save_replay, false);
      }
      if (do_v) {
        ssm_tree_conv_col<CK, RT>(iv, cb_v, proj, ld, cv, rows, ck, tid, xbuf, t_depth, t_path, &sv[0][0], kMaxDv, B,
                                  C, B + bufs.o_v() + cv, vd, save_replay, save_replay);
      }
    } else {
      if (is_k) {
        ssm_tree_conv_col<CK, RT>(ik, cb_k, proj, ld, cx, rows, ck, tid, xbuf, t_depth, t_path, &sk[0][0], DK, B, C,
                                  B + bufs.o_kn() + size_t(kh) * DK + tid, kd, hv == 0 && save_replay,
                                  hv == 0 && save_replay);
      }
      __syncthreads();
      if (is_q) {
        ssm_tree_conv_col<CK, RT>(ik, cb_k, proj, ld, cq, rows, ck, tid, xbuf, t_depth, t_path, &sq[0][0], DK, B, C,
                                  nullptr, 0, hv == 0 && save_replay, false);
      }
      __syncthreads();
      if (do_v) {
        ssm_tree_conv_col<CK, RT>(iv, cb_v, proj, ld, cv, rows, ck, j0 + tid, xbuf, t_depth, t_path, &sv[0][0],
                                  kMaxDv, B, C, B + bufs.o_v() + cv, vd, save_replay, save_replay);
      }
    }
  } else {
    for (int r = 0; r < rows; ++r) {
      const float* pr = proj + size_t(r) * ld;
      if constexpr (MAX_PARTS == 1) {
        if (is_k) {
          const float xk = pr[cx], xq = pr[cq];
          const float kv = ik.template step<false, true>(xk, ck, cb_k);
          const float qv = iq_only.template step<false, true>(xq, ck, cb_q);
          sk[r][tid] = kv;
          sq[r][tid] = qv;
          if (hv == 0 && save_replay) {
            B[size_t(r) * C + cx] = xk;
            B[size_t(r) * C + cq] = xq;
            B[bufs.o_kn() + (size_t(r) * d.nk + kh) * DK + tid] = kv;
          }
        }
      } else {
        if (is_k) {
          const float xk = pr[cx];
          const float kv = ik.template step<false, true>(xk, ck, cb_k);
          sk[r][tid] = kv;
          if (hv == 0 && save_replay) {
            B[size_t(r) * C + cx] = xk;
            B[bufs.o_kn() + (size_t(r) * d.nk + kh) * DK + tid] = kv;
          }
        } else if (is_q) {
          const float xq = pr[cq];
          const float qv = ik.template step<false, true>(xq, ck, cb_k);
          sq[r][tid] = qv;
          if (hv == 0 && save_replay) B[size_t(r) * C + cq] = xq;
        }
      }
      if (do_v) {
        const float xv = pr[cv];
        const float vv = iv.template step<false, true>(xv, ck, cb_v);
        sv[r][j0 + tid] = vv;
        if (save_replay) {
          B[size_t(r) * C + cv] = xv;
          B[bufs.o_v() + size_t(r) * vd + cv] = vv;
        }
      }
    }
    if (w_next) {
      if constexpr (MAX_PARTS == 1) {
        if (is_k && hv == 0) {
          ik.store_window(w_next, C, ck, cx);
          iq_only.store_window(w_next, C, ck, cq);
        }
      } else {
        if (hv == 0 && (is_k || is_q)) ik.store_window(w_next, C, ck, is_k ? cx : cq);
      }
      if (do_v) iv.store_window(w_next, C, ck, cv);
    }
  }
  if (part == 0 && tid < rows) {
    const float dt = softplus(proj[size_t(tid) * ld + C + vd + h] + dt_b);
    const float gv = __fmul_rn(-__expf(a_log), dt);
    sbeta[tid] = dt;
    sg[tid] = gv;
    if (save_replay) {
      B[bufs.o_beta() + size_t(tid) * d.nv + h] = dt;
      B[bufs.o_g() + size_t(tid) * d.nv + h] = gv;
    }
  }
  __syncthreads();
  for (int r = int(threadIdx.x >> 5); r < rows; r += 4 * W) {
    const float a = gdn_kq<DK>(sk[r], sq[r], lane);
    if (lane == 0) skq[r] = a;
  }
  __syncthreads();
  for (int r = 0; r < rows; ++r) {
    if constexpr (TREE) {
      const int depth = t_depth[r];
      if (r > 0 && (depth == 0 || t_path[r][depth - 1] != r - 1)) {
        gdn_state_load<DK>(s, s_in, p);
        for (int e = 0; e < depth; ++e) {
          const int a = t_path[r][e];
          gdn_lanes_step<DK, false, true>(s, sk[a], nullptr, sv[a][j], sbeta[a], sg[a], 0.f, p);
        }
      }
    }
    const float vj = sv[r][j];
    float o = gdn_lanes_step<DK, true, true>(s, sk[r], sq[r], vj, sbeta[r], sg[r], skq[r], p);
    o = __fmaf_rn(skip_w, vj, o);
    if (p == 0) so[r][j] = o;
  }
  if (advance)
    gdn_state_store<DK>(s, S + size_t(slot_of(P, next_sel)) * s_stride + (size_t(h) * DV + j) * DK, p);
  __syncthreads();

  // Grouped gated RMSNorm across the cluster's CS heads: each 32-channel chunk (part of CTA hv) computes the exact
  // warp sum of squares that warp (hv * W + part) computes in k_ssm_gated_norm (glen = CS * DV <= 512), then every
  // warp gathers all CS * W chunk sums across DSMEM in identical lane order for 0-ULP parity.
  constexpr int kNormRows = (RT + 3) / 4;
  float tv[kNormRows];
#pragma unroll
  for (int ri = 0; ri < kNormRows; ++ri) {
    const int r = warp + 4 * ri;
    if (r < rows) {
      const float z = ri == 0 ? gate_z : proj[size_t(r) * ld + C + size_t(h) * DV + j0 + lane];
      const float t = __fmul_rn(so[r][j0 + lane], silu(z));
      tv[ri] = t;
      const float ws = warp_sum(__fmaf_rn(t, t, 0.f));
      if (lane == 0) spart[r][part] = ws;
    }
  }
  cluster.sync();
  const int nchunks = cs * W;
  const int glen = cs * DV;
#pragma unroll
  for (int ri = 0; ri < kNormRows; ++ri) {
    const int r = warp + 4 * ri;
    if (r < rows) {
      float chunk_s = 0.f;
      if (lane < nchunks) {
        const unsigned src_rank = static_cast<unsigned>(lane / W);
        const int src_part = lane % W;
        chunk_s = *cluster.map_shared_rank(&spart[r][src_part], src_rank);
      }
      const float inv = rsqrtf(warp_sum(chunk_s) / glen + eps);
      const float val = tv[ri] * inv * gate_w;
      if (y.q8) {
        put_q8<false, true>(y, r, (h * DV + j0) >> 5, val);
      } else {
        const size_t at = size_t(r) * vd + size_t(h) * DV + j0 + lane;
        put<true>(y, at, at, val);
      }
    }
  }
  cluster.sync();  // keep spart alive until all peer CTAs finish reading it
#endif
}


// ---- a gated delta product's round ----

// The rows of k_gdp_round in shared memory, as gdn_lanes_row reads a stage's (GdnStage, v's rows the head's DV).
template <int DK, int DV, int U, int RT>
struct GdpRows {
  float k[RT * U][DK], q[RT][DK], v[RT * U][DV], beta[RT * U], g[RT], kq[RT];
};

// A round of up to RT rows of one gated delta product: k_gdn_conv, k_gdn_prep, k_gdn_recur_lanes and k_gdp_gated_norm
// in one kernel, every value from the same operations in the same order as there (the same bits; cuda_op_test checks).
// grid nv, a head a block of 128 threads for every 32 of its values (PARTS).  A thread takes the head's channels
// tid, tid + T, ... of its q, then its U keys, then its U rows of values, so a warp holds 32 consecutive values of a
// vector (k_gdn_prep's warp sums).  Every block convolves its key head's q and keys; the key head's first value head
// writes them to the replay buffers.  next_sel >= 0 (plain decoding, one row): the advanced window and state go to
// that slot, unless P->stopped.
template <int DK, int PARTS, int U, int CK, int RT>
__global__ void __launch_bounds__(128 * PARTS)
    k_gdp_round(const float* proj, int ld, const float* conv_w, float* win, size_t win_stride, float* S,
                size_t s_stride, int next_sel, const float* A_log, const float* dt_bias, const float* gw, float eps,
                GdnBufs bufs, const DevParams* P, int rows, Out y) {
  constexpr int T = 128 * PARTS, DV = 32 * PARTS, KEYS = (1 + U) * DK, SLOTS = (KEYS + U * DV + T - 1) / T;
  static_assert(DK % 32 == 0 && DK <= 128 && RT <= 4);
  __shared__ __align__(16) GdpRows<DK, DV, U, RT> sm;
  __shared__ float so[RT][DV], sums[RT][1 + U][4], spart[RT][4];
  const GdnDims d = bufs.d;
  const int ck = CK > 0 ? CK : d.ck, h = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int part = tid >> 7, p = tid & 3, j = 32 * part + ((tid & 127) >> 2);  // the lane group's state row
  const int kh = d.key_head(h), C = d.C(), kd = d.nk * DK, vd = d.nv * d.dv;
  const bool live = j < d.dv, lead = d.first_of_key(h);

  // What no kernel of the round writes, while the projection before ends: the state rows, the convolution's weights and
  // window, the gates' and the norm's parameters.
  const bool save = !P->stopped;  // a round that will be a no-op must not clobber a prior round's replay slot
  const bool advance = next_sel >= 0 && save;
  float* B = slot_base(bufs, P, kSlotCur);
  const float* w_cur = win + size_t(slot_of(P, kSlotCur)) * win_stride;
  float s[DK / 16][4];
  gdn_state_load<DK>(s, S + size_t(slot_of(P, kSlotCur)) * s_stride + (size_t(h) * d.dv + (live ? j : 0)) * DK, p);
  // Slot n's channel: vector `vec` of the head's q and keys at i, or update vec - 1 - U's value i; c its column.
  struct Channel {
    int c, vec, i;
    bool in;
  };
  auto channel = [&](int n) {
    const int e = tid + n * T;
    Channel ch;
    if (e < KEYS) {
      ch.vec = e / DK, ch.i = e % DK, ch.in = true;
      ch.c = ch.vec * kd + kh * DK + ch.i;
    } else {
      const int u = (e - KEYS) / DV;
      ch.vec = 1 + U + u, ch.i = (e - KEYS) % DV, ch.in = u < U && ch.i < d.dv;
      ch.c = (1 + U) * kd + u * vd + h * d.dv + ch.i;
    }
    return ch;
  };
  GdnConvStream<CK> conv[SLOTS];
#pragma unroll
  for (int n = 0; n < SLOTS; ++n) {
    const Channel ch = channel(n);
    if (ch.in) conv[n].load_before(conv_w, w_cur, C, ck, ch.c);
  }
  const int gr = warp & 3, gj = 32 * part + lane;  // the gated norm's: a part's warp w takes row w
  const bool g_in = gj < d.dv;
  const float w_j = g_in ? gw[(d.norm_per_head ? h * d.dv : 0) + gj] : 0.f;
  const float a_log = A_log[h], dt_b = dt_bias[h];
  pdl_wait();  // the projection's rows
  pdl_trigger();

  float x[SLOTS][RT], z = 0.f;
#pragma unroll
  for (int n = 0; n < SLOTS; ++n) {
    const Channel ch = channel(n);
#pragma unroll
    for (int r = 0; r < RT; ++r)
      if (ch.in && r < rows) x[n][r] = proj[size_t(r) * ld + ch.c];
  }
  if (g_in && gr < rows) z = proj[size_t(gr) * ld + C + h * d.dv + gj];
  {  // the gates (k_gdn_prep): a thread a beta, a thread a g
    const float* gates = proj + C + vd;
    const int r = tid - RT * U;
    if (tid < rows * U) {
      const float beta = sigm(gates[size_t(tid / U) * ld + (tid % U) * d.nv + h]);
      sm.beta[tid] = beta;
      if (save) B[bufs.o_beta() + size_t(tid) * d.nv + h] = beta;
    } else if (r >= 0 && r < rows) {
      float beta, g;
      gdn_gates(0.f, gates[size_t(r) * ld + U * d.nv + h], a_log, dt_b, d.g_min, &beta, &g);
      sm.g[r] = g;
      if (save) B[bufs.o_g() + size_t(r) * d.nv + h] = g;
    }
  }
  // the convolution (k_gdn_conv); q's and the keys' warp sums of squares (k_gdn_prep)
#pragma unroll
  for (int n = 0; n < SLOTS; ++n) {
    const Channel ch = channel(n);
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      if (r >= rows) break;
      const float raw = x[n][r];
      const float v = ch.in ? conv[n].step(raw, ck) : 0.f;
      x[n][r] = v;
      if (ch.in && save && (ch.vec > U || lead)) B[size_t(r) * C + ch.c] = raw;
      if (tid + n * T < KEYS) {
        const float a = warp_sum(__fmul_rn(v, v));
        if (lane == 0) sums[r][ch.vec][ch.i >> 5] = a;
      } else if (ch.in) {
        sm.v[r * U + ch.vec - 1 - U][ch.i] = v;
        if (save) B[bufs.o_v() + size_t(r * U + ch.vec - 1 - U) * vd + h * d.dv + ch.i] = v;
      }
    }
    if (advance && ch.in && (ch.vec > U || lead))
      conv[n].store_window(win + size_t(slot_of(P, next_sel)) * win_stride, C, ck, ch.c);
  }
  __syncthreads();
  const float inv_sq_dk = __frsqrt_rn(float(DK));
#pragma unroll
  for (int n = 0; n < SLOTS; ++n) {
    const Channel ch = channel(n);
    if (ch.vec > U) continue;
    for (int r = 0; r < rows; ++r) {
      float t[4];
#pragma unroll
      for (int w = 0; w < 4; ++w) t[w] = w < DK / 32 ? sums[r][ch.vec][w] : 0.f;
      const float inv = rsqrtf(block4_sum(t) + 1e-6f);
      if (ch.vec == 0) {
        sm.q[r][ch.i] = x[n][r] * inv * inv_sq_dk;
      } else {
        const int sr = r * U + ch.vec - 1;
        const float kn = x[n][r] * inv;
        sm.k[sr][ch.i] = kn;
        if (lead && save) B[bufs.o_kn() + (size_t(sr) * d.nk + kh) * DK + ch.i] = kn;
      }
    }
  }
  __syncthreads();
  for (int r = warp; r < rows; r += T / 32) {
    const float a = gdn_kq<DK>(sm.k[r * U + U - 1], sm.q[r], lane);
    if (lane == 0) sm.kq[r] = a;
  }
  __syncthreads();
  for (int r = 0; r < rows; ++r) {  // the recurrence (k_gdn_recur_lanes)
    const float o = gdn_lanes_row<DK, U, true, false>(s, sm, r, j, p);
    if (live && p == 0) so[r][j] = o;
  }
  if (advance && live)
    gdn_state_store<DK>(s, S + size_t(slot_of(P, next_sel)) * s_stride + (size_t(h) * d.dv + j) * DK, p);
  __syncthreads();
  // the gated norm (k_gdp_gated_norm): a warp 32 values of a row
  const float az = d.sigmoid_output ? 1.f / (1.f + expf(-z)) : silu(z);
  float xn = 0.f;
  if (gr < rows) {
    const float o = g_in ? so[gr][gj] : 0.f;
    xn = d.gate_first ? __fmul_rn(o, az) : o;
    const float a = warp_sum(__fmul_rn(xn, xn));
    if (lane == 0) spart[gr][part] = a;
  }
  __syncthreads();
  if (gr >= rows) return;
  float t[4];
#pragma unroll
  for (int w = 0; w < 4; ++w) t[w] = w < PARTS ? spart[gr][w] : 0.f;
  const float inv = rsqrtf(block4_sum(t) / d.dv + eps);
  float v = __fmul_rn(__fmul_rn(xn, inv), w_j);
  if (!d.gate_first) v = __fmul_rn(v, az);
  if (y.q8) {
    put_q8<false, true>(y, gr, (h * d.dv + gj) >> 5, v);
  } else if (g_in) {
    const size_t at = size_t(gr) * vd + size_t(h) * d.dv + gj;
    put<true>(y, at, at, v);
  }
}

}  // namespace

void gdn_conv(const float* mixed, int ld_mixed, const float* conv_w, float* win, size_t win_stride, int win_sel,
              int win_out_sel, int skip, GdnBufs bufs, int bufs_sel, const DevParams* P, int rows, cudaStream_t st,
              int snap_sel, int snap_row, const TreeRows* tree) {
  if (rows <= 0) return;
  if (snap_row < 0 || snap_row > rows) snap_sel = -1;
  if (tree) {
    if (rows > kConvRows || win_out_sel >= 0 || snap_sel >= 0)
      throw std::runtime_error("gdn_conv: a tree is a round's rows, its window folded at the commit");
    const auto kernel = bufs.d.ssm ? (bufs.d.ck == 4 ? k_gdn_conv_tree<4, true> : k_gdn_conv_tree<0, true>)
                                   : (bufs.d.ck == 4 ? k_gdn_conv_tree<4> : k_gdn_conv_tree<0>);
    kernel<<<ceil_div(bufs.d.C(), 256), 256, 0, st>>>(mixed, ld_mixed, conv_w, win, win_stride, win_sel, bufs, bufs_sel,
                                                      P, rows, tree);
    return;
  }
  const dim3 grid(ceil_div(bufs.d.C(), 256), ceil_div(rows, kConvRows));
  const auto kernel = bufs.d.ssm ? (bufs.d.ck == 4 ? k_gdn_conv<4, float, true> : k_gdn_conv<0, float, true>)
                                 : (bufs.d.ck == 4 ? k_gdn_conv<4> : k_gdn_conv<0>);
  kernel<<<grid, 256, 0, st>>>(mixed, ld_mixed, conv_w, win, win_stride, win_sel, win_out_sel, skip, bufs, bufs_sel, P,
                               rows, snap_sel, snap_row);
}

namespace {
// The cluster kernel on sm_90 and later unless option gdn_round_cluster=0; k_gdn_round_nocluster otherwise (the
// same bits), for heads of up to kGdnRoundParts * kGdnJB values.
bool gdn_round_clustered(const KernelOptions& opt) { return opt.gdn_round_cluster && sm90_or_newer(); }

// The gated delta products k_gdp_round is compiled for: three updates a row, keys of 128, heads of 33 to 64 values, a
// conv of 4 taps (NemoChonk's); the gate before or after the norm, a norm weight a head or one; rounds of up to
// kGdpRows rows (an instance for one row, one for the rest).  The others' rounds take the separate kernels.
constexpr int kGdpUpdates = 3, kGdpDK = 128, kGdpParts = 2, kGdpCK = 4, kGdpRows = 4;
bool gdp_round_takes(const GdnDims& d) {
  return d.updates == kGdpUpdates && d.dk == kGdpDK && ceil_div(d.dv, 32) == kGdpParts && d.ck == kGdpCK;
}

bool gdn_round_supported(const KernelOptions& opt, const GdnDims& d, int rows, const float* S, size_t s_stride) {
  const bool aligned = reinterpret_cast<uintptr_t>(S) % 16 == 0 && s_stride % 4 == 0;
  const int max_rows = std::min(kGdnRoundRows, gdn_round_max_rows(opt.tuning, d.nv));
  const int max_dv = (gdn_round_clustered(opt) ? 8 : kGdnRoundParts) * kGdnJB;
  const bool on = opt.gdn_round && !d.ssm && aligned && rows >= 1 && d.nk > 0 && d.nv % d.nk == 0;
  if (d.updates > 1) return on && rows <= kGdpRows && gdp_round_takes(d);  // more: the separate kernels' warps
  return on && rows <= max_rows &&
         (d.dk == 16 || d.dk == 32 || d.dk == 64 || d.dk == 128) && d.dv <= max_dv && d.ck >= 1 && d.ck <= 8 &&
         !d.gate_first && !d.norm_per_head;
}

bool ssm_round_cluster_supported(const KernelOptions& opt, const GdnDims& d, int rows, const float* S,
                                 size_t s_stride) {
  const bool aligned = reinterpret_cast<uintptr_t>(S) % 16 == 0 && s_stride % 4 == 0;
  if (!opt.gdn_round || !gdn_round_clustered(opt) || !d.ssm || !ssm_takes(d) || !aligned) return false;
  if (rows < 1 || rows > kSsmRoundRows) return false;
  const int cs = d.nv / d.nk;
  const int glen = cs * d.dv;
  return cs >= 1 && cs <= 8 && d.dv >= 32 && d.dv <= 128 && d.dv % 32 == 0 && glen <= kSsmNormThreads;
}

template <int DK, int CK, int RT, int MAX_PARTS, bool TREE, class... Args>
void launch_ssm_round(const GdnDims& d, cudaStream_t st, Args... args) {
  const int cs = d.nv / d.nk;
  const int parts = d.dv >> 5;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(cs, d.nk);
  cfg.blockDim = dim3(128 * parts);
  cfg.stream = st;
  cudaLaunchAttribute at[2]{};
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = unsigned(cs);
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;
  const auto err = cudaLaunchKernelEx(&cfg, k_ssm_round<DK, CK, RT, MAX_PARTS, TREE>, args...);
  if (err != cudaSuccess) throw std::runtime_error(std::string("k_ssm_round: ") + cudaGetErrorString(err));
}

template <int DK, int MAX_PARTS, class... Args>
void launch_ssm_round_shape(const GdnDims& d, int rows, bool is_tree, cudaStream_t st, Args... args) {
  if (is_tree) {
    if (d.ck == 4) launch_ssm_round<DK, 4, kSsmRoundRows, MAX_PARTS, true>(d, st, args...);
    else launch_ssm_round<DK, 0, kSsmRoundRows, MAX_PARTS, true>(d, st, args...);
  } else if (rows <= kSsmRoundFew) {
    if (d.ck == 4) launch_ssm_round<DK, 4, kSsmRoundFew, MAX_PARTS, false>(d, st, args...);
    else launch_ssm_round<DK, 0, kSsmRoundFew, MAX_PARTS, false>(d, st, args...);
  } else {
    if (d.ck == 4) launch_ssm_round<DK, 4, kSsmRoundRows, MAX_PARTS, false>(d, st, args...);
    else launch_ssm_round<DK, 0, kSsmRoundRows, MAX_PARTS, false>(d, st, args...);
  }
}

template <int DK, int CK, int RT, bool TREE, class... Args>
void launch_ssm_round_recur(const GdnDims& d, const Launch& L, Args... args) {
  KernelOptions o = opts(L);
  o.pdl = true;  // overlap SSM state, conv window and weights behind w_in on sm_90 and later
  Launch l = L;
  l.opt = &o;
  launch_dependent(k_ssm_round_recur<DK, CK, RT, TREE>, dim3(d.nv, ceil_div(d.dv, kGdnJB)), dim3(128), l, args...);
}
}  // namespace

// grid (nv, ceil(dv / kGdnJB)), one head per cluster.  Launched as a
// programmatic dependent of the input projection: its state rows load while
// that GEMM finishes (+1% plain decode).
template <int DK, int CK, int RT, class... Args>
void launch_gdn_round(const GdnDims& d, cudaStream_t st, Args... args) {
  const int ny = ceil_div(d.dv, kGdnJB);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(d.nv, ny);
  cfg.blockDim = dim3(128);
  cfg.stream = st;
  cudaLaunchAttribute at[2]{};
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1;
  at[0].val.clusterDim.y = ny;
  at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;
  cudaLaunchKernelEx(&cfg, k_gdn_round<DK, CK, RT>, args...);
}

// One CTA a head of 128 threads for every kGdnJB values, a programmatic dependent where the GPU has them.
template <int DK, int CK, int RT, class... Args>
void launch_gdn_round_nocluster(const GdnDims& d, const Launch& L, Args... args) {
  KernelOptions o = opts(L);
  o.pdl = true;  // as the cluster launch: the state rows load while the input projection finishes (sm_90 and later)
  Launch l = L;
  l.opt = &o;
  launch_dependent(k_gdn_round_nocluster<DK, CK, RT>, dim3(d.nv), dim3(128 * ceil_div(d.dv, kGdnJB)), l, args...);
}

template <int DK, int RT, class... Args>
void launch_gdn_round_ck(const GdnDims& d, const Launch& L, Args... args) {
  if (gdn_round_clustered(opts(L))) {
    if (d.ck == 4) launch_gdn_round<DK, 4, RT>(d, L.st, args...);
    else launch_gdn_round<DK, 0, RT>(d, L.st, args...);
  } else {
    if (d.ck == 4) launch_gdn_round_nocluster<DK, 4, RT>(d, L, args...);
    else launch_gdn_round_nocluster<DK, 0, RT>(d, L, args...);
  }
}

// One CTA a value head, a programmatic dependent of the input projection as the gated delta net's round is.
template <int RT, class... Args>
void launch_gdp_round(const GdnDims& d, const Launch& L, Args... args) {
  KernelOptions o = opts(L);
  o.pdl = true;
  Launch l = L;
  l.opt = &o;
  launch_dependent(k_gdp_round<kGdpDK, kGdpParts, kGdpUpdates, kGdpCK, RT>, dim3(d.nv), dim3(128 * kGdpParts), l,
                   args...);
}

// The instance of RT = rows (1 <= rows <= kGdnRoundRows).
template <int DK, int RT = 1, class... Args>
void launch_gdn_round_rows(int rows, const GdnDims& d, const Launch& L, Args... args) {
  if constexpr (RT < kGdnRoundRows) {
    if (rows > RT) return launch_gdn_round_rows<DK, RT + 1>(rows, d, L, args...);
  }
  launch_gdn_round_ck<DK, RT>(d, L, args...);
}

bool gdn_round_fits(const GdnDims& d, int rows, const float* S, size_t s_stride, const Launch& L, bool q8, bool tree) {
  if (d.ssm) return ssm_round_cluster_supported(opts(L), d, rows, S, s_stride);
  return !tree && gdn_round_supported(opts(L), d, rows, S, s_stride) && (!q8 || d.dv % 32 == 0);
}

bool gdn_round(const float* proj, int ld, const float* conv_w, float* win, size_t win_stride, float* S,
               size_t s_stride, int next_sel, const float* A_log, const float* dt_bias, const float* gw, float eps,
               GdnBufs bufs, const DevParams* P, int rows, float* y, const Launch& L, bool q8,
               int total_rows, int row_offset, float* also, const TreeRows* tree) {
  if (tree && next_sel >= 0) return false;
  if (!gdn_round_fits(bufs.d, rows, S, s_stride, L, q8, tree != nullptr)) return false;
  Out out = y ? Out{y, nullptr, nullptr}
              : split_out_slice(L, total_rows > 0 ? total_rows : rows, row_offset, bufs.d.nv * bufs.d.dv, q8);
  if (!y) out.also = also;
  if (bufs.d.ssm) {
    const int parts = bufs.d.dv >> 5;
    auto launch_ssm = [&](auto dk) {
      constexpr int DK = decltype(dk)::value;
      if (parts == 1)
        launch_ssm_round_shape<DK, 1>(bufs.d, rows, tree != nullptr, L.st, proj, ld, conv_w, win, win_stride, S,
                                      s_stride, next_sel, A_log, dt_bias, gw, eps, bufs, P, rows, out, tree);
      else if (parts == 2)
        launch_ssm_round_shape<DK, 2>(bufs.d, rows, tree != nullptr, L.st, proj, ld, conv_w, win, win_stride, S,
                                      s_stride, next_sel, A_log, dt_bias, gw, eps, bufs, P, rows, out, tree);
      else
        launch_ssm_round_shape<DK, 4>(bufs.d, rows, tree != nullptr, L.st, proj, ld, conv_w, win, win_stride, S,
                                      s_stride, next_sel, A_log, dt_bias, gw, eps, bufs, P, rows, out, tree);
      return true;
    };
    switch (bufs.d.dk) {
      case 16: return launch_ssm(std::integral_constant<int, 16>{});
      case 32: return launch_ssm(std::integral_constant<int, 32>{});
      case 64: return launch_ssm(std::integral_constant<int, 64>{});
      case 128: return launch_ssm(std::integral_constant<int, 128>{});
      default: return false;
    }
  }
  if (bufs.d.updates > 1) {
    auto gdp = [&](auto rt) {
      launch_gdp_round<decltype(rt)::value>(bufs.d, L, proj, ld, conv_w, win, win_stride, S, s_stride, next_sel, A_log,
                                            dt_bias, gw, eps, bufs, P, rows, out);
      return true;
    };
    if (rows == 1) return gdp(std::integral_constant<int, 1>{});
    return gdp(std::integral_constant<int, kGdpRows>{});
  }
  auto launch = [&](auto dk) {
    constexpr int DK = decltype(dk)::value;
    launch_gdn_round_rows<DK>(rows, bufs.d, L, proj, ld, conv_w, win, win_stride, S, s_stride, next_sel, A_log, dt_bias,
                              gw, eps, bufs, P, rows, out);
    return true;
  };
  switch (bufs.d.dk) {
    case 16: return launch(std::integral_constant<int, 16>{});
    case 32: return launch(std::integral_constant<int, 32>{});
    case 64: return launch(std::integral_constant<int, 64>{});
    case 128: return launch(std::integral_constant<int, 128>{});
    default: return false;
  }
}

bool ssm_round_recur_fits(const GdnDims& d, int rows, const float* S, size_t s_stride, const Launch& L, bool tree,
                          int next_sel) {
  const bool aligned = reinterpret_cast<uintptr_t>(S) % 16 == 0 && s_stride % 4 == 0;
  return opts(L).gdn_round && d.ssm && ssm_takes(d) && aligned && rows >= 1 && rows <= kSsmRoundRows &&
         !(tree && next_sel >= 0);
}

bool ssm_round_recur(const float* proj, int ld, const float* conv_w, float* win, size_t win_stride, float* S,
                     size_t s_stride, int next_sel, const float* A_log, const float* dt_bias, GdnBufs bufs,
                     const DevParams* P, float* out, int rows, const Launch& L, const TreeRows* tree) {
  if (!ssm_round_recur_fits(bufs.d, rows, S, s_stride, L, tree != nullptr, next_sel)) return false;
  auto launch = [&](auto dk) {
    constexpr int DK = decltype(dk)::value;
    if (tree) {
      if (bufs.d.ck == 4)
        launch_ssm_round_recur<DK, 4, kSsmRoundRows, true>(bufs.d, L, proj, ld, conv_w, win, win_stride, S, s_stride,
                                                           next_sel, A_log, dt_bias, bufs, P, out, rows, tree);
      else
        launch_ssm_round_recur<DK, 0, kSsmRoundRows, true>(bufs.d, L, proj, ld, conv_w, win, win_stride, S, s_stride,
                                                           next_sel, A_log, dt_bias, bufs, P, out, rows, tree);
    } else if (rows <= kSsmRoundFew) {
      if (bufs.d.ck == 4)
        launch_ssm_round_recur<DK, 4, kSsmRoundFew, false>(bufs.d, L, proj, ld, conv_w, win, win_stride, S, s_stride,
                                                           next_sel, A_log, dt_bias, bufs, P, out, rows, tree);
      else
        launch_ssm_round_recur<DK, 0, kSsmRoundFew, false>(bufs.d, L, proj, ld, conv_w, win, win_stride, S, s_stride,
                                                           next_sel, A_log, dt_bias, bufs, P, out, rows, tree);
    } else {
      if (bufs.d.ck == 4)
        launch_ssm_round_recur<DK, 4, kSsmRoundRows, false>(bufs.d, L, proj, ld, conv_w, win, win_stride, S, s_stride,
                                                            next_sel, A_log, dt_bias, bufs, P, out, rows, tree);
      else
        launch_ssm_round_recur<DK, 0, kSsmRoundRows, false>(bufs.d, L, proj, ld, conv_w, win, win_stride, S, s_stride,
                                                            next_sel, A_log, dt_bias, bufs, P, out, rows, tree);
    }
    return true;
  };
  switch (bufs.d.dk) {
    case 16: return launch(std::integral_constant<int, 16>{});
    case 32: return launch(std::integral_constant<int, 32>{});
    case 64: return launch(std::integral_constant<int, 64>{});
    case 128: return launch(std::integral_constant<int, 128>{});
    default: return false;
  }
}

void gdn_prep(GdnBufs bufs, int bufs_sel, const float* b, const float* a, int ld_ba, const float* A_log,
              const float* dt_bias, const DevParams* P, int rows, cudaStream_t st, int sku) {
  if (bufs.d.ssm) {
    k_ssm_gates<<<ceil_div(rows * bufs.d.nv, 256), 256, 0, st>>>(bufs, bufs_sel, b, ld_ba, A_log, dt_bias, P, rows);
    return;
  }
  const int r_step = gdn_prep_row_step(sku, rows);
  k_gdn_prep<<<dim3(bufs.d.updates * bufs.d.nk + 1, ceil_div(rows, r_step)), 128, 0, st>>>(
      bufs, bufs_sel, b, a, ld_ba, A_log, dt_bias, P, rows, r_step);
}

void gdn_prep(GdnBufs bufs, int bufs_sel, const bf16* b, const bf16* a, int ld_ba, const float* A_log,
              const float* dt_bias, const DevParams* P, int rows, cudaStream_t st, int sku) {
  if (bufs.d.ssm) {
    k_ssm_gates<<<ceil_div(rows * bufs.d.nv, 256), 256, 0, st>>>(bufs, bufs_sel, b, ld_ba, A_log, dt_bias, P, rows);
    return;
  }
  const int r_step = gdn_prep_row_step(sku, rows);
  k_gdn_prep<bf16><<<dim3(bufs.d.updates * bufs.d.nk + 1, ceil_div(rows, r_step)), 128, 0, st>>>(
      bufs, bufs_sel, b, a, ld_ba, A_log, dt_bias, P, rows, r_step);
}

void gdn_conv(const bf16* mixed, int ld_mixed, const float* conv_w, float* win, size_t win_stride, int win_sel,
              int win_out_sel, GdnBufs bufs, int bufs_sel, const DevParams* P, int rows, cudaStream_t st, int snap_sel,
              int snap_row) {
  if (rows <= 0) return;
  if (snap_row < 0 || snap_row > rows) snap_sel = -1;
  const dim3 grid(ceil_div(bufs.d.C(), 256), ceil_div(rows, kConvRows));
  const auto kernel = bufs.d.ssm ? (bufs.d.ck == 4 ? k_gdn_conv<4, bf16, true> : k_gdn_conv<0, bf16, true>)
                                 : (bufs.d.ck == 4 ? k_gdn_conv<4, bf16> : k_gdn_conv<0, bf16>);
  kernel<<<grid, 256, 0, st>>>(mixed, ld_mixed, conv_w, win, win_stride, win_sel, win_out_sel, kSkipNever, bufs,
                               bufs_sel, P, rows, snap_sel, snap_row);
}

namespace {
// Rows a block of k_gdn_conv_prep takes: 16 (matching kConvRows: keeps wave balance across Q/K and V blocks and keeps
// strips small in L2; beats 32/64/128 at both 1024 and 8192 rows). Never changes a bit.
int gdn_conv_prep_rows(int) { return 16; }

template <class TIn, bool OUT16 = false, bool V16 = false>
bool launch_gdn_conv_prep(const TIn* mixed, int ld_mixed, const TIn* b, const TIn* a, int ld_ba, const float* conv_w,
                          float* win, size_t win_stride, int win_sel, int win_out_sel, GdnBufs bufs, int bufs_sel,
                          const float* A_log, const float* dt_bias, const DevParams* P, int rows, cudaStream_t st,
                          int snap_sel, int snap_row, int r_step) {
  const GdnDims& d = bufs.d;
  if (d.ssm) {
    if constexpr (OUT16 || V16) return false;
    else {
      if (bufs.slot_stride != 0 || d.ck < 1 || d.ck > 8) return false;
      if (rows <= 0) return true;
      if (r_step <= 0) r_step = gdn_conv_prep_rows(rows);
      r_step = std::max(r_step, 8);  // >= ck - 1: only the first block reads the window
      if (snap_row < 0 || snap_row > rows) snap_sel = -1;
      const dim3 grid(ceil_div(d.C(), 256) + 1, ceil_div(rows, r_step));
      if (d.ck == 4)
        k_ssm_conv_gates<4, TIn><<<grid, 256, 0, st>>>(mixed, ld_mixed, b, ld_ba, conv_w, win, win_stride, win_sel,
                                                       win_out_sel, bufs, bufs_sel, A_log, dt_bias, P, rows, r_step,
                                                       snap_sel, snap_row);
      else
        k_ssm_conv_gates<0, TIn><<<grid, 256, 0, st>>>(mixed, ld_mixed, b, ld_ba, conv_w, win, win_stride, win_sel,
                                                       win_out_sel, bufs, bufs_sel, A_log, dt_bias, P, rows, r_step,
                                                       snap_sel, snap_row);
      return true;
    }
  }
  // one update a row: a gated delta product's prefill takes gdp_conv_prep (gdn_chunk's pseudo-rows)
  if (bufs.slot_stride != 0 || d.dk < 1 || d.dk > 128 || d.ck < 1 || d.ck > 8 || d.updates != 1) return false;
  if (rows <= 0) return true;
  if (r_step <= 0) r_step = gdn_conv_prep_rows(rows);
  r_step = std::max(r_step, 8);  // >= ck - 1: only the first block reads the window
  if (snap_row < 0 || snap_row > rows) snap_sel = -1;
  const dim3 grid(d.nk + ceil_div(d.nv * d.dv, 128) + 1, ceil_div(rows, r_step));
  if (d.ck == 4)
    k_gdn_conv_prep<4, TIn, OUT16, V16><<<grid, 128, 0, st>>>(mixed, ld_mixed, b, a, ld_ba, conv_w, win,
                                                               win_stride, win_sel, win_out_sel, bufs, bufs_sel,
                                                               A_log, dt_bias, P, rows, r_step, snap_sel, snap_row);
  else
    k_gdn_conv_prep<0, TIn, OUT16, V16><<<grid, 128, 0, st>>>(mixed, ld_mixed, b, a, ld_ba, conv_w, win,
                                                               win_stride, win_sel, win_out_sel, bufs, bufs_sel,
                                                               A_log, dt_bias, P, rows, r_step, snap_sel, snap_row);
  return true;
}

bool launch_gdn_conv_prep_round(const float* mixed, int ld_mixed, const float* b, const float* a, int ld_ba,
                                const float* conv_w, float* win, size_t win_stride, int win_sel, int win_out_sel,
                                int skip, GdnBufs bufs, int bufs_sel, const float* A_log, const float* dt_bias,
                                const DevParams* P, int rows, cudaStream_t st, const TreeRows* tree, const Launch* L) {
  const GdnDims& d = bufs.d;
  if (d.ssm || d.updates != 1 || d.dk < 1 || d.dk > 128 || d.ck < 1 || d.ck > 8) return false;
  if (rows > kConvRows || (tree && win_out_sel >= 0) || (bufs.slot_stride > 0 && !bufs.qn)) return false;
  if (rows <= 0) return true;
  const dim3 grid(unsigned(d.nk + ceil_div(d.nv * d.dv, 128) + 1));
  const bool dependent = L && pdl_on(*L);
  auto run = [&](auto ck_tag, auto tree_tag) {
    constexpr int CK = decltype(ck_tag)::value;
    constexpr bool TREE = decltype(tree_tag)::value;
    launch_dependent_if(dependent, k_gdn_conv_prep_round<CK, TREE>, grid, dim3(128), 0, -1, st, mixed, ld_mixed, b, a,
                        ld_ba, conv_w, win, win_stride, win_sel, win_out_sel, skip, bufs, bufs_sel, A_log, dt_bias, P,
                        rows, tree);
  };
  if (tree) {
    if (d.ck == 4) run(std::integral_constant<int, 4>{}, std::true_type{});
    else run(std::integral_constant<int, 0>{}, std::true_type{});
  } else {
    if (d.ck == 4) run(std::integral_constant<int, 4>{}, std::false_type{});
    else run(std::integral_constant<int, 0>{}, std::false_type{});
  }
  return true;
}
}  // namespace

bool gdn_conv_prep(const float* mixed, int ld_mixed, const float* b, const float* a, int ld_ba, const float* conv_w,
                   float* win, size_t win_stride, int win_sel, int win_out_sel, GdnBufs bufs, int bufs_sel,
                   const float* A_log, const float* dt_bias, const DevParams* P, int rows, cudaStream_t st,
                   int snap_sel, int snap_row, int r_step, int skip, const TreeRows* tree, const Launch* L) {
  if (bufs.slot_stride > 0 || tree != nullptr || L != nullptr || skip != kSkipNever) {
    if (snap_row < 0 || snap_row > rows) snap_sel = -1;
    if (snap_sel >= 0) return false;
    return launch_gdn_conv_prep_round(mixed, ld_mixed, b, a, ld_ba, conv_w, win, win_stride, win_sel, win_out_sel,
                                      skip, bufs, bufs_sel, A_log, dt_bias, P, rows, st, tree, L);
  }
  return launch_gdn_conv_prep(mixed, ld_mixed, b, a, ld_ba, conv_w, win, win_stride, win_sel, win_out_sel, bufs,
                              bufs_sel, A_log, dt_bias, P, rows, st, snap_sel, snap_row, r_step);
}

bool gdn_conv_prep(const bf16* mixed, int ld_mixed, const bf16* b, const bf16* a, int ld_ba, const float* conv_w,
                   float* win, size_t win_stride, int win_sel, int win_out_sel, GdnBufs bufs, int bufs_sel,
                   const float* A_log, const float* dt_bias, const DevParams* P, int rows, cudaStream_t st,
                   int snap_sel, int snap_row, int r_step) {
  return launch_gdn_conv_prep(mixed, ld_mixed, b, a, ld_ba, conv_w, win, win_stride, win_sel, win_out_sel, bufs,
                              bufs_sel, A_log, dt_bias, P, rows, st, snap_sel, snap_row, r_step);
}

bool gdn_conv_prep_out16(const float* mixed, int ld_mixed, const float* b, const float* a, int ld_ba,
                         const float* conv_w, float* win, size_t win_stride, int win_sel, int win_out_sel,
                         GdnBufs bufs, int bufs_sel, const float* A_log, const float* dt_bias, const DevParams* P,
                         int rows, cudaStream_t st, int snap_sel, int snap_row, int r_step) {
  return launch_gdn_conv_prep<float, true>(mixed, ld_mixed, b, a, ld_ba, conv_w, win, win_stride, win_sel,
                                           win_out_sel, bufs, bufs_sel, A_log, dt_bias, P, rows, st, snap_sel,
                                           snap_row, r_step);
}

bool gdn_conv_prep_out16(const bf16* mixed, int ld_mixed, const bf16* b, const bf16* a, int ld_ba,
                         const float* conv_w, float* win, size_t win_stride, int win_sel, int win_out_sel,
                         GdnBufs bufs, int bufs_sel, const float* A_log, const float* dt_bias, const DevParams* P,
                         int rows, cudaStream_t st, int snap_sel, int snap_row, int r_step) {
  return launch_gdn_conv_prep<bf16, true>(mixed, ld_mixed, b, a, ld_ba, conv_w, win, win_stride, win_sel,
                                          win_out_sel, bufs, bufs_sel, A_log, dt_bias, P, rows, st, snap_sel,
                                          snap_row, r_step);
}

bool gdn_conv_prep_all16(const bf16* mixed, int ld_mixed, const bf16* b, const bf16* a, int ld_ba,
                         const float* conv_w, float* win, size_t win_stride, int win_sel, int win_out_sel,
                         GdnBufs bufs, int bufs_sel, const float* A_log, const float* dt_bias, const DevParams* P,
                         int rows, cudaStream_t st, int snap_sel, int snap_row, int r_step) {
  return launch_gdn_conv_prep<bf16, true, true>(mixed, ld_mixed, b, a, ld_ba, conv_w, win, win_stride, win_sel,
                                                win_out_sel, bufs, bufs_sel, A_log, dt_bias, P, rows, st, snap_sel,
                                                snap_row, r_step);
}

namespace {
// Room for two 37 KB blocks of k_gdn_recur_lanes<DK> (or four 20.7 KB fold blocks) per SM, set once before first launch.
template <int DK, bool SSM, int U>
void lanes_carveout() {
  static const bool done = [&] {
    cudaFuncSetAttribute(k_gdn_recur_lanes<DK, false, false, SSM, U, false>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, int(cudaSharedmemCarveoutMaxShared));
    cudaFuncSetAttribute(k_gdn_recur_lanes<DK, true, false, SSM, U, false>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, int(cudaSharedmemCarveoutMaxShared));
    cudaFuncSetAttribute(k_gdn_recur_lanes<DK, false, true, SSM, U, false>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, int(cudaSharedmemCarveoutMaxShared));
    cudaFuncSetAttribute(k_gdn_recur_lanes<DK, false, false, SSM, U, true>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, int(cudaSharedmemCarveoutMaxShared));
    cudaFuncSetAttribute(k_gdn_recur_lanes<DK, true, false, SSM, U, true>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, int(cudaSharedmemCarveoutMaxShared));
    return true;
  }();
  (void)done;
}

// Calls f with std::integral_constant<int, U> for d's delta steps a row, U one of GdnDims::UpdatesBuilt (plan.cpp's
// supported() refuses the others).
template <class F, int... U>
void with_updates_in(const GdnDims& d, F&& f, std::integer_sequence<int, U...>) {
  (void)((d.updates == U && (f(std::integral_constant<int, U>{}), true)) || ...);
}
template <class F>
void with_updates(const GdnDims& d, F&& f) {
  with_updates_in(d, f, GdnDims::UpdatesBuilt{});
}

// fn(DK, SSM, U), all as constants, for the key dims the lanes kernels take (Mamba-2 at one update a row); false:
// another.
template <class Fn>
bool lanes_dk(const GdnDims& d, Fn&& fn) {
  auto rule = [&](auto dk) {
    if (d.ssm) fn(dk, std::true_type{}, std::integral_constant<int, 1>{});
    else with_updates(d, [&](auto u) { fn(dk, std::false_type{}, u); });
    return true;
  };
  switch (d.dk) {
    case 16: return rule(std::integral_constant<int, 16>{});
    case 32: return rule(std::integral_constant<int, 32>{});
    case 64: return rule(std::integral_constant<int, 64>{});
    case 128: return rule(std::integral_constant<int, 128>{});
    default: return false;
  }
}
}  // namespace

bool ssm_takes(const GdnDims& d) {
  return (d.dk == 16 || d.dk == 32 || d.dk == 64 || d.dk == 128) && d.nk > 0 && d.nv % d.nk == 0 && !d.tiled &&
         !d.sigmoid_output && d.ck >= 1 && d.ck <= 8 && d.nv * d.dv / d.nk <= kSsmNormHold * kSsmNormThreads;
}

void gdn_recur(float* S, size_t s_stride, int in_sel, int out_sel, GdnBufs bufs, int bufs_sel, const DevParams* P,
               float* out, int rows, const int* rows_dev, int skip_if_noop, cudaStream_t st, const Launch* L) {
  // Lane groups for key dims 16/32/64/128 (the state rows are read as float4);
  // the choice depends only on the shapes and the state buffer, so every
  // call of a session uses the same kernel.
  const GdnDims& d = bufs.d;
  const bool aligned = reinterpret_cast<uintptr_t>(S) % 16 == 0 && s_stride % 4 == 0;
  const dim3 lanes_grid(d.nv, ceil_div(d.dv, kGdnJB));
  const bool pdl = L && pdl_on(*L) && out != nullptr && rows_dev == nullptr && rows >= 0 && rows <= kGdnRT;
  const bool done = aligned && lanes_dk(d, [&](auto dk, auto ssm, auto u) {
    constexpr int DK = decltype(dk)::value, U = decltype(u)::value;
    constexpr bool SSM = decltype(ssm)::value;
    lanes_carveout<DK, SSM, U>();
    if (pdl) {
      launch_dependent_if(true, k_gdn_recur_lanes<DK, false, false, SSM, U, true>, lanes_grid, dim3(128), 0, -1, st, S,
                          s_stride, in_sel, out_sel, bufs, bufs_sel, P, out, rows, rows_dev, skip_if_noop,
                          static_cast<const GdnLayer*>(nullptr), static_cast<const TreeRows*>(nullptr));
    } else {
      const auto kernel =
          out ? k_gdn_recur_lanes<DK, false, false, SSM, U, false> : k_gdn_recur_lanes<DK, false, true, SSM, U, false>;
      kernel<<<lanes_grid, 128, 0, st>>>(S, s_stride, in_sel, out_sel, bufs, bufs_sel, P, out, rows, rows_dev,
                                         skip_if_noop, nullptr, nullptr);
    }
  });
  if (done) return;
  if (d.ssm) throw std::runtime_error("gdn_recur: a Mamba-2 state the lanes kernels do not take (ssm_takes)");
  with_updates(d, [&](auto u) {
    k_gdn_recur<decltype(u)::value><<<dim3(d.nv, ceil_div(d.dv, 8)), 256, 0, st>>>(
        S, s_stride, in_sel, out_sel, bufs, bufs_sel, P, out, rows, rows_dev, skip_if_noop);
  });
}

bool gdn_recur_tree(const float* S, size_t s_stride, int in_sel, GdnBufs bufs, int bufs_sel, const DevParams* P,
                    float* out, int rows, const TreeRows* tree, cudaStream_t st, const Launch* L) {
  // gdn_recur's lanes kernel (the same steps), its TREE instance; the shapes it takes.
  const GdnDims& d = bufs.d;
  const bool aligned = reinterpret_cast<uintptr_t>(S) % 16 == 0 && s_stride % 4 == 0;
  if (!aligned || rows > kGdnRT) return false;
  const dim3 grid(d.nv, ceil_div(d.dv, kGdnJB));
  float* Sm = const_cast<float*>(S);  // read only: out_sel < 0
  const bool pdl = L && pdl_on(*L) && out != nullptr && rows >= 0;
  return lanes_dk(d, [&](auto dk, auto ssm, auto u) {
    constexpr int DK = decltype(dk)::value, U = decltype(u)::value;
    constexpr bool SSM = decltype(ssm)::value;
    lanes_carveout<DK, SSM, U>();
    if (pdl) {
      launch_dependent_if(true, k_gdn_recur_lanes<DK, true, false, SSM, U, true>, grid, dim3(128), 0, -1, st, Sm,
                          s_stride, in_sel, -1, bufs, bufs_sel, P, out, rows, static_cast<const int*>(nullptr),
                          int(kSkipNever), static_cast<const GdnLayer*>(nullptr), tree);
    } else {
      k_gdn_recur_lanes<DK, true, false, SSM, U, false><<<grid, 128, 0, st>>>(
          Sm, s_stride, in_sel, -1, bufs, bufs_sel, P, out, rows, nullptr, kSkipNever, nullptr, tree);
    }
  });
}

void gdn_compact(const GdnLayer* layers, int n, GdnBufs bufs, const DevParams* P, const TreeRows* tree,
                 cudaStream_t st) {
  k_gdn_compact<<<dim3(ceil_div(bufs.d.C(), 256), layers ? n : 1), 256, 0, st>>>(bufs, layers, P, tree);
}

void gdn_conv_fold(float* win, size_t win_stride, int in_sel, int out_sel, GdnBufs bufs, int bufs_sel,
                   const DevParams* P, int rows, const int* rows_dev, bool skip_if_noop, cudaStream_t st) {
  const int blocks = ceil_div(bufs.d.C(), 256);
  if (bufs.d.ck == 4)
    k_gdn_conv_fold<4><<<blocks, 256, 0, st>>>(win, win_stride, in_sel, out_sel, bufs, bufs_sel, P, rows, rows_dev,
                                               skip_if_noop, nullptr);
  else
    k_gdn_conv_fold<0><<<blocks, 256, 0, st>>>(win, win_stride, in_sel, out_sel, bufs, bufs_sel, P, rows, rows_dev,
                                               skip_if_noop, nullptr);
}

bool gdn_fold_layers(const GdnLayer* layers, int n, size_t s_stride, size_t w_stride, GdnBufs bufs, int in_sel,
                     int out_sel, int bufs_sel, const DevParams* P, const int* rows_dev, cudaStream_t st, int skip) {
  const GdnDims& d = bufs.d;
  const dim3 lanes_grid(d.nv, ceil_div(d.dv, kGdnJB), n);
  // the kernels gdn_recur takes for these key dims (an aligned state: gdn_fold_layers' caller checks)
  if (!lanes_dk(d, [&](auto dk, auto ssm, auto u) {
        constexpr int DK = decltype(dk)::value, U = decltype(u)::value;
        constexpr bool SSM = decltype(ssm)::value;
        lanes_carveout<DK, SSM, U>();
        k_gdn_recur_lanes<DK, false, true, SSM, U><<<lanes_grid, 128, 0, st>>>(
            nullptr, s_stride, in_sel, out_sel, bufs, bufs_sel, P, nullptr, 0, rows_dev, skip, layers, nullptr);
      }))
    return false;
  const dim3 conv_grid(ceil_div(d.C(), 256), n);
  if (d.ck == 4)
    k_gdn_conv_fold<4><<<conv_grid, 256, 0, st>>>(nullptr, w_stride, in_sel, out_sel, bufs, bufs_sel, P, 0, rows_dev,
                                                  skip, layers);
  else
    k_gdn_conv_fold<0><<<conv_grid, 256, 0, st>>>(nullptr, w_stride, in_sel, out_sel, bufs, bufs_sel, P, 0, rows_dev,
                                                  skip, layers);
  return true;
}

bool gdn_fold_layers_take(const GdnDims& d) {
  return lanes_dk(d, [](auto, auto, auto) {});
}

// Beside a drafting, a kernel's blocks wait for room until every block of the kernels queued before them has had
// some: one launch of every layer would hold the drafting's kernels back for most of the fold.
int gdn_fold_piece(const GdnDims& d, int sms) {
  return std::max(1, sms / (d.nv * ceil_div(d.dv, kGdnJB)));
}

bool gdn_fold_due(const GdnLayer* layers, int n, size_t s_stride, size_t w_stride, GdnBufs bufs, DevParams* P,
                  cudaStream_t st, int piece) {
  if (piece <= 0) piece = gdn_fold_piece(bufs.d, device_sm_count());
  for (int l0 = 0; l0 < n; l0 += piece)
    if (!gdn_fold_layers(layers + l0, std::min(piece, n - l0), s_stride, w_stride, bufs, kSlotLast, kSlotAfterLast,
                         kSlotLast, P, &P->last_n, st, kSkipUnlessFoldDue))
      return false;
  k_fold_done<<<1, 1, 0, st>>>(P);
  return true;
}

namespace {
template <class TZ>
void ssm_gated_norm(const float* o, const TZ* z, int ld_z, const float* w, float eps, const Out& y, int rows,
                    const GdnDims& d, int r_step, cudaStream_t st) {
  const int vd = d.nv * d.dv, glen = vd / d.nk;
  if (!ssm_takes(d) || (y.q8 && glen % 32)) throw std::logic_error("Mamba-2's gated norm: dims it does not take");
  k_ssm_gated_norm<<<dim3(d.nk, ceil_div(rows, r_step)), std::min(kSsmNormThreads, (glen + 31) / 32 * 32), 0, st>>>(
      o, z, ld_z, w, eps, y, vd, glen, rows, r_step);
}

template <class TZ>
bool launch_gdn_gated_norm_warp(const float* o, const TZ* z, int ld_z, const float* w, float eps, const Out& y,
                                int rows, const GdnDims& d, cudaStream_t st, bool dependent, bool z_ready) {
  if (!gdn_gated_norm_o16_takes(d) || rows <= 0 || int64_t(rows) * d.nv > 0x7ffffff0LL) return false;
  const int pairs = rows * d.nv;
  const int warps_per_cta = pairs <= 256 ? 1 : 4;
  const dim3 grid(unsigned(ceil_div(pairs, warps_per_cta)));
  const dim3 block(unsigned(32 * warps_per_cta));
  const bool sig = d.sigmoid_output != 0;
  auto run = [&](auto u_tag) {
    constexpr int U = decltype(u_tag)::value;
    if (z_ready) {
      launch_dependent_if(dependent, k_gdn_gated_norm_warp<U, TZ, true>, grid, block, 0, -1, st, o, z, ld_z, w, eps, y,
                          d.nv, d.dv, rows, sig);
    } else {
      launch_dependent_if(dependent, k_gdn_gated_norm_warp<U, TZ, false>, grid, block, 0, -1, st, o, z, ld_z, w, eps,
                          y, d.nv, d.dv, rows, sig);
    }
  };
  switch (d.dv / 32) {
    case 1: run(std::integral_constant<int, 1>{}); break;
    case 2: run(std::integral_constant<int, 2>{}); break;
    case 3: run(std::integral_constant<int, 3>{}); break;
    default: run(std::integral_constant<int, 4>{}); break;
  }
  return true;
}
}  // namespace

void gdn_gated_norm(const float* o, const float* z, int ld_z, const float* w, float eps, float* y, int rows,
                    GdnDims d, cudaStream_t st, int sku, const Launch* L, bool z_ready) {
  const int r_step = gdn_gated_norm_row_step(sku, rows);
  if (d.ssm) return ssm_gated_norm(o, z, ld_z, w, eps, Out{y, nullptr, nullptr}, rows, d, r_step, st);
  if (L && launch_gdn_gated_norm_warp(o, z, ld_z, w, eps, Out{y, nullptr, nullptr}, rows, d, st, pdl_on(*L), z_ready))
    return;
  if (rows <= 0) return;
  k_gdn_gated_norm<<<dim3(d.nv, ceil_div(rows, r_step)), (d.dv + 31) / 32 * 32, 0, st>>>(
      o, z, ld_z, w, eps, Out{y, nullptr, nullptr}, d.nv, d.dv, rows, r_step, d.sigmoid_output);
}

void gdn_gated_norm_split(const float* o, const float* z, int ld_z, const float* w, float eps, int rows, GdnDims d,
                          const Launch& L, bool q8, bool z_ready) {
  if (rows <= 0) return;
  const int r_step = gdn_gated_norm_row_step(opts(L).tuning, rows);
  const Out out = split_out(L, rows, d.nv * d.dv, q8);
  if (d.ssm) return ssm_gated_norm(o, z, ld_z, w, eps, out, rows, d, r_step, L.st);
  if (launch_gdn_gated_norm_warp(o, z, ld_z, w, eps, out, rows, d, L.st, pdl_on(L), z_ready)) return;
  k_gdn_gated_norm<<<dim3(d.nv, ceil_div(rows, r_step)), (d.dv + 31) / 32 * 32, 0, L.st>>>(
      o, z, ld_z, w, eps, out, d.nv, d.dv, rows, r_step, d.sigmoid_output);
}

void gdn_gated_norm(const float* o, const bf16* z, int ld_z, const float* w, float eps, float* y, int rows,
                    GdnDims d, cudaStream_t st, int sku) {
  const int r_step = gdn_gated_norm_row_step(sku, rows);
  if (d.ssm) return ssm_gated_norm(o, z, ld_z, w, eps, Out{y, nullptr, nullptr}, rows, d, r_step, st);
  k_gdn_gated_norm<bf16><<<dim3(d.nv, ceil_div(rows, r_step)), (d.dv + 31) / 32 * 32, 0, st>>>(
      o, z, ld_z, w, eps, Out{y, nullptr, nullptr}, d.nv, d.dv, rows, r_step, d.sigmoid_output);
}

void gdn_gated_norm(const bf16* o, const bf16* z, int ld_z, const float* w, float eps, float* y, int rows,
                    GdnDims d, cudaStream_t st, int sku) {
  if (d.ssm) throw std::logic_error("gdn_gated_norm: a Mamba-2 block's outputs in bf16");
  const int r_step = gdn_gated_norm_row_step(sku, rows);
  k_gdn_gated_norm<bf16, bf16><<<dim3(d.nv, ceil_div(rows, r_step)), (d.dv + 31) / 32 * 32, 0, st>>>(
      o, z, ld_z, w, eps, Out{y, nullptr, nullptr}, d.nv, d.dv, rows, r_step, d.sigmoid_output);
}

void gdn_gated_norm_split(const float* o, const bf16* z, int ld_z, const float* w, float eps, int rows, GdnDims d,
                          const Launch& L, bool q8, bool z_ready) {
  if (rows <= 0) return;
  const int r_step = gdn_gated_norm_row_step(opts(L).tuning, rows);
  const Out out = split_out(L, rows, d.nv * d.dv, q8);
  if (d.ssm) return ssm_gated_norm(o, z, ld_z, w, eps, out, rows, d, r_step, L.st);
  if (launch_gdn_gated_norm_warp(o, z, ld_z, w, eps, out, rows, d, L.st, pdl_on(L), z_ready)) return;
  k_gdn_gated_norm<bf16><<<dim3(d.nv, ceil_div(rows, r_step)), (d.dv + 31) / 32 * 32, 0, L.st>>>(
      o, z, ld_z, w, eps, out, d.nv, d.dv, rows, r_step, d.sigmoid_output);
}

bool gdn_gated_norm_o16_takes(const GdnDims& d) {
  return !d.ssm && d.dv >= 32 && d.dv <= 128 && d.dv % 32 == 0 && d.nv >= 1;
}

void gdn_gated_norm_split_o16(const bf16* o16, const bf16* z, int ld_z, const float* w, float eps, int rows, GdnDims d,
                              const Launch& L, bool q8) {
  if (!gdn_gated_norm_o16_takes(d) || rows <= 0)
    throw std::logic_error("gdn_gated_norm_split_o16: a value dim it does not take (gdn_gated_norm_o16_takes)");
  if (int64_t(rows) * d.nv > 0x7ffffff0LL)
    throw std::runtime_error("gdn_gated_norm_split_o16: too many (row, head) pairs");
  const Out y = split_out(L, rows, d.nv * d.dv, q8);
  const dim3 grid(unsigned(ceil_div(rows * d.nv, 4)));
  switch (d.dv / 32) {
    case 1:
      k_gdn_gated_norm_o16<1><<<grid, 128, 0, L.st>>>(o16, z, ld_z, w, eps, y, d.nv, d.dv, rows, d.sigmoid_output);
      break;
    case 2:
      k_gdn_gated_norm_o16<2><<<grid, 128, 0, L.st>>>(o16, z, ld_z, w, eps, y, d.nv, d.dv, rows, d.sigmoid_output);
      break;
    case 3:
      k_gdn_gated_norm_o16<3><<<grid, 128, 0, L.st>>>(o16, z, ld_z, w, eps, y, d.nv, d.dv, rows, d.sigmoid_output);
      break;
    default:
      k_gdn_gated_norm_o16<4><<<grid, 128, 0, L.st>>>(o16, z, ld_z, w, eps, y, d.nv, d.dv, rows, d.sigmoid_output);
      break;
  }
}

bool gdn_gated_norm_o16_row_i8_takes(const GdnDims& d, int rows, const Launch& L) {
  return rows > FLYX_MAX_ROWS && !L.round_rows && gdn_gated_norm_o16_takes(d) && d.nv <= 64 && L.scratch &&
         L.scratch->q8 && L.scratch->row_scale &&
         size_t(rows) * size_t(d.nv) * size_t(d.dv) <= L.scratch->dispatch_abuf_cap() &&
         (reinterpret_cast<uintptr_t>(L.scratch->q8) & 15u) == 0;
}

void gdn_gated_norm_split_o16_row_i8(const bf16* o16, const bf16* z, int ld_z, const float* w, float eps, int rows,
                                     GdnDims d, const Launch& L) {
  if (!gdn_gated_norm_o16_row_i8_takes(d, rows, L))
    throw std::logic_error("gdn_gated_norm_split_o16_row_i8: dims or scratch it does not take");
  int8_t* q8_out = L.scratch->q8;
  float* row_scale = L.scratch->row_scale;
  const bool sig = d.sigmoid_output != 0;
  auto launch = [&](auto u_tag) {
    constexpr int U = decltype(u_tag)::value;
    if (d.nv <= 32)
      launch_dependent(k_gdn_gated_norm_o16_row_i8<U, 2>, dim3(rows), dim3(512), L, o16, z, ld_z, w, eps, d.nv, d.dv,
                       sig, q8_out, row_scale);
    else
      launch_dependent(k_gdn_gated_norm_o16_row_i8<U, 4>, dim3(rows), dim3(512), L, o16, z, ld_z, w, eps, d.nv, d.dv,
                       sig, q8_out, row_scale);
  };
  switch (d.dv / 32) {
    case 1: launch(std::integral_constant<int, 1>{}); break;
    case 2: launch(std::integral_constant<int, 2>{}); break;
    case 3: launch(std::integral_constant<int, 3>{}); break;
    default: launch(std::integral_constant<int, 4>{}); break;
  }
}

// ---- the gated delta product's gated norm ---------------------------------------------------------------------------
namespace {
// gdp_gated_norm: one warp a (row, value head) and no barrier, as k_gdn_gated_norm_o16: lane l holds values l + 32 u
// (u < U = ceil(dv / 32)), each u's warp sum k_gdn_gated_norm's warp u's and block4_sum their block_sum's order.
// gate_first: y = (o act(z)) inv w; else y = o inv w act(z), k_gdn_gated_norm's products.  w: the head's own
// (norm_per_head) or [dv].  Four warps a block, warp w the pair 4 blockIdx.x + w in row-major (row, head) order.
template <int U>
__global__ void __launch_bounds__(128)
    k_gdp_gated_norm(const float* __restrict__ o, int ld_o, const float* __restrict__ z, int ld_z,
                     const float* __restrict__ w, float eps, Out y, int nv, int dv, int rows, bool sigmoid_output,
                     bool gate_first, bool norm_per_head) {
  pdl_trigger();
  const int lane = threadIdx.x & 31;
  const int pair = int(blockIdx.x) * 4 + int(threadIdx.x >> 5);
  if (pair >= rows * nv) return;  // whole warps: every lane of a live warp reaches the shuffles below
  const int r = pair / nv, h = pair - r * nv;
  const float* oh = o + size_t(r) * ld_o + size_t(h) * dv;
  const float* zh = z + size_t(r) * ld_z + size_t(h) * dv;
  const float* wh = w + (norm_per_head ? size_t(h) * dv : 0);
  const size_t at = size_t(r) * nv * dv + size_t(h) * dv + lane;
  float x[U], az[U], wj[U];
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const int j = lane + 32 * u;
    const bool in = j < dv;
    const float zv = in ? zh[j] : 0.f;
    az[u] = in ? (sigmoid_output ? 1.f / (1.f + expf(-zv)) : silu(zv)) : 0.f;
    wj[u] = in ? wh[j] : 0.f;
    const float ov = in ? oh[j] : 0.f;
    x[u] = gate_first ? ov * az[u] : ov;  // the values the norm reads
  }
  float part[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int u = 0; u < U; ++u) part[u] = warp_sum(__fmul_rn(x[u], x[u]));
  const float inv = rsqrtf(block4_sum(part) / dv + eps);
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const float val = gate_first ? x[u] * inv * wj[u] : x[u] * inv * wj[u] * az[u];
    if (y.q8) put_q8<false, true>(y, r, (h * dv + 32 * u) >> 5, val);  // dv % 32 == 0: a group within the head
    else if (lane + 32 * u < dv) put<true>(y, at + 32 * u, at + 32 * u, val);
  }
}

// k_gdp_gated_norm's operations and sums on heads of U whole groups of 32 values, U = 1 to 4 (the same bits): a thread
// four consecutive values of a head, asked for together (o's, z's; the weights, which no kernel writes, while the
// kernel before still runs), a warp 4 / U heads (U = 3: one).  Lane xors 4, 2, 1 and the thread's own four values are
// warp_sum's tree of a group, lane xors 16 and 8 block4_sum of the head's groups.
template <int U, NormStage STAGE>
__global__ void __launch_bounds__(128)
    k_gdp_gated_norm4(const float* o, int ld_o, const float* z, int ld_z, const float* __restrict__ w, float eps,
                      Out y, int nv, int rows, bool sigmoid_output, bool gate_first, bool norm_per_head) {
  constexpr int DV = 32 * U, SPAN = U == 3 ? 4 : U, HW = 4 / SPAN;  // heads a warp, 8 SPAN threads a head
  const int tid = int(threadIdx.x), j = 4 * (tid % (8 * SPAN));
  const int pair = int(blockIdx.x) * 4 * HW + tid / (8 * SPAN);
  const bool in = pair < rows * nv && j < DV;
  const int r = pair / nv, h = pair - r * nv, at = h * DV + j;
  float4 wj = make_float4(0.f, 0.f, 0.f, 0.f), ov = wj, zv = wj;
  if (in) wj = *reinterpret_cast<const float4*>(w + (norm_per_head ? at : j));
  pdl_wait();
  pdl_trigger();
  if (in) {
    ov = *reinterpret_cast<const float4*>(o + size_t(r) * ld_o + at);
    zv = *reinterpret_cast<const float4*>(z + size_t(r) * ld_z + at);
  }
  float x[4] = {ov.x, ov.y, ov.z, ov.w}, az[4] = {zv.x, zv.y, zv.z, zv.w}, s[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    az[e] = sigmoid_output ? 1.f / (1.f + expf(-az[e])) : silu(az[e]);
    if (gate_first) x[e] = __fmul_rn(x[e], az[e]);
    s[e] = __fmul_rn(x[e], x[e]);
  }
#pragma unroll
  for (int off = 4; off; off >>= 1)
#pragma unroll
    for (int e = 0; e < 4; ++e) s[e] = __fadd_rn(s[e], __shfl_xor_sync(0xffffffffu, s[e], off));
  float sum = __fadd_rn(__fadd_rn(s[0], s[2]), __fadd_rn(s[1], s[3]));
  if constexpr (SPAN == 4) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 16));
  if constexpr (SPAN >= 2) sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 8));
  const float inv = rsqrtf(sum / DV + eps);
  const float wv[4] = {wj.x, wj.y, wj.z, wj.w};
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    x[e] = __fmul_rn(__fmul_rn(x[e], inv), wv[e]);
    if (!gate_first) x[e] = __fmul_rn(x[e], az[e]);
  }
  store_norm_vec4<STAGE>(y, r, nv * DV, nv * DV, at, x[0], x[1], x[2], x[3], in);
}

// Whether k_gdp_gated_norm4 takes the rows: heads of whole groups, rows and weights aligned in fours.
bool gdp_gated_norm4_takes(const float* o, int ld_o, const float* z, int ld_z, const float* w, const Out& y,
                           const GdnDims& d) {
  return d.dv % 32 == 0 && ld_o % 4 == 0 && ld_z % 4 == 0 && norm_aligned(o, 16) && norm_aligned(z, 16) &&
         norm_aligned(w, 16) && norm_out_aligned_vec4(y, norm_stage_of(y), d.nv * d.dv, d.nv * d.dv);
}

void launch_gdp_gated_norm(const float* o, int ld_o, const float* z, int ld_z, const float* w, float eps, Out y,
                           int rows, const GdnDims& d, cudaStream_t st, const Launch* L = nullptr) {
  if (d.dv < 1 || d.dv > 128 || (y.q8 && d.dv % 32))
    throw std::logic_error("gdp_gated_norm: value heads of up to 128 values (8-bit rows: a multiple of 32)");
  if (rows <= 0) return;
  if (int64_t(rows) * d.nv > 0x7ffffff0LL) throw std::runtime_error("gdp_gated_norm: too many (row, head) pairs");
  const dim3 grid(unsigned(ceil_div(rows * d.nv, 4)));
  const bool sig = d.sigmoid_output != 0, first = d.gate_first != 0, per_head = d.norm_per_head != 0;
  const int groups = ceil_div(d.dv, 32);
  if (gdp_gated_norm4_takes(o, ld_o, z, ld_z, w, y, d)) {
    const dim3 grid4(unsigned(ceil_div(rows * d.nv, groups == 1 ? 16 : groups == 2 ? 8 : 4)));
    auto run = [&](auto u, auto stage) {
      launch_dependent_if(L && opts(*L).pdl, k_gdp_gated_norm4<decltype(u)::value, decltype(stage)::value>, grid4,
                          dim3(128), 0, -1, st, o, ld_o, z, ld_z, w, eps, y, d.nv, rows, sig, first, per_head);
    };
    norm_stage_visit(norm_stage_of(y), [&](auto stage) {
      switch (groups) {
        case 1: return run(std::integral_constant<int, 1>{}, stage);
        case 2: return run(std::integral_constant<int, 2>{}, stage);
        case 3: return run(std::integral_constant<int, 3>{}, stage);
        default: return run(std::integral_constant<int, 4>{}, stage);
      }
    });
    return;
  }
  switch (groups) {
    case 1:
      k_gdp_gated_norm<1><<<grid, 128, 0, st>>>(o, ld_o, z, ld_z, w, eps, y, d.nv, d.dv, rows, sig, first, per_head);
      break;
    case 2:
      k_gdp_gated_norm<2><<<grid, 128, 0, st>>>(o, ld_o, z, ld_z, w, eps, y, d.nv, d.dv, rows, sig, first, per_head);
      break;
    case 3:
      k_gdp_gated_norm<3><<<grid, 128, 0, st>>>(o, ld_o, z, ld_z, w, eps, y, d.nv, d.dv, rows, sig, first, per_head);
      break;
    default:
      k_gdp_gated_norm<4><<<grid, 128, 0, st>>>(o, ld_o, z, ld_z, w, eps, y, d.nv, d.dv, rows, sig, first, per_head);
      break;
  }
}
}  // namespace

void gdp_gated_norm(const float* o, int ld_o, const float* z, int ld_z, const float* w, float eps, float* y, int rows,
                    GdnDims d, cudaStream_t st) {
  launch_gdp_gated_norm(o, ld_o, z, ld_z, w, eps, Out{y, nullptr, nullptr}, rows, d, st);
}

void gdp_gated_norm_split(const float* o, int ld_o, const float* z, int ld_z, const float* w, float eps, int rows,
                          GdnDims d, const Launch& L, bool q8) {
  launch_gdp_gated_norm(o, ld_o, z, ld_z, w, eps, split_out(L, rows, d.nv * d.dv, q8), rows, d, L.st, &L);
}

// ---- the gated delta product's prefill on gdn_chunk's pseudo-rows ---------------------------------------------------
namespace {
// k_gdn_conv_prep at U updates a token, written as the pseudo-rows (token r's update j is row U r + j of `pseudo`).
// grid (U nk + ceil(U vd / 128) + 1, ceil(rows / r_step)), block 128: block x < U nk takes key head x % nk of update
// x / nk (and, where x < nk, q's head x: to the token's last row, zeros to its others), the next ceil(U vd / 128) the
// U values (a token's, update-major, are its rows' in order), the last the betas and g (g on the token's first row,
// zeros on the others).  Each value comes from k_gdn_conv_prep's operations in its order (the shared stream and gates,
// k_gdn_prep's sums), so the bits are gdn_conv and gdn_prep's followed by gdp_spread's copies.
template <int CK, int U>
__global__ void __launch_bounds__(128, CK > 0 ? 8 : 6)
    k_gdp_conv_prep(const float* __restrict__ mixed, int ld_mixed, const float* __restrict__ b,
                    const float* __restrict__ a, int ld_ba, const float* __restrict__ conv_w, float* __restrict__ win,
                    size_t win_stride, int win_sel, int win_out_sel, GdnDims d, GdnBufs pseudo,
                    const float* __restrict__ A_log, const float* __restrict__ dt_bias, const DevParams* P, int rows,
                    int r_step, int snap_sel, int snap_row) {
  pdl_trigger();
  constexpr int kPipe = 4;  // rows whose inputs load together
  const int C = d.C(), ck = CK > 0 ? CK : d.ck;
  const int kd = d.nk * d.dk, vd = d.nv * d.dv, keys = U * d.nk, v_blocks = (U * vd + 127) / 128;
  const int bx = blockIdx.x, i = threadIdx.x;
  const int r0 = int(blockIdx.y) * r_step, n = min(r_step, rows - r0);
  float* __restrict__ B = pseudo.base;
  if (bx == keys + v_blocks) {  // gates: (token, head) pairs across the block
    for (int e = i; e < n * d.nv; e += blockDim.x) {
      const int r = r0 + e / d.nv, h = e % d.nv;
      const size_t at = size_t(U) * r * d.nv + h;  // row U r, head h
      float* beta = B + pseudo.o_beta() + at;
      float* g = B + pseudo.o_g() + at;
      gdn_gates(in_value(b + size_t(r) * ld_ba + h), in_value(a + size_t(r) * ld_ba + h), A_log[h], dt_bias[h],
                d.g_min, beta, g);
#pragma unroll
      for (int j = 1; j < U; ++j) {
        beta[size_t(j) * d.nv] = sigm(in_value(b + size_t(r) * ld_ba + size_t(j) * d.nv + h));
        g[size_t(j) * d.nv] = 0.f;
      }
    }
    return;
  }
  const float* w = win + size_t(slot_of(P, win_sel)) * win_stride;
  float* w_out = win_out_sel >= 0 && blockIdx.y == 0 ? win + size_t(slot_of(P, win_out_sel)) * win_stride : nullptr;
  const int snap_local = (snap_sel >= 0 && int(blockIdx.y) == max(snap_row - 1, 0) / r_step) ? (snap_row - r0) : -1;
  float* ws = snap_local >= 0 ? win + size_t(slot_of(P, snap_sel)) * win_stride : nullptr;

  if (bx >= keys) {  // value channels: k_gdn_conv's loop
    const int v = (bx - keys) * 128 + i, c = (U + 1) * kd + v;
    if (v >= U * vd) return;
    GdnConvStream<CK> st;
    gdn_conv_start(st, mixed, ld_mixed, conv_w, w, C, ck, c, r0);
    if (snap_local == 0) st.store_window(ws, C, ck, c);
    float* out = B + pseudo.o_v() + size_t(r0) * U * vd + v;
    float xv[kPipe];
#pragma unroll
    for (int k = 0; k < kPipe; ++k)
      if (k < n) xv[k] = in_value(mixed + size_t(r0 + k) * ld_mixed + c);
    for (int rb = 0; rb < n; rb += kPipe) {
      float nx[kPipe];  // the next rows' inputs load while these compute
#pragma unroll
      for (int k = 0; k < kPipe; ++k)
        if (rb + kPipe + k < n) nx[k] = in_value(mixed + size_t(r0 + rb + kPipe + k) * ld_mixed + c);
#pragma unroll
      for (int k = 0; k < kPipe; ++k) {
        const int r = rb + k;
        if (r < n) {
          out[size_t(r) * U * vd] = st.step(xv[k], ck);
          if (r + 1 == snap_local) st.store_window(ws, C, ck, c);
        }
      }
#pragma unroll
      for (int k = 0; k < kPipe; ++k) xv[k] = nx[k];
    }
    if (w_out) gdn_conv_advance(st, w_out, mixed, ld_mixed, C, ck, c, rows, r_step);
    return;
  }

  // Key head bx % nk of update bx / nk, and q's head bx where bx < nk (uniform across the block): dim i, normalised as
  // k_gdn_prep (4 warps, double-buffered partial sums: 1 barrier per kPipe rows, the same bits).
  __shared__ float sq[2][kPipe][4], sk[2][kPipe][4];
  const int lane = i & 31, warp = i >> 5;
  const bool dim = i < d.dk, with_q = bx < d.nk;
  const int cq = bx * d.dk + i, ckey = kd + bx * d.dk + i;
  const float inv_sq_dk = __frsqrt_rn(float(d.dk));
  GdnConvStream<CK> sq_st, sk_st;
  if (dim) {
    if (with_q) gdn_conv_start(sq_st, mixed, ld_mixed, conv_w, w, C, ck, cq, r0);
    gdn_conv_start(sk_st, mixed, ld_mixed, conv_w, w, C, ck, ckey, r0);
    if (snap_local == 0) {
      if (with_q) sq_st.store_window(ws, C, ck, cq);
      sk_st.store_window(ws, C, ck, ckey);
    }
  }
  float* qn = pseudo.qn_ptr(B) + size_t(r0) * U * kd + cq;                // the token's first row; q on its last
  float* kn = B + pseudo.o_kn() + size_t(r0) * U * kd + size_t(bx) * d.dk + i;  // row U r + bx / nk, head bx % nk
  float xq[kPipe] = {}, xk[kPipe] = {};
#pragma unroll
  for (int k = 0; k < kPipe; ++k)
    if (dim && k < n) {
      if (with_q) xq[k] = in_value(mixed + size_t(r0 + k) * ld_mixed + cq);
      xk[k] = in_value(mixed + size_t(r0 + k) * ld_mixed + ckey);
    }
  for (int rb = 0; rb < n; rb += kPipe) {
    float nq[kPipe] = {}, nk[kPipe] = {};
#pragma unroll
    for (int k = 0; k < kPipe; ++k)
      if (dim && rb + kPipe + k < n) {
        if (with_q) nq[k] = in_value(mixed + size_t(r0 + rb + kPipe + k) * ld_mixed + cq);
        nk[k] = in_value(mixed + size_t(r0 + rb + kPipe + k) * ld_mixed + ckey);
      }
    const int sb = (rb / kPipe) & 1;
#pragma unroll
    for (int k = 0; k < kPipe; ++k) {
      const int r = rb + k;
      if (r < n) {
        float q = 0.f, kv = 0.f;
        if (dim) {
          if (with_q) q = sq_st.step(xq[k], ck);
          kv = sk_st.step(xk[k], ck);
          if (r + 1 == snap_local) {
            if (with_q) sq_st.store_window(ws, C, ck, cq);
            sk_st.store_window(ws, C, ck, ckey);
          }
        }
        xq[k] = q;
        xk[k] = kv;
        const float wk = warp_sum(__fmul_rn(kv, kv));
        if (lane == 0) sk[sb][k][warp] = wk;
        if (with_q) {
          const float wq = warp_sum(__fmul_rn(q, q));
          if (lane == 0) sq[sb][k][warp] = wq;
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kPipe; ++k) {
      const int r = rb + k;
      if (dim && r < n) {
        const float ik = rsqrtf(((sk[sb][k][0] + sk[sb][k][2]) + (sk[sb][k][1] + sk[sb][k][3])) + 1e-6f);
        kn[size_t(r) * U * kd] = xk[k] * ik;
        if (with_q) {
          const float iq = rsqrtf(((sq[sb][k][0] + sq[sb][k][2]) + (sq[sb][k][1] + sq[sb][k][3])) + 1e-6f);
          float* qr = qn + size_t(r) * U * kd;
#pragma unroll
          for (int j = 0; j + 1 < U; ++j) qr[size_t(j) * kd] = 0.f;
          qr[size_t(U - 1) * kd] = xq[k] * iq * inv_sq_dk;
        }
      }
    }
#pragma unroll
    for (int k = 0; k < kPipe; ++k) xq[k] = nq[k], xk[k] = nk[k];
  }
  if (w_out && dim) {
    if (with_q) gdn_conv_advance(sq_st, w_out, mixed, ld_mixed, C, ck, cq, rows, r_step);
    gdn_conv_advance(sk_st, w_out, mixed, ld_mixed, C, ck, ckey, rows, r_step);
  }
}

// One block a pseudo-row p = u t + j (u: the token set's updates), block 128: its key, value and beta from the token
// set's same index, g token t's on j = 0 (else 0), q token t's on j = u - 1 (else 0).
__global__ void __launch_bounds__(128) k_gdp_spread(GdnBufs tok, GdnBufs pseudo) {
  pdl_trigger();
  const GdnDims d = pseudo.d;
  const int u = tok.d.updates, p = int(blockIdx.x), t = p / u, j = p - t * u;
  const int kd = d.nk * d.dk, vd = d.nv * d.dv;
  const float* T = tok.base;
  float* B = pseudo.base;
  const float* tk = T + tok.o_kn() + size_t(p) * kd;
  const float* tq = tok.qn_ptr(T) + size_t(t) * kd;
  float* k = B + pseudo.o_kn() + size_t(p) * kd;
  float* q = pseudo.qn_ptr(B) + size_t(p) * kd;
  for (int e = threadIdx.x; e < kd; e += blockDim.x) {
    k[e] = tk[e];
    q[e] = j == u - 1 ? tq[e] : 0.f;
  }
  const float* tv = T + tok.o_v() + size_t(p) * vd;
  float* v = B + pseudo.o_v() + size_t(p) * vd;
  for (int e = threadIdx.x; e < vd; e += blockDim.x) v[e] = tv[e];
  for (int e = threadIdx.x; e < d.nv; e += blockDim.x) {
    B[pseudo.o_beta() + size_t(p) * d.nv + e] = T[tok.o_beta() + size_t(p) * d.nv + e];
    B[pseudo.o_g() + size_t(p) * d.nv + e] = j == 0 ? T[tok.o_g() + size_t(t) * d.nv + e] : 0.f;
  }
}

}  // namespace

void gdp_conv_prep(const float* mixed, int ld_mixed, const float* b, const float* a, int ld_ba, const float* conv_w,
                   float* win, size_t win_stride, int win_sel, int win_out_sel, GdnDims d, GdnBufs pseudo,
                   const float* A_log, const float* dt_bias, const DevParams* P, int rows, cudaStream_t st,
                   int snap_sel, int snap_row) {
  constexpr int U = kGdpUpdates;
  if (rows <= 0) return;
  const int r_step = std::max(gdn_conv_prep_rows(rows), 8);  // >= ck - 1: only the first block reads the window
  if (snap_row < 0 || snap_row > rows) snap_sel = -1;
  const dim3 grid(U * d.nk + ceil_div(U * d.nv * d.dv, 128) + 1, ceil_div(rows, r_step));
  if (d.ck == 4)
    k_gdp_conv_prep<4, U><<<grid, 128, 0, st>>>(mixed, ld_mixed, b, a, ld_ba, conv_w, win, win_stride, win_sel,
                                                win_out_sel, d, pseudo, A_log, dt_bias, P, rows, r_step, snap_sel,
                                                snap_row);
  else
    k_gdp_conv_prep<0, U><<<grid, 128, 0, st>>>(mixed, ld_mixed, b, a, ld_ba, conv_w, win, win_stride, win_sel,
                                                win_out_sel, d, pseudo, A_log, dt_bias, P, rows, r_step, snap_sel,
                                                snap_row);
}

void gdp_spread(GdnBufs tok, GdnBufs pseudo, int rows, cudaStream_t st) {
  if (rows <= 0) return;
  k_gdp_spread<<<unsigned(rows) * unsigned(tok.d.updates), 128, 0, st>>>(tok, pseudo);
}

}  // namespace flyx::cuda
