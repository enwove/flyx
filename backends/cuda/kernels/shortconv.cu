// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Causal depthwise ShortConv (with optional per-head dynamic taps), its windows' fold, and the sublayer boundary
// fused with the convolution before it.
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "backends/cuda/kernels/attn_res_row.cuh"
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/table_reach.cuh"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/rel_attention.cuh"
#include "backends/cuda/kernels/launchers/rows.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/shortconv.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/rel_seqs.cuh"

namespace flyx::cuda {
namespace {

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
      put_q8_groups<NORM == SublayerNorm::MoeQ8, U>(norm_o, r, warp, 16, v, in);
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
  SublayerVariant::Kernel kernel = nullptr;
  SublayerVariant::SeqsKernel seqs = nullptr;
  if (requested == 8) {
    kernel = k_shortconv_res_mix_norm<N, Q, U, 8>;
    seqs = k_shortconv_res_mix_norm_seqs<N, Q, U, 8>;
  }
#if FLYX_TUNE_CANDIDATES  // sc_cluster=4, which a release build refuses
  if (requested == 4) {
    kernel = k_shortconv_res_mix_norm<N, Q, U, 4>;
    seqs = k_shortconv_res_mix_norm_seqs<N, Q, U, 4>;
  }
#endif
  if (!kernel) return v;
  if (sublayer_cluster_fits(kernel, requested)) {
    v.cluster = requested;
    v.clustered = kernel;
  }
  if (sublayer_cluster_fits(seqs, requested)) {
    v.seqs_cluster = requested;
    v.seqs_clustered = seqs;
  }
  return v;
}

// Rows of more than 2,560 values (no released model's: Inkling-2-Mini's have 2,304) take 10 values a thread, kernels a
// release build (FLYX_TUNE_CANDIDATES off) leaves out (sublayer_fits): the separate kernels take them, the same bits.
using SublayerVariants = std::array<SublayerVariant, FLYX_TUNE_CANDIDATES ? 16 : 10>;

SublayerVariants make_sublayer_variants(int cl) {
  using N = SublayerNorm;
  return {sublayer_variant<N::None, 1, 1>(cl), sublayer_variant<N::None, 2, 1>(cl),
          sublayer_variant<N::None, 3, 1>(cl), sublayer_variant<N::None, 4, 1>(cl),
          sublayer_variant<N::F32, 1, 5>(cl), sublayer_variant<N::MoeQ8, 1, 5>(cl),
          sublayer_variant<N::AttnQ8, 1, 5>(cl), sublayer_variant<N::AttnQ8, 3, 5>(cl),
          sublayer_variant<N::AttnQ8Split, 1, 5>(cl), sublayer_variant<N::AttnQ8Split, 3, 5>(cl),
#if FLYX_TUNE_CANDIDATES
          sublayer_variant<N::F32, 1, 10>(cl), sublayer_variant<N::MoeQ8, 1, 10>(cl),
          sublayer_variant<N::AttnQ8, 1, 10>(cl), sublayer_variant<N::AttnQ8, 3, 10>(cl),
          sublayer_variant<N::AttnQ8Split, 1, 10>(cl), sublayer_variant<N::AttnQ8Split, 3, 10>(cl),
#endif
  };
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
// k_shortconv_fold_seqs' for its sequence (the same code in both kernels).  The window's value k after the fold is
// value j = nr + k of the old window followed by the round's rows: the old window's j where j < hist, else the
// round's row j - hist.  Every read comes before the first store (the window may be read and written in one slot),
// and the reads are issued together (P's fields with the layer's pointers, then each value from where it lies, held
// in registers): a few round trips to memory, not one a value.
__device__ __forceinline__ void shortconv_fold_block(const ShortConvLayer* __restrict__ layers, size_t win_stride,
                                                     size_t replay_stride, int in_sel, int out_sel, int replay_sel,
                                                     int channels, int conv, const DevParams* P, int rows,
                                                     const int* rows_dev, int skip_if_noop) {
  constexpr int kHeld = kMaxShortConv - 1;  // a window's values, conv - 1 at most
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  const ShortConvLayer L = layers[blockIdx.y];
  const int noop = P->noop, nr = rows_dev ? (*rows_dev + 1) : rows;
  const int in_slot = slot_of(P, in_sel), out_slot = slot_of(P, out_sel), rep_slot = replay_slot_of(P, replay_sel);
  if (skip_if_noop && noop) return;
  const int hist = conv - 1;
  const float* win_in = L.win + size_t(in_slot) * win_stride;
  float* win_out = L.win + size_t(out_slot) * win_stride;
  const float* rep = L.replay + size_t(rep_slot) * replay_stride;
  float v[kHeld];
#pragma unroll
  for (int k = 0; k < kHeld; ++k)
    if (k < hist) {
      const int j = nr + k;
      v[k] = j < hist ? win_in[size_t(j) * channels + c] : rep[size_t(j - hist) * channels + c];
    }
#pragma unroll
  for (int k = 0; k < kHeld; ++k)
    if (k < hist) win_out[size_t(k) * channels + c] = v[k];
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

}  // namespace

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

bool sublayer_fits(int H) { return H > 0 && H <= (FLYX_TUNE_CANDIDATES ? 5120 : 2560); }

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
  if (rows < 1 || rows > (L.round_rows ? FLYX_MAX_WIDE_ROWS : FLYX_MAX_ROWS) || !sublayer_fits(H))
    throw std::invalid_argument("shortconv_res_mix_norm: expects a round's rows of a width sublayer_fits takes");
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
  // one-block row (4: 4 blocks).  RTX PRO 6000 Blackwell Server Edition, `cuda_bench sublayer 1 12 300 0 SC_CLUSTER`
  // with SC_CLUSTER 8 / 4 / 1, a row without a norm: 5.6 / 5.8 / 8.0 us a visit.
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
  if (n_seqs > kRoundSeqs)
    throw std::invalid_argument("shortconv_fold_seqs: " + std::to_string(kRoundSeqs) + " sequences a launch at most");
  FoldSeqs t{};
  std::copy(seqs, seqs + n_seqs, t.e);
  k_shortconv_fold_seqs<<<dim3(ceil_div(channels, 256), n, n_seqs), 256, 0, st>>>(
      t, win_stride, replay_stride, in_sel, out_sel, replay_sel, channels, conv, int(skip_if_noop));
}

}  // namespace flyx::cuda
