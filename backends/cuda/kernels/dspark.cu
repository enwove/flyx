// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// DSpark speculative drafter kernels (Inkling-2): context tap mixing + RMSNorm, block init,
// block-uniform SWA/Full attention, and Markov RNN head steps.
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/kernels.cuh"

namespace flyx::cuda {
namespace {

constexpr int kMixCache = 10;  // 512 * 10 = 5120 floats cached in registers per row

struct PagedTapPtrs {
  const float* p[kMaxPagedTaps];
};

template <typename ReadTap>
__device__ __forceinline__ void dspark_ctx_mix_norm_impl(ReadTap read_tap, const float* __restrict__ mix,
                                                         const float* __restrict__ norm_w, float eps, int n_taps,
                                                         int r, int H, float* __restrict__ out) {
  pdl_trigger();
  const int tid = threadIdx.x;
  float* dst = out + size_t(r) * H;

  float mv[kMixCache];
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < kMixCache; ++u) {
    const int i = tid + u * 512;
    if (i < H) {
      float acc = 0.f;
      for (int t = 0; t < n_taps; ++t) acc = __fmaf_rn(mix[t], read_tap(t, i), acc);
      mv[u] = acc;
      ss = __fmaf_rn(acc, acc, ss);
    }
  }
  for (int i = tid + kMixCache * 512; i < H; i += 512) {
    float acc = 0.f;
    for (int t = 0; t < n_taps; ++t) acc = __fmaf_rn(mix[t], read_tap(t, i), acc);
    ss = __fmaf_rn(acc, acc, ss);
  }
  const float inv = rsqrtf(block_sum(ss) / float(H) + eps);
#pragma unroll
  for (int u = 0; u < kMixCache; ++u) {
    const int i = tid + u * 512;
    if (i < H) dst[i] = mv[u] * inv * norm_w[i];
  }
  for (int i = tid + kMixCache * 512; i < H; i += 512) {
    float acc = 0.f;
    for (int t = 0; t < n_taps; ++t) acc = __fmaf_rn(mix[t], read_tap(t, i), acc);
    dst[i] = acc * inv * norm_w[i];
  }
}

__global__ void __launch_bounds__(512) k_dspark_ctx_mix_norm(const float* __restrict__ feats, int ld_feats,
                                                             const float* __restrict__ mix,
                                                             const float* __restrict__ norm_w, float eps, int n_taps,
                                                             int H, float* __restrict__ out) {
  const int r = blockIdx.x;
  const float* fr = feats + size_t(r) * ld_feats;
  dspark_ctx_mix_norm_impl([&](int t, int i) { return fr[size_t(t) * H + i]; }, mix, norm_w, eps, n_taps, r, H, out);
}

__global__ void __launch_bounds__(512) k_dspark_ctx_mix_norm_taps(PagedTapPtrs taps, const float* __restrict__ mix,
                                                                  const float* __restrict__ norm_w, float eps,
                                                                  int n_taps, int H, float* __restrict__ out) {
  const int r = blockIdx.x;
  dspark_ctx_mix_norm_impl([&](int t, int i) { return taps.p[t][size_t(r) * H + i]; }, mix, norm_w, eps, n_taps, r, H,
                           out);
}

// A sequence's block row r (512 threads) into dst: row 0 the anchor's embedding through the token norm, with the
// sequence's last token (its anchor) and its Markov state (zeros); a later row its mask embedding.  One function for
// the kernel of one sequence's block and the kernel of several sequences' blocks.
__device__ __forceinline__ void dspark_prep_row(const DevParams* P, const float* __restrict__ anchor_emb,
                                                const float* __restrict__ tok_norm_w, float eps,
                                                const float* __restrict__ mask_embd, int H, float* __restrict__ dst,
                                                int* __restrict__ prev_out, float* __restrict__ state_out,
                                                int markov_rank, int r) {
  const int tid = threadIdx.x;
  if (r == 0) {
    float ss = 0.f;
    for (int i = tid; i < H; i += 512) {
      const float v = anchor_emb[i];
      ss = __fmaf_rn(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss) / float(H) + eps);
    for (int i = tid; i < H; i += 512) dst[i] = anchor_emb[i] * inv * tok_norm_w[i];
    if (tid == 0) *prev_out = P->anchor;
    for (int i = tid; i < markov_rank; i += 512) state_out[i] = 0.f;
  } else {
    const float* src = mask_embd + size_t(r - 1) * H;
    for (int i = tid; i < H; i += 512) dst[i] = src[i];
  }
}

__global__ void __launch_bounds__(512) k_dspark_prep_block(const DevParams* P, const float* __restrict__ anchor_emb,
                                                           const float* __restrict__ tok_norm_w, float eps,
                                                           const float* __restrict__ mask_embd, int B, int H,
                                                           float* __restrict__ dx, int* __restrict__ prev_out,
                                                           float* __restrict__ state_out, int markov_rank) {
  pdl_trigger();
  const int r = blockIdx.x;
  if (r < B)
    dspark_prep_row(P, anchor_emb, tok_norm_w, eps, mask_embd, H, dx + size_t(r) * H, prev_out, state_out, markov_rank,
                    r);
}

// The sequence a launch's row is of: the entries' rows lie one after the other.
__device__ __forceinline__ int block_seq_of(const DSparkBlockSeqs& seqs, int row) {
  int at = 0;
  while (at + 1 < seqs.n && row >= seqs.e[at].first + seqs.e[at].rows) ++at;
  return at;
}

// Launch row blockIdx.x of several sequences' blocks: the row of its sequence, from that sequence's anchor row (ld_emb
// apart), into its last token and Markov state (a row a sequence).
__global__ void __launch_bounds__(512) k_dspark_prep_block_seqs(DSparkBlockSeqs seqs,
                                                                const float* __restrict__ anchor_emb, int ld_emb,
                                                                const float* __restrict__ tok_norm_w, float eps,
                                                                const float* __restrict__ mask_embd, int H,
                                                                float* __restrict__ dx, int* __restrict__ prev_out,
                                                                float* __restrict__ state_out, int markov_rank) {
  pdl_trigger();
  const int r = blockIdx.x, at = block_seq_of(seqs, r);
  const DSparkBlockSeq& q = seqs.e[at];
  dspark_prep_row(q.P, anchor_emb + size_t(at) * ld_emb, tok_norm_w, eps, mask_embd, H, dx + size_t(r) * H,
                  prev_out + at, state_out + size_t(at) * markov_rank, markov_rank, r - q.first);
}

// Thread i: sequence i's anchor.
__global__ void k_dspark_anchors(DSparkBlockSeqs seqs, int* tokens) {
  pdl_trigger();
  if (int(threadIdx.x) < seqs.n) tokens[threadIdx.x] = seqs.e[threadIdx.x].P->anchor;
}

// attn_prep's arithmetic (kernels/attention.cu k_attn_prep, a head a block) for the block rows of several sequences:
// grid (nh + nkv, rows), block hd threads, head blockIdx.x (the q heads, then the k heads) of launch row blockIdx.y,
// which is row (blockIdx.y - first) of its sequence: normed, rotated to the sequence's position + that row, a q head
// into q_out, a k head and its v into the sequence's binary16 cache at that position (saturating: kv16_of).  The
// same operations in the same order as k_attn_prep's: its bits (test_dspark holds the two together).
__global__ void k_dspark_attn_prep_seqs(const float* qkv, int ld, int q_off, int k_off, int v_off,
                                        const float* q_norm, const float* k_norm, float norm_offset, float eps,
                                        double theta, int rot_dim, int nh, int nkv, int hd, DSparkBlockSeqs seqs,
                                        float* q_out, const double* rope) {
  pdl_trigger();
  extern __shared__ float sh[];
  const int r = blockIdx.y, d = threadIdx.x;
  const DSparkBlockSeq& q = seqs.e[block_seq_of(seqs, r)];
  const int pos = q.P->position + (r - q.first), slot = pos;
  const int half = rot_dim / 2;
  float* cs = sh + hd;
  if (d < half) {  // the pair's factor from rope_table, or its pow (a pair never registered)
    if (rope) rope_cs_inv(pos, rope[d], &cs[d], &cs[half + d]);
    else rope_cs(pos, d, rot_dim, theta, &cs[d], &cs[half + d]);
  }
  const int hidx = blockIdx.x;
  const bool is_q = hidx < nh;
  const int head = is_q ? hidx : hidx - nh;
  const float* src = qkv + size_t(r) * ld + (is_q ? q_off : k_off) + head * hd;
  const float* norm_w = is_q ? q_norm : k_norm;
  float nv = src[d];
  if (norm_w) {
    const float v = nv, nw = norm_w[d];
    const float inv = rsqrtf(block_sum(v * v) / hd + eps);
    nv = v * inv * (norm_offset + nw);
  } else {
    __syncthreads();
  }
  sh[d] = nv;
  __syncthreads();
  float out = nv;
  if (d < rot_dim) {
    const int i = d < half ? d : d - half;
    const float c = cs[i], s = cs[half + i];
    out = d < half ? __fmaf_rn(nv, c, -__fmul_rn(sh[d + half], s)) : __fmaf_rn(nv, c, __fmul_rn(sh[d - half], s));
  }
  if (is_q) {
    q_out[(size_t(r) * nh + head) * hd + d] = out;
  } else if (slot >= 0) {
    KvRef where;
    where.ring = q.ring;
    where.sink = q.sink;
    const int cell = where.slot_of(slot);  // a ring's slot
    const size_t at = (size_t(cell) * nkv + head) * hd + d;
    const float vv = qkv[size_t(r) * ld + v_off + head * hd + d];
    q.K[at] = kv16_of(out);
    q.V[at] = kv16_of(vv);
  }
}

// Block-uniform non-causal attention: every query in 0..B-1 attends to keys [first, base + B)
// where base = P->position and first = (window > 0 ? max(0, base - window + 1) : 0).
__device__ __forceinline__ int dspark_splits_used(int span, int max_splits) {
  return min(max_splits, max(1, (span + 63) / 64));
}

// A sequence's rows r0 .. r0 + RT - 1 (of its B, q and part from its first row) for head blockIdx.x and split
// blockIdx.y.  One function for the kernel of one sequence's rows and the kernel of several sequences' rows.
template <int HD, int RT>
__device__ __forceinline__ void dspark_attn_split_tile(const float* __restrict__ q, const kv16* __restrict__ Kc,
                                                       const kv16* __restrict__ Vc, int nh, int nkv, int B, int window,
                                                       int ring, float scale, const DevParams* P,
                                                       float* __restrict__ part, int splits, int r0) {
  constexpr int DPL = HD / 32;
  __shared__ float s_m[4][RT], s_l[4][RT];
  __shared__ float s_acc[4][RT][HD];
  const int h = blockIdx.x, sp = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int kvh = h / (nh / nkv);
  const int base = P->position;
  const int first = window > 0 ? max(0, base - window + 1) : 0;
  const int total = base + B;
  const int span = max(0, total - first);
  const int used = dspark_splits_used(span, splits);
  if (sp >= used) return;

  const int nrows = min(RT, B - r0);
  const int chunk = (span + used - 1) / used;
  const int ks = min(total, first + sp * chunk);
  const int ke = min(total, ks + chunk);

  float qv[RT][DPL], acc[RT][DPL], m[RT], l[RT];
#pragma unroll
  for (int i = 0; i < RT; ++i) {
    m[i] = -INFINITY;
    l[i] = 0.f;
#pragma unroll
    for (int e = 0; e < DPL; ++e) {
      acc[i][e] = 0.f;
      qv[i][e] = i < nrows ? q[(size_t(r0 + i) * nh + h) * HD + lane * DPL + e] : 0.f;
    }
  }

  for (int j = ks < ke ? ks + ((warp - ks) & 3) : ke; j < ke; j += 4) {
    const int cell = ring > 0 ? (j % ring) : j;
    const size_t at = (size_t(cell) * nkv + kvh) * HD + lane * DPL;
    float kf[DPL], vf[DPL];
    if constexpr (DPL == 4) {
      const uint2 kr = *reinterpret_cast<const uint2*>(Kc + at);
      const uint2 vr = *reinterpret_cast<const uint2*>(Vc + at);
      const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
      const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
      const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
      const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
      kf[0] = k0.x; kf[1] = k0.y; kf[2] = k1.x; kf[3] = k1.y;
      vf[0] = v0.x; vf[1] = v0.y; vf[2] = v1.x; vf[3] = v1.y;
    } else if constexpr (DPL == 8) {
      const uint4 kr = *reinterpret_cast<const uint4*>(Kc + at);
      const uint4 vr = *reinterpret_cast<const uint4*>(Vc + at);
      const uint32_t kwords[4] = {kr.x, kr.y, kr.z, kr.w};
      const uint32_t vwords[4] = {vr.x, vr.y, vr.z, vr.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 kf2 = __half22float2(*reinterpret_cast<const __half2*>(&kwords[q]));
        const float2 vf2 = __half22float2(*reinterpret_cast<const __half2*>(&vwords[q]));
        kf[2 * q] = kf2.x; kf[2 * q + 1] = kf2.y;
        vf[2 * q] = vf2.x; vf[2 * q + 1] = vf2.y;
      }
    } else {
#pragma unroll
      for (int e = 0; e < DPL; ++e) {
        kf[e] = __half2float(Kc[at + e]);
        vf[e] = __half2float(Vc[at + e]);
      }
    }
#pragma unroll
    for (int i = 0; i < RT; ++i) {
      if (i >= nrows) break;
      float d = 0.f;
#pragma unroll
      for (int e = 0; e < DPL; ++e) d = __fmaf_rn(qv[i][e], kf[e], d);
      const float s = warp_sum(d) * scale;
      const float nm = fmaxf(m[i], s);
      const float ew = m[i] == -INFINITY ? 0.f : __expf(m[i] - nm);
      const float w = __expf(s - nm);
      l[i] = l[i] * ew + w;
#pragma unroll
      for (int e = 0; e < DPL; ++e) acc[i][e] = acc[i][e] * ew + w * vf[e];
      m[i] = nm;
    }
  }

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
          const float f = __expf(s_m[w][i] - M);
          L += s_l[w][i] * f;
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
__global__ void __launch_bounds__(128) k_dspark_attn_split(const float* __restrict__ q, const kv16* __restrict__ Kc,
                                                           const kv16* __restrict__ Vc, int nh, int nkv, int B,
                                                           int window, int ring, float scale, const DevParams* P,
                                                           float* __restrict__ part, int splits) {
  pdl_trigger();
  dspark_attn_split_tile<HD, RT>(q, Kc, Vc, nh, nkv, B, window, ring, scale, P, part, splits, blockIdx.z * RT);
}

// Tile blockIdx.z of several sequences' rows (a sequence's tiles of RT rows after the sequence's before it): its
// sequence's rows over that sequence's cache and positions, q and part by the launch's rows.
template <int HD, int RT>
__global__ void __launch_bounds__(128) k_dspark_attn_split_seqs(const float* __restrict__ q, DSparkBlockSeqs seqs,
                                                                int nh, int nkv, float scale, float* __restrict__ part,
                                                                int splits) {
  pdl_trigger();
  int tile = blockIdx.z, at = 0;
  for (; at + 1 < seqs.n; ++at) {
    const int tiles = (seqs.e[at].rows + RT - 1) / RT;
    if (tile < tiles) break;
    tile -= tiles;
  }
  const DSparkBlockSeq& s = seqs.e[at];
  dspark_attn_split_tile<HD, RT>(q + size_t(s.first) * nh * HD, s.K, s.V, nh, nkv, s.rows, s.window, s.ring, scale, s.P,
                                 part + size_t(s.first) * nh * splits * (HD + 2), splits, tile * RT);
}

// Head blockIdx.x of launch row r, a row of a sequence of B rows.  One function for both kernels.
__device__ __forceinline__ void dspark_attn_combine_row(const float* __restrict__ part, int nh, int hd, int B,
                                                        int window, int splits, const DevParams* P,
                                                        float* __restrict__ out, int ld_out, int r) {
  const int h = blockIdx.x, d = threadIdx.x;
  const int base = P->position;
  const int first = window > 0 ? max(0, base - window + 1) : 0;
  const int used = dspark_splits_used(max(0, base + B - first), splits);
  const float* pr = part + (size_t(r) * nh + h) * splits * (hd + 2);
  float M = -INFINITY;
  for (int s = 0; s < used; ++s) M = fmaxf(M, pr[s * (hd + 2)]);
  float L = 0.f, A = 0.f;
  if (M != -INFINITY) {
    for (int s = 0; s < used; ++s) {
      const float ms = pr[s * (hd + 2)];
      if (ms == -INFINITY) continue;
      const float f = __expf(ms - M);
      L += pr[s * (hd + 2) + 1] * f;
      A = __fmaf_rn(pr[s * (hd + 2) + 2 + d], f, A);
    }
  }
  out[size_t(r) * ld_out + h * hd + d] = L > 0.f ? (A / L) : 0.f;
}

__global__ void k_dspark_attn_combine(const float* __restrict__ part, int nh, int hd, int B, int window, int splits,
                                      const DevParams* P, float* __restrict__ out, int ld_out) {
  pdl_trigger();
  dspark_attn_combine_row(part, nh, hd, B, window, splits, P, out, ld_out, blockIdx.y);
}

__global__ void k_dspark_attn_combine_seqs(const float* __restrict__ part, DSparkBlockSeqs seqs, int nh, int hd,
                                           int splits, float* __restrict__ out, int ld_out) {
  pdl_trigger();
  const int r = blockIdx.y;
  const DSparkBlockSeq& s = seqs.e[block_seq_of(seqs, r)];
  dspark_attn_combine_row(part, nh, hd, s.rows, s.window, splits, s.P, out, ld_out, r);
}

template <int HD>
void dispatch_dspark_attn(const float* q, const kv16* Kc, const kv16* Vc, int nh, int nkv, int B, int window, int ring,
                          float scale, const DevParams* P, float* out, int ld_out, float* partial, int splits,
                          const Launch& L) {
  const int eff = std::min(std::max(1, splits), kAttnCoresSplits);
  k_dspark_attn_split<HD, 4><<<dim3(nh, eff, ceil_div(B, 4)), 128, 0, L.st>>>(q, Kc, Vc, nh, nkv, B, window, ring,
                                                                               scale, P, partial, eff);
  k_dspark_attn_combine<<<dim3(nh, B), HD, 0, L.st>>>(partial, nh, HD, B, window, eff, P, out, ld_out);
}

template <int HD>
void dispatch_dspark_attn_seqs(const float* q, const DSparkBlockSeqs& seqs, int nh, int nkv, float scale, float* out,
                               int ld_out, float* partial, int splits, const Launch& L) {
  const int eff = std::min(std::max(1, splits), kAttnCoresSplits);
  int rows = 0, tiles = 0;
  for (int i = 0; i < seqs.n; ++i) rows += seqs.e[i].rows, tiles += ceil_div(seqs.e[i].rows, 4);
  k_dspark_attn_split_seqs<HD, 4><<<dim3(nh, eff, tiles), 128, 0, L.st>>>(q, seqs, nh, nkv, scale, partial, eff);
  k_dspark_attn_combine_seqs<<<dim3(nh, rows), HD, 0, L.st>>>(partial, seqs, nh, HD, eff, out, ld_out);
}

// Row blockIdx.y is sequence seqs.e[first + blockIdx.y]'s: its position and hidden ring.
__global__ void k_dspark_markov_pack(DSparkSeqs seqs, int first, const float* __restrict__ state,
                                     const float* __restrict__ w1_rows, const float* __restrict__ hidden, int Rk, int H,
                                     float* __restrict__ joint_out) {
  pdl_trigger();
  const int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  const int total = 2 * Rk + 2 * H;
  if (i >= total) return;
  float* out = joint_out + size_t(r) * total;
  if (i < Rk) {
    out[i] = state[size_t(r) * Rk + i];
  } else if (i < 2 * Rk) {
    if (w1_rows) out[i] = w1_rows[size_t(r) * Rk + (i - Rk)];
  } else if (i < 2 * Rk + H) {
    out[i] = hidden[size_t(r) * H + (i - 2 * Rk)];
  } else {
    const DSparkSeq& q = seqs.e[first + r];
    const int c = i - (2 * Rk + H);
    const int ctx = q.P->position;
    out[i] = (ctx > 0 && q.hring) ? q.hring[size_t((ctx - 1) % kHring) * H + c] : 0.f;
  }
}

// Row blockIdx.y: its joint row (3 Rk), state and Markov vector (Rk each).
__global__ void k_dspark_markov_gate(const float* __restrict__ joint_out, const float* __restrict__ joint_bias, int Rk,
                                     float* __restrict__ state, float* __restrict__ markov_out) {
  pdl_trigger();
  const int j = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (j >= Rk) return;
  const float* jo = joint_out + size_t(r) * 3 * Rk;
  float* st = state + size_t(r) * Rk;
  const float j0 = jo[j] + (joint_bias ? joint_bias[j] : 0.f);
  const float j1 = jo[Rk + j] + (joint_bias ? joint_bias[Rk + j] : 0.f);
  const float j2 = jo[2 * Rk + j] + (joint_bias ? joint_bias[2 * Rk + j] : 0.f);
  const float g = sigm(j0);
  const float c = tanhf(j1);
  st[j] = c + g * (st[j] - c);
  markov_out[size_t(r) * Rk + j] = tanhf(j2);
}

__global__ void k_dspark_combine_logits(const float* __restrict__ base, const float* __restrict__ bias,
                                        const float* __restrict__ w2_b, int V, float softcap,
                                        float* __restrict__ out) {
  pdl_trigger();
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= V) return;
  float z = base[v] + bias[v] + (w2_b ? w2_b[v] : 0.f);
  if (softcap > 0.f) z = softcap * tanhf(z / softcap);
  out[v] = z;
}

// Thread r: sequence seqs.e[first + r]'s step.
__global__ void k_dspark_pick_step(DSparkSeqs seqs, int first, int step, int* prev_tok) {
  pdl_trigger();
  const DSparkSeq& q = seqs.e[first + threadIdx.x];
  if (q.P->oracle_len > 0) {
    const int pos = q.P->position + 1 + step;
    const int tok = pos < q.P->oracle_len ? q.oracle[pos] : 0;
    q.drafts[step] = tok;
    prev_tok[threadIdx.x] = tok;
  } else {
    q.drafts[step] = prev_tok[threadIdx.x];
  }
}

}  // namespace

void dspark_ctx_mix_norm(const float* feats, int ld_feats, const float* mix, const float* norm_w, float eps, int n_taps,
                         int rows, int H, float* out, cudaStream_t st) {
  if (rows <= 0 || H <= 0) return;
  k_dspark_ctx_mix_norm<<<rows, 512, 0, st>>>(feats, ld_feats, mix, norm_w, eps, n_taps, H, out);
}

void dspark_ctx_mix_norm_taps(const float* const* taps, const float* mix, const float* norm_w, float eps, int n_taps,
                              int rows, int H, float* out, cudaStream_t st) {
  if (rows <= 0 || H <= 0) return;
  if (n_taps < 0 || n_taps > kMaxPagedTaps)
    throw std::runtime_error("dspark_ctx_mix_norm_taps: tap count out of range");
  PagedTapPtrs pt{};
  for (int t = 0; t < n_taps; ++t) pt.p[t] = taps[t];
  k_dspark_ctx_mix_norm_taps<<<rows, 512, 0, st>>>(pt, mix, norm_w, eps, n_taps, H, out);
}

void dspark_prep_block(const DevParams* P, const float* anchor_emb, const float* tok_norm_w, float eps,
                       const float* mask_embd, int B, int H, float* dx, int* prev_out, float* state_out,
                       int markov_rank, cudaStream_t st) {
  k_dspark_prep_block<<<B, 512, 0, st>>>(P, anchor_emb, tok_norm_w, eps, mask_embd, B, H, dx, prev_out, state_out,
                                         markov_rank);
}

namespace {

// The entries' rows one after the other from row 0, a row and more each: the rows of the launch.
int block_seqs_rows(const DSparkBlockSeqs& seqs, const char* what) {
  int rows = 0;
  bool ok = seqs.n >= 1 && seqs.n <= kDraftGroupSeqs;
  for (int i = 0; ok && i < seqs.n; ++i) {
    ok = seqs.e[i].first == rows && seqs.e[i].rows >= 1 && seqs.e[i].P;
    rows += seqs.e[i].rows;
  }
  if (!ok || rows > kDraftGroupRows)
    throw std::invalid_argument(std::string(what) + ": the sequences' rows of a launch");
  return rows;
}

}  // namespace

void dspark_prep_block_seqs(const DSparkBlockSeqs& seqs, const float* anchor_emb, int ld_emb, const float* tok_norm_w,
                            float eps, const float* mask_embd, int H, float* dx, int* prev_out, float* state_out,
                            int markov_rank, cudaStream_t st) {
  const int rows = block_seqs_rows(seqs, "dspark_prep_block_seqs");
  k_dspark_prep_block_seqs<<<rows, 512, 0, st>>>(seqs, anchor_emb, ld_emb, tok_norm_w, eps, mask_embd, H, dx, prev_out,
                                                 state_out, markov_rank);
}

void dspark_anchors(const DSparkBlockSeqs& seqs, int* tokens, cudaStream_t st) {
  (void)block_seqs_rows(seqs, "dspark_anchors");
  k_dspark_anchors<<<1, seqs.n, 0, st>>>(seqs, tokens);
}

void dspark_attn_prep_seqs(const float* qkv, int ld, int q_off, int k_off, int v_off, const float* q_norm,
                           const float* k_norm, float norm_offset, float eps, double theta, int nh, int nkv, int hd,
                           const DSparkBlockSeqs& seqs, float* q_out, cudaStream_t st) {
  const int rows = block_seqs_rows(seqs, "dspark_attn_prep_seqs");
  if (hd % 32 || hd > 1024) throw std::invalid_argument("dspark_attn_prep_seqs: a head of whole warps");
  for (int i = 0; i < seqs.n; ++i)
    if (!seqs.e[i].K || !seqs.e[i].V) throw std::invalid_argument("dspark_attn_prep_seqs: a sequence without a cache");
  const size_t shared = size_t(2 * hd) * sizeof(float);  // a head, and the rotary's factors over the whole head
  k_dspark_attn_prep_seqs<<<dim3(nh + nkv, rows), hd, shared, st>>>(qkv, ld, q_off, k_off, v_off, q_norm, k_norm,
                                                                   norm_offset, eps, theta, hd, nh, nkv, hd, seqs,
                                                                   q_out, rope_table(theta, hd));
}

void dspark_block_attention_seqs(const float* q, int nh, int nkv, int hd, const DSparkBlockSeqs& seqs, float scale,
                                 float* out, int ld_out, float* partial, int splits, const Launch& L) {
  (void)block_seqs_rows(seqs, "dspark_block_attention_seqs");
  switch (hd) {
    case 32: dispatch_dspark_attn_seqs<32>(q, seqs, nh, nkv, scale, out, ld_out, partial, splits, L); return;
    case 64: dispatch_dspark_attn_seqs<64>(q, seqs, nh, nkv, scale, out, ld_out, partial, splits, L); return;
    case 128: dispatch_dspark_attn_seqs<128>(q, seqs, nh, nkv, scale, out, ld_out, partial, splits, L); return;
    case 256: dispatch_dspark_attn_seqs<256>(q, seqs, nh, nkv, scale, out, ld_out, partial, splits, L); return;
    default: throw std::runtime_error("dspark_block_attention_seqs: unsupported head dim " + std::to_string(hd));
  }
}

void dspark_block_attention(const float* q, const kv16* Kc, const kv16* Vc, int nh, int nkv, int hd, int B, int window,
                            float scale, const DevParams* P, float* out, int ld_out, float* partial, int splits,
                            const Launch& L, int ring) {
  switch (hd) {
    case 32:
      dispatch_dspark_attn<32>(q, Kc, Vc, nh, nkv, B, window, ring, scale, P, out, ld_out, partial, splits, L);
      return;
    case 64:
      dispatch_dspark_attn<64>(q, Kc, Vc, nh, nkv, B, window, ring, scale, P, out, ld_out, partial, splits, L);
      return;
    case 128:
      dispatch_dspark_attn<128>(q, Kc, Vc, nh, nkv, B, window, ring, scale, P, out, ld_out, partial, splits, L);
      return;
    case 256:
      dispatch_dspark_attn<256>(q, Kc, Vc, nh, nkv, B, window, ring, scale, P, out, ld_out, partial, splits, L);
      return;
    default: throw std::runtime_error("dspark_block_attention: unsupported head dim " + std::to_string(hd));
  }
}

void dspark_markov_pack(const DSparkSeqs& seqs, int first, int rows, const float* state, const float* w1_rows,
                        const float* hidden, int Rk, int H, float* joint_out, cudaStream_t st) {
  if (rows < 1 || first < 0 || first + rows > kDraftGroupSeqs)
    throw std::invalid_argument("dspark_markov_pack: 1.." + std::to_string(kDraftGroupSeqs) + " sequences a launch");
  const int total = 2 * Rk + 2 * H;
  k_dspark_markov_pack<<<dim3(ceil_div(total, 256), rows), 256, 0, st>>>(seqs, first, state, w1_rows, hidden, Rk, H,
                                                                         joint_out);
}

void dspark_markov_gate(const float* joint_out, const float* joint_bias, int Rk, float* state, float* markov_out,
                        cudaStream_t st, int rows) {
  if (rows < 1) return;
  k_dspark_markov_gate<<<dim3(ceil_div(Rk, 256), rows), 256, 0, st>>>(joint_out, joint_bias, Rk, state, markov_out);
}

void dspark_combine_logits(const float* base, const float* bias, const float* w2_b, int V, float softcap, float* out,
                           cudaStream_t st) {
  k_dspark_combine_logits<<<ceil_div(V, 256), 256, 0, st>>>(base, bias, w2_b, V, softcap, out);
}

void dspark_pick_step(const DSparkSeqs& seqs, int first, int rows, int step, int* prev_tok, cudaStream_t st) {
  if (rows < 1 || first < 0 || first + rows > kDraftGroupSeqs)
    throw std::invalid_argument("dspark_pick_step: 1.." + std::to_string(kDraftGroupSeqs) + " sequences a launch");
  k_dspark_pick_step<<<1, rows, 0, st>>>(seqs, first, step, prev_tok);
}

}  // namespace flyx::cuda
