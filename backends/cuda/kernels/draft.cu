// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Drafting kernels: MTP inputs and hidden ring, the DFlash2 grouped convs, selector walk and tree, context K/V.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/kernels.cuh"
#include "backends/cuda/kernels/norm.cuh"
#include "ops/draft/ref.h"
#include "ops/sampling/sampling.h"

namespace flyx::cuda {
namespace {

__global__ void k_grouped_conv(const float* x, int ldx, const float* delta, int ld_delta, const float* base, int H,
                               int taps, int group, float* y, int ldy, int accumulate) {
  pdl_trigger();
  const int r = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= H) return;
  const int G = H / group;
  float acc = 0.f;
  for (int t = 0; t < taps && t <= r; ++t)
    acc += (base[size_t(t) * H + c] + delta[size_t(r) * ld_delta + t * G + c / group]) * x[size_t(r - t) * ldx + c];
  float* dst = y + size_t(r) * ldy + c;
  *dst = accumulate ? *dst + acc : acc;
}

__global__ void k_grouped_conv_split(const float* x, int ldx, const float* delta, int ld_delta, const float* base,
                                     int H, int taps, int group, Out out) {
  const int r = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= H) return;
  const int G = H / group;
  pdl_wait();
  pdl_trigger();
  float acc = 0.f;
  for (int t = 0; t < taps && t <= r; ++t)
    acc += (base[size_t(t) * H + c] + delta[size_t(r) * ld_delta + t * G + c / group]) * x[size_t(r - t) * ldx + c];
  if (out.q8) {
    put_q8(out, r, c >> 5, acc);
  } else {
    const size_t at = size_t(r) * H + c;
    put(out, at, at, acc);
  }
}

// Fused DFlash2 post-attention / post-MLP accumulating grouped_conv + downstream RMSNorm (+ optional GEMM staging):
// updates residual y[r, :] += conv(x)[r, :] for all r in [0, rows), and for r in [norm_from, norm_from + norm_rows)
// computes RMSNorm in k_rmsnorm's exact 512-thread kNormCache + block512_sum order directly from registers (zero DRAM
// re-read of y), writing row out_r = r - norm_from to Out o (float32 norm_y, or split/q8 staging with optional o.also).
__global__ void __launch_bounds__(512, 2)
k_grouped_conv_add_rmsnorm(const float* x, int ldx, const float* delta, int ld_delta, const float* base, int H,
                           int taps, int group, float* y, int ldy, const float* norm_w, float norm_offset,
                           float norm_eps, int norm_from, int norm_rows, Out o, int ld_norm) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int G = H / group;
  float* yr = y + size_t(r) * ldy;
  const bool do_norm = r >= norm_from && r < norm_from + norm_rows;
  pdl_wait();
  pdl_trigger();
  float xv[kNormCache], wv[kNormCache];
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int c = tid + u * 512;
    if (c < H) {
      float acc = 0.f;
      for (int t = 0; t < taps && t <= r; ++t)
        acc += (base[size_t(t) * H + c] + delta[size_t(r) * ld_delta + t * G + c / group]) *
               x[size_t(r - t) * ldx + c];
      const float v = __fadd_rn(yr[c], acc);
      yr[c] = v;
      xv[u] = v;
      if (do_norm) {
        wv[u] = norm_w[c];
        ss = __fmaf_rn(v, v, ss);
      }
    }
  }
  for (int c = tid + kNormCache * 512; c < H; c += 512) {
    float acc = 0.f;
    for (int t = 0; t < taps && t <= r; ++t)
      acc += (base[size_t(t) * H + c] + delta[size_t(r) * ld_delta + t * G + c / group]) *
             x[size_t(r - t) * ldx + c];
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
      if (c < H) put_q8<false, true>(o, out_r, c >> 5, rms_value<true>(xv[u], inv, norm_offset, wv[u]));
    }
    for (int c = tid + kNormCache * 512; c < H; c += 512)
      put_q8<false, true>(o, out_r, c >> 5, rms_value<true>(yr[c], inv, norm_offset, norm_w[c]));
    return;
  }
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int c = tid + u * 512;
    if (c < H)
      put<true>(o, size_t(out_r) * ld_norm + c, size_t(out_r) * H + c,
                rms_value<true>(xv[u], inv, norm_offset, wv[u]));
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
        const int at_d = d < kRows - 1 ? d : kRows - 1;
        const float ca = calib ? fminf(fmaxf(calib->a[at_d], FLYX_TREE_SLOPE_MIN), FLYX_TREE_SLOPE_MAX) : 1.f;
        const float cb = calib ? fminf(fmaxf(calib->b[at_d], -FLYX_TREE_BIAS_MAX), FLYX_TREE_BIAS_MAX) : 0.f;
        const float lz = logf(z);
        for (int c = threadIdx.x; c < k; c += blockDim.x) {
          const float lq = score[c] - m - lz;
          float edge = -INFINITY;
          if (lq > -INFINITY) {  // tree_edge: log sigmoid(a x + b), x = logit(q) (q = 1: +inf, the edge 0)
            const float y = ca * (lq - log1pf(-expf(lq))) + cb;
            edge = y < 0.f ? y - log1pf(expf(y)) : -log1pf(expf(-y));
          }
          val[n * k + c] = edge;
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
            const int at_u = du < kRows - 1 ? du : kRows - 1;
            const float ca = calib ? fminf(fmaxf(calib->a[at_u], FLYX_TREE_SLOPE_MIN), FLYX_TREE_SLOPE_MAX) : 1.f;
            const float cb = calib ? fminf(fmaxf(calib->b[at_u], -FLYX_TREE_BIAS_MAX), FLYX_TREE_BIAS_MAX) : 0.f;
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
  if (threadIdx.x == 0) {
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
// k_draft_ctx_kv_seqs' for its sequence (the same code in both kernels).
__device__ __forceinline__ void draft_ctx_kv_block(const float* kv, int ld, const float* k_norms, float eps,
                                                   double theta, int nkv, int hd, const DevParams* P, int pos_sel,
                                                   int skip_if_noop, kv16* dK, kv16* dV, size_t layer_stride,
                                                   const double* rope, int ring, int r) {
  extern __shared__ float sh[];
  if (skip_if_noop && P->noop) return;
  const int layer = blockIdx.x / nkv, kh = blockIdx.x - layer * nkv, d = threadIdx.x;
  const int pos = (pos_sel == kPosStart ? P->start : P->position) + r;
  const float* row = kv + size_t(r) * ld + size_t(layer) * 2 * nkv * hd;
  const float v = row[kh * hd + d];
  const float inv = rsqrtf(block_sum(v * v) / hd + eps);
  const float nv = v * inv * k_norms[layer * hd + d];
  sh[d] = nv;
  __syncthreads();
  const int half = hd / 2, i = d < half ? d : d - half;
  float c, s;
  if (rope) rope_cs_inv(pos, rope[i], &c, &s);  // rope_table's factor, or its pow
  else rope_cs(pos, i, hd, theta, &c, &s);
  const float out = d < half ? nv * c - sh[d + half] * s : nv * c + sh[d - half] * s;
  const int cell = ring > 0 ? pos % ring : pos;
  const size_t at = size_t(layer) * layer_stride + (size_t(cell) * nkv + kh) * hd + d;
  dK[at] = kv16_of(out);
  dV[at] = kv16_of(row[nkv * hd + kh * hd + d]);
}

// grid (layers * nkv, rows); block hd.
__global__ void k_draft_ctx_kv(const float* kv, int ld, const float* k_norms, float eps, double theta, int nkv, int hd,
                               const DevParams* P, int pos_sel, int skip_if_noop, kv16* dK, kv16* dV,
                               size_t layer_stride, const double* rope, int ring) {
  pdl_trigger();
  draft_ctx_kv_block(kv, ld, k_norms, eps, theta, nkv, hd, P, pos_sel, skip_if_noop, dK, dV, layer_stride, rope, ring,
                     blockIdx.y);
}

// grid (layers * nkv, a sequence's rows at most, sequences); block hd.  Row blockIdx.y of sequence blockIdx.z.
__global__ void k_draft_ctx_kv_seqs(const __grid_constant__ CtxKvSeqs t, const float* kv, int ld,
                                    const float* k_norms, float eps, double theta, int nkv, int hd, int pos_sel,
                                    int skip_if_noop, const double* rope) {
  pdl_trigger();
  const CtxKvSeq& q = t.e[blockIdx.z];
  if (int(blockIdx.y) >= q.rows) return;
  draft_ctx_kv_block(kv + size_t(q.first) * ld, ld, k_norms, eps, theta, nkv, hd, q.P, pos_sel, skip_if_noop, q.dK,
                     q.dV, q.layer_stride, rope, q.ring, blockIdx.y);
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

__global__ void __launch_bounds__(kMtpThreads) k_mtp_gather(const DevParams* P, int pos_sel, int skip_if_noop,
                                                             const float* h0, const float* hring, const float* hn,
                                                             int ldh, const int* tokens, const bf16* E,
                                                             const float* emb, const float* we, const float* wh,
                                                             float offset, float eps, int H, float* cat) {
  pdl_trigger();
  if (skip_if_noop && P->noop) return;
  const int r = blockIdx.x;
  const int base = pos_sel == kPosStart ? P->start : P->position;
  const float* h = r > 0 ? hn + size_t(r - 1) * ldh
                 : h0    ? h0
                         : hring + size_t(((base - 1) % kHring + kHring) % kHring) * H;
  const bf16* e = E ? E + size_t(tokens[r]) * H : nullptr;
  const float* ef = e ? nullptr : emb + size_t(r) * H;
  mtp_gather_row(e, ef, h, we, wh, offset, eps, H, cat + size_t(r) * 2 * H);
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

// The hidden row 0 of mtp_gather reads (h0, else the ring's at base - 1) copied to out.
__global__ void k_pair_hidden(const DevParams* P, int pos_sel, const float* h0, const float* hring, int H, float* out) {
  pdl_trigger();
  const int base = pos_sel == kPosStart ? P->start : P->position;
  const float* h = h0 ? h0 : hring + size_t(((base - 1) % kHring + kHring) % kHring) * H;
  for (int c = threadIdx.x; c < H; c += blockDim.x) out[c] = h[c];
}

__global__ void k_mtp_oracle(const DevParams* P, const int* oracle, int step, int* mtok) {
  pdl_trigger();
  if (P->oracle_len <= 0) return;
  const int pos = P->position + 1 + step;
  mtok[step + 1] = pos < P->oracle_len ? oracle[pos] : 0;
}

__global__ void k_mtp_choose(const DevParams* P, const DevGen* G, const int* reply_count, const int* cand,
                             const float* val, int k, int vocab, int step, int* mtok) {
  pdl_trigger();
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

__global__ void k_given_drafts(const DevParams* P, const int* oracle, int width, int* drafts) {
  pdl_trigger();
  const int i = threadIdx.x;
  if (i >= width) return;
  const int pos = P->position + 1 + i;
  drafts[i] = pos < P->oracle_len ? oracle[pos] : 0;
}

__global__ void k_copy_ints(const int* src, int* dst, int n) {
  pdl_trigger();
  if (int(threadIdx.x) < n) dst[threadIdx.x] = src[threadIdx.x];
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

void mtp_oracle(const DevParams* P, const int* oracle, int step, int* mtok, cudaStream_t st) {
  k_mtp_oracle<<<1, 1, 0, st>>>(P, oracle, step, mtok);
}

void mtp_choose(const DevParams* P, const DevGen* G, const int* reply_count, const int* cand, const float* val, int k,
                int vocab, int step, int* mtok, cudaStream_t st) {
  if (k < 1 || k > ops::kMtpCands || k > vocab) throw std::runtime_error("mtp_choose: candidates out of range");
  k_mtp_choose<<<1, 1, 0, st>>>(P, G, reply_count, cand, val, k, vocab, step, mtok);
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

void grouped_conv(const float* x, int ldx, const float* delta, int ld_delta, const float* base, int H, int taps,
                  int group, float* y, int ldy, int rows, bool accumulate, cudaStream_t st) {
  k_grouped_conv<<<dim3(ceil_div(H, 256), rows), 256, 0, st>>>(x, ldx, delta, ld_delta, base, H, taps, group, y, ldy,
                                                               accumulate);
}

void grouped_conv_split(const float* x, int ldx, const float* delta, int ld_delta, const float* base, int H, int taps,
                        int group, int rows, const Launch& L, bool q8) {
  if (rows <= 0) return;
  if (q8 && H % 32 != 0) throw std::runtime_error("grouped_conv_split: q8 requires H % 32 == 0");
  const Out out = split_out(L, rows, H, q8);
  launch_dependent(k_grouped_conv_split, dim3(ceil_div(H, 256), rows), dim3(256), L, x, ldx, delta, ld_delta, base, H,
                   taps, group, out);
}

void grouped_conv_add_rmsnorm(const float* x, int ldx, const float* delta, int ld_delta, const float* base, int H,
                              int taps, int group, float* y, int ldy, int rows, const float* norm_w, float norm_offset,
                              float norm_eps, int norm_from, int norm_rows, float* norm_y, int ld_norm,
                              const Launch& L, bool stage, bool q8) {
  if (rows <= 0) return;
  if (stage && q8 && H % 32 != 0) throw std::runtime_error("grouped_conv_add_rmsnorm: q8 requires H % 32 == 0");
  if (stage && norm_y && ld_norm != H)
    throw std::runtime_error("grouped_conv_add_rmsnorm: staged norm_y requires ld_norm == H");
  Out o{norm_y, nullptr, nullptr, nullptr};
  if (stage && norm_rows > 0) {
    o = split_out(L, norm_rows, H, q8);
    o.also = norm_y;
  }
  launch_dependent(k_grouped_conv_add_rmsnorm, dim3(rows), dim3(512), L, x, ldx, delta, ld_delta, base, H, taps, group,
                   y, ldy, norm_w, norm_offset, norm_eps, norm_from, norm_rows, o, ld_norm);
}

void selector_walk(const DevParams* P, const int* cand, const float* unary, int k, const float* hid, int rank,
                   const bf16* pred, const bf16* succ, int width, const int* oracle, int* drafts, cudaStream_t st,
                   float softcap, int softcap_mode, const DevGen* G, float* prob_out, float* margin_out) {
  if (k < 1 || k > kWalkMax || width < 1 || width > FLYX_MAX_WIDE_ROWS)
    throw std::runtime_error("selector_walk: candidates or width out of range");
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
                   const flyx_tree_calibration* calib, float* prob_out, float* margin_out) {
  if (k < 1 || k > kWalkMax || width < 1 || width >= FLYX_MAX_ROWS)
    throw std::runtime_error("selector_tree: candidates or width out of range");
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

void draft_ctx_kv(const float* kv, int ld, const float* k_norms, float eps, double theta, int layers, int nkv, int hd,
                  int rows, const DevParams* P, int pos_sel, bool skip_if_noop, kv16* dK, kv16* dV,
                  size_t layer_stride, cudaStream_t st, int ring) {
  k_draft_ctx_kv<<<dim3(layers * nkv, rows), hd, hd * sizeof(float), st>>>(kv, ld, k_norms, eps, theta, nkv, hd, P,
                                                                            pos_sel, skip_if_noop, dK, dV,
                                                                            layer_stride, rope_table(theta, hd), ring);
}

void draft_ctx_kv_seqs(const CtxKvSeq* seqs, int n, const float* kv, int ld, const float* k_norms, float eps,
                       double theta, int layers, int nkv, int hd, int pos_sel, bool skip_if_noop, cudaStream_t st) {
  if (n < 1) return;
  if (n > kRoundSeqs)
    throw std::invalid_argument("draft_ctx_kv_seqs: " + std::to_string(kRoundSeqs) + " sequences a launch at most");
  CtxKvSeqs t{};
  std::copy(seqs, seqs + n, t.e);
  int rows = 0;
  for (int i = 0; i < n; ++i) rows = std::max(rows, t.e[i].rows);
  if (rows > 0)
    k_draft_ctx_kv_seqs<<<dim3(layers * nkv, rows, n), hd, hd * sizeof(float), st>>>(
        t, kv, ld, k_norms, eps, theta, nkv, hd, pos_sel, skip_if_noop, rope_table(theta, hd));
}

}  // namespace flyx::cuda
