// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The router of sparse MoE layers: a row's top-k experts and their weights, from its logits (rounds: moe_route,
// moe_route_counted) or from the rows themselves on the router's matrix (prompt passes: moe_route_pass,
// moe_route_pass256).
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/gemm_internal.h"
#include "backends/cuda/kernels/launchers/linear_f32.cuh"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/rows.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/moe_prefill_fast.cuh"
#include "backends/cuda/kernels/moe_tasks.cuh"
#include "backends/cuda/variants/prefill_shapes.h"

namespace flyx::cuda {

namespace {

constexpr int kRouteThreads = 128, kRouteTop = kMoeRouteMaxTopK;  // threads a row; the most experts a row takes

// ---- moe_route, situ_rows & moe_act_rows -------------------------------------------------
// A chosen expert's weight as every router kernel writes it: its probability times the row's norm, then times the
// expert's scale where the block has scales (Gemma 4's), in that order.
__device__ __forceinline__ float routed_weight(float prob, float norm, const float* expert_scale, int expert) {
  const float w = prob * norm;
  return expert_scale ? w * expert_scale[expert] : w;
}

// LOGIT_BIAS: the router's logit bias where it has one (gpt-oss: the router linear's own) added to each logit; the
// other instance reads the logits alone.  expert_scale [E] (null: none): each routed weight times its expert's scale
// (Gemma 4's).  SEL_LOGIT (moe_route's bias_on_logits): the selection's score the logit plus bias in place of the
// gated score plus bias; the weights the gated scores either way.
template <bool LOGIT_BIAS, bool SEL_LOGIT = false>
__global__ void __launch_bounds__(kRouteThreads) k_moe_route(const float* logits,
                                                             const float* __restrict__ bias, int E, int top_k,
                                                             int gating_sigmoid, int norm_weights, float norm_eps,
                                                             float route_scale, int* __restrict__ idx_out,
                                                             float* __restrict__ w_out,
                                                             const float* __restrict__ logit_bias,
                                                             const float* __restrict__ expert_scale) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x;
  const float* lr = logits + size_t(r) * E;
  auto lg = [&](int e) {
    if constexpr (LOGIT_BIAS) return lr[e] + (logit_bias ? logit_bias[e] : 0.f);
    else return lr[e];
  };
  extern __shared__ float sh[];  // probs[E], sel[E]
  float* probs = sh;
  float* sel = sh + E;
  __shared__ int s_top_i[kRouteTop];
  __shared__ float s_top_w[kRouteTop];
  __shared__ float s_norm;

  if (gating_sigmoid) {
    for (int e = tid; e < E; e += kRouteThreads) {
      const float p = sigm(lg(e));
      probs[e] = p;
      const float score = (SEL_LOGIT ? lg(e) : p) + (bias ? bias[e] : 0.f);
      sel[e] = fmaxf(score, -INFINITY);  // CUDA fmax maps a NaN score to the lower endpoint.
    }
  } else {
    float mx = -INFINITY;
    for (int e = tid; e < E; e += kRouteThreads) mx = fmaxf(mx, lg(e));
    mx = block_max(mx);
    float z = 0.f;
    for (int e = tid; e < E; e += kRouteThreads) {
      const float v = expf(lg(e) - mx);
      probs[e] = v;
      z += v;
    }
    z = block_sum(z);
    const float inv_z = 1.f / z;
    for (int e = tid; e < E; e += kRouteThreads) {
      const float p = probs[e] * inv_z;
      probs[e] = p;
      const float score = (SEL_LOGIT ? lg(e) : p) + (bias ? bias[e] : 0.f);
      sel[e] = fmaxf(score, -INFINITY);  // CUDA fmax maps a NaN score to the lower endpoint.
    }
  }
  __syncthreads();

  // The top_k best in order: a thread counts, for each of its experts, those better than it (score_better is a total
  // order, ties to the lower index), and an expert with fewer than top_k before it is the choice of that rank: what
  // choosing one best at a time gave, each behind two barriers, with two barriers for all of them (a round runs this
  // once a layer visit, and a launch lasts as long as its barriers).
  for (int e = tid; e < E; e += kRouteThreads) {
    const float v = sel[e];
    int before = 0;
    for (int j = 0; j < E; ++j) before += score_better(sel[j], j, v, e);
    if (before < top_k) {
      s_top_i[before] = e;
      s_top_w[before] = probs[e];
    }
  }
  __syncthreads();
  if (tid == 0) {
    float sum_w = 0.f;
    for (int k = 0; k < top_k; ++k) sum_w += s_top_w[k];
    s_norm = norm_weights ? (route_scale / (sum_w + norm_eps)) : route_scale;
  }
  __syncthreads();
  int* out_i = idx_out + size_t(r) * top_k;
  float* out_w = w_out + size_t(r) * top_k;
  for (int k = tid; k < top_k; k += kRouteThreads) {
    out_i[k] = s_top_i[k];
    out_w[k] = routed_weight(s_top_w[k], s_norm, expert_scale, s_top_i[k]);
  }
}

// Fast 1-pass routing for E <= 512 (1..16 warps, 1 thread per expert): exact register bitonic sort per warp
// (descending by score_better) followed by a warp-0 nw-way merge over top_k.  Preserves exact tie-breaking,
// NaN ordering (valid experts use id < E, sentinels use id >= E), and Gate 4 row independence.  expert_scale as
// k_moe_route's (routed_weight).  SEL_LOGIT: k_moe_route's.
template <bool SEL_LOGIT = false>
__global__ void __launch_bounds__(512)
    k_moe_route_512(const float* logits, const float* __restrict__ bias, int E, int top_k, int gating_sigmoid,
                    int norm_weights, float norm_eps, float route_scale, int* __restrict__ idx_out,
                    float* __restrict__ w_out, uint32_t* __restrict__ route_counts = nullptr,
                    const float* __restrict__ expert_scale = nullptr) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.x, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
  const bool valid = tid < E;
  const float* lr = logits + size_t(r) * E;

  __shared__ float s_mx[16], s_z[16];
  __shared__ float s_v[16][32], s_p[16][32];
  __shared__ int s_id[16][32];
  __shared__ int s_top_i[kRouteTop];
  __shared__ float s_top_w[kRouteTop];

  float p, v;
  if (gating_sigmoid) {
    p = valid ? sigm(lr[tid]) : 0.f;
    const float score = valid ? ((SEL_LOGIT ? lr[tid] : p) + (bias ? bias[tid] : 0.f)) : -INFINITY;
    v = valid ? fmaxf(score, -INFINITY) : -INFINITY;
  } else {
    const float raw = valid ? lr[tid] : -INFINITY;
    float wmx = fmaxf(-INFINITY, raw);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) wmx = fmaxf(wmx, __shfl_xor_sync(0xffffffffu, wmx, o));
    if (lane == 0) s_mx[warp] = wmx;
    __syncthreads();
    float mx = lane < nw ? s_mx[lane] : -INFINITY;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float ex = valid ? expf(raw - mx) : 0.f;
    // Match k_moe_route's exact 128-thread strided accumulation and 4-warp block_sum order so softmax gating
    // is bit-for-bit identical to k_moe_route across all E <= 512.
    s_p[warp][lane] = ex;
    __syncthreads();
    if (tid < kRouteThreads) {
      float zt = 0.f;
      for (int e = tid; e < E; e += kRouteThreads) zt += s_p[e >> 5][e & 31];
      zt = warp_sum(zt);
      if (lane == 0) s_z[warp] = zt;
    }
    __syncthreads();
    if (warp == 0) {
      const int active_w = nw < 4 ? nw : 4;
      float t = lane < active_w ? s_z[lane] : 0.f;
      t = warp_sum(t);
      if (lane == 0) s_z[0] = t;
    }
    __syncthreads();
    const float z = s_z[0];
    p = valid ? (ex * (1.f / z)) : 0.f;
    const float score = valid ? ((SEL_LOGIT ? raw : p) + (bias ? bias[tid] : 0.f)) : -INFINITY;
    v = valid ? fmaxf(score, -INFINITY) : -INFINITY;
  }

  int id = valid ? tid : (E + tid);
  // 32-lane warp bitonic sort descending by score_better (lane 0 = best).
#pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
    const bool dir = (lane & size) == 0;
#pragma unroll
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, stride);
      const int oid = __shfl_xor_sync(0xffffffffu, id, stride);
      const float op = __shfl_xor_sync(0xffffffffu, p, stride);
      const bool want_better = (((lane & stride) == 0) == dir);
      if (want_better == score_better(ov, oid, v, id)) {
        v = ov;
        id = oid;
        p = op;
      }
    }
  }

  s_v[warp][lane] = v;
  s_id[warp][lane] = id;
  s_p[warp][lane] = p;
  __syncthreads();

  if (warp == 0) {
    float cv = lane < nw ? s_v[lane][0] : -INFINITY;
    int cid = lane < nw ? s_id[lane][0] : (E + 1024 + lane);
    float cp = lane < nw ? s_p[lane][0] : 0.f;
    int next = 1;
    float sum_w = 0.f;
    for (int k = 0; k < top_k; ++k) {
      float bv = cv, bp = cp;
      int bid = cid, bsrc = lane;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oid = __shfl_xor_sync(0xffffffffu, bid, o);
        const float op = __shfl_xor_sync(0xffffffffu, bp, o);
        const int osrc = __shfl_xor_sync(0xffffffffu, bsrc, o);
        if (score_better(ov, oid, bv, bid)) {
          bv = ov;
          bid = oid;
          bp = op;
          bsrc = osrc;
        }
      }
      if (lane == 0) {
        s_top_i[k] = bid;
        s_top_w[k] = bp;
        sum_w += bp;
      }
      if (lane == bsrc && lane < nw) {
        // Slot zero is already in the head. Load from the next unread slot before advancing it.
        // CUDA 13.0 ptxas for sm_90 can advance a pre-incremented shared-load index twice.
        if (next < 32) {
          cv = s_v[lane][next];
          cid = s_id[lane][next];
          cp = s_p[lane][next];
          ++next;
        } else {
          cv = -INFINITY;
          cid = E + 1024 + lane;
          cp = 0.f;
        }
      }
    }
    const float norm = norm_weights ? (route_scale / (__shfl_sync(0xffffffffu, sum_w, 0) + norm_eps)) : route_scale;
    __syncwarp();
    int* out_i = idx_out + size_t(r) * top_k;
    float* out_w = w_out + size_t(r) * top_k;
    for (int k = lane; k < top_k; k += 32) {
      const int id = s_top_i[k];
      out_i[k] = id;
      out_w[k] = routed_weight(s_top_w[k], norm, expert_scale, id);
      if (route_counts && unsigned(id) < unsigned(E)) saturating_add(route_counts + id, 1u);
    }
  }
}

// A routing score's key: the larger score the larger key, scores score_better finds equal one key (-0's that of +0).
// Never a NaN's: the routers' scores are fmaxf(score, -inf), which maps a NaN to -inf.
__device__ __forceinline__ unsigned score_key(float v) {
  const unsigned b = __float_as_uint(v) == 0x80000000u ? 0u : __float_as_uint(v);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Entries A and B in score_better's order of the scores the keys stand for: the larger key first, of equal keys the
// lower id.
template <int A, int B>
__device__ __forceinline__ void order_best_first(unsigned (&key)[8], int (&id)[8], float (&v)[8]) {
  if (key[B] > key[A] || (key[B] == key[A] && id[B] < id[A])) {
    const unsigned k = key[A];
    key[A] = key[B];
    key[B] = k;
    const int i = id[A];
    id[A] = id[B];
    id[B] = i;
    const float x = v[A];
    v[A] = v[B];
    v[B] = x;
  }
}

// A lane's eight entries best first (order_best_first's order), Batcher's odd-even merge network of 19 exchanges.
__device__ __forceinline__ void sort8_best_first(unsigned (&key)[8], int (&id)[8], float (&v)[8]) {
  order_best_first<0, 1>(key, id, v);
  order_best_first<2, 3>(key, id, v);
  order_best_first<4, 5>(key, id, v);
  order_best_first<6, 7>(key, id, v);
  order_best_first<0, 2>(key, id, v);
  order_best_first<1, 3>(key, id, v);
  order_best_first<4, 6>(key, id, v);
  order_best_first<5, 7>(key, id, v);
  order_best_first<1, 2>(key, id, v);
  order_best_first<5, 6>(key, id, v);
  order_best_first<0, 4>(key, id, v);
  order_best_first<1, 5>(key, id, v);
  order_best_first<2, 6>(key, id, v);
  order_best_first<3, 7>(key, id, v);
  order_best_first<2, 4>(key, id, v);
  order_best_first<3, 5>(key, id, v);
  order_best_first<1, 2>(key, id, v);
  order_best_first<3, 4>(key, id, v);
  order_best_first<5, 6>(key, id, v);
}

// Single-warp top-k routing for 1 <= E <= 256, 1 <= top_k <= 16 (8 experts per lane in registers, zero __syncthreads):
// matches k_moe_route's 128-thread strided accumulation and 4-warp block_sum order `(w0 + w2) + (w1 + w3)` bit-for-bit.
// When GROUP is true, also records each pair's expert into shared memory (s_eidx, cnt) for fused task grouping.
// route_counts (or null): each pair's expert's count one up, saturating, from seen[e], what the count held when read.
template <bool GROUP>
__device__ __forceinline__ void route_warp256(const float* logits, const float* __restrict__ bias, int r, int E,
                                              int top_k, int gating_sigmoid, int norm_weights, float norm_eps,
                                              float route_scale, int* __restrict__ idx_out, float* __restrict__ w_out,
                                              uint32_t* __restrict__ route_counts, const unsigned* seen, int* cnt,
                                              int* s_eidx, const float* __restrict__ expert_scale) {
  constexpr int kNone = 0x7fffffff;
  const int lane = threadIdx.x & 31;
  const float* lr = logits + size_t(r) * E;
  float raw[8], prob[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int e = lane + 32 * j;
    raw[j] = e < E ? lr[e] : -INFINITY;
  }
  if (gating_sigmoid) {
#pragma unroll
    for (int j = 0; j < 8; ++j) prob[j] = (lane + 32 * j < E) ? sigm(raw[j]) : 0.f;
  } else {
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      if (lane + 32 * j < E) mx = fmaxf(mx, raw[j]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float ex[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) ex[j] = (lane + 32 * j < E) ? expf(raw[j] - mx) : 0.f;
    // Match k_moe_route's 128-thread strided accumulation (warps 0..3 hold j=0+4, 1+5, 2+6, 3+7) + block_sum tree.
    const float z0 = warp_sum(ex[0] + ex[4]);
    const float z1 = warp_sum(ex[1] + ex[5]);
    const float z2 = warp_sum(ex[2] + ex[6]);
    const float z3 = warp_sum(ex[3] + ex[7]);
    const float inv_z = 1.f / ((z0 + z2) + (z1 + z3));
#pragma unroll
    for (int j = 0; j < 8; ++j) prob[j] = (lane + 32 * j < E) ? (ex[j] * inv_z) : 0.f;
  }
  // The top_k best in score_better's order: each lane's experts sorted best first once, then for each rank the best of
  // the lanes' first ones, the largest score_key and among its equals the lowest id (two warp reductions), whose lane
  // moves on to its next.  An expert past E keys 0, below every expert's score (-inf's key is 0x007fffff), so the
  // top_k <= E best are experts.
  unsigned key[8];
  int id[8];
  float pr[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int e = lane + 32 * j;
    key[j] = e < E ? score_key(fmaxf(prob[j] + (bias ? bias[e] : 0.f), -INFINITY)) : 0u;
    id[j] = e;
    pr[j] = prob[j];
  }
  sort8_best_first(key, id, pr);
  float sum_w = 0.f, my_w = 0.f;
  int my_i = 0;
  for (int k = 0; k < top_k; ++k) {
    const unsigned best = __reduce_max_sync(0xffffffffu, key[0]);
    const int wid = int(__reduce_min_sync(0xffffffffu, key[0] == best ? unsigned(id[0]) : unsigned(kNone)));
    const int from = wid & 31;  // expert e is lane e % 32's
    const float wp = __shfl_sync(0xffffffffu, pr[0], from);
    if (lane == from) {
#pragma unroll
      for (int j = 0; j < 7; ++j) {
        key[j] = key[j + 1];
        id[j] = id[j + 1];
        pr[j] = pr[j + 1];
      }
      key[7] = 0u;
      id[7] = kNone;
    }
    sum_w += wp;
    if (lane == k) {
      my_i = wid;
      my_w = wp;
    }
  }
  const float norm = norm_weights ? (route_scale / (sum_w + norm_eps)) : route_scale;
  if (lane < top_k) {
    const int pid = r * top_k + lane;
    idx_out[pid] = my_i;
    w_out[pid] = routed_weight(my_w, norm, expert_scale, my_i);
    if (route_counts && unsigned(my_i) < unsigned(E)) saturating_add_from(route_counts + my_i, 1u, seen[my_i]);
    if constexpr (GROUP) {
      s_eidx[pid] = my_i;
      atomicAdd(&cnt[my_i], 1);
    }
  }
}

__global__ void __launch_bounds__(32)
    k_moe_route_warp256(const float* logits, const float* __restrict__ bias, int E, int top_k, int gating_sigmoid,
                        int norm_weights, float norm_eps, float route_scale, int* __restrict__ idx_out,
                        float* __restrict__ w_out, uint32_t* __restrict__ route_counts,
                        const float* __restrict__ expert_scale) {
  __shared__ unsigned seen[256];  // the experts' counts, read while the router runs
  pdl_trigger();
  if (route_counts)
    for (int e = threadIdx.x; e < E; e += 32) seen[e] = __ldcg(route_counts + e);
  __syncwarp();
  pdl_wait();
  route_warp256<false>(logits, bias, int(blockIdx.x), E, top_k, gating_sigmoid, norm_weights, norm_eps, route_scale,
                       idx_out, w_out, route_counts, seen, nullptr, nullptr, expert_scale);
}

// k_moe_route's choice for one row of E <= 32 experts, lane e holding expert e's logit (every lane of the warp calls
// it): its softmax's sum is block_sum's there (warp 0 held every value, the other warps zeros), its ranks the same
// count, its weights the same sum in rank order: the same experts and weights.
__device__ __forceinline__ void route_warp(float logit, int E, const float* logit_bias, const float* bias, int top_k,
                                           int gating_sigmoid, int norm_weights, float norm_eps, float route_scale,
                                           int* out_i, float* out_w) {
  const int lane = threadIdx.x & 31;
  const bool on = lane < E;
  const float lg = on ? logit + (logit_bias ? logit_bias[lane] : 0.f) : 0.f;
  float prob = 0.f, sel = -INFINITY;
  if (gating_sigmoid) {
    if (on) prob = sigm(lg);
  } else {
    float mx = on ? fmaxf(-INFINITY, lg) : -INFINITY;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const float v = on ? expf(lg - mx) : 0.f;
    prob = v * (1.f / warp_sum(v));
  }
  if (on) sel = fmaxf(prob + (bias ? bias[lane] : 0.f), -INFINITY);  // k_moe_route's: a NaN score the lower endpoint
  int before = 0;
  for (int j = 0; j < E; ++j) {
    const float sj = __shfl_sync(0xffffffffu, sel, j);
    before += (j != lane && score_better(sj, j, sel, lane)) ? 1 : 0;
  }
  float sum_w = 0.f, my_w = 0.f;
  int my_i = 0;
  for (int k = 0; k < top_k; ++k) {
    const unsigned m = __ballot_sync(0xffffffffu, on && before == k);
    const int e = m ? __ffs(int(m)) - 1 : 0;
    const float wk = __shfl_sync(0xffffffffu, prob, e);
    sum_w += wk;
    if (lane == k) my_i = e, my_w = wk;
  }
  const float s_norm = norm_weights ? (route_scale / (sum_w + norm_eps)) : route_scale;
  if (lane < top_k) {
    out_i[lane] = my_i;
    out_w[lane] = my_w * s_norm;
  }
}

// A prefill pass's router (exact float32 or bf16 weights, E <= 32 experts) and its routing in one launch.  The logits
// as linear_f32_pass (linear_f32.cu) sums them: a lane an expert, warp p of 8 over K's 8-element chunks p, p + 8, ...
// in K's order, the 8 warps' sums then added in order (the same bits); TR rows a block, which take each weight once,
// staged in shared memory KS floats of a row at a time in coalesced 16-byte copies, kRoutePassStages of them in flight
// (PREF: a warp's weights of the next step loaded during this one).  Then a warp a row chooses as k_moe_route does
// (route_warp).  RTX PRO 6000, gpt-oss-20b's router (bf16 values) on a pass's 8192 rows: 197 us of k_linear_f32_pass
// and 11 of k_moe_route -> 100 us (16 rows, steps of 128; 74 us with the rows in L2 alone, where 8 or 32 rows a block,
// steps of 64 or 256, 4 stages, weights loaded ahead, or a lane 4 experts x 4 rows took 77-147 us).  A short pass (38
// rows: 3 blocks waiting on each step's weights): 4 rows a block, steps of 256, weights ahead.
constexpr int kRoutePassStages = 3;
template <int TR, int KS>
constexpr size_t route_pass_smem() {
  return std::max(size_t(kRoutePassStages) * TR * KS, size_t(8) * TR * 32) * sizeof(float);
}
__device__ __forceinline__ void route_w8(const float* w, int k, float (&out)[8]) {
  const float4 a = __ldg(reinterpret_cast<const float4*>(w + k)), b = __ldg(reinterpret_cast<const float4*>(w + k + 4));
  out[0] = a.x, out[1] = a.y, out[2] = a.z, out[3] = a.w, out[4] = b.x, out[5] = b.y, out[6] = b.z, out[7] = b.w;
}
__device__ __forceinline__ void route_w8(const bf16* w, int k, float (&out)[8]) {
  unpack8(__ldg(reinterpret_cast<const uint4*>(w + k)), out);
}
template <typename Weight, int TR, int KS, bool PREF>
__global__ void __launch_bounds__(256)
    k_moe_route_pass(const float* x, int ldx, const Weight* __restrict__ W, int E, int K, int rows,
                     const float* __restrict__ logit_bias, const float* __restrict__ bias, int top_k,
                     int gating_sigmoid, int norm_weights, float norm_eps, float route_scale, int* __restrict__ idx_out,
                     float* __restrict__ w_out) {
  pdl_trigger();
  extern __shared__ __align__(16) float sx[];  // [kRoutePassStages][TR][KS]
  constexpr int kTile = TR * KS, kChunks = KS / 64;  // a warp's chunks of a step: p, p + 8, ...
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, r0 = int(blockIdx.x) * TR;
  const Weight* w = W + size_t(min(lane, E - 1)) * K;
  const int steps = (K + KS - 1) / KS;
  auto stage = [&](int s) {
    if (s < steps) {
      float* dst = sx + (s % kRoutePassStages) * kTile;
      const int k0 = s * KS, n = min(KS, K - k0);
      for (int i = threadIdx.x; i < kTile / 4; i += 256) {
        const int r = i / (KS / 4), c = 4 * (i % (KS / 4));
        const bool ok = c < n && r0 + r < rows;
        cp_async16(dst + r * KS + c, x + size_t(ok ? r0 + r : r0) * ldx + k0 + (ok ? c : 0), ok);
      }
    }
    cp_async_commit();
  };
  auto weights = [&](int s, float (&wv)[kChunks][8]) {  // this warp's weights of step s
    const int k0 = s * KS, n = min(KS, K - k0);
#pragma unroll
    for (int j = 0; j < kChunks; ++j)
      if (s < steps && 8 * (warp + 8 * j) < n) route_w8(w, k0 + 8 * (warp + 8 * j), wv[j]);
  };
  pdl_wait();
#pragma unroll
  for (int s = 0; s < kRoutePassStages - 1; ++s) stage(s);
  float acc[TR];
#pragma unroll
  for (int r = 0; r < TR; ++r) acc[r] = 0.f;
  float wv[kChunks][8], wn[kChunks][8];
  if (PREF) weights(0, wn);
  for (int s = 0; s < steps; ++s) {
    stage(s + kRoutePassStages - 1);  // into the buffer the step before read
    if (PREF) {
#pragma unroll
      for (int j = 0; j < kChunks; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) wv[j][e] = wn[j][e];
      weights(s + 1, wn);
    } else {
      weights(s, wv);  // while the step's rows land
    }
    cp_async_wait<kRoutePassStages - 1>();
    __syncthreads();
    const float* xs = sx + (s % kRoutePassStages) * kTile;
    const int n = min(KS, K - s * KS);
#pragma unroll
    for (int j = 0; j < kChunks; ++j) {
      const int c = 8 * (warp + 8 * j);
      if (c >= n) continue;
#pragma unroll
      for (int r = 0; r < TR; ++r) {
        const float4 a = *reinterpret_cast<const float4*>(xs + r * KS + c);
        const float4 b = *reinterpret_cast<const float4*>(xs + r * KS + c + 4);
        float t = acc[r];
        t = __fmaf_rn(wv[j][0], a.x, t), t = __fmaf_rn(wv[j][1], a.y, t), t = __fmaf_rn(wv[j][2], a.z, t);
        t = __fmaf_rn(wv[j][3], a.w, t), t = __fmaf_rn(wv[j][4], b.x, t), t = __fmaf_rn(wv[j][5], b.y, t);
        t = __fmaf_rn(wv[j][6], b.z, t), t = __fmaf_rn(wv[j][7], b.w, t);
        acc[r] = t;
      }
    }
    __syncthreads();  // the step's buffer read: the step after next loads into it
  }
  float* parts = sx;  // [8 warps][TR][32]: every copy landed and read
#pragma unroll
  for (int r = 0; r < TR; ++r) parts[(warp * TR + r) * 32 + lane] = acc[r];
  __syncthreads();
  for (int rr = warp; rr < TR && r0 + rr < rows; rr += 8) {
    float v = parts[rr * 32 + lane];
#pragma unroll
    for (int p = 1; p < 8; ++p) v += parts[(p * TR + rr) * 32 + lane];
    const size_t at = size_t(r0 + rr) * top_k;
    route_warp(v, E, logit_bias, bias, top_k, gating_sigmoid, norm_weights, norm_eps, route_scale, idx_out + at,
               w_out + at);
  }
}

// k_moe_route's choice for one row of 32 < E <= 128 experts, lane l holding experts l, l + 32, l + 64 and l + 96
// (every lane of the warp calls it): its softmax's sum is block_sum's over k_moe_route's 128 threads (thread e expert
// e: warp j's tree of experts 32 j .. 32 j + 31, then (w0 + w2) + (w1 + w3)); its choice of rank k the expert with k
// better ones (score_better, a total order), here the best one left k times over; its weights' sum in rank order.
__device__ __forceinline__ void route_warp4(const float (&logit)[4], int E, const float* logit_bias, const float* bias,
                                            int top_k, int gating_sigmoid, int norm_weights, float norm_eps,
                                            float route_scale, int* out_i, float* out_w) {
  constexpr int kNone = 0x7fffffff;
  const int lane = threadIdx.x & 31;
  float prob[4], sel[4];
  auto lg = [&](int j) { return logit[j] + (logit_bias ? logit_bias[lane + 32 * j] : 0.f); };
  if (gating_sigmoid) {
#pragma unroll
    for (int j = 0; j < 4; ++j) prob[j] = lane + 32 * j < E ? sigm(lg(j)) : 0.f;
  } else {
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (lane + 32 * j < E) mx = fmaxf(mx, lg(j));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = lane + 32 * j < E ? expf(lg(j) - mx) : 0.f;
    const float inv_z = 1.f / ((warp_sum(v[0]) + warp_sum(v[2])) + (warp_sum(v[1]) + warp_sum(v[3])));
#pragma unroll
    for (int j = 0; j < 4; ++j) prob[j] = v[j] * inv_z;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j)  // k_moe_route's scores: a NaN one the lower endpoint
    sel[j] = lane + 32 * j < E ? fmaxf(prob[j] + (bias ? bias[lane + 32 * j] : 0.f), -INFINITY) : 0.f;
  float sum_w = 0.f, my_w = 0.f;
  int my_i = 0;
  unsigned taken = 0u;  // bit j: expert lane + 32 j chosen
  for (int k = 0; k < top_k; ++k) {
    float bv = 0.f;
    int bi = kNone;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int e = lane + 32 * j;
      if (e < E && !((taken >> j) & 1u) && (bi == kNone || score_better(sel[j], e, bv, bi))) bv = sel[j], bi = e;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (oi != kNone && (bi == kNone || score_better(ov, oi, bv, bi))) bv = ov, bi = oi;
    }
    const int jb = bi >> 5;  // the choice of rank k: expert bi, lane bi & 31's
    const float pk = jb == 0 ? prob[0] : jb == 1 ? prob[1] : jb == 2 ? prob[2] : prob[3];
    const float wk = __shfl_sync(0xffffffffu, pk, bi & 31);
    if (lane == (bi & 31)) taken |= 1u << jb;
    sum_w += wk;
    if (lane == k) my_i = bi, my_w = wk;
  }
  const float s_norm = norm_weights ? (route_scale / (sum_w + norm_eps)) : route_scale;
  if (lane < top_k) {
    out_i[lane] = my_i;
    out_w[lane] = my_w * s_norm;
  }
}

// A prefill pass's router of 33 to 128 experts (exact float32 or bf16 weights) and its routing in one launch.  The
// logits as linear_f32_pass sums them, an expert's 8 partial sums (partial p: K's 8-element chunks p, p + 8, ..., 8
// FMAs a chunk in K's order) then added in order (the same bits): warp p of 8 partial p, lane l experts l, l + 32,
// l + 64, l + 96 (each weight read once a block, each row's values by the whole warp at once), for RT rows a block.
// Steps of 64 values of K (a chunk a warp): the rows (RT x 64 floats) and the 128 experts' weights
// (bf16 or float32 rows 16 bytes apart in banks: a quarter-warp's 8 experts in 32 banks) staged by cp.async NS - 1
// steps ahead; four rows at a time, each value of the chunk into its 16 sums before the next.  Then the 8 warps'
// partials through shared memory 8 rows at a time, added in order a thread an output, and a warp a row chooses as
// k_moe_route does (route_warp4).
template <typename Weight, int RT, int NS>
struct RoutePass128 {
  static constexpr int kWrow = 64 * int(sizeof(Weight)) + 16;  // a weight row of a stage, bytes
  static constexpr int kStage = RT * 64 * 4 + 128 * kWrow;
  static constexpr int kParts = 8 * 8 * 128 * 4;  // a round's partials: 8 warps, 8 rows
  static constexpr int kLogits = RT * 128 * 4;
  // the logits past the partials, within the stages where they have room
  static constexpr int kLogitsAt =
      NS * kStage >= kParts + kLogits ? kParts : (NS * kStage > kParts ? NS * kStage : kParts);
  static constexpr int kSmem = kLogitsAt + kLogits > NS * kStage ? kLogitsAt + kLogits : NS * kStage;
};
__device__ __forceinline__ void route_w8_smem(const unsigned char* p, float (&out)[8]) {  // 8 bf16 values
  unpack8(*reinterpret_cast<const uint4*>(p), out);
}
__device__ __forceinline__ void route_w8_smem_f32(const unsigned char* p, float (&out)[8]) {
  const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 16);
  out[0] = a.x, out[1] = a.y, out[2] = a.z, out[3] = a.w, out[4] = b.x, out[5] = b.y, out[6] = b.z, out[7] = b.w;
}
template <typename Weight, int RT, int NS>
__global__ void __launch_bounds__(256)
    k_moe_route_pass128(const float* x, int ldx, const Weight* __restrict__ W, int E, int K, int rows,
                        const float* __restrict__ logit_bias, const float* __restrict__ bias, int top_k,
                        int gating_sigmoid, int norm_weights, float norm_eps, float route_scale,
                        int* __restrict__ idx_out, float* __restrict__ w_out) {
  using C = RoutePass128<Weight, RT, NS>;
  constexpr int XST = RT * 64 * 4, WPIECES = 128 * 4 * int(sizeof(Weight));  // 16-byte copies of a step's weights
  static_assert(RT % 4 == 0, "four rows at a time");
  pdl_trigger();
  extern __shared__ __align__(16) unsigned char sm_route[];  // [NS] {rows [RT][64], weights [128][kWrow]}
  float* logits = reinterpret_cast<float*>(sm_route + C::kLogitsAt);
  const int tid = threadIdx.x, lane = tid & 31, p = tid >> 5, r0 = int(blockIdx.x) * RT;
  const int steps = (K + 63) / 64;
  auto stage = [&](int s) {
    if (s < steps) {
      unsigned char* st = sm_route + (s % NS) * C::kStage;
      const int k0 = s * 64, n = min(64, K - k0);
      for (int i = tid; i < RT * 16; i += 256) {  // the rows: 16 copies of 4 floats a row
        const int r = i >> 4, c = i & 15;
        const bool ok = 4 * c < n && r0 + r < rows;
        cp_async16(st + opaque(r) * 256 + 16 * c, x + size_t(ok ? r0 + r : r0) * ldx + k0 + (ok ? 4 * c : 0), ok);
      }
      constexpr int PER = int(16 / sizeof(Weight));  // values a copy
      for (int i = tid; i < WPIECES; i += 256) {
        const int e = i / (64 / PER), c = i % (64 / PER);
        const bool ok = PER * c < n && e < E;
        cp_async16(st + XST + opaque(e) * C::kWrow + 16 * c,
                   W + size_t(ok ? e : 0) * K + k0 + (ok ? PER * c : 0), ok);
      }
    }
    cp_async_commit();
  };
  pdl_wait();
#pragma unroll
  for (int s = 0; s < NS - 1; ++s) stage(s);
  float acc[RT][4];
#pragma unroll
  for (int r = 0; r < RT; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
  for (int s = 0; s < steps; ++s) {
    cp_async_wait<NS - 2>();
    __syncthreads();  // step s landed; step s - 1's buffer read by every warp
    stage(s + NS - 1);
    const int n = min(64, K - s * 64);
    if (8 * p >= n) continue;  // past K: this warp's chunk of the last step
    const unsigned char* st = sm_route + (s % NS) * C::kStage;
    float wv[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const unsigned char* wp = st + XST + (lane + 32 * j) * C::kWrow + 8 * int(sizeof(Weight)) * p;
      if constexpr (sizeof(Weight) == 2) route_w8_smem(wp, wv[j]);
      else route_w8_smem_f32(wp, wv[j]);
    }
    const float* xs = reinterpret_cast<const float*>(st) + 8 * p;
#pragma unroll
    for (int r = 0; r < RT; r += 4) {
      float xv[4][8];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 a = *reinterpret_cast<const float4*>(xs + 64 * (r + q));
        const float4 b = *reinterpret_cast<const float4*>(xs + 64 * (r + q) + 4);
        xv[q][0] = a.x, xv[q][1] = a.y, xv[q][2] = a.z, xv[q][3] = a.w;
        xv[q][4] = b.x, xv[q][5] = b.y, xv[q][6] = b.z, xv[q][7] = b.w;
      }
#pragma unroll
      for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int q = 0; q < 4; ++q)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[r + q][j] = __fmaf_rn(wv[j][i], xv[q][i], acc[r + q][j]);
    }
  }
  cp_async_wait<0>();
  // the logits, 8 rows at a time: warp p's partials over the stages, then an output's 8 in order (p = 0, 1, ..., 7)
  float* parts = reinterpret_cast<float*>(sm_route);  // [8][8][128]
#pragma unroll
  for (int q = 0; q < RT; q += 8) {
    __syncthreads();  // the stages (or the round before's partials) read
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if (q + r < RT)
#pragma unroll
        for (int j = 0; j < 4; ++j) parts[(p * 8 + r) * 128 + lane + 32 * j] = acc[q + r][j];
    __syncthreads();
    for (int o = tid; o < (RT - q < 8 ? RT - q : 8) * 128; o += 256) {
      float v = parts[o];
#pragma unroll
      for (int w = 1; w < 8; ++w) v += parts[w * 8 * 128 + o];
      logits[q * 128 + o] = v;
    }
  }
  __syncthreads();
  for (int rr = p; rr < RT && r0 + rr < rows; rr += 8) {
    const float lg[4] = {logits[rr * 128 + lane], logits[rr * 128 + lane + 32], logits[rr * 128 + lane + 64],
                         logits[rr * 128 + lane + 96]};
    const size_t at = size_t(r0 + rr) * top_k;
    route_warp4(lg, E, logit_bias, bias, top_k, gating_sigmoid, norm_weights, norm_eps, route_scale, idx_out + at,
                w_out + at);
  }
}

// k_moe_route's and k_moe_route_512's choice for one row of up to 32 J experts (J = 8: 129 to 256; J = 16: 257 to
// 512), lane l holding experts l + 32 j, j < J (every lane of the warp calls it): softmax's sum as their 128 threads
// take it (thread 32 w + l its experts 32 w + l + 128 m in order, which here are lane l's j = w + 4 m; a warp tree over
// each w, then (w0 + w2) + (w1 + w3)), the same sigmoid, selection scores, logit bias and tie-breaking (score_better),
// each rank chosen best first, weights summed in rank order.
template <int J>
__device__ __forceinline__ void route_warp_lanes(const float (&logit)[J], int E, const float* logit_bias,
                                                 const float* bias, int top_k, int gating_sigmoid, int norm_weights,
                                                 float norm_eps, float route_scale, int* out_i, float* out_w) {
  static_assert(J % 4 == 0 && J <= 32, "route_warp_lanes: 4 to 32 experts a lane, a multiple of 4");
  constexpr int kNone = 0x7fffffff;
  const int lane = threadIdx.x & 31;
  float prob[J], sel[J];
  if (gating_sigmoid) {
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const int e = lane + 32 * j;
      if (e < E) {
        const float lg = logit_bias ? logit[j] + logit_bias[e] : logit[j];
        const float p = sigm(lg);
        prob[j] = p;
        sel[j] = fmaxf(p + (bias ? bias[e] : 0.f), -INFINITY);
      } else {
        prob[j] = 0.f;
        sel[j] = -INFINITY;
      }
    }
  } else {
    float raw[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const int e = lane + 32 * j;
      raw[j] = e < E ? (logit_bias ? logit[j] + logit_bias[e] : logit[j]) : -INFINITY;
    }
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < J; ++j) mx = fmaxf(mx, raw[j]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float ex[J];
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const int e = lane + 32 * j;
      ex[j] = e < E ? expf(raw[j] - mx) : 0.f;
    }
    // k_moe_route_512's thread 32 w + lane: its experts e, e + 128, ... summed in order (the zeros past E add nothing)
    float part[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      part[w] = ex[w];
#pragma unroll
      for (int m = 1; m < J / 4; ++m) part[w] += ex[w + 4 * m];
    }
    const float s0 = warp_sum(part[0]);
    const float s1 = warp_sum(part[1]);
    const float s2 = warp_sum(part[2]);
    const float s3 = warp_sum(part[3]);
    const float inv_z = 1.f / ((s0 + s2) + (s1 + s3));
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const int e = lane + 32 * j;
      if (e < E) {
        const float p = ex[j] * inv_z;
        prob[j] = p;
        sel[j] = fmaxf(p + (bias ? bias[e] : 0.f), -INFINITY);
      } else {
        prob[j] = 0.f;
        sel[j] = -INFINITY;
      }
    }
  }
  float sum_w = 0.f, my_w = 0.f;
  int my_i = 0;
  unsigned taken = 0u;
  for (int k = 0; k < top_k; ++k) {
    float bv = 0.f;
    int bi = kNone;
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const int e = lane + 32 * j;
      if (e < E && !((taken >> j) & 1u) && (bi == kNone || score_better(sel[j], e, bv, bi))) bv = sel[j], bi = e;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (oi != kNone && (bi == kNone || score_better(ov, oi, bv, bi))) bv = ov, bi = oi;
    }
    const int jb = bi >> 5;
    float pk = prob[0];
#pragma unroll
    for (int j = 1; j < J; ++j) pk = (jb == j) ? prob[j] : pk;
    const float wk = __shfl_sync(0xffffffffu, pk, bi & 31);
    if (lane == (bi & 31)) taken |= 1u << jb;
    sum_w += wk;
    if (lane == k) my_i = bi, my_w = wk;
  }
  const float s_norm = norm_weights ? (route_scale / (sum_w + norm_eps)) : route_scale;
  if (lane < top_k) {
    out_i[lane] = my_i;
    out_w[lane] = my_w * s_norm;
  }
}

// A prefill pass's router of 129 to 512 experts (bf16 weights), through the bf16 tensor cores and its routing in the
// same launch: the logits as rows_to_bf16 then k_gemm_tc's bf16 MMA would sum them (x rounded once to bf16, two stages
// of K by cp.async for W and a float4 conversion for x, each stage swizzled so ldmatrix's eight rows hit eight bank
// groups), then the same memory holds the rows x E_MAX logits and a warp a row routes as k_moe_route_512 does.  For
// up to 256 experts, passes of 512 rows or more with K % 64 == 0 take the 64-row block (64 k values a stage, 512
// threads: 4 x 4 warps of 16 rows x 64 experts, 81,920 B shared memory, one block an SM: half the blocks and half the
// k steps, so half the L2 reads of W and half the barriers a block); shorter passes or K % 64 != 0 take the 32-row
// block of E_MAX = 256 (32 k values a stage, 256 threads: 2 x 4 warps, two blocks an SM, 36,864 B shared memory).
// 257 to 512 experts take the 32-row block of E_MAX = 512 (512 threads: 2 x 8 warps of the same 16 rows x 64 experts,
// 69,632 B shared memory, one block an SM).  All sum the same MMA sequence for each logit, the same bits.
constexpr int kRoute256Rows = 32, kRoute256Experts = 256, kRoute256BK = 32, kRoute256Stages = 2;
constexpr int kRoute512Experts = 512;
template <int E_MAX>
struct RoutePassStage {
  bf16 x[kRoute256Rows][kRoute256BK];
  bf16 w[E_MAX][kRoute256BK];
};
// the logits' row stride: padded from E_MAX so the float2 stores of the accumulator scatter spread over banks (the
// kernel's and the host's shared memory sizes both read it)
template <int E_MAX>
__host__ __device__ constexpr int route_pass_logit_ld() {
  return E_MAX + 4;
}
// host only (std::max): the namespace's kRoute256SmemBytes / kRoute512SmemBytes
template <int E_MAX>
constexpr size_t route_pass_smem_bytes() {
  return std::max(sizeof(RoutePassStage<E_MAX>) * kRoute256Stages,
                  size_t(kRoute256Rows) * route_pass_logit_ld<E_MAX>() * sizeof(float));
}
constexpr size_t kRoute256SmemBytes = route_pass_smem_bytes<kRoute256Experts>();
constexpr size_t kRoute512SmemBytes = route_pass_smem_bytes<kRoute512Experts>();
static_assert(kRoute256SmemBytes == 36864 && kRoute256SmemBytes <= 48 * 1024, "route256 shared memory");
static_assert(kRoute512SmemBytes == 69632, "route512 shared memory: past 48 KB, opted in");
// The 16-byte chunk c of a 32-bf16 row r lives at chunk c ^ ((r >> 1) & 3): the eight rows an ldmatrix phase reads
// land in eight different bank groups.
__device__ __forceinline__ int route256_swz(int r, int c) {
  return ((((c >> 3) ^ ((r >> 1) & 3)) & 3) << 3) | (c & 7);
}
// E_MAX threads (E_MAX / 32 warps: 2 x E_MAX / 64, 16 rows x 64 experts a warp): 256 two blocks an SM, 512 one.
template <int E_MAX>
__global__ void __launch_bounds__(E_MAX, 512 / E_MAX)
    k_moe_route_pass(const float* x, int ldx, const bf16* __restrict__ W, int E, int K, int rows,
                     const float* __restrict__ logit_bias, const float* __restrict__ bias, int top_k,
                     int gating_sigmoid, int norm_weights, float norm_eps, float route_scale,
                     int* __restrict__ idx_out, float* __restrict__ w_out) {
  static_assert(E_MAX == kRoute256Experts || E_MAX == kRoute512Experts, "route pass: 256 or 512 experts");
  using Stage = RoutePassStage<E_MAX>;
  constexpr size_t kStageBytes = sizeof(Stage);
  constexpr int kThreads = E_MAX, kWarpsN = E_MAX / 64, kLogitLd = route_pass_logit_ld<E_MAX>();
  pdl_trigger();
  extern __shared__ __align__(16) unsigned char sm_raw[];  // [2] stages, then the 32 x E_MAX logits
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / kWarpsN, wn = warp % kWarpsN;  // 2 x kWarpsN warps: 16 rows x 64 experts a warp
  const int r0 = int(blockIdx.x) * kRoute256Rows;
  const int ktiles = K / kRoute256BK;
  auto stage_load = [&](int s, int kt) {
    Stage& st = *reinterpret_cast<Stage*>(sm_raw + size_t(s) * kStageBytes);
    const int k0 = kt * kRoute256BK;
    const int wc = tid & 3, wr = tid >> 2;  // 4 16-byte chunks of each of kThreads / 4 weight rows a pass
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int e = wr + (kThreads / 4) * j;
      const bool ok = e < E;
      cp_async16(&st.w[e][route256_swz(e, wc << 3)], W + size_t(ok ? e : 0) * K + k0 + (wc << 3), ok);
    }
    if (kThreads == 256 || tid < 256) {  // one float4 of 32 rows x 8 a thread of the first 256
      const int xr = tid >> 3, xp = tid & 7, xc = xp >> 1, xh = xp & 1;
      const bool okx = r0 + xr < rows;
      const float4 xv = okx ? *reinterpret_cast<const float4*>(x + size_t(okx ? r0 + xr : r0) * ldx + k0 + 4 * xp)
                            : make_float4(0.f, 0.f, 0.f, 0.f);
      const int xoff = ((xc ^ ((xr >> 1) & 3)) << 3) | (xh << 2);
      *reinterpret_cast<uint2*>(&st.x[xr][xoff]) = make_uint2(pack_bf16(xv.x, xv.y), pack_bf16(xv.z, xv.w));
    }
    cp_async_commit();
  };
  pdl_wait();
  stage_load(0, 0);
  const int g = lane >> 2, t = lane & 3;
  float acc[8][4];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[ni][e] = 0.f;
  for (int kt = 0; kt < ktiles; ++kt) {
    cp_async_wait<0>();
    __syncthreads();  // this stage landed; the previous stage's buffer was read by every warp
    if (kt + 1 < ktiles) stage_load((kt + 1) & 1, kt + 1);
    const Stage& st = *reinterpret_cast<const Stage*>(sm_raw + size_t(kt & 1) * kStageBytes);
    const int m0 = wm * 16, n0 = wn * 64;
#pragma unroll
    for (int ks = 0; ks < kRoute256BK; ks += 16) {
      uint32_t a[4];
      {
        const int r = m0 + (lane & 15), c = ks + ((lane >> 4) << 3);
        ldmatrix_x4(a, &st.x[r][route256_swz(r, c)]);
      }
#pragma unroll
      for (int nj = 0; nj < 8; nj += 2) {
        uint32_t b[4];
        const int r = n0 + nj * 8 + (lane & 7) + ((lane >> 4) << 3);
        const int c = ks + (((lane >> 3) & 1) << 3);
        ldmatrix_x4(b, &st.w[r][route256_swz(r, c)]);
        mma_bf16(acc[nj], a, b);
        mma_bf16(acc[nj + 1], a, b + 2);
      }
    }
  }
  cp_async_wait<0>();
  __syncthreads();  // all stage reads done before the same shared memory holds the logits
  float (*logits)[kLogitLd] = reinterpret_cast<float (*)[kLogitLd]>(sm_raw);
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    const int cc = wn * 64 + ni * 8 + 2 * t;
    const int rr = wm * 16 + g;
    *reinterpret_cast<float2*>(&logits[rr][cc]) = make_float2(acc[ni][0], acc[ni][1]);
    *reinterpret_cast<float2*>(&logits[rr + 8][cc]) = make_float2(acc[ni][2], acc[ni][3]);
  }
  __syncthreads();
  constexpr int kJ = E_MAX / 32;  // the experts a lane routes
  for (int rr = warp; rr < kRoute256Rows && r0 + rr < rows; rr += kThreads / 32) {
    float lg[kJ];
#pragma unroll
    for (int j = 0; j < kJ; ++j) lg[j] = logits[rr][lane + 32 * j];
    const size_t at = size_t(r0 + rr) * top_k;
    route_warp_lanes<kJ>(lg, E, logit_bias, bias, top_k, gating_sigmoid, norm_weights, norm_eps, route_scale,
                         idx_out + at, w_out + at);
  }
}

// The 64-row block for passes of 512 rows or more with K % 64 == 0: 512 threads (4 x 4 warps, 16 rows x 64 experts a
// warp, 32 accumulator registers), two stages of 64 k values (81,920 B shared memory, one block an SM), the next
// stage's W copies and x float4 loads issued while this stage's MMAs read the other buffer, and the epilogue reuses the
// stages for all 64 x 256 logits at once (66,560 B).
constexpr int kRoute256x64Rows = 64, kRoute256x64BK = 64, kRoute256x64Stages = 2, kRoute256x64LogitLd = 260;
struct Route256x64Stage {
  alignas(16) bf16 x[kRoute256x64Rows][kRoute256x64BK];
  alignas(16) bf16 w[kRoute256Experts][kRoute256x64BK];
};
constexpr size_t kRoute256x64StageBytes = sizeof(Route256x64Stage);
constexpr size_t kRoute256x64LogitsBytes = size_t(kRoute256x64Rows) * kRoute256x64LogitLd * sizeof(float);
constexpr size_t kRoute256x64SmemBytes =
    std::max(kRoute256x64StageBytes * kRoute256x64Stages, kRoute256x64LogitsBytes);
static_assert(kRoute256x64StageBytes == 40960 && kRoute256x64SmemBytes == 81920 &&
                  kRoute256x64SmemBytes <= 101376,
              "route256 64-row shared memory");
// The 16-byte chunk c (0..7) of a 64-bf16 row r lives at chunk c ^ (r & 7): the eight rows an ldmatrix phase reads
// land in eight different bank groups.
__device__ __forceinline__ int route256_swz64(int r, int c) {
  return ((((c >> 3) ^ (r & 7)) & 7) << 3) | (c & 7);
}
__global__ void __launch_bounds__(512, 1)
    k_moe_route_pass256_x64(const float* x, int ldx, const bf16* __restrict__ W, int E, int K, int rows,
                            const float* __restrict__ logit_bias, const float* __restrict__ bias, int top_k,
                            int gating_sigmoid, int norm_weights, float norm_eps, float route_scale,
                            int* __restrict__ idx_out, float* __restrict__ w_out) {
  pdl_trigger();
  extern __shared__ __align__(16) unsigned char sm_raw[];  // [2] stages, then the 64 x 256 logits
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 2, wn = warp & 3;  // 4 x 4 warps: 16 rows x 64 experts a warp
  const int r0 = int(blockIdx.x) * kRoute256x64Rows;
  const int ktiles = K / kRoute256x64BK;
  const int tr = tid >> 3, tc = tid & 7;  // this thread's row and 16-byte chunk (of 8) of the tile's 64 rows
  const bool okr = r0 + tr < rows;
  auto load_x = [&](int kt, float4 (&xv)[2]) {
    const float* xr = x + size_t(okr ? r0 + tr : r0) * ldx + kt * kRoute256x64BK + 8 * tc;
    xv[0] = okr ? *reinterpret_cast<const float4*>(xr) : make_float4(0.f, 0.f, 0.f, 0.f);
    xv[1] = okr ? *reinterpret_cast<const float4*>(xr + 4) : make_float4(0.f, 0.f, 0.f, 0.f);
  };
  auto store_x = [&](int s, const float4 (&xv)[2]) {
    Route256x64Stage& st = *reinterpret_cast<Route256x64Stage*>(sm_raw + size_t(s) * kRoute256x64StageBytes);
    *reinterpret_cast<uint4*>(&st.x[tr][route256_swz64(tr, 8 * tc)]) =
        make_uint4(pack_bf16(xv[0].x, xv[0].y), pack_bf16(xv[0].z, xv[0].w), pack_bf16(xv[1].x, xv[1].y),
                   pack_bf16(xv[1].z, xv[1].w));
  };
  auto stage_w = [&](int s, int kt) {
    Route256x64Stage& st = *reinterpret_cast<Route256x64Stage*>(sm_raw + size_t(s) * kRoute256x64StageBytes);
    const int k0 = kt * kRoute256x64BK;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int e = tr + 64 * j;  // 4 of the 256 weight rows, 8 chunks a row
      const bool ok = e < E;
      cp_async16(&st.w[e][route256_swz64(e, tc << 3)], W + size_t(ok ? e : 0) * K + k0 + (tc << 3), ok);
    }
    cp_async_commit();
  };
  pdl_wait();
  {
    float4 xv[2];
    load_x(0, xv);
    store_x(0, xv);
    stage_w(0, 0);
  }
  const int g = lane >> 2, t = lane & 3;
  float acc[8][4];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[ni][e] = 0.f;
  for (int kt = 0; kt < ktiles; ++kt) {
    cp_async_wait<0>();
    __syncthreads();  // this stage landed; the previous stage's buffer was read by every warp
    const int kn = kt + 1;
    float4 xv[2];
    if (kn < ktiles) {  // the next stage's copies go out while this one is read
      stage_w(kn & 1, kn);
      load_x(kn, xv);
    }
    const Route256x64Stage& st =
        *reinterpret_cast<const Route256x64Stage*>(sm_raw + size_t(kt & 1) * kRoute256x64StageBytes);
    const int m0 = wm * 16, n0 = wn * 64;
#pragma unroll
    for (int ks = 0; ks < kRoute256x64BK; ks += 16) {
      uint32_t a[4];
      {
        const int r = m0 + (lane & 15), c = ks + ((lane >> 4) << 3);
        ldmatrix_x4(a, &st.x[r][route256_swz64(r, c)]);
      }
#pragma unroll
      for (int nj = 0; nj < 8; nj += 2) {
        uint32_t b[4];
        const int r = n0 + nj * 8 + (lane & 7) + ((lane >> 4) << 3);
        const int c = ks + (((lane >> 3) & 1) << 3);
        ldmatrix_x4(b, &st.w[r][route256_swz64(r, c)]);
        mma_bf16(acc[nj], a, b);
        mma_bf16(acc[nj + 1], a, b + 2);
      }
    }
    if (kn < ktiles) store_x(kn & 1, xv);
  }
  cp_async_wait<0>();
  __syncthreads();  // all stage reads done before the same shared memory holds the logits
  float (*logits)[kRoute256x64LogitLd] = reinterpret_cast<float (*)[kRoute256x64LogitLd]>(sm_raw);
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    const int cc = wn * 64 + ni * 8 + 2 * t;
    const int rr = wm * 16 + g;
    *reinterpret_cast<float2*>(&logits[rr][cc]) = make_float2(acc[ni][0], acc[ni][1]);
    *reinterpret_cast<float2*>(&logits[rr + 8][cc]) = make_float2(acc[ni][2], acc[ni][3]);
  }
  __syncthreads();
  for (int rr = warp; rr < kRoute256x64Rows && r0 + rr < rows; rr += 16) {
    float lg[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) lg[j] = logits[rr][lane + 32 * j];
    const size_t at = size_t(r0 + rr) * top_k;
    route_warp_lanes<8>(lg, E, logit_bias, bias, top_k, gating_sigmoid, norm_weights, norm_eps, route_scale,
                        idx_out + at, w_out + at);
  }
}

// Single-CTA fused top-k routing + saturating histogram + compacted task grouping for decode rounds
// (2 <= rows <= 16, 1 <= E <= 256, 1 <= top_k <= 16).  Zeros shared cnt[] and reads the experts' counts ahead of
// pdl_wait() to overlap with the router GEMM, routes all `rows` warps concurrently in registers, then adds each
// expert's pairs to its count at once (the same count as that many saturating increments) in one exchange from the
// count it read, another only where a launch beside it changed the count since, and emits tasks + pairs while the
// exchange is in flight, without a global round-trip on idx_out.
template <int Threads>
__global__ void __launch_bounds__(Threads)
    k_moe_route_group_256(const float* logits, const float* __restrict__ bias, int rows, int E, int top_k,
                          int gating_sigmoid, int norm_weights, float norm_eps, float route_scale,
                          int* __restrict__ idx_out, float* __restrict__ w_out, uint32_t* __restrict__ route_counts,
                          int bm, int* __restrict__ pairs, MoeTask* __restrict__ tasks, int* __restrict__ n_tasks,
                          const float* __restrict__ expert_scale) {
  __shared__ int cnt[256];
  __shared__ int cur[256];
  __shared__ int s_eidx[256];
  const int tid = threadIdx.x, warp = tid >> 5;
  for (int e = tid; e < E; e += Threads) cnt[e] = 0;
  uint32_t* const count = route_counts && tid < E ? route_counts + tid : nullptr;  // thread e's: expert e's
  const unsigned seen = count ? __ldcg(count) : 0u;
  __syncthreads();
  pdl_wait();
  pdl_trigger();
  if (warp < rows) {
    route_warp256<true>(logits, bias, warp, E, top_k, gating_sigmoid, norm_weights, norm_eps, route_scale, idx_out,
                        w_out, nullptr, nullptr, cnt, s_eidx, expert_scale);
  }
  __syncthreads();
  const unsigned took = count ? unsigned(cnt[tid]) : 0u;
  unsigned prior = seen;
  if (took && seen != UINT_MAX) prior = atomicCAS(count, seen, seen > UINT_MAX - took ? UINT_MAX : seen + took);
  emit_moe_tasks<Threads>(cnt, cur, E, bm, tasks, n_tasks);
  const int M = rows * top_k;
  for (int i = tid; i < M; i += Threads) {
    const int e = s_eidx[i];
    pairs[atomicAdd(&cur[e], 1)] = i;
  }
  if (took && prior != seen) saturating_add_from(count, took, prior);
}

}  // namespace

void moe_route(const float* logits, const float* bias, int rows, int n_experts, int top_k, bool gating_sigmoid,
               bool norm_weights, float norm_eps, float route_scale, int* idx_out, float* w_out, const Launch& L,
               const float* logit_bias, bool force_generic, const float* expert_scale, bool bias_on_logits) {
  if (rows <= 0 || n_experts <= 0 || n_experts > kMoeRouteMaxExperts || top_k <= 0 || top_k > n_experts ||
      top_k > kRouteTop)
    throw std::runtime_error("moe_route: invalid dimensions");
  // k_moe_route_512 adds no logit bias before the gating, and with an expert's scale it is moe_route_counted's: a
  // router with either (gpt-oss's bias, Gemma 4's scales) takes k_moe_route here, the kernel the others are held to.
  // The bias on the logits (SEL_LOGIT) both take, the same bits.
  if (!force_generic && !logit_bias && !expert_scale && n_experts <= 512) {
    const int threads = ceil_div(n_experts, 32) * 32;
    launch_dependent(bias_on_logits ? k_moe_route_512<true> : k_moe_route_512<false>, dim3(rows), dim3(threads), L,
                     logits, bias, n_experts, top_k, int(gating_sigmoid), int(norm_weights), norm_eps, route_scale,
                     idx_out, w_out, static_cast<uint32_t*>(nullptr), static_cast<const float*>(nullptr));
    return;
  }
  const size_t smem = size_t(2) * size_t(n_experts) * sizeof(float);
  launch_dependent_smem(bias_on_logits ? k_moe_route<false, true>
                        : logit_bias   ? k_moe_route<true>
                                       : k_moe_route<false>,
                        dim3(rows), dim3(kRouteThreads), smem, L, logits, bias, n_experts, top_k, int(gating_sigmoid),
                        int(norm_weights), norm_eps, route_scale, idx_out, w_out, logit_bias, expert_scale);
}

bool moe_route_counted(const float* logits, const float* bias, int rows, int n_experts, int top_k, bool gating_sigmoid,
                       bool norm_weights, float norm_eps, float route_scale, int* idx_out, float* w_out,
                       uint32_t* route_counts, const Launch& L, const MoeScratch* group_sc, int group_bm,
                       const float* expert_scale) {
  if (rows <= 0 || n_experts <= 0 || n_experts > 512 || top_k <= 0 || top_k > n_experts || top_k > kRouteTop)
    throw std::runtime_error("moe_route_counted: invalid dimensions");
  if (rows >= 2 && rows <= FLYX_MAX_ROWS && n_experts <= 256 && top_k <= 16 && group_sc && group_sc->tasks &&
      group_sc->pairs && group_sc->n_tasks && group_bm > 0) {
    if (rows <= 8)
      launch_dependent(k_moe_route_group_256<256>, dim3(1), dim3(256), L, logits, bias, rows, n_experts, top_k,
                       int(gating_sigmoid), int(norm_weights), norm_eps, route_scale, idx_out, w_out, route_counts,
                       group_bm, group_sc->pairs, group_sc->tasks, group_sc->n_tasks, expert_scale);
    else
      launch_dependent(k_moe_route_group_256<512>, dim3(1), dim3(512), L, logits, bias, rows, n_experts, top_k,
                       int(gating_sigmoid), int(norm_weights), norm_eps, route_scale, idx_out, w_out, route_counts,
                       group_bm, group_sc->pairs, group_sc->tasks, group_sc->n_tasks, expert_scale);
    return true;
  }
  if (rows <= FLYX_MAX_ROWS && n_experts <= 256 && top_k <= 16) {
    launch_dependent(k_moe_route_warp256, dim3(rows), dim3(32), L, logits, bias, n_experts, top_k, int(gating_sigmoid),
                     int(norm_weights), norm_eps, route_scale, idx_out, w_out, route_counts, expert_scale);
    return false;
  }
  const int threads = ceil_div(n_experts, 32) * 32;
  launch_dependent(k_moe_route_512<false>, dim3(rows), dim3(threads), L, logits, bias, n_experts, top_k,
                   int(gating_sigmoid), int(norm_weights), norm_eps, route_scale, idx_out, w_out, route_counts,
                   expert_scale);
  return false;
}

bool moe_route_pass_takes(const float* x, int ldx, RoundWeight W, int rows, int n_experts, int K, int top_k,
                          const Launch& L) {
  const void* w = W.b16 ? static_cast<const void*>(W.b16) : static_cast<const void*>(W.f32);
  return rows > FLYX_MAX_ROWS && !L.round_rows && w && n_experts >= 1 && n_experts <= 128 && top_k >= 1 &&
         top_k <= std::min(n_experts, 32) && K % 8 == 0 && ldx % 4 == 0 && reinterpret_cast<uintptr_t>(x) % 16 == 0 &&
         reinterpret_cast<uintptr_t>(w) % 16 == 0;
}

bool moe_route_pass(const float* x, int ldx, RoundWeight W, int rows, int n_experts, int K, int top_k,
                    const float* bias, bool gating_sigmoid, bool norm_weights, float norm_eps, float route_scale,
                    int* idx_out, float* w_out, float* logits, const Launch& L, const float* logit_bias) {
  if (!moe_route_pass_takes(x, ldx, W, rows, n_experts, K, top_k, L)) return false;
  if (n_experts <= 32) {
    auto run = [&](auto tr, auto ks, auto pref, const auto* w) {
      constexpr int TR = decltype(tr)::value, KS = decltype(ks)::value;
      using Weight = std::remove_cv_t<std::remove_pointer_t<decltype(w)>>;
      launch_dependent_smem(k_moe_route_pass<Weight, TR, KS, decltype(pref)::value>, dim3(ceil_div(rows, TR)),
                            dim3(256), route_pass_smem<TR, KS>(), L, x, ldx, w, n_experts, K, rows, logit_bias, bias,
                            top_k, int(gating_sigmoid), int(norm_weights), norm_eps, route_scale, idx_out, w_out);
    };
    // 16 rows a block, steps of 128, from 2,048 rows; below, 4 rows, steps of 256, weights ahead (the same bits).  us
    // with 4 / 16 rows a block (cuda_bench route 32 2880 4 softmax: gpt-oss-20b's router, bf16 values; driver
    // 620.70.06, 3 runs): RTX PRO 6000 1,504 rows 32.0 / 38.1, 1,536 46.6 / 41.4; L40S 1,120 27.3 / 32.6, 1,152 43.6 /
    // 32.7; L4 464 28.8 / 38.0, 480 47.7 / 38.1; an RTX 5090 1,024 24.6 / 30.9, 1,536 41.7 / 36.6, 2,048 44.9 / 45.2,
    // 8,192 128.6 / 75.6, the RTX PRO 6000 in the same runs 25.8 / 36.0, 44.8 / 41.0, 48.1 / 49.2, 132.4 / 86.9; again:
    // RTX PRO 6000 1,505 rows 39.4 / 42.4, 1,536 46.4 / 41.3, 2,047 50.1 / 50.5; L40S 1,137 37.2 / 32.4, 2,047 47.4 /
    // 34.3; L4 465 42.9 / 38.1, 2,047 128.4 / 78.7.  That bench reads one router's weights launch after launch, from
    // L2; in gpt-oss-20b's prefill passes, whose routers' weights are each read once a pass (8-bit inputs; kernel
    // traces, the 24 launches' us with 4 / 16 rows a block; the RTX 5090 on driver 595.112.07), the RTX PRO 6000 and
    // the RTX 5090 take the long shape slower, the L40S and the L4 faster: RTX PRO 6000 1,505 rows 1,084 / 1,921, 1,536
    // 1,172 / 1,432, 1,792 1,310 / 1,991, 2,047 1,345 / 1,355; RTX 5090 1,361 871 / 1,544, 1,536 1,017 / 1,067, 1,920
    // 1,076 / 1,343; L40S 1,137 1,038 / 1,009, 1,536 1,352 / 1,079, 2,047 1,443 / 1,200; L4 465 1,491 / 1,453, 1,024
    // 3,070 / 2,233, 2,047 5,159 / 3,054.  The long shape past 8 rows an SM (1,504 rows on an RTX PRO 6000's 188 SMs,
    // 1,360 on an RTX 5090's 170, 1,136 on an L40S's 142, 464 on an L4's 58) against this cut, that prefill end to end
    // (flyx bench -n 1 --no-spec, alternating): RTX PRO 6000 (6 runs) 2.4%, 1.8% and 1.8% slower at 1,505, 1,536 and
    // 1,792 tokens; RTX 5090 (4 runs) 2.2%, 2.4%, 2.0%, 0.7% and 1.6% at 1,361, 1,376, 1,408, 1,536 and 1,792; L40S
    // (1,137 to 1,792 tokens) and L4 (465 to 1,024) within 1.7% either way (3 runs).
    auto pick = [&](const auto* w) {
      if (rows >= 2048)
        run(std::integral_constant<int, 16>{}, std::integral_constant<int, 128>{}, std::false_type{}, w);
      else
        run(std::integral_constant<int, 4>{}, std::integral_constant<int, 256>{}, std::true_type{}, w);
    };
    if (W.b16) pick(W.b16);
    else pick(W.f32);
    return true;
  }
  // 33 to 128 experts.  A pass of up to 256 rows: linear_f32_pass's blocks of 32 experts, then moe_route (the same
  // experts and weights), their weights spread over more SMs than k_moe_route_pass128's rows can be.  RTX PRO 6000,
  // gpt-oss-120b's router (bf16 values), us (cuda_bench route 128 2880 4 softmax), against the bf16 GEMM and moe_route
  // after it: 17 rows 15.6 (29.0), 256 33.5 (33.0); 512 35.1 (35.1) on 8 rows a block, 1024 46.0 (40.3); 2048 57.9
  // (51.0) on 16; 4096 79.5 (79.0), 8192 151.8 (169.9), 16384 301.2 (350.1) on 24.  The same bench, driver 620.70.06, 3
  // runs: the cut at 256 rows with linear_f32_pass's 8 rows a block past 160 (us of linear_f32_pass and moe_route /
  // k_moe_route_pass128 of 8 rows a block): RTX PRO 6000 256 rows 28.9 / 38.9, 320 31.8 / 38.9; L40S 256 32.7 / 36.1,
  // 288 39.1 / 36.1; an L4's k_moe_route_pass128 the faster from 192 rows (192: 47.2 / 44.1, where the RTX PRO 6000
  // takes 27.0 / 38.7).  An RTX 5090 with linear_f32_pass's 2 rows a block at 192 and 256 rows 37.7 and 38.7 against
  // 31.8 (the RTX PRO 6000 30.2 and 32.2 against 37.4 and 37.5); and the rows a block of k_moe_route_pass128 there: 768
  // rows 37.7 with 8 against 43.3 with 16, 2,048 51.1 with 16 against 57.3 with 24, 3,072 60.8 with 24 against 95.1
  // with 16, 4,096 119.9 with 24 against 103.9 with 16 (171 blocks of 24 rows for 170 SMs; the RTX PRO 6000 73.5
  // against 115.1; an L40S 143.2 against 115.6): no other cut at 1,536 and 3,072 rows the faster on every GPU measured.
  if (rows <= 256) {
    linear_f32_pass(x, ldx, W, n_experts, K, logits, n_experts, rows, false, L.st);
    moe_route(logits, bias, rows, n_experts, top_k, gating_sigmoid, norm_weights, norm_eps, route_scale, idx_out, w_out,
              L, logit_bias);
    return true;
  }
  auto run = [&](auto rt, auto ns, const auto* w) {
    constexpr int RT = decltype(rt)::value, NS = decltype(ns)::value;
    using Weight = std::remove_cv_t<std::remove_pointer_t<decltype(w)>>;
    auto* kernel = k_moe_route_pass128<Weight, RT, NS>;
    constexpr size_t smem = RoutePass128<Weight, RT, NS>::kSmem;
    static const bool ready = set_dynamic_smem(kernel, smem);
    if (!ready) throw std::runtime_error("moe_route_pass: the device refused its shared memory");
    launch_dependent_smem(kernel, dim3(ceil_div(rows, RT)), dim3(256), smem, L, x, ldx, w, n_experts, K, rows,
                          logit_bias, bias, top_k, int(gating_sigmoid), int(norm_weights), norm_eps, route_scale,
                          idx_out, w_out);
  };
  auto pick = [&](const auto* w) {
    // float32 weights' stages twice as large: two of them
    constexpr int NS = std::is_same_v<std::remove_cv_t<std::remove_pointer_t<decltype(w)>>, float> ? 2 : 0;
    using T8 = std::integral_constant<int, 8>;
    using T16 = std::integral_constant<int, 16>;
    using T24 = std::integral_constant<int, 24>;
    // the GPU table's rows a block for the shape, else the cuts above (the same bits at any)
    constexpr bool kBf16 = std::is_same_v<std::remove_cv_t<std::remove_pointer_t<decltype(w)>>, bf16>;
    const int ruled = route_pass_rows_a_block(opts(L).tuning, n_experts, K, kBf16, rows);
    const int rt = ruled ? ruled : rows < 1536 ? 8 : rows < 3072 ? 16 : 24;
    if (rt == 8) run(T8{}, std::integral_constant<int, NS ? NS : 4>{}, w);
    else if (rt == 16) run(T16{}, std::integral_constant<int, NS ? NS : 3>{}, w);
    else run(T24{}, std::integral_constant<int, NS ? NS : 3>{}, w);
  };
  if (W.b16) pick(W.b16);
  else pick(W.f32);
  return true;
}

// The 512-expert block's 69,632 B of shared memory, opted in once (every GPU with bf16 tensor cores holds it).
static bool route_pass512_ready() {
  static const bool ready = set_dynamic_smem(k_moe_route_pass<kRoute512Experts>, kRoute512SmemBytes);
  return ready;
}

bool moe_route_pass256_takes(const float* x, int ldx, RoundWeight W, int rows, int n_experts, int K, int top_k,
                             const Launch& L) {
  return x && rows >= 256 && !L.round_rows && W.b16 && !W.f32 && n_experts >= 129 &&
         n_experts <= kRoute512Experts && (n_experts <= kRoute256Experts || route_pass512_ready()) && top_k >= 1 &&
         top_k <= std::min(n_experts, 32) && K > 0 && K % 32 == 0 && ldx % 4 == 0 &&
         reinterpret_cast<uintptr_t>(x) % 16 == 0 && reinterpret_cast<uintptr_t>(W.b16) % 16 == 0;
}

bool moe_route_pass256(const float* x, int ldx, RoundWeight W, int rows, int n_experts, int K, int top_k,
                       const float* bias, bool gating_sigmoid, bool norm_weights, float norm_eps, float route_scale,
                       int* idx_out, float* w_out, const Launch& L, const float* logit_bias) {
  if (!moe_route_pass256_takes(x, ldx, W, rows, n_experts, K, top_k, L)) return false;
  if (n_experts > kRoute256Experts) {
    launch_dependent_smem(k_moe_route_pass<kRoute512Experts>, dim3(ceil_div(rows, kRoute256Rows)),
                          dim3(kRoute512Experts), kRoute512SmemBytes, L, x, ldx, W.b16, n_experts, K, rows, logit_bias,
                          bias, top_k, int(gating_sigmoid), int(norm_weights), norm_eps, route_scale, idx_out, w_out);
    return true;
  }
  if (rows >= 512 && K % 64 == 0) {
    static const bool ready = set_dynamic_smem(k_moe_route_pass256_x64, kRoute256x64SmemBytes);
    if (ready) {
      launch_dependent_smem(k_moe_route_pass256_x64, dim3(ceil_div(rows, kRoute256x64Rows)), dim3(512),
                            kRoute256x64SmemBytes, L, x, ldx, W.b16, n_experts, K, rows, logit_bias, bias, top_k,
                            int(gating_sigmoid), int(norm_weights), norm_eps, route_scale, idx_out, w_out);
      return true;
    }
  }
  launch_dependent_smem(k_moe_route_pass<kRoute256Experts>, dim3(ceil_div(rows, kRoute256Rows)),
                        dim3(kRoute256Experts), kRoute256SmemBytes, L, x, ldx, W.b16, n_experts, K, rows, logit_bias,
                        bias, top_k, int(gating_sigmoid), int(norm_weights), norm_eps, route_scale, idx_out, w_out);
  return true;
}

}  // namespace flyx::cuda
