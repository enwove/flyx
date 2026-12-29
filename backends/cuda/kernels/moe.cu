// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Sparse MoE kernels: top-k routing, SiTU activation, compacted work-tile grouping, one-pass activation staging,
// Tensor Core NVFP4 MoE (mma_bf16), BF16 MoE, and dispatch to modular GGML block MoE kernels (moe_blocks_*.cu) with
// the dp4a kernel's configuration the tuning tables give (variants/candidates.toml: moe_dp4a, moe_gate_up).
//
// Strict Gate 4 row-count invariance (0.00e+00 across R=1, R=2..16, R=256, fused vs unfused, sc vs nullptr):
//   * NVFP4: one fixed MMA span per K (bf16 inputs) at every width; option moe_nvfp4_rounds=vec: rounds and passes of
//     16 rows or fewer a fixed per-column F32 dot across all rows (moe_nvfp4_vec); moe_vec=1: that dot everywhere;
//     moe_nvfp4_rounds=q8: those rounds and passes the GGML blocks' 8-bit 32-stream dp4a tile (nvfp4_q8_view).
//   * GGML blocks (q8): fixed 32-stream ascending K accumulation + balanced xor tree (1,2,4,8,16) shared by
//     both k_moe_blocks_q8_dp4a and INT8 Tensor Core k_moe_blocks_q8_mma.
//   * BF16: fixed kMoeKT=1024 per-lane FMA + balanced xor tree across decode and compacted grouped tasks (rounds;
//     prefill passes on bf16 tensor cores, moe_bf16_pass: a row the same in any pass).
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "backends/cuda/kernels/block_layout.h"
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/situ_exact.h"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/gemm_internal.h"
#include "backends/cuda/kernels/launchers/gemm_blocks.cuh"
#include "backends/cuda/kernels/launchers/linear_f32.cuh"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/rows.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/moe_bf16_expert.cuh"
#include "backends/cuda/kernels/moe_blocks_ops.h"
#include "backends/cuda/kernels/moe_prefill_fast.cuh"
#include "backends/cuda/kernels/norm.cuh"
#include "backends/cuda/variants/moe_down.h"
#include "backends/cuda/variants/prefill_shapes.h"
#include <cooperative_groups.h>

namespace flyx::cuda {
namespace {

constexpr int kMoeWarps = 4;
constexpr int kMoeKT = 1024;
constexpr int kMaxGridY = 65535;
constexpr int kRouteThreads = 128, kRouteTop = kMoeRouteMaxTopK;  // threads a row; the most experts a row takes

__device__ __forceinline__ float warp_tree_sum(float v) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

inline int max_work_tiles(int M, int E, int bm) {
  const int k_max = std::min(E, M);
  return k_max + (M - k_max) / bm;
}

const MoeBlockOps* moe_block_ops(int dtype) {
  for (const MoeBlockOps* (*grp)(int) :
       {moe_block_ops_legacy, moe_block_ops_k, moe_block_ops_iq_low, moe_block_ops_iq_high, moe_block_ops_nvfp4})
    if (const MoeBlockOps* ops = grp(dtype)) return ops;
  return nullptr;
}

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

// *count += n, saturating at UINT_MAX (the same result as n saturating increments), from `old`, what *count held when
// last read: one exchange where nothing changed it since.
__device__ __forceinline__ void saturating_add_from(uint32_t* count, uint32_t n, unsigned old) {
  while (old != UINT_MAX) {
    const unsigned next = old > UINT_MAX - n ? UINT_MAX : old + n;
    const unsigned prior = atomicCAS(count, old, next);
    if (prior == old) break;
    old = prior;
  }
}

// counts[e] += n, saturating at UINT_MAX (the same result as n saturating increments).
__device__ __forceinline__ void saturating_add(uint32_t* count, uint32_t n) {
  saturating_add_from(count, n, atomicAdd(count, 0u));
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
// as linear_f32_pass (linear_f32.cu) sums them: a lane an expert, warp p of 8 over K's 8-element chunks p, p + 8, ... in
// K's order, the 8 warps' sums then added in order (the same bits); TR rows a block, which take each weight once,
// staged in shared memory KS floats of a row at a time in coalesced 16-byte copies, kRoutePassStages of them in flight
// (PREF: a warp's weights of the next step loaded during this one).  Then a warp a row chooses as k_moe_route does
// (route_warp).  RTX PRO 6000, gpt-oss-20b's router (bf16 values) on a pass's 8192 rows: 197 us of k_linear_f32_pass
// and 11 of k_moe_route -> 100 us (16 rows, steps of 128; 74 us with the rows in L2 alone, where 8 or 32 rows a
// block, steps of 64 or 256, 4 stages, weights loaded ahead, or a lane 4 experts x 4 rows took 77-147 us).  A short
// pass (38 rows: 3 blocks waiting on each step's weights): 4 rows a block, steps of 256, weights ahead.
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

// rows of gate | up -> their SiTU (beta > 0) or SwiGLU (situ_val; exact: situ_exact's sequence), an activation with no
// MoeAct (moe.cuh moe_act_base).  The columns in gridDim.x, the pairs in y: situ_rows and moe_act_rows launch a
// pass's pairs (its rows times the experts a row takes) in chunks of gridDim.y's 65,535.
__global__ void k_situ_rows(const float* __restrict__ gu, int ld_gu, int I, float beta, float linear_beta,
                            float* __restrict__ out, int ld_out, int exact) {
  pdl_trigger();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (i >= I) return;
  const float* row = gu + size_t(r) * ld_gu;
  out[size_t(r) * ld_out + i] = exact ? situ_exact::situ(row[i], row[I + i], beta, linear_beta)
                                      : situ_val(row[i], row[I + i], beta, linear_beta);
}

// The same rows -> mact's activation (moe.cuh moe_act_base false: gpt-oss's, Gemma 4's GELU, a gateless expert's
// relu^2 of rows of up alone), pair r's expert eidx[r] (its biases, where mact has them).
__global__ void k_moe_act_rows(const float* __restrict__ gu, int ld_gu, int I, MoeAct mact,
                               const int* __restrict__ eidx, float* __restrict__ out, int ld_out) {
  pdl_trigger();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (i >= I) return;
  const float* row = gu + size_t(r) * ld_gu;
  const float u = mact.kind == FLYX_MOE_RELU2 ? 0.f : row[I + i];
  out[size_t(r) * ld_out + i] = moe_act_val(mact, row[i], u, mact.bias ? eidx[r] : 0, i, I);
}

// Rows of float32 values as MXFP8 (ops/dtype/ref.h round_mxfp8, FLYX_ACT_MXFP8): per 32 values the exponent field of
// their largest magnitude less 8, within [1, 254] (s: a byte each), each value's nearest e4m3 of value / 2^(s - 127)
// with __NV_SATFINITE (its magnitude's code and its sign: the reference's bytes; mxfp8_exp_of, mxfp8_of).  A warp a
// group of 32.
__global__ void __launch_bounds__(256)
    k_moe_stage_mxfp8(const float* x, int ldx, int K, uint8_t* __restrict__ q, uint8_t* __restrict__ s) {
  pdl_trigger();
  pdl_wait();  // x: the kernel before
  const int r = blockIdx.x, lane = threadIdx.x & 31, units = K >> 5;
  for (int grp = threadIdx.x >> 5; grp < units; grp += blockDim.x >> 5) {
    const float a = x[size_t(r) * ldx + 32 * grp + lane];
    float m = fabsf(a);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const int se = mxfp8_exp_of(m);
    q[size_t(r) * K + 32 * grp + lane] = uint8_t(mxfp8_of(a, se));
    if (lane == 0) s[size_t(r) * units + grp] = uint8_t(se);
  }
}

// ---- Compacted work-tile grouping & one-pass activation staging ---------------------------
// Sorts M = rc * top_k pairs into per-expert ranges in pairs[] and emits load-balanced BM-row
// tiles into tasks[0 .. *n_tasks) so hot experts split across SMs and empty experts consume
// zero blocks (fixed upper-bound grid, 100% CUDA Graph safe).
// One block of kGroupThreads: the counts in shared memory, one block-wide scan of every thread's run of experts (their
// pairs and their tiles), then every thread writes its own experts' tiles; no thread walks all the experts
// (a walk through global memory, one expert after another, took 20 us of a round's every MoE GEMM).  Tiles go in
// ascending expert order; an expert's pairs in the order the atomics give them, which no result depends on: each
// pair's row is its own.
constexpr int kGroupThreads = 256;

template <int Threads>
__device__ __forceinline__ void emit_moe_tasks(const int* cnt, int* cur, int E, int bm, MoeTask* tasks, int* n_tasks) {
  __shared__ int s_warp_pairs[Threads / 32], s_warp_tiles[Threads / 32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int per = (E + Threads - 1) / Threads;
  const int e0 = min(E, tid * per), e1 = min(E, e0 + per);
  int my_pairs = 0, my_tiles = 0;
  for (int e = e0; e < e1; ++e) {
    my_pairs += cnt[e];
    my_tiles += (cnt[e] + bm - 1) / bm;
  }
  int in_pairs = my_pairs, in_tiles = my_tiles;  // inclusive scans within the warp
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, in_pairs, o), b = __shfl_up_sync(0xffffffffu, in_tiles, o);
    if (lane >= o) {
      in_pairs += a;
      in_tiles += b;
    }
  }
  if (lane == 31) {
    s_warp_pairs[warp] = in_pairs;
    s_warp_tiles[warp] = in_tiles;
  }
  __syncthreads();
  int p = in_pairs - my_pairs, t = in_tiles - my_tiles;
  for (int w = 0; w < warp; ++w) {
    p += s_warp_pairs[w];
    t += s_warp_tiles[w];
  }
  for (int e = e0; e < e1; ++e) {
    const int c = cnt[e];
    cur[e] = p;
    if (tasks)
      for (int off = 0; off < c; off += bm) tasks[t++] = MoeTask{e, p + off, min(bm, c - off)};
    p += c;
  }
  if (n_tasks && tid == Threads - 1) *n_tasks = t;  // its run is the last: its end is the total
  __syncthreads();
}

template <bool Filter>
__global__ void __launch_bounds__(kGroupThreads)
    k_moe_group_tasks(const int* eidx, int M, int E, int bm, int first, int* __restrict__ pairs,
                      MoeTask* __restrict__ tasks, int* __restrict__ n_tasks) {
  extern __shared__ int s_group[];  // [E] pairs an expert has, then [E] where its next pair goes
  int* cnt = s_group;
  int* cur = s_group + E;
  const int tid = threadIdx.x;
  for (int e = tid; e < E; e += kGroupThreads) cnt[e] = 0;
  __syncthreads();
  pdl_wait();
  pdl_trigger();
  for (int i = tid; i < M; i += kGroupThreads) {
    int e = eidx[i] - (Filter ? first : 0);
    if (!Filter || unsigned(e) < unsigned(E)) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  emit_moe_tasks<kGroupThreads>(cnt, cur, E, bm, tasks, n_tasks);
  for (int i = tid; i < M; i += kGroupThreads) {
    int e = eidx[i] - (Filter ? first : 0);
    if (!Filter || unsigned(e) < unsigned(E)) pairs[atomicAdd(&cur[e], 1)] = i;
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

// The same grouping by a plan of more than one class (MoeTaskPlan: gpt-oss's bf16 expert passes): each expert's tiles
// of its class's tok[k] rows into tasks[plan.off[k] ..), the class's count in n_tasks[k].
template <bool Filter>
__global__ void __launch_bounds__(kGroupThreads)
    k_moe_group_task_classes(const int* __restrict__ eidx, int M, int E, MoeTaskPlan plan, int first,
                             int* __restrict__ pairs, MoeTask* __restrict__ tasks, int* __restrict__ n_tasks) {
  pdl_trigger();
  constexpr int C = kMoeTaskClasses;
  extern __shared__ int s_group[];  // [E] pairs an expert has, then [E] where its next pair goes
  int* cnt = s_group;
  int* cur = s_group + E;
  __shared__ int s_warp_pairs[kGroupThreads / 32], s_warp_tiles[C][kGroupThreads / 32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int e = tid; e < E; e += kGroupThreads) cnt[e] = 0;
  __syncthreads();
  for (int i = tid; i < M; i += kGroupThreads) {
    int e = eidx[i] - (Filter ? first : 0);
    if (!Filter || unsigned(e) < unsigned(E)) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  auto cls = [&](int c) {  // an expert of c rows: its class
    int k = 0;
    while (k + 1 < plan.n && c > plan.hi[k]) ++k;
    return k;
  };
  const int per = (E + kGroupThreads - 1) / kGroupThreads;
  const int e0 = min(E, tid * per), e1 = min(E, e0 + per);
  int my_pairs = 0, my_tiles[C] = {};
  for (int e = e0; e < e1; ++e) {
    const int c = cnt[e], k = cls(c);
    my_pairs += c;
#pragma unroll
    for (int q = 0; q < C; ++q) my_tiles[q] += q == k ? (c + plan.tok[q] - 1) / plan.tok[q] : 0;
  }
  int in_pairs = my_pairs, in_tiles[C];  // inclusive scans within the warp
#pragma unroll
  for (int q = 0; q < C; ++q) in_tiles[q] = my_tiles[q];
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, in_pairs, o);
    int b[C];
#pragma unroll
    for (int q = 0; q < C; ++q) b[q] = __shfl_up_sync(0xffffffffu, in_tiles[q], o);
    if (lane >= o) {
      in_pairs += a;
#pragma unroll
      for (int q = 0; q < C; ++q) in_tiles[q] += b[q];
    }
  }
  if (lane == 31) {
    s_warp_pairs[warp] = in_pairs;
#pragma unroll
    for (int q = 0; q < C; ++q) s_warp_tiles[q][warp] = in_tiles[q];
  }
  __syncthreads();
  int p = in_pairs - my_pairs, t[C];
#pragma unroll
  for (int q = 0; q < C; ++q) t[q] = in_tiles[q] - my_tiles[q];
  for (int w = 0; w < warp; ++w) {
    p += s_warp_pairs[w];
#pragma unroll
    for (int q = 0; q < C; ++q) t[q] += s_warp_tiles[q][w];
  }
  for (int e = e0; e < e1; ++e) {
    const int c = cnt[e], k = cls(c);
    cur[e] = p;
#pragma unroll
    for (int q = 0; q < C; ++q) {
      if (q != k) continue;
      for (int off = 0; off < c; off += plan.tok[q])
        tasks[plan.off[q] + t[q]++] = MoeTask{e, p + off, min(plan.tok[q], c - off)};
    }
    p += c;
  }
  if (tid == kGroupThreads - 1)  // its run is the last: its ends are the totals
#pragma unroll
    for (int q = 0; q < C; ++q)
      if (q < plan.n) n_tasks[q] = t[q];
  __syncthreads();
  for (int i = tid; i < M; i += kGroupThreads) {
    int e = eidx[i] - (Filter ? first : 0);
    if (!Filter || unsigned(e) < unsigned(E)) pairs[atomicAdd(&cur[e], 1)] = i;
  }
}

// Option moe_group_wide (prompt passes): the same counts, scan, tiles and per-expert pair ranges from 1024 threads,
// each thread's first kGroupWideOwn experts read in one batch and kept in registers for the second sweep, instead
// of 256 threads that read every expert twice, one dependent load after another.  The order of an expert's pairs
// within its range is the atomics' in both.
constexpr int kGroupWideThreads = 1024, kGroupWideOwn = 16;

template <bool Filter>
__global__ void __launch_bounds__(kGroupWideThreads)
    k_moe_group_tasks_wide(const int* __restrict__ eidx, int M, int E, int bm, int first, int* __restrict__ pairs,
                           MoeTask* __restrict__ tasks, int* __restrict__ n_tasks) {
  pdl_trigger();
  extern __shared__ int s_group[];  // [E] pairs an expert has, then [E] where its next pair goes
  int* cnt = s_group;
  int* cur = s_group + E;
  const int tid = threadIdx.x;
  const int shift = Filter ? first : 0;
  int own[kGroupWideOwn];  // the experts of pairs tid + u * kGroupWideThreads; out of [0, E): none of this bank's
#pragma unroll
  for (int u = 0; u < kGroupWideOwn; ++u) {
    const int i = tid + u * kGroupWideThreads;
    own[u] = i < M ? eidx[i] - shift : -1;
  }
  for (int e = tid; e < E; e += kGroupWideThreads) cnt[e] = 0;
  __syncthreads();
#pragma unroll
  for (int u = 0; u < kGroupWideOwn; ++u)
    if (unsigned(own[u]) < unsigned(E)) atomicAdd(&cnt[own[u]], 1);
  for (int i = tid + kGroupWideOwn * kGroupWideThreads; i < M; i += kGroupWideThreads) {
    const int e = eidx[i] - shift;
    if (unsigned(e) < unsigned(E)) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  emit_moe_tasks<kGroupWideThreads>(cnt, cur, E, bm, tasks, n_tasks);
#pragma unroll
  for (int u = 0; u < kGroupWideOwn; ++u)
    if (unsigned(own[u]) < unsigned(E)) pairs[atomicAdd(&cur[own[u]], 1)] = tid + u * kGroupWideThreads;
  for (int i = tid + kGroupWideOwn * kGroupWideThreads; i < M; i += kGroupWideThreads) {
    const int e = eidx[i] - shift;
    if (unsigned(e) < unsigned(E)) pairs[atomicAdd(&cur[e], 1)] = i;
  }
}

// The same on sm_90 and later from a cluster of kGroupClusterBlocks such blocks, each counting a share of the pairs in
// its own shared memory: every block then reads all the blocks' counts through the cluster's (an expert's total, and
// its pairs the blocks before this one hold), block 0 writes the tasks of the totals, and each block places its pairs
// after those.  One block's tasks; an expert's pairs in an order of their own, which no result depends on.
constexpr int kGroupClusterBlocks = 8;

template <bool Filter>
__global__ void __launch_bounds__(kGroupWideThreads)
    k_moe_group_tasks_cluster(const int* __restrict__ eidx, int M, int E, int bm, int first, int* __restrict__ pairs,
                              MoeTask* __restrict__ tasks, int* __restrict__ n_tasks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  namespace cg = cooperative_groups;
  const cg::cluster_group cluster = cg::this_cluster();
  pdl_trigger();
  extern __shared__ int s_group[];  // [E] this block's pairs an expert has, [E] all blocks', [E] where its next goes
  int *cnt = s_group, *total = s_group + E, *cur = s_group + 2 * E;
  const int tid = threadIdx.x, rank = int(cluster.block_rank());
  const int shift = Filter ? first : 0, stride = kGroupClusterBlocks * kGroupWideThreads;
  const int i0 = rank * kGroupWideThreads + tid;
  int own[kGroupWideOwn];
#pragma unroll
  for (int u = 0; u < kGroupWideOwn; ++u) {
    const int i = i0 + u * stride;
    own[u] = i < M ? eidx[i] - shift : -1;
  }
  for (int e = tid; e < E; e += kGroupWideThreads) cnt[e] = 0;
  __syncthreads();
#pragma unroll
  for (int u = 0; u < kGroupWideOwn; ++u)
    if (unsigned(own[u]) < unsigned(E)) atomicAdd(&cnt[own[u]], 1);
  for (int i = i0 + kGroupWideOwn * stride; i < M; i += stride) {
    const int e = eidx[i] - shift;
    if (unsigned(e) < unsigned(E)) atomicAdd(&cnt[e], 1);
  }
  cluster.sync();
  for (int e = tid; e < E; e += kGroupWideThreads) {
    int before = 0, all = 0;
    for (int b = 0; b < kGroupClusterBlocks; ++b) {
      const int c = cluster.map_shared_rank(cnt, b)[e];
      before += b < rank ? c : 0;
      all += c;
    }
    total[e] = all;
    cur[e] = before;
  }
  cluster.sync();  // no block reads another's counts past this point: cnt is this block's again
  emit_moe_tasks<kGroupWideThreads>(total, cnt, E, bm, rank == 0 ? tasks : nullptr, rank == 0 ? n_tasks : nullptr);
  for (int e = tid; e < E; e += kGroupWideThreads) cur[e] += cnt[e];
  __syncthreads();
#pragma unroll
  for (int u = 0; u < kGroupWideOwn; ++u)
    if (unsigned(own[u]) < unsigned(E)) pairs[atomicAdd(&cur[own[u]], 1)] = i0 + u * stride;
  for (int i = i0 + kGroupWideOwn * stride; i < M; i += stride) {
    const int e = eidx[i] - shift;
    if (unsigned(e) < unsigned(E)) pairs[atomicAdd(&cur[e], 1)] = i;
  }
#endif
}

// A launch of k_moe_group_tasks_cluster for E experts: one cluster of kGroupClusterBlocks blocks, 3 E counts a block.
cudaLaunchConfig_t group_cluster_config(int E, cudaStream_t st, cudaLaunchAttribute* at) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(kGroupClusterBlocks);
  cfg.blockDim = dim3(kGroupWideThreads);
  cfg.dynamicSmemBytes = size_t(3) * E * sizeof(int);
  cfg.stream = st;
  at->id = cudaLaunchAttributeClusterDimension;
  at->val.clusterDim = {unsigned(kGroupClusterBlocks), 1, 1};
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return cfg;
}

void group_wide(const int* eidx, int M, int E, int bm, int first, const MoeScratch* sc, cudaStream_t st,
                bool cluster) {
  if (!cluster) {
    const size_t bytes = size_t(2) * E * sizeof(int);
    if (first < 0)
      k_moe_group_tasks_wide<false><<<1, kGroupWideThreads, bytes, st>>>(eidx, M, E, bm, 0, sc->pairs, sc->tasks,
                                                                         sc->n_tasks);
    else
      k_moe_group_tasks_wide<true><<<1, kGroupWideThreads, bytes, st>>>(eidx, M, E, bm, first, sc->pairs, sc->tasks,
                                                                        sc->n_tasks);
    return;
  }
  cudaLaunchAttribute at{};
  const cudaLaunchConfig_t cfg = group_cluster_config(E, st, &at);
  const auto err = first < 0 ? cudaLaunchKernelEx(&cfg, k_moe_group_tasks_cluster<false>, eidx, M, E, bm, 0,
                                                  sc->pairs, sc->tasks, sc->n_tasks)
                             : cudaLaunchKernelEx(&cfg, k_moe_group_tasks_cluster<true>, eidx, M, E, bm, first,
                                                  sc->pairs, sc->tasks, sc->n_tasks);
  if (err != cudaSuccess) {
    cudaGetLastError();  // the refused launch's error stays with this throw, not the next launch's check
    throw std::runtime_error(std::string("k_moe_group_tasks_cluster: ") + cudaGetErrorString(err));
  }
}

void group_tasks(const int* eidx, int M, int E, int bm, const MoeScratch* sc, cudaStream_t st, int first,
                 bool wide = false, const Launch* L = nullptr) {
  if (wide && M > kGroupThreads * 4)  // a prompt pass's pairs; a round's few keep the 256 threads
    return group_wide(eidx, M, E, bm, first, sc, st, moe_group_cluster_takes(E));
  const size_t bytes = size_t(2) * E * sizeof(int);
  if (L) {
    if (first < 0)
      launch_dependent_smem(k_moe_group_tasks<false>, dim3(1), dim3(kGroupThreads), bytes, *L, eidx, M, E, bm, 0,
                            sc->pairs, sc->tasks, sc->n_tasks);
    else
      launch_dependent_smem(k_moe_group_tasks<true>, dim3(1), dim3(kGroupThreads), bytes, *L, eidx, M, E, bm, first,
                            sc->pairs, sc->tasks, sc->n_tasks);
    return;
  }
  if (first < 0)
    k_moe_group_tasks<false><<<1, kGroupThreads, bytes, st>>>(eidx, M, E, bm, 0, sc->pairs, sc->tasks, sc->n_tasks);
  else
    k_moe_group_tasks<true><<<1, kGroupThreads, bytes, st>>>(eidx, M, E, bm, first, sc->pairs, sc->tasks, sc->n_tasks);
}

// A plan of one class (moe_task_plan's: its tasks from tasks[0], its count at n_tasks[0]) is the grouping above by its
// rows a task.
void group_tasks(const int* eidx, int M, int E, const MoeTaskPlan& plan, const MoeScratch* sc, cudaStream_t st,
                 int first) {
  if (plan.n == 1 && plan.off[0] == 0) return group_tasks(eidx, M, E, plan.tok[0], sc, st, first);
  const size_t bytes = size_t(2) * E * sizeof(int);
  if (first < 0)
    k_moe_group_task_classes<false><<<1, kGroupThreads, bytes, st>>>(eidx, M, E, plan, 0, sc->pairs, sc->tasks,
                                                                     sc->n_tasks);
  else
    k_moe_group_task_classes<true><<<1, kGroupThreads, bytes, st>>>(eidx, M, E, plan, first, sc->pairs, sc->tasks,
                                                                    sc->n_tasks);
}

// Whether the tiles moe_gate_up left (`grouped` the code of its plan, moe_task_plan_code, every one of `rows` rows in
// one chunk) serve a kernel whose plan has code `bm` over the same rows: they are its tiles where both hold all the
// rows an expert can have, as a row picks an expert once (one task an expert, the plans' tasks the same).
bool tiles_serve(int grouped, int bm, int rows) {
  return grouped != 0 && (grouped == bm || (grouped > 0 && bm > 0 && grouped >= rows && bm >= rows));
}

// The tasks of MXFP4 experts with bf16 inputs: a pass's by their experts' rows and the GPU's table `tuning`
// (moe_mxfp4_bf16_pass_plan), a round's (the K-split kernels) bm rows a task (moe_mxfp4_bm).
MoeTaskPlan mxfp4_bf16_plan(bool pass, int tuning, int M, int E, int rows) {
  if (pass) return moe_mxfp4_bf16_pass_plan(tuning, M, E, rows);
  const int bm = moe_mxfp4_bm(M, E);
  return moe_task_plan(bm, max_work_tiles(M, E, bm));
}

// Class k's tasks of a plan: sc with its tasks and count.
MoeScratch class_view(const MoeScratch& sc, const MoeTaskPlan& plan, int k) {
  MoeScratch v = sc;
  v.tasks = sc.tasks + plan.off[k];
  v.n_tasks = sc.n_tasks + k;
  return v;
}

template <bool MINS>
__global__ void __launch_bounds__(256)
    k_moe_stage_q8(const float* __restrict__ x, int ldx, int K, int8_t* __restrict__ q8_a, float* __restrict__ q8_d,
                   float* __restrict__ q8_s) {
  pdl_wait();
  pdl_trigger();
  const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int units = K >> 5;
  const int sub = lane & 7, g_in_warp = lane >> 3;
  const size_t row_at = size_t(r) * ldx;
  const bool aligned4 = (ldx & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
  for (int base = warp * 4; base < units; base += (int(blockDim.x) >> 5) * 4) {
    const int grp = base + g_in_warp;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (grp < units) {
      const float* src = x + row_at + size_t(grp) * 32 + 4 * sub;
      if (aligned4) v = *reinterpret_cast<const float4*>(src);
      else v = make_float4(src[0], src[1], src[2], src[3]);
    }
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (grp < units) {
      const float dg = q8_scale_of(m), values[4] = {v.x, v.y, v.z, v.w};
      int p[4];
      q8_of_group(values, dg, p);
      const int p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
      const uint32_t packed = uint32_t(uint8_t(int8_t(p0))) | (uint32_t(uint8_t(int8_t(p1))) << 8) |
                              (uint32_t(uint8_t(int8_t(p2))) << 16) | (uint32_t(uint8_t(int8_t(p3))) << 24);
      reinterpret_cast<uint32_t*>(q8_a + size_t(r) * K + size_t(grp) * 32)[sub] = packed;
      if (sub == 0) q8_d[size_t(r) * units + grp] = dg;
      if constexpr (MINS) {
        int s16 = p0 + p1 + p2 + p3;
        s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
        s16 += __shfl_xor_sync(0xffffffffu, s16, 2);
        if ((sub & 3) == 0) q8_s[(size_t(r) * units + grp) * 2 + (sub >> 2)] = dg * float(s16);
      }
    }
  }
}

// RELU2: an expert with no gate, rows of up alone -> relu^2 (device.cuh relu2 of limit).  Row blockIdx.x's groups of
// 32 values by gridDim.y blocks, each 32 groups at a time (a group's 8 threads 4 values each), staged by
// put_q8_quad_norm.
template <bool MINS, bool RELU2>
__global__ void __launch_bounds__(256)
    k_swiglu_moe_q8(const float* __restrict__ gu, int ld_gu, int I, int8_t* __restrict__ q8_a,
                    float* __restrict__ q8_d, float* __restrict__ q8_s, float limit) {
  pdl_wait();
  pdl_trigger();
  const int r = int(blockIdx.x), units = I >> 5, sub = int(threadIdx.x) & 7;
  const size_t row_at = size_t(r) * ld_gu;
  const bool aligned4 = (ld_gu & 3) == 0 && (I & 3) == 0 && (reinterpret_cast<uintptr_t>(gu) & 15u) == 0;
  Out o{nullptr, nullptr, nullptr, nullptr};
  o.q8 = q8_a, o.q8_d = q8_d, o.q8_sums = MINS ? q8_s : nullptr, o.q8_k = I;
  for (int grp = int(blockIdx.y * 32 + (threadIdx.x >> 3)); (grp & ~3) < units; grp += int(gridDim.y) * 32) {
    const bool in = grp < units;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (in) {
      const size_t off = size_t(grp) * 32 + 4 * sub;
      const float* gs = gu + row_at + off;
      const float* us = RELU2 ? gs : gs + I;
      float4 g4, u4;
      if (aligned4) {
        g4 = *reinterpret_cast<const float4*>(gs);
        u4 = *reinterpret_cast<const float4*>(us);
      } else {
        g4 = make_float4(gs[0], gs[1], gs[2], gs[3]);
        u4 = make_float4(us[0], us[1], us[2], us[3]);
      }
      if constexpr (RELU2)
        v = make_float4(relu2(g4.x, limit), relu2(g4.y, limit), relu2(g4.z, limit), relu2(g4.w, limit));
      else v = make_float4(silu(g4.x) * u4.x, silu(g4.y) * u4.y, silu(g4.z) * u4.z, silu(g4.w) * u4.w);
    }
    put_q8_quad_norm<true, false>(o, r, grp, v.x, v.y, v.z, v.w, in);
  }
}

__global__ void __launch_bounds__(256)
    k_moe_stage_bf16(const float* x, int ldx, int K, bf16* __restrict__ out) {
  pdl_trigger();
  pdl_wait();  // x: the kernel before
  const int r = blockIdx.x;
  const float* src = x + size_t(r) * ldx;
  bf16* dst = out + size_t(r) * K;
  const bool aligned4 = (ldx & 3) == 0 && (K & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
  if (aligned4) {
    const int k4 = K >> 2;
    for (int i = threadIdx.x; i < k4; i += blockDim.x) {
      const float4 v = reinterpret_cast<const float4*>(src)[i];
      const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
      const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
      reinterpret_cast<uint2*>(dst)[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&a),
                                                    *reinterpret_cast<const uint32_t*>(&b));
    }
  } else {
    for (int i = threadIdx.x; i < K; i += blockDim.x) dst[i] = __float2bfloat16_rn(src[i]);
  }
}

// out[r] (=|+=) sum_k ew[r, k] (down_buf[r, k] + bias[eidx[r, k]]): BIAS (gpt-oss's down biases, bias [E, H], null:
// none); the other instances read neither eidx nor bias.
// H16 (option moe_pairs_f16): the pairs in binary16 at down_buf (MoeScratch::down16), the same FMAs on their values.
template <bool H16 = false, bool BIAS = false>
__global__ void k_moe_weighted_sum(const float* down_buf, const float* ew, int top_k, int H, float* out, int ld_out,
                                   int accumulate, const int* eidx, const float* bias) {
  static_assert(!(H16 && BIAS));
  pdl_wait();
  pdl_trigger();
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (n >= H) return;
  float total = 0.f;
  const float* w = ew + size_t(r) * top_k;
  const size_t at = size_t(r) * top_k * H + n;
  for (int k = 0; k < top_k; ++k) {
    float v = H16 ? __half2float(reinterpret_cast<const __half*>(down_buf)[at + size_t(k) * H])
                  : down_buf[at + size_t(k) * H];
    if constexpr (BIAS)
      if (bias) v += bias[size_t(eidx[size_t(r) * top_k + k]) * H + n];
    total = __fmaf_rn(w[k], v, total);
  }
  float* dst = out + size_t(r) * ld_out + n;
  *dst = accumulate ? (*dst + total) : total;
}
// The weighted sum's instance for a layer's down biases (null: none) on float32 pairs
auto weighted_sum_kernel(const float* bias) {
  return bias ? k_moe_weighted_sum<false, true> : k_moe_weighted_sum<false, false>;
}

// Both reductions round and accumulate the same stored pairs in slot order.
template <bool H16>
__device__ __forceinline__ float4 weighted_slots(const float* down_buf, const float* s_w, int top_k, int H4,
                                                  size_t at) {
  float4 total = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int k = 0; k < top_k; ++k) {
    const float wk = s_w[k];
    float4 v;
    if constexpr (H16) {  // four binary16 pairs' values: 8 bytes
      const uint2 q = reinterpret_cast<const uint2*>(down_buf)[at + size_t(k) * H4];
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&q.x));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&q.y));
      v = make_float4(a.x, a.y, b.x, b.y);
    } else {
      v = reinterpret_cast<const float4*>(down_buf)[at + size_t(k) * H4];
    }
    total.x = __fmaf_rn(wk, v.x, total.x);
    total.y = __fmaf_rn(wk, v.y, total.y);
    total.z = __fmaf_rn(wk, v.z, total.z);
    total.w = __fmaf_rn(wk, v.w, total.w);
  }
  return total;
}

template <bool H16 = false>
__global__ void __launch_bounds__(256)
    k_moe_weighted_sum_vec4(const float* down_buf, const float* ew, int top_k, int H4, float* out, int ld_out4,
                            int accumulate) {
  pdl_wait();
  pdl_trigger();
  __shared__ float s_w[kMoeRouteMaxTopK];
  const int r = blockIdx.y;
  if (threadIdx.x < top_k) s_w[threadIdx.x] = ew[size_t(r) * top_k + threadIdx.x];
  __syncthreads();
  const int n4 = blockIdx.x * blockDim.x + threadIdx.x;
  if (n4 >= H4) return;
  float4 total = weighted_slots<H16>(down_buf, s_w, top_k, H4, size_t(r) * top_k * H4 + n4);
  float4* dst = reinterpret_cast<float4*>(out) + size_t(r) * ld_out4 + n4;
  if (accumulate) {
    const float4 cur = *dst;
    total.x += cur.x;
    total.y += cur.y;
    total.z += cur.z;
    total.w += cur.w;
  }
  *dst = total;
}

// Fused routed slot weighted sum + shared expert add (bit-identical to k_moe_weighted_sum_vec4<H16>(accumulate)
// followed by k_shared_add_vec4 with router (or weight 1 when router == nullptr) and base = accumulate ? nullptr :
// routed_out).  Safe in-place when x == input: every thread finishes reading input[r] before block512_sum's barrier
// and writes x[r] after.
template <bool H16 = false>
__global__ void __launch_bounds__(512)
    k_moe_weighted_sum_shared_vec4(const float* down_buf, const float* ew, int top_k, int H4, float* x,
                                   const float* input, const float* __restrict__ router, const float* expert,
                                   int accumulate) {
  const int tid = threadIdx.x;
  const int r = int(blockIdx.x);
  const float4* r4 = reinterpret_cast<const float4*>(router);
  const float4 r0 = router && tid < H4 ? r4[tid] : make_float4(0.f, 0.f, 0.f, 0.f);
  pdl_wait();
  pdl_trigger();

  __shared__ float s_w[kMoeRouteMaxTopK];
  if (tid < top_k) s_w[tid] = ew[size_t(r) * top_k + tid];

  const size_t row4 = size_t(r) * H4;
  float gate = 1.f;
  if (router) {
    const float4* in4 = reinterpret_cast<const float4*>(input) + row4;
    float dot = 0.f;
    for (int i4 = tid; i4 < H4; i4 += 512) {
      const float4 iv = in4[i4];
      const float4 rv = i4 == tid ? r0 : r4[i4];
      dot = __fmaf_rn(iv.x, rv.x, dot);
      dot = __fmaf_rn(iv.y, rv.y, dot);
      dot = __fmaf_rn(iv.z, rv.z, dot);
      dot = __fmaf_rn(iv.w, rv.w, dot);
    }
    // block512_sum synchronizes the CTA, making s_w visible to all threads before the weighted sum.
    gate = 1.f / (1.f + expf(-block512_sum(dot)));
  } else {
    __syncthreads();
  }
  const size_t db_row4 = size_t(r) * top_k * H4;
  const float4* exp4 = reinterpret_cast<const float4*>(expert) + row4;
  float4* dst4 = reinterpret_cast<float4*>(x) + row4;
  for (int i4 = tid; i4 < H4; i4 += 512) {
    float4 total = weighted_slots<H16>(down_buf, s_w, top_k, H4, db_row4 + i4);
    if (accumulate) {
      const float4 cur = dst4[i4];
      total.x = __fadd_rn(total.x, cur.x);
      total.y = __fadd_rn(total.y, cur.y);
      total.z = __fadd_rn(total.z, cur.z);
      total.w = __fadd_rn(total.w, cur.w);
    }
    const float4 ev = exp4[i4];
    dst4[i4] = make_float4(__fmaf_rn(gate, ev.x, total.x), __fmaf_rn(gate, ev.y, total.y),
                           __fmaf_rn(gate, ev.z, total.z), __fmaf_rn(gate, ev.w, total.w));
  }
}

// Whether the GGML block (packed) path launches its 8-bit staging and its weighted sum as programmatic dependents
// (launch_dependent).  It pays under an NVFP4 expert file's q8 rounds (measured as q8x in f78df819, A5's K1).  Elsewhere the early
// launches sit resident, waiting, beside the large dp4a gate|up kernels and take their SM slots: UD-Q2_K_XL's plain
// decoding lost 0.9% (IQ2_S's one-row gate|up +2.6%), so those launches stay plain there.  Either way the same bits.
inline bool packed_pdl(const Launch& L) { return nvfp4_rounds_of(opts(L)) == kNvfp4RoundsQ8; }

// The weighted sum of a chunk's down pairs: k_moe_weighted_sum, or (option moe_q8_fast, prompt passes) its float4
// form, the same FMAs in the same order four columns a thread; pdl: as a programmatic dependent (packed_pdl).
// down16 (option moe_pairs_f16): the pairs in binary16 there instead of down_buf's float32.  bias [E, H] (null: none):
// the experts' down biases, eidx the chunk's pairs' experts; k_moe_weighted_sum's BIAS instance alone adds them, on
// float32 pairs (a layer with down biases keeps those: moe_layer).
inline void launch_weighted_sum(const float* down_buf, const float* ew, int rows, int top_k, int H, float* out,
                                int ld_out, bool accumulate, const Launch& L, bool pdl = true,
                                const __half* down16 = nullptr, const int* eidx = nullptr,
                                const float* bias = nullptr) {
  if (bias && down16) throw std::logic_error("moe_down: down biases on binary16 pairs");
  const float* src = down16 ? reinterpret_cast<const float*>(down16) : down_buf;
  const bool vec4 = !bias && opts(L).moe_q8_fast && !L.round_rows && top_k <= kMoeRouteMaxTopK && (H & 3) == 0 &&
                    (ld_out & 3) == 0 && (reinterpret_cast<uintptr_t>(src) & (down16 ? 7u : 15u)) == 0 &&
                    (reinterpret_cast<uintptr_t>(out) & 15u) == 0;
  const int acc = int(accumulate);
  if (vec4) {
    const int H4 = H >> 2;
    const dim3 grid(ceil_div(H4, 256), rows);
    auto kernel = down16 ? k_moe_weighted_sum_vec4<true> : k_moe_weighted_sum_vec4<false>;
    if (pdl) launch_dependent(kernel, grid, dim3(256), L, src, ew, top_k, H4, out, ld_out >> 2, acc);
    else kernel<<<grid, 256, 0, L.st>>>(src, ew, top_k, H4, out, ld_out >> 2, acc);
  } else {
    const dim3 grid(ceil_div(H, 256), rows);
    auto kernel = bias ? weighted_sum_kernel(bias) : down16 ? k_moe_weighted_sum<true> : k_moe_weighted_sum<false>;
    if (pdl) launch_dependent(kernel, grid, dim3(256), L, src, ew, top_k, H, out, ld_out, acc, eidx, bias);
    else kernel<<<grid, 256, 0, L.st>>>(src, ew, top_k, H, out, ld_out, acc, eidx, bias);
  }
}

// ---- Tensor Core NVFP4 MoE (mma_bf16 m16n8k16, exact e2m1 * e4m3 in bf16) -----------------
// Unified bit-identical math across R=1 (DIRECT_R1), R=2..16, and R=256 (compacted 16-row tasks).  MACT: the fused
// activation mact's (moe_act_val: gpt-oss's and GELU's instances), mact at the end where the other instances read
// none.
template <int SPAN, bool FUSE_ACT, bool IS_DOWN, bool DIRECT_R1, int NW, int NT, bool MACT = false,
          bool GROUPED = false>
__global__ void __launch_bounds__(32 * NW)
    k_moe_nvfp4_mma(const float* x, int ldx, const bf16* bf16_a, const uint8_t* __restrict__ Q,
                    const uint8_t* __restrict__ S, const float* __restrict__ RS, int N_exp, int I_or_H, int K,
                    const int* eidx, const MoeTask* tasks, const int* n_tasks, const int* pairs, int top_k,
                    float situ_beta, float situ_linear_beta, float* __restrict__ out, int ld_out,
                    const float* ew = nullptr, int* counts = nullptr, float* __restrict__ final_out = nullptr,
                    int accumulate = 0, MoeAct mact = {}, ExpertGroupTable gt = {}, ExpertGroupTable gt_up = {}) {
  pdl_trigger();
  pdl_wait();  // x or bf16_a, the experts and the tasks: the kernels before
  static constexpr int VPL = SPAN / 4, WORDS = VPL / 8, BW = VPL / 2;
  static constexpr int THREADS = 32 * NW;
  static constexpr int SM_ROWS = DIRECT_R1 ? 1 : 16;
  static_assert(!DIRECT_R1 || !IS_DOWN || NW * 8 * NT == 32, "DIRECT_R1 fused down combine expects 32 cols/CTA");
  static_assert(!MACT || (FUSE_ACT && !IS_DOWN));

  int e, nb;
  int r1_pid = 0, r1_rid = 0;
  __shared__ alignas(16) bf16 sm_x[2][SM_ROWS][SPAN];
  __shared__ int s_pids[SM_ROWS];
  __shared__ int s_rids[SM_ROWS];
  __shared__ const uint8_t* s_gq;
  __shared__ const uint8_t* s_gs;
  __shared__ const float* s_grs;
  __shared__ const uint8_t* s_gq1;
  __shared__ const uint8_t* s_gs1;
  __shared__ const float* s_grs1;
  __shared__ int s_ge;

  if constexpr (DIRECT_R1) {
    e = eidx[blockIdx.y];
    if (e < 0) return;  // a pair handed to the CPU (hybrid_publish): no expert of these planes
    nb = 1;
    r1_pid = int(blockIdx.y);
    r1_rid = IS_DOWN ? int(blockIdx.y) : 0;
  } else {
    const int tid_y = int(blockIdx.y);
    if (tid_y >= *n_tasks) return;
    const MoeTask tk = tasks[tid_y];
    e = tk.expert;
    nb = tk.nb;
    if (int(threadIdx.x) < nb) {
      const int pid = pairs[tk.p0 + int(threadIdx.x)];
      s_pids[threadIdx.x] = pid;
      s_rids[threadIdx.x] = IS_DOWN ? pid : (pid / top_k);
    }
  }
  if constexpr (GROUPED) {
    if (threadIdx.x == 0) {
      const int grp = e / gt.group_experts;
      const int local_e = e - grp * gt.group_experts;
      const uint8_t* base = gt.group_base[grp];
      s_gq = base + gt.data_off;
      s_gs = base + gt.scales_off;
      s_grs = gt.has_rs ? reinterpret_cast<const float*>(base + gt.rs_off) : nullptr;
      s_ge = local_e;
      if constexpr (FUSE_ACT) {
        if (gt_up.group_base) {
          const uint8_t* base1 = (gt_up.group_base == gt.group_base && gt_up.group_experts == gt.group_experts)
                                     ? base
                                     : gt_up.group_base[e / gt_up.group_experts];
          s_gq1 = base1 + gt_up.data_off;
          s_gs1 = base1 + gt_up.scales_off;
          s_grs1 = gt_up.has_rs ? reinterpret_cast<const float*>(base1 + gt_up.rs_off) : nullptr;
        } else {
          s_gq1 = nullptr;
          s_gs1 = nullptr;
          s_grs1 = nullptr;
        }
      }
    }
  }
  if constexpr (GROUPED || !DIRECT_R1) __syncthreads();

  if constexpr (GROUPED) {
    Q = s_gq;
    S = s_gs;
    RS = s_grs;
  }
  const int we = GROUPED ? s_ge : e;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const int n_base = (int(blockIdx.x) * NW + warp) * 8 * NT;
  const int spans = K / SPAN;
  const float rs = RS ? RS[we] : 1.f;
  const float rs_u = (FUSE_ACT && GROUPED && s_gq1) ? (s_grs1 ? s_grs1[we] : 1.f) : rs;

  const uint8_t *qp0[NT], *sp0[NT];
  const uint8_t *qp1[FUSE_ACT ? NT : 1], *sp1[FUSE_ACT ? NT : 1];
  bool wv0[NT];
  float acc0[NT][4], acc1[FUSE_ACT ? NT : 1][4];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int col = n_base + i * 8 + g;
    wv0[i] = col < N_work;
    const size_t r0 = size_t(we) * N_exp + min(col, N_exp - 1);
    qp0[i] = Q + r0 * (K >> 1) + (VPL / 2) * t4;
    sp0[i] = S + r0 * (K >> 4) + (VPL / 16) * t4;
    acc0[i][0] = acc0[i][1] = acc0[i][2] = acc0[i][3] = 0.f;
    if constexpr (FUSE_ACT) {
      if (GROUPED && s_gq1) {
        qp1[i] = s_gq1 + r0 * (K >> 1) + (VPL / 2) * t4;
        sp1[i] = s_gs1 + r0 * (K >> 4) + (VPL / 16) * t4;
      } else {
        const size_t r1 = size_t(we) * N_exp + min(col + I_or_H, N_exp - 1);
        qp1[i] = Q + r1 * (K >> 1) + (VPL / 2) * t4;
        sp1[i] = S + r1 * (K >> 4) + (VPL / 16) * t4;
      }
      acc1[i][0] = acc1[i][1] = acc1[i][2] = acc1[i][3] = 0.f;
    }
  }

  const bool x_aligned4 = !bf16_a && (ldx & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
  auto stage = [&](int buf, int k) {
    if constexpr (!DIRECT_R1) {
      if (bf16_a) {
        constexpr int chunks = SPAN / 8;  // 16 bytes = 8 bf16 values
        for (int idx = threadIdx.x; idx < nb * chunks; idx += THREADS) {
          const int b = idx / chunks;
          const int c = idx - b * chunks;
          cp_async16(&sm_x[buf][b][8 * c], bf16_a + size_t(s_rids[b]) * K + k + 8 * c);
        }
        cp_async_commit();
      } else if (x_aligned4) {
        constexpr int chunks4 = SPAN / 4;  // 4 floats -> 4 bf16 (8 bytes), bit-identical to __float2bfloat16_rn
        for (int idx = threadIdx.x; idx < nb * chunks4; idx += THREADS) {
          const int b = idx / chunks4;
          const int c = idx - b * chunks4;
          const float4 v = *reinterpret_cast<const float4*>(x + size_t(s_rids[b]) * ldx + k + 4 * c);
          const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
          const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
          *reinterpret_cast<uint2*>(&sm_x[buf][b][4 * c]) =
              make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        }
      } else {
        for (int idx = threadIdx.x; idx < nb * SPAN; idx += THREADS) {
          const int b = idx / SPAN;
          const int j = idx - b * SPAN;
          sm_x[buf][b][j] = __float2bfloat16_rn(x[size_t(s_rids[b]) * ldx + k + j]);
        }
      }
    }
  };

  // Decode one fp4x8 word (4 bf16x2 regs) at a time and feed two mma_bf16 steps immediately:
  // keeps exact K-accumulation order (0.00e+00 vs R=1/R=256/serial) while slashing registers from ~89 to ~56.
  // A span's weights and scales, loaded one span ahead of their products (the next span's loads are in flight while
  // this span's mma run: twice the bytes in flight a warp, the same products in the same order).
  struct Wspan {
    uint32_t wq[NT][WORDS];
    uint32_t sc[NT];
  };
  auto load_w = [&](const uint8_t* const* qp, const uint8_t* const* sp, int k, Wspan& w) {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      if constexpr (SPAN == 128) {
        const uint4 v = wv0[i] ? ldg_stream(qp[i] + (k >> 1)) : make_uint4(0, 0, 0, 0);
        w.wq[i][0] = v.x, w.wq[i][1] = v.y, w.wq[i][2] = v.z, w.wq[i][3] = v.w;
        w.sc[i] = wv0[i] ? *reinterpret_cast<const uint16_t*>(sp[i] + (k >> 4)) : 0u;
      } else {
        const uint2 v = wv0[i] ? ldg_stream2(qp[i] + (k >> 1)) : make_uint2(0, 0);
        w.wq[i][0] = v.x, w.wq[i][1] = v.y;
        w.sc[i] = wv0[i] ? sp[i][k >> 4] : 0u;
      }
    }
  };
  auto mma_half = [&](const Wspan& w, const uint32_t* av, const uint32_t* bv, float (*acc)[4]) {
    const auto& wq = w.wq;
    const auto& sc = w.sc;
#pragma unroll
    for (int i = 0; i < NT; ++i) {
#pragma unroll
      for (int b = 0; b < VPL / 16; ++b) {
        const __nv_bfloat162 s2 = e4m3_bf16x2((sc[i] >> (8 * b)) & 0xFFu);
#pragma unroll
        for (int q_in_b = 0; q_in_b < 2; ++q_in_b) {
          const int q = 2 * b + q_in_b;
          uint32_t bw[4];
          fp4x8_to_bf16(wq[i][q], bw);
#pragma unroll
          for (int e4 = 0; e4 < 4; ++e4) bw[e4] = bf16x2_mul(bw[e4], s2);
          const uint32_t a0[4] = {av[4 * q], DIRECT_R1 ? 0u : bv[4 * q], av[4 * q + 1],
                                  DIRECT_R1 ? 0u : bv[4 * q + 1]};
          const uint32_t bf0[2] = {bw[0], bw[1]};
          mma_bf16(acc[i], a0, bf0);
          const uint32_t a1[4] = {av[4 * q + 2], DIRECT_R1 ? 0u : bv[4 * q + 2], av[4 * q + 3],
                                  DIRECT_R1 ? 0u : bv[4 * q + 3]};
          const uint32_t bf1[2] = {bw[2], bw[3]};
          mma_bf16(acc[i], a1, bf1);
        }
      }
    }
  };

  const bool ra = g < nb, rb = !DIRECT_R1 && ((g + 8) < nb);
  const bool works = n_base < N_work;
  // One row (DIRECT_R1) loads a span ahead; more rows keep a span's loads beside its products (ahead measured 1-2%
  // slower on 3-7 row rounds there: the registers, where the rows already keep a warp's loads busy).
  constexpr bool kAhead = DIRECT_R1;
  // One row loads two spans ahead (a0/a1 hold span s + 1 while span s + 2 loads): one row's 4-5 warps an SM keep too
  // few bytes in flight with one (RTX 5090 Inkling-2-Mini decode +1.1% over one ahead).
  constexpr bool kAhead2 = DIRECT_R1;
  Wspan w0, w1;  // w1 unused (and dead) unless FUSE_ACT
  Wspan a0, a1;  // span s + 1 (kAhead2)
  if (kAhead && works) {
    load_w(qp0, sp0, 0, w0);
    if constexpr (FUSE_ACT) load_w(qp1, sp1, 0, w1);
    if constexpr (kAhead2) {
      if (spans > 1) {
        load_w(qp0, sp0, SPAN, a0);
        if constexpr (FUSE_ACT) load_w(qp1, sp1, SPAN, a1);
      }
    }
  }
  if constexpr (!DIRECT_R1) stage(0, 0);
  for (int s_idx = 0; s_idx < spans; ++s_idx) {
    if constexpr (!DIRECT_R1) {
      if (bf16_a) cp_async_wait<0>();
      __syncthreads();
      if (s_idx + 1 < spans) stage((s_idx + 1) & 1, (s_idx + 1) * SPAN);
    }
    if (n_base < N_work) {
      uint32_t av[BW];
      uint32_t bv[DIRECT_R1 ? 1 : BW];
      if constexpr (DIRECT_R1) {
        // Direct L1/L2 load for the 4 active lanes (g == 0): zero shared memory and zero barriers in the K loop.
        if (ra) {
          if (bf16_a) {
            const bf16* bp = bf16_a + size_t(r1_rid) * K + s_idx * SPAN + VPL * t4;
#pragma unroll
            for (int q = 0; q < VPL / 8; ++q) {
              const uint4 va = reinterpret_cast<const uint4*>(bp)[q];
              av[4 * q] = va.x, av[4 * q + 1] = va.y, av[4 * q + 2] = va.z, av[4 * q + 3] = va.w;
            }
          } else {
            const float* xp = x + size_t(r1_rid) * ldx + s_idx * SPAN + VPL * t4;
            if (x_aligned4) {
#pragma unroll
              for (int q = 0; q < VPL / 4; ++q) {
                const float4 v = reinterpret_cast<const float4*>(xp)[q];
                const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
                const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
                av[2 * q] = *reinterpret_cast<const uint32_t*>(&lo);
                av[2 * q + 1] = *reinterpret_cast<const uint32_t*>(&hi);
              }
            } else {
#pragma unroll
              for (int q = 0; q < VPL / 2; ++q) {
                const __nv_bfloat162 p = __floats2bfloat162_rn(xp[2 * q], xp[2 * q + 1]);
                av[q] = *reinterpret_cast<const uint32_t*>(&p);
              }
            }
          }
        } else {
#pragma unroll
          for (int q = 0; q < BW; ++q) av[q] = 0u;
        }
      } else {
        const int buf = s_idx & 1;
        const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int q = 0; q < VPL / 8; ++q) {
          const uint4 va = ra ? *reinterpret_cast<const uint4*>(&sm_x[buf][g][VPL * t4 + 8 * q]) : z;
          av[4 * q] = va.x, av[4 * q + 1] = va.y, av[4 * q + 2] = va.z, av[4 * q + 3] = va.w;
          const uint4 vb = rb ? *reinterpret_cast<const uint4*>(&sm_x[buf][g + 8][VPL * t4 + 8 * q]) : z;
          bv[4 * q] = vb.x, bv[4 * q + 1] = vb.y, bv[4 * q + 2] = vb.z, bv[4 * q + 3] = vb.w;
        }
      }
      Wspan n0, n1;
      const int ahead = kAhead2 ? 2 : 1;
      const bool more = kAhead && s_idx + ahead < spans;
      if (!kAhead) {
        load_w(qp0, sp0, s_idx * SPAN, w0);
        if constexpr (FUSE_ACT) load_w(qp1, sp1, s_idx * SPAN, w1);
      }
      if (more) {
        const int kn = (s_idx + ahead) * SPAN;
        load_w(qp0, sp0, kn, n0);
        if constexpr (FUSE_ACT) load_w(qp1, sp1, kn, n1);
      }
      mma_half(w0, av, bv, acc0);
      if constexpr (FUSE_ACT) mma_half(w1, av, bv, acc1);
      if constexpr (kAhead2) {
        w0 = a0;
        if constexpr (FUSE_ACT) w1 = a1;
        if (more) {
          a0 = n0;
          if constexpr (FUSE_ACT) a1 = n1;
        }
      } else if (more) {
        w0 = n0;
        if constexpr (FUSE_ACT) w1 = n1;
      }
    }
  }

  if (n_base < N_work) {
#pragma unroll
    for (int e_row = 0; e_row < (DIRECT_R1 ? 2 : 4); e_row += 2) {
      const int b = g + (e_row >> 1) * 8;
      if (b >= nb) continue;
      const size_t out_row = size_t(DIRECT_R1 ? r1_pid : s_pids[b]) * ld_out;
#pragma unroll
      for (int i = 0; i < NT; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int col = n_base + i * 8 + 2 * t4 + j;
          if (col < N_work) {
            const float gv = acc0[i][e_row + j] * rs;
            if constexpr (FUSE_ACT) {
              const float uv = acc1[i][e_row + j] * rs_u;
              // moe_act_val and situ_val apart: moe_act_of's reference to the unread mact reorders two instructions
              // of sm_100's and sm_120's <SPAN, true, false, true, 2, 1>
              if constexpr (MACT) out[out_row + col] = moe_act_val(mact, gv, uv, e, col, I_or_H);
              else out[out_row + col] = situ_val(gv, uv, situ_beta, situ_linear_beta);
            } else {
              out[out_row + col] = gv;
            }
          }
        }
      }
    }
  }

  // Optional deterministic last-block combine for DIRECT_R1 down projection: reduces the top_k expert partials in
  // fixed k = 0..top_k-1 order through L2 (__ldcg), bit-identical to k_moe_weighted_sum without a second launch.
  if constexpr (DIRECT_R1 && IS_DOWN) {
    if (counts) {
      __threadfence();
      __syncthreads();
      __shared__ int finish;
      if (threadIdx.x == 0) {
        int* c = counts + blockIdx.x;
        finish = atomicAdd(c, 1) == top_k - 1;
        if (finish) {
          __threadfence();
          *c = 0;
        }
      }
      __syncthreads();
      if (finish && warp == 0) {
        const int col = int(blockIdx.x) * (NW * 8 * NT) + lane;
        if (col < N_exp) {
          float total = 0.f;
          for (int k = 0; k < top_k; ++k) total = __fmaf_rn(ew[k], __ldcg(out + size_t(k) * ld_out + col), total);
          float* dst = final_out + col;
          *dst = accumulate ? (*dst + total) : total;
        }
      }
    }
  }
}

// ---- NVFP4 MoE prompt passes, 64 rows a task (mma_bf16 m16n8k16, every architecture) -------------------------
// k_moe_nvfp4_mma's 16-row tasks read every expert's weights (and decode them, e2m1 * e4m3 into bf16) once a 16 rows
// of the pass: a 17K-row Qwen4-35B-A3B pass's ~530 pairs an expert ~34 times.  Here a task is up to 16 MT rows of one
// expert: warp w takes columns NT 8 wide as there, and the span's decoded weights feed MT row tiles of the staged rows
// (bf16, padded rows: the A fragments' 16-byte loads 4 wavefronts a warp), so a weight is read and decoded once a
// task.  Each (row, column) sum takes the same A and B fragments in the same K order as k_moe_nvfp4_mma (lane t4's
// VPL values of a span, word q's two k16 steps after one another, spans in order), and a row's mma sums do not depend
// on the other rows of its tile: the 16-row kernel's bits, whatever the task's rows (cuda_op_test checks).  The rows
// stage through a double buffer by cp.async (k_moe_stage_bf16's rows); the weights of span s + 1 load while span s's
// products run.  Row tiles past the task's rows are skipped (the rows a task holds are uniform over the block).
template <int SPAN, bool FUSE_ACT, bool IS_DOWN, int NW, int NT, int MT, bool MACT = false, bool GROUPED = false>
__global__ void __launch_bounds__(32 * NW)
    k_moe_nvfp4_mma_wide(const bf16* bf16_a, const uint8_t* __restrict__ Q, const uint8_t* __restrict__ S,
                         const float* __restrict__ RS, int N_exp, int I_or_H, int K, const MoeTask* tasks,
                         const int* n_tasks, const int* pairs, int top_k, float situ_beta, float situ_linear_beta,
                         float* __restrict__ out, int ld_out, MoeAct mact = {}, ExpertGroupTable gt = {},
                         ExpertGroupTable gt_up = {}) {
  pdl_trigger();
  pdl_wait();  // the staged rows, the experts and the tasks: the kernels before
  static constexpr int VPL = SPAN / 4, WORDS = VPL / 8;
  static constexpr int THREADS = 32 * NW, ROWS = 16 * MT, PITCH = SPAN + 8;
  static_assert(ROWS <= THREADS && !(MACT && (!FUSE_ACT || IS_DOWN)));
  __shared__ alignas(16) bf16 sm_x[2][ROWS][PITCH];
  __shared__ int s_pids[ROWS];
  __shared__ int s_rids[ROWS];
  __shared__ const uint8_t* s_gq;
  __shared__ const uint8_t* s_gs;
  __shared__ const float* s_grs;
  __shared__ const uint8_t* s_gq1;
  __shared__ const uint8_t* s_gs1;
  __shared__ const float* s_grs1;
  __shared__ int s_ge;

  if (int(blockIdx.y) >= *n_tasks) return;
  const MoeTask tk = tasks[blockIdx.y];
  const int e = tk.expert, nb = tk.nb;
  if (int(threadIdx.x) < nb) {
    const int pid = pairs[tk.p0 + int(threadIdx.x)];
    s_pids[threadIdx.x] = pid;
    s_rids[threadIdx.x] = IS_DOWN ? pid : (pid / top_k);
  }
  if constexpr (GROUPED) {
    if (threadIdx.x == 0) {
      const int grp = e / gt.group_experts;
      const uint8_t* base = gt.group_base[grp];
      s_gq = base + gt.data_off;
      s_gs = base + gt.scales_off;
      s_grs = gt.has_rs ? reinterpret_cast<const float*>(base + gt.rs_off) : nullptr;
      s_ge = e - grp * gt.group_experts;
      if constexpr (FUSE_ACT) {
        if (gt_up.group_base) {
          const uint8_t* base1 = (gt_up.group_base == gt.group_base && gt_up.group_experts == gt.group_experts)
                                     ? base
                                     : gt_up.group_base[e / gt_up.group_experts];
          s_gq1 = base1 + gt_up.data_off;
          s_gs1 = base1 + gt_up.scales_off;
          s_grs1 = gt_up.has_rs ? reinterpret_cast<const float*>(base1 + gt_up.rs_off) : nullptr;
        } else {
          s_gq1 = nullptr;
          s_gs1 = nullptr;
          s_grs1 = nullptr;
        }
      }
    }
  }
  __syncthreads();
  if constexpr (GROUPED) {
    Q = s_gq;
    S = s_gs;
    RS = s_grs;
  }
  const int we = GROUPED ? s_ge : e;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const int n_base = (int(blockIdx.x) * NW + warp) * 8 * NT;
  const int spans = K / SPAN;
  const float rs = RS ? RS[we] : 1.f;
  const float rs_u = (FUSE_ACT && GROUPED && s_gq1) ? (s_grs1 ? s_grs1[we] : 1.f) : rs;
  const bool works = n_base < N_work;
  const int tiles = (nb + 15) >> 4;  // row tiles holding rows (uniform)

  const uint8_t *qp0[NT], *sp0[NT];
  const uint8_t *qp1[FUSE_ACT ? NT : 1], *sp1[FUSE_ACT ? NT : 1];
  bool wv0[NT];
  float acc0[MT][NT][4], acc1[MT][FUSE_ACT ? NT : 1][4];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int col = n_base + i * 8 + g;
    wv0[i] = col < N_work;
    const size_t r0 = size_t(we) * N_exp + min(col, N_exp - 1);
    qp0[i] = Q + r0 * (K >> 1) + (VPL / 2) * t4;
    sp0[i] = S + r0 * (K >> 4) + (VPL / 16) * t4;
    if constexpr (FUSE_ACT) {
      if (GROUPED && s_gq1) {
        qp1[i] = s_gq1 + r0 * (K >> 1) + (VPL / 2) * t4;
        sp1[i] = s_gs1 + r0 * (K >> 4) + (VPL / 16) * t4;
      } else {
        const size_t r1 = size_t(we) * N_exp + min(col + I_or_H, N_exp - 1);
        qp1[i] = Q + r1 * (K >> 1) + (VPL / 2) * t4;
        sp1[i] = S + r1 * (K >> 4) + (VPL / 16) * t4;
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      acc0[m][i][0] = acc0[m][i][1] = acc0[m][i][2] = acc0[m][i][3] = 0.f;
      if constexpr (FUSE_ACT) acc1[m][i][0] = acc1[m][i][1] = acc1[m][i][2] = acc1[m][i][3] = 0.f;
    }

  // Rows past nb are never read (their fragments are zeros, as k_moe_nvfp4_mma's).
  auto stage = [&](int buf, int k) {
    constexpr int chunks = SPAN / 8;  // 16 bytes = 8 bf16 values
    for (int idx = threadIdx.x; idx < nb * chunks; idx += THREADS) {
      const int b = idx / chunks, c = idx - b * chunks;
      cp_async16(&sm_x[buf][b][8 * c], bf16_a + size_t(s_rids[b]) * K + k + 8 * c);
    }
    cp_async_commit();
  };
  struct Wspan {
    uint32_t wq[NT][WORDS];
    uint32_t sc[NT];
  };
  auto load_w = [&](const uint8_t* const* qp, const uint8_t* const* sp, int k, Wspan& w) {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      if constexpr (SPAN == 128) {
        const uint4 v = wv0[i] ? ldg_stream(qp[i] + (k >> 1)) : make_uint4(0, 0, 0, 0);
        w.wq[i][0] = v.x, w.wq[i][1] = v.y, w.wq[i][2] = v.z, w.wq[i][3] = v.w;
        w.sc[i] = wv0[i] ? *reinterpret_cast<const uint16_t*>(sp[i] + (k >> 4)) : 0u;
      } else {
        const uint2 v = wv0[i] ? ldg_stream2(qp[i] + (k >> 1)) : make_uint2(0, 0);
        w.wq[i][0] = v.x, w.wq[i][1] = v.y;
        w.sc[i] = wv0[i] ? sp[i][k >> 4] : 0u;
      }
    }
  };
  // Word q of the span: its decoded weights (k_moe_nvfp4_mma's), then every row tile's two k16 steps on them.
  auto mma_span = [&](const Wspan& w, const Wspan& w1, int buf) {
#pragma unroll
    for (int q = 0; q < WORDS; ++q) {
      uint32_t bw[NT][4], bu[FUSE_ACT ? NT : 1][4];
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const __nv_bfloat162 s2 = e4m3_bf16x2((w.sc[i] >> (8 * (q >> 1))) & 0xFFu);
        fp4x8_to_bf16(w.wq[i][q], bw[i]);
#pragma unroll
        for (int e4 = 0; e4 < 4; ++e4) bw[i][e4] = bf16x2_mul(bw[i][e4], s2);
        if constexpr (FUSE_ACT) {
          const __nv_bfloat162 u2 = e4m3_bf16x2((w1.sc[i] >> (8 * (q >> 1))) & 0xFFu);
          fp4x8_to_bf16(w1.wq[i][q], bu[i]);
#pragma unroll
          for (int e4 = 0; e4 < 4; ++e4) bu[i][e4] = bf16x2_mul(bu[i][e4], u2);
        }
      }
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        if (m >= tiles) break;
        const int ra = 16 * m + g, rb = ra + 8;
        const uint4 z = make_uint4(0, 0, 0, 0);
        const uint4 va = ra < nb ? *reinterpret_cast<const uint4*>(&sm_x[buf][ra][VPL * t4 + 8 * q]) : z;
        const uint4 vb = rb < nb ? *reinterpret_cast<const uint4*>(&sm_x[buf][rb][VPL * t4 + 8 * q]) : z;
        const uint32_t a0[4] = {va.x, vb.x, va.y, vb.y}, a1[4] = {va.z, vb.z, va.w, vb.w};
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const uint32_t b0[2] = {bw[i][0], bw[i][1]}, b1[2] = {bw[i][2], bw[i][3]};
          mma_bf16(acc0[m][i], a0, b0);
          mma_bf16(acc0[m][i], a1, b1);
          if constexpr (FUSE_ACT) {
            const uint32_t c0[2] = {bu[i][0], bu[i][1]}, c1[2] = {bu[i][2], bu[i][3]};
            mma_bf16(acc1[m][i], a0, c0);
            mma_bf16(acc1[m][i], a1, c1);
          }
        }
      }
    }
  };

  Wspan w0, w1;  // span s (w1: FUSE_ACT's up rows)
  if (works) {
    load_w(qp0, sp0, 0, w0);
    if constexpr (FUSE_ACT) load_w(qp1, sp1, 0, w1);
  }
  stage(0, 0);
  for (int s_idx = 0; s_idx < spans; ++s_idx) {
    cp_async_wait<0>();
    __syncthreads();  // span s's rows landed; buffer (s + 1) & 1 free (read at s - 1)
    if (s_idx + 1 < spans) stage((s_idx + 1) & 1, (s_idx + 1) * SPAN);
    if (works) {
      Wspan n0, n1;
      const bool more = s_idx + 1 < spans;
      if (more) {
        load_w(qp0, sp0, (s_idx + 1) * SPAN, n0);
        if constexpr (FUSE_ACT) load_w(qp1, sp1, (s_idx + 1) * SPAN, n1);
      }
      mma_span(w0, w1, s_idx & 1);
      if (more) {
        w0 = n0;
        if constexpr (FUSE_ACT) w1 = n1;
      }
    }
  }

  if (!works) return;
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    if (m >= tiles) break;
#pragma unroll
    for (int e_row = 0; e_row < 4; e_row += 2) {
      const int b = 16 * m + g + (e_row >> 1) * 8;
      if (b >= nb) continue;
      float* orow = out + size_t(s_pids[b]) * ld_out;
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int col = n_base + i * 8 + 2 * t4;
        if constexpr (FUSE_ACT) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            if (col + j >= N_work) continue;  // moe_act_val reads the column's biases
            const float gv = acc0[m][i][e_row + j] * rs, uv = acc1[m][i][e_row + j] * rs_u;
            if constexpr (MACT) orow[col + j] = moe_act_val(mact, gv, uv, e, col + j, I_or_H);
            else orow[col + j] = situ_val(gv, uv, situ_beta, situ_linear_beta);
          }
        } else {  // a lane's two adjacent columns in one 8-byte store where it can (down: 1-2% faster)
          const float v0 = acc0[m][i][e_row] * rs, v1 = acc0[m][i][e_row + 1] * rs;
          float* dst = orow + col;
          if (col + 1 < N_work && (reinterpret_cast<uintptr_t>(dst) & 7u) == 0) {
            *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
          } else {
            if (col < N_work) dst[0] = v0;
            if (col + 1 < N_work) dst[1] = v1;
          }
        }
      }
    }
  }
}

// ---- NVFP4 expert products a column at a time (all pass sizes) ----------------
// A warp takes kVecRows weight rows of one expert (FUSE_ACT: two columns' gate and up rows); lane l takes the
// 16-value groups l, l + 32, ... of K, each group's sum of fp4 * x in value order times its e4m3 scale into the
// lane's float32 sum, then the warp's xor tree and the expert's scale.  Every routed (row, expert) pair's sums are
// these, in this order, whichever other rows the round holds: a column's bits do not depend on the round's width
// (plain decode == speculative verify).  float32 activations (no bf16 staging); weights read once a block for up
// to BMAX pairs of the expert.
constexpr int kVecWarps = 4, kVecRows = 4;

template <bool FUSE_ACT, bool IS_DOWN, int BMAX>
__device__ __forceinline__ void nvfp4_vec_products(const float* x, int ldx, const uint8_t* Q, const uint8_t* S,
                                                    const float* RS, int N_exp, int I_or_H, int K, int top_k, int e,
                                                    const int (&pid)[BMAX], int nb, int c0,
                                                    float (&acc)[BMAX][kVecRows]) {
  const int lane = threadIdx.x & 31;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const uint8_t* qr[kVecRows];
  const uint8_t* sr[kVecRows];
#pragma unroll
  for (int i = 0; i < kVecRows; ++i) {
    const int col = min(c0 + (FUSE_ACT ? i / 2 : i), N_work - 1);
    const int row = FUSE_ACT && (i & 1) ? col + I_or_H : col;
    const size_t r0 = size_t(e) * N_exp + row;
    qr[i] = Q + r0 * size_t(K >> 1);
    sr[i] = S + r0 * size_t(K >> 4);
  }
  const float* xr[BMAX];
#pragma unroll
  for (int b = 0; b < BMAX; ++b) xr[b] = x + size_t(IS_DOWN ? pid[b] : pid[b] / top_k) * ldx;

#pragma unroll
  for (int b = 0; b < BMAX; ++b)
#pragma unroll
    for (int i = 0; i < kVecRows; ++i) acc[b][i] = 0.f;

  const int groups = K >> 4;
#pragma unroll 2
  for (int s = lane; s < groups; s += 32) {
    uint2 wq[kVecRows];
    float sc[kVecRows];
#pragma unroll
    for (int i = 0; i < kVecRows; ++i) {
      wq[i] = ldg_stream2(qr[i] + 8 * size_t(s));
      sc[i] = __low2float(e4m3_bf16x2(sr[i][s]));
    }
#pragma unroll
    for (int b = 0; b < BMAX; ++b) {
      if (b >= nb) break;
      float xv[16];
      const float* src = xr[b] + 16 * size_t(s);
      if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float4 v = reinterpret_cast<const float4*>(src)[q];
          xv[4 * q] = v.x, xv[4 * q + 1] = v.y, xv[4 * q + 2] = v.z, xv[4 * q + 3] = v.w;
        }
      } else {
#pragma unroll
        for (int q = 0; q < 16; ++q) xv[q] = src[q];
      }
#pragma unroll
      for (int i = 0; i < kVecRows; ++i) {
        uint32_t h[8];
        fp4x8_to_bf16(wq[i].x, h);
        fp4x8_to_bf16(wq[i].y, h + 4);
        float g = 0.f;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h[p]));
          g = __fmaf_rn(f.x, xv[2 * p], g);
          g = __fmaf_rn(f.y, xv[2 * p + 1], g);
        }
        acc[b][i] = __fmaf_rn(g, sc[i], acc[b][i]);
      }
    }
  }

  const float rs = RS ? RS[e] : 1.f;
#pragma unroll
  for (int b = 0; b < BMAX; ++b) {
    if (b >= nb) break;
#pragma unroll
    for (int i = 0; i < kVecRows; ++i) acc[b][i] = __fmul_rn(warp_tree_sum(acc[b][i]), rs);
  }
}

// MACT: the fused activation mact's (moe_act_of: gpt-oss's and GELU's instances), mact at the end where the other
// instances read none.
template <bool FUSE_ACT, bool IS_DOWN, int BMAX, bool MACT = false>
__global__ void __launch_bounds__(32 * kVecWarps)
    k_moe_nvfp4_vec(const float* x, int ldx, const uint8_t* __restrict__ Q, const uint8_t* __restrict__ S,
                    const float* __restrict__ RS, int N_exp, int I_or_H, int K, const int* eidx, const MoeTask* tasks,
                    const int* n_tasks, const int* pairs, int top_k, float situ_beta, float situ_linear_beta,
                    float* __restrict__ out, int ld_out, MoeAct mact) {
  static_assert(!MACT || (FUSE_ACT && !IS_DOWN));
  pdl_trigger();
  pdl_wait();  // x, the experts and the tasks: the kernels before
  int e, nb;
  int pid[BMAX];
  if constexpr (BMAX == 1) {
    pid[0] = int(blockIdx.y);
    e = eidx[pid[0]];
    if (e < 0) return;  // a pair the hybrid cold experts hand the CPU (hybrid_publish)
    nb = 1;
  } else {
    if (int(blockIdx.y) >= *n_tasks) return;
    const MoeTask tk = tasks[blockIdx.y];
    e = tk.expert;
    nb = tk.nb;
#pragma unroll
    for (int b = 0; b < BMAX; ++b) pid[b] = pairs[tk.p0 + (b < nb ? b : 0)];
  }
  constexpr int COLS = FUSE_ACT ? kVecRows / 2 : kVecRows;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const int c0 = (int(blockIdx.x) * kVecWarps + warp) * COLS;
  if (c0 >= N_work) return;

  float acc[BMAX][kVecRows];
  nvfp4_vec_products<FUSE_ACT, IS_DOWN>(x, ldx, Q, S, RS, N_exp, I_or_H, K, top_k, e, pid, nb, c0, acc);
  if (lane != 0) return;
#pragma unroll
  for (int b = 0; b < BMAX; ++b) {
    if (b >= nb) break;
    float* orow = out + size_t(pid[b]) * ld_out;
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
      const int col = c0 + c;
      if (col >= N_work) break;
      if constexpr (FUSE_ACT)
        orow[col] = moe_act_of<MACT>(mact, situ_beta, situ_linear_beta, acc[b][2 * c], acc[b][2 * c + 1], e, col,
                                     I_or_H);
      else
        orow[col] = acc[b][c];
    }
  }
}

// The hybrid cold experts' NVFP4 pairs (hybrid.cu, weight-offload.md): a block a pair and kVecWarps warps of columns,
// as k_moe_nvfp4_vec takes them.  In time, copies the CPU workers' float32 vector-SIMD sums; late or refused,
// computes the round's bits on the GPU.
template <bool FUSE_ACT>
__global__ void __launch_bounds__(32 * kVecWarps) k_hybrid_finish_nvfp4(HybridFinish a) {
  const HybridVisit& v = *a.visit;
  const int q = int(blockIdx.y);
  if (q >= v.count) return;
  const int pair = v.pair[q], slot = v.slot[q];
  constexpr int COLS = FUSE_ACT ? kVecRows / 2 : kVecRows;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int N_work = FUSE_ACT ? a.I : a.N;
  const int c0 = (int(blockIdx.x) * kVecWarps + warp) * COLS;
  if (c0 >= N_work) return;
  float* orow = a.out + size_t(pair) * a.ld_out;
  if (!v.late) {
    if (a.only_if_late) return;
    const int col = c0 + lane;
    if (lane >= COLS || col >= N_work) return;
    const float* raw = a.box->out() + size_t(q) * a.box->ld_out;
    if constexpr (FUSE_ACT)
      orow[col] = situ_val(__ldcv(raw + col), __ldcv(raw + col + a.I), a.situ_beta, a.situ_linear_beta);
    else
      orow[col] = __ldcv(raw + a.col_off + col);
    return;
  }
  const int pid[1] = {pair};
  float acc[1][kVecRows];
  const uint8_t* W = a.W;
  const uint8_t* S = a.S;
  const float* RS = a.RS;
  int local_slot = slot;
  if (a.gt.group_base && a.gt.group_experts > 0) {
    const int g = slot / a.gt.group_experts;
    local_slot = slot - g * a.gt.group_experts;
    const uint8_t* base = a.gt.group_base[g];
    W = base + a.gt.data_off;
    S = base + a.gt.scales_off;
    RS = a.gt.has_rs ? reinterpret_cast<const float*>(base + a.gt.rs_off) : nullptr;
  }
  nvfp4_vec_products<FUSE_ACT, false, 1>(a.xf, a.K, W, S, RS, a.N, a.I, a.K, a.top_k, local_slot, pid, 1, c0, acc);
  if (lane != 0) return;
#pragma unroll
  for (int c = 0; c < COLS; ++c) {
    const int col = c0 + c;
    if (col >= N_work) break;
    if constexpr (FUSE_ACT)
      orow[col] = situ_val(acc[0][2 * c], acc[0][2 * c + 1], a.situ_beta, a.situ_linear_beta);
    else
      orow[col] = acc[0][c];
  }
}

// With no per-expert output scratch, keep one row's weighted sum in registers.  BIAS: the down biases (bias [E, H],
// null: none) added as k_moe_weighted_sum adds them (gpt-oss's instance); the other reads no bias.
template <bool BIAS>
__global__ void k_moe_nvfp4_vec_sum(const float* act, int ld, const uint8_t* Q, const uint8_t* S, const float* RS,
                                    const int* ids, const float* weights, int top_k, int H, int K,
                                    float* out, int ld_out, bool accumulate, const float* bias) {
  pdl_trigger();
  pdl_wait();
  const int row = blockIdx.y, lane = threadIdx.x & 31;
  const int c0 = (int(blockIdx.x) * kVecWarps + (threadIdx.x >> 5)) * kVecRows;
  if (c0 >= H) return;
  float sum[kVecRows]{};
  for (int k = 0; k < top_k; ++k) {
    const int pid[1] = {row * top_k + k};
    float dot[1][kVecRows];
    nvfp4_vec_products<false, true>(act, ld, Q, S, RS, H, H, K, top_k, ids[pid[0]], pid, 1, c0, dot);
    if (lane == 0) {
      if constexpr (BIAS) {
        const float* b = bias ? bias + size_t(ids[pid[0]]) * H : nullptr;
#pragma unroll
        for (int j = 0; j < kVecRows; ++j)
          sum[j] = __fmaf_rn(weights[pid[0]], b && c0 + j < H ? dot[0][j] + b[c0 + j] : dot[0][j], sum[j]);
      } else {
#pragma unroll
        for (int j = 0; j < kVecRows; ++j) sum[j] = __fmaf_rn(weights[pid[0]], dot[0][j], sum[j]);
      }
    }
  }
  if (lane == 0) {
    float* dst = out + size_t(row) * ld_out + c0;
#pragma unroll
    for (int j = 0; j < kVecRows; ++j)
      if (c0 + j < H) dst[j] = accumulate ? dst[j] + sum[j] : sum[j];
  }
}

// The rounds' arithmetic contracts (moe_nvfp4_rounds_kind): by default the tensor-core path (bf16 inputs, MMA) at
// every width.  With option moe_nvfp4_rounds=vec the rounds, and the prompt passes of 16 rows or fewer that compute as
// rounds, take the F32 column-at-a-time vector kernels, whose float32 visits stay on the GPU (the hybrid cold experts
// take no vector visits); longer prompt passes keep the tensor cores.  Option moe_vec=1 takes the vector kernels everywhere.
// Measured (RTX 5070 Ti, Inkling-2-Mini NVFP4, 71 of 128 experts resident): vector rounds give the same KL against the
// BF16 release (0.00228 against 0.00234) and decode within -4.6..+1.7% of the tensor-core ones in plain decoding, and
// 9-12% slower on a cached chat turn at DSpark width 3, where they accepted fewer tokens a round on that text (2.63
// against 2.87); on UD-IQ3_XXS (NVFP4 down) DSpark's rounds of 5 and 7 rows took 9-10% longer, and prompt passes split
// into 16-row chunks lost 18-25% (so those stay on the tensor cores).

// ---- NVFP4 experts in prompt passes of more than 16 rows (option moe_nvfp4) --------------------------------------
// The 16-row kernel's sums do not depend on which rows share a task, so a prompt pass may group as many rows at once as
// the scratch holds (MoeScratch::group_rows, and stage_elems for their bf16 rows: a whole pass, state.cpp) instead of
// 256 at a time, where every 256 rows re-read every expert (some 16 rows an expert on Inkling-2-Mini): option
// moe_nvfp4=1, the same bits; 0 keeps the 256-row chunks.  2: NVFP4 inputs on sm_120a's FP4 tensor cores
// (moe_w4a4.cu) where they run, else as 1.

// Whether a call of `rows` rows is a prompt pass's that moe_nvfp4 1 or 2 groups: a pass (Launch::pass_rows where the
// caller names it, as a call of a pass's pairs as rows does, else the call's rows) of more than FLYX_MAX_ROWS rows,
// not a round's (Launch::round_rows).  Option moe_vec still takes W4A4 in prompt passes when moe_nvfp4=2 runs, while
// keeping float32 vector decode in rounds (and in prompt passes when moe_nvfp4<2 or W4A4 is unavailable).
bool nvfp4_prompt(const Launch& L, int rows) {
  const int pass = L.pass_rows > 0 ? L.pass_rows : rows;
  return !L.round_rows && pass > FLYX_MAX_ROWS && opts(L).moe_nvfp4 >= 1 &&
         (!opts(L).moe_vec || opts(L).moe_nvfp4 == 2);
}

// Whether a prompt pass's chunk of rc of its `rows` rows takes k_moe_nvfp4_mma_wide (kMoeNvfp4WideRows-row tasks,
// option moe_nvfp4_tile): a pass that moe_nvfp4 1 or 2 groups with its rows staged in bf16 (bf_a), whose routed pairs
// fill a task an expert on average (rc * top_k >= kMoeNvfp4WideRows * experts).  Fewer, and the tasks are the 16-row
// kernel's (an expert's few pairs one task either way) on fewer, wider blocks: slower.  The same bits as the 16-row
// tasks either way.
constexpr int kMoeNvfp4WideRows = 64;
// Its warps' columns, 8 NT a warp: gate and up together (kWideNtAct), one projection (kWideNt).
constexpr int kWideNtAct = 2, kWideNt = 4;
bool nvfp4_wide_takes(const Launch& L, int rows, int rc, int top_k, int experts, const bf16* bf_a) {
  return bf_a && rc > FLYX_MAX_ROWS && nvfp4_prompt(L, rows) && opts(L).moe_nvfp4_tile == kMoeNvfp4WideRows &&
         size_t(rc) * size_t(top_k) >= size_t(kMoeNvfp4WideRows) * size_t(experts);
}

// The rows a group of the scratch takes: as many as its pairs, tasks and down_buf hold.
int nvfp4_group_rows(const MoeScratch* sc, int top_k) {
  const int rows = sc->group_rows > 0 ? sc->group_rows : sc->chunk_rows;
  return std::max(1, rows * sc->max_top_k / std::max(1, top_k));
}

// Whether a group of `a_rows` input rows of K takes NVFP4 inputs (moe_w4a4): option moe_nvfp4=2 where the build and
// device have the FP4 tensor cores, a K its quantizers take (K % 128, or K % 64 with option moe_a4_half, up to
// kMoeA4MaxK) and the scratch's room for the rows' planes; else bf16 inputs.  A gate|up GEMM takes K % 128 alone, its
// activation fused or not (kA4GateSpan; its caller's a4_ok): the fused kernel's stages.
constexpr int kA4GateSpan = 128;
bool nvfp4_a4_take(const Launch& L, int a_rows, int K, const MoeScratch* sc, int terms = kMoeA4Terms) {
  return opts(L).moe_nvfp4 == 2 && K > 0 && K % (opts(L).moe_a4_half ? 64 : 128) == 0 && K <= kMoeA4MaxK && sc->a4 &&
         moe_a4_fast_bytes(a_rows, K, terms) <= sc->a4_bytes && moe_w4a4_supported();
}

// Maximum rows per MoE task group so max_work_tiles(rows * top_k, n_experts, bm) <= kMaxGridY and rows <= kMaxGridY
// (CUDA hardware limit maxGridSize[1] == 65,535).
int moe_grid_rows(int n_experts, int top_k, int bm) {
  const int tk = std::max(1, top_k);
  const size_t max_pairs =
      n_experts < kMaxGridY ? size_t(kMaxGridY - n_experts) * size_t(std::max(1, bm)) + size_t(n_experts)
                            : size_t(kMaxGridY);
  return std::max(1, int(std::min<size_t>(max_pairs / size_t(tk), size_t(kMaxGridY))));
}

// The rows a chunk of a call takes: the scratch's 256-row chunks, or in a prompt pass that moe_nvfp4 groups the
// scratch's group, as many as the planes (NVFP4 inputs) or the staged bf16 rows (`row_values` each) hold.
int nvfp4_chunk_rows(const Launch& L, int rows, int n_experts, int top_k, int K, size_t row_values,
                     const MoeScratch* sc, bool a4_ok, bool* a4, int terms = kMoeA4Terms) {
  *a4 = false;
  const int chunk = std::max(1, sc->chunk_rows);
  if (!nvfp4_prompt(L, rows)) return chunk;
  const int group = std::min(rows, nvfp4_group_rows(sc, top_k));
  const int a4_group = std::min(group, moe_grid_rows(n_experts, top_k, kMoeA4Rows));
  if (a4_ok && nvfp4_a4_take(L, a4_group * int(row_values / size_t(K)), K, sc, terms)) {
    *a4 = true;
    return a4_group;
  }
  const int mma_group = std::min(group, moe_grid_rows(n_experts, top_k, 16));
  const size_t staged = sc->bf16_a && row_values ? sc->stage_elems / row_values : 0;
  return std::max(chunk, std::min(mma_group, int(std::min<size_t>(staged, size_t(INT_MAX)))));
}

// Whether a call stages its chunk of rc of its `rows` rows in form `kind`, updating the caller's record (BankRange::
// staged; null: always).  A call that takes its rows in one chunk skips the staging when an
// earlier bank call of the same projection left them whole in that form.  The stage buffer's views alias, so a
// staging in any form, or of a part of the rows, leaves the record saying only that.
bool stage_inputs(MoeStaged* staged, MoeStaged kind, int rc, int rows) {
  if (!staged) return true;
  const bool whole = rc == rows;
  if (whole && *staged == kind) return false;
  *staged = whole ? kind : MoeStaged::none;
  return true;
}

template <int SPAN>
int launch_nvfp4_gu(const float* x, int ldx, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                    const MoeAct& mact, bool fuse_act, float* out, int ld_out, const MoeScratch* sc, const Launch& L,
                    int first, MoeStaged* staged = nullptr, ExpertGroupTable gt = {}, ExpertGroupTable gt_up = {},
                    int grouped_in = 0, int terms = kMoeA4Terms, bool act16 = false) {
  cudaStream_t st = L.st;
  const int N_work = fuse_act ? I : W.N;
  // A fused activation that is not SwiGLU or SiTU with no biases (moe.cuh moe_act_base: gpt-oss's clamped SwiGLU
  // and biases, Gemma 4's GELU): the kernels' instances of their own (MACT); the others read SiTU's betas.
  // fused(run): run(std::bool_constant<MACT>).
  const bool own = fuse_act && !moe_act_base(mact);
  // Gateless experts' up alone, relu^2 fused: on the W4A4 path with bf16 activations (act16) and nowhere else
  const bool relu2 = fuse_act && mact.kind == FLYX_MOE_RELU2;
  if (relu2 && (!act16 || W.N != I)) throw std::logic_error("launch_nvfp4_gu: gateless experts fused off act16");
  const float situ_beta = moe_situ_beta(mact), situ_linear_beta = moe_situ_linear_beta(mact);
  auto fused = [&](auto&& run) {
    if (own) run(std::true_type{});
    else run(std::false_type{});
  };
  const bool has_sc = sc && sc->tasks && sc->n_tasks && sc->pairs && W.n_experts <= sc->max_experts &&
                      top_k <= sc->max_top_k;
  const bool vec = moe_nvfp4_vec(L, rows);
  bool a4 = false;
  const bool a4_ok = K % kA4GateSpan == 0 ? !fuse_act || relu2 || W.N == 2 * I || (gt_up.group_base && W.N == I)
                                          : !fuse_act && mact.kind == FLYX_MOE_RELU2;
  const int capacity =
      has_sc ? nvfp4_chunk_rows(L, rows, W.n_experts, top_k, K, size_t(K), sc, a4_ok, &a4, terms) : rows;
  if (a4) {
    // A prompt pass's groups on NVFP4 inputs: 128-row tasks when routed rows exceed 64/expert (higher arithmetic
    // intensity, 2x4 consumer warps), else 64-row tasks (one group: its tiles serve the down GEMM).
    int grouped = 0;
    for (int r0 = 0; r0 < rows; r0 += capacity) {
      const int rc = std::min(capacity, rows - r0), M = rc * top_k;
      const int a4_rows = (M > W.n_experts * kMoeA4Rows) ? kMoeA4RowsWide : kMoeA4Rows;
      const int mt = max_work_tiles(M, W.n_experts, a4_rows);
      if (rc != rows || !tiles_serve(grouped_in, a4_rows, rc))
        group_tasks(eidx + size_t(r0) * top_k, M, W.n_experts, a4_rows, sc, st, first, opts(L).moe_group_wide);
      grouped = rc == rows ? a4_rows : 0;
      if (stage_inputs(staged, terms == 1 ? MoeStaged::a4_one : MoeStaged::a4, rc, rows)) {
        const float* xc = x + size_t(r0) * ldx;
        if (terms == 1) moe_quant_a4_4over6(xc, ldx, rc, K, sc->a4, L);
        else moe_quant_a4(xc, ldx, rc, K, sc->a4, L);
      }
      float* oc = act16 ? reinterpret_cast<float*>(reinterpret_cast<bf16*>(out) + size_t(r0) * top_k * ld_out)
                        : out + size_t(r0) * top_k * ld_out;
      if (gt.group_base)
        moe_w4a4_fast_grouped(fuse_act && !relu2, false, sc->a4, rc, W, gt, N_work, K, top_k, mact, fuse_act, oc,
                              ld_out, sc, mt, L, terms, act16, false, a4_rows,
                              fuse_act && gt_up.group_base ? &gt_up : nullptr);
      else {
        if (act16 || terms != kMoeA4Terms)
          throw std::logic_error("launch_nvfp4_gu: one-term planes or bf16 activations need an ExpertGroupTable");
        moe_w4a4(fuse_act, false, sc->a4, rc, W, fuse_act ? I : W.N, K, top_k, mact, fuse_act, oc, ld_out, sc, mt, L,
                 false, a4_rows);
      }
    }
    return grouped;
  }
  if (act16 || terms != kMoeA4Terms)
    throw std::logic_error("launch_nvfp4_gu: one-term planes or bf16 activations require the W4A4 prompt path");
  const int chunk = vec ? std::min(capacity, FLYX_MAX_ROWS) : capacity;
  int grouped = 0;
  for (int r0 = 0; r0 < rows; r0 += chunk) {
    const int rc = std::min(chunk, rows - r0);
    const float* xc = x + size_t(r0) * ldx;
    const int* ec = eidx + size_t(r0) * top_k;
    float* oc = out + size_t(r0) * top_k * ld_out;
    if (vec) {
      const int gx = ceil_div(N_work, kVecWarps * (fuse_act ? kVecRows / 2 : kVecRows));
      if ((rc == 1 && first < 0) || !has_sc) {
        if (fuse_act)
          fused([&](auto o) {
            launch_dependent(k_moe_nvfp4_vec<true, false, 1, o.value>, dim3(gx, rc * top_k), dim3(32 * kVecWarps), L,
                             xc, ldx, W.q, W.s, W.rs, W.N, I, K, ec, nullptr, nullptr, nullptr, top_k, situ_beta,
                             situ_linear_beta, oc, ld_out, mact);
          });
        else
          launch_dependent(k_moe_nvfp4_vec<false, false, 1>, dim3(gx, rc * top_k), dim3(32 * kVecWarps), L,
                           xc, ldx, W.q, W.s, W.rs, W.N, I, K, ec, nullptr, nullptr, nullptr, top_k, situ_beta,
                           situ_linear_beta, oc, ld_out, mact);
      } else {
        const int M = rc * top_k;
        const int mt = max_work_tiles(M, W.n_experts, 4);
        group_tasks(ec, M, W.n_experts, 4, sc, st, first, opts(L).moe_group_wide);
        grouped = rc == rows ? 4 : 0;
        if (fuse_act)
          fused([&](auto o) {
            launch_dependent(k_moe_nvfp4_vec<true, false, 4, o.value>, dim3(gx, mt), dim3(32 * kVecWarps), L,
                             xc, ldx, W.q, W.s, W.rs, W.N, I, K, ec, sc->tasks, sc->n_tasks, sc->pairs, top_k,
                             situ_beta, situ_linear_beta, oc, ld_out, mact);
          });
        else
          launch_dependent(k_moe_nvfp4_vec<false, false, 4>, dim3(gx, mt), dim3(32 * kVecWarps), L,
                           xc, ldx, W.q, W.s, W.rs, W.N, I, K, ec, sc->tasks, sc->n_tasks, sc->pairs, top_k,
                           situ_beta, situ_linear_beta, oc, ld_out, mact);
      }
      continue;
    }
    const bf16* bf_a = nullptr;
    if (rc > FLYX_MAX_ROWS && sc && sc->bf16_a && sc->stage_elems >= size_t(rc) * size_t(K)) {
      if (stage_inputs(staged, MoeStaged::bf16, rc, rows))
        launch_dependent(k_moe_stage_bf16, dim3(rc), dim3(256), L, xc, ldx, K, sc->bf16_a);
      bf_a = sc->bf16_a;
    }
    auto with_grp = [&](auto&& run) {
      if (gt.group_base) run(std::true_type{});
      else run(std::false_type{});
    };
    auto fused_grp = [&](auto&& run) {
      if (own) {
        if (gt.group_base) run(std::true_type{}, std::true_type{});
        else run(std::true_type{}, std::false_type{});
      } else {
        if (gt.group_base) run(std::false_type{}, std::true_type{});
        else run(std::false_type{}, std::false_type{});
      }
    };
    if (rc == 1 && first < 0) {
      if (fuse_act)
        fused_grp([&](auto o, auto gflag) {
          constexpr bool M = decltype(o)::value;
          constexpr bool G = decltype(gflag)::value;
          launch_dependent(k_moe_nvfp4_mma<SPAN, true, false, true, 2, 1, M, G>, dim3(ceil_div(N_work, 16), top_k),
                           dim3(64), L, xc, ldx, bf_a, W.q, W.s, W.rs, W.N, I, K, ec, nullptr, nullptr, nullptr, top_k,
                           situ_beta, situ_linear_beta, oc, ld_out, (const float*)nullptr, (int*)nullptr,
                           (float*)nullptr, 0, mact, gt, gt_up);
        });
      else
        with_grp([&](auto gflag) {
          constexpr bool G = decltype(gflag)::value;
          launch_dependent(k_moe_nvfp4_mma<SPAN, false, false, true, 4, 2, false, G>,
                           dim3(ceil_div(N_work, 64), top_k), dim3(128), L, xc, ldx, bf_a, W.q, W.s, W.rs, W.N, I, K,
                           ec, nullptr, nullptr, nullptr, top_k, situ_beta, situ_linear_beta, oc, ld_out,
                           (const float*)nullptr, (int*)nullptr, (float*)nullptr, 0, mact, gt, ExpertGroupTable{});
        });
    } else if (has_sc && nvfp4_wide_takes(L, rows, rc, top_k, W.n_experts, bf_a)) {
      constexpr int BM = kMoeNvfp4WideRows, MT = BM / 16;
      const int M = rc * top_k;
      const int mt = max_work_tiles(M, W.n_experts, BM);
      if (rc != rows || !tiles_serve(grouped_in, BM, rc))
        group_tasks(ec, M, W.n_experts, BM, sc, st, first, opts(L).moe_group_wide);
      grouped = rc == rows ? BM : 0;
      if (fuse_act)
        fused_grp([&](auto o, auto gflag) {
          constexpr bool M = decltype(o)::value;
          constexpr bool G = decltype(gflag)::value;
          launch_dependent(k_moe_nvfp4_mma_wide<SPAN, true, false, 4, kWideNtAct, MT, M, G>,
                           dim3(ceil_div(N_work, 32 * kWideNtAct), mt),
                           dim3(128), L, bf_a, W.q, W.s, W.rs, W.N, I, K, sc->tasks, sc->n_tasks, sc->pairs, top_k,
                           situ_beta, situ_linear_beta, oc, ld_out, mact, gt, gt_up);
        });
      else
        with_grp([&](auto gflag) {
          constexpr bool G = decltype(gflag)::value;
          launch_dependent(k_moe_nvfp4_mma_wide<SPAN, false, false, 4, kWideNt, MT, false, G>,
                           dim3(ceil_div(N_work, 32 * kWideNt), mt), dim3(128), L, bf_a, W.q, W.s, W.rs, W.N, I, K,
                           sc->tasks, sc->n_tasks, sc->pairs, top_k, situ_beta, situ_linear_beta, oc, ld_out, mact,
                           gt, ExpertGroupTable{});
        });
    } else if (has_sc) {
      const int M = rc * top_k;
      const int mt = max_work_tiles(M, W.n_experts, 16);
      if (rc != rows || !tiles_serve(grouped_in, 16, rc))
        group_tasks(ec, M, W.n_experts, 16, sc, st, first, opts(L).moe_group_wide);
      grouped = rc == rows ? 16 : 0;
      if (fuse_act)
        fused_grp([&](auto o, auto gflag) {
          constexpr bool M = decltype(o)::value;
          constexpr bool G = decltype(gflag)::value;
          launch_dependent(k_moe_nvfp4_mma<SPAN, true, false, false, 4, 1, M, G>, dim3(ceil_div(N_work, 32), mt),
                           dim3(128), L, xc, ldx, bf_a, W.q, W.s, W.rs, W.N, I, K, ec, sc->tasks, sc->n_tasks,
                           sc->pairs, top_k, situ_beta, situ_linear_beta, oc, ld_out, (const float*)nullptr,
                           (int*)nullptr, (float*)nullptr, 0, mact, gt, gt_up);
        });
      else
        with_grp([&](auto gflag) {
          constexpr bool G = decltype(gflag)::value;
          launch_dependent(k_moe_nvfp4_mma<SPAN, false, false, false, 4, 2, false, G>,
                           dim3(ceil_div(N_work, 64), mt), dim3(128), L, xc, ldx, bf_a, W.q, W.s, W.rs, W.N, I, K, ec,
                           sc->tasks, sc->n_tasks, sc->pairs, top_k, situ_beta, situ_linear_beta, oc, ld_out,
                           (const float*)nullptr, (int*)nullptr, (float*)nullptr, 0, mact, gt, ExpertGroupTable{});
        });
    } else {
      // No-scratch multi-row fallback: 1 row at a time via DIRECT_R1 (exact same bits).
      for (int rr = 0; rr < rc; ++rr) {
        if (fuse_act)
          fused_grp([&](auto o, auto gflag) {
            constexpr bool M = decltype(o)::value;
            constexpr bool G = decltype(gflag)::value;
            launch_dependent(k_moe_nvfp4_mma<SPAN, true, false, true, 2, 1, M, G>, dim3(ceil_div(N_work, 16), top_k),
                             dim3(64), L, xc + size_t(rr) * ldx, ldx, (const bf16*)nullptr, W.q, W.s, W.rs, W.N, I, K,
                             ec + size_t(rr) * top_k, (const MoeTask*)nullptr, (const int*)nullptr,
                             (const int*)nullptr, top_k, situ_beta, situ_linear_beta,
                             oc + size_t(rr) * top_k * ld_out, ld_out, (const float*)nullptr, (int*)nullptr,
                             (float*)nullptr, 0, mact, gt, gt_up);
          });
        else
          with_grp([&](auto gflag) {
            constexpr bool G = decltype(gflag)::value;
            launch_dependent(k_moe_nvfp4_mma<SPAN, false, false, true, 4, 2, false, G>,
                             dim3(ceil_div(N_work, 64), top_k), dim3(128), L, xc + size_t(rr) * ldx, ldx,
                             (const bf16*)nullptr, W.q, W.s, W.rs, W.N, I, K, ec + size_t(rr) * top_k,
                             (const MoeTask*)nullptr, (const int*)nullptr, (const int*)nullptr, top_k, situ_beta,
                             situ_linear_beta, oc + size_t(rr) * top_k * ld_out, ld_out, (const float*)nullptr,
                             (int*)nullptr, (float*)nullptr, 0, mact, gt, ExpertGroupTable{});
          });
      }
    }
  }
  return grouped;
}

// bias: the experts' down biases (gpt-oss's, [E, H]; null: none), in the weighted sums' instances of their own.
template <int SPAN>
void launch_nvfp4_down(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows,
                       int top_k, int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc,
                       const Launch& L, const bf16* act_bf16, int grouped, int first, bool defer_reduce,
                       MoeStaged* staged = nullptr, const float* bias = nullptr, ExpertGroupTable gt = {},
                       SharedExpertSum shared = {}, bool* kept_pairs = nullptr, int terms = kMoeA4Terms,
                       const bf16* act16 = nullptr) {
  cudaStream_t st = L.st;
  const bool is16 = act16 != nullptr;
  if (is16 && act_bf16) throw std::logic_error("launch_nvfp4_down: both bf16 activation pointers given");
  const bool has_down = sc && sc->down_buf && sc->tasks && sc->n_tasks && sc->pairs &&
                        W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
  const bool vec = !act_bf16 && !is16 && moe_nvfp4_vec(L, rows);
  const bool out16 = sc && sc->down16;  // option moe_pairs_f16: only the W4A4 path below writes binary16 pairs
  if (shared) {
    if (defer_reduce || first >= 0 || accumulate || bias || !out16 ||
        !moe_sum_slots_shared_takes(sc->down_buf, shared.x, shared.input, shared.router, shared.expert, top_k, H,
                                    sc->down16))
      throw std::logic_error("launch_nvfp4_down: shared expert sum requires full binary16 prefill pass without "
                             "defer, accumulation, or down bias");
  }
  if (!vec && !has_down)
    throw std::logic_error("launch_nvfp4_down: the tensor cores need a MoeScratch with tasks, pairs and down_buf that "
                           "holds the experts and top_k");
  bool a4 = false;
  const int capacity =
      has_down ? (act_bf16 ? std::max(1, sc->chunk_rows)
                           : nvfp4_chunk_rows(L, rows, W.n_experts, top_k, K, size_t(top_k) * size_t(K), sc, true, &a4,
                                              terms))
               : rows;
  // A deferred reduction (a bank of a staged pass) reads every pair of the call's rows from down_buf: each chunk's
  // pairs at their own place.
  auto pairs_out = [&](int r0) { return defer_reduce ? sc->down_buf + size_t(r0) * top_k * H : sc->down_buf; };
  auto pairs16_out = [&](int r0) { return defer_reduce ? sc->down16 + size_t(r0) * top_k * H : sc->down16; };
  // kept_pairs (moe_bank_down_grouped_nvfp4_keep): one chunk holds every row, so its binary16 pairs stay in down16 for
  // the caller's consumer, and the shared sum is left to it.
  const bool keep = kept_pairs && shared && a4 && capacity >= rows;
  if (kept_pairs) *kept_pairs = keep;
  if (a4) {  // a prompt pass's groups on NVFP4 inputs, as moe_gate_up's
    for (int r0 = 0; r0 < rows; r0 += capacity) {
      const int rc = std::min(capacity, rows - r0), M = rc * top_k;
      const int* ec = eidx + size_t(r0) * top_k;
      const int a4_rows = (M > W.n_experts * kMoeA4Rows) ? kMoeA4RowsWide : kMoeA4Rows;
      const int mt = max_work_tiles(M, W.n_experts, a4_rows);
      if (rc != rows || !tiles_serve(grouped, a4_rows, rc))
        group_tasks(ec, M, W.n_experts, a4_rows, sc, st, first, opts(L).moe_group_wide);
      if (stage_inputs(staged, terms == 1 ? MoeStaged::a4_one : MoeStaged::a4, rc, rows)) {
        if (is16) {
          const bf16* a16 = act16 + size_t(r0) * top_k * ld_act;
          if (terms == 1) moe_quant_a4_4over6(a16, ld_act, M, K, sc->a4, L);
          else moe_quant_a4_bf16(a16, ld_act, M, K, sc->a4, L);
        } else {
          const float* af = act + size_t(r0) * top_k * ld_act;
          if (terms == 1) moe_quant_a4_4over6(af, ld_act, M, K, sc->a4, L);
          else moe_quant_a4(af, ld_act, M, K, sc->a4, L);
        }
      }
      if (gt.group_base)
        moe_w4a4_fast_grouped(false, true, sc->a4, M, W, gt, H, K, top_k, MoeAct{}, false,
                              out16 ? reinterpret_cast<float*>(pairs16_out(r0)) : pairs_out(r0), H, sc, mt, L, terms,
                              false, out16, a4_rows);
      else {
        if (terms != kMoeA4Terms)
          throw std::logic_error("launch_nvfp4_down: one-term planes need an ExpertGroupTable");
        moe_w4a4(false, true, sc->a4, M, W, H, K, top_k, MoeAct{}, false,
                 out16 ? reinterpret_cast<float*>(pairs16_out(r0)) : pairs_out(r0), H, sc, mt, L, out16, a4_rows);
      }
      if (!defer_reduce) {
        if (keep) {
          // the pairs stay in down16: the caller sums them (moe_sum_slots_shared, or hc_moe_scatter)
        } else if (shared) {
          const auto dst = shared.offset(size_t(r0) * H);
          moe_sum_slots_shared(sc->down_buf, ew + size_t(r0) * top_k, rc, top_k, H, dst.x, dst.input, dst.router,
                               dst.expert, L, sc->down16);
        } else {
          launch_weighted_sum(sc->down_buf, ew + size_t(r0) * top_k, rc, top_k, H, out + size_t(r0) * ld_out, ld_out,
                              accumulate, L, true, out16 ? sc->down16 : nullptr, ec, bias);
        }
      }
    }
    return;
  }
  if (out16) throw std::logic_error("moe_pairs_f16: NVFP4 down pairs off the W4A4 kernel");
  if (is16) throw std::logic_error("launch_nvfp4_down: bf16 activations require the W4A4 prompt path");
  const int chunk = vec ? std::min(capacity, FLYX_MAX_ROWS) : capacity;
  for (int r0 = 0; r0 < rows; r0 += chunk) {
    const int rc = std::min(chunk, rows - r0);
    const float* ac = act_bf16 ? nullptr : act + size_t(r0) * top_k * ld_act;
    const int* ec = eidx + size_t(r0) * top_k;
    const int M = rc * top_k;
    if (vec) {
      const int gx = ceil_div(H, kVecWarps * kVecRows);
      if (!has_down) {
        launch_dependent(bias ? k_moe_nvfp4_vec_sum<true> : k_moe_nvfp4_vec_sum<false>, dim3(gx, rc),
                         dim3(32 * kVecWarps), L, ac, ld_act, W.q, W.s, W.rs, ec, ew + size_t(r0) * top_k, top_k, H,
                         K, out + size_t(r0) * ld_out, ld_out, accumulate, bias);
        continue;
      }
      if (rc == 1 && first < 0) {
        launch_dependent(k_moe_nvfp4_vec<false, true, 1>, dim3(gx, top_k), dim3(32 * kVecWarps), L,
                         ac, ld_act, W.q, W.s, W.rs, H, H, K, ec, nullptr, nullptr, nullptr, top_k, 0.f, 0.f,
                         pairs_out(r0), H, MoeAct{});
      } else {
        const int mt = max_work_tiles(M, W.n_experts, 4);
        if (rc != rows || !tiles_serve(grouped, 4, rc))
          group_tasks(ec, M, W.n_experts, 4, sc, st, first, opts(L).moe_group_wide);
        launch_dependent(k_moe_nvfp4_vec<false, true, 4>, dim3(gx, mt), dim3(32 * kVecWarps), L,
                         ac, ld_act, W.q, W.s, W.rs, H, H, K, ec, sc->tasks, sc->n_tasks, sc->pairs, top_k,
                         0.f, 0.f, pairs_out(r0), H, MoeAct{});
      }
      if (!defer_reduce)
        launch_weighted_sum(sc->down_buf, ew + size_t(r0) * top_k, rc, top_k, H, out + size_t(r0) * ld_out, ld_out,
                            accumulate, L, true, nullptr, ec, bias);
      continue;
    }
    const bf16* bf_a = act_bf16;
    if (!bf_a && rc > FLYX_MAX_ROWS && sc->bf16_a && sc->stage_elems >= size_t(M) * size_t(K)) {
      if (stage_inputs(staged, MoeStaged::bf16, rc, rows))
        launch_dependent(k_moe_stage_bf16, dim3(M), dim3(256), L, ac, ld_act, K, sc->bf16_a);
      bf_a = sc->bf16_a;
    }
    bool fused_sum = false;
    auto with_grp = [&](auto&& run) {
      if (gt.group_base) run(std::true_type{});
      else run(std::false_type{});
    };
    if (rc == 1 && first < 0) {
      const int tiles = ceil_div(H, 32);
      const bool on_side = L.side && L.st == L.side->st;
      // The last block's combine adds no down biases: a layer with them (gpt-oss) sums in k_moe_weighted_sum
      int* counts = (!defer_reduce && !on_side && !bias && L.scratch && L.scratch->round_count_cap >= size_t(tiles))
                        ? L.scratch->round_count
                        : nullptr;
      fused_sum = counts != nullptr;
      with_grp([&](auto gflag) {
        constexpr bool G = decltype(gflag)::value;
        launch_dependent(k_moe_nvfp4_mma<SPAN, false, true, true, 4, 1, false, G>, dim3(tiles, top_k), dim3(128), L,
                         ac, ld_act, bf_a, W.q, W.s, W.rs, H, H, K, ec, (const MoeTask*)nullptr, (const int*)nullptr,
                         (const int*)nullptr, top_k, 0.f, 0.f, pairs_out(r0), H,
                         fused_sum ? (ew + size_t(r0) * top_k) : (const float*)nullptr, counts,
                         fused_sum ? (out + size_t(r0) * ld_out) : (float*)nullptr, int(accumulate), MoeAct{}, gt,
                         ExpertGroupTable{});
      });
    } else if (nvfp4_wide_takes(L, rows, rc, top_k, W.n_experts, bf_a)) {
      constexpr int BM = kMoeNvfp4WideRows;
      const int mt = max_work_tiles(M, W.n_experts, BM);
      if (rc != rows || !tiles_serve(grouped, BM, rc))
        group_tasks(ec, M, W.n_experts, BM, sc, st, first, opts(L).moe_group_wide);
      with_grp([&](auto gflag) {
        constexpr bool G = decltype(gflag)::value;
        launch_dependent(k_moe_nvfp4_mma_wide<SPAN, false, true, 4, kWideNt, BM / 16, false, G>,
                         dim3(ceil_div(H, 32 * kWideNt), mt),
                         dim3(128), L, bf_a, W.q, W.s, W.rs, H, H, K, sc->tasks, sc->n_tasks, sc->pairs, top_k, 0.f,
                         0.f, pairs_out(r0), H, MoeAct{}, gt, ExpertGroupTable{});
      });
    } else {
      const int mt = max_work_tiles(M, W.n_experts, 16);
      if (rc != rows || !tiles_serve(grouped, 16, rc))
        group_tasks(ec, M, W.n_experts, 16, sc, st, first, opts(L).moe_group_wide);
      with_grp([&](auto gflag) {
        constexpr bool G = decltype(gflag)::value;
        launch_dependent(k_moe_nvfp4_mma<SPAN, false, true, false, 4, 2, false, G>, dim3(ceil_div(H, 64), mt),
                         dim3(128), L, ac, ld_act, bf_a, W.q, W.s, W.rs, H, H, K, ec, sc->tasks, sc->n_tasks,
                         sc->pairs, top_k, 0.f, 0.f, pairs_out(r0), H, (const float*)nullptr, (int*)nullptr,
                         (float*)nullptr, 0, MoeAct{}, gt, ExpertGroupTable{});
      });
    }
    if (!defer_reduce && !fused_sum)
      launch_weighted_sum(sc->down_buf, ew + size_t(r0) * top_k, rc, top_k, H, out + size_t(r0) * ld_out, ld_out,
                          accumulate, L, true, nullptr, ec, bias);
  }
}

// ---- BF16 Expert Kernels (float32 activations, compacted work tiles + xor tree) -----------
template <int BT>
__device__ __forceinline__ void stage_f32_tile(const float* __restrict__ x, int ldx, const int* row_ids, int nb, int k0,
                                               int kt, float sm[BT][kMoeKT]) {
  for (int idx = threadIdx.x; idx < nb * kt; idx += blockDim.x) {
    const int b = idx / kt, j = idx - b * kt;
    sm[b][j] = x[size_t(row_ids[b]) * ldx + k0 + j];
  }
}

// Columns a warp of the bf16 expert kernels takes: a row alone's one (blocks enough for every SM), a grouped launch's
// (rounds, and the passes moe_bf16_pass does not take) gate|up two (two rows each, gate and up, where fused) and down
// four, whose rows (an expert's inner width) are short.
// A column's sums are the same at any width.
constexpr int kBf16RowCols = 1, kBf16GuCols = 2, kBf16DownCols = 4;

// 8 values of a weight row's tile at j: one 16-byte load where aligned and whole, else one at a time (0 past kt).
__device__ __forceinline__ void bf16_load8(const bf16* __restrict__ w, int j, int kt, bool aligned, float wv[8]) {
  if (aligned && j + 8 <= kt) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(w + j));
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const float2 f = __bfloat1622float2(h[q]);
      wv[2 * q] = f.x;
      wv[2 * q + 1] = f.y;
    }
  } else {
#pragma unroll
    for (int q = 0; q < 8; ++q) wv[q] = j + q < kt ? __bfloat162float(w[j + q]) : 0.f;
  }
}

// NW weight rows' tiles [k0, k0 + kt) against up to BT staged rows: lane l takes the 8 values at 8 l + 256 i of each,
// ascending, the NW rows' loads issued together; each (row, staged row) sum is the same whatever NW and BT are and
// whether a load is one of 16 bytes or eight of one value (a row's bits do not depend on the rows taken with it).
template <int BT, int NW>
__device__ __forceinline__ void bf16_rows_step(const bf16* const (&w_rows)[NW], int k0, int kt, int lane, int nb,
                                               const float sm[BT][kMoeKT], float (&acc)[NW][BT]) {
  const bf16* w[NW];
  bool aligned[NW];
#pragma unroll
  for (int c = 0; c < NW; ++c) {
    w[c] = w_rows[c] + k0;
    aligned[c] = (reinterpret_cast<uintptr_t>(w[c]) & 15) == 0;
  }
#pragma unroll 2
  for (int j = 8 * lane; j < kt; j += 256) {
    float wv[NW][8];
#pragma unroll
    for (int c = 0; c < NW; ++c) bf16_load8(w[c], j, kt, aligned[c], wv[c]);
    if (j + 8 <= kt) {
#pragma unroll
      for (int b = 0; b < BT; ++b) {
        if (b >= nb) break;
        const float4 x0 = *reinterpret_cast<const float4*>(&sm[b][j]);
        const float4 x1 = *reinterpret_cast<const float4*>(&sm[b][j + 4]);
#pragma unroll
        for (int c = 0; c < NW; ++c) {
          float a = acc[c][b];
          a = __fmaf_rn(x0.x, wv[c][0], a);
          a = __fmaf_rn(x0.y, wv[c][1], a);
          a = __fmaf_rn(x0.z, wv[c][2], a);
          a = __fmaf_rn(x0.w, wv[c][3], a);
          a = __fmaf_rn(x1.x, wv[c][4], a);
          a = __fmaf_rn(x1.y, wv[c][5], a);
          a = __fmaf_rn(x1.z, wv[c][6], a);
          a = __fmaf_rn(x1.w, wv[c][7], a);
          acc[c][b] = a;
        }
      }
    } else {
#pragma unroll
      for (int b = 0; b < BT; ++b) {
        if (b >= nb) break;
#pragma unroll
        for (int c = 0; c < NW; ++c)
          for (int q = 0; q < 8 && j + q < kt; ++q) acc[c][b] = __fmaf_rn(sm[b][j + q], wv[c][q], acc[c][b]);
      }
    }
  }
}

// The bf16 round kernels' fused activation: MACT, gpt-oss's or GELU's (moe_act_of), mact at the end where the other
// instances read none; else SwiGLU's or SiTU's, exact: as situ_exact.h computes them (moe_situ_exact).
template <bool MACT>
__device__ __forceinline__ float bf16_act(const MoeAct& mact, float beta, float linear_beta, bool exact, float g,
                                          float u, int e, int col, int I) {
  if constexpr (!MACT)
    if (exact) return situ_exact::situ(g, u, beta, linear_beta);
  return moe_act_of<MACT>(mact, beta, linear_beta, g, u, e, col, I);
}

template <bool FUSE_ACT, bool MACT = false>
__global__ void __launch_bounds__(32 * kMoeWarps)
    k_moe_bf16_gu_decode(const float* __restrict__ x, int ldx, const bf16* __restrict__ W, const float* __restrict__ RS,
                         int N_exp, int I, int K, const int* __restrict__ eidx, int top_k, float situ_beta,
                         float situ_linear_beta, int exact_situ, float* __restrict__ out, int ld_out, MoeAct mact,
                         ExpertGroupTable gt) {
  static_assert(!MACT || FUSE_ACT);
  pdl_trigger();
  constexpr int CW = kBf16RowCols, NW = FUSE_ACT ? 2 * CW : CW;
  __shared__ __align__(16) float sm[1][kMoeKT];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col0 = (blockIdx.x * kMoeWarps + warp) * CW;
  const int N_work = FUSE_ACT ? I : N_exp;
  const int k_slot = blockIdx.y, r = blockIdx.z;
  const int e = eidx[r * top_k + k_slot];
  if (e < 0) return;  // a pair the hybrid cold experts hand the CPU (hybrid_publish)
  const Bf16Expert ex = bf16_expert(gt, W, RS, e, N_exp, K);
  const float rs = ex.scale;
  const bf16* rows[NW];
#pragma unroll
  for (int c = 0; c < CW; ++c) {
    rows[c] = ex.w + size_t(min(col0 + c, N_exp - 1)) * K;
    if constexpr (FUSE_ACT) rows[CW + c] = ex.w + size_t(min(col0 + c + I, N_exp - 1)) * K;
  }
  float acc[NW][1] = {};
  const int rids[1] = {r};
  for (int k0 = 0; k0 < K; k0 += kMoeKT) {
    const int kt = min(kMoeKT, K - k0);
    stage_f32_tile<1>(x, ldx, rids, 1, k0, kt, sm);
    __syncthreads();
    if (col0 < N_work) bf16_rows_step<1, NW>(rows, k0, kt, lane, 1, sm, acc);
    __syncthreads();
  }
#pragma unroll
  for (int c = 0; c < CW; ++c) {
    const int col = col0 + c;
    if (col >= N_work) break;
    const float g = warp_tree_sum(acc[c][0]) * rs;
    if constexpr (FUSE_ACT) {
      const float u = warp_tree_sum(acc[CW + c][0]) * rs;
      if (lane == 0)
        out[size_t(r * top_k + k_slot) * ld_out + col] =
            bf16_act<MACT>(mact, situ_beta, situ_linear_beta, exact_situ != 0, g, u, e, col, I);
    } else if (lane == 0) {
      out[size_t(r * top_k + k_slot) * ld_out + col] = g;
    }
  }
}

// BIAS: the down biases added as k_moe_weighted_sum adds them (gpt-oss's instance); the other reads no bias.
template <bool BIAS>
__global__ void __launch_bounds__(32 * kMoeWarps)
    k_moe_bf16_down_decode(const float* __restrict__ act, int ld_act, const bf16* __restrict__ W,
                           const float* __restrict__ RS, int H, int K, const int* __restrict__ eidx,
                           const float* __restrict__ ew, int top_k, float* __restrict__ out, int ld_out,
                           int accumulate, const float* __restrict__ bias, ExpertGroupTable gt) {
  pdl_trigger();
  constexpr int CW = kBf16RowCols;
  __shared__ __align__(16) float sm[1][kMoeKT];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col0 = (blockIdx.x * kMoeWarps + warp) * CW;
  const int r = blockIdx.y;
  float total[CW] = {};
  // The row's experts, found a slot a lane: their reads of the table wait together, not one after another.
  Bf16Expert found{};
  for (int k_slot = 0; k_slot < top_k; ++k_slot) {
    if (k_slot % 32 == 0 && k_slot + lane < top_k)
      found = bf16_expert(gt, W, RS, eidx[r * top_k + k_slot + lane], H, K);
    const Bf16Expert ex = bf16_expert_of_lane(found, k_slot % 32);
    const float rs = ex.scale;
    const bf16* rows[CW];
#pragma unroll
    for (int c = 0; c < CW; ++c) rows[c] = ex.w + size_t(min(col0 + c, H - 1)) * K;
    const int rids[1] = {r * top_k + k_slot};
    float acc[CW][1] = {};
    for (int k0 = 0; k0 < K; k0 += kMoeKT) {
      const int kt = min(kMoeKT, K - k0);
      stage_f32_tile<1>(act, ld_act, rids, 1, k0, kt, sm);
      __syncthreads();
      if (col0 < H) bf16_rows_step<1, CW>(rows, k0, kt, lane, 1, sm, acc);
      __syncthreads();
    }
#pragma unroll
    for (int c = 0; c < CW; ++c) {
      const int col = col0 + c;
      if (col >= H) break;
      float v = warp_tree_sum(acc[c][0]) * rs;
      if (BIAS && bias) v += bias[size_t(eidx[r * top_k + k_slot]) * H + col];  // as k_moe_weighted_sum adds it
      if (lane == 0) total[c] = __fmaf_rn(ew[r * top_k + k_slot], v, total[c]);
    }
  }
#pragma unroll
  for (int c = 0; c < CW; ++c) {
    const int col = col0 + c;
    if (col >= H || lane != 0) break;
    float* dst = out + size_t(r) * ld_out + col;
    *dst = accumulate ? (*dst + total[c]) : total[c];
  }
}

template <bool FUSE_ACT, bool IS_DOWN, bool MACT = false>
__global__ void __launch_bounds__(32 * kMoeWarps)
    k_moe_bf16_grouped(const float* __restrict__ x, int ldx, const bf16* __restrict__ W, const float* __restrict__ RS,
                       int N_exp, int I_or_H, int K, const MoeTask* __restrict__ tasks, const int* __restrict__ n_tasks,
                       const int* __restrict__ pairs, int top_k, float situ_beta, float situ_linear_beta,
                       int exact_situ, float* __restrict__ out, int ld_out, MoeAct mact, ExpertGroupTable gt) {
  static_assert(!MACT || (FUSE_ACT && !IS_DOWN));
  constexpr int BT = 8, CW = IS_DOWN ? kBf16DownCols : kBf16GuCols, NW = FUSE_ACT ? 2 * CW : CW;
  const int tid_y = int(blockIdx.y);
  if (tid_y >= *n_tasks) return;
  const MoeTask tk = tasks[tid_y];
  const int e = tk.expert, nb = tk.nb;

  __shared__ __align__(16) float sm[BT][kMoeKT];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col0 = (blockIdx.x * kMoeWarps + warp) * CW;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const Bf16Expert ex = bf16_expert(gt, W, RS, e, N_exp, K);
  const float rs = ex.scale;
  const bf16* rows[NW];
#pragma unroll
  for (int c = 0; c < CW; ++c) {
    rows[c] = ex.w + size_t(min(col0 + c, N_exp - 1)) * K;
    if constexpr (FUSE_ACT) rows[CW + c] = ex.w + size_t(min(col0 + c + I_or_H, N_exp - 1)) * K;
  }

  int rids[BT], pids[BT];
#pragma unroll
  for (int b = 0; b < BT; ++b) {
    pids[b] = b < nb ? pairs[tk.p0 + b] : 0;
    rids[b] = IS_DOWN ? pids[b] : (pids[b] / top_k);
  }
  float acc[NW][BT] = {};
  for (int k0 = 0; k0 < K; k0 += kMoeKT) {
    const int kt = min(kMoeKT, K - k0);
    stage_f32_tile<BT>(x, ldx, rids, nb, k0, kt, sm);
    __syncthreads();
    if (col0 < N_work) bf16_rows_step<BT, NW>(rows, k0, kt, lane, nb, sm, acc);
    __syncthreads();
  }
#pragma unroll
  for (int c = 0; c < CW; ++c) {
    const int col = col0 + c;
    if (col >= N_work) break;
#pragma unroll
    for (int b = 0; b < BT; ++b) {
      if (b >= nb) break;
      const float g = warp_tree_sum(acc[c][b]) * rs;
      if constexpr (FUSE_ACT) {
        const float u = warp_tree_sum(acc[CW + c][b]) * rs;
        if (lane == 0)
          out[size_t(pids[b]) * ld_out + col] =
              bf16_act<MACT>(mact, situ_beta, situ_linear_beta, exact_situ != 0, g, u, e, col, I_or_H);
      } else if (lane == 0) {
        out[size_t(pids[b]) * ld_out + col] = g;
      }
    }
  }
}

// The hybrid cold experts' bf16 pairs (hybrid.cu, weight-offload.md), a block a pair and its warps' columns.  In time:
// the CPU's sums (__ldcv: host memory the CPU wrote after this kernel's last visit read it; cold_bf16.cpp gives this
// kernel's bits) as they are, or activated.  Late or refused: the same sums from the expert's rows and a.xf, whose row
// is the pair's (a.pair_rows: down, on the pairs' activations) or its round row's.
template <bool FUSE_ACT>
__global__ void __launch_bounds__(32 * kMoeWarps) k_hybrid_finish_bf16(HybridFinish a) {
  constexpr int CW = FUSE_ACT ? kBf16GuCols : kBf16DownCols, NW = FUSE_ACT ? 2 * CW : CW;
  const HybridVisit& v = *a.visit;
  const int q = int(blockIdx.y);
  if (q >= v.count) return;
  const int pair = v.pair[q], N_work = FUSE_ACT ? a.I : a.N;
  float* orow = a.out + size_t(pair) * a.ld_out;
  if (!v.late) {
    const int col = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (a.only_if_late || col >= N_work) return;
    const float* raw = a.box->out() + size_t(q) * a.box->ld_out;
    if constexpr (FUSE_ACT)
      orow[col] = bf16_act<false>(MoeAct{}, a.situ_beta, a.situ_linear_beta, a.exact_situ, __ldcv(raw + col),
                                  __ldcv(raw + col + a.I), 0, col, a.I);
    else
      orow[col] = __ldcv(raw + a.col_off + col);
    return;
  }
  __shared__ __align__(16) float sm[1][kMoeKT];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col0 = (int(blockIdx.x) * kMoeWarps + warp) * CW;
  const Bf16Expert ex = bf16_expert(a.gt, reinterpret_cast<const bf16*>(a.W), a.RS, v.slot[q], a.N, a.K);
  Bf16Expert up = ex;  // its own matrix where stored apart, else the rows after gate's
  if constexpr (FUSE_ACT) {
    if (a.W_up || a.gt_up.group_base)
      up = bf16_expert(a.gt_up, reinterpret_cast<const bf16*>(a.W_up), a.RS_up, v.slot[q], a.N, a.K);
    else
      up.w += size_t(a.I) * a.K;
  }
  const bf16* rows[NW];
#pragma unroll
  for (int c = 0; c < CW; ++c) {
    const size_t at = size_t(min(col0 + c, N_work - 1)) * a.K;
    rows[c] = ex.w + at;
    if constexpr (FUSE_ACT) rows[CW + c] = up.w + at;
  }
  const int rids[1] = {a.pair_rows ? pair : pair / a.top_k};
  float acc[NW][1] = {};
  for (int k0 = 0; k0 < a.K; k0 += kMoeKT) {
    const int kt = min(kMoeKT, a.K - k0);
    stage_f32_tile<1>(a.xf, a.K, rids, 1, k0, kt, sm);
    __syncthreads();
    if (col0 < N_work) bf16_rows_step<1, NW>(rows, k0, kt, lane, 1, sm, acc);
    __syncthreads();
  }
#pragma unroll
  for (int c = 0; c < CW; ++c) {
    const int col = col0 + c;
    if (col >= N_work) break;
    const float g = warp_tree_sum(acc[c][0]) * ex.scale;
    if constexpr (FUSE_ACT) {
      const float u = warp_tree_sum(acc[CW + c][0]) * up.scale;
      if (lane == 0)
        orow[col] = bf16_act<false>(MoeAct{}, a.situ_beta, a.situ_linear_beta, a.exact_situ, g, u, 0, col, a.I);
    } else if (lane == 0) {
      orow[col] = g;
    }
  }
}

// The rows of a tensor-core task for a chunk of rc rows and M pairs of a pass of `pass` rows.  The prompt kernel follows
// the pass, never the chunks the scratch splits it into: every prompt pass of more than FLYX_MAX_ROWS rows on a block
// type the prompt kernel is compiled for (mmq: moe_mmq_type) takes its 64-row tasks in every chunk, its last one of
// 16 rows or fewer too, whatever their density, so a row's sums depend neither on the pass nor on where the chunks
// fall (numerics class K).  Everything else keeps the rounds' bits: a dense chunk of more than FLYX_MAX_ROWS rows (2 or
// more rows an expert on average) the tensor-core kernels on tasks of 16 rows (the MMA kernel or the wide one, as
// moe_blocks_impl.cuh's launch_mma_q8 picks) or on the type's tasks of 32 rows (MoeBlockOps::mma_rows: the wide
// kernel's, the same bits at either height), the rest the low-register dp4a kernels (4-row tasks); so do a round's rows
// (Launch::round_rows, a wide round's up to FLYX_MAX_WIDE_ROWS: numerics class R), the passes of 16 rows or fewer,
// and every pass with option moe_mmq=0.
bool moe_prompt_mmq(const Launch& L, int pass, bool mmq) {
  return !L.round_rows && pass > FLYX_MAX_ROWS && opts(L).moe_mmq && mmq;
}

int moe_mma_rows(const Launch& L, int pass, int rc, int M, int n_experts, bool mmq, const MoeBlockOps& ops, int K) {
  if (moe_prompt_mmq(L, pass, mmq)) return kMoeMmqRows;
  if (rc <= FLYX_MAX_ROWS || M < 2 * n_experts) return 0;
  return ops.mma_rows ? ops.mma_rows(M, n_experts, K) : 16;
}

// A larger route group changes only the number of rows sharing weights. Preserve the old
// chunk for rounds, legacy kernels and callers with only a chunk of input staging.
int moe_packed_chunk(const MoeScratch* sc, const Launch& L, int rows, int pass, int n_experts, int top_k,
                     size_t inputs, bool mmq) {
  if (!sc) return rows;
  // A chunk of a whole pass (MoeScratch::chunk_rows where moe_stage_chunk_rows gives the pass) within grid.y on
  // the smallest tasks the callers group, of 4 rows (the dp4a and a16h kernels': their bm), as chunks of 256 rows were
  // at any top_k: max_work_tiles(rows * top_k, n_experts, 4) <= kMaxGridY.  A pass of kMaxPrefillRows is within it
  // whole up to a top_k of 15; a row's bits are the same in any chunk.
  const int chunk = std::min(std::max(1, sc->chunk_rows), moe_grid_rows(n_experts, top_k, 4));
  if (!sc->q8_a || !moe_prompt_mmq(L, pass, mmq) || sc->group_rows <= chunk) return chunk;
  // MMQ tiles rows by kMoeMmqRows per expert, so grid.y = max_work_tiles(rows * top_k, n_experts, kMoeMmqRows).
  const int group = std::min({rows, sc->group_rows, moe_grid_rows(n_experts, top_k, kMoeMmqRows)});
  return group > chunk && sc->q8_capacity() / size_t(group) >= inputs ? group : chunk;
}

bool moe_round_scratch(const ExpertMat& W, int rows, int top_k, const MoeScratch* sc) {
  return rows > 0 && rows <= FLYX_MAX_ROWS && sc && rows <= sc->chunk_rows && W.n_experts <= sc->max_experts &&
         top_k > 0 && top_k <= sc->max_top_k && sc->pairs && sc->tasks && sc->n_tasks;
}

// The moe_dp4a configuration of a packed expert dp4a GEMM of `rows` rows of block type `dtype`: the options' where
// they force one compiled for this op and row band, else fused gate|up or down rules, else the original tiles.
int moe_dp4a_cfg(const KernelOptions& o, int dtype, int rows, bool fused_gate_up, bool is_down = false,
                 int K = INT_MAX) {
  if (o.moe_dp4a >= 0 && moe_dp4a_compiled(dtype, o.moe_dp4a, fused_gate_up, rows, is_down)) return o.moe_dp4a;
  if (fused_gate_up) return moe_gate_up_dp4a(o.tuning, dtype, rows);
  if (is_down) return moe_down_dp4a(o.tuning, dtype, rows, K);
  return tables::kMoeDp4aOriginal;
}

// ---- expert reads ahead (moe_prefetch) ------------------------------------------------------
// While a round's attention runs, a stream of its own guesses the experts the MoE after it will take (its router on
// the current residual row, normed by the MoE norm's gain only, in place of the mix the MoE will see) and asks L2 for
// their NVFP4 weights.  Only L2 is touched: the MoE's own loads and sums are unchanged, so a wrong guess costs
// bandwidth, never bits.
constexpr int kGuessWarps = 8;

template <class W>
__global__ void __launch_bounds__(32 * kGuessWarps)
    k_moe_guess(const float* x, const float* __restrict__ norm_w, float norm_offset, const W* __restrict__ router,
                const float* __restrict__ bias, int sigmoid, int E, int H, float* scores) {
  const int lane = threadIdx.x & 31, e = blockIdx.x * kGuessWarps + (threadIdx.x >> 5);
  if (e >= E) return;
  const W* w = router + size_t(e) * H;
  float acc = 0.f;
  for (int k = lane; k < H; k += 32) {
    const float g = norm_w ? (norm_offset + __ldg(norm_w + k)) : 1.f;
    acc = __fmaf_rn(float(w[k]), x[k] * g, acc);
  }
  acc = warp_tree_sum(acc);
  if (lane == 0) scores[e] = (sigmoid ? sigm(acc) : acc) + (bias ? bias[e] : 0.f);
}

__device__ __forceinline__ void l2_prefetch_bulk(const void* p, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
#endif
}

// L2 warm-up of weights a later kernel reads (l2_warm): the ranges laid end to end in pieces of 16 KB, whole 16
// bytes of a piece from a 16-byte boundary (what the instruction takes; the few bytes left come with the launch that
// reads them).  A grid of a thread a piece: thread t of the grid asks for the t-th.  A grid of fewer blocks (spread,
// l2_warm's blocks): block b's thread j asks for pieces b + blocks j, and on by the grid's threads.  A block's
// requests reach L2 one after another, so there the blocks set the rate the bytes are asked at: at the bus's rate L2
// brings them all, at several times it only part of them.
__global__ void k_l2_warm(L2Ranges r, bool spread) {
  constexpr size_t kPiece = 16384;
  size_t total = 0;
  for (int i = 0; i < r.count; ++i) total += (r.n[i] + kPiece - 1) / kPiece;
  const size_t blocks = gridDim.x, threads = blocks * blockDim.x;
  const size_t first = spread ? blockIdx.x + blocks * threadIdx.x : size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  for (size_t p = first; p < total; p += threads) {
    size_t t = p;
    for (int i = 0; i < r.count; ++i) {
      const size_t pieces = (r.n[i] + kPiece - 1) / kPiece;
      if (t < pieces) {
        const size_t off = t * kPiece;
        const uint32_t n = uint32_t(min(kPiece, r.n[i] - off)) & ~15u;
        const uint8_t* a = static_cast<const uint8_t*>(r.p[i]) + off;
        if (n && (reinterpret_cast<uintptr_t>(a) & 15u) == 0) l2_prefetch_bulk(a, n);
        break;
      }
      t -= pieces;
    }
  }
}

// An expert-major plane: one expert's bytes contiguous, per_expert of them (or grouped via group_base + group_off).
struct PrefetchPlane {
  const uint8_t* base = nullptr;
  const uint8_t* const* group_base = nullptr;
  size_t group_off = 0;
  size_t per_expert = 0;
  int group_experts = 0;
};

// Many blocks: block (j, q) asks L2 for plane q of the expert whose score ranks j-th (higher
// first, lower index on ties), a 16 KB piece a thread, so the requests go out at once.
__global__ void __launch_bounds__(256) k_moe_prefetch_wide(const float* scores, int E, const uint8_t* resident,
                                                           PrefetchPlane p0, PrefetchPlane p1, PrefetchPlane p2,
                                                           PrefetchPlane p3) {
  __shared__ float s_sc[256];
  __shared__ int s_e;
  const int tid = threadIdx.x, j = blockIdx.x;
  if (tid == 0) s_e = -1;
  if (tid < E) s_sc[tid] = fmaxf(scores[tid], -FLT_MAX);  // NaNs tie at the bottom, ordered by expert index
  __syncthreads();
  if (tid < E) {
    const float v = s_sc[tid];
    int rank = 0;
    for (int i = 0; i < E; ++i) rank += s_sc[i] > v || (s_sc[i] == v && i < tid);
    if (rank == j) s_e = tid;
  }
  __syncthreads();
  const int e = s_e;
  const PrefetchPlane pl = blockIdx.y == 0 ? p0 : blockIdx.y == 1 ? p1 : blockIdx.y == 2 ? p2 : p3;
  if (e < 0 || (!pl.base && !pl.group_base)) return;
  if (resident && !resident[e]) return;
  constexpr size_t kPiece = 16384;
  const uint8_t* a = nullptr;
  if (pl.group_base && pl.group_experts > 0) {
    const int grp = e / pl.group_experts;
    const int le = e - grp * pl.group_experts;
    const uint8_t* gbase = pl.group_base[grp];
    if (!gbase) return;
    a = gbase + pl.group_off + size_t(le) * pl.per_expert;
  } else {
    a = pl.base + size_t(e) * pl.per_expert;
  }
  const size_t pieces = (pl.per_expert + kPiece - 1) / kPiece;
  for (size_t c = tid; c < pieces; c += blockDim.x) {
    const size_t off = c * kPiece;
    const uint32_t n = uint32_t(min(kPiece, pl.per_expert - off)) & ~15u;
    if (n && ((reinterpret_cast<uintptr_t>(a + off) & 15u) == 0)) l2_prefetch_bulk(a + off, n);
  }
}

}  // namespace

const MoeDp4aConfig kMoeDp4aConfigs[] = {
#define X(i, C, U) {C, U},
    FLYX_MOE_DP4A(X)
#undef X
};
const int kMoeDp4aConfigCount = FLYX_MOE_DP4A_COUNT;

const char* moe_dp4a_name(int cfg) {
  static constexpr const char* kNames[] = {
#define X(i, C, U) C == 0 ? "original" : #C "x" #U,
      FLYX_MOE_DP4A(X)
#undef X
  };
  return cfg >= 0 && cfg < FLYX_MOE_DP4A_COUNT ? kNames[cfg] : "default";
}

bool moe_dp4a_compiled(int dtype, int cfg, bool fused_gate_up, int rows, bool is_down) {
#if FLYX_TUNE_CANDIDATES
  return moe_dp4a_cfg_compiled(dtype, cfg, fused_gate_up, rows, 0, is_down);
#else
  if (cfg == tables::kMoeDp4aOriginal) return true;
  const int arch = compiled_arch();
  return arch > 0 && moe_dp4a_cfg_compiled(dtype, cfg, fused_gate_up, rows, arch, is_down);
#endif
}

int moe_gate_up_dp4a(int tuning, int dtype, int rows) {
  const int s = tables::rules_sku(tuning, tables::kFamilyMoeGateUp);
  for (const tables::MoeGateUpRule& r : tables::kMoeGateUp)
    if (r.sku == s && (r.dtype == dtype || r.dtype < 0) && rows >= r.lo && rows <= r.hi) return r.cfg;
  // gen_gemm_tables.py: every list of these rules ends with one for the rest
  throw std::runtime_error("moe_gate_up: no rule for " + std::to_string(rows) + " rows (variants)");
}

int moe_down_dp4a(int tuning, int dtype, int rows, int K) {
  const int s = tables::rules_sku(tuning, tables::kFamilyMoeDown);
  const MoeDownMatch m =
      moe_down_match_rules(tables::kMoeDown, static_cast<size_t>(tables::kMoeDownCount), s, dtype, rows, K, false);
  if (m.cfg >= 0) return m.cfg;
  throw std::runtime_error("moe_down: no rule for " + std::to_string(rows) + " rows (variants)");
}

int moe_down_half(int tuning, int dtype, int rows, int K) {
  const int s = tables::rules_sku(tuning, tables::kFamilyMoeDown);
  return moe_down_half_from_rules(tables::kMoeDown, static_cast<size_t>(tables::kMoeDownCount), s, dtype, rows, K);
}

const char* moe_down_half_name(int cfg) {
  switch (cfg) {
    case 0: return "off";
    case 1: return "1";
    case 2: return "2";
    case 4: return "4";
    default: return "default";
  }
}

bool moe_down_half_compiled(int dtype, int c, int rows) {
#if FLYX_TUNE_CANDIDATES
  return moe_dp4a_half_cfg_compiled(dtype, c, rows, 0);
#else
  if (c == 2 && is_moe_dp4a_half_default_type(dtype)) return true;
  const int arch = compiled_arch();
  return arch > 0 && moe_dp4a_half_cfg_compiled(dtype, c, rows, arch);
#endif
}

void moe_guess_scores(const float* x, const float* norm_w, float norm_offset, const bf16* router_b16,
                      const float* router_f32, const float* bias, bool gating_sigmoid, int E, int H, float* scores,
                      cudaStream_t st) {
  if (!sm90_or_newer() || E <= 0 || E > 256 || H <= 0 || !x || !scores || (!router_b16 && !router_f32)) return;
  const int grid = (E + kGuessWarps - 1) / kGuessWarps;
  if (router_b16)
    k_moe_guess<bf16><<<grid, 32 * kGuessWarps, 0, st>>>(x, norm_w, norm_offset, router_b16, bias, int(gating_sigmoid),
                                                          E, H, scores);
  else
    k_moe_guess<float><<<grid, 32 * kGuessWarps, 0, st>>>(x, norm_w, norm_offset, router_f32, bias,
                                                           int(gating_sigmoid), E, H, scores);
}

// Of the n best-scored experts (0 or less: all top_k), the planes of `all` (gate|up codes, their scales, down codes,
// their scales) that the bits of `planes` name.  The planes asked for, first in the grid: no block for one left out.
static void prefetch_planes(const float* scores, int E, int top_k, const uint8_t* resident, int planes, int n,
                            const PrefetchPlane (&all)[4], cudaStream_t st) {
  PrefetchPlane p[4] = {};
  int np = 0;
  for (int q = 0; q < 4; ++q)
    if (planes & (1 << q)) p[np++] = all[q];
  const int k = n > 0 ? std::min(n, top_k) : top_k;
  k_moe_prefetch_wide<<<dim3(k, np), 256, 0, st>>>(scores, E, resident, p[0], p[1], p[2], p[3]);
}

void moe_prefetch(const float* scores, int E, int top_k, int H, int I, const ExpertMat& gate_up, const ExpertMat& down,
                  int planes, int n, cudaStream_t st) {
  if (!sm90_or_newer() || !(planes & 15) || !scores || E < 1 || E > 256 || top_k < 1 ||
      top_k > std::min(E, kRouteTop) || gate_up.packed() || down.packed())
    return;
  const size_t gu_n = size_t(gate_up.N), dn_n = size_t(down.N);
  const PrefetchPlane all[4] = {{gate_up.q, nullptr, 0, gu_n * size_t(H) / 2, 0},
                                {gate_up.s, nullptr, 0, gu_n * size_t(H) / 16, 0},
                                {down.q, nullptr, 0, dn_n * size_t(I) / 2, 0},
                                {down.s, nullptr, 0, dn_n * size_t(I) / 16, 0}};
  prefetch_planes(scores, E, top_k, nullptr, planes, n, all, st);
}

void moe_prefetch_grouped(const float* scores, int E, int top_k, int H, int I, const ExpertMat& gate_up,
                          const ExpertMat& down, const ExpertGroupTable& gt_gu, const ExpertGroupTable& gt_dn,
                          const uint8_t* resident, int planes, int n, cudaStream_t st) {
  if (!sm90_or_newer() || !(planes & 15) || !scores || E < 1 || E > 256 || top_k < 1 ||
      top_k > std::min(E, kRouteTop) || gate_up.packed() || down.packed() || !gt_gu.group_base ||
      gt_gu.group_experts <= 0 || !gt_dn.group_base || gt_dn.group_experts <= 0)
    return;
  const size_t gu_n = size_t(gate_up.N), dn_n = size_t(down.N);
  const PrefetchPlane all[4] = {
      {nullptr, gt_gu.group_base, gt_gu.data_off, gu_n * size_t(H) / 2, gt_gu.group_experts},
      {nullptr, gt_gu.group_base, gt_gu.scales_off, gu_n * size_t(H) / 16, gt_gu.group_experts},
      {nullptr, gt_dn.group_base, gt_dn.data_off, dn_n * size_t(I) / 2, gt_dn.group_experts},
      {nullptr, gt_dn.group_base, gt_dn.scales_off, dn_n * size_t(I) / 16, gt_dn.group_experts}};
  prefetch_planes(scores, E, top_k, resident, planes, n, all, st);
}

void moe_stage_q8(const float* x, int ldx, int K, int rows, const MoeScratch& sc, bool mins, cudaStream_t st) {
  if (mins) k_moe_stage_q8<true><<<rows, 256, 0, st>>>(x, ldx, K, sc.q8_a, sc.q8_d, sc.q8_s);
  else k_moe_stage_q8<false><<<rows, 256, 0, st>>>(x, ldx, K, sc.q8_a, sc.q8_d, sc.q8_s);
}

// The packed path's 8-bit staging: a programmatic dependent where packed_pdl says it pays, else a plain launch.
static void stage_q8_dependent(const float* x, int ldx, int K, int rows, const MoeScratch& sc, bool mins,
                               const Launch& L) {
  if (!packed_pdl(L)) return moe_stage_q8(x, ldx, K, rows, sc, mins, L.st);
  if (mins) launch_dependent(k_moe_stage_q8<true>, dim3(rows), dim3(256), L, x, ldx, K, sc.q8_a, sc.q8_d, sc.q8_s);
  else launch_dependent(k_moe_stage_q8<false>, dim3(rows), dim3(256), L, x, ldx, K, sc.q8_a, sc.q8_d, sc.q8_s);
}

bool l2_warm(const L2Ranges& r, cudaStream_t st, int blocks) {
  if (!sm90_or_newer()) return false;
  size_t pieces = 0;
  for (int i = 0; i < r.count; ++i) pieces += (r.n[i] + 16383) / 16384;
  if (!pieces) return false;
  if (blocks > 0) k_l2_warm<<<unsigned(std::min(pieces, size_t(blocks))), 128, 0, st>>>(r, true);
  else k_l2_warm<<<unsigned((pieces + 127) / 128), 128, 0, st>>>(r, false);
  return true;
}

void L2Ranges::add(const BlockMat& W, int K) {
  const BlockLayout lo = blocks_layout(W.dtype);
  if (!W.data || lo.values <= 0 || K % lo.values) return;
  const size_t blocks = size_t(W.rows) * size_t(K / lo.values);
  add(W.data, blocks * size_t(lo.stride));
  add(W.scales, blocks * size_t(lo.scales) * sizeof(uint16_t));
}

// The blocks: the caller's, a GPU's tuning table's count unless an option says (ahead_blocks, gdn_ahead_blocks and
// mixer_ahead_blocks in variants/sm120/tables/rtxpro6000.toml and rtx5090.toml say how each was measured).
bool blocks_ahead(const L2Ranges& r, const Launch& L, int blocks) {
  return blocks > 0 && l2_warm(r, L.st, blocks);
}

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

void situ_rows(const float* gu, int ld_gu, int I, float beta, float linear_beta, float* out, int ld_out, int rows,
               cudaStream_t st, bool exact) {
  if (rows <= 0 || I <= 0) return;
  for (int at = 0; at < rows;) {
    const int count = std::min(rows - at, kMaxGridY);
    k_situ_rows<<<dim3(ceil_div(I, 256), count), 256, 0, st>>>(gu + size_t(at) * ld_gu, ld_gu, I, beta, linear_beta,
                                                               out + size_t(at) * ld_out, ld_out, int(exact));
    at += count;
  }
}

void moe_act_rows(const float* gu, int ld_gu, int I, const MoeAct& act, const int* eidx, float* out, int ld_out,
                  int rows, cudaStream_t st, bool exact) {
  // SwiGLU and SiTU with no biases: situ_rows' kernel, exact as it takes it; the others have no exact form.
  if (moe_act_base(act))
    return situ_rows(gu, ld_gu, I, moe_situ_beta(act), moe_situ_linear_beta(act), out, ld_out, rows, st, exact);
  if (rows <= 0 || I <= 0) return;
  for (int at = 0; at < rows;) {
    const int count = std::min(rows - at, kMaxGridY);
    k_moe_act_rows<<<dim3(ceil_div(I, 256), count), 256, 0, st>>>(gu + size_t(at) * ld_gu, ld_gu, I, act,
                                                                  eidx ? eidx + at : nullptr,
                                                                  out + size_t(at) * ld_out, ld_out);
    at += count;
  }
}

// A prompt pass's block counts its pairs' experts in shared memory and adds each expert's count once: its thousands
// of pairs on a few hot experts no longer retry compare-and-swap on the same global words (0.22 ms a layer visit of
// 1,024 rows on Inkling-2, 5070 Ti).  A round's few pairs (more than kPlaceSharedPerExpert an expert on average: not)
// keep the direct increments, without the block's clearing and barriers.  The counts are the same either way.
constexpr int kPlaceThreads = 256, kPlacePairs = 2048, kPlaceSharedExperts = 4096, kPlaceSharedPerExpert = 4;
__global__ void __launch_bounds__(kPlaceThreads)
    k_moe_place_ids(int* ids, int pairs, int experts, const int* slots, uint32_t* counts, int* invalid, bool local) {
  extern __shared__ uint32_t s_counts[];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (local) {
    for (int e = threadIdx.x; e < experts; e += blockDim.x) s_counts[e] = 0;
    __syncthreads();
  }
  for (size_t slot = i; slot < size_t(pairs); slot += size_t(blockDim.x) * gridDim.x) {
    const int id = ids[slot];
    if (unsigned(id) >= unsigned(experts)) {
      if (invalid) atomicExch(invalid, 1);
      ids[slot] = invalid ? 0 : -1;
    } else {
      if (local) atomicAdd(s_counts + id, 1u);
      else if (counts) saturating_add(counts + id, 1u);
      ids[slot] = slots ? slots[id] : id;
    }
  }
  if (local) {
    __syncthreads();
    for (int e = threadIdx.x; e < experts; e += blockDim.x)
      if (const uint32_t n = s_counts[e]) saturating_add(counts + e, n);
  }
}

void moe_place_ids(int* ids, int pairs, int experts, const int* slots, uint32_t* counts, int* invalid,
                   cudaStream_t st) {
  const int blocks = std::max(1, ceil_div(pairs, kPlacePairs));
  const bool local = counts && experts <= kPlaceSharedExperts && pairs > kPlaceSharedPerExpert * experts;
  const size_t smem = local ? size_t(experts) * sizeof(uint32_t) : 0;
  k_moe_place_ids<<<blocks, kPlaceThreads, smem, st>>>(ids, pairs, experts, slots, counts, invalid, local);
}

bool moe_group_cluster_takes(int E) {
  if (E < 1 || !sm90_or_newer()) return false;
  static std::mutex mu;
  static std::map<int, bool> decided;
  const std::lock_guard<std::mutex> lock(mu);
  if (const auto it = decided.find(E); it != decided.end()) return it->second;
  const auto serves = [E](auto kernel) {
    cudaLaunchAttribute at{};
    const cudaLaunchConfig_t cfg = group_cluster_config(E, nullptr, &at);
    if (size_t(optin_dynamic_smem(kernel)) < cfg.dynamicSmemBytes) return false;
    int clusters = 0;
    if (cudaOccupancyMaxActiveClusters(&clusters, kernel, &cfg) != cudaSuccess) {
      cudaGetLastError();  // the refused query's error, not the next launch's
      return false;
    }
    return clusters > 0;
  };
  return decided[E] = serves(k_moe_group_tasks_cluster<false>) && serves(k_moe_group_tasks_cluster<true>);
}

void moe_group_pairs(const int* eidx, int M, int E, int bm, int first, const MoeScratch* sc, cudaStream_t st,
                     bool cluster) {
  if (cluster && !moe_group_cluster_takes(E))
    throw std::logic_error("moe_group_pairs: a cluster of blocks the device does not take for these experts");
  group_wide(eidx, M, E, bm, first, sc, st, cluster);
}

// The pairs' ids in shared memory once; each pair finds its expert's first pair there, not through global memory.
__global__ void __launch_bounds__(256) k_gather_plan(const int* ids, int pairs, const uint8_t* resident, int split,
                                                     int copies, int* out_ids, int* copy_slot) {
  __shared__ int s_ids[kGatherPlanPairs], s_rank[kGatherPlanPairs];
  for (int p = threadIdx.x; p < pairs; p += blockDim.x) s_ids[p] = ids[p];
  __syncthreads();
  auto first_of = [&](int p) {
    int first = 0;
    while (s_ids[first] != s_ids[p]) ++first;
    return first;
  };
  // An id outside the bank (a router's invalid one) stays as it is, as a resident expert's.
  for (int p = threadIdx.x; p < pairs; p += blockDim.x)
    s_rank[p] = first_of(p) == p && unsigned(s_ids[p]) < unsigned(split) && !resident[s_ids[p]];
  __syncthreads();
  if (threadIdx.x == 0)
    for (int p = 0, rank = 0; p < pairs; ++p) {
      const int takes = s_rank[p];
      s_rank[p] = takes ? rank : -1;
      rank += takes;
    }
  __syncthreads();
  for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
    const int first = first_of(p), rank = s_rank[first];
    const bool copied = rank >= 0 && rank < copies;
    out_ids[p] = copied ? split + rank : s_ids[p];
    copy_slot[p] = copied && first == p ? rank : -1;
  }
}

void gather_plan(const int* ids, int pairs, const uint8_t* resident, int split, int copies, int* out_ids,
                 int* copy_slot, cudaStream_t st) {
  if (pairs < 1 || pairs > kGatherPlanPairs || !resident) throw std::logic_error("gather_plan: invalid pairs");
  k_gather_plan<<<1, 256, 0, st>>>(ids, pairs, resident, split, copies, out_ids, copy_slot);
}

// pass_gather_plan's block: the experts' marks in shared memory (1 where a pair routes to it and it is off the device),
// then each thread's run of experts ranked by a block scan, then every pair's gathered id.
constexpr int kPassGatherThreads = 1024;
__global__ void __launch_bounds__(kPassGatherThreads)
    k_pass_gather_plan(const int* ids, int pairs, const uint8_t* resident, int experts, int* out_ids, int* order,
                       int* count) {
  extern __shared__ int s_rank[];  // [experts]
  __shared__ int s_warp[kPassGatherThreads / 32];
  for (int e = threadIdx.x; e < experts; e += blockDim.x) s_rank[e] = 0;
  __syncthreads();
  for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
    const int id = ids[p];
    if (unsigned(id) < unsigned(experts) && !resident[id]) s_rank[id] = 1;
  }
  __syncthreads();
  const int per = (experts + int(blockDim.x) - 1) / int(blockDim.x);
  const int lo = min(experts, int(threadIdx.x) * per), hi = min(experts, lo + per);
  int mine = 0;
  for (int e = lo; e < hi; ++e) mine += s_rank[e];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int incl = mine;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += v;
  }
  if (lane == 31) s_warp[warp] = incl;
  __syncthreads();
  if (warp == 0) {
    int w = lane < int(blockDim.x >> 5) ? s_warp[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, w, o);
      if (lane >= o) w += v;
    }
    s_warp[lane] = w;
  }
  __syncthreads();
  int rank = incl - mine + (warp ? s_warp[warp - 1] : 0);
  for (int e = lo; e < hi; ++e) {
    const int takes = s_rank[e];
    s_rank[e] = takes ? rank : -1;
    if (takes) order[rank++] = e;
  }
  if (threadIdx.x == blockDim.x - 1) *count = rank;
  __syncthreads();
  for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
    const int id = ids[p];
    out_ids[p] = unsigned(id) < unsigned(experts) && s_rank[id] >= 0 ? experts + s_rank[id] : id;
  }
}

void pass_gather_plan(const int* ids, int pairs, const uint8_t* resident, int experts, int* out_ids, int* order,
                      int* count, cudaStream_t st) {
  if (pairs < 1 || experts < 1 || experts > kPassGatherExperts || !resident || !out_ids || !order || !count)
    throw std::logic_error("pass_gather_plan: invalid pairs, experts or buffers");
  k_pass_gather_plan<<<1, kPassGatherThreads, size_t(experts) * sizeof(int), st>>>(ids, pairs, resident, experts,
                                                                                   out_ids, order, count);
}

// Expert e (numbered across every group) of the plane this block's blockIdx.x falls in, copied to that plane's target
// at slot: the plane's blocks stride over its bytes, 16 at a time where the size and both ends are 16-byte aligned.
__device__ __forceinline__ void copy_grouped_expert(const GroupedGatherPlanes& planes, int e, int slot) {
  const int g = e / planes.group_experts;
  const int le = e - g * planes.group_experts;
  int block = blockIdx.x, which = 0;
  while (block >= planes.plane[which].blocks) block -= planes.plane[which++].blocks;
  const GroupedGatherPlane& plane = planes.plane[which];
  const uint8_t* src = plane.group_base[g] + plane.group_off + size_t(le) * plane.stride;
  uint8_t* dst = plane.target + size_t(slot) * plane.stride;
  size_t i = size_t(block) * blockDim.x + threadIdx.x;
  const size_t step = size_t(plane.blocks) * blockDim.x;
  if (!(plane.stride % 16) && !(reinterpret_cast<uintptr_t>(src) % 16) && !(reinterpret_cast<uintptr_t>(dst) % 16)) {
    for (; i < plane.stride / 16; i += step) reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
  } else {
    for (; i < plane.stride; i += step) dst[i] = src[i];
  }
}

__global__ void k_pass_gather_copy(GroupedGatherPlanes planes, const int* order, const int* count, int first) {
  const int slot = blockIdx.y, rank = first + slot;
  if (rank >= *count) return;
  copy_grouped_expert(planes, order[rank], slot);
}

void pass_gather_copy(const GroupedGatherPlanes& planes, const int* order, const int* count, int first, int slots,
                      cudaStream_t st) {
  if (!planes.blocks || slots < 1) return;
  if (planes.group_experts <= 0 || planes.count < 0 || planes.count > GroupedGatherPlanes::kMaxPlanes || first < 0)
    throw std::logic_error("pass_gather_copy: invalid planes or ranks");
  k_pass_gather_copy<<<dim3(planes.blocks, slots), 128, 0, st>>>(planes, order, count, first);
}

static void hybrid_finish_bf16(const HybridFinish& a, bool fuse_act, int pairs, cudaStream_t st) {
  if (a.act_bf16 || !a.xf || !a.out || (!a.gt.group_base && !a.W))
    throw std::logic_error("hybrid_finish: bf16 experts take and give float32 rows");
  if (pairs <= 0) return;
  const dim3 grid(ceil_div(fuse_act ? a.I : a.N, kMoeWarps * (fuse_act ? kBf16GuCols : kBf16DownCols)), pairs);
  if (fuse_act) k_hybrid_finish_bf16<true><<<grid, 32 * kMoeWarps, 0, st>>>(a);
  else k_hybrid_finish_bf16<false><<<grid, 32 * kMoeWarps, 0, st>>>(a);
}

void hybrid_finish(const HybridFinish& a, int dtype, bool fuse_act, int pairs, cudaStream_t st) {
  if (dtype == FLYX_DT_NVFP4) {
    if (a.act_bf16 || !a.xf || (!a.gt.group_base && (!a.W || !a.S)))
      throw std::logic_error("hybrid_finish: NVFP4 takes float32 rows");
    if (pairs <= 0) return;
    const dim3 grid(ceil_div(fuse_act ? a.I : a.N, kVecWarps * (fuse_act ? kVecRows / 2 : kVecRows)), pairs);
    if (fuse_act) k_hybrid_finish_nvfp4<true><<<grid, 32 * kVecWarps, 0, st>>>(a);
    else k_hybrid_finish_nvfp4<false><<<grid, 32 * kVecWarps, 0, st>>>(a);
    return;
  }
  if (dtype == kColdBf16Rows) return hybrid_finish_bf16(a, fuse_act, pairs, st);
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(dtype);
  if (!ops || !ops->hybrid_finish) throw std::logic_error("hybrid_finish: a block type the CPU does not compute");
  if (pairs > 0) ops->hybrid_finish(a, fuse_act, pairs, st);
}

template <bool MINS>
__global__ void __launch_bounds__(256)
    k_hybrid_stage_q8_late(const HybridVisit* __restrict__ visit, const float* __restrict__ x, int ldx, int K,
                           int8_t* __restrict__ q8_a, float* __restrict__ q8_d, float* __restrict__ q8_s) {
  const HybridVisit& v = *visit;
  const int q = int(blockIdx.x);
  if (!v.late || q >= v.count) return;
  const int r = v.pair[q], warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int units = K >> 5;
  const int sub = lane & 7, g_in_warp = lane >> 3;
  const size_t row_at = size_t(r) * ldx;
  const bool aligned4 = (ldx & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0;
  for (int base = warp * 4; base < units; base += (int(blockDim.x) >> 5) * 4) {
    const int grp = base + g_in_warp;
    float4 val = make_float4(0.f, 0.f, 0.f, 0.f);
    if (grp < units) {
      const float* src = x + row_at + size_t(grp) * 32 + 4 * sub;
      if (aligned4) val = *reinterpret_cast<const float4*>(src);
      else val = make_float4(src[0], src[1], src[2], src[3]);
    }
    float m = fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float dg = 0.f;
    int s16 = 0;
    if (grp < units) {
      dg = m / 127.f;
      const int p0 = q8_of(val.x, dg), p1 = q8_of(val.y, dg), p2 = q8_of(val.z, dg), p3 = q8_of(val.w, dg);
      const uint32_t packed = uint32_t(uint8_t(int8_t(p0))) | (uint32_t(uint8_t(int8_t(p1))) << 8) |
                              (uint32_t(uint8_t(int8_t(p2))) << 16) | (uint32_t(uint8_t(int8_t(p3))) << 24);
      reinterpret_cast<uint32_t*>(q8_a + size_t(r) * K + size_t(grp) * 32)[sub] = packed;
      if (sub == 0) q8_d[size_t(r) * units + grp] = dg;
      if constexpr (MINS) s16 = p0 + p1 + p2 + p3;
    }
    if constexpr (MINS) {
      s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
      s16 += __shfl_xor_sync(0xffffffffu, s16, 2);
      if (grp < units && (sub & 3) == 0) q8_s[(size_t(r) * units + grp) * 2 + (sub >> 2)] = dg * float(s16);
    }
  }
}

void hybrid_stage_q8_late(const HybridVisit* visit, const float* act, int ld_act, int K, const MoeScratch& sc,
                          int pairs, cudaStream_t st, bool mins) {
  if (pairs <= 0) return;
  if (mins && sc.q8_s)
    k_hybrid_stage_q8_late<true><<<pairs, 256, 0, st>>>(visit, act, ld_act, K, sc.q8_a, sc.q8_d, sc.q8_s);
  else
    k_hybrid_stage_q8_late<false><<<pairs, 256, 0, st>>>(visit, act, ld_act, K, sc.q8_a, sc.q8_d, nullptr);
}

void hybrid_finish_down(const HybridFinish& a, int dtype, int pairs, cudaStream_t st) {
  if (dtype == kColdBf16Rows) return hybrid_finish_bf16(a, false, pairs, st);
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(dtype);
  if (!ops || !ops->hybrid_finish_down)
    throw std::logic_error("hybrid_finish_down: a block type the CPU does not compute for down");
  if (pairs > 0) ops->hybrid_finish_down(a, pairs, st);
}

__global__ void k_gather_copy_grouped(GroupedGatherPlanes planes, const int* ids, const int* copy_slot) {
  const int pair = blockIdx.y, slot = copy_slot[pair];
  if (slot < 0) return;
  copy_grouped_expert(planes, ids[pair], slot);
}

void gather_copy_grouped(GroupedGatherPlanes planes, const int* ids, const int* copy_slot, int pairs, cudaStream_t st) {
  if (!planes.blocks || planes.group_experts <= 0) return;
  if (planes.count < 0 || planes.count > GroupedGatherPlanes::kMaxPlanes)
    throw std::logic_error("gather_copy_grouped: more planes than GroupedGatherPlanes holds");
  k_gather_copy_grouped<<<dim3(planes.blocks, pairs), 128, 0, st>>>(planes, ids, copy_slot);
}

void moe_sum_slots(const float* slots, const float* weights, int rows, int top_k, int hidden, float* out,
                   bool accumulate, cudaStream_t st, bool fast, const __half* pairs16, const int* eidx,
                   const float* bias) {
  if (bias && (pairs16 || !eidx)) throw std::logic_error("moe_sum_slots: down biases need float32 slots and experts");
  const bool vec4 = !bias && fast && top_k <= kMoeRouteMaxTopK && (hidden & 3) == 0 &&
                    (reinterpret_cast<uintptr_t>(pairs16 ? static_cast<const void*>(pairs16) : slots) &
                     (pairs16 ? 7u : 15u)) == 0 &&
                    (reinterpret_cast<uintptr_t>(out) & 15u) == 0;
  for (int at = 0; at < rows;) {
    const int count = std::min(rows - at, kMaxGridY);
    const size_t first = size_t(at) * top_k;
    const float* src = pairs16 ? reinterpret_cast<const float*>(pairs16 + first * hidden) : slots + first * hidden;
    if (vec4) {
      const int H4 = hidden >> 2;
      auto kernel = pairs16 ? k_moe_weighted_sum_vec4<true> : k_moe_weighted_sum_vec4<false>;
      kernel<<<dim3(ceil_div(H4, 256), count), 256, 0, st>>>(src, weights + first, top_k, H4,
                                                             out + size_t(at) * hidden, H4, int(accumulate));
    } else {
      auto kernel = bias ? weighted_sum_kernel(bias) : pairs16 ? k_moe_weighted_sum<true> : k_moe_weighted_sum<false>;
      kernel<<<dim3(ceil_div(hidden, 256), count), 256, 0, st>>>(src, weights + first, top_k, hidden,
                                                                 out + size_t(at) * hidden, hidden, int(accumulate),
                                                                 bias ? eidx + first : nullptr, bias);
    }
    at += count;
  }
}

bool moe_sum_slots_shared_takes(const float* slots, const float* x, const float* input, const float* router,
                                const float* expert, int top_k, int hidden, const __half* pairs16) {
  const void* src = pairs16 ? static_cast<const void*>(pairs16) : static_cast<const void*>(slots);
  if (!src || !x || !expert) return false;
  if (router && !input) return false;
  if (hidden <= 0 || (hidden & 3) != 0 || top_k <= 0 || top_k > kMoeRouteMaxTopK) return false;
  if ((reinterpret_cast<uintptr_t>(src) & (pairs16 ? 7u : 15u)) != 0) return false;
  const uintptr_t bits = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(expert) |
                         (router ? (reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(router)) : 0u);
  return (bits & 15u) == 0;
}

void moe_sum_slots_shared(const float* slots, const float* weights, int rows, int top_k, int hidden, float* x,
                          const float* input, const float* router, const float* expert, const Launch& L,
                          const __half* pairs16, bool accumulate) {
  if (rows <= 0) return;
  if (!moe_sum_slots_shared_takes(slots, x, input, router, expert, top_k, hidden, pairs16))
    throw std::invalid_argument("moe_sum_slots_shared: unaligned pointers or unsupported dimensions");
  const int H4 = hidden >> 2;
  auto kernel = pairs16 ? k_moe_weighted_sum_shared_vec4<true> : k_moe_weighted_sum_shared_vec4<false>;
  for (int at = 0; at < rows;) {
    const int count = std::min(rows - at, kMaxGridY);
    const size_t first = size_t(at) * top_k;
    const size_t off = size_t(at) * hidden;
    const float* src = pairs16 ? reinterpret_cast<const float*>(pairs16 + first * hidden) : slots + first * hidden;
    const float* in_ptr = router ? (input + off) : nullptr;
    launch_dependent(kernel, dim3(count), dim3(512), L, src, weights + first, top_k, H4, x + off, in_ptr, router,
                     expert + off, int(accumulate));
    at += count;
  }
}

bool moe_down_pairs16(bool nvfp4, int blk_dtype, bool blk_q8, int pass_rows, int top_k, int H, int K,
                      const MoeScratch* sc, const Launch& L) {
  if (!opts(L).moe_pairs_f16 || L.round_rows || pass_rows <= FLYX_MAX_ROWS || !sc || !sc->down_buf || !sc->tasks ||
      !sc->pairs)
    return false;
  Launch pass = L;
  pass.pass_rows = pass_rows;
  if (nvfp4) {  // launch_nvfp4_down's W4A4 path for every group of the pass
    // moe_vec (a measurement option) keeps float32 pairs even where moe_nvfp4=2's W4A4 takes the pass's groups: under
    // it a streamed pass's calls take at most 16 rows (hybrid_moe.cpp), which this predicate does not follow.
    if ((H & 1) != 0) return false;
    const int group = std::min(pass_rows, nvfp4_group_rows(sc, top_k));
    return nvfp4_prompt(pass, pass_rows) && !moe_nvfp4_vec(pass, pass_rows) &&
           nvfp4_a4_take(pass, group * top_k, K, sc);
  }
  return moe_blocks_pairs16(blk_dtype, blk_q8, K, opts(L)) && sc->q8_a && moe_prompt_mmq(pass, pass_rows, true);
}

bool moe_blocks_pairs16(int blk_dtype, bool blk_q8, int K, const KernelOptions& o) {
  // moe_blocks_down's fast prompt kernels (moe_q8_fast: Q8_0, Q5_0, Q4_0, IQ4_NL) for every chunk of the pass
  const bool fast_type = blk_dtype == FLYX_DT_GGML_Q8_0 || blk_dtype == FLYX_DT_GGML_Q5_0 ||
                         blk_dtype == FLYX_DT_GGML_Q4_0 || blk_dtype == FLYX_DT_GGML_IQ4_NL;
  return fast_type && blk_q8 && o.moe_q8_fast && K % 64 == 0;  // K: kQ8FastBK
}

bool moe_q8_mins(const ExpertMat& W) {
  const MoeBlockOps* ops = W.packed() ? moe_block_ops(W.blk.dtype) : nullptr;
  return ops && ops->mins;
}

bool moe_round_q8(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc) {
  if (!W.packed() || !W.blk.q8 || K <= 0 || K % 32 != 0 || !moe_round_scratch(W, rows, top_k, sc)) return false;
  // A format with minima: whole warps of four groups only (K % 128), where k_moe_stage_q8's half-group sums, which
  // rmsnorm_moe_q8 has to reproduce, have every lane of the warp behind them.
  const bool sums_ok = !moe_q8_mins(W) || (sc->q8_s && K % 128 == 0);
  return sums_ok && sc->q8_a && sc->q8_d && sc->stage_elems >= size_t(rows) * K;
}

bool moe_round_bf16(const ExpertMat& W, int rows, int top_k, const MoeScratch* sc) {
  return W.bf16_rows() && moe_round_scratch(W, rows, top_k, sc) && sc->down_buf;
}

ExpertMat nvfp4_q8_view(const ExpertMat& W) {
  if (W.packed() || !W.q || !W.s) return W;
  ExpertMat v;
  v.n_experts = W.n_experts;
  v.N = W.N;
  v.rs = W.rs;
  v.blk.data = W.q;
  v.blk.scales = reinterpret_cast<const uint16_t*>(W.s);
  v.blk.dtype = FLYX_DT_GGML_NVFP4;
  v.blk.rows = W.n_experts * W.N;
  v.blk.q8 = true;
  return v;
}

bool moe_round_q8(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc, const Launch& L) {
  if (!W.packed() && W.q && moe_nvfp4_rounds_kind(L, rows) == kNvfp4RoundsQ8)
    return moe_round_q8(nvfp4_q8_view(W), rows, top_k, K, sc);
  return moe_round_q8(W, rows, top_k, K, sc);
}

int moe_nvfp4_rounds_kind(const Launch& L, int rows) {
  if (opts(L).moe_vec) return kNvfp4RoundsVec;
  const int pass = L.pass_rows > 0 ? L.pass_rows : rows;
  return L.round_rows || pass <= FLYX_MAX_ROWS ? nvfp4_rounds_of(opts(L)) : kNvfp4RoundsMma;
}

bool moe_nvfp4_vec(const Launch& L, int rows) { return moe_nvfp4_rounds_kind(L, rows) == kNvfp4RoundsVec; }

bool moe_situ_exact(const Launch& L, int rows, const ExpertMat& W) {
  const int pass = L.pass_rows > 0 ? L.pass_rows : rows;
  const bool takes = W.packed() ? W.blk.q8 : W.q ? moe_nvfp4_rounds_kind(L, rows) == kNvfp4RoundsQ8 : W.bf16_rows();
  return takes && opts(L).moe_situ == kSituExact && (L.round_rows || pass <= FLYX_MAX_ROWS);
}

bool moe_round_q8_down(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc, const Launch& L) {
  if (!W.packed() || !W.blk.q8 || rows <= 0 || top_k <= 0 || K <= 0 || K % 32 != 0 || !sc || !sc->q8_a || !sc->q8_d ||
      !sc->down_buf)
    return false;
  const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
  if (!ops) return false;
  if (ops->mins && (!sc->q8_s || K % 128 != 0)) return false;
  if (sc->q8_capacity() < size_t(rows) * size_t(top_k) * size_t(K)) return false;
  const bool has_sc = sc->tasks && sc->pairs && W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
  const int pass = L.pass_rows ? L.pass_rows : rows;
  const int chunk = moe_packed_chunk(has_sc ? sc : nullptr, L, rows, pass, W.n_experts, top_k, size_t(top_k) * K,
                                     W.blk.q8 && ops->mmq);
  return rows <= chunk;
}

bool moe_round_bf16_down(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc, const Launch& L) {
  return moe_nvfp4_rounds_kind(L, rows) == kNvfp4RoundsMma && !W.packed() && W.q && K > 0 && K % 64 == 0 &&
         moe_round_scratch(W, rows, top_k, sc) &&
         sc->down_buf && sc->bf16_a && sc->stage_elems >= size_t(rows) * top_k * K;
}

namespace {
// Whether a pass on MXFP4 experts with 8-bit inputs takes moe_mxfp4_q8_pass (MoeScratch::mxfp4_passes, option
// moe_mmq), not the blocks kernels every other GGML type takes
bool moe_mxfp4_q8_passes(const Launch& L, const MoeScratch* sc) { return sc && sc->mxfp4_passes && opts(L).moe_mmq; }
}  // namespace

// A pass (moe_gate_up and moe_down) on MXFP4 experts with MXFP8 inputs (FLYX_ACT_MXFP8, and FLYX_ACT_MXFP8_Q8's passes)
// or 8-bit ones where the pass kernel takes them (moe_mxfp4_q8_passes): the gate|up pass kernel writes the activations
// staged for the down pass kernel.
bool moe_mxfp4_act8_staged(const ExpertMat& W, int rows, const Launch& L, const MoeScratch* sc) {
  return W.packed() && W.blk.dtype == FLYX_DT_GGML_MXFP4 && !W.blk.bf16 &&
         (W.blk.mxfp8 || W.blk.mxfp8_q8 || (W.blk.q8 && moe_mxfp4_q8_passes(L, sc))) && rows > FLYX_MAX_ROWS &&
         !L.round_rows;
}

namespace {
// Where act8 (moe_gate_up, moe_down) holds the chunk of rows from r0 of `rows`, top_k pairs a row and K values a pair:
// its values, then its scales (sb bytes each) past every row's values.
size_t act8_values(int r0, int top_k, int K) { return size_t(r0) * top_k * K; }
size_t act8_scales(int rows, int r0, int top_k, int K, size_t sb) {
  return size_t(rows) * top_k * K + size_t(r0) * top_k * (K / 32) * sb;
}
}  // namespace

// Bank calls operate on grouped tiles of up to a whole pass (or a single-row direct dp4a pass with bank bounds;
// the pairs and tasks hold group_rows rows; a deferred reduction's down_buf all of them). Direct unbanked kernels
// index the complete expert table.
void check_bank(BankRange bank, const ExpertMat& weights, int rows, int k, const MoeScratch* sc, const Launch& L) {
  if (bank.first < 0 && bank.count == 0) return;
  if (bank.first < 0 || bank.count != weights.n_experts || rows < 1 || !sc || !sc->tasks || !sc->pairs ||
      !sc->n_tasks || rows > std::max(sc->chunk_rows, sc->group_rows) || k > sc->max_top_k ||
      bank.count > sc->max_experts ||
      (weights.q && moe_nvfp4_vec(L, rows) && rows > FLYX_MAX_ROWS))
    throw std::runtime_error("MoE bank requires grouped projection scratch for the entire tile");
}

void swiglu_moe_q8(const float* gu, int ld_gu, int I, int rows, const MoeScratch& sc, bool mins, cudaStream_t st,
                   int act, float limit) {
  if (rows <= 0 || I <= 0) return;
  if (I % 32 != 0 || (mins && I % 128 != 0) || !sc.q8_a || !sc.q8_d || (mins && !sc.q8_s))
    throw std::runtime_error("swiglu_moe_q8: invalid dimensions or Q8 scratch");
  if (act != FLYX_MOE_SWIGLU && act != FLYX_MOE_RELU2)
    throw std::logic_error("swiglu_moe_q8: an activation other than SwiGLU or a gateless expert's");
  const bool relu = act == FLYX_MOE_RELU2;
  const auto kernel = mins ? (relu ? k_swiglu_moe_q8<true, true> : k_swiglu_moe_q8<true, false>)
                           : (relu ? k_swiglu_moe_q8<false, true> : k_swiglu_moe_q8<false, false>);
  const int units = I >> 5;
  for (int at = 0; at < rows;) {
    const int count = std::min(rows - at, kMaxGridY);
    const float* g = gu + size_t(at) * ld_gu;
    int8_t* a = sc.q8_a + size_t(at) * I;
    float* d = sc.q8_d + size_t(at) * units;
    float* s = sc.q8_s ? sc.q8_s + size_t(at) * units * 2 : nullptr;
    kernel<<<dim3(count, relu ? ceil_div(I, 1024) : 1), 256, 0, st>>>(g, ld_gu, I, a, d, s, relu ? limit : 0.f);
    at += count;
  }
}

// moe_bank_gate_up's and moe_down_rows's packed path, ahead of which no other path takes W in a pass (NVFP4's 8-bit
// view, MXFP8 or bf16) but the 8-bit MXFP4 pass kernels, whose sums are the prompt MMQ kernel's bits at every tile
// shape: neither's bits depend on a count of experts.
bool moe_pass_mmq_weights(const ExpertMat& W, const KernelOptions& o) {
  if (!W.packed() || !W.blk.q8 || W.blk.mxfp8 || W.blk.mxfp8_q8 || W.blk.bf16 || !o.moe_mmq) return false;
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
  return ops && !ops->rounds_only && ops->mmq;
}

bool moe_pass_mmq_takes(const ExpertMat& W, int rows, bool fuse_act, int I, const MoeScratch* sc, const Launch& L) {
  if (rows <= 0 || !sc || !sc->q8_a || !sc->tasks || !sc->pairs || !sc->down_buf) return false;
  if (!moe_pass_mmq_weights(W, opts(L)) || (fuse_act && W.N != 2 * I)) return false;
  return moe_prompt_mmq(L, L.pass_rows ? L.pass_rows : rows, true);
}

int moe_bank_gate_up(const float* x, int ldx, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                     const MoeAct& mact, bool fuse_act, float* out, int ld_out, const MoeScratch* sc,
                     const Launch& L, bool q8_ready, bf16* act_bf16, BankRange bank, uint8_t* act8,
                     const ExpertMat* W_up, const ExpertGroupTable* gt, const ExpertGroupTable* gt_up,
                     int grouped_in) {
  if (gt && (!gt->group_base || gt->group_experts <= 0))
    throw std::logic_error("moe_bank_gate_up: invalid ExpertGroupTable");
  if (gt_up && (!gt || !gt_up->group_base || gt_up->group_experts != gt->group_experts))
    throw std::logic_error("moe_bank_gate_up: gt_up requires matching gt ExpertGroupTable");
  if (!W.packed() && W.q && moe_nvfp4_rounds_kind(L, rows) == kNvfp4RoundsQ8) {
    ExpertMat up_view;
    if (W_up) up_view = nvfp4_q8_view(*W_up);
    return moe_bank_gate_up(x, ldx, nvfp4_q8_view(W), eidx, rows, top_k, I, K, mact, fuse_act, out, ld_out, sc, L,
                            q8_ready, act_bf16, bank, act8, W_up ? &up_view : nullptr, gt, gt_up, grouped_in);
  }
  check_bank(bank, W, rows, top_k, sc, L);
  const int first = bank.first;
  // A bank's ids are its slots, not the experts the biases are indexed by
  if (mact.bias && first >= 0) throw std::logic_error("moe_gate_up: gate|up biases on an expert bank");
  cudaStream_t st = L.st;
  const int N_work = fuse_act ? I : W.N;
  if (q8_ready && !moe_round_q8(W, rows, top_k, K, sc))
    throw std::runtime_error("moe_gate_up: pre-staged input requires a staged Q8 round");
  if (act_bf16 && !moe_round_q8(W, rows, top_k, K, sc) && !moe_mxfp4_bf16_act_staged(W, rows, L))
    throw std::runtime_error("moe_gate_up: BF16 output requires a staged Q8 round or a pass on MXFP4 bf16 experts");
  if (act_bf16 && (!fuse_act || ld_out != I))
    throw std::runtime_error("moe_gate_up: BF16 output requires contiguous fused activations");
  if (act8 && (!fuse_act || q8_ready || act_bf16 || !moe_mxfp4_act8_staged(W, rows, L, sc)))
    throw std::runtime_error("moe_gate_up: staged 8-bit output requires fused activations in a pass on MXFP4 experts");
  if (W_up && (!fuse_act || !W.packed() || !W_up->packed() || W.blk.dtype != W_up->blk.dtype || !W.blk.q8 ||
               !W_up->blk.q8 || W.N != I || W_up->N != I || W.n_experts != W_up->n_experts))
    throw std::runtime_error("moe_gate_up: separate W_up requires matching packed Q8 gate/up weights with N == I");
  // A prefill pass of more than FLYX_MAX_ROWS rows (the pass's, Launch::pass_rows, where a caller splits one); a round
  // of any width (Launch::round_rows: a wide lookup round's 17..64 rows too) takes a round's kernels and inputs, every
  // row a 1..16-row round's bits
  const int pass_rows = L.pass_rows ? L.pass_rows : rows;
  const bool pass = pass_rows > FLYX_MAX_ROWS && !L.round_rows;
  // MXFP4 experts with MXFP8 inputs (every pass, or prefill passes alone): sm_120a's block-scaled tensor cores
  if (W.packed() && (W.blk.mxfp8 || (W.blk.mxfp8_q8 && pass))) {
    if (W.blk.dtype != FLYX_DT_GGML_MXFP4 || !sc || !sc->tasks || !sc->pairs || !sc->q8_a || !sc->q8_d ||
        W.n_experts > sc->max_experts || top_k > sc->max_top_k)
      throw std::runtime_error("moe_gate_up: MXFP8 inputs on MXFP4 experts with the MoE scratch alone");
    const int chunk = std::max(1, sc->chunk_rows);
    // act8 a chunk at a time: each chunk's scales from a 4-byte word, as the down pass reads them
    if (act8 && rows > chunk && size_t(chunk) * size_t(top_k) * size_t(I / 32) % 4)
      throw std::runtime_error("moe_gate_up: MXFP8 inputs staged for the down GEMM in chunks whose scales start off "
                               "4-byte words");
    int grouped = 0;
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      if (sc->stage_elems < size_t(rc) * size_t(K))
        throw std::runtime_error("moe_gate_up: MXFP8 rows past the scratch");
      auto* xa = reinterpret_cast<uint8_t*>(sc->q8_a);
      auto* xs = reinterpret_cast<uint8_t*>(sc->q8_d);
      launch_dependent(k_moe_stage_mxfp8, dim3(rc), dim3(256), L, x + size_t(r0) * ldx, ldx, K, xa, xs);
      const int* ec = eidx + size_t(r0) * top_k;
      // a prefill pass the pass kernels (one sum an output in K's order, any tile), a round the K-split ones
      const int bm = pass ? moe_mxfp4_mxfp8_pass_rows(M, W.n_experts) : moe_mxfp4_bm(M, W.n_experts);
      group_tasks(ec, M, W.n_experts, bm, sc, st, first);
      grouped = rc == rows ? bm : 0;
      float* oc = act8 ? nullptr : out + size_t(r0) * top_k * ld_out;
      // act8: the down GEMM's inputs, e4m3 codes and ue8m0 exponents
      uint8_t* oq = act8 ? act8 + act8_values(r0, top_k, I) : nullptr;
      uint8_t* os = act8 ? act8 + act8_scales(rows, r0, top_k, I, 1) : nullptr;
      const int mt = max_work_tiles(M, W.n_experts, bm);
      if (pass)
        moe_mxfp4_mxfp8_pass(fuse_act, false, bm, xa, xs, W, N_work, I, K, *sc, mt, top_k, mact, oc, ld_out, L, oq,
                             os);
      else moe_mxfp4_mxfp8_mma(fuse_act, false, bm, xa, xs, W, N_work, I, K, *sc, mt, top_k, mact, oc, ld_out, L);
    }
    return grouped;
  }
  if (W.packed() && W.blk.bf16) {  // MXFP4 experts with bf16 inputs: the bf16 tensor cores (moe_mxfp4_bf16.cu)
    if (W.blk.dtype != FLYX_DT_GGML_MXFP4 || !sc || !sc->tasks || !sc->pairs || !sc->bf16_a ||
        W.n_experts > sc->max_experts || top_k > sc->max_top_k)
      throw std::runtime_error("moe_gate_up: bf16 inputs on MXFP4 experts with the MoE scratch alone");
    const int chunk = std::max(1, sc->chunk_rows);
    int grouped = 0;
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      if (sc->stage_elems < size_t(rc) * size_t(K)) throw std::runtime_error("moe_gate_up: bf16 rows past the scratch");
      // a prefill pass the pass kernels (one sum an output in K's order, any tile), its experts' classes a launch
      // each; a round the K-split ones
      const MoeTaskPlan plan = mxfp4_bf16_plan(pass, opts(L).tuning, M, W.n_experts, rc);
      moe_mxfp4_bf16_stage(x + size_t(r0) * ldx, ldx, K, rc, sc->bf16_a, L);
      group_tasks(eidx + size_t(r0) * top_k, M, W.n_experts, plan, sc, st, first);
      grouped = rc == rows ? moe_task_plan_code(plan) : 0;
      float* oc = act_bf16 ? nullptr : out + size_t(r0) * top_k * ld_out;
      bf16* oc16 = act_bf16 ? act_bf16 + size_t(r0) * top_k * ld_out : nullptr;  // the down GEMM's input in bf16
      for (int k = 0; k < plan.n; ++k) {
        const MoeScratch sk = class_view(*sc, plan, k);
        if (pass)
          moe_mxfp4_bf16_pass(fuse_act, false, plan.tok[k], sc->bf16_a, W, N_work, I, K, sk, plan.cap[k], top_k, mact,
                              oc, ld_out, L, oc16, gt);
        else
          moe_mxfp4_bf16_mma(fuse_act, false, plan.tok[k], sc->bf16_a, W, N_work, I, K, sk, plan.cap[k], top_k, mact,
                             oc, ld_out, L, gt);
      }
    }
    return grouped;
  }
  // MXFP4 experts with 8-bit inputs in a prefill pass of a scratch of mxfp4_passes: the pass kernels (one sum an output
  // in K's order, any tile)
  if (W.packed() && pass && W.blk.dtype == FLYX_DT_GGML_MXFP4 && W.blk.q8 && !q8_ready && !act_bf16 &&
      moe_mxfp4_q8_passes(L, sc)) {
    if (!sc || !sc->tasks || !sc->pairs || !sc->q8_a || !sc->q8_d || W.n_experts > sc->max_experts ||
        top_k > sc->max_top_k)
      throw std::runtime_error("moe_gate_up: 8-bit inputs on MXFP4 experts in a pass with the MoE scratch alone");
    const int chunk = std::max(1, sc->chunk_rows);
    int grouped = 0;
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      if (sc->q8_capacity() < size_t(rc) * size_t(K))
        throw std::runtime_error("moe_gate_up: 8-bit rows past the scratch");
      // the rows in 8 bits as the GGML experts' packed path stages them (BankRange::staged: once for a pass's banks)
      if (stage_inputs(bank.staged, MoeStaged::q8, rc, rows))
        moe_stage_q8(x + size_t(r0) * ldx, ldx, K, rc, *sc, false, st);
      const int bm = moe_mxfp4_q8_pass_rows(M, W.n_experts, !act8);
      group_tasks(eidx + size_t(r0) * top_k, M, W.n_experts, bm, sc, st, first, opts(L).moe_group_wide);
      grouped = rc == rows ? bm : 0;
      float* oc = act8 ? nullptr : out + size_t(r0) * top_k * ld_out;
      // act8: the down GEMM's inputs, int8 values and float32 scales
      int8_t* oq = act8 ? reinterpret_cast<int8_t*>(act8 + act8_values(r0, top_k, I)) : nullptr;
      float* os = act8 ? reinterpret_cast<float*>(act8 + act8_scales(rows, r0, top_k, I, sizeof(float))) : nullptr;
      moe_mxfp4_q8_pass(fuse_act, false, bm, sc->q8_a, sc->q8_d, W, N_work, I, K, *sc,
                        max_work_tiles(M, W.n_experts, bm), top_k, mact, oc, ld_out, L, oq, os, gt);
    }
    return grouped;
  }
  if (W.packed()) {
    blocks_init();
    const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
    if (!ops) throw std::runtime_error("moe_gate_up: unsupported GGML block dtype " + std::to_string(W.blk.dtype));
    const bool has_sc = sc && sc->tasks && sc->pairs && W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
    const bool mmq = ops->mmq && (!fuse_act || W.N == 2 * I || (W_up && W.N == I));
    const int chunk =
        moe_packed_chunk(has_sc ? sc : nullptr, L, rows, pass_rows, W.n_experts, top_k, size_t(K), W.blk.q8 && mmq);
    int grouped = 0;
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0);
      const float* xc = x + size_t(r0) * ldx;
      const int* ec = eidx + size_t(r0) * top_k;
      float* oc = act_bf16 ? nullptr : out + size_t(r0) * top_k * ld_out;
      const bool can_q8 = W.blk.q8 && sc && sc->q8_a && sc->q8_capacity() >= size_t(rc) * size_t(K);
      if (can_q8 && !q8_ready &&
          stage_inputs(bank.staged, ops->mins ? MoeStaged::q8_mins : MoeStaged::q8, rc, rows))
        stage_q8_dependent(xc, ldx, K, rc, *sc, ops->mins, L);
      const int M = rc * top_k;
      // The 64-row prompt MMQ kernel and dp4a both support separate W_up/gt_up fusion; launch_mma_q8 does not.
      int mma = (can_q8 && has_sc && !ops->rounds_only)
                    ? moe_mma_rows(L, pass_rows, rc, M, W.n_experts, mmq, *ops, K)
                    : 0;
      if (W_up && mma != kMoeMmqRows) mma = 0;
      const int dp4a = moe_dp4a_cfg(opts(L), W.blk.dtype, rc, fuse_act, false);
      int mt = 0;
      if ((rc > 1 || mma || (!can_q8 && first >= 0)) && has_sc) {
        const int bm = mma ? mma : 4;
        mt = max_work_tiles(M, W.n_experts, bm);
        if (rc != rows || !tiles_serve(grouped_in, bm, rc))
          group_tasks(ec, M, W.n_experts, bm, sc, st, first, opts(L).moe_group_wide);
        grouped = rc == rows ? bm : 0;
      }
      // moe_situ=exact's sequence applies to SwiGLU and SiTU alone (moe_act_base): the others have no exact form.
      ops->gu(xc, ldx, W, ec, rc, top_k, I, K, mact, fuse_act, oc, ld_out, sc, mt, mma, dp4a, L, act_bf16,
              moe_situ_exact(L, rows, W) && moe_act_base(mact), bank, W_up, gt, gt_up);
    }
    return grouped;
  }
  if (W.q) {
    if (K % 128 == 0)
      return launch_nvfp4_gu<128>(x, ldx, W, eidx, rows, top_k, I, K, mact, fuse_act, out, ld_out, sc, L, first,
                                  bank.staged);
    if (K % 64 == 0)
      return launch_nvfp4_gu<64>(x, ldx, W, eidx, rows, top_k, I, K, mact, fuse_act, out, ld_out, sc, L, first,
                                 bank.staged);
    throw std::runtime_error("moe_gate_up: NVFP4 requires K multiple of 64 (got " + std::to_string(K) + ")");
  }
  // A fused activation that is not SwiGLU or SiTU with no biases (moe.cuh moe_act_base: gpt-oss's clamped SwiGLU
  // and biases, Gemma 4's GELU): the bf16 kernels' instances of its own; the others read SiTU's betas
  const bool own = fuse_act && !moe_act_base(mact);
  const float beta = moe_situ_beta(mact), lbeta = moe_situ_linear_beta(mact);
  const int exact = moe_situ_exact(L, rows, W);
  const ExpertGroupTable table = gt ? *gt : ExpertGroupTable{};
  const bool tiled = (rows > 1 || first >= 0) && sc && sc->tasks && sc->pairs && W.n_experts <= sc->max_experts &&
                     top_k <= sc->max_top_k;
  if (!tiled) {
    const dim3 grid(ceil_div(N_work, kMoeWarps * kBf16RowCols), top_k, rows);
    if (own)
      k_moe_bf16_gu_decode<true, true><<<grid, 32 * kMoeWarps, 0, st>>>(x, ldx, W.w, W.rs, W.N, I, K, eidx, top_k,
                                                                        beta, lbeta, 0, out, ld_out, mact, table);
    else if (fuse_act)
      k_moe_bf16_gu_decode<true><<<grid, 32 * kMoeWarps, 0, st>>>(x, ldx, W.w, W.rs, W.N, I, K, eidx, top_k, beta,
                                                                  lbeta, exact, out, ld_out, mact, table);
    else
      k_moe_bf16_gu_decode<false><<<grid, 32 * kMoeWarps, 0, st>>>(x, ldx, W.w, W.rs, W.N, I, K, eidx, top_k, beta,
                                                                   lbeta, 0, out, ld_out, mact, table);
    return 0;
  }
  const int chunk = std::max(1, sc->chunk_rows);
  // A prefill pass (not a round: a wide round's rows keep a round's kernels and float32 inputs) on bf16 tensor cores,
  // as a dense bf16 weight's: the rows rounded once to bf16, gate | up from them (into the down buffer, free until
  // moe_down, where the activation is fused), then the activation (RTX PRO 6000, 26B-A4B's BF16 experts, a
  // 200K-token prompt: 129 -> 23 s in all).  Not a bank's call (first >= 0): its pairs are a part of the rows', and
  // the activation here takes every row's.
  if (pass && first < 0 && moe_bf16_pass_takes(K) && sc->bf16_a &&
      sc->stage_elems >= size_t(std::min(rows, chunk)) * size_t(K) && (!fuse_act || sc->down_buf)) {
    int grouped = 0;
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      const int* ec = eidx + size_t(r0) * top_k;
      float* oc = out + size_t(r0) * top_k * ld_out;
      float* raw = fuse_act ? sc->down_buf : oc;
      if (stage_inputs(bank.staged, MoeStaged::bf16, rc, rows))
        rows_to_bf16(x + size_t(r0) * ldx, ldx, rc, K, sc->bf16_a, st);
      group_tasks(ec, M, W.n_experts, kMoeBf16PassRows, sc, st, first, opts(L).moe_group_wide);
      grouped = rc == rows ? kMoeBf16PassRows : 0;
      moe_bf16_pass(false, sc->bf16_a, W, W.N, K, *sc, max_work_tiles(M, W.n_experts, kMoeBf16PassRows), top_k, raw,
                    fuse_act ? W.N : ld_out, L, gt);
      if (fuse_act) moe_act_rows(raw, W.N, I, mact, ec, oc, ld_out, M, st);
    }
    return grouped;
  }
  // k_moe_bf16_grouped's tasks of 8 rows within grid.y (moe_grid_rows), where the chunk is a whole pass: a pass of
  // kMaxPrefillRows whole up to a top_k of 30, a row's bits the same in any chunk
  const int chunk8 = std::min(chunk, moe_grid_rows(W.n_experts, top_k, 8));
  for (int r0 = 0; r0 < rows; r0 += chunk8) {
    const int rc = std::min(chunk8, rows - r0);
    const int M = rc * top_k;
    const int mt = max_work_tiles(M, W.n_experts, 8);
    group_tasks(eidx + size_t(r0) * top_k, M, W.n_experts, 8, sc, st, first, opts(L).moe_group_wide);
    const dim3 grid(ceil_div(N_work, kMoeWarps * kBf16GuCols), mt);
    const float* xc = x + size_t(r0) * ldx;
    float* oc = out + size_t(r0) * top_k * ld_out;
    if (own)
      k_moe_bf16_grouped<true, false, true><<<grid, 32 * kMoeWarps, 0, st>>>(
          xc, ldx, W.w, W.rs, W.N, I, K, sc->tasks, sc->n_tasks, sc->pairs, top_k, beta, lbeta, 0, oc, ld_out, mact,
          table);
    else if (fuse_act)
      k_moe_bf16_grouped<true, false><<<grid, 32 * kMoeWarps, 0, st>>>(
          xc, ldx, W.w, W.rs, W.N, I, K, sc->tasks, sc->n_tasks, sc->pairs, top_k, beta, lbeta, exact, oc, ld_out,
          mact, table);
    else
      k_moe_bf16_grouped<false, false><<<grid, 32 * kMoeWarps, 0, st>>>(
          xc, ldx, W.w, W.rs, W.N, I, K, sc->tasks, sc->n_tasks, sc->pairs, top_k, beta, lbeta, 0, oc, ld_out, mact,
          table);
  }
  return rows <= chunk8 ? 8 : 0;
}

namespace {
// moe_bank_down; then: the next block's norm, true where the weighted sum applied it (a pass's MXFP4 kernels)
bool moe_down_rows(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows,
                   int top_k, int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc,
                   const Launch& L, const bf16* act_bf16, int grouped, BankDispatch dispatch, const float* bias,
                   const uint8_t* act8, const NextNorm& then, bool q8_ready, const ExpertGroupTable* gt = nullptr) {
  if (gt && (!gt->group_base || gt->group_experts <= 0))
    throw std::logic_error("moe_down_rows: invalid ExpertGroupTable");
  // An NVFP4 expert file's q8 rounds (q8exact) on the planes' 8-bit view: moe_down's calls as a bank's
  if (!W.packed() && W.q && !act_bf16 && moe_nvfp4_rounds_kind(L, rows) == kNvfp4RoundsQ8)
    return moe_down_rows(act, ld_act, nvfp4_q8_view(W), eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L,
                         nullptr, grouped, dispatch, bias, act8, then, q8_ready, gt);
  check_bank(dispatch.range, W, rows, top_k, sc, L);
  const int first = dispatch.range.first;
  if ((dispatch.defer_reduce || first >= 0) && (!sc || !sc->down_buf))
    throw std::runtime_error("MoE bank needs reduction slots");
  // A bank's ids are its slots, not the experts the biases are indexed by, and a deferred sum adds no bias
  if (bias && (dispatch.defer_reduce || first >= 0))
    throw std::logic_error("moe_down: down biases on an expert bank");
  cudaStream_t st = L.st;
  // a pass's weighted sum of a chunk of rc rows from r0, with the next block's norm where it is asked for: rows up to
  // moe_weighted_sum_norm's widest (k_rmsnorm's register cache, kNormCache * 512 = 8192), any top_k
  const bool sum_norm = then.w && !dispatch.defer_reduce && rows > FLYX_MAX_ROWS && H % 32 == 0 &&
                        H <= kNormCache * 512 && ld_out % 4 == 0 && reinterpret_cast<uintptr_t>(out) % 16 == 0 &&
                        reinterpret_cast<uintptr_t>(bias) % 16 == 0;
  auto weighted_sum = [&](int r0, int rc, const int* ec) {
    if (sum_norm)
      moe_weighted_sum_norm(sc->down_buf, ew + size_t(r0) * top_k, top_k, H, out + size_t(r0) * ld_out, ld_out,
                            accumulate, ec, bias, then, rc, r0, rows, L);
    else
      weighted_sum_kernel(bias)<<<dim3(ceil_div(H, 256), rc), 256, 0, st>>>(sc->down_buf, ew + size_t(r0) * top_k,
                                                                            top_k, H, out + size_t(r0) * ld_out,
                                                                            ld_out, int(accumulate), ec, bias);
  };
  if (act_bf16 && !moe_round_bf16_down(W, rows, top_k, K, sc, L) && !moe_mxfp4_bf16_act_staged(W, rows, L))
    throw std::runtime_error("moe_down: pre-staged BF16 input requires an NVFP4 round or a pass on MXFP4 bf16 experts");
  if (act8 && !moe_mxfp4_act8_staged(W, rows, L, sc))
    throw std::runtime_error("moe_down: pre-staged 8-bit input requires a pass on MXFP4 experts");
  const int pass_rows = L.pass_rows ? L.pass_rows : rows;
  const bool pass = pass_rows > FLYX_MAX_ROWS && !L.round_rows;  // as moe_gate_up
  if (W.packed() && (W.blk.mxfp8 || (W.blk.mxfp8_q8 && pass))) {  // MXFP8 inputs (moe_gate_up)
    const bool has_down = sc && sc->down_buf && sc->tasks && sc->pairs && sc->q8_a && sc->q8_d &&
                          W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
    if (W.blk.dtype != FLYX_DT_GGML_MXFP4 || !has_down)
      throw std::runtime_error("moe_down: MXFP8 inputs on MXFP4 experts with the MoE scratch alone");
    const int chunk = std::max(1, sc->chunk_rows);
    // act8 a chunk at a time: each chunk's scales from a 4-byte word, as the pass kernel reads them
    if (act8 && rows > chunk && size_t(chunk) * size_t(top_k) * size_t(K / 32) % 4)
      throw std::runtime_error("moe_down: MXFP8 inputs staged by the gate|up GEMM in chunks whose scales start off "
                               "4-byte words");
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      if (sc->stage_elems < size_t(M) * size_t(K)) throw std::runtime_error("moe_down: MXFP8 rows past the scratch");
      const int* ec = eidx + size_t(r0) * top_k;
      // the rows in MXFP8: as moe_gate_up staged them (act8), else staged here
      auto* sq = reinterpret_cast<uint8_t*>(sc->q8_a);
      auto* ss = reinterpret_cast<uint8_t*>(sc->q8_d);
      const uint8_t* xa = act8 ? act8 + act8_values(r0, top_k, K) : sq;
      const uint8_t* xs = act8 ? act8 + act8_scales(rows, r0, top_k, K, 1) : ss;
      if (!act8)
        launch_dependent(k_moe_stage_mxfp8, dim3(M), dim3(256), L, act + size_t(r0) * top_k * ld_act, ld_act, K, sq,
                         ss);
      const int bm = pass ? moe_mxfp4_mxfp8_pass_rows(M, W.n_experts) : moe_mxfp4_bm(M, W.n_experts);
      if (rc != rows || !tiles_serve(grouped, bm, rc)) group_tasks(ec, M, W.n_experts, bm, sc, st, first);
      const int mt = max_work_tiles(M, W.n_experts, bm);
      if (pass) moe_mxfp4_mxfp8_pass(false, true, bm, xa, xs, W, H, H, K, *sc, mt, top_k, MoeAct{}, sc->down_buf, H, L);
      else moe_mxfp4_mxfp8_mma(false, true, bm, xa, xs, W, H, H, K, *sc, mt, top_k, MoeAct{}, sc->down_buf, H, L);
      if (!dispatch.defer_reduce)
        weighted_sum(r0, rc, ec);
    }
    return sum_norm;
  }
  if (W.packed() && W.blk.bf16) {  // MXFP4 experts with bf16 inputs (moe_gate_up)
    const bool has_down = sc && sc->down_buf && sc->tasks && sc->pairs && sc->bf16_a &&
                          W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
    if (W.blk.dtype != FLYX_DT_GGML_MXFP4 || !has_down)
      throw std::runtime_error("moe_down: bf16 inputs on MXFP4 experts with the MoE scratch alone");
    const int chunk = std::max(1, sc->chunk_rows);
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      if (sc->stage_elems < size_t(M) * size_t(K)) throw std::runtime_error("moe_down: bf16 rows past the scratch");
      const int* ec = eidx + size_t(r0) * top_k;
      const MoeTaskPlan plan = mxfp4_bf16_plan(pass, opts(L).tuning, M, W.n_experts, rc);
      // the rows in bf16: as moe_gate_up wrote them (act_bf16), else staged here
      const bf16* xa = act_bf16 ? act_bf16 + size_t(r0) * top_k * K : sc->bf16_a;
      if (!act_bf16) moe_mxfp4_bf16_stage(act + size_t(r0) * top_k * ld_act, ld_act, K, M, sc->bf16_a, L);
      if (rc != rows || !tiles_serve(grouped, moe_task_plan_code(plan), rc))
        group_tasks(ec, M, W.n_experts, plan, sc, st, first);
      for (int k = 0; k < plan.n; ++k) {
        const MoeScratch sk = class_view(*sc, plan, k);
        if (pass)
          moe_mxfp4_bf16_pass(false, true, plan.tok[k], xa, W, H, H, K, sk, plan.cap[k], top_k, MoeAct{},
                              sc->down_buf, H, L, nullptr, gt);
        else
          moe_mxfp4_bf16_mma(false, true, plan.tok[k], xa, W, H, H, K, sk, plan.cap[k], top_k, MoeAct{}, sc->down_buf,
                             H, L, gt);
      }
      if (!dispatch.defer_reduce)
        weighted_sum(r0, rc, ec);
    }
    return sum_norm;
  }
  if (W.packed() && pass && W.blk.dtype == FLYX_DT_GGML_MXFP4 && W.blk.q8 && !act_bf16 &&
      moe_mxfp4_q8_passes(L, sc)) {  // as moe_gate_up
    const bool has_down = sc && sc->down_buf && sc->tasks && sc->pairs && sc->q8_a && sc->q8_d &&
                          W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
    if (!has_down)
      throw std::runtime_error("moe_down: 8-bit inputs on MXFP4 experts in a pass with the MoE scratch alone");
    if (sc->down16) throw std::logic_error("moe_pairs_f16: MXFP4 experts' pass kernels write float32 pairs");
    const int chunk = std::max(1, sc->chunk_rows);
    if (q8_ready && rows > chunk) throw std::runtime_error("moe_down: q8_ready requires a single staged Q8 chunk");
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      if (!act8 && sc->q8_capacity() < size_t(M) * size_t(K))
        throw std::runtime_error("moe_down: 8-bit rows past the scratch");
      const int* ec = eidx + size_t(r0) * top_k;
      // the rows in 8 bits: as moe_gate_up (act8) or swiglu_moe_q8 (q8_ready) staged them, else staged here
      // (BankRange::staged: once for a pass's banks)
      const int8_t* xa = act8 ? reinterpret_cast<const int8_t*>(act8 + act8_values(r0, top_k, K)) : sc->q8_a;
      const float* xs =
          act8 ? reinterpret_cast<const float*>(act8 + act8_scales(rows, r0, top_k, K, sizeof(float))) : sc->q8_d;
      if (!act8 && !q8_ready && stage_inputs(dispatch.range.staged, MoeStaged::q8, rc, rows))
        moe_stage_q8(act + size_t(r0) * top_k * ld_act, ld_act, K, M, *sc, false, st);
      const int bm = moe_mxfp4_q8_pass_rows(M, W.n_experts, false);
      if (rc != rows || !tiles_serve(grouped, bm, rc))
        group_tasks(ec, M, W.n_experts, bm, sc, st, first, opts(L).moe_group_wide);
      // A deferred reduction (a bank of a staged pass) reads every pair of the call's rows from down_buf: this chunk's
      // at their own place.
      float* pairs = sc->down_buf + (dispatch.defer_reduce ? size_t(r0) * top_k * H : 0);
      moe_mxfp4_q8_pass(false, true, bm, xa, xs, W, H, H, K, *sc, max_work_tiles(M, W.n_experts, bm), top_k,
                        MoeAct{}, pairs, H, L, nullptr, nullptr, gt);
      if (dispatch.defer_reduce) continue;
      if (sum_norm)
        weighted_sum(r0, rc, ec);
      else
        launch_weighted_sum(sc->down_buf, ew + size_t(r0) * top_k, rc, top_k, H, out + size_t(r0) * ld_out, ld_out,
                            accumulate, L, packed_pdl(L), nullptr, ec, bias);
    }
    return sum_norm;
  }
  if (W.packed()) {
    blocks_init();
    const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
    if (!ops) throw std::runtime_error("moe_down: unsupported GGML block dtype " + std::to_string(W.blk.dtype));
    const bool has_sc =
        sc && sc->tasks && sc->pairs && sc->down_buf && W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
    const int chunk = moe_packed_chunk(has_sc ? sc : nullptr, L, rows, pass_rows, W.n_experts, top_k, size_t(top_k) * K,
                                       W.blk.q8 && ops->mmq);
    if (q8_ready && (rows > chunk || !W.blk.q8 || !sc || !sc->q8_a || !sc->q8_d || !sc->down_buf ||
                     (ops->mins && (!sc->q8_s || K % 32 != 0)) ||
                     sc->q8_capacity() < size_t(rows) * size_t(top_k) * size_t(K)))
      throw std::runtime_error("moe_down: q8_ready requires a single staged Q8 chunk");
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0);
      const float* ac = act + size_t(r0) * top_k * ld_act;
      const int* ec = eidx + size_t(r0) * top_k;
      const float* ewc = ew + size_t(r0) * top_k;
      float* oc = out + size_t(r0) * ld_out;
      const int M = rc * top_k;
      const bool can_q8 = W.blk.q8 && sc && sc->q8_a && sc->down_buf && sc->q8_capacity() >= size_t(M) * size_t(K);
      const bool staged_q8 =
          can_q8 && !q8_ready &&
          stage_inputs(dispatch.range.staged, ops->mins ? MoeStaged::q8_mins : MoeStaged::q8, rc, rows);
      if (staged_q8) stage_q8_dependent(ac, ld_act, K, M, *sc, ops->mins, L);
      const int mma =
          can_q8 && has_sc && !ops->rounds_only
              ? moe_mma_rows(L, pass_rows, rc, M, W.n_experts, ops->mmq, *ops, K)
              : 0;
      const int dp4a = moe_dp4a_cfg(opts(L), W.blk.dtype, rc, false, true, K);
      int mt = 0;
      bool ran_group = false;
      if ((rc > 1 || mma || (!can_q8 && first >= 0)) && has_sc) {
        const int bm = mma ? mma : 4;
        mt = max_work_tiles(M, W.n_experts, bm);
        if (rc != rows || !tiles_serve(grouped, bm, rc)) {
          group_tasks(ec, M, W.n_experts, bm, sc, st, first, opts(L).moe_group_wide);
          ran_group = true;
        }
      }
      // A deferred reduction reads every pair of the call's rows from down_buf: this chunk's at their own place.
      MoeScratch chunk_sc;
      const MoeScratch* csc = sc;
      if (dispatch.defer_reduce && r0) {
        chunk_sc = *sc;
        chunk_sc.down_buf += size_t(r0) * top_k * H;
        if (chunk_sc.down16) chunk_sc.down16 += size_t(r0) * top_k * H;
        csc = &chunk_sc;
      }
      // (A bank of copies, range.first > 0: its weights may be what the launch right before wrote, a gather's or a
      // stage's, so none of them are read ahead of the wait.)
      const bool pdl_preload = !ran_group && (q8_ready || staged_q8) && dispatch.range.first <= 0;
      const bool wrote_buf = ops->down(ac, ld_act, W, ec, ewc, rc, top_k, H, K, oc, ld_out, accumulate, csc, mt, mma,
                                       dp4a, L, dispatch.range, bias, gt, pdl_preload);
      if (wrote_buf && !dispatch.defer_reduce)
        launch_weighted_sum(sc->down_buf, ewc, rc, top_k, H, oc, ld_out, accumulate, L, packed_pdl(L), sc->down16,
                            ec, bias);
    }
    return false;
  }
  if (W.q) {
    if (K % 128 == 0)
      launch_nvfp4_down<128>(act, ld_act, W, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, act_bf16,
                             grouped, first, dispatch.defer_reduce, dispatch.range.staged, bias);
    else if (K % 64 == 0)
      launch_nvfp4_down<64>(act, ld_act, W, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, act_bf16,
                            grouped, first, dispatch.defer_reduce, dispatch.range.staged, bias);
    else
      throw std::runtime_error("moe_down: NVFP4 requires K multiple of 64 (got " + std::to_string(K) + ")");
    return false;
  }
  if (sc && sc->down16) throw std::logic_error("moe_pairs_f16: bf16 experts write float32 pairs");
  const bool tiled = (rows > 1 || first >= 0) && sc && sc->tasks && sc->pairs && sc->down_buf &&
                     W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
  const ExpertGroupTable table = gt ? *gt : ExpertGroupTable{};
  if (!tiled) {
    const dim3 grid(ceil_div(H, kMoeWarps * kBf16RowCols), rows);
    if (bias)
      k_moe_bf16_down_decode<true><<<grid, 32 * kMoeWarps, 0, st>>>(act, ld_act, W.w, W.rs, H, K, eidx, ew, top_k, out,
                                                                   ld_out, int(accumulate), bias, table);
    else
      k_moe_bf16_down_decode<false><<<grid, 32 * kMoeWarps, 0, st>>>(act, ld_act, W.w, W.rs, H, K, eidx, ew, top_k, out,
                                                                    ld_out, int(accumulate), bias, table);
    return false;
  }
  const int chunk = std::max(1, sc->chunk_rows);
  // as moe_gate_up's pass: not a bank's call, whose reduction may be deferred to the last bank's
  if (pass && first < 0 && !dispatch.defer_reduce && moe_bf16_pass_takes(K) && sc->bf16_a &&
      sc->stage_elems >= size_t(std::min(rows, chunk)) * size_t(top_k) * size_t(K)) {
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      const int* ec = eidx + size_t(r0) * top_k;
      if (stage_inputs(dispatch.range.staged, MoeStaged::bf16, rc, rows))
        rows_to_bf16(act + size_t(r0) * top_k * ld_act, ld_act, M, K, sc->bf16_a, st);
      if (rc != rows || !tiles_serve(grouped, kMoeBf16PassRows, rc))
        group_tasks(ec, M, W.n_experts, kMoeBf16PassRows, sc, st, first, opts(L).moe_group_wide);
      moe_bf16_pass(true, sc->bf16_a, W, H, K, *sc, max_work_tiles(M, W.n_experts, kMoeBf16PassRows), top_k,
                    sc->down_buf, H, L, gt);
      launch_weighted_sum(sc->down_buf, ew + size_t(r0) * top_k, rc, top_k, H, out + size_t(r0) * ld_out, ld_out,
                          accumulate, L, true, nullptr, ec, bias);
    }
    return false;
  }
  const int chunk8 = std::min(chunk, moe_grid_rows(W.n_experts, top_k, 8));  // as moe_gate_up's grouped loop
  for (int r0 = 0; r0 < rows; r0 += chunk8) {
    const int rc = std::min(chunk8, rows - r0);
    const int M = rc * top_k;
    const int mt = max_work_tiles(M, W.n_experts, 8);
    if (rc != rows || !tiles_serve(grouped, 8, rc))
      group_tasks(eidx + size_t(r0) * top_k, M, W.n_experts, 8, sc, st, first, opts(L).moe_group_wide);
    const dim3 grid(ceil_div(H, kMoeWarps * kBf16DownCols), mt);
    k_moe_bf16_grouped<false, true><<<grid, 32 * kMoeWarps, 0, st>>>(
        act + size_t(r0) * top_k * ld_act, ld_act, W.w, W.rs, H, H, K, sc->tasks, sc->n_tasks, sc->pairs, top_k, 0.f,
        0.f, 0, dispatch.defer_reduce ? sc->down_buf + size_t(r0) * top_k * H : sc->down_buf, H, MoeAct{}, table);
    if (!dispatch.defer_reduce)
      launch_weighted_sum(sc->down_buf, ew + size_t(r0) * top_k, rc, top_k, H, out + size_t(r0) * ld_out, ld_out,
                          accumulate, L, true, nullptr, eidx + size_t(r0) * top_k, bias);
  }
  return false;
}
}  // namespace

bool moe_grouped_dp4a_takes(const ExpertMat& W_meta, int rows, int top_k, int K, const MoeScratch* sc,
                            const Launch& L) {
  if (rows <= 0 || rows > FLYX_MAX_ROWS) return false;
  if (!W_meta.packed() && W_meta.q) {
    if (moe_nvfp4_rounds_kind(L, rows) != kNvfp4RoundsQ8) return false;
    return moe_round_q8(nvfp4_q8_view(W_meta), rows, top_k, K, sc);
  }
  if (!W_meta.packed() || !W_meta.blk.q8) return false;
  if (W_meta.blk.mxfp8 || W_meta.blk.bf16) return false;
  return moe_round_q8(W_meta, rows, top_k, K, sc);
}

int moe_bank_gate_up_grouped(const float* x, int ldx, const ExpertMat& W_meta, const ExpertGroupTable& gt,
                             const int* eidx, int rows, int top_k, int I, int K, const MoeAct& mact, bool fuse_act,
                             float* out, int ld_out, const MoeScratch* sc, const Launch& L, bool q8_ready,
                             bf16* act_bf16, BankRange bank, int grouped_in) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_bank_gate_up_grouped: missing ExpertGroupTable");
  if (W_meta.N != 2 * I && (fuse_act || W_meta.N != I))
    throw std::logic_error("moe_bank_gate_up_grouped: requires packed gate|up (N == 2*I), or unfused a gateless up");
  if (bank.first > 0) throw std::logic_error("moe_bank_gate_up_grouped: bank.first must be <= 0");
  // gate|up biases by the layer's experts: the ids of a bank of all of them (a gather's copies are slots)
  if (mact.bias && bank.first >= 0)
    throw std::logic_error("moe_bank_gate_up_grouped: gate|up biases on an expert bank");
  const ExpertMat W = (!W_meta.packed() && W_meta.q) ? nvfp4_q8_view(W_meta) : W_meta;
  check_bank(bank, W, rows, top_k, sc, L);
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
  if (!ops) throw std::runtime_error("moe_bank_gate_up_grouped: unsupported block dtype");
  if (!q8_ready && stage_inputs(bank.staged, ops->mins ? MoeStaged::q8_mins : MoeStaged::q8, rows, rows))
    stage_q8_dependent(x, ldx, K, rows, *sc, ops->mins, L);
  const int M = rows * top_k;
  const int dp4a = moe_dp4a_cfg(opts(L), W.blk.dtype, rows, fuse_act, false);
  int mt = 0, grouped = 0;
  if (rows > 1) {
    const int bm = 4;
    mt = max_work_tiles(M, W.n_experts, bm);
    if (grouped_in != bm || bank.first >= 0)
      group_tasks(eidx, M, W.n_experts, bm, sc, L.st, bank.first, opts(L).moe_group_wide, &L);
    grouped = bm;
  }
  ops->gu(x, ldx, W, eidx, rows, top_k, I, K, mact, fuse_act, act_bf16 ? nullptr : out, ld_out, sc, mt, 0, dp4a, L,
          act_bf16, moe_situ_exact(L, rows, W) && moe_act_base(mact), bank, nullptr, &gt, nullptr);
  return grouped;
}

bool moe_dp4a_q8out_takes(const ExpertMat& W_meta, int rows, int top_k, int I, int K, const MoeScratch* sc,
                          const Launch& L, const ExpertMat* W_up, int act) {
  if (rows <= 0 || rows > FLYX_MAX_ROWS || I <= 0 || (I % 32) != 0) return false;
  if (opts(L).moe_dp4a >= 0) return false;
  const bool gateless = act == FLYX_MOE_RELU2;
  const ExpertMat W = (!W_meta.packed() && W_meta.q) ? nvfp4_q8_view(W_meta) : W_meta;
  if (!W_meta.packed() && W_meta.q && moe_nvfp4_rounds_kind(L, rows) != kNvfp4RoundsQ8) return false;
  if (!W.packed() || !W.blk.q8 || W.blk.mxfp8 || W.blk.bf16) return false;
  if (!moe_round_q8(W, rows, top_k, K, sc)) return false;
  if (gateless) {
    if (W_up || W.N != I) return false;
  } else if (W_up) {
    const ExpertMat Wu = (!W_up->packed() && W_up->q) ? nvfp4_q8_view(*W_up) : *W_up;
    if (!W_up->packed() && W_up->q && moe_nvfp4_rounds_kind(L, rows) != kNvfp4RoundsQ8) return false;
    if (!Wu.packed() || !Wu.blk.q8 || Wu.blk.dtype != W.blk.dtype || W.N != I || Wu.N != I ||
        Wu.n_experts != W.n_experts || !moe_round_q8(Wu, rows, top_k, K, sc))
      return false;
  } else if (W.N != 2 * I) {
    return false;
  }
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
  return ops && ops->gu_q8out != nullptr;
}

int moe_bank_gate_up_q8out(const float* x, int ldx, const ExpertMat& W_meta, const int* eidx, int rows, int top_k,
                           int I, int K, const MoeAct& mact, MoeQ8Out q8_out, const MoeScratch* sc, const Launch& L,
                           bool q8_ready, BankRange bank, const ExpertMat* W_up, const ExpertGroupTable* gt,
                           const ExpertGroupTable* gt_up, int grouped_in) {
  if (gt && (!gt->group_base || gt->group_experts <= 0))
    throw std::logic_error("moe_bank_gate_up_q8out: invalid ExpertGroupTable");
  if (gt_up && (!gt || !gt_up->group_base || gt_up->group_experts != gt->group_experts))
    throw std::logic_error("moe_bank_gate_up_q8out: gt_up requires matching gt ExpertGroupTable");
  if (rows <= 0 || rows > FLYX_MAX_ROWS || I <= 0 || (I % 32) != 0 || !q8_out.q8_a || !q8_out.q8_d)
    throw std::logic_error("moe_bank_gate_up_q8out: invalid shape or Q8 output buffer");
  const bool gateless = mact.kind == FLYX_MOE_RELU2;
  if (!moe_act_base(mact) && !gateless)
    throw std::logic_error("moe_bank_gate_up_q8out: requires SwiGLU, SiTU, or RELU2 without biases");
  if (mact.bias)
    throw std::logic_error("moe_bank_gate_up_q8out: biases unsupported");
  if (gateless ? (W_up != nullptr || W_meta.N != I)
               : (W_up ? (W_meta.N != I || W_up->N != I) : W_meta.N != 2 * I))
    throw std::logic_error("moe_bank_gate_up_q8out: weight columns do not match activation");
  const ExpertMat W = (!W_meta.packed() && W_meta.q) ? nvfp4_q8_view(W_meta) : W_meta;
  ExpertMat Wu_view;
  const ExpertMat* Wu = nullptr;
  if (W_up) {
    Wu_view = (!W_up->packed() && W_up->q) ? nvfp4_q8_view(*W_up) : *W_up;
    Wu = &Wu_view;
  }
  check_bank(bank, W, rows, top_k, sc, L);
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
  if (!ops || !ops->gu_q8out) throw std::runtime_error("moe_bank_gate_up_q8out: unsupported block dtype");
  if (!q8_ready && stage_inputs(bank.staged, ops->mins ? MoeStaged::q8_mins : MoeStaged::q8, rows, rows))
    stage_q8_dependent(x, ldx, K, rows, *sc, ops->mins, L);
  const int M = rows * top_k;
  int mt = 0, grouped = 0;
  if (rows > 1) {
    const int bm = 4;
    mt = max_work_tiles(M, W.n_experts, bm);
    if (grouped_in != bm || bank.first >= 0)
      group_tasks(eidx, M, W.n_experts, bm, sc, L.st, bank.first, opts(L).moe_group_wide, &L);
    grouped = bm;
  }
  ops->gu_q8out(x, ldx, W, eidx, rows, top_k, I, K, mact, q8_out, sc, mt, L,
                moe_situ_exact(L, rows, W) && moe_act_base(mact), bank, Wu, gt, gt_up);
  return grouped;
}

bool moe_mmq_fast_q8out_takes(const ExpertMat& W_meta, int rows, int top_k, int I, int K, const MoeScratch* sc,
                              const Launch& L, int act) {
  if (act != FLYX_MOE_RELU2 || rows <= 0 || I <= 0 || (I % 32) != 0 || K <= 0 || (K % 64) != 0) return false;
  if (!opts(L).moe_q8_fast || !W_meta.packed() || !W_meta.blk.q8 || W_meta.N != I) return false;
  if (W_meta.blk.mxfp8 || W_meta.blk.mxfp8_q8 || W_meta.blk.bf16) return false;
  const int pass_rows = L.pass_rows ? L.pass_rows : rows;
  if (!moe_prompt_mmq(L, pass_rows, true)) return false;
  if (!sc || !sc->q8_a || !sc->q8_d || !sc->tasks || !sc->n_tasks || !sc->pairs ||
      W_meta.n_experts > sc->max_experts || top_k > sc->max_top_k)
    return false;
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(W_meta.blk.dtype);
  if (!ops || !ops->mmq || !ops->gu_mmq_q8out) return false;
  const int chunk = moe_packed_chunk(sc, L, rows, pass_rows, W_meta.n_experts, top_k, size_t(K), true);
  return rows <= chunk && sc->q8_capacity() >= size_t(rows) * size_t(K);
}

int moe_bank_gate_up_mmq_q8out(const float* x, int ldx, const ExpertMat& W_meta, const int* eidx, int rows, int top_k,
                               int I, int K, MoeQ8Out q8_out, const MoeScratch* sc, const Launch& L,
                               const ExpertGroupTable* gt, int grouped_in, float relu2_limit) {
  if (gt && (!gt->group_base || gt->group_experts <= 0))
    throw std::logic_error("moe_bank_gate_up_mmq_q8out: invalid ExpertGroupTable");
  if (!q8_out.q8_a || !q8_out.q8_d || !moe_mmq_fast_q8out_takes(W_meta, rows, top_k, I, K, sc, L, FLYX_MOE_RELU2))
    throw std::logic_error("moe_bank_gate_up_mmq_q8out: unsupported shape, dtype, or scratch");
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(W_meta.blk.dtype);
  stage_q8_dependent(x, ldx, K, rows, *sc, ops->mins, L);
  const int M = rows * top_k;
  const int bm = kMoeMmqRows;
  const int mt = max_work_tiles(M, W_meta.n_experts, bm);
  if (!tiles_serve(grouped_in, bm, rows))
    group_tasks(eidx, M, W_meta.n_experts, bm, sc, L.st, -1, opts(L).moe_group_wide, &L);
  ops->gu_mmq_q8out(W_meta, I, K, top_k, q8_out, sc, mt, L, gt, relu2_limit);
  return bm;
}

void moe_bank_down_grouped(const float* act, int ld_act, const ExpertMat& W_meta, const ExpertGroupTable& gt,
                           const int* eidx, const float* ew, int rows, int top_k, int H, int K, float* out, int ld_out,
                           bool accumulate, const MoeScratch* sc, const Launch& L, const bf16* act_bf16, int grouped,
                           BankDispatch dispatch, bool q8_ready, const float* bias) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_bank_down_grouped: missing ExpertGroupTable");
  if (bias && (dispatch.range.first >= 0 || dispatch.defer_reduce))
    throw std::logic_error("moe_bank_down_grouped: down biases on an expert bank or a deferred reduction");
  if (dispatch.range.first > 0) throw std::logic_error("moe_bank_down_grouped: bank.first must be <= 0");
  if (act_bf16) throw std::logic_error("moe_bank_down_grouped: bf16 activations unsupported on dp4a path");
  const ExpertMat W = (!W_meta.packed() && W_meta.q) ? nvfp4_q8_view(W_meta) : W_meta;
  check_bank(dispatch.range, W, rows, top_k, sc, L);
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
  if (!ops) throw std::runtime_error("moe_bank_down_grouped: unsupported block dtype");
  const int M = rows * top_k;
  const bool staged_q8 =
      !q8_ready && stage_inputs(dispatch.range.staged, ops->mins ? MoeStaged::q8_mins : MoeStaged::q8, rows, rows);
  if (staged_q8) stage_q8_dependent(act, ld_act, K, M, *sc, ops->mins, L);
  const int dp4a = moe_dp4a_cfg(opts(L), W.blk.dtype, rows, false, true, K);
  int mt = 0;
  bool ran_group = false;
  if (rows > 1) {
    const int bm = 4;
    mt = max_work_tiles(M, W.n_experts, bm);
    if (!tiles_serve(grouped, bm, rows)) {
      group_tasks(eidx, M, W.n_experts, bm, sc, L.st, dispatch.range.first, opts(L).moe_group_wide, &L);
      ran_group = true;
    }
  }
  const bool pdl_preload = !ran_group && (q8_ready || staged_q8);
  const bool wrote_buf =
      ops->down(act, ld_act, W, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, mt, 0, dp4a, L,
                dispatch.range, bias, &gt, pdl_preload);
  if (wrote_buf && !dispatch.defer_reduce)
    launch_weighted_sum(sc->down_buf, ew, rows, top_k, H, out, ld_out, accumulate, L, packed_pdl(L), nullptr, eidx,
                        bias);
}

bool moe_grouped_nvfp4_takes(const ExpertMat& W_meta, int rows, int top_k, int K, const MoeScratch* sc,
                             const Launch& L) {
  if (rows <= 0 || W_meta.packed() || !W_meta.q || (K % 64 != 0)) return false;
  if (moe_nvfp4_vec(L, rows) || moe_nvfp4_rounds_kind(L, rows) == kNvfp4RoundsQ8) return false;
  if (!sc || !sc->tasks || !sc->n_tasks || !sc->pairs || !sc->down_buf || W_meta.n_experts > sc->max_experts ||
      top_k > sc->max_top_k)
    return false;
  return true;
}

int moe_bank_gate_up_grouped_nvfp4(const float* x, int ldx, const ExpertMat& W_meta, const ExpertGroupTable& gt,
                                   const int* eidx, int rows, int top_k, int I, int K, const MoeAct& mact,
                                   bool fuse_act, float* out, int ld_out, const MoeScratch* sc, const Launch& L,
                                   const ExpertGroupTable* gt_up, MoeStaged* staged, int grouped_in, int terms) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_bank_gate_up_grouped_nvfp4: missing ExpertGroupTable");
  if (gt_up && (!gt_up->group_base || gt_up->group_experts != gt.group_experts))
    throw std::logic_error("moe_bank_gate_up_grouped_nvfp4: gt_up requires matching gt ExpertGroupTable");
  if (terms != 1 && terms != 2)
    throw std::logic_error("moe_bank_gate_up_grouped_nvfp4: terms must be 1 or 2");
  if (fuse_act) {
    if (W_meta.N != 2 * I && !(gt_up && W_meta.N == I))
      throw std::logic_error("moe_bank_gate_up_grouped_nvfp4: fused requires packed gate|up (N == 2*I) or separate gt_up (N == I)");
  } else if (W_meta.N != 2 * I && W_meta.N != I) {
    throw std::logic_error("moe_bank_gate_up_grouped_nvfp4: unfused requires N == 2*I or N == I");
  }
  const ExpertGroupTable gt_up_val = gt_up ? *gt_up : ExpertGroupTable{};
  if (K % 128 == 0)
    return launch_nvfp4_gu<128>(x, ldx, W_meta, eidx, rows, top_k, I, K, mact, fuse_act, out, ld_out, sc, L, -1,
                                staged, gt, gt_up_val, grouped_in, terms);
  if (K % 64 == 0)
    return launch_nvfp4_gu<64>(x, ldx, W_meta, eidx, rows, top_k, I, K, mact, fuse_act, out, ld_out, sc, L, -1,
                               staged, gt, gt_up_val, grouped_in, terms);
  throw std::runtime_error("moe_bank_gate_up_grouped_nvfp4: K must be multiple of 64");
}

void moe_bank_down_grouped_nvfp4(const float* act, int ld_act, const ExpertMat& W_meta, const ExpertGroupTable& gt,
                                 const int* eidx, const float* ew, int rows, int top_k, int H, int K, float* out,
                                 int ld_out, bool accumulate, const MoeScratch* sc, const Launch& L, int grouped,
                                 SharedExpertSum shared, int terms) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_bank_down_grouped_nvfp4: missing ExpertGroupTable");
  if (terms != 1 && terms != 2)
    throw std::logic_error("moe_bank_down_grouped_nvfp4: terms must be 1 or 2");
  if (K % 128 == 0)
    launch_nvfp4_down<128>(act, ld_act, W_meta, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, nullptr,
                           grouped, -1, false, nullptr, nullptr, gt, shared, nullptr, terms);
  else if (K % 64 == 0)
    launch_nvfp4_down<64>(act, ld_act, W_meta, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, nullptr,
                          grouped, -1, false, nullptr, nullptr, gt, shared, nullptr, terms);
  else
    throw std::runtime_error("moe_bank_down_grouped_nvfp4: K must be multiple of 64");
}

bool moe_bank_down_grouped_nvfp4_keep(const float* act, int ld_act, const ExpertMat& W_meta,
                                      const ExpertGroupTable& gt, const int* eidx, const float* ew, int rows, int top_k,
                                      int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc,
                                      const Launch& L, int grouped, SharedExpertSum shared) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_bank_down_grouped_nvfp4_keep: missing ExpertGroupTable");
  if (!shared) throw std::logic_error("moe_bank_down_grouped_nvfp4_keep: no shared expert sum to leave");
  bool kept = false;
  if (K % 128 == 0)
    launch_nvfp4_down<128>(act, ld_act, W_meta, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, nullptr,
                           grouped, -1, false, nullptr, nullptr, gt, shared, &kept);
  else if (K % 64 == 0)
    launch_nvfp4_down<64>(act, ld_act, W_meta, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, nullptr,
                          grouped, -1, false, nullptr, nullptr, gt, shared, &kept);
  else
    throw std::runtime_error("moe_bank_down_grouped_nvfp4_keep: K must be multiple of 64");
  return kept;
}

bool moe_nvfp4_act16_takes(const Launch& L, int rows, int n_experts, int top_k, int H, int I, const MoeScratch* sc,
                           int gu_terms, int dn_terms) {
  if (rows <= 0 || !nvfp4_prompt(L, rows) || opts(L).moe_nvfp4 != 2 || !moe_w4a4_supported()) return false;
  if (gu_terms < 1 || gu_terms > kMoeA4Terms || dn_terms < 1 || dn_terms > kMoeA4Terms) return false;
  if (!sc || !sc->down_buf || !sc->tasks || !sc->n_tasks || !sc->pairs || n_experts > sc->max_experts ||
      top_k > sc->max_top_k)
    return false;
  bool a4_gu = false, a4_dn = false;
  nvfp4_chunk_rows(L, rows, n_experts, top_k, H, size_t(H), sc, H % kA4GateSpan == 0, &a4_gu, gu_terms);
  nvfp4_chunk_rows(L, rows, n_experts, top_k, I, size_t(top_k) * size_t(I), sc, true, &a4_dn, dn_terms);
  return a4_gu && a4_dn;
}

bool moe_nvfp4_gu_planes_whole(const Launch& L, int rows, int n_experts, int top_k, int H, const MoeScratch* sc,
                               int terms) {
  if (rows <= 0 || H % kA4GateSpan != 0 || !sc || !sc->tasks || !sc->n_tasks || !sc->pairs ||
      n_experts > sc->max_experts || top_k > sc->max_top_k)
    return false;
  bool a4 = false;
  return nvfp4_chunk_rows(L, rows, n_experts, top_k, H, size_t(H), sc, true, &a4, terms) >= rows && a4;
}

int moe_bank_gate_up_grouped_nvfp4_act16(const float* x, int ldx, const ExpertMat& W_meta, const ExpertGroupTable& gt,
                                         const int* eidx, int rows, int top_k, int I, int K, const MoeAct& mact,
                                         bf16* out, int ld_out, const MoeScratch* sc, const Launch& L,
                                         const ExpertGroupTable* gt_up, MoeStaged* staged, int grouped_in,
                                         int terms) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_bank_gate_up_grouped_nvfp4_act16: missing ExpertGroupTable");
  if (gt_up && (!gt_up->group_base || gt_up->group_experts != gt.group_experts))
    throw std::logic_error("moe_bank_gate_up_grouped_nvfp4_act16: gt_up requires matching gt ExpertGroupTable");
  // The kernel's relu^2 has no limit (moe_relu2_limit): a limited gateless expert's up runs unfused (act16_pass).
  const bool relu2 = mact.kind == FLYX_MOE_RELU2;
  if (relu2 ? (gt_up || W_meta.N != I) : (W_meta.N != 2 * I && !(gt_up && W_meta.N == I)))
    throw std::logic_error("moe_bank_gate_up_grouped_nvfp4_act16: fused requires packed gate|up (N == 2*I), separate "
                           "gt_up (N == I) or gateless experts (N == I)");
  if (terms != 1 && terms != 2)
    throw std::logic_error("moe_bank_gate_up_grouped_nvfp4_act16: terms must be 1 or 2");
  if (!out) throw std::logic_error("moe_bank_gate_up_grouped_nvfp4_act16: missing bf16 activation output");
  const ExpertGroupTable gt_up_val = gt_up ? *gt_up : ExpertGroupTable{};
  if (K % 128 == 0)
    return launch_nvfp4_gu<128>(x, ldx, W_meta, eidx, rows, top_k, I, K, mact, true, reinterpret_cast<float*>(out),
                                ld_out, sc, L, -1, staged, gt, gt_up_val, grouped_in, terms, true);
  if (K % 64 == 0)
    return launch_nvfp4_gu<64>(x, ldx, W_meta, eidx, rows, top_k, I, K, mact, true, reinterpret_cast<float*>(out),
                               ld_out, sc, L, -1, staged, gt, gt_up_val, grouped_in, terms, true);
  throw std::runtime_error("moe_bank_gate_up_grouped_nvfp4_act16: K must be multiple of 64");
}

void moe_bank_down_grouped_nvfp4_act16(const bf16* act, int ld_act, const ExpertMat& W_meta,
                                       const ExpertGroupTable& gt, const int* eidx, const float* ew, int rows,
                                       int top_k, int H, int K, float* out, int ld_out, bool accumulate,
                                       const MoeScratch* sc, const Launch& L, int grouped, SharedExpertSum shared,
                                       int terms) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_bank_down_grouped_nvfp4_act16: missing ExpertGroupTable");
  if (terms != 1 && terms != 2)
    throw std::logic_error("moe_bank_down_grouped_nvfp4_act16: terms must be 1 or 2");
  if (!act) throw std::logic_error("moe_bank_down_grouped_nvfp4_act16: missing bf16 activations");
  if (K % 128 == 0)
    launch_nvfp4_down<128>(nullptr, ld_act, W_meta, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L,
                           nullptr, grouped, -1, false, nullptr, nullptr, gt, shared, nullptr, terms, act);
  else if (K % 64 == 0)
    launch_nvfp4_down<64>(nullptr, ld_act, W_meta, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L,
                          nullptr, grouped, -1, false, nullptr, nullptr, gt, shared, nullptr, terms, act);
  else
    throw std::runtime_error("moe_bank_down_grouped_nvfp4_act16: K must be multiple of 64");
}

bool moe_bank_down_grouped_nvfp4_act16_keep(const bf16* act, int ld_act, const ExpertMat& W_meta,
                                            const ExpertGroupTable& gt, const int* eidx, const float* ew, int rows,
                                            int top_k, int H, int K, float* out, int ld_out, bool accumulate,
                                            const MoeScratch* sc, const Launch& L, int grouped, SharedExpertSum shared,
                                            int terms) {
  if (!gt.group_base || gt.group_experts <= 0)
    throw std::logic_error("moe_bank_down_grouped_nvfp4_act16_keep: missing ExpertGroupTable");
  if (!shared) throw std::logic_error("moe_bank_down_grouped_nvfp4_act16_keep: no shared expert sum to leave");
  if (terms != 1 && terms != 2)
    throw std::logic_error("moe_bank_down_grouped_nvfp4_act16_keep: terms must be 1 or 2");
  if (!act) throw std::logic_error("moe_bank_down_grouped_nvfp4_act16_keep: missing bf16 activations");
  bool kept = false;
  if (K % 128 == 0)
    launch_nvfp4_down<128>(nullptr, ld_act, W_meta, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L,
                           nullptr, grouped, -1, false, nullptr, nullptr, gt, shared, &kept, terms, act);
  else if (K % 64 == 0)
    launch_nvfp4_down<64>(nullptr, ld_act, W_meta, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L,
                          nullptr, grouped, -1, false, nullptr, nullptr, gt, shared, &kept, terms, act);
  else
    throw std::runtime_error("moe_bank_down_grouped_nvfp4_act16_keep: K must be multiple of 64");
  return kept;
}

bool moe_grouped_blocks_takes(const ExpertMat& W_meta, int rows, int top_k, int K, const MoeScratch* sc,
                              const Launch& L, bool mxfp4) {
  if (rows <= 0 || !W_meta.packed() || !W_meta.blk.q8) return false;
  if (W_meta.blk.mxfp8 || W_meta.blk.mxfp8_q8 || W_meta.blk.bf16 || (W_meta.blk.dtype == FLYX_DT_GGML_MXFP4 && !mxfp4))
    return false;
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(W_meta.blk.dtype);
  if (!ops || !sc || !sc->tasks || !sc->pairs || !sc->q8_a || !sc->down_buf) return false;
  if (W_meta.n_experts > sc->max_experts || top_k > sc->max_top_k) return false;
  (void)K;
  (void)L;
  return true;
}

bool moe_wide_round_takes(const ExpertMat& w, int rows, int top_k, const MoeScratch* sc, const Launch& L) {
  if (!L.round_rows || rows <= FLYX_MAX_ROWS) return false;
  const bool q8 = w.packed() ? w.blk.q8 && !w.blk.mxfp8 && !w.blk.bf16
                             : w.q && moe_nvfp4_rounds_kind(L, rows) == kNvfp4RoundsQ8;
  return q8 && sc && sc->tasks && sc->pairs && sc->q8_a && sc->down_buf && w.n_experts <= sc->max_experts &&
         top_k <= sc->max_top_k;
}

bool moe_grouped_mxfp4_takes(const ExpertMat& W_meta, int rows, int top_k, int K, const MoeScratch* sc,
                             const Launch& L) {
  if (rows <= 0 || !W_meta.packed() || W_meta.blk.dtype != FLYX_DT_GGML_MXFP4) return false;
  if (W_meta.blk.mxfp8 || W_meta.blk.mxfp8_q8) return false;
  if (!sc || !sc->tasks || !sc->pairs || !sc->down_buf || W_meta.n_experts > sc->max_experts ||
      top_k > sc->max_top_k)
    return false;
  if (W_meta.blk.bf16) return sc->bf16_a != nullptr;
  const int pass_rows = L.pass_rows ? L.pass_rows : rows;
  const bool pass = pass_rows > FLYX_MAX_ROWS && !L.round_rows;
  return pass && W_meta.blk.q8 && moe_mxfp4_q8_passes(L, sc) && sc->q8_a && sc->q8_d && !sc->down16 &&
         (K % 32 == 0);
}

bool moe_separate_mmq_takes(const ExpertMat& gate, const ExpertMat& up, int rows, int top_k, int K,
                            const MoeScratch* sc, const Launch& L) {
  if (rows <= 0 || !gate.packed() || !up.packed() || !gate.blk.q8 || !up.blk.q8) return false;
  if (gate.blk.dtype != up.blk.dtype || gate.blk.dtype == FLYX_DT_GGML_MXFP4) return false;
  if (gate.blk.mxfp8 || gate.blk.mxfp8_q8 || gate.blk.bf16 || up.blk.mxfp8 || up.blk.mxfp8_q8 || up.blk.bf16)
    return false;
  if (gate.N != up.N || gate.n_experts != up.n_experts) return false;
  blocks_init();
  const MoeBlockOps* ops = moe_block_ops(gate.blk.dtype);
  if (!ops || !ops->mmq || ops->rounds_only) return false;
  if (!sc || !sc->tasks || !sc->pairs || !sc->q8_a || gate.n_experts > sc->max_experts || top_k > sc->max_top_k)
    return false;
  const int pass_rows = L.pass_rows ? L.pass_rows : rows;
  const int chunk = moe_packed_chunk(sc, L, rows, pass_rows, gate.n_experts, top_k, size_t(K), true);
  const int rc = std::min(chunk, rows);
  if (sc->q8_capacity() < size_t(rc) * size_t(K)) return false;
  return moe_mma_rows(L, pass_rows, rc, rc * top_k, gate.n_experts, true, *ops, K) == kMoeMmqRows;
}

void moe_bank_down(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows,
                   int top_k, int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc,
                   const Launch& L, const bf16* act_bf16, int grouped, BankDispatch dispatch, const float* bias,
                   bool q8_ready, const ExpertGroupTable* gt, const uint8_t* act8) {
  moe_down_rows(act, ld_act, W, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, act_bf16, grouped, dispatch,
                bias, act8, {}, q8_ready, gt);
}

int moe_gate_up(const float* x, int ldx, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                const MoeAct& mact, bool fuse_act, float* out, int ld_out, const MoeScratch* sc, const Launch& L,
                bool q8_ready, bf16* act_bf16, uint8_t* act8, const ExpertMat* W_up) {
  return moe_bank_gate_up(x, ldx, W, eidx, rows, top_k, I, K, mact, fuse_act, out, ld_out, sc, L, q8_ready, act_bf16,
                          {}, act8, W_up);
}

void moe_down(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows, int top_k,
              int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc, const Launch& L,
              const bf16* act_bf16, int grouped, const float* bias, const uint8_t* act8, NextNorm then,
              bool q8_ready) {
  if (!moe_down_rows(act, ld_act, W, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, act_bf16, grouped,
                     {}, bias, act8, then, q8_ready) &&
      then.w)
    rmsnorm_split(out, ld_out, then.w, then.offset, then.eps, rows, H, L, true);
}

}  // namespace flyx::cuda
