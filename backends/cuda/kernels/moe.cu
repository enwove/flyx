// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Sparse MoE kernels: top-k routing, SiTU activation, compacted work-tile grouping, one-pass activation staging,
// Tensor Core NVFP4 MoE (mma_bf16), BF16 MoE, and dispatch to modular GGML block MoE kernels (moe_blocks_*.cu) with
// the dp4a kernel's configuration the tuning tables give (variants/candidates.toml: moe_dp4a, moe_gate_up).
//
// Strict Gate 4 row-count invariance (0.00e+00 across R=1, R=2..16, R=256, fused vs unfused, sc vs nullptr):
//   * NVFP4: one fixed MMA span per K (bf16 inputs); option moe_vec=1: a fixed per-column F32 dot across all rows.
//   * GGML blocks (q8): fixed 32-stream ascending K accumulation + balanced xor tree (1,2,4,8,16) shared by
//     both k_moe_blocks_q8_dp4a and INT8 Tensor Core k_moe_blocks_q8_mma.
//   * BF16: fixed kMoeKT=1024 per-lane FMA + balanced xor tree across decode and compacted grouped tasks (rounds;
//     prefill passes on bf16 tensor cores, moe_bf16_pass: a row the same in any pass).
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/gemm_internal.h"
#include "backends/cuda/kernels/kernels.cuh"
#include "backends/cuda/kernels/moe_blocks_ops.h"

namespace flyx::cuda {
namespace {

constexpr int kMoeWarps = 4;
constexpr int kMoeKT = 1024;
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
       {moe_block_ops_legacy, moe_block_ops_k, moe_block_ops_iq_low, moe_block_ops_iq_high})
    if (const MoeBlockOps* ops = grp(dtype)) return ops;
  return nullptr;
}

// ---- moe_route & moe_act_rows ------------------------------------------------------------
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
  // a logit and its bias where the router has one (gpt-oss: the router linear's own)
  auto lg = [&](int e) { return lr[e] + (logit_bias ? logit_bias[e] : 0.f); };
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
      sel[e] = p + (bias ? bias[e] : 0.f);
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
      sel[e] = p + (bias ? bias[e] : 0.f);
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
    for (int j = 0; j < E; ++j) before += (j != e && score_better(sel[j], j, v, e)) ? 1 : 0;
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
    out_w[k] = s_top_w[k] * s_norm * (expert_scale ? expert_scale[s_top_i[k]] : 1.f);
  }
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
  if (on) sel = prob + (bias ? bias[lane] : 0.f);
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
// as linear_f32_pass (inkling2.cu) sums them: a lane an expert, warp p of 8 over K's 8-element chunks p, p + 8, ... in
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
  for (int j = 0; j < 4; ++j) sel[j] = lane + 32 * j < E ? prob[j] + (bias ? bias[lane + 32 * j] : 0.f) : 0.f;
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

// rows of gate | up -> mact's activation, pair r's expert eidx[r] (its biases, where mact has them).  The pairs in
// gridDim.x, the columns in y: a pass's pairs (its rows times the experts a row takes) pass gridDim.y's 65,535 (8192
// rows of 8 experts).
__global__ void k_moe_act_rows(const float* __restrict__ gu, int ld_gu, int I, MoeAct mact,
                               const int* __restrict__ eidx, float* __restrict__ out, int ld_out) {
  pdl_trigger();
  const int i = blockIdx.y * blockDim.x + threadIdx.x;
  const int r = blockIdx.x;
  if (i >= I) return;
  const float* row = gu + size_t(r) * ld_gu;
  out[size_t(r) * ld_out + i] = moe_act_val(mact, row[i], row[I + i], mact.bias ? eidx[r] : 0, i, I);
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
// Sorts M = rc * top_k pairs into per-expert ranges in pairs[] and emits each expert's tiles of its class's tok[k]
// rows (MoeTaskPlan) into tasks[plan.off[k] ..), the class's count in n_tasks[k], so hot experts split across SMs and
// empty experts consume zero blocks (fixed upper-bound grids, 100% CUDA Graph safe).
// One block of kGroupThreads: the counts in shared memory, one block-wide scan of every thread's run of experts (their
// pairs and their tiles), then every thread writes its own experts' tiles; no thread walks all the experts
// (a walk through global memory, one expert after another, took 20 us of a round's every MoE GEMM).  Tiles go in
// ascending expert order; an expert's pairs in the order the atomics give them, which no result depends on: each
// pair's row is its own.
constexpr int kGroupThreads = 256;

__global__ void __launch_bounds__(kGroupThreads)
    k_moe_group_tasks(const int* __restrict__ eidx, int M, int E, MoeTaskPlan plan, int* __restrict__ pairs,
                      MoeTask* __restrict__ tasks, int* __restrict__ n_tasks) {
  pdl_trigger();
  constexpr int C = kMoeTaskClasses;
  extern __shared__ int s_group[];  // [E] pairs an expert has, then [E] where its next pair goes
  int* cnt = s_group;
  int* cur = s_group + E;
  __shared__ int s_warp_pairs[kGroupThreads / 32], s_warp_tiles[C][kGroupThreads / 32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int e = tid; e < E; e += kGroupThreads) cnt[e] = 0;
  __syncthreads();
  for (int i = tid; i < M; i += kGroupThreads) atomicAdd(&cnt[eidx[i]], 1);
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
  for (int i = tid; i < M; i += kGroupThreads) pairs[atomicAdd(&cur[eidx[i]], 1)] = i;
}

void group_tasks(const int* eidx, int M, int E, const MoeTaskPlan& plan, const MoeScratch* sc, cudaStream_t st) {
  k_moe_group_tasks<<<1, kGroupThreads, size_t(2) * E * sizeof(int), st>>>(eidx, M, E, plan, sc->pairs, sc->tasks,
                                                                           sc->n_tasks);
}
void group_tasks(const int* eidx, int M, int E, int bm, const MoeScratch* sc, cudaStream_t st) {
  group_tasks(eidx, M, E, moe_task_plan(bm, max_work_tiles(M, E, bm)), sc, st);
}

// Whether the tiles moe_gate_up left (`grouped` the code of its plan, moe_task_plan_code, every one of `rows` rows in
// one chunk) serve a kernel whose plan has code `bm` over the same rows: they are its tiles where both hold all the
// rows an expert can have, as a row picks an expert once (one task an expert, the plans' tasks the same).
bool tiles_serve(int grouped, int bm, int rows) {
  return grouped != 0 && (grouped == bm || (grouped > 0 && bm > 0 && grouped >= rows && bm >= rows));
}

// The tasks of MXFP4 experts with bf16 inputs: a pass's by their experts' rows (moe_mxfp4_bf16_pass_plan), a round's
// (the K-split kernels) bm rows a task (moe_mxfp4_bm).
MoeTaskPlan mxfp4_bf16_plan(bool pass, int M, int E, int rows) {
  if (pass) return moe_mxfp4_bf16_pass_plan(M, E, rows);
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
      const float dg = m / 127.f;
      const int p0 = q8_of(v.x, dg), p1 = q8_of(v.y, dg), p2 = q8_of(v.z, dg), p3 = q8_of(v.w, dg);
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

// out[r] (=|+=) sum_k ew[r, k] (down_buf[r, k] + bias[eidx[r, k]]) (bias [E, H], null: none).
__global__ void k_moe_weighted_sum(const float* down_buf, const float* ew, int top_k, int H, float* out, int ld_out,
                                   int accumulate, const int* eidx, const float* bias) {
  pdl_trigger();
  pdl_wait();
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (n >= H) return;
  float total = 0.f;
  const float* w = ew + size_t(r) * top_k;
  const float* base = down_buf + size_t(r) * top_k * H + n;
  for (int k = 0; k < top_k; ++k) {
    float v = base[size_t(k) * H];
    if (bias) v += bias[size_t(eidx[size_t(r) * top_k + k]) * H + n];
    total = __fmaf_rn(w[k], v, total);
  }
  float* dst = out + size_t(r) * ld_out + n;
  *dst = accumulate ? (*dst + total) : total;
}

// ---- Tensor Core NVFP4 MoE (mma_bf16 m16n8k16, exact e2m1 * e4m3 in bf16) -----------------
// Unified bit-identical math across R=1 (DIRECT_R1), R=2..16, and R=256 (compacted 16-row tasks).
template <int SPAN, bool FUSE_ACT, bool IS_DOWN, bool DIRECT_R1, int NW, int NT>
__global__ void __launch_bounds__(32 * NW)
    k_moe_nvfp4_mma(const float* x, int ldx, const bf16* bf16_a, const uint8_t* __restrict__ Q,
                    const uint8_t* __restrict__ S, const float* __restrict__ RS, int N_exp, int I_or_H, int K,
                    const int* eidx, const MoeTask* tasks, const int* n_tasks, const int* pairs, int top_k,
                    MoeAct mact, float* __restrict__ out, int ld_out) {
  pdl_trigger();
  pdl_wait();  // x or bf16_a, the experts and the tasks: the kernels before
  static constexpr int VPL = SPAN / 4, WORDS = VPL / 8, BW = VPL / 2;
  static constexpr int THREADS = 32 * NW;
  static constexpr int SM_ROWS = DIRECT_R1 ? 1 : 16;

  int e, nb;
  __shared__ alignas(16) bf16 sm_x[2][SM_ROWS][SPAN];
  __shared__ int s_pids[SM_ROWS];
  __shared__ int s_rids[SM_ROWS];

  if constexpr (DIRECT_R1) {
    e = eidx[blockIdx.y];
    nb = 1;
    if (threadIdx.x == 0) {
      s_pids[0] = int(blockIdx.y);
      s_rids[0] = IS_DOWN ? int(blockIdx.y) : 0;
    }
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
  __syncthreads();

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const int n_base = (int(blockIdx.x) * NW + warp) * 8 * NT;
  const int spans = K / SPAN;
  const float rs = RS ? RS[e] : 1.f;

  const uint8_t *qp0[NT], *sp0[NT];
  const uint8_t *qp1[FUSE_ACT ? NT : 1], *sp1[FUSE_ACT ? NT : 1];
  bool wv0[NT];
  float acc0[NT][4], acc1[FUSE_ACT ? NT : 1][4];
#pragma unroll
  for (int i = 0; i < NT; ++i) {
    const int col = n_base + i * 8 + g;
    wv0[i] = col < N_work;
    const size_t r0 = size_t(e) * N_exp + min(col, N_exp - 1);
    qp0[i] = Q + r0 * (K >> 1) + (VPL / 2) * t4;
    sp0[i] = S + r0 * (K >> 4) + (VPL / 16) * t4;
    acc0[i][0] = acc0[i][1] = acc0[i][2] = acc0[i][3] = 0.f;
    if constexpr (FUSE_ACT) {
      const size_t r1 = size_t(e) * N_exp + min(col + I_or_H, N_exp - 1);
      qp1[i] = Q + r1 * (K >> 1) + (VPL / 2) * t4;
      sp1[i] = S + r1 * (K >> 4) + (VPL / 16) * t4;
      acc1[i][0] = acc1[i][1] = acc1[i][2] = acc1[i][3] = 0.f;
    }
  }

  auto stage = [&](int buf, int k) {
    if (bf16_a) {
      constexpr int chunks = SPAN / 8;  // 16 bytes = 8 bf16 values
      for (int idx = threadIdx.x; idx < nb * chunks; idx += THREADS) {
        const int b = DIRECT_R1 ? 0 : (idx / chunks);
        const int c = DIRECT_R1 ? idx : (idx - b * chunks);
        cp_async16(&sm_x[buf][b][8 * c], bf16_a + size_t(s_rids[b]) * K + k + 8 * c);
      }
      cp_async_commit();
    } else {
      for (int idx = threadIdx.x; idx < nb * SPAN; idx += THREADS) {
        const int b = DIRECT_R1 ? 0 : (idx / SPAN);
        const int j = DIRECT_R1 ? idx : (idx - b * SPAN);
        sm_x[buf][b][j] = __float2bfloat16_rn(x[size_t(s_rids[b]) * ldx + k + j]);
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
  stage(0, 0);
  for (int s_idx = 0; s_idx < spans; ++s_idx) {
    if (bf16_a) cp_async_wait<0>();
    __syncthreads();
    if (s_idx + 1 < spans) stage((s_idx + 1) & 1, (s_idx + 1) * SPAN);
    if (n_base < N_work) {
      const int buf = s_idx & 1;
      uint32_t av[BW];
      uint32_t bv[DIRECT_R1 ? 1 : BW];
      const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int q = 0; q < VPL / 8; ++q) {
        const uint4 va = ra ? *reinterpret_cast<const uint4*>(&sm_x[buf][DIRECT_R1 ? 0 : g][VPL * t4 + 8 * q]) : z;
        av[4 * q] = va.x, av[4 * q + 1] = va.y, av[4 * q + 2] = va.z, av[4 * q + 3] = va.w;
        if constexpr (!DIRECT_R1) {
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
      const size_t out_row = size_t(s_pids[DIRECT_R1 ? 0 : b]) * ld_out;
#pragma unroll
      for (int i = 0; i < NT; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int col = n_base + i * 8 + 2 * t4 + j;
          if (col < N_work) {
            const float gv = acc0[i][e_row + j] * rs;
            if constexpr (FUSE_ACT) {
              const float uv = acc1[i][e_row + j] * rs;
              out[out_row + col] = moe_act_val(mact, gv, uv, e, col, I_or_H);
            } else {
              out[out_row + col] = gv;
            }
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

template <bool FUSE_ACT, bool IS_DOWN, int BMAX>
__global__ void __launch_bounds__(32 * kVecWarps)
    k_moe_nvfp4_vec(const float* x, int ldx, const uint8_t* __restrict__ Q, const uint8_t* __restrict__ S,
                    const float* __restrict__ RS, int N_exp, int I_or_H, int K, const int* eidx, const MoeTask* tasks,
                    const int* n_tasks, const int* pairs, int top_k, MoeAct mact,
                    float* __restrict__ out, int ld_out) {
  pdl_trigger();
  pdl_wait();  // x, the experts and the tasks: the kernels before
  int e, nb;
  int pid[BMAX];
  if constexpr (BMAX == 1) {
    pid[0] = int(blockIdx.y);
    e = eidx[pid[0]];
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
        orow[col] = moe_act_val(mact, acc[b][2 * c], acc[b][2 * c + 1], e, col, I_or_H);
      else
        orow[col] = acc[b][c];
    }
  }
}

// With no per-expert output scratch, keep one row's weighted sum in registers.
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
      const float* b = bias ? bias + size_t(ids[pid[0]]) * H : nullptr;  // as k_moe_weighted_sum adds it
#pragma unroll
      for (int j = 0; j < kVecRows; ++j)
        sum[j] = __fmaf_rn(weights[pid[0]], b && c0 + j < H ? dot[0][j] + b[c0 + j] : dot[0][j], sum[j]);
    }
  }
  if (lane == 0) {
    float* dst = out + size_t(row) * ld_out + c0;
#pragma unroll
    for (int j = 0; j < kVecRows; ++j)
      if (c0 + j < H) dst[j] = accumulate ? dst[j] + sum[j] : sum[j];
  }
}

// One arithmetic contract for both rounds and prefill: the tensor-core path (bf16 inputs, MMA at every width) by
// default; option moe_vec=1 (KernelOptions::moe_vec) selects the F32 column-at-a-time vector kernels instead.
// Measured on an RTX 5070 Ti (Inkling-2-Mini UD-IQ3_XXS, --ctx 4096, exact K/V): the vector kernels gave plain
// decoding 1% more, but DSpark's rounds of 5 and 7 rows took 9-10% longer (decode -8% to -9% against the tensor-core
// path) and prefill, split into 16-row chunks, lost 18-25%; the tensor-core path also keeps the greedy outputs of the
// build before these kernels bit for bit.

// No-scratch fallback for NVFP4 moe_down (sc == nullptr): identical mma_bf16 span order + ew FMA order.
template <int SPAN, int NW, int NT>
__global__ void __launch_bounds__(32 * NW)
    k_moe_nvfp4_down_serial(const float* __restrict__ act, int ld_act, const uint8_t* __restrict__ Q,
                            const uint8_t* __restrict__ S, const float* __restrict__ RS, int H, int K,
                            const int* __restrict__ eidx, const float* __restrict__ ew, int top_k,
                            float* __restrict__ out, int ld_out, int accumulate, const float* __restrict__ bias) {
  pdl_trigger();
  static constexpr int VPL = SPAN / 4, STEPS = VPL / 4, WORDS = VPL / 8, BW = VPL / 2;
  __shared__ alignas(16) bf16 sm_x[SPAN];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  const int n_base = (int(blockIdx.x) * NW + warp) * 8 * NT;
  const int r = int(blockIdx.y), spans = K / SPAN;

  float total[NT][2];
#pragma unroll
  for (int i = 0; i < NT; ++i) total[i][0] = total[i][1] = 0.f;

  for (int k_slot = 0; k_slot < top_k; ++k_slot) {
    const int e = eidx[r * top_k + k_slot];
    const float rs = RS ? RS[e] : 1.f;
    const float w_e = ew[r * top_k + k_slot];
    const uint8_t *qp[NT], *sp[NT];
    bool wv[NT];
    float acc[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int col = n_base + i * 8 + g;
      wv[i] = col < H;
      const size_t r0 = size_t(e) * H + min(col, H - 1);
      qp[i] = Q + r0 * (K >> 1) + (VPL / 2) * t4;
      sp[i] = S + r0 * (K >> 4) + (VPL / 16) * t4;
      acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    }
    const float* arow = act + size_t(r * top_k + k_slot) * ld_act;
    for (int s_idx = 0; s_idx < spans; ++s_idx) {
      const int k = s_idx * SPAN;
      for (int j = threadIdx.x; j < SPAN; j += blockDim.x) sm_x[j] = __float2bfloat16_rn(arow[k + j]);
      __syncthreads();
      if (n_base < H) {
        uint32_t av[BW];
        const uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int q = 0; q < VPL / 8; ++q) {
          const uint4 va = (g == 0) ? *reinterpret_cast<const uint4*>(&sm_x[VPL * t4 + 8 * q]) : z;
          av[4 * q] = va.x, av[4 * q + 1] = va.y, av[4 * q + 2] = va.z, av[4 * q + 3] = va.w;
        }
        uint32_t wq[NT][WORDS], sc[NT], bw[NT][BW];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          if constexpr (SPAN == 128) {
            const uint4 v = wv[i] ? ldg_stream(qp[i] + (k >> 1)) : z;
            wq[i][0] = v.x, wq[i][1] = v.y, wq[i][2] = v.z, wq[i][3] = v.w;
            sc[i] = wv[i] ? *reinterpret_cast<const uint16_t*>(sp[i] + (k >> 4)) : 0u;
          } else {
            const uint2 v = wv[i] ? ldg_stream2(qp[i] + (k >> 1)) : make_uint2(0, 0);
            wq[i][0] = v.x, wq[i][1] = v.y;
            sc[i] = wv[i] ? sp[i][k >> 4] : 0u;
          }
#pragma unroll
          for (int q = 0; q < WORDS; ++q) fp4x8_to_bf16(wq[i][q], bw[i] + 4 * q);
#pragma unroll
          for (int b = 0; b < VPL / 16; ++b) {
            const __nv_bfloat162 s2 = e4m3_bf16x2((sc[i] >> (8 * b)) & 0xFFu);
#pragma unroll
            for (int e8 = 0; e8 < 8; ++e8) bw[i][8 * b + e8] = bf16x2_mul(bw[i][8 * b + e8], s2);
          }
        }
#pragma unroll
        for (int j = 0; j < STEPS; ++j) {
          const uint32_t a[4] = {av[2 * j], 0u, av[2 * j + 1], 0u};
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            const uint32_t bf[2] = {bw[i][2 * j], bw[i][2 * j + 1]};
            mma_bf16(acc[i], a, bf);
          }
        }
      }
      __syncthreads();
    }
    if (g == 0 && n_base < H) {
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int col = n_base + i * 8 + 2 * t4;  // as k_moe_weighted_sum adds the bias
        float v0 = acc[i][0] * rs, v1 = acc[i][1] * rs;
        if (bias && col < H) v0 += bias[size_t(e) * H + col];
        if (bias && col + 1 < H) v1 += bias[size_t(e) * H + col + 1];
        total[i][0] = __fmaf_rn(w_e, v0, total[i][0]);
        total[i][1] = __fmaf_rn(w_e, v1, total[i][1]);
      }
    }
  }
  if (g == 0 && n_base < H) {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int col = n_base + i * 8 + 2 * t4 + j;
        if (col < H) {
          float* dst = out + size_t(r) * ld_out + col;
          *dst = accumulate ? (*dst + total[i][j]) : total[i][j];
        }
      }
    }
  }
}

template <int SPAN>
int launch_nvfp4_gu(const float* x, int ldx, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                    MoeAct mact, bool fuse_act, float* out, int ld_out,
                    const MoeScratch* sc, const Launch& L) {
  cudaStream_t st = L.st;
  const int N_work = fuse_act ? I : W.N;
  const bool has_sc = sc && sc->tasks && sc->n_tasks && sc->pairs && W.n_experts <= sc->max_experts &&
                      top_k <= sc->max_top_k;
  const bool vec = opts(L).moe_vec;
  const int capacity = has_sc ? std::max(1, sc->chunk_rows) : rows;
  const int chunk = vec ? std::min(capacity, FLYX_MAX_ROWS) : capacity;
  int grouped = 0;
  for (int r0 = 0; r0 < rows; r0 += chunk) {
    const int rc = std::min(chunk, rows - r0);
    const float* xc = x + size_t(r0) * ldx;
    const int* ec = eidx + size_t(r0) * top_k;
    float* oc = out + size_t(r0) * top_k * ld_out;
    if (vec) {
      const int gx = ceil_div(N_work, kVecWarps * (fuse_act ? kVecRows / 2 : kVecRows));
      if (rc == 1 || !has_sc) {
        if (fuse_act)
          launch_dependent(k_moe_nvfp4_vec<true, false, 1>, dim3(gx, rc * top_k), dim3(32 * kVecWarps), L,
                           xc, ldx, W.q, W.s, W.rs, W.N, I, K, ec, nullptr, nullptr, nullptr, top_k, mact, oc, ld_out);
        else
          launch_dependent(k_moe_nvfp4_vec<false, false, 1>, dim3(gx, rc * top_k), dim3(32 * kVecWarps), L,
                           xc, ldx, W.q, W.s, W.rs, W.N, I, K, ec, nullptr, nullptr, nullptr, top_k, mact, oc, ld_out);
      } else {
        const int M = rc * top_k;
        const int mt = max_work_tiles(M, W.n_experts, 4);
        group_tasks(ec, M, W.n_experts, 4, sc, st);
        grouped = rc == rows ? 4 : 0;
        if (fuse_act)
          launch_dependent(k_moe_nvfp4_vec<true, false, 4>, dim3(gx, mt), dim3(32 * kVecWarps), L,
                           xc, ldx, W.q, W.s, W.rs, W.N, I, K, ec, sc->tasks, sc->n_tasks, sc->pairs, top_k,
                           mact, oc, ld_out);
        else
          launch_dependent(k_moe_nvfp4_vec<false, false, 4>, dim3(gx, mt), dim3(32 * kVecWarps), L,
                           xc, ldx, W.q, W.s, W.rs, W.N, I, K, ec, sc->tasks, sc->n_tasks, sc->pairs, top_k,
                           mact, oc, ld_out);
      }
      continue;
    }
    const bf16* bf_a = nullptr;
    if (rc > 1 && sc && sc->bf16_a && sc->stage_elems >= size_t(rc) * size_t(K)) {
      launch_dependent(k_moe_stage_bf16, dim3(rc), dim3(256), L, xc, ldx, K, sc->bf16_a);
      bf_a = sc->bf16_a;
    }
    if (rc == 1) {
      if (fuse_act)
        launch_dependent(k_moe_nvfp4_mma<SPAN, true, false, true, 4, 1>, dim3(ceil_div(N_work, 32), top_k),
                         dim3(128), L, xc, ldx, bf_a, W.q, W.s, W.rs, W.N, I, K, ec, nullptr, nullptr, nullptr, top_k,
                         mact, oc, ld_out);
      else
        launch_dependent(k_moe_nvfp4_mma<SPAN, false, false, true, 4, 2>, dim3(ceil_div(N_work, 64), top_k),
                         dim3(128), L, xc, ldx, bf_a, W.q, W.s, W.rs, W.N, I, K, ec, nullptr, nullptr, nullptr, top_k,
                         mact, oc, ld_out);
    } else if (has_sc) {
      const int M = rc * top_k;
      const int mt = max_work_tiles(M, W.n_experts, 16);
      group_tasks(ec, M, W.n_experts, 16, sc, st);
      grouped = rc == rows ? 16 : 0;
      if (fuse_act)
        launch_dependent(k_moe_nvfp4_mma<SPAN, true, false, false, 4, 1>, dim3(ceil_div(N_work, 32), mt), dim3(128), L,
                         xc, ldx, bf_a, W.q, W.s, W.rs, W.N, I, K, ec, sc->tasks, sc->n_tasks, sc->pairs, top_k,
                         mact, oc, ld_out);
      else
        launch_dependent(k_moe_nvfp4_mma<SPAN, false, false, false, 4, 2>, dim3(ceil_div(N_work, 64), mt), dim3(128),
                         L, xc, ldx, bf_a, W.q, W.s, W.rs, W.N, I, K, ec, sc->tasks, sc->n_tasks, sc->pairs, top_k,
                         mact, oc, ld_out);
    } else {
      // No-scratch multi-row fallback: 1 row at a time via DIRECT_R1 (exact same bits).
      for (int rr = 0; rr < rc; ++rr) {
        if (fuse_act)
          launch_dependent(k_moe_nvfp4_mma<SPAN, true, false, true, 4, 1>, dim3(ceil_div(N_work, 32), top_k),
                           dim3(128), L, xc + size_t(rr) * ldx, ldx, nullptr, W.q, W.s, W.rs, W.N, I, K,
                           ec + size_t(rr) * top_k, nullptr, nullptr, nullptr, top_k, mact,
                           oc + size_t(rr) * top_k * ld_out, ld_out);
        else
          launch_dependent(k_moe_nvfp4_mma<SPAN, false, false, true, 4, 2>, dim3(ceil_div(N_work, 64), top_k),
                           dim3(128), L, xc + size_t(rr) * ldx, ldx, nullptr, W.q, W.s, W.rs, W.N, I, K,
                           ec + size_t(rr) * top_k, nullptr, nullptr, nullptr, top_k, mact,
                           oc + size_t(rr) * top_k * ld_out, ld_out);
      }
    }
  }
  return grouped;
}

template <int SPAN>
void launch_nvfp4_down(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows,
                       int top_k, int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc,
                       const Launch& L, const bf16* act_bf16, int grouped, const float* bias) {
  cudaStream_t st = L.st;
  const bool has_down = sc && sc->down_buf && sc->tasks && sc->n_tasks && sc->pairs &&
                        W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
  const bool vec = !act_bf16 && opts(L).moe_vec;
  if (!vec && !has_down) {
    k_moe_nvfp4_down_serial<SPAN, 4, 2><<<dim3(ceil_div(H, 64), rows), 128, 0, st>>>(
        act, ld_act, W.q, W.s, W.rs, H, K, eidx, ew, top_k, out, ld_out, int(accumulate), bias);
    return;
  }
  const int capacity = has_down ? std::max(1, sc->chunk_rows) : rows;
  const int chunk = vec ? std::min(capacity, FLYX_MAX_ROWS) : capacity;
  for (int r0 = 0; r0 < rows; r0 += chunk) {
    const int rc = std::min(chunk, rows - r0);
    const float* ac = act_bf16 ? nullptr : act + size_t(r0) * top_k * ld_act;
    const int* ec = eidx + size_t(r0) * top_k;
    const int M = rc * top_k;
    if (vec) {
      const int gx = ceil_div(H, kVecWarps * kVecRows);
      if (!has_down) {
        launch_dependent(k_moe_nvfp4_vec_sum, dim3(gx, rc), dim3(32 * kVecWarps), L, ac, ld_act, W.q, W.s, W.rs,
                         ec, ew + size_t(r0) * top_k, top_k, H, K, out + size_t(r0) * ld_out, ld_out, accumulate,
                         bias);
        continue;
      }
      if (rc == 1) {
        launch_dependent(k_moe_nvfp4_vec<false, true, 1>, dim3(gx, top_k), dim3(32 * kVecWarps), L,
                         ac, ld_act, W.q, W.s, W.rs, H, H, K, ec, nullptr, nullptr, nullptr, top_k, MoeAct{},
                         sc->down_buf, H);
      } else {
        const int mt = max_work_tiles(M, W.n_experts, 4);
        if (rc != rows || !tiles_serve(grouped, 4, rc)) group_tasks(ec, M, W.n_experts, 4, sc, st);
        launch_dependent(k_moe_nvfp4_vec<false, true, 4>, dim3(gx, mt), dim3(32 * kVecWarps), L,
                         ac, ld_act, W.q, W.s, W.rs, H, H, K, ec, sc->tasks, sc->n_tasks, sc->pairs, top_k,
                         MoeAct{}, sc->down_buf, H);
      }
      launch_dependent(k_moe_weighted_sum, dim3(ceil_div(H, 256), rc), dim3(256), L, sc->down_buf,
                       ew + size_t(r0) * top_k, top_k, H, out + size_t(r0) * ld_out, ld_out, int(accumulate), ec, bias);
      continue;
    }
    const bf16* bf_a = act_bf16;
    if (!bf_a && rc > 1 && sc->bf16_a && sc->stage_elems >= size_t(M) * size_t(K)) {
      launch_dependent(k_moe_stage_bf16, dim3(M), dim3(256), L, ac, ld_act, K, sc->bf16_a);
      bf_a = sc->bf16_a;
    }
    if (rc == 1) {
      launch_dependent(k_moe_nvfp4_mma<SPAN, false, true, true, 4, 1>, dim3(ceil_div(H, 32), top_k), dim3(128), L,
                       ac, ld_act, bf_a, W.q, W.s, W.rs, H, H, K, ec, nullptr, nullptr, nullptr, top_k, MoeAct{},
                       sc->down_buf, H);
    } else {
      const int mt = max_work_tiles(M, W.n_experts, 16);
      if (rc != rows || !tiles_serve(grouped, 16, rc)) group_tasks(ec, M, W.n_experts, 16, sc, st);
      launch_dependent(k_moe_nvfp4_mma<SPAN, false, true, false, 4, 2>, dim3(ceil_div(H, 64), mt), dim3(128), L,
                       ac, ld_act, bf_a, W.q, W.s, W.rs, H, H, K, ec, sc->tasks, sc->n_tasks, sc->pairs, top_k,
                           MoeAct{}, sc->down_buf, H);
    }
    launch_dependent(k_moe_weighted_sum, dim3(ceil_div(H, 256), rc), dim3(256), L, sc->down_buf,
                     ew + size_t(r0) * top_k, top_k, H, out + size_t(r0) * ld_out, ld_out, int(accumulate), ec, bias);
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

template <bool FUSE_ACT>
__global__ void __launch_bounds__(32 * kMoeWarps)
    k_moe_bf16_gu_decode(const float* __restrict__ x, int ldx, const bf16* __restrict__ W, const float* __restrict__ RS,
                         int N_exp, int I, int K, const int* __restrict__ eidx, int top_k, MoeAct mact,
                         float* __restrict__ out, int ld_out) {
  pdl_trigger();
  constexpr int CW = kBf16RowCols, NW = FUSE_ACT ? 2 * CW : CW;
  __shared__ __align__(16) float sm[1][kMoeKT];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col0 = (blockIdx.x * kMoeWarps + warp) * CW;
  const int N_work = FUSE_ACT ? I : N_exp;
  const int k_slot = blockIdx.y, r = blockIdx.z;
  const int e = eidx[r * top_k + k_slot];
  const float rs = RS ? RS[e] : 1.f;
  const bf16* rows[NW];
#pragma unroll
  for (int c = 0; c < CW; ++c) {
    rows[c] = W + (size_t(e) * N_exp + min(col0 + c, N_exp - 1)) * K;
    if constexpr (FUSE_ACT) rows[CW + c] = W + (size_t(e) * N_exp + min(col0 + c + I, N_exp - 1)) * K;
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
      if (lane == 0) out[size_t(r * top_k + k_slot) * ld_out + col] = moe_act_val(mact, g, u, e, col, I);
    } else if (lane == 0) {
      out[size_t(r * top_k + k_slot) * ld_out + col] = g;
    }
  }
}

__global__ void __launch_bounds__(32 * kMoeWarps)
    k_moe_bf16_down_decode(const float* __restrict__ act, int ld_act, const bf16* __restrict__ W,
                           const float* __restrict__ RS, int H, int K, const int* __restrict__ eidx,
                           const float* __restrict__ ew, int top_k, float* __restrict__ out, int ld_out,
                           int accumulate, const float* __restrict__ bias) {
  pdl_trigger();
  constexpr int CW = kBf16RowCols;
  __shared__ __align__(16) float sm[1][kMoeKT];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col0 = (blockIdx.x * kMoeWarps + warp) * CW;
  const int r = blockIdx.y;
  float total[CW] = {};
  for (int k_slot = 0; k_slot < top_k; ++k_slot) {
    const int e = eidx[r * top_k + k_slot];
    const float rs = RS ? RS[e] : 1.f;
    const bf16* rows[CW];
#pragma unroll
    for (int c = 0; c < CW; ++c) rows[c] = W + (size_t(e) * H + min(col0 + c, H - 1)) * K;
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
      if (bias) v += bias[size_t(e) * H + col];  // as k_moe_weighted_sum adds it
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

template <bool FUSE_ACT, bool IS_DOWN>
__global__ void __launch_bounds__(32 * kMoeWarps)
    k_moe_bf16_grouped(const float* __restrict__ x, int ldx, const bf16* __restrict__ W, const float* __restrict__ RS,
                       int N_exp, int I_or_H, int K, const MoeTask* __restrict__ tasks, const int* __restrict__ n_tasks,
                       const int* __restrict__ pairs, int top_k, MoeAct mact,
                       float* __restrict__ out, int ld_out) {
  constexpr int BT = 8, CW = IS_DOWN ? kBf16DownCols : kBf16GuCols, NW = FUSE_ACT ? 2 * CW : CW;
  const int tid_y = int(blockIdx.y);
  if (tid_y >= *n_tasks) return;
  const MoeTask tk = tasks[tid_y];
  const int e = tk.expert, nb = tk.nb;

  __shared__ __align__(16) float sm[BT][kMoeKT];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int col0 = (blockIdx.x * kMoeWarps + warp) * CW;
  const int N_work = FUSE_ACT ? I_or_H : N_exp;
  const float rs = RS ? RS[e] : 1.f;
  const bf16* rows[NW];
#pragma unroll
  for (int c = 0; c < CW; ++c) {
    rows[c] = W + (size_t(e) * N_exp + min(col0 + c, N_exp - 1)) * K;
    if constexpr (FUSE_ACT) rows[CW + c] = W + (size_t(e) * N_exp + min(col0 + c + I_or_H, N_exp - 1)) * K;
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
        if (lane == 0) out[size_t(pids[b]) * ld_out + col] = moe_act_val(mact, g, u, e, col, I_or_H);
      } else if (lane == 0) {
        out[size_t(pids[b]) * ld_out + col] = g;
      }
    }
  }
}

// Use INT8 MMA (BM=16) only when average rows per expert is at least 2 (prefill); rounds stay on low-reg dp4a (BM=4).
constexpr bool moe_use_mma(int rc, int M, int n_experts) { return rc > FLYX_MAX_ROWS && M >= 2 * n_experts; }
// The rows of a tensor-core task: 32 (two tiles a task in the wide kernel, a unit's weights decoded once for both)
// where K's rows fit the wide kernel twice over and the experts average 32 rows or more (an RTX 5060 Ti, 26B-A4B's
// Q5_1 down projection in a pass of 4096 rows: 14 -> 19 TOPS), else 16; 0: no tensor cores (moe_use_mma).  The same
// bits at every height: a row's sums are its own.
constexpr int moe_mma_rows(int rc, int M, int n_experts, int K) {
  return !moe_use_mma(rc, M, n_experts) ? 0 : K <= 1536 && M >= 32 * n_experts ? 32 : 16;
}

bool moe_round_scratch(const ExpertMat& W, int rows, int top_k, const MoeScratch* sc) {
  return rows > 0 && rows <= FLYX_MAX_ROWS && sc && rows <= sc->chunk_rows && W.n_experts <= sc->max_experts &&
         top_k > 0 && top_k <= sc->max_top_k && sc->pairs && sc->tasks && sc->n_tasks;
}

// The moe_dp4a configuration of a packed expert dp4a GEMM of `rows` rows of block type `dtype`: the options' where
// they force one compiled for this op and row band, else a fused gate|up GEMM's by the rules, else the original tiles.
int moe_dp4a_cfg(const KernelOptions& o, int dtype, int rows, bool fused_gate_up) {
  if (o.moe_dp4a >= 0 && moe_dp4a_compiled(dtype, o.moe_dp4a, fused_gate_up, rows)) return o.moe_dp4a;
  return fused_gate_up ? moe_gate_up_dp4a(o.tuning, dtype, rows) : tables::kMoeDp4aOriginal;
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

// L2 warm-up of small weights a later latency-bound kernel reads (l2_warm): thread t of the grid asks for the
// t-th 16 KB piece of the ranges laid end to end.
__global__ void k_l2_warm(L2Ranges r) {
  constexpr size_t kPiece = 16384;
  size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  for (int i = 0; i < r.count; ++i) {
    const size_t pieces = (r.n[i] + kPiece - 1) / kPiece;
    if (t < pieces) {
      const size_t off = t * kPiece;
      const uint32_t n = uint32_t(min(kPiece, r.n[i] - off)) & ~15u;
      const uint8_t* a = static_cast<const uint8_t*>(r.p[i]) + off;
      if (n && (reinterpret_cast<uintptr_t>(a) & 15u) == 0) l2_prefetch_bulk(a, n);
      return;
    }
    t -= pieces;
  }
}

// An expert-major plane: one expert's bytes contiguous, per_expert of them.
struct PrefetchPlane {
  const uint8_t* base;
  size_t per_expert;
};

// One block of 256 threads (E <= 256): the top_k scores (a block argmax top_k times, lower index on ties), then
// those experts' four planes asked of L2 in 32 KB pieces over the block.
__global__ void __launch_bounds__(256) k_moe_prefetch(const float* scores, int E, int top_k, PrefetchPlane p0,
                                                      PrefetchPlane p1, PrefetchPlane p2, PrefetchPlane p3) {
  __shared__ float s_v[8];
  __shared__ int s_i[8], s_pick[kRouteTop];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float v = tid < E ? fmaxf(scores[tid], -FLT_MAX) : -INFINITY;  // keep picked/padding below every candidate
  for (int j = 0; j < top_k; ++j) {
    float bv = v;
    int bi = tid;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if (lane == 0) s_v[warp] = bv, s_i[warp] = bi;
    __syncthreads();
    if (tid == 0) {
      float b = s_v[0];
      int i = s_i[0];
      for (int w = 1; w < 8; ++w)
        if (s_v[w] > b || (s_v[w] == b && s_i[w] < i)) b = s_v[w], i = s_i[w];
      s_pick[j] = i;
    }
    __syncthreads();
    if (tid == s_pick[j]) v = -INFINITY;
  }
  constexpr size_t kPiece = 32768;
  const PrefetchPlane planes[4] = {p0, p1, p2, p3};
  for (int j = 0; j < top_k; ++j) {
    const int e = s_pick[j];
    if (e < 0 || e >= E) continue;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const PrefetchPlane& pl = planes[q];
      if (!pl.base) continue;
      const uint8_t* a = pl.base + size_t(e) * pl.per_expert;
      const size_t pieces = (pl.per_expert + kPiece - 1) / kPiece;
      for (size_t c = tid; c < pieces; c += blockDim.x) {
        const size_t off = c * kPiece;
        const uint32_t n = uint32_t(min(kPiece, pl.per_expert - off)) & ~15u;
        if (n && ((reinterpret_cast<uintptr_t>(a + off) & 15u) == 0)) l2_prefetch_bulk(a + off, n);
      }
    }
  }
}

// Many blocks: block (j, q) asks L2 for plane q of the expert whose score ranks j-th (higher
// first, lower index on ties), a 16 KB piece a thread, so the requests go out at once.
__global__ void __launch_bounds__(256) k_moe_prefetch_wide(const float* scores, int E, PrefetchPlane p0,
                                                           PrefetchPlane p1, PrefetchPlane p2, PrefetchPlane p3) {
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
  if (e < 0 || !pl.base) return;
  constexpr size_t kPiece = 16384;
  const uint8_t* a = pl.base + size_t(e) * pl.per_expert;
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

bool moe_dp4a_compiled(int dtype, int cfg, bool fused_gate_up, int rows) {
#if FLYX_TUNE_CANDIDATES
  return moe_dp4a_cfg_compiled(dtype, cfg, fused_gate_up, rows, 0);
#else
  if (cfg == tables::kMoeDp4aOriginal) return true;
  const int arch = compiled_arch();
  return arch > 0 && moe_dp4a_cfg_compiled(dtype, cfg, fused_gate_up, rows, arch);
#endif
}

int moe_gate_up_dp4a(int tuning, int dtype, int rows) {
  const int s = tables::rules_sku(tuning, tables::kFamilyMoeGateUp);
  for (const tables::MoeGateUpRule& r : tables::kMoeGateUp)
    if (r.sku == s && (r.dtype == dtype || r.dtype < 0) && rows >= r.lo && rows <= r.hi) return r.cfg;
  // gen_gemm_tables.py: every list of these rules ends with one for the rest
  throw std::runtime_error("moe_gate_up: no rule for " + std::to_string(rows) + " rows (variants)");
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

void moe_prefetch(const float* scores, int E, int top_k, int H, int I, const ExpertMat& gate_up, const ExpertMat& down,
                  int planes, int guess_k, cudaStream_t st) {
  if (!sm90_or_newer() || !planes || !scores || E < 1 || E > 256 || top_k < 1 || top_k > std::min(E, kRouteTop) ||
      gate_up.packed() || down.packed()) return;
  const size_t gu_n = size_t(gate_up.N), dn_n = size_t(down.N);
  if (planes < 0) {
    k_moe_prefetch<<<1, 256, 0, st>>>(scores, E, top_k, PrefetchPlane{gate_up.q, gu_n * size_t(H) / 2},
                                      PrefetchPlane{gate_up.s, gu_n * size_t(H) / 16},
                                      PrefetchPlane{down.q, dn_n * size_t(I) / 2},
                                      PrefetchPlane{down.s, dn_n * size_t(I) / 16});
    return;
  }
  const PrefetchPlane none{nullptr, 0};
  // The best-scored guesses only (option guess_k, default 4): the rest are wrong more often than the bandwidth pays.
  const int k = guess_k > 0 ? std::min(guess_k, top_k) : top_k;
  k_moe_prefetch_wide<<<dim3(k, 4), 256, 0, st>>>(
      scores, E, (planes & 1) ? PrefetchPlane{gate_up.q, gu_n * size_t(H) / 2} : none,
      (planes & 2) ? PrefetchPlane{gate_up.s, gu_n * size_t(H) / 16} : none,
      (planes & 4) ? PrefetchPlane{down.q, dn_n * size_t(I) / 2} : none,
      (planes & 8) ? PrefetchPlane{down.s, dn_n * size_t(I) / 16} : none);
}

void moe_stage_q8(const float* x, int ldx, int K, int rows, const MoeScratch& sc, bool mins, cudaStream_t st) {
  if (mins) k_moe_stage_q8<true><<<rows, 256, 0, st>>>(x, ldx, K, sc.q8_a, sc.q8_d, sc.q8_s);
  else k_moe_stage_q8<false><<<rows, 256, 0, st>>>(x, ldx, K, sc.q8_a, sc.q8_d, sc.q8_s);
}

void l2_warm(const L2Ranges& r, cudaStream_t st) {
  if (!sm90_or_newer()) return;
  size_t pieces = 0;
  for (int i = 0; i < r.count; ++i) pieces += (r.n[i] + 16383) / 16384;
  if (!pieces) return;
  k_l2_warm<<<unsigned((pieces + 127) / 128), 128, 0, st>>>(r);
}

void moe_route(const float* logits, const float* bias, int rows, int n_experts, int top_k, bool gating_sigmoid,
               bool norm_weights, float norm_eps, float route_scale, int* idx_out, float* w_out, const Launch& L,
               const float* logit_bias, const float* expert_scale) {
  if (rows <= 0 || n_experts <= 0 || n_experts > kMoeRouteMaxExperts || top_k <= 0 || top_k > n_experts ||
      top_k > kRouteTop)
    throw std::runtime_error("moe_route: invalid dimensions");
  const size_t smem = size_t(2) * size_t(n_experts) * sizeof(float);
  launch_dependent_smem(k_moe_route, dim3(rows), dim3(kRouteThreads), smem, L, logits, bias, n_experts, top_k,
                        int(gating_sigmoid), int(norm_weights), norm_eps, route_scale, idx_out, w_out, logit_bias,
                        expert_scale);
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
  // (51.0) on 16; 4096 79.5 (79.0), 8192 151.8 (169.9), 16384 301.2 (350.1) on 24.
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
    if (rows < 1536) run(T8{}, std::integral_constant<int, NS ? NS : 4>{}, w);
    else if (rows < 3072) run(T16{}, std::integral_constant<int, NS ? NS : 3>{}, w);
    else run(T24{}, std::integral_constant<int, NS ? NS : 3>{}, w);
  };
  if (W.b16) pick(W.b16);
  else pick(W.f32);
  return true;
}

void moe_act_rows(const float* gu, int ld_gu, int I, const MoeAct& act, const int* eidx, float* out, int ld_out,
                  int rows, cudaStream_t st) {
  if (rows <= 0 || I <= 0) return;
  k_moe_act_rows<<<dim3(rows, ceil_div(I, 256)), 256, 0, st>>>(gu, ld_gu, I, act, eidx, out, ld_out);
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

bool moe_round_bf16_down(const ExpertMat& W, int rows, int top_k, int K, const MoeScratch* sc, const Launch& L) {
  return !opts(L).moe_vec && !W.packed() && W.q && K > 0 && K % 64 == 0 && moe_round_scratch(W, rows, top_k, sc) &&
         sc->down_buf && sc->bf16_a && sc->stage_elems >= size_t(rows) * top_k * K;
}

// A pass (moe_gate_up and moe_down) on MXFP4 experts with MXFP8 inputs (FLYX_ACT_MXFP8, and FLYX_ACT_MXFP8_Q8's passes)
// or 8-bit ones: the gate|up pass kernel writes the activations staged for the down pass kernel.
bool moe_mxfp4_act8_staged(const ExpertMat& W, int rows, const Launch& L) {
  return W.packed() && W.blk.dtype == FLYX_DT_GGML_MXFP4 && !W.blk.bf16 &&
         (W.blk.mxfp8 || W.blk.mxfp8_q8 || W.blk.q8) && rows > FLYX_MAX_ROWS && !L.round_rows;
}

namespace {
// Where act8 (moe_gate_up, moe_down) holds the chunk of rows from r0 of `rows`, top_k pairs a row and K values a pair:
// its values, then its scales (sb bytes each) past every row's values.
size_t act8_values(int r0, int top_k, int K) { return size_t(r0) * top_k * K; }
size_t act8_scales(int rows, int r0, int top_k, int K, size_t sb) {
  return size_t(rows) * top_k * K + size_t(r0) * top_k * (K / 32) * sb;
}
}  // namespace

int moe_gate_up(const float* x, int ldx, const ExpertMat& W, const int* eidx, int rows, int top_k, int I, int K,
                const MoeAct& mact, bool fuse_act, float* out, int ld_out, const MoeScratch* sc,
                const Launch& L, bool q8_ready, bf16* act_bf16, uint8_t* act8) {
  cudaStream_t st = L.st;
  const int N_work = fuse_act ? I : W.N;
  if (q8_ready && !moe_round_q8(W, rows, top_k, K, sc))
    throw std::runtime_error("moe_gate_up: pre-staged input requires a staged Q8 round");
  if (act_bf16 && !moe_round_q8(W, rows, top_k, K, sc) && !moe_mxfp4_bf16_act_staged(W, rows, L))
    throw std::runtime_error("moe_gate_up: BF16 output requires a staged Q8 round or a pass on MXFP4 bf16 experts");
  if (act_bf16 && (!fuse_act || ld_out != I))
    throw std::runtime_error("moe_gate_up: BF16 output requires contiguous fused activations");
  if (act8 && (!fuse_act || q8_ready || act_bf16 || !moe_mxfp4_act8_staged(W, rows, L)))
    throw std::runtime_error("moe_gate_up: staged 8-bit output requires fused activations in a pass on MXFP4 experts");
  // A prefill pass of more than FLYX_MAX_ROWS rows; a round of any width (Launch::round_rows: a wide lookup round's
  // 17..64 rows too) takes a round's kernels and inputs, every row a 1..16-row round's bits
  const bool pass = rows > FLYX_MAX_ROWS && !L.round_rows;
  // MXFP4 experts with MXFP8 inputs (every pass, or prefill passes alone): sm_120a's block-scaled tensor cores
  if (W.packed() && (W.blk.mxfp8 || (W.blk.mxfp8_q8 && pass))) {
    if (W.blk.dtype != FLYX_DT_GGML_MXFP4 || !sc || !sc->tasks || !sc->pairs || !sc->q8_a || !sc->q8_d ||
        W.n_experts > sc->max_experts || top_k > sc->max_top_k)
      throw std::runtime_error("moe_gate_up: MXFP8 inputs on MXFP4 experts with the MoE scratch alone");
    const int chunk = std::max(1, sc->chunk_rows), N_work = fuse_act ? I : 2 * I;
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
      group_tasks(ec, M, W.n_experts, bm, sc, st);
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
      const MoeTaskPlan plan = mxfp4_bf16_plan(pass, M, W.n_experts, rc);
      moe_mxfp4_bf16_stage(x + size_t(r0) * ldx, ldx, K, rc, sc->bf16_a, L);
      group_tasks(eidx + size_t(r0) * top_k, M, W.n_experts, plan, sc, st);
      grouped = rc == rows ? moe_task_plan_code(plan) : 0;
      float* oc = act_bf16 ? nullptr : out + size_t(r0) * top_k * ld_out;
      bf16* oc16 = act_bf16 ? act_bf16 + size_t(r0) * top_k * ld_out : nullptr;  // the down GEMM's input in bf16
      for (int k = 0; k < plan.n; ++k) {
        const MoeScratch sk = class_view(*sc, plan, k);
        if (pass)
          moe_mxfp4_bf16_pass(fuse_act, false, plan.tok[k], sc->bf16_a, W, N_work, I, K, sk, plan.cap[k], top_k, mact,
                              oc, ld_out, L, oc16);
        else
          moe_mxfp4_bf16_mma(fuse_act, false, plan.tok[k], sc->bf16_a, W, N_work, I, K, sk, plan.cap[k], top_k, mact,
                             oc, ld_out, L);
      }
    }
    return grouped;
  }
  // MXFP4 experts with 8-bit inputs in a prefill pass: the pass kernels (one sum an output in K's order, any tile)
  if (W.packed() && pass && W.blk.dtype == FLYX_DT_GGML_MXFP4 && W.blk.q8 && !q8_ready && !act_bf16) {
    if (!sc || !sc->tasks || !sc->pairs || !sc->q8_a || !sc->q8_d || W.n_experts > sc->max_experts ||
        top_k > sc->max_top_k)
      throw std::runtime_error("moe_gate_up: 8-bit inputs on MXFP4 experts in a pass with the MoE scratch alone");
    const int chunk = std::max(1, sc->chunk_rows);
    int grouped = 0;
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      if (sc->stage_elems < size_t(rc) * size_t(K))
        throw std::runtime_error("moe_gate_up: 8-bit rows past the scratch");
      moe_stage_q8(x + size_t(r0) * ldx, ldx, K, rc, *sc, false, st);
      const int bm = moe_mxfp4_q8_pass_rows(M, W.n_experts, !act8);
      group_tasks(eidx + size_t(r0) * top_k, M, W.n_experts, bm, sc, st);
      grouped = rc == rows ? bm : 0;
      float* oc = act8 ? nullptr : out + size_t(r0) * top_k * ld_out;
      // act8: the down GEMM's inputs, int8 values and float32 scales
      int8_t* oq = act8 ? reinterpret_cast<int8_t*>(act8 + act8_values(r0, top_k, I)) : nullptr;
      float* os = act8 ? reinterpret_cast<float*>(act8 + act8_scales(rows, r0, top_k, I, sizeof(float))) : nullptr;
      moe_mxfp4_q8_pass(fuse_act, false, bm, sc->q8_a, sc->q8_d, W, N_work, I, K, *sc,
                        max_work_tiles(M, W.n_experts, bm), top_k, mact, oc, ld_out, L, oq, os);
    }
    return grouped;
  }
  if (W.packed()) {
    blocks_init();
    const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
    if (!ops) throw std::runtime_error("moe_gate_up: unsupported GGML block dtype " + std::to_string(W.blk.dtype));
    const bool has_sc = sc && sc->tasks && sc->pairs && W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
    const int chunk = has_sc ? std::max(1, sc->chunk_rows) : rows;
    int grouped = 0;
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0);
      const float* xc = x + size_t(r0) * ldx;
      const int* ec = eidx + size_t(r0) * top_k;
      float* oc = act_bf16 ? nullptr : out + size_t(r0) * top_k * ld_out;
      const bool can_q8 = W.blk.q8 && sc && sc->q8_a && sc->stage_elems >= size_t(rc) * size_t(K);
      if (can_q8 && !q8_ready) moe_stage_q8(xc, ldx, K, rc, *sc, ops->mins, st);
      const int M = rc * top_k;
      const int mma_rows = can_q8 && has_sc ? moe_mma_rows(rc, M, W.n_experts, K) : 0;
      int mt = 0;
      if (rc > 1 && has_sc) {
        const int bm = mma_rows ? mma_rows : 4;
        mt = max_work_tiles(M, W.n_experts, bm);
        group_tasks(ec, M, W.n_experts, bm, sc, st);
        grouped = rc == rows ? bm : 0;
      }
      ops->gu(xc, ldx, W, ec, rc, top_k, I, K, mact, fuse_act, oc, ld_out, sc, mt, mma_rows,
              moe_dp4a_cfg(opts(L), W.blk.dtype, rc, fuse_act), st, act_bf16);
    }
    return grouped;
  }
  if (W.q) {
    if (K % 128 == 0)
      return launch_nvfp4_gu<128>(x, ldx, W, eidx, rows, top_k, I, K, mact, fuse_act, out,
                                  ld_out, sc, L);
    if (K % 64 == 0)
      return launch_nvfp4_gu<64>(x, ldx, W, eidx, rows, top_k, I, K, mact, fuse_act, out,
                                 ld_out, sc, L);
    throw std::runtime_error("moe_gate_up: NVFP4 requires K multiple of 64 (got " + std::to_string(K) + ")");
  }
  const bool tiled = rows > 1 && sc && sc->tasks && sc->pairs && W.n_experts <= sc->max_experts &&
                     top_k <= sc->max_top_k;
  if (!tiled) {
    const dim3 grid(ceil_div(N_work, kMoeWarps * kBf16RowCols), top_k, rows);
    if (fuse_act)
      k_moe_bf16_gu_decode<true><<<grid, 32 * kMoeWarps, 0, st>>>(
          x, ldx, W.w, W.rs, W.N, I, K, eidx, top_k, mact, out, ld_out);
    else
      k_moe_bf16_gu_decode<false><<<grid, 32 * kMoeWarps, 0, st>>>(
          x, ldx, W.w, W.rs, W.N, I, K, eidx, top_k, mact, out, ld_out);
    return 0;
  }
  const int chunk = std::max(1, sc->chunk_rows);
  // A prefill pass (not a round: a wide round's rows keep a round's kernels and float32 inputs) on bf16 tensor cores,
  // as a dense bf16 weight's: the rows rounded once to bf16, gate | up from them (into the down buffer, free until
  // moe_down, where the activation is fused), then the activation (RTX PRO 6000, 26B-A4B's BF16 experts, a
  // 200K-token prompt: 129 -> 23 s in all).
  if (pass && moe_bf16_pass_takes(K) && sc->bf16_a && sc->stage_elems >= size_t(std::min(rows, chunk)) * size_t(K) &&
      (!fuse_act || sc->down_buf)) {
    int grouped = 0;
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      const int* ec = eidx + size_t(r0) * top_k;
      float* oc = out + size_t(r0) * top_k * ld_out;
      float* raw = fuse_act ? sc->down_buf : oc;
      rows_to_bf16(x + size_t(r0) * ldx, ldx, rc, K, sc->bf16_a, st);
      group_tasks(ec, M, W.n_experts, kMoeBf16PassRows, sc, st);
      grouped = rc == rows ? kMoeBf16PassRows : 0;
      moe_bf16_pass(false, sc->bf16_a, W, W.N, K, *sc, max_work_tiles(M, W.n_experts, kMoeBf16PassRows), top_k, raw,
                    fuse_act ? W.N : ld_out, L);
      if (fuse_act) moe_act_rows(raw, W.N, I, mact, ec, oc, ld_out, M, st);
    }
    return grouped;
  }
  for (int r0 = 0; r0 < rows; r0 += chunk) {
    const int rc = std::min(chunk, rows - r0);
    const int M = rc * top_k;
    const int mt = max_work_tiles(M, W.n_experts, 8);
    group_tasks(eidx + size_t(r0) * top_k, M, W.n_experts, 8, sc, st);
    const dim3 grid(ceil_div(N_work, kMoeWarps * kBf16GuCols), mt);
    const float* xc = x + size_t(r0) * ldx;
    float* oc = out + size_t(r0) * top_k * ld_out;
    if (fuse_act)
      k_moe_bf16_grouped<true, false><<<grid, 32 * kMoeWarps, 0, st>>>(
          xc, ldx, W.w, W.rs, W.N, I, K, sc->tasks, sc->n_tasks, sc->pairs, top_k, mact, oc,
          ld_out);
    else
      k_moe_bf16_grouped<false, false><<<grid, 32 * kMoeWarps, 0, st>>>(
          xc, ldx, W.w, W.rs, W.N, I, K, sc->tasks, sc->n_tasks, sc->pairs, top_k, mact, oc,
          ld_out);
  }
  return rows <= chunk ? 8 : 0;
}

namespace {
// moe_down; then: the next block's norm, true where the weighted sum applied it (a pass's MXFP4 kernels)
bool moe_down_rows(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows,
                   int top_k, int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc,
                   const Launch& L, const bf16* act_bf16, int grouped, const float* bias, const uint8_t* act8,
                   const NextNorm& then) {
  cudaStream_t st = L.st;
  // a pass's weighted sum of a chunk of rc rows from r0, with the next block's norm where it is asked for
  const bool sum_norm = then.w && rows > FLYX_MAX_ROWS && H % 32 == 0 && H <= 5120 && top_k <= 8 && ld_out % 4 == 0 &&
                        reinterpret_cast<uintptr_t>(out) % 16 == 0 && reinterpret_cast<uintptr_t>(bias) % 16 == 0;
  auto weighted_sum = [&](int r0, int rc, const int* ec) {
    if (sum_norm)
      moe_weighted_sum_norm(sc->down_buf, ew + size_t(r0) * top_k, top_k, H, out + size_t(r0) * ld_out, ld_out,
                            accumulate, ec, bias, then, rc, r0, rows, L);
    else
      k_moe_weighted_sum<<<dim3(ceil_div(H, 256), rc), 256, 0, st>>>(sc->down_buf, ew + size_t(r0) * top_k, top_k, H,
                                                                     out + size_t(r0) * ld_out, ld_out,
                                                                     int(accumulate), ec, bias);
  };
  if (act_bf16 && !moe_round_bf16_down(W, rows, top_k, K, sc, L) && !moe_mxfp4_bf16_act_staged(W, rows, L))
    throw std::runtime_error("moe_down: pre-staged BF16 input requires an NVFP4 round or a pass on MXFP4 bf16 experts");
  if (act8 && !moe_mxfp4_act8_staged(W, rows, L))
    throw std::runtime_error("moe_down: pre-staged 8-bit input requires a pass on MXFP4 experts");
  const bool pass = rows > FLYX_MAX_ROWS && !L.round_rows;  // as moe_gate_up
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
      if (rc != rows || !tiles_serve(grouped, bm, rc)) group_tasks(ec, M, W.n_experts, bm, sc, st);
      const int mt = max_work_tiles(M, W.n_experts, bm);
      if (pass) moe_mxfp4_mxfp8_pass(false, true, bm, xa, xs, W, H, H, K, *sc, mt, top_k, MoeAct{}, sc->down_buf, H, L);
      else moe_mxfp4_mxfp8_mma(false, true, bm, xa, xs, W, H, H, K, *sc, mt, top_k, MoeAct{}, sc->down_buf, H, L);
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
      const MoeTaskPlan plan = mxfp4_bf16_plan(pass, M, W.n_experts, rc);
      // the rows in bf16: as moe_gate_up wrote them (act_bf16), else staged here
      const bf16* xa = act_bf16 ? act_bf16 + size_t(r0) * top_k * K : sc->bf16_a;
      if (!act_bf16) moe_mxfp4_bf16_stage(act + size_t(r0) * top_k * ld_act, ld_act, K, M, sc->bf16_a, L);
      if (rc != rows || !tiles_serve(grouped, moe_task_plan_code(plan), rc))
        group_tasks(ec, M, W.n_experts, plan, sc, st);
      for (int k = 0; k < plan.n; ++k) {
        const MoeScratch sk = class_view(*sc, plan, k);
        if (pass)
          moe_mxfp4_bf16_pass(false, true, plan.tok[k], xa, W, H, H, K, sk, plan.cap[k], top_k, MoeAct{},
                              sc->down_buf, H, L);
        else
          moe_mxfp4_bf16_mma(false, true, plan.tok[k], xa, W, H, H, K, sk, plan.cap[k], top_k, MoeAct{}, sc->down_buf,
                             H, L);
      }
      weighted_sum(r0, rc, ec);
    }
    return sum_norm;
  }
  if (W.packed() && pass && W.blk.dtype == FLYX_DT_GGML_MXFP4 && W.blk.q8 && !act_bf16) {  // as moe_gate_up
    const bool has_down = sc && sc->down_buf && sc->tasks && sc->pairs && sc->q8_a && sc->q8_d &&
                          W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
    if (!has_down)
      throw std::runtime_error("moe_down: 8-bit inputs on MXFP4 experts in a pass with the MoE scratch alone");
    const int chunk = std::max(1, sc->chunk_rows);
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      if (sc->stage_elems < size_t(M) * size_t(K)) throw std::runtime_error("moe_down: 8-bit rows past the scratch");
      const int* ec = eidx + size_t(r0) * top_k;
      // the rows in 8 bits: as moe_gate_up staged them (act8), else staged here
      const int8_t* xa = act8 ? reinterpret_cast<const int8_t*>(act8 + act8_values(r0, top_k, K)) : sc->q8_a;
      const float* xs =
          act8 ? reinterpret_cast<const float*>(act8 + act8_scales(rows, r0, top_k, K, sizeof(float))) : sc->q8_d;
      if (!act8) moe_stage_q8(act + size_t(r0) * top_k * ld_act, ld_act, K, M, *sc, false, st);
      const int bm = moe_mxfp4_q8_pass_rows(M, W.n_experts, false);
      if (rc != rows || !tiles_serve(grouped, bm, rc)) group_tasks(ec, M, W.n_experts, bm, sc, st);
      moe_mxfp4_q8_pass(false, true, bm, xa, xs, W, H, H, K, *sc, max_work_tiles(M, W.n_experts, bm), top_k,
                        MoeAct{}, sc->down_buf, H, L);
      weighted_sum(r0, rc, ec);
    }
    return sum_norm;
  }
  if (W.packed()) {
    blocks_init();
    const MoeBlockOps* ops = moe_block_ops(W.blk.dtype);
    if (!ops) throw std::runtime_error("moe_down: unsupported GGML block dtype " + std::to_string(W.blk.dtype));
    const bool has_sc =
        sc && sc->tasks && sc->pairs && sc->down_buf && W.n_experts <= sc->max_experts && top_k <= sc->max_top_k;
    const int chunk = has_sc ? std::max(1, sc->chunk_rows) : rows;
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0);
      const float* ac = act + size_t(r0) * top_k * ld_act;
      const int* ec = eidx + size_t(r0) * top_k;
      const float* ewc = ew + size_t(r0) * top_k;
      float* oc = out + size_t(r0) * ld_out;
      const int M = rc * top_k;
      const bool can_q8 = W.blk.q8 && sc && sc->q8_a && sc->down_buf && sc->stage_elems >= size_t(M) * size_t(K);
      if (can_q8) moe_stage_q8(ac, ld_act, K, M, *sc, ops->mins, st);
      const int mma_rows = can_q8 && has_sc ? moe_mma_rows(rc, M, W.n_experts, K) : 0;
      int mt = 0;
      if (rc > 1 && has_sc) {
        const int bm = mma_rows ? mma_rows : 4;
        mt = max_work_tiles(M, W.n_experts, bm);
        if (rc != rows || !tiles_serve(grouped, bm, rc)) group_tasks(ec, M, W.n_experts, bm, sc, st);
      }
      const bool wrote_buf = ops->down(ac, ld_act, W, ec, ewc, rc, top_k, H, K, oc, ld_out, accumulate, sc, mt,
                                       mma_rows, moe_dp4a_cfg(opts(L), W.blk.dtype, rc, false), st, bias);
      if (wrote_buf)
        k_moe_weighted_sum<<<dim3(ceil_div(H, 256), rc), 256, 0, st>>>(sc->down_buf, ewc, top_k, H, oc, ld_out,
                                                                       int(accumulate), ec, bias);
    }
    return false;
  }
  if (W.q) {
    if (K % 128 == 0)
      launch_nvfp4_down<128>(act, ld_act, W, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, act_bf16,
                             grouped, bias);
    else if (K % 64 == 0)
      launch_nvfp4_down<64>(act, ld_act, W, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, act_bf16,
                            grouped, bias);
    else
      throw std::runtime_error("moe_down: NVFP4 requires K multiple of 64 (got " + std::to_string(K) + ")");
    return false;
  }
  const bool tiled = rows > 1 && sc && sc->tasks && sc->pairs && sc->down_buf && W.n_experts <= sc->max_experts &&
                     top_k <= sc->max_top_k;
  if (!tiled) {
    k_moe_bf16_down_decode<<<dim3(ceil_div(H, kMoeWarps * kBf16RowCols), rows), 32 * kMoeWarps, 0, st>>>(
        act, ld_act, W.w, W.rs, H, K, eidx, ew, top_k, out, ld_out, int(accumulate), bias);
    return false;
  }
  const int chunk = std::max(1, sc->chunk_rows);
  if (pass && moe_bf16_pass_takes(K) && sc->bf16_a &&
      sc->stage_elems >= size_t(std::min(rows, chunk)) * size_t(top_k) * size_t(K)) {  // as moe_gate_up's
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const int rc = std::min(chunk, rows - r0), M = rc * top_k;
      const int* ec = eidx + size_t(r0) * top_k;
      rows_to_bf16(act + size_t(r0) * top_k * ld_act, ld_act, M, K, sc->bf16_a, st);
      if (rc != rows || !tiles_serve(grouped, kMoeBf16PassRows, rc))
        group_tasks(ec, M, W.n_experts, kMoeBf16PassRows, sc, st);
      moe_bf16_pass(true, sc->bf16_a, W, H, K, *sc, max_work_tiles(M, W.n_experts, kMoeBf16PassRows), top_k,
                    sc->down_buf, H, L);
      k_moe_weighted_sum<<<dim3(ceil_div(H, 256), rc), 256, 0, st>>>(sc->down_buf, ew + size_t(r0) * top_k, top_k, H,
                                                                     out + size_t(r0) * ld_out, ld_out, int(accumulate),
                                                                     ec, bias);
    }
    return false;
  }
  for (int r0 = 0; r0 < rows; r0 += chunk) {
    const int rc = std::min(chunk, rows - r0);
    const int M = rc * top_k;
    const int mt = max_work_tiles(M, W.n_experts, 8);
    if (rc != rows || !tiles_serve(grouped, 8, rc)) group_tasks(eidx + size_t(r0) * top_k, M, W.n_experts, 8, sc, st);
    const dim3 grid(ceil_div(H, kMoeWarps * kBf16DownCols), mt);
    k_moe_bf16_grouped<false, true><<<grid, 32 * kMoeWarps, 0, st>>>(
        act + size_t(r0) * top_k * ld_act, ld_act, W.w, W.rs, H, H, K, sc->tasks, sc->n_tasks, sc->pairs, top_k,
                     MoeAct{}, sc->down_buf, H);
    k_moe_weighted_sum<<<dim3(ceil_div(H, 256), rc), 256, 0, st>>>(sc->down_buf, ew + size_t(r0) * top_k, top_k, H,
                                                                   out + size_t(r0) * ld_out, ld_out, int(accumulate),
                                                                   eidx + size_t(r0) * top_k, bias);
  }
  return false;
}
}  // namespace

void moe_down(const float* act, int ld_act, const ExpertMat& W, const int* eidx, const float* ew, int rows, int top_k,
              int H, int K, float* out, int ld_out, bool accumulate, const MoeScratch* sc, const Launch& L,
              const bf16* act_bf16, int grouped, const float* bias, const uint8_t* act8, NextNorm then) {
  if (!moe_down_rows(act, ld_act, W, eidx, ew, rows, top_k, H, K, out, ld_out, accumulate, sc, L, act_bf16, grouped,
                     bias, act8, then) &&
      then.w)
    rmsnorm_split(out, ld_out, then.w, then.offset, then.eps, rows, H, L, true);
}

}  // namespace flyx::cuda
