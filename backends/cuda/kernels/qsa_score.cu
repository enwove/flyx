// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// An indexer's scores of the cached groups (QSA, DSA: launchers/qsa.cuh): a warp a row, a lane octet a group for a
// chain at 128 dims, or the tensor cores for a prompt pass.

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/indexer_fp8.h"
#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/qsa.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/qsa_keys.cuh"

namespace flyx::cuda {
namespace {

constexpr int kScoreWarps = 8;

template <int E, int PREC>
__device__ __forceinline__ void load_materialized_key(const IndexCache& cache, int g, int dim, float (&k)[E]) {
  const int lane = threadIdx.x & 31;
  if (dim == 32 * E) {
    if constexpr (PREC == kIndexFp32) {
      const float* kp = static_cast<const float*>(cache.groups) + size_t(g) * dim + lane * E;
      if constexpr (E == 4) {
        const float4 v = *reinterpret_cast<const float4*>(kp);
        k[0] = v.x;
        k[1] = v.y;
        k[2] = v.z;
        k[3] = v.w;
      } else if constexpr (E == 8) {
        const float4 v0 = *reinterpret_cast<const float4*>(kp);
        const float4 v1 = *reinterpret_cast<const float4*>(kp + 4);
        k[0] = v0.x;
        k[1] = v0.y;
        k[2] = v0.z;
        k[3] = v0.w;
        k[4] = v1.x;
        k[5] = v1.y;
        k[6] = v1.z;
        k[7] = v1.w;
      } else if constexpr (E == 2) {
        const float2 v = *reinterpret_cast<const float2*>(kp);
        k[0] = v.x;
        k[1] = v.y;
      } else {
        k[0] = kp[0];
      }
    } else if constexpr (PREC == kIndexFp16) {
      const kv16* kp = static_cast<const kv16*>(cache.groups) + size_t(g) * dim + lane * E;
      if constexpr (E == 4) {
        const uint2 v = *reinterpret_cast<const uint2*>(kp);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        k[0] = f0.x;
        k[1] = f0.y;
        k[2] = f1.x;
        k[3] = f1.y;
      } else if constexpr (E == 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(kp);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        k[0] = f0.x;
        k[1] = f0.y;
        k[2] = f1.x;
        k[3] = f1.y;
        k[4] = f2.x;
        k[5] = f2.y;
        k[6] = f3.x;
        k[7] = f3.y;
      } else if constexpr (E == 2) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(kp));
        k[0] = f0.x;
        k[1] = f0.y;
      } else {
        k[0] = __half2float(kp[0]);
      }
    } else {
      const uint8_t* kp = static_cast<const uint8_t*>(cache.groups) + size_t(g) * dim + lane * E;
      const float sc = cache.group_scales[g];
      if constexpr (E == 4) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(kp);
        e4m3x4_to_float(w, k);
#pragma unroll
        for (int e = 0; e < 4; ++e) k[e] *= sc;
      } else if constexpr (E == 8) {
        const uint2 w = *reinterpret_cast<const uint2*>(kp);
        e4m3x4_to_float(w.x, k);
        e4m3x4_to_float(w.y, k + 4);
#pragma unroll
        for (int e = 0; e < 8; ++e) k[e] *= sc;
      } else {
#pragma unroll
        for (int e = 0; e < E; ++e) k[e] = e4m3_to_float(kp[e]) * sc;
      }
    }
  } else {
    if constexpr (PREC == kIndexFp32) {
      const float* kp = static_cast<const float*>(cache.groups) + size_t(g) * dim;
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const int d = lane + 32 * e;
        k[e] = d < dim ? kp[d] : 0.f;
      }
    } else if constexpr (PREC == kIndexFp16) {
      const kv16* kp = static_cast<const kv16*>(cache.groups) + size_t(g) * dim;
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const int d = lane + 32 * e;
        k[e] = d < dim ? __half2float(kp[d]) : 0.f;
      }
    } else {
      const uint8_t* kp = static_cast<const uint8_t*>(cache.groups) + size_t(g) * dim;
      const float sc = cache.group_scales[g];
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const int d = lane + 32 * e;
        k[e] = d < dim ? e4m3_to_float(kp[d]) * sc : 0.f;
      }
    }
  }
}

// A lane's query values of one head for its key dims, read from the block's query rows as k_score_groups_vec stores
// them (qs_store): contiguous dims (d = lane * E + e) in float4 / float2 words, E = 8 as two halves of 128 floats so
// that each float4 read covers consecutive words; other dims (d = lane + 32 * e) as the row holds them, 0 past `dim`.
template <int E, bool CONTIG>
__device__ __forceinline__ void load_query_lane(const float* qh, int dim, int lane, float (&q)[E]) {
  if constexpr (CONTIG) {
    if constexpr (E == 8) {
      const float4 q0 = *reinterpret_cast<const float4*>(qh + lane * 4);
      const float4 q1 = *reinterpret_cast<const float4*>(qh + 128 + lane * 4);
      q[0] = q0.x, q[1] = q0.y, q[2] = q0.z, q[3] = q0.w;
      q[4] = q1.x, q[5] = q1.y, q[6] = q1.z, q[7] = q1.w;
    } else if constexpr (E == 4) {
      const float4 v = *reinterpret_cast<const float4*>(qh + lane * 4);
      q[0] = v.x, q[1] = v.y, q[2] = v.z, q[3] = v.w;
    } else if constexpr (E == 2) {
      const float2 v = *reinterpret_cast<const float2*>(qh + lane * 2);
      q[0] = v.x, q[1] = v.y;
    } else {
      q[0] = qh[lane];
    }
  } else {
#pragma unroll
    for (int e = 0; e < E; ++e) q[e] = lane + 32 * e < dim ? qh[lane + 32 * e] : 0.f;
  }
}

// Where element d of a head's query sits in the block's copy (load_query_lane reads it back).
template <int E, bool CONTIG>
__device__ __forceinline__ int qs_store(int d) {
  if constexpr (CONTIG && E == 8) return (d & 4) * 32 + (d >> 3) * 4 + (d & 3);
  else return d;
}

// A lane's part of one head's dot product: its dims' products summed in this expression's order, which nvcc contracts
// to the same fused multiply-adds wherever it is written, so that every group and row scores the same bits.
template <int E, bool CONTIG>
__device__ __forceinline__ float lane_dot(const float (&k)[E], const float (&q)[E], int dim, int lane) {
  float dot = 0.f;
  if constexpr (CONTIG) {
    if constexpr (E == 4) {
      dot = k[0] * q[0] + k[1] * q[1] + k[2] * q[2] + k[3] * q[3];
    } else if constexpr (E == 8) {
      dot = k[0] * q[0] + k[1] * q[1] + k[2] * q[2] + k[3] * q[3] + k[4] * q[4] + k[5] * q[5] + k[6] * q[6] +
            k[7] * q[7];
    } else {
#pragma unroll
      for (int e = 0; e < E; ++e) dot += k[e] * q[e];
    }
  } else {
#pragma unroll
    for (int e = 0; e < E; ++e)
      if (lane + 32 * e < dim) dot += k[e] * q[e];
  }
  return dot;
}

// warp_sum of four values at once: every addition warp_sum makes for one value (the pair of partial sums at lanes
// l and l ^ o, for o = 16, 8, 4, 2, 1), the same bits, in 6 shuffles instead of 20.  The first two levels trade
// values between halves (lanes with bit 4 keep values 2, 3; then bit 3 picks the odd one), so lane l ends with the
// sum of value l >> 3.
__device__ __forceinline__ float warp_sum4(const float (&v)[4], int lane) {
  const bool hi16 = lane & 16;
  float a0 = hi16 ? v[2] : v[0], a1 = hi16 ? v[3] : v[1];
  const float s0 = hi16 ? v[0] : v[2], s1 = hi16 ? v[1] : v[3];
  a0 += __shfl_xor_sync(0xffffffffu, s0, 16);
  a1 += __shfl_xor_sync(0xffffffffu, s1, 16);
  const bool hi8 = lane & 8;
  float b = hi8 ? a1 : a0;
  b += __shfl_xor_sync(0xffffffffu, hi8 ? a0 : a1, 8);
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) b += __shfl_xor_sync(0xffffffffu, b, o);
  return b;
}

// One group's score of one row, a warp: ReLU of each head's dot product (lane parts, then warp_sum), the heads' sum
// in head order, over sqrt(dim).  DSA: each head's ReLU times its weight w_row[h] (w_scale's product),
// fmaf'd into the sum in head order, nothing after.
template <int E, bool CONTIG, bool DSA = false>
__device__ __forceinline__ float score_one_vec(const SparseIndex& ix, const float* q_row, const float (&k)[E], int lane,
                                               float inv_sqrt_dim, const float* w_row = nullptr) {
  float score = 0.f;
  for (int h = 0; h < ix.heads; ++h) {
    float q[E];
    load_query_lane<E, CONTIG>(q_row + h * ix.dim, ix.dim, lane, q);
    const float relu = fmaxf(0.f, warp_sum(lane_dot<E, CONTIG>(k, q, ix.dim, lane)));
    if constexpr (DSA) score = __fmaf_rn(w_row[h], relu, score);
    else score += relu;
  }
  if constexpr (DSA) return score;
  else return score * inv_sqrt_dim;
}

// Groups a warp of k_score_groups_vec scores together (its keys loaded at once, each query read once for all of
// them, their sums reduced together by warp_sum4).
constexpr int kScoreUnroll = 4;
constexpr int kScoreBlockGroups = kScoreWarps * kScoreUnroll;

// DSA: groups of one position, each head's ReLU times the row's head weight in `ws` ([rows][heads], w_scale's
// products) fmaf'd into the score in head order (score_one_vec's DSA sum); a tree's positions past those cached read
// from the raw ring (dsa_raw_key_warp).
template <int E, int PREC, bool CONTIG, bool DSA = false>
__device__ __forceinline__ void score_groups_vec_body(const SparseIndex& ix, const float* qs, IndexCache cache,
                                                      int first, int rows, float* scores, int stride, int base,
                                                      const TreeRows* tree, int seen, float* wb, float inv_sqrt_dim,
                                                      const double* rope, const float* ws = nullptr) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, width = ix.heads * ix.dim;
  const bool in_tree = tree_on(tree);
  const int committed = in_tree ? (base / ix.group) : seen;
  for (int g0 = blockIdx.x * kScoreBlockGroups; g0 < seen; g0 += gridDim.x * kScoreBlockGroups) {
    // The warp's groups g0 + warp + kScoreWarps * u: at each u, the block's warps take consecutive groups.
    const int g_lo = g0 + warp;
    float k[kScoreUnroll][E];
#pragma unroll
    for (int u = 0; u < kScoreUnroll; ++u) {
      const int g = g_lo + kScoreWarps * u;
      if (g < committed && g < seen) {
        load_materialized_key<E, PREC>(cache, g, ix.dim, k[u]);
      } else {
#pragma unroll
        for (int e = 0; e < E; ++e) k[u][e] = 0.f;
      }
    }
    // Lane l holds (after warp_sum4) the sum of group u = l >> 3; lanes 0, 8, 16, 24 write a group each.
    const int g_mine = g_lo + kScoreWarps * (lane >> 3);
    for (int rr = 0; rr < rows; ++rr) {
      const int n = (base + tree_depth(tree, first + rr) + 1) / ix.group;
      if (n <= ix.keep || g_lo >= n) continue;
      const float* q_row = qs + size_t(rr) * width;
      float score = 0.f;
#pragma unroll 2
      for (int h = 0; h < ix.heads; ++h) {
        float q[E];
        load_query_lane<E, CONTIG>(q_row + h * ix.dim, ix.dim, lane, q);
        float dot[kScoreUnroll];
#pragma unroll
        for (int u = 0; u < kScoreUnroll; ++u) dot[u] = lane_dot<E, CONTIG>(k[u], q, ix.dim, lane);
        const float relu = fmaxf(0.f, warp_sum4(dot, lane));
        if constexpr (DSA) score = __fmaf_rn(ws[rr * ix.heads + h], relu, score);
        else score += relu;
      }
      if (!(lane & 7) && g_mine < n && g_mine < committed)
        scores[size_t(rr) * stride + g_mine] = DSA ? score : score * inv_sqrt_dim;
    }
    if (!in_tree) continue;
    // A tree's groups past those materialized: each row's key from its own path (compute_group_key_warp), rounded as
    // the cache would hold it.
#pragma unroll 1
    for (int u = 0; u < kScoreUnroll; ++u) {
      const int g = g_lo + kScoreWarps * u;
      if (g < committed || g >= seen) continue;
      for (int rr = 0; rr < rows; ++rr) {
        const int r = first + rr, n = (base + tree_depth(tree, r) + 1) / ix.group;
        if (n <= ix.keep || g >= n) continue;
        float kt[E], kr[E];
        if constexpr (DSA) dsa_raw_key_warp<E, true>(ix, cache, tree, r, base, g, kt);
        else compute_group_key_warp<E, true>(ix, cache, tree, r, base, g, wb, rope, kt);
        round_group_key_warp<E, PREC>(ix.dim, kt);
        if constexpr (CONTIG) {
#pragma unroll
          for (int e = 0; e < E; ++e) wb[lane + 32 * e] = kt[e];
          __syncwarp();
#pragma unroll
          for (int e = 0; e < E; ++e) kr[e] = wb[lane * E + e];
          __syncwarp();
        } else {
#pragma unroll
          for (int e = 0; e < E; ++e) kr[e] = kt[e];
        }
        const float score =
            score_one_vec<E, CONTIG, DSA>(ix, qs + size_t(rr) * width, kr, lane, inv_sqrt_dim,
                                          DSA ? ws + rr * ix.heads : nullptr);
        if (!lane) scores[size_t(rr) * stride + g] = score;
      }
    }
  }
}

// Narrow passes and rounds: a warp scores kScoreUnroll groups for every row at once against the block's copy of the
// rows' queries (each lane its dims' float32 products, warp_sum4's sums: the same bits for any row count, grid or
// tree).  The grid strides over runs of kScoreBlockGroups groups; a block with none returns before reading queries.
// Three blocks an SM without spills, two at E = 8 (its four keys take 32 registers a lane).  DSA also
// stages the rows' head weights times w_scale (after the tree's key exchange), and scores every pass with it.
template <int E, int PREC, bool DSA = false>
__global__ void __launch_bounds__(kScoreWarps * 32, E == 8 ? 2 : 3)
    k_score_groups_vec(SparseIndex ix, const float* proj, IndexCache cache, int first, int rows, float* scores,
                       int stride, const DevParams* p, const TreeRows* tree, const double* rope) {
  pdl_wait();
  pdl_trigger();
  extern __shared__ float sh[];
  const int width = ix.heads * ix.dim, base = p->position;
  int seen = 0;
  for (int rr = 0; rr < rows; ++rr) {
    const int n = (base + tree_depth(tree, first + rr) + 1) / ix.group;
    if (n > ix.keep) seen = max(seen, n);
  }
  if (int(blockIdx.x) * kScoreBlockGroups >= seen) return;
  const float inv_sqrt_dim = rsqrtf(float(ix.dim));
  const bool contiguous = (ix.dim == 32 * E);
  float* qs = sh;
  float* wb = sh + size_t(rows) * width + size_t(threadIdx.x >> 5) * ix.dim;
  for (int i = threadIdx.x; i < rows * width; i += blockDim.x) {
    const int rr = i / width, c = i - rr * width, h = c / ix.dim, d = c - h * ix.dim;
    const int at = h * ix.dim + (contiguous ? qs_store<E, true>(d) : d);
    qs[size_t(rr) * width + at] = proj[size_t(first + rr) * (ix.heads + 1) * ix.dim + c];
  }
  float* ws = nullptr;
  if constexpr (DSA) {
    ws = sh + size_t(rows) * width + (tree ? size_t(kScoreWarps) * ix.dim : 0);
    for (int i = threadIdx.x; i < rows * ix.heads; i += blockDim.x) {
      const int rr = i / ix.heads, h = i - rr * ix.heads;
      ws[i] = __fmul_rn(ix.w[size_t(first + rr) * ix.ldw + h], ix.w_scale);
    }
  }
  __syncthreads();
  if (contiguous)
    score_groups_vec_body<E, PREC, true, DSA>(ix, qs, cache, first, rows, scores, stride, base, tree, seen, wb,
                                              inv_sqrt_dim, rope, ws);
  else
    score_groups_vec_body<E, PREC, false, DSA>(ix, qs, cache, first, rows, scores, stride, base, tree, seen, wb,
                                               inv_sqrt_dim, rope, ws);
}

// ---- A chain's scores at 128 dims, an octet of lanes a group (k_score_groups_oct) ----
// k_score_groups_vec's lane l takes dims [4 l, 4 l + 4) of a 128-dim key (E = 4, contiguous): lane_dot's products,
// then warp_sum adds the 32 lane parts over lane bits 4, 3, 2, 1 and 0 in turn.  Here octet member m (lane & 7) holds
// the parts l = m + 8 i (i = 0 .. 3; l's bits 4 and 3 are i's bits 1 and 0) of a group's key and adds them itself over
// bits 4 and 3 (pairs i, i + 2; then i, i + 1); the octet adds over bits 2, 1 and 0 by shuffles.  Each sum is one
// warp_sum makes, of the same two values, so a score keeps k_score_groups_vec's bits whatever the row count, grid or
// launch.  A lane holds four groups' keys (its octet's groups o, o + 4, o + 8 and o + 12 of its warp's 16), converted
// once for every row and head, so that each query value it reads from shared memory serves four groups; the octet adds
// their four sums over its bits as warp_sum4 does over the warp's (4 shuffles, not 12).  DSA: the same dot products,
// each head's ReLU fmaf'd with the row's head weight into the score in head order, as k_score_groups_vec's DSA
// instance does, so a DSA score keeps that kernel's bits too; its lanes hold eight groups (G = 8: groups o + 4 j,
// j = 0 .. 7, of the warp's 32), each query value serving eight, and the octet's member m ends with group j = m's sum
// (7 shuffles for eight groups).
constexpr int kOctWarps = 8;

// An octet member's words of its G groups' keys (j = 0 .. G - 1: groups g + 4 j, those before `seen`), parts
// l = m + 8 i as cache.prec holds them (load_materialized_key's E = 4 values), and their float32 values.
template <int PREC, int G = 4>
struct OctKeyWords;
template <int G>
struct OctKeyWords<kIndexFp8, G> {
  uint32_t w[G][4] = {};
  float sc[G] = {};
  __device__ __forceinline__ void load(const IndexCache& c, int g, int seen, int m) {
#pragma unroll
    for (int j = 0; j < G; ++j) {
      if (g + 4 * j >= seen) continue;
      const uint8_t* kp = static_cast<const uint8_t*>(c.groups) + size_t(g + 4 * j) * 128 + 4 * m;
#pragma unroll
      for (int i = 0; i < 4; ++i) w[j][i] = *reinterpret_cast<const uint32_t*>(kp + 32 * i);
      sc[j] = c.group_scales[g + 4 * j];
    }
  }
  __device__ __forceinline__ void values(float (&k)[G][4][4]) const {
#pragma unroll
    for (int j = 0; j < G; ++j)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        e4m3x4_to_float(w[j][i], k[j][i]);
#pragma unroll
        for (int e = 0; e < 4; ++e) k[j][i][e] *= sc[j];
      }
  }
};
template <int G>
struct OctKeyWords<kIndexFp16, G> {
  uint2 w[G][4] = {};
  __device__ __forceinline__ void load(const IndexCache& c, int g, int seen, int m) {
#pragma unroll
    for (int j = 0; j < G; ++j) {
      if (g + 4 * j >= seen) continue;
      const kv16* kp = static_cast<const kv16*>(c.groups) + size_t(g + 4 * j) * 128 + 4 * m;
#pragma unroll
      for (int i = 0; i < 4; ++i) w[j][i] = *reinterpret_cast<const uint2*>(kp + 32 * i);
    }
  }
  __device__ __forceinline__ void values(float (&k)[G][4][4]) const {
#pragma unroll
    for (int j = 0; j < G; ++j)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&w[j][i].x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&w[j][i].y));
        k[j][i][0] = f0.x, k[j][i][1] = f0.y, k[j][i][2] = f1.x, k[j][i][3] = f1.y;
      }
  }
};
template <int G>
struct OctKeyWords<kIndexFp32, G> {
  float4 w[G][4] = {};
  __device__ __forceinline__ void load(const IndexCache& c, int g, int seen, int m) {
#pragma unroll
    for (int j = 0; j < G; ++j) {
      if (g + 4 * j >= seen) continue;
      const float* kp = static_cast<const float*>(c.groups) + size_t(g + 4 * j) * 128 + 4 * m;
#pragma unroll
      for (int i = 0; i < 4; ++i) w[j][i] = *reinterpret_cast<const float4*>(kp + 32 * i);
    }
  }
  __device__ __forceinline__ void values(float (&k)[G][4][4]) const {
#pragma unroll
    for (int j = 0; j < G; ++j)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        k[j][i][0] = w[j][i].x, k[j][i][1] = w[j][i].y, k[j][i][2] = w[j][i].z, k[j][i][3] = w[j][i].w;
  }
};

// One head's dot products of the lane's four groups, warp_sum's bits: `q` the head's query at the member's parts.
// Member m ends with group j = (m >> 1) & 3's (m's bit 2 is j's bit 1, its bit 1 j's bit 0): at bit 2 each lane keeps
// two groups' sums and gives its partner the other two, at bit 1 it keeps one of the two, at bit 0 the pair adds it.
__device__ __forceinline__ float oct_head_dots(const float (&k)[4][4][4], const float (&q)[4][4], int m) {
  float s[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float part[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) part[i] = lane_dot<4, true>(k[j][i], q[i], 128, 0);
    s[j] = (part[0] + part[2]) + (part[1] + part[3]);
  }
  const bool hi4 = m & 4, hi2 = m & 2;
  float a0 = hi4 ? s[2] : s[0], a1 = hi4 ? s[3] : s[1];
  a0 += __shfl_xor_sync(0xffffffffu, hi4 ? s[0] : s[2], 4);
  a1 += __shfl_xor_sync(0xffffffffu, hi4 ? s[1] : s[3], 4);
  float b = hi2 ? a1 : a0;
  b += __shfl_xor_sync(0xffffffffu, hi2 ? a0 : a1, 2);
  b += __shfl_xor_sync(0xffffffffu, b, 1);
  return b;
}

// The same for eight groups (j = 0 .. 7): at bit 2 a lane keeps the four groups whose j has m's bit 2 and gives its
// partner the other four, at bit 1 two of those, at bit 0 one, so member m ends with group j = m's sum.
__device__ __forceinline__ float oct8_head_dots(const float (&k)[8][4][4], const float (&q)[4][4], int m) {
  float s[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float part[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) part[i] = lane_dot<4, true>(k[j][i], q[i], 128, 0);
    s[j] = (part[0] + part[2]) + (part[1] + part[3]);
  }
  const bool hi4 = m & 4, hi2 = m & 2, hi1 = m & 1;
  float a[4], b[2];
#pragma unroll
  for (int t = 0; t < 4; ++t)
    a[t] = (hi4 ? s[4 + t] : s[t]) + __shfl_xor_sync(0xffffffffu, hi4 ? s[t] : s[4 + t], 4);
#pragma unroll
  for (int t = 0; t < 2; ++t)
    b[t] = (hi2 ? a[2 + t] : a[t]) + __shfl_xor_sync(0xffffffffu, hi2 ? a[t] : a[2 + t], 2);
  return (hi1 ? b[1] : b[0]) + __shfl_xor_sync(0xffffffffu, hi1 ? b[0] : b[1], 1);
}

// A chain's rows [first, first + rows) against the groups materialized (no tree), H heads of 128 dims: the block's
// copy of the rows' queries (and with DSA their head weights), its warps 4 G groups each at a time over runs of
// oct_block_groups(G) (the grid strides over them).  A warp loads the FP8 words of its next groups while it scores
// these; binary16 and float32 keys, two and four times as many registers, load at the start of their run.
__host__ __device__ constexpr int oct_block_groups(int G) { return 4 * G * kOctWarps; }
template <int PREC, int H, bool DSA = false, int G = 4>
__global__ void __launch_bounds__(kOctWarps * 32, G == 8 ? 1 : 2)
    k_score_groups_oct(SparseIndex ix, const float* proj, IndexCache cache, int first, int rows, float* scores,
                       int stride, const DevParams* p) {
  constexpr int D = 128, W = H * D, kBlockGroups = oct_block_groups(G);
  constexpr int kHeadUnroll = G == 8 ? 4 : 2;  // heads' dot products in flight at once
  constexpr bool kAhead = PREC == kIndexFp8;
  static_assert(G == 4 || (G == 8 && !kAhead), "k_score_groups_oct: four groups a lane, or eight of 16 or 32 bits");
  pdl_wait();
  pdl_trigger();
  extern __shared__ float4 oct_qs[];
  const int base = p->position;
  int seen = 0;
  for (int rr = 0; rr < rows; ++rr) {
    const int n = (base + first + rr + 1) / ix.group;
    if (n > ix.keep) seen = max(seen, n);
  }
  if (int(blockIdx.x) * kBlockGroups >= seen) return;
  for (int i = threadIdx.x; i < rows * (W / 4); i += blockDim.x) {
    const int rr = i / (W / 4), c = i - rr * (W / 4);
    oct_qs[i] = reinterpret_cast<const float4*>(proj + size_t(first + rr) * (H + 1) * D)[c];
  }
  float* const ws = reinterpret_cast<float*>(oct_qs + rows * (W / 4));  // DSA: w times w_scale, as the vector kernel's
  if constexpr (DSA) {
    for (int i = threadIdx.x; i < rows * H; i += blockDim.x) {
      const int rr = i / H, h = i - rr * H;
      ws[i] = __fmul_rn(ix.w[size_t(first + rr) * ix.ldw + h], ix.w_scale);
    }
  }
  __syncthreads();
  const float* qs = reinterpret_cast<const float*>(oct_qs);
  const int lane = threadIdx.x & 31, m = lane & 7, j = G == 8 ? m : m >> 1, warp = threadIdx.x >> 5;
  const float inv_sqrt_dim = rsqrtf(float(ix.dim));  // k_score_groups_vec's instruction, not a folded constant
  const int step = int(gridDim.x) * kBlockGroups;
  int g0 = int(blockIdx.x) * kBlockGroups;
  OctKeyWords<PREC, G> words;
  if constexpr (kAhead) words.load(cache, g0 + warp * 4 * G + (lane >> 3), seen, m);
  for (; g0 < seen; g0 += step) {
    const int g_lo = g0 + warp * 4 * G, g = g_lo + (lane >> 3);  // the lane's groups g + 4 j
    if constexpr (!kAhead) words.load(cache, g, seen, m);
    float k[G][4][4];
    words.values(k);
    if constexpr (kAhead) {
      if (g0 + step < seen) words.load(cache, g + step, seen, m);
    }
    for (int rr = 0; rr < rows; ++rr) {
      const int n = (base + first + rr + 1) / ix.group;
      if (n <= ix.keep || g_lo >= n) continue;
      const float* qm = qs + rr * W + 4 * m;
      float score = 0.f;  // group g + 4 j's
#pragma unroll(kHeadUnroll)
      for (int h = 0; h < H; ++h) {
        float q[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float4 v = *reinterpret_cast<const float4*>(qm + h * D + 32 * i);
          q[i][0] = v.x, q[i][1] = v.y, q[i][2] = v.z, q[i][3] = v.w;
        }
        float dots;
        if constexpr (G == 8) dots = oct8_head_dots(k, q, m);
        else dots = oct_head_dots(k, q, m);
        if constexpr (DSA) score = __fmaf_rn(ws[rr * H + h], fmaxf(0.f, dots), score);
        else score += fmaxf(0.f, dots);
      }
      if ((G == 8 || !(m & 1)) && g + 4 * j < n)
        scores[size_t(rr) * stride + g + 4 * j] = DSA ? score : score * inv_sqrt_dim;
    }
  }
}

// Bytes of k_score_groups_tc's query staging: `parts` binary16 copies of `vectors` query vectors' `dims` (padded by 8).
constexpr size_t score_tc_q_bytes(int parts, int vectors, int dims) {
  return size_t(parts) * vectors * (dims + 8) * sizeof(kv16);
}

// k_score_groups_tc's tiles and shared memory, for the kernel and its launcher: WARPS warps a block, 16 query vectors
// (rows x heads) a warp.
template <int D, int H, int PREC, int WARPS>
struct ScoreTcShape {
  static constexpr int kThreads = 32 * WARPS;
  static constexpr int kVectors = 16 * WARPS;
  static constexpr int kParts = PREC == kIndexFp32 ? 2 : 1;
  static constexpr int kKd = D / 16;
  static constexpr int kRowsPerWarp = 16 / H;
  static constexpr int kBmRows = WARPS * kRowsPerWarp;
  static constexpr int kBn = (D == 256) ? (kParts == 2 ? 16 : 32) : (kParts == 2 ? 32 : 64);
  static constexpr int kLd = D + 8;
  static constexpr size_t kKBytes = size_t(2) * kParts * kBn * kLd * sizeof(kv16);
  static constexpr size_t kScaleBytes = PREC == kIndexFp8 ? size_t(2) * kBn * sizeof(float) : 0;
  // The queries are staged kQc dims at a time, every part at once, in no more shared memory than the K tiles take.
  static constexpr int kQc = score_tc_q_bytes(kParts, kVectors, D) <= kKBytes       ? D
                             : score_tc_q_bytes(kParts, kVectors, D / 2) <= kKBytes ? D / 2
                                                                                    : D / 4;
  static constexpr size_t kSmem = kKBytes + kScaleBytes;
  static_assert(score_tc_q_bytes(kParts, kVectors, kQc) <= kKBytes && kQc % 16 == 0 && D % kQc == 0);
};

// Tensor Core MMA score_groups for wide prefill (!tree, D in {32, 64, 128, 256}, H in {1, 2, 4, 8}).
// Each warp computes 16 rows of Q (ROWS_PER_WARP = 16 / H query rows x H heads) x BN groups via mma.m16n8k16,
// then fuses ReLU + cross-head warp shuffle sum + rsqrt(D) in registers with zero shared memory for the epilogue.
// PARTS = 2 splits FP32 Q and K into high + low binary16 parts (22+ bits mantissa, <1e-6 error vs FP32);
// PARTS = 1 is used for FP16/FP8 materialized keys (where K is already exact in 1 binary16 part).
// A block takes the 16 WARPS query vectors of BM_ROWS rows (blockIdx.y) and a contiguous run of their K tiles (an
// even share of ceil(seen / BN) over gridDim.x): it reads its queries from global memory once, every part at once
// (float4), for the whole run, and the blocks sharing blockIdx.x read the same K tiles at about the same time (L2).
// The next tile is read while the MMAs run on this one (FP32 and FP8 keys into registers, written to the other buffer
// as binary16 after the MMAs; FP16 keys by cp.async), one barrier a tile.  A score's bits do not depend on the grid,
// the run or the row count: every one is the same MMAs over kd = 0 .. KD - 1 into the same accumulators.  The 8-warp
// instances ask for 2 blocks an SM; the others name no minimum (0), as a minimum of 1 lets the compiler take more
// registers than it does with none.
template <int D, int H, int PREC, int WARPS>
__global__ void __launch_bounds__(32 * WARPS, WARPS == 8 ? 2 : 0)
    k_score_groups_tc(SparseIndex ix, const float* __restrict__ proj, IndexCache cache, int first, int rows,
                      float* __restrict__ scores, int stride, const DevParams* p) {
  using S = ScoreTcShape<D, H, PREC, WARPS>;
  constexpr int THREADS = S::kThreads;
  static_assert(D % 32 == 0 && (H == 1 || H == 2 || H == 4 || H == 8));
  constexpr int PARTS = S::kParts;
  constexpr int KD = S::kKd;
  constexpr int ROWS_PER_WARP = S::kRowsPerWarp;
  constexpr int BM_ROWS = S::kBmRows;
  constexpr int BN = S::kBn;
  constexpr int NT = BN / 8;
  constexpr int LD = S::kLd;
  constexpr int QC = S::kQc;
  static_assert(KD % 2 == 0, "B fragments are read two kd at a time (ldmatrix_x4) but at D = 64");

  const int base = p->position;
  const int r_tile = blockIdx.y * BM_ROWS;
  if (r_tile >= rows) return;
  const int nr_tile = min(BM_ROWS, rows - r_tile);
  int seen = 0;
  for (int rr = 0; rr < nr_tile; ++rr) {
    const int n = (base + first + r_tile + rr + 1) / ix.group;
    if (n > ix.keep) seen = max(seen, n);
  }
  if (!seen) return;
  const int total_tiles = (seen + BN - 1) / BN;
  const int t_lo = int(int64_t(blockIdx.x) * total_tiles / gridDim.x);
  const int t_hi = int(int64_t(blockIdx.x + 1) * total_tiles / gridDim.x);
  if (t_lo >= t_hi) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g_lane = lane >> 2, t_lane = lane & 3;
  const float inv_sqrt_d = rsqrtf(float(D));

  // Dynamic shared memory: the queries' staging first, then the double-buffered K tiles (and FP8 scales).
  extern __shared__ float4 sm_f4[];
  unsigned char* sm_raw = reinterpret_cast<unsigned char*>(sm_f4);
  auto Ks = reinterpret_cast<kv16 (*)[PARTS][BN][LD]>(sm_raw);
  float(*Sc)[BN] = reinterpret_cast<float(*)[BN]>(sm_raw + S::kKBytes);

  // FP16 keys: cp.async straight into a buffer (zeros past `seen`).
  auto copy_fp16 = [&](int g0, int buf) {
    const kv16* src_base = static_cast<const kv16*>(cache.groups);
    for (int i = tid; i < BN * (D / 8); i += THREADS) {
      const int r = i / (D / 8), c = 8 * (i % (D / 8));
      const int g = g0 + r;
      const bool ok = g < seen;
      cp_async16(&Ks[buf][0][r][c], src_base + size_t(ok ? g : 0) * D + c, ok);
    }
    cp_async_commit();
  };

  // FP32 keys: a tile's float4s are read into registers (fetch_fp32) before the MMAs of the tile ahead of it and
  // written to the other buffer as high and low binary16 parts (store_fp32) after them: the same kv16_of high part and
  // nearest binary16 of the exact remainder, and zeros past `seen`.
  constexpr int kFp32Loads = PREC == kIndexFp32 ? BN * (D / 4) / THREADS : 1;
  static_assert(PREC != kIndexFp32 || BN * (D / 4) % THREADS == 0);
  float4 fp32_raw[kFp32Loads];
  auto fetch_fp32 = [&](int g0) {
    const float* src_base = static_cast<const float*>(cache.groups);
#pragma unroll
    for (int v = 0; v < kFp32Loads; ++v) {
      const int i = tid + THREADS * v, r = i / (D / 4), c = 4 * (i % (D / 4)), g = g0 + r;
      fp32_raw[v] = g < seen ? *reinterpret_cast<const float4*>(src_base + size_t(g) * D + c)
                             : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  };
  auto store_fp32 = [&](int buf) {
#pragma unroll
    for (int v = 0; v < kFp32Loads; ++v) {
      const int i = tid + THREADS * v, r = i / (D / 4), c = 4 * (i % (D / 4));
      const float4 x = fp32_raw[v];
      const __half h0 = kv16_of(x.x), h1 = kv16_of(x.y), h2 = kv16_of(x.z), h3 = kv16_of(x.w);
      *reinterpret_cast<uint2*>(&Ks[buf][0][r][c]) = make_uint2(pack_halves(h0, h1), pack_halves(h2, h3));
      const __half l0 = __float2half_rn(__fsub_rn(x.x, __half2float(h0)));
      const __half l1 = __float2half_rn(__fsub_rn(x.y, __half2float(h1)));
      const __half l2 = __float2half_rn(__fsub_rn(x.z, __half2float(h2)));
      const __half l3 = __float2half_rn(__fsub_rn(x.w, __half2float(h3)));
      *reinterpret_cast<uint2*>(&Ks[buf][PARTS - 1][r][c]) = make_uint2(pack_halves(l0, l1), pack_halves(l2, l3));
    }
  };

  // FP8 keys: the same register prefetch of a tile's e4m3 bytes and scales (fetch_fp8), written as binary16
  // (store_fp8) with the same e4m3x4_to_f16bits conversion and zeros past `seen`.
  constexpr int kFp8Loads = PREC == kIndexFp8 ? BN * (D / 8) / THREADS : 1;
  static_assert(PREC != kIndexFp8 || BN * (D / 8) % THREADS == 0);
  uint2 fp8_raw[kFp8Loads];
  float fp8_scale = 0.f;
  auto fetch_fp8 = [&](int g0) {
    const uint8_t* src_base = static_cast<const uint8_t*>(cache.groups);
#pragma unroll
    for (int v = 0; v < kFp8Loads; ++v) {
      const int i = tid + THREADS * v, r = i / (D / 8), c = 8 * (i % (D / 8)), g = g0 + r;
      fp8_raw[v] = g < seen ? *reinterpret_cast<const uint2*>(src_base + size_t(g) * D + c) : make_uint2(0u, 0u);
    }
    if (tid < BN) fp8_scale = g0 + tid < seen ? cache.group_scales[g0 + tid] : 0.f;
  };
  auto store_fp8 = [&](int g0, int buf) {
#pragma unroll
    for (int v = 0; v < kFp8Loads; ++v) {
      const int i = tid + THREADS * v, r = i / (D / 8), c = 8 * (i % (D / 8));
      uint4 out_h = make_uint4(0, 0, 0, 0);
      if (g0 + r < seen) {
        uint32_t hw[4];
        e4m3x4_to_f16bits(fp8_raw[v].x, hw);
        e4m3x4_to_f16bits(fp8_raw[v].y, hw + 2);
        out_h = make_uint4(hw[0], hw[1], hw[2], hw[3]);
      }
      *reinterpret_cast<uint4*>(&Ks[buf][0][r][c]) = out_h;
    }
    if (tid < BN) Sc[buf][tid] = fp8_scale;
  };

  // The first tile's keys are on their way while the queries are staged.
  if constexpr (PREC == kIndexFp32) fetch_fp32(t_lo * BN);
  else if constexpr (PREC == kIndexFp8) fetch_fp8(t_lo * BN);

  // Stage the block's query vectors (BM_ROWS x H) through shared memory into warp MMA A registers, QC dims at a
  // time: one float4 read of each 4 dims gives every part (kv16_of high part, nearest binary16 of the remainder).
  uint32_t aq_hi[KD][4];
  uint32_t aq_lo[PARTS == 2 ? KD : 1][4];
  {
    auto Qs = reinterpret_cast<kv16 (*)[S::kVectors][QC + 8]>(sm_raw);
    const bool q_vec4 = (reinterpret_cast<uintptr_t>(proj) & 15) == 0;
#pragma unroll
    for (int c0 = 0; c0 < D; c0 += QC) {
#pragma unroll 4
      for (int i = tid; i < S::kVectors * (QC / 4); i += THREADS) {
        const int qr = i / (QC / 4), c = 4 * (i % (QC / 4));
        const int lr = r_tile + qr / H, h = qr % H;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (lr < rows) {
          const float* src = proj + (size_t(first + lr) * (H + 1) + h) * D + c0 + c;
          if (q_vec4) {
            v = *reinterpret_cast<const float4*>(src);
          } else {
            const float2 a = *reinterpret_cast<const float2*>(src), b = *reinterpret_cast<const float2*>(src + 2);
            v = make_float4(a.x, a.y, b.x, b.y);
          }
        }
        const __half h0 = kv16_of(v.x), h1 = kv16_of(v.y), h2 = kv16_of(v.z), h3 = kv16_of(v.w);
        *reinterpret_cast<uint2*>(&Qs[0][qr][c]) = make_uint2(pack_halves(h0, h1), pack_halves(h2, h3));
        if constexpr (PARTS == 2) {
          const __half l0 = __float2half_rn(__fsub_rn(v.x, __half2float(h0)));
          const __half l1 = __float2half_rn(__fsub_rn(v.y, __half2float(h1)));
          const __half l2 = __float2half_rn(__fsub_rn(v.z, __half2float(h2)));
          const __half l3 = __float2half_rn(__fsub_rn(v.w, __half2float(h3)));
          *reinterpret_cast<uint2*>(&Qs[1][qr][c]) = make_uint2(pack_halves(l0, l1), pack_halves(l2, l3));
        }
      }
      __syncthreads();
#pragma unroll
      for (int kq = 0; kq < QC / 16; ++kq) {
        const int kd = c0 / 16 + kq;
        ldmatrix_x4(aq_hi[kd], &Qs[0][warp * 16 + (lane & 15)][16 * kq + (lane >> 4) * 8]);
        if constexpr (PARTS == 2) ldmatrix_x4(aq_lo[kd], &Qs[1][warp * 16 + (lane & 15)][16 * kq + (lane >> 4) * 8]);
      }
      __syncthreads();  // the staging is the K buffers' memory (and the next chunk's)
    }
  }

  if constexpr (PREC == kIndexFp16) copy_fp16(t_lo * BN, 0);
  else if constexpr (PREC == kIndexFp32) store_fp32(0);
  else store_fp8(t_lo * BN, 0);

  // This thread's score rows (an owner lane of each head group) and how many groups each row scores (0: none).
  const int lr0 = r_tile + warp * ROWS_PER_WARP + g_lane / H;
  const int lr1 = lr0 + ROWS_PER_WARP / 2;
  const bool owner = (g_lane & (H - 1)) == 0;
  int lim0 = 0, lim1 = 0;
  if (owner && lr0 < rows) {
    const int nr0 = (base + first + lr0 + 1) / ix.group;
    if (nr0 > ix.keep) lim0 = nr0;
  }
  if (owner && lr1 < rows) {
    const int nr1 = (base + first + lr1 + 1) / ix.group;
    if (nr1 > ix.keep) lim1 = nr1;
  }
  float* const out0 = scores + size_t(lim0 ? lr0 : 0) * stride;
  float* const out1 = scores + size_t(lim1 ? lr1 : 0) * stride;
  // A score pair's column is even: one 8-byte store where every row starts 8-byte aligned.
  const bool pairs = (stride & 1) == 0 && (reinterpret_cast<uintptr_t>(scores) & 7) == 0;
  auto put = [&](float* out, int lim, int col, float a, float b) {
    if (pairs && col + 1 < lim) {
      *reinterpret_cast<float2*>(out + col) = make_float2(a * inv_sqrt_d, b * inv_sqrt_d);
    } else {
      if (col < lim) out[col] = a * inv_sqrt_d;
      if (col + 1 < lim) out[col + 1] = b * inv_sqrt_d;
    }
  };

  int buf = 0;
  for (int tile = t_lo; tile < t_hi; ++tile) {
    const bool has_next = tile + 1 < t_hi;
    if constexpr (PREC == kIndexFp16) cp_async_wait<0>();
    // Publishes this tile's buffer; every thread is done with the other one (the tile before), which the next tile's
    // keys go to from here.
    __syncthreads();
    if (has_next) {
      if constexpr (PREC == kIndexFp16) copy_fp16((tile + 1) * BN, buf ^ 1);
      else if constexpr (PREC == kIndexFp32) fetch_fp32((tile + 1) * BN);
      else fetch_fp8((tile + 1) * BN);
    }

    float c_hi[NT][4];
    float c_lo[PARTS == 2 ? NT : 1][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      c_hi[nt][0] = c_hi[nt][1] = c_hi[nt][2] = c_hi[nt][3] = 0.f;
      if constexpr (PARTS == 2) c_lo[nt][0] = c_lo[nt][1] = c_lo[nt][2] = c_lo[nt][3] = 0.f;
    }
    // Each accumulator takes its MMAs in kd order, the low parts' as (hi x lo, lo x hi) at each kd.  Two kd's B
    // fragments a read (matrices kd low, kd high, kd + 1 low, kd + 1 high), but at D = 64, where one kd a read keeps
    // FP32 keys' prefetch at 116 registers and 4 blocks an SM (134 and 3 with pairs; D = 32 and FP8 at D = 64 the
    // same either way, a spill at D = 32 with single reads).
    if constexpr (D == 64) {
#pragma unroll
      for (int kd = 0; kd < KD; ++kd) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          uint32_t bk_hi[2];
          ldmatrix_x2(bk_hi, &Ks[buf][0][8 * nt + (lane & 7)][16 * kd + ((lane >> 3) & 1) * 8]);
          mma_f16(c_hi[nt], aq_hi[kd], bk_hi);
          if constexpr (PARTS == 2) {
            uint32_t bk_lo[2];
            ldmatrix_x2(bk_lo, &Ks[buf][1][8 * nt + (lane & 7)][16 * kd + ((lane >> 3) & 1) * 8]);
            mma_f16(c_lo[nt], aq_hi[kd], bk_lo);
            mma_f16(c_lo[nt], aq_lo[kd], bk_hi);
          }
        }
      }
    } else {
#pragma unroll
      for (int kd = 0; kd < KD; kd += 2) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          uint32_t bk_hi[4];
          ldmatrix_x4(bk_hi, &Ks[buf][0][8 * nt + (lane & 7)][16 * kd + (lane >> 3) * 8]);
          if constexpr (PARTS == 2) {
            uint32_t bk_lo[4];
            ldmatrix_x4(bk_lo, &Ks[buf][1][8 * nt + (lane & 7)][16 * kd + (lane >> 3) * 8]);
            mma_f16(c_hi[nt], aq_hi[kd], bk_hi);
            mma_f16(c_lo[nt], aq_hi[kd], bk_lo);
            mma_f16(c_lo[nt], aq_lo[kd], bk_hi);
            mma_f16(c_hi[nt], aq_hi[kd + 1], bk_hi + 2);
            mma_f16(c_lo[nt], aq_hi[kd + 1], bk_lo + 2);
            mma_f16(c_lo[nt], aq_lo[kd + 1], bk_hi + 2);
          } else {
            mma_f16(c_hi[nt], aq_hi[kd], bk_hi);
            mma_f16(c_hi[nt], aq_hi[kd + 1], bk_hi + 2);
          }
        }
      }
    }

    // Fused epilogue: combine parts, apply FP8 key scale, ReLU, sum across H heads via warp shuffles, scale by rsqrt(D).
    const int g0 = tile * BN;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int col0 = g0 + 8 * nt + 2 * t_lane;
      float sc0 = 1.f, sc1 = 1.f;
      if constexpr (PREC == kIndexFp8) {
        sc0 = Sc[buf][8 * nt + 2 * t_lane];
        sc1 = Sc[buf][8 * nt + 2 * t_lane + 1];
      }
      float s0 = c_hi[nt][0], s1 = c_hi[nt][1], s2 = c_hi[nt][2], s3 = c_hi[nt][3];
      if constexpr (PARTS == 2) {
        s0 += c_lo[nt][0];
        s1 += c_lo[nt][1];
        s2 += c_lo[nt][2];
        s3 += c_lo[nt][3];
      }
      s0 *= sc0;
      s1 *= sc1;
      s2 *= sc0;
      s3 *= sc1;
      s0 = fmaxf(0.f, s0);
      s1 = fmaxf(0.f, s1);
      s2 = fmaxf(0.f, s2);
      s3 = fmaxf(0.f, s3);
      if constexpr (H >= 2) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, 4);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 4);
        s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
        s3 += __shfl_xor_sync(0xffffffffu, s3, 4);
      }
      if constexpr (H >= 4) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
        s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
        s3 += __shfl_xor_sync(0xffffffffu, s3, 8);
      }
      if constexpr (H == 8) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
        s2 += __shfl_xor_sync(0xffffffffu, s2, 16);
        s3 += __shfl_xor_sync(0xffffffffu, s3, 16);
      }
      put(out0, lim0, col0, s0, s1);
      put(out1, lim1, col0, s2, s3);
    }

    // The other buffer was last read by the tile before, which every thread finished before this tile's barrier;
    // the next tile's barrier publishes it.
    if (has_next) {
      if constexpr (PREC == kIndexFp32) store_fp32(buf ^ 1);
      else if constexpr (PREC == kIndexFp8) store_fp8((tile + 1) * BN, buf ^ 1);
    }
    buf ^= 1;
  }
}

// A call of qsa_score_groups, as its launchers hand it on.
struct ScoreCall {
  const SparseIndex& ix;
  const float* proj;
  const IndexCache& cache;
  const QsaRows& rows;
  float* scores;
  int stride;
  const Launch& L;
};

template <int D, int H, int PREC>
void launch_score_tc_parts(const ScoreCall& c) {
  // 8 warps a block where one binary16 part of the queries and keys leaves registers for 2 blocks an SM (D <= 128):
  // a K tile converted once for twice the rows, 16 warps an SM to keep the tensor cores busy; else 4.
  constexpr int kWarps = (PREC != kIndexFp32 && D <= 128) ? 8 : 4;
  using S = ScoreTcShape<D, H, PREC, kWarps>;
  static ResidentCache resident;
  const int gy = ceil_div(c.rows.n, S::kBmRows);
  // About two waves of resident blocks over the grid, each row block's tiles split into gx contiguous runs (the
  // kernel splits ceil(seen / BN), at most ceil(stride / BN) tiles): every block stages its queries once for a run of
  // tiles, and gy blocks read each tile.
  const int two_waves = 2 * resident.get(k_score_groups_tc<D, H, PREC, kWarps>, S::kThreads, S::kSmem);
  const int gx = std::clamp(ceil_div(two_waves, gy), 1, std::max(1, ceil_div(c.stride, S::kBn)));
  k_score_groups_tc<D, H, PREC, kWarps><<<dim3(gx, gy), S::kThreads, S::kSmem, c.L.st>>>(
      c.ix, c.proj, c.cache, c.rows.first, c.rows.n, c.scores, c.stride, c.rows.p);
}

// Whether the tensor cores score this indexer's prompt passes.
bool score_tc_takes(const SparseIndex& ix) {
  if (!kEveryIndex) return ix.dim == 128 && ix.heads == 4;
  return (ix.dim == 32 || ix.dim == 64 || ix.dim == 128 || ix.dim == 256) &&
         (ix.heads == 1 || ix.heads == 2 || ix.heads == 4 || ix.heads == 8);
}

// run(H): the heads of the indexer, in an instance of its own.
template <class Run>
void with_index_heads(int heads, Run run) {
  if constexpr (kEveryIndex) {
    if (heads == 1) return run(std::integral_constant<int, 1>{});
    if (heads == 2) return run(std::integral_constant<int, 2>{});
    if (heads == 8) return run(std::integral_constant<int, 8>{});
  }
  run(std::integral_constant<int, 4>{});
}

// run(PREC): the precision of the cached keys, in an instance of its own.
template <bool DSA, class Run>
void with_index_prec(int prec, Run run) {
  if constexpr (index_prec_compiled(kIndexFp32, DSA)) {
    if (prec == kIndexFp32) return run(std::integral_constant<int, kIndexFp32>{});
  }
  if constexpr (index_prec_compiled(kIndexFp16, DSA)) {
    if (prec == kIndexFp16) return run(std::integral_constant<int, kIndexFp16>{});
  }
  if constexpr (index_prec_compiled(kIndexFp8, DSA)) {
    if (prec == kIndexFp8) return run(std::integral_constant<int, kIndexFp8>{});
  }
  throw std::logic_error("flyx-cuda: an indexer's keys in a precision this build has no kernels for");
}

template <int D>
void launch_score_tc(const ScoreCall& c) {
  with_index_heads(c.ix.heads, [&](auto h) {
    with_index_prec<false>(c.cache.prec, [&](auto prec) {
      launch_score_tc_parts<D, decltype(h)::value, decltype(prec)::value>(c);
    });
  });
}

constexpr size_t kVecSharedCap = 48 << 10;
constexpr size_t kOct8SharedCap = 96 << 10;  // G = 8: a block an SM, so its rows' queries may take its shared memory

// A chain's rows (no tree) at 128 dims and 1, 2, 4 or 8 heads on k_score_groups_oct (k_score_groups_vec's bits; proj
// on 16 bytes): launches of as many rows as the block's copy of their queries (DSA: and head weights) takes, every
// block resident.
bool score_oct_takes(const ScoreCall& c) {
  return !c.rows.tree && c.ix.dim == 128 && reinterpret_cast<uintptr_t>(c.proj) % 16 == 0 &&
         (c.ix.heads == 4 || ((kEveryIndex || c.ix.mode == FLYX_INDEX_DSA) &&
                              (c.ix.heads == 1 || c.ix.heads == 2 || c.ix.heads == 8)));
}
template <int PREC, int H, bool DSA = false, int G = 4>
void launch_score_oct(const ScoreCall& c) {
  static ResidentCache resident;
  constexpr size_t kCap = G == 8 ? kOct8SharedCap : kVecSharedCap;
  if constexpr (kCap > (48 << 10)) {
    static const bool smem_set = set_dynamic_smem(k_score_groups_oct<PREC, H, DSA, G>, kCap);
    if (!smem_set) throw std::runtime_error("k_score_groups_oct: its shared memory");
  }
  const size_t row_bytes = size_t(H) * (128 + (DSA ? 1 : 0)) * sizeof(float);
  const int max_sub = std::max(1, int(kCap / row_bytes));
  for (int at = 0; at < c.rows.n; at += max_sub) {
    const int n = std::min(max_sub, c.rows.n - at);
    const size_t shared = size_t(n) * row_bytes;
    const int blocks = std::max(1, std::min(ceil_div(c.stride, oct_block_groups(G)),
                                            resident.get(k_score_groups_oct<PREC, H, DSA, G>, kOctWarps * 32, shared)));
    launch_dependent_smem(k_score_groups_oct<PREC, H, DSA, G>, dim3(blocks), dim3(kOctWarps * 32), shared, c.L, c.ix,
                          c.proj, c.cache, c.rows.first + at, n, c.scores + size_t(at) * c.stride, c.stride, c.rows.p);
  }
}

template <int E, int PREC, bool DSA>
void launch_score_vec(const ScoreCall& c) {
  static ResidentCache resident;
  const SparseIndex& ix = c.ix;
  // A row's queries, and with DSA its head weights.
  const size_t row_bytes = (size_t(ix.heads) * ix.dim + (DSA ? ix.heads : 0)) * sizeof(float);
  // A tree's groups past those materialized need a warp's key exchange (compute_group_key_warp); a chain's none.
  const size_t wb_bytes = c.rows.tree ? size_t(kScoreWarps) * ix.dim * sizeof(float) : 0;
  const int max_sub = std::max(1, int((kVecSharedCap - wb_bytes) / row_bytes));
  const double* rope = rope_table(ix.theta, ix.rot, ix.rope.yarn);  // a tree's keys past those materialized
  for (int at = 0; at < c.rows.n; at += max_sub) {
    const int n = std::min(max_sub, c.rows.n - at);
    const size_t shared = size_t(n) * row_bytes + wb_bytes;
    // Every block resident (each copies the rows' queries once), at most one a run of kScoreBlockGroups groups.
    const int blocks = std::max(1, std::min(ceil_div(c.stride, kScoreBlockGroups),
                                            resident.get(k_score_groups_vec<E, PREC, DSA>, kScoreWarps * 32, shared)));
    launch_dependent_smem(k_score_groups_vec<E, PREC, DSA>, dim3(blocks), dim3(kScoreWarps * 32), shared, c.L, ix,
                          c.proj, c.cache, c.rows.first + at, n, c.scores + size_t(at) * c.stride, c.stride, c.rows.p,
                          c.rows.tree, rope);
  }
}

// The rows in float32, a row's scores the same in a prompt pass, a round and alone: a chain at 128 dims on
// k_score_groups_oct (DSA: of binary16 or float32 keys, eight groups an octet), else k_score_groups_vec.
template <int PREC, bool DSA>
void launch_score_f32(const ScoreCall& c) {
  if constexpr (!DSA || PREC != kIndexFp8) {
    if (score_oct_takes(c)) {
      if constexpr (DSA) {
        if (c.ix.heads == 1) return launch_score_oct<PREC, 1, true, 8>(c);
        if (c.ix.heads == 2) return launch_score_oct<PREC, 2, true, 8>(c);
        if (c.ix.heads == 8) return launch_score_oct<PREC, 8, true, 8>(c);
        return launch_score_oct<PREC, 4, true, 8>(c);
      } else {
        return with_index_heads(c.ix.heads, [&](auto h) { launch_score_oct<PREC, decltype(h)::value>(c); });
      }
    }
  }
  with_index_lane(c.ix.dim, [&](auto e) { launch_score_vec<decltype(e)::value, PREC, DSA>(c); });
}

}  // namespace

void qsa_score_groups(const SparseIndex& ix, const float* proj, const IndexCache& cache, const QsaRows& rows,
                      float* scores, int stride, const Launch& L, bool tensor_cores) {
  if (rows.n <= 0) return;
  const ScoreCall c{ix, proj, cache, rows, scores, stride, L};
  if (ix.mode == FLYX_INDEX_DSA) {
    if (dsa_fp8_takes(ix, proj, cache, rows.tree, tensor_cores, L))
      return dsa_fp8_scores(ix, proj, cache, rows, scores, stride, L.st);
    return with_index_prec<true>(cache.prec, [&](auto prec) { launch_score_f32<decltype(prec)::value, true>(c); });
  }
  if (!tensor_cores || rows.tree || !score_tc_takes(ix))
    return with_index_prec<false>(cache.prec, [&](auto prec) { launch_score_f32<decltype(prec)::value, false>(c); });
  if constexpr (kEveryIndex) {
    if (ix.dim == 32) return launch_score_tc<32>(c);
    if (ix.dim == 64) return launch_score_tc<64>(c);
    if (ix.dim == 256) return launch_score_tc<256>(c);
  }
  launch_score_tc<128>(c);
}

}  // namespace flyx::cuda
