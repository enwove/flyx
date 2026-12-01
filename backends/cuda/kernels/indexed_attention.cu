// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// QSA (Query-Selected Attention): materialized group_keys indexer cache, Tensor Core & vectorized scoring,
// 1-stage / 2-stage radix selection, and GQA-grouped decode (Split-K) + prefill (Tensor Core) selected attention,
// reading a QSA cache's cells where its K/V is in host memory (qsa_cache.cu: group_to_slot, its spill cells, the ring).

#include <algorithm>
#include <climits>
#include <cstdint>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/kernels.cuh"

namespace flyx::cuda {
namespace {

constexpr int kScoreWarps = 8;
constexpr int kMatWarps = 8;
constexpr int kQsaDecWarps = 4;
constexpr int kSelectThreads = 1024;
constexpr int kSelectStage1Threads = 512;
constexpr float kQsaPScale = 16384.f;
constexpr int kQsaQueryTop = 14;

__device__ __forceinline__ int axis(int pair, MRoPE rope) {
  if (rope.interleaved) {
    if (pair % 3 == 1 && pair < 3 * rope.sec[1]) return 1;
    if (pair % 3 == 2 && pair < 3 * rope.sec[2]) return 2;
    return 0;
  }
  return pair < rope.sec[0] ? 0 : pair < rope.sec[0] + rope.sec[1] ? 1 : 2;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

__device__ float prepare_query(float raw, float* sh, SparseIndex ix, const float* weights, const int* coords) {
  const int d = threadIdx.x;
  const float scale = rsqrtf(block_sum(raw * raw) / ix.dim + ix.eps);
  const float v = d < ix.dim ? raw * scale * (ix.offset + weights[d]) : 0.f;
  sh[d] = v;
  __syncthreads();
  if (d >= ix.rot) return v;
  const int half = ix.rot / 2, i = d % half;
  float c, s;
  rope_cs(coords[axis(i, ix.rope)], i, ix.rot, ix.theta, &c, &s);
  return d < half ? v * c - sh[i + half] * s : v * c + sh[i] * s;
}

// Compute a group's pooled, normalized, rotated key in one warp (lane owns d = lane + 32 * e), using `wb` (dim floats
// of shared memory) for the rotary exchange.  Used identically by single-row write_index fusion, multi-row
// materialize_groups, tree compact_index, and tree-crossing score_groups so every path yields bit-identical keys.
template <int E, bool TREE>
__device__ void compute_group_key_warp(const SparseIndex& ix, const IndexCache& cache, const TreeRows* tree, int r,
                                       int base, int g, float* wb, float (&k)[E]) {
  const int lane = threadIdx.x & 31;
  const int raw_w = ix.dim + 3;
  float sum[E] = {};
  int coords[3] = {0, 0, 0};
  for (int j = 0; j < ix.group; ++j) {
    const int pos = TREE ? tree_slot(tree, r, base, g * ix.group + j) : (g * ix.group + j);
    const int slot = pos % cache.raw_ring;
    const float* key = cache.raw + size_t(slot) * raw_w;
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const int d = lane + 32 * e;
      if (d < ix.dim) sum[e] += key[d];
    }
    if (j == 0) {
      for (int a = 0; a < 3; ++a) coords[a] = __float_as_int(key[ix.dim + a]);
    }
  }
  float squares = 0.f;
#pragma unroll
  for (int e = 0; e < E; ++e) {
    sum[e] /= ix.group;
    squares += sum[e] * sum[e];
  }
  const float scale = rsqrtf(warp_sum(squares) / ix.dim + ix.eps);
#pragma unroll
  for (int e = 0; e < E; ++e) {
    const int d = lane + 32 * e;
    k[e] = d < ix.dim ? sum[e] * scale * (ix.offset + ix.kn[d]) : 0.f;
    if (d < ix.dim) wb[d] = k[e];
  }
  __syncwarp();
  const int half = ix.rot / 2;
#pragma unroll
  for (int e = 0; e < E; ++e) {
    const int d = lane + 32 * e;
    if (d >= ix.rot) continue;
    const int i = d % half;
    float c, s;
    rope_cs(coords[axis(i, ix.rope)], i, ix.rot, ix.theta, &c, &s);
    k[e] = d < half ? k[e] * c - wb[i + half] * s : k[e] * c + wb[i] * s;
  }
  __syncwarp();
}

// Store a warp's computed group key `k[E]` (d = lane + 32 * e) into cache.groups[g] at cache.prec.
template <int E>
__device__ void store_group_key_warp(const IndexCache& cache, int g, int dim, const float (&k)[E]) {
  const int lane = threadIdx.x & 31;
  if (cache.prec == kIndexFp32) {
    float* dst = static_cast<float*>(cache.groups) + size_t(g) * dim;
#pragma unroll
    for (int e = 0; e < E; ++e)
      if (lane + 32 * e < dim) dst[lane + 32 * e] = k[e];
  } else if (cache.prec == kIndexFp16) {
    kv16* dst = static_cast<kv16*>(cache.groups) + size_t(g) * dim;
#pragma unroll
    for (int e = 0; e < E; ++e)
      if (lane + 32 * e < dim) dst[lane + 32 * e] = kv16_of(k[e]);
  } else {
    float amax = 0.f;
#pragma unroll
    for (int e = 0; e < E; ++e)
      if (lane + 32 * e < dim) amax = fmaxf(amax, fabsf(k[e]));
    amax = warp_max(amax);
    const float sc = amax / 448.f;
    uint8_t* dst = static_cast<uint8_t*>(cache.groups) + size_t(g) * dim;
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const int d = lane + 32 * e;
      if (d < dim) dst[d] = sc > 0.f ? uint8_t(__nv_cvt_float_to_fp8(k[e] / sc, __NV_SATFINITE, __NV_E4M3)) : 0;
    }
    if (!lane) cache.group_scales[g] = sc;
  }
}

// Apply the exact cache.prec rounding in registers for tree-crossing groups so trees match materialized keys bit for bit.
template <int E, int PREC>
__device__ void round_group_key_warp(int dim, float (&k)[E]) {
  if constexpr (PREC == kIndexFp16) {
#pragma unroll
    for (int e = 0; e < E; ++e) k[e] = __half2float(kv16_of(k[e]));
  } else if constexpr (PREC == kIndexFp8) {
    const int lane = threadIdx.x & 31;
    float amax = 0.f;
#pragma unroll
    for (int e = 0; e < E; ++e)
      if (lane + 32 * e < dim) amax = fmaxf(amax, fabsf(k[e]));
    amax = warp_max(amax);
    const float sc = amax / 448.f;
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const int d = lane + 32 * e;
      if (d < dim) {
        const uint8_t c = sc > 0.f ? uint8_t(__nv_cvt_float_to_fp8(k[e] / sc, __NV_SATFINITE, __NV_E4M3)) : 0;
        k[e] = e4m3_to_float(c) * sc;
      }
    }
  }
}

// ---- Stage 1: write_index + materialize_groups + compact_index ---------------------------------------

template <int E>
__global__ void k_write_index(SparseIndex ix, float* proj, IndexCache cache, int row_off, const DevParams* p,
                              const TreeRows* tree, bool fuse_single) {
  extern __shared__ float sh[];
  const int r = row_off + int(blockIdx.y), h = blockIdx.x, d = threadIdx.x;
  float* src = proj + (size_t(r) * (ix.heads + 1) + h) * ix.dim;
  const int base = p->position;
  const int pos = base + tree_depth(tree, r) + p->rope_delta;
  int coords[3];
  for (int a = 0; a < 3; ++a) coords[a] = ix.rope.pos_3d ? ix.rope.pos_3d[3 * r + a] : pos;
  if (h == ix.heads) {
    const int slot = (base + r) % cache.raw_ring;
    float* dst = cache.raw + size_t(slot) * (ix.dim + 3);
    if (d < ix.dim) dst[d] = src[d];
    if (d < 3) dst[ix.dim + d] = __int_as_float(coords[d]);
    if (fuse_single && !tree_on(tree) && (base + 1) % ix.group == 0) {
      __syncthreads();
      const int g = base / ix.group;
      if (threadIdx.x < 32 && g < cache.max_groups) {
        float k[E];
        compute_group_key_warp<E, false>(ix, cache, nullptr, 0, base, g, sh, k);
        store_group_key_warp<E>(cache, g, ix.dim, k);
      }
    }
  } else {
    const float v = prepare_query(d < ix.dim ? src[d] : 0.f, sh, ix, ix.qn, coords);
    if (d < ix.dim) src[d] = v;
  }
}

template <int E>
__global__ void __launch_bounds__(kMatWarps * 32)
    k_materialize_groups(SparseIndex ix, IndexCache cache, int row_off, int rows, const DevParams* p,
                         const TreeRows* tree) {
  if (tree_on(tree)) return;
  extern __shared__ float sh[];
  const int base = p->position + row_off;
  const int g_first = base / ix.group;
  const int g_end = min((base + rows) / ix.group, cache.max_groups);
  const int wid = blockIdx.x * kMatWarps + (threadIdx.x >> 5);
  const int g = g_first + wid;
  if (g >= g_end) return;
  float* wb = sh + size_t(threadIdx.x >> 5) * ix.dim;
  float k[E];
  compute_group_key_warp<E, false>(ix, cache, nullptr, 0, base, g, wb, k);
  store_group_key_warp<E>(cache, g, ix.dim, k);
}

template <int E>
__global__ void __launch_bounds__(kMatWarps * 32)
    k_compact_and_materialize(SparseIndex ix, IndexCache cache, const DevParams* p, const TreeRows* tree) {
  if (!tree_on(tree) || p->noop) return;
  extern __shared__ float sh[];
  const int start = p->start;
  const int width = ix.dim + 3;
  for (int d = threadIdx.x; d < width; d += blockDim.x) {
    for (int i = 0; i <= tree->n_taken; ++i) {
      const int dst_slot = (start + i) % cache.raw_ring;
      const int src_slot = (start + tree->taken[i]) % cache.raw_ring;
      cache.raw[size_t(dst_slot) * width + d] = cache.raw[size_t(src_slot) * width + d];
    }
  }
  __syncthreads();
  const int g_first = start / ix.group;
  const int g_end = min((start + tree->n_taken + 1) / ix.group, cache.max_groups);
  const int warp = threadIdx.x >> 5;
  float* wb = sh + size_t(warp) * ix.dim;
  for (int g = g_first + warp; g < g_end; g += kMatWarps) {
    float k[E];
    compute_group_key_warp<E, false>(ix, cache, nullptr, 0, start, g, wb, k);
    store_group_key_warp<E>(cache, g, ix.dim, k);
  }
}

// ---- Stage 2A: score_groups (Vectorized FP32 narrow/decode + Tensor Core MMA prefill) -----------------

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

template <int E>
__device__ __forceinline__ float score_dot_vec(const SparseIndex& ix, const float* q, const float (&k)[E]) {
  const int lane = threadIdx.x & 31;
  const bool contiguous = (ix.dim == 32 * E);
  float score = 0.f;
  for (int h = 0; h < ix.heads; ++h) {
    float dot = 0.f;
    const float* qh = q + h * ix.dim;
    if (contiguous) {
      if constexpr (E == 4) {
        const float4 qv = *reinterpret_cast<const float4*>(qh + lane * 4);
        dot = k[0] * qv.x + k[1] * qv.y + k[2] * qv.z + k[3] * qv.w;
      } else if constexpr (E == 8) {
        const float4 q0 = *reinterpret_cast<const float4*>(qh + lane * 8);
        const float4 q1 = *reinterpret_cast<const float4*>(qh + lane * 8 + 4);
        dot = k[0] * q0.x + k[1] * q0.y + k[2] * q0.z + k[3] * q0.w + k[4] * q1.x + k[5] * q1.y + k[6] * q1.z +
              k[7] * q1.w;
      } else {
#pragma unroll
        for (int e = 0; e < E; ++e) dot += k[e] * qh[lane * E + e];
      }
    } else {
#pragma unroll
      for (int e = 0; e < E; ++e)
        if (lane + 32 * e < ix.dim) dot += k[e] * qh[lane + 32 * e];
    }
    score += fmaxf(0.f, warp_sum(dot));
  }
  return score * rsqrtf(float(ix.dim));
}

template <int E, int PREC>
__global__ void __launch_bounds__(kScoreWarps * 32)
    k_score_groups_vec(SparseIndex ix, const float* proj, IndexCache cache, int first, int rows, float* scores,
                       int stride, const DevParams* p, const TreeRows* tree) {
  extern __shared__ float sh[];
  const int width = ix.heads * ix.dim, base = p->position;
  int seen = 0;
  for (int rr = 0; rr < rows; ++rr) {
    const int n = (base + tree_depth(tree, first + rr) + 1) / ix.group;
    if (n > ix.keep) seen = max(seen, n);
  }
  if (!seen) return;
  float* qs = sh;
  float* wb = sh + size_t(rows) * width + size_t(threadIdx.x >> 5) * ix.dim;
  for (int i = threadIdx.x; i < rows * width; i += blockDim.x)
    qs[i] = proj[size_t(first + i / width) * (ix.heads + 1) * ix.dim + i % width];
  __syncthreads();
  const int lane = threadIdx.x & 31, warps = blockDim.x >> 5;
  const bool in_tree = tree_on(tree);
  const int committed = in_tree ? (base / ix.group) : seen;
  const bool contiguous = (ix.dim == 32 * E);
  for (int g = blockIdx.x * warps + (threadIdx.x >> 5); g < seen; g += gridDim.x * warps) {
    const bool materialized = g < committed;
    float k[E];
    if (materialized) load_materialized_key<E, PREC>(cache, g, ix.dim, k);
    for (int rr = 0; rr < rows; ++rr) {
      const int r = first + rr, n = (base + tree_depth(tree, r) + 1) / ix.group;
      if (n <= ix.keep || g >= n) continue;
      if (!materialized) {
        float kt[E];
        compute_group_key_warp<E, true>(ix, cache, tree, r, base, g, wb, kt);
        round_group_key_warp<E, PREC>(ix.dim, kt);
        if (contiguous) {
#pragma unroll
          for (int e = 0; e < E; ++e) wb[lane + 32 * e] = kt[e];
          __syncwarp();
#pragma unroll
          for (int e = 0; e < E; ++e) k[e] = wb[lane * E + e];
          __syncwarp();
        } else {
#pragma unroll
          for (int e = 0; e < E; ++e) k[e] = kt[e];
        }
      }
      const float score = score_dot_vec<E>(ix, qs + size_t(rr) * width, k);
      if (!lane) scores[size_t(rr) * stride + g] = score;
    }
  }
}

// Tensor Core MMA score_groups for wide prefill (!tree, D in {32, 64, 128, 256}, H in {1, 2, 4, 8}).
// 8 warps/CTA load Q directly into MMA A registers (zero Q shared memory), stream double-buffered K tiles via
// cp.async16 for all three cache precisions (FP32, FP16, FP8), and fuse ReLU + cross-head warp shuffle sum + rsqrt(D)
// in registers.  PARTS = 2 splits FP32 Q and K into high + low binary16 parts (22+ bits mantissa, <1e-6 error vs FP32);
// PARTS = 1 handles FP16 and FP8 materialized keys (direct register e4m3 unpack for FP8, zero extra shared buffers).
template <int D, int H, int PREC, int PARTS>
__global__ void __launch_bounds__(256)
    k_score_groups_tc(SparseIndex ix, const float* __restrict__ proj, IndexCache cache, int first, int rows,
                      float* __restrict__ scores, int stride, const DevParams* p) {
  static_assert(D % 16 == 0 && (H == 1 || H == 2 || H == 4 || H == 8));
  constexpr int KD = D / 16;
  constexpr int WARPS = 8;
  constexpr int RM = (PARTS == 1 && D <= 128) ? 2 : 1;
  constexpr int ROWS_PER_MTILE = 16 / H;
  constexpr int BM_ROWS = WARPS * RM * ROWS_PER_MTILE;
  constexpr int BN = (D == 256 && PARTS == 2) ? 16 : 32;
  constexpr int NT = BN / 8;
  constexpr int LD_F16 = D + 8;
  constexpr int LD_F32 = D + 8;   // 16-byte aligned, bank-conflict-free for LDS.64
  constexpr int RS_F8 = D + 16;   // 16-byte aligned, bank-conflict-free for LDS.32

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
  const int tile_start = blockIdx.x;
  if (tile_start >= total_tiles) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g_lane = lane >> 2, t_lane = lane & 3;
  const float inv_sqrt_d = rsqrtf(float(D));

  // Load this warp's RM x 16 query vectors directly from global memory into MMA A registers (reads proj once).
  uint32_t aq_hi[RM][KD][4];
  uint32_t aq_lo[PARTS == 2 ? RM : 1][PARTS == 2 ? KD : 1][4];
  {
    const float2 zero2 = make_float2(0.f, 0.f);
#pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
      const int qr0 = (warp * RM + rm) * 16 + g_lane;
      const int qr1 = qr0 + 8;
      const int lr0 = r_tile + qr0 / H, h0 = qr0 % H;
      const int lr1 = r_tile + qr1 / H, h1 = qr1 % H;
      const float* p0 = proj + (size_t(first + lr0) * (H + 1) + h0) * D;
      const float* p1 = proj + (size_t(first + lr1) * (H + 1) + h1) * D;
      const bool ok0 = lr0 < rows, ok1 = lr1 < rows;
#pragma unroll
      for (int kd = 0; kd < KD; ++kd) {
        // FP8 permutes k-dims inside each k16 chunk to match 4 contiguous e4m3 bytes per lane.
        const int c0 = 16 * kd + (PREC == kIndexFp8 ? 4 : 2) * t_lane;
        const int c2 = PREC == kIndexFp8 ? (c0 + 2) : (c0 + 8);
        const float2 a0 = ok0 ? *reinterpret_cast<const float2*>(p0 + c0) : zero2;
        const float2 a1 = ok1 ? *reinterpret_cast<const float2*>(p1 + c0) : zero2;
        const float2 a2 = ok0 ? *reinterpret_cast<const float2*>(p0 + c2) : zero2;
        const float2 a3 = ok1 ? *reinterpret_cast<const float2*>(p1 + c2) : zero2;
        const __half h00 = kv16_of(a0.x), h01 = kv16_of(a0.y);
        const __half h10 = kv16_of(a1.x), h11 = kv16_of(a1.y);
        const __half h20 = kv16_of(a2.x), h21 = kv16_of(a2.y);
        const __half h30 = kv16_of(a3.x), h31 = kv16_of(a3.y);
        aq_hi[rm][kd][0] = pack_halves(h00, h01);
        aq_hi[rm][kd][1] = pack_halves(h10, h11);
        aq_hi[rm][kd][2] = pack_halves(h20, h21);
        aq_hi[rm][kd][3] = pack_halves(h30, h31);
        if constexpr (PARTS == 2) {
          aq_lo[rm][kd][0] = pack_f16(__fsub_rn(a0.x, __half2float(h00)), __fsub_rn(a0.y, __half2float(h01)));
          aq_lo[rm][kd][1] = pack_f16(__fsub_rn(a1.x, __half2float(h10)), __fsub_rn(a1.y, __half2float(h11)));
          aq_lo[rm][kd][2] = pack_f16(__fsub_rn(a2.x, __half2float(h20)), __fsub_rn(a2.y, __half2float(h21)));
          aq_lo[rm][kd][3] = pack_f16(__fsub_rn(a3.x, __half2float(h30)), __fsub_rn(a3.y, __half2float(h31)));
        }
      }
    }
  }

  // Hoist row output bounds out of the tile loop (eliminates integer division per tile).
  const bool owner = (g_lane & (H - 1)) == 0;
  int out_lr0[RM], out_lr1[RM], lim0[RM], lim1[RM];
#pragma unroll
  for (int rm = 0; rm < RM; ++rm) {
    const int wrow0 = r_tile + (warp * RM + rm) * ROWS_PER_MTILE;
    out_lr0[rm] = wrow0 + (g_lane / H);
    out_lr1[rm] = out_lr0[rm] + (ROWS_PER_MTILE / 2);
    const int nr0 = (owner && out_lr0[rm] < rows) ? (base + first + out_lr0[rm] + 1) / ix.group : 0;
    const int nr1 = (owner && out_lr1[rm] < rows) ? (base + first + out_lr1[rm] + 1) / ix.group : 0;
    lim0[rm] = nr0 > ix.keep ? nr0 : 0;
    lim1[rm] = nr1 > ix.keep ? nr1 : 0;
  }

  extern __shared__ float4 sm_f4[];
  unsigned char* sm_raw = reinterpret_cast<unsigned char*>(sm_f4);
  kv16(*Ks16)[BN][LD_F16] = reinterpret_cast<kv16(*)[BN][LD_F16]>(sm_raw);
  float(*Ks32)[BN][LD_F32] = reinterpret_cast<float(*)[BN][LD_F32]>(sm_raw);
  uint8_t(*Rb8)[BN][RS_F8] = reinterpret_cast<uint8_t(*)[BN][RS_F8]>(sm_raw);
  float(*Sc8)[BN] = reinterpret_cast<float(*)[BN]>(sm_raw + size_t(2) * BN * RS_F8);

  auto load_k_tile = [&](int g0, int buf) {
    if constexpr (PREC == kIndexFp16) {
      const kv16* src_base = static_cast<const kv16*>(cache.groups);
      constexpr int chunks = BN * (D / 8);
      for (int i = tid; i < chunks; i += WARPS * 32) {
        const int r = i / (D / 8), c = 8 * (i % (D / 8));
        const int g = g0 + r;
        const bool ok = g < seen;
        cp_async16(&Ks16[buf][r][c], src_base + size_t(ok ? g : 0) * D + c, ok);
      }
    } else if constexpr (PREC == kIndexFp8) {
      const uint8_t* src_base = static_cast<const uint8_t*>(cache.groups);
      constexpr int chunks = BN * (D / 16);
      for (int i = tid; i < chunks; i += WARPS * 32) {
        const int r = i / (D / 16), c = 16 * (i % (D / 16));
        const int g = g0 + r;
        const bool ok = g < seen;
        cp_async16(&Rb8[buf][r][c], src_base + size_t(ok ? g : 0) * D + c, ok);
      }
      if (tid < BN) {
        const int g = g0 + tid;
        const bool ok = g < seen;
        cp_async4(&Sc8[buf][tid], cache.group_scales + (ok ? g : 0), ok);
      }
    } else {
      const float* src_base = static_cast<const float*>(cache.groups);
      constexpr int chunks = BN * (D / 4);
      for (int i = tid; i < chunks; i += WARPS * 32) {
        const int r = i / (D / 4), c = 4 * (i % (D / 4));
        const int g = g0 + r;
        const bool ok = g < seen;
        cp_async16(&Ks32[buf][r][c], src_base + size_t(ok ? g : 0) * D + c, ok);
      }
    }
    cp_async_commit();
  };

  int buf = 0;
  load_k_tile(tile_start * BN, 0);
  for (int tile = tile_start; tile < total_tiles; tile += gridDim.x) {
    const int next_tile = tile + gridDim.x;
    const bool has_next = next_tile < total_tiles;
    if (has_next) {
      load_k_tile(next_tile * BN, buf ^ 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    float acc[RM][NT][4];
#pragma unroll
    for (int rm = 0; rm < RM; ++rm)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) acc[rm][nt][0] = acc[rm][nt][1] = acc[rm][nt][2] = acc[rm][nt][3] = 0.f;

#pragma unroll
    for (int kd = 0; kd < KD; ++kd) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if constexpr (PREC == kIndexFp16) {
          uint32_t bk[2];
          ldmatrix_x2(bk, &Ks16[buf][8 * nt + (lane & 7)][16 * kd + ((lane >> 3) & 1) * 8]);
#pragma unroll
          for (int rm = 0; rm < RM; ++rm) mma_f16(acc[rm][nt], aq_hi[rm][kd], bk);
        } else if constexpr (PREC == kIndexFp8) {
          const uint32_t w = *reinterpret_cast<const uint32_t*>(&Rb8[buf][8 * nt + g_lane][16 * kd + 4 * t_lane]);
          uint32_t bk[2];
          e4m3x4_to_f16bits(w, bk);
#pragma unroll
          for (int rm = 0; rm < RM; ++rm) mma_f16(acc[rm][nt], aq_hi[rm][kd], bk);
        } else {
          const float2 v0 = *reinterpret_cast<const float2*>(&Ks32[buf][8 * nt + g_lane][16 * kd + 2 * t_lane]);
          const float2 v1 = *reinterpret_cast<const float2*>(&Ks32[buf][8 * nt + g_lane][16 * kd + 2 * t_lane + 8]);
          const __half h0 = kv16_of(v0.x), h1 = kv16_of(v0.y), h2 = kv16_of(v1.x), h3 = kv16_of(v1.y);
          const uint32_t bk_hi[2] = {pack_halves(h0, h1), pack_halves(h2, h3)};
          const uint32_t bk_lo[2] = {
              pack_f16(__fsub_rn(v0.x, __half2float(h0)), __fsub_rn(v0.y, __half2float(h1))),
              pack_f16(__fsub_rn(v1.x, __half2float(h2)), __fsub_rn(v1.y, __half2float(h3))),
          };
#pragma unroll
          for (int rm = 0; rm < RM; ++rm) {
            mma_f16(acc[rm][nt], aq_hi[rm][kd], bk_hi);
            mma_f16(acc[rm][nt], aq_hi[rm][kd], bk_lo);
            mma_f16(acc[rm][nt], aq_lo[rm][kd], bk_hi);
          }
        }
      }
    }

    // Fused epilogue: apply FP8 key scale, ReLU, sum across H heads via warp shuffles, scale by rsqrt(D).
    const int g0 = tile * BN;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int col0 = g0 + 8 * nt + 2 * t_lane;
      float sc0 = 1.f, sc1 = 1.f;
      if constexpr (PREC == kIndexFp8) {
        sc0 = Sc8[buf][8 * nt + 2 * t_lane];
        sc1 = Sc8[buf][8 * nt + 2 * t_lane + 1];
      }
#pragma unroll
      for (int rm = 0; rm < RM; ++rm) {
        float s0 = acc[rm][nt][0] * sc0;
        float s1 = acc[rm][nt][1] * sc1;
        float s2 = acc[rm][nt][2] * sc0;
        float s3 = acc[rm][nt][3] * sc1;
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
        if (owner) {
          if (col0 + 1 < lim0[rm]) {
            float* dst0 = scores + size_t(out_lr0[rm]) * stride + col0;
            dst0[0] = s0 * inv_sqrt_d;
            dst0[1] = s1 * inv_sqrt_d;
          } else if (col0 < lim0[rm]) {
            scores[size_t(out_lr0[rm]) * stride + col0] = s0 * inv_sqrt_d;
          }
          if (col0 + 1 < lim1[rm]) {
            float* dst1 = scores + size_t(out_lr1[rm]) * stride + col0;
            dst1[0] = s2 * inv_sqrt_d;
            dst1[1] = s3 * inv_sqrt_d;
          } else if (col0 < lim1[rm]) {
            scores[size_t(out_lr1[rm]) * stride + col0] = s2 * inv_sqrt_d;
          }
        }
      }
    }
    __syncthreads();
    buf ^= 1;
  }
}

// ---- Stage 2B: Fast 3-pass (11+10+10 bit) radix select (1-stage + 2-stage chunked for long decode) ---

__device__ __forceinline__ unsigned score_key(float v) { return v > 0.f ? __float_as_uint(v) : 0u; }

// Find the `want`-th largest non-negative key among `n` scores (3 passes: 11 + 10 + 10 bits = 31 bits),
// using warp-level zero aggregation to eliminate atomic contention on bin 0 (ReLU zeros).
template <int THREADS, class FetchKey>
__device__ void radix_kth_3pass(int n, int want, FetchKey fetch, unsigned* hist, unsigned* out_prefix,
                                unsigned* out_ties) {
  __shared__ unsigned s_prefix, s_mask, s_rank;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  if (!t) {
    s_prefix = 0;
    s_mask = 0;
    s_rank = unsigned(want);
  }
  __syncthreads();

  constexpr int kShifts[3] = {20, 10, 0};
  constexpr int kBins[3] = {2048, 1024, 1024};
  constexpr unsigned kMasks[3] = {2047u, 1023u, 1023u};

#pragma unroll
  for (int pass = 0; pass < 3; ++pass) {
    const int shift = kShifts[pass], nbins = kBins[pass];
    const unsigned bmask = kMasks[pass];
    const unsigned prefix = s_prefix, mask = s_mask;
    for (int i = t; i < nbins; i += THREADS) hist[i] = 0u;
    __syncthreads();

    unsigned zero_cnt = 0;
    for (int i = t; i < n; i += THREADS) {
      const unsigned k = fetch(i);
      if ((k & mask) == prefix) {
        const unsigned b = (k >> shift) & bmask;
        if (b == 0u) ++zero_cnt;
        else atomicAdd(hist + b, 1u);
      }
    }
    // Warp-aggregate zero bin count to avoid 1024-thread atomic storm on hist[0].
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) zero_cnt += __shfl_xor_sync(0xffffffffu, zero_cnt, o);
    if (!lane && zero_cnt) atomicAdd(hist, zero_cnt);
    __syncthreads();

    // Parallel bin scan on warp 0 (32 lanes x nbins/32 bins, descending from nbins - 1 down to 0).
    if (warp == 0) {
      const int per_lane = nbins >> 5;  // 64 for pass 0, 32 for passes 1-2
      unsigned lsum = 0;
      const int top_bin = nbins - 1 - lane * per_lane;
      for (int j = 0; j < per_lane; ++j) lsum += hist[top_bin - j];
      unsigned incl = lsum;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const unsigned u = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += u;
      }
      const unsigned need = s_rank, excl = incl - lsum;
      const unsigned hit = __ballot_sync(0xffffffffu, excl < need && incl >= need);
      if (hit && lane == __ffs(hit) - 1) {
        unsigned left = need - excl;
        int chosen = top_bin;
        for (int j = 0; j < per_lane; ++j) {
          const unsigned c = hist[top_bin - j];
          if (left > c) {
            left -= c;
          } else {
            chosen = top_bin - j;
            break;
          }
        }
        s_prefix = prefix | (unsigned(chosen) << shift);
        s_mask = mask | (bmask << shift);
        s_rank = left;
      }
    }
    __syncthreads();
  }
  *out_prefix = s_prefix;
  *out_ties = s_rank;
}

template <int THREADS, class FetchKey, class Emit>
__device__ void select_emit_ordered(int n, unsigned prefix, unsigned ties_kept_u, FetchKey fetch, Emit emit) {
  constexpr int nw = THREADS / 32;
  __shared__ int above_warps[nw], ties_warps[nw];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  // Each warp owns a 32-aligned contiguous slice [w_lo, w_hi) so lanes 0..31 read coalesced 128-byte lines.
  const int w_run = ((n + nw - 1) / nw + 31) & ~31;
  const int w_lo = min(n, warp * w_run), w_hi = min(n, w_lo + w_run);
  int above = 0, ties = 0;
  for (int base_i = w_lo; base_i < w_hi; base_i += 32) {
    const int i = base_i + lane;
    const bool valid = i < w_hi;
    const unsigned key = valid ? fetch(i) : 0u;
    above += valid && (key > prefix);
    ties += valid && (key == prefix);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    above += __shfl_xor_sync(0xffffffffu, above, o);
    ties += __shfl_xor_sync(0xffffffffu, ties, o);
  }
  if (!lane) above_warps[warp] = above, ties_warps[warp] = ties;
  __syncthreads();
  if (warp == 0) {
    int a = lane < nw ? above_warps[lane] : 0;
    int b = lane < nw ? ties_warps[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int x = __shfl_up_sync(0xffffffffu, a, o);
      const int y = __shfl_up_sync(0xffffffffu, b, o);
      if (lane >= o) a += x, b += y;
    }
    if (lane < nw) above_warps[lane] = a, ties_warps[lane] = b;
  }
  __syncthreads();
  int above_w = warp ? above_warps[warp - 1] : 0;
  int ties_w = warp ? ties_warps[warp - 1] : 0;
  const int ties_kept = int(ties_kept_u);
  // Skip Pass 2 completely for warps with nothing to emit.
  if (above == 0 && (ties == 0 || ties_w >= ties_kept)) return;
  const unsigned lane_mask = (1u << lane) - 1u;
  for (int base_i = w_lo; base_i < w_hi; base_i += 32) {
    const int i = base_i + lane;
    const bool valid = i < w_hi;
    const unsigned key = valid ? fetch(i) : 0u;
    const bool is_above = valid && (key > prefix);
    const bool is_tie = valid && (key == prefix);
    const unsigned amask = __ballot_sync(0xffffffffu, is_above);
    const unsigned tmask = __ballot_sync(0xffffffffu, is_tie);
    const int ab = above_w + __popc(amask & lane_mask);
    const int tb = ties_w + __popc(tmask & lane_mask);
    if (is_above) emit(ab + min(tb, ties_kept), i);
    else if (is_tie && tb < ties_kept) emit(ab + tb, i);
    above_w += __popc(amask);
    ties_w += __popc(tmask);
  }
}

__global__ void __launch_bounds__(kSelectThreads)
    k_select_groups_1stage(SparseIndex ix, const float* __restrict__ scores, int stride, int* __restrict__ selected,
                           int first, const DevParams* p, const TreeRows* tree) {
  const int r = first + blockIdx.x, n = (p->position + tree_depth(tree, r) + 1) / ix.group;
  selected += size_t(blockIdx.x) * ix.keep;
  if (n <= ix.keep) {
    for (int i = threadIdx.x; i < n; i += kSelectThreads) selected[i] = i;
    return;
  }
  scores += size_t(blockIdx.x) * stride;
  __shared__ unsigned hist[2048];
  unsigned prefix = 0, ties_kept = 0;
  auto fetch = [&](int i) { return score_key(scores[i]); };
  radix_kth_3pass<kSelectThreads>(n, ix.keep, fetch, hist, &prefix, &ties_kept);
  select_emit_ordered<kSelectThreads>(n, prefix, ties_kept, fetch, [&](int out_i, int i) { selected[out_i] = i; });
}

__global__ void __launch_bounds__(kSelectStage1Threads)
    k_select_groups_stage1(SparseIndex ix, const float* __restrict__ scores, int stride, float* __restrict__ cand_scores,
                           int* __restrict__ cand_ids, int* __restrict__ cand_counts, int first, const DevParams* p,
                           const TreeRows* tree) {
  const int c = blockIdx.x, lr = blockIdx.y;
  const int r = first + lr, n = (p->position + tree_depth(tree, r) + 1) / ix.group;
  if (n <= ix.keep) return;
  const int chunk_sz = (n + kQsaSelectChunks - 1) / kQsaSelectChunks;
  const int lo = min(n, c * chunk_sz), hi = min(n, lo + chunk_sz), len = hi - lo;
  float* cs = cand_scores + (size_t(lr) * kQsaSelectChunks + c) * ix.keep;
  int* ci = cand_ids + (size_t(lr) * kQsaSelectChunks + c) * ix.keep;
  const float* row_scores = scores + size_t(lr) * stride + lo;
  if (len <= ix.keep) {
    for (int i = threadIdx.x; i < len; i += kSelectStage1Threads) {
      cs[i] = row_scores[i];
      ci[i] = lo + i;
    }
    if (!threadIdx.x) cand_counts[lr * kQsaSelectChunks + c] = len;
    return;
  }
  __shared__ unsigned hist[2048];
  unsigned prefix = 0, ties_kept = 0;
  auto fetch = [&](int i) { return score_key(row_scores[i]); };
  radix_kth_3pass<kSelectStage1Threads>(len, ix.keep, fetch, hist, &prefix, &ties_kept);
  select_emit_ordered<kSelectStage1Threads>(len, prefix, ties_kept, fetch, [&](int out_i, int i) {
    cs[out_i] = row_scores[i];
    ci[out_i] = lo + i;
  });
  if (!threadIdx.x) cand_counts[lr * kQsaSelectChunks + c] = ix.keep;
}

__global__ void __launch_bounds__(kSelectThreads)
    k_select_groups_stage2(SparseIndex ix, const float* __restrict__ cand_scores, const int* __restrict__ cand_ids,
                           const int* __restrict__ cand_counts, int* __restrict__ selected, int first,
                           const DevParams* p, const TreeRows* tree) {
  const int lr = blockIdx.x;
  const int r = first + lr, n = (p->position + tree_depth(tree, r) + 1) / ix.group;
  selected += size_t(lr) * ix.keep;
  if (n <= ix.keep) {
    for (int i = threadIdx.x; i < n; i += kSelectThreads) selected[i] = i;
    return;
  }
  __shared__ int c_off[kQsaSelectChunks + 1];
  if (threadIdx.x < 32) {
    const int cnt = cand_counts[lr * kQsaSelectChunks + threadIdx.x];
    int incl = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, incl, o);
      if (int(threadIdx.x) >= o) incl += u;
    }
    if (threadIdx.x == 0) c_off[0] = 0;
    c_off[threadIdx.x + 1] = incl;
  }
  __syncthreads();
  const int total = c_off[kQsaSelectChunks];
  const float* row_cs = cand_scores + size_t(lr) * kQsaSelectChunks * ix.keep;
  const int* row_ci = cand_ids + size_t(lr) * kQsaSelectChunks * ix.keep;

  // Map flat index i in [0, total) to (chunk c, local offset) preserving ascending orig_group_id order.
  auto locate = [&](int i) -> size_t {
    int lo = 0, hi = kQsaSelectChunks - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (c_off[mid] <= i) lo = mid;
      else hi = mid - 1;
    }
    return size_t(lo) * ix.keep + (i - c_off[lo]);
  };
  __shared__ unsigned hist[2048];
  unsigned prefix = 0, ties_kept = 0;
  auto fetch = [&](int i) { return score_key(row_cs[locate(i)]); };
  radix_kth_3pass<kSelectThreads>(total, ix.keep, fetch, hist, &prefix, &ties_kept);
  select_emit_ordered<kSelectThreads>(total, prefix, ties_kept, fetch,
                                      [&](int out_i, int i) { selected[out_i] = row_ci[locate(i)]; });
}

// ---- Stage 3: selected_attention (Decode/Narrow GQA Split-K + Prefill/Wide GQA Tensor Core) ----------

// The cell of key k of a row's `count` (its selected groups' positions in order, then the trailing partial group's):
// a cell of kv (>= 0), or of far as -1 - its cell.  A selected group's position before `base` is where
// group_to_slot says (>= 0: kv, <= -2: far at -2 - group_to_slot[g]); every other position (group_to_slot -1 or null,
// the pass's rows, the trailing partial group) at kv.slot_of(tree_slot(pos)).
__device__ __forceinline__ int resolve_qsa_cell(const SparseIndex& ix, const int* selected, const int* group_to_slot,
                                                const KvRef& kv, int local_r, int r, int base, int groups,
                                                int complete, int k, const TreeRows* tree) {
  int pos = k;
  if (groups > ix.keep) {
    if (k < complete) {
      const int off = (ix.group == 4) ? (k & 3) : (k % ix.group);
      const int gi = (ix.group == 4) ? (k >> 2) : (k / ix.group);
      const int g = selected[size_t(local_r) * ix.keep + gi];
      pos = g * ix.group + off;
      const int at = group_to_slot && pos < base ? group_to_slot[g] : -1;
      if (at >= 0) return at + off;
      if (at <= -2) return -1 - (-2 - at + off);
    } else {
      pos = groups * ix.group + k - complete;
    }
  }
  return kv.slot_of(tree_slot(tree, r, base, pos));
}

// A cell's K and V of KV head kvh, lane's DPL adjacent values (FP8: their scales, ks / vs at the cell's).
template <int HD, bool FP8>
__device__ __forceinline__ void load_kv_vec(const KvRef& kv, int slot, int nkv, int kvh, int lane,
                                            float (&kf)[HD / 32], float (&vf)[HD / 32]) {
  constexpr int DPL = HD / 32;
  const size_t cell = size_t(slot) * nkv + kvh;
  const size_t off = cell * HD + lane * DPL;
  if constexpr (FP8) {
    const float ksc = kv.ks[cell];
    const float vsc = kv.vs[cell];
    const uint8_t* kp = static_cast<const uint8_t*>(kv.k) + off;
    const uint8_t* vp = static_cast<const uint8_t*>(kv.v) + off;
    if constexpr (DPL == 8) {
      const uint2 kw = *reinterpret_cast<const uint2*>(kp);
      const uint2 vw = *reinterpret_cast<const uint2*>(vp);
      e4m3x4_to_float(kw.x, kf);
      e4m3x4_to_float(kw.y, kf + 4);
      e4m3x4_to_float(vw.x, vf);
      e4m3x4_to_float(vw.y, vf + 4);
#pragma unroll
      for (int e = 0; e < 8; ++e) kf[e] *= ksc, vf[e] *= vsc;
    } else if constexpr (DPL == 4) {
      const uint32_t kw = *reinterpret_cast<const uint32_t*>(kp);
      const uint32_t vw = *reinterpret_cast<const uint32_t*>(vp);
      e4m3x4_to_float(kw, kf);
      e4m3x4_to_float(vw, vf);
#pragma unroll
      for (int e = 0; e < 4; ++e) kf[e] *= ksc, vf[e] *= vsc;
    } else {
#pragma unroll
      for (int e = 0; e < DPL; ++e) {
        kf[e] = e4m3_to_float(kp[e]) * ksc;
        vf[e] = e4m3_to_float(vp[e]) * vsc;
      }
    }
  } else {
    const kv16* kp = static_cast<const kv16*>(kv.k) + off;
    const kv16* vp = static_cast<const kv16*>(kv.v) + off;
    if constexpr (DPL == 8) {
      const uint4 kw = *reinterpret_cast<const uint4*>(kp);
      const uint4 vw = *reinterpret_cast<const uint4*>(vp);
      const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kw.x));
      const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kw.y));
      const float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&kw.z));
      const float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&kw.w));
      kf[0] = k0.x;
      kf[1] = k0.y;
      kf[2] = k1.x;
      kf[3] = k1.y;
      kf[4] = k2.x;
      kf[5] = k2.y;
      kf[6] = k3.x;
      kf[7] = k3.y;
      const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vw.x));
      const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vw.y));
      const float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vw.z));
      const float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vw.w));
      vf[0] = v0.x;
      vf[1] = v0.y;
      vf[2] = v1.x;
      vf[3] = v1.y;
      vf[4] = v2.x;
      vf[5] = v2.y;
      vf[6] = v3.x;
      vf[7] = v3.y;
    } else if constexpr (DPL == 4) {
      const uint2 kw = *reinterpret_cast<const uint2*>(kp);
      const uint2 vw = *reinterpret_cast<const uint2*>(vp);
      const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kw.x));
      const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kw.y));
      kf[0] = k0.x;
      kf[1] = k0.y;
      kf[2] = k1.x;
      kf[3] = k1.y;
      const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vw.x));
      const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vw.y));
      vf[0] = v0.x;
      vf[1] = v0.y;
      vf[2] = v1.x;
      vf[3] = v1.y;
    } else if constexpr (DPL == 2) {
      const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(kp));
      const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(vp));
      kf[0] = k0.x;
      kf[1] = k0.y;
      vf[0] = v0.x;
      vf[1] = v0.y;
    } else {
      kf[0] = __half2float(kp[0]);
      vf[0] = __half2float(vp[0]);
    }
  }
}

// Decode / narrow GQA Split-K selected attention (full FP32, bit-exact across row counts and indirection).
// Grid: (n_rows, nkv * head_groups, splits).  Block: 128 threads (4 warps).
// Each CTA handles up to GH query heads sharing one KV head, reading each selected K and V once with 128-bit loads.
template <int HD, int GH, bool FP8>
__global__ void __launch_bounds__(kQsaDecWarps * 32)
    k_qsa_attend_decode_gqa(SparseIndex ix, const int* __restrict__ selected, const float* __restrict__ q, KvRef kv,
                            const int* __restrict__ group_to_slot, KvRef far, int nh, int nkv,
                            const float* __restrict__ gate, int ld, float* __restrict__ out, float* __restrict__ part,
                            int first, const DevParams* p, const TreeRows* tree) {
  constexpr int DPL = HD / 32;
  const int G = nh / nkv;
  const int head_groups = (G + GH - 1) / GH;
  const int local_r = blockIdx.x, r = first + local_r;
  const int kvh = blockIdx.y / head_groups;
  const int hg = blockIdx.y % head_groups;
  const int h_start = hg * GH;
  const int gh_actual = min(GH, G - h_start);
  const int split = blockIdx.z, splits = gridDim.z;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

  const int base = p->position;
  const int visible = base + tree_depth(tree, r) + 1;
  const int groups = visible / ix.group;
  const int complete = min(groups, ix.keep) * ix.group;
  const int count = complete + visible % ix.group;

  const int chunk = (count + splits - 1) / splits;
  const int k_lo = min(count, split * chunk);
  const int k_hi = min(count, k_lo + chunk);

  if (k_lo >= k_hi) {
    if (splits > 1) {
      for (int hi = 0; hi < gh_actual; ++hi) {
        const int h = kvh * G + h_start + hi;
        float* pr = part + ((size_t(local_r) * nh + h) * splits + split) * (HD + 2);
        for (int idx = threadIdx.x; idx < HD + 2; idx += blockDim.x) pr[idx] = idx == 0 ? -INFINITY : 0.f;
      }
    }
    return;
  }

  // Bank-conflict-free Q layout: Qs[hi][e][lane] -> lane accesses bank `lane`.
  __shared__ float Qs[GH][DPL][32];
  __shared__ float s_m[kQsaDecWarps][GH], s_l[kQsaDecWarps][GH];
  __shared__ float s_acc[kQsaDecWarps][HD];

  for (int idx = threadIdx.x; idx < gh_actual * HD; idx += blockDim.x) {
    const int hi = idx / HD, d = idx % HD;
    const int h = kvh * G + h_start + hi;
    Qs[hi][d % DPL][d / DPL] = q[(size_t(r) * nh + h) * HD + d];
  }
  __syncthreads();

  float acc[GH][DPL];
  float m[GH], l[GH];
#pragma unroll
  for (int hi = 0; hi < GH; ++hi) {
    m[hi] = -INFINITY;
    l[hi] = 0.f;
#pragma unroll
    for (int e = 0; e < DPL; ++e) acc[hi][e] = 0.f;
  }
  const float scale = rsqrtf(float(HD));

  for (int k = k_lo + warp; k < k_hi; k += kQsaDecWarps) {
    const int cell = resolve_qsa_cell(ix, selected, group_to_slot, kv, local_r, r, base, groups, complete, k, tree);
    float kf[DPL], vf[DPL];
    if (cell >= 0) load_kv_vec<HD, FP8>(kv, cell, nkv, kvh, lane, kf, vf);
    else load_kv_vec<HD, FP8>(far, -1 - cell, nkv, kvh, lane, kf, vf);
#pragma unroll
    for (int hi = 0; hi < GH; ++hi) {
      if (hi >= gh_actual) break;
      float dot = 0.f;
#pragma unroll
      for (int e = 0; e < DPL; ++e) dot += Qs[hi][e][lane] * kf[e];
      const float z = warp_sum(dot) * scale;
      const float next = fmaxf(m[hi], z);
      const float a = expf(m[hi] - next), w = expf(z - next);
#pragma unroll
      for (int e = 0; e < DPL; ++e) acc[hi][e] = acc[hi][e] * a + w * vf[e];
      l[hi] = l[hi] * a + w;
      m[hi] = next;
    }
  }

  if (!lane) {
#pragma unroll
    for (int hi = 0; hi < GH; ++hi) {
      s_m[warp][hi] = m[hi];
      s_l[warp][hi] = l[hi];
    }
  }
  for (int hi = 0; hi < gh_actual; ++hi) {
#pragma unroll
    for (int e = 0; e < DPL; ++e) s_acc[warp][lane * DPL + e] = acc[hi][e];
    __syncthreads();
    const int h = kvh * G + h_start + hi;
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
      float top = -INFINITY;
#pragma unroll
      for (int w = 0; w < kQsaDecWarps; ++w) top = fmaxf(top, s_m[w][hi]);
      float total = 0.f, output = 0.f;
      if (top != -INFINITY) {
#pragma unroll
        for (int w = 0; w < kQsaDecWarps; ++w) {
          if (s_m[w][hi] == -INFINITY) continue;
          const float f = expf(s_m[w][hi] - top);
          total += s_l[w][hi] * f;
          output += s_acc[w][d] * f;
        }
      }
      if (splits > 1) {
        float* pr = part + ((size_t(local_r) * nh + h) * splits + split) * (HD + 2);
        if (d == 0) {
          pr[0] = top;
          pr[1] = total;
        }
        pr[2 + d] = output;
      } else {
        const size_t at = (size_t(r) * nh + h) * HD + d;
        const float gval = gate ? 1.f / (1.f + expf(-gate[size_t(r) * ld + h * HD + d])) : 1.f;
        out[at] = (output / total) * gval;
      }
    }
    __syncthreads();
  }
}

__global__ void k_qsa_attend_combine(const float* __restrict__ part, const float* __restrict__ gate, int ld,
                                     float* __restrict__ out, int nh, int hd, int first, int splits) {
  const int h = blockIdx.x, local_r = blockIdx.y, r = first + local_r;
  const float* base = part + ((size_t(local_r) * nh + h) * splits) * (hd + 2);
  for (int d = threadIdx.x; d < hd; d += blockDim.x) {
    float top = -INFINITY;
    for (int s = 0; s < splits; ++s) top = fmaxf(top, base[size_t(s) * (hd + 2)]);
    float total = 0.f, output = 0.f;
    if (top != -INFINITY) {
      for (int s = 0; s < splits; ++s) {
        const float m = base[size_t(s) * (hd + 2)];
        if (m == -INFINITY) continue;
        const float f = expf(m - top);
        total += base[size_t(s) * (hd + 2) + 1] * f;
        output += base[size_t(s) * (hd + 2) + 2 + d] * f;
      }
    }
    const size_t at = (size_t(r) * nh + h) * hd + d;
    const float gval = gate ? 1.f / (1.f + expf(-gate[size_t(r) * ld + h * hd + d])) : 1.f;
    out[at] = (output / total) * gval;
  }
}

__device__ __forceinline__ float qsa_pow2_f32(int e) { return __int_as_float((e + 127) << 23); }
__device__ __forceinline__ int qsa_fp8_vexp(float x) {
  const int eb = int((__float_as_uint(x) >> 23) & 0xFFu) - 126;
  return min(max(eb, -110), 127);
}
__device__ __forceinline__ float qsa_pow2_neg_f32(int d) {
  return d >= -126 ? qsa_pow2_f32(d) : (d >= -149 ? __int_as_float(1 << (d + 149)) : 0.f);
}
__device__ __forceinline__ void qsa_bar_sync_64(int wg) {
  if (wg == 0) asm volatile("bar.sync 1, 64;\n" ::: "memory");
  else asm volatile("bar.sync 2, 64;\n" ::: "memory");
}

// Prefill / wide GQA Tensor Core selected attention (mma.m16n8k16 with overlapped cp.async K/V prefetch).
// Supports HD in {32, 64, 128, 256}, FP16 and FP8 KV, cells found as resolve_qsa_cell says (kv, or far).
// - When G <= 16 (HT <= 2, SPLIT_WARPS == 2): 2 independent warp-groups split `count` in 16-key tiles (even/odd tiles),
//   each with its own 16 KiB shared workspace (HT==1: 1 warp/group with __syncwarp; HT==2: 2 warps/group with named
//   bar.sync 1/2), merging deterministically at the end (32 KiB/CTA -> 3 blocks/SM = 12 warps/SM on 99 KiB SMs).
// - FP16 uses a 2-tile XOR-swizzled pipeline (2 barriers/tile, 0 bank conflicts); FP8 prefetches K+V into 1 raw byte
//   buffer overlapped with PV, unpacks K directly in registers (zero K smem tile), keeps scales in registers, and
//   converts V into 1 XOR-swizzled tile (2 barriers/tile, 0 bank conflicts).
template <int HD, bool FP8, int SPLIT_WARPS>
__global__ void __launch_bounds__(128, SPLIT_WARPS == 2 ? 3 : 2)
    k_qsa_attend_prefill_tc(SparseIndex ix, const int* __restrict__ selected, const float* __restrict__ q, KvRef kv,
                            const int* __restrict__ group_to_slot, KvRef far, int nh, int nkv,
                            const float* __restrict__ gate, int ld, float* __restrict__ out, int first,
                            const DevParams* p) {
  constexpr int KT = 16;
  constexpr int KS = HD / 16;
  constexpr bool kSwiz = (HD >= 128);
  constexpr int LD = kSwiz ? HD : (HD + 8);
  constexpr int RS = kSwiz ? HD : (HD + 16);

  const int G = nh / nkv;
  const int HT = (G + 7) / 8;
  const int local_r = blockIdx.y, r = first + local_r;
  const int kvh = (SPLIT_WARPS == 2 || HT <= 4) ? int(blockIdx.x) : int(blockIdx.x) / HT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g_lane = lane >> 2, t_lane = lane & 3;
  const int wg_warps = (SPLIT_WARPS == 2) ? ((blockDim.x >> 5) >> 1) : (blockDim.x >> 5);
  const int wg = (SPLIT_WARPS == 2) ? (wg_warps == 1 ? warp : (warp >> 1)) : 0;
  const int sub_warp = (SPLIT_WARPS == 2) ? (wg_warps == 1 ? 0 : (warp & 1)) : warp;
  const int head_tile = (SPLIT_WARPS == 2) ? sub_warp : (HT <= 4 ? warp : int(blockIdx.x) % HT);
  const int h_base = head_tile * 8;

  const int base = p->position;
  const int visible = base + r + 1;
  const int groups = visible / ix.group;
  const int complete = min(groups, ix.keep) * ix.group;
  const int count = complete + visible % ix.group;
  const int n_tiles = (count + KT - 1) / KT;

  // Load this warp's <= 8 query heads into MMA B fragments (scaled by 2^sh so max|q| < 2^14).
  // FP8 permutes k-dims inside each k16 chunk to match 4 contiguous e4m3 bytes per lane.
  uint32_t bq[KS][2];
  int sh = 0;
  {
    const bool qok = h_base + g_lane < G;
    float qx[KS][4];
    float mx = 0.f;
    const float* qp = q + (size_t(r) * nh + kvh * G + (qok ? h_base + g_lane : 0)) * HD;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int d = FP8 ? (16 * ks + 4 * t_lane + e) : (16 * ks + 2 * t_lane + (e & 1) + 8 * (e >> 1));
        qx[ks][e] = qok ? qp[d] : 0.f;
        mx = fmaxf(mx, fabsf(qx[ks][e]));
      }
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    int ex = 0;
    frexpf(mx, &ex);
    sh = kQsaQueryTop - ex;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      bq[ks][0] = pack_f16(ldexpf(qx[ks][0], sh), ldexpf(qx[ks][1], sh));
      bq[ks][1] = pack_f16(ldexpf(qx[ks][2], sh), ldexpf(qx[ks][3], sh));
    }
  }
  const float scale_l2 = rsqrtf(float(HD)) * 1.4426950408889634f;
  float cs[2];
  bool cok[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    cok[j] = h_base + 2 * t_lane + j < G;
    cs[j] = ldexpf(scale_l2, -__shfl_sync(0xffffffffu, sh, 4 * (2 * t_lane + j)));
  }

  extern __shared__ float4 sm_f4[];
  unsigned char* sm_raw = reinterpret_cast<unsigned char*>(sm_f4);
  constexpr size_t kTileBytes = size_t(KT) * LD * sizeof(kv16);
  constexpr size_t kRbBytes = size_t(2) * KT * RS;
  constexpr size_t kUnitBytes = FP8 ? (kTileBytes + kRbBytes) : (2 * kTileBytes);
  unsigned char* my_sm = sm_raw + (SPLIT_WARPS == 2 ? size_t(wg) * kUnitBytes : 0);

  kv16(*Tiles)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(my_sm);
  uint8_t(*Rb)[KT][RS] = reinterpret_cast<uint8_t(*)[KT][RS]>(my_sm + kTileBytes);

  const int loader_tid = (sub_warp << 5) | lane;
  const int loader_n = wg_warps * 32;

  auto resolve_tile_slot = [&](int tile) -> int {
    const int k_me = tile * KT + (lane & 15);
    return (lane < KT && k_me < count)
               ? resolve_qsa_cell(ix, selected, group_to_slot, kv, local_r, r, base, groups, complete, k_me, nullptr)
               : 0;
  };
  auto kv_bytes = [&](bool is_v, bool near) {
    return static_cast<const uint8_t*>(is_v ? (near ? kv.v : far.v) : (near ? kv.k : far.k));
  };
  auto issue_load_fp16 = [&](int tile, int my_s, bool is_v, int dst_buf) {
    constexpr int chunks_per_key = HD / 8;
    for (int i = loader_tid; i < KT * chunks_per_key; i += loader_n) {
      const int j = i / chunks_per_key, ch = i % chunks_per_key;
      const int s = __shfl_sync(0xffffffffu, my_s, j);
      const bool ok = tile * KT + j < count;
      const size_t at = (size_t(s >= 0 ? s : -1 - s) * nkv + kvh) * HD + 8 * ch;
      const int dst_ch = kSwiz ? (ch ^ (j & 7)) : ch;
      cp_async16(&Tiles[dst_buf][j][8 * dst_ch], reinterpret_cast<const kv16*>(kv_bytes(is_v, s >= 0)) + at, ok);
    }
    cp_async_commit();
  };
  auto issue_load_fp8 = [&](int tile, int my_s) {
    constexpr int chunks_per_key = HD / 16;
    constexpr int half_chunks = KT * chunks_per_key;
    for (int i = loader_tid; i < 2 * half_chunks; i += loader_n) {
      const int is_v = i >= half_chunks;
      const int loc = is_v ? (i - half_chunks) : i;
      const int j = loc / chunks_per_key, ch = loc % chunks_per_key;
      const int s = __shfl_sync(0xffffffffu, my_s, j);
      const bool ok = tile * KT + j < count;
      const size_t at = (size_t(s >= 0 ? s : -1 - s) * nkv + kvh) * HD + 16 * ch;
      const int dst_ch = (!is_v && kSwiz) ? (ch ^ (j & 7)) : ch;
      cp_async16(&Rb[is_v][j][16 * dst_ch], kv_bytes(is_v != 0, s >= 0) + at, ok);
    }
    cp_async_commit();
  };
  auto convert_fp8_v_to_tile = [&]() {
    constexpr int chunks_per_key = HD / 8;
    for (int i = loader_tid; i < KT * chunks_per_key; i += loader_n) {
      const int j = i / chunks_per_key, ch = i % chunks_per_key;
      const uint2 w = *reinterpret_cast<const uint2*>(&Rb[1][j][8 * ch]);
      uint32_t hw[4];
      e4m3x4_to_f16bits(w.x, hw);
      e4m3x4_to_f16bits(w.y, hw + 2);
      const int dst_ch = kSwiz ? (ch ^ (j & 7)) : ch;
      *reinterpret_cast<uint4*>(&Tiles[0][j][8 * dst_ch]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
    }
  };
  auto sync_loader = [&]() {
    if constexpr (SPLIT_WARPS == 2) {
      if (wg_warps == 1) __syncwarp();
      else qsa_bar_sync_64(wg);
    } else {
      if (wg_warps == 1) __syncwarp();
      else __syncthreads();
    }
  };

  float o[KS][4];
#pragma unroll
  for (int mt = 0; mt < KS; ++mt) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  int ve = INT_MIN;

  const int tile_start = (SPLIT_WARPS == 2) ? wg : 0;
  const int tile_step = (SPLIT_WARPS == 2) ? 2 : 1;

  if (tile_start < n_tiles) {
    int cur_s = resolve_tile_slot(tile_start);
    if constexpr (FP8) {
      // FP8 16 KiB/unit pipeline: Rb holds K+V (8 KiB) while PV runs on Tiles[0] (8 KiB); 2 barriers/tile.
      issue_load_fp8(tile_start, cur_s);
      for (int tile = tile_start; tile < n_tiles; tile += tile_step) {
        cp_async_wait<0>();
        sync_loader();  // Rb ready, and previous iter's PV finished reading Tiles[0]

        // Load K and V scales directly into warp registers (overlaps with V unpack and QK MMA).
        float ksc_lane = 0.f, vsc_lane = 0.f;
        if (lane < KT && tile * KT + lane < count) {
          const size_t cell = size_t(cur_s >= 0 ? cur_s : -1 - cur_s) * nkv + kvh;
          ksc_lane = (cur_s >= 0 ? kv.ks : far.ks)[cell];
          vsc_lane = (cur_s >= 0 ? kv.vs : far.vs)[cell];
        }

        convert_fp8_v_to_tile();

        // S^T = K @ Q^T directly from swizzled Rb[0] (zero K smem tile).
        float sp[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int ch0 = kSwiz ? (ks ^ g_lane) : ks;
          const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&Rb[0][g_lane][16 * ch0 + 4 * t_lane]);
          const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&Rb[0][g_lane + 8][16 * ch0 + 4 * t_lane]);
          uint32_t h0[2], h1[2];
          e4m3x4_to_f16bits(w0, h0);
          e4m3x4_to_f16bits(w1, h1);
          const uint32_t a[4] = {h0[0], h1[0], h0[1], h1[1]};
          mma_f16(sp, a, bq[ks]);
        }

        // Online softmax over the 16 keys of this tile.
        const float ksc0 = __shfl_sync(0xffffffffu, ksc_lane, g_lane);
        const float ksc1 = __shfl_sync(0xffffffffu, ksc_lane, g_lane + 8);
        float v[4], tm[2];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int j = e & 1, k_local = g_lane + 8 * (e >> 1);
          const float s = __fmul_rn(sp[e], (e >> 1) ? ksc1 : ksc0);
          v[e] = (cok[j] && tile * KT + k_local < count) ? __fmul_rn(s, cs[j]) : -INFINITY;
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          tm[j] = fmaxf(v[j], v[j + 2]);
#pragma unroll
          for (int x = 4; x < 32; x <<= 1) tm[j] = fmaxf(tm[j], __shfl_xor_sync(0xffffffffu, tm[j], x));
        }
        float corr[2], pv[4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float mn = fmaxf(m[j], tm[j]);
          corr[j] = mn == m[j] ? 1.f : exp2f(m[j] - mn);
          m[j] = mn;
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) pv[e] = v[e] == -INFINITY ? 0.f : exp2f(v[e] - m[e & 1]);
#pragma unroll
        for (int j = 0; j < 2; ++j) l[j] = __fadd_rn(__fmaf_rn(l[j], corr[j], pv[j]), pv[j + 2]);

        sync_loader();  // Tiles[0] ready for PV, and all warps finished reading Rb

        // Prefetch next tile's K+V into Rb overlapped with PV MMA on Tiles[0].
        const int next_tile = tile + tile_step;
        if (next_tile < n_tiles) {
          cur_s = resolve_tile_slot(next_tile);
          issue_load_fp8(next_tile, cur_s);
        }

        // FP8 value-scale power-of-2 tracking + rescale O^T.
        float pscale = kQsaPScale, ocorr = 1.f;
        {
          float big = (lane < KT && tile * KT + lane < count) ? fabsf(vsc_lane) : 0.f;
#pragma unroll
          for (int x = 16; x > 0; x >>= 1) big = fmaxf(big, __shfl_xor_sync(0xffffffffu, big, x));
          int eb = INT_MIN;
          if (big > 0.f) eb = qsa_fp8_vexp(big);
          if (eb > ve) {
            if (ve != INT_MIN) ocorr = qsa_pow2_neg_f32(ve - eb);
            ve = eb;
          }
          if (ve != INT_MIN) pscale = qsa_pow2_f32(kQsaQueryTop - ve);
        }
        const float r0 = __fmul_rn(corr[0], ocorr), r1 = __fmul_rn(corr[1], ocorr);
#pragma unroll
        for (int mt = 0; mt < KS; ++mt) {
          o[mt][0] = __fmul_rn(o[mt][0], r0);
          o[mt][1] = __fmul_rn(o[mt][1], r1);
          o[mt][2] = __fmul_rn(o[mt][2], r0);
          o[mt][3] = __fmul_rn(o[mt][3], r1);
        }

        // Pack P^T as B operand and compute O^T += V^T @ P^T.
        const float vsc0 = __shfl_sync(0xffffffffu, vsc_lane, g_lane);
        const float vsc1 = __shfl_sync(0xffffffffu, vsc_lane, g_lane + 8);
        uint32_t bp[2];
        {
          const float s0 = __fmul_rn(vsc0, pscale), s1 = __fmul_rn(vsc1, pscale);
          bp[0] = movmatrix_trans(pack_f16(__fmul_rn(pv[0], s0), __fmul_rn(pv[1], s0)));
          bp[1] = movmatrix_trans(pack_f16(__fmul_rn(pv[2], s1), __fmul_rn(pv[3], s1)));
        }
        const int r_v = (lane & 7) + ((lane >> 4) << 3);
        const int v_half = (lane >> 3) & 1;
#pragma unroll
        for (int mt = 0; mt < KS; ++mt) {
          const int ch_v = 2 * mt + v_half;
          const int sw_v = kSwiz ? (ch_v ^ (r_v & 7)) : ch_v;
          uint32_t a[4];
          ldmatrix_x4_t(a, &Tiles[0][r_v][8 * sw_v]);
          mma_f16(o[mt], a, bp);
        }
      }
    } else {
      // FP16 2-tile overlapped pipeline (16 KiB/unit): 2 barriers/tile, zero bank conflicts, slots resolved once/tile.
      issue_load_fp16(tile_start, cur_s, false, 0);
      for (int tile = tile_start; tile < n_tiles; tile += tile_step) {
        cp_async_wait<0>();
        sync_loader();  // Tiles[0] ready with K, and previous iter's PV finished reading Tiles[1]
        issue_load_fp16(tile, cur_s, true, 1);  // load V into Tiles[1] overlapped with QK MMA + softmax

        float sp[4] = {0.f, 0.f, 0.f, 0.f};
        const int r_k = lane & 15;
        const int k_half = lane >> 4;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int ch_k = 2 * ks + k_half;
          const int sw_k = kSwiz ? (ch_k ^ (r_k & 7)) : ch_k;
          uint32_t a[4];
          ldmatrix_x4(a, &Tiles[0][r_k][8 * sw_k]);
          mma_f16(sp, a, bq[ks]);
        }

        float v[4], tm[2];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int j = e & 1, k_local = g_lane + 8 * (e >> 1);
          v[e] = (cok[j] && tile * KT + k_local < count) ? __fmul_rn(sp[e], cs[j]) : -INFINITY;
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          tm[j] = fmaxf(v[j], v[j + 2]);
#pragma unroll
          for (int x = 4; x < 32; x <<= 1) tm[j] = fmaxf(tm[j], __shfl_xor_sync(0xffffffffu, tm[j], x));
        }
        float corr[2], pv[4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float mn = fmaxf(m[j], tm[j]);
          corr[j] = mn == m[j] ? 1.f : exp2f(m[j] - mn);
          m[j] = mn;
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) pv[e] = v[e] == -INFINITY ? 0.f : exp2f(v[e] - m[e & 1]);
#pragma unroll
        for (int j = 0; j < 2; ++j) l[j] = __fadd_rn(__fmaf_rn(l[j], corr[j], pv[j]), pv[j + 2]);

        cp_async_wait<0>();
        sync_loader();  // Tiles[1] ready with V, and QK MMA finished reading Tiles[0]

        const int next_tile = tile + tile_step;
        if (next_tile < n_tiles) {
          cur_s = resolve_tile_slot(next_tile);
          issue_load_fp16(next_tile, cur_s, false, 0);  // load next K into Tiles[0] overlapped with PV MMA
        }

#pragma unroll
        for (int mt = 0; mt < KS; ++mt) {
          o[mt][0] = __fmul_rn(o[mt][0], corr[0]);
          o[mt][1] = __fmul_rn(o[mt][1], corr[1]);
          o[mt][2] = __fmul_rn(o[mt][2], corr[0]);
          o[mt][3] = __fmul_rn(o[mt][3], corr[1]);
        }
        uint32_t bp[2];
        bp[0] = movmatrix_trans(pack_f16(__fmul_rn(pv[0], kQsaPScale), __fmul_rn(pv[1], kQsaPScale)));
        bp[1] = movmatrix_trans(pack_f16(__fmul_rn(pv[2], kQsaPScale), __fmul_rn(pv[3], kQsaPScale)));
        const int r_v = (lane & 7) + ((lane >> 4) << 3);
        const int v_half = (lane >> 3) & 1;
#pragma unroll
        for (int mt = 0; mt < KS; ++mt) {
          const int ch_v = 2 * mt + v_half;
          const int sw_v = kSwiz ? (ch_v ^ (r_v & 7)) : ch_v;
          uint32_t a[4];
          ldmatrix_x4_t(a, &Tiles[1][r_v][8 * sw_v]);
          mma_f16(o[mt], a, bp);
        }
      }
    }
  }

  // Reduce l[j] across the 8 key-lanes of each column.
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) l[j] = __fadd_rn(l[j], __shfl_xor_sync(0xffffffffu, l[j], x));

  const float unscale = FP8 ? (ve != INT_MIN ? qsa_pow2_f32(ve - kQsaQueryTop) : 0.f) : (1.f / kQsaPScale);

  if constexpr (SPLIT_WARPS == 2) {
    // Reuse sm_raw for deterministic warp-group 0 + warp-group 1 merge (<= 16.5 KiB for HT <= 2, HD <= 256).
    __syncthreads();
    const int merge_heads = wg_warps * 8;
    float* merge_m = reinterpret_cast<float*>(sm_raw);
    float* merge_l = merge_m + merge_heads;
    float* merge_o = merge_l + merge_heads;
    if (wg == 1) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        if (!cok[j]) continue;
        const int hl = h_base + 2 * t_lane + j;
        if (g_lane == 0) {
          merge_m[hl] = m[j];
          merge_l[hl] = l[j];
        }
        float* mo = merge_o + hl * HD;
#pragma unroll
        for (int mt = 0; mt < KS; ++mt) {
          mo[16 * mt + g_lane] = o[mt][j] * unscale;
          mo[16 * mt + g_lane + 8] = o[mt][2 + j] * unscale;
        }
      }
    }
    __syncthreads();
    if (wg == 0) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        if (!cok[j]) continue;
        const int hl = h_base + 2 * t_lane + j;
        const int h = kvh * G + hl;
        const float m0 = m[j], l0 = l[j];
        const float m1 = merge_m[hl], l1 = merge_l[hl];
        const float top = fmaxf(m0, m1);
        const float f0 = m0 == -INFINITY ? 0.f : exp2f(m0 - top);
        const float f1 = m1 == -INFINITY ? 0.f : exp2f(m1 - top);
        const float total = l0 * f0 + l1 * f1;
        const float inv = total > 0.f ? 1.f / total : 0.f;
        const float* mo = merge_o + hl * HD;
#pragma unroll
        for (int mt = 0; mt < KS; ++mt) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int d = 16 * mt + g_lane + 8 * half;
            const float o0 = o[mt][2 * half + j] * unscale;
            const float o1 = mo[d];
            float val = (o0 * f0 + o1 * f1) * inv;
            if (gate) val *= 1.f / (1.f + expf(-gate[size_t(r) * ld + h * HD + d]));
            out[(size_t(r) * nh + h) * HD + d] = val;
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      if (!cok[j]) continue;
      const int h = kvh * G + h_base + 2 * t_lane + j;
      const float inv = l[j] > 0.f ? (unscale / l[j]) : 0.f;
#pragma unroll
      for (int mt = 0; mt < KS; ++mt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int d = 16 * mt + g_lane + 8 * half;
          float val = o[mt][2 * half + j] * inv;
          if (gate) val *= 1.f / (1.f + expf(-gate[size_t(r) * ld + h * HD + d]));
          out[(size_t(r) * nh + h) * HD + d] = val;
        }
      }
    }
  }
}

int qsa_decode_splits(int keep, int group, int max_splits) {
  if (max_splits <= 1) return 1;
  const int target = std::clamp((keep * group + 63) / 64, 1, kQsaDecodeSplits);
  return std::min(target, max_splits);
}

template <int D, int H, int PREC>
void launch_score_tc_parts(SparseIndex ix, const float* proj, IndexCache cache, int first, int n, float* scores,
                           int stride, const DevParams* p, cudaStream_t st) {
  constexpr int PARTS = (PREC == kIndexFp32) ? 2 : 1;
  constexpr int WARPS = 8;
  constexpr int RM = (PARTS == 1 && D <= 128) ? 2 : 1;
  constexpr int BM_ROWS = WARPS * RM * (16 / H);
  constexpr int BN = (D == 256 && PARTS == 2) ? 16 : 32;
  constexpr size_t smem =
      (PREC == kIndexFp16) ? (size_t(2) * BN * (D + 8) * sizeof(kv16))
      : (PREC == kIndexFp8) ? (size_t(2) * BN * (D + 16) + size_t(2) * BN * sizeof(float))
                            : (size_t(2) * BN * (D + 8) * sizeof(float));
  const int gx = std::min((stride + BN - 1) / BN, 256);
  const int gy = (n + BM_ROWS - 1) / BM_ROWS;
  k_score_groups_tc<D, H, PREC, PARTS><<<dim3(gx, gy), WARPS * 32, smem, st>>>(ix, proj, cache, first, n, scores,
                                                                                stride, p);
}

template <int D, int H>
void launch_score_tc_prec(SparseIndex ix, const float* proj, IndexCache cache, int first, int n, float* scores,
                          int stride, const DevParams* p, cudaStream_t st) {
  if (cache.prec == kIndexFp32) launch_score_tc_parts<D, H, kIndexFp32>(ix, proj, cache, first, n, scores, stride, p, st);
  else if (cache.prec == kIndexFp16) launch_score_tc_parts<D, H, kIndexFp16>(ix, proj, cache, first, n, scores, stride, p, st);
  else launch_score_tc_parts<D, H, kIndexFp8>(ix, proj, cache, first, n, scores, stride, p, st);
}

template <int D>
void launch_score_tc_heads(SparseIndex ix, const float* proj, IndexCache cache, int first, int n, float* scores,
                           int stride, const DevParams* p, cudaStream_t st) {
  if (ix.heads == 1) launch_score_tc_prec<D, 1>(ix, proj, cache, first, n, scores, stride, p, st);
  else if (ix.heads == 2) launch_score_tc_prec<D, 2>(ix, proj, cache, first, n, scores, stride, p, st);
  else if (ix.heads == 4) launch_score_tc_prec<D, 4>(ix, proj, cache, first, n, scores, stride, p, st);
  else launch_score_tc_prec<D, 8>(ix, proj, cache, first, n, scores, stride, p, st);
}

template <int E>
void launch_score_vec_prec(SparseIndex ix, const float* proj, IndexCache cache, int first, int n, float* scores,
                           int stride, const DevParams* p, const TreeRows* tree, cudaStream_t st) {
  constexpr size_t kVecSharedCap = 48 << 10;
  const size_t row_bytes = size_t(ix.heads) * ix.dim * sizeof(float);
  const size_t wb_bytes = size_t(kScoreWarps) * ix.dim * sizeof(float);
  const int max_sub = std::max(1, int((kVecSharedCap - wb_bytes) / row_bytes));
  const int blocks = std::min((stride + kScoreWarps - 1) / kScoreWarps, 2048);
  for (int off = 0; off < n; off += max_sub) {
    const int sub = std::min(max_sub, n - off);
    const size_t shared = size_t(sub) * row_bytes + wb_bytes;
    float* s_ptr = scores + size_t(off) * stride;
    if (cache.prec == kIndexFp32)
      k_score_groups_vec<E, kIndexFp32><<<blocks, kScoreWarps * 32, shared, st>>>(ix, proj, cache, first + off, sub,
                                                                                  s_ptr, stride, p, tree);
    else if (cache.prec == kIndexFp16)
      k_score_groups_vec<E, kIndexFp16><<<blocks, kScoreWarps * 32, shared, st>>>(ix, proj, cache, first + off, sub,
                                                                                  s_ptr, stride, p, tree);
    else
      k_score_groups_vec<E, kIndexFp8><<<blocks, kScoreWarps * 32, shared, st>>>(ix, proj, cache, first + off, sub,
                                                                                 s_ptr, stride, p, tree);
  }
}

template <int HD, bool FP8>
void launch_decode_gqa_gh(SparseIndex ix, const int* selected, const float* q, KvRef kv, const int* group_to_slot,
                          const KvRef& far, int nh, int nkv, const float* gate, int ld, float* out, float* part,
                          int first, int n, int splits, const DevParams* p, const TreeRows* tree, cudaStream_t st) {
  const int G = nh / nkv;
  auto run = [&](auto gh_tag) {
    constexpr int GH = decltype(gh_tag)::value;
    const int head_groups = (G + GH - 1) / GH;
    k_qsa_attend_decode_gqa<HD, GH, FP8><<<dim3(n, nkv * head_groups, splits), kQsaDecWarps * 32, 0, st>>>(
        ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, part, first, p, tree);
  };
  if (G <= 1) run(std::integral_constant<int, 1>{});
  else if (G <= 2) run(std::integral_constant<int, 2>{});
  else if (G <= 4) run(std::integral_constant<int, 4>{});
  else if (G <= 6) run(std::integral_constant<int, 6>{});
  else if (G <= 8) run(std::integral_constant<int, 8>{});
  else if (G <= 12) run(std::integral_constant<int, 12>{});
  else run(std::integral_constant<int, 8>{});
}

template <int HD, bool FP8>
void launch_prefill_tc(SparseIndex ix, const int* selected, const float* q, KvRef kv, const int* group_to_slot,
                       const KvRef& far, int nh, int nkv, const float* gate, int ld, float* out, int first, int n,
                       const DevParams* p, cudaStream_t st) {
  constexpr int KT = 16;
  constexpr bool kSwiz = (HD >= 128);
  constexpr int LD = kSwiz ? HD : (HD + 8);
  constexpr int RS = kSwiz ? HD : (HD + 16);
  constexpr size_t kTileBytes = size_t(KT) * LD * sizeof(kv16);
  constexpr size_t kRbBytes = size_t(2) * KT * RS;
  constexpr size_t kUnitBytes = FP8 ? (kTileBytes + kRbBytes) : (2 * kTileBytes);
  const int G = nh / nkv;
  const int HT = (G + 7) / 8;
  if (HT <= 2) {
    const size_t smem = std::max(2 * kUnitBytes, size_t(HT * 8) * (HD + 2) * sizeof(float));
    k_qsa_attend_prefill_tc<HD, FP8, 2><<<dim3(nkv, n), HT * 64, smem, st>>>(ix, selected, q, kv, group_to_slot, far,
                                                                             nh, nkv, gate, ld, out, first, p);
  } else if (HT <= 4) {
    k_qsa_attend_prefill_tc<HD, FP8, 1><<<dim3(nkv, n), HT * 32, kUnitBytes, st>>>(
        ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, first, p);
  } else {
    k_qsa_attend_prefill_tc<HD, FP8, 1><<<dim3(nkv * HT, n), 32, kUnitBytes, st>>>(
        ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, first, p);
  }
}

template <bool FP8>
void launch_prefill_tc_hd(int hd, SparseIndex ix, const int* selected, const float* q, KvRef kv,
                          const int* group_to_slot, const KvRef& far, int nh, int nkv, const float* gate, int ld,
                          float* out, int first, int n, const DevParams* p, cudaStream_t st) {
  auto run = [&](auto hd_tag) {
    launch_prefill_tc<decltype(hd_tag)::value, FP8>(ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out,
                                                     first, n, p, st);
  };
  if (hd == 32) run(std::integral_constant<int, 32>{});
  else if (hd == 64) run(std::integral_constant<int, 64>{});
  else if (hd == 128) run(std::integral_constant<int, 128>{});
  else run(std::integral_constant<int, 256>{});
}

template <bool FP8>
void launch_decode_gqa_hd(int hd, SparseIndex ix, const int* selected, const float* q, KvRef kv,
                          const int* group_to_slot, const KvRef& far, int nh, int nkv, const float* gate, int ld,
                          float* out, float* part, int first, int n, int splits, const DevParams* p,
                          const TreeRows* tree, cudaStream_t st) {
  auto run = [&](auto hd_tag) {
    launch_decode_gqa_gh<decltype(hd_tag)::value, FP8>(ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out,
                                                        part, first, n, splits, p, tree, st);
  };
  if (hd == 32) run(std::integral_constant<int, 32>{});
  else if (hd == 64) run(std::integral_constant<int, 64>{});
  else if (hd == 128) run(std::integral_constant<int, 128>{});
  else run(std::integral_constant<int, 256>{});
}

}  // namespace

bool index_fits(int heads, int dim) {
  return heads > 0 && dim > 0 && dim <= 256 && size_t(heads) * size_t(dim) <= 4096;
}

void qsa_write_index(SparseIndex ix, float* proj, IndexCache cache, int rows, const DevParams* p, const TreeRows* tree,
                     cudaStream_t st) {
  if (rows <= 0) return;
  const int threads = (ix.dim + 31) / 32 * 32;
  const size_t w_smem = size_t(std::max(threads, ix.dim)) * sizeof(float);
  const bool fuse_single = (rows == 1 && tree == nullptr);
  const int max_step = (tree == nullptr && cache.raw_ring > ix.group) ? (cache.raw_ring - ix.group + 1) : rows;
  auto run_write = [&](auto e_tag) {
    constexpr int E = decltype(e_tag)::value;
    for (int row_off = 0; row_off < rows; row_off += max_step) {
      const int n = std::min(max_step, rows - row_off);
      k_write_index<E><<<dim3(ix.heads + 1, n), threads, w_smem, st>>>(ix, proj, cache, row_off, p, tree, fuse_single);
      if (!fuse_single && tree == nullptr && cache.max_groups > 0) {
        const int max_new = (n + ix.group - 1) / ix.group;
        const int blocks = (max_new + kMatWarps - 1) / kMatWarps;
        k_materialize_groups<E><<<blocks, kMatWarps * 32, size_t(kMatWarps) * ix.dim * sizeof(float), st>>>(
            ix, cache, row_off, n, p, tree);
      }
    }
  };
  if (ix.dim <= 32) run_write(std::integral_constant<int, 1>{});
  else if (ix.dim <= 64) run_write(std::integral_constant<int, 2>{});
  else if (ix.dim <= 128) run_write(std::integral_constant<int, 4>{});
  else run_write(std::integral_constant<int, 8>{});
}

void qsa_score_and_select(SparseIndex ix, const float* proj, IndexCache cache, int first, int n, float* scores,
                          int stride, int* selected, const DevParams* p, const TreeRows* tree, cudaStream_t st,
                          bool prefill_tc, void* select_scratch) {
  if (n <= 0) return;
  const bool use_tc = prefill_tc && tree == nullptr &&
                      (ix.dim == 32 || ix.dim == 64 || ix.dim == 128 || ix.dim == 256) &&
                      (ix.heads == 1 || ix.heads == 2 || ix.heads == 4 || ix.heads == 8);
  if (use_tc) {
    if (ix.dim == 32) launch_score_tc_heads<32>(ix, proj, cache, first, n, scores, stride, p, st);
    else if (ix.dim == 64) launch_score_tc_heads<64>(ix, proj, cache, first, n, scores, stride, p, st);
    else if (ix.dim == 128) launch_score_tc_heads<128>(ix, proj, cache, first, n, scores, stride, p, st);
    else launch_score_tc_heads<256>(ix, proj, cache, first, n, scores, stride, p, st);
  } else {
    if (ix.dim <= 32) launch_score_vec_prec<1>(ix, proj, cache, first, n, scores, stride, p, tree, st);
    else if (ix.dim <= 64) launch_score_vec_prec<2>(ix, proj, cache, first, n, scores, stride, p, tree, st);
    else if (ix.dim <= 128) launch_score_vec_prec<4>(ix, proj, cache, first, n, scores, stride, p, tree, st);
    else launch_score_vec_prec<8>(ix, proj, cache, first, n, scores, stride, p, tree, st);
  }

  if (stride > kQsaSelectSplitMin && n <= FLYX_MAX_ROWS && select_scratch != nullptr) {
    const size_t cand_elems = size_t(n) * kQsaSelectChunks * ix.keep;
    float* cand_scores = static_cast<float*>(select_scratch);
    int* cand_ids = reinterpret_cast<int*>(cand_scores + cand_elems);
    int* cand_counts = cand_ids + cand_elems;
    k_select_groups_stage1<<<dim3(kQsaSelectChunks, n), kSelectStage1Threads, 0, st>>>(
        ix, scores, stride, cand_scores, cand_ids, cand_counts, first, p, tree);
    k_select_groups_stage2<<<n, kSelectThreads, 0, st>>>(ix, cand_scores, cand_ids, cand_counts, selected, first, p,
                                                         tree);
  } else {
    k_select_groups_1stage<<<n, kSelectThreads, 0, st>>>(ix, scores, stride, selected, first, p, tree);
  }
}

void qsa_selected_attention(SparseIndex ix, const int* selected, const float* q, KvRef kv, int nh, int nkv, int hd,
                            const float* gate, int ld, float* out, int first, int n, const DevParams* p,
                            const TreeRows* tree, cudaStream_t st, float* part, int max_splits, bool prefill_tc,
                            const int* group_to_slot, KvRef far) {
  if (n <= 0) return;
  const bool fp8 = kv.fp8();
  const bool use_tc = prefill_tc && tree == nullptr && (hd == 32 || hd == 64 || hd == 128 || hd == 256);
  if (use_tc) {
    if (fp8)
      launch_prefill_tc_hd<true>(hd, ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, first, n, p, st);
    else
      launch_prefill_tc_hd<false>(hd, ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, first, n, p, st);
    return;
  }
  // The decode / narrow kernel: its splits by the layer's keep alone, and FLYX_MAX_ROWS rows a launch where it splits
  // (what `part` holds: the rows' output does not depend on which launch takes them).
  const int splits = (part != nullptr) ? qsa_decode_splits(ix.keep, ix.group, max_splits) : 1;
  const int step = splits > 1 ? FLYX_MAX_ROWS : n;
  for (int at = 0; at < n; at += step) {
    const int m = std::min(step, n - at);
    const int* rows_selected = selected + size_t(at) * ix.keep;
    if (fp8)
      launch_decode_gqa_hd<true>(hd, ix, rows_selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, part,
                                 first + at, m, splits, p, tree, st);
    else
      launch_decode_gqa_hd<false>(hd, ix, rows_selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, part,
                                  first + at, m, splits, p, tree, st);
    if (splits > 1) {
      const int combine_threads = std::min(256, std::max(32, hd));
      k_qsa_attend_combine<<<dim3(nh, m), combine_threads, 0, st>>>(part, gate, ld, out, nh, hd, first + at, splits);
    }
  }
}

void indexed_attention(SparseIndex ix, float* proj, IndexCache cache, float* scores, int stride, int* selected,
                       const float* q, KvRef kv, int nh, int nkv, int hd, const float* gate, int ld, float* out,
                       int rows, const DevParams* p, const TreeRows* tree, cudaStream_t st, int tile, float* part,
                       int max_splits, bool prefill_tc, void* select_scratch, const QsaCache* qsa) {
  if (rows <= 0) return;
  qsa_write_index(ix, proj, cache, rows, p, tree, st);
  const int step = std::max(1, tile);
  for (int first = 0; first < rows; first += step) {
    const int n = std::min(step, rows - first);
    qsa_score_and_select(ix, proj, cache, first, n, scores, stride, selected, p, tree, st, prefill_tc, select_scratch);
    if (!qsa) {
      qsa_selected_attention(ix, selected, q, kv, nh, nkv, hd, gate, ld, out, first, n, p, tree, st, part, max_splits,
                             prefill_tc);
      continue;
    }
    // K/V in host memory: the cache's slots and spill cells hold kQsaCacheTile rows' groups at a time.  The same
    // kernels as on the device, the same rows to each launch's bits (they depend on a row's own positions alone).
    for (int at = 0; at < n; at += kQsaCacheTile) {
      const int m = std::min(kQsaCacheTile, n - at);
      const int* rows_selected = selected + size_t(at) * ix.keep;
      qsa_prepare(*qsa, rows_selected, first + at, m, rows, kv, p, tree, st);
      qsa_selected_attention(ix, rows_selected, q, kv, nh, nkv, hd, gate, ld, out, first + at, m, p, tree, st, part,
                             max_splits, prefill_tc, qsa->map, qsa->spill);
    }
  }
}

void index_keys(SparseIndex ix, float* proj, IndexCache cache, int rows, const DevParams* p, cudaStream_t st) {
  qsa_write_index(ix, proj, cache, rows, p, nullptr, st);
}

void compact_index(SparseIndex ix, IndexCache cache, const DevParams* p, const TreeRows* tree, cudaStream_t st) {
  const size_t smem = size_t(kMatWarps) * ix.dim * sizeof(float);
  if (ix.dim <= 32) k_compact_and_materialize<1><<<1, kMatWarps * 32, smem, st>>>(ix, cache, p, tree);
  else if (ix.dim <= 64) k_compact_and_materialize<2><<<1, kMatWarps * 32, smem, st>>>(ix, cache, p, tree);
  else if (ix.dim <= 128) k_compact_and_materialize<4><<<1, kMatWarps * 32, smem, st>>>(ix, cache, p, tree);
  else k_compact_and_materialize<8><<<1, kMatWarps * 32, smem, st>>>(ix, cache, p, tree);
}

}  // namespace flyx::cuda
