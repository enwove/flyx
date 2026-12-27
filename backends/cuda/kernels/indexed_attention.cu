// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// QSA (Query-Selected Attention): materialized group_keys indexer cache, Tensor Core & vectorized scoring,
// 1-stage / 2-stage radix selection and a long row's bracketed select (k_select_long), and GQA-grouped decode
// (Split-K) + prefill (Tensor Core) selected attention, reading a QSA cache's cells where its K/V is in host memory
// (qsa_cache.cu: group_to_slot, its spill cells, the ring).
// DeepSeek's lightning indexer (DSA: SparseIndex::mode) runs on the same stages at group 1: its keys
// (k_dsa_write_keys), its weighted scores (a prompt pass's chain at 128 dims on the lane-octet scorer's DSA instance,
// every other launch on the vector scorer's: the same bits; under KernelOptions::flash_fp8 a prompt pass's on FP8
// tensor cores, indexer_fp8.cu) and a select over a 32-bit key (DsaKey).

#include <algorithm>
#include <climits>
#include <cstdint>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/table_reach.cuh"
#include "backends/cuda/kernels/indexer_fp8.h"
#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/qsa.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/qsa_store.cuh"

namespace flyx::cuda {
namespace {

constexpr int kScoreWarps = 8;
constexpr int kMatWarps = 8;
constexpr int kQsaDecWarps = 4;
constexpr int kSelectThreads = 512;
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

// FP8 scales and absolute maxima are nonnegative. Their binary32 bit patterns have the same order.
__device__ __forceinline__ float warp_max_nonnegative(float v) {
  return __int_as_float(__reduce_max_sync(0xffffffffu, __float_as_int(v)));
}

// Pair i's inverse rotary frequency: from `rope`, rope_table's factors for the indexer's (theta, rot, yarn) (made with
// rope_inv itself: the same bits), else rope_inv's float64 pow (a configuration never registered).  The launchers look
// the table up; it never changes while a kernel runs, so a kernel may read it before pdl_wait.
__device__ __forceinline__ double index_rope_inv(const double* rope, int i, const SparseIndex& ix) {
  return rope ? rope[i] : rope_inv(i, ix.rot, ix.theta, ix.rope.yarn);
}

__device__ float prepare_query(float raw, float* sh, SparseIndex ix, const float* weights, const int* coords,
                               const double* rope) {
  const int d = threadIdx.x;
  const float scale = rsqrtf(block_sum(raw * raw) / ix.dim + ix.eps);
  const float v = d < ix.dim ? raw * scale * (ix.offset + weights[d]) : 0.f;
  sh[d] = v;
  __syncthreads();
  if (d >= ix.rot) return v;
  const int half = ix.rot / 2, i = d % half;
  float c, s;
  rope_cs_inv(coords[axis(i, ix.rope)], index_rope_inv(rope, i, ix), &c, &s, ix.rope.yarn.mscale());
  return d < half ? v * c - sh[i + half] * s : v * c + sh[i] * s;
}

// Compute a group's pooled, normalized, rotated key in one warp (lane owns d = lane + 32 * e), using `wb` (dim floats
// of shared memory) for the rotary exchange.  Used identically by single-row write_index fusion, multi-row
// materialize_groups, tree compact_index, and tree-crossing score_groups so every path yields bit-identical keys.
template <int E, bool TREE>
__device__ void compute_group_key_warp(const SparseIndex& ix, const IndexCache& cache, const TreeRows* tree, int r,
                                       int base, int g, float* wb, const double* rope, float (&k)[E]) {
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
    rope_cs_inv(coords[axis(i, ix.rope)], index_rope_inv(rope, i, ix), &c, &s, ix.rope.yarn.mscale());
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
    amax = warp_max_nonnegative(amax);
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
    amax = warp_max_nonnegative(amax);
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

// DSA: the key of position `pos` (a group of one) in one warp as compute_group_key_warp gives a QSA group's
// (lane d = lane + 32 * e), read from the raw ring, which holds it normed and rounded (k_dsa_write_keys); on a tree
// row r's path, from the slot of its ancestor there.
template <int E, bool TREE>
__device__ void dsa_raw_key_warp(const SparseIndex& ix, const IndexCache& cache, const TreeRows* tree, int r, int base,
                                 int pos, float (&k)[E]) {
  const int lane = threadIdx.x & 31;
  const int slot = (TREE ? tree_slot(tree, r, base, pos) : pos) % cache.raw_ring;
  const float* key = cache.raw + size_t(slot) * (ix.dim + 3);
#pragma unroll
  for (int e = 0; e < E; ++e) {
    const int d = lane + 32 * e;
    k[e] = d < ix.dim ? key[d] : 0.f;
  }
}

// ---- Stage 1: write_index + materialize_groups + compact_index ---------------------------------------

inline Launch qsa_launch(const Launch& L, cudaStream_t st) {
  Launch l = L;
  l.st = st;
  return l;
}

template <int E>
__global__ void k_write_index(SparseIndex ix, float* proj, IndexCache cache, int row_off, const DevParams* p,
                              const TreeRows* tree, bool fuse_single, const double* rope) {
  pdl_wait();
  pdl_trigger();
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
        compute_group_key_warp<E, false>(ix, cache, nullptr, 0, base, g, sh, rope, k);
        store_group_key_warp<E>(cache, g, ix.dim, k);
      }
    }
  } else {
    const float v = prepare_query(d < ix.dim ? src[d] : 0.f, sh, ix, ix.qn, coords, rope);
    if (d < ix.dim) src[d] = v;
  }
}

template <int E>
__global__ void __launch_bounds__(kMatWarps * 32)
    k_materialize_groups(SparseIndex ix, IndexCache cache, int row_off, int rows, const DevParams* p,
                         const TreeRows* tree, const double* rope) {
  pdl_wait();
  pdl_trigger();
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
  compute_group_key_warp<E, false>(ix, cache, nullptr, 0, base, g, wb, rope, k);
  store_group_key_warp<E>(cache, g, ix.dim, k);
}

// One warp a block: a round's one or two new groups take as many SMs, a prompt pass's groups kMatPassBlocks of them
// (where no table holds the rotary factors, a warp's float64 pows ahead of pdl_wait hold an SM's few float64 units for
// microseconds).
constexpr int kMatPassWarps = 1;
constexpr int kMatPassBlocks = 1120;

// Multi-row non-tree group materialization reading new keys directly from `proj` (and `cache.raw` only for any
// incomplete leading group prefix with pos < base), reading the rotary factors (index_rope_inv) once per warp before
// looping over groups.
// Runs before k_write_index_pass updates `cache.raw` so the leading prefix in `cache.raw` stays untouched; yields
// bit-identical group keys to the chunked k_write_index + k_materialize_groups loop.
template <int E>
__global__ void __launch_bounds__(kMatPassWarps * 32)
    k_materialize_groups_pass(SparseIndex ix, const float* proj, IndexCache cache, int rows, const DevParams* p,
                              const double* rope) {
  extern __shared__ float sh[];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  float* wb = sh + size_t(warp) * ix.dim;

  const int raw_w = ix.dim + 3;
  const int half = ix.rot / 2;
  const float mscale = ix.rope.yarn.mscale();
  double inv[E];
  float kn_w[E];
#pragma unroll
  for (int e = 0; e < E; ++e) {
    const int d = lane + 32 * e;
    kn_w[e] = d < ix.dim ? (ix.offset + ix.kn[d]) : 0.f;
    inv[e] = d < ix.rot ? index_rope_inv(rope, d % half, ix) : 0.0;
  }
  pdl_wait();
  pdl_trigger();

  const int base = p->position;
  const int g_first = base / ix.group;
  const int g_end = min((base + rows) / ix.group, cache.max_groups);
  const int total_g = g_end - g_first;
  if (total_g <= 0) return;
  const int rope_delta = p->rope_delta;

  const int step = int(gridDim.x) * kMatPassWarps;
  for (int wid = int(blockIdx.x) * kMatPassWarps + warp; wid < total_g; wid += step) {
    const int g = g_first + wid;
    float sum[E] = {};
    int coords[3] = {0, 0, 0};
    for (int j = 0; j < ix.group; ++j) {
      const int pos = g * ix.group + j;
      const float* key;
      if (pos < base) {
        const int slot = pos % cache.raw_ring;
        key = cache.raw + size_t(slot) * raw_w;
        if (j == 0) {
          for (int a = 0; a < 3; ++a) coords[a] = __float_as_int(key[ix.dim + a]);
        }
      } else {
        const int r = pos - base;
        key = proj + (size_t(r) * (ix.heads + 1) + ix.heads) * ix.dim;
        if (j == 0) {
          const int rpos = pos + rope_delta;
          for (int a = 0; a < 3; ++a) coords[a] = ix.rope.pos_3d ? ix.rope.pos_3d[3 * r + a] : rpos;
        }
      }
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const int d = lane + 32 * e;
        if (d < ix.dim) sum[e] += key[d];
      }
    }
    float squares = 0.f;
#pragma unroll
    for (int e = 0; e < E; ++e) {
      sum[e] /= ix.group;
      squares += sum[e] * sum[e];
    }
    const float scale = rsqrtf(warp_sum(squares) / ix.dim + ix.eps);
    float k[E];
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const int d = lane + 32 * e;
      k[e] = d < ix.dim ? sum[e] * scale * kn_w[e] : 0.f;
      if (d < ix.dim) wb[d] = k[e];
    }
    __syncwarp();
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const int d = lane + 32 * e;
      if (d >= ix.rot) continue;
      const int i = d % half;
      float c, s;
      rope_cs_inv(coords[axis(i, ix.rope)], inv[e], &c, &s, mscale);
      k[e] = d < half ? k[e] * c - wb[i + half] * s : k[e] * c + wb[i] * s;
    }
    __syncwarp();
    store_group_key_warp<E>(cache, g, ix.dim, k);
  }
}

// Multi-row non-tree query preparation + trailing raw-ring update: parallelizes across (head, row_block) in
// dim3(ix.heads + 1, gy) (blockIdx.x < ix.heads normalizes & rotates query head h, blockIdx.x == ix.heads writes the
// final min(rows, raw_ring) raw keys into cache.raw).  Reads the rotary factors (index_rope_inv) and query norm weights
// before pdl_wait() so setup overlaps the preceding kernel; yields 0-ULP bit-identical proj and final cache.raw to
// k_write_index.
__global__ void k_write_index_pass(SparseIndex ix, float* proj, IndexCache cache, int rows, const DevParams* p,
                                   const double* rope) {
  extern __shared__ float sh[];
  const int h = int(blockIdx.x);
  const int d = threadIdx.x;
  if (h == ix.heads) {
    pdl_wait();
    pdl_trigger();
    if (cache.raw_ring <= 0) return;
    const int base = p->position;
    const int rope_delta = p->rope_delta;
    const int raw_start = max(0, rows - cache.raw_ring);
    const int raw_w = ix.dim + 3;
    for (int r = raw_start + int(blockIdx.y); r < rows; r += int(gridDim.y)) {
      const int rpos = base + r + rope_delta;
      const float* ksrc = proj + (size_t(r) * (ix.heads + 1) + ix.heads) * ix.dim;
      const int slot = (base + r) % cache.raw_ring;
      float* dst = cache.raw + size_t(slot) * raw_w;
      if (d < ix.dim) dst[d] = ksrc[d];
      if (d < 3) dst[ix.dim + d] = __int_as_float(ix.rope.pos_3d ? ix.rope.pos_3d[3 * r + d] : rpos);
    }
    return;
  }

  const int half = ix.rot / 2;
  const int pair_i = d < ix.rot ? (d % half) : 0;
  const int pair_axis = d < ix.rot ? axis(pair_i, ix.rope) : 0;
  const double inv = d < ix.rot ? index_rope_inv(rope, pair_i, ix) : 0.0;
  const float mscale = ix.rope.yarn.mscale();
  const float qw = d < ix.dim ? (ix.offset + ix.qn[d]) : 0.f;
  pdl_wait();
  pdl_trigger();

  const int base = p->position;
  const int rope_delta = p->rope_delta;
  for (int r = int(blockIdx.y); r < rows; r += int(gridDim.y)) {
    const int rpos = base + r + rope_delta;
    float c = 1.f, s = 0.f;
    if (d < ix.rot) {
      const int coord = ix.rope.pos_3d ? ix.rope.pos_3d[3 * r + pair_axis] : rpos;
      rope_cs_inv(coord, inv, &c, &s, mscale);
    }
    float* src = proj + (size_t(r) * (ix.heads + 1) + h) * ix.dim;
    const float raw = d < ix.dim ? src[d] : 0.f;
    const float scale = rsqrtf(block_sum(raw * raw) / ix.dim + ix.eps);
    const float v = d < ix.dim ? raw * scale * qw : 0.f;
    sh[d] = v;
    __syncthreads();
    const float out_v = d < ix.rot ? (d < half ? v * c - sh[pair_i + half] * s : v * c + sh[pair_i] * s) : v;
    if (d < ix.dim) src[d] = out_v;
  }
}

// DSA: rows' index keys, a warp a row (lane d = lane + 32 * e, as a group's key in the warp kernels above).
// The row's projected key (its row of ix.key, else proj's last dim values) through a LayerNorm in float32 over fixed
// trees: the mean, then the variance from the deviations (each lane's values in order, then warp_sum), y = (x - mean)
// rsqrt(var + k_eps) kn + kb, rounded to binary16 (kv16_of, saturating as ops::round_kv16) where key_bits is 16.  The
// key goes to the raw ring (float32, the rounded value; its 3 coordinates 0) for rows from raw_lo on (a pass's last
// raw_ring rows: the ring would drop the ones before them) and, off a tree, to cache.groups at the row's position at
// cache.prec (a group of one is complete at once).  A row at a negative position writes none: the row before position 0
// of an MTP layer's context, every row of a round that did nothing (params_at's skip_if_noop).  The queries stay as
// projected.  A row's key does not depend on its pass or the rows beside it (R, K).
constexpr int kDsaWriteWarps = 4;

template <int E>
__global__ void __launch_bounds__(kDsaWriteWarps * 32)
    k_dsa_write_keys(SparseIndex ix, const float* proj, IndexCache cache, int rows, int raw_lo, const DevParams* p,
                     const TreeRows* tree) {
  const int lane = threadIdx.x & 31;
  float kw[E], kb[E];
#pragma unroll
  for (int e = 0; e < E; ++e) {
    const int d = lane + 32 * e;
    kw[e] = d < ix.dim ? ix.kn[d] : 0.f;
    kb[e] = d < ix.dim ? ix.kb[d] : 0.f;
  }
  pdl_wait();
  pdl_trigger();
  const int base = p->position;
  const bool in_tree = tree_on(tree);
  const float n = float(ix.dim);
  for (int r = int(blockIdx.x) * kDsaWriteWarps + (threadIdx.x >> 5); r < rows;
       r += int(gridDim.x) * kDsaWriteWarps) {
    if (base + r < 0) continue;
    const float* src = ix.key ? ix.key + size_t(r) * ix.ldk : proj + (size_t(r) * (ix.heads + 1) + ix.heads) * ix.dim;
    float x[E], sum = 0.f;
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const int d = lane + 32 * e;
      x[e] = d < ix.dim ? src[d] : 0.f;
      sum = __fadd_rn(sum, x[e]);
    }
    const float mean = __fdiv_rn(warp_sum(sum), n);
    float squares = 0.f;
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const float c = lane + 32 * e < ix.dim ? __fsub_rn(x[e], mean) : 0.f;
      squares = __fmaf_rn(c, c, squares);
    }
    const float inv = rsqrtf(__fadd_rn(__fdiv_rn(warp_sum(squares), n), ix.k_eps));
    float k[E];
#pragma unroll
    for (int e = 0; e < E; ++e) {
      const float y = __fmaf_rn(__fmul_rn(__fsub_rn(x[e], mean), inv), kw[e], kb[e]);
      k[e] = ix.key_bits == 16 ? __half2float(kv16_of(y)) : y;
    }
    if (r >= raw_lo) {
      float* dst = cache.raw + size_t((base + r) % cache.raw_ring) * (ix.dim + 3);
#pragma unroll
      for (int e = 0; e < E; ++e)
        if (lane + 32 * e < ix.dim) dst[lane + 32 * e] = k[e];
      if (lane < 3) dst[ix.dim + lane] = 0.f;
    }
    if (!in_tree && base + r < cache.max_groups) store_group_key_warp<E>(cache, base + r, ix.dim, k);
  }
}

// After a round: the accepted rows' raw entries moved to their positions in the ring, then the groups they complete
// cached (DSA: a position a group, its key read back from the ring).
template <int E, bool DSA = false>
__global__ void __launch_bounds__(kMatWarps * 32)
    k_compact_and_materialize(SparseIndex ix, IndexCache cache, const DevParams* p, const TreeRows* tree,
                              const double* rope) {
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
    if constexpr (DSA) dsa_raw_key_warp<E, false>(ix, cache, nullptr, 0, start, g, k);
    else compute_group_key_warp<E, false>(ix, cache, nullptr, 0, start, g, wb, rope, k);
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

// ---- Stage 2B: top-keep select (1-stage, and 2-stage chunked past kQsaSelectSplitMin groups) ----------------------

// A score's select key (Key::of: the larger key is kept first) and the radix passes over it: bits kShift0 and up
// (pass 0, 2048 bins), kShift1 .. kShift0 - 1 (pass 1) and 9 .. 0 (pass 2, 1024 bins).  kNoKey fills a lane's slots
// past the row's end; kFixed is the mask the select starts from (the bits no key sets).
//
// QSA: a ReLU'd score's bits where positive, else 0 (NaN too): 31 bits.  kNoKey sets bit 31, which no key sets, so
// it never matches a radix prefix and, compared as a signed int, is below every key.
struct QsaKey {
  static constexpr unsigned kNoKey = 0x80000000u, kFixed = kNoKey;
  static constexpr int kShift0 = 20, kShift1 = 10;
  static constexpr bool kSigned = true;
  __device__ static __forceinline__ unsigned of(float v) { return v > 0.f ? __float_as_uint(v) : 0u; }
};

// DSA: a signed score's 32-bit order-preserving key, of s + 0.0f (-0 takes +0's key): a negative float's
// bits inverted, any other's with bit 31 set.  A NaN takes 0, below -inf's 0x007fffff, which is also kNoKey: a slot
// past the row's end counts in pass 0's bin 0 beside the NaNs but is never kept, since a row selects fewer keys than
// it has and its equal keys are kept earliest first (every slot past the end after every key).
struct DsaKey {
  static constexpr unsigned kNoKey = 0u, kFixed = 0u;
  static constexpr int kShift0 = 21, kShift1 = 10;
  static constexpr bool kSigned = false;
  __device__ static __forceinline__ unsigned of(float v) {
    const unsigned b = __float_as_uint(__fadd_rn(v, 0.f));
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
  }
};

// Steps a sweep reads at once where a row's keys do not fit in registers: kSweepBatch, or kSweepBatchLong in
// k_select_long (one block an SM, its rows' sweeps twice the reads in flight).
constexpr int kSweepBatch = 8;
constexpr int kSweepBatchLong = 16;

// Select the `want` largest of `n` keys (fetch(i): key i, of Key's encoding), ties to the earliest index, and emit
// them in ascending index order: emit(out_i, i) for the out_i-th kept index i.
//
// Warp w of the block takes the contiguous run of 32 * steps keys from w * 32 * steps (steps = ceil(n / THREADS)),
// its lanes reading 32 consecutive keys at a time: every read is coalesced, and a warp's ballots rank its keys in the
// block's ascending order without shared memory.  Where steps <= MAXJ each lane reads its keys once into registers
// and every sweep after that runs out of them; otherwise every sweep reads them again, BATCH steps' reads issued
// before the first of them is used (a sweep that waits on each read in turn is bound by L2 latency, not bandwidth).
//
// The kth key comes from a radix select over Key's three runs of bits (QsaKey: 30..20, 19..10, 9..0; DsaKey:
// 31..21, 20..10, 9..0) on shared-memory histograms (the bins scanned by every thread, descending).  It stops early
// once the keys left in the chosen bin are either all kept (the bin's count is the rank still wanted) or all equal
// (bin 0 with no key setting a lower bit): every key outside the kept set is then below every key in the bin, so the
// compare on the bits chosen so far keeps exactly the keys a full select keeps (the keys above the kth and its
// earliest equals).
template <int THREADS, int MAXJ, class Key, int BATCH = kSweepBatch, class FetchKey, class Emit>
__device__ void select_top_ordered(int n, int want, FetchKey fetch, Emit emit) {
  static_assert(THREADS % 32 == 0 && 1024 % THREADS == 0 && 2048 % THREADS == 0 && THREADS >= 64);
  static_assert(Key::kShift1 == 10 && Key::kShift0 - Key::kShift1 <= 11 && (~Key::kFixed >> Key::kShift0) <= 0x7ffu);
  constexpr int NW = THREADS / 32, BINS1 = 1 << (Key::kShift0 - Key::kShift1);
  constexpr unsigned kAll = 0xffffffffu;
  __shared__ unsigned hist0[2048], hist1[BINS1], warp_a[NW], warp_b[NW];
  __shared__ unsigned s_prefix, s_mask, s_rank, s_done, s_low[3];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int steps = (n + THREADS - 1) / THREADS;
  const int first_i = warp * 32 * steps + lane;
  const bool in_regs = steps <= MAXJ;
  unsigned keys[MAXJ];
  if (in_regs) {
    // Unconditional reads, all in flight at once (an index past the row reads its last key, then dropped): a read
    // under a branch waits for the one before it.
#pragma unroll
    for (int j = 0; j < MAXJ; ++j) keys[j] = fetch(min(first_i + 32 * j, n - 1));
#pragma unroll
    for (int j = 0; j < MAXJ; ++j)
      if (j >= steps || first_i + 32 * j >= n) keys[j] = Key::kNoKey;
  }
  // body(i, key) for each of the lane's keys in ascending order; warp-uniform (every lane takes every step).
  auto sweep = [&](auto&& body) {
    if (in_regs) {
#pragma unroll
      for (int j = 0; j < MAXJ; ++j)
        if (j < steps) body(first_i + 32 * j, keys[j]);
    } else {
      for (int j0 = 0; j0 < steps; j0 += BATCH) {
        // Unconditional reads (an index past the row reads its last key, then dropped): a read under a branch waits
        // for the one before it.
        unsigned batch[BATCH];
#pragma unroll
        for (int u = 0; u < BATCH; ++u) batch[u] = fetch(min(first_i + 32 * (j0 + u), n - 1));
#pragma unroll
        for (int u = 0; u < BATCH; ++u) {
          const int i = first_i + 32 * (j0 + u);
          if (j0 + u < steps) body(i, i < n ? batch[u] : Key::kNoKey);
        }
      }
    }
  };

  for (int i = t; i < 2048; i += THREADS) hist0[i] = 0u;
  for (int i = t; i < BINS1; i += THREADS) hist1[i] = 0u;
  if (!t) {
    s_prefix = 0u;
    s_mask = Key::kFixed;
    s_rank = unsigned(want);
    s_done = 0u;
    s_low[0] = s_low[1] = s_low[2] = 0u;
  }
  __syncthreads();

  // Pass 0 counts into hist0, pass 1 into hist1 (clearing hist0 for pass 2: pass 0's scan is over), pass 2 into hist0.
  auto radix_pass = [&](auto pass_tag) {
    constexpr int PASS = decltype(pass_tag)::value;
    constexpr int SHIFT = PASS == 0 ? Key::kShift0 : PASS == 1 ? Key::kShift1 : 0;
    constexpr int NBINS = PASS == 0 ? 2048 : PASS == 1 ? BINS1 : 1024;
    constexpr int PER = NBINS / THREADS;
    constexpr unsigned BMASK = unsigned(NBINS - 1), LOW = (1u << SHIFT) - 1u;
    unsigned* hist = PASS == 1 ? hist1 : hist0;
    const unsigned prefix = s_prefix, mask = s_mask, need = s_rank;
    if (PASS == 1)
      for (int i = t; i < 1024; i += THREADS) hist0[i] = 0u;
    unsigned zeros = 0;
    bool low = false;
    sweep([&](int, unsigned key) {
      if ((key & mask) == prefix) {
        const unsigned b = (key >> SHIFT) & BMASK;
        if (b) {
          atomicAdd(hist + b, 1u);
        } else {
          ++zeros;
          low |= (key & LOW) != 0u;
        }
      }
    });
    // Bin 0 (QSA: ReLU's zeros; DSA: the NaNs and the slots past the end) a warp at a time: no atomic storm on one
    // address.
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) zeros += __shfl_xor_sync(kAll, zeros, o);
    if (!lane && zeros) atomicAdd(hist, zeros);
    if (__any_sync(kAll, low) && !lane) s_low[PASS] = 1u;
    __syncthreads();

    // Thread t holds bins top .. top - PER + 1 (top = NBINS - 1 - t * PER): a block scan from the highest bin.
    const int top = NBINS - 1 - t * PER;
    unsigned c[PER], lsum = 0;
#pragma unroll
    for (int k = 0; k < PER; ++k) lsum += c[k] = hist[top - k];
    unsigned incl = lsum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const unsigned u = __shfl_up_sync(kAll, incl, o);
      if (lane >= o) incl += u;
    }
    if (lane == 31) warp_a[warp] = incl;
    __syncthreads();
    unsigned w = lane < NW ? warp_a[lane] : 0u;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const unsigned u = __shfl_up_sync(kAll, w, o);
      if (lane >= o) w += u;
    }
    const unsigned before = __shfl_sync(kAll, w, (warp + 31) & 31);
    const unsigned excl = (warp ? before : 0u) + incl - lsum;
    if (excl < need && excl + lsum >= need) {  // exactly one thread: its bins hold the need-th key
      unsigned left = need - excl, count = 0;
      int chosen = top;
      bool found = false;
#pragma unroll
      for (int k = 0; k < PER; ++k) {
        if (!found) {
          if (left > c[k]) {
            left -= c[k];
          } else {
            found = true;
            chosen = top - k;
            count = c[k];
          }
        }
      }
      unsigned next_mask = mask | (BMASK << SHIFT);
      bool done = PASS == 2 || left == count;
      if (chosen == 0 && !s_low[PASS]) {  // every key left is the prefix itself
        next_mask = kAll;
        done = true;
      }
      s_prefix = prefix | (unsigned(chosen) << SHIFT);
      s_mask = next_mask;
      s_rank = left;
      s_done = done;
    }
    __syncthreads();
  };
  radix_pass(std::integral_constant<int, 0>{});
  if (!s_done) radix_pass(std::integral_constant<int, 1>{});
  if (!s_done) radix_pass(std::integral_constant<int, 2>{});

  // Emit: a key is kept when its chosen bits are above the prefix, or equal and among the first ties_kept such
  // (QsaKey's bits compared as signed ints: kNoKey below every key).
  const unsigned prefix = s_prefix, mask = s_mask;
  const int ties_kept = int(s_rank);
  auto above_prefix = [&](unsigned key) {
    if constexpr (Key::kSigned) return int(key & mask) > int(prefix);
    else return (key & mask) > prefix;
  };
  unsigned above = 0, ties = 0;
  sweep([&](int, unsigned key) {
    above += __popc(__ballot_sync(kAll, above_prefix(key)));
    ties += __popc(__ballot_sync(kAll, (key & mask) == prefix));
  });
  if (!lane) warp_a[warp] = above, warp_b[warp] = ties;
  __syncthreads();
  unsigned a = lane < NW ? warp_a[lane] : 0u, b = lane < NW ? warp_b[lane] : 0u;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned x = __shfl_up_sync(kAll, a, o), y = __shfl_up_sync(kAll, b, o);
    if (lane >= o) a += x, b += y;
  }
  const unsigned a_prev = __shfl_sync(kAll, a, (warp + 31) & 31), b_prev = __shfl_sync(kAll, b, (warp + 31) & 31);
  int above_before = warp ? int(a_prev) : 0, ties_before = warp ? int(b_prev) : 0;
  const unsigned lower = (1u << lane) - 1u;
  sweep([&](int i, unsigned key) {
    const bool gt = above_prefix(key), eq = (key & mask) == prefix;
    const unsigned bg = __ballot_sync(kAll, gt), be = __ballot_sync(kAll, eq);
    const int a_at = above_before + __popc(bg & lower), t_at = ties_before + __popc(be & lower);
    if (gt) emit(a_at + min(t_at, ties_kept), i);
    else if (eq && t_at < ties_kept) emit(a_at + t_at, i);
    above_before += __popc(bg);
    ties_before += __popc(be);
  });
}

template <int MAXJ, class Key = QsaKey>
__global__ void __launch_bounds__(kSelectThreads, 2)
    k_select_groups_1stage(SparseIndex ix, const float* scores, int stride, int* __restrict__ selected, int first,
                           const DevParams* p, const TreeRows* tree) {
  pdl_wait();
  pdl_trigger();
  const int r = first + blockIdx.x, n = (p->position + tree_depth(tree, r) + 1) / ix.group;
  selected += size_t(blockIdx.x) * ix.keep;
  if (n <= ix.keep) {
    for (int i = threadIdx.x; i < n; i += kSelectThreads) selected[i] = i;
    return;
  }
  scores += size_t(blockIdx.x) * stride;
  select_top_ordered<kSelectThreads, MAXJ, Key>(
      n, ix.keep, [&](int i) { return Key::of(scores[i]); }, [&](int out_i, int i) { selected[out_i] = i; });
}

template <int MAXJ, class Key = QsaKey>
__global__ void __launch_bounds__(kSelectThreads, 2)
    k_select_groups_stage1(SparseIndex ix, const float* scores, int stride, float* __restrict__ cand_scores,
                           int* __restrict__ cand_ids, int* __restrict__ cand_counts, int first, const DevParams* p,
                           const TreeRows* tree) {
  pdl_wait();
  pdl_trigger();
  const int c = blockIdx.x, lr = blockIdx.y;
  const int r = first + lr, n = (p->position + tree_depth(tree, r) + 1) / ix.group;
  if (n <= ix.keep) return;
  const int chunk_sz = (n + kQsaSelectChunks - 1) / kQsaSelectChunks;
  const int lo = min(n, c * chunk_sz), hi = min(n, lo + chunk_sz), len = hi - lo;
  float* cs = cand_scores + (size_t(lr) * kQsaSelectChunks + c) * ix.keep;
  int* ci = cand_ids + (size_t(lr) * kQsaSelectChunks + c) * ix.keep;
  const float* row_scores = scores + size_t(lr) * stride + lo;
  if (len <= ix.keep) {
    for (int i = threadIdx.x; i < len; i += kSelectThreads) {
      cs[i] = row_scores[i];
      ci[i] = lo + i;
    }
    if (!threadIdx.x) cand_counts[lr * kQsaSelectChunks + c] = len;
    return;
  }
  select_top_ordered<kSelectThreads, MAXJ, Key>(
      len, ix.keep, [&](int i) { return Key::of(row_scores[i]); },
      [&](int out_i, int i) {
        cs[out_i] = row_scores[i];
        ci[out_i] = lo + i;
      });
  if (!threadIdx.x) cand_counts[lr * kQsaSelectChunks + c] = ix.keep;
}

// A row's merge of its chunks' candidates is one block: as many threads as a block holds, each sweeping fewer keys.
constexpr int kSelectStage2Threads = 1024;

template <int MAXJ, class Key = QsaKey>
__global__ void __launch_bounds__(kSelectStage2Threads, 1)
    k_select_groups_stage2(SparseIndex ix, const float* cand_scores, const int* cand_ids, const int* cand_counts,
                           int* __restrict__ selected, int first, const DevParams* p, const TreeRows* tree) {
  pdl_wait();
  pdl_trigger();
  const int lr = blockIdx.x;
  const int r = first + lr, n = (p->position + tree_depth(tree, r) + 1) / ix.group;
  selected += size_t(lr) * ix.keep;
  if (n <= ix.keep) {
    for (int i = threadIdx.x; i < n; i += kSelectStage2Threads) selected[i] = i;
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

  // Map flat index i in [0, total) to (chunk c, local offset) preserving ascending orig_group_id order: slot i itself
  // where every chunk kept `keep`.
  const bool full = total == kQsaSelectChunks * ix.keep;
  auto locate = [&](int i) -> size_t {
    if (full) return size_t(i);
    int lo = 0, hi = kQsaSelectChunks - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (c_off[mid] <= i) lo = mid;
      else hi = mid - 1;
    }
    return size_t(lo) * ix.keep + (i - c_off[lo]);
  };
  select_top_ordered<kSelectStage2Threads, MAXJ, Key>(
      total, ix.keep, [&](int i) { return Key::of(row_cs[locate(i)]); },
      [&](int out_i, int i) { selected[out_i] = row_ci[locate(i)]; });
}

// ---- A long row's select (k_select_long) ----------------------------------------------------------------------
// select_top_ordered re-reads a row longer than its registers hold in each of its radix passes and in both emit
// sweeps, with an atomic a key into a shared histogram.  k_select_long brackets the want-th key first: a sample of
// the row's keys at fixed, evenly spaced indices gives lo and hi, keys at or below and at or above the sample's order
// statistics on either side of the rank the want-th key is expected to have in it; one sweep counts the keys above hi
// and gathers the keys in [lo, hi] with their indices into shared memory.  Where fewer than want keys are above hi,
// at least want are at lo or above and every gathered key fits, the want-th key is a gathered one: the gathered keys'
// radix select gives it and the ties kept, and one sweep emits as select_top_ordered does.  Otherwise
// select_top_ordered selects.  Either way the want largest keys, ties to the earliest index, in ascending index
// order: the same indices as select_top_ordered's whatever the sample, the bracket or the path taken.
constexpr int kLongThreads = 1024;
constexpr int kLongSample = 4096;
constexpr int kLongGather = 6144;  // keys gathered at most: (key, index) pairs, 48 KB
constexpr size_t kLongSmem = size_t(2) * kLongGather * sizeof(unsigned);
static_assert(kLongSample <= 2 * kLongGather, "k_select_long: the sample's keys share the gathered keys' memory");

// Whether key a is above key b in Key's order (a is kept first).
template <class Key>
__device__ __forceinline__ bool key_above(unsigned a, unsigned b) {
  if constexpr (Key::kSigned) return int(a) > int(b);
  else return a > b;
}

// What the first `passes` (1 .. 3) of select_top_ordered's radix passes fix of the want-th largest of the m keys in
// shared memory at keys (1 <= want <= m): its bits under mask (prefix) and its rank among the keys with them.  After
// three passes mask is every bit: prefix is the want-th largest key itself and rank the ties of it kept.  Every
// thread of the block calls it.
struct RadixFix {
  unsigned prefix, mask;
  int rank;
};
template <int THREADS, class Key>
__device__ RadixFix radix_fix(int m, int want, int passes, const unsigned* keys) {
  static_assert(THREADS % 32 == 0 && THREADS <= 1024 && 1024 % THREADS == 0);
  constexpr int NW = THREADS / 32, BINS1 = 1 << (Key::kShift0 - Key::kShift1);
  constexpr unsigned kAll = 0xffffffffu;
  __shared__ unsigned hist[2048], warp_c[NW];
  __shared__ unsigned s_prefix, s_mask, s_rank;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  if (!t) {
    s_prefix = 0u;
    s_mask = Key::kFixed;
    s_rank = unsigned(want);
  }
  auto pass = [&](auto pass_tag) {
    constexpr int PASS = decltype(pass_tag)::value;
    constexpr int SHIFT = PASS == 0 ? Key::kShift0 : PASS == 1 ? Key::kShift1 : 0;
    constexpr int NBINS = PASS == 0 ? 2048 : PASS == 1 ? BINS1 : 1024;
    constexpr int PER = NBINS / THREADS;
    constexpr unsigned BMASK = unsigned(NBINS - 1);
    for (int i = t; i < NBINS; i += THREADS) hist[i] = 0u;
    __syncthreads();
    const unsigned prefix = s_prefix, mask = s_mask, need = s_rank;
    // The keys of a narrow range share a bin: a warp's lanes of one bin add once.
    for (int i0 = warp * 32; i0 < m; i0 += THREADS) {
      const int i = i0 + lane;
      const unsigned k = i < m ? keys[i] : 0u;
      const bool in = i < m && (k & mask) == prefix;
      const unsigned bin = in ? (k >> SHIFT) & BMASK : 0xffffffffu;
      const unsigned peers = __match_any_sync(kAll, bin);
      if (in && lane == __ffs(peers) - 1) atomicAdd(hist + bin, unsigned(__popc(peers)));
    }
    __syncthreads();
    // Thread t holds bins top .. top - PER + 1 (top = NBINS - 1 - t * PER): a block scan from the highest bin.
    const int top = NBINS - 1 - t * PER;
    unsigned c[PER], lsum = 0;
#pragma unroll
    for (int k = 0; k < PER; ++k) lsum += c[k] = hist[top - k];
    unsigned incl = lsum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const unsigned u = __shfl_up_sync(kAll, incl, o);
      if (lane >= o) incl += u;
    }
    if (lane == 31) warp_c[warp] = incl;
    __syncthreads();
    unsigned w = lane < NW ? warp_c[lane] : 0u;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const unsigned u = __shfl_up_sync(kAll, w, o);
      if (lane >= o) w += u;
    }
    const unsigned before = __shfl_sync(kAll, w, (warp + 31) & 31);
    const unsigned excl = (warp ? before : 0u) + incl - lsum;
    if (excl < need && excl + lsum >= need) {  // exactly one thread: its bins hold the need-th key
      unsigned left = need - excl;
      int chosen = top;
      bool found = false;
#pragma unroll
      for (int k = 0; k < PER; ++k) {
        if (!found) {
          if (left > c[k]) {
            left -= c[k];
          } else {
            found = true;
            chosen = top - k;
          }
        }
      }
      s_prefix = prefix | (unsigned(chosen) << SHIFT);
      s_mask = mask | (BMASK << SHIFT);
      s_rank = left;
    }
    __syncthreads();
  };
  pass(std::integral_constant<int, 0>{});
  if (passes >= 2) pass(std::integral_constant<int, 1>{});
  if (passes >= 3) pass(std::integral_constant<int, 2>{});
  const RadixFix fix{s_prefix, s_mask, int(s_rank)};
  __syncthreads();  // every thread has read them before another call sets them
  return fix;
}

template <class Key>
__global__ void __launch_bounds__(kLongThreads, 1)
    k_select_long(SparseIndex ix, const float* scores, int stride, int* __restrict__ selected, int first,
                  const DevParams* p, const TreeRows* tree) {
  pdl_wait();
  pdl_trigger();
  constexpr int NW = kLongThreads / 32;
  constexpr unsigned kAll = 0xffffffffu;
  extern __shared__ unsigned long_smem[];
  unsigned* const gkeys = long_smem;                // the sample's keys, then the gathered keys
  unsigned* const gidx = long_smem + kLongGather;  // the gathered keys' indices
  __shared__ unsigned s_count, s_above[NW], s_ties[NW];
  const int r = first + blockIdx.x, n = (p->position + tree_depth(tree, r) + 1) / ix.group;
  const int want = ix.keep;
  selected += size_t(blockIdx.x) * want;
  if (n <= want) {
    for (int i = threadIdx.x; i < n; i += kLongThreads) selected[i] = i;
    return;
  }
  scores += size_t(blockIdx.x) * stride;
  auto fetch = [&](int i) { return Key::of(scores[i]); };
  auto emit = [&](int out_i, int i) { selected[out_i] = i; };
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const unsigned lower = (1u << lane) - 1u;
  if (t < NW) s_above[t] = s_ties[t] = 0u;
  if (!t) s_count = 0u;

  // The bracket: the sample's keys at ranks hi_rank and lo_rank, their low bits past two radix passes widening it.
  const int S = min(n, kLongSample);
  for (int j = t; j < S; j += kLongThreads) gkeys[j] = fetch(int(int64_t(j) * n / S));
  __syncthreads();
  const float expect = float(want) * float(S) / float(n), margin = 4.f * sqrtf(expect) + 8.f;
  const int hi_rank = int(floorf(expect - margin)), lo_rank = int(ceilf(expect + margin));
  const bool has_hi = hi_rank >= 1, has_lo = lo_rank <= S;
  unsigned hi = 0u, lo = 0u;
  if (has_hi) {
    const RadixFix f = radix_fix<kLongThreads, Key>(S, hi_rank, 2, gkeys);
    hi = f.prefix | ~f.mask;
  }
  if (has_lo) lo = radix_fix<kLongThreads, Key>(S, lo_rank, 2, gkeys).prefix;
  __syncthreads();  // the sample's keys read before the gather writes over them

  // Warp w sweeps the keys [w * 32 * steps, (w + 1) * 32 * steps) as select_top_ordered's warp w does: its lanes 32
  // consecutive keys at a time, kSweepBatchLong steps' reads issued at once.
  const int steps = (n + kLongThreads - 1) / kLongThreads;
  const int first_i = warp * 32 * steps + lane;
  auto sweep = [&](auto&& body) {
    for (int j0 = 0; j0 < steps; j0 += kSweepBatchLong) {
      unsigned batch[kSweepBatchLong];
#pragma unroll
      for (int u = 0; u < kSweepBatchLong; ++u) batch[u] = fetch(min(first_i + 32 * (j0 + u), n - 1));
#pragma unroll
      for (int u = 0; u < kSweepBatchLong; ++u) {
        const int i = first_i + 32 * (j0 + u);
        if (j0 + u < steps) body(i, i < n ? batch[u] : Key::kNoKey);
      }
    }
  };
  // The count and gather sweep: a batch's keys in the bracket take one atomic a warp.
  unsigned above_hi = 0;
  for (int j0 = 0; j0 < steps; j0 += kSweepBatchLong) {
    unsigned batch[kSweepBatchLong], mid_lanes[kSweepBatchLong];
#pragma unroll
    for (int u = 0; u < kSweepBatchLong; ++u) batch[u] = fetch(min(first_i + 32 * (j0 + u), n - 1));
    unsigned mids = 0u;
#pragma unroll
    for (int u = 0; u < kSweepBatchLong; ++u) {
      const bool real = j0 + u < steps && first_i + 32 * (j0 + u) < n;
      const bool up = real && has_hi && key_above<Key>(batch[u], hi);
      const bool mid = real && !up && (!has_lo || !key_above<Key>(lo, batch[u]));
      above_hi += __popc(__ballot_sync(kAll, up));
      mid_lanes[u] = __ballot_sync(kAll, mid);
      mids += __popc(mid_lanes[u]);
    }
    if (mids) {
      unsigned at = 0u;
      if (!lane) at = atomicAdd(&s_count, mids);
      at = __shfl_sync(kAll, at, 0);
#pragma unroll
      for (int u = 0; u < kSweepBatchLong; ++u) {
        const unsigned mine = at + __popc(mid_lanes[u] & lower);
        if ((mid_lanes[u] >> lane & 1u) && mine < unsigned(kLongGather)) {
          gkeys[mine] = batch[u];
          gidx[mine] = unsigned(first_i + 32 * (j0 + u));
        }
        at += __popc(mid_lanes[u]);
      }
    }
  }
  if (!lane) s_above[warp] = above_hi;
  __syncthreads();
  unsigned total_above = 0;
#pragma unroll
  for (int w = 0; w < NW; ++w) total_above += s_above[w];
  const unsigned count = s_count;
  if (total_above >= unsigned(want) || total_above + count < unsigned(want) || count > unsigned(kLongGather)) {
    select_top_ordered<kLongThreads, 1, Key, kSweepBatchLong>(n, want, fetch, emit);
    return;
  }

  // The want-th key and the ties of it kept, from the gathered keys; then each warp's keys above it and equal to it.
  const RadixFix kth = radix_fix<kLongThreads, Key>(int(count), want - int(total_above), 3, gkeys);
  const unsigned kth_key = kth.prefix;
  const int ties_kept = kth.rank;
  const unsigned run = 32u * unsigned(steps);
  for (int c = t; c < int(count); c += kLongThreads) {
    const unsigned key = gkeys[c], w = gidx[c] / run;
    if (key_above<Key>(key, kth_key)) atomicAdd(&s_above[w], 1u);
    else if (key == kth_key) atomicAdd(&s_ties[w], 1u);
  }
  __syncthreads();
  unsigned a = s_above[lane], b = s_ties[lane];
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned x = __shfl_up_sync(kAll, a, o), y = __shfl_up_sync(kAll, b, o);
    if (lane >= o) a += x, b += y;
  }
  const unsigned a_prev = __shfl_sync(kAll, a, (warp + 31) & 31), b_prev = __shfl_sync(kAll, b, (warp + 31) & 31);
  int above_before = warp ? int(a_prev) : 0, ties_before = warp ? int(b_prev) : 0;
  sweep([&](int i, unsigned key) {
    const bool gt = key_above<Key>(key, kth_key), eq = key == kth_key;
    const unsigned bg = __ballot_sync(kAll, gt), be = __ballot_sync(kAll, eq);
    const int a_at = above_before + __popc(bg & lower), t_at = ties_before + __popc(be & lower);
    if (gt) emit(a_at + min(t_at, ties_kept), i);
    else if (eq && t_at < ties_kept) emit(a_at + t_at, i);
    above_before += __popc(bg);
    ties_before += __popc(be);
  });
}

// ---- Stage 3: selected_attention (Decode/Narrow GQA Split-K + Prefill/Wide GQA Tensor Core) ----------

// The cell of key k of a row's `count` (its selected groups' positions in order, then the trailing partial group's):
// a cell of kv (>= 0), or of far as -1 - its cell.
// Fast path (ROUND_FB = false): uses hoisted [store_lo, store_lo + store_len) computed once per query:
//   - ew.host_store == 0: [0, base)  (identical to pos < base, zero extra branches or live registers).
//   - ew.host_store != 0: [sink, q - W) (all-exact groups skip group_to_slot; all-store groups read cache/spill;
//     boundary groups split per position at sink / q - W).
// Fallback path (ROUND_FB = true, ew.host_store != 0): also sets *need_round = true when a position in [sink, q - W)
// is not cached in group_to_slot (e.g., wide draft round / deep tree with depth > W, or direct calls without a map).
template <bool ROUND_FB = false>
__device__ __forceinline__ int resolve_qsa_cell(const SparseIndex& ix, const int* selected, const int* group_to_slot,
                                                const KvRef& kv, int local_r, int r, int base, int store_lo,
                                                uint32_t store_len, int groups, int complete, int k,
                                                const TreeRows* tree, bool* need_round = nullptr) {
  if constexpr (ROUND_FB) {
    if (need_round) *need_round = false;
  }
  int pos = k;
  if (groups > ix.keep) {
    if (k < complete) {
      const int off = k % ix.group, g = selected[size_t(local_r) * ix.keep + k / ix.group];
      pos = g * ix.group + off;
      if (uint32_t(pos - store_lo) < store_len) {
        if constexpr (!ROUND_FB) {
          const int at = group_to_slot[g];
          if (at >= 0) return at + off;
          if (at <= -2) return -1 - (-2 - at + off);
        } else {
          const int at = group_to_slot && (!tree || pos < base) ? group_to_slot[g] : -1;
          if (at >= 0) return at + off;
          if (at <= -2) return -1 - (-2 - at + off);
          if (need_round) *need_round = true;
        }
      }
      return kv.slot_of(tree_slot(tree, r, base, pos));
    } else {
      pos = groups * ix.group + k - complete;
    }
  }
  if constexpr (ROUND_FB) {
    if (uint32_t(pos - store_lo) < store_len && need_round) *need_round = true;
  }
  return kv.slot_of(tree_slot(tree, r, base, pos));
}

// Two finite E4M3 bytes -> packed binary16x2 (exact for all 254 finite codes).
__device__ __forceinline__ __half2 e4m3x2_to_f16x2(uint8_t c0, uint8_t c1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const uint16_t packed = uint16_t(c0) | (uint16_t(c1) << 8);
  return __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed), __NV_E4M3));
#else
  const uint32_t u = uint32_t(c0) | (uint32_t(c1) << 16);
  const uint32_t r = ((u & 0x00800080u) << 8) | ((u & 0x007f007fu) << 7);
  const uint32_t s256 = 0x5c005c00u;
  return __hmul2(*reinterpret_cast<const __half2*>(&r), *reinterpret_cast<const __half2*>(&s256));
#endif
}

__device__ __forceinline__ uint32_t hmul2_bits(uint32_t a, __half2 b) {
  const __half2 p = __hmul2(*reinterpret_cast<const __half2*>(&a), b);
  return *reinterpret_cast<const uint32_t*>(&p);
}

// A cell's K and V of KV head kvh, lane's DPL adjacent values (FP8/NVFP4: their row scales, ks / vs at the cell's).
template <int HD, kv_storage::KvFormat F>
__device__ __forceinline__ void load_kv_vec(const KvRef& kv, int slot, int nkv, int kvh, int lane,
                                            float (&kf)[HD / 32], float (&vf)[HD / 32]) {
  using kv_storage::KvFormat;
  constexpr int DPL = HD / 32;
  const size_t cell = size_t(slot) * nkv + kvh;
  if constexpr (F == KvFormat::nvfp4) {
    const size_t pr = size_t(KvRef::nvfp4_row(nkv, HD));
    const size_t code_bytes = size_t(nkv) * size_t(HD / 2);
    const uint8_t* krow = static_cast<const uint8_t*>(kv.k) + size_t(slot) * pr;
    const uint8_t* vrow = static_cast<const uint8_t*>(kv.v) + size_t(slot) * pr;
    const float ksc = kv.ks[cell];
    const float vsc = kv.vs[cell];
    const int blk = (lane * DPL) >> 4;
    const float kbs = e4m3_to_float(krow[code_bytes + size_t(kvh) * (HD / 16) + blk]);
    const float vbs = e4m3_to_float(vrow[code_bytes + size_t(kvh) * (HD / 16) + blk]);
    const uint8_t* kp = krow + size_t(kvh) * (HD / 2) + ((lane * DPL) >> 1);
    const uint8_t* vp = vrow + size_t(kvh) * (HD / 2) + ((lane * DPL) >> 1);
    if constexpr (DPL == 8) {
      const uint32_t kw = *reinterpret_cast<const uint32_t*>(kp);
      const uint32_t vw = *reinterpret_cast<const uint32_t*>(vp);
      e2m1x8_to_float(kw, kf);
      e2m1x8_to_float(vw, vf);
    } else if constexpr (DPL == 4) {
      const uint16_t kw = *reinterpret_cast<const uint16_t*>(kp);
      const uint16_t vw = *reinterpret_cast<const uint16_t*>(vp);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        kf[e] = e2m1_to_float(uint8_t((kw >> (4 * e)) & 0xFu));
        vf[e] = e2m1_to_float(uint8_t((vw >> (4 * e)) & 0xFu));
      }
    } else if constexpr (DPL == 2) {
      const uint8_t kb = kp[0], vb = vp[0];
      kf[0] = e2m1_to_float(kb & 0xFu);
      kf[1] = e2m1_to_float(kb >> 4);
      vf[0] = e2m1_to_float(vb & 0xFu);
      vf[1] = e2m1_to_float(vb >> 4);
    } else {
      const uint8_t kb = kp[0], vb = vp[0];
      kf[0] = e2m1_to_float((lane & 1) ? (kb >> 4) : (kb & 0xFu));
      vf[0] = e2m1_to_float((lane & 1) ? (vb >> 4) : (vb & 0xFu));
    }
#pragma unroll
    for (int e = 0; e < DPL; ++e) {
      kf[e] = __fmul_rn(__fmul_rn(kf[e], kbs), ksc);
      vf[e] = __fmul_rn(__fmul_rn(vf[e], vbs), vsc);
    }
  } else if constexpr (F == KvFormat::fp8) {
    const size_t off = cell * HD + lane * DPL;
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
    const size_t off = cell * HD + lane * DPL;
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

// On-the-fly store-rounded K/V load from an exact ring cell (bit-identical to k_qsa_fetch_store + load_kv_vec),
// reusing warp-private shared scratch s_tmp[HD] to transpose i*32+lane <-> lane*DPL+e.
template <int HD, bool FP8>
__device__ void load_kv_vec_rounded(const KvRef& kv, int slot, int nkv, int kvh, int lane, int mode, float* s_tmp,
                                    float (&kf)[HD / 32], float (&vf)[HD / 32]) {
  constexpr int DPL = HD / 32;
  const size_t cell = size_t(slot) * nkv + kvh;
  const size_t at = cell * HD;
  auto load_part = [&](bool v_part, float (&out)[DPL]) {
    const void* ptr = v_part ? kv.v : kv.k;
    const float rs = FP8 ? (v_part ? kv.vs : kv.ks)[cell] : 1.f;
    if constexpr (FP8) {
      if (!v_part && mode == kQsaStoreK8V4) {
        const uint8_t* kp = static_cast<const uint8_t*>(ptr) + at + lane * DPL;
#pragma unroll
        for (int e = 0; e < DPL; ++e) out[e] = e4m3_to_float(kp[e]) * rs;
        return;
      }
    }
    float x[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
      if constexpr (FP8) x[i] = e4m3_to_float(static_cast<const uint8_t*>(ptr)[at + i * 32 + lane]) * rs;
      else x[i] = __half2float(static_cast<const kv16*>(ptr)[at + i * 32 + lane]);
    }
    qsa_store_round<DPL>(x, mode, v_part, lane, FP8);
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
      if constexpr (FP8) {
        const uint8_t b = rs > 0.f ? uint8_t(__nv_cvt_float_to_fp8(x[i] / rs, __NV_SATFINITE, __NV_E4M3)) : 0;
        s_tmp[i * 32 + lane] = e4m3_to_float(b) * rs;
      } else {
        s_tmp[i * 32 + lane] = __half2float(__float2half_rn(x[i]));
      }
    }
    __syncwarp();
#pragma unroll
    for (int e = 0; e < DPL; ++e) out[e] = s_tmp[lane * DPL + e];
    __syncwarp();
  };
  load_part(false, kf);
  load_part(true, vf);
}

// Decode / narrow GQA Split-K selected attention (full FP32, bit-exact across row counts and indirection).
// Grid: (n_rows, nkv * head_groups, splits).  Block: 128 threads (4 warps).
// Each CTA handles up to GH query heads sharing one KV head, reading each selected K and V once with 128-bit loads.
// ROUND_FB = false (default fast path): zero store_round code in the kernel.
// ROUND_FB = true (GH = 1 fallback): also supports on-the-fly rounding when an uncached position in [sink, q - W)
// is read from the exact ring (e.g., wide draft round with depth > W on tiny models, or direct calls without map).
template <int HD, int GH, kv_storage::KvFormat F, bool ROUND_FB = false>
__global__ void __launch_bounds__(kQsaDecWarps * 32)
    k_qsa_attend_decode_gqa(SparseIndex ix, const int* __restrict__ selected, const float* __restrict__ q, KvRef kv,
                            const int* __restrict__ group_to_slot, KvRef far, int nh, int nkv,
                            const float* __restrict__ gate, int ld, float* __restrict__ out, float* __restrict__ part,
                            int first, const DevParams* p, const TreeRows* tree, QsaExactWindow ew) {
  static_assert(!ROUND_FB || F != kv_storage::KvFormat::nvfp4, "NVFP4 QSA requires exact host store");
  pdl_trigger();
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
  pdl_wait();

  const int base = p->position;
  const int q_pos = base + tree_depth(tree, r);
  const int visible = q_pos + 1;
  const int groups = visible / ix.group;
  const int complete = min(groups, ix.keep) * ix.group;
  const int count = complete + visible % ix.group;
  const int store_lo = ew.host_store ? ew.sink : 0;
  const int store_hi = ew.host_store ? (q_pos - ew.window) : base;
  const uint32_t store_len = (ROUND_FB || group_to_slot) && store_hi > store_lo ? uint32_t(store_hi - store_lo) : 0u;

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
    bool need_round = false;
    const int cell = resolve_qsa_cell<ROUND_FB>(ix, selected, group_to_slot, kv, local_r, r, base, store_lo,
                                                store_len, groups, complete, k, tree,
                                                ROUND_FB ? &need_round : nullptr);
    float kf[DPL], vf[DPL];
    if constexpr (ROUND_FB) {
      if (need_round)
        load_kv_vec_rounded<HD, F == kv_storage::KvFormat::fp8>(kv, cell, nkv, kvh, lane, ew.host_store, s_acc[warp],
                                                                kf, vf);
      else if (cell >= 0) load_kv_vec<HD, F>(kv, cell, nkv, kvh, lane, kf, vf);
      else load_kv_vec<HD, F>(far, -1 - cell, nkv, kvh, lane, kf, vf);
    } else {
      if (cell >= 0) load_kv_vec<HD, F>(kv, cell, nkv, kvh, lane, kf, vf);
      else load_kv_vec<HD, F>(far, -1 - cell, nkv, kvh, lane, kf, vf);
    }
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
                                     Out out, int nh, int hd, int first, int splits) {
  static_assert(kQsaDecodeSplits <= 32, "k_qsa_attend_combine warp-0 reduction assumes splits <= 32");
  pdl_trigger();
  const int h = blockIdx.x, local_r = blockIdx.y, r = first + local_r;
  const float* base = part + ((size_t(local_r) * nh + h) * splits) * (hd + 2);
  __shared__ float s_f[kQsaDecodeSplits];
  __shared__ float s_top, s_total;
  pdl_wait();
  if (threadIdx.x < 32) {
    const int s = int(threadIdx.x);
    const float m = s < splits ? base[size_t(s) * (hd + 2)] : -INFINITY;
    const float l = s < splits ? base[size_t(s) * (hd + 2) + 1] : 0.f;
    float top = m;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, off));
    const float f = (s < splits && top != -INFINITY && m != -INFINITY) ? expf(m - top) : -1.f;
    if (s < splits) s_f[s] = f;
    float tot = 0.f;
    for (int k = 0; k < splits; ++k) {
      const float lk = __shfl_sync(0xffffffffu, l, k);
      const float fk = __shfl_sync(0xffffffffu, f, k);
      if (s == 0 && fk >= 0.f) tot += lk * fk;
    }
    if (s == 0) {
      s_top = top;
      s_total = tot;
    }
  }
  __syncthreads();
  const float top = s_top, total = s_total;
  for (int d = threadIdx.x; d < hd; d += blockDim.x) {
    // Every split's partial read before the first is added (a split past `splits` reads the last one, then dropped),
    // as the gate: the same additions in the same order, without a wait on each read in turn.
    float pv[kQsaDecodeSplits];
#pragma unroll
    for (int s = 0; s < kQsaDecodeSplits; ++s) pv[s] = base[size_t(min(s, splits - 1)) * (hd + 2) + 2 + d];
    const float g = gate ? gate[size_t(r) * ld + h * hd + d] : 0.f;
    float output = 0.f;
    if (top != -INFINITY) {
#pragma unroll
      for (int s = 0; s < kQsaDecodeSplits; ++s) {
        if (s < splits) {
          const float f = s_f[s];
          if (f >= 0.f) output += pv[s] * f;
        }
      }
    }
    const float gval = gate ? 1.f / (1.f + expf(-g)) : 1.f;
    const float v = (output / total) * gval;
    if (out.q8) {
      put_q8(out, r, (h * hd + d) >> 5, v);
    } else {
      out.y[(size_t(r) * nh + h) * hd + d] = v;
    }
  }
}

template <int W>
__device__ __forceinline__ void qsa_reduce_scores(const float4 (&t)[W], float (&sp)[4]) {
  static_assert(W == 2 || W == 4);
  if constexpr (W == 4) {
    sp[0] = __fadd_rn(__fadd_rn(t[0].x, t[1].x), __fadd_rn(t[2].x, t[3].x));
    sp[1] = __fadd_rn(__fadd_rn(t[0].y, t[1].y), __fadd_rn(t[2].y, t[3].y));
    sp[2] = __fadd_rn(__fadd_rn(t[0].z, t[1].z), __fadd_rn(t[2].z, t[3].z));
    sp[3] = __fadd_rn(__fadd_rn(t[0].w, t[1].w), __fadd_rn(t[2].w, t[3].w));
  } else {
    sp[0] = __fadd_rn(t[0].x, t[1].x);
    sp[1] = __fadd_rn(t[0].y, t[1].y);
    sp[2] = __fadd_rn(t[0].z, t[1].z);
    sp[3] = __fadd_rn(t[0].w, t[1].w);
  }
}

// Each lane carries four probabilities and the two columns' corrections across the wait for V.
template <bool SCALED>
struct QsaProbabilities {
  static constexpr int KT = 16;
  float corr[2], pv[4];

  __device__ __forceinline__ void update(const float (&sp)[4], int g_lane, int key0, int k_end,
                                         const bool (&cok)[2], const float (&cs)[2], const float (&ksc)[2],
                                         float (&m)[2], float (&l)[2]) {
    float v[4], tm[2];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int j = e & 1, k_local = g_lane + 8 * (e >> 1);
      float s = sp[e];
      if constexpr (SCALED) s = __fmul_rn(s, ksc[e >> 1]);
      v[e] = (cok[j] && key0 + k_local < k_end) ? __fmul_rn(s, cs[j]) : -INFINITY;
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      tm[j] = fmaxf(v[j], v[j + 2]);
#pragma unroll
      for (int x = 4; x < 32; x <<= 1) tm[j] = fmaxf(tm[j], __shfl_xor_sync(0xffffffffu, tm[j], x));
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float mn = fmaxf(m[j], tm[j]);
      corr[j] = mn == m[j] ? 1.f : expf(m[j] - mn);
      m[j] = mn;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) pv[e] = v[e] == -INFINITY ? 0.f : expf(v[e] - m[e & 1]);
#pragma unroll
    for (int j = 0; j < 2; ++j) l[j] = __fadd_rn(__fmaf_rn(l[j], corr[j], pv[j]), pv[j + 2]);
  }

  // Track the scaled (FP8/NVFP4) value exponent and rescale the previous output before adding the new tile.
  template <int KSW>
  __device__ __forceinline__ void rescale(int g_lane, const float* scales, int& ve, float (&o)[KSW][4]) {
    float pscale = kQsaPScale, ocorr = 1.f;
    if constexpr (SCALED) {
      // The async copies zero-fill missing V scales, including the tail of each split.
      const float big = warp_max_nonnegative(fmaxf(scales[g_lane], scales[g_lane + 8]));
      int eb = INT_MIN;
      if (big > 0.f) frexpf(big, &eb);
      if (eb > ve) {
        if (ve != INT_MIN) ocorr = ldexpf(1.f, ve - eb);
        ve = eb;
      }
      if (ve != INT_MIN) pscale = ldexpf(1.f, kQsaQueryTop - ve);
    }
#pragma unroll
    for (int mt = 0; mt < KSW; ++mt)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        o[mt][e] = __fmul_rn(o[mt][e], SCALED ? __fmul_rn(corr[e & 1], ocorr) : corr[e & 1]);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float pe = pv[e];
      if constexpr (SCALED) pe = __fmul_rn(pe, scales[g_lane + 8 * (e >> 1)]);
      pv[e] = __fmul_rn(pe, pscale);
    }
  }

  __device__ __forceinline__ void pack(uint32_t (&bp)[2]) const {
    bp[0] = movmatrix_trans(pack_f16(pv[0], pv[1]));
    bp[1] = movmatrix_trans(pack_f16(pv[2], pv[3]));
  }
};

template <int HD, kv_storage::KvFormat F>
__host__ __device__ constexpr size_t qsa_prefill_tc_unit_bytes() {
  constexpr int KT = 16;
  constexpr int LD = HD + 8;
  constexpr size_t kTileBytes = size_t(KT) * LD * sizeof(kv16);
  if constexpr (F == kv_storage::KvFormat::binary16) {
    return 2 * kTileBytes;
  } else if constexpr (F == kv_storage::KvFormat::fp8) {
    constexpr size_t kFp8Bytes = size_t(KT) * HD;
    return kTileBytes + 2 * kFp8Bytes + 2 * KT * sizeof(float) + 16;
  } else {
    constexpr size_t kRawBytes = size_t(KT) * (HD / 2);
    constexpr size_t kRbsStride = (HD / 16 < 4) ? 4 : (HD / 16);
    constexpr size_t kRbsBytes = size_t(KT) * kRbsStride;
    return kTileBytes + 2 * kRawBytes + 2 * kRbsBytes + 2 * KT * sizeof(float) + 16;
  }
}

// Prefill / wide GQA Tensor Core selected attention (mma.m16n8k16 with cp.async ping-pong K/V prefetch).
// Supports HD in {32, 64, 128, 256}, FP16, FP8, and NVFP4 KV, cells found as resolve_qsa_cell says (kv, or far).
// Grid (n, nkv * blocks a KV head): a launch's blocks run one KV head's rows after another's, so the KV head's
// cells stay in L2 while its rows read them.
// When G <= 8 and HD <= 64 (SPLIT_WARPS == 2; HD 128 and 256 take k_qsa_attend_prefill_tc_cols): 2 warps split
// `count` in 16-key tiles (even/odd tiles), each with its own ping-pong K/V shared memory (zero __syncthreads inside
// the main loop), merging deterministically at the end.
// When G > 8 (SPLIT_WARPS == 1, HT warps = ceil(G/8) <= 4): HT warps share a single ping-pong K/V tile so K and V
// are read ONCE for all G query heads (e.g. 12x or 16x reuse).
template <int HD, kv_storage::KvFormat F, int SPLIT_WARPS>
__global__ void k_qsa_attend_prefill_tc(SparseIndex ix, const int* __restrict__ selected, const float* __restrict__ q,
                                        KvRef kv, const int* __restrict__ group_to_slot, KvRef far, int nh, int nkv,
                                        const float* __restrict__ gate, int ld, float* __restrict__ out, int first,
                                        const DevParams* p, QsaExactWindow ew) {
  using kv_storage::KvFormat;
  constexpr bool FP8 = F == KvFormat::fp8;
  constexpr bool NV = F == KvFormat::nvfp4;
  constexpr bool SCALED = F != KvFormat::binary16;
  constexpr int KT = 16;
  constexpr int KS = HD / 16;
  constexpr int LD = HD + 8;

  const int G = nh / nkv;
  const int HT = (G + 7) / 8;
  const int local_r = blockIdx.x, r = first + local_r;
  const int kvh = (SPLIT_WARPS == 2 || HT <= 4) ? int(blockIdx.y) : int(blockIdx.y) / HT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g_lane = lane >> 2, t_lane = lane & 3;
  const int head_tile = (SPLIT_WARPS == 2) ? 0 : (HT <= 4 ? warp : int(blockIdx.y) % HT);
  const int h_base = head_tile * 8;

  const int base = p->position;
  const int q_pos = base + r;
  const int visible = q_pos + 1;
  const int groups = visible / ix.group;
  const int complete = min(groups, ix.keep) * ix.group;
  const int count = complete + visible % ix.group;
  const int n_tiles = (count + KT - 1) / KT;
  const int store_lo = ew.host_store ? ew.sink : 0;
  const int store_hi = ew.host_store ? (q_pos - ew.window) : base;
  const uint32_t store_len = group_to_slot && store_hi > store_lo ? uint32_t(store_hi - store_lo) : 0u;

  // Load this warp's <= 8 query heads into MMA B fragments (scaled by 2^sh so max|q| < 2^14).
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
        const int d = 16 * ks + 2 * t_lane + (e & 1) + 8 * (e >> 1);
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
  const float scale = rsqrtf(float(HD));
  float cs[2];
  bool cok[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    cok[j] = h_base + 2 * t_lane + j < G;
    cs[j] = ldexpf(scale, -__shfl_sync(0xffffffffu, sh, 4 * (2 * t_lane + j)));
  }

  // Shared memory layout:
  // FP16:  per-group-of-warps 2 ping-pong tiles of [16][LD] kv16 (each tile 8.45 KB at HD=256).
  // FP8:   per-group-of-warps 2 raw byte buffers [16][HD] + 2 scale buffers [16] + 1 kv16 tile [16][LD].
  // NVFP4: per-group-of-warps 2 code buffers [16][HD/2] + 2 block-scale buffers [16][kRbsStride] + 2 scale buffers [16] + 1 kv16 tile.
  extern __shared__ float4 sm_f4[];
  unsigned char* sm_raw = reinterpret_cast<unsigned char*>(sm_f4);
  constexpr size_t kTileBytes = size_t(KT) * LD * sizeof(kv16);
  constexpr size_t kRawBytes = NV ? (size_t(KT) * (HD / 2)) : (size_t(KT) * HD);
  constexpr int kRbsStride = (HD / 16 < 4) ? 4 : (HD / 16);
  constexpr size_t kRbsBytes = NV ? (size_t(KT) * kRbsStride) : 0;
  constexpr size_t kUnitBytes = qsa_prefill_tc_unit_bytes<HD, F>();
  static_assert(kUnitBytes % 16 == 0, "16-byte aligned unit shared memory");
  unsigned char* my_sm = sm_raw + (SPLIT_WARPS == 2 ? size_t(warp) * kUnitBytes : 0);

  kv16(*Tile0)[LD] = reinterpret_cast<kv16(*)[LD]>(my_sm);
  kv16(*Tile1)[LD] = reinterpret_cast<kv16(*)[LD]>(my_sm + (SCALED ? 0 : kTileBytes));
  [[maybe_unused]] uint8_t(*Rb_fp8)[KT][HD] = reinterpret_cast<uint8_t(*)[KT][HD]>(my_sm + kTileBytes);
  [[maybe_unused]] uint8_t(*Rb_nv)[KT][HD / 2] = reinterpret_cast<uint8_t(*)[KT][HD / 2]>(my_sm + kTileBytes);
  [[maybe_unused]] uint8_t(*Rbs)[KT][kRbsStride] =
      reinterpret_cast<uint8_t(*)[KT][kRbsStride]>(my_sm + kTileBytes + 2 * kRawBytes);
  float(*Sc)[KT] = reinterpret_cast<float(*)[KT]>(my_sm + kTileBytes + 2 * kRawBytes + 2 * kRbsBytes);

  const int loader_tid = (SPLIT_WARPS == 2) ? lane : int(threadIdx.x);
  const int loader_n = (SPLIT_WARPS == 2) ? 32 : int(blockDim.x);

  auto resolve_tile_slots = [&](int tile, int (&slots)[KT]) {
    // Lane 0..15 compute the 16 cells of this tile (resolve_qsa_cell: -1 - cell for far's) and broadcast via
    // shuffle (0 smem).
    const int k_me = tile * KT + (lane & 15);
    int my_s = 0;
    if (lane < KT && k_me < count)
      my_s = resolve_qsa_cell<false>(ix, selected, group_to_slot, kv, local_r, r, base, store_lo, store_len, groups,
                                     complete, k_me, nullptr);
#pragma unroll
    for (int j = 0; j < KT; ++j) slots[j] = __shfl_sync(0xffffffffu, my_s, j);
  };

  // This pass's K or V cells (kv's, far's) and their FP8/NVFP4 row scales.
  auto kv_bytes = [&](bool is_v, bool near) {
    return static_cast<const uint8_t*>(is_v ? (near ? kv.v : far.v) : (near ? kv.k : far.k));
  };
  auto issue_load_kv = [&](int tile, bool is_v, int dst_buf) {
    int slots[KT];
    resolve_tile_slots(tile, slots);
    if constexpr (FP8) {
      constexpr int chunks_per_key = HD / 16;
      for (int i = loader_tid; i < KT * chunks_per_key; i += loader_n) {
        const int j = i / chunks_per_key, c = (i % chunks_per_key) * 16;
        const bool ok = tile * KT + j < count;
        const int s = ok ? slots[j] : 0;
        const size_t at = (size_t(s >= 0 ? s : -1 - s) * nkv + kvh) * HD + c;
        cp_async16(&Rb_fp8[dst_buf][j][c], kv_bytes(is_v, s >= 0) + at, ok);
      }
      if (loader_tid < KT) {
        const bool ok = tile * KT + loader_tid < count;
        const int s = ok ? slots[loader_tid] : 0;
        const float* scales = s >= 0 ? (is_v ? kv.vs : kv.ks) : (is_v ? far.vs : far.ks);
        cp_async4(&Sc[dst_buf][loader_tid], scales + size_t(s >= 0 ? s : -1 - s) * nkv + kvh, ok);
      }
    } else if constexpr (NV) {
      const size_t pr = size_t(KvRef::nvfp4_row(nkv, HD));
      const size_t code_bytes = size_t(nkv) * size_t(HD / 2);
      constexpr int chunks_per_key = HD / 32;  // 16-byte code chunks per key: 1, 2, 4, 8
      for (int i = loader_tid; i < KT * chunks_per_key; i += loader_n) {
        const int j = i / chunks_per_key, c = (i % chunks_per_key) * 16;
        const bool ok = tile * KT + j < count;
        const int s = ok ? slots[j] : 0;
        const uint8_t* rowp = kv_bytes(is_v, s >= 0) + size_t(s >= 0 ? s : -1 - s) * pr;
        cp_async16(&Rb_nv[dst_buf][j][c], rowp + size_t(kvh) * (HD / 2) + c, ok);
      }
      if constexpr (HD == 256) {
        if (loader_tid < KT) {
          const bool ok = tile * KT + loader_tid < count;
          const int s = ok ? slots[loader_tid] : 0;
          const uint8_t* rowp = kv_bytes(is_v, s >= 0) + size_t(s >= 0 ? s : -1 - s) * pr;
          cp_async16(&Rbs[dst_buf][loader_tid][0], rowp + code_bytes + size_t(kvh) * 16, ok);
        }
      } else if constexpr (HD == 128) {
        for (int i = loader_tid; i < KT * 2; i += loader_n) {
          const int j = i >> 1, w = i & 1;
          const bool ok = tile * KT + j < count;
          const int s = ok ? slots[j] : 0;
          const uint8_t* rowp = kv_bytes(is_v, s >= 0) + size_t(s >= 0 ? s : -1 - s) * pr;
          cp_async4(&Rbs[dst_buf][j][w * 4], rowp + code_bytes + size_t(kvh) * 8 + w * 4, ok);
        }
      } else if constexpr (HD == 64) {
        if (loader_tid < KT) {
          const bool ok = tile * KT + loader_tid < count;
          const int s = ok ? slots[loader_tid] : 0;
          const uint8_t* rowp = kv_bytes(is_v, s >= 0) + size_t(s >= 0 ? s : -1 - s) * pr;
          cp_async4(&Rbs[dst_buf][loader_tid][0], rowp + code_bytes + size_t(kvh) * 4, ok);
        }
      } else {  // HD == 32: 2 scale bytes per key; odd kvh starts at 2 mod 4, align down within align16 row
        if (loader_tid < KT) {
          const bool ok = tile * KT + loader_tid < count;
          const int s = ok ? slots[loader_tid] : 0;
          const uint8_t* rowp = kv_bytes(is_v, s >= 0) + size_t(s >= 0 ? s : -1 - s) * pr;
          const size_t off = size_t(kvh) * 2;
          cp_async4(&Rbs[dst_buf][loader_tid][0], rowp + code_bytes + (off & ~size_t(3)), ok);
        }
      }
      if (loader_tid < KT) {
        const bool ok = tile * KT + loader_tid < count;
        const int s = ok ? slots[loader_tid] : 0;
        const float* scales = s >= 0 ? (is_v ? kv.vs : kv.ks) : (is_v ? far.vs : far.ks);
        cp_async4(&Sc[dst_buf][loader_tid], scales + size_t(s >= 0 ? s : -1 - s) * nkv + kvh, ok);
      }
    } else {
      kv16(*dst)[LD] = dst_buf ? Tile1 : Tile0;
      constexpr int chunks_per_key = HD / 8;
      for (int i = loader_tid; i < KT * chunks_per_key; i += loader_n) {
        const int j = i / chunks_per_key, c = (i % chunks_per_key) * 8;
        const bool ok = tile * KT + j < count;
        const int s = ok ? slots[j] : 0;
        const size_t at = (size_t(s >= 0 ? s : -1 - s) * nkv + kvh) * HD + c;
        cp_async16(&dst[j][c], reinterpret_cast<const kv16*>(kv_bytes(is_v, s >= 0)) + at, ok);
      }
    }
    cp_async_commit();
  };

  auto convert_scaled_to_tile = [&](int src_buf) {
    if constexpr (FP8) {
      constexpr int chunks_per_key = HD / 8;
      for (int i = loader_tid; i < KT * chunks_per_key; i += loader_n) {
        const int j = i / chunks_per_key, c = (i % chunks_per_key) * 8;
        const uint2 w = *reinterpret_cast<const uint2*>(&Rb_fp8[src_buf][j][c]);
        uint32_t hw[4];
        e4m3x4_to_f16bits(w.x, hw);
        e4m3x4_to_f16bits(w.y, hw + 2);
        *reinterpret_cast<uint4*>(&Tile0[j][c]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
      }
    } else if constexpr (NV) {
      constexpr int blocks_per_key = HD / 16;
      const int bs_off = (HD == 32) ? ((kvh & 1) * 2) : 0;
      for (int i = loader_tid; i < KT * blocks_per_key; i += loader_n) {
        const int j = i / blocks_per_key, b = i % blocks_per_key, c = b * 16;
        const uint2 cw = *reinterpret_cast<const uint2*>(&Rb_nv[src_buf][j][b * 8]);
        const __half2 sv = e4m3_to_f16x2(Rbs[src_buf][j][bs_off + b]);
        uint32_t h0[4], h1[4];
        e2m1x8_to_f16x8(cw.x, h0);
        e2m1x8_to_f16x8(cw.y, h1);
        *reinterpret_cast<uint4*>(&Tile0[j][c]) =
            make_uint4(hmul2_bits(h0[0], sv), hmul2_bits(h0[1], sv), hmul2_bits(h0[2], sv), hmul2_bits(h0[3], sv));
        *reinterpret_cast<uint4*>(&Tile0[j][c + 8]) =
            make_uint4(hmul2_bits(h1[0], sv), hmul2_bits(h1[1], sv), hmul2_bits(h1[2], sv), hmul2_bits(h1[3], sv));
      }
    }
  };

  auto sync_loader = [&]() {
    if constexpr (SPLIT_WARPS == 2) __syncwarp();
    else __syncthreads();
  };

  float o[KS][4];
#pragma unroll
  for (int mt = 0; mt < KS; ++mt) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  int ve = INT_MIN;

  const int tile_start = (SPLIT_WARPS == 2) ? warp : 0;
  const int tile_step = (SPLIT_WARPS == 2) ? 2 : 1;

  if (tile_start < n_tiles) {
    issue_load_kv(tile_start, false, 0);  // prefetch K of first tile into buf 0
    for (int tile = tile_start; tile < n_tiles; tile += tile_step) {
      // Prefetch V of current tile into buf 1 while waiting for K in buf 0.
      issue_load_kv(tile, true, 1);
      cp_async_wait<1>();
      sync_loader();
      if constexpr (SCALED) {
        convert_scaled_to_tile(0);
        sync_loader();
      }

      // S^T = K @ Q^T
      float sp[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        uint32_t a[4];
        ldmatrix_x4(a, &Tile0[lane & 15][16 * ks + (lane >> 4) * 8]);
        mma_f16(sp, a, bq[ks]);
      }

      float ksc[2] = {1.f, 1.f};
      if constexpr (SCALED) {
        ksc[0] = Sc[0][g_lane];
        ksc[1] = Sc[0][g_lane + 8];
      }
      QsaProbabilities<SCALED> probs;
      probs.update(sp, g_lane, tile * KT, count, cok, cs, ksc, m, l);

      // Wait for V in buf 1 while prefetching K of next tile into buf 0.
      sync_loader();  // ensure K reads from Tile0 / Rb[0] finished before overwriting buf 0
      const int next_tile = tile + tile_step;
      if (next_tile < n_tiles) {
        issue_load_kv(next_tile, false, 0);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      sync_loader();
      if constexpr (SCALED) {
        convert_scaled_to_tile(1);
        sync_loader();
      }

      probs.rescale(g_lane, SCALED ? Sc[1] : nullptr, ve, o);
      uint32_t bp[2];
      probs.pack(bp);
      kv16(*Vtile)[LD] = SCALED ? Tile0 : Tile1;
#pragma unroll
      for (int mt = 0; mt < KS; ++mt) {
        uint32_t a[4];
        ldmatrix_x4_t(a, &Vtile[(lane & 7) + ((lane >> 4) << 3)][16 * mt + ((lane >> 3) & 1) * 8]);
        mma_f16(o[mt], a, bp);
      }
      sync_loader();
    }
  }

  // Reduce l[j] across the 8 key-lanes of each column.
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) l[j] = __fadd_rn(l[j], __shfl_xor_sync(0xffffffffu, l[j], x));

  const float unscale = SCALED ? (ve != INT_MIN ? ldexpf(1.f, ve - kQsaQueryTop) : 0.f) : (1.f / kQsaPScale);

  if constexpr (SPLIT_WARPS == 2) {
    // Reuse sm_raw for deterministic warp 0 + warp 1 merge: m[8] + l[8] + o[8 * HD] floats (<= 8.26 KB).
    __syncthreads();
    float* merge_m = reinterpret_cast<float*>(sm_raw);
    float* merge_l = merge_m + 8;
    float* merge_o = merge_l + 8;
    if (warp == 1) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        if (!cok[j]) continue;
        const int hl = 2 * t_lane + j;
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
    if (warp == 0) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        if (!cok[j]) continue;
        const int hl = 2 * t_lane + j;
        const int h = kvh * G + hl;
        const float m0 = m[j], l0 = l[j];
        const float m1 = merge_m[hl], l1 = merge_l[hl];
        const float top = fmaxf(m0, m1);
        const float f0 = m0 == -INFINITY ? 0.f : expf(m0 - top);
        const float f1 = m1 == -INFINITY ? 0.f : expf(m1 - top);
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

// The wide pass for G <= 8 at HD 128 and 256: W = HD / 64 warps take every 16-key tile together, warp w owning
// columns [64 w, 64 w + 64) of Q, K, V and O.  A warp loads and reads only its own columns' K and V (its own
// ping-pong shared memory), so a thread holds a quarter (HD 256) or half (HD 128) of the accumulators the split-tile
// kernel did and a block's shared memory is the same for 4 warps as it was for 2.  A tile's scores add the warps'
// 64-column partial dot products in shared memory in a fixed order, (w0 + w1) + (w2 + w3), after the tile's
// __syncthreads; every warp then runs the same online softmax on the same scores (its m, l, P identical to the other
// warps') and multiplies its own columns of V.  The query scale 2^sh is the largest |q| of a head over all HD columns,
// as in the split-tile kernel. One warp resolves the cells and FP8 scales two tiles ahead for the block. Loading
// FP8 bytes directly with ldmatrix and converting in registers keeps shared memory at 10.75 KiB for HD 256.
// K keeps its exact dot-product order. V pairs even and odd output columns, undone at the store. Neither the
// traversal nor the reduction depends on the other rows in the pass (Contract K).
template <int HD, kv_storage::KvFormat F>
__global__ void __launch_bounds__(HD / 2, 8) k_qsa_attend_prefill_tc_cols(
    SparseIndex ix, const int* __restrict__ selected, const float* __restrict__ q, KvRef kv,
    const int* __restrict__ group_to_slot, KvRef far, int nh, int nkv, const float* __restrict__ gate, int ld,
    float* __restrict__ out, int first, const DevParams* p, QsaExactWindow ew) {
  static_assert(HD == 128 || HD == 256, "column-split wide pass: HD 128 or 256");
  using kv_storage::KvFormat;
  constexpr bool FP8 = F == KvFormat::fp8;
  constexpr bool NV = F == KvFormat::nvfp4;
  constexpr bool SCALED = F != KvFormat::binary16;
  constexpr int KT = 16;
  constexpr int CW = 64;          // a warp's columns
  constexpr int W = HD / CW;      // warps
  constexpr int KSW = CW / 16;    // a warp's 16-column MMA steps
  // Cells expire at the score barrier. Scaled (FP8/NVFP4) row scales are still needed afterwards, through probs.rescale.
  constexpr int kSlotRing = SCALED ? 4 : 3;
  auto ring_index = [](int tile) { return SCALED ? (tile & (kSlotRing - 1)) : tile % kSlotRing; };
  static_assert(KSW % 2 == 0, "direct FP8/NVFP4 ldmatrix loads two 16-column MMA steps at a time");
  // Bank-conflict-free 16-byte chunk XOR swizzles (0 row padding): kv16 [KT][CW], raw FP8 [KT][CW], raw NVFP4 [KT][CW/2].
  [[maybe_unused]] auto sw = [](int row, int col) { return col ^ ((row & 7) << 3); };
  [[maybe_unused]] auto sw_raw = [](int row, int col) { return col ^ (((row >> 1) & 3) << 4); };
  [[maybe_unused]] auto sw_raw4 = [](int row, int col) { return col ^ (((row >> 2) & 1) << 4); };

  // Shared memory, per warp: FP16 swizzled K and V tiles [KT][CW]; FP8 raw K and V bytes [2][KT][CW] only;
  // NVFP4 raw K and V code bytes [2][KT][CW/2] + block-scale words [2][KT] (no kv16 staging tile).
  // Per block: one partial-score buffer (reused for prologue query maxima), the cell ring, and (FP8/NVFP4)
  // the 4-slot K and V row-scale rings filled once per tile by the resolver warp.
  constexpr size_t kTile = size_t(KT) * CW * sizeof(kv16);
  constexpr size_t kRaw = NV ? (size_t(KT) * (CW / 2)) : (size_t(KT) * CW);
  constexpr size_t kRbs = NV ? (size_t(KT) * sizeof(uint32_t)) : 0;
  constexpr size_t kWarpBytes = NV ? (2 * kRaw + 2 * kRbs) : FP8 ? (2 * kRaw) : (2 * kTile);
  constexpr size_t kSpAt = W * kWarpBytes;
  constexpr size_t kSlotAt = kSpAt + size_t(W) * 32 * sizeof(float4);
  constexpr size_t kScaleAt = kSlotAt + size_t(kSlotRing) * KT * sizeof(int);
  constexpr size_t kBytes = kScaleAt + (SCALED ? size_t(2) * kSlotRing * KT * sizeof(float) : 0);
  static_assert(kWarpBytes % 16 == 0 && kSpAt % 16 == 0 && kSlotAt % 16 == 0 && kScaleAt % 16 == 0,
                "16-byte aligned shared memory");
  static_assert(size_t(W) * 32 * sizeof(float4) >= size_t(W) * 8 * sizeof(float), "s_sp holds prologue s_qmx");
  __shared__ __align__(16) unsigned char sm[kBytes];

  const int G = nh / nkv;
  const int local_r = blockIdx.x, r = first + local_r, kvh = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g_lane = lane >> 2, t_lane = lane & 3;
  const int col0 = warp * CW;

  unsigned char* my_sm = sm + size_t(warp) * kWarpBytes;
  [[maybe_unused]] kv16(*Kt)[CW] = reinterpret_cast<kv16(*)[CW]>(my_sm);
  [[maybe_unused]] kv16(*Vt)[CW] = reinterpret_cast<kv16(*)[CW]>(my_sm + (SCALED ? 0 : kTile));
  [[maybe_unused]] uint8_t(*Rb_fp8)[KT][CW] = reinterpret_cast<uint8_t(*)[KT][CW]>(my_sm);
  [[maybe_unused]] uint8_t(*Rb_nv)[KT][CW / 2] = reinterpret_cast<uint8_t(*)[KT][CW / 2]>(my_sm);
  [[maybe_unused]] uint32_t(*Rbs)[KT] = reinterpret_cast<uint32_t(*)[KT]>(my_sm + 2 * kRaw);
  float4(*s_sp)[32] = reinterpret_cast<float4(*)[32]>(sm + kSpAt);
  int(*s_slot)[KT] = reinterpret_cast<int(*)[KT]>(sm + kSlotAt);
  [[maybe_unused]] float(*s_ks)[KT] = SCALED ? reinterpret_cast<float(*)[KT]>(sm + kScaleAt) : nullptr;
  [[maybe_unused]] float(*s_vs)[KT] =
      SCALED ? reinterpret_cast<float(*)[KT]>(sm + kScaleAt + size_t(kSlotRing) * KT * sizeof(float)) : nullptr;
  float(*s_qmx)[8] = reinterpret_cast<float(*)[8]>(sm + kSpAt);

  const int base = p->position;
  const int q_pos = base + r;
  const int visible = q_pos + 1;
  const int groups = visible / ix.group;
  const int complete = min(groups, ix.keep) * ix.group;
  const int count = complete + visible % ix.group;
  const int n_tiles = (count + KT - 1) / KT;
  const int store_lo = ew.host_store ? ew.sink : 0;
  const int store_hi = ew.host_store ? (q_pos - ew.window) : base;
  const uint32_t store_len = group_to_slot && store_hi > store_lo ? uint32_t(store_hi - store_lo) : 0u;

  // Key k's cell (0 past count: its loads zero-fill).
  auto resolve = [&](int k) {
    return k < count ? resolve_qsa_cell<false>(ix, selected, group_to_slot, kv, local_r, r, base, store_lo, store_len,
                                               groups, complete, k, nullptr)
                     : 0;
  };
  auto load_scales = [&](int s, int k, float& ks_out, float& vs_out) {
    if constexpr (SCALED) {
      if (k < count) {
        const size_t cell = size_t(s >= 0 ? s : -1 - s) * nkv + kvh;
        const KvRef& from = s >= 0 ? kv : far;
        ks_out = __ldg(from.ks + cell);
        vs_out = __ldg(from.vs + cell);
      } else {
        ks_out = 0.f;
        vs_out = 0.f;
      }
    }
  };

  // This warp's columns of the <= 8 query heads as MMA B fragments, scaled by 2^sh so max|q| < 2^14 (the max over
  // all HD columns: each warp's, then the block's).
  uint32_t bq[KSW][2];
  int sh = 0;
  {
    const bool qok = g_lane < G;
    float qx[KSW][4];
    float mx = 0.f;
    const float* qp = q + (size_t(r) * nh + kvh * G + (qok ? g_lane : 0)) * HD + col0;
#pragma unroll
    for (int ks = 0; ks < KSW; ++ks) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int d = 16 * ks + 2 * t_lane + (e & 1) + 8 * (e >> 1);
        qx[ks][e] = qok ? qp[d] : 0.f;
        mx = fmaxf(mx, fabsf(qx[ks][e]));
      }
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    if (t_lane == 0) s_qmx[warp][g_lane] = mx;
    // The first two tiles' cells and scaled row scales (warp 0: lanes 0..15 tile 0, 16..31 tile 1).
    if (warp == 0) {
      const int t01 = lane >> 4, j01 = lane & 15;
      const int s01 = resolve(lane);
      s_slot[t01][j01] = s01;
      if constexpr (SCALED) {
        float ks01 = 0.f, vs01 = 0.f;
        load_scales(s01, lane, ks01, vs01);
        s_ks[t01][j01] = ks01;
        s_vs[t01][j01] = vs01;
      }
    }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < W; ++w) mx = fmaxf(mx, s_qmx[w][g_lane]);
    __syncthreads();  // all warps done reading s_qmx before tile 0 writes s_sp (aliased)
    int ex = 0;
    frexpf(mx, &ex);
    sh = kQsaQueryTop - ex;
#pragma unroll
    for (int ks = 0; ks < KSW; ++ks) {
      bq[ks][0] = pack_f16(ldexpf(qx[ks][0], sh), ldexpf(qx[ks][1], sh));
      bq[ks][1] = pack_f16(ldexpf(qx[ks][2], sh), ldexpf(qx[ks][3], sh));
    }
  }
  const float scale = rsqrtf(float(HD));
  float cs[2];
  bool cok[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    cok[j] = 2 * t_lane + j < G;
    cs[j] = ldexpf(scale, -__shfl_sync(0xffffffffu, sh, 4 * (2 * t_lane + j)));
  }

  // This warp's columns of tile `tile`'s K (buffer 0) or V (buffer 1); cells from the ring.
  auto issue_load = [&](int tile, bool is_v) {
    const int* slots = s_slot[ring_index(tile)];
    const int buf = is_v ? 1 : 0;
    if constexpr (FP8) {
      constexpr int kChunks = CW / 16;  // 16-byte chunks a key
#pragma unroll
      for (int it = 0; it < KT * kChunks / 32; ++it) {
        const int i = lane + 32 * it, j = i / kChunks, c = (i % kChunks) * 16;
        const bool ok = tile * KT + j < count;
        const int s = slots[j];
        const uint8_t* src = static_cast<const uint8_t*>(is_v ? (s >= 0 ? kv.v : far.v) : (s >= 0 ? kv.k : far.k));
        cp_async16(&Rb_fp8[buf][j][sw_raw(j, c)], src + (size_t(s >= 0 ? s : -1 - s) * nkv + kvh) * HD + col0 + c, ok);
      }
    } else if constexpr (NV) {
      const size_t pr = size_t(KvRef::nvfp4_row(nkv, HD));
      const size_t code_bytes = size_t(nkv) * size_t(HD / 2);
      {
        const int j = lane >> 1, c = (lane & 1) * 16;
        const bool ok = tile * KT + j < count;
        const int s = slots[j];
        const uint8_t* src = static_cast<const uint8_t*>(is_v ? (s >= 0 ? kv.v : far.v) : (s >= 0 ? kv.k : far.k));
        const uint8_t* rowp = src + size_t(s >= 0 ? s : -1 - s) * pr;
        cp_async16(&Rb_nv[buf][j][sw_raw4(j, c)], rowp + size_t(kvh) * (HD / 2) + size_t(col0 / 2) + c, ok);
      }
      if (lane < KT) {
        const bool ok = tile * KT + lane < count;
        const int s = slots[lane];
        const uint8_t* src = static_cast<const uint8_t*>(is_v ? (s >= 0 ? kv.v : far.v) : (s >= 0 ? kv.k : far.k));
        const uint8_t* rowp = src + size_t(s >= 0 ? s : -1 - s) * pr;
        cp_async4(&Rbs[buf][lane], rowp + code_bytes + size_t(kvh) * (HD / 16) + size_t(warp) * 4, ok);
      }
    } else {
      kv16(*dst)[CW] = is_v ? Vt : Kt;
      constexpr int kChunks = CW / 8;
#pragma unroll
      for (int it = 0; it < KT * kChunks / 32; ++it) {
        const int i = lane + 32 * it, j = i / kChunks, c = (i % kChunks) * 8;
        const bool ok = tile * KT + j < count;
        const int s = slots[j];
        const kv16* src = static_cast<const kv16*>(is_v ? (s >= 0 ? kv.v : far.v) : (s >= 0 ? kv.k : far.k));
        cp_async16(&dst[j][sw(j, c)], src + (size_t(s >= 0 ? s : -1 - s) * nkv + kvh) * HD + col0 + c, ok);
      }
    }
    cp_async_commit();
  };

  float o[KSW][4];
#pragma unroll
  for (int mt = 0; mt < KSW; ++mt) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  int ve = INT_MIN;

  if (n_tiles > 0) issue_load(0, false);
  for (int tile = 0; tile < n_tiles; ++tile) {
    const int ring = ring_index(tile);
    const int ahead_tile = tile + 2;
    // Cells and scaled row scales of tile + 2, resolved by one warp (in turn) and published by this tile's barrier.
    // Its previous use finished before the preceding barrier (tile - 2 for scaled, tile - 1 for FP16 cells).
    const bool resolver = warp == tile % W && lane < KT && ahead_tile < n_tiles;
    int ahead = 0;
    [[maybe_unused]] float ks_ahead = 0.f, vs_ahead = 0.f;
    if (resolver) {
      const int ak = ahead_tile * KT + lane;
      ahead = resolve(ak);
      load_scales(ahead, ak, ks_ahead, vs_ahead);
    }

    issue_load(tile, true);  // V of this tile, while K arrives
    cp_async_wait<1>();
    __syncwarp();

    // This warp's 64 columns of S^T = K @ Q^T.
    float sp[4] = {0.f, 0.f, 0.f, 0.f};
    if constexpr (FP8) {
      // ldmatrix_x4 on raw bytes leaves bytes [4*t_lane .. 4*t_lane + 3] in each lane; shuffle within the 4-lane
      // t_lane group to assemble exact mma.m16n8k16 A-fragment order (2*t_lane, 2*t_lane + 1, 2*t_lane + 8, +9).
      const int sh_lo = (lane & ~3) | (t_lane >> 1);
      const int sh_hi = sh_lo | 2;
      const uint32_t perm_k = (t_lane & 1) ? 0x7632u : 0x5410u;
      auto unpack_k = [&](uint32_t r_lo, uint32_t r_hi, uint32_t (&a)[4]) {
        const uint32_t u0 = __shfl_sync(0xffffffffu, r_lo, sh_lo);
        const uint32_t u2 = __shfl_sync(0xffffffffu, r_lo, sh_hi);
        const uint32_t v0 = __shfl_sync(0xffffffffu, r_hi, sh_lo);
        const uint32_t v2 = __shfl_sync(0xffffffffu, r_hi, sh_hi);
        uint32_t hw0[2], hw1[2];
        e4m3x4_to_f16bits(__byte_perm(u0, u2, perm_k), hw0);
        e4m3x4_to_f16bits(__byte_perm(v0, v2, perm_k), hw1);
        a[0] = hw0[0];
        a[1] = hw1[0];
        a[2] = hw0[1];
        a[3] = hw1[1];
      };
#pragma unroll
      for (int pair = 0; pair < KSW / 2; ++pair) {
        uint32_t r_k[4], a[4];
        const int kr = lane & 15, kc = 32 * pair + (lane >> 4) * 16;
        ldmatrix_x4(r_k, &Rb_fp8[0][kr][sw_raw(kr, kc)]);
        unpack_k(r_k[0], r_k[1], a);
        mma_f16(sp, a, bq[2 * pair]);
        unpack_k(r_k[2], r_k[3], a);
        mma_f16(sp, a, bq[2 * pair + 1]);
      }
    } else if constexpr (NV) {
      // Single ldmatrix_x4 loads all 64 columns (32 code bytes/key); each step ks = 0..3 assembles exact
      // mma.m16n8k16 A-fragment order for keys g_lane and g_lane + 8 in natural ascending ks order.
      uint32_t r_k[4];
      const int kr = lane & 15, kc = (lane >> 4) * 16;
      ldmatrix_x4(r_k, &Rb_nv[0][kr][sw_raw4(kr, kc)]);
      const uint32_t bs_g0 = Rbs[0][g_lane], bs_g8 = Rbs[0][g_lane + 8];
      const uint32_t perm_t = 0x0040u + 0x0011u * uint32_t(t_lane);
#pragma unroll
      for (int ks = 0; ks < KSW; ++ks) {
        const uint32_t src_lo = (ks & 2) ? r_k[2] : r_k[0];
        const uint32_t src_hi = (ks & 2) ? r_k[3] : r_k[1];
        const int sh0 = (lane & ~3) | ((ks & 1) << 1);
        const int sh1 = sh0 | 1;
        const uint32_t u0 = __shfl_sync(0xffffffffu, src_lo, sh0);
        const uint32_t u1 = __shfl_sync(0xffffffffu, src_lo, sh1);
        const uint32_t v0 = __shfl_sync(0xffffffffu, src_hi, sh0);
        const uint32_t v1 = __shfl_sync(0xffffffffu, src_hi, sh1);
        const uint32_t q0 = __byte_perm(u0, u1, perm_t);
        const uint32_t q8 = __byte_perm(v0, v1, perm_t);
        uint32_t h[4], a[4];
        e2m1x8_to_f16x8(__byte_perm(q0, q8, 0x5410u), h);
        const __half2 s0 = e4m3_to_f16x2(uint8_t((bs_g0 >> (8 * ks)) & 0xFFu));
        const __half2 s8 = e4m3_to_f16x2(uint8_t((bs_g8 >> (8 * ks)) & 0xFFu));
        a[0] = hmul2_bits(h[0], s0);
        a[1] = hmul2_bits(h[2], s8);
        a[2] = hmul2_bits(h[1], s0);
        a[3] = hmul2_bits(h[3], s8);
        mma_f16(sp, a, bq[ks]);
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < KSW; ++ks) {
        uint32_t a[4];
        const int kr = lane & 15, kc = 16 * ks + (lane >> 4) * 8;
        ldmatrix_x4(a, &Kt[kr][sw(kr, kc)]);
        mma_f16(sp, a, bq[ks]);
      }
    }
    __syncwarp();  // the warp's reads of K done: the next tile's K may land
    if (tile + 1 < n_tiles) issue_load(tile + 1, false);

    s_sp[warp][lane] = make_float4(sp[0], sp[1], sp[2], sp[3]);
    if (resolver) {
      const int ahead_ring = ring_index(ahead_tile);
      s_slot[ahead_ring][lane] = ahead;
      if constexpr (SCALED) {
        s_ks[ahead_ring][lane] = ks_ahead;
        s_vs[ahead_ring][lane] = vs_ahead;
      }
    }
    __syncthreads();
    {
      float4 t[W];
#pragma unroll
      for (int w = 0; w < W; ++w) t[w] = s_sp[w][lane];
      __syncthreads();  // all warps read s_sp immediately after the barrier (zero skew) so next tile may reuse it
      qsa_reduce_scores(t, sp);
    }

    float ksc[2] = {1.f, 1.f};
    if constexpr (SCALED) {
      ksc[0] = s_ks[ring][g_lane];
      ksc[1] = s_ks[ring][g_lane + 8];
    }
    QsaProbabilities<SCALED> probs;
    probs.update(sp, g_lane, tile * KT, count, cok, cs, ksc, m, l);
    // Scaled caches can hide the scale reduction behind V's copy. Keep the FP16 schedule and fragment lifetimes.
    auto wait_v = [&]() {
      if (tile + 1 < n_tiles) cp_async_wait<1>();
      else cp_async_wait<0>();
      __syncwarp();
    };
    if constexpr (!SCALED) wait_v();
    probs.rescale(g_lane, SCALED ? s_vs[ring] : nullptr, ve, o);
    uint32_t bp[2];
    probs.pack(bp);

    if constexpr (FP8) {
      wait_v();
#pragma unroll
      for (int pair = 0; pair < KSW / 2; ++pair) {
        uint32_t r_v[4], a[4];
        const int vr = (lane & 7) + ((lane >> 4) << 3), vc = 32 * pair + ((lane >> 3) & 1) * 16;
        ldmatrix_x4_t(r_v, &Rb_fp8[1][vr][sw_raw(vr, vc)]);
        e4m3x4_to_f16bits(__byte_perm(r_v[0], 0u, 0x3120u), a);
        e4m3x4_to_f16bits(__byte_perm(r_v[2], 0u, 0x3120u), a + 2);
        mma_f16(o[2 * pair], a, bp);
        e4m3x4_to_f16bits(__byte_perm(r_v[1], 0u, 0x3120u), a);
        e4m3x4_to_f16bits(__byte_perm(r_v[3], 0u, 0x3120u), a + 2);
        mma_f16(o[2 * pair + 1], a, bp);
      }
    } else if constexpr (NV) {
      wait_v();
      uint32_t r_v[4];
      const int vr = (lane & 7) + ((lane >> 4) << 3), vc = ((lane >> 3) & 1) * 16;
      ldmatrix_x4_t(r_v, &Rb_nv[1][vr][sw_raw4(vr, vc)]);
#pragma unroll
      for (int hb = 0; hb < 2; ++hb) {
        const int bs_sh = 8 * (2 * hb + (g_lane >> 2));
        const __half2 s_lo = e4m3x2_to_f16x2(uint8_t((Rbs[1][2 * t_lane] >> bs_sh) & 0xFFu),
                                             uint8_t((Rbs[1][2 * t_lane + 1] >> bs_sh) & 0xFFu));
        const __half2 s_hi = e4m3x2_to_f16x2(uint8_t((Rbs[1][2 * t_lane + 8] >> bs_sh) & 0xFFu),
                                             uint8_t((Rbs[1][2 * t_lane + 9] >> bs_sh) & 0xFFu));
        uint32_t h_lo[4], h_hi[4], a[4];
        e2m1x8_to_f16x8(r_v[hb], h_lo);
        e2m1x8_to_f16x8(r_v[2 + hb], h_hi);
        a[0] = hmul2_bits(__byte_perm(h_lo[0], h_lo[2], 0x5410u), s_lo);
        a[1] = hmul2_bits(__byte_perm(h_lo[0], h_lo[2], 0x7632u), s_lo);
        a[2] = hmul2_bits(__byte_perm(h_hi[0], h_hi[2], 0x5410u), s_hi);
        a[3] = hmul2_bits(__byte_perm(h_hi[0], h_hi[2], 0x7632u), s_hi);
        mma_f16(o[2 * hb], a, bp);
        a[0] = hmul2_bits(__byte_perm(h_lo[1], h_lo[3], 0x5410u), s_lo);
        a[1] = hmul2_bits(__byte_perm(h_lo[1], h_lo[3], 0x7632u), s_lo);
        a[2] = hmul2_bits(__byte_perm(h_hi[1], h_hi[3], 0x5410u), s_hi);
        a[3] = hmul2_bits(__byte_perm(h_hi[1], h_hi[3], 0x7632u), s_hi);
        mma_f16(o[2 * hb + 1], a, bp);
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < KSW; ++mt) {
        uint32_t a[4];
        const int vr = (lane & 7) + ((lane >> 4) << 3), vc = 16 * mt + ((lane >> 3) & 1) * 8;
        ldmatrix_x4_t(a, &Vt[vr][sw(vr, vc)]);
        mma_f16(o[mt], a, bp);
      }
    }
    __syncwarp();  // the warp's reads of V done: the next tile's V may land
  }

  // Reduce l[j] across the 8 key-lanes of each column.
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) l[j] = __fadd_rn(l[j], __shfl_xor_sync(0xffffffffu, l[j], x));

  const float unscale = SCALED ? (ve != INT_MIN ? ldexpf(1.f, ve - kQsaQueryTop) : 0.f) : (1.f / kQsaPScale);
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    if (!cok[j]) continue;
    const int h = kvh * G + 2 * t_lane + j;
    const float inv = l[j] > 0.f ? (unscale / l[j]) : 0.f;
#pragma unroll
    for (int mt = 0; mt < KSW; ++mt) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int d = NV  ? (col0 + 32 * (mt >> 1) + 4 * g_lane + 2 * (mt & 1) + half)
                    : FP8 ? (col0 + 16 * mt + 2 * g_lane + half)
                          : (col0 + 16 * mt + g_lane + 8 * half);
        float val = o[mt][2 * half + j] * inv;
        if (gate) val *= 1.f / (1.f + expf(-gate[size_t(r) * ld + h * HD + d]));
        out[(size_t(r) * nh + h) * HD + d] = val;
      }
    }
  }
}

// A prompt pass's BlockUnion (HD 256, G <= 8, FP8 K/V, groups of 4, no rounded host store, kQsaUnionMinRows rows a
// pass or more: launch_prefill_tc): a block takes 8 adjacent rows, warp w row w with its <= 8 query heads over all 256
// columns.  Adjacent rows select mostly the same groups, so the block walks the ascending union of its rows' groups
// once, copying each union tile's K and V bytes into shared memory a single time for all 8 warps; a warp masks to
// -inf the keys its row did not select.
//
// The union.  A row's groups are ascending (the select emits them in group order; a row that sees no more groups than
// kept takes 0 .. groups - 1).  The block merges them in windows of kQsaUnionWindow group IDs from the smallest group
// not yet taken: each warp marks its row's groups in the window in a shared bitmap (a bit a row), then the block
// compacts the bitmap, in ascending order, into a ring of entries (group, rows reading it).  No hash table, no
// capacity to overflow and no global scratch: a window makes at most 2 * kQsaUnionWindow entries, the ring keeps
// them until their tile's cells are resolved.  The windows run in parallel over the block's threads, so no group's
// merge waits on a load of the group before it.  A row past keep reads a group below `base` through group_to_slot,
// one within keep reads its keys in place (KvRef::slot_of), as resolve_qsa_cell says; where both kinds share a block
// (one block a pass at most) they read the group as two entries.  The rows' trailing partial groups (at most 10
// consecutive positions over 8 rows) are one last tile, each key kept for exactly the rows whose tail holds it.
//
// Arithmetic.  E4M3 (FP8_MMA, code for sm_90 or later): 32-key tiles (8 groups).  The query is e4m3 with a
// scale a head (its largest |q| maps to 448), the scores mma.m16n8k32 e4m3 x e4m3 -> float32 straight from the
// cache's bytes; P times the keys' V scales is e4m3 with a scale a tile and head (the tile's largest maps to 448),
// O^T += V^T P^T on mma.m16n8k32 straight from the cache's bytes, a tile's sums folded into float32 O as
// o * alpha + sums * scale.  Key 4 t + i of P's B fragment is key (2 t, 2 t + 8, 2 t + 1, 2 t + 9)[i] of the tile (+16
// for the second half) so that movmatrix leaves P's bytes where m16n8k32 takes them, and V's A fragment reads the
// same keys (two byte_perms of ldmatrix.trans words a fragment register pair); A rows g and g + 8 are columns 2 g and
// 2 g + 1 of a 16-column tile, undone at the store.  Without E4M3 (FP8_MMA false, option qsa_union=f16): the same block and union on
// mma.m16n8k16 with 16-key tiles, binary16 Q times 2^sh, K and V converted exactly from e4m3 in registers (K's 16
// columns of a step in the order ldmatrix leaves them, Q's B fragment in the same order), P times the V scales in
// binary16 with a power-of-two scale a tile and head.
//
// Not Contract K: a row's tiles, the order of its sums and its probabilities' scales follow the rows beside it (the
// owner accepts this for prompt passes on KL: a pass's chunks of kQsaUnionMinRows rows or more; a short last chunk,
// rounds and every other shape keep k_qsa_attend_prefill_tc_cols).
constexpr int kQsaUnionRows = 8;       // a block's rows, a warp each
constexpr int kQsaUnionChunk = 512;    // a pass's rows in chunks of this many from its first (launch_prefill_tc)
constexpr int kQsaUnionMinRows = 128;  // a chunk's rows from which launch_prefill_tc takes the union kernel
static_assert(kQsaCacheTile % kQsaUnionRows == 0, "a hosted pass's tiles of kQsaCacheTile rows start union blocks");
constexpr int kQsaUnionGroup = 4;      // positions a group
constexpr int kQsaUnionWindow = 256;   // group IDs a merge window spans (a bitmap word, two groups, a thread)
constexpr int kQsaUnionRing = 1024;    // union entries kept: a window's 2 * 256 past the tile being resolved
constexpr float kQsaUnionFloor = 1e-30f;  // a largest |value| below it scales as zero (its inverse stays finite)

// 2^x on the SFU (ex2.approx.ftz: relative error near 2^-22, far below the e4m3 rounding of the probabilities it
// feeds; -inf gives 0).  exp2f's range handling costs the union kernel registers it spills at 2 blocks an SM.
__device__ __forceinline__ float qsa_union_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// A special register read afresh (asm volatile: never merged with an earlier read), so that values the epilogue
// derives from it are not held in registers over the union kernel's loop.
__device__ __forceinline__ int qsa_union_ctaid_x() {
  int v;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(v));
  return v;
}
__device__ __forceinline__ int qsa_union_ctaid_y() {
  int v;
  asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(v));
  return v;
}
// A float from global into shared memory through the current cp.async group (no register held while it flies).
__device__ __forceinline__ void qsa_union_cp_async4(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s), "l"(gmem));
}

// FP8_MMA's code below sm_90 is never launched (qsa_union_e4m3_loaded: sm_89's e4m3 sums are not float32's): a trap
// there.  The binary16 body (FP8_MMA false) is compiled for every code (option qsa_union=f16: qsa_union_form).
// Q8: the output as the out projection's 8-bit inputs (q8: GGML block weights that take them), k_stage_q8's bits from
// the float32 values the plain epilogue stores (a group of 32 columns of a head is columns 2 g, 2 g + 1 of two
// 16-column tiles in the 8 lanes of one t, so its largest magnitude is theirs, shuffled), in place of `out`.
template <int HD, bool FP8_MMA, bool Q8 = false>
__global__ void __launch_bounds__(kQsaUnionRows * 32, 2) k_qsa_attend_prefill_union(
    SparseIndex ix, const int* __restrict__ selected, const float* __restrict__ q, KvRef kv,
    const int* __restrict__ group_to_slot, KvRef far, int nh, int nkv, const float* __restrict__ gate, int ld,
    float* __restrict__ out, int first, int n, const DevParams* p, Out q8) {
  static_assert(HD == 256, "BlockUnion prefill: head dim 256");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  if constexpr (FP8_MMA) {
    __trap();
  } else {
#endif
  constexpr bool E4M3 = FP8_MMA;
  constexpr unsigned kAll = 0xffffffffu;
  constexpr int NT = kQsaUnionRows * 32;
  constexpr int KT = E4M3 ? 32 : 16;       // keys a tile
  constexpr int GT = KT / kQsaUnionGroup;  // union entries a tile
  constexpr int MP = KT / 16;              // 16-key score MMAs a K step
  constexpr int CH = HD / 16;              // 16-byte chunks of a key's row; 16-column output tiles
  constexpr int QB = E4M3 ? HD / 32 : HD / 16;  // Q's B fragments (a K step each)
  constexpr int kRingMask = kQsaUnionRing - 1;
  static_assert(kQsaUnionWindow / 2 <= NT, "a thread compacts at most one bitmap word");
  static_assert((kQsaUnionRing & kRingMask) == 0 && kQsaUnionRing >= 2 * kQsaUnionWindow + 2 * GT, "entry ring");
  static_assert(KT * CH % NT == 0 && KT <= 32, "whole copy steps; a tile's keys a lane each");

  // E4M3: the warps' Q^T B fragments live in shared memory (a lane reads back only its own), which keeps the
  // kernel within 128 registers at 2 blocks an SM.  binary16 (never launched: qsa_union_e4m3_loaded) keeps them in
  // registers: its 16 fragments a lane would not fit beside the copies.
  constexpr int QS = E4M3 ? kQsaUnionRows : 1;
  struct Smem {
    // Three rotating copy buffers: tile T's K in kv[(2 T) % 3], its V in kv[(2 T + 1) % 3]; T + 1's K takes T - 1's
    // V buffer (free after the top barrier), T + 1's V takes T's K buffer (free after the middle barrier).
    uint8_t kv[3][KT][HD];              // a tile's bytes: chunk c of key j at chunk c ^ (j & 7)
    uint2 q[QS][E4M3 ? QB : 1][32];     // warp w, K step s, lane: its B fragment
    int uid[kQsaUnionRing];             // entries: group (| INT_MIN: rows reading it in place)
    uint8_t umask[kQsaUnionRing];       //   and the rows reading it
    uint32_t bm[kQsaUnionWindow / 2];   // group g0 + 2 i + h: word i, bits 16 h + w (via the map), 16 h + 8 + w
    int cell[4][KT];                    // a tile's keys: cell (-1 - cell: far's), K and V scales, rows
    float2 kvs[4][KT];
    float2 cs[kQsaUnionRows][4];        // warp w, lane (g, t): its heads' score scales (log2 domain)
    // Values the loop reads rarely, kept here rather than in registers (the loop holds o's 64): row w's selection,
    // its length (~length: read in place), groups taken and next group; the pass's first position, row 0's, the
    // rows, a tail tile.
    const int* wsel[kQsaUnionRows];
    int wlen[kQsaUnionRows];
    int wcur[kQsaUnionRows];
    int next[kQsaUnionRows];
    int wsum[kQsaUnionRows];
    int base, pos0, rows, has_tail;
    uint8_t kmask[4][KT];
  };
  __shared__ __align__(16) Smem sm;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g_lane = lane >> 2, t_lane = lane & 3;
  const int kvh = blockIdx.y;
  const int G = nh / nkv;
  const int r0 = blockIdx.x * kQsaUnionRows;
  const int local_r = r0 + warp, r = first + local_r;
  const bool my_ok = local_r < n;
  {
    const int base = p->position;
    const int pos0 = base + first + r0;  // row 0's position; row w's is pos0 + w
    const int rows = min(kQsaUnionRows, n - r0);
    const int my_groups = (pos0 + warp + 1) / kQsaUnionGroup;
    const bool in_place = my_groups <= ix.keep;
    const int my_len = my_ok ? min(my_groups, ix.keep) : 0;
    const int* my_sel = selected + size_t(my_ok ? local_r : 0) * ix.keep;
    if (lane == 0) {
      sm.wsel[warp] = my_sel;
      sm.wlen[warp] = in_place ? ~my_len : my_len;
      sm.wcur[warp] = 0;
      sm.next[warp] = my_len > 0 ? (in_place ? 0 : __ldg(my_sel)) : INT_MAX;
    }
    if (tid == 0) {
      bool has_tail = false;
#pragma unroll
      for (int w = 0; w < kQsaUnionRows; ++w) has_tail |= w < rows && (pos0 + w + 1) % kQsaUnionGroup != 0;
      sm.base = base;
      sm.pos0 = pos0;
      sm.rows = rows;
      sm.has_tail = has_tail;
    }
  }
  if (tid < kQsaUnionWindow / 2) sm.bm[tid] = 0u;  // ordered before the first marks by the first window's barrier

  // The row's query heads as Q^T's B fragments: lane (g, t) holds head g, columns 16 s + 4 t .. + 3 (step s of 16).
  // E4M3: in sm.q[warp][.][lane], written and read by the lane alone (no barrier needed).
  uint32_t bq[E4M3 ? 1 : QB][2];
  float q_unscale;
  {
    const bool qok = my_ok && g_lane < G;
    const float* qp = q + (size_t(qok ? r : 0) * nh + kvh * G + (qok ? g_lane : 0)) * HD + 4 * t_lane;
    float qx[CH][4];
    float mx = 0.f;
#pragma unroll
    for (int s = 0; s < CH; ++s)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        qx[s][i] = qok ? __ldg(qp + 16 * s + i) : 0.f;
        mx = fmaxf(mx, fabsf(qx[s][i]));
      }
    mx = fmaxf(mx, __shfl_xor_sync(kAll, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(kAll, mx, 2));
    if constexpr (E4M3) {
      // m16n8k32 B: b0 rows 4 t .. + 3, b1 rows 16 + 4 t .. + 3 of a 32-column step, column g.
      // A largest |q| near the float32 floor counts as zero: 448 / mx must stay finite (0 * inf in the zeros).
      const float inv = mx > kQsaUnionFloor ? 448.f / mx : 0.f;
      q_unscale = mx * (1.f / 448.f);
#pragma unroll
      for (int s = 0; s < CH; ++s) {
        const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(qx[s][0] * inv, qx[s][1] * inv), __NV_SATFINITE,
                                                     __NV_E4M3);
        const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(qx[s][2] * inv, qx[s][3] * inv), __NV_SATFINITE,
                                                     __NV_E4M3);
        uint32_t* const qs = reinterpret_cast<uint32_t*>(&sm.q[warp][s >> 1][lane]);
        qs[s & 1] = (lo & 0xffffu) | (hi << 16);
      }
    } else {
      // m16n8k16 B: b0 rows (2 t, 2 t + 1), b1 rows (2 t + 8, 2 t + 9) stand for columns 4 t .. 4 t + 3 of the step,
      // where the K fragment (ldmatrix of the raw bytes) has them too.
      int ex = 0;
      frexpf(mx, &ex);
      const int sh = kQsaQueryTop - ex;
      q_unscale = ldexpf(1.f, -sh);
#pragma unroll
      for (int s = 0; s < CH; ++s) {
        bq[s][0] = pack_f16(ldexpf(qx[s][0], sh), ldexpf(qx[s][1], sh));
        bq[s][1] = pack_f16(ldexpf(qx[s][2], sh), ldexpf(qx[s][3], sh));
      }
    }
  }
  // Score scale of the lane's heads 2 t + j (log2 domain): softmax by exp2.  Kept in sm.cs (read a tile, not held
  // over the loop), published to the warp's lanes by the first window's barriers.
  {
    float cs[2];
#pragma unroll
    for (int j = 0; j < 2; ++j)
      cs[j] = __shfl_sync(kAll, q_unscale, 4 * (2 * t_lane + j)) * (rsqrtf(float(HD)) * 1.4426950408889634f);
    if (g_lane == 0) sm.cs[warp][t_lane] = make_float2(cs[0], cs[1]);
  }

  // ---- The union of the rows' groups: windows into the entry ring (block-wide, uniform) ----
  int made = 0;         // entries made
  bool merged = false;  // every row's groups made
  auto window = [&]() {
    __syncthreads();  // the rows' next groups written
    int g0 = INT_MAX;
#pragma unroll
    for (int w = 0; w < kQsaUnionRows; ++w) g0 = min(g0, sm.next[w]);
    if (g0 == INT_MAX) {
      merged = true;
      return;
    }
    const int g_end = g0 + kQsaUnionWindow;
    int next_id = sm.next[warp];
    if (next_id < g_end) {
      const int wl = sm.wlen[warp];
      const bool in_place = wl < 0;
      const int len = in_place ? ~wl : wl;
      const int* const sel = sm.wsel[warp];
      int cur = sm.wcur[warp];
      const int bit = (in_place ? 8 : 0) + warp;
      for (;;) {
        const int i = cur + lane;
        const int v = i < len ? (in_place ? i : __ldg(sel + i)) : INT_MAX;
        const bool in = v < g_end;  // and >= g0: ascending from next_id
        if (in) atomicOr(&sm.bm[(v - g0) >> 1], 1u << ((((v - g0) & 1) << 4) + bit));
        const unsigned took = __ballot_sync(kAll, in);
        cur += __popc(took);
        if (took != kAll) {
          next_id = __shfl_sync(kAll, v, __ffs(~took) - 1);
          break;
        }
      }
      if (lane == 0) sm.wcur[warp] = cur;  // the warp's alone
    }
    __syncthreads();  // marks done, and every thread's g0 read
    if (lane == 0) sm.next[warp] = next_id;
    uint32_t word = 0u;
    if (tid < kQsaUnionWindow / 2) {
      word = sm.bm[tid];
      sm.bm[tid] = 0u;  // the next window marks after its first barrier
    }
    const int cnt = int((word & 0xffu) != 0) + int((word & 0xff00u) != 0) + int((word & 0xff0000u) != 0) +
                    int((word >> 24) != 0);
    int incl = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(kAll, incl, o);
      if (lane >= o) incl += u;
    }
    if (lane == 31) sm.wsum[warp] = incl;
    __syncthreads();
    int at = made + incl - cnt, total = 0;
#pragma unroll
    for (int w = 0; w < kQsaUnionRows; ++w) {
      const int c = sm.wsum[w];
      if (w < warp) at += c;
      total += c;
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {  // group g0 + 2 tid through group_to_slot, in place; g0 + 2 tid + 1 likewise
      const uint32_t rows = (word >> (8 * b)) & 0xffu;
      if (rows) {
        sm.uid[at & kRingMask] = (g0 + 2 * tid + (b >> 1)) | ((b & 1) ? INT_MIN : 0);
        sm.umask[at & kRingMask] = uint8_t(rows);
        ++at;
      }
    }
    made += total;
  };
  // Entries through tile X's made (or every one): its cells can be resolved.
  auto make_through = [&](int X) {
    while (!merged && made < GT * (X + 1)) window();
  };
  // Tiles: the union's, then the tails' (once every entry is made).
  auto exists = [&](int X) {
    const int u = (made + GT - 1) / GT;
    return X < u || (merged && X == u && sm.has_tail);
  };

  // ---- A tile's keys (a lane a key): cells, scales, rows; resolved over an iteration, published by a barrier ----
  // res_begin loads the entry and its group_to_slot word; res_mid writes the cell and rows to slot X & 3 and sends
  // the K and V scales there by cp.async, in the group V(T + 1)'s copy commits (landed before tile X's top barrier).
  struct Res {
    int at = -1, pos = 0;
    uint32_t rows = 0;
  };
  auto res_begin = [&](int X, Res& R) {
    if (X * GT < made) {
      const int e = X * GT + (lane >> 2);
      if (e < made) {
        const int id = sm.uid[e & kRingMask];
        const int g = id & INT_MAX;
        R.rows = sm.umask[e & kRingMask];
        R.pos = g * kQsaUnionGroup + (lane & 3);
        if (id >= 0 && group_to_slot && R.pos < sm.base) R.at = __ldg(group_to_slot + g);
      }
    } else {
      const int pos0 = sm.pos0, rows = sm.rows;
      R.pos = (pos0 + 1) / kQsaUnionGroup * kQsaUnionGroup + lane;
#pragma unroll
      for (int w = 0; w < kQsaUnionRows; ++w) {
        const int qw = pos0 + w;
        if (w < rows && R.pos >= (qw + 1) / kQsaUnionGroup * kQsaUnionGroup && R.pos <= qw) R.rows |= 1u << w;
      }
    }
  };
  auto res_mid = [&](int X, const Res& R) {
    const int s = X & 3;
    int cell = 0;
    if (R.rows) {
      const int off = lane & 3;  // a tail key's at is -1: off unused
      cell = R.at >= 0 ? R.at + off : R.at <= -2 ? -1 - (-2 - R.at + off) : kv.slot_of(R.pos);
      const size_t c = size_t(cell >= 0 ? cell : -1 - cell) * nkv + kvh;
      const KvRef& from = cell >= 0 ? kv : far;
      qsa_union_cp_async4(&sm.kvs[s][lane].x, from.ks + c);
      qsa_union_cp_async4(&sm.kvs[s][lane].y, from.vs + c);
    } else {
      sm.kvs[s][lane] = make_float2(0.f, 0.f);
    }
    sm.cell[s][lane] = cell;
    sm.kmask[s][lane] = uint8_t(R.rows);
  };
  // Tile X's K (is_v: V) bytes into buffer `buf` (zeros for a key no row reads), then a commit group, empty when the
  // tile does not exist: every iteration commits two groups, so each wait keeps exactly one group in flight.
  auto issue = [&](int X, bool is_v, int buf) {
    if (exists(X)) {
      const int s = X & 3;
#pragma unroll
      for (int it = 0; it < KT * CH / NT; ++it) {
        const int i = tid + NT * it, j = i / CH, c = i % CH;
        const int cell = sm.cell[s][j];
        const bool ok = sm.kmask[s][j] != 0;
        const KvRef& from = cell >= 0 ? kv : far;
        const size_t at = (size_t(cell >= 0 ? cell : -1 - cell) * nkv + kvh) * HD + 16 * c;
        cp_async16(&sm.kv[buf][j][16 * (c ^ (j & 7))], static_cast<const uint8_t*>(is_v ? from.v : from.k) + at, ok);
      }
    }
    cp_async_commit();
  };

  float o[CH][4];
#pragma unroll
  for (int mt = 0; mt < CH; ++mt) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};

  make_through(1);
  __syncthreads();
  if (warp < 2 && lane < KT && exists(warp)) {
    Res R;
    res_begin(warp, R);
    res_mid(warp, R);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  issue(0, false, 0);
  issue(0, true, 1);

  // Iteration T: tile T's cells in slot T & 3, its K in buffer kb and its V in kb + 1 (mod 3), both issued an
  // iteration ago (K before V); T + 1's cells published.  The top barrier (K(T) landed) frees T - 1's V buffer for
  // K(T + 1); the middle one (V(T) landed) frees K(T)'s for V(T + 1).  T + 2 is resolved by warp T % 8 and published
  // by the next top barrier.
  int kb = 0;
  for (int T = 0; exists(T); ++T) {
    const int vb = kb == 2 ? 0 : kb + 1, nb = kb == 0 ? 2 : kb - 1;
    make_through(T + 2);
    cp_async_wait<1>();  // K(T) landed; V(T) may still be in flight
    __syncthreads();
    issue(T + 1, false, nb);
    const bool resolver = warp == (T & (kQsaUnionRows - 1)) && lane < KT && exists(T + 2);
    Res R;
    if (resolver) res_begin(T + 2, R);
    const int s = T & 3;
    // A row that reads none of the tile's keys skips it: its o, m and l would come out unchanged bit for bit
    // (alpha 1, p 0, o + 0), and the warp is its row.
    const bool mine_any = __any_sync(kAll, lane < KT && ((sm.kmask[s][lane & (KT - 1)] >> warp) & 1u));

    // S^T = K Q^T: lane (g, t) keys 16 mp + g (+ 8) x heads 2 t (+ 1).
    float sc[MP][4];
#pragma unroll
    for (int mp = 0; mp < MP; ++mp) sc[mp][0] = sc[mp][1] = sc[mp][2] = sc[mp][3] = 0.f;
    if (mine_any) {
#pragma unroll
      for (int ks = 0; ks < HD / 32; ++ks) {
        const int ch = 2 * ks + (lane >> 4);
        if constexpr (E4M3) {
          const uint2 qb = sm.q[warp][ks][lane];
          const uint32_t b[2] = {qb.x, qb.y};
#pragma unroll
          for (int mp = 0; mp < MP; ++mp) {
            const int kr = 16 * mp + (lane & 15);
            uint32_t a[4];
            ldmatrix_x4(a, &sm.kv[kb][kr][16 * (ch ^ (kr & 7))]);
            mma_e4m3(sc[mp], a, b);
          }
        } else {
          const int kr = lane & 15;
          uint32_t rk[4], x0[2], x1[2];
          ldmatrix_x4(rk, &sm.kv[kb][kr][16 * (ch ^ (kr & 7))]);
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            e4m3x4_to_f16bits(rk[2 * hf], x0);
            e4m3x4_to_f16bits(rk[2 * hf + 1], x1);
            const uint32_t a[4] = {x0[0], x1[0], x0[1], x1[1]};
            mma_f16(sc[0], a, bq[2 * ks + hf]);
          }
        }
      }
    }
    if (resolver) res_mid(T + 2, R);

    // Online softmax over the keys this warp's row reads; P times the keys' V scales, in place of the scores
    // (sc[mp][2 h + j]: key 16 mp + g + 8 h, head 2 t + j).
    float ps[2] = {0.f, 0.f};
    uint32_t bp[2] = {0u, 0u};
    if (mine_any) {
      float tm[2] = {-INFINITY, -INFINITY};
      const float2 csw = sm.cs[warp][t_lane];
#pragma unroll
      for (int mp = 0; mp < MP; ++mp)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int key = 16 * mp + g_lane + 8 * h;
          const bool mine = (sm.kmask[s][key] >> warp) & 1u;
          const float ksc = sm.kvs[s][key].x;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float x = mine ? sc[mp][2 * h + j] * (j ? csw.y : csw.x) * ksc : -INFINITY;
            sc[mp][2 * h + j] = x;
            tm[j] = fmaxf(tm[j], x);
          }
        }
      float alpha[2], pinv[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int x = 4; x < 32; x <<= 1) tm[j] = fmaxf(tm[j], __shfl_xor_sync(kAll, tm[j], x));
        const float mn = fmaxf(m[j], tm[j]);
        alpha[j] = m[j] == mn ? 1.f : qsa_union_exp2(m[j] - mn);  // m -inf, mn finite: 0
        m[j] = mn;
        float sum = 0.f, big = 0.f;
#pragma unroll
        for (int mp = 0; mp < MP; ++mp)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const float x = sc[mp][2 * h + j];
            const float e = x == -INFINITY ? 0.f : qsa_union_exp2(x - mn);
            sum += e;
            const float pv = e * sm.kvs[s][16 * mp + g_lane + 8 * h].y;
            sc[mp][2 * h + j] = pv;
            big = fmaxf(big, pv);
          }
        l[j] = fmaf(l[j], alpha[j], sum);
#pragma unroll
        for (int x = 4; x < 32; x <<= 1) big = fmaxf(big, __shfl_xor_sync(kAll, big, x));
        // A tile whose largest p * vs is below kQsaUnionFloor is dropped (beside the row's largest key, p = 1, it is
        // nothing): its inverse scale stays finite.
        if constexpr (E4M3) {
          pinv[j] = big > kQsaUnionFloor ? 448.f / big : 0.f;
          ps[j] = big * (1.f / 448.f);
        } else {
          int eb = 0;
          frexpf(big, &eb);  // big < 2^eb: big * 2^(15 - eb) < 2^15, binary16's
          pinv[j] = big > kQsaUnionFloor ? ldexpf(1.f, 15 - eb) : 0.f;
          ps[j] = ldexpf(1.f, eb - 15);
        }
      }

      // P^T as the B fragment: an 8 x 8 transpose of (key, head) pairs.
      if constexpr (E4M3) {
        // Lane (g, t): halves (keys g, g + 8) x heads 2 t, 2 t + 1 -> after movmatrix head g, bytes keys
        // (2 t, 2 t + 8, 2 t + 1, 2 t + 9): b0 for keys 0..15, b1 for 16..31.
#pragma unroll
        for (int mp = 0; mp < MP; ++mp) {
          const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(sc[mp][0] * pinv[0], sc[mp][2] * pinv[0]),
                                                       __NV_SATFINITE, __NV_E4M3);
          const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(sc[mp][1] * pinv[1], sc[mp][3] * pinv[1]),
                                                       __NV_SATFINITE, __NV_E4M3);
          bp[mp] = movmatrix_trans((lo & 0xffffu) | (hi << 16));
        }
      } else {
        bp[0] = movmatrix_trans(pack_f16(sc[0][0] * pinv[0], sc[0][1] * pinv[1]));
        bp[1] = movmatrix_trans(pack_f16(sc[0][2] * pinv[0], sc[0][3] * pinv[1]));
      }

      // o * alpha, skipped (exactly) when no head's maximum moved: o * 1 is o.
      if (__any_sync(kAll, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
        for (int mt = 0; mt < CH; ++mt)
#pragma unroll
          for (int e = 0; e < 4; ++e) o[mt][e] *= alpha[e & 1];
      }
    }

    cp_async_wait<1>();  // V(T) landed; K(T + 1) may still be in flight
    __syncthreads();     // and every warp's reads of K(T) are done
    issue(T + 1, true, kb);

    // O^T += V^T P^T: A rows g, g + 8 = columns 16 mt + 2 g, + 1; a tile's sums folded into o at the tile's scale.
    if (mine_any) {
      if constexpr (E4M3) {
#pragma unroll
        for (int mt = 0; mt < CH; ++mt) {
          // ldmatrix.trans of keys 8 i .. 8 i + 7 (lanes 8 i ..), columns 16 mt ..: word i bytes
          // (key 8 i + 2 t, cols 2 g, 2 g + 1), (key 8 i + 2 t + 1, cols 2 g, 2 g + 1).
          uint32_t rv[4];
          ldmatrix_x4_t(rv, &sm.kv[vb][lane][16 * (mt ^ (lane & 7))]);
          const uint32_t a[4] = {__byte_perm(rv[0], rv[1], 0x6240u), __byte_perm(rv[0], rv[1], 0x7351u),
                                 __byte_perm(rv[2], rv[3], 0x6240u), __byte_perm(rv[2], rv[3], 0x7351u)};
          float c[4] = {0.f, 0.f, 0.f, 0.f};
          mma_e4m3(c, a, bp);
#pragma unroll
          for (int e = 0; e < 4; ++e) o[mt][e] = fmaf(c[e], ps[e & 1], o[mt][e]);
          // ptxas would otherwise hoist up to 7 tiles' ldmatrix and sums ahead of their folds (about 56 registers)
          // and spill o for them; a warp barrier orders the warp's shared reads, so it caps that run at 4.
          if (mt % 4 == 3) __syncwarp();
        }
      } else {
#pragma unroll
        for (int mt2 = 0; mt2 < CH / 2; ++mt2) {
          const int kr = lane & 15, ch = 2 * mt2 + (lane >> 4);
          uint32_t rv[4];
          ldmatrix_x4_t(rv, &sm.kv[vb][kr][16 * (ch ^ (kr & 7))]);
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            uint32_t x[2], y[2];
            e4m3x4_to_f16bits(__byte_perm(rv[2 * hf], 0u, 0x3120u), x);
            e4m3x4_to_f16bits(__byte_perm(rv[2 * hf + 1], 0u, 0x3120u), y);
            const uint32_t a[4] = {x[0], x[1], y[0], y[1]};
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            mma_f16(c, a, bp);
            const int mt = 2 * mt2 + hf;
#pragma unroll
            for (int e = 0; e < 4; ++e) o[mt][e] = fmaf(c[e], ps[e & 1], o[mt][e]);
          }
        }
      }
    }
    kb = nb;
  }

#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) l[j] += __shfl_xor_sync(kAll, l[j], x);
  // The row, its heads and their gate, from the block's indices read again (not held over the loop).
  const int er = first + qsa_union_ctaid_x() * kQsaUnionRows + warp;
  if (er - first >= n) return;
  const int eG = nh / nkv, ekvh = qsa_union_ctaid_y();
  if constexpr (Q8) {
    // Every lane of the warp shuffles (a head past G computes and stores nothing of its own).
    const int K = nh * HD, units = K / 32;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const bool hok = 2 * t_lane + j < eG;
      const int h = ekvh * eG + (hok ? 2 * t_lane + j : 0);
      const float inv = l[j] > 0.f ? 1.f / l[j] : 0.f;
      const float* grow = gate ? gate + size_t(unsigned(er)) * unsigned(ld) + size_t(unsigned(h)) * HD : nullptr;
      int8_t* qrow = q8.q8 + size_t(unsigned(er)) * unsigned(K) + size_t(unsigned(h)) * HD;
#pragma unroll
      for (int k = 0; k < CH / 2; ++k) {  // group k of the head: tiles 2 k and 2 k + 1
        float val[2][2];
        float mx = 0.f;
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int mt = 2 * k + u, d = 16 * mt + 2 * g_lane + half;
            float v = o[mt][2 * half + j] * inv;
            if (grow) {
              float rg;
              asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rg) : "f"(1.f + qsa_union_exp2(-grow[d] * 1.4426950408889634f)));
              v *= rg;
            }
            val[u][half] = v;
            mx = fmaxf(mx, fabsf(v));
          }
#pragma unroll
        for (int x = 4; x < 32; x <<= 1) mx = fmaxf(mx, __shfl_xor_sync(kAll, mx, x));
        if (hok) {
          const float dg = mx / 127.f;
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int c = 16 * (2 * k + u) + 2 * g_lane;
            const uint32_t b0 = uint8_t(int8_t(q8_of(val[u][0], dg))), b1 = uint8_t(int8_t(q8_of(val[u][1], dg)));
            *reinterpret_cast<uint16_t*>(qrow + c) = uint16_t(b0 | (b1 << 8));
          }
          if (g_lane == 0) q8.q8_d[size_t(unsigned(er)) * unsigned(units) + unsigned(h) * (HD / 32) + k] = dg;
        }
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      if (2 * t_lane + j >= eG) continue;
      const int h = ekvh * eG + 2 * t_lane + j;
      const float inv = l[j] > 0.f ? 1.f / l[j] : 0.f;
      // Unsigned widening (every value here is >= 0): a signed one would reuse the prologue's sign words.
      float* orow = out + (size_t(unsigned(er)) * unsigned(nh) + unsigned(h)) * HD;
      const float* grow = gate ? gate + size_t(unsigned(er)) * unsigned(ld) + size_t(unsigned(h)) * HD : nullptr;
#pragma unroll
      for (int mt = 0; mt < CH; ++mt)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int d = 16 * mt + 2 * g_lane + half;
          float val = o[mt][2 * half + j] * inv;
          if (grow) {
            float rg;
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rg) : "f"(1.f + qsa_union_exp2(-grow[d] * 1.4426950408889634f)));
            val *= rg;
          }
          orow[d] = val;
        }
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  }
#endif
}

// Decode / narrow GQA Split-K selected attention on the tensor cores (KernelOptions::rows_mma; G <= 8, HD 128 or 256):
// k_qsa_attend_prefill_tc_cols's column split (W = HD / 64 warps, warp w owning columns [64 w, 64 w + 64) of Q, K, V
// and O; a tile's scores the warps' partial dot products added in shared memory in the fixed order (w0 + w1) +
// (w2 + w3); 16-key tiles through cp.async ping-pong shared memory; each tile's 16 cells resolved once, two tiles
// ahead, into a 3-slot ring) over one key split of a row: grid (n, nkv, splits), split s taking the row's tiles
// [s * per, s * per + per), per = ceil(tiles / splits), so a row's tiles and their order depend on the row's own key
// count and the layer's splits (qsa_decode_splits: its keep alone), never on the rows beside it (a row's bits are the
// same at every row count, and a tree's row the bits of decoding its path: q_pos and the cells by tree_depth and
// tree_slot, as k_qsa_attend_decode_gqa).
// q and p go into the tensor cores as NP binary16 parts (split_parts, attention_rows_mma's), three by default
// (33 bits, more than float32's 24).  K and V are binary16 (FP8: their e4m3 bytes made binary16 exactly), so
// every product is exact and the sums float32.  The query vectors are scaled by 2^sh (their largest |value| below 2^14) and p by 2^14
// (FP8: p times its key's value scale times 2^(14 - E), E the exponent of the largest value scale of the split's keys
// so far, the output rescaled exactly when E grows), so the low parts stay normal.
// Splits > 1: each split writes k_qsa_attend_combine's partial (its maximum, its sum of p, its output unnormalized,
// the scale undone exactly); an empty split -inf, 0.  One split: the gated output.
// The split decoder carries the cell ring and both score buffers even for one part. Give every part count the
// same register budget so the one-part kernel can also keep its per-lane scales in registers.
template <int HD, kv_storage::KvFormat F, int NP>
__global__ void __launch_bounds__(HD / 2, 4) k_qsa_attend_decode_tc_cols(
    SparseIndex ix, const int* __restrict__ selected, const float* __restrict__ q, KvRef kv,
    const int* __restrict__ group_to_slot, KvRef far, int nh, int nkv, const float* __restrict__ gate, int ld,
    float* __restrict__ out, float* __restrict__ part, int first, const DevParams* p, const TreeRows* tree,
    QsaExactWindow ew) {
  static_assert(HD == 128 || HD == 256, "column-split decode: HD 128 or 256");
  static_assert(NP >= 1 && NP <= 3, "q and p in 1 to 3 binary16 parts");
  using kv_storage::KvFormat;
  constexpr bool FP8 = F == KvFormat::fp8;
  constexpr bool NV = F == KvFormat::nvfp4;
  constexpr bool SCALED = F != KvFormat::binary16;
  pdl_trigger();
  constexpr int KT = 16;
  constexpr int CW = 64;
  constexpr int W = HD / CW;
  constexpr int KSW = CW / 16;
  constexpr int LDW = CW + 8;
  constexpr int kSlotRing = 3;

  // Shared memory as k_qsa_attend_prefill_tc_cols's.
  constexpr size_t kTile = size_t(KT) * LDW * sizeof(kv16);
  constexpr size_t kRaw = NV ? (size_t(KT) * (CW / 2)) : (size_t(KT) * CW);
  constexpr size_t kRbs = NV ? (size_t(KT) * sizeof(uint32_t)) : 0;
  constexpr size_t kWarpBytes = SCALED ? (kTile + 2 * kRaw + 2 * kRbs + 2 * KT * sizeof(float)) : 2 * kTile;
  constexpr size_t kSpAt = W * kWarpBytes;
  constexpr size_t kSlotAt = kSpAt + size_t(2) * W * 32 * sizeof(float4);
  constexpr size_t kQmxAt = kSlotAt + size_t(kSlotRing) * KT * sizeof(int);
  constexpr size_t kBytes = kQmxAt + size_t(W) * 8 * sizeof(float);
  static_assert(kWarpBytes % 16 == 0 && kSpAt % 16 == 0, "16-byte aligned shared memory");
  __shared__ __align__(16) unsigned char sm[kBytes];

  const int G = nh / nkv;
  const int local_r = blockIdx.x, r = first + local_r, kvh = blockIdx.y;
  const int split = blockIdx.z, splits = gridDim.z;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g_lane = lane >> 2, t_lane = lane & 3;
  const int col0 = warp * CW;
  pdl_wait();

  const int base = p->position;
  const int q_pos = base + tree_depth(tree, r);
  const int visible = q_pos + 1;
  const int groups = visible / ix.group;
  const int complete = min(groups, ix.keep) * ix.group;
  const int count = complete + visible % ix.group;
  const int n_tiles = (count + KT - 1) / KT;
  const int per = (n_tiles + splits - 1) / splits;
  const int t_lo = min(n_tiles, split * per);
  const int t_hi = min(n_tiles, t_lo + per);

  if (t_lo >= t_hi) {
    if (splits > 1) {
      for (int idx = threadIdx.x; idx < G * (HD + 2); idx += blockDim.x) {
        const int h = kvh * G + idx / (HD + 2), e = idx % (HD + 2);
        part[((size_t(local_r) * nh + h) * splits + split) * (HD + 2) + e] = e == 0 ? -INFINITY : 0.f;
      }
    }
    return;
  }

  unsigned char* my_sm = sm + size_t(warp) * kWarpBytes;
  kv16(*Kt)[LDW] = reinterpret_cast<kv16(*)[LDW]>(my_sm);
  kv16(*Vt)[LDW] = reinterpret_cast<kv16(*)[LDW]>(my_sm + (SCALED ? 0 : kTile));
  [[maybe_unused]] uint8_t(*Rb_fp8)[KT][CW] = reinterpret_cast<uint8_t(*)[KT][CW]>(my_sm + kTile);
  [[maybe_unused]] uint8_t(*Rb_nv)[KT][CW / 2] = reinterpret_cast<uint8_t(*)[KT][CW / 2]>(my_sm + kTile);
  [[maybe_unused]] uint32_t(*Rbs)[KT] = reinterpret_cast<uint32_t(*)[KT]>(my_sm + kTile + 2 * kRaw);
  float(*Sc)[KT] = reinterpret_cast<float(*)[KT]>(my_sm + kTile + 2 * kRaw + 2 * kRbs);
  float4(*s_sp)[W][32] = reinterpret_cast<float4(*)[W][32]>(sm + kSpAt);
  int(*s_slot)[KT] = reinterpret_cast<int(*)[KT]>(sm + kSlotAt);
  float(*s_qmx)[8] = reinterpret_cast<float(*)[8]>(sm + kQmxAt);

  const int nt = t_hi - t_lo;                        // this split's tiles
  const int k_lo = t_lo * KT;                        // its first key
  const int k_end = min(count, t_hi * KT);           // one past its last
  const int store_lo = ew.host_store ? ew.sink : 0;
  const int store_hi = ew.host_store ? (q_pos - ew.window) : base;
  const uint32_t store_len = group_to_slot && store_hi > store_lo ? uint32_t(store_hi - store_lo) : 0u;

  // Key k's cell (0 past the split: its loads zero-fill).
  auto resolve = [&](int k) {
    return k < k_end ? resolve_qsa_cell<false>(ix, selected, group_to_slot, kv, local_r, r, base, store_lo, store_len,
                                               groups, complete, k, tree)
                     : 0;
  };

  // This warp's columns of the <= 8 query heads as NP-part MMA B fragments, scaled by 2^sh so max|q| < 2^14 (the max
  // over all HD columns: each warp's, then the block's).
  uint32_t bq[NP][KSW][2];
  int sh = 0;
  {
    const bool qok = g_lane < G;
    float qx[KSW][4];
    float mx = 0.f;
    const float* qp = q + (size_t(r) * nh + kvh * G + (qok ? g_lane : 0)) * HD + col0;
#pragma unroll
    for (int ks = 0; ks < KSW; ++ks) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int d = 16 * ks + 2 * t_lane + (e & 1) + 8 * (e >> 1);
        qx[ks][e] = qok ? qp[d] : 0.f;
        mx = fmaxf(mx, fabsf(qx[ks][e]));
      }
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    if (t_lane == 0) s_qmx[warp][g_lane] = mx;
    // The split's first two tiles' cells (warp 0: lanes 0..15 its tile 0, 16..31 its tile 1).
    if (warp == 0) s_slot[lane >> 4][lane & 15] = resolve(k_lo + lane);
    __syncthreads();
#pragma unroll
    for (int w = 0; w < W; ++w) mx = fmaxf(mx, s_qmx[w][g_lane]);
    int ex = 0;
    frexpf(mx, &ex);
    sh = kQsaQueryTop - ex;
#pragma unroll
    for (int ks = 0; ks < KSW; ++ks) {
      __half hq[4][NP];
#pragma unroll
      for (int e = 0; e < 4; ++e) split_parts<NP>(ldexpf(qx[ks][e], sh), hq[e]);
#pragma unroll
      for (int i = 0; i < NP; ++i) {
        bq[i][ks][0] = pack_halves(hq[0][i], hq[1][i]);
        bq[i][ks][1] = pack_halves(hq[2][i], hq[3][i]);
      }
    }
  }
  const float scale = rsqrtf(float(HD));
  float cs[2];
  bool cok[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    cok[j] = 2 * t_lane + j < G;
    cs[j] = ldexpf(scale, -__shfl_sync(0xffffffffu, sh, 4 * (2 * t_lane + j)));
  }

  // This warp's columns of the split's tile i's K (buffer 0) or V (buffer 1); cells from the ring.
  auto issue_load = [&](int i, bool is_v) {
    const int* slots = s_slot[i % kSlotRing];
    const int key0 = k_lo + i * KT;
    const int buf = is_v ? 1 : 0;
    if constexpr (FP8) {
      constexpr int kChunks = CW / 16;
#pragma unroll
      for (int it = 0; it < KT * kChunks / 32; ++it) {
        const int x = lane + 32 * it, j = x / kChunks, c = (x % kChunks) * 16;
        const bool ok = key0 + j < k_end;
        const int s = slots[j];
        const uint8_t* src = static_cast<const uint8_t*>(is_v ? (s >= 0 ? kv.v : far.v) : (s >= 0 ? kv.k : far.k));
        cp_async16(&Rb_fp8[buf][j][c], src + (size_t(s >= 0 ? s : -1 - s) * nkv + kvh) * HD + col0 + c, ok);
      }
      if (lane < KT) {
        const bool ok = key0 + lane < k_end;
        const int s = slots[lane];
        const float* scales = s >= 0 ? (is_v ? kv.vs : kv.ks) : (is_v ? far.vs : far.ks);
        cp_async4(&Sc[buf][lane], scales + size_t(s >= 0 ? s : -1 - s) * nkv + kvh, ok);
      }
    } else if constexpr (NV) {
      const size_t pr = size_t(KvRef::nvfp4_row(nkv, HD));
      const size_t code_bytes = size_t(nkv) * size_t(HD / 2);
      {
        const int j = lane >> 1, c = (lane & 1) * 16;
        const bool ok = key0 + j < k_end;
        const int s = slots[j];
        const uint8_t* src = static_cast<const uint8_t*>(is_v ? (s >= 0 ? kv.v : far.v) : (s >= 0 ? kv.k : far.k));
        const uint8_t* rowp = src + size_t(s >= 0 ? s : -1 - s) * pr;
        cp_async16(&Rb_nv[buf][j][c], rowp + size_t(kvh) * (HD / 2) + size_t(col0 / 2) + c, ok);
      }
      if (lane < KT) {
        const bool ok = key0 + lane < k_end;
        const int s = slots[lane];
        const size_t row_idx = size_t(s >= 0 ? s : -1 - s);
        const uint8_t* src = static_cast<const uint8_t*>(is_v ? (s >= 0 ? kv.v : far.v) : (s >= 0 ? kv.k : far.k));
        const uint8_t* rowp = src + row_idx * pr;
        cp_async4(&Rbs[buf][lane], rowp + code_bytes + size_t(kvh) * (HD / 16) + size_t(warp) * 4, ok);
        const float* scales = s >= 0 ? (is_v ? kv.vs : kv.ks) : (is_v ? far.vs : far.ks);
        cp_async4(&Sc[buf][lane], scales + row_idx * nkv + kvh, ok);
      }
    } else {
      kv16(*dst)[LDW] = is_v ? Vt : Kt;
      constexpr int kChunks = CW / 8;
#pragma unroll
      for (int it = 0; it < KT * kChunks / 32; ++it) {
        const int x = lane + 32 * it, j = x / kChunks, c = (x % kChunks) * 8;
        const bool ok = key0 + j < k_end;
        const int s = slots[j];
        const kv16* src = static_cast<const kv16*>(is_v ? (s >= 0 ? kv.v : far.v) : (s >= 0 ? kv.k : far.k));
        cp_async16(&dst[j][c], src + (size_t(s >= 0 ? s : -1 - s) * nkv + kvh) * HD + col0 + c, ok);
      }
    }
    cp_async_commit();
  };

  // FP8 / NVFP4: raw buffer `buf` into the warp's kv16 tile (exact in binary16).
  auto convert_scaled = [&](int buf) {
    if constexpr (FP8) {
      constexpr int kChunks = CW / 8;
#pragma unroll
      for (int it = 0; it < KT * kChunks / 32; ++it) {
        const int x = lane + 32 * it, j = x / kChunks, c = (x % kChunks) * 8;
        const uint2 w = *reinterpret_cast<const uint2*>(&Rb_fp8[buf][j][c]);
        uint32_t hw[4];
        e4m3x4_to_f16bits(w.x, hw);
        e4m3x4_to_f16bits(w.y, hw + 2);
        *reinterpret_cast<uint4*>(&Kt[j][c]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
      }
      __syncwarp();
    } else if constexpr (NV) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int x = lane + 32 * it, j = x >> 2, b = x & 3, c = b * 16;
        const uint2 cw = *reinterpret_cast<const uint2*>(&Rb_nv[buf][j][b * 8]);
        const __half2 sv = e4m3_to_f16x2(uint8_t((Rbs[buf][j] >> (8 * b)) & 0xFFu));
        uint32_t h0[4], h1[4];
        e2m1x8_to_f16x8(cw.x, h0);
        e2m1x8_to_f16x8(cw.y, h1);
        *reinterpret_cast<uint4*>(&Kt[j][c]) =
            make_uint4(hmul2_bits(h0[0], sv), hmul2_bits(h0[1], sv), hmul2_bits(h0[2], sv), hmul2_bits(h0[3], sv));
        *reinterpret_cast<uint4*>(&Kt[j][c + 8]) =
            make_uint4(hmul2_bits(h1[0], sv), hmul2_bits(h1[1], sv), hmul2_bits(h1[2], sv), hmul2_bits(h1[3], sv));
      }
      __syncwarp();
    }
  };

  float o[KSW][4];
#pragma unroll
  for (int mt = 0; mt < KSW; ++mt) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  int ve = INT_MIN;

  issue_load(0, false);
  for (int i = 0; i < nt; ++i) {
    const int key0 = k_lo + i * KT;
    const int sp_buf = i & 1;
    // Cells of tile i + 2, resolved by one warp (in turn) and published by this tile's barrier.  Its ring slot last
    // held tile i - 1's, which every warp read before the previous tile's barrier.
    const bool resolver = warp == i % W && lane < KT && i + 2 < nt;
    const int ahead = resolver ? resolve(key0 + 2 * KT + lane) : 0;

    issue_load(i, true);  // V of this tile, while K arrives
    cp_async_wait<1>();
    __syncwarp();
    convert_scaled(0);

    // This warp's 64 columns of S^T = K @ Q^T, a chain a part, the parts added from the smallest.
    float sp[4];
    {
      float spp[NP][4];
#pragma unroll
      for (int x = 0; x < NP; ++x) spp[x][0] = spp[x][1] = spp[x][2] = spp[x][3] = 0.f;
#pragma unroll
      for (int ks = 0; ks < KSW; ++ks) {
        uint32_t a[4];
        ldmatrix_x4(a, &Kt[lane & 15][16 * ks + (lane >> 4) * 8]);
#pragma unroll
        for (int x = 0; x < NP; ++x) mma_f16(spp[x], a, bq[x][ks]);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float s = spp[NP - 1][e];
#pragma unroll
        for (int x = NP - 2; x >= 0; --x) s = __fadd_rn(spp[x][e], s);
        sp[e] = s;
      }
    }
    float ksc[2] = {1.f, 1.f};
    if constexpr (SCALED) {
      ksc[0] = Sc[0][g_lane];
      ksc[1] = Sc[0][g_lane + 8];
    }
    __syncwarp();  // the warp's reads of K (and its scales) done: the next tile's K may land
    if (i + 1 < nt) issue_load(i + 1, false);

    s_sp[sp_buf][warp][lane] = make_float4(sp[0], sp[1], sp[2], sp[3]);
    if (resolver) s_slot[(i + 2) % kSlotRing][lane] = ahead;
    __syncthreads();
    {
      float4 t[W];
#pragma unroll
      for (int w = 0; w < W; ++w) t[w] = s_sp[sp_buf][w][lane];
      qsa_reduce_scores(t, sp);
    }

    QsaProbabilities<SCALED> probs;
    probs.update(sp, g_lane, key0, k_end, cok, cs, ksc, m, l);

    // V of this tile (the next tile's K may still be in flight).
    if (i + 1 < nt) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncwarp();
    convert_scaled(1);

    probs.rescale(g_lane, SCALED ? Sc[1] : nullptr, ve, o);

    // P^T in NP parts as B operands, and this warp's columns of O^T += V^T @ P^T (part 0 first).
    uint32_t bp[NP][2];
    {
      __half hp[4][NP];
#pragma unroll
      for (int e = 0; e < 4; ++e) split_parts<NP>(probs.pv[e], hp[e]);
#pragma unroll
      for (int x = 0; x < NP; ++x) {
        bp[x][0] = movmatrix_trans(pack_halves(hp[0][x], hp[1][x]));
        bp[x][1] = movmatrix_trans(pack_halves(hp[2][x], hp[3][x]));
      }
    }
#pragma unroll
    for (int mt = 0; mt < KSW; ++mt) {
      uint32_t a[4];
      ldmatrix_x4_t(a, &Vt[(lane & 7) + ((lane >> 4) << 3)][16 * mt + ((lane >> 3) & 1) * 8]);
#pragma unroll
      for (int x = 0; x < NP; ++x) mma_f16(o[mt], a, bp[x]);
    }
    __syncwarp();  // the warp's reads of V done: the next tile's V (scaled: K's conversion) may land
  }

  // Reduce l[j] across the 8 key-lanes of each column.
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) l[j] = __fadd_rn(l[j], __shfl_xor_sync(0xffffffffu, l[j], x));

  // The output's scale back: 2^-14, or 2^(E - 14) with scaled (FP8/NVFP4) caches (exact).
  const float unscale = SCALED ? (ve != INT_MIN ? ldexpf(1.f, ve - kQsaQueryTop) : 0.f) : (1.f / kQsaPScale);
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    if (!cok[j]) continue;
    const int h = kvh * G + 2 * t_lane + j;
    if (splits > 1) {
      const bool live = l[j] > 0.f;
      float* pr = part + ((size_t(local_r) * nh + h) * splits + split) * (HD + 2);
      if (warp == 0 && g_lane == 0) {
        pr[0] = live ? m[j] : -INFINITY;
        pr[1] = live ? l[j] : 0.f;
      }
#pragma unroll
      for (int mt = 0; mt < KSW; ++mt)
#pragma unroll
        for (int half = 0; half < 2; ++half)
          pr[2 + col0 + 16 * mt + g_lane + 8 * half] = live ? __fmul_rn(o[mt][2 * half + j], unscale) : 0.f;
    } else {
      const float inv = l[j] > 0.f ? (unscale / l[j]) : 0.f;
#pragma unroll
      for (int mt = 0; mt < KSW; ++mt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int d = col0 + 16 * mt + g_lane + 8 * half;
          float val = o[mt][2 * half + j] * inv;
          if (gate) val *= 1.f / (1.f + expf(-gate[size_t(r) * ld + h * HD + d]));
          out[(size_t(r) * nh + h) * HD + d] = val;
        }
      }
    }
  }
}

// The indexers and attention shapes a release build's kernels take (FLYX_TUNE_CANDIDATES off): those of the models with
// a sparse attention layer (Qwen4Exp's and NemoChonk's).  Keys of 65 to 128 dims, four a lane, in FP8 (QSA) or binary16
// (DSA); a prompt pass's QSA scores on the tensor cores with 4 heads of 128 dims; attention heads of 256 dims.
// A model of another shape, or a key precision by option, is refused at load (index_fits, qsa_attention_fits).
constexpr bool kEveryIndex = FLYX_TUNE_CANDIDATES != 0;
constexpr bool index_prec_compiled(int prec, bool dsa) { return kEveryIndex || prec == (dsa ? kIndexFp16 : kIndexFp8); }

// run(E): the dims of a key a lane holds, those of its instance.
template <class Run>
void with_index_lane(int dim, Run run) {
  if constexpr (kEveryIndex) {
    if (dim <= 32) return run(std::integral_constant<int, 1>{});
    if (dim <= 64) return run(std::integral_constant<int, 2>{});
    if (dim > 128) return run(std::integral_constant<int, 8>{});
  }
  run(std::integral_constant<int, 4>{});
}

// run(HD): an attention head's dims, those of its instance.
template <class Run>
void with_qsa_head_dim(int hd, Run run) {
  if constexpr (kEveryIndex) {
    if (hd == 32) return run(std::integral_constant<int, 32>{});
    if (hd == 64) return run(std::integral_constant<int, 64>{});
    if (hd == 128) return run(std::integral_constant<int, 128>{});
  }
  run(std::integral_constant<int, 256>{});
}

template <int D, int H, int PREC>
void launch_score_tc_parts(SparseIndex ix, const float* proj, IndexCache cache, int first, int n, float* scores,
                           int stride, const DevParams* p, cudaStream_t st) {
  // 8 warps a block where one binary16 part of the queries and keys leaves registers for 2 blocks an SM (D <= 128):
  // a K tile converted once for twice the rows, 16 warps an SM to keep the tensor cores busy; else 4.
  constexpr int kWarps = (PREC != kIndexFp32 && D <= 128) ? 8 : 4;
  using S = ScoreTcShape<D, H, PREC, kWarps>;
  static ResidentCache resident;
  const int gy = ceil_div(n, S::kBmRows);
  // About two waves of resident blocks over the grid, each row block's tiles split into gx contiguous runs (the
  // kernel splits ceil(seen / BN), at most ceil(stride / BN) tiles): every block stages its queries once for a run of
  // tiles, and gy blocks read each tile.
  const int two_waves = 2 * resident.get(k_score_groups_tc<D, H, PREC, kWarps>, S::kThreads, S::kSmem);
  const int gx = std::clamp(ceil_div(two_waves, gy), 1, std::max(1, ceil_div(stride, S::kBn)));
  k_score_groups_tc<D, H, PREC, kWarps><<<dim3(gx, gy), S::kThreads, S::kSmem, st>>>(ix, proj, cache, first, n, scores,
                                                                                      stride, p);
}

template <int D, int H>
void launch_score_tc_prec(SparseIndex ix, const float* proj, IndexCache cache, int first, int n, float* scores,
                          int stride, const DevParams* p, cudaStream_t st) {
  if constexpr (kEveryIndex) {
    if (cache.prec == kIndexFp32)
      return launch_score_tc_parts<D, H, kIndexFp32>(ix, proj, cache, first, n, scores, stride, p, st);
    if (cache.prec == kIndexFp16)
      return launch_score_tc_parts<D, H, kIndexFp16>(ix, proj, cache, first, n, scores, stride, p, st);
  }
  launch_score_tc_parts<D, H, kIndexFp8>(ix, proj, cache, first, n, scores, stride, p, st);
}

// Whether the tensor cores score this indexer's prompt passes.
bool score_tc_takes(const SparseIndex& ix) {
  if (!kEveryIndex) return ix.dim == 128 && ix.heads == 4;
  return (ix.dim == 32 || ix.dim == 64 || ix.dim == 128 || ix.dim == 256) &&
         (ix.heads == 1 || ix.heads == 2 || ix.heads == 4 || ix.heads == 8);
}

template <int D>
void launch_score_tc_heads(SparseIndex ix, const float* proj, IndexCache cache, int first, int n, float* scores,
                           int stride, const DevParams* p, cudaStream_t st) {
  if constexpr (kEveryIndex) {
    if (ix.heads == 1) return launch_score_tc_prec<D, 1>(ix, proj, cache, first, n, scores, stride, p, st);
    if (ix.heads == 2) return launch_score_tc_prec<D, 2>(ix, proj, cache, first, n, scores, stride, p, st);
    if (ix.heads == 8) return launch_score_tc_prec<D, 8>(ix, proj, cache, first, n, scores, stride, p, st);
  }
  launch_score_tc_prec<D, 4>(ix, proj, cache, first, n, scores, stride, p, st);
}

constexpr size_t kVecSharedCap = 48 << 10;
constexpr size_t kOct8SharedCap = 96 << 10;  // G = 8: a block an SM, so its rows' queries may take its shared memory

// A chain's rows (no tree) at 128 dims and 1, 2, 4 or 8 heads on k_score_groups_oct (k_score_groups_vec's bits; proj
// on 16 bytes): launches of as many rows as the block's copy of their queries (DSA: and head weights) takes, every
// block resident.
template <int PREC, int H, bool DSA = false, int G = 4>
void launch_score_oct(SparseIndex ix, const float* proj, IndexCache cache, int first, int n, float* scores, int stride,
                      const DevParams* p, cudaStream_t st, const Launch* L) {
  static ResidentCache resident;
  constexpr size_t kCap = G == 8 ? kOct8SharedCap : kVecSharedCap;
  if constexpr (kCap > (48 << 10)) {
    static const bool smem_set = set_dynamic_smem(k_score_groups_oct<PREC, H, DSA, G>, kCap);
    if (!smem_set) throw std::runtime_error("k_score_groups_oct: its shared memory");
  }
  const size_t row_bytes = size_t(H) * (128 + (DSA ? 1 : 0)) * sizeof(float);
  const int max_sub = std::max(1, int(kCap / row_bytes));
  for (int off = 0; off < n; off += max_sub) {
    const int sub = std::min(max_sub, n - off);
    const size_t shared = size_t(sub) * row_bytes;
    const int blocks = std::max(1, std::min(ceil_div(stride, oct_block_groups(G)),
                                            resident.get(k_score_groups_oct<PREC, H, DSA, G>, kOctWarps * 32, shared)));
    if (L)
      launch_dependent_smem(k_score_groups_oct<PREC, H, DSA, G>, dim3(blocks), dim3(kOctWarps * 32), shared,
                            qsa_launch(*L, st), ix, proj, cache, first + off, sub, scores + size_t(off) * stride,
                            stride, p);
    else
      k_score_groups_oct<PREC, H, DSA, G><<<blocks, kOctWarps * 32, shared, st>>>(
          ix, proj, cache, first + off, sub, scores + size_t(off) * stride, stride, p);
  }
}

template <int E, int PREC, bool DSA = false>
void launch_score_vec(SparseIndex ix, const float* proj, IndexCache cache, int first, int n, float* scores, int stride,
                      const DevParams* p, const TreeRows* tree, cudaStream_t st, const Launch* L) {
  if constexpr (E == 4 && !DSA) {
    if (!tree && ix.dim == 128 && reinterpret_cast<uintptr_t>(proj) % 16 == 0) {  // its queries copied as float4
      if (ix.heads == 4) return launch_score_oct<PREC, 4>(ix, proj, cache, first, n, scores, stride, p, st, L);
      if constexpr (kEveryIndex) {
        if (ix.heads == 1) return launch_score_oct<PREC, 1>(ix, proj, cache, first, n, scores, stride, p, st, L);
        if (ix.heads == 2) return launch_score_oct<PREC, 2>(ix, proj, cache, first, n, scores, stride, p, st, L);
        if (ix.heads == 8) return launch_score_oct<PREC, 8>(ix, proj, cache, first, n, scores, stride, p, st, L);
      }
    }
  }
  static ResidentCache resident;
  // A row's queries, and with DSA its head weights.
  const size_t row_bytes = (size_t(ix.heads) * ix.dim + (DSA ? ix.heads : 0)) * sizeof(float);
  // A tree's groups past those materialized need a warp's key exchange (compute_group_key_warp); a chain's none.
  const size_t wb_bytes = tree ? size_t(kScoreWarps) * ix.dim * sizeof(float) : 0;
  const int max_sub = std::max(1, int((kVecSharedCap - wb_bytes) / row_bytes));
  const double* rope = rope_table(ix.theta, ix.rot, ix.rope.yarn);  // a tree's keys past those materialized
  for (int off = 0; off < n; off += max_sub) {
    const int sub = std::min(max_sub, n - off);
    const size_t shared = size_t(sub) * row_bytes + wb_bytes;
    // Every block resident (each copies the rows' queries once), at most one a run of kScoreBlockGroups groups.
    const int blocks = std::max(1, std::min(ceil_div(stride, kScoreBlockGroups),
                                            resident.get(k_score_groups_vec<E, PREC, DSA>, kScoreWarps * 32, shared)));
    if (L)
      launch_dependent_smem(k_score_groups_vec<E, PREC, DSA>, dim3(blocks), dim3(kScoreWarps * 32), shared,
                            qsa_launch(*L, st), ix, proj, cache, first + off, sub, scores + size_t(off) * stride,
                            stride, p, tree, rope);
    else
      k_score_groups_vec<E, PREC, DSA><<<blocks, kScoreWarps * 32, shared, st>>>(
          ix, proj, cache, first + off, sub, scores + size_t(off) * stride, stride, p, tree, rope);
  }
}

template <int E, bool DSA = false>
void launch_score_vec_prec(SparseIndex ix, const float* proj, IndexCache cache, int first, int n, float* scores,
                           int stride, const DevParams* p, const TreeRows* tree, cudaStream_t st, const Launch* L) {
  if constexpr (index_prec_compiled(kIndexFp32, DSA)) {
    if (cache.prec == kIndexFp32)
      return launch_score_vec<E, kIndexFp32, DSA>(ix, proj, cache, first, n, scores, stride, p, tree, st, L);
  }
  if constexpr (index_prec_compiled(kIndexFp16, DSA)) {
    if (cache.prec == kIndexFp16)
      return launch_score_vec<E, kIndexFp16, DSA>(ix, proj, cache, first, n, scores, stride, p, tree, st, L);
  }
  if constexpr (index_prec_compiled(kIndexFp8, DSA)) {
    if (cache.prec == kIndexFp8)
      return launch_score_vec<E, kIndexFp8, DSA>(ix, proj, cache, first, n, scores, stride, p, tree, st, L);
  }
  throw std::logic_error("flyx-cuda: an indexer's keys in a precision this build has no kernels for");
}

template <int HD, kv_storage::KvFormat F>
void launch_decode_gqa_gh(SparseIndex ix, const int* selected, const float* q, KvRef kv, const int* group_to_slot,
                          const KvRef& far, int nh, int nkv, const float* gate, int ld, float* out, float* part,
                          int first, int n, int splits, const DevParams* p, const TreeRows* tree, QsaExactWindow ew,
                          bool round_fb, cudaStream_t st, const Launch* L) {
  const int G = nh / nkv;
  if (round_fb) {
    if constexpr (F == kv_storage::KvFormat::nvfp4) {
      throw std::logic_error("flyx-cuda: QSA NVFP4 K/V requires qsa_host_store=exact");
    } else {
      if (L) {
        launch_dependent(k_qsa_attend_decode_gqa<HD, 1, F, true>, dim3(n, nh, splits), dim3(kQsaDecWarps * 32), *L, ix,
                         selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, part, first, p, tree, ew);
      } else {
        k_qsa_attend_decode_gqa<HD, 1, F, true><<<dim3(n, nh, splits), kQsaDecWarps * 32, 0, st>>>(
            ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, part, first, p, tree, ew);
      }
      return;
    }
  }
  auto run = [&](auto gh_tag) {
    constexpr int GH = decltype(gh_tag)::value;
    const int head_groups = (G + GH - 1) / GH;
    if (L) {
      launch_dependent(k_qsa_attend_decode_gqa<HD, GH, F, false>, dim3(n, nkv * head_groups, splits),
                       dim3(kQsaDecWarps * 32), *L, ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out,
                       part, first, p, tree, ew);
    } else {
      k_qsa_attend_decode_gqa<HD, GH, F, false><<<dim3(n, nkv * head_groups, splits), kQsaDecWarps * 32, 0, st>>>(
          ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, part, first, p, tree, ew);
    }
  };
  // Fewer than 8 query heads a KV head: a kernel of their own count, or (in a release build, whose models have 8 or
  // more) the one of 8, which skips the heads there are not.  The same bits.
  if constexpr (kEveryIndex) {
    if (G <= 1) return run(std::integral_constant<int, 1>{});
    if (G <= 2) return run(std::integral_constant<int, 2>{});
    if (G <= 4) return run(std::integral_constant<int, 4>{});
    if (G <= 6) return run(std::integral_constant<int, 6>{});
  }
  if (G > 8 && G <= 12) return run(std::integral_constant<int, 12>{});
  run(std::integral_constant<int, 8>{});
}

// The rows [first, first + n) of x ([rows][K] float32) in 8 bits where o puts them, as k_stage_q8 stages a prefill
// pass's rows (act_group 32, no act_fp4): a warp a group of 32 (put_q8).
__global__ void __launch_bounds__(256) k_qsa_stage_q8_rows(const float* x, int K, Out o, int first) {
  pdl_trigger();
  const int r = first + int(blockIdx.x), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int g = warp; g < K / 32; g += 8) put_q8(o, r, g, x[size_t(r) * K + 32 * g + lane]);
}

// Whether the BlockUnion kernel's loaded code takes the e4m3 tensor cores (code for sm_90 or later: sm_89's e4m3 sums
// are not float32's, KernelOptions::fp8_mma).  Queried once (single-GPU backend).
bool qsa_union_e4m3_loaded() {
  static const bool loaded = [] {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, k_qsa_attend_prefill_union<256, true>) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    return fa.ptxVersion >= 90;
  }();
  return loaded;
}

// The BlockUnion kernel's form for option qsa_union (kQsaUnion*): kQsaUnionOff, F16 or E4m3.  auto and e4m3: e4m3
// where its code is loaded, else none (the per-row kernels: on an RTX 5070 Ti the binary16 form took as long as them
// on a Qwen4-35B-A3B 8K prefill, 604 vs 602 ms, and longer on 32K, 2103 vs 1949; e4m3 567 and 1846).  f16: binary16
// everywhere, for measurement on GPUs before sm_90.
int qsa_union_form(int option) {
  if (option == kQsaUnionOff || (option == kQsaUnionF16 && kEveryIndex)) return option;
  return qsa_union_e4m3_loaded() ? kQsaUnionE4m3 : kQsaUnionOff;
}

template <int HD, bool FP8_MMA>
void launch_union(bool q8_out, dim3 grid, cudaStream_t st, SparseIndex ix, const int* selected, const float* q,
                  KvRef kv, const int* group_to_slot, const KvRef& far, int nh, int nkv, const float* gate, int ld,
                  float* out, int first, int n, const DevParams* p, const Out& q8) {
  if (q8_out)
    k_qsa_attend_prefill_union<HD, FP8_MMA, true><<<grid, kQsaUnionRows * 32, 0, st>>>(
        ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, first, n, p, q8);
  else
    k_qsa_attend_prefill_union<HD, FP8_MMA, false><<<grid, kQsaUnionRows * 32, 0, st>>>(
        ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, first, n, p, q8);
}

// q8.q8 non-null: the rows' output in 8 bits there (the out projection's inputs), from the union kernel's epilogue or,
// for a pass the union kernel does not take, from `out` once written (k_qsa_stage_q8_rows); `out` is then scratch.
template <int HD, kv_storage::KvFormat F>
void launch_prefill_tc(SparseIndex ix, const int* selected, const float* q, KvRef kv, const int* group_to_slot,
                       const KvRef& far, int nh, int nkv, const float* gate, int ld, float* out, int first, int n,
                       int total, const DevParams* p, QsaExactWindow ew, cudaStream_t st, int union_option,
                       const Out& q8) {
  constexpr size_t kUnitBytes = qsa_prefill_tc_unit_bytes<HD, F>();
  const int G = nh / nkv;
  const int HT = (G + 7) / 8;
  // Rows fastest (blockIdx.x), KV heads after (blockIdx.y): one KV head's cells at a time in L2.
  const bool q8_out = q8.q8 != nullptr;
  if (HT == 1) {
    if constexpr (HD == 256 && F == kv_storage::KvFormat::fp8) {
      // A prompt pass's rows 8 a block on the union of their keys (k_qsa_attend_prefill_union: not Contract K), on
      // the e4m3 tensor cores where the loaded code is sm_90's, or the binary16 ones by option (qsa_union_form).  The
      // pass's `total` rows in chunks of kQsaUnionChunk from its first: the union kernel takes every chunk but a last
      // one of fewer than kQsaUnionMinRows rows, which the kernels below take, whichever launches take the rows.
      const int form = qsa_union_form(union_option);
      const int short_from = total % kQsaUnionChunk < kQsaUnionMinRows ? total - total % kQsaUnionChunk : total;
      const int union_rows = std::clamp(short_from - first, 0, n);
      if (union_rows > 0 && ix.group == kQsaUnionGroup && !ew.host_store && form != kQsaUnionOff) {
        const dim3 grid((union_rows + kQsaUnionRows - 1) / kQsaUnionRows, nkv);
        if constexpr (kEveryIndex) {  // qsa_union=f16, which a release build refuses
          if (form == kQsaUnionF16)
            launch_union<HD, false>(q8_out, grid, st, ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out,
                                    first, union_rows, p, q8);
        }
        if (form == kQsaUnionE4m3)
          launch_union<HD, true>(q8_out, grid, st, ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out,
                                 first, union_rows, p, q8);
        if (union_rows == n) return;
        selected += size_t(union_rows) * ix.keep;
        first += union_rows;
        n -= union_rows;
      }
    }
    if constexpr (HD >= 128) {
      k_qsa_attend_prefill_tc_cols<HD, F><<<dim3(n, nkv), HD / 2, 0, st>>>(ix, selected, q, kv, group_to_slot, far, nh,
                                                                           nkv, gate, ld, out, first, p, ew);
    } else {
      const size_t smem = std::max(2 * kUnitBytes, size_t(8) * (HD + 4) * sizeof(float));
      k_qsa_attend_prefill_tc<HD, F, 2><<<dim3(n, nkv), 64, smem, st>>>(ix, selected, q, kv, group_to_slot, far, nh,
                                                                        nkv, gate, ld, out, first, p, ew);
    }
  } else if (HT <= 4) {
    k_qsa_attend_prefill_tc<HD, F, 1><<<dim3(n, nkv), HT * 32, kUnitBytes, st>>>(
        ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, first, p, ew);
  } else {
    k_qsa_attend_prefill_tc<HD, F, 1><<<dim3(n, nkv * HT), 32, kUnitBytes, st>>>(
        ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, first, p, ew);
  }
  if (q8_out) k_qsa_stage_q8_rows<<<n, 256, 0, st>>>(out, nh * HD, q8, first);
}

template <kv_storage::KvFormat F>
void launch_prefill_tc_hd(int hd, SparseIndex ix, const int* selected, const float* q, KvRef kv,
                          const int* group_to_slot, const KvRef& far, int nh, int nkv, const float* gate, int ld,
                          float* out, int first, int n, int total, const DevParams* p, QsaExactWindow ew,
                          cudaStream_t st, int union_option, const Out& q8) {
  auto run = [&](auto hd_tag) {
    launch_prefill_tc<decltype(hd_tag)::value, F>(ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out,
                                                  first, n, total, p, ew, st, union_option, q8);
  };
  with_qsa_head_dim(hd, run);
}

// The decode / narrow kernel on the tensor cores: q and p in `parts` binary16 parts (1 to 3), HD 128 or 256, G <= 8.
template <kv_storage::KvFormat F>
void launch_decode_tc_hd(int hd, int parts, SparseIndex ix, const int* selected, const float* q, KvRef kv,
                         const int* group_to_slot, const KvRef& far, int nh, int nkv, const float* gate, int ld,
                         float* out, float* part, int first, int n, int splits, const DevParams* p,
                         const TreeRows* tree, QsaExactWindow ew, cudaStream_t st, const Launch* L) {
  auto run = [&](auto hd_tag, auto np_tag) {
    constexpr int HD = decltype(hd_tag)::value, NP = decltype(np_tag)::value;
    if (L) {
      launch_dependent(k_qsa_attend_decode_tc_cols<HD, F, NP>, dim3(n, nkv, splits), dim3(HD / 2), *L, ix, selected, q,
                       kv, group_to_slot, far, nh, nkv, gate, ld, out, part, first, p, tree, ew);
    } else {
      k_qsa_attend_decode_tc_cols<HD, F, NP><<<dim3(n, nkv, splits), HD / 2, 0, st>>>(
          ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, part, first, p, tree, ew);
    }
  };
  auto with_parts = [&](auto hd_tag) {
    if constexpr (kEveryIndex) {  // rows_attention_parts=1|2, which a release build refuses
      if (parts == 1) return run(hd_tag, std::integral_constant<int, 1>{});
      if (parts == 2) return run(hd_tag, std::integral_constant<int, 2>{});
    }
    run(hd_tag, std::integral_constant<int, 3>{});
  };
  if constexpr (kEveryIndex) {
    if (hd == 128) return with_parts(std::integral_constant<int, 128>{});
  }
  with_parts(std::integral_constant<int, 256>{});
}

template <kv_storage::KvFormat F>
void launch_decode_gqa_hd(int hd, SparseIndex ix, const int* selected, const float* q, KvRef kv,
                          const int* group_to_slot, const KvRef& far, int nh, int nkv, const float* gate, int ld,
                          float* out, float* part, int first, int n, int splits, const DevParams* p,
                          const TreeRows* tree, QsaExactWindow ew, bool round_fb, cudaStream_t st, const Launch* L) {
  auto run = [&](auto hd_tag) {
    launch_decode_gqa_gh<decltype(hd_tag)::value, F>(ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out,
                                                     part, first, n, splits, p, tree, ew, round_fb, st, L);
  };
  with_qsa_head_dim(hd, run);
}

// The register slots a select lane of a THREADS-thread block takes for a row of up to `keys` keys (THREADS * slots of
// them): the fewest that hold them, at most 32 (past that the select reads its keys again each sweep).
template <int THREADS = kSelectThreads, class Launch>
void with_select_slots(int keys, Launch launch) {
  if (keys <= THREADS * 8) launch(std::integral_constant<int, 8>{});
  else if (keys <= THREADS * 16) launch(std::integral_constant<int, 16>{});
  else launch(std::integral_constant<int, 32>{});
}

template <class Key>
void select_groups(SparseIndex ix, const float* scores, int stride, int* selected, int first, int n,
                   const DevParams* p, const TreeRows* tree, cudaStream_t st, void* select_scratch, const Launch* L) {
  // A row scores at most stride - 1 groups (its score row holds one past them): the stride sizes the select's
  // registers (a row past them still selects the same groups, reading its scores again a sweep).
  const int max_groups = std::max(1, stride - 1);
  if (stride > kQsaSelectSplitMin && n <= FLYX_MAX_ROWS && select_scratch != nullptr) {
    const size_t cand_elems = size_t(n) * kQsaSelectChunks * ix.keep;
    float* cand_scores = static_cast<float*>(select_scratch);
    int* cand_ids = reinterpret_cast<int*>(cand_scores + cand_elems);
    int* cand_counts = cand_ids + cand_elems;
    with_select_slots((max_groups + kQsaSelectChunks - 1) / kQsaSelectChunks, [&](auto slots) {
      constexpr int S = decltype(slots)::value;
      if (L)
        launch_dependent(k_select_groups_stage1<S, Key>, dim3(kQsaSelectChunks, n), dim3(kSelectThreads),
                         qsa_launch(*L, st), ix, scores, stride, cand_scores, cand_ids, cand_counts, first, p, tree);
      else
        k_select_groups_stage1<S, Key><<<dim3(kQsaSelectChunks, n), kSelectThreads, 0, st>>>(
            ix, scores, stride, cand_scores, cand_ids, cand_counts, first, p, tree);
    });
    with_select_slots<kSelectStage2Threads>(kQsaSelectChunks * ix.keep, [&](auto slots) {
      constexpr int S = decltype(slots)::value;
      if (L)
        launch_dependent(k_select_groups_stage2<S, Key>, dim3(n), dim3(kSelectStage2Threads), qsa_launch(*L, st), ix,
                         cand_scores, cand_ids, cand_counts, selected, first, p, tree);
      else
        k_select_groups_stage2<S, Key><<<n, kSelectStage2Threads, 0, st>>>(ix, cand_scores, cand_ids, cand_counts,
                                                                           selected, first, p, tree);
    });
  } else if (max_groups > kSelectThreads * 32) {
    // Rows past the registers of k_select_groups_1stage's block: k_select_long's bracket and two sweeps.
    static const bool smem_set = set_dynamic_smem(k_select_long<Key>, kLongSmem);
    if (!smem_set) throw std::runtime_error("k_select_long: its shared memory");
    if (L)
      launch_dependent_smem(k_select_long<Key>, dim3(n), dim3(kLongThreads), kLongSmem, qsa_launch(*L, st), ix, scores,
                            stride, selected, first, p, tree);
    else
      k_select_long<Key><<<n, kLongThreads, kLongSmem, st>>>(ix, scores, stride, selected, first, p, tree);
  } else {
    with_select_slots(max_groups, [&](auto slots) {
      constexpr int S = decltype(slots)::value;
      if (L)
        launch_dependent(k_select_groups_1stage<S, Key>, dim3(n), dim3(kSelectThreads), qsa_launch(*L, st), ix, scores,
                         stride, selected, first, p, tree);
      else
        k_select_groups_1stage<S, Key><<<n, kSelectThreads, 0, st>>>(ix, scores, stride, selected, first, p, tree);
    });
  }
}

}  // namespace

bool index_fits(int heads, int dim) {
  if (!kEveryIndex && (dim <= 64 || dim > 128)) return false;
  return heads > 0 && dim > 0 && dim <= 256 && size_t(heads) * size_t(dim) <= 4096;
}

bool index_prec_fits(int prec, bool dsa) { return index_prec_compiled(prec, dsa); }

bool qsa_attention_fits(int hd) { return attention_head_dim(hd) && (kEveryIndex || hd == 256); }

void qsa_write_index(SparseIndex ix, float* proj, IndexCache cache, int rows, const DevParams* p, const TreeRows* tree,
                     cudaStream_t st, const Launch* L) {
  if (rows <= 0) return;
  if (ix.mode == FLYX_INDEX_DSA) {
    const int raw_lo = cache.raw_ring > 0 ? std::max(0, rows - cache.raw_ring) : rows;
    const int blocks = std::min(ceil_div(rows, kDsaWriteWarps), 1024);
    auto run = [&](auto e_tag) {
      constexpr int E = decltype(e_tag)::value;
      if (L)
        launch_dependent(k_dsa_write_keys<E>, dim3(blocks), dim3(kDsaWriteWarps * 32), qsa_launch(*L, st), ix, proj,
                         cache, rows, raw_lo, p, tree);
      else
        k_dsa_write_keys<E><<<blocks, kDsaWriteWarps * 32, 0, st>>>(ix, proj, cache, rows, raw_lo, p, tree);
    };
    with_index_lane(ix.dim, run);
    return;
  }
  const int threads = (ix.dim + 31) / 32 * 32;
  const size_t w_smem = size_t(std::max(threads, ix.dim)) * sizeof(float);
  const double* rope = rope_table(ix.theta, ix.rot, ix.rope.yarn);
  if (tree == nullptr && rows > 1) {
    auto run_pass = [&](auto e_tag) {
      constexpr int E = decltype(e_tag)::value;
      if (cache.max_groups > 0) {
        const int max_new = std::min(cache.max_groups, (rows + ix.group - 1) / ix.group);
        const int blocks = std::min((max_new + kMatPassWarps - 1) / kMatPassWarps, kMatPassBlocks);
        if (blocks > 0) {
          const size_t m_smem = size_t(kMatPassWarps) * ix.dim * sizeof(float);
          if (L)
            launch_dependent_smem(k_materialize_groups_pass<E>, dim3(blocks), dim3(kMatPassWarps * 32), m_smem,
                                  qsa_launch(*L, st), ix, proj, cache, rows, p, rope);
          else
            k_materialize_groups_pass<E><<<blocks, kMatPassWarps * 32, m_smem, st>>>(ix, proj, cache, rows, p, rope);
        }
      }
      const int gx = cache.raw_ring > 0 ? ix.heads + 1 : ix.heads;
      const int gy = std::min(rows, std::max(1, 560 / gx));
      if (L)
        launch_dependent_smem(k_write_index_pass, dim3(gx, gy), dim3(threads), w_smem, qsa_launch(*L, st), ix, proj,
                              cache, rows, p, rope);
      else
        k_write_index_pass<<<dim3(gx, gy), threads, w_smem, st>>>(ix, proj, cache, rows, p, rope);
    };
    with_index_lane(ix.dim, run_pass);
    return;
  }
  const bool fuse_single = (rows == 1 && tree == nullptr);
  const int max_step = (tree == nullptr && cache.raw_ring > ix.group) ? (cache.raw_ring - ix.group + 1) : rows;
  auto run_write = [&](auto e_tag) {
    constexpr int E = decltype(e_tag)::value;
    for (int row_off = 0; row_off < rows; row_off += max_step) {
      const int n = std::min(max_step, rows - row_off);
      if (L)
        launch_dependent_smem(k_write_index<E>, dim3(ix.heads + 1, n), dim3(threads), w_smem, qsa_launch(*L, st), ix,
                              proj, cache, row_off, p, tree, fuse_single, rope);
      else
        k_write_index<E><<<dim3(ix.heads + 1, n), threads, w_smem, st>>>(ix, proj, cache, row_off, p, tree,
                                                                         fuse_single, rope);
      if (!fuse_single && tree == nullptr && cache.max_groups > 0) {
        const int max_new = (n + ix.group - 1) / ix.group;
        const int blocks = (max_new + kMatWarps - 1) / kMatWarps;
        const size_t m_smem = size_t(kMatWarps) * ix.dim * sizeof(float);
        if (L)
          launch_dependent_smem(k_materialize_groups<E>, dim3(blocks), dim3(kMatWarps * 32), m_smem, qsa_launch(*L, st),
                                ix, cache, row_off, n, p, tree, rope);
        else
          k_materialize_groups<E><<<blocks, kMatWarps * 32, m_smem, st>>>(ix, cache, row_off, n, p, tree, rope);
      }
    }
  };
  with_index_lane(ix.dim, run_write);
}

void qsa_score_groups(SparseIndex ix, const float* proj, IndexCache cache, int first, int n, float* scores, int stride,
                      const DevParams* p, const TreeRows* tree, cudaStream_t st, bool prefill_tc, const Launch* L) {
  if (n <= 0) return;
  if (ix.mode == FLYX_INDEX_DSA) {
    if (dsa_fp8_takes(ix, proj, cache, tree, prefill_tc, L))
      return dsa_fp8_scores(ix, proj, cache, first, n, scores, stride, p, st);
    // DSA in float32.  A prompt pass's chain (prefill_tc) at 128 dims, binary16 or float32 keys and 1, 2, 4 or 8
    // heads on k_score_groups_oct, else the vector kernel: the same bits, so a row's scores are the same in a prompt
    // pass, a round and alone.
    if (prefill_tc && tree == nullptr && ix.dim == 128 && cache.prec != kIndexFp8 &&
        (ix.heads == 1 || ix.heads == 2 || ix.heads == 4 || ix.heads == 8) &&
        reinterpret_cast<uintptr_t>(proj) % 16 == 0) {
      auto run = [&](auto prec_tag) {
        constexpr int PREC = decltype(prec_tag)::value;
        if (ix.heads == 1) launch_score_oct<PREC, 1, true, 8>(ix, proj, cache, first, n, scores, stride, p, st, L);
        else if (ix.heads == 2) launch_score_oct<PREC, 2, true, 8>(ix, proj, cache, first, n, scores, stride, p, st, L);
        else if (ix.heads == 4) launch_score_oct<PREC, 4, true, 8>(ix, proj, cache, first, n, scores, stride, p, st, L);
        else launch_score_oct<PREC, 8, true, 8>(ix, proj, cache, first, n, scores, stride, p, st, L);
      };
      if constexpr (kEveryIndex) {
        if (cache.prec == kIndexFp32) return run(std::integral_constant<int, kIndexFp32>{});
      }
      return run(std::integral_constant<int, kIndexFp16>{});
    }
    with_index_lane(ix.dim, [&](auto e_tag) {
      launch_score_vec_prec<decltype(e_tag)::value, true>(ix, proj, cache, first, n, scores, stride, p, tree, st, L);
    });
    return;
  }
  if (prefill_tc && tree == nullptr && score_tc_takes(ix)) {
    if constexpr (kEveryIndex) {
      if (ix.dim == 32) return launch_score_tc_heads<32>(ix, proj, cache, first, n, scores, stride, p, st);
      if (ix.dim == 64) return launch_score_tc_heads<64>(ix, proj, cache, first, n, scores, stride, p, st);
      if (ix.dim == 256) return launch_score_tc_heads<256>(ix, proj, cache, first, n, scores, stride, p, st);
    }
    launch_score_tc_heads<128>(ix, proj, cache, first, n, scores, stride, p, st);
  } else {
    with_index_lane(ix.dim, [&](auto e_tag) {
      launch_score_vec_prec<decltype(e_tag)::value>(ix, proj, cache, first, n, scores, stride, p, tree, st, L);
    });
  }
}

void qsa_select_groups(SparseIndex ix, const float* scores, int stride, int* selected, int first, int n,
                       const DevParams* p, const TreeRows* tree, cudaStream_t st, void* select_scratch,
                       const Launch* L) {
  if (n <= 0) return;
  if (ix.mode == FLYX_INDEX_DSA)
    select_groups<DsaKey>(ix, scores, stride, selected, first, n, p, tree, st, select_scratch, L);
  else
    select_groups<QsaKey>(ix, scores, stride, selected, first, n, p, tree, st, select_scratch, L);
}

void qsa_score_and_select(SparseIndex ix, const float* proj, IndexCache cache, int first, int n, float* scores,
                          int stride, int* selected, const DevParams* p, const TreeRows* tree, cudaStream_t st,
                          bool prefill_tc, void* select_scratch, const Launch* L, int tile) {
  if (n <= 0) return;
  if (tile <= 0) tile = n;
  // Rows that fit the registers of k_select_groups_1stage's block are read from memory once: scored whole.
  if (stride - 1 > kSelectThreads * 32 && dsa_fp8_takes(ix, proj, cache, tree, prefill_tc, L) &&
      dsa_fp8_select(ix, proj, cache, first, n, scores, size_t(tile) * stride, stride, selected, p, st))
    return;
  for (int at = 0; at < n; at += tile) {
    const int m = std::min(tile, n - at);
    int* const to = selected + size_t(at) * ix.keep;
    qsa_score_groups(ix, proj, cache, first + at, m, scores, stride, p, tree, st, prefill_tc, L);
    qsa_select_groups(ix, scores, stride, to, first + at, m, p, tree, st, select_scratch, L);
  }
}

int qsa_decode_splits(int keep, int group, int max_splits) {
  if (max_splits <= 1) return 1;
  const int target = std::clamp((keep * group + 63) / 64, 1, kQsaDecodeSplits);
  return std::min(target, max_splits);
}

int qsa_decode_tc_parts(int decode_tc_parts, int nh, int nkv, int hd) {
  if (decode_tc_parts == 0 || nkv <= 0 || nh % nkv != 0 || nh / nkv > 8 || (hd != 128 && hd != 256)) return 0;
  if (decode_tc_parts > 0) return std::min(decode_tc_parts, 3);
  // All HD in {128, 256}, G <= 8 instantiations of k_qsa_attend_decode_tc_cols are 0-spill and KV-bandwidth-bound at
  // NP=3 (33-bit q/p precision), matching or beating NP=1 on FP16 KV while avoiding binary16 q/p rounding.
  return 3;
}

void qsa_selected_attention(SparseIndex ix, const int* selected, const float* q, KvRef kv, int nh, int nkv, int hd,
                            const float* gate, int ld, float* out, int first, int n, const DevParams* p,
                            const TreeRows* tree, cudaStream_t st, float* part, int max_splits, bool prefill_tc,
                            const int* group_to_slot, KvRef far, QsaExactWindow exact_win, int decode_tc_parts,
                            const Launch* L, bool stage_q8, int total_rows) {
  using kv_storage::KvFormat;
  if (n <= 0) return;
  if (first < 0 || total_rows < 0 || (total_rows > 0 && first + n > total_rows))
    throw std::invalid_argument("qsa_selected_attention: invalid tile range [first, first + n) for total_rows");
  const int eff_rows = total_rows > 0 ? total_rows : first + n;
  const KvFormat fmt = kv.format();
  if (far.k && far.format() != fmt)
    throw std::logic_error("flyx-cuda: QSA far buffer K/V format mismatch");
  if (fmt == KvFormat::nvfp4 && exact_win.host_store != kQsaStoreExact)
    throw std::logic_error("flyx-cuda: QSA NVFP4 K/V requires qsa_host_store=exact");
  const bool use_tc = prefill_tc && tree == nullptr && !(exact_win.host_store && !group_to_slot) &&
                      (hd == 32 || hd == 64 || hd == 128 || hd == 256);
  if (use_tc) {
    // stage_q8: the rows' output also in 8 bits for the out projection (a prompt pass's, k_stage_q8's bits; `out`
    // stays scratch where the union kernel writes the 8 bits directly).
    Out q8{nullptr, nullptr, nullptr, nullptr};
    if (stage_q8) {
      if (!L || L->round_rows || hd % 32 != 0 || eff_rows <= FLYX_MAX_ROWS || opts(*L).act_group > 32 ||
          opts(*L).act_fp4 != 0)
        throw std::invalid_argument(
            "qsa_selected_attention: a prompt pass's Q8 output needs a Launch, hd % 32 == 0, more than "
            "FLYX_MAX_ROWS rows and k_stage_q8's groups of 32");
      q8 = split_out(*L, eff_rows, nh * hd, true);
    }
    const int union_option = L ? opts(*L).qsa_union : kQsaUnionAuto;
    if (fmt == KvFormat::nvfp4)
      launch_prefill_tc_hd<KvFormat::nvfp4>(hd, ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, first,
                                            n, eff_rows, p, exact_win, st, union_option, q8);
    else if (fmt == KvFormat::fp8)
      launch_prefill_tc_hd<KvFormat::fp8>(hd, ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, first, n,
                                          eff_rows, p, exact_win, st, union_option, q8);
    else
      launch_prefill_tc_hd<KvFormat::binary16>(hd, ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out,
                                               first, n, eff_rows, p, exact_win, st, union_option, q8);
    return;
  }
  // The decode / narrow kernel: its splits by the layer's keep alone, and FLYX_MAX_ROWS rows a launch where it splits
  // (what `part` holds: the rows' output does not depend on which launch takes them).
  const bool round_fb = exact_win.host_store && (!group_to_slot || exact_win.round_fallback);
  const int splits = (part != nullptr) ? qsa_decode_splits(ix.keep, ix.group, max_splits) : 1;
  Out combine_out{out, nullptr, nullptr, nullptr};
  if (stage_q8) {
    if (!L || splits <= 1 || hd % 32 != 0 || hd > 256)
      throw std::invalid_argument(
          "qsa_selected_attention: Q8 staging requires Launch, splits > 1, hd % 32 == 0, and hd <= 256");
    combine_out = split_out(*L, eff_rows, nh * hd, true);
  }
  const int step = splits > 1 ? FLYX_MAX_ROWS : n;
  // The tensor cores where asked (rows_mma) and the kernel takes the shape, except over a rounded host store: the
  // on-the-fly store rounding of positions no slot holds is the float32 kernel's alone, and whether a call needs it
  // follows its row count (round_fallback), so such a layer keeps the float32 kernel at every row count (a row's
  // kernel, like its bits, never depends on the rows beside it).
  const int tc_parts = exact_win.host_store ? 0 : qsa_decode_tc_parts(decode_tc_parts, nh, nkv, hd);
  for (int at = 0; at < n; at += step) {
    const int m = std::min(step, n - at);
    const int* rows_selected = selected + size_t(at) * ix.keep;
    if (tc_parts) {
      if (fmt == KvFormat::nvfp4)
        launch_decode_tc_hd<KvFormat::nvfp4>(hd, tc_parts, ix, rows_selected, q, kv, group_to_slot, far, nh, nkv, gate,
                                             ld, out, part, first + at, m, splits, p, tree, exact_win, st, L);
      else if (fmt == KvFormat::fp8)
        launch_decode_tc_hd<KvFormat::fp8>(hd, tc_parts, ix, rows_selected, q, kv, group_to_slot, far, nh, nkv, gate,
                                           ld, out, part, first + at, m, splits, p, tree, exact_win, st, L);
      else
        launch_decode_tc_hd<KvFormat::binary16>(hd, tc_parts, ix, rows_selected, q, kv, group_to_slot, far, nh, nkv,
                                                gate, ld, out, part, first + at, m, splits, p, tree, exact_win, st, L);
    } else if (fmt == KvFormat::nvfp4)
      launch_decode_gqa_hd<KvFormat::nvfp4>(hd, ix, rows_selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out,
                                            part, first + at, m, splits, p, tree, exact_win, round_fb, st, L);
    else if (fmt == KvFormat::fp8)
      launch_decode_gqa_hd<KvFormat::fp8>(hd, ix, rows_selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out,
                                          part, first + at, m, splits, p, tree, exact_win, round_fb, st, L);
    else
      launch_decode_gqa_hd<KvFormat::binary16>(hd, ix, rows_selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out,
                                               part, first + at, m, splits, p, tree, exact_win, round_fb, st, L);
    if (splits > 1) {
      const int combine_threads = std::min(256, std::max(32, hd));
      if (L) {
        launch_dependent(k_qsa_attend_combine, dim3(nh, m), dim3(combine_threads), *L, part, gate, ld, combine_out, nh,
                         hd, first + at, splits);
      } else {
        k_qsa_attend_combine<<<dim3(nh, m), combine_threads, 0, st>>>(part, gate, ld, combine_out, nh, hd, first + at,
                                                                      splits);
      }
    }
  }
}

void indexed_attention(SparseIndex ix, float* proj, IndexCache cache, float* scores, int stride, int* selected,
                       const float* q, KvRef kv, int nh, int nkv, int hd, const float* gate, int ld, float* out,
                       int rows, const DevParams* p, const TreeRows* tree, cudaStream_t st, int tile, float* part,
                       int max_splits, bool prefill_tc, void* select_scratch, const QsaCache* qsa, int decode_tc_parts,
                       int attend_tile, const Launch* L, bool stage_q8) {
  if (rows <= 0) return;
  qsa_write_index(ix, proj, cache, rows, p, tree, st, L);
  const int score_step = std::max(1, tile);
  const int att_step = std::max(score_step, attend_tile > 0 ? attend_tile : score_step);
  for (int first = 0; first < rows; first += att_step) {
    const int n = std::min(att_step, rows - first);
    qsa_score_and_select(ix, proj, cache, first, n, scores, stride, selected, p, tree, st, prefill_tc, select_scratch, L,
                         score_step);
    if (!qsa) {
      qsa_selected_attention(ix, selected, q, kv, nh, nkv, hd, gate, ld, out, first, n, p, tree, st, part, max_splits,
                             prefill_tc, nullptr, {}, {}, decode_tc_parts, L, stage_q8, rows);
      continue;
    }
    QsaExactWindow ew{};
    if (qsa->host_store) {
      ew.sink = qsa->sink;
      ew.window = qsa->exact_window;
      ew.host_store = qsa->host_store;
      ew.round_fallback = rows > qsa->exact_window - ix.group + 1;
    }
    // K/V in host memory: the cache's slots and spill cells hold kQsaCacheTile rows' groups at a time.  The same
    // kernels as on the device, the same rows to each launch's bits (they depend on a row's own positions alone).
    for (int at = 0; at < n; at += kQsaCacheTile) {
      const int m = std::min(kQsaCacheTile, n - at);
      const int* rows_selected = selected + size_t(at) * ix.keep;
      qsa_prepare(*qsa, rows_selected, first + at, m, rows, kv, p, tree, st);
      qsa_selected_attention(ix, rows_selected, q, kv, nh, nkv, hd, gate, ld, out, first + at, m, p, tree, st, part,
                             max_splits, prefill_tc, qsa->map, qsa->spill, ew, decode_tc_parts, L, stage_q8, rows);
    }
  }
}

void index_keys(SparseIndex ix, float* proj, IndexCache cache, int rows, const DevParams* p, cudaStream_t st) {
  qsa_write_index(ix, proj, cache, rows, p, nullptr, st);
}

void compact_index(SparseIndex ix, IndexCache cache, const DevParams* p, const TreeRows* tree, cudaStream_t st) {
  const size_t smem = size_t(kMatWarps) * ix.dim * sizeof(float);
  const double* rope = rope_table(ix.theta, ix.rot, ix.rope.yarn);
  if (ix.mode == FLYX_INDEX_DSA) {
    auto run = [&](auto e_tag) {
      constexpr int E = decltype(e_tag)::value;
      k_compact_and_materialize<E, true><<<1, kMatWarps * 32, smem, st>>>(ix, cache, p, tree, rope);
    };
    with_index_lane(ix.dim, run);
    return;
  }
  auto run = [&](auto e_tag) {
    constexpr int E = decltype(e_tag)::value;
    k_compact_and_materialize<E, false><<<1, kMatWarps * 32, smem, st>>>(ix, cache, p, tree, rope);
  };
  with_index_lane(ix.dim, run);
}

}  // namespace flyx::cuda
