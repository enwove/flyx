// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// An indexer's queries and keys (QSA, DSA: launchers/qsa.cuh): the rows' written, whole groups' keys materialized, and
// the accepted rows' moved to their places after a round.

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/qsa.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/qsa_keys.cuh"

namespace flyx::cuda {
namespace {

constexpr int kMatWarps = 8;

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

}  // namespace

bool index_fits(int heads, int dim) {
  if (!kEveryIndex && (dim <= 64 || dim > 128)) return false;
  return heads > 0 && dim > 0 && dim <= 256 && size_t(heads) * size_t(dim) <= 4096;
}

bool index_prec_fits(int prec, bool dsa) { return index_prec_compiled(prec, dsa); }

void qsa_write_index(const SparseIndex& ix, float* proj, const IndexCache& cache, int rows, const DevParams* p,
                     const TreeRows* tree, const Launch& L) {
  if (rows <= 0) return;
  if (ix.mode == FLYX_INDEX_DSA) {
    const int raw_lo = cache.raw_ring > 0 ? std::max(0, rows - cache.raw_ring) : rows;
    const int blocks = std::min(ceil_div(rows, kDsaWriteWarps), 1024);
    with_index_lane(ix.dim, [&](auto e_tag) {
      launch_dependent(k_dsa_write_keys<decltype(e_tag)::value>, dim3(blocks), dim3(kDsaWriteWarps * 32), L, ix, proj,
                       cache, rows, raw_lo, p, tree);
    });
    return;
  }
  const int threads = (ix.dim + 31) / 32 * 32;
  const size_t w_smem = size_t(std::max(threads, ix.dim)) * sizeof(float);
  const double* rope = rope_table(ix.theta, ix.rot, ix.rope.yarn);
  if (tree == nullptr && rows > 1) {
    const int max_new = std::min(cache.max_groups, ceil_div(rows, ix.group));
    const int blocks = std::min(ceil_div(max_new, kMatPassWarps), kMatPassBlocks);
    if (blocks > 0)
      with_index_lane(ix.dim, [&](auto e_tag) {
        launch_dependent_smem(k_materialize_groups_pass<decltype(e_tag)::value>, dim3(blocks), dim3(kMatPassWarps * 32),
                              size_t(kMatPassWarps) * ix.dim * sizeof(float), L, ix, proj, cache, rows, p, rope);
      });
    const int gx = cache.raw_ring > 0 ? ix.heads + 1 : ix.heads;
    const int gy = std::min(rows, std::max(1, 560 / gx));
    launch_dependent_smem(k_write_index_pass, dim3(gx, gy), dim3(threads), w_smem, L, ix, proj, cache, rows, p, rope);
    return;
  }
  const bool fuse_single = rows == 1 && tree == nullptr;
  const int max_step = tree == nullptr && cache.raw_ring > ix.group ? cache.raw_ring - ix.group + 1 : rows;
  with_index_lane(ix.dim, [&](auto e_tag) {
    constexpr int E = decltype(e_tag)::value;
    for (int at = 0; at < rows; at += max_step) {
      const int n = std::min(max_step, rows - at);
      launch_dependent_smem(k_write_index<E>, dim3(ix.heads + 1, n), dim3(threads), w_smem, L, ix, proj, cache, at, p,
                            tree, fuse_single, rope);
      if (!fuse_single && tree == nullptr && cache.max_groups > 0)
        launch_dependent_smem(k_materialize_groups<E>, dim3(ceil_div(ceil_div(n, ix.group), kMatWarps)),
                              dim3(kMatWarps * 32), size_t(kMatWarps) * ix.dim * sizeof(float), L, ix, cache, at, n, p,
                              tree, rope);
    }
  });
}

void compact_index(const SparseIndex& ix, const IndexCache& cache, const DevParams* p, const TreeRows* tree,
                   cudaStream_t st) {
  const size_t smem = size_t(kMatWarps) * ix.dim * sizeof(float);
  const double* rope = rope_table(ix.theta, ix.rot, ix.rope.yarn);
  with_index_lane(ix.dim, [&](auto e_tag) {
    constexpr int E = decltype(e_tag)::value;
    if (ix.mode == FLYX_INDEX_DSA)
      k_compact_and_materialize<E, true><<<1, kMatWarps * 32, smem, st>>>(ix, cache, p, tree, rope);
    else
      k_compact_and_materialize<E, false><<<1, kMatWarps * 32, smem, st>>>(ix, cache, p, tree, rope);
  });
}

}  // namespace flyx::cuda
