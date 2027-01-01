// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the kernels of an indexer share (qsa_index.cu writes its keys, qsa_score.cu scores them): a group's key made in
// registers, so that a written one and one scored before it is written have the same bits, and the instances a build
// has.
#pragma once

#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/qsa.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {
namespace {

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

}  // namespace
}  // namespace flyx::cuda
