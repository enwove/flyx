// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the prefill attention kernels on FP8 and NVFP4 caches share (k_flash_gqa_scaled, k_flash_gqa_fp8).  A block
// takes WARPS x 16 queries of one KV head, the (row, head) pairs in order, the heads of a row together, so a short pass
// fills its blocks at every number of heads a KV head; a warp computes 16 of them, each alone, so a query's bits depend
// neither on its pass's rows, nor on where they start, nor on the warps of its block.
#pragma once

#include "backends/cuda/kernels/attention_prefill.h"
#include "backends/cuda/kernels/flash_warp.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"

namespace flyx::cuda {

// A lane's place, as FlashLane's: its two queries' rows and heads.
struct FlashPackedLane {
  int rows[2], heads[2], t;
  __device__ __forceinline__ int row(int half) const { return rows[half]; }
  __device__ __forceinline__ int head(int half) const { return heads[half]; }
};

// The block's queries and its keys, tiles of KEYS on absolute positions.
template <int KEYS, int WARPS>
struct FlashPackedBlock {
  static constexpr int kQueries = 16;
  FlashPackedLane at;
  int kvh, row0, row1;  // the KV head; the rows of this warp's queries: [row0, row1]
  int base;             // the position of the pass's first row
  int kwin, key0;       // the block's keys: [win.k_lo, kwin), the first tile's first

  // A split pass's block takes part blockIdx.z of the prefix, the last two of half a chunk; the last goes on over the
  // pass's rows.
  __device__ __forceinline__ FlashPackedBlock(int nh, int nkv, int rows, int position, FlashWindow& win,
                                              const FlashSplit& split) {
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, group = nh / nkv;
    kvh = blockIdx.x, base = position;
    // The last rows see the most keys: they start first, the short blocks fill the tail.
    const int block0 = (int(gridDim.y) - 1 - int(blockIdx.y)) * WARPS * kQueries;
    const int query0 = block0 + (tid >> 5) * kQueries;
    row0 = query0 / group, row1 = (query0 + kQueries - 1) / group;
    at = {{(query0 + g) / group, (query0 + g + 8) / group},
          {kvh * group + (query0 + g) % group, kvh * group + (query0 + g + 8) % group},
          lane & 3};
    if (split.partial) {
      const int part = blockIdx.z, tail = split.count - 2, half = split.chunk / (2 * KEYS) * KEYS;
      win.k_lo = part <= tail ? part * split.chunk : tail * split.chunk + half;
      if (part + 1 < split.count) win.k_hi = win.k_lo + (part == tail ? half : split.chunk);
    }
    const int last_row = min(rows - 1, (block0 + WARPS * kQueries - 1) / group);
    kwin = min(base + last_row + 1, win.k_hi);
    key0 = win.k_lo / KEYS * KEYS;
  }
  // Whether some query of the warp sees a key of the tile at k0, and whether all see every one.
  __device__ __forceinline__ bool sees(int k0, int rows) const {
    return row0 < rows && base + min(row1, rows - 1) >= k0;
  }
  __device__ __forceinline__ bool sees_all(int k0, int rows) const {
    return base + row0 >= k0 + KEYS - 1 && k0 + KEYS <= kwin && row1 < rows;
  }
};

// Two buffers of a tile's bytes as the cache holds them, K's and V's, and its row scales, which LOADERS threads of the
// block copy by cp.async, each the same places of every tile: chunk cc of the keys cr, cr + CR, ... of K and of V, and
// for NVFP4 one key's block scales.  SWIZZLED: chunk c of key r lies at chunk c ^ (r & 7), as the FP8 tensor cores'
// tiles do.
template <int HD, kv_storage::KvFormat F, int KEYS, int LOADERS, bool SWIZZLED>
struct FlashCodeTiles {
  static constexpr bool NV = F == kv_storage::KvFormat::nvfp4;
  static constexpr int ROW = NV ? HD / 2 + 16 : HD;  // a row's codes, then its chunk of block scales
  static constexpr int CC = (NV ? HD / 2 : HD) / 16, CR = LOADERS / CC, CN = KEYS / CR;
  static_assert(CC * CR == LOADERS && CN * CR == KEYS, "the loading threads take whole rows of chunks");
  static constexpr size_t kBytes = size_t(2) * 2 * KEYS * ROW;
  static constexpr size_t kScaleBytes = size_t(2) * 2 * KEYS * sizeof(float);

  const KvRef& kv;
  int nkv, kvh;
  unsigned char* raw;           // [buffer][K, V][key][ROW]
  float (*row_scales)[2][KEYS];  // [buffer][K, V][key]

  __device__ __forceinline__ const uint8_t* codes(int v) const { return static_cast<const uint8_t*>(v ? kv.v : kv.k); }
  __device__ __forceinline__ int scales_at() const { return nkv * (HD / 2) + kvh * (HD / 16); }  // (NVFP4: in a row)
  __device__ __forceinline__ const unsigned char* row(int buf, int v, int r) const {
    return raw + ((size_t(buf) * 2 + v) * KEYS + r) * ROW;
  }
  // The scale of block c (16 dims) of a row at `row`.
  __device__ __forceinline__ uint32_t block_scale(const unsigned char* row, int c) const {
    return row[HD / 2 + (scales_at() & 15) + c];
  }
  // The tile at k0 into a buffer; keys from kwin on: zeros.
  __device__ __forceinline__ void load(int buf, int k0, int kwin) const {
    const int tid = threadIdx.x, pitch = NV ? int(KvRef::nvfp4_row(nkv, HD)) : nkv * HD;
    const int cc = tid % CC, cr = tid / CC;
    unsigned char* to = raw + size_t(buf) * 2 * KEYS * ROW;
    const bool whole = k0 + KEYS <= kwin;
#pragma unroll
    for (int v = 0; v < 2 && tid < LOADERS; ++v) {
      const uint8_t* src = codes(v) + size_t(kvh) * CC * 16 + 16 * cc + size_t(k0) * pitch;
#pragma unroll
      for (int u = 0; u < CN; ++u) {
        const int r = cr + u * CR;
        const bool ok = whole || k0 + r < kwin;
        cp_async16(to + (v * KEYS + r) * ROW + 16 * (SWIZZLED ? cc ^ (r & 7) : cc), ok ? src + size_t(r) * pitch : src,
                   ok);
      }
    }
    if (tid < 2 * KEYS) {
      const int v = tid / KEYS, r = tid % KEYS;
      const bool ok = k0 + r < kwin;
      const int key = ok ? k0 + r : k0;
      if constexpr (NV) cp_async16(to + tid * ROW + HD / 2, codes(v) + size_t(key) * pitch + (scales_at() & ~15), ok);
      cp_async4(&row_scales[buf][v][r], (v ? kv.vscales(key) : kv.kscales(key)) + size_t(key) * nkv + kvh, ok);
    }
    cp_async_commit();
  }
};

// A warp's queries on their way out, as flash_out: o, column i of the lane's being the head's dim(i), over the softmax's
// sums (inverse(half, one over the sum): what o is multiplied by), gated; or, of a split pass, each part's maximum
// (times unit: in log2 units), sum and output into split.partial.
template <int HD, class O, class Inverse, class Dim>
__device__ __forceinline__ void flash_packed_out(const Out& out, int ld_out, int nh, int rows, const float* gate,
                                                 int ld_gate, const FlashSplit& split, const FlashPackedLane& at, O& o,
                                                 const float (&l)[2], const float (&m)[2], const float (&unit)[2],
                                                 Inverse inverse, Dim dim) {
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const float sum = flash_sum(l[half]);
    const int row = at.row(half), head = at.head(half);
    if (row >= rows) continue;
    const float inv = inverse(half, flash_inverse(sum, nullptr, 0.f));
    const size_t query = size_t(row) * nh + head;
    if (split.partial) {
      float* partial = split.partial + (query * split.count + blockIdx.z) * (HD + 2);
      if (at.t == 0) partial[0] = m[half] * unit[half], partial[1] = sum;
      flash_columns(at, half, o, [&](int column, float v) { partial[2 + dim(column)] = v * inv; });
      continue;
    }
    float v[HD / 4];
    int i = 0;
    flash_columns(at, half, o, [&](int column, float x) {
      x *= inv;
      if (gate) x *= sigm(gate[size_t(row) * ld_gate + head * HD + dim(column)]);
      v[i++] = x;
    });
    i = 0;
    flash_columns(at, half, o, [&](int column, float) {
      const int d = dim(column);
      put(out, size_t(row) * ld_out + head * HD + d, query * HD + d, v[i++]);
    });
  }
}

}  // namespace flyx::cuda
