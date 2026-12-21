// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>

namespace flyx::kv_storage {

inline constexpr int kStrataLeast = 32, kStrataMost = 256;
constexpr int strata_default_denom(int bits) { return bits == 2 ? 16 : 64; }

#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr int strata_groups(int total, int denom, int least, int recent_pairs, int most) {
  if (denom == 0 || total == 0) return 0;
  const int pairs = total / 2 + (total & 1);
  const int sampled = 1 + (pairs - 1) / denom;
  int k = sampled < pairs - recent_pairs ? sampled + recent_pairs : pairs;
  if (most > 0 && k > most) k = most;
  return k > least ? (k < pairs ? k : pairs) : (least < pairs ? least : pairs);
}

// Per-pair gather request shared by the CUDA kernel and its host callback.
struct PageGatherReq {
  int32_t kvh;
  int32_t q;         // pair index (positions 2*q and 2*q+1)
  int32_t hot_slot;  // >= 0: install in the hot cache, otherwise bounce only
  int32_t pad;
};

inline constexpr uint64_t kPageableBounceLimit = 64ull << 20;
inline uint64_t pageable_gather_bytes_head(int rows, int heads, size_t head_bytes, int groups) {
  const uint64_t per_pair = 4ull * head_bytes + 4 * sizeof(float) + sizeof(PageGatherReq);
  return uint64_t(rows) * heads * groups * per_pair;
}
inline uint64_t pageable_gather_bytes(int rows, int heads, int head_dim, int element_bytes, int groups) {
  return pageable_gather_bytes_head(rows, heads, size_t(head_dim) * size_t(element_bytes), groups);
}

// Device pages end at the last mapping boundary below the requested row, leaving whole pairs when required.
inline size_t tiered_device_bytes(int positions, size_t row, size_t gran, bool even) {
  size_t dev = size_t(positions) * row / gran * gran;
  if (even)
    while (dev >= gran && ((dev / row) & 1)) dev -= gran;
  return dev;
}

// Find one device boundary so the planes and scale arrays of all tiered caches split at the same whole row.
inline int tiered_device_positions(int positions, const size_t* rows, size_t n, size_t gran, bool even) {
  for (bool moved = true; moved && positions > 0;) {
    moved = false;
    for (size_t i = 0; i < n; ++i) {
      const int held = int(tiered_device_bytes(positions, rows[i], gran, even) / rows[i]);
      if (held < positions) positions = held, moved = true;
    }
  }
  return positions;
}

// Only single-layer target caches of the same row size can share device staging, and only those no drafter reads
// apart from the pass (`drafter_reads`): a kv-shared MTP drafter (FLYX_BLOCK_KV_SHARED_MTP, Gemma 4's assistant) reads
// its target's caches in its draft steps a row at a time, at a position that is not the pass's, which a cache in
// tiers does not serve (stage-ahead, the default, stages a pass's own rows and refuses others; without it each step
// restages the host part).  The backend gives drafter_reads from the drafter's layers it binds, the core from the
// description's blocks.  The head dim is no input: a cache in tiers is read through one view of all its positions,
// rows of any width staged whole, which the attention kernels read as they read a cache on the device (512 too: the
// per-head kernel, attention_rows_mma and k_flash_prefill512, binary16 caches alone).  The backend places a cache by
// this and the core prices it by this: one rule, so neither counts a cache in tiers that the other keeps on the device.
constexpr bool tier_candidate(int layers, bool draft, int window, bool indexed, bool drafter_reads) {
  return layers == 1 && !draft && window == 0 && !indexed && !drafter_reads;
}

// The widest heads the low-bit copy lays out (StrataLayout; strata attention's kernels take 32 to 256: CUDA's
// strata_supported).  A cache in tiers of wider ones (512) keeps no copy and is read exactly: FLYX_KV_AUTO
// then reads every position of the model exactly, and FLYX_KV_STRATA refuses it.
inline constexpr int kCopyHeadDimMost = 256;

// K/V cache element storage format (matches flyx_open_options::kv_format: 0 binary16, 1 FP8, 2 NVFP4).
enum class KvFormat : uint8_t { binary16 = 0, fp8 = 1, nvfp4 = 2 };

#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr uint64_t row_bytes(int heads, int head_dim, KvFormat fmt) {
  if (heads <= 0 || head_dim <= 0) return 0;
  if (fmt == KvFormat::nvfp4) {
    const uint64_t raw = uint64_t(heads) * uint64_t(head_dim) / 2 + uint64_t(heads) * uint64_t(head_dim) / 16;
    return (raw + 15u) & ~uint64_t(15u);
  }
  return uint64_t(heads) * uint64_t(head_dim) * (fmt == KvFormat::fp8 ? 1u : 2u);
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr uint64_t scale_row_bytes(int heads, KvFormat fmt) {
  if (heads <= 0 || fmt == KvFormat::binary16) return 0;
  return uint64_t(heads) * sizeof(float);
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr bool copy_takes(int head_dim, KvFormat) {
  return head_dim <= kCopyHeadDimMost;
}

inline uint64_t pageable_gather_bytes(int rows, int heads, int head_dim, KvFormat fmt, int groups) {
  return pageable_gather_bytes_head(rows, heads, size_t(row_bytes(1, head_dim, fmt)), groups);
}

constexpr int qsa_sink(int group, int keep) { return (keep + 1) * group; }

// The compact storage omits the two shared padding words of HD256 three-bit codes.
constexpr int hosted_copy_words(int words, int head_dim, int bits, bool compact) {
  return compact && head_dim == 256 && bits == 3 ? 24 : words;
}

// Distribute the hosted copies evenly in layer order.
constexpr bool hosted_copy_at(int index, int copies, int hosted) {
  return int64_t(index + 1) * hosted / copies > int64_t(index) * hosted / copies;
}

}  // namespace flyx::kv_storage
