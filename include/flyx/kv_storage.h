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
inline uint64_t pageable_gather_bytes(int rows, int heads, int head_dim, int element_bytes, int groups) {
  const uint64_t per_pair = 4ull * head_dim * element_bytes + 4 * sizeof(float) + sizeof(PageGatherReq);
  return uint64_t(rows) * heads * groups * per_pair;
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

// The widest heads of a cache in tiers.  A cache of wider ones (512, which an attention block may have on a binary16
// cache) stays whole on the device: its readers take it a row at a time, which a cache in tiers does not serve.
// The width stands in for that reader, a kv-shared MTP drafter (FLYX_BLOCK_KV_SHARED_MTP), whose draft steps read the
// target's cache at a position that is not the pass's: every shipped model with one has it over caches of 512, and
// the width is all the core and the backend both hold of a cache where they ask tier_candidate.  It is not the
// feature: a description with such a drafter over two narrower caches of a row size has them in tiers, where each
// draft step restages the host part or, with stage-ahead (the default), throws in the round (a staged attention's
// rows past the pass's); no load check refuses it.  The rule by the feature is one more input to tier_candidate ("a
// drafter reads its rows"), which the backend (a KvSpec flag, set where it binds the drafter's layers) and the core's
// callers (from the description's blocks) both give, so the two still place and price a cache by one rule.
inline constexpr int kTierHeadDimMost = 256;

// Only single-layer target caches of the same row size can share device staging.  The backend places a cache by this
// and the core prices it by this: one rule, so neither counts a cache in tiers that the other keeps on the device.
constexpr bool tier_candidate(int layers, bool draft, int window, bool indexed, int head_dim) {
  return layers == 1 && !draft && window == 0 && !indexed && head_dim <= kTierHeadDimMost;
}

constexpr uint64_t row_bytes(int heads, int head_dim, bool fp8) { return uint64_t(heads) * head_dim * (fp8 ? 1 : 2); }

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
