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
inline constexpr int strata_pairs(int total) { return total / 2 + (total & 1); }

#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr int strata_recent_pairs(int total, int recent) {
  const int r = strata_pairs(recent), t = strata_pairs(total);
  return r < t ? r : t;
}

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

// Total pairs one row refines across all KV heads: the backend StrataSel::
// groups shared definition (backends/cuda/regions StrataSel::groups calls
// strata_groups with the same arguments). denom <= 0 selects none (the copy
// alone); most <= 0 leaves the growth unbounded. This is the ONE place the
// selection count is defined: core/plan, models, and the engine all call it,
// never a second formula.
#ifdef __CUDACC__
__host__ __device__
#endif
inline int strata_selected_total(int total, int n_kv_heads, int denom, int least, int recent, int most) {
  if (denom <= 0 || total <= 0 || n_kv_heads <= 0) return 0;
  return n_kv_heads * strata_groups(total, denom, least, strata_recent_pairs(total, recent), most);
}

// Selected pairs per row (total across KV heads) for a pass reading up to
// span_end positions. Zero where refinement is disabled (denom <= 0 or no KV
// heads). The physical fetch bound per row equals this selection upper bound;
// the fetched subset (past the device boundary, minus hot-table hits) is only
// smaller. Shared by core/plan, models, and the engine: never a second formula.
inline double refine_selected_per_row(int64_t span_end, int denom, int least, int recent, int most,
                                      int kv_heads) {
  if (denom <= 0 || kv_heads <= 0 || span_end <= 0) return 0.0;
  const int64_t capped = span_end > int64_t(2147483647) ? int64_t(2147483647) : span_end;
  return double(strata_selected_total(int(capped), kv_heads, denom, least, recent, most));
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

// Only single-layer target caches of the same row size can share device staging.
constexpr bool tier_candidate(int layers, bool draft, int window, bool indexed) {
  return layers == 1 && !draft && window == 0 && !indexed;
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
