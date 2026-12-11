// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure interface describing an arbitrary sparse KV indexer (e.g. Strata 2-bit/3-bit, Quest, NSA, etc.)
// and the three-tier exact-KV placement model consumed by the planner and backends without coupling core/plan/
// to any concrete indexing algorithm.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

namespace flyx::interfaces {

// Exact-KV tier for an indexed attention layer during decode:
//   - vram:             exact KV resides in GPU VRAM (0 PCIe cost; highest VRAM footprint).
//   - pinned_zero_copy: exact KV resides in GPU-accessible pinned host RAM (direct PCIe gather; 0 VRAM).
//   - pageable_staged:  exact KV resides in pageable host RAM with a tiny VRAM tail ring + mapped bounce gather
//                       (0 Pinned RAM, ~1-2 MiB VRAM tail ring; bit-exact sparse refine).
enum class SparseKvTier : uint8_t {
  vram = 0,
  pinned_zero_copy = 1,
  pageable_staged = 2,
};

// Indexer-agnostic parameter descriptor supplied by a model/engine policy to UnifiedPlanner.
// core/plan/ prices scan cost, quality floor, and expected sparse refine bytes solely from these fields.
struct KvIndexerSpec {
  std::string name;                // Descriptive label (e.g. "strata-2bit", "quest-16"); never branched on in planner
  int bits_per_elem = 2;           // Compressed index bits per K/V element
  int block_tokens = 2;            // Selection granularity in tokens (2 for pair-wise indexers, 16/64 for block indexers)
  int min_quality_ctx = 4096;      // Gate 5 quality floor: below this active ctx, prefer exact unless VRAM overflows
  int select_denom = 16;           // Fraction denominator: selects ~total_blocks / select_denom blocks
  int select_least = 64;           // Minimum selected blocks per head
  int select_most = 512;           // Maximum selected blocks per head
  int recent_tokens = 256;         // Recent exact tail window kept exact / in VRAM tail ring
  double fixed_scan_overhead_ms = 0.0;  // Optional per-visit scan+select floor (<= 0: use HardwareSpeeds probe)

  // Expected exact tokens refined per query row at `active_ctx`.
  int64_t expected_selected_tokens(int64_t active_ctx) const noexcept {
    const int64_t eff_ctx = std::max<int64_t>(active_ctx, 0);
    const int64_t blk = std::max(block_tokens, 1);
    const int64_t total_blocks = (eff_ctx + blk - 1) / blk;
    const int64_t denom = std::max(select_denom, 1);
    int64_t sel_blocks = total_blocks / denom;
    if (select_least > 0) sel_blocks = std::max<int64_t>(sel_blocks, int64_t(select_least));
    if (select_most > 0) sel_blocks = std::min<int64_t>(sel_blocks, int64_t(select_most));
    sel_blocks = std::min(sel_blocks, total_blocks);
    return sel_blocks * blk;
  }

  // Expected exact bytes fetched per query row for a plane/layer with `bytes_per_token`.
  uint64_t expected_selected_bytes(int64_t active_ctx, uint64_t bytes_per_token) const noexcept {
    return uint64_t(expected_selected_tokens(active_ctx)) * bytes_per_token;
  }

  // Convenience builder for a 2-bit / 3-bit pair-wise KV indexer (called by engine/model config, not core/plan/).
  static KvIndexerSpec pair_indexer(std::string label, int bits = 2, int denom = 16, int least = 64, int most = 512,
                                    int recent = 256, int min_ctx = 4096, double scan_ovh_ms = 0.0) {
    KvIndexerSpec s;
    s.name = std::move(label);
    s.bits_per_elem = bits;
    s.block_tokens = 2;
    s.min_quality_ctx = min_ctx;
    s.select_denom = denom;
    s.select_least = least;
    s.select_most = most;
    s.recent_tokens = recent;
    s.fixed_scan_overhead_ms = scan_ovh_ms;
    return s;
  }
};

// Per-visit metadata describing active sparse KV fetching state.
struct SparseKvSelectionMeta {
  int visit = -1;
  int64_t active_ctx = 0;
  int selected_blocks = 0;
  int block_tokens = 2;
  SparseKvTier tier = SparseKvTier::vram;
};

}  // namespace flyx::interfaces
