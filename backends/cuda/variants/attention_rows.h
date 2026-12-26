// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <iterator>

#include "flyx/gemm_tables.inc"
#include "flyx/kv_storage.h"

namespace flyx::cuda {

// A launch of the rows kernel (kernels/attention_rows.cu): its warps a block at most, the blocks an SM its launch
// bounds ask (zero: none, the single-argument bounds), the stages of key tiles its copies keep in flight, and its rows
// a block at most where a KV head's query heads fit a warp's columns (as many as max_warps warps' columns hold; where
// WR = ceil(G / 8) > 1, min(rows, max_warps / WR) rows a block).
// Every configuration gives a row the same bits.
struct AttentionRowsConfig {
  int max_warps, min_blocks, stages, rows;
};

inline constexpr bool operator==(const AttentionRowsConfig& a, const AttentionRowsConfig& b) {
  return a.max_warps == b.max_warps && a.min_blocks == b.min_blocks && a.stages == b.stages && a.rows == b.rows;
}

inline constexpr AttentionRowsConfig kAttentionRowsDefault{8, 0, 2, 8};
// The configurations other than the default a GPU's table may name (tools/codegen/gen_gemm_tables.py:
// ATTENTION_ROWS_CONFIGS).  Configurations with max_warps > 8 (512 threads/block, e.g. 8 rows/block at G = 16)
// compile only for head dims <= 128 so the 128-register-per-thread cap fits without heavy spilling.
inline constexpr AttentionRowsConfig kAttentionRowsConfigs[] = {
    {8, 1, 2, 8},  {6, 2, 2, 6},  {8, 2, 2, 8},  {8, 0, 3, 8},  {6, 2, 2, 8},
    {16, 0, 2, 8}, {16, 1, 2, 8}, {16, 0, 3, 8}, {16, 1, 3, 8},
};
inline constexpr int kAttentionRowsConfigCount = static_cast<int>(std::size(kAttentionRowsConfigs));
// Short option names matching kAttentionRowsConfigs[0..] (option rows_attention_cfg: "auto" = -1, "default" = 0,
// kAttentionRowsConfigNames[i] = i + 1).
inline constexpr const char* kAttentionRowsConfigNames[] = {
    "8w1b2s", "6w2b2s6r", "8w2b2s", "8w0b3s", "6w2b2s8r", "16w0b2s", "16w1b2s", "16w0b3s", "16w1b3s",
};
static_assert(static_cast<int>(std::size(kAttentionRowsConfigNames)) == kAttentionRowsConfigCount,
              "every AttentionRowsConfig has a name");

inline constexpr AttentionRowsConfig attention_rows_cfg_of(int cfg) {
  return cfg >= 1 && cfg <= kAttentionRowsConfigCount ? kAttentionRowsConfigs[cfg - 1] : kAttentionRowsDefault;
}

inline constexpr int attention_rows_warps_per_row(int nh, int nkv) {
  return nkv > 0 && nh >= nkv && nh % nkv == 0 ? (nh / nkv + 7) / 8 : 0;
}

inline constexpr bool attention_rows_one_warp(int nh, int nkv) {
  return attention_rows_warps_per_row(nh, nkv) == 1;
}

// The configuration table `sku` names for a round of `rows` rows on cache format `kv` (fp8 or nvfp4),
// `warps_a_row` = ceil((nh / nkv) / 8) (1 or 2), and head dim `hd` (0 matches wildcard rules only),
// else the default.
inline constexpr AttentionRowsConfig attention_rows_config(
    int sku, int rows, kv_storage::KvFormat kv = kv_storage::KvFormat::fp8, int warps_a_row = 1, int hd = 0) {
  const int kv_id = static_cast<int>(kv);
  for (int i = 0; i < tables::kAttentionRowsCount; ++i) {
    const auto& r = tables::kAttentionRows[i];
    if (r.sku == sku && r.kv == kv_id && r.warps_a_row == warps_a_row && (r.hd == 0 || r.hd == hd) &&
        r.lo <= rows && rows <= r.hi)
      return {r.max_warps, r.min_blocks, r.stages, r.rows_a_block};
  }
  return kAttentionRowsDefault;
}

// The key splits of a round's attention table `sku` names for heads of this shape (its [[round_splits]]), 0 where it
// names none.
inline constexpr int round_splits_rule(int sku, int nh, int nkv, int hd) {
  for (int i = 0; i < tables::kRoundSplitsRuleCount; ++i) {
    const auto& r = tables::kRoundSplitsRules[i];
    if (r.sku == sku && r.nh == nh && r.nkv == nkv && r.hd == hd) return r.splits;
  }
  return 0;
}

// Whether every count of key splits the tables name for a round's attention at head dims up to `hd` is `least` or
// more.
inline constexpr bool round_splits_rules_at_least(int hd, int least) {
  for (int i = 0; i < tables::kRoundSplitsRuleCount; ++i) {
    const auto& r = tables::kRoundSplitsRules[i];
    if (r.hd <= hd && r.splits < least) return false;
  }
  return true;
}

}  // namespace flyx::cuda
