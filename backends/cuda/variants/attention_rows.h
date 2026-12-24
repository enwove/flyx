// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "flyx/gemm_tables.inc"

namespace flyx::cuda {

// A launch of the rows kernel (kernels/attention_rows.cu): its warps a block at most, the blocks an SM its launch
// bounds ask (zero: none, the single-argument bounds), the stages of key tiles its copies keep in flight, and its rows
// a block at most where a KV head's query heads fit a warp's columns (as many as max_warps warps' columns hold).
// Every configuration gives a row the same bits.
struct AttentionRowsConfig {
  int max_warps, min_blocks, stages, rows;
};

inline constexpr bool operator==(const AttentionRowsConfig& a, const AttentionRowsConfig& b) {
  return a.max_warps == b.max_warps && a.min_blocks == b.min_blocks && a.stages == b.stages && a.rows == b.rows;
}

inline constexpr AttentionRowsConfig kAttentionRowsDefault{8, 0, 2, 8};
// The configurations other than the default a GPU's table may name (tools/codegen/gen_gemm_tables.py:
// ATTENTION_ROWS_CONFIGS).
inline constexpr AttentionRowsConfig kAttentionRowsConfigs[] = {{8, 1, 2, 8}, {6, 2, 2, 6}, {8, 2, 2, 8},
                                                                  {8, 0, 3, 8}, {6, 2, 2, 8}};

// The configuration table `sku` names for a round of `rows` rows (its [[attention_rows]]), else the default.
inline constexpr AttentionRowsConfig attention_rows_config(int sku, int rows) {
  for (int i = 0; i < tables::kAttentionRowsCount; ++i) {
    const auto& r = tables::kAttentionRows[i];
    if (r.sku == sku && r.lo <= rows && rows <= r.hi) return {r.max_warps, r.min_blocks, r.stages, r.rows_a_block};
  }
  return kAttentionRowsDefault;
}

inline constexpr bool attention_rows_one_warp(int nh, int nkv) {
  return nkv > 0 && nh >= nkv && nh % nkv == 0 && nh / nkv <= 8;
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
