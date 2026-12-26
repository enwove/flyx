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

// Whether a configuration may run at head dim `hd`: max_warps > 8 (512 threads/block) is restricted to hd <= 128 so
// the 128-register-per-thread cap fits without heavy spilling.
inline constexpr bool attention_rows_cfg_takes_hd(AttentionRowsConfig c, int hd) {
  return (hd == 32 || hd == 64 || hd == 128 || hd == 256) && (c.max_warps <= 8 || hd <= 128);
}

// Whether a build for compute capability `cc` compiles configuration `cfg` for cache format `fmt` and head dim `hd`:
// every applicable candidate when `tune_candidates` is true (FLYX_TUNE_CANDIDATES=ON), else only configurations
// named for `(fmt, hd)` by a GPU table that `cc` runs (matching table_runs_on in kernels/common/table_reach.cuh).
inline constexpr bool attention_rows_cfg_compiled_for(int cfg, kv_storage::KvFormat fmt, int hd, int cc,
                                                      bool tune_candidates) {
  if (cfg == -1 || cfg == 0) return true;
  if (cfg < 1 || cfg > kAttentionRowsConfigCount) return false;
  if (fmt != kv_storage::KvFormat::fp8 && fmt != kv_storage::KvFormat::nvfp4) return false;
  const AttentionRowsConfig want = attention_rows_cfg_of(cfg);
  if (!attention_rows_cfg_takes_hd(want, hd)) return false;
  if (tune_candidates) return true;
  if (cc <= 0) return false;
  for (int i = 0; i < tables::kAttentionRowsCount; ++i) {
    const auto& r = tables::kAttentionRows[i];
    if (r.kv != static_cast<int>(fmt) || (r.hd != 0 && r.hd != hd)) continue;
    if (!(AttentionRowsConfig{r.max_warps, r.min_blocks, r.stages, r.rows_a_block} == want)) continue;
    if (r.sku < 0 || r.sku >= tables::kSkuCount) continue;
    const int sa = tables::kSkuArch[r.sku];
    if (sa == 0 || sa == cc || (cc == 80 && tables::bucket_runs(tables::arch_bucket(80), sa))) return true;
  }
  return false;
}

// Whether `cfg` is compiled for every applicable (kv, hd) in {fp8, nvfp4} x {32, 64, 128, 256} (skipping hd > 128
// when max_warps > 8): what backend option `rows_attention_cfg` checks so forcing a configuration never silently falls
// back to default on another cache format or head dim.
inline constexpr bool attention_rows_cfg_compiled_all(int cfg, int cc, bool tune_candidates) {
  if (cfg == -1 || cfg == 0) return true;
  if (cfg < 1 || cfg > kAttentionRowsConfigCount) return false;
  const AttentionRowsConfig want = attention_rows_cfg_of(cfg);
  constexpr kv_storage::KvFormat kFmts[] = {kv_storage::KvFormat::fp8, kv_storage::KvFormat::nvfp4};
  constexpr int kHds[] = {32, 64, 128, 256};
  for (kv_storage::KvFormat fmt : kFmts) {
    for (int hd : kHds) {
      if (!attention_rows_cfg_takes_hd(want, hd)) continue;
      if (!attention_rows_cfg_compiled_for(cfg, fmt, hd, cc, tune_candidates)) return false;
    }
  }
  return true;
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
