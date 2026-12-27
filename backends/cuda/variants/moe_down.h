// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Rule matching and half-warp resolution for packed expert dp4a down projections (tables::kMoeDown).
#pragma once

#include <cstddef>

#include "flyx/gemm_tables.inc"

namespace flyx::cuda {

// Block types that use the half-warp down tile (k_moe_blocks_q8_dp4a_half, K <= 512) by default on the original
// configuration: 32-value blocks decoded without shared tables (Q4_0, Q5_0, Q8_0, IQ4_NL, NVFP4).
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool is_moe_dp4a_half_default_type(int dtype) {
  switch (dtype) {
    case FLYX_DT_GGML_Q4_0:
    case FLYX_DT_GGML_Q5_0:
    case FLYX_DT_GGML_Q8_0:
    case FLYX_DT_GGML_IQ4_NL:
    case FLYX_DT_GGML_NVFP4: return true;
    default: return false;
  }
}

struct MoeDownMatch {
  int cfg = tables::kMoeDp4aOriginal;  // FLYX_MOE_DP4A index, or -1 when half > 0
  int half = 0;                        // half-warp C in {1, 2, 4}, or 0 for full-warp
};

// First-match lookup over a MoeDownRule array for resolved SKU `sku`, block type `dtype`, pass rows `rows`, and inner
// dimension `K`.  When `allow_half` is false (e.g. moe_down_half=off), half-warp rules (r.half != 0) are skipped so
// lookup resolves to the table's full-warp rule.
inline constexpr MoeDownMatch moe_down_match_rules(const tables::MoeDownRule* rules, size_t count, int sku, int dtype,
                                                   int rows, int K, bool allow_half) {
  for (size_t i = 0; i < count; ++i) {
    const tables::MoeDownRule& r = rules[i];
    if (r.sku != sku || (r.dtype != dtype && r.dtype >= 0) || rows < r.lo || rows > r.hi) continue;
    if (K > r.k_max) continue;
    if (!allow_half && r.half != 0) continue;
    return {r.cfg, r.half};
  }
  return {-1, 0};
}

// Half-warp output-column count C in {1, 2, 4} selected by `rules` for (sku, dtype, rows, K), or 0 for full-warp.
// Returns 0 whenever K <= 0 or K > kMoeDownHalfMaxK.  When the first matching rule is full-warp original
// (cfg == kMoeDp4aOriginal, half == 0) on a default-half type (is_moe_dp4a_half_default_type), returns 2 to preserve
// the default half-warp down behavior.
inline constexpr int moe_down_half_from_rules(const tables::MoeDownRule* rules, size_t count, int sku, int dtype,
                                              int rows, int K) {
  if (K <= 0 || K > tables::kMoeDownHalfMaxK) return 0;
  const MoeDownMatch m = moe_down_match_rules(rules, count, sku, dtype, rows, K, true);
  if (m.half > 0) return m.half;
  if (m.cfg == tables::kMoeDp4aOriginal && is_moe_dp4a_half_default_type(dtype)) return 2;
  return 0;
}

// Effective half-warp C in {1, 2, 4} (or 0 for full-warp) combining option overrides (`half_opt`: -1 default, 0 off,
// 1|2|4 forced; `dp4a_forced`: whether moe_dp4a forced a compiled full-warp config; `dp4a_cfg`: the resolved
// full-warp config) with `rules`.  Single source of truth shared by launch_dp4a_q8 and host unit tests.
inline constexpr int moe_down_resolve_half(const tables::MoeDownRule* rules, size_t count, int sku, int dtype,
                                           int rows, int K, int half_opt, bool dp4a_forced, int dp4a_cfg) {
  if (K <= 0 || K > tables::kMoeDownHalfMaxK || half_opt == 0) return 0;
  if (half_opt > 0) return half_opt;
  if (dp4a_forced) return (dp4a_cfg == tables::kMoeDp4aOriginal && is_moe_dp4a_half_default_type(dtype)) ? 2 : 0;
  return moe_down_half_from_rules(rules, count, sku, dtype, rows, K);
}

}  // namespace flyx::cuda
