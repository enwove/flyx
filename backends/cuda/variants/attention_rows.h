// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "flyx/gemm_tables.inc"

namespace flyx::cuda {

struct AttentionRowsConfig {
  int max_warps, min_blocks;
};

// Zero omits the minimum block count, preserving the original single-argument launch bounds.
inline constexpr AttentionRowsConfig kAttentionRowsDefault{8, 0};

inline constexpr AttentionRowsConfig attention_rows_config(int sku, int rows) {
  for (int i = 0; i < tables::kAttentionRowsCount; ++i) {
    const auto& r = tables::kAttentionRows[i];
    if (r.sku == sku && r.lo <= rows && rows <= r.hi) return {r.max_warps, r.min_blocks};
  }
  return kAttentionRowsDefault;
}

inline constexpr bool attention_rows_one_warp(int nh, int nkv) {
  return nkv > 0 && nh >= nkv && nh % nkv == 0 && nh / nkv <= 8;
}

}  // namespace flyx::cuda
