// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// GPU-scoped GDN decode/prefill switch thresholds from the generated tuning tables.
// GPUs without an explicit [gdn] entry retain the exact baseline defaults (round_max_rows = 8,
// 4-row grouping from 64 rows in gdn_prep and gdn_gated_norm).
#pragma once

#include "flyx/gemm_tables.inc"

namespace flyx::cuda {

struct GdnTuning {
  int round_max_rows;
  int prep_group_from;
  int prep_group_step;
  int gated_norm_group_from;
  int gated_norm_group_step;
};

inline constexpr GdnTuning kGdnTuningDefault{8, 64, 4, 64, 4};

inline constexpr GdnTuning gdn_tuning(int sku) {
  if (sku >= 0) {
    for (int i = 0; i < tables::kGdnRuleCount; ++i) {
      const auto& rule = tables::kGdnRules[i];
      if (rule.sku == sku) {
        return {rule.round_max_rows, rule.prep_group_from, rule.prep_group_step, rule.gated_norm_group_from,
                rule.gated_norm_group_step};
      }
    }
  }
  return kGdnTuningDefault;
}

inline constexpr int gdn_round_max_rows(int sku, int nv) {
  if (sku >= 0) {
    for (int i = 0; i < tables::kGdnRoundRuleCount; ++i) {
      const auto& rule = tables::kGdnRoundRules[i];
      if (rule.sku == sku && rule.nv == nv) return rule.round_max_rows;
    }
  }
  return gdn_tuning(sku).round_max_rows;
}

inline constexpr int gdn_prep_row_step(int sku, int rows) {
  const auto cfg = gdn_tuning(sku);
  return rows >= cfg.prep_group_from ? cfg.prep_group_step : 1;
}

inline constexpr int gdn_gated_norm_row_step(int sku, int rows) {
  const auto cfg = gdn_tuning(sku);
  return rows >= cfg.gated_norm_group_from ? cfg.gated_norm_group_step : 1;
}

}  // namespace flyx::cuda
