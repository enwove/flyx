// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared split-KV reachability and partial-workspace sizing helpers shared across execution (layers.cpp)
// and allocation (state.cpp).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "flyx/gemm_tables.inc"

namespace flyx::cuda {

struct FlashGqaSplitConfig {
  int prefix_min = 0;
  int row_min = 0;
  int row_max = 0;
  int splits = 0;
};

// Exact float count for attention_split / attention_flash_gqa_split partials:
// rows * nh * splits * (hd + 2) floats (hd values + m + l per split).
inline constexpr size_t flash_gqa_split_floats(int rows, int nh, int hd, int splits) {
  return rows > 0 && nh > 0 && hd > 0 && splits > 0
             ? size_t(rows) * size_t(nh) * size_t(splits) * size_t(hd + 2)
             : size_t(0);
}

// Maximum row count inside [rule.row_min, rule.row_max] that can execute split-KV given
// pass cap `max_rows` and context cap `max_ctx` (<= 0 means unbounded context).
// A pass of `r` rows starting at `prefix` writes [prefix, prefix + r - 1] < max_ctx,
// so `prefix >= rule.prefix_min` is reachable iff `r <= max_ctx - rule.prefix_min`.
inline constexpr int flash_gqa_split_reachable_rows(const tables::FlashGqaSplitRule& rule, int max_rows, int max_ctx) {
  if (rule.splits <= 1 || max_rows < rule.row_min) return 0;
  int hi = max_rows < rule.row_max ? max_rows : rule.row_max;
  if (max_ctx > 0) {
    const int ctx_hi = max_ctx - rule.prefix_min;
    if (ctx_hi < hi) hi = ctx_hi;
  }
  return hi >= rule.row_min ? hi : 0;
}

// Runtime dispatch lookup: returns the matching band iff both row count and prefix satisfy the rule,
// and (when max_ctx > 0) the pass fits within max_ctx.
inline constexpr FlashGqaSplitConfig flash_gqa_split_config(int sku, int nh, int nkv, int hd, int rows, int prefix,
                                                            int max_ctx = 0) {
  if (sku < 0 || rows <= 0 || prefix < 0) return {};
  if (max_ctx > 0 && prefix + rows > max_ctx) return {};
  for (const auto& rule : tables::kFlashGqaSplit) {
    if (rule.sku == sku && rule.nh == nh && rule.nkv == nkv && rule.hd == hd && rule.splits > 1 &&
        rows >= rule.row_min && rows <= rule.row_max && prefix >= rule.prefix_min) {
      return {rule.prefix_min, rule.row_min, rule.row_max, rule.splits};
    }
  }
  return {};
}

// True iff at least one split-KV band can execute for this shape under (max_rows, max_ctx).
inline constexpr bool flash_gqa_split_has_reachable(int sku, int nh, int nkv, int hd, int max_rows, int max_ctx) {
  if (sku < 0) return false;
  for (const auto& rule : tables::kFlashGqaSplit) {
    if (rule.sku == sku && rule.nh == nh && rule.nkv == nkv && rule.hd == hd &&
        flash_gqa_split_reachable_rows(rule, max_rows, max_ctx) > 0) {
      return true;
    }
  }
  return false;
}

// Peak float count required across all reachable split-KV bands for (max_rows, max_ctx).
// Returns 0 when max_ctx < prefix_min (e.g. ctx = 4096 with prefix_min = 6144) or on GPUs without rules.
inline constexpr size_t flash_gqa_split_partial_floats(int sku, int nh, int nkv, int hd, int max_rows, int max_ctx,
                                                            int sub_rows = 0) {
  if (sku < 0) return 0;
  size_t need = 0;
  for (const auto& rule : tables::kFlashGqaSplit) {
    if (rule.sku == sku && rule.nh == nh && rule.nkv == nkv && rule.hd == hd) {
      const int rows = flash_gqa_split_reachable_rows(rule, max_rows, max_ctx);
      if (rows > 0) {
        const size_t floats = flash_gqa_split_floats(sub_rows > 0 ? std::min(rows, sub_rows) : rows,
                                                    nh, hd, rule.splits);
        if (floats > need) need = floats;
      }
    }
  }
  return need;
}

}  // namespace flyx::cuda
