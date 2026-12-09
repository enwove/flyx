// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared split-KV reachability, partial-workspace sizing, and linear upper-envelope quoting
// helpers shared across execution (layers.cpp), allocation (state.cpp), and load quoting (bind.cpp).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "flyx/gemm_tables.inc"

namespace flyx::cuda {

struct FlashGqaSplitConfig {
  int prefix_min = 0;
  int row_min = 0;
  int row_max = 0;
  int heads_per_block = 0;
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
      return {rule.prefix_min, rule.row_min, rule.row_max, rule.hb, rule.splits};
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

// Append band boundary widths in [1, max_rows] where split-KV partials have a slope change or cap.
inline void flash_gqa_split_append_critical_widths(int sku, int nh, int nkv, int hd, int max_rows, int max_ctx,
                                                   std::vector<int>& out) {
  if (sku < 0 || max_rows <= 0) return;
  for (const auto& rule : tables::kFlashGqaSplit) {
    if (rule.sku != sku || rule.nh != nh || rule.nkv != nkv || rule.hd != hd) continue;
    const int hi = flash_gqa_split_reachable_rows(rule, max_rows, max_ctx);
    if (hi <= 0) continue;
    out.push_back(rule.row_min);
    out.push_back(hi);
    if (hi + 1 <= max_rows) out.push_back(hi + 1);
  }
}

// Compute a linear upper envelope `fixed + w * per_row` over [1, w_max] that provably satisfies:
//   fixed + w * per_row >= align_up(raw_set_bytes(w), vmm_gran) + extra_bytes(w)
// for every integer width w in [1, w_max], including VMM granularity alignment, with exact fit at
// w_max and at the tightest concave band boundary.
// `unaligned_bytes_at(w)` returns prefill_set_bytes(w) + qsa_stage_cap + prefill_inputs_bytes(w),
// and `aligned_bytes_at(w)` returns prefill_rows_bytes(w) (which aligns prefill_set_bytes to vmm_gran).
template <class UnalignedFn, class AlignedFn>
inline void prefill_linear_upper_envelope(std::vector<int> widths, int w_max, uint64_t vmm_gran,
                                          UnalignedFn&& unaligned_bytes_at, AlignedFn&& aligned_bytes_at,
                                          uint64_t* out_fixed, uint64_t* out_row) {
  widths.push_back(w_max);
  std::sort(widths.begin(), widths.end());
  widths.erase(std::unique(widths.begin(), widths.end()), widths.end());
  widths.erase(std::remove_if(widths.begin(), widths.end(), [&](int w) { return w < 1 || w > w_max; }), widths.end());

  const uint64_t pad = vmm_gran > 1 ? vmm_gran - 1 : 0;
  // Upper-bound continuous curve u(w) = unaligned(w) + (vmm_gran - 1) >= aligned(w) everywhere.
  auto upper_at = [&](int w) -> uint64_t {
    const uint64_t u = unaligned_bytes_at(w) + pad;
    const uint64_t a = aligned_bytes_at(w);
    return u > a ? u : a;
  };

  std::vector<uint64_t> vals(widths.size());
  for (size_t i = 0; i < widths.size(); ++i) vals[i] = upper_at(widths[i]);

  const uint64_t y_max = vals.back();
  // per_row must be the real per-row slope, not a granule plateau between neighbouring widths: over a span of
  // dw rows the aligned curve can sit flat for dw up to ~granule/slope rows, faking a slope near zero (with a
  // dense every-width sweep the pair 16383/16384 collapsed per_row to 193,536 B/row and fixed absorbed ~2.9 GB).
  // Restrict slope candidates to pairs at least min_span rows from w_max, where the plateau error is at most
  // granule/min_span bytes per row (2 KiB/row at min_span 1024 against slopes of ~10^5 B/row), and round each
  // candidate up so the chord still reaches y_max. The dense sweep below then raises fixed only by the actual
  // bulge of the aligned curve above that line (about one granule per buffer, a few MB).
  const int min_span = std::min(w_max, std::max(1, std::min(1024, w_max / 2)));
  uint64_t per_row = UINT64_MAX;
  for (size_t i = 0; i + 1 < widths.size(); ++i) {
    const uint64_t dw = uint64_t(w_max - widths[i]);
    if (dw < uint64_t(min_span)) continue;
    if (y_max <= vals[i]) {
      per_row = 0;
      break;
    }
    const uint64_t slope = (y_max - vals[i] + dw - 1) / dw;
    if (slope < per_row) per_row = slope;
  }
  if (per_row == UINT64_MAX) {  // narrower than min_span: fall back to every pair
    for (size_t i = 0; i + 1 < widths.size(); ++i) {
      const uint64_t dw = uint64_t(w_max - widths[i]);
      if (y_max <= vals[i]) {
        per_row = 0;
        break;
      }
      const uint64_t slope = (y_max - vals[i] + dw - 1) / dw;
      if (slope < per_row) per_row = slope;
    }
  }
  if (per_row == UINT64_MAX) per_row = 0;

  uint64_t fixed = 0;
  for (size_t i = 0; i < widths.size(); ++i) {
    const uint64_t lin = uint64_t(widths[i]) * per_row;
    if (vals[i] > lin) fixed = std::max(fixed, vals[i] - lin);
  }
  *out_fixed = fixed;
  *out_row = per_row;
}

}  // namespace flyx::cuda
