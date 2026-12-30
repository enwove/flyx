// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A GPU's own choices between prompt-pass kernels or shapes that give the same bits, by shape and the pass's rows
// (its table's [[rel_flash_heads]], [[rel_flash_block]], [[route_pass]], [[prefill_tc]], [[q8_0_tiles]],
// [[q5_0_pass]], [[q4_0_pass]] and [[iq4_nl_pass]]; sku: KernelOptions::tuning).  No table, no rule: the kernel's own
// choice.  A rule names the shape it was measured on whole, dtypes and window included: any other shape (a binary16
// cache, another d_rel, rel_extent or window, float32 router weights) keeps the kernel's own.  [[rel_flash_block]]
// names the heads and the cache's dtype alone, holds for every prompt pass, and is read from the GPU's own table
// (rel_flash_block).
#pragma once

#include "flyx/prefill_tables.inc"

namespace flyx::cuda {

// Relative attention's prompt passes one query head a block (k_rel_flash_prefill) instead of a K/V head's three
// (k_rel_flash_prefill_gqa3), for a cache of one dtype (fp8: the 8-bit cache, else binary16), d_rel, the effective
// rel_extent (the bias table's rows: the work of a pass's relative bias) and the exact window (0: the full context).
inline constexpr bool rel_flash_heads(int sku, int nh, int nkv, int hd, bool fp8, int d_rel, int rel_extent, int window,
                                      int rows) {
  for (int i = 0; i < tables::kRelFlashHeadsCount; ++i) {
    const auto& r = tables::kRelFlashHeads[i];
    if (r.sku == sku && r.nh == nh && r.nkv == nkv && r.hd == hd && r.fp8 == int(fp8) && r.d_rel == d_rel &&
        r.rel_extent == rel_extent && r.window == window && r.lo <= rows && rows <= r.hi)
      return true;
  }
  return false;
}

// The block relative attention's prompt pass takes where option attn_gqa_block leaves it to the GPU's table (-1), as
// the option's values name the blocks: 0 one query head a block (k_rel_flash_prefill, k_rel_flash_prefill_hd128_fast
// with full tiles), 1 a K/V head's three query heads with 64 rows of each (k_rel_flash_prefill_gqa3, four row warps a
// head; where d_rel > 32 or the pass has 32 rows or fewer, 32 rows of each).
// A pass [[rel_flash_heads]] names: 0.  Else [[rel_flash_block]]'s for the head shape and the cache's dtype, whatever
// the pass's rows (more than 16: a prompt pass), d_rel, rel_extent and window: an entry is the measurement of the
// GPUs its table names, so it is asked of `own`, the launch's own table (options.cuh's own_table: -1, none, where
// the GPU runs `sku` as its architecture's table).  No rule: 1, the group's 64 rows of each head wherever they fit
// (else its 32).
inline constexpr int rel_flash_block(int sku, int own, int nh, int nkv, int hd, bool fp8, int d_rel, int rel_extent,
                                     int window, int rows) {
  if (rel_flash_heads(sku, nh, nkv, hd, fp8, d_rel, rel_extent, window, rows)) return 0;
  for (int i = 0; i < tables::kRelFlashBlockCount; ++i) {
    const auto& r = tables::kRelFlashBlock[i];
    if (r.sku == own && r.nh == nh && r.nkv == nkv && r.hd == hd && r.fp8 == int(fp8)) return r.attn_gqa_block;
  }
  return 1;
}

// The rows a block of the one-launch router pass (k_moe_route_pass128): 8, 16 or 24; 0: the kernel's own cuts.  For
// one weight dtype (bf16, else float32, whose stages are twice as large).
inline constexpr int route_pass_rows_a_block(int sku, int experts, int k, bool bf16, int rows) {
  for (int i = 0; i < tables::kRoutePassCount; ++i) {
    const auto& r = tables::kRoutePass[i];
    if (r.sku == sku && r.experts == experts && r.k == k && r.bf16 == int(bf16) && r.lo <= rows && rows <= r.hi)
      return r.rows_a_block;
  }
  return 0;
}

// A bf16 prompt GEMM's tensor-core configuration (kTcConfigs); -1: tc_auto_config.
inline constexpr int prefill_tc_cfg(int sku, int n, int k, int rows) {
  for (int i = 0; i < tables::kPrefillTcCount; ++i) {
    const auto& r = tables::kPrefillTc[i];
    if (r.sku == sku && r.n == n && r.k == k && r.lo <= rows && rows <= r.hi) return r.cfg;
  }
  return -1;
}

// A Q8_0 projection's prompt pass on gemm_q8_0_pass's tiles where the TMA kernel (option q8_tma) would run it.
inline constexpr bool q8_0_tiles(int sku, int n, int k, int rows) {
  for (int i = 0; i < tables::kQ8_0TilesCount; ++i) {
    const auto& r = tables::kQ8_0Tiles[i];
    if (r.sku == sku && r.n == n && r.k == k && r.lo <= rows && rows <= r.hi) return true;
  }
  return false;
}

// A Q5_0 projection's prompt pass on gemm_q8_0_pass's tiles instead of the blocks_q8 rules'.
inline constexpr bool q5_0_pass(int sku, int n, int k, int rows) {
  for (int i = 0; i < tables::kQ5_0PassCount; ++i) {
    const auto& r = tables::kQ5_0Pass[i];
    if (r.sku == sku && r.n == n && r.k == k && r.lo <= rows && rows <= r.hi) return true;
  }
  return false;
}

// A Q4_0 projection's prompt pass on gemm_q8_0_pass's tiles instead of the blocks_q8 rules'.
inline constexpr bool q4_0_pass(int sku, int n, int k, int rows) {
  for (int i = 0; i < tables::kQ4_0PassCount; ++i) {
    const auto& r = tables::kQ4_0Pass[i];
    if (r.sku == sku && r.n == n && r.k == k && r.lo <= rows && rows <= r.hi) return true;
  }
  return false;
}

// An IQ4_NL projection's prompt pass on gemm_q8_0_pass's tiles instead of the blocks_q8 rules'.
inline constexpr bool iq4_nl_pass(int sku, int n, int k, int rows) {
  for (int i = 0; i < tables::kIq4NlPassCount; ++i) {
    const auto& r = tables::kIq4NlPass[i];
    if (r.sku == sku && r.n == n && r.k == k && r.lo <= rows && rows <= r.hi) return true;
  }
  return false;
}

}  // namespace flyx::cuda
