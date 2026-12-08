// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A GPU's own choices between prompt-pass kernels or shapes that give the same bits, by shape and the pass's rows
// (its table's [[rel_flash_heads]], [[route_pass]], [[prefill_tc]] and [[q8_0_tiles]]; sku: KernelOptions::tuning).
// No table, no rule: the kernel's own choice.
#pragma once

#include "flyx/gemm_tables.inc"

namespace flyx::cuda {

// Relative attention's prompt passes one query head a block (k_rel_flash_prefill) instead of a K/V head's three
// (k_rel_flash_prefill_gqa3).
inline constexpr bool rel_flash_heads(int sku, int nh, int nkv, int hd, bool sliding, int rows) {
  for (int i = 0; i < tables::kRelFlashHeadsCount; ++i) {
    const auto& r = tables::kRelFlashHeads[i];
    if (r.sku == sku && r.nh == nh && r.nkv == nkv && r.hd == hd && r.sliding == int(sliding) && r.lo <= rows &&
        rows <= r.hi)
      return true;
  }
  return false;
}

// The rows a block of the one-launch router pass (k_moe_route_pass128): 8, 16 or 24; 0: the kernel's own cuts.
inline constexpr int route_pass_rows_a_block(int sku, int experts, int k, int rows) {
  for (int i = 0; i < tables::kRoutePassCount; ++i) {
    const auto& r = tables::kRoutePass[i];
    if (r.sku == sku && r.experts == experts && r.k == k && r.lo <= rows && rows <= r.hi) return r.rows_a_block;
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

}  // namespace flyx::cuda
