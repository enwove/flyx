// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure-CPU unit tests for GPU-scoped GDN/FlashGQA tuning isolation and prefix-reachable
// split-KV workspace sizing.
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "backends/cuda/variants/attention_rows.h"
#include "backends/cuda/variants/flash_gqa_split.h"
#include "backends/cuda/variants/gdn_tuning.h"
#include "backends/cuda/variants/prefill_shapes.h"

namespace {

int g_fail = 0;
int g_checks = 0;

void check(bool cond, const char* msg) {
  ++g_checks;
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_fail;
  }
}

int find_sku(const char* name) {
  for (int i = 0; i < flyx::cuda::tables::kSkuCount; ++i) {
    if (std::strcmp(flyx::cuda::tables::kSkus[i].name, name) == 0) return i;
  }
  return -1;
}

void test_non_target_gpu_isolation() {
  using namespace flyx::cuda;
  const int s_5070ti = find_sku("rtx5070ti");
  const int s_5090 = find_sku("rtx5090");
  const int s_h100 = find_sku("h100sxm");
  check(s_5070ti >= 0, "rtx5070ti SKU present in generated tables");
  check(s_5090 >= 0, "rtx5090 SKU present in generated tables");
  check(s_h100 >= 0, "h100sxm SKU present in generated tables");

  // RTX 5070 Ti gets its measured [gdn] thresholds and nv=32 [[gdn_round]] override.
  const auto t5070 = gdn_tuning(s_5070ti);
  check(t5070.round_max_rows == 3, "RTX 5070 Ti GDN round_max_rows == 3");
  check(gdn_round_max_rows(s_5070ti, 48) == 3, "RTX 5070 Ti GDN nv=48 keeps round_max_rows == 3");
  check(gdn_round_max_rows(s_5070ti, 32) == 8, "RTX 5070 Ti GDN nv=32 gets round_max_rows == 8");
  check(gdn_prep_row_step(s_5070ti, 27) == 1 && gdn_prep_row_step(s_5070ti, 28) == 2,
        "RTX 5070 Ti gdn_prep groups 2 rows from 28");
  check(gdn_gated_norm_row_step(s_5070ti, 11) == 1 && gdn_gated_norm_row_step(s_5070ti, 12) == 2,
        "RTX 5070 Ti gdn_gated_norm groups 2 rows from 12");

  // Non-target GPUs (RTX 5090, H100 SXM, unknown -1) retain exact origin/main defaults.
  for (int sku : {s_5090, s_h100, -1}) {
    const auto t = gdn_tuning(sku);
    check(t.round_max_rows == 8, "non-target GPU retains GDN fused round_max_rows == 8");
    check(t.prep_group_from == 64 && t.prep_group_step == 4, "non-target GPU retains gdn_prep 64/4 grouping");
    check(t.gated_norm_group_from == 64 && t.gated_norm_group_step == 4,
          "non-target GPU retains gdn_gated_norm 64/4 grouping");
    check(gdn_prep_row_step(sku, 28) == 1 && gdn_prep_row_step(sku, 63) == 1 && gdn_prep_row_step(sku, 64) == 4,
          "non-target GPU gdn_prep step unchanged at 28/63/64");
    check(gdn_gated_norm_row_step(sku, 12) == 1 && gdn_gated_norm_row_step(sku, 63) == 1 &&
              gdn_gated_norm_row_step(sku, 64) == 4,
          "non-target GPU gdn_gated_norm step unchanged at 12/63/64");
    // The rows kernel's default launch and the generic key splits of a round where a table names none (the RTX
    // 5090's own below).
    if (sku != s_5090) {
      for (int r = 1; r <= 16; ++r)
        check(attention_rows_config(sku, r) == kAttentionRowsDefault,
              "non-target GPU retains the default attention_rows launch");
      check(round_splits_rule(sku, 24, 4, 256) == 0, "non-target GPU names no round splits");
    }
    // split-KV disabled on non-target GPUs.
    check(!flash_gqa_split_has_reachable(sku, 24, 4, 256, 4096, 32784), "non-target GPU has no split-KV rules");
    check(flash_gqa_split_partial_floats(sku, 24, 4, 256, 4096, 32784) == 0,
          "non-target GPU reserves 0 split-KV partials");
  }

  // The RTX 5090's own launches of the rows kernel by a round's rows, and its key splits for Qwen3.8's attention (24
  // query heads over 4 K/V heads of 256 dims) alone.
  for (int r = 1; r <= 16; ++r) {
    const AttentionRowsConfig want = r <= 4    ? AttentionRowsConfig{8, 0, 3, 8}
                                     : r <= 8  ? AttentionRowsConfig{6, 2, 2, 8}
                                     : r <= 12 ? AttentionRowsConfig{6, 2, 2, 6}
                                               : AttentionRowsConfig{6, 2, 2, 8};
    check(attention_rows_config(s_5090, r) == want, "RTX 5090 takes its measured attention_rows launches");
  }
  // Existing FP8 WR=1 rules on RTX 5090 stay isolated from NVFP4 and WR=2 (G=16) shapes; RTX 5070 Ti takes its
  // measured FP8/NVFP4 WR=1 (hd=256) and WR=2 (hd=128) rules while staying isolated on unmeasured shapes.
  check(attention_rows_warps_per_row(24, 4) == 1 && attention_rows_warps_per_row(16, 2) == 1 &&
            attention_rows_warps_per_row(32, 2) == 2 && attention_rows_warps_per_row(32, 0) == 0,
        "attention_rows_warps_per_row computes WR = ceil(G / 8)");
  for (int r = 1; r <= 16; ++r) {
    check(attention_rows_config(s_5090, r, flyx::kv_storage::KvFormat::nvfp4, 2, 128) == kAttentionRowsDefault,
          "RTX 5090 FP8 WR=1 table rules do not leak to NVFP4 WR=2 (G=16) shapes");
    check(attention_rows_config(s_5090, r, flyx::kv_storage::KvFormat::fp8, 2, 128) == kAttentionRowsDefault,
          "RTX 5090 FP8 WR=1 table rules do not leak to FP8 WR=2 (G=16) shapes");
    check(attention_rows_config(s_5090, r, flyx::kv_storage::KvFormat::nvfp4, 1, 256) == kAttentionRowsDefault,
          "RTX 5090 FP8 WR=1 table rules do not leak to NVFP4 WR=1 shapes");

    const AttentionRowsConfig want_5070ti_wr1 = r <= 4    ? AttentionRowsConfig{8, 1, 2, 8}
                                                : r <= 6  ? AttentionRowsConfig{6, 2, 2, 6}
                                                : r <= 8  ? AttentionRowsConfig{8, 2, 2, 8}
                                                : r <= 12 ? AttentionRowsConfig{6, 2, 2, 6}
                                                          : AttentionRowsConfig{8, 2, 2, 8};
    const AttentionRowsConfig want_5070ti_fp8_wr2 =
        (r >= 5 && r <= 6) ? AttentionRowsConfig{6, 2, 2, 6} : kAttentionRowsDefault;
    const AttentionRowsConfig want_5070ti_nvfp4_wr2 = r <= 4   ? kAttentionRowsDefault
                                                      : r <= 6 ? AttentionRowsConfig{6, 2, 2, 6}
                                                               : AttentionRowsConfig{8, 2, 2, 8};
    check(attention_rows_config(s_5070ti, r, flyx::kv_storage::KvFormat::fp8, 1, 256) == want_5070ti_wr1,
          "RTX 5070 Ti takes its measured FP8 WR=1 attention_rows launches");
    check(attention_rows_config(s_5070ti, r, flyx::kv_storage::KvFormat::nvfp4, 1, 256) == want_5070ti_wr1,
          "RTX 5070 Ti takes its measured NVFP4 WR=1 hd=256 attention_rows launches");
    check(attention_rows_config(s_5070ti, r, flyx::kv_storage::KvFormat::fp8, 2, 128) == want_5070ti_fp8_wr2,
          "RTX 5070 Ti takes its measured FP8 WR=2 hd=128 attention_rows launches");
    check(attention_rows_config(s_5070ti, r, flyx::kv_storage::KvFormat::nvfp4, 2, 128) == want_5070ti_nvfp4_wr2,
          "RTX 5070 Ti takes its measured NVFP4 WR=2 hd=128 attention_rows launches");
    check(attention_rows_config(s_5070ti, r, flyx::kv_storage::KvFormat::nvfp4, 1, 128) == kAttentionRowsDefault &&
              attention_rows_config(s_5070ti, r, flyx::kv_storage::KvFormat::nvfp4, 2, 256) == kAttentionRowsDefault &&
              attention_rows_config(s_5070ti, r, flyx::kv_storage::KvFormat::fp8, 2, 256) == kAttentionRowsDefault,
          "RTX 5070 Ti attention_rows rules do not leak to unmeasured (kv, wr, hd) shapes");
  }
  check(attention_rows_cfg_of(0) == kAttentionRowsDefault &&
            attention_rows_cfg_of(6) == AttentionRowsConfig{16, 0, 2, 8},
        "attention_rows_cfg_of maps index 0 to default and 6 to {16, 0, 2, 8}");
  // Compile-validation contract for rows_attention_cfg: release builds (tune_candidates=false) reject any non-default
  // override that is not compiled across every applicable (kv, hd) pair (including FP8-table configs like 8w0b3s and
  // head-dim-scoped NVFP4 configs that omit hd=32/64), while FLYX_TUNE_CANDIDATES=ON accepts every named config
  // (skipping hd > 128 for max_warps > 8).
  for (int i = 1; i <= kAttentionRowsConfigCount; ++i) {
    const AttentionRowsConfig c = attention_rows_cfg_of(i);
    for (int hd : {32, 64, 128})
      check(attention_rows_cfg_takes_hd(c, hd), "every attention_rows config accepts hd <= 128");
    check(attention_rows_cfg_takes_hd(c, 256) == (c.max_warps <= 8),
          "only max_warps <= 8 attention_rows configs accept hd == 256");
    check(!attention_rows_cfg_takes_hd(c, 512) && !attention_rows_cfg_takes_hd(c, 0),
          "attention_rows_cfg_takes_hd rejects non-supported head dims");
    check(!attention_rows_cfg_compiled_all(i, 120, false),
          "release build rejects non-default rows_attention_cfg when NVFP4 is not compiled across every hd");
    check(attention_rows_cfg_compiled_all(i, 120, true),
          "FLYX_TUNE_CANDIDATES=ON accepts every named rows_attention_cfg across applicable (kv, hd)");
  }
  check(attention_rows_cfg_compiled_for(1, flyx::kv_storage::KvFormat::nvfp4, 256, 120, false) &&
            !attention_rows_cfg_compiled_for(1, flyx::kv_storage::KvFormat::nvfp4, 128, 120, false) &&
            attention_rows_cfg_compiled_for(2, flyx::kv_storage::KvFormat::nvfp4, 128, 120, false) &&
            attention_rows_cfg_compiled_for(2, flyx::kv_storage::KvFormat::nvfp4, 256, 120, false) &&
            !attention_rows_cfg_compiled_for(2, flyx::kv_storage::KvFormat::nvfp4, 64, 120, false) &&
            attention_rows_cfg_compiled_for(3, flyx::kv_storage::KvFormat::nvfp4, 128, 120, false) &&
            attention_rows_cfg_compiled_for(3, flyx::kv_storage::KvFormat::nvfp4, 256, 120, false) &&
            !attention_rows_cfg_compiled_for(3, flyx::kv_storage::KvFormat::nvfp4, 64, 120, false),
        "rtx5070ti NVFP4 attention_rows configs compile on sm_120 strictly for their named head dims");
  check(attention_rows_cfg_compiled_for(4, flyx::kv_storage::KvFormat::fp8, 128, 120, false) &&
            attention_rows_cfg_compiled_for(4, flyx::kv_storage::KvFormat::fp8, 32, 120, false) &&
            !attention_rows_cfg_compiled_for(4, flyx::kv_storage::KvFormat::nvfp4, 128, 120, false),
        "rtx5090 8w0b3s compiles on sm_120 for FP8 (wildcard hd) but not NVFP4");
  check(attention_rows_cfg_compiled_for(6, flyx::kv_storage::KvFormat::nvfp4, 128, 120, true) &&
            !attention_rows_cfg_compiled_for(6, flyx::kv_storage::KvFormat::nvfp4, 256, 120, true) &&
            !attention_rows_cfg_compiled_for(6, flyx::kv_storage::KvFormat::nvfp4, 128, 120, false),
        "16w0b2s requires FLYX_TUNE_CANDIDATES=ON and hd <= 128");
  for (int cfg : {-1, 0}) {
    check(attention_rows_cfg_compiled_all(cfg, 120, false) && attention_rows_cfg_compiled_all(cfg, 120, true),
          "auto and default rows_attention_cfg are always compiled");
  }
  check(!attention_rows_cfg_compiled_all(-2, 120, true) &&
            !attention_rows_cfg_compiled_all(kAttentionRowsConfigCount + 1, 120, true),
        "out-of-range rows_attention_cfg indices are rejected");
  check(round_splits_rule(s_5090, 24, 4, 256) == 85, "RTX 5090 splits Qwen3.8's attention rounds 85 ways");
  check(round_splits_rule(s_5070ti, 32, 2, 128) == 70 && round_splits_rule(s_5070ti, 16, 2, 256) == 70,
        "RTX 5070 Ti splits Muse (32:2 hd=128) and Qwen4 (16:2 hd=256) attention rounds 70 ways");
  check(round_splits_rule(s_5090, 16, 2, 256) == 0 && round_splits_rule(s_5090, 24, 4, 128) == 0 &&
            round_splits_rule(s_5090, 32, 2, 128) == 0 && round_splits_rule(s_5070ti, 24, 4, 256) == 0 &&
            round_splits_rule(s_h100, 32, 2, 128) == 0,
        "round splits only for the shape and GPU a table names");
}

void test_split_kv_reachability_and_quote() {
  using namespace flyx::cuda;
  const int s_5070ti = find_sku("rtx5070ti");
  constexpr int nh = 24, nkv = 4, hd = 256;

  // 1. max_ctx = 4096 (< prefix_min = 6144): split-KV is unreachable, 0 extra bytes reserved/quoted.
  for (int w : {16, 17, 256, 512, 736, 737, 1024, 2048, 4096}) {
    check(!flash_gqa_split_has_reachable(s_5070ti, nh, nkv, hd, w, 4096),
          "max_ctx=4096 reports split-KV unreachable");
    check(flash_gqa_split_partial_floats(s_5070ti, nh, nkv, hd, w, 4096) == 0,
          "max_ctx=4096 reserves 0 split-KV partials");
  }
  check(flash_gqa_split_config(s_5070ti, nh, nkv, hd, 512, 3584, 4096).splits == 0,
        "max_ctx=4096 runtime dispatch never selects split-KV");

  // 2. Partial reachability near prefix_min (max_ctx = 6200 -> at most 56 rows can start at >= 6144).
  check(flash_gqa_split_has_reachable(s_5070ti, nh, nkv, hd, 512, 6200),
        "max_ctx=6200 reaches band 1 for narrow passes");
  check(flash_gqa_split_partial_floats(s_5070ti, nh, nkv, hd, 1024, 32784, 256) ==
            flash_gqa_split_floats(256, nh, hd, 7),
        "a sub-pass can inherit either reachable reduction while its scratch holds only its own rows");
  check(flash_gqa_split_partial_floats(s_5070ti, nh, nkv, hd, 512, 6200) == flash_gqa_split_floats(56, nh, hd, 7),
        "max_ctx=6200 caps reserved partials at reachable 56 rows");
  check(flash_gqa_split_config(s_5070ti, nh, nkv, hd, 56, 6144, 6200).splits == 7,
        "max_ctx=6200 allows 56 rows at prefix 6144");
  check(flash_gqa_split_config(s_5070ti, nh, nkv, hd, 57, 6144, 6200).splits == 0,
        "max_ctx=6200 rejects 57 rows at prefix 6144 (exceeds max_ctx)");
}

}  // namespace

// A prompt-pass rule names the shape it was measured on whole: dtypes, d_rel and window included.
void test_prefill_shape_scope() {
  using namespace flyx::cuda;
  const int s_5070ti = find_sku("rtx5070ti");
  const int s_5090 = find_sku("rtx5090");
  // relative attention: FP8 cache, d_rel 16, window 1024 or the full context
  for (const int rows : {17, 561, 1 << 20}) {
    check(rel_flash_heads(s_5070ti, 24, 8, 128, true, 16, 1024, 1024, rows), "5070 Ti: FP8, d_rel 16, window 1024 matches");
    check(!rel_flash_heads(s_5070ti, 24, 8, 128, false, 16, 1024, 1024, rows), "5070 Ti: a binary16 cache does not match");
    check(!rel_flash_heads(s_5070ti, 24, 8, 128, true, 32, 1024, 1024, rows), "5070 Ti: d_rel 32 does not match");
    check(!rel_flash_heads(s_5070ti, 24, 8, 128, true, 16, 1024, 512, rows), "5070 Ti: window 512 does not match");
    check(!rel_flash_heads(s_5070ti, 24, 8, 128, true, 16, 1024, 2048, rows), "5070 Ti: window 2048 does not match");
    check(!rel_flash_heads(s_5070ti, 24, 8, 128, true, 16, 4096, 1024, rows), "5070 Ti: rel_extent 4096 does not match");
    check(!rel_flash_heads(s_5070ti, 24, 8, 128, true, 16, 512, 1024, rows), "5070 Ti: rel_extent 512 does not match");
    check(!rel_flash_heads(s_5090, 24, 8, 128, true, 16, 1024, 1024, rows), "5090: no rule");
    check(!rel_flash_heads(-1, 24, 8, 128, true, 16, 1024, 1024, rows), "no table: no rule");
  }
  for (const int rows : {17, 128, 257, 1 << 20}) {
    check(rel_flash_heads(s_5070ti, 24, 8, 128, true, 16, 1024, 0, rows), "5070 Ti: FP8, d_rel 16, full context matches");
    check(!rel_flash_heads(s_5070ti, 24, 8, 128, false, 16, 1024, 0, rows), "5070 Ti: a binary16 full context does not match");
    check(!rel_flash_heads(s_5070ti, 24, 8, 128, true, 16, 4096, 0, rows), "5070 Ti: full context with rel_extent 4096 does not match");
    check(!rel_flash_heads(s_5070ti, 24, 8, 128, true, 16, 512, 0, rows), "5070 Ti: full context with rel_extent 512 does not match");
    check(!rel_flash_heads(s_5070ti, 24, 8, 128, true, 8, 1024, 0, rows), "5070 Ti: full context with d_rel 8 does not match");
  }
  check(!rel_flash_heads(s_5070ti, 24, 8, 128, true, 16, 1024, 0, 200), "5070 Ti: full-context 129-256 rows keep grouped");
  // the router's one-launch pass: bf16 weights only
  check(route_pass_rows_a_block(s_5070ti, 128, 2304, true, 561) == 16 &&
            route_pass_rows_a_block(s_5070ti, 128, 2304, true, 1121) == 24 &&
            route_pass_rows_a_block(s_5070ti, 128, 2304, true, 2241) == 24,
        "5070 Ti: the bf16 router takes the table's rows a block");
  for (const int rows : {561, 1121, 1681, 2241, 16384}) {
    check(route_pass_rows_a_block(s_5070ti, 128, 2304, false, rows) == 0, "5070 Ti: float32 router weights: no rule");
    check(route_pass_rows_a_block(s_5090, 128, 2304, true, rows) == 0, "5090: no router rule");
  }
  check(route_pass_rows_a_block(s_5070ti, 128, 2048, true, 1024) == 0, "5070 Ti: another router k: no rule");
}

// Relative attention's block in a prompt pass, as option attn_gqa_block names the blocks (0 a head, 1 a K/V head's
// three query heads with 64 rows of each): [[rel_flash_block]] names the heads and the cache's dtype alone,
// is read from the launch's own table (none where the GPU runs the table as its architecture's, and none inherited),
// and gives way to [[rel_flash_heads]] for the passes that section names.  No rule: 1.
void test_rel_flash_block() {
  using namespace flyx::cuda;
  const int s_5070ti = find_sku("rtx5070ti"), s_5090 = find_sku("rtx5090");
  const int s_pro = find_sku("rtxpro6000"), s_pro_ws = find_sku("rtxpro6000ws"), s_5070 = find_sku("rtx5070");
  for (const bool fp8 : {false, true}) {
    for (const int rows : {17, 4096, 1 << 20, 2147483647}) {
      for (const int window : {1024, 0, 96}) {
        check(rel_flash_block(s_pro, s_pro, 24, 8, 128, fp8, 16, 1024, window, rows) == 1,
              "PRO 6000 Server Edition: the group with 64 rows of each head");
        check(rel_flash_block(s_5090, s_5090, 24, 8, 128, fp8, 16, 1024, window, rows) == 0, "5090: a head a block");
        check(rel_flash_block(s_5090, -1, 24, 8, 128, fp8, 16, 1024, window, rows) == 1,
              "the 5090's table as its architecture's: no rule");
      }
      check(rel_flash_block(s_pro, s_pro, 24, 8, 128, fp8, 8, 32, 32, rows) == 1 &&
                rel_flash_block(s_5090, s_5090, 24, 8, 128, fp8, 8, 32, 32, rows) == 0,
            "a rule holds for every d_rel, rel_extent and window");
      check(rel_flash_block(s_pro, s_pro, 6, 2, 128, fp8, 16, 1024, 1024, rows) == 1 &&
                rel_flash_block(s_5090, s_5090, 12, 4, 128, fp8, 16, 1024, 1024, rows) == 1,
            "another head shape: no rule");
      check(rel_flash_block(s_pro_ws, s_pro_ws, 24, 8, 128, fp8, 16, 1024, 1024, rows) == 1,
            "PRO 6000 Workstation Edition: the 5090's rule is not inherited through the Server Edition's table");
      check(rel_flash_block(s_5070, s_5070, 24, 8, 128, fp8, 16, 1024, 1024, rows) == 1,
            "5070: the 5090's rule (a head a block) is not inherited");
      check(rel_flash_block(-1, -1, 24, 8, 128, fp8, 16, 1024, 1024, rows) == 1, "no table: no rule");
    }
  }
  // the 5070 Ti's [[rel_flash_heads]], asked of the table the GPU runs
  check(rel_flash_block(s_5070ti, s_5070ti, 24, 8, 128, true, 16, 1024, 1024, 561) == 0 &&
            rel_flash_block(s_5070ti, -1, 24, 8, 128, true, 16, 1024, 1024, 561) == 0,
        "5070 Ti: a pass [[rel_flash_heads]] names takes a head a block");
  check(rel_flash_block(s_5070ti, s_5070ti, 24, 8, 128, true, 16, 1024, 0, 200) == 1 &&
            rel_flash_block(s_5070ti, s_5070ti, 24, 8, 128, false, 16, 1024, 1024, 561) == 1,
        "5070 Ti: a pass no section names: no rule");
}

int main() {
  test_prefill_shape_scope();
  test_rel_flash_block();
  test_non_target_gpu_isolation();
  test_split_kv_reachability_and_quote();
  std::printf("tuning_workspace_test: %s (%d checks, %d failures)\n", g_fail ? "FAILED" : "PASSED", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
