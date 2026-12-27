// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Every CUDA kernel against the float64 reference ops (ops/ops.h).
//
//   cuda_op_test            run all checks but the sweep of the hybrid experts' split (--filter hybrid_split), exit
//                           1 on any failure (ctest runs it in parts: cuda_ops_<shard>, cuda_ops_inkling2_rounds,
//                           cuda_ops_round_seqs)
//   cuda_op_test --shard gemm|blocks|attention|models|gpt_oss|hybrid|nemochonk
//                           a part of the run, for parallel GPU slots: the parts and the long families make the run
//   cuda_op_test --filter inkling2_rounds          the long families of Inkling-2's rounds and the prefill GEMM
//                                                   (ctest's cuda_ops_inkling2_rounds)
//   cuda_op_test --filter round_seqs               the long family of one launch for a round's sequences (ctest's
//                                                   cuda_ops_round_seqs)
//   cuda_op_test --filter attention                 the attention kernels, fp8 grouped and split-KV included
//   cuda_op_test --filter ple                      hash, packed row decoding and PLE fusion
//   cuda_op_test --filter attn_res_mix              AttnRes mixes (standalone)
//   cuda_op_test --filter shortconv_res_mix_norm    fused sublayer boundaries
//   cuda_op_test --filter inkling2_rel_attn         relative attention and its K/V preparation
//   cuda_op_test --filter inkling2_moe              MoE routing, expert GEMMs and their dp4a configurations
//   cuda_op_test --filter gpt_oss                   gpt-oss's experts, attention sinks and windows, YaRN
//   cuda_op_test --filter gemma4                    Gemma 4's norms after projections, scales, GELU (tanh),
//                                                   attn_prep, per-layer inputs, clustered head and experts
//   cuda_op_test --filter moe_lora                  routed experts' adapters (Inkling-2's)
//   cuda_op_test --filter gemm_tc                   the prefill GEMM's configurations on a long prompt's passes
//   cuda_op_test --filter expert_cache              the decode expert cache against a host model of its policy
//   cuda_op_test --filter pass_gather               a prompt pass's cold experts copied in waves beside its GEMMs
//   cuda_op_test --filter head_screen               a Q8_0 head held as planes and its greedy screen
//   cuda_op_test --bits FILE [--shard S | --filter F]
//                                                   also every copy back from the device hashed into FILE
//                                                   (tools/compare_bits.py compares two runs)
//
// Inputs are random; weights and caches go through bf16 on both sides, so
// the remaining difference is float32 arithmetic (and bf16 activations in the
// tensor-core GEMM).
//
// The tests live a family a file (op_test_*.cu); main() runs them in this order.
#include <cuda.h>

#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {
void test_attention_swa();
void test_attention_rows_packed();
void test_attention_rows_configs();
void test_attention_flash_packed();
void test_attention_flash_tiles();

void expect_graph_params(const std::string& what, const std::set<void*>& kernels) {
  constexpr size_t kNodeParams = 1024;  // kGraphParamBytes (backends/cuda/backend.h)
  using ParamInfo = CUresult(CUDAAPI*)(CUfunction, size_t, size_t*, size_t*);
  void* entry = nullptr;
  cudaDriverEntryPointQueryResult found{};
  if (cudaGetDriverEntryPointByVersion("cuFuncGetParamInfo", &entry, 12040, cudaEnableDefault, &found) != cudaSuccess ||
      found != cudaDriverEntryPointSuccess) {
    cudaGetLastError();
    std::printf("  skip %s: the driver does not say a kernel's parameter bytes\n", what.c_str());
    return;
  }
  const ParamInfo info = reinterpret_cast<ParamInfo>(entry);
  size_t most = 0;
  bool known = !kernels.empty();
  for (void* kernel : kernels) {
    cudaFunction_t f = nullptr;
    CK(cudaGetFuncBySymbol(&f, kernel));
    size_t end = 0;  // where the last parameter ends
    for (size_t i = 0;; ++i) {
      size_t offset = 0, size = 0;
      if (info(reinterpret_cast<CUfunction>(f), i, &offset, &size) != CUDA_SUCCESS) break;
      end = std::max(end, offset + size);
    }
    known = known && end > 0;
    most = std::max(most, end);
  }
  const bool ok = known && most <= kNodeParams;
  std::printf("  %-4s %s: %zu kernels, %zu bytes of parameters at most (a round graph's kernel node: %zu)\n",
              ok ? "ok" : "FAIL", what.c_str(), kernels.size(), most, kNodeParams);
  g_fail += !ok;
}
}  // namespace flyx::optest

using namespace flyx::optest;

namespace {
void test_shortconv() {
  test_inkling2_shortconv();
  test_inkling2_shortconv_seqs();
  test_inkling2_accept_seqs();
  test_inkling2_shortconv_fold_seqs();
  test_inkling2_context_seqs();
}

// The relative attention's long families, which test_inkling2_rounds and test_rel_attention take.
void test_rel_rounds() {
  test_inkling2_rel_seqs();
  test_inkling2_rel_round();
  test_inkling2_rel_round_far();
}

// --filter inkling2_rel_attn, --filter shortconv_res_mix_norm: their kernels' tests, the long families among them
// (test_inkling2_rounds').
void test_rel_attention() {
  test_inkling2_rel_prep_kv_sc();
  test_inkling2_materialize_strata();
  test_inkling2_rel_attn();
  test_rel_rounds();
}

void test_sublayer_boundary() {
  test_inkling2_sublayer_fusion();
  test_inkling2_sublayer_seqs();
}

// The run's long families (docs/testing.md): no part of the run has them (ctest's parts are smoke tests, which
// quick takes), the whole run takes them after its parts, and --filter inkling2_rounds runs them alone.  A new long
// family goes into this list (or one like it), not into a part's.
void test_inkling2_rounds() {
  test_inkling2_sublayer_seqs();
  test_rel_rounds();
  test_gemm_tc_units();  // the prefill GEMM's configurations on a long prompt's passes (4096 rows of 17408 values)
}

// One launch for a round's sequences over its shapes, a long family as test_inkling2_rounds' (--filter round_seqs):
// the attention's formats, row sets and forms, the gated delta net's round at the models' heads, and a draft step's
// pick and its launches on the sequences' own state.  The run's parts keep a case a kernel (test_attention_seqs,
// test_gdn_seqs at the tiny model's heads, test_draft_pick_seqs, test_draft_step_seqs).
void test_round_seqs() {
  test_attention_seqs_shapes();
  test_gdn_seqs(GdnDims{4, 8, 128, 128, 4});           // Qwen3.5 head dims
  test_gdn_seqs(GdnDims{4, 8, 128, 128, 4, 0, true});  // Qwen4 sigmoid output gate
  test_gdn_seqs(GdnDims{2, 4, 64, 48, 4});             // a partial block of state rows
  test_gdn_seqs(GdnDims{2, 4, 32, 32, 2});             // ck 2
  // Heads of 64 values under a decay floor: at three updates k_gdp_round's dims, whose table gdn_round_seqs refuses.
  test_gdn_seqs(GdnDims{4, 4, 128, 64, 4, 0, 0, 0, 1, -1.f});
  test_draft_pick_seqs_shapes();
  test_draft_step_seqs_shapes();
}

void test_qsa_all() {
  using kv_storage::KvFormat;
  test_sparse_index();
  for (bool rotary : {false, true}) {
    test_sparse_index_wide(KvFormat::binary16, rotary);
    test_sparse_index_wide(KvFormat::fp8, rotary);
    test_sparse_index_wide(KvFormat::nvfp4, rotary);
  }
  test_sparse_index_wide(KvFormat::nvfp4, true, true);
  test_sparse_index_indirection();
  test_sparse_index_prefill_tc();
  test_qsa_dynamic_tiling();
  test_qsa_decode_tc();
  test_sparse_index_rollback_and_prec();
  test_qsa_select();
  test_qsa_score_tc_fp8();
  test_qsa_score_tc_bits();
  test_qsa_score_vec();
  test_qsa_rope_table();
  test_qsa_store_bits();
  for (bool overflow : {false, true}) {
    test_qsa_cache(KvFormat::binary16, overflow);
    test_qsa_cache(KvFormat::fp8, overflow);
    test_qsa_cache(KvFormat::nvfp4, overflow);
  }
}

void test_attention_family() {
  std::printf("attention\n");
  test_kv16_saturation();
  test_draft_ctx_kv_quantized();
  test_attn_prep_pdl_and_nvfp4();
  test_attention(256, 64, 16, 4, 16, 300, true, 1e7);   // target layer shape, verify rows
  test_attention(256, 64, 16, 4, 1, 1000, true, 1e7);   // plain decode
  test_attention(256, 64, 16, 4, 37, 50, true, 1e7);    // prefill chunk
  test_attention(256, 256, 16, 4, 16, 200, false, 1e4); // drafter block
  test_attention(128, 128, 32, 8, 16, 300, false, 1e7, 100);  // drafter block, a sliding window (z-lab's drafters)
  test_attention(32, 8, 4, 2, 16, 9, false, 1e4, 8);    // a window shorter than the block (the tiny drafter's)
  // DFlash2's block (16 query heads over 2 KV heads of 128, 8 rows) attending both ways: every row's keys on the
  // per-head kernel (fewer than 512), rows on both sides of 512 (a window of 510), every row's on the tensor cores;
  // then causal over a window of 2048, as the drafter attends, its rows' 506 to 513 keys on both sides of 512
  test_attention(128, 128, 16, 2, 8, 100, false, 1e7, 2048);
  test_attention(128, 128, 16, 2, 8, 600, false, 1e7, 510);
  test_attention(128, 128, 16, 2, 8, 3000, false, 1e7, 2048);
  test_attention(128, 128, 16, 2, 8, 505, true, 1e7, 2048);
  test_attention(32, 8, 4, 2, 5, 9, true, 1e7);         // tiny model
  test_attention(256, 64, 16, 4, 256, 3000, true, 1e7);  // prefill chunk deep in the context
  test_attention(128, 128, 8, 2, 100, 0, true, 1e4);     // first chunk, rows not a multiple of 64
  // Six and eight query heads a KV head (Qwen3.5's 27B, Qwen3's 32B): the grouped kernel with one row a block at head
  // dim 256, two at 128.
  test_attention(256, 64, 24, 4, 16, 300, true, 1e7);   // the 27B's verify rows
  test_attention(256, 64, 24, 4, 1, 5000, true, 1e7);   // the 27B's decode deep in the context
  test_attention(256, 64, 24, 4, 100, 2000, true, 1e7);  // the 27B's prefill chunk
  test_attention(128, 64, 48, 8, 9, 700, true, 1e6);     // G = 6 at head dim 128, rows not a multiple of two
  test_attention(128, 64, 64, 8, 16, 300, true, 1e6);    // G = 8
  test_attention(128, 64, 32, 2, 100, 300, true, 1e6);   // G = 16 (Muse Glimmer 1.5 global: k_flash_gqa + rows_mma)
  test_attention(256, 64, 32, 4, 3, 300, true, 1e6);     // G = 8 at head dim 256
  // Sixteen query heads a KV head at head dim 128 (Muse Glimmer 1.5 30B's global layers: 32 over 2, NoPE):
  // attention_rows_mma from 0 keys by default (k_attention_gqa<128, 16, 1> under rows_attention=cores), 4 blocks of 4
  // heads on grouped flash prefill.
  test_attention(128, 0, 32, 2, 16, 300, true, 5e5);
  test_attention(128, 0, 32, 2, 1, 1000, true, 5e5);
  test_attention(128, 0, 32, 2, 100, 200, true, 5e5);
  // Qwen4's heads (16 over 2, 256 dims): a QSA prompt pass's dense rows on tensor cores, 1 to 16 of them
  for (int rows : {1, 2, 3, 7, 15, 16}) test_attention(256, 64, 16, 2, rows, 2048, true, 1e7);
  // Two query heads a KV head (Qwen3-0.6B, 1.7B): the per-head prefill kernel, a block a head, over several key tiles.
  test_attention(128, 64, 16, 8, 37, 300, true, 1e6);
  test_attention(256, 64, 8, 4, 37, 300, true, 1e7);     // ... at head dim 256
  // Head dim 512 (Gemma 4's global layers: 32 query heads on 4 KV heads of 512, 16 on 1): a row of 16384 / nh keys or
  // more on the tensor-core rows kernel (the 3000-key decode), the others on the per-head kernel (300 and 100 keys)
  test_attention(512, 128, 32, 4, 16, 300, true, 1e6);   // the 31B's verify rows
  test_attention(512, 128, 32, 4, 1, 3000, true, 1e6);   // the 31B's decode deep in the context
  test_attention(512, 128, 16, 1, 40, 100, true, 1e6);   // the 12B's prefill rows
  test_attention(512, 128, 16, 2, 70, 200, true, 1e6);   // the 26B-A4B's prefill rows: two tensor-core blocks
  // 4 query heads on 2 KV heads of 512 (tiny_gemma4.py's E2B/E4B layers): two live heads of the rows kernel's eight
  test_attention(512, 128, 4, 2, 1, 31, true, 1e6);      // decode, on the per-head kernel
  test_attention(512, 128, 4, 2, 16, 4090, true, 1e6);   // verify rows on both sides of 16384 / nh keys
  test_attention(512, 128, 4, 2, 64, 0, true, 1e6);      // a first prefill pass, on k_flash_prefill512
  // The out projection's input at head dim 512, written by attention() where the tensor-core prefill takes the pass
  test_attention_staged(4, 2, 0);      // 4 query heads over 2 (the tiny model's), a first pass
  test_attention_staged(16, 1, 300);   // 16 over 1, past keys
  test_attention_staged(32, 4, 1000);  // 32 over 4 (the 31B's)
  // No q/k norms (Llama) in MiniCPM5-1B's layer: 16 query heads on 2 KV heads of 128, the whole head
  // rotated.  100 rows give a block three heads, which the barrier standing in for the norm's sum keeps apart.
  test_attention(128, 128, 16, 2, 16, 300, true, 5e6, 0, false);   // verify rows
  test_attention(128, 128, 16, 2, 1, 1000, true, 5e6, 0, false);   // decode
  test_attention(128, 128, 16, 2, 100, 50, true, 5e6, 0, false);   // prefill chunk
  std::printf("attention, fp8 kv cache\n");
  test_attention_fp8(256, 64, 16, 4, 16, 300, 1e7);
  test_attention_fp8(256, 64, 16, 4, 1, 3000, 1e7);
  test_attention_fp8(256, 64, 16, 4, 100, 2000, 1e7);
  test_attention_fp8(32, 8, 4, 2, 5, 9, 1e7);
  test_attention_fp8(256, 64, 24, 4, 16, 300, 1e7);
  test_attention_fp8(256, 64, 24, 4, 32, 400, 1e7);  // full historical tiles before, across and after the scale split
  test_attention_fp8(256, 64, 24, 4, 1, 3000, 1e7);
  test_attention_fp8(256, 64, 24, 4, 70, 1000, 1e7);  // G = 6, rows in several tiles of 16, the last one short
  test_attention_fp8(256, 64, 24, 4, 17, 32, 1e7);  // 17 rows at 32: window [0, 16) ends in a 1-row tile
  test_attention_fp8(128, 64, 64, 8, 9, 300, 1e6);
  test_attention_fp8(128, 64, 32, 2, 100, 300, 1e6);  // G = 16 at head dim 128: grouped flash + rows_mma
  test_attention_fp8(128, 64, 48, 8, 9, 700, 1e6);   // G = 6 at head dim 128
  test_attention_fp8(128, 64, 40, 8, 37, 300, 1e6);  // G = 5: a warp's 16 queries over four rows
  test_attention_fp8(128, 0, 32, 2, 16, 300, 5e5);   // G = 16 at head dim 128 (Muse Glimmer 1.5 30B's global layers)
  test_attention_fp8(128, 0, 32, 2, 1, 1000, 5e5);
  test_attention_fp8(128, 0, 32, 2, 100, 200, 5e5);
  test_attention_fp8(128, 64, 16, 8, 37, 300, 1e6);  // G = 2 at head dim 128 (Qwen3-0.6B, 1.7B)
  test_attention_fp8(256, 64, 8, 4, 37, 300, 1e7);   // G = 2 at head dim 256
  test_attention_fp8(256, 64, 16, 2, 7, 2048, 1e7);  // Qwen4's heads, a few dense rows of a prompt pass
  test_attention_fp8(128, 128, 16, 2, 100, 50, 5e6, false);  // MiniCPM5-1B's layer, no q/k norms: a prefill chunk
  test_attention_fp8(128, 128, 16, 2, 1, 1000, 5e6, false);  // ... decode
  std::printf("attention, nvfp4 kv cache\n");
  test_attention_nvfp4(32, 8, 4, 2, 5, 9, 1e7);             // tiny padding case (32x2 -> 48 B)
  test_attention_nvfp4(64, 64, 64, 8, 16, 300, 1e6, false); // gpt-oss global shape, no q/k norms
  test_attention_nvfp4(64, 64, 64, 8, 70, 200, 1e6, false); // gpt-oss prefill (must skip binary16 k_attn_prep_pass)
  test_attention_nvfp4(128, 0, 32, 2, 16, 300, 5e5);        // Muse Glimmer global G=16 verify
  test_attention_nvfp4(128, 0, 32, 2, 100, 200, 5e5);       // Muse Glimmer global G=16 prefill
  test_attention_nvfp4(128, 64, 32, 8, 16, 300, 1e6);       // Llama / Qwen3 128x8
  test_attention_nvfp4(128, 64, 64, 8, 9, 300, 1e6);        // Qwen3-32B G=8
  test_attention_nvfp4(128, 128, 16, 2, 100, 50, 5e6, false);  // no q/k norms prefill
  test_attention_nvfp4(256, 64, 24, 4, 16, 300, 1e7);       // Qwen3.5/3.8-27B G=6 verify
  test_attention_nvfp4(256, 64, 24, 4, 70, 400, 1e7);       // Qwen3.5/3.8-27B G=6 prefill
  for (const bool nvfp4 : {false, true})
    for (const int hd : {128, 256}) test_flash_sums_range(hd, nvfp4);
  test_attention_nvfp4(256, 64, 16, 2, 7, 500, 1e7);        // G=8 at head dim 256
  test_attention_nvfp4(256, 64, 8, 4, 37, 300, 1e7);        // G=2 at head dim 256
  // A tree round of more than 16 rows: MiniCPM5-1B's layer, then about rows_attention_from (some rows on tensor
  // cores), then four query heads a KV head.
  test_attention_tree(128, 16, 2, 300);
  test_attention_tree(128, 16, 2, 8180);
  test_attention_tree(64, 16, 4, 1000);
  test_attention_swa();
  test_attention_rows_packed();
  test_attention_rows_configs();
  test_attention_flash_packed();
  test_attention_flash_tiles();
  test_attention_seqs();
  std::printf("strata attention\n");
  test_strata(256, 24, 4, 7, 3000, 3, true);   // the 27B's shape, a round of MTP's rows, FP8 cache
  test_strata(256, 24, 4, 1, 257, 3, false);   // single-row 3-bit scan with binary16 K/V and a partial tile
  test_strata(256, 24, 4, 4, 1022, 2, true);   // 1023..1026 keys: full 32-key tiles and an unpaired final key
  test_strata(256, 24, 4, 1, 1000, 2, false);  // plain decode, 2 bits, binary16 cache
  test_strata(256, 24, 4, 3, 900, 2, false);   // a round's rows on a binary16 cache: its pairs from pageable memory too
  test_strata(128, 24, 8, 8, 2000, 2, true);   // Inkling-2's global layer, DSpark's widest round: the 2-bit CTA scan
  test_strata(256, 16, 4, 9, 700, 4, true);    // G = 4, 4 bits, rows past 8
  test_strata(128, 16, 4, 5, 500, 3, false);   // head dim 128
  test_strata(128, 16, 2, 5, 500, 2, false);   // head dim 128, G = 8
  test_strata(128, 32, 2, 16, 1000, 2, false); // Muse Glimmer 1.5's global layer (G = 16, DFlash2 16 rows)
  test_strata(128, 32, 2, 5, 500, 3, true);    // Muse Glimmer 1.5's global layer, 3 bits, FP8 cache
  test_strata(256, 16, 2, 2, 9000, 2, true);   // Qwen4-35B-A3B's MTP layer (G = 8, its copy's 2 bits): past 64 splits
  // NVFP4 K/V caches across VRAM-resident, hot-cache (k_strata_fill), pageable host gather, and Gate 4 (R=1 vs R=16):
  test_strata(128, 32, 2, 16, 500, 2, kv_storage::KvFormat::nvfp4);  // Muse Glimmer global (HD=128, G=16, DPL=4)
  test_strata(256, 24, 4, 16, 500, 3, kv_storage::KvFormat::nvfp4);  // Qwen3.8 27B (HD=256, G=6, DPL=8, compact3 too)
  test_strata(64, 8, 2, 3, 300, 2, kv_storage::KvFormat::nvfp4);     // HD=64 (DPL=2)
  test_strata(32, 4, 2, 5, 100, 3, kv_storage::KvFormat::nvfp4);     // tiny model (HD=32, DPL=1)
  test_strata(64, 8, 2, 3, 300, 3, true);      // head dim 64 (the layout's shared words)
  test_strata(32, 4, 2, 5, 100, 3, false);     // the tiny model's
  // A round whose later rows fill one split more than its first (129 keys after 128, 257 after 256): their splits are
  // shorter (96 keys, not 128), so the round's last row is not the one whose first split ends last.
  test_strata(256, 24, 4, 4, 254, 2, false);   // 255..258 keys, 2 bits: the scan a warp runs alone
  test_strata(256, 24, 4, 7, 252, 3, true);    // 253..259 keys, 3 bits: the scan several warps run together
  test_strata(256, 16, 4, 15, 114, 4, false);  // 115..129 keys: every row but the last ends past the last one's 96
  test_strata(32, 4, 2, 5, 125, 2, true);      // the tiny model's, 126..130 keys
  // The 2-bit scan of every row count, CTA-packed and a warp each: Inkling-2's global layer (G = 3), the 27B's (G = 6),
  // and Muse Glimmer 1.5's (G = 16).
  test_strata_cta2_rows(128, 24, 8, 2001);
  test_strata_cta2_rows(256, 24, 4, 1999);
  test_strata_cta2_rows(128, 32, 2, 2001);
  test_pageable_kv_ops();
  test_ring_publish();
  // Every head dim the kernels take (the backend loads no other): decode, a prefill chunk on the tensor cores, and
  // the same with an FP8 cache.
  for (int hd = 32; hd <= 256; hd += 32)
    if (attention_head_dim(hd)) {
      std::printf("attention, head dim %d\n", hd);
      test_attention(hd, hd / 2, 8, 2, 1, 300, true, 1e4);
      test_attention(hd, hd / 2, 8, 2, 37, 50, true, 1e4);
      test_attention_fp8(hd, hd / 2, 8, 2, 37, 300, 1e4);
    }
}

// --filter blocks: the block weights' tests together with decode-once's (its own GEMM and the PDL race of its shared
// staging), which the full run makes as separate calls.
void test_blocks_family() {
  test_blocks();
  test_blocks_decode_once();
  test_blocks_decode_once_pdl();
  test_blocks_decode_once_glu();
}

void test_sampling_family() {
  test_sample();
  test_penalize();
  test_wide_rows_choice();
  test_select();
  test_logprobs_rows();
  test_selector_walk_pairs();
  test_selector_tree_pairs();
  test_accept();
}

int report_result() {
  if (g_bits) std::fclose(g_bits);
  std::printf("%s (%d failures)\n", g_fail ? "FAILED" : "PASSED", g_fail);
  return g_fail ? 1 : 0;
}

void run_shard_gemm() {
  test_gemm();
  test_gemm_fp4_glu();  // the NVFP4 decode gate|up GEMM with the GLU in its epilogue
  test_gemm_round();
  test_gemm_tables_compiled();
  test_gemm_tuning_auto();
  test_quantize_nvfp4();
  test_quantize_rows_nvfp4_widths();
  test_rmsnorm_nvfp4();             // the fused norm's NVFP4 planes == rmsnorm, then quantize_rows_nvfp4
  test_gemm_w4a4(200, 384, 512);   // rows and columns not multiples of the 128 x 128 tile
  test_gemm_w4a4(256, 256, 2560);
  test_gemm_w4a4(130, 256, 384);   // K no multiple of 256: the 128-value stages
  test_gemm_glu(40, 136, 96);      // a partial tile; NVFP4 scales the slow way (K % 256 != 0)
  test_gemm_glu(200, 384, 512);    // W4A4 too
  test_gemm_glu(23, 384, 512);     // a short pass: its 128-row tiles, not the TMA pipeline's blocks of 256
  test_gemm_glu(300, 1024, 2560);
  test_draft_pick(20000, 512, true);
  test_draft_pick(200, 256, false);
  test_draft_pick(3000, 5120, false, false);  // K 5120 (the 27B's): the one-row tables past 48 KB of shared memory
  // bf16 heads of every width pick from their 1-bit copy, the exact scores' loads 4096 values a pass: one pass, a
  // short second one, two whole ones
  for (int K : {4096, 5120, 8192}) test_draft_pick(2048, K, true);
  test_draft_pick(5000, 6656, true);  // a second pass of 2560, and a wide pick's 1024 candidates
  test_draft_pick_rough(20000, 512);          // EAGLE-4's candidate head
  test_draft_pick_seqs();                     // ... of a draft step's sequences (the shapes: test_round_seqs)
  test_draft_pick_blocks();
  test_draft_pick_fp4();  // a head kept as NVFP4 planes (HeadBlock::wn)
  test_head_screen();     // a Q8_0 head held as planes of its codes (HeadBlock::screen)
  test_quantize_q8_0();
  test_fp4();
  test_gemm_f32();
}

void run_shard_blocks() {
  test_blocks();
  test_q8_0_pass();
  test_blocks_decode_once();
  test_blocks_decode_once_pdl();
  test_blocks_decode_once_glu();
  test_blocks_round_stacks();
  test_blocks_round_glu();
  test_blocks_round_side();
  test_blocks_round_group();
  test_blocks_round_group_long_k();
  test_blocks_round_wide();
  test_rmsnorm();
  test_rmsnorm_q8_inputs();
  test_round_rows_bf16();
  test_fused_producers();
  test_lora();
  test_lora_kernels();
  test_lora_packed();
  test_moe_lora();
  test_hc();
  test_hc_prefill_tma_mix();
  test_qsa_all();
  test_ple();
  test_grouped_conv();
  test_select();
  test_selector_walk_pairs();
  test_selector_tree_pairs();
  test_draft_step_seqs();  // a draft step's launches for several sequences (the shapes: test_round_seqs)
  test_stop_decide();
  test_dspine();
  test_sample();
  test_penalize();
  test_wide_rows_choice();
  test_logprobs_rows();
  test_accept();
  test_layernorm();
  test_add_bias();
  test_vact();
  test_vision_pos_embed();
  test_vision_rope_2d();
  test_vision_attention();
  test_vision_avg_pool();
  test_vision_windows();
  test_vision_interleave();
  test_embed_scatter();
  test_mrope();
}

void run_shard_attention() {
  test_attention_family();
  test_gdn(GdnDims{2, 4, 16, 16, 4, 0, true}, 7, 1e-5);
  test_gdn(GdnDims{2, 4, 16, 16, 4}, 7, 1e-5);      // tiny model
  test_gdn(GdnDims{2, 4, 64, 48, 4}, 37, 1e-5);     // several staged chunks, a partial block of state rows
  test_gdn(GdnDims{1, 2, 128, 128, 4}, 300, 1e-5);  // Qwen3.5 head dims, more rows than a conv block
  test_gdn(GdnDims{2, 2, 24, 16, 3}, 9, 1e-5);      // generic kernels (dk not a multiple of 16, ck 3)
  test_gdn(GdnDims{2, 4, 64, 48, 4}, 4, 1e-5);      // one-kernel round path: a partial block of state rows
  test_gdn(GdnDims{4, 8, 128, 128, 4}, 1, 1e-5);    // one-kernel round path, Qwen3.5 head dims: plain decoding
  test_gdn(GdnDims{4, 8, 128, 128, 4}, 2, 1e-5);    // ... an MTP round
  test_gdn(GdnDims{4, 8, 128, 128, 4}, 4, 1e-5);    // one-kernel round path, Qwen3.5 head dims
  test_gdn(GdnDims{4, 8, 128, 128, 4}, 8, 1e-5);    // one-kernel round path at its most rows
  test_gdn(GdnDims{4, 8, 128, 128, 4, 0, true}, 4, 1e-5);  // one-kernel round path, Qwen4 sigmoid output gate
  test_gdn(GdnDims{2, 4, 64, 48, 4}, 6, 1e-5);             // one-kernel round path, 6 rows, a partial block
  test_gdn(GdnDims{2, 4, 32, 32, 2}, 3, 1e-5);             // one-kernel round path, ck 2
  test_gdn_seqs(GdnDims{2, 4, 16, 16, 4});                 // tiny model (the other heads: test_round_seqs)
  // One-kernel round path at every row count (an instance each): Qwen4-35B-A3B's heads; Qwen3.8-27B's.
  for (int rows = 1; rows <= 8; ++rows) test_gdn(GdnDims{16, 32, 128, 128, 4, 0, true}, rows, 1e-5);
  test_gdn(GdnDims{16, 48, 128, 128, 4}, 8, 1e-5);
  test_gdn_fold_piece();  // gdn_fold_due's layers a launch: its rule on several GPUs, its launches on this one
  for (const bool bf16_rows : {false, true}) {
    test_gdn_conv_prep(GdnDims{2, 4, 128, 128, 4}, bf16_rows);  // Qwen3.5 head dims
    test_gdn_conv_prep(GdnDims{2, 4, 64, 48, 4}, bf16_rows);    // half the block's dims, a partial value block
    test_gdn_conv_prep(GdnDims{3, 3, 96, 64, 3}, bf16_rows);    // dk not a power of two, generic ck
  }
  test_gdn_chunk(GdnDims{1, 2, 128, 128, 4}, 300, 0, 1e-2);   // bf16 products (8 bits) into float32, as FLA's
  test_gdn_chunk(GdnDims{1, 2, 128, 128, 4}, 200, 37, 1e-2);  // a pass starting inside a chunk
  test_gdn_chunk(GdnDims{2, 4, 128, 128, 4}, 1024, 0, 1e-2);  // a prefill chunk of the real size
}

void run_shard_models() {
  test_gather_f32_rows();
  test_swiglu_vec4();
  test_inkling2_softcap();
  test_inkling2_attn_res();
  test_inkling2_loop_ctrl();
  test_inkling2_loop_control();
  test_inkling2_router_f32();
  test_inkling2_linear_f32();
  test_linear_f32_pass();
  test_shortconv();
  test_inkling2_sublayer_fusion();
  test_inkling2_rel_prep_kv_sc();
  test_inkling2_materialize_strata();
  test_inkling2_rel_attn();
  test_inkling2_rel_strata();
  test_inkling2_moe();
  test_moe_prompt_fast();
  test_moe_separate_gate_up();
  test_expert_cache();
  test_dspark();
  test_gemma4();
  test_nemotron_h();
  test_prefill_shapes();
}

void run_shard_gpt_oss() { test_gpt_oss(); }
void run_shard_hybrid() { test_hybrid_gate_up(); }

// NemoChonk's families: op_test_nemochonk_{wr,gdp,dsa,moe}.cu, a family a file.
void run_shard_nemochonk() {
  test_hc_read_write();
  test_gdp_recur();
  test_gdp_round();
  test_gdp_tree_fold();
  test_gdp_gated_norm();
  test_gdp_gated_norm_fours();
  test_gdp_prefill();
  test_gdp_chunk_extreme();
  // the decay floor at one update: the gated delta net's kernels and its one-kernel round in both forms, and
  // gdn_conv_prep's (float32 and bf16 rows, out16, all16)
  test_gdn(GdnDims{2, 4, 64, 48, 4, 0, 0, 0, 1, -1.f}, 4, 1e-5);
  test_gdn(GdnDims{4, 8, 128, 128, 4, 0, 0, 0, 1, -1.f}, 8, 1e-5);
  for (const bool bf16_rows : {false, true})
    test_gdn_conv_prep(GdnDims{2, 4, 128, 128, 4, 0, 0, 0, 1, -1.f}, bf16_rows);
  test_attention_mqa256();
  test_dsa_index();
  test_dsa_select();
  test_dsa_attention();
  test_dsa_context();
  test_linear_f32_act();
  test_moe_route_logit_bias();
  test_relu2();
  test_mlp_relu2();
  test_relu2_experts();
  test_pass_gather();
  test_moe_latent();
}
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);  // a crash keeps every line before it
  // --bits FILE (anywhere among the arguments): the hashes of every copy back from the device go to FILE.
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--bits") != 0) continue;
    g_bits = std::fopen(argv[i + 1], "w");
    if (!g_bits) {
      std::fprintf(stderr, "cuda_op_test: cannot write %s\n", argv[i + 1]);
      return 2;
    }
    for (int j = i + 2; j < argc; ++j) argv[j - 2] = argv[j];
    argc -= 2;
    break;
  }
  void (*filtered_test)() = nullptr;
  void (*shard_fn)() = nullptr;
  if (argc == 3 && std::strcmp(argv[1], "--filter") == 0) {
    if (std::strcmp(argv[2], "attention") == 0) filtered_test = test_attention_family;
    if (std::strcmp(argv[2], "attention_rows_configs") == 0) filtered_test = test_attention_rows_configs;
    if (std::strcmp(argv[2], "ple") == 0) filtered_test = test_ple;
    if (std::strcmp(argv[2], "attn_res_mix") == 0) filtered_test = test_inkling2_attn_res;
    if (std::strcmp(argv[2], "shortconv_res_mix_norm") == 0) filtered_test = test_sublayer_boundary;
    if (std::strcmp(argv[2], "inkling2_rel_attn") == 0) filtered_test = test_rel_attention;
    if (std::strcmp(argv[2], "inkling2_rounds") == 0) filtered_test = test_inkling2_rounds;
    if (std::strcmp(argv[2], "round_seqs") == 0) filtered_test = test_round_seqs;
    if (std::strcmp(argv[2], "inkling2_moe") == 0) filtered_test = test_inkling2_moe;
    if (std::strcmp(argv[2], "inkling2_loop_ctrl") == 0) filtered_test = test_inkling2_loop_ctrl;
    if (std::strcmp(argv[2], "inkling2_shortconv") == 0) filtered_test = test_shortconv;
    if (std::strcmp(argv[2], "moe_prompt_fast") == 0) filtered_test = test_moe_prompt_fast;
    if (std::strcmp(argv[2], "separate_gate_up") == 0) filtered_test = test_moe_separate_gate_up;
    if (std::strcmp(argv[2], "hybrid_split") == 0) filtered_test = sweep_hybrid_split;
    if (std::strcmp(argv[2], "hybrid_gate_up") == 0) filtered_test = test_hybrid_gate_up;
    if (std::strcmp(argv[2], "dense_cpu_mlp_exact") == 0) filtered_test = test_dense_cpu_mlp_exact;
    if (std::strcmp(argv[2], "qsa") == 0) filtered_test = test_qsa_all;
    if (std::strcmp(argv[2], "blocks") == 0) filtered_test = test_blocks_family;
    if (std::strcmp(argv[2], "blocks_round_wide") == 0) filtered_test = test_blocks_round_wide;
    if (std::strcmp(argv[2], "hc") == 0) filtered_test = test_hc;
    if (std::strcmp(argv[2], "hc_prefill") == 0) filtered_test = test_hc_prefill_tma_mix;
    if (std::strcmp(argv[2], "gpt_oss") == 0) filtered_test = test_gpt_oss;
    if (std::strcmp(argv[2], "gemma4") == 0) filtered_test = test_gemma4;
    if (std::strcmp(argv[2], "nemotron_h") == 0) filtered_test = test_nemotron_h;
    if (std::strcmp(argv[2], "lora_packed") == 0) filtered_test = test_lora_packed;
    if (std::strcmp(argv[2], "moe_lora") == 0) filtered_test = test_moe_lora;
    if (std::strcmp(argv[2], "prefill_shapes") == 0) filtered_test = test_prefill_shapes;
    if (std::strcmp(argv[2], "gemm_tc") == 0) filtered_test = test_gemm_tc_units;
    if (std::strcmp(argv[2], "sampling") == 0) filtered_test = test_sampling_family;
    if (std::strcmp(argv[2], "logprobs_rows") == 0) filtered_test = test_logprobs_rows;
    if (std::strcmp(argv[2], "dense_cpu_mlp") == 0) filtered_test = test_dense_cpu_mlp_exact;
    if (std::strcmp(argv[2], "expert_cache") == 0) filtered_test = test_expert_cache;
    if (std::strcmp(argv[2], "pass_gather") == 0) filtered_test = test_pass_gather;
    if (std::strcmp(argv[2], "head_screen") == 0) filtered_test = test_head_screen;
    if (std::strcmp(argv[2], "swiglu_vec4") == 0) filtered_test = test_swiglu_vec4;
  } else if (argc == 3 && std::strcmp(argv[1], "--shard") == 0) {
    if (std::strcmp(argv[2], "gemm") == 0) shard_fn = run_shard_gemm;
    if (std::strcmp(argv[2], "blocks") == 0) shard_fn = run_shard_blocks;
    if (std::strcmp(argv[2], "attention") == 0) shard_fn = run_shard_attention;
    if (std::strcmp(argv[2], "models") == 0) shard_fn = run_shard_models;
    if (std::strcmp(argv[2], "gpt_oss") == 0) shard_fn = run_shard_gpt_oss;
    if (std::strcmp(argv[2], "hybrid") == 0) shard_fn = run_shard_hybrid;
    if (std::strcmp(argv[2], "nemochonk") == 0) shard_fn = run_shard_nemochonk;
  }
  if (argc != 1 && !filtered_test && !shard_fn) {
    std::fprintf(stderr,
                 "usage: cuda_op_test [--bits FILE] [--shard gemm|blocks|attention|models|gpt_oss|hybrid|nemochonk] "
                 "[--filter inkling2_rounds|"
                 "round_seqs|attention|ple|attn_res_mix|shortconv_res_mix_norm|inkling2_rel_attn|inkling2_moe|"
                 "inkling2_loop_ctrl|inkling2_shortconv|moe_prompt_fast|"
                 "separate_gate_up|hybrid_gate_up|hybrid_split|qsa|blocks|blocks_round_wide|hc|hc_prefill|gpt_oss|"
                 "gemma4|nemotron_h|lora_packed|moe_lora|prefill_shapes|gemm_tc|sampling|dense_cpu_mlp_exact|"
                 "dense_cpu_mlp|expert_cache|head_screen|swiglu_vec4]\n");
    return 2;
  }
  // A nonfinite element between two matching ones must not disappear in the max-error reduction.
  const Vec finite{1., 2., 3.};
  for (double bad : {std::nan(""), std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()}) {
    const Vec invalid{1., bad, 3.};
    if (std::isfinite(relative_error(finite, invalid)) || std::isfinite(relative_error(invalid, finite)) ||
        std::isfinite(relative_error(invalid, invalid))) {
      std::printf("FAIL nonfinite values passed the reference comparison\n");
      return 1;
    }
  }
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
    std::printf("no CUDA device\n");
    return 2;
  }
  {  // scratch for every GEMM input the tests stage (prefill rows up to 1024, K up to 16384; a small filter's a round's
     // rows of up to 5120 values), the 1..16-row GEMMs' planes first and plane_gap(K) apart as a session's round set
     // holds them (test_fused_producers takes the other layout too)
    // the block GEMMs' and the attention's tests stage prompt passes in 8 bits, LoopCtrl's runs a prompt pass's GEMM,
    // gpt_oss's takes the whole of it for its passes, QSA's prompt pass stages its output in 8 bits, a round's
    // sequences stage their rows in 8 bits
    const bool small = filtered_test && filtered_test != test_attention_family && filtered_test != test_blocks_family &&
                       filtered_test != test_rel_attention && filtered_test != test_qsa_all &&
                       filtered_test != test_inkling2_loop_ctrl && filtered_test != test_gpt_oss &&
                       filtered_test != test_inkling2_rounds && filtered_test != test_round_seqs &&
                       filtered_test != test_nemotron_h && filtered_test != test_head_screen;
    const int rows = small ? 16 : 1024, width = small ? 5120 : 16384;
    const size_t bytes = scratch_bytes(rows, width, !small, false, true, true, 0);
    static Scratch sc = scratch_in(dev<unsigned char>(bytes), bytes, rows, width, !small, false, 0);
    TL.scratch = &sc;
  }
  // The tests' baseline options: the prompt-pass options that are on by default (each the same bits as its generic
  // form) off, and NVFP4 prompt passes on the 16-row kernel (moe_nvfp4=1, the rounds' bits).  A test turns an option
  // on, or names moe_nvfp4=2, against these.
  static const KernelOptions generic = [] {
    KernelOptions o;
    o.moe_q8_fast = false;
    o.prefill_proj_fuse = o.attn_rb_stage = o.attn_kv_prefetch = false;
    o.attn_full_tiles = o.attn_far_tiles = o.attn_prep_warp = o.q8_tma = false;
    o.attn_gqa_block = 0;
    o.proj_norm_q8 = o.attn_out_q8 = o.loop_ctrl_up_fuse = o.moe_group_wide = o.attn_res_lean = false;
    o.loop_ctrl_stack = false;
    o.moe_pairs_f16 = false;  // float32 pairs: the generic form (its own test checks binary16 pairs)
    o.moe_nvfp4 = 1;
    return o;
  }();
  TL.opt = &generic;
  cudaDeviceProp p{};
  cudaGetDeviceProperties(&p, 0);
  std::printf("device: %s (sm_%d%d)\n", p.name, p.major, p.minor);
#if defined(FLYX_TUNE_CANDIDATES) && !FLYX_TUNE_CANDIDATES
  std::printf("a release build (FLYX_TUNE_CANDIDATES off): the GEMM configurations no tuning table gives on this GPU "
              "are not compiled, and the tests of every configuration skip them\n");
#endif
  if (filtered_test) {
    filtered_test();
    return report_result();
  }
  if (shard_fn) {
    shard_fn();
  } else {
    run_shard_gemm();
    run_shard_blocks();
    run_shard_attention();
    run_shard_models();
    run_shard_gpt_oss();
    run_shard_hybrid();
    run_shard_nemochonk();
    test_inkling2_rounds();  // the long families
    test_round_seqs();
  }
  return report_result();
}
