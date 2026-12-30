// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure-CPU unit tests for bench/microbench/tune_files.{h,cpp}: per-layer engine stacking (GGUF and .flyx),
// mixed-dtype contiguous runs, standalone DFlash2 NVFP4 drafters, drafters as published, non-GEMM filtering, and CLI
// shape parsing.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <tuple>
#include <vector>

#include "bench/microbench/tune_files.h"
#include "flyx/backend_abi.h"
#include "nlohmann/json.hpp"
#include "tests/common/check.h"
#include "tests/core/modelfile/write_flyx.h"

namespace {

using flyx::bench::FileMatrix;
using flyx::bench::file_matrices;
using flyx::bench::matrix_role_label;
using flyx::bench::parse_gemm_shape_arg;
using flyx::test::check;

// Minimal GGUF v3 binary writer (tokenizer-less or drafter GGUFs; tensors store zeroed payload of exact byte size).
struct GgufTensorSpec {
  std::string name;
  uint32_t ggml_type;
  int64_t N, K;  // logical [N, K]; written to GGUF in GGML ne order [K, N]
  uint64_t nbytes;
};

constexpr uint32_t kGgmlF32 = 0;
constexpr uint32_t kGgmlQ8_0 = 8;
constexpr uint32_t kGgmlQ4_K = 12;
constexpr uint32_t kGgmlIQ3_XXS = 18;
constexpr uint32_t kGgmlBF16 = 30;
constexpr uint32_t kGgmlNVFP4 = 40;

uint64_t ggml_2d_bytes(uint32_t ggml_type, int64_t N, int64_t K) {
  switch (ggml_type) {
    case kGgmlF32: return uint64_t(N) * uint64_t(K) * 4;
    case kGgmlBF16: return uint64_t(N) * uint64_t(K) * 2;
    case kGgmlQ8_0: return uint64_t(N) * (uint64_t(K) / 32) * 34;
    case kGgmlQ4_K: return uint64_t(N) * (uint64_t(K) / 256) * 144;
    case kGgmlIQ3_XXS: return uint64_t(N) * (uint64_t(K) / 256) * 98;
    case kGgmlNVFP4: return uint64_t(N) * (uint64_t(K) / 64) * 36;
    default: return 0;
  }
}

void append_bytes(std::string* buf, const void* p, size_t n) {
  buf->append(static_cast<const char*>(p), n);
}
template <class T>
void append_val(std::string* buf, T v) {
  append_bytes(buf, &v, sizeof(T));
}
void append_str(std::string* buf, const std::string& s) {
  append_val<uint64_t>(buf, uint64_t(s.size()));
  buf->append(s);
}

std::string build_gguf(const std::string& arch, const std::vector<std::pair<std::string, bool>>& bool_kvs,
                       const std::vector<GgufTensorSpec>& tensors) {
  std::string out;
  out.append("GGUF", 4);
  append_val<uint32_t>(&out, 3u);                                  // version 3
  append_val<uint64_t>(&out, uint64_t(tensors.size()));            // tensor count
  append_val<uint64_t>(&out, uint64_t(2 + bool_kvs.size()));       // kv count
  append_str(&out, "general.architecture");
  append_val<uint32_t>(&out, 8u);  // string
  append_str(&out, arch);
  append_str(&out, "general.quantization_version");
  append_val<uint32_t>(&out, 4u);  // uint32
  append_val<uint32_t>(&out, 2u);
  for (const auto& [k, v] : bool_kvs) {
    append_str(&out, k);
    append_val<uint32_t>(&out, 7u);  // bool
    append_val<uint8_t>(&out, v ? 1u : 0u);
  }
  uint64_t offset = 0;
  auto align32 = [](uint64_t x) { return (x + 31u) & ~uint64_t(31u); };
  for (const GgufTensorSpec& t : tensors) {
    append_str(&out, t.name);
    append_val<uint32_t>(&out, 2u);  // 2-D
    append_val<uint64_t>(&out, uint64_t(t.K));
    append_val<uint64_t>(&out, uint64_t(t.N));
    append_val<uint32_t>(&out, t.ggml_type);
    append_val<uint64_t>(&out, offset);
    offset = align32(offset + t.nbytes);
  }
  const size_t data_start = size_t(align32(out.size()));
  out.resize(data_start + size_t(offset), '\0');
  return out;
}

GgufTensorSpec make_gguf_t(const std::string& name, uint32_t ggml_type, int64_t N, int64_t K) {
  return {name, ggml_type, N, K, ggml_2d_bytes(ggml_type, N, K)};
}

using ShapeTriple = std::tuple<int, int, int>;

int count_triple(const std::vector<FileMatrix>& ms, int dtype, int N, int K) {
  int n = 0;
  for (const FileMatrix& m : ms)
    if (m.dtype == dtype && m.N == N && m.K == K) ++n;
  return n;
}

void test_gguf_separate_gate_and_mlp_stacking(const std::filesystem::path& dir) {
  const std::string path = (dir / "muse_like.gguf").string();
  // Two layers: layer 0 uniform Q4_K (full 4-way attn stack + gate|up), layer 1 mixed Q4_K + IQ3_XXS.
  const std::vector<GgufTensorSpec> ts = {
      make_gguf_t("token_embd.weight", kGgmlQ4_K, 1024, 256),
      make_gguf_t("output.weight", kGgmlQ8_0, 1024, 256),
      make_gguf_t("blk.0.attn_q.weight", kGgmlQ4_K, 128, 256),
      make_gguf_t("blk.0.attn_gate.weight", kGgmlQ4_K, 128, 256),
      make_gguf_t("blk.0.attn_k.weight", kGgmlQ4_K, 32, 256),
      make_gguf_t("blk.0.attn_v.weight", kGgmlQ4_K, 32, 256),
      make_gguf_t("blk.0.attn_output.weight", kGgmlQ4_K, 256, 256),
      make_gguf_t("blk.0.ffn_gate.weight", kGgmlQ4_K, 512, 256),
      make_gguf_t("blk.0.ffn_up.weight", kGgmlQ4_K, 512, 256),
      make_gguf_t("blk.0.ffn_down.weight", kGgmlQ4_K, 256, 512),
      // Mixed quant layer (Muse Glimmer UD-IQ2_M / UD-IQ3_XXS pattern): q/k/v Q4_K merge into one 192x256 run and
      // attn_gate IQ3_XXS is a single 128x256 run; gate IQ3_XXS, up Q4_K (must stay separate runs).
      make_gguf_t("blk.1.attn_q.weight", kGgmlQ4_K, 128, 256),
      make_gguf_t("blk.1.attn_gate.weight", kGgmlIQ3_XXS, 128, 256),
      make_gguf_t("blk.1.attn_k.weight", kGgmlQ4_K, 32, 256),
      make_gguf_t("blk.1.attn_v.weight", kGgmlQ4_K, 32, 256),
      make_gguf_t("blk.1.ffn_gate.weight", kGgmlIQ3_XXS, 512, 256),
      make_gguf_t("blk.1.ffn_up.weight", kGgmlQ4_K, 512, 256),
  };
  check(flyx::testing::write_file(path, build_gguf("muse-glimmer", {}, ts)), "write muse_like.gguf");
  std::vector<FileMatrix> ms;
  std::string err;
  const bool ok = file_matrices(path, &ms, &err);
  check(ok, "file_matrices(muse_like.gguf): " + err);
  // Untied embedding skipped; output head kept.
  check(count_triple(ms, FLYX_DT_GGML_Q4_K, 1024, 256) == 1, "only blk.0 ffn_gate+up is 1024x256 Q4_K (not embd)");
  check(count_triple(ms, FLYX_DT_GGML_Q8_0, 1024, 256) == 1, "output.weight kept");
  // Layer 0 stacked shapes: attn q|k|v|gate = 320x256, ffn gate|up = 1024x256.
  check(count_triple(ms, FLYX_DT_GGML_Q4_K, 320, 256) == 1, "layer 0 attn_q+k+v+gate stacked to 320x256");
  check(count_triple(ms, FLYX_DT_GGML_Q4_K, 256, 256) == 1, "layer 0 attn_output unstacked 256x256");
  check(count_triple(ms, FLYX_DT_GGML_Q4_K, 256, 512) == 1, "layer 0 ffn_down unstacked 256x512");
  // Layer 1 mixed runs: Q4_K 192x256 (q+k+v merged) + IQ3_XXS 128x256 (gate); gate/up separate runs.
  check(count_triple(ms, FLYX_DT_GGML_Q4_K, 192, 256) == 1, "layer 1 attn_q+k+v merged run 192x256 Q4_K");
  check(count_triple(ms, FLYX_DT_GGML_IQ3_XXS, 128, 256) == 1, "layer 1 attn_gate run 128x256 IQ3_XXS");
  check(count_triple(ms, FLYX_DT_GGML_IQ3_XXS, 512, 256) == 1, "layer 1 ffn_gate kept as IQ3_XXS run");
  check(count_triple(ms, FLYX_DT_GGML_Q4_K, 512, 256) == 1, "layer 1 ffn_up kept as Q4_K run");
  check(ms.size() == 9, "exact matrix count for muse_like.gguf");
}

void test_gguf_gdn_qwen4_and_rel_attn(const std::filesystem::path& dir) {
  const std::string path = (dir / "hybrid_like.gguf").string();
  const std::vector<GgufTensorSpec> ts = {
      // Layer 0: GDN block-majority with F32 beta/alpha -> Q4_K (qkv+z) + Q8_0 (b+a); conv1d skipped.
      make_gguf_t("blk.0.attn_qkv.weight", kGgmlQ4_K, 256, 256),
      make_gguf_t("blk.0.attn_gate.weight", kGgmlQ4_K, 128, 256),
      make_gguf_t("blk.0.ssm_beta.weight", kGgmlF32, 16, 256),
      make_gguf_t("blk.0.ssm_alpha.weight", kGgmlF32, 16, 256),
      make_gguf_t("blk.0.ssm_conv1d.weight", kGgmlF32, 256, 4),
      make_gguf_t("blk.0.ffn_gate_shexp.weight", kGgmlQ8_0, 64, 256),
      make_gguf_t("blk.0.ffn_up_shexp.weight", kGgmlQ8_0, 64, 256),
      make_gguf_t("blk.0.ffn_gate_inp_shexp.weight", kGgmlF32, 1, 256),
      // Layer 1: GDN NVFP4-majority with BF16 beta/alpha -> single NVFP4 stack (416x256).
      make_gguf_t("blk.1.attn_qkv.weight", kGgmlNVFP4, 256, 256),
      make_gguf_t("blk.1.attn_gate.weight", kGgmlNVFP4, 128, 256),
      make_gguf_t("blk.1.ssm_beta.weight", kGgmlBF16, 16, 256),
      make_gguf_t("blk.1.ssm_alpha.weight", kGgmlBF16, 16, 256),
      // Layer 2: Relative attention (attn_rel present) -> q|gate|rel stacked, k and v separate; indexer q|k stacked.
      make_gguf_t("blk.2.attn_q.weight", kGgmlQ8_0, 128, 256),
      make_gguf_t("blk.2.attn_gate.weight", kGgmlQ8_0, 128, 256),
      make_gguf_t("blk.2.attn_rel.weight", kGgmlQ8_0, 64, 256),
      make_gguf_t("blk.2.attn_k.weight", kGgmlQ8_0, 32, 256),
      make_gguf_t("blk.2.attn_v.weight", kGgmlQ8_0, 32, 256),
      make_gguf_t("blk.2.indexer.q_proj.weight", kGgmlQ8_0, 64, 256),
      make_gguf_t("blk.2.indexer.k_proj.weight", kGgmlQ8_0, 32, 256),
      make_gguf_t("blk.2.hc_attn_down.weight", kGgmlQ8_0, 32, 256),
      make_gguf_t("blk.2.hc_attn_inject.weight", kGgmlQ8_0, 4, 256),
  };
  check(flyx::testing::write_file(path, build_gguf("qwen4exp", {}, ts)), "write hybrid_like.gguf");
  std::vector<FileMatrix> ms;
  std::string err;
  const bool ok = file_matrices(path, &ms, &err);
  check(ok, "file_matrices(hybrid_like.gguf): " + err);
  check(count_triple(ms, FLYX_DT_GGML_Q4_K, 384, 256) == 1, "GDN block qkv+z stacked to 384x256 Q4_K");
  check(count_triple(ms, FLYX_DT_GGML_Q8_0, 32, 256) == 3,
        "GDN b+a quantized to 32x256 Q8_0 plus rel_attn separate k and v (32x256 each)");
  check(count_triple(ms, FLYX_DT_GGML_Q8_0, 128, 256) == 1, "shared expert gate+up stacked to 128x256 Q8_0");
  check(count_triple(ms, FLYX_DT_F32, 256, 4) == 0, "ssm_conv1d skipped");
  check(count_triple(ms, FLYX_DT_F32, 1, 256) == 0, "ffn_gate_inp_shexp skipped");
  check(count_triple(ms, FLYX_DT_GGML_NVFP4, 416, 256) == 1, "GDN NVFP4-majority qkv+z+b+a stacked to 416x256");
  check(count_triple(ms, FLYX_DT_GGML_Q8_0, 320, 256) == 1, "rel_attn q+gate+rel stacked to 320x256 Q8_0");
  check(count_triple(ms, FLYX_DT_GGML_Q8_0, 96, 256) == 1, "indexer q+k stacked to 96x256 Q8_0");
  check(count_triple(ms, FLYX_DT_GGML_Q8_0, 36, 256) == 1, "hc_attn down+inject stacked to 36x256 Q8_0");
  check(ms.size() == 9, "exact matrix count for hybrid_like.gguf");
}

void test_standalone_dflash_nvfp4_gguf(const std::filesystem::path& dir) {
  const std::string path = (dir / "dflash_nvfp4.gguf").string();
  const std::vector<GgufTensorSpec> ts = {
      make_gguf_t("fc.weight", kGgmlNVFP4, 256, 1280),
      make_gguf_t("selector_hidden.weight", kGgmlBF16, 64, 256),
      make_gguf_t("selector_predecessor.weight", kGgmlBF16, 1024, 64),
      make_gguf_t("selector_successor.weight", kGgmlBF16, 1024, 64),
      make_gguf_t("blk.0.attn_q.weight", kGgmlNVFP4, 256, 256),
      make_gguf_t("blk.0.attn_k.weight", kGgmlNVFP4, 64, 256),
      make_gguf_t("blk.0.attn_v.weight", kGgmlNVFP4, 64, 256),
      make_gguf_t("blk.0.attn_output.weight", kGgmlNVFP4, 256, 256),
      make_gguf_t("blk.0.ffn_gate.weight", kGgmlNVFP4, 512, 256),
      make_gguf_t("blk.0.ffn_up.weight", kGgmlNVFP4, 512, 256),
      make_gguf_t("blk.0.ffn_down.weight", kGgmlNVFP4, 256, 512),
      make_gguf_t("blk.1.attn_q.weight", kGgmlNVFP4, 256, 256),
      make_gguf_t("blk.1.attn_k.weight", kGgmlNVFP4, 64, 256),
      make_gguf_t("blk.1.attn_v.weight", kGgmlNVFP4, 64, 256),
      make_gguf_t("blk.1.attn_output.weight", kGgmlNVFP4, 256, 256),
      make_gguf_t("blk.1.ffn_gate.weight", kGgmlNVFP4, 512, 256),
      make_gguf_t("blk.1.ffn_up.weight", kGgmlNVFP4, 512, 256),
      make_gguf_t("blk.1.ffn_down.weight", kGgmlNVFP4, 256, 512),
  };
  check(flyx::testing::write_file(path, build_gguf("dflash", {}, ts)), "write dflash_nvfp4.gguf");
  std::vector<FileMatrix> ms;
  std::string err;
  const bool ok = file_matrices(path, &ms, &err);
  check(ok, "standalone dflash GGUF opens cleanly: " + err);
  check(count_triple(ms, FLYX_DT_GGML_NVFP4, 384, 256) == 2, "2 layers of DFlash attn q+k+v (384x256 NVFP4)");
  check(count_triple(ms, FLYX_DT_GGML_NVFP4, 1024, 256) == 2, "2 layers of DFlash ffn gate+up (1024x256 NVFP4)");
  check(count_triple(ms, FLYX_DT_GGML_NVFP4, 256, 256) == 3,
        "2x attn_output (256x256) + 1x cross-layer dflash_ctx_kv (2*(64+64)=256x256)");
  check(count_triple(ms, FLYX_DT_GGML_NVFP4, 256, 512) == 2, "2 layers of ffn_down (256x512 NVFP4)");
  check(count_triple(ms, FLYX_DT_GGML_NVFP4, 256, 1280) == 1, "fc.weight (256x1280 NVFP4)");
  check(count_triple(ms, FLYX_DT_BF16, 64, 256) == 1, "selector_hidden.weight (64x256 BF16)");
  check(count_triple(ms, FLYX_DT_BF16, 1024, 64) == 0, "selector codebooks skipped");
  bool saw_ctx = false;
  for (const FileMatrix& m : ms)
    if (m.name == "dflash_ctx_kv" && m.dtype == FLYX_DT_GGML_NVFP4 && m.N == 256 && m.K == 256) saw_ctx = true;
  check(saw_ctx, "dflash_ctx_kv cross-layer stack emitted");
  check(ms.size() == 11, "exact matrix count for dflash_nvfp4.gguf");

  // DSpark (dflash.has_markov_context = true): no cross-layer dflash_ctx_kv, markov_w1 skipped, attn_k_ctx+v_ctx stacked.
  const std::string dspark_path = (dir / "dspark_nvfp4.gguf").string();
  const std::vector<GgufTensorSpec> dspark_ts = {
      make_gguf_t("fc.weight", kGgmlNVFP4, 256, 1280),
      make_gguf_t("markov_w1.weight", kGgmlBF16, 256, 256),
      make_gguf_t("blk.0.attn_q.weight", kGgmlNVFP4, 256, 256),
      make_gguf_t("blk.0.attn_k.weight", kGgmlNVFP4, 64, 256),
      make_gguf_t("blk.0.attn_v.weight", kGgmlNVFP4, 64, 256),
      make_gguf_t("blk.0.attn_k_ctx.weight", kGgmlNVFP4, 64, 256),
      make_gguf_t("blk.0.attn_v_ctx.weight", kGgmlNVFP4, 64, 256),
      make_gguf_t("blk.0.attn_output.weight", kGgmlNVFP4, 256, 256),
  };
  check(flyx::testing::write_file(dspark_path, build_gguf("dflash", {{"dflash.has_markov_context", true}}, dspark_ts)),
        "write dspark_nvfp4.gguf");
  std::vector<FileMatrix> dms;
  std::string derr;
  const bool dok = file_matrices(dspark_path, &dms, &derr);
  check(dok, "standalone dspark GGUF opens cleanly: " + derr);
  check(count_triple(dms, FLYX_DT_GGML_NVFP4, 384, 256) == 1, "DSpark attn q+k+v stacked to 384x256");
  check(count_triple(dms, FLYX_DT_GGML_NVFP4, 128, 256) == 1, "DSpark attn_k_ctx+v_ctx stacked to 128x256");
  check(count_triple(dms, FLYX_DT_GGML_NVFP4, 256, 256) == 1, "DSpark attn_output only (no dflash_ctx_kv)");
  check(count_triple(dms, FLYX_DT_GGML_NVFP4, 256, 1280) == 1, "DSpark fc.weight kept");
  check(count_triple(dms, FLYX_DT_BF16, 256, 256) == 0, "DSpark markov_w1.weight skipped");
  check(dms.size() == 4, "exact matrix count for dspark_nvfp4.gguf");
}

void test_flyx_nvfp4_and_tied_head(const std::filesystem::path& dir) {
  const std::string path = (dir / "nvfp4_model.flyx").string();
  nlohmann::json tensors = nlohmann::json::object();
  uint64_t off = 0;
  auto add = [&](const std::string& name, const std::string& dtype, std::vector<int64_t> shape, uint64_t nbytes) {
    tensors[name] = {{"dtype", dtype}, {"shape", shape}, {"offset", off}, {"nbytes", nbytes}};
    off += nbytes;
  };
  // ModelOpt NVFP4 tensors with .scale (f8e4m3) and .scale2 (f32), plus tied target.embed (no target.lm_head).
  auto add_nvfp4 = [&](const std::string& name, int64_t N, int64_t K) {
    add(name, "nvfp4", {N, K}, uint64_t(N * K / 2));
    add(name + ".scale", "f8e4m3", {N, K / 16}, uint64_t(N * K / 16));
    add(name + ".scale2", "f32", {1}, 4);
  };
  add("target.embed", "bf16", {1024, 256}, 1024 * 256 * 2);
  add_nvfp4("target.L0.attn.q", 128, 256);
  add_nvfp4("target.L0.attn.k", 32, 256);
  add_nvfp4("target.L0.attn.v", 32, 256);
  add_nvfp4("target.L0.attn.o", 256, 128);
  add_nvfp4("target.L0.mlp.gate", 512, 256);
  add_nvfp4("target.L0.mlp.up", 512, 256);
  add_nvfp4("target.L0.mlp.down", 256, 512);
  const nlohmann::json hdr = {{"arch", "qwen3"}, {"tensors", tensors}};
  const std::string bytes = flyx::testing::flyx_file(hdr.dump(), std::string(size_t(off), '\0'));
  check(flyx::testing::write_file(path, bytes), "write nvfp4_model.flyx");

  std::vector<FileMatrix> ms;
  std::string err;
  const bool ok = file_matrices(path, &ms, &err);
  check(ok, "file_matrices(nvfp4_model.flyx): " + err);
  check(count_triple(ms, FLYX_DT_BF16, 1024, 256) == 1, "tied target.embed kept as head");
  check(count_triple(ms, FLYX_DT_NVFP4, 192, 256) == 1, ".flyx NVFP4 attn.q+k+v stacked to 192x256");
  check(count_triple(ms, FLYX_DT_NVFP4, 1024, 256) == 1, ".flyx NVFP4 mlp.gate+up stacked to 1024x256");
  check(count_triple(ms, FLYX_DT_NVFP4, 256, 128) == 1, ".flyx NVFP4 attn.o kept");
  check(count_triple(ms, FLYX_DT_NVFP4, 256, 512) == 1, ".flyx NVFP4 mlp.down kept");
  for (const FileMatrix& m : ms)
    check(m.dtype != FLYX_DT_F8E4M3, "NVFP4 .scale f8e4m3 tensors excluded");
  check(ms.size() == 5, "exact matrix count for nvfp4_model.flyx");
}

// The tiny DFlash drafter as published (tiny_draft_dflash.flyx: its config.json, its tensors under its authors' names):
// the engine's matrices of it, alone and, in its model's file, after the model's.
void test_flyx_published_drafter(const std::string& assets) {
  auto listed = [&](const char* name) {
    std::vector<FileMatrix> ms;
    std::string err, s;
    const bool ok = file_matrices(assets + "/" + name, &ms, &err);
    check(ok, std::string("file_matrices(") + name + "): " + err);
    for (const FileMatrix& m : ms) s += m.name + " " + std::to_string(m.N) + "x" + std::to_string(m.K) + "\n";
    return s;
  };
  const std::string alone = listed("tiny_draft_dflash.flyx"), with_model = listed("tiny_dflash.flyx");
  check(alone == "draft.L0.attn.q+k+v 256x64\ndraft.L0.mlp.gate+up 256x64\ndraft.L1.attn.q+k+v 256x64\n"
                 "draft.L1.mlp.gate+up 256x64\ndflash_ctx_kv 256x64\ndraft.L0.attn.o 64x128\n"
                 "draft.L0.mlp.down 64x128\ndraft.L1.attn.o 64x128\ndraft.L1.mlp.down 64x128\ndraft.fc 64x192\n",
        "a published drafter's matrices: " + alone);
  check(with_model.ends_with("target.embed 768x64\n" + alone), "a model's file: its own, then its drafter's: " + with_model);
}

void test_cli_shape_parsing_and_labels() {
  int fmt = -1, N = 0, K = 0;
  std::string err;

  check(parse_gemm_shape_arg("8704x6656", 0, &fmt, &N, &K, &err) && err.empty() && fmt == 0 && N == 8704 && K == 6656,
        "bare NxK with default bf16");
  check(parse_gemm_shape_arg("39936x6656", 1, &fmt, &N, &K, &err) && err.empty() && fmt == 1 && N == 39936 && K == 6656,
        "bare NxK with default nvfp4");
  check(parse_gemm_shape_arg("nvfp4:19968x6656", 0, &fmt, &N, &K, &err) && err.empty() && fmt == 1 && N == 19968 &&
            K == 6656,
        "nvfp4:NxK prefix overrides default");
  check(parse_gemm_shape_arg("NVFP4:39936x6656", 0, &fmt, &N, &K, &err) && err.empty() && fmt == 1 && N == 39936 &&
            K == 6656,
        "case-insensitive NVFP4:NxK prefix");
  check(parse_gemm_shape_arg("bf16:8704x6656", 1, &fmt, &N, &K, &err) && err.empty() && fmt == 0 && N == 8704 &&
            K == 6656,
        "bf16:NxK prefix overrides --nvfp4");

  check(parse_gemm_shape_arg("nvfp4:1024x96", 0, &fmt, &N, &K, &err) && !err.empty(),
        "nvfp4 K not multiple of 64 reports error");
  check(parse_gemm_shape_arg("1024x48", 0, &fmt, &N, &K, &err) && !err.empty(),
        "bf16 K not multiple of 32 reports error");
  check(parse_gemm_shape_arg("nvfp4:bad", 0, &fmt, &N, &K, &err) && !err.empty(),
        "malformed nvfp4: token reports error");

  // File paths (including Windows drive paths), families, and filenames must NOT parse as shapes.
  check(!parse_gemm_shape_arg("C:\\models\\dflash.gguf", 0, &fmt, &N, &K, &err), "Windows backslash path ignored");
  check(!parse_gemm_shape_arg("D:/models/4x4.gguf", 0, &fmt, &N, &K, &err), "Windows slash path ignored");
  check(!parse_gemm_shape_arg("4x4.gguf", 0, &fmt, &N, &K, &err), "NxK filename ignored");
  check(!parse_gemm_shape_arg("gemm,blocks_round", 0, &fmt, &N, &K, &err), "family list ignored");

  check(matrix_role_label("blk.12.ffn_gate+up") == "ffn_gate+up", "role strips blk.N.");
  check(matrix_role_label("blk.0.attn_q+k+v+gate") == "attn_q+k+v+gate", "role keeps stacked attn label");
  check(matrix_role_label("blk.0.attn_output.weight") == "attn_output", "role strips .weight");
  check(matrix_role_label("target.L3.mlp.gate+up") == "mlp.gate+up", "role strips target.LN.");
  check(matrix_role_label("model.layers.2.mlp_gate+up") == "mlp_gate+up", "role strips model.layers.N.");
  check(matrix_role_label("fc.weight") == "fc", "role strips top-level .weight");
  check(matrix_role_label("dflash_ctx_kv") == "dflash_ctx_kv", "role keeps dflash_ctx_kv");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return std::fprintf(stderr, "usage: tune_files_test ASSETS\n"), 2;
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "flyx_tune_files_test";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);
  check(!ec, "create temp test dir");

  test_gguf_separate_gate_and_mlp_stacking(dir);
  test_gguf_gdn_qwen4_and_rel_attn(dir);
  test_standalone_dflash_nvfp4_gguf(dir);
  test_flyx_nvfp4_and_tied_head(dir);
  test_flyx_published_drafter(argv[1]);
  test_cli_shape_parsing_and_labels();

  fs::remove_all(dir, ec);
  return flyx::test::finish("tune_files_test");
}
