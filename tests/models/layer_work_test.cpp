// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Per-layer layer_work tests (CPU-only): the REAL Model::layer_work hooks on
// tiny self-contained Llama and Qwen4Exp models (written as minimal .flyx
// files, opened through the real loader) across GQA+MLP, GDN recurrent,
// dense attention, per-layer QSA, and MoE layers, each checked stage by
// stage against independently calculated reference values; plus the
// dims-based formulas (GQA vs QSA pair counts, tiled VRAM reads, sliding
// windows, disjoint GPU/CPU splits, single KV write-back, dense FFN + MoE
// rows_per_expert, combined stage order, placement sensitivity), refusal on
// missing quotes/residency/routing, and estimate tagging.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "core/plan/baked_state.h"
#include "core/plan/expert_touch.h"
#include "core/plan/memory_table.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/plan_prices.h"
#include "flyx/kv_storage.h"
#include "core/modelfile/modelfile.h"
#include "models/layer_work.h"
#include "models/llama/llama.h"
#include "models/model.h"
#include "tests/common/check.h"
#include "tests/common/memory_table_test_adapter.h"
#include "models/qwen4exp/qwen4exp.h"
#include "nlohmann/json.hpp"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace flyx::plan {
struct MemoryTableTestAccess {
  static void set_entries(MemoryTable& t, std::vector<MemoryEntry> e) { t.set_entries(std::move(e)); }
  static void set_size_calculator(MemoryTable& t, MemorySizeCalculator s) { t.set_size_calculator(std::move(s)); }
};
}  // namespace flyx::plan

namespace {

bool near(double a, double b, double eps = 1e-9) {
  return std::fabs(a - b) <= eps * std::max(1.0, std::fabs(b));
}

// Shared LayerDims for the plain-GQA dense layer (gate NONE, like Llama).
interfaces::LayerDims llama_dims() {
  interfaces::LayerDims d;
  d.hidden = 512;
  d.inter = 1024;
  d.n_heads = 8;
  d.n_kv = 2;
  d.head_dim = 64;
  d.sliding_window = 0;
  return d;
}

interfaces::LayerWorkInput llama_input(int rows, int pos) {
  interfaces::LayerWorkInput in;
  in.layer_index = 0;
  in.shape.rows = rows;
  in.shape.context_pos = pos;
  in.shape.rows_per_pass = rows;
  in.shape.attention_q_tile_rows = 64;
  in.shape.cpu_threads = 8;
  in.placement.gpu_kv_positions = 1 << 20;
  return in;
}

const interfaces::WorkStage* find_stage(const interfaces::LayerWork& w, const std::string& id) {
  for (const auto& s : w.stages) {
    if (s.stage_id == id) return &s;
  }
  return nullptr;
}

int stage_index(const interfaces::LayerWork& w, const std::string& id) {
  for (size_t i = 0; i < w.stages.size(); ++i) {
    if (w.stages[i].stage_id == id) return int(i);
  }
  return -1;
}

void check_stages_equal(const interfaces::LayerWork& a, const interfaces::LayerWork& b, const std::string& what) {
  check(a.valid && b.valid, what + ": both valid");
  check(a.stages.size() == b.stages.size(), what + ": same stage count");
  if (a.stages.size() != b.stages.size()) return;
  for (size_t i = 0; i < a.stages.size(); ++i) {
    const auto& x = a.stages[i];
    const auto& y = b.stages[i];
    check(x.stage_id == y.stage_id, what + " stage " + std::to_string(i) + ": same id");
    check(x.device == y.device, what + " " + x.stage_id + ": same device");
    check(x.precision == y.precision, what + " " + x.stage_id + ": same precision");
    check(near(x.bytes, y.bytes), what + " " + x.stage_id + ": same bytes");
    check(near(x.flops, y.flops), what + " " + x.stage_id + ": same flops");
    check(x.depends_on == y.depends_on && x.waits_for_prev_layer_gpu == y.waits_for_prev_layer_gpu &&
              x.waits_for_weight_buffer == y.waits_for_weight_buffer &&
              x.releases_weight_buffer == y.releases_weight_buffer,
          what + " " + x.stage_id + ": same dependencies");
  }
  check(near(a.gpu_attention_pairs, b.gpu_attention_pairs) &&
            near(a.cpu_attention_pairs, b.cpu_attention_pairs) && near(a.kv_writeback_bytes, b.kv_writeback_bytes),
        what + ": same accounting");
}

// --- Tiny self-contained .flyx model writer --------------------------------

struct TinyTensor {
  std::string name;
  std::vector<int64_t> shape;
};

std::string write_tiny_flyx(const std::string& name, const std::string& arch, const nlohmann::json& extra,
                             const std::vector<TinyTensor>& tensors) {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "flyx_layer_work_test";
  fs::create_directories(dir);
  const std::string path = (dir / name).string();
  nlohmann::json header;
  header["arch"] = arch;
  header.update(extra);
  nlohmann::json tj = nlohmann::json::object();
  uint64_t off = 0;
  for (const auto& t : tensors) {
    uint64_t n = 1;
    for (int64_t d : t.shape) n *= uint64_t(d);
    const uint64_t nbytes = n * 2;  // bf16 zeros
    tj[t.name] = {{"dtype", "bf16"}, {"shape", t.shape}, {"offset", off}, {"nbytes", nbytes}};
    off += nbytes;
  }
  header["tensors"] = tj;
  const std::string hs = header.dump();
  const uint64_t hlen = hs.size();
  const size_t data_start = (24 + size_t(hlen) + 4096 - 1) / 4096 * 4096;
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  const char magic[8] = {'F', 'L', 'Y', 'X', '\0', '\0', '\0', '\0'};
  const uint32_t ver = 1;
  f.write(magic, 8);
  f.write(reinterpret_cast<const char*>(&ver), 4);
  f.write("00000000", 8);  // placeholder, overwritten below
  f.seekp(16);
  f.write(reinterpret_cast<const char*>(&hlen), 8);
  f.seekp(24);
  f.write(hs.data(), std::streamsize(hlen));
  const size_t pad = data_start - (24 + size_t(hlen));
  std::vector<char> zeros(pad + size_t(off), 0);  // alignment pad + zeroed bf16 weights
  f.write(zeros.data(), std::streamsize(pad + size_t(off)));
  return path;
}

struct TinyModel {
  ModelFile file;  // first: mapped weight memory outlives the model
  std::unique_ptr<models::Model> model;
};

TinyModel open_tiny(const std::string& path, const std::string& what) {
  TinyModel t;
  std::string err;
  if (!t.file.open(path, &err)) {
    check(false, what + ": open .flyx: " + err);
    return t;
  }
  interfaces::ModelOptions o;
  t.model = models::open(t.file, o, &err);
  check(t.model != nullptr, what + ": models::open: " + err);
  return t;
}

std::string tiny_llama_path() {
  // H=32 V=64 L=2 I=64 nh=4 nkv=2 hd=8, bf16.
  nlohmann::json extra;
  extra["config"] = {{"hidden", 32},
                     {"layers", 2},
                     {"vocab", 64},
                     {"inter", 64},
                     {"n_heads", 4},
                     {"n_kv", 2},
                     {"head_dim", 8},
                     {"rope_theta", 10000.0},
                     {"eps", 1e-5}};
  std::vector<TinyTensor> ts{{"target.embed", {64, 32}}, {"target.norm", {32}}};
  for (int i = 0; i < 2; ++i) {
    const std::string p = "target.L" + std::to_string(i) + ".";
    ts.push_back({p + "in_norm", {32}});
    ts.push_back({p + "attn.q", {32, 32}});
    ts.push_back({p + "attn.k", {16, 32}});
    ts.push_back({p + "attn.v", {16, 32}});
    ts.push_back({p + "attn.o", {32, 32}});
    ts.push_back({p + "post_norm", {32}});
    ts.push_back({p + "mlp.gate", {64, 32}});
    ts.push_back({p + "mlp.up", {64, 32}});
    ts.push_back({p + "mlp.down", {32, 64}});
  }
  return write_tiny_flyx("tiny_llama.flyx", "llama", extra, ts);
}

nlohmann::json qwen_gguf_meta(int blocks, bool moe, bool recurrent_first, int qsa_ratio_layer2) {
  nlohmann::json g;
  g["qwen4exp.embedding_length"] = 32;
  g["qwen4exp.block_count"] = blocks;
  g["qwen4exp.context_length"] = 128;
  g["qwen4exp.attention.head_count"] = 4;
  g["qwen4exp.attention.head_count_kv"] = 2;
  g["qwen4exp.attention.key_length"] = 8;
  g["qwen4exp.attention.value_length"] = 8;
  g["qwen4exp.rope.dimension_count"] = 8;
  g["qwen4exp.rope.dimension_sections"] = {2, 1, 1, 0};
  g["qwen4exp.attention.layer_norm_rms_epsilon"] = 1e-6;
  g["qwen4exp.feed_forward_length"] = 64;
  g["qwen4exp.attention.sink_size"] = 2;
  g["qwen4exp.attention.indexer.head_count"] = 2;
  g["qwen4exp.attention.indexer.key_length"] = 8;
  g["qwen4exp.attention.indexer.top_k"] = 4;
  std::vector<bool> rec(size_t(blocks), false);
  if (recurrent_first && blocks > 0) rec[0] = true;
  g["qwen4exp.attention.recurrent_layers"] = rec;
  std::vector<int> ratios(size_t(blocks), 0);
  if (qsa_ratio_layer2 >= 0 && blocks > 2) ratios[2] = qsa_ratio_layer2;
  g["qwen4exp.attention.compress_ratios"] = ratios;
  g["qwen4exp.ssm.group_count"] = 1;
  g["qwen4exp.ssm.time_step_rank"] = 1;
  g["qwen4exp.ssm.state_size"] = 8;
  g["qwen4exp.ssm.conv_kernel"] = 2;
  g["qwen4exp.ssm.inner_size"] = 8;
  if (moe) {
    g["qwen4exp.expert_count"] = 4;
    g["qwen4exp.expert_used_count"] = 2;
    g["qwen4exp.expert_feed_forward_length"] = 16;
  }
  return g;
}

std::vector<TinyTensor> qwen_attn_tensors(const std::string& p, bool qsa) {
  std::vector<TinyTensor> ts{{p + "attn_norm.weight", {32}},
                             {p + "attn_q.weight", {64, 32}},
                             {p + "attn_k.weight", {16, 32}},
                             {p + "attn_v.weight", {16, 32}},
                             {p + "attn_output.weight", {32, 32}},
                             {p + "attn_q_norm.weight", {8}},
                             {p + "attn_k_norm.weight", {8}}};
  if (qsa) {
    ts.push_back({p + "indexer.q_proj.weight", {16, 32}});
    ts.push_back({p + "indexer.k_proj.weight", {8, 32}});
    ts.push_back({p + "indexer.q_norm.weight", {8}});
    ts.push_back({p + "indexer.k_norm.weight", {8}});
  }
  return ts;
}

std::vector<TinyTensor> qwen_mlp_tensors(const std::string& p) {
  return {{p + "post_attention_norm.weight", {32}},
          {p + "ffn_gate.weight", {64, 32}},
          {p + "ffn_up.weight", {64, 32}},
          {p + "ffn_down.weight", {32, 64}}};
}

std::string tiny_qwen_dense_path() {
  // 3 layers: L0 GDN recurrent, L1 dense attention, L2 QSA attention; dense MLP.
  nlohmann::json extra;
  extra["gguf"] = qwen_gguf_meta(3, false, true, 2);
  std::vector<TinyTensor> ts{{"token_embd.weight", {64, 32}}, {"output_norm.weight", {32}}};
  // L0 GDN (nk=1 nv=1 dk=8 dv=8 conv=2: channels=24, v=8).
  const std::string p0 = "blk.0.";
  auto gdn = std::vector<TinyTensor>{{p0 + "attn_norm.weight", {32}},
                                     {p0 + "attn_qkv_gate.weight", {32, 32}},
                                     {p0 + "ssm_beta_alpha.weight", {2, 32}},
                                     {p0 + "ssm_out.weight", {32, 8}},
                                     {p0 + "ssm_conv1d.weight", {24, 2}},
                                     {p0 + "ssm_a", {1}},
                                     {p0 + "ssm_dt.bias", {1}},
                                     {p0 + "ssm_norm.weight", {8}}};
  ts.insert(ts.end(), gdn.begin(), gdn.end());
  auto mlp0 = qwen_mlp_tensors(p0);
  ts.insert(ts.end(), mlp0.begin(), mlp0.end());
  const std::string p1 = "blk.1.";
  auto a1 = qwen_attn_tensors(p1, false);
  ts.insert(ts.end(), a1.begin(), a1.end());
  auto m1 = qwen_mlp_tensors(p1);
  ts.insert(ts.end(), m1.begin(), m1.end());
  const std::string p2 = "blk.2.";
  auto a2 = qwen_attn_tensors(p2, true);
  ts.insert(ts.end(), a2.begin(), a2.end());
  auto m2 = qwen_mlp_tensors(p2);
  ts.insert(ts.end(), m2.begin(), m2.end());
  return write_tiny_flyx("tiny_qwen4exp.flyx", "qwen4exp", extra, ts);
}

std::string tiny_qwen_moe_path() {
  // 1 layer: dense attention + MoE (E=4, top_k=2, EI=16).
  nlohmann::json extra;
  extra["gguf"] = qwen_gguf_meta(1, true, false, -1);
  std::vector<TinyTensor> ts{{"token_embd.weight", {64, 32}}, {"output_norm.weight", {32}}};
  const std::string p = "blk.0.";
  auto a = qwen_attn_tensors(p, false);
  ts.insert(ts.end(), a.begin(), a.end());
  auto moe = std::vector<TinyTensor>{{p + "post_attention_norm.weight", {32}},
                                    {p + "ffn_gate_inp.weight", {4, 32}},
                                    {p + "ffn_gate_exps.weight", {4, 16, 32}},
                                    {p + "ffn_up_exps.weight", {4, 16, 32}},
                                    {p + "ffn_down_exps.weight", {4, 32, 16}}};
  ts.insert(ts.end(), moe.begin(), moe.end());
  return write_tiny_flyx("tiny_qwen4exp_moe.flyx", "qwen4exp", extra, ts);
}

interfaces::LayerDims tiny_qwen_dims_dense_attn() {
  interfaces::LayerDims d;
  d.hidden = 32;
  d.inter = 64;
  d.n_heads = 4;
  d.n_kv = 2;
  d.head_dim = 8;
  d.attn_gate = FLYX_GATE_PER_HEAD;  // the block's per-head output gate doubles q's rows
  return d;
}

interfaces::LayerDims tiny_qwen_dims_qsa() {
  auto d = tiny_qwen_dims_dense_attn();
  d.qsa_sink = 2;
  d.qsa_keep = 2;  // top_k 4 / group 2
  d.qsa_group = 2;
  d.qsa_index_heads = 2;
  d.qsa_index_dim = 8;
  return d;
}

interfaces::LayerDims tiny_qwen_dims_moe() {
  auto d = tiny_qwen_dims_dense_attn();
  d.inter = 0;
  d.n_experts = 4;
  d.top_k = 2;
  d.expert_inter = 16;
  return d;
}

interfaces::LayerWorkInput tiny_input(int layer, int rows, int pos) {
  interfaces::LayerWorkInput in;
  in.layer_index = layer;
  in.shape.rows = rows;
  in.shape.context_pos = pos;
  in.shape.rows_per_pass = rows;
  in.shape.attention_q_tile_rows = 64;
  in.shape.cpu_threads = 8;
  in.placement.gpu_kv_positions = 1 << 20;
  return in;
}

}  // namespace

int main() {
  flyx::test::print_passes = true;

  {  // 8a. Exact full-causal pairs for FLOPs: r*p + r*(r+1)/2.
    const auto w = models::build_layer_work(llama_input(256, 4096), llama_dims());
    check(w.valid, "GQA work valid");
    const double exact = 256.0 * 4096.0 + 256.0 * 257.0 / 2.0;
    check(near(w.gpu_attention_pairs, exact), "GQA counts exact full-causal pairs r*p + r*(r+1)/2");
    check(w.cpu_attention_pairs == 0, "no CPU segment: all pairs on GPU");
  }

  {  // 8b. Slim layer_work: GPU compute stages carry work axis w (growing with
    // history position p) and kernel identity without modeled GPU VRAM KV
    // read traffic.
    auto in_short = llama_input(64, 512);
    in_short.stage_kernels = {{"attn_gpu", "flash_v2"}};
    auto in_long = llama_input(64, 4096);
    in_long.stage_kernels = {{"attn_gpu", "flash_v2"}};
    in_long.shape.attention_q_tile_rows = 16;  // must not synthesize GPU VRAM KV bytes
    const auto w_short = models::build_layer_work(in_short, llama_dims());
    const auto w_long = models::build_layer_work(in_long, llama_dims());
    const interfaces::WorkStage* g_short = find_stage(w_short, "attn_gpu");
    const interfaces::WorkStage* g_long = find_stage(w_long, "attn_gpu");
    check(g_short && g_long, "GPU attention stages exist");
    if (g_short && g_long) {
      const double act_bytes = 2.0 * 64.0 * 512.0 * 2.0;
      check(near(g_short->bytes, act_bytes) && near(g_long->bytes, act_bytes),
            "attn_gpu carries Q/O activation bytes only, without modeled GPU VRAM KV read traffic");
      check(g_long->flops > g_short->flops && g_short->kernel == "flash_v2" && g_long->kernel == "flash_v2",
            "attn_gpu carries kernel identity and p-dependent FLOP work axis w");
    }
  }

  {  // 8c. Sliding-window attention counts only pairs inside the window.
    auto dims = llama_dims();
    dims.sliding_window = 128;
    const auto w = models::build_layer_work(llama_input(256, 4096), dims);
    check(near(w.gpu_attention_pairs + w.cpu_attention_pairs, 256.0 * 128.0),
          "sliding window counts only pairs inside the window");
  }

  {  // 8d. GPU/CPU split: disjoint shares summing to the exact total.
    auto in = llama_input(256, 4096);
    in.placement.cpu_kv_begin = 4096;
    in.placement.cpu_kv_end = 4224;
    const auto w = models::build_layer_work(in, llama_dims());
    const double exact = 256.0 * 4096.0 + 256.0 * 257.0 / 2.0;
    check(near(w.gpu_attention_pairs + w.cpu_attention_pairs, exact),
          "gpu_attention_pairs + cpu_attention_pairs == exact total");
    check(w.cpu_attention_pairs > 0 && w.gpu_attention_pairs > 0, "both segments serve rows");
    check(w.cpu_attention_pairs < exact && w.gpu_attention_pairs < exact, "the shares are strictly disjoint");
    const interfaces::WorkStage* cpu = find_stage(w, "attn_cpu");
    check(cpu && cpu->cpu_items.empty(), "CPU attention stage holds CPU compute, no transfers");
    check(find_stage(w, "attn_d2h") && find_stage(w, "attn_h2d") && find_stage(w, "attn_merge"),
          "query delivery, partial return, and merge are separate dependent stages");
    const interfaces::WorkStage* h2d = find_stage(w, "attn_h2d");
    if (h2d)
      check(near(h2d->bytes, 256.0 * 512.0 * 2.0 + 2.0 * 256.0 * 8.0 * double(sizeof(float)), 1e-9),
            "attn_h2d carries the partial output plus logsumexp/max merge state");
    if (cpu) {
      bool merge_dep = false;
      const interfaces::WorkStage* merge = find_stage(w, "attn_merge");
      if (merge) {
        for (int d : merge->depends_on) {
          if (w.stages[size_t(d)].stage_id == "attn_h2d") merge_dep = true;
        }
      }
      check(merge_dep, "merge depends on the H2D partial result, not on CPU internals");
    }
  }

  {  // 8e. QSA counts only the sparse range actually read.
    interfaces::LayerDims d;
    d.hidden = 512;
    d.n_heads = 8;
    d.n_kv = 2;
    d.head_dim = 64;
    d.attn_gate = FLYX_GATE_PER_HEAD;
    d.qsa_sink = 64;
    d.qsa_keep = 4;
    d.qsa_group = 16;  // sparse cap 128
    d.qsa_index_heads = 8;
    d.qsa_index_dim = 64;
    interfaces::LayerWorkInput in;
    in.layer_index = 0;
    in.shape.rows = 256;
    in.shape.context_pos = 100000;
    in.shape.rows_per_pass = 256;
    in.shape.attention_q_tile_rows = 64;
    in.placement.gpu_kv_positions = 1 << 20;
    const auto qsa = models::build_layer_work(in, d);
    const auto gqa = models::build_layer_work(llama_input(256, 100000), llama_dims());
    check(qsa.valid, "QSA work valid");
    check(near(qsa.gpu_attention_pairs + qsa.cpu_attention_pairs, 256.0 * 128.0),
          "QSA counts only the sparse range actually read");
    check(qsa.gpu_attention_pairs + qsa.cpu_attention_pairs < (gqa.gpu_attention_pairs) / 100.0,
          "sparse QSA range is far below GQA at large context");
    check(qsa.access_pattern_counted_by == interfaces::BytesCountedBy::estimate,
          "the modeled QSA access pattern tags estimate");
  }

  {  // QSA with a CPU KV segment: the sparse set is NOT a recent window, so a
    // CPU segment at [0, 500) still serves pairs at pos = 1000. Sink
    // positions [0, sink) are always read; the uniform select spreads the
    // rest. pos = 1000, sparse_cap = 100, 8 rows.
    interfaces::LayerDims d;
    d.hidden = 512;
    d.n_heads = 8;
    d.n_kv = 2;
    d.head_dim = 64;
    d.attn_gate = FLYX_GATE_PER_HEAD;
    d.qsa_sink = 64;
    d.qsa_keep = 4;
    d.qsa_group = 9;  // sparse cap 64 + 36 = 100
    d.qsa_index_heads = 8;
    d.qsa_index_dim = 64;
    interfaces::LayerWorkInput in;
    in.layer_index = 0;
    in.shape.rows = 8;
    in.shape.context_pos = 1000;
    in.shape.rows_per_pass = 8;
    in.shape.attention_q_tile_rows = 64;
    in.placement.gpu_kv_positions = 1 << 20;
    in.placement.cpu_kv_begin = 0;
    in.placement.cpu_kv_end = 500;
    const auto qsa = models::build_layer_work(in, d);
    check(qsa.valid, "QSA+CPU work valid");
    // Per row: sink_take 64, nonsink 937 + i, sel 36, pairs 100; CPU 64 (sink)
    // + 436 * 36 / nonsink (uniform select over [64, pos + 1)).
    double expect_cpu = 0;
    for (int i = 0; i < 8; ++i) {
      const int nonsink = (1000 + i + 1) - 64;
      expect_cpu += 64.0 + 436.0 * 36.0 / double(nonsink);
    }
    check(near(qsa.gpu_attention_pairs + qsa.cpu_attention_pairs, 8.0 * 100.0, 1e-9),
          "QSA pairs follow the per-layer sink + kept groups");
    check(near(qsa.cpu_attention_pairs, expect_cpu, 1e-9),
          "a CPU segment far from a recent window still serves QSA pairs (sink + uniform select)");
    check(qsa.cpu_attention_pairs > 8.0 * 64.0, "the uniform select contributes CPU pairs past the sink");
    check(qsa.cpu_attention_pairs < qsa.gpu_attention_pairs + qsa.cpu_attention_pairs,
          "the GPU still serves most of the sparse range");
    check(qsa.access_pattern_counted_by == interfaces::BytesCountedBy::estimate,
          "the QSA+CPU access pattern tags estimate");
  }

  {  // 8f. KV write-back counted ONCE; FFN weight + row GEMMs exact by precision.
    const auto w = models::build_layer_work(llama_input(256, 4096), llama_dims());
    int writebacks = 0;
    for (const auto& s : w.stages) {
      if (s.stage_id == "kv_writeback") ++writebacks;
    }
    check(writebacks == 1, "newly produced KV write-back is emitted ONCE");
    check(near(w.kv_writeback_bytes, 256.0 * 2.0 * 2.0 * 64.0 * 2.0), "write-back bytes match r * kv_row");
    const interfaces::WorkStage* ffn = find_stage(w, "ffn");
    check(ffn, "dense FFN stage exists");
    if (ffn) {
      check(near(ffn->bytes, 3.0 * 512.0 * 1024.0 * 2.0 + 2.0 * 256.0 * 512.0 * 2.0 + 256.0 * 1024.0 * 2.0),
            "FFN bytes: weights plus r-row activations by precision");
      check(near(ffn->flops, 6.0 * 256.0 * 512.0 * 1024.0), "FFN flops: 6 * r * hidden * inter");
    }
  }

  {  // 8g. MoE rows_per_expert: explicit routing, the section-6 bound, CPU items.
    interfaces::LayerDims d;
    d.hidden = 512;
    d.n_heads = 8;
    d.n_kv = 2;
    d.head_dim = 64;
    d.attn_gate = FLYX_GATE_PER_HEAD;
    d.n_experts = 8;
    d.top_k = 2;
    d.expert_inter = 256;
    // No uniform prior: the physical bound (4 cold experts, 256 rows:
    // D = 4, T = 512) shared over the cold experts, tagged bound.
    plan::ExpertTouchSource touch;
    touch.set_layer(1, 8, 2);
    interfaces::ExpertRowCounts bounded;
    bounded.rows_per_expert = {{}, plan::bound_rows_per_expert(8, {4, 5, 6, 7}, touch.expert_touch(1, 4, 256))};
    bounded.counted_by = interfaces::BytesCountedBy::bound;
    interfaces::LayerWorkInput in;
    in.layer_index = 1;
    in.shape.rows = 256;
    in.shape.attention_q_tile_rows = 64;
    in.placement.cold_path = interfaces::ColdExpertPath::cpu;
    in.placement.gpu_experts = {0, 1, 2, 3};
    in.placement.cold_expert_indices = {4, 5, 6, 7};
    in.expert_rows = &bounded;
    const auto w = models::build_layer_work(in, d);
    check(w.valid, "MoE work with routing valid");
    check(w.routing_counted_by == interfaces::BytesCountedBy::bound, "the bound tags bound, not estimate");
    check(w.rows_per_expert.size() == 8, "rows_per_expert carried for inspection");
    double sum = 0;
    for (size_t i = 0; i < w.rows_per_expert.size(); ++i) {
      const double r = w.rows_per_expert[i];
      sum += r;
      check(near(r, i < 4 ? 0.0 : 128.0), "the bound shares T over the D cold experts only");
    }
    check(near(sum, 512.0), "rows sum to r * top_k");
    const interfaces::WorkStage* cpu = find_stage(w, "moe_cpu");
    check(cpu && cpu->cpu_items.size() == 4, "one CPU item per cold expert, CPU compute only");
    if (cpu) {
      for (const auto& item : cpu->cpu_items) {
        check(near(item.bytes, 3.0 * 512.0 * 256.0 * 2.0), "cold expert bytes are its weights in host RAM");
        check(item.flops > 0, "cold expert flops from its actual rows");
      }
      check(find_stage(w, "moe_d2h") && find_stage(w, "moe_h2d") && find_stage(w, "moe_merge"),
            "activations down, results up, and merge are separate stages around moe_cpu");
    }
    // Explicit routing: expert 0 serves every routed row.
    interfaces::ExpertRowCounts routed;
    routed.rows_per_expert = {{512.0, 0, 0, 0, 0, 0, 0, 0}, {64.0, 64.0, 64.0, 64.0, 64.0, 64.0, 64.0, 64.0}};
    routed.counted_by = interfaces::BytesCountedBy::measurement;
    in.layer_index = 0;
    in.expert_rows = &routed;
    const auto w2 = models::build_layer_work(in, d);
    check(near(w2.rows_per_expert[0], 512.0), "explicit routing overrides the bound fill");
    check(w2.routing_counted_by == interfaces::BytesCountedBy::measurement,
          "router-measured counts tag measurement");
    // Missing routing refuses.
    in.expert_rows = nullptr;
    const auto w3 = models::build_layer_work(in, d);
    check(!w3.valid, "a MoE layer without routing refuses");
    // Missing expert residency refuses.
    in.expert_rows = &routed;
    in.placement.cold_expert_indices.clear();
    const auto w4 = models::build_layer_work(in, d);
    check(!w4.valid, "a MoE layer without complete expert residency refuses");
    in.placement.cold_expert_indices = {4, 5, 6, 7};
  }

  {  // 8h. Combined attention + MoE stage order: attention through attn_merge
    // first, router after, experts after the router.
    interfaces::LayerDims d;
    d.hidden = 512;
    d.n_heads = 8;
    d.n_kv = 2;
    d.head_dim = 64;
    d.attn_gate = FLYX_GATE_PER_HEAD;
    d.n_experts = 8;
    d.top_k = 2;
    d.expert_inter = 256;
    interfaces::ExpertRowCounts routed;
    routed.rows_per_expert = {{64.0, 64.0, 64.0, 64.0, 64.0, 64.0, 64.0, 64.0}};
    routed.counted_by = interfaces::BytesCountedBy::measurement;
    interfaces::LayerWorkInput in;
    in.shape.rows = 64;
    in.shape.attention_q_tile_rows = 64;
    in.placement.cold_path = interfaces::ColdExpertPath::cpu;
    in.placement.gpu_experts = {0, 1, 2, 3};
    in.placement.cold_expert_indices = {4, 5, 6, 7};
    in.expert_rows = &routed;
    const auto w = models::build_layer_work(in, d);
    check(w.valid, "combined MoE work valid");
    const int merge = stage_index(w, "attn_merge");
    const int router = stage_index(w, "moe_router");
    const int cpu = stage_index(w, "moe_cpu");
    const int gpu = stage_index(w, "moe_gpu");
    const int attn_o = stage_index(w, "attn_o");
    check(merge < 0, "no CPU attention segment: no attn_merge stage");
    check(router >= 0 && cpu >= 0 && gpu >= 0, "router and both expert paths emitted");
    check(attn_o >= 0, "combined layer emits attn_o after the GPU segment");
    if (router >= 0) {
      bool after_attn = false;
      for (int dep : w.stages[size_t(router)].depends_on) {
        const std::string& id = w.stages[size_t(dep)].stage_id;
        if (id == "attn_gpu" || id == "attn_merge" || id == "attn_o" || id == "kv_writeback")
          after_attn = true;
      }
      check(after_attn, "moe_router depends on attention completion");
      check(router < cpu && router < gpu, "experts run after the router");
    }
    const int ffn = stage_index(w, "ffn");
    check(ffn < 0, "MoE layer emits no dense FFN stage");
  }

  {  // 10. Same r/p, different placements -> different LayerWork.
    const auto base = llama_input(256, 4096);
    const auto resident = models::build_layer_work(base, llama_dims());
    auto moved = base;
    moved.placement.stream_weights = true;
    moved.placement.weight_on_disk = true;
    moved.placement.weight_upload_bytes = 1 << 20;
    moved.placement.disk_read_bytes = 1 << 20;
    moved.placement.host_staging_bytes = 1 << 20;
    moved.placement.cpu_kv_begin = 4096;
    moved.placement.cpu_kv_end = 4224;
    moved.placement.write_kv_to_host = true;
    const auto streamed = models::build_layer_work(moved, llama_dims());
    check(streamed.valid, "streamed + disk + CPU-split LayerWork valid with quoted bytes");
    check(streamed.stages.size() != resident.stages.size(), "different placements list different stages");
    check(find_stage(streamed, "weight_upload") && find_stage(streamed, "weight_disk") &&
                find_stage(streamed, "attn_cpu") && !find_stage(resident, "weight_upload") &&
                !find_stage(resident, "attn_cpu"),
          "streamed + disk + CPU-split layers carry the extra hops");
    check(near(streamed.gpu_attention_pairs + streamed.cpu_attention_pairs,
               resident.gpu_attention_pairs + resident.cpu_attention_pairs),
          "pair totals agree across placements");
    check(streamed.kv_writeback_bytes == resident.kv_writeback_bytes, "write-back volume agrees across placements");
    double resident_bytes = 0, streamed_bytes = 0;
    for (const auto& s : resident.stages) resident_bytes += s.bytes;
    for (const auto& s : streamed.stages) streamed_bytes += s.bytes;
    check(streamed_bytes != resident_bytes, "byte totals differ across placements");
    // Missing transfer bytes refuse instead of synthesizing from dimensions.
    auto missing = moved;
    missing.placement.weight_upload_bytes.reset();
    const auto refused = models::build_layer_work(missing, llama_dims());
    check(!refused.valid, "streaming without quoted transfer bytes refuses");
  }

  {  // 100% CPU attention still emits attn_o after attn_merge.
    auto in = llama_input(64, 4096);
    in.placement.cpu_kv_begin = 0;
    in.placement.cpu_kv_end = 1 << 20;  // every pair on the CPU
    const auto w = models::build_layer_work(in, llama_dims());
    check(w.gpu_attention_pairs == 0 && w.cpu_attention_pairs > 0, "100% CPU attention serves no GPU pairs");
    check(!find_stage(w, "attn_gpu"), "no GPU segment emits no attn_gpu stage");
    const interfaces::WorkStage* o = find_stage(w, "attn_o");
    check(o, "100% CPU attention still emits attn_o after attn_merge");
    if (o) {
      bool after_merge = false;
      for (int dep : o->depends_on) {
        if (w.stages[size_t(dep)].stage_id == "attn_merge") after_merge = true;
      }
      check(after_merge, "attn_o is the GPU follow-up the merge feeds");
    }
  }

  {  // Mapped cold experts (gpu_reads_ram): PCIe H2D transfer plus cold
    // FLOPs in moe_gpu, zero-row experts unread.
    interfaces::LayerDims d;
    d.hidden = 512;
    d.n_heads = 8;
    d.n_kv = 2;
    d.head_dim = 64;
    d.attn_gate = FLYX_GATE_PER_HEAD;
    d.n_experts = 8;
    d.top_k = 2;
    d.expert_inter = 256;
    interfaces::ExpertRowCounts routed;
    // Expert 7 serves zero rows: never read.
    routed.rows_per_expert = {{64.0, 64.0, 64.0, 64.0, 64.0, 64.0, 64.0, 0.0}};
    routed.counted_by = interfaces::BytesCountedBy::measurement;
    interfaces::LayerWorkInput in;
    in.layer_index = 0;
    in.shape.rows = 256;
    in.shape.attention_q_tile_rows = 64;
    in.placement.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    in.placement.gpu_experts = {0, 1, 2, 3};
    in.placement.cold_expert_indices = {4, 5, 6, 7};
    in.expert_rows = &routed;
    const auto w = models::build_layer_work(in, d);
    check(w.valid, "mapped-cold MoE work valid");
    const interfaces::WorkStage* h2d = find_stage(w, "moe_cold_h2d");
    check(h2d && h2d->device == interfaces::WorkStage::Device::pcie_h2d,
          "mapped cold experts emit moe_cold_h2d over PCIe H2D");
    if (h2d) {
      // Active cold experts 4-6 only: 3 experts' weights.
      check(near(h2d->bytes, 3.0 * 3.0 * 512.0 * 256.0 * 2.0), "zero-row cold experts are not read");
      check(h2d->pinned_host && h2d->needs_copy_start, "cold transfer is pinned with a copy start");
      bool after_router = false;
      for (int dep : h2d->depends_on) {
        if (w.stages[size_t(dep)].stage_id == "moe_router") after_router = true;
      }
      check(after_router, "moe_cold_h2d follows the router");
    }
    const interfaces::WorkStage* mgpu = find_stage(w, "moe_gpu");
    check(mgpu, "moe_gpu computes hot and mapped-cold experts");
    if (mgpu) {
      // Hot 0-3 (64 rows each) + mapped-cold 4-6 (64 rows each): 7 experts.
      const double expert_flops = 6.0 * 64.0 * 512.0 * 256.0;
      check(near(mgpu->flops, 7.0 * expert_flops), "moe_gpu includes cold FLOPs without VRAM double count");
      bool after_cold = false;
      for (int dep : mgpu->depends_on) {
        if (w.stages[size_t(dep)].stage_id == "moe_cold_h2d") after_cold = true;
      }
      check(after_cold, "moe_gpu waits for the cold transfer");
    }
  }

  {  // Quantized GGML dtypes bill sub-2-byte weights (block geometry, not 2.0).
    auto in = llama_input(64, 1024);
    const auto bf16 = models::build_layer_work(in, llama_dims());
    in.shape.weight_dtype = FLYX_DT_GGML_Q4_K;
    const auto q4k = models::build_layer_work(in, llama_dims());
    const interfaces::WorkStage* f16 = find_stage(bf16, "ffn");
    const interfaces::WorkStage* f4 = find_stage(q4k, "ffn");
    check(f16 && f4, "FFN stages exist under both dtypes");
    if (f16 && f4) {
      // Weights bill block bytes, activations stay dense: exact by dtype.
      const double acts = 2.0 * 64.0 * 512.0 * 2.0 + 64.0 * 1024.0 * 2.0;
      check(near(f4->bytes, 3.0 * 512.0 * 1024.0 * 0.5625 + acts, 1e-6),
            "GGML Q4_K weights bill block bytes (0.5625/B), not a flat 2.0");
      check(near(f4->flops, f16->flops, 1e-9), "quantized weights change bytes, never FLOPs");
    }
  }

  // --- REAL Model::layer_work hooks on tiny self-contained models ---------
  const std::string llama_path = tiny_llama_path();
  TinyModel llama_model = open_tiny(llama_path, "tiny llama");
  const std::string qwen_path = tiny_qwen_dense_path();
  TinyModel qwen_model = open_tiny(qwen_path, "tiny qwen4exp");
  const std::string moe_path = tiny_qwen_moe_path();
  TinyModel moe_model = open_tiny(moe_path, "tiny qwen4exp MoE");

  if (llama_model.model) {  // Hook: Llama GQA + sliding-window-free MLP, exact bytes.
    interfaces::LayerDims dims;
    dims.hidden = 32;
    dims.inter = 64;
    dims.n_heads = 4;
    dims.n_kv = 2;
    dims.head_dim = 8;
    for (int l = 0; l < 2; ++l) {
      auto in = tiny_input(l, 64, 128);
      const auto hooked = llama_model.model->layer_work(in);
      const auto free = models::build_layer_work(in, dims);
      check(hooked.valid, "tiny llama hook layer " + std::to_string(l) + " valid");
      check(hooked.rows == 64 && hooked.context_pos == 128, "hook carries rows and context_pos");
      check_stages_equal(hooked, free, "tiny llama hook matches the dims formula at bf16");
      check(near(hooked.kv_writeback_bytes, 64.0 * 2.0 * 2.0 * 8.0 * 2.0),
            "tiny llama write-back matches r * kv_row");
    }
    interfaces::LayerWorkInput bad = tiny_input(7, 64, 128);
    const auto refused = llama_model.model->layer_work(bad);
    check(!refused.valid, "an out-of-range layer_index refuses with an explicit error");
    interfaces::LayerWorkInput neg = tiny_input(-1, 64, 128);
    check(!llama_model.model->layer_work(neg).valid, "a negative layer_index refuses");
  }

  if (qwen_model.model) {  // Hook: GDN recurrent layer 0.
    auto in = tiny_input(0, 32, 64);
    const auto w = qwen_model.model->layer_work(in);
    check(w.valid, "tiny qwen4exp GDN hook valid");
    check(w.rows == 32 && w.context_pos == 64, "GDN hook carries rows and context_pos");
    check(find_stage(w, "gdn_qkv") && find_stage(w, "gdn_conv") && find_stage(w, "gdn_recur") &&
                find_stage(w, "gdn_o"),
          "the GDN mixer emits QKV+gate+beta+alpha, conv1d, recurrent state, and output stages");
    check(!find_stage(w, "kv_writeback") && w.kv_writeback_bytes == 0,
          "the recurrent mixer writes no KV and emits no write-back");
    check(!find_stage(w, "attn_qkv") && !find_stage(w, "attn_gpu"), "the GDN layer emits no attention stages");
    // Exact bytes from the description's real weights (bf16 zeros, real sizes).
    const auto& desc = qwen_model.model->desc();
    auto nbytes = [&](int b) { return double(desc.weights[size_t(b)].t->nbytes); };
    int gdn = -1;
    for (int i = 0; i < desc.n_blocks; ++i) {
      if (desc.blocks[i].kind == FLYX_BLOCK_GDN) {
        gdn = i;
        break;
      }
    }
    check(gdn >= 0, "the tiny model really built a GDN block");
    if (gdn >= 0) {
      const auto& g = desc.blocks[gdn].gdn;
      // nk=1 nv=1 dk=8 dv=8 conv=2: channels=24, v=8.
      check(g.nk == 1 && g.nv == 1 && g.dk == 8 && g.dv == 8 && g.conv == 2, "the GDN block has the file's geometry");
      const double proj = nbytes(g.qkv) + nbytes(g.z) + nbytes(g.b) + nbytes(g.a) + nbytes(g.norm.w);
      const double conv = nbytes(g.conv_w);
      const double outb = nbytes(g.out) + nbytes(g.out_norm.w);
      const interfaces::WorkStage* qkv = find_stage(w, "gdn_qkv");
      const interfaces::WorkStage* gconv = find_stage(w, "gdn_conv");
      const interfaces::WorkStage* gout = find_stage(w, "gdn_o");
      if (qkv) check(near(qkv->bytes, proj + 2.0 * 32.0 * 32.0 * 2.0), "gdn_qkv bills the real projection bytes");
      if (gconv) check(near(gconv->bytes, conv + 2.0 * 32.0 * 24.0 * 2.0 * 2.0), "gdn_conv bills the real conv bytes");
      if (gout) check(near(gout->bytes, outb + 2.0 * 32.0 * (8.0 + 32.0) * 2.0), "gdn_o bills the real output bytes");
      const interfaces::WorkStage* grec = find_stage(w, "gdn_recur");
      if (grec) {
        check(near(grec->bytes, 2.0 * 32.0 * 64.0 * 4.0), "gdn_recur reads and writes the fp32 recurrent state");
        check(near(grec->flops, 6.0 * 32.0 * 64.0), "gdn_recur flops follow the state size");
      }
      check(stage_index(w, "gdn_qkv") < stage_index(w, "gdn_conv") &&
                stage_index(w, "gdn_conv") < stage_index(w, "gdn_recur") &&
                stage_index(w, "gdn_recur") < stage_index(w, "gdn_o"),
            "GDN stages run projection, conv, state update, output in order");
    }
  }

  if (qwen_model.model) {  // Hook: dense attention layer 1 matches the dims formula.
    auto in = tiny_input(1, 48, 256);
    const auto hooked = qwen_model.model->layer_work(in);
    const auto free = models::build_layer_work(in, tiny_qwen_dims_dense_attn());
    check(hooked.valid && free.valid, "dense attention hook and formula valid");
    check_stages_equal(hooked, free, "dense attention hook matches the dims formula at bf16");
    check(!find_stage(hooked, "qsa_index"), "dense attention emits no indexer stage");
  }

  if (qwen_model.model) {  // Hook: QSA layer 2 uses its own per-layer ratio + indexer.
    auto in = tiny_input(2, 64, 100000);
    in.shape.attention_q_tile_rows = 16;
    const auto hooked = qwen_model.model->layer_work(in);
    check(hooked.valid, "QSA hook valid");
    const interfaces::WorkStage* index = find_stage(hooked, "qsa_index");
    check(index, "the QSA layer emits indexer scoring work from its own indexer fields");
    // Per-row sparse pairs: sink 2 + keep 2 groups of 2 = 6 positions.
    check(near(hooked.gpu_attention_pairs + hooked.cpu_attention_pairs, 64.0 * 6.0),
          "the QSA layer counts its own sink + kept groups, capped by position");
    check(hooked.access_pattern_counted_by == interfaces::BytesCountedBy::estimate,
          "the per-tile union-of-groups estimate tags estimate");
    // Explicit GPU-host PCIe observation tags only its own partition: the CPU
    // partition is computed independently and keeps its own non-measurement tag.
    in.placement.gpu_kv_positions = 0;
    in.placement.cpu_kv_begin = 0;
    in.placement.cpu_kv_end = 10;
    in.placement.measured_gpu_pcie_kv_positions = 100.0;
    const auto measured = qwen_model.model->layer_work(in);
    check(measured.valid, "measured QSA hook valid");
    check(measured.gpu_pcie_kv_counted_by == interfaces::BytesCountedBy::measurement,
          "host-PCIe observation tags the host partition measurement");
    check(measured.cpu_ram_kv_counted_by != interfaces::BytesCountedBy::measurement,
          "CPU partition keeps its own non-measurement tag");
    check(measured.access_pattern_counted_by != interfaces::BytesCountedBy::measurement,
          "host-only observation never tags the whole pattern measured");
    const interfaces::WorkStage* khost = find_stage(measured, "kv_host_h2d");
    if (khost) check(near(khost->bytes, 100.0 * 2.0 * 2.0 * 8.0 * 2.0, 1e-9),
                     "explicit GPU-host observation sizes kv_host_h2d PCIe reads");
    const interfaces::WorkStage* mgpu = find_stage(measured, "attn_gpu");
    if (mgpu) check(near(mgpu->bytes, 2.0 * 64.0 * 32.0 * 2.0, 1e-9),
                    "attn_gpu keeps activation bytes only without modeled GPU VRAM read traffic");
    // Exact 81,920-byte QSA two-partition repro (host-PCIe + CPU): observing
    // CPU partition only leaves GPU-read host-RAM PCIe traffic (81,920 bytes)
    // estimated; neither gpu_pcie_kv_counted_by nor access_pattern_counted_by
    // may tag measurement.
    {
      interfaces::LayerDims qd;
      qd.hidden = 512;
      qd.n_heads = 8;
      qd.n_kv = 2;
      qd.head_dim = 64;
      qd.qsa_sink = 64;
      qd.qsa_keep = 4;
      qd.qsa_group = 16;
      interfaces::LayerWorkInput qi = tiny_input(0, 64, 128);
      qi.shape.attention_q_tile_rows = 64;
      qi.placement.gpu_kv_positions = 0;
      qi.placement.cpu_kv_begin = 0;
      qi.placement.cpu_kv_end = 32;
      qi.placement.measured_cpu_positions = 32.0;
      // No measured_gpu_pcie_kv_positions: GPU-read host-RAM PCIe stays estimated.
      const auto qw = models::build_layer_work(qi, qd);
      check(qw.valid, "81,920-byte QSA repro builds");
      check(near(qw.gpu_pcie_kv_bytes, 81920.0, 1e-6),
            "QSA GPU-read host-RAM PCIe partition computes 81,920 bytes");
      const interfaces::WorkStage* kh = find_stage(qw, "kv_host_h2d");
      check(kh != nullptr && near(kh->bytes, 81920.0, 1e-6),
            "kv_host_h2d stage carries the exact 81,920 bytes");
      check(qw.cpu_ram_kv_counted_by == interfaces::BytesCountedBy::measurement,
            "CPU partition tags measurement when observed");
      check(qw.gpu_pcie_kv_counted_by == interfaces::BytesCountedBy::estimate,
            "GPU-read host-RAM PCIe partition stays estimate when unobserved (never conflated with CPU)");
      check(qw.access_pattern_counted_by == interfaces::BytesCountedBy::estimate,
            "whole-pattern summary stays estimate when GPU-read host-RAM partition is estimated");
      // Observing GPU-read host-RAM PCIe too: with a modeled non-sink CPU
      // pair split (cpu_kv_end past sink=64), whole-pattern summary still
      // stays estimate; without a CPU segment, both observed partitions
      // yield measurement.
      auto qi_split = qi;
      qi_split.placement.cpu_kv_end = 96;
      qi_split.placement.measured_cpu_positions = 96.0;
      qi_split.placement.measured_gpu_pcie_kv_positions = 96.0;
      const auto all_split = models::build_layer_work(qi_split, qd);
      check(all_split.gpu_pcie_kv_counted_by == interfaces::BytesCountedBy::measurement,
            "GPU-read host-RAM PCIe tags measurement only when itself observed");
      check(all_split.access_pattern_counted_by == interfaces::BytesCountedBy::estimate,
            "modeled QSA pair split keeps whole-pattern summary as estimate");
      qi.placement.cpu_kv_end = 0;
      qi.placement.measured_cpu_positions = 0.0;
      qi.placement.measured_gpu_pcie_kv_positions = 128.0;
      const auto all_exact = models::build_layer_work(qi, qd);
      check(all_exact.access_pattern_counted_by == interfaces::BytesCountedBy::measurement,
            "host-PCIe and CPU partitions observed with no modeled pair split tags measurement");
      // Kernel is never copied from stage_id when unknown.
      check(kh != nullptr && kh->kernel.empty(), "unknown kernel stays empty, never copied from stage_id");
    }
  }

  if (moe_model.model) {  // Hook: MoE layer with router + routed experts.
    interfaces::ExpertRowCounts routing;
    routing.rows_per_expert = {{32.0, 0.0, 16.0, 16.0}};
    routing.counted_by = interfaces::BytesCountedBy::measurement;
    auto in = tiny_input(0, 32, 512);
    in.placement.gpu_experts = {0, 1};
    in.placement.cold_expert_indices = {2, 3};
    in.expert_rows = &routing;
    const auto hooked = moe_model.model->layer_work(in);
    const auto free = models::build_layer_work(in, tiny_qwen_dims_moe());
    check(hooked.valid && free.valid, "MoE hook and formula valid");
    check_stages_equal(hooked, free, "MoE hook matches the dims formula at bf16");
    check(hooked.routing_counted_by == interfaces::BytesCountedBy::measurement,
          "router-measured routing tags measurement");
    check(find_stage(hooked, "moe_router") && find_stage(hooked, "moe_gpu") && !find_stage(hooked, "ffn"),
          "the MoE layer emits router and experts, no dense FFN");
    // Missing routing, residency, or layer refuses.
    auto noroute = in;
    noroute.expert_rows = nullptr;
    check(!moe_model.model->layer_work(noroute).valid, "MoE without routing refuses");
    auto nores = in;
    nores.placement.cold_expert_indices = {2};
    check(!moe_model.model->layer_work(nores).valid, "MoE without complete residency refuses");
    auto nores2 = in;
    nores2.placement.gpu_experts = {0, 1, 2};
    nores2.placement.cold_expert_indices = {2, 3};
    check(!moe_model.model->layer_work(nores2).valid, "MoE with overlapping residency refuses");
  }

  {  // Finding 4 + Finding 2: exact per-request fused_decode geometry (with per-session
    // gpu_kv_positions and sliding_window) + layer_work_branch_points reporting.
    interfaces::LayerDims d = llama_dims();
    interfaces::LayerWorkInput in04 = llama_input(2, 0);
    in04.placement.gpu_kv_positions = 2;
    in04.shape.fused_request_count = 2;
    in04.shape.fused_requests[0] = {0, 1, 2};  // session 0: ctx=0, rows=1, dev_pos=2 -> 0 host reads
    in04.shape.fused_requests[1] = {4, 1, 2};  // session 0: ctx=4, rows=1, dev_pos=2 -> 3 host reads

    interfaces::LayerWorkInput in22 = llama_input(2, 0);
    in22.placement.gpu_kv_positions = 2;
    in22.shape.fused_request_count = 2;
    in22.shape.fused_requests[0] = {2, 1, 2};  // 1 host read
    in22.shape.fused_requests[1] = {2, 1, 2};  // 1 host read -> 2 total

    interfaces::LayerWork w04, w22;
    std::vector<interfaces::WorkStage> pool;
    models::build_layer_work_into(in04, d, w04, &pool);
    models::build_layer_work_into(in22, d, w22, &pool);
    const double kv_row = 2.0 * double(d.n_kv) * double(d.head_dim) * 2.0;
    check(w04.valid && w22.valid, "fused per-request build_layer_work_into valid");
    check(near(w04.gpu_pcie_kv_bytes, 3.0 * kv_row) && near(w22.gpu_pcie_kv_bytes, 2.0 * kv_row),
          "fused [0,4] reads 3 host KV positions while [2,2] reads 2 when host KV starts at 2");

    // Distinct per-session KV split inside the same fused launch:
    interfaces::LayerWorkInput in_mixed = in04;
    in_mixed.shape.fused_requests[1].gpu_kv_positions = 10;  // session 1 has KV on GPU -> 0 host reads
    interfaces::LayerWork w_mixed;
    models::build_layer_work_into(in_mixed, d, w_mixed, &pool);
    check(w_mixed.valid && near(w_mixed.gpu_pcie_kv_bytes, 0.0),
          "per-request session gpu_kv_positions controls host KV bytes per request");

    // Sliding-window fused [0, 8] (1 + 4 = 5 pairs) vs [4, 4] (4 + 4 = 8 pairs):
    interfaces::LayerDims sw = llama_dims();
    sw.sliding_window = 4;
    interfaces::LayerWorkInput sw08 = llama_input(2, 0);
    sw08.shape.fused_request_count = 2;
    sw08.shape.fused_requests[0] = {0, 1, 100};
    sw08.shape.fused_requests[1] = {8, 1, 100};
    interfaces::LayerWorkInput sw44 = llama_input(2, 0);
    sw44.shape.fused_request_count = 2;
    sw44.shape.fused_requests[0] = {4, 1, 100};
    sw44.shape.fused_requests[1] = {4, 1, 100};
    const auto w_sw08 = models::build_layer_work(sw08, sw);
    const auto w_sw44 = models::build_layer_work(sw44, sw);
    check(w_sw08.valid && w_sw44.valid && near(w_sw08.gpu_attention_pairs, 5.0) &&
              near(w_sw44.gpu_attention_pairs, 8.0),
          "sliding_window=4 fused [0,8] has 5 pairs while [4,4] has 8 pairs");

    // Real fused QSA per-request geometry + per-request KV write-back.
    // QSA with qsa_sink=2, qsa_keep=1, qsa_group=4:
    // - two 1-row requests at (0, 0) -> 1 + 1 = 2 attention pairs;
    // - two 1-row requests at (100, 100) -> (2+4) + (2+4) = 12 attention pairs.
    interfaces::LayerDims qsa_d = llama_dims();
    qsa_d.qsa_sink = 2;
    qsa_d.qsa_keep = 1;
    qsa_d.qsa_group = 4;
    interfaces::LayerWorkInput qsa00 = llama_input(2, 0);
    qsa00.shape.fused_request_count = 2;
    qsa00.shape.fused_requests[0] = {0, 1, 10};
    qsa00.shape.fused_requests[1] = {0, 1, 10};
    interfaces::LayerWorkInput qsa100 = llama_input(2, 0);
    qsa100.shape.fused_request_count = 2;
    qsa100.shape.fused_requests[0] = {100, 1, 10};
    qsa100.shape.fused_requests[1] = {100, 1, 10};
    const auto w_qsa00 = models::build_layer_work(qsa00, qsa_d);
    const auto w_qsa100 = models::build_layer_work(qsa100, qsa_d);
    check(w_qsa00.valid && w_qsa100.valid && near(w_qsa00.gpu_attention_pairs, 2.0) &&
              near(w_qsa100.gpu_attention_pairs, 12.0),
          "fused QSA (sink=2,keep=1,group=4): (0,0) -> 2 pairs and (100,100) -> 12 pairs");
    check(w_qsa100.gpu_pcie_kv_bytes > 0.0 && near(w_qsa00.gpu_pcie_kv_bytes, 0.0),
          "fused QSA reads host KV per request according to each request's context and gpu_kv_positions");

    // Per-request KV write-back accounting (GQA & QSA): req 0 fits on GPU (dev_pos=10, ctx=0, r=1),
    // req 1 spills to host (dev_pos=10, ctx=20, r=2) -> 1 GPU row + 2 host D2H rows!
    interfaces::LayerWorkInput wb_in = llama_input(3, 0);
    wb_in.shape.fused_request_count = 2;
    wb_in.shape.fused_requests[0] = {0, 1, 10};
    wb_in.shape.fused_requests[1] = {20, 2, 10};
    const auto w_wb_gqa = models::build_layer_work(wb_in, d);
    const auto w_wb_qsa = models::build_layer_work(wb_in, qsa_d);
    const interfaces::WorkStage* gqa_wb_gpu = find_stage(w_wb_gqa, "kv_writeback");
    const interfaces::WorkStage* gqa_wb_host = find_stage(w_wb_gqa, "kv_writeback_host");
    check(w_wb_gqa.valid && near(w_wb_gqa.kv_writeback_bytes, 3.0 * kv_row) &&
              near(w_wb_gqa.kv_writeback_host_bytes, 2.0 * kv_row) && gqa_wb_gpu != nullptr &&
              gqa_wb_gpu->device == interfaces::WorkStage::Device::gpu && near(gqa_wb_gpu->bytes, 1.0 * kv_row) &&
              gqa_wb_host != nullptr && gqa_wb_host->device == interfaces::WorkStage::Device::pcie_d2h &&
              near(gqa_wb_host->bytes, 2.0 * kv_row),
          "fused GQA splits per-request KV write-back between GPU (1 row) and host D2H (2 rows)");
    const interfaces::WorkStage* qsa_wb_host = find_stage(w_wb_qsa, "kv_writeback_host");
    check(w_wb_qsa.valid && near(w_wb_qsa.kv_writeback_bytes, 3.0 * kv_row) &&
              near(w_wb_qsa.kv_writeback_host_bytes, 2.0 * kv_row) && qsa_wb_host != nullptr &&
              qsa_wb_host->device == interfaces::WorkStage::Device::pcie_d2h &&
              near(qsa_wb_host->bytes, 2.0 * kv_row),
          "fused QSA splits per-request KV write-back between GPU (1 row) and host D2H (2 rows)");

    // Mixed fused KV write-back with batch-wide placement.write_kv_to_host = true
    // MUST still split per request (128 B host for 2 host rows, NOT 192 B for all 3 rows!),
    // while an explicit per-request mirror_kv_to_host = true bills that request's rows to host.
    interfaces::LayerWorkInput wb_batch_flag = wb_in;
    wb_batch_flag.placement.kv_bytes_per_pos = 64.0;
    wb_batch_flag.placement.write_kv_to_host = true;  // batch-wide flag ON must NOT override GPU-only request A
    const auto w_gqa_mixed = models::build_layer_work(wb_batch_flag, d);
    const auto w_qsa_mixed = models::build_layer_work(wb_batch_flag, qsa_d);
    const interfaces::WorkStage* gqa_mixed_host = find_stage(w_gqa_mixed, "kv_writeback_host");
    const interfaces::WorkStage* qsa_mixed_host = find_stage(w_qsa_mixed, "kv_writeback_host");
    check(w_gqa_mixed.valid && near(w_gqa_mixed.kv_writeback_bytes, 192.0) &&
              near(w_gqa_mixed.kv_writeback_host_bytes, 128.0) && gqa_mixed_host != nullptr &&
              near(gqa_mixed_host->bytes, 128.0),
          "fused GQA ignores batch-wide write_kv_to_host override: mixed 1 GPU + 2 host bills 128 B host (not 192 B)");
    check(w_qsa_mixed.valid && near(w_qsa_mixed.kv_writeback_bytes, 192.0) &&
              near(w_qsa_mixed.kv_writeback_host_bytes, 128.0) && qsa_mixed_host != nullptr &&
              near(qsa_mixed_host->bytes, 128.0),
          "fused QSA ignores batch-wide write_kv_to_host override: mixed 1 GPU + 2 host bills 128 B host (not 192 B)");

    // Two-state hosted KV copy (GQA & QSA):
    // Request A writes 1 row to GPU primary K/V (64 B GPU) AND mirrors a lower-bit
    // hosted copy (16 B/pos -> 16 B host); Request B writes 2 rows to host primary K/V
    // (128 B host, no copy). BOTH primary GPU write (64 B) AND combined host D2H
    // write (16 + 128 = 144 B) MUST be billed!
    interfaces::LayerWorkInput wb_mirror = wb_batch_flag;
    wb_mirror.shape.fused_requests[0].mirror_kv_to_host = true;
    wb_mirror.shape.fused_requests[0].host_copy_bytes_per_pos = 16.0;
    const auto w_gqa_mirror = models::build_layer_work(wb_mirror, d);
    const auto w_qsa_mirror = models::build_layer_work(wb_mirror, qsa_d);
    const interfaces::WorkStage* gqa_m_gpu = find_stage(w_gqa_mirror, "kv_writeback");
    const interfaces::WorkStage* gqa_m_host = find_stage(w_gqa_mirror, "kv_writeback_host");
    const interfaces::WorkStage* qsa_m_gpu = find_stage(w_qsa_mirror, "kv_writeback");
    const interfaces::WorkStage* qsa_m_host = find_stage(w_qsa_mirror, "kv_writeback_host");
    check(w_gqa_mirror.valid && gqa_m_gpu != nullptr && gqa_m_gpu->device == interfaces::WorkStage::Device::gpu &&
              near(gqa_m_gpu->bytes, 64.0) && gqa_m_host != nullptr &&
              gqa_m_host->device == interfaces::WorkStage::Device::pcie_d2h && near(gqa_m_host->bytes, 144.0) &&
              near(w_gqa_mirror.kv_writeback_host_bytes, 144.0) && near(w_gqa_mirror.kv_writeback_bytes, 208.0),
          "fused GQA two-state hosted copy bills BOTH 64 B primary GPU AND 144 B host D2H (16 B copy + 128 B primary)");
    check(w_qsa_mirror.valid && qsa_m_gpu != nullptr && qsa_m_gpu->device == interfaces::WorkStage::Device::gpu &&
              near(qsa_m_gpu->bytes, 64.0) && qsa_m_host != nullptr &&
              qsa_m_host->device == interfaces::WorkStage::Device::pcie_d2h && near(qsa_m_host->bytes, 144.0) &&
              near(w_qsa_mirror.kv_writeback_host_bytes, 144.0) && near(w_qsa_mirror.kv_writeback_bytes, 208.0),
          "fused QSA two-state hosted copy bills BOTH 64 B primary GPU AND 144 B host D2H (16 B copy + 128 B primary)");

    // Missing/zero host_copy_bytes_per_pos with mirror_kv_to_host=true MUST refuse explicitly!
    interfaces::LayerWorkInput wb_missing_width = wb_batch_flag;
    wb_missing_width.shape.fused_requests[0].mirror_kv_to_host = true;
    wb_missing_width.shape.fused_requests[0].host_copy_bytes_per_pos = 0.0;
    const auto w_refused_gqa = models::build_layer_work(wb_missing_width, d);
    const auto w_refused_qsa = models::build_layer_work(wb_missing_width, qsa_d);
    check(!w_refused_gqa.valid && w_refused_gqa.error.find("host_kv_copy_bytes_per_pos") != std::string::npos &&
              !w_refused_qsa.valid && w_refused_qsa.error.find("host_kv_copy_bytes_per_pos") != std::string::npos,
          "fused mirror_kv_to_host=true with missing/zero host_copy_bytes_per_pos refuses explicitly (" +
              w_refused_gqa.error + ")");

    // Consistent single-request two-state KV write-back (primary split by gpu_kv_positions + hosted copy):
    {
      interfaces::LayerWorkInput s_in = llama_input(4, 8);  // positions [8, 12), gpu_kv_positions=10 -> 2 GPU + 2 host
      s_in.placement.gpu_kv_positions = 10;
      s_in.placement.kv_bytes_per_pos = 64.0;
      s_in.placement.has_host_kv_copy = true;
      s_in.placement.host_kv_copy_bytes_per_pos = 16.0;
      const auto sw_ok = models::build_layer_work(s_in, d);
      const interfaces::WorkStage* s_gpu = find_stage(sw_ok, "kv_writeback");
      const interfaces::WorkStage* s_host = find_stage(sw_ok, "kv_writeback_host");
      check(sw_ok.valid && s_gpu != nullptr && s_gpu->device == interfaces::WorkStage::Device::gpu &&
                near(s_gpu->bytes, 128.0) && s_host != nullptr &&
                s_host->device == interfaces::WorkStage::Device::pcie_d2h && near(s_host->bytes, 192.0) &&
                near(sw_ok.kv_writeback_host_bytes, 192.0) && near(sw_ok.kv_writeback_bytes, 320.0),
            "single-request two-state hosted copy bills 128 B primary GPU + 192 B host D2H (128 B primary + 64 B copy)");
      s_in.placement.host_kv_copy_bytes_per_pos = 0.0;
      const auto sw_bad = models::build_layer_work(s_in, d);
      check(!sw_bad.valid && sw_bad.error.find("host_kv_copy_bytes_per_pos") != std::string::npos,
            "single-request has_host_kv_copy=true with missing/zero width refuses explicitly");
    }

    // Full formal-quote fused path: MemoryTable -> CandidateSource -> PassPricer -> PlanTable::build(fused_decode)
    // with the real models::build_layer_work_into hook!
    // MemoryTable / CandidateSource sets layer-level write_kv_to_host = true (since host KV exists),
    // Session 0 has kv_device_positions=10 (ctx=0, rows=1 -> fits on GPU),
    // Session 1 has kv_device_positions=10 (ctx=20, rows=2 -> spills to host),
    // kv_bytes_per_pos = 64 B, and pcie_d2h series gives 1 ms per byte so D2H ms == kv_writeback_host_bytes!
    {
      const flyx_seq_layout layout{256, 10, FLYX_KV_AUTO, 2, 0, 0};
      const std::string cid3 = plan::format_candidate_id(1, 0, 10, 0, 0, interfaces::PrefillOrder::pass_by_pass,
                                                         interfaces::ColdExpertPath::gpu_reads_ram, std::nullopt, 3);
      test::FakeSizingProvider be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 8ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 32ull << 30;
        s.disk_staging_budget = 4ull << 30;
        return s;
      };
      be.supported_candidates = [](const flyx_seq_layout& lay) -> std::optional<std::vector<plan::QuoteRequest>> {
        plan::QuoteRequest r;
        r.layout = lay;
        r.layout.strata_from = 0;
        r.gpu_layers = 1;
        r.gpu_experts_per_layer = 0;
        r.rows_per_pass = 3;
        r.order = interfaces::PrefillOrder::pass_by_pass;
        r.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
        r.committed_sessions = 2;
        return std::vector<plan::QuoteRequest>{r};
      };
      be.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = 64ull << 20;
        return m;
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = 640;
        s.host = 16384;  // host KV spillover exists -> CandidateSource sets layer write_kv_to_host=true
        s.pinned = 16384;
        s.device_positions = 10;
        return s;
      };
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 1ull << 20; };
      be.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t(0), uint64_t(0)};
      };

      test::ObservedMemoryTable mt(be);
      {
        plan::MemoryEntry en;
        en.layer = 0;
        en.kind = plan::MemoryEntry::Kind::whole_layer;
        plan::MemoryTableTestAccess::set_entries(mt, {en});
        plan::MemorySizeCalculator shape;
        shape.moe_visits = 0;
        shape.topk = 0;
        shape.experts = 0;
        shape.expert_bytes = 0;
        plan::MemoryTableTestAccess::set_size_calculator(mt, shape);
      }
      plan::QuoteRequest req3;
      req3.layout = layout;
      req3.gpu_layers = 1;
      req3.gpu_experts_per_layer = 0;
      req3.rows_per_pass = 3;
      req3.order = interfaces::PrefillOrder::pass_by_pass;
      req3.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
      req3.committed_sessions = 2;
      req3.current_candidate_id = cid3;
      req3.source_layout = req3.layout;
      std::string mt_diag;
      const auto mn = mt.memory_needed(req3, &mt_diag);
      check(mn.has_value() && !mn->candidates.empty(), "formal-quote mixed fused KV: L2 quote succeeds (" + mt_diag + ")");

      plan::BakedState baked;
      baked.residency = {plan::LayerResidency{true, 0, 10}};
      baked.layer_static = {plan::LayerStatic{0, 0, 64.0, 0, /*write_kv_to_host=*/true}};
      baked.session_kv_layouts = {{10}, {10}};
      baked.session_kv_mirror_to_host = {{false}, {false}};
      baked.shared_row_buffers = 3;
      baked.start_candidate_id = cid3;
      baked.end_candidate_id = cid3;
      baked.memory_table_version = mn ? mn->candidates[0].quote_version : 1;
      baked.speed_table_version = 1;
      baked.cpu_threads = 1;

      const std::vector<plan::OffloadPlan> quoted = {plan::make_uniform_plan(1, true, 0, 3)};
      check(mn.has_value() && !mn->candidates.empty() && mn->candidates[0].session.pinned_ram_bytes > 0,
            "formal-quote mixed fused KV: L2 quote carries host KV bytes");
      baked.cached_graph_plans = {quoted[0]};

      // Build exact SpeedTable for all stages emitted by models::build_layer_work_into on `d`:
      // every GPU / PCIe H2D stage has tiny cost (1e-6 ms), while PCIe D2H (kv_writeback_host)
      // has exact 1.0 ms per byte so total pass_ms == kv_writeback_host_bytes (+ tiny epsilon)!
      interfaces::LayerDims ld = d;
      auto layer_into = [ld](int /*layer*/, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                             std::vector<interfaces::WorkStage>* pool) -> bool {
        models::build_layer_work_into(in, ld, out, pool);
        for (auto& ws : out.stages) {
          if (ws.device == interfaces::WorkStage::Device::gpu && ws.kernel.empty()) ws.kernel = ws.stage_id;
        }
        return out.valid;
      };

      interfaces::LayerWorkInput probe_in = llama_input(3, 0);
      probe_in.placement.kv_bytes_per_pos = 64.0;
      probe_in.placement.gpu_kv_positions = 10;
      probe_in.shape.fused_request_count = 2;
      probe_in.shape.fused_requests[0] = {0, 1, 10, false};
      probe_in.shape.fused_requests[1] = {20, 2, 10, false};
      interfaces::LayerWork probe_w;
      check(layer_into(0, probe_in, probe_w, nullptr), "formal-quote mixed fused KV: probe build_layer_work valid");

      plan::SpeedTable sp;
      sp.version = 1;
      std::string sp_diag;
      for (const auto& st : probe_w.stages) {
        plan::MeasurementSeries s;
        s.batch = plan::BatchKind::fused_decode;
        s.device = st.device;
        s.precision = st.precision;
        s.kernel = st.kernel;
        s.dims = st.dims;
        s.cpu_threads = 1;
        if (st.device == interfaces::WorkStage::Device::pcie_d2h) {
          s.varies = plan::MeasurementSeries::Varies::bytes;
          s.host_memory_class = plan::HostMemoryClass::pinned;
          s.kernel.clear();
          s.dims = interfaces::LayerDims{};
          s.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 16.0, 16.0, 16.0, 4, 16.0});
          s.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 256.0, 256.0, 256.0, 4, 256.0});
        } else if (st.device == interfaces::WorkStage::Device::pcie_h2d) {
          s.varies = plan::MeasurementSeries::Varies::bytes;
          s.host_memory_class = plan::HostMemoryClass::pinned;
          s.kernel.clear();
          s.dims = interfaces::LayerDims{};
          s.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 1.0, 1e-6, 1e-6, 4, 1.0});
          s.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 1e9, 1e-6, 1e-6, 4, 1e9});
        } else {
          for (int ctx : {0, 20}) {
            plan::MeasurementSeries s2 = s;
            s2.varies = plan::MeasurementSeries::Varies::rows;
            s2.fixed_context_pos = ctx;
            s2.points.push_back(plan::MeasurementSeries::Point{1, ctx, ctx, 1.0, 1e-6, 1e-6, 4, 1.0});
            s2.points.push_back(plan::MeasurementSeries::Point{3, ctx, ctx, 1e18, 1e-6, 1e-6, 4, 1e18});
            plan::insert_measurement_series(sp, s2, &sp_diag);
          }
          continue;
        }
        plan::insert_measurement_series(sp, s, &sp_diag);
      }
      sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
      sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};
      sp.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "graph", false};

      const plan::RequestShape reqs[] = {{1, 0}, {2, 1}};
      const plan::SessionKv kv[] = {{0, 0}, {1, 20}};
      const auto fk = plan::make_work_key(reqs);

      plan::PlanDomain dom;
      dom.kind = plan::BatchKind::fused_decode;
      dom.rows_max = 3;
      dom.ctx_max = 256;

      plan::TimeSource ts(sp, plan::BatchKind::fused_decode);
      plan::MoveCost moves(ts);
      plan::PickScratch sc;
      std::string missing;

      // Case A: default (session 0 NOT mirrored to host) -> ~128 ms (2 host rows * 64 B), NOT 192 ms!
      plan::PassPricer pricer_nomirror(baked, sp, plan::BatchKind::fused_decode, layer_into, 1);
      const auto pt_nomirror = plan::PlanPrices::build(dom, quoted, pricer_nomirror, moves, plan::choose, &missing);
      check(pt_nomirror.has_value(), "formal-quote mixed fused KV: PlanPrices built without mirror (" + missing + ")");
      if (pt_nomirror) {
        pt_nomirror->init_scratch(sc);
        const auto pick_nomirror = plan::pick_offload_plan(*pt_nomirror, fk, sc, {kv});
        check(pick_nomirror.plan != nullptr && std::fabs(sc.picked_total_ms - 128.0) < 1e-3,
              "formal-quote fused path bills 128 B host D2H (not 192 B) even with layer write_kv_to_host=true (plan=" +
                  std::string(pick_nomirror.plan ? "ok" : "null") + " reason=" +
                  std::to_string(int(pick_nomirror.no_plan)) + " ms=" + std::to_string(sc.picked_total_ms) + ")");
      }

      // Case B: session 0 mirrors a lower-bit hosted copy (16 B/pos) IN ADDITION TO its
      // 64 B primary GPU write-back -> host D2H bills 16 + 128 = 144 B (144 ms) while primary
      // GPU kv_writeback (64 B) is still emitted and priced!
      baked.session_kv_mirror_to_host = {{true}, {false}};
      baked.session_kv_host_copy_bytes_per_pos = {{16.0}, {0.0}};
      plan::PassPricer pricer_mirror(baked, sp, plan::BatchKind::fused_decode, layer_into, 1);
      const auto pt_mirror = plan::PlanPrices::build(dom, quoted, pricer_mirror, moves, plan::choose, &missing);
      check(pt_mirror.has_value(), "formal-quote mixed fused KV: PlanPrices built with hosted copy (" + missing + ")");
      if (pt_mirror) {
        pt_mirror->init_scratch(sc);
        const auto pick_mirror = plan::pick_offload_plan(*pt_mirror, fk, sc, {kv});
        check(pick_mirror.plan != nullptr && std::fabs(sc.picked_total_ms - 144.0) < 1e-3,
              "formal-quote fused path bills 144 B host D2H (16 B copy + 128 B primary) while keeping primary GPU write (" +
                  std::string(pick_mirror.plan ? "ok" : "null") + " reason=" +
                  std::to_string(int(pick_mirror.no_plan)) + " ms=" + std::to_string(sc.picked_total_ms) + ")");
      }

      // Case C: session 0 sets mirror_kv_to_host=true WITHOUT host_copy_bytes_per_pos -> refuses!
      baked.session_kv_host_copy_bytes_per_pos = {{0.0}, {0.0}};
      plan::PassPricer pricer_missing_copy(baked, sp, plan::BatchKind::fused_decode, layer_into, 1);
      const auto pt_missing_copy = plan::PlanPrices::build(dom, quoted, pricer_missing_copy, moves, plan::choose, &missing);
      if (pt_missing_copy) {
        pt_missing_copy->init_scratch(sc);
        const auto pick_missing = plan::pick_offload_plan(*pt_missing_copy, fk, sc, {kv});
        check(pick_missing.plan == nullptr,
              "formal-quote fused path refuses when session_kv_mirror_to_host=true lacks host_copy_bytes_per_pos");
      } else {
        check(true, "formal-quote fused path refused at build when host_copy_bytes_per_pos missing");
      }
    }

    // layer_work_branch_points reports KV boundary, sliding window, and FLYX_MAX_ROWS:
    interfaces::LayerPlacementInput bp_pl;
    bp_pl.gpu_kv_positions = 64;
    const auto bp = models::layer_work_branch_points(sw, bp_pl, 128, 256);
    auto has_c = [&](int64_t x) { return std::find(bp.ctx_edges.begin(), bp.ctx_edges.end(), x) != bp.ctx_edges.end(); };
    auto has_r = [&](int x) { return std::find(bp.row_edges.begin(), bp.row_edges.end(), x) != bp.row_edges.end(); };
    check(has_c(64) && has_c(4) && has_r(FLYX_MAX_ROWS) && has_r(FLYX_MAX_ROWS + 1),
          "layer_work_branch_points reports gpu_kv_positions, sliding_window, and FLYX_MAX_ROWS edges");
  }

  // Item 1: Closed-form piecewise attention sums vs test-only per-row reference oracle.
  {
    auto gqa_oracle = [](int64_t p, int64_t r, int64_t sw, int64_t cb, int64_t ce) {
      double gpu = 0.0, cpu = 0.0;
      for (int64_t i = 0; i < r; ++i) {
        const int64_t pos = p + i;
        int64_t span = pos + 1;
        if (sw > 0) span = std::min(span, sw);
        const int64_t lo = sw > 0 ? std::max<int64_t>(0, pos + 1 - sw) : 0;
        const int64_t hi = pos + 1;
        const int64_t c = std::max<int64_t>(0, std::min(hi, ce) - std::max(lo, cb));
        cpu += double(c);
        gpu += double(span - c);
      }
      return std::pair<double, double>{gpu, cpu};
    };
    auto qsa_oracle = [](int64_t p, int64_t r, int64_t sw, int64_t sink, int64_t keep, int64_t group, int64_t cb,
                         int64_t ce) {
      double gpu = 0.0, cpu = 0.0;
      for (int64_t i = 0; i < r; ++i) {
        const int64_t pos = p + i;
        const int64_t wl = sw > 0 ? std::max<int64_t>(0, pos + 1 - sw) : 0;
        const int64_t avail = pos + 1 - wl;
        const int64_t st = std::min(sink, avail);
        const int64_t ns = avail - st;
        const int64_t sel = std::min(ns, keep * group);
        const double pairs = double(st + sel);
        const double cs = double(std::max<int64_t>(0, std::min(wl + st, ce) - std::max(wl, cb)));
        double cn = cs;
        if (ns > 0) {
          const double cns = double(std::max<int64_t>(0, std::min(pos + 1, ce) - std::max(wl + st, cb)));
          cn += cns * double(sel) / double(ns);
        }
        cpu += cn;
        gpu += pairs - cn;
      }
      return std::pair<double, double>{gpu, cpu};
    };

    // Deterministic edge sweep across causal, sliding window, QSA token_budget, and CPU KV boundaries.
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    auto next_u32 = [&]() -> uint32_t {
      rng ^= rng >> 12;
      rng ^= rng << 25;
      rng ^= rng >> 27;
      return uint32_t((rng * 2685821657736338717ull) >> 32);
    };

    bool gqa_all_ok = true;
    for (int tc = 0; tc < 120; ++tc) {
      interfaces::LayerDims d;
      d.hidden = 128;
      d.inter = 256;
      d.n_heads = 4;
      d.n_kv = 2;
      d.head_dim = 32;
      const int sw_choices[] = {0, 0, 8, 32, 64, 128};
      d.sliding_window = sw_choices[tc % 6];
      const int p = (tc < 12) ? (tc * 7) : int(next_u32() % 512);
      const int r = (tc < 12) ? (1 + tc * 13) : int(1 + next_u32() % 300);
      const int cb = (tc % 3 == 0) ? 0 : int(next_u32() % 256);
      const int ce = (tc % 3 == 0) ? 0 : (cb + int(next_u32() % 256));

      interfaces::LayerWorkInput in;
      in.layer_index = 0;
      in.shape.rows = r;
      in.shape.context_pos = p;
      in.placement.gpu_kv_positions = 4096;
      in.placement.cpu_kv_begin = cb;
      in.placement.cpu_kv_end = ce;
      interfaces::LayerWork lw;
      models::build_layer_work_into(in, d, lw);
      const auto [want_gpu, want_cpu] = gqa_oracle(p, r, d.sliding_window, cb, ce);
      if (!lw.valid || std::fabs(lw.gpu_attention_pairs - want_gpu) > 1e-9 * std::max(1.0, want_gpu) ||
          std::fabs(lw.cpu_attention_pairs - want_cpu) > 1e-9 * std::max(1.0, want_cpu)) {
        gqa_all_ok = false;
        break;
      }
    }
    check(gqa_all_ok, "closed-form GQA pairs match per-row oracle across 120 causal/sliding-window/CPU-KV cases");

    // Fused GQA multi-request closed form vs per-row oracle.
    {
      interfaces::LayerDims d;
      d.hidden = 128;
      d.inter = 256;
      d.n_heads = 4;
      d.n_kv = 2;
      d.head_dim = 32;
      d.sliding_window = 64;
      interfaces::LayerWorkInput in;
      in.layer_index = 0;
      in.shape.rows = 12;
      in.shape.context_pos = 0;
      in.shape.fused_request_count = 3;
      in.shape.fused_requests[0] = {10, 4, 4096, false, 0.0};
      in.shape.fused_requests[1] = {60, 5, 4096, false, 0.0};
      in.shape.fused_requests[2] = {200, 3, 4096, false, 0.0};
      in.placement.gpu_kv_positions = 4096;
      in.placement.cpu_kv_begin = 20;
      in.placement.cpu_kv_end = 150;
      interfaces::LayerWork lw;
      models::build_layer_work_into(in, d, lw);
      double want_gpu = 0.0, want_cpu = 0.0;
      for (int k = 0; k < 3; ++k) {
        auto [g, c] = gqa_oracle(in.shape.fused_requests[size_t(k)].context_pos,
                                 in.shape.fused_requests[size_t(k)].rows, d.sliding_window, 20, 150);
        want_gpu += g;
        want_cpu += c;
      }
      check(lw.valid && std::fabs(lw.gpu_attention_pairs - want_gpu) <= 1e-9 &&
                std::fabs(lw.cpu_attention_pairs - want_cpu) <= 1e-9,
            "closed-form fused GQA pairs match per-row oracle");
    }

    // QSA closed form vs per-row oracle across sink, token_budget, sliding window, and harmonic CPU KV cases.
    bool qsa_all_ok = true;
    for (int tc = 0; tc < 120; ++tc) {
      interfaces::LayerDims d;
      d.hidden = 128;
      d.inter = 256;
      d.n_heads = 4;
      d.n_kv = 2;
      d.head_dim = 32;
      d.qsa_sink = (tc % 4 == 0) ? 0 : 4;
      d.qsa_keep = 4;
      d.qsa_group = 8;  // token_budget = sink + 32
      const int sw_choices[] = {0, 0, 20, 64, 128};
      d.sliding_window = sw_choices[tc % 5];
      const int p = (tc < 10) ? (tc * 5) : int(next_u32() % 400);
      const int r = (tc < 10) ? (1 + tc * 17) : int(1 + next_u32() % 300);
      const int cb = (tc % 3 == 0) ? 0 : int(next_u32() % 200);
      const int ce = (tc % 3 == 0) ? 0 : (cb + int(next_u32() % 200));

      interfaces::LayerWorkInput in;
      in.layer_index = 0;
      in.shape.rows = r;
      in.shape.context_pos = p;
      in.placement.gpu_kv_positions = 4096;
      in.placement.cpu_kv_begin = cb;
      in.placement.cpu_kv_end = ce;
      in.placement.measured_gpu_pcie_kv_positions = 0.0;
      in.placement.measured_cpu_positions = 0.0;
      interfaces::LayerWork lw;
      models::build_layer_work_into(in, d, lw);
      const auto [want_gpu, want_cpu] = qsa_oracle(p, r, d.sliding_window, d.qsa_sink, d.qsa_keep, d.qsa_group, cb, ce);
      if (!lw.valid || std::fabs(lw.gpu_attention_pairs - want_gpu) > 1e-9 * std::max(1.0, want_gpu) ||
          std::fabs(lw.cpu_attention_pairs - want_cpu) > 1e-9 * std::max(1.0, want_cpu)) {
        qsa_all_ok = false;
        break;
      }
    }
    check(qsa_all_ok, "closed-form QSA pairs match per-row oracle across 120 sink/budget/window/CPU-KV cases");
  }

  // Item 2: Scalar (E[D], E[T]) pricing mode matches full per-expert layer_work (same single source of truth).
  {
    interfaces::LayerDims moe_d;
    moe_d.hidden = 256;
    moe_d.n_heads = 4;
    moe_d.n_kv = 2;
    moe_d.head_dim = 64;
    moe_d.n_experts = 64;
    moe_d.top_k = 8;
    moe_d.expert_inter = 128;
    moe_d.shared_inter = 128;
    moe_d.moe_expert_one_bytes = 98304.0;

    bool scalar_eq_ok = true;
    for (auto cold_path : {interfaces::ColdExpertPath::gpu_reads_ram, interfaces::ColdExpertPath::cpu,
                           interfaces::ColdExpertPath::gpu_and_cpu}) {
      for (int resident : {0, 40, 64}) {
        for (int rows : {1, 8, 64}) {
          plan::ExpertTouchSource ets;
          ets.set_layer(0, moe_d.n_experts, moe_d.top_k);
          const plan::ExpertTouch touch = ets.expert_touch(0, resident, rows);

          interfaces::LayerWorkInput full_in;
          full_in.layer_index = 0;
          full_in.shape.rows = rows;
          full_in.shape.context_pos = 128;
          full_in.placement.gpu_kv_positions = 4096;
          full_in.placement.cold_path = cold_path;
          full_in.placement.stream_weights = (resident < moe_d.n_experts);
          if (full_in.placement.stream_weights) full_in.placement.weight_upload_bytes = 0.0;
          for (int e = 0; e < moe_d.n_experts; ++e) {
            if (e < resident) full_in.placement.gpu_experts.push_back(e);
            else full_in.placement.cold_expert_indices.push_back(e);
          }
          interfaces::ExpertRowCounts rc;
          rc.rows_per_expert.resize(1);
          rc.rows_per_expert[0] = plan::bound_rows_per_expert(
              moe_d.n_experts, moe_d.top_k, rows, full_in.placement.gpu_experts,
              full_in.placement.cold_expert_indices, touch);
          rc.counted_by = interfaces::BytesCountedBy::bound;
          full_in.expert_rows = &rc;

          interfaces::LayerWork full_lw;
          models::build_layer_work_into(full_in, moe_d, full_lw);

          interfaces::LayerWorkInput scalar_in;
          scalar_in.layer_index = 0;
          scalar_in.shape = full_in.shape;
          scalar_in.placement = full_in.placement;
          scalar_in.placement.gpu_experts.clear();
          scalar_in.placement.cold_expert_indices.clear();
          scalar_in.expert_rows = nullptr;
          scalar_in.scalar_experts =
              plan::scalar_expert_summary(moe_d.n_experts, moe_d.top_k, rows, resident, touch);

          interfaces::LayerWork scalar_lw;
          models::build_layer_work_into(scalar_in, moe_d, scalar_lw);

          if (!full_lw.valid || !scalar_lw.valid || full_lw.stages.size() != scalar_lw.stages.size() ||
              full_lw.routing_counted_by != scalar_lw.routing_counted_by) {
            scalar_eq_ok = false;
            break;
          }
          for (size_t si = 0; si < full_lw.stages.size(); ++si) {
            const auto& a = full_lw.stages[si];
            const auto& b = scalar_lw.stages[si];
            if (a.stage_id != b.stage_id || a.device != b.device || a.kernel != b.kernel ||
                a.depends_on != b.depends_on || a.needs_sync != b.needs_sync ||
                a.needs_copy_start != b.needs_copy_start || a.releases_weight_buffer != b.releases_weight_buffer ||
                std::fabs(a.bytes - b.bytes) > 1e-6 * std::max(1.0, a.bytes) ||
                std::fabs(a.flops - b.flops) > 1e-6 * std::max(1.0, a.flops)) {
              scalar_eq_ok = false;
              break;
            }
            if (a.stage_id == "moe_cpu") {
              // Executor mode populates per-expert CpuWorkItem list; scalar pricing mode skips it.
              if (a.cpu_items.empty() || !b.cpu_items.empty()) {
                scalar_eq_ok = false;
                break;
              }
            }
          }
          if (!scalar_eq_ok) break;
        }
        if (!scalar_eq_ok) break;
      }
      if (!scalar_eq_ok) break;
    }
    check(scalar_eq_ok,
          "scalar (E[D], E[T]) pricing mode matches full per-expert layer_work across all cold_paths, residencies, and rows");

    // Invalid scalar_experts refuses cleanly.
    interfaces::LayerWorkInput bad_in;
    bad_in.layer_index = 0;
    bad_in.shape.rows = 1;
    bad_in.shape.context_pos = 0;
    bad_in.placement.gpu_kv_positions = 4096;
    bad_in.scalar_experts = interfaces::LayerWorkInput::ScalarExpertSummary{70, 1.0, 8.0, 0.0, 0.0};
    interfaces::LayerWork bad_lw;
    models::build_layer_work_into(bad_in, moe_d, bad_lw);
    check(!bad_lw.valid, "scalar_experts with resident_count > n_experts refuses cleanly");

    // Section 5 Table item c: gpu_and_cpu cold accounting (zero, intermediate,
    // full CPU share on the same nonempty route, plus all-hot route).
    {
      auto run_share = [&](double share, bool all_hot) {
        interfaces::LayerWorkInput in;
        in.layer_index = 0;
        in.shape.rows = 2;
        in.shape.context_pos = 64;
        in.placement.gpu_kv_positions = 4096;
        in.placement.cold_path = interfaces::ColdExpertPath::gpu_and_cpu;
        in.placement.cpu_cold_share = share;
        for (int e = 0; e < moe_d.n_experts; ++e) {
          if (e < 32) in.placement.gpu_experts.push_back(e);
          else in.placement.cold_expert_indices.push_back(e);
        }
        interfaces::ExpertRowCounts rc;
        rc.rows_per_expert.assign(1, std::vector<double>(size_t(moe_d.n_experts), 0.0));
        if (all_hot) {
          for (int e = 0; e < 8; ++e) rc.rows_per_expert[0][size_t(e)] = 2.0;  // 16 hot pairs, 0 cold
        } else {
          for (int e = 0; e < 4; ++e) rc.rows_per_expert[0][size_t(e)] = 1.5;       // 6 hot pairs
          for (int e = 32; e < 37; ++e) rc.rows_per_expert[0][size_t(e)] = 2.0;     // 10 cold pairs
        }
        rc.counted_by = interfaces::BytesCountedBy::measurement;
        in.expert_rows = &rc;
        return models::build_layer_work(in, moe_d);
      };

      const auto w0 = run_share(0.0, false);
      check(w0.valid && std::fabs(w0.moe_hot_pairs - 6.0) <= 1e-9 &&
                std::fabs(w0.moe_gpu_cold_pairs - 10.0) <= 1e-9 && std::fabs(w0.moe_cpu_cold_pairs) <= 1e-9,
            "item c share=0.0: exact pair conservation (6 hot, 10 gpu_cold, 0 cpu_cold)");
      check(find_stage(w0, "moe_cold_h2d") != nullptr && find_stage(w0, "moe_cpu") == nullptr &&
                find_stage(w0, "moe_merge") == nullptr,
            "item c share=0.0: routes all cold pairs to GPU mapped path without CPU/merge stages");

      const auto wmid = run_share(0.4, false);
      check(wmid.valid && std::fabs(wmid.moe_hot_pairs - 6.0) <= 1e-9 &&
                std::fabs(wmid.moe_gpu_cold_pairs - 6.0) <= 1e-9 &&
                std::fabs(wmid.moe_cpu_cold_pairs - 4.0) <= 1e-9 &&
                std::fabs(wmid.moe_gpu_cold_bytes + wmid.moe_cpu_cold_bytes - 5.0 * moe_d.moe_expert_one_bytes) <= 1e-6,
            "item c share=0.4: exact pair and byte conservation across GPU and CPU branches");
      const auto* mid_d2h = find_stage(wmid, "moe_d2h");
      const auto* mid_cpu = find_stage(wmid, "moe_cpu");
      const auto* mid_h2d = find_stage(wmid, "moe_h2d");
      const auto* mid_cold = find_stage(wmid, "moe_cold_h2d");
      const auto* mid_merge = find_stage(wmid, "moe_merge");
      check(mid_d2h && mid_cpu && mid_h2d && mid_cold && mid_merge && mid_merge->stable_merge_order &&
                wmid.moe_mailbox_bytes > 0.0,
            "item c share=0.4: emits both GPU cold and CPU mailbox/compute/return branches joining at stable merge");

      const auto wfull = run_share(1.0, false);
      check(wfull.valid && std::fabs(wfull.moe_gpu_cold_pairs) <= 1e-9 &&
                std::fabs(wfull.moe_cpu_cold_pairs - 10.0) <= 1e-9 &&
                find_stage(wfull, "moe_cold_h2d") == nullptr && find_stage(wfull, "moe_cpu") != nullptr &&
                find_stage(wfull, "moe_merge") != nullptr,
            "item c share=1.0: routes all cold pairs to CPU + merge without GPU cold transfer");

      const auto whot = run_share(0.5, true);
      check(whot.valid && std::fabs(whot.moe_hot_pairs - 16.0) <= 1e-9 &&
                std::fabs(whot.moe_gpu_cold_pairs) <= 1e-9 && std::fabs(whot.moe_cpu_cold_pairs) <= 1e-9 &&
                find_stage(whot, "moe_cold_h2d") == nullptr && find_stage(whot, "moe_cpu") == nullptr &&
                find_stage(whot, "moe_merge") == nullptr,
            "item c all-hot route: emits zero cold stages on both GPU and CPU");
    }

    // Section 5 Table item d: staged_projection_hold vs route_gather vs direct_mapped vs predicted_prefetch.
    {
      auto run_mode = [&](interfaces::ColdExpertAccessMode mode, bool hold) {
        interfaces::LayerWorkInput in;
        in.layer_index = 0;
        in.shape.rows = 2;
        in.shape.context_pos = 64;
        in.placement.gpu_kv_positions = 4096;
        in.placement.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
        in.placement.cold_access_mode = mode;
        in.placement.hold_cold_projections = hold;
        in.placement.separate_gate_up = true;
        in.placement.staged_gate_bytes = 8e6;
        in.placement.staged_up_bytes = 8e6;
        in.placement.staged_down_bytes = 8e6;
        in.placement.cold_backing_pages = 12;
        in.placement.predicted_prefetch_hit_rate = 0.75;
        for (int e = 0; e < moe_d.n_experts; ++e) {
          if (e < 32) in.placement.gpu_experts.push_back(e);
          else in.placement.cold_expert_indices.push_back(e);
        }
        interfaces::ExpertRowCounts rc;
        rc.rows_per_expert.assign(1, std::vector<double>(size_t(moe_d.n_experts), 0.0));
        rc.rows_per_expert[0][32] = 1.0;
        rc.rows_per_expert[0][33] = 1.0;  // sparse: only 2 cold experts active out of 32!
        rc.counted_by = interfaces::BytesCountedBy::measurement;
        in.expert_rows = &rc;
        return models::build_layer_work(in, moe_d);
      };

      const auto w_hold = run_mode(interfaces::ColdExpertAccessMode::staged_projection_hold, true);
      const auto* hg = find_stage(w_hold, "moe_hold_gate");
      const auto* hu = find_stage(w_hold, "moe_hold_up");
      const auto* hd = find_stage(w_hold, "moe_hold_down");
      const auto* mg = find_stage(w_hold, "moe_gpu");
      check(w_hold.valid && hg && hu && hd && mg && hg->is_expert_hold_upload && hg->depends_on.empty() &&
                hg->expert_hold_slot == 0 && hu->expert_hold_slot == 2 && hd->expert_hold_slot == 1 &&
                hg->bytes == 8e6 && w_hold.moe_cold_backing_pages == 12 && mg->releases_expert_hold &&
                mg->expert_hold_release_mask == 0x7u,
            "item d held staging: pre-router full-plane DMA on StagingRing<3> slots 0/2/1 with release mask 0x7");

      const auto w_gath = run_mode(interfaces::ColdExpertAccessMode::route_gather, false);
      const auto* ga = find_stage(w_gath, "moe_cold_h2d");
      check(w_gath.valid && ga && !ga->depends_on.empty() && !ga->is_expert_hold_upload &&
                std::fabs(ga->bytes - 2.0 * moe_d.moe_expert_one_bytes) <= 1e-6,
            "item d route_gather: post-router sparse active bytes only");

      const auto w_dir = run_mode(interfaces::ColdExpertAccessMode::direct_mapped, false);
      const auto* dm = find_stage(w_dir, "moe_direct_mapped");
      check(w_dir.valid && dm && !dm->needs_copy_start && !dm->depends_on.empty(),
            "item d direct_mapped: post-router mapped read without copy_start");

      const auto w_pref = run_mode(interfaces::ColdExpertAccessMode::predicted_prefetch, false);
      const auto* pf = find_stage(w_pref, "moe_prefetch_h2d");
      const auto* pm = find_stage(w_pref, "moe_cold_h2d");
      check(w_pref.valid && pf && pm && pf->depends_on.empty() && !pm->depends_on.empty(),
            "item d predicted_prefetch: pre-router prefetch + post-router residual miss gather");
    }
  }

  {  // Scenario B: low-bit copy staging + exact refinement-pair fetch H2D stages.
    // Dense GQA layer at long context: context [300000, 300001), device holds
    // [0, 4096), copy 16 B/pos, kv 64 B/pos, strata selection denom 16,
    // least 32, most 256, 2 KV heads.
    auto scen_b_input = [](int rows, int pos, int dev) {
      interfaces::LayerWorkInput in;
      in.layer_index = 0;
      in.shape.rows = rows;
      in.shape.context_pos = pos;
      in.shape.rows_per_pass = rows;
      in.shape.cpu_threads = 8;
      in.shape.decode_round = true;
      in.placement.gpu_kv_positions = dev;
      in.placement.kv_bytes_per_pos = 64.0;
      in.placement.has_host_kv_copy = true;
      in.placement.host_kv_copy_bytes_per_pos = 16.0;
      in.placement.kv_full_precision_rows = 45056;
      in.placement.refine_selection.denom = 16;
      in.placement.refine_selection.least = 32;
      in.placement.refine_selection.recent = 0;
      in.placement.refine_selection.most = 256;
      in.placement.refine_selection.kv_heads = 2;
      return in;
    };
    // Shared backend selection at span 300001 (total across 2 KV heads).
    const double scen_b_selected =
        double(flyx::kv_storage::strata_selected_total(300001, 2, 16, 32, 0, 256));
    {
      auto in = scen_b_input(1, 300000, 4096);
      const auto w = models::build_layer_work(in, llama_dims());
      const interfaces::WorkStage* cs = find_stage(w, "copy_stage_h2d");
      const interfaces::WorkStage* rf = find_stage(w, "refine_fetch_h2d");
      const interfaces::WorkStage* ag = find_stage(w, "attn_gpu");
      check(w.valid && cs != nullptr && rf != nullptr && ag != nullptr,
            "Scenario B: copy_stage_h2d + refine_fetch_h2d + attn_gpu all emitted when hosted copy set");
      if (cs && rf && ag) {
        // All (300000 >= 45056): copy stages the full committed prefix from 0
        // (D-independent, 300000 positions), not the hosted span.
        const double scan_pos = 300000.0;
        check(near(cs->bytes, scan_pos * 16.0) && cs->device == interfaces::WorkStage::Device::pcie_h2d &&
                  cs->needs_copy_start,
              "copy_stage_h2d stages the full prefix once per round (not per tile)");
        check(near(rf->bytes, scen_b_selected * 1.0 * 64.0) &&
                  rf->device == interfaces::WorkStage::Device::pcie_h2d && rf->needs_copy_start,
              "refine_fetch_h2d fetches the shared selection (bound) x rows x kv_row bytes");
        const bool ag_waits_refine =
            std::find(ag->depends_on.begin(), ag->depends_on.end(), stage_index(w, "refine_fetch_h2d")) !=
            ag->depends_on.end();
        const interfaces::WorkStage* sc0 = find_stage(w, "copy_scan");
        const bool refine_waits_scan =
            rf != nullptr && sc0 != nullptr &&
            std::find(rf->depends_on.begin(), rf->depends_on.end(), stage_index(w, "copy_scan")) !=
                rf->depends_on.end();
        const bool scan_waits_copy =
            sc0 != nullptr &&
            std::find(sc0->depends_on.begin(), sc0->depends_on.end(), stage_index(w, "copy_stage_h2d")) !=
                sc0->depends_on.end();
        check(ag_waits_refine && refine_waits_scan && scan_waits_copy,
              "attn_gpu waits for refine chained after the per-chunk scan (copy->scan->refine->attn_gpu)");
      }
    }
    {
      // Chunks: 4 chunks over 2 ring slots with per-chunk scan markers;
      // scan stages release slots; attn_gpu waits for the tail.
      auto in = scen_b_input(1, 300000, 4096);
      in.placement.copy_chunks = 4;
      in.placement.copy_ring_slots = 2;
      const auto w = models::build_layer_work(in, llama_dims());
      const double scan_bytes = 300000.0 * 16.0;
      bool chunks_ok = w.valid;
      for (int c = 0; c < 4; ++c) {
        const interfaces::WorkStage* cs = find_stage(w, "copy_stage_h2d_" + std::to_string(c));
        const interfaces::WorkStage* sc = find_stage(w, "copy_scan_" + std::to_string(c));
        chunks_ok = chunks_ok && cs != nullptr && near(cs->bytes, scan_bytes / 4.0) && sc != nullptr;
        if (cs != nullptr) {
          chunks_ok = chunks_ok && cs->waits_for_copy_slot && cs->copy_ring_slot == c % 2;
          // Same-slot reuse is an explicit scan_{c-S} -> chunk_c edge.
          const bool ring_edged =
              (c < 2) || (std::find(cs->depends_on.begin(), cs->depends_on.end(),
                                    stage_index(w, "copy_scan_" + std::to_string(c - 2))) !=
                          cs->depends_on.end());
          chunks_ok = chunks_ok && ring_edged;
        }
        if (sc != nullptr) {
          chunks_ok = chunks_ok && sc->releases_copy_slot && sc->copy_slot_release_mask == (1u << (c % 2));
          const bool scan_waits_chunk =
              std::find(sc->depends_on.begin(), sc->depends_on.end(),
                        stage_index(w, "copy_stage_h2d_" + std::to_string(c))) != sc->depends_on.end();
          chunks_ok = chunks_ok && scan_waits_chunk;
        }
        if (c > 0 && cs != nullptr) {
          // No serial chunk-to-chunk chain when slotted: the ring orders chunks.
          const bool chained = std::find(cs->depends_on.begin(), cs->depends_on.end(),
                                         stage_index(w, "copy_stage_h2d_" + std::to_string(c - 1))) !=
                               cs->depends_on.end();
          chunks_ok = chunks_ok && !chained;
        }
      }
      check(chunks_ok, "copy_chunks=4 over 2 ring slots: slot acquires, scan releases, same-slot edges");
      const interfaces::WorkStage* ag = find_stage(w, "attn_gpu");
      const interfaces::WorkStage* rf = find_stage(w, "refine_fetch_h2d");
      const bool waits_tail =
          ag != nullptr && rf != nullptr &&
          std::find(ag->depends_on.begin(), ag->depends_on.end(), stage_index(w, "refine_fetch_h2d")) !=
              ag->depends_on.end() &&
          std::find(rf->depends_on.begin(), rf->depends_on.end(), stage_index(w, "copy_scan_3")) !=
              rf->depends_on.end();
      check(waits_tail, "attn_gpu waits for refine chained after the last copy scan");
    }
    {
      // Fully resident (device past the read end): no copy or refine stages.
      auto in = scen_b_input(1, 300000, 1 << 20);
      const auto w = models::build_layer_work(in, llama_dims());
      check(w.valid && find_stage(w, "copy_stage_h2d") == nullptr &&
                find_stage(w, "refine_fetch_h2d") == nullptr,
            "all-resident context stages no copy and no refinement");
    }
    {
      // Copy-alone mode (denom = 0): copy stages, no refine.
      auto in = scen_b_input(1, 300000, 4096);
      in.placement.refine_selection.denom = 0;
      const auto w = models::build_layer_work(in, llama_dims());
      check(w.valid && find_stage(w, "copy_stage_h2d") != nullptr &&
                find_stage(w, "refine_fetch_h2d") == nullptr,
            "denom=0 stages the copy alone (strata_denom=0 semantics)");
    }
    {
      // Invalid staging inputs refuse explicitly.
      auto in = scen_b_input(1, 300000, 4096);
      in.placement.copy_chunks = 0;
      check(!models::build_layer_work(in, llama_dims()).valid,
            "copy_chunks=0 refuses explicitly");
      in = scen_b_input(1, 300000, 4096);
      in.placement.refine_selection.denom = -1;
      check(!models::build_layer_work(in, llama_dims()).valid,
            "negative refine denom refuses explicitly");
    }
  }

  return flyx::test::finish("layer_work_test");
}
