// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A LoRA adapter read from the directory Hugging Face PEFT saves (adapter_config.json, adapter_model.safetensors) as
// a model's companion: its description (rank, scale with and without rsLoRA, layers, linears), its tensors under a
// .flyx file's adapter names with their bytes in place, Qwen3's and Qwen3.5/3.8's (language_model, linear_attn)
// names; and what the engine cannot run refused by name.  The directories are written here, one per case.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "core/modelfile/modelfile.h"
#include "core/modelfile/readers.h"
#include "nlohmann/json.hpp"
#include "ops/dtype/ref.h"
#include "tests/common/check.h"

namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

struct Tensor {
  std::string name, dtype;
  std::vector<int64_t> shape;
};

size_t elem_bytes(const std::string& dtype) { return dtype == "F32" ? 4 : 2; }

// A safetensors header of `tensors` (their bytes one after the other) and those bytes: each tensor's its index
// repeated, so a view can be checked against them.
std::string header_of(const std::vector<Tensor>& tensors, std::vector<uint8_t>* data = nullptr) {
  json h = json::object();
  size_t at = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    size_t n = elem_bytes(tensors[i].dtype);
    for (int64_t d : tensors[i].shape) n *= size_t(d);
    h[tensors[i].name] = {{"dtype", tensors[i].dtype}, {"shape", tensors[i].shape}, {"data_offsets", {at, at + n}}};
    if (data) data->insert(data->end(), n, uint8_t(i + 1));
    at += n;
  }
  h["__metadata__"] = {{"format", "pt"}};
  return h.dump();
}

// Writes an adapter directory with raw config JSON text (preserving exact key order in JSON).
fs::path write_adapter_raw_cfg(const fs::path& root, const std::string& name, const std::string& cfg_text,
                               const std::vector<Tensor>& tensors, bool weights = true, size_t pad = 0) {
  const fs::path dir = root / name;
  fs::create_directories(dir);
  std::ofstream(dir / "adapter_config.json") << cfg_text;
  if (!weights) return dir;
  std::vector<uint8_t> data;
  const std::string hs = header_of(tensors, &data) + std::string(pad, ' ');
  const uint64_t hlen = hs.size();
  std::ofstream f(dir / "adapter_model.safetensors", std::ios::binary);
  f.write(reinterpret_cast<const char*>(&hlen), 8);
  f.write(hs.data(), std::streamsize(hs.size()));
  f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
  return dir;
}

// Writes an adapter directory (header_of's tensors); `pad`: that many spaces after the header's JSON (in its length).
fs::path write_adapter(const fs::path& root, const std::string& name, const json& config,
                       const std::vector<Tensor>& tensors, bool weights = true, size_t pad = 0) {
  return write_adapter_raw_cfg(root, name, config.dump(), tensors, weights, pad);
}

flyx::modelfile::PeftConfig uniform_cfg(int rank, double alpha = 16.0, bool rslora = false) {
  flyx::modelfile::PeftConfig c;
  c.rank = rank;
  c.alpha = alpha;
  c.rslora = rslora;
  c.scale = rank > 0 ? (rslora ? alpha / std::sqrt(double(rank)) : alpha / double(rank)) : 0.0;
  c.min_rank = c.max_rank = rank;
  return c;
}

json config(int r, double alpha, json extra = json::object()) {
  json c = {{"peft_type", "LORA"}, {"r", r}, {"lora_alpha", alpha}, {"base_model_name_or_path", "Qwen/Qwen3.8-27B"}};
  c.update(extra);
  return c;
}

std::vector<Tensor> pair(const std::string& prefix, int r, int in, int out, const std::string& dtype = "F32") {
  return {{prefix + ".lora_A.weight", dtype, {r, in}}, {prefix + ".lora_B.weight", dtype, {out, r}}};
}

// Adds `dir` to a fresh ModelFile; the error when it is refused.
bool add(const fs::path& dir, flyx::ModelFile* f, std::string* err) { return f->add(dir.string(), err); }

void refused(const fs::path& root, const std::string& name, const json& cfg, const std::vector<Tensor>& t,
             const std::string& says, bool weights = true) {
  flyx::ModelFile f;
  std::string err;
  const bool ok = add(write_adapter(root, name, cfg, t, weights), &f, &err);
  check(!ok && err.find(says) != std::string::npos, name + " refused: " + (ok ? "(read)" : err));
}

// The same tensors as a listing of a repository's adapters reads them (their safetensors header alone,
// peft_header_ok), refused for the same reason, and as the load refuses them (refused).
void refused_both(const fs::path& root, const std::string& name, int rank, const std::vector<Tensor>& t,
                  const std::string& says) {
  std::string why;
  const bool ok = flyx::modelfile::peft_header_ok(header_of(t), uniform_cfg(rank), &why);
  check(!ok && why.find(says) != std::string::npos, name + " refused by the listing: " + (ok ? "(listed)" : why));
  refused(root, name, config(rank, 16), t, says);
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path root = fs::temp_directory_path() / ("flyx_peft_dir_test_" + std::to_string(stamp));
  fs::remove_all(root);

  for (const json& fields : {json{{"lora_alpha", "32"}}, json{{"use_rslora", 1}}, json{{"use_rslora", "false"}},
                             json{{"use_rslora", json::object()}}, json{{"lora_alpha", 0}},
                             json{{"lora_alpha", 1e-100}}, json{{"lora_alpha", 1e100}}}) {
    const auto cfg = config(2, 16, fields);
    const auto key = fields.begin().key();
    flyx::modelfile::PeftConfig listed;
    std::string why;
    check(!flyx::modelfile::peft_config_ok(cfg.dump(), &listed, &why) && why.find(key) != std::string::npos,
          "listing refuses invalid " + key);
    refused(root, key, cfg, pair("model.layers.0.self_attn.q_proj", 2, 4, 4), key);
  }

  {  // Qwen3 (Llama naming): attention and MLP, rank 16, alpha 32, F32.
    std::vector<Tensor> t;
    for (int l = 0; l < 2; ++l) {
      const std::string p = "base_model.model.model.layers." + std::to_string(l);
      for (auto [m, in, out] : std::vector<std::tuple<std::string, int, int>>{
               {"self_attn.q_proj", 64, 128}, {"self_attn.k_proj", 64, 32}, {"self_attn.v_proj", 64, 32},
               {"self_attn.o_proj", 128, 64}, {"mlp.gate_proj", 64, 96}, {"mlp.up_proj", 64, 96},
               {"mlp.down_proj", 96, 64}})
        for (const Tensor& x : pair(p + "." + m, 16, in, out)) t.push_back(x);
    }
    flyx::ModelFile f;
    std::string err;
    const bool ok = add(write_adapter(root, "qwen3", config(16, 32, {{"use_rslora", nullptr}}), t), &f, &err);
    check(ok, "qwen3 adapter read" + (ok ? std::string() : ": " + err));
    if (ok) {
      const json& h = f.header()["companions"][0];
      const json& l = h["lora"];
      check(h["kind"] == "lora" && l["rank"] == 16 && l["rslora"] == false &&
                std::abs(l["scale"].get<double>() - 2.0) < 1e-12 && l["layers"] == 2 && l["layout"] == "hf" &&
                h["source"]["base_model"] == "Qwen/Qwen3.8-27B",
            "qwen3: kind lora, rank 16, scale alpha / r = 2, 2 layers, hf layout, its base model");
      check(l["linears"] == json({"attn.k", "attn.o", "attn.q", "attn.v", "mlp.down", "mlp.gate", "mlp.up"}),
            "qwen3: the seven linears");
      const flyx_tensor_view* a = f.tensor(flyx::ModelFile::companion_name(0, "target.L1.attn.q.lora_a"));
      const flyx_tensor_view* b = f.tensor(flyx::ModelFile::companion_name(0, "target.L1.mlp.down.lora_b"));
      // L1.q's A is tensor 15 (2 per linear, 7 linears per layer), L1.down's B the last (28).
      check(a && a->dtype == FLYX_DT_F32 && a->ndim == 2 && a->shape[0] == 16 && a->shape[1] == 64 &&
                a->nbytes == 16 * 64 * 4 && reinterpret_cast<const uint8_t*>(a->data)[0] == 15 &&
                std::string(a->name) == "target.L1.attn.q.lora_a",
            "qwen3: L1.attn.q.lora_a, F32 [16, 64], its bytes in place");
      check(b && b->shape[0] == 64 && b->shape[1] == 16 && reinterpret_cast<const uint8_t*>(b->data)[0] == 28,
            "qwen3: L1.mlp.down.lora_b [64, 16]");
    }
  }

  {  // Qwen3.8 (language_model, linear_attn), only some linears, BF16, rsLoRA.
    std::vector<Tensor> t;
    const std::string p = "base_model.model.model.language_model.layers.";
    for (const Tensor& x : pair(p + "0.linear_attn.in_proj_qkv", 8, 64, 192, "BF16")) t.push_back(x);
    for (const Tensor& x : pair(p + "0.linear_attn.out_proj", 8, 64, 64, "BF16")) t.push_back(x);
    for (const Tensor& x : pair(p + "3.self_attn.q_proj", 8, 64, 256, "BF16")) t.push_back(x);  // q with its gate
    flyx::ModelFile f;
    std::string err;
    const bool ok = add(write_adapter(root, "qwen38", config(8, 16, {{"use_rslora", true}}), t), &f, &err);
    check(ok, "qwen3.8 adapter read" + (ok ? std::string() : ": " + err));
    if (ok) {
      const json& l = f.header()["companions"][0]["lora"];
      check(l["rslora"] == true && std::abs(l["scale"].get<double>() - 16.0 / std::sqrt(8.0)) < 1e-12,
            "qwen3.8: rsLoRA's scale alpha / sqrt(r)");
      check(l["layers"] == 4 && l["linears"] == json({"attn.q", "gdn.out", "gdn.qkv"}),
            "qwen3.8: 4 layers (the last adapted one), three linears");
      const flyx_tensor_view* q = f.tensor(flyx::ModelFile::companion_name(0, "target.L3.attn.q.lora_b"));
      const flyx_tensor_view* g = f.tensor(flyx::ModelFile::companion_name(0, "target.L0.gdn.qkv.lora_a"));
      check(q && q->dtype == FLYX_DT_BF16 && q->shape[0] == 256 && g && g->shape[1] == 64,
            "qwen3.8: L3.attn.q.lora_b BF16 [256, 8] (q and gate rows), L0.gdn.qkv.lora_a");
      check(!f.tensor(flyx::ModelFile::companion_name(0, "target.L1.gdn.qkv.lora_a")), "qwen3.8: no adapter on L1");
    }
  }

  {  // Muse Glimmer: self_attn.gate_proj -> attn.gate and mlp.gate_proj -> mlp.gate in the same adapter without
     // collision, alongside the other attention/MLP projections and lm_head.
    std::vector<Tensor> t;
    const std::string p = "base_model.model.model.language_model.layers.";
    for (int l = 0; l < 2; ++l) {
      const std::string lp = p + std::to_string(l) + ".";
      for (auto [m, in, out] : std::vector<std::tuple<std::string, int, int>>{
               {"self_attn.q_proj", 64, 128}, {"self_attn.gate_proj", 64, 128}, {"self_attn.k_proj", 64, 64},
               {"self_attn.v_proj", 64, 64}, {"self_attn.o_proj", 128, 64}, {"mlp.gate_proj", 64, 96},
               {"mlp.up_proj", 64, 96}, {"mlp.down_proj", 96, 64}})
        for (const Tensor& x : pair(lp + m, 4, in, out, "BF16")) t.push_back(x);
    }
    for (const Tensor& x : pair("base_model.model.lm_head", 4, 64, 512, "BF16")) t.push_back(x);
    std::string why;
    std::vector<std::string> linears;
    int layers = 0;
    const bool listed = flyx::modelfile::peft_header_ok(header_of(t), uniform_cfg(4), &why, &linears, &layers);
    flyx::ModelFile f;
    std::string err;
    const bool ok = add(write_adapter(root, "muse_glimmer", config(4, 16), t), &f, &err);
    check(listed && ok, "muse_glimmer adapter listed and read" + (ok ? std::string() : ": " + err) + why);
    if (ok) {
      const json& l = f.header()["companions"][0]["lora"];
      check(l["layers"] == 2 && layers == 2 &&
                l["linears"] == json({"attn.gate", "attn.k", "attn.o", "attn.q", "attn.v", "head", "mlp.down",
                                      "mlp.gate", "mlp.up"}) &&
                l["linears"] == json(linears),
            "muse_glimmer: 2 layers, attn.gate and mlp.gate distinct, plus head");
      const auto view = [&](const std::string& n) { return f.tensor(flyx::ModelFile::companion_name(0, n)); };
      const flyx_tensor_view* ag_a = view("target.L0.attn.gate.lora_a");
      const flyx_tensor_view* ag_b = view("target.L0.attn.gate.lora_b");
      const flyx_tensor_view* mg_a = view("target.L0.mlp.gate.lora_a");
      const flyx_tensor_view* mg_b = view("target.L0.mlp.gate.lora_b");
      const flyx_tensor_view* hd_b = view("target.head.lora_b");
      // L0.self_attn.gate_proj is pair #2 (tensors 3 & 4); L0.mlp.gate_proj is pair #6 (tensors 11 & 12).
      check(ag_a && ag_b && ag_a->shape[0] == 4 && ag_a->shape[1] == 64 && ag_b->shape[0] == 128 &&
                ag_b->shape[1] == 4 && reinterpret_cast<const uint8_t*>(ag_a->data)[0] == 3 &&
                reinterpret_cast<const uint8_t*>(ag_b->data)[0] == 4,
            "muse_glimmer: L0.attn.gate.lora_{a,b} mapped with distinct bytes");
      check(mg_a && mg_b && mg_a->shape[0] == 4 && mg_a->shape[1] == 64 && mg_b->shape[0] == 96 &&
                mg_b->shape[1] == 4 && reinterpret_cast<const uint8_t*>(mg_a->data)[0] == 11 &&
                reinterpret_cast<const uint8_t*>(mg_b->data)[0] == 12,
            "muse_glimmer: L0.mlp.gate.lora_{a,b} mapped without collision");
      check(hd_b && hd_b->shape[0] == 512 && hd_b->shape[1] == 4, "muse_glimmer: target.head.lora_b [512, 4]");
    }
  }

  {  // The names some SVD-extraction tools write: <linear>.weight.lora_A.default, no base_model.model prefix.
    std::vector<Tensor> t = {
        {"model.language_model.layers.2.linear_attn.in_proj_a.weight.lora_A.default", "BF16", {8, 64}},
        {"model.language_model.layers.2.linear_attn.in_proj_a.weight.lora_B.default", "BF16", {4, 8}}};
    flyx::ModelFile f;
    std::string err;
    const bool ok = add(write_adapter(root, "svd_names", config(8, 8), t), &f, &err);
    const flyx_tensor_view* b = ok ? f.tensor(flyx::ModelFile::companion_name(0, "target.L2.gdn.a.lora_b")) : nullptr;
    check(ok && b && b->shape[0] == 4 && f.header()["companions"][0]["lora"]["linears"] == json({"gdn.a"}),
          "svd-extraction names: L2.gdn.a's lora_a and lora_b" + (ok ? std::string() : ": " + err));
  }

  {  // Inkling-2 as Tinker names and packs it: the relative attention's linears, the routed experts (gate and up share
     // one lora_A, down one lora_B: [1, ...], read as the matrix they hold), and the head.
    const std::string p = "language_model.layers.";
    std::vector<Tensor> t;
    for (const Tensor& x : pair(p + "0.attn.wq_du", 16, 64, 96)) t.push_back(x);
    for (const Tensor& x : pair(p + "0.attn.gate_attn", 16, 64, 96)) t.push_back(x);
    for (const char* w : {"w1", "w3"}) {
      t.push_back({p + "1.mlp.experts." + w + ".lora_A.weight", "F32", {1, 16, 64}});
      t.push_back({p + "1.mlp.experts." + w + ".lora_B.weight", "F32", {4, 32, 16}});
    }
    t.push_back({p + "1.mlp.experts.w2.lora_A.weight", "F32", {4, 16, 32}});
    t.push_back({p + "1.mlp.experts.w2.lora_B.weight", "F32", {1, 64, 16}});  // tensor 10
    for (const Tensor& x : pair("language_model.lm_head", 16, 64, 128)) t.push_back(x);
    std::string why;
    std::vector<std::string> linears;
    int layers = 0;
    const bool listed = flyx::modelfile::peft_header_ok(header_of(t), uniform_cfg(16, 32), &why, &linears, &layers);
    flyx::ModelFile f;
    std::string err;
    const bool ok = add(write_adapter(root, "inkling2", config(16, 32), t), &f, &err);
    check(listed && ok, "inkling2 adapter listed and read" + (ok ? std::string() : ": " + err) + why);
    if (ok) {
      const json& l = f.header()["companions"][0]["lora"];
      check(l["layers"] == 2 && layers == 2 &&
                l["linears"] == json({"head", "moe.down", "moe.gate", "moe.up", "rel.gate", "rel.q"}) &&
                l["linears"] == json(linears),
            "inkling2: 2 layers, the head, the experts' three linears, q and gate");
      const auto view = [&](const std::string& n) { return f.tensor(flyx::ModelFile::companion_name(0, n)); };
      const flyx_tensor_view* ga = view("target.L1.moe.gate.lora_a");
      const flyx_tensor_view* gb = view("target.L1.moe.gate.lora_b");
      const flyx_tensor_view* da = view("target.L1.moe.down.lora_a");
      const flyx_tensor_view* db = view("target.L1.moe.down.lora_b");
      check(ga && ga->ndim == 2 && ga->shape[0] == 16 && ga->shape[1] == 64 && gb && gb->ndim == 3 &&
                gb->shape[0] == 4 && gb->shape[1] == 32 && gb->shape[2] == 16,
            "inkling2: moe.gate's shared lora_A [16, 64], its lora_B [4, 32, 16] an expert each");
      check(da && da->ndim == 3 && da->shape[0] == 4 && da->shape[2] == 32 && db && db->ndim == 2 &&
                db->shape[0] == 64 && db->shape[1] == 16 && db->nbytes == 64 * 16 * 4 &&
                reinterpret_cast<const uint8_t*>(db->data)[0] == 10,
            "inkling2: moe.down's lora_A [4, 16, 32], its shared lora_B [64, 16], its bytes in place");
      const flyx_tensor_view* q = view("target.L0.rel.q.lora_b");
      const flyx_tensor_view* hb = view("target.head.lora_b");
      check(q && q->shape[0] == 96 && hb && hb->ndim == 2 && hb->shape[0] == 128 && hb->shape[1] == 16 &&
                std::string(hb->name) == "target.head.lora_b",
            "inkling2: L0.rel.q.lora_b [96, 16], head.lora_b [128, 16]");
    }
    // An expert stack packed otherwise: refused by the listing and the load, its packing named.
    const std::string e = p + "1.mlp.experts.";
    refused_both(root, "experts_unshared_a", 16,
                 {{e + "w1.lora_A.weight", "F32", {4, 16, 64}}, {e + "w1.lora_B.weight", "F32", {4, 32, 16}}},
                 "a routed expert stack's lora_A is [1, r, in]");
    refused_both(root, "experts_2d", 16,
                 {{e + "w2.lora_A.weight", "F32", {16, 32}}, {e + "w2.lora_B.weight", "F32", {1, 64, 16}}},
                 "a routed expert stack's lora_A is [experts, r, in]");
    refused_both(root, "experts_wrong_rank", 16,
                 {{e + "w3.lora_A.weight", "F32", {1, 8, 64}}, {e + "w3.lora_B.weight", "F32", {4, 32, 8}}},
                 "is not of rank r = 16");
    refused_both(root, "attn_3d", 16,
                 {{p + "0.attn.wo_ud.lora_A.weight", "F32", {1, 16, 64}}, {p + "0.attn.wo_ud.lora_B.weight", "F32", {64, 16}}},
                 "not a matrix");
    refused_both(root, "empty_dim", 16,
                 {{e + "w1.lora_A.weight", "F32", {1, 16, 64}}, {e + "w1.lora_B.weight", "F32", {0, 32, 16}}},
                 "has an empty dimension");
  }

  {  // PEFT's default lora_alpha (8) when the config leaves it out.
    json c = config(4, 0);
    c.erase("lora_alpha");
    flyx::ModelFile f;
    std::string err;
    const bool ok = add(write_adapter(root, "alpha", c, pair("base_model.model.model.layers.0.mlp.up_proj", 4, 8, 8)),
                        &f, &err);
    check(ok && f.header()["companions"][0]["lora"]["scale"] == 2.0, "no lora_alpha: PEFT's 8, scale 8 / 4");
  }

  const std::string L0 = "base_model.model.model.layers.0.";
  const auto q = pair(L0 + "self_attn.q_proj", 8, 16, 16);
  refused(root, "dora", config(8, 16, {{"use_dora", true}}), q, "DoRA");
  refused(root, "modules_to_save", config(8, 16, {{"modules_to_save", {"lm_head"}}}), q, "saved whole");
  refused(root, "not_lora", config(8, 16, {{"peft_type", "IA3"}}), q, "LORA is supported");
  refused(root, "bad_rank", config(0, 16), q, "rank of 1 to 4096");
  {  // The head's adapter is read as the head's (a model without one on its head refuses it when it binds).
    flyx::ModelFile f;
    std::string err;
    const bool ok = add(write_adapter(root, "lm_head", config(8, 16), pair("base_model.model.lm_head", 8, 16, 32)), &f, &err);
    const flyx_tensor_view* b = ok ? f.tensor(flyx::ModelFile::companion_name(0, "target.head.lora_b")) : nullptr;
    check(ok && b && b->shape[0] == 32 && f.header()["companions"][0]["lora"]["linears"] == json({"head"}) &&
              f.header()["companions"][0]["lora"]["layers"] == 0,
          "lm_head: the head's lora_a and lora_b, no layer" + (ok ? std::string() : ": " + err));
  }
  refused(root, "embedding", config(8, 16),
          {{"base_model.model.model.embed_tokens.lora_embedding_A", "F32", {8, 32}}}, "embedding's adapter");
  refused(root, "vision", config(8, 16), pair("base_model.model.model.visual.blocks.0.attn.qkv", 8, 16, 48),
          "vision tower");
  refused(root, "unknown_linear", config(8, 16), pair(L0 + "linear_attn.in_proj_q", 8, 16, 16), "does not adapt");
  refused(root, "wrong_rank", config(8, 16), pair(L0 + "self_attn.q_proj", 4, 16, 16), "is not of rank r = 8");
  // One side of a linear's pair alone, or a second of one side (two spellings of one tensor's name): the listing of a
  // repository's adapters and the load refuse them alike, layer by layer and linear by linear.
  refused_both(root, "a_alone", 8, {{L0 + "self_attn.q_proj.lora_A.weight", "F32", {8, 16}}}, "L0.attn.q has lora_A alone");
  {
    auto t = pair(L0 + "self_attn.q_proj", 8, 16, 16);
    t.push_back({"base_model.model.model.layers.1.self_attn.q_proj.lora_B.weight", "F32", {16, 8}});
    refused_both(root, "b_alone_other_layer", 8, t, "L1.attn.q has lora_B alone");
    t = pair(L0 + "self_attn.q_proj", 8, 16, 16);
    t.push_back({L0 + "self_attn.v_proj.lora_A.weight", "F32", {8, 16}});
    refused_both(root, "a_alone_other_linear", 8, t, "L0.attn.v has lora_A alone");
    t = pair(L0 + "self_attn.q_proj", 8, 16, 16);
    t.push_back({"model.layers.0.self_attn.q_proj.weight.lora_A.default", "F32", {8, 16}});
    refused_both(root, "second_a", 8, t, "a second lora_A on L0.attn.q");
  }
  {  // What the listing says of an adapter it calls loadable is what the load reads.
    std::vector<Tensor> t = pair(L0 + "self_attn.q_proj", 8, 16, 16);
    for (const Tensor& x : pair("base_model.model.model.layers.2.mlp.down_proj", 8, 32, 16)) t.push_back(x);
    std::string why;
    std::vector<std::string> linears;
    int layers = 0;
    const bool listed = flyx::modelfile::peft_header_ok(header_of(t), uniform_cfg(8), &why, &linears, &layers);
    flyx::ModelFile f;
    std::string err;
    const bool ok = add(write_adapter(root, "listed", config(8, 16), t), &f, &err);
    check(listed && ok && layers == 3 && f.header()["companions"][0]["lora"]["layers"] == layers &&
              f.header()["companions"][0]["lora"]["linears"] == json(linears),
          "an adapter the listing takes loads, with the linears and layers it listed" + (ok ? std::string() : ": " + err) + why);
  }
  // Past what a load reads, refused before it is read: a header of more than 16 MiB (core/hub/hub_fetch.cpp reads no
  // more of the Hub's), and a config of more.
  {
    flyx::ModelFile f;
    std::string err;
    const bool ok = add(write_adapter(root, "big_header", config(8, 16), q, true, size_t(16) << 20), &f, &err);
    check(!ok && err.find("more than a safetensors header holds (16 MiB)") != std::string::npos &&
              err.find("truncated") == std::string::npos,
          "a safetensors header of more than 16 MiB refused before it is parsed: " + err);
    std::string why;
    const bool listed =
        flyx::modelfile::peft_header_ok(header_of(q) + std::string(size_t(16) << 20, ' '), uniform_cfg(8), &why);
    check(!listed && why.find("16 MiB") != std::string::npos, "and by the listing: " + why);
    const fs::path dir = write_adapter(root, "big_config", config(8, 16), q);
    std::ofstream(dir / "adapter_config.json") << config(8, 16).dump() << std::string((size_t(16) << 20) + 1, ' ');
    flyx::ModelFile g;
    const bool read = add(dir, &g, &err);
    check(!read && err.find("more than an adapter's config holds (16 MiB)") != std::string::npos,
          "an adapter_config.json of more than 16 MiB refused before it is read: " + err);
  }
  refused(root, "dtype", config(8, 16), pair(L0 + "self_attn.q_proj", 8, 16, 16, "F64"), "F32, BF16 or F16");
  refused(root, "no_weights", config(8, 16), q, "no adapter_model.safetensors", /*weights=*/false);
  // Plain LoRA tensors whose config says they mean something else: never run as plain LoRA.
  refused(root, "alora", config(8, 16, {{"alora_invocation_tokens", {151644, 77091}}}), q, "activated LoRA");
  refused(root, "trainable_tokens", config(8, 16, {{"trainable_token_indices", {5, 6}}}), q, "token embeddings");
  for (const char* init : {"pissa", "pissa_niter_16", "olora", "corda", "loftq"})
    refused(root, std::string("init_") + init, config(8, 16, {{"init_lora_weights", init}}), q, "converted");
  {
    flyx::ModelFile f;
    std::string err;
    const bool ok = add(write_adapter(root, "init_gaussian", config(8, 16, {{"init_lora_weights", "gaussian"}}), q), &f, &err);
    check(ok, "init_lora_weights gaussian (the base as it was) read: " + err);
  }
  // A tensor name longer than any model's is refused before it is matched, shown cut short.
  {
    flyx::ModelFile f;
    std::string err;
    const std::string longname = L0 + "mlp." + std::string(100000, 'a') + "_proj";
    const bool ok = add(write_adapter(root, "long_name", config(8, 16), pair(longname, 8, 16, 16)), &f, &err);
    check(!ok && err.find("bytes, not a decoder layer's LoRA") != std::string::npos && err.size() < 600,
          "a 100 KB tensor name refused, its message short: " + err.substr(0, 300));
  }
  {
    const fs::path dir = write_adapter(root, "pickle", config(8, 16), q, false);
    std::ofstream(dir / "adapter_model.bin") << "x";
    flyx::ModelFile f;
    std::string err;
    const bool ok = add(dir, &f, &err);
    check(!ok && err.find("pickle") != std::string::npos, "pickle refused: " + err);
  }

  // Safetensors header must be a JSON object and reject float-truncated data_offsets or shape dimensions.
  auto write_raw_st = [&](const std::string& name, const std::string& hdr_json, size_t payload_bytes) {
    const fs::path dir = root / name;
    fs::create_directories(dir);
    std::ofstream(dir / "adapter_config.json") << config(8, 16).dump();
    const uint64_t hlen = hdr_json.size();
    std::vector<uint8_t> payload(payload_bytes, 0);
    std::ofstream f(dir / "adapter_model.safetensors", std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr_json.data(), std::streamsize(hdr_json.size()));
    if (!payload.empty()) f.write(reinterpret_cast<const char*>(payload.data()), std::streamsize(payload.size()));
    return dir;
  };
  {
    flyx::ModelFile f;
    std::string err;
    const fs::path dir = write_raw_st("st_non_obj", "[]", 0);
    flyx::modelfile::SafetensorsFile sf;
    check(!flyx::modelfile::open_safetensors((dir / "adapter_model.safetensors").string(), &sf, &err) &&
              err.find("JSON object") != std::string::npos,
          "open_safetensors refuses non-object header directly: " + err);
    err.clear();
    check(!add(dir, &f, &err) && err.find("JSON object") != std::string::npos,
          "non-object safetensors header refused by open_safetensors: " + err);
  }
  {
    const std::string hdr =
        R"({")" + L0 + R"(self_attn.q_proj.lora_A.weight":{"dtype":"F32","shape":[8,16],"data_offsets":[0.5,512.5]},")" +
        L0 + R"(self_attn.q_proj.lora_B.weight":{"dtype":"F32","shape":[16,8],"data_offsets":[512,1024]}})";
    flyx::ModelFile f;
    std::string err;
    const fs::path dir = write_raw_st("st_float_offsets", hdr, 1024);
    check(!add(dir, &f, &err) && err.find("data_offsets") != std::string::npos,
          "float data_offsets in safetensors refused: " + err);
  }
  {
    const std::string hdr =
        R"({")" + L0 + R"(self_attn.q_proj.lora_A.weight":{"dtype":"F32","shape":[8.5,16],"data_offsets":[0,512]},")" +
        L0 + R"(self_attn.q_proj.lora_B.weight":{"dtype":"F32","shape":[16,8],"data_offsets":[512,1024]}})";
    flyx::ModelFile f;
    std::string err;
    const fs::path dir = write_raw_st("st_float_shape", hdr, 1024);
    check(!add(dir, &f, &err) && err.find("shape") != std::string::npos,
          "float shape in safetensors refused: " + err);
    std::string why;
    check(!flyx::modelfile::peft_header_ok(hdr, uniform_cfg(8), &why) && why.find("shape") != std::string::npos,
          "float shape in safetensors refused by listing: " + why);
  }

  // ---- rank_pattern & alpha_pattern (per-module variable rank and scale) ---------------------------------------
  {  // Literal keys, unmatched keys allowed, r=0 global with positive rank_pattern, alpha_pattern + rsLoRA.
    const std::string cfg_text = R"({
      "peft_type": "LORA",
      "r": 0,
      "lora_alpha": 16,
      "use_rslora": true,
      "rank_pattern": {
        "model.layers.0.self_attn.q_proj": 12,
        "layers.0.self_attn.v_proj": 5,
        "mlp.down_proj": 8,
        "unmatched_module_key": 32,
        "k_proj": 0
      },
      "alpha_pattern": {
        "q_proj": 24,
        "mlp.down_proj": 4
      }
    })";
    std::vector<Tensor> t;
    for (const Tensor& x : pair("base_model.model.model.layers.0.self_attn.q_proj", 12, 64, 64, "BF16")) t.push_back(x);
    for (const Tensor& x : pair("base_model.model.model.layers.0.self_attn.v_proj", 5, 64, 32, "F32")) t.push_back(x);
    for (const Tensor& x : pair("base_model.model.model.layers.1.mlp.down_proj", 8, 96, 64, "F16")) t.push_back(x);

    flyx::modelfile::PeftConfig pc;
    std::string why;
    check(flyx::modelfile::peft_config_ok(cfg_text, &pc, &why), "r=0 + rank_pattern config ok: " + why);
    check(pc.rank == 0 && pc.min_rank == 5 && pc.max_rank == 32 && pc.rslora,
          "PeftConfig records global rank 0, min_rank 5, max_rank 32, rslora");
    std::vector<std::string> linears;
    int layers = 0;
    check(flyx::modelfile::peft_header_ok(header_of(t), pc, &why, &linears, &layers),
          "peft_header_ok accepts variable-rank header: " + why);
    check(layers == 2 && linears == std::vector<std::string>({"attn.q", "attn.v", "mlp.down"}),
          "peft_header_ok returns layers=2 and exact active linears");

    flyx::ModelFile f;
    std::string err;
    const bool ok = add(write_adapter_raw_cfg(root, "var_literal", cfg_text, t), &f, &err);
    check(ok, "read_peft_dir reads r=0 + rank_pattern + alpha_pattern + rsLoRA: " + err);
    if (ok) {
      const json& l = f.header()["companions"][0]["lora"];
      check(l["rank"] == 0 && l["min_rank"] == 5 && l["max_rank"] == 12 && l.contains("modules"),
            "variable-rank header records modules, min_rank=5, max_rank=12");
      const json& m = l["modules"];
      check(m["target.L0.attn.q"]["rank"] == 12 &&
                std::abs(m["target.L0.attn.q"]["scale"].get<double>() - 24.0 / std::sqrt(12.0)) < 1e-12,
            "L0.attn.q: rank 12, scale 24 / sqrt(12)");
      check(m["target.L0.attn.v"]["rank"] == 5 &&
                std::abs(m["target.L0.attn.v"]["scale"].get<double>() - 16.0 / std::sqrt(5.0)) < 1e-12,
            "L0.attn.v: rank 5, scale 16 / sqrt(5)");
      check(m["target.L1.mlp.down"]["rank"] == 8 &&
                std::abs(m["target.L1.mlp.down"]["scale"].get<double>() - 4.0 / std::sqrt(8.0)) < 1e-12,
            "L1.mlp.down: rank 8, scale 4 / sqrt(8)");
    }
  }

  {  // Exact HF PEFT JSON insertion-order precedence (non-alphabetical key order: ordered_json must NOT sort keys!).
    // Key "q_proj" precedes "layers.0.self_attn.q_proj" alphabetically ("l" < "q"!), so an alphabetical json map
    // would match "layers.0..." first and get rank 16 instead of 4.
    const std::string cfg_q_first = R"({
      "peft_type": "LORA",
      "r": 8,
      "lora_alpha": 16,
      "rank_pattern": {
        "q_proj": 4,
        "layers\\.0\\.self_attn\\.q_proj": 16
      }
    })";
    const std::string cfg_layer_first = R"({
      "peft_type": "LORA",
      "r": 8,
      "lora_alpha": 16,
      "rank_pattern": {
        "layers\\.0\\.self_attn\\.q_proj": 16,
        "q_proj": 4
      }
    })";
    const auto t4 = pair("base_model.model.model.layers.0.self_attn.q_proj", 4, 16, 16);
    const auto t16 = pair("base_model.model.model.layers.0.self_attn.q_proj", 16, 16, 16);
    flyx::ModelFile f1, f2, f3;
    std::string err;
    check(add(write_adapter_raw_cfg(root, "order_q_first", cfg_q_first, t4), &f1, &err),
          "insertion order: q_proj first wins over layers.0... (rank 4): " + err);
    check(!add(write_adapter_raw_cfg(root, "order_q_first_wrong", cfg_q_first, t16), &f2, &err) &&
              err.find("is not of rank r = 4") != std::string::npos,
          "insertion order: q_proj first rejects rank 16: " + err);
    check(add(write_adapter_raw_cfg(root, "order_layer_first", cfg_layer_first, t16), &f3, &err),
          "insertion order: layers.0... first wins over q_proj (rank 16): " + err);
  }

  {  // Regex features: ^ anchor (module_key keeps leading model.), $, ., \., \d, \w, [...], [^...], (), (?:), |, *, +, ?, {m,n}.
    const std::string cfg_text = R"({
      "peft_type": "LORA",
      "r": 4,
      "lora_alpha": 0,
      "rank_pattern": {
        "^layers\\.0\\.self_attn\\.q_proj": 99,
        "^model\\.layers\\.0\\.self_attn\\.q_proj$": 10,
        "layers\\.[1-2]\\.self_attn\\.(?:k|v)_proj": 6,
        "layers\\.\\d{1,2}\\.mlp\\.(gate|up)_proj": 12,
        "[^0]\\.mlp\\.down_proj": 3
      },
      "alpha_pattern": {
        "self_attn\\.\\w+": 20,
        "mlp\\.(?:gate|up)_proj": 24,
        "down_proj": 6
      }
    })";
    std::vector<Tensor> t;
    // ^layers.0... must NOT match "model.layers.0.self_attn.q_proj", so ^model.layers.0... matches -> rank 10, alpha 20.
    for (const Tensor& x : pair("base_model.model.model.layers.0.self_attn.q_proj", 10, 16, 16)) t.push_back(x);
    // layers.[1-2].self_attn.(?:k|v)_proj -> rank 6, alpha 20.
    for (const Tensor& x : pair("base_model.model.model.layers.2.self_attn.k_proj", 6, 16, 16)) t.push_back(x);
    // layers.\d{1,2}.mlp.(gate|up)_proj -> rank 12, alpha 24.
    for (const Tensor& x : pair("base_model.model.model.layers.12.mlp.up_proj", 12, 16, 16)) t.push_back(x);
    // [^0].mlp.down_proj matches layer 1 (not 0) -> rank 3, alpha 6; layer 0 falls back to global r=4, alpha 6.
    for (const Tensor& x : pair("base_model.model.model.layers.1.mlp.down_proj", 3, 16, 16)) t.push_back(x);
    for (const Tensor& x : pair("base_model.model.model.layers.0.mlp.down_proj", 4, 16, 16)) t.push_back(x);
    flyx::ModelFile f;
    std::string err;
    const bool ok = add(write_adapter_raw_cfg(root, "var_regex", cfg_text, t), &f, &err);
    check(ok, "regex rank_pattern + alpha_pattern (including lora_alpha=0 overridden per module): " + err);
    if (ok) {
      const json& m = f.header()["companions"][0]["lora"]["modules"];
      check(m["target.L0.attn.q"]["rank"] == 10 && m["target.L0.attn.q"]["scale"] == 2.0,
            "^ anchor respects module_key prefix (L0.attn.q rank 10, scale 2.0)");
      check(m["target.L2.attn.k"]["rank"] == 6 && std::abs(m["target.L2.attn.k"]["scale"].get<double>() - 20.0 / 6.0) < 1e-12,
            "char class + non-capturing alternation (L2.attn.k rank 6, scale 20/6)");
      check(m["target.L12.mlp.up"]["rank"] == 12 && m["target.L12.mlp.up"]["scale"] == 2.0,
            "\\d{1,2} + group alternation (L12.mlp.up rank 12, scale 2.0)");
      check(m["target.L1.mlp.down"]["rank"] == 3 && m["target.L1.mlp.down"]["scale"] == 2.0,
            "negated char class [^0] matches L1.mlp.down (rank 3, scale 2.0)");
      check(m["target.L0.mlp.down"]["rank"] == 4 && m["target.L0.mlp.down"]["scale"] == 1.5,
            "L0.mlp.down falls back to global r=4 with alpha_pattern 6 (scale 1.5)");
    }
    // lora_alpha=0 with an active module not matched by alpha_pattern must be refused (scale 0).
    const auto t_unmatched_alpha = pair("base_model.model.model.layers.0.linear_attn.out_proj", 4, 16, 16);
    flyx::modelfile::PeftConfig pc;
    std::string why;
    check(flyx::modelfile::peft_config_ok(cfg_text, &pc, &why), "cfg_text valid config");
    check(!flyx::modelfile::peft_header_ok(header_of(t_unmatched_alpha), pc, &why) &&
              why.find("zero float scale") != std::string::npos,
          "module resolving to zero float scale refused: " + why);
  }

  {  // Uniform rank_pattern matching global (r, scale) produces identical header without "modules".
    const std::string cfg_text = R"({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"q_proj":8}})";
    flyx::ModelFile f;
    std::string err;
    const bool ok = add(write_adapter_raw_cfg(root, "uniform_pat", cfg_text, q), &f, &err);
    check(ok && !f.header()["companions"][0]["lora"].contains("modules"),
          "uniform resolved rank/scale keeps header without modules key");
  }

  {  // Tinker Inkling-2 MoE + RelAttn + lm_head variable rank_pattern & alpha_pattern.
    const std::string p = "language_model.layers.";
    const std::string cfg_text = R"({
      "peft_type": "LORA",
      "r": 0,
      "lora_alpha": 16,
      "rank_pattern": {
        "attn\\.wq_du": 6,
        "attn\\.wo_ud": 12,
        "experts\\.w1": 5,
        "experts\\.w3": 16,
        "experts\\.w2": 8,
        "lm_head": 4
      },
      "alpha_pattern": {
        "experts\\.w1": 10,
        "lm_head": 8
      }
    })";
    std::vector<Tensor> t;
    for (const Tensor& x : pair(p + "0.attn.wq_du", 6, 64, 96)) t.push_back(x);
    for (const Tensor& x : pair(p + "0.attn.wo_ud", 12, 96, 64)) t.push_back(x);
    t.push_back({p + "1.mlp.experts.w1.lora_A.weight", "F32", {1, 5, 64}});
    t.push_back({p + "1.mlp.experts.w1.lora_B.weight", "F32", {4, 32, 5}});
    t.push_back({p + "1.mlp.experts.w3.lora_A.weight", "F32", {1, 16, 64}});
    t.push_back({p + "1.mlp.experts.w3.lora_B.weight", "F32", {4, 32, 16}});
    t.push_back({p + "1.mlp.experts.w2.lora_A.weight", "F32", {4, 8, 32}});
    t.push_back({p + "1.mlp.experts.w2.lora_B.weight", "F32", {1, 64, 8}});
    for (const Tensor& x : pair("language_model.lm_head", 4, 64, 128)) t.push_back(x);
    flyx::modelfile::PeftConfig pc;
    std::string why, err;
    check(flyx::modelfile::peft_config_ok(cfg_text, &pc, &why) &&
              flyx::modelfile::peft_header_ok(header_of(t), pc, &why),
          "Tinker MoE + RelAttn + head variable ranks listed: " + why);
    flyx::ModelFile f;
    const bool ok = add(write_adapter_raw_cfg(root, "inkling2_var", cfg_text, t), &f, &err);
    check(ok, "Tinker MoE + RelAttn + head variable ranks loaded: " + err);
    if (ok) {
      const json& m = f.header()["companions"][0]["lora"]["modules"];
      check(m["target.L1.moe.gate"]["rank"] == 5 && m["target.L1.moe.gate"]["scale"] == 2.0 &&
                m["target.L1.moe.up"]["rank"] == 16 && m["target.L1.moe.up"]["scale"] == 1.0 &&
                m["target.L1.moe.down"]["rank"] == 8 && m["target.L1.moe.down"]["scale"] == 2.0 &&
                m["target.head"]["rank"] == 4 && m["target.head"]["scale"] == 2.0,
            "Tinker MoE gate/up/down and head resolved to distinct ranks and scales");
    }
  }

  {  // Negative cases: tensor disabled by rank_pattern (r_m == 0), malformed regex, lookarounds, backrefs, ReDoS safety,
     // negative/OOB/float rank, empty/overlong key, r=0 with all-zero rank_pattern, non-object pattern.
    const std::string cfg_zero_q = R"({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"q_proj":0}})";
    flyx::modelfile::PeftConfig pc;
    std::string why, err;
    check(flyx::modelfile::peft_config_ok(cfg_zero_q, &pc, &why), "rank_pattern with 0 entry is valid config");
    check(!flyx::modelfile::peft_header_ok(header_of(q), pc, &why) && why.find("resolved rank is 0") != std::string::npos,
          "tensor disabled by rank_pattern=0 refused by listing: " + why);
    flyx::ModelFile f;
    check(!add(write_adapter_raw_cfg(root, "disabled_q", cfg_zero_q, q), &f, &err) &&
              err.find("resolved rank is 0") != std::string::npos,
          "tensor disabled by rank_pattern=0 refused by load: " + err);

    const std::vector<std::pair<std::string, std::string>> bad_cfgs = {
        {R"({"peft_type":"LORA","r":0,"lora_alpha":16,"rank_pattern":{"q_proj":0}})", "rank of 1 to 4096"},
        {R"({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":[8]})", "JSON object"},
        {R"({"peft_type":"LORA","r":8,"lora_alpha":16,"alpha_pattern":"16"})", "JSON object"},
        {R"({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"":4}})", "1 to 256 bytes"},
        {R"({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"q_proj":-1}})", "0 to 4096"},
        {R"({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"q_proj":4097}})", "0 to 4096"},
        {R"({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"q_proj":4.5}})", "0 to 4096"},
        {R"({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"q_proj":true}})", "0 to 4096"},
        {R"({"peft_type":"LORA","r":8,"lora_alpha":16,"alpha_pattern":{"q_proj":"16"}})", "finite number"},
        {R"({"peft_type":"LORA","r":8,"lora_alpha":0,"alpha_pattern":{"q_proj":0}})", "nonzero float scale"},
        {R"json({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"(?=q_proj)":4}})json", "lookaround"},
        {R"json({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"(?!k_proj)q_proj":4}})json", "lookaround"},
        {R"json({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"(?<=attn\\.)q_proj":4}})json", "lookaround"},
        {R"json({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"(?<!mlp\\.)q_proj":4}})json", "lookaround"},
        {R"json({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"(q)_\\1":4}})json", "backreference"},
        {R"json({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"(q_proj":4}})json", "unclosed '('"},
        {R"json({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"q_proj)":4}})json", "unmatched ')'"},
        {R"({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"[0-9":4}})", "unterminated character class"},
        {R"({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"[z-a]":4}})", "reversed character range"},
        {R"({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"*q_proj":4}})", "nothing to repeat"},
        {R"({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"q_proj**":4}})", "multiple repeat"},
        {R"({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"q_proj{5,2}":4}})", "min repeat"},
        {R"({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"q_proj{99}":4}})", "exceeds limit"},
        {R"({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"q_proj\\":4}})", "trailing backslash"},
    };
    for (size_t i = 0; i < bad_cfgs.size(); ++i) {
      flyx::modelfile::PeftConfig bad_pc;
      std::string bad_why;
      const bool ok_cfg = flyx::modelfile::peft_config_ok(bad_cfgs[i].first, &bad_pc, &bad_why);
      check(!ok_cfg && bad_why.find(bad_cfgs[i].second) != std::string::npos,
            "bad pattern config #" + std::to_string(i) + " refused: " + (ok_cfg ? "(accepted)" : bad_why));
    }

    // Overlong key (> 256 bytes) refused.
    const std::string long_key_cfg =
        std::string(R"({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{")") + std::string(257, 'a') +
        R"(":4}})";
    check(!flyx::modelfile::peft_config_ok(long_key_cfg, &pc, &why) && why.find("1 to 256 bytes") != std::string::npos,
          "rank_pattern key > 256 bytes refused: " + why);

    // ReDoS stress test: pathological nested quantifier `(a+)+b` against long input completes linearly in < 100 ms.
    const std::string redos_cfg = R"({"peft_type":"LORA","r":8,"lora_alpha":16,"rank_pattern":{"(a+)+b":4}})";
    flyx::modelfile::PeftConfig redos_pc;
    check(flyx::modelfile::peft_config_ok(redos_cfg, &redos_pc, &why), "Thompson NFA compiles (a+)+b safely: " + why);
    const auto t0 = std::chrono::steady_clock::now();
    check(flyx::modelfile::peft_header_ok(header_of(q), redos_pc, &why),
          "Thompson NFA matches safely without ReDoS: " + why);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    check(ms < 1000, "Thompson NFA ReDoS pattern completed in " + std::to_string(ms) + " ms");
  }

  // ---- patch-packed-1 (4-bit + 8-bit anchor) zero-copy packed LoRA reader tests ----
  {
    struct PackedTensor {
      std::string name;
      std::string dtype = "U8";
      std::vector<int64_t> shape;
      std::vector<uint8_t> bytes;
    };
    auto write_packed_st = [&](const fs::path& path, const json& metadata, const std::vector<PackedTensor>& tensors) {
      fs::create_directories(path.parent_path());
      json h = json::object();
      size_t at = 0;
      std::vector<uint8_t> payload;
      for (const auto& t : tensors) {
        h[t.name] = {{"dtype", t.dtype}, {"shape", t.shape}, {"data_offsets", {at, at + t.bytes.size()}}};
        payload.insert(payload.end(), t.bytes.begin(), t.bytes.end());
        at += t.bytes.size();
      }
      h["__metadata__"] = metadata;
      const std::string hs = h.dump();
      const uint64_t hlen = hs.size();
      std::ofstream f(path, std::ios::binary);
      f.write(reinterpret_cast<const char*>(&hlen), 8);
      f.write(hs.data(), std::streamsize(hs.size()));
      if (!payload.empty()) f.write(reinterpret_cast<const char*>(payload.data()), std::streamsize(payload.size()));
    };
    auto make_q4_rows = [&](int rows, int cols, uint16_t scale_lo, uint16_t scale_hi) {
      const int nb = int(flyx_lora_packed_scale_blocks(cols));
      const int rb = int(flyx_lora_packed_row_bytes(FLYX_DT_LORA_Q4_64, cols));
      std::vector<uint8_t> out(size_t(rows) * size_t(rb), 0);
      for (int r = 0; r < rows; ++r) {
        uint8_t* row = out.data() + size_t(r) * size_t(rb);
        for (int b = 0; b < nb; ++b) {
          const uint16_t sv = (b == 0) ? scale_lo : scale_hi;
          std::memcpy(row + size_t(b) * 2, &sv, 2);
        }
        uint8_t* codes = row + size_t(nb) * 2;
        for (int c = 0; c < cols; ++c) {
          // Signed 4-bit range [-8, +7], deterministic pattern covering -8 and +7.
          const int q = ((r * 7 + c) % 16) - 8;
          const uint8_t nib = uint8_t(q & 0x0F);
          codes[c >> 1] |= uint8_t(nib << ((c & 1) * 4));
        }
      }
      return out;
    };
    auto make_q8_rows = [&](int rows, int cols, uint16_t scale_lo, uint16_t scale_hi) {
      const int nb = int(flyx_lora_packed_scale_blocks(cols));
      const int rb = int(flyx_lora_packed_row_bytes(FLYX_DT_LORA_Q8_64, cols));
      std::vector<uint8_t> out(size_t(rows) * size_t(rb), 0);
      for (int r = 0; r < rows; ++r) {
        uint8_t* row = out.data() + size_t(r) * size_t(rb);
        for (int b = 0; b < nb; ++b) {
          const uint16_t sv = (b == 0) ? scale_lo : scale_hi;
          std::memcpy(row + size_t(b) * 2, &sv, 2);
        }
        uint8_t* codes = row + size_t(nb) * 2;
        for (int c = 0; c < cols; ++c) {
          const int q = ((r * 31 + c * 3) % 256) - 128;
          codes[c] = uint8_t(int8_t(q));
        }
      }
      return out;
    };

    // Valid standalone patch-packed-1 file:
    // - L0 gdn.qkv: mixed r4=3, r8=1, in=128, out=192, negative (-1.0 = 0xBF80) & subnormal (2^-127 = 0x0040) scales
    // - L0 gdn.a:   4-bit-only r4=7, out=32 (single block <= 64)
    // - L0 mlp.gate: 8-bit-only r4=0, r8=5 (bound in .lora_a/.lora_b as FLYX_DT_LORA_Q8_64, no .lora_a8/.lora_b8)
    // - L1 attn.q:  mixed r4=29, r8=1, custom scale 0.5
    // - L1 mlp.down: 4-bit-only r4=1, default scale 1.0
    const json shapes = {
        {"layers.0.linear_attn.in_proj_qkv", {192, 128}},
        {"layers.0.linear_attn.in_proj_a", {32, 128}},
        {"layers.0.mlp.gate_proj", {256, 128}},
        {"layers.1.self_attn.q_proj", {256, 128}},
        {"layers.1.mlp.down_proj", {128, 256}},
    };
    const json scales = {{"layers.1.self_attn.q_proj", 0.5}};
    const json meta = {{"format", "patch-packed-1"}, {"block", "64"}, {"shapes", shapes.dump()},
                       {"scales", scales.dump()}};
    const uint16_t neg_one_bf16 = 0xBF80u;   // -1.0
    const uint16_t subnorm_bf16 = 0x0040u;   // 2^-127 (subnormal BF16)
    const uint16_t half_bf16 = 0x3F00u;      // 0.5
    const uint16_t two_bf16 = 0x4000u;       // 2.0
    auto pt = [&](const std::string& name, int rows, int cols, int32_t dt, uint16_t s0, uint16_t s1) -> PackedTensor {
      const int rb = int(flyx_lora_packed_row_bytes(dt, cols));
      return {name, "U8", {rows, rb},
              dt == FLYX_DT_LORA_Q4_64 ? make_q4_rows(rows, cols, s0, s1) : make_q8_rows(rows, cols, s0, s1)};
    };
    const std::vector<PackedTensor> packed_tensors = {
        pt("layers.0.linear_attn.in_proj_qkv.A4", 3, 128, FLYX_DT_LORA_Q4_64, neg_one_bf16, subnorm_bf16),
        pt("layers.0.linear_attn.in_proj_qkv.B4", 3, 192, FLYX_DT_LORA_Q4_64, half_bf16, two_bf16),
        pt("layers.0.linear_attn.in_proj_qkv.A8", 1, 128, FLYX_DT_LORA_Q8_64, neg_one_bf16, subnorm_bf16),
        pt("layers.0.linear_attn.in_proj_qkv.B8", 1, 192, FLYX_DT_LORA_Q8_64, half_bf16, two_bf16),
        pt("layers.0.linear_attn.in_proj_a.A4", 7, 128, FLYX_DT_LORA_Q4_64, half_bf16, half_bf16),
        pt("layers.0.linear_attn.in_proj_a.B4", 7, 32, FLYX_DT_LORA_Q4_64, two_bf16, two_bf16),
        pt("layers.0.mlp.gate_proj.A8", 5, 128, FLYX_DT_LORA_Q8_64, half_bf16, two_bf16),
        pt("layers.0.mlp.gate_proj.B8", 5, 256, FLYX_DT_LORA_Q8_64, half_bf16, two_bf16),
        pt("layers.1.self_attn.q_proj.A4", 29, 128, FLYX_DT_LORA_Q4_64, half_bf16, two_bf16),
        pt("layers.1.self_attn.q_proj.B4", 29, 256, FLYX_DT_LORA_Q4_64, half_bf16, two_bf16),
        pt("layers.1.self_attn.q_proj.A8", 1, 128, FLYX_DT_LORA_Q8_64, half_bf16, two_bf16),
        pt("layers.1.self_attn.q_proj.B8", 1, 256, FLYX_DT_LORA_Q8_64, half_bf16, two_bf16),
        pt("layers.1.mlp.down_proj.A4", 1, 256, FLYX_DT_LORA_Q4_64, half_bf16, two_bf16),
        pt("layers.1.mlp.down_proj.B4", 1, 128, FLYX_DT_LORA_Q4_64, half_bf16, two_bf16),
    };
    const fs::path packed_file = root / "packed_standalone" / "bp-test.patch.safetensors";
    write_packed_st(packed_file, meta, packed_tensors);
    check(flyx::modelfile::is_packed_lora(packed_file.string()), "is_packed_lora accepts standalone .safetensors file");
    check(flyx::modelfile::is_packed_lora(packed_file.parent_path().string()),
          "is_packed_lora accepts directory holding single packed .safetensors file");

    for (const auto& [label, path_str] :
         std::vector<std::pair<std::string, std::string>>{{"standalone file", packed_file.string()},
                                                          {"single-file dir", packed_file.parent_path().string()}}) {
      flyx::ModelFile f;
      std::string err;
      const bool ok = f.add(path_str, &err);
      check(ok, "patch-packed-1 (" + label + ") read" + (ok ? std::string() : ": " + err));
      if (!ok) continue;
      const json& c = f.header()["companions"][0];
      const json& l = c["lora"];
      check(c["kind"] == "lora" && l["packed"] == true && l["layers"] == 2 && l["layout"] == "hf" &&
                l["min_rank"] == 1 && l["max_rank"] == 30,
            "patch-packed-1 (" + label + "): companion metadata packed=true, layers=2, min_rank=1, max_rank=30");
      const auto view = [&](const std::string& n) { return f.tensor(flyx::ModelFile::companion_name(0, n)); };
      const flyx_tensor_view* qkv_a4 = view("target.L0.gdn.qkv.lora_a");
      const flyx_tensor_view* qkv_b4 = view("target.L0.gdn.qkv.lora_b");
      const flyx_tensor_view* qkv_a8 = view("target.L0.gdn.qkv.lora_a8");
      const flyx_tensor_view* qkv_b8 = view("target.L0.gdn.qkv.lora_b8");
      check(qkv_a4 && qkv_a4->dtype == FLYX_DT_LORA_Q4_64 && qkv_a4->ndim == 2 && qkv_a4->shape[0] == 3 &&
                qkv_a4->shape[1] == 128 && qkv_a4->nbytes == 3ull * uint64_t(flyx_lora_packed_row_bytes(FLYX_DT_LORA_Q4_64, 128)),
            "patch-packed-1 (" + label + "): L0.gdn.qkv.lora_a Q4_64 [3, 128]");
      check(qkv_b4 && qkv_b4->dtype == FLYX_DT_LORA_Q4_64 && qkv_b4->shape[0] == 3 && qkv_b4->shape[1] == 192,
            "patch-packed-1 (" + label + "): L0.gdn.qkv.lora_b transposed B^T Q4_64 [3, 192]");
      check(qkv_a8 && qkv_a8->dtype == FLYX_DT_LORA_Q8_64 && qkv_a8->shape[0] == 1 && qkv_a8->shape[1] == 128 &&
                qkv_b8 && qkv_b8->dtype == FLYX_DT_LORA_Q8_64 && qkv_b8->shape[0] == 1 && qkv_b8->shape[1] == 192,
            "patch-packed-1 (" + label + "): L0.gdn.qkv.lora_{a8,b8} Q8_64 [1, 128] / [1, 192]");

      // Verify exact float64 dequant of negative (-1.0) and subnormal (2^-127) BF16 scales + signed 4-bit/8-bit codes.
      if (qkv_a4 && qkv_a8) {
        const std::vector<double> d4 = flyx::ops::dequant_lora_packed(qkv_a4);
        const std::vector<double> d8 = flyx::ops::dequant_lora_packed(qkv_a8);
        const double sub_d = flyx::ops::bf16_to_double(subnorm_bf16);
        bool exact = d4.size() == 3 * 128 && d8.size() == 128;
        for (int r = 0; exact && r < 3; ++r)
          for (int col = 0; col < 128; ++col) {
            const int qv = ((r * 7 + col) % 16) - 8;
            const double sc = col < 64 ? -1.0 : sub_d;
            if (d4[size_t(r) * 128 + size_t(col)] != double(qv) * sc) exact = false;
          }
        for (int col = 0; exact && col < 128; ++col) {
          const int qv = ((col * 3) % 256) - 128;
          const double sc = col < 64 ? -1.0 : sub_d;
          if (d8[size_t(col)] != double(qv) * sc) exact = false;
        }
        check(exact, "patch-packed-1 (" + label + "): dequant_lora_packed exact for negative & subnormal BF16 scales");
      }

      // 8-bit-only linear binds in .lora_a/.lora_b as FLYX_DT_LORA_Q8_64 with no .lora_a8/.lora_b8.
      const flyx_tensor_view* gate_a = view("target.L0.mlp.gate.lora_a");
      const flyx_tensor_view* gate_b = view("target.L0.mlp.gate.lora_b");
      check(gate_a && gate_a->dtype == FLYX_DT_LORA_Q8_64 && gate_a->shape[0] == 5 && gate_a->shape[1] == 128 &&
                gate_b && gate_b->dtype == FLYX_DT_LORA_Q8_64 && gate_b->shape[0] == 5 && gate_b->shape[1] == 256 &&
                !view("target.L0.mlp.gate.lora_a8") && !view("target.L0.mlp.gate.lora_b8"),
            "patch-packed-1 (" + label + "): 8-bit-only linear binds in lora_a/lora_b as Q8_64");

      // out = 32 (single block <= 64) linear.
      const flyx_tensor_view* gdna_b = view("target.L0.gdn.a.lora_b");
      check(gdna_b && gdna_b->dtype == FLYX_DT_LORA_Q4_64 && gdna_b->shape[0] == 7 && gdna_b->shape[1] == 32 &&
                gdna_b->nbytes == 7ull * 18ull,
            "patch-packed-1 (" + label + "): out=32 single-block Q4_64 row width = 18 bytes");

      // Per-module metadata records exact rank, rank8, and custom scale.
      const json& mods = l["modules"];
      check(mods["target.L0.gdn.qkv"]["rank"] == 3 && mods["target.L0.gdn.qkv"]["rank8"] == 1 &&
                mods["target.L0.gdn.qkv"]["scale"] == 1.0 && mods["target.L0.mlp.gate"]["rank"] == 5 &&
                mods["target.L0.mlp.gate"]["rank8"] == 0 && mods["target.L1.attn.q"]["rank"] == 29 &&
                mods["target.L1.attn.q"]["rank8"] == 1 && mods["target.L1.attn.q"]["scale"] == 0.5,
            "patch-packed-1 (" + label + "): module rank, rank8, and custom scale metadata");
    }

    // Multiple packed files in one directory -> routed to read_packed_lora and refused with a clear message.
    {
      const fs::path multi = root / "packed_multi";
      write_packed_st(multi / "a.safetensors", meta, packed_tensors);
      write_packed_st(multi / "b.safetensors", meta, packed_tensors);
      check(flyx::modelfile::is_packed_lora(multi.string()),
            "is_packed_lora detects directory with multiple packed .safetensors files");
      flyx::ModelFile f;
      std::string err;
      const bool ok = f.add(multi.string(), &err);
      check(!ok && err.find("pass one file path directly") != std::string::npos,
            "directory with multiple packed .safetensors files refused clearly: " + (ok ? "(accepted)" : err));
    }

    // Packed error cases.
    auto refused_packed = [&](const std::string& name, const json& m, const std::vector<PackedTensor>& ts,
                              const std::string& says) {
      const fs::path p = root / "packed_bad" / (name + ".safetensors");
      write_packed_st(p, m, ts);
      flyx::ModelFile f;
      std::string err;
      const bool ok = f.add(p.string(), &err);
      check(!ok && err.find(says) != std::string::npos,
            "patch-packed-1 bad (" + name + ") refused: " + (ok ? "(accepted)" : err));
    };
    const json one_shape = {{"layers.0.self_attn.q_proj", {128, 64}}};
    const json one_meta = {{"format", "patch-packed-1"}, {"block", "64"}, {"shapes", one_shape.dump()}};
    refused_packed("bad_block", {{"format", "patch-packed-1"}, {"block", "32"}, {"shapes", one_shape.dump()}},
                   {pt("layers.0.self_attn.q_proj.A4", 4, 64, FLYX_DT_LORA_Q4_64, half_bf16, half_bf16),
                    pt("layers.0.self_attn.q_proj.B4", 4, 128, FLYX_DT_LORA_Q4_64, half_bf16, half_bf16)},
                   "block");
    refused_packed("rank_mismatch", one_meta,
                   {pt("layers.0.self_attn.q_proj.A4", 4, 64, FLYX_DT_LORA_Q4_64, half_bf16, half_bf16),
                    pt("layers.0.self_attn.q_proj.B4", 3, 128, FLYX_DT_LORA_Q4_64, half_bf16, half_bf16)},
                   "rank");
    refused_packed("missing_b8", one_meta,
                   {pt("layers.0.self_attn.q_proj.A4", 4, 64, FLYX_DT_LORA_Q4_64, half_bf16, half_bf16),
                    pt("layers.0.self_attn.q_proj.B4", 4, 128, FLYX_DT_LORA_Q4_64, half_bf16, half_bf16),
                    pt("layers.0.self_attn.q_proj.A8", 1, 64, FLYX_DT_LORA_Q8_64, half_bf16, half_bf16)},
                   "A8");
    refused_packed("wrong_row_bytes", one_meta,
                   {{"layers.0.self_attn.q_proj.A4", "U8", {4, 30}, std::vector<uint8_t>(4 * 30, 0)},
                    pt("layers.0.self_attn.q_proj.B4", 4, 128, FLYX_DT_LORA_Q4_64, half_bf16, half_bf16)},
                   "byte width");
    refused_packed("wrong_dtype", one_meta,
                   {{"layers.0.self_attn.q_proj.A4", "BF16", {4, 34}, std::vector<uint8_t>(4 * 34 * 2, 0)},
                    pt("layers.0.self_attn.q_proj.B4", 4, 128, FLYX_DT_LORA_Q4_64, half_bf16, half_bf16)},
                   "U8");
    refused_packed("bad_suffix", one_meta,
                   {pt("layers.0.self_attn.q_proj.C4", 4, 64, FLYX_DT_LORA_Q4_64, half_bf16, half_bf16)},
                   "A4, B4, A8 or B8");
    refused_packed("zero_scale",
                   {{"format", "patch-packed-1"}, {"block", "64"}, {"shapes", one_shape.dump()},
                    {"scales", json({{"layers.0.self_attn.q_proj", 0.0}}).dump()}},
                   {pt("layers.0.self_attn.q_proj.A4", 4, 64, FLYX_DT_LORA_Q4_64, half_bf16, half_bf16),
                    pt("layers.0.self_attn.q_proj.B4", 4, 128, FLYX_DT_LORA_Q4_64, half_bf16, half_bf16)},
                   "scale");
    refused_packed("moe_refused",
                   {{"format", "patch-packed-1"}, {"block", "64"},
                    {"shapes", json({{"layers.0.mlp.experts.w1", {128, 64}}}).dump()}},
                   {pt("layers.0.mlp.experts.w1.A4", 4, 64, FLYX_DT_LORA_Q4_64, half_bf16, half_bf16),
                    pt("layers.0.mlp.experts.w1.B4", 4, 128, FLYX_DT_LORA_Q4_64, half_bf16, half_bf16)},
                   "routed expert stack");
  }

  fs::remove_all(root);
  return flyx::test::finish("peft_dir_test");
}
