// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The DFlash2 drafter the architectures share (models/drafters/), without a backend:
//  * its config is checked before any tensor is bound: a width that is not the target's (whose embedding and head
//    it reads), dimensions whose products overflow an int;
//  * the dense targets take one: the tiny Qwen3 (GGUF and .flyx), the tiny Llama (plain and with a V-LoRA) and the
//    tiny Muse Glimmer with a drafter in llama.cpp's GGUF layout (arch "dflash", make_gguf.py: tiny_qwen3_draft.gguf,
//    tiny_llama_draft.gguf, tiny_muse_glimmer_draft.gguf): one drafter and its block, a tap after each layer it reads
//    and its context node in the prefill, in its round and in a plain round;
//  * a drafter made for another model is refused whether or not it is chosen; what a drafter's own config says is
//    read when it drafts, and a GGUF drafter saying what the block here does not run is refused then
//    (tiny_draft_refused_*.gguf), with the file named; a soft cap on the selector's logits, a tap after the
//    last layer and causal attention within the block are run (tiny_draft_softcap.gguf, tiny_draft_last_layer.gguf,
//    tiny_draft_causal.gguf and .flyx).
//  * a DSpine drafter file is taken beside the model it was made for and refused beside another, beside a block
//    drafter already there, and when its config says what its block does not run.
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "core/os/os.h"
#include "tests/common/check.h"
#include "tests/core/modelfile/write_flyx.h"

using namespace flyx;

namespace {

// DFlash2 drafter config validation: mismatched hidden size (would OOB target embed/head), odd head_dim,
// oversized sel_rank, and 32-bit signed dimension-product overflows (TG2, n_taps*hidden, ctx_width) must all be
// rejected before tensor binding.
void dflash2_validation(const std::string& dir) {
  using json = nlohmann::json;
  // Build a complete zero-filled DFlash2 drafter .flyx matching `d` so any missing config check actually passes
  // tensor lookup and opens a broken model.
  auto make_drafter = [&](const std::string& path, const json& d, bool with_tensors) {
    json tensors = json::object();
    size_t off = 0;
    auto add = [&](const std::string& name, std::initializer_list<int64_t> shape) {
      int64_t n = 1;
      for (int64_t s : shape) n *= s;
      const size_t nbytes = size_t(n) * 2;
      tensors[name] = {{"dtype", "bf16"}, {"shape", json(shape)}, {"offset", off}, {"nbytes", nbytes}};
      off = (off + nbytes + 63) / 64 * 64;
    };
    if (with_tensors) {
      const int64_t H = d.at("hidden"), layers = d.at("layers"), nh = d.at("n_heads"), nkv = d.at("n_kv");
      const int64_t hd = d.at("head_dim"), I = d.at("inter"), ct = d.at("conv_taps"), cg = d.at("conv_group");
      const int64_t sr = d.at("sel_rank"), nt = int64_t(d.at("taps").size());
      const int64_t th = d.at("target").at("hidden"), vocab = d.at("target").at("vocab");
      const int64_t q = nh * hd, kv = nkv * hd, tg2 = 2 * ct * (H / cg);
      for (int64_t l = 0; l < layers; ++l) {
        const std::string p = "draft.L" + std::to_string(l) + ".";
        add(p + "in_norm", {H});
        add(p + "post_norm", {H});
        add(p + "attn.q_norm", {hd});
        add(p + "attn.k_norm", {hd});
        add(p + "attn.q", {q, H});
        add(p + "attn.k", {kv, H});
        add(p + "attn.v", {kv, H});
        add(p + "attn.o", {H, q});
        add(p + "mlp.gate", {I, H});
        add(p + "mlp.up", {I, H});
        add(p + "mlp.down", {H, I});
        if (ct > 0) {  // convolutions where the config has taps of them
          add(p + "attn_conv.proj", {tg2, H});
          add(p + "attn_conv.base", {2, ct, H});
          add(p + "mlp_conv.proj", {tg2, H});
          add(p + "mlp_conv.base", {2, ct, H});
        }
      }
      add("draft.fc", {H, nt * th});
      add("draft.hidden_norm", {H});
      add("draft.norm", {H});
      if (sr > 0) {  // a selector where the config has a rank of it
        add("draft.sel.pred", {vocab, sr});
        add("draft.sel.succ", {vocab, sr});
      }
      if (d.value("sel_gate", true)) add("draft.sel.hid", {sr, H});  // else a unit gate (no key: an older file's gate)
    }
    json hdr = {{"format", "flyx"}, {"version", 1}, {"kind", "drafter"}, {"draft", d}, {"tensors", tensors}};
    std::string data(off, '\0');
    testing::write_file(path, testing::flyx_file(hdr.dump(), data));
  };

  const json base = {
      {"kind", "dflash2"},  {"hidden", 64},     {"layers", 1},      {"n_heads", 4},     {"n_kv", 2},
      {"head_dim", 16},     {"inter", 128},     {"eps", 1e-6},      {"rope_theta", 1e4},{"block", 8},
      {"mask_token", 3},    {"taps", {2, 5}},   {"conv_taps", 2},   {"conv_group", 16}, {"sel_rank", 16},
      {"sel_topk", 16},     {"window", 0},      {"draft_from", 1},  {"sel_gate", true},
      {"target", {{"hidden", 64}, {"layers", 8}, {"vocab", 768}}},
  };
  auto check_refused = [&](const std::string& what, const json& d, bool with_tensors, const char* expect_sub) {
    const std::string path = dir + "/bad_dflash2.flyx";
    make_drafter(path, d, with_tensors);
    std::string error;
    bool ok = false, opened_model = false;
    {
      ModelFile f;
      ok = f.open(dir + "/tiny_gguf.gguf", &error) && f.add(path, &error);
      const auto m = ok ? interfaces::open_model(f, {}, &error) : nullptr;
      opened_model = m != nullptr;
    }
    std::remove(path.c_str());
    check(ok && !opened_model && error.find(expect_sub) != std::string::npos,
          "dflash2 refuse " + what + " (" + (opened_model ? "OPENED!" : error) + ")");
  };

  {  // CRITICAL: draft.hidden != target.hidden with matching tensors must still be refused
    json d = base;
    d["hidden"] = 32;
    check_refused("hidden != target hidden", d, true, "hidden");
  }
  {  // HIGH: odd head_dim breaks full-head RoPE
    json d = base;
    d["head_dim"] = 15;
    check_refused("odd head_dim", d, true, "invalid DFlash2");
  }
  {  // HIGH: 64-bit tap index must not wrap to a valid 32-bit layer index
    json d = base;
    d["taps"] = {(int64_t(1) << 32) + 1};
    check_refused("int64 tap overflow", d, false, "DFlash2 tap");
  }
  {  // HIGH: sel_rank > kMaxWidth
    json d = base;
    d["sel_rank"] = (1 << 20) + 1;
    check_refused("sel_rank > kMaxWidth", d, false, "invalid DFlash2");
  }
  {  // HIGH: 2 * layers * n_kv * head_dim overflows 32-bit int ctx_width()
    json d = base;
    d["layers"] = 1024;
    d["n_heads"] = 1024;
    d["n_kv"] = 1024;
    d["head_dim"] = 2048;
    check_refused("ctx_width int32 overflow", d, false, "invalid DFlash2");
  }
  {  // A DFlash2 file from before draft_from and sel_gate: DFlash2's block (draft_from 1, a gated selector)
    json d = base;
    d.erase("draft_from");
    d.erase("sel_gate");
    const std::string path = dir + "/old_dflash2.flyx";
    make_drafter(path, d, true);
    std::string error;
    bool taken = false;
    {
      ModelFile f;
      interfaces::ModelOptions o;
      o.drafter = "dflash2";
      const auto m = f.open(dir + "/tiny_gguf.gguf", &error) && f.add(path, &error)
                         ? interfaces::open_model(f, o, &error)
                         : nullptr;
      taken = m && m->drafters() == 1 && std::string(m->drafter_name(0)) == "dflash2";
      const flyx_model_desc* desc = taken ? &m->desc() : nullptr;
      int blocks = 0;
      for (int i = 0; desc && i < desc->n_blocks; ++i)
        if (desc->blocks[i].kind == FLYX_BLOCK_DFLASH2) {
          ++blocks;
          taken = taken && desc->blocks[i].dflash2.draft_from == 1 && desc->blocks[i].dflash2.sel_hid >= 0;
        }
      taken = taken && blocks == 1;
    }
    std::remove(path.c_str());
    check(taken, "dflash2 file without draft_from and sel_gate: DFlash2's block, drafts from row 1 and a gated "
                 "selector (" + error + ")");
  }
  // DeepSpec's DSpark (kind "dspark"): the same block without convolutions, every row a draft (draft_from 0), no
  // selector gate (sel_gate false); taken as such, and refused past a round's rows.
  json dspark = base;
  dspark["kind"] = "dspark";
  dspark["conv_taps"] = 0;
  dspark["conv_group"] = 1;
  dspark["draft_from"] = 0;
  dspark["block"] = 7;
  dspark["sel_gate"] = false;
  {
    const std::string path = dir + "/dspark.flyx";
    make_drafter(path, dspark, true);
    std::string error;
    bool taken = false;
    {
      ModelFile f;
      interfaces::ModelOptions o;
      o.drafter = "dspark";
      const auto m = f.open(dir + "/tiny_gguf.gguf", &error) && f.add(path, &error)
                         ? interfaces::open_model(f, o, &error)
                         : nullptr;
      taken = m && m->drafters() == 1 && std::string(m->drafter_name(0)) == "dspark" && m->block_drafts(0) == 7 &&
              !m->draft_trees_by_default();  // a Qwen3.5 target: chains by default
    }
    std::remove(path.c_str());
    check(taken, "dspark beside the tiny Qwen3.5: its 7 drafts a round, chains by default (" + error + ")");
  }
  {
    json d = dspark;
    d["block"] = 16;
    check_refused("dspark block of 16 (a round's rows less the anchor's)", d, true, "block size outside 2..15");
  }
  // z-lab's DFlash (kind "dflash"): the same block without convolutions or selector (sel_rank 0, no gate); taken as
  // such, and a gate without a selector refused, or convolutions without one (the batch groups only a selector's).
  json dflash = base;
  dflash["kind"] = "dflash";
  dflash["conv_taps"] = 0;
  dflash["conv_group"] = 1;
  dflash["sel_rank"] = 0;
  dflash["sel_gate"] = false;
  {
    const std::string path = dir + "/dflash.flyx";
    make_drafter(path, dflash, true);
    std::string error;
    bool taken = false;
    {
      ModelFile f;
      interfaces::ModelOptions o;
      o.drafter = "dflash";
      const auto m = f.open(dir + "/tiny_gguf.gguf", &error) && f.add(path, &error)
                         ? interfaces::open_model(f, o, &error)
                         : nullptr;
      taken = m && m->drafters() == 1 && std::string(m->drafter_name(0)) == "dflash" && m->block_drafts(0) == 7;
    }
    std::remove(path.c_str());
    check(taken, "dflash beside the tiny Qwen3.5: its block's 7 drafts a round (" + error + ")");
  }
  {
    json d = dflash;
    d["sel_gate"] = true;
    check_refused("dflash with a gate but no selector", d, false, "gate without a selector");
  }
  {
    json d = base;
    d.erase("window");
    check_refused("dflash2 without a window (every key read, none defaulted)", d, false, "window");
  }
  {  // causal: a boolean where written (a file written before the key holds a block attending both ways)
    json d = base;
    d["causal"] = 1;
    check_refused("dflash2 with a causal that is not a boolean", d, true, "causal");
  }
  {
    json d = dflash;
    d["kind"] = "dflash2";
    d["conv_taps"] = base["conv_taps"];
    d["conv_group"] = base["conv_group"];
    check_refused("convolutions without a selector", d, false, "without a selector has no convolutions");
  }
  {  // a DSpark file states draft_from (no older DSpark file was written without it)
    json d = dspark;
    d.erase("draft_from");
    check_refused("dspark without draft_from", d, true, "draft_from");
  }
  {  // HIGH: TG2 and n_taps * hidden int32 overflows on a large-hidden synthetic model
    auto check_synth = [&](const std::string& what, json d) {
      const int H = 1 << 20;  // kMaxWidth
      d["hidden"] = H;
      d["target"] = {{"hidden", H}, {"layers", 1}, {"vocab", 64}};
      json hdr = {
          {"format", "flyx"},
          {"version", 1},
          {"arch", "qwen35"},
          {"config", {{"hidden", H}, {"layers", 1}, {"vocab", 64}, {"inter", 64}, {"n_heads", 2}, {"n_kv", 2},
                      {"head_dim", 16}, {"rot_dim", 16}, {"rope_theta", 1e4}, {"eps", 1e-6},
                      {"lin_nk", 2}, {"lin_nv", 2}, {"lin_dk", 16}, {"lin_dv", 16}, {"conv_k", 4},
                      {"layer_types", {"attn"}}}},
          {"draft", d},
          {"tensors", json::object()},
      };
      const std::string path = dir + "/bad_dflash2_synth.flyx";
      testing::write_file(path, testing::flyx_file(hdr.dump(), ""));
      std::string error;
      bool ok = false, opened_model = false;
      {
        ModelFile f;
        ok = f.open(path, &error);
        const auto m = ok ? interfaces::open_model(f, {}, &error) : nullptr;
        opened_model = m != nullptr;
      }
      std::remove(path.c_str());
      check(ok && !opened_model && error.find("invalid DFlash2") != std::string::npos,
            "dflash2 refuse " + what + " (" + (opened_model ? "OPENED!" : error) + ")");
    };
    {
      json d = base;
      d["taps"] = {1};
      d["conv_taps"] = 2048;
      d["conv_group"] = 1;  // 2 * 2048 * (1 << 20) = 2^32 > INT_MAX
      check_synth("TG2 int32 overflow", d);
    }
    {
      json d = base;
      d["taps"] = std::vector<int>(2049, 1);  // 2049 * (1 << 20) > INT_MAX
      d["conv_taps"] = 2;
      d["conv_group"] = 16;
      check_synth("n_taps * hidden int32 overflow", d);
    }
  }
}

// The model of `model` with `drafter_file` beside it, the drafter asked for by name ("none": no drafter).
std::unique_ptr<interfaces::Model> open_beside(ModelFile* f, const std::string& model, const std::string& drafter_file,
                                               const std::string& drafter, std::string* err) {
  err->clear();
  if (!f->open(model, err) || !f->add(drafter_file, err)) return nullptr;
  interfaces::ModelOptions o;
  o.drafter = drafter;
  return interfaces::open_model(*f, o, err);
}

// The fixtures' drafters read the target's first layer and the one before its last: a tap after each, wherever the
// target's layers run, and the drafter's context taken once a pass.
void dense_targets(const std::string& dir) {
  struct Case {
    const char* model;
    const char* drafter;
  };
  for (const Case& c : {Case{"tiny_qwen3_gguf.gguf", "tiny_qwen3_draft.gguf"},
                        Case{"tiny_qwen3.flyx", "tiny_qwen3_draft.gguf"},
                        Case{"tiny_llama.flyx", "tiny_llama_draft.gguf"},
                        Case{"tiny_llama_lora.flyx", "tiny_llama_draft.gguf"},
                        Case{"tiny_muse_glimmer.gguf", "tiny_muse_glimmer_draft.gguf"}}) {
    ModelFile f;
    std::string err;
    const auto m = open_beside(&f, dir + "/" + c.model, dir + "/" + c.drafter, "dflash2", &err);
    bool ok = m && m->drafters() == 1 && std::string(m->drafter()) == "dflash2";
    if (ok) {
      const flyx_model_desc& d = m->desc();
      int block = -1, layers = 0;
      for (int i = 0; i < d.n_blocks; ++i) {
        if (d.blocks[i].kind == FLYX_BLOCK_DFLASH2) block = i;
        layers += d.blocks[i].kind == FLYX_BLOCK_ATTN;
      }
      const int want[2] = {1, layers - 1};
      // Slot s is tapped after the attention and MLP of want[s] layers (and the embedding before them); the
      // drafter's own nodes otherwise as many as `drafts` and `contexts`.
      auto follows = [&](const std::vector<flyx_node>& p, int drafts, int contexts) {
        int runs = 0, taps = 0, n_drafts = 0, n_contexts = 0;
        bool placed = true;
        for (const flyx_node& x : p) {
          runs += x.kind == FLYX_NODE_RUN;
          if (x.block != block) continue;
          n_drafts += x.kind == FLYX_NODE_DRAFT;
          n_contexts += x.kind == FLYX_NODE_CONTEXT;
          if (x.kind != FLYX_NODE_TAP) continue;
          placed = placed && x.arg0 == taps && taps < 2 && runs == 1 + 2 * want[taps];
          ++taps;
        }
        return placed && taps == 2 && n_drafts == drafts && n_contexts == contexts;
      };
      const auto round = m->round_program(7, 0, false);
      // The Qwen3 and Llama targets (attention only) draft DFlash2's trees beside its chains by default
      // (drafts_trees_by_default); Muse Glimmer's architecture does not ask for them.
      const bool trees = std::string(c.model).find("muse") == std::string::npos;
      ok = block >= 0 && d.blocks[block].dflash2.n_taps == 2 && follows(m->prefill_program(), 0, 1) &&
           follows(round, 1, 1) && round.back().kind == FLYX_NODE_CONTEXT &&
           follows(m->round_program(0, -1, false), 0, 1) && (!trees || m->draft_trees_by_default());
    }
    check(ok, std::string(c.model) + " takes the DFlash2 drafter of " + c.drafter +
                  ": its block, its two taps and its context in the prefill, its round and a plain round" +
                  (std::string(c.model).find("muse") == std::string::npos ? ", trees by default" : "") +
                  (err.empty() ? "" : " (" + err + ")"));
  }
}

// What a GGUF drafter may say beyond the plain block, and the block then runs (tiny_draft_softcap.gguf,
// tiny_draft_last_layer.gguf).
void said_and_run(const std::string& dir) {
  const std::string model = dir + "/tiny_gguf.gguf";
  {  // The selector's soft cap, and where it applies when the file does not say: before the correction.
    ModelFile f;
    std::string err;
    const auto m = open_beside(&f, model, dir + "/tiny_draft_softcap.gguf", "dflash2", &err);
    bool ok = false;
    if (m) {
      const flyx_model_desc d = m->desc();
      for (int i = 0; i < d.n_blocks; ++i)
        if (d.blocks[i].kind == FLYX_BLOCK_DFLASH2)
          ok = d.blocks[i].dflash2.softcap == 30.0f && d.blocks[i].dflash2.softcap_mode == FLYX_DFLASH2_SOFTCAP_BEFORE;
      ok = ok && !m->draft_trees_by_default();  // a Qwen3.5 target (a gated delta net): chains unless trees are asked
    }
    check(ok, "a DFlash2 GGUF with final_logit_softcapping opens with softcap=30 and before_correction mode, chains "
              "by default beside the tiny Qwen3.5 (" + err + ")");
  }
  // Causal attention within the block (RadixArk's Qwen4-35B-A3B drafter): said by a GGUF (attention.causal) and by a
  // Hugging Face config (is_causal, here in the .flyx converted from one), the block runs it; tiny_draft.gguf says
  // false, tiny_draft_window.flyx's config is_causal false: both ways.
  struct Causal {
    const char* model;
    const char* drafter;
    int causal;
  };
  for (const Causal& c : {Causal{"tiny_gguf.gguf", "tiny_draft_causal.gguf", 1},
                          Causal{"tiny_gguf.gguf", "tiny_draft.gguf", 0},
                          Causal{"tiny_gguf.gguf", "tiny_draft_causal.flyx", 1},
                          Causal{"tiny_gguf.gguf", "tiny_draft_window.flyx", 0}}) {
    ModelFile f;
    std::string err;
    const auto m = open_beside(&f, dir + "/" + c.model, dir + "/" + c.drafter, "dflash2", &err);
    int causal = -1, window = -1;
    if (m) {
      const flyx_model_desc d = m->desc();
      for (int i = 0; i < d.n_blocks; ++i)
        if (d.blocks[i].kind == FLYX_BLOCK_DFLASH2)
          causal = d.blocks[i].dflash2.causal, window = d.blocks[i].dflash2.window;
    }
    check(causal == c.causal && (c.causal == 0 || window == 8),
          std::string(c.drafter) + " beside " + c.model + ": its block's causal " + std::to_string(c.causal) +
              " (got " + std::to_string(causal) + ", window " + std::to_string(window) + ")" +
              (err.empty() ? "" : " (" + err + ")"));
  }
  {  // A tap after the model's last layer reads its final hidden state: after the output norm (FLYX_TAP_NORMED).
    ModelFile f;
    std::string err;
    const auto m = open_beside(&f, model, dir + "/tiny_draft_last_layer.gguf", "dflash2", &err);
    bool has_post_norm = false;
    if (m) {
      for (const flyx_node& n : m->prefill_program())
        if (n.kind == FLYX_NODE_TAP && n.arg1 == FLYX_TAP_NORMED) has_post_norm = true;
    }
    check(m && has_post_norm,
          "a DFlash2 GGUF tapping the model's last layer: a tap after the output norm (" + err + ")");
  }
}

void refusals(const std::string& dir) {
  const std::string model = dir + "/tiny_gguf.gguf";
  struct Case {
    const char* file;
    const char* says;
    const char* what;
  };
  for (const Case& c : {Case{"tiny_draft_refused_anchor.gguf", "sample_from_anchor", "sampling from the anchor"},
                        Case{"tiny_draft_refused_confidence.gguf", "confidence head", "a confidence head"},
                        Case{"tiny_draft_refused_pattern.gguf", "must be uniform", "layers that do not all slide"}}) {
    ModelFile f;
    std::string err;
    const auto m = open_beside(&f, model, dir + "/" + c.file, "dflash2", &err);
    check(!m && err.find(c.says) != std::string::npos && err.find("companion file 1: ") != std::string::npos,
          std::string("a DFlash2 GGUF with ") + c.what + ": refused, the file named (" + err + ")");
  }
  // A GGUF with a Markov context is a DSpark drafter, never the plain block: a dense model's programs give it no
  // taps, so the file is refused beside one whatever drafter is asked for (tests/e2e/inkling2_test.cpp runs it
  // beside the model it is made for).
  for (const char* drafter : {"dflash2", "dspark", "none"}) {
    ModelFile f;
    std::string err;
    const auto m = open_beside(&f, model, dir + "/tiny_draft_refused_dspark.gguf", drafter, &err);
    check(!m && err.find("companion file 1: a DSpark drafter") != std::string::npos &&
              err.find("does not run") != std::string::npos,
          std::string("a DSpark GGUF beside a model whose programs do not tap for it, --drafter ") + drafter +
              ": refused, the file named (" + err + ")");
  }
  {  // What a drafter's config says is read when it drafts: not chosen, the model opens without it.
    ModelFile f;
    std::string err;
    const auto m = open_beside(&f, model, dir + "/tiny_draft_refused_anchor.gguf", "none", &err);
    check(m && m->drafters() == 0,
          "a drafter the block does not run, not chosen: the model opens without it (" + err + ")");
  }
  // Made for another model (tiny_w4a4.flyx is twice as wide): refused as the file is taken, chosen or not; so is the
  // tiny Qwen3.5's drafter file beside the tiny Qwen3 (as wide, half the layers), which names its target's layers.
  for (const char* drafter : {"dflash2", "none"}) {
    for (const char* file : {"tiny_draft.gguf", "tiny_draft.flyx"}) {
      ModelFile f;
      std::string err;
      const auto m = open_beside(&f, dir + "/tiny_w4a4.flyx", dir + "/" + file, drafter, &err);
      check(!m && err.find("another model") != std::string::npos,
            std::string(file) + " beside a model twice as wide, drafter " + drafter + ": refused (" + err + ")");
    }
    ModelFile f;
    std::string err;
    const auto m = open_beside(&f, dir + "/tiny_qwen3.flyx", dir + "/tiny_draft.flyx", drafter, &err);
    check(!m && err.find("another model") != std::string::npos,
          std::string("a drafter file made for a model of other layers, drafter ") + drafter + ": refused (" + err +
              ")");
  }
  {  // A GGUF drafter names no target: one whose taps lie past the model's layers is refused when it drafts.
    ModelFile f;
    std::string err;
    const auto m = open_beside(&f, dir + "/tiny_qwen3.flyx", dir + "/tiny_draft.gguf", "dflash2", &err);
    check(!m && err.find("DFlash2 tap after layer") != std::string::npos,
          "a GGUF drafter tapping layers the model does not have: refused (" + err + ")");
  }
}

// A DSpine drafter file (tiny_draft_dspine.flyx, made for the tiny Qwen3.5) beside a model: taken beside the tiny
// Qwen3.5 as GGUF; refused beside a model of another width, beside a model with a block drafter already, and when its
// config says what the block does not run (a block past a round's rows, more candidates than the walk keeps, a
// window below zero or none written), the file named.
void dspine_drafters(const std::string& dir) {
  using json = nlohmann::json;
  const std::string model = dir + "/tiny_gguf.gguf", file = dir + "/tiny_draft_dspine.flyx";
  {
    ModelFile f;
    std::string err;
    const auto m = open_beside(&f, model, file, "dspine", &err);
    check(m && m->drafters() == 1, "a DSpine drafter file beside the tiny Qwen3.5 (GGUF): taken (" + err + ")");
  }
  {
    ModelFile f;
    std::string err;
    const auto m = open_beside(&f, dir + "/tiny_w4a4.flyx", file, "dspine", &err);
    check(!m && err.find("another model") != std::string::npos,
          "a DSpine drafter file beside a model twice as wide: refused (" + err + ")");
  }
  {
    ModelFile f;
    std::string err;
    const auto m = open_beside(&f, dir + "/tiny_dspine.flyx", dir + "/tiny_draft.flyx", "all", &err);
    check(!m && err.find("a block drafter already") != std::string::npos,
          "a DFlash2 drafter file beside a model with a DSpine drafter: refused (" + err + ")");
  }
  // The drafter file with its "draft" config edited (the .flyx layout: 24 bytes, the header, its data from 4096).
  std::ifstream in(file, std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  uint32_t version = 0;
  uint64_t length = 0;
  std::memcpy(&version, bytes.data() + 8, 4);
  std::memcpy(&length, bytes.data() + 16, 8);
  const json header = json::parse(bytes.substr(24, length));
  const std::string data = bytes.substr((24 + length + 4095) / 4096 * 4096);
  const auto tmp = std::filesystem::temp_directory_path() /
                   ("flyx_dflash2_test_dspine_" + std::to_string(flyx::os::process_id()) + ".flyx");
  struct Edit {
    const char* what;
    std::function<void(json&)> edit;
    const char* says;
  };
  for (const Edit& c : {Edit{"a block of 17", [](json& d) { d["block"] = 17; }, "block size outside 2..16"},
                        Edit{"17 candidates", [](json& d) { d["topk"] = 17; }, "the walk's candidates outside"},
                        Edit{"a window below zero", [](json& d) { d["window"] = -1; }, "invalid dimensions"},
                        Edit{"no window", [](json& d) { d.erase("window"); }, "window"}}) {
    json h = header;
    c.edit(h["draft"]);
    const std::string text = h.dump();
    check(flyx::testing::write_file(tmp.string(), flyx::testing::flyx_file(text, data, text.size(), version)),
          "write the edited drafter file");
    ModelFile f;
    std::string err;
    ModelFile plain;
    const auto disabled = open_beside(&plain, model, tmp.string(), "none", &err);
    check(disabled && disabled->drafters() == 0, "plain model ignores unsupported canonical DSpine semantics");
    const auto m = open_beside(&f, model, tmp.string(), "dspine", &err);
    check(!m && err.find(c.says) != std::string::npos && err.find("companion file 1: ") != std::string::npos,
          std::string("a DSpine drafter config with ") + c.what + ": refused, the file named (" + err + ")");
  }
  std::error_code ec;
  std::filesystem::remove(tmp, ec);
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc != 2) return 2;
  const std::string dir = argv[1];
  dflash2_validation(dir);
  dense_targets(dir);
  said_and_run(dir);
  refusals(dir);
  dspine_drafters(dir);
  return flyx::test::finish("dflash2_models_test");
}
