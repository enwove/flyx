// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NemoChonk's model layer (models/nemochonk/) on the tiny fixtures tests/e2e/make_nemochonk.py makes, as open_model
// gives it:
//   - the blocks each flavour's per-block arrays give, in the prefill program's order: the embedding and the wide
//     residual's start, each block's mixer (a gated delta product or DSA attention) between its READ and WRITE (the
//     READ with the experts' side read where the block has experts), its dense FFN or experts between their own, the
//     head's READ and the head; the same on every file set (F32 with the MTP inside, BF16 and MXFP4 with a sidecar);
//   - the update count from the gated delta products' shapes (3), decay_min on Flash alone (-20), the router's bias
//     on the logits on Flash alone, the MTP's side rows (its own ffn_pre_exp_norm) on Nano alone;
//   - the inputs each weight takes (design D9): float32 (FLYX_ACT_F32) for every router and every DSA indexer's head
//     weights (index_w), the trunk's and the MTP's, on every file set; 8-bit (FLYX_ACT_Q8) for every matrix in GGML
//     blocks (Q8_0, MXFP4);
//   - the refusals of design 6.3 and 6.7 on the fixture's bad/ copies, each naming what it refuses; the sidecar whose
//     token_embd differs loads, saying the MTP drafts with the model's; drafters the model has no weights for, and
//     MXFP4 experts given inputs other than 8-bit ones (--activations bf16, mxfp8, mxfp8/q8, exact), refused;
//     --activations exact on the F32 file set, whose experts are not in GGML blocks, opens.
//
//   nemochonk_open_test <nemochonk assets dir>
#include <cstdio>
#include <exception>
#include <fstream>
#include <memory>
#include <source_location>
#include <string>
#include <string_view>
#include <vector>

#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "nlohmann/json.hpp"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

// check(), its verdict returned.
bool expect(bool ok, std::string_view what, std::source_location where = std::source_location::current()) {
  check(ok, what, where);
  return ok;
}

// The fixture's flavours: each block's kind as make_nemochonk.py writes it ("M": a gated delta product, "*":
// attention; then "-": a dense FFN, "E": experts, nothing: no FFN).
struct Flavour {
  const char* name;
  std::vector<std::string> blocks;
  int ssm_heads, n_heads, index_heads, experts, experts_used, latent, expert_inter, dense_inter;
  bool bias_on_logits, mtp_side;
  double decay_min;
};
const Flavour kFlavours[] = {
    {"nano", {"M-", "M", "*E", "ME", "M", "*E", "ME", "M-"}, 2, 16, 4, 16, 4, 64, 128, 192, false, true, 0.0},
    {"flash", {"M-", "M", "*E", "ME", "ME", "M", "*E", "ME", "M-"}, 4, 32, 8, 24, 6, 96, 160, 224, true, false, -20.0},
};

// A model and the file it maps (declared first: it outlives the model).
struct Opened {
  std::unique_ptr<ModelFile> file = std::make_unique<ModelFile>();
  std::unique_ptr<interfaces::Model> model;
  std::string error;
};

Opened open(const std::string& path, const std::vector<std::string>& sidecars = {},
            const interfaces::ModelOptions& o = {}) {
  Opened r;
  if (!r.file->open(path, &r.error)) return r;
  for (const std::string& s : sidecars)
    if (!r.file->add(s, &r.error, {}, ModelFile::CompanionRole::Drafter)) return r;
  r.model = interfaces::open_model(*r.file, o, &r.error);
  return r;
}

bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// The kinds of a program's RUN nodes, a letter each: E embed, X expand, R read (r: with the experts' side read), W
// write, G gated delta product, A attention, M dense MLP, O experts, H head.
std::string run_kinds(const interfaces::Model& m, const std::vector<flyx_node>& program) {
  const flyx_model_desc& d = m.desc();
  std::string s;
  for (const flyx_node& n : program) {
    if (n.kind != FLYX_NODE_RUN) continue;
    const flyx_block& b = d.blocks[n.block];
    switch (b.kind) {
      case FLYX_BLOCK_EMBED: s += 'E'; break;
      case FLYX_BLOCK_HC:
        s += b.hc.phase == FLYX_HC_EXPAND ? 'X' : b.hc.phase == FLYX_HC_WRITE ? 'W' : b.hc.has_side ? 'r' : 'R';
        break;
      case FLYX_BLOCK_GDN: s += 'G'; break;
      case FLYX_BLOCK_ATTN: s += 'A'; break;
      case FLYX_BLOCK_MLP: s += 'M'; break;
      case FLYX_BLOCK_MOE: s += 'O'; break;
      case FLYX_BLOCK_HEAD: s += 'H'; break;
      default: s += '?';
    }
  }
  return s;
}

// What the flavour's arrays give, in run_kinds' letters.
std::string expected_kinds(const Flavour& f) {
  std::string s = "EX";
  for (const std::string& b : f.blocks) {
    const bool experts = b.size() > 1 && b[1] == 'E', dense = b.size() > 1 && b[1] == '-';
    s += experts ? "r" : "R";
    s += b[0] == '*' ? "A" : "G";
    s += "W";
    if (experts) s += "ROW";
    if (dense) s += "RMW";
  }
  return s + "RH";
}

const flyx_block* the_mtp(const interfaces::Model& m) {
  const flyx_model_desc& d = m.desc();
  for (int i = 0; i < d.n_blocks; ++i)
    if (d.blocks[i].kind == FLYX_BLOCK_MTP) return &d.blocks[i];
  return nullptr;
}

// Every block of the trunk as the flavour's keys say, and the MTP block's.
void check_blocks(const Flavour& f, const std::string& set, const interfaces::Model& m) {
  const std::string what = std::string(f.name) + " " + set + ": ";
  const flyx_model_desc& d = m.desc();
  check(d.hidden == 256 && d.vocab == 512, what + "the width and the vocabulary");
  const std::string kinds = run_kinds(m, m.prefill_program());
  check(kinds == expected_kinds(f), what + "the prefill program's blocks as the arrays give them: " + kinds);
  check(std::string(m.drafter()) == "mtp", what + "drafts with its MTP layer (" + m.drafter() + ")");
  check(m.default_kv_format() == kv_storage::KvFormat::binary16, what + "binary16 K/V by default");
  int gdp = 0, attention = 0, experts = 0, dense = 0, reads = 0, writes = 0;
  const auto inputs = [&](int w) { return w >= 0 && w < d.n_weights ? d.weights[w].activations : -1; };
  int ggml = 0, ggml_q8 = 0;
  for (int w = 0; w < d.n_weights; ++w) {
    const flyx_tensor_view* t = d.weights[w].t;
    if (!t || !flyx_block_values(t->dtype)) continue;
    ++ggml;
    ggml_q8 += d.weights[w].activations == FLYX_ACT_Q8;
  }
  check(ggml_q8 == ggml, what + "8-bit inputs on every matrix in GGML blocks: " + std::to_string(ggml_q8) + " of " +
                             std::to_string(ggml));
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_GDN) {
      ++gdp;
      check(b.gdn.updates == 3 && b.gdn.nk == f.ssm_heads && b.gdn.nv == f.ssm_heads && b.gdn.dk == 128 &&
                b.gdn.dv == 64 && b.gdn.conv == 4 && b.gdn.body_only && b.gdn.gate_first && b.gdn.out_norm_heads,
            what + "a gated delta product of 3 updates, its heads from the keys");
      check(b.gdn.decay_min == f.decay_min, what + "decay_min " + std::to_string(b.gdn.decay_min));
    } else if (b.kind == FLYX_BLOCK_ATTN) {
      const bool draft = d.states[b.attn.kv].draft != 0;
      attention += !draft;
      check(b.attn.n_heads == f.n_heads && b.attn.n_kv == 1 && b.attn.head_dim == 256 && b.attn.rot_dim == 0 &&
                b.attn.has_indexer && b.attn.index_mode == FLYX_INDEX_DSA && b.attn.index_heads == f.index_heads &&
                b.attn.index_dim == 128 && b.attn.token_budget == 8 && b.attn.index_key_bits == 16,
            what + "NoPE MQA attention reading DSA's top 8");
      check(b.attn.body_only == int(!draft) && d.states[b.attn.index_state].draft == d.states[b.attn.kv].draft,
            what + "a trunk attention is a body, the MTP's norms its input; its indexer's cache beside its K/V");
      check(inputs(b.attn.index_w) == FLYX_ACT_F32,
            what + "the indexer's head weights (indexer.proj) take float32 inputs (FLYX_ACT_F32)" +
                (draft ? ", the MTP's" : ""));
    } else if (b.kind == FLYX_BLOCK_MOE) {
      ++experts;
      check(b.moe.n_experts == f.experts && b.moe.top_k == f.experts_used && b.moe.latent == f.latent &&
                b.moe.inter == f.expert_inter && b.moe.act == FLYX_MOE_RELU2 && b.moe.act_limit == 16.0f &&
                b.moe.gating == 1 && b.moe.norm_weights && b.moe.has_mlp && b.moe.mlp >= 0,
            what + "latent squared-ReLU experts beside their shared expert");
      check(b.moe.router_bias_on_logits == int(f.bias_on_logits),
            what + "the router's bias where router_bias_space puts it");
      check(inputs(b.moe.router) == FLYX_ACT_F32,
            what + "the router (ffn_gate_inp) takes float32 inputs (FLYX_ACT_F32)" +
                (b.moe.body_only ? "" : ", the MTP's"));
      check(d.blocks[b.moe.mlp].kind == FLYX_BLOCK_MLP && d.blocks[b.moe.mlp].mlp.act == FLYX_MOE_RELU2,
            what + "the shared expert a squared-ReLU MLP");
    } else if (b.kind == FLYX_BLOCK_MLP && b.mlp.inter == f.dense_inter) {
      ++dense;
    } else if (b.kind == FLYX_BLOCK_HC) {
      reads += b.hc.phase == FLYX_HC_READ;
      writes += b.hc.phase == FLYX_HC_WRITE;
      check(b.hc.streams == 3, what + "three streams");
    }
  }
  int want_gdp = 0, want_attention = 0, want_experts = 1, want_dense = 0;  // 1: the MTP's experts
  for (const std::string& b : f.blocks) {
    want_gdp += b[0] == 'M';
    want_attention += b[0] == '*';
    want_experts += b.size() > 1 && b[1] == 'E';
    want_dense += b.size() > 1 && b[1] == '-';
  }
  const int layers = int(f.blocks.size()), ffns = want_experts - 1 + want_dense;
  check(gdp == want_gdp && attention == want_attention && experts == want_experts && dense == want_dense,
        what + "the blocks of each kind");
  check(reads == layers + ffns + 1 && writes == layers + ffns, what + "a READ and a WRITE around every body");
  const flyx_block* mtp = the_mtp(m);
  if (!expect(mtp != nullptr, what + "one MTP block")) return;
  check(!mtp->mtp.has_hc && d.blocks[mtp->mtp.mlp].kind == FLYX_BLOCK_MOE &&
            d.blocks[mtp->mtp.attn].kind == FLYX_BLOCK_ATTN,
        what + "the MTP: attention and experts, no wide residual");
  check(mtp->mtp.has_side == int(f.mtp_side) && d.blocks[mtp->mtp.mlp].moe.routed_from_side == int(f.mtp_side),
        what + "the MTP's experts route from its side rows exactly where it has ffn_pre_exp_norm");
  const flyx_norm& side = mtp->mtp.side_norm;
  check(f.mtp_side ? side.w > 0 && side.eps > 0 : side.w == 0 && side.offset == 0 && side.eps == 0,
        what + "its side norm ffn_pre_exp_norm's where it has one, else zeroed (no ABI 142 field set)");
  check(mtp->mtp.embed >= 0 && d.blocks[mtp->mtp.embed].kind == FLYX_BLOCK_EMBED && mtp->mtp.head >= 0 &&
            d.blocks[mtp->mtp.head].kind == FLYX_BLOCK_HEAD,
        what + "the MTP drafts with the trunk's embedding and head");
}

// Every file set of a flavour, as the golden file lists them, opens as the same model.
void test_flavour(const std::string& dir, const Flavour& f) {
  const auto golden = nlohmann::json::parse(std::ifstream(dir + "/golden_nemochonk_" + f.name + ".json"));
  for (const auto& [set, names] : golden.at("files").items()) {
    std::vector<std::string> sidecars;
    for (size_t i = 1; i < names.size(); ++i) sidecars.push_back(dir + "/" + names[i].get<std::string>());
    const Opened o = open(dir + "/" + names[0].get<std::string>(), sidecars);
    if (!expect(o.model != nullptr, std::string(f.name) + " " + set + " opens: " + o.error)) continue;
    check_blocks(f, set, *o.model);
    check(o.model->load_note() == nullptr,
          std::string(f.name) + " " + set + ": no note (its sidecar's tables are the model's)");
    // Without its sidecar the BF16 and MXFP4 models decode plainly; the MTP asked for is refused.
    if (sidecars.empty()) continue;
    const Opened alone = open(dir + "/" + names[0].get<std::string>());
    check(alone.model && std::string(alone.model->drafter()) == "none" && the_mtp(*alone.model) == nullptr,
          std::string(f.name) + " " + set + " without its sidecar: no drafter");
    interfaces::ModelOptions mtp;
    mtp.drafter = "mtp";
    const Opened asked = open(dir + "/" + names[0].get<std::string>(), {}, mtp);
    check(!asked.model && contains(asked.error, "no MTP layer"),
          std::string(f.name) + " " + set + " without its sidecar, --drafter mtp: " + asked.error);
  }
}

// One refusal: the open fails and its reason holds `reason`.
void refused(const std::string& what, const Opened& o, const std::string& reason) {
  std::printf("%s: %s\n", what.c_str(), o.model ? "opened" : o.error.c_str());
  check(!o.model && contains(o.error, reason), what + ": refused, naming " + reason);
}

void test_refusals(const std::string& dir) {
  // The bad sidecars open beside the good model they are copies against.
  const std::string bad = dir + "/bad/", model = dir + "/nemochonk-nano-MXFP4.gguf";
  // The model files' own (6.3).
  refused("a retention off the diagonal", open(bad + "nemochonk-nano-MXFP4-mix.gguf"),
          "nemochonk: blk.7.hc_attn_mix.weight: a retention that mixes streams");
  refused("a decay that grows", open(bad + "nemochonk-nano-MXFP4-decay.gguf"),
          "nemochonk: blk.7.ssm_a.weight: a decay that grows");
  refused("router_bias_space other", open(bad + "nemochonk-nano-MXFP4-bias-space.gguf"),
          "nemochonk: router_bias_space 'other': score or logit");
  refused("two updates a token", open(bad + "nemochonk-nano-MXFP4-u2.gguf"),
          "nemochonk: blk.0: a gated delta product of 2 updates (1 and 3 are built)");
  // The sidecars' (6.7), beside the good model the copies are made against.
  const Opened good = open(model);
  check(good.model && std::string(good.model->drafter()) == "none", "the model alone opens: " + good.error);
  refused("a sidecar of another block count", open(model, {bad + "mtp-nemochonk-nano-MXFP4-block-count.gguf"}),
          "companion file 1: no MTP layer for this model (nemochonk, width 256, 8 layers)");
  refused("a sidecar of another indexer top_k", open(model, {bad + "mtp-nemochonk-nano-MXFP4-indexer.gguf"}),
          "nemochonk: companion file 1: attention.indexer.top_k 16 where the model has 8");
  refused("a sidecar whose MTP block has no experts", open(model, {bad + "mtp-nemochonk-nano-MXFP4-no-experts.gguf"}),
          "nemochonk: companion file 1: block 8, the MTP's, is not attention with experts");
  // Its token_embd's last row differs from the model's: it loads, the MTP drafting with the model's table, and says so.
  const Opened other = open(model, {bad + "mtp-nemochonk-nano-MXFP4-token-embd.gguf"});
  std::printf("a sidecar of another token_embd: %s\n", other.model ? other.model->load_note() : other.error.c_str());
  check(other.model && std::string(other.model->drafter()) == "mtp" && other.model->load_note() &&
            std::string(other.model->load_note()) ==
                "nemochonk: the MTP drafts with the trunk's embedding and head (the sidecar's differ)",
        "a sidecar of another token_embd loads, saying the MTP drafts with the model's: " + other.error);
  // A second MTP beside the one inside.
  refused("a sidecar beside the MTP inside",
          open(dir + "/nemochonk-nano-F32.gguf", {dir + "/mtp-nemochonk-nano-BF16.gguf"}),
          "companion file 1: the model has its MTP layer already");
  // Drafters of the target's taps: no weights for them (the engine's --drafter dflash2 refusal).
  for (const char* drafter : {"dflash2", "dspark", "eagle4"}) {
    interfaces::ModelOptions o;
    o.drafter = drafter;
    refused(std::string("--drafter ") + drafter, open(dir + "/nemochonk-nano-F32.gguf", {}, o),
            std::string("nemochonk: no weights for drafter ") + drafter);
  }
  // MXFP4 experts take 8-bit inputs only (their squared ReLU as llama.cpp computes it): bf16, MXFP8 and, with exact,
  // binary16 ones refused.
  for (const char* how : {"bf16", "mxfp8", "mxfp8/q8", "exact"}) {
    interfaces::ModelOptions o;
    o.activations = how;
    refused(std::string("--activations ") + how, open(dir + "/nemochonk-flash-MXFP4.gguf", {}, o),
            std::string("nemochonk: --activations ") + how + ": its RELU2 latent experts take 8-bit inputs");
  }
  interfaces::ModelOptions q8;
  q8.activations = "q8";
  const Opened eight = open(dir + "/nemochonk-flash-MXFP4.gguf", {}, q8);
  check(eight.model != nullptr, "--activations q8 on MXFP4 experts: " + eight.error);
  // Experts held as float32 are not GGML blocks: exact leaves their inputs as they are.
  interfaces::ModelOptions exact;
  exact.activations = "exact";
  const Opened f32 = open(dir + "/nemochonk-nano-F32.gguf", {}, exact);
  check(f32.model != nullptr, "--activations exact on the F32 file set (float32 experts): " + f32.error);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: nemochonk_open_test <nemochonk assets dir>\n");
    return 2;
  }
  try {
    for (const Flavour& f : kFlavours) test_flavour(argv[1], f);
    test_refusals(argv[1]);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return flyx::test::finish("nemochonk_open");
}
