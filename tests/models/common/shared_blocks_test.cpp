// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What architectures share to build their descriptions, on tables made here (no file):
//  * GGUF names (models/gguf.h): a Gated DeltaNet layer's tensors and an MTP layer's own, llama.cpp's; the MTP
//    layer's block after the target's layers, a companion's under its prefix; null for a name neither has; a head's
//    width from attention.key_length or the hidden size, refused where neither gives a whole one or V's differs;
//  * common::gdn_block: the tensors past the input norm in their fixed order and shapes, the output norm's offset 0
//    and eps, then the state of the block's dimensions and head order, the flags the caller set kept; a missing
//    tensor refused;
//  * DecoderTreeModel's programs: embed, each layer's mixer then FFN, head (a prompt pass's on its last row); a round
//    first drafts (DRAFT of the drafter's block) or takes given drafts (GIVEN), then ACCEPT and COMMIT after the
//    head; plain decoding has neither.
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/modelfile/modelfile.h"
#include "models/common/decoder_tree_model.h"
#include "models/common/gdn_block.h"
#include "models/gguf.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using models::Tables;

namespace {

// A bf16 tensor of this shape whose data no one reads.
void add_view(Tables& T, const std::string& name, std::vector<int64_t> shape) {
  flyx_tensor_view t{};
  t.dtype = FLYX_DT_BF16;
  uint64_t n = 1;
  for (int64_t s : shape) n *= uint64_t(t.shape[t.ndim++] = s);
  t.nbytes = 2 * n;
  T.add_view(name, t);
}

bool shaped(const Tables& T, int w, std::vector<int64_t> shape) {
  const flyx_tensor_view* t = T.weights[size_t(w)].t;
  if (t->ndim != int32_t(shape.size())) return false;
  for (size_t i = 0; i < shape.size(); ++i)
    if (t->shape[i] != shape[i]) return false;
  return true;
}

void gguf_names() {
  const char* gdn[][2] = {{"gdn.qkv", "attn_qkv.weight"},   {"gdn.z", "attn_gate.weight"},
                          {"gdn.a", "ssm_alpha.weight"},    {"gdn.b", "ssm_beta.weight"},
                          {"gdn.out", "ssm_out.weight"},    {"gdn.conv", "ssm_conv1d.weight"},
                          {"gdn.A_log", "ssm_a"},           {"gdn.dt_bias", "ssm_dt.bias"},
                          {"gdn.norm", "ssm_norm.weight"}};
  bool all = true;
  for (const auto& [canonical, gguf] : gdn) {
    const char* name = models::gguf_gdn_layer_name(canonical);
    all = all && name && std::strcmp(name, gguf) == 0;
  }
  check(all, "a GDN layer's nine tensors under llama.cpp's names");
  check(!models::gguf_gdn_layer_name("attn.q") && !models::gguf_gdn_layer_name("gdn") &&
            !models::gguf_gdn_layer_name(""),
        "no GDN name for another layer's tensor");

  const char* mtp[][2] = {{"mtp.fc", "nextn.eh_proj.weight"},
                          {"mtp.norm_emb", "nextn.enorm.weight"},
                          {"mtp.norm_hidden", "nextn.hnorm.weight"},
                          {"mtp.norm", "nextn.shared_head_norm.weight"}};
  all = true;
  for (const auto& [canonical, gguf] : mtp) {
    const char* name = models::gguf_mtp_name(canonical);
    all = all && name && std::strcmp(name, gguf) == 0;
  }
  check(all, "an MTP layer's four tensors of its own under llama.cpp's names");
  check(!models::gguf_mtp_name("mtp.L0.attn.q") && !models::gguf_mtp_name("target.norm"),
        "no MTP name for the MTP layer's attention or the target's tensors");
  check(models::gguf_mtp_block(40, -1) == "blk.40.", "the MTP layer: the block after the target's 40");
  check(models::gguf_mtp_block(40, 2) == ModelFile::companion_name(2, "blk.40."),
        "in a companion, that block under the companion's prefix");

  auto head_dim = [](nlohmann::json keys, int hidden, int heads) -> std::string {
    nlohmann::json header = {{"source", {{"format", "gguf"}}}, {"arch", "x"}, {"gguf", nlohmann::json::object()}};
    for (const auto& [k, v] : keys.items()) header["gguf"]["x." + k] = v;
    try {
      return std::to_string(models::GgufMeta(header).head_dim(hidden, heads, "DSpark "));
    } catch (const std::exception& e) {
      return e.what();
    }
  };
  check(head_dim(nlohmann::json::object(), 512, 8) == "64", "no key_length: the hidden size over the heads");
  check(head_dim({{"attention.key_length", 128}}, 512, 8) == "128" &&
            head_dim({{"attention.key_length", 96}, {"attention.value_length", 96}}, 500, 8) == "96",
        "key_length where given, whatever the hidden size; value_length equal to it");
  check(head_dim(nlohmann::json::object(), 500, 8) == "DSpark GGUF hidden size is not a whole number of heads",
        "no key_length and a hidden size of no whole number of heads refused, the caller's name first");
  check(head_dim({{"attention.key_length", 128}, {"attention.value_length", 64}}, 512, 8) ==
            "DSpark GGUF attention key and value lengths differ",
        "V's width other than K's refused");
}

void gdn_block() {
  const ModelFile none;
  const int H = 64, nk = 2, nv = 4, dk = 8, dv = 16, conv = 4, C = 2 * nk * dk + nv * dv;
  const std::string p = "blk.3.";
  auto name = [&](const std::string& suffix) { return p + models::gguf_gdn_layer_name(suffix); };
  auto make = [&](Tables& T, const char* leave_out) {
    const std::pair<const char*, std::vector<int64_t>> tensors[] = {
        {"gdn.qkv", {C, H}}, {"gdn.z", {nv * dv, H}}, {"gdn.b", {nv, H}},       {"gdn.a", {nv, H}},
        {"gdn.out", {H, nv * dv}}, {"gdn.conv", {C, conv}}, {"gdn.A_log", {nv}}, {"gdn.dt_bias", {nv}},
        {"gdn.norm", {dv}}};
    add_view(T, p + "attn_norm.weight", {H});
    for (const auto& [suffix, shape] : tensors)
      if (!leave_out || std::strcmp(suffix, leave_out) != 0) add_view(T, name(suffix), shape);
    flyx_block b{};
    b.kind = FLYX_BLOCK_GDN;
    auto& g = b.gdn;
    g.hidden = H;
    g.nk = nk;
    g.nv = nv;
    g.dk = dk;
    g.dv = dv;
    g.conv = conv;
    g.head_order = FLYX_GDN_HEADS_TILED;
    g.decay = FLYX_GDN_DECAY_NEG_EXP;
    g.body_only = 1;
    g.out_gate_act = 1;
    g.norm = T.norm(p + "attn_norm.weight", H, 1.0, 1e-6);
    return models::common::gdn_block(T, b, name, 1e-5);
  };

  Tables T(none);
  const int blk = make(T, nullptr);
  check(blk == 0 && T.blocks.size() == 1 && T.blocks[0].kind == FLYX_BLOCK_GDN, "one GDN block added");
  const flyx_gdn_block& g = T.blocks[0].gdn;
  check(g.norm.w == 0 && g.qkv == 1 && g.z == 2 && g.b == 3 && g.a == 4 && g.out == 5 && g.conv_w == 6 &&
            g.A_log == 7 && g.dt_bias == 8 && g.out_norm.w == 9 && T.weights.size() == 10,
        "past the caller's input norm: qkv, z, b, a, out, conv, A_log, dt_bias, the output norm, in that order");
  check(shaped(T, g.qkv, {C, H}) && shaped(T, g.z, {nv * dv, H}) && shaped(T, g.b, {nv, H}) &&
            shaped(T, g.a, {nv, H}) && shaped(T, g.out, {H, nv * dv}) && shaped(T, g.conv_w, {C, conv}) &&
            shaped(T, g.A_log, {nv}) && shaped(T, g.dt_bias, {nv}) && shaped(T, g.out_norm.w, {dv}),
        "each of its shape: qkv and conv of 2 nk dk + nv dv channels, z and out of nv dv, b, a, A_log, dt_bias of nv");
  check(g.out_norm.offset == 0.0 && g.out_norm.eps == 1e-5 && g.norm.offset == 1.0 && g.norm.eps == 1e-6,
        "the output norm's offset 0 and the eps given; the input norm as the caller bound it");
  check(g.head_order == FLYX_GDN_HEADS_TILED && g.decay == FLYX_GDN_DECAY_NEG_EXP && g.body_only == 1 &&
            g.out_gate_act == 1 && g.hidden == H,
        "the caller's head order, decay and flags kept");
  check(T.states.size() == 1 && g.state == 0, "one state, the block's");
  const flyx_state& st = T.states[0];
  check(st.kind == FLYX_STATE_GDN && st.nk == nk && st.nv == nv && st.dk == dk && st.dv == dv && st.conv == conv &&
            st.head_order == FLYX_GDN_HEADS_TILED,
        "the state of the block's dimensions and head order");

  Tables missing(none);
  std::string what;
  try {
    make(missing, "gdn.A_log");
  } catch (const std::exception& e) {
    what = e.what();
  }
  check(what == "missing tensor blk.3.ssm_a", "a missing tensor refused by its name in the file");
}

constexpr int kH = 32, kV = 64;

// Embed, two layers (an attention block and an MLP block each), head; drafter blocks of kind `drafter` beside them.
class TinyDecoder final : public models::common::DecoderTreeModel {
 public:
  explicit TinyDecoder(const ModelFile& file) : DecoderTreeModel(file) {
    add_view(tables_, "target.embed", {kV, kH});
    add_view(tables_, "target.norm", {kH});
    const Tables::NameFn same = [](const std::string& n) { return n; };
    embed_ = tables_.embed_block(kH, kV, same);
    head_ = tables_.head_block(kH, kV, embed_, 0.0, 1e-6, same);
    for (int l = 0; l < 2; ++l) {
      flyx_block attn{}, mlp{};
      attn.kind = FLYX_BLOCK_ATTN;
      mlp.kind = FLYX_BLOCK_MLP;
      mixers_.push_back(tables_.block(attn));
      ffns_.push_back(tables_.block(mlp));
    }
    flyx_block drafter{};
    drafter.kind = FLYX_BLOCK_DFLASH2;
    drafter_ = tables_.block(drafter);
    add_drafter(models::Drafter::kDFlash2, drafter_, {7, false});
    finish(kH, kV);
    init_decoder_tree("tiny", embed_, head_, mixers_, ffns_);
  }
  std::vector<flyx_node> prefill_program() const override { return decoder_prefill_program(reg_); }
  std::vector<flyx_node> round_program(int width, int d, bool given) const override {
    return decoder_round_program(reg_, width, d, given);
  }

  int embed_ = -1, head_ = -1, drafter_ = -1;
  std::vector<int> mixers_, ffns_;
  models::drafters::DrafterRegistry reg_;  // none attached: no taps or contexts
};

bool same_nodes(const std::vector<flyx_node>& got, const std::vector<flyx_node>& want) {
  if (got.size() != want.size()) return false;
  for (size_t i = 0; i < got.size(); ++i)
    if (got[i].kind != want[i].kind || got[i].block != want[i].block || got[i].arg0 != want[i].arg0 ||
        got[i].arg1 != want[i].arg1)
      return false;
  return true;
}

void decoder_programs() {
  const ModelFile none;
  const TinyDecoder m(none);
  const int e = m.embed_, h = m.head_, a0 = m.mixers_[0], f0 = m.ffns_[0], a1 = m.mixers_[1], f1 = m.ffns_[1];
  const std::vector<flyx_node> layers = {
      {FLYX_NODE_RUN, a0, 0, 0}, {FLYX_NODE_RUN, f0, 0, 0}, {FLYX_NODE_RUN, a1, 0, 0}, {FLYX_NODE_RUN, f1, 0, 0}};
  auto with = [&](std::vector<flyx_node> head, std::vector<flyx_node> tail) {
    head.insert(head.end(), layers.begin(), layers.end());
    head.insert(head.end(), tail.begin(), tail.end());
    return head;
  };
  check(same_nodes(m.prefill_program(), with({{FLYX_NODE_RUN, e, 0, 0}}, {{FLYX_NODE_RUN, h, 1, 0}})),
        "a prompt pass: embed, each layer's mixer then FFN, the head on its last row");
  const std::vector<flyx_node> verify_tail = {
      {FLYX_NODE_RUN, h, 0, 0}, {FLYX_NODE_ACCEPT, -1, 3, 0}, {FLYX_NODE_COMMIT, -1, 0, 0}};
  check(same_nodes(m.round_program(3, 0, false),
                   with({{FLYX_NODE_DRAFT, m.drafter_, 3, 0}, {FLYX_NODE_RUN, e, 0, 0}}, verify_tail)),
        "a drafted round: the drafter's block drafts 3, the layers verify, ACCEPT 3 and COMMIT after the head");
  check(same_nodes(m.round_program(3, 0, true),
                   with({{FLYX_NODE_GIVEN, -1, 3, 0}, {FLYX_NODE_RUN, e, 0, 0}}, verify_tail)),
        "a round of given drafts: GIVEN 3 in the drafter's place");
  check(same_nodes(m.round_program(0, 0, false),
                   with({{FLYX_NODE_RUN, e, 0, 0}},
                        {{FLYX_NODE_RUN, h, 0, 0}, {FLYX_NODE_ACCEPT, -1, 0, 0}, {FLYX_NODE_COMMIT, -1, 0, 0}})),
        "plain decoding: no draft, ACCEPT 0");
  std::string what;
  try {
    m.round_program(3, 1, false);
  } catch (const std::out_of_range& ex) {
    what = "out of range";
  }
  check(what == "out of range", "a drafter the model does not hold refused");
}

}  // namespace

int main() {
  gguf_names();
  gdn_block();
  decoder_programs();
  return flyx::test::finish("shared_blocks_test");
}
