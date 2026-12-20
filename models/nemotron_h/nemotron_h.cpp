// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Nemotron-H's sparse MoE models from llama.cpp's GGUF layout (arch "nemotron_h_moe"; convert_hf_to_gguf.py's
// NemotronHModel).  What its file does not say, the architecture does (Hugging Face's NemotronHForCausalLM): the
// experts' activation relu(x)^2 without a gate, the router's sigmoid, the attention's missing rotary, the SSM's output
// gated before its group norm, and dt not clamped.
#include "models/nemotron_h/nemotron_h.h"

#include <climits>
#include <stdexcept>
#include <vector>

#include "models/common/decoder_tree_model.h"
#include "models/gguf.h"

namespace flyx::models::nemotron_h {
namespace {

constexpr const char* kArch = "nemotron_h_moe";

struct Config {
  int hidden = 0, layers = 0, vocab = 0, n_heads = 0, head_dim = 0;
  std::vector<int> n_kv, inter;  // a file layer's: both 0 a Mamba-2 mixer, n_kv an attention, inter an MoE
  int n_experts = 0, top_k = 0, expert_inter = 0, shared_inter = 0;
  float route_scale = 1.f;
  int conv = 0, state = 0, groups = 0, heads = 0, channels = 0;  // Mamba-2
  double eps = 0;
  int trained_ctx = 0;
};

// A per-layer array of `layers` counts (a scalar: every layer's).
std::vector<int> layer_counts(const GgufMeta& m, const char* key, int layers) {
  const auto& v = m.at(key);
  if (v.is_number_integer()) return std::vector<int>(size_t(layers), m.count(key, 0));
  if (!v.is_array() || v.size() != size_t(layers))
    throw std::runtime_error(std::string("GGUF ") + key + ": not a count a layer");
  std::vector<int> out;
  for (const auto& e : v) {
    if (!e.is_number_integer() || e.get<int64_t>() < 0 || e.get<int64_t>() > INT_MAX)
      throw std::runtime_error(std::string("GGUF ") + key + ": out of range");
    out.push_back(e.get<int>());
  }
  return out;
}

Config read_config(const ModelFile& file) {
  if (!GgufMeta::is(file)) throw std::runtime_error("Nemotron-H is read from its GGUF file");
  const GgufMeta m(file);
  Config c;
  const auto* embed = file.tensor("token_embd.weight");
  if (!embed || embed->ndim != 2) throw std::runtime_error("GGUF without a token_embd.weight matrix");
  c.vocab = int(embed->shape[0]);
  c.hidden = m.count("embedding_length");
  c.layers = m.count("block_count");
  c.n_heads = m.count("attention.head_count");
  c.head_dim = m.count("attention.key_length");
  if (m.count("attention.value_length") != c.head_dim)
    throw std::runtime_error("attention key and value lengths differ");
  if (c.layers > kMaxLayers) throw std::runtime_error("too many layers");
  c.n_kv = layer_counts(m, "attention.head_count_kv", c.layers);
  c.inter = layer_counts(m, "feed_forward_length", c.layers);
  c.n_experts = m.count("expert_count");
  c.top_k = m.count("expert_used_count");
  c.expert_inter = m.count("expert_feed_forward_length");
  c.shared_inter = m.count("expert_shared_feed_forward_length");
  c.route_scale = float(m.real_or("expert_weights_scale", 1.0));
  if (m.count_or("expert_shared_count", 1) != 1 || m.count_or("expert_group_count", 1) != 1)
    throw std::runtime_error("more than one shared expert or expert group");
  if (!m.has("expert_weights_norm") || m.at("expert_weights_norm") != true)
    throw std::runtime_error("routed weights that are not normalized");
  constexpr int kSigmoid = 2;  // llama.cpp's LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID
  if (m.count_or("expert_gating_func", kSigmoid) != kSigmoid)
    throw std::runtime_error("a router whose gating is not a sigmoid");
  c.conv = m.count("ssm.conv_kernel", 2);
  c.state = m.count("ssm.state_size");
  c.groups = m.count("ssm.group_count");
  c.heads = m.count("ssm.time_step_rank");  // dt's width: a head's each
  const int inner = m.count("ssm.inner_size");
  c.eps = m.real_or("attention.layer_norm_rms_epsilon", 0);
  if (!(c.eps > 0)) throw std::runtime_error("GGUF without nemotron_h_moe.attention.layer_norm_rms_epsilon");
  c.trained_ctx = m.count_or("context_length", 0, 0);
  if (c.hidden > kMaxWidth || c.expert_inter > kMaxWidth || c.shared_inter > kMaxWidth || inner > kMaxWidth ||
      c.state > kMaxWidth || c.vocab > kMaxVocab || c.n_heads > kMaxHeads || c.head_dim > kMaxHeadDim ||
      c.heads > kMaxHeads || c.top_k > c.n_experts || inner % c.heads || c.heads % c.groups || c.conv > 8 ||
      int64_t(c.groups) * c.state > kMaxWidth || int64_t(c.n_experts) * std::max(c.expert_inter, c.hidden) > INT_MAX)
    throw std::runtime_error("invalid Nemotron-H GGUF configuration");
  c.channels = inner / c.heads;
  return c;
}

// A tensor's GGUF name from the canonical name the Tables builders ask for ("target.L<i>.attn.q").
std::string gguf_name(const std::string& name) {
  if (const char* top = gguf_top_name(name)) return top;
  const size_t dot = name.find('.', 8);  // "target.L<i>."
  if (const char* mapped = gguf_dense_layer_name(std::string_view(name).substr(dot + 1), "attn_norm.weight"))
    return "blk." + name.substr(8, dot - 8) + "." + mapped;
  throw std::out_of_range("unknown Nemotron-H GGUF tensor: " + name);
}

class NemotronH final : public common::DecoderTreeModel {
 public:
  explicit NemotronH(const ModelFile& file) : common::DecoderTreeModel(file) {}
  bool build(const ModelFile& file, const ModelOptions& o, std::string* err);
  std::vector<flyx_node> prefill_program() const override;
  std::vector<flyx_node> round_program(int width, int d, bool given) const override;

 private:
  int mamba(int layer, const Config& c);
  int moe(int layer, const Config& c);

  int embed_ = -1, head_ = -1;
  std::vector<int> run_;  // the file's layers' blocks in their order
};

int NemotronH::mamba(int layer, const Config& c) {
  Tables& T = tables_;
  const std::string blk = "blk." + std::to_string(layer) + ".";
  const int H = c.hidden, V = c.heads * c.channels, C = V + 2 * c.groups * c.state;
  // ssm_in's rows: the gate z | the conv's x, B and C | dt
  T.split_merged(blk, "ssm_in.weight", "ssm_in.z", V, "ssm_in.rest", C + c.heads);
  T.split_merged(blk, "ssm_in.rest", "ssm_in.conv", C, "ssm_in.dt", c.heads);
  flyx_state st{};
  st.kind = FLYX_STATE_GDN;
  st.gdn_rule = FLYX_GDN_RULE_SSM;
  st.nk = c.groups;
  st.nv = c.heads;
  st.dk = c.state;
  st.dv = c.channels;
  st.conv = c.conv;
  st.head_order = FLYX_GDN_HEADS_GROUPED;
  flyx_block b{};
  b.kind = FLYX_BLOCK_GDN;
  auto& g = b.gdn;
  g.rule = st.gdn_rule;
  g.hidden = H;
  g.nk = st.nk;
  g.nv = st.nv;
  g.dk = st.dk;
  g.dv = st.dv;
  g.conv = st.conv;
  g.head_order = st.head_order;
  g.decay = FLYX_GDN_DECAY_NEG_EXP;
  g.norm = T.norm(blk + "attn_norm.weight", H, 0.0, c.eps);
  g.qkv = T.weight(blk + "ssm_in.conv", {C, H});
  g.z = T.weight(blk + "ssm_in.z", {V, H});
  g.b = T.weight(blk + "ssm_in.dt", {c.heads, H});
  g.a = -1;
  g.out = T.weight(blk + "ssm_out.weight", {H, V});
  g.conv_w = T.weight(blk + "ssm_conv1d.weight", {C, c.conv});
  g.conv_b = T.weight(blk + "ssm_conv1d.bias", {C});
  g.A_log = T.weight(blk + "ssm_a", {c.heads, 1});
  g.D = T.weight(blk + "ssm_d", {c.heads, 1});
  g.dt_bias = T.weight(blk + "ssm_dt.bias", {c.heads});
  g.out_norm = {T.weight(blk + "ssm_norm.weight", {c.groups, V / c.groups}), 0, 0.0, c.eps};
  g.state = T.state(st);
  return T.block(b);
}

int NemotronH::moe(int layer, const Config& c) {
  Tables& T = tables_;
  const std::string blk = "blk." + std::to_string(layer) + ".";
  const int H = c.hidden, I = c.expert_inter, E = c.n_experts, S = c.shared_inter;
  flyx_block b{};
  b.kind = FLYX_BLOCK_MOE;
  auto& m = b.moe;
  m.hidden = H;
  m.inter = I;
  m.n_experts = E;
  m.top_k = c.top_k;
  m.gating = 1;
  m.norm_weights = 1;
  m.norm_eps = 1e-20f;
  m.route_scale = c.route_scale;
  m.act = FLYX_MOE_RELU2;
  m.norm = T.norm(blk + "attn_norm.weight", H, 0.0, c.eps);
  m.router = T.weight(blk + "ffn_gate_inp.weight", {E, H});
  m.router_bias = T.weight(blk + "exp_probs_b.bias", {E});
  m.router_logit_b = -1;
  m.gate = m.up = -1;
  m.gate_up = T.weight(blk + "ffn_up_exps.weight", {E, I, H});  // FLYX_MOE_RELU2: up alone
  m.down = T.weight(blk + "ffn_down_exps.weight", {E, H, I});
  m.gate_b = m.up_b = m.down_b = -1;
  m.has_shared = 1;
  m.shared_inter = S;
  m.shared_gate = m.shared_router = -1;
  m.shared_up = T.weight(blk + "ffn_up_shexp.weight", {S, H});
  m.shared_down = T.weight(blk + "ffn_down_shexp.weight", {H, S});
  m.post_conv = m.res_query = -1;
  m.loop_ctrl_down = m.loop_ctrl_gain = m.loop_ctrl_forget = -1;
  m.sconv = -1;
  return T.block(b);
}

bool NemotronH::build(const ModelFile& file, const ModelOptions& o, std::string* err) {
  const Config c = read_config(file);
  if (file.header().contains("companions") && !file.header().at("companions").empty())
    return *err = "a Nemotron-H model takes no file beside it (no drafter or projector of its own)", false;
  trained_ctx_ = c.trained_ctx;
  // binary16 K/V: 3 KB a position (six attention layers of two K/V heads), and FP8's drop is visible (docs/models.md)
  kv_fp8_by_default_ = false;
  verify_scales_with_width_ = true;  // every row reads its own experts
  std::vector<Drafter> drafters;
  if (!choose_drafters(o, DrafterSources{}, &drafters, err)) return false;
  if (!tables_.set_activations(o.activations, declared_activations(file), o.fp4_inputs, err)) return false;

  Tables& T = tables_;
  embed_ = T.embed_block(c.hidden, c.vocab, gguf_name);
  head_ = T.head_block(c.hidden, c.vocab, embed_, 0.0, c.eps, gguf_name);
  std::vector<int> mixers, ffns;  // the tree's layers: a mixer and the MoE after it, if one is
  for (int i = 0; i < c.layers; ++i) {
    const size_t at = size_t(i);
    if (c.inter[at]) {
      if (c.n_kv[at] || mixers.empty() || ffns.back() >= 0)
        throw std::runtime_error("layer " + std::to_string(i) + ": experts without a mixer of their own before them");
      ffns.back() = moe(i, c);
      run_.push_back(ffns.back());
      continue;
    }
    if (c.n_kv[at]) {
      if (c.n_heads % c.n_kv[at]) throw std::runtime_error("K/V heads that do not divide the heads");
      AttnBlockSpec a{c.hidden, c.n_heads, c.n_kv[at], c.head_dim, 0, FLYX_GATE_NONE, 0.0, 0.0, c.eps};
      a.qk_norm = false;
      mixers.push_back(T.attn_block("target.L" + std::to_string(i) + ".", a, gguf_name));
    } else {
      mixers.push_back(mamba(i, c));
    }
    ffns.push_back(-1);
    run_.push_back(mixers.back());
  }
  finish(c.hidden, c.vocab);
  init_decoder_tree(kArch, embed_, head_, std::move(mixers), std::move(ffns));
  return true;
}

std::vector<flyx_node> NemotronH::prefill_program() const {
  std::vector<flyx_node> p;
  p.push_back({FLYX_NODE_RUN, embed_, 0, 0});
  for (int b : run_) p.push_back({FLYX_NODE_RUN, b, 0, 0});
  p.push_back({FLYX_NODE_RUN, head_, 1, 0});
  return p;
}

// Plain decoding (width 0) or a round of given drafts (prompt lookup).
std::vector<flyx_node> NemotronH::round_program(int width, int /*d*/, bool given) const {
  std::vector<flyx_node> p;
  if (width > 0) {
    if (!given) throw std::logic_error("Nemotron-H holds no drafter of its own");
    p.push_back({FLYX_NODE_GIVEN, -1, width, 0});
  }
  p.push_back({FLYX_NODE_RUN, embed_, 0, 0});
  for (int b : run_) p.push_back({FLYX_NODE_RUN, b, 0, 0});
  p.push_back({FLYX_NODE_RUN, head_, 0, 0});
  p.push_back({FLYX_NODE_ACCEPT, -1, width, 0});
  p.push_back({FLYX_NODE_COMMIT, -1, 0, 0});
  return p;
}

}  // namespace

std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& o, std::string* err) {
  auto m = std::make_unique<NemotronH>(file);
  return m->build(file, o, err) ? std::move(m) : nullptr;
}

}  // namespace flyx::models::nemotron_h
