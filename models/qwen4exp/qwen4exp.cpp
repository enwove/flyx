// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/qwen4exp/qwen4exp.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <vector>

#include "models/drafters/registry.h"
#include "models/gguf.h"
#include "models/vision/qwen3vl.h"

namespace flyx::models::qwen4exp {
namespace {

// Bundled routing count priors (bench/expert_profiles/generate.py), one table a checkpoint family: a row is one layer's
// router fingerprint and its experts' decode route counts on flyx's own corpus (Qwen4-35B-A3B's per corpus prompt, so
// that the machine's own routes outweigh it from the first request).
namespace flash_next {  // Qwen3.8-Flash-Next: 48 layers x 512 experts
struct DefaultRow {
  uint64_t router;
  uint16_t scores[512];
};
#include "models/qwen4exp/default_expert_scores.inc"
}  // namespace flash_next

namespace qwen4_35b {  // Qwen4-35B-A3B: 40 layers and the file's MTP layer x 256 experts
struct DefaultRow {
  uint64_t router;
  uint16_t scores[256];
};
#include "models/qwen4exp/default_expert_scores_35b_a3b.inc"
}  // namespace qwen4_35b

template <typename Row, size_t N>
std::span<const uint16_t> table_scores(const Row (&rows)[N], uint64_t router, size_t experts) {
  for (const auto& row : rows)
    if (router == row.router && experts == std::size(row.scores)) return row.scores;
  return {};
}

constexpr uint64_t kFingerprintSeed = 14695981039346656037ull;

// FNV-1a over 8-byte words, the tail's bytes zero-padded (matches bench/expert_profiles/generate.py).
uint64_t fingerprint_bytes(uint64_t h, const void* data, size_t bytes) {
  const auto* p = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < bytes; i += 8) {
    uint64_t word = 0;
    std::memcpy(&word, p + i, std::min<size_t>(8, bytes - i));
    h = (h ^ word) * 1099511628211ull;
  }
  return h;
}

uint64_t fingerprint_tensor_whole(uint64_t h, const flyx_tensor_view* v) {
  if (!v) return h;
  const int64_t meta[6] = {v->dtype, v->ndim, v->shape[0], v->shape[1], v->shape[2], int64_t(v->nbytes)};
  h = fingerprint_bytes(h, meta, sizeof(meta));
  if (!v->data) return h;
  return fingerprint_bytes(h, v->data, v->nbytes);
}

const uint16_t* lookup_expert_prior(const flyx_tensor_view* router, const flyx_tensor_view* bias, size_t experts) {
  const uint64_t fp = fingerprint_tensor_whole(fingerprint_tensor_whole(kFingerprintSeed, router), bias);
  const auto scores = default_expert_scores(fp, experts);
  return scores.empty() ? nullptr : scores.data();
}

void require(bool valid, const std::string& what) {
  if (!valid) throw std::runtime_error("qwen4exp: " + what);
}

int product(int a, int b) {
  require(a > 0 && b > 0 && a <= INT_MAX / b, "dimension product outside int32 range");
  return a * b;
}

std::vector<uint64_t> integers(const GgufMeta& m, const char* name, size_t count) {
  const auto& array = m.at(name);
  require(array.is_array() && array.size() == count, std::string(name) + ": incorrect array length");
  std::vector<uint64_t> out;
  for (const auto& x : array) {
    require(x.is_number_integer() && (x.is_number_unsigned() || x.get<int64_t>() >= 0),
            std::string(name) + ": expected nonnegative integer");
    out.push_back(x.get<uint64_t>());
  }
  return out;
}

class Decoder final : public Model {
 public:
  explicit Decoder(const ModelFile& file) : Model(file), meta_(file) {}
  const char* load_note() const override {
    return dense_only_ ? "qwen4exp GGUF attention.compress_ratios are all zero. Using full dense attention (sparse QSA disabled)." : nullptr;
  }
  void build(const ModelFile& file, const ModelOptions& options);
  interfaces::LayerWork layer_work(const interfaces::LayerWorkInput& in) const override {
    Qwen4ExpLayerDims dims;
    dims.hidden = h_;
    dims.inter = meta_.count_or("feed_forward_length", 0, 0);
    dims.n_heads = meta_.count_or("attention.head_count", 0, 0);
    dims.n_kv = meta_.count_or("attention.head_count_kv", 0, 0);
    dims.head_dim = meta_.count_or("attention.key_length", 0, 0);
    dims.n_experts = meta_.count_or("expert_count", 0, 0);
    dims.top_k = meta_.count_or("expert_used_count", 0, 0);
    dims.expert_inter = meta_.count_or("expert_feed_forward_length", 0, 0);
    const int sink = meta_.count_or("attention.sink_size", 0, 0);
    const int budget = meta_.count_or("attention.indexer.top_k", 0, 0);
    const int group = meta_.count_or("attention.indexer.group_size", 0, 0);
    dims.qsa_sink = sink;
    dims.qsa_keep = group > 0 ? budget / group : 0;
    dims.qsa_group = group;
    return qwen4exp_layer_work(in, dims);
  }
  std::vector<flyx_node> prefill_program() const override {
    auto p = trunk_;
    drafters_reg_.emit_contexts(&p);
    p.push_back({FLYX_NODE_RUN, head_, 1, 0});
    return p;
  }
  std::vector<flyx_node> round_program(int width, int d, bool given) const override {
    std::vector<flyx_node> p;
    if (width > 0)
      p.push_back(given ? flyx_node{FLYX_NODE_GIVEN, -1, width, 0}
                        : flyx_node{FLYX_NODE_DRAFT, drafters_.at(size_t(d)).block, width, 0});
    p.insert(p.end(), trunk_.begin(), trunk_.end());
    p.push_back({FLYX_NODE_RUN, head_, 0, 0});
    p.push_back({FLYX_NODE_ACCEPT, -1, width, 0});
    p.push_back({FLYX_NODE_COMMIT, -1, 0, 0});
    drafters_reg_.emit_contexts(&p);
    return p;
  }

 private:
  struct LayerBlocks {
    int ple = -1;
    int hc_attn_mix = -1;
    int mixer = -1;
    int hc_attn_scatter = -1;
    int hc_ffn_mix = -1;
    int ffn = -1;
    int hc_ffn_scatter = -1;
  };
  int hc_block(int phase, const std::string& prefix, int rank, double eps);
  flyx_norm input_norm(const std::string& name, double eps);
  std::string ffn_norm_name(const std::string& prefix) const;
  int gdn_block(const std::string& prefix);
  int attn_block(const std::string& prefix, int ratio, bool draft, const GgufMeta& m, double eps);
  int ffn_block(const std::string& prefix, const GgufMeta& m, double eps);
  int mlp_block(const std::string& prefix, const GgufMeta& m, double eps);
  int moe_block(const std::string& prefix, const GgufMeta& m, double eps);
  int ple_block(const std::string& prefix);
  GgufMeta meta_;
  int h_ = 0, streams_ = 0, rank_ = 0, wide_ = 0, vocab_ = 0;
  int embed_ = -1, head_ = -1;
  bool hc_ = false;  // hyper-connections: streams_ residual streams; else one, a plain pre-norm residual
  bool dense_only_ = false;
  int out_gate_act_ = 1;  // flyx_gdn_block::out_gate_act
  double eps_ = 0;
  std::vector<uint64_t> multipliers_, offsets_, moduli_;
  std::vector<flyx_node> trunk_;
  drafters::DrafterRegistry drafters_reg_;
};

int Decoder::hc_block(int phase, const std::string& prefix, int rank, double eps) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_HC;
  auto& c = b.hc;
  c.phase = phase;
  c.hidden = h_;
  c.streams = streams_;
  c.rank = rank;
  c.norm.w = c.down = c.up = c.inject = -1;
  if (phase == FLYX_HC_MIX)
    tables_.split_merged(prefix, "down_inject.weight", "down.weight", rank, "inject.weight", streams_);
  if (phase == FLYX_HC_MIX || phase == FLYX_HC_COLLAPSE) {
    c.norm = tables_.norm(prefix + "norm.weight", wide_, 0, eps);
    c.down = tables_.weight(prefix + "down.weight", {rank, wide_});
    c.up = tables_.weight(prefix + "up.weight", {wide_, rank});
    c.inject = phase == FLYX_HC_MIX ? tables_.weight(prefix + "inject.weight", {streams_, wide_}) : -1;
  }
  return tables_.block(b);
}

// A mixer's or FFN's input.  Inside hyper-connections it is the MIX phase's mixed rows and the block a body: no norm
// of its own, its projection written for SCATTER.  In a plain residual it is the residual normed by the layer's
// weight (llama.cpp's names, as Qwen3.5's), and the block adds its projection.
flyx_norm Decoder::input_norm(const std::string& name, double eps) {
  return hc_ ? flyx_norm{-1, 0, 0.0, 0.0} : tables_.norm(name, h_, 0, eps);
}

// A plain layer's FFN norm: post_attention_norm, as llama.cpp names Qwen3.5's (Transformers' post_attention_layernorm,
// the FFN's input norm), or ffn_norm, as its other families name it.  A file with both does not say which it is.
std::string Decoder::ffn_norm_name(const std::string& p) const {
  const bool post = tables_.has(p + "post_attention_norm.weight"), ffn = tables_.has(p + "ffn_norm.weight");
  require(!(post && ffn), p + "post_attention_norm.weight beside " + p + "ffn_norm.weight: which norms the FFN's input");
  return p + (ffn ? "ffn_norm.weight" : "post_attention_norm.weight");
}

int Decoder::gdn_block(const std::string& p) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_GDN;
  auto& g = b.gdn;
  g.body_only = hc_ ? 1 : 0;
  g.out_gate_act = out_gate_act_;
  g.norm = input_norm(p + "attn_norm.weight", eps_);
  g.hidden = h_;
  g.nk = meta_.count("ssm.group_count");
  g.nv = meta_.count("ssm.time_step_rank");
  g.dk = g.dv = meta_.count("ssm.state_size");
  g.conv = meta_.count("ssm.conv_kernel");
  const int v = product(g.nv, g.dv), q = product(2, product(g.nk, g.dk));
  require(g.nv % g.nk == 0 && q <= INT_MAX - v && v == meta_.count("ssm.inner_size"), "inconsistent GDN dimensions");
  const int channels = q + v;
  tables_.split_merged(p, "attn_qkv_gate.weight", "attn_qkv.weight", channels, "attn_gate.weight", v);
  tables_.split_merged(p, "ssm_beta_alpha.weight", "ssm_beta.weight", g.nv, "ssm_alpha.weight", g.nv);
  g.head_order = FLYX_GDN_HEADS_TILED;
  g.decay = FLYX_GDN_DECAY_NEG_EXP;
  g.qkv = tables_.weight(p + "attn_qkv.weight", {channels, h_});
  g.z = tables_.weight(p + "attn_gate.weight", {v, h_});
  g.b = tables_.weight(p + "ssm_beta.weight", {g.nv, h_});
  g.a = tables_.weight(p + "ssm_alpha.weight", {g.nv, h_});
  g.out = tables_.weight(p + "ssm_out.weight", {h_, v});
  g.conv_w = tables_.weight(p + "ssm_conv1d.weight", {channels, g.conv});
  g.A_log = tables_.weight(p + "ssm_a", {g.nv});
  g.dt_bias = tables_.weight(p + "ssm_dt.bias", {g.nv});
  g.out_norm = tables_.norm(p + "ssm_norm.weight", g.dv, 0, eps_);
  flyx_state st{};
  st.kind = FLYX_STATE_GDN;
  st.nk = g.nk;
  st.nv = g.nv;
  st.dk = g.dk;
  st.dv = g.dv;
  st.conv = g.conv;
  st.head_order = g.head_order;
  g.state = tables_.state(st);
  return tables_.block(b);
}

int Decoder::attn_block(const std::string& p, int ratio, bool draft, const GgufMeta& m, double eps) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_ATTN;
  auto& a = b.attn;
  a.body_only = hc_ ? 1 : 0;
  a.norm = input_norm(p + "attn_norm.weight", eps);
  a.q_b = a.k_b = a.v_b = a.o_b = a.sinks = -1;
  a.hidden = h_;
  a.n_heads = m.count("attention.head_count");
  a.n_kv = m.count("attention.head_count_kv");
  a.head_dim = m.count("attention.key_length");
  a.rot_dim = m.count("rope.dimension_count");
  require(!(a.rot_dim % 2) && a.rot_dim <= a.head_dim && a.n_heads % a.n_kv == 0 &&
              a.head_dim == m.count("attention.value_length"),
          "inconsistent attention dimensions");
  const auto sections = integers(m, "rope.dimension_sections", 4);
  for (int i = 0; i < 3; ++i) {
    require(sections[i] <= uint64_t(a.rot_dim / 2), "invalid RoPE section");
    a.mrope_section[i] = int(sections[i]);
  }
  require(sections[0] + sections[1] + sections[2] == uint64_t(a.rot_dim / 2) && sections[3] == 0,
          "invalid RoPE sections");
  a.mrope_interleaved = 1;
  a.theta = m.real_or("rope.freq_base", 10000000);
  // Rotary scaling: plain RoPE ("none") or YaRN ("yarn", ABI 77). Other scaling types are refused rather than
  // silently decoded as plain RoPE.
  const std::string scale_type = m.text_or("rope.scaling.type", "none");
  if (scale_type == "none") {
    require(m.real_or("rope.scaling.factor", 1) == 1,
            "rotary scaling (rope.scaling.type 'none' with rope.scaling.factor != 1) is not supported");
  } else if (scale_type == "yarn") {
    const double factor = m.real_or("rope.scaling.factor", 0);
    require(std::isfinite(factor) && factor > 1.0, "YaRN requires rope.scaling.factor > 1");
    const int orig_ctx = m.count("rope.scaling.original_context_length");
    const double beta_fast = m.real_or("rope.scaling.yarn_beta_fast", 32.0);
    const double beta_slow = m.real_or("rope.scaling.yarn_beta_slow", 1.0);
    double ext_factor = 1.0;
    if (m.has("rope.scaling.yarn_ext_factor")) {
      const auto& v = m.at("rope.scaling.yarn_ext_factor");
      require(v.is_number() && std::isfinite(v.get<double>()) && v.get<double>() >= 0.0,
              "rope.scaling.yarn_ext_factor: expected finite number >= 0");
      ext_factor = v.get<double>();
    }
    require(std::isfinite(beta_fast) && beta_fast > 0.0 && std::isfinite(beta_slow) && beta_slow > 0.0 &&
                beta_fast >= beta_slow,
            "invalid YaRN beta_fast/beta_slow parameters");
    const bool has_af = m.has("rope.scaling.attn_factor"), has_yaf = m.has("rope.scaling.yarn_attn_factor");
    double base_af = 0.0;
    if (has_af) base_af = m.real_or("rope.scaling.attn_factor", 0.0);
    if (has_yaf) {
      const double yaf = m.real_or("rope.scaling.yarn_attn_factor", 0.0);
      require(!has_af || base_af == yaf, "conflicting rope.scaling.attn_factor and rope.scaling.yarn_attn_factor");
      base_af = yaf;
    }
    double mscale = base_af > 0.0 ? base_af : (0.1 * std::log(factor) + 1.0);
    if (m.has("rope.scaling.yarn_log_multiplier")) {
      const auto& v = m.at("rope.scaling.yarn_log_multiplier");
      require(v.is_number() && std::isfinite(v.get<double>()), "rope.scaling.yarn_log_multiplier: not a finite number");
      const double log_mul = v.get<double>();
      if (log_mul != 0.0) mscale = (base_af > 0.0 ? base_af : 1.0) * (1.0 + log_mul * std::log(factor));
    }
    int truncate = 1;
    if (m.has("rope.scaling.yarn_truncate")) {
      require(m.at("rope.scaling.yarn_truncate").is_boolean(), "rope.scaling.yarn_truncate: not a boolean");
      truncate = m.at("rope.scaling.yarn_truncate").get<bool>() ? 1 : 0;
    }
    require(std::isfinite(mscale) && mscale > 0.0, "invalid YaRN attention factor");
    a.yarn = {factor, orig_ctx, truncate, beta_fast, beta_slow, mscale, ext_factor};
  } else {
    require(false, "rotary scaling (rope.scaling.type '" + scale_type + "') is not supported");
  }
  a.gate = FLYX_GATE_PER_HEAD;
  const int q = product(a.n_heads, a.head_dim), kv = product(a.n_kv, a.head_dim);
  a.q = tables_.weight(p + "attn_q.weight", {product(2, q), h_});
  a.k = tables_.weight(p + "attn_k.weight", {kv, h_});
  a.v = tables_.weight(p + "attn_v.weight", {kv, h_});
  a.o = tables_.weight(p + "attn_output.weight", {h_, q});
  a.q_norm = tables_.norm(p + "attn_q_norm.weight", a.head_dim, 0, eps);
  a.k_norm = tables_.norm(p + "attn_k_norm.weight", a.head_dim, 0, eps);
  flyx_state st{};
  st.kind = FLYX_STATE_KV;
  st.draft = draft ? 1 : 0;
  st.layers = 1;
  st.n_kv = a.n_kv;
  st.head_dim = a.head_dim;
  a.kv = tables_.state(st);
  a.index_q = a.index_k = a.index_q_norm.w = a.index_k_norm.w = a.index_state = -1;
  // A QSA layer's indexer (ratio > 0).  A dense layer's is read where the file holds one, as a QSA model's dense layers
  // do; a file without QSA (no attention.compress_ratios) has none.
  if (!draft && (ratio > 0 || tables_.has(p + "indexer.q_proj.weight"))) {
    a.index_heads = m.count("attention.indexer.head_count");
    a.index_kv_heads = 1;
    a.index_dim = m.count("attention.indexer.key_length");
    a.token_budget = m.count("attention.indexer.top_k");
    require(a.index_dim >= a.rot_dim && (!ratio || (ratio >= 2 && a.token_budget % ratio == 0)),
            "invalid indexer dimensions");
    a.index_q = tables_.weight(p + "indexer.q_proj.weight", {product(a.index_heads, a.index_dim), h_});
    a.index_k = tables_.weight(p + "indexer.k_proj.weight", {a.index_dim, h_});
    a.index_q_norm = tables_.norm(p + "indexer.q_norm.weight", a.index_dim, 0, eps);
    a.index_k_norm = tables_.norm(p + "indexer.k_norm.weight", a.index_dim, 0, eps);
    if (ratio) {
      a.has_indexer = 1;
      a.group_size = ratio;
      st.kind = FLYX_STATE_INDEXER;
      st.n_kv = 1;
      st.head_dim = a.index_dim;
      a.index_state = tables_.state(st);
    }
  }
  return tables_.block(b);
}

// The FFN: routed experts where the file has them (expert_count > 0: Qwen4-35B-A3B), else a dense SwiGLU MLP
// (feed_forward_length: Qwen4-4B and -27B).  Inside hyper-connections either is a body.
int Decoder::ffn_block(const std::string& p, const GgufMeta& m, double eps) {
  return m.count_or("expert_count", 0, 0) > 0 ? moe_block(p, m, eps) : mlp_block(p, m, eps);
}

int Decoder::mlp_block(const std::string& p, const GgufMeta& m, double eps) {
  for (const char* name : {"ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_gate_up_exps.weight",
                           "ffn_down_exps.weight"})
    require(!tables_.has(p + name), p + name + ": routed experts in a file without expert_count");
  require(m.has("feed_forward_length"),
          "missing feed_forward_length (required for a dense FFN when expert_count is absent)");
  flyx_block b{};
  b.kind = FLYX_BLOCK_MLP;
  auto& f = b.mlp;
  f.hidden = h_;
  f.inter = m.count("feed_forward_length");
  f.body_only = hc_ ? 1 : 0;
  f.norm = hc_ ? flyx_norm{-1, 0, 0.0, 0.0} : tables_.norm(ffn_norm_name(p), h_, 0, eps);
  // gate and up as one matrix of their rows, as llama.cpp's converters write some families' (ffn_gate_up)
  tables_.split_merged(p, "ffn_gate_up.weight", "ffn_gate.weight", f.inter, "ffn_up.weight", f.inter);
  f.gate = tables_.weight(p + "ffn_gate.weight", {f.inter, h_});
  f.up = tables_.weight(p + "ffn_up.weight", {f.inter, h_});
  f.down = tables_.weight(p + "ffn_down.weight", {h_, f.inter});
  return tables_.block(b);
}

int Decoder::moe_block(const std::string& p, const GgufMeta& m, double eps) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_MOE;
  auto& f = b.moe;
  f.hidden = h_;
  f.body_only = hc_ ? 1 : 0;
  f.norm.w = f.router_bias = f.res_query = f.post_conv = f.sconv = -1;
  if (!hc_) f.norm = tables_.norm(ffn_norm_name(p), h_, 0, eps);
  f.gate_b = f.up_b = f.down_b = f.router_logit_b = -1;
  f.n_experts = m.count("expert_count");
  f.top_k = m.count("expert_used_count");
  f.inter = m.count("expert_feed_forward_length");
  require(f.top_k <= f.n_experts, "invalid routed expert count");
  // Routing as Transformers' Qwen4Exp: a softmax over every expert, the top_k kept and their weights normalized
  // (norm_topk_prob).  llama.cpp's keys where a file has them: expert_weights_norm (norm_topk_prob), the gate's
  // function (1 softmax, 2 sigmoid) and a scale on the kept weights (0: none).
  f.norm_weights = 1;
  if (m.has("expert_weights_norm")) {
    require(m.at("expert_weights_norm").is_boolean(), "expert_weights_norm: not a boolean");
    f.norm_weights = m.at("expert_weights_norm").get<bool>() ? 1 : 0;
  }
  const int gating = m.count_or("expert_gating_func", 1);
  require(gating == 1 || gating == 2, "expert_gating_func " + std::to_string(gating) + " (1 softmax or 2 sigmoid)");
  f.gating = gating == 2 ? 1 : 0;
  f.route_scale = 1;
  if (m.has("expert_weights_scale")) {
    const auto& v = m.at("expert_weights_scale");
    require(v.is_number() && std::isfinite(v.get<double>()) && v.get<double>() >= 0,
            "expert_weights_scale: not a finite number at least 0");
    if (v.get<double>() > 0) f.route_scale = float(v.get<double>());
  }
  f.router = tables_.weight(p + "ffn_gate_inp.weight", {f.n_experts, h_});
  f.expert_prior = lookup_expert_prior(tables_.tensor(p + "ffn_gate_inp.weight"), nullptr, size_t(f.n_experts));
  f.separate_gate_up = !tables_.has(p + "ffn_gate_up_exps.weight");
  require(f.separate_gate_up || (!tables_.has(p + "ffn_gate_exps.weight") &&
                                 !tables_.has(p + "ffn_up_exps.weight")),
          "ambiguous routed gate/up weights");
  if (f.separate_gate_up) {
    f.gate = tables_.weight(p + "ffn_gate_exps.weight", {f.n_experts, f.inter, h_});
    f.up = tables_.weight(p + "ffn_up_exps.weight", {f.n_experts, f.inter, h_});
    f.gate_up = -1;
  } else {
    f.gate = f.up = -1;
    f.gate_up = tables_.weight(p + "ffn_gate_up_exps.weight", {f.n_experts, product(2, f.inter), h_});
  }
  f.down = tables_.weight(p + "ffn_down_exps.weight", {f.n_experts, h_, f.inter});
  // The shared expert: its width as the file says, else (a file without the key) as its gate matrix has it.
  f.shared_inter = m.count_or("expert_shared_feed_forward_length", 0, 0);
  if (!m.has("expert_shared_feed_forward_length"))
    if (const flyx_tensor_view* t = tables_.tensor(p + "ffn_gate_shexp.weight"); t && t->ndim == 2) {
      require(t->shape[0] > 0 && t->shape[0] <= INT_MAX, p + "ffn_gate_shexp.weight: invalid shape");
      f.shared_inter = int(t->shape[0]);
    }
  if (f.shared_inter) {
    // The backends weigh the shared expert by sigmoid(ffn_gate_inp_shexp . x): an ungated one is another model.
    const std::string sr_name = p + "ffn_gate_inp_shexp.weight";
    require(tables_.has(sr_name), sr_name + ": a shared expert without its gate");
    f.has_shared = 1;
    f.shared_gate =
        tables_.weight(p + "ffn_gate_shexp.weight", {f.shared_inter, h_});
    f.shared_up =
        tables_.weight(p + "ffn_up_shexp.weight", {f.shared_inter, h_});
    f.shared_down =
        tables_.weight(p + "ffn_down_shexp.weight", {h_, f.shared_inter});
    // Official Qwen4 MoE GGUFs (llama.cpp#33626) store ffn_gate_inp_shexp.weight as 2D [1, H] (nn.Linear(H, 1));
    // normalize [1, H] to a zero-copy 1D [H] view so both 1D and 2D files work without backend changes.
    if (const flyx_tensor_view* t = tables_.tensor(sr_name);
        t && t->ndim == 2 && t->shape[0] == 1 && t->shape[1] == h_) {
      flyx_tensor_view v = *t;
      v.ndim = 1;
      v.shape[0] = h_;
      v.shape[1] = 0;
      tables_.add_view(sr_name, v);
    }
    f.shared_router = tables_.weight(sr_name, {h_});
  } else {
    for (const char* name :
         {"ffn_gate_shexp.weight", "ffn_up_shexp.weight",
          "ffn_down_shexp.weight", "ffn_gate_inp_shexp.weight"})
      require(!tables_.has(p + name),
              "shared weights require a shared intermediate dimension");
  }
  return tables_.block(b);
}

int Decoder::ple_block(const std::string& prefix) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_PLE;
  auto& p = b.ple;
  p.hidden = h_;
  p.streams = streams_;
  p.ngram = meta_.count("ple.ngram_size", 2);
  p.heads_per_order = meta_.count("ple.heads_per_ngram");
  const int heads = product(p.ngram - 1, p.heads_per_order);
  p.row_width = meta_.count("embedding_length_per_layer_input");
  const int embed = product(p.row_width, heads);
  p.eos = meta_.count("ple.eos_token_id", 0);
  require(p.eos < vocab_, "PLE EOS outside vocabulary");
  p.taps = meta_.count("ple.conv_kernel", 2);
  p.dilation = p.ngram;
  multipliers_ = integers(meta_, "ple.layer_multipliers", p.ngram);
  offsets_ = integers(meta_, "ple.head_offsets", heads);
  moduli_ = integers(meta_, "ple.head_vocab_sizes", heads);
  const auto* table = tables_.tensor(kPleTable);
  require(table && table->ndim == 2 && table->shape[0] > 0 && table->shape[0] <= INT_MAX, "invalid PLE table");
  for (uint64_t m : multipliers_)
    require((m & 1) && m <= uint64_t(INT64_MAX) / uint64_t(vocab_), "invalid PLE multiplier");
  uint64_t end = 0;
  for (int i = 0; i < heads; ++i) {
    require(offsets_[i] == end && moduli_[i] && moduli_[i] <= uint64_t(table->shape[0]) - end,
            "invalid PLE head range");
    end += moduli_[i];
  }
  p.multipliers = multipliers_.data();
  p.offsets = offsets_.data();
  p.moduli = moduli_.data();
  p.table = tables_.weight(kPleTable, {table->shape[0], p.row_width});
  p.key = tables_.weight(prefix + "ple_key.weight", {wide_, embed});
  p.value = tables_.weight(prefix + "ple_value.weight", {h_, embed});
  p.norm_key = tables_.norm(prefix + "ple_norm_key.weight", wide_, 0, eps_);
  p.norm_query = tables_.norm(prefix + "ple_norm_query.weight", wide_, 0, eps_);
  p.norm_conv = tables_.norm(prefix + "ple_norm_conv.weight", wide_, 0, eps_);
  p.conv_w = tables_.weight(prefix + "ple_conv1d.weight", {wide_, p.taps});
  flyx_state st{};
  st.kind = FLYX_STATE_PLE;
  st.width = p.ngram - 1;
  st.channels = wide_;
  const int history = product(p.taps - 1, p.dilation);
  require(history < INT_MAX, "invalid PLE convolution reach");
  st.conv = history + 1;
  p.state = tables_.state(st);
  return tables_.block(b);
}

void Decoder::build(const ModelFile& file, const ModelOptions& options) {
  const auto& m = meta_;
  h_ = m.count("embedding_length");
  // Hyper-connections (Qwen4's, every released size: 4 streams of a low rank) where the file has more than one
  // stream; else one residual stream, each mixer and FFN normed and added.
  streams_ = m.count_or("hyper_connection.count", 1, 1);
  hc_ = streams_ >= 2;
  if (!hc_) streams_ = 1;
  rank_ = hc_ ? m.count("hyper_connection.low_rank") : 0;
  wide_ = product(h_, streams_);
  const auto* token = tables_.tensor("token_embd.weight");
  require(h_ <= kMaxWidth && token && token->ndim == 2 && token->shape[0] <= kMaxVocab, "invalid embedding dimensions");
  vocab_ = int(token->shape[0]);
  eps_ = m.real_or("attention.layer_norm_rms_epsilon", 1e-6);
  // The GDN output gate's activation (Transformers' output_gate_type, its hidden_act where unset): sigmoid in
  // Qwen3.8-Flash-Next, the only one llama.cpp's qwen4exp graph computes, so a file that does not name it has that.
  const std::string gate = m.has("ssm.output_gate_type") && m.at("ssm.output_gate_type").is_string()
                               ? m.at("ssm.output_gate_type").get<std::string>()
                               : m.has("ssm.output_gate_type") ? "" : "sigmoid";
  require(gate == "sigmoid" || gate == "silu", "ssm.output_gate_type '" + gate + "' (sigmoid or silu)");
  out_gate_act_ = gate == "sigmoid" ? 1 : 0;
  trained_ctx_ = m.count("context_length");
  kv_fp8_by_default_ = false;
  // A sparse MoE's verify cost climbs with the rows a round verifies (each reads its own experts); a dense FFN's not.
  const bool routed = m.count_or("expert_count", 0, 0) > 0;
  verify_scales_with_width_ = routed;

  const int blocks = m.count("block_count");
  const int nextn = m.count_or("nextn_predict_layers", 0, 0);
  require(nextn <= 1 && nextn < blocks, "invalid nextn_predict_layers");
  const int n = blocks - nextn;
  require(n <= kMaxLayers, "too many decoder layers");
  std::vector<bool> is_attn(size_t(n), true);
  if (m.has("attention.recurrent_layers")) {  // one flag per block, the MTP layer's too
    const auto& flags = m.at("attention.recurrent_layers");
    require(flags.is_array() && int(flags.size()) == blocks,
            "attention.recurrent_layers does not match block_count");
    for (int i = 0; i < blocks; ++i) {
      require(flags[size_t(i)].is_boolean(), "attention.recurrent_layers: not a boolean");
      if (i < n) is_attn[size_t(i)] = !flags[size_t(i)].get<bool>();
    }
  } else {
    // Every interval-th layer attends, the others are gated delta nets.  A file without the key has attention alone,
    // and then no gated delta net's keys.
    require(m.has("full_attention_interval") || !m.has("ssm.state_size"),
            "ssm.* keys (gated delta nets) without full_attention_interval");
    const int interval = m.count_or("full_attention_interval", 1);
    for (int i = 0; i < n; ++i) is_attn[size_t(i)] = (i + 1) % interval == 0;
  }
  // QSA's compression ratio of each block (0: dense attention); a file without the key has none.
  const auto ratios = m.has("attention.compress_ratios") ? integers(m, "attention.compress_ratios", blocks)
                                                         : std::vector<uint64_t>(size_t(blocks), 0);
  dense_only_ = m.has("attention.compress_ratios") &&
                std::all_of(ratios.begin(), ratios.begin() + n, [](uint64_t r) { return r == 0; });

  int ple_layer = -1;
  if (m.has("ple.layers") && !m.at("ple.layers").empty()) {
    const auto layers = integers(m, "ple.layers", 1);
    require(layers[0] < uint64_t(n) && !is_attn[size_t(layers[0])], "invalid PLE layer");
    ple_layer = int(layers[0]);
  }
  require(ple_layer < 0 || tables_.has(kPleTable),
          std::string("PLE metadata without its table (") + kPleTable +
              "): give the model's PLE-only GGUF beside it with --shard");
  require(ple_layer >= 0 || !tables_.has(kPleTable), "a PLE table without its metadata (ple.layers)");
  // PLE adds to each hyper-connection stream (the wide residual): a file of one stream has none to add to.
  require(ple_layer < 0 || hc_, "PLE (ple.layers) without hyper-connections (hyper_connection.count of 2 or more)");

  drafters::TargetSpec target{};
  target.arch = file.arch();
  target.hidden = h_;
  target.vocab = vocab_;
  target.layers = n;
  target.gguf = true;
  target.has_post_norm_tap = true;
  target.dspark_taps = true;
  target.hc_taps = hc_;

  auto mtp_blk_prefix = [n](int comp) {
    const std::string blk = "blk." + std::to_string(n) + ".";
    return comp >= 0 ? ModelFile::companion_name(comp, blk) : blk;
  };
  // The MTP layer: between hyper-connections as the target's layers (its head's input their collapse), or a plain
  // pre-norm layer with its own final norm (shared_head_norm, as Qwen3.5's).  The backends run a plain MTP layer's
  // FFN only as a dense MLP, so a plain MoE model's MTP layer is not offered.
  drafters::MtpHooks mtp_hooks{};
  mtp_hooks.embedded = nextn == 1 && (hc_ || !routed);
  mtp_hooks.has_hc = hc_;
  mtp_hooks.streams = streams_;
  mtp_hooks.has_norm = !hc_;
  mtp_hooks.norm_offset = 0.0;
  mtp_hooks.eps = eps_;
  mtp_hooks.tensor_name = [mtp_blk_prefix](const std::string& canonical, int comp) -> std::string {
    const std::string p = mtp_blk_prefix(comp);
    if (canonical == "mtp.fc") return p + "nextn.eh_proj.weight";
    if (canonical == "mtp.norm_emb") return p + "nextn.enorm.weight";
    if (canonical == "mtp.norm_hidden") return p + "nextn.hnorm.weight";
    if (canonical == "mtp.norm") return p + "nextn.shared_head_norm.weight";
    throw std::runtime_error("qwen4exp: unknown MTP tensor: " + canonical);
  };
  mtp_hooks.build_blocks = [this, &file, mtp_blk_prefix](int comp) -> drafters::MtpLayerBlocks {
    const GgufMeta cm = comp >= 0 ? GgufMeta(file.header().at("companions").at(size_t(comp))) : meta_;
    if (comp >= 0) {
      const int cs = cm.count_or("hyper_connection.count", 1, 1);
      require((cs >= 2 ? cs : 1) == streams_, "MTP companion hyper_connection.count does not match target");
    }
    require(hc_ || cm.count_or("expert_count", 0, 0) == 0,
            "an MTP layer without hyper-connections whose FFN is routed experts (the backends run a dense one)");
    const int mtp_rank = hc_ ? cm.count("hyper_connection.low_rank") : 0;
    const double mtp_eps = cm.real_or("attention.layer_norm_rms_epsilon", eps_);
    const std::string p = mtp_blk_prefix(comp);
    drafters::MtpLayerBlocks lb{};
    if (comp >= 0) {
      bool shared = false;
      if (cm.has("nextn_shared_target_tensors")) {
        require(cm.at("nextn_shared_target_tensors").is_boolean(),
                "MTP companion nextn_shared_target_tensors must be a boolean");
        shared = cm.at("nextn_shared_target_tensors").get<bool>();
      }
      if (!shared) {
        const std::string emb_name = ModelFile::companion_name(comp, "token_embd.weight");
        const std::string out_name = ModelFile::companion_name(comp, "output.weight");
        if (tables_.has(emb_name)) {
          flyx_block emb{};
          emb.kind = FLYX_BLOCK_EMBED;
          emb.embed = {h_, vocab_, tables_.weight(emb_name, {vocab_, h_})};
          lb.embed = tables_.block(emb);
        }
        if (tables_.has(out_name)) {
          flyx_block hd{};
          hd.kind = FLYX_BLOCK_HEAD;
          hd.head.hidden = h_;
          hd.head.vocab = vocab_;
          hd.head.norm.w = -1;
          hd.head.w = tables_.weight(out_name, {vocab_, h_});
          lb.head = tables_.block(hd);
        }
      }
    }
    if (hc_) lb.hc_attn = hc_block(FLYX_HC_MIX, p + "hc_attn_", mtp_rank, mtp_eps);
    lb.attn = attn_block(p, /*ratio=*/0, /*draft=*/true, cm, mtp_eps);
    if (hc_) lb.hc_ffn = hc_block(FLYX_HC_MIX, p + "hc_ffn_", mtp_rank, mtp_eps);
    lb.mlp = ffn_block(p, cm, mtp_eps);
    if (hc_) lb.hc_head = hc_block(FLYX_HC_COLLAPSE, p + "nextn.hc_head_", mtp_rank, mtp_eps);
    return lb;
  };

  std::vector<int> unclaimed;
  drafters_reg_.scan(file, target, &mtp_hooks, /*has_dv=*/false, &unclaimed);

  vision::Qwen3VlConfig vision_cfg{};
  for (int i : unclaimed) {
    const nlohmann::json& ch = file.header().at("companions").at(size_t(i));
    const std::string what = "companion file " + std::to_string(i + 1) + ": ";
    if (vision::is_mmproj_header(ch)) {
      if (!options.vision) continue;
      if (vision_cfg.enabled) throw std::runtime_error(what + "the model already has a vision encoder");
      vision::read_qwen3vl_mmproj(ch, i, h_, &vision_cfg, what);
    } else {
      throw std::runtime_error(what + "holds no drafter or vision encoder this model takes");
    }
  }

  std::string err;
  std::vector<Drafter> requested;
  if (!choose_drafters(options, drafters_reg_.sources(), &requested, &err, &passed_over_)) throw std::runtime_error(err);
  drafters_reg_.validate_selected(file, requested, target);
  draft_trees_by_default_ = std::any_of(requested.begin(), requested.end(),
                                        [](Drafter d) { return drafts_trees_by_default(d, true); });
  if (!tables_.set_activations(options.activations, declared_activations(file), options.fp4_inputs, &err))
    throw std::runtime_error(err);

  flyx_block emb{};
  emb.kind = FLYX_BLOCK_EMBED;
  emb.embed = {h_, vocab_, tables_.weight("token_embd.weight", {vocab_, h_})};
  embed_ = tables_.block(emb);

  const int hc_expand = hc_ ? hc_block(FLYX_HC_EXPAND, "", rank_, eps_) : -1;
  std::vector<LayerBlocks> layers(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    const auto p = "blk." + std::to_string(i) + ".";
    LayerBlocks& L = layers[size_t(i)];
    if (i == ple_layer) L.ple = ple_block(p);
    if (hc_) L.hc_attn_mix = hc_block(FLYX_HC_MIX, p + "hc_attn_", rank_, eps_);
    if (is_attn[size_t(i)]) {
      require(ratios[size_t(i)] <= INT_MAX, "invalid QSA ratio");
      L.mixer = attn_block(p, int(ratios[size_t(i)]), /*draft=*/false, meta_, eps_);
    } else {
      require(ratios[size_t(i)] == 0, "QSA ratio on recurrent layer");
      L.mixer = gdn_block(p);
    }
    if (hc_) {
      L.hc_attn_scatter = hc_block(FLYX_HC_SCATTER, "", rank_, eps_);
      L.hc_ffn_mix = hc_block(FLYX_HC_MIX, p + "hc_ffn_", rank_, eps_);
    }
    L.ffn = ffn_block(p, meta_, eps_);
    if (hc_) L.hc_ffn_scatter = hc_block(FLYX_HC_SCATTER, "", rank_, eps_);
  }
  // The head's input: the streams' collapse (its norm the collapse's), or the residual normed by output_norm.
  const int output_hc = hc_ ? hc_block(FLYX_HC_COLLAPSE, "output_hc_", rank_, eps_) : -1;

  flyx_block head{};
  head.kind = FLYX_BLOCK_HEAD;
  head.head.hidden = h_;
  head.head.vocab = vocab_;
  head.head.norm = hc_ ? flyx_norm{-1, 0, 0.0, 0.0} : tables_.norm("output_norm.weight", h_, 0, eps_);
  // Tied embeddings (Qwen4-4B's tie_word_embeddings): a file without output.weight reads the embedding's table.
  head.head.w = tables_.has("output.weight") ? tables_.weight("output.weight", {vocab_, h_})
                                             : tables_.at(embed_).embed.table;
  head_ = tables_.block(head);

  target.embed = embed_;
  target.head = head_;
  for (Drafter kind : requested) {
    DrafterReach reach;
    const int blk = drafters_reg_.attach(kind, file, tables_, target, &mtp_hooks, &reach);
    add_drafter(kind, blk, reach);
  }

  trunk_.clear();
  auto run = [this](int block) {
    if (block >= 0) trunk_.push_back({FLYX_NODE_RUN, block, 0, 0});
  };
  run(embed_);
  run(hc_expand);
  for (int i = 0; i < n; ++i) {
    drafters_reg_.emit_pre_visit_taps(&trunk_, i);
    const LayerBlocks& L = layers[size_t(i)];
    for (int block : {L.ple, L.hc_attn_mix}) run(block);
    // The tapped drafter's taps of layer i - 1 read layer i's block input: the read's mixed rows, before its mixer.
    if (hc_) drafters_reg_.emit_block_input_taps(&trunk_, i);
    for (int block : {L.mixer, L.hc_attn_scatter, L.hc_ffn_mix, L.ffn, L.hc_ffn_scatter}) run(block);
    drafters_reg_.emit_taps(&trunk_, i + 1);
  }
  run(output_hc);
  drafters_reg_.emit_post_norm_taps(&trunk_, n);

  if (vision_cfg.enabled) {
    int32_t ple_img = -1;
    if (m.has("ple.image_token_id")) {
      ple_img = m.count("ple.image_token_id", 0);
      require(ple_img < vocab_, "ple.image_token_id outside vocabulary");
    }
    const int32_t pad_img = find_added_token(file, "<|image_pad|>");
    if (ple_img >= 0 && pad_img >= 0)
      require(ple_img == pad_img, "ple.image_token_id does not match <|image_pad|>");
    if (ple_img >= 0) vision_cfg.image_token_id = ple_img;
    auto built = vision::build_qwen3vl_vision(file, tables_, vision_cfg, vocab_);
    set_vision(std::move(built.adapter), std::move(built.program));
  }

  finish(h_, vocab_);
}

}  // namespace

// QSA attention + MoE experts work.
//
// QSA pairs (FLOPs): only the sparse range actually read (sink + kept
// groups, capped by the causal position p+i+1), never the full causal count.
// VRAM reads are tiled over those read positions only. MoE: the router runs
// first; each expert computes its actual rows_per_expert[e] (from routing
// data, else uniform). Cold experts on CPU run as parallel CPU items holding
// CPU compute ONLY (activations down, results up, and the merge are separate
// dependent stages); cold experts on GPU-mapped memory add a host read plus
// GPU compute. A combined layer emits attention through attn_merge FIRST,
// with moe_router depending on attention completion.
interfaces::LayerWork qwen4exp_layer_work(const interfaces::LayerWorkInput& in, const Qwen4ExpLayerDims& dims) {
  using interfaces::WorkStage;
  interfaces::LayerWork out;
  out.layer_index = in.layer_index;
  const int r = in.shape.rows;
  const int p = in.shape.context_pos;
  if (r <= 0 || p < 0 || dims.hidden <= 0 || dims.n_heads <= 0 || dims.n_kv <= 0 || dims.head_dim <= 0 ||
      dims.n_heads % dims.n_kv != 0) {
    return out;
  }
  auto elem_bytes = [](flyx_dtype dtype) -> double {
    // Block-quantized dtypes bill their logical per-element bytes from the
    // block geometry (include/flyx/backend_abi.h), matching SpeedTable::
    // dtype_bytes; dense dtypes use their element width.
    const int32_t values = flyx_block_values(int32_t(dtype));
    const int32_t bytes = flyx_block_bytes(int32_t(dtype));
    if (values > 0 && bytes > 0) return double(bytes) / double(values);
    switch (dtype) {
      case FLYX_DT_BF16:
      case FLYX_DT_F16:
        return 2.0;
      case FLYX_DT_F32:
      case FLYX_DT_I32:
      case FLYX_DT_U32:
        return 4.0;
      case FLYX_DT_F64:
      case FLYX_DT_I64:
        return 8.0;
      case FLYX_DT_U8:
      case FLYX_DT_F8E4M3:
        return 1.0;
      case FLYX_DT_NVFP4:
      case FLYX_DT_GGML_MXFP4:
        return 0.5625;  // 4.5 bits: value bits plus amortized scales
      default:
        break;
    }
    return 2.0;
  };
  const double wb = elem_bytes(in.shape.weight_dtype);
  const double cb = elem_bytes(in.shape.compute_dtype);
  const double kb = elem_bytes(in.shape.kv_dtype);
  const int H = dims.hidden, nh = dims.n_heads, nkv = dims.n_kv, hd = dims.head_dim;
  const int cb_seg = std::max(0, in.placement.cpu_kv_begin);
  const int ce_seg = std::max(cb_seg, in.placement.cpu_kv_end);
  const bool qsa = dims.qsa_sink > 0 || dims.qsa_keep > 0;
  const int sparse_cap = dims.qsa_sink + dims.qsa_keep * std::max(0, dims.qsa_group);

  // Per-row pairs actually read (QSA: sparse cap; dense: causal), split by
  // the CPU segment so the shares are disjoint and sum to the total.
  double total_pairs = 0, gpu_pairs = 0, cpu_pairs = 0;
  int read_lo = p + r, read_hi = p;
  for (int i = 0; i < r; ++i) {
    const int pos = p + i;
    int span = pos + 1;
    if (dims.sliding_window > 0) span = std::min(span, dims.sliding_window);
    if (qsa && sparse_cap > 0) span = std::min(span, sparse_cap);
    total_pairs += double(span);
    const int win_lo = dims.sliding_window > 0 ? std::max(0, pos + 1 - dims.sliding_window) : 0;
    const int lo = qsa && sparse_cap > 0 ? std::max(win_lo, pos + 1 - span) : win_lo;
    const int hi = pos + 1;
    read_lo = std::min(read_lo, lo);
    read_hi = std::max(read_hi, hi);
    const int cpu_n = std::max(0, std::min(hi, ce_seg) - std::max(lo, cb_seg));
    cpu_pairs += double(cpu_n);
    gpu_pairs += double(span - cpu_n);
  }
  if (r == 0) {
    read_lo = p;
    read_hi = p;
  }
  out.gpu_attention_pairs = gpu_pairs;
  out.cpu_attention_pairs = cpu_pairs;
  const double kv_row = in.placement.kv_bytes_per_pos > 0
                            ? in.placement.kv_bytes_per_pos
                            : 2.0 * double(nkv) * double(hd) * kb;
  const int distinct = std::max(0, read_hi - read_lo);
  const int cpu_pos = std::max(0, std::min(read_hi, ce_seg) - std::max(read_lo, cb_seg));
  const int gpu_pos = distinct - cpu_pos;
  const int q_tile = in.shape.attention_q_tile_rows > 0 ? in.shape.attention_q_tile_rows : r;
  const double tiles = double((r + q_tile - 1) / q_tile);
  const double tiled_gpu_kv = tiles * double(gpu_pos) * kv_row;

  const double qkv_params = double(H) * double(hd) * double(nh + 2 * nkv);
  const double o_params = double(H) * double(nh) * double(hd);
  const double attn_w_bytes = (qkv_params + o_params) * wb;

  auto add_stage = [&](const char* id, WorkStage::Device dev, double bytes, double flops, flyx_dtype prec) -> int {
    WorkStage s;
    s.stage_id = id;
    s.device = dev;
    s.precision = prec;
    s.bytes = bytes;
    s.flops = flops;
    const int idx = int(out.stages.size());
    out.stages.push_back(std::move(s));
    return idx;
  };

  // MoE sizing first (router weight + expert weights for the upload hop).
  const int E = dims.n_experts;
  const int topk = dims.top_k;
  const bool moe = E > 0 && topk > 0;
  const int EI = dims.expert_inter > 0 ? dims.expert_inter : dims.inter;
  std::vector<double> rows_e;
  if (moe) {
    rows_e.assign(size_t(E), 0.0);
    bool have_routing = false;
    if (in.expert_rows && in.layer_index >= 0 &&
        size_t(in.layer_index) < in.expert_rows->rows_per_expert.size()) {
      const auto& got = in.expert_rows->rows_per_expert[size_t(in.layer_index)];
      if (got.size() == size_t(E)) {
        rows_e.assign(got.begin(), got.end());
        have_routing = true;
      }
    }
    if (!have_routing) {
      const double per = double(r) * double(topk) / double(E);
      std::fill(rows_e.begin(), rows_e.end(), per);
    }
  }
  out.rows_per_expert = rows_e;
  const double router_params = moe ? double(H) * double(E) : 0;
  const double expert_w_one = moe && EI > 0 ? 3.0 * double(H) * double(EI) * wb : 0;
  const double moe_w_bytes = moe ? (router_params * wb + expert_w_one * double(E)) : 0;
  const double layer_w_bytes = attn_w_bytes + (moe ? moe_w_bytes : 3.0 * double(H) * double(dims.inter) * wb);
  const double kv_new_bytes = double(r) * kv_row;
  out.kv_writeback_bytes = kv_new_bytes;

  int upload_idx = -1;
  if (in.placement.stream_weights) {
    if (in.placement.weight_on_disk) {
      const double disk_bytes = in.placement.disk_read_bytes > 0 ? in.placement.disk_read_bytes : layer_w_bytes;
      const int disk = add_stage("weight_disk", WorkStage::Device::disk, disk_bytes, 0, in.shape.weight_dtype);
      const double staging_bytes =
          in.placement.host_staging_bytes > 0 ? in.placement.host_staging_bytes : layer_w_bytes;
      const int staging =
          add_stage("weight_host_stage", WorkStage::Device::host_ram_stage, staging_bytes, 0, in.shape.weight_dtype);
      out.stages[size_t(staging)].depends_on.push_back(disk);
      const double up_bytes = in.placement.weight_upload_bytes > 0 ? in.placement.weight_upload_bytes : layer_w_bytes;
      upload_idx = add_stage("weight_upload", WorkStage::Device::pcie_h2d, up_bytes, 0, in.shape.weight_dtype);
      out.stages[size_t(upload_idx)].pinned_host = !in.placement.weight_pageable_host;
      out.stages[size_t(upload_idx)].needs_copy_start = up_bytes > 0;
      out.stages[size_t(upload_idx)].waits_for_weight_buffer = true;
      out.stages[size_t(upload_idx)].depends_on.push_back(staging);
    } else {
      const double up_bytes = in.placement.weight_upload_bytes > 0 ? in.placement.weight_upload_bytes : layer_w_bytes;
      upload_idx = add_stage("weight_upload", WorkStage::Device::pcie_h2d, up_bytes, 0, in.shape.weight_dtype);
      out.stages[size_t(upload_idx)].pinned_host = !in.placement.weight_pageable_host;
      out.stages[size_t(upload_idx)].needs_copy_start = up_bytes > 0;
      out.stages[size_t(upload_idx)].waits_for_weight_buffer = true;
    }
  }

  int front = add_stage("attn_qkv", WorkStage::Device::gpu, qkv_params * wb + 2.0 * double(r) * double(H) * cb,
                        2.0 * double(r) * qkv_params, in.shape.compute_dtype);
  out.stages[size_t(front)].waits_for_prev_layer_gpu = true;
  if (upload_idx >= 0) out.stages[size_t(front)].depends_on.push_back(upload_idx);

  int d2h = -1;
  if (cpu_pairs > 0) {
    d2h = add_stage("attn_d2h", WorkStage::Device::pcie_d2h, double(r) * double(H) * cb, 0,
                    in.shape.compute_dtype);
    out.stages[size_t(d2h)].needs_copy_start = true;
    out.stages[size_t(d2h)].depends_on.push_back(front);
  }
  int cpu = -1;
  if (cpu_pairs > 0) {
    cpu = add_stage("attn_cpu", WorkStage::Device::cpu, double(cpu_pos) * kv_row,
                    4.0 * cpu_pairs * double(nh) * double(hd), in.shape.compute_dtype);
    out.stages[size_t(cpu)].needs_sync = true;
    if (d2h >= 0) out.stages[size_t(cpu)].depends_on.push_back(d2h);
  }
  int gpu = -1;
  if (gpu_pairs > 0 || cpu_pairs == 0) {
    gpu = add_stage("attn_gpu", WorkStage::Device::gpu, tiled_gpu_kv + 2.0 * double(r) * double(H) * cb,
                    4.0 * gpu_pairs * double(nh) * double(hd), in.shape.compute_dtype);
    out.stages[size_t(gpu)].depends_on.push_back(front);
  }
  int h2d = -1, merge = -1;
  if (cpu_pairs > 0) {
    h2d = add_stage("attn_h2d", WorkStage::Device::pcie_h2d, double(r) * double(H) * cb, 0,
                    in.shape.compute_dtype);
    out.stages[size_t(h2d)].needs_copy_start = true;
    if (cpu >= 0) out.stages[size_t(h2d)].depends_on.push_back(cpu);
    merge = add_stage("attn_merge", WorkStage::Device::gpu, 2.0 * double(r) * double(H) * cb,
                      8.0 * double(r) * double(nh), in.shape.compute_dtype);
    out.stages[size_t(merge)].needs_sync = true;
    if (h2d >= 0) out.stages[size_t(merge)].depends_on.push_back(h2d);
    if (gpu >= 0) out.stages[size_t(merge)].depends_on.push_back(gpu);
  }
  // Output projection after the merge (or directly after the GPU segment):
  // the GPU follow-up that the attention merge feeds.
  int attn_o = add_stage("attn_o", WorkStage::Device::gpu, o_params * wb + 2.0 * double(r) * double(H) * cb,
                         2.0 * double(r) * o_params, in.shape.compute_dtype);
  if (merge >= 0) {
    out.stages[size_t(attn_o)].depends_on.push_back(merge);
  } else if (gpu >= 0) {
    out.stages[size_t(attn_o)].depends_on.push_back(gpu);
  } else {
    out.stages[size_t(attn_o)].depends_on.push_back(front);
  }
  const int attn_done = attn_o;

  int wback = add_stage("kv_writeback", WorkStage::Device::gpu, kv_new_bytes, 0, in.shape.kv_dtype);
  if (in.placement.write_kv_to_host) {
    out.stages[size_t(wback)].device = WorkStage::Device::pcie_d2h;
    out.stages[size_t(wback)].needs_copy_start = kv_new_bytes > 0;
  }
  out.stages[size_t(wback)].depends_on.push_back(attn_done);

  if (!moe) {
    const double ffn_w = 3.0 * double(H) * double(dims.inter) * wb;
    int ffn = add_stage("ffn", WorkStage::Device::gpu,
                        ffn_w + 2.0 * double(r) * double(H) * cb + double(r) * double(dims.inter) * cb,
                        6.0 * double(r) * double(H) * double(dims.inter), in.shape.compute_dtype);
    out.stages[size_t(ffn)].depends_on.push_back(attn_done);
    if (in.placement.stream_weights) out.stages[size_t(ffn)].releases_weight_buffer = true;
    return out;
  }

  // MoE: router first (depends on attention completion), then experts.
  int router = add_stage("moe_router", WorkStage::Device::gpu, router_params * wb + 2.0 * double(r) * double(H) * cb,
                         2.0 * double(r) * router_params, in.shape.compute_dtype);
  out.stages[size_t(router)].depends_on.push_back(attn_done);

  std::vector<char> is_hot(size_t(E), 0);
  for (int g : in.placement.gpu_experts) {
    if (g >= 0 && g < E) is_hot[size_t(g)] = 1;
  }
  for (int c : in.placement.cold_expert_indices) {
    if (c >= 0 && c < E) is_hot[size_t(c)] = 0;
  }
  const bool has_gpu_list = !in.placement.gpu_experts.empty() || !in.placement.cold_expert_indices.empty();
  auto expert_hot = [&](int e) {
    if (has_gpu_list) return bool(is_hot[size_t(e)]);
    if (in.placement.cold_path == interfaces::ColdPath::gpu_reads_ram) return true;
    if (in.placement.cold_path == interfaces::ColdPath::gpu_and_cpu) return (e % 2 == 0);
    return false;
  };
  double cold_rows = 0;
  for (int e = 0; e < E; ++e) {
    if (!expert_hot(e)) cold_rows += rows_e[size_t(e)];
  }
  const bool cold_on_cpu = cold_rows > 0 && in.placement.cold_path != interfaces::ColdPath::gpu_reads_ram;

  int moe_d2h = -1, moe_cpu = -1, moe_h2d = -1, moe_merge = -1, moe_gpu = -1, moe_cold_h2d = -1;
  if (cold_on_cpu) {
    moe_d2h = add_stage("moe_d2h", WorkStage::Device::pcie_d2h, cold_rows * double(H) * cb, 0,
                        in.shape.compute_dtype);
    out.stages[size_t(moe_d2h)].needs_copy_start = cold_rows > 0;
    out.stages[size_t(moe_d2h)].depends_on.push_back(router);
    moe_cpu = add_stage("moe_cpu", WorkStage::Device::cpu, 0, 0, in.shape.compute_dtype);
    out.stages[size_t(moe_cpu)].needs_sync = true;
    out.stages[size_t(moe_cpu)].depends_on.push_back(moe_d2h);
    // One CPU item per cold expert: CPU compute ONLY (transfers and the
    // merge are the stages around it, never added here).
    for (int e = 0; e < E; ++e) {
      if (expert_hot(e) || rows_e[size_t(e)] <= 0) continue;
      WorkStage::CpuWorkItem item;
      item.bytes = EI > 0 ? 3.0 * double(H) * double(EI) * wb : 0;
      item.flops = EI > 0 ? 6.0 * rows_e[size_t(e)] * double(H) * double(EI) : 0;
      item.precision = in.shape.compute_dtype;
      out.stages[size_t(moe_cpu)].cpu_items.push_back(item);
      out.stages[size_t(moe_cpu)].bytes += item.bytes;
      out.stages[size_t(moe_cpu)].flops += item.flops;
    }
    moe_h2d = add_stage("moe_h2d", WorkStage::Device::pcie_h2d, cold_rows * double(H) * cb, 0,
                        in.shape.compute_dtype);
    out.stages[size_t(moe_h2d)].needs_copy_start = cold_rows > 0;
    out.stages[size_t(moe_h2d)].depends_on.push_back(moe_cpu);
  }
  // Hot experts on the GPU. Mapped cold experts (gpu_reads_ram): only active
  // experts (rows_e > 0) are read at all; their weights transfer over PCIe
  // H2D in moe_cold_h2d, and their FLOPs join moe_gpu without double-counting
  // the cold weight bytes as VRAM reads.
  {
    double hot_bytes = 0;
    double hot_flops = 0;
    for (int e = 0; e < E; ++e) {
      if (!expert_hot(e) || rows_e[size_t(e)] <= 0) continue;
      hot_bytes += expert_w_one;
      hot_flops += EI > 0 ? 6.0 * rows_e[size_t(e)] * double(H) * double(EI) : 0;
    }
    if (in.placement.cold_path == interfaces::ColdPath::gpu_reads_ram && has_gpu_list) {
      double cold_active_bytes = 0;
      double cold_active_flops = 0;
      for (int e = 0; e < E; ++e) {
        if (is_hot[size_t(e)] || rows_e[size_t(e)] <= 0) continue;
        cold_active_bytes += EI > 0 ? 3.0 * double(H) * double(EI) * wb : 0;
        cold_active_flops += EI > 0 ? 6.0 * rows_e[size_t(e)] * double(H) * double(EI) : 0;
      }
      if (cold_active_bytes > 0) {
        moe_cold_h2d = add_stage("moe_cold_h2d", WorkStage::Device::pcie_h2d, cold_active_bytes, 0,
                                 in.shape.weight_dtype);
        out.stages[size_t(moe_cold_h2d)].pinned_host = true;
        out.stages[size_t(moe_cold_h2d)].needs_copy_start = true;
        out.stages[size_t(moe_cold_h2d)].depends_on.push_back(router);
        moe_gpu = add_stage("moe_gpu", WorkStage::Device::gpu,
                            hot_bytes + 2.0 * double(r) * double(H) * cb, hot_flops + cold_active_flops,
                            in.shape.compute_dtype);
        out.stages[size_t(moe_gpu)].depends_on.push_back(router);
        out.stages[size_t(moe_gpu)].depends_on.push_back(moe_cold_h2d);
      } else {
        moe_gpu = add_stage("moe_gpu", WorkStage::Device::gpu,
                            hot_bytes + 2.0 * double(r) * double(H) * cb, hot_flops, in.shape.compute_dtype);
        out.stages[size_t(moe_gpu)].depends_on.push_back(router);
      }
    } else {
      moe_gpu = add_stage("moe_gpu", WorkStage::Device::gpu,
                          hot_bytes + 2.0 * double(r) * double(H) * cb, hot_flops, in.shape.compute_dtype);
      out.stages[size_t(moe_gpu)].depends_on.push_back(router);
    }
  }
  if (cold_on_cpu) {
    moe_merge = add_stage("moe_merge", WorkStage::Device::gpu, 2.0 * cold_rows * double(H) * cb,
                          2.0 * cold_rows * double(H), in.shape.compute_dtype);
    out.stages[size_t(moe_merge)].needs_sync = true;
    if (moe_h2d >= 0) out.stages[size_t(moe_merge)].depends_on.push_back(moe_h2d);
    if (moe_gpu >= 0) out.stages[size_t(moe_merge)].depends_on.push_back(moe_gpu);
  }
  const int moe_done = moe_merge >= 0 ? moe_merge : moe_gpu;
  if (in.placement.stream_weights && moe_done >= 0) out.stages[size_t(moe_done)].releases_weight_buffer = true;
  return out;
}

std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& options, std::string*) {
  auto model = std::make_unique<Decoder>(file);
  model->build(file, options);
  return model;
}

std::span<const uint16_t> default_expert_scores(uint64_t router, size_t experts) {
  const auto scores = table_scores(flash_next::kDefaultRows, router, experts);
  return scores.empty() ? table_scores(qwen4_35b::kDefaultRows, router, experts) : scores;
}

}  // namespace flyx::models::qwen4exp
