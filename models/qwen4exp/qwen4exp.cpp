// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/qwen4exp/qwen4exp.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "models/common/decoder_tree_model.h"
#include "models/common/expert_prior.h"
#include "models/common/gdn_block.h"
#include "models/drafters/registry.h"
#include "models/gguf.h"
#include "models/vision/qwen3vl.h"

namespace flyx::models::qwen4exp {
namespace {

// Bundled routing count priors (bench/expert_profiles/generate.py), one table a checkpoint family: a row is one layer's
// router fingerprint and its experts' decode route counts on flyx's own corpus (Qwen4-35B-A3B's per corpus prompt, so
// that the machine's own routes outweigh it from the first request).
namespace flash_next {  // Qwen3.8-Flash-Next: 48 layers x 512 experts
#include "models/qwen4exp/default_expert_scores.inc"
}  // namespace flash_next

namespace qwen4_35b {  // Qwen4-35B-A3B: 40 layers and the file's MTP layer x 256 experts
#include "models/qwen4exp/default_expert_scores_35b_a3b.inc"
}  // namespace qwen4_35b

const uint16_t* lookup_expert_prior(const flyx_tensor_view* router, const flyx_tensor_view* bias, size_t experts) {
  const auto scores = default_expert_scores(common::fingerprint_expert_router(router, bias), experts);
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

class Decoder final : public common::DecoderTreeModel {
 public:
  explicit Decoder(const ModelFile& file) : DecoderTreeModel(file), meta_(file) { tap_objects_ = true; }
  const char* load_note() const override {
    if (dense_only_)
      return "qwen4exp GGUF attention.compress_ratios are all zero. Using full dense attention (sparse QSA disabled).";
    return nullptr;
  }
  void build(const ModelFile& file, const ModelOptions& options);

 private:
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
  bool hc_ = false;  // hyper-connections: streams_ residual streams; else one, a plain pre-norm residual
  bool dense_only_ = false;
  int out_gate_act_ = 1;  // flyx_gdn_block::out_gate_act
  double eps_ = 0;
  std::vector<uint64_t> multipliers_, offsets_, moduli_;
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
  return hc_ ? kNoNorm : tables_.norm(name, h_, 0, eps);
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
  return common::gdn_block(
      tables_, b, [&](const std::string& suffix) { return p + gguf_gdn_layer_name(suffix); }, eps_);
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
  // A QSA layer's indexer.  A dense layer's, as a QSA model's file holds one too, is left in the file: nothing runs it.
  if (!draft && ratio > 0) {
    a.index_heads = m.count("attention.indexer.head_count");
    a.index_kv_heads = 1;
    a.index_dim = m.count("attention.indexer.key_length");
    a.token_budget = m.count("attention.indexer.top_k");
    require(a.index_dim >= a.rot_dim && ratio >= 2 && a.token_budget % ratio == 0, "invalid indexer dimensions");
    a.index_q = tables_.weight(p + "indexer.q_proj.weight", {product(a.index_heads, a.index_dim), h_});
    a.index_k = tables_.weight(p + "indexer.k_proj.weight", {a.index_dim, h_});
    a.index_q_norm = tables_.norm(p + "indexer.q_norm.weight", a.index_dim, 0, eps);
    a.index_k_norm = tables_.norm(p + "indexer.k_norm.weight", a.index_dim, 0, eps);
    a.has_indexer = 1;
    a.group_size = ratio;
    st.kind = FLYX_STATE_INDEXER;
    st.n_kv = 1;
    st.head_dim = a.index_dim;
    a.index_state = tables_.state(st);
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
  f.norm = hc_ ? kNoNorm : tables_.norm(ffn_norm_name(p), h_, 0, eps);
  // gate and up as one matrix of their rows, as llama.cpp's converters write some families' (ffn_gate_up)
  tables_.split_merged(p, "ffn_gate_up.weight", "ffn_gate.weight", f.inter, "ffn_up.weight", f.inter);
  f.gate = tables_.weight(p + "ffn_gate.weight", {f.inter, h_});
  f.up = tables_.weight(p + "ffn_up.weight", {f.inter, h_});
  f.down = tables_.weight(p + "ffn_down.weight", {h_, f.inter});
  return tables_.block(b);
}

int Decoder::moe_block(const std::string& p, const GgufMeta& m, double eps) {
  flyx_block b = Tables::moe_block(h_, m.count("expert_feed_forward_length"), m.count("expert_count"),
                                   m.count("expert_used_count"));
  auto& f = b.moe;
  f.body_only = hc_ ? 1 : 0;
  if (!hc_) f.norm = tables_.norm(ffn_norm_name(p), h_, 0, eps);
  require(f.top_k <= f.n_experts, "invalid routed expert count");
  // Routing as Transformers' Qwen4Exp: a softmax over every expert, the top_k kept and their weights normalized
  // (norm_topk_prob).  llama.cpp's keys where a file has them: expert_weights_norm (norm_topk_prob), the gate's
  // function (1 softmax, 2 sigmoid) and a scale on the kept weights (0: none).
  if (m.has("expert_weights_norm")) {
    require(m.at("expert_weights_norm").is_boolean(), "expert_weights_norm: not a boolean");
    f.norm_weights = m.at("expert_weights_norm").get<bool>() ? 1 : 0;
  }
  const int gating = m.count_or("expert_gating_func", 1);
  require(gating == 1 || gating == 2, "expert_gating_func " + std::to_string(gating) + " (1 softmax or 2 sigmoid)");
  f.gating = gating == 2 ? 1 : 0;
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
  } else {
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
  default_kv_format_ = kv_storage::KvFormat::fp8;  // measured on Qwen4-35B-A3B-NVFP4 at 16K (docs/design/numerics.md)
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

  drafters::TargetSpec target{.arch = file.arch(),
                              .hidden = h_,
                              .vocab = vocab_,
                              .layers = n,
                              .gguf = true,
                              .dspark_taps = true,
                              .hc_taps = hc_};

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
  mtp_hooks.tensor_name = [n](const std::string& canonical, int comp) -> std::string {
    const char* name = gguf_mtp_name(canonical);
    if (!name) throw std::runtime_error("qwen4exp: unknown MTP tensor: " + canonical);
    return gguf_mtp_block(n, comp) + name;
  };
  mtp_hooks.build_blocks = [this, &file, n](int comp) -> drafters::MtpLayerBlocks {
    const GgufMeta cm = comp >= 0 ? GgufMeta(file.header().at("companions").at(size_t(comp))) : meta_;
    if (comp >= 0) {
      const int cs = cm.count_or("hyper_connection.count", 1, 1);
      require((cs >= 2 ? cs : 1) == streams_, "MTP companion hyper_connection.count does not match target");
    }
    require(hc_ || cm.count_or("expert_count", 0, 0) == 0,
            "an MTP layer without hyper-connections whose FFN is routed experts (the backends run a dense one)");
    const int mtp_rank = hc_ ? cm.count("hyper_connection.low_rank") : 0;
    const double mtp_eps = cm.real_or("attention.layer_norm_rms_epsilon", eps_);
    const std::string p = gguf_mtp_block(n, comp);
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
  drafters_reg_.scan(file, target, &mtp_hooks, &unclaimed);

  vision::Qwen3VlConfig vision_cfg{};
  if (const int i = vision::find_projector(file, unclaimed); i >= 0 && options.vision)
    vision::read_qwen3vl_mmproj(file.header().at("companions").at(size_t(i)), i, h_, &vision_cfg,
                                "companion file " + std::to_string(i + 1) + ": ");

  std::string err;
  std::vector<Drafter> requested;
  if (!choose(file, options, target, &requested, &err)) throw std::runtime_error(err);

  embed_ = tables_.embed_block(h_, vocab_, gguf_top_name);

  common::DecoderTreeSpec tree{.name = "Qwen4", .layers = std::vector<std::vector<int>>(size_t(n))};
  if (hc_) tree.stem = {hc_block(FLYX_HC_EXPAND, "", rank_, eps_)};
  for (int i = 0; i < n; ++i) {
    const auto p = "blk." + std::to_string(i) + ".";
    std::vector<int>& layer = tree.layers[size_t(i)];
    // A mixer or an FFN, between the hyper-connections' read of the streams and their write.
    const auto sublayer = [&](const char* mix, const auto& body) {
      if (hc_) layer.push_back(hc_block(FLYX_HC_MIX, p + mix, rank_, eps_));
      layer.push_back(body());
      if (hc_) layer.push_back(hc_block(FLYX_HC_SCATTER, "", rank_, eps_));
    };
    if (i == ple_layer) layer.push_back(ple_block(p));
    require(ratios[size_t(i)] <= INT_MAX, "invalid QSA ratio");
    require(is_attn[size_t(i)] || ratios[size_t(i)] == 0, "QSA ratio on recurrent layer");
    sublayer("hc_attn_", [&] {
      return is_attn[size_t(i)] ? attn_block(p, int(ratios[size_t(i)]), /*draft=*/false, meta_, eps_) : gdn_block(p);
    });
    sublayer("hc_ffn_", [&] { return ffn_block(p, meta_, eps_); });
  }
  // The head's input: the streams' collapse (its norm the collapse's), or the residual normed by output_norm.
  if (hc_) tree.head_extras = {hc_block(FLYX_HC_COLLAPSE, "output_hc_", rank_, eps_)};

  flyx_block head{};
  head.kind = FLYX_BLOCK_HEAD;
  head.head.hidden = h_;
  head.head.vocab = vocab_;
  head.head.norm = hc_ ? kNoNorm : tables_.norm("output_norm.weight", h_, 0, eps_);
  // Tied embeddings (Qwen4-4B's tie_word_embeddings): a file without output.weight reads the embedding's table.
  head.head.w = tables_.has("output.weight") ? tables_.weight("output.weight", {vocab_, h_})
                                             : tables_.at(embed_).embed.table;
  head_ = tables_.block(head);

  attach(requested, file, target, &mtp_hooks);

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

  init_decoder_tree(std::move(tree));
}

}  // namespace

std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& options, std::string*) {
  auto model = std::make_unique<Decoder>(file);
  model->build(file, options);
  return model;
}

std::span<const uint16_t> default_expert_scores(uint64_t router, size_t experts) {
  static common::PackedPriorCache flash_cache, qwen4_35b_cache;
  const auto scores = common::lookup_default_scores(flash_next::kDefaultRows, 512, &flash_cache, router, experts);
  return scores.empty() ? common::lookup_default_scores(qwen4_35b::kDefaultRows, 256, &qwen4_35b_cache, router, experts)
                        : scores;
}

}  // namespace flyx::models::qwen4exp
