// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/qwen4exp/qwen4exp.h"

#include <algorithm>
#include <climits>
#include <limits>
#include <set>
#include <vector>

#include "models/drafters/registry.h"
#include "models/gguf.h"
#include "models/vision/qwen3vl.h"

namespace flyx::models::qwen4exp {
namespace {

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
    int moe = -1;
    int hc_ffn_scatter = -1;
  };
  int hc_block(int phase, const std::string& prefix, int rank, double eps);
  int gdn_block(const std::string& prefix);
  void split_merged(const std::string& prefix, const char* merged, const char* first, int64_t first_rows,
                    const char* second, int64_t second_rows);
  int attn_block(const std::string& prefix, int ratio, bool draft, const GgufMeta& m, double eps);
  int moe_block(const std::string& prefix, const GgufMeta& m);
  int ple_block(const std::string& prefix);
  GgufMeta meta_;
  int h_ = 0, streams_ = 0, rank_ = 0, wide_ = 0, vocab_ = 0;
  int embed_ = -1, head_ = -1;
  bool dense_only_ = false;
  int out_gate_act_ = 1;  // flyx_gdn_block::out_gate_act
  double eps_ = 0;
  std::vector<uint64_t> multipliers_, offsets_, moduli_;
  std::set<std::string> split_;  // merged matrices whose parts are views already
  std::vector<flyx_node> trunk_;
  drafters::DrafterRegistry drafters_reg_;
};

// llama.cpp's converter writes two matrices that read the same input as one, their rows one after the other
// (ggml-org/llama.cpp#31028, #32102: [a | b] along the output rows), from an unquantized checkpoint: a GDN layer's
// attn_qkv and attn_gate as attn_qkv_gate, ssm_beta and ssm_alpha as ssm_beta_alpha, and every layer's hyper-connection
// down and inject as hc_{attn,ffn}_down_inject.  Its loader takes either.  Here each part is a view of its rows of the
// merged matrix under the part's own name (rows are whole blocks in every GGUF type: a row range is a byte range), so
// the blocks read the weights they read from a file with them apart; no tensor is rewritten.
void Decoder::split_merged(const std::string& prefix, const char* merged, const char* first, int64_t first_rows,
                           const char* second, int64_t second_rows) {
  const flyx_tensor_view* m = tables_.tensor(prefix + merged);
  if (!m || !split_.insert(prefix + merged).second) return;
  require(!tables_.has(prefix + first) && !tables_.has(prefix + second),
          prefix + merged + ": the file also holds its parts apart");
  // A scale beside it (F8_E4M3, NVFP4: NAME.scale) would be its parts' to apply, which their views do not find.
  const std::string stem = std::string(merged).substr(0, std::string(merged).size() - std::string(".weight").size());
  require(!tables_.has(prefix + stem + ".scale"), prefix + merged + ": a merged matrix with a scale is not read");
  require(m->ndim == 2 && m->shape[0] == first_rows + second_rows && m->nbytes % uint64_t(m->shape[0]) == 0,
          prefix + merged + ": not " + std::to_string(first_rows) + " + " + std::to_string(second_rows) + " rows");
  const uint64_t row_bytes = m->nbytes / uint64_t(m->shape[0]);
  int64_t at = 0;
  for (const auto& [name, rows] : {std::pair{first, first_rows}, std::pair{second, second_rows}}) {
    flyx_tensor_view part = *m;
    part.shape[0] = rows;
    part.data = static_cast<const uint8_t*>(m->data) + uint64_t(at) * row_bytes;
    part.nbytes = uint64_t(rows) * row_bytes;
    part.file_offset = m->file_offset + uint64_t(at) * row_bytes;
    tables_.add_view(prefix + name, part);
    at += rows;
  }
}

int Decoder::hc_block(int phase, const std::string& prefix, int rank, double eps) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_HC;
  auto& c = b.hc;
  c.phase = phase;
  c.hidden = h_;
  c.streams = streams_;
  c.rank = rank;
  c.norm.w = c.down = c.up = c.inject = -1;
  if (phase == FLYX_HC_MIX) split_merged(prefix, "down_inject.weight", "down.weight", rank, "inject.weight", streams_);
  if (phase == FLYX_HC_MIX || phase == FLYX_HC_COLLAPSE) {
    c.norm = tables_.norm(prefix + "norm.weight", wide_, 0, eps);
    c.down = tables_.weight(prefix + "down.weight", {rank, wide_});
    c.up = tables_.weight(prefix + "up.weight", {wide_, rank});
    c.inject = phase == FLYX_HC_MIX ? tables_.weight(prefix + "inject.weight", {streams_, wide_}) : -1;
  }
  return tables_.block(b);
}

int Decoder::gdn_block(const std::string& p) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_GDN;
  auto& g = b.gdn;
  g.body_only = 1;
  g.out_gate_act = out_gate_act_;
  g.norm.w = -1;
  g.hidden = h_;
  g.nk = meta_.count("ssm.group_count");
  g.nv = meta_.count("ssm.time_step_rank");
  g.dk = g.dv = meta_.count("ssm.state_size");
  g.conv = meta_.count("ssm.conv_kernel");
  const int v = product(g.nv, g.dv), q = product(2, product(g.nk, g.dk));
  require(g.nv % g.nk == 0 && q <= INT_MAX - v && v == meta_.count("ssm.inner_size"), "inconsistent GDN dimensions");
  const int channels = q + v;
  split_merged(p, "attn_qkv_gate.weight", "attn_qkv.weight", channels, "attn_gate.weight", v);
  split_merged(p, "ssm_beta_alpha.weight", "ssm_beta.weight", g.nv, "ssm_alpha.weight", g.nv);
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
  a.body_only = 1;
  a.norm.w = -1;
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
  // Rotary scaling (llama.cpp's converter writes rope.scaling.type and .factor where the checkpoint's
  // rope_parameters name a rope_type other than "default"): the rotary here is the plain one, which scaled
  // positions would read as other positions.
  require(m.text_or("rope.scaling.type", "none") == "none" && m.real_or("rope.scaling.factor", 1) == 1,
          "rotary scaling (rope.scaling.type '" + m.text_or("rope.scaling.type", "none") + "') is not supported");
  a.theta = m.real_or("rope.freq_base", 10000000);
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
  if (!draft) {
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

int Decoder::moe_block(const std::string& p, const GgufMeta& m) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_MOE;
  auto& f = b.moe;
  f.hidden = h_;
  f.body_only = f.norm_weights = 1;
  f.norm.w = f.router_bias = f.res_query = f.post_conv = f.sconv = -1;
  f.route_scale = 1;
  f.n_experts = m.count("expert_count");
  f.top_k = m.count("expert_used_count");
  f.inter = m.count("expert_feed_forward_length");
  require(f.top_k <= f.n_experts, "invalid routed expert count");
  f.router = tables_.weight(p + "ffn_gate_inp.weight", {f.n_experts, h_});
  f.separate_gate_up = !tables_.has(p + "ffn_gate_up_exps.weight");
  require(f.separate_gate_up || (!tables_.has(p + "ffn_gate_exps.weight") &&
                                 !tables_.has(p + "ffn_up_exps.weight")),
          "ambiguous routed gate/up weights");
  if (f.separate_gate_up) {
    f.gate = tables_.weight(p + "ffn_gate_exps.weight", {f.n_experts, f.inter, h_});
    f.up = tables_.weight(p + "ffn_up_exps.weight", {f.n_experts, f.inter, h_});
    f.gate_up = -1;
  } else {
    f.gate_up = tables_.weight(p + "ffn_gate_up_exps.weight", {f.n_experts, product(2, f.inter), h_});
  }
  f.down = tables_.weight(p + "ffn_down_exps.weight", {f.n_experts, h_, f.inter});
  f.shared_inter = m.has("expert_shared_feed_forward_length")
                       ? m.count("expert_shared_feed_forward_length", 0)
                       : 0;
  if (f.shared_inter) {
    f.has_shared = 1;
    f.shared_gate =
        tables_.weight(p + "ffn_gate_shexp.weight", {f.shared_inter, h_});
    f.shared_up =
        tables_.weight(p + "ffn_up_shexp.weight", {f.shared_inter, h_});
    f.shared_down =
        tables_.weight(p + "ffn_down_shexp.weight", {h_, f.shared_inter});
    f.shared_router = tables_.weight(p + "ffn_gate_inp_shexp.weight", {h_});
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
  streams_ = m.count("hyper_connection.count", 2);
  rank_ = m.count("hyper_connection.low_rank");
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
  verify_scales_with_width_ = true;

  const int blocks = m.count("block_count");
  const int nextn = m.count_or("nextn_predict_layers", 0, 0);
  require(nextn <= 1 && nextn < blocks, "invalid nextn_predict_layers");
  const int n = blocks - nextn;
  require(n <= kMaxLayers, "too many decoder layers");
  const int interval = m.count("full_attention_interval");
  const auto ratios = integers(m, "attention.compress_ratios", blocks);
  dense_only_ = std::all_of(ratios.begin(), ratios.begin() + n, [](uint64_t r) { return r == 0; });

  int ple_layer = -1;
  if (m.has("ple.layers") && !m.at("ple.layers").empty()) {
    const auto layers = integers(m, "ple.layers", 1);
    require(layers[0] < uint64_t(n) && (layers[0] + 1) % interval != 0, "invalid PLE layer");
    ple_layer = int(layers[0]);
  }
  require(ple_layer < 0 || tables_.has(kPleTable),
          std::string("PLE metadata without its table (") + kPleTable +
              "): give the model's PLE-only GGUF beside it with --shard");
  require(ple_layer >= 0 || !tables_.has(kPleTable), "a PLE table without its metadata (ple.layers)");

  drafters::TargetSpec target{};
  target.arch = file.arch();
  target.hidden = h_;
  target.vocab = vocab_;
  target.layers = n;
  target.gguf = true;
  target.has_post_norm_tap = true;
  target.dspark_taps = true;
  target.hc_taps = true;

  auto mtp_blk_prefix = [n](int comp) {
    const std::string blk = "blk." + std::to_string(n) + ".";
    return comp >= 0 ? ModelFile::companion_name(comp, blk) : blk;
  };
  drafters::MtpHooks mtp_hooks{};
  mtp_hooks.embedded = nextn == 1;
  mtp_hooks.has_hc = true;
  mtp_hooks.streams = streams_;
  mtp_hooks.has_norm = false;
  mtp_hooks.norm_offset = 0.0;
  mtp_hooks.eps = eps_;
  mtp_hooks.tensor_name = [mtp_blk_prefix](const std::string& canonical, int comp) -> std::string {
    const std::string p = mtp_blk_prefix(comp);
    if (canonical == "mtp.fc") return p + "nextn.eh_proj.weight";
    if (canonical == "mtp.norm_emb") return p + "nextn.enorm.weight";
    if (canonical == "mtp.norm_hidden") return p + "nextn.hnorm.weight";
    throw std::runtime_error("qwen4exp: unknown MTP tensor: " + canonical);
  };
  mtp_hooks.build_blocks = [this, &file, mtp_blk_prefix](int comp) -> drafters::MtpLayerBlocks {
    const GgufMeta cm = comp >= 0 ? GgufMeta(file.header().at("companions").at(size_t(comp))) : meta_;
    if (comp >= 0) {
      require(cm.count("hyper_connection.count", 2) == streams_,
              "MTP companion hyper_connection.count does not match target");
    }
    const int mtp_rank = cm.count("hyper_connection.low_rank");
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
    lb.hc_attn = hc_block(FLYX_HC_MIX, p + "hc_attn_", mtp_rank, mtp_eps);
    lb.attn = attn_block(p, /*ratio=*/0, /*draft=*/true, cm, mtp_eps);
    lb.hc_ffn = hc_block(FLYX_HC_MIX, p + "hc_ffn_", mtp_rank, mtp_eps);
    lb.mlp = moe_block(p, cm);
    lb.hc_head = hc_block(FLYX_HC_COLLAPSE, p + "nextn.hc_head_", mtp_rank, mtp_eps);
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
  if (!choose_drafters(options, drafters_reg_.sources(), &requested, &err)) throw std::runtime_error(err);
  drafters_reg_.validate_selected(file, requested, target);
  draft_trees_by_default_ = std::any_of(requested.begin(), requested.end(),
                                        [](Drafter d) { return drafts_trees_by_default(d, true); });
  if (!tables_.set_activations(options.activations, declared_activations(file), options.fp4_inputs, &err))
    throw std::runtime_error(err);

  flyx_block emb{};
  emb.kind = FLYX_BLOCK_EMBED;
  emb.embed = {h_, vocab_, tables_.weight("token_embd.weight", {vocab_, h_})};
  embed_ = tables_.block(emb);

  const int hc_expand = hc_block(FLYX_HC_EXPAND, "", rank_, eps_);
  std::vector<LayerBlocks> layers(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    const auto p = "blk." + std::to_string(i) + ".";
    LayerBlocks& L = layers[size_t(i)];
    if (i == ple_layer) L.ple = ple_block(p);
    L.hc_attn_mix = hc_block(FLYX_HC_MIX, p + "hc_attn_", rank_, eps_);
    if ((i + 1) % interval == 0) {
      require(ratios[size_t(i)] <= INT_MAX, "invalid QSA ratio");
      L.mixer = attn_block(p, int(ratios[size_t(i)]), /*draft=*/false, meta_, eps_);
    } else {
      require(ratios[size_t(i)] == 0, "QSA ratio on recurrent layer");
      L.mixer = gdn_block(p);
    }
    L.hc_attn_scatter = hc_block(FLYX_HC_SCATTER, "", rank_, eps_);
    L.hc_ffn_mix = hc_block(FLYX_HC_MIX, p + "hc_ffn_", rank_, eps_);
    L.moe = moe_block(p, meta_);
    L.hc_ffn_scatter = hc_block(FLYX_HC_SCATTER, "", rank_, eps_);
  }
  const int output_hc = hc_block(FLYX_HC_COLLAPSE, "output_hc_", rank_, eps_);

  flyx_block head{};
  head.kind = FLYX_BLOCK_HEAD;
  head.head.hidden = h_;
  head.head.vocab = vocab_;
  head.head.norm.w = -1;
  head.head.w = tables_.weight("output.weight", {vocab_, h_});
  head_ = tables_.block(head);

  target.embed = embed_;
  target.head = head_;
  for (Drafter kind : requested) {
    DrafterReach reach;
    const int blk = drafters_reg_.attach(kind, file, tables_, target, &mtp_hooks, &reach);
    add_drafter(kind, blk, reach);
  }

  trunk_.clear();
  trunk_.push_back({FLYX_NODE_RUN, embed_, 0, 0});
  trunk_.push_back({FLYX_NODE_RUN, hc_expand, 0, 0});
  for (int i = 0; i < n; ++i) {
    drafters_reg_.emit_pre_visit_taps(&trunk_, i);
    const LayerBlocks& L = layers[size_t(i)];
    if (L.ple >= 0) trunk_.push_back({FLYX_NODE_RUN, L.ple, 0, 0});
    trunk_.push_back({FLYX_NODE_RUN, L.hc_attn_mix, 0, 0});
    trunk_.push_back({FLYX_NODE_RUN, L.mixer, 0, 0});
    trunk_.push_back({FLYX_NODE_RUN, L.hc_attn_scatter, 0, 0});
    trunk_.push_back({FLYX_NODE_RUN, L.hc_ffn_mix, 0, 0});
    trunk_.push_back({FLYX_NODE_RUN, L.moe, 0, 0});
    trunk_.push_back({FLYX_NODE_RUN, L.hc_ffn_scatter, 0, 0});
    drafters_reg_.emit_taps(&trunk_, i + 1);
  }
  trunk_.push_back({FLYX_NODE_RUN, output_hc, 0, 0});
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

std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& options, std::string*) {
  auto model = std::make_unique<Decoder>(file);
  model->build(file, options);
  return model;
}

}  // namespace flyx::models::qwen4exp
