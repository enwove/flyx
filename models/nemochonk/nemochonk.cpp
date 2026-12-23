// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/nemochonk/nemochonk.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/options.h"
#include "models/common/decoder_tree_model.h"
#include "models/drafters/registry.h"
#include "models/gguf.h"
#include "models/nemochonk/config.h"
#include "models/vision/pixtral.h"

namespace flyx::models::nemochonk {
namespace {

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("nemochonk: " + what);
}

constexpr flyx_norm kNoNorm{-1, 0, 0.0, 0.0};

// Whether the sidecar's `name` (companion i) holds the model's tensor: the same type and shape, and 256 rows spread
// over the vocabulary, the first and the last among them, byte for byte: enough to tell another model's tensor apart
// without reading both tables whole at open.  A sidecar without it has nothing that differs.
bool same_as_model(const ModelFile& file, int companion, const std::string& name) {
  const flyx_tensor_view* ours = file.tensor(name);
  const flyx_tensor_view* theirs = file.tensor(ModelFile::companion_name(companion, name));
  if (!theirs) return true;
  if (!ours || ours->dtype != theirs->dtype || ours->ndim != 2 || theirs->ndim != 2 || ours->nbytes != theirs->nbytes ||
      ours->shape[0] != theirs->shape[0] || ours->shape[1] != theirs->shape[1] || ours->shape[0] < 1)
    return false;
  const int64_t rows = ours->shape[0], compared = std::min<int64_t>(rows, 256);
  const uint64_t row_bytes = ours->nbytes / uint64_t(rows);
  const auto* a = static_cast<const uint8_t*>(ours->data);
  const auto* b = static_cast<const uint8_t*>(theirs->data);
  for (int64_t i = 0; i < compared; ++i) {
    const int64_t row = compared == 1 ? 0 : i * (rows - 1) / (compared - 1);
    if (std::memcmp(a + uint64_t(row) * row_bytes, b + uint64_t(row) * row_bytes, row_bytes) != 0) return false;
  }
  return true;
}

// What the model gives its vision tower: its width, its vocabulary, and the ids an image is written with (Tekken's, as
// PixtralTarget has them), each its token in the file's tokenizer: with other ids the tower's rows would land on other
// tokens than the prompt's images.
vision::PixtralTarget vision_target(const ModelFile& file, int hidden, int vocab) {
  vision::PixtralTarget t;
  t.hidden = hidden;
  t.vocab = vocab;
  for (const auto& [token, id] : {std::pair{"[IMG]", t.image_token}, std::pair{"[IMG_BREAK]", t.break_token},
                                  std::pair{"[IMG_END]", t.end_token}}) {
    const int32_t found = find_added_token(file, token);
    require(found == id, std::string("a vision projector writes images with ") + token + " as token " +
                             std::to_string(id) + "; the model's tokenizer has " +
                             (found < 0 ? "no such token" : "it as " + std::to_string(found)));
  }
  return t;
}

class NemoChonk final : public common::DecoderTreeModel {
 public:
  explicit NemoChonk(const ModelFile& file) : common::DecoderTreeModel(file) {}
  void build(const ModelFile& file, const ModelOptions& o);
  const char* load_note() const override { return note_.empty() ? nullptr : note_.c_str(); }
  interfaces::ModelPassLayers pass_layers() const override { return tree_pass(); }

  // The trunk (trunk_), then the last row's logits; the MTP's context reads the pass's rows before the head, as the
  // decoder tree's manifest states it.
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
  int expand_block();
  int read_block(const std::string& weights, const std::string& norm, const std::string& side_prefix);
  int write_block(const std::string& weights, const std::string& retain);
  int gdp_block(const std::string& p);
  int attention_block(const std::string& p, bool mtp);
  int mlp_block(const std::string& up, const std::string& down, int inter, const std::string& norm);
  int moe_block(const std::string& p, bool mtp, bool from_side);
  void beside_experts(int moe, const std::string& p, bool mtp);
  drafters::MtpLayerBlocks mtp_blocks(int companion);
  int f32_inputs(int w);

  NemoConfig c_;
  int embed_ = -1, head_ = -1, read_head_ = -1;
  std::vector<int> mixers_, ffns_;          // a layer's mixer and FFN (-1: none), as the decoder tree takes them
  std::vector<std::vector<int>> hc_extras_;  // a layer's READ and WRITE blocks, in block order
  std::vector<flyx_node> trunk_;
  drafters::DrafterRegistry drafters_reg_;
  std::string note_;
};

// A small linear llama.cpp keeps in float32 (the router, the indexer's head weights): float32 inputs, where its
// weights are float (F32 or BF16, which FLYX_ACT_F32 takes alone).
int NemoChonk::f32_inputs(int w) {
  flyx_weight& x = tables_.weights[size_t(w)];
  if (x.t->dtype == FLYX_DT_F32 || x.t->dtype == FLYX_DT_BF16) x.activations = FLYX_ACT_F32;
  return w;
}

// A block of the wide residual (flyx_hc_block) in `phase`, its low-rank mixing's weights none; the fields its phase
// does not read stay zeroed.
flyx_block hc_block(int phase, int hidden, int streams) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_HC;
  b.hc.phase = phase;
  b.hc.hidden = hidden;
  b.hc.streams = streams;
  b.hc.norm = kNoNorm;
  b.hc.down = b.hc.up = b.hc.inject = -1;
  return b;
}

// The wide residual's start: the token's row in every stream.
int NemoChonk::expand_block() { return tables_.block(hc_block(FLYX_HC_EXPAND, c_.hidden, c_.streams)); }

// A read of the streams: norm(sum_s w_s X_s) (`norm` "": none, the head's own norm after it); with a side prefix, the
// MoE's routed input too, ffn_pre_exp_norm(sum_s hc_moe_read_s X_s) from the same streams.
int NemoChonk::read_block(const std::string& weights, const std::string& norm, const std::string& side_prefix) {
  flyx_block b = hc_block(FLYX_HC_READ, c_.hidden, c_.streams);
  auto& h = b.hc;
  h.weights = tables_.weight(weights, {c_.streams});
  if (!norm.empty()) h.norm = tables_.norm(norm, c_.hidden, 0, c_.rms_eps);
  if (!side_prefix.empty()) {
    h.has_side = 1;
    h.side_weights = tables_.weight(side_prefix + "hc_moe_read.weight", {c_.streams});
    h.side_norm = tables_.norm(side_prefix + "ffn_pre_exp_norm.weight", c_.hidden, 0, c_.rms_eps);
  }
  return tables_.block(b);
}

// A write of a body's output into the streams, X_s = retain[s, s] X_s + w_s x (read_config checked the diagonal).
int NemoChonk::write_block(const std::string& weights, const std::string& retain) {
  flyx_block b = hc_block(FLYX_HC_WRITE, c_.hidden, c_.streams);
  b.hc.weights = tables_.weight(weights, {c_.streams});
  b.hc.retain = tables_.weight(retain, {c_.streams, c_.streams});
  return tables_.block(b);
}

// The gated delta product (a body: its READ normed the rows): q, k and v apart, k's and v's rows u updates of the heads
// each (update-major), the gate before the per-head norm, the decay floored at decay_min.
int NemoChonk::gdp_block(const std::string& p) {
  const int D = c_.hidden, H = c_.ssm_heads, u = c_.updates;
  flyx_block b{};
  b.kind = FLYX_BLOCK_GDN;
  auto& g = b.gdn;
  g.hidden = D;
  g.nk = g.nv = H;
  g.dk = kSsmKey;
  g.dv = kSsmValue;
  g.conv = kConvTaps;
  g.updates = u;
  g.norm = kNoNorm;
  g.out_norm = tables_.norm(p + "ssm_norm.weight", int64_t(H) * kSsmValue, 0, c_.rms_eps);
  g.out_norm_heads = 1;
  g.gate_first = 1;
  g.out_gate_act = 0;  // SiLU
  g.qkv = -1;
  g.q = tables_.weight(p + "attn_q.weight", {int64_t(H) * kSsmKey, D});
  g.k = tables_.weight(p + "attn_k.weight", {int64_t(u) * H * kSsmKey, D});
  g.v = tables_.weight(p + "attn_v.weight", {int64_t(u) * H * kSsmValue, D});
  g.z = tables_.weight(p + "attn_gate.weight", {int64_t(H) * kSsmValue, D});
  g.b = tables_.weight(p + "ssm_beta.weight", {int64_t(u) * H, D});
  g.a = tables_.weight(p + "ssm_alpha.weight", {H, D});
  g.out = tables_.weight(p + "attn_output.weight", {D, int64_t(H) * kSsmValue});
  g.conv_w = tables_.weight(p + "ssm_conv1d.weight", {flyx_gdn_channels(&g), kConvTaps});
  g.A_log = tables_.weight(p + "ssm_a.weight", {H});
  g.decay = FLYX_GDN_DECAY_NEG_EXP;
  g.dt_bias = tables_.weight(p + "ssm_dt.bias", {H});
  g.decay_min = c_.decay_min;
  g.head_order = FLYX_GDN_HEADS_GROUPED;
  g.body_only = 1;
  flyx_state st{};
  st.kind = FLYX_STATE_GDN;
  st.nk = st.nv = H;
  st.dk = kSsmKey;
  st.dv = kSsmValue;
  st.conv = kConvTaps;
  st.head_order = g.head_order;
  st.updates = u;
  g.state = tables_.state(st);
  return tables_.block(b);
}

// NoPE MQA attention (query heads of 256 over one K/V head) reading the positions DeepSeek's lightning indexer picks.
// A trunk block is a body; the MTP's norms its own input (attn_norm) and keeps its caches as a drafter's.
int NemoChonk::attention_block(const std::string& p, bool mtp) {
  const int D = c_.hidden, HQ = c_.n_heads, HI = c_.index_heads;
  flyx_block b{};
  b.kind = FLYX_BLOCK_ATTN;
  auto& a = b.attn;
  a.hidden = D;
  a.n_heads = HQ;
  a.n_kv = 1;
  a.head_dim = kHeadDim;
  a.rot_dim = 0;  // no rotary: theta is read by none
  a.gate = FLYX_GATE_NONE;
  a.body_only = mtp ? 0 : 1;
  a.norm = mtp ? tables_.norm(p + "attn_norm.weight", D, 0, c_.rms_eps) : kNoNorm;
  a.q_norm = a.k_norm = a.post_norm = kNoNorm;
  a.q = tables_.weight(p + "attn_q.weight", {int64_t(HQ) * kHeadDim, D});
  a.k = tables_.weight(p + "attn_k.weight", {kHeadDim, D});
  a.v = tables_.weight(p + "attn_v.weight", {kHeadDim, D});
  a.o = tables_.weight(p + "attn_output.weight", {D, int64_t(HQ) * kHeadDim});
  a.q_b = a.k_b = a.v_b = a.o_b = a.sinks = a.gate_w = -1;
  flyx_state kv{};
  kv.kind = FLYX_STATE_KV;
  kv.draft = mtp ? 1 : 0;
  kv.layers = 1;
  kv.n_kv = 1;
  kv.head_dim = kHeadDim;
  a.kv = tables_.state(kv);
  a.has_indexer = 1;
  a.index_mode = FLYX_INDEX_DSA;
  a.index_heads = HI;
  a.index_kv_heads = 1;
  a.index_dim = kIndexDim;
  a.group_size = 1;
  a.token_budget = c_.index_budget;
  a.index_key_bits = 16;  // binary16 keys, as llama.cpp's indexer cache keeps them
  a.index_q = tables_.weight(p + "indexer.attn_q_b.weight", {int64_t(HI) * kIndexDim, D});
  a.index_k = tables_.weight(p + "indexer.attn_k.weight", {kIndexDim, D});
  a.index_w = f32_inputs(tables_.weight(p + "indexer.proj.weight", {HI, D}));
  a.index_q_norm = a.index_k_norm = kNoNorm;
  a.index_q_in =
      tables_.vnorm(FLYX_NORM_LAYER, p + "indexer.q_norm.weight", p + "indexer.q_norm.bias", D, 0, c_.ln_eps);
  a.index_k_out =
      tables_.vnorm(FLYX_NORM_LAYER, p + "indexer.k_norm.weight", p + "indexer.k_norm.bias", kIndexDim, 0, c_.ln_eps);
  flyx_state index{};
  index.kind = FLYX_STATE_INDEXER;
  index.draft = kv.draft;
  index.layers = 1;
  index.n_kv = 1;
  index.head_dim = kIndexDim;
  a.index_state = tables_.state(index);
  return tables_.block(b);
}

// An ungated squared-ReLU MLP: a dense FFN or a shared expert in the trunk (a body: `norm` ""), the MTP's shared expert
// with its own norm.
int NemoChonk::mlp_block(const std::string& up, const std::string& down, int inter, const std::string& norm) {
  const int D = c_.hidden;
  flyx_block b{};
  b.kind = FLYX_BLOCK_MLP;
  auto& f = b.mlp;
  f.hidden = D;
  f.inter = inter;
  f.body_only = norm.empty() ? 1 : 0;
  f.norm = norm.empty() ? kNoNorm : tables_.norm(norm, D, 0, c_.rms_eps);
  f.act = FLYX_MOE_RELU2;
  f.act_limit = kNemoReluLimit;
  f.gate = -1;
  f.up = tables_.weight(up, {inter, D});
  f.down = tables_.weight(down, {D, inter});
  f.post_norm = f.per_layer_norm = kNoNorm;
  f.out_scale = f.per_layer_input = f.per_layer_gate = f.per_layer_proj = -1;
  return tables_.block(b);
}

// The latent experts: a sigmoid router (its bias on the scores, or with router_bias_space "logit" on the logits), the
// kept weights normalized and scaled; the routed rows projected down to the latent width, each expert's squared ReLU
// there, their sum normed and projected up.  The router and latent_down read the side rows where `from_side` (the
// trunk's MoE: its layer's side read; Nano's MTP: its side norm), else the block's normed input.
int NemoChonk::moe_block(const std::string& p, bool mtp, bool from_side) {
  const int D = c_.hidden, E = c_.experts, L = c_.latent, F = c_.expert_inter;
  flyx_block b{};
  b.kind = FLYX_BLOCK_MOE;
  auto& e = b.moe;
  e.hidden = D;
  e.inter = F;
  e.n_experts = E;
  e.top_k = c_.experts_used;
  e.gating = 1;
  e.norm_weights = 1;
  e.route_scale = c_.route_scale;
  e.body_only = mtp ? 0 : 1;
  e.norm = mtp ? tables_.norm(p + "ffn_norm.weight", D, 0, c_.rms_eps) : kNoNorm;
  e.router = f32_inputs(tables_.weight(p + "ffn_gate_inp.weight", {E, D}));
  e.router_bias = tables_.weight(p + "exp_probs_b.bias", {E});
  e.router_bias_on_logits = c_.bias_on_logits ? 1 : 0;
  e.act = FLYX_MOE_RELU2;
  e.act_limit = kNemoReluLimit;
  e.gate = e.up = -1;
  e.gate_up = tables_.weight(p + "ffn_up_exps.weight", {E, F, L});  // gateless: the experts' up alone
  e.down = tables_.weight(p + "ffn_down_exps.weight", {E, L, F});
  e.latent = L;
  e.latent_down = tables_.weight(p + "ffn_latent_down.weight", {L, D});
  e.latent_up = tables_.weight(p + "ffn_latent_up.weight", {D, L});
  e.latent_norm = tables_.norm(p + "ffn_routed_norm.weight", L, 0, c_.rms_eps);
  e.routed_from_side = from_side ? 1 : 0;
  e.post_conv = e.res_query = e.sconv = -1;
  e.gate_b = e.up_b = e.down_b = e.router_logit_b = -1;
  e.shared_gate = e.shared_up = e.shared_down = e.shared_router = -1;
  e.router_in = e.expert_scale = e.out_scale = e.mlp = -1;
  e.router_norm = e.post_norm = e.out_norm = kNoNorm;
  return tables_.block(b);
}

// The shared expert, the MLP block an MoE runs beside its experts on the same rows (has_mlp): its output added to
// theirs.  Never run by a program of its own.
void NemoChonk::beside_experts(int moe, const std::string& p, bool mtp) {
  const flyx_tensor_view* up = tables_.tensor(p + "ffn_up_shexp.weight");
  require(up && up->ndim == 2 && up->shape[0] > 0 && up->shape[0] <= kMaxWidth,
          p + "ffn_up_shexp.weight: no [width, embedding_length] matrix");
  const int mlp = mlp_block(p + "ffn_up_shexp.weight", p + "ffn_down_shexp.weight", int(up->shape[0]),
                            mtp ? p + "ffn_norm.weight" : "");
  flyx_moe_block& e = tables_.at(moe).moe;
  e.has_mlp = 1;
  e.mlp = mlp;
}

// The MTP block's layer (block `layers` of the file that holds it): its attention, then its experts and their shared
// expert, each with its own norm.  Nano's routes from ffn_pre_exp_norm(x0), x0 the rows after eh_proj (side rows of
// the MTP block's), Flash's (no ffn_pre_exp_norm) from its FFN norm's output, as its shared expert reads.  Its
// embedding and head are the trunk's.
drafters::MtpLayerBlocks NemoChonk::mtp_blocks(int companion) {
  const std::string p = gguf_mtp_block(c_.layers, companion);
  drafters::MtpLayerBlocks lb{};
  lb.attn = attention_block(p, /*mtp=*/true);
  lb.has_side = tables_.has(p + "ffn_pre_exp_norm.weight");
  lb.mlp = moe_block(p, /*mtp=*/true, lb.has_side);
  beside_experts(lb.mlp, p, /*mtp=*/true);
  if (lb.has_side) lb.side_norm = tables_.norm(p + "ffn_pre_exp_norm.weight", c_.hidden, 0, c_.rms_eps);
  return lb;
}

void NemoChonk::build(const ModelFile& file, const ModelOptions& o) {
  c_ = read_config(file);
  const int D = c_.hidden, V = c_.vocab, n = c_.layers;
  trained_ctx_ = c_.trained_ctx;
  // Binary16 K/V: MQA of 16 (Nano) or 32 (Flash) query heads on one K/V head of 256, and the CUDA backend has no
  // scaled (FP8, NVFP4) K/V kernel at head dim 256 beyond 8 query heads a K/V head (its plan's rule).
  default_kv_format_ = kv_storage::KvFormat::binary16;
  verify_scales_with_width_ = true;  // a sparse MoE: every row a round verifies reads its own experts

  drafters::TargetSpec target{};
  target.arch = file.arch();
  target.hidden = D;
  target.vocab = V;
  target.layers = n;
  target.gguf = true;

  // The MTP layer: in the model file (nextn_predict_layers 1), or an mtp-*.gguf beside it, its block `layers`; a plain
  // pre-norm layer with its own final norm (shared_head_norm).
  drafters::MtpHooks mtp{};
  mtp.embedded = c_.nextn == 1;
  mtp.has_hc = false;
  mtp.has_norm = true;
  mtp.norm_offset = 0.0;
  mtp.eps = c_.rms_eps;
  mtp.tensor_name = [this](const std::string& canonical, int companion) -> std::string {
    const char* name = gguf_mtp_name(canonical);
    if (!name) throw std::runtime_error("nemochonk: no MTP tensor " + canonical);
    return gguf_mtp_block(c_.layers, companion) + name;
  };
  mtp.build_blocks = [this](int companion) { return mtp_blocks(companion); };

  std::vector<int> unclaimed;
  drafters_reg_.scan(file, target, &mtp, &unclaimed);
  int projector = -1;  // Mistral 3's Pixtral tower (--mmproj) among them
  for (int i : unclaimed) {
    const std::string what = "companion file " + std::to_string(i + 1) + ": ";
    require(vision::is_pixtral_mmproj(file.header().at("companions").at(size_t(i))),
            what + "not a drafter or vision projector it takes (its MTP layer, an mtp-*.gguf; its Pixtral mmproj)");
    require(projector < 0, what + "a second vision projector");
    projector = i;
  }
  const DrafterSources& sources = drafters_reg_.sources();
  if (sources.block != Drafter::kNone || sources.dspark_gguf) {
    const Drafter beside = sources.block != Drafter::kNone ? sources.block : Drafter::kDSpark;
    throw std::runtime_error(std::string("a ") + models::drafter_title(beside) +
                             " drafter beside the model: nemochonk models draft with their MTP layer or by lookup");
  }
  // The drafters of the target's taps have no weights for this model: named, each is refused as such.
  interfaces::DrafterMode mode = interfaces::DrafterMode::kAuto;
  if (o.speculative && interfaces::parse_drafter_mode(o.drafter, &mode))
    require(mode == interfaces::DrafterMode::kAuto || mode == interfaces::DrafterMode::kMtp ||
                mode == interfaces::DrafterMode::kAll || mode == interfaces::DrafterMode::kNone,
            std::string("no weights for drafter ") + interfaces::drafter_mode_word(mode));
  if (const int sidecar = drafters_reg_.mtp_companion(); sidecar >= 0) {
    check_sidecar(c_, file, sidecar);
    if (!same_as_model(file, sidecar, "token_embd.weight") || !same_as_model(file, sidecar, "output.weight"))
      note_ = "nemochonk: the MTP drafts with the trunk's embedding and head (the sidecar's differ)";
  }

  std::string err;
  std::vector<Drafter> requested;
  if (!choose_drafters(o, sources, &requested, &err, &passed_over_)) throw std::runtime_error(err);
  if (!tables_.set_activations(o.activations, declared_activations(file), o.fp4_inputs, &err))
    throw std::runtime_error(err);

  flyx_block emb{};
  emb.kind = FLYX_BLOCK_EMBED;
  emb.embed = {D, V, tables_.weight("token_embd.weight", {V, D})};
  embed_ = tables_.block(emb);
  const int expand = expand_block();
  trunk_ = {{FLYX_NODE_RUN, embed_, 0, 0}, {FLYX_NODE_RUN, expand, 0, 0}};
  auto run = [this](int block) { trunk_.push_back({FLYX_NODE_RUN, block, 0, 0}); };
  // Each block: the mixer between its READ (with the MoE's side read where the block has experts) and WRITE, then the
  // FFN, where it has one, between its own.  The block order keeps a WRITE right after its body (the shared expert
  // follows its MoE's WRITE), as the backends' weight layers take it (a body with the READ before it and the WRITE
  // after it).
  hc_extras_.assign(size_t(n), {});
  for (int i = 0; i < n; ++i) {
    const std::string p = block_prefix(i);
    std::vector<int>& extras = hc_extras_[size_t(i)];
    const int read_mix = read_block(p + "hc_attn_read.weight", p + "attn_norm.weight", c_.moe(i) ? p : "");
    const int mixer = c_.attention(i) ? attention_block(p, /*mtp=*/false) : gdp_block(p);
    const int write_mix = write_block(p + "hc_attn_write.weight", p + "hc_attn_mix.weight");
    for (int block : {read_mix, mixer, write_mix}) run(block);
    extras = {read_mix, write_mix};
    mixers_.push_back(mixer);
    int ffn = -1;
    if (c_.dense(i) || c_.moe(i)) {
      const int read_ffn = read_block(p + "hc_ffn_read.weight", p + "ffn_norm.weight", "");
      ffn = c_.moe(i) ? moe_block(p, /*mtp=*/false, /*from_side=*/true)
                      : mlp_block(p + "ffn_up.weight", p + "ffn_down.weight", int(c_.ff[size_t(i)]), "");
      const int write_ffn = write_block(p + "hc_ffn_write.weight", p + "hc_ffn_mix.weight");
      if (c_.moe(i)) beside_experts(ffn, p, /*mtp=*/false);
      for (int block : {read_ffn, ffn, write_ffn}) run(block);
      extras.insert(extras.end(), {read_ffn, write_ffn});
    }
    ffns_.push_back(ffn);
  }
  // The head's input: the streams read with hc_head_read (no norm of its own: the head's is output_norm), every row
  // (the MTP's context reads them all).  Its logits are untied.
  read_head_ = read_block("hc_head_read.weight", "", "");
  run(read_head_);
  flyx_block head{};
  head.kind = FLYX_BLOCK_HEAD;
  head.head.hidden = D;
  head.head.vocab = V;
  head.head.norm = tables_.norm("output_norm.weight", D, 0, c_.rms_eps);
  head.head.w = tables_.weight("output.weight", {V, D});
  head_ = tables_.block(head);

  target.embed = embed_;
  target.head = head_;
  for (Drafter kind : requested) {
    DrafterReach reach;
    const int blk = drafters_reg_.attach(kind, file, tables_, target, &mtp, &reach);
    add_drafter(kind, blk, reach);
  }
  // --activations may give MXFP4 weights bf16 or MXFP8 inputs (gpt-oss's experts), and exact gives GGML blocks
  // binary16 ones; the squared-ReLU latent experts in GGML blocks take 8-bit inputs alone: llama.cpp's, and the only
  // ones the CUDA backend's squared-ReLU expert paths are tested with.  Float experts, and NVFP4 ones
  // (bf16 inputs of their own, whatever --activations says), keep theirs.
  for (const flyx_block& b : tables_.blocks)
    if (b.kind == FLYX_BLOCK_MOE)
      for (int w : {b.moe.gate_up, b.moe.down}) {
        const flyx_weight& x = tables_.weights[size_t(w)];
        const bool blocks = flyx_block_values(x.t->dtype) && x.t->dtype != FLYX_DT_GGML_NVFP4;
        require(!blocks || x.activations == FLYX_ACT_Q8,
                "--activations " + o.activations + ": its RELU2 latent experts take 8-bit inputs");
      }

  if (o.vision && projector >= 0) {  // --no-vision leaves a projector it was given unread
    auto tower = vision::build_pixtral_vision(file, tables_, projector, vision_target(file, D, V));
    set_vision(std::move(tower.adapter), std::move(tower.program));
  }

  finish(D, V);
  init_decoder_tree("nemochonk", embed_, head_, mixers_, ffns_, /*paged_copy=*/false, /*require_kv_geometry=*/true,
                    hc_extras_, {read_head_});
}

}  // namespace

std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& o, std::string*) {
  auto m = std::make_unique<NemoChonk>(file);
  m->build(file, o);
  return m;
}

}  // namespace flyx::models::nemochonk
