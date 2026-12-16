// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Gemma 4 from llama.cpp's GGUF layout (arch "gemma4"; convert_hf_to_gguf's Gemma4Model), or from a .flyx file
// (python/convert: its header's config, its tensors under the canonical names).  What a GGUF file says per
// layer: sliding or not (attention.sliding_window_pattern), its K/V heads (attention.head_count_kv), its MLP width
// (feed_forward_length); the sliding layers' and the global layers' head widths, rotary dims and thetas; whether a
// layer holds a v projection (none: v is k's, attention_k_eq_v).  The global layers' proportional rotary is in
// rope_freqs.weight as llama.cpp writes it (a factor 1 for a pair that turns, 1e30 for one that does not).  What
// the file does not say, the architecture does (Hugging Face's Gemma4ForCausalLM): plain RMSNorm weights, v normed
// without one, q.k unscaled, GELU's tanh form, and the embedding times sqrt(hidden) rounded to bf16 as the
// checkpoints' bf16 forward rounds it.  A layer with experts (26B-A4B: one with a router, ffn_gate_inp) runs its
// dense MLP beside them (the MoE block's `mlp`), each between norms of its own, the sum normed
// again before the residual add.  E2B and E4B: an input of its own for every layer (per_layer_token_embd and
// per_layer_model_proj, models/model.h's per-layer input block) through a stage after each MLP, and their last
// attention.shared_kv_layers layers reading the K/V of the last layer of their kind before them (q and o alone).
#include "models/gemma4/gemma4.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "models/common/decoder_tree.h"
#include "models/drafters/registry.h"
#include "models/gemma4/assistant.h"
#include "models/gemma4/layer.h"
#include "models/gguf.h"

namespace flyx::models::gemma4 {
namespace {

struct Config {
  int hidden = 0, vocab = 0, n_heads = 0, window = 0;
  double eps = 0;
  float softcap = 0.f;
  int trained_ctx = 0;
  bool gguf = false;
  int n_experts = 0, top_k = 0, moe_inter = 0;
  int per_layer_dim = 0, per_layer_vocab = 0;  // every layer's input of its own (E2B, E4B)
  std::vector<Layer> layers;
};

// The layers from `first_shared` on read the K/V of the last layer of their kind before it (Hugging Face's
// store_full_length_kv layer; llama.cpp's kv_source).
void share_kv(Config* c, int first_shared) {
  const int L = int(c->layers.size());
  if (first_shared >= L) return;
  if (first_shared < 1) throw std::runtime_error("Gemma 4: every layer reading another's K/V");
  for (int i = first_shared; i < L; ++i) {
    Layer& l = c->layers[size_t(i)];
    int src = first_shared - 1;
    while (src >= 0 && c->layers[size_t(src)].sliding != l.sliding) --src;
    if (src < 0) throw std::runtime_error("Gemma 4: a shared K/V layer with no layer of its kind before them");
    const Layer& s = c->layers[size_t(src)];
    if (s.n_kv != l.n_kv || s.head_dim != l.head_dim)
      throw std::runtime_error("Gemma 4: a shared K/V layer of other heads than its source's");
    l.kv_source = src;
    l.v_from_k = false;
  }
}

void validate(const Config& c) {
  if (c.hidden <= 0 || c.hidden > kMaxWidth || c.vocab <= 0 || c.vocab > kMaxVocab || c.layers.empty() ||
      int(c.layers.size()) > kMaxLayers || c.n_heads <= 0 || c.n_heads > kMaxHeads || !(c.eps > 0) || c.window < 1)
    throw std::runtime_error("invalid Gemma 4 configuration");
  for (const Layer& l : c.layers)
    if (l.n_kv < 1 || c.n_heads % l.n_kv || l.head_dim < 1 || l.head_dim > kMaxHeadDim || l.head_dim % 2 ||
        l.inter < 1 || l.inter > kMaxWidth || l.rot_dim < 2 || l.rot_dim > l.head_dim || l.rot_dim % 2 ||
        !(l.theta > 0))
      throw std::runtime_error("invalid Gemma 4 layer configuration");
  const bool moe = std::any_of(c.layers.begin(), c.layers.end(), [](const Layer& l) { return l.moe; });
  if (moe && (c.n_experts < 1 || int64_t(c.n_experts) * std::max(c.moe_inter, c.hidden) > INT_MAX || c.top_k < 1 ||
              c.top_k > c.n_experts ||
              c.moe_inter < 1 || c.moe_inter > kMaxWidth))
    throw std::runtime_error("invalid Gemma 4 experts' configuration");
  if (c.per_layer_dim && (c.per_layer_dim < 1 || c.per_layer_dim > kMaxWidth || c.per_layer_vocab < 1 ||
                          c.per_layer_vocab > kMaxVocab || moe ||
                          int64_t(c.per_layer_dim) * int64_t(c.layers.size()) > kMaxWidth * 16))
    throw std::runtime_error("invalid Gemma 4 per-layer inputs' configuration");
}

// A .flyx file's config, its header's "config" (python/convert canonical_gemma4_config).
Config read_config(const nlohmann::json& j) {
  Config c;
  c.hidden = j.at("hidden");
  c.vocab = j.at("vocab");
  c.n_heads = j.at("n_heads");
  c.window = j.at("window");
  c.eps = j.at("eps");
  c.softcap = j.value("softcap", 0.0f);
  c.trained_ctx = j.value("max_pos", 0);
  if (!j.value("tie_embed", true)) throw std::runtime_error("a Gemma 4 .flyx file with an untied head");
  const int hd = j.at("head_dim"), hd_full = j.at("head_dim_full"), n_kv = j.at("n_kv"), n_kv_full = j.at("n_kv_full");
  const int inter = j.at("inter"), rot_full = j.at("rot_dim_full");
  const double theta = j.at("rope_theta"), theta_swa = j.at("rope_theta_swa");
  const bool k_eq_v = j.at("k_eq_v");
  c.n_experts = j.value("experts", 0);
  c.top_k = j.value("top_k", 0);
  c.moe_inter = j.value("moe_inter", 0);
  c.per_layer_dim = j.value("per_layer_dim", 0);
  c.per_layer_vocab = j.value("per_layer_vocab", 0);
  const int shared_kv = j.value("kv_shared_layers", 0);
  const bool double_wide = j.value("double_wide_mlp", false);
  const auto& types = j.at("layer_types");
  if (!types.is_array() || int(types.size()) != j.at("layers").get<int>())
    throw std::runtime_error("Gemma 4 layer_types: not one a layer");
  for (const auto& t : types) {
    Layer l;
    l.sliding = t == "sliding";
    if (!l.sliding && t != "full") throw std::runtime_error("Gemma 4 layer type: sliding or full");
    l.n_kv = l.sliding ? n_kv : n_kv_full;
    l.head_dim = l.sliding ? hd : hd_full;
    l.rot_dim = l.sliding ? hd : rot_full;
    l.theta = l.sliding ? theta_swa : theta;
    l.inter = inter;
    l.v_from_k = !l.sliding && k_eq_v;
    l.moe = c.n_experts > 0;  // Hugging Face's enable_moe_block: every layer's
    c.layers.push_back(l);
  }
  const int first_shared = int(c.layers.size()) - shared_kv;
  share_kv(&c, first_shared);
  if (double_wide)  // Hugging Face's use_double_wide_mlp: the shared K/V layers' MLPs twice as wide
    for (size_t i = size_t(std::max(first_shared, 0)); i < c.layers.size(); ++i) c.layers[i].inter *= 2;
  validate(c);
  return c;
}

// A float rounded to bf16 (to nearest, ties to even), as torch's .to(bfloat16) rounds it.
float round_bf16(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
  std::memcpy(&v, &u, 4);
  return v;
}

// llama.cpp's GGUF file: what it says of each layer (gguf_layers), and which layers hold a v projection and a router.
Config read_gguf_config(const ModelFile& file) {
  const GgufMeta m(file);
  Config c;
  c.gguf = true;
  const auto* embed = file.tensor("token_embd.weight");
  if (!embed || embed->ndim != 2) throw std::runtime_error("GGUF without a token_embd.weight matrix");
  c.vocab = int(embed->shape[0]);
  c.hidden = m.count("embedding_length");
  const int layers = m.count("block_count");
  c.n_heads = m.count("attention.head_count");
  c.window = m.count("attention.sliding_window");
  if (!m.has("attention.layer_norm_rms_epsilon"))
    throw std::runtime_error("GGUF without gemma4.attention.layer_norm_rms_epsilon");
  c.eps = m.real_or("attention.layer_norm_rms_epsilon", 0);
  c.softcap = float(m.real_or("final_logit_softcapping", 0));
  c.trained_ctx = m.count_or("context_length", 0, 0);
  c.per_layer_dim = m.count_or("embedding_length_per_layer_input", 0, 0);
  if (c.per_layer_dim) {
    const auto* t = file.tensor("per_layer_token_embd.weight");
    if (!t || t->ndim != 2) throw std::runtime_error("GGUF Gemma 4 per-layer inputs without per_layer_token_embd");
    c.per_layer_vocab = int(t->shape[0]);
  }
  const int shared_kv = m.count_or("attention.shared_kv_layers", 0, 0);
  if (m.count_or("expert_count", 0, 0) != 0) {
    c.n_experts = m.count("expert_count");
    c.top_k = m.count("expert_used_count");
    c.moe_inter = m.count("expert_feed_forward_length");
  }
  c.layers = gguf_layers(m, layers, file.tensor("rope_freqs.weight"), "Gemma 4");
  const std::vector<int> inter = per_layer(m, "feed_forward_length", layers, "Gemma 4");
  for (int i = 0; i < layers; ++i) {
    Layer& l = c.layers[size_t(i)];
    l.inter = inter[size_t(i)];
    const bool shared = i >= layers - shared_kv;
    l.v_from_k = !shared && !file.tensor("blk." + std::to_string(i) + ".attn_v.weight");
    l.moe = file.tensor("blk." + std::to_string(i) + ".ffn_gate_inp.weight") != nullptr;
    if (l.moe && c.n_experts == 0) throw std::runtime_error("GGUF Gemma 4 router without gemma4.expert_count");
    if (l.sliding && l.v_from_k) throw std::runtime_error("Gemma 4 sliding layer without a v projection");
    if (c.n_heads % l.n_kv) throw std::runtime_error("Gemma 4 query heads not a multiple of a layer's K/V heads");
  }
  share_kv(&c, layers - shared_kv);
  validate(c);
  return c;
}

// A tensor's GGUF name from the canonical name the Tables builders ask for ("target.L<i>.attn.post_norm").
std::string gguf_name(const std::string& name) {
  if (const char* top = gguf_top_name(name)) return top;
  // every layer's input of its own (E2B, E4B)
  static const std::pair<std::string_view, const char*> kPerLayer[] = {
      {"target.per_layer.table", "per_layer_token_embd.weight"},
      {"target.per_layer.proj", "per_layer_model_proj.weight"},
      {"target.per_layer.norm", "per_layer_proj_norm.weight"},
  };
  for (const auto& [c, f] : kPerLayer)
    if (name == c) return f;
  return gguf_layer_name(name, "target.L");
}

class Gemma4 final : public Model {
 public:
  explicit Gemma4(const ModelFile& file) : Model(file) {}
  bool build(const ModelFile& file, const ModelOptions& o, std::string* err);
  std::vector<flyx_node> prefill_program() const override;
  std::vector<flyx_node> round_program(int width, int d, bool given) const override;
  const interfaces::ModuleNode* model_tree() const override {
    return tree_refusal_.empty() ? tree_.tree(desc(), tree_spec()) : nullptr;
  }
  std::string model_tree_refusal() const override { return tree_refusal_; }
  interfaces::GeneratedManifest generate_tree_manifest(
      const interfaces::ManifestRequest& request, const interfaces::ManifestGenOptions& opts = {},
      const interfaces::TreePlacementSpec* placement = nullptr) const override {
    if (!tree_refusal_.empty()) {
      interfaces::GeneratedManifest refused;
      refused.manifest.refusal = "no model tree: " + tree_refusal_;
      return refused;
    }
    return tree_.manifest(desc(), tree_spec(), request, opts, placement);
  }
  interfaces::ResourceManifest resource_manifest(const interfaces::ManifestRequest& request) const override {
    return generate_tree_manifest(request).manifest;
  }

 private:
  void add_layers(std::vector<flyx_node>* p, bool prefill) const;
  int moe_block(const std::string& p, const Config& c, int mlp, const Tables::NameFn& n);

  int embed_ = -1, head_ = -1;
  int per_layer_ = -1;       // every layer's input of its own (E2B, E4B)
  std::vector<int> layers_;  // per layer: attention block, MLP block
  std::vector<char> shared_;  // per block of layers_: its layer reads another's K/V
  drafters::DrafterRegistry drafters_reg_;
  // The tree's (models/common/decoder_tree.h): per layer its attention and its MLP (or the experts with the MLP
  // beside them), the embedding and the head tied to it.  Not for the parts no tree describes yet: per-layer inputs
  // and layers on another's K/V (E2B, E4B), and the assistant, whose layers read the target's caches
  // (tree_refusal_ says which).
  std::vector<int> mixers_, ffns_;
  interfaces::ModelPassLayers tree_pass_;
  common::DecoderTree tree_;
  std::string tree_refusal_;
  common::DecoderTreeSpec tree_spec() const {
    return {.name = "gemma4", .mixers = mixers_, .ffns = ffns_, .pass = tree_pass_, .paged_copy = false};
  }
};

bool Gemma4::build(const ModelFile& file, const ModelOptions& o, std::string* err) {
  const Config c = GgufMeta::is(file) ? read_gguf_config(file) : read_config(file.header().at("config"));
  trained_ctx_ = c.trained_ctx;
  kv_fp8_by_default_ = false;  // binary16 K/V until a real model's measures say FP8 costs nothing
  verify_scales_with_width_ = c.n_experts > 0;  // with experts, every row reads its own
  drafters::TargetSpec target{};
  target.arch = file.arch();
  target.hidden = c.hidden;
  target.vocab = c.vocab;
  target.layers = int(c.layers.size());
  target.gguf = c.gguf;
  // Its assistant is its MTP drafter: a block of its own, built (below) once the layers whose K/V it reads are.
  AssistantTarget at;
  drafters::MtpHooks hooks{};
  hooks.claims = [&c](const nlohmann::json& h) { return is_assistant(h, c.hidden, c.vocab); };
  hooks.build = [this, &file, &target, &at](int companion) {
    return build_assistant(tables_, file, companion, target, at);
  };
  std::vector<int> unclaimed;
  drafters_reg_.scan(file, target, &hooks, /*has_dv=*/false, &unclaimed);
  if (!unclaimed.empty())
    return *err = "companion file " + std::to_string(unclaimed.front() + 1) +
                  ": holds no drafter a Gemma 4 model takes (its assistant, or none)",
           false;
  std::vector<Drafter> drafters;
  if (!choose_drafters(o, drafters_reg_.sources(), &drafters, err)) return false;
  for (Drafter d : drafters)
    if (d != Drafter::kMtp)
      return *err = std::string("a Gemma 4 model drafts with its assistant (mtp) or prompt lookup, not ") +
                    models::drafter_name(d),
             false;
  if (!tables_.set_activations(o.activations, declared_activations(file), o.fp4_inputs, err)) return false;

  Tables& T = tables_;
  const int H = c.hidden;
  // the file's name for a tensor: GGUF's, or the canonical one (.flyx)
  const Tables::NameFn n =
      c.gguf ? Tables::NameFn(gguf_name) : Tables::NameFn([](const std::string& s) { return s; });
  embed_ = T.embed_block(H, c.vocab, n);
  T.blocks[size_t(embed_)].embed.scale = round_bf16(std::sqrt(float(H)));
  head_ = T.head_block(H, c.vocab, embed_, 0.0, c.eps, n);
  T.blocks[size_t(head_)].head.softcap = c.softcap;
  const int L = int(c.layers.size()), P = c.per_layer_dim;
  if (P) {  // Hugging Face's get_per_layer_inputs and project_per_layer_inputs
    flyx_block b{};
    b.kind = FLYX_BLOCK_PER_LAYER_INPUT;
    auto& q = b.per_layer_input;
    q.hidden = H;
    q.layers = L;
    q.dim = P;
    q.vocab = c.per_layer_vocab;
    q.table = T.weight(n("target.per_layer.table"), {c.per_layer_vocab, int64_t(L) * P});
    q.proj = T.weight(n("target.per_layer.proj"), {int64_t(L) * P, H});
    q.norm = T.norm(n("target.per_layer.norm"), P, 0.0, c.eps);
    q.table_scale = round_bf16(std::sqrt(float(P)));  // as the checkpoints' bf16 forward rounds it
    q.proj_scale = float(1.0 / std::sqrt(double(H)));
    q.mix = float(1.0 / std::sqrt(2.0));
    per_layer_ = T.block(b);
  }
  std::vector<int> attn_of(c.layers.size(), -1);  // each layer's attention block
  for (size_t i = 0; i < c.layers.size(); ++i) {
    const Layer& l = c.layers[i];
    const std::string p = "target.L" + std::to_string(i) + ".";
    const int kv_from = l.kv_source < 0 ? -1 : T.at(attn_of[size_t(l.kv_source)]).attn.kv;
    attn_of[i] = attention_block(T, p, l, H, c.n_heads, c.window, c.eps, kv_from, n);
    layers_.push_back(attn_of[i]);
    const int mlp = mlp_block(T, p, H, l.inter, c.eps, n);
    flyx_mlp_block& f = T.at(mlp).mlp;
    if (P) {  // Hugging Face's per_layer_input_gate, per_layer_projection and post_per_layer_input_norm
      f.has_per_layer = 1;
      f.per_layer_input = per_layer_;
      f.per_layer_index = int(i);
      f.per_layer_gate = T.weight(n(p + "per_layer.gate"), {P, H});
      f.per_layer_proj = T.weight(n(p + "per_layer.proj"), {H, P});
      f.per_layer_norm = T.norm(n(p + "per_layer.post_norm"), H, 0.0, c.eps);
    }
    if (!l.moe) {
      end_dense_layer(T, mlp, p, H, c.eps, n);
      layers_.push_back(mlp);
    } else {
      f.post_norm = T.norm(n(p + "mlp.post_norm_1"), H, 0.0, c.eps);
      layers_.push_back(moe_block(p, c, mlp, n));
    }
    shared_.resize(layers_.size(), l.kv_source >= 0);
    // its last layer of each kind's, by the end, is what its assistant reads
    (l.sliding ? at.sliding : at.full) = TargetKv{T.at(attn_of[i]).attn.kv, l.n_kv, l.head_dim, l.rot_dim, l.theta};
  }
  at.window = c.window;
  target.embed = embed_;
  target.head = head_;
  for (Drafter kind : drafters) {
    DrafterReach reach;
    const int blk = drafters_reg_.attach(kind, file, T, target, &hooks, &reach);
    add_drafter(kind, blk, reach);
  }
  finish(H, c.vocab);
  for (size_t i = 0; i < layers_.size(); i += 2) {
    mixers_.push_back(layers_[i]);
    ffns_.push_back(layers_[i + 1]);
  }
  const auto& d = desc();
  const auto& embed = d.blocks[embed_].embed;
  const auto& head = d.blocks[head_].head;
  tree_pass_ = {embed_, head_, d.weights[embed.table].t->nbytes, d.weights[head.w].t->nbytes, head.w == embed.table};
  if (P || std::any_of(c.layers.begin(), c.layers.end(), [](const Layer& l) { return l.kv_source >= 0; }))
    tree_refusal_ = "per-layer inputs and layers reading another's K/V (E2B, E4B) are not in its tree yet";
  else if (!drafters.empty())
    tree_refusal_ = "its assistant (the mtp drafter) is not in its tree yet: --drafter none loads it without";
  return true;
}

// A layer's experts (Hugging Face's Gemma4TextRouter and Gemma4TextExperts), the dense MLP `mlp` beside them:
// the router over the weightless RMSNorm of the layer's input times its scale and 1 / sqrt(hidden), a softmax over
// every expert, the top_k normalized and each times its expert's scale; the experts' GELU (tanh) GLU over their own
// normed input; their output normed and added to the MLP's normed output, the sum normed before the residual add,
// the layer times its scalar.
int Gemma4::moe_block(const std::string& p, const Config& c, int mlp, const Tables::NameFn& n) {
  Tables& T = tables_;
  const int H = c.hidden, E = c.n_experts, I = c.moe_inter;
  flyx_block mb{};
  mb.kind = FLYX_BLOCK_MOE;
  auto& m = mb.moe;
  m.hidden = H;
  m.inter = I;
  m.n_experts = E;
  m.top_k = c.top_k;
  m.gating = 0;
  m.norm_weights = 1;
  m.norm_eps = 0.f;
  m.route_scale = 1.f;
  m.act = FLYX_MOE_GELU_TANH;
  m.norm = T.norm(n(p + "moe.norm"), H, 0.0, c.eps);
  m.router = T.weight(n(p + "moe.router"), {E, H});
  m.router_bias = m.router_logit_b = -1;
  // An expert tensor in GGML's NVFP4 has its own [E] scales (`.scale` beside `.weight`), which Tables::weight binds.
  // Down's is not its own: it is expert_scale, as llama.cpp's converter folds the router's per_expert_scale into it,
  // and the block takes it once, there.
  if (T.has(n(p + "moe.gate_up"))) {
    m.gate_up = T.weight(n(p + "moe.gate_up"), {E, 2 * I, H});
    m.gate = m.up = -1;
  } else {
    m.gate_up = -1;
    m.gate = T.weight(n(p + "moe.gate"), {E, I, H});
    m.up = T.weight(n(p + "moe.up"), {E, I, H});
  }
  m.down = T.weight(n(p + "moe.down"), {E, H, I});
  flyx_weight& down = T.weights[size_t(m.down)];
  if (down.scale2 == T.tensor(n(p + "moe.expert_scale"))) down.scale2 = nullptr;
  m.gate_b = m.up_b = m.down_b = -1;
  m.post_conv = m.res_query = -1;
  m.loop_ctrl_down = m.loop_ctrl_gain = m.loop_ctrl_forget = -1;
  m.sconv = -1;
  m.has_router_norm = 1;
  m.router_norm = flyx_norm{-1, 0, 0.0, c.eps};
  m.router_in = T.weight(n(p + "moe.router_in"), {H});
  m.router_mul = float(1.0 / std::sqrt(double(H)));
  m.has_expert_scale = 1;
  m.expert_scale = T.weight(n(p + "moe.expert_scale"), {E});
  m.has_mlp = 1;
  m.mlp = mlp;
  m.has_post_norm = 1;
  m.post_norm = T.norm(n(p + "moe.post_norm"), H, 0.0, c.eps);
  m.has_out_norm = 1;
  m.out_norm = T.norm(n(p + "mlp.post_norm"), H, 0.0, c.eps);
  m.out_scale = T.weight(n(p + "layer_scalar"), {1});
  return T.block(mb);
}

// A prefill pass's layers on another's K/V (E2B, E4B: transformers' kv_shared_layers, the cross decoder of YOCO) only
// where the pass samples: nothing but the head reads their rows, as no cache holds them.
void Gemma4::add_layers(std::vector<flyx_node>* p, bool prefill) const {
  for (size_t i = 0; i < layers_.size(); ++i)
    p->push_back({FLYX_NODE_RUN, layers_[i], 0, prefill && shared_[i] ? FLYX_RUN_SAMPLED : 0});
}

std::vector<flyx_node> Gemma4::prefill_program() const {
  std::vector<flyx_node> p;
  p.push_back({FLYX_NODE_RUN, embed_, 0, 0});
  if (per_layer_ >= 0) p.push_back({FLYX_NODE_RUN, per_layer_, 0, 0});
  add_layers(&p, true);
  drafters_reg_.emit_contexts(&p);
  p.push_back({FLYX_NODE_RUN, head_, 1, 0});
  return p;
}

// Plain decoding (width 0), a round of given drafts (prompt lookup) or of its assistant's.
std::vector<flyx_node> Gemma4::round_program(int width, int d, bool given) const {
  std::vector<flyx_node> p;
  if (width > 0)
    p.push_back(given ? flyx_node{FLYX_NODE_GIVEN, -1, width, 0}
                      : flyx_node{FLYX_NODE_DRAFT, drafters_.at(size_t(d)).block, width, 0});
  p.push_back({FLYX_NODE_RUN, embed_, 0, 0});
  if (per_layer_ >= 0) p.push_back({FLYX_NODE_RUN, per_layer_, 0, 0});
  add_layers(&p, false);
  p.push_back({FLYX_NODE_RUN, head_, 0, 0});
  p.push_back({FLYX_NODE_ACCEPT, -1, width, 0});
  p.push_back({FLYX_NODE_COMMIT, -1, 0, 0});
  drafters_reg_.emit_contexts(&p);
  return p;
}

}  // namespace

std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& o, std::string* err) {
  auto m = std::make_unique<Gemma4>(file);
  return m->build(file, o, err) ? std::move(m) : nullptr;
}

}  // namespace flyx::models::gemma4
