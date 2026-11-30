// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/gemma4/assistant.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "models/gemma4/layer.h"
#include "models/gguf.h"

namespace flyx::models::gemma4 {

using nlohmann::json;

namespace {

// llama.cpp's architecture name for the assistant's GGUF files (convert_hf_to_gguf's Gemma4AssistantModel).
constexpr const char* kGgufArch = "gemma4-assistant";

int config_int(const json& j, const char* key) {
  const json& v = j.at(key);
  if (!v.is_number_integer() || v.get<int64_t>() < 0 || v.get<int64_t>() > (int64_t(1) << 30))
    throw std::runtime_error(std::string("Gemma 4 assistant ") + key + ": not a count");
  return int(v.get<int64_t>());
}

// What either file says of the assistant: its layers (each a dense one of Gemma 4's, reading its target's K/V).
struct Config {
  int hidden = 0, vocab = 0, n_heads = 0, window = 0, backbone = 0;
  double eps = 0;
  std::vector<Layer> layers;
  int n_centroids = 0, top_k = 0;  // its clustered head (0: every token scored)
  Tables::NameFn name;             // the file's name for a canonical one
};

// The canonical names Tables asks for ("draft.<top>", a layer's "draft.L<i>.<its own>") and a file's for them.
using NamePair = std::pair<std::string_view, const char*>;
constexpr std::string_view kLayerPrefix = "draft.L";
constexpr NamePair kHfTop[] = {
    {"draft.pre_proj", "pre_projection.weight"},
    {"draft.post_proj", "post_projection.weight"},
    {"draft.norm", "model.norm.weight"},
    {"draft.head", "model.embed_tokens.weight"},
    {"draft.centroids", "masked_embedding.centroids.weight"},
    {"draft.token_order", "masked_embedding.token_ordering"}};
constexpr NamePair kHfLayer[] = {  // after "model.layers.<i>."
    {"in_norm", "input_layernorm.weight"},
    {"attn.q", "self_attn.q_proj.weight"},
    {"attn.o", "self_attn.o_proj.weight"},
    {"attn.q_norm", "self_attn.q_norm.weight"},
    {"attn.post_norm", "post_attention_layernorm.weight"},
    {"post_norm", "pre_feedforward_layernorm.weight"},  // the MLP's own norm before it
    {"mlp.gate", "mlp.gate_proj.weight"},
    {"mlp.up", "mlp.up_proj.weight"},
    {"mlp.down", "mlp.down_proj.weight"},
    {"mlp.post_norm", "post_feedforward_layernorm.weight"},
    {"layer_scalar", "layer_scalar"}};
// a GGUF file's names around the layers (a layer's are the model's GGUF names for it: gguf_layer_name)
constexpr NamePair kGgufTop[] = {
    {"draft.pre_proj", "nextn.pre_projection.weight"},
    {"draft.post_proj", "nextn.post_projection.weight"},
    {"draft.norm", "output_norm.weight"},
    {"draft.head", "token_embd.weight"},
    {"draft.centroids", "masked_embd_centroids.weight"},
    {"draft.token_order", "masked_embd_ordering"}};

// transformers' names (the directory's safetensors).
Tables::NameFn hf_names(int comp) {
  return [comp](const std::string& canonical) {
    for (const auto& [c, f] : kHfTop)
      if (canonical == c) return ModelFile::companion_name(comp, f);
    const size_t dot = canonical.find('.', kLayerPrefix.size());
    if (canonical.rfind(kLayerPrefix, 0) == 0 && dot != std::string::npos) {
      const std::string_view suffix = std::string_view(canonical).substr(dot + 1);
      const std::string index = canonical.substr(kLayerPrefix.size(), dot - kLayerPrefix.size());
      for (const auto& [c, f] : kHfLayer)
        if (suffix == c) return ModelFile::companion_name(comp, "model.layers." + index + "." + f);
    }
    throw std::out_of_range("unknown Gemma 4 assistant tensor: " + canonical);
  };
}

// llama.cpp's names (its GGUF file).
Tables::NameFn gguf_names(int comp) {
  return [comp](const std::string& canonical) {
    for (const auto& [c, f] : kGgufTop)
      if (canonical == c) return ModelFile::companion_name(comp, f);
    return ModelFile::companion_name(comp, gguf_layer_name(canonical, kLayerPrefix));
  };
}

// transformers' config.json (Gemma4AssistantConfig, its text_config a Gemma4TextConfig).
Config dir_config(const json& sc, int comp) {
  const json& tc = sc.at("text_config");
  Config c;
  c.hidden = config_int(tc, "hidden_size");
  c.vocab = config_int(tc, "vocab_size");
  c.n_heads = config_int(tc, "num_attention_heads");
  const int inter = config_int(tc, "intermediate_size");
  c.window = config_int(tc, "sliding_window");
  c.backbone = config_int(sc, "backbone_hidden_size");
  c.eps = tc.at("rms_norm_eps").get<double>();
  const int layers = config_int(tc, "num_hidden_layers");
  if (tc.value("num_kv_shared_layers", 0) != layers)
    throw std::runtime_error("Gemma 4 assistant: a layer with K/V of its own (its layers read the target's)");
  if (tc.value("hidden_activation", "") != "gelu_pytorch_tanh" || tc.value("use_double_wide_mlp", false) ||
      tc.value("enable_moe_block", false) || tc.value("hidden_size_per_layer_input", 0) != 0 ||
      tc.value("attention_bias", false))
    throw std::runtime_error("Gemma 4 assistant: a layer of another kind than its dense ones (GELU, one MLP)");
  // Its rotary as transformers reads it (python/convert's _gemma4_rope reads a target's alike): without
  // rope_parameters Gemma4TextConfig's, its global layers' proportional rotary on a quarter of their heads; a global
  // rotary without partial_rotary_factor the config's own share, else the whole head (proportional rotary's 1.0).
  static const json kTransformersRope = {
      {"sliding_attention", {{"rope_type", "default"}, {"rope_theta", 10000.0}}},
      {"full_attention", {{"rope_type", "proportional"}, {"partial_rotary_factor", 0.25}, {"rope_theta", 1000000.0}}}};
  const json& rp = tc.value("rope_parameters", json()).is_null() ? kTransformersRope : tc.at("rope_parameters");
  auto kind = [&](const char* name) -> const json& {
    if (!rp.is_object() || !rp.contains(name) || !rp.at(name).is_object() || !rp.at(name).contains("rope_theta"))
      throw std::runtime_error(std::string("Gemma 4 assistant: rope_parameters without ") + name + "'s rope_theta");
    return rp.at(name);
  };
  const json& rs = kind("sliding_attention");
  const json& rf = kind("full_attention");
  if (rs.value("rope_type", "default") != "default" || rf.value("rope_type", "") != "proportional" ||
      rf.value("factor", 1.0) != 1.0)
    throw std::runtime_error("Gemma 4 assistant: a rotary its layers do not take");
  const json own = tc.value("partial_rotary_factor", json());  // null: none, as transformers takes it
  const double partial = rf.value("partial_rotary_factor", own.is_null() ? 1.0 : own.get<double>());
  const auto& types = tc.at("layer_types");
  if (!types.is_array() || int(types.size()) != layers)
    throw std::runtime_error("Gemma 4 assistant layer_types: not one a layer");
  // A layer's heads: a global one's global_head_dim and num_global_key_value_heads (as Google's configs give them),
  // or the layer's own entries in per_layer_config (as transformers writes them since)
  const json& plc = tc.value("per_layer_config", json::object());
  auto heads = [&](int i, bool sliding, const char* key, const char* global_key) {
    const json& l = plc.is_object() ? plc.value(std::to_string(i), json::object()) : json::object();
    if (l.is_object() && l.contains(key)) return config_int(l, key);
    if (!sliding && !tc.value(global_key, json()).is_null()) return config_int(tc, global_key);
    return config_int(tc, key);
  };
  for (int i = 0; i < layers; ++i) {
    Layer l;
    l.sliding = types[size_t(i)] == "sliding_attention";
    if (!l.sliding && types[size_t(i)] != "full_attention")
      throw std::runtime_error("Gemma 4 assistant layer type: sliding_attention or full_attention");
    l.head_dim = heads(i, l.sliding, "head_dim", "global_head_dim");
    l.n_kv = heads(i, l.sliding, "num_key_value_heads", "num_global_key_value_heads");
    l.rot_dim = l.sliding ? l.head_dim : 2 * int(partial * l.head_dim / 2);
    l.theta = (l.sliding ? rs : rf).at("rope_theta").get<double>();
    l.inter = inter;
    c.layers.push_back(l);
  }
  if (sc.value("use_ordered_embeddings", false)) {  // its clustered head: the tokens of its best clusters
    c.n_centroids = config_int(sc, "num_centroids");
    c.top_k = config_int(sc, "centroid_intermediate_top_k");
  }
  c.name = hf_names(comp);
  return c;
}

// llama.cpp's GGUF file (arch "gemma4-assistant"): its layers as the model's GGUF file says them.
Config gguf_config(const ModelFile& file, const json& h, int comp) {
  const GgufMeta m(h);
  Config c;
  c.hidden = m.count("embedding_length");
  c.n_heads = m.count("attention.head_count");
  const int inter = m.count("feed_forward_length");
  c.window = m.count("attention.sliding_window");
  c.backbone = m.count("embedding_length_out");
  c.eps = m.real_or("attention.layer_norm_rms_epsilon", 0);
  const int layers = m.count("block_count");
  if (m.count_or("attention.shared_kv_layers", 0, 0) != layers)
    throw std::runtime_error("Gemma 4 assistant: a layer with K/V of its own (its layers read the target's)");
  if (m.count_or("embedding_length_per_layer_input", 0, 0) != 0 || m.count_or("expert_count", 0, 0) != 0)
    throw std::runtime_error("Gemma 4 assistant: a layer of another kind than its dense ones (GELU, one MLP)");
  c.layers = gguf_layers(m, layers, file.tensor(ModelFile::companion_name(comp, "rope_freqs.weight")),
                         "Gemma 4 assistant");
  for (Layer& l : c.layers) l.inter = inter;
  const flyx_tensor_view* e = file.tensor(ModelFile::companion_name(comp, "token_embd.weight"));
  if (!e || e->ndim != 2) throw std::runtime_error("Gemma 4 assistant GGUF without its token_embd.weight");
  c.vocab = int(e->shape[0]);
  c.name = gguf_names(comp);
  return c;
}

bool is_gguf_assistant(const json& h) { return GgufMeta::is_header(h) && h.value("arch", "") == kGgufArch; }

// A layer's rotary in a message: "16 dims at theta 1000000".
std::string rotary(int rot_dim, double theta) {
  char s[64];
  std::snprintf(s, sizeof s, "%d dims at theta %.9g", rot_dim, theta);
  return s;
}

}  // namespace

bool is_assistant(const json& h, int target_hidden, int target_vocab) {
  if (is_gguf_assistant(h)) {
    const int backbone = GgufMeta(h).count_or("embedding_length_out", 0, 0);
    if (backbone != target_hidden)
      throw std::runtime_error("a Gemma 4 assistant made for a model of another width (" + std::to_string(backbone) +
                               "; this one: " + std::to_string(target_hidden) + ")");
    return true;  // its vocabulary: its head's rows (build_assistant)
  }
  if (!h.is_object() || h.value("kind", "") != "drafter" || !h.contains("draft") || !h["draft"].is_object() ||
      h["draft"].value("kind", "") != "gemma4_mtp")
    return false;
  const json& t = h["draft"].value("target", json::object());
  if (!t.is_object() || t.value("hidden", -1) != target_hidden || t.value("vocab", -1) != target_vocab)
    throw std::runtime_error("a Gemma 4 assistant made for a model of another width or vocabulary (" +
                             t.dump() + "; this one: hidden " + std::to_string(target_hidden) + ", vocab " +
                             std::to_string(target_vocab) + ")");
  return true;
}

int build_assistant(Tables& T, const ModelFile& file, int comp, const drafters::TargetSpec& target,
                    const AssistantTarget& t) {
  const json& h = file.header().at("companions").at(size_t(comp));
  const Config c =
      is_gguf_assistant(h) ? gguf_config(file, h, comp) : dir_config(file.companion(comp).directory_config, comp);
  const int H = c.hidden, V = c.vocab, layers = int(c.layers.size());
  if (c.backbone != target.hidden || V != target.vocab)
    throw std::runtime_error("Gemma 4 assistant: made for another model's width or vocabulary");
  if (layers < 1 || layers > kMaxLayers || H < 1 || H > kMaxWidth || c.n_heads < 1 || c.n_heads > kMaxHeads ||
      !(c.eps > 0))
    throw std::runtime_error("invalid Gemma 4 assistant configuration");
  // It reads its target's K/V no further back than they are kept.
  if (c.window < 2 || c.window > t.window)
    throw std::runtime_error("Gemma 4 assistant: a sliding window past its target's (" + std::to_string(c.window) +
                             " of " + std::to_string(t.window) + ")");

  const Tables::NameFn& n = c.name;
  const int first = int(T.blocks.size());
  for (int i = 0; i < layers; ++i) {
    const Layer& l = c.layers[size_t(i)];
    const std::string p = "draft.L" + std::to_string(i) + ".";
    if (l.inter < 1 || l.inter > kMaxWidth) throw std::runtime_error("invalid Gemma 4 assistant configuration");
    // it reads its target's K/V as the target wrote them: the same heads, its q turned as the target turned k
    const TargetKv& kv = l.sliding ? t.sliding : t.full;
    if (kv.state < 0 || l.head_dim != kv.head_dim || l.n_kv != kv.n_kv)
      throw std::runtime_error("Gemma 4 assistant: its layer " + std::to_string(i) + "'s K/V heads are not its "
                               "target's (" + std::to_string(l.n_kv) + " of " + std::to_string(l.head_dim) + ")");
    // the bases as float32, as a GGUF file holds them: a config.json's double beside one is the same base
    if (l.rot_dim != kv.rot_dim || float(l.theta) != float(kv.theta))
      throw std::runtime_error("Gemma 4 assistant: its layer " + std::to_string(i) + "'s rotary is not its target's (" +
                               rotary(l.rot_dim, l.theta) + "; the target's " + rotary(kv.rot_dim, kv.theta) + ")");
    if (attention_block(T, p, l, H, c.n_heads, c.window, c.eps, kv.state, n) != first + 2 * i)
      throw std::logic_error("Gemma 4 assistant: its blocks not in turn");
    const int mlp = mlp_block(T, p, H, l.inter, c.eps, n);
    end_dense_layer(T, mlp, p, H, c.eps, n);
  }
  flyx_block hb{};
  hb.kind = FLYX_BLOCK_HEAD;
  hb.head.hidden = H;
  hb.head.vocab = V;
  hb.head.norm = T.norm(n("draft.norm"), H, 0.0, c.eps);
  hb.head.w = T.weight(n("draft.head"), {V, H});
  const int head = T.block(hb);

  flyx_block b{};
  b.kind = FLYX_BLOCK_KV_SHARED_MTP;
  auto& g = b.kv_shared_mtp;
  g.hidden = H;
  g.target_hidden = target.hidden;
  g.vocab = V;
  g.embed = target.embed;
  g.pre_proj = T.weight(n("draft.pre_proj"), {H, 2 * target.hidden});
  g.post_proj = T.weight(n("draft.post_proj"), {target.hidden, H});
  g.first_layer = first;
  g.layers = layers;
  // Under draft_weights=auto an assistant 512 wide or narrower (E2B's and E4B's, 256) keeps its linears as stored:
  // they are a few MB, which NVFP4 makes no faster to read, and NVFP4 cost them 7-10% of their tokens a round
  // (GSM8K, RTX PRO 6000; tokens a round in NVFP4 against bf16: E2B 4.09 against 4.46, E4B 4.90 against 5.37,
  // and 4.05 against 4.33 beside E2B's Q4_K_M).  Wider ones accept as many in NVFP4 as vLLM's bf16 does: the
  // backend's choice.
  g.float_weights = H <= 512 ? FLYX_DRAFT_WEIGHTS_EXACT : FLYX_DRAFT_WEIGHTS_AUTO;
  g.head = head;
  g.target_head = target.head;
  g.centroids = g.token_order = -1;
  if (c.n_centroids > 0) {  // its clustered head: the tokens of its best clusters
    g.n_centroids = c.n_centroids;
    g.top_k = c.top_k;
    if (V % g.n_centroids || g.top_k < 1 || g.top_k > g.n_centroids)
      throw std::runtime_error("Gemma 4 assistant: clusters that do not split its vocabulary");
    g.centroids = T.weight(n("draft.centroids"), {g.n_centroids, H});
    g.token_order = T.weight(n("draft.token_order"), {V});
  }
  flyx_state ring{};
  ring.kind = FLYX_STATE_RING;
  ring.draft = 1;
  ring.width = target.hidden;
  g.ring = T.state(ring);
  return T.block(b);
}

}  // namespace flyx::models::gemma4
