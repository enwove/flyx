// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A Gemma 4 layer as the model (gemma4.cpp) and its assistant (assistant.cpp) both read and build it: what a GGUF file
// says of its layers (llama.cpp's keys, the model's file and the assistant's alike), a layer's tensors' names in one,
// and the layer's attention and MLP blocks.
#pragma once

#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "models/gguf.h"
#include "models/model.h"

namespace flyx::models::gemma4 {

// A layer as its file says it.
struct Layer {
  bool sliding = false;
  int n_kv = 0, head_dim = 0, rot_dim = 0, inter = 0;
  double theta = 0;
  bool v_from_k = false;
  bool moe = false;    // experts beside its MLP
  int kv_source = -1;  // a layer reading another's K/V: that layer (E2B, E4B)
};

// A per-layer key: one value for every layer, or an array of `layers` integers.  `what` names the file in messages.
inline std::vector<int> per_layer(const GgufMeta& m, const std::string& key, int layers, const std::string& what) {
  const auto& v = m.at(key);
  if (v.is_number_integer()) return std::vector<int>(size_t(layers), m.count(key));
  if (!v.is_array() || v.size() != size_t(layers))
    throw std::runtime_error(what + " GGUF " + key + ": not one value or one per layer");
  std::vector<int> out;
  for (const auto& e : v) {
    if (!e.is_number_integer() || e.get<int64_t>() < 1 || e.get<int64_t>() > kMaxWidth)
      throw std::runtime_error(what + " GGUF " + key + ": a value out of range");
    out.push_back(e.get<int>());
  }
  return out;
}

// The global layers' rotary dims from rope_freqs.weight: llama.cpp's factors over the head's pairs, 1 for each of the
// first that turn and 1e30 (a frequency of nothing) for the rest.
inline int proportional_rot_dim(const flyx_tensor_view* rope_freqs, int head_dim, const std::string& what) {
  const flyx_tensor_view* t = rope_freqs;
  if (!t || t->dtype != FLYX_DT_F32 || t->ndim != 1 || t->shape[0] != head_dim / 2 || !t->data)
    throw std::runtime_error(what + " GGUF without a rope_freqs.weight of the global head's pairs (float32)");
  const float* f = static_cast<const float*>(t->data);
  int turned = 0;
  while (turned < head_dim / 2 && f[turned] == 1.f) ++turned;
  for (int i = turned; i < head_dim / 2; ++i)
    if (!(f[i] >= 1e29f))
      throw std::runtime_error(what + " GGUF rope_freqs.weight: factors other than proportional rotary's");
  if (turned == 0) throw std::runtime_error(what + " GGUF rope_freqs.weight: no pair turns");
  return 2 * turned;
}

// What a GGUF file (convert_hf_to_gguf's Gemma4Model or Gemma4AssistantModel) says of each of its `layers` layers:
// sliding or not (attention.sliding_window_pattern), its K/V heads (attention.head_count_kv), and its kind's head
// width, rotary and theta: a sliding layer turns its whole head, a global one the pairs rope_freqs.weight turns.
inline std::vector<Layer> gguf_layers(const GgufMeta& m, int layers, const flyx_tensor_view* rope_freqs,
                                      const std::string& what) {
  const int hd_full = m.count("attention.key_length"), hd_swa = m.count("attention.key_length_swa");
  if (m.count("attention.value_length") != hd_full || m.count("attention.value_length_swa") != hd_swa)
    throw std::runtime_error(what + " attention key and value lengths differ");
  if (m.count_or("rope.dimension_count_swa", hd_swa) != hd_swa)
    throw std::runtime_error(what + " sliding layers rotating part of the head");
  if (m.count_or("rope.dimension_count", hd_full) != hd_full)
    throw std::runtime_error(what + " global layers' rotary not over the head (llama.cpp's proportional layout)");
  const int rot_full = proportional_rot_dim(rope_freqs, hd_full, what);
  const double theta = m.real_or("rope.freq_base", 0), theta_swa = m.real_or("rope.freq_base_swa", 0);
  if (!(theta > 0) || !(theta_swa > 0))
    throw std::runtime_error(what + " GGUF without its rotary's bases (rope.freq_base, rope.freq_base_swa)");
  const auto& pattern = m.at("attention.sliding_window_pattern");
  if (!pattern.is_array() || pattern.size() != size_t(layers))
    throw std::runtime_error(what + " GGUF attention.sliding_window_pattern: not one flag per layer");
  const std::vector<int> n_kv = per_layer(m, "attention.head_count_kv", layers, what);
  std::vector<Layer> out;
  for (int i = 0; i < layers; ++i) {
    if (!pattern[size_t(i)].is_boolean())
      throw std::runtime_error(what + " GGUF attention.sliding_window_pattern: not one flag per layer");
    Layer l;
    l.sliding = pattern[size_t(i)].get<bool>();
    l.n_kv = n_kv[size_t(i)];
    l.head_dim = l.sliding ? hd_swa : hd_full;
    l.rot_dim = l.sliding ? hd_swa : rot_full;
    l.theta = l.sliding ? theta_swa : theta;
    out.push_back(l);
  }
  return out;
}

// A layer's tensor's GGUF name from the canonical name the Tables builders ask for: `prefix`, the layer's index and
// its own ("target.L3.attn.post_norm": "blk.3.post_attention_norm.weight"; the assistant's prefix is "draft.L").
inline std::string gguf_layer_name(const std::string& name, std::string_view prefix) {
  const size_t dot = name.find('.', prefix.size());
  if (name.compare(0, prefix.size(), prefix) != 0 || dot == std::string::npos)
    throw std::out_of_range("unknown Gemma 4 GGUF tensor: " + name);
  const std::string layer = "blk." + name.substr(prefix.size(), dot - prefix.size()) + ".";
  const std::string_view suffix = std::string_view(name).substr(dot + 1);
  if (suffix == "attn.post_norm") return layer + "post_attention_norm.weight";
  if (suffix == "mlp.post_norm") return layer + "post_ffw_norm.weight";
  if (suffix == "layer_scalar") return layer + "layer_output_scale.weight";
  if (suffix == "per_layer.gate") return layer + "inp_gate.weight";
  if (suffix == "per_layer.proj") return layer + "proj.weight";
  if (suffix == "per_layer.post_norm") return layer + "post_norm.weight";
  // a layer with experts: the dense MLP's norm after it, the experts' and the router's tensors
  static const std::pair<std::string_view, const char*> kMoe[] = {
      {"mlp.post_norm_1", "post_ffw_norm_1.weight"},  {"moe.norm", "pre_ffw_norm_2.weight"},
      {"moe.post_norm", "post_ffw_norm_2.weight"},    {"moe.router", "ffn_gate_inp.weight"},
      {"moe.router_in", "ffn_gate_inp.scale"},        {"moe.expert_scale", "ffn_down_exps.scale"},
      {"moe.gate_up", "ffn_gate_up_exps.weight"},     {"moe.gate", "ffn_gate_exps.weight"},
      {"moe.up", "ffn_up_exps.weight"},               {"moe.down", "ffn_down_exps.weight"},
  };
  for (const auto& [c, f] : kMoe)
    if (suffix == c) return layer + f;
  // "post_norm" is the MLP's own norm before it (Hugging Face's pre_feedforward_layernorm)
  if (const char* mapped = gguf_dense_layer_name(suffix, "ffn_norm.weight")) return layer + mapped;
  throw std::out_of_range("unknown Gemma 4 GGUF tensor: " + name);
}

// Layer p's attention (Hugging Face's Gemma4TextAttention): a sliding layer's over its last `window` positions, a
// global one's over all of them with proportional rotary; q.k unscaled; its output normed before the residual add.
// kv_from >= 0: the K/V state it reads, another layer's, which writes it (q and o its only projections); else its
// own, v normed without a weight (k's projection for v where l.v_from_k).
inline int attention_block(Tables& T, const std::string& p, const Layer& l, int hidden, int n_heads, int window,
                           double eps, int kv_from, const Tables::NameFn& n) {
  AttnBlockSpec a{hidden, n_heads, l.n_kv, l.head_dim, l.rot_dim, FLYX_GATE_NONE, l.theta, 0.0, eps};
  a.window = l.sliding ? window : 0;
  if (!l.sliding) a.rope_kind = FLYX_ROPE_PROPORTIONAL;
  a.scale = 1.f;
  a.v_from_k = l.v_from_k;
  a.post_norm = true;
  a.v_norm = kv_from < 0;
  a.kv_from = kv_from;
  return T.attn_block(p, a, n);
}

// Layer p's MLP (Hugging Face's Gemma4TextMLP): GELU (tanh), between its norm before it and a norm after it that
// the layer names (end_dense_layer's, or "mlp.post_norm_1" where experts sit beside the MLP).
inline int mlp_block(Tables& T, const std::string& p, int hidden, int inter, double eps, const Tables::NameFn& n) {
  const int b = T.mlp_block(p, hidden, inter, 0.0, eps, n);
  flyx_mlp_block& f = T.at(b).mlp;
  f.act = FLYX_MOE_GELU_TANH;
  f.has_post_norm = 1;
  return b;
}

// The end of a layer without experts, in its MLP's block `mlp`: the norm after the MLP and the layer's scalar.  (A
// layer with experts ends in its MoE block.)
inline void end_dense_layer(Tables& T, int mlp, const std::string& p, int hidden, double eps,
                            const Tables::NameFn& n) {
  flyx_mlp_block& f = T.at(mlp).mlp;
  f.post_norm = T.norm(n(p + "mlp.post_norm"), hidden, 0.0, eps);
  f.has_out_scale = 1;
  f.out_scale = T.weight(n(p + "layer_scalar"), {1});
}

}  // namespace flyx::models::gemma4
