// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/modelfile/lora_adapter.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <utility>

#include "core/modelfile/readers.h"

namespace flyx::modelfile {

namespace {

using json = nlohmann::json;

// "self_attn.q_proj" of a decoder layer -> "attn.q"; empty: flyx adapts none there.
std::string_view linear_of(std::string_view module) {
  static const std::map<std::string, std::string, std::less<>> linears = {
      {"self_attn.q_proj", "attn.q"},
      {"self_attn.k_proj", "attn.k"},
      {"self_attn.v_proj", "attn.v"},
      {"self_attn.o_proj", "attn.o"},
      {"self_attn.gate_proj", "attn.gate"},
      {"mlp.gate_proj", "mlp.gate"},
      {"mlp.up_proj", "mlp.up"},
      {"mlp.down_proj", "mlp.down"},
      {"linear_attn.in_proj_qkv", "gdn.qkv"},
      {"linear_attn.in_proj_z", "gdn.z"},
      {"linear_attn.in_proj_b", "gdn.b"},
      {"linear_attn.in_proj_a", "gdn.a"},
      {"linear_attn.out_proj", "gdn.out"},
      // Inkling-2's relative attention (flyx_rel_attn_block) and routed experts (flyx_moe_block).
      {"attn.wq_du", "rel.q"},
      {"attn.wk_dv", "rel.k"},
      {"attn.wv_dv", "rel.v"},
      {"attn.wo_ud", "rel.o"},
      {"attn.gate_attn", "rel.gate"},
      {"attn.wr_du", "rel.rel"},
      {"mlp.experts.w1", "moe.gate"},
      {"mlp.experts.w3", "moe.up"},
      {"mlp.experts.w2", "moe.down"}};
  const auto it = linears.find(module);
  return it == linears.end() ? std::string_view() : std::string_view(it->second);
}

// What a name that is no decoder layer's linear nor the head is.
const char* other_part(const std::string& name) {
  static constexpr std::pair<const char*, const char*> kParts[] = {{"lora_magnitude_vector", "a DoRA magnitude"},
                                                                   {"lora_embedding_", "an embedding's adapter"},
                                                                   {"visual", "a vision tower's adapter"},
                                                                   {"vision", "a vision tower's adapter"},
                                                                   {"embed_tokens", "the embedding's adapter"}};
  for (const auto& [part, what] : kParts)
    if (name.find(part) != std::string::npos) return what;
  return "not a decoder layer's or the head's LoRA";
}

}  // namespace

bool usable_scale(double scale) { return std::isfinite(float(scale)) && float(scale) != 0.f; }

AdaptedLinear adapted_linear(std::string_view module, const std::string& name) {
  if (name.size() > 256)  // longer than any model's: the longest named in lora_adapter.h has 85 bytes as a tensor's
    throw std::runtime_error("a name of " + std::to_string(name.size()) + " bytes, not a decoder layer's LoRA");
  for (const std::string_view prefix : {"base_model.model.", "model.", "language_model.", "model."})
    if (module.starts_with(prefix)) module.remove_prefix(prefix.size());
  if (module == "lm_head") return {-1, "head"};
  constexpr std::string_view kLayers = "layers.";
  const std::string_view rest = module.starts_with(kLayers) ? module.substr(kLayers.size()) : std::string_view();
  const std::string_view layer = rest.substr(0, rest.find_first_not_of("0123456789"));
  if (layer.empty() || layer.size() + 1 >= rest.size() || rest[layer.size()] != '.')
    throw std::runtime_error(other_part(name));
  const std::string_view of_layer = rest.substr(layer.size() + 1);
  const std::string_view linear = linear_of(of_layer);
  if (linear.empty())
    throw std::runtime_error("an adapter on " + std::string(of_layer) + ", a linear flyx does not adapt");
  if (layer.size() > 5) throw std::runtime_error("a layer past any model's");
  return {std::stoi(std::string(layer)), std::string(linear)};
}

void AdaptedLinears::add(const AdaptedLinear& at, const Module& m) {
  const int rank = m.rank + m.rank8;
  min_rank = modules.empty() ? rank : std::min(min_rank, rank);
  max_rank = std::max(max_rank, rank);
  layers = std::max(layers, at.layer + 1);
  kinds.insert(at.linear);
  modules.emplace(at.place(), m);
}

void AdaptedLinears::describe(json lora, bool each, json source, ModelFile::Contents* out) const {
  lora["layout"] = "hf";
  lora["layers"] = layers;
  lora["linears"] = kinds;
  if (each) {
    json& of = lora["modules"] = json::object();
    for (const auto& [place, m] : modules)
      of["target." + place] = {{"rank", m.rank}, {"rank8", m.rank8}, {"scale", m.scale}};
    lora["min_rank"] = min_rank;
    lora["max_rank"] = max_rank;
  }
  out->arch = "lora";
  out->header = {{"arch", "lora"}, {"kind", "lora"}, {"lora", std::move(lora)}, {"source", std::move(source)}};
}

std::string dtype_name(const json& entry) {
  const auto it = entry.is_object() ? entry.find("dtype") : entry.end();
  if (it == entry.end() || !it->is_string()) throw std::runtime_error("tensor entry missing string dtype");
  return it->get<std::string>();
}

std::vector<int64_t> tensor_shape(const json& entry) {
  std::vector<int64_t> shape;
  std::string why;
  if (!read_safetensors_shape(entry, &shape, &why)) throw std::runtime_error(why);
  return shape;
}

std::string shown(const std::string& s) {
  if (s.size() <= 120) return s;
  size_t n = 117;
  while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;
  return s.substr(0, n) + "...";
}

std::string shown(const std::vector<int64_t>& shape) {
  std::string s;
  for (size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "[") + std::to_string(shape[i]);
  return s + "]";
}

}  // namespace flyx::modelfile
