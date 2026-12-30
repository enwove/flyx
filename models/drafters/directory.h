// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A block drafter as its authors publish it (its config.json, its tensors under its own names), from its directory or
// from a .flyx file that keeps both (ModelFile::Contents::directory_config): read into the canonical description
// the drafters' parsers take, the same a .flyx file's "draft" section and "draft.*" tensors may hold.  These readers
// are the only ones of the published forms: what they do not read is refused here, when the drafter is chosen.
#pragma once
#include <algorithm>
#include <map>
#include <stdexcept>
#include "core/modelfile/modelfile.h"

namespace flyx::models::drafters {

struct DirectoryDraft {
  nlohmann::json config;
  std::map<std::string, flyx_tensor_view> tensors;
  void add(const std::string& suffix, flyx_tensor_view view) {
    if (!tensors.emplace("draft." + suffix, view).second) throw std::runtime_error("duplicate draft tensor " + suffix);
  }
  void require(const std::string& suffix) const {
    if (!tensors.count("draft." + suffix)) throw std::runtime_error("missing draft tensor " + suffix);
  }
};

DirectoryDraft directory_draft(const ModelFile::Contents& raw);
DirectoryDraft dflash_directory(const ModelFile::Contents& raw);
DirectoryDraft dspine_directory(const ModelFile::Contents& raw);
DirectoryDraft eagle4_directory(const ModelFile::Contents& raw);

inline bool falsy(const nlohmann::json& v) {
  return v.is_null() || (v.is_boolean() && !v.get<bool>()) || (v.is_number() && v.get<double>() == 0) ||
         (v.is_string() && v.get<std::string>().empty()) || (v.is_array() && v.empty()) ||
         (v.is_object() && v.empty());
}

// A config's integer (a boolean or a fraction is none), its key named where it is not one.
inline int64_t whole(const nlohmann::json& j, const char* key) {
  const nlohmann::json v = j.value(key, nlohmann::json());
  if (!v.is_number_integer()) throw std::runtime_error(std::string("draft ") + key + " " + v.dump() + " (an integer)");
  return v.get<int64_t>();
}

// A config's list of target layers.
inline std::vector<int64_t> layer_ids(const nlohmann::json& j, const char* key) {
  const nlohmann::json v = j.value(key, nlohmann::json());
  if (!v.is_array() || !std::all_of(v.begin(), v.end(), [](const auto& i) { return i.is_number_integer(); }))
    throw std::runtime_error(std::string("draft ") + key + " " + v.dump() + " (a list of layers)");
  return v.get<std::vector<int64_t>>();
}

// Whether every layer type of a config is `type` (true where it gives none).
inline bool all_layers(const nlohmann::json& types, const char* type) {
  return std::all_of(types.begin(), types.end(), [&](const auto& t) { return t == type; });
}

// A transformers layer config's fields every block drafter's canonical config has: width, layers, heads, head width,
// MLP width, norm epsilon, rope theta.
inline nlohmann::json layer_fields(const nlohmann::json& tl) {
  using nlohmann::json;
  const int64_t layers = whole(tl, "num_hidden_layers");
  if (layers <= 0 || layers > 1024) throw std::runtime_error("draft num_hidden_layers out of range");
  const int64_t hidden = whole(tl, "hidden_size"), n_heads = whole(tl, "num_attention_heads");
  if (hidden <= 0 || n_heads <= 0) throw std::runtime_error("draft hidden_size and num_attention_heads must be positive");
  const int64_t hd = falsy(tl.value("head_dim", json())) ? hidden / n_heads : whole(tl, "head_dim");
  if (hd <= 0) throw std::runtime_error("draft head_dim must be positive");
  json rp = tl.value("rope_parameters", json());
  if (rp.is_null() || rp.empty()) rp = tl.value("rope_scaling", json());
  double theta = 10000.0;
  if (rp.is_object() && rp.contains("rope_theta") && rp["rope_theta"].is_number()) theta = rp["rope_theta"].get<double>();
  else if (tl.contains("rope_theta") && tl["rope_theta"].is_number()) theta = tl["rope_theta"].get<double>();
  return {{"hidden", hidden},      {"layers", layers},     {"n_heads", n_heads},
          {"n_kv", whole(tl, "num_key_value_heads")},      {"head_dim", hd},
          {"inter", whole(tl, "intermediate_size")},       {"eps", tl.at("rms_norm_eps")},
          {"rope_theta", theta}};
}

inline std::string inner_name(const std::string& name) { return name.rfind("model.", 0) == 0 ? name.substr(6) : name; }

bool canonical_layer_tensor(const std::string& name, std::string* out, bool layers_only);
inline void require_layer(const DirectoryDraft& draft, const std::string& prefix) {
  for (const char* n : {"in_norm", "post_norm", "attn.q", "attn.k", "attn.v", "attn.o", "attn.q_norm",
                        "attn.k_norm", "mlp.gate", "mlp.up", "mlp.down"})
    draft.require(prefix + n);
}

}  // namespace flyx::models::drafters
