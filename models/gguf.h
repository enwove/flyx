// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A GGUF file as an architecture's model reads it: the
// reader (core/modelfile) hands over the file's metadata and its tensors
// under their GGUF names; the keys of an architecture and what its GGUF
// layout means are read here and in models/<arch>.  A key that is missing or
// of the wrong kind throws; open() turns that into "bad model file".
#pragma once

#include <climits>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "core/modelfile/modelfile.h"

namespace flyx::models {

// Validated PrismML Hadamard rotation specification (prism.hadamard.* GGUF metadata).
struct PrismHadamard {
  bool active = false;
  int version = 0;         // 1 or 2
  int block_size = 0;      // power of 2 in [2, 4096]
  bool explicit_signs = false;
  bool gdn_v_grouped = false;
  bool tied_output = false;
  std::map<int, std::vector<int8_t>> signs_by_width;  // K -> [K] values in {-1, +1}
  std::set<std::string> weight_names;
  std::set<std::string> inverse_weight_names;
};

class GgufMeta {
 public:
  static bool is(const ModelFile& file) { return is_header(file.header()); }
  // Checks whether a GGUF header or any companion carries prism.hadamard.* metadata that this loader refuses.
  // When `allow_main` is true, the primary file's prism.hadamard.* keys are left for parse_hadamard() to validate
  // and wire into the model; companions with prism.hadamard.* are always refused.
  static std::string rotated_basis(const nlohmann::json& header, bool allow_main = false) {
    auto rotated = [](const nlohmann::json& h) -> std::string {
      if (is_header(h) && h["gguf"].is_object())
        for (const auto& [key, value] : h["gguf"].items())
          if (key.starts_with("prism.hadamard."))
            return "GGUF weights in a Hadamard-rotated basis (" + key + ", PrismML's) are not supported";
      return "";
    };
    std::string why = allow_main ? std::string() : rotated(header);
    const auto companions = header.is_object() ? header.find("companions") : header.end();
    if (why.empty() && companions != header.end() && companions->is_array())
      for (size_t i = 0; i < companions->size() && why.empty(); ++i)
        if (why = rotated((*companions)[i]); !why.empty()) why = "companion " + std::to_string(i + 1) + ": " + why;
    return why;
  }

  // Parses and strictly validates prism.hadamard.* metadata on the primary GGUF file.
  // Returns active == false when no prism.hadamard.* key is present; throws on any unknown key or invalid parameter.
  static PrismHadamard parse_hadamard(const nlohmann::json& header) {
    PrismHadamard out{};
    if (!is_header(header) || !header["gguf"].is_object()) return out;
    const auto& g = header["gguf"];

    auto fail = [](const std::string& msg) -> void {
      throw std::runtime_error("GGUF weights in a Hadamard-rotated basis: " + msg);
    };
    static const std::set<std::string_view> kKnownKeys = {
        "prism.hadamard.version",
        "prism.hadamard.block_size",
        "prism.hadamard.transform",
        "prism.hadamard.axis",
        "prism.hadamard.sign_mode",
        "prism.hadamard.sign_widths",
        "prism.hadamard.sign_values",
        "prism.hadamard.weight_names",
        "prism.hadamard.inverse_weight_names",
        "prism.hadamard.gdn_v_grouped",
        "prism.hadamard.tied_output",
    };

    bool any = false;
    for (const auto& [key, value] : g.items()) {
      if (!key.starts_with("prism.hadamard.")) continue;
      any = true;
      if (!kKnownKeys.count(key)) fail("unsupported metadata key " + key);
    }
    if (!any) return out;
    out.active = true;

    auto req_int = [&](const char* key, int64_t lo, int64_t hi) -> int {
      if (!g.contains(key)) fail(std::string("missing required key ") + key);
      const auto& v = g.at(key);
      if (!v.is_number_integer() || (v.is_number_unsigned() && v.get<uint64_t>() > uint64_t(hi)))
        fail(std::string(key) + ": expected an integer in range");
      const int64_t n = v.get<int64_t>();
      if (n < lo || n > hi) fail(std::string(key) + ": value " + std::to_string(n) + " out of range");
      return int(n);
    };
    auto req_str = [&](const char* key) -> std::string {
      if (!g.contains(key)) fail(std::string("missing required key ") + key);
      const auto& v = g.at(key);
      if (!v.is_string()) fail(std::string(key) + ": expected a string");
      return v.get<std::string>();
    };
    auto opt_bool = [&](const char* key, bool fallback) -> bool {
      if (!g.contains(key)) return fallback;
      const auto& v = g.at(key);
      if (!v.is_boolean()) fail(std::string(key) + ": expected a boolean");
      return v.get<bool>();
    };

    out.version = req_int("prism.hadamard.version", 1, 2);
    out.block_size = req_int("prism.hadamard.block_size", 2, 4096);
    if ((out.block_size & (out.block_size - 1)) != 0)
      fail("prism.hadamard.block_size: " + std::to_string(out.block_size) + " is not a power of two");

    const std::string transform = req_str("prism.hadamard.transform");
    if (transform != "normalized-sylvester-walsh-hadamard")
      fail("prism.hadamard.transform: unsupported transform '" + transform + "'");

    const std::string axis = req_str("prism.hadamard.axis");
    if (axis != "input-last-dimension") fail("prism.hadamard.axis: unsupported axis '" + axis + "'");

    const std::string sign_mode = req_str("prism.hadamard.sign_mode");
    if (sign_mode != "explicit" && sign_mode != "identity")
      fail("prism.hadamard.sign_mode: unsupported mode '" + sign_mode + "'");
    out.explicit_signs = (sign_mode == "explicit");

    out.gdn_v_grouped = opt_bool("prism.hadamard.gdn_v_grouped", false);
    out.tied_output = opt_bool("prism.hadamard.tied_output", false);
    if (out.version == 1 && out.tied_output)
      fail("prism.hadamard.tied_output requires prism.hadamard.version = 2");
    if (out.version == 2 && !out.tied_output)
      fail("prism.hadamard.version = 2 requires prism.hadamard.tied_output = true");

    if (out.explicit_signs) {
      if (!g.contains("prism.hadamard.sign_widths") || !g.at("prism.hadamard.sign_widths").is_array())
        fail("prism.hadamard.sign_widths: required array for sign_mode = 'explicit'");
      if (!g.contains("prism.hadamard.sign_values") || !g.at("prism.hadamard.sign_values").is_array())
        fail("prism.hadamard.sign_values: required array for sign_mode = 'explicit'");
      const auto& widths = g.at("prism.hadamard.sign_widths");
      const auto& values = g.at("prism.hadamard.sign_values");
      if (widths.empty()) fail("prism.hadamard.sign_widths: must not be empty for sign_mode = 'explicit'");
      std::vector<int> wlist;
      wlist.reserve(widths.size());
      uint64_t total = 0;
      for (const auto& wv : widths) {
        if (!wv.is_number_integer() || (wv.is_number_unsigned() && wv.get<uint64_t>() > uint64_t(1 << 20)))
          fail("prism.hadamard.sign_widths: width is not an integer in range");
        const int64_t w = wv.get<int64_t>();
        if (w <= 0 || w > (1 << 20) || (w % out.block_size) != 0)
          fail("prism.hadamard.sign_widths: width " + std::to_string(w) +
               " must be positive and divisible by block_size");
        if (out.signs_by_width.count(int(w)))
          fail("prism.hadamard.sign_widths: duplicate width " + std::to_string(w));
        out.signs_by_width[int(w)] = {};
        wlist.push_back(int(w));
        total += uint64_t(w);
      }
      if (values.size() != total)
        fail("prism.hadamard.sign_values: length " + std::to_string(values.size()) +
             " does not match sum of sign_widths (" + std::to_string(total) + ")");
      size_t off = 0;
      for (int w : wlist) {
        auto& vec = out.signs_by_width[w];
        vec.resize(size_t(w));
        for (int i = 0; i < w; ++i) {
          const auto& sv = values[off++];
          if (!sv.is_number_integer()) fail("prism.hadamard.sign_values: non-integer sign value");
          const int64_t s = sv.get<int64_t>();
          if (s != -1 && s != 1)
            fail("prism.hadamard.sign_values: sign value " + std::to_string(s) + " must be -1 or +1");
          vec[size_t(i)] = int8_t(s);
        }
      }
    } else {
      for (const char* k : {"prism.hadamard.sign_widths", "prism.hadamard.sign_values"})
        if (g.contains(k) && (!g.at(k).is_array() || !g.at(k).empty()))
          fail(std::string(k) + ": non-empty sign arrays are only valid with sign_mode = 'explicit'");
    }

    auto read_name_set = [&](const char* key, bool required, std::set<std::string>* dst) {
      if (!g.contains(key)) {
        if (required) fail(std::string("missing required key ") + key);
        return;
      }
      const auto& arr = g.at(key);
      if (!arr.is_array()) fail(std::string(key) + ": expected an array of tensor names");
      for (const auto& el : arr) {
        if (!el.is_string() || el.get<std::string>().empty())
          fail(std::string(key) + ": expected non-empty string tensor names");
        const std::string name = el.get<std::string>();
        if (!dst->insert(name).second) fail(std::string(key) + ": duplicate tensor name '" + name + "'");
      }
    };

    read_name_set("prism.hadamard.weight_names", /*required=*/true, &out.weight_names);
    read_name_set("prism.hadamard.inverse_weight_names", /*required=*/false, &out.inverse_weight_names);

    if (out.weight_names.empty() && out.inverse_weight_names.empty())
      fail("prism.hadamard.weight_names and inverse_weight_names are both empty");
    if (out.weight_names.count("token_embd.weight"))
      fail("token_embd.weight belongs in prism.hadamard.inverse_weight_names, not weight_names");
    for (const auto& name : out.inverse_weight_names) {
      if (out.weight_names.count(name))
        fail("tensor '" + name + "' appears in both weight_names and inverse_weight_names");
      if (name != "token_embd.weight")
        fail("prism.hadamard.inverse_weight_names: unsupported tensor '" + name +
             "' (only token_embd.weight is supported)");
    }
    return out;
  }

  static bool is_header(const nlohmann::json& h) {
    return h.is_object() && h.contains("source") && h["source"].is_object() &&
           h["source"].value("format", "") == "gguf" && h.contains("gguf") && h.contains("arch");
  }
  // Keys are given without the architecture's prefix ("attention.head_count").
  explicit GgufMeta(const ModelFile& file) : meta_(file.header().at("gguf")), prefix_(file.arch() + ".") {}
  // A header of a GGUF file (ModelFile::header(), or one of its "companions").
  explicit GgufMeta(const nlohmann::json& header)
      : meta_(header.at("gguf")), prefix_(header.at("arch").get<std::string>() + ".") {}

  bool has(const std::string& key) const { return meta_.contains(prefix_ + key); }
  // An integer of at least `minimum`.
  int count(const std::string& key, int minimum = 1) const {
    const auto& v = at(key);
    if (!v.is_number_integer() || (v.is_number_unsigned() && v.get<uint64_t>() > uint64_t(INT_MAX)))
      throw std::runtime_error("GGUF " + prefix_ + key + ": not an integer in range");
    const int64_t n = v.get<int64_t>();
    if (n < minimum || n > INT_MAX) throw std::runtime_error("GGUF " + prefix_ + key + ": out of range");
    return int(n);
  }
  int count_or(const std::string& key, int fallback, int minimum = 1) const {
    return has(key) ? count(key, minimum) : fallback;
  }
  // A positive number.
  double real_or(const std::string& key, double fallback) const {
    if (!has(key)) return fallback;
    const auto& v = at(key);
    if (!v.is_number() || !(v.get<double>() > 0)) throw std::runtime_error("GGUF " + prefix_ + key + ": not a positive number");
    return v.get<double>();
  }
  std::string text_or(const std::string& key, const std::string& fallback) const {
    return has(key) && at(key).is_string() ? at(key).get<std::string>() : fallback;
  }
  const nlohmann::json& at(const std::string& key) const {
    if (!has(key)) throw std::runtime_error("GGUF without " + prefix_ + key);
    return meta_.at(prefix_ + key);
  }

  // What the dense decoders here do not implement: scaled rotary, sliding
  // windows, another activation, scaled embeddings or logits, experts.
  void expect_plain_decoder() const {
    if (text_or("rope.scaling.type", "none") != "none" || real_or("rope.scaling.factor", 1) != 1)
      throw std::runtime_error("GGUF rotary scaling is not supported");
    if (count_or("attention.sliding_window", 0, 0) != 0) throw std::runtime_error("GGUF sliding-window attention is not supported");
    if (text_or("hidden_activation", "silu") != "silu") throw std::runtime_error("GGUF activation is not SiLU");
    for (const char* key : {"embedding_scale", "residual_scale", "logit_scale"})
      if (real_or(key, 1) != 1) throw std::runtime_error(std::string("GGUF ") + key + " is not supported");
    if (count_or("expert_count", 0, 0) != 0) throw std::runtime_error("GGUF mixture-of-experts models are not supported");
  }

 private:
  const nlohmann::json& meta_;
  std::string prefix_;
};

// Common dense-decoder metadata shared by Qwen3 and Qwen3.5 GGUF files.
struct GgufDecoderBase {
  int hidden = 0, blocks = 0, vocab = 0, inter = 0, n_heads = 0, n_kv = 0, head_dim = 0, rot_dim = 0;
  double theta = 0, eps = 0;
  int trained_ctx = 0;
};

inline GgufDecoderBase read_gguf_decoder_base(const ModelFile& file, bool allow_partial_rotary) {
  const GgufMeta m(file);
  m.expect_plain_decoder();
  GgufDecoderBase f{};
  const auto* embed = file.tensor("token_embd.weight");
  if (!embed || embed->ndim != 2) throw std::runtime_error("GGUF without a token_embd.weight matrix");
  f.vocab = int(embed->shape[0]);
  f.hidden = m.count("embedding_length");
  f.blocks = m.count("block_count");
  f.inter = m.count("feed_forward_length");
  f.n_heads = m.count("attention.head_count");
  f.n_kv = m.count("attention.head_count_kv");
  if (!m.has("attention.key_length") && f.hidden % f.n_heads)
    throw std::runtime_error("GGUF hidden size is not a whole number of heads");
  f.head_dim = m.count_or("attention.key_length", f.hidden / f.n_heads);
  if (m.count_or("attention.value_length", f.head_dim) != f.head_dim)
    throw std::runtime_error("GGUF attention key and value lengths differ");
  f.rot_dim = m.count_or("rope.dimension_count", f.head_dim);
  if (!allow_partial_rotary && f.rot_dim != f.head_dim)
    throw std::runtime_error("GGUF rotary dimension is not the head's");
  f.theta = m.real_or("rope.freq_base", 10000.0);
  f.eps = m.real_or("attention.layer_norm_rms_epsilon", 1e-6);
  f.trained_ctx = m.count_or("context_length", 0, 0);
  return f;
}

// Top-level and standard dense-layer GGUF tensor names (from python/convert's canonical names).
// `post_norm_name` varies by architecture ("ffn_norm.weight" in Qwen3 vs "post_attention_norm.weight" in Qwen3.5).
inline const char* gguf_top_name(std::string_view name) {
  if (name == "target.embed") return "token_embd.weight";
  if (name == "target.lm_head") return "output.weight";
  if (name == "target.norm") return "output_norm.weight";
  return nullptr;
}

inline const char* gguf_dense_layer_name(std::string_view suffix, const char* post_norm_name) {
  if (suffix == "in_norm") return "attn_norm.weight";
  if (suffix == "post_norm") return post_norm_name;
  if (suffix == "mlp.gate") return "ffn_gate.weight";
  if (suffix == "mlp.up") return "ffn_up.weight";
  if (suffix == "mlp.down") return "ffn_down.weight";
  if (suffix == "attn.q") return "attn_q.weight";
  if (suffix == "attn.k") return "attn_k.weight";
  if (suffix == "attn.v") return "attn_v.weight";
  if (suffix == "attn.o") return "attn_output.weight";
  if (suffix == "attn.q_norm") return "attn_q_norm.weight";
  if (suffix == "attn.k_norm") return "attn_k_norm.weight";
  return nullptr;
}

}  // namespace flyx::models
