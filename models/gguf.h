// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A GGUF file as an architecture's model reads it: the
// reader (core/modelfile) hands over the file's metadata and its tensors
// under their GGUF names; the keys of an architecture and what its GGUF
// layout means are read here and in models/<arch>.  A key that is missing or
// of the wrong kind throws; open() turns that into "bad model file".
#pragma once

#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "core/modelfile/modelfile.h"

namespace flyx::models {

class GgufMeta {
 public:
  static bool is(const ModelFile& file) { return is_header(file.header()); }
  // A model file whose weights, or one of its companions' (a drafter, a projector), are stored in another basis
  // than the one its model computes in, which no reader here undoes: PrismML's Hadamard-rotated weights
  // (prism.hadamard.*, the Bonsai models), whose inputs are to be rotated before each matrix.  Read as plain
  // weights they run to a fluent stream of wrong tokens.  The reason, naming the file and the key, or "".
  static std::string rotated_basis(const nlohmann::json& header) {
    auto rotated = [](const nlohmann::json& h) -> std::string {
      if (is_header(h) && h["gguf"].is_object())
        for (const auto& [key, value] : h["gguf"].items())
          if (key.starts_with("prism.hadamard."))
            return "GGUF weights in a Hadamard-rotated basis (" + key + ", PrismML's) are not supported";
      return "";
    };
    std::string why = rotated(header);
    const auto companions = header.is_object() ? header.find("companions") : header.end();
    if (why.empty() && companions != header.end() && companions->is_array())
      for (size_t i = 0; i < companions->size() && why.empty(); ++i)
        if (why = rotated((*companions)[i]); !why.empty()) why = "companion " + std::to_string(i + 1) + ": " + why;
    return why;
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
  // An integer scalar or uniform array of `expected_len` integers, each at least `minimum`.
  int count_or_uniform(const std::string& key, int expected_len, int minimum = 1) const {
    const auto& v = at(key);
    if (v.is_number_integer()) return count(key, minimum);
    if (!v.is_array() || v.size() != size_t(expected_len) || v.empty())
      throw std::runtime_error("GGUF " + key + ": expected scalar or array of length " + std::to_string(expected_len));
    if (!v[0].is_number_integer() || v[0] < minimum || v[0] > INT_MAX)
      throw std::runtime_error("GGUF " + key + ": value out of range");
    const int first = v[0].get<int>();
    for (int i = 1; i < expected_len; ++i)
      if (!v[size_t(i)].is_number_integer() || v[size_t(i)] != first)
        throw std::runtime_error("GGUF " + key + ": non-uniform per-layer dimensions are not supported");
    return first;
  }
  // A per-block integer array of exactly len entries, each in [min, max]; a scalar key of that name gives len copies
  // of it (as llama.cpp's get_key_or_arr and python/reference/flyx_ref/nemochonk.py's per_block read both).
  std::vector<int> counts(const std::string& key, int len, int min = 0, int max = INT_MAX) const {
    const auto& v = at(key);
    const std::string name = "GGUF " + prefix_ + key;
    auto entry = [&](const nlohmann::json& x, const std::string& where) {
      // An unsigned value past int64 would compare as a negative one.
      const bool huge = x.is_number_unsigned() && x.get<uint64_t>() > uint64_t(INT64_MAX);
      if (!x.is_number_integer() || huge || x < min || x > max)
        throw std::runtime_error(name + where + ": not an integer from " + std::to_string(min) + " to " +
                                 std::to_string(max));
      return x.get<int>();
    };
    if (!v.is_array()) return std::vector<int>(size_t(len), entry(v, ""));
    if (v.size() != size_t(len))
      throw std::runtime_error(name + ": " + std::to_string(v.size()) + " entries, not one a block (" +
                               std::to_string(len) + ")");
    std::vector<int> out;
    out.reserve(v.size());
    for (size_t i = 0; i < v.size(); ++i) out.push_back(entry(v[i], "[" + std::to_string(i) + "]"));
    return out;
  }
  // A finite real of any sign (count_or/real_or take positives only); fallback where the key is absent.
  double signed_real(const std::string& key, double fallback) const {
    if (!has(key)) return fallback;
    const auto& v = at(key);
    if (!v.is_number() || !std::isfinite(v.get<double>()))
      throw std::runtime_error("GGUF " + prefix_ + key + ": not a finite number");
    return v.get<double>();
  }
  // A positive number.
  double real(const std::string& key) const {
    const auto& v = at(key);
    if (!v.is_number() || !(v.get<double>() > 0)) throw std::runtime_error("GGUF " + prefix_ + key + ": not a positive number");
    return v.get<double>();
  }
  double real_or(const std::string& key, double fallback) const { return has(key) ? real(key) : fallback; }
  std::string text_or(const std::string& key, const std::string& fallback) const {
    return has(key) && at(key).is_string() ? at(key).get<std::string>() : fallback;
  }
  const nlohmann::json& at(const std::string& key) const {
    if (!has(key)) throw std::runtime_error("GGUF without " + prefix_ + key);
    return meta_.at(prefix_ + key);
  }
  // An attention head's width: attention.key_length, else `hidden` / `n_heads` (a whole number of heads); V's as
  // K's (attention.value_length where given).  `what` begins a refusal's message ("DFlash2 ", or "").
  int head_dim(int hidden, int n_heads, std::string_view what) const {
    if (!has("attention.key_length") && hidden % n_heads)
      throw std::runtime_error(std::string(what) + "GGUF hidden size is not a whole number of heads");
    const int k = count_or("attention.key_length", hidden / n_heads);
    if (count_or("attention.value_length", k) != k)
      throw std::runtime_error(std::string(what) + "GGUF attention key and value lengths differ");
    return k;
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

// The vocabulary of a GGUF model: its token_embd.weight matrix's rows.
inline int gguf_embed_vocab(const ModelFile& file) {
  const auto* embed = file.tensor("token_embd.weight");
  if (!embed || embed->ndim != 2) throw std::runtime_error("GGUF without a token_embd.weight matrix");
  return int(embed->shape[0]);
}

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
  f.vocab = gguf_embed_vocab(file);
  f.hidden = m.count("embedding_length");
  f.blocks = m.count("block_count");
  f.inter = m.count("feed_forward_length");
  f.n_heads = m.count("attention.head_count");
  f.n_kv = m.count("attention.head_count_kv");
  f.head_dim = m.head_dim(f.hidden, f.n_heads, "");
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

// A Gated DeltaNet layer's tensor (python/convert's suffix: "gdn.qkv") in a GGUF block; null for another suffix.
inline const char* gguf_gdn_layer_name(std::string_view suffix) {
  if (suffix == "gdn.qkv") return "attn_qkv.weight";
  if (suffix == "gdn.z") return "attn_gate.weight";
  if (suffix == "gdn.a") return "ssm_alpha.weight";
  if (suffix == "gdn.b") return "ssm_beta.weight";
  if (suffix == "gdn.out") return "ssm_out.weight";
  if (suffix == "gdn.conv") return "ssm_conv1d.weight";
  if (suffix == "gdn.A_log") return "ssm_a";
  if (suffix == "gdn.dt_bias") return "ssm_dt.bias";
  if (suffix == "gdn.norm") return "ssm_norm.weight";
  return nullptr;
}

// An MTP layer's GGUF block: the one after the target's `layers` ("blk.<layers>."), in companion `companion` when
// >= 0.
inline std::string gguf_mtp_block(int layers, int companion) {
  const std::string blk = "blk." + std::to_string(layers) + ".";
  return companion >= 0 ? ModelFile::companion_name(companion, blk) : blk;
}

// An MTP layer's own tensor (python/convert's top-level "mtp.fc", "mtp.norm_emb", "mtp.norm_hidden", "mtp.norm") in
// its GGUF block; null for another name.
inline const char* gguf_mtp_name(std::string_view canonical) {
  if (canonical == "mtp.fc") return "nextn.eh_proj.weight";
  if (canonical == "mtp.norm_emb") return "nextn.enorm.weight";
  if (canonical == "mtp.norm_hidden") return "nextn.hnorm.weight";
  if (canonical == "mtp.norm") return "nextn.shared_head_norm.weight";
  return nullptr;
}

}  // namespace flyx::models
