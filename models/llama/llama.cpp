// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The Llama family from its model file: every layer attention + MLP; the layer
// math as block flags: no output gate, plain-weight RMSNorms (offset 0),
// rotary on the whole head.  Qwen3 (arch "qwen3") normalises each head's q and
// k before the rotary; Llama (arch "llama": MiniCPM5) does not, and its
// attention blocks name no q/k norm.  A .flyx file has the
// config in its header and the names python/convert writes; a GGUF file
// llama.cpp's metadata keys and tensor names, the same layout otherwise (Qwen3
// only: llama.cpp's converter reorders a Llama's q and k rows).  A .flyx file
// of either may hold the target's own adapters (a V-LoRA, python/convert --lora:
// the header's "lora" section), on every linear of every layer, in every pass.
// A model of either takes a DFlash2 or DSpine drafter made for it (models/drafters/):
// its taps and context nodes go into the programs here.
#include "models/llama/llama.h"

#include <stdexcept>

#include "models/common/decoder_tree_model.h"
#include "models/drafters/registry.h"
#include "models/gguf.h"

namespace flyx::models::llama {
namespace {

using nlohmann::json;

struct Config {
  int hidden, layers, vocab, inter, n_heads, n_kv, head_dim;
  double theta, eps;
  int trained_ctx = 0;  // the context the model was made for (0: the file does not say)
  bool gguf = false;
};

// A tensor's name in a GGUF file, from the name python/convert gives it.
std::string gguf_name(const std::string& name) { return gguf_tensor_name(name, "ffn_norm.weight"); }

void validate_config(const Config& f) {
  if (f.hidden <= 0 || f.layers <= 0 || f.vocab <= 0 || f.inter <= 0 || f.n_heads <= 0 || f.n_kv <= 0 ||
      f.head_dim <= 0 || f.n_heads % f.n_kv != 0 || f.head_dim % 2 != 0 || !(f.eps > 0) || !(f.theta > 0) ||
      f.hidden > kMaxWidth || f.inter > kMaxWidth || f.vocab > kMaxVocab || f.layers > kMaxLayers ||
      f.n_heads > kMaxHeads || f.head_dim > kMaxHeadDim)
    throw std::runtime_error("invalid Qwen3 or Llama model config dimensions");
}

Config read_gguf_config(const ModelFile& file) {
  const GgufDecoderBase b = read_gguf_decoder_base(file, /*allow_partial_rotary=*/false);
  Config f{};
  f.gguf = true;
  f.vocab = b.vocab;
  f.hidden = b.hidden;
  f.layers = b.blocks;
  f.inter = b.inter;
  f.n_heads = b.n_heads;
  f.n_kv = b.n_kv;
  f.head_dim = b.head_dim;
  f.theta = b.theta;
  f.eps = b.eps;
  f.trained_ctx = b.trained_ctx;
  validate_config(f);
  return f;
}

Config read_config(const json& c) {
  Config f{};
  f.hidden = c.at("hidden");
  f.layers = c.at("layers");
  f.vocab = c.at("vocab");
  f.inter = c.at("inter");
  f.n_heads = c.at("n_heads");
  f.n_kv = c.at("n_kv");
  f.head_dim = c.at("head_dim");
  f.theta = c.at("rope_theta");
  f.eps = c.at("eps");
  f.trained_ctx = c.value("max_pos", 0);
  validate_config(f);
  return f;
}

class Llama final : public common::DecoderTreeModel {
 public:
  explicit Llama(const ModelFile& file) : common::DecoderTreeModel(file) {}
  bool build(const ModelFile& file, const ModelOptions& o, std::string* err);

 private:
};

bool Llama::build(const ModelFile& file, const ModelOptions& o, std::string* err) {
  const bool qwen3 = file.arch() == "qwen3", qk_norm = qwen3;  // Qwen3 normalises each head's q and k
  const char* family = qwen3 ? "Qwen3" : "Llama";
  // Default FP8 K/V on both Qwen3 and Llama (--kv 16 selects binary16).
  default_kv_format_ = kv_storage::KvFormat::fp8;
  // llama.cpp's converter permutes a Llama's q and k rows for its interleaved rotary pairs.  The backends read that
  // layout (FLYX_ROPE_INTERLEAVED, Muse Glimmer's), but no Llama GGUF description has been written with it and checked
  // against transformers; python/convert keeps the checkpoint's.
  if (GgufMeta::is(file) && !qwen3)
    return *err = "a Llama GGUF file (q and k rows in llama.cpp's interleaved order) is not read; convert the "
                  "checkpoint with python/convert",
           false;
  const Config c = GgufMeta::is(file) ? read_gguf_config(file) : read_config(file.header().at("config"));
  trained_ctx_ = c.trained_ctx;

  drafters::TargetSpec target{
      .arch = file.arch(), .hidden = c.hidden, .vocab = c.vocab, .layers = c.layers, .gguf = c.gguf};
  drafters_reg_.scan(file, target, /*mtp=*/nullptr, /*unclaimed=*/nullptr);
  std::vector<Drafter> drafters;
  if (!choose(file, o, target, &drafters, err)) return false;

  const int H = c.hidden, layers = c.layers, V = c.vocab, I = c.inter;
  auto n = [&](const std::string& name) { return c.gguf ? gguf_name(name) : name; };  // the file's name for a tensor
  Tables& T = tables_;
  embed_ = T.embed_block(H, V, n);
  head_ = T.head_block(H, V, embed_, 0.0, c.eps, n);
  AttnBlockSpec attn_spec{H, c.n_heads, c.n_kv, c.head_dim, c.head_dim, FLYX_GATE_NONE, c.theta, 0.0, c.eps};
  attn_spec.qk_norm = qk_norm;
  common::DecoderTreeSpec tree{.name = family};
  for (int i = 0; i < layers; ++i) {
    const std::string p = "target.L" + std::to_string(i) + ".";
    // A Llama names no q/k norms: a file with them is a Qwen3 checkpoint converted as a Llama.
    if (!qk_norm && (T.has(n(p + "attn.q_norm")) || T.has(n(p + "attn.k_norm"))))
      throw std::runtime_error(p + "attn: q/k norms in a Llama file (a Qwen3 checkpoint converted as Llama?)");
    const int attn = T.attn_block(p, attn_spec, n);
    T.adapt(attn, p);
    const int mlp = T.mlp_block(p, H, I, 0.0, c.eps, n);
    T.adapt(mlp, p);
    tree.layers.push_back({attn, mlp});
  }
  attach(drafters, file, target);
  finish(H, V);
  init_decoder_tree(std::move(tree));
  return true;
}

}  // namespace

std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& o, std::string* err) {
  auto m = std::make_unique<Llama>(file);
  return m->build(file, o, err) ? std::move(m) : nullptr;
}

}  // namespace flyx::models::llama
