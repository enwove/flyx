// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/nemochonk/config.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "flyx/backend_abi.h"
#include "models/gguf.h"
#include "models/model.h"

namespace flyx::models::nemochonk {
namespace {

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("nemochonk: " + what);
}

std::string str(int64_t v) { return std::to_string(v); }

std::string str(double v) {
  char buf[32];
  std::snprintf(buf, sizeof buf, "%g", v);
  return buf;
}

double bf16_value(uint16_t h) {
  const uint32_t bits = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof f);
  return f;
}

double f16_value(uint16_t h) {
  const int exponent = (h >> 10) & 31, mantissa = h & 1023;
  const double magnitude = exponent == 0    ? std::ldexp(double(mantissa), -24)
                           : exponent == 31 ? (mantissa ? NAN : INFINITY)
                                            : std::ldexp(double(mantissa + 1024), exponent - 25);
  return h >> 15 ? -magnitude : magnitude;
}

// A float tensor's values, row-major (F32, BF16 or F16; refused by name for another type).
std::vector<double> values(const flyx_tensor_view& t, const std::string& name) {
  size_t n = 1;
  for (int i = 0; i < t.ndim; ++i) n *= size_t(t.shape[i]);
  const size_t width = t.dtype == FLYX_DT_F32 ? 4 : t.dtype == FLYX_DT_BF16 || t.dtype == FLYX_DT_F16 ? 2 : 0;
  require(width > 0, name + ": values of a type other than F32, BF16 and F16");
  require(t.data && t.nbytes >= n * width, name + ": fewer bytes than its shape holds");
  const auto* p = static_cast<const uint8_t*>(t.data);
  std::vector<double> out(n);
  for (size_t i = 0; i < n; ++i) {
    if (width == 4) {
      float f;
      std::memcpy(&f, p + 4 * i, 4);
      out[i] = f;
    } else {
      uint16_t h;
      std::memcpy(&h, p + 2 * i, 2);
      out[i] = t.dtype == FLYX_DT_BF16 ? bf16_value(h) : f16_value(h);
    }
  }
  return out;
}

double positive(const GgufMeta& m, const char* key) {
  const auto& v = m.at(key);
  require(v.is_number() && std::isfinite(v.get<double>()) && v.get<double>() > 0,
          std::string(key) + " " + v.dump() + ": not a positive number");
  return v.get<double>();
}

// The delta steps a token gated delta product b takes, from its projections' rows: k's u nk dk, v's u nv dv, beta's
// u nv (update-major, as llama.cpp's GGUF stores them).
int updates_of(const ModelFile& file, const NemoConfig& c, int b) {
  const std::string p = block_prefix(b);
  auto rows = [&](const char* name) -> int64_t {
    const flyx_tensor_view* t = file.tensor(p + name);
    require(t && t->ndim == 2 && t->shape[1] == c.hidden, p + name + ": no matrix of embedding_length columns");
    return t->shape[0];
  };
  const int64_t heads = c.ssm_heads, k = rows("attn_k.weight"), v = rows("attn_v.weight"),
                beta = rows("ssm_beta.weight");
  require(k > 0 && k % (heads * kSsmKey) == 0,
          p + "attn_k.weight: " + str(k) + " rows, not whole updates of " + str(heads) + " key heads of " +
              str(int64_t(kSsmKey)));
  const int64_t u = k / (heads * kSsmKey);
  require(v == u * heads * kSsmValue && beta == u * heads,
          p + "attn_v.weight and ssm_beta.weight: " + str(v) + " and " + str(beta) + " rows, not attn_k.weight's " +
              str(u) + " updates");
  return int(std::min<int64_t>(u, 1 << 20));
}

// A wide-residual retention (hc_*_mix): only its diagonal is a write's (the streams kept apart), so a file whose other
// entries are not 0 is another model.  One of another shape is left to the weight's own check.
void check_retention(const ModelFile& file, const std::string& name, int streams) {
  const flyx_tensor_view* t = file.tensor(name);
  if (!t || t->ndim != 2 || t->shape[0] != streams || t->shape[1] != streams) return;
  const auto mix = values(*t, name);
  for (int i = 0; i < streams; ++i)
    for (int j = 0; j < streams; ++j)
      require(i == j || mix[size_t(i) * streams + j] == 0.0, name + ": a retention that mixes streams");
}

// A gated delta product's decay rates (ssm_a = -exp(A_log)): each at most 0, or the state grows each token.
void check_decay(const ModelFile& file, const std::string& name, int heads) {
  const flyx_tensor_view* t = file.tensor(name);
  if (!t || t->ndim != 1 || t->shape[0] != heads) return;
  for (double a : values(*t, name)) {
    require(std::isfinite(a), name + ": a decay rate that is not finite");
    require(a <= 0, name + ": a decay that grows");
  }
}

}  // namespace

std::string block_prefix(int b) { return "blk." + std::to_string(b) + "."; }

NemoConfig read_config(const ModelFile& file) {
  const GgufMeta m(file);
  NemoConfig c;
  c.blocks_total = m.count("block_count");
  require(c.blocks_total <= kMaxLayers, "block_count " + str(int64_t(c.blocks_total)) + ": more than 4096 blocks");
  c.nextn = m.count_or("nextn_predict_layers", 0, 0);
  require(c.nextn <= 1 && c.nextn < c.blocks_total,
          "nextn_predict_layers " + str(int64_t(c.nextn)) + " of block_count " + str(int64_t(c.blocks_total)) +
              ": one MTP block at most, after a trunk");
  c.layers = c.blocks_total - c.nextn;
  c.hidden = m.count("embedding_length");
  require(c.hidden <= kMaxWidth, "embedding_length " + str(int64_t(c.hidden)) + ": wider than this build runs");
  const flyx_tensor_view* embed = file.tensor("token_embd.weight");
  require(embed && embed->ndim == 2 && embed->shape[1] == c.hidden && embed->shape[0] > 0 &&
              embed->shape[0] <= kMaxVocab,
          "token_embd.weight: no [vocabulary, embedding_length] matrix");
  c.vocab = int(embed->shape[0]);
  if (m.has("vocab_size"))
    require(m.count("vocab_size") == c.vocab, "vocab_size " + m.at("vocab_size").dump() + ": token_embd.weight has " +
                                                  str(int64_t(c.vocab)) + " rows");
  c.n_heads = m.count("attention.head_count");
  require(c.n_heads <= kMaxHeads,
          "attention.head_count " + str(int64_t(c.n_heads)) + ": more heads than this build runs");
  const int key = m.count("attention.key_length"), value = m.count("attention.value_length");
  require(key == kHeadDim && value == kHeadDim, "attention.key_length " + str(int64_t(key)) + " and value_length " +
                                                    str(int64_t(value)) + ": heads of 256 (the ones built)");

  // The block kinds: a mixer (0 K/V heads: a gated delta product; 1: attention) and the FFN, dense or experts, or none.
  c.kv = m.counts("attention.head_count_kv", c.blocks_total);
  c.ff = m.counts("feed_forward_length", c.blocks_total);
  c.eff = m.counts("expert_feed_forward_length", c.blocks_total);
  int first_moe = -1;
  for (int b = 0; b < c.blocks_total; ++b) {
    const std::string at = "[" + std::to_string(b) + "] ";
    require(c.kv[size_t(b)] <= 1, "attention.head_count_kv" + at + str(c.kv[size_t(b)]) +
                                      ": 0 (a gated delta product) or 1 (attention)");
    require(c.ff[size_t(b)] <= kMaxWidth && c.eff[size_t(b)] <= kMaxWidth,
            "feed_forward_length" + at + "or expert_feed_forward_length" + at + ": wider than this build runs");
    require(!c.dense(b) || !c.moe(b), "blk." + std::to_string(b) + ": a dense FFN and experts (feed_forward_length" +
                                          at + str(c.ff[size_t(b)]) + ", expert_feed_forward_length" + at +
                                          str(c.eff[size_t(b)]) + ")");
    if (!c.moe(b)) continue;
    if (first_moe < 0) first_moe = b;
    require(c.eff[size_t(b)] == c.eff[size_t(first_moe)],
            "expert_feed_forward_length" + at + str(c.eff[size_t(b)]) + ": experts of another width than block " +
                std::to_string(first_moe) + "'s " + str(c.eff[size_t(first_moe)]));
  }
  c.expert_inter = first_moe >= 0 ? int(c.eff[size_t(first_moe)]) : 0;
  if (c.nextn)
    require(c.attention(c.layers) && c.moe(c.layers),
            "blk." + std::to_string(c.layers) + ": the MTP block is attention and experts (attention.head_count_kv[" +
                std::to_string(c.layers) + "] " + str(c.kv[size_t(c.layers)]) + ", expert_feed_forward_length[" +
                std::to_string(c.layers) + "] " + str(c.eff[size_t(c.layers)]) + ")");

  // The experts: sigmoid gates, the kept weights normalized and scaled, one shared expert, latent projections.
  c.experts = m.count("expert_count");
  c.experts_used = m.count("expert_used_count");
  require(c.experts_used <= c.experts && c.experts <= kMaxExperts,
          "expert_used_count " + str(int64_t(c.experts_used)) + " of expert_count " + str(int64_t(c.experts)) +
              ": 1 <= used <= count <= 512");
  const int shared = m.count("expert_shared_count", 0), gating = m.count("expert_gating_func", 0);
  require(shared == 1, "expert_shared_count " + str(int64_t(shared)) + ": one shared expert");
  require(gating == 2, "expert_gating_func " + str(int64_t(gating)) + ": 2 (sigmoid)");
  const auto& norm_weights = m.at("expert_weights_norm");
  require(norm_weights.is_boolean() && norm_weights.get<bool>(),
          "expert_weights_norm " + norm_weights.dump() + ": true (the kept weights normalized)");
  c.route_scale = float(positive(m, "expert_weights_scale"));
  c.latent = m.count_or("moe_latent_size", 0, 0);
  require(c.latent <= kMaxWidth && (c.latent > 0 || first_moe < 0),
          "moe_latent_size " + str(int64_t(c.latent)) + ": latent experts of a width above 0");
  const auto& space = m.at("router_bias_space");
  const std::string bias_space = space.is_string() ? space.get<std::string>() : space.dump();
  require(bias_space == "score" || bias_space == "logit", "router_bias_space '" + bias_space + "': score or logit");
  c.bias_on_logits = bias_space == "logit";

  // DeepSeek's lightning indexer on every attention block.
  c.index_heads = m.count("attention.indexer.head_count");
  require(c.index_heads <= kMaxHeads, "attention.indexer.head_count " + str(int64_t(c.index_heads)) +
                                          ": more heads than this build runs");
  const int index_dim = m.count("attention.indexer.key_length");
  require(index_dim == kIndexDim, "attention.indexer.key_length " + str(int64_t(index_dim)) +
                                      ": 128 (the indexer built)");
  c.index_budget = m.count("attention.indexer.top_k");
  c.ln_eps = positive(m, "attention.layer_norm_epsilon");
  c.rms_eps = positive(m, "attention.layer_norm_rms_epsilon");

  // The gated delta products: one key head a value head, keys of 128, values of 64, a convolution of 4 taps.
  const int conv = m.count("ssm.conv_kernel");
  require(conv == kConvTaps, "ssm.conv_kernel " + str(int64_t(conv)) + ": 4 taps (the convolution built)");
  c.ssm_heads = m.count("ssm.group_count");
  require(c.ssm_heads <= kMaxHeads,
          "ssm.group_count " + str(int64_t(c.ssm_heads)) + ": more heads than this build runs");
  const int rank = m.count("ssm.time_step_rank"), state = m.count("ssm.state_size"), inner = m.count("ssm.inner_size");
  require(rank == c.ssm_heads, "ssm.time_step_rank " + str(int64_t(rank)) + ": ssm.group_count's " +
                                   str(int64_t(c.ssm_heads)) + " (a key head a value head)");
  require(state == kSsmKey, "ssm.state_size " + str(int64_t(state)) + ": 128 (the keys built)");
  require(int64_t(inner) == int64_t(c.ssm_heads) * kSsmValue,
          "ssm.inner_size " + str(int64_t(inner)) + ": " + str(int64_t(c.ssm_heads)) +
              " heads of 64 values (the ones built)");
  c.decay_min = m.signed_real("ssm.decay_min", 0.0);
  require(c.decay_min <= 0, "ssm.decay_min " + str(c.decay_min) + ": a floor on the log-decay, at most 0");

  c.streams = m.count("hyper_connection.count");
  require(c.streams <= kMaxStreams, "hyper_connection.count " + str(int64_t(c.streams)) + ": 1 to 8 streams");
  c.trained_ctx = m.count_or("context_length", 0, 0);

  // What the tensors hold: the update count (the first gated delta product's, every one's), diagonal retentions,
  // decays that shrink.
  int first_gdp = -1;
  for (int b = 0; b < c.layers; ++b) {
    const std::string p = block_prefix(b);
    if (!c.attention(b)) {
      const int u = updates_of(file, c, b);
      if (first_gdp < 0) {
        require(u == 1 || u == 3, "blk." + std::to_string(b) + ": a gated delta product of " + str(int64_t(u)) +
                                      " updates (1 and 3 are built)");
        first_gdp = b;
        c.updates = u;
      }
      require(u == c.updates, "blk." + std::to_string(b) + ": a gated delta product of " + str(int64_t(u)) +
                                  " updates, blk." + std::to_string(first_gdp) + "'s " + str(int64_t(c.updates)));
      check_decay(file, p + "ssm_a.weight", c.ssm_heads);
    }
    check_retention(file, p + "hc_attn_mix.weight", c.streams);
    if (c.dense(b) || c.moe(b)) check_retention(file, p + "hc_ffn_mix.weight", c.streams);
  }
  return c;
}

void check_sidecar(const NemoConfig& c, const ModelFile& file, int companion) {
  const nlohmann::json& header = file.header().at("companions").at(size_t(companion));
  const GgufMeta side(header), model(file);
  const std::string what = "companion file " + std::to_string(companion + 1) + ": ";
  // The keys that shape or compute the MTP block, as the model has them (an absent one absent in both).
  for (const char* key : {"attention.head_count", "attention.key_length", "attention.value_length", "expert_count",
                          "expert_used_count", "expert_shared_count", "expert_gating_func", "expert_weights_norm",
                          "expert_weights_scale", "moe_latent_size", "router_bias_space",
                          "attention.indexer.head_count", "attention.indexer.key_length", "attention.indexer.top_k",
                          "attention.layer_norm_epsilon", "attention.layer_norm_rms_epsilon", "ssm.conv_kernel",
                          "ssm.group_count", "ssm.time_step_rank", "ssm.state_size", "ssm.inner_size",
                          "ssm.decay_min", "hyper_connection.count"}) {
    const bool theirs = side.has(key), ours = model.has(key);
    require(theirs == ours && (!theirs || side.at(key) == model.at(key)),
            what + key + " " + (theirs ? side.at(key).dump() : "absent") + " where the model has " +
                (ours ? model.at(key).dump() : "none"));
  }
  // Its blocks: the model's, then the MTP block (block_count is the model's plus one: the registry's check).
  const int n = c.layers + 1, last = c.layers;
  const char* names[] = {"attention.head_count_kv", "feed_forward_length", "expert_feed_forward_length"};
  const std::vector<int64_t>* ours[] = {&c.kv, &c.ff, &c.eff};
  std::vector<int64_t> theirs[3];
  for (int k = 0; k < 3; ++k) {
    theirs[k] = side.counts(names[k], n);
    for (int b = 0; b < c.layers; ++b)
      require(theirs[k][size_t(b)] == (*ours[k])[size_t(b)],
              what + names[k] + "[" + std::to_string(b) + "] " + str(theirs[k][size_t(b)]) + " where the model's has " +
                  str((*ours[k])[size_t(b)]));
  }
  const int64_t kv = theirs[0][size_t(last)], ff = theirs[1][size_t(last)], eff = theirs[2][size_t(last)];
  const std::string at = "[" + std::to_string(last) + "] ";
  require(kv == 1 && ff == 0 && eff > 0,
          what + "block " + std::to_string(last) + ", the MTP's, is not attention with experts " +
              "(attention.head_count_kv" + at + str(kv) + ", feed_forward_length" + at + str(ff) +
              ", expert_feed_forward_length" + at + str(eff) + ")");
  require(c.expert_inter == 0 || eff == c.expert_inter, what + "expert_feed_forward_length" + at + str(eff) +
                                                            " where the model's experts have " +
                                                            str(int64_t(c.expert_inter)));
}

}  // namespace flyx::models::nemochonk
