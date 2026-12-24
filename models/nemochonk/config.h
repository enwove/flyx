// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NemoChonk (Mistral 5: Nano and Flash) as llama.cpp's GGUF layout describes it (general.architecture "nemochonk"):
// its keys and per-block arrays read and checked into a NemoConfig, the gated delta products' update count checked on
// their tensors' shapes, and the file-level checks of the float64 reference (python/reference/flyx_ref/nemochonk.py,
// config_from_kv and its model's constructor) with the engine's own limits.  Every refusal reads "nemochonk: ...",
// naming the key or tensor.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/modelfile/modelfile.h"

namespace flyx::models::nemochonk {

// Every refusal of the model's files: "nemochonk: " and what, where ok is false.
inline void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("nemochonk: " + what);
}

// The squared ReLU's limit in every FFN, act(s) = (16 tanh(max(s, 0) / 16))^2.  No key carries it: llama.cpp's
// nemochonk graph hard-codes it, as the float64 reference does (ACT_CLAMP).
inline constexpr float kNemoReluLimit = 16.0f;

// The delta-rule updates a gated delta product makes a token.  No key carries it either: llama.cpp's graph fixes it, as
// the float64 reference does (UPDATES); the tensors' shapes must hold that many.
inline constexpr int kUpdates = 3;

// The shapes this build runs: attention heads (K and V) of 256 over one K/V head, indexer keys of 128, gated delta
// product keys of 128 and values of 64, a convolution of 4 taps, at most 512 experts (the router's top-k kernel), 1 to
// 8 residual streams.
inline constexpr int kHeadDim = 256, kIndexDim = 128, kSsmKey = 128, kSsmValue = 64, kConvTaps = 4, kMaxExperts = 512,
                     kMaxStreams = 8;

struct NemoConfig {
  int blocks_total = 0;  // block_count: the trunk's blocks and, where the file holds it, the MTP's (the last)
  int nextn = 0;         // nextn_predict_layers: 1 where the file holds the MTP block (index `layers`)
  int layers = 0;        // the trunk's blocks
  int hidden = 0, vocab = 0;
  int n_heads = 0;  // attention's query heads, over one K/V head of kHeadDim
  // One entry a block (blocks_total of them): its K/V heads (0: a gated delta product, 1: attention), its dense FFN's
  // width and its experts' (0: none).
  std::vector<int64_t> kv, ff, eff;
  int experts = 0, experts_used = 0, latent = 0;
  int expert_inter = 0;  // every MoE block's (0: the file has none)
  float route_scale = 0;
  bool bias_on_logits = false;  // router_bias_space "logit" (Flash); "score": the bias on the gated scores (Nano)
  int index_heads = 0, index_budget = 0;
  double ln_eps = 0, rms_eps = 0;
  int ssm_heads = 0;     // ssm.group_count = ssm.time_step_rank: one key head a value head
  double decay_min = 0;  // a floor on the log-decay where below 0 (Flash's -20); 0: none
  int streams = 0;       // the wide residual's
  int trained_ctx = 0;

  bool attention(int b) const { return kv[size_t(b)] == 1; }
  bool dense(int b) const { return ff[size_t(b)] > 0; }
  bool moe(int b) const { return eff[size_t(b)] > 0; }
};

// "blk.<b>."
std::string block_prefix(int b);

// The model file's configuration: every key checked, the block kinds, kUpdates updates in every gated delta product's
// shapes, each wide-residual retention diagonal and each decay rate at most 0.
NemoConfig read_config(const ModelFile& file);

// An MTP sidecar (companion i, which the drafter registry took for this model's: its embedding_length, one MTP block,
// block_count one past the trunk's): its keys as the model's, its per-block arrays the model's on the trunk's blocks,
// and its block `layers` attention and experts of the model's width.  Throws naming the key.
void check_sidecar(const NemoConfig& c, const ModelFile& file, int companion);

}  // namespace flyx::models::nemochonk
