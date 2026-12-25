// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the ViT encoders of mmproj GGUFs with llama.cpp's names share: Muse Glimmer's and Inkling-2's their layers, and
// they and Pixtral's the RGB normalization they declare.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "flyx/backend_abi.h"
#include "models/gguf.h"
#include "models/model.h"

namespace flyx::models::vision {

struct VitLayerSpec {
  int hidden = 0, heads = 0, inter = 0, merge_size = 0;
  double theta = 0, eps = 0;
  int window = 0;            // attends within windows of this many patches a side (0: the whole image)
  bool layer_scale = false;  // each half's output scaled by its ls1 / ls2 weight
};

// Layer `prefix` (v.blk.N.): a LayerNorm (ln1) before attention with separate biased q, k, v and out and 2D rotary
// over adjacent (width, height) pairs, a LayerNorm (ln2) before a GELU MLP (ffn_up, ffn_down).  Appends the two
// blocks' RUN nodes to `nodes`; `name` gives a tensor's name in the file.  Takes the weights in the encoders' order.
inline void add_vit_layer(Tables& T, const Tables::NameFn& name, const std::string& prefix, const VitLayerSpec& s,
                          std::vector<flyx_node>* nodes) {
  const int H = s.hidden, I = s.inter;
  auto weight = [&](const std::string& n, std::vector<int64_t> dims) {
    return T.weight(name(prefix + n), std::move(dims));
  };
  auto layer_norm = [&](const std::string& n) {
    return T.vnorm(FLYX_NORM_LAYER, name(prefix + n + ".weight"), name(prefix + n + ".bias"), H, 0, s.eps);
  };
  auto run = [&](const flyx_block& block) { nodes->push_back({FLYX_NODE_RUN, T.block(block), 0, 0}); };
  const flyx_vnorm no_norm{FLYX_NORM_LAYER, -1, -1, 0, 0, s.eps};

  flyx_block attn{};
  attn.kind = FLYX_BLOCK_VIT_ATTN;
  auto& a = attn.vit_attn;
  a.hidden = H;
  a.n_heads = s.heads;
  a.head_dim = H / s.heads;
  a.norm = layer_norm("ln1");
  a.q_norm = a.k_norm = no_norm;
  a.rope_mode = FLYX_VROPE_PAIRWISE_WH;
  a.merge_size = s.merge_size;
  a.theta = s.theta;
  a.window = s.window;
  a.qkv = a.qkv_b = -1;
  a.q = weight("attn_q.weight", {H, H});
  a.k = weight("attn_k.weight", {H, H});
  a.v = weight("attn_v.weight", {H, H});
  a.q_b = weight("attn_q.bias", {H});
  a.k_b = weight("attn_k.bias", {H});
  a.v_b = weight("attn_v.bias", {H});
  a.o = weight("attn_out.weight", {H, H});
  a.o_b = weight("attn_out.bias", {H});
  a.layer_scale = s.layer_scale ? weight("ls1.weight", {H}) : -1;
  run(attn);

  flyx_block mlp{};
  mlp.kind = FLYX_BLOCK_VIT_MLP;
  auto& f = mlp.vit_mlp;
  f.hidden = H;
  f.inter = I;
  f.norm = layer_norm("ln2");
  f.act = FLYX_VACT_GELU;
  f.gate = f.gate_b = -1;
  f.fc1 = weight("ffn_up.weight", {I, H});
  f.fc1_b = weight("ffn_up.bias", {I});
  f.fc2 = weight("ffn_down.weight", {H, I});
  f.fc2_b = weight("ffn_down.bias", {H});
  f.layer_scale = s.layer_scale ? weight("ls2.weight", {H}) : -1;
  run(mlp);
}

// The encoder's per-channel image mean and standard deviation (vision.image_mean, vision.image_std); `what` names it
// in a refusal.
inline void read_rgb_normalization(const GgufMeta& meta, const std::string& what, std::array<float, 3>* mean,
                                   std::array<float, 3>* std) {
  if (meta.at("vision.image_mean").size() != 3 || meta.at("vision.image_std").size() != 3)
    throw std::runtime_error(what + " requires three RGB normalization components");
  *mean = meta.at("vision.image_mean").get<std::array<float, 3>>();
  *std = meta.at("vision.image_std").get<std::array<float, 3>>();
  for (size_t i = 0; i < 3; ++i)
    if (!std::isfinite((*mean)[i]) || !std::isfinite((*std)[i]) || !((*std)[i] > 0))
      throw std::runtime_error("invalid " + what + " image normalization");
}

}  // namespace flyx::models::vision
