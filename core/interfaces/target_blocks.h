// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which blocks of a description are not layers of the target: a sequential drafter's, and the MLPs MoE blocks run
// beside their experts.
#pragma once

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx::interfaces {

// The MLP beside the experts of an MTP layer's MoE (flyx_moe_block::has_mlp), which that MoE runs on the same rows in
// the layer's draft step, a block of the layer; -1 where the layer's FFN is an MLP, or an MoE without one, or where
// has_mlp names no MLP block (which open refuses).
inline int mtp_beside_mlp(const flyx_model_desc& d, const flyx_mtp_block& t) {
  if (t.mlp < 0 || t.mlp >= d.n_blocks || d.blocks[t.mlp].kind != FLYX_BLOCK_MOE) return -1;
  const flyx_moe_block& e = d.blocks[t.mlp].moe;
  return e.has_mlp && e.mlp >= 0 && e.mlp < d.n_blocks && d.blocks[e.mlp].kind == FLYX_BLOCK_MLP ? e.mlp : -1;
}

// By block: whether it is part of a sequential drafter's layer, which the target's passes do not run: an MTP layer's
// attention, MLP or MoE (and the MLP beside its experts) and hyper-connection mixes, a kv-shared MTP's layers.  An
// index past the blocks marks nothing (open refuses it).
inline std::vector<char> drafter_layer_blocks(const flyx_model_desc& d) {
  const int n = d.blocks ? std::max(d.n_blocks, 0) : 0;
  std::vector<char> out(static_cast<size_t>(n), 0);
  auto mark = [&](std::initializer_list<int> blocks) {
    for (const int j : blocks)
      if (j >= 0 && j < n) out[size_t(j)] = 1;
  };
  for (int i = 0; i < n; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_MTP) {
      mark({b.mtp.attn, b.mtp.mlp, mtp_beside_mlp(d, b.mtp)});
      if (b.mtp.has_hc) mark({b.mtp.hc_attn, b.mtp.hc_ffn, b.mtp.hc_head});
    } else if (b.kind == FLYX_BLOCK_KV_SHARED_MTP) {
      for (int j = 0; j < 2 * std::clamp(b.kv_shared_mtp.layers, 0, n); ++j) mark({b.kv_shared_mtp.first_layer + j});
    }
  }
  return out;
}

// By block: whether it is no layer of the target's: a drafter's layer (drafter_layer_blocks), or an MLP an MoE block
// runs beside its experts (flyx_moe_block::has_mlp).
inline std::vector<char> blocks_beside_target_layers(const flyx_model_desc& d) {
  std::vector<char> out = drafter_layer_blocks(d);
  const int n = int(out.size());
  for (int i = 0; i < n; ++i)
    if (const flyx_block& b = d.blocks[i]; b.kind == FLYX_BLOCK_MOE && b.moe.has_mlp && b.moe.mlp >= 0 && b.moe.mlp < n)
      out[size_t(b.moe.mlp)] = 1;
  return out;
}

}  // namespace flyx::interfaces
