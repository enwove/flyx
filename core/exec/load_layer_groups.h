// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The target's weight layers as the opening plan counts them from a model description, and the layers its adapters pin.
#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_set>
#include <vector>

#include "core/interfaces/adapter_sizing.h"
#include "flyx/backend_abi.h"

namespace flyx::exec {

// One target layer: its blocks (a mixer, then its feed-forward block, an MoE block's MLP beside its experts) and its
// routed experts.
struct LoadLayerGroup {
  std::vector<int> blocks;
  int experts = 0;
  int top_k = 0;
};

// The backend counts target layers the same way (its observation hooks, its exact expert split) and the two are
// compared: a drafter's layers are none of them (MTP's attention and MLP; a kv-shared MTP drafter's, an attention and
// an MLP block each), and the MLP an MoE block runs beside its experts is in that block's layer, no feed-forward block
// of its own.
inline std::vector<LoadLayerGroup> load_layer_groups(const flyx_model_desc& d) {
  std::unordered_set<int> draft_blocks, beside_experts;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind == FLYX_BLOCK_MTP) {
      if (d.blocks[i].mtp.attn >= 0) draft_blocks.insert(d.blocks[i].mtp.attn);
      if (d.blocks[i].mtp.mlp >= 0) draft_blocks.insert(d.blocks[i].mtp.mlp);
    } else if (d.blocks[i].kind == FLYX_BLOCK_KV_SHARED_MTP) {
      const flyx_kv_shared_mtp_block& g = d.blocks[i].kv_shared_mtp;
      for (int64_t j = 0; j < 2 * int64_t(g.layers); ++j) draft_blocks.insert(int(g.first_layer + j));
    } else if (d.blocks[i].kind == FLYX_BLOCK_MOE && d.blocks[i].moe.has_mlp) {
      beside_experts.insert(d.blocks[i].moe.mlp);
    }
  }
  std::vector<LoadLayerGroup> groups;
  bool expecting_ffn = false;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (draft_blocks.count(i) || beside_experts.count(i)) continue;
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_MTP || b.kind == FLYX_BLOCK_KV_SHARED_MTP || b.kind == FLYX_BLOCK_PLE ||
        b.kind == FLYX_BLOCK_PER_LAYER_INPUT || b.kind == FLYX_BLOCK_VISION_STEM || b.kind == FLYX_BLOCK_VIT_ATTN ||
        b.kind == FLYX_BLOCK_VIT_MLP || b.kind == FLYX_BLOCK_VISION_MERGE) {
      continue;
    }
    if (b.kind == FLYX_BLOCK_ATTN || b.kind == FLYX_BLOCK_GDN || b.kind == FLYX_BLOCK_REL_ATTN) {
      groups.push_back({{i}, 0, 0});
      expecting_ffn = true;
    } else if (b.kind == FLYX_BLOCK_MLP) {
      if (expecting_ffn && !groups.empty()) {
        groups.back().blocks.push_back(i);
        expecting_ffn = false;
      } else {
        groups.push_back({{i}, 0, 0});
      }
    } else if (b.kind == FLYX_BLOCK_MOE) {
      const int ne = std::max(0, b.moe.n_experts);
      const int tk = std::max(1, b.moe.top_k);
      if (expecting_ffn && !groups.empty()) {
        groups.back().blocks.push_back(i);
        groups.back().experts = ne;
        groups.back().top_k = tk;
        expecting_ffn = false;
      } else {
        groups.push_back({{i}, ne, tk});
      }
      if (b.moe.has_mlp && b.moe.mlp >= 0 && b.moe.mlp < d.n_blocks) groups.back().blocks.push_back(b.moe.mlp);
    }
  }
  return groups;
}

// The leading target layers an opening must keep on the device for its adapters: a backend that carves adapters into
// one allocation pins every block holding one (the CUDA loader refuses a load that puts such a layer off the device,
// and a runtime move of it), and an opening places dense layers as a prefix, so the prefix ends past the last adapted
// layer.  0: no target layer holds an adapter.  Where the plan counts another number of layers than these groups
// (n_layers), every layer.
inline int adapter_resident_floor(const flyx_model_desc& d, int n_layers) {
  const auto groups = load_layer_groups(d);
  int floor = 0;
  for (size_t l = 0; l < groups.size(); ++l)
    for (const int bi : groups[l].blocks)
      if (interfaces::adapter_sizing::block_has_adapters(d, bi)) floor = int(l) + 1;
  if (floor == 0) return 0;
  return int(groups.size()) == n_layers ? std::min(floor, n_layers) : std::max(0, n_layers);
}

}  // namespace flyx::exec
