// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx::cuda {

// Expand target-layer counts into the weight slots used by both estimate and bind.
inline std::vector<int> exact_expert_hot(const flyx_model_desc& desc, std::span<const int32_t> split) {
  std::vector<bool> draft(size_t(desc.n_blocks), false);
  for (int i = 0; i < desc.n_blocks; ++i) {
    const auto& block = desc.blocks[i];
    if (block.kind != FLYX_BLOCK_MTP) continue;
    for (int part : {block.mtp.attn, block.mtp.mlp})
      if (part >= 0 && part < desc.n_blocks) draft[size_t(part)] = true;
  }
  std::vector<int> hot(size_t(desc.n_weights), -1);
  size_t layers = 0;
  bool awaiting_ffn = false;
  bool had_moe = false;
  auto finish_layer = [&] {
    if (layers && !had_moe && split[layers - 1] != 0)
      throw std::runtime_error("exact expert split assigns experts to a dense layer");
  };
  for (int i = 0; i < desc.n_blocks; ++i) {
    if (draft[size_t(i)]) continue;
    const auto& block = desc.blocks[i];
    const bool mixer = block.kind == FLYX_BLOCK_ATTN || block.kind == FLYX_BLOCK_GDN ||
                       block.kind == FLYX_BLOCK_REL_ATTN;
    const bool moe = block.kind == FLYX_BLOCK_MOE;
    if (!mixer && !moe && block.kind != FLYX_BLOCK_MLP) continue;
    if (mixer || !awaiting_ffn) {
      finish_layer();
      if (layers == split.size()) throw std::runtime_error("exact expert split has too few target layers");
      ++layers;
      had_moe = false;
    }
    awaiting_ffn = mixer;
    if (!moe) continue;
    had_moe = true;
    const auto& f = block.moe;
    const int count = split[layers - 1];
    if (count < 0 || count > f.n_experts) throw std::runtime_error("exact expert split exceeds layer expert count");
    auto assign = [&](int w) {
      if (w < 0 || w >= desc.n_weights) throw std::runtime_error("missing exact expert split weight");
      if (hot[size_t(w)] >= 0 && hot[size_t(w)] != count)
        throw std::runtime_error("shared expert weights require matching exact counts");
      hot[size_t(w)] = count;
    };
    if (f.gate_up >= 0) assign(f.gate_up);
    else {
      assign(f.gate);
      assign(f.up);
    }
    assign(f.down);
  }
  finish_layer();
  if (layers != split.size()) throw std::runtime_error("exact expert split has too many target layers");
  return hot;
}

inline bool exact_mapped_expert_count(size_t experts, size_t hot, size_t stride, size_t granule) {
  if (hot == 0 || hot == experts) return true;
  return stride && granule && hot <= std::numeric_limits<size_t>::max() / stride &&
         (hot * stride) % granule == 0;
}

}  // namespace flyx::cuda
