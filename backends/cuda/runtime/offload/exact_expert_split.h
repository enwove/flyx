// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "backends/cuda/runtime/checked_size.h"
#include "flyx/backend_abi.h"

namespace flyx::cuda {

// Expand target-layer counts into the weight slots used by both estimate and bind.
inline std::vector<int> exact_expert_hot(const flyx_model_desc& desc, std::span<const int32_t> split) {
  // Blocks that open no target layer and fill no layer's feed-forward slot, as collect_target_layers (backend.cpp)
  // and the core count the layers: a drafter's (MTP's attention and MLP; a kv-shared MTP drafter's layers, an
  // attention and an MLP block each) and the MLP an MoE block runs beside its experts, which is in that block's layer.
  std::vector<bool> skipped(size_t(desc.n_blocks), false);
  auto skip = [&](int64_t part) {
    if (part >= 0 && part < desc.n_blocks) skipped[size_t(part)] = true;
  };
  for (int i = 0; i < desc.n_blocks; ++i) {
    const auto& block = desc.blocks[i];
    if (block.kind == FLYX_BLOCK_MTP) {
      skip(block.mtp.attn);
      skip(block.mtp.mlp);
    } else if (block.kind == FLYX_BLOCK_KV_SHARED_MTP) {
      const auto& g = block.kv_shared_mtp;
      for (int64_t j = 0; j < 2 * int64_t(g.layers); ++j) skip(int64_t(g.first_layer) + j);
    } else if (block.kind == FLYX_BLOCK_MOE && block.moe.has_mlp) {
      skip(block.moe.mlp);
    }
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
    if (skipped[size_t(i)]) continue;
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

// Complete resident slots of a mapped MoE layer at `hot` requested experts out of `experts`, anchored to the layer's
// widest expert plane (`max_stride`): the whole experts that fit in floor(hot * max_stride / granule) device pages.
// Every plane of the layer then takes enough device pages (ceil(slots * stride / granule)) to keep those exact `slots`
// experts resident across gate, up, down, and scale planes together.
inline size_t mapped_layer_resident_slots(size_t max_stride, size_t experts, size_t hot, size_t granule) {
  if (!hot || !max_stride || !granule) return 0;
  if (hot >= experts) return experts;
  const size_t pages = size_mul(hot, max_stride) / granule;
  return std::min(experts, size_mul(pages, granule) / max_stride);
}
inline size_t mapped_plane_device_pages(size_t total_pages, size_t stride, size_t experts, size_t resident_slots,
                                        size_t granule) {
  if (!resident_slots || !stride || !granule) return 0;
  if (resident_slots >= experts) return total_pages;
  return std::min(total_pages, size_add(size_mul(resident_slots, stride), granule - 1) / granule);
}
// The device pages a plane holds while its layer keeps `hot` of `experts` experts: every plane of the layer covers the
// same complete resident slots (the formula the load placed its pages by).
inline size_t exact_plane_device_pages(size_t plane_pages, size_t plane_stride, size_t layer_max_stride, size_t experts,
                                       size_t hot, size_t granule) {
  if (hot >= experts) return plane_pages;
  return mapped_plane_device_pages(plane_pages, plane_stride, experts,
                                   mapped_layer_resident_slots(layer_max_stride, experts, hot, granule), granule);
}

// Leave each plane with the same leading expert slots. Either direction retains a prefix even if a driver call stops.
inline std::vector<size_t> exact_plane_move_order(size_t held, size_t target) {
  std::vector<size_t> pages;
  pages.reserve(std::max(held, target) - std::min(held, target));
  while (held > target) pages.push_back(--held);
  while (held < target) pages.push_back(held++);
  return pages;
}

// The pages a plane is to hold after a residency request. A per-layer exact request names them outright: the quoted
// count is the count the layer lands on, whatever the plane holds now (a change that stopped part way, an earlier
// placement across layers). A scalar request moves each plane by the formula's difference from the split its pages
// were set to, so a placement the formula does not know survives it.
inline int64_t plane_wanted_pages(bool per_layer_exact, size_t formula_new, size_t formula_was, size_t held,
                                  int64_t clamped, int64_t stopped) {
  if (per_layer_exact) return int64_t(formula_new);
  return int64_t(formula_new) - int64_t(formula_was) + int64_t(held) + clamped - stopped;
}

// The experts of a layer whole on the device when each of its planes holds its leading `plane_pages[i]` pages of
// `strides[i]`-byte experts: what an exact per-layer request will land on, known before a page moves.
inline size_t leading_resident_experts(std::span<const size_t> plane_pages, std::span<const size_t> strides,
                                       size_t experts, size_t granule) {
  size_t whole = experts;
  for (size_t i = 0; i < plane_pages.size() && i < strides.size(); ++i) {
    if (!strides[i]) continue;
    whole = std::min(whole, size_mul(plane_pages[i], granule) / strides[i]);
  }
  return whole;
}

inline bool exact_mapped_expert_count(size_t experts, size_t hot, size_t stride, size_t granule) {
  if (hot == 0 || hot == experts) return true;
  return stride && granule && hot <= std::numeric_limits<size_t>::max() / stride &&
         (hot * stride) % granule == 0;
}

}  // namespace flyx::cuda
