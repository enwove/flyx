// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/loader/weight_layout.h"

#include <utility>

namespace flyx::cuda {
namespace {

bool is_mixer(const flyx_block& b) {
  return b.kind == FLYX_BLOCK_ATTN || b.kind == FLYX_BLOCK_GDN || b.kind == FLYX_BLOCK_REL_ATTN;
}

bool is_ffn(const flyx_block& b) { return b.kind == FLYX_BLOCK_MLP || b.kind == FLYX_BLOCK_MOE; }

}  // namespace

std::vector<WeightLayer> weight_layers(const flyx_model_desc& desc, std::span<const char> draft) {
  std::vector<WeightLayer> layers{{WeightLayerKind::embed, {}}};
  std::vector<int> heads;
  std::vector<bool> beside(size_t(desc.n_blocks));
  for (int i = 0; i < desc.n_blocks; ++i) {
    const auto& b = desc.blocks[i];
    if (b.kind == FLYX_BLOCK_MOE && b.moe.has_mlp) beside.at(size_t(b.moe.mlp)) = true;
  }
  auto target_hc = [&](int j, int phase) {
    return j >= 0 && !draft[size_t(j)] && desc.blocks[j].kind == FLYX_BLOCK_HC && desc.blocks[j].hc.phase == phase;
  };
  std::vector<bool> drafter_own_io(size_t(desc.n_blocks), false);
  int first_embed = -1, first_head = -1;
  for (int i = 0; i < desc.n_blocks; ++i) {
    if (first_embed < 0 && desc.blocks[i].kind == FLYX_BLOCK_EMBED) first_embed = i;
    if (first_head < 0 && desc.blocks[i].kind == FLYX_BLOCK_HEAD) first_head = i;
  }
  for (int i = 0; i < desc.n_blocks; ++i) {
    const auto& b = desc.blocks[i];
    if (b.kind == FLYX_BLOCK_KV_SHARED_MTP && b.kv_shared_mtp.head >= 0 && b.kv_shared_mtp.head < desc.n_blocks &&
        b.kv_shared_mtp.head != b.kv_shared_mtp.target_head) {
      drafter_own_io[size_t(b.kv_shared_mtp.head)] = true;
    } else if (b.kind == FLYX_BLOCK_MTP) {
      if (b.mtp.embed >= 0 && b.mtp.embed < desc.n_blocks && b.mtp.embed != first_embed)
        drafter_own_io[size_t(b.mtp.embed)] = true;
      if (b.mtp.head >= 0 && b.mtp.head < desc.n_blocks && b.mtp.head != first_head)
        drafter_own_io[size_t(b.mtp.head)] = true;
    }
  }
  auto skipped = [&](int i) { return draft[size_t(i)] || beside[size_t(i)] || drafter_own_io[size_t(i)]; };
  bool awaiting_ffn = false;
  int last_body = -1;  // the mixer or FFN last placed
  for (int i = 0; i < desc.n_blocks; ++i) {
    if (skipped(i)) continue;
    const auto& b = desc.blocks[i];
    if (b.kind == FLYX_BLOCK_EMBED) {
      layers.front().blocks.push_back(i);
    } else if (b.kind == FLYX_BLOCK_HEAD) {
      heads.push_back(i);
    } else if (target_hc(i, FLYX_HC_COLLAPSE)) {
      // output_hc's COLLAPSE: the head's input, run in the head's step (regions/step_spans.h), so the head's layer.
      // A drafter's own COLLAPSE (MTP's hc_head) runs in its draft and is the drafter's.
      heads.push_back(i);
    } else if (target_hc(i, FLYX_HC_READ)) {
      // A body's READ joins the body's layer with it (below).  The head's (the next block read is the head), its input
      // as output_hc's COLLAPSE is, joins the head's layer; any other READ is in no layer.
      int next = i + 1;
      while (next < desc.n_blocks && skipped(next)) ++next;
      if (next < desc.n_blocks && desc.blocks[next].kind == FLYX_BLOCK_HEAD) heads.push_back(i);
    } else if (target_hc(i, FLYX_HC_WRITE)) {
      // A body's output into the streams, right after it (open's rule: abi_checks.h hc_read_write_refusal): the tail
      // of its body's layer (an MoE's beside MLP comes after it).
      layers.back().blocks.push_back(i);
    } else {
      const bool mixer = is_mixer(b);
      if (!mixer && !is_ffn(b)) continue;
      if (mixer || !awaiting_ffn) layers.push_back({WeightLayerKind::dense_layer, {}});
      // A body's leads, in block order: its input from the streams, the HC MIX or READ right before it, and a mixer's
      // PLE (its per-layer embedding's weights; the table is the model's) right before that, or right before the mixer
      // itself without one.
      const int mix = target_hc(i - 1, FLYX_HC_MIX) || target_hc(i - 1, FLYX_HC_READ) ? i - 1 : -1;
      const int lead = mix >= 0 ? mix - 1 : i - 1;
      if (mixer && lead >= 0 && !draft[size_t(lead)] && desc.blocks[lead].kind == FLYX_BLOCK_PLE)
        layers.back().blocks.push_back(lead);
      if (mix >= 0) layers.back().blocks.push_back(mix);
      layers.back().blocks.push_back(i);
      last_body = i;
      if (b.kind == FLYX_BLOCK_MOE && b.moe.has_mlp) layers.back().blocks.push_back(b.moe.mlp);
      awaiting_ffn = mixer;
    }
  }
  layers.push_back({WeightLayerKind::head, std::move(heads)});
  return layers;
}

}  // namespace flyx::cuda
