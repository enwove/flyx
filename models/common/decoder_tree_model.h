// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Base class for architectures whose ModelTree and ResourceManifest delegate to DecoderTree.
#pragma once

#include <algorithm>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "models/common/decoder_tree.h"
#include "models/common/program_model.h"

namespace flyx::models::common {

class DecoderTreeModel : public ProgramModel {
 public:
  using ProgramModel::ProgramModel;

  int target_layers() const override { return static_cast<int>(spec_.layers.size()); }
  interfaces::LayerBlocks layer_blocks(int layer) const override {
    if (layer < 0 || layer >= target_layers()) return {};
    return mixer_and_ffn(desc(), spec_.layers[static_cast<size_t>(layer)]);
  }

  const interfaces::ModuleNode* model_tree() const override { return tree_.tree(desc(), spec_); }
  interfaces::GeneratedManifest generate_tree_manifest(const interfaces::ManifestRequest& request,
                                                       const interfaces::ManifestGenOptions& opts = {}) const override {
    return tree_.manifest(desc(), spec_, request, opts);
  }
  interfaces::ResourceManifest resource_manifest(const interfaces::ManifestRequest& request) const override {
    return generate_tree_manifest(request).manifest;
  }

 protected:
  // The model's blocks beside embed_ and head_, which give the spec its pass: called once every block is built and the
  // drafters are attached.
  void init_decoder_tree(DecoderTreeSpec spec) {
    spec_ = std::move(spec);
    spec_.pass = make_pass_layers(desc(), embed_, head_);
    spec_.contexts_after_head = tap_objects_;
    if (!tap_objects_) return;
    spec_.taps = feature_taps([&](int block) {
      return std::any_of(spec_.layers.begin(), spec_.layers.end(), [&](const auto& l) { return l.front() == block; });
    });
  }

  // The stem, each layer's blocks with the drafters' taps around them, then what runs before the head.
  void add_layers(std::vector<flyx_node>* p, bool prefill) const override {
    const auto run = [p](std::span<const int> blocks, int flags = 0) {
      for (const int b : blocks) p->push_back({FLYX_NODE_RUN, b, 0, flags});
    };
    run(spec_.stem);
    const int layers = target_layers(), read = prefill ? layers_with_state() : layers;
    for (int i = 0; i < layers; ++i) {
      const std::vector<int>& layer = spec_.layers[size_t(i)];
      const int flags = i < read ? 0 : FLYX_RUN_SAMPLED;
      const auto mixer = std::find(layer.begin(), layer.end(), layer_blocks(i).mixer);
      drafters_reg_.emit_pre_visit_taps(p, i);
      run({layer.begin(), mixer}, flags);
      drafters_reg_.emit_block_input_taps(p, i);
      run({mixer, layer.end()}, flags);
      drafters_reg_.emit_taps(p, i + 1);
    }
    run(spec_.head_extras);
    drafters_reg_.emit_post_norm_taps(p);
  }

 private:
  // The layers up to the last that keeps a state of its own.  Those after it attend to other layers' K/V (Gemma 4's
  // E2B and E4B: transformers' kv_shared_layers, the cross decoder of YOCO), so nothing but the head reads their rows,
  // and a prompt pass runs them only where it samples.
  int layers_with_state() const {
    int n = target_layers();
    const auto shares = [&](int layer) {
      const flyx_block& b = desc().blocks[layer_blocks(layer).mixer];
      return b.kind == FLYX_BLOCK_ATTN && b.attn.kv_shared;
    };
    while (n > 0 && shares(n - 1)) --n;
    return n;
  }

  DecoderTreeSpec spec_;
  DecoderTree tree_;
};

}  // namespace flyx::models::common
