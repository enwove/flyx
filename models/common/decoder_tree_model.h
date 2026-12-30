// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Base class for architectures whose ModelTree and ResourceManifest delegate to DecoderTree.
#pragma once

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

  int target_layers() const override { return static_cast<int>(tree_mixers_.size()); }
  interfaces::LayerBlocks layer_blocks(int layer) const override {
    if (layer < 0 || static_cast<size_t>(layer) >= tree_mixers_.size()) return {};
    const int32_t ffn = static_cast<size_t>(layer) < tree_ffns_.size() ? tree_ffns_[static_cast<size_t>(layer)] : -1;
    return {tree_mixers_[static_cast<size_t>(layer)], ffn};
  }

  const interfaces::ModuleNode* model_tree() const override { return tree_.tree(desc(), tree_spec()); }
  interfaces::GeneratedManifest generate_tree_manifest(const interfaces::ManifestRequest& request,
                                                       const interfaces::ManifestGenOptions& opts = {}) const override {
    return tree_.manifest(desc(), tree_spec(), request, opts);
  }
  interfaces::ResourceManifest resource_manifest(const interfaces::ManifestRequest& request) const override {
    return generate_tree_manifest(request).manifest;
  }

 protected:
  // The tree's blocks beside embed_ and head_ (DecoderTreeSpec): layer i's mixer and FFN (ffns[i] -1: none), and where
  // the model has them, the blocks each layer runs beside those (layer_extras: empty, or one list a layer: the blocks
  // before and after its mixer, then before and after its FFN where it has one) and the head's (head_extras, run before
  // it); `stem`: blocks the programs run after the embedding, which hold no weights.
  void init_decoder_tree(std::string name, std::vector<int> mixers, std::vector<int> ffns, bool paged_copy = false,
                         bool require_kv_geometry = true, std::vector<std::vector<int>> layer_extras = {},
                         std::vector<int> head_extras = {}, std::vector<int> stem = {}) {
    tree_name_ = std::move(name);
    tree_mixers_ = std::move(mixers);
    tree_ffns_ = std::move(ffns);
    tree_pass_ = make_pass_layers(desc(), embed_, head_);
    tree_paged_copy_ = paged_copy;
    tree_require_kv_geometry_ = require_kv_geometry;
    tree_layer_extras_ = std::move(layer_extras);
    tree_head_extras_ = std::move(head_extras);
    tree_stem_ = std::move(stem);
  }

  void init_decoder_tree_pairs(std::string name, std::span<const int> layers, bool paged_copy = false,
                               bool require_kv_geometry = true) {
    std::vector<int> mixers, ffns;
    mixers.reserve(layers.size() / 2);
    ffns.reserve(layers.size() / 2);
    for (size_t i = 0; i < layers.size(); i += 2) {
      mixers.push_back(layers[i]);
      ffns.push_back(layers[i + 1]);
    }
    init_decoder_tree(std::move(name), std::move(mixers), std::move(ffns), paged_copy, require_kv_geometry);
  }

  const interfaces::ModelPassLayers& tree_pass() const { return tree_pass_; }

  // The stem, then each layer's mixer and FFN (each between its extras) with the drafters' taps after it, then the
  // head's extras.
  void add_layers(std::vector<flyx_node>* p, bool /*prefill*/) const override {
    const auto run = [p](int block) { p->push_back({FLYX_NODE_RUN, block, 0, 0}); };
    for (int b : tree_stem_) run(b);
    for (size_t i = 0; i < tree_mixers_.size(); ++i) {
      const std::vector<int>* around = tree_layer_extras_.empty() ? nullptr : &tree_layer_extras_[i];
      if (around) run((*around)[0]);
      run(tree_mixers_[i]);
      if (around) run((*around)[1]);
      if (tree_ffns_[i] >= 0) {
        if (around) run((*around)[2]);
        run(tree_ffns_[i]);
        if (around) run((*around)[3]);
      }
      drafters_reg_.emit_taps(p, int(i) + 1);
    }
    for (int b : tree_head_extras_) run(b);
  }

 private:
  DecoderTreeSpec tree_spec() const {
    return {.name = tree_name_,
            .mixers = tree_mixers_,
            .ffns = tree_ffns_,
            .pass = tree_pass_,
            .paged_copy = tree_paged_copy_,
            .require_kv_geometry = tree_require_kv_geometry_,
            .layer_extras = tree_layer_extras_,
            .head_extras = tree_head_extras_};
  }

  std::string tree_name_;
  std::vector<int> tree_mixers_, tree_ffns_;
  std::vector<std::vector<int>> tree_layer_extras_;
  std::vector<int> tree_head_extras_, tree_stem_;
  interfaces::ModelPassLayers tree_pass_{};
  bool tree_paged_copy_ = false;
  bool tree_require_kv_geometry_ = true;
  DecoderTree tree_;
};

}  // namespace flyx::models::common
