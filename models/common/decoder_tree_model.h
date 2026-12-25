// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Base class for architectures whose ModelTree and ResourceManifest delegate to DecoderTree.
#pragma once

#include <span>
#include <string>
#include <utility>
#include <vector>

#include "models/common/decoder_tree.h"
#include "models/drafters/registry.h"
#include "models/model.h"

namespace flyx::models::common {

class DecoderTreeModel : public Model {
 public:
  using Model::Model;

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
  // The tree's blocks (DecoderTreeSpec): layer i's mixer and FFN (ffns[i] -1: none), and where the model has them,
  // the blocks each layer runs beside those (layer_extras: empty, or one list a layer: the blocks before and after its
  // mixer, then before and after its FFN where it has one) and the head's (head_extras, run before it); `stem`: blocks
  // the programs run after the embedding, which hold no weights.
  void init_decoder_tree(std::string name, int embed_block, int head_block, std::vector<int> mixers,
                         std::vector<int> ffns, bool paged_copy = false, bool require_kv_geometry = true,
                         std::vector<std::vector<int>> layer_extras = {}, std::vector<int> head_extras = {},
                         std::vector<int> stem = {}) {
    tree_name_ = std::move(name);
    tree_embed_ = embed_block;
    tree_head_ = head_block;
    tree_mixers_ = std::move(mixers);
    tree_ffns_ = std::move(ffns);
    tree_pass_ = make_pass_layers(desc(), embed_block, head_block);
    tree_paged_copy_ = paged_copy;
    tree_require_kv_geometry_ = require_kv_geometry;
    tree_layer_extras_ = std::move(layer_extras);
    tree_head_extras_ = std::move(head_extras);
    tree_stem_ = std::move(stem);
  }

  void init_decoder_tree_pairs(std::string name, int embed_block, int head_block, std::span<const int> layers,
                               bool paged_copy = false, bool require_kv_geometry = true) {
    std::vector<int> mixers, ffns;
    mixers.reserve(layers.size() / 2);
    ffns.reserve(layers.size() / 2);
    for (size_t i = 0; i < layers.size(); i += 2) {
      mixers.push_back(layers[i]);
      ffns.push_back(layers[i + 1]);
    }
    init_decoder_tree(std::move(name), embed_block, head_block, std::move(mixers), std::move(ffns), paged_copy,
                      require_kv_geometry);
  }

  const interfaces::ModelPassLayers& tree_pass() const { return tree_pass_; }

  // The plain decoder's programs over the blocks init_decoder_tree took: embed, the stem, each layer's mixer then FFN
  // (each between its extras) with `reg`'s taps after it, the head's extras, head.  The prompt pass; and plain
  // decoding (width 0), a round of given drafts (prompt lookup) or of drafter `d`'s.
  std::vector<flyx_node> decoder_prefill_program(const drafters::DrafterRegistry& reg) const {
    std::vector<flyx_node> p;
    p.push_back({FLYX_NODE_RUN, tree_embed_, 0, 0});
    add_decoder_layers(&p, reg);
    reg.emit_contexts(&p);
    p.push_back({FLYX_NODE_RUN, tree_head_, 1, 0});
    return p;
  }
  std::vector<flyx_node> decoder_round_program(const drafters::DrafterRegistry& reg, int width, int d,
                                               bool given) const {
    std::vector<flyx_node> p;
    if (width > 0)
      p.push_back(given ? flyx_node{FLYX_NODE_GIVEN, -1, width, 0}
                        : flyx_node{FLYX_NODE_DRAFT, drafters_.at(size_t(d)).block, width, 0});
    p.push_back({FLYX_NODE_RUN, tree_embed_, 0, 0});
    add_decoder_layers(&p, reg);
    p.push_back({FLYX_NODE_RUN, tree_head_, 0, 0});
    p.push_back({FLYX_NODE_ACCEPT, -1, width, 0});
    p.push_back({FLYX_NODE_COMMIT, -1, 0, 0});
    reg.emit_contexts(&p);
    return p;
  }

 private:
  // What runs between the embedding and the head.
  void add_decoder_layers(std::vector<flyx_node>* p, const drafters::DrafterRegistry& reg) const {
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
      reg.emit_taps(p, int(i) + 1);
    }
    for (int b : tree_head_extras_) run(b);
  }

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
  int tree_embed_ = -1, tree_head_ = -1;
  std::vector<int> tree_mixers_, tree_ffns_;
  std::vector<std::vector<int>> tree_layer_extras_;
  std::vector<int> tree_head_extras_, tree_stem_;
  interfaces::ModelPassLayers tree_pass_{};
  bool tree_paged_copy_ = false;
  bool tree_require_kv_geometry_ = true;
  DecoderTree tree_;
};

}  // namespace flyx::models::common
