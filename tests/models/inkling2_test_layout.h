// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Synthetic Inkling-2 layouts for the tests of the model tree, its manifests and the planner over them: the layout's
// sizes, the shipped tree builder's tree of it (models/inkling2/model_tree.h) and the shipped generator's manifests.
// A layout's drafter is a node of its own shape and parts: a description's drafter blocks are
// drafters::paged_drafter_node's, tested in model_tree_test.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"
#include "flyx/backend_abi.h"
#include "models/common/model_tree_builder.h"
#include "models/drafters/drafter_tree.h"
#include "models/inkling2/model_tree.h"

namespace flyx::test {

// One logical visit of a physical layer.
struct InklingVisit {
  int physical_layer = 0;
  bool res_push = false;  // the visit's input rows join the AttnRes bank
  int window = 0;         // sliding-window layer: its window; 0: global
  int loop_rank = 0;      // > 0: a looped visit (loop messages, loop control)
  int n_heads = 0, n_kv = 0, head_dim = 0, d_rel = 0, conv = 0;
  int n_experts = 0, top_k = 0, inter = 0;
};

struct InklingDrafter {
  bool present = false;
  int hidden = 0, n_heads = 0, n_kv = 0, head_dim = 0, inter = 0, layers = 0, block = 0, vocab_out = 0;
  std::vector<int> window;  // per layer, 0: full
  std::vector<models::drafters::DrafterWeightPart> parts;
};

struct InklingLayout {
  int hidden = 0, vocab = 0;
  int core_start = 0, core_end = 0, n_passes = 0;
  std::vector<InklingVisit> visits;
  std::vector<uint64_t> dense_bytes;   // per physical layer: everything but the routed experts
  std::vector<uint64_t> expert_bytes;  // per physical layer: all its routed experts
  uint64_t embed_bytes = 0, head_bytes = 0;
  std::vector<models::inkling2::TapShape> taps;
  InklingDrafter drafter;
};

// 5 physical layers of 16 experts, 9 visits: a prelude of 2, a core of 2 run 3 times, a coda of 1.
inline InklingLayout small_inkling_layout(bool drafter, bool push_every_pass = true, bool all_parts_context = false) {
  InklingLayout L;
  L.hidden = 64;
  L.vocab = 100;
  L.core_start = 2;
  L.core_end = 4;
  L.n_passes = 3;
  L.dense_bytes.assign(5, 1000);
  L.expert_bytes.assign(5, 16000);
  L.embed_bytes = 5000;
  L.head_bytes = 6000;
  auto visit = [&](int layer, bool push, int window, int loop) {
    InklingVisit v;
    v.physical_layer = layer;
    v.res_push = push;
    v.window = window;
    v.loop_rank = loop;
    v.n_heads = 4, v.n_kv = 2, v.head_dim = 16, v.d_rel = 4, v.conv = 4;
    v.n_experts = 16, v.top_k = 2, v.inter = 32;
    L.visits.push_back(v);
  };
  visit(0, true, 8, 0);
  visit(1, false, 0, 0);
  for (int pass = 0; pass < 3; ++pass) {
    visit(2, push_every_pass || pass == 0, 8, pass > 0 ? 2 : 0);
    visit(3, false, 0, pass > 0 ? 2 : 0);
  }
  visit(4, true, 0, 0);
  if (drafter) {
    L.taps = {{3, false}, {9, true}};
    L.drafter.present = true;
    L.drafter.hidden = 64, L.drafter.n_heads = 4, L.drafter.n_kv = 2, L.drafter.head_dim = 16, L.drafter.inter = 64;
    L.drafter.layers = 2, L.drafter.block = 8, L.drafter.vocab_out = 100;
    L.drafter.window = {0, 16};
    auto part = [&](const char* name, uint64_t bytes, bool read_by_context) {
      models::drafters::DrafterWeightPart p;
      p.name = name;
      p.bytes = bytes;
      p.read_by_context = read_by_context;
      L.drafter.parts.push_back(std::move(p));
    };
    part("drafter shared", 3000, true);
    part("drafter layer 0", 2000, all_parts_context);
    part("drafter layer 1", 2000, all_parts_context);
  }
  return L;
}

// ... with weights the planner's tests stream in whole 4 KiB pages.
inline InklingLayout paged_inkling_layout(uint64_t layer_expert_bytes, bool push_every_pass) {
  InklingLayout L = small_inkling_layout(/*drafter=*/false, push_every_pass);
  L.dense_bytes.assign(5, 4096);
  L.expert_bytes.assign(5, layer_expert_bytes);
  L.embed_bytes = L.head_bytes = 16384;
  return L;
}

// The tree builder's input for a layout: a physical layer as its first visit has it, its dense bytes all on its
// attention, Q8_0 throughout.
inline models::inkling2::InklingTreeSpec inkling_tree_spec(const InklingLayout& L) {
  models::inkling2::InklingTreeSpec spec;
  spec.hidden = L.hidden;
  spec.vocab_padded = L.vocab;
  spec.vocab_unpadded = L.vocab;
  spec.core_start = L.core_start;
  spec.core_end = L.core_end;
  spec.n_passes = L.n_passes;
  spec.embed_bytes = L.embed_bytes;
  spec.head_bytes = L.head_bytes;
  spec.head_tied = L.head_bytes == 0;
  spec.taps = L.taps;
  spec.layers.resize(L.dense_bytes.size());
  std::vector<bool> seen(spec.layers.size(), false);
  for (const InklingVisit& v : L.visits) {
    spec.gate_rank = std::max(spec.gate_rank, v.loop_rank);
    const size_t p = size_t(v.physical_layer);
    models::inkling2::PhysicalLayerSpec& ls = spec.layers[p];
    ls.res_push = ls.res_push || v.res_push;
    if (seen[p]) continue;
    seen[p] = true;
    ls.physical_layer = v.physical_layer;
    ls.window = v.window;
    ls.n_heads = v.n_heads;
    ls.n_kv = v.n_kv;
    ls.head_dim = v.head_dim;
    ls.d_rel = v.d_rel;
    ls.conv = v.conv;
    ls.n_experts = v.n_experts;
    ls.top_k = v.top_k;
    ls.inter = v.inter;
    ls.attn_dense_bytes = L.dense_bytes[p];
    ls.expert_bytes = L.expert_bytes[p];
  }
  return spec;
}

inline interfaces::ModuleNode inkling_tree(const InklingLayout& L) {
  using Builder = models::common::ModelTreeBuilder;
  interfaces::ModuleNode root = models::inkling2::build_inkling_model_tree(inkling_tree_spec(L), flyx_model_desc{});
  const InklingDrafter& d = L.drafter;
  if (!d.present) return root;
  interfaces::ModuleNode dr = Builder().make_node("drafter", interfaces::ModuleKind::drafter);
  dr.id = root.children.back().id - 1;  // the id the builder leaves for a drafter, before the head's
  dr.dims.hidden = d.hidden;
  dr.dims.n_heads = d.n_heads;
  dr.dims.n_kv = d.n_kv;
  dr.dims.head_dim = d.head_dim;
  dr.dims.inter = d.inter;
  dr.dims.n_experts = d.layers;
  dr.dims.top_k = d.block;
  dr.dims.shared_inter = d.vocab_out;
  Builder::add_drafter_weight_blocks(dr, d.parts, FLYX_DT_GGML_Q8_0);
  int ordinal = 0;  // a DSpark-like drafter: a cache a layer, each the description's next drafter cache
  for (const int window : d.window) Builder::add_drafter_kv_state(dr, d.n_kv, d.head_dim, window, 1, ordinal++);
  for (size_t t = 0; t < L.taps.size(); ++t)
    Builder::add_feature_tap_input(dr, "tap_" + std::to_string(t), L.hidden, L.taps[t].after_visits, L.taps[t].normed);
  dr.outputs.push_back({"draft_tokens", interfaces::TokenIds{d.block, FLYX_DT_I32}, interfaces::ObjectKind::row_result,
                        false, 0});
  root.children.insert(root.children.end() - 1, std::move(dr));
  return root;
}

inline interfaces::ResourceManifest inkling_manifest(const InklingLayout& L, const interfaces::ManifestRequest& req) {
  interfaces::ManifestGenOptions opts;
  opts.expert_group_size = req.expert_group > 0 ? req.expert_group : 8;
  return models::inkling2::generate_manifest(inkling_tree(L), req, opts).manifest;
}

}  // namespace flyx::test
