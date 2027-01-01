// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NemoChonk's ModelTree and its manifests on every file set of the tiny fixtures tests/e2e/make_nemochonk.py makes, by
// the tensors' names (tests/models/tree_by_name.h), and what is its own: the arrays' blocks as the tree's layers with
// the MTP's sidecar or without, DSA's selection of the file's attention.indexer.top_k single tokens, and the MTP's
// parts (Nano's side norm, ffn_pre_exp_norm, with its context).
//
//   nemochonk_tree_test <nemochonk assets dir>
//   nemochonk_tree_test <a NemoChonk GGUF's first shard> [its mtp-*.gguf]
//     the same checks on a real file, and what a 32K session of it takes, by object kind
#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

#include "core/interfaces/model.h"
#include "core/interfaces/model_tree.h"
#include "models/drafters/drafter_tree.h"
#include "tests/common/check.h"
#include "tests/models/nemochonk_files.h"
#include "tests/models/open_files.h"
#include "tests/models/tree_by_name.h"

using namespace flyx;
using namespace flyx::test::by_name;
using flyx::test::check;
using flyx::test::open_files;
using flyx::test::Opened;
using flyx::test::nemochonk::file_sets;
using flyx::test::nemochonk::Flavour;
using flyx::test::nemochonk::kFlavours;

namespace {

// The MTP's parts name its blocks: the attention and the MTP block, then the experts and the MLP beside them; its
// routed experts in MXFP4 are the drafter's ModuleKind::moe child, at the layer past the trunk's.
void check_mtp(const std::string& what, const interfaces::Model& m) {
  const flyx_model_desc& d = m.desc();
  const int block = mtp_block(d);
  const ModuleNode* tree = m.model_tree();
  const ModuleNode* drafter = tree ? child(*tree, ModuleKind::drafter) : nullptr;
  check(block >= 0 && drafter, what + "an MTP block, and its node");
  if (block < 0 || !drafter) return;
  const int layers = int(child(*tree, ModuleKind::sequence)->children.size());
  const bool routed = models::drafters::mtp_routed_experts(d, block);
  const Named n = by_name(d, layers, routed);
  const auto parts = models::drafters::drafter_weight_parts(d, [&](int w) { return packed_weight_bytes(d, w); });
  const flyx_mtp_block& b = d.blocks[block].mtp;
  std::vector<int> layer_blocks{b.mlp, d.blocks[b.mlp].moe.mlp};
  std::sort(layer_blocks.begin(), layer_blocks.end());
  check(parts.size() == 2 && parts[0].blocks == std::vector<int>{b.attn, block} && parts[1].blocks == layer_blocks,
        what + "the MTP's parts: its attention with the MTP block, its experts with the MLP beside them");
  for (const char* name : {"ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_latent_down.weight",
                           "ffn_latent_up.weight", "ffn_routed_norm.weight", "ffn_up_shexp.weight",
                           "ffn_down_shexp.weight", "indexer.proj.weight", "nextn.eh_proj.weight"})
    check(n.drafter_names.count(name) == 1, what + "the MTP's weights: " + name);
  check(int(n.drafter_names.count("ffn_pre_exp_norm.weight")) == b.has_side,
        what + "the MTP's side norm, where it has one");
  const ModuleNode* routed_node = child(*drafter, ModuleKind::moe);
  const flyx_tensor_view* bank = d.weights[d.blocks[b.mlp].moe.gate_up].t;
  check(routed == (bank->dtype == FLYX_DT_GGML_MXFP4),
        what + "the MTP's routed experts an expert layer of their own exactly where they are MXFP4");
  check(routed ? routed_node != nullptr && routed_node->physical_layer == layers &&
                     int(routed_node->children.size()) == d.blocks[b.mlp].moe.n_experts
               : routed_node == nullptr,
        what + "the MTP's routed experts: the drafter's expert layer, one past the trunk's, where they are one");
}

// The fixture's attention.indexer.top_k.
constexpr int kTopK = 8;

void test_flavour(const std::string& dir, const Flavour& f) {
  std::string arrays;  // the flavour's blocks as tree_kinds writes them
  for (const std::string& b : f.blocks) arrays += b + " ";
  const auto sets = file_sets(dir, f);
  for (const auto& [set, paths] : sets) {
    const std::vector<std::string> sidecars(paths.begin() + 1, paths.end());
    const std::string what = std::string(f.name) + " " + set + ": ", trunk = paths[0];
    const Opened o = open_files(trunk, sidecars);
    check(o.model != nullptr, what + "opens: " + o.error);
    if (!o.model) continue;
    check_tree(what, *o.model, /*mtp=*/true);
    check_mtp(what, *o.model);
    const std::string kinds = tree_kinds(*o.model);
    check(kinds == arrays, what + "the arrays' blocks: " + kinds);
    const flyx_model_desc& d = o.model->desc();
    for (int i = 0; i < d.n_blocks; ++i)
      if (d.blocks[i].kind == FLYX_BLOCK_ATTN)
        check(d.blocks[i].attn.token_budget == kTopK, what + "the selection keeps the file's top_k");
    if (sidecars.empty()) continue;
    const Opened alone = open_files(trunk);  // the trunk's objects without a drafter's
    check(alone.model != nullptr, what + "opens without its sidecar: " + alone.error);
    if (!alone.model) continue;
    check_tree(what + "without its sidecar: ", *alone.model, /*mtp=*/false);
    const std::string alone_kinds = tree_kinds(*alone.model);
    check(alone_kinds == arrays, what + "without its sidecar, the arrays' blocks: " + alone_kinds);
  }
  check(sets.size() == 3, std::string(f.name) + ": its three file sets");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 3) {
    std::fprintf(stderr, "usage: nemochonk_tree_test <nemochonk assets dir> | <GGUF> [<mtp GGUF>]\n");
    return 2;
  }
  try {
    if (std::filesystem::is_directory(argv[1])) {
      for (const Flavour& f : kFlavours) test_flavour(argv[1], f);
    } else {
      const Opened o = open_files(argv[1], std::vector<std::string>(argv + 2, argv + argc));
      check(o.model != nullptr, "opens: " + o.error);
      if (o.model) {
        const bool mtp = std::string(o.model->drafter()) == "mtp";
        const Totals t = check_tree("", *o.model, mtp);
        if (mtp) check_mtp("", *o.model);
        std::printf("a session of %lld positions, GB: %.2f beside the experts, %.2f of experts as stored, "
                    "%.2f of drafter, %.2f of K/V\n",
                    static_cast<long long>(kContext), t.dense / 1e9, t.experts / 1e9, t.drafter / 1e9, t.kv / 1e9);
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return flyx::test::finish("nemochonk_tree");
}
