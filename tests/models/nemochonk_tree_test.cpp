// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NemoChonk's ModelTree (models/common/decoder_tree.h, as models/nemochonk/ calls it) and its manifests, on every file
// set of the tiny fixtures tests/e2e/make_nemochonk.py makes.  What each object should hold is read from the GGUF
// names of the description's weights alone (blk.<i>.*, the MTP's block after the trunk's), never from the blocks the
// tree is built from:
//   - a layer for each block of the arrays, its mixer, then its dense FFN or its experts, or nothing (the M blocks);
//   - a layer's dense object: every weight of its block but the experts' banks, the wide residual's reads, writes,
//     retentions and side read among them; the head's: output, output_norm and hc_head_read; the embedding's:
//     token_embd; expert groups of 8 over the banks of the layers with experts, and of no other;
//   - the drafter's two parts: its context (attention with its indexer, the nextn tensors, Nano's ffn_pre_exp_norm)
//     and its layer (the router, the experts' latent weights and the shared expert beside them).  The MTP's routed
//     experts in MXFP4 are an expert layer of their own, one past the trunk's: expert groups of 8 over its banks, which
//     the drafting round's step alone reads (a prompt's manifest holds them unread, as it holds the drafter's parts);
//     in any other type they are the layer part's;
//   - so every weight of the description is in one object, and opened without the MTP's sidecar none is past the
//     layers, which are the arrays' blocks with it or without;
//   - the manifests of a prompt's passes and of rounds with and without the MTP state those objects, K and V objects of
//     the session's slots on the attention layers alone, and on those layers' steps their DSA selection (a native
//     indexer of one-token blocks keeping the file's attention.indexer.top_k) and the target cache it reads.
//
//   nemochonk_tree_test <nemochonk assets dir>
//   nemochonk_tree_test <a NemoChonk GGUF's first shard> [its mtp-*.gguf]
//     the same checks on a real file, and what a 32K session of it takes, by object kind
#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "core/interfaces/model.h"
#include "core/interfaces/model_tree.h"
#include "core/modelfile/modelfile.h"
#include "models/common/decoder_tree.h"
#include "models/common/model_tree_builder.h"
#include "models/drafters/drafter_tree.h"
#include "nlohmann/json.hpp"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using interfaces::KvHome;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::StepKind;
using models::common::packed_weight_bytes;

namespace {

constexpr int64_t kContext = 32768;
constexpr int kPassRows = 2048, kExpertGroup = 8;

// The bytes each object should have, by the weights' GGUF names.
struct Named {
  struct Layer {
    uint64_t dense = 0, experts = 0;
    bool attention = false, dense_ffn = false;
  };
  std::vector<Layer> layers;
  uint64_t embed = 0, head = 0, drafter_context = 0, drafter_layer = 0, drafter_experts = 0;
  std::set<std::string> drafter_names, unknown;
};

bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

// `routed`: the MTP's routed experts are an expert layer of their own (drafters::mtp_routed_experts).
Named by_name(const flyx_model_desc& d, int n_layers, bool routed) {
  Named n;
  n.layers.resize(size_t(n_layers));
  for (int w = 0; w < d.n_weights; ++w) {
    std::string name = d.weights[w].t->name;
    const uint64_t packed = packed_weight_bytes(d, w);
    const size_t blk = name.rfind("blk.");  // a sidecar's tensors carry its companion's prefix
    if (blk == std::string::npos) {
      // The two tables unpadded, output_norm as float32; the head's read as any weight beside them.
      if (name == "token_embd.weight") n.embed += models::common::sizing::align256(d.weights[w].t->nbytes);
      else if (name == "output.weight") n.head += models::common::sizing::align256(d.weights[w].t->nbytes);
      else if (name == "output_norm.weight") n.head += models::common::norm_vector_bytes(d.weights[w].t);
      else if (name == "hc_head_read.weight") n.head += packed;
      else n.unknown.insert(name);
      continue;
    }
    name = name.substr(blk + 4);
    const int layer = std::stoi(name);
    name = name.substr(name.find('.') + 1);
    if (layer < n_layers) {
      Named::Layer& l = n.layers[size_t(layer)];
      const bool bank = has(name, "_exps.");
      (bank ? l.experts : l.dense) += bank ? models::common::tensor_bytes(d, w) : packed;
      l.attention |= has(name, "indexer.");
      l.dense_ffn |= name == "ffn_up.weight";
    } else if (layer == n_layers) {
      n.drafter_names.insert(name);
      if (routed && has(name, "_exps.")) {
        n.drafter_experts += models::common::tensor_bytes(d, w);
        continue;
      }
      const bool of_layer = (name.starts_with("ffn_") && name != "ffn_pre_exp_norm.weight") || has(name, "exp_probs_b");
      // ffn_norm norms the experts' rows and the shared expert's: a weight of both blocks, packed with each.
      (of_layer ? n.drafter_layer : n.drafter_context) += name == "ffn_norm.weight" ? 2 * packed : packed;
    } else {
      n.unknown.insert(d.weights[w].t->name);
    }
  }
  return n;
}

const ModuleNode* child(const ModuleNode& n, ModuleKind kind) {
  for (const ModuleNode& c : n.children)
    if (c.kind == kind) return &c;
  return nullptr;
}

// A layer's kind in the fixture's letters: "*" attention or "M" a gated delta product, then "E" experts, "-" a dense
// FFN or nothing.
std::string layer_kind(const ModuleNode& layer) {
  std::string s;
  for (const ModuleNode& c : layer.children)
    s += c.kind == ModuleKind::attention ? "*" : c.kind == ModuleKind::gdn ? "M" : c.kind == ModuleKind::moe ? "E" :
         c.kind == ModuleKind::mlp ? "-" : "?";
  return s;
}
std::string layer_kind(const Named::Layer& l) {
  return std::string(l.attention ? "*" : "M") + (l.experts ? "E" : l.dense_ffn ? "-" : "");
}

ManifestRequest request(ManifestPhase phase, int round_rows, bool speculation, int attention_layers) {
  auto g = std::make_shared<interfaces::SessionKvGeometry>();
  g->kv_cap = kContext + 2 * FLYX_MAX_ROWS;
  g->rows_cap = kPassRows;
  g->wide_rows = FLYX_MAX_ROWS;
  g->cache_home.assign(size_t(attention_layers), KvHome::paged);
  ManifestRequest r;
  r.phase = phase;
  r.context = kContext;
  r.speculation = speculation;
  r.kv_format = kv_storage::KvFormat::binary16;  // the model's default
  r.expert_group = kExpertGroup;
  r.kv_geometry = std::move(g);
  if (phase == ManifestPhase::prefill) r.rows = 2 * kPassRows, r.pass_rows = kPassRows;
  else r.round_rows = round_rows;
  return r;
}

struct Totals {
  uint64_t dense = 0, experts = 0, drafter = 0, kv = 0;
};

// The manifest's objects and steps against the names' (`n`), the MTP's parts and expert layer where the request drafts.
// `prompt`: the manifest is a prompt's passes, which hold the drafter's objects without a drafting round to read them.
Totals check_manifest(const std::string& what, const ResourceManifest& m, const Named& n, int keep, bool drafts,
                      bool prompt) {
  Totals t;
  check(m.refusal.empty() && !m.objects.empty() && !m.steps.empty(), what + "a manifest (" + m.refusal + ")");
  check(interfaces::fixed_objects_refusal(m).empty(), what + "its keys are distinct");
  // The trunk's layers, then the drafter's expert layer (index n.layers.size()).
  const size_t drafter_layer = n.layers.size();
  std::vector<uint64_t> dense(n.layers.size(), 0), experts(n.layers.size() + 1, 0);
  std::vector<uint32_t> next_expert(n.layers.size() + 1, 0);
  std::vector<uint64_t> drafter;
  uint64_t embed = 0, head = 0;
  std::vector<uint64_t> kv(n.layers.size(), 0);
  bool owned = true, grouped = true;
  for (const ResourceObject& o : m.objects) {
    const bool of_layer = o.owner.kind == OwnerKind::layer && size_t(o.owner.index) < n.layers.size();
    switch (o.kind) {
      case ObjectKind::dense_weights:
        owned = owned && of_layer && dense[size_t(o.owner.index)] == 0;
        if (of_layer) dense[size_t(o.owner.index)] += o.bytes;
        break;
      case ObjectKind::expert_group: {
        const bool of_drafter = drafts && o.owner.kind == OwnerKind::layer && size_t(o.owner.index) == drafter_layer;
        owned = owned && (of_layer || of_drafter);
        if (!of_layer && !of_drafter) break;
        grouped = grouped && o.expert_first == next_expert[size_t(o.owner.index)] && o.expert_count == kExpertGroup;
        next_expert[size_t(o.owner.index)] += o.expert_count;
        experts[size_t(o.owner.index)] += o.bytes;
        break;
      }
      case ObjectKind::embed_weights: embed += o.bytes; break;
      case ObjectKind::head_weights: head += o.bytes; break;
      case ObjectKind::drafter_weights: drafter.push_back(o.bytes); break;
      case ObjectKind::kv_exact:
        if (o.owner.kind == OwnerKind::visit && size_t(o.owner.index) < n.layers.size())
          kv[size_t(o.owner.index)] += o.bytes;
        t.kv += o.bytes;
        break;
      default: break;
    }
  }
  check(owned, what + "a dense object a layer, and expert groups of layers (the drafter's past them where it drafts)");
  check(grouped, what + "expert groups of 8, one after another");
  // One K/V head of 256 in binary16: K's rows and V's.
  const uint64_t kv_bytes = uint64_t(kContext + 2 * FLYX_MAX_ROWS) * 256 * 2 * 2;
  bool same = true, cached = true;
  for (size_t i = 0; i < n.layers.size(); ++i) {
    const Named::Layer& l = n.layers[i];
    same = same && dense[i] == l.dense && experts[i] == l.experts;
    cached = cached && kv[i] == (l.attention ? kv_bytes : 0);
    t.dense += dense[i], t.experts += experts[i];
  }
  check(same, what + "each layer's dense object and expert groups: its block's weights by name");
  check(embed == n.embed && head == n.head,
        what + "the embedding's object token_embd, the head's output, output_norm and hc_head_read");
  t.dense += embed + head;
  check(cached, what + "each attention layer's K and V, " + std::to_string(kv_bytes) + " bytes, and no other layer's");
  if (drafts)
    check(drafter == std::vector<uint64_t>{n.drafter_context, n.drafter_layer},
          what + "the MTP's context and layer parts, its routed experts in neither");
  check(experts[drafter_layer] == (drafts ? n.drafter_experts : 0),
        what + "the MTP's routed experts: expert groups of a layer past the trunk's, where it drafts");
  for (uint64_t b : drafter) t.drafter += b;
  t.drafter += experts[drafter_layer];

  check(m.kv_indexers.size() == 1 && m.kv_indexers[0].native && m.kv_indexers[0].valid() &&
            m.kv_indexers[0].block_tokens == 1 && m.kv_indexers[0].keep_blocks == keep &&
            !m.kv_indexers[0].has_low_bit_copy(),
        what + "one selection: DSA's, " + std::to_string(keep) + " single tokens kept");
  std::vector<int> cache(n.layers.size(), -1);
  for (size_t i = 0, next = 0; i < n.layers.size(); ++i)
    if (n.layers[i].attention) cache[i] = int(next++);
  std::vector<int> layer_steps(n.layers.size(), 0);
  bool stamped = true, own_groups = true;
  int drafter_group_reads = 0;
  for (const interfaces::ResourceStep& s : m.steps) {
    // A layer's step reads its own layer's expert groups, the drafting round's the drafter's, and no other step any.
    const int reads = s.kind == StepKind::layer ? s.physical_layer :
                      s.kind == StepKind::drafter_round ? int(drafter_layer) : -2;
    for (const interfaces::StepUse& u : s.uses) {
      const ResourceObject& o = m.objects[size_t(u.object)];
      if (o.kind != ObjectKind::expert_group) continue;
      own_groups = own_groups && o.owner.index == reads;
      drafter_group_reads += size_t(o.owner.index) == drafter_layer;
    }
    if (s.kind == StepKind::layer && s.physical_layer >= 0 && size_t(s.physical_layer) < n.layers.size()) {
      ++layer_steps[size_t(s.physical_layer)];
      const int c = cache[size_t(s.physical_layer)];
      stamped = stamped && s.kv_indexer == (c < 0 ? -1 : 0) && s.indexed_cache == c;
      continue;
    }
    stamped = stamped && s.kind != StepKind::layer && s.kv_indexer == -1;
  }
  check(stamped && std::all_of(layer_steps.begin(), layer_steps.end(), [](int k) { return k > 0; }),
        what + "every layer has steps, each attention layer's naming its selection and its cache");
  check(own_groups, what + "a layer's step reads its own expert groups, the drafting round's the MTP's, no other any");
  const bool rounds = drafts && !prompt;
  check(rounds ? drafter_group_reads == int(next_expert[drafter_layer] / kExpertGroup) : drafter_group_reads == 0,
        what + "the drafting round reads each of the MTP's expert groups once; a prompt's steps none");
  return t;
}

// The tree of `m` and its manifests against its weights' names.  `mtp`: it drafts with its MTP layer.
Totals check_tree(const std::string& what, const interfaces::Model& m, bool mtp) {
  const flyx_model_desc& d = m.desc();
  Totals t;
  const ModuleNode* tree = m.model_tree();
  check(tree != nullptr && m.model_tree_refusal().empty(), what + "a tree: " + m.model_tree_refusal());
  if (!tree) return t;
  const ModuleNode* body = child(*tree, ModuleKind::sequence);
  const ModuleNode* drafter = child(*tree, ModuleKind::drafter);
  check(body != nullptr && (drafter != nullptr) == mtp, what + "its layers, and a drafter's node where it drafts");
  if (!body) return t;
  int block = 0;
  while (block < d.n_blocks && d.blocks[block].kind != FLYX_BLOCK_MTP) ++block;
  const bool routed = mtp && block < d.n_blocks && models::drafters::mtp_routed_experts(d, block);
  const Named n = by_name(d, int(body->children.size()), routed);
  check(n.unknown.empty(), what + "every weight's name is a layer's, the MTP's, the embedding's or the head's" +
                               (n.unknown.empty() ? "" : ": not " + *n.unknown.begin()));
  // Without the MTP no weight is past the layers: a tree a layer short would leave the last one's there.
  check(mtp || n.drafter_names.empty(),
        what + "no weight past the tree's layers without an MTP" +
            (n.drafter_names.empty() ? "" : ": blk." + std::to_string(n.layers.size()) + "." +
                                                *n.drafter_names.begin()));
  std::string kinds, want;
  for (size_t i = 0; i < n.layers.size(); ++i) {
    kinds += layer_kind(body->children[i]) + " ";
    want += layer_kind(n.layers[i]) + " ";
  }
  check(kinds == want, what + "each layer's mixer, then its FFN where it has one: " + kinds + "for " + want);

  // The MTP's parts name its blocks: the attention and the MTP block, then the experts and the MLP beside them; its
  // routed experts in MXFP4 are the drafter's ModuleKind::moe child, at the layer past the trunk's.
  if (mtp) {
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
    check(routed ? routed_node != nullptr && routed_node->physical_layer == int(n.layers.size()) &&
                       int(routed_node->children.size()) == d.blocks[b.mlp].moe.n_experts
                 : routed_node == nullptr,
          what + "the MTP's routed experts: the drafter's expert layer, one past the trunk's, where they are one");
  }

  int keep = 0, attention_layers = 0;
  for (int i = 0; i < d.n_blocks; ++i)
    if (d.blocks[i].kind == FLYX_BLOCK_ATTN) keep = d.blocks[i].attn.token_budget;
  for (const Named::Layer& l : n.layers) attention_layers += l.attention;
  const auto manifest = [&](ManifestPhase phase, int rows, bool speculation) {
    return m.generate_tree_manifest(request(phase, rows, speculation, attention_layers)).manifest;
  };
  t = check_manifest(what + "a prompt: ", manifest(ManifestPhase::prefill, 0, mtp), n, keep, mtp, true);
  check_manifest(what + "one row a round: ", manifest(ManifestPhase::decode, 1, false), n, keep, false, false);
  if (mtp) check_manifest(what + "drafting rounds: ", manifest(ManifestPhase::decode, 4, true), n, keep, true, false);
  return t;
}

// A model and the file it maps (declared first: it outlives the model).
struct Opened {
  std::unique_ptr<ModelFile> file = std::make_unique<ModelFile>();
  std::unique_ptr<interfaces::Model> model;
  std::string error;
};

Opened open(const std::string& path, const std::vector<std::string>& sidecars) {
  Opened r;
  if (!r.file->open(path, &r.error)) return r;
  for (const std::string& s : sidecars)
    if (!r.file->add(s, &r.error, {}, ModelFile::CompanionRole::Drafter)) return r;
  r.model = interfaces::open_model(*r.file, {}, &r.error);
  return r;
}

// The fixture's flavours: each block's kind (make_nemochonk.py's), and attention.indexer.top_k.
struct Flavour {
  const char* name;
  std::string kinds;
};
const Flavour kFlavours[] = {{"nano", "M- M *E ME M *E ME M- "}, {"flash", "M- M *E ME ME M *E ME M- "}};
constexpr int kTopK = 8;

// Each layer of the tree of `m`: its mixer, then its FFN where it has one (layer_kind), a space after each.
std::string tree_kinds(const interfaces::Model& m) {
  std::string kinds;
  if (const ModuleNode* tree = m.model_tree())
    if (const ModuleNode* body = child(*tree, ModuleKind::sequence))
      for (const ModuleNode& layer : body->children) kinds += layer_kind(layer) + " ";
  return kinds;
}

void test_flavour(const std::string& dir, const Flavour& f) {
  const auto golden = nlohmann::json::parse(std::ifstream(dir + "/golden_nemochonk_" + f.name + ".json"));
  int sets = 0;
  for (const auto& [set, names] : golden.at("files").items()) {
    ++sets;
    std::vector<std::string> sidecars;
    for (size_t i = 1; i < names.size(); ++i) sidecars.push_back(dir + "/" + names[i].get<std::string>());
    const std::string what = std::string(f.name) + " " + set + ": ", trunk = dir + "/" + names[0].get<std::string>();
    const Opened o = open(trunk, sidecars);
    check(o.model != nullptr, what + "opens: " + o.error);
    if (!o.model) continue;
    check_tree(what, *o.model, /*mtp=*/true);
    const std::string kinds = tree_kinds(*o.model);
    check(kinds == f.kinds, what + "the arrays' blocks: " + kinds);
    const flyx_model_desc& d = o.model->desc();
    for (int i = 0; i < d.n_blocks; ++i)
      if (d.blocks[i].kind == FLYX_BLOCK_ATTN)
        check(d.blocks[i].attn.token_budget == kTopK, what + "the selection keeps the file's top_k");
    if (sidecars.empty()) continue;
    const Opened alone = open(trunk, {});  // the trunk's objects without a drafter's
    check(alone.model != nullptr, what + "opens without its sidecar: " + alone.error);
    if (!alone.model) continue;
    check_tree(what + "without its sidecar: ", *alone.model, /*mtp=*/false);
    const std::string alone_kinds = tree_kinds(*alone.model);
    check(alone_kinds == f.kinds, what + "without its sidecar, the arrays' blocks: " + alone_kinds);
  }
  check(sets == 3, std::string(f.name) + ": its three file sets");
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
      const Opened o = open(argv[1], std::vector<std::string>(argv + 2, argv + argc));
      check(o.model != nullptr, "opens: " + o.error);
      if (o.model) {
        const Totals t = check_tree("", *o.model, std::string(o.model->drafter()) == "mtp");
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
