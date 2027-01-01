// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A model's tree and manifests (models/common/decoder_tree.h) against its GGUF: what each object should hold, read from
// the names of the description's weights alone (blk.<i>.*, the MTP's block after the trunk's), never from the blocks the
// tree is built from:
//   - a layer for each block of the file, its mixer, then its dense FFN or its experts, or nothing;
//   - a layer's dense object: every weight of its block but the experts' banks, what runs around its mixer and FFN
//     (a wide residual's reads and writes, hyper-connections, a per-layer embedding's gate) among them; the head's:
//     output, output_norm and what the head's step runs first; the embedding's: token_embd; expert groups over the banks
//     of the layers with experts, and of no other; a per-layer embedding's table in none, the session keeps it;
//   - an MTP layer's two parts: its context (attention with its indexer, the nextn tensors) and its layer (its experts or
//     MLP, and the hyper-connections from there on).  Its routed experts in MXFP4 are an expert layer of their own, one
//     past the trunk's: expert groups over its banks, which the drafting round's step alone reads (a prompt's manifest
//     holds them unread, as it holds the drafter's parts); in any other type they are the layer part's;
//   - so every weight of the description is in one object, and opened without its MTP none is past the layers;
//   - the manifests of a prompt's passes and of rounds with and without the MTP state those objects, K and V objects of
//     the session's slots on the attention layers alone, and on those layers' steps their selection and the target cache
//     it reads.
#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/model.h"
#include "core/interfaces/model_tree.h"
#include "core/modelfile/modelfile.h"
#include "models/common/decoder_tree.h"
#include "models/common/model_tree_builder.h"
#include "models/drafters/drafter_tree.h"
#include "tests/common/check.h"

namespace flyx::test::by_name {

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

inline constexpr int64_t kContext = 32768, kSlots = kContext + 2 * FLYX_MAX_ROWS;
inline constexpr int kPassRows = 2048, kExpertGroup = 8;

// The bytes each object should have, by the weights' GGUF names.
struct Named {
  struct Layer {
    uint64_t dense = 0, experts = 0;
    bool recurrent = false, dense_ffn = false;
  };
  std::vector<Layer> layers;
  uint64_t embed = 0, head = 0, drafter_context = 0, drafter_layer = 0, drafter_experts = 0;
  std::set<std::string> drafter_names, unknown;
};

inline bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

// `routed`: the MTP's routed experts are an expert layer of their own (drafters::mtp_routed_experts).
inline Named by_name(const flyx_model_desc& d, int n_layers, bool routed) {
  Named n;
  n.layers.resize(size_t(n_layers));
  for (int w = 0; w < d.n_weights; ++w) {
    std::string name = d.weights[w].t->name;
    const uint64_t packed = packed_weight_bytes(d, w);
    const size_t blk = name.rfind("blk.");  // a sidecar's tensors carry its companion's prefix
    if (blk == std::string::npos) {
      // The two tables unpadded, output_norm as float32; what the head's step runs first as any weight.
      if (name == "token_embd.weight") n.embed += models::common::sizing::align256(d.weights[w].t->nbytes);
      else if (name == "output.weight") n.head += models::common::sizing::align256(d.weights[w].t->nbytes);
      else if (name == "output_norm.weight") n.head += models::common::norm_vector_bytes(d.weights[w].t);
      else if (name.starts_with("hc_head_") || name.starts_with("output_hc_")) n.head += packed;
      else if (!has(name, "per_layer_token_embd.weight")) n.unknown.insert(name);
      continue;
    }
    name = name.substr(blk + 4);
    const int layer = std::stoi(name);
    name = name.substr(name.find('.') + 1);
    if (layer < n_layers) {
      Named::Layer& l = n.layers[size_t(layer)];
      const bool bank = has(name, "_exps.");
      (bank ? l.experts : l.dense) += bank ? interfaces::op_sizing::tensor_bytes(d, w) : packed;
      l.recurrent |= name.starts_with("ssm_");
      l.dense_ffn |= name == "ffn_up.weight";
    } else if (layer == n_layers) {
      n.drafter_names.insert(name);
      if (routed && has(name, "_exps.")) {
        n.drafter_experts += interfaces::op_sizing::tensor_bytes(d, w);
        continue;
      }
      // post_attention_norm: as Qwen names an FFN's.
      const bool of_layer = (name.starts_with("ffn_") && name != "ffn_pre_exp_norm.weight") ||
                            has(name, "exp_probs_b") || name == "post_attention_norm.weight" ||
                            name.starts_with("hc_ffn_") || name.starts_with("nextn.hc_head_");
      // ffn_norm norms the experts' rows and the shared expert's: a weight of both blocks, packed with each.
      (of_layer ? n.drafter_layer : n.drafter_context) += name == "ffn_norm.weight" ? 2 * packed : packed;
    } else {
      n.unknown.insert(d.weights[w].t->name);
    }
  }
  return n;
}

inline const ModuleNode* child(const ModuleNode& n, ModuleKind kind) {
  for (const ModuleNode& c : n.children)
    if (c.kind == kind) return &c;
  return nullptr;
}

// A layer's kind in a few letters: "*" attention or "M" a recurrent mixer, then "E" experts, "-" a dense FFN or nothing.
inline std::string layer_kind(const ModuleNode& layer) {
  std::string s;
  for (const ModuleNode& c : layer.children)
    s += c.kind == ModuleKind::attention ? "*" : c.kind == ModuleKind::gdn ? "M" : c.kind == ModuleKind::moe ? "E" :
         c.kind == ModuleKind::mlp ? "-" : "?";
  return s;
}
inline std::string layer_kind(const Named::Layer& l) {
  return std::string(l.recurrent ? "M" : "*") + (l.experts ? "E" : l.dense_ffn ? "-" : "");
}

// Each layer of the tree of `m` (layer_kind), a space after each.
inline std::string tree_kinds(const interfaces::Model& m) {
  std::string kinds;
  if (const ModuleNode* tree = m.model_tree())
    if (const ModuleNode* body = child(*tree, ModuleKind::sequence))
      for (const ModuleNode& layer : body->children) kinds += layer_kind(layer) + " ";
  return kinds;
}

// The attention blocks of the trunk's layers in order: a session's target caches.
inline std::vector<const flyx_attn_block*> target_attention(const flyx_model_desc& d,
                                                            const std::vector<flyx_node>& program) {
  std::vector<const flyx_attn_block*> out;
  for (const flyx_node& n : program)
    if (n.kind == FLYX_NODE_RUN && d.blocks[n.block].kind == FLYX_BLOCK_ATTN) out.push_back(&d.blocks[n.block].attn);
  return out;
}

inline ManifestRequest request(ManifestPhase phase, int round_rows, bool speculation, size_t caches,
                               KvHome home = KvHome::paged) {
  auto g = std::make_shared<interfaces::SessionKvGeometry>();
  g->kv_cap = kSlots;
  g->rows_cap = kPassRows;
  g->wide_rows = FLYX_MAX_ROWS;
  g->cache_home.assign(caches, home);
  ManifestRequest r;
  r.phase = phase;
  r.context = kContext;
  r.speculation = speculation;
  r.kv_format = kv_storage::KvFormat::binary16;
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
// `attention`: the target caches' blocks.  `prompt`: the manifest is a prompt's passes, which hold the drafter's objects
// without a drafting round to read them.
inline Totals check_manifest(const std::string& what, const ResourceManifest& m, const Named& n,
                             const std::vector<const flyx_attn_block*>& attention, bool drafts, bool prompt) {
  Totals t;
  check(m.refusal.empty() && !m.objects.empty() && !m.steps.empty(), what + "a manifest (" + m.refusal + ")");
  std::set<uint64_t> keys;
  for (const ResourceObject& o : m.objects) keys.insert(o.key);
  check(keys.size() == m.objects.size(), what + "its keys are distinct");
  // The trunk's layers, then the drafter's expert layer (index n.layers.size()).
  const size_t drafter_layer = n.layers.size();
  std::vector<uint64_t> dense(n.layers.size(), 0), experts(n.layers.size() + 1, 0);
  std::vector<uint32_t> next_expert(n.layers.size() + 1, 0);
  std::vector<uint64_t> drafter;
  uint64_t embed = 0, head = 0;
  std::vector<uint64_t> kv(n.layers.size(), 0);
  bool owned = true, grouped = true;
  int groups_of_drafter = 0;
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
        // Groups of 8, the last one of a layer whose experts are fewer the rest of them.
        grouped = grouped && o.expert_first == next_expert[size_t(o.owner.index)] && o.expert_first % kExpertGroup == 0 &&
                  o.expert_count > 0 && o.expert_count <= kExpertGroup;
        next_expert[size_t(o.owner.index)] += o.expert_count;
        experts[size_t(o.owner.index)] += o.bytes;
        groups_of_drafter += of_drafter;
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
  std::vector<int> cache(n.layers.size(), -1);
  int caches = 0;
  for (size_t i = 0; i < n.layers.size(); ++i)
    if (!n.layers[i].recurrent) cache[i] = caches++;
  check(size_t(caches) == attention.size(), what + "a target cache for each layer but the recurrent ones");
  if (size_t(caches) != attention.size()) return t;
  bool same = true, cached = true;
  for (size_t i = 0; i < n.layers.size(); ++i) {
    const Named::Layer& l = n.layers[i];
    same = same && dense[i] == l.dense && experts[i] == l.experts;
    // In binary16: K's rows and V's.
    const flyx_attn_block* a = cache[i] < 0 ? nullptr : attention[size_t(cache[i])];
    cached = cached && kv[i] == (a ? uint64_t(kSlots) * uint64_t(a->n_kv * a->head_dim) * 2 * 2 : 0);
    t.dense += dense[i], t.experts += experts[i];
  }
  check(same, what + "each layer's dense object and expert groups: its block's weights by name");
  check(embed == n.embed && head == n.head,
        what + "the embedding's object token_embd, the head's output, output_norm and what its step runs first");
  t.dense += embed + head;
  check(cached, what + "each attention layer's K and V in the session's slots, and no other layer's");
  if (drafts)
    check(drafter == std::vector<uint64_t>{n.drafter_context, n.drafter_layer},
          what + "the MTP's context and layer parts, its routed experts in neither");
  check(experts[drafter_layer] == (drafts ? n.drafter_experts : 0),
        what + "the MTP's routed experts: expert groups of a layer past the trunk's, where it drafts");
  for (uint64_t b : drafter) t.drafter += b;
  t.drafter += experts[drafter_layer];

  // The selection of each attention that has one: whole groups of tokens within its budget, stated once.
  std::vector<int> layer_steps(n.layers.size(), 0);
  bool stamped = true, own_groups = true;
  int drafter_group_reads = 0;
  std::set<std::pair<int, int>> selections, stated;
  for (const flyx_attn_block* a : attention)
    if (a->has_indexer) selections.insert({std::max(1, a->group_size), a->token_budget / std::max(1, a->group_size)});
  for (const interfaces::KvIndexerSpec& s : m.kv_indexers)
    if (s.native && s.valid() && !s.has_low_bit_copy()) stated.insert({int(s.block_tokens), int(s.keep_blocks)});
  check(stated == selections && m.kv_indexers.size() == selections.size(), what + "each selection stated once, native");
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
      const flyx_attn_block* a = c < 0 || !attention[size_t(c)]->has_indexer ? nullptr : attention[size_t(c)];
      const interfaces::KvIndexerSpec* spec = m.kv_indexer_of(s);
      stamped = stamped && s.indexed_cache == (a ? c : -1) && (spec != nullptr) == (a != nullptr);
      if (a && spec)
        stamped = stamped && int(spec->block_tokens) == std::max(1, a->group_size) &&
                  int(spec->block_tokens * spec->keep_blocks) == a->token_budget;
      continue;
    }
    stamped = stamped && s.kind != StepKind::layer && s.kv_indexer == -1;
  }
  check(stamped && std::all_of(layer_steps.begin(), layer_steps.end(), [](int k) { return k > 0; }),
        what + "every layer has steps, naming its selection and its cache where it has one");
  check(own_groups, what + "a layer's step reads its own expert groups, the drafting round's the MTP's, no other any");
  check(drafter_group_reads == (drafts && !prompt ? groups_of_drafter : 0),
        what + "the drafting round reads each of the MTP's expert groups once; a prompt's steps none");
  return t;
}

// The MTP block of a description, or -1.
inline int mtp_block(const flyx_model_desc& d) {
  for (int b = 0; b < d.n_blocks; ++b)
    if (d.blocks[b].kind == FLYX_BLOCK_MTP) return b;
  return -1;
}

// The tree of `m` and its manifests against its weights' names.  `mtp`: it drafts with its MTP layer.
inline Totals check_tree(const std::string& what, const interfaces::Model& m, bool mtp) {
  const flyx_model_desc& d = m.desc();
  const ModuleNode* tree = m.model_tree();
  check(tree != nullptr && m.model_tree_refusal().empty(), what + "a tree: " + m.model_tree_refusal());
  if (!tree) return {};
  const ModuleNode* body = child(*tree, ModuleKind::sequence);
  const ModuleNode* drafter = child(*tree, ModuleKind::drafter);
  check(body != nullptr && (drafter != nullptr) == mtp, what + "its layers, and a drafter's node where it drafts");
  if (!body) return {};
  const int block = mtp_block(d);
  const Named n = by_name(d, int(body->children.size()),
                          mtp && block >= 0 && models::drafters::mtp_routed_experts(d, block));
  check(n.unknown.empty(), what + "every weight's name is a layer's, the MTP's, the embedding's or the head's" +
                               (n.unknown.empty() ? "" : ": not " + *n.unknown.begin()));
  // Without the MTP no weight is past the layers: a tree a layer short would leave the last one's there.
  check(mtp || n.drafter_names.empty(),
        what + "no weight past the tree's layers without an MTP" +
            (n.drafter_names.empty() ? "" : ": blk." + std::to_string(n.layers.size()) + "." +
                                                *n.drafter_names.begin()));
  std::string want;
  for (const Named::Layer& l : n.layers) want += layer_kind(l) + " ";
  check(tree_kinds(m) == want, what + "each layer's mixer, then its FFN where it has one: " + tree_kinds(m) + "for " +
                                   want);

  const auto attention = target_attention(d, m.prefill_program());
  const auto manifest = [&](ManifestPhase phase, int rows, bool speculation) {
    return m.generate_tree_manifest(request(phase, rows, speculation, attention.size())).manifest;
  };
  const Totals t =
      check_manifest(what + "a prompt: ", manifest(ManifestPhase::prefill, 0, mtp), n, attention, mtp, true);
  check_manifest(what + "one row a round: ", manifest(ManifestPhase::decode, 1, false), n, attention, false, false);
  if (mtp)
    check_manifest(what + "drafting rounds: ", manifest(ManifestPhase::decode, 4, true), n, attention, true, false);
  return t;
}

// Every tensor of the file whose name starts with no string of `beside` read once by the description's weights, row
// views of a merged tensor included.  NAME.input_scale beside an NVFP4 or FP8 matrix is a calibration's input scale,
// which nothing reads (docs/design/gguf.md: inputs are rounded from each row's own values).
inline void check_file_read_once(const std::string& what, const ModelFile& file, const flyx_model_desc& d,
                                 const std::vector<std::string>& beside = {}) {
  std::map<const uint8_t*, uint64_t> views;  // each view's start and bytes
  uint64_t twice = 0;
  for (int w = 0; w < d.n_weights; ++w)
    for (const flyx_tensor_view* v : {d.weights[w].t, d.weights[w].scale, d.weights[w].scale2})
      if (v && v->nbytes > 0) twice += !views.emplace(static_cast<const uint8_t*>(v->data), v->nbytes).second;
  check(twice == 0, what + "no weight of the description twice");
  std::string wrong;
  for (const std::string& name : file.tensor_names()) {
    const flyx_tensor_view* t = file.tensor(name);
    if (!t || !t->data || std::any_of(beside.begin(), beside.end(), [&](auto& p) { return name.starts_with(p); }))
      continue;
    const auto* at = static_cast<const uint8_t*>(t->data);
    const uint8_t* const end = at + t->nbytes;
    for (auto v = views.find(at); at < end && v != views.end() && v->first == at; ++v) at += v->second;
    if (at == end) continue;
    const size_t suffix = name.rfind(".input_scale");
    const flyx_tensor_view* of = suffix == std::string::npos ? nullptr : file.tensor(name.substr(0, suffix) + ".weight");
    if (at == t->data && of && (of->dtype == FLYX_DT_GGML_NVFP4 || of->dtype == FLYX_DT_F8E4M3)) continue;
    wrong += (wrong.empty() ? "" : ", ") + name;
  }
  check(wrong.empty(), what + "every tensor of the file read once" + (wrong.empty() ? "" : ": not " + wrong));
}

}  // namespace flyx::test::by_name
