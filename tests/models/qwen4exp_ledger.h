// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Test-only Qwen4Exp manifest ledger reconciliation and standalone manifest source wrapper
// (used by qwen4exp_tree_test and qwen4exp_route_test; kept out of production flyx_models).
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/options.h"
#include "models/qwen4exp/model_tree.h"

namespace flyx::models::qwen4exp {

// Facts that only account a generated manifest, read after open (the PLE table).
struct Qwen4LedgerFacts {
  std::optional<int> ple_placement;  // FLYX_PLE_GPU/HOST/DISK/HYBRID as resolved (AUTO is not resolved)
  uint64_t ple_hot_bytes = 0;        // the hybrid row cache
};

// One line of the ledger: what the manifest leaves out (or holds), and who already pays for it.
struct Qwen4LedgerEntry {
  std::string what;
  uint64_t bytes = 0;  // the model's count; with known = false the backend's alone (the payer names where)
  bool known = true;
  std::string payer;
};

struct Qwen4Ledger {
  bool ok = false;
  std::string reason;                      // the first refusal
  std::vector<std::string> missing_facts;  // Qwen4LedgerFacts not given
  std::vector<Qwen4LedgerEntry> entries;
  uint64_t fixed_device_bytes = 0;         // the PLE table on the card at FLYX_PLE_GPU (no trunk weight is fixed)
  uint64_t ple_table_host_bytes = 0;       // interfaces::ple_host_bytes of the placement
};

// Check a generated manifest against its trunk and geometry and account every byte it leaves out, each with its payer,
// none counted twice (the round graph's room and the arena's K/V: unpaged_device).
inline Qwen4Ledger reconcile_qwen4_manifest(const Qwen4Manifest& q, const Qwen4Trunk& t,
                                            const interfaces::ManifestRequest& req, const Qwen4LedgerFacts& f) {
  using interfaces::ManifestPhase;
  using interfaces::ObjectKind;
  auto u = [](int64_t v) -> uint64_t { return v > 0 ? uint64_t(v) : 0; };

  Qwen4Ledger out;
  auto refuse = [&](const std::string& why) {
    if (out.reason.empty()) out.reason = why;
  };
  auto need = [&](const std::string& fact) { out.missing_facts.push_back(fact); };
  if (q.refused()) {
    out.reason = "the manifest was refused: " + q.reason();
    return out;
  }
  const interfaces::ResourceManifest& man = q.gen.manifest;
  // First: a fixed object among the planned ones would be paid twice (the plan's budget and the session's quote).
  if (std::string why = interfaces::fixed_objects_refusal(man); !why.empty()) refuse(why);
  const bool decode = req.phase == ManifestPhase::decode;
  auto add = [&](std::string what, uint64_t bytes, bool known, std::string payer) {
    out.entries.push_back({std::move(what), bytes, known, std::move(payer)});
  };
  auto home = [&](const TrunkLayer& L) {
    return size_t(L.layer) < q.kv_home.size() ? q.kv_home[size_t(L.layer)] : Qwen4KvHome::none;
  };
  if (!q.geometry) {
    out.reason = "the manifest has no session K/V geometry";
    return out;
  }
  const int64_t kv_cap = q.geometry->kv_cap;
  // A K/V slot as the request sizes it (KvCache: scaled on global layers when req.kv_format != binary16): data plane, then scales.
  auto kv_row = [&](const TrunkLayer& L, uint64_t* data, uint64_t* scale) {
    const kv_storage::KvFormat fmt = L.window == 0 ? req.kv_format : kv_storage::KvFormat::binary16;
    *data = kv_storage::row_bytes(L.n_kv, L.head_dim, fmt);
    *scale = kv_storage::scale_row_bytes(L.n_kv, fmt);
  };

  uint64_t declared = 0, want = t.embed_bytes + t.head_object_bytes();
  uint64_t embed = 0, head = 0;
  int embeds = 0, heads = 0;
  std::vector<uint64_t> dense(t.layers.size(), 0), experts(t.layers.size(), 0);
  std::vector<int> dense_objects(t.layers.size(), 0);
  for (const auto& o : man.objects) {
    const bool layer_owned = o.owner.kind == interfaces::OwnerKind::layer && o.owner.index >= 0 &&
                             size_t(o.owner.index) < t.layers.size();
    switch (o.kind) {
      case ObjectKind::embed_weights: embed += o.bytes, ++embeds; break;
      case ObjectKind::head_weights: head += o.bytes, ++heads; break;
      case ObjectKind::dense_weights:
        if (!layer_owned) refuse(o.name + ": a dense_weights object no trunk layer owns");
        else dense[size_t(o.owner.index)] += o.bytes, ++dense_objects[size_t(o.owner.index)];
        break;
      case ObjectKind::expert_group:
        if (!layer_owned) refuse(o.name + ": an expert_group object no trunk layer owns");
        else experts[size_t(o.owner.index)] += o.bytes;
        break;
      default: continue;
    }
    declared += o.bytes;
  }
  for (const TrunkLayer& L : t.layers) {
    want += L.dense_bytes() + L.expert_bytes;
    const std::string at = "layer " + std::to_string(L.layer);
    const size_t l = size_t(L.layer);  // read_qwen4_trunk numbers the layers 0..n-1
    if (dense_objects[l] != 1 || dense[l] != L.dense_bytes())
      refuse(at + ": " + std::to_string(dense_objects[l]) + " dense_weights object(s) of " + std::to_string(dense[l]) +
             " bytes, not one of its PLE " + std::to_string(L.ple_bytes) + " + mixer " + std::to_string(L.mixer_bytes) +
             " + FFN dense " + std::to_string(L.ffn_bytes));
    if (experts[l] != L.expert_bytes)
      refuse(at + ": expert_group objects of " + std::to_string(experts[l]) + " bytes, not its experts' " +
             std::to_string(L.expert_bytes));
    if (L.ple >= 0)
      add(at + " PLE weights (key, value, conv, norms)", L.ple_bytes, true,
          "the manifest's dense_weights object of layer " + std::to_string(L.layer) + " (moves with the layer)");
  }
  if (embeds != 1 || embed != t.embed_bytes)
    refuse("the embedding: " + std::to_string(embeds) + " embed_weights object(s) of " + std::to_string(embed) +
           " bytes, not one of " + std::to_string(t.embed_bytes));
  if (heads != 1 || head != t.head_object_bytes())
    refuse("the head: " + std::to_string(heads) + " head_weights object(s) of " + std::to_string(head) +
           " bytes, not one of the head's " + std::to_string(t.head_bytes) + " + output_hc's " +
           std::to_string(t.output_hc_bytes));
  if (t.output_hc >= 0)
    add("output_hc (COLLAPSE)", t.output_hc_bytes, true, "the manifest's head_weights object (moves with the head)");
  if (declared != want)
    refuse("the manifest's weights (" + std::to_string(declared) + ") are not the trunk's (" + std::to_string(want) +
           ")");

  // Paged K/V: two objects a visit, each kv_cap whole slots (a global cache) of the request's row; none elsewhere.
  for (const TrunkLayer& L : t.layers) {
    if (!L.attention) continue;
    const std::string at = "layer " + std::to_string(L.layer) + " K/V";
    uint64_t data = 0, scale = 0;
    kv_row(L, &data, &scale);
    int objects = 0;
    uint64_t bytes = 0;
    for (const auto& o : man.objects) {
      if (o.kind != ObjectKind::kv_exact || o.owner.kind != interfaces::OwnerKind::visit || o.owner.index != L.layer)
        continue;
      ++objects;
      bytes += o.bytes;
      if (data + scale == 0 || o.bytes % (data + scale) != 0) {
        refuse(at + ": " + o.name + " is not a whole number of " + std::to_string(data + scale) + "-byte slots");
      } else if (L.window == 0 && int64_t(o.bytes / (data + scale)) != kv_cap) {
        refuse(at + ": " + o.name + " holds " + std::to_string(o.bytes / (data + scale)) +
               " slots, the session's cache " + std::to_string(kv_cap));
      }
    }
    const int want_objects = home(L) == Qwen4KvHome::paged_object ? 2 : 0;
    if (objects != want_objects)
      refuse(at + ": " + std::to_string(objects) + " kv_exact objects, " + std::to_string(want_objects) + " expected");
    int fixed_kv = 0;
    for (const auto& o : man.fixed_objects)
      fixed_kv += o.kind == ObjectKind::kv_exact && o.owner.kind == interfaces::OwnerKind::visit &&
                  o.owner.index == L.layer && o.state == L.kv_state && (o.part == 0 || o.part == 1) && o.bytes == 0;
    const int want_fixed = home(L) == Qwen4KvHome::hosted_qsa ? 2 : 0;
    if (fixed_kv != want_fixed)
      refuse(at + ": " + std::to_string(fixed_kv) + " fixed K/V objects of its cache, " + std::to_string(want_fixed) +
             " expected (a hosted cache's K and V are the session's own; a paged or arena cache's never fixed)");
    switch (home(L)) {
      case Qwen4KvHome::paged_object:
        add(at, bytes, true,
            "the manifest's kv_exact objects (flyx_seq_size.device prices the planes again, whole: count "
            "unpaged_device beside the manifest, never device)");
        break;
      case Qwen4KvHome::session_arena:
        add(at + " (the session's arena)", 2 * u(kv_cap) * (data + scale), true,
            "flyx_seq_size.unpaged_device (no manifest object)");
        break;
      case Qwen4KvHome::hosted_qsa:
        add(at + " (hosted QSA)", 0, false,
            "device cells: flyx_seq_size.unpaged_device; every position: flyx_seq_size.host (pinned host store); "
            "fetches: qsa_round_bytes a round row, qsa_prompt_bytes a prompt row (its K and V fixed objects only: "
            "never planned or priced again)");
        break;
      case Qwen4KvHome::none:
        refuse(at + ": no home in a generated manifest");
        break;
    }
  }

  // The PLE table: the only trunk weight no manifest object holds.
  out.fixed_device_bytes = 0;
  size_t tables = 0, vision = 0;
  uint64_t table_bytes = 0;
  for (const auto& o : man.fixed_objects) {
    if (o.fixed_role == interfaces::FixedWeightRole::ple_table) {
      ++tables;
      table_bytes = o.bytes;
    }
    if (o.fixed_role == interfaces::FixedWeightRole::vision_encoder) ++vision;
  }
  if (tables != size_t(t.ple_table >= 0) || table_bytes != t.ple_table_bytes)
    refuse("fixed objects: PLE table count or bytes differ from the description");
  if (t.ple_table >= 0) {
    if (!f.ple_placement || *f.ple_placement == FLYX_PLE_AUTO) {
      need("ple_placement: the PLE table's resolved placement (gpu, host or disk)");
    } else {
      const int p = *f.ple_placement;
      if (p == FLYX_PLE_GPU) out.fixed_device_bytes += table_bytes;
      out.ple_table_host_bytes = interfaces::ple_host_bytes(p, table_bytes, f.ple_hot_bytes);
      add("PLE table", p == FLYX_PLE_GPU ? table_bytes : out.ple_table_host_bytes, true,
          p == FLYX_PLE_GPU    ? "the device, in the load's fixed store: the plan adds it as fixed bytes"
          : p == FLYX_PLE_HOST ? "host memory (the whole table)"
          : out.ple_table_host_bytes > 0
              ? "host memory (the hot row cache); the rest read from the file (disk)"
              : "none: read from the file (disk, no row cache)");
      if (p != FLYX_PLE_GPU)
        add("PLE staging buffers", 0, false, "flyx_seq_size.unpaged_device and .host (the store's stages)");
    }
  }

  size_t fixed_states = 0;
  for (const TrunkLayer& L : t.layers)
    for (const auto& [state, what] : {std::pair{L.gdn_state, "GDN state"}, std::pair{L.index_state, "indexer state"},
                                      std::pair{L.ple_state, "PLE state"}}) {
      if (state < 0) continue;
      const std::string at = "layer " + std::to_string(L.layer) + " " + what + " (state " + std::to_string(state) + ")";
      const interfaces::ResourceObject* fo = nullptr;
      int n = 0;
      for (const auto& o : man.fixed_objects) {
        if (o.state != state) continue;
        fo = &o;
        ++n;
      }
      const uint64_t floor =
          size_t(state) < t.states.size() ? fixed_state_floor_bytes(t.states[size_t(state)]) : uint64_t(0);
      if (n != 1 || !fo || fo->owner.kind != interfaces::OwnerKind::visit || fo->owner.index != L.layer ||
          fo->bytes != floor || fo->session_id != req.session_id)
        refuse(at + ": " + std::to_string(n) + " fixed objects, one of its layer's visit, floor " +
               std::to_string(floor) + " B and the request's session expected");
      else
        ++fixed_states;
      add(at, 0, false,
          "flyx_seq_size.unpaged_device (the session arena): the fixed object '" + (fo ? fo->name : std::string("?")) +
              "' (never planned or priced again)");
    }
  size_t hosted = 0;
  for (const TrunkLayer& L : t.layers) hosted += L.attention && home(L) == Qwen4KvHome::hosted_qsa;
  const size_t expected = fixed_states + 2 * hosted + tables + vision;
  if (man.fixed_objects.size() != expected)
    refuse(std::to_string(man.fixed_objects.size()) + " fixed objects, " + std::to_string(expected) +
           " expected (unpaged states, hosted K/V planes and model stores)");
  if (t.hc)
    add(decode ? "HC carry (hc_wide, hc_norm, hc_inject)" : "HC carry (hc_wide, hc_inject)", q.hc_pass_carry_bytes,
        true,
        "flyx_seq_size.unpaged_device (the session arena; estimate)");
  for (const auto& o : man.objects)
    if (o.kind == ObjectKind::graph) refuse(o.name + ": a graph object beside unpaged_device's graph room (twice)");
  if (decode)
    add("round graph", 0, false, "flyx_seq_size.unpaged_device's graph room (no manifest object: counted once)");

  if (!out.missing_facts.empty()) refuse("missing ledger facts");
  out.ok = out.reason.empty();
  return out;
}

// The trunk and its tree, read and built once from what open() produced: test wrapper around generate_qwen4_manifest.
class Qwen4ManifestSource {
 public:
  Qwen4ManifestSource(const flyx_model_desc& desc, std::span<const flyx_node> prefill_program,
                      std::span<const flyx_node> round_program) {
    if (!read_qwen4_trunk(desc, prefill_program, &trunk_, &refusal_)) {
      if (refusal_.empty()) refusal_ = "qwen4 trunk: not read";
      return;
    }
    if (!read_qwen4_round(desc, round_program, &trunk_, &round_error_) && round_error_.empty())
      round_error_ = "qwen4 round: not read";
    tree_ = build_qwen4_model_tree(trunk_);
  }

  const interfaces::ModuleNode* tree() const { return refusal_.empty() ? &tree_ : nullptr; }
  const Qwen4Trunk& trunk() const { return trunk_; }
  const std::string& refusal() const { return refusal_; }

  interfaces::GeneratedManifest generate(const interfaces::ManifestRequest& req,
                                         const interfaces::ManifestGenOptions& opts = {}) const {
    if (!refusal_.empty() || (req.phase == interfaces::ManifestPhase::decode && !trunk_.round_read)) {
      interfaces::GeneratedManifest refused;
      refused.manifest.refusal = !refusal_.empty() ? refusal_ : "decode: " + round_error_;
      return refused;
    }
    return generate_qwen4_manifest(tree_, trunk_, req, opts).gen;
  }
  interfaces::ResourceManifest manifest(const interfaces::ManifestRequest& request) const {
    return generate(request).manifest;
  }

 private:
  Qwen4Trunk trunk_;
  interfaces::ModuleNode tree_;
  std::string refusal_;      // the trunk's
  std::string round_error_;  // the round program's
};

}  // namespace flyx::models::qwen4exp
