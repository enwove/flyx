// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/common/tree_manifest.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>

namespace flyx::models::common {
namespace {

using interfaces::GeneratedManifest;
using interfaces::ManifestGenOptions;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;

const ModuleNode* stated_drafter(const UnfoldedTree& tree, const ManifestRequest& req, const ManifestGenOptions& opts) {
  const ModuleNode* d = tree.drafter_node;
  return !opts.target_weights_only && req.speculation && d && !d->weights.empty() ? d : nullptr;
}

std::vector<FeatureTap> taps_of(const ModuleNode* drafter) {
  std::vector<FeatureTap> taps;
  if (!drafter) return taps;
  for (const auto& input : drafter->inputs) {
    if (input.object_kind == ObjectKind::feature_tap) taps.push_back(decode_feature_tap(input.part));
  }
  return taps;
}

// Why the request's bound K/V geometry cannot size the tree's caches ("": it can).  Which home each cache has is the
// backend's (and a model's own manifest's), never inferred here from a layer.
std::string geometry_refusal(const ManifestInput& in) {
  std::string why = interfaces::kv_geometry_refusal(in.req, size_t(in.unfolded.kv_caches));
  if (!why.empty() || !in.paged_off) return why;
  why = interfaces::paged_kv_off_refusal(*in.req.kv_geometry);
  if (!why.empty()) return why;
  // Indexed sparse attention reads a kv_draft plane, and under OFF there is none to publish: the backend builds no
  // paged draft object for a session that never takes the slots, and an arena cache carries no independent copy (a
  // tiered cache's copy lives in the session's own pools, which no manifest object here prices either).  Refuse rather
  // than let the planner proceed as if the indexed read ran; it must not select kv_indexed for an OFF session.  (Qwen4
  // refuses kv_indexed itself, before calling here, and never reaches this.)
  if (in.prefill || !in.req.kv_indexed) return why;
  for (const UnfoldedVisit& uv : in.unfolded.visits) {
    if (uv.has_kv && uv.kv_spec.is_global() && uv.has_kv_draft &&
        kv_storage::copy_takes(uv.kv_spec.head_dim, uv.kv_spec.format(in.req))) {
      return "bound K/V geometry: indexed attention under FLYX_PAGED_KV_OFF has no draft plane to read (no paged "
             "kv_draft object is built for a session that never takes the slots); the planner must not select "
             "kv_indexed for an OFF session";
    }
  }
  return why;
}

// The shape of every visit, for a caller that wants the target's weights alone.
void state_target_visits(const ManifestInput& in, GeneratedManifest& gen) {
  gen.target_visits.reserve(in.unfolded.visits.size());
  for (const UnfoldedVisit& v : in.unfolded.visits) {
    auto& shape = gen.target_visits.emplace_back();
    shape.physical_layer = v.physical_layer;
    if (v.ffn_node && v.ffn_node->kind == ModuleKind::moe) {
      shape.experts = v.ffn_node->dims.n_experts;
      shape.top_k = v.ffn_node->dims.top_k;
    }
    if (!v.has_kv) continue;
    shape.kv_row_bytes = v.kv_spec.row_bytes(in.req);
    shape.window = v.kv_spec.window;
    const int64_t budget = int64_t(v.attn_node->dims.qsa_keep) * v.attn_node->dims.qsa_group;
    if (budget < 0 || budget > std::numeric_limits<int>::max() || !shape.kv_row_bytes) {
      gen.manifest.refusal = "invalid target cache dimensions";
      return;
    }
    shape.index_budget = int(budget);
  }
}

// Which rows each visit reads: the visit before it, and what an architecture adds.
ManifestDataflowEdges dataflow_edges(const ManifestInput& in) {
  ManifestDataflowEdges edges;
  const size_t n = in.unfolded.visits.size();
  edges.input_of.resize(n);
  for (size_t v = 0; v < n; ++v) edges.input_of[v] = int(v);
  edges.attn_extra_reads.resize(n);
  if (in.hooks.compute_edges) in.hooks.compute_edges(in.unfolded, in.req, &edges);
  return edges;
}

}  // namespace

ManifestInput::ManifestInput(const ModuleNode& tree, const ManifestRequest& req, const ManifestGenOptions& opts,
                             const ManifestHooks& hooks)
    : tree(tree),
      req(req),
      opts(opts),
      hooks(hooks),
      unfolded(unfold_model_tree(tree)),
      prefill(req.phase == ManifestPhase::prefill),
      paged_off(req.kv_geometry && req.kv_geometry->paged_kv_off()),
      drafter(stated_drafter(unfolded, req, opts)),
      taps(taps_of(unfolded.drafter_node)) {}

uint64_t ManifestInput::pick_read_bytes(uint64_t bytes, int vocab, int rows) const {
  if (opts.draft_pick_rows <= 0 || vocab <= 0) return bytes;
  const double share = double(opts.draft_pick_rows) * double(std::max(rows, 1)) / double(vocab);
  return share >= 1.0 ? bytes : std::max<uint64_t>(1, uint64_t(std::ceil(double(bytes) * share)));
}

int ManifestInput::head_rows() const {
  if (unfolded.head_node && unfolded.head_node->dims.inter > 0) return unfolded.head_node->dims.inter;
  return unfolded.embed_node ? unfolded.embed_node->dims.inter : 0;
}

GeneratedManifest generate_tree_manifest(const ModuleNode& tree, const ManifestRequest& req,
                                         const ManifestGenOptions& opts, const ManifestHooks* hooks) {
  static const ManifestHooks kNoHooks;
  const ManifestInput in(tree, req, opts, hooks ? *hooks : kNoHooks);
  GeneratedManifest gen;
  gen.manifest.refusal = geometry_refusal(in);
  if (!gen.manifest.refusal.empty()) return gen;
  gen.manifest.visits = int(in.unfolded.visits.size());
  TreeObjects objects = add_weight_objects(in, gen.manifest);
  if (opts.target_weights_only) {
    state_target_visits(in, gen);
    return gen;
  }
  add_visit_objects(in, gen.manifest, objects);
  const ManifestDataflowEdges edges = dataflow_edges(in);
  add_chunk_objects(in, edges, gen.manifest, objects);
  add_steps(in, edges, objects, gen.manifest);
  return gen;
}

}  // namespace flyx::models::common
