// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Inkling-2's resource manifest entry point: delegates solely to the nested ModelTree generator
// (models/inkling2/model_tree.h) in Mode A (StepGranularity::layer_visit, expert_group_size = 8, model-global
// moe_stage_size matching backends/cuda/runtime/state.cpp:348-380,940).  No flag and no fallback.
#include "models/inkling2/manifest.h"

#include "models/inkling2/model_tree.h"

namespace flyx::models::inkling2 {

std::vector<interfaces::WorkspaceOp> visit_workspace_ops(const VisitShape& v, int hidden, int rows, bool prefill) {
  return inkling_visit_workspace_ops(v, hidden, rows, prefill, /*per_layer_moe_stage_dtype=*/false);
}

interfaces::ResourceManifest build_manifest(const Layout& layout, const interfaces::ManifestRequest& request) {
  const InklingTreeSpec spec = spec_from_layout(layout);
  const interfaces::ModuleNode tree = build_inkling_model_tree(spec);
  interfaces::ManifestGenOptions opts;
  opts.granularity = interfaces::StepGranularity::layer_visit;
  opts.expert_group_size = request.expert_group > 0 ? request.expert_group : 8;
  opts.per_layer_moe_stage_dtype = false;
  return generate_manifest(tree, request, opts).manifest;
}

}  // namespace flyx::models::inkling2
