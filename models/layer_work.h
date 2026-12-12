// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared per-block-kind layer work formulas (2D offload): EVERY block kind's
// work formula lives here EXACTLY ONCE, shared by all models. Each model's
// Model::layer_work inspects only its real built per-layer flyx_blocks and
// tensor views (desc().blocks, desc().weights), fills the shared LayerDims
// from that real per-layer descriptor, and calls build_layer_work. No
// per-model dims structs, no per-model formula copies, zero aliases.
#pragma once

#include "core/interfaces/layer_work.h"

namespace flyx::models {

interfaces::LayerWork build_pass_layer_work(const interfaces::LayerWorkInput& in, const flyx_model_desc& desc,
                                            int embed_block, int head_block);

// One shared work formula per block kind. Each appends its stages to `out`
// and returns its completion stage index (or -1 where the kind is absent).
// `first_dep` is the stage the kind's first compute stage chains after
// (upload/PLE/HC completion, or -1); the first compute of the layer also
// chains to the previous layer's GPU completion. All formulas assume the
// inputs build_layer_work already validated (finite geometry, quoted
// transfers, MoE routing and residency).
struct WorkContext {
  interfaces::LayerWork* out = nullptr;
  const interfaces::LayerWorkInput* in = nullptr;
  const interfaces::LayerDims* dims = nullptr;
  std::vector<interfaces::WorkStage>* stage_pool = nullptr;
  double cb = 0;  // compute-dtype element bytes
  double kb = 0;  // kv-dtype element bytes
};

int work_weight_upload(WorkContext& ctx);  // -1 where weights are resident (validated; missing quotes refuse)
int work_ple(WorkContext& ctx, int dep);
int work_hc_mix(WorkContext& ctx, int dep, const char* id);
int work_gqa_attention(WorkContext& ctx, int dep);  // plain GQA, optional sliding window
int work_qsa_attention(WorkContext& ctx, int dep);  // sparse QSA with the layer's own ratio/indexer
int work_gdn_mixer(WorkContext& ctx, int dep);      // recurrent gated delta net
int work_hc_scatter(WorkContext& ctx, int dep, const char* id);
int work_dense_ffn(WorkContext& ctx, int dep);
int work_moe_ffn(WorkContext& ctx, int dep);  // router + routed experts + shared expert if present

// The full shared layer: upload, PLE/HC, mixer, KV write-back, and FFN
// stitched in dependency order from one shared LayerDims. Refuses (valid =
// false with an explicit error) on invalid geometry, missing L2-quoted
// transfer bytes, missing MoE routing, or missing/incomplete expert
// residency.
interfaces::LayerWork build_layer_work(const interfaces::LayerWorkInput& in, const interfaces::LayerDims& dims);

// Zero-allocation in-place variant: reuses `out` (and optional `stage_pool`
// for preserving stage vector capacities).
void build_layer_work_into(const interfaces::LayerWorkInput& in, const interfaces::LayerDims& dims,
                           interfaces::LayerWork& out,
                           std::vector<interfaces::WorkStage>* stage_pool = nullptr);

// Rows and context positions where any stage's KernelScope changes for one
// layer under `placement` (KV device boundary, sliding window, QSA sparse cap,
// CPU attention span, and discrete decode/prefill kernel boundaries).
interfaces::LayerWorkBranchPoints layer_work_branch_points(const interfaces::LayerDims& dims,
                                                             const interfaces::LayerPlacementInput& placement,
                                                             int rows_max, int64_t ctx_max);

}  // namespace flyx::models
