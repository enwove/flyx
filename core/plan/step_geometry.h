// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What each layer's visit of a pass computes and reads, from the model's description and its prefill program: the
// numbers ExactStepWorkModel (step_work.h) prices steps with.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "core/interfaces/kv_indexer.h"
#include "flyx/backend_abi.h"
#include "flyx/kv_storage.h"

namespace flyx::plan {

struct LayerStepGeometry {
  int physical_layer = -1;
  double dense_weight_bytes = 0.0;
  double dense_flops_per_row = 0.0;
  int dense_launches = 0;

  // Attention / recurrent geometry for this visit.
  bool has_attn = false;
  int n_heads = 0;
  int n_kv = 0;
  int head_dim = 0;
  int sliding_window = 0;  // 0 = full context
  double kv_bytes_per_token = 0.0;
  // The attention's own K/V selection (the description's indexer: KvIndexerSpec::grouped_indexer_of_budget of its
  // group and token budget), read where a manifest step names none (ResourceStep::kv_indexer).  `native` false: the
  // visit reads every position it sees.  Priced on a full-context visit only (sliding_window 0).
  interfaces::KvIndexerSpec native_indexer;

  // The layer's own MLP, part of the dense sums above (not a drafter's, nor one an MoE block runs beside its experts):
  // its matrices, which the CPU may run (DenseCpuFit).  mlp_flops_per_row 0: none.
  int mlp_hidden = 0;
  double mlp_bytes = 0.0;
  double mlp_flops_per_row = 0.0;

  // Sparse MoE geometry (if present on this layer).
  bool has_moe = false;
  int moe_hidden = 0;
  int moe_inter = 0;
  int moe_n_experts = 0;
  int moe_top_k = 0;
  double moe_total_weight_bytes = 0.0;
  double moe_flops_per_route = 0.0;  // 2 * matrices (3; latent experts' 2) * width (hidden; latent) * moe_inter
  double moe_router_and_shared_bytes = 0.0;
  double moe_router_and_shared_flops_per_row = 0.0;
};

struct ModelStepGeometry {
  int hidden = 0;
  double embed_bytes = 0.0;
  int head_hidden = 0;
  int head_vocab_out = 0;
  double head_bytes = 0.0;
  uint64_t weight_bytes = 0;  // every weight of the description, once
  std::vector<LayerStepGeometry> visits;  // in the order a pass runs them (a looped layer: one a loop)
  std::vector<int> first_visit;  // by physical layer: its first visit, -1 for none
  // A drafter's own routed experts have no target visit. Each draft step runs them on one row.
  LayerStepGeometry drafter_moe;
};

// `program`: the prefill program; empty (synthetic tests): the blocks in their order.  `kv_format`: the format of the
// caches that may be scaled.
ModelStepGeometry step_geometry(const flyx_model_desc& d, std::span<const flyx_node> program,
                                kv_storage::KvFormat kv_format);

}  // namespace flyx::plan
