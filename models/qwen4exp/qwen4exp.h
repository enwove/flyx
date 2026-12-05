// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "core/interfaces/layer_work.h"
#include "models/model.h"

namespace flyx::models::qwen4exp {
inline constexpr char kPleTable[] = "per_layer_token_embd.weight";
std::unique_ptr<Model> open(const ModelFile& file, const ModelOptions& options, std::string* err);

// One QSA attention + MoE layer's dimensions for layer_work below.
struct Qwen4ExpLayerDims {
  int hidden = 0;
  int inter = 0;  // dense FFN intermediate (0 where the layer is MoE)
  int n_heads = 0;
  int n_kv = 0;
  int head_dim = 0;
  int sliding_window = 0;  // 0: full causal context
  int qsa_sink = 0;        // kept prefix positions (0: dense attention)
  int qsa_keep = 0;        // kept groups per row
  int qsa_group = 0;       // positions per QSA group
  int n_experts = 0;       // 0: dense FFN layer
  int top_k = 0;
  int expert_inter = 0;  // one expert's intermediate width
};

// QSA attention (sparse range actually read: sink + kept groups, capped by
// the causal position) + MoE experts (router, then cold experts on CPU with
// each expert's actual rows_per_expert in parallel CPU items, hot experts on
// GPU). A combined layer emits attention through attn_merge first, with
// moe_router depending on attention completion.
interfaces::LayerWork qwen4exp_layer_work(const interfaces::LayerWorkInput& in, const Qwen4ExpLayerDims& dims);

// Lookup for the bundled per-expert routing count priors (Qwen3.8-Flash-Next, Qwen4-35B-A3B) by router FNV-1a
// fingerprint and expert count.
std::span<const uint16_t> default_expert_scores(uint64_t router, size_t experts);
}  // namespace flyx::models::qwen4exp
