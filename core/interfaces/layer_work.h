// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared layer-geometry and execution-order types between models/, core/, and backends/.
// Pure shared types and declarations only; zero implementations.
#pragma once

#include <cstdint>

#include "flyx/backend_abi.h"

namespace flyx::interfaces {

struct LayerBlocks {
  int32_t mixer = -1;
  int32_t ffn = -1;
};

struct ModelPassLayers {
  int embed_block = -1;
  int head_block = -1;
  uint64_t embed_bytes = 0;
  uint64_t head_bytes = 0;
  bool tied = false;
};

// Which order a candidate's prefill passes run in.
enum class PrefillOrder { pass_by_pass = 0, layer_by_layer = 1 };

// What a manifest's generator and its hooks read of a tree's node: each kind of node sets its own.
struct LayerDims {
  int hidden = 0;
  int inter = 0;  // a head's: the vocabulary it scores; a drafter's: its blocks' widest MLP
  int n_heads = 0;
  int n_kv = 0;
  int head_dim = 0;
  int sliding_window = 0;  // 0: full causal context
  // Attention that reads the positions its indexer selects (both zero: every position).
  int qsa_keep = 0;   // groups kept a row
  int qsa_group = 0;  // positions a group
  // Routed experts (n_experts == 0: none).
  int n_experts = 0;
  int top_k = 0;  // a drafter's: the tokens of its block
  int expert_inter = 0;  // one expert's intermediate width
  int shared_inter = 0;  // the width of what runs on every row beside them (0: nothing); a drafter's: its vocabulary
  // Inkling-2's: its relative positions' width, its causal convolutions' taps, whether an attention adds a residual to
  // the bank, and the rank of the gates a loop's passes go through (a drafter's: DSpark's Markov rank).
  int rel_dim = 0;
  int conv_taps = 0;
  bool pushes_residual = false;
  int loop_rank = 0;
  bool operator==(const LayerDims&) const = default;
};

}  // namespace flyx::interfaces
