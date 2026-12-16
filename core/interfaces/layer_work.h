// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared layer-geometry and execution-order types between models/, core/, and backends/.
// Pure shared types and declarations only; zero implementations.
#pragma once

#include <cstdint>

#include "flyx/backend_abi.h"

namespace flyx::interfaces {

struct ModelPassLayers {
  int embed_block = -1;
  int head_block = -1;
  uint64_t embed_bytes = 0;
  uint64_t head_bytes = 0;
  bool tied = false;
  bool enabled() const { return embed_block >= 0 && head_block >= 0; }
};

// Which device computes an offloaded expert's work.
enum class ColdExpertPath { gpu_reads_ram = 0, gpu_and_cpu = 1, cpu = 2 };

// Which order a candidate's prefill passes run in.
enum class PrefillOrder { pass_by_pass = 0, layer_by_layer = 1 };

// One layer's geometry carried by ModelTree leaves and consumed by hardware work estimators.
struct LayerDims {
  int hidden = 0;
  int inter = 0;  // dense FFN intermediate (0 where the layer is MoE)
  int n_heads = 0;
  int n_kv = 0;
  int head_dim = 0;
  int sliding_window = 0;          // 0: full causal context
  int attn_gate = FLYX_GATE_NONE;  // q row layout (gate doubles q's rows)
  // Sparse QSA attention (all zero: dense).
  int qsa_sink = 0;         // kept prefix positions (0: dense attention)
  int qsa_keep = 0;         // kept groups per row
  int qsa_group = 0;        // positions per QSA group
  int qsa_index_heads = 0;  // indexer heads (0: no indexer on this layer)
  int qsa_index_dim = 0;    // indexer key width
  // Recurrent mixer (false: attention).
  bool recurrent = false;
  int gdn_nk = 0;
  int gdn_nv = 0;
  int gdn_dk = 0;
  int gdn_dv = 0;
  int gdn_conv = 0;
  // MoE FFN (n_experts == 0: dense).
  int n_experts = 0;
  int top_k = 0;
  int expert_inter = 0;  // one expert's intermediate width
  int shared_inter = 0;  // shared expert's intermediate width (0: none)
  // Hyper-connections and PLE where the layer has them.
  bool hc = false;
  int hc_streams = 0;
  int hc_rank = 0;
  int hc_wide = 0;
  bool has_ple = false;
  int ple_embed = 0;
  double ple_table_row_bytes = -1;  // one table row (r rows are billed, never the whole table)
  // Real byte sizes (>= 0) or -1 to derive from dimensions.
  double attn_qkv_bytes = -1;
  double attn_o_bytes = -1;
  double attn_index_bytes = -1;
  double dense_ffn_bytes = -1;
  double moe_router_bytes = -1;
  double moe_expert_one_bytes = -1;  // one routed expert's gate+up+down
  double moe_shared_bytes = -1;
  double gdn_proj_bytes = -1;  // QKV+gate+beta+alpha projections (+ input norm)
  double gdn_conv_bytes = -1;  // conv1d weight
  double gdn_out_bytes = -1;   // out projection (+ output norm)
  double hc_mix_bytes = -1;    // one MIX block's down+up+inject (+ norm)
  double ple_bytes = -1;       // table + key + value + conv weights
  int weight_storage_block = -1;
  int residual_bank_depth = 0;
  int loop_bank_depth = 0;
  int loop_rank = 0;
  int lora_rank = 0;
  bool operator==(const LayerDims&) const = default;
};

}  // namespace flyx::interfaces
