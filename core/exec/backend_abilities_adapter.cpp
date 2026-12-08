// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/backend_abilities_adapter.h"

#include <algorithm>
#include <iterator>

namespace flyx::exec {

std::optional<plan::BackendAbilities> query_backend_abilities(const flyx_backend_api* api, flyx_bmodel* model) {
  interfaces::BackendAbilities reported{};
  if (flyx_backend_query_abilities(api, model, &reported) != 0) return std::nullopt;

  plan::BackendAbilities a;
  a.place_whole_layer_at_load = reported.dense_layer.can_place_at_load;
  a.move_whole_layer_at_runtime = reported.dense_layer.can_move_at_runtime;
  a.place_embed_head_at_load = reported.embed.can_place_at_load || reported.head.can_place_at_load;
  a.move_embed_head_at_runtime = reported.embed.can_move_at_runtime && reported.head.can_move_at_runtime;
  a.move_experts_at_runtime = reported.routed_expert.can_move_at_runtime;
  a.per_layer_expert_counts = reported.per_layer_expert_counts;
  a.whole_layer_experts_fixed = reported.whole_layer_experts_fixed;
  a.per_layer_expert_counts_at_load = reported.routed_expert.can_place_at_load && flyx_backend_has_exact_load(api);
  a.dense_prefix_only_at_load = reported.dense_layer.load_granularity == FLYX_PLACEMENT_LAYER_SUFFIX;
  a.supported_cold_paths.clear();
  const auto paths = reported.routed_expert.nonresident_paths;
  if (paths & FLYX_PATH_GPU_READS_RAM) a.supported_cold_paths.push_back(interfaces::ColdExpertPath::gpu_reads_ram);
  if (paths & FLYX_PATH_CPU) a.supported_cold_paths.push_back(interfaces::ColdExpertPath::cpu);
  if (paths & FLYX_PATH_GPU_AND_CPU) a.supported_cold_paths.push_back(interfaces::ColdExpertPath::gpu_and_cpu);
  a.supported_orders.clear();
  if (reported.orders & (1u << FLYX_PROGRAM_ORDER_PASS_BY_PASS))
    a.supported_orders.push_back(interfaces::PrefillOrder::pass_by_pass);
  if (reported.orders & (1u << FLYX_PROGRAM_ORDER_LAYER_BY_LAYER))
    a.supported_orders.push_back(interfaces::PrefillOrder::layer_by_layer);
  a.layer_by_layer_subpass_rows = reported.layer_by_layer_sub_pass_rows;
  a.graph_widths.assign(reported.graph_widths, reported.graph_widths +
      std::clamp(reported.n_graph_widths, 0, int(std::size(reported.graph_widths))));
  a.kernel_widths.assign(reported.prefill_widths, reported.prefill_widths +
      std::clamp(reported.n_prefill_widths, 0, int(std::size(reported.prefill_widths))));
  if (api->residency_abilities) {
    flyx_residency_abilities moves{};
    if (api->residency_abilities(model, &moves) == 0 && moves.layer_count) {
      a.move_whole_layer_at_runtime = moves.can_move_at_runtime[FLYX_WEIGHT_DENSE_LAYER];
      a.move_embed_at_runtime = moves.can_move_at_runtime[FLYX_WEIGHT_EMBED];
      a.move_head_at_runtime = moves.can_move_at_runtime[FLYX_WEIGHT_HEAD];
      a.move_embed_head_at_runtime = a.move_embed_at_runtime && a.move_head_at_runtime;
      a.move_experts_at_runtime = moves.can_move_at_runtime[FLYX_WEIGHT_ROUTED_EXPERT];
      a.per_layer_expert_counts = a.move_experts_at_runtime;
    }
  }
  a.max_prefill_rows = reported.prefill_launch_rows;
  a.max_live_prefill_rows = reported.max_pass_by_pass_rows;
  return a;
}

std::optional<interfaces::PrefillWorkspace> query_prefill_workspace(const flyx_backend_api* api, flyx_bmodel* model,
                                                                   int rows, interfaces::PrefillOrder order) {
  if (!model || !flyx_backend_has_prefill_workspace_budget(api)) return std::nullopt;
  const int abi_order = order == interfaces::PrefillOrder::layer_by_layer
                            ? FLYX_PROGRAM_ORDER_LAYER_BY_LAYER
                            : FLYX_PROGRAM_ORDER_PASS_BY_PASS;
  interfaces::PrefillWorkspace workspace{};
  if (api->prefill_workspace_budget(model, rows, abi_order, &workspace) != 0) return std::nullopt;
  return workspace;
}

}  // namespace flyx::exec
