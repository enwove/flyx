// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Adapter mapping flyx_backend_api -> plan::BackendAbilities. See backend_abilities_adapter.h.
#include "core/exec/backend_abilities_adapter.h"

#include <algorithm>
#include <cstddef>

namespace flyx::exec {

plan::BackendAbilities query_backend_abilities(const flyx_backend_api* api,
                                               const flyx_device_info* dev,
                                               flyx_bmodel* model,
                                               uint64_t version) {
  plan::BackendAbilities a;
  a.version = version;
  // Current backend supports whole-layer & embed/head placement at load time,
  // while runtime moves are experts-only unless a runtime layer-move primitive exists.
  a.place_whole_layer_at_load = true;
  a.move_whole_layer_at_runtime = false;
  a.place_embed_head_at_load = true;
  a.move_embed_head_at_runtime = false;

  if (api && api->set_expert_residency) {
    if (model) {
      flyx_residency_cost rc{};
      a.move_experts_at_runtime = (api->set_expert_residency(model, -1, &rc) == 0);
    } else {
      a.move_experts_at_runtime = true;
    }
  } else {
    a.move_experts_at_runtime = false;
  }

  // Exact-load / open-layout ABI supports per-layer expert counts at load via exact_load
  // while runtime set_expert_residency takes a single uniform count across layers.
  a.per_layer_expert_counts = false;
  a.per_layer_expert_counts_at_load = (api && flyx_backend_has_exact_load(api)) != 0;
  a.per_layer_cold_path = (api && api->plan_apply != nullptr);
  a.dense_prefix_only_at_load = true;

  a.supported_cold_paths = {interfaces::ColdExpertPath::gpu_reads_ram};
  if (api && api->plan_apply) {
    a.supported_cold_paths.push_back(interfaces::ColdExpertPath::cpu);
    a.supported_cold_paths.push_back(interfaces::ColdExpertPath::gpu_and_cpu);
  }

  a.supported_orders = {interfaces::PrefillOrder::pass_by_pass};
  if (api && api->prefill_rows_like) {
    a.supported_orders.push_back(interfaces::PrefillOrder::layer_by_layer);
  }

  a.graph_widths = {1, 2, 4, 8, 16};
  a.kernel_widths = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384};
  a.max_prefill_rows = dev ? std::max<int>(0, dev->max_prefill_rows) : 0;
  return a;
}

}  // namespace flyx::exec
