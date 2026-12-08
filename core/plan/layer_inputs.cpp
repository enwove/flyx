// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan to layer inputs (2D offload): definitions. See layer_inputs.h.
#include "core/plan/layer_inputs.h"

#include <algorithm>

namespace flyx::plan {

interfaces::LayerPlacementInput layer_inputs_for(const OffloadPlan& plan, const BakedState& baked, int layer) {
  interfaces::LayerPlacementInput in;
  const int n_layers = std::max(int(baked.residency.size()), int(plan.layers.size()));
  const LayerResidency res = baked.residency_for(layer);
  const LayerStatic st =
      (layer >= 0 && layer < int(baked.layer_static.size())) ? baked.layer_static[size_t(layer)] : LayerStatic{};

  int plan_layer = layer;
  if (st.shared_residency_layer >= 0 && size_t(st.shared_residency_layer) < plan.layers.size()) {
    plan_layer = st.shared_residency_layer;
  }
  const LayerPlan lp = (plan_layer >= 0 && size_t(plan_layer) < plan.layers.size())
                           ? plan.layers[size_t(plan_layer)]
                           : LayerPlan{res.dense_on_device, res.resident_experts,
                                       interfaces::ColdExpertPath::gpu_reads_ram};

  // Expert placement from the plan's per-layer resident count (canonical first-N).
  const int experts = std::max(0, st.experts);
  const int resident = std::max(0, std::min(lp.resident_experts, experts));
  for (int e = 0; e < experts; ++e) {
    if (e < resident) {
      in.gpu_experts.push_back(e);
    } else {
      in.cold_expert_indices.push_back(e);
    }
  }
  in.cold_path = lp.cold_path;
  in.cpu_cold_share = st.measured_cpu_cold_share;
  in.cold_access_mode = st.cold_access_mode;
  if (st.stage_min_rows > 0 && plan.rows_per_pass >= st.stage_min_rows &&
      (lp.cold_path == interfaces::ColdExpertPath::gpu_reads_ram ||
       lp.cold_path == interfaces::ColdExpertPath::gpu_and_cpu)) {
    in.cold_access_mode = interfaces::ColdExpertAccessMode::staged_projection_hold;
  }
  in.hold_cold_projections = (plan.order == interfaces::PrefillOrder::layer_by_layer) &&
                             (in.cold_access_mode == interfaces::ColdExpertAccessMode::staged_projection_hold);
  in.separate_gate_up = st.separate_gate_up;
  in.staged_gate_bytes = st.staged_gate_bytes;
  in.staged_up_bytes = st.staged_up_bytes;
  in.staged_down_bytes = st.staged_down_bytes;
  in.cold_backing_pages = st.cold_backing_pages;
  in.has_head_last_only = st.has_head_last_only;

  // Section 5 item a: bind fixed LayerRing slot per archived block skipping resident layers.
  if (st.weight_buffer_slot >= 0) {
    in.weight_buffer_slot = st.weight_buffer_slot;
  } else if (!lp.dense_on_device && !st.direct_weight_access) {
    int archived_idx = 0;
    for (int l = 0; l < layer && l < n_layers; ++l) {
      const bool l_direct = (size_t(l) < baked.layer_static.size() && baked.layer_static[size_t(l)].direct_weight_access);
      const bool l_dense = (size_t(l) < plan.layers.size()) ? plan.layers[size_t(l)].dense_on_device
                                                            : baked.residency_for(l).dense_on_device;
      if (!l_dense && !l_direct) ++archived_idx;
    }
    in.weight_buffer_slot = archived_idx;
  } else {
    in.weight_buffer_slot = -1;
  }

  // KV boundary and host write-back from that layer's residency/static record.
  in.gpu_kv_positions = std::max(0, res.kv_device_positions);
  in.cpu_kv_begin = 0;
  in.cpu_kv_end = 0;
  in.write_kv_to_host = st.write_kv_to_host;
  in.kv_bytes_per_pos = std::max(0.0, st.kv_bytes_per_pos);
  // Scenario B hosted copy (Sec 3 & Sec 9): a device-resident copy never
  // stages (no H2D); only a hosted copy crosses per round. First-principles.
  in.has_host_kv_copy = st.has_host_kv_copy && !res.copy_on_device;
  in.host_kv_copy_bytes_per_pos =
      in.has_host_kv_copy ? std::max(0.0, st.host_kv_copy_bytes_per_pos) : 0.0;
  // Scenario B switch (Sec 3 & Sec 9): exact [0, switch) on host crosses full;
  // exact [switch, ctx) only via refine_fetch. Threaded from BakedState so
  // layer_work can gate kv_host_h2d vs copy_stage/refine_fetch per pass.
  in.kv_full_precision_rows = baked.kv_full_precision_rows;
  in.refine_selection = st.refine_selection;
  // refine_fetch_per_row stays unresolved (-1: bound) until the pricer
  // resolves the measured mean or bound per pass; transfers default whole.
  in.copy_chunks = std::max(1, st.copy_chunks);
  in.copy_ring_slots = std::max(0, st.copy_ring_slots);
  // A round with no layer streaming weights runs as one graph and stages the copy chunks ahead of the layers.
  bool round_splits = false;
  for (int l = 0; l < n_layers && !round_splits; ++l) {
    const LayerStatic sl =
        (size_t(l) < baked.layer_static.size()) ? baked.layer_static[size_t(l)] : LayerStatic{};
    if (sl.direct_weight_access) continue;
    const bool l_dense = (size_t(l) < plan.layers.size()) ? plan.layers[size_t(l)].dense_on_device
                                                          : baked.residency_for(l).dense_on_device;
    const int l_experts = std::max(0, sl.experts);
    const int l_resident = (size_t(l) < plan.layers.size())
                               ? std::max(0, std::min(plan.layers[size_t(l)].resident_experts, l_experts))
                               : l_experts;
    round_splits = !l_dense || l_resident < l_experts;
  }
  in.copy_staged_ahead = !round_splits;

  // Streaming flags and memory classes for non-resident layers.
  const bool layer_off_device = !lp.dense_on_device;
  in.dense_on_device = lp.dense_on_device;
  in.stream_weights = !st.direct_weight_access && (layer_off_device || (experts > 0 && resident < experts));
  in.weight_on_disk = st.weight_on_disk;
  in.weight_pageable_host = st.weight_pageable_host;
  in.weight_upload_bytes = std::nullopt;
  in.host_staging_bytes = std::nullopt;
  in.disk_read_bytes = std::nullopt;
  in.measured_gpu_pcie_kv_positions = std::nullopt;
  in.measured_cpu_positions = std::nullopt;
  return in;
}

}  // namespace flyx::plan
