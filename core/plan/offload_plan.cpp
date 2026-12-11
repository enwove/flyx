// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// OffloadPlan identity and move-action names (2D offload). See offload_plan.h.
#include "core/plan/offload_plan.h"

#include <cstdio>

namespace flyx::plan {
namespace {

const char* order_name(interfaces::PrefillOrder o) {
  return o == interfaces::PrefillOrder::layer_by_layer ? "layer" : "passes";
}

const char* cold_name(interfaces::ColdExpertPath c) {
  switch (c) {
    case interfaces::ColdExpertPath::gpu_and_cpu: return "hybrid";
    case interfaces::ColdExpertPath::cpu: return "cpu";
    case interfaces::ColdExpertPath::gpu_reads_ram:
    default: return "mapped";
  }
}

}  // namespace

std::string make_placement_id(const OffloadPlan& p) {
  const int n_layers = int(p.layers.size());
  const int dense_cnt = plan_dense_layer_count(p);
  const int min_e = plan_min_resident_experts(p);
  const int max_e = plan_max_resident_experts(p);
  char buf[192];
  if (min_e == max_e) {
    std::snprintf(buf, sizeof(buf), "L%d/%d/E%d/R%d/%s/%s%s", dense_cnt, n_layers, max_e, p.rows_per_pass,
                  order_name(p.order), cold_name(plan_cold_path(p)), p.own_row_buffers ? "/own" : "");
  } else {
    std::snprintf(buf, sizeof(buf), "L%d/%d/E%d..%d/R%d/%s/%s%s", dense_cnt, n_layers, min_e, max_e, p.rows_per_pass,
                  order_name(p.order), cold_name(plan_cold_path(p)), p.own_row_buffers ? "/own" : "");
  }
  std::string placement = buf;
  if (p.sub_rows) placement += "/sub" + std::to_string(p.sub_rows);
  // Distinguish non-contiguous dense masks or per-layer cold paths deterministically.
  uint64_t hash = 14695981039346656037ULL;
  auto mix = [&](uint64_t v) {
    hash ^= v;
    hash *= 1099511628211ULL;
  };
  bool all_same_cold = true;
  bool contiguous_dense_prefix = true;
  bool seen_non_res = false;
  for (int i = 0; i < n_layers; ++i) {
    const auto& lp = p.layers[size_t(i)];
    if (!lp.dense_on_device) seen_non_res = true;
    else if (seen_non_res) contiguous_dense_prefix = false;
    if (lp.cold_path != plan_cold_path(p)) all_same_cold = false;
    mix(uint64_t(lp.dense_on_device ? 1 : 0));
    mix(uint64_t(lp.resident_experts + 1));
    mix(uint64_t(lp.cold_path));
  }
  if (!contiguous_dense_prefix || !all_same_cold || min_e != max_e) {
    char hbuf[32];
    std::snprintf(hbuf, sizeof(hbuf), "#%08llx", static_cast<unsigned long long>(hash & 0xffffffffULL));
    return placement + hbuf;
  }
  return placement;
}

const char* move_action_name(MoveStep::Action a) noexcept {
  switch (a) {
    case MoveStep::Action::drop_dense_layer: return "drop_dense_layer";
    case MoveStep::Action::drop_experts: return "drop_experts";
    case MoveStep::Action::bring_in_dense_layer: return "bring_in_dense_layer";
    case MoveStep::Action::bring_in_experts: return "bring_in_experts";
    case MoveStep::Action::alloc_row_buffers: return "alloc_row_buffers";
    case MoveStep::Action::free_row_buffers: return "free_row_buffers";
  }
  return "unknown";
}

}  // namespace flyx::plan
