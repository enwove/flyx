// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/cold_work_executor.h"

#include <algorithm>

namespace flyx::cuda {

void ColdWorkExecutor::bind_layer_mechanics(const void* layer_key, ColdLayerMechanics mechanics) {
  if (!layer_key) return;
  mechanics_[layer_key] = mechanics;
}

ColdWorkPlan ColdWorkExecutor::plan_work(const ColdWorkItem& item) const {
  ColdWorkPlan plan;
  if (item.kind != CpuWorkKind::cold_expert || !supports_cpu_work(item.kind)) {
    plan.supported = false;
    plan.refusal = "unsupported cpu work kind";
    return plan;
  }
  const auto mech_it = item.layer_key ? mechanics_.find(item.layer_key) : mechanics_.end();
  const bool has_mech = mech_it != mechanics_.end();
  if (item.layer_key) {
    const auto it = layers_.find(item.layer_key);
    if (it != layers_.end()) {
      const ColdLayerSplit& policy = it->second;
      switch (policy.path) {
        case ColdExpertPath::gpu_reads_ram:
          if (has_mech && mech_it->second.has_cpu_path && !mech_it->second.has_mapped_pages) {
            plan.supported = false;
            plan.refusal = "mapped cold path requested for cpu-only cold layer";
            return plan;
          }
          break;
        case ColdExpertPath::gpu_and_cpu:
          if (has_mech && !mech_it->second.has_mapped_pages) {
            plan.supported = false;
            plan.refusal = "hybrid cold path requested for layer without mapped expert pages";
            return plan;
          }
          if (has_mech && !mech_it->second.has_hybrid_pool && policy.cpu_share_of_255 > 0) {
            plan.supported = false;
            plan.refusal = "hybrid cold path requested for layer without hybrid pool support";
            return plan;
          }
          break;
        case ColdExpertPath::cpu:
          if (has_mech && !mech_it->second.has_cpu_path) {
            plan.supported = false;
            plan.refusal = "cold cpu path requested for layer without cpu cold matrices";
            return plan;
          }
          break;
        default:
          plan.supported = false;
          plan.refusal = "unsupported cold expert path";
          return plan;
      }
      plan.read_mapped_pages = policy.path != ColdExpertPath::cpu;
      plan.run_cpu_path = policy.path == ColdExpertPath::cpu;
      plan.stage_mapped_prefill =
          plan.read_mapped_pages && item.is_prefill &&
          (!has_mech || (mech_it->second.has_mapped_pages && item.rows >= mech_it->second.mapped_prefill_min_rows));
      if (policy.path == ColdExpertPath::gpu_and_cpu) {
        // Prompt prefill passes never hand off to hybrid CPU workers.
        plan.cpu_share_of_255 = policy.cpu_share_of_255;
        plan.hand_to_hybrid = !item.is_prefill && policy.cpu_share_of_255 > 0;
      }
      return plan;
    }
  }
  if (has_mech) {
    const ColdLayerMechanics& m = mech_it->second;
    plan.read_mapped_pages = m.has_mapped_pages;
    plan.run_cpu_path = m.has_cpu_path;
    plan.hand_to_hybrid = !item.is_prefill && m.has_hybrid_pool;
    plan.cpu_share_of_255 = m.has_hybrid_pool ? 255 : 0;
    plan.stage_mapped_prefill = m.has_mapped_pages && item.is_prefill && item.rows >= m.mapped_prefill_min_rows;
    return plan;
  }
  plan.read_mapped_pages = true;
  plan.run_cpu_path = true;
  plan.hand_to_hybrid = !item.is_prefill;
  plan.cpu_share_of_255 = 255;
  plan.stage_mapped_prefill = item.is_prefill;
  return plan;
}

}  // namespace flyx::cuda
