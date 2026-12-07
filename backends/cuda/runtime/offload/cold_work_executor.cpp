// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/cold_work_executor.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"

#include <algorithm>

namespace flyx::cuda {

void ColdWorkExecutor::bind_hybrid_pool(HybridPool* pool) {
  pool_ = pool;
  if (!pool_) return;
  for (const auto& kv : layers_) sync_layer(kv.first);
}

void ColdWorkExecutor::bind_layer_hybrid_index(const void* layer_key, int hybrid_index) {
  if (!layer_key || hybrid_index < 0) return;
  hybrid_indices_[layer_key] = hybrid_index;
  sync_layer(layer_key);
}

void ColdWorkExecutor::bind_layer_mechanics(const void* layer_key, ColdLayerMechanics mechanics) {
  if (!layer_key) return;
  mechanics_[layer_key] = mechanics;
}

void ColdWorkExecutor::init_layer_policy(const void* layer_key, ColdLayerSplit policy) {
  if (!layer_key) return;
  layers_[layer_key] = LayerEntry{policy, false};
}

void ColdWorkExecutor::set_layer_policy(const void* layer_key, ColdLayerSplit policy) {
  if (!layer_key) return;
  layers_[layer_key] = LayerEntry{policy, true};
  sync_layer(layer_key);
}

void ColdWorkExecutor::sync_layer(const void* layer_key) const {
  if (!pool_ || !layer_key) return;
  const auto p_it = layers_.find(layer_key);
  const auto i_it = hybrid_indices_.find(layer_key);
  if (p_it == layers_.end() || !p_it->second.sync_pool || i_it == hybrid_indices_.end() || i_it->second < 0) return;
  const ColdLayerSplit& policy = p_it->second.policy;
  const uint8_t share = policy.path == ColdExpertPath::gpu_and_cpu ? policy.cpu_share_of_255 : uint8_t(0);
  const bool pin_ceiling = policy.path != ColdExpertPath::gpu_and_cpu || policy.cpu_share_of_255 < 255;
  pool_->set_layer_share(i_it->second, share, pin_ceiling);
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
      const ColdLayerSplit& policy = it->second.policy;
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
        // Static CUDA-graph capture eligibility only: k_hybrid_publish inside the graph reads live
        // a.share[a.slot], so 0 -> >0 live share transitions work on graph replay without recapture.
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

bool ColdWorkExecutor::select_mechanic(const ColdWorkItem& item, bool has_mapped_pages, bool has_cpu_path,
                                       bool can_mapped_prefill, bool can_mapped_beside, ColdMechanic* mechanic_out,
                                       ColdWorkPlan* plan_out, std::string* error) const {
  const ColdWorkPlan plan = plan_work(item);
  if (plan_out) *plan_out = plan;
  auto fail = [&](const char* msg) {
    if (error) *error = msg;
    return false;
  };
  if (!plan.supported) return fail(plan.refusal ? plan.refusal : "unsupported cold work item");
  if (!has_mapped_pages && !has_cpu_path) {
    if (plan.run_cpu_path && has_layer_policy(item.layer_key)) {
      return fail("cold cpu path requested for resident-only layer");
    }
    if (mechanic_out) *mechanic_out = ColdMechanic::resident_only;
    return true;
  }
  if (has_mapped_pages && can_mapped_prefill) {
    if (!plan.read_mapped_pages || !plan.stage_mapped_prefill) {
      return fail("mapped prefill requested without mapped prefill permission");
    }
    if (mechanic_out) *mechanic_out = ColdMechanic::mapped_prefill;
    return true;
  }
  if (has_cpu_path) {
    if (!plan.run_cpu_path) return fail("cpu cold layer cannot execute without run_cpu_path permission");
    if (mechanic_out) *mechanic_out = ColdMechanic::cpu_path;
    return true;
  }
  if (!plan.read_mapped_pages) return fail("mapped cold layer cannot execute without read_mapped_pages permission");
  if (mechanic_out) *mechanic_out = can_mapped_beside ? ColdMechanic::mapped_beside : ColdMechanic::mapped_direct;
  return true;
}

}  // namespace flyx::cuda
