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
  if (item.kind != CpuWorkKind::cold_expert || !supports_cpu_work(item.kind)) return plan;
  if (item.layer_key) {
    const auto it = layers_.find(item.layer_key);
    if (it != layers_.end()) {
      const ColdLayerSplit& policy = it->second.policy;
      plan.read_mapped_pages = policy.path != ColdExpertPath::cpu;
      plan.run_cpu_path = policy.path == ColdExpertPath::cpu;
      if (policy.path == ColdExpertPath::gpu_and_cpu) {
        // Static CUDA-graph capture eligibility only: k_hybrid_publish inside the graph reads live
        // a.share[a.slot], so 0 -> >0 live share transitions work on graph replay without recapture.
        plan.cpu_share_of_255 = policy.cpu_share_of_255;
        plan.hand_to_hybrid = policy.cpu_share_of_255 > 0;
      }
      return plan;
    }
  }
  plan.read_mapped_pages = plan.run_cpu_path = plan.hand_to_hybrid = true;
  plan.cpu_share_of_255 = 255;
  return plan;
}

}  // namespace flyx::cuda
