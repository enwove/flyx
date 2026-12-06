// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/cold_executor.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"

#include <algorithm>

namespace flyx::cuda {

void ColdExpertExecutor::bind_hybrid_pool(HybridPool* pool) {
  pool_ = pool;
  if (!pool_) return;
  for (const auto& kv : layers_) sync_layer(kv.first);
}

void ColdExpertExecutor::bind_layer_hybrid_index(const void* layer_key, int hybrid_index) {
  if (!layer_key || hybrid_index < 0) return;
  hybrid_indices_[layer_key] = hybrid_index;
  sync_layer(layer_key);
}

void ColdExpertExecutor::set_layer_policy(const void* layer_key, ColdLayerPolicy policy) {
  if (!layer_key) return;
  layers_[layer_key] = policy;
  sync_layer(layer_key);
}

void ColdExpertExecutor::sync_layer(const void* layer_key) const {
  if (!pool_ || !layer_key) return;
  const auto p_it = layers_.find(layer_key);
  const auto i_it = hybrid_indices_.find(layer_key);
  if (p_it == layers_.end() || i_it == hybrid_indices_.end() || i_it->second < 0) return;
  const uint8_t share = p_it->second.path == ColdExpertPath::gpu_and_cpu ? p_it->second.cpu_share : uint8_t(0);
  const bool pin_ceiling = p_it->second.path != ColdExpertPath::gpu_and_cpu || p_it->second.cpu_share < 255;
  pool_->set_layer_share(i_it->second, share, pin_ceiling);
}

ColdVisitPlan ColdExpertExecutor::plan_work(const ColdWorkItem& item) const {
  ColdVisitPlan plan;
  if (item.kind != CpuWorkKind::cold_expert || !supports_cpu_work(item.kind)) return plan;
  if (item.layer_key) {
    const auto it = layers_.find(item.layer_key);
    if (it != layers_.end()) {
      plan.read_mapped_pages = it->second.path != ColdExpertPath::cpu;
      plan.run_cpu_path = it->second.path == ColdExpertPath::cpu;
      if (it->second.path == ColdExpertPath::gpu_and_cpu) {
        uint8_t share = it->second.cpu_share;
        const auto i_it = hybrid_indices_.find(item.layer_key);
        if (pool_ && i_it != hybrid_indices_.end() && i_it->second >= 0) {
          const int live = pool_->layer_share(i_it->second, std::max(1, item.rows));
          if (live >= 0) share = uint8_t(std::clamp(live, 0, int(it->second.cpu_share)));
        }
        plan.cpu_share = share;
        plan.hand_to_hybrid = share > 0;
      }
      return plan;
    }
  }
  plan.read_mapped_pages = plan.run_cpu_path = plan.hand_to_hybrid = true;
  plan.cpu_share = 255;
  return plan;
}

}  // namespace flyx::cuda
