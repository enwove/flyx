// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/cold_work_executor.h"

#include <algorithm>

namespace flyx::cuda {

const ColdWorkExecutor::Entry* ColdWorkExecutor::find_entry(const void* layer_key) const noexcept {
  if (!layer_key || entries_.empty()) return nullptr;
  const uintptr_t target = reinterpret_cast<uintptr_t>(layer_key);
  const auto it = std::lower_bound(entries_.begin(), entries_.end(), target, [](const Entry& e, uintptr_t k) {
    return reinterpret_cast<uintptr_t>(e.key) < k;
  });
  return (it != entries_.end() && it->key == layer_key) ? &(*it) : nullptr;
}

ColdWorkExecutor::Entry& ColdWorkExecutor::get_or_insert(const void* layer_key) {
  const uintptr_t target = reinterpret_cast<uintptr_t>(layer_key);
  const auto it = std::lower_bound(entries_.begin(), entries_.end(), target, [](const Entry& e, uintptr_t k) {
    return reinterpret_cast<uintptr_t>(e.key) < k;
  });
  if (it != entries_.end() && it->key == layer_key) return *it;
  Entry fresh;
  fresh.key = layer_key;
  return *entries_.insert(it, fresh);
}

void ColdWorkExecutor::bind_layer_mechanics(const void* layer_key, ColdLayerMechanics mechanics) {
  if (!layer_key) return;
  Entry& e = get_or_insert(layer_key);
  e.mechanics = mechanics;
  e.has_mechanics = true;
}

ColdLayerMechanics ColdWorkExecutor::layer_mechanics(const void* layer_key) const {
  if (const Entry* e = find_entry(layer_key); e && e->has_mechanics) return e->mechanics;
  return {};
}

void ColdWorkExecutor::set_layer_policy(const void* layer_key, ColdLayerSplit policy) {
  if (!layer_key) return;
  Entry& e = get_or_insert(layer_key);
  e.policy = policy;
  e.has_policy = true;
}

ColdLayerSplit ColdWorkExecutor::layer_policy(const void* layer_key) const {
  if (const Entry* e = find_entry(layer_key); e && e->has_policy) return e->policy;
  return {};
}

ColdWorkPlan ColdWorkExecutor::plan_work(const ColdWorkItem& item) const {
  ColdWorkPlan plan;
  if (item.kind != CpuWorkKind::cold_expert || !supports_cpu_work(item.kind)) {
    plan.supported = false;
    plan.refusal = "unsupported cpu work kind";
    return plan;
  }
  const Entry* e = item.layer_key ? find_entry(item.layer_key) : nullptr;
  const bool has_mech = e != nullptr && e->has_mechanics;
  if (e != nullptr && e->has_policy) {
    const ColdLayerSplit& policy = e->policy;
    switch (policy.path) {
      case ColdExpertPath::gpu_reads_ram:
        if (has_mech && e->mechanics.has_cpu_path && !e->mechanics.has_mapped_pages) {
          plan.supported = false;
          plan.refusal = "mapped cold path requested for cpu-only cold layer";
          return plan;
        }
        break;
      case ColdExpertPath::gpu_and_cpu:
        if (has_mech && !e->mechanics.has_mapped_pages) {
          plan.supported = false;
          plan.refusal = "hybrid cold path requested for layer without mapped expert pages";
          return plan;
        }
        if (has_mech && !e->mechanics.has_hybrid_pool && policy.cpu_share_of_255 > 0) {
          plan.supported = false;
          plan.refusal = "hybrid cold path requested for layer without hybrid pool support";
          return plan;
        }
        break;
      case ColdExpertPath::cpu:
        if (has_mech && !e->mechanics.has_cpu_path) {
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
        (!has_mech || (e->mechanics.has_mapped_pages && item.rows >= e->mechanics.mapped_prefill_min_rows));
    if (policy.path == ColdExpertPath::gpu_and_cpu) {
      // Prompt prefill passes never hand off to hybrid CPU workers.
      plan.cpu_share_of_255 = policy.cpu_share_of_255;
      plan.hand_to_hybrid = !item.is_prefill && policy.cpu_share_of_255 > 0;
    }
    return plan;
  }
  if (has_mech) {
    const ColdLayerMechanics& m = e->mechanics;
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
