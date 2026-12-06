// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The unified cold-expert interface (weight-offload.md): one narrow backend entry point that encapsulates all three
// cold-expert execution mechanics (the GPU reading host pages, the CPU computing whole experts, and both at once
// through the in-graph mailbox) behind a single per-layer decision.
//
// The planner and upper layers only say how much goes where: each layer carries its own cold-execution policy (its
// path and the CPU's share of its cold pairs), never one global scalar. Layers differ in width, depth, routed rows
// and per-expert rows (rows_per_expert), so one share cannot balance every layer's CPU work against the GPU's; the
// executor stores a policy per layer and decides per visit.
//
// Policies are explicit per-layer overrides: a layer without one keeps the placement-driven dispatch (every mechanic
// the placement allows stays allowed), while a set policy vetoes the mechanics it does not name. Production loads set
// none yet (the planner owns them later); the load default below only records the open's choice for layers to inherit
// once the planner refines them.
//
// The in-graph mailbox is kept: the doorbell/ticket protocol completes inside whole-round CUDA Graphs (no host sync
// between graphs), so the executor reports graphs as allowed. Concurrency waits for the current batch/pass to end:
// a policy set takes effect at the next visit, and a visit in flight runs to completion (the pool answers or the GPU
// falls back before the next visit starts), so there is no mid-pass preemption.
//
// CPU attention plugs into this same mechanism later (speed-table.md): the dispatch below is already keyed by a CPU
// work kind with a channel per layer, and the mailbox plus worker pool are kind-agnostic (a generation answered or
// refused). No attention kernels exist yet: the executor answers whether a kind is supported, and only cold experts
// dispatch today.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>

namespace flyx::cuda {

// Where a layer's cold experts compute (names.md: ColdExpertPath): the GPU reads their host pages over the link, the
// GPU and the CPU split them (part of a round's host gate|up on CPU workers through the mailbox), or the CPU computes
// whole experts with its own arithmetic.
enum class ColdExpertPath { gpu_reads_ram, gpu_and_cpu, cpu };

// What a unit of CPU work through the mailbox computes: cold experts today; part of attention later, which reuses the
// same in-graph mailbox and worker pool with its own kind tag. No attention kernels exist yet.
enum class CpuWorkKind { cold_expert, attention };

// One layer's cold-execution policy: its path and the CPU's share of its cold pairs (of 255). The share is per layer
// (see above), never one global scalar: 0 keeps every cold pair on the GPU, 255 hands the CPU every pair it can take.
// The pool seeds a layer's online take from its share where set, then tunes it from each visit's wait.
struct ColdLayerSplit {
  ColdExpertPath path = ColdExpertPath::gpu_reads_ram;
  uint8_t cpu_share_of_255 = 0;
};

// A generic per-layer CPU work unit dispatched through the in-graph mailbox and worker pool: its kind (cold experts
// now, attention later), the layer it belongs to (the runner's MoE block address, stable for the load), and the
// visit's row count.
struct ColdWorkItem {
  CpuWorkKind kind = CpuWorkKind::cold_expert;
  const void* layer_key = nullptr;
  int rows = 0;
};

// The decided dispatch for one work item: which mechanics run it. A layer without an explicit policy keeps every
// The unified cold-path execution decision for one layer visit. Each path sets whether the visit can use each
// mechanic the placement allows; attention sets none (unsupported, so the GPU keeps the work: no kernels exist yet).
struct ColdWorkPlan {
  bool read_mapped_pages = false;  // the GPU reads host pages (gpu_reads_ram, and the GPU's part of gpu_and_cpu)
  bool run_cpu_path = false;       // the CPU computes whole experts (cpu)
  bool hand_to_hybrid = false;     // the mailbox hands part of the visit to CPU workers (gpu_and_cpu)
  uint8_t cpu_share_of_255 = 0;           // 0..255 share handed to CPU workers (255 when unset)
};

class HybridPool;

// The unified cold-path interface. The runner/offload runtime calls plan_work for each layer visit; the mechanics
// (mapped reads, the CPU whole-expert path, the hybrid mailbox workers) stay where they are, behind this decision.
class ColdWorkExecutor {
 public:
  ColdWorkExecutor() = default;

  // Bind the shared HybridPool and each MoE layer's hybrid slot index so per-layer ColdLayerSplit::cpu_share_of_255
  // seeds and bounds that layer's narrow/wide HybridPool slots immediately.
  void bind_hybrid_pool(HybridPool* pool);
  void bind_layer_hybrid_index(const void* layer_key, int hybrid_index);

  // The load's default policy for layers without their own (from the backend options at open: mapped, hybrid, or CPU
  // path).
  void set_default_policy(ColdLayerSplit policy) { default_ = policy; }
  ColdLayerSplit default_policy() const { return default_; }
  // Record an automatic load-time policy without overwriting HybridPool's startup seed (e.g. 128 on auto).
  void init_layer_policy(const void* layer_key, ColdLayerSplit policy);
  void set_layer_policy(const void* layer_key, ColdLayerSplit policy);
  bool has_layer_policy(const void* layer_key) const {
    return layer_key && layers_.find(layer_key) != layers_.end();
  }
  ColdLayerSplit layer_policy(const void* layer_key) const {
    if (layer_key) {
      const auto it = layers_.find(layer_key);
      if (it != layers_.end()) return it->second.policy;
    }
    return default_;
  }
  // The single entry point the runner/offload runtime calls for a layer's cold work.
  ColdWorkPlan plan_work(const ColdWorkItem& item) const;
  // Per-layer vetoes for the publish/dispatch sites: an unset layer keeps the placement-driven dispatch.
  bool takes_hybrid_for(const void* layer_key) const {
    return plan_work(ColdWorkItem{CpuWorkKind::cold_expert, layer_key, 1}).hand_to_hybrid;
  }
  bool takes_cpu_for(const void* layer_key) const {
    const ColdWorkPlan p = plan_work(ColdWorkItem{CpuWorkKind::cold_expert, layer_key, 1});
    return p.run_cpu_path || p.hand_to_hybrid;
  }
  // CPU attention plugs in later through this same mailbox and pool: today only cold experts dispatch.
  static bool supports_cpu_work(CpuWorkKind kind) { return kind == CpuWorkKind::cold_expert; }
  static const char* path_name(ColdExpertPath path) {
    switch (path) {
      case ColdExpertPath::gpu_reads_ram: return "gpu_reads_ram";
      case ColdExpertPath::gpu_and_cpu: return "gpu_and_cpu";
      case ColdExpertPath::cpu: return "cpu";
    }
    return "gpu_reads_ram";
  }
  static const char* work_kind_name(CpuWorkKind kind) {
    return kind == CpuWorkKind::cold_expert ? "cold_expert" : "attention";
  }
  // The mailbox completes inside whole-round CUDA Graphs (doorbell/ticket, no host handoff between graphs).
  bool allows_graphs() const { return true; }
  // No mid-pass preemption: a policy set takes effect at the next visit; a visit in flight runs to completion.
  bool preemptible() const { return false; }
  size_t layer_policies() const { return layers_.size(); }
  int layer_hybrid_index(const void* layer_key) const {
    if (!layer_key) return -1;
    const auto it = hybrid_indices_.find(layer_key);
    return it != hybrid_indices_.end() ? it->second : -1;
  }
  void clear() {
    layers_.clear();
    hybrid_indices_.clear();
  }

 private:
  struct LayerEntry {
    ColdLayerSplit policy;
    bool sync_pool = true;
  };
  void sync_layer(const void* layer_key) const;

  ColdLayerSplit default_ = {};
  HybridPool* pool_ = nullptr;
  std::map<const void*, LayerEntry> layers_;
  std::map<const void*, int> hybrid_indices_;
};

}  // namespace flyx::cuda
