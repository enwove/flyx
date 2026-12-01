// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <string>

#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/layer_ring.h"
#include "backends/cuda/runtime/offload/expert_order.h"

namespace flyx::cuda {
// The mapped path's split of a group of MoE layers (equal experts and routes, in eviction order: the larger
// projections first): each layer's cold experts at `gpu_experts` a layer.  The load sizes each layer's pages by it
// (plan_offload), and a residency change at quiescence moves the pages to it (ExpertAddressSpace::set_resident).
std::vector<int> mapped_cold_split(int experts, int routed, size_t layers, int gpu_experts);
// The prompt staging slot (0 or 1) of a mapped layer's projection (0 gate|up or gate, 1 a separately stored up, 2
// down): stacked gate|up 0 and down 1; gate, up and down stored apart 0, 1 and 0, so each upload overlaps the GEMM
// before it.
inline int prompt_slot(bool separate, int projection) { return separate ? projection == 1 : projection == 2; }
struct ExpertGroup {
  int experts = 0, routed = 0;
  // (gate|up, down) weights, in eviction order; a layer whose gate and up are stored apart names its gate, and the
  // address space knows its up (ExpertAddressSpace::attach).
  std::vector<std::pair<int, int>> layers;
};

struct OffloadPlan {
  StreamEstimate stream;
  ColdShape cold;
  std::vector<char> experts;
  std::vector<int> hot; // resident slots of each physical expert projection
  std::vector<ExpertGroup> groups;  // the mapped path's, split by mapped_cold_split
  std::vector<int> placement_blocks;
  std::array<size_t, 2> prefill_slots{};
  size_t largest_plane = 0;
  size_t resident_expert_bytes = 0, workspace_bytes = 0;
  // Subsets of resident_expert_bytes and workspace_bytes not carved from DeviceArena: mapped expert pages
  // (expert_pages) and allocations made after bind_model() turns off m->packing (prefill slots, CPU cold experts,
  // placement buffers).  estimate_load() rounds only the arena-carved remainder to weight_arena_piece().
  size_t mapped_expert_bytes = 0, post_bind_workspace_bytes = 0;
  size_t pinned_bytes = 0, pageable_bytes = 0;
  bool bounce_layers = false, direct = false;
  // Where cold experts take the CPU path (cold.pairs: the CPU's arithmetic, so the tokens depend on the split) or
  // separate_resident layers stay whole, why:
  // expert_direct=0, or what keeps them off mapped pages (the driver's VMM, the pinned budget, a plane under its
  // granularity).  Empty otherwise.
  std::string cpu_why;
  // MoE layers whose gate and up are stored apart, kept whole on the device where fewer experts were asked for: off
  // the mapped path, the CPU path's kernels take only stacked gate|up.
  int separate_resident = 0;
  void fit_pinned(uint64_t budget);
};
// held_pinned: pinned host bytes the models open in this process hold, where the open this plans comes after they
// close (estimate_load's: an engine estimates its next split with its model open, then closes it, then opens), added
// back to the pinned budget, which Windows counts their pages against (DXGI's non-local usage); 0 for an open.
OffloadPlan plan_offload(const flyx_model_desc& desc, const BackendOptions& options, uint64_t held_pinned = 0);
uint64_t query_pinned_budget(const BackendOptions& options);

// Whether a 3D MoE expert weight [E, N, K] can be stream-quantized to compact per-expert NVFP4 at load without
// inflating already-narrow GGML quantizations (mirrors WeightLoader::lin_stack_quant's >= 10% savings guard).
inline bool expert_can_compact_nvfp4(const flyx_weight& w, bool packed_blocks, bool compact_packed) {
  if (!w.t || w.t->ndim != 3) return false;
  const int64_t E = w.t->shape[0], N = w.t->shape[1], K = w.t->shape[2];
  if (E <= 0 || N <= 0 || K <= 0 || K > INT_MAX || (K % 64) != 0) return false;
  if (w.t->dtype == FLYX_DT_NVFP4 || w.t->dtype == FLYX_DT_GGML_NVFP4) return false;
  if (packed_blocks && blocks_supported(w.t->dtype, int(K))) {
    if (!compact_packed || w.scale2) return false;
    const BlockLayout lo = blocks_layout(w.t->dtype);
    const size_t per_row = size_t(K) / size_t(lo.values);
    const size_t packed_b = size_mul(size_mul(size_t(E), size_t(N)),
                                     per_row * (size_t(lo.stride) + size_t(lo.scales) * sizeof(uint16_t)));
    const size_t nvfp4_b = size_mul(size_mul(size_t(E), size_t(N)), size_t(K)) / 2 +
                           size_mul(size_mul(size_t(E), size_t(N)), size_t(K)) / 16 + size_t(E) * sizeof(float);
    return packed_b * 10 >= nvfp4_b * 11;
  }
  return w.t->dtype == FLYX_DT_BF16 || w.t->dtype == FLYX_DT_F16 || w.t->dtype == FLYX_DT_F32 ||
         w.t->dtype == FLYX_DT_F64 || w.t->dtype == FLYX_DT_F8E4M3;
}

// Whether an MTP MoE block's expert projections all qualify for compact resident NVFP4 (stacking separate gate/up
// into [E, 2*I, H] + down [E, H, I]).
inline bool mtp_moe_compact_nvfp4(const flyx_model_desc& d, const BackendOptions& o, const flyx_moe_block& f,
                                  bool compact_packed) {
  auto ok = [&](int w) {
    return w >= 0 && w < d.n_weights && expert_can_compact_nvfp4(d.weights[w], o.packed_blocks, compact_packed);
  };
  return (f.separate_gate_up ? (ok(f.gate) && ok(f.up)) : ok(f.gate_up)) && ok(f.down);
}

// Exact resident GPU bytes for an MTP MoE block compacted to stacked NVFP4 gate_up [E, 2*I, H] + down [E, H, I].
inline uint64_t mtp_moe_nvfp4_bytes(const flyx_moe_block& f) {
  const uint64_t E = uint64_t(f.n_experts), H = uint64_t(f.hidden), I = uint64_t(f.inter);
  const uint64_t gu = E * (2 * I) * H / 2 + E * (2 * I) * H / 16 + E * sizeof(float);
  const uint64_t dn = E * H * I / 2 + E * H * I / 16 + E * sizeof(float);
  return gu + dn;
}
}  // namespace flyx::cuda
