// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <map>
#include <optional>
#include <string>
#include <utility>

#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/layer_ring.h"
#include "backends/cuda/runtime/offload/expert_order.h"

namespace flyx::cuda {
// The mapped path's split of a group of MoE layers (equal experts and routes, in eviction order: the larger
// projections first): each layer's cold experts at `gpu_experts` a layer.  The load sizes each layer's pages by it
// (plan_offload), and a residency change at quiescence moves the pages to it (ExpertAddressSpace::set_resident).
std::vector<int> mapped_cold_split(int experts, int routed, size_t layers, int gpu_experts);
// Complete resident slots of a mapped MoE layer at `hot` requested experts out of `experts`, anchored to the layer's
// widest expert plane (`max_stride`): the whole experts that fit in floor(hot * max_stride / granule) device pages.
// Every plane of the layer then takes enough device pages (ceil(slots * stride / granule)) to keep those exact `slots`
// experts resident across gate, up, down, and scale planes together.
inline size_t mapped_layer_resident_slots(size_t max_stride, size_t experts, size_t hot, size_t granule) {
  if (!hot || !max_stride || !granule) return 0;
  if (hot >= experts) return experts;
  const size_t pages = size_mul(hot, max_stride) / granule;
  return std::min(experts, size_mul(pages, granule) / max_stride);
}
inline size_t mapped_plane_device_pages(size_t total_pages, size_t stride, size_t experts, size_t resident_slots,
                                        size_t granule) {
  if (!resident_slots || !stride || !granule) return 0;
  if (resident_slots >= experts) return total_pages;
  return std::min(total_pages, size_add(size_mul(resident_slots, stride), granule - 1) / granule);
}
// What of an MoE layer no cold-expert path takes, mapped pages no more than the CPU's kernels or the hybrid: "GELU
// experts", "a per-expert route scale", "a router norm of its own", "an MLP beside the experts", "a norm after the
// experts", "a norm after their sum", with commas between them; empty where a cold path may take the layer.  The cold
// paths' kernels and the CPU's arithmetic were written for SwiGLU's kinds, routes weighted as the router gives them
// from the experts' own normed rows, and a sum that is the block's output; none has run a layer with one of these.
// Such a layer keeps every expert on the device at any split (LoadLayout::resident_only_why).  Defined in
// expert_path.cpp, whose device-free users read it too.
std::string cold_refusal(const flyx_moe_block& f);
// Whether the CPU path's kernels compute the layer's cold experts: a stored gate|up, or gate and up run apart, of SiTU
// or SwiGLU with no expert bias, the experts taking their format's inputs or 8-bit ones (the GPU's kernels take any
// layer a cold path takes); cpu_refusal: what of these the layer lacks (cold_refusal's, then "gate and up stacked at
// load", "the clamped SwiGLU", "expert biases", "bf16 or MXFP8 inputs", with commas between them; empty where the CPU
// path computes it).
bool cpu_computes_experts(const flyx_model_desc& d, const flyx_moe_block& f);
std::string cpu_refusal(const flyx_model_desc& d, const flyx_moe_block& f);
// Why layer streaming (gpu_layers) is not offered for a description, by what its blocks are; nullptr where it is.
// A streamed block's planes are on the device only inside its own node's lease, sized from a q|k|v stack and o
// (attention) or gate|up and down (an MLP): not offered beside attention without a k or v projection of its own (v
// from k, or another block's K/V), per-layer inputs (their block, an MLP's stage on them: linears the ring does not
// hold) or an MLP beside a layer's experts (the MoE node reads it, outside its lease).  streamed_blocks then names no
// block, and estimate_load reports no dense layers, so no fit asks for it.
const char* stream_refusal(const flyx_model_desc& d);
// The projection index is 0 for gate (or stacked gate|up), 1 for separate up, and 2 for down. Ordinary passes can
// reuse the separate gate's slot for down; layer-major passes keep each projection live across the sub-passes.
inline int prompt_slot(bool separate, int projection, bool hold) {
  if (!separate) return projection == 2;
  return !hold && projection == 2 ? 0 : projection;
}
// A layer's expert matrices as the load binds them (WeightLoader::expert_mat): stacked gate|up and down; gate, up and
// down run apart; or gate and up stacked at load, one matrix (an expert's up rows after its gate's) the gate names,
// and down.  weights: what the matrix stacks, the first naming its planes; projection: prompt_slot's.
struct BoundExperts {
  std::vector<int> weights;
  int projection = 0;
  ExpertLayout layout;
};
std::vector<BoundExperts> bound_experts(const flyx_model_desc& d, const flyx_moe_block& f, bool packed);
struct ExpertGroup {
  int experts = 0, routed = 0;
  // (gate|up, down) weights, in eviction order; a layer whose gate and up are stored apart names its gate, and the
  // address space knows an up run apart (ExpertAddressSpace::attach).
  std::vector<std::pair<int, int>> layers;
};

struct LoadLayout {
  StreamEstimate stream;
  ColdShape cold;
  std::vector<char> experts;
  std::vector<int> hot; // resident slots of each physical expert projection
  std::vector<char> movable_experts;  // also map fully resident projections so they can be evicted later
  std::vector<size_t> layer_max_stride;  // widest expert plane stride (bytes/expert) of each projection's MoE layer
  std::vector<ExpertGroup> groups;  // the mapped path's, split by mapped_cold_split
  std::vector<int> placement_blocks;  // a placed layer's first MoE block (a program can visit its weights again)
  std::vector<std::pair<int, int>> placement_weights;  // placement_blocks' gate|up and down weights
  std::vector<int> placement_visits;  // a token's visits of each: the MoE blocks on its weights
  // expert_cpu_profile (CPU path): the local decode profile's routes of each offloaded layer, by its gate|up and down
  // weights (read once, here: the plan and the placement at load take the same reading); empty where none was read.
  std::map<std::pair<int, int>, std::vector<uint64_t>> cpu_profile;
  std::array<size_t, 3> prefill_slots{};
  const char* layer_major_refusal = nullptr;  // descriptor restrictions shared with layer_major_takes
  size_t largest_plane = 0;
  size_t resident_expert_bytes = 0, workspace_bytes = 0;
  // Subsets of resident_expert_bytes and workspace_bytes not carved from DeviceArena: mapped expert pages
  // (expert_pages) and allocations made after bind_model() turns off m->packing (prefill slots, CPU cold experts,
  // placement buffers).  estimate_load() rounds only the arena-carved remainder to weight_arena_piece().
  size_t mapped_expert_bytes = 0, post_bind_workspace_bytes = 0;
  size_t pinned_bytes = 0, pageable_bytes = 0;
  bool bounce_layers = false, direct = false;
  // Where cold experts take the CPU path (cold.pairs: the CPU's arithmetic, so the tokens depend on the split) or
  // kept_whole layers stay whole, why:
  // expert_direct=0, or what keeps them off mapped pages (the driver's VMM, the pinned budget, a plane under its
  // granularity).  Empty otherwise.
  std::string cpu_why;
  // MoE layers kept whole on the device where fewer experts were asked for: off the mapped path those the CPU path's
  // kernels do not compute (cpu_computes_experts), and their count by why (cpu_refusal).
  int kept_whole = 0;
  std::map<std::string, int> kept_whole_why;
  // MoE layers no cold path takes (cold_refusal), whole on the device where fewer experts were asked for, on mapped
  // pages too: their count by why.  Apart from kept_whole, whose layers mapped pages would take (cpu_why says what
  // keeps them off those, and the driver is asked for it): these stay whole wherever cold experts go.
  std::map<std::string, int> resident_only_why;
  // Fewer layers were asked for on the device (gpu_layers) and all of them stay: why (stream_refusal), else nullptr.
  const char* stream_refusal = nullptr;
  // The streamed dense layers' host copy to pageable memory, only their ring pinned (bounce_layers).
  void bounce_stream();
  void fit_pinned(uint64_t budget);
};
// held_pinned: pinned host bytes the models open in this process hold, where the open this plans comes after they
// close (estimate_load's: an engine estimates its next split with its model open, then closes it, then opens), added
// back to the live pinned budget, which Windows counts their pages against (DXGI's non-local usage); 0 for an open.
// A budget pinned_host_mb fixes is the model's own and takes nothing back.
// device_vram: hypothetical free VRAM budget for estimate_load (0 queries live free VRAM on Windows commit checks).
LoadLayout plan_offload(const flyx_model_desc& desc, const BackendOptions& options, uint64_t held_pinned = 0,
                        uint64_t device_vram = 0, std::optional<uint64_t> free_pinned_ram_bytes = std::nullopt);
int mapped_profile_routes(const flyx_model_desc& desc, const BackendOptions& options, int rows, double* out, int n_out);
uint64_t query_pinned_budget(const BackendOptions& options);
}  // namespace flyx::cuda
