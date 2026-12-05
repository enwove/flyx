// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure placement and pricing model for VMM-mapped MoE experts. Both the live open path (plan_offload,
// ExpertAddressSpace::allocate / load_profile / rank_experts / promote(Load), analyze_hybrid_layers) and the
// dry-run cold-byte pricer (ExpertAddressSpace::cold_bytes modes 1 and 2) execute these exact functions so
// candidate estimates stay bit-identical to a fresh open without touching the device.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <utility>
#include <vector>

#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/offload/cpu_gate_up.h"
#include "backends/cuda/runtime/offload/expert_order.h"
#include "backends/cuda/runtime/offload/expert_profile.h"
#include "backends/cuda/runtime/offload/hybrid_cache.h"
#include "flyx/backend_abi.h"

namespace flyx::cuda {

constexpr uint64_t kMappedPriorWeight = 2;
constexpr int kMappedHybridPublishPairs = 256;

// The mapped path's split of a group of MoE layers (equal experts and routes, in eviction order: the larger
// projections first): each layer's cold experts at `gpu_experts` a layer. The load sizes each layer's pages by it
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

// Allocation class and initial VMM page counts of one mapped expert plane at load time.
// Planes strictly smaller than `granule` with `hot > 0` go into model memory (permanently device-resident, no VMM
// mapping); at `hot == 0` or `bytes >= granule`, they are VMM-mapped with `device_pages` device-backed granules.
struct MappedPlanePlan {
  bool in_model_memory = false;
  size_t total_pages = 0;
  size_t device_pages = 0;
};

inline MappedPlanePlan plan_mapped_plane(size_t bytes, size_t experts, size_t hot, size_t layer_max_stride,
                                         size_t granule) {
  if (!bytes || !experts || !granule) return {};
  if (bytes < granule && hot > 0) return {true, 0, 0};
  const size_t stride = bytes / experts;
  const size_t max_stride = layer_max_stride ? layer_max_stride : stride;
  const size_t total_pages = size_add(bytes, granule - 1) / granule;
  const size_t slots = mapped_layer_resident_slots(max_stride, experts, hot, granule);
  const size_t device_pages = mapped_plane_device_pages(total_pages, stride, experts, slots, granule);
  return {false, total_pages, device_pages};
}

struct ExpertGroup {
  int experts = 0, routed = 0;
  // (gate|up, down) weights, in eviction order; a layer whose gate and up are stored apart names its gate, and the
  // address space knows its up (ExpertAddressSpace::attach).
  std::vector<std::pair<int, int>> layers;
  // Parallel to layers: 1 when only drafter (e.g. HC/MTP) MoE blocks reference this layer's weights, 0 for target.
  std::vector<uint8_t> draft_only;
};

enum class MappedPlaneRole : uint8_t { kPayload = 0, kBlockScales = 1, kExpertScales = 2 };

struct MappedPlaneSpec {
  MappedPlaneRole role = MappedPlaneRole::kPayload;
  size_t bytes = 0;
};

struct MappedWeightSpec {
  size_t total_bytes = 0;  // ExpertLayout::bytes(), used for group eviction sort
  HybridMatDesc hybrid{};
  std::vector<MappedPlaneSpec> planes;  // exact WeightLoader::expert_mat() allocation order
};

struct MappedMoeVisitSpec {
  int block_index = 0;
  int n_experts = 0;
  int top_k = 0;
  int hidden = 0;
  int inter = 0;
  int gate = -1;  // gate_up when !separate, gate when separate
  int up = -1;    // -1 when !separate
  int down = -1;
  bool separate = false;
  bool is_draft = false;
  std::vector<uint16_t> prior;  // non-empty iff model supplied a nonzero expert_prior
};

struct MappedModelSpec {
  int n_weights = 0;
  std::map<int, MappedWeightSpec> weights;
  std::vector<MappedMoeVisitSpec> visits;  // ascending block_index order (matches offload_plan.cpp)
  bool profiles_enabled = false;
  std::filesystem::path profile_dir;
  int expert_hybrid = 0;
  int expert_hybrid_share = -1;
  bool nvfp4_vec = false;
  bool nvfp4_q8 = false;
  bool situ_exact = false;
  // Precomputed FNV-1a fingerprints keyed by the exact first-attach visit index sequence (Pass 1 target, Pass 2 draft).
  std::map<std::vector<int>, uint64_t> fingerprints;
};

struct MappedSplitResult {
  std::vector<int> hot;                  // [n_weights], initialized to cap
  std::vector<size_t> layer_max_stride;  // [n_weights], widest plane stride across active visits
  std::vector<ExpertGroup> groups;       // eviction-ordered groups (OffloadPlan::groups)
};

// Bank grouping, eviction sort, mapped_cold_split, and layer_max_stride (shared by plan_offload and dry-run open).
MappedSplitResult plan_mapped_bank_split(const MappedModelSpec& spec, int cap, bool target_only);

// Exact sequence of visit indices in `spec.visits` that first attach each cold bank in Pass 1 (target) then Pass 2
// (draft, omitted when target_only), matching bind.cpp + ExpertAddressSpace::attach() fingerprint order.
std::vector<int> mapped_attach_sequence(const MappedModelSpec& spec, const MappedSplitResult& split, bool target_only);

// Precompute fingerprints for all unique first-attach sequences across cap = 0 .. max_experts (both target_only=false
// and target_only=true) using a prefix trie so shared prefixes are hashed once.
void precompute_mapped_fingerprints(MappedModelSpec& spec,
                                    const std::function<uint64_t(uint64_t prev_hash, int visit_idx)>& hash_visit);

// ---- Shared load-time profile resolution, expert ranking, and page swaps -------------------------------------------

struct MappedBankHeatRef {
  bool draft_only = false;
  const std::vector<uint16_t>* prior = nullptr;
  std::vector<uint64_t>* heat = nullptr;
  std::vector<uint64_t>* order_scores = nullptr;
};

struct MappedHeatResult {
  bool has_prior = false;
  bool warm_start = false;
  uint64_t local_slots = 0;
};

// Blends local profile counts with model-supplied priors (kMappedPriorWeight pseudo-routes per prior count) using the
// exact all-non-draft-have-prior rule of ExpertAddressSpace::load_profile().
MappedHeatResult resolve_mapped_heat(const std::vector<ProfileLayer>& loaded_layers,
                                     const std::vector<MappedBankHeatRef>& banks);

struct MappedPlaneStateView {
  int weight = 0;
  size_t stride = 0;
  bool is_scale = false;
  const std::vector<uint8_t>* hot = nullptr;  // empty when in model memory
};

struct MappedRankBankRef {
  std::pair<int, int> pair{-1, -1};
  int up = -1;
  ExpertOrder* order = nullptr;
  size_t* desired = nullptr;
};

// Computes per-bank desired expert counts by route density and runs ExpertOrder::update (plus boundary-page padding
// when `all` is true). Invokes `on_swap(bank_idx, slot_a, slot_b)` on every expert swap and returns per-bank swap
// counts. Shared by ExpertAddressSpace::rank_experts() and plan_mapped_open().
std::vector<size_t> plan_rank_experts(const std::vector<MappedPlaneStateView>& planes,
                                      const std::vector<MappedRankBankRef>& banks, size_t granule, bool all,
                                      const std::function<void(size_t bank_idx, int a, int b)>& on_swap = {});

struct MappedPageSwap {
  size_t device_plane = 0;
  size_t device_page = 0;
  size_t host_plane = 0;
  size_t host_page = 0;
};

struct MappedLoadBankView {
  std::pair<int, int> pair{-1, -1};
  int up = -1;
  const ExpertOrder* order = nullptr;
};

// Computes the exact unpriced load-time page exchange list for promote(Placement::Load).
std::vector<MappedPageSwap> plan_load_page_swaps(const std::vector<MappedPlaneStateView>& planes,
                                                 const std::vector<MappedLoadBankView>& banks, size_t granule);

// ---- Dry-run fresh open and cold-byte pricing ----------------------------------------------------------------------

struct PlannedMappedPlane {
  int weight = 0;
  MappedPlaneRole role = MappedPlaneRole::kPayload;
  size_t experts = 0;
  size_t stride = 0;
  size_t layer_max_stride = 0;
  size_t payload_stride = 0;
  bool is_scale = false;
  bool in_model_memory = false;
  std::vector<uint8_t> hot;  // [total_pages], 1=device, 0=host (empty when in_model_memory)
  bool host_reads = false;   // set by dry-run start_hybrid grant check
};

struct PlannedMappedBank {
  std::pair<int, int> weights{-1, -1};
  int up = -1;
  ExpertOrder order;
  std::vector<uint64_t> heat;
  std::vector<uint16_t> prior;
  int planned = 0;
  size_t desired = 0;
  int top_k = 0;
  int visits = 0;
  std::vector<int> target_top_ks;
  explicit PlannedMappedBank(size_t n = 0) : order(n), heat(n) {}
};

struct PlannedMappedPair {
  std::pair<int, int> weights{-1, -1};
  int up = -1;
  int n_experts = 0;
  int hidden = 0;
  int inter = 0;
  int top_k = 0;
  bool separate = false;
  bool is_draft = false;
  bool cpu_ok = false;
  bool hybrid_down = false;
  bool gate_scale_copy = false;
  bool up_scale_copy = false;
  bool down_scale_copy = false;
};

struct PlannedMappedOpen {
  size_t granule = 0;
  MappedSplitResult split;
  std::vector<PlannedMappedPlane> planes;
  std::map<std::pair<int, int>, PlannedMappedBank> banks;
  std::vector<PlannedMappedPair> pairs;
  uint64_t fingerprint = kFingerprintSeed;
  bool has_prior = false;
  bool warm_start = false;
  bool any_hybrid = false;
  bool any_hybrid_down = false;
  bool has_target_bank = false;
};

using MappedProfileLoader = std::function<bool(uint64_t fingerprint, std::vector<ProfileLayer>* layers)>;

// Dry-run of a fresh mapped open at `cap` (plain target when target_only=true, full descriptor when false).
// Executes the same bank split, allocation class, attach order, fingerprint lookup, profile/prior resolution,
// load-time rank_experts + promote(Load), and hybrid eligibility / host-read grant checks as a real open.
PlannedMappedOpen plan_mapped_open(const MappedModelSpec& spec, int cap, bool target_only, size_t granule,
                                   bool host_reads_supported, const MappedProfileLoader& load_profile = {});

struct PlannedHybridPolicy {
  bool eligible = false;
  bool whole_mode = false;
  HybridTake take_1{};
  int share_1 = 255;
};

using HybridPolicyLookup =
    std::function<PlannedHybridPolicy(const PlannedMappedPair& pair, const PlannedMappedBank& bank,
                                      double host_route_share)>;

// Prices expected target-token cold host traffic from a PlannedMappedOpen across the four ABI 83 buckets
// (mapped_only, hybrid_gu, hybrid_gu_down, hybrid_whole).
flyx_cold_bytes_point price_mapped_open(const PlannedMappedOpen& plan, bool hybrid_active_1,
                                        const HybridPolicyLookup& hybrid_policy = {});

}  // namespace flyx::cuda
