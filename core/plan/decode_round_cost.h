// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The time one decode round of `rows` rows takes at a context on a decode placement: what the planner compares layouts
// by, and where the chooser of a session's rounds starts from (Engine::price_layout_rounds; RoundCosts refines its
// prices online).  Step by step:
//   * the step's work from the step work model (ExactStepWorkModel: a native indexer's sparse K/V read, sliding
//     windows), priced on the GPU by HardwareSpeeds::price_step_compute_ms;
//   * routed experts by their shares of the layer's routes (ExpertGroupShares): of a group of `n` experts that takes
//     `share` of them, a row touches each with p = top_k * share / n and R rows with 1 - (1 - p)^R, so only its
//     distinct touched bytes are read (a skewed router reads far fewer than the uniform touch share);
//   * cold experts where the placement put them: computed by the CPU at the CPU/GPU split's expected time over the hot
//     GPU work (HardwareSpeeds::expected_split_ms: the overlap, not their serial sum), read in place from pinned memory
//     (price_cold_read_ms: the faster of mapped reads and a gather), or staged from pageable memory (one copy per group
//     hit, read from the device then).  A layer with an expert cache finds most of them on the device (kCacheMiss*);
//   * dense layers off the device by their path (dense_offload.h): the MLP the CPU runs at T_cpu(rows), a layer the
//     ring carries where its copy outlasts what runs beside it, one read in place at the round GEMV's rate;
//   * K/V in host memory at the mapped read rate, a low-bit copy's scan, and the hosted caches' fetch;
//   * the launches of a round whose graph is cut, or that runs without graphs.
#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include "core/interfaces/kv_indexer.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/dense_offload.h"
#include "core/plan/expert_heat.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/resource_walk.h"
#include "core/plan/plan_request.h"

namespace flyx::plan {

// A pageable K/V gather's host callback and a pageable expert group's staging launch.
inline constexpr double kKvHostGatherCallbackMs = 0.005;
inline constexpr double kExpertPageableLaunchMs = 0.015;

// What launching a round costs past its kernels' own work.
struct RoundLaunchCosts {
  double segment_ms = 0.0;    // one more segment of its graph: its launch and the ring's handoff
  double ungraphed_ms = 0.0;  // running it without graphs: every kernel launched by itself
};
// `launches`: what the steps count (StepWorkEstimate::launch_count).
RoundLaunchCosts round_launch_costs(const HardwareSpeeds& speeds, int64_t launches, int rows);

// A visit's scan of its low-bit K/V copy, its block selection and refinement: their launches and syncs.
double kv_index_scan_ms(const interfaces::KvIndexerSpec& indexer, const HardwareSpeeds& speeds);

// A manifest's routed-expert groups' shares of their layers' routes (the rounds' prices here, a prompt pass's on a
// bound decode layout in the planner): measured heat where the layer has a signal, else the model's prior over the
// layer's groups, else each group's count of the layer's experts.
class ExpertGroupShares {
 public:
  ExpertGroupShares(const interfaces::ResourceManifest& manifest, const ExpertHeatTable* heat);
  // The routed experts a layer's groups hold; 0 where the manifest has no group of it.
  int total(int layer) const;
  // Whether measured heat or the model's prior says which of a layer's experts are routed to.
  bool known(int layer) const;
  // Group o's share of its layer's routes.
  double share(const interfaces::ResourceObject& o) const;

 private:
  struct Layer {
    int total = 0;
    double prior_sum = 0.0;  // 0: no prior
  };
  const ExpertHeatTable* heat_;
  std::unordered_map<int, Layer> layers_;
};

struct DecodeRoundModel {
  const interfaces::ResourceManifest* manifest = nullptr;
  const WalkPlan* walk = nullptr;             // the decode placement; null: every object on the device
  EstimateWorkForStepFn estimate;             // the step work model (ExactStepWorkModel::make_planner_callback)
  const ExpertGroupShares* shares = nullptr;  // the manifest's
  const HardwareSpeeds* speeds = nullptr;     // must be valid()
  const std::vector<DenseCpuFit>* dense_cpu = nullptr;  // the MLPs the CPU can run (PlanRequest::dense_cpu_fits)
  // Physical layers whose rounds replace their resident experts by the ones they route to (a live expert cache,
  // PlanAllocator::expert_cache_live_layers; before a publish, those the solve gave it,
  // UnifiedPlan::expert_cache_layers); null: none.
  const std::vector<int>* cache_layers = nullptr;
  // Share of touches the shared capacity misses where the solve has measured gains
  // for this round shape. Other shapes price the experts at their stated locations.
  std::unordered_map<int, double> cache_misses;
  // The model tree: the experts a row of a drafter's own expert layer routes to (tree_routed_top_k).
  const interfaces::ModuleNode* tree = nullptr;
  const interfaces::SessionKvGeometry* kv_geometry = nullptr;  // the session's: what its hosted caches fetch
  double index_scan_ms = 0.0;                                  // kv_index_scan_ms, a visit that reads a low-bit copy
  // The drafters' steps are part of the round, a drafter that drafts a step at a time running so many of them on
  // average.  Unset: the target's steps alone (price_drafter_reads prices what the drafters read).
  std::optional<double> draft_steps;
};

// The experts one row routes to in a physical layer's MoE, as the model tree's MoE node of that layer states it (a
// drafter's own expert layer's too: an MTP's); 0: no tree, or no such node.
int tree_routed_top_k(const interfaces::ModuleNode* tree, int physical_layer);

// The price of a decode round of `rows` rows (a fixed round of width w verifies w + 1) at context `ctx`; 0 where there
// is nothing to price it by: no manifest, estimate or valid speeds.
double price_decode_round(const DecodeRoundModel& model, int rows, int64_t ctx);

// Of it, what step `step` takes by itself, but for what the ring's copies and the launches add.
double price_round_step(const DecodeRoundModel& model, size_t step, int rows, int64_t ctx);

// What its target's steps read, by where: what its time is fitted to (HardwareSpeeds' round regression).  None where the
// reads alone do not say the time they take: layers the ring carries and experts staged from pageable memory are copied
// beside other work, as are the hosted caches' rows, and a low-bit K/V copy is scanned first. An expert cache's
// estimated misses price the layout but leave actual GPU and CPU reads unknown, including a running drafter's.
// CPU handoffs overlap GPU work and may fall back, even with a fixed assignment.
std::optional<ReadBytes> decode_round_reads(const DecodeRoundModel& model, int rows, int64_t ctx);

// What a round's reads of the drafters' weights take where the decode placement keeps them: from device memory at its
// rate, in place from pinned host memory at the rate a GEMV reads there (DenseRates::mapped_bytes_per_ms), copied over
// the link from pageable memory or where streamed.  A sparse lookup part (DFlash2's selector codebooks) by what its
// uses state a round reads of it.
//
// A drafter's own routed experts (an expert layer no layer step reads, which its draft round reads: an MTP's,
// drafters::mtp_routed_experts) are read by each draft step, a MoE call of its own over the draft round step's rows
// (one, an MTP's) routing to the layer's top_k as the model tree states it (tree_routed_top_k).  One step's reads are
// priced as price_decode_round prices a layer's groups: each group's distinct touched bytes by its share of the routes
// (measured heat, else the prior, else uniform), from device memory; those in pinned host memory read in place; a
// pageable group copied whole, with its staging launch, in a step that hits it.
struct DrafterReadPrice {
  double context_ms = 0.0;    // the parts the drafters' context step reads (ResourceObject::read_by_context): every
                              // round, a plain one too
  double waiting_ms = 0.0;    // ... of them, those whose context step may wait for a round that drafts
                              // (ResourceObject::context_may_wait)
  double draft_ms = 0.0;      // every part, as a drafter's draft step reads them (StepKind::drafter_round)
  double draft_hbm_ms = 0.0;  // ... from device memory
  double experts_ms = 0.0;    // one draft step's reads of a drafter's own routed experts, not in draft_ms (a round of
                              // w sequential drafts reads them w times)
  bool own_experts = false;   // a drafter's routed experts are an expert layer of their own (none of its parts)
  double bytes = 0.0;         // the drafters' weights in the manifest, their own routed experts too
};
DrafterReadPrice price_drafter_reads(const DecodeRoundModel& model);

}  // namespace flyx::plan
