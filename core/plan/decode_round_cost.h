// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The time one decode round of `rows` rows takes through the target model's layers at a context, priced over a
// solved decode placement with the physics of the decode layout's own price (decode_round_price.cpp):
//   * each step's work from the step work model (ExactStepWorkModel: a native indexer's sparse K/V read, sliding
//     windows), priced on the GPU by HardwareSpeeds::price_step_compute_ms;
//   * routed experts by their measured heat (ExpertHeatTable), else the model's prior, else uniform: a group whose
//     share of the layer's routes is `share` is touched by a row with p = top_k * share / experts and by a round of R
//     rows with 1 - (1 - p)^R, so only its distinct touched bytes are read (a skewed router reads far fewer distinct
//     bytes than the uniform touch share a hand-rolled roofline assumes);
//   * a layer whose rounds bring the experts they route to onto the device (DecodeRoundModel::cache_layers, the
//     backend's expert cache) without heat or a prior: its routed experts read from device memory.  Uniform shares say
//     nothing of which experts its slots come to hold, and priced on them its rounds read half their experts over the
//     bus where the cache finds nine in ten on the device (NemoChonk Nano on an RTX 5090); a round priced above its
//     cost is not chosen, so the clock never corrects it (RoundCosts), and one priced below is chosen and corrected in
//     its first rounds;
//   * cold experts where the placement put them: run on the CPU (ObjectLocation::host_compute) at the CPU/GPU split's
//     expected time over the hot GPU work (HardwareSpeeds::expected_split_ms over the plan's cold split, the overlap,
//     not their serial sum), read in place over PCIe from pinned RAM (price_cold_moe_ms: the faster of mapped reads
//     and a gather), or staged from pageable RAM (one copy per hit group);
//   * dense layers off the device by their path (dense_offload.h): the MLP the CPU runs at T_cpu(rows), which climbs
//     with the rows past the CPU's memory rate; a streamed layer, or a CPU layer's rest, where its copy outlasts what
//     runs beside it; read in place at the round GEMV's rate;
//   * K/V the placement reads in place from host RAM at the mapped read rate.
// Speculation seeds its round-cost priors from it (Engine::seed_unified_round_costs) where the load timed no round;
// RoundCosts refines the priors online.  The drafter's own steps are not priced here (StepKind::drafter_*):
// price_drafter_reads prices what they read.
#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/dense_offload.h"
#include "core/plan/expert_heat.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/resource_walk.h"
#include "core/plan/unified_planner.h"

namespace flyx::plan {

// Fixed per-round costs shared with UnifiedPlanner's decode pricing: a pageable K/V gather's host callback and a
// pageable expert group's staging launch.
inline constexpr double kKvHostGatherCallbackMs = 0.005;
inline constexpr double kExpertPageableLaunchMs = 0.015;

// One expert's share of routes. A row picks top_k distinct experts, consecutive rows may repeat them.
double expert_touch_probability(double share, int top_k, int rows);

// A manifest's routed-expert groups' shares of their layers' routes (the rounds' prices here, a prompt pass's on a
// bound decode layout in the planner): measured heat where the layer has a signal, else the model's prior over the
// layer's groups, else each group's count of the layer's experts.
class ExpertGroupShares {
 public:
  ExpertGroupShares(const interfaces::ResourceManifest& manifest, const ExpertHeatTable* heat);
  // The routed experts a layer's groups hold; 0 where the manifest has no group of it.
  int total(int layer) const;
  // Whether the model gives a routing prior over the layer's groups.
  bool has_prior(int layer) const;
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
  // The decode placement (UnifiedPlan::walk_plan / object_locations); null or short: every object on the device.
  const WalkPlan* walk = nullptr;
  const std::vector<interfaces::ObjectLocation>* locations = nullptr;
  EstimateWorkForStepFn estimate;            // the step work model (ExactStepWorkModel::make_planner_callback)
  const ExpertHeatTable* heat = nullptr;     // null or no signal at a layer: the manifest's prior, else uniform
  const HardwareSpeeds* speeds = nullptr;    // must be valid()
  const std::vector<DenseCpuFit>* dense_cpu = nullptr;  // the MLPs the CPU can run (PlanRequest::dense_cpu_fits)
  // Physical layers whose rounds replace their resident experts by the ones they route to (a live expert cache,
  // PlanAllocator::expert_cache_live_layers; before a publish, those the solve gave it,
  // UnifiedPlan::expert_cache_layers); null: none.
  const std::vector<int>* cache_layers = nullptr;
  // The model tree: the experts a row of a drafter's own expert layer routes to (tree_routed_top_k); a layer it
  // states none for (or null) prices none of those experts.
  const interfaces::ModuleNode* tree = nullptr;
};

// The experts one row routes to in a physical layer's MoE, as the model tree's MoE node of that layer states it (a
// drafter's own expert layer's too: an MTP's); 0: no tree, or no such node.
int tree_routed_top_k(const interfaces::ModuleNode* tree, int physical_layer);

struct DecodeRoundPrice {
  double ms = 0.0;               // the round's time through the target's layers, embed and head
  double cold_ms = 0.0;          // of ms: what cold experts, dense layers off the device and host reads add past the
                                 // GPU's own work
  double expert_bytes = 0.0;     // distinct routed-expert bytes the round touches (every location)
  double cold_expert_bytes = 0.0;  // of those, the ones off the device
  double kv_read_bytes = 0.0;    // K/V the round's attention reads
  bool ok = false;               // false: no manifest, no estimate or no valid speeds (nothing priced)
};

// The price of a decode round of `rows` rows (a fixed round of width w verifies w + 1) at context `ctx`.
DecodeRoundPrice price_decode_round(const DecodeRoundModel& model, int rows, int64_t ctx);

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
