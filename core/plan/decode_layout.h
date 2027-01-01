// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The steady decode layout: where each object of a model lives while rounds of one width run at one context.
//
// The placement has one record, the walk plan (DecodeDraft::walk).  It is decided one question at a time, in this
// order.  Each stage reads the request (DecodeProblem), what the manifest says of the model (DecodeFacts) and the
// answers before it, and writes its own:
//
//   what is no choice: graphs, session state            base_layout               decode_residency.cpp
//   which K/V a device too small for it gives up        demote_kv_to_fit
//   which weights the rounds keep on the device         place_weights
//   which host copies are pinned, which pageable        place_host_copies         decode_host_copies.cpp
//   how each dense weight off the device is read        place_dense_paths         decode_dense_paths.cpp
//   which layers' expert caches the answers so far left confirm_expert_caches     decode_host_copies.cpp
//   which cold experts the CPU computes                 place_cold_experts        decode_cold_experts.cpp
//   which residents keep a host copy too                keep_host_mirrors         decode_host_copies.cpp
//   what a round then costs                             price_layout_round        decode_round_price.cpp
//
// solve_decode_candidate runs them for one variant (K/V mode, dense paths) under one set of budgets.
// DecodeLayoutSolver (decode_search.cpp) compares the variants.  Nothing here reads live state or keeps anything of its
// own; two caches of facts about manifests, the planner's, are read and filled (PlacementIndexCache and ManifestFn's).
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/interfaces/kv_indexer.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/decode_placement.h"
#include "core/plan/decode_round_cost.h"
#include "core/plan/dense_offload.h"
#include "core/plan/expert_heat.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/resource_walk.h"
#include "core/plan/sort_value.h"
#include "core/plan/unified_planner.h"
#include "core/plan/walk_index.h"

namespace flyx::plan {

// A request as every candidate reads it.
struct DecodeProblem {
  DecodeProblem(const PlanRequest& request, int64_t post_ctx);
  DecodeProblem(const DecodeProblem&) = delete;
  DecodeProblem& operator=(const DecodeProblem&) = delete;

  const PlanRequest& req;
  int64_t capacity;    // the positions the session's K/V is sized for
  int64_t context;     // the context the rounds run at
  int64_t bucket_end;  // the end of its K/V bucket: rounds up to here run on the layout without a new solve
  int rows;            // a round's rows: 1 + its drafts
  PrefillBudgets budgets;
  WalkOptions walk;
  interfaces::KvIndexerSpec indexer;
  int64_t selected_tokens;      // the positions the indexer selects for a row
  const HardwareSpeeds& rates;  // the request's where they are valid, else the conservative defaults
  double stage_bytes_per_ms;    // pageable memory to the pinned ring
  bool cpu_backend;
  bool unlimited_device;

  // A visit's scan of the low-bit copy, its block selection and refinement: their launches and syncs.
  double index_scan_ms() const;
};

// What a manifest says of the model, the same wherever its objects are placed.
struct DecodeFacts {
  DecodeFacts(const DecodeProblem& p, std::shared_ptr<const interfaces::ResourceManifest> m, bool kv_indexed);
  DecodeFacts(const DecodeFacts&) = delete;
  DecodeFacts& operator=(const DecodeFacts&) = delete;

  std::shared_ptr<const interfaces::ResourceManifest> manifest;
  std::string refusal;             // why no layout of it can be solved; the rest is then unset
  std::optional<WalkIndex> index;

  // The visits that read their K/V through an index: a low-bit copy (Strata's kv_draft), or the model's own (QSA).
  std::unordered_set<int> strata_visits;
  std::unordered_set<int> native_visits;
  uint64_t indexed_kv_bytes = 0;       // those visits' exact K/V
  uint64_t indexed_kv_read_bytes = 0;  // what a round reads of it
  uint64_t draft_kv_bytes = 0;         // the low-bit copies
  bool native_kv_was_on_host = false;  // the previous decode layout kept the natively indexed K/V in host memory

  // The weights by class, in manifest order; a layer's experts hottest first.
  std::vector<int> dense, head, drafter, embed;
  std::map<int, std::vector<int>> experts;
  std::unordered_set<int> cacheable_layers;  // layers whose residents rounds may replace by the experts they route to
  std::optional<ExpertGroupShares> shares;
  std::vector<double> share;  // per object: an expert group's part of its layer's routes
  std::vector<double> bonus;  // per object: what holding it on is worth besides, in share units (order only)
  std::map<int, std::vector<double>> cache_gains;  // expected additional hits per slot, weighted by layer visits
  bool has_heat = false;

  std::vector<StepWorkEstimate> step_work;              // per step, at the round's rows
  std::unordered_map<int, StepWorkEstimate> layer_work;  // a layer's first step's
  std::vector<int> dense_visits;                         // per object: the steps that read it (dense weights only)
  std::vector<double> dense_flops_per_row;               // per object: its steps' GEMM FLOPs a row
  double graph_segment_ms = 0.0;  // what one more segment of a round's graph costs: its launch and the ring's handoff
  double graph_loss_ms = 0.0;     // what a round without graphs costs more: every kernel launched by itself

  // The steps of a round that run `layer` (a looped layer has several; at least 1).
  int visits_of(int layer) const;
  // Whether a layer step runs `layer`; a drafter's own expert layer has none.
  bool has_layer_step(int layer) const { return layer_visits.count(layer) != 0; }
  // The experts of `layer` a row routes to.
  int routed_top_k(int layer) const;
  // Expert group `o`'s part of its layer's routes, uniform without heat; 0 for any other object.
  double route_share(const interfaces::ResourceObject& o) const;
  StepWorkEstimate work_at(size_t step, int rows) const;

  std::unordered_map<int, int> layer_visits;

 private:
  const DecodeProblem& problem_;

  void read_kv(bool kv_indexed);
  void read_weights();
  void rank_experts();
  void read_step_costs();
  void read_cache_gains();
};

// One way to run the rounds.
struct DecodeVariant {
  bool kv_indexed = false;          // through the low-bit copy, the exact K/V in host memory
  bool native_kv_host = false;      // the natively indexed K/V in host memory
  bool dense_offload = false;       // dense weights off the device take their cheapest path (dense_offload.h)
  bool disable_own_graphs = false;  // without graphs, their room lent to the weights
};

// What the stages of one candidate read.
struct DecodeTask {
  const DecodeProblem& problem;
  const DecodeFacts& facts;
  DecodeVariant variant;
  PrefillBudgets budgets;  // the problem's, with graph room lent to it and less what the pageable stage needs

  const interfaces::ResourceManifest& manifest() const { return *facts.manifest; }
  const RuntimeStateSnapshot& state() const { return problem.req.state; }
  const WorkBatch& work() const { return problem.req.work; }
  // The manifest keeps the drafter available on every layout. Plain and lookup rounds can run its context
  // step, but neither pay for a draft nor hide a ring copy behind one.
  bool runs_step(size_t s) const {
    return manifest().steps[s].kind != interfaces::StepKind::drafter_round || reply_class(work()) == ReplyClass::drafted;
  }
  size_t objects() const { return facts.manifest->objects.size(); }
  const interfaces::ResourceObject& object(int id) const { return facts.manifest->objects[size_t(id)]; }
  WalkResult walk(const WalkPlan& wp) const { return plan::walk(*facts.index, wp, problem.walk); }
};

// A weight the residency holds and what that saves a round per byte.
struct HeldWeight {
  int id = -1;
  double density = 0.0;  // ms / byte
};
// Whether `a` saves less a byte than `b`: neither where they are equal but for rounding.
inline bool worth_less(const HeldWeight& a, const HeldWeight& b) {
  return sort_value(a.density) < sort_value(b.density);
}

// A layout as far as it is decided.
struct DecodeDraft {
  WalkPlan walk;
  std::string error;  // set by the stage that found no layout

  bool kv_demoted = false;           // exact K/V left the device for want of room
  bool draft_demoted = false;        // low-bit copies did
  double indexed_kv_worth_ms = 0.0;  // what the room K/V indexing would free saves a round as weights
  std::vector<HeldWeight> held;      // the weights the search placed on the device
  std::map<int, int> caches;         // the layers with an expert cache, and the experts a row routes to there
  bool any_streamed = false;         // a dense weight comes through the decode dense ring
  bool any_dense_cpu = false;        // a dense layer's MLP runs on the CPU
  std::unordered_map<int, DenseOffloadObject> cpu_dense;  // those layers' objects
  std::unordered_map<int, double> split_ms;  // per step: what its experts split with the CPU add to the GPU's work

  bool resident(int id) const { return walk.keep[size_t(id)] == Keep::resident; }
  bool host_read(int id) const { return walk.keep[size_t(id)] == Keep::host_read; }
  bool pinned(int id) const { return walk.host_tier[size_t(id)] == int8_t(FLYX_RES_HOST_PINNED); }
  bool pageable(int id) const { return walk.host_tier[size_t(id)] == int8_t(FLYX_RES_HOST_PAGEABLE); }
  bool on_cpu(int id) const { return location(id) == interfaces::ObjectLocation::host_compute; }
  interfaces::ObjectLocation location(int id) const;
  // Moves an object; `pageable`: its host copy's tier (unset: as it is).
  void place(int id, interfaces::ObjectLocation to, std::optional<bool> pageable = std::nullopt);
  void set_host_tier(int id, bool pageable);
};

// The stages, in their order.  A stage that finds no layout sets DecodeDraft::error.
DecodeDraft base_layout(const DecodeTask& t);
WalkResult demote_kv_to_fit(const DecodeTask& t, DecodeDraft* d);  // the walk of what it leaves
void place_weights(const DecodeTask& t, const WalkResult& before, PlacementIndexCache& index, DecodeDraft* d);
void place_host_copies(const DecodeTask& t, DecodeDraft* d);
void place_dense_paths(const DecodeTask& t, DecodeDraft* d);
void confirm_expert_caches(const DecodeTask& t, DecodeDraft* d);
void place_cold_experts(const DecodeTask& t, DecodeDraft* d);
WalkResult keep_host_mirrors(const DecodeTask& t, DecodeDraft* d);  // the finished layout's walk
struct LayoutRoundPrice {
  double total_ms = 0.0;
  double cached_miss_ms = 0.0;
};
LayoutRoundPrice price_layout_round(const DecodeTask& t, const DecodeDraft& d, const WalkResult& walked);

// Object `o` as dense_offload.h prices its paths.
DenseOffloadObject dense_offload_object(const DecodeTask& t, const DecodeDraft& d,
                                        const interfaces::ResourceObject& o);
// Whether `o` is a dense weight the layout leaves off the device for place_dense_paths to place.
bool is_dense_overflow(const DecodeTask& t, const DecodeDraft& d, const interfaces::ResourceObject& o);
// Takes every dense layer off the device for the ring (RuntimeStateSnapshot::decode_stream_all).
void stream_every_dense_layer(const DecodeTask& t, DecodeDraft* d);
bool streams_every_dense_layer(const DecodeTask& t);

struct DecodeCandidate {
  UnifiedPlan plan;
  DecodeVariant variant;
  bool kv_demoted = false;
  bool draft_demoted = false;
  double indexed_kv_worth_ms = 0.0;
  double cached_miss_ms = 0.0;
  bool any_streamed = false;
  bool any_dense_cpu = false;
};
DecodeCandidate solve_decode_candidate(const DecodeTask& t, PlacementIndexCache& index);

// The search over variants for one request.
class DecodeLayoutSolver {
 public:
  using ManifestFn = std::function<std::shared_ptr<const interfaces::ResourceManifest>(
      const interfaces::ManifestRequest&, bool kv_indexed)>;
  struct Answer {
    DecodeCandidate winner;
    // The exact layout won, and would with every weight on the device whatever the experts' heat and wherever in its
    // context bucket the round is: nothing else was in reach, or what was holds every weight too and loses on what a
    // round reads at every position.
    bool settles = false;
  };

  DecodeLayoutSolver(const DecodeProblem& problem, ManifestFn manifest, PlacementIndexCache& index)
      : p_(problem), manifest_(std::move(manifest)), index_(index) {}
  Answer solve();

  // Whether the request may read its K/V through the low-bit copy, or must.
  static bool may_index(const DecodeProblem& p);
  static bool must_index(const DecodeProblem& p);

 private:
  const DecodeFacts& facts(bool kv_indexed);
  DecodeCandidate solve_in(const PrefillBudgets& budgets, const DecodeVariant& v);
  DecodeCandidate solve_beside_stage(uint64_t lent, const DecodeVariant& v);
  DecodeCandidate solve_with_graph_room(const DecodeVariant& v);
  DecodeCandidate solve_mode(bool kv_indexed, bool native_kv_host);
  bool host_fits(const UnifiedPlan& plan) const;
  bool prefers(const DecodeCandidate& base, const DecodeCandidate& alt, bool was_alt, uint64_t live_kv_bytes) const;

  const DecodeProblem& p_;
  ManifestFn manifest_;
  PlacementIndexCache& index_;
  std::array<std::unique_ptr<const DecodeFacts>, 2> facts_;  // exact K/V, indexed
};

}  // namespace flyx::plan
