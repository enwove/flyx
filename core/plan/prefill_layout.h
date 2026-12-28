// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A prompt's plan: the shape its rows run in and where each object lives meanwhile, from the layout that is bound to
// the decode layout the rounds after it run on (`home`).  It is the cheapest of the ways there are, all quoted alike
// over the passes the work really runs (prefill_pricer.h):
//
//   a plan file's shape and rules                        plan_by_hand          prefill_by_hand.cpp
//   the decode layout as it is, trimmed where it must    StayHome              prefill_stay_home.cpp
//   the prompt's own layout, in the shapes worth it      rank_prefill_shapes   prefill_shapes.cpp
//                                                        PrefillSearch         prefill_search.cpp
//
// and beside its quote each pays for the decode pool's slots its arena moves (HomePool, prefill_home_pool.cpp).
// solve_prefill (prefill_layout.cpp) compares them.  Nothing here keeps anything across calls: UnifiedPlanner holds the
// caches.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/move_in_source.h"
#include "core/plan/pool_layout.h"
#include "core/plan/prefill_pricer.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "core/plan/unified_planner.h"

namespace flyx::plan {

// One prompt and what every stage asks of the planner about it.
struct PrefillTask {
  const PlanRequest& req;
  int rows;  // the work's
  int64_t post_ctx;
  const UnifiedPlan& home;
  // Set: `home` is the bound layout, taken as it is, of this session; the prompt runs on it or has no plan here.
  std::optional<uint64_t> borrowed_from;
  const MoveInSource& moves;
  const PrefillPricer& pricer;
  // A shape's budgets; nullopt: the shape is unavailable, never planned against another's.
  std::function<std::optional<PrefillBudgets>(const HandPlanShape&)> budgets_of;
  BudgetForShapeQueryFn budget_callback;  // the same for the residency solver; empty where the request has none
  // The manifest of a request, kept across calls in one of the planner's slots.
  std::function<std::shared_ptr<const interfaces::ResourceManifest>(const interfaces::ManifestRequest&, size_t slot)>
      manifest_for;

  bool automatic() const { return req.candidate_shapes.empty(); }
  interfaces::ManifestRequest manifest_request(int width, interfaces::ManifestOrder order, int sub_rows,
                                               int pass_rows) const;
  PrefillBudgets budgets_or_state(const HandPlanShape& shape) const;  // the shape's, else the state's
  bool session_resident(const interfaces::ResourceObject& o) const;
};

// The widths a shape runs `rows` rows in.
struct ShapeWidths {
  ShapeWidths(const HandPlanShape& shape, int rows);
  int pass;    // a pass's rows
  int sub;     // a layer-major pass's sub-passes' (0: pass-major)
  int kernel;  // the rows a kernel sees at once
  bool layer_major() const { return sub > 0; }
};

struct PrefillAnswer {
  UnifiedPlan plan;
  PrefillQuote quote;
  uint64_t private_ram_bytes = 0;
};

PrefillAnswer solve_prefill(const PrefillTask& t);
UnifiedPlan plan_by_hand(const PrefillTask& t);

// The device's limit where a prompt shares it with a decode layout.
uint64_t min_device_budget(uint64_t prefill_device_bytes, const std::optional<PrefillBudgets>& decode_budgets);
uint64_t effective_pool_granule(const RuntimeStateSnapshot& st);
// Whether a plan packs object `o` in the pool above its arena: a resident weight of the kinds that move with the phase.
bool in_packed_pool(const WalkPlan& wp, const interfaces::ResourceObject& o, uint32_t kind_mask);
// The highest a plan's pool may end: its arena and packed weights, and what the budget leaves past the walk's need,
// each in whole granules.  0: no limit.
uint64_t packed_pool_ceiling(const interfaces::ResourceManifest& m, const WalkPlan& wp, const WalkResult& wr,
                             uint64_t dev_budget, uint32_t kind_mask, uint64_t granule);

// The decode pool (pool_layout.h) a prompt's arena takes from offset 0: the drafter and the head lowest, then the
// layers from the highest down.  The slots the arena reaches move, and where they find no room that leaves the others
// in place the pool is repacked: the prompt and the decode after it copy every resident weight again.
//
// It is the bound pool where the snapshot carries it, its slots on the home manifest by key: the publish places the
// arena against those, which earlier publishes and the expert cache's swaps moved away from a fresh layout of the home
// plan's residents.
class HomePool {
 public:
  explicit HomePool(const PrefillTask& t);

  const interfaces::ResourceManifest* manifest() const { return manifest_; }
  bool holds_any() const { return manifest_ && slots_.valid && !slots_.slots.empty(); }
  const PoolLayout& slots() const { return slots_; }  // of the home manifest's weights
  const PoolLayout& taken() const { return taken_; }  // every one (object -1: a weight that manifest lacks)
  uint64_t end_bytes() const { return end_bytes_; }   // no slot ends past it
  uint8_t source_of(int object) const;                // its kMoveIn* code in the bound layout

  // The copies within the pool a publish of this plan costs, on the way in and back.
  double repack_ms(const interfaces::ResourceManifest& m, const WalkPlan& wp, const WalkResult& wr,
                   const PrefillBudgets& budgets);
  // Takes residents off the device where that spares more of the repack than it costs the passes: *solved is then the
  // repaired plan, quoted.  `m`, `request`: its shape's.
  void spare_repack(const std::shared_ptr<const interfaces::ResourceManifest>& m,
                    const interfaces::ManifestRequest& request, ResidencySolverResult* solved);

 private:
  // The weights of the home manifest a plan keeps on the device.
  struct Residents {
    PoolLayoutRequest pool;
    std::vector<uint8_t> kept;            // by home object: it has a slot
    uint64_t bytes = 0, added_bytes = 0;  // slots' bytes: of all, and of those that have no slot yet
  };
  // A plan with fewer residents, and what its repack still costs.
  struct Sparing {
    WalkPlan walk_plan;
    WalkResult walk_result;
    double repack_ms = 0.0;
  };
  const interfaces::ResourceObject* weight_in(const PoolSlotLayout& s) const;  // nullptr: none of the home manifest
  Residents residents_of(const interfaces::ResourceManifest& m, const WalkPlan& wp);
  // Where the prompt's slots may end for each displaced one to find room past the freed ones.
  uint64_t roomy_end(const Residents& r, uint64_t arena_bytes, uint64_t granule, uint64_t ceiling) const;
  std::vector<size_t> eviction_order(const interfaces::ResourceManifest& m, const WalkPlan& wp, uint64_t ceiling) const;
  // The best of a few prefixes of `order` streamed instead of resident, by the repack alone; nullopt: none spares any.
  std::optional<Sparing> cheapest_eviction(const interfaces::ResourceManifest& m, const WalkPlan& from,
                                           const std::vector<size_t>& order, const WalkOptions& options,
                                           const PrefillBudgets& budgets, double repack_now_ms);

  const PrefillTask& t_;
  const interfaces::ResourceManifest* manifest_;
  PoolLayout slots_, taken_;
  uint64_t end_bytes_ = 0;
  std::vector<uint64_t> offset_;                 // by home object; UINT64_MAX: no slot
  std::vector<uint8_t> sources_;                 // by home object
  std::unordered_map<uint64_t, size_t> by_key_;  // the home manifest's weights (built on first use)
};

// Where a prompt pass of `pass_rows` rows on the decode layout keeps a weight that layout keeps at `home`: on the
// device where the session or the decode keeps it there; read in place where the decode reads it so, unless its host
// copy is pageable (no kernel reads pageable memory in place) or the pass is wider than a round and the weight is a
// dense layer, or a cold expert group in the variant that streams those (`stream_cold_experts`): the GEMM kernels would
// read a dense layer once per tile of rows, far below the link's copy rate, and the streamed variant overlaps the
// experts' copies with the compute where the price says so; streamed through the arena otherwise.
Keep stay_home_weight_keep(Keep home, interfaces::ObjectKind kind, bool session_resident, bool pageable, int pass_rows,
                           bool stream_cold_experts);

// The prompt on the decode layout itself.  Its workspace can displace cold weights, but the host backing and the stage
// ring that takes must still fit in every actual pass.
class StayHome {
 public:
  StayHome(const PrefillTask& t, const HomePool& pool) : t_(t), pool_(pool) {}
  // Plans it in passes of `pass_rows` rows, giving up weights where it must and `may_trim`; whether it has a plan (its
  // answer is then this width's).
  bool try_width(int pass_rows, bool may_trim);
  bool ok() const { return answer.plan.ok; }

  PrefillAnswer answer;

 private:
  const PrefillTask& t_;
  const HomePool& pool_;
};

// What a prompt's manifests cost by their width: two of them, one row's and a wide one's, give the workspace and the
// activations as lines, and what every shape shares.
struct ShapeGeometry {
  double workspace_base = 0.0, workspace_per_row = 0.0;
  double rows_base = 0.0, rows_per_row = 0.0;  // the activations
  uint64_t weight_bytes = 0;
  uint64_t pageable_bytes = 0, pinned_bytes = 0;  // of them, where the host tiers are fixed
  uint64_t step_pair_bytes = 0;                   // the weights of two steps in a row, at most
  uint64_t step_pageable_bytes = 0;               // the pageable weights of one step, at most
  uint64_t step_kv_bytes = 0;                     // the K/V of one step, at most
  uint64_t kv_bytes = 0, kv_off_device_bytes = 0;
  double visits = 1.0;  // reads of the weights a pass, in wholes of them
  double gemm_flops_per_row = 0.0, attn_flops_per_row = 0.0;
  double read_weight_bytes = 0.0, read_kv_bytes = 0.0, read_act_bytes_per_row = 0.0;  // from device memory, a pass
  double launch_ms = 0.0;
  int wide_rows = 1;  // the wide manifest's
};
ShapeGeometry read_shape_geometry(const PrefillTask& t, const interfaces::ResourceManifest& one_row,
                                  const interfaces::ResourceManifest& wide, int wide_rows);
// The shapes that have a budget, the likeliest cheapest first: only a refusal of the real allocator needs another.
std::vector<HandPlanShape> rank_prefill_shapes(const PrefillTask& t, const ShapeGeometry& g,
                                               const std::vector<HandPlanShape>& shapes);

// What one shape is solved from, read once.
struct ShapeInputs {
  std::shared_ptr<const interfaces::ResourceManifest> manifest;
  interfaces::ManifestRequest request;
  std::shared_ptr<const PrefillPricing> pricing;
  std::optional<PrefillStepSpeeds> speeds;
};

// The prompt's own layout: the residency solver over the ranked shapes, within the request's walk budget.
class PrefillSearch {
 public:
  explicit PrefillSearch(const PrefillTask& t) : t_(t) {}

  ShapeInputs& inputs(int rows, interfaces::ManifestOrder order, int sub_rows, int pass_rows);
  ShapeInputs& inputs(const HandPlanShape& shape);
  // Solves `shapes` in their order.  An automatic search stops at the first that has a plan, then checks what the
  // ranking cannot see: a narrower width where the winner spills, a pass-major one against a layer-major winner, and
  // deeper pulls where its transfers show.  The answer's quote is feasible where it is ok.
  ResidencySolverResult solve(const std::vector<HandPlanShape>& shapes, int min_rows, int max_rows);
  void stamp_stats(UnifiedPlan* plan, bool exact) const;
  bool truncated() const { return truncated_; }

 private:
  ResidencySolverInput solver_input(int min_rows, int max_rows);
  ResidencySolverResult run(ResidencySolverInput& in, size_t max_walks);
  size_t walks_left() const;
  bool out_of_walks() const;
  void solve_in_order(ResidencySolverInput& in, const std::vector<HandPlanShape>& shapes);
  template <class Fits>
  void weigh_first_after(ResidencySolverInput& in, const std::vector<HandPlanShape>& shapes, const Fits& fits);
  void weigh_deeper_pulls(ResidencySolverInput& in);
  bool may_weigh() const;  // the automatic winner is quoted and the search may go on

  struct ShapeKey {
    int rows, order, sub_rows, pass_rows;
    auto operator<=>(const ShapeKey&) const = default;
  };
  struct DepthProbe {
    int pull = 0, stage = 0;  // 0: none ran
    size_t walks = 0;
    bool truncated = false, won = false;
  };

  const PrefillTask& t_;
  std::map<ShapeKey, ShapeInputs> inputs_;
  ResidencySolverResult best_;
  size_t won_ = SIZE_MAX;  // the automatic winner's place in the shapes
  size_t walks_ = 0;       // spent by the solver
  bool truncated_ = false;
  DepthProbe probe_;
};

}  // namespace flyx::plan
