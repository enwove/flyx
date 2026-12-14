// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unified 2D offload planner (height = layers, width = expert groups, plus batch shape & KV/state placement).
//
// Design invariants:
//   - One planner for every step (prefill, continuation prefill, chunked prefill, decode, speculative verify).
//   - No output-length horizon heuristics: every step prices transition from current layout -> P -> decode_layout(post_ctx),
//     where decode_layout(post_ctx) is the canonical steady-state 2D decode layout for the context after this step.
//   - Steady decode steps where current layout == decode layout hit the fast-path cache in microseconds (0 moves, 0 walk).
//   - Pure C++ in core/plan: knows no model family, no backend internals, and no wall clock.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/interfaces/kv_indexer.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/expert_heat.h"
#include "core/plan/hand_plan.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/kv_geometry_key.h"
#include "core/plan/pageable_stage.h"
#include "core/plan/prefill_passes.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"

namespace flyx::plan {

// One layer's 2D residency summary: dense_on_device (height axis) x resident_experts (width axis),
// including exact logical expert IDs when per-expert residency/hotness ranking is active.
struct LayerResidency2D {
  int physical_layer = -1;
  bool dense_on_device = true;
  int resident_experts = 0;
  int total_experts = 0;
  bool cold_on_cpu = false;  // true when cold experts use ObjectLocation::host_compute instead of host_read
  std::vector<int> resident_expert_ids;  // logical expert IDs resident on GPU (ordered hot -> cold)
  std::vector<int> host_expert_ids;      // logical expert IDs on host (ordered hot -> cold)
};

// Describes one step's work submitted to the unified execution loop.
struct WorkBatch {
  int rows = 1;                    // tokens processed in this step (e.g. 32768, 128000, 1, or 1+draft_k)
  int64_t pos_begin = 0;           // session KV position before this step (e.g. 65536 for 64K continuation)
  int64_t max_ctx = 0;             // session KV capacity
  uint64_t session_id = 0;         // active session id for ObjectScope::session binding
  int round_width = 0;             // drafts verified in this round (0 for plain 1-token decode or wide pass)
  // Rows of the widest round any lowered round plan may run (Plans::widest_round_rows; 0: none known, the plan's own
  // round): the rounds a decode plan's pageable expert stage is priced for (core/plan/pageable_stage.h).
  int widest_round_rows = 0;
  bool is_decode_round = false;    // true for steady narrow decode/speculative rounds; false for wide prompt passes
  bool kv_fp8 = true;
  bool kv_draft = false;           // model/session supports a sparse KV indexer (e.g. 2-bit draft KV)
  std::optional<interfaces::KvIndexerSpec> kv_indexer;  // indexer-agnostic parameters (nullopt -> generic defaults)
  std::optional<bool> force_kv_indexed;  // nullopt = auto planner choice; false = force exact; true = force indexed
  bool speculation = false;
  bool allow_host_compute = false; // true when backend supports CPU cold experts on paged host slabs
  bool force_host_compute = false; // true when caller explicitly requested CPU cold experts (e.g. expert_hybrid=1)
  int expert_group_size = 8;       // configurable leaf unit G (e.g. 8 or 16 experts/group)
  // A prompt's remaining rows [pos_begin, pos_begin + rows): where its passes end (prefill_passes.h).  Set: the loop
  // binds the solve's real first pass (PreparedStep::passes), never a wider one.  Owned values only.
  std::optional<PrefillPassInputs> prefill_passes;

  int64_t post_ctx() const { return std::max<int64_t>(pos_begin + std::max(rows, 0), 1); }

  // Two rounds may be in flight. Include the widest lowered verification plan even on a plain step.
  int64_t decode_guard_rows() const {
    constexpr int64_t min_guard = 64;
    return std::max(min_guard, 2 * std::max<int64_t>(1LL + round_width, widest_round_rows));
  }

  int64_t decode_demand_end(int64_t end) const {
    const int64_t guard = decode_guard_rows();
    return std::clamp<int64_t>(end, 1, INT64_MAX - guard) + guard;
  }

  // The cache key, allocator and generation must cross the same boundary, measured after this step.
  int64_t decode_bucket_end(int64_t end, int64_t capacity) const {
    constexpr int64_t bucket_rows = 4096;
    const int64_t demand = decode_demand_end(end);
    const int64_t start = ((demand - 1) / bucket_rows) * bucket_rows;
    return capacity - start < bucket_rows ? capacity : start + bucket_rows;
  }

  // First live position whose next step would leave the current bucket. Cache this outside the token loop.
  int64_t decode_replan_at() const {
    const int64_t capacity = std::max(max_ctx, post_ctx());
    const int64_t limit = decode_bucket_end(post_ctx(), capacity);
    return limit == capacity ? capacity : limit - decode_guard_rows() - std::max(rows, 0) + 1;
  }
};

// The shared weights one successful set_resource_plan bound resident on the device (never a seed or a plan's intent).
// A key's state is known only when its ObjectKind bit (1u << kind) is in known_classes_mask: then it is resident iff
// it is in `resident`. known_classes_mask covers only shared weight classes the backend reported active and the bound
// manifest declared; any other class is unknown (neither resident nor absent).
struct ActiveWeightLayout {
  struct Entry {
    uint64_t bytes = 0;        // the bound flat plan's bytes for the object
    bool single_copy = false;  // release_source_on_move: the policy only; says nothing about other host copies
  };
  uint32_t known_classes_mask = 0;
  std::unordered_map<uint64_t, Entry> resident;
};

// Read-only snapshot of live runtime residency and real memory budgets fed into UnifiedPlanner.
struct RuntimeStateSnapshot {
  PrefillBudgets budgets;
  uint64_t active_layout_hash = 0;
  int active_phase = -1;  // 0 = streamed/prefill, 1 = steady/decode, -1 = none
  bool active_kv_indexed = false;  // current active decode KV indexing mode (used for switch hysteresis)
  std::vector<LayerResidency2D> current_layers;
  uint32_t active_classes_mask = ~0u;
  std::optional<VmmCostModel> vmm_cost;
  int max_prefill_rows = 16384;
  int min_shape_rows = 512;
  bool allow_layer_by_layer = true;
  bool include_lent_in_arena = true;
  uint64_t held_granule_bytes = 2ull << 20;
  bool host_tiers_fixed = false;
  // A zero weight pin limit still leaves room for transfer rings, KV and session state.
  bool pageable_weights_only = false;
  bool weight_tiers_fixed() const { return host_tiers_fixed || pageable_weights_only; }
  bool pageable_weight(uint64_t key) const {
    return pageable_weights_only || (host_tiers_fixed && fixed_host_pageable_keys.count(key) != 0);
  }
  // The load delivered resident groups without host copies. Returning to decode must preserve that policy.
  bool single_copy_experts = false;
  // True during initial cold load when weights reside on Tier::Disk before first materialization (zero move-in bias).
  bool weights_on_disk = false;
  std::unordered_set<uint64_t> fixed_host_pageable_keys;
  // Session-permanent resident weight keys (no host copy): must remain Keep::resident across every phase.
  std::unordered_set<uint64_t> session_resident_keys;
  // Resident weight keys of the previous steady decode layout (already valid in shared-pool high_zone or
  // tail_preload), used for physics-derived swap hysteresis when prompt expert heat refreshes decode residency.
  std::unordered_set<uint64_t> prev_decode_resident_keys;
  // Optional steady-state decode budgets for decode layout so wide prefill solves decode layout against the exact decode budget.
  std::optional<PrefillBudgets> decode_budgets;
  // Shared weights the backend actually holds on the device right now (ActiveWeightLayout), where move-in pricing
  // reads each object's source (ResidencySolverInput::move_in_source). nullptr = unknown. Immutable and shared, so
  // snapshots copy it for free.
  std::shared_ptr<const ActiveWeightLayout> active_weights;
  // The allocator's host-tier facts (HostTierFacts) at the snapshot, owned values, so pricing reads the very sets the
  // bind projects with and no later publish moves them under it: weights another phase reads in place (pinned host
  // copies) and weights another phase moved off the device.  Filled for a prompt's request only (empty on a decode
  // round: never copied per token).
  std::unordered_set<uint64_t> session_pinned_keys;
  std::unordered_set<uint64_t> other_phase_off_gpu_keys;
};

// Complete output of UnifiedPlanner::plan(): residency, 2D shape, per-object locations, and cost breakdown.
struct UnifiedPlan {
  bool ok = false;
  std::string error;
  bool is_decode_layout = false;
  bool cache_hit = false;
  bool kv_indexed = false;  // true when steady decode uses KV indexer (e.g. 2-bit Strata) + sparse global KV refine
  uint64_t layout_hash = 0;
  int phase = 0;  // 0 = streamed/wide pass, 1 = steady/decode
  HandPlanShape shape;
  std::vector<LayerResidency2D> layers;  // per physical/logical layer 2D summary
  WalkPlan walk_plan;
  WalkResult walk_result;
  // Optional shared manifest and request metadata produced during planning so PlanAllocator can reuse them without
  // rebuilding an identical 3,000-object manifest or re-walking an unchanged WalkPlan.
  std::shared_ptr<const interfaces::ResourceManifest> manifest;
  interfaces::ManifestRequest manifest_req;
  uint32_t walk_arena_mask = 0;
  bool walk_include_lent = false;
  uint64_t walk_granule_bytes = 0;
  // A decode plan's rounds its pageable expert stage covers (walk_result.pageable_stage_bytes): what PlanAllocator
  // prices a walk plan of its own for this plan with (decode_pageable_stage_bytes); none for a prefill plan.
  PageableStageRounds pageable_stage_rounds;
  std::vector<interfaces::ObjectLocation> object_locations;
  std::unordered_set<uint64_t> resident_keys;
  std::unordered_set<uint64_t> host_read_keys;
  // Only direct reads require a pinned copy in other phases. A spill cancels an earlier pin.
  void update_pinned_reads(std::unordered_set<uint64_t>& pinned) const;
  std::unordered_set<uint64_t> host_compute_keys;
  std::unordered_set<uint64_t> off_gpu_keys;
  uint64_t held_peak_bytes = 0;
  HandPlan hand_plan;
  // Move from the bound layout (RuntimeStateSnapshot::active_weights) into this plan, priced before the plan won any
  // comparison and the same in every entry (solver, stay, hand plan, first decode round); move_in_ms = move_in.ms.
  // move_in.estimated: part of it rests on an unknown source or a single-copy exit (see MoveInCost).
  MoveInCost move_in;
  double move_in_ms = 0.0;
  double exec_ms = 0.0;
  double move_to_decode_ms = 0.0;
  double total_cost_ms = 0.0;
  // Explicit origin, set once at construction and carried by every copy (caches, pass projections): true only for a
  // plan built from PlanRequest::hand_plan_override (all-default rules included), false for every automatic plan
  // (steady decode layout, stay-at-home, a solver winner).  Never inferred from `hand_plan`'s content: an automatic winner
  // may carry an exported hand_plan (rules, default_keep) that is a serialization of its walk, not a manual plan.
  bool manual_origin = false;
  // Automatic wide-solver search statistics for this plan's request (PrefillSearchPolicy below). Scope: only
  // solve_prefill_residency walks of the automatic wide candidates in plan() -- never the analytical shape ranker,
  // stay-at-home walks/quotes, the steady decode layout solve, or a hand plan (all three keep their defaults on the steady,
  // manual and short-prompt early exits, which never consult the policy). prefill_solver_walks_evaluated counts
  // every solver walk spent by this call (the main search and, when it runs, the depth probe below). A wide cache
  // hit spent none, so it reports 0 here and 0 probe walks (cache_hit distinguishes it); every other statistic
  // below is retained from the stored plan on a hit and still describes the search that produced that result.
  // prefill_solver_budget_exhausted reports only the main search's shared walk budget (PrefillSearchPolicy::
  // max_walks, over every main batch): the probe's own internal cap is reported separately as
  // prefill_depth_probe_truncated and never sets this flag. prefill_solver_exact aggregates both searches and is
  // stricter: exact is true only when every shape this planner offered completed in an exact, untruncated solver
  // batch and, when a probe ran, the probe was exact and untruncated too (a truncated probe, won or not, is
  // never exact), so a trimmed top-shape pick never claims exactness over the full shape domain and a
  // truncated search (or a stay-at-home winner) is never exact.
  size_t prefill_solver_walks_evaluated = 0;
  bool prefill_solver_budget_exhausted = false;
  bool prefill_solver_exact = false;
  // The production-default ring-depth probe (PrefillSearchPolicy below): the (pull, stage) it re-solved the first
  // search's winning shape at (pull 0: no probe ran), its walks (also inside prefill_solver_walks_evaluated; 0 on a
  // cache hit), whether its own cap of the first search's walks cut it, and whether its winner replaced the first.
  // A truncated probe may still replace it when it produced a complete feasible quote strictly better by
  // better_keys; a partial (infeasible) quote from a truncated, refused or failed probe never does.
  int prefill_depth_probe_pull = 0;
  int prefill_depth_probe_stage = 0;
  size_t prefill_depth_probe_walks = 0;
  bool prefill_depth_probe_truncated = false;
  bool prefill_depth_probe_won = false;
};

// Callbacks connecting UnifiedPlanner to a model's manifest & per-step work without leaking models/ into core/plan/.
using BuildManifestForRequestFn = std::function<interfaces::ResourceManifest(const interfaces::ManifestRequest&)>;
using EstimateWorkForStepFn =
    std::function<StepWorkEstimate(const interfaces::ResourceManifest&, int step_idx, int rows, int64_t ctx_pos)>;
using BudgetForShapeQueryFn = std::function<std::optional<PrefillBudgets>(const HandPlanShape&)>;

// How many steady decode rounds each one-time move a decode layout solve weighs must pay itself back over (unit: decode
// rounds of decode layout's width).  Each prices one choice against a per-round saving:
//   expert_swap_rounds: replace an expert group the previous decode layout holds by a hotter host one (its reload
//     against the cold reads saved each round);
//   kv_pin_rounds: pin an indexed K/V plane rather than stage it (VMM map/unmap/access of its granules against the
//     staging saved each round);
//   kv_switch_rounds: flip Exact <-> Indexed in steady decode (moving the live K/V against the round time saved).
// The defaults are the planner's long-standing values.  Any value < 1 is refused (UnifiedPlan::error), never clamped.
// decode layout and wide plans are cached per policy: one priced under a policy is never served under another.
struct DecodeLayoutAmortization {
  int expert_swap_rounds = 64;
  int kv_pin_rounds = 256;
  int kv_switch_rounds = 64;
  bool valid() const { return expert_swap_rounds >= 1 && kv_pin_rounds >= 1 && kv_switch_rounds >= 1; }
  bool operator==(const DecodeLayoutAmortization&) const = default;
};

// The automatic wide (prefill) solver's search domain and walk budgets for one plan() call: value semantics, carried
// at PlanRequest's tail. Empty candidate lists keep the production search ({1} pull x {2} stage); a non-empty list
// is handed to solve_prefill_residency as given (its normalization/refusals apply: illegal explicit depths are
// dropped or refuse the shape, never substituted), so the configured depths are searched jointly with residency
// and shape by the solver -- no winner-only depth refinement and no depth pruning in the planner. max_seed_walks
// is the solver's per-seed knapsack cap (production 14; 0 reads as the solver default). max_walks is one budget
// shared by every solver batch of the call (first batch, ranked retry, min_shape_rows rounds): 0 = unlimited.
// The steady decode layout solve, hand plans and the short-prompt stay-at-home exit never read this policy.
// Only the default policy (== PrefillSearchPolicy{}) with no PlanRequest::candidate_shapes adds one heuristic probe
// after that search, which runs whole and unchanged first: when its winner's quote exposes transfer time and
// propose_deeper_prefill_depth (residency_solver.h) replays a deeper (pull, stage) faster on that winner's walk, one
// more solver batch searches residency at exactly that depth on the winner's shape only, capped at the walks the first
// search spent (never 0 = unlimited) and counted with them. The pull it searches is bounded by the first winner's
// quote pull_ahead_limit -- the minimum over its source manifest and every actual pass -- never by the source
// manifest alone, so a short tail caps the depth even when the source admits more. Its winner replaces the first
// one only when it holds a complete feasible quote strictly better by better_keys: a truncated probe may
// therefore still win on such a quote, while a partial quote (truncated, refused or failed) never does, and
// without a complete strictly-better quote the first winner stands untouched.
// Not a proof over deeper depths (other shapes and depths stay unsearched); exact also needs the probe exact and
// untruncated. An explicit {1} x {2} policy is the same first search without the probe (the A/B control).
struct PrefillSearchPolicy {
  std::vector<int> candidate_pull_ahead;   // empty = production {1}
  std::vector<int> candidate_stage_ahead;  // empty = production {2}
  size_t max_walks = 0;                    // 0 = unlimited (the solver's meaning, across all batches of the call)
  size_t max_seed_walks = 14;              // production per-seed cap (0 = the solver default, passed through)
  bool operator==(const PrefillSearchPolicy&) const = default;
};

struct PlanRequest {
  const interfaces::BoundModelTree* bound_model = nullptr;
  RuntimeStateSnapshot state;
  const HardwareSpeeds* speeds = nullptr;
  const ExpertHeatTable* expert_heat = nullptr;  // optional per-expert hotness table (prior + online prompt/decode)
  WorkBatch work;
  BuildManifestForRequestFn build_manifest;
  EstimateWorkForStepFn estimate_step_work;
  // Set: every shape's budgets come from it, and nullopt means that shape is unavailable (an automatic candidate is
  // dropped, a hand plan is refused, a cached plan of it is not served), never state.budgets in its place.  Unset:
  // state.budgets serve every shape.
  BudgetForShapeQueryFn budget_for_shape;
  const HandPlan* hand_plan_override = nullptr;  // optional --resource-plan-file override
  std::vector<HandPlanShape> candidate_shapes;   // optional explicit candidate shapes
  std::string model_name;
  DecodeLayoutAmortization amortization;  // decode layout's payback horizons (decode rounds)
  PrefillSearchPolicy prefill_policy;  // automatic wide solver search domain/budgets
  // Optional diagnostics for this call only. Never part of a cached plan.
  std::vector<ShapeCandidateSummary>* evaluated_shapes = nullptr;
};

// Deterministic 64-bit hash of a WalkPlan + shape + active_classes_mask (+ kv_indexed) for fast cache lookup.
uint64_t compute_plan_layout_hash(const interfaces::ResourceManifest& manifest, const WalkPlan& wp,
                                  const HandPlanShape& shape, int phase, uint32_t active_classes_mask,
                                  bool kv_indexed = false);

// Result of competitive Ski-Rental evaluation for mid-decode expert residency rebalancing.
struct RebalanceEval {
  int added_experts = 0;
  int evicted_experts = 0;
  uint64_t added_bytes = 0;
  uint64_t evicted_bytes = 0;
  double swap_cost_ms = 0.0;        // H2D + D2H + VMM + CUDA graph recapture cost
  double saving_per_round_ms = 0.0; // expected cold-expert ms saved per decode round under updated heat
  double cur_hit_rate = 0.0;        // expected routing hit rate of current active layout under updated heat
  double new_hit_rate = 0.0;        // expected routing hit rate of candidate layout under updated heat
  bool worth_swapping = false;      // 2-competitive Ski-Rental decision (pure physics, zero output oracle)
};

// Pure-math 2-competitive Ski-Rental check comparing current active resident experts against a freshly solved
// candidate steady layout under updated per-expert heat.
RebalanceEval evaluate_mid_decode_rebalance(
    const std::vector<LayerResidency2D>& cur_layers, const UnifiedPlan& cand_plan,
    const interfaces::ResourceManifest& manifest, const ExpertHeatTable& heat, const HardwareSpeeds& speeds,
    const std::unordered_set<uint64_t>& pageable_keys, int dec_rows, int64_t active_ctx,
    const EstimateWorkForStepFn& estimate_step_work, double elapsed_rounds, double remaining_rounds_cap,
    double graph_recapture_ms = 5.0);

class UnifiedPlanner {
 public:
  // Solve (or hit cache for) the canonical steady-state 2D decode layout at `post_ctx`.
  // Pure walk-based 2D optimization: keeps height (dense + KV + recurrent + drafter) resident first,
  // then fills remaining VRAM width-wise across expert_group leaves, assigning cold groups to
  // ObjectLocation::host_compute (CPU) or ObjectLocation::host_read (GPU direct PCIe).
  // Set `use_cache = false` for read-only speculative/preview solves so decode_layout_cache_ is never polluted.
  UnifiedPlan solve_decode_layout(const PlanRequest& req, int64_t post_ctx, bool use_cache = true);

  // Main unified entry point:
  //   min [ move(state.current -> P) + exec(P, work) + move(P -> decode_layout(post_ctx)) ]
  // Returns cached decode layout in microseconds on steady decode rounds when state already matches decode layout.
  UnifiedPlan plan(const PlanRequest& req);

  // Drop cached decode layout and solved wide plans (e.g., after model reload or option change).
  void clear_cache();

  uint64_t decode_layout_cache_hits() const { return decode_layout_cache_hits_; }
  uint64_t decode_layout_cache_misses() const { return decode_layout_cache_misses_; }
  uint64_t wide_cache_hits() const { return wide_cache_hits_; }
  uint64_t wide_cache_misses() const { return wide_cache_misses_; }
  // Geometry pointers resolved by content (one per new pointer, never one a round).
  uint64_t kv_geometry_resolutions() const { return kv_geometries_.resolutions(); }

 private:
  struct DecodeLayoutCacheKey {
    int64_t ctx_bucket = 0;
    int64_t max_ctx = 0;
    uint64_t device_budget = 0;
    uint64_t pinned_budget = 0;
    uint64_t ram_budget = 0;
    // The hardware prices the solve reads.  speeds_version (HardwareSpeeds::version) moves at every probe seed and at
    // >= 15% drift of a rate online calibration moves; price_revision is not read, so calibration inside that band
    // never re-solves decode layout.  rates: one log-scale bucket per rate (filled in solve_decode_layout), each its own
    // slot, the calibrated ones read at their value at the last version bump.  Tables (GEMM anchors, DDR contention
    // curve, cold layer caps) are not hashed per round: they change only with a version bump.
    static constexpr size_t kRateCount = 21;
    bool has_speeds = false;
    bool speeds_valid = false;
    bool cpu_backend = false;
    bool cpu_cold_bit_exact = false;
    int cold_worker_threads = 0;
    uint64_t speeds_version = 0;
    std::array<int32_t, kRateCount> rates{};
    uint64_t speeds_vmm_granule = 0;
    uint64_t held_granule = 0;
    DecodeLayoutAmortization amortization;
    uint32_t active_classes_mask = 0;
    uint64_t session_id = 0;
    // The bound session's K/V geometry (canonical, held): decode layout's manifests are sized on it, its layout_hash is not.
    KvGeometryKey kv_geometry;
    // The request geometry's own price (not the canonical geometry's, which may hold an older quote): decode layout's step
    // time bills the hosted caches' fetches by it.
    KvGeometryPrice kv_price;
    bool kv_fp8 = true;
    bool kv_draft = false;
    uint8_t force_kv_indexed_mode = 0;  // 0 = auto, 1 = exact, 2 = indexed
    bool prev_kv_indexed = false;
    bool speculation = false;
    bool allow_host_compute = false;
    bool force_host_compute = false;
    bool host_tiers_fixed = false;
    bool pageable_weights_only = false;
    bool single_copy_experts = false;
    int round_width = 0;
    int widest_round_rows = 0;  // the rounds a pageable expert stage is priced for (WorkBatch::widest_round_rows)
    int expert_group_size = 8;
    uint64_t expert_heat_version = 0;
    uint64_t prev_decode_resident_hash = 0;
    bool operator==(const DecodeLayoutCacheKey&) const = default;
  };
  struct DecodeLayoutCacheKeyHash {
    size_t operator()(const DecodeLayoutCacheKey& k) const noexcept;
  };

  // Where a wide request's passes end (WorkBatch::prefill_passes), compared whole: the cuts it holds (cut_count of
  // them; slots past it are not part of the key), the chunk, base and alignment rules, and seq_limits only when the
  // inputs froze them.  present = false: the work carries no split.
  struct PassSplitKey {
    bool present = false;
    int64_t begin = 0;
    int64_t end = 0;
    int align = 1;
    int explicit_chunk = 0;
    int base_chunk = 0;
    bool prefill_snapshot = false;
    int64_t fresh_cut = 0;
    int64_t fresh_last = -1;
    int cut_count = 0;
    std::array<int64_t, PrefillPassInputs::kMaxCuts> cuts{};
    bool limits_frozen = false;
    int max_rows = 0;
    int max_snap_lag = 0;
    bool operator==(const PassSplitKey&) const = default;
  };

  // A wide plan is reused only for the same work at the same place: its manifests stamp absolute positions
  // (ResourceStep::pos_begin), so the exact start and session are part of the key; steady decode keeps decode_layout_cache_.
  struct WideCacheKey {
    int rows = 0;
    int64_t pos_begin = 0;
    uint64_t session_id = 0;
    KvGeometryKey kv_geometry;  // the bound session's K/V geometry (canonical, held), as DecodeLayoutCacheKey's
    KvGeometryPrice kv_price;   // its price (the request's own), as DecodeLayoutCacheKey's: the passes bill hosted fetches
    int64_t max_ctx = 0;
    uint64_t home_hash = 0;
    uint64_t speeds_version = 0;   // HardwareSpeeds::version: the replanning signal (>= 15% drift)
    uint64_t price_revision = 0;   // HardwareSpeeds::price_revision: any priced rate the solve read changed
    uint32_t active_classes_mask = 0;
    bool kv_fp8 = true;
    bool kv_draft = false;
    bool speculation = false;
    int expert_group_size = 8;
    uint64_t constraints_hash = 0;  // every other request input the solve reads (wide_constraints_hash)
    PassSplitKey passes;
    bool operator==(const WideCacheKey&) const = default;
  };
  struct WideCacheKeyHash {
    size_t operator()(const WideCacheKey& k) const noexcept;
  };
  // One pass shape of a cached plan's split (prefill_pass_shape): the largest peaks its passes' quote found, each
  // budget alone, and that shape's budgets when stored.  A hit checks every one against the shape's live budgets.
  struct WidePassFit {
    HandPlanShape shape;
    PrefillBudgets solved;
    uint64_t device_need_bytes = 0;
    uint64_t pinned_peak_bytes = 0;
    uint64_t private_ram_bytes = 0;
  };
  struct WideCacheEntry {
    UnifiedPlan plan;
    PrefillBudgets solved_budgets;  // the winner's shape's budgets when stored (a hit compares the live ones to them)
    uint64_t private_ram_bytes = 0;
    std::vector<WidePassFit> passes;  // every distinct pass shape of the plan's split
    // The bound layout the plan's winner and move-in were priced from. Held, so its address cannot be reused by a
    // newer layout while the entry lives (no ABA); a hit needs this layout (the same pointer, or equal content).
    std::shared_ptr<const ActiveWeightLayout> source;
  };
  static constexpr size_t kWideCacheCap = 64;  // exact positions make entries per request: bound the memory they hold

  std::unordered_map<DecodeLayoutCacheKey, UnifiedPlan, DecodeLayoutCacheKeyHash> decode_layout_cache_;
  std::unordered_map<WideCacheKey, WideCacheEntry, WideCacheKeyHash> wide_cache_;
  uint64_t decode_layout_cache_hits_ = 0;
  uint64_t decode_layout_cache_misses_ = 0;
  uint64_t wide_cache_hits_ = 0;
  uint64_t wide_cache_misses_ = 0;
  KvGeometryInterner kv_geometries_;  // the cache keys' geometry identities (cleared with the caches)
};

}  // namespace flyx::plan
