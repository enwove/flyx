// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the planner is asked (a step's work, the runtime state, the callbacks that build a manifest and price a step) and
// what it answers: a plan, and what a caller reads off one.
#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/interfaces/kv_indexer.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/decode_placement.h"
#include "core/plan/dense_offload.h"
#include "core/plan/expert_heat.h"
#include "core/plan/hand_plan.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/key_set.h"
#include "core/plan/kv_geometry_key.h"
#include "core/plan/pageable_stage.h"
#include "core/plan/pool_layout.h"
#include "core/plan/prefill_passes.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "flyx/backend_types.h"

namespace flyx::plan {

// One layer's 2D residency summary: dense_on_device (height axis) x resident_experts (width axis),
// including exact logical expert IDs when per-expert residency/hotness ranking is active.
struct LayerResidency2D {
  int physical_layer = -1;
  bool dense_on_device = true;
  int resident_experts = 0;
  int total_experts = 0;
  bool cold_on_cpu = false;  // true when cold experts use ObjectLocation::host_compute instead of host_read
  std::vector<int> resident_expert_ids;  // logical expert IDs resident on GPU (ordered hot -> cold by the solve's heat)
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
  // Rows of the widest prompt pass a sequence's workspace holds on the bound decode layout (flyx_seq_limits'
  // bound_rows; 0: none): a decode plan's pageable expert stage covers such a pass's routed groups too.
  int bound_pass_rows = 0;
  bool is_decode_round = false;    // true for steady narrow decode/speculative rounds; false for wide prompt passes
  kv_storage::KvFormat kv_format = kv_storage::KvFormat::fp8;
  bool kv_draft = false;           // model/session supports a sparse KV indexer (e.g. 2-bit draft KV)
  std::optional<interfaces::KvIndexerSpec> kv_indexer;  // indexer-agnostic parameters (nullopt -> generic defaults)
  std::optional<bool> force_kv_indexed;  // nullopt = auto planner choice; false = force exact; true = force indexed
  bool speculation = false;
  // Of the decode rounds, the share that draft (draft_steps steps of a drafter each: a block drafter's one pass, a
  // sequential drafter's step a draft): what the drafter's weights its draft step alone reads save a round held on the
  // device, and what a round's price reads of a sequential drafter's parts and of the target's head it picks through
  // (ResourceObject::draft_step_bytes).  Its context step runs every round, a plain one too
  // (ResourceObject::read_by_context), but where the backend keeps a round's taps for a later round
  // (context_read_rows > 0, flyx_backend_abilities): a part whose context may wait (ResourceObject::context_may_wait)
  // is read by the rounds that draft, and by the others once in context_read_rows of their rows (1 + round_width a
  // round).
  double draft_share = 1.0;
  int draft_steps = 1;
  int context_read_rows = 0;
  bool allow_host_compute = false; // true when backend supports CPU cold experts on paged host slabs
  bool force_host_compute = false; // true when caller explicitly requested CPU cold experts (e.g. expert_path=hybrid)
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

// The replies a decode layout is prepared for, by the rounds that decode them: a drafter's (they read the drafters'
// draft parts: WorkBatch::draft_share 1), plain decoding's of one row, and those that verify drafts looked up in the
// text (both at draft_share 0).  A load without a drafter has no drafted ones, one that looks nothing up no lookups.
enum class ReplyClass : uint8_t { drafted, plain, lookup };
inline constexpr size_t kReplyClasses = 3;
// The class a work batch is stamped for.
inline ReplyClass reply_class(const WorkBatch& w) {
  if (w.speculation && w.draft_share > 0.0) return ReplyClass::drafted;
  return w.round_width > 0 ? ReplyClass::lookup : ReplyClass::plain;
}

// The shared weights one successful set_resource_plan bound resident on the device (never a seed or a plan's intent).
// A key's state is known only when its ObjectKind bit (1u << kind) is in known_classes_mask: then it is resident iff
// it is in `resident`. known_classes_mask covers only shared weight classes the backend reported active and the bound
// manifest declared; any other class is unknown (neither resident nor absent).
struct ActiveWeightLayout {
  struct Entry {
    uint64_t bytes = 0;        // the bound flat plan's bytes for the object
    // No host copy is left once resident, so moving it off the device copies it back. The backend's post-publish host
    // tier when it reports one (2 = none); otherwise the plan's release_source_on_move policy.
    bool single_copy = false;
    bool operator==(const Entry&) const = default;
  };
  uint32_t known_classes_mask = 0;
  KeyMap<Entry> resident;
  bool operator==(const ActiveWeightLayout&) const = default;
};

// Whether two bound layouts state the same facts; unknown (nullptr) equals only unknown.
inline bool same_weight_layout(const std::shared_ptr<const ActiveWeightLayout>& a,
                               const std::shared_ptr<const ActiveWeightLayout>& b) {
  return a == b || (a && b && *a == *b);
}

// Read-only snapshot of live runtime residency and real memory budgets fed into UnifiedPlanner.
struct RuntimeStateSnapshot {
  PrefillBudgets budgets;
  uint64_t active_layout_hash = 0;
  // A prompt's request, phase 1: the layouts of every session the published decode layout serves, which share its
  // weights (active_layout_hash is the session's own of them, 0 where it is not one); empty otherwise.
  std::vector<uint64_t> bound_layout_hashes;
  int active_phase = -1;  // 0 = streamed/prefill, 1 = steady/decode, -1 = none
  bool active_kv_indexed = false;  // current active decode KV indexing mode (used for switch hysteresis)
  std::vector<LayerResidency2D> current_layers;
  uint32_t active_classes_mask = ~0u;
  int max_prefill_rows = 16384;
  int min_shape_rows = 512;
  bool allow_layer_by_layer = true;
  uint64_t held_granule_bytes = kPoolGranuleBytes;
  // The pinned stage ring of the last prompt pass bound (0: none).  Every prompt-pass walk sizes its ring with it
  // (WalkOptions::stage_ring_floor_bytes), and the plan carries it to its bind (UnifiedPlan::stage_ring_floor_bytes).
  uint64_t stage_ring_floor_bytes = 0;
  bool host_tiers_fixed = false;
  // A zero weight pin limit still leaves room for transfer rings, KV and session state.
  bool pageable_weights_only = false;
  // Whether the host copy of a weight is pageable; before the load has fixed the tiers, none is.
  bool pageable_weight(uint64_t key) const {
    return pageable_weights_only || (host_tiers_fixed && fixed_host_pageable_keys.count(key) != 0);
  }
  // The load delivered resident groups without host copies. Returning to decode must preserve that policy.
  bool single_copy_experts = false;
  // The decode layouts may stream the dense layers the device does not hold (Keep::streamed: the backend's decode dense
  // ring copies each ahead of its reads, pageable host copies through its pinned ring).  Off: a decode layout never
  // streams a weight (core/plan/dense_offload.h).
  bool decode_streamed_weights = false;
  // With decode_streamed_weights, every dense layer is streamed in decode, resident or not (FLYX_DECODE_STREAM=all: the
  // tests' way to run the streamed rounds on models the device holds whole).
  bool decode_stream_all = false;
  // Decode rounds may replace a layer's resident experts by the ones they route to (flyx_expert_cache_stats::enabled),
  // where every expert of the layer is an object of its own, pinned in host memory or on the device alone.  A decode
  // layout then gives such layers their experts' room together, keeps the residents it finds, whichever layers' they
  // are, and leaves their cold experts to the GPU.
  // Every other layer is planned as it is without the flag.
  bool expert_cache = false;
  // With expert_cache, the (physical) layers the backend can give it (flyx_backend_api::expert_cache_layers); empty:
  // every layer whose experts qualify (the experts are not packed yet).
  std::vector<int> expert_cache_layers;
  // The most experts of a layer a decode layout keeps on the device (FLYX_DECODE_EXPERTS; -1: what the budget holds).
  int decode_experts = -1;
  // The sessions decoding together that decode layouts are priced for (UnifiedPlanner::weigh_decode_layouts: one from
  // the load, the count measured since once the layout for it pays for its move), whose rounds share a host_read sweep
  // as far as a launch holds their rows (core/plan/dense_offload.h).
  int decode_sessions = 1;
  // The sessions' room for round graphs (flyx_seq_size::graph_device and graph_batch_device, of every session the decode
  // budgets hold: the committed ones, or more where more are leased) and what of each kind graphs may have taken (that
  // kind's room of every session live while a decode layout whose rounds capture graphs of the kind was bound: the
  // driver keeps what a destroyed graph held for later graphs).  A decode layout whose rounds capture no graph of a kind
  // is solved with that kind's room past its device budget, less what graphs of the kind took (lent).
  struct GraphRoom {
    uint64_t own = 0, batch = 0, own_taken = 0, batch_taken = 0;
    uint64_t lent(uint32_t round_graphs) const;
  };
  GraphRoom graph_room;
  // True during initial cold load when weights reside on Tier::Disk before first materialization (zero move-in bias).
  bool weights_on_disk = false;
  KeySet fixed_host_pageable_keys;
  // Slot assignments of the previous steady decode layout, including cache slots awaiting a first fill. Only
  // active_weights says which contents are physically available for move-in pricing.
  KeySet prev_decode_resident_keys;
  // Optional steady-state decode budgets for decode layout so wide prefill solves decode layout against the exact decode budget.
  std::optional<PrefillBudgets> decode_budgets;
  // Shared weights the backend actually holds on the device right now (ActiveWeightLayout), where move-in pricing
  // reads each object's source (ResidencySolverInput::move_in_source). nullptr = unknown. Immutable and shared, so
  // snapshots copy it for free.
  std::shared_ptr<const ActiveWeightLayout> active_weights;
  // The decode pool as bound (BoundPool), where a prompt's publish places its arena and moves the slots it displaces;
  // nullptr: none bound (the planner then lays out the home decode plan's residents afresh).  Shared like active_weights.
  std::shared_ptr<const BoundPool> decode_pool;
  // The allocator's host-tier facts (HostTierFacts) at the snapshot, owned values, so pricing reads the very sets the
  // bind projects with and no later publish moves them under it: weights another phase reads in place (pinned host
  // copies) and weights another phase moved off the device.  Filled for a prompt's request only (empty on a decode
  // round: never copied per token).
  KeySet session_pinned_keys;
  KeySet other_phase_off_gpu_keys;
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
  uint64_t walk_granule_bytes = 0;
  uint64_t walk_carried_prefill_bytes = 0;
  // A prompt pass's RuntimeStateSnapshot::stage_ring_floor_bytes, which its walks were sized with: its bind walks with
  // the same (0 for a decode plan).
  uint64_t stage_ring_floor_bytes = 0;
  // A decode plan's rounds its pageable expert stage covers (walk_result.pageable_stage_bytes): what PlanAllocator
  // prices a walk plan of its own for this plan with (decode_pageable_stage_bytes); none for a prefill plan.
  PageableStageRounds pageable_stage_rounds;
  std::vector<interfaces::ObjectLocation> object_locations;
  KeySet resident_keys;
  KeySet host_read_keys;
  // Only direct reads require a pinned copy in other phases. A spill cancels an earlier pin.
  void update_pinned_reads(KeySet& pinned) const;
  KeySet host_compute_keys;
  KeySet off_gpu_keys;
  // The walk's device peak; a decode plan's with its dense ring in place of the walk's arena share.
  uint64_t held_peak_bytes = 0;
  // A decode plan's dense ring as the planner prices it (dense_offload.h decode_ring_bytes: a slot for the largest lead
  // and one for the largest rest of the streamed dense objects and CPU layers' rests it carries; PlanAllocator places
  // that size in the pool as the plan's stream arena); 0 without one.
  uint64_t decode_ring_bytes = 0;
  // A decode plan's physical layers the solve gave the expert cache, ascending: once the plan is published, the
  // backend's cache goes live on them (PlanAllocator::expert_cache_live_layers) and their rounds bring the experts they
  // miss to the device.  None for a prefill plan.
  std::vector<int> expert_cache_layers;
  // Resident slots the solver permits to start vacant on return from prefill. A slot's name is stable across
  // manifest projections. Its bytes may still be present, which only the publishing backend can determine.
  KeySet demand_fill_keys;
  // Of the sessions' room for round graphs, what this decode layout's weights take past its device budget, at most what
  // the solve lent it (RuntimeStateSnapshot::GraphRoom::lent): its rounds capture no graph of those kinds
  // (round_graph_bits).
  uint64_t lent_graph_bytes = 0;
  HandPlan hand_plan;
  // Move from the bound layout (RuntimeStateSnapshot::active_weights) into this plan, priced before the plan won any
  // comparison and the same in every entry (solver, stay, hand plan, first decode round); move_in_ms = move_in.ms.
  // move_in.estimated: part of it rests on an unknown source or a single-copy exit (see MoveInCost).
  MoveInCost move_in;
  double move_in_ms = 0.0;
  double exposed_transfer_ms = 0.0;  // prompt copies not hidden by computation, already in exec_ms
  double exec_ms = 0.0;
  double move_to_decode_ms = 0.0;
  double total_cost_ms = 0.0;
  // A decode layout's rounds against those of a layout of the experts the heat it was solved for ranks first, layer by
  // layer (heat_layout_gap): what its own choice costs a round at that heat, which the rent of keeping it for a heat
  // that moved since (KeptDecodeRent) counts from.
  double heat_gap_ms = 0.0;
  // Explicit origin, set once at construction and carried by every copy (caches, pass projections): true only for a
  // plan built from PlanRequest::hand_plan_override (all-default rules included), false for every automatic plan
  // (steady decode layout, stay-at-home, a solver winner).  Never inferred from `hand_plan`'s content: an automatic winner
  // may carry an exported hand_plan (rules, default_keep) that is a serialization of its walk, not a manual plan.
  bool manual_origin = false;
  // Real source and pass walks during this request, including depth verification.
  // Cache hits spend zero. Decode, manual and stay-at-home walks are excluded.
  // Only an untruncated explicit domain can be exact.
  size_t prefill_solver_walks_evaluated = 0;
  bool prefill_solver_budget_exhausted = false;
  bool prefill_solver_exact = false;
  // A zero pull means no depth proposal. Its own cap is separate from the main walk budget.
  int prefill_depth_probe_pull = 0;
  int prefill_depth_probe_stage = 0;
  size_t prefill_depth_probe_walks = 0;
  bool prefill_depth_probe_truncated = false;
  bool prefill_depth_probe_won = false;
};

// The bytes of a plan's weights that are not resident on the device.  The plan carries its manifest.
uint64_t weight_bytes_off_gpu(const UnifiedPlan& plan);

// Whether a solved layout keeps every weight of the model on the device: each weight object (the target's and its
// drafters') Keep::resident, none streamed, read in place from host memory or computed on the CPU (by its walk plan;
// by its layer summary where it carries no manifest).  A plan not solved holds none.
bool holds_every_weight(const UnifiedPlan& plan);

// Whether a solved layout's rounds read nothing over the link and leave nothing to the CPU (bytes_off_gpu: every weight
// but the embedding table and every K/V cache on the device), its K/V read there exactly (no low-bit copy in its
// place).  The plan carries its manifest.
bool holds_weights_and_kv(const UnifiedPlan& plan);
// Whether every layer's weights and the head are on the device: no room would make its rounds read less over the link.
bool holds_every_layer(const UnifiedPlan& plan);
// Decode layout `plan`'s rounds_share_launch and round_graph_bits (core/plan/resource_walk.h), its pass plan's
// flyx_res_pass_plan::round_graphs.  A plan not solved shares none and captures none.
bool rounds_share_launch(const UnifiedPlan& plan);
uint32_t round_graph_bits(const UnifiedPlan& plan);
// The sessions whose rounds of `round_rows` rows go out in one launch: as many as a launch of FLYX_MAX_ROWS rows holds
// where the layout's rounds share a launch (rounds_share_launch), else one.
inline int rounds_per_launch(int round_rows, bool shares_launch) {
  return shares_launch ? std::max(1, FLYX_MAX_ROWS / round_rows) : 1;
}
// The bytes a plan's rounds read over the link or leave to the CPU: its layers' weights, the head and its drafters'
// weights not resident on the device, and its K/V caches read exactly from host memory.  Not the embedding table: a
// round reads a row of it a token, from host memory as fast.  The plan carries its manifest.
uint64_t bytes_off_gpu(const UnifiedPlan& plan);

// Callbacks connecting UnifiedPlanner to a model's manifest & per-step work without leaking models/ into core/plan/.
using BuildManifestForRequestFn = std::function<interfaces::ResourceManifest(const interfaces::ManifestRequest&)>;
using EstimateWorkForStepFn =
    std::function<StepWorkEstimate(const interfaces::ResourceManifest&, int step_idx, int rows, int64_t ctx_pos)>;
using BudgetForShapeQueryFn = std::function<std::optional<PrefillBudgets>(const HandPlanShape&)>;

// How many steady decode rounds each one-time move a decode layout solve weighs must pay itself back over (unit: decode
// rounds of decode layout's width).  Each prices one choice against a per-round saving, over the rounds that choice
// lasts:
//   expert_swap_rounds: replace an expert group the previous decode layout holds by a hotter host one (its reload
//     against the cold reads saved each round), until the heat ranks the experts anew;
//   kv_pin_rounds: pin an indexed K/V plane rather than stage it (VMM map/unmap/access of its granules against the
//     staging saved each round), as long as a pin lives;
//   kv_switch_rounds: flip Exact <-> Indexed in steady decode (moving the live K/V against the round time saved), until
//     a decode solve could flip it back (a heat check's, or the next position bucket's).
// What a load's replies are made of is no horizon of these (kPriorDecodeRounds, kPriorTokensUntilShown).
// The defaults are the planner's long-standing values.  Any value < 1 is refused (UnifiedPlan::error), never clamped.
// decode layout and wide plans are cached per policy: one priced under a policy is never served under another.
struct DecodeLayoutAmortization {
  int expert_swap_rounds = 64;
  int kv_pin_rounds = 256;
  int kv_switch_rounds = 64;
  bool valid() const { return expert_swap_rounds >= 1 && kv_pin_rounds >= 1 && kv_switch_rounds >= 1; }
  bool operator==(const DecodeLayoutAmortization&) const = default;
};

// The prompt search tries one pull/stage pair, all shapes sharing max_walks, and without a walk limit may verify one
// deeper pair derived from the winner's uncovered transfer time.  That verification gets at most the number of initial
// walks, and must improve the complete quote without increasing predicted pass time.
// A width quoted on the decode layout is no search: max_walks does not count its passes, max_stay_passes bounds them
// (each costs a walk, and a manifest kept until the quote ends).
struct PrefillSearchPolicy {
  size_t max_walks = 0;        // 0 = unlimited (the solver's meaning, across all batches of the call)
  size_t max_stay_passes = 0;  // the most passes of a width quoted on the decode layout (0: any)
  bool operator==(const PrefillSearchPolicy&) const = default;
};

struct PlanRequest {
  const interfaces::BoundModelTree* bound_model = nullptr;
  RuntimeStateSnapshot state;
  const HardwareSpeeds* speeds = nullptr;
  const ExpertHeatTable* expert_heat = nullptr;  // optional per-expert hotness table (prior + online prompt/decode)
  WorkBatch work;
  // What the CPU can run of each physical layer's dense MLP (core/plan/dense_offload.h DenseCpuFit; empty or a layer
  // absent: no CPU path).  The backend's evidence: an automatic choice needs its bit_exact (Gate 4).
  std::vector<DenseCpuFit> dense_cpu_fits;
  // Any thread, several at once: a prompt's passes build their manifests on quote_threads.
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
  PrefillSearchPolicy prefill_policy;  // automatic wide solver search budgets
  // Maximum threads for a prefill quote, including the caller. Every count gives the same plan to the bit.
  int quote_threads = 1;
  // Optional diagnostics for this call only. Never part of a cached plan.
  std::vector<ShapeCandidateSummary>* evaluated_shapes = nullptr;
  // Opt in only for an immutable tree and builder for which session_id only stamps object keys.
  // The owner clears planner caches when backend sizes or the model change.
  bool reusable_tree_manifest = false;
  // What a publish costs past its copies (exec::PublishOverhead): a prompt on its own layout pays two.
  double publish_overhead_ms = 0.0;
  // What build_manifest folds into a prompt's manifests beyond the request (the measured share of experts a prompt
  // pass touches: PromptTouchTable::version): a prompt manifest or plan made at another revision is not reused.
  uint64_t manifest_revision = 0;
};

// One step of the hash plans and the planner's cache keys take.
inline uint64_t fnv1a_mix(uint64_t h, uint64_t v) {
  h ^= v;
  h *= 1099511628211ull;
  return h;
}
// Deterministic 64-bit hash of a WalkPlan + shape + active_classes_mask (+ kv_indexed) for fast cache lookup.
uint64_t compute_plan_layout_hash(const interfaces::ResourceManifest& manifest, const WalkPlan& wp,
                                  const HandPlanShape& shape, int phase, uint32_t active_classes_mask,
                                  bool kv_indexed = false);

// A decode layout's publish invalidates every captured round graph (plain, adaptive, fixed draft widths, lookup) and
// resets the round costs and stoppers' observations: the recapture and re-probe latency past the timed plan and bind.
inline constexpr double kLayoutGraphRecaptureMs = 25.0;

// Whether `need` device bytes fit `budget` (0: no limit), `lent` bytes past it lent to them.
inline bool fits_device(uint64_t need, uint64_t budget, uint64_t lent) {
  return !budget || need <= budget || need - budget <= lent;
}

// The VMM granules an exchange of weights on the device maps: a batched full-duplex wave swap reuses the granules it
// frees across waves (zero VMM in steady state), so it maps only the bounded wave-slack buffer (64 MiB at most) and
// what the bytes added and evicted do not pair.
uint64_t exchange_vmm_granules(uint64_t added, uint64_t evicted, const HardwareSpeeds& speeds);

// What publishing decode layout `to` in place of `from` costs before its first round, its solve aside: the weights `to`
// holds on the device that `from` does not, copied from where `from` keeps them in host memory (each weight either
// leaves off the device keeps its host copy), the device memory mapped for them as an expert exchange maps it, the MLPs
// `to` runs on the CPU that `from` does not, laid out for the CPU's kernel (their bytes from `fits`, at
// HardwareSpeeds::dense_cpu_repack_bytes_per_ms) after the CPU's bounce of the pageable copies and beside the copies'
// transfer, and the graphs' recapture.  Both carry their manifests.
double layout_move_ms(const UnifiedPlan& from, const UnifiedPlan& to, const HardwareSpeeds& speeds,
                      const std::vector<DenseCpuFit>& fits);

// Both publishes. Pages already prepared still have to be unmapped and their physical handles returned.
double layout_round_trip_ms(const UnifiedPlan& from, const UnifiedPlan& to, const HardwareSpeeds& speeds,
                            const std::vector<DenseCpuFit>& fits, uint64_t prepared_bytes = 0);

// Whether decode layout `a` serves every round at least as well as `b` by where it keeps the weights: each weight `b`
// keeps on the device, `a` keeps there too and runs alike; each other weight, `a` holds on the device or keeps and runs
// as `b` does (the cold experts split alike).  The rows each was solved for aside; both capture their rounds' own
// graphs or neither (WalkPlan::disable_own_graphs).  Both carry their manifests.
bool holds_all_of(const UnifiedPlan& a, const UnifiedPlan& b);

}  // namespace flyx::plan
