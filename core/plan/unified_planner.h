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
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "core/interfaces/kv_indexer.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/decode_placement.h"
#include "core/plan/expert_heat.h"
#include "core/plan/hand_plan.h"
#include "core/plan/dense_offload.h"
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

// What a reply's time is worth to whoever reads it, as one cost (docs/design/weight-offload.md, "The objective"): a
// reply costs its whole time, and the time until its first output once more for each unit of first_output_weight; a
// wait in the queue before its prompt runs counts there where queue_counts.
struct ReplyObjective {
  double first_output_weight = 0.0;
  bool queue_counts = true;
  // What `until_first_ms` before the reply's first output and `after_ms` after it cost.
  double cost_ms(double until_first_ms, double after_ms) const {
    return (1.0 + first_output_weight) * until_first_ms + after_ms;
  }
  // What a millisecond of the reply's time costs now.
  double ms_weight(bool first_output_shown) const { return first_output_shown ? 1.0 : 1.0 + first_output_weight; }
  bool operator==(const ReplyObjective&) const = default;
};

// What a millisecond of a queued request's wait costs: it comes before the request's first output, and counts where the
// queue's wait does.
inline double queued_weight(const ReplyObjective& o) { return o.queue_counts ? 1.0 + o.first_output_weight : 0.0; }

// Who reads the replies (`--workload`, a request's "workload"):
//   chat       a person reading the stream: the wait for its first output is what they feel, the stream outruns their
//              reading after it (kChatFirstOutputWeight);
//   agent      a program that takes the whole reply (a coding agent's step, a tool call): its whole time alone;
//   batch      work run for its throughput: a reply's whole time, and no wait in the queue counted;
//   automatic  as each request is read: a streamed reply as chat, one returned whole as agent.
enum class WorkloadKind : uint8_t { automatic, chat, agent, batch };
// Finite, so that no choice trades whole time for the first output without bound: a stream slowed below its reader's
// pace makes them wait again.
inline constexpr double kChatFirstOutputWeight = 10.0;
bool parse_workload_kind(std::string_view text, WorkloadKind* out);
const char* workload_kind_name(WorkloadKind kind);
// What a "workload" parse_workload_kind does not read is told, by the server and the C API alike.
inline constexpr const char* kWorkloadKindRefusal = "workload must be auto, chat, agent or batch";

// A choice of objective, the load's (EngineOptions::workload) or a request's (GenerateRequest::workload): its kind, and
// a weight in place of the kind's (valid_first_output_weight).
struct WorkloadChoice {
  std::optional<WorkloadKind> kind;
  std::optional<double> first_output_weight;
};
// The kind in force for a request: its own, else the load's, else automatic.
inline WorkloadKind workload_in_force(const WorkloadChoice& load, const WorkloadChoice& request) {
  return request.kind.value_or(load.kind.value_or(WorkloadKind::automatic));
}
// A request's objective: its own weight, else its own kind's, else the load's weight, else the load's kind's (automatic
// read by `streams`: whether the reply is streamed to its reader); 0 where the request `shows_output` none (a prompt
// only prepared, scored or captured), whatever was chosen.  The queue counts unless the kind in force
// (workload_in_force) is batch.
ReplyObjective reply_objective(const WorkloadChoice& load, const WorkloadChoice& request, bool streams,
                               bool shows_output);
// The load's objective as a report gives it (`flyx bench --json`, the telemetry's model): the kind in force for a
// request with no choice of its own, and what that request's first output weighs when its reply is streamed.
struct ReportedObjective {
  WorkloadKind kind = WorkloadKind::automatic;
  double first_output_weight = 0.0;
  bool operator==(const ReportedObjective&) const = default;
};
ReportedObjective reported_objective(const WorkloadChoice& load);
// The most a weight may be: there a millisecond before the first output already outweighs a quarter hour of reply, and
// a cost stays far inside a double's exact range.
inline constexpr double kMaxFirstOutputWeight = 1e6;
// A weight a request or a flag may give: a number from 0 to kMaxFirstOutputWeight.
inline bool valid_first_output_weight(double w) { return w >= 0.0 && w <= kMaxFirstOutputWeight; }
// What a "first_output_weight" that valid_first_output_weight refuses is told, by the server and the C API alike.
inline constexpr const char* kFirstOutputWeightRefusal = "first_output_weight must be a number from 0 to 1e6";

// The speculation's choices by tokens a millisecond.  core/speculation learns what each round gives (acceptance by
// position, a copy's chances) and what it costs (RoundCosts), quotes its options and takes the choice from these; its
// probes (what to measure next) are its own.

// A round's price at the context it runs at (ms) and the tokens it is expected to give.
struct RoundQuote {
  double ms = 0.0;
  double tokens = 1.0;
};

// Of the quotes offered, the one whose tokens / ms is greatest.  A quote replaces the one held only where its rate is
// greater, so of equal rates the first offered stays, as a first NaN does, and a NaN offered later replaces nothing:
// a choice states its tie by the order it offers (its incumbent first).  Indices are the caller's, 0 or more.
class FastestRound {
 public:
  void offer(int index, const RoundQuote& quote) {
    const double rate = quote.tokens / quote.ms;
    if (index_ >= 0 && !(rate > rate_)) return;
    index_ = index;
    rate_ = rate;
  }
  int index() const { return index_; }   // the quote chosen; -1: none offered
  double rate() const { return rate_; }  // its tokens a millisecond; 0: none offered

 private:
  int index_ = -1;
  double rate_ = 0.0;
};

// The lookup width to launch where a proposal fills widths[0..max_lookup]: of the narrow ones (FLYX_MAX_ROWS - 1
// drafts at most: one launch's rows) the one expected to give the most tokens a millisecond, else max_lookup; where
// wide_ready (full narrow rounds in a row have earned wide ones a turn), a wide one expected to give more than that.
// Of equal rates the narrow one, then the lower index; where none is narrow, max_lookup.  quote_of(k): width k's
// quote, asked only of the widths compared (no wide one unless wide_ready).
template <typename QuoteOf>
int fastest_lookup(const std::vector<int>& widths, int max_lookup, bool wide_ready, QuoteOf&& quote_of) {
  FastestRound pick;
  for (int k = 0; k <= max_lookup; ++k)
    if (widths[size_t(k)] <= FLYX_MAX_ROWS - 1) pick.offer(k, quote_of(size_t(k)));
  if (!wide_ready || max_lookup < 0) return pick.index() >= 0 ? pick.index() : max_lookup;
  if (pick.index() < 0) pick.offer(max_lookup, quote_of(size_t(max_lookup)));  // none narrow: the widest filled
  for (int k = 0; k <= max_lookup; ++k)
    if (widths[size_t(k)] > FLYX_MAX_ROWS - 1) pick.offer(k, quote_of(size_t(k)));
  return pick.index();
}

// Whether a lookup round is expected to give more tokens a millisecond than the round the controller would launch in
// its place (its drafter's or plain decoding's): a tie keeps the controller's round.
inline bool lookup_pays(const RoundQuote& lookup, const RoundQuote& drafted) {
  FastestRound faster;
  faster.offer(0, drafted);
  faster.offer(1, lookup);
  return faster.index() == 1;
}

// Whether wider rounds gave at least the tokens a millisecond of the narrower rounds they replaced (each side's
// tokens and ms, one round's or summed), compared as products so a tie pays; none measured yet (wider.ms <= 0) pays.
inline bool wider_paid(const RoundQuote& wider, const RoundQuote& narrower) {
  return wider.ms <= 0 || wider.tokens * narrower.ms >= narrower.tokens * wider.ms;
}

// Whether the wide lookup rounds read (their tokens and ms, summed) gave fewer tokens a millisecond than full narrow
// rounds at narrow_ms would have (FLYX_MAX_ROWS tokens each: every draft and the next token); a tie keeps them.
inline bool wide_lookups_lose(const RoundQuote& wide, double narrow_ms) {
  FastestRound faster;
  faster.offer(0, wide);
  faster.offer(1, {.ms = narrow_ms, .tokens = double(FLYX_MAX_ROWS)});
  return faster.index() == 1;
}

// The tokens a reply whose first output is not shown is taken to give until it is, having given `given`: what is left
// of `until_shown`, the tokens the load's replies had given by then (ReplyEstimates::tokens_until_shown), but always
// more than it has given.  The longer a reply shows nothing (a tool call shown whole at its end, on a load of plain
// chats), the less the load's mean says of it.
inline double tokens_to_show(double until_shown, int given) {
  return std::max(until_shown - double(given), double(given) + 1.0);
}
// How far off a reply's first output is.
struct FirstOutputWait {
  double weight = 0.0;  // its ReplyObjective::first_output_weight (0 too where the output is shown)
  double tokens = 0.0;  // tokens_to_show (0: it is shown)
  int left = std::numeric_limits<int>::max();  // the tokens the reply has left: its end shows the output at the latest
  double turn_ms = 0.0;  // the host's turn after each round until then (InFlightTimes::turn_among; 0: none timed)
  // The chance `gives` more tokens show it.  `tokens` tells how far off it is, not where: it is as likely as not to
  // take more, and each further token is the likelier to be passed the farther off it is.
  double shown_by(int gives) const { return gives >= left ? 1.0 : double(gives) / (tokens + double(gives)); }
};
// A round that may run while the reply's first output waits, and the chance it shows it (above 0).
struct FirstOutputQuote {
  RoundQuote round;
  double shows = 1.0;
};
// Which of the rounds quoted runs before the reply's first output: the one that costs least by first_output_weight
// times the time it brings the output forward or back, and once the time it takes beyond its tokens' worth, each
// against the round `preferred`.
//   * The time to the output: the round, then `preferred` rounds until one shows it, each taken to be launched once
//     the one before is read, so after the host's turn, `turn_ms`.
//   * Its tokens' worth: what they take at the preferred round's own ms a token with its turn, the pace the reply goes
//     on at.  A round never counts as saving whole time against the preferred one: the choice by tokens a millisecond is the
//     caller's, made before.
// `preferred` at weight 0, and of equal costs; else of equal costs the first.
size_t first_output_round(const std::vector<FirstOutputQuote>& quotes, size_t preferred, double first_output_weight,
                          double turn_ms);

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
  // Device bytes of the decode budget its decode layout leaves to a prompt pass (DecodeLayoutRound::pass_room_mib; 0:
  // none): read only where a decode layout is solved, keyed or fitted (decode_home_budgets).
  uint64_t pass_room_bytes = 0;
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
  std::optional<VmmCostModel> vmm_cost;
  int max_prefill_rows = 16384;
  int min_shape_rows = 512;
  bool allow_layer_by_layer = true;
  bool include_lent_in_arena = true;
  uint64_t held_granule_bytes = 2ull << 20;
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

// A weight a decode layout holds on the device for what it saves a round.
struct ResidentValue {
  int object = -1;     // its manifest object
  double saves = 0.0;  // ms a round per byte held (the placement's density; 0: held as its host copy is pageable)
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
  // A decode plan solved on the whole decode budget because the context does not fit beside the room its request leaves
  // a prompt pass.
  bool takes_pass_room = false;
  std::vector<ResidentValue> resident_values;  // a decode plan's weights placed by value (none for a prefill plan)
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
// The launches one round of each of `sessions` sessions takes.
int round_launches(int sessions, int round_rows, bool shares_launch);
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
  // The device bytes the session's K/V outside the manifest takes at `end` positions (the decode budgets lack those at
  // the work's end already).  Unset: none.
  std::function<uint64_t(int64_t end)> kv_outside_manifest;
  const HandPlan* hand_plan_override = nullptr;  // optional --resource-plan-file override
  std::vector<HandPlanShape> candidate_shapes;   // optional explicit candidate shapes
  std::string model_name;
  DecodeLayoutAmortization amortization;  // decode layout's payback horizons (decode rounds)
  PrefillSearchPolicy prefill_policy;  // automatic wide solver search budgets
  // Threads a prefill quote computes its passes on, the caller's own among them (PrefillPricingInputs::threads; 1:
  // the caller's alone).  Every count gives the same plan to the bit.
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

// The budgets a decode layout of `req` is solved, keyed and fitted against: its decode budgets (else its budgets), the
// device's less the room it leaves a prompt pass (WorkBatch::pass_room_bytes) where the device holds more than that
// room; an unbounded device (0) stays unbounded.  A prompt pass's own budgets keep the whole decode budget.
PrefillBudgets decode_home_budgets(const PlanRequest& req);

// The rows of the width ranking's widest geometry manifest for a prompt of `rows` rows.
int pass_geometry_rows(const PlanRequest& req, int rows);
// A prompt pass's low-zone terms from its pass-major manifests at one row (`lo`) and at `hi_rows` rows (`hi`, more than
// one): workspace and row results as a base and a slope a row, the widest consecutive steps' weight reads, the most K/V
// a step reads, the K/V and recurrent objects' committed bytes at `granule`, and of those the bytes whose keys
// `home_resident` lacks.
struct PassFootprint {
  double ws_base = 0.0, ws_per_row = 0.0, act_base = 0.0, act_per_row = 0.0;  // bytes, bytes a row
  uint64_t weight_pair_bytes = 0, kv_step_bytes = 0, kv_bytes = 0, kv_off_home_bytes = 0;
};
PassFootprint pass_footprint(const interfaces::ResourceManifest& lo, const interfaces::ResourceManifest& hi,
                             int hi_rows, const KeySet& home_resident, uint64_t granule);
// Eq 1 [bytes], what a prompt pass takes of its budget before it keeps a weight: carried + weight pair + workspace at
// `kernel_rows` + row results at `pass_rows` + the K/V on the device.
double low_zone_bytes(const PassFootprint& f, uint64_t carried_prefill_bytes, int pass_rows, int kernel_rows);

// Deterministic 64-bit hash of a WalkPlan + shape + active_classes_mask (+ kv_indexed) for fast cache lookup.
uint64_t compute_plan_layout_hash(const interfaces::ResourceManifest& manifest, const WalkPlan& wp,
                                  const HandPlanShape& shape, int phase, uint32_t active_classes_mask,
                                  bool kv_indexed = false);

// A decode layout's publish invalidates every captured round graph (plain, adaptive, fixed draft widths, lookup) and
// resets the round costs and stoppers' observations: the recapture and re-probe latency past the timed plan and bind.
inline constexpr double kLayoutGraphRecaptureMs = 25.0;

// What publishing decode layout `to` in place of `from` costs before its first round, its solve aside: the weights `to`
// holds on the device that `from` does not, copied from where `from` keeps them in host memory (each weight either
// leaves off the device keeps its host copy), the device memory mapped for them as an expert exchange maps it, the MLPs
// `to` runs on the CPU that `from` does not, laid out for the CPU's kernel (their bytes from `fits`, at
// HardwareSpeeds::dense_cpu_repack_bytes_per_ms) after the CPU's bounce of the pageable copies and beside the copies'
// transfer, and the graphs' recapture.  Both carry their manifests.
double layout_move_ms(const UnifiedPlan& from, const UnifiedPlan& to, const HardwareSpeeds& speeds,
                      const std::vector<DenseCpuFit>& fits);

// Whether decode layout `a` serves every round at least as well as `b` by where it keeps the weights: each weight `b`
// keeps on the device, `a` keeps there too and runs alike; each other weight, `a` holds on the device or keeps and runs
// as `b` does (the cold experts split alike).  The rows each was solved for aside; both capture their rounds' own
// graphs or neither (WalkPlan::disable_own_graphs).  Both carry their manifests.
bool holds_all_of(const UnifiedPlan& a, const UnifiedPlan& b);

// What the run-time choices assume of a load's replies until it measures them (reply_estimates), whoever reads them.
// No solve reads these.
// The decode rounds a reply takes.  A block of the measured workload closes at as many (UnifiedPlanner::
// weigh_decode_layouts), so that what replaces the prior is measured over what one reply is taken to decode.
inline constexpr double kPriorDecodeRounds = 64.0;
inline constexpr double kPriorTokensUntilShown = 1.0;  // a reply's first output comes with its first token
// The tokens decoded for each prompt pass wider than a round: a conversation's first prompt is the wide one, its later
// prompts read the replies back, and four replies of 256 tokens follow it.  The room for such passes is chosen at load,
// before any reply is measured (UnifiedPlanner::bound_pass_room).
inline constexpr int kPriorPassTokens = 1024;
// What the run-time choices read of a load's replies: what the load measured, the prior where it measured none.
struct ReplyEstimates {
  double reply_tokens = 0.0;                           // the tokens a reply decodes (0: none measured)
  double decode_rounds = kPriorDecodeRounds;           // the decode rounds it takes
  double tokens_until_shown = kPriorTokensUntilShown;  // the tokens it has given when its first output is shown
  double first_output_weight = 0.0;                    // its replies' mean (ReplyObjective's)
  double queued = 0.0;                                 // the requests queued now, queued_weight each
  bool operator==(const ReplyEstimates&) const = default;
};
// The tokens a generation still decodes: a reply's (ReplyEstimates::reply_tokens) within `budget` (none below 0).
inline double tokens_ahead(const ReplyEstimates& e, int budget) {
  return std::min(e.reply_tokens, double(std::max(budget, 0)));
}

// When decoding leaves its decode layout for another, and what decides which one it should be (LayoutRental,
// move_timing, DecodeConcurrency, DecodedMix, LayoutTimes).
//
// Two decode layouts can each be the better one by what decoding does, which changes while it runs: where the drafters'
// weights the device cannot hold beside the model's are (held on the device or read from host memory by the rounds that
// draft, WorkBatch::draft_share), by the text (chat accepts a few drafts a round, code continued or a document copied
// many); which layers' MLPs the CPU runs, by the rows of the rounds (cheap for plain decoding's one row, dear for a
// lookup's many); the room left a prompt pass (DecodeLayoutRound::pass_room_mib), by the prompts that come (each pass
// spares the weights it displaces their copy back, each round lacks those the room took); and the sessions the layout
// is priced for decoding together (RuntimeStateSnapshot::decode_sessions), by the requests that come (a lone user's
// rounds share nothing, several users' rounds of a layout that reads weights in place share one read of them).  A move
// copies weights and recaptures every round's graph.  So it is a rental decision: decoding stays in the current layout
// until what it lost against the other reaches what the move costs.  Among several others each has a rental of its own:
// what was lost against one pays for no move to another.
//
// Weighed after every token, that spends at most twice what the better of never moving and moving at once would have,
// however long the other layout leads.  The planner weighs only where decoding can move (a lone session's decode home,
// UnifiedPlanner::weigh_decode_layouts), and the tokens until the next weighing are decoded in the layout it then
// keeps, so each weighing counts with what was lost what those tokens would lose: within that bound as far as their
// count holds.
//
// That bound is of whole time, where no first output waits for the move.  Before a reply's first output that weighs
// something is shown, a move waits for it where that costs less by the objective (move_timing); decoding then goes on
// losing until the move pays at that output's weight too and the wait has lost what it saves.

// Who a layout move made now holds up, beyond the reply it is made in.  {}: nobody.
struct MoveWaiters {
  double first_output_weight = 0.0;  // the reply's, where its first output is not shown yet
  double unshown_tokens = 0.0;       // the tokens it decodes until then
  double queued = 0.0;               // ReplyEstimates::queued
};
// Of a reply with objective `o` that has given `given` tokens and decodes `ahead` more; `shown`: its first output is.
MoveWaiters move_waiters(const ReplyEstimates& e, const ReplyObjective& o, bool shown, int given, double ahead);

// When a layout move is made: not at this weighing, now, or once the reply's first output is shown.
enum class MoveTiming : uint8_t { stay, now, once_shown };
// The better of the three by the objective, for a move of `move_ms` out of a layout that loses `per_token` ms a token
// against the other, has lost `lost_ms` and would lose the `ahead` tokens' more.  The move holds up the reply and the
// queue whenever it is made, and the reply's first output (at its weight) where it is made before that; once that
// output is shown, the tokens until then have been decoded where the reply is.  Where no first output waits, it moves
// now once the loss reaches the move's cost, whoever is queued.  A wait is a rental too: `waited_ms` of the loss came
// since the move first waited, and once that reaches what waiting saves, a move that pays now waits no more.  Replies
// that end before the move they waited for is made (a tool call shown whole ends with its first output) would else keep
// it waiting without end.
inline MoveTiming move_timing(double lost_ms, double per_token, double ahead, double move_ms, const MoveWaiters& who,
                              double waited_ms = 0.0) {
  const double tokens = std::max(0.0, ahead), everyone = 1.0 + who.queued;
  double now = everyone * (lost_ms + tokens * per_token - move_ms);
  if (!(who.first_output_weight > 0.0)) return now < 0.0 ? MoveTiming::stay : MoveTiming::now;
  now += who.first_output_weight * (who.unshown_tokens * per_token - move_ms);
  const double shown = everyone * (lost_ms + (tokens - who.unshown_tokens) * per_token - move_ms);
  if (!(now < 0.0) && !(now + everyone * waited_ms < shown)) return MoveTiming::now;
  return shown < 0.0 ? MoveTiming::stay : MoveTiming::once_shown;
}

class LayoutRental {
 public:
  // `tokens` decoded in the current layout since the last call, at `current` tokens a millisecond against the other
  // layout's `other`, a move to which costs `move_ms`, `ahead` tokens decoding expects before the next call, and who a
  // move holds up: when to move (move_timing).  The loss starts over where that is now; where the move waits for the
  // reply's first output, the caller weighs again then, and what is lost from here on is what the wait costs.  A call
  // where the other layout does not lead, or either rate is unknown (not above 0), forgets the loss.
  MoveTiming leave(double tokens, double current, double other, double move_ms, double ahead = 0.0,
                   const MoveWaiters& who = {}) {
    if (!(current > 0.0) || !(other > current)) {
      forget();
      return MoveTiming::stay;
    }
    const double per_token = 1.0 / current - 1.0 / other;
    lost_ms_ += tokens * per_token;
    const double waited_ms = waits_from_ms_ ? lost_ms_ - *waits_from_ms_ : 0.0;
    const MoveTiming timing = move_timing(lost_ms_, per_token, ahead, move_ms, who, waited_ms);
    if (timing == MoveTiming::now) forget();
    else if (timing == MoveTiming::once_shown && !waits_from_ms_) waits_from_ms_ = lost_ms_;
    return timing;
  }
  // The current layout is the one to decode in: what was lost against the other is forgotten.
  void forget() {
    lost_ms_ = 0.0;
    waits_from_ms_.reset();
  }
  // `weighed`, a copy of this one, was weighed and its loss is not entered (what was decoded is weighed again): of it,
  // only since when a move waits is kept.
  void keep_wait(const LayoutRental& weighed) { waits_from_ms_ = weighed.waits_from_ms_; }
  double lost_ms() const { return lost_ms_; }

 private:
  double lost_ms_ = 0.0;
  std::optional<double> waits_from_ms_;  // the loss as the move first waited (none: no move waits)
};

// The sessions decoding together: the wall time while any decodes, each stretch weighed by the sessions then in their
// rounds (the scheduler's, before each step it gives them).  Their rounds share a launch where the layout batches them,
// and run one after another where it does not, so this is what a layout's rounds are priced for.
class DecodeConcurrency {
 public:
  // From `now_ms` on, `decoding` sessions are in their rounds (0: none).
  void note(double now_ms, int decoding) {
    if (decoding_ > 0 && now_ms > at_ms_) {
      ms_ += now_ms - at_ms_;
      session_ms_ += (now_ms - at_ms_) * double(decoding_);
    }
    at_ms_ = now_ms;
    decoding_ = decoding;
  }
  // The sessions that decoded together since the last call, the nearest whole number to their time-weighted mean, and
  // the count starts over; 0 where none decoded.
  int take() {
    const int sessions = ms_ > 0.0 ? std::max(1, int(std::lround(session_ms_ / ms_))) : 0;
    ms_ = session_ms_ = 0.0;
    return sessions;
  }
  // What a take counted counts again: `taken` is this count as it was before that take.
  void give_back(const DecodeConcurrency& taken) {
    ms_ += taken.ms_;
    session_ms_ += taken.session_ms_;
  }

 private:
  double at_ms_ = 0.0;
  int decoding_ = 0;
  double ms_ = 0.0, session_ms_ = 0.0;
};

// The tokens decoded since the layouts were last weighed, and the rounds that made them: the lookup rounds by lookup
// width, the others by round plan (plain decoding's, a drafter's), with the tokens each kind gave.  A layout's rate is
// for what decoding does: a summary copied from its document is mostly lookup rounds of many tokens and drafted rounds
// that keep nearly all their drafts, which a layout that keeps more of the target on the device runs faster than one
// that holds the drafter's weights; a chat's drafted rounds keep a few drafts each, which the held drafter's layout
// runs faster.
// `ms`: the wall time the rounds took, where a generation decoded them alone in one layout (0: not timed).
struct DecodedMix {
  double tokens = 0.0, lookup_tokens = 0.0, round_tokens = 0.0, ms = 0.0;
  std::vector<double> lookup_rounds, rounds;

  void add(const DecodedMix& o) {
    tokens += o.tokens;
    lookup_tokens += o.lookup_tokens;
    round_tokens += o.round_tokens;
    ms += o.ms;
    const auto add_counts = [](std::vector<double>& to, const std::vector<double>& from) {
      if (to.size() < from.size()) to.resize(from.size(), 0.0);
      for (size_t k = 0; k < from.size(); ++k) to[k] += from[k];
    };
    add_counts(lookup_rounds, o.lookup_rounds);
    add_counts(rounds, o.rounds);
  }
};

// The rounds `mix` took.
double round_count(const DecodedMix& mix);
// What `now` holds past `then`, an earlier state of it: field by field, the tokens of rounds within the tokens.
DecodedMix decoded_since(const DecodedMix& now, const DecodedMix& then);

// What `mix`'s lookup rounds (by lookup width, `lookup_ms`) and its other rounds (by round plan, `round_ms`) cost at a
// layout's prices of them: prices of `sessions` sessions' rounds together (a round of each) price each session's at
// their share.
inline double lookup_rounds_ms(const DecodedMix& mix, const std::vector<double>& lookup_ms, int sessions) {
  double ms = 0.0;
  for (size_t k = 0; k < std::min(mix.lookup_rounds.size(), lookup_ms.size()); ++k)
    ms += mix.lookup_rounds[k] * lookup_ms[k];
  return ms / double(std::max(sessions, 1));
}
inline double plan_rounds_ms(const DecodedMix& mix, const std::vector<double>& round_ms, int sessions) {
  double ms = 0.0;
  for (size_t i = 0; i < std::min(mix.rounds.size(), round_ms.size()); ++i) ms += mix.rounds[i] * round_ms[i];
  return ms / double(std::max(sessions, 1));
}
inline double rounds_ms(const DecodedMix& mix, const std::vector<double>& round_ms,
                        const std::vector<double>& lookup_ms, int sessions) {
  return lookup_rounds_ms(mix, lookup_ms, sessions) + plan_rounds_ms(mix, round_ms, sessions);
}

// The tokens a millisecond a layout decodes `mix` at.  Its lookup rounds and its other rounds each at the layout's
// prices of them, or their tokens at `chain` tokens a millisecond (the layout's best round of a drafter's chain or
// plain decoding) where that is less: the layout's chooser takes its own best round, so the rounds the other layout's
// chooser took (plain decoding, where a drafted round reads the drafter's weights from host memory) cost this one no
// more than its best round would.  The tokens no round gave (a reply's first, its prompt's) at `chain`.  No tokens:
// `chain` alone.
inline double mixed_rate(const DecodedMix& mix, double chain, const std::vector<double>& round_ms,
                         const std::vector<double>& lookup_ms, int sessions) {
  if (!(chain > 0.0)) return 0.0;
  if (mix.tokens <= 0.0) return chain;
  const double ms = std::min(lookup_rounds_ms(mix, lookup_ms, sessions), mix.lookup_tokens / chain) +
                    std::min(plan_rounds_ms(mix, round_ms, sessions), mix.round_tokens / chain) +
                    std::max(0.0, mix.tokens - mix.lookup_tokens - mix.round_tokens) / chain;
  return ms > 0.0 ? mix.tokens / ms : chain;
}

// What the replies decoded in a layout took against what its prices say their rounds cost: the factor its prices are
// off by, 1, or the factor it was started from, until a reply decoded there alone.  Prices are the planner's model of a
// round; they miss what it does not see, and what they miss differs by layout: the rounds the chooser's clock leaves
// untimed (a reply's first ones, those beside the scheduler's work), the host's other work beside rounds that run their
// MLPs on its CPU, the context a reply decodes at.  Each layout is weighed at its prices by its factor: one whose
// replies took longer than its prices say is rated at what they took.
class LayoutTimes {
 public:
  LayoutTimes() = default;
  // `unmeasured_factor`: the factor until a reply is timed (that of a layout this one is weighed in place of).
  explicit LayoutTimes(double unmeasured_factor) : unmeasured_(unmeasured_factor) {}
  // Rounds that took `took_ms` and cost `priced_ms` at the layout's prices (either not above 0: not timed).
  void note(double took_ms, double priced_ms) {
    if (!(took_ms > 0.0) || !(priced_ms > 0.0)) return;
    took_ms_ += took_ms;
    priced_ms_ += priced_ms;
  }
  double factor() const { return priced_ms_ > 0.0 ? took_ms_ / priced_ms_ : unmeasured_; }
  // A rate at the layout's prices, at what its rounds took.
  double rate(double priced_rate) const { return priced_rate / factor(); }

 private:
  double took_ms_ = 0.0, priced_ms_ = 0.0;
  double unmeasured_ = 1.0;
};

// One of the rounds a load chooses from (Plans' widths and drafters).
struct LayoutRoundPlan {
  int width = 0;            // the drafts it verifies (0: plain decoding)
  int drafter = -1;         // the drafter that drafts them (-1: none)
  bool sequential = false;  // that drafter drafts a token a step (an MTP), not a block a pass
  bool draft_tree = false;  // its drafts are a tree
  // The tokens a chain of `width` drafts of `drafter` gives by the acceptance the load's sessions saw
  // (SpecController::layout_tokens; 1 with no drafter).
  double tokens = 1.0;
};

// What every decode layout of a load is priced and rated with (price_layout_rounds, layout_rate): the rounds the load
// chooses from, and what it knows of the model and the machine (Engine::layout_rounds).
struct LayoutRounds {
  std::vector<LayoutRoundPlan> plans;
  std::vector<int> lookup_widths;  // the drafts of the rounds that verify drafts looked up in the text
  // The rows of kept taps one read of a drafter's waiting context weights serves (WorkBatch::context_read_rows); 0:
  // every round reads them.
  int context_read_rows = 0;
  // The bytes a draft step reads as the model's description states them, for a manifest that states no drafter's
  // weights (a MoE MTP's expert layer the target's description holds).
  double described_drafter_bytes = 0.0;
  // DecodeRoundModel's, the same for every layout of the load.  `speeds` is never null.
  EstimateWorkForStepFn estimate;
  const ExpertHeatTable* heat = nullptr;
  const HardwareSpeeds* speeds = nullptr;
  const std::vector<DenseCpuFit>* dense_cpu = nullptr;
  const interfaces::ModuleNode* model_tree = nullptr;
};

// The priors a drafter's steps are priced by (price_layout_rounds).  The chooser's costs start from the prices they
// give, and the clock then corrects each round's (RoundCosts); a layout's rate (layout_rate) and a decoded token's
// price (decoded_token_price) read the prices as they are.
//
// Of a sequential drafter's weights, what one of its steps reads where its routed experts are among its parts: its
// attention and about top_k of its experts.  A drafter whose experts are a layer of their own reads its parts whole,
// the experts a step touches priced beside them (DrafterReadPrice::experts_ms).
inline constexpr double kSequentialDraftStepShare = 0.12;
// What a draft step reads at the least, so that a drafter the manifest states few or no weights for is not priced as
// free.
inline constexpr double kLeastDraftStepBytes = double(8ull << 20);
// The kernel launches of a draft step, each at the device's launch overhead: what a step costs past its reads.
inline constexpr double kDraftStepLaunches = 12.0;
// What each draft adds to a block drafter's pass, as a share of the pass read from device memory: a block is one pass
// over the drafter's weights however many drafts it gives, and a draft more is a row more through it.
inline constexpr double kBlockDraftRowShare = 0.04;
// The least a round is priced at, and the price of a round nothing prices (no manifest, step work or measured rates):
// the rates divide by a round's price.
inline constexpr double kLeastRoundMs = 0.05;
// The device's memory rate and launch overhead at the least, where the probe measured less or none: a draft step's
// price divides by the one and multiplies the other.
inline constexpr double kLeastDeviceReadBytesPerMs = 50.0e6;
inline constexpr double kLeastLaunchMs = 0.002;

// A decode layout's round prices: `ms` one for each of LayoutRounds::plans, in order, `lookup_ms` one for each lookup
// width.
struct LayoutRoundPrices {
  std::vector<double> ms, lookup_ms;
};

// Decode layout `decode_plan`'s round prices at a context of `context` tokens.  A round costs the target's share
// (price_decode_round over the layout's placement, for the rows it verifies: its drafts and one more) and the
// drafters' reads where the layout keeps their weights (price_drafter_reads): the parts their context step reads in
// every round, those whose step may wait once in `context_read_rows` rows of a round no drafter drafts; in a drafted
// round each step of a sequential drafter with the experts of its own it touches, or one pass of a block drafter and a
// share of it for each draft.  `manifest`: priced where `decode_plan` carries none, every object then on the device.
// `cache_layers`: the layers whose rounds bring the experts they miss to the device (DecodeRoundModel::cache_layers).
// `sessions` decoding together: each price is then the wall time of a round of every one of them (each its own round
// of the plan's rows, as many as a launch of FLYX_MAX_ROWS rows holds together where the layout's rounds share one:
// rounds_share_launch), so the tokens a millisecond of the layout are `sessions` times its rounds'.
LayoutRoundPrices price_layout_rounds(const LayoutRounds& rounds, const UnifiedPlan& decode_plan,
                                      const interfaces::ResourceManifest& manifest, int context,
                                      const std::vector<int>& cache_layers, int sessions = 1);

// The tokens a millisecond a layout of round prices `prices` (price_layout_rounds of `rounds`) decodes `mix` at
// (mixed_rate): its rounds at their prices, or at the best of its rounds where that is less (plain decoding's one
// token, a chain's LayoutRoundPlan::tokens; a tree is rated as none), as are the tokens no round gave.  `prices` priced
// for `sessions` decoding together: the tokens of all of them.
double layout_rate(const LayoutRounds& rounds, const LayoutRoundPrices& prices, const DecodedMix& mix,
                   int sessions = 1);

// A layout's round prices by rows: the rows of each plan and lookup width (by DecodedMix's indices), and for each count
// the least the layout prices such a round at, raised to any price of fewer rows: never falling with rows.
struct RoundRowsPrices {
  std::vector<int> plan_rows, lookup_rows;
  std::vector<double> rows, ms;  // ascending rows
  // The price of a round of `r` rows: linear between the points, flat past the ends; 0 where there are none.
  double at(double r) const;
  // What the rows add above the round of the fewest.
  double added(double r) const { return rows.empty() ? 0.0 : at(r) - ms.front(); }
};
RoundRowsPrices round_rows_prices(const LayoutRounds& rounds, const LayoutRoundPrices& prices);
// The rows of the round that costs, on `scale`, what the rounds of `block` cost on average, within the least and the
// most rows among them; where the scale is flat at that price, its point nearest `settled_rows`.  Where every layout
// prices a round as one read of its weights and a share the rows grow alike, the layout solved for a round of these
// rows is the one the block's rounds cost least.  Rounds `scale` does not name are left out, as rounds_ms leaves them.
// NaN where no round is counted.
double price_equivalent_rows(const DecodedMix& block, const RoundRowsPrices& scale, double settled_rows);

// How a measured quantity replaces the value in force: the step of the grid it settles on, and how far from that value,
// as a ratio, it has to lie.  The rounds that verify looked-up drafts double their rows from one width to the next
// (Plans::given_widths: 4, 8, 16 rows), so a grid of this ratio holds each, and plain decoding's one row; a band of one
// step each way holds every quantity its own grid point stands for, so one that holds still settles once.
inline constexpr double kSettleStep = 2.0;
// The point of {least, most, anchor x kSettleStep^j strictly between them} nearest `x` by ratio, x first brought within
// [least, most]; of two as near, the larger.  All above 0.
double grid_point(double x, double anchor, double least, double most);
// What the value in force `settled` becomes after a block whose statistic is `x`: `settled` where x is no number or not
// above 0 (nothing measured) or lies strictly between settled / kSettleStep and settled x kSettleStep; else
// grid_point(x).  A settled 0 (none stated) moves for any x above 0.
double settle_on_grid(double settled, double x, double anchor, double least, double most);
// A round's rows in force `settled` after a block whose price-equivalent rows are `x`: `settled` where x is no number
// or not above 0, or lies strictly between settled / kSettleStep and settled x kSettleStep, or adds a price strictly
// between scale.added(settled) / kSettleStep and kSettleStep x scale.added(settled); else grid_point(x) from 1 row to
// FLYX_MAX_ROWS.  A clear change moves both the rows and the price they add.
double settle_round_rows(double settled, double x, const RoundRowsPrices& scale);

// The replies a decode layout is prepared for, by the rounds that decode them: a drafter's (they read the drafters'
// draft parts: WorkBatch::draft_share 1), plain decoding's of one row, and those that verify drafts looked up in the
// text (both at draft_share 0).  A load without a drafter has no drafted ones, one that looks nothing up no lookups.
enum class ReplyClass : uint8_t { drafted, plain, lookup };
inline constexpr size_t kReplyClasses = 3;
// The class of a load's replies where nothing says otherwise: drafted where it drafts.
inline ReplyClass expected_class(bool drafts) { return drafts ? ReplyClass::drafted : ReplyClass::plain; }
// The class a work batch is stamped for.
inline ReplyClass reply_class(const WorkBatch& w) {
  if (w.speculation && w.draft_share > 0.0) return ReplyClass::drafted;
  return w.round_width > 0 ? ReplyClass::lookup : ReplyClass::plain;
}

// What a load's replies are made of: what a decode layout is solved for, the load's prior (workload_prior) until
// decoding has shown otherwise (settle_workload; the sessions once the layouts for them pay their move:
// UnifiedPlanner::weigh_decode_layouts).
struct Workload {
  // The drafts a round of each class verifies (WorkBatch::round_width): the drafted ones' as measured of a drafter's
  // rounds in their layout, the lookups' of the lookup rounds, whichever layout ran them (0: none are looked up), plain
  // decoding's 0.
  std::array<int, kReplyClasses> round_width{};
  int sessions = 1;  // decoding together (RuntimeStateSnapshot::decode_sessions)
  // The rows a prompt adds whose pass the class's layout weighs (0: none).
  std::array<int, kReplyClasses> prompt_rows{};
  // The decode rounds the class's layout decodes for each such pass (0: not known).
  std::array<int, kReplyClasses> reply_rounds{};
  double first_output_weight = 0.0;  // its replies' ReplyObjective::first_output_weight
  bool operator==(const Workload&) const = default;
};
// The workload a load starts from, whoever reads its replies (every WorkloadKind): one session; where it drafts, the
// drafted round the one the load expects (`expected_width`: Engine::compute_unified_decode_round_width); a lookup of
// the most drafts a launch of FLYX_MAX_ROWS rows holds (`lookup_widths`: Plans::given_widths; none below FLYX_MAX_ROWS:
// 0); `first_output_weight` its replies'.  It states no prompt pass.
Workload workload_prior(bool drafts, int expected_width, const std::vector<int>& lookup_widths,
                        double first_output_weight);

// The least rows of a prompt pass a decode layout's room weighs (UnifiedPlanner::quote_class_pass): one the width
// ranking shapes (min_shape_rows), of two rows or more, wider than the room each session keeps on the bound layout.
inline int least_weighed_pass_rows(int min_shape_rows, int bound_pass_rows) {
  return std::max({min_shape_rows, 2, bound_pass_rows + 1});
}
// What decoding in one class's layout showed since that class's block last closed.
struct WorkloadBlock {
  double rounds = 0.0;     // decoded in that layout
  double passes = 0.0;     // the prompt passes that ran beside that layout and its room weighs
  double pass_rows = 0.0;  // the rows their prompts added, summed
};
// The statistics of closed blocks, NaN where none closed or none was measured: the rows of a drafter's rounds and of
// the lookups (price_equivalent_rows; plain decoding's are one), the mean rows of a class's passes and its rounds for
// each pass, those of the blocks without one before it counted (none in this block either: at least the rounds since
// the last pass, so the value in force where that is more); the requests' mean first-output weight.
struct WorkloadEvidence {
  std::array<double, kReplyClasses> round_rows, pass_rows, pass_rounds;
  double first_output_weight = std::numeric_limits<double>::quiet_NaN();
  WorkloadEvidence() {
    round_rows.fill(first_output_weight);
    pass_rows.fill(first_output_weight);
    pass_rounds.fill(first_output_weight);
  }
};
// `was` after `evidence`: a round's rows by settle_round_rows on the class's scale; a pass's rows within
// [least_pass_rows, most_pass_rows], the rounds for each pass and 1 + the first output's weight (what a millisecond
// before a first output costs) by settle_on_grid.  The sessions stay.
Workload settle_workload(const Workload& was, const WorkloadEvidence& evidence,
                         const std::array<RoundRowsPrices, kReplyClasses>& scale, int least_pass_rows,
                         int most_pass_rows);

// The unit a decode layout's room for a prompt pass is stated in (DecodeLayoutRound::pass_room_mib): a MiB, of which
// a room of whole pool granules (2 MiB, or the device's own) is a whole number.
inline constexpr uint64_t kPassRoomUnitBytes = uint64_t(1) << 20;

// What a decode layout is solved for: its class, the drafts its round verifies, the sessions decoding together, the
// room it leaves a prompt pass.  Eight bytes: the planner keeps the one decoding is in in one lock-free
// atomic (UnifiedPlanner::decode_round).
struct DecodeLayoutRound {
  int32_t sessions = 1;
  int8_t round_width = 0;  // a round holds at most FLYX_MAX_ROWS rows
  ReplyClass cls = ReplyClass::drafted;
  uint16_t pass_room_mib = 0;  // of the decode budget, left to a prompt pass (kPassRoomUnitBytes)
  double draft_share() const { return cls == ReplyClass::drafted ? 1.0 : 0.0; }
  void stamp(WorkBatch* work) const {
    work->round_width = round_width;
    work->draft_share = draft_share();
    work->pass_room_bytes = uint64_t(pass_room_mib) * kPassRoomUnitBytes;
  }
  void stamp(PlanRequest* req) const {
    stamp(&req->work);
    req->state.decode_sessions = sessions;
  }
  bool operator==(const DecodeLayoutRound&) const = default;
};
static_assert(sizeof(DecodeLayoutRound) == 8 && std::is_trivially_copyable_v<DecodeLayoutRound>);
// The round the layout of `cls` is solved for under `workload`, on the whole decode budget.
DecodeLayoutRound class_round(const Workload& workload, ReplyClass cls);

// What a prompt pass's bytes cost a reply by the objective [ms a byte]: one the move home copies back after the first
// output holds up the `sessions` decoding together; one the pass reads over the link rather than from the device holds
// them up before it, the prompting reply's first output weighing 1 + first_output_weight.
struct PassCharge {
  double back = 0.0;  // sessions / link
  double read = 0.0;  // (sessions + first_output_weight) x (1/link - 1/device), at least 0
};
PassCharge pass_charge(int sessions, double first_output_weight, const HardwareSpeeds& speeds);

// What a decode layout that keeps a prompt pass's room costs, where it is entered (`ms`) or at the end of the served
// context, the more: there, what the room adds to the layout that keeps none (`end_extra_ms`) on that one's price where
// it is entered (`without_ms`).  The K/V takes the bytes both leave unused at the start.
inline double dearer_position_ms(double ms, double without_ms, double end_extra_ms) {
  return std::max(ms, without_ms + end_extra_ms);
}

// A prompt pass against a decode layout (UnifiedPlanner::prepare_decode_layouts).
struct PassRoomQuote {
  bool quoted = false;
  int pass_rows = 0;               // the rows of the pass quoted
  uint64_t weight_bytes = 0;       // the layout's pool weights
  uint64_t read_bytes = 0;         // of them, those the pass reads (`read_weights`)
  uint64_t weight_room_bytes = 0;  // what the pass's budget keeps for weights beside its low zone (low_zone_bytes)
  uint64_t displaced_bytes = 0;    // of the pool weights, those that room does not hold: copied back
  uint64_t link_read_bytes = 0;    // the pass's weight reads it does not keep: over the link
  double pass_ms = 0.0;            // what the two cost a reply (PassCharge)
  // pass_ms and the reply's rounds (0: rounds not stated) at the layout's exec_ms, those of a layout that leaves the
  // pass room at the dearer of the context's two positions (dearer_position_ms).
  double reply_ms = 0.0;
};
// `layout`'s quote: its pool weights (resident weight objects whose keys `session_resident` lacks), those whose keys
// are in `read_weights` (those the pass copies to the device where it does not keep them), against `pass_read_bytes`
// (all such weights' bytes), `low_zone` [bytes] and `pass_budget` [bytes; 0: not quoted].  The pass keeps the weights
// it reads first, and reads over the link every one it does not keep, whether the layout lacks it or the pass displaced
// it.  reply_ms counts `reply_rounds` x `launches` rounds of the layout's exec_ms.
PassRoomQuote quote_pass_room(const UnifiedPlan& layout, const KeySet& session_resident, const KeySet& read_weights,
                              uint64_t pass_read_bytes, double low_zone, uint64_t pass_budget,
                              const PassCharge& charge, int reply_rounds, int launches);

// A pool weight a decode layout may give up for the room: its bytes, what it saves a round per byte, whether the pass
// reads it (quote_pass_room's `read_weights`).
struct PassShedItem {
  uint64_t bytes = 0;
  double saves = 0.0;
  bool read = true;
};
struct PassShed {
  uint64_t bytes = 0;     // to shed
  double saves_ms = 0.0;  // what that saves a reply [ms by the objective]
};
// The bytes a layout should shed for a pass displacing `displaced` of its weights, `past_room` of the bytes the pass
// reads lying past its room: the prefix of `items`, least `saves` first (none saving nothing), that saves a reply most:
// charge.back a byte spared the copy back, less charge.read a read byte shed past `past_room`, less what the byte saved
// in reply_rounds x launches rounds.  Bytes past `displaced` are not counted: the layout solved in the room refills
// them.  {0, 0} where nothing pays.
PassShed pass_room_shed(std::vector<PassShedItem> items, uint64_t displaced, uint64_t past_room,
                        const PassCharge& charge, int reply_rounds, int launches);

// A decode layout the planner prepared (UnifiedPlanner::prepare_decode_layouts).
struct PreparedLayout {
  DecodeLayoutRound round;      // what it is solved for
  UnifiedPlan plan;             // as solved (its owner drops it once the layout is priced and placed)
  LayoutRoundPrices prices;     // a session's rounds: what the chooser's costs start from in it (empty: not priced)
  LayoutRoundPrices together;   // the rounds of round.sessions decoding together: what its rate is weighed by
  std::vector<double> move_ms;  // publishing each layout of its set in its place (layout_move_ms), by index; itself 0
  PassRoomQuote pass;           // its class's prompt pass against it (not quoted: no pass weighed)
  PassRoomQuote passed_over;    // against the layout of its class the other budget gave (not quoted: none weighed)
  // The least a pool weight it keeps saves a round [ms a byte] (none saves: infinite).
  double least_saves = std::numeric_limits<double>::infinity();
};
// Whether prepared layout `one` serves the replies of `other`'s class as well: it holds all `other` holds and runs its
// rounds alike (holds_all_of), and that class's prompt pass costs no more against it (`one_for_other`, its quote for
// that pass) than against `other` (other.pass); with no pass quoted, holds_all_of alone.
bool serves_alone(const PreparedLayout& one, const PassRoomQuote& one_for_other, const PreparedLayout& other);
// `layout`'s prices of decode layout `plan` at a context of `context` tokens on `cache_layers` (price_layout_rounds):
// a session's (`one` where priced already), and those of layout->round.sessions decoding together.
void price_prepared_layout(PreparedLayout* layout, const LayoutRounds& rounds, const UnifiedPlan& plan,
                           const interfaces::ResourceManifest& manifest, int context,
                           const std::vector<int>& cache_layers, const LayoutRoundPrices* one = nullptr);
// The tokens a millisecond each of `layouts` decodes `mix` at: layout_rate of its `together` for its sessions, scaled
// by what the replies decoded in it took against its prices (`times`, one a layout; none: as priced).  With `passes`
// prompt passes weighed beside layouts[here] while it decoded the mix, another layout of here's class is rated as if
// they had run beside it: the mix's time there and, for each pass, what its quote costs a reply more than here's
// (PassRoomQuote::pass_ms), which counts every session a pass holds up, so over here's sessions; infinite where that
// leaves no time.  A layout of another class, and every one where nothing was decoded, is rated by its rounds alone.
std::vector<double> prepared_rates(const std::vector<PreparedLayout>& layouts, const LayoutRounds& rounds,
                                   const DecodedMix& mix, const std::vector<LayoutTimes>& times = {}, int here = -1,
                                   double passes = 0.0);
// The layout rated highest, the first of equals, `but` left out; -1 where none is left.
int fastest_layout(const std::vector<double>& rates, int but = -1);
// The layout decoding starts in once `layouts` are prepared: the one whose best round gives the most tokens a
// millisecond by the acceptance a session starts from (prepared_rates of no mix), the first of equals.
int start_layout(const std::vector<PreparedLayout>& layouts, const LayoutRounds& rounds);
// Whether layouts prepared for `now` may differ from `layouts`, prepared for `was`, or be rated otherwise.  For a
// class: its round's width changed; or what its pass is weighed by did (prompt_rows, reply_rounds, the first output's
// weight), and a layout that serves it keeps a room, or two of the class are prepared and a pass is weighed (their
// rates read its quotes), or the resident that saves least saves less over the rounds for each pass than `back`, its
// copy back [ms a byte] (PassCharge).  Otherwise pass_room_shed sheds nothing and no rate reads a quote.
bool preparation_needed(const Workload& was, const Workload& now, const std::vector<PreparedLayout>& layouts,
                        double back);
// The least of least_saves among the layouts that serve `cls`: its own, all of them where it has none.
double least_resident_saving(const std::vector<PreparedLayout>& layouts, ReplyClass cls);
// Layouts prepared again, in place of those decoding moved between.
struct PreparedMerge {
  std::vector<PreparedLayout> layouts;
  std::vector<LayoutTimes> times;
  std::vector<LayoutRental> rentals;
  std::vector<bool> kept;  // one a layout: the entered one, as it was
  int entered = 0;
  int stale = -1;  // the entered one, where no layout of the workload has its placement (-1: one has)
  // The round the workload states for the entered one, where a layout for it has the entered one's placement and that
  // one is solved for another.
  std::optional<DecodeLayoutRound> next_round;
};
// `fresh` in place of `old`, decoding being in old[entered]; `times` and `rentals` (what was lost against each), one
// for each of `old`.  `twin`: the fresh layout of old[entered]'s class, room and placement (-1: none).  It becomes
// old[entered] whole, with what was weighed of fresh[twin]: its quotes, least_saves and moves.  With no twin
// old[entered] comes last, stale: decoding stays in it until a move away pays; its moves and the fresh layouts' then
// count it already.  Every other layout starts from the time factor of the old layout of its class (old[entered] where
// of that class), 1 where there was none, and keeps the rental of the old one solved for its round: what was lost
// against a layout that is no more counts against none.
PreparedMerge merge_prepared(std::vector<PreparedLayout> old, const std::vector<LayoutTimes>& times,
                             const std::vector<LayoutRental>& rentals, int entered,
                             std::vector<PreparedLayout> fresh, int twin);

// The context, in tokens, at which decode layouts' round prices are stated where layouts are compared or a load's round
// prices seeded: a short one, where the weights a round reads (what layouts differ by) outweigh its K/V.  A prior: the
// rounds read measure a round's growth with the context (exec::RoundPrices::ms_per_token) and what replies took
// (LayoutTimes).
inline constexpr int kLayoutPriceContext = 64;

// What a weighing of the decode layouts goes by, measured since the last one.
struct DecodeWeighing {
  DecodedMix mix, timed;  // what was decoded; of it, what generations decoded alone in one layout (DecodedMix::ms)
  double ahead = 0.0;     // tokens_ahead
  int together = 0;       // the sessions that decoded together (DecodeConcurrency::take; 0: none measured)
  MoveWaiters who = {};   // who a move made now holds up
  double passes = 0.0;     // the prompt passes the layouts' room weighs that ran beside the layout decoding is in
  double pass_rows = 0.0;  // the rows their prompts added, summed
};

// A rental's weighing of the layout decoding is in against another (LayoutRental::leave), with what its log line
// prints: `from` and `to` are prepared layouts (weigh_prepared_layouts) or counts of sessions (weigh_session_layouts).
struct LayoutChoice {
  MoveTiming timing = MoveTiming::stay;
  int from = 0, to = 0;
  ReplyClass from_class = ReplyClass::drafted, to_class = ReplyClass::drafted;  // of prepared layouts
  double rate = 0.0, other = 0.0;           // tokens a millisecond in `from` and in `to`
  double factor = 1.0, other_factor = 1.0;  // the LayoutTimes::factor each rate is scaled by
  double move_ms = 0.0;                     // the move, its solve in it
  double lost_ms = 0.0;                     // LayoutRental::lost_ms; the move's cost where it moves now
  double ahead = 0.0;                       // DecodeWeighing::ahead
  uint16_t from_room_mib = 0, to_room_mib = 0;  // DecodeLayoutRound::pass_room_mib, of prepared layouts
};
// Prepared layout `here` against the others (prepared_rates): `w.timed` noted into (*times)[here] at here's prices of
// its rounds, `w.passes` weighed beside it, then each other's rental, (*rentals)[i], at here's move there plus
// `solve_ms`.  Of those whose move pays, now or once the first output is shown, the choice is the one that gains most:
// what was lost against it and what the tokens ahead would lose, less its move.  Where none does, decoding stays and
// the choice names the fastest other.  A move made now forgets every loss: they were the layout's it leaves.  Two
// layouts or more.
LayoutChoice weigh_prepared_layouts(const std::vector<PreparedLayout>& layouts, int here, double solve_ms,
                                    const DecodeWeighing& w, const LayoutRounds& rounds,
                                    std::vector<LayoutTimes>* times, std::vector<LayoutRental>* rentals);

// The layout decoding is in and the one solved for the sessions measured, both priced for those sessions
// (price_layout_rounds), and the move from the one to the other (layout_move_ms, its solve aside).
struct SessionsQuote {
  LayoutRoundPrices current, measured;
  double move_ms = 0.0;
};
// The layout for `current` sessions against the one for `w.together`, both rated for `w.together` (layout_rate), the
// rental at the quote's move plus `solve_ms`.
LayoutChoice weigh_session_layouts(const SessionsQuote& quote, int current, double solve_ms, const DecodeWeighing& w,
                                   const LayoutRounds& rounds, LayoutRental* rental);

// What a lone decode home gives the weighing (UnifiedPlanner::weigh_decode_layouts).
struct DecodeHome {
  int budget = 0;                        // the tokens its generation may still decode
  std::function<PlanRequest()> request;  // its decode request: binding, position, runtime state; asked where needed
  std::function<LayoutRounds()> rounds;  // the load's rounds as the acceptance now is; asked once at most
  int prices_at = 0;                     // the context the installed round prices are at (exec::RoundPrices::at)
  std::vector<int> cache_layers;         // the layers the published expert cache serves
  ReplyObjective objective = {};         // the reply's
  bool first_output_shown = true;        // its first output is shown
  int given = 0;                         // the tokens it has given
};
// Decode layouts taken (UnifiedPlanner::take_decode_layouts), with what the load's lines print of them.
struct LayoutsTaken {
  // A round of the caller's solve (UnifiedPlanner::prepare_load_layouts), whichever layout is entered.
  struct SolvedRound {
    double ms = 0.0;       // UnifiedPlan::exec_ms
    uint64_t off_gpu = 0;  // bytes_off_gpu
  };
  struct Layout {
    DecodeLayoutRound round;
    std::vector<double> move_ms;      // PreparedLayout::move_ms
    PassRoomQuote pass, passed_over;  // PreparedLayout's
  };
  int entered = 0;
  std::vector<double> rates;  // tokens a millisecond by the acceptance a session starts from (one layout: none)
  std::vector<Layout> layouts;
  std::optional<SolvedRound> solved;  // of a load's layouts (none: that solve failed)
};
// What a weighing asks of its home.
struct HomeAsk {
  bool moved = false;       // publish the layout decode_round() stamps, and time the rounds from there
  bool once_shown = false;  // weigh again once the reply's first output is shown
  bool prepared = false;    // the layouts were solved again, or a solve was refused: the time that took is no round's
};
// What a weighing chose, with every number its lines print and what executing it installs.
struct DecodeHomeChoice {
  // The workload as the blocks closed at this weighing settled it.
  struct WorkloadSettled {
    // Whether the layouts are prepared again for it: none (no solve or rate reads the change), now, once the reply's
    // first output is shown, or with the layouts for the sessions moved to.
    enum class Preparation : uint8_t { none, now, once_shown, with_sessions };
    Workload was, now;
    std::array<bool, kReplyClasses> closed{};  // the classes whose block closed; of each, its rounds and passes
    std::array<double, kReplyClasses> rounds{}, passes{};
    // The rounds of a kind its drafts settled over (WorkloadCounts::kinds; 0: as many have not been decoded yet).
    std::array<double, kReplyClasses> kind_rounds{};
    // Of a closed class that weighs a pass: what the resident that saves least saves over the rounds for each pass,
    // as a multiple of its copy back.
    std::array<double, kReplyClasses> shed_margin{};
    double replies = 0.0;  // that the weight settled over (0: its block did not close, or none came)
    Preparation prepare = Preparation::none;
  };
  // The layouts prepared again, one of each a layout, in their order.
  struct LayoutsPrepared {
    std::vector<bool> kept;  // PreparedMerge::kept
    std::vector<uint16_t> room_mib;
    std::vector<ReplyClass> classes;
    int stale = -1;     // PreparedMerge::stale
    std::string error;  // why they were not: the layouts stay
  };
  DecodeWeighing weighing;                   // what was measured (no tokens: nothing weighed)
  std::optional<LayoutChoice> sessions;      // the layouts for two counts of sessions, where both were solved
  std::optional<LayoutsTaken> taken;         // the layouts prepared for the sessions moved to
  std::optional<LayoutChoice> drafters;      // the prepared layouts, where there are two or more
  std::optional<LayoutRoundPrices> install;  // a move: the entered layout's prices, the chooser's from now on
  // A move pays more once the reply's first output is shown: nothing is entered, and what was measured waits to be
  // weighed again then.
  bool once_shown = false;
  std::optional<WorkloadSettled> settled;   // where a closed block changed the workload
  std::optional<LayoutsPrepared> prepared;  // where the layouts were prepared again, or could not be
  // The layouts are prepared again once the reply's first output is shown: the solves would hold it up.
  bool prepare_once_shown = false;
  bool weighed() const { return weighing.mix.tokens > 0.0; }
  bool moved() const { return install.has_value(); }
  HomeAsk ask() const { return {moved(), once_shown || prepare_once_shown, prepared.has_value()}; }
};
// Which conversations requests come for.  A load's conversations are ranked by how recently a request came for each, 1
// the last one's, whether its state is on the device or has left it, and as many are followed as the load has sessions
// for: the next one's session goes to another conversation wherever its state is, so what parking it cost is over.
//
// A request passes the conversations of the ranks before the one it comes for, all of them where it begins a new one.
// So each conversation is counted once at each rank it reaches: come for there, or passed.  One still at rest has been
// counted at the ranks it was passed at and nowhere else; it is taken neither for one that returns nor for one that
// does not.
class ConversationReturns {
 public:
  // A request came for the conversation of rank `came_for` (0: for a new one) among the `ranked` followed.
  void arrived(int came_for, int ranked);
  // For each rank from 1 to `sessions`, the chance that a request which has passed the ranks before it comes for the
  // conversation there.
  std::vector<double> comes_for(int sessions) const;

 private:
  struct Rank {
    double reached = 0.0, came = 0.0;
  };
  std::vector<Rank> ranks_;
};
// The evidence the chances start from, in requests: one, as likely as not to begin a new conversation, else to come for
// any of those the load has sessions for alike.
inline constexpr double kPriorArrivals = 1.0;
// The weight a request's evidence keeps with each later one (that reaches its rank): about the last twenty count, so
// that a load whose clients change is followed within as many requests.
inline constexpr double kArrivalKeep = 0.95;
// The chance that the conversation of `rank` is come for before its session would have gone to another.
double return_chance(const std::vector<double>& comes_for, int rank);
// What the queue behind the requests admitted weighed (IdleStates::queued), in the mean.
struct QueueBehind {
  double requests = 0.0, weights = 0.0;
  void admitted(double queued) {
    requests = kArrivalKeep * requests + 1.0;
    weights = kArrivalKeep * weights + queued;
  }
  double mean() const { return requests > 0.0 ? weights / requests : 0.0; }
};

// What generations and the scheduler measured: the sessions decoding together and what was decoded since the last
// weighing (`timed`: of it, what generations decoded alone in one layout); and what the load's replies were, from which
// reply_estimates makes them out.
struct DecodeMeasurements {
  DecodeConcurrency concurrency;
  DecodedMix decoded, timed;
  // The prompt passes of least_pass_rows or more since the last weighing, and the rows their prompts added.
  double passes = 0.0, pass_rows = 0.0;
  // The rows a weighed pass has at the least and a pass at the most: the load's, two or more until it states them.
  int least_pass_rows = least_weighed_pass_rows(0, 0), most_pass_rows = 1 << 30;
  double generation_tokens = 0.0, generation_rounds = 0.0;  // of the generations that gave a token
  int generations = 0;                                      // how many
  double shown_tokens = 0.0;                                // the tokens given when first outputs were shown
  int shown = 0;                                            // how many were
  double begun_weight = 0.0;                                // the first output weights of the replies begun
  int begun = 0;                                            // how many
  double queued = 0.0;                                      // ReplyEstimates::queued
  ConversationReturns returns;                              // which conversations the requests admitted came for
  QueueBehind behind;                                       // and what waited behind them
  double prior_weight = 0.0;  // the first output's weight the load started from (workload_prior)
};
ReplyEstimates reply_estimates(const DecodeMeasurements& m);

// A reply's facts where it may launch a round behind the one it has in flight.
struct LaunchState {
  bool masks_every_round = false;   // GenerateRequest::grammar_reference: every round's first token is masked
  bool first_output_shown = false;  // the client has been shown the reply's first output
  bool decode_ring = false;         // the decode layout carries a dense ring (exec::PlanAllocator::decode_ring)
  ReplyObjective objective;
  double host_turn_ms = 0.0;    // among other sessions' rounds: the scheduler's turn (HostTurn::ms; 0: none timed)
  double in_step_weight = 0.0;  // ... the ms weights of the other sessions whose rounds go out in step with it
  RoundQuote behind;            // the round it would launch behind
  bool drafter_runs = false;    // ... a drafter drafts it
  RoundQuote lookup;            // the lookup round that may be due once the round ahead is read
  double lookup_chance = 0.0;   // the chance it is
  double ahead_shows = 0.0;     // the chance the round ahead shows the first output (FirstOutputWait::shown_by)
  double ahead_ends = 0.0;      // the chance it gives the reply's last token (its length)
};
// What launching behind a round was measured to do (UnifiedPlanner::in_flight_times).
struct InFlightTimes {
  double turn_ms = 0.0;     // the host's time from a read to the next launch (0: none timed)
  double late_share = 0.0;  // how long the launch held back the read of the round ahead, past that round's end, as a
                            // share of the launched round's price
  // The turn of a reply whose rounds go out among other sessions': the scheduler's (HostTurn::ms), where it timed one.
  double turn_among(double scheduler_ms) const { return scheduler_ms > 0.0 ? scheduler_ms : turn_ms; }
};
// The late share before a launch is timed.  A round's launch on a layout with a dense ring keeps pace with the
// device's progress through the round ahead, so that one is read only once the round behind has been issued, a round
// late; elsewhere a launch queues its round and returns.
inline constexpr double kRingLateShare = 1.0;
inline constexpr double kQueuedLateShare = 0.0;
// The weight a measurement of InFlightTimes keeps of what it held: about its last ten samples.
inline constexpr double kInFlightKeep = 0.9;
// How many of a reply's rounds may be in flight, and what the second does to the reply (ms; its cost by the
// objective): it goes out only below 0, so a tie holds it back.
struct InFlightChoice {
  int limit = 1;
  double gain_ms = 0.0;   // the host's turn between the two rounds, the device busy through it
  double late_ms = 0.0;   // the round ahead read later
  double loss_ms = 0.0;   // where a lookup round is due and faster: how long the round behind puts it off, less what
                          // its tokens would take in lookup rounds
  double waste_ms = 0.0;  // the round behind read past the reply's end, by the chance the round ahead ends it
  double first_ms = 0.0, whole_ms = 0.0;  // the first output's time and the reply's
  double cost_ms = 0.0;                   // less what the sessions in step gain
};
// One round where every round's first token is masked: the mask is of the tokens before it.  Else the round behind is
// priced: the host's turn hidden, against the read of the round ahead held back, a lookup round put off and a round
// past the reply's end.  A lookup round goes out with none in flight, after a turn of its own: where one is due no turn
// is hidden, and the round behind holds it back for its own time, or the turn's where that is longer.  Before the first
// output the late read counts where the round ahead shows it, the rest where it does not.  Among other sessions a
// round held back holds back theirs, which go out in step, by the turn.
InFlightChoice in_flight_choice(const LaunchState& at, const InFlightTimes& times);

// What a conversation at rest costs to leave the device and come back: its state's way out, which the admission waits
// for, and when its next request comes the way back and the rows of it computed again.
struct StateRoundTrip {
  double save_ms = 0.0, load_ms = 0.0, recompute_ms = 0.0;
  int rank = 2;  // among the conversations (ConversationReturns) once the request beside it is admitted, which is 1
};
// What a conversation of `rank` kept on the device costs the requests after this one, by the objective: `saves_ms` each
// while it stays, and its way out (`out_ms`) where its session goes to another.  Each later request may park it instead,
// for the way out and, by the chance that it returns, the way back (`back_ms`).
double keeping_ms(const std::vector<double>& comes_for, int rank, double saves_ms, double out_ms, double back_ms);

// What prompt rows take in passes on a decode layout whose missing weights each pass reads.
struct PromptPrice {
  double pass_ms = 0.0;  // a pass of one row (0: not priced)
  double row_ms = 0.0;   // each further row of it
  int pass_rows = 1;     // the most a pass takes
  bool priced() const { return pass_ms > 0.0; }
  double ms(int rows) const;
};
// A request admitted beside conversations at rest.
struct IdleStates {
  bool holds_layers = true;    // its decode layout holds every layer (Engine::KvForecast::holds_layers)
  int sessions = 1;            // the conversations the load has sessions for
  int reply_tokens = 0;        // the most its reply may decode
  double round_ms = 0.0;       // a decode round of its reply
  PromptPrice prompt = {};     // its prompt's passes
  ReplyObjective objective = {};
  double queued = 0.0;         // the other queued requests, queued_weight each
};
// The same request with some of them parked: its round and its prompt's passes then, the rows they compute, and those
// they do not because the session it takes over holds them (with none parked they compute both).
struct IdleStateQuote {
  double round_ms = 0.0;
  PromptPrice prompt = {};
  int prompt_rows = 0, shared_rows = 0;
};
// The rounds a reply gains by the parked states' room: those the load's replies take, within the tokens it may decode;
// and of them those before its first output.
struct ReplyRounds {
  double all = 0.0, unshown = 0.0;
};
ReplyRounds reply_rounds(const ReplyEstimates& e, int reply_tokens);
// What parking them saves, by the objective: this request, and each later one beside which they would have stayed.
struct ParkingGain {
  double now_ms = 0.0, later_ms = 0.0;
};
// The reply's rounds are faster by the weights that take the parked states' room, and so are its prompt's passes, which
// do not compute the shared rows either.  The passes, and the rounds until its first output, count at that output's
// weight too.  A later request is taken to be as this one, but at the replies' mean rounds and weight and sharing no
// rows.
ParkingGain parking_gain(const IdleStates& idle, const IdleStateQuote& without, const ReplyEstimates& replies);

// How many conversations at rest leave for a request, what that saves it (`saved_ms`) and the requests after it
// (`later_ms`), and what their way out and back costs.  Where none leaves, the option that came nearest.
struct IdleParking {
  size_t park = 0;
  double saved_ms = 0.0, later_ms = 0.0, cost_ms = 0.0;
};
// The weights of a round trip's two ways: the way out holds up the first output of the request it is made for
// (`now`: its own and the queue's); the way out of a later request, and every way back, those of a later one (`later`).
struct ParkingWeights {
  double now = 1.0, later = 1.0;
};
// The number of `trips`, the least recently used first, that pays the most beyond its cost, among those that save this
// request anything.  gain(n): with the first n gone (nullopt: not known); each of them is taken to give a like part of
// what the room of all n saves.
template <typename Gain>
IdleParking conversations_to_park(const std::vector<StateRoundTrip>& trips, const std::vector<double>& comes_for,
                                  const ParkingWeights& weights, Gain&& gain) {
  const auto out_ms = [&](const StateRoundTrip& t) { return weights.later * t.save_ms; };
  const auto back_ms = [&](const StateRoundTrip& t) { return weights.later * (t.load_ms + t.recompute_ms); };
  const auto kept_ms = [&](const StateRoundTrip& t, double saves_ms) {
    return keeping_ms(comes_for, t.rank, saves_ms, out_ms(t), back_ms(t));
  };
  std::vector<double> cost_ms;
  for (const StateRoundTrip& t : trips)
    cost_ms.push_back(weights.now * t.save_ms + return_chance(comes_for, t.rank) * back_ms(t));
  IdleParking best;
  double best_ms = -std::numeric_limits<double>::infinity();
  for (size_t n = trips.size(); n > 0; --n) {
    const std::optional<ParkingGain> g = gain(n);
    if (!g) continue;
    // Fewer of them save no more.
    if (g->now_ms <= 0.0) break;
    IdleParking of{.park = n, .saved_ms = g->now_ms};
    double fewer_ms = 0.0, most_fewer_ms = 0.0;  // the most fewer than n can pay past now_ms: each saving all n do
    for (size_t i = 0; i < n; ++i) {
      of.later_ms += kept_ms(trips[i], g->later_ms / double(n));
      of.cost_ms += cost_ms[i];
      if (i + 1 < n) most_fewer_ms = std::max(most_fewer_ms, fewer_ms += kept_ms(trips[i], g->later_ms) - cost_ms[i]);
    }
    if (const double pays = of.saved_ms + of.later_ms - of.cost_ms; pays > best_ms) best = of, best_ms = pays;
    if (g->now_ms + most_fewer_ms <= std::max(best_ms, 0.0)) break;
  }
  if (!(best_ms > 0.0)) best.park = 0;
  return best;
}
// UnifiedPlanner::idle_states_to_park's choice, with what its log line prints.
struct IdleChoice {
  IdleParking parking;
  size_t at_rest = 0;         // the conversations weighed
  ReplyRounds rounds;         // reply_rounds
  ParkingWeights weights;
  double return_chance = 0.0;  // of the first to leave
};

// Whether a checkpoint is worth a snapshot in host memory (SnapshotStore): what restoring it saves, recomputing its
// tokens, against what it costs, copying it to host memory and back, priced at the rates the device measured
// (snapshot_worth).
//
// A checkpoint of this many tokens or more is worth its snapshot on any device: restoring it skips at least one whole
// prompt pass of the engine's default width (min(256, context) rows), which a snapshot is kept to skip.  Below it only
// the device's measured rates keep one (snapshot_worth), never a guess.
inline constexpr size_t kSnapshotFloorTokens = 256;

// The rates a snapshot below the floor is priced at.  Unpriced (all 0) where any was never measured: a backend of
// fixed rates (cpu_ref's are priors), or a device whose prompt passes calibration has not observed yet (the GEMM rate
// is seeded from the memory's until then).
struct SnapshotRates {
  double save_bytes_per_ms = 0.0;       // device to pinned host memory
  double load_bytes_per_ms = 0.0;       // pinned host memory to device
  double recompute_flops_per_ms = 0.0;  // a prompt pass's GEMM rate at its width
  bool priced() const { return save_bytes_per_ms > 0.0 && load_bytes_per_ms > 0.0 && recompute_flops_per_ms > 0.0; }
};

// `speeds`' rates for snapshots, of prompt passes of `pass_rows` rows, as the planner prices a layout with them: seeds
// where nothing was measured yet.  The caller holds what guards `speeds` against online calibration
// (Engine::resource_plan_mu()).
inline SnapshotRates planned_snapshot_rates(const HardwareSpeeds& speeds, int pass_rows) {
  SnapshotRates r;
  if (speeds.is_cpu_backend) return r;
  r.save_bytes_per_ms = speeds.pcie_d2h_bytes_per_ms;
  r.load_bytes_per_ms = speeds.pcie_h2d_bytes_per_ms;
  r.recompute_flops_per_ms = speeds.effective_flops_per_ms(std::max(pass_rows, 1));
  return r;
}

// Those rates where the device measured each of them, else none.
inline SnapshotRates measured_snapshot_rates(const HardwareSpeeds& speeds, int pass_rows) {
  auto measured = [&speeds](SpeedParam p) {
    return speeds.param_stamps[size_t(p)].source != ParamProvenance::kPrior;
  };
  return measured(SpeedParam::pcie_d2h) && measured(SpeedParam::pcie_h2d) &&
                 measured(SpeedParam::gpu_compute)
             ? planned_snapshot_rates(speeds, pass_rows)
             : SnapshotRates{};
}

// Whether a checkpoint of `tokens` tokens is worth its snapshot of `bytes`, recomputing its tokens taking
// `recompute_flops`: at the floor or past it always; below it where `rates` are measured and the snapshot's copy out
// and back costs less than recomputing the tokens in a pass that runs anyway (its GEMMs alone: the pass's weight
// reads and launches are paid either way, so a snapshot is never kept on a price that flatters it).
inline bool snapshot_worth(size_t tokens, double recompute_flops, uint64_t bytes, const SnapshotRates& rates) {
  if (tokens >= kSnapshotFloorTokens) return true;
  if (tokens == 0 || !rates.priced() || !(recompute_flops > 0.0)) return false;
  const double copy_ms = double(bytes) / rates.save_bytes_per_ms + double(bytes) / rates.load_bytes_per_ms;
  return recompute_flops / rates.recompute_flops_per_ms > copy_ms;
}

// ---- Rounds of several sessions
//
// Each running session has a small set of candidate rounds (its chooser's): its preferred solo choice plus other
// batchable widths (plain, the drafter's other widths, narrower lookup widths; behind lookup rounds the controller's
// rounds, none of them preferred; for a session that prefers plain decoding at its own prices, its drafter's narrowest
// round).  A shared batch reads the target's weights once for all of its rows (at most FLYX_MAX_ROWS), and sessions
// sharing a drafter also share its weight reads in lockstep/grouped batches.  BatchCostModel estimates a batch's cost
// from the round and lookup timings calibrated at load; plan_batches() compares unconstrained First-Fit Decreasing
// packing against 1-batch joint width allocation maximizing proportional fairness, the geometric mean of every
// session's expected tokens per millisecond, (prod E_i)^(1/m) / T_total: it equals E/T for solo and homogeneous
// batches while preventing high-acceptance sessions from starving slower peers in heterogeneous batches.
//
// A lookup round takes only the rows the other sessions' rounds leave.  Whether a session has one to take is its
// chooser's word (it offers lookup rounds only where one is due); a session whose candidates hold lookup rounds and
// others is planned by the others first, the one batch without lookup rounds, then its lookup round stands in for its
// planned round where the batch's rows hold it beside the others' rounds as planned (no session gives a row up for it)
// and the batch is the better one at its price with the host's turn (plan_batches' turn_ms: a lookup round goes out
// only with none of its session's in flight, so the batch that holds it waits for the round ahead to be read).  A
// lookup round goes out in the sessions' one batch or not at all: never in a batch of its own beside the batch.
// (Where one batch holds the sessions' narrowest rounds, so for up to FLYX_MAX_ROWS sessions: else there is no one
// batch, and each session runs its preferred round, a lookup round among them.)

// A round a session may run next, as the batches weigh it: the fields of its chooser's candidate they read.
struct BatchOption {
  bool lookup = false;           // its drafts are looked up: no drafter runs
  int width = 0;                 // the drafts it verifies: width + 1 rows
  int drafter = -1;              // the drafter that drafts them (-1: none, or looked up)
  double expected_tokens = 1.0;  // the tokens it is expected to give
  double solo_ms = 1.0;          // its measured time alone (ms)
  bool batchable = true;         // false: it runs alone (a tree, relaxed acceptance)
  bool preferred = false;        // the session's round alone
};

// A batch's time (ms): target_ms(rows), each session's own work past the first, shared_draft_ms of its rounds.  Built
// from the engine's round and lookup timings; its caller keeps it and builds it again when they change.
class BatchCostModel {
 public:
  // Marginal fraction of a session's solo draft cost paid by additional sessions sharing the same drafter
  // in a batch: lockstep MTP and grouped DFlash2 read drafter weights and the 1-bit draft head once across
  // concurrent sessions, leaving per-session mixer/attention/table overhead beyond the widest member.
  static constexpr double kSharedDraftShare = 0.15;
  // Each session past the first in a batch runs its own mixers (attention, gated delta nets, its commit): this share
  // of a round of one row.
  static constexpr double kExtraSessionShare = 0.10;
  // Where the timings leave the target's time a row open, each a share of a round's time: with one knot, a row is
  // kTargetRowShare of what a drafted round takes over the knot per draft (the rest is drafting), the least over the
  // drafted rounds; with none slower, kPriorRowSlope of the knot; never more than kMostRowSlope of it.  With no knot,
  // kPriorRowSlope of the fastest round a row.
  static constexpr double kTargetRowShare = 0.5;
  static constexpr double kPriorRowSlope = 0.05;
  static constexpr double kMostRowSlope = 0.15;

  // Builds the cost model from the engine's calibrated round and lookup timings.
  void build(const std::vector<int>& widths, const std::vector<int>& drafters, const std::vector<double>& round_ms,
             const std::vector<int>& lookup_widths, const std::vector<double>& lookup_ms);

  // Target-only verification time (ms) for `rows` rows (1..FLYX_MAX_ROWS),
  // piecewise-linearly interpolated from the calibrated plain and lookup timings.
  double target_ms(int rows) const;
  // Total shared-batch time (ms) for `n_sessions` sharing `rows` rows plus their `draft_ms`:
  // includes per-session mixer/state overhead beyond the single session already in target_ms().
  double batch_ms(int rows, int n_sessions, double draft_ms) const;
  // Marginal drafting time (ms) of `option` beyond target verification.
  double draft_ms(const BatchOption& option) const;
  // Total drafting time (ms) of a batch whose members may share drafters:
  // for each drafter d >= 0 present, max_d + kSharedDraftShare * (sum_d - max_d).
  double shared_draft_ms(const std::vector<const BatchOption*>& options) const;

 private:
  struct Knot {
    int rows = 1;
    double ms = 1.0;
  };
  std::vector<Knot> knots_;
};

// The host's turn between launches of several sessions' rounds (UnifiedPlanner::plan_batches' turn_ms): what the
// device waits from a round's end to the next launch where that launch goes out with no round in flight behind it.  Two
// moving averages: the host's own part (from the first round read since the last launch to such a launch) and the
// scheduler's sleep between two looks at the device while it only waits, of which a round's end is seen half on
// average.
class HostTurn {
 public:
  static constexpr double kKeep = 0.9;          // a moving average's weight of what it held
  static constexpr double kTake = 0.1;          // and of a new value (0.1 itself: 1 - kKeep rounds below it)
  static constexpr double kSeenInSleep = 0.5;   // the part of a sleep a round's end waits to be seen, on average
  // The scheduler slept `ms` between two looks at the device.
  void slept(double ms) { sleep_ms_ = average(sleep_ms_, ms); }
  // A round was read at now_ms (the first since the last launch starts the host's part).
  void read(double now_ms) {
    if (first_read_ms_ == 0) first_read_ms_ = now_ms;
  }
  // A session runs alone: it times its own turn (UnifiedPlanner::note_host_turn).
  void forget_read() { first_read_ms_ = 0; }
  // Rounds launched at now_ms; alone: none in flight behind them.  A wait of `longest_ms` or more is no turn (the
  // sessions paused).
  void launched(double now_ms, bool alone, double longest_ms);
  double ms() const { return host_ms_ + kSeenInSleep * sleep_ms_; }
  // Whether a turn's host part has been timed: until then ms() is the sleep's part alone.
  bool timed() const { return host_ms_ > 0; }

 private:
  static double average(double held, double x) { return held > 0 ? kKeep * held + kTake * x : x; }
  double host_ms_ = 0, sleep_ms_ = 0;
  double first_read_ms_ = 0;  // 0: no round read since the last launch
};

struct ScheduledRound {
  size_t session = 0;  // index into plan_batches' sessions
  size_t option = 0;   // index into that session's options
  // The rows a lookup round of this session's would have in its batch (its chooser's room): FLYX_MAX_ROWS less the
  // other rounds' rows; FLYX_MAX_WIDE_ROWS (any) where the round goes out alone.
  int room = FLYX_MAX_WIDE_ROWS;
};

struct ScheduledBatch {
  std::vector<ScheduledRound> items;
};

// A turn of the host's steps beside the rounds in flight (the next conversation's session got a step at a time while
// the device runs the replies' rounds), on the caller's clock (ms).
struct HostStepsAt {
  double begun_ms = 0.0;           // the turn begins
  double last_turn_ms = 0.0;       // the last turn began (0: none yet in this run of replies)
  bool every_reply_begun = false;  // every running reply in its rounds, a round in flight, its first output shown
};
struct HostSteps {  // the caller's, for one turn
  double begun_ms = 0.0;  // the turn began
  double round_ms = 0.0;  // the time between the last two turns: the next round is due that long after begun_ms
  double at_ms = 0.0;     // the last step ended (begun_ms before the first)
  double step_ms = 0.0;   // the last step's time
  bool another = false;   // the next step runs
};

// Decode layout `from` walked again for another session's manifest `target` (its request `target_req`): each object
// takes the decision `from` made for the object of its kind, owner and part (the session's objects named as the
// target session's, every decision then following its stable key: project_pass_walk_plan), and the walk, its pageable
// stage, key sets and layout hash are the target's; its layers and round prices stay `from`'s, every weight being
// where `from` put it, or where the rounds since took it: an expert that changed places with another of its layer has
// that one's decision (state.prev_decode_resident_keys: the residents as they are).  Refused (ok false, error) where a
// weight is in one manifest and not the other, `from` names a weight in its session's scope, or carries a decode dense
// ring.  Pure: the caller checks the walk against its budgets.
UnifiedPlan decode_layout_for_session(const UnifiedPlan& from,
                                      std::shared_ptr<const interfaces::ResourceManifest> target,
                                      const interfaces::ManifestRequest& target_req, const RuntimeStateSnapshot& state);

// The routes a layout's decode rounds counted.  Cumulative since the last ingest.  A different session mix or placement
// starts a new observation.
struct DecodeRoutes {
  RouterHits hits;
  int rounds = 0;
  uint64_t generation_epoch = 0, layout_epoch = 0;
  double validated_ms = 0.0;  // savings through this cutoff, discarded with its counters

  RouterHits since(const DecodeRoutes& prefix) const;
};

// Price a proposed exchange on routes observed after choosing its experts.
struct RebalanceEval {
  int added_experts = 0;
  int evicted_experts = 0;
  uint64_t added_bytes = 0;
  uint64_t evicted_bytes = 0;
  double transfer_ms = 0.0;         // modeled transfers and mappings for this particular exchange
  double swap_cost_ms = 0.0;        // full cost including plan, bind and graph recapture
  double validated_ms = 0.0;        // cumulative savings on disjoint observations since the last swap
  double saving_per_round_ms = 0.0; // estimated cold-expert ms saved per round on held-out routes
  double cur_hit_rate = 0.0;
  double new_hit_rate = 0.0;
  bool worth_swapping = false;
};

// evaluate_mid_decode_rebalance's bars.  A move is worth making where it brings in kRebalanceLeastExperts experts or
// more, saves more than kRebalanceLeastSavingMs ms a round and, where the rounds left are bounded, saves over them
// kRebalanceRoundsLeftMoves times what it costs.
inline constexpr int kRebalanceLeastExperts = 8;
inline constexpr double kRebalanceLeastSavingMs = 0.05;
inline constexpr double kRebalanceRoundsLeftMoves = 1.5;

RebalanceEval evaluate_mid_decode_rebalance(
    const std::vector<LayerResidency2D>& cur_layers, const UnifiedPlan& cand_plan,
    const RouterHits& held_out, const HardwareSpeeds& speeds, const KeySet& pageable_keys,
    int64_t active_ctx,
    const EstimateWorkForStepFn& estimate_step_work, double elapsed_rounds, double remaining_rounds_cap,
    double publish_overhead_ms = 0.0, double previous_savings_ms = 0.0,
    // Physical layers whose rounds bring in the experts they route to (a live expert cache): not priced.
    const std::vector<int>& cache_layers = {});

// The mid-decode heat check of a reply decoding alone, in its tokens: the first after kFirstHeatCheckTokens, each next
// kHeatCheckSpacingFifths fifths of the tokens so far later, kHeatCheckLeastTokens to kHeatCheckMostTokens; none with
// fewer than kLeastRebalanceTokens of its limit left.
inline constexpr int kFirstHeatCheckTokens = 96;
inline constexpr int kHeatCheckSpacingFifths = 2;
inline constexpr int kHeatCheckLeastTokens = 64, kHeatCheckMostTokens = 256;
inline constexpr int kLeastRebalanceTokens = 64;
// The tokens the check after one at `emitted` tokens waits for.
int next_heat_check_tokens(int emitted);
// Whether a reply of at most `max_new` tokens (<= 0: no limit) has enough left at `emitted` for a move to pay.
bool rebalance_may_pay(int64_t max_new, int64_t emitted);
// The most rounds it has left, at the tokens a round its `rounds` gave so far (one at least); 0: no limit.
double rebalance_rounds_left(int64_t max_new, int64_t emitted, int rounds);
// A reply's own: the routes its last check read, the transfer a move it chose was priced at until the move's publish is
// observed, and the tokens its next check waits for.  A bind clears the routes and the transfer.  A replan clears the
// routes, and the transfer where the routes' epochs no longer hold; otherwise the publish is observed against the
// transfer, which is then cleared.  Neither moves the next check's tokens.
struct HeatCheckLedger {
  DecodeRoutes routes;
  std::optional<double> pending_transfer_ms;
  int next_check_tokens = kFirstHeatCheckTokens;
};
// A reply at a round's end.
struct HeatCheckAt {
  int emitted = 0, max_new = 0, rounds = 0;  // max_new <= 0: no limit
  bool batched = false, replan_due = false;
};
// What a check reads of the bound decode layout, gathered by its caller under the resource plan lock before the routes
// are sampled (sampling writes none of it).  The callables read, build or sample; none weighs.
struct HeatCheckSource {
  bool cache_takes_every_miss = false;  // every layer short of experts has a live expert cache
  bool keeps_every_expert = false;      // every expert is on the device
  bool decode_bound = false;            // a decode layout is bound; false: nothing below is given but sample_routes
  const HardwareSpeeds* speeds = nullptr;
  const ExpertHeatTable* heat = nullptr;
  std::vector<int> cache_layers;     // the physical layers with a live expert cache
  double publish_overhead_ms = 0.0;  // what a publish costs past its copies, as measured
  EstimateWorkForStepFn estimate_step_work;
  int64_t post_ctx = 0;                                   // the decode round's context after it
  std::function<DecodeRoutes(int rounds)> sample_routes;  // the routes after `rounds` rounds ({}: none read)
  std::function<PlanRequest()> request;                   // the decode round's request, its runtime state in it
};
// A check's choice, with what its log line prints.
struct HeatCheckChoice {
  RebalanceEval eval;           // {}: stopped before a move was quoted
  double elapsed_rounds = 0.0;  // the rounds the routes priced on span
  double rounds_left = 0.0;     // rebalance_rounds_left
};

// Decode layout `plan` against the layout of the same expert counts a layer whose experts are those `heat` ranks first,
// priced on the heat's own shares (evaluate_mid_decode_rebalance): saving_per_round_ms is what a round on `plan` costs
// more, swap_cost_ms what moving to that layout costs.  The layers `plan` gives the expert cache
// (UnifiedPlan::expert_cache_layers) are not priced: their rounds bring in the experts they route to.
RebalanceEval heat_layout_gap(const UnifiedPlan& plan, const ExpertHeatTable& heat, const HardwareSpeeds& speeds,
                              const KeySet& pageable_keys, int64_t active_ctx,
                              const EstimateWorkForStepFn& estimate_step_work, double publish_overhead_ms);

// A decode layout kept for a heat that moved past the one it was solved for (UnifiedPlanner::keep_decode_layout), and
// what keeping it costs: each round on it pays rate_ms against the layout of the heat as it now is (heat_layout_gap,
// past the layout's own heat_gap_ms), and that layout would cost swap_ms to move to.  Rent at an earlier rate is in
// paid_ms.  A ski rental across prompts: the layout is kept while the rent stays below one move, then the next prompt
// solves and publishes its own layout and the decode layout of the heat after it.
struct KeptDecodeRent {
  uint64_t layout_hash = 0;  // 0: no layout kept
  double rate_ms = 0.0;
  double swap_ms = 0.0;
  double paid_ms = 0.0;
  uint64_t rounds = 0;  // rounds on it at rate_ms
  double owed_ms() const { return paid_ms + rate_ms * double(rounds); }
  bool due() const { return layout_hash != 0 && swap_ms > 0.0 && owed_ms() >= swap_ms; }
};

// A prompt pass on the bound decode layout where that layout keeps expert groups in pageable host RAM: the pass
// stages, layer by layer, only the groups its rows route to (the backend's pageable expert stage, as the decode rounds
// do), each layer waiting for its router's ids before its copies.  The prompt's own layout streams every pageable group
// through its arena instead, and publishes twice (its layout, then the decode layout back); a session the bound layout
// was not walked for publishes once first, its own K/V and state objects onto it.  The choice is priced by
// price_bound_pass_stage: the copies at one rate on both sides (a pageable group goes through pinned bounce memory
// either way), the routed side with a wait a layer, the other with its two publishes.  The compute is the same on both
// (the bound layout's GEMMs read the bytes the solved layout's would); what it leaves out is the overlap the streamed
// copies get beside the compute, which a short prompt's pass, the only one a bound layout takes, has little of.

// What one publish of a prompt's own layout costs past its copies, from the times solving that layout and the decode
// layout it returns to took, each from nothing (what the two publishes solve): half their median, so that one solve
// slowed or sped by what else runs does not decide it.  0 without a time.
inline double publish_from_solves_ms(std::vector<double> solves_ms) {
  if (solves_ms.empty()) return 0.0;
  const auto mid = solves_ms.begin() + std::ptrdiff_t(solves_ms.size() / 2);
  std::nth_element(solves_ms.begin(), mid, solves_ms.end());
  return std::max(0.0, *mid) / 2.0;
}

// One expert group the bound layout keeps in pageable host RAM: its layer, its bytes, the share of the layer's routed
// pairs its experts take (the expert heat's), and the layer's routed experts a row (<= 0: unknown, priced as routed).
struct PageableGroupRoute {
  int layer = -1;
  uint64_t bytes = 0;
  double share = 0.0;
  int top_k = 0;
};

struct BoundPassStagePrice {
  uint64_t all_bytes = 0;      // every pageable group: what the prompt's own layout streams
  double routed_bytes = 0.0;   // the bytes of the groups a pass of `rows` rows is expected to route to
  int layers = 0;              // the layers holding a pageable group: a wait for the router each
  double routed_ms = 0.0;      // the bound pass: its waits, the routed groups' copies and a joining publish
  double own_layout_ms = 0.0;  // the prompt's own layout: every group's copies and its two publishes
  bool pays() const { return layers > 0 && routed_ms < own_layout_ms; }
};

// `copy_bytes_per_ms`: pageable host memory to the device; `wait_ms`: a layer's wait for its router (the ids back to
// the host and the launches after it); `publish_ms`: what a publish costs past its copies (exec::PublishOverhead);
// `bound_publishes`: the publishes the bound side pays first (one where the session's objects join the layout).
inline BoundPassStagePrice price_bound_pass_stage(std::span<const PageableGroupRoute> groups, int rows,
                                                  double copy_bytes_per_ms, double wait_ms, double publish_ms,
                                                  int bound_publishes = 0) {
  BoundPassStagePrice p;
  if (groups.empty() || rows <= 0 || !(copy_bytes_per_ms > 0.0)) return p;
  std::set<int> layers;
  for (const PageableGroupRoute& g : groups) {
    p.all_bytes += g.bytes;
    p.routed_bytes += group_touch_probability(g.share, g.top_k, rows) * double(g.bytes);
    layers.insert(g.layer);
  }
  p.layers = int(layers.size());
  p.routed_ms = double(p.layers) * std::max(wait_ms, 0.0) + p.routed_bytes / copy_bytes_per_ms +
                double(std::max(bound_publishes, 0)) * std::max(publish_ms, 0.0);
  p.own_layout_ms = double(p.all_bytes) / copy_bytes_per_ms + 2.0 * std::max(publish_ms, 0.0);
  return p;
}

// What a decoded token costs on a decode layout whose round plans cost `round_ms` each and give `round_tokens` tokens
// each (plain decoding's round one; a drafter's chain the tokens its acceptance expects; 0: a round not rated): the
// speculation chooser runs the round that gives the most tokens a millisecond, `round` (-1, and 0 ms: none rated).
struct DecodedTokenPrice {
  double ms = 0.0;
  int round = -1;
};
inline DecodedTokenPrice decoded_token_price(std::span<const double> round_ms, std::span<const double> round_tokens) {
  DecodedTokenPrice p;
  double best = 0.0;
  for (size_t i = 0; i < round_ms.size() && i < round_tokens.size(); ++i) {
    if (!(round_ms[i] > 0.0) || !(round_tokens[i] > 0.0) || round_tokens[i] / round_ms[i] <= best) continue;
    best = round_tokens[i] / round_ms[i];
    p = {round_ms[i] / round_tokens[i], int(i)};
  }
  return p;
}
// The tokens each of `rounds.plans` gives, as decoded_token_price takes them (LayoutRoundPlan::tokens; a tree is not
// rated: 0); none where no plan drafts.
std::vector<double> layout_round_tokens(const LayoutRounds& rounds);
// What a decoded token costs on `layout`.  Where no round plan drafts, the round the solve prices (exec_ms).  A
// drafter's rounds run at the width the speculation chooser picks and give more than a token each, where the solve
// prices one round at the expected width (WorkBatch::round_width's verify rows and draft steps): the round plans priced
// as the chooser starts from them (price_layout_rounds at `context` tokens) over layout_round_tokens
// (decoded_token_price).  On the layout's residents, without the expert cache: a cache layer without heat is priced
// blind to how many experts it holds (cache_serves), and what the room for prompt passes costs is the residents it
// takes.
DecodedTokenPrice layout_token_price(const LayoutRounds& rounds, const UnifiedPlan& layout, int context);

// The mapping a prompt's own layout does that a pass on the bound layout does not: the granules its walk needs past
// the decode layout's (`own_device_need` and `decode_device_need`, walk_device_need), mapped and made accessible for
// the pass and unmapped by the publish back, at `cycle_ms_per_granule` the three.  What the decode layout's arena
// already maps the pass reuses; the bound pass's room stays mapped in its session.
inline double own_layout_vmm_ms(uint64_t own_device_need, uint64_t decode_device_need, uint64_t granule_bytes,
                                double cycle_ms_per_granule) {
  if (granule_bytes == 0 || own_device_need <= decode_device_need) return 0.0;
  const uint64_t past = own_device_need - decode_device_need;
  return double(past / granule_bytes + (past % granule_bytes != 0)) * std::max(0.0, cycle_ms_per_granule);
}

// What a prompt's own layout costs past its publishes and the copies its pass streams (bound_pass_saving_ms), neither
// of which a pass on the bound layout pays: the granules it maps past the decode layout's (own_layout_vmm_ms), and the
// weights its publish back moves into the decode layout, as the planner prices that layout's move to decode
// (UnifiedPlan::move_to_decode_ms).  Its move in is priced from the weights bound at the time (move_in_ms), which a
// load pricing its room has not bound yet: left out.
struct OwnLayoutExtras {
  double maps_ms = 0.0;
  double move_back_ms = 0.0;
  double unmaps_ms = 0.0;  // of maps_ms, the unmapping, which the publish back does
  double ms() const { return std::max(0.0, maps_ms) + std::max(0.0, move_back_ms); }
};
// Of what a prompt's own layout costs, what comes once its reply's first token is out: the publish back (`publish_ms`),
// the round graphs that drops, its move and its unmapping.
inline double after_first_token_ms(double publish_ms, const OwnLayoutExtras& e) {
  return std::max(publish_ms, 0.0) + kLayoutGraphRecaptureMs + std::max(0.0, e.move_back_ms) +
         std::max(0.0, e.unmaps_ms);
}

// How wide a prompt pass every session keeps room for on its bound decode layout (flyx_seq_layout::bound_pass_rows):
// a width, what keeping it costs decoding and what a prompt of that many rows saves running on that layout.
struct BoundPassWidthQuote {
  int rows = 0;
  uint64_t device_bytes = 0;  // the sessions' bytes past those of sessions that keep none
  double token_ms = 0.0;      // a decoded token on the layout solved with that much less device memory
  // A prompt of `rows` rows on that layout against its own: the pageable groups its own layout streams and its two
  // publishes against the routed groups staged (BoundPassStagePrice), and what else its own layout costs
  // (OwnLayoutExtras: its maps past the decode layout's and its move back).  nullopt: that layout does not serve such
  // a pass (or no layout was solved without the bytes).
  std::optional<double> saved_ms;
  double publish_ms = 0.0;      // a publish past its copies (0: not timed)
  OwnLayoutExtras extras = {};  // what else its prompt's own layout costs
  // Its room narrows the passes of a prompt that fills the served context: not kept, whatever it saves.
  bool narrows_prompt = false;
  // Of saved_ms, how much sooner the prompting reply's first token comes; below 0, how much later.
  double before_first_token_ms() const {
    return saved_ms ? *saved_ms - after_first_token_ms(publish_ms, extras) : 0.0;
  }
};

// The widest width whose prompt saves more, by the objective, than the room it keeps costs: a millisecond saved before
// the prompting reply's first token weighs 1 + first_output_weight, one after it 1, and the room costs `tokens` decoded
// tokens (kPriorPassTokens) of what the bytes add to a token on the layout that keeps none (`base_token_ms`).
// Bytes the layout leaves unused cost nothing (BoundPassSessionPromise keeps a width from those its full-context
// sessions hold); 0: no width pays.
inline int choose_bound_pass_rows(std::span<const BoundPassWidthQuote> quotes, double base_token_ms, int tokens,
                                  double first_output_weight) {
  int best = 0;
  for (const BoundPassWidthQuote& q : quotes) {
    if (!q.saved_ms || q.narrows_prompt || q.rows <= best) continue;
    const double cost = double(std::max(tokens, 0)) * std::max(0.0, q.token_ms - base_token_ms);
    if (*q.saved_ms + first_output_weight * q.before_first_token_ms() > cost) best = q.rows;
  }
  return best;
}

// Whether a prompt of `rows` rows runs narrower passes (or, layer by layer, narrower sub-batches) in `with` than in
// `without`.  Compared as widths: the planner's prices of two widths lie within its error of each other.
inline bool narrower_prompt_passes(const HandPlanShape& with, const HandPlanShape& without, int rows) {
  const auto width = [](int part, int whole) { return part > 0 && part < whole ? part : whole; };
  const int with_pass = width(with.pass_rows, rows), without_pass = width(without.pass_rows, rows);
  if (with_pass != without_pass) return with_pass < without_pass;
  constexpr auto by_layer = interfaces::ManifestOrder::layer_by_layer;
  return with.order == by_layer && without.order == by_layer &&
         width(with.sub_rows, with_pass) < width(without.sub_rows, without_pass);
}

// The width kept: choose_bound_pass_rows' choice, checked at the end of the served context too, where the K/V has taken
// the bytes the layout leaves unused at the start.  Quote i's decoded token costs the dearer of the two positions
// (`token_extra_ms(i)`: what its room adds to one at the end), and one whose room narrows the passes of a prompt that
// fills the context (`narrows_prompt(i)`) is dropped.  Only the widths chosen on the way are priced there.
template <class TokenExtraMs, class NarrowsPrompt>
int settle_bound_pass_rows(std::vector<BoundPassWidthQuote>& quotes, double base_token_ms, int tokens,
                           double first_output_weight, TokenExtraMs token_extra_ms, NarrowsPrompt narrows_prompt) {
  const auto choose = [&] { return choose_bound_pass_rows(quotes, base_token_ms, tokens, first_output_weight); };
  int rows = choose();
  while (rows > 0) {
    const auto q = std::find_if(quotes.begin(), quotes.end(), [&](const auto& w) { return w.rows == rows; });
    const size_t i = size_t(q - quotes.begin());
    q->token_ms = dearer_position_ms(q->token_ms, base_token_ms, token_extra_ms(i));
    if (choose() == rows) {
      q->narrows_prompt = narrows_prompt(i);
      if (!q->narrows_prompt) break;
    }
    rows = choose();
  }
  return rows;
}

// What the load promises its sessions, against which the room is priced: the full-context sessions it holds without
// the room (Scheduler::load's count) keep their K/V and arenas, the room or not.  The decode layout's budget lacks the
// committed sessions' bills; where the layout holds every weight on the device, what it leaves past them holds more
// sessions at full context, up to `ceiling` (the load's session limit, kDefaultSessions without one).  Where the layout
// keeps weights off the device, that budget is the weights' (more experts would take it): the committed sessions are
// the promise, their K/V paged in beside the weights, and their room displaces weights, which the rounds price.
struct BoundPassSessionPromise {
  uint64_t decode_budget = 0;  // the decode layout's device budget without the room (0: unbounded)
  uint64_t held_bytes = 0;     // what the decode layout solved in that budget holds
  bool holds_every_weight = false;
  uint64_t session_bytes = 0;  // a session's device bytes at full context, its K/V included, without the room
  uint64_t bill_bytes = 0;     // of those, what the decode budget already lacks for each committed session
  int committed_sessions = 1;  // the sessions the load commits
  int decode_sessions = 1;     // the sessions the decode layouts are solved for, each keeping its room
  int ceiling = 1;             // the most sessions the load serves

  // The device bytes past the weights that sessions may take: the budget the layout leaves unused and the committed
  // sessions' bills (0 where the layout keeps weights off the device).
  uint64_t beside_weights() const {
    if (!holds_every_weight || decode_budget == 0) return 0;
    const uint64_t committed = uint64_t(std::max(committed_sessions, 1));
    const uint64_t bills = bill_bytes > UINT64_MAX / committed ? UINT64_MAX : bill_bytes * committed;
    const uint64_t room = decode_budget > UINT64_MAX - bills ? UINT64_MAX : decode_budget + bills;
    return room > held_bytes ? room - held_bytes : 0;
  }
  // The full-context sessions the load holds without the room: as many as fit beside every weight, at least the
  // committed ones, at most `ceiling`.
  int full_sessions() const {
    const int committed = std::max(committed_sessions, 1);
    if (session_bytes == 0) return committed;
    return int(std::clamp<uint64_t>(beside_weights() / session_bytes, uint64_t(committed),
                                    uint64_t(std::max(ceiling, committed))));
  }
  // The decode layout's budget where every session keeps `room` bytes: the decode sessions' rooms off it.  nullopt:
  // nothing would be left, or the full-context sessions that fit beside every weight would no longer fit there with
  // their rooms; unbounded where the budget is.
  std::optional<uint64_t> budget_with_room(uint64_t room) const {
    if (decode_budget == 0) return 0;
    const double full = double(full_sessions());
    if (full * double(session_bytes) <= double(beside_weights()) &&
        full * (double(session_bytes) + double(room)) > double(beside_weights()))
      return std::nullopt;
    const double left = double(decode_budget) - double(std::max(decode_sessions, 1)) * double(room);
    if (!(left >= 1.0)) return std::nullopt;
    return uint64_t(left);
  }
};

// What a prompt pass of `rows` rows saves running on decode layout `d` rather than on a layout of its own, at `req`'s
// rates, heat and publish overhead (BoundPassStagePrice: every pageable group its own layout streams and its two
// publishes, against the routed groups staged), and the round graphs its own layout's publish back drops
// (kLayoutGraphRecaptureMs): nullopt where `d` does not serve such a pass (a weight where the pass would not read it
// as the rounds do, or a stage too small for its routed groups).
std::optional<double> bound_pass_saving_ms(const UnifiedPlan& d, const PlanRequest& req, int rows);

struct PrefillAnswer;  // prefill_layout.h

// What prices the room for prompt passes (UnifiedPlanner::bound_pass_room).
//
// Where no publish has been measured, solving a prompt's own layout from nothing is timed kPublishSolves times and the
// median taken (publish_from_solves_ms), so that the same load keeps the same width.
inline constexpr int kPublishSolves = 3;
// The prompt that fills the served context is solved for its last kFullPromptRows rows, in so many walks and so many
// passes on the decode layout at most (PrefillSearchPolicy).
inline constexpr int kFullPromptRows = 262144;
inline constexpr size_t kFullPromptWalks = 1024, kFullPromptStayPasses = 256;
// The sessions that decode together, each keeping the room, where the load's session limit is automatic.
inline constexpr int kAutomaticDecodeSessions = 2;
// A session's device bytes at full context, those it is billed of them (session_device_bill), and those it maps outside
// the manifest as it grows, which no bill holds (flyx_seq_size::demand_device: the MTP layer's K/V).
struct SessionBytes {
  uint64_t device = 0, bill = 0, demand = 0;
};
// What the caller knows of the load.
struct BoundPassFacts {
  PrefillBudgets decode_budgets;  // the decode layouts' without the room
  int committed_sessions = 0;     // the sessions the load commits
  int session_limit = 0;          // the sessions the load is asked to serve at most (0: automatic)
  int default_sessions = 0;       // the most it serves where that is automatic
  int widest_rows = 0;            // no pass is wider (the options', the backend's, the context's, a hosted ring's)
  int max_ctx = 0;                // the served context
  int prefill_chunk = 0;          // an explicit prefill_chunk (0: none): no pass and no sub-batch is wider
  std::optional<VmmCostModel> vmm;  // what mapping costs, as measured
  bool publish_observed = false;  // a publish has been measured: none is timed here, the request's cost stands
};
// What the caller builds, reads or times when asked, on the calling thread; none weighs.
struct BoundPassBuilders {
  // A session that keeps room for passes of `rows` rows (0: none); nullopt: the backend refused.
  std::function<std::optional<SessionBytes>(int rows)> session_bytes;
  std::function<WorkBatch(int rows, int64_t pos, bool decode)> work;  // a batch of `rows` rows from position `pos`
  std::function<PlanRequest(const WorkBatch& work)> request;        // its request, the runtime state in it
  std::function<double(const std::function<void()>& run)> time_ms;  // runs `run`: how long it took, in ms
};
// The room chosen, with what its log line prints.
struct BoundPassRoom {
  bool priced = false;    // a session's bytes were read
  int rows = 0;           // the widest pass every session keeps room for (0: none)
  int full_sessions = 0;  // the full-context sessions the load holds without it (BoundPassSessionPromise)
  uint64_t sessions = 0;  // the sessions its bytes are counted for: those, or the decode layouts', the more
  int tokens = 0;         // the decoded tokens it was weighed over (kPriorPassTokens)
  double first_output_weight = 0.0;         // the load's prior's, at which its saving was weighed
  DecodedTokenPrice base;                   // a decoded token without it
  std::vector<double> round_tokens;         // layout_round_tokens
  std::vector<BoundPassWidthQuote> quotes;  // each width priced, the narrowest first
};

// Where --auto reads K/V in host memory through its low-bit copy (UnifiedPlanner::exact_kv_positions): the positions
// the GPU keeps at least, read exactly; how near the most that pay is found; and how much longer than the least split's
// a round may take to be no slower.
inline constexpr int kLeastExactKv = 4096;
inline constexpr int kExactKvStep = kLeastExactKv / 4;
inline constexpr double kNoSlowerRound = 1.001;
// A context with so many positions kept exact: whether the load holds it, and where it does, its last round's time.
struct ContextQuote {
  bool fits = false;
  double end_ms = 0.0;
};

// The one decider of a load.  Its solves (solve_decode_layout, plan: cached, searching) say which ways of running exist
// on this machine for this workload and what each costs; a launch reads and keeps what they solved (active_decode,
// count_kept_round, bound_decode, bound_decode_pass, join_bound_decode, keep_decode_layout).  Its choices pick among
// what the solves prepared and what the callers quote, by those prices.  Those of every launch or round end
// (in_flight_limit, heat_check_due, plan_batches, the host's steps) solve nothing and take no lock; plan_batches
// enumerates a bounded set, the rounds the sessions offer.  Those of a load, a heat check or a lone decode home solve
// again where an option is not solved yet or a measurement departs from what the solves assumed.  The choices: the
// layouts a load decodes in and when decoding moves between them (start_workload, prepare_load_layouts,
// price_published_layouts, weigh_decode_layouts); the experts moved within a reply (heat_check_due,
// check_heat_rebalance); the prompt pass every session keeps room for (bound_pass_room); the K/V positions --auto keeps
// exact (exact_kv_positions); the rounds a reply keeps in flight (in_flight_limit); the batches several sessions'
// rounds go out in (plan_batches); the host's steps beside the rounds in flight (host_steps_beside_rounds,
// host_step_ended); the conversations at rest that leave the device for a request (idle_states_to_park).
//
// Four of them are priced by the objective (ReplyObjective): when decoding moves to another layout, which
// conversations at rest leave the device, the room for a prompt pass, and the rounds in flight; so is the round before
// a first output, which the speculation asks of the pure function (first_output_round).  What comes before a first
// output weighs there what that output's wait does.  What they assume of the load's replies is a prior
// (ReplyEstimates' defaults, at the load's own weight) until the replies are measured (reply_estimates).  The workload
// the decode layouts are prepared for is measured while decoding runs, and settled on a grid with hysteresis
// (settle_workload); the layouts are prepared again where a settled change is one a solve or a rate reads, once a first
// output that weighs is shown.
//
// Threads.  Every member function runs at load or close with no generation running, or under the engine's resource plan
// lock, one call at a time, except:
//  * decode_round(): any thread; one lock-free atomic, written at a load's start, at close and where decoding enters a
//    layout;
//  * reply_begun(), generation_decoded(), prompt_passed(), note_first_shown(), request_admitted(),
//    sessions_decoding(), requests_queued(), reply_estimates(), least_pass_rows(): any thread; they read and write only
//    the measurements, under measured_mu_, a leaf: nothing is taken and no caller's function runs while it is held;
//  * idle_states_to_park(): any thread; it reads the measurements, under measured_mu_;
//  * in_flight_limit(), in_flight_times(), note_host_turn(), note_read_late(): any thread; decode_round() and the times
//    of rounds in flight, each one lock-free atomic;
//  * plan_batches(), host_steps_beside_rounds(): any thread; they read none of the planner's state;
//  * heat_check_due(), host_step_ended(): any thread; they read none of the planner's state and write only the
//    caller's ledger and steps.
// No member function takes a caller's lock.  What a caller hands in (DecodeHome's builders, HeatCheckSource's,
// BoundPassBuilders', idle_states_to_park's callables, exact_kv_positions' quote) runs on the calling thread with
// measured_mu_ released, and may call the planner as this contract allows: exact_kv_positions' quote solves on it.
// plan() may price a quote's passes on threads of its own (PlanRequest::quote_threads), joined before it returns; they
// read what that call built for its quote (its pass manifests, budgets and the plan quoted) and none of the planner's
// state.
class UnifiedPlanner {
 public:
  // Solve (or hit cache for) the canonical steady-state 2D decode layout at `post_ctx`.
  // Pure walk-based 2D optimization: keeps height (dense + KV + recurrent + drafter) resident first,
  // then fills remaining VRAM width-wise across expert_group leaves, assigning cold groups to
  // ObjectLocation::host_compute (CPU) or ObjectLocation::host_read (GPU direct PCIe).
  // Set `use_cache = false` for read-only speculative/preview solves so decode_layout_cache_ is never polluted.
  // Where no layout holds the context beside the room `req` leaves a prompt pass (WorkBatch::pass_room_bytes), it is
  // solved on the whole decode budget (UnifiedPlan::takes_pass_room).
  UnifiedPlan solve_decode_layout(const PlanRequest& req, int64_t post_ctx, bool use_cache = true);
  // The decode layouts to prepare for `workload`: for each class of replies the load decodes (drafted where `req`
  // drafts, WorkBatch::speculation; plain where it runs plain rounds, LayoutRounds::plans; lookups where the workload
  // states their drafts) the one its rounds are fastest in, in ReplyClass's order.  `decode` is the caller's solve of
  // `req` at `post_ctx`, `req` stamped with class_round(workload, reply_class(req.work)); each other class's is solved
  // here, `req` stamped with class_round of it.  Where `workload` states a class's prompt pass, its layout is weighed against the room that pass needs
  // (weigh_pass_room).  One whose replies another serves as well or better (serves_alone) is left out, the later of two
  // that serve each other's, never the first.  Each is priced (price_prepared_layout at `context` on `cache_layers`,
  // the layers the published expert cache serves; null before a layout is published: each on the layers its own solve
  // gives the cache) with its moves to the others (layout_move_ms at *rounds.speeds and rounds.dense_cpu's fits).  A
  // failed `decode` is returned alone and unpriced; a class whose solve fails has no layout.
  std::vector<PreparedLayout> prepare_decode_layouts(const PlanRequest& req, int64_t post_ctx, UnifiedPlan decode,
                                                     const Workload& workload, const LayoutRounds& rounds, int context,
                                                     const std::vector<int>* cache_layers);

  // Main unified entry point:
  //   min [ move(state.current -> P) + exec(P, work) + move(P -> decode_layout(post_ctx)) ]
  // Returns cached decode layout in microseconds on steady decode rounds when state already matches decode layout.
  UnifiedPlan plan(const PlanRequest& req);

  // The allocator must still check the complete binding (position, tier inputs, epoch and live budget).
  std::shared_ptr<const UnifiedPlan> active_decode(const PlanRequest& req, uint64_t previous_hash);
  // A decode round launched on `launched` (active_decode's, its binding taken): where that is the kept layout, the
  // round pays its rent (KeptDecodeRent::rounds).
  void count_kept_round(const UnifiedPlan& launched);

  // The decode layout last solved, where it is bound and serves `req` as it is: active (phase 1, its hash and K/V
  // mode), solved for the decode request of this work's position (a round's rows, the K/V bucket, the session's
  // geometry, the same session or canonical ones), its walk inside the live budgets.  A prompt's work also needs what
  // the layout needs as a prompt's home (plan() borrows it) or to run its pass: no hand plan or chosen shapes, weights
  // in memory, and fewer rows than the first wide kernel width (min_shape_rows, below which plan() keeps the decode
  // layout) or than the session's passes on the layout take; the heat is asked through the layout's rent
  // (KeptDecodeRent): a layout kept until its rent reached one move takes no prompt.  Null where it does not serve
  // `req`.
  std::shared_ptr<const UnifiedPlan> bound_decode(const PlanRequest& req) const;
  // bound_decode's layout where a prompt pass of `req` runs on it as it is, nothing solved and nothing moved: every
  // weight where a pass reads it as the rounds do (on the device or pinned in host memory, none streamed or computed on
  // the CPU, which the prompt's own layout streams through its arena instead).  Expert groups in pageable memory the
  // pass stages as the rounds do, the ones its rows route to, where that is priced below the prompt's own layout
  // (price_bound_pass_stage) and the layout's pageable expert stage holds them.  Null where it does not.
  std::shared_ptr<const UnifiedPlan> bound_decode_pass(const PlanRequest& req) const;
  // A prompt of a session the bound decode layout was not walked for (a new session, or one whose own walk another
  // session's replaced) on that layout too: the layout walked again for the session's own objects with every weight
  // where it is (decode_layout_for_session), published for it where the session's bound walk is not that one already
  // (one publish, no weight moved; its objects are its own holds, made with its sequence and counted in its bytes).
  // Served as bound_decode_pass serves a prompt, with the publish priced on the bound side (price_bound_pass_stage) and
  // the walk inside the live budgets, else null.  The walk is the decode layout from then on, the rounds' rent carried.
  std::shared_ptr<const UnifiedPlan> join_bound_decode(const PlanRequest& req);
  // `bound` (bound_decode's) kept as the decode layout of `req`'s inputs as they now are (the heat, the prices, the
  // residents `previous_hash` names): active_decode finds it for the rounds after a prompt that ran on it, until those
  // inputs move again.  Nothing is solved: its rent for the heat as it is (KeptDecodeRent) is priced, a move costing
  // `publish_overhead_ms` besides its copies and graphs.
  void keep_decode_layout(const PlanRequest& req, uint64_t previous_hash, std::shared_ptr<const UnifiedPlan> bound,
                          double publish_overhead_ms);
  const KeptDecodeRent& kept_decode_rent() const { return kept_; }
  // The price of the last pass bound_decode_pass took on a layout with pageable expert groups (price_bound_pass_stage),
  // for the log; none (0 layers) where its layout had none.
  const BoundPassStagePrice& last_bound_pass_stage() const { return bound_stage_; }

  // A load starts: the workload it starts from (workload_prior), no layout, its expected class's round stamped
  // (class_round).  The measurements and the time a solve takes stay.
  void start_workload(bool drafts, int expected_width, const std::vector<int>& lookup_widths,
                      double first_output_weight);
  // Nothing is loaded: no workload, no layout, no measurement, decode_round() a DecodeLayoutRound{}.  clear_cache()
  // leaves them.
  void clear_choices();
  // The layouts a load decodes in: `decode`, the caller's solve of `req` at `post_ctx` (it took `solve_ms`, what a
  // move's solve is taken to cost), and the others prepare_decode_layouts prepares for the workload, priced at
  // kLayoutPriceContext.  Decoding enters the one start_layout names, its plan moved to *entered; one not entered keeps
  // its plan until price_published_layouts.
  // The rows of the passes the load weighs are taken from `req` too (least_weighed_pass_rows, max_prefill_rows).
  LayoutsTaken prepare_load_layouts(const PlanRequest& req, int64_t post_ctx, UnifiedPlan decode, double solve_ms,
                                    const LayoutRounds& rounds, UnifiedPlan* entered);
  // Decoding moves between `layouts` (one or more) from now on, no reply timed in them yet, and enters the one
  // start_layout names; a move's solve is taken to cost `solve_ms`.  What was lost against the sessions' layout stays,
  // against the layouts before and the times of rounds in flight do not.
  LayoutsTaken take_decode_layouts(std::vector<PreparedLayout> layouts, const LayoutRounds& rounds, double solve_ms);
  // The entered layout's round prices as published (`published`, `manifest`) at a context of `context` tokens on
  // `cache_layers`, the layers the published expert cache serves: what the chooser's costs start from.  Every prepared
  // layout is priced again on those layers, so that what is weighed between them, and against one prepared later, is
  // what they hold, not two sets of cache layers; the others give up their plans.
  LayoutRoundPrices price_published_layouts(const LayoutRounds& rounds, const UnifiedPlan& published,
                                            const interfaces::ResourceManifest& manifest, int context,
                                            const std::vector<int>& cache_layers);
  // The decode layouts weighed on what was decoded since the last weighing (none: nothing weighed) and the tokens ahead
  // (tokens_ahead within home.budget), asked only at a lone session's decode home, where a move can be made: it
  // republishes the layout every generation decodes in.  Each choice is a rental (LayoutRental): decoding moves once
  // what it lost against the other layout, with what the tokens ahead would lose, reaches what the move costs, weighed
  // by who the move holds up (move_timing).  Where a move pays more once the reply's first output is shown
  // (DecodeHomeChoice::once_shown), nothing changes and what was measured is kept: the caller asks again then.
  //  - The sessions every layout is solved and priced for: where those that decoded together (DecodeConcurrency)
  //    differ from the workload's, the layout decoding is in against the one solved for the count measured, leaving a
  //    prompt pass the same room, both priced for the sessions measured (weigh_session_layouts).  A move makes them the
  //    workload's and prepares the layouts again for them, decoding in the one start_layout names.  Where they do not
  //    differ, that rental forgets its loss.
  //  - Then, with two layouts or more, the entered one against each other (weigh_prepared_layouts): the
  //    drafters' weights held on the device, or in host memory, read by the rounds that draft; the layers the CPU runs,
  //    cheap for a row and dear for many; the room left a prompt pass, by the passes that ran beside the entered one.
  // The workload follows what was measured (settle_workload): the rounds decoded in a class's layout and the prompt
  // passes beside it close that class's block once it holds kPriorDecodeRounds rounds, a drafter's rounds in the
  // drafted layout and the lookup rounds in any settle their drafts once there are as many, the replies' weights theirs
  // once as many rounds were decoded.  Where a settled change is one a solve or a rate reads (preparation_needed), the
  // layouts are prepared again (prepare_settled) and decoding stays where it is: it enters one of them by the rental
  // above, from the next weighing on.  Where the one it is in is also the one for the round settled, decode_round()
  // becomes that round at the first home that publishes a layout whichever it is, or where the two rounds' differ
  // (take_next_round).  Where the reply's first output is not shown and weighs, preparing waits for it
  // (DecodeHomeChoice::prepare_once_shown): the caller asks again then, also where nothing was decoded since.  It waits
  // within one reply: where that one ended before it was made (its first output came with its end), the next reply's
  // home prepares, shown or not, or a load of such replies would never.
  // The caller executes the choice: it installs the prices named and publishes the layout decode_round() then stamps.
  DecodeHomeChoice weigh_decode_layouts(const DecodeHome& home);
  // A generation ended having decoded `reply`, `since` of it since decoding last moved in it (all of it where it did
  // not; DecodedMix::ms: alone in the layout it ended in).  One that gave no token was no reply.
  void generation_decoded(const DecodedMix& reply, const DecodedMix& since) const;
  // A prompt's passes added `rows` rows (none reused): told before the decode home after them, so that they count
  // beside the layout they displaced.  One the layouts' room does not weigh counts nothing.
  void prompt_passed(int rows) const;
  // A reply's first output is shown, `given` tokens into it.
  void note_first_shown(int given) const;
  // A reply begins, its objective this.  One that shows no output is no reply.
  void reply_begun(const ReplyObjective& objective) const;
  // A request was admitted with its session, having come for the conversation of rank `came_for` (0: a new one) among
  // the `ranked` the load follows (ConversationReturns), while the other queued requests weighed `queued`.  `goes_on`:
  // it goes on with the prompt that the one before it only prepared.  The two are one arrival, which the first of them
  // was: a later arrival is priced as a reply (parking_gain), and the two give one.
  void request_admitted(int came_for, int ranked, double queued, bool goes_on) const;
  // From `now_ms` on, `decoding` sessions are in their rounds (DecodeConcurrency::note).
  void sessions_decoding(double now_ms, int decoding) const;
  // The requests queued now, those admitted no longer among them, weigh `weight` (queued_weight each).
  void requests_queued(double weight) const;
  // What the run-time choices read of the load's replies now.
  ReplyEstimates reply_estimates() const;
  // What decoding's layout is solved for, which every work batch and runtime snapshot is stamped with; before a load
  // prepares its layouts, its expected class's round.
  DecodeLayoutRound decode_round() const { return decode_round_.load(); }
  // The round decode homes solve for from here on, decode_round() or the one settled in its place, on the whole decode
  // budget whatever room the entered layout leaves a prompt pass: what a context has to fit.
  DecodeLayoutRound whole_budget_round() const;
  const Workload& workload() const { return choices_.workload; }
  // What decoding in `cls`'s layout showed since that class's block last closed, as of the last weighing.
  WorkloadBlock workload_block(ReplyClass cls) const { return choices_.counts.blocks[size_t(cls)]; }
  // The rows of the prompt passes the load's layouts weigh, at the least.
  int least_pass_rows() const;
  const std::vector<PreparedLayout>& prepared_layouts() const { return choices_.prepared; }
  int entered_layout() const { return choices_.entered; }

  // Whether a reply's round end runs the heat check: it decodes alone, no replan is due, its next check's tokens are
  // reached (the one after them is then set) and enough of its limit is left (rebalance_may_pay).
  bool heat_check_due(HeatCheckLedger* ledger, const HeatCheckAt& at) const;
  // The check: the routes are sampled into the ledger, none where no expert is to be brought in; with routes before
  // and after, a move is quoted over the rounds left (quote_mid_decode_rebalance).  One that pays leaves its transfer
  // in the ledger, and the caller replans; else the routes keep what the quote validated.
  HeatCheckChoice check_heat_rebalance(HeatCheckLedger* ledger, const HeatCheckAt& at, const HeatCheckSource& source);
  // The move from the bound layout to the one solved for the heat after `prefix`'s routes, priced on the routes since
  // (evaluate_mid_decode_rebalance) over at most `rounds_left` rounds (0: no limit).  {}: none, the layers short of
  // experts all bringing them in themselves, the heat unmoved or the same layout solved.  The candidate's solve leaves
  // the caches as they are.
  RebalanceEval quote_mid_decode_rebalance(const DecodeRoutes& prefix, const DecodeRoutes& current,
                                           double rounds_left, const HeatCheckSource& source);

  // The widest prompt pass every session keeps room for on its bound decode layout, from `decode` (solved at `post_ctx`
  // without the room): each width from two rounds' rows, doubling, its sessions' bytes, the decode layout solved with
  // that much less device memory, never with less than the full-context sessions the load holds without it need
  // (BoundPassSessionPromise), what a decoded token costs there (layout_token_price) and what a prompt of that width
  // saves on it (bound_pass_saving_ms, OwnLayoutExtras); the widest whose prompt pays for its room by the objective, at
  // the workload's first output weight over the tokens decoded for each such prompt, a token at the dearer of a
  // session's start and the end of the served context, a width whose room narrows the passes of a prompt that fills the
  // context not kept (settle_bound_pass_rows).  A prompt's own layout is timed, and one that fills the context solved,
  // on planners of their own, so that the caches keep only what the load's rounds solve.
  BoundPassRoom bound_pass_room(const UnifiedPlan& decode, int64_t post_ctx, const LayoutRounds& rounds,
                                const BoundPassFacts& facts, const BoundPassBuilders& build);
  // The positions of a context of `ctx` tokens the GPU keeps exact where --auto reads the others through the low-bit
  // copy: from kLeastExactKv up to the context, the most whose last round is no slower than the least split's
  // (kNoSlowerRound), to within kExactKvStep.  `quote(positions)`: that split's context; nullopt: it failed, and so
  // does this.  A least split that does not fit stays.
  std::optional<int> exact_kv_positions(
      int ctx, const std::function<std::optional<ContextQuote>(int positions)>& quote) const;

  // The rounds a reply with one in flight may keep in flight: in_flight_choice at the times measured in the layout
  // decoding is in.  Asked once a launch and a read.
  InFlightChoice in_flight_limit(const LaunchState& at) const {
    return in_flight_choice(at, in_flight_times(at.decode_ring, at.drafter_runs));
  }
  // What launching behind a round was measured to do in the layout decoding is in, `decode_ring` in the layout,
  // `drafter_runs` in the round launched; before any, a turn of 0 (nothing to gain) and the prior late share.
  InFlightTimes in_flight_times(bool decode_ring, bool drafter_runs) const;
  // A reply alone on the device launched its next round `ms` after it read the last.
  void note_host_turn(double ms) const;
  // A launch behind a round held back that one's read, past its end, by `share` of the launched round's price.
  void note_read_late(bool decode_ring, bool drafter_runs, double share) const;
  // How many conversations at rest leave the device for a request admitted beside them: none where its decode layout
  // holds every layer (the weights lack no room); else conversations_to_park over `at_rest()`, the StateRoundTrip of
  // those that may leave, the least recently used first (asked once, only here; nullopt: some are at rest and the
  // first of them has no price, so none leaves), and what the request's `quote(gone)`, its std::optional<IdleStateQuote>
  // with the first `gone` parked (nullopt: not known), saves (parking_gain).  A state's way out holds up the request's
  // first output and the queue; its way back those of the request it comes back for, by the chance that one comes.
  // Those to come are taken to weigh what the replies begun did in the mean, and the queues behind them what those
  // behind this request and the ones before it did.
  template <typename AtRest, typename Quote>
  IdleChoice idle_states_to_park(const IdleStates& idle, AtRest&& at_rest, Quote&& quote) const {
    IdleChoice c;
    if (idle.holds_layers) return c;
    ReplyEstimates replies;
    std::vector<double> comes_for;
    QueueBehind behind;
    {
      std::lock_guard<std::mutex> lock(measured_mu_);
      replies = plan::reply_estimates(measured_);
      comes_for = measured_.returns.comes_for(idle.sessions);
      behind = measured_.behind;
    }
    behind.admitted(idle.queued);
    c.rounds = reply_rounds(replies, idle.reply_tokens);
    c.weights = {.now = 1.0 + idle.objective.first_output_weight + idle.queued,
                 .later = 1.0 + replies.first_output_weight + behind.mean()};
    const std::optional<std::vector<StateRoundTrip>> trips = at_rest();
    if (!trips || trips->empty()) return c;
    c.at_rest = trips->size();
    c.return_chance = return_chance(comes_for, trips->front().rank);
    c.parking = conversations_to_park(*trips, comes_for, c.weights, [&](size_t gone) -> std::optional<ParkingGain> {
      const std::optional<IdleStateQuote> without = quote(gone);
      if (!without) return std::nullopt;
      return parking_gain(idle, *without, replies);
    });
    return c;
  }

  // The batches the sessions' next rounds go out in, in launch order: each session of `sessions` that offers any
  // option is assigned one, and they are grouped into batches of at most FLYX_MAX_ROWS total rows, priced by `cost`
  // and the host's turn `turn_ms` (ms: what the device waits from a round's end to the next launch where that goes
  // out only once the round is read; a batch holding a lookup round pays it; 0 where not above 0).  Non-batchable
  // sessions (tree rounds, relaxed acceptance) are isolated into solo batches so they never prevent other sessions
  // from sharing a batch.  Preferred rounds that already share one batch are never trimmed: the plan may only give a
  // session more rows than its preferred round.  A lookup round goes out in the rows the other sessions' rounds leave
  // in the one batch, or not at all (the session then takes another of its options).  Every round carries its room
  // (ScheduledRound::room).
  std::vector<ScheduledBatch> plan_batches(const BatchCostModel& cost, double turn_ms,
                                           const std::vector<std::vector<BatchOption>>& sessions) const;
  // A turn of host steps beside the rounds in flight: its first step runs once every reply has begun (what waits for
  // its first output, or for its next round to be launched, waits for nothing else).
  HostSteps host_steps_beside_rounds(const HostStepsAt& at) const;
  // A step of `steps` ended at `now_ms`: another runs while no device is ready for the host and one as long as this
  // one ends before the next round is due.
  void host_step_ended(HostSteps* steps, bool device_ready, double now_ms) const;

  // Drop cached decode layout and solved wide plans (e.g., after model reload or option change).
  void clear_cache();

  uint64_t decode_layout_cache_hits() const { return decode_layout_cache_hits_; }
  uint64_t decode_layout_cache_misses() const { return decode_layout_cache_misses_; }
  // Decode layouts answered from the settled one (SettledLayout) rather than solved.
  uint64_t decode_layout_reuses() const { return decode_layout_reuses_; }
  uint64_t wide_cache_hits() const { return wide_cache_hits_; }
  uint64_t wide_cache_misses() const { return wide_cache_misses_; }
  // Geometry pointers resolved by content (one per new pointer, never one a round).
  uint64_t kv_geometry_resolutions() const { return kv_geometries_.resolutions(); }

 private:
  struct ManifestAnchor {
    const interfaces::ModuleNode* tree = nullptr;
    interfaces::ManifestRequest request;
    std::shared_ptr<const interfaces::ResourceManifest> manifest;
    bool canonical_sessions = false;
    uint64_t revision = 0;  // PlanRequest::manifest_revision it was built at (a prompt manifest's)
  };
  std::array<ManifestAnchor, 5> anchors_;  // exact/indexed decode, one row, width estimate, short pass
  std::shared_ptr<const UnifiedPlan> last_decode_;
  KeptDecodeRent kept_;
  mutable BoundPassStagePrice bound_stage_;
  // What decoding showed that no closed block holds yet.
  struct WorkloadCounts {
    std::array<WorkloadBlock, kReplyClasses> blocks;
    // The rounds that verify a drafter's drafts, of those decoded in the drafted layout, and the lookup rounds of every
    // layout (copied text is seen whichever decodes it, also where lookups have none of their own), each since its
    // drafts last settled.
    std::array<DecodedMix, kReplyClasses> kinds;
    double weight_rounds = 0.0;  // the rounds decoded since the weight's block last closed
    // DecodeMeasurements' as it did.
    double begun_at = 0.0, weight_at = 0.0;
    std::array<double, kReplyClasses> rounds_since_pass{};  // of each class's closed blocks since one held a pass
  };
  // The load's choices.
  struct DecodeChoices {
    Workload workload;                     // what the layouts are prepared for: the load's prior, then as settled
    std::vector<PreparedLayout> prepared;  // what decoding moves between
    int entered = 0;                       // the one decoding is in
    std::vector<LayoutTimes> times;        // what replies decoded alone in each took against its prices
    std::vector<LayoutRental> rentals;     // the entered one against each of them (against itself: nothing lost)
    LayoutRental sessions_rental;          // between the entered one and the one solved for the sessions measured
    WorkloadCounts counts;
    // The rounds' prices by rows in each class's layout as last taken (of a class with none, in the one its round costs
    // least in), never as prepared again: what is measured does not read prices its own answer made.
    std::array<RoundRowsPrices, kReplyClasses> scale;
    bool prepare_due = false;  // the layouts are to be prepared again for the workload
    // DecodeMeasurements::generations as that first waited for a reply's first output (none: it has not).
    std::optional<int> prepare_waits_from;
    int stale = -1;            // the entered layout, the last, where the workload has none of it (PreparedMerge)
    std::optional<DecodeLayoutRound> next_round;  // PreparedMerge's, until a home takes it (take_next_round)
  };
  DecodeChoices choices_;
  double decode_solve_ms_ = 0.0;  // what the load's decode solve took: a move solves a layout
  // choices_.prepared[choices_.entered].round; before a load prepares its layouts, its expected class's.
  std::atomic<DecodeLayoutRound> decode_round_{};
  static_assert(std::atomic<DecodeLayoutRound>::is_always_lock_free);
  mutable std::mutex measured_mu_;
  mutable DecodeMeasurements measured_;
  // A moving mean any thread feeds and reads without a lock: kInFlightKeep of what it held and the rest of each
  // sample, the first sample whole.  One atomic (NaN: no sample yet), so a reader sees no sample or a mean, never a
  // mix; two feeds at once may drop one's sample.
  class LiveMean {
   public:
    void note(double x);
    double value_or(double prior) const;
    void forget() { mean_.store(std::numeric_limits<double>::quiet_NaN(), std::memory_order_relaxed); }

   private:
    std::atomic<double> mean_{std::numeric_limits<double>::quiet_NaN()};
    static_assert(std::atomic<double>::is_always_lock_free);
  };
  struct InFlightCells {
    LiveMean turn;
    LiveMean late[2][2];  // [decode_ring][drafter_runs]
  };
  mutable std::array<InFlightCells, kReplyClasses> in_flight_;  // by the class of decode_round()
  void forget_in_flight();
  void enter_layout(int i);  // decoding enters choices_.prepared[i]
  void take_scales(const LayoutRounds& rounds);  // DecodeChoices::scale, of the layouts as they are priced
  // What `w`, `begun` replies of `begun_weight` in all by then, makes of `counts` and the workload: the blocks
  // it fills closed (`counts` starts them over) and settled into the choice's WorkloadSettled, none where the workload
  // stays.  Nothing of the planner changes.
  std::optional<DecodeHomeChoice::WorkloadSettled> settle_blocks(const DecodeWeighing& w, double begun,
                                                                 double begun_weight, int least_pass_rows,
                                                                 int most_pass_rows, WorkloadCounts* counts) const;
  // weigh_decode_layouts' weighing of the sessions measured (choice->weighing.together) on `rental`, the layouts for
  // them prepared for `workload`; now: moved, the rental kept as the load's and `workload` with those sessions in
  // force.  A refused solve weighs nothing and leaves the rental's loss as it is.
  MoveTiming weigh_sessions(const DecodeHome& home, const std::function<const LayoutRounds&()>& rounds,
                            const Workload& workload, LayoutRental* rental, DecodeHomeChoice* choice);
  // The layouts prepared again for the workload, decoding staying in the one it is in (merge_prepared): the fresh
  // layout of its class, room and placement (holds_all_of each way) stands for it, or it stays beside them, stale.
  // decode_round() and what the bound launch keeps are as they were.  A refused solve changes nothing.
  DecodeHomeChoice::LayoutsPrepared prepare_settled(const DecodeHome& home, const LayoutRounds& rounds);
  // DecodeChoices::next_round becomes decode_round() where the layout for it fits, unless the layout bound serves
  // `home` and places the weights alike there: publishing the other would move nothing.
  void take_next_round(const DecodeHome& home);
  std::shared_ptr<const interfaces::ResourceManifest> manifest_for(
      const PlanRequest& req, const interfaces::ManifestRequest& mr, size_t slot);
  // manifest_for's manifest without keeping it as the slot's anchor: *kept, already an anchor's; *canonical, whether
  // its sessions name only their own objects.
  std::shared_ptr<const interfaces::ResourceManifest> session_manifest(const PlanRequest& req,
                                                                       const interfaces::ManifestRequest& mr,
                                                                       size_t slot, bool* kept, bool* canonical) const;
  // bound_decode_pass's checks of a prompt pass on decode layout `d` (the weights it reads, its pageable experts' price
  // with `publishes` paid first); the price is kept for the log.
  bool prompt_reads_layout(const UnifiedPlan& d, const PlanRequest& req, int publishes) const;
  UnifiedPlan plan_request(const PlanRequest& req, const UnifiedPlan* home);
  // A prompt pass of a class's replies as weigh_pass_room weighs layouts against it.
  struct PromptPassShape {
    int rows = 0;       // pass_geometry_rows
    int pass_rows = 0;  // the pass quoted: of `rows`, those the session's kernels take at once
    std::shared_ptr<const interfaces::ResourceManifest> lo, hi;  // pass-major, of one row and of `rows`
    uint64_t budget_bytes = 0;                                   // the device budget its walk is held to
    uint64_t carried_prefill_bytes = 0;
    // Keys of the weight objects a step of `hi` uses, but an embedding table with a pinned host copy that every step
    // only gathers rows from: a pass that does not keep the table reads those few in place and never copies it.
    KeySet read_weights;
    uint64_t read_bytes = 0;  // their pool bytes, those off a session's fixed VA
  };
  // The pass of a prompt of `rows` rows at `req`'s position, or where it still fits the context before that; none where
  // a manifest states nothing, or its shape has no budget or no bound.
  std::optional<PromptPassShape> prompt_pass_shape(const PlanRequest& req, int rows);
  // `layout` quoted against `shape` (its low zone at the layout's resident K/V).
  PassRoomQuote quote_layout_for_pass(const UnifiedPlan& layout, const PlanRequest& at, const PromptPassShape& shape,
                                      const PassCharge& charge, int reply_rounds, int sessions) const;
  // The prompt pass of `layout`'s class (workload.prompt_rows) quoted against it as solved (`plan`, for `req`) into
  // layout->pass, no other weighed (passed_over), and its least_saves.  The pass's shape; none, and no quote, where the
  // width ranking would not shape such a prompt.
  std::optional<PromptPassShape> quote_class_pass(PreparedLayout* layout, const UnifiedPlan& plan,
                                                  const PlanRequest& req, const Workload& workload);
  // What the room `cut` leaves a pass adds to a round of `whole` at the end of the served context (both solved for
  // `req`, the K/V outside the manifest grown to it off their budgets): infinite where no layout fits beside the room
  // there, 0 where the whole does not solve or the work ends there.
  double pass_room_end_extra_ms(const PlanRequest& req, const DecodeLayoutRound& whole, const DecodeLayoutRound& cut,
                                int64_t post_ctx);
  // quote_class_pass of `layout`, its shape into `shape`; where the rounds are stated and shedding pays, the layout
  // solved leaving the pass room, kept where a reply costs less in it, its rounds at the dearer of the context's two
  // positions (the other of the two into layout->passed_over).
  void weigh_pass_room(PreparedLayout* layout, const PlanRequest& req, int64_t post_ctx, const Workload& workload,
                       std::optional<PromptPassShape>* shape);
  // A shape's budgets (PlanRequest::budget_for_shape): the callback's answer when there is one, nullopt meaning the
  // shape is unavailable and never replaced by the global budgets; the static state.budgets without one.  Inside
  // plan(), each distinct shape is read from the callback once (budget_reads_) and that answer, nullopt too, serves
  // the rest of the call: one solve prices every shape against one reading of the live budgets (the OS and driver
  // queries behind the callback are not repeated), and the reading never outlives the call.
  std::optional<PrefillBudgets> budgets_of(const PlanRequest& req, const HandPlanShape& shape);
  // The callback handed to the pricing and the residency solver: budgets_of as a function, empty without one.
  BudgetForShapeQueryFn budget_callback(const PlanRequest& req);
  const BudgetForShapeQueryFn* budget_live_ = nullptr;  // the callback plan() is reading (null outside plan())
  std::vector<std::pair<HandPlanShape, std::optional<PrefillBudgets>>> budget_reads_;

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
    // curve, cold layer caps, dense CPU widths) are not hashed per round: they change only with a version bump.
    static constexpr size_t kRateCount = 20;
    bool has_speeds = false;
    bool speeds_valid = false;
    bool cpu_backend = false;
    bool cpu_cold_bit_exact = false;
    bool cache_split_measured = false;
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
    kv_storage::KvFormat kv_format = kv_storage::KvFormat::fp8;
    bool kv_draft = false;
    uint8_t force_kv_indexed_mode = 0;  // 0 = auto, 1 = exact, 2 = indexed
    bool prev_kv_indexed = false;
    bool speculation = false;
    double draft_share = 1.0;    // WorkBatch::draft_share
    int draft_steps = 1;         // WorkBatch::draft_steps
    int context_read_rows = 0;   // WorkBatch::context_read_rows
    bool allow_host_compute = false;
    bool force_host_compute = false;
    bool host_tiers_fixed = false;
    bool pageable_weights_only = false;
    bool single_copy_experts = false;
    bool decode_streamed_weights = false;
    bool decode_stream_all = false;
    bool expert_cache = false;
    uint64_t expert_cache_layers_hash = 0;  // RuntimeStateSnapshot::expert_cache_layers
    int decode_experts = -1;
    int decode_sessions = 1;
    uint64_t graph_own = 0, graph_batch = 0, graph_own_taken = 0, graph_batch_taken = 0;  // RuntimeStateSnapshot::graph_room
    uint64_t dense_cpu_fits_hash = 0;  // PlanRequest::dense_cpu_fits, every field
    int round_width = 0;
    int widest_round_rows = 0;  // the rounds a pageable expert stage is priced for (WorkBatch::widest_round_rows)
    int bound_pass_rows = 0;    // and the passes on the bound layout (WorkBatch::bound_pass_rows)
    int expert_group_size = 8;
    uint64_t expert_heat_version = 0;
    uint64_t prev_decode_resident_hash = 0;
    bool operator==(const DecodeLayoutCacheKey&) const = default;
  };
  DecodeLayoutCacheKey decode_key(const PlanRequest& req, int64_t post_ctx, uint64_t previous_hash);
  struct DecodeLayoutCacheKeyHash {
    size_t operator()(const DecodeLayoutCacheKey& k) const noexcept;
  };

  // A decode layout that holds every weight on the device and would whatever the experts' heat.  Heat and the previous
  // layout only order what competes for room, a larger budget only leaves more of it free, a session only names its
  // own objects, and a position in its context bucket only moves what a round costs, so for the same request otherwise
  // this layout is the solve's answer whatever those are, but for two fields: its layers list their experts by the
  // heat it was solved with, and its price (exec_ms, total_cost_ms) is the round's at the position that solved it.  A
  // decode layout's price only predicts its rounds' time (Generation reconciles sampled rounds against it), and one
  // session's rounds already take the price of the first position of their bucket throughout it (the decode layout
  // cache).
  struct SettledLayout {
    const interfaces::ModuleNode* tree = nullptr;
    DecodeLayoutCacheKey key;  // settled_key of its request
    uint64_t device_budget = 0;
    KeySet host_pageable;      // RuntimeStateSnapshot::fixed_host_pageable_keys it was solved under
    std::shared_ptr<const UnifiedPlan> plan;
    std::vector<int> session_objects;  // the objects of its manifest a session names
    std::vector<int> native_kv;        // of those, the exact K/V its visits read through a native indexer
  };
  // One a request, the last used first: sessions of several lengths, each in its own context bucket, take turns.
  static constexpr size_t kSettledLayoutCap = 8;
  std::vector<SettledLayout> settled_;
  static DecodeLayoutCacheKey settled_key(DecodeLayoutCacheKey key);  // less budget, session, heat and previous layout
  // The settled layout of this request as `req`'s session names it, or null when none answers it.
  std::shared_ptr<const UnifiedPlan> settled_layout(const PlanRequest& req, const DecodeLayoutCacheKey& ckey,
                                                    const interfaces::ManifestRequest& dec_req);
  void store_settled_layout(SettledLayout settled);
  void store_decode_layout(const DecodeLayoutCacheKey& ckey, std::shared_ptr<const UnifiedPlan> plan);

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
    bool keeps_any = false;
    FreshPasses fresh;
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
    uint64_t stage_ring_floor_bytes = 0;  // RuntimeStateSnapshot's: every pass walk sizes its ring with it
    int64_t pos_begin = 0;
    uint64_t session_id = 0;
    KvGeometryKey kv_geometry;  // the bound session's K/V geometry (canonical, held), as DecodeLayoutCacheKey's
    KvGeometryPrice kv_price;   // its price (the request's own), as DecodeLayoutCacheKey's: the passes bill hosted fetches
    int64_t max_ctx = 0;
    uint64_t home_hash = 0;
    uint64_t speeds_version = 0;   // HardwareSpeeds::version: the replanning signal (>= 15% drift)
    uint64_t price_revision = 0;   // HardwareSpeeds::price_revision: any priced rate the solve read changed
    uint32_t active_classes_mask = 0;
    kv_storage::KvFormat kv_format = kv_storage::KvFormat::fp8;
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
    // The bound decode pool its moves were priced against (RuntimeStateSnapshot::decode_pool), held the same way.
    std::shared_ptr<const BoundPool> pool;
  };
  static constexpr size_t kWideCacheCap = 64;  // exact positions make entries per request: bound the memory they hold
  WideCacheKey wide_key(const PlanRequest& req, int rows, int64_t post_ctx, uint64_t home_hash);
  // The stored plan that answers `req` (counted as a hit or a miss), and the keeping of a new one.
  std::optional<UnifiedPlan> serve_wide(const WideCacheKey& key, const PlanRequest& req);
  void store_wide(const WideCacheKey& key, const PlanRequest& req, const PrefillAnswer& answer);

  struct DecodeLayoutCacheEntry {
    std::shared_ptr<const UnifiedPlan> plan;
    uint64_t last_use = 0;  // decode_layout_clock_
  };
  // Every session and every version of the experts' heat makes entries: past the cap the least recently used leaves.
  static constexpr size_t kDecodeLayoutCacheCap = 64;
  std::unordered_map<DecodeLayoutCacheKey, DecodeLayoutCacheEntry, DecodeLayoutCacheKeyHash> decode_layout_cache_;
  uint64_t decode_layout_clock_ = 0;
  std::unordered_map<WideCacheKey, WideCacheEntry, WideCacheKeyHash> wide_cache_;
  uint64_t decode_layout_cache_hits_ = 0;
  uint64_t decode_layout_cache_misses_ = 0;
  uint64_t decode_layout_reuses_ = 0;
  uint64_t wide_cache_hits_ = 0;
  uint64_t wide_cache_misses_ = 0;
  KvGeometryInterner kv_geometries_;  // the cache keys' geometry identities (cleared with the caches)
  // Each model's indexed manifests, built once per structure and movable set (kept across clear_cache(): an index holds
  // no budget or placement, and every solve checks the heat and prices it kept of the last one against its own).
  PlacementIndexCache placement_index_;
};

}  // namespace flyx::plan
