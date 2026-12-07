// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The per-request plan chooser in shadow mode (unified planner, migration step 3): at load, every candidate plan's
// session layout as the load's own placement would make it (core/plan/chooser.h's candidates on their own rooms);
// at each request, the forecast of every candidate beside the plan that ran, and what that plan measured.  It moves
// nothing: the plan that runs is the load's.  The verbose log, GET /v1/telemetry ("plan_chooser") and bench records
// ("plan") show it.
#pragma once

#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "core/interfaces/model.h"
#include "core/plan/budget.h"
#include "core/plan/chooser.h"
#include "core/plan/host_keep.h"
#include "core/plan/memory_table.h"
#include "core/plan/plan_prices.h"
#include "core/plan/series_bound.h"
#include "flyx/backend_abi.h"

namespace flyx {

// Per-request old-vs-new shadow comparison (behind FLYX_USE_NEW_PLANNER;
// default path leaves it inactive and omits it from JSON so the default
// telemetry stays unchanged). old_choice is the old chooser's pick (chosen);
// new_choice stays empty until an old-vs-new comparison exists (the picked
// plan itself logs in picked_plan below); agrees is nullopt until a real
// comparison exists, status is "unknown" (or "unavailable" with a reason)
// until then, and active marks where the new planner ran. Never copies
// old_choice into new_choice and never reports agrees true without a real
// comparison.
struct PlannerComparison {
  std::string old_choice;
  std::string new_choice;
  std::optional<bool> agrees;  // nullopt until a real new-planner result
  std::string status = "unknown";  // "unknown", "unavailable", "agrees", "differs"
  bool active = false;
  uint64_t new_quote_version = 0;  // winning L2 (epoch, quote_id) when active and a winner exists
  std::string new_quote_id;
  std::string placement_source = "unknown";  // "unknown", "estimated" (preflight estimate_load), or "observed"
  bool has_full_width_sample = true;
  bool operator==(const PlannerComparison&) const = default;
};

// The picked OffloadPlan plus its price parts and the seam implementation
// names, as logged from the PlanTable (Commit 6 wires the PlanTable pick;
// Step 4's measurement feeds it real numbers, until then the shadow records
// refusals naming the missing scopes).
struct PickedPlanLog {
  bool attempted = false;  // the new-planner shadow attempted a pick
  bool picked = false;     // a plan was picked (false: refusal, see reason)
  plan::OffloadPlan plan;
  double total_ms = 0;
  double move_out_ms = 0;
  double pass_ms = 0;
  double move_back_ms = 0;
  double runner_up_hi = -1;  // runner-up total at the upper corner (-1: none)
  double runner_up_lo = -1;  // runner-up total at the lower corner (-1: none)
  plan::PlanSeamNames seams;  // which implementation built every seam
  std::string refusal;        // what refused (picked=false)
  bool operator==(const PickedPlanLog&) const = default;
};

// One request's shadow record.
struct PlanRecord {
  bool present = false;
  uint64_t epoch = 0;             // the plan epoch the request ran in (each plan applied live starts one)
  std::vector<std::string> path_vector;  // the cold-expert path per owner (one GPU: one)
  std::string ran;                // the candidate that ran (the load's, or the one applied live)
  // FLYX_PLAN=live: whether it was on, the plan applied at this request's start ("" none), why the pick there was
  // not applied, and what runs (the backend's report at the request's end).
  bool live = false;
  std::string applied, live_why;
  flyx_cold_state cold{};
  std::string chosen;             // the chooser's pick from this request's own measurements (shadow)
  std::string chosen_at_start;    // ... from what the request started with (the last request's basis)
  std::string chosen_plain;       // the pick among drafter-free plans (diagnostic: how often the drafter moves it)
  // The request and what it measured.
  int prompt_start = 0, prompt_rows = 0, passes = 0, outputs = 0, length = 0;
  double rows = 1, tokens_per_round = 1, round_ms = 0, prefill_ms = 0, decode_ms = 0;
  double cold_pairs = 0, cpu_ms = 0, gpu_ms = 0;  // a round's routed cold pairs, CPU cold ms, inferred G
  double cold_pairs_cpu = 0;                      // ... the CPU path's placement's on the same routes (mapped)
  int hybrid_whole = -1;                          // on the hybrid, whether its rounds handed whole pairs
  // The bus bill's bytes a round (cold experts, hosted copy scans, exact host rows) where it sampled this request;
  // -1 where it did not (bus_bill off).
  double bus_cold = -1, bus_scan = -1, bus_exact = -1;
  std::vector<plan::Forecast> matched;   // every candidate, predicted from this request's measurements
  std::vector<plan::Forecast> at_start;  // ... from the basis it started with (empty for a process's first request)
  // The picked OffloadPlan plus its price parts and seam names (Commit 6).
  // Present once the PlanTable pick runs; empty until then (and always empty
  // on the default path, so default telemetry JSON stays unchanged).
  PickedPlanLog picked_plan;
  // rank_candidates' measured-vs-baseline diagnostics (formula gaps,
  // narrower/wider work-axis gaps, combined-step gaps): diagnosis flags only,
  // never ranking inputs. The picked OffloadPlan plus its price parts log here
  // from Step 4 (Commit 6 wires the PlanTable pick). Empty arrays stay out of
  // default JSON so default telemetry is unchanged.
  std::vector<plan::MeasuredTimeDiff> measured_time_diff;
  // Per-request old-vs-new shadow comparison (see PlannerComparison above).
  // Inactive (active=false) by default and omitted from JSON; active with
  // old/new/agrees when FLYX_USE_NEW_PLANNER wires the new selector in
  // shadow beside the old chooser.
  PlannerComparison planner_comparison;
  // The prompt's other execution orders, priced (not candidates: nothing runs them yet): passes of other rows on each
  // path, static (the load's workspace grown) or borrowed (scratch from the unwritten reservation for the prompt), and
  // layer-major MoE (attention in passes, each layer's MoE once over the whole prompt: its cold banks read once).
  struct PromptPlan {
    int path = 0, rows = 0;
    std::string order;  // "passes", "hypothetical_lent", "layer_major"
    double prompt_ms = 0, memory_bytes = 0;
    bool fits = false;
  };
  std::vector<PromptPlan> prompt_plans;
  int current = -1, choice = -1, choice_at_start = -1;
  // The model's inputs (shape, rates, the loaded choice, the calibration, the machine): what replays the forecasts.
  plan::ChooserInputs inputs;
  uint64_t machine = 0;
  flyx_plan_facts facts{};  // the backend's figures at the request's end (the switch clocks among them)
};

// Pass timing bound to the placement that actually ran (telemetry only).
// candidate_id is the actual running placement (including borrow_target when
// a prefill borrow is active), pass_pos/rows/ms are the timed pass, generation
// is the snapshot generation at timing time. Never relabeled post-request.
struct ShadowPassTiming {
  std::string candidate_id;
  int pass_pos = 0;
  int rows = 0;
  double ms = 0;
  uint64_t generation = 0;
};

// Submission-time pass identity and epoch captured before prefill runs;
// finalized on completion only when generation and epoch stayed unchanged.
struct ShadowPassStart {
  std::string candidate_id;
  int pass_pos = 0;
  int rows = 0;
  uint64_t generation = 0;
  uint64_t epoch = 0;
};

// ONE owned, generation-checked snapshot value for shadow. All inputs
// are owned by value; validity is checked by generation equality at capture
// and at use. Wall timings are generation-tagged and filtered to the snap
// generation at ranking time. open_options.options stays nullptr in storage
// (copying would dangle); use resolved_open_options() for a local copy.
struct ShadowSnapshot {
  uint64_t generation = 0;
  bool valid = false;
  int gpu_layers = -1;
  int gpu_experts_per_layer = -1;
  int rows_per_pass = 0;
  interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass;
  interfaces::ColdExpertPath cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  flyx_open_options open_options = {};
  std::string open_options_text;
  uint64_t host_reserved = 0;
  uint64_t ram_reserve = 0;
  plan::HostKeepProfile host_keep_profile{};
  const interfaces::Model* model = nullptr;
  // Single-capture live values (each queried at most once per snapshot).
  std::optional<flyx_memory_info> memory;
  std::optional<os::HostMemory> host_ram;
  std::optional<std::pair<uint64_t, uint64_t>> host_pinned;
  // Producer-level pinned room (ABI 89 free_pinned_ram_bytes): known finite
  // 0..UINT64_MAX-1, UINT64_MAX uncapped, or nullopt unknown. Never guessed
  // from usage == 0.
  std::optional<uint64_t> free_pinned_ram_bytes;
  std::optional<flyx_seq_size> seq_size;
  std::optional<plan::HostMemoryClass> qsa_host_memory_class;
  std::optional<flyx_seq_layout> seq_layout;
  std::optional<flyx_load_estimate> load_estimate;
  std::optional<flyx_plan_facts> plan_facts;
  std::optional<double> pcie_bytes_per_ms;
  std::optional<uint64_t> workspace_bytes;
  std::vector<ShadowPassTiming> wall_timings;
  // Explicit physical per-cell residency (backend-supplied): where present,
  // shadow_memory_entries validates and returns it directly, never inventing
  // first-N IDs for partial MoE/dense residency. Bound to its captured
  // generation and sequence layout so stale observations are never relabeled.
  std::optional<std::vector<plan::MemoryEntry>> observed_entries;
  std::optional<uint64_t> observed_generation;
  std::optional<flyx_seq_layout> observed_layout;
  // Optional per-layer hosted KV copy byte width per position (bytes of the
  // separate low-bit hosted copy written per new token on each layer; empty
  // derives from model descriptor + seq_layout + compact_hosted_copies).
  std::vector<double> layer_host_kv_copy_bytes_per_pos;
  bool compact_hosted_copies = false;
  bool has_full_width_sample = true;
  enum class PlacementSource { unknown, estimated, observed };
  PlacementSource placement_source = PlacementSource::unknown;
  bool has_observed_placement() const { return placement_source == PlacementSource::observed; }
  flyx_open_options resolved_open_options() const {
    flyx_open_options oo = open_options;
    oo.options = open_options_text.c_str();
    return oo;
  }
};

// Captures ONE owned, generation-checked snapshot: reads gen_before, captures
// placement + layout + memory + host_ram + host_pinned + seq_size + seq_layout
// + load_estimate + plan_facts + link_rate (each at most ONCE), verifies
// gen_after == gen_before, copies ONLY base wall_timings with generation ==
// gen_before, sets valid false on mismatch.
ShadowSnapshot capture_live_shadow_snapshot(
    const ShadowSnapshot& base, const flyx_backend_api* api, flyx_bmodel* bm, const flyx_seq_layout& layout,
    int live_experts_override, int live_rows_per_pass, uint64_t live_workspace_bytes,
    const flyx_plan_facts* known_facts, std::optional<double> link_rate_override,
    const std::function<uint64_t()>& read_generation);

// Builds the pure plain-data ObservedSizing serving every shadow caller: all
// inputs come from ONE owned snapshot (zero backend callbacks inside core/plan).
plan::MemoryTable::ObservedSizing make_shadow_observed_sizing(const ShadowSnapshot& snap);
// Pure machine-room AvailableMemory derived from one frozen ShadowSnapshot
// (no callback into backend from core/plan).
std::optional<plan::MemoryTable::AvailableMemory> make_shadow_available_memory(const ShadowSnapshot& snap);
// Strict binding of a QuoteRequest to the exact captured placement and layout.
// All shadow backend callbacks refuse (nullopt) on ANY mismatch.
bool request_matches_shadow_snapshot(const ShadowSnapshot& snap, const plan::QuoteRequest& req);
// Shadow matrix entries honestly derived from ONE owned snapshot: the real
// model matrix (target MoE/dense layers, KV, MTP/drafter/table where present),
// never synthesized. Empty (refused) without a real model.
std::vector<plan::MemoryEntry> shadow_memory_entries(const ShadowSnapshot& snap);
// Real MemorySizeCalculator shape from the snapshot's model, facts, estimate,
// and seq_size. Installed at every shadow call site; never left empty.
plan::MemorySizeCalculator shadow_memory_size_calculator(const ShadowSnapshot& snap);
// The single live quote request for a snapshot (one explicit committed
// session), with kv_fallback_strata covering a negative live strata_from.
plan::QuoteRequest make_shadow_quote_request(const ShadowSnapshot& snap, int kv_fallback_strata);
// Builds the load-time shadow BakedState with shared_row_buffers and exact
// start_candidate_id / end_candidate_id bound to the live stay quote.
plan::BakedState make_load_shadow_baked_state(const ShadowSnapshot& snap, const plan::QuoteRequest& live_req,
                                              const plan::MemoryNeeded& live_quote, int prefill_chunk);

// The engine's chooser state, built at load.
class PlanShadow {
 public:
  // The figures at load.  estimate(options, plain, out): the load's estimate_load with backend options appended (the
  // candidate's path) and, with `plain`, on the drafter-free target.
  using Estimate = std::function<bool(const std::string& options, bool plain, flyx_load_estimate* out)>;
  struct LoadState {
    const flyx_backend_api* api = nullptr;
    flyx_bmodel* bm = nullptr;
    const interfaces::Model* model = nullptr;
    plan::KvTiers tiers;
    const plan::Budget* budget = nullptr;
    int prefill_chunk = 1024, prefill_align = 1, max_ctx = 0, resident_experts = -1;
    bool has_drafter = false, prefill_pinned = false;
    bool kv_fp8 = false;
    bool cuda_storage = false, compact_hosted_copies = false;
    std::optional<uint64_t> auto_switch_room;  // device bytes after reserve, before the target's weights and runtime
    bool loaded_switch_pinned = false;  // a switch pinned by this load's fit, not by the caller
    bool live = false;  // FLYX_PLAN=live: apply what the loaded representation takes between requests
    bool cpu_split_refused = false;  // the load gave the CPU path up beside the drafter (plain decoding's split)
    Estimate estimate;
    std::string calibration_file;  // "" none
    int verbose = 0;
  };
  bool init(const LoadState& s);
  bool active() const { return active_; }
  // Records ONE owned, generation-checked snapshot for request-boundary
  // shadow. Called by the engine behind FLYX_USE_NEW_PLANNER only; default
  // path never calls it and shadow stays inactive.
  void set_shadow_snapshot(ShadowSnapshot snap);
  uint64_t shadow_version() const;
  // Bumps the shadow generation (borrow/return, residency change, live
  // apply, retry/reopen): stale wall timings never bind to a new placement.
  // Only invalidates the snapshot when placement must be re-resolved.
  void advance_shadow_version(bool invalidate_placement = false);
  // Test hook invoked outside mu_ immediately after the shadow L2 quote and before
  // re-locking mu_ to check generation and publish (no-op when unset).
  void run_before_saving_for_test(std::function<void()> hook);

  // A request's bracket: counters at its start; the record at its end (after the backend's request boundary).
  struct Begin {
    flyx_plan_facts facts{};
    bool ok = false;
    std::vector<plan::Layout> layouts;
    std::vector<plan::Forecast> at_start;
    int choice_at_start = -1;
    std::string applied, live_why;  // apply_live's
    uint64_t shadow_version = 0;
    bool prefill_borrowed = false;
    std::vector<ShadowPassTiming> pass_timings;
  };
  Begin begin(const flyx_backend_api* api, flyx_bmodel* bm, int prompt_start, int prompt_rows, int outputs,
              const plan::SessionPlan* session = nullptr);
  // FLYX_PLAN=live, at a request's start with no other request on the model (the caller's quiescence): the best
  // forecast among the plans the loaded representation takes (plan::live_action), against what runs, applied through
  // plan_apply where it differs; each plan applied starts a new epoch.
  void apply_live(const flyx_backend_api* api, flyx_bmodel* bm, Begin* b);
  PlanRecord end(const flyx_backend_api* api, flyx_bmodel* bm, const Begin& b, int prompt_start, int prompt_rows,
                 int passes, double prefill_ms, int rounds, int new_tokens, int rows_sum, double decode_ms);
  PlanRecord last() const;
  const std::vector<plan::Candidate>& candidates() const { return candidates_; }
  const std::vector<plan::Layout>& layouts() const { return layouts_; }
  std::string layouts_text() const;  // for the load's verbose log

 private:
  plan::ForecastRequest shape_of(int prompt_start, int prompt_rows, int outputs) const;
  plan::Layout priced_layout(const flyx_seq_layout& layout, const flyx_seq_size& size, int64_t room_delta = 0) const;
  std::vector<plan::Layout> session_layouts(const flyx_backend_api* api, flyx_bmodel* bm,
                                            const plan::SessionPlan* session) const;
  // The layouts for one request: a borrowed wider pass fits only where its request leaves the scratch unwritten.
  std::vector<plan::Layout> request_layouts(const std::vector<plan::Layout>& layouts, int prompt_start, int prompt_rows,
                                           int outputs) const;
  double borrowable(const plan::Layout& l, int reach) const;
  uint64_t workspace_ = 0;
  int chunk_ = 1024;
  double moe_row_bytes_ = 0;  // a prompt row's MoE buffers (layer-major's scratch)
  bool active_ = false;
  plan::ChooserInputs in_;
  std::vector<plan::Candidate> candidates_;
  std::vector<plan::Layout> layouts_;
  std::vector<flyx_seq_layout> placements_;
  struct KvCache {
    int heads, head_dim;
  };
  std::vector<KvCache> tiered_caches_;
  std::optional<uint64_t> exact_host_row_bytes_;
  int qsa_sink_ = 0;
  bool compact_hosted_copies_ = false;
  int current_ = -1;
  bool live_ = false;
  int applied_ = -1;      // the candidate running: the load's until a plan is applied live
  uint64_t epoch_ = 0;    // plans applied live
  int verbose_ = 0;
  mutable std::mutex mu_;
  plan::Observed basis_;           // the last request's observation
  plan::Layout basis_layout_;       // the layout that supplied the observation
  double rows_ = 1, tokens_per_round_ = 1;
  double outputs_ewma_ = 0;
  PlanRecord last_;
  // ONE owned, generation-checked snapshot for shadow. Default leaves it
  // invalid and request-boundary shadow stays unavailable.
  ShadowSnapshot shadow_snapshot_;
  uint64_t shadow_version_ = 0;
  std::function<void()> before_publish_hook_;
};

// Canonical old-vs-new placement comparison (telemetry only, never a decision).
// Compares the old chooser's Forecast against the winning L2 CandidateQuote on
// canonical axes only: gpu_layers, gpu_experts, device positions, hosted
// copies, KV strata, order, cold path, pass rows, and no borrow. Display
// strings (candidate_name vs candidate_id) never compare. Returns nullopt
// where the old placement is unknown (negative layers/experts, kNoPath or
// unknown cold path).
std::optional<bool> compare_placements(const plan::Forecast& old_choice, int old_gpu_layers,
                                       int old_gpu_experts, interfaces::PrefillOrder old_order,
                                       const plan::MemoryNeeded::CandidateQuote& new_quote);

// One line of a record for the verbose log; its JSON for telemetry and bench records.
std::string plan_record_text(const PlanRecord& r);
// compact: the plan that ran, the pick and the fastest feasible candidate of each decode path (for telemetry polls),
// instead of every candidate (bench records).
std::string plan_record_json(const PlanRecord& r, bool compact = false);

}  // namespace flyx
