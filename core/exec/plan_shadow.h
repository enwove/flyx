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
#include "core/plan/rank_candidates.h"
#include "flyx/backend_abi.h"

namespace flyx {

// Per-request old-vs-new shadow comparison (Track A P1-P3, behind
// FLYX_USE_NEW_PLANNER; default path leaves it inactive and omits it from
// JSON so existing plan_shadow_json_test and default telemetry stay
// unchanged). old_choice is the old chooser's pick (chosen), new_choice the
// new selector's top candidate_id where a real rank_candidates pick exists
// (empty where the new planner has not produced one, refused, or quotes were
// unavailable), agrees is nullopt until a real comparison exists, status is
// "unknown" (or "unavailable" with a reason) until then, and active marks
// where the new planner ran. Never copies old_choice into new_choice and
// never reports agrees true without a real pick.
struct PlannerComparison {
  std::string old_choice;
  std::string new_choice;
  std::optional<bool> agrees;  // nullopt until a real new-planner result
  std::string status = "unknown";  // "unknown", "unavailable", "agrees", "differs"
  bool active = false;
  bool operator==(const PlannerComparison&) const = default;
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
  // rank_candidates' top-3 for this request's candidate (P0: recorded, not wired).
  // P1 fills it when the load path calls the selector; the old chooser above
  // stays the decision until then, so this changes no routing. Empty today.
  std::vector<plan::OffloadCandidate> top_candidates;
  // rank_candidates' refusals (candidate plus reason: unknown quotes, scope, or
  // budget/decode filters), so a future shadow writer can carry what the
  // selector would not rank. P0 leaves it empty with top_candidates.
  std::vector<plan::RejectedCandidate> rejected_candidates;
  // rank_candidates' wider-is-slower measurements (a wider width timed slower per row
  // than a narrower one in the same scope): diagnosis flags only, never
  // ranking inputs. P0 leaves it empty with top_candidates.
  std::vector<plan::WiderIsSlower> wider_is_slower;
  // Per-request old-vs-new shadow comparison (see PlannerComparison above).
  // Inactive (active=false) by default and omitted from JSON; active with
  // old/new/agrees when FLYX_USE_NEW_PLANNER wires the new selector in
  // shadow beside the old chooser.
  PlannerComparison planner_comparison;
  // The prompt's other execution orders, priced (not candidates: nothing runs them yet): passes of other rows on each
  // path, static (the load's workspace grown) or lent (scratch from the unwritten reservation for the prompt), and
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
  // P6: records the load-time resolved new-planner placement plus the owned
  // load snapshot inputs needed for request-boundary interim quotes. Called
  // by the engine behind FLYX_USE_NEW_PLANNER only; default path never calls
  // it and request-boundary shadow stays inactive. All snapshot inputs are
  // owned by value (copied), never capturing load_impl stack locals. Wall
  // quotes are the load's actual measured probe wall samples by value.
  void set_new_planner_resolved(int layers, int experts, plan::PrefillOrder order, plan::ColdExpertPath path,
                                flyx_open_options open_options, std::string open_options_text,
                                uint64_t host_reserved, uint64_t ram_reserve, plan::HostKeepProfile host_keep_profile,
                                std::vector<plan::StartupMeasurements::Quote> wall_quotes);

  // A request's bracket: counters at its start; the record at its end (after the backend's request boundary).
  struct Begin {
    flyx_plan_facts facts{};
    bool ok = false;
    std::vector<plan::Layout> layouts;
    std::vector<plan::Forecast> at_start;
    int choice_at_start = -1;
    std::string applied, live_why;  // apply_live's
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
  plan::RequestShape shape_of(int prompt_start, int prompt_rows, int outputs) const;
  plan::Layout priced_layout(const flyx_seq_layout& layout, const flyx_seq_size& size, int64_t room_delta = 0) const;
  std::vector<plan::Layout> session_layouts(const flyx_backend_api* api, flyx_bmodel* bm,
                                            const plan::SessionPlan* session) const;
  // The layouts for one request: a lent wider pass fits only where its request leaves the scratch unwritten.
  std::vector<plan::Layout> request_layouts(const std::vector<plan::Layout>& layouts, int prompt_start, int prompt_rows,
                                           int outputs) const;
  double lendable(const plan::Layout& l, int reach) const;
  uint64_t workspace_ = 0;
  int chunk_ = 1024;
  double moe_row_bytes_ = 0;  // a prompt row's MoE buffers (layer-major's scratch)
  bool active_ = false;
  // P6: load-time resolved new-planner placement for request-boundary shadow
  // (real, never invented). Set behind FLYX_USE_NEW_PLANNER only; default
  // path leaves it inactive (-1) and request-boundary shadow stays unavailable.
  int new_planner_layers_ = -1;
  int new_planner_experts_ = -1;
  plan::PrefillOrder new_planner_order_ = plan::PrefillOrder::pass_by_pass;
  plan::ColdExpertPath new_planner_cold_path_ = plan::ColdExpertPath::gpu_reads_ram;
  // P6: owned load snapshot inputs for request-boundary interim quotes (copied
  // by value, never stack captures). The open options text owns the options
  // string set on the copied struct at use time. Wall quotes are the load's
  // actual measured probe wall samples by value.
  flyx_open_options new_planner_open_ = {};
  std::string new_planner_open_text_;
  std::vector<plan::StartupMeasurements::Quote> new_planner_wall_quotes_;
  uint64_t new_planner_host_reserved_ = 0;
  uint64_t new_planner_ram_reserve_ = 0;
  plan::HostKeepProfile new_planner_host_keep_;
  const interfaces::Model* model_ = nullptr;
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
};

// Canonical old-vs-new placement comparison (telemetry only, never a decision).
// Compares the old chooser's Forecast against the winning L2 CandidateQuote on
// canonical axes only: gpu_layers, gpu_experts, device positions, hosted
// copies, KV strata, order, cold path, pass rows, and no borrow. Display
// strings (candidate_name vs candidate_id) never compare. Returns nullopt
// where the old placement is unknown (negative layers/experts, kNoPath or
// unknown cold path).
std::optional<bool> canonical_placements_match(const plan::Forecast& old_choice, int old_gpu_layers,
                                               int old_gpu_experts, plan::PrefillOrder old_order,
                                               const plan::MemoryNeeded::CandidateQuote& new_quote);

// One line of a record for the verbose log; its JSON for telemetry and bench records.
std::string plan_record_text(const PlanRecord& r);
// compact: the plan that ran, the pick and the fastest feasible candidate of each decode path (for telemetry polls),
// instead of every candidate (bench records).
std::string plan_record_json(const PlanRecord& r, bool compact = false);

}  // namespace flyx
