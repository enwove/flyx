// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Historical chooser and wire-format fixtures. Production telemetry no longer constructs these records.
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
#include "core/plan/series_bound.h"
#include "flyx/backend_abi.h"

namespace flyx {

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
  // rank_candidates' measured-vs-baseline diagnostics (formula gaps,
  // narrower/wider work-axis gaps, combined-step gaps): diagnosis flags only,
  // never ranking inputs. Empty arrays stay out of default JSON so default
  // telemetry is unchanged.
  std::vector<plan::MeasuredTimeDiff> measured_time_diff;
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
  uint64_t shadow_version() const;
  // Bumps the shadow generation (residency change, live apply, retry/reopen): stale wall timings never bind to a
  // new placement.
  void advance_shadow_version();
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
  uint64_t shadow_version_ = 0;
};

// One line of a record for the verbose log; its JSON for telemetry and bench records.
std::string plan_record_text(const PlanRecord& r);
// compact: the plan that ran, the pick and the fastest feasible candidate of each decode path (for telemetry polls),
// instead of every candidate (bench records).
std::string plan_record_json(const PlanRecord& r, bool compact = false);

}  // namespace flyx
