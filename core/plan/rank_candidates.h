// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L3 candidate ranking (2D offload): dependency-ordered stage scheduling.
//
// L1 SpeedTable (core/plan/speed_table.h) and PR 1's minimal pricing input
// below are the two parallel inputs; L3 only divides work by rates and
// schedules stages by their dependencies, then orders candidates by
// whole-session time. PR 2 owns CandidateQuote and MemoryTable: PR 1 defines
// RankCandidateQuote, the minimal executed-edges input (current_to_prefill,
// prefill, prefill_to_decode, decode, bytes, and quote reference) that PR 2's
// CandidateQuote fills directly after rebase. A candidate carries ONE
// immutable (epoch, quote_id) binding every edge that will actually execute:
// current -> prefill, prefill, prefill -> decode, decode. L3 never rewrites an
// old quote: after prefill, changed resources or source placement get a NEW
// (epoch, quote_id) via requote_decode_after_prefill.
//
// L3 NEVER branches on layer kind: every formula lives in the layer's model
// code (core/interfaces/layer_work.h) and arrives here as LayerWork stages.
// Pass time is the finish of the last stage, never max(GPU, PCIe, CPU).
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "core/plan/speed_table.h"

namespace flyx::plan {

// How L2 counted a quote's bytes: its own formula, a measurement, or a guess.
enum class BytesCountedBy { backend_formula = 0, measurement = 1, estimate = 2 };

// One phase's placement: which layers stay resident with which experts, the
// pass width and order, the cold-expert path, and the KV layout.
struct Placement {
  int gpu_layers = 0;
  int gpu_experts_per_layer = 0;
  int rows_per_pass = 0;
  interfaces::PassOrder order = interfaces::PassOrder::pass_by_pass;
  interfaces::ColdPath cold_path = interfaces::ColdPath::gpu_reads_ram;
  int gpu_kv_positions = 0;
  int cpu_attention_positions = 0;  // KV positions computed on the CPU
  int device_positions = 0;
  int hosted_copies = 0;
  int kv_full_precision_rows = 0;
  bool operator==(const Placement&) const = default;
};
std::string placement_key(const Placement& p);

// One directed switch, proven feasible by L2. Unknown capacity, peak, move,
// or return bytes REFUSES the candidate: estimates never fill them. Move and
// return sizes are optional: an explicit 0 means zero move/return, while a
// missing quote (nullopt) is unknown and never silently reads as 0.
struct SwitchEdgeQuote {
  bool feasible = false;
  Placement from_placement;
  Placement to_placement;
  std::optional<uint64_t> coexistence_peak_bytes;  // nullopt: unknown peak
  bool kv_stays_in_place = false;
  uint64_t kv_move_bytes = 0;
  uint64_t kv_staging_bytes = 0;
  std::optional<uint64_t> download_bytes;  // nullopt: unknown move
  std::optional<uint64_t> upload_bytes;    // nullopt: unknown move
  std::optional<uint64_t> return_bytes;    // VRAM to hand back; nullopt: unknown
  bool needs_drain = false;
  bool needs_rebuild = false;
  bool needs_graph_capture = false;
  bool capacity_known = false;  // false: unknown, the edge is refused
};

// One phase's quote: the placement, its fit, its bytes, the weight-streaming
// buffer pool, and the per-pass (prefill) or per-round (decode) layer work.
struct PhaseQuote {
  Placement placement;
  bool capacity_known = false;
  bool fits = false;
  uint64_t device_bytes = 0;
  uint64_t host_pinned_bytes = 0;
  uint64_t host_pageable_bytes = 0;
  uint64_t workspace_bytes = 0;
  int buffer_count = 0;  // weight-streaming buffer pool slots
  std::vector<interfaces::LayerWork> layers;  // one LayerWork per layer
  int rows = 0;          // rows this phase prices (prefill prompt / decode round width)
  int context_pos = 0;   // first row's context position
};

// ONE candidate's minimal pricing input (PR 1): ONE immutable
// (epoch, quote_id) binding every edge that will actually execute. Zero rate
// fields live here: all rates live solely in SpeedTable.
struct RankCandidateQuote {
  uint64_t epoch = 0;
  std::string quote_id;
  std::string candidate_id;
  BytesCountedBy bytes_counted_by = BytesCountedBy::backend_formula;
  // Present whenever current_placement != prefill.placement.
  std::optional<SwitchEdgeQuote> current_to_prefill;
  PhaseQuote prefill;
  // Present whenever prefill.placement != decode.placement.
  std::optional<SwitchEdgeQuote> prefill_to_decode;
  PhaseQuote decode;
};

// After prefill, changed resources or source placement re-price the remaining
// decode, the switch peak, and the return reservation under a NEW
// (epoch, quote_id). The OLD quote is never mutated in place; the caller
// re-checks the gates on the new quote before executing it.
RankCandidateQuote requote_decode_after_prefill(const RankCandidateQuote& old, PhaseQuote new_decode,
                                                std::optional<SwitchEdgeQuote> new_edge, uint64_t new_epoch,
                                                std::string new_quote_id);

// The workload a ranking prices: prompt rows from the reused prefix, plus the
// remaining decode tokens. remaining_decode is the shortest justified
// remainder (what is planned from this switch point to the next reselection
// boundary or request end), NEVER the output cap.
struct RankWorkload {
  int prompt_rows = 0;
  int reused_prefix = 0;
  int remaining_decode = 0;
  int decode_rows = 1;          // decode rows a round (1 + drafts)
  double tokens_per_round = 1;  // measured yield a round
  bool operator==(const RankWorkload&) const = default;
};

// The three execution gates: the decode floor plus the two relative bars
// against the same chat baseline. All three are keyed into
// BestCandidateTable, so a table built for a lower floor is never reused for
// a higher one.
struct RankGates {
  double min_tokens_per_second = 0;          // 0: no decode floor
  double chat_decode_ms_per_token = 0;       // baseline; 0: bar inactive
  double chat_ttft_ms = 0;                   // baseline; 0: bar inactive
  bool operator==(const RankGates&) const = default;
};

// One ranked offload candidate: the prefill and decode placements it was
// priced on, plus the priced totals. whole_ms/prefill_ms stay disengaged
// (null) only where a pass lacked evidence; ranked output never holds them
// that way.
struct OffloadCandidate {
  std::string candidate_id;
  uint64_t quote_epoch = 0;
  std::string quote_id;
  Placement prefill;  // the priced prefill placement
  Placement decode;   // the priced decode placement
  int gpu_layers = 0;
  int gpu_experts_per_layer = 0;
  int rows_per_pass = 0;
  std::optional<double> whole_ms;
  std::optional<double> prefill_ms;  // priced passes' dependency-ordered sum
  double decode_ms = 0;
  double switch_ms = 0;
  double ttft_ms = 0;       // real path to the first token
  double ms_per_token = 0;  // priced decode round divided by tokens_per_round
  bool has_estimates = false;         // any physics_estimate in the price
  bool authorized_for_execution = false;  // proven by measurement or a provable conservative bound
  bool timing_looks_wrong = false;    // a formula-vs-measurement gap (diagnosis only)
  bool covered = false;               // every stage priced by measurement
  bool operator==(const OffloadCandidate&) const = default;
};
std::string offload_candidate_name(const OffloadCandidate& p);

// A refused candidate and why: unknown quotes, over budget, the gates, or an
// incomplete estimate. Unknown-quote refusals are what shadow watches for.
struct RejectedCandidate {
  std::string candidate_id;
  std::string reason;
};

// One timing anomaly: a wider width slower per row than a narrower one in the
// same scope (unphysical: less amortization must not cost more a row), or a
// formula-vs-measurement gap on a matching sample (the ranking uses the
// measurement; the gap is recorded to locate the slow step). Either is a
// diagnosis flag only and never changes the order.
struct WiderIsSlower {
  std::string scope;
  std::string candidate_id;  // the placement or candidate compared
  std::optional<int> pass_pos;
  int narrower_rows = 0;
  int wider_rows = 0;
  double narrower_ms_per_row = 0;
  double wider_ms_per_row = 0;
  std::string stage_id;  // formula-gap anomalies: the mismatching stage
  double formula_ms = 0;
  double measured_ms = 0;
  bool is_formula_gap = false;
  bool operator==(const WiderIsSlower&) const = default;
};

// Everything one rank_candidates call prices.
struct RankInputs {
  SpeedTable speed;
  std::vector<RankCandidateQuote> candidates;  // L2 fake quotes in PR1
  RankWorkload workload;
  RankGates gates;
  Placement current_placement;
  bool has_current = false;
  int cpu_threads = 1;  // CPU pool sharing parallel expert items
};

// All feasible, fully quoted candidates, cheapest first (strict whole_ms
// order, exact ties by stable candidate_id). Estimates (physics_estimate) ARE
// ranked, labeled has_estimates = true. A candidate needing an unknown
// required rate or fixed cost is reported in refused as an incomplete
// estimate, never ranked. Whole-pass measurements only cross-check the
// formula and never split into per-layer GPU time.
std::vector<OffloadCandidate> rank_candidates(const RankInputs& in,
                                              std::vector<RejectedCandidate>* refused = nullptr,
                                              std::vector<WiderIsSlower>* anomalies = nullptr);

// "Next stretch" anti-flap: switch only where the conservative net saving is
// positive. incremental_return_ms excludes any return cost already inside
// switch_ms (zero double deduction).
struct SwitchEval {
  bool should_switch = false;
  double conservative_net_saving = 0;
  double stay_ms = 0;
  double switch_plan_ms = 0;
  double switch_ms = 0;
  double incremental_return_ms = 0;
  double estimate_error_ms = 0;
};
SwitchEval evaluate_switch(double stay_ms, double switch_plan_ms, double switch_ms, double incremental_return_ms,
                           double estimate_error_ms);

// The L3 lookup table: an immutable, bucketed short list built in the
// background. Keyed by speed-table version, quote epoch, current placement,
// workload, and ALL THREE gates.
struct BestCandidateTable {
  uint64_t speed_table_version = 0;
  uint64_t quote_epoch = 0;
  Placement current_placement;
  bool has_current = false;
  RankWorkload workload;  // the build workload (bucket grid anchor)
  RankGates gates;
  int bucket_rows = 1024;  // prompt_rows per bucket
  struct Entry {
    std::string candidate_id;
    uint64_t quote_epoch = 0;
    std::string quote_id;
    Placement prefill;  // the priced prefill placement
    Placement decode;   // the priced decode placement
    int rows_per_pass = 0;
    double fixed_ms = 0;    // switch + decode at build (prompt-independent)
    double per_row_ms = 0;  // prefill per prompt row at build
    bool has_estimates = false;
    bool authorized_for_execution = false;
  };
  struct Bucket {
    int prompt_lo = 0;  // [prompt_lo, prompt_hi)
    int prompt_hi = 0;
    std::vector<Entry> entries;  // bounded short list (<= 4)
  };
  std::vector<Bucket> buckets;
  bool valid = false;
};
inline constexpr int kPickMaxSteps = 24;  // fixed lookup bound (never a full scan)

// Builds the table from a ranking: each bucket keeps its own top-4 by the
// fixed/per-row cost models evaluated at that bucket's endpoints, for inline
// evaluation at lookup.
BestCandidateTable build_best_candidate_table(const std::vector<OffloadCandidate>& ranked, const RankInputs& in,
                                              int bucket_rows = 1024, int max_prompt_rows = 8192);

struct PickQuery {
  RankWorkload workload;
  RankGates gates;
  Placement current_placement;
  bool has_current = false;
  uint64_t speed_table_version = 0;
  uint64_t quote_epoch = 0;
};

struct PickResult {
  bool valid = false;
  const char* reason = "";  // static text only: no allocation
  int bucket = -1;          // table bucket the query landed in
  int entry = -1;           // winning entry inside that bucket
  uint64_t quote_epoch = 0;
  // A view into the winning immutable table entry's quote_id: zero heap
  // allocations, noexcept preserved.
  std::string_view quote_id;
  int steps_taken = 0;  // bounded: steps_taken <= kPickMaxSteps, no full scan
};

// Microsecond lookup: validates the full key (a lower min_tokens_per_second
// or different relative gates never reuse the table), lands in one bucket,
// and evaluates its short list inline. Zero heap allocations.
PickResult pick_candidate(const BestCandidateTable& table, const PickQuery& q) noexcept;
const BestCandidateTable::Entry* pick_entry(const BestCandidateTable& table, const PickResult& r) noexcept;

}  // namespace flyx::plan
