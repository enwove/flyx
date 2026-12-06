// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L3 candidate ranking (2D offload): dependency-ordered stage scheduling.
//
// L1 SpeedTable (core/plan/speed_table.h) and PR 1's minimal pricing input
// below are the two parallel inputs; L3 prices compute/kernel stages ONLY
// from measured samples (exact or two-rule work-axis bound) and transfer
// stages ONLY from measured transfer rates + measured fixed costs, schedules
// stages by their dependencies, then orders candidates by whole-session time.
// Peak hardware rates live separately in DiagnosticPeakRates and are strictly
// diagnostic-only (roofline comparison only; never a time source or veto).
// the bill fields on rebase: ONE type, ONE name, zero copy/view type. A
// candidate carries ONE immutable (epoch, quote_id) binding every edge that
// will actually execute: current -> prefill, prefill, prefill -> decode,
// decode. L3 never rewrites an old quote: after prefill, changed resources
// or source placement get a NEW (epoch, quote_id) via
// quote_decode_again_after_prefill.
//
// L3 NEVER branches on layer kind: every formula lives in the layer's model
// code (core/interfaces/layer_work.h) and arrives here as LayerWork stages.
// Pass time is the finish of the last stage, never max(GPU, PCIe, CPU).
//
// Correctness over latency, always: every executed pass and decode interval
// is priced from its OWN scoped quote (its own layers with their true rows
// and context positions), never by replaying another pass's work or by
// extrapolating one decode round. Execution needs separate proof: measured
// elapsed time (or a proven conservative bound) plus an issued quote
// reference. A formula fed with measured rates is still a formula estimate.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "core/plan/speed_table.h"

namespace flyx::plan {

// One phase's placement: which layers stay resident with which experts, the
// pass width and order, the cold-expert path, and the KV layout.
struct Placement {
  int gpu_layers = 0;
  int gpu_experts_per_layer = 0;
  int rows_per_pass = 0;
  interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass;
  interfaces::ColdExpertPath cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  int gpu_kv_positions = 0;
  int cpu_attention_positions = 0;  // KV positions computed on the CPU
  int device_positions = 0;
  int hosted_copies = 0;
  int kv_full_precision_rows = 0;
  bool operator==(const Placement&) const = default;
};
std::string make_placement_id(const Placement& p);

// One directed switch, proven feasible by L2. Unknown capacity, peak, move,
// return, or KV bytes REFUSE the candidate: estimates never fill them. Move
// and return sizes are optional: an explicit 0 means zero move/return, while
// a missing quote (nullopt) is unknown and never silently reads as 0. KV
// that moves is never confused with KV that stays: where it does not stay in
// place, the download (GPU->host), upload (host->GPU), and staging (host RAM
// copy) sizes must all be engaged.
struct PlacementChangeQuote {
  bool feasible = false;
  Placement from_placement;
  Placement to_placement;
  std::optional<uint64_t> coexistence_peak_bytes;  // nullopt: unknown peak
  std::optional<uint64_t> download_bytes;          // weights D2H; nullopt: unknown move
  std::optional<uint64_t> upload_bytes;            // weights H2D; nullopt: unknown move
  std::optional<uint64_t> return_bytes;            // VRAM to hand back; nullopt: unknown
  HostMemoryClass download_memory_class = HostMemoryClass::pinned;
  HostMemoryClass upload_memory_class = HostMemoryClass::pinned;
  bool kv_stays_in_place = false;
  std::optional<uint64_t> kv_download_bytes;  // KV GPU->host; nullopt: unknown
  std::optional<uint64_t> kv_upload_bytes;    // KV host->GPU; nullopt: unknown
  std::optional<uint64_t> kv_staging_bytes;   // KV host RAM staging copy; nullopt: unknown
  HostMemoryClass kv_download_memory_class = HostMemoryClass::pinned;
  HostMemoryClass kv_upload_memory_class = HostMemoryClass::pinned;
  bool needs_drain = false;
  bool needs_rebuild = false;
  bool needs_graph_capture = false;
  bool capacity_known = false;  // false: unknown, the edge is refused
  // Whether this transition executes before the first token is delivered
  // (e.g., end_prefill_loan at core/exec/generation.cpp:648-663). False for
  // post-delivery transitions so TTFT prices only pre-delivery work.
  bool runs_before_first_token = false;
  // Separate execution proof for the edge: an explicit measured elapsed time
  // (which a proven conservative bound may certify, never an unmeasured
  // formula), or an explicit zero move with zero drain/rebuild/capture.
  // A formula fed with measured rates is still an estimate, never proof.
  std::optional<double> measured_elapsed_ms;
  bool operator==(const PlacementChangeQuote&) const = default;
};

// One prefill pass's own scoped quote: its rows, context, and layers. Every
// pass carries its OWN layers with their true rows and context_pos: L3
// prices each pass's own work, never replays pass 0's work for a tail chunk.
struct PassWorkQuote {
  int context_pos = 0;  // first row's context position
  int rows = 0;         // rows this pass computes
  std::vector<interfaces::LayerWork> layers;  // one LayerWork per layer, with matching rows & context_pos
};

// One decode interval's own scoped quote: its context span, round width,
// speculative yield, and layers. Every interval carries its OWN layers with
// the interval's growing context: L3 prices each interval's round directly,
// never extrapolates one decode round.
struct DecodeIntervalQuote {
  int context_begin = 0;  // first context position of the interval
  int context_end = 0;    // one past the last context position
  int decode_rows = 0;    // rows a round (1 + drafts)
  double tokens_per_round = 0;  // measured yield a round
  std::vector<interfaces::LayerWork> layers;  // one LayerWork per layer for this interval's round
};

// One phase's quote: the placement, its fit, its bytes, the L2-quoted
// weight-streaming buffer pool, and the scoped execution quotes. buffer_count
// is optional: where any stage waits for a weight buffer, a missing (nullopt)
// or zero quote refuses the candidate; it is never invented.
struct PhaseQuote {
  Placement placement;
  bool capacity_known = false;
  bool fits = false;
  uint64_t device_bytes = 0;
  uint64_t host_pinned_bytes = 0;
  uint64_t host_pageable_bytes = 0;
  uint64_t workspace_bytes = 0;
  std::optional<int> buffer_count;  // weight-streaming buffer pool slots; nullopt: unknown
  std::vector<PassWorkQuote> passes;                // prefill: exact cover of the prompt span
  std::vector<DecodeIntervalQuote> decode_intervals;  // decode: exact cover of the decode span
};

// L2-issued quote reference: ONLY L2's MemoryTable (PR 2) or PR 1's explicit
// test-access friend helper can mint an IssuedQuote. QuoteIssuer is sealed
// (`final` with private constructor and private factory methods) so arbitrary
// callers cannot derive from it, construct it, or forge replacement quotes.
class MemoryTable;
struct QuoteIssuerTestAccess;
class QuoteIssuer;

class IssuedQuote {
 public:
  // Unissued reference (epoch 0, empty quote_id): never authorizes.
  IssuedQuote() = default;

  uint64_t epoch() const { return epoch_; }
  const std::string& quote_id() const { return quote_id_; }
  bool valid() const { return issued_ && epoch_ > 0 && !quote_id_.empty(); }
  bool is_replacement() const { return is_replacement_; }
  int bound_remaining_decode_tokens() const { return bound_remaining_decode_tokens_; }

  bool matches_replacement(const Placement& prefill_placement, const PhaseQuote& new_decode,
                           const std::optional<PlacementChangeQuote>& new_edge,
                           int remaining_decode_tokens) const;
  bool operator==(const IssuedQuote&) const = default;

 private:
  struct BoundStageBill {
    int layer_index = 0;
    interfaces::WorkStage::Device device = interfaces::WorkStage::Device::gpu;
    flyx_dtype precision = FLYX_DT_BF16;
    HostMemoryClass host_memory_class = HostMemoryClass::pinned;
    double bytes = 0;
    double flops = 0;
    bool operator==(const BoundStageBill&) const = default;
  };
  struct BoundDecodeInterval {
    int context_begin = 0;
    int context_end = 0;
    int decode_rows = 0;
    double tokens_per_round = 0;
    size_t layer_count = 0;
    double total_kv_writeback_bytes = 0;
    double total_gpu_pcie_kv_bytes = 0;
    double total_cpu_ram_kv_bytes = 0;
    std::vector<BoundStageBill> stages;
    bool operator==(const BoundDecodeInterval&) const = default;
  };
  struct BoundPhaseBills {
    bool capacity_known = false;
    bool fits = false;
    uint64_t device_bytes = 0;
    uint64_t host_pinned_bytes = 0;
    uint64_t host_pageable_bytes = 0;
    uint64_t workspace_bytes = 0;
    std::optional<int> buffer_count;
    std::vector<BoundDecodeInterval> intervals;
    bool operator==(const BoundPhaseBills&) const = default;
  };

  static BoundPhaseBills summarize_decode(const PhaseQuote& decode);

  friend class QuoteIssuer;
  IssuedQuote(uint64_t epoch, std::string quote_id, bool is_replacement, std::string bound_prefill_id,
              std::string bound_decode_id, bool has_bound_edge, std::optional<PlacementChangeQuote> bound_edge,
              int bound_remaining_decode_tokens, std::optional<BoundPhaseBills> bound_decode_bills)
      : issued_(true),
        is_replacement_(is_replacement),
        epoch_(epoch),
        quote_id_(std::move(quote_id)),
        bound_prefill_id_(std::move(bound_prefill_id)),
        bound_decode_id_(std::move(bound_decode_id)),
        has_bound_edge_(has_bound_edge),
        bound_edge_(std::move(bound_edge)),
        bound_remaining_decode_tokens_(bound_remaining_decode_tokens),
        bound_decode_bills_(std::move(bound_decode_bills)) {}

  bool issued_ = false;
  bool is_replacement_ = false;
  uint64_t epoch_ = 0;
  std::string quote_id_;
  std::string bound_prefill_id_;
  std::string bound_decode_id_;
  bool has_bound_edge_ = false;
  std::optional<PlacementChangeQuote> bound_edge_;
  int bound_remaining_decode_tokens_ = 0;
  std::optional<BoundPhaseBills> bound_decode_bills_;
};

// Sealed L2 quote-issuing authority: `final` with private constructor and
// private methods so only L2's MemoryTable (and PR 1's QuoteIssuerTestAccess
// friend helper) can issue quotes.
class QuoteIssuer final {
 private:
  QuoteIssuer() = default;
  QuoteIssuer(const QuoteIssuer&) = delete;
  QuoteIssuer& operator=(const QuoteIssuer&) = delete;

  static IssuedQuote issue_quote(uint64_t epoch, std::string quote_id);
  static IssuedQuote issue_replacement_quote(uint64_t epoch, std::string quote_id,
                                             const Placement& prefill_placement, const PhaseQuote& new_decode,
                                             const std::optional<PlacementChangeQuote>& new_edge,
                                             int remaining_decode_tokens);

  friend class MemoryTable;
  friend struct QuoteIssuerTestAccess;
};

// ONE candidate's minimal pricing input (PR 1): ONE immutable (epoch,
// quote_id) binding every edge that will actually execute. Zero rate fields
// live here: all rates live solely in SpeedTable.
struct CandidateQuote {
  uint64_t epoch = 0;
  std::string quote_id;
  IssuedQuote issued_quote;
  std::string candidate_id;
  interfaces::BytesCountedBy bytes_counted_by = interfaces::BytesCountedBy::backend_formula;
  // Present whenever current_placement != prefill.placement.
  std::optional<PlacementChangeQuote> current_to_prefill;
  PhaseQuote prefill;
  // Present whenever prefill.placement != decode.placement.
  std::optional<PlacementChangeQuote> prefill_to_decode;
  PhaseQuote decode;
};

// After prefill, changed resources or source placement re-price the remaining
// decode, the switch peak, and the return reservation under a NEW
// L2-issued IssuedQuote bound to the new edge and remaining decode work. The
// OLD quote is never mutated in place; the caller re-checks the gates on the
// new quote before executing it. An invalid, unissued, stale, reused, or
// mismatched reissue returns nullopt and leaves the old quote untouched.
std::optional<CandidateQuote> quote_decode_again_after_prefill(const CandidateQuote& old, PhaseQuote new_decode,
                                                           std::optional<PlacementChangeQuote> new_edge,
                                                           int remaining_decode_tokens,
                                                           IssuedQuote replacement_quote);

// The workload a ranking prices: prompt rows from the reused prefix, plus the
// remaining decode tokens. remaining_decode_tokens is the shortest justified
// remainder (what is planned from this switch point to the next reselection
// boundary or request end), NEVER the output cap.
struct RequestWork {
  int prompt_rows = 0;
  int reused_prefix = 0;
  int remaining_decode_tokens = 0;
  int decode_rows = 1;          // decode rows a round (1 + drafts)
  double tokens_per_round = 0;  // measured yield a round (0: decode geometry comes from the intervals)
  bool operator==(const RequestWork&) const = default;
};

// The three execution gates: the decode floor plus the two relative bars
// against the same chat baseline. All three are keyed into
// BestCandidateTable, so a table built for a lower floor is never reused for
// a higher one.
struct SpeedLimits {
  double min_tokens_per_second = 0;          // 0: no decode floor
  double chat_decode_ms_per_token = 0;       // baseline; 0: bar inactive
  double chat_ttft_ms = 0;                   // baseline; 0: bar inactive
  bool operator==(const SpeedLimits&) const = default;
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
  double ms_per_token = 0;  // priced decode divided by its yield (average over the decode span)
  bool has_estimates = false;         // any formula estimate in the price
  bool authorized_for_execution = false;  // proven by measurement or a provable conservative bound
  bool timing_looks_wrong = false;    // a formula-vs-measurement gap (diagnosis only)
  bool all_stage_times_measured = false;  // every stage priced by measurement or proven bound
  // Work-axis conservative bounds used when pricing stages from neighbouring
  // measured points (populated only where a range/extrapolated bound applied).
  struct StageTimeBound {
    std::string stage_id;
    int layer_index = -1;
    std::string kernel;
    double work = 0;
    double bound_ms = 0;
    double linear_interp_ms = 0;  // info-only linear interpolation between neighbours (0 outside span)
    std::string bound_from_samples;
    bool operator==(const StageTimeBound&) const = default;
  };
  std::vector<StageTimeBound> stage_time_bounds;
  // Exact originating input key stamped at ranking time (verified by every
  // BestCandidateTable builder; never relabeled). DiagnosticPeakRates are
  // excluded because peak rates never affect ranking, gates, or authorization.
  int cpu_threads = 0;
  uint64_t speed_table_version = 0;
  SpeedLimits speed_limits;
  RequestWork request_work;
  Placement current_placement;
  bool has_current_placement = false;
  bool operator==(const OffloadCandidate&) const = default;
};
std::string offload_candidate_name(const OffloadCandidate& p);

// A refused candidate and why: unknown quotes, over budget, the gates, or an
// incomplete estimate. Unknown-quote refusals are what shadow watches for.
struct RejectedCandidate {
  std::string candidate_id;
  std::string reason;
};

// MeasuredTimeDiff: diagnosis record when a measured elapsed time differs from
// its baseline beyond the measured spread:
// - compared_with == formula: measured stage/layer/pass vs formula at same work.
// - compared_with == narrower_pass: larger-work / wider point in one exact scope
//   violates rule (b) (higher ms/work than smaller work) or rule (a) (lower
//   total ms than smaller work).
// - compared_with == combined_steps (pending owner confirmation): whole-pass
//   measurement vs step-schedule build beyond measured spread.
// Diagnosis only — never changes candidate order, excludes, or narrows.
// With < 2 samples there is no verdict: has_enough_samples is false and only the
// ratio is reported.
struct MeasuredTimeDiff {
  enum class ComparedWith { formula = 0, narrower_pass = 1, combined_steps = 2 };

  ComparedWith compared_with = ComparedWith::formula;
  std::string scope;
  std::string candidate_id;
  std::optional<int> pass_pos;
  std::string stage_id;  // the mismatching stage (or "layer:N" / "pass")
  double formula_ms = 0;  // formula estimate (formula) or scheduled step-sum (combined_steps)
  double measured_ms = 0;
  double ratio = 0;  // measured_ms / baseline (or wider_ms_per_row / narrower_ms_per_row)
  double spread_ms = 0;
  int sample_count = 0;
  bool has_enough_samples = false;  // true only where >= 2 samples so spread can judge
  int narrower_rows = 0;
  int wider_rows = 0;
  double narrower_ms_per_row = 0;
  double wider_ms_per_row = 0;
  double narrower_work = 0;
  double wider_work = 0;
  bool operator==(const MeasuredTimeDiff&) const = default;
};

// Strictly diagnostic-only peak hardware limits (used ONLY for
// MeasuredTimeDiff with compared_with = formula to show how far a measured
// kernel is from the hardware roofline, and for the transfer physics floor
// below). NEVER a time source or veto for ranking, gates, execution
// authorization, or lookup tables.
struct DiagnosticPeakRates {
  double vram_bytes_per_ms = 0;
  double ram_bytes_per_ms = 0;
  double gpu_flops_per_ms = 0;
  int gpu_flops_dtype = FLYX_DT_BF16;
  double cpu_flops_per_ms = 0;  // per thread
  int cpu_flops_dtype = FLYX_DT_BF16;
  double pcie_bytes_per_ms = 0;  // peak PCIe bus rate (0: unknown, no physics floor)
  bool operator==(const DiagnosticPeakRates&) const = default;
};

// The ONLY valid lower bound on a transfer is physics: bytes / peak_bus_rate
// from DiagnosticPeakRates (Fix 7). A measured point is NOT a lower bound and
// an extrapolated upper bound is NOT a lower bound either. Returns 0 where the
// peak rate is unknown (no floor can be judged). Peak rates are allowed here
// strictly as an evidence sanity check, NEVER for pricing.
double physical_min_transfer_ms(double bytes, const DiagnosticPeakRates& peaks);

// Everything one rank_candidates call prices. SpeedTable carries ALL measured
// stage times, measured transfer rates (PcieRates, disk, shared RAM), and
// measured fixed costs. diagnostic_peaks is strictly optional and
// diagnostic-only (roofline comparison only; zero effect on ranking, gates,
// or authorization).
struct RankInputs {
  SpeedTable speed;
  std::optional<DiagnosticPeakRates> diagnostic_peaks;
  std::vector<CandidateQuote> candidates;  // L2 fake quotes in PR1
  RequestWork request_work;
  SpeedLimits speed_limits;
  Placement current_placement;
  bool has_current_placement = false;
  int cpu_threads = 1;  // CPU pool sharing parallel expert items
};

// All feasible, fully quoted, fully measured candidates, cheapest first
// (strict whole_ms order, exact ties by stable candidate_id). A stage with no
// measured point or bound in its exact scope (or an unmeasured transfer rate /
// fixed cost) is refused with its unmeasured scope named. Whole-pass wall
// measurements matching exact interval and complete stage signature replace the
// pass's scheduled steps once unless shorter than the pass's measured transfer
// bus floor (physics contradiction), and never split into per-layer GPU time.
std::vector<OffloadCandidate> rank_candidates(const RankInputs& in,
                                              std::vector<RejectedCandidate>* refused = nullptr,
                                              std::vector<MeasuredTimeDiff>* measured_time_diffs = nullptr);

// "Next stretch" anti-flap: switch only where the conservative net saving is
// positive. incremental_return_ms excludes any return cost already inside
// switch_ms (zero double deduction). remaining_tokens is the explicit stretch
// the switch is planned over. Any negative or non-finite numeric input (or
// non-positive remaining_tokens) invalidates the evaluation: valid = false,
// should_switch = false. In particular a negative estimate_error_ms never
// makes a losing switch pass.
struct SwitchSaving {
  bool valid = false;
  bool should_switch = false;
  double conservative_net_saving = 0;
  int remaining_tokens = 0;
  double stay_ms = 0;
  double switch_plan_ms = 0;
  double switch_ms = 0;
  double incremental_return_ms = 0;
  double estimate_error_ms = 0;
};
SwitchSaving evaluate_switch(int remaining_tokens, double stay_ms, double switch_plan_ms, double switch_ms,
                           double incremental_return_ms, double estimate_error_ms);

// One proven linear cost piece of a candidate over an exact prompt interval:
// the offline-built lower-envelope segment [prompt_lo, prompt_hi] with THAT
// interval's own proven cost model and authorization. Authorization never
// bleeds across intervals: each piece carries its own flag. Each piece is
// bound to its originating input key (cpu_threads, hardware, gates,
// workload remainder, current placement) and quote authority at ranking time.
struct CandidateCostPiece {
  std::string candidate_id;
  uint64_t quote_epoch = 0;
  std::string quote_id;
  Placement prefill;  // the priced prefill placement
  Placement decode;   // the priced decode placement
  int rows_per_pass = 0;
  int prompt_lo = 0;
  int prompt_hi = 0;  // inclusive: prompt_lo <= r <= prompt_hi
  double base_ms = 0;    // switch + decode at build (prompt-independent)
  double per_row_ms = 0;  // prefill per prompt row at build
  bool has_estimates = false;
  bool authorized_for_execution = false;
  // Originating key (bound at ranking time, verified at build).
  int cpu_threads = 0;
  uint64_t speed_table_version = 0;
  SpeedLimits speed_limits;
  RequestWork request_work;  // remainder anchor (prompt_rows ignored: piece covers a range)
  Placement current_placement;
  bool has_current_placement = false;
};

// The L3 lookup table: an immutable, bucketed set of exact lower-envelope
// intervals built offline from exact rank_candidates evaluations. Built for
// ONE speed-table version, ONE live ledger epoch, and the exact prompt range
// [min_prompt_rows, max_prompt_rows]: a 101-row table refuses prompt_rows 102
// and 199. Every entry entering the table must share the EXACT same
// quote_epoch > 0 (and a non-empty quote_id): mixed epochs or epoch == 0 make
// the table invalid. The table also binds the originating input key
// (cpu_threads, gates, workload remainder, current placement): a lookup with
// a different key never reuses it.
struct BestCandidateTable {
  uint64_t speed_table_version = 0;
  uint64_t quote_epoch = 0;
  Placement current_placement;
  bool has_current_placement = false;
  RequestWork request_work;  // the build workload (remainder and geometry anchor)
  SpeedLimits speed_limits;
  int cpu_threads = 1;
  int min_prompt_rows = 0;
  int max_prompt_rows = 0;
  int bucket_rows = 1024;  // bucket grid width (subdivided where a bucket holds > 4 pieces)
  struct Entry {
    std::string candidate_id;
    uint64_t quote_epoch = 0;
    std::string quote_id;
    Placement prefill;  // the priced prefill placement
    Placement decode;   // the priced decode placement
    int rows_per_pass = 0;
    int prompt_lo = 0;
    int prompt_hi = 0;  // inclusive: prompt_lo <= r <= prompt_hi
    double fixed_ms = 0;    // switch + decode at build (prompt-independent)
    double per_row_ms = 0;  // prefill per prompt row at build
    bool has_estimates = false;
    bool authorized_for_execution = false;
  };
  struct Bucket {
    int prompt_lo = 0;  // [prompt_lo, prompt_hi], inclusive
    int prompt_hi = 0;
    std::vector<Entry> entries;  // bounded exact envelope pieces (<= 4)
  };
  std::vector<Bucket> buckets;
  bool valid = false;
};
inline constexpr int kPickMaxSteps = 32;  // fixed lookup bound (never a full scan)

// One offline evaluation point: the prompt length a rank_candidates run was
// priced at, and its ranked output. The table keeps each run's own exact
// whole_ms, quote_id, authorization, and estimates: nothing interpolates
// between runs. Each run is bound to its originating input key (cpu_threads,
// hardware, gates, workload remainder, current placement) and quote authority
// at ranking time; building verifies the key rather than relabeling it.
struct RankedRun {
  int prompt_rows = 0;
  std::vector<OffloadCandidate> ranked;
  int cpu_threads = 0;
  uint64_t speed_table_version = 0;
  SpeedLimits speed_limits;
  RequestWork request_work;
  Placement current_placement;
  bool has_current_placement = false;
};

// Builds the table from one exact offline evaluation: an exact table ONLY
// for [in.request_work.prompt_rows, in.request_work.prompt_rows]. Zero
// line-fitting, zero extrapolation, zero authorization carry-over to any
// other prompt_rows.
BestCandidateTable build_best_candidate_table(const std::vector<OffloadCandidate>& ranked, const RankInputs& in,
                                              int bucket_rows = 1024);
// Builds the table from exact offline rank_candidates runs: exact entries
// ONLY for the exact run.prompt_rows actually evaluated, preserving each
// run's own exact whole_ms, quote_id, authorization, and estimates. The
// table range is [min run.prompt_rows, max run.prompt_rows]; any unevaluated
// prompt length returns valid = false from pick (no unverified
// interpolation across nonlinear/gated points, no authorization bleed).
BestCandidateTable build_best_candidate_table_runs(const std::vector<RankedRun>& runs, const RankInputs& in,
                                                   int bucket_rows = 1024);
// Builds the table from offline-proven linear pieces (each covering its own
// [prompt_lo, prompt_hi] with its own quote, cost, authorization, and
// estimates): the EXACT geometric lower envelope at every integer
// r in [min_prompt_rows, max_prompt_rows] across all pieces covering r
// (NEVER extrapolating outside a piece, NEVER dropping interior winners,
// NEVER bleeding authorization across pieces).
BestCandidateTable build_best_candidate_table_pieces(const std::vector<CandidateCostPiece>& pieces,
                                                     const RankInputs& in, int bucket_rows, int min_prompt_rows,
                                                     int max_prompt_rows);

struct PickQuery {
  RequestWork request_work;
  SpeedLimits speed_limits;
  Placement current_placement;
  bool has_current_placement = false;
  int cpu_threads = 1;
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

// Microsecond lookup: validates the full key (version, epoch, cpu_threads,
// current placement, workload remainder, ALL THREE gates, and the exact
// prompt range), jumps directly to the bucket, and returns the exact interval
// winner with ITS epoch and quote_id. Zero heap allocations, no full scan,
// and never an extrapolation past max_prompt_rows.
PickResult pick_candidate(const BestCandidateTable& table, const PickQuery& q) noexcept;
const BestCandidateTable::Entry* picked_candidate(const BestCandidateTable& table, const PickResult& r) noexcept;

}  // namespace flyx::plan
