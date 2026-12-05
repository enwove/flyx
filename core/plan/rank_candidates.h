// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The 2D offload candidate selector: MemoryNeeded + measurements + workload
// in, an ordered list of placement identities out. A pure function:
// deterministic, no backend, no VMM, no pages, no leases.
//
// Layer map (one layer, one job; dependencies point down only):
//   boot measurements -> StartupMeasurements (L1, in memory_table.h): physical
//     quantities with units and their quoted ranges. They never decide a placement.
//   backend MemoryNeeded (L2, in memory_table.h: per-candidate device/host
//     bytes, session bill, traffic, moves, and K/V placement, bytes owned by
//     the backend). It never sorts and never takes the scheduler's admission.
//   this selector -> ranked candidate_ids from quotes, measurements and
//     workload. It never touches the device and never mutates pages/leases.
//   execution -> applies one candidate_id through the backend's atomic ops
//     (drain, barriers, deferred returns, isolation). Not this cut.
//
// Objective (whole session time):
//   whole_ms = prefill_ms + switch_ms + decode_ms, where
//   prefill_ms = sum over passes of the pass's priced cost: a pass with a
//     matching scoped wall-time quote pays that wall time once (the wall
//     sample already holds whatever the transfer cost, so the candidate's
//     transfer is never added to it); a pass with only a compute quote pays
//     compute plus the candidate's transfer at the measured rate (serial:
//     unproven overlap earns no credit), unless that width carries explicit
//     overlap evidence, in which case the pass pays max(compute, link),
//   decode_ms  = request_cost decode at the link rate,
//   switch_ms  = the quoted download bytes at the shrink rate plus the quoted
//     upload bytes at the grow rate (each direction priced apart: a same-size
//     page exchange moves both ways on a zero net device-byte change).
// Wall time, compute, and overlap are three separate inputs that never stand
// in for each other. A compute-only sample (or an approved compute lower
// bound) establishes compute; only overlap evidence lets a pass hide its
// transfer inside that compute. A wall sample that matches the candidate is
// priced once, never topped up with the transfer it already contains.
//
// Decode hard bound (where target_tok_s > 0):
//   round_link_bytes(at)/tokens_per_round <= 1000 * rate/target_tok_s
// (rate is bytes/ms, target is tokens/s: the 1000 converts ms to s).
// Checked at the interval's ends and either side of the switch/device/QSA
// breaks (round_link_bytes is piecewise linear there). Infeasible candidates
// are refused first; prefill speed is maximized among the feasible.
//
// Quoting (no extrapolation, no guessing, no missing-means-zero):
// - Every candidate returned in `ranked` must match the enclosing MemoryNeeded
//   snapshot epoch (q.epoch == needed.epoch), carry a positive quote max_ctx
//   covering both workload.ctx and the workload token span
//   (prompt_start + prompt_rows + decode_tokens), have valid KV layout
//   dimensions (0 <= device_positions <= max_ctx, hosted_copies >= 0,
//   kv_full_precision_rows >= 0, and decode_rows <= max_ctx when decoding),
//   and have matching wall_end_to_end or compute_only timing for every pass
//   it actually executes (when prompt_rows == 0, zero prefill passes execute
//   so decode + switch alone is fully priced). Compute time is quoted for
//   actual pass widths inside its measured [min,max] rows interval (same
//   candidate/unidentified group and pass position throughout). Wall time is
//   quoted only at its exact full candidate_id (lossless L/E/D/H/S/O/P/B/R
//   form), pass position, and actual pass rows: no interpolation, and an
//   unidentified or stripped-prefix wall entry never prices. Any candidate
//   with an unquoted executed pass (including a prompt-forced short tail or
//   an empty timing scope) or a lower-bound-only pass is refused into
//   `refused` with its pass position, row count, and diagnostics — zero
//   partial candidates appear in the ranked output.
// - Overlap credit needs its own evidence on the single selected entry
//   (Quote::overlap_evidenced with exact full candidate_id and pass position):
//   a compute quote alone prices serial, and an unidentified or stripped
//   overlap flag is never borrowed across entries, candidates, or positions.
//   Wall time is never topped up: a matching wall quote is the pass's whole
//   cost, with coverage unknown (a wall sample cannot prove the transfer hid
//   inside compute; a lower bound can prove coverage in its refusal reason
//   without fabricating an exact total or entering `ranked`).
// - Workspace comes only from explicit Workspace quotes on MemoryNeeded. A
//   missing row is unknown, never 0: its candidates are refused (VRAM
//   feasibility cannot be verified). Unknown-quote refusals are reported via
//   `refused` so shadow shows which inputs were unknown.
// - The link rate, the host budgets, the decode geometry (where decode runs),
//   the QSA traffic (where the shape hosts QSA), and a move's per-direction
//   bytes and rates come only from explicit inputs: a missing rate, budget,
//   QSA traffic, geometry, or transition quote refuses the candidates that
//   need it, never a fabricated default or shape prior. Plain (non-speculative)
//   decode's exact 1 token in 1 row a round is passed explicitly by the caller
//   (no default stands in for it).
// - Switch moves price quoted bytes only: only an explicit zero move (both
//   directions quoted 0) or a verified same-placement with no contradictory
//   bytes skips pricing. Otherwise a missing direction refuses, even with no
//   current placement. Equal counts and equal device bytes prove nothing.
//
// Ranking: strictly cheapest whole_ms first; exact ties break by stable
// candidate_id. There is no cost band and no residency/width preference: a
// cheaper candidate always wins, however small the margin. The list order is
// the fallback order: a rejected point's caller takes the next candidate_id.
// Duplicate placements collapse by candidate_id (lossless ids keep
// axis-differing candidates distinct).
//
// P4 cost and joint constraint merge (shadow-only, default off):
// - Decode floor is per slice with (gpu_layers, device positions,
//   hosted copies, kv_full_precision_rows, PrefillOrder, ColdExpertPath,
//   borrow_target) fixed: piecewise at switch, device-position, and QSA-start
//   boundaries. Infeasible candidates filter first with an explicit reason.
//   No expert-count monotonicity is assumed across slices.
// - Load-time prior is opt-in (CandidateWorkload::prior, default off): when
//   enabled, explicit weighted scenarios (for example chat 0.9 and long 0.1)
//   price with measured timing evidence for every scenario's executed passes;
//   any scenario missing timing refuses, never fabricated. Weighted whole_ms
//   wins; exact ties break by stable candidate_id.
// - Owner SLO bars are opt-in (CandidateWorkload::slo_baseline, default
//   absent): chat decode at most 1 percent worse and TTFT at most 5 percent
//   worse than the explicit baseline candidate's measured times. Violations
//   refuse with a reason naming the bar.
// - Multi-scope ranking is opt-in (allow_multi_scope, default false): false
//   keeps P0 single-scope exactness (mixed layer or KV layouts refuse); true
//   lets load-time and shadow 2D ranking compare across gpu_layers and KV
//   layouts on the same objective.
//
// P5 order and cold-path axes (shadow-only, default off):
// - OffloadCandidate carries PrefillOrder order and ColdExpertPath cold_path
//   from the L2 quote (lossless ids keep axis-differing candidates distinct).
// - Layer-major full refusal (section 9 item 14): any layer_by_layer
//   candidate refuses whole when has_gdn, has_special_drafter,
//   has_hc_ple_or_indexer, or has_adapters is true, naming the feature.
// - First-principles pricing: layer_by_layer reads each layer's MoE cold
//   banks once over the whole prompt (JointShape bytes plus explicit timing
//   for that candidate_id; missing timing or workspace refuses); gpu_reads_ram
//   prices at the link rate as today; cpu needs an explicit measured CPU cold
//   rate; gpu_and_cpu needs an explicit hybrid share plus both GPU-link and
//   CPU rates. Missing, non-positive, non-finite, or out-of-range refuses.
//   Mixed order and path candidates compare on the same objective with
//   separate anomaly groups.
//
// P6 borrow branch (shadow-only, default off via borrow_pricing.enabled,
// never executed):
// - When borrow_pricing.enabled is true and a quote carries borrow_target,
//   its full borrow lifecycle prices in shadow: lend move (download and
//   upload bytes at their directional rates) plus return move (return_bytes
//   at the grow rate) plus explicit workspace alloc and free cost from
//   borrow_pricing.workspace_costs keyed by candidate_id. Any missing lend
//   or return directional bytes, directional PageRate, or workspace alloc or
//   free time refuses cleanly, never guessed — even when workspace_costs is
//   EMPTY. Strictly cheapest whole wins with no tie band; borrow candidates
//   never reach apply_candidate.
//
//
// Wider-is-slower pairs: within one timing kind (wall or compute only,
// never lower bounds) in the same timing scope, placement, and pass
// position, a wider width slower per row than a narrower one is physically
// inconsistent (less amortization must not cost more a row). Kinds, scopes,
// placements, and positions never compare against each other: a compute-only
// sample is a different quantity than a wall sample at another width, so
// each quote table is checked within itself. The pair is reported via
// `anomalies` (carrying the kind, scope, placement, and position) and every
// priced candidate that draws its cost from the suspect interval is marked
// (OffloadCandidate::timing_looks_wrong). Marking changes no order: it flags
// the evidence for diagnosis, never retreats from a width.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "core/plan/joint_fit.h"
#include "core/plan/memory_table.h"
#include "core/plan/request_plan.h"

namespace flyx::plan {

struct CandidateWorkload {
  int ctx = 0;
  int prompt_start = 0;
  int prompt_rows = 0;
  int decode_tokens = 0;
  bool plain_decode = false;
  std::optional<int> decode_rows;
  std::optional<double> tokens_per_round;
  double target_tok_s = 0;

  // P4: opt-in multi-scope ranking. Default false preserves P0 single-scope
  // exactness (mixed gpu_layers or KV layouts refuse). Load-time and shadow
  // 2D ranking opts in to compare across gpu_layers and KV layouts.
  bool allow_multi_scope = false;

  // P4: load-time workload prior. Default off. When enabled, prices explicit
  // weighted scenarios (for example chat 0.9 and long 0.1) using measured
  // timing evidence for every scenario's executed passes. Any scenario missing
  // timing evidence refuses the candidate. Never fabricated.
  struct PriorScenario {
    int prompt_start = 0;
    int prompt_rows = 0;
    int decode_tokens = 0;
    bool plain_decode = false;
    std::optional<int> decode_rows;
    std::optional<double> tokens_per_round;
    double target_tok_s = 0;
    double weight = 0;
  };
  struct WorkloadPrior {
    bool enabled = false;
    std::vector<PriorScenario> scenarios;
  };
  WorkloadPrior prior;

  // P4: owner SLO bars. When present, enforced against the main workload's
  // measured costs: chat decode at most 1 percent worse and TTFT at most
  // 5 percent worse than the explicit baseline candidate's measured times.
  // Violations refuse with a reason naming the bar. Unknown stays unknown.
  struct SloBaseline {
    std::string baseline_candidate_id;
    std::optional<double> baseline_decode_ms;
    std::optional<double> baseline_ttft_ms;
  };
  std::optional<SloBaseline> slo_baseline;

  // P5: model-capability refusal flags for layer-major full refusal (section 9
  // item 14). Default all false so existing callers stay compatible. Any
  // candidate with order layer_by_layer refuses whole when any flag is true,
  // naming the disallowed feature. Never guessed.
  bool has_gdn = false;
  bool has_special_drafter = false;
  bool has_hc_ple_or_indexer = false;
  bool has_adapters = false;

  // P5: explicit measured CPU cold-expert rate and hybrid share. Default
  // absent (unknown, never defaulted). The cpu path needs a CPU rate; the
  // hybrid path needs a share plus both GPU-link and CPU rates. Missing,
  // non-positive, non-finite, or out-of-range refuses the candidates that
  // need it.
  std::optional<double> cpu_cold_bytes_per_ms;
  std::optional<double> cpu_cold_dot_rate;
  std::optional<double> hybrid_cpu_share;

  // P6: shadow-only temporary prefill borrow branch pricing. Default off
  // (unknown, never defaulted). When enabled, every candidate with
  // borrow_target MUST price its full lifecycle (lend plus return plus
  // explicit workspace alloc/free from workspace_costs keyed by
  // candidate_id), refusing cleanly when anything is missing, non-finite,
  // or negative — even when workspace_costs is EMPTY. Borrowing never
  // executes; apply_candidate still refuses borrow candidates.
  struct BorrowWorkspaceCosts {
    double alloc_ms = 0;
    double free_ms = 0;
  };
  struct BorrowPricing {
    bool enabled = false;
    std::map<std::string, BorrowWorkspaceCosts> workspace_costs;
  };
  BorrowPricing borrow_pricing;
};

struct ChosenCandidate {
  bool present = false;
  std::string candidate_id;
  int gpu_layers = 0;
  int gpu_experts_per_layer = 0;
  uint64_t device_bytes = 0;
};

struct OffloadCandidate {
  std::string candidate_id;
  uint64_t quote_epoch = 0;
  int gpu_layers = 0;
  int gpu_experts_per_layer = 0;
  int rows_per_pass = 0;
  // P5: execution axes carried from the L2 quote (format_candidate_id already
  // encodes both losslessly). Mixed order and path candidates compare on the
  // same objective with distinct ids and separate anomaly groups.
  PrefillOrder order = PrefillOrder::pass_by_pass;
  ColdExpertPath cold_path = ColdExpertPath::gpu_reads_ram;
  std::optional<double> whole_ms;
  std::optional<double> prefill_ms;
  double decode_ms = 0;
  double switch_ms = 0;
  double link_bytes = 0;
  double partial_link_ms = 0;
  bool covered = false;
  bool compute_quoted = false;
  bool workspace_quoted = true;
  bool timing_looks_wrong = false;
  bool operator==(const OffloadCandidate&) const = default;
};
std::string offload_candidate_name(const OffloadCandidate& p);

struct RejectedCandidate {
  std::string candidate_id;
  uint64_t quote_epoch = 0;
  std::string reason;
};

struct WiderIsSlower {
  StartupMeasurements::Kind kind;
  std::string scope;
  std::string candidate_id;
  std::optional<int> pass_pos;
  int narrower_rows = 0;
  int wider_rows = 0;
  double narrower_ms_per_row = 0;
  double wider_ms_per_row = 0;
  bool operator==(const WiderIsSlower&) const = default;
};

// Single frozen entry point: ranks only the legal candidates L2 enumerated in
// MemoryNeeded, checking enclosing snapshot epoch match (q.epoch ==
// needed.epoch), workload and context coverage (q.max_ctx >= max(workload.ctx,
// end) and valid KV layout dimensions), each candidate's capacity (including
// its own session bill) against its own room, and pricing with first-principles
// timing and move rules, passing L2's candidate_id and epoch through unchanged.
// Every ranked candidate has engaged, finite whole_ms with matching wall or
// compute_only evidence for every executed pass; stale-epoch, uncovered-context,
// missing passes, empty scope, bound-only, over-budget, unsplit-session,
// missing QSA traffic, missing transition, and decode-bound candidates go to
// RejectedCandidate with id and epoch. Never synthesizes candidate_ids and
// never expands widths: only the enumerated rows_per_pass per candidate.
std::vector<OffloadCandidate> rank_candidates(const MemoryNeeded& needed, const StartupMeasurements& measured,
                                              const CandidateWorkload& workload, const ChosenCandidate& current,
                                              std::vector<RejectedCandidate>* refused = nullptr,
                                              std::vector<WiderIsSlower>* anomalies = nullptr);

}  // namespace flyx::plan
