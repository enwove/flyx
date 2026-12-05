// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The 2D offload candidate selector's first cut (P0): ledger + measurements +
// workload in, an ordered list of placement identities out. A pure function:
// deterministic, no backend, no VMM, no pages, no leases.
//
// Layer map (one layer, one job; dependencies point down only):
//   boot measurements -> StartupMeasurements (L1, in memory_table.h): physical
//     quantities with units and their quoted ranges. They never decide a placement.
//   backend ledger    -> JointShape (the byte model) + LedgerQuote + MemoryNeeded
//     (L2, in memory_table.h: per-candidate device/host bytes and K/V placement,
//     bytes owned by the backend). It never sorts and never takes the scheduler's
//     admission.
//   this selector     -> ranked candidate_ids from quotes, measurements and
//     workload. It never touches the device and never mutates pages/leases.
//   execution (P1)    -> applies one candidate_id through the backend's atomic
//     ops (drain, barriers, deferred returns, isolation). Not this cut.
//
// What P0 ranks: the layer x expert matrix (gpu_layers,
// gpu_experts_per_layer) by caller-measured bytes, leaving room for MTP
// tail layers, K/V and PLE rows to share the ledger type later. This cut only
// needs the existing model to be expressible.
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
// breaks (round_link_bytes is piecewise linear there). Infeasible candidates are
// dropped first; prefill speed is maximized among the feasible.
//
// Quoting (no extrapolation, no guessing, no missing-means-zero):
// - Every candidate returned in `ranked` must have matching wall_end_to_end or
//   compute_only timing for every pass it actually executes (when
//   prompt_rows == 0, zero prefill passes execute so decode + switch alone is
//   fully priced). Compute time is quoted for actual pass widths inside its
//   measured [min,max] rows interval (same candidate/unidentified group and
//   pass position throughout). Wall time is quoted only at its exact full
//   candidate_id (L/E/D/H/S/R<rows_per_pass>), pass position, and actual pass
//   rows: no interpolation, and an unidentified or stripped-prefix wall entry
//   never prices. Any candidate with an unquoted executed pass (including a
//   prompt-forced short tail or an empty timing scope) or a lower-bound-only
//   pass is refused into `refused` with its pass position, row count, and
//   diagnostics — zero partial candidates appear in the ranked output.
// - Overlap credit needs its own evidence on the single selected entry
//   (Quote::overlap_evidenced with exact full candidate_id and pass position):
//   a compute quote alone prices serial, and an unidentified or stripped
//   overlap flag is never borrowed across entries, candidates, or positions.
//   Wall time is never topped up: a matching wall quote is the pass's whole
//   cost, with coverage unknown (a wall sample cannot prove the transfer hid
//   inside compute; a lower bound can prove coverage in its refusal reason
//   without fabricating an exact total or entering `ranked`).
// - Workspace comes only from explicit Workspace quotes. A missing row is
//   unknown, never 0: its candidates are refused (VRAM feasibility cannot be
//   verified). Unknown-quote refusals are reported via `refused` so shadow
//   shows which inputs were unknown.
// - The link rate, the host budget, the decode geometry (where decode runs),
//   and a move's per-direction bytes and rates come only from explicit inputs:
//   a missing rate, budget, geometry, or transition quote refuses the
//   candidates that need it, never a fabricated default. Plain
//   (non-speculative) decode's exact 1 token in 1 row a round is passed
//   explicitly by the caller (no default stands in for it).
// - Switch moves price quoted bytes only: only an explicit zero move (both
//   directions quoted 0) skips pricing. Equal counts and equal device bytes
//   prove nothing: an equal-footprint exchange with quoted bytes prices both
//   directions at their measured rates.
//
// Rows grid (Class K): ranked rows are multiples of lcm(align, base_rows)
// within max_rows, starting at the base. P0 never narrows below the base:
// the grid is the base width's own multiples, capped by the prompt cover.
// P1's apply revalidates the chosen width against the live session before
// committing.
//
// Ranking: strictly cheapest whole_ms first; exact ties break by stable
// candidate_id. There is no cost band and no residency/width preference: a
// cheaper candidate always wins, however small the margin. The list order is
// the fallback order: a rejected point's caller takes the next candidate_id.
// Duplicate placements collapse by candidate_id.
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
//
// Production checklist (before P1 wires the load path): measured or
// conservative quotes for every ranked row; unique candidate_id per
// placement; a legal grid; a real apply/refuse protocol with the backend
// (drain, sole-request barrier, deferred returns, isolation). P0 only ranks
// offline and records shadow fields.
//
// What this file guarantees today: the PR1 CandidateInputs evidence path
// below is untouched (same strict ordering, same refusal reasons, same
// anomaly flags), so PR1 tests and rebases stay clean. The frozen L2-fed
// overload beside it ranks only L2-enumerated MemoryNeeded candidates,
// passing their candidate_id and epoch through unchanged. Stage 2 Track A2
// fills the shadow from the L2-fed overload; Track B owns the byte truth.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/plan/joint_fit.h"
#include "core/plan/memory_table.h"
#include "core/plan/pass_width.h"
#include "core/plan/request_plan.h"

namespace flyx::plan {

struct CandidateWorkload {
  int ctx = 0;                 // session context (placement's capacity)
  int prompt_start = 0;        // reused prefix before the fresh prompt
  int prompt_rows = 0;         // fresh prompt rows to prefill
  int decode_tokens = 0;       // expected output tokens
  // Decode geometry where decode runs. Either explicit plain decode
  // (plain_decode: exact 1 token in 1 row a round) or explicit speculative
  // geometry (positive decode_rows and tokens_per_round); the plain flag
  // with either optional set is contradictory and refused. Unset means
  // unset, never 1/1: omitted geometry refuses where decode runs.
  bool plain_decode = false;
  std::optional<int> decode_rows;       // decode rows a round (1 + drafts)
  std::optional<double> tokens_per_round;  // measured yield a round
  double target_tok_s = 0;  // 0: no decode hard bound
};

// Rows grid (Class K): ranked rows are multiples of lcm(align, base_rows)
// within max_rows, starting at base_rows. P0 never narrows below the base:
// a narrower width would re-cut pass boundaries the tail logic was sized
// for. P1's apply revalidates the chosen width against the live session
// before committing.
struct GridSpec {
  int align = 1;      // backend prefill alignment
  int base_rows = 0;  // the width new passes join (0: no base beyond align)
  int max_rows = 0;   // backend/session pass cap
};

// The running candidate, for pricing a move's pages. Execution state, not a quote.
// candidate_id carries the current placement's execution identity where the
// caller verified it (empty: unverified); verified identity plus no
// contradictory quoted bytes is what lets a zero-move skip pricing.
struct ChosenCandidate {
  bool present = false;
  std::string candidate_id;
  int gpu_layers = 0;
  int gpu_experts_per_layer = 0;
  uint64_t device_bytes = 0;
};

struct CandidateInputs {
  JointShape shape;  // the ledger's byte model (P1: filled by the ledger layer)
  LedgerQuote ledger;
  StartupMeasurements measured;
  CandidateWorkload workload;
  GridSpec grid;
  ChosenCandidate current;
};

// Clean conversion/bridge to CandidateInputs so rank_candidates.cpp's
// timing-matching code needs no edits in Stage 1. Fills inputs.ledger
// and inputs.shape from the quote; the caller supplies the L1 measurements,
// workload, grid, and current placement (execution state, not a quote).
inline CandidateInputs to_candidate_inputs(const MemoryNeeded& needed, const StartupMeasurements& measured,
                                           const CandidateWorkload& workload, const GridSpec& grid,
                                           const ChosenCandidate& current) {
  CandidateInputs in;
  in.shape = needed.shape;
  in.ledger = needed.ledger;
  in.measured = measured;
  in.workload = workload;
  in.grid = grid;
  in.current = current;
  return in;
}

// One offload candidate. candidate_id is the execution identity within one fixed
// scope: one path, one order, one loan target, one canonical placement per
// expert count, and a fixed layer placement (P0 ranks the experts axis only;
// see the scope precondition in rank_candidates). Execution applies the id;
// everything below it is cost diagnostics, never execution parameters.
// quote_epoch is L2's epoch carried through unchanged from MemoryNeeded;
// PR1 evidence leaves it 0.
struct OffloadCandidate {
  std::string candidate_id;
  uint64_t quote_epoch = 0;  // L2 epoch passed through from MemoryNeeded
  int gpu_layers = 0;
  int gpu_experts_per_layer = 0;
  int rows_per_pass = 0;
  // Engaged for every ranked candidate (every executed pass has matching wall
  // or compute_only timing; unquoted or bound-only candidates are refused).
  std::optional<double> whole_ms;
  std::optional<double> prefill_ms;  // priced passes' serial (or evidenced-overlap) sum
  double decode_ms = 0;
  double switch_ms = 0;
  double link_bytes = 0;  // prefill link bytes over the priced passes
  // Known link-only prefill subtotal (measured link rate, no compute claim).
  double partial_link_ms = 0;
  // Coverage is known only where every pass had a compute_only quote with
  // overlap evidence for its width and scope, and the link fit the compute
  // budget. Wall-priced and serial-priced passes report coverage unknown;
  // lower-bound-only candidates are refused with coverage status in `refused`.
  bool covered = false;         // every quoted pass's link fit its evidenced compute budget
  bool compute_quoted = false;  // every executed pass had a wall or compute_only quote (always true in ranked)
  bool workspace_quoted = true;  // the row's workspace came from an explicit quote
  // The candidate's compute came from a suspect timing interval (see
  // WiderIsSlower): a diagnosis flag only, never a ranking input.
  bool timing_looks_wrong = false;
  bool operator==(const OffloadCandidate&) const = default;
};
std::string offload_candidate_name(const OffloadCandidate& p);

// A refused (level, rows) pair and why: unknown quotes, over budget, or the
// decode bound. Unknown-quote refusals are what shadow watches for.
// quote_epoch is L2's epoch carried through unchanged from MemoryNeeded.
struct RejectedCandidate {
  std::string candidate_id;
  uint64_t quote_epoch = 0;  // L2 epoch passed through from MemoryNeeded
  std::string reason;
};

// One wider-is-slower pair: within one timing kind, one timing scope, one
// placement and one pass position, a wider width timed slower per row than
// a narrower one. Either endpoint (or the interval's interpolation between
// them) is unphysical; the pair is flagged for diagnosis. Kinds, scopes,
// placements and positions never compare across: a compute-only sample and
// a wall sample are different quantities, as are two placements or two pass
// positions. Lower bounds are coverage evidence only and never flag.
// Ranking never changes because of a pair.
struct WiderIsSlower {
  StartupMeasurements::Kind kind;  // which quote table held the inversion
  std::string scope;      // the timing scope the widths were measured in
  std::string candidate_id;       // the candidate or placement compared (L/E/D/H/S/R or L/E/D/H/S; empty: unidentified)
  std::optional<int> pass_pos;    // the pass position compared (nullopt: unidentified)
  int narrower_rows = 0;  // the narrower width of the offending pair
  int wider_rows = 0;     // the wider width, slower per row
  double narrower_ms_per_row = 0;
  double wider_ms_per_row = 0;
  bool operator==(const WiderIsSlower&) const = default;
};

// The rows grid rank_candidates prices (deterministic, ascending, all legal:
// multiples of lcm(align, base_rows) within max_rows).
std::vector<int> candidate_row_grid(const CandidateInputs& in);

// All feasible, fully quoted candidates, cheapest first (strict whole_ms order,
// exact ties by candidate_id). Every ranked candidate has engaged whole_ms and
// compute_quoted == true (zero partial candidates in ranked). Empty where
// nothing is feasible and fully quoted, the inputs are degenerate, or the
// levels span more than one layer/KV scope (P0 ranks one scope only).
// Unquoted, bound-only, and invalid-input refusals go to *refused where given;
// over-budget (host, VRAM, decode bound) candidates skip silently with no
// refusal entry, matching the existing host and VRAM checks that continue
// without refusing; timing anomalies go to *anomalies where given (reported
// even when nothing ranks; they never change the order).
std::vector<OffloadCandidate> rank_candidates(const CandidateInputs& in, std::vector<RejectedCandidate>* refused = nullptr,
                                    std::vector<WiderIsSlower>* anomalies = nullptr);

// Frozen L2-fed entry point: ranks only the legal candidates L2 enumerated in
// MemoryNeeded, checking each candidate's capacity against its own room and
// pricing with the same first-principles timing and move rules, passing L2's
// candidate_id and epoch through unchanged on OffloadCandidate and
// RejectedCandidate. Every ranked candidate has engaged, finite whole_ms with
// matching wall or compute_only evidence for every executed pass; missing
// passes, empty scope, bound-only, over-budget, and decode-bound candidates go
// to RejectedCandidate with id and epoch. Never synthesizes candidate_ids and
// never expands widths via GridSpec: there is no grid here, only the
// enumerated rows_per_pass per candidate. The PR1 CandidateInputs overload
// above keeps its legacy silent-skip for over-budget; this overload reports
// every infeasibility explicitly for shadow.
std::vector<OffloadCandidate> rank_candidates(const MemoryNeeded& needed, const StartupMeasurements& measured,
                                              const CandidateWorkload& workload, const ChosenCandidate& current,
                                              std::vector<RejectedCandidate>* refused = nullptr,
                                              std::vector<WiderIsSlower>* anomalies = nullptr);

}  // namespace flyx::plan
