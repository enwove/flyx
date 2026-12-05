// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The 2D offload candidate selector's first cut (P0): ledger + measurements +
// workload in, an ordered list of placement identities out. A pure function:
// deterministic, no backend, no VMM, no pages, no leases.
//
// Layer map (one layer, one job; dependencies point down only):
//   boot measurements -> StartupMeasurements: physical quantities with units and
//     their quoted ranges. They never decide a placement.
//   backend ledger    -> JointShape (the byte model) + LedgerQuote (per-candidate
//     device/host bytes and K/V placement, bytes owned by the backend). It
//     never sorts and never takes the scheduler's admission.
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
// - Compute time is quoted for full or actual pass widths inside its measured
//   [min,max] rows interval (same candidate/unidentified group and pass
//   position throughout). Wall time is quoted only at its exact full
//   candidate_id (L/E/D/H/S/R<rows_per_pass>), pass position, and actual pass
//   rows: no interpolation, and an unidentified or stripped-prefix wall entry
//   never prices. A width whose passes match no applicable quote (when the
//   scope holds quotes) is refused (no optimistic link-only ranking for a
//   deliberate width choice; cf. the loan's refusal past the widest measured
//   pass). A prompt-forced tail below the intervals, or no curve at all, leaves
//   whole_ms and prefill_ms disengaged: the candidate carries only its known
//   link-only subtotal (partial_link_ms) with coverage unknown, trailing the
//   fully priced ordering, never interleaved with it.
// - Overlap credit needs its own evidence on the single selected entry
//   (Quote::overlap_evidenced with exact full candidate_id and pass position):
//   a compute quote alone prices serial, and an unidentified or stripped
//   overlap flag is never borrowed across entries, candidates, or positions.
//   never topped up: a matching wall quote is the pass's whole cost, with
//   coverage unknown (a wall sample cannot prove the transfer hid inside
//   compute; a lower bound can prove coverage without pricing an exact
//   total).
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
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/plan/joint_fit.h"
#include "core/plan/pass_width.h"
#include "core/plan/request_plan.h"

namespace flyx::plan {

// One session's bill at the workload's context (backend seq_size).
struct SessionMemoryUse {
  uint64_t device_bytes = 0;
  uint64_t host_bytes = 0;
};

// The backend ledger's resource quote: per-candidate device/host bytes and the
// K/V placement the quote was sized with. Bytes are the backend's; the
// selector never sums weights itself.
struct LedgerQuote {
  struct Level {
    int gpu_layers = 0;              // MoE layers this level covers
    int gpu_experts_per_layer = 0;   // resident experts per layer
    uint64_t device_bytes = 0;            // weights + runtime on the device
    uint64_t host_bytes = 0;              // weights + runtime in host memory
    int device_positions = 0;             // exact K/V positions on the device
    int hosted_copies = 0;                // low-bit copies in host memory
    int strata_from = 0;                  // AUTO switch (the context or past: all exact)
    // The move's bytes each way from the call's current placement to this level,
    // quoted by the ledger, never derived from the net device-byte change
    // (a same-size page exchange moves both ways on a zero net change).
    // Nullopt where the ledger did not quote that direction; an explicit 0
    // where the direction genuinely moves nothing.
    std::optional<uint64_t> download_bytes;  // device -> host pages the move writes out
    std::optional<uint64_t> upload_bytes;    // host -> device pages the move reads in
  };
  std::vector<Level> levels;  // distinct placements; duplicates collapse by candidate_id
  SessionMemoryUse session;
  uint64_t free_vram = 0;   // device room for weights + session + workspace
  // Host room for weights + session, measured; explicit presence only:
  // nullopt is unknown (refuse), never unbounded. A measured 0 is real (a
  // cgroup limit): candidates with no host need still fit.
  std::optional<uint64_t> host_budget;
  struct Workspace {
    int rows_per_pass = 0;
    uint64_t bytes = 0;
  };
  // Explicit quotes only: a row missing here is unknown, never 0.
  std::vector<Workspace> workspace;
};

// The boot measurements: link bandwidth plus per-width timing quotes. Wall
// time, compute, and overlap are separate inputs that never stand in for
// each other across entries: each quote carries its own kind and scope.
struct StartupMeasurements {
  LinkModel link;
  // The comparable workload scope of this call: what timed the quotes it
  // uses and under which placement geometry. A quote applies to a candidate
  // only where the quote's scope matches this scope; other-scope entries
  // are invisible to pricing and anomaly checks alike.
  std::string scope = "prefill_pass_compute";
  // One timing entry's kind. Wall samples hold whatever the transfer cost;
  // compute-only samples (or approved lower bounds) establish compute alone.
  enum class Kind { wall_end_to_end, compute_only, compute_lower_bound };
  struct Quote {
    int rows = 0;
    double ms = 0;
    Kind kind = Kind::wall_end_to_end;
    // The comparable workload scope this entry was measured in (placement
    // and workload match info). Applies only where it equals the call's
    // scope: a wall sample is a candidate's pass price only on a scope
    // match, and anomaly checks never compare across scopes.
    std::string scope;
    // The full candidate identity this entry was measured for
    // (L/E/D/H/S/R<rows_per_pass>). Empty (or missing /R) never matches wall
    // time and never grants overlap credit (unknown identity is a miss).
    std::string candidate_id;
    // The pass start position this entry was measured for (the pass's `at`
    // in [reused, begin)). Nullopt means unidentified: never matches wall
    // time and never grants overlap credit.
    std::optional<int> pass_pos;
    // Explicit overlap evidence for this width, placement and position: the
    // transfer was shown able to run alongside compute here. Granted only
    // from the single selected sample carrying it with exact identity.
    bool overlap_evidenced = false;
  };
  std::vector<Quote> quotes;
};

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

// One offload candidate. candidate_id is the execution identity within one fixed
// scope: one path, one order, one loan target, one canonical placement per
// expert count, and a fixed layer placement (P0 ranks the experts axis only;
// see the scope precondition in rank_candidates). Execution applies the id;
// everything below it is cost diagnostics, never execution parameters.
struct OffloadCandidate {
  std::string candidate_id;
  int gpu_layers = 0;
  int gpu_experts_per_layer = 0;
  int rows_per_pass = 0;
  // Engaged only where every pass had a compute quote. A missing compute
  // term is unknown, never 0: incomplete candidates leave these disengaged and
  // trail the fully priced ordering instead of ranking a link-only total.
  std::optional<double> whole_ms;
  std::optional<double> prefill_ms;  // priced passes' serial (or evidenced-overlap) sum
  double decode_ms = 0;
  double switch_ms = 0;
  double link_bytes = 0;  // prefill link bytes over the priced passes
  // The known link-only prefill subtotal (measured link rate, no compute
  // claim): the partial diagnostic for candidates whose whole_ms is disengaged.
  double partial_link_ms = 0;
  // Coverage is known only where every pass had a compute_only quote with
  // overlap evidence for its width and scope, and the link fit the compute
  // budget. Wall-priced, serial-priced, and lower-bound-priced passes are
  // never reported as covered — except a lower bound, which can prove
  // coverage (overlap evidenced, bound above link) without fabricating an
  // exact total: its candidate still trails with totals disengaged.
  bool covered = false;         // every quoted pass's link fit its evidenced compute budget
  bool compute_quoted = false;  // every full pass had a wall or compute_only quote (bounds alone disengage)
  bool workspace_quoted = true;  // the row's workspace came from an explicit quote
  // The candidate's compute came from a suspect timing interval (see
  // WiderIsSlower): a diagnosis flag only, never a ranking input.
  bool timing_looks_wrong = false;
  bool operator==(const OffloadCandidate&) const = default;
};
std::string offload_candidate_name(const OffloadCandidate& p);

// A refused (level, rows) pair and why: unknown quotes, over budget, or the
// decode bound. Unknown-quote refusals are what shadow watches for.
struct RejectedCandidate {
  std::string candidate_id;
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

// All feasible, quoted candidates, cheapest first (strict whole_ms order, exact
// ties by candidate_id), followed by partial candidates (whole_ms disengaged)
// ordered by their known subtotal. Empty where nothing is feasible, the
// inputs are degenerate, or the levels span more than one layer/KV scope (P0
// ranks one scope only). Unknown-quote refusals go to *refused where given;
// timing anomalies go to *anomalies where given (reported even when nothing
// ranks; they never change the order).
std::vector<OffloadCandidate> rank_candidates(const CandidateInputs& in, std::vector<RejectedCandidate>* refused = nullptr,
                                    std::vector<WiderIsSlower>* anomalies = nullptr);

}  // namespace flyx::plan
