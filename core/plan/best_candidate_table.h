// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L3 best-candidate lookup table (2D offload): immutable background table
// of exact envelope intervals plus the microsecond pick_candidate lookup.
// Pure C++ with zero threads/exec deps.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/plan/rank_candidates.h"

namespace flyx::plan {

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
