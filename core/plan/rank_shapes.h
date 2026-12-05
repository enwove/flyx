// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The 2D offload shape selector's first cut (P0): ledger + measurements +
// workload in, an ordered list of placement identities out. A pure function:
// deterministic, no backend, no VMM, no pages, no leases.
//
// Layer map (one layer, one job; dependencies point down only):
//   boot measurements -> Measurements: physical quantities with units and
//     their quoted ranges. They never decide a placement.
//   backend ledger    -> JointShape (the byte model) + LedgerQuote (per-shape
//     device/host bytes and K/V placement, bytes owned by the backend). It
//     never sorts and never takes the scheduler's admission.
//   this selector     -> ranked placement_ids from quotes, measurements and
//     workload. It never touches the device and never mutates pages/leases.
//   execution (P1)    -> applies one placement_id through the backend's atomic
//     ops (drain, barriers, deferred returns, isolation). Not this cut.
//
// What P0 ranks: the layer x expert matrix (resident_layers,
// resident_experts_per_layer) by caller-measured bytes, leaving room for MTP
// tail layers, K/V and PLE rows to share the ledger type later. This cut only
// needs the existing model to be expressible.
//
// Objective (whole session time):
//   whole_ms = prefill_ms + switch_ms + decode_ms, where
//   prefill_ms = sum over passes of (compute_ms + link_bytes/rate)
//     (serial: a pass pays its transfer at the measured rate on top of its
//     compute unless that width carries explicit compute-only evidence, in
//     which case the pass pays max(compute, link)),
//   decode_ms  = request_cost decode at the link rate,
//   switch_ms  = the quoted download bytes at the shrink rate plus the quoted
//     upload bytes at the grow rate (each direction priced apart: a same-size
//     page exchange moves both ways on a zero net device-byte change).
// Per-row compute is a measurement input; nothing hardcodes it. A timing
// without compute-only evidence is end-to-end (an upper bound on compute,
// fine for ranking) but never proves the transfer hid inside compute, so it
// earns no overlap credit: the pass prices serial.
//
// Decode hard bound (where target_tok_s > 0):
//   round_link_bytes(at)/tokens_per_round <= 1000 * rate/target_tok_s
// (rate is bytes/ms, target is tokens/s: the 1000 converts ms to s).
// Checked at the interval's ends and either side of the switch/device/QSA
// breaks (round_link_bytes is piecewise linear there). Infeasible shapes are
// dropped first; prefill speed is maximized among the feasible.
//
// Quoting (no extrapolation, no guessing, no missing-means-zero):
// - Compute is quoted only for full pass widths inside the measured
//   [min,max] rows interval. A width outside it is refused (no optimistic
//   link-only ranking for a deliberate width choice; cf. the loan's refusal
//   past the widest measured pass). A prompt-forced tail below the interval,
//   or no curve at all, leaves whole_ms and prefill_ms disengaged: the shape
//   carries only its known link-only subtotal (partial_link_ms) with coverage
//   unknown, trailing the fully priced ordering, never interleaved with it.
// - Overlap credit needs explicit compute-only evidence for the width
//   (Measurements::compute_only_rows). Any other timed width prices serial.
// - Workspace comes only from explicit Workspace quotes. A missing row is
//   unknown, never 0: its candidates are refused (VRAM feasibility cannot be
//   verified). Unknown-quote refusals are reported via `refused` so shadow
//   shows which inputs were unknown.
// - The link rate, the host budget, the decode geometry (where decode runs),
//   and a move's per-direction bytes and rates come only from explicit inputs:
//   a missing rate, budget, geometry, or transition quote refuses the
//   candidates that need it, never a fabricated default. One token a round in
//   one row is exact for plain (non-speculative) decode, not a guess.
// - Switch moves price quoted bytes only: staying on the current placement moves
//   nothing; any other move needs both directions quoted (an explicit 0 where
//   a direction genuinely moves nothing).
//
// Rows grid (Class K): ranked rows are multiples of lcm(align, base_rows)
// within max_rows, starting at the base. P0 never narrows below the base:
// the grid is the base width's own multiples, capped by the prompt cover.
// P1's apply revalidates the chosen width against the live session before
// committing.
//
// Ranking: strictly cheapest whole_ms first; exact ties break by stable
// placement_id. There is no cost band and no residency/width preference: a
// cheaper candidate always wins, however small the margin. The list order is
// the fallback order: a rejected point's caller takes the next placement_id.
// Duplicate placements collapse by placement_id.
//
// Suspect measurements: where the same timing scope shows a wider width
// slower per row than a narrower one, the widths are physically inconsistent
// (less amortization must not cost more a row). The anomaly is reported via
// `anomalies` and every priced candidate that draws its compute from the
// suspect interval is marked (RankedShape::suspect_timing). Marking changes no
// order: it flags the evidence for diagnosis, never retreats from a width.
//
// Production checklist (before P1 wires the load path): measured or
// conservative quotes for every ranked row; unique placement_id per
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
struct SessionBytes {
  uint64_t device_bytes = 0;
  uint64_t host_bytes = 0;
};

// The backend ledger's resource quote: per-shape device/host bytes and the
// K/V placement the quote was sized with. Bytes are the backend's; the
// selector never sums weights itself.
struct LedgerQuote {
  struct Level {
    int resident_layers = 0;              // MoE layers this level covers
    int resident_experts_per_layer = 0;   // resident experts per layer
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
  std::vector<Level> levels;  // distinct placements; duplicates collapse by placement_id
  SessionBytes session;
  uint64_t free_vram = 0;   // device room for weights + session + workspace
  uint64_t host_budget = 0;  // host room for weights + session, measured; 0 is unknown, never unbounded
  struct Workspace {
    int pass_rows = 0;
    uint64_t bytes = 0;
  };
  // Explicit quotes only: a row missing here is unknown, never 0.
  std::vector<Workspace> workspace;
};

// The boot measurements: link bandwidth and the per-row compute curve with
// the rows interval they were measured at (the quoted interval).
struct Measurements {
  LinkModel link;
  PassCompute compute;
  // The timing scope this curve was measured in: what timed it and under
  // which placement geometry. P0 has one scope (prefill passes at one fixed
  // geometry); a caller measuring another scope names it here. The scope is
  // a provenance label, not a physical quantity: anomaly records echo it so
  // shadow can tell which timing scope a suspect sample came from.
  std::string scope = "prefill_pass_compute";
  // Compute-only evidence: the widths whose PassCompute time was measured
  // with the transfer removed (a compute-only sample) or bounded below by
  // explicitly approved evidence, so a pass at that width may price
  // max(compute, link). A timed width absent here is end-to-end or
  // unverified: usable for ranking, but its pass prices serial (compute +
  // link) with no overlap credit. Unmeasured widths get no overlap credit.
  std::vector<int> compute_only_rows;
};

struct ShapeWorkload {
  int ctx = 0;                 // session context (placement's capacity)
  int prompt_start = 0;        // reused prefix before the fresh prompt
  int prompt_rows = 0;         // fresh prompt rows to prefill
  int decode_tokens = 0;       // expected output tokens
  int decode_rows = 1;         // decode rows a round (1 + drafts)
  double tokens_per_round = 1.0;  // measured yield a round; 1 is exact for plain decode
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

// The running shape, for pricing a move's pages. Execution state, not a quote.
struct CurrentPlacement {
  bool present = false;
  int resident_layers = 0;
  int resident_experts_per_layer = 0;
  uint64_t device_bytes = 0;
};

struct ShapeInputs {
  JointShape shape;  // the ledger's byte model (P1: filled by the ledger layer)
  LedgerQuote ledger;
  Measurements measured;
  ShapeWorkload workload;
  GridSpec grid;
  CurrentPlacement current;
};

// One ranked shape. placement_id is the execution identity within one fixed
// scope: one path, one order, one loan target, one canonical placement per
// expert count, and a fixed layer placement (P0 ranks the experts axis only;
// see the scope precondition in rank_shapes). Execution applies the id;
// everything below it is cost diagnostics, never execution parameters.
struct RankedShape {
  std::string placement_id;
  int resident_layers = 0;
  int resident_experts_per_layer = 0;
  int pass_rows = 0;
  // Engaged only where every pass had a compute quote. A missing compute
  // term is unknown, never 0: incomplete shapes leave these disengaged and
  // trail the fully priced ordering instead of ranking a link-only total.
  std::optional<double> whole_ms;
  std::optional<double> prefill_ms;  // priced passes' serial (or evidenced-overlap) sum
  double decode_ms = 0;
  double switch_ms = 0;
  double link_bytes = 0;  // prefill link bytes over the priced passes
  // The known link-only prefill subtotal (measured link rate, no compute
  // claim): the partial diagnostic for shapes whose whole_ms is disengaged.
  double partial_link_ms = 0;
  // Coverage is known only where every pass had a compute quote with
  // compute-only evidence for its width. Unknown or serial-priced passes are
  // never reported as covered.
  bool covered = false;         // every quoted pass's link fit its evidenced compute budget
  bool compute_quoted = false;  // every full pass was inside the measured compute interval
  bool workspace_quoted = true;  // the row's workspace came from an explicit quote
  // The candidate's compute came from a suspect timing interval (see
  // TimingAnomaly): a diagnosis flag only, never a ranking input.
  bool suspect_timing = false;
  bool operator==(const RankedShape&) const = default;
};
std::string ranked_shape_name(const RankedShape& p);

// A refused (level, rows) pair and why: unknown quotes, over budget, or the
// decode bound. Unknown-quote refusals are what shadow watches for.
struct ShapeRefusal {
  std::string placement_id;
  std::string reason;
};

// One suspect measurement: within a single timing scope, a wider width timed
// slower per row than a narrower one. Either endpoint (or the interval's
// interpolation between them) is unphysical; the pair is flagged for
// diagnosis. Ranking never changes because of an anomaly.
struct TimingAnomaly {
  std::string scope;      // the timing scope the widths were measured in
  int narrower_rows = 0;  // the narrower width of the offending pair
  int wider_rows = 0;     // the wider width, slower per row
  double narrower_ms_per_row = 0;
  double wider_ms_per_row = 0;
  bool operator==(const TimingAnomaly&) const = default;
};

// The rows grid rank_shapes prices (deterministic, ascending, all legal:
// multiples of lcm(align, base_rows) within max_rows).
std::vector<int> shape_row_grid(const ShapeInputs& in);

// All feasible, quoted shapes, cheapest first (strict whole_ms order, exact
// ties by placement_id), followed by partial shapes (whole_ms disengaged)
// ordered by their known subtotal. Empty where nothing is feasible, the
// inputs are degenerate, or the levels span more than one layer/KV scope (P0
// ranks one scope only). Unknown-quote refusals go to *refused where given;
// timing anomalies go to *anomalies where given (reported even when nothing
// ranks; they never change the order).
std::vector<RankedShape> rank_shapes(const ShapeInputs& in, std::vector<ShapeRefusal>* refused = nullptr,
                                    std::vector<TimingAnomaly>* anomalies = nullptr);

}  // namespace flyx::plan
