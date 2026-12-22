// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill pass list: where a prompt's remaining rows [begin, end) end their passes under one solved shape.  The single
// pure function the binding (UnifiedExecutionLoop::prepare_step binds the real first pass, once) and the execution
// (Generation::unified_prepare_prefill_pass, every later pass) share, and that pricing can walk pass by pass.
//
// The rules are the unified prefill's own: the plan's pass width, capped by --prefill-chunk and (only past the load's
// base pass, prefill_base) by seq_limits' max_rows; every pass is longer than a round's rows as far as a fresh
// prefill's are (FreshPasses, first_long_pass); a checkpoint cut ends a pass unless the backend keeps the state there
// (the cut on the pass's last aligned row short of its end, a lone cut with prefill_snapshot, or each of them with
// keeps_any, no further back than seq_limits' max_snap_lag), then the pass crosses it; where passes are longer than a
// round's rows, a cut that would end one shorter is passed over, no state kept there; a pass narrower than a
// layer-major sub-batch is pass-major. Positions are absolute. A continuation begins at its state's position without
// rounding down.
//
// Plain owned data in and out: no backend calls, clocks, spans or references, so a WorkBatch may carry the inputs and
// be copied or cached.  seq_limits are read through a caller's reader only where a pass needs them.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>

#include "core/plan/hand_plan.h"

namespace flyx::plan {

struct UnifiedPlan;

// The session's flyx_seq_limits as the split uses them.
struct PrefillPassLimits {
  int max_rows = 0;      // most rows one pass may take (<= 0: no cap)
  int max_snap_lag = 0;  // farthest a kept cut may lie before its pass's end
};

// Called at most once a split, only where a pass needs seq_limits and the inputs carry none.
using PrefillPassLimitsReader = std::function<PrefillPassLimits()>;

// Checkpoint cuts, ascending.
struct PrefillCuts {
  static constexpr int kMax = 4;  // up to 2 explicit message cuts + 2 dynamic divergence cuts
  int count = 0;
  std::array<int64_t, kMax> at{};
  std::span<const int64_t> all() const { return {at.data(), size_t(count)}; }
};

// The rows of the first of the fewest passes that hold `rows`, each of more than a round's rows and at most `width`; 0
// where no such passes hold them.
int first_long_pass(int64_t rows, int width);

// How a fresh prefill of a prompt computes its rows (numerics.md: K): in passes of more than a round's rows, or in a
// pass of a round's rows or fewer, which computes as a round.  Its passes start again at each cut that ends one (on a
// backend that keeps no state inside a pass, its request's message cuts; else none).  Between two such restarts, in a
// stretch, they are all longer than a round's rows where its rows and the width let them be (first_long_pass), else
// they keep to the width's grid from the stretch's start, the last of them a round's.  Passes from any position follow
// it (end_prefill_pass), and a state resumes a prompt only where they can (runs_from).
struct FreshPasses {
  static constexpr int kMaxRestarts = 2;        // a request's message cuts (Generation::message_cuts)
  int64_t n = 0;                                // the prompt's rows
  int width = 0;                                // the narrowest pass its prefill takes; 0: no pass computes as a
                                                // round where others do not (an alignment above 1, which keeps such a
                                                // pass's start itself, or every pass a round's rows)
  int restarts = 0;
  std::array<int64_t, kMaxRestarts> restart{};  // ascending, inside (0, n)

  // Appends a restart; false when full, out of order or outside (0, n).
  bool add_restart(int64_t at);
  // Where the stretch of row `pos` starts and ends.
  int64_t stretch_start(int64_t pos) const;
  int64_t stretch_end(int64_t pos) const;
  // Where the rows of that stretch end that it computes in passes longer than a round's: the stretch's end, or where
  // its last pass starts, a round's.
  int64_t long_end(int64_t pos) const;
  // The first row at or after `from` that it computes in a round's pass; n where none is.
  int64_t first_round(int64_t from) const;
  // Where its last pass starts where that is a round's; -1 where it is longer.
  int64_t round_tail() const;
  // Whether passes from `pos` can compute every row after it as it does: none of a round's rows or fewer where its
  // are longer.
  bool runs_from(int64_t pos) const;
  bool operator==(const FreshPasses&) const = default;
};

// Everything besides the solved shape that decides where the passes end.
struct PrefillPassInputs {
  static constexpr int kMaxCuts = PrefillCuts::kMax;
  int64_t begin = 0;                  // absolute position of the first remaining row (the state's position)
  int64_t end = 0;                    // absolute prompt end (exclusive)
  int align = 1;                      // prefill_align
  int explicit_chunk = 0;             // --prefill-chunk (0: none)
  int base_chunk = 0;                 // the load's pass, prefill_base (0: explicit_chunk stands for it)
  bool prefill_snapshot = false;      // the backend takes prefill_snapshot
  bool keeps_any = false;             // it still holds the state at any cut the pass crossed once the pass has run
  FreshPasses fresh;                  // the prompt's fresh prefill (Generation::fresh_passes)
  int cut_count = 0;
  std::array<int64_t, kMaxCuts> cuts{};    // ascending, inside (begin, end)
  std::optional<PrefillPassLimits> limits;  // unset: not read (yet)

  // Appends a cut; false when full, out of order or outside (begin, end).
  bool add_cut(int64_t at);
};

// One pass.
struct PrefillPass {
  int index = 0;
  int64_t pos = 0;  // absolute first row
  int rows = 0;
  interfaces::ManifestOrder order = interfaces::ManifestOrder::pass_by_pass;
  int sub_rows = 0;      // layer-major sub-batch rows (< rows), 0 pass-major
  PrefillCuts crossed;   // the cuts inside (pos, end()) whose state the backend keeps: at most one without keeps_any
  bool last = false;     // ends at the prompt's end
  bool narrowed = false;  // fewer rows than the plan's pass: bound with its own shape, never the plan's
  int64_t end() const { return pos + rows; }
};

enum class PrefillSplitStatus : uint8_t {
  ok,
  needs_limits,  // a pass needs seq_limits: none in the inputs and no reader
  invalid,       // inputs or the cover refused (*err says which)
};

// Where the pass from `pos` ends that would take the rows up to `end`, `width` the most any pass takes, and the cuts it
// crosses.  needs_limits: seq_limits decide and `in` carries none (nothing written).
PrefillSplitStatus end_prefill_pass(const PrefillPassInputs& in, int64_t pos, int width, int64_t* end,
                                    PrefillCuts* crossed);

// Where a split stands: the next pass starts at `pos`.
struct PrefillPassCursor {
  int64_t pos = 0;
  int index = 0;
};

class PrefillPassSplit {
 public:
  // Splits in.[begin, end) under `planned` (the shape solved for those rows: its pass_rows, order and sub_rows) and
  // checks the whole cover before anything binds: inputs consistent, every pass at least one row, contiguous, the last
  // ending at `end`, no position past int64 or rows past int.  seq_limits read through `read_limits` are kept.
  static PrefillSplitStatus make(PrefillPassInputs in, const HandPlanShape& planned,
                                 const PrefillPassLimitsReader& read_limits, PrefillPassSplit* out, std::string* err);

  PrefillPassCursor start() const { return {in_.begin, 0}; }
  // The pass at *cursor, advancing it; false at the end.  No allocation.
  bool next(PrefillPassCursor* cursor, PrefillPass* out) const;
  PrefillPass first() const;

  const PrefillPassInputs& inputs() const { return in_; }
  const HandPlanShape& planned() const { return planned_; }
  int planned_pass() const { return planned_pass_; }  // the plan's own pass (pass_rows, or every remaining row)
  int width() const { return width_; }                // the most rows any pass takes
  int passes() const { return passes_; }

 private:
  PrefillSplitStatus step(const PrefillPassCursor& at, PrefillPass* out, PrefillPassCursor* after) const;

  PrefillPassInputs in_;
  HandPlanShape planned_;
  int planned_pass_ = 0;
  int width_ = 0;
  int passes_ = 0;
};

// The shape one pass runs: rows and pass_rows its own, the pass's order and sub-batch.
HandPlanShape prefill_pass_shape(const PrefillPass& pass);

// `solved` narrowed to one pass: only `shape` changes (prefill_pass_shape) and cache_hit is false (no planner ran).
// walk_plan, walk_result, manifest, manifest_req and layout_hash stay the source walk's: the shape-change signal is
// that the pass's manifest request (shape, work position) no longer equals manifest_req, and the allocator projects
// the source walk onto the pass's manifest.
UnifiedPlan project_prefill_pass(const UnifiedPlan& solved, const PrefillPass& pass);

// Where a prompt's prefill stands between passes: the split of its latest solve, the next pass, and the bound state
// (PlanAllocator::epoch) the last pass was prepared at.
struct PrefillPassSchedule {
  std::optional<PrefillPassSplit> split;  // unset: nothing to run on (recompute the remaining prompt)
  PrefillPassCursor cursor;
  uint64_t epoch = 0;

  // Whether the pass at `pos` may run on this solve at `live_epoch`: false where nothing was solved, every pass ran,
  // the prefill stands elsewhere, or another publish moved the bound state since.
  bool serves(int64_t pos, uint64_t live_epoch) const {
    return split && cursor.pos == pos && cursor.index < split->passes() && epoch == live_epoch;
  }
  // A solve that bound its first pass: the schedule runs on it from that pass.
  void begin(PrefillPassSplit s) {
    cursor = s.start();
    split = std::move(s);
  }
  bool next(PrefillPass* out) { return split && split->next(&cursor, out); }
  void clear() {
    split.reset();
    cursor = {};
    epoch = 0;
  }
};

}  // namespace flyx::plan
