// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pass splitting (2D offload): one unit becomes passes. Section 1 of
// docs/design/offload-plan.md: split_passes(c, r, w) is the exact single
// function the price and the executor share, so what is priced is what runs.
// It applies every hard rule that exists today: prefill_align, the session's
// seq_limits max_rows and max_snap_lag, FLYX_MAX_ROWS, and the long-pass rules
// in fresh_passes / first_long_pass. The one thing the key cannot know is a
// request's message-boundary cuts: the priced list has none, the executor
// honours them on top, and fill-as-run records the real passes. Section 13
// seam: one small interface, exactly one implementation today, dedicated unit
// tests in tests/core/plan/split_passes_test.cpp. Pure plain data in and out:
// no backend calls, no clocks.
#pragma once

#include <vector>

#include "core/plan/offload_plan.h"
#include "core/plan/speed_table.h"
#include "core/plan/work_key.h"

namespace flyx::plan {

// Every hard rule the splitter applies, as plain data from the caller
// (core/exec reads prefill_align / seq_limits / the fresh-pass state).
struct PassRules {
  int max_rows = 0;    // seq_limits max_rows: most rows one pass may take (<= 0: no cap)
  int max_snap_lag = 0;  // seq_limits max_snap_lag: executor cut handling only (the priced list has no cuts)
  int align = 1;         // prefill_align (callers pass aligned starts)
  int base_chunk = 0;    // base grid chunk for Class-K tail preservation (<= 0: none)
  int fresh_cut = 0;     // fresh_passes cut: long-pass region starts here
  int fresh_last = -1;   // fresh_passes last: the fresh prefill's last pass start (< 0: none)
  bool operator==(const PassRules&) const = default;
};

// One pass of a unit: `rows` rows starting at context position `context_pos`.
// `phase` is observational only for series pricing (a prefill point prices an
// identical decode stage); whole-layer/wall block samples match on it, so the
// caller sets the pass's real phase (the split leaves the default).
struct PassShape {
  int context_pos = 0;  // first row's context position
  int rows = 0;         // rows this pass computes
  WorkPhase phase = WorkPhase::prefill;
  bool operator==(const PassShape&) const = default;
};

struct PassList {
  std::vector<PassShape> passes;  // exact cover of the unit span, in order
  bool operator==(const PassList&) const = default;
};

// One contiguous (context_pos, rows) span in passes of `width`, applying the
// hard rules above. Empty where the span or width is not positive (refuse).
inline const char* split_passes_implementation_name() { return "today_hard_rules"; }
PassList split_passes(int context_pos, int rows, int width, const PassRules& rules);

// WorkKey wrapper: `single` recovers c from A (A = r*c + r(r+1)/2, exact);
// `fused_decode` splits R rows at the rows-weighted mean context — pass
// boundaries depend only on R and the width, never on context, so the mean
// keeps them exact (per-request contexts differ, but boundaries do not).
PassList split_passes(const WorkKey& key, const OffloadPlan& plan, const PassRules& rules);

}  // namespace flyx::plan
