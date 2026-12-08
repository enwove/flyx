// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pass splitting (2D offload): one unit becomes passes. Section 1 of
// docs/design/offload-plan.md: split_passes(c, r, w) is the exact single
// function the price and the executor share, so what is priced is what runs.
// It applies every hard rule that exists today: prefill_align, the session's
// seq_limits max_rows and max_snap_lag, FLYX_MAX_ROWS, and the long-pass rules
// in fresh_passes / first_long_pass. The one thing the key cannot know is a
// request's message-boundary cuts: the priced list has none, the executor
// honours them on top, and fill-as-run records the real passes. Section 5:
// split_passes_branch_points reports every row/context point where the pass
// shape stops being pass-wise monotone or crosses a rule threshold. Section 13
// seam: one small interface, exactly one implementation today, dedicated unit
// tests in tests/core/plan/split_passes_test.cpp. Pure plain data in and out:
// no backend calls, no clocks.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "core/plan/offload_plan.h"
#include "core/plan/session_kv.h"
#include "core/plan/speed_table.h"
#include "core/plan/work_key.h"

namespace flyx::plan {

// Every hard rule the splitter applies, as plain data from the caller
// (core/exec reads prefill_align / seq_limits / the fresh-pass state).
struct PassRules {
  int max_rows = 0;      // seq_limits max_rows: most rows one pass may take (<= 0: no cap)
  int max_snap_lag = 0;  // seq_limits max_snap_lag: max distance from crossed cut to pass end (<= 0: never cross)
  int align = 1;         // prefill_align: pass boundaries align to multiples of this
  int base_chunk = 0;    // base grid chunk for Class-K tail preservation (<= 0: none)
  int fresh_cut = 0;     // fresh_passes cut: long-pass region starts here
  int fresh_last = -1;   // fresh_passes last: the fresh prefill's last pass start (< 0: none)
  bool operator==(const PassRules&) const = default;
};

// One pass of a unit: `rows` rows starting at context position `context_pos`.
// `phase` is observational only for series pricing (a prefill point prices an
// identical decode stage); whole-layer/wall block samples match on it, so the
// caller sets the pass's real phase (the split leaves the default).
// For fused_decode, `requests` carries the exact caller-owned launch geometry.
struct PassShape {
  int context_pos = 0;  // first row's context position (single); 0 (fused_decode)
  int rows = 0;         // rows this pass computes
  WorkPhase phase = WorkPhase::prefill;
  int group_id = 0;     // outer invocation / forward_layer_major group boundary (drains when group_id changes)
  std::span<const RequestShape> requests{};  // non-empty only on fused_decode
  bool emit_head = true;  // false for an internal prefill pass in a larger unit
  bool all_logits = false;
  SessionKvState session_kv;

  bool operator==(const PassShape& o) const {
    if (context_pos != o.context_pos || rows != o.rows || phase != o.phase ||
        group_id != o.group_id || requests.size() != o.requests.size() || emit_head != o.emit_head ||
        all_logits != o.all_logits || !(session_kv == o.session_kv)) {
      return false;
    }
    for (size_t i = 0; i < requests.size(); ++i) {
      if (!(requests[i] == o.requests[i])) return false;
    }
    return true;
  }
};

struct PassList {
  std::vector<PassShape> passes;  // exact cover of the unit span, in order
  bool operator==(const PassList&) const = default;
};

// One pass step produced by the single shared prefill splitter.
struct PassStep {
  int start = 0;     // aligned pass start (pos / align * align)
  int end = 0;       // exclusive pass end (<= total_end)
  int crossed = -1;  // cut inside (pos, end) whose snapshot is kept, else -1
  bool operator==(const PassStep&) const = default;
};

// Exact row and context branch points reported by split_passes (section 5):
// every point where the pass-shape rule stops being pass-wise monotone
// (e.g. [32,1] -> [17,17] at r=34 for width=32, fresh_last=0) or crosses a
// hard rule threshold (align, max_rows, base_chunk Class-K merges, fresh_cut,
// fresh_last).
struct SplitPassBranchPoints {
  std::vector<int> row_edges;
  std::vector<int64_t> ctx_edges;
  bool operator==(const SplitPassBranchPoints&) const = default;
};

// Caller-owned per-unit splitting input (Section 5: WorkKey carries no message
// cuts; the caller owns a SplitInput for the unit's lifetime so the pricer and
// executor share one exact splitter).
// A backend-quoted temporary workspace supplies its own pass width. Checkpoint cuts and
// recurrent replay constraints still apply to the logical pass.
PassRules explicit_workspace_rules(PassRules rules, int width);

struct SplitInput {
  PassRules rules;
  std::span<const int> cuts{};
  bool has_prefill_snapshot = false;
  bool decode_round = false;  // runtime dispatches this unit as a round, even at one row
  bool isolate_last_pass = false;
  bool plain_decode_graph = false;  // the request matches the measured one-row sampler and graph shape
  // Prefill only (bench per-request width): > 0 evaluates and may pick only the candidates whose rows_per_pass is
  // this width.  The others are excluded before any price or bound is taken, so no candidate at this width is
  // pruned by a cheaper one at another width; none at it is a refusal (rows_out_of_range), never a fallback.
  int only_rows_per_pass = 0;
  int expected_decode_tokens = 0;
  bool uniform_decode_experts = false;  // bench only
  std::optional<uint64_t> pinned_move_room;
  std::optional<uint64_t> pinned_expert_move_room;

  bool operator==(const SplitInput& o) const {
    if (!(rules == o.rules) || has_prefill_snapshot != o.has_prefill_snapshot ||
        decode_round != o.decode_round || isolate_last_pass != o.isolate_last_pass ||
        plain_decode_graph != o.plain_decode_graph || only_rows_per_pass != o.only_rows_per_pass ||
        expected_decode_tokens != o.expected_decode_tokens || uniform_decode_experts != o.uniform_decode_experts ||
        pinned_move_room != o.pinned_move_room ||
        pinned_expert_move_room != o.pinned_expert_move_room || cuts.size() != o.cuts.size()) {
      return false;
    }
    for (size_t i = 0; i < cuts.size(); ++i) {
      if (cuts[i] != o.cuts[i]) return false;
    }
    return true;
  }
};

// One compressed run produced by split_passes_compressed_into:
// - is_full_width == true: `count` consecutive equal-width passes of `width`
//   rows starting at `start_context`, advancing by `width` each pass.
// - is_full_width == false: one irregular head, tail, cut, or balanced fragment
//   (`count == 1`) at `start_context` with `width` rows.
// `group_id` increments across uncrossed message-boundary cuts (separate outer
// invocations).
struct SplitRun {
  int start_context = 0;
  int width = 0;
  int count = 0;
  int group_id = 0;
  WorkPhase phase = WorkPhase::prefill;
  bool is_full_width = false;
  std::span<const RequestShape> requests{};  // non-empty only on fused_decode
  SessionKvState session_kv;

  bool operator==(const SplitRun& o) const {
    if (start_context != o.start_context || width != o.width || count != o.count ||
        group_id != o.group_id || phase != o.phase || is_full_width != o.is_full_width ||
        requests.size() != o.requests.size() || !(session_kv == o.session_kv)) {
      return false;
    }
    for (size_t i = 0; i < requests.size(); ++i) {
      if (!(requests[i] == o.requests[i])) return false;
    }
    return true;
  }
};

struct CompressedSplit {
  std::vector<SplitRun> runs;
  int total_passes = 0;
  int total_rows = 0;
  int effective_w = 0;
  bool valid = false;

  void clear() {
    runs.clear();
    total_passes = 0;
    total_rows = 0;
    effective_w = 0;
    valid = false;
  }
  bool operator==(const CompressedSplit&) const = default;
};

int effective_width(int width, const PassRules& rules);

// Base-grid pass end shared by Engine::prefill_end, Engine::active_prefill_end,
// and next_prefill_pass: honors align, max_rows, and Class-K base_chunk tail
// preservation without absorbing a <= FLYX_MAX_ROWS remnant past next_cut.
int base_prefill_end(int pos, int total_end, int width, int next_cut, const PassRules& rules);

// Single shared prefill pass step from `pos` within [pos, total_end): honors
// align, max_rows, Class-K base_chunk preservation, cuts with max_snap_lag,
// and fresh_passes / first_long_pass.
PassStep next_prefill_pass(int pos, int total_end, int width, const PassRules& rules,
                           std::span<const int> cuts = {}, bool has_prefill_snapshot = false);

// Report all row and context branch points of split_passes over
// rows in [1, rows_max], context in [0, ctx_max] for `width` and `rules`.
SplitPassBranchPoints split_passes_branch_points(int rows_max, int64_t ctx_max, int width, const PassRules& rules);

// One contiguous (context_pos, rows) span in passes of `width`, applying the
// hard rules above. Empty where the span or width is not positive (refuse).
inline const char* split_passes_implementation_name() { return "today_hard_rules"; }
PassList split_passes(int context_pos, int rows, int width, const PassRules& rules);

// WorkKey wrapper: `single` splits (c, r) in passes of width; `fused_decode`
// runs all R rows in ONE launch (refusing any candidate with effective width
// < R; never splitting and never synthesizing a rounded mean context).
PassList split_passes(const WorkKey& key, const OffloadPlan& plan, const PassRules& rules,
                      SessionKvState session_kv = {});

// Zero-allocation variant writing directly into `out` (preserving capacity).
void split_passes_into(const WorkKey& key, const OffloadPlan& plan, const PassRules& rules,
                       std::vector<PassShape>& out, SessionKvState session_kv = {});

// Zero-allocation compressed run splitter shared by PlanPrices lookup and
// executor (Section 5). Produces O(1) runs for contiguous full-width segments
// plus irregular head/tail/cut/balanced fragments, mathematically identical to
// expanding next_prefill_pass step by step.
void split_passes_compressed_into(const WorkKey& key, int plan_width, const SplitInput& input,
                                  CompressedSplit& out, SessionKvState session_kv = {});

// Expands a CompressedSplit into an explicit PassShape vector (zero-alloc when
// `out` has capacity >= split.total_passes).
void expand_compressed_split_into(const CompressedSplit& split, std::vector<PassShape>& out);

}  // namespace flyx::plan
