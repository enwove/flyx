// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::split_passes (core/plan/split_passes.h): the exact single function the
// price and the executor share. Applies prefill_align, seq_limits max_rows,
// FLYX_MAX_ROWS Class-K tail preservation, and the fresh_passes /
// first_long_pass long-pass rules. No message cuts: priced lists never carry
// them, the executor honours them on top.
#include <algorithm>
#include <array>
#include <vector>

#include "core/plan/split_passes.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

plan::PassRules plain() { return plan::PassRules{}; }

void basic_chunking() {
  // 2049 rows in passes of 1024, no base grid: straight chunking.
  const plan::PassList l = plan::split_passes(0, 2049, 1024, plain());
  check(l.passes == std::vector<plan::PassShape>{{0, 1024}, {1024, 1024}, {2048, 1}},
        "chunking covers the span exactly");
  // A decode round (rows <= FLYX_MAX_ROWS) is one pass.
  const plan::PassList d = plan::split_passes(4096, 3, 1024, plain());
  check(d.passes == std::vector<plan::PassShape>{{4096, 3}}, "a round is one pass at its context");
  // Context offsets carry through.
  const plan::PassList c = plan::split_passes(100, 40, 32, plain());
  check(c.passes == std::vector<plan::PassShape>{{100, 32}, {132, 8}}, "pass contexts follow the span");
}

void max_rows_cap() {
  // seq_limits max_rows caps the pass width.
  plan::PassRules r;
  r.max_rows = 16;
  const plan::PassList l = plan::split_passes(0, 100, 1024, r);
  check(l.passes.size() == 7, "max_rows 16 over 100 rows: 7 passes");
  if (l.passes.size() == 7) {
    for (size_t i = 0; i < 6; ++i) check(l.passes[i].rows == 16, "full capped passes");
    check(l.passes[6] == plan::PassShape{96, 4}, "capped tail");
  }
  // Blocking #3 regression: width=8, max_rows=8, base_chunk=32 on 40 rows must
  // cap base_chunk to max_rows (never emit a 32-row pass).
  plan::PassRules k;
  k.max_rows = 8;
  k.base_chunk = 32;
  const plan::PassList capped_k = plan::split_passes(0, 40, 8, k);
  check(capped_k.passes ==
            std::vector<plan::PassShape>{{0, 8}, {8, 8}, {16, 8}, {24, 8}, {32, 8}},
        "width=8 max_rows=8 base_chunk=32 caps every pass at 8");
  // Long-pass region also respects max_rows.
  plan::PassRules fl;
  fl.max_rows = 32;
  fl.fresh_cut = 0;
  fl.fresh_last = 0;
  const plan::PassList capped_fl = plan::split_passes(0, 65, 1024, fl);
  for (const auto& p : capped_fl.passes) check(p.rows <= 32, "long-pass region never exceeds max_rows");
}

void align_and_cuts() {
  // prefill_align > 1 brings an unaligned start onto the alignment grid.
  plan::PassRules a;
  a.align = 16;
  const plan::PassList aligned = plan::split_passes(8, 40, 32, a);
  check(aligned.passes == std::vector<plan::PassShape>{{8, 24}, {32, 16}},
        "align=16 ends pass 0 at aligned boundary 32");

  // Cuts with max_snap_lag via shared next_prefill_pass:
  plan::PassRules c;
  c.align = 16;
  c.max_snap_lag = 32;
  const int cuts1[] = {32};
  // Cut at 32 inside [0, 40): end=40 has (40/16)*16 == 32, and 40 - 32 <= max_snap_lag -> crossed!
  const plan::PassStep crossed = plan::next_prefill_pass(0, 40, 48, c, cuts1, false);
  check(crossed.end == 40 && crossed.crossed == 32, "aligned cut within max_snap_lag is crossed");
  // Cut at 16 inside [0, 64): end - c = 48 > max_snap_lag -> splits at 16!
  const int cuts2[] = {16};
  const plan::PassStep split_lag = plan::next_prefill_pass(0, 64, 64, c, cuts2, false);
  check(split_lag.end == 16 && split_lag.crossed == -1, "cut past max_snap_lag ends the pass");
  // Unaligned cut at 20 with prefill_snapshot alone within lag -> crossed; two cuts -> ends at first.
  const int cuts_unaligned[] = {20};
  const plan::PassStep snap_crossed = plan::next_prefill_pass(0, 64, 48, c, cuts_unaligned, true);
  check(snap_crossed.end == 48 && snap_crossed.crossed == 20, "sole unaligned cut with prefill_snapshot crosses");
  const int two_cuts[] = {20, 32};
  const plan::PassStep split_two = plan::next_prefill_pass(0, 64, 48, c, two_cuts, true);
  check(split_two.end == 20 && split_two.crossed == -1, "two cuts in one pass split at the first");
}

void class_k_tail() {
  // Mirrors Engine::prefill_end on the base grid: 2049 rows joined to 4096 on
  // a 1024 base keep the 1-row tail whole (2048 + 1, never 1024 + 1024 + 1).
  plan::PassRules r;
  r.base_chunk = 1024;
  const plan::PassList l = plan::split_passes(0, 2049, 4096, r);
  check(l.passes == std::vector<plan::PassShape>{{0, 2048}, {2048, 1}}, "Class-K preserves the short tail");
  // 2065 rows has a 17-row tail (> FLYX_MAX_ROWS=16): absorbed into one 2065-row pass!
  const plan::PassList g = plan::split_passes(0, 2065, 4096, r);
  check(g.passes == std::vector<plan::PassShape>{{0, 2065}}, "Class-K absorbs 17-row tail");
  // 2064 rows has a 16-row tail (<= FLYX_MAX_ROWS): preserved as 2048 + 16!
  const plan::PassList h = plan::split_passes(0, 2064, 4096, r);
  check(h.passes == std::vector<plan::PassShape>{{0, 2048}, {2048, 16}}, "Class-K preserves 16-row tail");
  // Mirrors elastic_load_test checkpoint cuts at 1032 vs 2000 on 3000-token span.
  check(plan::base_prefill_end(0, 3000, 4096, 1032, r) == 1024 &&
            plan::base_prefill_end(0, 3000, 4096, 2000, r) == 2048,
        "Class-K base_prefill_end matches Engine::prefill_end at both sides of a chunk boundary");
  // Where the tail is long, the Class-K extension still takes the width it may.
  const plan::PassList m = plan::split_passes(0, 2048, 4096, r);
  check(m.passes == std::vector<plan::PassShape>{{0, 2048}}, "Class-K extends to the width limit");
  // Widened base=256, chunk=585, total=590 must stop at 512 instead of clipping
  // the 78-token tail to 585 + 5 (which would create a 5-token round tail).
  plan::PassRules w585;
  w585.base_chunk = 256;
  check(plan::base_prefill_end(0, 590, 585, 590, w585) == 512,
        "Class-K stops at 512 instead of clipping past chunk limit");
}

void long_pass_region() {
  // Mirrors Generation::prefill past fresh_last: 65 rows in a 32-wide long
  // region take 31, 17 and 17 (Session::first_long_pass on 32-row passes).
  plan::PassRules r;
  r.fresh_cut = 0;
  r.fresh_last = 0;
  const plan::PassList l = plan::split_passes(0, 65, 32, r);
  check(l.passes == std::vector<plan::PassShape>{{0, 31}, {31, 17}, {48, 17}}, "long-pass region splits 31/17/17");
  // 33 rows cannot hold long passes (k * 17 > 33): plain chunking.
  const plan::PassList s = plan::split_passes(0, 33, 32, r);
  check(s.passes == std::vector<plan::PassShape>{{0, 32}, {32, 1}}, "33 rows: no long passes fit");
  // Before the cut the region rule does not apply.
  plan::PassRules b;
  b.fresh_cut = 64;
  b.fresh_last = 64;
  const plan::PassList t = plan::split_passes(0, 65, 32, b);
  check(t.passes == std::vector<plan::PassShape>{{0, 32}, {32, 32}, {64, 1}}, "before the cut: plain chunking");

  // Finding 2 branch-point reporting: width=32, fresh_last=0 splits 33 as [32,1]
  // and 34 as [17,17], then grows pass-by-pass until 65 ([31,17,17]).
  // split_passes_branch_points MUST report 34 and 65!
  const plan::PassList p34 = plan::split_passes(0, 34, 32, r);
  check(p34.passes == std::vector<plan::PassShape>{{0, 17}, {17, 17}}, "34 rows: [17, 17]");
  const plan::SplitPassBranchPoints bp = plan::split_passes_branch_points(100, 100, 32, r);
  auto has_row = [&](int x) { return std::find(bp.row_edges.begin(), bp.row_edges.end(), x) != bp.row_edges.end(); };
  check(has_row(33) && has_row(34) && has_row(65) && has_row(97),
        "split_passes_branch_points reports [32,1]->[17,17] edge 34 and 65/97 transitions");
}

void wrapper_keys() {
  plan::OffloadPlan p;
  p.rows_per_pass = 32;
  // Single: c recovers directly from WorkKey.
  const plan::SessionKv kv[] = {{7, 50}};
  const plan::PassList l = plan::split_passes(plan::make_single_key(100, 7), p, plain(), {kv});
  check(l.passes.size() == 4, "100 rows in 32-wide passes: 4");
  if (l.passes.size() == 4) {
    check(l.passes[0] == plan::PassShape{50, 32} && l.passes[3] == plan::PassShape{146, 4},
          "single wrapper keeps the recovered context");
  }
  // Fused (Finding 4): runs all R rows in ONE launch carrying the exact RequestShape span,
  // NEVER splits a narrower candidate (width=2 vs R=4 refuses with empty PassList).
  const std::array<plan::RequestShape, 2> r13 = {plan::RequestShape{1, 0}, plan::RequestShape{3, 1}};
  const std::array<plan::RequestShape, 2> r22 = {plan::RequestShape{2, 0}, plan::RequestShape{2, 1}};
  const plan::WorkKey fused_a = plan::make_work_key(r13);
  const plan::WorkKey fused_b = plan::make_work_key(r22);
  const plan::PassList fa = plan::split_passes(fused_a, p, plain());
  const plan::PassList fb = plan::split_passes(fused_b, p, plain());
  check(fa.passes.size() == 1 && fa.passes[0].rows == 4 && fa.passes[0].requests.size() == 2 &&
            fa.passes[0].requests[1].rows == 3,
        "1+3 fused unit runs in 1 pass carrying exact RequestShape span");
  check(fb.passes.size() == 1 && fb.passes[0].rows == 4 && fb.passes[0].requests.size() == 2 &&
            fb.passes[0].requests[1].rows == 2,
        "2+2 fused unit runs in 1 pass carrying exact RequestShape span");
  plan::OffloadPlan narrow;
  narrow.rows_per_pass = 2;
  check(plan::split_passes(fused_a, narrow, plain()).passes.empty(),
        "fused_decode refuses narrower candidate width=2 for R=4 (never splits into 2 passes)");
  // Degenerate inputs refuse with an empty list.
  check(plan::split_passes(plan::WorkKey{}, p, plain()).passes.empty(), "empty key: no passes");
  plan::OffloadPlan zero;
  check(plan::split_passes(plan::make_single_key(10), zero, plain()).passes.empty(), "zero width: no passes");
}

}  // namespace

void rebuild_plan_lifts_session_cap_for_pricing() {
  plan::PassRules capped;
  capped.max_rows = 256;
  capped.align = 1;
  plan::OffloadPlan plain = plan::make_uniform_plan(2, true, 4, 1024);
  check(plan::effective_rules_for_plan(plain, capped).max_rows == 256,
        "plan without relayout keeps the session cap");
  plan::OffloadPlan rebuild = plain;
  plan::MoveStep relayout{plan::MoveStep::Action::relayout_session, -1, 256, 4096, 0, true, false};
  relayout.rows_cap_to = 4096;
  rebuild.moves_before.steps.push_back(std::move(relayout));
  rebuild.rows_per_pass = 4096;
  const plan::PassRules lifted = plan::effective_rules_for_plan(rebuild, capped);
  check(lifted.max_rows == 4096, "rebuild plan prices under the lifted cap");
  check(plan::effective_width(rebuild.rows_per_pass, lifted) == 4096, "rebuild executes wide passes");
  check(plan::effective_width(rebuild.rows_per_pass, capped) == 256, "capped rules would clamp it narrow");
}

int main() {
  basic_chunking();
  max_rows_cap();
  align_and_cuts();
  class_k_tail();
  long_pass_region();
  wrapper_keys();
  rebuild_plan_lifts_session_cap_for_pricing();
  return flyx::test::finish("split_passes_test");
}
