// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::split_passes (core/plan/split_passes.h): the exact single function the
// price and the executor share. Applies prefill_align, seq_limits max_rows,
// FLYX_MAX_ROWS Class-K tail preservation, and the fresh_passes /
// first_long_pass long-pass rules. No message cuts: priced lists never carry
// them, the executor honours them on top.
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
}

void class_k_tail() {
  // Mirrors Engine::prefill_end on the base grid: 2049 rows joined to 4096 on
  // a 1024 base keep the 1-row tail whole (2048 + 1, never 1024 + 1024 + 1).
  plan::PassRules r;
  r.base_chunk = 1024;
  const plan::PassList l = plan::split_passes(0, 2049, 4096, r);
  check(l.passes == std::vector<plan::PassShape>{{0, 2048}, {2048, 1}}, "Class-K preserves the short tail");
  // Where the tail is long, the Class-K extension still takes the width it may.
  const plan::PassList m = plan::split_passes(0, 2048, 4096, r);
  check(m.passes == std::vector<plan::PassShape>{{0, 2048}}, "Class-K extends to the width limit");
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
}

void wrapper_keys() {
  plan::OffloadPlan p;
  p.rows_per_pass = 32;
  // Single: c recovers exactly from A.
  const plan::PassList l = plan::split_passes(plan::make_single_key(100, 50), p, plain());
  check(l.passes.size() == 4, "100 rows in 32-wide passes: 4");
  if (l.passes.size() == 4) {
    check(l.passes[0] == plan::PassShape{50, 32} && l.passes[3] == plan::PassShape{146, 4},
          "single wrapper keeps the recovered context");
  }
  // Fused: boundaries depend only on R and the width.
  const plan::WorkKey fused = plan::make_work_key(plan::BatchKind::fused_decode, {{1, 10}, {3, 10}});
  const plan::PassList f = plan::split_passes(fused, p, plain());
  check(f.passes.size() == 1 && f.passes[0].rows == 4, "a 4-row fused unit is one pass");
  // Degenerate inputs refuse with an empty list.
  check(plan::split_passes(plan::WorkKey{}, p, plain()).passes.empty(), "empty key: no passes");
  plan::OffloadPlan zero;
  check(plan::split_passes(plan::make_single_key(10, 0), zero, plain()).passes.empty(), "zero width: no passes");
}

}  // namespace

int main() {
  basic_chunking();
  max_rows_cap();
  class_k_tail();
  long_pass_region();
  wrapper_keys();
  return flyx::test::finish("split_passes_test");
}
