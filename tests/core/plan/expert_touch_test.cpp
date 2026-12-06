// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::ExpertTouchSource (core/plan/expert_touch.h): the section-6 physical
// upper bound (distinct <= min(n_non_resident, r * top_k), touched <=
// r * top_k), tightened by measured points, never loosened by them; the
// canonical bound_rows_per_expert assignment; unknown layers refuse.
#include <cmath>
#include <string>
#include <vector>

#include "core/plan/expert_touch.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

void physical_bound() {
  plan::ExpertTouchSource src;
  src.set_layer(0, 8, 2);
  // One row touches at most top_k distinct non-resident experts.
  check(src.expert_touch(0, 4, 1) == plan::ExpertTouch{2, 2.0}, "1 row, 4 cold: D=2 T=2");
  // r * top_k below the cold count: every pair can land apart.
  check(src.expert_touch(0, 2, 2) == plan::ExpertTouch{4, 4.0}, "2 rows, 6 cold: D=4 T=4");
  // Cold count caps distinct; rows cap touched.
  check(src.expert_touch(0, 4, 256) == plan::ExpertTouch{4, 512.0}, "256 rows, 4 cold: D=4 T=512");
  // All resident: nothing non-resident touched.
  check(src.expert_touch(0, 8, 16) == plan::ExpertTouch{0, 0.0}, "all resident: D=0 T=0");
  // No rows: nothing touched.
  check(src.expert_touch(0, 4, 0) == plan::ExpertTouch{0, 0.0}, "0 rows: D=0 T=0");
  // top_k 1: one row touches one expert.
  plan::ExpertTouchSource one;
  one.set_layer(3, 128, 1);
  check(one.expert_touch(3, 120, 1) == plan::ExpertTouch{1, 1.0}, "top_k 1: D=1 T=1");
  check(src.implementation_name() == std::string("physical_bound_tightened_by_measured_series"),
        "the table records which implementation built it");
}

void measured_tightens_never_loosens() {
  plan::ExpertTouchSource src;
  src.set_layer(0, 64, 8);
  // Physical bound at 32 rows: D = min(64, 256) = 64, T = 256.
  check(src.expert_touch(0, 0, 32) == plan::ExpertTouch{64, 256.0}, "unmeasured: pure physical bound");
  // Concentrated routing observed: 32 rows touch 9 experts serving 40 rows.
  src.record(0, 0, plan::ExpertTouchPoint{32, 9, 40.0});
  check(src.expert_touch(0, 0, 32) == plan::ExpertTouch{9, 40.0}, "exact point reproduces");
  // Rule (a) at fewer rows: 16 rows touch at most 9 distinct, 40 rows.
  check(src.expert_touch(0, 0, 16) == plan::ExpertTouch{9, 40.0}, "rule (a) caps fewer rows");
  // Rule (b) at more rows: D(64)/64 <= 9/32, so D(64) <= 18; T(64) <= 80.
  check(src.expert_touch(0, 0, 64) == plan::ExpertTouch{18, 80.0}, "rule (b) scales more rows");
  // A second point tightens only where it is lower.
  src.record(0, 0, plan::ExpertTouchPoint{64, 60, 200.0});
  check(src.expert_touch(0, 0, 64) == plan::ExpertTouch{18, 80.0}, "a looser point never loosens");
  check(src.expert_touch(0, 0, 128) == plan::ExpertTouch{36, 160.0}, "tighter point propagates by rule (b)");
  // Per-(layer, resident) series: another resident count is unaffected.
  check(src.expert_touch(0, 32, 32) == plan::ExpertTouch{32, 256.0}, "other resident counts keep the physical bound");
  // Junk points are ignored, never loosen.
  src.record(0, 0, plan::ExpertTouchPoint{0, 0, 0.0});
  src.record(0, 0, plan::ExpertTouchPoint{-4, 1000, 1e9});
  check(src.expert_touch(0, 0, 32) == plan::ExpertTouch{9, 40.0}, "junk points ignored");
}

void unknown_layer_refuses() {
  plan::ExpertTouchSource src;
  const plan::ExpertTouch t = src.expert_touch(7, 0, 16);
  check(t.distinct < 0, "a layer never registered refuses");
  // Re-registering a layer replaces its shape.
  src.set_layer(7, 4, 2);
  check(src.expert_touch(7, 0, 16) == plan::ExpertTouch{4, 32.0}, "registered late: bound answers");
}

void canonical_fill() {
  // 4 cold experts, D=4 T=512: each serves 128; residents serve none.
  const std::vector<double> v = plan::bound_rows_per_expert(8, {4, 5, 6, 7}, plan::ExpertTouch{4, 512.0});
  check(v.size() == 8, "fill covers every expert");
  double sum = 0;
  int nonzero = 0;
  for (size_t i = 0; i < v.size(); ++i) {
    sum += v[i];
    if (v[i] > 0) {
      ++nonzero;
      check(i >= 4, "only cold experts serve rows");
      check(v[i] == 128.0, "T shared evenly over the D touched experts");
    }
  }
  check(nonzero == 4 && sum == 512.0, "exactly D nonzero summing to T");
  // Fewer touched than cold: only the first D cold experts serve.
  const std::vector<double> w = plan::bound_rows_per_expert(8, {4, 5, 6, 7}, plan::ExpertTouch{2, 100.0});
  check(w[4] == 50.0 && w[5] == 50.0 && w[6] == 0.0 && w[7] == 0.0, "first D cold experts share T");
  // Degenerate touches: nothing served.
  const std::vector<double> z = plan::bound_rows_per_expert(8, {4, 5, 6, 7}, plan::ExpertTouch{0, 0.0});
  for (double r : z) check(r == 0.0, "D=0 serves nothing");
  const std::vector<double> u = plan::bound_rows_per_expert(8, {4, 5, 6, 7}, plan::ExpertTouch{-1, -1.0});
  for (double r : u) check(r == 0.0, "unknown touch serves nothing");
}

}  // namespace

int main() {
  physical_bound();
  measured_tightens_never_loosens();
  unknown_layer_refuses();
  canonical_fill();
  return flyx::test::finish("expert_touch_test");
}
