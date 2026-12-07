// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::ExpertTouchSource (core/plan/expert_touch.h): section-6 physical bound
// (sole bound for buffers/workspace/fits), plus mean E[D] and E[T] for pricing
// from series with sample_count >= 2 (two rules between measured points clipped
// by physical_bound); bound_rows_per_expert populates both hot resident and cold
// expert rows.
#include <cmath>
#include <string>
#include <vector>

#include "core/plan/expert_touch.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

void physical_bound_is_sole_bound() {
  plan::ExpertTouchSource src;
  src.set_layer(0, 8, 2);
  constexpr auto kPhys = plan::ExpertTouchKind::physical_bound;
  check(src.physical_bound(0, 4, 1) == plan::ExpertTouch{2, 2.0, kPhys}, "1 row, 4 cold: D=2 T=2 (physical_bound)");
  check(src.physical_bound(0, 2, 2) == plan::ExpertTouch{4, 4.0, kPhys}, "2 rows, 6 cold: D=4 T=4 (physical_bound)");
  check(src.physical_bound(0, 4, 256) == plan::ExpertTouch{4, 512.0, kPhys},
        "256 rows, 4 cold: D=4 T=512 (physical_bound)");
  check(src.physical_bound(0, 8, 16) == plan::ExpertTouch{0, 0.0, kPhys}, "all resident: D=0 T=0 (physical_bound)");
  check(src.physical_bound(0, 4, 0) == plan::ExpertTouch{0, 0.0, kPhys}, "0 rows: D=0 T=0 (physical_bound)");
  // Even after measured router means are recorded, physical_bound() is untouched.
  src.record(0, 4, plan::ExpertTouchPoint{16, 1.0, 2.0, 4});
  check(src.physical_bound(0, 4, 16) == plan::ExpertTouch{4, 32.0, kPhys},
        "measured router stats never lower physical_bound");
  check(src.implementation_name() == std::string("physical_bound_tightened_by_measured_series"),
        "the table records the section-6 implementation name");
}

void one_observation_does_not_lower_other_rows_and_mean_enters_at_two() {
  plan::ExpertTouchSource src;
  src.set_layer(0, 64, 8);
  constexpr auto kMean = plan::ExpertTouchKind::measured_mean;
  // 1-unit all-resident observation at r=8: must NOT lower r=8 or r=4!
  src.record(0, 0, plan::ExpertTouchPoint{8, 0.0, 0.0, 1});
  check(src.expert_touch(0, 0, 8) == src.physical_bound(0, 0, 8),
        "single-unit observation at r=8 keeps physical_bound at r=8");
  check(src.expert_touch(0, 0, 4) == src.physical_bound(0, 0, 4),
        "single-unit all-resident observation at r=8 never lowers r=4");

  // 2nd unit at r=8 enters pricing with mean E[D], E[T].
  src.record(0, 0, plan::ExpertTouchPoint{8, 10.0, 16.0, 1});
  check(src.expert_touch(0, 0, 8) == plan::ExpertTouch{5, 8.0, kMean},
        "two units yield running mean (D=5, T=8, measured_mean)");
  check(src.expert_touch(0, 0, 4) == plan::ExpertTouch{5, 8.0, kMean}, "rule (a) caps fewer rows at mean");
  check(src.expert_touch(0, 0, 16) == plan::ExpertTouch{10, 16.0, kMean}, "rule (b) scales more rows from mean");
  // Rule (b) clipped by physical_bound: at r=200, 125 clipped to 64.
  check(src.expert_touch(0, 0, 200) == plan::ExpertTouch{64, 200.0, kMean},
        "two-rule extrapolation clipped by physical_bound");

  // Per-(layer, resident) isolation + junk points ignored.
  check(src.expert_touch(0, 32, 8) == src.physical_bound(0, 32, 8), "other resident counts keep physical bound");
  src.record(0, 0, plan::ExpertTouchPoint{0, 0, 0.0, 4});
  src.record(0, 0, plan::ExpertTouchPoint{-4, 1000, 1e9, 4});
  check(src.expert_touch(0, 0, 8) == plan::ExpertTouch{5, 8.0, kMean}, "junk points ignored");
}

void exact_width_mean_never_overwritten_by_another_width() {
  // Blocking #6 probe: 2 samples at r=2 (D=2, T=3) and 2 samples at r=4 (D=0, T=0).
  // r=2 must return its own exact measured mean (2/3), NEVER overwritten to 0/0 by r=4;
  // r=4 returns its own exact measured mean (0/0); unmeasured r=3 between the
  // contradictory rule-(a) pair falls back cleanly to physical_bound.
  plan::ExpertTouchSource src;
  src.set_layer(0, 8, 2);
  src.record(0, 4, plan::ExpertTouchPoint{2, 2.0, 3.0, 2});
  src.record(0, 4, plan::ExpertTouchPoint{4, 0.0, 0.0, 2});

  const plan::ExpertTouch at2 = src.expert_touch(0, 4, 2);
  check(at2 == plan::ExpertTouch{2, 3.0, plan::ExpertTouchKind::measured_mean},
        "r=2 returns its own exact measured mean (2/3), never overwritten by r=4 (0/0)");
  const plan::ExpertTouch at4 = src.expert_touch(0, 4, 4);
  check(at4 == plan::ExpertTouch{0, 0.0, plan::ExpertTouchKind::measured_mean},
        "r=4 returns its own exact measured mean (0/0)");
  const plan::ExpertTouch at3 = src.expert_touch(0, 4, 3);
  check(at3 == src.physical_bound(0, 4, 3) && at3.kind == plan::ExpertTouchKind::physical_bound,
        "unmeasured r=3 between contradictory rule-(a) points falls back to physical_bound");
  const plan::ExpertTouch phys2 = src.physical_bound(0, 4, 2);
  check(phys2 == plan::ExpertTouch{4, 4.0, plan::ExpertTouchKind::physical_bound},
        "physical_bound stays untouched by measured means");

  // Also check measured_row_widths() reports eligible measured widths for table edges.
  const std::vector<int> widths = src.measured_row_widths();
  check(widths == std::vector<int>({2, 4}), "measured_row_widths reports eligible widths {2, 4}");
}

void unknown_layer_refuses() {
  plan::ExpertTouchSource src;
  const plan::ExpertTouch t = src.expert_touch(7, 0, 16);
  check(t.distinct < 0 && t.kind == plan::ExpertTouchKind::unknown, "a layer never registered refuses");
  src.set_layer(7, 4, 2);
  check(src.expert_touch(7, 0, 16) == plan::ExpertTouch{4, 32.0, plan::ExpertTouchKind::physical_bound},
        "registered late: bound answers");
}

void hot_and_cold_canonical_fill() {
  // Cold-only overload.
  const std::vector<double> v = plan::bound_rows_per_expert(8, {4, 5, 6, 7}, plan::ExpertTouch{4, 512.0});
  check(v.size() == 8 && v[0] == 0.0 && v[4] == 128.0 && v[7] == 128.0, "cold-only distributes T across D");

  // Mixed resident + cold 6-arg overload (Blocking #5a fix):
  // 8 experts, top_k=2, 16 rows => 32 routed rows total.
  // Cold D=2, T=8.0 -> cold experts 4,5 get 4.0 each; hot resident 0..3 get 32 - 8 = 24 rows (6.0 each).
  const std::vector<double> mixed =
      plan::bound_rows_per_expert(8, 2, 16, {0, 1, 2, 3}, {4, 5, 6, 7}, plan::ExpertTouch{2, 8.0});
  check(mixed.size() == 8, "mixed fill covers all experts");
  double hot_sum = mixed[0] + mixed[1] + mixed[2] + mixed[3];
  double cold_sum = mixed[4] + mixed[5] + mixed[6] + mixed[7];
  check(std::fabs(hot_sum - 24.0) <= 1e-9, "hot resident experts receive r*top_k - T rows");
  check(std::fabs(cold_sum - 8.0) <= 1e-9 && mixed[4] == 4.0 && mixed[5] == 4.0 && mixed[6] == 0.0,
        "cold experts receive T across D");

  // Fully resident (all experts on GPU, D=0, T=0): hot experts still get ALL r * top_k GEMM rows!
  const std::vector<double> full_res =
      plan::bound_rows_per_expert(8, 2, 16, {0, 1, 2, 3, 4, 5, 6, 7}, {}, plan::ExpertTouch{0, 0.0});
  double full_hot = 0;
  for (double x : full_res) full_hot += x;
  check(std::fabs(full_hot - 32.0) <= 1e-9 && full_res[0] > 0.0,
        "fully resident experts receive non-zero r * top_k GEMM rows");
}

void zero_miss_rounds_and_point_inspection() {
  plan::ExpertTouchSource src;
  src.set_layer(3, 128, 8);
  src.record(3, 48, plan::ExpertTouchPoint{1, 2.0, 2.0, 1});
  check(src.recorded_points().size() == 1, "recorded_points exposes stored series point");
  const auto* pt1 = src.exact_point(3, 48, 1);
  check(pt1 != nullptr && pt1->sample_count == 1, "exact_point returns 1-unit entry");
  check(src.expert_touch(3, 48, 1).kind == plan::ExpertTouchKind::physical_bound,
        "1-unit observation falls back to physical_bound");

  // A 0-miss round reduces E[D] and E[T] to (1.0, 1.0) and activates measured_mean at sample_count == 2.
  src.record(3, 48, plan::ExpertTouchPoint{1, 0.0, 0.0, 1});
  const auto* pt2 = src.exact_point(3, 48, 1);
  check(pt2 != nullptr && pt2->sample_count == 2, "exact_point accumulates sample_count across 0-miss round");
  const auto eff = src.expert_touch(3, 48, 1);
  check(eff.kind == plan::ExpertTouchKind::measured_mean && std::fabs(eff.distinct - 1.0) <= 1e-9 &&
            std::fabs(eff.touched_rows - 1.0) <= 1e-9,
        "0-miss round enters measured_mean at 2 units");
}

}  // namespace

int main() {
  physical_bound_is_sole_bound();
  one_observation_does_not_lower_other_rows_and_mean_enters_at_two();
  exact_width_mean_never_overwritten_by_another_width();
  unknown_layer_refuses();
  hot_and_cold_canonical_fill();
  zero_miss_rounds_and_point_inspection();
  return flyx::test::finish("expert_touch_test");
}
