// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// RefineFetchSource (Scenario B two-layer model): physical bound, measured
// means with the >= 2-unit rule, two-rule interpolation clipped by the bound,
// unknown layers, and sample-unit counts. CPU-only.
#include <cmath>
#include <string>
#include <vector>

#include "core/plan/refine_fetch.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

bool near(double a, double b, double eps = 1e-9) {
  return std::fabs(a - b) <= eps * std::max(1.0, std::fabs(b));
}

void unknown_layer_uses_bound() {
  plan::RefineFetchSource src;
  check(!src.has_layer(7), "no series: unknown layer");
  const auto f = src.fetch(7, 64, 1000.0);
  check(f.kind == plan::RefineFetchKind::physical_bound && near(f.fetched_per_row, 1000.0),
        "unknown layer still prices the physical bound (no refusal: the bound needs no samples)");
}

void bound_without_samples() {
  plan::RefineFetchSource src;
  src.record(0, plan::RefineFetchPoint{64, 10.0, 2.0, 1});
  const auto f = src.fetch(0, 64, 500.0);
  check(f.kind == plan::RefineFetchKind::physical_bound && near(f.fetched_per_row, 500.0) &&
            near(f.transfers, 1.0) && f.sample_units == 0,
        "one sample is not a measurement: price uses the bound");
}

void measured_mean_after_two_units() {
  plan::RefineFetchSource src;
  src.record(1, plan::RefineFetchPoint{32, 40.0, 3.0, 1});
  src.record(1, plan::RefineFetchPoint{32, 44.0, 5.0, 1});
  const auto f = src.fetch(1, 32, 1000.0);
  check(f.kind == plan::RefineFetchKind::measured_mean && near(f.fetched_per_row, 42.0) &&
            near(f.transfers, 4.0) && f.sample_units == 2,
        "two units enter pricing as their exact mean (42 pairs/row, 4 transfers)");
  // Clipped by the physical bound, never overwritten by another width.
  const auto g = src.fetch(1, 32, 10.0);
  check(g.kind == plan::RefineFetchKind::measured_mean && near(g.fetched_per_row, 10.0),
        "measured mean clipped by the physical bound");
}

void two_rule_between_widths() {
  plan::RefineFetchSource src;
  src.record(2, plan::RefineFetchPoint{16, 100.0, 1.0, 3});
  src.record(2, plan::RefineFetchPoint{64, 200.0, 1.0, 3});
  // Interior: min(cap 200, ray 100*32/16 = 200) = 200.
  const auto m = src.fetch(2, 32, 1e9);
  check(m.kind == plan::RefineFetchKind::measured_mean && near(m.fetched_per_row, 200.0),
        "two-rule interpolation between healthy widths");
  // Below first: capped by the first point.
  const auto lo = src.fetch(2, 8, 1e9);
  check(near(lo.fetched_per_row, 100.0), "below first width: first-point cap");
  // Above last: linear ray from the last point.
  const auto hi = src.fetch(2, 128, 1e9);
  check(near(hi.fetched_per_row, 400.0), "above last width: linear ray");
}

void shared_selection_fn() {
  // The one shared function: 2 heads, denom 16, least 32, no recent, no cap.
  // pairs(100) = 50, sampled = 1 + 49/16 = 4, k = min(4, 50) = 4, least wins: 32.
  check(flyx::kv_storage::strata_selected_total(100, 2, 16, 32, 0, 0) == 64,
        "shared selection: 2 heads x max(least 32, sampled 4)");
  check(flyx::kv_storage::strata_selected_total(100, 2, 0, 32, 0, 0) == 0,
        "denom 0 selects none (the copy alone)");
  check(flyx::kv_storage::strata_selected_total(0, 2, 16, 32, 0, 0) == 0,
        "empty span selects none");
  check(flyx::kv_storage::strata_selected_total(100, 0, 16, 32, 0, 0) == 0,
        "no heads selects none");
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  unknown_layer_uses_bound();
  bound_without_samples();
  measured_mean_after_two_units();
  two_rule_between_widths();
  shared_selection_fn();
  return flyx::test::finish("refine_fetch_test");
}
