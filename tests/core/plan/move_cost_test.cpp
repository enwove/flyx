// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::MoveCost (core/plan/move_cost.h): residency_change_ms(shrink,
// evict) + residency_change_ms(grow, reload), plus graph_capture_ms once when
// the destination plan lacks a cached graph or the move invalidates graphs.
// Same-residency return (B -> R0 when B == R0) costs 0 (never double-charges).
// Non-same-residency return checks destination R0's cache state.
#include <cmath>
#include <string>

#include "core/plan/move_cost.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

bool near(double a, double b, double eps = 1e-9) { return std::fabs(a - b) <= eps; }

plan::SpeedTable speed_with_residency() {
  plan::SpeedTable s;
  std::string diag;
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::shrink, 1 << 20, 0.4, 0.5, 4, &diag),
        "shrink point records");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::shrink, 4 << 20, 1.2, 1.5, 4, &diag),
        "shrink second point records");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::grow, 1 << 20, 0.6, 0.7, 4, &diag),
        "grow point records");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::grow, 4 << 20, 1.8, 2.1, 4, &diag),
        "grow second point records");
  s.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "graph_capture", false};
  return s;
}

plan::BakedState baked(int resident) {
  plan::BakedState b;
  b.residency = {plan::LayerResidency{true, resident, 0}};
  b.move_bytes = {plan::MoveByteQuote{8, 4, 1 << 20, 0, false},
                  plan::MoveByteQuote{4, 8, 0, 1 << 20, false}};
  return b;
}

plan::OffloadPlan plan(int experts) {
  plan::OffloadPlan p;
  p.experts_per_layer = experts;
  p.rows_per_pass = 64;
  return p;
}

void stay_moves_and_single_capture() {
  plan::SpeedTable speed = speed_with_residency();
  plan::TimeSource time(speed, plan::BatchKind::single);
  plan::MoveCost moves(time);
  plan::BakedState b = baked(8);
  // Cached: A -> A costs nothing on both outward and return.
  b.cached_graph_plans = {plan(8)};
  const plan::PricedTime stay_out = moves.ms(b, plan(8));
  const plan::PricedTime stay_back = moves.ms(plan(8), b);
  check(stay_out.ok && stay_out.ms == 0 && stay_out.proven, "cached A -> A outward costs zero");
  check(stay_back.ok && stay_back.ms == 0 && stay_back.proven, "cached A -> A return costs zero");

  // Uncached: pays graph_capture_ms ONCE outward, 0 on same-residency return (never 2x).
  plan::BakedState u = baked(8);
  const plan::PricedTime cap_out = moves.ms(u, plan(8));
  const plan::PricedTime cap_back = moves.ms(plan(8), u);
  check(cap_out.ok && near(cap_out.ms, 0.5) && cap_out.proven, "uncached stay pays graph_capture_ms outward");
  check(cap_back.ok && near(cap_back.ms, 0.0) && cap_back.proven,
        "same-residency return pays zero graph capture (no double charge)");

  // Return from away checks R0's cache state, never departing plan's cache state.
  plan::BakedState r0_cached = baked(8);
  r0_cached.cached_graph_plans = {plan(8)};  // plan(4) is uncached, plan(8) IS cached
  const plan::PricedTime away_out = moves.ms(r0_cached, plan(4));
  const plan::PricedTime away_back = moves.ms(plan(4), r0_cached);
  check(away_out.ok && near(away_out.ms, 0.5 + 0.5), "outward pays shrink + uncached destination capture");
  check(away_back.ok && near(away_back.ms, 0.7), "return pays grow only (R0 is cached even though plan(4) was uncached)");

  // Uncached without a measured capture refuses.
  plan::SpeedTable nocap_speed = speed;
  nocap_speed.graph_capture_ms = {0, plan::TimeCountedBy::measurement, 0, "graph_capture", false};
  plan::TimeSource nocap_time(nocap_speed, plan::BatchKind::single);
  plan::MoveCost nocap(nocap_time);
  check(!nocap.ms(u, plan(8)).ok, "uncached plan without a measured capture refuses");

  // Single-sample capture marks proven=false.
  plan::SpeedTable one_sample = speed;
  one_sample.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 1, "graph_capture", false};
  plan::TimeSource one_time(one_sample, plan::BatchKind::single);
  plan::MoveCost one_moves(one_time);
  const plan::PricedTime one_p = one_moves.ms(u, plan(8));
  check(one_p.ok && !one_p.proven, "single-sample graph_capture_ms sets proven=false");
}

void shrink_and_grow() {
  plan::SpeedTable speed = speed_with_residency();
  plan::TimeSource time(speed, plan::BatchKind::single);
  plan::MoveCost moves(time);
  plan::BakedState b = baked(8);
  b.cached_graph_plans = {plan(4), plan(8)};
  // Shrink 8 -> 4: evict 1 MiB at shrink max_ms 0.5, no capture (cached, kept).
  const plan::PricedTime shrink = moves.ms(b, plan(4));
  check(shrink.ok && near(shrink.ms, 0.5) && shrink.proven, "shrink prices evict bytes");
  // Grow 2 -> 4: reload 1 MiB at grow max_ms 0.7, no capture (cached, kept).
  plan::BakedState g = baked(4);
  g.move_bytes = {plan::MoveByteQuote{2, 4, 0, 1 << 20, false}};
  g.cached_graph_plans = {plan(2), plan(4)};
  const plan::PricedTime grow = moves.ms(plan(2), g);
  check(grow.ok && near(grow.ms, 0.7), "grow prices reload bytes");
  // A move that invalidates graphs pays the capture even when cached.
  plan::BakedState inv = baked(8);
  inv.move_bytes = {plan::MoveByteQuote{8, 4, 1 << 20, 0, true}};
  inv.cached_graph_plans = {plan(4), plan(8)};
  const plan::PricedTime invalidate = moves.ms(inv, plan(4));
  check(invalidate.ok && near(invalidate.ms, 1.0), "invalidating move pays shrink plus capture");
  // Unquoted pair refuses naming it.
  plan::BakedState q = baked(8);
  q.cached_graph_plans = {plan(2), plan(8)};
  const plan::PricedTime missing = moves.ms(q, plan(2));
  check(!missing.ok && missing.missing.find("8->2") != std::string::npos,
        "unquoted move bytes refuse naming the pair");
  // Unmeasured residency series refuses naming its scope.
  plan::SpeedTable empty;
  plan::TimeSource empty_time(empty, plan::BatchKind::single);
  plan::MoveCost empty_moves(empty_time);
  plan::BakedState qb = baked(8);
  qb.cached_graph_plans = {plan(4), plan(8)};
  const plan::PricedTime unmeasured = empty_moves.ms(qb, plan(4));
  check(!unmeasured.ok && unmeasured.missing.find("shrink") != std::string::npos,
        "unmeasured residency series refuses naming its direction");
  check(std::string(plan::MoveCost::implementation_name()) == "residency_change_plus_graph_capture",
        "the table records which implementation built it");
}

}  // namespace

int main() {
  stay_moves_and_single_capture();
  shrink_and_grow();
  return flyx::test::finish("move_cost_test");
}
