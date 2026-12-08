// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::MoveCost (core/plan/move_cost.h): residency_change_ms(shrink,
// evict) + residency_change_ms(grow, reload), plus graph_capture_ms once when
// the destination plan lacks a cached graph or the move invalidates graphs.
// Same-residency return (B -> R0 when B == R0) costs 0 (never double-charges).
// Non-same-residency return checks destination R0's cache state.
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "core/plan/move_cost.h"
#include "core/plan/plan_facts.h"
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
  return plan::make_uniform_plan(1, true, experts, 64);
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

void return_graph_matches_exact_destination_shape() {
  // Backlog #1: cached graph with same experts_per_layer but DIFFERENT
  // rows_per_pass, cold_path, or order must NOT waive return graph_capture_ms!
  plan::SpeedTable speed = speed_with_residency();
  plan::TimeSource time(speed, plan::BatchKind::single);
  plan::MoveCost moves(time);
  plan::BakedState b = baked(8);
  plan::OffloadPlan cached_narrow = plan(8);
  cached_narrow.rows_per_pass = 1;  // cached at width 1, NOT width 64
  b.cached_graph_plans = {cached_narrow};

  // Returning from plan(4, width=64) without return_graph_plan checks destination
  // plan(8, width=64) -> NOT cached -> MUST pay grow (0.7) + capture (0.5) = 1.2!
  const plan::PricedTime uncached_shape = moves.ms(plan(4), b);
  check(uncached_shape.ok && near(uncached_shape.ms, 0.7 + 0.5),
        "cached narrow graph at same experts_per_layer does NOT waive capture for wide destination");

  // Setting return_graph_plan = cached_narrow (width=1) matches exact destination shape -> 0.7 only!
  b.return_graph_plan = cached_narrow;
  const plan::PricedTime matched_shape = moves.ms(plan(4), b);
  check(matched_shape.ok && near(matched_shape.ms, 0.7),
        "exact return_graph_plan match waives return graph capture");

  // Differing cold_path on return_graph_plan does NOT match cached graph -> pays capture!
  plan::OffloadPlan diff_cold = cached_narrow;
  for (auto& lp : diff_cold.layers) lp.cold_path = interfaces::ColdExpertPath::cpu;
  b.return_graph_plan = diff_cold;
  const plan::PricedTime bad_cold = moves.ms(plan(4), b);
  check(bad_cold.ok && near(bad_cold.ms, 0.7 + 0.5),
        "mismatched cold_path on return_graph_plan pays return graph capture");

  // Differing order on return_graph_plan does NOT match cached graph -> pays capture!
  plan::OffloadPlan diff_order = cached_narrow;
  diff_order.order = interfaces::PrefillOrder::layer_by_layer;
  b.return_graph_plan = diff_order;
  const plan::PricedTime bad_order = moves.ms(plan(4), b);
  check(bad_order.ok && near(bad_order.ms, 0.7 + 0.5),
        "mismatched order on return_graph_plan pays return graph capture");
}

void own_row_buffers_measured_alloc_and_free() {
  plan::SpeedTable speed = speed_with_residency();
  std::string diag;
  constexpr double kMiB = 1024.0 * 1024.0;
  check(plan::record_row_buffer_point(speed, false, 256.0 * kMiB, 5.0, 5.5, 3, &diag),
        "row_buffer_alloc small point records");
  check(plan::record_row_buffer_point(speed, false, 1246.0 * kMiB, 23.0, 24.5, 3, &diag),
        "row_buffer_alloc large point records");
  check(plan::record_row_buffer_point(speed, true, 256.0 * kMiB, 4.0, 4.5, 3, &diag),
        "row_buffer_free small point records");
  check(plan::record_row_buffer_point(speed, true, 1246.0 * kMiB, 20.0, 22.0, 3, &diag),
        "row_buffer_free large point records");

  plan::TimeSource time(speed, plan::BatchKind::single);
  plan::MoveCost moves(time);
  plan::BakedState b = baked(8);  // cached_graph_plans is empty (no round graph captured yet)

  plan::OffloadPlan wide_stay = plan(8);
  wide_stay.rows_per_pass = 4096;
  wide_stay.own_row_buffers = true;
  plan::PlanTrafficOverlay qc;
  qc.workspace_bytes = uint64_t(1246.0 * kMiB);

  // Stay with own_row_buffers=true: outward pays measured alloc (24.5 ms) and does NOT charge graph_capture_ms (0.5);
  // return pays measured free (22.0 ms), NOT 0 ms!
  const plan::PricedTime out_stay = moves.ms(b, wide_stay, &qc);
  const plan::PricedTime back_stay = moves.ms(wide_stay, b, &qc);
  check(out_stay.ok && near(out_stay.ms, 24.5) && out_stay.proven,
        "own_row_buffers stay outward pays measured alloc only (no graph_capture_ms)");
  check(back_stay.ok && near(back_stay.ms, 22.0) && back_stay.proven,
        "own_row_buffers stay return pays measured free (not 0)");

  // Loan with own_row_buffers=true: outward pays shrink (0.5) + alloc (24.5), NO outward graph_capture_ms;
  // return pays free (22.0) + grow (0.7) + return graph_capture_ms (0.5, since R0 uncached) = 23.2.
  plan::OffloadPlan wide_loan = plan(4);
  wide_loan.rows_per_pass = 4096;
  wide_loan.own_row_buffers = true;
  plan::PlanTrafficOverlay loan_qc;
  loan_qc.workspace_bytes = uint64_t(1246.0 * kMiB);
  loan_qc.evict_bytes = 1 << 20;
  loan_qc.reload_bytes = 0;
  loan_qc.return_evict_bytes = 0;
  loan_qc.return_reload_bytes = 1 << 20;
  const plan::PricedTime out_loan = moves.ms(b, wide_loan, &loan_qc);
  const plan::PricedTime back_loan = moves.ms(wide_loan, b, &loan_qc);
  check(out_loan.ok && near(out_loan.ms, 0.5 + 24.5) && out_loan.proven,
        "own_row_buffers loan outward pays shrink + measured alloc (no outward graph_capture_ms)");
  check(back_loan.ok && near(back_loan.ms, 22.0 + 0.7 + 0.5) && back_loan.proven,
        "own_row_buffers loan return pays measured free + grow + uncached return graph_capture_ms");

  // Missing row_buffer measurement refuses cleanly naming its scope.
  plan::SpeedTable no_rb = speed_with_residency();
  plan::TimeSource no_rb_time(no_rb, plan::BatchKind::single);
  plan::MoveCost no_rb_moves(no_rb_time);
  const plan::PricedTime miss_out = no_rb_moves.ms(b, wide_stay, &qc);
  const plan::PricedTime miss_back = no_rb_moves.ms(wide_stay, b, &qc);
  check(!miss_out.ok && miss_out.missing.find("row_buffer_alloc_ms") != std::string::npos,
        "unmeasured own_row_buffers outward refuses naming row_buffer_alloc_ms");
  check(!miss_back.ok && miss_back.missing.find("row_buffer_free_ms") != std::string::npos,
        "unmeasured own_row_buffers return refuses naming row_buffer_free_ms");
  const plan::PricedTime no_quote = moves.ms(b, wide_stay, nullptr);
  check(!no_quote.ok && no_quote.missing.find("workspace_bytes") != std::string::npos,
        "own_row_buffers without quoted workspace_bytes refuses");
}

void dense_returns_are_priced_per_item() {
  plan::PlanFacts facts;
  facts.memory.layers.resize(2);
  plan::MeasurementSeries pcie;
  pcie.varies = plan::MeasurementSeries::Varies::bytes;
  pcie.device = interfaces::WorkStage::Device::pcie_h2d;
  pcie.host_memory_class = plan::HostMemoryClass::pinned;
  pcie.points = {{0, 0, 0, 1000, 1.0, 1.0, 3, 1000},
                 {0, 0, 0, 2000, 2.0, 2.0, 3, 2000}};
  check(plan::insert_measurement_series(facts.speed_table, pcie, nullptr), "install per-item PCIe ladder");
  const plan::TimeSource time(facts.speed_table, plan::BatchKind::single);
  const plan::MoveCost moves(time);
  plan::MoveList list;
  for (int layer = 0; layer < 2; ++layer) {
    plan::MoveStep step;
    step.action = plan::MoveStep::Action::bring_in_dense_layer;
    step.layer = layer;
    step.bytes = 2000;
    step.ideal_pcie = true;
    list.steps.push_back(step);
  }
  bool ideal = false;
  const auto result = moves.price_move_list(list, facts, {}, nullptr, false, true, &ideal);
  check(result.ok && result.proven && ideal && near(result.ms, 4.0),
        "two 2000-byte return transfers are each bounded by the 2000-byte ladder endpoint");
}

void serving_loan_uses_serving_measurements() {
  plan::PlanFacts facts;
  for (bool release : {false, true}) {
    check(plan::record_row_buffer_point(facts.speed_table, release, 1000, 90, 90, 3, nullptr),
          "record independent small loan");
    check(plan::record_row_buffer_point(facts.speed_table, release, 4000, 200, 200, 3, nullptr),
          "record independent wide loan");
    const double ms = release ? 3 : 6;
    check(plan::record_row_buffer_point(facts.speed_table, release, 1000, ms, ms, 3, nullptr, true),
          "record serving loan at the same bytes");
  }
  const plan::TimeSource time(facts.speed_table, plan::BatchKind::single);
  const plan::MoveCost moves(time);
  plan::MoveStep alloc;
  alloc.action = plan::MoveStep::Action::alloc_row_buffers;
  alloc.bytes = 1000;
  plan::MoveList before;
  before.steps.push_back(alloc);
  auto serving = moves.price_move_list(before, facts, {}, nullptr, false, false);
  check(serving.ok && near(serving.ms, 6), "executable layout pays serving allocation");
  plan::MoveStep drop;
  drop.action = plan::MoveStep::Action::drop_dense_layer;
  drop.ideal_pcie = true;
  before.steps.insert(before.steps.begin(), drop);
  auto hypothetical = moves.price_move_list(before, facts, {}, nullptr, false, true);
  check(hypothetical.ok && near(hypothetical.ms, 90), "layout that moves weights uses the independent allocation");
  auto between = time.row_buffer_alloc_ms(2000, false, true);
  check(between.ok && near(between.ms, 200), "a wider pre-open point supplies the cap when the ray is contradicted");
}

// ---------------------------------------------------------------------------
// MoveCostBreakdown: where each move list's ms came from. Report only: the parts of a list sum to the
// PricedTime, and a nullptr breakdown prices exactly the same.
// ---------------------------------------------------------------------------

bool contains(const std::string& text, const char* needle) { return text.find(needle) != std::string::npos; }

const plan::MoveCostPart* find_part(const plan::MoveCostBreakdown& b, const char* kind, const char* action,
                                    const char* series = nullptr, int has_host_copy = -1) {
  for (const auto& part : b.parts) {
    if (part.kind == kind && part.action == action && (!series || part.series == series) &&
        (has_host_copy < 0 || part.has_host_copy == (has_host_copy != 0))) {
      return &part;
    }
  }
  return nullptr;
}

void check_breakdown_sums(const plan::PricedTime& priced, const plan::MoveCostBreakdown& b, const std::string& label) {
  check(priced.ok, label + ": list priced");
  check(near(b.sum_ms(), priced.ms), label + ": parts sum to the list's ms (" + std::to_string(b.sum_ms()) + " vs " +
                                         std::to_string(priced.ms) + ")");
}

plan::MoveStep step_of(plan::MoveStep::Action action, int layer, uint64_t bytes, bool has_host_copy,
                       bool ideal = false) {
  plan::MoveStep step;
  step.action = action;
  step.layer = layer;
  step.bytes = bytes;
  step.has_host_copy = has_host_copy;
  step.ideal_pcie = ideal;
  return step;
}

void install_pcie(plan::SpeedTable& speed, interfaces::WorkStage::Device device, plan::HostMemoryClass lane,
                  const std::vector<std::pair<double, double>>& bytes_ms) {
  plan::MeasurementSeries series;
  series.varies = plan::MeasurementSeries::Varies::bytes;
  series.device = device;
  series.host_memory_class = lane;
  for (const auto& [bytes, ms] : bytes_ms) series.points.push_back({0, 0, 0, bytes, ms, ms, 3, bytes});
  check(plan::insert_measurement_series(speed, series, nullptr), "install a PCIe series");
}

// Serving loan: the sample behind a workspace allocation is the exact point, the rule (b) ray, or the rule (a)
// cap; across the serving -> pre-open seam the contradicted rule (b) ray is dropped and says so.
void breakdown_serving_row_buffer_samples() {
  plan::PlanFacts facts;
  for (bool release : {false, true}) {
    // Serving ladder: 1000 B -> 6 ms (3 ms for the free), 4000 B -> 12 ms (6 ms).
    const double k = release ? 0.5 : 1.0;
    check(plan::record_row_buffer_point(facts.speed_table, release, 1000, 6 * k, 6 * k, 3, nullptr, true),
          "serving ladder low point");
    check(plan::record_row_buffer_point(facts.speed_table, release, 4000, 12 * k, 12 * k, 3, nullptr, true),
          "serving ladder high point");
  }
  const plan::TimeSource time(facts.speed_table, plan::BatchKind::single);
  const plan::MoveCost moves(time);

  auto alloc_at = [&](uint64_t bytes) {
    plan::MoveList list;
    list.steps.push_back(step_of(plan::MoveStep::Action::alloc_row_buffers, -1, bytes, false));
    plan::MoveCostBreakdown parts;
    const auto priced = moves.price_move_list(list, facts, {}, nullptr, false, false, nullptr, &parts);
    check_breakdown_sums(priced, parts, "alloc " + std::to_string(bytes));
    check(parts.parts.size() == 1, "one workspace part");
    return std::make_pair(priced, parts);
  };

  {
    const auto [priced, parts] = alloc_at(1000);
    const auto* p = find_part(parts, "row_buffer_alloc", "alloc", "serving_row_buffer_alloc");
    check(p && p->bytes == 1000 && near(p->ms, 6.0) && p->count == 1, "exact serving point: bytes, ms, series");
    check(p && contains(p->sample, "exact point bytes=1000 max_ms=6") && contains(p->sample, "min_ms=6") &&
              contains(p->sample, "n=3"),
          "exact point sample names max_ms with min_ms and n: " + (p ? p->sample : std::string("missing")));
  }
  {
    const auto [priced, parts] = alloc_at(1500);
    const auto* p = find_part(parts, "row_buffer_alloc", "alloc", "serving_row_buffer_alloc");
    check(p && near(p->ms, 9.0) && contains(p->sample, "rule(b)") && contains(p->sample, "ray from lo") &&
              !contains(p->sample, "dropped"),
          "interior point under the rule (b) ray says rule(b) from lo: " + (p ? p->sample : std::string("missing")));
  }
  {
    const auto [priced, parts] = alloc_at(3900);
    const auto* p = find_part(parts, "row_buffer_alloc", "alloc", "serving_row_buffer_alloc");
    check(p && near(p->ms, 12.0) && contains(p->sample, "rule(a)") && contains(p->sample, "cap from hi") &&
              !contains(p->sample, "dropped"),
          "near the high point the rule (a) cap is tighter: " + (p ? p->sample : std::string("missing")));
  }
  {
    // A free of the same loan uses the serving free series.
    plan::MoveList list;
    list.steps.push_back(step_of(plan::MoveStep::Action::free_row_buffers, -1, 1000, false));
    plan::MoveCostBreakdown parts;
    const auto priced = moves.price_move_list(list, facts, {}, nullptr, false, false, nullptr, &parts);
    check_breakdown_sums(priced, parts, "serving free");
    const auto* p = find_part(parts, "row_buffer_free", "free", "serving_row_buffer_free");
    check(p && near(p->ms, 3.0) && contains(p->sample, "exact point"), "serving free reads the serving free series");
  }

  // The seam: one serving point (1000 B -> 6 ms) plus wider pre-open points (4000 B -> 200 ms). The ray from the
  // serving point is contradicted by the pre-open regime, so rule (b) is dropped and the cap prices it.
  plan::PlanFacts seam;
  check(plan::record_row_buffer_point(seam.speed_table, false, 1000, 90, 90, 3, nullptr), "pre-open low point");
  check(plan::record_row_buffer_point(seam.speed_table, false, 4000, 200, 200, 3, nullptr), "pre-open high point");
  check(plan::record_row_buffer_point(seam.speed_table, false, 1000, 6, 6, 3, nullptr, true), "serving point");
  const plan::TimeSource seam_time(seam.speed_table, plan::BatchKind::single);
  const plan::MoveCost seam_moves(seam_time);
  plan::MoveList list;
  list.steps.push_back(step_of(plan::MoveStep::Action::alloc_row_buffers, -1, 2000, false));
  plan::MoveCostBreakdown parts;
  const auto priced = seam_moves.price_move_list(list, seam, {}, nullptr, false, false, nullptr, &parts);
  check_breakdown_sums(priced, parts, "seam");
  const auto* p = find_part(parts, "row_buffer_alloc", "alloc", "serving_row_buffer_alloc");
  check(p && near(p->ms, 200.0) && contains(p->sample, "rule(a)") && contains(p->sample, "[rule(b) dropped]"),
        "across the serving -> pre-open seam rule(a) prices it and rule(b) is reported dropped: " +
            (p ? p->sample : std::string("missing")));
  check(p && p->sample.find("bytes=1000") != std::string::npos && p->sample.find("bytes=4000") != std::string::npos,
        "the sample names the bracketing points");
}

// A layout that moves weights (ideal PCIe) uses the layout-independent pre-open workspace series.
void breakdown_preopen_row_buffers_when_ideal_pcie() {
  plan::PlanFacts facts;
  facts.memory.layers.resize(1);
  for (bool release : {false, true}) {
    check(plan::record_row_buffer_point(facts.speed_table, release, 1000, 90, 90, 3, nullptr), "pre-open low");
    check(plan::record_row_buffer_point(facts.speed_table, release, 4000, 200, 200, 3, nullptr), "pre-open high");
    // A serving series exists too; the moved weights must not read it.
    check(plan::record_row_buffer_point(facts.speed_table, release, 1000, 6, 6, 3, nullptr, true), "serving");
  }
  const plan::TimeSource time(facts.speed_table, plan::BatchKind::single);
  const plan::MoveCost moves(time);

  plan::MoveList before;
  before.steps.push_back(step_of(plan::MoveStep::Action::drop_dense_layer, 0, 1000, true, true));
  before.steps.push_back(step_of(plan::MoveStep::Action::alloc_row_buffers, -1, 1000, false));
  plan::MoveCostBreakdown out_parts;
  const auto out = moves.price_move_list(before, facts, {}, nullptr, false, true, nullptr, &out_parts);
  check_breakdown_sums(out, out_parts, "ideal outward");
  const auto* alloc = find_part(out_parts, "row_buffer_alloc", "alloc", "preopen_row_buffer_alloc");
  check(alloc && near(alloc->ms, 90.0) && contains(alloc->sample, "exact point bytes=1000 max_ms=90"),
        "ideal outward allocation reads the pre-open series");
  check(!find_part(out_parts, "row_buffer_alloc", "alloc", "serving_row_buffer_alloc"), "no serving allocation part");

  plan::MoveList after;
  after.steps.push_back(step_of(plan::MoveStep::Action::free_row_buffers, -1, 4000, false));
  after.steps.push_back(step_of(plan::MoveStep::Action::bring_in_dense_layer, 0, 1000, true, true));
  plan::MoveCostBreakdown back_parts;
  // The bring-in needs a PCIe series; the free is read first.
  install_pcie(facts.speed_table, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned,
               {{1000, 1.0}, {4000, 2.0}});
  const plan::TimeSource time2(facts.speed_table, plan::BatchKind::single);
  const plan::MoveCost moves2(time2);
  const auto back = moves2.price_move_list(after, facts, {}, nullptr, false, true, nullptr, &back_parts);
  check_breakdown_sums(back, back_parts, "ideal return");
  const auto* free_part = find_part(back_parts, "row_buffer_free", "free", "preopen_row_buffer_free");
  check(free_part && near(free_part->ms, 200.0) && contains(free_part->sample, "exact point bytes=4000"),
        "ideal return free reads the pre-open free series");
}

// Dropped items: a host copy makes the drop free ("host_copy_free"); without one the drop is a D2H copy. Brought-back
// items carry bytes, ms, GB/s, series and sample, per kind (embed, head, dense layer).
void breakdown_dense_head_embed_moves() {
  plan::PlanFacts facts;
  facts.memory.layers.resize(5);
  facts.memory.layers[0].kind = interfaces::LayerKind::embed;
  for (int l = 1; l <= 3; ++l) facts.memory.layers[size_t(l)].kind = interfaces::LayerKind::transformer;
  facts.memory.layers[4].kind = interfaces::LayerKind::head;
  facts.memory.layers[4].dense_host_class = plan::HostMemoryClass::pageable;
  install_pcie(facts.speed_table, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned,
               {{1000, 1.0}, {4000, 2.0}});
  install_pcie(facts.speed_table, interfaces::WorkStage::Device::pcie_d2h, plan::HostMemoryClass::pinned,
               {{1000, 3.0}, {4000, 5.0}});
  install_pcie(facts.speed_table, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pageable,
               {{1000, 4.0}, {4000, 8.0}});
  install_pcie(facts.speed_table, interfaces::WorkStage::Device::pcie_d2h, plan::HostMemoryClass::pageable,
               {{1000, 6.0}, {4000, 9.0}});
  const plan::TimeSource time(facts.speed_table, plan::BatchKind::single);
  const plan::MoveCost moves(time);
  using Action = plan::MoveStep::Action;

  plan::MoveList before;
  before.steps.push_back(step_of(Action::drop_dense_layer, 1, 1000, true, true));   // host copy: free
  before.steps.push_back(step_of(Action::drop_dense_layer, 2, 1000, true, true));   // host copy: free
  before.steps.push_back(step_of(Action::drop_dense_layer, 3, 1500, false, true));  // D2H, rule (b)
  before.steps.push_back(step_of(Action::drop_dense_layer, 4, 4000, false, true));  // head D2H, exact, pageable
  before.steps.push_back(step_of(Action::drop_dense_layer, 0, 1000, true, true));   // embed, host copy
  plan::MoveCostBreakdown out_parts;
  bool ideal = false;
  const auto out = moves.price_move_list(before, facts, {}, nullptr, false, true, &ideal, &out_parts);
  check(ideal, "dropping dense layers at runtime is the ideal PCIe lane");
  check_breakdown_sums(out, out_parts, "dense drops");
  check(near(out.ms, 4.5 + 9.0), "only the two copies without a host copy cost anything (rule(b) 4.5 + exact 9)");

  const auto* host = find_part(out_parts, "dense_layer", "drop", "none (host copy)", 1);
  check(host && host->count == 2 && host->bytes == 2000 && host->ms == 0.0 && host->sample == "host_copy_free",
        "host-copy dense drops are priced exactly 0.0 with sample host_copy_free");
  const auto* d2h = find_part(out_parts, "dense_layer", "drop", "pcie_d2h/pinned", 0);
  check(d2h && d2h->count == 1 && d2h->bytes == 1500 && near(d2h->ms, 4.5),
        "a drop without a host copy is a pinned D2H copy priced by the rule (b) ray (3.0 ms * 1.5)");
  check(d2h && contains(d2h->sample, "rule(b)") && !contains(d2h->sample, "dropped") &&
            near(d2h->gb_per_s, 1500.0 / (4.5 * 1e6)),
        "the D2H copy names its rule and has a rate: " + (d2h ? d2h->sample : std::string("missing")));
  const auto* head = find_part(out_parts, "head", "drop", "pcie_d2h/pageable", 0);
  check(head && head->bytes == 4000 && near(head->ms, 9.0) && contains(head->sample, "exact point bytes=4000 max_ms=9"),
        "the head drops over the pageable D2H series with its exact point");
  check(head && near(head->gb_per_s, 4000.0 / (9.0 * 1e6)), "gb_per_s = bytes / (ms * 1e6)");
  const auto* embed = find_part(out_parts, "embed", "drop", "none (host copy)", 1);
  check(embed && embed->count == 1 && embed->ms == 0.0, "the embed is its own kind");

  plan::MoveList after;
  after.steps.push_back(step_of(Action::bring_in_dense_layer, 1, 1000, true, true));  // exact
  after.steps.push_back(step_of(Action::bring_in_dense_layer, 2, 1500, true, true));  // rule (b)
  after.steps.push_back(step_of(Action::bring_in_dense_layer, 4, 4000, true, true));  // head, pageable, exact
  after.steps.push_back(step_of(Action::bring_in_dense_layer, 0, 1000, true, true));  // embed, exact
  plan::MoveCostBreakdown back_parts;
  const auto back = moves.price_move_list(after, facts, {}, nullptr, false, true, nullptr, &back_parts);
  check_breakdown_sums(back, back_parts, "dense returns");
  const auto* dense = find_part(back_parts, "dense_layer", "bring_in", "pcie_h2d/pinned");
  check(dense && dense->count == 2 && dense->bytes == 2500 && near(dense->ms, 1.0 + 1.5) &&
            near(dense->gb_per_s, 2500.0 / (dense->ms * 1e6)),
        "two dense layers share one pinned H2D line with summed bytes, ms and rate");
  check(dense && contains(dense->sample, "exact point bytes=1000") && contains(dense->sample, "rule(b)"),
        "the line lists the exact point and the rule (b) sample: " + (dense ? dense->sample : std::string("missing")));
  const auto* head_back = find_part(back_parts, "head", "bring_in", "pcie_h2d/pageable");
  check(head_back && head_back->bytes == 4000 && near(head_back->ms, 8.0) &&
            near(head_back->gb_per_s, 4000.0 / (8.0 * 1e6)) && contains(head_back->sample, "exact point"),
        "the head returns over the pageable H2D series");
  check(find_part(back_parts, "embed", "bring_in", "pcie_h2d/pinned"), "the embed returns as its own kind");

  // Many different samples in one line are summarized by kind with the range they span.
  plan::MoveList many;
  for (int i = 0; i < 5; ++i) {
    many.steps.push_back(step_of(Action::bring_in_dense_layer, 1 + (i % 3), uint64_t(1000 + 200 * i), true, true));
  }
  plan::MoveCostBreakdown many_parts;
  const auto many_priced = moves.price_move_list(many, facts, {}, nullptr, false, true, nullptr, &many_parts);
  check_breakdown_sums(many_priced, many_parts, "five different dense returns");
  const auto* many_line = find_part(many_parts, "dense_layer", "bring_in", "pcie_h2d/pinned");
  check(many_line && many_line->count == 5 &&
            many_line->sample == "1 exact, 4 rule(b) over bytes [1000 (1 ms), 1800 (1.8 ms)]",
        "five different samples are summarized by kind and range: " +
            (many_line ? many_line->sample : std::string("missing")));

  // A nullptr breakdown prices the same list to the same bits.
  const auto plain = moves.price_move_list(before, facts, {}, nullptr, false, true);
  check(plain == out, "a breakdown never changes the price");
}

// Experts: the batched residency calls and host-copy drops; graph capture when the destination graph is uncached.
void breakdown_experts_and_graph_capture() {
  plan::PlanFacts facts;
  facts.speed_table = speed_with_residency();
  facts.abilities.graph_widths = {64};
  const plan::TimeSource time(facts.speed_table, plan::BatchKind::single);
  const plan::MoveCost moves(time);
  using Action = plan::MoveStep::Action;
  plan::MoveStep drop = step_of(Action::drop_experts, 0, 1 << 20, false);
  drop.from_experts = 4;
  drop.to_experts = 8;
  plan::MoveStep host_drop = step_of(Action::drop_experts, 1, 1 << 20, true);
  host_drop.from_experts = 4;
  host_drop.to_experts = 6;
  plan::MoveList before;
  before.steps = {drop, host_drop};
  const plan::OffloadPlan destination = plan(8);
  plan::MoveCostBreakdown parts;
  const auto priced = moves.price_move_list(before, facts, {}, &destination, true, false, nullptr, &parts);
  check_breakdown_sums(priced, parts, "experts and capture");
  const auto* shrink = find_part(parts, "experts", "drop", "residency_shrink", 0);
  check(shrink && shrink->count == 1 && shrink->experts == 4 && shrink->bytes == (1u << 20) && near(shrink->ms, 0.5) &&
            contains(shrink->sample, "exact point bytes=1048576"),
        "batched expert evict is one residency_shrink line with its exact point");
  const auto* hosted = find_part(parts, "experts", "drop", "none (host copy)", 1);
  check(hosted && hosted->experts == 2 && hosted->ms == 0.0 && hosted->sample == "host_copy_free",
        "an expert drop with a host copy is priced 0 (host_copy_free)");
  const auto* capture = find_part(parts, "graph_capture", "capture", "graph_capture_fixed_cost");
  check(capture && near(capture->ms, 0.5) && contains(capture->sample, "measured fixed cost"),
        "an uncached destination graph charges graph_capture once");

  plan::MoveStep grow = step_of(Action::bring_in_experts, 0, 1 << 20, true);
  grow.from_experts = 4;
  grow.to_experts = 8;
  plan::MoveList after;
  after.steps = {grow};
  plan::MoveCostBreakdown back_parts;
  const auto back = moves.price_move_list(after, facts, {}, nullptr, false, false, nullptr, &back_parts);
  check_breakdown_sums(back, back_parts, "expert return");
  const auto* grown = find_part(back_parts, "experts", "bring_in", "residency_grow");
  check(grown && near(grown->ms, 0.7) && near(grown->gb_per_s, double(1 << 20) / (0.7 * 1e6)),
        "expert return is a residency_grow line with its rate");

  // A refusal leaves no half-built breakdown.
  plan::MoveList bad;
  bad.steps = {step_of(Action::drop_dense_layer, 0, 1000, false, true)};
  plan::MoveCostBreakdown refused;
  refused.parts.push_back({});
  const auto refusal = moves.price_move_list(bad, facts, {}, nullptr, false, false, nullptr, &refused);
  check(!refusal.ok && refused.parts.empty(), "a refused list clears the breakdown");
}

void unbacked_expert_eviction_bills_device_to_host_once() {
  constexpr uint64_t mib = 1 << 20;
  plan::PlanFacts facts;
  facts.speed_table = speed_with_residency();
  install_pcie(facts.speed_table, interfaces::WorkStage::Device::pcie_d2h, plan::HostMemoryClass::pinned,
               {{mib / 2, 1.0}, {mib, 2.0}});
  facts.memory.layers.resize(1);
  auto& layer = facts.memory.layers.front();
  layer.expert_device_pages_by_count = {{0, 0}, {8, mib}, {16, 2 * mib}};
  layer.unbacked_expert_bytes_by_count = {{0, 0}, {8, mib / 2}, {16, mib}};
  facts.expert_donor_ms_per_byte = 0.25 / double(mib / 2);
  const plan::TimeSource time(facts.speed_table, plan::BatchKind::single);
  const plan::MoveCost moves(time);
  const plan::MoveStep drop{plan::MoveStep::Action::drop_experts, 0, 16, 8, mib, false};
  const auto placement = plan(8);
  plan::MoveCostBreakdown parts;
  const auto first = moves.price_move_list({{drop}}, facts, {}, &placement, false, false, nullptr, &parts);
  const auto* d2h = find_part(parts, "experts", "drop", "pcie_d2h/pinned");
  check(first.ok && near(first.ms, 1.75) && d2h && d2h->bytes == mib / 2,
        "a partially unbacked suffix pays its exact copy, donor remap, and device remap");
  layer.unbacked_expert_bytes_by_count.back().second = mib / 2;
  const auto repeat = moves.price_move_list({{drop}}, facts, {}, &placement, false, false, nullptr, &parts);
  check(repeat.ok && near(repeat.ms, 0.5) && !find_part(parts, "experts", "drop", "pcie_d2h/pinned"),
        "the same mirrored suffix only pays device remap");
}

}  // namespace

int main() {
  stay_moves_and_single_capture();
  shrink_and_grow();
  return_graph_matches_exact_destination_shape();
  own_row_buffers_measured_alloc_and_free();
  dense_returns_are_priced_per_item();
  serving_loan_uses_serving_measurements();
  breakdown_serving_row_buffer_samples();
  breakdown_preopen_row_buffers_when_ideal_pcie();
  breakdown_dense_head_embed_moves();
  breakdown_experts_and_graph_capture();
  unbacked_expert_eviction_bills_device_to_host_once();
  return flyx::test::finish("move_cost_test");
}
