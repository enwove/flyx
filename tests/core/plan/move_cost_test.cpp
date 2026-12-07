// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::MoveCost (core/plan/move_cost.h): residency_change_ms(shrink,
// evict) + residency_change_ms(grow, reload), plus graph_capture_ms once when
// the destination plan lacks a cached graph or the move invalidates graphs.
// Same-residency return (B -> R0 when B == R0) costs 0 (never double-charges).
// Non-same-residency return checks destination R0's cache state.
#include <cmath>
#include <string>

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

void relayout_session_prices_measured_state_and_fixed_cost() {
  // R3 choice 2b: rebuild the sequence to lift the rows cap. State
  // round-trip from the host_ram_stage bytes series (filed at 2x state
  // bytes), fixed cost from the session_relayout kernel series.
  plan::SpeedTable speed;
  std::string diag;
  plan::MeasurementSeries state;
  state.varies = plan::MeasurementSeries::Varies::bytes;
  state.batch = plan::BatchKind::single;
  state.device = interfaces::WorkStage::Device::host_ram_stage;
  state.host_memory_class = plan::HostMemoryClass::pinned;
  plan::MeasurementSeries::Point sp;
  sp.bytes = 2.0 * double(1 << 20);
  sp.work = sp.bytes;
  sp.min_ms = 3.0;
  sp.max_ms = 3.0;
  sp.sample_count = 4;
  state.points.push_back(sp);
  check(plan::insert_measurement_series(speed, state, &diag), "relayout state series inserts: " + diag);
  plan::MeasurementSeries fixed;
  fixed.varies = plan::MeasurementSeries::Varies::rows;
  fixed.batch = plan::BatchKind::single;
  fixed.phase = plan::WorkPhase::decode;
  fixed.device = interfaces::WorkStage::Device::host_ram_stage;
  fixed.kernel = "session_relayout";
  fixed.precision = FLYX_DT_BF16;
  fixed.cpu_threads = 1;
  fixed.fixed_context_pos = 0;
  plan::MeasurementSeries::Point fp;
  fp.rows = 1;
  fp.context_pos = 0;
  fp.work = 1.0;
  fp.min_ms = 7.0;
  fp.max_ms = 7.0;
  fp.sample_count = 4;
  fixed.points.push_back(fp);
  check(plan::insert_measurement_series(speed, fixed, &diag), "relayout fixed series inserts: " + diag);
  speed.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "graph_capture", false};

  plan::TimeSource time(speed, plan::BatchKind::single);
  plan::MoveCost moves(time);
  plan::PlanFacts facts;
  facts.abilities.graph_widths = {4096};  // wide destination needs a captured graph
  plan::MoveList list;
  plan::MoveStep relayout;
  relayout.action = plan::MoveStep::Action::relayout_session;
  relayout.layer = -1;
  relayout.bytes = 1 << 20;  // 1 MiB of filled state
  relayout.rows_cap_to = 4096;
  list.steps.push_back(relayout);
  plan::OffloadPlan wide = plan::make_uniform_plan(1, true, 2, 4096);
  const auto priced = moves.price_move_list(list, facts, {}, &wide, true, false, nullptr);
  check(priced.ok && priced.proven && near(priced.ms, 3.0 + 7.0 + 0.5),
        "relayout prices state round-trip + fixed cost + uncached graph capture");
}

void relayout_session_refuses_unmeasured_scope() {
  plan::SpeedTable empty;
  plan::TimeSource empty_time(empty, plan::BatchKind::single);
  plan::MoveCost empty_moves(empty_time);
  plan::PlanFacts facts;
  plan::MoveList list;
  plan::MoveStep relayout;
  relayout.action = plan::MoveStep::Action::relayout_session;
  relayout.layer = -1;
  relayout.bytes = 1 << 20;
  relayout.rows_cap_to = 4096;
  list.steps.push_back(relayout);
  plan::OffloadPlan wide = plan::make_uniform_plan(1, true, 2, 4096);
  const auto missing = empty_moves.price_move_list(list, facts, {}, &wide, true, false, nullptr);
  check(!missing.ok && missing.missing.find("relayout_session") != std::string::npos,
        "unmeasured relayout scope refuses naming it");

  // Fresh prefill (no filled state): skips the transfer, still needs fixed + capture.
  plan::SpeedTable no_state;
  std::string diag;
  plan::MeasurementSeries fixed;
  fixed.varies = plan::MeasurementSeries::Varies::rows;
  fixed.batch = plan::BatchKind::single;
  fixed.device = interfaces::WorkStage::Device::host_ram_stage;
  fixed.kernel = "session_relayout";
  fixed.precision = FLYX_DT_BF16;
  fixed.cpu_threads = 1;
  fixed.fixed_context_pos = 0;
  plan::MeasurementSeries::Point fp;
  fp.rows = 1;
  fp.context_pos = 0;
  fp.work = 1.0;
  fp.min_ms = 7.0;
  fp.max_ms = 7.0;
  fp.sample_count = 4;
  fixed.points.push_back(fp);
  check(plan::insert_measurement_series(no_state, fixed, &diag), "fixed-only series inserts: " + diag);
  no_state.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "graph_capture", false};
  plan::TimeSource no_state_time(no_state, plan::BatchKind::single);
  plan::MoveCost no_state_moves(no_state_time);
  plan::PlanFacts wfacts;
  wfacts.abilities.graph_widths = {4096};
  plan::MoveList fresh_list;
  plan::MoveStep fresh;
  fresh.action = plan::MoveStep::Action::relayout_session;
  fresh.layer = -1;
  fresh.bytes = 0;
  fresh.rows_cap_to = 4096;
  fresh_list.steps.push_back(fresh);
  const auto fresh_priced = no_state_moves.price_move_list(fresh_list, wfacts, {}, &wide, true, false, nullptr);
  check(fresh_priced.ok && fresh_priced.proven && near(fresh_priced.ms, 7.0 + 0.5),
        "fresh rebuild prices fixed cost + capture, no state transfer");
}

}  // namespace

int main() {
  stay_moves_and_single_capture();
  shrink_and_grow();
  return_graph_matches_exact_destination_shape();
  own_row_buffers_measured_alloc_and_free();
  dense_returns_are_priced_per_item();
  serving_loan_uses_serving_measurements();
  relayout_session_prices_measured_state_and_fixed_cost();
  relayout_session_refuses_unmeasured_scope();
  return flyx::test::finish("move_cost_test");
}
