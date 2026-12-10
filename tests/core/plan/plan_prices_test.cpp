// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Section 5 R5 & Section 12 acceptance tests for PlanPrices, SplitInput, and
// pick_offload_plan. Includes an independent exhaustive reference comparator
// checking both the winning choice and every candidate's exact price across
// all mandatory Section 12 cases.
#include "core/plan/plan_prices.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <new>
#include <string>
#include <vector>

#include "core/plan/price.h"
#include "core/plan/split_passes.h"

namespace {

thread_local bool g_track_heap_allocs = false;
thread_local size_t g_heap_alloc_count = 0;

}  // namespace

void* operator new(std::size_t sz) {
  if (g_track_heap_allocs) ++g_heap_alloc_count;
  void* p = std::malloc(sz ? sz : 1);
  if (!p) throw std::bad_alloc();
  return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void* operator new[](std::size_t sz) { return ::operator new(sz); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

namespace {

using namespace flyx;
using namespace flyx::plan;

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const std::string& msg) {
  ++g_checks;
  if (!cond) {
    ++g_fails;
    std::cerr << "FAIL: " << msg << "\n";
  }
}

bool near(double a, double b, double tol = 1e-6) {
  return std::fabs(a - b) <= tol * std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
}

OffloadPlan make_plan(int experts, int width,
                      interfaces::ColdExpertPath cold = interfaces::ColdExpertPath::gpu_reads_ram,
                      interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass) {
  return make_uniform_plan(1, true, experts, width, cold, order);
}

OffloadPlan make_plan_for(const BakedState& baked, int experts, int width,
                          interfaces::ColdExpertPath cold = interfaces::ColdExpertPath::gpu_reads_ram,
                          interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass) {
  OffloadPlan p;
  p.rows_per_pass = width;
  p.order = order;
  for (const auto& r : baked.residency) {
    p.layers.push_back(LayerPlan{r.dense_on_device, experts >= 0 ? experts : r.resident_experts, cold});
  }
  if (p.layers.empty()) p.layers.push_back(LayerPlan{true, std::max(0, experts), cold});
  return p;
}

MeasurementSeries::Point make_pt(double work, double min_ms, double max_ms, int samples = 2,
                                 int rows = 1, int ctx_pos = 0, int ctx_len = 0, double bytes = 0.0) {
  MeasurementSeries::Point p;
  p.rows = rows;
  p.context_pos = ctx_pos;
  p.context_length = ctx_len;
  p.bytes = bytes;
  p.work = work;
  p.min_ms = min_ms;
  p.max_ms = max_ms;
  p.sample_count = samples;
  return p;
}

SpeedTableValue make_stv(double val) {
  SpeedTableValue v;
  v.value = val;
  v.counted_by = TimeCountedBy::measurement;
  v.sample_count = 2;
  v.spread_ms = 0.0;
  return v;
}

// Helper: populate a SpeedTable with healthy 2-sample series + fixed costs + transfers + residency.
void add_fixed_costs(SpeedTable& st) {
  st.copy_start_ms = make_stv(0.01);
  st.sync_ms = make_stv(0.01);
  st.graph_capture_ms = make_stv(5.0);
  record_residency_point(st, ResidencySeries::Direction::shrink, 1e6, 0.5, 0.5, 2, nullptr);
  record_residency_point(st, ResidencySeries::Direction::shrink, 1e9, 50.0, 50.0, 2, nullptr);
  record_residency_point(st, ResidencySeries::Direction::grow, 1e6, 1.0, 1.0, 2, nullptr);
  record_residency_point(st, ResidencySeries::Direction::grow, 1e9, 100.0, 100.0, 2, nullptr);
  MeasurementSeries h2d;
  h2d.varies = MeasurementSeries::Varies::bytes;
  h2d.batch = BatchKind::single;
  h2d.device = interfaces::WorkStage::Device::pcie_h2d;
  h2d.host_memory_class = HostMemoryClass::pinned;
  h2d.points = {
      make_pt(1e4, 0.01, 0.01, 2, 0, 0, 0, 1e4),
      make_pt(1e9, 100.0, 100.0, 2, 0, 0, 0, 1e9),
  };
  insert_measurement_series(st, h2d, nullptr);
  MeasurementSeries d2h = h2d;
  d2h.device = interfaces::WorkStage::Device::pcie_d2h;
  insert_measurement_series(st, d2h, nullptr);
}

void add_linear_gpu_series(SpeedTable& st, const std::string& kernel, const interfaces::LayerDims& dims,
                           BatchKind batch, double ms_per_work, double w_lo = 1.0, double w_hi = 1e9,
                           double base_ms = 0.0) {
  MeasurementSeries ms;
  ms.varies = MeasurementSeries::Varies::rows;
  ms.batch = batch;
  ms.device = interfaces::WorkStage::Device::gpu;
  ms.precision = FLYX_DT_BF16;
  ms.kernel = kernel;
  ms.dims = dims;
  ms.context_independent = true;
  ms.points = {
      make_pt(w_lo, base_ms + ms_per_work * w_lo, base_ms + ms_per_work * w_lo, 2, 1),
      make_pt(w_hi, base_ms + ms_per_work * w_hi, base_ms + ms_per_work * w_hi, 2, 1024),
  };
  insert_measurement_series(st, ms, nullptr);
}

// Independent exhaustive reference comparator (Section 12):
// Splits each candidate with next_prefill_pass directly (NO compressed fast-forward,
// NO PlanPrices shortcuts, NO pruning), prices every candidate with price_detailed /
// passes_time + MoveCost, and returns the exact cheapest price and canonical winner.
std::array<SessionKv, 1> kv_at(int64_t filled) {
  return {SessionKv{0, filled}};
}

struct ExhaustiveResult {
  int winner_idx = -1;
  double winner_ms = 0.0;
  bool any_feasible_unpriced = false;
  std::vector<double> cand_ms;
  std::vector<bool> cand_ok;
};

ExhaustiveResult exhaustive_reference_pick(
    const BakedState& baked, const std::vector<OffloadPlan>& plans, const WorkKey& key,
    const SplitInput& split_in, const PassPricer& pricer, const MoveCost& moves, SessionKvState session_kv) {
  ExhaustiveResult out;
  out.cand_ms.assign(plans.size(), 0.0);
  out.cand_ok.assign(plans.size(), false);
  double best_ms = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < plans.size(); ++i) {
    const OffloadPlan& pl = plans[i];
    const PricedTime m_out = moves.ms(baked, pl, nullptr);
    const PricedTime m_back = moves.ms(pl, baked, nullptr);
    if (!m_out.ok || !m_out.proven || !m_back.ok || !m_back.proven) {
      out.any_feasible_unpriced = true;
      continue;
    }
    std::vector<PassShape> passes;
    if (key.kind == BatchKind::fused_decode) {
      const int eff_w = effective_width(pl.rows_per_pass, split_in.rules);
      if (eff_w < key.rows || key.rows > FLYX_MAX_ROWS || key.requests.empty()) continue;
      PassShape p;
      p.context_pos = 0;
      p.rows = key.rows;
      p.phase = WorkPhase::decode;
      p.requests = key.requests;
      p.session_kv = session_kv;
      passes.push_back(p);
    } else {
      int pos = int(session_kv.get(key.session).filled);
      const int end_span = pos + key.rows;
      int group_id = 0;
      size_t ci = 0;
      while (pos < end_span) {
        while (ci < split_in.cuts.size() && split_in.cuts[ci] <= pos) ++ci;
        const PassStep step = next_prefill_pass(pos, end_span, pl.rows_per_pass, split_in.rules,
                                                split_in.cuts, split_in.has_prefill_snapshot);
        if (step.end <= pos) {
          passes.clear();
          break;
        }
        PassShape p;
        p.context_pos = pos;
        p.rows = step.end - pos;
        p.phase = WorkPhase::prefill;
        p.group_id = group_id;
        passes.push_back(p);
        const bool stopped_at_cut = (ci < split_in.cuts.size() && step.end == split_in.cuts[ci] && step.crossed < 0);
        pos = step.end;
        if (stopped_at_cut) ++group_id;
      }
      if (passes.empty()) {
        out.any_feasible_unpriced = true;
        continue;
      }
    }
    const PricedTime pt = pricer.passes_time(pl, passes);
    if (!pt.ok || !pt.proven) {
      out.any_feasible_unpriced = true;
      continue;
    }
    const double tot = m_out.ms + pt.ms + m_back.ms;
    out.cand_ok[i] = true;
    out.cand_ms[i] = tot;
    if (tot < best_ms - 1e-12) {
      best_ms = tot;
      out.winner_idx = int(i);
      out.winner_ms = tot;
    }
  }
  return out;
}

void verify_matches_exhaustive(const PlanPrices& prices, const std::vector<OffloadPlan>& plans,
                               const WorkKey& key, const SplitInput& split_in, const PassPricer& pricer,
                               const MoveCost& moves, const std::string& label, SessionKvState session_kv = {}) {
  PickScratch sc;
  prices.init_scratch(sc);
  const PickedPlan got = pick_offload_plan(prices, key, split_in, sc, session_kv);
  const ExhaustiveResult ref = exhaustive_reference_pick(prices.baked, plans, key, split_in, pricer, moves, session_kv);
  if (ref.winner_idx < 0) {
    check(got.plan == nullptr, label + ": expected refusal when exhaustive has no winner");
    return;
  }
  check(got.plan != nullptr && got.no_plan == NoPlanReason::none, label + ": expected valid pick");
  if (!got.plan) return;
  check(*got.plan == plans[size_t(ref.winner_idx)],
        label + ": winner matches exhaustive (got w=" + std::to_string(got.plan->rows_per_pass) +
            " exp=" + std::to_string(plan_min_resident_experts(*got.plan)) +
            " vs ref w=" + std::to_string(plans[size_t(ref.winner_idx)].rows_per_pass) +
            " exp=" + std::to_string(plan_min_resident_experts(plans[size_t(ref.winner_idx)])) + ")");
  check(near(sc.picked_total_ms, ref.winner_ms, 1e-5),
        label + ": winner total_ms matches exhaustive (got=" + std::to_string(sc.picked_total_ms) +
            " ref=" + std::to_string(ref.winner_ms) + ")");
  const OptimalityStatus want_opt =
      ref.any_feasible_unpriced ? OptimalityStatus::cheapest_priceable : OptimalityStatus::certified_minimum;
  check(got.optimality == want_opt,
        label + ": optimality matches (" + std::string(optimality_status_name(got.optimality)) + " vs " +
            optimality_status_name(want_opt) + ")");
  // Check every unpruned candidate's price equals exhaustive!
  for (const auto& ev : sc.evaluated) {
    if (ev.pruned || ev.candidate_index < 0 || size_t(ev.candidate_index) >= plans.size()) continue;
    check(ev.ok == ref.cand_ok[size_t(ev.candidate_index)],
          label + ": candidate " + std::to_string(ev.candidate_index) + " ok parity");
    if (ev.ok) {
      check(near(ev.total_ms, ref.cand_ms[size_t(ev.candidate_index)], 1e-5),
            label + ": candidate " + std::to_string(ev.candidate_index) + " price parity (got=" +
                std::to_string(ev.total_ms) + " ref=" + std::to_string(ref.cand_ms[size_t(ev.candidate_index)]) + ")");
    }
  }
}

// Case 10: 2*ceil(r/2) vs 3*ceil(r/3) at every r in [1, 60] (period-6 winner swaps!).
void test_ceil_oscillation_2_vs_3() {
  BakedState baked;
  baked.residency = {{true, 0, 128}};
  baked.layer_static = {{0, 0, 1024.0}};
  baked.shared_row_buffers = 4;
  baked.cached_graph_plans = {make_plan(0, 2), make_plan(0, 3)};

  SpeedTable st;
  add_fixed_costs(st);
  interfaces::LayerDims dims;
  dims.hidden = 64;
  // Pass of width 2 costs 2.0 ms; pass of width 3 costs 3.0 ms; short pass (1 or 2) costs same as width!
  // Wait: to get exact 2*ceil(r/2) vs 3*ceil(r/3), make a pass of plan w=2 cost 2.0 ms regardless of tail rows,
  // and a pass of plan w=3 cost 3.0 ms regardless of tail rows (distinct kernels by rows_per_pass)!
  add_linear_gpu_series(st, "k_w2", dims, BatchKind::single, 0.0, 1.0, 1000.0, 2.0);
  add_linear_gpu_series(st, "k_w3", dims, BatchKind::single, 0.0, 1.0, 1000.0, 3.0);

  LayerWorkFn lw_fn = [dims](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork lw;
    lw.layer_index = layer;
    interfaces::WorkStage s;
    s.stage_id = "op";
    s.device = interfaces::WorkStage::Device::gpu;
    s.precision = FLYX_DT_BF16;
    s.kernel = (in.shape.rows_per_pass == 2) ? "k_w2" : "k_w3";
    s.flops = 10.0;
    s.dims = dims;
    lw.stages.push_back(s);
    lw.valid = true;
    return lw;
  };

  PassPricer pricer(baked, st, BatchKind::single, lw_fn);
  MoveCost moves(pricer.time_source());
  PlanDomain dom;
  dom.kind = BatchKind::single;
  dom.rows_max = 60;
  dom.ctx_max = 128;
  const std::vector<OffloadPlan> plans = {make_plan(0, 2), make_plan(0, 3)};
  std::string missing;
  auto prices = PlanPrices::build(dom, plans, pricer, moves, choose, &missing, "ceil-2v3");
  check(prices.has_value(), "2*ceil(r/2) vs 3*ceil(r/3) builds (" + missing + ")");
  if (!prices) return;

  SplitInput si;
  si.rules = baked.split_rules;
  for (int r = 1; r <= 60; ++r) {
    const int c2 = 2 * ((r + 1) / 2);
    const int c3 = 3 * ((r + 2) / 3);
    const int expected_w = (c2 <= c3) ? 2 : 3;  // tie goes to canonical order (plan 0 -> w=2)
    PickScratch sc;
    prices->init_scratch(sc);
    const PickedPlan p = pick_offload_plan(*prices, make_single_key(r), si, sc);
    check(p.plan != nullptr && p.plan->rows_per_pass == expected_w,
          "2*ceil(r/2) vs 3*ceil(r/3) at r=" + std::to_string(r) + " expects w=" + std::to_string(expected_w));
    verify_matches_exhaustive(*prices, plans, make_single_key(r), si, pricer, moves,
                              "ceil-2v3-r" + std::to_string(r));
  }
}

// A plan with its own row buffers allocates them when it runs: where the device room read now cannot hold them, the pick
// takes the plan on the shared buffers (the 4K request after a 32K one on the 5070 Ti: 322 MiB asked, 255 MiB left).
void test_own_row_room_refuses_what_the_room_no_longer_holds() {
  constexpr uint64_t workspace = 337641472;
  constexpr uint64_t available = uint64_t{511 - 256} << 20;
  BakedState baked;
  baked.residency = {{true, 0, 128}};
  baked.layer_static = {{0, 0, 1024.0}};
  baked.shared_row_buffers = 2;
  OffloadPlan narrow = make_plan(0, 2);
  OffloadPlan wide = make_plan(0, 3);
  wide.own_row_buffers = true;
  baked.cached_graph_plans = {narrow, wide};

  SpeedTable st;
  add_fixed_costs(st);
  record_row_buffer_point(st, false, double(workspace / 2), 0.05, 0.05, 2, nullptr);
  record_row_buffer_point(st, true, double(workspace / 2), 0.05, 0.05, 2, nullptr);
  record_row_buffer_point(st, false, double(workspace), 0.1, 0.1, 2, nullptr);
  record_row_buffer_point(st, true, double(workspace), 0.1, 0.1, 2, nullptr);
  interfaces::LayerDims dims;
  dims.hidden = 64;
  add_linear_gpu_series(st, "k_w2", dims, BatchKind::single, 0.0, 1.0, 1000.0, 2.0);
  add_linear_gpu_series(st, "k_w3", dims, BatchKind::single, 0.0, 1.0, 1000.0, 3.0);
  LayerWorkFn lw_fn = [dims](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork lw;
    lw.layer_index = layer;
    interfaces::WorkStage s;
    s.stage_id = "op";
    s.device = interfaces::WorkStage::Device::gpu;
    s.precision = FLYX_DT_BF16;
    s.kernel = (in.shape.rows_per_pass == 2) ? "k_w2" : "k_w3";
    s.flops = 10.0;
    s.dims = dims;
    lw.stages.push_back(s);
    lw.valid = true;
    return lw;
  };
  PassPricer pricer(baked, st, BatchKind::single, lw_fn);
  MoveCost moves(pricer.time_source());
  PlanDomain dom;
  dom.kind = BatchKind::single;
  dom.rows_max = 60;
  dom.ctx_max = 128;
  const std::vector<OffloadPlan> plans = {narrow, wide};
  std::vector<PlanTrafficOverlay> overlays(2);
  overlays[1].workspace_bytes = workspace;
  std::string missing;
  auto prices = PlanPrices::build(dom, plans, overlays, pricer, moves, choose, &missing, "own-row-room");
  check(prices.has_value(), "own row limit: builds (" + missing + ")");
  if (!prices) return;

  SplitInput si;
  si.rules = baked.split_rules;
  PickScratch open_room;
  prices->init_scratch(open_room);
  const PickedPlan wide_pick = pick_offload_plan(*prices, make_single_key(3), si, open_room);
  std::string wide_diagnostic;
  for (const auto& ev : open_room.evaluated)
    if (ev.plan && ev.plan->own_row_buffers)
      wide_diagnostic = ev.missing + " total=" + std::to_string(ev.total_ms);
  check(wide_pick.plan != nullptr && wide_pick.plan->rows_per_pass == 3 && wide_pick.plan->own_row_buffers,
        "own row limit: with the room it was quoted for, 3 rows run in one pass on their own buffers (" +
            wide_diagnostic + ")");

  PickScratch short_room;
  prices->init_scratch(short_room);
  short_room.own_row_room_bytes = available;
  const PickedPlan narrow_pick = pick_offload_plan(*prices, make_single_key(3), si, short_room);
  check(narrow_pick.plan != nullptr && narrow_pick.plan->rows_per_pass == 2 && !narrow_pick.plan->own_row_buffers,
        "own row limit: a room that holds 2 rows of buffers takes the shared-buffer plan");
  bool refused_named = false;
  for (const auto& ev : short_room.evaluated)
    if (ev.plan && ev.plan->own_row_buffers && !ev.ok &&
        ev.missing.find("337641472 bytes needed, 267386880 bytes available") != std::string::npos)
      refused_named = true;
  check(refused_named, "own row limit: the wide plan is refused naming the room, not priced");

  PickScratch exact_room;
  prices->init_scratch(exact_room);
  exact_room.own_row_room_bytes = workspace;
  const PickedPlan exact_pick = pick_offload_plan(*prices, make_single_key(3), si, exact_room);
  check(exact_pick.plan != nullptr && exact_pick.plan->own_row_buffers,
        "own row limit: a room that holds exactly 3 rows of buffers keeps the wide plan");
}

// Bench per-request forced width (SplitInput::only_rows_per_pass): on the 2-vs-3 table, forcing the width the
// unconstrained pick would not take picks the cheapest candidate AT that width (never pruned by the cheaper width),
// a width with no candidate is refused with rows_out_of_range (no fallback), and the same scratch gives the
// unconstrained pick again straight after (nothing leaks between lookups).
void test_forced_rows_per_pass_filters_before_pruning() {
  BakedState baked;
  baked.residency = {{true, 0, 128}};
  baked.layer_static = {{0, 0, 1024.0}};
  baked.shared_row_buffers = 4;
  baked.cached_graph_plans = {make_plan(0, 2), make_plan(0, 3)};

  SpeedTable st;
  add_fixed_costs(st);
  interfaces::LayerDims dims;
  dims.hidden = 64;
  add_linear_gpu_series(st, "k_w2", dims, BatchKind::single, 0.0, 1.0, 1000.0, 2.0);
  add_linear_gpu_series(st, "k_w3", dims, BatchKind::single, 0.0, 1.0, 1000.0, 3.0);
  LayerWorkFn lw_fn = [dims](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork lw;
    lw.layer_index = layer;
    interfaces::WorkStage s;
    s.stage_id = "op";
    s.device = interfaces::WorkStage::Device::gpu;
    s.precision = FLYX_DT_BF16;
    s.kernel = (in.shape.rows_per_pass == 2) ? "k_w2" : "k_w3";
    s.flops = 10.0;
    s.dims = dims;
    lw.stages.push_back(s);
    lw.valid = true;
    return lw;
  };
  PassPricer pricer(baked, st, BatchKind::single, lw_fn);
  MoveCost moves(pricer.time_source());
  PlanDomain dom;
  dom.kind = BatchKind::single;
  dom.rows_max = 60;
  dom.ctx_max = 128;
  const std::vector<OffloadPlan> plans = {make_plan(0, 2), make_plan(0, 3)};
  std::string missing;
  auto prices = PlanPrices::build(dom, plans, pricer, moves, choose, &missing, "forced-width");
  check(prices.has_value(), "forced-width table builds (" + missing + ")");
  if (!prices) return;

  PickScratch sc;
  prices->init_scratch(sc);
  int strictly_cheaper_elsewhere = 0;
  int pruned_by_bound_when_free = 0;
  for (int r = 1; r <= 60; ++r) {
    SplitInput free_si;
    free_si.rules = baked.split_rules;
    const PickedPlan free_pick = pick_offload_plan(*prices, make_single_key(r), free_si, sc);
    check(free_pick.plan != nullptr, "unconstrained pick at r=" + std::to_string(r));
    const double free_ms = sc.picked_total_ms;
    for (const auto& ev : sc.evaluated)
      if (ev.pruned && !ev.excluded) ++pruned_by_bound_when_free;
    for (const int forced : {2, 3}) {
      SplitInput si = free_si;
      si.only_rows_per_pass = forced;
      const PickedPlan p = pick_offload_plan(*prices, make_single_key(r), si, sc);
      const std::string at = " at r=" + std::to_string(r) + " forced " + std::to_string(forced);
      check(p.plan != nullptr && p.no_plan == NoPlanReason::none && p.plan->rows_per_pass == forced,
            "the forced pick is at the forced width" + at);
      if (!p.plan) continue;
      check(sc.evaluated.size() == prices->merged_candidates.size(), "one evaluated entry per candidate" + at);
      for (const auto& ev : sc.evaluated) {
        if (ev.plan && ev.plan->rows_per_pass != forced)
          check(ev.pruned && ev.excluded && !ev.ok && !ev.feasible_unpriced, "another width is excluded, not priced" + at);
        else
          check(ev.ok && !ev.pruned, "the candidate at the forced width is fully priced (never pruned)" + at);
      }
      check(sc.picked_total_ms >= free_ms - 1e-9, "the forced pick is never cheaper than the free one" + at);
      if (sc.picked_total_ms > free_ms + 1e-9) ++strictly_cheaper_elsewhere;
      // The winner's split is the forced width's own.
      check(sc.winner_split.valid && sc.winner_split.total_rows == r, "the winner split covers the rows" + at);
    }
  }
  check(pruned_by_bound_when_free > 0, "the unconstrained pick prunes candidates by bound (what a post-filter would lose)");
  check(strictly_cheaper_elsewhere > 0, "some rows have a strictly faster width than the forced one (the case)");
  // A width the table has no candidate at: refused, never another width.
  for (const int bad : {1, 4, 8192}) {
    SplitInput si;
    si.rules = baked.split_rules;
    si.only_rows_per_pass = bad;
    const PickedPlan p = pick_offload_plan(*prices, make_single_key(10), si, sc);
    check(p.plan == nullptr && p.no_plan == NoPlanReason::rows_out_of_range,
          "forced width " + std::to_string(bad) + " with no candidate is refused (rows_out_of_range)");
  }
  // Nothing leaks: the next lookup without the force is the unconstrained pick again.
  SplitInput free_si;
  free_si.rules = baked.split_rules;
  const PickedPlan again = pick_offload_plan(*prices, make_single_key(4), free_si, sc);
  check(again.plan != nullptr && again.plan->rows_per_pass == 2, "an unforced lookup after forced ones picks w=2 at r=4");
  check(!(SplitInput{} == [] { SplitInput x; x.only_rows_per_pass = 3; return x; }()),
        "SplitInput equality sees the forced width");
}

// Case 6: Interior third critical path (lines 2-p, 1.4, and p on [0, 2] and scaled [0, 200]).
// Case 8: Tied witnesses at endpoints.
void test_interior_third_critical_path_and_tied_witnesses() {
  BakedState baked;
  baked.residency = {{true, 0, 256}};
  baked.layer_static = {{0, 0, 1024.0}};
  baked.shared_row_buffers = 1;
  baked.cached_graph_plans = {make_plan(0, 1)};

  SpeedTable st;
  add_fixed_costs(st);
  interfaces::LayerDims dims;
  dims.hidden = 64;
  // Linear 1:1 work -> ms on GPU, CPU, and H2D so three parallel independent branches
  // take durations (200 - p), 140, and p (on p in [0, 200])!
  add_linear_gpu_series(st, "branch_gpu", dims, BatchKind::single, 1.0, 0.5, 500.0);
  {
    MeasurementSeries cpu;
    cpu.varies = MeasurementSeries::Varies::rows;
    cpu.batch = BatchKind::single;
    cpu.device = interfaces::WorkStage::Device::cpu;
    cpu.precision = FLYX_DT_BF16;
    cpu.kernel = "branch_cpu";
    cpu.dims = dims;
    cpu.cpu_threads = 1;
    cpu.context_independent = true;
    cpu.points = {make_pt(0.5, 0.5, 0.5, 2, 1), make_pt(500.0, 500.0, 500.0, 2, 1)};
    insert_measurement_series(st, cpu, nullptr);
  }
  {
    // Three genuinely independent parallel resources: GPU (201 - p), disk (141), pinned H2D (p + 1)!
    st.disk_read_bytes_per_ms = make_stv(1000.0);  // 141e3 bytes = 141.0 ms
    st.measurement_series.erase(
        std::remove_if(st.measurement_series.begin(), st.measurement_series.end(),
                       [](const MeasurementSeries& m) { return m.device == interfaces::WorkStage::Device::pcie_h2d; }),
        st.measurement_series.end());
    MeasurementSeries h2d;
    h2d.varies = MeasurementSeries::Varies::bytes;
    h2d.batch = BatchKind::single;
    h2d.device = interfaces::WorkStage::Device::pcie_h2d;
    h2d.host_memory_class = HostMemoryClass::pinned;
    h2d.points = {make_pt(1e3, 1.0, 1.0, 2, 0, 0, 0, 1e3), make_pt(5e5, 500.0, 500.0, 2, 0, 0, 0, 5e5)};
    insert_measurement_series(st, h2d, nullptr);
  }

  // Four-node GPU+CPU fork-join diamond with THREE distinct source-to-sink paths
  // (zero shared-resource serialization between GPU and CPU):
  //   g0 (GPU) = 201 - p
  //   c0 (CPU) = 100
  //   g1 (GPU, depends on g0 and c0) = 141
  //   c1 (CPU, depends on c0) = p + 1
  // Source-to-sink path lengths on p in [0, 200]:
  //   Path 1 (g0 -> g1): 342 - p   (wins on [0, 101])
  //   Path 2 (c0 -> g1): 241       (INTERIOR THIRD CRITICAL PATH, wins on [101, 140]!)
  //   Path 3 (c0 -> c1): 101 + p   (wins on [140, 200])
  // Crossing of endpoint witnesses Path 1 and Path 3 is p = 120.5 (both ~221.5),
  // where interior Path 2 (241) strictly exceeds both!
  LayerWorkFn lw_third = [dims](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    const double p = double(in.shape.context_pos);
    interfaces::LayerWork lw;
    lw.layer_index = layer;
    interfaces::WorkStage g0{"g0", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "branch_gpu", 0,
                             std::max(1.0, 201.0 - p)};
    g0.dims = dims;
    interfaces::WorkStage c0{"c0", interfaces::WorkStage::Device::cpu, FLYX_DT_BF16, "branch_cpu", 0, 100.0};
    c0.dims = dims;
    interfaces::WorkStage g1{"g1", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "branch_gpu", 0, 141.0};
    g1.depends_on = {0, 1};
    g1.dims = dims;
    interfaces::WorkStage c1{"c1", interfaces::WorkStage::Device::cpu, FLYX_DT_BF16, "branch_cpu", 0, p + 1.0};
    c1.depends_on = {1};
    c1.dims = dims;
    lw.stages = {g0, c0, g1, c1};
    lw.valid = true;
    return lw;
  };

  PassPricer pricer(baked, st, BatchKind::single, lw_third);
  MoveCost moves(pricer.time_source());
  PlanDomain dom;
  dom.kind = BatchKind::single;
  dom.rows_max = 1;
  dom.ctx_max = 201;  // p in [0, 200]
  const std::vector<OffloadPlan> plans = {make_plan(0, 1)};
  std::string missing;
  auto prices = PlanPrices::build(dom, plans, pricer, moves, choose, &missing, "third-crit");
  check(prices.has_value(), "interior third critical path builds (" + missing + ")");
  if (prices) {
    const auto& hp = prices->programs[0].hot_decode_profiles[1];
    check(hp.form == RunForm::certified_affine, "interior third critical path certified as piecewise affine");
    check(hp.pieces.size() >= 3, "interior third critical path discovered >= 3 pieces (got " +
                                     std::to_string(hp.pieces.size()) + ")");
    SplitInput si;
    si.rules = baked.split_rules;
    for (int p : {0, 1, 100, 101, 102, 120, 121, 139, 140, 141, 199, 200}) {
      PickScratch sc;
      prices->init_scratch(sc);
      const PickedPlan pick = pick_offload_plan(*prices, make_single_key(1), si, sc, {kv_at(p)});
      const double want = std::max({342.0 - double(p), 241.0, 101.0 + double(p)});
      check(pick.plan != nullptr && near(sc.picked_total_ms, want, 1e-5),
            "third-crit p=" + std::to_string(p) + " got=" + std::to_string(sc.picked_total_ms) +
                " want=" + std::to_string(want));
      verify_matches_exhaustive(*prices, plans, make_single_key(1), si, pricer, moves,
                                "third-crit-p" + std::to_string(p), {kv_at(p)});
    }
  }

  // Also test the exact [0, 2] discrete counterexample (2-p, 1.4, p shifted by +1 -> 3-p, 2.4, p+1):
  //   g0 = 2.0 - p + 1.0 (for p in [0,2]: 3-p -> wait: g0 = 2.6 - p, c0 = 1.0, g1 = 1.4, c1 = p + 1.0):
  //   Path 1 (g0 -> g1): 4.0 - p  (at 0: 4.0, at 1: 3.0, at 2: 2.0)
  //   Path 2 (c0 -> g1): 3.4? Use c0 = 2.0, g1 = 1.4 -> Path 1 = 4.0 - p (with g0 = 2.6 - p),
  //   Path 2 = 3.4, Path 3 = 2.0 + p (at 0: 2.0, at 1: 3.0, at 2: 4.0)!
  //   Subtract 2.0: exact (2 - p, 1.4, p) on [0, 2]!!
  {
    LayerWorkFn lw_02 = [dims](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      const double p = double(in.shape.context_pos);
      interfaces::LayerWork lw;
      lw.layer_index = layer;
      interfaces::WorkStage g0{"g0", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "branch_gpu", 0, 2.6 - p};
      g0.dims = dims;
      interfaces::WorkStage c0{"c0", interfaces::WorkStage::Device::cpu, FLYX_DT_BF16, "branch_cpu", 0, 2.0};
      c0.dims = dims;
      interfaces::WorkStage g1{"g1", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "branch_gpu", 0, 1.4};
      g1.depends_on = {0, 1};
      g1.dims = dims;
      interfaces::WorkStage c1{"c1", interfaces::WorkStage::Device::cpu, FLYX_DT_BF16, "branch_cpu", 0, p + 0.0};
      c1.flops = std::max(0.5, p);  // at p=0: c0+c1=2.5 < 4.0; at p=1: 3.0 < 3.4; at p=2: 4.0!
      c1.depends_on = {1};
      c1.dims = dims;
      lw.stages = {g0, c0, g1, c1};
      lw.valid = true;
      return lw;
    };
    PassPricer pr02(baked, st, BatchKind::single, lw_02);
    MoveCost mv02(pr02.time_source());
    PlanDomain d02{BatchKind::single, 1, 3, false};
    auto p02 = PlanPrices::build(d02, plans, pr02, mv02, choose, &missing, "third-02");
    check(p02.has_value(), "discrete [0,2] third critical path builds");
    if (p02) {
      SplitInput si;
      si.rules = baked.split_rules;
      for (int p : {0, 1, 2}) {
        verify_matches_exhaustive(*p02, plans, make_single_key(1), si, pr02, mv02,
                                  "third-02-p" + std::to_string(p), {kv_at(p)});
      }
    }
  }

  // Case 8: Tied witnesses at p=0 (GPU = 10 + 0.5*p, CPU = 10 + p: BOTH equal 10 at p=0, CPU wins on [0, 20]).
  // Tight-edge intersection T(0) \cap T(20) contains CPU -> certified in ONE piece!
  {
    LayerWorkFn lw_tie = [dims](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      const double p = double(in.shape.context_pos);
      interfaces::LayerWork lw;
      lw.layer_index = layer;
      interfaces::WorkStage s1{"gpu", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "branch_gpu", 0, 10.0 + 0.5 * p};
      s1.dims = dims;
      interfaces::WorkStage s2{"cpu", interfaces::WorkStage::Device::cpu, FLYX_DT_BF16, "branch_cpu", 0, 10.0 + 1.0 * p};
      s2.dims = dims;
      lw.stages = {s1, s2};
      lw.valid = true;
      return lw;
    };
    PassPricer pr_tie(baked, st, BatchKind::single, lw_tie);
    MoveCost mv_tie(pr_tie.time_source());
    PlanDomain dtie{BatchKind::single, 1, 21, false};
    auto ptie = PlanPrices::build(dtie, plans, pr_tie, mv_tie, choose, &missing, "tied-witness");
    check(ptie.has_value(), "tied witnesses builds");
    if (ptie) {
      const auto& hp = ptie->programs[0].hot_decode_profiles[1];
      check(hp.form == RunForm::certified_affine && hp.pieces.size() == 1,
            "tied witnesses certified in 1 single affine piece via tight-edge intersection");
      SplitInput si;
      si.rules = baked.split_rules;
      for (int p : {0, 5, 10, 20}) {
        verify_matches_exhaustive(*ptie, plans, make_single_key(1), si, pr_tie, mv_tie,
                                  "tied-p" + std::to_string(p), {kv_at(p)});
      }
    }
  }
}

// Case 5: Fixed path with a nonlinear leaf -> MUST NOT falsely certify affine;
// falls back to residue prefix sum and matches exhaustive everywhere!
void test_fixed_path_nonlinear_leaf() {
  BakedState baked;
  baked.residency = {{true, 0, 64}};
  baked.layer_static = {{0, 0, 1024.0}};
  baked.shared_row_buffers = 4;
  baked.cached_graph_plans = {make_plan(0, 4)};

  SpeedTable st;
  add_fixed_costs(st);
  interfaces::LayerDims dims;
  dims.hidden = 64;
  add_linear_gpu_series(st, "nl_gpu", dims, BatchKind::single, 1.0, 1.0, 1e6);

  // Single stage whose work is quadratic in context_pos: 10 + 0.05 * p * p.
  LayerWorkFn lw_nl = [dims](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    const double p = double(in.shape.context_pos);
    interfaces::LayerWork lw;
    lw.layer_index = layer;
    interfaces::WorkStage s{"nl", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "nl_gpu", 0, 10.0 + 0.05 * p * p};
    s.dims = dims;
    lw.stages = {s};
    lw.valid = true;
    return lw;
  };

  PassPricer pricer(baked, st, BatchKind::single, lw_nl);
  MoveCost moves(pricer.time_source());
  PlanDomain dom{BatchKind::single, 40, 64, false};
  const std::vector<OffloadPlan> plans = {make_plan(0, 4)};
  std::string missing;
  auto prices = PlanPrices::build(dom, plans, pricer, moves, choose, &missing, "nonlinear");
  check(prices.has_value(), "fixed path with nonlinear leaf builds (" + missing + ")");
  if (!prices) return;
  const auto* wp = prices->programs[0].find_width_profile(4);
  check(wp != nullptr && wp->form == RunForm::residue_prefix,
        "fixed path with nonlinear leaf falls back to residue_prefix (never falsely certified affine)");
  SplitInput si;
  si.rules = baked.split_rules;
  for (int c : {0, 3, 12}) {
    for (int r : {4, 16, 23, 40}) {
      if (c + r > 64) continue;
      verify_matches_exhaustive(*prices, plans, make_single_key(r), si, pricer, moves,
                                "nl-c" + std::to_string(c) + "-r" + std::to_string(r), {kv_at(c)});
    }
  }
}

// Case 3: Context-boundary crossing (KV boundary straddled by wide pass) +
// Case 2: 31-row tail +
// Case 4: Charged return move + uncached graph capture dropped once cached!
void test_context_boundary_tail31_and_charged_moves() {
  BakedState baked;
  baked.residency = {{true, 8, 64}};  // KV device boundary at 64!
  baked.layer_static = {{16, 2, 1024.0}};
  baked.shared_row_buffers = 32;
  baked.move_bytes = {
      {8, 0, 200'000'000ULL, 0ULL, false},
      {0, 8, 0ULL, 200'000'000ULL, false},
  };
  // Only plan(8, 32) has cached graph initially; plan(0, 64) pays graph_capture_ms!
  baked.cached_graph_plans = {make_plan(8, 32)};

  SpeedTable st;
  add_fixed_costs(st);
  interfaces::LayerDims dims;
  dims.hidden = 64;
  dims.n_heads = 4;
  dims.head_dim = 16;
  add_linear_gpu_series(st, "attn_gpu", dims, BatchKind::single, 0.001, 1.0, 1e9);

  // Layer work: GPU attention cost + host KV PCIe read for positions >= gpu_kv_positions (64)!
  // Passing across p < 64 < p + w has quadratic host-KV bytes -> MUST NOT be falsely affine!
  // Also make plan(0, 64) faster per row on GPU than plan(8, 32) so long prompts pay the move!
  LayerWorkFn lw_fn = [dims](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork lw;
    lw.layer_index = layer;
    const int p = in.shape.context_pos;
    const int r = in.shape.rows;
    const int kv_lim = in.placement.gpu_kv_positions;
    double host_pairs = 0.0;
    for (int t = 0; t < r; ++t) {
      const int pos = p + t + 1;
      if (pos > kv_lim) host_pairs += double(pos - kv_lim);
    }
    const double per_row_work = (in.placement.gpu_experts.size() == 0) ? 50.0 : 250.0;
    interfaces::WorkStage attn{"attn", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "attn_gpu", 0,
                               double(r) * per_row_work + double(p) * 0.5};
    attn.dims = dims;
    lw.stages.push_back(attn);
    if (host_pairs > 0.0) {
      interfaces::WorkStage kv{"host_kv", interfaces::WorkStage::Device::pcie_h2d, FLYX_DT_BF16, "",
                               std::max(1e4, host_pairs * 2048.0), 0};
      kv.pinned_host = true;
      kv.dims = dims;
      lw.stages.push_back(kv);
    }
    lw.valid = true;
    return lw;
  };

  PassPricer pricer(baked, st, BatchKind::single, lw_fn);
  MoveCost moves(pricer.time_source());
  PlanDomain dom{BatchKind::single, 256, 320, false};
  const std::vector<OffloadPlan> plans = {make_plan(8, 32), make_plan(0, 64)};
  std::string missing;
  auto prices = PlanPrices::build(dom, plans, pricer, moves, choose, &missing, "ctx-tail31-move");
  check(prices.has_value(), "ctx-boundary + tail-31 + move builds (" + missing + ")");
  if (!prices) return;

  SplitInput si;
  si.rules = baked.split_rules;
  // Short decode at r=1: never moves (round-trip 30 ms + 5 ms capture >> saving)!
  {
    PickScratch sc;
    prices->init_scratch(sc);
    const PickedPlan pk = pick_offload_plan(*prices, make_single_key(1), si, sc);
    check(pk.plan != nullptr && plan_min_resident_experts(*pk.plan) == 8,
          "decode never moves when round-trip exceeds saving");
    verify_matches_exhaustive(*prices, plans, make_single_key(1), si, pricer, moves, "decode-r1");
  }
  // 31-row tail (r = 63 = 32 + 31, r = 95 = 64 + 31) and context-boundary crossings around c = 40..70!
  for (int c : {0, 40, 48, 63, 64}) {
    for (int r : {31, 63, 95, 255}) {
      if (c + r > 320) continue;
      verify_matches_exhaustive(*prices, plans, make_single_key(r), si, pricer, moves,
                                "ctx-c" + std::to_string(c) + "-r" + std::to_string(r), {kv_at(c)});
    }
  }
  // Verify uncached graph_capture_ms drops once plan(0, 64) is added to cached_graph_plans!
  {
    BakedState baked_cached = baked;
    baked_cached.cached_graph_plans.push_back(make_plan(0, 64));
    PassPricer pr2(baked_cached, st, BatchKind::single, lw_fn);
    MoveCost mv2(pr2.time_source());
    auto prices2 = PlanPrices::build(dom, plans, pr2, mv2, choose, &missing, "graph-cached");
    check(prices2.has_value(), "rebuilt prices after graph capture builds");
    if (prices2) {
      check(near(prices->merged_candidates[1].move_total_ms - prices2->merged_candidates[1].move_total_ms, 5.0, 1e-5),
            "uncached graph_capture_ms (5 ms) paid once and dropped after rebuild");
    }
  }
}

// Case 1: Finite-slot vertical case + Case 9: Cross-group release (cuts -> separate group_id)!
void test_finite_slot_vertical_and_cross_group_release() {
  BakedState baked;
  baked.residency = {{false, 0, 128}, {false, 0, 128}, {false, 0, 128}};
  baked.layer_static = {{0, 0, 1024.0}, {0, 0, 1024.0}, {0, 0, 1024.0}};
  baked.shared_row_buffers = 8;
  baked.cached_graph_plans = {
      make_plan_for(baked, 0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass),
      make_plan_for(baked, 0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::layer_by_layer),
  };

  SpeedTable st;
  add_fixed_costs(st);
  interfaces::LayerDims dims;
  dims.hidden = 64;
  add_linear_gpu_series(st, "blk_gpu", dims, BatchKind::single, 1.0, 0.5, 1e6);

  // Three archived blocks on 2 LayerRing slots: slot 0, 1, 0.
  // Layer 0 has a slow GPU consume (6 ms), layers 1 and 2 have 2 ms GPU consume, upload = 2 ms each.
  LayerWorkFn lw_fn = [dims](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork lw;
    lw.layer_index = layer;
    interfaces::WorkStage up;
    up.stage_id = "weight_upload";
    up.device = interfaces::WorkStage::Device::pcie_h2d;
    up.precision = FLYX_DT_BF16;
    up.pinned_host = true;
    up.bytes = 20'000'000.0;  // 2 ms
    up.is_weight_upload_group = true;
    up.waits_for_weight_buffer = true;
    up.weight_buffer_slot = layer % 2;
    up.dims = dims;
    interfaces::WorkStage comp;
    comp.stage_id = "compute";
    comp.device = interfaces::WorkStage::Device::gpu;
    comp.precision = FLYX_DT_BF16;
    comp.kernel = "blk_gpu";
    comp.flops = (layer == 0) ? 6.0 : 2.0;
    comp.releases_weight_buffer = true;
    comp.weight_buffer_slot = layer % 2;
    comp.depends_on = {0};
    comp.dims = dims;
    lw.stages = {up, comp};
    lw.valid = true;
    (void)in;
    return lw;
  };

  PassPricer pricer(baked, st, BatchKind::single, lw_fn, /*buffer_count=*/2);
  MoveCost moves(pricer.time_source());
  PlanDomain dom{BatchKind::single, 32, 128, false};
  const std::vector<OffloadPlan> plans = baked.cached_graph_plans;
  std::string missing;
  auto prices = PlanPrices::build(dom, plans, pricer, moves, choose, &missing, "vert-slots");
  check(prices.has_value(), "finite-slot vertical builds (" + missing + ")");
  if (!prices) return;

  // Verify single-group (no cuts) and cross-group release (cut at position 16 splits into 2 groups!).
  SplitInput no_cuts;
  no_cuts.rules = baked.split_rules;
  verify_matches_exhaustive(*prices, plans, make_single_key(24), no_cuts, pricer, moves, "vertical-single-group");

  const int cuts_arr[1] = {16};
  SplitInput with_cut;
  with_cut.rules = baked.split_rules;
  with_cut.cuts = std::span<const int>(cuts_arr, 1);
  verify_matches_exhaustive(*prices, plans, make_single_key(24), with_cut, pricer, moves, "vertical-cross-group-cut");

  // Confirm cross-group cut actually costs more for layer_by_layer than single-group (held upload charged per group!).
  PickScratch sc1, sc2;
  prices->init_scratch(sc1);
  prices->init_scratch(sc2);
  (void)pick_offload_plan(*prices, make_single_key(24), no_cuts, sc1);
  (void)pick_offload_plan(*prices, make_single_key(24), with_cut, sc2);
  check(sc2.evaluated[1].total_ms > sc1.evaluated[1].total_ms,
        "cross-group cut drains and re-uploads held dense weights per group");

  // Priority #1: Plain mode MUST replay WHOLE GROUPS (by split group_id) for layer_by_layer,
  // matching the reference group scheduler on BOTH 1-group (no_cuts) and 2-group (with_cut),
  // never overpricing by replaying sub-passes separately!
  PlanDomain dom_plain{BatchKind::single, 32, 128, false, false, true};
  auto plain_prices = PlanPrices::build(dom_plain, plans, pricer, moves, choose, &missing, "vert-slots-plain");
  check(plain_prices.has_value(), "finite-slot vertical plain builds (" + missing + ")");
  if (plain_prices) {
    PickScratch psc1, psc2;
    plain_prices->init_scratch(psc1);
    plain_prices->init_scratch(psc2);
    const PickedPlan pp1 = pick_offload_plan(*plain_prices, make_single_key(24), no_cuts, psc1);
    const PickedPlan pp2 = pick_offload_plan(*plain_prices, make_single_key(24), with_cut, psc2);
    check(pp1.plan != nullptr && near(psc1.evaluated[1].total_ms, sc1.evaluated[1].total_ms, 1e-9),
          "plain layer_by_layer 1-group matches reference group scheduler");
    check(pp2.plan != nullptr && near(psc2.evaluated[1].total_ms, sc2.evaluated[1].total_ms, 1e-9),
          "plain layer_by_layer with cut (2 groups) matches reference group scheduler");
    check(psc2.evaluated[1].total_ms > psc1.evaluated[1].total_ms &&
              psc1.evaluated[1].total_ms < psc1.evaluated[0].total_ms,
          "plain layer_by_layer 1-group charges held upload once per group (cheaper than cut and pass_by_pass)");
    check(pp1.optimality == OptimalityStatus::certified_minimum && !psc1.picked_sampled,
          "plain <= 16 groups is exact and certified_minimum");
  }
}

// Priority #1: Explicit 66 ms / 126 ms / 186 ms reviewer 3-layer 2-slot fixture +
// whole-unit (>16) sampling for pass_by_pass & layer_by_layer groups NEVER returning certified_minimum.
void test_plain_whole_group_and_sampled_never_certified() {
  // Part A: 3 layers, 2 LayerRing slots, held upload = 60 ms / pass across 3 passes of 8 rows (r = 24).
  // Replayed pass-by-pass -> 3 * 60 + 6 = 186 ms;
  // 1 group (no cuts) -> 60 + 6 = 66 ms;
  // 1 cut into 2 groups -> 2 * 60 + 6 = 126 ms!
  {
    BakedState baked;
    baked.residency = {{false, 0, 128}, {false, 0, 128}, {false, 0, 128}};
    baked.layer_static = {{0, 0, 1024.0}, {0, 0, 1024.0}, {0, 0, 1024.0}};
    baked.shared_row_buffers = 8;
    baked.cached_graph_plans = {
        make_plan_for(baked, 0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass),
        make_plan_for(baked, 0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::layer_by_layer),
    };

    SpeedTable st;
    add_fixed_costs(st);
    interfaces::LayerDims dims;
    dims.hidden = 64;
    add_linear_gpu_series(st, "blk_gpu", dims, BatchKind::single, 1.0, 1.0, 1e6);

    // Per layer: upload 20 ms (held across sub-passes -> 60 ms total for 3 layers once per group),
    // compute 2 ms / layer on layer 2? Actually let layer 0 upload = 200 MB (20 ms each * 3 layers = 60 ms),
    // compute = 2 ms per layer per pass * 3 passes? Let's make layer compute = 2 ms total across passes!
    // Even simpler: upload only (or 200MB=20ms upload on layer 0,1,2 -> 60ms upload + 2ms compute on layer 2 per pass * 3 = 66 ms;
    // Actually: if H2D series is 1e8=10ms -> 2e8 = 20ms per layer = 60ms upload; 2ms GPU only on final or amortized).
    // Let's check: pass_by_pass (3 independent passes * 60 + 6 = 186) vs layer_by_layer 1 group (60 + 6 = 66)
    // vs layer_by_layer cut into 2 groups (2 * 60 + 6 = 126)!
    // Put zero compute on GPU? GPU stage needs >0 time or sync: flops = 2.0 on layer 2 (= 2 ms per pass * 3 = 6 ms),
    // flops = 1e-6 (essentially 0 ms, or 0) wait: linear_gpu 1.0 * work -> put work=2/3 per layer per pass -> 2ms/pass * 3 = 6 ms!
    // Actually: H2D serialized = 20 ms * 3 layers = 60 ms, GPU starts after layer 0 upload finishes! To make total = 60 + 6 = 66,
    // let layer 0 compute = 0.001, wait: 1 * 20ms upload + overlap! If layer 0 upload = 20ms, layer 1 upload = 20ms, layer 2 upload = 20ms,
    // and layer 2 compute = 2.0 ms/pass * 3 = 6 ms -> end = 20 + 20 + 20 + 3*2 = 66.0 ms!
    // Wait: in 2 groups (16+8): group 0 = 60 + 2*2 = 64 ms, group 1 = 60 + 1*2 = 62 ms -> total = 126.0 ms!
    // And 3 fenced passes (pass_by_pass): 3 * (60 + 2) = 186.0 ms! Exact 66 / 126 / 186!
    LayerWorkFn lw_exact = [dims](int layer, const interfaces::LayerWorkInput&) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork lw;
      lw.layer_index = layer;
      interfaces::WorkStage up;
      up.stage_id = "weight_upload";
      up.device = interfaces::WorkStage::Device::pcie_h2d;
      up.precision = FLYX_DT_BF16;
      up.pinned_host = true;
      up.bytes = 20'000'000.0;  // 20 ms per layer -> 60 ms across 3 layers per group
      up.is_weight_upload_group = true;
      up.waits_for_weight_buffer = true;
      up.weight_buffer_slot = layer % 2;
      up.dims = dims;
      if (layer == 2) {
        interfaces::WorkStage comp;
        comp.stage_id = "compute";
        comp.device = interfaces::WorkStage::Device::gpu;
        comp.precision = FLYX_DT_BF16;
        comp.kernel = "blk_gpu";
        comp.flops = 2.0;  // 2 ms on layer 2 after all 3 uploads -> 60 + 2*k ms per group!
        comp.releases_weight_buffer = true;
        comp.weight_buffer_slot = layer % 2;
        comp.depends_on = {0};
        comp.dims = dims;
        lw.stages = {up, comp};
      } else {
        up.releases_weight_buffer = true;
        lw.stages = {up};
      }
      lw.valid = true;
      return lw;
    };

    PassPricer pricer(baked, st, BatchKind::single, lw_exact, /*buffer_count=*/2);
    MoveCost moves(pricer.time_source());
    PlanDomain dom_plain{BatchKind::single, 32, 128, false, false, true};
    std::string missing;
    auto prices = PlanPrices::build(dom_plain, baked.cached_graph_plans, pricer, moves, choose, &missing, "plain-66-126");
    check(prices.has_value(), "66/126/186 plain fixture builds (" + missing + ")");
    if (prices) {
      SplitInput no_cuts;
      no_cuts.rules = baked.split_rules;
      const int cut16[1] = {16};
      SplitInput with_cut{baked.split_rules, std::span<const int>(cut16, 1), false};

      // Reference group scheduler checks:
      const PassShape p0{0, 8, WorkPhase::prefill, 0, {}};
      const PassShape p1{8, 8, WorkPhase::prefill, 0, {}};
      const PassShape p2{16, 8, WorkPhase::prefill, 0, {}};
      const PassShape p2_cut{16, 8, WorkPhase::prefill, 1, {}};
      const PassShape g1_arr[3] = {p0, p1, p2};
      const PassShape g2_arr[3] = {p0, p1, p2_cut};
      const auto ref_g1 = pricer.passes_time(baked.cached_graph_plans[1], g1_arr);
      const auto ref_g2 = pricer.passes_time(baked.cached_graph_plans[1], g2_arr);

      PickScratch sc1, sc2;
      prices->init_scratch(sc1);
      prices->init_scratch(sc2);
      const PickedPlan pk1 = pick_offload_plan(*prices, make_single_key(24), no_cuts, sc1);
      const PickedPlan pk2 = pick_offload_plan(*prices, make_single_key(24), with_cut, sc2);
      check(pk1.plan != nullptr && pk1.plan->order == interfaces::PrefillOrder::layer_by_layer,
            "plain picks layer_by_layer over pass_by_pass");
      check(near(ref_g1.ms, 66.0, 1e-5) && near(sc1.evaluated[1].total_ms, 66.0, 1e-5),
            "plain 1-group layer_by_layer matches reference 66 ms (NOT 186 ms)");
      check(near(ref_g2.ms, 126.0, 1e-5) && near(sc2.evaluated[1].total_ms, 126.0, 1e-5),
            "plain 1-group with cut matches reference 126 ms (NOT 186 ms)");
      check(near(sc1.evaluated[0].total_ms, 186.0, 1e-5),
            "pass_by_pass fenced 3 passes is 186 ms");
    }
  }

  // Part B: >16 equal units sampling (both pass_by_pass AND whole-group layer_by_layer)
  // NEVER returns OptimalityStatus::certified_minimum!
  {
    BakedState baked;
    baked.residency = {{true, 0, 256}};
    baked.layer_static = {{0, 0, 1024.0}};
    baked.shared_row_buffers = 8;
    baked.cached_graph_plans = {
        make_plan_for(baked, 0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass),
        make_plan_for(baked, 0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::layer_by_layer),
    };
    SpeedTable st;
    add_fixed_costs(st);
    interfaces::LayerDims dims;
    dims.hidden = 64;
    add_linear_gpu_series(st, "op", dims, BatchKind::single, 1.0, 1.0, 1e6);
    LayerWorkFn lw_fn = [dims](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork lw;
      lw.layer_index = layer;
      interfaces::WorkStage s{"op", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "op", 0,
                              double(in.shape.rows) + 0.1 * double(in.shape.context_pos)};
      s.dims = dims;
      lw.stages = {s};
      lw.valid = true;
      return lw;
    };
    PassPricer pricer(baked, st, BatchKind::single, lw_fn);
    MoveCost moves(pricer.time_source());
    PlanDomain dom_plain{BatchKind::single, 200, 256, false, false, true};
    std::string missing;
    // Test 1: >16 equal passes on pass_by_pass only -> picked_sampled == true, optimality == cheapest_priceable!
    auto p_pbp = PlanPrices::build(dom_plain, {baked.cached_graph_plans[0]}, pricer, moves, choose, &missing, "samp-pbp");
    check(p_pbp.has_value(), "sampled pass_by_pass builds (" + missing + ")");
    if (p_pbp) {
      PickScratch sc;
      p_pbp->init_scratch(sc);
      const PickedPlan pk = pick_offload_plan(*p_pbp, make_single_key(160), sc);  // 20 passes > 16
      check(pk.plan != nullptr && sc.picked_sampled, "plain >16 equal passes marks picked_sampled");
      check(pk.optimality == OptimalityStatus::cheapest_priceable &&
                pk.optimality != OptimalityStatus::certified_minimum,
            "sampled pass_by_pass pick is NEVER certified_minimum");
    }
    // Test 2: >16 equal whole groups (18 equal 2-pass groups created by uncrossed cuts every 16 rows
    // with w=8 -> r=288 splits into 18 whole groups of 2 passes each -> sampled by whole group!).
    PlanDomain dom_lbl{BatchKind::single, 300, 320, false, false, true};
    auto p_lbl = PlanPrices::build(dom_lbl, {baked.cached_graph_plans[1]}, pricer, moves, choose, &missing, "samp-lbl");
    check(p_lbl.has_value(), "sampled layer_by_layer builds (" + missing + ")");
    if (p_lbl) {
      std::vector<int> cuts;
      for (int c = 16; c < 288; c += 16) cuts.push_back(c);
      SplitInput si{baked.split_rules, std::span<const int>(cuts), false};
      PickScratch sc;
      p_lbl->init_scratch(sc);
      const PickedPlan pk = pick_offload_plan(*p_lbl, make_single_key(288), si, sc);
      check(pk.plan != nullptr && sc.picked_sampled, "plain >16 equal whole groups marks picked_sampled");
      check(pk.optimality == OptimalityStatus::cheapest_priceable &&
                pk.optimality != OptimalityStatus::certified_minimum,
            "sampled layer_by_layer whole-group pick is NEVER certified_minimum");
    }
  }
}

// Case 7: Missing non-anchor tail -> feasible candidate B unpriced at tail width 7,
// candidate A priced -> picked with OptimalityStatus::cheapest_priceable (NOT certified_minimum)!
void test_missing_non_anchor_tail() {
  BakedState baked;
  baked.residency = {{true, 0, 64}};
  baked.layer_static = {{0, 0, 1024.0}};
  baked.shared_row_buffers = 8;
  baked.cached_graph_plans = {make_plan(0, 1), make_plan(0, 8)};

  SpeedTable st;
  add_fixed_costs(st);
  interfaces::LayerDims dims;
  dims.hidden = 64;
  // Plan w=1 uses kernel k_all (measured 1..64); plan w=8 uses k_gap which is ONLY measured at r=8 (missing tail r=7)!
  add_linear_gpu_series(st, "k_all", dims, BatchKind::single, 1.0, 1.0, 64.0);
  {
    MeasurementSeries ms;
    ms.varies = MeasurementSeries::Varies::rows;
    ms.batch = BatchKind::single;
    ms.device = interfaces::WorkStage::Device::gpu;
    ms.precision = FLYX_DT_BF16;
    ms.kernel = "k_gap";
    ms.dims = dims;
    ms.context_independent = true;
    ms.points = {make_pt(8.0, 2.0, 2.0, 2, 8), make_pt(16.0, 3.0, 3.0, 2, 16)};
    insert_measurement_series(st, ms, nullptr);
  }

  LayerWorkFn lw_fn = [dims](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork lw;
    lw.layer_index = layer;
    interfaces::WorkStage s{"op", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16,
                            (in.shape.rows_per_pass == 1) ? "k_all" : "k_gap", 0, double(in.shape.rows)};
    s.dims = dims;
    lw.stages = {s};
    lw.valid = true;
    return lw;
  };

  PassPricer pricer(baked, st, BatchKind::single, lw_fn);
  MoveCost moves(pricer.time_source());
  PlanDomain dom{BatchKind::single, 16, 64, false};
  const std::vector<OffloadPlan> plans = {make_plan(0, 1), make_plan(0, 8)};
  std::string missing;
  auto prices = PlanPrices::build(dom, plans, pricer, moves, choose, &missing, "missing-tail");
  check(prices.has_value(), "missing non-anchor tail builds (" + missing + ")");
  if (!prices) return;

  SplitInput si;
  si.rules = baked.split_rules;
  // At r=8: BOTH candidates are priceable -> certified_minimum, w=8 wins (2 ms vs 8 ms)!
  {
    PickScratch sc;
    prices->init_scratch(sc);
    const PickedPlan p = pick_offload_plan(*prices, make_single_key(8), si, sc);
    check(p.plan != nullptr && p.plan->rows_per_pass == 8 && p.optimality == OptimalityStatus::certified_minimum,
          "r=8 has all candidates priceable -> certified_minimum");
    verify_matches_exhaustive(*prices, plans, make_single_key(8), si, pricer, moves, "tail-r8");
  }
  // At r=15 (= 8 + 7): w=8's 7-row tail falls below first healthy point (8.0) -> refuses ->
  // w=1 picked with OptimalityStatus::cheapest_priceable!
  {
    PickScratch sc;
    prices->init_scratch(sc);
    const PickedPlan p = pick_offload_plan(*prices, make_single_key(15), si, sc);
    check(p.plan != nullptr && p.plan->rows_per_pass == 1 && p.optimality == OptimalityStatus::cheapest_priceable,
          "r=15 missing 7-row tail -> w=1 picked as cheapest_priceable (not certified_minimum)");
    verify_matches_exhaustive(*prices, plans, make_single_key(15), si, pricer, moves, "tail-r15");
  }
}

// Non-extrapolation regression test (Section 5 Build Step 5):
// evaluate_two_rule_series_bound MUST refuse strictly below first healthy point and strictly above last healthy point!
void test_two_rule_non_extrapolation() {
  SpeedTable st;
  MeasurementSeries ms;
  ms.varies = MeasurementSeries::Varies::rows;
  ms.batch = BatchKind::single;
  ms.device = interfaces::WorkStage::Device::gpu;
  ms.precision = FLYX_DT_BF16;
  ms.kernel = "strict_bounds";
  ms.context_independent = true;
  ms.points = {
      make_pt(8.0, 1.0, 1.0, 2, 8),
      make_pt(32.0, 3.0, 3.0, 2, 32),
  };
  insert_measurement_series(st, ms, nullptr);
  const auto idx = build_measurement_series_index(st);
  check(idx.size() == 1, "series index has 1 series");
  check(!evaluate_two_rule_series_bound(idx[0], 7.0).ok, "two-rule refuses below first healthy point (7 < 8)");
  check(!evaluate_two_rule_series_bound(idx[0], 33.0).ok, "two-rule refuses above last healthy point (33 > 32)");
  check(evaluate_two_rule_series_bound(idx[0], 8.0).ok, "two-rule accepts first healthy point (8)");
  check(evaluate_two_rule_series_bound(idx[0], 16.0).ok, "two-rule accepts interior point (16)");
  check(evaluate_two_rule_series_bound(idx[0], 32.0).ok, "two-rule accepts last healthy point (32)");
}

// Fused decode real geometry (1+3 vs 2+2, [0,4] vs [2,2], refusals, zero-alloc) +
// Candidate merging + CompressedSplit exactness + JoinStats!
void test_fused_refusals_zero_alloc_merge_and_joins() {
  // 1. CompressedSplit exactness vs next_prefill_pass across cuts, align, base_chunk, fresh_last.
  {
    PassRules rules;
    rules.align = 4;
    rules.base_chunk = 8;
    rules.fresh_cut = 16;
    rules.fresh_last = 0;
    rules.max_rows = 32;
    rules.max_snap_lag = 4;
    const int cuts_arr[2] = {20, 72};
    SplitInput si{rules, std::span<const int>(cuts_arr, 2), true};
    CompressedSplit cs;
    std::vector<PassShape> expanded;
    for (int c : {0, 2, 16, 20}) {
      for (int r : {1, 17, 33, 34, 65, 97, 128}) {
        const WorkKey wk = make_single_key(r);
        split_passes_compressed_into(wk, 32, si, cs, {kv_at(c)});
        expand_compressed_split_into(cs, expanded);
        std::vector<PassShape> ref;
        int pos = c;
        const int end_span = c + r;
        while (pos < end_span) {
          const PassStep stp = next_prefill_pass(pos, end_span, 32, rules, si.cuts, si.has_prefill_snapshot);
          ref.push_back(PassShape{pos, stp.end - pos, WorkPhase::prefill, 0, {}});
          pos = stp.end;
        }
        check(expanded.size() == ref.size(), "compressed split count parity c=" + std::to_string(c) + " r=" + std::to_string(r));
        for (size_t i = 0; i < std::min(expanded.size(), ref.size()); ++i) {
          check(expanded[i].context_pos == ref[i].context_pos && expanded[i].rows == ref[i].rows,
                "compressed split pass " + std::to_string(i) + " parity");
        }
      }
    }
  }

  // 2. Candidate merging on dense model (3 cold_paths produce identical lowered programs -> merge to 1!).
  //    Plus all NoPlanReason refusals and zero-alloc PickScratch check!
  {
    BakedState baked;
    baked.residency = {{true, 0, 64}};
    baked.layer_static = {{0, 0, 1024.0}};  // dense layer (experts == 0)
    baked.shared_row_buffers = 16;
    baked.cached_graph_plans = {
        make_plan(0, 16, interfaces::ColdExpertPath::gpu_reads_ram),
        make_plan(0, 16, interfaces::ColdExpertPath::gpu_and_cpu),
        make_plan(0, 16, interfaces::ColdExpertPath::cpu),
    };
    SpeedTable st;
    add_fixed_costs(st);
    interfaces::LayerDims dims;
    dims.hidden = 64;
    add_linear_gpu_series(st, "dense_op", dims, BatchKind::single, 0.5, 1.0, 1000.0);
    LayerWorkFn lw_fn = [dims](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork lw;
      lw.layer_index = layer;
      interfaces::WorkStage s{"op", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "dense_op", 0,
                              double(in.shape.rows) + 0.1 * double(in.shape.context_pos)};
      s.dims = dims;
      lw.stages = {s};
      lw.valid = true;
      return lw;
    };
    PassPricer pricer(baked, st, BatchKind::single, lw_fn);
    MoveCost moves(pricer.time_source());
    PlanDomain dom{BatchKind::single, 64, 128, false};
    auto prices = PlanPrices::build(dom, baked.cached_graph_plans, pricer, moves, choose, nullptr, "merge");
    check(prices.has_value(), "dense merge test builds");
    if (prices) {
      check(prices->merged_candidates.size() == 1 && prices->merged_candidates[0].canonical_index == 0 &&
                prices->merged_candidates[0].merged_from_indices.size() == 3,
            "3 identical dense cold_path candidates merged into 1 keeping canonical_index 0");

      PickScratch sc;
      prices->init_scratch(sc);
      // Warm up once, then verify ZERO heap growth across repeated single-row and multi-pass lookups!
      (void)pick_offload_plan(*prices, make_single_key(1), sc);
      (void)pick_offload_plan(*prices, make_single_key(64), sc);
      const size_t before_bytes = sc.allocated_bytes();
      for (int i = 0; i < 100; ++i) {
        const auto pk1 = pick_offload_plan(*prices, make_single_key(1), sc, {kv_at(i % 60)});
        const auto pk2 = pick_offload_plan(*prices, make_single_key(48), sc);
        check(pk1.plan != nullptr && pk2.plan != nullptr, "steady lookup succeeds");
      }
      check(sc.allocated_bytes() == before_bytes, "zero allocation during steady-state lookups");

      // Refusals: wrong_batch_kind, rows_out_of_range, context_out_of_range, no_table.
      RequestShape rq{1, 0};
      check(pick_offload_plan(*prices, make_work_key(std::span<const RequestShape>(&rq, 1)), sc).no_plan ==
                NoPlanReason::wrong_batch_kind,
            "wrong_batch_kind refuses");
      check(pick_offload_plan(*prices, make_single_key(65), sc).no_plan == NoPlanReason::rows_out_of_range,
            "rows_out_of_range refuses");
      check(pick_offload_plan(*prices, make_single_key(1), sc, {kv_at(128)}).no_plan ==
                NoPlanReason::context_out_of_range, "context_out_of_range refuses");
      PlanPrices empty_prices;
      check(pick_offload_plan(empty_prices, make_single_key(1), sc).no_plan == NoPlanReason::no_table,
            "invalid PlanPrices returns no_table");
    }
  }

  // 3. Fused decode real geometry (1+3 vs 2+2, [0,4] vs [2,2] with host KV at 2, launch_too_wide).
  {
    BakedState baked;
    baked.residency = {{true, 8, 3}};
    baked.session_kv_layouts = {{3}, {3}};
    baked.layer_static = {{0, 0, 1024.0}};
    baked.shared_row_buffers = 4;
    baked.cached_graph_plans = {make_plan(8, 4)};
    SpeedTable st;
    add_fixed_costs(st);
    interfaces::LayerDims dims;
    dims.hidden = 64;
    add_linear_gpu_series(st, "fused_attn", dims, BatchKind::fused_decode, 0.5, 1.0, 1000.0);
    {
      MeasurementSeries h2d;
      h2d.varies = MeasurementSeries::Varies::bytes;
      h2d.batch = BatchKind::fused_decode;
      h2d.device = interfaces::WorkStage::Device::pcie_h2d;
      h2d.host_memory_class = HostMemoryClass::pinned;
      h2d.points = {make_pt(1e3, 0.1, 0.1, 2, 0, 0, 0, 1e3), make_pt(1e7, 1000.0, 1000.0, 2, 0, 0, 0, 1e7)};
      insert_measurement_series(st, h2d, nullptr);
    }
    LayerWorkFn lw_fused = [dims](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork lw;
      lw.layer_index = layer;
      double total_pairs = 0.0;
      double host_pos = 0.0;
      for (int i = 0; i < in.shape.fused_request_count; ++i) {
        const auto& rq = in.shape.fused_requests[size_t(i)];
        total_pairs += double(rq.rows) * double(rq.context_pos) + 0.5 * double(rq.rows) * double(rq.rows + 1);
        host_pos += double(std::max<int64_t>(0, rq.context_pos + rq.rows - rq.gpu_kv_positions));
      }
      interfaces::WorkStage s{"attn", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "fused_attn", 0,
                              std::max(1.0, total_pairs)};
      s.dims = dims;
      if (host_pos > 0.0) {
        interfaces::WorkStage h{"kv_h2d", interfaces::WorkStage::Device::pcie_h2d, FLYX_DT_BF16, "",
                                std::max(1e3, host_pos * 1000.0), 0};
        h.pinned_host = true;
        h.dims = dims;
        lw.stages.push_back(h);
        s.depends_on = {0};
      }
      lw.stages.push_back(s);
      lw.valid = true;
      return lw;
    };
    PassPricer pricer(baked, st, BatchKind::fused_decode, lw_fused);
    MoveCost moves(pricer.time_source());
    PlanDomain dom{BatchKind::fused_decode, 4, 64, false};
    std::string missing;
    auto prices = PlanPrices::build(dom, {make_plan(8, 4)}, pricer, moves, choose, &missing, "fused");
    check(prices.has_value(), "fused_decode builds (" + missing + ")");
    if (prices) {
      PickScratch sc1, sc2, sc3, sc4;
      prices->init_scratch(sc1);
      prices->init_scratch(sc2);
      prices->init_scratch(sc3);
      prices->init_scratch(sc4);
      const RequestShape r13[2] = {{1, 0}, {3, 1}};
      const RequestShape r22[2] = {{2, 0}, {2, 1}};
      const SessionKv c04[] = {{0, 0}, {1, 4}};
      const SessionKv c22[] = {{0, 2}, {1, 2}};
      check(pick_offload_plan(*prices, make_work_key(std::span<const RequestShape>(r13, 2)), sc1).plan != nullptr,
            "fused 1+3 succeeds");
      check(pick_offload_plan(*prices, make_work_key(std::span<const RequestShape>(r22, 2)), sc2).plan != nullptr,
            "fused 2+2 succeeds");
      check(!near(sc1.picked_total_ms, sc2.picked_total_ms, 1e-6), "fused 1+3 and 2+2 price differently");
      check(pick_offload_plan(*prices, make_work_key(r22), sc3, {c04}).plan != nullptr,
            "fused [0,4] succeeds");
      check(pick_offload_plan(*prices, make_work_key(r22), sc4, {c22}).plan != nullptr,
            "fused [2,2] succeeds");
      check(!near(sc3.picked_total_ms, sc4.picked_total_ms, 1e-6),
            "fused [0,4] and [2,2] with host KV at 2 price differently");
      const RequestShape wide[2] = {{10, 0}, {10, 1}};
      check(pick_offload_plan(*prices, make_work_key(std::span<const RequestShape>(wide, 2)), sc1).no_plan ==
                NoPlanReason::launch_too_wide,
            "fused wider than FLYX_MAX_ROWS refuses with launch_too_wide");
    }
  }

  // 4. JoinStats bias formula: Z = X - Y -> bias = (E|Z| - |EZ|) / 2.
  {
    JoinStats js;
    js.join_id = "dma_vs_gpu";
    js.record(10.0, 8.0);  // Z = +2
    js.record(8.0, 10.0);  // Z = -2
    // E[X]=9, E[Y]=9, max(EX,EY)=9; E[max(X,Y)]=10 -> bias = 1.0 = (2 - 0)/2!
    check(js.n == 2 && near(js.bias_ms(), 1.0, 1e-9), "JoinStats bias_ms == (E|Z| - |EZ|)/2 == 1.0");
    check(js.last_branch == "y", "JoinStats tracks last_branch");
  }
}

// Item 6 regression & acceptance suite:
// 1. Mixed-precision signature classes never collapse layers with distinct LayerDims byte sizes.
// 2. compile_hot_decode=true under plain_mode=true matches compile_hot_decode=false bit-for-bit on decode
//    while keeping prefill plain and reporting picked_compiled cleanly.
// 3. FusedFastProfile handles GDN (kv_device_positions=0) + ATTN (kv_device_positions>0) + concurrent_ram_profiles.
// 4. Equivalent split_runs geometry dedup across candidates yields bit-identical totals.
// 5. pick_offload_plan executes with ZERO heap allocations across prefill, decode, and fused_decode.
void test_item6_classes_hot_decode_fused_dedup_and_zero_alloc() {
  SpeedTable st;
  st.version = 101;
  add_fixed_costs(st);
  // Presence of shared RAM contention measurements must NOT disable GPU-serial compiled/class paths!
  {
    ConcurrentRamProfile prof;
    prof.cpu_threads = 1;
    prof.memory_class = HostMemoryClass::pinned;
    prof.concurrent_cpu_bytes_per_ms = 1e6;
    prof.concurrent_dma_h2d_bytes_per_ms = 1e6;
    prof.concurrent_dma_d2h_bytes_per_ms = 1e6;
    prof.sample_count = 2;
    st.concurrent_ram_profiles.push_back(prof);
  }

  auto make_dims = [](bool is_attn, double extra_bytes) {
    interfaces::LayerDims d;
    d.hidden = 128;
    d.inter = 256;
    d.n_heads = 4;
    d.n_kv = 2;
    d.head_dim = 32;
    d.recurrent = !is_attn;
    if (is_attn) {
      d.attn_qkv_bytes = 1e6 + extra_bytes;
      d.attn_o_bytes = 5e5 + extra_bytes;
    } else {
      d.gdn_nk = 4;
      d.gdn_nv = 8;
      d.gdn_dk = 32;
      d.gdn_dv = 32;
      d.gdn_conv = 4;
      d.gdn_proj_bytes = 1e6 + extra_bytes;
      d.gdn_conv_bytes = 2e5;
      d.gdn_out_bytes = 5e5;
    }
    d.dense_ffn_bytes = 2e6 + extra_bytes * 2.0;
    return d;
  };

  // Layers 0 & 3: identical GDN bytes; Layer 1: different GDN bytes (mixed-precision); Layer 2: ATTN.
  const std::vector<interfaces::LayerDims> ldims = {
      make_dims(false, 0.0),
      make_dims(false, 4096.0),
      make_dims(true, 0.0),
      make_dims(false, 0.0),
  };

  for (const auto& d : ldims) {
    for (BatchKind bk : {BatchKind::single, BatchKind::fused_decode}) {
      add_linear_gpu_series(st, d.recurrent ? "gdn_op" : "attn_qkv", d, bk, 1e-4, 1.0, 1e12, 0.05);
      add_linear_gpu_series(st, "ffn_op", d, bk, 1e-4, 1.0, 1e12, 0.05);
      if (!d.recurrent) {
        add_linear_gpu_series(st, "attn_gpu_k", d, bk, 5e-4, 1.0, 1e12, 0.02);
      }
    }
  }

  BakedState baked;
  baked.residency.resize(4);
  baked.layer_static.resize(4);
  for (int l = 0; l < 4; ++l) {
    baked.residency[size_t(l)].dense_on_device = true;
    baked.residency[size_t(l)].kv_device_positions = (l == 2) ? 256 : 0;
    baked.layer_static[size_t(l)].kv_bytes_per_pos = (l == 2) ? 1024.0 : 0.0;
  }
  baked.session_kv_layouts.push_back({0, 0, 256, 0});
  baked.shared_row_buffers = 64;
  baked.split_rules.max_rows = 256;
  baked.split_rules.align = 32;

  LayerWorkIntoFn lw_into = [ldims](int layer, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                                    std::vector<interfaces::WorkStage>* pool) -> bool {
    const auto& d = ldims[size_t(layer)];
    for (auto& s : out.stages) {
      if (pool) pool->push_back(std::move(s));
    }
    out.stages.clear();
    out.layer_index = layer;
    out.valid = true;
    out.gpu_attention_pairs = 0.0;
    out.cpu_attention_pairs = 0.0;
    auto push_st = [&](const char* sid, const char* kern, interfaces::WorkStage::WorkAxis ax, double val) {
      if (pool && !pool->empty()) {
        out.stages.push_back(std::move(pool->back()));
        pool->pop_back();
      } else {
        out.stages.emplace_back();
        out.stages.back().stage_id.reserve(31);
        out.stages.back().kernel.reserve(31);
        out.stages.back().depends_on.reserve(4);
      }
      auto& ws = out.stages.back();
      ws.stage_id.assign(sid);
      ws.kernel.assign(kern);
      ws.device = interfaces::WorkStage::Device::gpu;
      ws.precision = FLYX_DT_BF16;
      ws.dims = d;
      ws.work_axis = ax;
      ws.flops = (ax == interfaces::WorkStage::WorkAxis::bytes) ? 0.0 : val;
      ws.bytes = (ax == interfaces::WorkStage::WorkAxis::bytes) ? val : 1024.0;
      ws.depends_on.clear();
      ws.pinned_host = true;
      ws.needs_copy_start = false;
      ws.needs_sync = false;
      ws.waits_for_weight_buffer = false;
      ws.releases_weight_buffer = false;
      ws.needs_host_bounce = false;
      ws.is_head_last_only = false;
      ws.is_expert_hold_upload = false;
      ws.releases_expert_hold = false;
      ws.is_weight_upload_group = false;
      ws.reads_prior_pass_kv = false;
      ws.writes_kv_for_next_pass = false;
    };
    const int r = in.shape.rows;
    if (d.recurrent) {
      push_st("gdn_qkv", "gdn_op", interfaces::WorkStage::WorkAxis::flops, 100.0 * r + d.gdn_proj_bytes * 1e-3);
      push_st("ffn", "ffn_op", interfaces::WorkStage::WorkAxis::flops, 150.0 * r);
    } else {
      double pairs = 0.0;
      if (in.shape.fused_request_count > 0) {
        for (int i = 0; i < in.shape.fused_request_count; ++i) {
          const auto& fr = in.shape.fused_requests[size_t(i)];
          for (int k = 0; k < fr.rows; ++k) pairs += double(fr.context_pos + k + 1);
        }
      } else {
        for (int k = 0; k < r; ++k) pairs += double(in.shape.context_pos + k + 1);
      }
      out.gpu_attention_pairs = pairs;
      push_st("attn_qkv", "attn_qkv", interfaces::WorkStage::WorkAxis::flops, 100.0 * r);
      push_st("attn_gpu", "attn_gpu_k", interfaces::WorkStage::WorkAxis::attention_work, pairs * 64.0);
      push_st("ffn", "ffn_op", interfaces::WorkStage::WorkAxis::flops, 150.0 * r);
    }
    return true;
  };

  PassPricer single_pricer(baked, st, BatchKind::single, lw_into, 1);
  TimeSource single_ts(st, BatchKind::single);
  MoveCost single_moves(single_ts);

  std::vector<OffloadPlan> cands = {
      make_plan_for(baked, 0, 32), make_plan_for(baked, 0, 64), make_plan_for(baked, 0, 128),
      make_plan_for(baked, 0, 256),
  };

  PlanDomain dom_item6{BatchKind::single, 256, 256, false};
  dom_item6.plain_mode = true;
  dom_item6.compile_hot_decode = true;

  PlanDomain dom_pure_plain = dom_item6;
  dom_pure_plain.compile_hot_decode = false;

  std::string missing;
  auto pp_fast = PlanPrices::build(dom_item6, cands, single_pricer, single_moves, choose, &missing, "item6");
  auto pp_ref = PlanPrices::build(dom_pure_plain, cands, single_pricer, single_moves, choose, &missing, "ref");
  check(pp_fast.has_value() && pp_fast->valid, "item6 single build succeeds (" + missing + ")");
  check(pp_ref.has_value() && pp_ref->valid, "pure plain build succeeds");
  if (!pp_fast || !pp_ref) return;

  // Mixed-precision check: layers {0, 3} merge (count=2), layer 1 (diff bytes) & layer 2 (ATTN) stay separate -> 3 classes!
  const auto& classes = pp_fast->programs[0].classes;
  check(classes.size() == 3, "mixed-precision separates differing byte layers (expected 3 classes, got " +
                                 std::to_string(classes.size()) + ")");
  const auto& ltc = pp_fast->programs[0].layer_signature_class;
  check(ltc.size() == 4 && ltc[0] == ltc[3] && ltc[0] != ltc[1] && ltc[0] != ltc[2] && ltc[1] != ltc[2],
        "layers [0,3] share class while layer 1 (diff bytes) and layer 2 (attn) stay distinct");

  PickScratch sc_f, sc_r;
  pp_fast->init_scratch(sc_f);
  pp_ref->init_scratch(sc_r);
  SplitInput si;
  si.rules = baked.split_rules;

  // Warmup once so internal scratch pools reach steady capacity.
  (void)pick_offload_plan(*pp_fast, make_single_key(1), si, sc_f, {kv_at(44)});
  (void)pick_offload_plan(*pp_fast, make_single_key(18), si, sc_f);
  (void)pick_offload_plan(*pp_fast, make_single_key(224), si, sc_f);

  // Decode parity + compiled flag + zero-alloc check (align=32!)
  g_heap_alloc_count = 0;
  g_track_heap_allocs = true;
  auto pk_dec_f = pick_offload_plan(*pp_fast, make_single_key(1), si, sc_f, {kv_at(44)});
  const size_t dec_allocs = g_heap_alloc_count;
  g_track_heap_allocs = false;
  auto pk_dec_r = pick_offload_plan(*pp_ref, make_single_key(1), si, sc_r, {kv_at(44)});
  check(pk_dec_f.plan && pk_dec_r.plan, "decode(1,44) picks valid plan");
  check(sc_f.picked_compiled, "item6 decode uses compiled hot_decode_profile");
  check(!sc_r.picked_compiled, "pure plain decode reports plain");
  check(near(sc_f.picked_total_ms, sc_r.picked_total_ms, 1e-12) &&
            pk_dec_f.plan->rows_per_pass == pk_dec_r.plan->rows_per_pass,
        "item6 decode matches pure plain bit-for-bit");
  check(dec_allocs == 0, "item6 decode performs 0 heap allocations (got " + std::to_string(dec_allocs) + ")");

  // Short prefill (rows=18): all candidates fit in 1 pass (w=32..256), dedup reuses price across candidates, 0 allocs!
  g_heap_alloc_count = 0;
  g_track_heap_allocs = true;
  auto pk_short_f = pick_offload_plan(*pp_fast, make_single_key(18), si, sc_f);
  const size_t short_allocs = g_heap_alloc_count;
  g_track_heap_allocs = false;
  auto pk_short_r = pick_offload_plan(*pp_ref, make_single_key(18), si, sc_r);
  check(pk_short_f.plan && pk_short_r.plan, "short prefill(18,0) picks valid plan");
  check(!sc_f.picked_compiled, "item6 prefill(18,0) stays plain (non-decode width)");
  check(near(sc_f.picked_total_ms, sc_r.picked_total_ms, 1e-12), "short prefill matches pure plain");
  check(short_allocs == 0, "short prefill performs 0 heap allocations (got " + std::to_string(short_allocs) + ")");
  for (size_t ei = 0; ei < sc_f.evaluated.size() && ei < sc_r.evaluated.size(); ++ei) {
    check(near(sc_f.evaluated[ei].pass_ms, sc_r.evaluated[ei].pass_ms, 1e-12),
          "dedup candidate[" + std::to_string(ei) + "] matches reference pass_ms");
  }

  // Multi-pass prefill (rows=224): zero heap allocs & parity!
  g_heap_alloc_count = 0;
  g_track_heap_allocs = true;
  auto pk_wide_f = pick_offload_plan(*pp_fast, make_single_key(224), si, sc_f);
  const size_t wide_allocs = g_heap_alloc_count;
  g_track_heap_allocs = false;
  auto pk_wide_r = pick_offload_plan(*pp_ref, make_single_key(224), si, sc_r);
  check(pk_wide_f.plan && pk_wide_r.plan && near(sc_f.picked_total_ms, sc_r.picked_total_ms, 1e-12),
        "wide prefill(224,0) matches pure plain");
  check(wide_allocs == 0, "wide prefill performs 0 heap allocations (got " + std::to_string(wide_allocs) + ")");

  // Fused decode with GDN (kv=0) + ATTN (kv=256) + concurrent_ram_profiles: fast profile active, exact parity, 0 allocs!
  PassPricer fused_pricer(baked, st, BatchKind::fused_decode, lw_into, 1);
  TimeSource fused_ts(st, BatchKind::fused_decode);
  MoveCost fused_moves(fused_ts);
  std::vector<OffloadPlan> fcands = {make_plan_for(baked, 0, 1), make_plan_for(baked, 0, 2),
                                       make_plan_for(baked, 0, 4)};
  PlanDomain fdom{BatchKind::fused_decode, FLYX_MAX_ROWS, 256, false};
  fdom.plain_mode = false;
  PlanDomain fdom_plain = fdom;
  fdom_plain.plain_mode = true;
  auto pp_ffast = PlanPrices::build(fdom, fcands, fused_pricer, fused_moves, choose, &missing, "ff");
  auto pp_fplain = PlanPrices::build(fdom_plain, fcands, fused_pricer, fused_moves, choose, &missing, "fp");
  check(pp_ffast.has_value() && pp_ffast->valid && pp_fplain.has_value() && pp_fplain->valid,
        "fused_decode builds cleanly");
  if (pp_ffast && pp_fplain) {
    check(!pp_ffast->fused_unchanged_by_rows[4].empty() && pp_ffast->fused_unchanged_by_rows[4][0].fast.valid &&
              pp_ffast->fused_unchanged_by_rows[4][0].fast.attn_terms.size() == 1,
          "FusedFastProfile compiles ATTN term despite GDN kv=0 layers and concurrent_ram_profiles");
    PickScratch fsc_f, fsc_p;
    pp_ffast->init_scratch(fsc_f);
    pp_fplain->init_scratch(fsc_p);
    const RequestShape freq[] = {{2, 10}, {2, 11}};
    const SessionKv fused_kv[] = {{10, 20, 0}, {11, 80, 0}};
    const WorkKey fwk = make_work_key(std::span<const RequestShape>(freq, 2));
    (void)pick_offload_plan(*pp_ffast, fwk, fsc_f, {fused_kv});
    g_heap_alloc_count = 0;
    g_track_heap_allocs = true;
    auto pk_ff = pick_offload_plan(*pp_ffast, fwk, fsc_f, {fused_kv});
    const size_t fused_allocs = g_heap_alloc_count;
    g_track_heap_allocs = false;
    auto pk_fp = pick_offload_plan(*pp_fplain, fwk, fsc_p, {fused_kv});
    check(pk_ff.plan && pk_fp.plan && fsc_f.picked_compiled &&
              near(fsc_f.picked_total_ms, fsc_p.picked_total_ms, 1e-12),
          "compiled fused_decode matches plain fused_decode bit-for-bit");
    check(fused_allocs == 0, "compiled fused_decode performs 0 heap allocations (got " + std::to_string(fused_allocs) + ")");
  }
}

void test_item3_item6_mixed_storage_and_pass_layers() {
  // Verify Item 3 + Item 6 integration:
  // 1) Distinct weight_storage_block with identical summed bytes NEVER collapse into one class.
  // 2) Tied embed/head LayerKind::embed/head with measurement_rows=1 achieve 0.00e+00 ms parity
  //    across compiled hot decode, short prefill (<=16 rows), multi-pass prefill, and fused_decode,
  //    with 0 heap allocations on steady-state lookup.
  SpeedTable st;
  st.version = 1;
  add_fixed_costs(st);

  auto add_row_series = [&](const char* k, const interfaces::LayerDims& d, WorkPhase ph, double base_ms,
                            double per_row_ms, const std::vector<int>& rs, BatchKind bk = BatchKind::single) {
    MeasurementSeries ms;
    ms.varies = MeasurementSeries::Varies::rows;
    ms.batch = bk;
    ms.kernel = k;
    ms.dims = d;
    ms.device = interfaces::WorkStage::Device::gpu;
    ms.precision = FLYX_DT_BF16;
    ms.phase = ph;
    ms.cpu_threads = 1;
    ms.context_independent = true;
    for (int r : rs) {
      const double w = double(r) * 1e6;
      const double t = base_ms + per_row_ms * double(r);
      ms.points.push_back({r, 0, 0, w, t, t, 3, 0.0});
    }
    insert_measurement_series(st, ms, nullptr);
  };
  auto add_attn_series = [&](const interfaces::LayerDims& d, BatchKind bk) {
    for (int r : {1, 2, 4, 8, 32, 64}) {
      MeasurementSeries ms;
      ms.varies = MeasurementSeries::Varies::context_length;
      ms.batch = bk;
      ms.kernel = "cuda_attn_gpu";
      ms.dims = d;
      ms.device = interfaces::WorkStage::Device::gpu;
      ms.precision = FLYX_DT_BF16;
      ms.phase = WorkPhase::prefill;
      ms.cpu_threads = 1;
      ms.fixed_rows = r;
      for (int c : {0, 64, 192, 256}) {
        const double pairs = 0.5 * double(r) * double(2 * c + r + 1);
        const double fl = pairs * 64.0;
        const double t = 0.05 + 1e-6 * fl;
        ms.points.push_back({r, c, c + r, fl, t, t, 3, 0.0});
      }
      insert_measurement_series(st, ms, nullptr);
    }
  };

  // Identical summed dense_ffn_bytes, DIFFERENT weight_storage_block (10 vs 11) and different timings!
  interfaces::LayerDims d_gdn_a{};
  d_gdn_a.hidden = 128;
  d_gdn_a.inter = 256;
  d_gdn_a.recurrent = true;
  d_gdn_a.dense_ffn_bytes = 20000.0;
  d_gdn_a.weight_storage_block = 10;

  interfaces::LayerDims d_gdn_b = d_gdn_a;
  d_gdn_b.weight_storage_block = 11;

  interfaces::LayerDims d_attn{};
  d_attn.hidden = 128;
  d_attn.inter = 256;
  d_attn.n_heads = 4;
  d_attn.n_kv = 2;
  d_attn.head_dim = 32;
  d_attn.dense_ffn_bytes = 20000.0;
  d_attn.weight_storage_block = 12;

  interfaces::LayerDims d_embed{};
  d_embed.hidden = 128;
  d_embed.inter = 1024;
  d_embed.weight_storage_block = 0;

  interfaces::LayerDims d_head{};
  d_head.hidden = 128;
  d_head.inter = 1024;
  d_head.weight_storage_block = 99;

  for (BatchKind bk : {BatchKind::single, BatchKind::fused_decode}) {
    add_row_series("cuda_ffn", d_gdn_a, WorkPhase::prefill, 0.20, 0.010, {1, 2, 4, 8, 32, 64}, bk);
    add_row_series("cuda_ffn", d_gdn_b, WorkPhase::prefill, 0.55, 0.025, {1, 2, 4, 8, 32, 64}, bk);
    add_row_series("cuda_ffn", d_attn, WorkPhase::prefill, 0.30, 0.015, {1, 2, 4, 8, 32, 64}, bk);
    add_attn_series(d_attn, bk);
  }
  add_row_series("prefill_embed_device", d_embed, WorkPhase::prefill, 0.04, 0.001, {1, 2, 4, 8, 32, 64});
  add_row_series("round_embed_device", d_embed, WorkPhase::decode, 0.03, 0.001, {1, 2, 4, 8});
  add_row_series("prefill_head_gemm", d_head, WorkPhase::prefill, 0.80, 0.0, {1});
  add_row_series("round_head_gemm", d_head, WorkPhase::decode, 0.90, 0.05, {1, 2, 4, 8});
  add_row_series("round_dispatch", d_head, WorkPhase::decode, 0.03, 0.0, {1});

  // Layers: 0=embed, 1=gdn_a(block 10), 2=gdn_b(block 11), 3=attn(block 12), 4=head (tied to 0)
  BakedState baked;
  baked.cpu_threads = 1;
  baked.shared_row_buffers = 32;
  baked.split_rules.align = 32;
  baked.residency = {
      {true, 0, 0},    // 0: embed
      {true, 0, 0},    // 1: gdn_a
      {true, 0, 0},    // 2: gdn_b
      {true, 0, 256},  // 3: attn
  };
  LayerStatic ls_emb;
  ls_emb.kind = interfaces::LayerKind::embed;
  ls_emb.direct_weight_access = true;
  LayerStatic ls_gdn;
  ls_gdn.kind = interfaces::LayerKind::transformer;
  LayerStatic ls_attn;
  ls_attn.kind = interfaces::LayerKind::transformer;
  ls_attn.kv_bytes_per_pos = 128.0;
  LayerStatic ls_head;
  ls_head.kind = interfaces::LayerKind::head;
  ls_head.direct_weight_access = true;
  ls_head.shared_residency_layer = 0;  // tied!
  baked.layer_static = {ls_emb, ls_gdn, ls_gdn, ls_attn, ls_head};
  baked.session_kv_layouts = {{0, 0, 0, 256, 0}};
  baked.cached_graph_plans = {make_plan(0, 32), make_plan(0, 64)};

  LayerWorkIntoFn lw_into = [&](int layer, const interfaces::LayerWorkInput& in, interfaces::LayerWork& lw,
                                std::vector<interfaces::WorkStage>*) -> bool {
    lw.layer_index = layer;
    lw.rows = in.shape.rows;
    lw.context_pos = in.shape.context_pos;
    lw.valid = true;
    lw.gpu_attention_pairs = 0.0;
    lw.cpu_attention_pairs = 0.0;
    lw.stages.clear();
    if (in.kind == interfaces::LayerKind::embed) {
      if (in.shape.fused_request_count > 0) return true;
      interfaces::WorkStage s;
      s.stage_id = "embed_device";
      s.kernel = in.shape.decode_round ? "round_embed_device" : "prefill_embed_device";
      s.device = interfaces::WorkStage::Device::gpu;
      s.precision = FLYX_DT_BF16;
      s.work_axis = interfaces::WorkStage::WorkAxis::bytes;
      s.bytes = double(in.shape.rows) * 1e6;
      s.dims = d_embed;
      s.measurement_rows = in.shape.rows;
      lw.stages.push_back(std::move(s));
      return true;
    }
    if (in.kind == interfaces::LayerKind::head) {
      if (in.shape.fused_request_count > 0 || in.shape.logits_rows <= 0) return true;
      interfaces::WorkStage s;
      s.stage_id = "head_gemm";
      s.kernel = in.shape.decode_round ? "round_head_gemm" : "prefill_head_gemm";
      s.device = interfaces::WorkStage::Device::gpu;
      s.precision = FLYX_DT_BF16;
      s.work_axis = interfaces::WorkStage::WorkAxis::bytes;
      s.bytes = double(in.shape.logits_rows) * 1e6;
      s.dims = d_head;
      s.measurement_rows = in.shape.logits_rows;
      lw.stages.push_back(std::move(s));
      if (in.shape.decode_round && in.shape.logits_rows == 1) {
        interfaces::WorkStage d;
        d.stage_id = "dispatch";
        d.kernel = "round_dispatch";
        d.device = interfaces::WorkStage::Device::gpu;
        d.precision = FLYX_DT_BF16;
        d.work_axis = interfaces::WorkStage::WorkAxis::bytes;
        d.bytes = 1e6;
        d.dims = d_head;
        d.measurement_rows = 1;
        d.depends_on = {0};
        lw.stages.push_back(std::move(d));
      }
      return true;
    }
    const interfaces::LayerDims& d = (layer == 1) ? d_gdn_a : (layer == 2 ? d_gdn_b : d_attn);
    interfaces::WorkStage ffn;
    ffn.stage_id = "ffn";
    ffn.kernel = "cuda_ffn";
    ffn.device = interfaces::WorkStage::Device::gpu;
    ffn.precision = FLYX_DT_BF16;
    ffn.work_axis = interfaces::WorkStage::WorkAxis::bytes;
    ffn.bytes = double(in.shape.rows) * 1e6;
    ffn.dims = d;
    lw.stages.push_back(std::move(ffn));
    if (layer == 3) {
      double pairs = 0.0;
      if (in.shape.fused_request_count > 0) {
        for (int i = 0; i < in.shape.fused_request_count; ++i) {
          const auto& rq = in.shape.fused_requests[size_t(i)];
          pairs += 0.5 * double(rq.rows) * double(2 * rq.context_pos + rq.rows + 1);
        }
      } else {
        pairs = 0.5 * double(in.shape.rows) * double(2 * in.shape.context_pos + in.shape.rows + 1);
      }
      lw.gpu_attention_pairs = pairs;
      interfaces::WorkStage attn;
      attn.stage_id = "attn_gpu";
      attn.kernel = "cuda_attn_gpu";
      attn.device = interfaces::WorkStage::Device::gpu;
      attn.precision = FLYX_DT_BF16;
      attn.work_axis = interfaces::WorkStage::WorkAxis::attention_work;
      attn.reads_prior_pass_kv = true;
      attn.flops = pairs * 64.0;
      attn.dims = d_attn;
      attn.depends_on = {0};
      lw.stages.push_back(std::move(attn));
    }
    return true;
  };

  PassPricer single_pricer(baked, st, BatchKind::single, lw_into, 1);
  TimeSource single_ts(st, BatchKind::single);
  MoveCost single_moves(single_ts);
  std::vector<OffloadPlan> cands = {make_plan_for(baked, 0, 32), make_plan_for(baked, 0, 64)};
  PlanDomain dom{BatchKind::single, 256, 256, false};
  dom.plain_mode = true;
  dom.compile_hot_decode = true;

  std::string missing;
  auto pp = PlanPrices::build(dom, cands, single_pricer, single_moves, choose, &missing, "item3_item6");
  check(pp.has_value() && pp->valid, "item3+item6 single build succeeds (" + missing + ")");
  if (!pp) return;

  // All 5 layers MUST be in 5 distinct classes (embed, gdn_a[10], gdn_b[11], attn[12], head).
  check(pp->programs[0].classes.size() == 5,
        "distinct weight_storage_block + embed/head produce 5 classes (got " +
            std::to_string(pp->programs[0].classes.size()) + ")");
  const auto& ltc = pp->programs[0].layer_signature_class;
  check(ltc.size() == 5 && ltc[1] != ltc[2], "gdn_a(block 10) and gdn_b(block 11) never collapse");

  PickScratch sc;
  pp->init_scratch(sc);

  // 1) Decode round (rows=1, ctx=44, decode_round=true): compiled hot decode, 0 allocs, exact parity!
  SplitInput si_dec;
  si_dec.rules = baked.split_rules;
  si_dec.decode_round = true;
  (void)pick_offload_plan(*pp, make_single_key(1), si_dec, sc, {kv_at(44)});  // warmup
  g_heap_alloc_count = 0;
  g_track_heap_allocs = true;
  auto pk_dec = pick_offload_plan(*pp, make_single_key(1), si_dec, sc, {kv_at(44)});
  const size_t dec_allocs = g_heap_alloc_count;
  g_track_heap_allocs = false;
  PassShape ps_dec{44, 1, WorkPhase::decode, 0, {}, true};
  const PricedTime ref_dec = single_pricer.passes_time(cands[0], std::span<const PassShape>(&ps_dec, 1));
  check(pk_dec.plan && sc.picked_compiled, "item3+item6 decode_round hits compiled hot_decode_profile");
  check(near(sc.picked_pass_ms, ref_dec.ms, 1e-12), "item3+item6 compiled decode matches uncached PassPricer");
  check(dec_allocs == 0, "item3+item6 decode performs 0 heap allocs (got " + std::to_string(dec_allocs) + ")");

  // 2) Short prefill (rows=8 <= FLYX_MAX_ROWS, decode_round=false): MUST NOT hit hot_decode_profiles!
  SplitInput si_pre;
  si_pre.rules = baked.split_rules;
  si_pre.isolate_last_pass = true;
  (void)pick_offload_plan(*pp, make_single_key(8), si_pre, sc);  // warmup
  g_heap_alloc_count = 0;
  g_track_heap_allocs = true;
  auto pk_short = pick_offload_plan(*pp, make_single_key(8), si_pre, sc);
  const size_t short_allocs = g_heap_alloc_count;
  g_track_heap_allocs = false;
  PassShape ps_short{0, 8, WorkPhase::prefill, 0, {}, true};
  const PricedTime ref_short = single_pricer.passes_time(cands[0], std::span<const PassShape>(&ps_short, 1));
  check(pk_short.plan && !sc.picked_compiled, "item3+item6 8-row prefill stays plain (does not use decode profile)");
  check(near(sc.picked_pass_ms, ref_short.ms, 1e-12), "item3+item6 8-row prefill matches uncached PassPricer");
  check(short_allocs == 0, "item3+item6 8-row prefill performs 0 heap allocs (got " + std::to_string(short_allocs) + ")");

  // 3) Multi-pass prefill (rows=96, w=32 -> 3 passes: 2 internal emit_head=false + 1 final emit_head=true):
  // Verify inv_slots separates emit_head=false from emit_head=true and matches uncached PassPricer!
  (void)pick_offload_plan(*pp, make_single_key(96), si_pre, sc);  // warmup
  g_heap_alloc_count = 0;
  g_track_heap_allocs = true;
  auto pk_wide = pick_offload_plan(*pp, make_single_key(96), si_pre, sc);
  const size_t wide_allocs = g_heap_alloc_count;
  g_track_heap_allocs = false;
  check(pk_wide.plan != nullptr, "item3+item6 96-row prefill picks plan");
  // Compare candidate 0 (w=32) against uncached 3-pass sum:
  PassShape ps_p0{0, 32, WorkPhase::prefill, 0, {}, false};
  PassShape ps_p1{32, 32, WorkPhase::prefill, 0, {}, false};
  PassShape ps_p2{64, 32, WorkPhase::prefill, 0, {}, true};
  const double ref_w32 = single_pricer.passes_time(cands[0], std::span<const PassShape>(&ps_p0, 1)).ms +
                         single_pricer.passes_time(cands[0], std::span<const PassShape>(&ps_p1, 1)).ms +
                         single_pricer.passes_time(cands[0], std::span<const PassShape>(&ps_p2, 1)).ms;
  check(!sc.evaluated.empty() && near(sc.evaluated[0].pass_ms, ref_w32, 1e-12),
        "item3+item6 3-pass prefill separates emit_head=false/true with 0.00e+00 ms parity (got=" +
            std::to_string(sc.evaluated.empty() ? -1.0 : sc.evaluated[0].pass_ms) + " ref=" + std::to_string(ref_w32) +
            ")");
  check(wide_allocs == 0, "item3+item6 96-row prefill performs 0 heap allocs (got " + std::to_string(wide_allocs) + ")");

  // 4) Fused decode with tied embed/head (layer_count() == residency.size() + 1):
  PassPricer fused_pricer(baked, st, BatchKind::fused_decode, lw_into, 1);
  TimeSource fused_ts(st, BatchKind::fused_decode);
  MoveCost fused_moves(fused_ts);
  std::vector<OffloadPlan> fcands = {make_plan_for(baked, 0, 1), make_plan_for(baked, 0, 2),
                                       make_plan_for(baked, 0, 4)};
  PlanDomain fdom{BatchKind::fused_decode, FLYX_MAX_ROWS, 256, false};
  fdom.plain_mode = false;
  auto pp_f = PlanPrices::build(fdom, fcands, fused_pricer, fused_moves, choose, &missing, "fused_i36");
  check(pp_f.has_value() && pp_f->valid, "item3+item6 fused_decode builds cleanly with tied embed/head (" + missing + ")");
  if (pp_f) {
    PickScratch fsc;
    pp_f->init_scratch(fsc);
    const RequestShape freq[] = {{2, 10}, {2, 11}};
    const SessionKv fused_kv[] = {{10, 20, 0}, {11, 80, 0}};
    const WorkKey fwk = make_work_key(std::span<const RequestShape>(freq, 2));
    (void)pick_offload_plan(*pp_f, fwk, fsc, {fused_kv});
    g_heap_alloc_count = 0;
    g_track_heap_allocs = true;
    auto pk_f = pick_offload_plan(*pp_f, fwk, fsc, {fused_kv});
    const size_t f_allocs = g_heap_alloc_count;
    g_track_heap_allocs = false;
    check(pk_f.plan && fsc.picked_compiled && f_allocs == 0,
          "item3+item6 fused_decode runs compiled with 0 heap allocs");
  }
}

}  // namespace

int main() {
  test_ceil_oscillation_2_vs_3();
  test_own_row_room_refuses_what_the_room_no_longer_holds();
  test_forced_rows_per_pass_filters_before_pruning();
  test_interior_third_critical_path_and_tied_witnesses();
  test_fixed_path_nonlinear_leaf();
  test_context_boundary_tail31_and_charged_moves();
  test_finite_slot_vertical_and_cross_group_release();
  test_plain_whole_group_and_sampled_never_certified();
  test_missing_non_anchor_tail();
  test_two_rule_non_extrapolation();
  test_fused_refusals_zero_alloc_merge_and_joins();
  test_item6_classes_hot_decode_fused_dedup_and_zero_alloc();
  test_item3_item6_mixed_storage_and_pass_layers();

  std::cout << "plan_prices_test: " << g_checks << " checks, " << g_fails << " failures\n";
  return g_fails == 0 ? 0 : 1;
}
