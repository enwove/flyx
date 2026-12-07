// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Section 5 R5 & Section 12 acceptance tests for PlanPrices, SplitInput, and
// pick_offload_plan. Includes an independent exhaustive reference comparator
// checking both the winning choice and every candidate's exact price across
// all mandatory Section 12 cases.
#include "core/plan/plan_prices.h"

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
bool g_track_allocs = false;
size_t g_alloc_count = 0;
}  // namespace

void* operator new(std::size_t sz) {
  if (g_track_allocs) ++g_alloc_count;
  void* p = std::malloc(sz == 0 ? 1 : sz);
  if (!p) throw std::bad_alloc();
  return p;
}
void* operator new[](std::size_t sz) { return ::operator new(sz); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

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
  OffloadPlan p;
  p.experts_per_layer = experts;
  p.rows_per_pass = width;
  p.cold_path = cold;
  p.order = order;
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
struct ExhaustiveResult {
  int winner_idx = -1;
  double winner_ms = 0.0;
  bool any_feasible_unpriced = false;
  std::vector<double> cand_ms;
  std::vector<bool> cand_ok;
};

ExhaustiveResult exhaustive_reference_pick(
    const BakedState& baked, const std::vector<OffloadPlan>& plans, const WorkKey& key,
    const SplitInput& split_in, const PassPricer& pricer, const MoveCost& moves) {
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
      passes.push_back(p);
    } else {
      int pos = int(key.context_length);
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
                               const MoveCost& moves, const std::string& label) {
  PickScratch sc;
  prices.init_scratch(sc);
  const PickedPlan got = pick_offload_plan(prices, key, split_in, sc);
  const ExhaustiveResult ref = exhaustive_reference_pick(prices.baked, plans, key, split_in, pricer, moves);
  if (ref.winner_idx < 0) {
    check(got.plan == nullptr, label + ": expected refusal when exhaustive has no winner");
    return;
  }
  check(got.plan != nullptr && got.no_plan == NoPlanReason::none, label + ": expected valid pick");
  if (!got.plan) return;
  check(*got.plan == plans[size_t(ref.winner_idx)],
        label + ": winner matches exhaustive (got w=" + std::to_string(got.plan->rows_per_pass) +
            " exp=" + std::to_string(got.plan->experts_per_layer) +
            " vs ref w=" + std::to_string(plans[size_t(ref.winner_idx)].rows_per_pass) +
            " exp=" + std::to_string(plans[size_t(ref.winner_idx)].experts_per_layer) + ")");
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
    const PickedPlan p = pick_offload_plan(*prices, make_single_key(r, 0), si, sc);
    check(p.plan != nullptr && p.plan->rows_per_pass == expected_w,
          "2*ceil(r/2) vs 3*ceil(r/3) at r=" + std::to_string(r) + " expects w=" + std::to_string(expected_w));
    verify_matches_exhaustive(*prices, plans, make_single_key(r, 0), si, pricer, moves,
                              "ceil-2v3-r" + std::to_string(r));
  }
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
      const PickedPlan pick = pick_offload_plan(*prices, make_single_key(1, p), si, sc);
      const double want = std::max({342.0 - double(p), 241.0, 101.0 + double(p)});
      check(pick.plan != nullptr && near(sc.picked_total_ms, want, 1e-5),
            "third-crit p=" + std::to_string(p) + " got=" + std::to_string(sc.picked_total_ms) +
                " want=" + std::to_string(want));
      verify_matches_exhaustive(*prices, plans, make_single_key(1, p), si, pricer, moves,
                                "third-crit-p" + std::to_string(p));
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
        verify_matches_exhaustive(*p02, plans, make_single_key(1, p), si, pr02, mv02,
                                  "third-02-p" + std::to_string(p));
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
        verify_matches_exhaustive(*ptie, plans, make_single_key(1, p), si, pr_tie, mv_tie,
                                  "tied-p" + std::to_string(p));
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
      verify_matches_exhaustive(*prices, plans, make_single_key(r, c), si, pricer, moves,
                                "nl-c" + std::to_string(c) + "-r" + std::to_string(r));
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
    const PickedPlan pk = pick_offload_plan(*prices, make_single_key(1, 0), si, sc);
    check(pk.plan != nullptr && pk.plan->experts_per_layer == 8, "decode never moves when round-trip exceeds saving");
    verify_matches_exhaustive(*prices, plans, make_single_key(1, 0), si, pricer, moves, "decode-r1");
  }
  // 31-row tail (r = 63 = 32 + 31, r = 95 = 64 + 31) and context-boundary crossings around c = 40..70!
  for (int c : {0, 40, 48, 63, 64}) {
    for (int r : {31, 63, 95, 255}) {
      if (c + r > 320) continue;
      verify_matches_exhaustive(*prices, plans, make_single_key(r, c), si, pricer, moves,
                                "ctx-c" + std::to_string(c) + "-r" + std::to_string(r));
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
      make_plan(0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass),
      make_plan(0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::layer_by_layer),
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
  verify_matches_exhaustive(*prices, plans, make_single_key(24, 0), no_cuts, pricer, moves, "vertical-single-group");

  const int cuts_arr[1] = {16};
  SplitInput with_cut;
  with_cut.rules = baked.split_rules;
  with_cut.cuts = std::span<const int>(cuts_arr, 1);
  verify_matches_exhaustive(*prices, plans, make_single_key(24, 0), with_cut, pricer, moves, "vertical-cross-group-cut");

  // Confirm cross-group cut actually costs more for layer_by_layer than single-group (held upload charged per group!).
  PickScratch sc1, sc2;
  prices->init_scratch(sc1);
  prices->init_scratch(sc2);
  (void)pick_offload_plan(*prices, make_single_key(24, 0), no_cuts, sc1);
  (void)pick_offload_plan(*prices, make_single_key(24, 0), with_cut, sc2);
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
    const PickedPlan pp1 = pick_offload_plan(*plain_prices, make_single_key(24, 0), no_cuts, psc1);
    const PickedPlan pp2 = pick_offload_plan(*plain_prices, make_single_key(24, 0), with_cut, psc2);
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
        make_plan(0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass),
        make_plan(0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::layer_by_layer),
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
      const PickedPlan pk1 = pick_offload_plan(*prices, make_single_key(24, 0), no_cuts, sc1);
      const PickedPlan pk2 = pick_offload_plan(*prices, make_single_key(24, 0), with_cut, sc2);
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
        make_plan(0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass),
        make_plan(0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::layer_by_layer),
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
      const PickedPlan pk = pick_offload_plan(*p_pbp, make_single_key(160, 0), sc);  // 20 passes > 16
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
      const PickedPlan pk = pick_offload_plan(*p_lbl, make_single_key(288, 0), si, sc);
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
    const PickedPlan p = pick_offload_plan(*prices, make_single_key(8, 0), si, sc);
    check(p.plan != nullptr && p.plan->rows_per_pass == 8 && p.optimality == OptimalityStatus::certified_minimum,
          "r=8 has all candidates priceable -> certified_minimum");
    verify_matches_exhaustive(*prices, plans, make_single_key(8, 0), si, pricer, moves, "tail-r8");
  }
  // At r=15 (= 8 + 7): w=8's 7-row tail falls below first healthy point (8.0) -> refuses ->
  // w=1 picked with OptimalityStatus::cheapest_priceable!
  {
    PickScratch sc;
    prices->init_scratch(sc);
    const PickedPlan p = pick_offload_plan(*prices, make_single_key(15, 0), si, sc);
    check(p.plan != nullptr && p.plan->rows_per_pass == 1 && p.optimality == OptimalityStatus::cheapest_priceable,
          "r=15 missing 7-row tail -> w=1 picked as cheapest_priceable (not certified_minimum)");
    verify_matches_exhaustive(*prices, plans, make_single_key(15, 0), si, pricer, moves, "tail-r15");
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
        const WorkKey wk = make_single_key(r, c);
        split_passes_compressed_into(wk, 32, si, cs);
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
      (void)pick_offload_plan(*prices, make_single_key(1, 0), sc);
      (void)pick_offload_plan(*prices, make_single_key(64, 0), sc);
      const size_t before_bytes = sc.allocated_bytes();
      for (int i = 0; i < 100; ++i) {
        const auto pk1 = pick_offload_plan(*prices, make_single_key(1, i % 60), sc);
        const auto pk2 = pick_offload_plan(*prices, make_single_key(48, 0), sc);
        check(pk1.plan != nullptr && pk2.plan != nullptr, "steady lookup succeeds");
      }
      check(sc.allocated_bytes() == before_bytes, "zero allocation during steady-state lookups");

      // Refusals: wrong_batch_kind, rows_out_of_range, context_out_of_range, no_table.
      RequestShape rq{0, 1, 0};
      check(pick_offload_plan(*prices, make_work_key(std::span<const RequestShape>(&rq, 1)), sc).no_plan ==
                NoPlanReason::wrong_batch_kind,
            "wrong_batch_kind refuses");
      check(pick_offload_plan(*prices, make_single_key(65, 0), sc).no_plan == NoPlanReason::rows_out_of_range,
            "rows_out_of_range refuses");
      check(pick_offload_plan(*prices, make_single_key(1, 128), sc).no_plan == NoPlanReason::context_out_of_range,
            "context_out_of_range refuses");
      PlanPrices empty_prices;
      check(pick_offload_plan(empty_prices, make_single_key(1, 0), sc).no_plan == NoPlanReason::no_table,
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
      const RequestShape r13[2] = {{0, 1, 0}, {0, 3, 1}};
      const RequestShape r22[2] = {{0, 2, 0}, {0, 2, 1}};
      const RequestShape c04[2] = {{0, 2, 0}, {4, 2, 1}};
      const RequestShape c22[2] = {{2, 2, 0}, {2, 2, 1}};
      check(pick_offload_plan(*prices, make_work_key(std::span<const RequestShape>(r13, 2)), sc1).plan != nullptr,
            "fused 1+3 succeeds");
      check(pick_offload_plan(*prices, make_work_key(std::span<const RequestShape>(r22, 2)), sc2).plan != nullptr,
            "fused 2+2 succeeds");
      check(!near(sc1.picked_total_ms, sc2.picked_total_ms, 1e-6), "fused 1+3 and 2+2 price differently");
      check(pick_offload_plan(*prices, make_work_key(std::span<const RequestShape>(c04, 2)), sc3).plan != nullptr,
            "fused [0,4] succeeds");
      check(pick_offload_plan(*prices, make_work_key(std::span<const RequestShape>(c22, 2)), sc4).plan != nullptr,
            "fused [2,2] succeeds");
      check(!near(sc3.picked_total_ms, sc4.picked_total_ms, 1e-6),
            "fused [0,4] and [2,2] with host KV at 2 price differently");
      const RequestShape wide[2] = {{0, 10, 0}, {0, 10, 1}};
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

// Non-affine QSA (BytesCountedBy::estimate + concurrent_ram_profiles) at ctx_max = 32784:
// MUST compile full-width residue prefix sums (P_w(p+w) = P_w(p) + F(p,w)) and
// hot u=1 scalar profile quickly with 0 timeouts, 0 fallback to 32768-pass direct DAG,
// and exact equality against independent PassPricer pass-by-pass replay!
void test_qsa_32k_residue_prefix_with_concurrent_ram() {
  constexpr int kCtxMax = 32784;
  BakedState baked;
  baked.cpu_threads = 8;
  baked.residency = {{true, 0, kCtxMax}, {true, 0, kCtxMax}};
  baked.layer_static = {{0, 0, 1024.0}, {16, 2, 1024.0}};
  baked.shared_row_buffers = 1024;
  baked.cached_graph_plans = {
      make_plan(0, 1, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::pass_by_pass),
      make_plan(0, 8, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::pass_by_pass),
      make_plan(0, 1024, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::pass_by_pass),
  };

  SpeedTable st;
  add_fixed_costs(st);
  // Real-style ABI 91 concurrent RAM profile on host: forces schedule_probe_single_pass_affine
  // to set self_contained = false & affine_eligible = false.
  {
    ConcurrentRamProfile crp;
    crp.cpu_threads = 8;
    crp.memory_class = HostMemoryClass::pinned;
    crp.sample_count = 2;
    crp.cpu_solo_bytes_per_ms = 1e8;
    crp.dma_h2d_solo_bytes_per_ms = 5e7;
    crp.dma_d2h_solo_bytes_per_ms = 5e7;
    crp.concurrent_cpu_bytes_per_ms = 2.8e8;
    crp.concurrent_dma_h2d_bytes_per_ms = 5e7;
    crp.concurrent_dma_d2h_bytes_per_ms = 5e7;
    crp.concurrent_h2d_with_d2h_bytes_per_ms = 5e7;
    crp.concurrent_d2h_with_h2d_bytes_per_ms = 5e7;
    st.concurrent_ram_profiles.push_back(crp);
  }
  interfaces::LayerDims gdn_dims;
  gdn_dims.hidden = 64;
  gdn_dims.recurrent = true;
  interfaces::LayerDims qsa_dims;
  qsa_dims.hidden = 64;
  qsa_dims.n_heads = 4;
  qsa_dims.head_dim = 16;
  qsa_dims.qsa_sink = 64;
  qsa_dims.qsa_keep = 31;
  qsa_dims.qsa_group = 64;  // qsa_cap = 64 + 31*64 = 2048

  add_linear_gpu_series(st, "gdn_op", gdn_dims, BatchKind::single, 1e-3, 1.0, 1e9, 0.5);
  add_linear_gpu_series(st, "qsa_op", qsa_dims, BatchKind::single, 1e-4, 1.0, 1e9, 0.2);
  {
    MeasurementSeries cpu_s;
    cpu_s.varies = MeasurementSeries::Varies::rows;
    cpu_s.batch = BatchKind::single;
    cpu_s.device = interfaces::WorkStage::Device::cpu;
    cpu_s.precision = FLYX_DT_BF16;
    cpu_s.kernel = "cpu_moe";
    cpu_s.dims = qsa_dims;
    cpu_s.cpu_threads = 8;
    cpu_s.context_independent = true;
    cpu_s.points = {make_pt(1e4, 0.5, 0.5, 2, 1), make_pt(1e9, 50.0, 50.0, 2, 1024)};
    insert_measurement_series(st, cpu_s, nullptr);
  }

  LayerWorkFn lw_qsa = [gdn_dims, qsa_dims](int layer, const interfaces::LayerWorkInput& in)
      -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork lw;
    lw.layer_index = layer;
    const int p = in.shape.context_pos;
    const int r = in.shape.rows;
    if (layer == 0) {
      interfaces::WorkStage s{"gdn", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "gdn_op", 0,
                              double(r) * 100.0};
      s.dims = gdn_dims;
      lw.stages = {s};
    } else {
      const int eff_p = std::min(p, 2048);
      interfaces::WorkStage q{"qsa", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "qsa_op", 0,
                              double(r) * (100.0 + double(eff_p))};
      q.dims = qsa_dims;
      interfaces::WorkStage c{"moe_cpu", interfaces::WorkStage::Device::cpu, FLYX_DT_BF16, "cpu_moe",
                              double(r) * 1e5, double(r) * 1e5};
      c.dims = qsa_dims;
      c.depends_on = {0};
      lw.stages = {q, c};
      // Emulate QSA BytesCountedBy::estimate tagging on initial query (cleared when
      // PassPricer re-queries with measured_gpu_pcie_kv_positions bound).
      if (!in.placement.measured_gpu_pcie_kv_positions && p < 2048) {
        lw.access_pattern_counted_by = interfaces::BytesCountedBy::estimate;
      }
    }
    lw.valid = true;
    return lw;
  };

  PassPricer pricer(baked, st, BatchKind::single, lw_qsa);
  MoveCost moves(pricer.time_source());
  PlanDomain dom{BatchKind::single, 32768, kCtxMax, false};
  std::string missing;
  auto prices = PlanPrices::build(dom, baked.cached_graph_plans, pricer, moves, choose, &missing, "qsa-32k");
  check(prices.has_value(), "non-affine QSA ctx_max=32784 builds (" + missing + ")");
  if (!prices) return;
  check(prices->programs.size() == 1 && prices->programs[0].is_fenced_scalar,
        "QSA pass_by_pass with concurrent_ram stays fenced_scalar");
  const auto& hp1 = prices->programs[0].hot_decode_profiles[1];
  check(hp1.valid && hp1.form == RunForm::residue_prefix && hp1.max_p == kCtxMax - 1 &&
            hp1.prefix.prefix_ms.size() == size_t(kCtxMax),
        "u=1 hot profile builds full ctx_max=32784 residue_prefix table");
  const auto* wp1024 = prices->programs[0].find_width_profile(1024);
  check(wp1024 != nullptr && wp1024->valid && wp1024->form == RunForm::residue_prefix &&
            wp1024->max_p == kCtxMax - 1024,
        "w=1024 full-width profile builds full ctx_max=32784 residue_prefix table");

  // Verify exact parity against direct single-pass PassPricer replay across key points & runs.
  PickScratch sc;
  prices->init_scratch(sc);
  for (int c : {0, 100, 2047, 2048, 4096, 16384, 32768}) {
    for (int r : {1, 8, 128, 2048, 8192}) {
      if (c + r > kCtxMax) continue;
      const PickedPlan pk = pick_offload_plan(*prices, make_single_key(r, c), sc);
      check(pk.plan != nullptr, "QSA 32K pick succeeds at c=" + std::to_string(c) + " r=" + std::to_string(r));
      if (!pk.plan) continue;
      // Independent pass-by-pass replay for winning candidate:
      SplitInput si{baked.split_rules, {}, false};
      CompressedSplit cs;
      split_passes_compressed_into(make_single_key(r, c), pk.plan->rows_per_pass, si, cs);
      PassPricerScratch ref_psc;
      double ref_ms = 0.0;
      for (const auto& run : cs.runs) {
        for (int k = 0; k < run.count; ++k) {
          PassShape ps{run.start_context + k * run.width, run.width, run.phase, run.group_id, {}};
          const PricedTime pt = pricer.passes_time(*pk.plan, std::span<const PassShape>(&ps, 1), nullptr, nullptr,
                                                   &ref_psc);
          ref_ms += pt.ms;
        }
      }
      check(near(sc.picked_pass_ms, ref_ms, 1e-8),
            "QSA 32K residue_prefix matches exact pass replay at c=" + std::to_string(c) + " r=" + std::to_string(r));
    }
  }
}

// Parity between plain and compiled modes on a stay + loan QuotedCandidate set,
// plus non-empty ev.missing propagation in plain, compiled residue_prefix,
// and compiled coupled_floor paths.
void test_plain_compiled_stay_loan_and_missing_parity() {
  // Part A: Stay + Loan QuotedCandidate parity between plain_mode=true and plain_mode=false.
  {
    BakedState baked;
    baked.cpu_threads = 8;
    baked.residency = {{false, 4, 256}};
    baked.layer_static = {{8, 2, 1024.0}};
    baked.shared_row_buffers = 8;
    const OffloadPlan stay_1 = make_plan(4, 1, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::pass_by_pass);
    const OffloadPlan stay_8 = make_plan(4, 8, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::pass_by_pass);
    const OffloadPlan loan_64_pbp =
        make_plan(2, 64, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass);
    const OffloadPlan loan_64_lbl =
        make_plan(2, 64, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::layer_by_layer);
    baked.cached_graph_plans = {stay_1, stay_8, loan_64_pbp, loan_64_lbl};

    auto make_qc = [&](const OffloadPlan& p, const std::string& cid, bool is_loan, const OffloadPlan* ret_plan) {
      QuotedCandidate qc;
      qc.plan = p;
      qc.fits = true;
      qc.candidate_id = cid;
      qc.quote_id = "q_" + cid;
      qc.quote_version = 1;
      qc.outward_quote = QuoteRef{cid, "q_" + cid, 1};
      qc.evict_bytes = is_loan ? (2ULL << 20) : 0;
      qc.reload_bytes = is_loan ? 0 : 0;
      if (is_loan && ret_plan) {
        qc.return_plan = *ret_plan;
        qc.return_fence_bytes = 2ULL << 20;
        qc.return_evict_bytes = 0;
        qc.return_reload_bytes = 2ULL << 20;
        qc.return_quote = QuoteRef{"stay_8", "q_ret_" + cid, 1};
      } else {
        qc.return_evict_bytes = 0;
        qc.return_reload_bytes = 0;
      }
      LayerTrafficOverlay ov;
      ov.layer = 0;
      ov.resident_experts = p.experts_per_layer;
      ov.weight_upload_bytes = is_loan ? 1e6 : 0.0;
      qc.layer_overlays.push_back(ov);
      return qc;
    };

    const std::vector<QuotedCandidate> quoted = {
        make_qc(stay_1, "stay_1", false, nullptr),
        make_qc(stay_8, "stay_8", false, nullptr),
        make_qc(loan_64_pbp, "loan_64_pbp", true, &stay_8),
        make_qc(loan_64_lbl, "loan_64_lbl", true, &stay_8),
    };

    SpeedTable st;
    add_fixed_costs(st);
    {
      ConcurrentRamProfile crp;
      crp.cpu_threads = 8;
      crp.memory_class = HostMemoryClass::pinned;
      crp.sample_count = 2;
      crp.cpu_solo_bytes_per_ms = 1e8;
      crp.dma_h2d_solo_bytes_per_ms = 5e7;
      crp.dma_d2h_solo_bytes_per_ms = 5e7;
      crp.concurrent_cpu_bytes_per_ms = 2.8e8;
      crp.concurrent_dma_h2d_bytes_per_ms = 5e7;
      crp.concurrent_dma_d2h_bytes_per_ms = 5e7;
      crp.concurrent_h2d_with_d2h_bytes_per_ms = 5e7;
      crp.concurrent_d2h_with_h2d_bytes_per_ms = 5e7;
      st.concurrent_ram_profiles.push_back(crp);
    }
    interfaces::LayerDims dims;
    dims.hidden = 64;
    add_linear_gpu_series(st, "op_gpu", dims, BatchKind::single, 0.05, 1.0, 1e6);
    {
      MeasurementSeries cpu_s;
      cpu_s.varies = MeasurementSeries::Varies::rows;
      cpu_s.batch = BatchKind::single;
      cpu_s.device = interfaces::WorkStage::Device::cpu;
      cpu_s.precision = FLYX_DT_BF16;
      cpu_s.kernel = "op_cpu";
      cpu_s.dims = dims;
      cpu_s.cpu_threads = 8;
      cpu_s.context_independent = true;
      cpu_s.points = {make_pt(1.0, 0.2, 0.2, 2, 1), make_pt(1e6, 200.0, 200.0, 2, 128)};
      insert_measurement_series(st, cpu_s, nullptr);
    }

    LayerWorkFn lw_fn = [dims](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork lw;
      lw.layer_index = layer;
      const double cold_frac = double(in.placement.cold_expert_indices.size()) / 8.0;
      interfaces::WorkStage g{"gpu", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "op_gpu", 0,
                              double(in.shape.rows) * 10.0 + 0.01 * double(in.shape.context_pos)};
      g.dims = dims;
      interfaces::WorkStage c{"cpu", interfaces::WorkStage::Device::cpu, FLYX_DT_BF16, "op_cpu",
                              double(in.shape.rows) * (1.0 + cold_frac), double(in.shape.rows) * (1.0 + cold_frac)};
      c.dims = dims;
      c.depends_on = {0};
      lw.stages = {g, c};
      lw.valid = true;
      return lw;
    };

    PassPricer pricer(baked, st, BatchKind::single, lw_fn);
    MoveCost moves(pricer.time_source());
    PlanDomain dom_plain{BatchKind::single, 256, 256, false, false, /*plain_mode=*/true};
    PlanDomain dom_comp{BatchKind::single, 256, 256, false, false, /*plain_mode=*/false};
    std::string miss_p, miss_c;
    auto pp = PlanPrices::build(dom_plain, quoted, pricer, moves, choose, &miss_p, "stay-loan-plain");
    auto pc = PlanPrices::build(dom_comp, quoted, pricer, moves, choose, &miss_c, "stay-loan-comp");
    check(pp.has_value() && pc.has_value(), "stay+loan builds in both plain (" + miss_p + ") and compiled (" + miss_c + ")");
    if (pp && pc) {
      check(pp->seams.prices == std::string("plain_plan_prices") &&
                pc->seams.prices == std::string(PlanPrices::implementation_name()),
            "seam implementation names reflect plain vs compiled");
      PickScratch sp, sc;
      pp->init_scratch(sp);
      pc->init_scratch(sc);
      for (const auto& [r, c] : std::vector<std::pair<int, int>>{{1, 0}, {1, 64}, {8, 32}, {64, 0}, {128, 0}}) {
        const WorkKey wk = make_single_key(r, c);
        const PickedPlan rp = pick_offload_plan(*pp, wk, sp);
        const PickedPlan rc = pick_offload_plan(*pc, wk, sc);
        check(rp.plan != nullptr && rc.plan != nullptr && *rp.plan == *rc.plan,
              "stay+loan plain vs compiled pick parity at r=" + std::to_string(r) + " c=" + std::to_string(c));
        check(near(sp.picked_total_ms, sc.picked_total_ms, 1e-8),
              "stay+loan plain vs compiled price parity at r=" + std::to_string(r) + " c=" + std::to_string(c));
        check((rp.outward_quote != nullptr) == (rc.outward_quote != nullptr) &&
                  (rp.return_quote != nullptr) == (rc.return_quote != nullptr) &&
                  rp.return_fence_bytes == rc.return_fence_bytes,
              "stay+loan quotes and return_fence_bytes preserved identically");
      }
    }
  }

  // Part B: ev.missing propagation in BOTH plain and compiled modes (including residue_prefix
  // all_unpriceable and coupled_floor floor_st < 0).
  {
    BakedState baked;
    baked.cpu_threads = 8;
    baked.residency = {{true, 0, 128}};
    baked.layer_static = {{0, 0, 1024.0}};
    baked.shared_row_buffers = 8;
    const OffloadPlan ok_plan = make_plan(0, 1, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::pass_by_pass);
    const OffloadPlan bad_pbp = make_plan(0, 8, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::pass_by_pass);
    const OffloadPlan bad_lbl =
        make_plan(0, 8, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::layer_by_layer);
    baked.cached_graph_plans = {ok_plan, bad_pbp, bad_lbl};

    SpeedTable st;
    add_fixed_costs(st);
    interfaces::LayerDims dims;
    dims.hidden = 64;
    add_linear_gpu_series(st, "ok_k", dims, BatchKind::single, 1.0, 1.0, 1e6);
    {
      MeasurementSeries cpu_s;
      cpu_s.varies = MeasurementSeries::Varies::rows;
      cpu_s.batch = BatchKind::single;
      cpu_s.device = interfaces::WorkStage::Device::cpu;
      cpu_s.precision = FLYX_DT_BF16;
      cpu_s.kernel = "ok_cpu";
      cpu_s.dims = dims;
      cpu_s.cpu_threads = 8;
      cpu_s.context_independent = true;
      cpu_s.points = {make_pt(1.0, 1.0, 1.0, 2, 1), make_pt(1e6, 100.0, 100.0, 2, 128)};
      insert_measurement_series(st, cpu_s, nullptr);
    }
    // Note: "missing_k" is intentionally NOT in SpeedTable, AND we add concurrent_ram_profiles
    // so bad_pbp compiles to residue_prefix (all_unpriceable) and bad_lbl compiles to coupled_floor!
    {
      ConcurrentRamProfile crp;
      crp.cpu_threads = 8;
      crp.memory_class = HostMemoryClass::pinned;
      crp.sample_count = 2;
      crp.cpu_solo_bytes_per_ms = 1e8;
      crp.dma_h2d_solo_bytes_per_ms = 5e7;
      crp.dma_d2h_solo_bytes_per_ms = 5e7;
      crp.concurrent_cpu_bytes_per_ms = 2.8e8;
      crp.concurrent_dma_h2d_bytes_per_ms = 5e7;
      crp.concurrent_dma_d2h_bytes_per_ms = 5e7;
      crp.concurrent_h2d_with_d2h_bytes_per_ms = 5e7;
      crp.concurrent_d2h_with_h2d_bytes_per_ms = 5e7;
      st.concurrent_ram_profiles.push_back(crp);
    }

    LayerWorkFn lw_fn = [dims](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork lw;
      lw.layer_index = layer;
      const std::string kname = (in.shape.rows_per_pass == 1) ? "ok_k" : "missing_k";
      interfaces::WorkStage g{"g", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, kname, 0,
                              double(in.shape.rows) + 0.01 * double(in.shape.context_pos)};
      g.dims = dims;
      interfaces::WorkStage c{"c", interfaces::WorkStage::Device::cpu, FLYX_DT_BF16, "ok_cpu", double(in.shape.rows),
                              double(in.shape.rows)};
      c.dims = dims;
      c.depends_on = {0};
      lw.stages = {g, c};
      if (!in.placement.measured_gpu_pcie_kv_positions) {
        lw.access_pattern_counted_by = interfaces::BytesCountedBy::estimate;
      }
      lw.valid = true;
      return lw;
    };

    PassPricer pricer(baked, st, BatchKind::single, lw_fn);
    MoveCost moves(pricer.time_source());
    PlanDomain dom_plain{BatchKind::single, 64, 128, false, false, /*plain_mode=*/true};
    PlanDomain dom_comp{BatchKind::single, 64, 128, false, false, /*plain_mode=*/false};
    std::string miss_p, miss_c;
    auto pp = PlanPrices::build(dom_plain, baked.cached_graph_plans, pricer, moves, choose, &miss_p, "miss-plain");
    auto pc = PlanPrices::build(dom_comp, baked.cached_graph_plans, pricer, moves, choose, &miss_c, "miss-comp");
    check(pp.has_value() && pc.has_value(), "missing-scope parity fixture builds");
    if (pp && pc) {
      PickScratch sp, sc;
      pp->init_scratch(sp);
      pc->init_scratch(sc);
      const PickedPlan rp = pick_offload_plan(*pp, make_single_key(16, 0), sp);
      const PickedPlan rc = pick_offload_plan(*pc, make_single_key(16, 0), sc);
      check(rp.plan != nullptr && rc.plan != nullptr && rp.plan->rows_per_pass == 1 && rc.plan->rows_per_pass == 1,
            "both plain and compiled fall back to priceable w=1");
      check(rp.optimality == OptimalityStatus::cheapest_priceable &&
                rc.optimality == OptimalityStatus::cheapest_priceable,
            "both report cheapest_priceable when bad_pbp/bad_lbl unpriceable");
      check(sp.evaluated.size() == 3 && sc.evaluated.size() == 3, "all 3 candidates evaluated");
      if (sp.evaluated.size() == 3 && sc.evaluated.size() == 3) {
        check(sp.evaluated[1].feasible_unpriced && !sp.evaluated[1].missing.empty(),
              "plain sets non-empty ev.missing for bad_pbp");
        check(sp.evaluated[2].feasible_unpriced && !sp.evaluated[2].missing.empty(),
              "plain sets non-empty ev.missing for bad_lbl");
        check(sc.evaluated[1].feasible_unpriced && !sc.evaluated[1].missing.empty(),
              "compiled residue_prefix(all_unpriceable) sets non-empty ev.missing for bad_pbp");
        check(sc.evaluated[2].feasible_unpriced && !sc.evaluated[2].missing.empty(),
              "compiled coupled_floor sets non-empty ev.missing for bad_lbl");
      }
    }
  }
}

// Blocking 1 regression:
// - 3-layer 2-slot 3-pass 66 ms vs 186 ms fixture with LayerWorkIntoFn (scalar_experts vs expert_rows)
//   must NOT compute a 2,250 ms per-expert floor and prune the 66 ms compiled winner.
// - Insufficient floor coverage (e.g. head_last_only unmeasured at early passes) must fall through
//   cleanly to whole-group replay (never refuse at coupled_floor check).
// - Canonical-ID tie-breaking preserves smaller canonical ID across phases and floor ties.
void test_coupled_floor_scalar_parity_fallthrough_and_ties() {
  // Part A: 3-layer 2-slot 3-pass 66 ms vs 186 ms in COMPILED mode with LayerWorkIntoFn.
  {
    BakedState baked;
    baked.cpu_threads = 8;
    baked.residency = {{false, 4, 128}, {false, 4, 128}, {false, 4, 128}};
    baked.layer_static = {{8, 2, 1024.0}, {8, 2, 1024.0}, {8, 2, 1024.0}};
    baked.shared_row_buffers = 8;
    const OffloadPlan pbp_plan =
        make_plan(4, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass);
    const OffloadPlan lbl_plan =
        make_plan(4, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::layer_by_layer);
    baked.cached_graph_plans = {pbp_plan, lbl_plan};

    SpeedTable st;
    add_fixed_costs(st);
    interfaces::LayerDims dims;
    dims.hidden = 64;
    add_linear_gpu_series(st, "blk_gpu", dims, BatchKind::single, 1.0, 0.5, 1e6);

    // LayerWorkIntoFn: formal PassPricer passes_time sets in.scalar_experts, while
    // build_single_pass_work passes in.expert_rows (which gives huge per-expert work).
    // With scalar_experts: compute on layer 2 = 2.0 ms/pass -> LBL = 60 + 6 = 66 ms, PBP = 3*(60+2) = 186 ms.
    // With expert_rows (bug): compute = 750.0 ms/pass -> floor = 2250 ms -> prunes LBL!
    LayerWorkIntoFn lw_into = [dims](int layer, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                                     std::vector<interfaces::WorkStage>* pool) -> bool {
      out.layer_index = layer;
      out.stages.clear();
      auto make_st = [&]() -> interfaces::WorkStage {
        if (pool && !pool->empty()) {
          auto s = std::move(pool->back());
          pool->pop_back();
          s.depends_on.clear();
          s.cpu_items.clear();
          return s;
        }
        return interfaces::WorkStage{};
      };
      interfaces::WorkStage up = make_st();
      up.stage_id = "weight_upload";
      up.device = interfaces::WorkStage::Device::pcie_h2d;
      up.precision = FLYX_DT_BF16;
      up.kernel.clear();
      up.pinned_host = true;
      up.bytes = 20'000'000.0;  // 20 ms * 3 layers = 60 ms
      up.flops = 0.0;
      up.is_weight_upload_group = true;
      up.waits_for_weight_buffer = true;
      up.releases_weight_buffer = (layer != 2);
      up.is_head_last_only = false;
      up.weight_buffer_slot = layer % 2;
      up.dims = dims;
      out.stages.push_back(std::move(up));

      if (layer == 2) {
        interfaces::WorkStage comp = make_st();
        comp.stage_id = "compute";
        comp.device = interfaces::WorkStage::Device::gpu;
        comp.precision = FLYX_DT_BF16;
        comp.kernel = "blk_gpu";
        comp.pinned_host = false;
        comp.bytes = 0.0;
        // Scalar path gives 2.0 ms/pass; per-expert path gives 750.0 ms/pass!
        comp.flops = in.scalar_experts.has_value() ? 2.0 : 750.0;
        comp.is_weight_upload_group = false;
        comp.waits_for_weight_buffer = false;
        comp.releases_weight_buffer = true;
        comp.is_head_last_only = false;
        comp.weight_buffer_slot = layer % 2;
        comp.depends_on = {0};
        comp.dims = dims;
        out.stages.push_back(std::move(comp));
      }
      out.valid = true;
      return true;
    };

    PassPricer pricer(baked, st, BatchKind::single, lw_into, /*buffer_count=*/2);
    MoveCost moves(pricer.time_source());
    PlanDomain dom_comp{BatchKind::single, 32, 128, false, false, /*plain_mode=*/false};
    PlanDomain dom_plain{BatchKind::single, 32, 128, false, false, /*plain_mode=*/true};
    std::string miss_c, miss_p;
    auto pc = PlanPrices::build(dom_comp, baked.cached_graph_plans, pricer, moves, choose, &miss_c, "lbl-66-comp");
    auto pp = PlanPrices::build(dom_plain, baked.cached_graph_plans, pricer, moves, choose, &miss_p, "lbl-66-plain");
    check(pc.has_value() && pp.has_value(),
          "66/186 scalar_experts fixture builds (comp=" + miss_c + ", plain=" + miss_p + ")");
    if (pc && pp) {
      PickScratch sc_c, sc_p;
      pc->init_scratch(sc_c);
      pp->init_scratch(sc_p);
      const PickedPlan pk_c = pick_offload_plan(*pc, make_single_key(24, 0), sc_c);
      const PickedPlan pk_p = pick_offload_plan(*pp, make_single_key(24, 0), sc_p);
      check(pk_c.plan != nullptr && pk_c.plan->order == interfaces::PrefillOrder::layer_by_layer,
            "compiled picks 66 ms layer_by_layer (never pruned by 2250 ms per-expert floor)");
      check(near(sc_c.picked_total_ms, 66.0, 1e-6) && near(sc_p.picked_total_ms, 66.0, 1e-6),
            "compiled 66 ms matches plain and exhaustive (got=" + std::to_string(sc_c.picked_total_ms) + ")");
      check(sc_c.evaluated.size() == 2 && !sc_c.evaluated[1].pruned && near(sc_c.evaluated[1].total_ms, 66.0, 1e-6),
            "layer_by_layer candidate was not pruned and priced at 66 ms");
      check(near(sc_c.evaluated[0].total_ms, 186.0, 1e-6), "pass_by_pass priced at 186 ms");
      verify_matches_exhaustive(*pc, baked.cached_graph_plans, make_single_key(24, 0),
                                SplitInput{baked.split_rules, {}, false}, pricer, moves, "lbl-66-exhaustive");
    }
  }

  // Part B: Insufficient floor coverage falls through cleanly to whole-group replay.
  // An is_head_last_only stage is only measured at ctx_pos >= 16; for r=24 at c=0,
  // coupled_floor probes single passes at p=0 and p=8 where head_last_only fails (floor_st < 0),
  // whereas whole-group replay only executes head_last_only on the last pass (p=16) and succeeds!
  {
    BakedState baked;
    baked.residency = {{false, 0, 128}, {false, 0, 128}, {false, 0, 128}};
    baked.layer_static = {{0, 0, 1024.0}, {0, 0, 1024.0}, {0, 0, 1024.0}};
    baked.shared_row_buffers = 8;
    const OffloadPlan pbp_plan =
        make_plan(0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass);
    const OffloadPlan lbl_plan =
        make_plan(0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::layer_by_layer);
    baked.cached_graph_plans = {pbp_plan, lbl_plan};

    SpeedTable st;
    add_fixed_costs(st);
    interfaces::LayerDims dims;
    dims.hidden = 64;
    add_linear_gpu_series(st, "blk_gpu", dims, BatchKind::single, 1.0, 1.0, 1e6);
    {
      MeasurementSeries head_s;
      head_s.varies = MeasurementSeries::Varies::context_length;
      head_s.batch = BatchKind::single;
      head_s.device = interfaces::WorkStage::Device::gpu;
      head_s.precision = FLYX_DT_BF16;
      head_s.kernel = "head_tail_ctx";
      head_s.dims = dims;
      head_s.fixed_rows = 8;
      // Only measured for context_length >= 16 (covers last pass p=16 of r=24@c=0, NOT p=0 or p=8!).
      head_s.points = {make_pt(16.0, 1.0, 1.0, 2, 8, 0, 16), make_pt(128.0, 1.0, 1.0, 2, 8, 0, 128)};
      insert_measurement_series(st, head_s, nullptr);
    }

    LayerWorkFn lw_head = [dims](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork lw;
      lw.layer_index = layer;
      interfaces::WorkStage up{"weight_upload", interfaces::WorkStage::Device::pcie_h2d, FLYX_DT_BF16, "",
                               20'000'000.0, 0.0};
      up.pinned_host = true;
      up.is_weight_upload_group = true;
      up.waits_for_weight_buffer = true;
      up.releases_weight_buffer = (layer != 2);
      up.weight_buffer_slot = layer % 2;
      up.dims = dims;
      if (layer == 2) {
        interfaces::WorkStage comp{"compute", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "blk_gpu", 0, 2.0};
        comp.releases_weight_buffer = true;
        comp.weight_buffer_slot = layer % 2;
        comp.depends_on = {0};
        comp.dims = dims;
        if (in.shape.rows == 8 && in.shape.rows_per_pass == 8) {
          interfaces::WorkStage head{"head", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "head_tail_ctx", 0,
                                     double(std::max(1, in.shape.context_pos))};
          head.is_head_last_only = true;
          head.depends_on = {1};
          head.dims = dims;
          lw.stages = {up, comp, head};
        } else {
          lw.stages = {up, comp};
        }
      } else {
        lw.stages = {up};
      }
      lw.valid = true;
      return lw;
    };

    PassPricer pricer(baked, st, BatchKind::single, lw_head, /*buffer_count=*/2);
    MoveCost moves(pricer.time_source());
    PlanDomain dom{BatchKind::single, 32, 128, false};
    std::string missing;
    auto prices = PlanPrices::build(dom, baked.cached_graph_plans, pricer, moves, choose, &missing, "floor-fallthrough");
    check(prices.has_value(), "insufficient floor coverage fixture builds (" + missing + ")");
    if (prices) {
      PickScratch sc;
      prices->init_scratch(sc);
      const PickedPlan pk = pick_offload_plan(*prices, make_single_key(24, 0), sc);
      // pbp_plan fails at p=0 (head_tail_ctx unmeasured at ctx<16), while lbl_plan runs head_tail_ctx only at p=16
      // and succeeds at 67 ms! If coupled_floor refused at line 3305, pick_offload_plan would fail completely!
      check(pk.plan != nullptr && pk.plan->order == interfaces::PrefillOrder::layer_by_layer,
            "insufficient floor coverage falls through cleanly and wins via whole-group replay");
      check(near(sc.picked_total_ms, 67.0, 1e-6),
            "fallthrough whole-group replay returns exact 67 ms (got=" + std::to_string(sc.picked_total_ms) + ")");
      verify_matches_exhaustive(*prices, baked.cached_graph_plans, make_single_key(24, 0),
                                SplitInput{baked.split_rules, {}, false}, pricer, moves, "floor-fallthrough-exh");
    }
  }

  // Part C: Canonical-ID tie-breaking across two_phase (coupled LBL at id 0 vs fenced PBP at id 1)
  // and reversed order (fenced PBP at id 0 vs coupled LBL at id 1).
  {
    BakedState baked;
    baked.residency = {{false, 0, 128}, {false, 0, 128}};
    baked.layer_static = {{0, 0, 1024.0}, {0, 0, 1024.0}};
    baked.shared_row_buffers = 8;
    const OffloadPlan lbl_plan =
        make_plan(0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::layer_by_layer);
    const OffloadPlan pbp_plan =
        make_plan(0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass);
    SpeedTable st;
    add_fixed_costs(st);
    interfaces::LayerDims dims;
    dims.hidden = 64;
    add_linear_gpu_series(st, "tie_gpu", dims, BatchKind::single, 1.0, 1.0, 1e6);

    // No upload_group stages; both orders cost identical 30.0 ms for r=24 (3 passes * 2 layers * 5 ms),
    // and coupled LBL has streaming/held-like flag or stream_weights=false; force LBL to be coupled via
    // concurrent_ram_profiles or held stage of 0 ms -> wait: 0-byte upload stage makes LBL coupled with floor = 30.0!
    LayerWorkFn lw_tie = [dims](int layer, const interfaces::LayerWorkInput&) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork lw;
      lw.layer_index = layer;
      interfaces::WorkStage up{"up0", interfaces::WorkStage::Device::pcie_h2d, FLYX_DT_BF16, "", 0.0, 0.0};
      up.pinned_host = true;
      up.is_weight_upload_group = true;
      up.waits_for_weight_buffer = true;
      up.weight_buffer_slot = layer % 2;
      up.dims = dims;
      interfaces::WorkStage comp{"comp", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "tie_gpu", 0, 5.0};
      comp.releases_weight_buffer = true;
      comp.weight_buffer_slot = layer % 2;
      comp.depends_on = {0};
      comp.dims = dims;
      lw.stages = {up, comp};
      lw.valid = true;
      return lw;
    };
    PassPricer pricer(baked, st, BatchKind::single, lw_tie, /*buffer_count=*/2);
    MoveCost moves(pricer.time_source());
    PlanDomain dom{BatchKind::single, 32, 128, false};

    // Order 1: LBL = canonical 0 (evaluated in phase 1), PBP = canonical 1 (evaluated in phase 0).
    // PBP sets best_ms = 30.0 in phase 0; LBL has coupled_floor == 30.0 in phase 1 -> MUST NOT prune,
    // and tie-break MUST select canonical_index == 0 (LBL)!
    const std::vector<OffloadPlan> plans_lbl_first = {lbl_plan, pbp_plan};
    auto p1 = PlanPrices::build(dom, plans_lbl_first, pricer, moves, choose, nullptr, "tie-lbl-first");
    check(p1.has_value(), "canonical tie (LBL first) builds");
    if (p1) {
      PickScratch sc;
      p1->init_scratch(sc);
      const PickedPlan pk = pick_offload_plan(*p1, make_single_key(24, 0), sc);
      check(pk.plan != nullptr && *pk.plan == lbl_plan && sc.picked_candidate_index == 0,
            "equal-price tie across two_phase keeps smaller canonical ID 0 (LBL)");
      check(!sc.evaluated[0].pruned, "strict-greater floor pruning never prunes tie (floor == best_ms)");
    }

    // Order 2: PBP = canonical 0, LBL = canonical 1 -> keeps canonical_index == 0 (PBP).
    const std::vector<OffloadPlan> plans_pbp_first = {pbp_plan, lbl_plan};
    auto p2 = PlanPrices::build(dom, plans_pbp_first, pricer, moves, choose, nullptr, "tie-pbp-first");
    check(p2.has_value(), "canonical tie (PBP first) builds");
    if (p2) {
      PickScratch sc;
      p2->init_scratch(sc);
      const PickedPlan pk = pick_offload_plan(*p2, make_single_key(24, 0), sc);
      check(pk.plan != nullptr && *pk.plan == pbp_plan && sc.picked_candidate_index == 0,
            "equal-price tie keeps smaller canonical ID 0 (PBP)");
    }
  }
}

// Blocking 2 regression:
// FastSinglePassRunner with varying-RAM CPU + H2D stages swapping completion order
// and a GPU successor waiting on both under joint_measured_rates, plus nonlinear varying RAM fallback.
void test_fast_runner_varying_ram_bytes_swap_order() {
  constexpr int kCtxMax = 256;
  BakedState baked;
  baked.cpu_threads = 8;
  baked.residency = {{true, 0, kCtxMax}};
  baked.layer_static = {{0, 0, 1024.0}};
  baked.shared_row_buffers = 4;
  const OffloadPlan plan = make_plan(0, 1, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::pass_by_pass);
  baked.cached_graph_plans = {plan};

  SpeedTable st;
  add_fixed_costs(st);
  {
    ConcurrentRamProfile crp;
    crp.cpu_threads = 8;
    crp.memory_class = HostMemoryClass::pinned;
    crp.sample_count = 2;
    crp.cpu_solo_bytes_per_ms = 2e6;
    crp.dma_h2d_solo_bytes_per_ms = 2e6;
    crp.dma_d2h_solo_bytes_per_ms = 2e6;
    crp.concurrent_cpu_bytes_per_ms = 1e6;       // slows CPU when H2D active!
    crp.concurrent_dma_h2d_bytes_per_ms = 1e6;   // slows H2D when CPU active!
    crp.concurrent_dma_d2h_bytes_per_ms = 1e6;
    crp.concurrent_h2d_with_d2h_bytes_per_ms = 1e6;
    crp.concurrent_d2h_with_h2d_bytes_per_ms = 1e6;
    st.concurrent_ram_profiles.push_back(crp);
  }
  interfaces::LayerDims dims;
  dims.hidden = 64;
  add_linear_gpu_series(st, "join_gpu", dims, BatchKind::single, 1.0, 0.5, 1e9);
  {
    MeasurementSeries cpu_s;
    cpu_s.varies = MeasurementSeries::Varies::rows;
    cpu_s.batch = BatchKind::single;
    cpu_s.device = interfaces::WorkStage::Device::cpu;
    cpu_s.precision = FLYX_DT_BF16;
    cpu_s.kernel = "var_cpu";
    cpu_s.dims = dims;
    cpu_s.cpu_threads = 8;
    cpu_s.context_independent = true;
    cpu_s.points = {make_pt(1e5, 0.05, 0.05, 2, 1), make_pt(1e8, 50.0, 50.0, 2, 100)};
    insert_measurement_series(st, cpu_s, nullptr);
  }
  // Replace H2D with 2e6 bytes/ms linear pinned transfer.
  st.measurement_series.erase(
      std::remove_if(st.measurement_series.begin(), st.measurement_series.end(),
                     [](const MeasurementSeries& m) { return m.device == interfaces::WorkStage::Device::pcie_h2d; }),
      st.measurement_series.end());
  {
    MeasurementSeries h2d;
    h2d.varies = MeasurementSeries::Varies::bytes;
    h2d.batch = BatchKind::single;
    h2d.device = interfaces::WorkStage::Device::pcie_h2d;
    h2d.host_memory_class = HostMemoryClass::pinned;
    h2d.points = {make_pt(1e5, 0.05, 0.05, 2, 0, 0, 0, 1e5), make_pt(1e8, 50.0, 50.0, 2, 0, 0, 0, 1e8)};
    insert_measurement_series(st, h2d, nullptr);
  }

  // CPU bytes grow with p (2e6 + 5e4*p) while H2D bytes shrink with p (1.4e7 - 4e4*p),
  // swapping completion order around p=133, and GPU successor waits on BOTH (depends_on = {0, 1})!
  LayerWorkFn lw_swap = [dims](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    const double p = double(in.shape.context_pos);
    interfaces::LayerWork lw;
    lw.layer_index = layer;
    const double cpu_b = 2e6 + p * 5e4;
    const double h2d_b = 1.4e7 - p * 4e4;
    interfaces::WorkStage c{"cpu_var", interfaces::WorkStage::Device::cpu, FLYX_DT_BF16, "var_cpu", cpu_b, cpu_b};
    c.dims = dims;
    interfaces::WorkStage h{"h2d_var", interfaces::WorkStage::Device::pcie_h2d, FLYX_DT_BF16, "", h2d_b, 0.0};
    h.pinned_host = true;
    h.dims = dims;
    interfaces::WorkStage g{"succ_gpu", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "join_gpu", 0.0, 2.0};
    g.depends_on = {0, 1};
    g.dims = dims;
    lw.stages = {c, h, g};
    lw.valid = true;
    return lw;
  };

  PassPricer pricer(baked, st, BatchKind::single, lw_swap);
  MoveCost moves(pricer.time_source());
  PlanDomain dom{BatchKind::single, 64, kCtxMax, false};
  std::string missing;
  auto prices = PlanPrices::build(dom, {plan}, pricer, moves, choose, &missing, "swap-ram");
  check(prices.has_value(), "varying-RAM swap-order fixture builds (" + missing + ")");
  if (prices) {
    PickScratch sc;
    prices->init_scratch(sc);
    PassPricerScratch ref_psc;
    bool all_exact = true;
    int mismatch_p = -1;
    double got_at_mismatch = 0.0, ref_at_mismatch = 0.0;
    for (int p = 0; p < kCtxMax; ++p) {
      const PickedPlan pk = pick_offload_plan(*prices, make_single_key(1, p), sc);
      PassShape ps{p, 1, WorkPhase::decode, 0, {}};
      const PricedTime ref_pt = pricer.passes_time(plan, std::span<const PassShape>(&ps, 1), nullptr, nullptr, &ref_psc);
      if (!pk.plan || !ref_pt.ok || !near(sc.picked_pass_ms, ref_pt.ms, 1e-9)) {
        all_exact = false;
        mismatch_p = p;
        got_at_mismatch = sc.picked_pass_ms;
        ref_at_mismatch = ref_pt.ms;
        break;
      }
    }
    check(all_exact, "varying-RAM CPU+H2D swap-order matches independent replay point-by-point 0..255" +
                         (all_exact ? ""
                                    : (" (mismatch at p=" + std::to_string(mismatch_p) +
                                       " got=" + std::to_string(got_at_mismatch) +
                                       " ref=" + std::to_string(ref_at_mismatch) + ")")));
  }

  // Also test nonlinear RAM bytes inside an interval (stepped/quadratic): falls back to exact point eval!
  LayerWorkFn lw_nl_ram = [dims](int layer, const interfaces::LayerWorkInput& in)
      -> std::optional<interfaces::LayerWork> {
    const double p = double(in.shape.context_pos);
    interfaces::LayerWork lw;
    lw.layer_index = layer;
    const double cpu_b = 2e6 + 500.0 * p * p;
    const double h2d_b = 1.0e7 - 100.0 * p * p;
    interfaces::WorkStage c{"cpu_nl", interfaces::WorkStage::Device::cpu, FLYX_DT_BF16, "var_cpu", cpu_b, cpu_b};
    c.dims = dims;
    interfaces::WorkStage h{"h2d_nl", interfaces::WorkStage::Device::pcie_h2d, FLYX_DT_BF16, "", h2d_b, 0.0};
    h.pinned_host = true;
    h.dims = dims;
    interfaces::WorkStage g{"succ_gpu", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "join_gpu", 0.0, 1.0};
    g.depends_on = {0, 1};
    g.dims = dims;
    lw.stages = {c, h, g};
    lw.valid = true;
    return lw;
  };
  PassPricer pr_nl(baked, st, BatchKind::single, lw_nl_ram);
  MoveCost mv_nl(pr_nl.time_source());
  auto prices_nl = PlanPrices::build(dom, {plan}, pr_nl, mv_nl, choose, &missing, "nl-ram");
  check(prices_nl.has_value(), "nonlinear varying-RAM fixture builds (" + missing + ")");
  if (prices_nl) {
    PickScratch sc;
    prices_nl->init_scratch(sc);
    PassPricerScratch ref_psc;
    bool all_nl_exact = true;
    for (int p = 0; p < kCtxMax; ++p) {
      const PickedPlan pk = pick_offload_plan(*prices_nl, make_single_key(1, p), sc);
      PassShape ps{p, 1, WorkPhase::decode, 0, {}};
      const PricedTime ref_pt = pr_nl.passes_time(plan, std::span<const PassShape>(&ps, 1), nullptr, nullptr, &ref_psc);
      if (!pk.plan || !ref_pt.ok || !near(sc.picked_pass_ms, ref_pt.ms, 1e-9)) {
        all_nl_exact = false;
        break;
      }
    }
    check(all_nl_exact, "nonlinear varying-RAM falls back cleanly and matches point-by-point 0..255");
  }
}

// Blocking 3 regression:
// Disjoint-range measured_block_ms on QSA 32K (forces use_runner=false fallback):
// verifies tertiary point q3 (e.g. ctx=682 in [0, 2047]) is NEVER skipped,
// plus point-by-point, tail-pass whole-run, and missing-reason parity vs independent replay!
void test_residue_q3_and_disjoint_measured_block_qsa_32k() {
  constexpr int kCtxMax = 32784;
  BakedState baked;
  baked.cpu_threads = 8;
  baked.residency = {{true, 0, kCtxMax}, {true, 0, kCtxMax}};
  baked.layer_static = {{0, 0, 1024.0}, {16, 2, 1024.0}};
  baked.shared_row_buffers = 1024;
  const OffloadPlan p_w1 = make_plan(0, 1, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::pass_by_pass);
  const OffloadPlan p_w1024 =
      make_plan(0, 1024, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::pass_by_pass);
  baked.cached_graph_plans = {p_w1, p_w1024};

  SpeedTable st;
  add_fixed_costs(st);
  {
    ConcurrentRamProfile crp;
    crp.cpu_threads = 8;
    crp.memory_class = HostMemoryClass::pinned;
    crp.sample_count = 2;
    crp.cpu_solo_bytes_per_ms = 1e8;
    crp.dma_h2d_solo_bytes_per_ms = 5e7;
    crp.dma_d2h_solo_bytes_per_ms = 5e7;
    crp.concurrent_cpu_bytes_per_ms = 2.8e8;
    crp.concurrent_dma_h2d_bytes_per_ms = 5e7;
    crp.concurrent_dma_d2h_bytes_per_ms = 5e7;
    crp.concurrent_h2d_with_d2h_bytes_per_ms = 5e7;
    crp.concurrent_d2h_with_h2d_bytes_per_ms = 5e7;
    st.concurrent_ram_profiles.push_back(crp);
  }
  interfaces::LayerDims gdn_dims;
  gdn_dims.hidden = 64;
  gdn_dims.recurrent = true;
  interfaces::LayerDims qsa_dims;
  qsa_dims.hidden = 64;
  qsa_dims.n_heads = 4;
  qsa_dims.head_dim = 16;
  qsa_dims.qsa_sink = 64;
  qsa_dims.qsa_keep = 31;
  qsa_dims.qsa_group = 64;  // qsa_cap = 2048

  add_linear_gpu_series(st, "gdn_op", gdn_dims, BatchKind::single, 1e-3, 1.0, 1e9, 0.5);
  add_linear_gpu_series(st, "qsa_op", qsa_dims, BatchKind::single, 1e-4, 1.0, 1e9, 0.2);
  {
    MeasurementSeries cpu_s;
    cpu_s.varies = MeasurementSeries::Varies::rows;
    cpu_s.batch = BatchKind::single;
    cpu_s.device = interfaces::WorkStage::Device::cpu;
    cpu_s.precision = FLYX_DT_BF16;
    cpu_s.kernel = "cpu_moe";
    cpu_s.dims = qsa_dims;
    cpu_s.cpu_threads = 8;
    cpu_s.context_independent = true;
    cpu_s.points = {make_pt(1e4, 0.5, 0.5, 2, 1), make_pt(1e9, 50.0, 50.0, 2, 1024)};
    insert_measurement_series(st, cpu_s, nullptr);
  }

  // Add a disjoint-range whole-pass measured_block_ms sample:
  // - For p_w1: disjoint range [50000, 50001] (forces has_blk_m=true -> use_runner=false fallback across [0..2047],
  //   proving q3=682 is NEVER skipped by fallback!).
  // - For p_w1024: exact pass at q3=682 [682, 1706] with measured 211.578 ms (plus disjoint [50000, 51024]).
  auto add_pass_block = [&](const OffloadPlan& pl, WorkPhase ph, int ctx_lo, int ctx_hi, int rows, double ms) {
    MeasuredStageSample s;
    s.placement_id = make_placement_id(pl);
    s.phase = ph;
    s.timing_boundary = "pass";
    s.layer_index = -1;
    s.kernel = "whole_pass_qsa";
    s.cpu_threads = 8;
    s.min_context_pos = ctx_lo;
    s.max_context_pos = ctx_hi;
    s.min_rows = rows;
    s.max_rows = rows;
    s.min_ms = ms;
    s.max_ms = ms;
    s.sample_count = 2;
    s.covered_stages = {"gdn", "qsa", "moe_cpu"};
    s.covered_devices = {interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::gpu,
                         interfaces::WorkStage::Device::cpu};
    s.covered_kernels = {"gdn_op", "qsa_op", "cpu_moe"};
    st.measured_block_ms.push_back(s);
  };
  add_pass_block(p_w1, WorkPhase::decode, 50000, 50001, 1, 1.95);
  add_pass_block(p_w1024, WorkPhase::prefill, 682, 1706, 1024, 211.578);
  add_pass_block(p_w1024, WorkPhase::prefill, 50000, 51024, 1024, 211.578);

  LayerWorkFn lw_qsa = [gdn_dims, qsa_dims](int layer, const interfaces::LayerWorkInput& in)
      -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork lw;
    lw.layer_index = layer;
    const int p = in.shape.context_pos;
    const int r = in.shape.rows;
    if (layer == 0) {
      interfaces::WorkStage s{"gdn", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "gdn_op", 0,
                              double(r) * 100.0};
      s.dims = gdn_dims;
      lw.stages = {s};
    } else {
      const int eff_p = std::min(p, 2048);
      interfaces::WorkStage q{"qsa", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "qsa_op", 0,
                              double(r) * (100.0 + double(eff_p))};
      q.dims = qsa_dims;
      interfaces::WorkStage c{"moe_cpu", interfaces::WorkStage::Device::cpu, FLYX_DT_BF16, "cpu_moe",
                              double(r) * 1e5, double(r) * 1e5};
      c.dims = qsa_dims;
      c.depends_on = {0};
      lw.stages = {q, c};
      if (!in.placement.measured_gpu_pcie_kv_positions && p < 2048) {
        lw.access_pattern_counted_by = interfaces::BytesCountedBy::estimate;
      }
    }
    lw.valid = true;
    return lw;
  };

  PassPricer pricer(baked, st, BatchKind::single, lw_qsa);
  MoveCost moves(pricer.time_source());
  PlanDomain dom{BatchKind::single, 16384, kCtxMax, false};
  std::string missing;
  auto prices = PlanPrices::build(dom, {p_w1024}, pricer, moves, choose, &missing, "qsa-disjoint-blk");
  check(prices.has_value(), "QSA 32K with disjoint measured_block_ms builds (" + missing + ")");
  if (prices) {
    PickScratch sc;
    prices->init_scratch(sc);
    PassPricerScratch ref_psc;
    // Check q3 = 682 (in [0, 2047]) and neighbors + full-width + tail-pass whole runs vs exhaustive_reference_pick!
    for (int c : {0, 100, 600, 681, 682, 683, 750, 2047, 2048, 3000}) {
      for (int r : {1, 500, 1024, 1025, 2048, 2500, 8192}) {
        if (c + r > kCtxMax) continue;
        verify_matches_exhaustive(*prices, {p_w1024}, make_single_key(r, c),
                                  SplitInput{baked.split_rules, {}, false}, pricer, moves,
                                  "qsa-disjoint-c" + std::to_string(c) + "-r" + std::to_string(r));
      }
    }
    // Specifically verify c=682, r=1024 uses the measured_block_ms override (211.578 ms):
    {
      PickScratch sc682;
      prices->init_scratch(sc682);
      const PickedPlan pk682 = pick_offload_plan(*prices, make_single_key(1024, 682), sc682);
      check(pk682.plan != nullptr && near(sc682.picked_pass_ms, 211.578, 1e-6),
            "at q3=682, r=1024 disjoint measured_block_ms overrides pass price to 211.578 ms");
    }
    // Verify u=1 point-by-point around q3 (c=670..695) and 2040..2060 (where p_w1 uses residue_prefix
    // with use_runner=false fallback because p_w1 has disjoint measured_block_ms [50000, 50001]!):
    auto prices_w1 = PlanPrices::build(dom, {p_w1}, pricer, moves, choose, &missing, "qsa-w1-disjoint");
    check(prices_w1.has_value(), "QSA 32K w=1 with disjoint measured_block_ms builds (" + missing + ")");
    if (prices_w1) {
      PickScratch sc1;
      prices_w1->init_scratch(sc1);
      bool u1_ok = true;
      for (int c = 670; c <= 695; ++c) {
        const PickedPlan pk = pick_offload_plan(*prices_w1, make_single_key(1, c), sc1);
        PassShape ps{c, 1, WorkPhase::decode, 0, {}};
        const PricedTime pt = pricer.passes_time(p_w1, std::span<const PassShape>(&ps, 1), nullptr, nullptr, &ref_psc);
        if (!pk.plan || !pt.ok || !near(sc1.picked_pass_ms, pt.ms, 1e-8)) {
          u1_ok = false;
          break;
        }
      }
      check(u1_ok, "u=1 disjoint measured_block QSA matches point-by-point across q3=682");
    }
  }

  // Also verify missing-reason parity when a candidate with disjoint measured_block_ms has an unmeasured
  // scope at q3=682 (both w=1 and w=1024):
  {
    SpeedTable st_miss = st;
    st_miss.measurement_series.erase(
        std::remove_if(st_miss.measurement_series.begin(), st_miss.measurement_series.end(),
                       [](const MeasurementSeries& m) { return m.kernel == "gdn_op"; }),
        st_miss.measurement_series.end());
    add_linear_gpu_series(st_miss, "gdn_op", gdn_dims, BatchKind::single, 1e-3, 1.0, 50000.0, 0.5);
    PassPricer pr_miss(baked, st_miss, BatchKind::single, lw_qsa);
    MoveCost mv_miss(pr_miss.time_source());
    PlanDomain dom_small{BatchKind::single, 2048, 4096, false};
    auto pm = PlanPrices::build(dom_small, {p_w1, p_w1024}, pr_miss, mv_miss, choose, &missing, "qsa-miss-parity");
    check(pm.has_value(), "QSA missing-reason parity fixture builds (" + missing + ")");
    if (pm) {
      PickScratch sc;
      pm->init_scratch(sc);
      const PickedPlan pk_unm = pick_offload_plan(*pm, make_single_key(1024, 682), sc);
      PassShape ps_unm{682, 1024, WorkPhase::prefill, 0, {}};
      PassPricerScratch ref_psc;
      const PricedTime pt_unm =
          pr_miss.passes_time(p_w1024, std::span<const PassShape>(&ps_unm, 1), nullptr, nullptr, &ref_psc);
      check(pk_unm.plan != nullptr && pk_unm.plan->rows_per_pass == 1 && sc.evaluated.size() == 2,
            "unmeasured p_w1024 at q3=682 falls back to p_w1");
      check(sc.evaluated[1].feasible_unpriced && !pt_unm.ok && sc.evaluated[1].missing == pt_unm.missing,
            "compiled ev.missing at q3=682 matches independent PassPricer missing reason exactly");
    }
  }
}

// Backlog 4 regression:
// Exact global operator new allocation counts across warm single/compiled, whole-group, fused, and refusal paths
// (plus first-call vs warm behavior, and reporting remaining stage_schedule.cpp:1163-1250 allocs under
// joint_measured_rates).
void test_pick_scratch_zero_alloc_all_paths() {
  auto measure_allocs = [&](auto&& fn) -> size_t {
    g_alloc_count = 0;
    g_track_allocs = true;
    fn();
    g_track_allocs = false;
    return g_alloc_count;
  };

  // 1. Compiled fenced + whole-group (layer_by_layer) + refusal paths with LayerWorkIntoFn.
  {
    BakedState baked;
    baked.cpu_threads = 8;
    baked.residency = {{false, 0, 128}, {false, 0, 128}, {false, 0, 128}};
    baked.layer_static = {{0, 0, 1024.0}, {0, 0, 1024.0}, {0, 0, 1024.0}};
    baked.shared_row_buffers = 8;
    const OffloadPlan pbp_plan =
        make_plan(0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass);
    const OffloadPlan lbl_plan =
        make_plan(0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::layer_by_layer);
    baked.cached_graph_plans = {pbp_plan, lbl_plan};

    SpeedTable st;
    add_fixed_costs(st);
    interfaces::LayerDims dims;
    dims.hidden = 64;
    add_linear_gpu_series(st, "blk_gpu", dims, BatchKind::single, 1.0, 0.5, 1e6);

    LayerWorkIntoFn lw_into = [dims](int layer, const interfaces::LayerWorkInput&, interfaces::LayerWork& out,
                                     std::vector<interfaces::WorkStage>* pool) -> bool {
      out.layer_index = layer;
      out.stages.clear();
      auto make_st = [&]() -> interfaces::WorkStage {
        if (pool && !pool->empty()) {
          auto s = std::move(pool->back());
          pool->pop_back();
          s.depends_on.clear();
          s.cpu_items.clear();
          return s;
        }
        return interfaces::WorkStage{};
      };
      interfaces::WorkStage up = make_st();
      up.stage_id = "weight_upload";
      up.device = interfaces::WorkStage::Device::pcie_h2d;
      up.precision = FLYX_DT_BF16;
      up.kernel.clear();
      up.pinned_host = true;
      up.bytes = 20'000'000.0;
      up.flops = 0.0;
      up.is_weight_upload_group = true;
      up.waits_for_weight_buffer = true;
      up.releases_weight_buffer = (layer != 2);
      up.is_head_last_only = false;
      up.weight_buffer_slot = layer % 2;
      up.dims = dims;
      out.stages.push_back(std::move(up));
      if (layer == 2) {
        interfaces::WorkStage comp = make_st();
        comp.stage_id = "compute";
        comp.device = interfaces::WorkStage::Device::gpu;
        comp.precision = FLYX_DT_BF16;
        comp.kernel = "blk_gpu";
        comp.pinned_host = false;
        comp.bytes = 0.0;
        comp.flops = 2.0;
        comp.is_weight_upload_group = false;
        comp.waits_for_weight_buffer = false;
        comp.releases_weight_buffer = true;
        comp.is_head_last_only = false;
        comp.weight_buffer_slot = layer % 2;
        comp.depends_on = {0};
        comp.dims = dims;
        out.stages.push_back(std::move(comp));
      }
      out.valid = true;
      return true;
    };

    PassPricer pricer(baked, st, BatchKind::single, lw_into, /*buffer_count=*/2);
    MoveCost moves(pricer.time_source());
    PlanDomain dom{BatchKind::single, 200, 256, false};
    auto prices = PlanPrices::build(dom, baked.cached_graph_plans, pricer, moves, choose, nullptr, "alloc-wg");
    check(prices.has_value(), "alloc whole-group fixture builds");
    if (prices) {
      PickScratch sc;
      prices->init_scratch(sc);
      const size_t first_decode_allocs =
          measure_allocs([&]() { (void)pick_offload_plan(*prices, make_single_key(1, 0), sc); });
      const size_t warm_decode_allocs =
          measure_allocs([&]() { (void)pick_offload_plan(*prices, make_single_key(1, 5), sc); });
      check(warm_decode_allocs == 0,
            "warm single/decode lookup has 0 allocs (first=" + std::to_string(first_decode_allocs) +
                ", warm=" + std::to_string(warm_decode_allocs) + ")");

      // Multi-pass whole-group (> 16 passes: r = 160 -> 20 passes > kMaxWindowPasses=16!)
      const size_t first_wg_allocs =
          measure_allocs([&]() { (void)pick_offload_plan(*prices, make_single_key(160, 0), sc); });
      const size_t warm_wg_allocs =
          measure_allocs([&]() { (void)pick_offload_plan(*prices, make_single_key(160, 0), sc); });
      check(warm_wg_allocs == 0,
            "warm compiled whole-group (>16 passes, non-joint-RAM) lookup has 0 allocs (first=" +
                std::to_string(first_wg_allocs) + ", warm=" + std::to_string(warm_wg_allocs) + ")");

      // Early domain refusal paths: 0 allocs!
      const RequestShape rq{0, 1, 0};
      const WorkKey wk_wrong = make_work_key(std::span<const RequestShape>(&rq, 1));
      const size_t ref_wrong = measure_allocs([&]() { (void)pick_offload_plan(*prices, wk_wrong, sc); });
      const size_t ref_rows =
          measure_allocs([&]() { (void)pick_offload_plan(*prices, make_single_key(201, 0), sc); });
      const size_t ref_ctx =
          measure_allocs([&]() { (void)pick_offload_plan(*prices, make_single_key(1, 256), sc); });
      PlanPrices empty_p;
      const size_t ref_empty =
          measure_allocs([&]() { (void)pick_offload_plan(empty_p, make_single_key(1, 0), sc); });
      check(ref_wrong == 0 && ref_rows == 0 && ref_ctx == 0 && ref_empty == 0,
            "all domain refusal paths have 0 allocs");
    }

    // Also verify whole-group WITH concurrent_ram_profiles (joint_measured_rates):
    // report exact remaining allocations coming strictly from stage_schedule.cpp:1163-1250.
    SpeedTable st_jmr = st;
    ConcurrentRamProfile crp;
    crp.cpu_threads = 8;
    crp.memory_class = HostMemoryClass::pinned;
    crp.sample_count = 2;
    crp.cpu_solo_bytes_per_ms = 1e8;
    crp.dma_h2d_solo_bytes_per_ms = 5e7;
    crp.dma_d2h_solo_bytes_per_ms = 5e7;
    crp.concurrent_cpu_bytes_per_ms = 2.8e8;
    crp.concurrent_dma_h2d_bytes_per_ms = 5e7;
    crp.concurrent_dma_d2h_bytes_per_ms = 5e7;
    crp.concurrent_h2d_with_d2h_bytes_per_ms = 5e7;
    crp.concurrent_d2h_with_h2d_bytes_per_ms = 5e7;
    st_jmr.concurrent_ram_profiles.push_back(crp);
    PassPricer pr_jmr(baked, st_jmr, BatchKind::single, lw_into, /*buffer_count=*/2);
    MoveCost mv_jmr(pr_jmr.time_source());
    auto p_jmr = PlanPrices::build(dom, baked.cached_graph_plans, pr_jmr, mv_jmr, choose, nullptr, "alloc-jmr");
    if (p_jmr) {
      PickScratch sc_jmr;
      p_jmr->init_scratch(sc_jmr);
      (void)pick_offload_plan(*p_jmr, make_single_key(24, 0), sc_jmr);
      const size_t warm_jmr_wg_allocs =
          measure_allocs([&]() { (void)pick_offload_plan(*p_jmr, make_single_key(24, 0), sc_jmr); });
      // Strictly the local vectors in stage_schedule.cpp:1163-1250 (5 vectors + active ready_q vectors <= 11):
      check(warm_jmr_wg_allocs <= 11,
            "warm joint_measured_rates whole-group allocs <= 11 from stage_schedule.cpp:1163-1250 (got=" +
                std::to_string(warm_jmr_wg_allocs) + ")");
      std::cout << "  [info] warm joint_measured_rates whole-group allocs (stage_schedule.cpp:1163-1250): "
                << warm_jmr_wg_allocs << "\n";
    }
  }

  // 2. Warm candidate-level unpriceable refusal path (ev.missing populated): 0 allocs after warmup!
  {
    BakedState baked;
    baked.residency = {{true, 0, 64}};
    baked.layer_static = {{0, 0, 1024.0}};
    baked.shared_row_buffers = 8;
    const OffloadPlan ok_p = make_plan(0, 1);
    const OffloadPlan gap_p = make_plan(0, 8);
    baked.cached_graph_plans = {ok_p, gap_p};

    SpeedTable st;
    add_fixed_costs(st);
    interfaces::LayerDims dims;
    dims.hidden = 64;
    add_linear_gpu_series(st, "k_ok", dims, BatchKind::single, 1.0, 1.0, 64.0);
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
    LayerWorkIntoFn lw_gap = [dims](int layer, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                                    std::vector<interfaces::WorkStage>* pool) -> bool {
      out.layer_index = layer;
      out.stages.clear();
      interfaces::WorkStage s;
      if (pool && !pool->empty()) {
        s = std::move(pool->back());
        pool->pop_back();
        s.depends_on.clear();
        s.cpu_items.clear();
      }
      s.stage_id = "op";
      s.device = interfaces::WorkStage::Device::gpu;
      s.precision = FLYX_DT_BF16;
      s.kernel = (in.shape.rows_per_pass == 1) ? "k_ok" : "k_gap";
      s.flops = double(in.shape.rows);
      s.bytes = 0.0;
      s.dims = dims;
      out.stages.push_back(std::move(s));
      out.valid = true;
      return true;
    };
    PassPricer pr(baked, st, BatchKind::single, lw_gap);
    MoveCost mv(pr.time_source());
    PlanDomain dom{BatchKind::single, 16, 64, false};
    auto prices = PlanPrices::build(dom, baked.cached_graph_plans, pr, mv, choose, nullptr, "alloc-refusal");
    check(prices.has_value(), "candidate refusal alloc fixture builds");
    if (prices) {
      PickScratch sc;
      prices->init_scratch(sc);
      const size_t before_bytes = sc.allocated_bytes();
      const size_t first_cand_ref =
          measure_allocs([&]() { (void)pick_offload_plan(*prices, make_single_key(15, 0), sc); });
      const size_t warm_cand_ref =
          measure_allocs([&]() { (void)pick_offload_plan(*prices, make_single_key(15, 0), sc); });
      // PickScratch itself does 0 allocations on warm candidate refusal (allocated_bytes unchanged);
      // the single remaining allocation (1) is stage_schedule.cpp:64 constructing PricedTime::missing.
      check(sc.allocated_bytes() > before_bytes && warm_cand_ref <= 1 && sc.evaluated.size() == 2 &&
                !sc.evaluated[1].missing.empty(),
            "warm candidate-level unpriceable refusal has 0 PickScratch allocs (first=" +
                std::to_string(first_cand_ref) + ", warm=" + std::to_string(warm_cand_ref) + ")");
      const size_t warm_before = sc.allocated_bytes();
      (void)pick_offload_plan(*prices, make_single_key(15, 0), sc);
      check(sc.allocated_bytes() == warm_before, "PickScratch capacity unchanged on warm candidate refusal");
    }
  }

  // 3. Fused decode zero-alloc path (with LayerWorkIntoFn, non-joint-RAM -> 0 allocs; plus launch_too_wide refusal).
  {
    BakedState baked;
    baked.residency = {{true, 8, 64}};
    baked.session_kv_layouts = {{64}, {64}};
    baked.layer_static = {{0, 0, 1024.0}};
    baked.shared_row_buffers = 4;
    baked.cached_graph_plans = {make_plan(8, 4), make_plan(8, 8)};
    SpeedTable st;
    add_fixed_costs(st);
    interfaces::LayerDims dims;
    dims.hidden = 64;
    add_linear_gpu_series(st, "fused_attn", dims, BatchKind::fused_decode, 0.5, 1.0, 1000.0);

    LayerWorkIntoFn lw_fused = [dims](int layer, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                                      std::vector<interfaces::WorkStage>* pool) -> bool {
      out.layer_index = layer;
      out.stages.clear();
      double total_pairs = 0.0;
      for (int i = 0; i < in.shape.fused_request_count; ++i) {
        const auto& rq = in.shape.fused_requests[size_t(i)];
        total_pairs += double(rq.rows) * double(rq.context_pos) + 0.5 * double(rq.rows) * double(rq.rows + 1);
      }
      interfaces::WorkStage s;
      if (pool && !pool->empty()) {
        s = std::move(pool->back());
        pool->pop_back();
        s.depends_on.clear();
        s.cpu_items.clear();
      }
      s.stage_id = "attn";
      s.device = interfaces::WorkStage::Device::gpu;
      s.precision = FLYX_DT_BF16;
      s.kernel = "fused_attn";
      s.flops = std::max(1.0, total_pairs);
      s.bytes = 0.0;
      s.dims = dims;
      out.stages.push_back(std::move(s));
      out.valid = true;
      return true;
    };

    PassPricer pr(baked, st, BatchKind::fused_decode, lw_fused);
    MoveCost mv(pr.time_source());
    PlanDomain dom{BatchKind::fused_decode, 8, 64, false};
    auto prices = PlanPrices::build(dom, baked.cached_graph_plans, pr, mv, choose, nullptr, "alloc-fused");
    check(prices.has_value(), "fused zero-alloc fixture builds");
    if (prices) {
      PickScratch sc;
      prices->init_scratch(sc);
      const RequestShape reqs[2] = {{4, 2, 0}, {6, 2, 1}};
      const WorkKey wk = make_work_key(std::span<const RequestShape>(reqs, 2));
      const size_t first_fused = measure_allocs([&]() { (void)pick_offload_plan(*prices, wk, sc); });
      const size_t warm_fused = measure_allocs([&]() { (void)pick_offload_plan(*prices, wk, sc); });
      check(warm_fused == 0,
            "warm fused_decode lookup has 0 allocs (first=" + std::to_string(first_fused) +
                ", warm=" + std::to_string(warm_fused) + ")");
      const RequestShape wide[2] = {{0, 10, 0}, {0, 10, 1}};
      const WorkKey wk_wide = make_work_key(std::span<const RequestShape>(wide, 2));
      const size_t fused_ref = measure_allocs([&]() { (void)pick_offload_plan(*prices, wk_wide, sc); });
      check(fused_ref == 0, "fused launch_too_wide refusal has 0 allocs");
    }

    // Fused decode WITH concurrent_ram_profiles (joint_measured_rates):
    // report remaining allocations strictly from stage_schedule.cpp:1163-1250.
    SpeedTable st_fj = st;
    ConcurrentRamProfile fcrp;
    fcrp.cpu_threads = 8;
    fcrp.memory_class = HostMemoryClass::pinned;
    fcrp.sample_count = 2;
    fcrp.cpu_solo_bytes_per_ms = 1e8;
    fcrp.dma_h2d_solo_bytes_per_ms = 5e7;
    fcrp.dma_d2h_solo_bytes_per_ms = 5e7;
    fcrp.concurrent_cpu_bytes_per_ms = 2.8e8;
    fcrp.concurrent_dma_h2d_bytes_per_ms = 5e7;
    fcrp.concurrent_dma_d2h_bytes_per_ms = 5e7;
    fcrp.concurrent_h2d_with_d2h_bytes_per_ms = 5e7;
    fcrp.concurrent_d2h_with_h2d_bytes_per_ms = 5e7;
    st_fj.concurrent_ram_profiles.push_back(fcrp);
    PassPricer pr_fj(baked, st_fj, BatchKind::fused_decode, lw_fused);
    MoveCost mv_fj(pr_fj.time_source());
    auto p_fj = PlanPrices::build(dom, baked.cached_graph_plans, pr_fj, mv_fj, choose, nullptr, "alloc-fused-jmr");
    if (p_fj) {
      PickScratch sc_fj;
      p_fj->init_scratch(sc_fj);
      const RequestShape reqs[2] = {{4, 2, 0}, {6, 2, 1}};
      const WorkKey wk = make_work_key(std::span<const RequestShape>(reqs, 2));
      (void)pick_offload_plan(*p_fj, wk, sc_fj);
      const size_t warm_fj_allocs = measure_allocs([&]() { (void)pick_offload_plan(*p_fj, wk, sc_fj); });
      check(warm_fj_allocs <= 11,
            "warm joint_measured_rates fused allocs <= 11 from stage_schedule.cpp:1163-1250 (got=" +
                std::to_string(warm_fj_allocs) + ")");
      std::cout << "  [info] warm joint_measured_rates fused allocs (stage_schedule.cpp:1163-1250): "
                << warm_fj_allocs << "\n";
    }
  }
}

// Round 2 Blocking 1 regression:
// Row-swept series with a valid measured point at fixed_context_pos = 101
// (identical work -> 360.245 ms at context=101 vs 110.345 ms at neighbors)
// must be isolated and matched exactly by BOTH residue_prefix and coupled_floor
// (plus certified_affine when eligible).
void test_fixed_context_pos_101_residue_and_coupled_floor() {
  constexpr int kCtxMax = 256;
  BakedState baked;
  baked.cpu_threads = 8;
  baked.residency = {{false, 0, kCtxMax}};
  baked.layer_static = {{0, 0, 1024.0}};
  baked.shared_row_buffers = 8;
  const OffloadPlan pbp_w1 =
      make_plan(0, 1, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass);
  const OffloadPlan lbl_w8 =
      make_plan(0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::layer_by_layer);
  const OffloadPlan pbp_w8 =
      make_plan(0, 8, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass);
  baked.cached_graph_plans = {pbp_w1, lbl_w8, pbp_w8};

  SpeedTable st_base;
  add_fixed_costs(st_base);
  interfaces::LayerDims dims;
  dims.hidden = 64;
  // Baseline context-independent row-swept series: work=100 -> 100.345 ms (w=1 and w=8).
  {
    MeasurementSeries ms;
    ms.varies = MeasurementSeries::Varies::rows;
    ms.batch = BatchKind::single;
    ms.device = interfaces::WorkStage::Device::gpu;
    ms.precision = FLYX_DT_BF16;
    ms.kernel = "blk_gpu";
    ms.dims = dims;
    ms.context_independent = true;
    ms.points = {
        make_pt(100.0, 100.345, 100.345, 2, 1),
        make_pt(800.0, 100.345, 100.345, 2, 8),
    };
    insert_measurement_series(st_base, ms, nullptr);
  }
  // Fixed-context_pos = 101 row-swept series with identical work -> 350.245 ms!
  // Combined with 10.0 ms CPU stage -> 110.345 ms at p != 101 and 360.245 ms at p == 101!
  {
    MeasurementSeries ms101;
    ms101.varies = MeasurementSeries::Varies::rows;
    ms101.batch = BatchKind::single;
    ms101.device = interfaces::WorkStage::Device::gpu;
    ms101.precision = FLYX_DT_BF16;
    ms101.kernel = "blk_gpu";
    ms101.dims = dims;
    ms101.context_independent = false;
    ms101.fixed_context_pos = 101;
    ms101.points = {
        make_pt(100.0, 350.245, 350.245, 2, 1, 101),
        make_pt(800.0, 350.245, 350.245, 2, 8, 101),
    };
    insert_measurement_series(st_base, ms101, nullptr);
  }
  {
    MeasurementSeries cpu_s;
    cpu_s.varies = MeasurementSeries::Varies::rows;
    cpu_s.batch = BatchKind::single;
    cpu_s.device = interfaces::WorkStage::Device::cpu;
    cpu_s.precision = FLYX_DT_BF16;
    cpu_s.kernel = "blk_cpu";
    cpu_s.dims = dims;
    cpu_s.cpu_threads = 8;
    cpu_s.context_independent = true;
    cpu_s.points = {make_pt(1e6, 10.0, 10.0, 2, 1), make_pt(8e6, 10.0, 10.0, 2, 8)};
    insert_measurement_series(st_base, cpu_s, nullptr);
  }
  // Add concurrent_ram_profiles so pbp_w1/pbp_w8 compile to residue_prefix and lbl_w8 builds coupled_floor.
  SpeedTable st_crp = st_base;
  {
    ConcurrentRamProfile crp;
    crp.cpu_threads = 8;
    crp.memory_class = HostMemoryClass::pinned;
    crp.sample_count = 2;
    crp.cpu_solo_bytes_per_ms = 1e5;
    crp.dma_h2d_solo_bytes_per_ms = 1e8;
    crp.dma_d2h_solo_bytes_per_ms = 1e8;
    crp.concurrent_cpu_bytes_per_ms = 1e5;
    crp.concurrent_dma_h2d_bytes_per_ms = 1e8;
    crp.concurrent_dma_d2h_bytes_per_ms = 1e8;
    crp.concurrent_h2d_with_d2h_bytes_per_ms = 1e8;
    crp.concurrent_d2h_with_h2d_bytes_per_ms = 1e8;
    st_crp.concurrent_ram_profiles.push_back(crp);
  }

  // Constant LayerWork (identical work at ALL contexts 0..255):
  // GPU = 100.345 ms (350.245 ms at fixed_context_pos=101), CPU = 10.0 ms -> total = 110.345 ms (360.245 ms at 101).
  LayerWorkFn lw_const = [dims](int layer, const interfaces::LayerWorkInput& in)
      -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork lw;
    lw.layer_index = layer;
    const double r = double(in.shape.rows);
    interfaces::WorkStage g{"gpu", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "blk_gpu", 0.0, 100.0 * r};
    g.dims = dims;
    interfaces::WorkStage c{"cpu", interfaces::WorkStage::Device::cpu, FLYX_DT_BF16, "blk_cpu", 1e6 * r, 1e6 * r};
    c.work_axis = interfaces::WorkStage::WorkAxis::bytes;
    c.depends_on = {0};
    c.dims = dims;
    lw.stages = {g, c};
    lw.valid = true;
    return lw;
  };

  // Part A: residue_prefix (pbp_w1 and pbp_w8 with concurrent_ram_profiles) + certified_affine (without CRP).
  {
    PassPricer pr_res(baked, st_crp, BatchKind::single, lw_const);
    MoveCost mv_res(pr_res.time_source());
    PlanDomain dom{BatchKind::single, 64, kCtxMax, false};
    std::string missing;
    auto prices_w1 = PlanPrices::build(dom, {pbp_w1}, pr_res, mv_res, choose, &missing, "fcp101-res-w1");
    check(prices_w1.has_value(), "fixed_context_pos=101 residue w=1 builds (" + missing + ")");
    if (prices_w1) {
      check(prices_w1->programs[0].hot_decode_profiles[1].form == RunForm::residue_prefix,
            "fixed_context_pos=101 w=1 uses residue_prefix");
      PickScratch sc;
      prices_w1->init_scratch(sc);
      PassPricerScratch ref_psc;
      bool all_match = true;
      for (int p : {0, 99, 100, 101, 102, 103, 255}) {
        const PickedPlan pk = pick_offload_plan(*prices_w1, make_single_key(1, p), sc);
        PassShape ps{p, 1, WorkPhase::decode, 0, {}};
        const PricedTime ref_pt = pr_res.passes_time(pbp_w1, std::span<const PassShape>(&ps, 1), nullptr, nullptr,
                                                     &ref_psc);
        const double want = (p == 101) ? 360.245 : 110.345;
        if (!pk.plan || !ref_pt.ok || !near(sc.picked_pass_ms, ref_pt.ms, 1e-8) || !near(ref_pt.ms, want, 1e-8)) {
          all_match = false;
        }
      }
      check(all_match, "residue w=1 fixed_context_pos=101 matches independent replay (360.245 vs 110.345 ms)");
      // Multi-pass full-width run crossing p=101 (c=98, r=8 -> 7*110.345 + 360.245 = 1132.660 ms).
      {
        PickScratch sc_span;
        prices_w1->init_scratch(sc_span);
        const PickedPlan pk_span = pick_offload_plan(*prices_w1, make_single_key(8, 98), sc_span);
        double ref_span_ms = 0.0;
        for (int k = 0; k < 8; ++k) {
          PassShape ps{98 + k, 1, WorkPhase::prefill, 0, {}};
          const PricedTime pt = pr_res.passes_time(pbp_w1, std::span<const PassShape>(&ps, 1), nullptr, nullptr,
                                                   &ref_psc);
          ref_span_ms += pt.ms;
        }
        check(pk_span.plan != nullptr && near(sc_span.picked_pass_ms, ref_span_ms, 1e-8) &&
                  near(ref_span_ms, 1132.660, 1e-8),
              "residue w=1 multi-pass span crossing context=101 matches independent pass replay (1132.660 ms)");
      }
    }

    auto prices_w8 = PlanPrices::build(dom, {pbp_w8}, pr_res, mv_res, choose, &missing, "fcp101-res-w8");
    check(prices_w8.has_value(), "fixed_context_pos=101 residue w=8 builds (" + missing + ")");
    if (prices_w8) {
      verify_matches_exhaustive(*prices_w8, {pbp_w8}, make_single_key(8, 101),
                                SplitInput{baked.split_rules, {}, false}, pr_res, mv_res, "fcp101-res-w8-c101");
      PickScratch sc_w8;
      prices_w8->init_scratch(sc_w8);
      const PickedPlan pk_w8 = pick_offload_plan(*prices_w8, make_single_key(16, 93), sc_w8);
      PassPricerScratch ref_psc;
      const PassShape ps0{93, 8, WorkPhase::prefill, 0, {}};
      const PassShape ps1{101, 8, WorkPhase::prefill, 0, {}};
      const double ref_w8 = pr_res.passes_time(pbp_w8, std::span<const PassShape>(&ps0, 1), nullptr, nullptr,
                                               &ref_psc).ms +
                            pr_res.passes_time(pbp_w8, std::span<const PassShape>(&ps1, 1), nullptr, nullptr,
                                               &ref_psc).ms;
      check(pk_w8.plan != nullptr && near(sc_w8.picked_pass_ms, ref_w8, 1e-8) && near(ref_w8, 470.590, 1e-8),
            "residue w=8 multi-pass span hitting context=101 matches independent pass replay (470.590 ms)");
    }

    // Without CRP: certified_affine must also isolate fixed_context_pos = 101!
    PassPricer pr_aff(baked, st_base, BatchKind::single, lw_const);
    MoveCost mv_aff(pr_aff.time_source());
    auto prices_aff = PlanPrices::build(dom, {pbp_w1}, pr_aff, mv_aff, choose, &missing, "fcp101-aff");
    check(prices_aff.has_value(), "fixed_context_pos=101 certified_affine builds (" + missing + ")");
    if (prices_aff) {
      check(prices_aff->programs[0].hot_decode_profiles[1].form == RunForm::certified_affine,
            "fixed_context_pos=101 without CRP uses certified_affine");
      PickScratch sc;
      prices_aff->init_scratch(sc);
      (void)pick_offload_plan(*prices_aff, make_single_key(1, 100), sc);
      check(near(sc.picked_pass_ms, 110.345, 1e-8), "certified_affine p=100 is 110.345 ms");
      (void)pick_offload_plan(*prices_aff, make_single_key(1, 101), sc);
      check(near(sc.picked_pass_ms, 360.245, 1e-8), "certified_affine p=101 is 360.245 ms");
      (void)pick_offload_plan(*prices_aff, make_single_key(1, 102), sc);
      check(near(sc.picked_pass_ms, 110.345, 1e-8), "certified_affine p=102 is 110.345 ms");
    }
  }

  // Part B: coupled_floor (layer_by_layer with stream_weights=true + coupled multi-pass).
  // Verify coupled_floor's dev_prefix_ms directly at p=100, 101, 102 AND pick_offload_plan vs independent replay!
  {
    PassPricer pr_cf(baked, st_crp, BatchKind::single, lw_const);
    MoveCost mv_cf(pr_cf.time_source());
    PlanDomain dom{BatchKind::single, 64, kCtxMax, false};
    std::string missing;
    auto prices_cf = PlanPrices::build(dom, {lbl_w8}, pr_cf, mv_cf, choose, &missing, "fcp101-cf");
    check(prices_cf.has_value(), "fixed_context_pos=101 coupled_floor builds (" + missing + ")");
    if (prices_cf) {
      const auto* wp = prices_cf->programs[0].find_width_profile(8);
      check(wp != nullptr && wp->is_coupled && !wp->coupled_floor.empty(),
            "layer_by_layer w=8 builds coupled_floor");
      if (wp && !wp->coupled_floor.empty()) {
        const auto& cf = wp->coupled_floor;
        const auto& gpu_pref = cf.dev_prefix_ms[static_cast<size_t>(interfaces::WorkStage::Device::gpu)];
        const auto& cpu_pref = cf.dev_prefix_ms[static_cast<size_t>(interfaces::WorkStage::Device::cpu)];
        auto single_pass_dev = [&](const std::vector<double>& pref, int p) -> double {
          return pref[size_t(p)] - (p - 8 >= 0 ? pref[size_t(p - 8)] : 0.0);
        };
        check(near(single_pass_dev(gpu_pref, 100) + single_pass_dev(cpu_pref, 100), 110.345, 1e-8),
              "coupled_floor at p=100 matches 110.345 ms");
        check(near(single_pass_dev(gpu_pref, 101) + single_pass_dev(cpu_pref, 101), 360.245, 1e-8),
              "coupled_floor at p=101 matches 360.245 ms (got=" +
                  std::to_string(single_pass_dev(gpu_pref, 101) + single_pass_dev(cpu_pref, 101)) + ")");
        check(near(single_pass_dev(gpu_pref, 102) + single_pass_dev(cpu_pref, 102), 110.345, 1e-8),
              "coupled_floor at p=102 matches 110.345 ms");
      }
      verify_matches_exhaustive(*prices_cf, {lbl_w8}, make_single_key(8, 101),
                                SplitInput{baked.split_rules, {}, false}, pr_cf, mv_cf, "fcp101-cf-c101-r8");
      verify_matches_exhaustive(*prices_cf, {lbl_w8}, make_single_key(16, 93),
                                SplitInput{baked.split_rules, {}, false}, pr_cf, mv_cf, "fcp101-cf-c93-r16");
    }
  }
}

// Round 2 Blocking 2 regression:
// Arbitrary layer_work changing ONLY CPU RAM bytes at interior context = 101
// (110.795 ms at context=101 vs 110.345 ms at neighbors) must NEVER slip past
// residue_prefix, coupled_floor, OR certified_affine!
void test_interior_context_101_ram_bytes_residue_coupled_and_affine() {
  constexpr int kCtxMax = 256;
  BakedState baked;
  baked.cpu_threads = 8;
  baked.residency = {{false, 0, kCtxMax}};
  baked.layer_static = {{0, 0, 1024.0}};
  baked.shared_row_buffers = 8;
  const OffloadPlan pbp_w1 =
      make_plan(0, 1, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::pass_by_pass);
  const OffloadPlan lbl_w8 =
      make_plan(0, 8, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::layer_by_layer);
  baked.cached_graph_plans = {pbp_w1, lbl_w8};

  SpeedTable st_base;
  add_fixed_costs(st_base);
  interfaces::LayerDims dims;
  dims.hidden = 64;
  // GPU = 100.345 ms constant; CPU RAM stage = linear bytes/ms (1e5 bytes/ms -> 1e6 B = 10.0 ms, 1.045e6 B = 10.450 ms).
  // Total = 110.345 ms normally, 110.795 ms when CPU RAM bytes = 1.045e6 at interior context=101!
  add_linear_gpu_series(st_base, "blk_gpu", dims, BatchKind::single, 0.0, 1.0, 1e6, 100.345);
  {
    MeasurementSeries cpu_s;
    cpu_s.varies = MeasurementSeries::Varies::rows;
    cpu_s.batch = BatchKind::single;
    cpu_s.device = interfaces::WorkStage::Device::cpu;
    cpu_s.precision = FLYX_DT_BF16;
    cpu_s.kernel = "ram_cpu";
    cpu_s.dims = dims;
    cpu_s.cpu_threads = 8;
    cpu_s.context_independent = true;
    cpu_s.points = {
        make_pt(1e5, 1.0, 1.0, 2, 1),
        make_pt(1e7, 100.0, 100.0, 2, 1),
        make_pt(1e5, 1.0, 1.0, 2, 8),
        make_pt(1e7, 100.0, 100.0, 2, 8),
    };
    insert_measurement_series(st_base, cpu_s, nullptr);
  }
  SpeedTable st_crp = st_base;
  {
    ConcurrentRamProfile crp;
    crp.cpu_threads = 8;
    crp.memory_class = HostMemoryClass::pinned;
    crp.sample_count = 2;
    crp.cpu_solo_bytes_per_ms = 1e5;
    crp.dma_h2d_solo_bytes_per_ms = 1e8;
    crp.dma_d2h_solo_bytes_per_ms = 1e8;
    crp.concurrent_cpu_bytes_per_ms = 1e5;
    crp.concurrent_dma_h2d_bytes_per_ms = 1e8;
    crp.concurrent_dma_d2h_bytes_per_ms = 1e8;
    crp.concurrent_h2d_with_d2h_bytes_per_ms = 1e8;
    crp.concurrent_d2h_with_h2d_bytes_per_ms = 1e8;
    st_crp.concurrent_ram_profiles.push_back(crp);
  }

  // Only CPU RAM bytes change at interior context = 101!
  LayerWorkFn lw_ram101 = [dims](int layer, const interfaces::LayerWorkInput& in)
      -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork lw;
    lw.layer_index = layer;
    interfaces::WorkStage g{"gpu", interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, "blk_gpu", 0.0, 100.0};
    g.dims = dims;
    const double cpu_ram_bytes = (in.shape.context_pos == 101) ? 1.045e6 : 1.0e6;
    interfaces::WorkStage c{"cpu_ram", interfaces::WorkStage::Device::cpu, FLYX_DT_BF16, "ram_cpu", cpu_ram_bytes,
                            1e6};
    c.work_axis = interfaces::WorkStage::WorkAxis::bytes;
    c.depends_on = {0};
    c.dims = dims;
    lw.stages = {g, c};
    lw.valid = true;
    return lw;
  };

  // Part A: residue_prefix (with CRP) + certified_affine (without CRP).
  {
    PassPricer pr_res(baked, st_crp, BatchKind::single, lw_ram101);
    MoveCost mv_res(pr_res.time_source());
    PlanDomain dom{BatchKind::single, 64, kCtxMax, false};
    std::string missing;
    auto prices_res = PlanPrices::build(dom, {pbp_w1}, pr_res, mv_res, choose, &missing, "ram101-res");
    check(prices_res.has_value(), "interior context=101 RAM-byte residue builds (" + missing + ")");
    if (prices_res) {
      check(prices_res->programs[0].hot_decode_profiles[1].form == RunForm::residue_prefix,
            "interior context=101 RAM-byte test uses residue_prefix");
      PickScratch sc;
      prices_res->init_scratch(sc);
      PassPricerScratch ref_psc;
      bool all_exact = true;
      for (int p = 0; p < kCtxMax; ++p) {
        const PickedPlan pk = pick_offload_plan(*prices_res, make_single_key(1, p), sc);
        PassShape ps{p, 1, WorkPhase::decode, 0, {}};
        const PricedTime ref_pt =
            pr_res.passes_time(pbp_w1, std::span<const PassShape>(&ps, 1), nullptr, nullptr, &ref_psc);
        const double want = (p == 101) ? 110.795 : 110.345;
        if (!pk.plan || !ref_pt.ok || !near(sc.picked_pass_ms, ref_pt.ms, 1e-8) || !near(ref_pt.ms, want, 1e-8)) {
          all_exact = false;
          break;
        }
      }
      check(all_exact, "residue interior context=101 RAM-byte perturbation matches 0..255 (110.795 vs 110.345 ms)");
      {
        PickScratch sc_span;
        prices_res->init_scratch(sc_span);
        const PickedPlan pk_span = pick_offload_plan(*prices_res, make_single_key(8, 98), sc_span);
        double ref_span_ms = 0.0;
        for (int k = 0; k < 8; ++k) {
          PassShape ps{98 + k, 1, WorkPhase::prefill, 0, {}};
          const PricedTime pt = pr_res.passes_time(pbp_w1, std::span<const PassShape>(&ps, 1), nullptr, nullptr,
                                                   &ref_psc);
          ref_span_ms += pt.ms;
        }
        check(pk_span.plan != nullptr && near(sc_span.picked_pass_ms, ref_span_ms, 1e-8) &&
                  near(ref_span_ms, 883.210, 1e-8),
              "residue interior RAM-byte multi-pass span crossing context=101 matches independent replay (883.210 ms)");
      }
    }

    PassPricer pr_aff(baked, st_base, BatchKind::single, lw_ram101);
    MoveCost mv_aff(pr_aff.time_source());
    auto prices_aff = PlanPrices::build(dom, {pbp_w1}, pr_aff, mv_aff, choose, &missing, "ram101-aff");
    check(prices_aff.has_value(), "interior context=101 RAM-byte certified_affine builds (" + missing + ")");
    if (prices_aff) {
      check(prices_aff->programs[0].hot_decode_profiles[1].form == RunForm::certified_affine,
            "interior context=101 RAM-byte without CRP uses certified_affine");
      PickScratch sc;
      prices_aff->init_scratch(sc);
      (void)pick_offload_plan(*prices_aff, make_single_key(1, 100), sc);
      check(near(sc.picked_pass_ms, 110.345, 1e-8), "certified_affine interior p=100 is 110.345 ms");
      (void)pick_offload_plan(*prices_aff, make_single_key(1, 101), sc);
      check(near(sc.picked_pass_ms, 110.795, 1e-8), "certified_affine interior p=101 is 110.795 ms");
      (void)pick_offload_plan(*prices_aff, make_single_key(1, 102), sc);
      check(near(sc.picked_pass_ms, 110.345, 1e-8), "certified_affine interior p=102 is 110.345 ms");
    }
  }

  // Part B: coupled_floor (layer_by_layer).
  {
    PassPricer pr_cf(baked, st_crp, BatchKind::single, lw_ram101);
    MoveCost mv_cf(pr_cf.time_source());
    PlanDomain dom{BatchKind::single, 64, kCtxMax, false};
    std::string missing;
    auto prices_cf = PlanPrices::build(dom, {lbl_w8}, pr_cf, mv_cf, choose, &missing, "ram101-cf");
    check(prices_cf.has_value(), "interior context=101 RAM-byte coupled_floor builds (" + missing + ")");
    if (prices_cf) {
      const auto* wp = prices_cf->programs[0].find_width_profile(8);
      check(wp != nullptr && wp->is_coupled && !wp->coupled_floor.empty(),
            "layer_by_layer w=8 builds coupled_floor for interior RAM-byte test");
      if (wp && !wp->coupled_floor.empty()) {
        const auto& cf = wp->coupled_floor;
        const auto& gpu_pref = cf.dev_prefix_ms[static_cast<size_t>(interfaces::WorkStage::Device::gpu)];
        const auto& cpu_pref = cf.dev_prefix_ms[static_cast<size_t>(interfaces::WorkStage::Device::cpu)];
        auto single_pass_dev = [&](const std::vector<double>& pref, int p) -> double {
          return pref[size_t(p)] - (p - 8 >= 0 ? pref[size_t(p - 8)] : 0.0);
        };
        check(near(single_pass_dev(gpu_pref, 100) + single_pass_dev(cpu_pref, 100), 110.345, 1e-8),
              "coupled_floor interior RAM p=100 is 110.345 ms");
        check(near(single_pass_dev(gpu_pref, 101) + single_pass_dev(cpu_pref, 101), 110.795, 1e-8),
              "coupled_floor interior RAM p=101 is 110.795 ms");
        check(near(single_pass_dev(gpu_pref, 102) + single_pass_dev(cpu_pref, 102), 110.345, 1e-8),
              "coupled_floor interior RAM p=102 is 110.345 ms");
      }
      verify_matches_exhaustive(*prices_cf, {lbl_w8}, make_single_key(8, 101),
                                SplitInput{baked.split_rules, {}, false}, pr_cf, mv_cf, "ram101-cf-c101-r8");
      verify_matches_exhaustive(*prices_cf, {lbl_w8}, make_single_key(16, 93),
                                SplitInput{baked.split_rules, {}, false}, pr_cf, mv_cf, "ram101-cf-c93-r16");
    }
  }
}

// Round 2 Backlog 1 & 2 regressions:
// 1. Interleaved (valid -> invalid_query -> candidate_refuse -> valid) preserves warm
//    EvaluatedCandidate::missing capacity across early_refuse with 0 PickScratch allocs.
// 2. 40-layer, 256-expert PickScratch::reserve stays bounded (~16.4 MiB) for both
//    16 passes and 256 passes (never scaling linearly to 233 MiB).
void test_interleaved_refusal_capacity_and_bounded_40layer_scratch() {
  auto measure_allocs = [&](auto&& fn) -> size_t {
    g_alloc_count = 0;
    g_track_allocs = true;
    fn();
    g_track_allocs = false;
    return g_alloc_count;
  };

  // Backlog 1: interleaved valid -> invalid_query -> candidate_refuse -> valid
  {
    BakedState baked;
    baked.residency = {{true, 0, 64}};
    baked.layer_static = {{0, 0, 1024.0}};
    baked.shared_row_buffers = 8;
    const OffloadPlan ok_p = make_plan(0, 1);
    const OffloadPlan gap_p = make_plan(0, 8);
    baked.cached_graph_plans = {ok_p, gap_p};

    SpeedTable st;
    add_fixed_costs(st);
    interfaces::LayerDims dims;
    dims.hidden = 64;
    add_linear_gpu_series(st, "k_ok", dims, BatchKind::single, 1.0, 1.0, 64.0);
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
    LayerWorkIntoFn lw_gap = [dims](int layer, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                                    std::vector<interfaces::WorkStage>* pool) -> bool {
      out.layer_index = layer;
      out.stages.clear();
      interfaces::WorkStage s;
      if (pool && !pool->empty()) {
        s = std::move(pool->back());
        pool->pop_back();
        s.depends_on.clear();
        s.cpu_items.clear();
      }
      s.stage_id = "op";
      s.device = interfaces::WorkStage::Device::gpu;
      s.precision = FLYX_DT_BF16;
      s.kernel = (in.shape.rows_per_pass == 1) ? "k_ok" : "k_gap";
      s.flops = double(in.shape.rows);
      s.bytes = 0.0;
      s.dims = dims;
      out.stages.push_back(std::move(s));
      out.valid = true;
      return true;
    };
    PassPricer pr(baked, st, BatchKind::single, lw_gap);
    MoveCost mv(pr.time_source());
    PlanDomain dom{BatchKind::single, 16, 64, false};
    auto prices = PlanPrices::build(dom, baked.cached_graph_plans, pr, mv, choose, nullptr, "interleaved-alloc");
    check(prices.has_value(), "interleaved refusal capacity fixture builds");
    if (prices) {
      PickScratch sc;
      prices->init_scratch(sc);
      // Warm up valid and candidate_refuse paths so ev.missing holds its heap capacity.
      (void)pick_offload_plan(*prices, make_single_key(8, 0), sc);
      (void)pick_offload_plan(*prices, make_single_key(15, 0), sc);
      const size_t warm_bytes = sc.allocated_bytes();

      // Interleaved sequence: valid -> invalid_query -> candidate_refuse -> valid
      const size_t a_valid1 =
          measure_allocs([&]() { (void)pick_offload_plan(*prices, make_single_key(8, 0), sc); });
      const size_t a_invalid =
          measure_allocs([&]() { (void)pick_offload_plan(*prices, make_single_key(17, 0), sc); });
      const bool eval_empty_after_invalid = sc.evaluated.empty();
      const size_t a_cand_ref =
          measure_allocs([&]() { (void)pick_offload_plan(*prices, make_single_key(15, 0), sc); });
      const bool missing_populated = sc.evaluated.size() == 2 && !sc.evaluated[1].missing.empty();
      const size_t a_valid2 =
          measure_allocs([&]() { (void)pick_offload_plan(*prices, make_single_key(8, 0), sc); });
      const size_t after_bytes = sc.allocated_bytes();

      check(a_valid1 == 0 && a_invalid == 0 && eval_empty_after_invalid && a_valid2 == 0,
            "interleaved valid/invalid_query do 0 allocs and clear evaluated");
      check(a_cand_ref <= 1 && missing_populated && after_bytes == warm_bytes,
            "candidate_refuse after early_refuse preserves warm missing capacity (allocs=" +
                std::to_string(a_cand_ref) + ", before=" + std::to_string(warm_bytes) +
                ", after=" + std::to_string(after_bytes) + ")");
    }
  }

  // Backlog 2: 40-layer, 256-expert reserve probe must stay bounded (~16.4 MiB) for 256 passes!
  {
    PickScratch sc16, sc256;
    sc16.reserve(4, 16, 32, 40, 256, 16, 2, 16);
    sc256.reserve(4, 16, 256, 40, 256, 16, 2, 256);
    const size_t b16 = sc16.allocated_bytes();
    const size_t b256 = sc256.allocated_bytes();
    constexpr size_t kLimitBytes = 24ULL << 20;  // strictly bounded near ~16.4 MiB, never 233 MiB!
    check(b16 < kLimitBytes && b256 < kLimitBytes && b256 <= b16 + (1ULL << 20),
          "40-layer 256-expert reserve bounded for 256 passes (b16=" + std::to_string(b16) +
              ", b256=" + std::to_string(b256) + ")");
  }
}

}  // namespace

int main() {
  test_ceil_oscillation_2_vs_3();
  test_interior_third_critical_path_and_tied_witnesses();
  test_fixed_path_nonlinear_leaf();
  test_context_boundary_tail31_and_charged_moves();
  test_finite_slot_vertical_and_cross_group_release();
  test_plain_whole_group_and_sampled_never_certified();
  test_missing_non_anchor_tail();
  test_two_rule_non_extrapolation();
  test_fused_refusals_zero_alloc_merge_and_joins();
  test_qsa_32k_residue_prefix_with_concurrent_ram();
  test_plain_compiled_stay_loan_and_missing_parity();
  test_coupled_floor_scalar_parity_fallthrough_and_ties();
  test_fast_runner_varying_ram_bytes_swap_order();
  test_residue_q3_and_disjoint_measured_block_qsa_32k();
  test_pick_scratch_zero_alloc_all_paths();
  test_fixed_context_pos_101_residue_and_coupled_floor();
  test_interior_context_101_ram_bytes_residue_coupled_and_affine();
  test_interleaved_refusal_capacity_and_bounded_40layer_scratch();

  std::cout << "plan_prices_test: " << g_checks << " checks, " << g_fails << " failures\n";
  return g_fails == 0 ? 0 : 1;
}
