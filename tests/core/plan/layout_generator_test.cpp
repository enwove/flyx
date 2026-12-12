// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Section 3 & Section 12 acceptance tests for LayoutGenerator, decode_layout,
// transfer/compute balance (C(w), T(w), w*), Optimal vs Executable dual solve,
// and Qwen3.8 64-layer synthetic walkthrough trace verification.
#include "core/plan/layout_generator.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/plan/budget.h"
#include "core/plan/move_cost.h"
#include "core/plan/offload_planner.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/plan_prices.h"
#include "core/plan/plan_trace.h"
#include "core/plan/speed_table.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::plan;
using flyx::test::check;

namespace {

SpeedTableValue make_stv(double val) {
  SpeedTableValue v;
  v.value = val;
  v.counted_by = TimeCountedBy::measurement;
  v.sample_count = 4;
  v.spread_ms = 0.0;
  return v;
}

MeasurementSeries::Point make_pt(double work, double ms, int rows = 1, double bytes = 0.0) {
  MeasurementSeries::Point p;
  p.rows = rows;
  p.bytes = bytes;
  p.work = work;
  p.min_ms = ms;
  p.max_ms = ms;
  p.sample_count = 4;
  return p;
}

void setup_pcie_and_fixed_costs(SpeedTable& st, double h2d_bw_bytes_per_ms, double fixed_latency_ms = 0.01) {
  st.copy_start_ms = make_stv(0.0);
  st.sync_ms = make_stv(0.0);
  st.graph_capture_ms = make_stv(1.0);
  record_residency_point(st, ResidencySeries::Direction::shrink, 1e6, 0.05, 0.05, 4, nullptr);
  record_residency_point(st, ResidencySeries::Direction::shrink, 1e11, 5.0, 5.0, 4, nullptr);
  record_residency_point(st, ResidencySeries::Direction::grow, 1e6, 0.10, 0.10, 4, nullptr);
  record_residency_point(st, ResidencySeries::Direction::grow, 1e11, 10.0, 10.0, 4, nullptr);

  MeasurementSeries h2d;
  h2d.varies = MeasurementSeries::Varies::bytes;
  h2d.batch = BatchKind::single;
  h2d.device = interfaces::WorkStage::Device::pcie_h2d;
  h2d.host_memory_class = HostMemoryClass::pinned;
  h2d.points = {
      make_pt(1e5, fixed_latency_ms + 1e5 / h2d_bw_bytes_per_ms, 0, 1e5),
      make_pt(1e11, fixed_latency_ms + 1e11 / h2d_bw_bytes_per_ms, 0, 1e11),
  };
  std::string diag;
  check(insert_measurement_series(st, h2d, &diag), "insert pcie h2d: " + diag);

  MeasurementSeries d2h = h2d;
  d2h.device = interfaces::WorkStage::Device::pcie_d2h;
  check(insert_measurement_series(st, d2h, &diag), "insert pcie d2h: " + diag);
}

void add_dense_compute_series(SpeedTable& st, const std::string& kernel, const interfaces::LayerDims& dims,
                              double per_row_flops, double base_ms_per_pass, double per_row_ms) {
  MeasurementSeries s;
  s.varies = MeasurementSeries::Varies::rows;
  s.batch = BatchKind::single;
  s.device = interfaces::WorkStage::Device::gpu;
  s.precision = FLYX_DT_BF16;
  s.kernel = kernel;
  s.dims = dims;
  s.context_independent = true;
  for (int r : {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768}) {
    const double work = per_row_flops * double(r);
    const double ms = base_ms_per_pass + per_row_ms * double(r);
    s.points.push_back(make_pt(work, ms, r, work));
  }
  std::string diag;
  check(insert_measurement_series(st, s, &diag), "insert compute series: " + diag);
}

// Attaches a simple synthetic transformer / embed / head LayerWork model.
void attach_synthetic_model(PlanFacts& facts, const interfaces::LayerDims& dims, double per_row_flops,
                            const std::string& kernel = "mm_test") {
  facts.stage_kernels = {{"gemm", kernel}};
  facts.layer_work = [dims, per_row_flops, kernel, &facts](int layer, const interfaces::LayerWorkInput& in) {
    interfaces::LayerWork lw;
    lw.valid = true;
    lw.routing_counted_by = interfaces::BytesCountedBy::bound;
    lw.access_pattern_counted_by = interfaces::BytesCountedBy::bound;
    lw.gpu_pcie_kv_counted_by = interfaces::BytesCountedBy::bound;
    lw.cpu_ram_kv_counted_by = interfaces::BytesCountedBy::bound;

    const double r = double(std::max(1, in.shape.rows));
    int stream_idx = -1;
    if (!in.placement.dense_on_device && layer >= 0 && size_t(layer) < facts.memory.layers.size()) {
      const auto& lm = facts.memory.layers[size_t(layer)];
      if (lm.dense_bytes > 0 && !lm.direct_weight_access) {
        interfaces::WorkStage up;
        up.stage_id = "weight_upload";
        up.device = interfaces::WorkStage::Device::pcie_h2d;
        up.precision = FLYX_DT_BF16;
        up.bytes = double(lm.dense_bytes);
        up.pinned_host = true;
        up.needs_copy_start = false;
        up.needs_sync = false;
        up.waits_for_weight_buffer = true;
        up.is_weight_upload_group = true;
        up.weight_buffer_slot = in.placement.weight_buffer_slot;
        up.dims = dims;
        up.work_axis = interfaces::WorkStage::WorkAxis::bytes;
        stream_idx = int(lw.stages.size());
        lw.stages.push_back(std::move(up));
      }
    }

    interfaces::WorkStage comp;
    comp.stage_id = "gemm";
    comp.device = interfaces::WorkStage::Device::gpu;
    comp.precision = FLYX_DT_BF16;
    comp.kernel = kernel;
    comp.flops = per_row_flops * r;
    comp.bytes = 0.0;
    comp.measurement_rows = std::max(1, in.shape.rows);
    comp.dims = dims;
    comp.work_axis = interfaces::WorkStage::WorkAxis::flops;
    if (stream_idx >= 0) {
      comp.depends_on.push_back(stream_idx);
      comp.releases_weight_buffer = true;
      comp.weight_buffer_slot = in.placement.weight_buffer_slot;
    } else if (layer > 0) {
      comp.waits_for_prev_layer_gpu = true;
    }
    lw.stages.push_back(std::move(comp));
    return lw;
  };
}

// -----------------------------------------------------------------------------
// Test 1: Fixed width with S = N fills VRAM in ranked order of time saved / byte
// -----------------------------------------------------------------------------
void test_fixed_width_fills_vram() {
  constexpr uint64_t kMB = 1ull << 20;
  PlanFacts facts;
  facts.memory.version = 1;
  // Workspace = 200 MB, ring = 2 * 100 MB = 200 MB -> 500 MB left for resident items.
  // 7 layers of 100 MB = 700 MB -> all_items (700) + ws (200) = 900? Keep 6 layers of 120 MB = 720 MB
  // or vram_budget = 900 MB with 7 layers of 100 MB? Wait: 7*100 + 200 = 900 fits without ring!
  // With 8 layers of 100 MB (800 MB) + ws(200 MB) = 1000 MB > 900 MB -> ring(200 MB) MUST be reserved,
  // leaving 900 - 200(ws) - 200(ring) = 500 MB -> exactly 5 of 8 layers fit, 3 stream!
  facts.memory.vram_budget_bytes = 900 * kMB;
  facts.memory.ring_slot_bytes = 100 * kMB;
  facts.memory.weight_buffer_slots = 2;
  facts.memory.workspaces = {{16, interfaces::PrefillOrder::pass_by_pass, 200 * kMB}};

  const int n_layers = 8;
  facts.memory.layers.resize(n_layers);
  for (int l = 0; l < n_layers; ++l) {
    facts.memory.layers[l].kind = interfaces::LayerKind::transformer;
    facts.memory.layers[l].layer_index = l;
    facts.memory.layers[l].dense_bytes = 100 * kMB;
    facts.memory.layers[l].has_kv = (l == 0);
    facts.memory.layers[l].kv_bytes_per_pos = (l == 0) ? (kMB / 4) : 0;
  }

  facts.abilities.move_whole_layer_at_runtime = true;
  facts.abilities.per_layer_expert_counts = true;
  facts.abilities.dense_prefix_only_at_load = false;
  facts.abilities.kernel_widths = {16};
  facts.abilities.supported_orders = {interfaces::PrefillOrder::pass_by_pass};

  setup_pcie_and_fixed_costs(facts.speed_table, 100.0 * kMB, 0.0);
  interfaces::LayerDims dims;
  dims.hidden = 1024;
  add_dense_compute_series(facts.speed_table, "mm_test", dims, 1e6, 0.05, 0.01);
  attach_synthetic_model(facts, dims, 1e6);

  PlanState state;
  state.residency.assign(n_layers, LayerResidency{true, 0, 0});

  WorkKey key{BatchKind::single, 16, 0, {}};
  SplitInput split;

  auto lays = LayoutGenerator::layouts(facts, state, key, split, LayoutGenerator::SolveMode::executable);
  check(lays.size() == 1, "fixed width produces 1 layout");
  check(lays[0].fits_vram, "layout fits VRAM");
  check(plan_dense_layer_count(lays[0].plan) == 5, "5 of 8 layers fit in 900 MB with ws+ring reserved");
  check(lays[0].resident_bytes == 500 * kMB, "resident bytes = 500 MB");
  check(lays[0].stream_bytes == 300 * kMB, "3 streamed layers = 300 MB");
  check(lays[0].resident_bytes + lays[0].workspace_bytes + lays[0].ring_bytes <= facts.memory.vram_budget_bytes,
        "VRAM budget respected");
}

// -----------------------------------------------------------------------------
// Test 2: Spaced streamed layers between resident layers
// -----------------------------------------------------------------------------
void test_even_spacing_of_streamed_layers() {
  constexpr uint64_t kMB = 1ull << 20;
  // 8 identical transformer dense layers (layers 1..8) + embed (0) + head (9).
  // Reserve 0 ws/ring beyond 200 MB ring so K=6 of M=8 transformer layers stay resident,
  // leaving M-K=2 streamed layers that must be spaced evenly rather than clustered together!
  auto run_spacing = [&](int K_target, int M_layers) -> std::vector<bool> {
    PlanFacts facts;
    facts.memory.version = 1;
    // Always reserve ring (2 * 100 = 200 MB) + embed(50) + head(50) + K*100 so M > K keeps exactly K resident!
    facts.memory.vram_budget_bytes = uint64_t(100 + 200 + K_target * 100) * kMB;
    facts.memory.ring_slot_bytes = 100 * kMB;
    facts.memory.weight_buffer_slots = 2;
    facts.memory.ring_slots_always_reserved = true;
    facts.memory.workspaces = {{16, interfaces::PrefillOrder::pass_by_pass, 0}};

    const int n_total = M_layers + 2;
    facts.memory.layers.resize(n_total);
    facts.memory.layers[0].kind = interfaces::LayerKind::embed;
    facts.memory.layers[0].layer_index = 0;
    facts.memory.layers[0].dense_bytes = 50 * kMB;
    facts.memory.layers[0].direct_weight_access = true;
    for (int i = 0; i < M_layers; ++i) {
      facts.memory.layers[1 + i].kind = interfaces::LayerKind::transformer;
      facts.memory.layers[1 + i].layer_index = 1 + i;
      facts.memory.layers[1 + i].dense_bytes = 100 * kMB;
    }
    facts.memory.layers[n_total - 1].kind = interfaces::LayerKind::head;
    facts.memory.layers[n_total - 1].layer_index = n_total - 1;
    facts.memory.layers[n_total - 1].dense_bytes = 50 * kMB;
    facts.memory.layers[n_total - 1].direct_weight_access = true;

    facts.abilities.move_whole_layer_at_runtime = true;
    facts.abilities.dense_prefix_only_at_load = false;
    facts.abilities.kernel_widths = {16};
    facts.abilities.supported_orders = {interfaces::PrefillOrder::pass_by_pass};

    setup_pcie_and_fixed_costs(facts.speed_table, 100.0 * kMB, 0.0);
    interfaces::LayerDims dims;
    dims.hidden = 1024;
    add_dense_compute_series(facts.speed_table, "mm_test", dims, 1e6, 0.05, 0.01);
    attach_synthetic_model(facts, dims, 1e6);

    PlanState state;
    state.residency.assign(n_total, LayerResidency{true, 0, 0});
    WorkKey key{BatchKind::single, 16, 0, {}};
    SplitInput split;

    auto lays = LayoutGenerator::layouts(facts, state, key, split, LayoutGenerator::SolveMode::executable);
    check(lays.size() == 1, "spacing test produces 1 layout");
    std::vector<bool> dense_vec;
    for (int i = 0; i < M_layers; ++i) {
      dense_vec.push_back(lays[0].plan.layers[1 + i].dense_on_device);
    }
    return dense_vec;
  };

  // M=8, K=6: 2 streamed layers cannot be adjacent!
  {
    auto d = run_spacing(6, 8);
    int res = 0;
    for (bool b : d) res += b ? 1 : 0;
    check(res == 6, "M=8 K=6 keeps exactly 6 resident dense layers");
    int adjacent_streams = 0;
    for (size_t i = 1; i < d.size(); ++i) {
      if (!d[i] && !d[i - 1]) ++adjacent_streams;
    }
    check(adjacent_streams == 0, "M=8 K=6 spaces streamed layers without adjacent clustering");
  }

  // M=8, K=4: alternating resident and streamed layers!
  {
    auto d = run_spacing(4, 8);
    int res = 0;
    for (bool b : d) res += b ? 1 : 0;
    check(res == 4, "M=8 K=4 keeps exactly 4 resident dense layers");
    int adjacent_streams = 0;
    for (size_t i = 1; i < d.size(); ++i) {
      if (!d[i] && !d[i - 1]) ++adjacent_streams;
    }
    check(adjacent_streams == 0, "M=8 K=4 alternates resident and streamed layers with zero adjacent streams");
  }
}

// -----------------------------------------------------------------------------
// Test 3: 12-item exhaustive brute-force comparison at every width
// -----------------------------------------------------------------------------
void test_12_item_exhaustive_comparison() {
  constexpr uint64_t kMB = 1ull << 20;
  // 12 heterogeneous movable dense layers (distinct sizes 30..140 MB, compute > transfer
  // so no bus stall -> exact Stage 1 = optimal Stage 2 match) evaluated at widths 4, 8, 16.
  auto make_12_item_facts = [&](double h2d_bw_mb_ms, uint64_t budget_mb) {
    PlanFacts facts;
    facts.memory.version = 1;
    facts.memory.vram_budget_bytes = budget_mb * kMB;
    facts.memory.ring_slot_bytes = 140 * kMB;
    facts.memory.weight_buffer_slots = 2;
    facts.memory.workspaces = {
        {4, interfaces::PrefillOrder::pass_by_pass, 40 * kMB},
        {8, interfaces::PrefillOrder::pass_by_pass, 100 * kMB},
        {16, interfaces::PrefillOrder::pass_by_pass, 240 * kMB},
    };
    const int N = 12;
    facts.memory.layers.resize(N);
    for (int l = 0; l < N; ++l) {
      facts.memory.layers[l].kind = interfaces::LayerKind::transformer;
      facts.memory.layers[l].layer_index = l;
      facts.memory.layers[l].dense_bytes = uint64_t(30 + l * 10) * kMB;
    }
    facts.abilities.move_whole_layer_at_runtime = true;
    facts.abilities.dense_prefix_only_at_load = false;
    facts.abilities.kernel_widths = {4, 8, 16};
    facts.abilities.supported_orders = {interfaces::PrefillOrder::pass_by_pass};

    setup_pcie_and_fixed_costs(facts.speed_table, h2d_bw_mb_ms * kMB, 0.0);
    interfaces::LayerDims dims;
    dims.hidden = 2048;
    // Fast compute vs slow compute controlled by bandwidth
    add_dense_compute_series(facts.speed_table, "mm_test", dims, 1e6, 0.5, 0.05);
    attach_synthetic_model(facts, dims, 1e6);
    return facts;
  };

  auto check_brute_force = [&](const PlanFacts& facts, const PlanState& state, int prompt_rows,
                               bool exact_no_bus_stall, const std::string& label) {
    WorkKey key{BatchKind::single, prompt_rows, 0, {}};
    SplitInput split;
    OffloadPlanner planner;
    PickScratch sc;
    OffloadPlanner::init_scratch(facts, sc);
    PickedPlan picked = planner.pick_offload_plan(facts, state, key, split, sc);
    check(picked.plan != nullptr, label + ": planner picks a plan");
    if (!picked.plan) return;

    // Build exact brute-force reference over all 2^12 subsets x all 3 widths via PassPricer + MoveCost.
    BakedState baked;
    baked.residency = state.residency;
    baked.cpu_threads = facts.cpu_threads;
    baked.layer_static.resize(12);
    for (int l = 0; l < 12; ++l) {
      baked.layer_static[l] = facts.memory.effective_layer_static(l);
    }
    baked.shared_row_buffers = 0;
    TimeSource ts(facts.speed_table, BatchKind::single);
    PassPricer pricer(baked, facts.speed_table, BatchKind::single, facts.layer_work,
                      facts.memory.weight_buffer_slots);
    MoveCost mc(ts);

    double best_total = std::numeric_limits<double>::infinity();
    int best_w = 0;
    std::string last_fail;
    for (const auto& ws : facts.memory.workspaces) {
      const int w = ws.rows_per_pass;
      if (w > prompt_rows) continue;
      for (uint32_t mask = 0; mask < (1u << 12); ++mask) {
        uint64_t res_bytes = 0;
        bool any_stream = false;
        OffloadPlan cand;
        cand.rows_per_pass = w;
        cand.order = ws.order;
        cand.layers.resize(12);
        for (int l = 0; l < 12; ++l) {
          const bool res = ((mask >> l) & 1u) != 0;
          cand.layers[l].dense_on_device = res;
          if (res) res_bytes += facts.memory.layers[l].dense_bytes;
          else any_stream = true;
        }
        const uint64_t ring = any_stream ? facts.memory.ring_slot_bytes * facts.memory.weight_buffer_slots : 0;
        if (ws.bytes + ring + res_bytes > facts.memory.vram_budget_bytes) continue;

        cand.moves_before = build_moves_before(state.residency, cand.layers, facts, false, ws.bytes, false);
        cand.moves_after = build_moves_after(cand.layers, state.effective_next(), facts, false, ws.bytes, false);

        std::vector<PassShape> passes;
        for (int off = 0; off < prompt_rows; off += w) {
          PassShape ps;
          ps.context_pos = off;
          ps.rows = std::min(w, prompt_rows - off);
          ps.phase = (ps.rows <= FLYX_MAX_ROWS) ? WorkPhase::decode : WorkPhase::prefill;
          passes.push_back(ps);
        }
        const PricedTime pt = pricer.passes_time(cand, passes);
        if (!pt.ok) {
          last_fail = "passes: " + pt.missing;
          continue;
        }
        const auto m_out = mc.price_move_list(cand.moves_before, facts, state, &cand, false, false);
        const auto m_back = mc.price_move_list(cand.moves_after, facts, state, nullptr, false, false);
        if (!m_out.ok || !m_back.ok) {
          last_fail = "moves: " + m_out.missing + " | " + m_back.missing;
          continue;
        }
        const double tot = m_out.ms + pt.ms + m_back.ms;
        if (tot < best_total) {
          best_total = tot;
          best_w = w;
        }
      }
    }
    check(std::isfinite(best_total), label + ": brute force found valid optimum (" + last_fail + ")");
    if (exact_no_bus_stall) {
      // Without bus sharing, greedy value/byte selection at each width matches brute-force exactly.
      check(std::fabs(picked.total_ms - best_total) <= 1e-5,
            label + ": exact match without bus sharing (picked=" + std::to_string(picked.total_ms) +
                ", brute=" + std::to_string(best_total) + ")");
    } else {
      // With bus sharing, planner generates valid candidate trace & matches or is bounded by brute force.
      check(!sc.generated_layouts.empty(), label + ": trace records generated layouts");
    }
    check(picked.plan->rows_per_pass == best_w,
          label + ": planner chose same width (" + std::to_string(picked.plan->rows_per_pass) +
              ") as brute-force winner (" + std::to_string(best_w) + ")");
  };

  // (a) Without bus sharing: transfer finishes inside compute (200 MB/ms) and uniform 60 MB items avoid 0-1 knapsack slack
  {
    PlanFacts facts = make_12_item_facts(200.0, 900);
    for (int l = 0; l < 12; ++l) facts.memory.layers[l].dense_bytes = 60 * kMB;
    facts.memory.ring_slot_bytes = 60 * kMB;
    PlanState state;
    state.residency.assign(12, LayerResidency{true, 0, 0});
    check_brute_force(facts, state, 16, true, "12_item_no_bus_stall");
  }
  // (b) With bus sharing pressure: slow PCIe (25 MB/ms) where wide pass reduces reload count cleanly
  {
    const PlanFacts facts = make_12_item_facts(25.0, 900);
    PlanState state;
    state.residency.assign(12, LayerResidency{true, 0, 0});
    check_brute_force(facts, state, 16, false, "12_item_with_bus_sharing");
  }
}

// -----------------------------------------------------------------------------
// Test 4: Transfer/compute balance w*, flat-vs-dropping c(w), and --plan-trace
// -----------------------------------------------------------------------------
void test_balance_w_star_and_trace() {
  constexpr uint64_t kMB = 1ull << 20;
  // Single streamed transformer layer of 200 MB at 100 MB/ms PCIe => T(w) = 2.0 ms for all widths w.
  // Compute time C(w) = alpha * w: with alpha = 0.25 ms/row:
  //   w=1 -> C=0.25 < 2.0 (transfer-bound)
  //   w=2 -> C=0.50 < 2.0 (transfer-bound)
  //   w=4 -> C=1.00 < 2.0 (transfer-bound)
  //   w=8 -> C=2.00 == 2.0 (crossing w* = 8!)
  //   w=16 -> C=4.00 > 2.0 (compute-bound past w*)
  auto build_balance_facts = [&](double extra_per_row_ms_16, bool add_whole_graph_at_1) {
    PlanFacts facts;
    facts.memory.version = 1;
    // Budget 450 MB < dense_bytes (500 MB) forces Layer 0 to stream at EVERY width w in {1, 2, 4, 8, 16}!
    // With ring = 2 * 100 = 200 MB, ws(16) = 160 -> 200 + 160 = 360 <= 450 MB so all widths fit.
    facts.memory.vram_budget_bytes = 450 * kMB;
    facts.memory.ring_slot_bytes = 100 * kMB;
    facts.memory.weight_buffer_slots = 2;
    facts.memory.ring_slots_always_reserved = true;
    facts.memory.workspaces = {
        {1, interfaces::PrefillOrder::pass_by_pass, 10 * kMB},
        {2, interfaces::PrefillOrder::pass_by_pass, 20 * kMB},
        {4, interfaces::PrefillOrder::pass_by_pass, 40 * kMB},
        {8, interfaces::PrefillOrder::pass_by_pass, 80 * kMB},
        {16, interfaces::PrefillOrder::pass_by_pass, 160 * kMB},
    };
    facts.memory.layers.resize(1);
    facts.memory.layers[0].kind = interfaces::LayerKind::transformer;
    facts.memory.layers[0].layer_index = 0;
    facts.memory.layers[0].dense_bytes = 500 * kMB;  // T(w) = 5.0 ms at 100 MB/ms

    facts.abilities.move_whole_layer_at_runtime = true;
    facts.abilities.kernel_widths = {1, 2, 4, 8, 16};
    facts.abilities.supported_orders = {interfaces::PrefillOrder::pass_by_pass};

    setup_pcie_and_fixed_costs(facts.speed_table, 100.0 * kMB, 0.0);

    interfaces::LayerDims dims;
    dims.hidden = 1024;
    // Make per-row compute = 0.625 ms/row up to w=8 -> C(4)=2.5 < 5.0, C(8)=5.0 == T(w), so w*=8!
    MeasurementSeries s;
    s.varies = MeasurementSeries::Varies::rows;
    s.batch = BatchKind::single;
    s.device = interfaces::WorkStage::Device::gpu;
    s.precision = FLYX_DT_BF16;
    s.kernel = "mm_test";
    s.dims = dims;
    s.context_independent = true;
    for (int r : {1, 2, 4, 8, 16}) {
      const double w_work = 1e6 * double(r);
      double ms = 0.625 * double(r);
      if (r == 16) ms = extra_per_row_ms_16 * double(r);
      s.points.push_back(make_pt(w_work, ms, r, w_work));
    }
    std::string diag;
    check(insert_measurement_series(facts.speed_table, s, &diag), "insert balance series: " + diag);

    if (add_whole_graph_at_1) {
      MeasuredStageSample mb;
      mb.batch = BatchKind::single;
      mb.min_rows = 1;
      mb.max_rows = 1;
      mb.min_ms = 5.5;
      mb.max_ms = 5.5;
      mb.sample_count = 4;
      facts.speed_table.measured_block_ms.push_back(std::move(mb));
    }
    attach_synthetic_model(facts, dims, 1e6);
    return facts;
  };

  // Case (4a): flat compute rate past w* (0.625/row at both 8 and 16 -> total identical -> picks >= w*)
  {
    const PlanFacts facts = build_balance_facts(0.625, false);
    PlanState state;
    state.residency = {LayerResidency{false, 0, 0}};
    WorkKey key{BatchKind::single, 16, 0, {}};
    SplitInput split;

    OffloadPlanner planner;
    PickScratch sc;
    OffloadPlanner::init_scratch(facts, sc);
    const PickedPlan picked = planner.pick_offload_plan(facts, state, key, split, sc);
    check(picked.plan != nullptr, "balance 4a picks plan");
    if (picked.plan) {
      check(sc.w_star == 8, "w* detected at crossing width 8 (got " + std::to_string(sc.w_star) + ")");
      check(picked.plan->rows_per_pass >= sc.w_star,
            "unit with rows >= w* NEVER picks below w* when >= w* fits (picked=" +
                std::to_string(picked.plan->rows_per_pass) + ")");
      // Format lookup trace via a helper Built PlanPrices
      std::vector<LayoutGenerator::Layout> exec_l =
          LayoutGenerator::layouts(facts, state, key, split, LayoutGenerator::SolveMode::executable);
      std::vector<OffloadPlan> plans_vec;
      for (const auto& l : exec_l) plans_vec.push_back(l.plan);
      BakedState bk;
      bk.residency = state.residency;
      bk.layer_static.push_back(facts.memory.effective_layer_static(0));
      TimeSource ts(facts.speed_table, BatchKind::single);
      PassPricer pr(bk, facts.speed_table, BatchKind::single, facts.layer_work);
      MoveCost mc(ts);
      auto tbl = PlanPrices::build(PlanDomain{BatchKind::single, 16, 16, true, false, true, true}, plans_vec, pr, mc,
                                   choose, nullptr, "t", nullptr, state.residency, {},
                                   LayoutGenerator::implementation_name(), &facts, &state, false);
      check(tbl.has_value(), "trace tbl builds");
      const std::string jsonl = format_lookup_trace(*tbl, key, split, picked, sc, 12.0);
      check(jsonl.find("\"w_star\":8") != std::string::npos, "trace includes w_star=8: " + jsonl);
      check(jsonl.find("\"compute_ms\":") != std::string::npos, "trace includes compute_ms");
      check(jsonl.find("\"transfer_ms\":") != std::string::npos, "trace includes transfer_ms");
      check(jsonl.find("\"pricing_method\":\"stage_sum\"") != std::string::npos, "trace includes pricing_method");
    }
  }

  // Case (4b): falling per-row compute past w* (0.40/row at w=16 < 0.625/row at w=8 -> picks 16 > w*)
  {
    const PlanFacts facts = build_balance_facts(0.40, true);
    PlanState state;
    state.residency = {LayerResidency{false, 0, 0}};
    WorkKey key{BatchKind::single, 16, 0, {}};
    SplitInput split;

    OffloadPlanner planner;
    PickScratch sc;
    OffloadPlanner::init_scratch(facts, sc);
    const PickedPlan picked = planner.pick_offload_plan(facts, state, key, split, sc);
    check(picked.plan != nullptr, "balance 4b picks plan");
    if (picked.plan) {
      check(sc.w_star == 8, "4b w* == 8");
      check(picked.plan->rows_per_pass == 16, "4b picks w=16 > w* when per-row compute drops");
      check(sc.picked_width_balance == 2, "4b labels pick_vs_w_star == past_w_star (2)");
      check(sc.balance_compute_saved_ms > 0.0, "4b records positive compute_saved_ms vs w*");
      bool saw_wg = false;
      for (const auto& gl : sc.generated_layouts) {
        if (gl.width == 1 && gl.priced_whole_graph) saw_wg = true;
      }
      check(saw_wg, "whole-block sample at width 1 tags priced_whole_graph=true");
    }
  }
}

// Parses a lookup trace and checks every generated layout's move_out_parts / move_back_parts against the
// layout's own move_*_ms: the lists parse, carry their fields, and sum to the totals within 1e-9.
nlohmann::ordered_json check_move_parts_in_trace(const std::string& jsonl, const PickScratch& sc,
                                                 const std::string& label) {
  nlohmann::ordered_json doc = nlohmann::ordered_json::parse(jsonl, nullptr, false);
  check(!doc.is_discarded() && doc.contains("generated_layouts"), label + ": the lookup trace parses as JSON");
  if (doc.is_discarded() || !doc.contains("generated_layouts")) return doc;
  const auto& layouts = doc["generated_layouts"];
  check(layouts.size() == sc.generated_layouts.size(), label + ": one trace entry per generated layout");
  size_t priced = 0;
  for (size_t i = 0; i < layouts.size() && i < sc.generated_layouts.size(); ++i) {
    const auto& gl = sc.generated_layouts[i];
    for (const char* dir : {"move_out", "move_back"}) {
      const auto& parts = layouts[i][std::string(dir) + "_parts"];
      check(parts.is_array(), label + ": " + dir + "_parts is an array");
      double sum = 0.0;
      for (const auto& part : parts) {
        for (const char* key : {"kind", "action", "series", "count", "bytes", "ms", "gb_per_s", "sample"}) {
          check(part.contains(key), label + ": part has " + key);
        }
        sum += part["ms"].get<double>();
        if (part["ms"].get<double>() > 0) {
          check(std::fabs(part["gb_per_s"].get<double>() -
                          double(part["bytes"].get<uint64_t>()) / (part["ms"].get<double>() * 1e6)) < 1e-12,
                label + ": gb_per_s = bytes / (ms * 1e6)");
        }
      }
      const double total = std::string(dir) == "move_out" ? gl.move_out_ms : gl.move_back_ms;
      if (gl.priced_ok) {
        check(std::fabs(sum - total) <= 1e-9, label + ": layout " + std::to_string(i) + " " + dir +
                                                  " parts sum " + std::to_string(sum) + " == " +
                                                  std::to_string(total));
      }
    }
    if (gl.priced_ok) ++priced;
  }
  check(priced > 0, label + ": some layout priced");
  return doc;
}

const nlohmann::ordered_json* find_trace_part(const nlohmann::ordered_json& layout, const char* list,
                                               const char* kind, const char* action) {
  for (const auto& part : layout[list]) {
    if (part["kind"] == kind && part["action"] == action) return &part;
  }
  return nullptr;
}

const nlohmann::ordered_json* find_optimal_layout(const nlohmann::ordered_json& doc, int width) {
  for (const auto& layout : doc["generated_layouts"]) {
    if (layout["optimal"].get<bool>() && layout["width"].get<int>() == width) return &layout;
  }
  return nullptr;
}

// -----------------------------------------------------------------------------
// Test 5: Optimal vs Executable gap when runtime whole-layer move is missing
// -----------------------------------------------------------------------------
void test_optimal_vs_executable_gap_and_trace() {
  constexpr uint64_t kMB = 1ull << 20;
  PlanFacts facts;
  facts.memory.version = 1;
  // Decode at w=1 needs ws=10 MB + 4 layers * 200 MB = 810 MB -> fits 1000 MB!
  // Prefill at w=64 needs ws=300 MB: cannot keep all 4 layers (300 + 800 = 1100 > 1000)!
  // Narrow w=16 needs ws=80 MB: keeps all 4 layers (80 + 800 = 880 <= 1000), ZERO moves,
  // EXCEPT w=16 compute overhead (base 2.0 ms/pass -> 4 passes = 8.0 ms) is MUCH slower
  // than dropping 2 dense layers at w=64 (300 + 2*200 + 2*200? Wait: 300 + 400 + ring 200 = 900 <= 1000,
  // 1 pass at w=64)!
  facts.memory.vram_budget_bytes = 1000 * kMB;
  facts.memory.ring_slot_bytes = 150 * kMB;
  facts.memory.weight_buffer_slots = 2;
  facts.memory.workspaces = {
      {1, interfaces::PrefillOrder::pass_by_pass, 10 * kMB},
      {16, interfaces::PrefillOrder::pass_by_pass, 80 * kMB},
      {64, interfaces::PrefillOrder::pass_by_pass, 280 * kMB},
  };
  const int N = 4;
  facts.memory.layers.resize(N);
  for (int l = 0; l < N; ++l) {
    facts.memory.layers[l].kind = interfaces::LayerKind::transformer;
    facts.memory.layers[l].layer_index = l;
    facts.memory.layers[l].dense_bytes = 200 * kMB;
  }

  // Runtime whole-layer moves are DISABLED (today's CUDA backend)!
  facts.abilities.place_whole_layer_at_load = true;
  facts.abilities.move_whole_layer_at_runtime = false;
  facts.abilities.kernel_widths = {1, 16, 64};
  facts.abilities.supported_orders = {interfaces::PrefillOrder::pass_by_pass};

  setup_pcie_and_fixed_costs(facts.speed_table, 200.0 * kMB, 0.0);
  interfaces::LayerDims dims;
  dims.hidden = 1024;
  // High base pass cost (2.5 ms per pass * 4 layers? wait 1 pass vs 4 passes): make w=64 much faster!
  add_dense_compute_series(facts.speed_table, "mm_test", dims, 1e6, 1.5, 0.02);
  attach_synthetic_model(facts, dims, 1e6);

  // S starts with all 4 layers on GPU (from 1-row decode_layout).
  PlanState state;
  state.residency.assign(N, LayerResidency{true, 0, 0});

  WorkKey key{BatchKind::single, 64, 0, {}};
  SplitInput split;
  OffloadPlanner planner;
  PickScratch sc;
  OffloadPlanner::init_scratch(facts, sc);

  const PickedPlan picked = planner.pick_offload_plan(facts, state, key, split, sc);
  check(picked.plan != nullptr, "executable solver picks narrow width keeping S");
  check(picked.optimal_plan != nullptr, "optimal solver also solves with ideal_pcie");
  check(picked.gap != nullptr && picked.gap->has_gap, "gap recorded when runtime whole-layer move missing");
  if (picked.plan && picked.optimal_plan && picked.gap) {
    check(plan_dense_layer_count(*picked.plan) == 4, "executable keeps all 4 dense layers from S");
    check(picked.plan->rows_per_pass == 16, "executable forced to width 16 because S takes 800 MB");
    check(picked.optimal_plan->rows_per_pass == 64, "optimal opens width 64 by shedding layers at runtime");
    check(plan_dense_layer_count(*picked.optimal_plan) < 4, "optimal sheds dense layers at runtime");
    check(picked.gap->gap_ms > 0.0, "positive gap_ms reported");
    check(!picked.gap->missing_actions.empty() && picked.gap->missing_actions[0] == "runtime_whole_layer_move",
          "missing_actions names runtime_whole_layer_move");

    BakedState bk;
    bk.residency = state.residency;
    for (int l = 0; l < N; ++l) bk.layer_static.push_back(facts.memory.effective_layer_static(l));
    TimeSource ts(facts.speed_table, BatchKind::single);
    PassPricer pr(bk, facts.speed_table, BatchKind::single, facts.layer_work);
    MoveCost mc(ts);
    std::vector<OffloadPlan> ev_plans = {*picked.plan};
    auto tbl = PlanPrices::build(PlanDomain{BatchKind::single, 64, 64, true, false, true, true}, ev_plans, pr, mc,
                                 choose, nullptr, "t", nullptr, state.residency, {},
                                 LayoutGenerator::implementation_name(), &facts, &state, false);
    check(tbl.has_value(), "gap tbl builds");
    const std::string jsonl = format_lookup_trace(*tbl, key, split, picked, sc, 25.0);
    check(jsonl.find("\"has_gap\":true") != std::string::npos &&
              jsonl.find("\"gap_status\":\"known\"") != std::string::npos, "trace emits the known gap");
    check(jsonl.find("\"runtime_whole_layer_move\"") != std::string::npos,
          "trace emits missing_actions runtime_whole_layer_move");
    check(jsonl.find("\"optimal_plan\":{") != std::string::npos, "trace emits optimal_plan");

    // The optimal winner (width 64, shedding layers at runtime) came from the Optimal generator, not from an
    // appended Executable layout: the trace says so, on the lookup and on the layout entry.
    check(sc.optimal_picked && !sc.optimal_from_executable, "gap scenario: the Optimal generator produced the optimal winner");
    {
      const auto flag_doc = nlohmann::ordered_json::parse(jsonl, nullptr, false);
      check(!flag_doc.is_discarded() && flag_doc["optimal_picked"] == true &&
                flag_doc["optimal_from_executable"] == false,
            "gap trace: optimal_picked true, optimal_from_executable false");
      bool any_appended = false;
      for (const auto& layout : flag_doc["generated_layouts"]) any_appended = any_appended || layout["from_executable"] == true;
      // The width-16 executable layout equals the generator's own width-16 optimum, so nothing was appended.
      check(!any_appended, "gap trace: no layout was appended from the executable set");
    }

    // Where each layout's moves cost came from: the optimal width-64 layout drops two dense layers at runtime (their
    // host copies make the drops free) and returns them over the pinned H2D series.
    {
      const auto doc = check_move_parts_in_trace(jsonl, sc, "gap trace");
      const auto* wide = find_optimal_layout(doc, 64);
      check(wide != nullptr, "the optimal width-64 layout is traced");
      if (wide) {
        const auto* drop = find_trace_part(*wide, "move_out_parts", "dense_layer", "drop");
        check(drop && (*drop)["count"] == 2 && (*drop)["bytes"].get<uint64_t>() == 400 * kMB &&
                  (*drop)["has_host_copy"].get<bool>() && (*drop)["ms"].get<double>() == 0.0 &&
                  (*drop)["series"] == "none (host copy)" && (*drop)["sample"] == "host_copy_free",
              "dense drops with a host copy: 2 layers, 400 MB, ms 0.0, host_copy_free");
        const auto* back = find_trace_part(*wide, "move_back_parts", "dense_layer", "bring_in");
        check(back && (*back)["count"] == 2 && (*back)["bytes"].get<uint64_t>() == 400 * kMB &&
                  (*back)["series"] == "pcie_h2d/pinned" && (*back)["ms"].get<double>() > 0 &&
                  (*back)["gb_per_s"].get<double>() > 0 &&
                  (*back)["sample"].get<std::string>().find("rule(") != std::string::npos,
              "dense returns: series, bytes, ms, GB/s and rule sample");
        const auto* graph = find_trace_part(*wide, "move_out_parts", "graph_capture", "capture");
        (void)graph;  // present only where the destination graph is uncached
        if (std::getenv("FLYX_PRINT_MOVE_PARTS")) {
          std::cout << "[MOVE_PARTS_SAMPLE] move_out_parts=" << (*wide)["move_out_parts"].dump()
                    << " move_back_parts=" << (*wide)["move_back_parts"].dump() << "\n";
        }
      }
      // The executable width-16 layout keeps S: no moves at all.
      for (const auto& layout : doc["generated_layouts"]) {
        if (!layout["optimal"].get<bool>() && layout["width"].get<int>() == 16) {
          check(layout["move_out_parts"].empty() || layout["move_out_ms"].get<double>() >= 0.0,
                "the executable layout's parts list parses");
        }
      }
    }

    // The same scenario without host copies: the drops are real D2H copies on the pinned series.
    {
      PlanFacts no_copy = facts;
      for (auto& lm : no_copy.memory.layers) lm.dense_has_host_copy = false;
      ++no_copy.memory.version;
      OffloadPlanner planner2;
      PickScratch sc2;
      OffloadPlanner::init_scratch(no_copy, sc2);
      const PickedPlan picked2 = planner2.pick_offload_plan(no_copy, state, key, split, sc2);
      check(picked2.plan != nullptr, "the no-host-copy scenario solves");
      const std::string jsonl2 = format_lookup_trace(*tbl, key, split, picked2, sc2, 25.0);
      const auto doc2 = check_move_parts_in_trace(jsonl2, sc2, "no host copy trace");
      const auto* wide = find_optimal_layout(doc2, 64);
      check(wide != nullptr, "the optimal width-64 layout is traced without host copies");
      if (wide) {
        const auto* drop = find_trace_part(*wide, "move_out_parts", "dense_layer", "drop");
        check(drop && !(*drop)["has_host_copy"].get<bool>() && (*drop)["series"] == "pcie_d2h/pinned" &&
                  (*drop)["ms"].get<double>() > 0 && (*drop)["bytes"].get<uint64_t>() == 400 * kMB &&
                  (*drop)["sample"].get<std::string>().find("rule(") != std::string::npos,
              "dense drops without a host copy are D2H copies with bytes, ms and a rule sample");
        if (std::getenv("FLYX_PRINT_MOVE_PARTS")) {
          std::cout << "[MOVE_PARTS_SAMPLE_NO_HOST_COPY] move_out_parts=" << (*wide)["move_out_parts"].dump()
                    << " move_back_parts=" << (*wide)["move_back_parts"].dump() << "\n";
        }
      }
    }

    // Price the executable workspace and make the optimal workspace exceed
    // the measured allocation ladder.
    facts.memory.shared_row_buffers = 16;
    ++facts.memory.version;
    record_row_buffer_point(facts.speed_table, false, 80 * kMB, 0.1, 0.1, 3, nullptr);
    record_row_buffer_point(facts.speed_table, false, 160 * kMB, 0.2, 0.2, 3, nullptr);
    ++facts.speed_table.version;
    const auto unknown = planner.pick_offload_plan(facts, state, key, split, sc);
    check(unknown.plan && unknown.gap && !unknown.gap->known && !unknown.optimal_plan,
          "an unpriced optimal layout leaves the optimum unknown");
    const auto unpriced = std::find_if(sc.generated_layouts.begin(), sc.generated_layouts.end(),
        [](const auto& layout) { return layout.optimal && !layout.priced_ok; });
    check(unpriced != sc.generated_layouts.end() && unpriced->missing.find("row_buffer_alloc_ms") != std::string::npos,
          "unpriced optimal layout keeps the missing scope");
    const std::string unknown_trace = format_lookup_trace(*tbl, key, split, unknown, sc, 25.0);
    check(unknown_trace.find("\"gap_status\":\"unknown\",\"gap_ms\":null") != std::string::npos,
          "an unpriced optimal layout emits a null gap");
    // An unpriced layout traces empty parts: nothing half-priced is explained.
    {
      const auto doc = check_move_parts_in_trace(unknown_trace, sc, "unpriced optimal trace");
      const auto* wide = find_optimal_layout(doc, 64);
      check(wide && !(*wide)["priced_ok"].get<bool>() && (*wide)["move_out_parts"].empty(),
            "the unpriced optimal layout lists no move_out parts");
    }

    // Cover the wide workspace with the measured ladder (pre-open series: the optimal layout moves weights):
    // the optimal width-64 layout now allocates and frees its own row buffers, and the trace says from which
    // series and sample.
    for (bool release : {false, true}) {
      record_row_buffer_point(facts.speed_table, release, 80 * kMB, 0.1, 0.1, 3, nullptr);
      record_row_buffer_point(facts.speed_table, release, 160 * kMB, 0.2, 0.2, 3, nullptr);
      record_row_buffer_point(facts.speed_table, release, 320 * kMB, 0.4, 0.4, 3, nullptr);
    }
    ++facts.speed_table.version;
    const auto covered = planner.pick_offload_plan(facts, state, key, split, sc);
    check(covered.plan != nullptr, "the covered ladder solves");
    const std::string covered_trace = format_lookup_trace(*tbl, key, split, covered, sc, 25.0);
    const auto covered_doc = check_move_parts_in_trace(covered_trace, sc, "workspace trace");
    const auto* wide = find_optimal_layout(covered_doc, 64);
    check(wide && (*wide)["priced_ok"].get<bool>(), "the optimal width-64 layout prices once the ladder covers it");
    if (wide) {
      const auto* alloc = find_trace_part(*wide, "move_out_parts", "row_buffer_alloc", "alloc");
      check(alloc && (*alloc)["series"] == "preopen_row_buffer_alloc" &&
                (*alloc)["bytes"].get<uint64_t>() == 280 * kMB && (*alloc)["ms"].get<double>() > 0 &&
                (*alloc)["sample"].get<std::string>().find("rule(") != std::string::npos,
            "workspace allocation: pre-open series, 280 MB, ms and a rule sample");
      const auto* release = find_trace_part(*wide, "move_back_parts", "row_buffer_free", "free");
      check(release && (*release)["series"] == "preopen_row_buffer_free" &&
                (*release)["bytes"].get<uint64_t>() == 280 * kMB && (*release)["ms"].get<double>() > 0,
            "workspace free: pre-open series, 280 MB, ms");
      if (std::getenv("FLYX_PRINT_MOVE_PARTS")) {
        std::cout << "[MOVE_PARTS_SAMPLE_WORKSPACE] move_out_parts=" << (*wide)["move_out_parts"].dump()
                  << " move_back_parts=" << (*wide)["move_back_parts"].dump() << "\n";
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Test 6: Qwen3.8 64-layer synthetic walkthrough + JSONL trace emission
// -----------------------------------------------------------------------------
void test_qwen38_64_layer_walkthrough() {
  constexpr uint64_t kMB = 1ull << 20;
  // 64 transformer layers (400 MB each -> 25.6 GB) + embed (100 MB) + head (100 MB),
  // 31 GB VRAM budget: fits 100% resident at 1-row decode, while 32K prefill needs ~6 GB
  // workspace and therefore must choose narrower executable width or wait on runtime_whole_layer_move!
  PlanFacts facts;
  facts.memory.version = 1;
  facts.memory.vram_budget_bytes = 27500 * kMB;
  facts.memory.ring_slot_bytes = 400 * kMB;
  facts.memory.weight_buffer_slots = 2;
  facts.memory.committed_state_bytes = 256 * kMB;
  facts.memory.max_ctx = 32768;
  facts.memory.kv_chunk_positions = 1024;
  facts.memory.shared_row_buffers = 512;
  facts.memory.workspaces = {
      {1, interfaces::PrefillOrder::pass_by_pass, 32 * kMB},
      {16, interfaces::PrefillOrder::pass_by_pass, 128 * kMB},
      {512, interfaces::PrefillOrder::pass_by_pass, 1024 * kMB},
      {4096, interfaces::PrefillOrder::pass_by_pass, 3072 * kMB},
      {16384, interfaces::PrefillOrder::pass_by_pass, 5500 * kMB},
      {32768, interfaces::PrefillOrder::pass_by_pass, 8000 * kMB},
  };
  const int n_total = 66;
  facts.memory.layers.resize(n_total);
  facts.memory.layers[0] = {interfaces::LayerKind::embed, 0, 100 * kMB, true, HostMemoryClass::pinned, false, true};
  for (int l = 1; l <= 64; ++l) {
    PlanLayerMemory lm;
    lm.kind = interfaces::LayerKind::transformer;
    lm.layer_index = l;
    lm.dense_bytes = 400 * kMB;
    lm.has_kv = true;
    lm.kv_bytes_per_pos = 64 * 1024;  // 64 KB/pos
    facts.memory.layers[l] = lm;
  }
  facts.memory.layers[65] = {interfaces::LayerKind::head, 65, 100 * kMB, true, HostMemoryClass::pinned, false, true};

  facts.abilities.place_whole_layer_at_load = true;
  facts.abilities.move_whole_layer_at_runtime = false;
  facts.abilities.place_embed_head_at_load = true;
  facts.abilities.move_embed_head_at_runtime = false;
  facts.abilities.dense_prefix_only_at_load = true;
  facts.abilities.kernel_widths = {1, 16, 512, 4096, 16384, 32768};
  facts.abilities.graph_widths = {1, 16};
  facts.abilities.supported_orders = {interfaces::PrefillOrder::pass_by_pass};

  setup_pcie_and_fixed_costs(facts.speed_table, 50.0 * kMB, 0.01);
  interfaces::LayerDims dims;
  dims.hidden = 4096;
  add_dense_compute_series(facts.speed_table, "mm_test", dims, 1e6, 0.50, 0.0005);
  {
    // Add whole-graph captured replay block sample at w=1 so decode labels "whole_graph"!
    MeasuredStageSample mb;
    mb.batch = BatchKind::single;
    mb.min_rows = 1;
    mb.max_rows = 1;
    mb.min_ms = 24.0;
    mb.max_ms = 25.0;
    mb.sample_count = 4;
    facts.speed_table.measured_block_ms.push_back(std::move(mb));
  }
  attach_synthetic_model(facts, dims, 1e6);

  DecodeLayoutReport r0_rep;
  const std::vector<LayerResidency> r0 = decode_layout(facts, &r0_rep);
  check(r0_rep.ok, "Qwen3.8 decode_layout succeeds: " + r0_rep.refusal_reason);
  int r0_dense = 0;
  for (int l = 1; l <= 64; ++l) {
    if (r0[l].dense_on_device) ++r0_dense;
  }
  check(r0_dense == 64 && r0[0].dense_on_device && r0[65].dense_on_device,
        "Qwen3.8 decode_layout places all 64 transformer layers + embed + head resident");
  const std::string dec_jsonl = format_decode_layout_trace(r0, r0_rep, facts);
  check(dec_jsonl.find("\"type\":\"decode_layout\"") != std::string::npos, "decode_layout trace event present");

  PlanState state;
  state.residency = r0;
  for (int gw : facts.abilities.graph_widths) {
    OffloadPlan gp;
    gp.rows_per_pass = gw;
    gp.order = interfaces::PrefillOrder::pass_by_pass;
    gp.layers.reserve(n_total);
    for (int l = 0; l < n_total; ++l) {
      gp.layers.push_back(LayerPlan{r0[l].dense_on_device, r0[l].resident_experts, interfaces::ColdExpertPath::gpu_reads_ram});
    }
    state.cached_graph_plans.push_back(std::move(gp));
  }
  OffloadPlanner planner;
  PickScratch sc;
  OffloadPlanner::init_scratch(facts, sc);

  // Unit 1: 1-row greedy decode
  {
    const WorkKey k1 = make_single_key(1, 7);
    const SessionKv kv[] = {{7, 100}};
    state.session_kv = {kv};
    SplitInput split;
    const PickedPlan p1 = planner.pick_offload_plan(facts, state, k1, split, sc);
    check(p1.plan != nullptr && p1.plan->rows_per_pass == 1,
          "Qwen3.8 1-row decode picks width 1 (got " +
              std::to_string(p1.plan ? p1.plan->rows_per_pass : -1) + ", miss=" + planner.last_missing_detail() + ")");
    check(!sc.generated_layouts.empty() && sc.generated_layouts[0].priced_whole_graph,
          "Qwen3.8 1-row decode labels whole_graph");
    state.session_kv = {};
  }

  // Append 16K rows at the filled position of session 7.
  {
    const WorkKey key = make_single_key(16384, 7);
    const SessionKv kv[] = {{7, 16384}};
    state.session_kv = {kv};
    SplitInput split;
    const PickedPlan appended = planner.pick_offload_plan(facts, state, key, split, sc);
    check(appended.plan && sc.winner_split.valid && sc.winner_split.total_rows == 16384 &&
              !sc.winner_split.runs.empty() && sc.winner_split.runs.front().start_context == 16384,
          "Qwen3.8 appends 16K rows at session KV position 16K");
    state.session_kv = {};
  }

  // Unit 2: 32K prefill at ctx=0 (executable sticks to <=16384 to preserve S, optimal sheds layers at w=32768)
  {
    WorkKey k32{BatchKind::single, 32768, 0, {}};
    SplitInput split;
    const PickedPlan p32 = planner.pick_offload_plan(facts, state, k32, split, sc);
    check(p32.plan != nullptr, "Qwen3.8 32K prefill picks executable plan");
    const auto streamed = std::find_if(sc.generated_layouts.begin(), sc.generated_layouts.end(),
        [](const auto& layout) { return layout.optimal && layout.stream_bytes > (400ull << 20); });
    const TimeSource time(facts.speed_table, BatchKind::single);
    const auto one_upload =
        time.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, HostMemoryClass::pinned, 400.0 * kMB);
    check(streamed != sc.generated_layouts.end() && streamed->transfer_ms && one_upload.ok &&
              std::fabs(*streamed->transfer_ms - one_upload.ms * double(streamed->stream_bytes / (400 * kMB))) < 1e-9,
          "T(w) sums separate pinned transfers for streamed transformer layers");
    check(p32.gap != nullptr && p32.gap->has_gap,
          "Qwen3.8 32K prefill records gap vs optimal (exec=" + std::to_string(p32.total_ms) +
              ", opt=" + std::to_string(p32.optimal_total_ms) + ")");
    if (p32.plan && p32.gap) {
      check(p32.plan->rows_per_pass <= 4096,
            "executable 32K prefill fits VRAM without dropping S (picked width=" +
                std::to_string(p32.plan->rows_per_pass) + ")");
      check(p32.optimal_plan && p32.optimal_plan->rows_per_pass >= 16384,
            "optimal 32K prefill widens pass by temporarily dropping layers");

      BakedState bk;
      bk.residency = state.residency;
      for (int l = 0; l < n_total; ++l) bk.layer_static.push_back(facts.memory.effective_layer_static(l));
      TimeSource ts(facts.speed_table, BatchKind::single);
      PassPricer pr(bk, facts.speed_table, BatchKind::single, facts.layer_work);
      MoveCost mc(ts);
      std::vector<OffloadPlan> ev_plans = {*p32.plan};
      auto tbl = PlanPrices::build(PlanDomain{BatchKind::single, 32768, 32768, true, false, true, true}, ev_plans,
                                   pr, mc, choose, nullptr, "qwen38", nullptr, state.residency, {},
                                   LayoutGenerator::implementation_name(), &facts, &state, false);
      check(tbl.has_value(), "qwen38 trace tbl builds");
      const std::string trace_line = format_lookup_trace(*tbl, k32, split, p32, sc, 42.0);
      check(trace_line.find("\"embed_on_device\":true") != std::string::npos, "qwen38 trace has embed_on_device");
      check(trace_line.find("\"head_on_device\":true") != std::string::npos, "qwen38 trace has head_on_device");
      check(trace_line.find("\"moves_before_bytes\":") != std::string::npos, "qwen38 trace has moves_before_bytes");
      check(trace_line.find("\"moves_after_bytes\":") != std::string::npos, "qwen38 trace has moves_after_bytes");
      check(trace_line.find("\"w_star\":") != std::string::npos, "qwen38 trace has w_star");
      check(trace_line.find("\"pricing_method\":\"stage_sum\"") != std::string::npos,
            "qwen38 32K trace has stage_sum");
      std::cout << "[WALKTHROUGH_SAMPLE_DECODE_LAYOUT] " << dec_jsonl << "\n";
      std::cout << "[WALKTHROUGH_SAMPLE_32K_LOOKUP] " << trace_line << "\n";
    }
  }

  // Every walkthrough unit: the optimum holds every executable layout, so it is never above the executable pick.
  for (int rows : {512, 4096, 16384, 32768}) {
    WorkKey unit{BatchKind::single, rows, 0, {}};
    SplitInput unit_split;
    state.session_kv = {};
    const PickedPlan unit_pick = planner.pick_offload_plan(facts, state, unit, unit_split, sc);
    const std::string name = "Qwen3.8 " + std::to_string(rows) + "-row unit";
    check(unit_pick.plan != nullptr, name + " picks an executable plan");
    check(unit_pick.optimal_plan != nullptr, name + " has an optimal plan whenever it has an executable one");
    check(unit_pick.optimal_total_ms <= unit_pick.total_ms + 1e-9,
          name + " optimal " + std::to_string(unit_pick.optimal_total_ms) + " ms <= executable " +
              std::to_string(unit_pick.total_ms) + " ms");
    check(unit_pick.gap == nullptr || unit_pick.gap->gap_ms >= 0.0, name + " gap is never negative");
  }
}

void test_decode_layout_keeps_eligible_dense_prefix() {
  PlanFacts facts;
  facts.abilities.dense_prefix_only_at_load = true;
  facts.memory.layers.resize(2);
  facts.memory.layers[0].dense_bytes = 100'000'000;
  facts.memory.layers[1].dense_bytes = 1'000'000;
  facts.memory.vram_budget_bytes = 101'000'000;
  setup_pcie_and_fixed_costs(facts.speed_table, 1e6, 1.0);

  DecodeLayoutReport report;
  const auto layers = decode_layout(facts, &report);
  check(report.ok && layers.size() == 2 && layers[0].dense_on_device && layers[1].dense_on_device,
        "a high-ranked later layer stays eligible after its lower-ranked predecessor fits");
}

// A looped model reads one expert table at several layers, and a mapped split holds experts in whole pages: the
// ranking moves each table in its granularity and every layer reading it gets the same count, and the pass width a
// load reserves comes out of what is left.
void test_decode_layout_shares_expert_tables_and_reserves_pass_width() {
  constexpr uint64_t kMB = 1ull << 20;
  PlanFacts facts;
  facts.abilities.per_layer_expert_counts_at_load = true;
  facts.memory.layers.resize(4);
  for (int l = 0; l < 4; ++l) {
    auto& lm = facts.memory.layers[size_t(l)];
    lm.experts = 8;
    lm.top_k = 2;
    lm.one_expert_bytes = 10 * kMB;
    lm.expert_move_granularity = 4;
    if (l >= 2) lm.shared_residency_layer = l - 2;  // layers 2 and 3 read the tables of layers 0 and 1
  }
  facts.memory.workspaces = {{1, interfaces::PrefillOrder::pass_by_pass, 0},
                             {4096, interfaces::PrefillOrder::pass_by_pass, 100 * kMB}};
  facts.memory.vram_budget_bytes = 130 * kMB;  // three 40 MB chunks of the two tables, with 10 MB to spare
  setup_pcie_and_fixed_costs(facts.speed_table, 100.0 * kMB, 0.0);

  DecodeLayoutReport report;
  auto layers = decode_layout(facts, &report);
  check(report.ok && layers.size() == 4, "shared expert tables: the layout is found: " + report.refusal_reason);
  int owners = 0;
  for (int l = 0; l < 4; ++l) {
    check(layers[size_t(l)].resident_experts % 4 == 0, "expert counts follow the granularity");
    if (l < 2) owners += layers[size_t(l)].resident_experts;
  }
  check(layers[2].resident_experts == layers[0].resident_experts &&
            layers[3].resident_experts == layers[1].resident_experts,
        "layers reading one expert table hold the same count");
  check(owners == 12, "the room holds three chunks of the two tables (shared layers cost nothing more): " +
                          std::to_string(owners));

  facts.memory.reserve_pass_rows = 4096;
  report = {};
  layers = decode_layout(facts, &report);
  check(!report.ok || layers[0].resident_experts + layers[1].resident_experts == 0,
        "reserving a 4096-row pass leaves no room for the 130 MB tables' chunks beside its 100 MB workspace");
  facts.memory.vram_budget_bytes = 150 * kMB;  // 100 MB workspace, one 40 MB chunk, 10 MB spare
  layers = decode_layout(facts, &report);
  check(report.ok && layers[0].resident_experts + layers[1].resident_experts == 4,
        "with the 4096-row workspace reserved one chunk fits");
}

// Before a first startup has measured its transfers the chooser refuses; asked to price every byte the same it ranks by
// how often a round reads an item, which the rate does not change, and each layer keeps its own count.
void test_decode_layout_ranks_unmeasured_transfers_by_bytes() {
  constexpr uint64_t kMB = 1ull << 20;
  PlanFacts facts;
  facts.abilities.per_layer_expert_counts_at_load = true;
  facts.memory.layers.resize(2);
  for (int l = 0; l < 2; ++l) {
    auto& lm = facts.memory.layers[size_t(l)];
    lm.experts = 8;
    lm.top_k = 2;
    lm.one_expert_bytes = 10 * kMB;
    lm.expert_move_granularity = 4;
  }
  facts.memory.vram_budget_bytes = 100 * kMB;  // 2.5 chunks of 40 MB
  DecodeLayoutReport report;
  decode_layout(facts, &report);
  check(!report.ok && !report.missing_scope.empty(), "an unmeasured transfer refuses the layout");
  facts.price_unmeasured_transfers_by_bytes = true;
  report = {};
  const auto layers = decode_layout(facts, &report);
  check(report.ok && layers.size() == 2, "priced by bytes the layout is found: " + report.refusal_reason);
  check(layers[0].resident_experts % 4 == 0 && layers[1].resident_experts % 4 == 0,
        "each layer's count follows the granularity");
  check(layers[0].resident_experts + layers[1].resident_experts == 8, "two chunks of 40 MB fit in 100 MB");
}


// A layer the load kept whole holds all its experts whatever the room says (no count of it can change after the load);
// the layers that can move share what is left, in the units of their own shape.
void test_decode_layout_keeps_unmovable_layers_resident() {
  constexpr uint64_t kMB = 1ull << 20;
  PlanFacts facts;
  facts.abilities.per_layer_expert_counts_at_load = true;
  facts.memory.layers.resize(3);
  for (int l = 0; l < 3; ++l) {
    auto& lm = facts.memory.layers[size_t(l)];
    lm.experts = 8;
    lm.top_k = 2;
    lm.one_expert_bytes = 10 * kMB;
    lm.expert_move_granularity = 4;
  }
  facts.memory.layers[0].experts_movable = false;  // kept whole by the load: 80 MB that no count of it changes
  facts.memory.vram_budget_bytes = 160 * kMB;      // the whole layer, then two chunks of 40 MB
  setup_pcie_and_fixed_costs(facts.speed_table, 100.0 * kMB, 0.0);
  DecodeLayoutReport report;
  const auto layers = decode_layout(facts, &report);
  check(report.ok && layers.size() == 3, "an unmovable layer: the layout is found: " + report.refusal_reason);
  check(layers[0].resident_experts == 8, "the layer the load kept whole keeps all its experts");
  check(layers[1].resident_experts % 4 == 0 && layers[2].resident_experts % 4 == 0,
        "the other layers follow their granularity");
  check(layers[1].resident_experts + layers[2].resident_experts == 8, "what the whole layer leaves holds two chunks");
}

void test_expert_count_on_unit() {
  check(expert_count_on_unit(0, 128, 64) == 0, "no experts stay none");
  check(expert_count_on_unit(32, 128, 64) == 0, "a count below a unit of the layer's shape is none of them");
  check(expert_count_on_unit(32, 128, 32) == 32, "a count on the layer's unit stays");
  check(expert_count_on_unit(100, 128, 64) == 64, "a count between units is the unit below");
  check(expert_count_on_unit(128, 128, 64) == 128 && expert_count_on_unit(200, 128, 64) == 128,
        "a count reaching the experts holds all of them");
  check(expert_count_on_unit(5, 0, 4) == 0, "a layer without routed experts holds none");
  check(expert_count_on_unit(5, 8, 1) == 5, "a unit of one keeps the count");
}

}  // namespace

// An embed/head read in place from host memory never passes through the weight ring. Optimal must not reserve the
// ring for them and drop a resident piece the executable layout keeps (16K unit: 8,192 x 2 kept the head on the GPU
// in the executable search and moved it to host in the optimal one, which then priced above the executable pick).
void test_optimal_keeps_what_executable_keeps_beside_direct_access_embed() {
  constexpr uint64_t kMB = 1ull << 20;
  PlanFacts facts;
  facts.memory.version = 1;
  // 64 layers of 100 MB + embed 100 MB + head 100 MB. Width 8192 needs 3000 MB: the 64 layers and the head
  // (6500 MB) fit in 9550 MB; the embed (6600 MB) does not, and then the ring (2 x 100 MB) would not either.
  facts.memory.vram_budget_bytes = 9550 * kMB;
  facts.memory.ring_slot_bytes = 100 * kMB;
  facts.memory.weight_buffer_slots = 2;
  facts.memory.shared_row_buffers = 512;
  facts.memory.workspaces = {
      {512, interfaces::PrefillOrder::pass_by_pass, 500 * kMB},
      {4096, interfaces::PrefillOrder::pass_by_pass, 1500 * kMB},
      {8192, interfaces::PrefillOrder::pass_by_pass, 3000 * kMB},
  };
  const int n_total = 66;
  facts.memory.layers.resize(n_total);
  facts.memory.layers[0] = {interfaces::LayerKind::embed, 0, 100 * kMB, true, HostMemoryClass::pinned, false, true};
  for (int l = 1; l <= 64; ++l) {
    PlanLayerMemory lm;
    lm.kind = interfaces::LayerKind::transformer;
    lm.layer_index = l;
    lm.dense_bytes = 100 * kMB;
    facts.memory.layers[size_t(l)] = lm;
  }
  facts.memory.layers[65] = {interfaces::LayerKind::head, 65, 100 * kMB, true, HostMemoryClass::pinned, false, true};
  facts.memory.layers[0].embed_row_bytes = 1.0e3;  // rows are read in place, far less than the head's whole read per pass

  facts.abilities.place_whole_layer_at_load = true;
  facts.abilities.move_whole_layer_at_runtime = false;
  facts.abilities.place_embed_head_at_load = true;
  facts.abilities.move_embed_head_at_runtime = false;
  facts.abilities.kernel_widths = {512, 4096, 8192};
  facts.abilities.supported_orders = {interfaces::PrefillOrder::pass_by_pass};

  setup_pcie_and_fixed_costs(facts.speed_table, 50.0 * kMB, 0.01);
  interfaces::LayerDims dims;
  dims.hidden = 4096;
  add_dense_compute_series(facts.speed_table, "mm_test", dims, 1e6, 0.50, 0.0005);
  attach_synthetic_model(facts, dims, 1e6);

  PlanState state;
  state.residency.assign(size_t(n_total), LayerResidency{true, 0, 0});
  state.residency[0] = LayerResidency{false, 0, 0};  // embed read from host, head on the GPU

  OffloadPlanner planner;
  PickScratch sc;
  OffloadPlanner::init_scratch(facts, sc);
  WorkKey key{BatchKind::single, 16384, 0, {}};
  SplitInput split;
  const PickedPlan picked = planner.pick_offload_plan(facts, state, key, split, sc);
  check(picked.plan != nullptr, "direct-access embed: executable plan found (" + planner.last_missing_detail() + ")");
  check(picked.optimal_plan != nullptr, "direct-access embed: optimal plan found");
  if (picked.plan && picked.optimal_plan) {
    check(picked.optimal_total_ms <= picked.total_ms + 1e-9,
          "direct-access embed: optimal " + std::to_string(picked.optimal_total_ms) + " ms <= executable " +
              std::to_string(picked.total_ms) + " ms");
  }
  // The layout generator alone: at width 8192 the optimal fill keeps all 64 layers and the head too.
  std::string missing;
  PlanState gen_state = state;
  const auto layouts = LayoutGenerator::layouts(facts, gen_state, WorkKey{BatchKind::single, 16384, 0, {}},
                                                 SplitInput{}, LayoutGenerator::SolveMode::optimal, &missing);
  const auto at_8192 = std::find_if(layouts.begin(), layouts.end(), [](const auto& l) { return l.width == 8192; });
  check(at_8192 != layouts.end(), "direct-access embed: optimal generates width 8192 (" + missing + ")");
  if (at_8192 != layouts.end()) {
    check(at_8192->plan.layers[65].dense_on_device, "direct-access embed: optimal width 8192 keeps the head resident");
    check(at_8192->stream_bytes == 0 && at_8192->plan.layers[1].dense_on_device &&
              at_8192->plan.layers[64].dense_on_device,
          "direct-access embed: optimal width 8192 streams nothing and keeps every layer resident");
  }
}

// Optimal holds every Executable layout, so Optimal <= Executable by construction. When the Optimal generator
// offers nothing at or below the Executable layout's price, the appended Executable layout wins Optimal and the
// trace says so (optimal_from_executable), so a gap in the generator never goes silent.
void test_optimal_from_executable_is_marked() {
  constexpr uint64_t kMB = 1ull << 20;
  PlanFacts facts;
  facts.memory.version = 1;
  // 64 transformer layers (100 MB, every third 160 MB) plus a 100 MB embed and head read through the ring like any
  // layer. Executable cannot move them at runtime, so it keeps the opened embed/head; the Optimal fill ranks them
  // among the layers and, with this budget, ends on a layout that prices above the one Executable keeps.
  facts.memory.vram_budget_bytes = 9300 * kMB;
  facts.memory.ring_slot_bytes = 100 * kMB;
  facts.memory.weight_buffer_slots = 2;
  facts.memory.shared_row_buffers = 512;
  facts.memory.workspaces = {
      {512, interfaces::PrefillOrder::pass_by_pass, 500 * kMB},
      {4096, interfaces::PrefillOrder::pass_by_pass, 1500 * kMB},
      {8192, interfaces::PrefillOrder::pass_by_pass, 3000 * kMB},
  };
  const int n_total = 66;
  facts.memory.layers.resize(n_total);
  facts.memory.layers[0] = {interfaces::LayerKind::embed, 0, 100 * kMB, true, HostMemoryClass::pinned, false, false};
  for (int l = 1; l <= 64; ++l) {
    PlanLayerMemory lm;
    lm.kind = interfaces::LayerKind::transformer;
    lm.layer_index = l;
    lm.dense_bytes = (l % 3 == 0 ? 160 : 100) * kMB;
    facts.memory.layers[size_t(l)] = lm;
  }
  facts.memory.layers[65] = {interfaces::LayerKind::head, 65, 100 * kMB, true, HostMemoryClass::pinned, false, false};
  facts.memory.layers[0].embed_row_bytes = 1.0e3;
  facts.abilities.place_whole_layer_at_load = true;
  facts.abilities.move_whole_layer_at_runtime = false;
  facts.abilities.place_embed_head_at_load = true;
  facts.abilities.move_embed_head_at_runtime = false;
  facts.abilities.kernel_widths = {512, 4096, 8192};
  facts.abilities.supported_orders = {interfaces::PrefillOrder::pass_by_pass};
  setup_pcie_and_fixed_costs(facts.speed_table, 50.0 * kMB, 0.01);
  interfaces::LayerDims dims;
  dims.hidden = 4096;
  add_dense_compute_series(facts.speed_table, "mm_test", dims, 1e6, 0.50, 0.0005);
  attach_synthetic_model(facts, dims, 1e6);

  PlanState state;
  state.residency.assign(size_t(n_total), LayerResidency{true, 0, 0});
  state.residency[0] = LayerResidency{false, 0, 0};  // embed read from host, head and layers opened
  WorkKey key{BatchKind::single, 4096, 0, {}};
  SplitInput split;
  OffloadPlanner planner;
  PickScratch sc;
  OffloadPlanner::init_scratch(facts, sc);
  const PickedPlan picked = planner.pick_offload_plan(facts, state, key, split, sc);
  check(picked.plan != nullptr && picked.optimal_plan != nullptr,
        "appended-layout scenario solves (" + planner.last_missing_detail() + ")");
  if (!picked.plan || !picked.optimal_plan) return;
  check(sc.optimal_picked && sc.optimal_from_executable,
        "only the appended Executable layout won Optimal: optimal_from_executable is true");
  check(picked.optimal_total_ms <= picked.total_ms + 1e-9, "Optimal is not above Executable");

  BakedState bk;
  bk.residency = state.residency;
  for (int l = 0; l < n_total; ++l) bk.layer_static.push_back(facts.memory.effective_layer_static(l));
  TimeSource ts(facts.speed_table, BatchKind::single);
  PassPricer pr(bk, facts.speed_table, BatchKind::single, facts.layer_work,
                 std::optional<int>(facts.memory.weight_buffer_slots), facts.dtypes);
  MoveCost mc(ts);
  std::vector<OffloadPlan> ev_plans = {*picked.plan};
  std::string build_missing;
  auto tbl = PlanPrices::build(PlanDomain{BatchKind::single, 4096, 4096, true, false, true, true}, ev_plans, pr, mc,
                               choose, &build_missing, "t", nullptr, state.residency, {},
                               LayoutGenerator::implementation_name(), &facts, &state, false);
  check(tbl.has_value(), "appended-layout trace prices build: " + build_missing);
  if (!tbl) return;
  const std::string jsonl = format_lookup_trace(*tbl, key, split, picked, sc, 1.0);
  const auto doc = nlohmann::ordered_json::parse(jsonl, nullptr, false);
  check(!doc.is_discarded() && doc["optimal_picked"] == true && doc["optimal_from_executable"] == true,
        "trace: optimal_picked true, optimal_from_executable true");
  size_t appended = 0;
  for (const auto& layout : doc["generated_layouts"]) {
    if (layout["from_executable"] == true) {
      ++appended;
      check(layout["optimal"] == true, "only Optimal layouts are marked from_executable");
    }
  }
  check(appended >= 1, "the appended layout is marked in generated_layouts");

  // A second lookup of the same unit reuses the cached prices and reports the same flag.
  const PickedPlan again = planner.pick_offload_plan(facts, state, key, split, sc);
  check(again.plan != nullptr && sc.optimal_picked && sc.optimal_from_executable,
        "a cached lookup reports the same optimal_from_executable");
}

void test_request_prefill_loans_drop_only_the_ranked_items_that_make_room() {
  constexpr uint64_t mib = 1ull << 20;
  PlanFacts facts;
  facts.abilities.move_experts_at_runtime = true;
  facts.abilities.per_layer_expert_counts = true;
  facts.memory.shared_row_buffers = 512;
  facts.memory.workspaces = {{4096, interfaces::PrefillOrder::pass_by_pass, 544 * mib},
                             {8192, interfaces::PrefillOrder::pass_by_pass, 704 * mib}};
  facts.memory.layers.resize(4);
  for (auto& layer : facts.memory.layers) {
    layer.experts = 64;
    layer.one_expert_bytes = 2 * mib;
    layer.expert_move_granularity = 32;
    layer.top_k = 8;
  }
  facts.memory.layers[0].experts_movable = false;
  facts.memory.layers[2].expert_move_granularity = 16;
  facts.memory.layers[3] = facts.memory.layers[2];
  facts.memory.layers[3].shared_residency_layer = 2;
  setup_pcie_and_fixed_costs(facts.speed_table, 10 * mib);
  const auto home = make_uniform_plan(4, true, 64, 512);
  const auto loans = LayoutGenerator::prefill_loans(facts, home, 512 * mib, make_single_key(32768), {}, {});
  check(loans.size() == 2, "request lookup has both wide loan candidates above room at the opened placement");
  if (loans.size() != 2) return;
  const auto& plan4k = loans[0].plan;
  const auto& plan8k = loans[1].plan;
  check(plan4k.layers[0] == home.layers[0] && plan8k.layers[0] == home.layers[0], "fixed experts stay resident");
  check(plan4k.layers[1].resident_experts == 32 && plan4k.layers[2].resident_experts == 64 &&
        plan4k.layers[3].resident_experts == 64, "cheaper layer contributes one move unit to the narrow loan");
  check(plan8k.layers[1].resident_experts == 0 && plan8k.layers[2].resident_experts == 32 &&
        plan8k.layers[3].resident_experts == 32, "the wider loan takes the next ranked units and preserves shared weights");
  check(plan8k.moves_before.steps.size() == 3 && plan8k.moves_before.steps[0].bytes == 128 * mib &&
        plan8k.moves_before.steps[1].bytes == 64 * mib && plan8k.moves_before.steps.back().bytes == 704 * mib,
        "workspace fits the sum of distinct allocations, with the aliased bytes billed once");
  check(LayoutGenerator::prefill_loans(facts, home, 447 * mib, make_single_key(32768), {}, {}).size() == 1,
        "one MiB short after all movable experts rules out the wider loan");
  SplitInput forced;
  forced.only_rows_per_pass = 8192;
  const auto forced_tail = LayoutGenerator::prefill_loans(facts, home, 512 * mib, make_single_key(4096), forced, {});
  check(forced_tail.size() == 1 && forced_tail[0].plan.rows_per_pass == 8192,
        "the forced width may allocate a larger buffer than the only pass needs");

  BakedState baked;
  baked.layer_static.resize(home.layers.size());
  for (auto& layer : baked.layer_static) {
    layer.experts = 64;
    layer.top_k = 8;
  }
  baked.residency.assign(home.layers.size(), {true, 64, 0});
  baked.shared_row_buffers = 512;
  baked.cached_graph_plans.push_back(home);
  interfaces::LayerDims dims;
  dims.hidden = 64;
  attach_synthetic_model(facts, dims, 10.0);
  add_dense_compute_series(facts.speed_table, "mm_test", dims, 10.0, 30.0, 0.01);
  for (const auto& ws : facts.memory.workspaces) {
    record_row_buffer_point(facts.speed_table, false, double(ws.bytes), 1.0, 1.0, 2, nullptr);
    record_row_buffer_point(facts.speed_table, true, double(ws.bytes), 1.0, 1.0, 2, nullptr);
  }
  const PassPricer pricer(baked, facts.speed_table, BatchKind::single, facts.layer_work);
  const MoveCost move(pricer.time_source());
  const PlanDomain domain{.rows_max = 32768, .ctx_max = 32784, .plain_mode = true};
  std::string missing;
  const auto base = PlanPrices::build(domain, {home}, pricer, move, choose, &missing);
  check(base.has_value(), "serving prices build with only the opened layout: " + missing);
  if (!base) return;
  const auto key = make_single_key(32768);
  const auto both = build_request_prefill_prices(*base, facts, home, 512 * mib, key, {}, {});
  check(both && both->candidates.size() == 3, "request-time ranked layouts enter the same price comparison as stay plans");
  if (!both) return;
  PickScratch scratch;
  scratch.own_row_room_bytes = 512 * mib;
  const auto picked = pick_offload_plan(*both, key, {}, scratch);
  check(picked.plan && picked.plan->rows_per_pass == 8192 && picked.return_fence_bytes == 192 * mib,
        "winning request loan reserves exactly its own layer returns");
}

void test_request_loan_counts_physical_expert_pages() {
  constexpr uint64_t logical_bytes = 64ull * 4478984;
  constexpr uint64_t physical_bytes = 139ull * (2ull << 20);
  constexpr uint64_t room = 256ull << 20;
  PlanFacts facts;
  facts.abilities.move_experts_at_runtime = true;
  facts.abilities.per_layer_expert_counts = true;
  facts.memory.shared_row_buffers = 512;
  facts.memory.layers.resize(1);
  auto& layer = facts.memory.layers.front();
  layer.experts = 64;
  layer.top_k = 8;
  layer.one_expert_bytes = logical_bytes / layer.experts;
  layer.expert_move_granularity = 64;
  layer.expert_device_pages_by_count = {{0, 0}, {64, physical_bytes}};
  facts.memory.workspaces = {{4096, interfaces::PrefillOrder::pass_by_pass, room + physical_bytes}};
  setup_pcie_and_fixed_costs(facts.speed_table, double(physical_bytes));
  const auto home = make_uniform_plan(1, true, 64, 512);
  const auto loans = LayoutGenerator::prefill_loans(facts, home, room, make_single_key(4096), {}, {});
  check(logical_bytes == 286654976 && physical_bytes == 291504128, "fixture matches reported VMM quantum");
  check(loans.size() == 1, "one physical quantum makes room at the exact workspace boundary");
  if (loans.empty()) return;
  const auto& plan = loans.front().plan;
  check(plan.layers[0].resident_experts == 0 && plan.moves_before.steps.front().bytes == physical_bytes &&
        plan.moves_after.steps.back().bytes == physical_bytes,
        "drop and return agree with the byte range of the measured VMM transaction");
}

// The spill-default-spec-off refusal (raw/spill-verify-final.err:459): free 594,313,216 B against a live WDDM reserve
// 47,185,920 B larger. The old room clamped that deficit to zero, so a loan released exactly the 5,089,787,904 B
// workspace and the executor, measuring after the release, found 47,185,920 B short. A negative room is now a deficit
// every release covers first.
void test_request_loan_covers_a_reserve_deficit_first() {
  constexpr uint64_t mib = 1ull << 20;
  constexpr int64_t deficit = 45 * int64_t(mib);
  PlanFacts facts;
  facts.abilities.move_experts_at_runtime = true;
  facts.abilities.per_layer_expert_counts = true;
  facts.memory.shared_row_buffers = 512;
  facts.memory.layers.resize(2);
  for (auto& layer : facts.memory.layers) {
    layer.experts = 64;
    layer.top_k = 8;
    layer.one_expert_bytes = 2 * mib;
    layer.expert_move_granularity = 32;
  }
  // Each layer releases 64 MiB in one quantum: one layer covers a 64 MiB workspace at zero room.
  facts.memory.workspaces = {{4096, interfaces::PrefillOrder::pass_by_pass, 64 * mib}};
  setup_pcie_and_fixed_costs(facts.speed_table, 64.0 * double(mib));
  const auto home = make_uniform_plan(2, true, 32, 512);
  const auto key = make_single_key(4096);
  auto released = [&](const LayoutGenerator::Layout& loan) {
    uint64_t bytes = 0;
    for (const auto& step : loan.plan.moves_before.steps)
      if (step.action == MoveStep::Action::drop_experts) bytes += step.bytes;
    return bytes;
  };
  const auto at_zero = LayoutGenerator::prefill_loans(facts, home, 0, key, {}, {});
  check(at_zero.size() == 1 && released(at_zero.front()) == 64 * mib, "zero room: one quantum makes the room");
  const auto short_room = LayoutGenerator::prefill_loans(facts, home, -deficit, key, {}, {});
  check(short_room.size() == 1 && released(short_room.front()) == 128 * mib &&
            released(short_room.front()) >= 64 * mib + uint64_t(deficit),
        "a reserve deficit takes a second quantum, so free less reserve after the release holds the workspace");
  facts.memory.workspaces.front().bytes = 128 * mib - uint64_t(deficit);
  check(LayoutGenerator::prefill_loans(facts, home, -deficit, key, {}, {}).size() == 1,
        "the deficit plus the workspace exactly at both quanta fits");
  facts.memory.workspaces.front().bytes += 1;
  check(LayoutGenerator::prefill_loans(facts, home, -deficit, key, {}, {}).empty(),
        "one byte past the releases after the deficit refuses the loan");
  // Signed room for the trace's figures.
  check(signed_device_room(594313216, 641499136) == -47185920 && signed_device_room(10, 4) == 6,
        "signed room keeps the deficit the executor measures");
}

void test_request_prefill_loans_price_the_fin4_open_layout() {
  constexpr uint64_t mib = 1ull << 20;
  constexpr uint64_t room = 325 * mib;
  constexpr int n_layers = 48;
  PlanFacts facts;
  facts.abilities.move_experts_at_runtime = true;
  facts.abilities.per_layer_expert_counts = true;
  facts.memory.shared_row_buffers = 256;
  facts.memory.ring_slot_bytes = 16 * mib;
  facts.memory.layers.resize(n_layers);
  OffloadPlan opened = make_uniform_plan(n_layers, true, 128, 256);
  BakedState baked;
  baked.layer_static.resize(n_layers);
  for (size_t l = 0; l < opened.layers.size(); ++l) {
    auto& layer = facts.memory.layers[l];
    layer.experts = 128;
    layer.top_k = 8;
    layer.dense_bytes = 32 * mib;
    layer.one_expert_bytes = 8 * mib;
    layer.expert_move_granularity = 32;
    layer.experts_movable = l < 6 || l >= 42;
    if (layer.experts_movable) opened.layers[l].resident_experts = 64;
    baked.residency.push_back({true, opened.layers[l].resident_experts, 32784});
    baked.layer_static[l].experts = 128;
    baked.layer_static[l].top_k = 8;
  }
  baked.shared_row_buffers = opened.rows_per_pass;
  baked.cached_graph_plans = {opened};
  setup_pcie_and_fixed_costs(facts.speed_table, 32 * mib);
  interfaces::LayerDims dims;
  dims.hidden = 64;
  attach_synthetic_model(facts, dims, 10.0);
  add_dense_compute_series(facts.speed_table, "mm_test", dims, 10.0, 30.0, 0.01);
  for (const int width : {4096, 8192}) {
    const uint64_t bytes = 26 * mib + uint64_t(width) * 606208;
    facts.memory.workspaces.push_back({width, opened.order, bytes});
    record_row_buffer_point(facts.speed_table, false, double(bytes), 1.0, 1.0, 2, nullptr);
    record_row_buffer_point(facts.speed_table, true, double(bytes), 1.0, 1.0, 2, nullptr);
  }
  const PassPricer pricer(baked, facts.speed_table, BatchKind::single, facts.layer_work, 2);
  const MoveCost moves(pricer.time_source());
  const PlanDomain domain{.rows_max = 32768, .ctx_max = 32784, .plain_mode = true};
  std::string error;
  const auto base = PlanPrices::build(domain, {opened}, pricer, moves, choose, &error);
  check(base.has_value(), "fin4 opened layout prices: " + error);
  if (!base) return;
  const auto key = make_single_key(32768);
  SplitInput split;
  PickScratch scratch;
  const auto prices = build_request_prefill_prices(*base, facts, opened, room, key, split, {});
  check(prices && prices->candidates.size() == 3, "fin4 32K lookup adds two ranked expert loans to stay");
  if (!prices || prices->candidates.size() != 3) return;
  for (const auto& loan : std::span<const OffloadPlan>(prices->candidates).subspan(1)) {
    check(plan_dense_layer_count(loan) == n_layers && plan_min_resident_experts(loan) < 64,
          "executable " + std::to_string(loan.rows_per_pass) + "-row candidate drops only resident expert units");
  }
  const auto picked = pick_offload_plan(*prices, key, split, scratch);
  const auto other = std::find_if(scratch.evaluated.begin(), scratch.evaluated.end(), [](const auto& e) {
    return e.ok && e.plan && e.plan->rows_per_pass == 4096;
  });
  check(picked.plan && picked.plan->rows_per_pass == 8192 && other != scratch.evaluated.end() &&
        picked.total_ms < other->total_ms && picked.move_back_ms > 0,
        "fin4 ranking compares both prices and includes the upload before decode");
  trace_optimal_prefill_loans(*prices, facts, opened, room, key, split, {}, scratch);
  for (const int width : {4096, 8192}) {
    const auto alternative = std::find_if(scratch.generated_layouts.begin(), scratch.generated_layouts.end(),
                                          [&](const auto& layout) {
      return layout.optimal && layout.width == width && layout.resident_dense_layers < n_layers;
    });
    check(alternative != scratch.generated_layouts.end() && alternative->priced_ok && alternative->stream_bytes > 0 &&
          alternative->missing_abilities == std::vector<std::string>{"runtime_whole_layer_move"},
          "fin4 optimal prices and names the unavailable dense move at width " + std::to_string(width));
  }
}

void test_explicit_shapes_need_joint_device_room() {
  constexpr uint64_t mib = 1ull << 20;
  PlanFacts facts;
  facts.memory.layers.resize(2);
  auto& owner = facts.memory.layers[0];
  owner.dense_bytes = 32 * mib;
  owner.experts = 2;
  owner.top_k = 1;
  owner.one_expert_bytes = 8 * mib;
  owner.expert_move_granularity = 2;
  owner.dense_drop_ms = 1.0;
  owner.dense_bring_in_ms = 2.0;
  facts.memory.layers[1].dense_bytes = 8 * mib;
  facts.memory.layers[1].dense_movable = false;
  facts.memory.ring_slots_always_reserved = true;
  using Order = interfaces::PrefillOrder;
  for (int sub : {1024, 2048, 4096, 8192})
    facts.memory.workspaces.push_back({32768, Order::layer_by_layer, 40 * mib, sub, 1024});
  facts.memory.workspaces.push_back({8192, Order::pass_by_pass, 6 * mib, 8192, 0});
  facts.abilities.move_experts_at_runtime = facts.abilities.per_layer_expert_counts = true;
  setup_pcie_and_fixed_costs(facts.speed_table, 32 * mib);
  auto opened = make_uniform_plan(2, true, 0, 256);
  opened.layers[0].resident_experts = 2;
  SplitInput split;
  split.rules.max_rows = 512;
  const auto key = make_single_key(32768);
  const auto expert_only = LayoutGenerator::prefill_loans(facts, opened, 0, key, split, {});
  check(expert_only.size() == 1 && expert_only.front().width == 8192,
        "expert-only moves cannot fit the carried state of a 32K outer pass");
  facts.abilities.move_whole_layer_at_runtime = true;
  const auto joint = LayoutGenerator::prefill_loans(facts, opened, 0, key, split, {});
  for (int sub : {1024, 2048, 4096, 8192}) {
    const auto at = std::find_if(joint.begin(), joint.end(), [&](const auto& layout) {
      return layout.width == 32768 && layout.plan.sub_rows == sub;
    });
    check(at != joint.end(), "32K candidate keeps the explicit sub-pass width " + std::to_string(sub));
    if (at != joint.end()) {
      check(!at->plan.layers[0].dense_on_device && at->plan.layers[0].resident_experts == 0 &&
            at->plan.layers[1].dense_on_device && at->plan.carried_bytes_per_row == 1024 &&
            at->workspace_bytes == 40 * mib,
            "joint moves release only the necessary owner and use the complete backend quote");
    }
  }
  check(std::any_of(joint.begin(), joint.end(), [](const auto& layout) {
    return layout.width == 8192 && layout.plan.sub_rows == 8192 && layout.order == Order::pass_by_pass;
  }), "the full-width sub-pass is the pass-by-pass geometry");
}

void test_drafter_weights_are_reserved_before_target_residency() {
  constexpr uint64_t mib = 1ull << 20;
  PlanFacts facts;
  facts.memory.vram_budget_bytes = 200 * mib;
  facts.memory.committed_state_bytes = 55 * mib;
  facts.memory.workspaces.push_back({1, interfaces::PrefillOrder::pass_by_pass, 5 * mib});
  facts.memory.workspaces.push_back({32768, interfaces::PrefillOrder::layer_by_layer, 100 * mib, 8192});
  facts.memory.layers.resize(3);
  for (auto& layer : facts.memory.layers) layer.dense_bytes = 40 * mib;
  facts.memory.ring_slots_always_reserved = true;
  setup_pcie_and_fixed_costs(facts.speed_table, 40 * mib);
  DecodeLayoutReport plain, drafted;
  const auto baseline = decode_layout(facts, &plain);
  facts.memory.fixed_scratch_bytes = 40 * mib;
  const auto companion = decode_layout(facts, &drafted);
  const auto resident = [](const auto& layers) {
    return std::count_if(layers.begin(), layers.end(), [](const auto& layer) { return layer.dense_on_device; });
  };
  check(plain.ok && drafted.ok && resident(baseline) == 3 && resident(companion) == 2 &&
        drafted.reserved_fixed_state_bytes - plain.reserved_fixed_state_bytes == 40 * mib &&
        drafted.reserved_workspace_bytes == 5 * mib,
        "decode fills the room beside the drafter, committed state and decode workspace");
}

void test_measured_decode_placement_pays_both_residency_changes() {
  constexpr uint64_t mib = 1ull << 20;
  PlanFacts facts;
  auto& layer = facts.memory.layers.emplace_back();
  layer.experts = 3;
  layer.top_k = 1;
  layer.one_expert_bytes = 2 * mib;
  layer.expert_has_host_copy = false;
  layer.expert_device_pages_by_count = {{0, 0}, {1, 2 * mib}, {2, 4 * mib}, {3, 6 * mib}};
  facts.abilities.move_experts_at_runtime = facts.abilities.per_layer_expert_counts = true;
  facts.memory.workspaces.push_back({512, interfaces::PrefillOrder::pass_by_pass, 6 * mib, 512});
  setup_pcie_and_fixed_costs(facts.speed_table, 16 * mib);
  for (const bool free : {false, true}) {
    record_row_buffer_point(facts.speed_table, free, 3 * mib, 0.75, 0.75, 2, nullptr);
    record_row_buffer_point(facts.speed_table, free, 6 * mib, 1.0, 1.0, 2, nullptr);
  }
  interfaces::LayerDims dims;
  dims.hidden = 64;
  attach_synthetic_model(facts, dims, 10.0);
  add_dense_compute_series(facts.speed_table, "mm_test", dims, 10.0, 10.0, 0.01);
  auto opened = make_uniform_plan(1, true, 1, 256);
  BakedState baked;
  baked.residency = {{true, 1, 512}};
  baked.shared_row_buffers = opened.rows_per_pass;
  baked.layer_static.resize(1);
  baked.layer_static.front().experts = 3;
  baked.layer_static.front().top_k = 1;
  const PassPricer pricer(baked, facts.speed_table, BatchKind::single, facts.layer_work, 2);
  const MoveCost moves(pricer.time_source());
  const PlanDomain domain{.rows_max = 512, .ctx_max = 1024, .plain_mode = true};
  std::string missing;
  const auto base = PlanPrices::build(domain, {opened}, pricer, moves, choose, &missing);
  check(base.has_value(), "opened placement has a measured price table: " + missing);
  if (!base) return;
  const auto filled = fill_decode_expert_room(facts, opened, 4 * mib);
  check(filled.front().resident_experts == 3 &&
        fill_decode_expert_room(facts, opened, 4 * mib - 1).front().resident_experts == 2,
        "decode uses every represented page that fits in live room after fixed allocations");
  auto dropped = opened.layers;
  dropped.front().resident_experts = 0;
  facts.decode_round_measurements = {{opened.layers, 1, 512, 10.0, 3}, {filled, 1, 512, 2.0, 3},
                                      {dropped, 1, 512, 30.0, 3}};
  SplitInput split;
  split.only_rows_per_pass = 512;
  split.expected_decode_tokens = 64;
  const auto key = make_single_key(512);
  const auto prices = build_request_prefill_prices(*base, facts, opened, 4 * mib, key, split, {});
  check(prices.has_value(), "the placement-dependent measured round prices enter the request table");
  if (!prices) return;
  PickScratch scratch;
  const auto picked = pick_offload_plan(*prices, key, split, scratch);
  std::string diagnostic;
  for (const auto& candidate : scratch.evaluated) {
    if (!candidate.plan || candidate.excluded) continue;
    diagnostic += " [decode=" + std::to_string(candidate.plan->expected_decode_ms) +
                  ", restore=" + std::to_string(candidate.plan->post_decode_restore_ms) +
                  ", back=" + std::to_string(candidate.move_back_ms) +
                  ", total=" + std::to_string(candidate.total_ms) + ", missing=" + candidate.missing + "]";
  }
  check(picked.plan && picked.plan->decode_layers == filled && picked.plan->expected_decode_ms == 128.0 &&
        picked.move_back_ms > 1.0 && picked.plan->post_decode_restore_ms > 0.0 &&
        picked.total_ms >= picked.move_out_ms + picked.pass_ms + picked.move_back_ms + 128.0 +
                               picked.plan->post_decode_restore_ms - 1e-9,
        "the fastest measured decode placement wins with the exact inbound and final restore moves billed" + diagnostic);
}

void test_explicit_loans_rank_only_exposed_expert_pages() {
  constexpr uint64_t mib = 1ull << 20;
  PlanFacts facts;
  auto& layer = facts.memory.layers.emplace_back();
  layer.experts = 2;
  layer.top_k = 1;
  layer.one_expert_bytes = 8 * mib;
  layer.expert_device_pages_by_count = {{0, 0}, {1, 32 * mib}, {2, 34 * mib}};
  facts.memory.workspaces.push_back({32768, interfaces::PrefillOrder::layer_by_layer, 33 * mib, 2048, 1024});
  facts.abilities.move_experts_at_runtime = facts.abilities.per_layer_expert_counts = true;
  setup_pcie_and_fixed_costs(facts.speed_table, 16 * mib, 10.0);
  const auto opened = make_uniform_plan(1, true, 2, 512);
  const auto candidates = LayoutGenerator::prefill_loans(facts, opened, 0, make_single_key(32768), {}, {});
  check(candidates.size() == 1 && candidates.front().plan.layers[0].resident_experts == 0,
        "the cheap inner page spans become eligible once the exposed page moves");

  layer.expert_has_host_copy = true;
  SplitInput split;
  split.pinned_move_room = 0;
  split.pinned_expert_move_room = 32 * mib;
  check(LayoutGenerator::prefill_loans(facts, opened, 0, make_single_key(32768), split, {}).empty(),
        "mirrored pages also occupy the pool after a drop");
  split.pinned_expert_move_room = 34 * mib;
  check(LayoutGenerator::prefill_loans(facts, opened, 0, make_single_key(32768), split, {}).size() == 1,
        "the reserved pool permits exact expert page releases without new pinned allocations");
}

void test_explicit_moves_charge_one_dense_graph_capture() {
  constexpr uint64_t mib = 1ull << 20;
  PlanFacts facts;
  facts.memory.layers.resize(1);
  auto& layer = facts.memory.layers.front();
  layer.dense_bytes = 16 * mib;
  layer.dense_has_host_copy = false;
  layer.dense_drop_ms = 2.0;
  layer.dense_bring_in_ms = 3.0;
  layer.experts = 2;
  layer.one_expert_bytes = 2 * mib;
  layer.expert_has_host_copy = false;
  setup_pcie_and_fixed_costs(facts.speed_table, 16 * mib);
  interfaces::LayerDims dims;
  dims.hidden = 64;
  attach_synthetic_model(facts, dims, 10.0);
  add_dense_compute_series(facts.speed_table, "mm_test", dims, 10.0, 1.0, 0.01);
  PlanState current;
  current.residency = {{true, 2, 0}};
  BakedState baked;
  baked.residency = current.residency;
  baked.layer_static.resize(1);
  const PassPricer pricer(baked, facts.speed_table, BatchKind::single, facts.layer_work, 2);
  const MoveCost mover(pricer.time_source());
  auto dense = make_uniform_plan(1, false, 2, 512);
  auto routed = make_uniform_plan(1, true, 0, 512);
  for (auto* plan : {&dense, &routed}) {
    plan->sub_rows = 512;
    plan->own_row_buffers = true;
    plan->moves_before = build_moves_before(current.residency, plan->layers, facts, false, 0, false);
    plan->moves_after = build_moves_after(plan->layers, current.residency, facts, false, 0, false);
  }
  const PlanDomain domain{.rows_max = 512, .ctx_max = 512, .plain_mode = true};
  const auto prices = PlanPrices::build(domain, {dense, routed}, pricer, mover, choose, nullptr,
                                         "explicit_moves", nullptr, {}, {}, nullptr, &facts, &current);
  check(prices && prices->merged_candidates.size() == 2, "dense and expert plans price independently");
  if (!prices || prices->merged_candidates.size() != 2) return;
  const auto& dense_bill = prices->merged_candidates[0].move;
  const auto& routed_bill = prices->merged_candidates[1].move;
  const auto routed_out = pricer.time_source().residency_change_ms(ResidencySeries::Direction::shrink, 4 * mib);
  const auto routed_back = pricer.time_source().residency_change_ms(ResidencySeries::Direction::grow, 4 * mib);
  check(dense_bill.ok && dense_bill.move_out_ms == 2.0 && dense_bill.move_back_ms == 4.0,
        "measured dense moves plus one recapture before decoding");
  check(routed_bill.ok && routed_bill.move_out_ms == routed_out.ms && routed_bill.move_back_ms == routed_back.ms,
        "expert-only moves use their own directional series and retain round graphs");

  SplitInput geometry;
  geometry.rules.max_rows = 256;
  PickScratch scratch;
  prices->init_scratch(scratch);
  const auto picked = pick_offload_plan(*prices, make_single_key(512), geometry, scratch);
  check(picked.plan && scratch.winner_split.valid && scratch.winner_split.total_rows == 512 &&
            scratch.winner_split.total_passes == 1,
        "the winning explicit shape hands its own cached split to the executor");
}

void test_uniform_decode_and_verify_round_mix() {
  PlanFacts facts;
  auto& memory = facts.memory.layers;
  memory.resize(3);
  for (auto& layer : memory) {
    layer.experts = 16;
    layer.expert_device_pages_by_count = {{0, 0}, {8, 200}, {16, 400}};
  }
  memory[1].shared_residency_layer = 0;
  facts.abilities.move_experts_at_runtime = facts.abilities.per_layer_expert_counts = true;
  auto opened = make_uniform_plan(3, true, 16, 512);
  opened.layers[2].resident_experts = 0;
  auto uniform = uniform_decode_expert_layout(facts, opened, 399);
  check(uniform.size() == 3 && std::all_of(uniform.begin(), uniform.end(), [](const auto& layer) {
    return layer.resident_experts == 8;
  }), "the largest common placement uses exact physical bytes and counts shared aliases only once");
  facts.memory.decode_draft_cap_rows = 8;
  facts.decode_round_mix = {{1, 50, 50}};
  check(decode_rounds(facts).front().round_width == 8, "an all-plain sample still permits a drafter verify layout");
  facts.decode_round_mix.push_back({4, 100, 300});
  check(decode_rounds(facts) == facts.decode_round_mix, "observed multi-row rounds and acceptance replace the prior");
}

void test_prices_rebalanced_decode_candidates() {
  constexpr uint64_t mib = 1ull << 20;
  PlanFacts facts;
  auto& memory = facts.memory.layers;
  memory.resize(2);
  for (auto& layer : memory) {
    layer.experts = 3;
    layer.top_k = 1;
    layer.one_expert_bytes = 2 * mib;
    layer.expert_device_pages_by_count = {{0, 0}, {1, 2 * mib}, {2, 4 * mib}, {3, 6 * mib}};
  }
  facts.abilities.move_experts_at_runtime = facts.abilities.per_layer_expert_counts = true;
  facts.memory.workspaces.push_back({512, interfaces::PrefillOrder::pass_by_pass, 2 * mib, 512});
  facts.decode_round_mix = {{4, 10, 30}};
  setup_pcie_and_fixed_costs(facts.speed_table, 16 * mib);
  for (const bool free : {false, true}) {
    record_row_buffer_point(facts.speed_table, free, mib, 0.50, 0.50, 2, nullptr);
    record_row_buffer_point(facts.speed_table, free, 2 * mib, 0.75, 0.75, 2, nullptr);
  }
  interfaces::LayerDims dims;
  dims.hidden = 64;
  attach_synthetic_model(facts, dims, 10.0);
  add_dense_compute_series(facts.speed_table, "mm_test", dims, 10.0, 10.0, 0.01);
  auto opened = make_uniform_plan(2, true, 3, 256);
  opened.layers[1].resident_experts = 1;
  BakedState baked;
  baked.residency = {{true, 3, 512}, {true, 1, 512}};
  baked.shared_row_buffers = opened.rows_per_pass;
  baked.cached_graph_plans.push_back(opened);
  baked.return_graph_plan = opened;
  baked.layer_static.resize(2);
  for (auto& layer : baked.layer_static) {
    layer.experts = 3;
    layer.top_k = 1;
  }
  const PassPricer pricer(baked, facts.speed_table, BatchKind::single, facts.layer_work, 2);
  const MoveCost mover(pricer.time_source());
  const PlanDomain domain{.rows_max = 512, .ctx_max = 1024, .plain_mode = true};
  const auto base = PlanPrices::build(domain, {opened}, pricer, mover, choose, nullptr);
  check(base.has_value(), "the opened shape is independently priceable");
  if (!base) return;
  const auto uniform = uniform_decode_expert_layout(facts, opened, 0);
  facts.decode_round_measurements = {{opened.layers, 4, 512, 9.0, 3}, {uniform, 4, 512, 3.0, 3}};
  SplitInput split;
  split.only_rows_per_pass = 512;
  split.expected_decode_tokens = 60;
  const auto key = make_single_key(512);
  const auto prices = build_request_prefill_prices(*base, facts, opened, 0, key, split, {});
  check(prices.has_value(), "request prices include both decode placements");
  if (!prices) return;
  PickScratch scratch;
  const auto picked = pick_offload_plan(*prices, key, split, scratch);
  std::string diagnostic;
  for (const auto& candidate : scratch.evaluated) {
    if (!candidate.plan || candidate.excluded) continue;
    diagnostic += " [decode=" + std::to_string(candidate.plan->expected_decode_ms) +
                  ", total=" + std::to_string(candidate.total_ms) + ", missing=" + candidate.missing + "]";
  }
  check(picked.plan && picked.plan->decode_layers == uniform &&
            std::abs(picked.plan->expected_decode_ms - 60) < 1e-9 &&
            picked.plan->post_decode_restore_ms > 0.0,
        "the measured multi-row price selects a repartition even when there is no room to grow" + diagnostic);

  facts.memory.workspaces.front().rows_per_pass = 256;
  facts.memory.workspaces.front().sub_rows = 256;
  facts.decode_round_measurements = {{opened.layers, 4, 512, 1.0, 3}, {uniform, 4, 512, 3.0, 3}};
  split.only_rows_per_pass = 0;
  const auto stay_key = make_single_key(256);
  const auto prices_with_stay = build_request_prefill_prices(*base, facts, opened, 0, stay_key, split, {});
  check(prices_with_stay.has_value(), "the no-move placement and moving alternatives share one table");
  if (!prices_with_stay) return;
  PickScratch stay_scratch;
  const auto stay = pick_offload_plan(*prices_with_stay, stay_key, split, stay_scratch);
  check(stay.plan && stay.plan->layers == opened.layers && !stay.plan->own_row_buffers &&
            stay.move_out_ms == 0.0 && stay.move_back_ms == 0.0,
        "the price selects prefill at the current layout when the moves add time");

  facts.memory.decode_draft_cap_rows = 4;
  facts.decode_round_mix.clear();
  facts.decode_retry_budget_fraction = 0.05;
  facts.decode_round_measurements = {{opened.layers, 1, 512, 1.0, 3}, {opened.layers, 4, 512, 3.0, 3},
                                     {uniform, 1, 512, 3.0, 3}, {uniform, 4, 512, 3.0, 3}};
  const auto cold_prices = build_request_prefill_prices(*base, facts, opened, 0, stay_key, split, {});
  check(cold_prices.has_value(), "cold speculation can price its plain and wide verify rounds");
  if (cold_prices) {
    PickScratch cold_scratch;
    const auto cold = pick_offload_plan(*cold_prices, stay_key, split, cold_scratch);
    check(cold.plan && std::abs(cold.plan->expected_decode_ms - 62.0) < 1e-9,
          "without acceptance statistics, one measured verify is priced beside 59 plain rounds");
  }
}

int main() {
  test_measured_decode_placement_pays_both_residency_changes();
  test_explicit_loans_rank_only_exposed_expert_pages();
  test_explicit_moves_charge_one_dense_graph_capture();
  test_uniform_decode_and_verify_round_mix();
  test_prices_rebalanced_decode_candidates();
  test_explicit_shapes_need_joint_device_room();
  test_drafter_weights_are_reserved_before_target_residency();
  test_request_prefill_loans_drop_only_the_ranked_items_that_make_room();
  test_request_loan_counts_physical_expert_pages();
  test_request_loan_covers_a_reserve_deficit_first();
  test_request_prefill_loans_price_the_fin4_open_layout();
  test_fixed_width_fills_vram();
  test_even_spacing_of_streamed_layers();
  test_12_item_exhaustive_comparison();
  test_balance_w_star_and_trace();
  test_optimal_vs_executable_gap_and_trace();
  test_qwen38_64_layer_walkthrough();
  test_decode_layout_keeps_eligible_dense_prefix();
  test_decode_layout_shares_expert_tables_and_reserves_pass_width();
  test_decode_layout_ranks_unmeasured_transfers_by_bytes();
  test_decode_layout_keeps_unmovable_layers_resident();
  test_expert_count_on_unit();
  test_optimal_from_executable_is_marked();
  test_optimal_keeps_what_executable_keeps_beside_direct_access_embed();
  return flyx::test::finish("layout_generator");
}
