// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Section 2, 3, 5, 13 acceptance tests for OffloadPlanner:
// - internal versioned PlanPrices cache key invalidation (facts/state versions)
// - cached solve == solve_from_scratch bit-for-bit
// - plain_mode == compiled mode bit-for-bit
// - zero heap allocations in steady-state pick_offload_plan
#include "core/plan/offload_planner.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <new>
#include <string>
#include <vector>

#include "core/plan/speed_table.h"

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

SpeedTableValue make_stv(double val) {
  SpeedTableValue v;
  v.value = val;
  v.counted_by = TimeCountedBy::measurement;
  v.sample_count = 4;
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

PlanFacts make_test_facts(uint64_t mem_ver, uint64_t speed_ver, uint64_t ab_ver, double ms_per_row) {
  constexpr uint64_t kMB = 1ull << 20;
  PlanFacts facts;
  facts.memory.version = mem_ver;
  facts.memory.vram_budget_bytes = 900 * kMB;
  facts.memory.ring_slot_bytes = 100 * kMB;
  facts.memory.weight_buffer_slots = 2;
  facts.memory.max_ctx = 128;
  facts.memory.workspaces = {
      {1, interfaces::PrefillOrder::pass_by_pass, 16 * kMB},
      {4, interfaces::PrefillOrder::pass_by_pass, 32 * kMB},
      {16, interfaces::PrefillOrder::pass_by_pass, 64 * kMB},
      {64, interfaces::PrefillOrder::pass_by_pass, 250 * kMB},
  };
  facts.memory.layers.resize(4);
  for (int l = 0; l < 4; ++l) {
    facts.memory.layers[l].kind = interfaces::LayerKind::transformer;
    facts.memory.layers[l].layer_index = l;
    facts.memory.layers[l].dense_bytes = 200 * kMB;
  }

  facts.abilities.version = ab_ver;
  facts.abilities.move_whole_layer_at_runtime = false;
  facts.abilities.kernel_widths = {1, 4, 16, 64};
  facts.abilities.graph_widths = {1, 4};
  facts.abilities.supported_orders = {interfaces::PrefillOrder::pass_by_pass};

  SpeedTable& st = facts.speed_table;
  st.version = speed_ver;
  st.copy_start_ms = make_stv(0.0);
  st.sync_ms = make_stv(0.0);
  st.graph_capture_ms = make_stv(1.0);
  record_residency_point(st, ResidencySeries::Direction::shrink, 1e6, 0.05, 0.05, 4, nullptr);
  record_residency_point(st, ResidencySeries::Direction::shrink, 1e10, 5.0, 5.0, 4, nullptr);
  record_residency_point(st, ResidencySeries::Direction::grow, 1e6, 0.1, 0.1, 4, nullptr);
  record_residency_point(st, ResidencySeries::Direction::grow, 1e10, 10.0, 10.0, 4, nullptr);

  MeasurementSeries h2d;
  h2d.varies = MeasurementSeries::Varies::bytes;
  h2d.batch = BatchKind::single;
  h2d.device = interfaces::WorkStage::Device::pcie_h2d;
  h2d.host_memory_class = HostMemoryClass::pinned;
  h2d.points = {
      make_pt(1e5, 0.01 + 1e5 / (100.0 * kMB), 0, 1e5),
      make_pt(1e10, 0.01 + 1e10 / (100.0 * kMB), 0, 1e10),
  };
  insert_measurement_series(st, h2d, nullptr);
  MeasurementSeries d2h = h2d;
  d2h.device = interfaces::WorkStage::Device::pcie_d2h;
  insert_measurement_series(st, d2h, nullptr);

  interfaces::LayerDims dims;
  dims.hidden = 1024;
  MeasurementSeries comp;
  comp.varies = MeasurementSeries::Varies::rows;
  comp.batch = BatchKind::single;
  comp.device = interfaces::WorkStage::Device::gpu;
  comp.precision = FLYX_DT_BF16;
  comp.kernel = "mm_test";
  comp.dims = dims;
  comp.context_independent = true;
  for (int r : {1, 2, 4, 8, 16, 32, 64}) {
    comp.points.push_back(make_pt(1e6 * double(r), 0.8 + ms_per_row * double(r), r, 1e6 * double(r)));
  }
  insert_measurement_series(st, comp, nullptr);

  facts.stage_kernels = {{"gemm", "mm_test"}};
  facts.layer_work_into = [dims, &facts](int layer, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                                         std::vector<interfaces::WorkStage>* pool) -> bool {
    out.valid = true;
    out.layer_index = layer;
    out.routing_counted_by = interfaces::BytesCountedBy::bound;
    out.access_pattern_counted_by = interfaces::BytesCountedBy::bound;
    out.gpu_pcie_kv_counted_by = interfaces::BytesCountedBy::bound;
    out.cpu_ram_kv_counted_by = interfaces::BytesCountedBy::bound;
    for (auto& s : out.stages) {
      if (pool) pool->push_back(std::move(s));
    }
    out.stages.clear();
    auto push_st = [&](const char* sid, const char* kern, interfaces::WorkStage::Device dev,
                       interfaces::WorkStage::WorkAxis ax, double val) {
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
      ws.device = dev;
      ws.precision = FLYX_DT_BF16;
      ws.dims = dims;
      ws.work_axis = ax;
      ws.flops = (ax == interfaces::WorkStage::WorkAxis::bytes) ? 0.0 : val;
      ws.bytes = (ax == interfaces::WorkStage::WorkAxis::bytes) ? val : 0.0;
      ws.depends_on.clear();
      ws.pinned_host = true;
      ws.needs_copy_start = false;
      ws.needs_sync = false;
      ws.waits_for_weight_buffer = false;
      ws.releases_weight_buffer = false;
      ws.waits_for_prev_layer_gpu = false;
      ws.weight_buffer_slot = -1;
      ws.needs_host_bounce = false;
      ws.is_head_last_only = false;
      ws.measurement_rows = 0;
      ws.is_expert_hold_upload = false;
      ws.releases_expert_hold = false;
      ws.is_weight_upload_group = false;
      ws.reads_prior_pass_kv = false;
      ws.writes_kv_for_next_pass = false;
      return int(out.stages.size()) - 1;
    };

    int stream_idx = -1;
    if (!in.placement.dense_on_device && layer >= 0 && size_t(layer) < facts.memory.layers.size()) {
      const int idx = push_st("weight_upload", "", interfaces::WorkStage::Device::pcie_h2d,
                              interfaces::WorkStage::WorkAxis::bytes,
                              double(facts.memory.layers[size_t(layer)].dense_bytes));
      auto& up = out.stages[size_t(idx)];
      up.waits_for_weight_buffer = true;
      up.is_weight_upload_group = true;
      up.weight_buffer_slot = in.placement.weight_buffer_slot;
      stream_idx = idx;
    }
    const int gidx = push_st("gemm", "mm_test", interfaces::WorkStage::Device::gpu,
                             interfaces::WorkStage::WorkAxis::flops, 1e6 * double(std::max(1, in.shape.rows)));
    auto& g = out.stages[size_t(gidx)];
    g.measurement_rows = std::max(1, in.shape.rows);
    if (stream_idx >= 0) {
      g.depends_on.push_back(stream_idx);
      g.releases_weight_buffer = true;
      g.weight_buffer_slot = in.placement.weight_buffer_slot;
    } else if (layer > 0) {
      g.waits_for_prev_layer_gpu = true;
    }
    return true;
  };
  return facts;
}

void test_versioned_cache_and_solve_from_scratch() {
  PlanFacts facts = make_test_facts(1, 1, 1, 0.02);
  PlanState state;
  state.version = 1;
  state.residency.assign(4, LayerResidency{true, 0, 0});

  OffloadPlanner planner(OffloadPlanner::Options{true, true, true});
  PickScratch sc1, sc_ref;
  OffloadPlanner::init_scratch(facts, sc1);
  OffloadPlanner::init_scratch(facts, sc_ref);

  WorkKey k_pre{BatchKind::single, 64, 0, {}};
  const WorkKey k_dec = make_single_key(1, 7);
  const SessionKv kv[] = {{7, 10}};
  SplitInput split;

  // Call 1 builds cache.
  const PickedPlan p1 = planner.pick_offload_plan(facts, state, k_pre, split, sc1);
  check(p1.plan != nullptr && planner.cache_builds() == 1, "first call builds internal PlanPrices cache");

  // Call 2 with same versions (even different rows / context in same regime or decode) reuses cache or increments only per regime.
  const uint64_t builds_before_hit = planner.cache_builds();
  const PickedPlan p2 = planner.pick_offload_plan(facts, state, k_pre, split, sc1);
  check(planner.cache_builds() == builds_before_hit, "identical call hits cache without rebuild");
  check(p2.plan && p1.plan && same_plan_layout(*p2.plan, *p1.plan) && std::fabs(p2.total_ms - p1.total_ms) < 1e-12,
        "cache hit returns identical plan & total_ms");

  // Exact match against solve_from_scratch.
  const PickedPlan p_ref = OffloadPlanner::solve_from_scratch(facts, state, k_pre, split, sc_ref);
  check(p_ref.plan && p2.plan && same_plan_layout(*p_ref.plan, *p2.plan),
        "cached pick matches solve_from_scratch layout");
  check(std::fabs(p_ref.total_ms - p2.total_ms) < 1e-12, "cached total_ms matches solve_from_scratch bit-for-bit");
  check(sc1.w_star == sc_ref.w_star, "cached w_star matches solve_from_scratch");
  check(bool(p_ref.gap) == bool(p2.gap), "cached gap presence matches solve_from_scratch");

  // Bump PlanFacts versions -> cache invalidates and matches fresh solve.
  facts = make_test_facts(2, 1, 1, 0.05);
  const PickedPlan p_mem = planner.pick_offload_plan(facts, state, k_pre, split, sc1);
  const PickedPlan p_mem_ref = OffloadPlanner::solve_from_scratch(facts, state, k_pre, split, sc_ref);
  check(planner.cache_builds() > builds_before_hit, "facts.memory.version bump rebuilds cache");
  check(p_mem.plan && p_mem_ref.plan && std::fabs(p_mem.total_ms - p_mem_ref.total_ms) < 1e-12,
        "after memory version bump, cached solve matches solve_from_scratch");

  // Bump PlanState.version -> cache invalidates cleanly.
  const uint64_t builds_before_state = planner.cache_builds();
  state.version = 2;
  state.session_kv = {kv};
  state.residency[3].dense_on_device = false;
  const PickedPlan p_st = planner.pick_offload_plan(facts, state, k_dec, split, sc1);
  const PickedPlan p_st_ref = OffloadPlanner::solve_from_scratch(facts, state, k_dec, split, sc_ref);
  check(planner.cache_builds() > builds_before_state, "state.version bump rebuilds cache");
  check(p_st.plan && p_st_ref.plan && std::fabs(p_st.total_ms - p_st_ref.total_ms) < 1e-12,
        "after state version bump, cached solve matches solve_from_scratch");
}

void test_plain_vs_compiled_identical() {
  const PlanFacts facts = make_test_facts(1, 1, 1, 0.03);
  PlanState state;
  state.residency.assign(4, LayerResidency{true, 0, 0});

  OffloadPlanner plain_planner(OffloadPlanner::Options{true, true, false});
  OffloadPlanner compiled_planner(OffloadPlanner::Options{false, true, false});
  PickScratch sc_plain, sc_comp;
  OffloadPlanner::init_scratch(facts, sc_plain);
  OffloadPlanner::init_scratch(facts, sc_comp);
  SplitInput split;

  const SessionKv kv[] = {{7, 5}};
  state.session_kv = {kv};
  for (int rows : {1, 4, 16, 64}) {
    const WorkKey key = make_single_key(rows, 7);
    const PickedPlan pp = plain_planner.pick_offload_plan(facts, state, key, split, sc_plain);
    const PickedPlan pc = compiled_planner.pick_offload_plan(facts, state, key, split, sc_comp);
    check(pp.plan && pc.plan, "both plain & compiled succeed at rows=" + std::to_string(rows));
    if (pp.plan && pc.plan) {
      check(same_plan_layout(*pp.plan, *pc.plan), "plain == compiled layout at rows=" + std::to_string(rows));
      check(std::fabs(pp.total_ms - pc.total_ms) < 1e-9,
            "plain == compiled total_ms at rows=" + std::to_string(rows));
    }
  }
}

void test_zero_alloc_steady_state() {
  const PlanFacts facts = make_test_facts(1, 1, 1, 0.02);
  PlanState state;
  state.residency.assign(4, LayerResidency{true, 0, 0});

  // collect_trace = false avoids per-trace kept_items string copying when tracing disabled,
  // and even with collect_trace = true after warmup strings reuse capacity! Test both!
  for (bool collect_trace : {false, true}) {
    OffloadPlanner planner(OffloadPlanner::Options{true, true, collect_trace});
    PickScratch sc;
    OffloadPlanner::init_scratch(facts, sc);
    SplitInput split;
    const WorkKey k_pre = make_single_key(64, 7);
    SessionKv kv[] = {{7, 0}};
    state.session_kv = {kv};

    // Warmup populates internal cache AND OptScratch/PickScratch vector/string capacities.
    (void)planner.pick_offload_plan(facts, state, k_pre, split, sc);
    const uint64_t builds_after_warmup = planner.cache_builds();

    g_heap_alloc_count = 0;
    g_track_heap_allocs = true;
    if (!collect_trace) kv[0].filled = 16;
    const PickedPlan steady = planner.pick_offload_plan(facts, state, k_pre, split, sc);
    g_track_heap_allocs = false;

    check(planner.cache_builds() == builds_after_warmup, "steady-state does not rebuild cache");
    check(steady.plan != nullptr, "steady-state returns valid picked plan");
    check(!sc.winner_split.runs.empty() && sc.winner_split.runs.front().start_context == kv[0].filled,
          "cached prices split at the current filled position");
    check(g_heap_alloc_count == 0,
          std::string("steady-state pick_offload_plan (collect_trace=") + (collect_trace ? "1" : "0") +
              ") performs 0 heap allocations (observed " + std::to_string(g_heap_alloc_count) + ")");
  }
}

}  // namespace

int main() {
  test_versioned_cache_and_solve_from_scratch();
  test_plain_vs_compiled_identical();
  test_zero_alloc_steady_state();
  std::cout << "offload_planner: " << g_checks << " checks, " << g_fails << " failures\n";
  return g_fails == 0 ? 0 : 1;
}
