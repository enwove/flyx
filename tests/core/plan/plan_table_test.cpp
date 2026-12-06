// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::PlanTable (core/plan/plan_table.h): K-survivor cell closure + bisection
// and pick_offload_plan(table, key, scratch) -> PickedPlan.
// Section-12 acceptance:
//  - decode round stays when round trip beats savings
//  - long prompt moves iff savings beat round trip
//  - fused_decode keys directly on (R, A) and isolates from single measurements
//  - unmeasured scope refuses naming the scope
//  - monotonicity property test: price(c, r+1) >= price(c, r) and price(c+1, r) >= price(c, r)
//  - section-5 counterexample (A = 1 + x + 4y, B = 2 + 4x + y on [0, 2]^2) returns true winner at every point
//  - every NoPlanReason refuses explicitly without clamping or fallback
//  - uncached graph capture paid once (never 2x); single-sample rate refuses provenance
//  - lookup is zero-alloc on 1-survivor cells & bounded steps; PickScratch reuses capacity
//  - custom chooser records its name instead of "lowest_total_price"
//  - real-scale timing reports cell count, survivor histogram, K, t_price, build time, p50/p99 lookup
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "core/plan/plan_table.h"
#include "core/plan/price.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {
long g_allocs = 0;
}
void* operator new(std::size_t n) {
  ++g_allocs;
  return std::malloc(n);
}
void operator delete(void* p) noexcept { std::free(p); }
void* operator new[](std::size_t n) {
  ++g_allocs;
  return std::malloc(n);
}
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

bool near(double a, double b, double eps = 1e-6) { return std::fabs(a - b) <= eps; }

interfaces::LayerDims dims() {
  interfaces::LayerDims d;
  d.hidden = 512;
  d.inter = 1024;
  d.n_heads = 8;
  d.n_kv = 2;
  d.head_dim = 64;
  return d;
}

// Zero-alloc in-place MoE layer work callback reusing `out` and `stage_pool`.
bool fake_moe_into(int layer, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                   std::vector<interfaces::WorkStage>* stage_pool) {
  (void)layer;
  if (stage_pool) {
    for (auto& s : out.stages) stage_pool->push_back(std::move(s));
  }
  out.stages.clear();
  out.valid = true;
  out.error.clear();
  out.rows = in.shape.rows;
  out.context_pos = in.shape.context_pos;
  out.routing_counted_by = interfaces::BytesCountedBy::backend_formula;
  out.access_pattern_counted_by = interfaces::BytesCountedBy::backend_formula;

  auto next_stage = [&]() -> interfaces::WorkStage& {
    if (stage_pool && !stage_pool->empty()) {
      out.stages.push_back(std::move(stage_pool->back()));
      stage_pool->pop_back();
      auto& s = out.stages.back();
      s.depends_on.clear();
      s.cpu_items.clear();
      return s;
    }
    out.stages.emplace_back();
    return out.stages.back();
  };

  auto& gpu = next_stage();
  gpu.stage_id.assign("gpu_compute");
  gpu.device = interfaces::WorkStage::Device::gpu;
  gpu.precision = FLYX_DT_BF16;
  gpu.kernel.assign("k");
  gpu.bytes = 0;
  gpu.flops = double(in.shape.rows) * 100.0;
  gpu.pinned_host = true;
  gpu.needs_copy_start = false;
  gpu.needs_sync = false;
  gpu.waits_for_weight_buffer = false;
  gpu.releases_weight_buffer = false;
  gpu.waits_for_prev_layer_gpu = false;
  gpu.is_weight_upload_group = false;
  gpu.reads_prior_pass_kv = false;
  gpu.writes_kv_for_next_pass = false;
  gpu.dims = dims();

  if (in.expert_rows != nullptr && !in.expert_rows->rows_per_expert.empty()) {
    const auto& rows_vec = in.expert_rows->rows_per_expert[0];
    for (int e : in.placement.cold_expert_indices) {
      if (e >= 0 && size_t(e) < rows_vec.size() && rows_vec[size_t(e)] > 0) {
        auto& read = next_stage();
        read.stage_id.assign("cold_read");
        read.device = interfaces::WorkStage::Device::pcie_h2d;
        read.precision = FLYX_DT_BF16;
        read.kernel.assign("kr");
        read.bytes = 1 << 20;
        read.flops = 0;
        read.pinned_host = true;
        read.needs_copy_start = false;
        read.needs_sync = false;
        read.waits_for_weight_buffer = false;
        read.releases_weight_buffer = false;
        read.waits_for_prev_layer_gpu = false;
        read.is_weight_upload_group = false;
        read.reads_prior_pass_kv = false;
        read.writes_kv_for_next_pass = false;
        read.dims = dims();
        read.depends_on.push_back(0);
      }
    }
    out.routing_counted_by = in.expert_rows->counted_by;
  }
  return true;
}

std::optional<interfaces::LayerWork> fake_moe(int layer, const interfaces::LayerWorkInput& in) {
  interfaces::LayerWork w;
  fake_moe_into(layer, in, w, nullptr);
  return w;
}

plan::SpeedTable priced_speed(int max_ctx = 255) {
  plan::SpeedTable s;
  s.version = 3;
  std::string diag;
  for (int ctx = 0; ctx <= max_ctx; ++ctx) {
    plan::MeasurementSeries gemm;
    gemm.varies = plan::MeasurementSeries::Varies::rows;
    gemm.precision = FLYX_DT_BF16;
    gemm.device = interfaces::WorkStage::Device::gpu;
    gemm.kernel = "k";
    gemm.dims = dims();
    gemm.cpu_threads = 1;
    gemm.fixed_context_pos = ctx;
    for (int rows : {1, 2, 8, 64}) {
      plan::MeasurementSeries::Point p;
      p.rows = rows;
      p.context_pos = ctx;
      p.work = double(rows) * 100.0;
      p.min_ms = 10.0 + 0.1 * rows;
      p.max_ms = 10.0 + 0.1 * rows;
      p.sample_count = 4;
      gemm.points.push_back(p);
    }
    check(plan::insert_measurement_series(s, gemm, &diag), "gpu series inserts");
  }
  plan::MeasurementSeries read;
  read.varies = plan::MeasurementSeries::Varies::bytes;
  read.device = interfaces::WorkStage::Device::pcie_h2d;
  read.host_memory_class = plan::HostMemoryClass::pinned;
  plan::MeasurementSeries::Point p;
  p.bytes = 1 << 20;
  p.work = double(1 << 20);
  p.min_ms = 0.05;
  p.max_ms = 0.05;
  p.sample_count = 4;
  read.points.push_back(p);
  check(plan::insert_measurement_series(s, read, &diag), "read series inserts");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::shrink, 8 << 20, 90.0, 100.0, 4, &diag),
        "shrink residency records");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::shrink, 64 << 20, 720.0, 800.0, 4, &diag),
        "shrink residency second point records");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::grow, 8 << 20, 90.0, 100.0, 4, &diag),
        "grow residency records");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::grow, 64 << 20, 720.0, 800.0, 4, &diag),
        "grow residency second point records");
  s.graph_capture_ms = {400.0, plan::TimeCountedBy::measurement, 4, "graph_capture", false};
  s.copy_start_ms = {0.005, plan::TimeCountedBy::measurement, 4, "copy_start", false};
  s.sync_ms = {0.005, plan::TimeCountedBy::measurement, 4, "sync", false};
  return s;
}

plan::OffloadPlan plan(int experts, int width) {
  plan::OffloadPlan p;
  p.experts_per_layer = experts;
  p.rows_per_pass = width;
  return p;
}

plan::BakedState scene_baked() {
  plan::BakedState b;
  b.residency = {plan::LayerResidency{true, 8, 0}};
  b.layer_static = {plan::LayerStatic{8, 2, 128.0}};
  b.memory_table_version = 3;
  b.speed_table_version = 3;
  b.cpu_threads = 1;
  b.move_bytes = {plan::MoveByteQuote{8, 0, 8 << 20, 0, false},
                  plan::MoveByteQuote{0, 8, 0, 8 << 20, false}};
  b.return_graph_plan = plan(8, 1);
  return b;
}

struct Fixture {
  plan::BakedState baked = scene_baked();
  plan::SpeedTable speed = priced_speed(256);
  plan::TimeSource time{speed, plan::BatchKind::single};
  plan::PassPricer pricer{baked, speed, plan::BatchKind::single, plan::LayerWorkIntoFn(fake_moe_into), 1};
  plan::MoveCost moves{time};
  plan::PassRules rules;
};

std::optional<plan::PlanTable> build(Fixture& f, int rows_max, int ctx_max, const std::vector<plan::OffloadPlan>& plans,
                                     double t_price_ms = 0, std::string* missing = nullptr,
                                     const std::string& reason = "test") {
  plan::PlanDomain domain;
  domain.kind = plan::BatchKind::single;
  domain.rows_max = rows_max;
  domain.ctx_max = ctx_max;
  domain.t_price_ms = t_price_ms;
  return plan::PlanTable::build(domain, plans, f.pricer, f.moves, plan::choose, missing, reason);
}

void decode_never_moves() {
  Fixture f;
  f.baked.cached_graph_plans = {plan(8, 1), plan(8, 8), plan(0, 64)};
  auto table = build(f, 256, 256, {plan(8, 8), plan(0, 64)});
  check(table.has_value(), "table builds over 256 rows");
  if (!table) return;
  plan::PickScratch scratch;
  const plan::PickedPlan pick = plan::pick_offload_plan(*table, plan::make_single_key(1, 0), scratch);
  check(pick.plan != nullptr && pick.no_plan == plan::NoPlanReason::none && *pick.plan == plan(8, 8),
        "decode round never picks a residency change");
  check(scratch.cell != nullptr && scratch.cell->runner_up_hi > scratch.cell->price &&
            scratch.cell->runner_up_lo > 0,
        "runner-up prices recorded at both corners");
}

void long_prompt_moves_iff_saving_beats_trip() {
  Fixture f;
  f.baked.cached_graph_plans = {plan(8, 1), plan(8, 8), plan(0, 64)};
  auto table = build(f, 256, 256, {plan(8, 8), plan(0, 64)});
  check(table.has_value(), "table builds");
  if (!table) return;
  plan::PickScratch scratch;
  const auto p256 = plan::pick_offload_plan(*table, plan::make_single_key(256, 0), scratch);
  check(p256.plan && *p256.plan == plan(0, 64), "long prompt picks the residency change");
  const auto p128 = plan::pick_offload_plan(*table, plan::make_single_key(128, 0), scratch);
  check(p128.plan && *p128.plan == plan(8, 8), "medium prompt stays when saving < round trip");
  check(table->nodes.size() > 1, "same-winner cells finalize, differing ones bisect");
}

void lookup_is_zero_alloc_bounded() {
  Fixture f;
  f.baked.cached_graph_plans = {plan(8, 1), plan(8, 8), plan(0, 64)};
  auto table = build(f, 256, 256, {plan(8, 8), plan(0, 64)});
  check(table.has_value(), "table builds");
  if (!table) return;
  plan::PickScratch scratch;
  table->init_scratch(scratch);
  const plan::WorkKey key = plan::make_single_key(100, 0);
  g_allocs = 0;
  int steps = 0;
  const plan::PlanCell* cell = nullptr;
  for (int i = 0; i < 1000; ++i) {
    const auto p = plan::pick_offload_plan(*table, key, scratch);
    check(p.plan != nullptr, "pick succeeds");
    cell = scratch.cell;
    steps = scratch.steps_taken;
  }
  check(cell != nullptr && g_allocs == 0, "1-survivor pick_offload_plan allocates zero");
  check(steps > 0 && steps <= 64, "lookup takes bounded steps");
}

void unmeasured_refuses_naming_scope() {
  Fixture f;
  f.baked.cached_graph_plans = {plan(8, 8)};
  plan::SpeedTable empty;
  empty.version = 9;
  plan::TimeSource empty_time(empty, plan::BatchKind::single);
  plan::PassPricer empty_pricer(f.baked, empty, plan::BatchKind::single, fake_moe, 1);
  plan::MoveCost empty_moves(empty_time);
  plan::PlanDomain domain;
  domain.kind = plan::BatchKind::single;
  domain.rows_max = 64;
  domain.ctx_max = 64;
  std::string missing;
  auto table = plan::PlanTable::build(domain, {plan(8, 8)}, empty_pricer, empty_moves, plan::choose, &missing, "t");
  check(!table.has_value(), "no priceable candidate refuses the build");
  check(missing.find("unmeasured scope") != std::string::npos, "build names the missing scopes");
}

void fused_isolation_and_no_table() {
  Fixture f;
  plan::TimeSource fused_time(f.speed, plan::BatchKind::fused_decode);
  plan::PassPricer fused_pricer_no_sess(f.baked, f.speed, plan::BatchKind::fused_decode,
                                        plan::LayerWorkIntoFn(fake_moe_into), 1);
  plan::MoveCost fused_moves(fused_time);
  plan::PlanDomain domain;
  domain.kind = plan::BatchKind::fused_decode;
  domain.rows_max = 16;
  domain.ctx_max = 64;
  std::string missing;
  auto no_sess =
      plan::PlanTable::build(domain, {plan(8, 8)}, fused_pricer_no_sess, fused_moves, plan::choose, &missing, "t");
  check(!no_sess.has_value() && missing.find("session_kv_layouts") != std::string::npos,
        "fused build refuses without per-session KV layouts");

  f.baked.session_kv_layouts = {{0}};
  plan::PassPricer fused_pricer(f.baked, f.speed, plan::BatchKind::fused_decode,
                                plan::LayerWorkIntoFn(fake_moe_into), 1);
  missing.clear();
  auto refused = plan::PlanTable::build(domain, {plan(8, 8)}, fused_pricer, fused_moves, plan::choose, &missing, "t");
  check(!refused.has_value() && missing.find("unmeasured scope") != std::string::npos,
        "fused build refuses without fused_decode measurements");
  // PlanDomain BatchKind mismatch against PassPricer also refuses.
  domain.kind = plan::BatchKind::fused_decode;
  missing.clear();
  auto kind_err = plan::PlanTable::build(domain, {plan(8, 8)}, f.pricer, f.moves, plan::choose, &missing, "t");
  check(!kind_err.has_value() && missing.find("batch kind mismatch") != std::string::npos,
        "build enforces BatchKind match between PlanDomain and PassPricer");
}

void fused_real_geometry_no_table_and_move_bound() {
  // Finding 4: fused_decode has NO table and NO (R, A) key!
  // Zero-alloc layer_work computing exact per-request causal pairs (with
  // optional sliding_window) + exact per-request host KV bytes read (using each
  // request's session per-layer gpu_kv_positions) + cold-path cost differentiation.
  int sliding_window_cfg = 0;
  auto fused_work_into = [&sliding_window_cfg](int layer, const interfaces::LayerWorkInput& in,
                                               interfaces::LayerWork& out,
                                               std::vector<interfaces::WorkStage>* stage_pool) -> bool {
    (void)layer;
    if (stage_pool) {
      for (auto& s : out.stages) stage_pool->push_back(std::move(s));
    }
    out.stages.clear();
    out.valid = true;
    out.error.clear();
    out.rows = in.shape.rows;
    out.context_pos = in.shape.context_pos;

    auto next_stage = [&]() -> interfaces::WorkStage& {
      if (stage_pool && !stage_pool->empty()) {
        out.stages.push_back(std::move(stage_pool->back()));
        stage_pool->pop_back();
        auto& s = out.stages.back();
        s.depends_on.clear();
        s.cpu_items.clear();
        return s;
      }
      out.stages.emplace_back();
      return out.stages.back();
    };

    double pairs = 0.0;
    double host_kv_pos = 0.0;
    for (int k = 0; k < in.shape.fused_request_count; ++k) {
      const auto& req = in.shape.fused_requests[size_t(k)];
      if (req.rows <= 0 || req.context_pos < 0) continue;
      const int64_t read_lo =
          sliding_window_cfg > 0 ? std::max<int64_t>(0, req.context_pos + 1 - sliding_window_cfg) : 0;
      const int64_t read_hi = req.context_pos + int64_t(req.rows);
      const int64_t dev_hi = std::min<int64_t>(read_hi, int64_t(std::max(0, req.gpu_kv_positions)));
      const int64_t host_lo = std::max(read_lo, dev_hi);
      host_kv_pos += double(std::max<int64_t>(0, read_hi - host_lo));
      for (int i = 0; i < req.rows; ++i) {
        int64_t span = req.context_pos + i + 1;
        if (sliding_window_cfg > 0) span = std::min<int64_t>(span, sliding_window_cfg);
        pairs += double(span);
      }
    }

    auto& gpu = next_stage();
    gpu.stage_id.assign("attn_gpu");
    gpu.device = interfaces::WorkStage::Device::gpu;
    gpu.precision = FLYX_DT_BF16;
    if (in.placement.cold_path == interfaces::ColdExpertPath::cpu) {
      gpu.kernel.assign("ak_cpu_path");
    } else if (in.placement.cold_path == interfaces::ColdExpertPath::gpu_and_cpu) {
      gpu.kernel.assign("ak_hybrid_path");
    } else {
      gpu.kernel.assign("ak");
    }
    // Slight difference by resident expert count so a move candidate can be faster.
    const int n_res = in.scalar_experts ? in.scalar_experts->resident_count : int(in.placement.gpu_experts.size());
    const double expert_overhead = (n_res < 8) ? 0.0 : 50.0;
    gpu.flops = double(in.shape.rows) * 100.0 + pairs + expert_overhead;
    gpu.dims = dims();
    gpu.dims.sliding_window = sliding_window_cfg;

    if (host_kv_pos > 0) {
      auto& kv = next_stage();
      kv.stage_id.assign("kv_host_h2d");
      kv.device = interfaces::WorkStage::Device::pcie_h2d;
      kv.precision = FLYX_DT_BF16;
      kv.kernel.assign("kv_h2d");
      kv.bytes = host_kv_pos * 1024.0;
      kv.flops = 0;
      kv.pinned_host = true;
      kv.depends_on.push_back(0);
      kv.dims = gpu.dims;
    }
    return true;
  };

  auto build_fused_speed = [&](int sw, double shrink_ms, double grow_ms) {
    plan::SpeedTable s;
    s.version = 5;
    std::string diag;
    interfaces::LayerDims d = dims();
    d.sliding_window = sw;
    for (int fixed_rows = 1; fixed_rows <= FLYX_MAX_ROWS; ++fixed_rows) {
      for (auto [kname, mult] : std::array<std::pair<const char*, double>, 3>{
               {{"ak", 1.0}, {"ak_hybrid_path", 0.9}, {"ak_cpu_path", 1.2}}}) {
        plan::MeasurementSeries ms;
        ms.varies = plan::MeasurementSeries::Varies::context_length;
        ms.batch = plan::BatchKind::fused_decode;
        ms.precision = FLYX_DT_BF16;
        ms.device = interfaces::WorkStage::Device::gpu;
        ms.kernel = kname;
        ms.dims = d;
        ms.cpu_threads = 1;
        ms.fixed_rows = fixed_rows;
        for (int len : {0, 400}) {
          plan::MeasurementSeries::Point p;
          p.rows = fixed_rows;
          p.context_pos = len;
          p.context_length = len;
          p.work = double(fixed_rows) * 100.0 +
                   (double(fixed_rows) * double(len) + double(fixed_rows) * double(fixed_rows + 1) / 2.0);
          p.min_ms = (p.work / 1000.0) * mult;
          p.max_ms = (p.work / 1000.0) * mult;
          p.sample_count = 4;
          ms.points.push_back(p);
        }
        check(plan::insert_measurement_series(s, ms, &diag), "fused attention series inserts");
      }
    }
    plan::MeasurementSeries h2d;
    h2d.varies = plan::MeasurementSeries::Varies::bytes;
    h2d.batch = plan::BatchKind::fused_decode;
    h2d.device = interfaces::WorkStage::Device::pcie_h2d;
    h2d.host_memory_class = plan::HostMemoryClass::pinned;
    h2d.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 1024.0, 0.5, 0.5, 4, 1024});
    check(plan::insert_measurement_series(s, h2d, &diag), "fused kv h2d series inserts");
    check(plan::record_residency_point(s, plan::ResidencySeries::Direction::shrink, 8 << 20, shrink_ms, shrink_ms, 4,
                                       &diag),
          "fused shrink records");
    check(plan::record_residency_point(s, plan::ResidencySeries::Direction::shrink, 64 << 20, shrink_ms * 8,
                                       shrink_ms * 8, 4, &diag),
          "fused shrink 2 records");
    check(plan::record_residency_point(s, plan::ResidencySeries::Direction::grow, 8 << 20, grow_ms, grow_ms, 4, &diag),
          "fused grow records");
    check(plan::record_residency_point(s, plan::ResidencySeries::Direction::grow, 64 << 20, grow_ms * 8, grow_ms * 8,
                                       4, &diag),
          "fused grow 2 records");
    s.graph_capture_ms = {0.01, plan::TimeCountedBy::measurement, 4, "graph_capture", false};
    s.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy_start", false};
    s.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};
    return s;
  };
  auto cache_fused_graphs = [](plan::BakedState& b) {
    for (int r = 1; r <= FLYX_MAX_ROWS; ++r) {
      for (int exp : {8, 0}) {
        for (auto cp : {interfaces::ColdExpertPath::gpu_reads_ram, interfaces::ColdExpertPath::gpu_and_cpu,
                        interfaces::ColdExpertPath::cpu}) {
          plan::OffloadPlan p = plan(exp, r);
          p.cold_path = cp;
          b.cached_graph_plans.push_back(p);
        }
      }
    }
    b.cached_graph_plans.push_back(plan(8, 64));
    b.cached_graph_plans.push_back(plan(0, 64));
  };

  // Part A: 1+3 vs 2+2, host KV [0,4] vs [2,2] with device_positions=2, per-session KV split,
  // no table/no cells, narrower width=2 refused, move bound pruning, and STRICTLY 0-alloc!
  {
    sliding_window_cfg = 0;
    plan::SpeedTable s = build_fused_speed(0, 100.0, 100.0);
    plan::TimeSource time(s, plan::BatchKind::fused_decode);
    plan::BakedState b = scene_baked();
    b.residency = {plan::LayerResidency{true, 8, 2}};  // host KV starts at position 2!
    b.session_kv_layouts = {{2}, {100}};               // session 0: dev_pos=2, session 1: dev_pos=100
    cache_fused_graphs(b);
    plan::OffloadPlan p_ram = plan(8, 4);
    p_ram.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    plan::OffloadPlan p_hyb = plan(8, 4);
    p_hyb.cold_path = interfaces::ColdExpertPath::gpu_and_cpu;
    plan::OffloadPlan p_cpu = plan(8, 4);
    p_cpu.cold_path = interfaces::ColdExpertPath::cpu;
    plan::OffloadPlan p_move = plan(0, 4);
    p_move.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    plan::OffloadPlan p_ram2 = plan(8, 2);
    p_ram2.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    plan::OffloadPlan p_ram64 = plan(8, 64);
    p_ram64.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;

    plan::PassPricer pricer(b, s, plan::BatchKind::fused_decode, plan::LayerWorkIntoFn(fused_work_into), 1);
    plan::MoveCost moves(time);

    // 1+3 vs 2+2 at same context (session 1 -> all GPU KV) price differently!
    const std::array<plan::RequestShape, 2> r13 = {plan::RequestShape{100, 1, 1}, plan::RequestShape{100, 3, 1}};
    const std::array<plan::RequestShape, 2> r22 = {plan::RequestShape{100, 2, 1}, plan::RequestShape{100, 2, 1}};
    const plan::PricedTime x13 = plan::price_fused(b, p_ram, r13, pricer, moves, b.split_rules);
    const plan::PricedTime y22 = plan::price_fused(b, p_ram, r22, pricer, moves, b.split_rules);
    check(x13.ok && y22.ok && !near(x13.ms, y22.ms) && x13.ms > y22.ms,
          "1+3 vs 2+2 rows at the same context price differently from real geometry");

    // Unknown session in RequestShape refuses explicitly (never falls back to base residency).
    const std::array<plan::RequestShape, 2> r_bad_sess = {plan::RequestShape{0, 1, 0}, plan::RequestShape{4, 1, 99}};
    const plan::PricedTime bad_p = plan::price_fused(b, p_ram2, r_bad_sess, pricer, moves, b.split_rules);
    check(!bad_p.ok && bad_p.missing.find("unknown session") != std::string::npos,
          "price_fused refuses unknown session ID instead of falling back to base residency");

    // [0, 4] vs [2, 2] on session 0 (host KV starts at position 2):
    // [0, 4] has host reads max(0, 1-2)+max(0, 5-2) = 0 + 3 = 3 positions (1.5 ms)
    // [2, 2] has host reads max(0, 3-2)+max(0, 3-2) = 1 + 1 = 2 positions (1.0 ms)
    const std::array<plan::RequestShape, 2> r04_s0 = {plan::RequestShape{0, 1, 0}, plan::RequestShape{4, 1, 0}};
    const std::array<plan::RequestShape, 2> r22_s0 = {plan::RequestShape{2, 1, 0}, plan::RequestShape{2, 1, 0}};
    const plan::PricedTime p04 = plan::price_fused(b, p_ram2, r04_s0, pricer, moves, b.split_rules);
    const plan::PricedTime p22 = plan::price_fused(b, p_ram2, r22_s0, pricer, moves, b.split_rules);
    check(p04.ok && p22.ok && near(p04.ms - p22.ms, 0.5, 1e-4),
          "[0,4] vs [2,2] with host KV starting at position 2 price differently (3 vs 2 host reads)");

    // Session 1 has dev_pos=100 -> 0 host reads for [0,4] -> cheaper than session 0!
    const std::array<plan::RequestShape, 2> r04_s1 = {plan::RequestShape{0, 1, 1}, plan::RequestShape{4, 1, 1}};
    const plan::PricedTime p04_s1 = plan::price_fused(b, p_ram2, r04_s1, pricer, moves, b.split_rules);
    check(p04_s1.ok && p04.ms > p04_s1.ms + 1.0,
          "per-session KV split from RequestShape::session drives host KV read price");

    // ONLY width-64 quoted never rewrites to width 4 (explicit refusal).
    plan::PlanDomain domain;
    domain.kind = plan::BatchKind::fused_decode;
    domain.rows_max = FLYX_MAX_ROWS;
    domain.ctx_max = 200;
    std::string missing;
    auto wide_only = plan::PlanTable::build(domain, {p_ram64}, pricer, moves, plan::choose, &missing, "wide-only");
    check(!wide_only.has_value(),
          "fused build with ONLY width-64 quoted refuses instead of rewriting width-64 to 1..FLYX_MAX_ROWS");

    // Build tableless fused pricer handle with exact launch-width candidates: NO nodes, NO cells!
    missing.clear();
    auto fused_tbl = plan::PlanTable::build(domain, {p_ram, p_hyb, p_cpu, p_move, p_ram2}, pricer, moves, plan::choose,
                                            &missing, "fused-no-table");
    check(fused_tbl.has_value() && fused_tbl->valid, "fused handle builds (" + missing + ")");
    if (!fused_tbl) return;
    check(fused_tbl->nodes.empty() && fused_tbl->leaf_count == 0,
          "fused_decode has NO table and NO cells");
    plan::NoPlanReason fc_reason = plan::NoPlanReason::none;
    check(plan::find_cell(*fused_tbl, plan::make_work_key(r13), nullptr, &fc_reason) == nullptr &&
              fc_reason == plan::NoPlanReason::no_table,
          "find_cell reports no_table on fused_decode");

    plan::PickScratch scratch;
    fused_tbl->init_scratch(scratch);
    const plan::WorkKey k13 = plan::make_work_key(r13);
    // Warmup + STRICTLY 0-alloc check across 3 cold paths + move bound pruning!
    const auto warm = plan::pick_offload_plan(*fused_tbl, k13, scratch);
    check(warm.plan != nullptr && warm.plan->rows_per_pass == 4 &&
              warm.plan->cold_path == interfaces::ColdExpertPath::gpu_and_cpu,
          "fused picks cheapest cold path (gpu_and_cpu) with exact launch width == 4");
    check(scratch.fused_moves_pruned_by_bound == 1,
          "expensive move candidate (200 ms >= best_stay) pruned by physical bound");

    // Unknown session in fused lookup refuses explicitly.
    check(plan::pick_offload_plan(*fused_tbl, plan::make_work_key(r_bad_sess), scratch) ==
              plan::PickedPlan{nullptr, plan::NoPlanReason::no_table},
          "fused lookup refuses unknown session ID (never falls back to base residency)");

    g_allocs = 0;
    for (int i = 0; i < 200; ++i) {
      const auto p = plan::pick_offload_plan(*fused_tbl, k13, scratch);
      check(p.plan != nullptr, "warmed fused pick succeeds");
    }
    check(g_allocs == 0, "warmed fused_decode exact lookup allocates strictly ZERO bytes");

    // Launch wider than FLYX_MAX_ROWS refuses with launch_too_wide!
    std::array<plan::RequestShape, FLYX_MAX_ROWS + 1> too_wide{};
    for (auto& rq : too_wide) rq = plan::RequestShape{0, 1, 0};
    check(plan::pick_offload_plan(*fused_tbl, plan::make_work_key(too_wide), scratch) ==
              plan::PickedPlan{nullptr, plan::NoPlanReason::launch_too_wide},
          "fused launch wider than FLYX_MAX_ROWS returns NoPlanReason::launch_too_wide");

    // Narrower (width=2) + wider (width=64) candidates NEVER serve R=4 (neither split nor rewrite)!
    auto narrow_tbl =
        plan::PlanTable::build(domain, {plan(8, 2), p_ram64}, pricer, moves, plan::choose, &missing, "narrow");
    check(narrow_tbl.has_value(), "narrow+wide64 fused handle builds for exact R=2");
    if (narrow_tbl) {
      plan::PickScratch nsc;
      narrow_tbl->init_scratch(nsc);
      const std::array<plan::RequestShape, 2> r2 = {plan::RequestShape{0, 1, 0}, plan::RequestShape{0, 1, 0}};
      check(plan::pick_offload_plan(*narrow_tbl, plan::make_work_key(r2), nsc).plan != nullptr,
            "width=2 candidate serves exact R=2");
      check(plan::pick_offload_plan(*narrow_tbl, k13, nsc) ==
                plan::PickedPlan{nullptr, plan::NoPlanReason::launch_too_wide},
            "R=4 with only width=2 and width=64 quoted returns launch_too_wide (never splits or rewrites width-64)");
    }
  }

  // Part B: Cheap move candidate (round-trip < best_stay_ms) is NOT pruned and CAN win!
  {
    sliding_window_cfg = 0;
    plan::SpeedTable s = build_fused_speed(0, 0.005, 0.005);  // round-trip = 0.01 ms << stay (~0.5 ms)
    plan::TimeSource time(s, plan::BatchKind::fused_decode);
    plan::BakedState b = scene_baked();
    b.session_kv_layouts = {{0}};
    cache_fused_graphs(b);
    plan::OffloadPlan p_stay = plan(8, 4);
    plan::OffloadPlan p_move = plan(0, 4);  // saves 0.05 ms on pass vs 0.01 ms move -> wins!
    plan::PassPricer pricer(b, s, plan::BatchKind::fused_decode, plan::LayerWorkIntoFn(fused_work_into), 1);
    plan::MoveCost moves(time);
    plan::PlanDomain domain;
    domain.kind = plan::BatchKind::fused_decode;
    domain.rows_max = 8;
    domain.ctx_max = 200;
    auto tbl = plan::PlanTable::build(domain, {p_stay, p_move}, pricer, moves, plan::choose, nullptr, "cheap-move");
    check(tbl.has_value(), "cheap-move fused handle builds");
    if (tbl) {
      plan::PickScratch sc;
      tbl->init_scratch(sc);
      const std::array<plan::RequestShape, 2> reqs = {plan::RequestShape{10, 2, 0}, plan::RequestShape{10, 2, 0}};
      const auto picked = plan::pick_offload_plan(*tbl, plan::make_work_key(reqs), sc);
      check(sc.fused_moves_pruned_by_bound == 0,
            "cheap move candidate (round_trip < best_stay) is NOT pruned by physical bound");
      check(picked.plan != nullptr && picked.plan->experts_per_layer == 0,
            "cheap move candidate is priced and wins when total < stay");
    }
  }

  // Part C: Sliding-window fused [0, 8] vs [4, 4] with sliding_window=4 price differently!
  {
    sliding_window_cfg = 4;
    plan::SpeedTable s = build_fused_speed(4, 100.0, 100.0);
    plan::TimeSource time(s, plan::BatchKind::fused_decode);
    plan::BakedState b = scene_baked();
    b.residency = {plan::LayerResidency{true, 8, 100}};
    b.session_kv_layouts = {{100}};
    b.layer_static = {plan::LayerStatic{8, 2, 128.0, /*sliding_window=*/4}};
    cache_fused_graphs(b);
    plan::PassPricer pricer(b, s, plan::BatchKind::fused_decode, plan::LayerWorkIntoFn(fused_work_into), 1);
    plan::MoveCost moves(time);
    const std::array<plan::RequestShape, 2> r08 = {plan::RequestShape{0, 1, 0}, plan::RequestShape{8, 1, 0}};
    const std::array<plan::RequestShape, 2> r44 = {plan::RequestShape{4, 1, 0}, plan::RequestShape{4, 1, 0}};
    const plan::PricedTime p08 = plan::price_fused(b, plan(8, 2), r08, pricer, moves, b.split_rules);
    const plan::PricedTime p44 = plan::price_fused(b, plan(8, 2), r44, pricer, moves, b.split_rules);
    check(p08.ok && p44.ok && p44.ms > p08.ms,
          "sliding_window=4 fused [4,4] (8 pairs) prices higher than [0,8] (5 pairs)");
  }
}

void interior_unmeasured_scope_and_branch_points() {
  // Finding 2 Probe A: rows 2..7 at context 0 where ONLY row 4 needs an
  // unmeasured kernel ("k_unmeasured"). The model reports its branch points
  // {4, 5} via set_branch_points_fn, so row 4 is isolated as its own cell:
  // - single-candidate build MUST refuse (never return an unpriceable plan at row 4);
  // - two-candidate build (Plan A fast/unmeasured at row 4, Plan B slower/measured
  //   everywhere) returns Plan A on rows 2,3,5,6,7 and Plan B on row 4!
  plan::SpeedTable s;
  s.version = 1;
  std::string diag;
  for (int ctx = 0; ctx <= 12; ++ctx) {
    for (auto [kname, rate] : std::array<std::pair<const char*, double>, 2>{{{"kA", 1.0}, {"kB", 2.0}}}) {
      plan::MeasurementSeries ms;
      ms.varies = plan::MeasurementSeries::Varies::rows;
      ms.precision = FLYX_DT_BF16;
      ms.device = interfaces::WorkStage::Device::gpu;
      ms.kernel = kname;
      ms.dims = dims();
      ms.cpu_threads = 1;
      ms.fixed_context_pos = ctx;
      for (int r : {1, 2, 7, 8}) {
        ms.points.push_back(plan::MeasurementSeries::Point{r, ctx, ctx, double(r) * 10.0, rate * r, rate * r, 4, 0});
      }
      check(plan::insert_measurement_series(s, ms, &diag), "probe2A series inserts");
    }
  }
  s.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "graph_capture", false};

  plan::BakedState b;
  b.residency = {plan::LayerResidency{true, 0, 0}};
  b.layer_static = {plan::LayerStatic{0, 0, 0.0}};
  b.cpu_threads = 1;
  plan::OffloadPlan pA = plan(0, 8);
  pA.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  plan::OffloadPlan pB = plan(0, 8);
  pB.cold_path = interfaces::ColdExpertPath::cpu;
  b.cached_graph_plans = {pA, pB};

  auto layer_fn = [](int, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork w;
    w.rows = in.shape.rows;
    w.context_pos = in.shape.context_pos;
    interfaces::WorkStage g;
    g.stage_id = "g";
    g.device = interfaces::WorkStage::Device::gpu;
    g.precision = FLYX_DT_BF16;
    if (in.placement.cold_path == interfaces::ColdExpertPath::gpu_reads_ram) {
      g.kernel = (in.shape.rows == 4) ? "k_unmeasured" : "kA";
    } else {
      g.kernel = "kB";
    }
    g.flops = double(in.shape.rows) * 10.0;
    g.dims = dims();
    w.stages.push_back(g);
    return w;
  };
  plan::TimeSource ts(s, plan::BatchKind::single);
  plan::PassPricer pricer(b, s, plan::BatchKind::single, layer_fn, 1);
  pricer.set_branch_points_fn(
      [](int, const interfaces::LayerPlacementInput& pl, int, int64_t) -> interfaces::LayerWorkBranchPoints {
        interfaces::LayerWorkBranchPoints bp;
        if (pl.cold_path == interfaces::ColdExpertPath::gpu_reads_ram) {
          bp.row_edges = {4, 5};  // switches to k_unmeasured at row 4, back to kA at row 5
        }
        return bp;
      });
  plan::MoveCost moves(ts);
  plan::PlanDomain dom;
  dom.kind = plan::BatchKind::single;
  dom.rows_max = 8;
  dom.ctx_max = 8;
  std::string missing;
  auto single_refused = plan::PlanTable::build(dom, {pA}, pricer, moves, plan::choose, &missing, "probe2A-single");
  check(!single_refused.has_value() && missing.find("k_unmeasured") != std::string::npos,
        "interior row-4 unmeasured kernel refuses single-candidate build naming k_unmeasured");

  auto dual_tbl = plan::PlanTable::build(dom, {pA, pB}, pricer, moves, plan::choose, &missing, "probe2A-dual");
  check(dual_tbl.has_value() && dual_tbl->valid, "dual-candidate table builds around row-4 unmeasured gap");
  if (dual_tbl) {
    plan::PickScratch sc;
    dual_tbl->init_scratch(sc);
    for (int r = 2; r <= 7; ++r) {
      const auto picked = plan::pick_offload_plan(*dual_tbl, plan::make_single_key(r, 0), sc);
      const plan::OffloadPlan expected = (r == 4) ? pB : pA;
      check(picked.plan != nullptr && *picked.plan == expected,
            r == 4 ? "row 4 never returns unpriceable pA (picks pB)" : "non-gap rows 2,3,5,6,7 pick fast pA");
    }
  }

  // Shifted later-pass scope gap: width=4, ctx=4 unmeasured for pA (measured
  // at ctx 0..3 and 5..12), so at (c=0, r=8) pass 2 starts at ctx=4!
  plan::SpeedTable s_gap;
  s_gap.version = 2;
  for (int ctx = 0; ctx <= 12; ++ctx) {
    for (auto [kname, rate] : std::array<std::pair<const char*, double>, 2>{{{"kA", 1.0}, {"kB", 2.0}}}) {
      if (std::string(kname) == "kA" && ctx == 4) continue;  // interior ctx=4 gap for kA!
      plan::MeasurementSeries ms;
      ms.varies = plan::MeasurementSeries::Varies::rows;
      ms.precision = FLYX_DT_BF16;
      ms.device = interfaces::WorkStage::Device::gpu;
      ms.kernel = kname;
      ms.dims = dims();
      ms.cpu_threads = 1;
      ms.fixed_context_pos = ctx;
      for (int r : {1, 4, 8}) {
        ms.points.push_back(plan::MeasurementSeries::Point{r, ctx, ctx, double(r) * 10.0, rate * r, rate * r, 4, 0});
      }
      check(plan::insert_measurement_series(s_gap, ms, &diag), "ctx-gap series inserts");
    }
  }
  s_gap.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "graph_capture", false};
  plan::OffloadPlan pA4 = plan(0, 4);
  pA4.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  plan::OffloadPlan pB4 = plan(0, 4);
  pB4.cold_path = interfaces::ColdExpertPath::cpu;
  b.cached_graph_plans = {pA4, pB4};
  auto simple_fn = [](int, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork w;
    w.rows = in.shape.rows;
    w.context_pos = in.shape.context_pos;
    interfaces::WorkStage g;
    g.stage_id = "g";
    g.device = interfaces::WorkStage::Device::gpu;
    g.precision = FLYX_DT_BF16;
    g.kernel = (in.placement.cold_path == interfaces::ColdExpertPath::gpu_reads_ram) ? "kA" : "kB";
    g.flops = double(in.shape.rows) * 10.0;
    g.dims = dims();
    w.stages.push_back(g);
    return w;
  };
  plan::TimeSource ts_gap(s_gap, plan::BatchKind::single);
  plan::PassPricer pr_gap(b, s_gap, plan::BatchKind::single, simple_fn, 1);
  plan::MoveCost mv_gap(ts_gap);
  plan::PlanDomain dom_gap;
  dom_gap.kind = plan::BatchKind::single;
  dom_gap.rows_max = 8;
  dom_gap.ctx_max = 12;
  auto gap_tbl = plan::PlanTable::build(dom_gap, {pA4, pB4}, pr_gap, mv_gap, plan::choose, &missing, "shifted-gap");
  check(gap_tbl.has_value() && gap_tbl->valid, "shifted later-pass ctx-gap table builds");
  if (gap_tbl) {
    plan::PickScratch sc;
    gap_tbl->init_scratch(sc);
    // (c=0, r=4): 1 pass at ctx 0 -> kA measured -> picks pA4.
    const auto p_ok = plan::pick_offload_plan(*gap_tbl, plan::make_single_key(4, 0), sc);
    check(p_ok.plan && *p_ok.plan == pA4, "(c=0, r=4) stays on measured ctx=0 and picks pA4");
    // (c=0, r=8): pass 0 at ctx 0, pass 1 at ctx 4 (UNMEASURED for kA!) -> MUST pick pB4!
    const auto p_shifted = plan::pick_offload_plan(*gap_tbl, plan::make_single_key(8, 0), sc);
    check(p_shifted.plan && *p_shifted.plan == pB4,
          "(c=0, r=8) shifted pass 2 at unmeasured ctx=4 never returns pA4 (picks pB4)");
  }
}

void class_k_first_long_pass_boundaries() {
  // Finding 2 Probe B: width=32, fresh_last=0, fresh_cut=0 across r=32..36
  // ([32], [32,1], [17,17], [18,17], [19,17]) and r=64..66 ([32,32], [31,17,17], [32,17,17]).
  // Edge 34 and edge 65 MUST be reported by split_passes_branch_points so no cell
  // spans a non-pass-wise-monotone jump, and every point matches exact pricing!
  plan::BakedState b = scene_baked();
  b.split_rules.fresh_cut = 0;
  b.split_rules.fresh_last = 0;
  b.cached_graph_plans = {plan(8, 1), plan(8, 32), plan(0, 64)};
  plan::SpeedTable s = priced_speed(80);
  plan::TimeSource ts(s, plan::BatchKind::single);
  plan::PassPricer pricer(b, s, plan::BatchKind::single, plan::LayerWorkIntoFn(fake_moe_into), 1);
  plan::MoveCost moves(ts);
  plan::PlanDomain dom;
  dom.kind = plan::BatchKind::single;
  dom.rows_max = 68;
  dom.ctx_max = 68;
  std::string missing;
  auto tbl = plan::PlanTable::build(dom, {plan(8, 32), plan(0, 64)}, pricer, moves, plan::choose, &missing, "class-k");
  check(tbl.has_value() && tbl->valid, "Class-K fresh_last=0 table builds (" + missing + ")");
  if (!tbl) return;
  auto has_edge = [&](int r) {
    return std::find(tbl->row_edges.begin(), tbl->row_edges.end(), r) != tbl->row_edges.end();
  };
  check(has_edge(34) && has_edge(65), "table row_edges record [32,1]->[17,17] branch point 34 and 65");
  plan::PickScratch sc;
  tbl->init_scratch(sc);
  for (int r : {32, 33, 34, 35, 36, 63, 64, 65, 66}) {
    const auto k = plan::make_single_key(r, 0);
    const auto p0 = plan::price_detailed(b, plan(8, 32), k, pricer, moves, b.split_rules);
    const auto p1 = plan::price_detailed(b, plan(0, 64), k, pricer, moves, b.split_rules);
    const plan::OffloadPlan expected = (p0.total.ms <= p1.total.ms) ? plan(8, 32) : plan(0, 64);
    const auto picked = plan::pick_offload_plan(*tbl, k, sc);
    check(picked.plan != nullptr && *picked.plan == expected,
          "Class-K fresh_last=0 lookup matches exact winner across r=32..36 & 63..66");
  }
  // Also verify with high K (multi-survivor cell spanning 33->34 via per-candidate pieces)
  // that exact winner is still returned at every point with no global edge grid!
  dom.t_price_ms = 0.0001;
  auto tbl_hi_k = plan::PlanTable::build(dom, {plan(8, 32), plan(0, 64)}, pricer, moves, plan::choose, &missing,
                                         "class-k-hi-k");
  check(tbl_hi_k.has_value() && tbl_hi_k->valid, "Class-K high-K Rev-4 table builds (" + missing + ")");
  if (tbl_hi_k) {
    plan::PickScratch sc2;
    tbl_hi_k->init_scratch(sc2);
    for (int r : {32, 33, 34, 35, 36, 63, 64, 65, 66}) {
      const auto k = plan::make_single_key(r, 0);
      const auto p0 = plan::price_detailed(b, plan(8, 32), k, pricer, moves, b.split_rules);
      const auto p1 = plan::price_detailed(b, plan(0, 64), k, pricer, moves, b.split_rules);
      const plan::OffloadPlan expected = (p0.total.ms <= p1.total.ms) ? plan(8, 32) : plan(0, 64);
      const auto picked = plan::pick_offload_plan(*tbl_hi_k, k, sc2);
      check(picked.plan != nullptr && *picked.plan == expected,
            "Class-K high-K Rev-4 lookup matches exact winner across r=32..36 & 63..66");
    }
  }
}

void monotonicity_property_test() {
  Fixture f;
  f.baked.cached_graph_plans = {plan(8, 1), plan(8, 8), plan(4, 32), plan(0, 64)};
  f.baked.move_bytes.push_back(plan::MoveByteQuote{8, 4, 4 << 20, 0, false});
  f.baked.move_bytes.push_back(plan::MoveByteQuote{4, 8, 0, 4 << 20, false});
  const std::vector<plan::OffloadPlan> cands = {plan(8, 8), plan(4, 32), plan(0, 64)};
  // Also make cost strictly rise with context_length so price(c+1, r) > price(c, r) is tested non-trivially.
  auto ctx_moe = [](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    auto w = fake_moe(layer, in);
    if (w) w->stages[0].flops += double(in.shape.context_pos) * 0.1;
    return w;
  };
  plan::PassPricer ctx_pricer(f.baked, f.speed, plan::BatchKind::single, ctx_moe, 1);
  auto table =
      plan::PlanTable::build(plan::PlanDomain{plan::BatchKind::single, 128, 128, 0.0, true}, cands, ctx_pricer, f.moves);
  check(table.has_value(), "monotonicity table builds");
  if (!table) return;
  std::mt19937 rng(42);
  for (const auto& n : table->nodes) {
    if (!n.leaf || n.cell.unreachable) continue;
    const auto& cell = n.cell;
    if (cell.rows_hi <= cell.rows_lo && cell.ctx_hi <= cell.ctx_lo) continue;
    std::uniform_int_distribution<int> rdist(cell.rows_lo, cell.rows_hi);
    std::uniform_int_distribution<int64_t> cdist(cell.ctx_lo, cell.ctx_hi);
    for (int trial = 0; trial < 4; ++trial) {
      const int r = rdist(rng);
      const int64_t c = cdist(rng);
      if (int64_t(r) + c > 128) continue;
      for (const auto& p : cands) {
        const auto p0 = plan::price_detailed(f.baked, p, plan::make_single_key(r, int(c)), ctx_pricer, f.moves,
                                             f.baked.split_rules);
        check(p0.total.ok, "monotonicity base key prices");
        if (r + 1 <= cell.rows_hi && int64_t(r + 1) + c <= 128) {
          const auto pr = plan::price_detailed(f.baked, p, plan::make_single_key(r + 1, int(c)), ctx_pricer, f.moves,
                                               f.baked.split_rules);
          check(pr.total.ok && pr.total.ms + 1e-12 >= p0.total.ms, "price(c, r+1) >= price(c, r) inside cell");
        }
        if (c + 1 <= cell.ctx_hi && int64_t(r) + c + 1 <= 128) {
          const auto pc = plan::price_detailed(f.baked, p, plan::make_single_key(r, int(c + 1)), ctx_pricer, f.moves,
                                               f.baked.split_rules);
          check(pc.total.ok && pc.total.ms + 1e-12 >= p0.total.ms, "price(c+1, r) >= price(c, r) inside cell");
        }
      }
    }
  }
}

void section5_counterexample_k_closure() {
  // Exact Section 5 counterexample:
  // On x = r - 1 in {0, 1, 2}, y = c in {0, 1, 2}:
  // Candidate A (kernel "kA"): time = 1 + x + 4*y
  // Candidate B (kernel "kB"): time = 2 + 4*x + y
  // Wait: at (0,0) -> A=1 < B=2 (A); at (2,2) -> A=11 < B=12 (A); at (0,2) -> A=9 > B=4 (B)!
  plan::SpeedTable s;
  s.version = 1;
  std::string diag;
  for (int y = 0; y <= 5; ++y) {
    plan::MeasurementSeries sA, sB;
    sA.varies = plan::MeasurementSeries::Varies::rows;
    sA.precision = FLYX_DT_BF16;
    sA.device = interfaces::WorkStage::Device::gpu;
    sA.kernel = "kA";
    sA.dims = dims();
    sA.fixed_context_pos = y;
    sB = sA;
    sB.kernel = "kB";
    for (int r : {1, 2, 3}) {
      const int x = r - 1;
      plan::MeasurementSeries::Point pA{r, y, y, double(r), 1.0 + x + 4.0 * y, 1.0 + x + 4.0 * y, 4, 0};
      plan::MeasurementSeries::Point pB{r, y, y, double(r), 2.0 + 4.0 * x + y, 2.0 + 4.0 * x + y, 4, 0};
      sA.points.push_back(pA);
      sB.points.push_back(pB);
    }
    check(plan::insert_measurement_series(s, sA, &diag) && plan::insert_measurement_series(s, sB, &diag),
          "counterexample series insert");
  }
  plan::BakedState b;
  b.residency = {plan::LayerResidency{true, 0, 0}};
  b.layer_static = {plan::LayerStatic{0, 0, 0.0}};
  plan::OffloadPlan pA = plan(0, 8);
  pA.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  plan::OffloadPlan pB = plan(0, 8);
  pB.cold_path = interfaces::ColdExpertPath::cpu;
  b.cached_graph_plans = {plan(0, 1), pA, pB};
  auto layer_fn = [](int, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork w;
    w.rows = in.shape.rows;
    w.context_pos = in.shape.context_pos;
    interfaces::WorkStage g;
    g.stage_id = "g";
    g.device = interfaces::WorkStage::Device::gpu;
    g.precision = FLYX_DT_BF16;
    g.kernel = (in.placement.cold_path == interfaces::ColdExpertPath::gpu_reads_ram) ? "kA" : "kB";
    g.flops = double(in.shape.rows);
    g.dims = dims();
    w.stages.push_back(g);
    return w;
  };
  plan::TimeSource time(s, plan::BatchKind::single);
  plan::PassPricer pricer(b, s, plan::BatchKind::single, layer_fn, 1);
  plan::MoveCost moves(time);

  // Test both K=1 (bisects down to 1x1) and K>=2 (closes multi-survivor cell and prices at lookup).
  for (double t_price : {0.0, 0.0001}) {
    plan::PlanDomain domain;
    domain.kind = plan::BatchKind::single;
    domain.rows_max = 3;
    domain.ctx_max = 5;  // covers all (x in 0..2, y in 0..2) since r+c <= 3+2 = 5
    domain.t_price_ms = t_price;
    std::string missing;
    auto table = plan::PlanTable::build(domain, {pA, pB}, pricer, moves, plan::choose, &missing);
    check(table.has_value(), "counterexample table builds (" + missing + ")");
    if (!table) continue;
    plan::PickScratch scratch;
    table->init_scratch(scratch);
    if (t_price > 0) check(table->k_survivors >= 2, "K >= 2 for tiny t_price_ms");
    for (int r = 1; r <= 3; ++r) {
      for (int c = 0; c <= 2; ++c) {
        const int x = r - 1;
        const int y = c;
        const double vA = 1.0 + x + 4.0 * y;
        const double vB = 2.0 + 4.0 * x + y;
        const plan::OffloadPlan& expected = (vA <= vB) ? pA : pB;
        const auto picked = plan::pick_offload_plan(*table, plan::make_single_key(r, c), scratch);
        check(picked.plan != nullptr && *picked.plan == expected,
              "counterexample returns exact true winner at every point");
      }
    }
    const auto at02 = plan::pick_offload_plan(*table, plan::make_single_key(1, 2), scratch);
    check(at02.plan && *at02.plan == pB, "counterexample picks B at (x=0, y=2) despite A winning (0,0) and (2,2)");
  }
}

void refusals_never_clamp_or_fallback() {
  check(plan::PlanDomain{}.collect_trace == false, "PlanDomain::collect_trace defaults to false (off by default)");
  plan::PickScratch scratch;
  plan::PlanTable empty_tbl;
  check(plan::pick_offload_plan(empty_tbl, plan::make_single_key(1, 0), scratch) ==
            plan::PickedPlan{nullptr, plan::NoPlanReason::no_table},
        "invalid table refuses with no_table");

  Fixture f;
  f.baked.cached_graph_plans = {plan(8, 1), plan(8, 8)};
  auto table = build(f, 32, 64, {plan(8, 8)});
  check(table.has_value(), "refusal test table builds");
  if (!table) return;

  const std::array<plan::RequestShape, 1> fused_one = {plan::RequestShape{0, 1, 0}};
  check(plan::pick_offload_plan(*table, plan::make_work_key(fused_one), scratch) ==
            plan::PickedPlan{nullptr, plan::NoPlanReason::wrong_batch_kind},
        "fused key against single table returns wrong_batch_kind");
  check(plan::pick_offload_plan(*table, plan::make_single_key(0, 0), scratch) ==
            plan::PickedPlan{nullptr, plan::NoPlanReason::rows_out_of_range},
        "rows = 0 returns rows_out_of_range (no clamping)");
  check(plan::pick_offload_plan(*table, plan::make_single_key(33, 0), scratch) ==
            plan::PickedPlan{nullptr, plan::NoPlanReason::rows_out_of_range},
        "rows > rows_max returns rows_out_of_range (no clamping)");
  check(plan::pick_offload_plan(*table, plan::make_single_key(1, -1), scratch) ==
            plan::PickedPlan{nullptr, plan::NoPlanReason::context_out_of_range},
        "negative context returns context_out_of_range");
  check(plan::pick_offload_plan(*table, plan::make_single_key(20, 45), scratch) ==
            plan::PickedPlan{nullptr, plan::NoPlanReason::context_out_of_range},
        "c + r > ctx_max (45 + 20 > 64) returns context_out_of_range");

  // Fused domain refusals:
  table->domain.kind = plan::BatchKind::fused_decode;
  table->domain.rows_max = 16;
  table->domain.ctx_max = 100;
  plan::WorkKey fkey;
  fkey.kind = plan::BatchKind::fused_decode;
  fkey.rows = 17;
  check(plan::pick_offload_plan(*table, fkey, scratch) ==
            plan::PickedPlan{nullptr, plan::NoPlanReason::launch_too_wide},
        "fused rows > FLYX_MAX_ROWS returns launch_too_wide");
  const std::array<plan::RequestShape, 1> oob_ctx = {plan::RequestShape{99, 2, 0}};
  check(plan::pick_offload_plan(*table, plan::make_work_key(oob_ctx), scratch) ==
            plan::PickedPlan{nullptr, plan::NoPlanReason::context_out_of_range},
        "fused request with context + rows > ctx_max returns context_out_of_range");
  check(std::string(plan::no_plan_reason_name(plan::NoPlanReason::launch_too_wide)) == "launch_too_wide",
        "NoPlanReason::launch_too_wide prints its exact name");
}

void graph_capture_paid_once_and_single_sample_refuses() {
  Fixture f;
  // Uncached stay plan: must pay graph_capture_ms ONCE (400 ms), NOT twice (800 ms)!
  f.baked.cached_graph_plans = {};
  const plan::PricedTime p_uncached =
      plan::price(f.baked, plan(8, 8), 0, 8, f.pricer, f.moves, f.baked.split_rules);
  f.baked.cached_graph_plans = {plan(8, 8)};
  const plan::PricedTime p_cached =
      plan::price(f.baked, plan(8, 8), 0, 8, f.pricer, f.moves, f.baked.split_rules);
  check(p_uncached.ok && p_cached.ok && near(p_uncached.ms - p_cached.ms, 400.0),
        "uncached stay plan pays graph_capture_ms ONCE, never 2x");

  // Rebuilt table with cached plan drops graph_capture_ms.
  Fixture f_un;
  f_un.baked.cached_graph_plans = {};
  auto t_un = build(f_un, 16, 16, {plan(8, 8)});
  auto t_ca = build(f, 16, 16, {plan(8, 8)});
  check(t_un.has_value() && t_ca.has_value(), "uncached and cached tables build");
  if (t_un && t_ca) {
    plan::PickScratch su, sc;
    plan::pick_offload_plan(*t_un, plan::make_single_key(8, 0), su);
    plan::pick_offload_plan(*t_ca, plan::make_single_key(8, 0), sc);
    check(near(su.picked_total_ms - sc.picked_total_ms, 400.0),
          "rebuilt cached table drops the single graph_capture_ms charge");
  }

  // Single-sample measurement (sample_count == 1) fails provenance and refuses PlanTable::build.
  f.speed.graph_capture_ms.sample_count = 1;
  Fixture f_bad;
  f_bad.speed.graph_capture_ms.sample_count = 1;
  f_bad.baked.cached_graph_plans = {};
  plan::TimeSource bad_time(f_bad.speed, plan::BatchKind::single);
  plan::PassPricer bad_pricer(f_bad.baked, f_bad.speed, plan::BatchKind::single, fake_moe, 1);
  plan::MoveCost bad_moves(bad_time);
  std::string missing;
  auto refused = plan::PlanTable::build(plan::PlanDomain{plan::BatchKind::single, 16, 16}, {plan(8, 8)}, bad_pricer,
                                        bad_moves, plan::choose, &missing);
  check(!refused.has_value(), "single-sample provenance failure refuses PlanTable::build");
}

int custom_chooser_fn(std::span<const plan::PricedCandidate> priced) {
  return plan::choose(priced);
}

void custom_chooser_name_recorded() {
  Fixture f;
  f.baked.cached_graph_plans = {plan(8, 1), plan(8, 8)};
  auto t = plan::PlanTable::build(plan::PlanDomain{plan::BatchKind::single, 16, 16}, {plan(8, 8)}, f.pricer, f.moves,
                                  custom_chooser_fn, nullptr, "custom", "my_custom_chooser");
  check(t.has_value() && std::string(t->seams.choose) == "my_custom_chooser",
        "PlanTable records the actual injected chooser name");
}

void real_scale_timing() {
  // Real-scale domain (Finding 3): 1024 max rows, 1024 max ctx, 3 candidates
  // (stay w=128, mid w=512, away w=1024), 4 layers, zero-alloc fake_moe_into.
  // Measure actual t_price_ms on the real candidates/workloads into warmed
  // scratch, derive K honestly from measured t_price_ms, and assert:
  //   1. STRICTLY 0 heap allocations on BOTH 1-survivor AND real warmed multi-survivor picks;
  //   2. multi-survivor p99 cleanly inside table->budget_ms!
  plan::BakedState b = scene_baked();
  b.residency = {plan::LayerResidency{true, 8, 0}, plan::LayerResidency{true, 8, 0},
                 plan::LayerResidency{true, 8, 0}, plan::LayerResidency{true, 8, 0}};
  b.layer_static = {plan::LayerStatic{8, 2, 128.0}, plan::LayerStatic{8, 2, 128.0},
                    plan::LayerStatic{8, 2, 128.0}, plan::LayerStatic{8, 2, 128.0}};
  b.move_bytes = {plan::MoveByteQuote{8, 4, 4 << 20, 0, false}, plan::MoveByteQuote{8, 0, 8 << 20, 0, false},
                  plan::MoveByteQuote{4, 8, 0, 4 << 20, false}, plan::MoveByteQuote{0, 8, 0, 8 << 20, false}};
  b.cached_graph_plans = {plan(8, 1), plan(8, 128), plan(4, 512), plan(0, 1024)};
  b.return_graph_plan = plan(8, 1);
  plan::SpeedTable s = priced_speed(1024);
  // Real-scale width grid measures up to w_max=1024 so wider passes genuinely
  // amortize fixed per-pass weight-read overhead (creating real crossover cells).
  {
    std::string diag;
    for (int ctx = 0; ctx <= 1024; ++ctx) {
      plan::MeasurementSeries gemm;
      gemm.varies = plan::MeasurementSeries::Varies::rows;
      gemm.precision = FLYX_DT_BF16;
      gemm.device = interfaces::WorkStage::Device::gpu;
      gemm.kernel = "k";
      gemm.dims = dims();
      gemm.cpu_threads = 1;
      gemm.fixed_context_pos = ctx;
      for (int rows : {128, 512, 1024}) {
        plan::MeasurementSeries::Point p;
        p.rows = rows;
        p.context_pos = ctx;
        p.work = double(rows) * 100.0;
        p.min_ms = 10.0 + 0.1 * rows;
        p.max_ms = 10.0 + 0.1 * rows;
        p.sample_count = 4;
        gemm.points.push_back(p);
      }
      check(plan::insert_measurement_series(s, gemm, &diag), "real-scale wide gpu points insert");
    }
  }
  plan::TimeSource time(s, plan::BatchKind::single);
  plan::PassPricer pricer(b, s, plan::BatchKind::single, plan::LayerWorkIntoFn(fake_moe_into), 1);
  plan::MoveCost moves(time);
  const std::vector<plan::OffloadPlan> cands = {plan(8, 128), plan(4, 512), plan(0, 1024)};

  // Measure honest t_price_ms on the actual candidate set & worst-case multi-pass
  // workloads using pre-reserved scratch (same zero-alloc path as lookup!).
  double measured_t_price_ms = 0.0;
  {
    plan::PassPricerScratch psc;
    psc.reserve(16, 4, 8, 16, 1);
    std::vector<plan::PassShape> pbuf;
    pbuf.reserve(16);
    std::vector<std::vector<interfaces::LayerPlacementInput>> pre_in(cands.size());
    std::vector<std::string> pre_id(cands.size());
    std::vector<plan::PrecomputedMove> pre_mv(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
      for (int l = 0; l < 4; ++l) pre_in[i].push_back(pricer.resolved_layer_input(cands[i], l));
      pre_id[i] = plan::make_placement_id(cands[i]);
      const auto mo = moves.ms(b, cands[i]);
      const auto mb = moves.ms(cands[i], b);
      pre_mv[i] = {mo.ok && mb.ok, mo.proven && mb.proven, mo.ms, mb.ms};
    }
    const std::array<plan::WorkKey, 3> probes = {plan::make_single_key(64, 0), plan::make_single_key(512, 0),
                                                 plan::make_single_key(1024, 0)};
    // Warmup
    for (const auto& pk : probes) {
      for (size_t i = 0; i < cands.size(); ++i) {
        (void)plan::price_detailed(b, cands[i], pk, pricer, moves, b.split_rules, false, nullptr, &psc, &pbuf,
                                   &pre_mv[i], pre_in[i], &pre_id[i]);
      }
    }
    std::vector<double> price_ns;
    price_ns.reserve(900);
    for (int iter = 0; iter < 100; ++iter) {
      for (const auto& pk : probes) {
        for (size_t i = 0; i < cands.size(); ++i) {
          const auto a = std::chrono::steady_clock::now();
          const auto bd = plan::price_detailed(b, cands[i], pk, pricer, moves, b.split_rules, false, nullptr, &psc,
                                               &pbuf, &pre_mv[i], pre_in[i], &pre_id[i]);
          const auto z = std::chrono::steady_clock::now();
          check(bd.total.ok, "t_price calibration probe succeeds");
          price_ns.push_back(double(std::chrono::duration_cast<std::chrono::nanoseconds>(z - a).count()));
        }
      }
    }
    std::sort(price_ns.begin(), price_ns.end());
    const double p99_ns = price_ns[size_t(0.99 * double(price_ns.size() - 1))];
    measured_t_price_ms = std::max(0.001, p99_ns / 1e6);
  }

  plan::PlanDomain domain;
  domain.kind = plan::BatchKind::single;
  domain.rows_max = 1024;
  domain.ctx_max = 1024;
  domain.t_price_ms = measured_t_price_ms;
  domain.collect_trace = false;
  const auto t0 = std::chrono::steady_clock::now();
  auto table = plan::PlanTable::build(domain, cands, pricer, moves, plan::choose, nullptr, "real-scale");
  const auto t1 = std::chrono::steady_clock::now();
  check(table.has_value(), "real-scale table builds");
  if (!table) return;
  const double build_ms =
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1000.0;

  std::map<size_t, size_t> hist;
  plan::WorkKey key_single_example{};
  plan::WorkKey key_multi_example{};
  bool has_single_cell = false;
  bool has_multi_cell = false;
  for (const auto& n : table->nodes) {
    if (!n.leaf || n.cell.unreachable) continue;
    ++hist[n.cell.survivors.size()];
    if (!has_single_cell && n.cell.survivors.size() == 1 && int64_t(n.cell.rows_lo) + n.cell.ctx_lo <= 1024) {
      has_single_cell = true;
      key_single_example = plan::make_single_key(n.cell.rows_lo, int(n.cell.ctx_lo));
    }
    if (!has_multi_cell && n.cell.survivors.size() > 1 && int64_t(n.cell.rows_lo) + n.cell.ctx_lo <= 1024) {
      has_multi_cell = true;
      key_multi_example = plan::make_single_key(n.cell.rows_lo, int(n.cell.ctx_lo));
    }
  }
  check(has_multi_cell, "real-scale Rev-4 high-K table closes multi-survivor cell without global edges");

  std::printf("real-scale build: %.1f ms | cells=%llu | K=%d | t_price=%.4f ms | budget=%.4f ms | histogram:",
              build_ms, (unsigned long long)table->leaf_count, table->k_survivors, domain.t_price_ms,
              table->budget_ms);
  for (const auto& [k, v] : hist) std::printf(" %llu:%llu", (unsigned long long)k, (unsigned long long)v);
  std::printf("\n");

  auto bench_lookup = [&](const plan::PlanTable& tbl_ref, const plan::WorkKey& key, int iters,
                          const char* label) -> double {
    plan::PickScratch scratch;
    tbl_ref.init_scratch(scratch);
    // Warmup
    const auto warm = plan::pick_offload_plan(tbl_ref, key, scratch);
    check(warm.plan != nullptr, "warm lookup succeeds");
    // Assert STRICTLY ZERO heap allocations on warmed steady-state picks!
    g_allocs = 0;
    for (int i = 0; i < 100; ++i) {
      const auto p = plan::pick_offload_plan(tbl_ref, key, scratch);
      check(p.plan != nullptr, "zero-alloc steady pick succeeds");
    }
    const long steady_allocs = g_allocs;
    check(steady_allocs == 0, std::string("real-scale ") + label + " lookup allocates strictly ZERO bytes");

    std::vector<double> ns;
    ns.reserve(size_t(iters));
    for (int i = 0; i < iters; ++i) {
      const auto a = std::chrono::steady_clock::now();
      const auto picked = plan::pick_offload_plan(tbl_ref, key, scratch);
      const auto z = std::chrono::steady_clock::now();
      check(picked.plan != nullptr, "bench lookup succeeds");
      ns.push_back(double(std::chrono::duration_cast<std::chrono::nanoseconds>(z - a).count()));
    }
    std::sort(ns.begin(), ns.end());
    const double p50 = ns[ns.size() / 2];
    const double p99 = ns[size_t(0.99 * double(ns.size() - 1))];
    std::printf("  lookup (%s): p50=%.1f ns, p99=%.1f ns (%d steps, allocs=%ld)\n", label, p50, p99,
                scratch.steps_taken, steady_allocs);
    return p99 / 1e6;
  };
  if (has_single_cell) {
    (void)bench_lookup(*table, key_single_example, 10000, "1-survivor");
  }
  if (has_multi_cell) {
    const double multi_p99_ms = bench_lookup(*table, key_multi_example, 1000, "multi-survivor");
    check(multi_p99_ms <= table->budget_ms,
          "real-scale multi-survivor lookup p99 stays within 1% budget_ms");
  }
  // Also build a K=1 table on the same fixture to benchmark the 1-survivor leaf path directly.
  if (!has_single_cell) {
    plan::PlanDomain dom_k1 = domain;
    dom_k1.t_price_ms = 100.0;
    auto tbl_k1 = plan::PlanTable::build(dom_k1, cands, pricer, moves, plan::choose, nullptr, "real-scale-k1");
    check(tbl_k1.has_value() && tbl_k1->valid, "real-scale K=1 table builds");
    if (tbl_k1) {
      bool found_1s = false;
      for (const auto& n : tbl_k1->nodes) {
        if (n.leaf && !n.cell.unreachable && n.cell.survivors.size() == 1 &&
            int64_t(n.cell.rows_lo) + n.cell.ctx_lo <= 1024) {
          found_1s = true;
          (void)bench_lookup(*tbl_k1, plan::make_single_key(n.cell.rows_lo, int(n.cell.ctx_lo)), 5000, "1-survivor");
          break;
        }
      }
      check(found_1s, "real-scale K=1 table produces 1-survivor leaves");
    }
  }
}

void start_and_end_residency_inputs() {
  Fixture f;
  f.baked.cached_graph_plans = {plan(8, 1), plan(8, 8), plan(4, 8), plan(0, 8)};
  f.baked.move_bytes.push_back(plan::MoveByteQuote{4, 0, 8 << 20, 0, false});
  f.baked.move_bytes.push_back(plan::MoveByteQuote{0, 4, 0, 8 << 20, false});
  f.baked.move_bytes.push_back(plan::MoveByteQuote{4, 8, 0, 8 << 20, false});
  f.baked.move_bytes.push_back(plan::MoveByteQuote{8, 4, 8 << 20, 0, false});
  const plan::LayerResidency start_r4{true, 4, 0};
  const plan::LayerResidency end_r8{true, 8, 0};
  const plan::LayerResidency start_r8{true, 8, 0};
  const plan::LayerResidency end_r4{true, 4, 0};
  // Default both -> R0 (8->8): stay pays 0 moves.
  auto t_default = plan::PlanTable::build(plan::PlanDomain{plan::BatchKind::single, 16, 16}, {plan(8, 8)},
                                          f.pricer, f.moves);
  // Start at 4, return to 8 with plan(8, 8): outward 4->8 costs 100 ms grow, return 8->8 costs 0 ms!
  auto t_start4_end8 =
      plan::PlanTable::build(plan::PlanDomain{plan::BatchKind::single, 16, 16}, {plan(8, 8)}, f.pricer, f.moves,
                             plan::choose, nullptr, "start4-end8", nullptr, {&start_r4, 1}, {&end_r8, 1});
  // Start at 8, end at 4 with plan(8, 8): outward 8->8 costs 0, return 8->4 costs 100 ms shrink!
  auto t_start8_end4 =
      plan::PlanTable::build(plan::PlanDomain{plan::BatchKind::single, 16, 16}, {plan(8, 8)}, f.pricer, f.moves,
                             plan::choose, nullptr, "start8-end4", nullptr, {&start_r8, 1}, {&end_r4, 1});
  check(t_default.has_value() && t_start4_end8.has_value() && t_start8_end4.has_value(),
        "start/end residency tables build");
  if (!t_default || !t_start4_end8 || !t_start8_end4) return;
  plan::PickScratch sd, s48, s84;
  plan::pick_offload_plan(*t_default, plan::make_single_key(8, 0), sd);
  plan::pick_offload_plan(*t_start4_end8, plan::make_single_key(8, 0), s48);
  plan::pick_offload_plan(*t_start8_end4, plan::make_single_key(8, 0), s84);
  check(near(sd.picked_move_out_ms, 0.0) && near(sd.picked_move_back_ms, 0.0), "default R0->P->R0 has 0 moves");
  check(near(s48.picked_move_out_ms, 100.0) && near(s48.picked_move_back_ms, 0.0),
        "distinct start_residency drives move_out_ms");
  check(near(s84.picked_move_out_ms, 0.0) && near(s84.picked_move_back_ms, 100.0),
        "distinct end_residency drives move_back_ms");
}

void non_monotone_context_series_splits_cell() {
  // Non-monotone context series counterexample: constant kernel scopes + healthy row
  // series at every context c in {0, 1, 2}:
  //   c=0: A = 1 ms,   B = 2 ms
  //   c=1: A = 100 ms, B = 2 ms   (non-monotone spike at c=1, drops back at c=2!)
  //   c=2: A = 1 ms,   B = 2 ms
  // TimeSource MUST break its monotone context interval at the non-monotone
  // drop (1 -> 2), so PlanTable NEVER eliminates B across [0..2] and returns:
  //   c=0 -> A, c=1 -> B, c=2 -> A!
  plan::SpeedTable s;
  s.version = 1;
  std::string diag;
  const double a_at_ctx[3] = {1.0, 100.0, 1.0};
  for (int ctx = 0; ctx <= 2; ++ctx) {
    plan::MeasurementSeries sa;
    sa.varies = plan::MeasurementSeries::Varies::rows;
    sa.precision = FLYX_DT_BF16;
    sa.device = interfaces::WorkStage::Device::gpu;
    sa.kernel = "kA";
    sa.dims = dims();
    sa.cpu_threads = 1;
    sa.fixed_context_pos = ctx;
    for (int r : {1, 2}) {
      sa.points.push_back(
          plan::MeasurementSeries::Point{r, ctx, ctx, double(r) * 10.0, a_at_ctx[ctx] * r, a_at_ctx[ctx] * r, 4, 0});
    }
    check(plan::insert_measurement_series(s, sa, &diag), "non-mono kA series inserts");

    plan::MeasurementSeries sb;
    sb.varies = plan::MeasurementSeries::Varies::rows;
    sb.precision = FLYX_DT_BF16;
    sb.device = interfaces::WorkStage::Device::gpu;
    sb.kernel = "kB";
    sb.dims = dims();
    sb.cpu_threads = 1;
    sb.fixed_context_pos = ctx;
    for (int r : {1, 2}) {
      sb.points.push_back(
          plan::MeasurementSeries::Point{r, ctx, ctx, double(r) * 10.0, 2.0 * r, 2.0 * r, 4, 0});
    }
    check(plan::insert_measurement_series(s, sb, &diag), "non-mono kB series inserts");
  }
  s.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "graph_capture", false};

  plan::BakedState b;
  b.residency = {plan::LayerResidency{true, 0, 0}};
  b.layer_static = {plan::LayerStatic{0, 0, 0.0}};
  b.cpu_threads = 1;
  plan::OffloadPlan pA = plan(0, 2);
  pA.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  plan::OffloadPlan pB = plan(0, 2);
  pB.cold_path = interfaces::ColdExpertPath::cpu;
  b.cached_graph_plans = {pA, pB};

  auto layer_fn = [](int, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork w;
    w.rows = in.shape.rows;
    w.context_pos = in.shape.context_pos;
    interfaces::WorkStage g;
    g.stage_id = "g";
    g.device = interfaces::WorkStage::Device::gpu;
    g.precision = FLYX_DT_BF16;
    g.kernel = (in.placement.cold_path == interfaces::ColdExpertPath::gpu_reads_ram) ? "kA" : "kB";
    g.flops = double(in.shape.rows) * 10.0;
    g.dims = dims();
    w.stages.push_back(g);
    return w;
  };
  plan::TimeSource ts(s, plan::BatchKind::single);
  const plan::KernelScope ksA{"kA", dims(), interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, 1};
  check(!ts.has_continuous_stage_coverage(ksA, 0, 2, 1, 2),
        "TimeSource refuses continuous monotone coverage across non-monotone context series [0..2]");
  check(ts.has_continuous_stage_coverage(ksA, 0, 1, 1, 2),
        "TimeSource still proves monotone sub-interval [0..1]");

  plan::PassPricer pricer(b, s, plan::BatchKind::single, layer_fn, 1);
  plan::MoveCost moves(ts);
  plan::PlanDomain dom;
  dom.kind = plan::BatchKind::single;
  dom.rows_max = 2;
  dom.ctx_max = 3;  // covers c in {0, 1, 2} at r = 1 and c in {0, 1} at r = 2
  std::string err;
  auto tbl = plan::PlanTable::build(dom, {pA, pB}, pricer, moves, plan::choose, &err, "non-mono-ctx");
  check(tbl.has_value() && tbl->valid, "non-monotone context counterexample table builds (" + err + ")");
  if (!tbl) return;
  plan::PickScratch sc;
  tbl->init_scratch(sc);
  const auto pick0 = plan::pick_offload_plan(*tbl, plan::make_single_key(1, 0), sc);
  const auto pick1 = plan::pick_offload_plan(*tbl, plan::make_single_key(1, 1), sc);
  const auto pick2 = plan::pick_offload_plan(*tbl, plan::make_single_key(1, 2), sc);
  check(pick0.plan && *pick0.plan == pA, "non-monotone counterexample picks A at c=0 (1 ms vs 2 ms)");
  check(pick1.plan && *pick1.plan == pB,
        "non-monotone counterexample picks B at c=1 (2 ms vs 100 ms; B never eliminated across [0..2])");
  check(pick2.plan && *pick2.plan == pA, "non-monotone counterexample picks A at c=2 (1 ms vs 2 ms)");

  // Jump discontinuity probe (rule-b discard at w=1+):
  //   c=0: (work=1, ms=1), (work=3, ms=10) -> at r=2 (work=1.5), c=0 jumps to 10 ms!
  //   c=1: (work=1, ms=4), (work=3, ms=10) -> at r=2 (work=1.5), c=1 prices at 6 ms!
  //   Competitor B: 8 ms everywhere.
  // Because series_dominates catches the right-limit jump at w=1+ (4 < 10),
  // PlanTable breaks [0, 1] and NEVER eliminates B: picks B at (r=2, c=0) and A at (r=2, c=1)!
  {
    plan::SpeedTable sj;
    sj.version = 1;
    std::string jdiag;
    plan::MeasurementSeries ja0;
    ja0.varies = plan::MeasurementSeries::Varies::rows;
    ja0.precision = FLYX_DT_BF16;
    ja0.device = interfaces::WorkStage::Device::gpu;
    ja0.kernel = "kJumpA";
    ja0.dims = dims();
    ja0.cpu_threads = 1;
    ja0.fixed_context_pos = 0;
    ja0.points.push_back(plan::MeasurementSeries::Point{1, 0, 0, 1.0, 1.0, 1.0, 4, 0});
    ja0.points.push_back(plan::MeasurementSeries::Point{3, 0, 0, 3.0, 10.0, 10.0, 4, 0});
    check(plan::insert_measurement_series(sj, ja0, &jdiag), "jump A c=0 inserts");

    for (int ctx : {1, 2, 3}) {
      plan::MeasurementSeries ja1 = ja0;
      ja1.fixed_context_pos = ctx;
      ja1.points.clear();
      ja1.points.push_back(plan::MeasurementSeries::Point{1, ctx, ctx, 1.0, 4.0, 4.0, 4, 0});
      ja1.points.push_back(plan::MeasurementSeries::Point{3, ctx, ctx, 3.0, 10.0, 10.0, 4, 0});
      check(plan::insert_measurement_series(sj, ja1, &jdiag), "jump A c>=1 inserts");
    }

    for (int ctx : {0, 1, 2, 3}) {
      plan::MeasurementSeries jb;
      jb.varies = plan::MeasurementSeries::Varies::rows;
      jb.precision = FLYX_DT_BF16;
      jb.device = interfaces::WorkStage::Device::gpu;
      jb.kernel = "kJumpB";
      jb.dims = dims();
      jb.cpu_threads = 1;
      jb.fixed_context_pos = ctx;
      jb.points.push_back(plan::MeasurementSeries::Point{1, ctx, ctx, 1.0, 8.0, 8.0, 4, 0});
      jb.points.push_back(plan::MeasurementSeries::Point{3, ctx, ctx, 3.0, 8.0, 8.0, 4, 0});
      check(plan::insert_measurement_series(sj, jb, &jdiag), "jump B series inserts");
    }
    sj.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "gc", false};

    plan::BakedState bj;
    bj.residency = {plan::LayerResidency{true, 0, 0}};
    bj.layer_static = {plan::LayerStatic{0, 0, 0.0}};
    bj.cpu_threads = 1;
    plan::OffloadPlan jpA = plan(0, 3);
    jpA.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    plan::OffloadPlan jpB = plan(0, 3);
    jpB.cold_path = interfaces::ColdExpertPath::cpu;
    bj.cached_graph_plans = {jpA, jpB};

    auto jump_layer_fn = [](int, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork w;
      w.rows = in.shape.rows;
      w.context_pos = in.shape.context_pos;
      interfaces::WorkStage g;
      g.stage_id = "g";
      g.device = interfaces::WorkStage::Device::gpu;
      g.precision = FLYX_DT_BF16;
      g.kernel = (in.placement.cold_path == interfaces::ColdExpertPath::gpu_reads_ram) ? "kJumpA" : "kJumpB";
      // Map rows 1 -> 1.0, 2 -> 1.5 (inside the jump!), 3 -> 3.0.
      g.flops = (in.shape.rows == 1) ? 1.0 : (in.shape.rows == 2 ? 1.5 : 3.0);
      g.dims = dims();
      w.stages.push_back(g);
      return w;
    };
    plan::TimeSource jts(sj, plan::BatchKind::single);
    plan::PassPricer jpricer(bj, sj, plan::BatchKind::single, jump_layer_fn, 1);
    plan::MoveCost jmoves(jts);
    plan::PlanDomain jdom;
    jdom.kind = plan::BatchKind::single;
    jdom.rows_max = 3;
    jdom.ctx_max = 4;  // covers c in {0, 1} for rows 1..3 (r+c <= 4)
    std::string jerr;
    auto jtbl = plan::PlanTable::build(jdom, {jpA, jpB}, jpricer, jmoves, plan::choose, &jerr, "jump-probe");
    check(jtbl.has_value() && jtbl->valid, "jump-discontinuity counterexample table builds (" + jerr + ")");
    if (jtbl) {
      plan::PickScratch jsc;
      jtbl->init_scratch(jsc);
      const auto p20 = plan::pick_offload_plan(*jtbl, plan::make_single_key(2, 0), jsc);
      const auto p21 = plan::pick_offload_plan(*jtbl, plan::make_single_key(2, 1), jsc);
      check(p20.plan && *p20.plan == jpB,
            "jump discontinuity at c=0, w=1.5 (A=10 ms vs B=8 ms): competitor B is NOT eliminated");
      check(p21.plan && *p21.plan == jpA,
            "smooth c=1, w=1.5 (A=6 ms vs B=8 ms): picks A");
    }
  }
}

void large_32k_40layer_256expert_bounded_scratch() {
  // Large-scale bounded scratch test: 32K rows (rows_max=32768), 40 layers, 256 experts (top_k=8),
  // including a width=1 candidate alongside wide candidates (w=512, w=2048).
  // Previously PassPricerScratch::reserve requested ~127 GiB upfront before pricing
  // could even refuse missing evidence!
  constexpr int kLayers = 40;
  constexpr int kExperts = 256;
  constexpr int kTopK = 8;
  constexpr int kMaxRows = 32768;
  constexpr size_t kScratchBudgetBytes = 64ull << 20;  // 64 MiB hard ceiling

  interfaces::LayerDims ld = dims();
  ld.n_experts = kExperts;
  ld.top_k = kTopK;

  plan::BakedState b;
  b.residency.assign(size_t(kLayers), plan::LayerResidency{true, 64, 0});
  b.layer_static.assign(size_t(kLayers), plan::LayerStatic{kExperts, kTopK, 0.0});
  b.session_kv_layouts = {std::vector<int>(size_t(kLayers), 32768)};
  b.cpu_threads = 4;
  b.shared_row_buffers = 512;
  b.move_bytes = {plan::MoveByteQuote{64, 0, 16 << 20, 0, false}, plan::MoveByteQuote{0, 64, 0, 16 << 20, false}};

  plan::OffloadPlan p_w1 = plan(64, 1);
  plan::OffloadPlan p_w512 = plan(64, 512);
  plan::OffloadPlan p_w2048 = plan(0, 2048);
  plan::OffloadPlan p_w2048_cpu = plan(0, 2048);
  p_w2048_cpu.cold_path = interfaces::ColdExpertPath::cpu;
  b.cached_graph_plans = {p_w1, p_w512, p_w2048, p_w2048_cpu, plan(64, 4), plan(0, 4)};
  b.return_graph_plan = p_w1;

  auto large_layer_into = [ld](int layer, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                               std::vector<interfaces::WorkStage>* stage_pool) -> bool {
    if (stage_pool) {
      for (auto& st : out.stages) stage_pool->push_back(std::move(st));
    }
    out.stages.clear();
    out.rows_per_expert.clear();
    out.valid = true;
    out.error.clear();
    out.layer_index = layer;
    out.rows = in.shape.rows;
    out.context_pos = in.shape.context_pos;

    auto push_stage = [&](const char* id, const char* kern, interfaces::WorkStage::Device dev, double bytes,
                          double flops) {
      if (stage_pool && !stage_pool->empty()) {
        size_t pick = stage_pool->size() - 1;
        const bool want_cpu = (dev == interfaces::WorkStage::Device::cpu);
        if (((*stage_pool)[pick].cpu_items.capacity() > 0) != want_cpu) {
          for (size_t i = stage_pool->size(); i-- > 0;) {
            if (((*stage_pool)[i].cpu_items.capacity() > 0) == want_cpu) {
              pick = i;
              break;
            }
          }
          if (pick != stage_pool->size() - 1) std::swap((*stage_pool)[pick], stage_pool->back());
        }
        out.stages.push_back(std::move(stage_pool->back()));
        stage_pool->pop_back();
      } else {
        out.stages.emplace_back();
      }
      auto& s = out.stages.back();
      s.stage_id.assign(id);
      s.kernel.assign(kern);
      s.device = dev;
      s.precision = FLYX_DT_BF16;
      s.bytes = bytes;
      s.flops = flops;
      s.pinned_host = true;
      s.needs_copy_start = false;
      s.needs_sync = false;
      s.waits_for_weight_buffer = false;
      s.releases_weight_buffer = false;
      s.waits_for_prev_layer_gpu = false;
      s.is_weight_upload_group = false;
      s.reads_prior_pass_kv = false;
      s.writes_kv_for_next_pass = false;
      s.depends_on.clear();
      s.cpu_items.clear();
      s.dims = ld;
      return int(out.stages.size()) - 1;
    };

    const int g = push_stage("g", "k_large_gpu", interfaces::WorkStage::Device::gpu, 0.0,
                             double(in.shape.context_pos) + 1.0);
    const int n_cold = in.scalar_experts ? std::max(0, 256 - in.scalar_experts->resident_count)
                                         : int(in.placement.cold_expert_indices.size());
    if (n_cold > 0) {
      if (in.placement.cold_path == interfaces::ColdExpertPath::cpu) {
        const int c = push_stage("c", "k_large_cpu", interfaces::WorkStage::Device::cpu, 0.0,
                                 double(in.shape.context_pos) + 1.0);
        auto& cs = out.stages[size_t(c)];
        cs.depends_on.push_back(g);
        if (!in.scalar_experts) {
          for (int ei = 0; ei < n_cold; ++ei) {
            cs.cpu_items.push_back(interfaces::WorkStage::CpuWorkItem{0.0, double(in.shape.rows), FLYX_DT_BF16});
          }
        }
      } else {
        const int h = push_stage("h", "", interfaces::WorkStage::Device::pcie_h2d, double(n_cold) * 1024.0, 0.0);
        out.stages[size_t(h)].depends_on.push_back(g);
      }
    }
    return true;
  };

  // Part 1: Missing evidence on 32K/40L/256E with width=1 MUST refuse cleanly without OOM!
  {
    plan::SpeedTable empty_speed;
    empty_speed.version = 1;
    plan::TimeSource ts_empty(empty_speed, plan::BatchKind::single);
    plan::PassPricer pricer_empty(b, empty_speed, plan::BatchKind::single, plan::LayerWorkIntoFn(large_layer_into), 1);
    plan::MoveCost moves_empty(ts_empty);
    plan::PlanDomain dom;
    dom.kind = plan::BatchKind::single;
    dom.rows_max = kMaxRows;
    dom.ctx_max = kMaxRows;
    std::string err;
    auto refused = plan::PlanTable::build(dom, {p_w1, p_w512, p_w2048}, pricer_empty, moves_empty, plan::choose, &err,
                                          "32k-missing");
    check(!refused.has_value() && err.find("unmeasured") != std::string::npos,
          "32K/40L/256E with width=1 refuses missing evidence cleanly without OOM");
  }

  // Part 2: Valid 32K/40L/256E build with width=1, w=512, w=2048 (+ cpu cold path):
  // bounded scratch <= 64 MiB and STRICTLY 0 allocs across alternating 1-survivor,
  // multi-survivor, and fused lookups!
  plan::SpeedTable sp;
  sp.version = 1;
  std::string diag;
  auto add_large_series = [&](plan::BatchKind kind) {
    const int max_r = (kind == plan::BatchKind::fused_decode) ? 4 : 2048;
    for (int r = 1; r <= max_r; ++r) {
      const double g_base = 2.0 + 0.005 * r;
      const double c_base = 0.1 + 0.001 * r;
      plan::MeasurementSeries sg;
      sg.batch = kind;
      sg.varies = plan::MeasurementSeries::Varies::context_length;
      sg.precision = FLYX_DT_BF16;
      sg.device = interfaces::WorkStage::Device::gpu;
      sg.kernel = "k_large_gpu";
      sg.dims = ld;
      sg.cpu_threads = 4;
      sg.fixed_rows = r;
      sg.points.push_back(plan::MeasurementSeries::Point{r, 0, 0, 1.0, g_base, g_base, 4, 0});
      sg.points.push_back(plan::MeasurementSeries::Point{
          r, kMaxRows, kMaxRows, double(kMaxRows) + 1.0, g_base * 2.0, g_base * 2.0, 4, 0});
      check(plan::insert_measurement_series(sp, sg, &diag), "32k gpu ctx series inserts");

      plan::MeasurementSeries sc;
      sc.batch = kind;
      sc.varies = plan::MeasurementSeries::Varies::context_length;
      sc.precision = FLYX_DT_BF16;
      sc.device = interfaces::WorkStage::Device::cpu;
      sc.kernel = "k_large_cpu";
      sc.dims = ld;
      sc.cpu_threads = 4;
      sc.fixed_rows = r;
      sc.points.push_back(plan::MeasurementSeries::Point{r, 0, 0, 1.0, c_base, c_base, 4, 0});
      sc.points.push_back(plan::MeasurementSeries::Point{
          r, kMaxRows, kMaxRows, double(kMaxRows) + 1.0, c_base * 2.0, c_base * 2.0, 4, 0});
      check(plan::insert_measurement_series(sp, sc, &diag), "32k cpu ctx series inserts");
    }
  };
  add_large_series(plan::BatchKind::single);
  add_large_series(plan::BatchKind::fused_decode);
  for (auto kind : {plan::BatchKind::single, plan::BatchKind::fused_decode}) {
    plan::MeasurementSeries h2d;
    h2d.batch = kind;
    h2d.varies = plan::MeasurementSeries::Varies::bytes;
    h2d.device = interfaces::WorkStage::Device::pcie_h2d;
    h2d.host_memory_class = plan::HostMemoryClass::pinned;
    h2d.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, double(1 << 20), 0.1, 0.1, 4, 1 << 20});
    check(plan::insert_measurement_series(sp, h2d, &diag), "32k h2d bytes series inserts");
  }
  sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
  sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};
  sp.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "gc", false};
  check(plan::record_residency_point(sp, plan::ResidencySeries::Direction::shrink, 16 << 20, 5.0, 5.0, 4, &diag),
        "32k shrink 1 inserts");
  check(plan::record_residency_point(sp, plan::ResidencySeries::Direction::shrink, 64 << 20, 20.0, 20.0, 4, &diag),
        "32k shrink 2 inserts");
  check(plan::record_residency_point(sp, plan::ResidencySeries::Direction::grow, 16 << 20, 5.0, 5.0, 4, &diag),
        "32k grow 1 inserts");
  check(plan::record_residency_point(sp, plan::ResidencySeries::Direction::grow, 64 << 20, 20.0, 20.0, 4, &diag),
        "32k grow 2 inserts");

  plan::TimeSource ts_single(sp, plan::BatchKind::single);
  plan::PassPricer pricer_single(b, sp, plan::BatchKind::single, plan::LayerWorkIntoFn(large_layer_into), 1);
  plan::MoveCost moves_single(ts_single);
  plan::PlanDomain dom_single;
  dom_single.kind = plan::BatchKind::single;
  dom_single.rows_max = kMaxRows;
  dom_single.ctx_max = kMaxRows;
  dom_single.t_price_ms = 0.2;  // allows K >= 2 so multi-survivor cells exist alongside 1-survivor cells
  std::string err;
  auto tbl_single = plan::PlanTable::build(dom_single, {p_w1, p_w512, p_w2048, p_w2048_cpu}, pricer_single,
                                           moves_single, plan::choose, &err, "32k-single");
  check(tbl_single.has_value() && tbl_single->valid, "32K/40L/256E single table builds (" + err + ")");
  if (!tbl_single) return;

  plan::TimeSource ts_fused(sp, plan::BatchKind::fused_decode);
  plan::PassPricer pricer_fused(b, sp, plan::BatchKind::fused_decode, plan::LayerWorkIntoFn(large_layer_into), 1);
  plan::MoveCost moves_fused(ts_fused);
  plan::PlanDomain dom_fused;
  dom_fused.kind = plan::BatchKind::fused_decode;
  dom_fused.rows_max = 4;
  dom_fused.ctx_max = kMaxRows;
  plan::OffloadPlan f_stay = plan(64, 4);
  plan::OffloadPlan f_move = plan(0, 4);
  auto tbl_fused = plan::PlanTable::build(dom_fused, {f_stay, f_move}, pricer_fused, moves_fused, plan::choose, &err,
                                          "32k-fused");
  check(tbl_fused.has_value() && tbl_fused->valid, "32K/40L/256E fused handle builds (" + err + ")");
  if (!tbl_fused) return;

  plan::PickScratch scratch;
  tbl_single->init_scratch(scratch);
  tbl_fused->init_scratch(scratch);
  const size_t scratch_bytes = scratch.allocated_bytes();
  std::printf("32K/40L/256E scratch_bytes=%llu (%.2f MiB) | cells=%llu | K=%d | work_passes=%llu\n",
              (unsigned long long)scratch_bytes, double(scratch_bytes) / double(1ull << 20),
              (unsigned long long)tbl_single->leaf_count, tbl_single->k_survivors,
              (unsigned long long)tbl_single->scratch_max_work_passes);
  check(scratch_bytes <= kScratchBudgetBytes, "32K/40L/256E PickScratch stays <= 64 MiB ceiling");

  // Locate a 1-survivor key and a multi-survivor key (if any exist) and alternate
  // with fused_decode lookups under strictly 0 heap allocations!
  plan::WorkKey k_one = plan::make_single_key(kMaxRows, 0);
  plan::WorkKey k_multi = plan::make_single_key(1, 0);
  for (const auto& n : tbl_single->nodes) {
    if (!n.leaf || n.cell.unreachable) continue;
    if (n.cell.survivors.size() == 1 && int64_t(n.cell.rows_lo) + n.cell.ctx_lo <= kMaxRows) {
      k_one = plan::make_single_key(n.cell.rows_lo, int(n.cell.ctx_lo));
    } else if (n.cell.survivors.size() > 1 && int64_t(n.cell.rows_lo) + n.cell.ctx_lo <= kMaxRows) {
      k_multi = plan::make_single_key(n.cell.rows_lo, int(n.cell.ctx_lo));
    }
  }
  const std::array<plan::RequestShape, 2> fused_reqs = {plan::RequestShape{100, 2, 0}, plan::RequestShape{500, 2, 0}};
  const plan::WorkKey k_fused = plan::make_work_key(fused_reqs);
  // Warmup
  check(plan::pick_offload_plan(*tbl_single, k_one, scratch).plan != nullptr, "32k warm 1-survivor succeeds");
  check(plan::pick_offload_plan(*tbl_single, k_multi, scratch).plan != nullptr, "32k warm multi-survivor succeeds");
  check(plan::pick_offload_plan(*tbl_fused, k_fused, scratch).plan != nullptr, "32k warm fused succeeds");

  g_allocs = 0;
  for (int i = 0; i < 20; ++i) {
    check(plan::pick_offload_plan(*tbl_single, k_one, scratch).plan != nullptr, "32k steady 1-survivor succeeds");
    check(plan::pick_offload_plan(*tbl_single, k_multi, scratch).plan != nullptr, "32k steady multi-survivor succeeds");
    check(plan::pick_offload_plan(*tbl_fused, k_fused, scratch).plan != nullptr, "32k steady fused succeeds");
  }
  check(g_allocs == 0, "32K/40L/256E alternating 1-survivor / multi-survivor / fused lookups allocate strictly ZERO bytes");
  check(scratch.allocated_bytes() <= kScratchBudgetBytes,
        "32K/40L/256E PickScratch stays <= 64 MiB after steady-state lookups");
}

void shared_ram_long_prompt_zero_alloc_and_bounded_scratch() {
  // Multi-survivor layer_by_layer long-prompt table (600 passes on width=1 vs
  // 300 passes on width=2) with shared_ram_bytes_per_ms contention:
  // 1. Cold-start PickScratch stays strictly bounded (< 1 MiB);
  // 2. Retained ram_used intervals stay strictly bounded (<= 8, NOT 1201);
  // 3. Warmed multi-survivor lookups allocate strictly ZERO bytes!
  interfaces::LayerDims ld = dims();
  plan::BakedState b;
  b.residency = {plan::LayerResidency{false, 0, 0}, plan::LayerResidency{false, 0, 0}};
  b.layer_static = {plan::LayerStatic{0, 0, 1024.0, 0, true, false, false, 4e6},
                    plan::LayerStatic{0, 0, 1024.0, 0, true, false, false, 4e6}};
  b.cpu_threads = 1;

  plan::OffloadPlan p1 = plan(0, 1);
  p1.order = interfaces::PrefillOrder::layer_by_layer;
  p1.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  plan::OffloadPlan p2 = plan(0, 2);
  p2.order = interfaces::PrefillOrder::layer_by_layer;
  p2.cold_path = interfaces::ColdExpertPath::cpu;
  b.cached_graph_plans = {p1, p2};

  plan::SpeedTable sp;
  sp.version = 1;
  std::string diag;
  for (int ctx = 0; ctx <= 604; ++ctx) {
    for (const char* kn : {"k_lbl_sram_a", "k_lbl_sram_b"}) {
      plan::MeasurementSeries s;
      s.varies = plan::MeasurementSeries::Varies::rows;
      s.precision = FLYX_DT_BF16;
      s.device = interfaces::WorkStage::Device::gpu;
      s.kernel = kn;
      s.dims = ld;
      s.cpu_threads = 1;
      s.fixed_context_pos = ctx;
      // Tie costs so both candidates survive in the same multi-survivor cell!
      s.points.push_back(plan::MeasurementSeries::Point{1, ctx, ctx, 100.0, 1.0, 1.0, 4, 0});
      s.points.push_back(plan::MeasurementSeries::Point{2, ctx, ctx, 200.0, 2.0, 2.0, 4, 0});
      check(plan::insert_measurement_series(sp, s, &diag), "sram long-prompt gpu series inserts");
    }
  }
  {
    plan::MeasurementSeries h2d;
    h2d.varies = plan::MeasurementSeries::Varies::bytes;
    h2d.device = interfaces::WorkStage::Device::pcie_h2d;
    h2d.host_memory_class = plan::HostMemoryClass::pinned;
    h2d.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 4e6, 1.0, 1.0, 4, 4e6});
    check(plan::insert_measurement_series(sp, h2d, &diag), "sram long-prompt h2d inserts");
  }
  {
    plan::MeasurementSeries d2h;
    d2h.varies = plan::MeasurementSeries::Varies::bytes;
    d2h.device = interfaces::WorkStage::Device::pcie_d2h;
    d2h.host_memory_class = plan::HostMemoryClass::pinned;
    d2h.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 1024.0, 1.0, 1.0, 4, 1024.0});
    d2h.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 2048.0, 2.0, 2.0, 4, 2048.0});
    check(plan::insert_measurement_series(sp, d2h, &diag), "sram long-prompt d2h inserts");
  }
  sp.shared_ram_bytes_per_ms = {1e9, plan::TimeCountedBy::measurement, 4, "ram", false};
  sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
  sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};
  sp.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "gc", false};
  // Include BOTH a wrong-stages AND a repeated-single-valid-GPU-stage whole-pass
  // measured_block_ms entry (matching exact total item count) to prove zero scratch
  // growth and strictly zero lookup allocations when rejected by the 1-to-1 matcher!
  {
    plan::MeasuredStageSample wrong_pass;
    wrong_pass.batch = plan::BatchKind::single;
    wrong_pass.phase = plan::WorkPhase::prefill;
    wrong_pass.placement_id = plan::make_placement_id(p1);
    wrong_pass.timing_boundary = "pass";
    wrong_pass.kernel = "k_lbl_sram_a";
    wrong_pass.layer_index = -1;
    wrong_pass.cpu_threads = 1;
    wrong_pass.min_rows = 1;
    wrong_pass.max_rows = 600;
    wrong_pass.min_context_pos = 0;
    wrong_pass.max_context_pos = 604;
    wrong_pass.covered_stages = {"wrong_a", "wrong_b"};
    wrong_pass.covered_devices = {interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::pcie_d2h};
    wrong_pass.covered_kernels = {"k_lbl_sram_a", "k_wrong"};
    wrong_pass.min_ms = 999.0;
    wrong_pass.max_ms = 999.0;
    wrong_pass.sample_count = 4;
    sp.measured_block_ms.push_back(wrong_pass);

    plan::MeasuredStageSample rep_pass;
    rep_pass.batch = plan::BatchKind::single;
    rep_pass.phase = plan::WorkPhase::prefill;
    rep_pass.placement_id = plan::make_placement_id(p1);
    rep_pass.timing_boundary = "pass";
    rep_pass.kernel = "k_lbl_sram_a";
    rep_pass.layer_index = -1;
    rep_pass.cpu_threads = 1;
    rep_pass.min_rows = 600;
    rep_pass.max_rows = 600;
    rep_pass.min_context_pos = 0;
    rep_pass.max_context_pos = 600;
    const size_t total_items = 2u + 600u * 2u * 2u;  // 2402 items across 600 passes
    rep_pass.covered_stages.assign(total_items, "gpu");
    rep_pass.covered_devices.assign(total_items, interfaces::WorkStage::Device::gpu);
    rep_pass.covered_kernels.assign(total_items, "k_lbl_sram_a");
    rep_pass.min_ms = 999.0;
    rep_pass.max_ms = 999.0;
    rep_pass.sample_count = 4;
    sp.measured_block_ms.push_back(rep_pass);

    // Scope-matching, wrong-stage-coverage LAYER measured_block_ms entry:
    // coarse check matches scope, exact coverage check discards it — MUST NOT
    // allocate any string (0 allocs across 10 consecutive warmed lookups!).
    plan::MeasuredStageSample wrong_layer;
    wrong_layer.batch = plan::BatchKind::single;
    wrong_layer.phase = plan::WorkPhase::prefill;
    wrong_layer.placement_id = plan::make_placement_id(p1);
    wrong_layer.timing_boundary = "layer0_scope_match_wrong_stage";
    wrong_layer.kernel = "k_lbl_sram_a";
    wrong_layer.device = interfaces::WorkStage::Device::gpu;
    wrong_layer.layer_index = 0;
    wrong_layer.cpu_threads = 1;
    wrong_layer.min_rows = 1;
    wrong_layer.max_rows = 1;
    wrong_layer.min_context_pos = 0;
    wrong_layer.max_context_pos = 1;
    wrong_layer.covered_stages = {"nonexistent_x", "nonexistent_y"};
    wrong_layer.covered_devices = {interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::pcie_d2h};
    wrong_layer.covered_kernels = {"k_lbl_sram_a", "k_lbl_sram_wb"};
    wrong_layer.min_ms = 5.0;
    wrong_layer.max_ms = 5.0;
    wrong_layer.sample_count = 4;
    sp.measured_block_ms.push_back(wrong_layer);
  }

  auto lbl_into = [ld](int layer, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                       std::vector<interfaces::WorkStage>* pool) -> bool {
    out.valid = true;
    out.error.clear();
    out.layer_index = layer;
    out.rows = in.shape.rows;
    out.context_pos = in.shape.context_pos;
    auto alloc_stage = [&]() -> interfaces::WorkStage& {
      if (pool && !pool->empty()) {
        out.stages.push_back(std::move(pool->back()));
        pool->pop_back();
      } else {
        out.stages.emplace_back();
      }
      auto& ws = out.stages.back();
      ws.stage_id.clear();
      ws.kernel.clear();
      ws.depends_on.clear();
      ws.cpu_items.clear();
      ws.bytes = 0;
      ws.flops = 0;
      ws.pinned_host = true;
      ws.needs_copy_start = false;
      ws.needs_sync = false;
      ws.waits_for_weight_buffer = false;
      ws.is_weight_upload_group = false;
      ws.waits_for_prev_layer_gpu = false;
      ws.reads_prior_pass_kv = false;
      ws.releases_weight_buffer = false;
      ws.writes_kv_for_next_pass = false;
      ws.dims = ld;
      return ws;
    };
    {
      auto& up = alloc_stage();
      up.stage_id.assign("upload");
      up.kernel.assign("k_lbl_sram_up");
      up.device = interfaces::WorkStage::Device::pcie_h2d;
      up.precision = FLYX_DT_BF16;
      up.bytes = in.placement.weight_upload_bytes.value_or(0.0);
      up.waits_for_weight_buffer = true;
      up.is_weight_upload_group = true;
    }
    {
      auto& g = alloc_stage();
      g.stage_id.assign("gpu");
      g.device = interfaces::WorkStage::Device::gpu;
      g.precision = FLYX_DT_BF16;
      g.kernel.assign(in.placement.cold_path == interfaces::ColdExpertPath::gpu_reads_ram ? "k_lbl_sram_a"
                                                                                          : "k_lbl_sram_b");
      g.flops = double(in.shape.rows) * 100.0;
      g.waits_for_prev_layer_gpu = true;
      g.reads_prior_pass_kv = true;
      g.releases_weight_buffer = true;
      g.depends_on.push_back(0);
    }
    {
      auto& wb = alloc_stage();
      wb.stage_id.assign("kv_wb");
      wb.kernel.assign("k_lbl_sram_wb");
      wb.device = interfaces::WorkStage::Device::pcie_d2h;
      wb.precision = FLYX_DT_BF16;
      wb.bytes = double(in.shape.rows) * 1024.0;
      wb.writes_kv_for_next_pass = true;
      wb.depends_on.push_back(1);
    }
    return true;
  };

  plan::TimeSource ts(sp, plan::BatchKind::single);
  plan::PassPricer pricer(b, sp, plan::BatchKind::single, plan::LayerWorkIntoFn(lbl_into), /*buffer_count=*/2);
  plan::MoveCost moves(ts);
  plan::PlanDomain dom;
  dom.kind = plan::BatchKind::single;
  dom.rows_max = 600;
  dom.ctx_max = 604;
  dom.t_price_ms = 0.001;  // allow K >= 2 so multi-survivor lookup prices both p1 (600 passes) & p2 (300 passes)
  std::string err;
  auto tbl = plan::PlanTable::build(dom, {p1, p2}, pricer, moves, plan::choose, &err, "sram-600p");
  check(tbl.has_value() && tbl->valid, "600-pass lbl shared-RAM table builds (" + err + ")");
  if (!tbl) return;

  plan::PickScratch sc;
  tbl->init_scratch(sc);
  const size_t cold_bytes = sc.allocated_bytes();
  check(cold_bytes < (1ull << 20), "600-pass lbl shared-RAM cold PickScratch < 1 MiB (bytes=" +
                                       std::to_string(cold_bytes) + ")");

  const plan::WorkKey k600 = plan::make_single_key(600, 0);
  const auto warm = plan::pick_offload_plan(*tbl, k600, sc);
  check(warm.plan != nullptr, "600-pass lbl shared-RAM warm lookup succeeds");
  check(sc.pricing.schedule.ram_used.size() <= 8,
        "600-pass lbl shared-RAM lookup keeps retained ram_used <= 8 (got=" +
            std::to_string(sc.pricing.schedule.ram_used.size()) + ")");

  g_allocs = 0;
  for (int i = 0; i < 10; ++i) {
    const auto r = plan::pick_offload_plan(*tbl, k600, sc);
    check(r.plan != nullptr, "600-pass lbl shared-RAM steady lookup succeeds");
  }
  const long lbl_allocs = g_allocs;
  check(lbl_allocs == 0,
        "600-pass lbl shared-RAM warmed lookup with scope-matching wrong-stage layer block allocates strictly ZERO bytes (allocs=" +
            std::to_string(lbl_allocs) + ")");
  check(sc.allocated_bytes() == cold_bytes,
        "600-pass lbl shared-RAM PickScratch capacity unchanged after 600-pass lookups");

  // Pass-600 newly debuting H2D retry under strictly ZERO heap allocations!
  // 600 gapped CPU+GPU passes + Pass 600 root H2D, priced with pre-reserved scratch:
  // bounded prefix-demand pruning keeps ram_used capacity unchanged (<= 32) and allocs == 0!
  {
    plan::BakedState bl;
    bl.residency = {plan::LayerResidency{true, 0, 0}};
    bl.layer_static = {plan::LayerStatic{0, 0, 0.0}};
    bl.cpu_threads = 1;
    plan::SpeedTable spl;
    spl.version = 1;
    std::string ldiag;
    {
      plan::MeasurementSeries cs;
      cs.varies = plan::MeasurementSeries::Varies::context_length;
      cs.precision = FLYX_DT_BF16;
      cs.device = interfaces::WorkStage::Device::cpu;
      cs.kernel = "k_zalloc_cpu";
      cs.dims = ld;
      cs.cpu_threads = 1;
      cs.fixed_rows = 1;
      cs.points.push_back(plan::MeasurementSeries::Point{1, 0, 0, 1.0, 10.0, 10.0, 4, 100.0});
      cs.points.push_back(plan::MeasurementSeries::Point{1, 601, 601, 602.0, 10.0, 10.0, 4, 100.0});
      check(plan::insert_measurement_series(spl, cs, &ldiag), "pass600-0alloc cpu inserts");

      plan::MeasurementSeries gs;
      gs.varies = plan::MeasurementSeries::Varies::context_length;
      gs.precision = FLYX_DT_BF16;
      gs.device = interfaces::WorkStage::Device::gpu;
      gs.kernel = "k_zalloc_gpu";
      gs.dims = ld;
      gs.cpu_threads = 1;
      gs.fixed_rows = 1;
      gs.points.push_back(plan::MeasurementSeries::Point{1, 0, 0, 1.0, 2.0, 2.0, 4, 0.0});
      gs.points.push_back(plan::MeasurementSeries::Point{1, 601, 601, 602.0, 2.0, 2.0, 4, 0.0});
      check(plan::insert_measurement_series(spl, gs, &ldiag), "pass600-0alloc gpu inserts");

      plan::MeasurementSeries hs;
      hs.varies = plan::MeasurementSeries::Varies::bytes;
      hs.device = interfaces::WorkStage::Device::pcie_h2d;
      hs.host_memory_class = plan::HostMemoryClass::pinned;
      hs.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 100.0, 10.0, 10.0, 4, 100.0});
      check(plan::insert_measurement_series(spl, hs, &ldiag), "pass600-0alloc h2d inserts");
    }
    spl.shared_ram_bytes_per_ms = {10.0, plan::TimeCountedBy::measurement, 4, "ram", false};
    spl.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
    spl.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};

    auto gapped_into = [ld](int layer, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                            std::vector<interfaces::WorkStage>* pool) -> bool {
      out.valid = true;
      out.error.clear();
      out.layer_index = layer;
      out.rows = in.shape.rows;
      out.context_pos = in.shape.context_pos;
      auto next_stage = [&]() -> interfaces::WorkStage& {
        if (pool && !pool->empty()) {
          out.stages.push_back(std::move(pool->back()));
          pool->pop_back();
        } else {
          out.stages.emplace_back();
        }
        auto& ws = out.stages.back();
        ws.stage_id.clear();
        ws.kernel.clear();
        ws.depends_on.clear();
        ws.cpu_items.clear();
        ws.bytes = 0;
        ws.flops = 0;
        ws.pinned_host = true;
        ws.needs_copy_start = false;
        ws.needs_sync = false;
        ws.waits_for_weight_buffer = false;
        ws.is_weight_upload_group = false;
        ws.waits_for_prev_layer_gpu = false;
        ws.reads_prior_pass_kv = false;
        ws.releases_weight_buffer = false;
        ws.writes_kv_for_next_pass = false;
        ws.dims = ld;
        return ws;
      };
      if (in.shape.context_pos < 600) {
        auto& c = next_stage();
        c.stage_id.assign("cpu_ram");
        c.device = interfaces::WorkStage::Device::cpu;
        c.precision = FLYX_DT_BF16;
        c.kernel.assign("k_zalloc_cpu");
        c.bytes = 100.0;
        c.flops = double(in.shape.context_pos) + 1.0;
        c.reads_prior_pass_kv = true;

        auto& g = next_stage();
        g.stage_id.assign("gpu_gap");
        g.device = interfaces::WorkStage::Device::gpu;
        g.precision = FLYX_DT_BF16;
        g.kernel.assign("k_zalloc_gpu");
        g.flops = double(in.shape.context_pos) + 1.0;
        g.depends_on.push_back(0);
        g.writes_kv_for_next_pass = true;
      } else {
        auto& h = next_stage();
        h.stage_id.assign("late_h2d");
        h.device = interfaces::WorkStage::Device::pcie_h2d;
        h.precision = FLYX_DT_BF16;
        h.bytes = 100.0;
        h.pinned_host = true;
      }
      return true;
    };

    plan::OffloadPlan pl = plan(0, 1);
    std::vector<plan::PassShape> passes601;
    passes601.reserve(601);
    for (int i = 0; i < 601; ++i) passes601.push_back(plan::PassShape{i, 1});
    plan::PassPricer lpricer(bl, spl, plan::BatchKind::single, plan::LayerWorkIntoFn(gapped_into), 1);
    plan::PassPricerScratch lsc;
    lsc.reserve(1, 2, 0, 8, 2);
    const std::vector<interfaces::LayerPlacementInput> pre_in = {lpricer.resolved_layer_input(pl, 0)};
    const std::string pre_pk = plan::make_placement_id(pl);
    // Warm stage pool & string buffers once, then verify cap unchanged & 0 allocs on retry!
    const plan::PricedTime w0 =
        lpricer.passes_time(pl, passes601, nullptr, nullptr, &lsc, pre_in, &pre_pk);
    const size_t cap_after_warm = lsc.schedule.ram_used.capacity();
    check(w0.ok && std::fabs(w0.ms - 7200.0) <= 1e-9 && cap_after_warm <= 32,
          "pass-600 gapped retry warm succeeds at 7200 ms with ram_used cap <= 32 (cap=" +
              std::to_string(cap_after_warm) + ")");
    g_allocs = 0;
    const plan::PricedTime r1 =
        lpricer.passes_time(pl, passes601, nullptr, nullptr, &lsc, pre_in, &pre_pk);
    const long retry_allocs = g_allocs;
    check(r1.ok && std::fabs(r1.ms - 7200.0) <= 1e-9 && retry_allocs == 0 &&
              lsc.schedule.ram_used.capacity() == cap_after_warm,
          "pass-600 gapped late-H2D retry runs with strictly ZERO heap allocations and unchanged ram_used cap");
  }
}

void shared_ram_late_h2d_provable_bound_and_overbudget_bisection() {
  // End-to-end PlanTable::build + init_scratch + pick_offload_plan verification:
  // 1. Multi-survivor 601-pass gapped late-H2D cells with 100 ms / 1,000 B AND
  //    500 ms / 5,000 B: PlanTable::build computes the provable retry cap
  //    (<= kMaxLookupRamIntervals), init_scratch reserves it upfront, and warmed
  //    multi-survivor lookups match exact full-DAG price with ram_used.capacity()
  //    UNCHANGED and strictly 0 heap allocations!
  // 2. Over-budget huge-pass (2501-pass) late-H2D cell where provable cap >
  //    kMaxLookupRamIntervals: PlanTable::build bisects/resolves it to 1-survivor
  //    leaves so lookup executes with strictly 0 allocations and bounded scratch!
  const interfaces::LayerDims ld = dims();

  struct TableProbe {
    double bytes;
    double dur_ms;
    const char* label;
  };
  for (const TableProbe tp : std::array<TableProbe, 2>{
           {{1000.0, 100.0, "100ms/1000B"}, {5000.0, 500.0, "500ms/5000B"}}}) {
    plan::BakedState b;
    b.residency = {plan::LayerResidency{true, 0, 0}};
    b.layer_static = {plan::LayerStatic{0, 0, 0.0}};
    b.cpu_threads = 1;
    plan::OffloadPlan pA = plan(0, 1);
    pA.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    plan::OffloadPlan pB = plan(0, 1);
    pB.cold_path = interfaces::ColdExpertPath::cpu;
    b.cached_graph_plans = {pA, pB};

    plan::SpeedTable sp;
    sp.version = 1;
    std::string diag;
    for (const char* kn : {"k_tbl_gap_cpu_a", "k_tbl_gap_cpu_b"}) {
      plan::MeasurementSeries cs;
      cs.varies = plan::MeasurementSeries::Varies::context_length;
      cs.precision = FLYX_DT_BF16;
      cs.device = interfaces::WorkStage::Device::cpu;
      cs.kernel = kn;
      cs.dims = ld;
      cs.cpu_threads = 1;
      cs.fixed_rows = 1;
      cs.points.push_back(plan::MeasurementSeries::Point{1, 0, 0, 1.0, 10.0, 10.0, 4, 100.0});
      cs.points.push_back(plan::MeasurementSeries::Point{1, 604, 604, 605.0, 10.0, 10.0, 4, 100.0});
      check(plan::insert_measurement_series(sp, cs, &diag), "tbl-gap cpu inserts");
    }
    {
      plan::MeasurementSeries gs;
      gs.varies = plan::MeasurementSeries::Varies::context_length;
      gs.precision = FLYX_DT_BF16;
      gs.device = interfaces::WorkStage::Device::gpu;
      gs.kernel = "k_tbl_gap_gpu";
      gs.dims = ld;
      gs.cpu_threads = 1;
      gs.fixed_rows = 1;
      gs.points.push_back(plan::MeasurementSeries::Point{1, 0, 0, 1.0, 2.0, 2.0, 4, 0.0});
      gs.points.push_back(plan::MeasurementSeries::Point{1, 604, 604, 605.0, 2.0, 2.0, 4, 0.0});
      check(plan::insert_measurement_series(sp, gs, &diag), "tbl-gap gpu inserts");

      plan::MeasurementSeries hs;
      hs.varies = plan::MeasurementSeries::Varies::bytes;
      hs.device = interfaces::WorkStage::Device::pcie_h2d;
      hs.host_memory_class = plan::HostMemoryClass::pinned;
      hs.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 1.0, 0.1, 0.1, 4, 1.0});
      hs.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, tp.bytes, tp.dur_ms, tp.dur_ms, 4, tp.bytes});
      check(plan::insert_measurement_series(sp, hs, &diag), "tbl-gap h2d inserts");
    }
    sp.shared_ram_bytes_per_ms = {10.0, plan::TimeCountedBy::measurement, 4, "ram", false};
    sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
    sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};
    sp.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "gc", false};

    auto tbl_gap_into = [ld, tp](int layer, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                                 std::vector<interfaces::WorkStage>* pool) -> bool {
      out.valid = true;
      out.error.clear();
      out.layer_index = layer;
      out.rows = in.shape.rows;
      out.context_pos = in.shape.context_pos;
      auto next_stage = [&]() -> interfaces::WorkStage& {
        if (pool && !pool->empty()) {
          out.stages.push_back(std::move(pool->back()));
          pool->pop_back();
        } else {
          out.stages.emplace_back();
        }
        auto& ws = out.stages.back();
        ws.stage_id.clear();
        ws.kernel.clear();
        ws.depends_on.clear();
        ws.cpu_items.clear();
        ws.bytes = 0;
        ws.flops = 0;
        ws.pinned_host = true;
        ws.needs_copy_start = false;
        ws.needs_sync = false;
        ws.waits_for_weight_buffer = false;
        ws.is_weight_upload_group = false;
        ws.waits_for_prev_layer_gpu = false;
        ws.reads_prior_pass_kv = false;
        ws.releases_weight_buffer = false;
        ws.writes_kv_for_next_pass = false;
        ws.dims = ld;
        return ws;
      };
      // Pass 0 emits {cpu, gpu, non-root tiny h2d}; Passes 1..599 emit {cpu, gpu};
      // Pass >= 600 emits {cpu, gpu, ROOT late h2d (100ms/1000B or 500ms/5000B)}!
      // Pass 0 and Pass 600 share the exact same KernelScope set so [601..602]
      // closes as a genuine multi-survivor cell exercising retry at lookup!
      auto& c = next_stage();
      c.stage_id.assign("cpu_ram");
      c.device = interfaces::WorkStage::Device::cpu;
      c.precision = FLYX_DT_BF16;
      c.kernel.assign(in.placement.cold_path == interfaces::ColdExpertPath::gpu_reads_ram ? "k_tbl_gap_cpu_a"
                                                                                          : "k_tbl_gap_cpu_b");
      c.bytes = 100.0;
      c.flops = double(in.shape.context_pos) + 1.0;
      c.reads_prior_pass_kv = true;

      auto& g = next_stage();
      g.stage_id.assign("gpu_gap");
      g.device = interfaces::WorkStage::Device::gpu;
      g.precision = FLYX_DT_BF16;
      g.kernel.assign("k_tbl_gap_gpu");
      g.flops = double(in.shape.context_pos) + 1.0;
      g.depends_on.push_back(0);
      g.writes_kv_for_next_pass = true;

      if (in.shape.context_pos == 0) {
        auto& h = next_stage();
        h.stage_id.assign("late_h2d");
        h.device = interfaces::WorkStage::Device::pcie_h2d;
        h.precision = FLYX_DT_BF16;
        h.bytes = 1.0;
        h.depends_on.push_back(0);  // non-root on pass 0 so passes 1..599 prune!
      } else if (in.shape.context_pos >= 600) {
        auto& h = next_stage();
        h.stage_id.assign("late_h2d");
        h.device = interfaces::WorkStage::Device::pcie_h2d;
        h.precision = FLYX_DT_BF16;
        h.bytes = tp.bytes;  // unblocked ROOT debuting at pass 600 -> triggers retry!
      }
      return true;
    };

    plan::TimeSource ts(sp, plan::BatchKind::single);
    plan::PassPricer pricer(b, sp, plan::BatchKind::single, plan::LayerWorkIntoFn(tbl_gap_into), 1);
    plan::MoveCost moves(ts);
    plan::PlanDomain dom;
    dom.kind = plan::BatchKind::single;
    dom.rows_max = 602;
    dom.ctx_max = 604;
    dom.t_price_ms = 0.001;  // allow K >= 2 so tied pA/pB form a genuine multi-survivor cell
    std::string err;
    auto tbl = plan::PlanTable::build(dom, {pA, pB}, pricer, moves, plan::choose, &err, "tbl-gap-600");
    check(tbl.has_value() && tbl->valid,
          std::string("601-pass late-H2D ") + tp.label + " PlanTable builds (" + err + ")");
    if (!tbl) continue;
    check(tbl->required_ram_interval_cap >= 1200 &&
              tbl->required_ram_interval_cap <= plan::PlanTable::kMaxLookupRamIntervals,
          std::string("601-pass late-H2D ") + tp.label + " records provable required_ram_interval_cap (got=" +
              std::to_string(tbl->required_ram_interval_cap) + ")");

    plan::PickScratch sc;
    tbl->init_scratch(sc);
    const size_t cap_after_init = sc.pricing.schedule.ram_used.capacity();
    const plan::WorkKey k601 = plan::make_single_key(601, 0);
    // Warm once (populates stage_pool string buffers), verify cap never grew!
    const auto warm = plan::pick_offload_plan(*tbl, k601, sc);
    check(warm.plan != nullptr && sc.cell != nullptr && sc.cell->survivors.size() == 2,
          std::string("601-pass late-H2D ") + tp.label + " hits genuine 2-survivor cell");
    check(sc.pricing.schedule.last_watermark_breached,
          std::string("601-pass late-H2D ") + tp.label + " genuinely triggers streaming retry on lookup");
    check(sc.pricing.schedule.ram_used.capacity() == cap_after_init,
          std::string("601-pass late-H2D ") + tp.label + " ram_used capacity unchanged on FIRST lookup (" +
              std::to_string(cap_after_init) + "->" + std::to_string(sc.pricing.schedule.ram_used.capacity()) + ")");

    // Exact makespan check vs full DAG (601 passes * 12 ms = 7212.0 ms; late H2D fits in gaps!).
    std::vector<plan::PassShape> passes601;
    passes601.reserve(601);
    for (int i = 0; i < 601; ++i) passes601.push_back(plan::PassShape{i, 1});
    std::vector<std::vector<interfaces::LayerWork>> full_w;
    check(pricer.build_passes_work(pA, passes601, nullptr, full_w), "tbl-gap full DAG builds");
    std::vector<plan::ChunkView> chunks;
    for (size_t pi = 0; pi < passes601.size(); ++pi) {
      chunks.push_back(plan::ChunkView{passes601[pi].context_pos, passes601[pi].context_pos + passes601[pi].rows,
                                       passes601[pi].rows, &full_w[pi], int(pi)});
    }
    const auto idx = plan::build_measurement_series_index(sp);
    const plan::PhasePrice full_dag =
        plan::price_chunks(chunks, pA, 1, sp, idx, nullptr, plan::WorkPhase::prefill, "u", "u", 1, nullptr, &ts);
    check(full_dag.ok && std::fabs(full_dag.ms - 7212.0) <= 1e-9 &&
              std::fabs(sc.picked_total_ms - full_dag.ms) <= 1e-9,
          std::string("601-pass late-H2D ") + tp.label + " multi-survivor lookup matches exact full DAG (" +
              std::to_string(sc.picked_total_ms) + " vs " + std::to_string(full_dag.ms) + ")");

    g_allocs = 0;
    for (int i = 0; i < 5; ++i) {
      const auto r = plan::pick_offload_plan(*tbl, k601, sc);
      check(r.plan != nullptr && std::fabs(sc.picked_total_ms - full_dag.ms) <= 1e-9,
            "601-pass late-H2D steady lookup matches exact price");
    }
    const long steady_allocs = g_allocs;
    std::printf("  PlanTable 601p late-H2D (%s): ms=%.1f, peak=%zu, ram_cap=%zu->%zu, scratch=%zu B, allocs=%ld\n",
                tp.label, sc.picked_total_ms, sc.pricing.schedule.last_max_ram_intervals, cap_after_init,
                sc.pricing.schedule.ram_used.capacity(), sc.allocated_bytes(), steady_allocs);
    check(steady_allocs == 0 && sc.pricing.schedule.ram_used.capacity() == cap_after_init,
          std::string("601-pass late-H2D ") + tp.label +
              " multi-survivor lookup allocates strictly ZERO bytes with unchanged ram_used cap (allocs=" +
              std::to_string(steady_allocs) + ")");
  }

  // Probe A3: Over-budget huge-pass (2501-pass, R=2 -> provable_cap=10036 > 4096)
  // synthetic late-H2D cell. Candidates tie ONLY on r >= 2500 (pA strictly faster
  // for r < 2500) so PlanTable::build bisects ONLY the over-budget region down to
  // 1-survivor leaves: lookup does 0 pricing, 0 allocations, and keeps scratch tiny!
  {
    plan::BakedState b;
    b.residency = {plan::LayerResidency{true, 0, 0}};
    b.layer_static = {plan::LayerStatic{0, 0, 0.0}};
    b.cpu_threads = 1;
    plan::OffloadPlan pA = plan(0, 1);
    pA.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    plan::OffloadPlan pB = plan(0, 1);
    pB.cold_path = interfaces::ColdExpertPath::cpu;
    b.cached_graph_plans = {pA, pB};

    plan::SpeedTable sp;
    sp.version = 1;
    std::string diag;
    {
      // pA: 10 ms everywhere; pB: 100 ms on ctx 0..2498 (strictly loses for r < 2500),
      // then cheap enough at ctx >= 2499 so pA & pB have overlapping [lo, hi] on r >= 2500
      // — even simpler: give pB a negative move? No, tie pA and pB at 10 ms everywhere
      // and keep domain compact on ctx_max = 2504 with rows_max = 2502: wait, on
      // r in [1..2499] only rows_lo..rows_hi with 2500 passes exceeds 4096!
      // For r <= 1000, provable_cap = 2*1000*2 + 32 = 4032 <= 4096 (accepted!).
      // For r >= 1017, provable_cap = 2*1017*2 + 32 = 4100 > 4096 (over-budget -> bisected!).
      // Keep domain compact: rows_max = 1020, ctx_max = 1021 (only r in [1017..1020], c in [0..4]
      // is over-budget -> bisects in < 5 ms!).
      for (const char* kn : {"k_ob_cpu_a", "k_ob_cpu_b"}) {
        plan::MeasurementSeries cs;
        cs.varies = plan::MeasurementSeries::Varies::context_length;
        cs.precision = FLYX_DT_BF16;
        cs.device = interfaces::WorkStage::Device::cpu;
        cs.kernel = kn;
        cs.dims = ld;
        cs.cpu_threads = 1;
        cs.fixed_rows = 1;
        cs.points.push_back(plan::MeasurementSeries::Point{1, 0, 0, 1.0, 10.0, 10.0, 4, 100.0});
        cs.points.push_back(plan::MeasurementSeries::Point{1, 1025, 1025, 1026.0, 10.0, 10.0, 4, 100.0});
        check(plan::insert_measurement_series(sp, cs, &diag), "overbudget cpu inserts");
      }
      plan::MeasurementSeries gs;
      gs.varies = plan::MeasurementSeries::Varies::context_length;
      gs.precision = FLYX_DT_BF16;
      gs.device = interfaces::WorkStage::Device::gpu;
      gs.kernel = "k_ob_gpu";
      gs.dims = ld;
      gs.cpu_threads = 1;
      gs.fixed_rows = 1;
      gs.points.push_back(plan::MeasurementSeries::Point{1, 0, 0, 1.0, 2.0, 2.0, 4, 0.0});
      gs.points.push_back(plan::MeasurementSeries::Point{1, 1025, 1025, 1026.0, 2.0, 2.0, 4, 0.0});
      check(plan::insert_measurement_series(sp, gs, &diag), "overbudget gpu inserts");

      plan::MeasurementSeries hs;
      hs.varies = plan::MeasurementSeries::Varies::bytes;
      hs.device = interfaces::WorkStage::Device::pcie_h2d;
      hs.host_memory_class = plan::HostMemoryClass::pinned;
      hs.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 1.0, 0.1, 0.1, 4, 1.0});
      hs.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 5000.0, 500.0, 500.0, 4, 5000.0});
      check(plan::insert_measurement_series(sp, hs, &diag), "overbudget h2d inserts");
    }
    sp.shared_ram_bytes_per_ms = {10.0, plan::TimeCountedBy::measurement, 4, "ram", false};
    sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
    sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};
    sp.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "gc", false};

    // Emit 2 RAM stages per pass (cpu_ram + late_h2d at pass 0 and pass >= 1018) so
    // at r = 1020, provable_cap = 2 * 1020 * 2 + 32 = 4112 > 4096 (kMaxLookupRamIntervals)!
    auto ob_into = [ld](int layer, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                        std::vector<interfaces::WorkStage>* pool) -> bool {
      out.valid = true;
      out.error.clear();
      out.layer_index = layer;
      out.rows = in.shape.rows;
      out.context_pos = in.shape.context_pos;
      auto next_stage = [&]() -> interfaces::WorkStage& {
        if (pool && !pool->empty()) {
          out.stages.push_back(std::move(pool->back()));
          pool->pop_back();
        } else {
          out.stages.emplace_back();
        }
        auto& ws = out.stages.back();
        ws.stage_id.clear();
        ws.kernel.clear();
        ws.depends_on.clear();
        ws.cpu_items.clear();
        ws.bytes = 0;
        ws.flops = 0;
        ws.pinned_host = true;
        ws.needs_copy_start = false;
        ws.needs_sync = false;
        ws.waits_for_weight_buffer = false;
        ws.is_weight_upload_group = false;
        ws.waits_for_prev_layer_gpu = false;
        ws.reads_prior_pass_kv = false;
        ws.releases_weight_buffer = false;
        ws.writes_kv_for_next_pass = false;
        ws.dims = ld;
        return ws;
      };
      auto& c = next_stage();
      c.stage_id.assign("cpu_ram");
      c.device = interfaces::WorkStage::Device::cpu;
      c.precision = FLYX_DT_BF16;
      c.kernel.assign(in.placement.cold_path == interfaces::ColdExpertPath::gpu_reads_ram ? "k_ob_cpu_a"
                                                                                          : "k_ob_cpu_b");
      c.bytes = 100.0;
      c.flops = double(in.shape.context_pos) + 1.0;
      c.reads_prior_pass_kv = true;

      auto& g = next_stage();
      g.stage_id.assign("gpu_gap");
      g.device = interfaces::WorkStage::Device::gpu;
      g.precision = FLYX_DT_BF16;
      g.kernel.assign("k_ob_gpu");
      g.flops = double(in.shape.context_pos) + 1.0;
      g.depends_on.push_back(0);
      g.writes_kv_for_next_pass = true;

      if (in.shape.context_pos == 0) {
        auto& h = next_stage();
        h.stage_id.assign("late_h2d");
        h.device = interfaces::WorkStage::Device::pcie_h2d;
        h.precision = FLYX_DT_BF16;
        h.bytes = 1.0;
        h.depends_on.push_back(0);
      } else if (in.shape.context_pos >= 1018) {
        auto& h = next_stage();
        h.stage_id.assign("late_h2d");
        h.device = interfaces::WorkStage::Device::pcie_h2d;
        h.precision = FLYX_DT_BF16;
        h.bytes = 5000.0;
      }
      return true;
    };

    plan::TimeSource ts(sp, plan::BatchKind::single);
    plan::PassPricer pricer(b, sp, plan::BatchKind::single, plan::LayerWorkIntoFn(ob_into), 1);
    plan::MoveCost moves(ts);
    plan::PlanDomain dom;
    dom.kind = plan::BatchKind::single;
    dom.rows_max = 1020;
    dom.ctx_max = 1022;
    dom.t_price_ms = 0.001;
    std::string err;
    auto tbl = plan::PlanTable::build(dom, {pA, pB}, pricer, moves, plan::choose, &err, "overbudget-bisect");
    check(tbl.has_value() && tbl->valid, "over-budget late-H2D PlanTable builds (" + err + ")");
    if (tbl) {
      check(tbl->required_ram_interval_cap <= plan::PlanTable::kMaxLookupRamIntervals,
            "over-budget table never exceeds kMaxLookupRamIntervals (cap=" +
                std::to_string(tbl->required_ram_interval_cap) + ")");
      plan::PickScratch sc;
      tbl->init_scratch(sc);
      const size_t cap_before = sc.pricing.schedule.ram_used.capacity();
      const plan::WorkKey k_ob = plan::make_single_key(1020, 0);
      g_allocs = 0;
      for (int i = 0; i < 5; ++i) {
        const auto r = plan::pick_offload_plan(*tbl, k_ob, sc);
        check(r.plan != nullptr && sc.cell != nullptr && sc.cell->survivors.size() == 1,
              "over-budget cell (provable_cap > kMaxLookupRamIntervals) bisected to 1-survivor leaf at build time");
      }
      check(g_allocs == 0 && sc.pricing.schedule.ram_used.capacity() == cap_before,
            "over-budget resolved lookup executes with strictly 0 allocs and bounded scratch");
    }
  }

  // Probe A4: Corner-1 / interior-58 non-coalescing bandwidth-rate probe (ZERO retry!).
  // Per pass: 0.5 ms GPU stage -> 10 ms CPU stage reading 20 + clamp(context - 65, 0, 80) B
  // (ram_shared = false), identical stages/kernels across the cell.
  // Both corners (ctx=0 and ctx=150) have constant CPU rate so intervals coalesce to 1;
  // interior (rows=60, ctx=70) hits a 2-survivor cell with t_gpu lagging behind t_cpu
  // and distinct CPU rates across passes, peaking at 58 RAM intervals!
  // The VERY FIRST lookup right after table.init_scratch(sc) (NO warmup!) MUST execute
  // with ram_used.capacity() unchanged and strictly ZERO heap allocations!
  {
    plan::BakedState b;
    b.residency = {plan::LayerResidency{true, 0, 0}};
    b.layer_static = {plan::LayerStatic{0, 0, 0.0}};
    b.cpu_threads = 1;
    plan::OffloadPlan pA = plan(0, 1);
    pA.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    plan::OffloadPlan pB = plan(0, 1);
    pB.cold_path = interfaces::ColdExpertPath::cpu;
    b.cached_graph_plans = {pA, pB};

    plan::SpeedTable sp;
    sp.version = 1;
    std::string diag;
    for (const char* kn : {"k_ci_gpu_a", "k_ci_gpu_b"}) {
      plan::MeasurementSeries gs;
      gs.varies = plan::MeasurementSeries::Varies::context_length;
      gs.precision = FLYX_DT_BF16;
      gs.device = interfaces::WorkStage::Device::gpu;
      gs.kernel = kn;
      gs.dims = ld;
      gs.cpu_threads = 1;
      gs.fixed_rows = 1;
      gs.points.push_back(plan::MeasurementSeries::Point{1, 0, 0, 1.0, 0.5, 0.5, 4, 0.0});
      gs.points.push_back(plan::MeasurementSeries::Point{1, 220, 220, 221.0, 0.5, 0.5, 4, 0.0});
      check(plan::insert_measurement_series(sp, gs, &diag), "corner1-interior58 gpu inserts");
    }
    {
      plan::MeasurementSeries cs;
      cs.varies = plan::MeasurementSeries::Varies::context_length;
      cs.precision = FLYX_DT_BF16;
      cs.device = interfaces::WorkStage::Device::cpu;
      cs.kernel = "k_ci_cpu";
      cs.dims = ld;
      cs.cpu_threads = 1;
      cs.fixed_rows = 1;
      cs.points.push_back(plan::MeasurementSeries::Point{1, 0, 0, 1.0, 10.0, 10.0, 4, 20.0});
      cs.points.push_back(plan::MeasurementSeries::Point{1, 220, 220, 221.0, 10.0, 10.0, 4, 100.0});
      check(plan::insert_measurement_series(sp, cs, &diag), "corner1-interior58 cpu inserts");
    }
    sp.shared_ram_bytes_per_ms = {100.0, plan::TimeCountedBy::measurement, 4, "ram", false};
    sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
    sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};
    sp.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "gc", false};

    auto ci_into = [ld](int layer, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                        std::vector<interfaces::WorkStage>* pool) -> bool {
      out.valid = true;
      out.error.clear();
      out.layer_index = layer;
      out.rows = in.shape.rows;
      out.context_pos = in.shape.context_pos;
      auto next_stage = [&]() -> interfaces::WorkStage& {
        if (pool && !pool->empty()) {
          out.stages.push_back(std::move(pool->back()));
          pool->pop_back();
        } else {
          out.stages.emplace_back();
        }
        auto& ws = out.stages.back();
        ws.stage_id.clear();
        ws.kernel.clear();
        ws.depends_on.clear();
        ws.cpu_items.clear();
        ws.bytes = 0;
        ws.flops = 0;
        ws.pinned_host = true;
        ws.needs_copy_start = false;
        ws.needs_sync = false;
        ws.waits_for_weight_buffer = false;
        ws.is_weight_upload_group = false;
        ws.waits_for_prev_layer_gpu = false;
        ws.reads_prior_pass_kv = false;
        ws.releases_weight_buffer = false;
        ws.writes_kv_for_next_pass = false;
        ws.dims = ld;
        return ws;
      };
      auto& g = next_stage();
      g.stage_id.assign("gpu_s");
      g.device = interfaces::WorkStage::Device::gpu;
      g.precision = FLYX_DT_BF16;
      g.kernel.assign(in.placement.cold_path == interfaces::ColdExpertPath::gpu_reads_ram ? "k_ci_gpu_a"
                                                                                          : "k_ci_gpu_b");
      g.flops = double(in.shape.context_pos) + 1.0;

      auto& c = next_stage();
      c.stage_id.assign("cpu_s");
      c.device = interfaces::WorkStage::Device::cpu;
      c.precision = FLYX_DT_BF16;
      c.kernel.assign("k_ci_cpu");
      c.bytes = 20.0 + std::clamp(double(in.shape.context_pos - 65), 0.0, 80.0);
      c.flops = double(in.shape.context_pos) + 1.0;
      c.depends_on.push_back(0);
      return true;
    };

    plan::TimeSource ts(sp, plan::BatchKind::single);
    plan::PassPricer pricer(b, sp, plan::BatchKind::single, plan::LayerWorkIntoFn(ci_into), 1);
    plan::MoveCost moves(ts);
    plan::PlanDomain dom;
    dom.kind = plan::BatchKind::single;
    dom.rows_max = 60;
    dom.ctx_max = 220;
    dom.t_price_ms = 0.001;
    std::string err;
    auto tbl = plan::PlanTable::build(dom, {pA, pB}, pricer, moves, plan::choose, &err, "corner1-interior58");
    check(tbl.has_value() && tbl->valid, "corner-1 / interior-58 PlanTable builds (" + err + ")");
    if (tbl) {
      // Verify BOTH corners coalesce to exactly 1 RAM interval!
      {
        plan::PassPricerScratch csc;
        csc.reserve(1, 1, 0, 8, 1, 0, 256);
        std::vector<plan::PassShape> p_lo, p_hi;
        for (int i = 0; i < 60; ++i) {
          p_lo.push_back(plan::PassShape{i, 1});
          p_hi.push_back(plan::PassShape{150 + i, 1});
        }
        const auto t_lo = pricer.passes_time(pA, p_lo, nullptr, nullptr, &csc);
        const size_t peak_lo = csc.schedule.last_max_ram_intervals;
        const auto t_hi = pricer.passes_time(pA, p_hi, nullptr, nullptr, &csc);
        const size_t peak_hi = csc.schedule.last_max_ram_intervals;
        check(t_lo.ok && t_hi.ok && peak_lo == 1 && peak_hi == 1,
              "both corners (ctx=0 and ctx=150) coalesce to peak=1 RAM interval (lo=" + std::to_string(peak_lo) +
                  ", hi=" + std::to_string(peak_hi) + ")");
      }

      // Fresh PickScratch: call init_scratch and IMMEDIATELY run the VERY FIRST
      // lookup (NO prior warmup!) at interior (rows=60, context=70)!
      plan::PickScratch sc;
      tbl->init_scratch(sc);
      const size_t cap_after_init = sc.pricing.schedule.ram_used.capacity();
      const plan::WorkKey k_int = plan::make_single_key(60, 70);
      g_allocs = 0;
      const auto first_pick = plan::pick_offload_plan(*tbl, k_int, sc);
      const long first_allocs = g_allocs;
      const size_t cap_after_first = sc.pricing.schedule.ram_used.capacity();
      const size_t peak_int = sc.pricing.schedule.last_max_ram_intervals;
      const bool breached = sc.pricing.schedule.last_watermark_breached;
      std::printf(
          "  PlanTable corner-1/interior-58 VERY FIRST lookup (r=60,c=70): ms=%.1f, peak=%zu, breached=%d, ram_cap=%zu->%zu, allocs=%ld\n",
          sc.picked_total_ms, peak_int, breached ? 1 : 0, cap_after_init, cap_after_first, first_allocs);
      check(first_pick.plan != nullptr && sc.cell != nullptr && sc.cell->survivors.size() == 2,
            "interior (rows=60, ctx=70) hits genuine 2-survivor cell");
      check(!breached && peak_int == 58,
            "interior (rows=60, ctx=70) triggers ZERO retry and peaks at exact 58 RAM intervals (peak=" +
                std::to_string(peak_int) + ")");
      check(first_allocs == 0 && cap_after_first == cap_after_init,
            "VERY FIRST lookup after init_scratch allocates strictly ZERO bytes with unchanged ram_used cap (allocs=" +
                std::to_string(first_allocs) + ", cap=" + std::to_string(cap_after_init) + "->" +
                std::to_string(cap_after_first) + ")");
    }
  }
}

void rev4_mixed_priceability_noise_pruning_and_per_cell_k() {
  const interfaces::LayerDims ld = dims();
  // 1. Mixed priceability across a candidate's pieces MUST split the cell.
  // Candidate A (kernel k_mix_a) is measured ONLY for rows in [1, 16] and is faster there (5..8 ms).
  // Candidate B (kernel k_mix_b) is measured for rows in [1, 32] (10..20 ms).
  // A single cell [1, 32] sees A priceable on [1, 16] and unpriceable on [17, 32] -> MUST split!
  // On [1, 16], A wins; on [17, 32], only B is priceable and B wins!
  {
    plan::BakedState b;
    b.residency = {plan::LayerResidency{true, 0, 0}};
    b.layer_static = {plan::LayerStatic{0, 0, 0.0}};
    plan::OffloadPlan pA = plan(0, 32);
    pA.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    plan::OffloadPlan pB = plan(0, 32);
    pB.cold_path = interfaces::ColdExpertPath::cpu;
    b.cached_graph_plans = {pA, pB};

    plan::SpeedTable sp;
    sp.version = 1;
    std::string diag;
    {
      plan::MeasurementSeries sA;
      sA.varies = plan::MeasurementSeries::Varies::rows;
      sA.context_independent = true;
      sA.precision = FLYX_DT_BF16;
      sA.device = interfaces::WorkStage::Device::gpu;
      sA.kernel = "k_mix_a";
      sA.dims = ld;
      sA.points.push_back({1, 0, 0, 1.0, 5.0, 5.0, 4, 0});
      sA.points.push_back({16, 0, 0, 16.0, 8.0, 8.0, 4, 0});
      check(plan::insert_measurement_series(sp, sA, &diag), "rev4 mix sA inserts");

      plan::MeasurementSeries sB;
      sB.varies = plan::MeasurementSeries::Varies::rows;
      sB.context_independent = true;
      sB.precision = FLYX_DT_BF16;
      sB.device = interfaces::WorkStage::Device::gpu;
      sB.kernel = "k_mix_b";
      sB.dims = ld;
      sB.points.push_back({1, 0, 0, 1.0, 10.0, 10.0, 4, 0});
      sB.points.push_back({32, 0, 0, 32.0, 20.0, 20.0, 4, 0});
      check(plan::insert_measurement_series(sp, sB, &diag), "rev4 mix sB inserts");
    }
    sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
    sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};
    sp.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "gc", false};

    auto mix_fn = [ld](int, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork lw;
      lw.rows = in.shape.rows;
      lw.context_pos = in.shape.context_pos;
      interfaces::WorkStage g;
      g.stage_id = "g";
      g.device = interfaces::WorkStage::Device::gpu;
      g.precision = FLYX_DT_BF16;
      if (in.placement.cold_path == interfaces::ColdExpertPath::gpu_reads_ram) {
        g.kernel = (in.shape.rows <= 16) ? "k_mix_a" : "k_mix_a_unmeasured";
      } else {
        g.kernel = "k_mix_b";
      }
      g.flops = double(in.shape.rows);
      g.dims = ld;
      lw.stages.push_back(g);
      return lw;
    };
    plan::TimeSource ts(sp, plan::BatchKind::single);
    plan::PassPricer pricer(b, sp, plan::BatchKind::single, mix_fn, 1);
    plan::MoveCost moves(ts);
    plan::PlanDomain dom;
    dom.kind = plan::BatchKind::single;
    dom.rows_max = 32;
    dom.ctx_max = 32;
    dom.t_price_ms = 0.001;
    std::string err;
    auto tbl = plan::PlanTable::build(dom, {pA, pB}, pricer, moves, plan::choose, &err, "rev4-mixed");
    check(tbl.has_value() && tbl->valid, "rev4 mixed-priceability table builds (" + err + ")");
    if (tbl) {
      check(tbl->leaf_count >= 2, "rev4 mixed-priceability cell split into >= 2 leaves");
      plan::PickScratch sc;
      tbl->init_scratch(sc);
      for (int r = 1; r <= 32; ++r) {
        const auto pick = plan::pick_offload_plan(*tbl, plan::make_single_key(r, 0), sc);
        const plan::OffloadPlan& want = (r <= 16) ? pA : pB;
        check(pick.plan != nullptr && *pick.plan == want,
              "rev4 mixed-priceability picks A on [1,16] and B on [17,32]");
      }
    }
  }

  // 2. Noise-width survivor pruning:
  // A has [10.0, 11.0] (spread=1.0), B has [10.3, 11.3] (spread=1.0).
  // best = A (high=11.0, noise=1.0). best_high - low_B = 11.0 - 10.3 = 0.7 <= 1.0 -> B dropped!
  // With C having [9.0, 12.0] (low=9.0), best_high - low_C = 11.0 - 9.0 = 2.0 > 1.0 -> C survives!
  {
    plan::BakedState b;
    b.residency = {plan::LayerResidency{true, 0, 0}};
    b.layer_static = {plan::LayerStatic{0, 0, 0.0}};
    plan::OffloadPlan pA = plan(0, 16);
    pA.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    plan::OffloadPlan pB = plan(0, 16);
    pB.cold_path = interfaces::ColdExpertPath::cpu;
    plan::OffloadPlan pC = plan(0, 16);
    pC.cold_path = interfaces::ColdExpertPath::gpu_and_cpu;
    b.cached_graph_plans = {pA, pB, pC};

    plan::SpeedTable sp;
    sp.version = 1;
    std::string diag;
    auto add_noisy = [&](const char* kn, double lo_min, double lo_max, double hi_min, double hi_max) {
      plan::MeasurementSeries s;
      s.varies = plan::MeasurementSeries::Varies::rows;
      s.context_independent = true;
      s.precision = FLYX_DT_BF16;
      s.device = interfaces::WorkStage::Device::gpu;
      s.kernel = kn;
      s.dims = ld;
      s.points.push_back({1, 0, 0, 1.0, lo_min, lo_max, 4, 0});
      s.points.push_back({16, 0, 0, 16.0, hi_min, hi_max, 4, 0});
      check(plan::insert_measurement_series(sp, s, &diag), "rev4 noise series inserts");
    };
    add_noisy("k_noise_a", 10.0, 11.0, 10.0, 11.0);  // low=11.0, high=11.0, noise=1.0
    add_noisy("k_noise_b", 10.3, 10.3, 11.3, 11.3);  // low=10.3, high=11.3 -> 11.0-10.3=0.7 <= 1.0 (pruned!)
    add_noisy("k_noise_c", 9.0, 9.0, 12.0, 12.0);    // low=9.0, high=12.0 -> 11.0-9.0=2.0 > 1.0 (survives!)
    sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
    sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};
    sp.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "gc", false};

    auto noise_fn = [ld](int, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork lw;
      lw.rows = in.shape.rows;
      lw.context_pos = in.shape.context_pos;
      interfaces::WorkStage g;
      g.stage_id = "g";
      g.device = interfaces::WorkStage::Device::gpu;
      g.precision = FLYX_DT_BF16;
      if (in.placement.cold_path == interfaces::ColdExpertPath::gpu_and_cpu) {
        g.kernel = "k_noise_c";
      } else if (in.placement.cold_path == interfaces::ColdExpertPath::cpu) {
        g.kernel = "k_noise_b";
      } else {
        g.kernel = "k_noise_a";
      }
      g.flops = double(in.shape.rows);
      g.dims = ld;
      lw.stages.push_back(g);
      return lw;
    };
    plan::TimeSource ts(sp, plan::BatchKind::single);
    plan::PassPricer pricer(b, sp, plan::BatchKind::single, noise_fn, 1);
    plan::MoveCost moves(ts);
    plan::PlanDomain dom;
    dom.kind = plan::BatchKind::single;
    dom.rows_max = 16;
    dom.ctx_max = 16;
    dom.t_price_ms = 0.001;
    dom.collect_trace = true;
    std::string err;
    // First with {pA, pB}: B is within noise width -> 1 single cell, 1 survivor (pA), B dropped with within_noise_width!
    auto t_ab = plan::PlanTable::build(dom, {pA, pB}, pricer, moves, plan::choose, &err, "rev4-noise-ab");
    check(t_ab.has_value() && t_ab->valid, "rev4 noise AB table builds (" + err + ")");
    if (t_ab) {
      check(t_ab->leaf_count == 1 && t_ab->max_cell_survivors == 1,
            "rev4 noise width prunes B into 1-cell 1-survivor leaf without bisection");
      bool saw_noise_reason = false;
      for (const auto& n : t_ab->nodes) {
        if (!n.leaf) continue;
        check(near(n.cell.best_hi_noise_ms, 1.0), "rev4 cell records noise_ms = 1.0");
        for (const auto& d : n.cell.dropped) {
          if (d.reason == "within_noise_width") saw_noise_reason = true;
        }
      }
      check(saw_noise_reason, "rev4 trace records within_noise_width drop reason");
    }
    // Second with {pA, pB, pC}: C beats best_high by 2.0 > 1.0 -> survives alongside A (2 survivors), B pruned!
    auto t_abc = plan::PlanTable::build(dom, {pA, pB, pC}, pricer, moves, plan::choose, &err, "rev4-noise-abc");
    check(t_abc.has_value() && t_abc->valid, "rev4 noise ABC table builds (" + err + ")");
    if (t_abc) {
      check(t_abc->leaf_count == 1 && t_abc->max_cell_survivors == 2,
            "rev4 noise width keeps C (gap 2.0 > 1.0) while pruning B (gap 0.7 <= 1.0)");
      plan::PickScratch sc;
      t_abc->init_scratch(sc);
      const auto p1 = plan::pick_offload_plan(*t_abc, plan::make_single_key(1, 0), sc);
      check(p1.plan != nullptr && *p1.plan == pC, "rev4 noise ABC picks C at r=1 (9.0 < 11.0)");
      const auto p16 = plan::pick_offload_plan(*t_abc, plan::make_single_key(16, 0), sc);
      check(p16.plan != nullptr && *p16.plan == pA && near(sc.picked_noise_ms, 1.0),
            "rev4 noise ABC picks A at r=16 (11.0 < 12.0) and reports picked_noise_ms=1.0");
    }

    // 3. Per-cell K(cell) and t_price rows ladder:
    plan::PlanDomain dom_ladder;
    dom_ladder.kind = plan::BatchKind::single;
    dom_ladder.rows_max = 16;
    dom_ladder.ctx_max = 16;
    dom_ladder.t_price_ladder = {{1, 0.01}, {16, 0.02}};
    check(near(dom_ladder.t_price_at(1), 0.01), "t_price_ladder exact at r=1");
    check(near(dom_ladder.t_price_at(16), 0.02), "t_price_ladder exact at r=16");
    check(dom_ladder.t_price_at(8) >= 0.01 && dom_ladder.t_price_at(8) <= 0.02,
          "t_price_ladder monotone between 1 and 16");
    // On [1,16], min_possible_price = 9.0 -> budget = 0.09 ms, t_price(16) = 0.02 -> K(cell) = floor(0.09/0.02) = 4!
    auto t_lad = plan::PlanTable::build(dom_ladder, {pA, pC}, pricer, moves, plan::choose, &err, "rev4-ladder");
    check(t_lad.has_value() && t_lad->valid, "rev4 t_price_ladder table builds");
    if (t_lad) {
      check(t_lad->k_survivors == 4 && t_lad->k_1_slow_pricer_cells == 0,
            "rev4 per-cell K = floor(0.01 * 9.0 / 0.02) = 4");
      check(t_lad->k_histogram.size() == 1 && t_lad->k_histogram[0].first == 4,
            "rev4 k_histogram records K=4");
    }
    // Slow pricer (t_price = 1.0 ms > budget 0.09 ms) forces K=1 and counts k_1_slow_pricer_cells > 0.
    dom_ladder.t_price_ladder = {{1, 1.0}, {16, 1.0}};
    auto t_slow = plan::PlanTable::build(dom_ladder, {pA, pC}, pricer, moves, plan::choose, &err, "rev4-slow-pricer");
    check(t_slow.has_value() && t_slow->valid && t_slow->k_survivors == 1 && t_slow->k_1_slow_pricer_cells > 0,
          "rev4 slow pricer sets K=1 and increments k_1_slow_pricer_cells");
  }
}

}  // namespace

int main() {
  decode_never_moves();
  long_prompt_moves_iff_saving_beats_trip();
  lookup_is_zero_alloc_bounded();
  unmeasured_refuses_naming_scope();
  fused_isolation_and_no_table();
  fused_real_geometry_no_table_and_move_bound();
  interior_unmeasured_scope_and_branch_points();
  non_monotone_context_series_splits_cell();
  class_k_first_long_pass_boundaries();
  monotonicity_property_test();
  section5_counterexample_k_closure();
  refusals_never_clamp_or_fallback();
  graph_capture_paid_once_and_single_sample_refuses();
  custom_chooser_name_recorded();
  start_and_end_residency_inputs();
  large_32k_40layer_256expert_bounded_scratch();
  shared_ram_long_prompt_zero_alloc_and_bounded_scratch();
  shared_ram_late_h2d_provable_bound_and_overbudget_bisection();
  real_scale_timing();
  rev4_mixed_priceability_noise_pruning_and_per_cell_k();
  return flyx::test::finish("plan_table_test");
}
