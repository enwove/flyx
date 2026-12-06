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

// MoE gpu stage (kernel k) plus one PCIe H2D read per cold touched expert
// (only checking cold_expert_indices so resident hot rows never trigger cold PCIe reads).
std::optional<interfaces::LayerWork> fake_moe(int layer, const interfaces::LayerWorkInput& in) {
  (void)layer;
  interfaces::LayerWork w;
  w.rows = in.shape.rows;
  w.context_pos = in.shape.context_pos;
  interfaces::WorkStage gpu;
  gpu.stage_id = "gpu_compute";
  gpu.device = interfaces::WorkStage::Device::gpu;
  gpu.precision = FLYX_DT_BF16;
  gpu.kernel = "k";
  gpu.flops = double(in.shape.rows) * 100.0;
  gpu.dims = dims();
  w.stages.push_back(gpu);
  if (in.expert_rows != nullptr && !in.expert_rows->rows_per_expert.empty()) {
    const auto& rows_vec = in.expert_rows->rows_per_expert[0];
    for (int e : in.placement.cold_expert_indices) {
      if (e >= 0 && size_t(e) < rows_vec.size() && rows_vec[size_t(e)] > 0) {
        interfaces::WorkStage read;
        read.stage_id = "cold_read";
        read.device = interfaces::WorkStage::Device::pcie_h2d;
        read.precision = FLYX_DT_BF16;
        read.kernel = "kr";
        read.bytes = 1 << 20;
        read.pinned_host = true;
        read.dims = dims();
        read.depends_on.push_back(0);
        w.stages.push_back(read);
      }
    }
    w.routing_counted_by = in.expert_rows->counted_by;
  }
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

plan::BakedState scene_baked() {
  plan::BakedState b;
  b.residency = {plan::LayerResidency{true, 8, 0}};
  b.layer_static = {plan::LayerStatic{8, 2, 128.0}};
  b.memory_table_version = 3;
  b.speed_table_version = 3;
  b.cpu_threads = 1;
  b.move_bytes = {plan::MoveByteQuote{8, 0, 8 << 20, 0, false},
                  plan::MoveByteQuote{0, 8, 0, 8 << 20, false}};
  return b;
}

plan::OffloadPlan plan(int experts, int width) {
  plan::OffloadPlan p;
  p.experts_per_layer = experts;
  p.rows_per_pass = width;
  return p;
}

struct Fixture {
  plan::BakedState baked = scene_baked();
  plan::SpeedTable speed = priced_speed(256);
  plan::TimeSource time{speed, plan::BatchKind::single};
  plan::PassPricer pricer{baked, speed, plan::BatchKind::single, fake_moe, 1};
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

void fused_isolation_and_attention_work() {
  Fixture f;
  plan::TimeSource fused_time(f.speed, plan::BatchKind::fused_decode);
  plan::PassPricer fused_pricer(f.baked, f.speed, plan::BatchKind::fused_decode, fake_moe, 1);
  plan::MoveCost fused_moves(fused_time);
  plan::PlanDomain domain;
  domain.kind = plan::BatchKind::fused_decode;
  domain.rows_max = 16;
  domain.ctx_max = 64;
  std::string missing;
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

void fused_attention_prices_differently() {
  auto attn_fake = [](int layer, const interfaces::LayerWorkInput& in) {
    (void)layer;
    interfaces::LayerWork w;
    w.rows = in.shape.rows;
    w.context_pos = in.shape.context_pos;
    interfaces::WorkStage gpu;
    gpu.stage_id = "attn_gpu";
    gpu.device = interfaces::WorkStage::Device::gpu;
    gpu.precision = FLYX_DT_BF16;
    gpu.kernel = "ak";
    const double attn_pairs =
        in.shape.attention_work.has_value()
            ? *in.shape.attention_work
            : (double(in.shape.rows) * double(in.shape.context_pos) +
               double(in.shape.rows) * double(in.shape.rows + 1) / 2.0);
    gpu.flops = double(in.shape.rows) * 100.0 + attn_pairs;
    gpu.dims = dims();
    w.stages.push_back(gpu);
    return std::optional<interfaces::LayerWork>(w);
  };
  plan::SpeedTable s;
  s.version = 5;
  std::string diag;
  for (int fixed_rows = 1; fixed_rows <= 16; ++fixed_rows) {
    plan::MeasurementSeries ms;
    ms.varies = plan::MeasurementSeries::Varies::context_length;
    ms.batch = plan::BatchKind::fused_decode;
    ms.precision = FLYX_DT_BF16;
    ms.device = interfaces::WorkStage::Device::gpu;
    ms.kernel = "ak";
    ms.dims = dims();
    ms.cpu_threads = 1;
    ms.fixed_rows = fixed_rows;
    for (int len : {0, 200}) {
      plan::MeasurementSeries::Point p;
      p.rows = fixed_rows;
      p.context_pos = len;
      p.context_length = len;
      p.work = double(fixed_rows) * 100.0 + (double(fixed_rows) * double(len) +
                                             double(fixed_rows) * double(fixed_rows + 1) / 2.0);
      p.min_ms = p.work / 1000.0;
      p.max_ms = p.work / 1000.0;
      p.sample_count = 4;
      ms.points.push_back(p);
    }
    check(plan::insert_measurement_series(s, ms, &diag), "fused attention series inserts");
  }
  s.graph_capture_ms = {0.1, plan::TimeCountedBy::measurement, 4, "graph_capture", false};
  plan::TimeSource time(s, plan::BatchKind::fused_decode);
  plan::BakedState b = scene_baked();
  b.cached_graph_plans = {plan(8, 1), plan(8, 64)};
  plan::PassPricer pricer(b, s, plan::BatchKind::fused_decode, attn_fake, 1);
  plan::MoveCost moves(time);
  const plan::WorkKey k13 = plan::make_work_key(plan::BatchKind::fused_decode, {{1, 100}, {3, 100}});
  const plan::WorkKey k22 = plan::make_work_key(plan::BatchKind::fused_decode, {{2, 100}, {2, 100}});
  const plan::PricedTime x = plan::price_fused(b, plan(8, 64), {{1, 100}, {3, 100}}, pricer, moves, b.split_rules);
  const plan::PricedTime y = plan::price_fused(b, plan(8, 64), {{2, 100}, {2, 100}}, pricer, moves, b.split_rules);
  check(x.ok && y.ok && !near(x.ms, y.ms) && x.ms > y.ms,
        "1+3 vs 2+2 rows at the same context price differently by exact A");

  plan::PlanDomain domain;
  domain.kind = plan::BatchKind::fused_decode;
  domain.rows_max = 4;
  domain.ctx_max = 200;
  std::string missing;
  auto table = plan::PlanTable::build(domain, {plan(8, 64)}, pricer, moves, plan::choose, &missing, "fused");
  check(table.has_value(), "fused table builds directly on (R, A) (" + missing + ")");
  if (!table) return;
  plan::PickScratch scratch;
  const auto p13 = plan::pick_offload_plan(*table, k13, scratch);
  const auto p22 = plan::pick_offload_plan(*table, k22, scratch);
  check(p13.plan != nullptr && p22.plan != nullptr, "fused table lookup hits both 1+3 and 2+2");
  check(scratch.cell->rows_lo == 4 && scratch.cell->rows_hi == 4, "fused cell holds constant R=4");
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

  check(plan::pick_offload_plan(*table, plan::make_work_key(plan::BatchKind::fused_decode, {{1, 0}}), scratch) ==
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
  fkey.attention_work = 17.0;
  check(plan::pick_offload_plan(*table, fkey, scratch) ==
            plan::PickedPlan{nullptr, plan::NoPlanReason::rows_out_of_range},
        "fused rows > FLYX_MAX_ROWS returns rows_out_of_range");
  fkey.rows = 4;
  fkey.attention_work = 3.0;  // < R
  check(plan::pick_offload_plan(*table, fkey, scratch) ==
            plan::PickedPlan{nullptr, plan::NoPlanReason::attention_work_out_of_range},
        "fused A < R returns attention_work_out_of_range");
  fkey.attention_work = 401.0;  // > R * ctx_max
  check(plan::pick_offload_plan(*table, fkey, scratch) ==
            plan::PickedPlan{nullptr, plan::NoPlanReason::attention_work_out_of_range},
        "fused A > R * ctx_max returns attention_work_out_of_range");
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
  // Real-scale domain: 1024 max rows, 1024 max ctx, 3 candidates (stay w=128, mid w=512, away w=1024), 4 layers.
  plan::BakedState b = scene_baked();
  b.residency = {plan::LayerResidency{true, 8, 0}, plan::LayerResidency{true, 8, 0},
                 plan::LayerResidency{true, 8, 0}, plan::LayerResidency{true, 8, 0}};
  b.layer_static = {plan::LayerStatic{8, 2, 128.0}, plan::LayerStatic{8, 2, 128.0},
                    plan::LayerStatic{8, 2, 128.0}, plan::LayerStatic{8, 2, 128.0}};
  b.move_bytes = {plan::MoveByteQuote{8, 4, 4 << 20, 0, false}, plan::MoveByteQuote{8, 0, 8 << 20, 0, false},
                  plan::MoveByteQuote{4, 8, 0, 4 << 20, false}, plan::MoveByteQuote{0, 8, 0, 8 << 20, false}};
  b.cached_graph_plans = {plan(8, 1), plan(8, 128), plan(4, 512), plan(0, 1024)};
  plan::SpeedTable s = priced_speed(1024);
  plan::TimeSource time(s, plan::BatchKind::single);
  plan::PassPricer pricer(b, s, plan::BatchKind::single, fake_moe, 1);
  plan::MoveCost moves(time);
  plan::PlanDomain domain;
  domain.kind = plan::BatchKind::single;
  domain.rows_max = 1024;
  domain.ctx_max = 1024;
  domain.t_price_ms = 0.02;  // gives realistic K > 1 from 1% of shortest (~10.1 ms -> budget ~0.101 -> K=5)
  domain.collect_trace = false;
  const auto t0 = std::chrono::steady_clock::now();
  auto table = plan::PlanTable::build(domain, {plan(8, 128), plan(4, 512), plan(0, 1024)}, pricer, moves,
                                      plan::choose, nullptr, "real-scale");
  const auto t1 = std::chrono::steady_clock::now();
  check(table.has_value(), "real-scale table builds");
  if (!table) return;
  const double build_ms =
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1000.0;

  std::map<size_t, size_t> hist;
  const plan::WorkKey* single_surv_key = nullptr;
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
  (void)single_surv_key;

  std::printf("real-scale build: %.1f ms | cells=%llu | K=%d | t_price=%.4f ms | budget=%.4f ms | histogram:",
              build_ms, (unsigned long long)table->leaf_count, table->k_survivors, domain.t_price_ms,
              table->budget_ms);
  for (const auto& [k, v] : hist) std::printf(" %llu:%llu", (unsigned long long)k, (unsigned long long)v);
  std::printf("\n");

  auto bench_lookup = [&](const plan::WorkKey& key, int iters, const char* label) {
    plan::PickScratch scratch;
    table->init_scratch(scratch);
    // Warmup
    plan::pick_offload_plan(*table, key, scratch);
    std::vector<double> ns;
    ns.reserve(size_t(iters));
    for (int i = 0; i < iters; ++i) {
      const auto a = std::chrono::steady_clock::now();
      const auto picked = plan::pick_offload_plan(*table, key, scratch);
      const auto z = std::chrono::steady_clock::now();
      check(picked.plan != nullptr, "bench lookup succeeds");
      ns.push_back(double(std::chrono::duration_cast<std::chrono::nanoseconds>(z - a).count()));
    }
    std::sort(ns.begin(), ns.end());
    const double p50 = ns[ns.size() / 2];
    const double p99 = ns[size_t(0.99 * double(ns.size() - 1))];
    std::printf("  lookup (%s): p50=%.1f ns, p99=%.1f ns (%d steps)\n", label, p50, p99, scratch.steps_taken);
  };
  if (has_single_cell) {
    plan::PickScratch scratch;
    table->init_scratch(scratch);
    g_allocs = 0;
    const auto p = plan::pick_offload_plan(*table, key_single_example, scratch);
    check(p.plan != nullptr && g_allocs == 0, "real-scale 1-survivor lookup allocates zero");
    bench_lookup(key_single_example, 10000, "1-survivor");
  }
  if (has_multi_cell) {
    bench_lookup(key_multi_example, 1000, "multi-survivor");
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

}  // namespace

int main() {
  decode_never_moves();
  long_prompt_moves_iff_saving_beats_trip();
  lookup_is_zero_alloc_bounded();
  unmeasured_refuses_naming_scope();
  fused_isolation_and_attention_work();
  fused_attention_prices_differently();
  monotonicity_property_test();
  section5_counterexample_k_closure();
  refusals_never_clamp_or_fallback();
  graph_capture_paid_once_and_single_sample_refuses();
  custom_chooser_name_recorded();
  start_and_end_residency_inputs();
  real_scale_timing();
  return flyx::test::finish("plan_table_test");
}
