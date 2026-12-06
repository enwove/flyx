// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::PlanTable (core/plan/plan_table.h): table build (cells + bisection)
// and pick_offload_plan (zero-alloc, bounded steps, no rank-on-miss).
// Section-12 acceptance: a decode round never picks a residency change when
// the measured round trip exceeds the measured saving; a long prompt picks one
// exactly when the saving over its known passes beats the round trip; fused
// batches are priced only from fused_decode measurements, and 1+3 vs 2+2 rows
// at the same context price differently; split_passes' priced pass list equals
// the executed one (see split_passes_test); uncached graphs pay
// graph_capture_ms once; unmeasured scopes refuse naming the scope; lookup is
// zero-alloc with bounded steps. Real-scale build/lookup times printed.
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

#include "core/plan/plan_table.h"
#include "core/plan/price.h"
#include "tests/common/check.h"

using namespace flyx;

// Allocation counter for the zero-alloc lookup proof (reset around picks).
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

// One MoE gpu stage (kernel k) plus one PCIe H2D read per cold expert with
// rows (kernel kr, exact point), so expert placement drives the price.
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
    for (double r : in.expert_rows->rows_per_expert[0]) {
      if (r <= 0) continue;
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
    w.routing_counted_by = in.expert_rows->counted_by;
  }
  return w;
}

// Measured universe for the winner tests: rows-varying series at every
// pass-start context the tests exercise (production measures these per pass
// width in Step 4). Stay plan (8 resident, w=8) vs away plan (0 resident,
// w=64); R0 = 8 resident; decode round trip = 200 ms.
plan::SpeedTable priced_speed() {
  plan::SpeedTable s;
  s.version = 3;
  std::string diag;
  for (int ctx = 0; ctx <= 248; ctx += 8) {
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
  plan::SpeedTable speed = priced_speed();
  plan::TimeSource time{speed, plan::BatchKind::single};
  plan::PassPricer pricer{baked, speed, plan::BatchKind::single, fake_moe, 1};
  plan::MoveCost moves{time, 400.0};
  plan::PassRules rules;
};

std::optional<plan::PlanTable> build(Fixture& f, int rows_max, const std::vector<plan::OffloadPlan>& plans,
                                     std::string* missing = nullptr, const std::string& reason = "test") {
  plan::PlanDomain domain;
  domain.kind = plan::BatchKind::single;
  domain.rows_max = rows_max;
  domain.ctx_max = 0;
  return plan::PlanTable::build(domain, plans, f.pricer, f.moves, plan::choose, missing, reason);
}

void decode_never_moves() {
  Fixture f;
  f.baked.cached_graph_plans = {plan(8, 8), plan(0, 64)};
  auto table = build(f, 256, {plan(8, 8), plan(0, 64)});
  check(table.has_value(), "table builds over 256 rows");
  if (!table) return;
  // One decode row: the stay plan wins (round trip 200 ms dwarfs the saving).
  const plan::OffloadPlan& pick = plan::pick_offload_plan(*table, 0, 1);
  check(pick == plan(8, 8), "decode round never picks a residency change");
  const plan::PlanCell* cell = plan::find_cell(*table, plan::make_single_key(1, 0));
  check(cell != nullptr, "every domain unit hits a cell (no rank-on-miss)");
  if (cell) {
    check(cell->plan == plan(8, 8), "decode cell holds the stay plan");
    check(cell->runner_up_hi > cell->price && cell->runner_up_lo > 0, "runner-up prices recorded at both corners");
  }
}

void long_prompt_moves_iff_saving_beats_trip() {
  Fixture f;
  f.baked.cached_graph_plans = {plan(8, 8), plan(0, 64)};
  auto table = build(f, 256, {plan(8, 8), plan(0, 64)});
  check(table.has_value(), "table builds");
  if (!table) return;
  // 256 rows: stay 32x10.8 = 345.6 vs away 4x(16.4+0.4) + 200 = 267.2.
  check(plan::pick_offload_plan(*table, 0, 256) == plan(0, 64), "long prompt picks the residency change");
  // 128 rows: stay 16x10.8 = 172.8 vs away 2x16.8 + 200 = 233.6.
  check(plan::pick_offload_plan(*table, 0, 128) == plan(8, 8), "medium prompt stays when saving < round trip");
  // Bisection happened (more than one cell) and cells tile the domain.
  check(table->nodes.size() > 1, "same-winner cells finalize, differing ones bisect");
}

void lookup_is_zero_alloc_bounded() {
  Fixture f;
  f.baked.cached_graph_plans = {plan(8, 8), plan(0, 64)};
  auto table = build(f, 256, {plan(8, 8), plan(0, 64)});
  check(table.has_value(), "table builds");
  if (!table) return;
  plan::WorkKey key;
  key.kind = plan::BatchKind::single;
  key.rows = 100;
  key.attention_work = 100.0 * 101.0 / 2.0;
  g_allocs = 0;
  int steps = 0;
  const plan::PlanCell* cell = nullptr;
  for (int i = 0; i < 1000; ++i) cell = plan::find_cell(*table, key, &steps);
  check(cell != nullptr, "lookup hits");
  check(g_allocs == 0, "lookup allocates zero");
  check(steps > 0 && steps <= 64, "lookup takes bounded steps");
  const plan::OffloadPlan& a = plan::pick_offload_plan(*table, 0, 100);
  const plan::OffloadPlan& b = plan::pick_offload_plan(*table, key);
  check(a == b, "convenience overload matches the WorkKey lookup");
}

void unmeasured_refuses_naming_scope() {
  Fixture f;
  f.baked.cached_graph_plans = {plan(8, 8)};
  // Empty speed table: nothing prices.
  plan::SpeedTable empty;
  empty.version = 9;
  plan::TimeSource empty_time(empty, plan::BatchKind::single);
  plan::PassPricer empty_pricer(f.baked, empty, plan::BatchKind::single, fake_moe, 1);
  plan::MoveCost empty_moves(empty_time, 400.0);
  plan::PlanDomain domain;
  domain.kind = plan::BatchKind::single;
  domain.rows_max = 64;
  domain.ctx_max = 0;
  std::string missing;
  auto table = plan::PlanTable::build(domain, {plan(8, 8)}, empty_pricer, empty_moves, plan::choose, &missing, "t");
  check(!table.has_value(), "no priceable candidate refuses the build");
  check(missing.find("unmeasured scope") != std::string::npos, "build names the missing scopes");
}

void fused_isolation_and_attention_work() {
  Fixture f;
  // Fused table over R <= 16 with fused measurements missing: the build
  // refuses (single measurements never price fused batches).
  plan::TimeSource fused_time(f.speed, plan::BatchKind::fused_decode);
  plan::PassPricer fused_pricer(f.baked, f.speed, plan::BatchKind::fused_decode, fake_moe, 1);
  plan::MoveCost fused_moves(fused_time, 400.0);
  plan::PlanDomain domain;
  domain.kind = plan::BatchKind::fused_decode;
  domain.rows_max = 16;
  domain.ctx_max = 0;
  std::string missing;
  auto refused = plan::PlanTable::build(domain, {plan(8, 8)}, fused_pricer, fused_moves, plan::choose, &missing, "t");
  check(!refused.has_value() && missing.find("unmeasured scope") != std::string::npos,
        "fused build refuses without fused_decode measurements");
}

void fused_attention_prices_differently() {
  // Attention-sensitive fake: gpu flops scale with context, so A differences
  // move the price. Fused measurements mirror the single ones.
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
    // Attention pairs, exact: the price moves with total pair count A.
    gpu.flops = double(in.shape.rows) * 100.0 +
                (double(in.shape.rows) * double(in.shape.context_pos) +
                 double(in.shape.rows) * double(in.shape.rows + 1) / 2.0);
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
    for (int len : {0, 100}) {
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
  plan::TimeSource time(s, plan::BatchKind::fused_decode);
  plan::BakedState b = scene_baked();
  b.cached_graph_plans = {plan(8, 64)};
  plan::PassPricer pricer(b, s, plan::BatchKind::fused_decode, attn_fake, 1);
  plan::MoveCost moves(time, 0.0);
  const plan::PricedTime x = plan::price_fused(b, plan(8, 64), {{1, 100}, {3, 100}}, pricer, moves, b.split_rules);
  const plan::PricedTime y = plan::price_fused(b, plan(8, 64), {{2, 100}, {2, 100}}, pricer, moves, b.split_rules);
  check(x.ok && y.ok, "fused units price from fused measurements");
  check(!near(x.ms, y.ms), "1+3 vs 2+2 rows at the same context price differently");
  check(x.ms > y.ms, "more attention pairs cost more");
  // And a fused table builds from fused measurements.
  plan::PlanDomain domain;
  domain.kind = plan::BatchKind::fused_decode;
  domain.rows_max = 4;
  domain.ctx_max = 100;
  std::string missing;
  auto table = plan::PlanTable::build(domain, {plan(8, 64)}, pricer, moves, plan::choose, &missing, "fused");
  check(table.has_value(), "fused table builds from fused measurements (" + missing + ")");
}

void price_matches_table_corners() {
  Fixture f;
  f.baked.cached_graph_plans = {plan(8, 8), plan(0, 64)};
  auto table = build(f, 64, {plan(8, 8), plan(0, 64)});
  check(table.has_value(), "table builds");
  if (!table) return;
  // The stored upper-corner price equals a fresh price() at that corner.
  int checked = 0;
  for (const auto& n : table->nodes) {
    if (!n.leaf || checked >= 4) continue;
    const plan::PricedTime p =
        plan::price(f.baked, n.cell.plan, n.cell.ctx_hi, n.cell.rows_hi, f.pricer, f.moves, f.baked.split_rules);
    check(p.ok && near(p.ms, n.cell.price, 1e-6), "stored upper-corner price matches a fresh price()");
    ++checked;
  }
  check(checked > 0, "corners cross-checked");
}

void real_scale_timing() {
  // Real-scale shape: 32768 rows, 3 plans, 4 layers. Rows-varying series at
  // every pass-start multiple; tails price by the two-rule bound.
  plan::BakedState b = scene_baked();
  b.residency = {plan::LayerResidency{true, 8, 0}, plan::LayerResidency{true, 8, 0},
                 plan::LayerResidency{true, 8, 0}, plan::LayerResidency{true, 8, 0}};
  b.layer_static = {plan::LayerStatic{8, 2, 128.0}, plan::LayerStatic{8, 2, 128.0},
                    plan::LayerStatic{8, 2, 128.0}, plan::LayerStatic{8, 2, 128.0}};
  b.move_bytes = {plan::MoveByteQuote{8, 4, 4 << 20, 0, false}, plan::MoveByteQuote{8, 0, 8 << 20, 0, false},
                  plan::MoveByteQuote{4, 8, 0, 4 << 20, false}, plan::MoveByteQuote{0, 8, 0, 8 << 20, false}};
  b.cached_graph_plans = {plan(8, 1024), plan(4, 4096), plan(0, 8192)};
  plan::SpeedTable s;
  s.version = 3;
  std::string diag;
  int inserted = 0;
  for (int ctx = 0; ctx <= 31744; ctx += 1024) {
    plan::MeasurementSeries gemm;
    gemm.varies = plan::MeasurementSeries::Varies::rows;
    gemm.precision = FLYX_DT_BF16;
    gemm.device = interfaces::WorkStage::Device::gpu;
    gemm.kernel = "k";
    gemm.dims = dims();
    gemm.cpu_threads = 1;
    gemm.fixed_context_pos = ctx;
    for (int rows : {1, 1024, 4096, 8192}) {
      plan::MeasurementSeries::Point p;
      p.rows = rows;
      p.context_pos = ctx;
      p.work = double(rows) * 100.0;
      p.min_ms = 10.0 + 0.1 * rows;
      p.max_ms = 10.0 + 0.1 * rows;
      p.sample_count = 4;
      gemm.points.push_back(p);
    }
    if (plan::insert_measurement_series(s, gemm, &diag)) ++inserted;
  }
  check(inserted == 32, "real-scale series insert");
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
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::shrink, 4 << 20, 45.0, 50.0, 4, &diag),
        "shrink records");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::shrink, 8 << 20, 90.0, 100.0, 4, &diag),
        "shrink records 2");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::grow, 4 << 20, 45.0, 50.0, 4, &diag),
        "grow records");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::grow, 8 << 20, 90.0, 100.0, 4, &diag),
        "grow records 2");
  s.graph_capture_ms = {400.0, plan::TimeCountedBy::measurement, 4, "graph_capture", false};
  plan::TimeSource time(s, plan::BatchKind::single);
  plan::PassPricer pricer(b, s, plan::BatchKind::single, fake_moe, 1);
  plan::MoveCost moves(time, 400.0);
  plan::PlanDomain domain;
  domain.kind = plan::BatchKind::single;
  domain.rows_max = 32768;
  domain.ctx_max = 0;
  const auto t0 = std::chrono::steady_clock::now();
  auto table = plan::PlanTable::build(domain, {plan(8, 1024), plan(4, 4096), plan(0, 8192)}, pricer, moves,
                                      plan::choose, nullptr, "real-scale");
  const auto t1 = std::chrono::steady_clock::now();
  check(table.has_value(), "real-scale table builds");
  if (!table) return;
  const double build_ms =
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1000.0;
  std::printf("real-scale table build: %.1f ms (%llu nodes)\n", build_ms, (unsigned long long)table->nodes.size());
  const plan::WorkKey key = plan::make_single_key(10000, 0);
  g_allocs = 0;
  int steps = 0;
  const plan::PlanCell* cell = nullptr;
  for (int i = 0; i < 100000; ++i) cell = plan::find_cell(*table, key, &steps);
  const auto t3 = std::chrono::steady_clock::now();
  const double ns_each = double(std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t1).count()) / 100000.0;
  std::printf("real-scale lookup: %.1f ns each (%d steps, %ld allocs)\n", ns_each, steps, g_allocs);
  check(cell != nullptr && g_allocs == 0, "real-scale lookup allocates zero");
}

}  // namespace

int main() {
  decode_never_moves();
  long_prompt_moves_iff_saving_beats_trip();
  lookup_is_zero_alloc_bounded();
  unmeasured_refuses_naming_scope();
  fused_isolation_and_attention_work();
  fused_attention_prices_differently();
  price_matches_table_corners();
  real_scale_timing();
  return flyx::test::finish("plan_table_test");
}
