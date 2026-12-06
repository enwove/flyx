// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::price (core/plan/price.h): price(P, c, r) = move(R0 -> P) + sum over
// passes + move(P -> R0). A decode round saves milliseconds while a residency
// round trip costs hundreds of milliseconds, so R0 wins on its own; the
// composition here is exact, and the table test (Commit 5) asserts the winner.
#include <cmath>
#include <optional>
#include <string>

#include "core/plan/price.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

bool near(double a, double b, double eps = 1e-9) { return std::fabs(a - b) <= eps; }

interfaces::LayerDims dims() {
  interfaces::LayerDims d;
  d.hidden = 512;
  d.inter = 1024;
  d.n_heads = 8;
  d.n_kv = 2;
  d.head_dim = 64;
  return d;
}

// One dense GPU stage per layer (kernel fake_gemm, exact point per row count).
std::optional<interfaces::LayerWork> fake(int layer, const interfaces::LayerWorkInput& in) {
  (void)layer;
  interfaces::LayerWork w;
  w.rows = in.shape.rows;
  w.context_pos = in.shape.context_pos;
  interfaces::WorkStage gpu;
  gpu.stage_id = "dense_gpu";
  gpu.device = interfaces::WorkStage::Device::gpu;
  gpu.precision = FLYX_DT_BF16;
  gpu.kernel = "fake_gemm";
  gpu.flops = double(in.shape.rows) * 1000.0;
  gpu.dims = dims();
  w.stages.push_back(gpu);
  return w;
}

plan::SpeedTable priced_speed() {
  plan::SpeedTable s;
  s.version = 7;
  std::string diag;
  plan::MeasurementSeries gemm;
  gemm.varies = plan::MeasurementSeries::Varies::rows;
  gemm.precision = FLYX_DT_BF16;
  gemm.device = interfaces::WorkStage::Device::gpu;
  gemm.kernel = "fake_gemm";
  gemm.dims = dims();
  gemm.cpu_threads = 1;
  gemm.fixed_context_pos = 0;
  for (int rows = 1; rows <= 64; rows *= 2) {
    plan::MeasurementSeries::Point p;
    p.rows = rows;
    p.context_pos = 0;
    p.work = double(rows) * 1000.0;
    p.min_ms = 0.1 * rows;
    p.max_ms = 0.1 * rows;
    p.sample_count = 4;
    gemm.points.push_back(p);
  }
  check(plan::insert_measurement_series(s, gemm, &diag), "gemm series inserts");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::shrink, 1 << 20, 90.0, 100.0, 4, &diag),
        "shrink residency records");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::shrink, 4 << 20, 360.0, 400.0, 4, &diag),
        "shrink residency second point records");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::grow, 1 << 20, 90.0, 100.0, 4, &diag),
        "grow residency records");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::grow, 4 << 20, 360.0, 400.0, 4, &diag),
        "grow residency second point records");
  s.graph_capture_ms = {400.0, plan::TimeCountedBy::measurement, 4, "graph_capture", false};
  return s;
}

struct Fixture {
  explicit Fixture(plan::BakedState b)
      : baked(std::move(b)), speed(priced_speed()), time(speed, plan::BatchKind::single),
        pricer(baked, speed, plan::BatchKind::single, fake, 1), moves(time, 400.0) {}
  plan::BakedState baked;
  plan::SpeedTable speed;
  plan::TimeSource time;
  plan::PassPricer pricer;
  plan::MoveCost moves;
  plan::PassRules rules;
};

plan::BakedState dense_baked() {
  plan::BakedState b;
  b.residency = {plan::LayerResidency{true, 8, 0}};
  b.layer_static = {plan::LayerStatic{0, 0, 128.0}};
  b.cpu_threads = 1;
  return b;
}

plan::OffloadPlan plan(int experts, int width) {
  plan::OffloadPlan p;
  p.experts_per_layer = experts;
  p.rows_per_pass = width;
  return p;
}

void decode_round_stays() {
  plan::BakedState b = dense_baked();
  b.cached_graph_plans = {plan(8, 64)};
  Fixture f(std::move(b));
  // One decode row at context 0: exactly the stay plan's one pass, no moves.
  const plan::PricedTime p = plan::price(f.baked, plan(8, 64), 0, 1, f.pricer, f.moves, f.rules);
  check(p.ok && near(p.ms, 0.1), "decode round on R0 prices exactly its pass");
  check(p.proven, "measured composition proves");
}

void round_trip_composition() {
  plan::BakedState b = dense_baked();
  b.move_bytes = {plan::MoveByteQuote{8, 4, 1 << 20, 0, false},
                  plan::MoveByteQuote{4, 8, 0, 1 << 20, false}};
  b.cached_graph_plans = {plan(8, 64), plan(4, 64)};
  Fixture f(std::move(b));
  // Away plan, 2 rows in one pass: shrink 100 + pass 0.2 + grow 100.
  const plan::PricedTime p = plan::price(f.baked, plan(4, 64), 0, 2, f.pricer, f.moves, f.rules);
  check(p.ok && near(p.ms, 200.2), "away price is move out plus passes plus move back");
  // Stay plan: zero moves.
  const plan::PricedTime s = plan::price(f.baked, plan(8, 64), 0, 2, f.pricer, f.moves, f.rules);
  check(s.ok && near(s.ms, 0.2), "stay plan pays no moves");
  check(p.ms > s.ms, "a 2-row unit never pays a 200 ms round trip");
  // Unquoted pair refuses naming it.
  const plan::PricedTime m = plan::price(f.baked, plan(2, 64), 0, 2, f.pricer, f.moves, f.rules);
  check(!m.ok && m.missing.find("8->2") != std::string::npos, "unquoted move refuses naming the pair");
  // Degenerate units refuse.
  check(!plan::price(f.baked, plan(8, 64), 0, 0, f.pricer, f.moves, f.rules).ok, "zero rows refuse");
}

}  // namespace

int main() {
  decode_round_stays();
  round_trip_composition();
  return flyx::test::finish("price_test");
}
