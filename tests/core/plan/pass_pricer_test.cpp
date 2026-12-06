// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::PassPricer (core/plan/pass_pricer.h): one pass's price from measurement
// only. Layer inputs from the plan, expert rows from the section-6 bound,
// stages scheduled by dependencies, times from the L1 series. Unmeasured
// refuses naming the exact scope.
#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "core/plan/pass_pricer.h"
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

// Fake model: one dense GPU stage per layer (kernel fake_gemm, FLOPs scale with
// rows), plus, where the input carries cold expert rows, one PCIe H2D stage
// per cold expert's weight read (bytes scale with touched experts, proving the
// section-6 bound flows into the price).
std::optional<interfaces::LayerWork> fake_dense(int layer, const interfaces::LayerWorkInput& in) {
  (void)layer;
  interfaces::LayerWork w;
  w.layer_index = in.layer_index;
  w.rows = in.shape.rows;
  w.context_pos = in.shape.context_pos;
  interfaces::WorkStage gpu;
  gpu.stage_id = "dense_gpu";
  gpu.device = interfaces::WorkStage::Device::gpu;
  gpu.precision = FLYX_DT_BF16;
  gpu.kernel = "fake_gemm";
  gpu.bytes = 0;
  gpu.flops = double(in.shape.rows) * 1000.0;
  gpu.dims = dims();
  w.stages.push_back(gpu);
  if (in.expert_rows != nullptr && size_t(in.layer_index) < in.expert_rows->rows_per_expert.size()) {
    const auto& rows_vec = in.expert_rows->rows_per_expert[size_t(in.layer_index)];
    for (int e : in.placement.cold_expert_indices) {
      if (e >= 0 && size_t(e) < rows_vec.size() && rows_vec[size_t(e)] > 0) {
        interfaces::WorkStage read;
        read.stage_id = "moe_cold_read";
        read.device = interfaces::WorkStage::Device::pcie_h2d;
        read.precision = FLYX_DT_BF16;
        read.kernel = "fake_read";
        read.bytes = 1 << 20;
        read.flops = 0;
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

plan::SpeedTable priced_speed() {
  plan::SpeedTable s;
  s.version = 7;
  std::string diag;
  for (int ctx : {0, 2}) {
    plan::MeasurementSeries gemm;
    gemm.varies = plan::MeasurementSeries::Varies::rows;
    gemm.precision = FLYX_DT_BF16;
    gemm.device = interfaces::WorkStage::Device::gpu;
    gemm.kernel = "fake_gemm";
    gemm.dims = dims();
    gemm.cpu_threads = 8;
    gemm.fixed_context_pos = ctx;
    for (int rows : {1, 2, 4}) {
      plan::MeasurementSeries::Point p;
      p.rows = rows;
      p.context_pos = ctx;
      p.work = double(rows) * 1000.0;
      p.min_ms = 0.1 * rows;
      p.max_ms = 0.1 * rows;
      p.sample_count = 4;
      gemm.points.push_back(p);
    }
    check(plan::insert_measurement_series(s, gemm, &diag), "gemm series inserts");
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
  s.copy_start_ms = {0.005, plan::TimeCountedBy::measurement, 4, "copy_start", false};
  s.sync_ms = {0.005, plan::TimeCountedBy::measurement, 4, "sync", false};
  s.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "graph_capture", false};
  return s;
}

plan::BakedState baked(int experts, int top_k, int resident) {
  plan::BakedState b;
  b.residency = {plan::LayerResidency{true, resident, 0}};
  b.layer_static = {plan::LayerStatic{experts, top_k, 128.0}};
  b.memory_table_version = 3;
  b.speed_table_version = 7;
  b.cpu_threads = 8;
  return b;
}

plan::OffloadPlan plan(int experts, int width) {
  plan::OffloadPlan p;
  p.experts_per_layer = experts;
  p.rows_per_pass = width;
  return p;
}

void dense_pass_prices() {
  plan::BakedState b = baked(0, 0, 0);
  plan::PassPricer pricer(b, priced_speed(), plan::BatchKind::single, fake_dense, 1);
  // 2 rows at context 0: exact gemm point (2 * 1000 work -> 0.2 ms).
  const plan::PricedTime t = pricer.pass_time(plan(0, 64), plan::PassShape{0, 2});
  check(t.ok && near(t.ms, 0.2), "dense pass prices at the exact point");
  check(t.proven, "measured stages with bound routing prove");
  // 3 rows: between points 2000 and 4000 work: rule (b) 0.2*3000/2000 = 0.3
  // vs rule (a) cap 0.4 -> 0.3.
  const plan::PricedTime u = pricer.pass_time(plan(0, 64), plan::PassShape{0, 3});
  check(u.ok && near(u.ms, 0.3), "between points the tighter bound applies");
  // Unmeasured kernel refuses naming its scope.
  auto wrong_kernel = [](int layer, const interfaces::LayerWorkInput& in) {
    auto w = fake_dense(layer, in);
    if (w) w->stages[0].kernel = "never_measured";
    return w;
  };
  plan::PassPricer bad(b, priced_speed(), plan::BatchKind::single, wrong_kernel, 1);
  const plan::PricedTime m = bad.pass_time(plan(0, 64), plan::PassShape{0, 2});
  check(!m.ok && m.missing.find("never_measured") != std::string::npos,
        "unmeasured kernel refuses naming its scope");
  // No layer work refuses naming the layer.
  plan::PassPricer empty(b, priced_speed(), plan::BatchKind::single, plan::LayerWorkFn{}, 1);
  check(!empty.pass_time(plan(0, 64), plan::PassShape{0, 2}).ok, "no layer work refuses");
  // Degenerate shapes refuse.
  check(!pricer.pass_time(plan(0, 64), plan::PassShape{0, 0}).ok, "zero rows refuse");
}

void expert_bound_flows_into_price() {
  // 8 experts, top_k 2, 4 resident, 16 rows: physical D = min(4, 32) = 4 cold
  // reads; a measured concentrated point tightens to 1.
  plan::BakedState b = baked(8, 2, 4);
  plan::PassPricer pricer(b, priced_speed(), plan::BatchKind::single, fake_dense, 1);
  const plan::PricedTime wide = pricer.pass_time(plan(4, 64), plan::PassShape{0, 16});
  check(wide.ok, "MoE pass prices under the physical bound");
  // 4 cold reads at 1 MiB each (0.05 ms) + 16-row gemm (1.6 ms).
  check(near(wide.ms, 1.6 + 4 * 0.05), "physical bound reads all cold experts");
  check(wide.proven, "bound routing proves like measurement");
  pricer.record_expert_touch(0, 4, plan::ExpertTouchPoint{16, 0, 0.0, 1});
  const plan::PricedTime one_obs = pricer.pass_time(plan(4, 64), plan::PassShape{0, 16});
  check(one_obs.ok && near(one_obs.ms, wide.ms), "single-unit all-resident point never lowers cold reads");
  pricer.record_expert_touch(0, 4, plan::ExpertTouchPoint{16, 2.0, 8.0, 1});  // sample_count=2 mean: D=1, T=4
  const plan::PricedTime tight = pricer.pass_time(plan(4, 64), plan::PassShape{0, 16});
  check(tight.ok && near(tight.ms, 1.6 + 0.05), "measured >=2-unit mean drops untouched reads");
  check(tight.ms < wide.ms, "measured points tighten, never loosen");
}

void buffer_and_order() {
  plan::BakedState b = baked(0, 0, 0);
  // A stage that waits for a weight buffer refuses without a quoted pool.
  auto waiting = [](int layer, const interfaces::LayerWorkInput& in) {
    auto w = fake_dense(layer, in);
    if (w && !w->stages.empty()) w->stages[0].waits_for_weight_buffer = true;
    return w;
  };
  plan::PassPricer unquoted(b, priced_speed(), plan::BatchKind::single, waiting, std::nullopt);
  check(!unquoted.pass_time(plan(0, 64), plan::PassShape{0, 2}).ok, "buffer wait without a pool refuses");
  plan::PassPricer quoted(b, priced_speed(), plan::BatchKind::single, waiting, 2);
  check(quoted.pass_time(plan(0, 64), plan::PassShape{0, 2}).ok, "quoted pool prices buffer waits");
  // layer_by_layer order passes through to the schedule.
  plan::OffloadPlan p = plan(0, 64);
  p.order = interfaces::PrefillOrder::layer_by_layer;
  plan::PassPricer pricer(b, priced_speed(), plan::BatchKind::single, fake_dense, 1);
  check(pricer.pass_time(p, plan::PassShape{0, 2}).ok, "layer_by_layer order prices");
  // Invalid model work refuses with its error.
  auto invalid = [](int layer, const interfaces::LayerWorkInput& in) {
    (void)layer;
    (void)in;
    interfaces::LayerWork w;
    w.valid = false;
    w.error = "fake invalid";
    return std::optional<interfaces::LayerWork>(w);
  };
  plan::PassPricer bad(b, priced_speed(), plan::BatchKind::single, invalid, 1);
  const plan::PricedTime m = bad.pass_time(plan(0, 64), plan::PassShape{0, 2});
  check(!m.ok && m.missing.find("fake invalid") != std::string::npos, "invalid layer work refuses with its error");
  check(std::string(plan::PassPricer::implementation_name()) == "layer_work_plus_stage_schedule_plus_l1_bounds",
        "the table records which implementation built it");
}

void hot_resident_and_l2_overlay() {
  // Blocking #5a: fully resident MoE still populates hot resident expert rows.
  plan::BakedState b = baked(8, 2, 8);
  double hot_rows_seen = 0;
  bool upload_seen = false;
  bool write_kv_seen = false;
  b.layer_static[0].write_kv_to_host = true;
  b.residency[0].dense_on_device = false;
  b.layer_upload_quotes = {plan::LayerUploadQuote{8, 0, false, false, double(16 << 20), std::nullopt, std::nullopt}};
  auto inspect = [&](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    if (in.expert_rows && size_t(layer) < in.expert_rows->rows_per_expert.size()) {
      for (int e : in.placement.gpu_experts) {
        hot_rows_seen += in.expert_rows->rows_per_expert[size_t(layer)][size_t(e)];
      }
    }
    if (in.placement.stream_weights && in.placement.weight_upload_bytes.has_value() &&
        *in.placement.weight_upload_bytes == double(16 << 20)) {
      upload_seen = true;
    }
    if (in.placement.write_kv_to_host) write_kv_seen = true;
    interfaces::LayerWork w = *fake_dense(layer, in);
    if (in.placement.stream_weights && in.placement.weight_upload_bytes.has_value()) {
      interfaces::WorkStage up;
      up.stage_id = "upload_layer_weights";
      up.device = interfaces::WorkStage::Device::pcie_h2d;
      up.precision = FLYX_DT_BF16;
      up.kernel = "layer_upload";
      up.bytes = *in.placement.weight_upload_bytes;
      up.pinned_host = !in.placement.weight_pageable_host;
      up.dims = dims();
      up.is_weight_upload_group = true;
      w.stages[0].depends_on.push_back(1);
      w.stages.push_back(up);
    }
    return w;
  };
  plan::PassPricer pricer(b, priced_speed(), plan::BatchKind::single, inspect, 1);
  plan::OffloadPlan pass_by = plan(8, 2);
  pass_by.order = interfaces::PrefillOrder::pass_by_pass;
  plan::OffloadPlan lbl = plan(8, 2);
  lbl.order = interfaces::PrefillOrder::layer_by_layer;
  const std::vector<plan::PassShape> passes = {plan::PassShape{0, 2}, plan::PassShape{2, 2}};
  const plan::PricedTime tp = pricer.passes_time(pass_by, passes);
  check(tp.ok && hot_rows_seen > 0.0 && upload_seen && write_kv_seen,
        "Blocking #4/#5a: hot resident rows, L2 LayerUploadQuote, and write_kv_to_host wired");
  const plan::PricedTime tl = pricer.passes_time(lbl, passes);
  check(tl.ok && tl.ms < tp.ms,
        "Blocking #4: scheduling complete pass list amortizes weight upload under layer_by_layer");
}

}  // namespace

int main() {
  dense_pass_prices();
  expert_bound_flows_into_price();
  buffer_and_order();
  hot_resident_and_l2_overlay();
  return flyx::test::finish("pass_pricer_test");
}
