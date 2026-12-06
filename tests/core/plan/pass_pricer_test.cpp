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

void streaming_matches_full_dag_across_pass_counts() {
  // Exact 2-layer multi-pass equivalence probe across 16, 17, 32, and 64 passes
  // for BOTH pass_by_pass and layer_by_layer (including cross-pass KV write-back,
  // weight streaming with buffer_count = 1 and 2, and explicit shared_ram_bytes_per_ms).
  // Streaming MUST match the full unwindowed DAG makespan within 1e-9 (zero
  // model discontinuity at pass 16 vs pass 17!).
  interfaces::LayerDims ld = dims();

  auto run_probe = [&](bool with_shared_ram, int buf_count, interfaces::PrefillOrder order, int n_passes) {
    plan::BakedState b;
    b.residency = {plan::LayerResidency{false, 0, 0}, plan::LayerResidency{false, 0, 0}};
    b.layer_static = {plan::LayerStatic{0, 0, 1024.0, 0, /*write_kv_to_host=*/true, false, false, 4e6},
                      plan::LayerStatic{0, 0, 1024.0, 0, /*write_kv_to_host=*/true, false, false, 4e6}};
    b.cpu_threads = 1;

    plan::SpeedTable sp;
    sp.version = 1;
    std::string diag;
    for (int ctx = 0; ctx <= n_passes * 4; ++ctx) {
      plan::MeasurementSeries s;
      s.varies = plan::MeasurementSeries::Varies::rows;
      s.precision = FLYX_DT_BF16;
      s.device = interfaces::WorkStage::Device::gpu;
      s.kernel = "k_stream_gpu";
      s.dims = ld;
      s.cpu_threads = 1;
      s.fixed_context_pos = ctx;
      for (int r : {1, 4}) {
        s.points.push_back(plan::MeasurementSeries::Point{r, ctx, ctx, double(r) * 100.0, 1.0, 1.0, 4, 0});
      }
      check(plan::insert_measurement_series(sp, s, &diag), "stream probe gpu series inserts");
    }
    {
      plan::MeasurementSeries h2d;
      h2d.varies = plan::MeasurementSeries::Varies::bytes;
      h2d.device = interfaces::WorkStage::Device::pcie_h2d;
      h2d.host_memory_class = plan::HostMemoryClass::pinned;
      h2d.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 4e6, 1.0, 1.0, 4, 4e6});  // 1.0 ms upload
      check(plan::insert_measurement_series(sp, h2d, &diag), "stream probe h2d series inserts");
    }
    {
      plan::MeasurementSeries d2h;
      d2h.varies = plan::MeasurementSeries::Varies::bytes;
      d2h.device = interfaces::WorkStage::Device::pcie_d2h;
      d2h.host_memory_class = plan::HostMemoryClass::pinned;
      d2h.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 1024.0, 1.0, 1.0, 4, 1024.0});  // 1.0 ms kv wb
      check(plan::insert_measurement_series(sp, d2h, &diag), "stream probe d2h series inserts");
    }
    if (with_shared_ram) {
      sp.shared_ram_bytes_per_ms = {1e9, plan::TimeCountedBy::measurement, 4, "ram", false};
    }
    sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
    sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};

    auto layer_fn = [ld](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork lw;
      lw.layer_index = layer;
      lw.rows = in.shape.rows;
      lw.context_pos = in.shape.context_pos;

      interfaces::WorkStage up;
      up.stage_id = "upload";
      up.device = interfaces::WorkStage::Device::pcie_h2d;
      up.precision = FLYX_DT_BF16;
      up.bytes = in.placement.weight_upload_bytes.value_or(0.0);
      up.pinned_host = true;
      up.waits_for_weight_buffer = true;
      up.is_weight_upload_group = true;
      up.dims = ld;
      lw.stages.push_back(up);

      interfaces::WorkStage g;
      g.stage_id = "gpu";
      g.device = interfaces::WorkStage::Device::gpu;
      g.precision = FLYX_DT_BF16;
      g.kernel = "k_stream_gpu";
      g.flops = double(in.shape.rows) * 100.0;
      g.waits_for_prev_layer_gpu = true;
      g.reads_prior_pass_kv = true;
      g.releases_weight_buffer = true;
      g.depends_on.push_back(0);
      g.dims = ld;
      lw.stages.push_back(g);

      interfaces::WorkStage wb;
      wb.stage_id = "kv_wb";
      wb.device = interfaces::WorkStage::Device::pcie_d2h;
      wb.precision = FLYX_DT_BF16;
      wb.bytes = 1024.0;
      wb.pinned_host = true;
      wb.writes_kv_for_next_pass = true;
      wb.depends_on.push_back(1);
      wb.dims = ld;
      lw.stages.push_back(wb);
      return lw;
    };

    plan::OffloadPlan p = plan(0, 1);
    p.order = order;
    std::vector<plan::PassShape> passes;
    passes.reserve(size_t(n_passes));
    for (int i = 0; i < n_passes; ++i) passes.push_back(plan::PassShape{i, 1});

    plan::PassPricer pricer(b, sp, plan::BatchKind::single, layer_fn, buf_count);
    const plan::PricedTime streamed = pricer.passes_time(p, passes);

    // Build full unwindowed DAG directly and price via price_chunks for ground truth.
    std::vector<std::vector<interfaces::LayerWork>> all_work;
    check(pricer.build_passes_work(p, passes, nullptr, all_work), "full DAG passes work builds");
    std::vector<plan::ChunkView> chunks;
    chunks.reserve(passes.size());
    for (size_t pi = 0; pi < passes.size(); ++pi) {
      chunks.push_back(plan::ChunkView{passes[pi].context_pos, passes[pi].context_pos + passes[pi].rows,
                                       passes[pi].rows, &all_work[pi], int(pi)});
    }
    const auto idx = plan::build_measurement_series_index(sp);
    plan::TimeSource ts(sp, plan::BatchKind::single);
    const plan::PhasePrice full_dag =
        plan::price_chunks(chunks, p, buf_count, sp, idx, nullptr, plan::WorkPhase::prefill, "u", "u", 1, nullptr, &ts);
    check(streamed.ok && full_dag.ok && std::fabs(streamed.ms - full_dag.ms) <= 1e-9,
          "streaming matches full unwindowed DAG exactly (passes=" + std::to_string(n_passes) + ", order=" +
              (order == interfaces::PrefillOrder::layer_by_layer ? "lbl" : "pbp") + ", bufs=" +
              std::to_string(buf_count) + ", ram=" + (with_shared_ram ? "shared_bw" : "serial") + ", streamed=" +
              std::to_string(streamed.ms) + ", full=" + std::to_string(full_dag.ms) + ")");
  };

  for (int n_passes : {16, 17, 32, 64}) {
    for (auto order : {interfaces::PrefillOrder::pass_by_pass, interfaces::PrefillOrder::layer_by_layer}) {
      for (int bufs : {1, 2}) {
        run_probe(/*with_shared_ram=*/false, bufs, order, n_passes);
        run_probe(/*with_shared_ram=*/true, bufs, order, n_passes);
      }
    }
  }
}

void streaming_bounded_ram_intervals_and_unrelated_measured_block() {
  // Exact 2-layer layer_by_layer shared-RAM workload at 17, 300, and 600 passes:
  // 1. Retained shared-RAM active intervals stay strictly O(n_layers) (<= 8, NOT 36/601/1201)
  //    with ZERO vector reallocations of ram_used!
  // 2. Makespan matches full unwindowed DAG at 17 passes and scales linearly at 300 & 600 passes.
  // 3. An unrelated measured_block_ms entry in SpeedTable does NOT disable streaming or refuse
  //    the 17-pass candidate (exact makespan == 36.0 ms!), while a genuinely matching multi-pass
  //    measured_block_ms entry applies cleanly at <= 16 passes and refuses by name at 17 passes.
  interfaces::LayerDims ld = dims();

  plan::BakedState b;
  b.residency = {plan::LayerResidency{false, 0, 0}, plan::LayerResidency{false, 0, 0}};
  b.layer_static = {plan::LayerStatic{0, 0, 1024.0, 0, /*write_kv_to_host=*/true, false, false, 4e6},
                    plan::LayerStatic{0, 0, 1024.0, 0, /*write_kv_to_host=*/true, false, false, 4e6}};
  b.cpu_threads = 1;

  plan::SpeedTable sp;
  sp.version = 1;
  std::string diag;
  for (int ctx = 0; ctx <= 604; ++ctx) {
    plan::MeasurementSeries s;
    s.varies = plan::MeasurementSeries::Varies::rows;
    s.precision = FLYX_DT_BF16;
    s.device = interfaces::WorkStage::Device::gpu;
    s.kernel = "k_stream_gpu";
    s.dims = ld;
    s.cpu_threads = 1;
    s.fixed_context_pos = ctx;
    for (int r : {1, 4}) {
      s.points.push_back(plan::MeasurementSeries::Point{r, ctx, ctx, double(r) * 100.0, 1.0, 1.0, 4, 0});
    }
    check(plan::insert_measurement_series(sp, s, &diag), "bounded-ram gpu series inserts");
  }
  {
    plan::MeasurementSeries h2d;
    h2d.varies = plan::MeasurementSeries::Varies::bytes;
    h2d.device = interfaces::WorkStage::Device::pcie_h2d;
    h2d.host_memory_class = plan::HostMemoryClass::pinned;
    h2d.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 4e6, 1.0, 1.0, 4, 4e6});
    check(plan::insert_measurement_series(sp, h2d, &diag), "bounded-ram h2d inserts");
  }
  {
    plan::MeasurementSeries d2h;
    d2h.varies = plan::MeasurementSeries::Varies::bytes;
    d2h.device = interfaces::WorkStage::Device::pcie_d2h;
    d2h.host_memory_class = plan::HostMemoryClass::pinned;
    d2h.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 1024.0, 1.0, 1.0, 4, 1024.0});
    check(plan::insert_measurement_series(sp, d2h, &diag), "bounded-ram d2h inserts");
  }
  sp.shared_ram_bytes_per_ms = {1e9, plan::TimeCountedBy::measurement, 4, "ram", false};
  sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
  sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};

  auto layer_fn = [ld](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork lw;
    lw.layer_index = layer;
    lw.rows = in.shape.rows;
    lw.context_pos = in.shape.context_pos;

    interfaces::WorkStage up;
    up.stage_id = "upload";
    up.device = interfaces::WorkStage::Device::pcie_h2d;
    up.precision = FLYX_DT_BF16;
    up.bytes = in.placement.weight_upload_bytes.value_or(0.0);
    up.pinned_host = true;
    up.waits_for_weight_buffer = true;
    up.is_weight_upload_group = true;
    up.dims = ld;
    lw.stages.push_back(up);

    interfaces::WorkStage g;
    g.stage_id = "gpu";
    g.device = interfaces::WorkStage::Device::gpu;
    g.precision = FLYX_DT_BF16;
    g.kernel = "k_stream_gpu";
    g.flops = double(in.shape.rows) * 100.0;
    g.waits_for_prev_layer_gpu = true;
    g.reads_prior_pass_kv = true;
    g.releases_weight_buffer = true;
    g.depends_on.push_back(0);
    g.dims = ld;
    lw.stages.push_back(g);

    interfaces::WorkStage wb;
    wb.stage_id = "kv_wb";
    wb.device = interfaces::WorkStage::Device::pcie_d2h;
    wb.precision = FLYX_DT_BF16;
    wb.bytes = 1024.0;
    wb.pinned_host = true;
    wb.writes_kv_for_next_pass = true;
    wb.depends_on.push_back(1);
    wb.dims = ld;
    lw.stages.push_back(wb);
    return lw;
  };

  plan::OffloadPlan p = plan(0, 1);
  p.order = interfaces::PrefillOrder::layer_by_layer;

  plan::PassPricer pricer(b, sp, plan::BatchKind::single, layer_fn, /*buffer_count=*/2);
  plan::PassPricerScratch sc;
  sc.reserve(1, 2, 0, 8, 2);
  const size_t cap_before = sc.schedule.ram_used.capacity();
  double ms_17 = 0, ms_300 = 0, ms_600 = 0;
  size_t retained_17 = 0, retained_300 = 0, retained_600 = 0;

  for (int n_passes : {17, 300, 600}) {
    std::vector<plan::PassShape> passes;
    passes.reserve(size_t(n_passes));
    for (int i = 0; i < n_passes; ++i) passes.push_back(plan::PassShape{i, 1});

    const plan::PricedTime streamed = pricer.passes_time(p, passes, nullptr, nullptr, &sc);
    const size_t retained = sc.schedule.ram_used.size();
    check(streamed.ok, "lbl shared-RAM streaming succeeds at " + std::to_string(n_passes) + " passes");
    check(retained <= 8,
          "lbl shared-RAM retained intervals strictly bounded (<=8) at " + std::to_string(n_passes) +
              " passes (retained=" + std::to_string(retained) + ")");
    check(sc.schedule.ram_used.capacity() == cap_before,
          "lbl shared-RAM ram_used undergoes zero reallocations at " + std::to_string(n_passes) + " passes");
    if (n_passes == 17) {
      ms_17 = streamed.ms;
      retained_17 = retained;
      // Exact full-DAG cross-check at 17 passes.
      std::vector<std::vector<interfaces::LayerWork>> all_work;
      check(pricer.build_passes_work(p, passes, nullptr, all_work), "17-pass full DAG builds");
      std::vector<plan::ChunkView> chunks;
      for (size_t pi = 0; pi < passes.size(); ++pi) {
        chunks.push_back(plan::ChunkView{passes[pi].context_pos, passes[pi].context_pos + passes[pi].rows,
                                         passes[pi].rows, &all_work[pi], int(pi)});
      }
      const auto idx = plan::build_measurement_series_index(sp);
      plan::TimeSource ts(sp, plan::BatchKind::single);
      const plan::PhasePrice full =
          plan::price_chunks(chunks, p, 2, sp, idx, nullptr, plan::WorkPhase::prefill, "u", "u", 1, nullptr, &ts);
      check(full.ok && std::fabs(streamed.ms - full.ms) <= 1e-9,
            "17-pass lbl shared-RAM matches full DAG (" + std::to_string(streamed.ms) + " vs " +
                std::to_string(full.ms) + ")");
    } else if (n_passes == 300) {
      ms_300 = streamed.ms;
      retained_300 = retained;
    } else if (n_passes == 600) {
      ms_600 = streamed.ms;
      retained_600 = retained;
    }
  }
  // Exact linear scaling: 1.0 ms upload startup + 2.0 ms/pass + 1.0 ms final kv_wb => 2 + 2*N ms.
  check(std::fabs(ms_17 - 36.0) <= 1e-9 && std::fabs(ms_300 - 602.0) <= 1e-9 && std::fabs(ms_600 - 1202.0) <= 1e-9,
        "lbl shared-RAM makespan exact across 17/300/600 passes (" + std::to_string(ms_17) + "/" +
            std::to_string(ms_300) + "/" + std::to_string(ms_600) + ")");
  std::printf("lbl shared-RAM retained intervals: 17p=%zu, 300p=%zu, 600p=%zu (ram_used cap=%zu)\n",
              retained_17, retained_300, retained_600, cap_before);

  // Unrelated measured_block_ms entry in SpeedTable MUST NOT disable StreamingSchedule or refuse 17-pass candidate!
  {
    plan::SpeedTable sp_unrel = sp;
    plan::MeasuredStageSample unrelated;
    unrelated.batch = plan::BatchKind::single;
    unrelated.phase = plan::WorkPhase::prefill;
    unrelated.placement_id = "E999/R512/passes/cpu";  // unrelated placement!
    unrelated.timing_boundary = "layer_block";
    unrelated.kernel = "other_kernel";
    unrelated.layer_index = 0;
    unrelated.cpu_threads = 1;
    unrelated.min_rows = 1;
    unrelated.max_rows = 1;
    unrelated.min_context_pos = 0;
    unrelated.max_context_pos = 1;
    unrelated.covered_stages = {"gpu", "kv_wb"};
    unrelated.covered_devices = {interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::pcie_d2h};
    unrelated.covered_kernels = {"other_kernel", "other_kernel"};
    unrelated.min_ms = 5.0;
    unrelated.max_ms = 5.0;
    unrelated.sample_count = 4;
    sp_unrel.measured_block_ms.push_back(unrelated);

    // Also add an entry with the SAME placement_id & scope, but non-matching covered_stages!
    plan::MeasuredStageSample wrong_stages = unrelated;
    wrong_stages.placement_id = plan::make_placement_id(p);
    wrong_stages.covered_stages = {"nonexistent_a", "nonexistent_b"};
    sp_unrel.measured_block_ms.push_back(wrong_stages);

    plan::PassPricer pricer_unrel(b, sp_unrel, plan::BatchKind::single, layer_fn, 2);
    std::vector<plan::PassShape> passes17;
    for (int i = 0; i < 17; ++i) passes17.push_back(plan::PassShape{i, 1});
    const plan::PricedTime t = pricer_unrel.passes_time(p, passes17);
    check(t.ok && std::fabs(t.ms - 36.0) <= 1e-9,
          "17-pass candidate with unrelated measured_block_ms succeeds via StreamingSchedule at exact 36 ms (ok=" +
              std::string(t.ok ? "true" : "false") + ", ms=" + std::to_string(t.ms) + ", err=" + t.missing + ")");
  }

  // Genuinely matching whole-pass measured_block_ms entry: applies cleanly at <= 16 passes, refuses by name at 17 passes!
  {
    plan::SpeedTable sp_match = sp;
    plan::MeasuredStageSample matching_layer;
    matching_layer.batch = plan::BatchKind::single;
    matching_layer.phase = plan::WorkPhase::prefill;
    matching_layer.placement_id = plan::make_placement_id(p);
    matching_layer.timing_boundary = "layer0_gpu_kv";
    matching_layer.kernel = "k_stream_gpu";
    matching_layer.device = interfaces::WorkStage::Device::gpu;
    matching_layer.layer_index = 0;
    matching_layer.cpu_threads = 1;
    matching_layer.min_rows = 1;
    matching_layer.max_rows = 1;
    matching_layer.min_context_pos = 0;
    matching_layer.max_context_pos = 1;
    matching_layer.covered_stages = {"gpu", "kv_wb"};
    matching_layer.covered_devices = {interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::pcie_d2h};
    matching_layer.covered_kernels = {"k_stream_gpu", ""};
    matching_layer.min_ms = 2.5;
    matching_layer.max_ms = 2.5;
    matching_layer.sample_count = 4;
    // Empty covered_kernels uses device-only matching when stage kernel is empty (kv_wb is pcie_d2h).
    matching_layer.covered_kernels.clear();
    sp_match.measured_block_ms.push_back(matching_layer);

    plan::PassPricer pricer_match(b, sp_match, plan::BatchKind::single, layer_fn, 2);
    std::vector<plan::PassShape> passes4;
    for (int i = 0; i < 4; ++i) passes4.push_back(plan::PassShape{i, 1});
    const plan::PricedTime t4 = pricer_match.passes_time(p, passes4);
    check(t4.ok, "matching measured_block_ms applies cleanly at <= 16 passes (" + t4.missing + ")");

    std::vector<plan::PassShape> passes17;
    for (int i = 0; i < 17; ++i) passes17.push_back(plan::PassShape{i, 1});
    const plan::PricedTime t17 = pricer_match.passes_time(p, passes17);
    check(!t17.ok && t17.missing.find("layer0_gpu_kv") != std::string::npos,
          "genuinely matching measured_block_ms on 17 passes refuses explicitly by block name (" + t17.missing + ")");
  }
}

}  // namespace

int main() {
  dense_pass_prices();
  expert_bound_flows_into_price();
  buffer_and_order();
  hot_resident_and_l2_overlay();
  streaming_matches_full_dag_across_pass_counts();
  streaming_bounded_ram_intervals_and_unrelated_measured_block();
  return flyx::test::finish("pass_pricer_test");
}
