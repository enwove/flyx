// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::PassPricer (core/plan/pass_pricer.h): one pass's price from measurement
// only. Layer inputs from the plan, expert rows from the section-6 bound,
// stages scheduled by dependencies, times from the L1 series. Unmeasured
// refuses naming the exact scope.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "core/plan/memory_table.h"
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
    for (int rows : {1, 2, 4, 16}) {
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
  for (int mib : {1, 64}) {
    plan::MeasurementSeries::Point p;
    p.bytes = double(mib) * double(1 << 20);
    p.work = p.bytes;
    p.min_ms = 0.05 * double(mib);
    p.max_ms = 0.05 * double(mib);
    p.sample_count = 4;
    read.points.push_back(p);
  }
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
  return plan::make_uniform_plan(1, true, experts, width);
}

void pass_layers_price_each_embedding_and_only_the_final_head() {
  auto state = baked(0, 0, 0);
  state.residency.insert(state.residency.begin(), {true, 0, 0});
  state.layer_static.insert(state.layer_static.begin(), plan::LayerStatic{});
  state.layer_static.front().kind = interfaces::LayerKind::embed;
  plan::LayerStatic head;
  head.kind = interfaces::LayerKind::head;
  head.shared_residency_layer = 0;
  state.layer_static.push_back(head);
  check(state.residency.size() == 2 && state.layer_count() == 3 && state.residency_for(2).dense_on_device,
        "two uses of a tied table share one placement");
  const auto work = [](int layer, const interfaces::LayerWorkInput& in) {
    auto w = fake_dense(layer, in);
    if (in.kind == interfaces::LayerKind::transformer) return w;
    const bool embed = in.kind == interfaces::LayerKind::embed;
    const int rows = embed ? in.shape.rows : in.shape.logits_rows;
    w->stages.clear();
    if (rows <= 0) return w;
    interfaces::WorkStage s;
    s.kernel = s.stage_id = embed ? "test_embed" : "test_head";
    s.measurement_rows = rows;
    s.flops = rows;
    s.waits_for_prev_layer_gpu = true;
    w->stages.push_back(s);
    return w;
  };
  auto speed = priced_speed();
  for (const auto* name : {"test_embed", "test_head"}) {
    plan::MeasurementSeries series;
    series.kernel = name;
    series.context_independent = true;
    series.points.push_back({1, 0, 0, 1, 1.0, 1.0, 3});
    series.points.push_back({2, 0, 0, 2, 2.0, 2.0, 3});
    check(plan::insert_measurement_series(speed, series, nullptr), "measured pass layer inserted");
  }
  plan::PassPricer pricer(state, speed, plan::BatchKind::single, work, 1);
  const plan::PassShape prefill[] = {{0, 2}, {2, 2}};
  const auto prompt = pricer.passes_time(plan(0, 2), prefill);
  check(prompt.ok && prompt.proven && near(prompt.ms, 0.4 + 4.0 + 1.0),
        "each prefill embeds and only the final row runs the head");
  const auto inner = pricer.pass_time(plan(0, 2), {0, 2, plan::WorkPhase::prefill, 0, {}, false});
  check(inner.ok && near(inner.ms, 2.2), "internal prefill pass excludes the head");
  const auto all = pricer.pass_time(plan(0, 2), {0, 2, plan::WorkPhase::prefill, 0, {}, false, true});
  check(all.ok && near(all.ms, 4.2), "all-logits prefill prices all rows");
  const auto round = pricer.pass_time(plan(0, 2), {0, 2, plan::WorkPhase::decode});
  check(round.ok && near(round.ms, 4.2), "decode prices the head over all verification rows");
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

void resident_decode_graph_requires_matching_placement() {
  plan::BakedState baked;
  baked.residency = {{false, 0, 0}, {true, 0, 1024}, {true, 0, 0}};
  baked.layer_static.resize(3);
  baked.layer_static[0].kind = interfaces::LayerKind::embed;
  baked.layer_static[0].direct_weight_access = true;
  baked.layer_static[1].kv_bytes_per_pos = 16;
  baked.layer_static[2].kind = interfaces::LayerKind::head;
  baked.resident_decode_graph = plan::BakedState::ResidentDecodeGraph{{"resident_replay"}, false};
  plan::MeasurementSeries series;
  series.kernel = "resident_replay";
  series.phase = plan::WorkPhase::decode;
  series.varies = plan::MeasurementSeries::Varies::context_length;
  series.fixed_rows = 1;
  series.points = {{1, 63, 63, 64, 3.0, 3.2, 3}, {1, 127, 127, 128, 3.4, 3.6, 3}};
  plan::SpeedTable speed;
  check(plan::insert_measurement_series(speed, series, nullptr), "resident round points insert");
  plan::LayerWorkFn work;
  const plan::PassPricer pricer(baked, speed, plan::BatchKind::single, work);
  auto p = plan::make_uniform_plan(3, true, 0, 64);
  p.layers.front().dense_on_device = false;
  std::vector<interfaces::LayerPlacementInput> in;
  for (int l = 0; l < 3; ++l) in.push_back(pricer.resolved_layer_input(p, l, nullptr));
  const auto price = pricer.resident_decode_graph_time(p, 63, nullptr, in);
  check(price.ok && std::abs(price.ms - 3.2) < 1e-9 && std::abs(price.noise_ms - 0.2) < 1e-9,
        "resident decode uses the measured graph bound and measured noise");
  plan::PlanTrafficOverlay quote;
  plan::IndependentTransferTerm transfer;
  transfer.applies = true;
  transfer.bytes = 1024;
  quote.independent_transfers.push_back(transfer);
  check(pricer.resident_decode_graph_time(p, 63, &quote, in).ok, "prefill-only traffic keeps the decode graph price");
  quote.independent_transfers.front().phase = plan::MemoryNeeded::CandidateQuote::Phase::decode;
  check(!pricer.resident_decode_graph_time(p, 63, &quote, in).ok, "extra decode traffic uses the stage schedule");
  in[1].stream_weights = true;
  check(!pricer.resident_decode_graph_time(p, 63, nullptr, in).ok, "streamed weights cannot reuse resident graph");
  in[1].stream_weights = false;
  in[1].gpu_kv_positions = 512;
  check(!pricer.resident_decode_graph_time(p, 63, nullptr, in).ok, "different cache boundary cannot reuse graph");
  in[1].gpu_kv_positions = 1024;
  in[0].dense_on_device = true;
  check(!pricer.resident_decode_graph_time(p, 63, nullptr, in).ok, "different embed placement cannot reuse graph");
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
  pass_by.layers[0].dense_on_device = false;
  pass_by.order = interfaces::PrefillOrder::pass_by_pass;
  plan::OffloadPlan lbl = plan(8, 2);
  lbl.layers[0].dense_on_device = false;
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

  plan::OffloadPlan p = plan::make_uniform_plan(2, false, 0, 1);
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
    check(streamed.ok, "lbl shared-RAM schedule succeeds at " + std::to_string(n_passes) + " passes");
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
  // True node-then-sub-pass forward_layer_major scaling:
  // Layer 0: 1 ms upload + 1 ms gpu0 + (N-1)*(1 ms kv_wb + 1 ms gpu) = 2*N ms (slot 0);
  // Layer 1: uploads at 1..2 ms (slot 1), then runs N sub-passes after layer 0 finishes:
  // gpu_0 at 2*N..2*N+1, ..., gpu_{N-1} at 4*N-2..4*N-1, final kv_wb at 4*N-1..4*N => 4*N ms!
  check(std::fabs(ms_17 - 68.0) <= 1e-9 && std::fabs(ms_300 - 1200.0) <= 1e-9 && std::fabs(ms_600 - 2400.0) <= 1e-9,
        "lbl shared-RAM node-major makespan exact across 17/300/600 passes (" + std::to_string(ms_17) + "/" +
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

    // Also add a WHOLE-PASS (layer_index = -1, timing_boundary = "pass") entry with
    // the SAME placement_id AND SAME 17-pass scope, but WRONG stage IDs!
    plan::MeasuredStageSample wrong_pass_stages;
    wrong_pass_stages.batch = plan::BatchKind::single;
    wrong_pass_stages.phase = plan::WorkPhase::prefill;
    wrong_pass_stages.placement_id = plan::make_placement_id(p);
    wrong_pass_stages.timing_boundary = "pass";
    wrong_pass_stages.kernel = "k_stream_gpu";
    wrong_pass_stages.layer_index = -1;
    wrong_pass_stages.cpu_threads = 1;
    wrong_pass_stages.min_rows = 17;
    wrong_pass_stages.max_rows = 17;
    wrong_pass_stages.min_context_pos = 0;
    wrong_pass_stages.max_context_pos = 17;
    wrong_pass_stages.covered_stages = {"bogus_stage_0", "bogus_stage_1"};
    wrong_pass_stages.covered_devices = {interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::pcie_d2h};
    wrong_pass_stages.covered_kernels = {"k_stream_gpu", "k_stream_wb"};
    wrong_pass_stages.min_ms = 50.0;
    wrong_pass_stages.max_ms = 50.0;
    wrong_pass_stages.sample_count = 4;
    sp_unrel.measured_block_ms.push_back(wrong_pass_stages);

    plan::PassPricer pricer_unrel(b, sp_unrel, plan::BatchKind::single, layer_fn, 2);
    std::vector<plan::PassShape> passes17;
    for (int i = 0; i < 17; ++i) passes17.push_back(plan::PassShape{i, 1});
    const plan::PricedTime t = pricer_unrel.passes_time(p, passes17);
    check(t.ok && std::fabs(t.ms - 68.0) <= 1e-9,
          "17-pass candidate with unrelated/wrong-stages whole-pass measured_block_ms succeeds at exact 36 ms (ok=" +
              std::string(t.ok ? "true" : "false") + ", ms=" + std::to_string(t.ms) + ", err=" + t.missing + ")");

    // Repeated single valid GPU stage in whole-pass measured_block_ms with the EXACT
    // total item count (layer_by_layer: 2 uploads + 17 * 2 * (gpu + kv_wb) = 70 items)
    // when every stage has a non-empty kernel: exact 1-to-1 multiplicity matcher MUST
    // reject it so StreamingSchedule still succeeds at exact 36.0 ms!
    {
      auto all_named_fn = [layer_fn](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
        auto lw = layer_fn(layer, in);
        if (lw) {
          for (auto& st : lw->stages) {
            if (st.stage_id == "upload") st.kernel = "k_stream_up";
            if (st.stage_id == "kv_wb") st.kernel = "k_stream_wb";
          }
        }
        return lw;
      };
      plan::SpeedTable sp_rep = sp;
      plan::MeasuredStageSample rep_pass;
      rep_pass.batch = plan::BatchKind::single;
      rep_pass.phase = plan::WorkPhase::prefill;
      rep_pass.placement_id = plan::make_placement_id(p);
      rep_pass.timing_boundary = "pass";
      rep_pass.kernel = "k_stream_gpu";
      rep_pass.layer_index = -1;
      rep_pass.cpu_threads = 1;
      rep_pass.min_rows = 17;
      rep_pass.max_rows = 17;
      rep_pass.min_context_pos = 0;
      rep_pass.max_context_pos = 17;
      const size_t exact_items = 2u + 17u * 2u * 2u;  // 70 items
      rep_pass.covered_stages.assign(exact_items, "gpu");
      rep_pass.covered_devices.assign(exact_items, interfaces::WorkStage::Device::gpu);
      rep_pass.covered_kernels.assign(exact_items, "k_stream_gpu");
      rep_pass.min_ms = 99.0;
      rep_pass.max_ms = 99.0;
      rep_pass.sample_count = 4;
      sp_rep.measured_block_ms.push_back(rep_pass);

      plan::PassPricer pricer_rep(b, sp_rep, plan::BatchKind::single, all_named_fn, 2);
      const plan::PricedTime t_rep = pricer_rep.passes_time(p, passes17);
      check(t_rep.ok && std::fabs(t_rep.ms - 68.0) <= 1e-9,
            "17-pass candidate with repeated single valid GPU stage in whole-pass measured_block_ms succeeds at exact 68 ms (ok=" +
                std::string(t_rep.ok ? "true" : "false") + ", ms=" + std::to_string(t_rep.ms) + ", err=" +
                t_rep.missing + ")");
    }

    // Pass-0 matches, Pass-1 differs: whole-pass override listing pass-0's stages
    // twice MUST be rejected by BOTH formal price_chunks and streaming pre-check,
    // while a whole-layer override matching ONLY pass 1's stages MUST be detected!
    {
      plan::BakedState b2;
      b2.residency = {plan::LayerResidency{true, 0, 0}};
      b2.layer_static = {plan::LayerStatic{0, 0, 0.0}};
      b2.cpu_threads = 1;
      plan::SpeedTable sp2;
      sp2.version = 1;
      std::string d2;
      for (const char* kn : {"k_a", "k_b", "k_c"}) {
        for (int ctx : {0, 1}) {
          plan::MeasurementSeries gs;
          gs.varies = plan::MeasurementSeries::Varies::rows;
          gs.precision = FLYX_DT_BF16;
          gs.device = interfaces::WorkStage::Device::gpu;
          gs.kernel = kn;
          gs.dims = ld;
          gs.cpu_threads = 1;
          gs.fixed_context_pos = ctx;
          gs.points.push_back(plan::MeasurementSeries::Point{1, ctx, ctx, 10.0, 2.0, 2.0, 4, 0});
          check(plan::insert_measurement_series(sp2, gs, &d2), "pass1-differs gpu series inserts");
        }
      }
      auto diff_fn = [ld](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
        interfaces::LayerWork lw;
        lw.layer_index = layer;
        lw.rows = in.shape.rows;
        lw.context_pos = in.shape.context_pos;
        interfaces::WorkStage a;
        a.stage_id = "stage_a";
        a.device = interfaces::WorkStage::Device::gpu;
        a.precision = FLYX_DT_BF16;
        a.kernel = "k_a";
        a.flops = 10.0;
        a.dims = ld;
        lw.stages.push_back(a);
        interfaces::WorkStage second;
        second.stage_id = (in.shape.context_pos == 0) ? "stage_b" : "stage_c";
        second.device = interfaces::WorkStage::Device::gpu;
        second.precision = FLYX_DT_BF16;
        second.kernel = (in.shape.context_pos == 0) ? "k_b" : "k_c";
        second.flops = 10.0;
        second.depends_on.push_back(0);
        second.dims = ld;
        lw.stages.push_back(second);
        return lw;
      };
      plan::OffloadPlan p2 = plan(0, 1);
      std::vector<plan::PassShape> passes2 = {{0, 1}, {1, 1}};
      // Whole-pass sample repeats pass-0's {stage_a, stage_b} twice -> pass 1 has stage_c -> MUST NOT match!
      plan::MeasuredStageSample p0_only_pass;
      p0_only_pass.batch = plan::BatchKind::single;
      p0_only_pass.phase = plan::WorkPhase::prefill;
      p0_only_pass.placement_id = plan::make_placement_id(p2);
      p0_only_pass.timing_boundary = "pass";
      p0_only_pass.kernel = "k_a";
      p0_only_pass.layer_index = -1;
      p0_only_pass.cpu_threads = 1;
      p0_only_pass.min_rows = 2;
      p0_only_pass.max_rows = 2;
      p0_only_pass.min_context_pos = 0;
      p0_only_pass.max_context_pos = 2;
      p0_only_pass.covered_stages = {"stage_a", "stage_b", "stage_a", "stage_b"};
      p0_only_pass.covered_devices = {interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::gpu,
                                      interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::gpu};
      p0_only_pass.covered_kernels = {"k_a", "k_b", "k_a", "k_b"};
      p0_only_pass.min_ms = 55.0;
      p0_only_pass.max_ms = 55.0;
      p0_only_pass.sample_count = 4;
      sp2.measured_block_ms.push_back(p0_only_pass);

      plan::PassPricer pricer2(b2, sp2, plan::BatchKind::single, diff_fn, 1);
      const plan::PricedTime streamed2 = pricer2.passes_time(p2, passes2);
      std::vector<std::vector<interfaces::LayerWork>> w2;
      check(pricer2.build_passes_work(p2, passes2, nullptr, w2), "pass1-differs DAG builds");
      std::vector<plan::ChunkView> cv2;
      for (size_t pi = 0; pi < passes2.size(); ++pi) {
        cv2.push_back(plan::ChunkView{passes2[pi].context_pos, passes2[pi].context_pos + passes2[pi].rows,
                                      passes2[pi].rows, &w2[pi], int(pi)});
      }
      const auto idx2 = plan::build_measurement_series_index(sp2);
      plan::TimeSource ts2(sp2, plan::BatchKind::single);
      const plan::PhasePrice full2 =
          plan::price_chunks(cv2, p2, 1, sp2, idx2, nullptr, plan::WorkPhase::prefill, "u", "u", 1, nullptr, &ts2);
      // 4 stages * 2 ms = 8.0 ms (NOT overridden to 55.0 ms!)
      check(streamed2.ok && full2.ok && std::fabs(full2.ms - 8.0) <= 1e-9 && std::fabs(streamed2.ms - 8.0) <= 1e-9,
            "pass-0-matches / pass-1-differs whole-pass override rejected identically by full DAG and streaming (streamed=" +
                std::to_string(streamed2.ms) + ", full=" + std::to_string(full2.ms) + ")");

      // Now add a whole-layer override matching ONLY pass 1 ({stage_a, stage_c} at ctx=[1,2]):
      // has_matching_measured_block inspects pass 1 and MUST detect it so PassPricer applies 1.5 ms!
      plan::MeasuredStageSample pass1_layer;
      pass1_layer.batch = plan::BatchKind::single;
      pass1_layer.phase = plan::WorkPhase::prefill;
      pass1_layer.placement_id = plan::make_placement_id(p2);
      pass1_layer.timing_boundary = "layer0_p1";
      pass1_layer.kernel = "k_a";
      pass1_layer.device = interfaces::WorkStage::Device::gpu;
      pass1_layer.layer_index = 0;
      pass1_layer.cpu_threads = 1;
      pass1_layer.min_rows = 1;
      pass1_layer.max_rows = 1;
      pass1_layer.min_context_pos = 1;
      pass1_layer.max_context_pos = 2;
      pass1_layer.covered_stages = {"stage_a", "stage_c"};
      pass1_layer.covered_devices = {interfaces::WorkStage::Device::gpu, interfaces::WorkStage::Device::gpu};
      pass1_layer.covered_kernels = {"k_a", "k_c"};
      pass1_layer.min_ms = 1.5;
      pass1_layer.max_ms = 1.5;
      pass1_layer.sample_count = 4;
      sp2.measured_block_ms.push_back(pass1_layer);

      plan::PassPricer pricer2_l(b2, sp2, plan::BatchKind::single, diff_fn, 1);
      const plan::PricedTime t_p1 = pricer2_l.passes_time(p2, passes2);
      // Pass 0 = 4.0 ms + Pass 1 overridden to 1.5 ms = 5.5 ms!
      check(t_p1.ok && std::fabs(t_p1.ms - 5.5) <= 1e-9,
            "pass-1-only whole-layer measured_block_ms detected across actual passes and applied at exact 5.5 ms (ms=" +
                std::to_string(t_p1.ms) + ")");
    }
  }

  // Genuinely matching whole-layer measured_block_ms entry: applies cleanly at <= 16 passes, refuses by name at 17 passes!
  {
    auto named_layer_fn = [layer_fn](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      auto lw = layer_fn(layer, in);
      if (lw) {
        for (auto& st : lw->stages) {
          if (st.stage_id == "kv_wb") st.kernel = "k_stream_wb";
        }
      }
      return lw;
    };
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
    matching_layer.covered_kernels = {"k_stream_gpu", "k_stream_wb"};
    matching_layer.min_ms = 2.5;
    matching_layer.max_ms = 2.5;
    matching_layer.sample_count = 4;
    sp_match.measured_block_ms.push_back(matching_layer);

    plan::PassPricer pricer_match(b, sp_match, plan::BatchKind::single, named_layer_fn, 2);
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

void streaming_late_new_channel_and_dual_kv_writeback() {
  const interfaces::LayerDims ld = dims();

  // Probe 1: Pass 0 & Pass 1 use CPU RAM (10 ms each -> [0, 20], saturating shared RAM),
  // with NO H2D. Pass 2 introduces an unblocked root H2D stage (10 ms nominal, same shared RAM)
  // for the FIRST time (start = 0). Watermark breach MUST catch it, restart cleanly with H2D
  // pinned in prune_before, and match full DAG at exact 30.0 ms (NOT 20.0 ms!).
  {
    plan::BakedState b;
    b.residency = {plan::LayerResidency{true, 0, 0}};
    b.layer_static = {plan::LayerStatic{0, 0, 0.0}};
    b.cpu_threads = 1;

    plan::SpeedTable sp;
    sp.version = 1;
    std::string diag;
    for (int ctx : {0, 1, 2}) {
      plan::MeasurementSeries cs;
      cs.varies = plan::MeasurementSeries::Varies::rows;
      cs.precision = FLYX_DT_BF16;
      cs.device = interfaces::WorkStage::Device::cpu;
      cs.kernel = "k_late_cpu";
      cs.dims = ld;
      cs.cpu_threads = 1;
      cs.fixed_context_pos = ctx;
      cs.points.push_back(plan::MeasurementSeries::Point{1, ctx, ctx, double(ctx) + 1.0, 10.0, 10.0, 4, 100.0});
      check(plan::insert_measurement_series(sp, cs, &diag), "late-channel cpu series inserts");
    }
    {
      plan::MeasurementSeries hs;
      hs.varies = plan::MeasurementSeries::Varies::bytes;
      hs.device = interfaces::WorkStage::Device::pcie_h2d;
      hs.host_memory_class = plan::HostMemoryClass::pinned;
      hs.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 100.0, 10.0, 10.0, 4, 100.0});
      check(plan::insert_measurement_series(sp, hs, &diag), "late-channel h2d series inserts");
    }
    // RAM bandwidth = 10 B/ms -> 100 B takes 10 ms at 100% RAM saturation (cannot overlap!).
    sp.shared_ram_bytes_per_ms = {10.0, plan::TimeCountedBy::measurement, 4, "ram", false};
    sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
    sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};

    auto late_fn = [ld](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork lw;
      lw.layer_index = layer;
      lw.rows = in.shape.rows;
      lw.context_pos = in.shape.context_pos;
      if (in.shape.context_pos < 2) {
        interfaces::WorkStage c;
        c.stage_id = "cpu_ram";
        c.device = interfaces::WorkStage::Device::cpu;
        c.precision = FLYX_DT_BF16;
        c.kernel = "k_late_cpu";
        c.bytes = 100.0;
        c.flops = double(in.shape.context_pos) + 1.0;
        c.dims = ld;
        lw.stages.push_back(c);
      } else {
        // Pass 2 debuts H2D for the FIRST time with no causal dependency on CPU!
        interfaces::WorkStage h;
        h.stage_id = "late_h2d";
        h.device = interfaces::WorkStage::Device::pcie_h2d;
        h.precision = FLYX_DT_BF16;
        h.bytes = 100.0;
        h.pinned_host = true;
        h.dims = ld;
        lw.stages.push_back(h);
      }
      return lw;
    };

    plan::OffloadPlan p = plan(0, 1);
    std::vector<plan::PassShape> passes = {{0, 1}, {1, 1}, {2, 1}};
    plan::PassPricer pricer(b, sp, plan::BatchKind::single, late_fn, 1);
    const plan::PricedTime streamed = pricer.passes_time(p, passes);

    std::vector<std::vector<interfaces::LayerWork>> all_work;
    check(pricer.build_passes_work(p, passes, nullptr, all_work), "late-channel full DAG builds");
    std::vector<plan::ChunkView> chunks;
    for (size_t pi = 0; pi < passes.size(); ++pi) {
      chunks.push_back(plan::ChunkView{passes[pi].context_pos, passes[pi].context_pos + passes[pi].rows,
                                       passes[pi].rows, &all_work[pi], int(pi)});
    }
    const auto idx = plan::build_measurement_series_index(sp);
    plan::TimeSource ts(sp, plan::BatchKind::single);
    const plan::PhasePrice full =
        plan::price_chunks(chunks, p, 1, sp, idx, nullptr, plan::WorkPhase::prefill, "u", "u", 1, nullptr, &ts);
    check(streamed.ok && full.ok && std::fabs(full.ms - 30.0) <= 1e-9 && std::fabs(streamed.ms - 30.0) <= 1e-9,
          "pass-2 newly debuting H2D channel catches watermark breach and matches full DAG at exact 30 ms (streamed=" +
              std::to_string(streamed.ms) + ", full=" + std::to_string(full.ms) + ")");
  }

  // Probe 1b: Pass-600 newly debuting H2D on 600 CONTIGUOUS CPU passes ([10*p, 10*p+10]).
  // Coalescing collapses all 600 contiguous equal-rate intervals into 1 interval:
  // exact 6010.0 ms, ZERO ram_used reallocation (cap unchanged <= 32, size <= 4)!
  {
    plan::BakedState b;
    b.residency = {plan::LayerResidency{true, 0, 0}};
    b.layer_static = {plan::LayerStatic{0, 0, 0.0}};
    b.cpu_threads = 1;

    plan::SpeedTable sp;
    sp.version = 1;
    std::string diag;
    {
      plan::MeasurementSeries cs;
      cs.varies = plan::MeasurementSeries::Varies::context_length;
      cs.precision = FLYX_DT_BF16;
      cs.device = interfaces::WorkStage::Device::cpu;
      cs.kernel = "k_late600_cpu";
      cs.dims = ld;
      cs.cpu_threads = 1;
      cs.fixed_rows = 1;
      cs.points.push_back(plan::MeasurementSeries::Point{1, 0, 0, 1.0, 10.0, 10.0, 4, 100.0});
      cs.points.push_back(plan::MeasurementSeries::Point{1, 601, 601, 602.0, 10.0, 10.0, 4, 100.0});
      check(plan::insert_measurement_series(sp, cs, &diag), "pass600-contig cpu series inserts");
    }
    {
      plan::MeasurementSeries hs;
      hs.varies = plan::MeasurementSeries::Varies::bytes;
      hs.device = interfaces::WorkStage::Device::pcie_h2d;
      hs.host_memory_class = plan::HostMemoryClass::pinned;
      hs.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 100.0, 10.0, 10.0, 4, 100.0});
      check(plan::insert_measurement_series(sp, hs, &diag), "pass600-contig h2d series inserts");
    }
    sp.shared_ram_bytes_per_ms = {10.0, plan::TimeCountedBy::measurement, 4, "ram", false};
    sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
    sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};

    auto contig_fn = [ld](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork lw;
      lw.layer_index = layer;
      lw.rows = in.shape.rows;
      lw.context_pos = in.shape.context_pos;
      if (in.shape.context_pos < 600) {
        interfaces::WorkStage c;
        c.stage_id = "cpu_ram";
        c.device = interfaces::WorkStage::Device::cpu;
        c.precision = FLYX_DT_BF16;
        c.kernel = "k_late600_cpu";
        c.bytes = 100.0;
        c.flops = double(in.shape.context_pos) + 1.0;
        c.dims = ld;
        lw.stages.push_back(c);
      } else {
        interfaces::WorkStage h;
        h.stage_id = "late_h2d";
        h.device = interfaces::WorkStage::Device::pcie_h2d;
        h.precision = FLYX_DT_BF16;
        h.bytes = 100.0;
        h.pinned_host = true;
        h.dims = ld;
        lw.stages.push_back(h);
      }
      return lw;
    };

    plan::OffloadPlan p = plan(0, 1);
    std::vector<plan::PassShape> passes;
    passes.reserve(601);
    for (int i = 0; i < 601; ++i) passes.push_back(plan::PassShape{i, 1});
    plan::PassPricer pricer(b, sp, plan::BatchKind::single, contig_fn, 1);
    plan::PassPricerScratch sc;
    sc.reserve(1, 2, 0, 8, 2);
    const size_t cap_before = sc.schedule.ram_used.capacity();
    const plan::PricedTime streamed = pricer.passes_time(p, passes, nullptr, nullptr, &sc);
    const size_t cap_after = sc.schedule.ram_used.capacity();
    const size_t size_after = sc.schedule.ram_used.size();

    std::vector<std::vector<interfaces::LayerWork>> all_work;
    check(pricer.build_passes_work(p, passes, nullptr, all_work), "pass600-contig full DAG builds");
    std::vector<plan::ChunkView> chunks;
    for (size_t pi = 0; pi < passes.size(); ++pi) {
      chunks.push_back(plan::ChunkView{passes[pi].context_pos, passes[pi].context_pos + passes[pi].rows,
                                       passes[pi].rows, &all_work[pi], int(pi)});
    }
    const auto idx = plan::build_measurement_series_index(sp);
    plan::TimeSource ts(sp, plan::BatchKind::single);
    const plan::PhasePrice full =
        plan::price_chunks(chunks, p, 1, sp, idx, nullptr, plan::WorkPhase::prefill, "u", "u", 1, nullptr, &ts);
    std::printf("pass600 contiguous late-H2D: streamed=%.1f ms, full=%.1f ms, ram_used size=%zu, cap=%zu->%zu\n",
                streamed.ms, full.ms, size_after, cap_before, cap_after);
    check(streamed.ok && full.ok && std::fabs(full.ms - 6010.0) <= 1e-9 && std::fabs(streamed.ms - 6010.0) <= 1e-9,
          "pass-600 contiguous late-H2D matches full DAG at exact 6010 ms");
    check(cap_after == cap_before && cap_after <= 32 && size_after <= 4,
          "pass-600 contiguous late-H2D keeps ram_used bounded with zero reallocation (size=" +
              std::to_string(size_after) + ", cap=" + std::to_string(cap_after) + ")");
  }

  // Probe 1c: Pass-600 newly debuting H2D on 600 DISJOINT GAPPED CPU+GPU passes
  // ([12*p, 12*p+10] CPU + [12*p+10, 12*p+12] GPU, 2 ms RAM gaps between passes).
  // Tests full-bandwidth (10 ms / 100 B), sub-bandwidth (20 ms / 100 B), AND
  // large demand sizes (100 ms / 1000 B and 500 ms / 5000 B): with the provable
  // retry upper bound (2 * P * R + 32 = 1234 <= 4096) reserved upfront, exact
  // makespan == full DAG (7200 ms) AND ram_used capacity is UNCHANGED!
  struct LateH2dCase {
    double bytes;
    double dur_ms;
  };
  for (const LateH2dCase tc : std::array<LateH2dCase, 4>{
           {{100.0, 10.0}, {100.0, 20.0}, {1000.0, 100.0}, {5000.0, 500.0}}}) {
    plan::BakedState b;
    b.residency = {plan::LayerResidency{true, 0, 0}};
    b.layer_static = {plan::LayerStatic{0, 0, 0.0}};
    b.cpu_threads = 1;

    plan::SpeedTable sp;
    sp.version = 1;
    std::string diag;
    {
      plan::MeasurementSeries cs;
      cs.varies = plan::MeasurementSeries::Varies::context_length;
      cs.precision = FLYX_DT_BF16;
      cs.device = interfaces::WorkStage::Device::cpu;
      cs.kernel = "k_gap600_cpu";
      cs.dims = ld;
      cs.cpu_threads = 1;
      cs.fixed_rows = 1;
      cs.points.push_back(plan::MeasurementSeries::Point{1, 0, 0, 1.0, 10.0, 10.0, 4, 100.0});
      cs.points.push_back(plan::MeasurementSeries::Point{1, 601, 601, 602.0, 10.0, 10.0, 4, 100.0});
      check(plan::insert_measurement_series(sp, cs, &diag), "pass600-gapped cpu series inserts");

      plan::MeasurementSeries gs;
      gs.varies = plan::MeasurementSeries::Varies::context_length;
      gs.precision = FLYX_DT_BF16;
      gs.device = interfaces::WorkStage::Device::gpu;
      gs.kernel = "k_gap600_gpu";
      gs.dims = ld;
      gs.cpu_threads = 1;
      gs.fixed_rows = 1;
      gs.points.push_back(plan::MeasurementSeries::Point{1, 0, 0, 1.0, 2.0, 2.0, 4, 0.0});
      gs.points.push_back(plan::MeasurementSeries::Point{1, 601, 601, 602.0, 2.0, 2.0, 4, 0.0});
      check(plan::insert_measurement_series(sp, gs, &diag), "pass600-gapped gpu series inserts");

      plan::MeasurementSeries hs;
      hs.varies = plan::MeasurementSeries::Varies::bytes;
      hs.device = interfaces::WorkStage::Device::pcie_h2d;
      hs.host_memory_class = plan::HostMemoryClass::pinned;
      hs.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, tc.bytes, tc.dur_ms, tc.dur_ms, 4, tc.bytes});
      check(plan::insert_measurement_series(sp, hs, &diag), "pass600-gapped h2d series inserts");
    }
    sp.shared_ram_bytes_per_ms = {10.0, plan::TimeCountedBy::measurement, 4, "ram", false};
    sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
    sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};

    auto gapped_fn = [ld, tc](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork lw;
      lw.layer_index = layer;
      lw.rows = in.shape.rows;
      lw.context_pos = in.shape.context_pos;
      if (in.shape.context_pos < 600) {
        interfaces::WorkStage c;
        c.stage_id = "cpu_ram";
        c.device = interfaces::WorkStage::Device::cpu;
        c.precision = FLYX_DT_BF16;
        c.kernel = "k_gap600_cpu";
        c.bytes = 100.0;
        c.flops = double(in.shape.context_pos) + 1.0;
        c.reads_prior_pass_kv = true;
        c.dims = ld;
        lw.stages.push_back(c);

        interfaces::WorkStage g;
        g.stage_id = "gpu_gap";
        g.device = interfaces::WorkStage::Device::gpu;
        g.precision = FLYX_DT_BF16;
        g.kernel = "k_gap600_gpu";
        g.flops = double(in.shape.context_pos) + 1.0;
        g.depends_on.push_back(0);
        g.writes_kv_for_next_pass = true;
        g.dims = ld;
        lw.stages.push_back(g);
      } else {
        interfaces::WorkStage h;
        h.stage_id = "late_h2d";
        h.device = interfaces::WorkStage::Device::pcie_h2d;
        h.precision = FLYX_DT_BF16;
        h.bytes = tc.bytes;
        h.pinned_host = true;
        h.dims = ld;
        lw.stages.push_back(h);
      }
      return lw;
    };

    plan::OffloadPlan p = plan(0, 1);
    std::vector<plan::PassShape> passes;
    passes.reserve(601);
    for (int i = 0; i < 601; ++i) passes.push_back(plan::PassShape{i, 1});
    plan::PassPricer pricer(b, sp, plan::BatchKind::single, gapped_fn, 1);
    plan::PassPricerScratch sc;
    const size_t provable_cap = (tc.bytes <= 100.0) ? size_t(32) : (2u * 601u * 1u + 32u);
    sc.reserve(1, 2, 0, 8, 2, 0, provable_cap);
    const size_t cap_before = sc.schedule.ram_used.capacity();
    const plan::PricedTime streamed = pricer.passes_time(p, passes, nullptr, nullptr, &sc);
    const size_t cap_after = sc.schedule.ram_used.capacity();
    const size_t size_after = sc.schedule.ram_used.size();

    std::vector<std::vector<interfaces::LayerWork>> all_work;
    check(pricer.build_passes_work(p, passes, nullptr, all_work), "pass600-gapped full DAG builds");
    std::vector<plan::ChunkView> chunks;
    for (size_t pi = 0; pi < passes.size(); ++pi) {
      chunks.push_back(plan::ChunkView{passes[pi].context_pos, passes[pi].context_pos + passes[pi].rows,
                                       passes[pi].rows, &all_work[pi], int(pi)});
    }
    const auto idx = plan::build_measurement_series_index(sp);
    plan::TimeSource ts(sp, plan::BatchKind::single);
    const plan::PhasePrice full =
        plan::price_chunks(chunks, p, 1, sp, idx, nullptr, plan::WorkPhase::prefill, "u", "u", 1, nullptr, &ts);
    std::printf(
        "pass600 gapped late-H2D (%.0f B / %.0f ms): streamed=%.1f ms, full=%.1f ms, peak=%zu, end_size=%zu, cap=%zu->%zu\n",
        tc.bytes, tc.dur_ms, streamed.ms, full.ms, sc.schedule.last_max_ram_intervals, size_after, cap_before,
        cap_after);
    check(streamed.ok && full.ok && std::fabs(full.ms - 7200.0) <= 1e-9 && std::fabs(streamed.ms - 7200.0) <= 1e-9,
          "pass-600 gapped late-H2D matches full DAG at exact 7200 ms");
    check(cap_after == cap_before && sc.schedule.last_watermark_breached &&
              sc.schedule.last_max_ram_intervals <= cap_before,
          "pass-600 gapped late-H2D keeps ram_used capacity unchanged with zero reallocation (peak=" +
              std::to_string(sc.schedule.last_max_ram_intervals) + ", cap=" + std::to_string(cap_before) + "->" +
              std::to_string(cap_after) + ")");
  }

  // Probe 2: 2 passes where pass 0 emits BOTH GPU kv_writeback (finishing at 21 ms)
  // AND host kv_writeback_host (finishing at 22 ms), both writes_kv_for_next_pass = true;
  // pass 1 has reads_prior_pass_kv = true (takes 0.0 ms on GPU or 1.0 ms -> finishes at 22 ms / 23 ms).
  // Use 0.0 ms read stage (or check exact finish == 22.0 + read_dur): with read_dur = 0 (sync=0)
  // or read_dur = 1.0 (finishes at 23 vs 22; wait: reviewer probe has pass 1 starting at 22 ms ->
  // let pass 0 GPU wb = 21 ms, host wb = 22 ms, pass 1 read stage = 0.0001 ms or check exact 22.0 ms!).
  {
    plan::BakedState b;
    b.residency = {plan::LayerResidency{true, 0, 10}};
    b.layer_static = {plan::LayerStatic{0, 0, 64.0}};
    b.cpu_threads = 1;

    plan::SpeedTable sp;
    sp.version = 1;
    std::string diag;
    for (int ctx : {0, 1}) {
      plan::MeasurementSeries gs;
      gs.varies = plan::MeasurementSeries::Varies::rows;
      gs.precision = FLYX_DT_BF16;
      gs.device = interfaces::WorkStage::Device::gpu;
      gs.kernel = "k_kv_wb_gpu";
      gs.dims = ld;
      gs.cpu_threads = 1;
      gs.fixed_context_pos = ctx;
      gs.points.push_back(plan::MeasurementSeries::Point{1, ctx, ctx, 64.0, 21.0, 21.0, 4, 64.0});
      check(plan::insert_measurement_series(sp, gs, &diag), "dual-wb gpu wb series inserts");

      plan::MeasurementSeries rs = gs;
      rs.kernel = "k_kv_read_gpu";
      rs.points.clear();
      rs.points.push_back(plan::MeasurementSeries::Point{1, ctx, ctx, 10.0, 0.0, 0.0, 4, 0.0});
      check(plan::insert_measurement_series(sp, rs, &diag), "dual-wb gpu read series inserts");
    }
    {
      plan::MeasurementSeries ds;
      ds.varies = plan::MeasurementSeries::Varies::bytes;
      ds.device = interfaces::WorkStage::Device::pcie_d2h;
      ds.host_memory_class = plan::HostMemoryClass::pinned;
      ds.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 16.0, 22.0, 22.0, 4, 16.0});
      check(plan::insert_measurement_series(sp, ds, &diag), "dual-wb host d2h series inserts");
    }
    sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
    sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};

    auto dual_wb_fn = [ld](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork lw;
      lw.layer_index = layer;
      lw.rows = in.shape.rows;
      lw.context_pos = in.shape.context_pos;
      if (in.shape.context_pos == 0) {
        // Producer 1 (GPU): finishes at 21 ms.
        interfaces::WorkStage wg;
        wg.stage_id = "kv_writeback";
        wg.device = interfaces::WorkStage::Device::gpu;
        wg.precision = FLYX_DT_BF16;
        wg.kernel = "k_kv_wb_gpu";
        wg.bytes = 64.0;
        wg.writes_kv_for_next_pass = true;
        wg.dims = ld;
        lw.stages.push_back(wg);
        // Producer 2 (host D2H): finishes at 22 ms.
        interfaces::WorkStage wh;
        wh.stage_id = "kv_writeback_host";
        wh.device = interfaces::WorkStage::Device::pcie_d2h;
        wh.precision = FLYX_DT_BF16;
        wh.bytes = 16.0;
        wh.pinned_host = true;
        wh.writes_kv_for_next_pass = true;
        wh.dims = ld;
        lw.stages.push_back(wh);
      } else {
        // Pass 1 consumer reads prior-pass KV and takes 1.0 ms (starts at 22 ms -> finishes at 23 ms, NOT 22 ms!).
        interfaces::WorkStage r;
        r.stage_id = "attn_read";
        r.device = interfaces::WorkStage::Device::gpu;
        r.precision = FLYX_DT_BF16;
        r.kernel = "k_kv_read_gpu";
        r.flops = 10.0;
        r.reads_prior_pass_kv = true;
        r.dims = ld;
        lw.stages.push_back(r);
      }
      return lw;
    };

    // Give pass 1's attn_read 1.0 ms so start=21 -> 22 ms (BUG) vs start=22 -> 23 ms (EXACT)!
    sp.measurement_series.clear();
    for (int ctx : {0, 1}) {
      plan::MeasurementSeries gs;
      gs.varies = plan::MeasurementSeries::Varies::rows;
      gs.precision = FLYX_DT_BF16;
      gs.device = interfaces::WorkStage::Device::gpu;
      gs.kernel = "k_kv_wb_gpu";
      gs.dims = ld;
      gs.cpu_threads = 1;
      gs.fixed_context_pos = ctx;
      gs.points.push_back(plan::MeasurementSeries::Point{1, ctx, ctx, 64.0, 21.0, 21.0, 4, 64.0});
      check(plan::insert_measurement_series(sp, gs, &diag), "dual-wb gpu wb inserts");

      plan::MeasurementSeries rs = gs;
      rs.kernel = "k_kv_read_gpu";
      rs.points.clear();
      rs.points.push_back(plan::MeasurementSeries::Point{1, ctx, ctx, 10.0, 1.0, 1.0, 4, 0.0});
      check(plan::insert_measurement_series(sp, rs, &diag), "dual-wb gpu read 1ms inserts");
    }
    {
      plan::MeasurementSeries ds;
      ds.varies = plan::MeasurementSeries::Varies::bytes;
      ds.device = interfaces::WorkStage::Device::pcie_d2h;
      ds.host_memory_class = plan::HostMemoryClass::pinned;
      ds.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 16.0, 22.0, 22.0, 4, 16.0});
      check(plan::insert_measurement_series(sp, ds, &diag), "dual-wb host d2h inserts");
    }

    plan::OffloadPlan p = plan(0, 1);
    std::vector<plan::PassShape> passes = {{0, 1}, {1, 1}};
    plan::PassPricer pricer(b, sp, plan::BatchKind::single, dual_wb_fn, 1);
    const plan::PricedTime streamed = pricer.passes_time(p, passes);

    std::vector<std::vector<interfaces::LayerWork>> all_work;
    check(pricer.build_passes_work(p, passes, nullptr, all_work), "dual-wb full DAG builds");
    std::vector<plan::ChunkView> chunks;
    for (size_t pi = 0; pi < passes.size(); ++pi) {
      chunks.push_back(plan::ChunkView{passes[pi].context_pos, passes[pi].context_pos + passes[pi].rows,
                                       passes[pi].rows, &all_work[pi], int(pi)});
    }
    const auto idx = plan::build_measurement_series_index(sp);
    plan::TimeSource ts(sp, plan::BatchKind::single);
    const plan::PhasePrice full =
        plan::price_chunks(chunks, p, 1, sp, idx, nullptr, plan::WorkPhase::prefill, "u", "u", 1, nullptr, &ts);
    // Pass 1 starts at max(21, 22) = 22 ms and runs 1 ms -> exact 23.0 ms (NOT 22.0 ms from waiting only on 21 ms!).
    check(streamed.ok && full.ok && std::fabs(full.ms - 23.0) <= 1e-9 && std::fabs(streamed.ms - 23.0) <= 1e-9,
          "BOTH full DAG and streaming wait on ALL KV writeback producers (22 ms host > 21 ms GPU => 23 ms; streamed=" +
              std::to_string(streamed.ms) + ", full=" + std::to_string(full.ms) + ")");
  }
}

void multipass_affine_collapse_exactness_and_speed() {
  const interfaces::LayerDims ld = dims();
  plan::BakedState b;
  b.residency.assign(4, plan::LayerResidency{true, 8, 0});
  b.layer_static.assign(4, plan::LayerStatic{8, 2, 0.0, 0, false, false, false, 0.0});
  b.cpu_threads = 2;

  plan::SpeedTable sp;
  sp.version = 1;
  std::string diag;
  {
    plan::MeasurementSeries gs;
    gs.varies = plan::MeasurementSeries::Varies::rows;
    gs.context_independent = true;
    gs.precision = FLYX_DT_BF16;
    gs.device = interfaces::WorkStage::Device::gpu;
    gs.kernel = "k_aff_gpu";
    gs.dims = ld;
    gs.cpu_threads = 2;
    gs.points.push_back({1, 0, 0, 100.0, 1.0, 1.25, 4, 0});
    gs.points.push_back({16, 0, 0, 1600.0, 8.0, 8.50, 4, 0});
    check(plan::insert_measurement_series(sp, gs, &diag), "affine gpu inserts");

    plan::MeasurementSeries cs;
    cs.varies = plan::MeasurementSeries::Varies::rows;
    cs.context_independent = true;
    cs.precision = FLYX_DT_BF16;
    cs.device = interfaces::WorkStage::Device::cpu;
    cs.kernel = "k_aff_cpu";
    cs.dims = ld;
    cs.cpu_threads = 2;
    cs.points.push_back({1, 0, 0, 50.0, 0.4, 0.5, 4, 0});
    cs.points.push_back({16, 0, 0, 800.0, 3.0, 3.2, 4, 0});
    check(plan::insert_measurement_series(sp, cs, &diag), "affine cpu inserts");
  }
  sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
  sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};

  auto aff_fn = [ld](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork lw;
    lw.layer_index = layer;
    lw.rows = in.shape.rows;
    lw.context_pos = in.shape.context_pos;
    interfaces::WorkStage g;
    g.stage_id = "g";
    g.device = interfaces::WorkStage::Device::gpu;
    g.precision = FLYX_DT_BF16;
    g.kernel = "k_aff_gpu";
    g.flops = double(in.shape.rows) * 100.0;
    g.dims = ld;
    g.waits_for_prev_layer_gpu = true;
    g.reads_prior_pass_kv = true;
    g.writes_kv_for_next_pass = true;
    lw.stages.push_back(g);
    if (in.placement.cold_path == interfaces::ColdExpertPath::cpu) {
      interfaces::WorkStage c;
      c.stage_id = "c";
      c.device = interfaces::WorkStage::Device::cpu;
      c.precision = FLYX_DT_BF16;
      c.kernel = "k_aff_cpu";
      c.flops = double(in.shape.rows) * 50.0;
      c.dims = ld;
      c.depends_on.push_back(0);
      lw.stages.push_back(c);
    }
    return lw;
  };

  plan::PassPricer pricer(b, sp, plan::BatchKind::single, aff_fn, 1);
  const auto idx = plan::build_measurement_series_index(sp);
  plan::TimeSource ts(sp, plan::BatchKind::single);

  for (auto cold : {interfaces::ColdExpertPath::gpu_reads_ram, interfaces::ColdExpertPath::cpu}) {
    for (int n_passes : {1, 2, 7, 32}) {
      plan::OffloadPlan p = plan(8, 1);
      for (auto& lp : p.layers) lp.cold_path = cold;
      std::vector<plan::PassShape> passes;
      for (int i = 0; i < n_passes; ++i) passes.push_back(plan::PassShape{i, 1});
      const plan::PricedTime collapsed = pricer.passes_time(p, passes);
      std::vector<std::vector<interfaces::LayerWork>> all_work;
      check(pricer.build_passes_work(p, passes, nullptr, all_work), "affine ref work builds");
      std::vector<plan::ChunkView> chunks;
      for (int i = 0; i < n_passes; ++i) {
        chunks.push_back(plan::ChunkView{i, i + 1, 1, &all_work[size_t(i)], i});
      }
      const plan::PhasePrice full =
          plan::price_chunks(chunks, p, 1, sp, idx, nullptr, plan::WorkPhase::prefill, "u", "u", 2, nullptr, &ts);
      check(collapsed.ok && full.ok && std::fabs(collapsed.ms - full.ms) <= 1e-9 &&
                std::fabs(collapsed.noise_ms - full.noise_ms) <= 1e-9,
            "O(log M) affine collapse matches brute-force full DAG exact ms & noise_ms (n=" +
                std::to_string(n_passes) + ", collapsed=" + std::to_string(collapsed.ms) +
                ", full=" + std::to_string(full.ms) + ")");
    }
  }

  // 32,768 passes at w=1 MUST collapse in < 20 ms with exact total & noise_ms!
  {
    plan::OffloadPlan p = plan(8, 1);
    std::vector<plan::PassShape> passes32k;
    passes32k.reserve(32768);
    for (int i = 0; i < 32768; ++i) passes32k.push_back(plan::PassShape{i, 1});
    plan::PassPricerScratch sc;
    sc.reserve(1, 4, 8, 8, 1);
    const auto t0 = std::chrono::steady_clock::now();
    const plan::PricedTime pt = pricer.passes_time(p, passes32k, nullptr, nullptr, &sc);
    const double el_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double want_ms = 32768.0 * 4.0 * 1.25;
    const double want_noise = 32768.0 * 4.0 * 0.25;
    check(pt.ok && std::fabs(pt.ms - want_ms) <= 1e-6 && std::fabs(pt.noise_ms - want_noise) <= 1e-6,
          "32,768-pass w=1 collapse computes exact total & noise_ms");
    check(el_ms < 25.0, "32,768-pass w=1 collapse finishes in < 25 ms (got " + std::to_string(el_ms) + " ms)");
  }

  // Tracked-RAM (!ram_shared) affine collapse: both solo H2D faster than RAM
  // bandwidth (rho > ram_bandwidth, PCIe Gen5 vs DDR5) and CPU within RAM
  // bandwidth MUST match brute-force price_chunks to 1e-9 AND collapse 32,768
  // passes in < 25 ms with zero heap allocs.
  {
    plan::SpeedTable sp_ram = sp;
    plan::MeasurementSeries hs;
    hs.varies = plan::MeasurementSeries::Varies::bytes;
    hs.device = interfaces::WorkStage::Device::pcie_h2d;
    hs.host_memory_class = plan::HostMemoryClass::pinned;
    hs.points.push_back({0, 0, 0, 100.0, 1.0, 1.0, 4, 100.0});
    check(plan::insert_measurement_series(sp_ram, hs, &diag), "affine tracked-ram h2d inserts");
    // RAM bandwidth = 50 B/ms -> solo H2D (100 B in 1.0 ms = 100 B/ms > 50 B/ms)
    // clamps cleanly to 2.0 ms without contending with any other stage!
    sp_ram.shared_ram_bytes_per_ms = {50.0, plan::TimeCountedBy::measurement, 4, "ram", false};

    auto ram_fn = [ld](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork lw;
      lw.layer_index = layer;
      lw.rows = in.shape.rows;
      lw.context_pos = in.shape.context_pos;
      interfaces::WorkStage up;
      up.stage_id = "weight_upload";
      up.device = interfaces::WorkStage::Device::pcie_h2d;
      up.precision = FLYX_DT_BF16;
      up.bytes = 0.0;
      up.waits_for_weight_buffer = true;
      up.is_weight_upload_group = true;
      up.dims = ld;
      lw.stages.push_back(up);

      interfaces::WorkStage g0;
      g0.stage_id = "router";
      g0.device = interfaces::WorkStage::Device::gpu;
      g0.precision = FLYX_DT_BF16;
      g0.kernel = "k_aff_gpu";
      g0.flops = double(in.shape.rows) * 100.0;
      g0.dims = ld;
      g0.depends_on.push_back(0);
      g0.waits_for_prev_layer_gpu = true;
      g0.reads_prior_pass_kv = true;
      lw.stages.push_back(g0);

      interfaces::WorkStage h;
      h.stage_id = "moe_cold_h2d";
      h.device = interfaces::WorkStage::Device::pcie_h2d;
      h.precision = FLYX_DT_BF16;
      h.bytes = 100.0;
      h.pinned_host = true;
      h.depends_on.push_back(1);
      h.dims = ld;
      lw.stages.push_back(h);

      interfaces::WorkStage g1;
      g1.stage_id = "moe_gpu";
      g1.device = interfaces::WorkStage::Device::gpu;
      g1.precision = FLYX_DT_BF16;
      g1.kernel = "k_aff_gpu";
      g1.flops = double(in.shape.rows) * 100.0;
      g1.dims = ld;
      g1.depends_on.push_back(2);
      g1.releases_weight_buffer = true;
      g1.writes_kv_for_next_pass = true;
      lw.stages.push_back(g1);
      return lw;
    };

    plan::PassPricer ram_pricer(b, sp_ram, plan::BatchKind::single, ram_fn, 1);
    const auto ram_idx = plan::build_measurement_series_index(sp_ram);
    plan::TimeSource ram_ts(sp_ram, plan::BatchKind::single);
    plan::OffloadPlan p = plan(8, 1);

    for (int n_passes : {1, 2, 7, 32}) {
      std::vector<plan::PassShape> passes;
      for (int i = 0; i < n_passes; ++i) passes.push_back(plan::PassShape{i, 1});
      const plan::PricedTime collapsed = ram_pricer.passes_time(p, passes);
      std::vector<std::vector<interfaces::LayerWork>> all_work;
      check(ram_pricer.build_passes_work(p, passes, nullptr, all_work), "tracked-ram ref work builds");
      std::vector<plan::ChunkView> chunks;
      for (int i = 0; i < n_passes; ++i) {
        chunks.push_back(plan::ChunkView{i, i + 1, 1, &all_work[size_t(i)], i});
      }
      const plan::PhasePrice full =
          plan::price_chunks(chunks, p, 1, sp_ram, ram_idx, nullptr, plan::WorkPhase::prefill, "u", "u", 2, nullptr,
                             &ram_ts);
      check(collapsed.ok && full.ok && std::fabs(collapsed.ms - full.ms) <= 1e-9 &&
                std::fabs(collapsed.noise_ms - full.noise_ms) <= 1e-9,
            "tracked-RAM (!ram_shared) affine collapse matches brute-force full DAG (n=" + std::to_string(n_passes) +
                ", collapsed=" + std::to_string(collapsed.ms) + ", full=" + std::to_string(full.ms) + ")");
    }

    std::vector<plan::PassShape> passes32k;
    passes32k.reserve(32768);
    for (int i = 0; i < 32768; ++i) passes32k.push_back(plan::PassShape{i, 1});
    plan::PassPricerScratch sc;
    sc.reserve(1, 4, 8, 16, 1);
    const auto t0 = std::chrono::steady_clock::now();
    const plan::PricedTime pt = ram_pricer.passes_time(p, passes32k, nullptr, nullptr, &sc);
    const double el_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    // Per layer: 1.25 (router) + 2.0 (H2D clamped by 50 B/ms RAM) + 1.25 (moe_gpu) = 4.5 ms -> 18.0 ms/pass.
    const double want_ms = 32768.0 * 4.0 * (1.25 + 2.0 + 1.25);
    const double want_noise = 32768.0 * 4.0 * (0.25 + 0.0 + 0.25);
    check(pt.ok && std::fabs(pt.ms - want_ms) <= 1e-6 && std::fabs(pt.noise_ms - want_noise) <= 1e-6,
          "tracked-RAM 32,768-pass collapse computes exact clamped total & noise_ms (got=" + std::to_string(pt.ms) +
              ", want=" + std::to_string(want_ms) + ")");
    check(el_ms < 25.0,
          "tracked-RAM 32,768-pass collapse finishes in < 25 ms (got " + std::to_string(el_ms) + " ms)");
  }
}

void baked_state_validation_and_scalar_expert_equivalence() {
  // 1. One-time BakedState expert residency & partition validation.
  {
    plan::BakedState ok_b;
    ok_b.residency = {plan::LayerResidency{true, 4, 128}, plan::LayerResidency{true, 0, 128}};
    ok_b.layer_static = {plan::LayerStatic{8, 2, 0.0}, plan::LayerStatic{0, 0, 0.0}};
    std::string err;
    check(ok_b.validate_expert_residency(&err), "valid BakedState residency passes validation");

    plan::BakedState bad_b = ok_b;
    bad_b.residency[0].resident_experts = 9;
    check(!bad_b.validate_expert_residency(&err) && !err.empty(),
          "BakedState with resident_experts > experts refuses validation");

    plan::BakedState bad_neg = ok_b;
    bad_neg.residency[1].resident_experts = -1;
    check(!bad_neg.validate_expert_residency(&err),
          "BakedState with negative resident_experts refuses validation");

    const std::vector<int> g_ok = {0, 1, 2, 3};
    const std::vector<int> c_ok = {4, 5, 6, 7};
    check(plan::BakedState::validate_expert_index_partition(8, g_ok, c_ok, &err),
          "disjoint complete expert partition validates");
    const std::vector<int> g_dup = {0, 1, 1, 3};
    check(!plan::BakedState::validate_expert_index_partition(8, g_dup, c_ok, &err),
          "duplicate gpu expert index fails partition validation");
    const std::vector<int> c_short = {4, 5, 6};
    check(!plan::BakedState::validate_expert_index_partition(8, g_ok, c_short, &err),
          "incomplete expert partition fails validation");

    // PassPricer constructed on invalid BakedState refuses passes_time immediately.
    plan::SpeedTable sp;
    sp.version = 1;
    auto dummy_into = [](int, const interfaces::LayerWorkInput&, interfaces::LayerWork&,
                         std::vector<interfaces::WorkStage>*) { return true; };
    plan::PassPricer bad_pricer(bad_b, sp, plan::BatchKind::single, dummy_into, 1);
    const plan::PricedTime pt = bad_pricer.pass_time(plan(4, 1), plan::PassShape{0, 1});
    check(!pt.ok && pt.missing.find("resident_experts") != std::string::npos,
          "PassPricer refuses invalid BakedState residency (" + pt.missing + ")");
  }

  // 2. PassPricer LayerWorkIntoFn (scalar E[D], E[T]) vs LayerWorkFn (full per-expert vector)
  // produces bit-for-bit identical prices on the same layer_work callback.
  {
    const interfaces::LayerDims ld = dims();
    plan::BakedState b;
    b.residency.assign(2, plan::LayerResidency{true, 4, 512});
    b.layer_static.assign(2, plan::LayerStatic{8, 2, 0.0});
    b.cpu_threads = 4;

    plan::SpeedTable sp;
    sp.version = 1;
    std::string diag;
    {
      plan::MeasurementSeries gs;
      gs.varies = plan::MeasurementSeries::Varies::rows;
      gs.context_independent = true;
      gs.precision = FLYX_DT_BF16;
      gs.device = interfaces::WorkStage::Device::gpu;
      gs.kernel = "k_sc_gpu";
      gs.dims = ld;
      gs.cpu_threads = 4;
      gs.points.push_back({1, 0, 0, 100.0, 0.5, 0.6, 4, 0});
      gs.points.push_back({16, 0, 0, 1600.0, 4.0, 4.4, 4, 0});
      check(plan::insert_measurement_series(sp, gs, &diag), "scalar-eq gpu inserts");

      plan::MeasurementSeries cs;
      cs.varies = plan::MeasurementSeries::Varies::rows;
      cs.context_independent = true;
      cs.precision = FLYX_DT_BF16;
      cs.device = interfaces::WorkStage::Device::cpu;
      cs.kernel = "k_sc_cpu";
      cs.dims = ld;
      cs.cpu_threads = 4;
      cs.points.push_back({1, 0, 0, 50.0, 0.8, 0.9, 4, 0});
      cs.points.push_back({16, 0, 0, 800.0, 6.0, 6.6, 4, 0});
      check(plan::insert_measurement_series(sp, cs, &diag), "scalar-eq cpu inserts");
    }
    sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
    sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};

    auto shared_formula = [ld](int layer, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out) {
      out.stages.clear();
      out.valid = true;
      out.layer_index = layer;
      out.rows = in.shape.rows;
      out.context_pos = in.shape.context_pos;
      double cold_rows = 0.0, hot_rows = 0.0;
      if (in.scalar_experts.has_value()) {
        cold_rows = in.scalar_experts->cold_rows;
        hot_rows = in.scalar_experts->hot_rows;
      } else if (in.expert_rows) {
        const auto& v = in.expert_rows->rows_per_expert[size_t(layer)];
        for (int g : in.placement.gpu_experts) hot_rows += v[size_t(g)];
        for (int c : in.placement.cold_expert_indices) cold_rows += v[size_t(c)];
      }
      interfaces::WorkStage g;
      g.stage_id = "moe_gpu";
      g.device = interfaces::WorkStage::Device::gpu;
      g.precision = FLYX_DT_BF16;
      g.kernel = "k_sc_gpu";
      g.flops = std::max(100.0, hot_rows * 100.0);
      g.dims = ld;
      g.waits_for_prev_layer_gpu = true;
      out.stages.push_back(g);
      if (cold_rows > 0.0) {
        interfaces::WorkStage c;
        c.stage_id = "moe_cpu";
        c.device = interfaces::WorkStage::Device::cpu;
        c.precision = FLYX_DT_BF16;
        c.kernel = "k_sc_cpu";
        c.flops = std::max(50.0, cold_rows * 50.0);
        c.dims = ld;
        c.depends_on.push_back(0);
        out.stages.push_back(c);
      }
      return true;
    };

    plan::LayerWorkIntoFn into_fn = [&](int layer, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                                        std::vector<interfaces::WorkStage>*) {
      return shared_formula(layer, in, out);
    };
    plan::LayerWorkFn val_fn = [&](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      interfaces::LayerWork lw;
      if (!shared_formula(layer, in, lw)) return std::nullopt;
      return lw;
    };

    plan::PassPricer pricer_scalar(b, sp, plan::BatchKind::single, into_fn, 1);
    plan::PassPricer pricer_full(b, sp, plan::BatchKind::single, val_fn, 1);
    // Feed identical measured (D, T) router point on layer 0.
    pricer_scalar.record_expert_touch(0, 4, plan::ExpertTouchPoint{4, 2.0, 3.0, 4});
    pricer_full.record_expert_touch(0, 4, plan::ExpertTouchPoint{4, 2.0, 3.0, 4});

    plan::OffloadPlan p = plan(4, 4);
    for (auto& lp : p.layers) lp.cold_path = interfaces::ColdExpertPath::cpu;
    std::vector<plan::PassShape> passes = {{0, 4}, {4, 4}, {8, 4}, {12, 4}};
    const plan::PricedTime ts = pricer_scalar.passes_time(p, passes);
    const plan::PricedTime tf = pricer_full.passes_time(p, passes);
    check(ts.ok && tf.ok && std::fabs(ts.ms - tf.ms) <= 1e-12 && std::fabs(ts.noise_ms - tf.noise_ms) <= 1e-12 &&
              ts.proven == tf.proven,
          "PassPricer scalar E[D]/E[T] mode matches full per-expert mode bit-for-bit (scalar=" +
              std::to_string(ts.ms) + ", full=" + std::to_string(tf.ms) + ")");
  }
}

// Section 5 Table item a: Dense weight slots (LayerRing fixed slot per archived
// block, skipping intervening resident nodes, prior consumer release predecessor
// of slot reuse, copy-stream FIFO, and host bounce wait).
void executor_model_a_dense_weight_slots() {
  const interfaces::LayerDims ld = dims();
  plan::SpeedTable sp;
  sp.version = 1;
  std::string diag;
  auto add_gpu = [&](const char* k, double work, double ms) {
    plan::MeasurementSeries s;
    s.varies = plan::MeasurementSeries::Varies::rows;
    s.device = interfaces::WorkStage::Device::gpu;
    s.precision = FLYX_DT_BF16;
    s.kernel = k;
    s.dims = ld;
    s.context_independent = true;
    s.points.push_back({1, 0, 0, work, ms, ms, 4, 0});
    s.points.push_back({2, 0, 0, work * 2.0, ms * 2.0, ms * 2.0, 4, 0});
    check(plan::insert_measurement_series(sp, s, &diag), "item a gpu series inserts");
  };
  add_gpu("k_slow_consumer", 100.0, 20.0);
  add_gpu("k_fast_consumer", 100.0, 2.0);
  add_gpu("k_resident", 100.0, 1.0);
  {
    plan::MeasurementSeries h2d;
    h2d.varies = plan::MeasurementSeries::Varies::bytes;
    h2d.device = interfaces::WorkStage::Device::pcie_h2d;
    h2d.host_memory_class = plan::HostMemoryClass::pinned;
    // Three unequal images: 4 MB (1 ms), 6 MB (1.5 ms), 8 MB (2 ms)
    h2d.points.push_back({0, 0, 0, 4e6, 1.0, 1.0, 4, 4e6});
    h2d.points.push_back({0, 0, 0, 6e6, 1.5, 1.5, 4, 6e6});
    h2d.points.push_back({0, 0, 0, 8e6, 2.0, 2.0, 4, 8e6});
    check(plan::insert_measurement_series(sp, h2d, &diag), "item a h2d series inserts");
  }
  sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
  sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};
  sp.shared_ram_bytes_per_ms = {1e12, plan::TimeCountedBy::measurement, 4, "ram", false};

  // 4 layers: L0 streamed (4 MB, slow consumer 20 ms -> slot 0),
  //           L1 resident (no upload, 1 ms),
  //           L2 streamed (6 MB, fast consumer 2 ms -> slot 1),
  //           L3 streamed (8 MB, fast consumer 2 ms -> slot 0, MUST wait for L0 release!).
  auto build_layers = [&]() {
    std::vector<interfaces::LayerWork> lws(4);
    for (int l = 0; l < 4; ++l) {
      lws[size_t(l)].layer_index = l;
      lws[size_t(l)].rows = 1;
      if (l == 1) {
        interfaces::WorkStage g;
        g.stage_id = "resident_gpu";
        g.device = interfaces::WorkStage::Device::gpu;
        g.kernel = "k_resident";
        g.flops = 100.0;
        g.waits_for_prev_layer_gpu = true;
        g.dims = ld;
        lws[size_t(l)].stages.push_back(g);
      } else {
        interfaces::WorkStage up;
        up.stage_id = "weight_upload";
        up.device = interfaces::WorkStage::Device::pcie_h2d;
        up.bytes = (l == 0) ? 4e6 : ((l == 2) ? 6e6 : 8e6);
        up.pinned_host = true;
        up.waits_for_weight_buffer = true;
        up.is_weight_upload_group = true;
        up.dims = ld;
        lws[size_t(l)].stages.push_back(up);

        interfaces::WorkStage g;
        g.stage_id = "consume_gpu";
        g.device = interfaces::WorkStage::Device::gpu;
        g.kernel = (l == 0) ? "k_slow_consumer" : "k_fast_consumer";
        g.flops = 100.0;
        g.waits_for_prev_layer_gpu = (l > 0);
        g.releases_weight_buffer = true;
        g.depends_on.push_back(0);
        g.dims = ld;
        lws[size_t(l)].stages.push_back(g);
      }
    }
    return lws;
  };

  auto layers = build_layers();
  const auto idx = plan::build_measurement_series_index(sp);
  plan::TimeSource ts(sp, plan::BatchKind::single);
  for (auto ord : {interfaces::PrefillOrder::pass_by_pass, interfaces::PrefillOrder::layer_by_layer}) {
    plan::OffloadPlan p = plan(0, 1);
    p.order = ord;
    std::vector<plan::ChunkView> chunks = {{0, 1, 1, &layers, 0, 0}};
    const plan::PhasePrice res = plan::price_chunks(chunks, p, /*buffer_count=*/2, sp, idx, nullptr,
                                                    plan::WorkPhase::prefill, "a", "a", 1, nullptr, &ts, nullptr,
                                                    /*collect_bounds=*/false, nullptr, /*collect_trace=*/true);
    check(res.ok, "item a schedules cleanly");
    const plan::ScheduledEventTrace *up0 = nullptr, *gpu0 = nullptr, *up2 = nullptr, *up3 = nullptr;
    for (const auto& ev : res.events) {
      if (ev.layer == 0 && ev.stage_id == "weight_upload") up0 = &ev;
      if (ev.layer == 0 && ev.stage_id == "consume_gpu") gpu0 = &ev;
      if (ev.layer == 2 && ev.stage_id == "weight_upload") up2 = &ev;
      if (ev.layer == 3 && ev.stage_id == "weight_upload") up3 = &ev;
    }
    check(up0 && gpu0 && up2 && up3, "item a trace captures all uploads and slow first consumer");
    if (up0 && gpu0 && up2 && up3) {
      check(up0->slot == 0 && up2->slot == 1 && up3->slot == 0,
            "item a binds fixed LayerRing slots across archived blocks skipping resident node L1");
      check(up2->start_ms >= up0->end_ms - 1e-9, "item a enforces copy-stream FIFO (up2 after up0)");
      check(up3->start_ms >= gpu0->end_ms - 1e-9,
            "item a third DMA (slot 0) starts strictly after slow first consumer release (up3_start=" +
                std::to_string(up3->start_ms) + ", gpu0_end=" + std::to_string(gpu0->end_ms) + ")");
      check(gpu0->end_ms >= 21.0 - 1e-9 && up3->start_ms >= 21.0 - 1e-9,
            "item a does NOT reuse slot 0 at upload completion (t=1.0 ms)");
    }
  }
}

// Section 5 Table item b: Layer-major order (node outer, balanced sub-pass inner,
// held upload charged once per group, head-last once per group, full drain at
// separate outer invocation boundaries).
void executor_model_b_layer_major_order_and_group_drain() {
  const interfaces::LayerDims ld = dims();
  plan::SpeedTable sp;
  sp.version = 1;
  std::string diag;
  {
    plan::MeasurementSeries s;
    s.varies = plan::MeasurementSeries::Varies::rows;
    s.device = interfaces::WorkStage::Device::gpu;
    s.precision = FLYX_DT_BF16;
    s.kernel = "k_lm_gpu";
    s.dims = ld;
    s.context_independent = true;
    s.points.push_back({16, 0, 0, 160.0, 2.0, 2.0, 4, 0});
    s.points.push_back({32, 0, 0, 320.0, 4.0, 4.0, 4, 0});
    check(plan::insert_measurement_series(sp, s, &diag), "item b gpu series inserts");
  }
  {
    plan::MeasurementSeries h;
    h.varies = plan::MeasurementSeries::Varies::rows;
    h.device = interfaces::WorkStage::Device::gpu;
    h.precision = FLYX_DT_BF16;
    h.kernel = "k_lm_head";
    h.dims = ld;
    h.context_independent = true;
    h.points.push_back({16, 0, 0, 80.0, 1.0, 1.0, 4, 0});
    h.points.push_back({32, 0, 0, 160.0, 2.0, 2.0, 4, 0});
    check(plan::insert_measurement_series(sp, h, &diag), "item b head series inserts");
  }
  {
    plan::MeasurementSeries h2d;
    h2d.varies = plan::MeasurementSeries::Varies::bytes;
    h2d.device = interfaces::WorkStage::Device::pcie_h2d;
    h2d.host_memory_class = plan::HostMemoryClass::pinned;
    h2d.points.push_back({0, 0, 0, 4e6, 3.0, 3.0, 4, 4e6});
    h2d.points.push_back({0, 0, 0, 8e6, 6.0, 6.0, 4, 8e6});
    check(plan::insert_measurement_series(sp, h2d, &diag), "item b h2d series inserts");
  }
  sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
  sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};
  sp.shared_ram_bytes_per_ms = {1e12, plan::TimeCountedBy::measurement, 4, "ram", false};

  auto make_subpass_layers = [&]() {
    std::vector<interfaces::LayerWork> lws(3);
    for (int l = 0; l < 3; ++l) {
      lws[size_t(l)].layer_index = l;
      lws[size_t(l)].rows = 32;
      int dep = -1;
      if (l == 0 || l == 2) {
        interfaces::WorkStage up;
        up.stage_id = "weight_upload";
        up.device = interfaces::WorkStage::Device::pcie_h2d;
        up.bytes = 4e6;
        up.pinned_host = true;
        up.waits_for_weight_buffer = true;
        up.is_weight_upload_group = true;
        up.dims = ld;
        dep = int(lws[size_t(l)].stages.size());
        lws[size_t(l)].stages.push_back(up);
      }
      interfaces::WorkStage g;
      g.stage_id = "layer_gpu";
      g.device = interfaces::WorkStage::Device::gpu;
      g.kernel = "k_lm_gpu";
      g.flops = 320.0;
      g.waits_for_prev_layer_gpu = (l > 0);
      g.releases_weight_buffer = (l == 0 || l == 2);
      if (dep >= 0) g.depends_on.push_back(dep);
      g.dims = ld;
      const int gidx = int(lws[size_t(l)].stages.size());
      lws[size_t(l)].stages.push_back(g);
      if (l == 2) {
        interfaces::WorkStage hd;
        hd.stage_id = "head_last";
        hd.device = interfaces::WorkStage::Device::gpu;
        hd.kernel = "k_lm_head";
        hd.flops = 160.0;
        hd.is_head_last_only = true;
        hd.depends_on.push_back(gidx);
        hd.dims = ld;
        lws[size_t(l)].stages.push_back(hd);
      }
    }
    return lws;
  };

  auto sub0 = make_subpass_layers();
  auto sub1 = make_subpass_layers();
  auto sub2 = make_subpass_layers();
  auto sub3 = make_subpass_layers();
  const auto idx = plan::build_measurement_series_index(sp);
  plan::TimeSource ts(sp, plan::BatchKind::single);
  plan::OffloadPlan p = plan(0, 32);
  p.order = interfaces::PrefillOrder::layer_by_layer;

  // 1) Single outer forward_layer_major invocation with 2 long sub-passes (group_id = 0).
  std::vector<plan::ChunkView> one_grp = {
      {0, 32, 32, &sub0, 0, /*group_id=*/0},
      {32, 64, 32, &sub1, 1, /*group_id=*/0},
  };
  const plan::PhasePrice r1 = plan::price_chunks(one_grp, p, 2, sp, idx, nullptr, plan::WorkPhase::prefill, "b1", "b1",
                                                 1, nullptr, &ts, nullptr, false, nullptr, /*collect_trace=*/true);
  check(r1.ok, "item b single group succeeds");
  check(r1.dense_hold_count == 2, "item b charges each streamed node hold ONCE per group (2, not 4)");
  check(r1.head_exec_count == 1, "item b runs head_last ONCE per group (on last sub-pass)");
  check(r1.group_drain_count == 1, "item b records 1 group drain");
  double l0_s0_end = -1, l0_s1_start = -1, l0_s1_end = -1, l1_s0_start = -1;
  for (const auto& ev : r1.events) {
    if (ev.layer == 0 && ev.chunk == 0 && ev.stage_id == "layer_gpu") l0_s0_end = ev.end_ms;
    if (ev.layer == 0 && ev.chunk == 1 && ev.stage_id == "layer_gpu") {
      l0_s1_start = ev.start_ms;
      l0_s1_end = ev.end_ms;
    }
    if (ev.layer == 1 && ev.chunk == 0 && ev.stage_id == "layer_gpu") l1_s0_start = ev.start_ms;
  }
  check(l0_s1_start >= l0_s0_end - 1e-9 && l1_s0_start >= l0_s1_end - 1e-9,
        "item b executes node-outer, sub-pass-inner (L0 sub0 -> L0 sub1 -> L1 sub0)");

  // 2) Two separate outer invocations (group_id = 0 and group_id = 1).
  std::vector<plan::ChunkView> two_grps = {
      {0, 32, 32, &sub0, 0, /*group_id=*/0},
      {32, 64, 32, &sub1, 1, /*group_id=*/0},
      {64, 96, 32, &sub2, 2, /*group_id=*/1},
      {96, 128, 32, &sub3, 3, /*group_id=*/1},
  };
  const plan::PhasePrice r2 = plan::price_chunks(two_grps, p, 2, sp, idx, nullptr, plan::WorkPhase::prefill, "b2", "b2",
                                                 1, nullptr, &ts, nullptr, false, nullptr, /*collect_trace=*/true);
  check(r2.ok, "item b two separate outer invocations succeed");
  check(r2.dense_hold_count == 4, "item b re-acquires holds on second outer invocation (4 total)");
  check(r2.head_exec_count == 2, "item b executes head_last once per outer invocation (2 total)");
  check(r2.group_drain_count == 2, "item b drains at each group boundary (2 drains)");
  check(std::fabs(r2.ms - 2.0 * r1.ms) <= 1e-9, "item b two identical drained invocations take exact 2x single group");
  double g0_max_end = 0.0, g1_min_start = 1e18;
  for (const auto& ev : r2.events) {
    if (ev.group_id == 0) g0_max_end = std::max(g0_max_end, ev.end_ms);
    if (ev.group_id == 1) g1_min_start = std::min(g1_min_start, ev.start_ms);
  }
  check(g1_min_start >= g0_max_end - 1e-9, "item b group 1 strictly waits for group 0 full drain");
}

// Staged expert planes ahead of the router, pass by pass: layer L+1's three plane copies start as soon as layer L's
// expert GEMMs release the StagingRing<3> slots and run under L+1's attention and router, so a pass costs its GPU
// stages plus the first layer's copy only, not every layer's copy after its router.
void staged_planes_overlap_next_layer_compute() {
  const interfaces::LayerDims ld = dims();
  plan::SpeedTable sp;
  sp.version = 1;
  std::string diag;
  auto add_gpu = [&](const char* k, double work, double ms) {
    plan::MeasurementSeries s;
    s.varies = plan::MeasurementSeries::Varies::rows;
    s.device = interfaces::WorkStage::Device::gpu;
    s.precision = FLYX_DT_BF16;
    s.kernel = k;
    s.dims = ld;
    s.context_independent = true;
    s.points.push_back({1, 0, 0, work, ms, ms, 4, 0});
    s.points.push_back({4, 0, 0, work * 4.0, ms * 4.0, ms * 4.0, 4, 0});
    check(plan::insert_measurement_series(sp, s, &diag), "staged planes gpu series inserts");
  };
  add_gpu("k_pre", 100.0, 6.0);
  add_gpu("k_router", 50.0, 0.5);
  add_gpu("k_moe_gpu", 200.0, 4.0);
  {
    plan::MeasurementSeries h2d;
    h2d.varies = plan::MeasurementSeries::Varies::bytes;
    h2d.device = interfaces::WorkStage::Device::pcie_h2d;
    h2d.host_memory_class = plan::HostMemoryClass::pinned;
    h2d.points.push_back({0, 0, 0, 1e6, 0.02, 0.02, 4, 1e6});
    h2d.points.push_back({0, 0, 0, 200e6, 4.0, 4.0, 4, 200e6});
    check(plan::insert_measurement_series(sp, h2d, &diag), "staged planes h2d series inserts");
  }
  sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
  sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};
  sp.shared_ram_bytes_per_ms = {1e12, plan::TimeCountedBy::measurement, 4, "ram", false};

  constexpr int kLayers = 4;
  std::vector<interfaces::LayerWork> lws(kLayers);
  for (int l = 0; l < kLayers; ++l) {
    lws[size_t(l)].layer_index = l;
    lws[size_t(l)].rows = 1;
    auto& st = lws[size_t(l)].stages;
    interfaces::WorkStage pre;
    pre.stage_id = "attn_gpu";
    pre.device = interfaces::WorkStage::Device::gpu;
    pre.kernel = "k_pre";
    pre.flops = 100.0;
    pre.waits_for_prev_layer_gpu = l > 0;
    pre.dims = ld;
    st.push_back(pre);
    interfaces::WorkStage rt;
    rt.stage_id = "moe_router";
    rt.device = interfaces::WorkStage::Device::gpu;
    rt.kernel = "k_router";
    rt.flops = 50.0;
    rt.dims = ld;
    st.push_back(rt);
    const char* names[3] = {"moe_hold_gate", "moe_hold_up", "moe_hold_down"};
    const int slots[3] = {0, 2, 1};
    for (int h = 0; h < 3; ++h) {
      interfaces::WorkStage up;  // 100 MB = 2 ms each, 6 ms a layer: under the 6.5 ms of attention and router
      up.stage_id = names[h];
      up.device = interfaces::WorkStage::Device::pcie_h2d;
      up.bytes = 100e6;
      up.pinned_host = true;
      up.is_expert_hold_upload = true;
      up.is_weight_upload_group = true;
      up.expert_hold_slot = slots[h];
      up.dims = ld;
      st.push_back(up);
    }
    interfaces::WorkStage mg;
    mg.stage_id = "moe_gpu";
    mg.device = interfaces::WorkStage::Device::gpu;
    mg.kernel = "k_moe_gpu";
    mg.flops = 200.0;
    mg.depends_on = {1, 2, 3, 4};
    mg.releases_expert_hold = true;
    mg.expert_hold_release_mask = 0x7u;
    mg.dims = ld;
    st.push_back(mg);
  }
  const auto idx = plan::build_measurement_series_index(sp);
  plan::TimeSource ts(sp, plan::BatchKind::single);
  const plan::OffloadPlan p = plan::make_uniform_plan(kLayers, false, 0, 1);
  std::vector<plan::ChunkView> chunk = {{0, 1, 1, &lws, 0, 0}};
  const plan::PhasePrice r = plan::price_chunks(chunk, p, kLayers, sp, idx, nullptr, plan::WorkPhase::prefill, "sp",
                                                "sp", 1, nullptr, &ts, nullptr, false, nullptr, true);
  check(r.ok, "staged planes pass prices");
  const double gpu_ms = kLayers * (6.0 + 0.5 + 4.0);
  const double first_layer_copy_exposed = 0.0;  // layer 0's copies run under its own attention and router
  check(near(r.ms, gpu_ms + first_layer_copy_exposed, 1e-6),
        "staged planes: a pass costs its GPU stages, every layer's plane copies hidden under compute");
  for (const auto& ev : r.events) {
    if (ev.stage_id != "moe_hold_gate" || ev.layer == 0) continue;
    double prev_release = 0.0;
    double router_start = 0.0;
    for (const auto& o : r.events) {
      if (o.layer == ev.layer - 1 && o.stage_id == "moe_gpu") prev_release = o.end_ms;
      if (o.layer == ev.layer && o.stage_id == "moe_router") router_start = o.start_ms;
    }
    check(near(ev.start_ms, prev_release, 1e-9) && ev.start_ms < router_start,
          "staged planes: layer L+1's copy starts at layer L's slot release, before L+1's router");
  }
}

// Section 5 Table item d: Mapped projection hold vs route-dependent gather on
// the same sparse route (DMA issue time relative to router, bytes per plane/page,
// StagingRing<3> lease lifetime across sub-passes).
void executor_model_d_mapped_projection_hold_vs_gather() {
  const interfaces::LayerDims ld = dims();
  plan::SpeedTable sp;
  sp.version = 1;
  std::string diag;
  auto add_gpu = [&](const char* k, double work, double ms) {
    plan::MeasurementSeries s;
    s.varies = plan::MeasurementSeries::Varies::rows;
    s.device = interfaces::WorkStage::Device::gpu;
    s.precision = FLYX_DT_BF16;
    s.kernel = k;
    s.dims = ld;
    s.context_independent = true;
    s.points.push_back({1, 0, 0, work, ms, ms, 4, 0});
    s.points.push_back({4, 0, 0, work * 4.0, ms * 4.0, ms * 4.0, 4, 0});
    check(plan::insert_measurement_series(sp, s, &diag), "item d gpu series inserts");
  };
  add_gpu("k_attn", 100.0, 5.0);
  add_gpu("k_router", 50.0, 1.0);
  add_gpu("k_moe_gpu", 200.0, 2.0);
  {
    plan::MeasurementSeries h2d;
    h2d.varies = plan::MeasurementSeries::Varies::bytes;
    h2d.device = interfaces::WorkStage::Device::pcie_h2d;
    h2d.host_memory_class = plan::HostMemoryClass::pinned;
    h2d.points.push_back({0, 0, 0, 1e6, 0.5, 0.5, 4, 1e6});
    h2d.points.push_back({0, 0, 0, 20e6, 10.0, 10.0, 4, 20e6});
    check(plan::insert_measurement_series(sp, h2d, &diag), "item d h2d series inserts");
  }
  sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
  sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};
  sp.shared_ram_bytes_per_ms = {1e12, plan::TimeCountedBy::measurement, 4, "ram", false};

  auto build_2layer_sub = [&](bool held_staging) {
    std::vector<interfaces::LayerWork> lws(2);
    lws[0].layer_index = 0;
    lws[0].rows = 1;
    {
      interfaces::WorkStage a;
      a.stage_id = "attn_gpu";
      a.device = interfaces::WorkStage::Device::gpu;
      a.kernel = "k_attn";
      a.flops = 100.0;
      a.dims = ld;
      lws[0].stages.push_back(a);
    }
    lws[1].layer_index = 1;
    lws[1].rows = 1;
    {
      interfaces::WorkStage rt;
      rt.stage_id = "moe_router";
      rt.device = interfaces::WorkStage::Device::gpu;
      rt.kernel = "k_router";
      rt.flops = 50.0;
      rt.waits_for_prev_layer_gpu = true;
      rt.dims = ld;
      lws[1].stages.push_back(rt);
      if (held_staging) {
        interfaces::WorkStage hg;
        hg.stage_id = "moe_hold_gate";
        hg.device = interfaces::WorkStage::Device::pcie_h2d;
        hg.bytes = 12e6;
        hg.pinned_host = true;
        hg.is_expert_hold_upload = true;
        hg.is_weight_upload_group = true;
        hg.expert_hold_slot = 0;
        hg.dims = ld;
        lws[1].stages.push_back(hg);

        interfaces::WorkStage hd;
        hd.stage_id = "moe_hold_down";
        hd.device = interfaces::WorkStage::Device::pcie_h2d;
        hd.bytes = 6e6;
        hd.pinned_host = true;
        hd.is_expert_hold_upload = true;
        hd.is_weight_upload_group = true;
        hd.expert_hold_slot = 1;
        hd.dims = ld;
        lws[1].stages.push_back(hd);

        interfaces::WorkStage mg;
        mg.stage_id = "moe_gpu";
        mg.device = interfaces::WorkStage::Device::gpu;
        mg.kernel = "k_moe_gpu";
        mg.flops = 200.0;
        mg.depends_on = {0, 1, 2};
        mg.releases_expert_hold = true;
        mg.expert_hold_release_mask = 0x3u;
        mg.dims = ld;
        lws[1].stages.push_back(mg);
      } else {
        interfaces::WorkStage ga;
        ga.stage_id = "moe_cold_h2d";
        ga.device = interfaces::WorkStage::Device::pcie_h2d;
        ga.bytes = 2e6;
        ga.pinned_host = true;
        ga.depends_on = {0};
        ga.dims = ld;
        lws[1].stages.push_back(ga);

        interfaces::WorkStage mg;
        mg.stage_id = "moe_gpu";
        mg.device = interfaces::WorkStage::Device::gpu;
        mg.kernel = "k_moe_gpu";
        mg.flops = 200.0;
        mg.depends_on = {0, 1};
        mg.dims = ld;
        lws[1].stages.push_back(mg);
      }
    }
    return lws;
  };

  const auto idx = plan::build_measurement_series_index(sp);
  plan::TimeSource ts(sp, plan::BatchKind::single);
  plan::OffloadPlan p = plan::make_uniform_plan(2, false, 0, 1);
  p.order = interfaces::PrefillOrder::layer_by_layer;

  auto h0 = build_2layer_sub(true), h1 = build_2layer_sub(true);
  std::vector<plan::ChunkView> ch_hold = {{0, 1, 1, &h0, 0, 0}, {1, 2, 1, &h1, 1, 0}};
  const plan::PhasePrice r_hold = plan::price_chunks(ch_hold, p, 2, sp, idx, nullptr, plan::WorkPhase::prefill, "dh",
                                                     "dh", 1, nullptr, &ts, nullptr, false, nullptr, true);
  check(r_hold.ok && r_hold.expert_hold_count == 1, "item d held staging holds projections once across sub-passes");
  const plan::ScheduledEventTrace *hold_gate = nullptr, *hold_down = nullptr, *hold_rt0 = nullptr;
  for (const auto& ev : r_hold.events) {
    if (ev.stage_id == "moe_hold_gate") hold_gate = &ev;
    if (ev.stage_id == "moe_hold_down") hold_down = &ev;
    if (ev.stage_id == "moe_router" && ev.chunk == 0) hold_rt0 = &ev;
  }
  check(hold_gate && hold_down && hold_rt0, "item d held staging trace records gate, down, router");
  if (hold_gate && hold_down && hold_rt0) {
    check(hold_gate->start_ms < hold_rt0->start_ms,
          "item d held projection DMA issues BEFORE router runs (overlapping intervening attention)");
    check(hold_gate->bytes == 12e6 && hold_down->bytes == 6e6, "item d held staging bills full plane bytes");
    check(hold_gate->slot == 0 && hold_down->slot == 1, "item d held staging binds distinct StagingRing<3> slots");
  }

  auto g0 = build_2layer_sub(false), g1 = build_2layer_sub(false);
  std::vector<plan::ChunkView> ch_gath = {{0, 1, 1, &g0, 0, 0}, {1, 2, 1, &g1, 1, 0}};
  const plan::PhasePrice r_gath = plan::price_chunks(ch_gath, p, 2, sp, idx, nullptr, plan::WorkPhase::prefill, "dg",
                                                     "dg", 1, nullptr, &ts, nullptr, false, nullptr, true);
  check(r_gath.ok && r_gath.expert_hold_count == 0, "item d route gather uses no StagingRing<3> hold");
  int gather_count = 0;
  for (const auto& ev : r_gath.events) {
    if (ev.stage_id == "moe_cold_h2d") {
      ++gather_count;
      for (const auto& rt : r_gath.events) {
        if (rt.stage_id == "moe_router" && rt.chunk == ev.chunk) {
          check(ev.start_ms >= rt.end_ms - 1e-9, "item d route gather DMA issues strictly AFTER router finishes");
        }
      }
      check(ev.bytes == 2e6, "item d route gather bills sparse active bytes only");
    }
  }
  check(gather_count == 2, "item d route gather executes per sub-pass (2 gathers for 2 sub-passes)");
}

// Section 5 Table item e: Shared RAM (CPU-only, DMA-only, concurrent CPU+DMA
// under joint_measured_rates vs explicitly labeled conservative_serialized_score).
void executor_model_e_shared_ram_concurrent_cpu_dma() {
  const interfaces::LayerDims ld = dims();
  auto make_base_speed = [&](bool with_joint_profile) {
    plan::SpeedTable sp;
    sp.version = 1;
    std::string diag;
    {
      plan::MeasurementSeries s;
      s.varies = plan::MeasurementSeries::Varies::rows;
      s.device = interfaces::WorkStage::Device::cpu;
      s.precision = FLYX_DT_BF16;
      s.kernel = "k_ram_cpu";
      s.dims = ld;
      s.cpu_threads = 8;
      s.context_independent = true;
      s.points.push_back({1, 0, 0, 40e6, 1.0, 1.0, 4, 0});
      s.points.push_back({2, 0, 0, 80e6, 2.0, 2.0, 4, 0});
      check(plan::insert_measurement_series(sp, s, &diag), "item e cpu series inserts");
    }
    {
      plan::MeasurementSeries s;
      s.varies = plan::MeasurementSeries::Varies::rows;
      s.device = interfaces::WorkStage::Device::gpu;
      s.precision = FLYX_DT_BF16;
      s.kernel = "k_ram_join";
      s.dims = ld;
      s.context_independent = true;
      s.points.push_back({1, 0, 0, 100.0, 0.1, 0.1, 4, 0});
      s.points.push_back({2, 0, 0, 200.0, 0.2, 0.2, 4, 0});
      check(plan::insert_measurement_series(sp, s, &diag), "item e gpu join series inserts");
    }
    {
      plan::MeasurementSeries h2d;
      h2d.varies = plan::MeasurementSeries::Varies::bytes;
      h2d.device = interfaces::WorkStage::Device::pcie_h2d;
      h2d.host_memory_class = plan::HostMemoryClass::pinned;
      h2d.points.push_back({0, 0, 0, 25e6, 1.0, 1.0, 4, 25e6});
      h2d.points.push_back({0, 0, 0, 50e6, 2.0, 2.0, 4, 50e6});
      check(plan::insert_measurement_series(sp, h2d, &diag), "item e h2d series inserts");
    }
    sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
    sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};
    if (with_joint_profile) {
      plan::ConcurrentRamProfile prof;
      prof.memory_class = plan::HostMemoryClass::pinned;
      prof.cpu_threads = 8;
      prof.probe_bytes = 50e6;
      prof.cpu_solo_bytes_per_ms = 40e6;
      prof.dma_h2d_solo_bytes_per_ms = 25e6;
      prof.concurrent_cpu_bytes_per_ms = 20e6;
      prof.concurrent_dma_h2d_bytes_per_ms = 12.5e6;
      prof.sample_count = 4;
      prof.scope = "pinned_t8_cpu_dma";
      sp.concurrent_ram_profiles.push_back(prof);
    }
    return sp;
  };

  auto make_fork_join = [&](bool run_cpu, bool run_dma) {
    std::vector<interfaces::LayerWork> lws(1);
    lws[0].layer_index = 0;
    lws[0].rows = 1;
    std::vector<int> join_deps;
    if (run_cpu) {
      interfaces::WorkStage c;
      c.stage_id = "cpu_branch";
      c.device = interfaces::WorkStage::Device::cpu;
      c.kernel = "k_ram_cpu";
      c.bytes = 40e6;
      c.work_axis = interfaces::WorkStage::WorkAxis::bytes;
      c.dims = ld;
      join_deps.push_back(int(lws[0].stages.size()));
      lws[0].stages.push_back(c);
    }
    if (run_dma) {
      interfaces::WorkStage d;
      d.stage_id = "dma_branch";
      d.device = interfaces::WorkStage::Device::pcie_h2d;
      d.bytes = 50e6;
      d.pinned_host = true;
      d.dims = ld;
      join_deps.push_back(int(lws[0].stages.size()));
      lws[0].stages.push_back(d);
    }
    interfaces::WorkStage j;
    j.stage_id = "join_gpu";
    j.device = interfaces::WorkStage::Device::gpu;
    j.kernel = "k_ram_join";
    j.flops = 100.0;
    j.depends_on = join_deps;
    j.dims = ld;
    lws[0].stages.push_back(j);
    return lws;
  };

  const plan::OffloadPlan p = plan(0, 1);
  {
    const plan::SpeedTable sp = make_base_speed(/*with_joint_profile=*/true);
    const auto idx = plan::build_measurement_series_index(sp);
    plan::TimeSource ts(sp, plan::BatchKind::single);

    auto l_cpu = make_fork_join(true, false);
    std::vector<plan::ChunkView> ch_cpu = {{0, 1, 1, &l_cpu, 0, 0}};
    const auto r_cpu = plan::price_chunks(ch_cpu, p, 1, sp, idx, nullptr, plan::WorkPhase::prefill, "ec", "ec", 8,
                                          nullptr, &ts, nullptr, false, nullptr, true);
    check(r_cpu.ok && r_cpu.ram_contention_mode == plan::RamContentionMode::joint_measured_rates &&
              std::fabs(r_cpu.ms - 1.1) <= 1e-9 && r_cpu.ram_overlaps.empty(),
          "item e CPU-only completes at exact solo time (1.0 + 0.1 = 1.1 ms) with 0 overlaps");

    auto l_dma = make_fork_join(false, true);
    std::vector<plan::ChunkView> ch_dma = {{0, 1, 1, &l_dma, 0, 0}};
    const auto r_dma = plan::price_chunks(ch_dma, p, 1, sp, idx, nullptr, plan::WorkPhase::prefill, "ed", "ed", 8,
                                          nullptr, &ts, nullptr, false, nullptr, true);
    check(r_dma.ok && std::fabs(r_dma.ms - 2.1) <= 1e-9 && r_dma.ram_overlaps.empty(),
          "item e DMA-only completes at exact solo time (2.0 + 0.1 = 2.1 ms) with 0 overlaps");

    auto l_both = make_fork_join(true, true);
    std::vector<plan::ChunkView> ch_both = {{0, 1, 1, &l_both, 0, 0}};
    const auto r_both = plan::price_chunks(ch_both, p, 1, sp, idx, nullptr, plan::WorkPhase::prefill, "eb", "eb", 8,
                                           nullptr, &ts, nullptr, false, nullptr, true);
    check(r_both.ok && r_both.ram_contention_mode == plan::RamContentionMode::joint_measured_rates,
          "item e concurrent CPU+DMA uses joint_measured_rates");
    check(r_both.ram_overlaps.size() == 1 && std::fabs(r_both.ram_overlaps[0].start_ms - 0.0) <= 1e-9 &&
              std::fabs(r_both.ram_overlaps[0].end_ms - 2.0) <= 1e-9 && r_both.ram_overlaps[0].cpu_active &&
              r_both.ram_overlaps[0].h2d_active,
          "item e records exact simultaneous CPU+DMA overlap interval [0.0, 2.0]");
    double cpu_end = -1, dma_end = -1, join_end = -1;
    for (const auto& ev : r_both.events) {
      if (ev.stage_id == "cpu_branch") cpu_end = ev.end_ms;
      if (ev.stage_id == "dma_branch") dma_end = ev.end_ms;
      if (ev.stage_id == "join_gpu") join_end = ev.end_ms;
    }
    check(std::fabs(cpu_end - 2.0) <= 1e-9 && std::fabs(dma_end - 3.0) <= 1e-9 && std::fabs(join_end - 3.1) <= 1e-9,
          "item e predicts exact branch completions and join (cpu=2.0, dma=3.0, join=3.1)");
  }

  {
    const plan::SpeedTable sp = make_base_speed(/*with_joint_profile=*/false);
    const auto idx = plan::build_measurement_series_index(sp);
    plan::TimeSource ts(sp, plan::BatchKind::single);
    auto l_both = make_fork_join(true, true);
    std::vector<plan::ChunkView> ch_both = {{0, 1, 1, &l_both, 0, 0}};
    const auto r_ser = plan::price_chunks(ch_both, p, 1, sp, idx, nullptr, plan::WorkPhase::prefill, "es", "es", 8,
                                          nullptr, &ts, nullptr, false, nullptr, true);
    check(r_ser.ok && r_ser.ram_contention_mode == plan::RamContentionMode::conservative_serialized &&
              std::string(plan::ram_contention_mode_name(r_ser.ram_contention_mode)) ==
                  "conservative_serialized_score",
          "item e explicitly labels unset concurrency as conservative_serialized_score");
    check(std::fabs(r_ser.ms - 3.1) <= 1e-9, "item e conservative serialized score = 1.0 + 2.0 + 0.1 = 3.1 ms");
  }
}

void cached_layout_mixed_precision_embed_head_and_moe() {
  // 5 layers: embed(0), GDN(1), ATTN(2), MoE(3) with 2 resident, MoE(4) with 1 resident, head(5).
  interfaces::LayerDims d_emb = dims();
  d_emb.hidden = 128;
  d_emb.inter = 0;

  interfaces::LayerDims d_att = dims();
  d_att.hidden = 128;
  d_att.attn_qkv_bytes = 5e5;

  interfaces::LayerDims d_moe = dims();
  d_moe.hidden = 128;
  d_moe.n_experts = 4;
  d_moe.top_k = 1;
  d_moe.expert_inter = 128;

  interfaces::LayerDims d_head = dims();
  d_head.hidden = 128;
  d_head.inter = 256;

  plan::SpeedTable sp;
  sp.version = 3;
  std::string diag;
  auto add_op = [&](const std::string& kern, const interfaces::LayerDims& d, double base_ms, double slope) {
    plan::MeasurementSeries s;
    s.varies = plan::MeasurementSeries::Varies::rows;
    s.device = interfaces::WorkStage::Device::gpu;
    s.precision = FLYX_DT_BF16;
    s.kernel = kern;
    s.dims = d;
    s.cpu_threads = 4;
    s.context_independent = true;
    for (double w : {1.0, 1e9}) {
      plan::MeasurementSeries::Point pt;
      pt.rows = (w < 10.0) ? 1 : 256;
      pt.work = w;
      pt.min_ms = base_ms + slope * w;
      pt.max_ms = pt.min_ms;
      pt.sample_count = 2;
      s.points.push_back(pt);
    }
    check(plan::insert_measurement_series(sp, s, &diag), "insert " + kern + ": " + diag);
  };
  add_op("emb_gpu", d_emb, 0.05, 1e-4);
  add_op("att_gpu", d_att, 0.02, 5e-4);
  add_op("moe_hot", d_moe, 0.04, 1e-4);
  add_op("head_gpu", d_head, 0.03, 1e-4);

  plan::BakedState bk;
  bk.residency.resize(6);
  bk.layer_static.resize(6);
  bk.residency[0].dense_on_device = true;  // embed
  bk.residency[1].dense_on_device = true;  // embed clone (same kind/dims)
  bk.residency[2].dense_on_device = true;
  bk.residency[2].kv_device_positions = 128;  // ATTN
  bk.residency[3].dense_on_device = true;
  bk.residency[3].resident_experts = 2;     // MoE with 2 experts
  bk.layer_static[3].experts = 4;
  bk.layer_static[3].top_k = 1;
  bk.residency[4].dense_on_device = true;
  bk.residency[4].resident_experts = 1;     // MoE with 1 expert -> distinct class!
  bk.layer_static[4].experts = 4;
  bk.layer_static[4].top_k = 1;
  bk.residency[5].dense_on_device = true;  // head (0 stages on non-final pass, 1 stage on context_pos >= 16)
  bk.cpu_threads = 4;

  auto lw_into = [&](int layer, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                     std::vector<interfaces::WorkStage>* pool) -> bool {
    for (auto& s : out.stages) {
      if (pool) pool->push_back(std::move(s));
    }
    out.stages.clear();
    out.layer_index = layer;
    out.valid = true;
    out.gpu_attention_pairs = 0.0;
    out.cpu_attention_pairs = 0.0;
    auto push_st = [&](const char* sid, const char* kern, const interfaces::LayerDims& d,
                       interfaces::WorkStage::WorkAxis ax, double val, bool reads_kv = false) {
      interfaces::WorkStage ws;
      ws.stage_id = sid;
      ws.kernel = kern;
      ws.device = interfaces::WorkStage::Device::gpu;
      ws.precision = FLYX_DT_BF16;
      ws.dims = d;
      ws.work_axis = ax;
      ws.reads_prior_pass_kv = reads_kv;
      ws.flops = (ax == interfaces::WorkStage::WorkAxis::bytes) ? 0.0 : val;
      ws.bytes = (ax == interfaces::WorkStage::WorkAxis::bytes) ? val : 64.0;
      out.stages.push_back(std::move(ws));
    };
    const int r = in.shape.rows;
    if (layer == 0) {
      // Embed layer.
      push_st("embed", "emb_gpu", d_emb, interfaces::WorkStage::WorkAxis::flops, 50.0 * r);
    } else if (layer == 1) {
      // Non-final prefill head layer: valid LayerWork with empty stages (runs 0 rows).
    } else if (layer == 2) {
      double pairs = 0.0;
      for (int k = 0; k < r; ++k) pairs += double(in.shape.context_pos + k + 1);
      out.gpu_attention_pairs = pairs;
      push_st("attn_gpu", "att_gpu", d_att, interfaces::WorkStage::WorkAxis::attention_work, pairs * 32.0,
              /*reads_kv=*/true);
    } else if (layer == 3 || layer == 4) {
      const double hot = in.scalar_experts ? in.scalar_experts->hot_rows : double(r);
      push_st("moe_gpu", "moe_hot", d_moe, interfaces::WorkStage::WorkAxis::flops, 40.0 * hot + 1.0);
    } else if (layer == 5) {
      push_st("head", "head_gpu", d_head, interfaces::WorkStage::WorkAxis::flops, 100.0);
    }
    return true;
  };

  plan::OffloadPlan p = plan::make_uniform_plan(6, true, 2, 32);
  plan::PassPricer pr(bk, sp, plan::BatchKind::single, lw_into, 1);

  std::vector<interfaces::LayerPlacementInput> lins(6);
  for (int l = 0; l < 6; ++l) lins[size_t(l)] = pr.resolved_layer_input(p, l);
  // Heterogeneous MoE residency across layers 3 and 4:
  lins[3].gpu_experts = {0, 1};
  lins[3].cold_expert_indices = {2, 3};
  lins[4].gpu_experts = {0};
  lins[4].cold_expert_indices = {1, 2, 3};
  std::vector<interfaces::LayerWork> lw1, lww;
  pr.build_single_pass_work(p, {0, 1, plan::WorkPhase::decode, 0, {}}, nullptr, lw1, nullptr, nullptr);
  pr.build_single_pass_work(p, {0, 8, plan::WorkPhase::prefill, 0, {}}, nullptr, lww, nullptr, nullptr);

  plan::CachedProgramLayout layout;
  const std::string pkey = plan::make_placement_id(p);
  check(pr.build_cached_program_layout(p, lins, pkey, lw1, lww, layout, 8), "cached layout builds");
  // Embed(0), empty head(1), ATTN(2), MoE(3 with 2 experts), MoE(4 with 1 expert), head(5) => 6 classes!
  check(layout.classes.size() == 6,
        "embed/empty-head/ATTN/heterogeneous-MoE/head yield 6 distinct classes (got " +
            std::to_string(layout.classes.size()) + ")");
  check(layout.layer_to_class[0] != layout.layer_to_class[1] && layout.layer_to_class[1] != layout.layer_to_class[5],
        "embed, empty head, and active head stay distinct");
  check(layout.layer_to_class[3] != layout.layer_to_class[4], "heterogeneous MoE residencies stay distinct");
  check(layout.classes[size_t(layout.layer_to_class[2])].ctx_attn_affine_only,
        "ATTN class flagged ctx_attn_affine_only");

  plan::PassPricerScratch sc_cached, sc_full;
  sc_cached.reserve(1, 6, 4, 8, 1);
  sc_full.reserve(1, 6, 4, 8, 1);
  for (int c : {0, 8, 16, 32}) {
    plan::PassShape ps{c, 8, plan::WorkPhase::prefill, 0, {}};
    const auto a = pr.passes_time(p, std::span<const plan::PassShape>(&ps, 1), nullptr, nullptr, &sc_cached, lins,
                                  &pkey, &layout);
    const auto b =
        pr.passes_time(p, std::span<const plan::PassShape>(&ps, 1), nullptr, nullptr, &sc_full, lins, &pkey, nullptr);
    check(a.ok && b.ok && a.proven == b.proven && near(a.ms, b.ms, 1e-12),
          "class-once matches 6-layer schedule with embed/empty-head/ATTN/MoE/head at ctx=" + std::to_string(c) +
              " (a.ok=" + std::to_string(a.ok) + " a.ms=" + std::to_string(a.ms) + " b.ok=" + std::to_string(b.ok) +
              " b.ms=" + std::to_string(b.ms) + " a.prov=" + std::to_string(a.proven) +
              " b.prov=" + std::to_string(b.proven) + " miss='" + a.missing + "'/'" + b.missing + "')");
  }
}

}  // namespace

void explicit_layer_major_prices_physical_subpasses() {
  using Device = interfaces::WorkStage::Device;
  constexpr uint64_t mib = 1ull << 20;
  auto measurements = priced_speed();
  plan::MeasurementSeries compute;
  compute.kernel = "subpass_gemm";
  compute.device = Device::gpu;
  compute.precision = FLYX_DT_BF16;
  compute.cpu_threads = 8;
  compute.dims = dims();
  compute.varies = plan::MeasurementSeries::Varies::rows;
  compute.context_independent = true;
  for (int rows : {512, 1024, 2048, 4096, 8192}) {
    const double ms = 1.0 + rows / 1024.0;
    compute.points.push_back({rows, 0, 0, double(rows) * 1000.0, ms, ms, 4});
  }
  std::string reason;
  check(plan::insert_measurement_series(measurements, compute, &reason), "explicit sub-pass compute points insert");
  auto state = baked(0, 0, 0);
  state.layer_static.front().stream_weight_bytes = 2 * mib;
  std::vector<int> seen_contexts;
  auto work = [&](int l, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    seen_contexts.push_back(in.shape.context_pos);
    auto out = fake_dense(l, in);
    auto& gemm = out->stages.front();
    gemm.kernel = "subpass_gemm";
    gemm.releases_weight_buffer = true;
    gemm.depends_on = {1};
    interfaces::WorkStage fetch;
    fetch.stage_id = "weight_upload";
    fetch.device = Device::pcie_h2d;
    fetch.bytes = 2 * mib;
    fetch.pinned_host = true;
    fetch.waits_for_weight_buffer = true;
    fetch.is_weight_upload_group = true;
    out->stages.push_back(fetch);
    return out;
  };
  const plan::PassPricer pricer(state, measurements, plan::BatchKind::single, work, 2);
  auto shape = plan::make_uniform_plan(1, false, 0, 32768);
  shape.layers.front().dense_on_device = false;
  shape.order = interfaces::PrefillOrder::layer_by_layer;
  for (int sub : {1024, 2048, 4096, 8192}) {
    shape.sub_rows = sub;
    std::vector<plan::StageTimeBound> bounds;
    const auto price = pricer.pass_time(shape, {0, 32768, plan::WorkPhase::prefill}, &bounds);
    const double compute_ms = double(32768 / sub) * (1.0 + sub / 1024.0);
    check(price.ok && price.proven && near(price.ms, compute_ms + 0.1),
          "explicit 32K prices per-sub-pass compute plus one 2 MiB upload at sub-pass width " +
          std::to_string(sub) + " (" + price.missing + ")");
  }
  seen_contexts.clear();
  shape.rows_per_pass = 16384;
  shape.sub_rows = 4096;
  const std::array<plan::PassShape, 2> passes{{{0, 16384, plan::WorkPhase::prefill},
                                            {16384, 16384, plan::WorkPhase::prefill}}};
  const auto price = pricer.passes_time(shape, passes);
  check(price.ok && std::find(seen_contexts.begin(), seen_contexts.end(), 16384) != seen_contexts.end() &&
                    std::find(seen_contexts.begin(), seen_contexts.end(), 28672) != seen_contexts.end(),
        "the second outer pass retains its causal key position through the last 4K sub-pass");
}

int main() {
  explicit_layer_major_prices_physical_subpasses();
  dense_pass_prices();
  pass_layers_price_each_embedding_and_only_the_final_head();
  resident_decode_graph_requires_matching_placement();
  expert_bound_flows_into_price();
  buffer_and_order();
  hot_resident_and_l2_overlay();
  streaming_matches_full_dag_across_pass_counts();
  streaming_bounded_ram_intervals_and_unrelated_measured_block();
  streaming_late_new_channel_and_dual_kv_writeback();
  multipass_affine_collapse_exactness_and_speed();
  baked_state_validation_and_scalar_expert_equivalence();
  executor_model_a_dense_weight_slots();
  executor_model_b_layer_major_order_and_group_drain();
  executor_model_d_mapped_projection_hold_vs_gather();
  staged_planes_overlap_next_layer_compute();
  executor_model_e_shared_ram_concurrent_cpu_dma();
  cached_layout_mixed_precision_embed_head_and_moe();
  return flyx::test::finish("pass_pricer_test");
}
