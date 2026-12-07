// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Scenario B (bus contention on Qwen3.8 at ~300K tokens) CPU acceptance
// tests: P1 all-class shared-queue T(w), P3 R0 whole low-bit-copy items,
// P4 joint H2D+D2H demand/refusal, P5 per-class bus summary, and the
// layer_inputs forwarding of the Scenario B staging knobs.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "core/plan/baked_state.h"
#include "core/plan/layer_inputs.h"
#include "core/plan/layout_generator.h"
#include "core/plan/offload_plan.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/plan_facts.h"
#include "core/plan/plan_trace.h"
#include "core/plan/speed_table.h"
#include "core/plan/stage_schedule.h"
#include "core/plan/time_source.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

constexpr uint64_t kMB = 1ull << 20;

bool near(double a, double b, double eps = 1e-9) {
  return std::fabs(a - b) <= eps * std::max(1.0, std::fabs(b));
}

plan::SpeedTableValue make_stv(double val) {
  plan::SpeedTableValue v;
  v.value = val;
  v.counted_by = plan::TimeCountedBy::measurement;
  v.sample_count = 4;
  v.spread_ms = 0.0;
  return v;
}

plan::MeasurementSeries::Point make_pt(double work, double ms, int rows = 1, double bytes = 0.0) {
  plan::MeasurementSeries::Point p;
  p.rows = rows;
  p.bytes = bytes;
  p.work = work;
  p.min_ms = ms;
  p.max_ms = ms;
  p.sample_count = 4;
  return p;
}

// PCIe H2D+D2H pinned series at 50 GB/s with a 0.01 ms alpha, plus zero fixed
// costs and generous residency points (ranking only needs transfers here).
void setup_bus_series(plan::SpeedTable& st) {
  st.copy_start_ms = make_stv(0.0);
  st.sync_ms = make_stv(0.0);
  st.graph_capture_ms = make_stv(1.0);
  std::string diag;
  for (const auto dir :
       {interfaces::WorkStage::Device::pcie_h2d, interfaces::WorkStage::Device::pcie_d2h}) {
    plan::MeasurementSeries ms;
    ms.varies = plan::MeasurementSeries::Varies::bytes;
    ms.batch = plan::BatchKind::single;
    ms.device = dir;
    ms.host_memory_class = plan::HostMemoryClass::pinned;
    // Tiny activation point pins the alpha intercept; the ladder then covers
    // Scenario B transfer sizes (copies, KV, refinement at full context).
    ms.points = {make_pt(512, 0.01 + 512 / (50.0 * kMB), 0, 512),
                 make_pt(1e5, 0.01 + 1e5 / (50.0 * kMB), 0, 1e5),
                 make_pt(1e11, 0.01 + 1e11 / (50.0 * kMB), 0, 1e11)};
    check(plan::insert_measurement_series(st, ms, &diag), "insert bus series");
  }
  plan::record_residency_point(st, plan::ResidencySeries::Direction::shrink, 1e6, 0.05, 0.05, 4, nullptr);
  plan::record_residency_point(st, plan::ResidencySeries::Direction::grow, 1e6, 0.10, 0.10, 4, nullptr);
}

interfaces::LayerDims scen_dims() {
  interfaces::LayerDims d;
  d.hidden = 512;
  d.inter = 1024;
  d.n_heads = 8;
  d.n_kv = 2;
  d.head_dim = 64;
  return d;
}

// Fake Scenario B layer: one GPU compute stage (fake_gemm, rows-flops) plus,
// from the placement, the exact H2D/D2H stages the real layer_work emits:
// streamed weight upload, host KV reads, copy staging + refinement, and the
// new-KV D2H write-back.
std::optional<interfaces::LayerWork> fake_scenb(int layer, const interfaces::LayerWorkInput& in) {
  interfaces::LayerWork w;
  w.layer_index = in.layer_index;
  w.rows = in.shape.rows;
  w.context_pos = in.shape.context_pos;
  w.valid = true;
  w.routing_counted_by = interfaces::BytesCountedBy::bound;
  w.access_pattern_counted_by = interfaces::BytesCountedBy::bound;
  w.gpu_pcie_kv_counted_by = interfaces::BytesCountedBy::bound;
  w.cpu_ram_kv_counted_by = interfaces::BytesCountedBy::bound;
  int dep = -1;
  auto emit = [&](const char* id, interfaces::WorkStage::Device dev, double bytes, double flops,
                  const char* kernel) -> int {
    interfaces::WorkStage s;
    s.stage_id = id;
    s.device = dev;
    s.precision = FLYX_DT_BF16;
    s.kernel = kernel;
    s.bytes = bytes;
    s.flops = flops;
    s.dims = scen_dims();
    s.work_axis = flops > 0 ? interfaces::WorkStage::WorkAxis::flops
                            : interfaces::WorkStage::WorkAxis::bytes;
    if (dev == interfaces::WorkStage::Device::pcie_h2d ||
        dev == interfaces::WorkStage::Device::pcie_d2h) {
      s.needs_copy_start = bytes > 0;
    }
    if (dep >= 0) s.depends_on.push_back(dep);
    w.stages.push_back(s);
    return int(w.stages.size()) - 1;
  };
  if (in.placement.stream_weights && in.placement.weight_upload_bytes) {
    dep = emit("weight_upload", interfaces::WorkStage::Device::pcie_h2d,
               *in.placement.weight_upload_bytes, 0, "");
  }
  const double kv_row = in.placement.kv_bytes_per_pos > 0 ? in.placement.kv_bytes_per_pos : 64.0;
  const int64_t dev = std::max(0, in.placement.gpu_kv_positions);
  const int64_t pre_existing = int64_t(in.shape.context_pos);
  const int64_t hosted = std::max<int64_t>(0, pre_existing - dev);
  if (hosted > 0) {
    emit("kv_host_h2d", interfaces::WorkStage::Device::pcie_h2d, double(hosted) * kv_row, 0, "");
  }
  if (in.placement.has_host_kv_copy && in.placement.host_kv_copy_bytes_per_pos > 0.0 && hosted > 0) {
    const int chunks = std::max(1, in.placement.copy_chunks);
    const double scan = double(hosted) * in.placement.host_kv_copy_bytes_per_pos;
    for (int c = 0; c < chunks; ++c) {
      const int cs = emit(c == 0 ? "copy_stage_h2d" : ("copy_stage_h2d_" + std::to_string(c)).c_str(),
                          interfaces::WorkStage::Device::pcie_h2d, scan / double(chunks), 0, "");
      if (c > 0 && in.placement.copy_ring_slots > 0) w.stages[size_t(cs)].depends_on.push_back(cs - 1);
    }
    if (in.placement.refine_pairs_per_row > 0.0 && in.shape.rows > 0) {
      emit("refine_fetch_h2d", interfaces::WorkStage::Device::pcie_h2d,
           in.placement.refine_pairs_per_row * double(in.shape.rows) * kv_row, 0, "");
    }
  }
  const int gpu = emit("fake_gemm", interfaces::WorkStage::Device::gpu, 0,
                       double(in.shape.rows) * 1e6, "fake_gemm");
  (void)gpu;
  if (in.placement.write_kv_to_host && in.shape.rows > 0) {
    emit("kv_writeback_host", interfaces::WorkStage::Device::pcie_d2h, double(in.shape.rows) * kv_row, 0,
         "");
  }
  (void)layer;
  return w;
}

void add_fake_compute(plan::SpeedTable& st) {
  plan::MeasurementSeries s;
  s.varies = plan::MeasurementSeries::Varies::rows;
  s.batch = plan::BatchKind::single;
  s.device = interfaces::WorkStage::Device::gpu;
  s.precision = FLYX_DT_BF16;
  s.kernel = "fake_gemm";
  s.dims = scen_dims();
  s.context_independent = true;
  for (int r : {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024}) {
    s.points.push_back(make_pt(1e6 * r, 0.05 + 0.002 * r, r, 1e6 * r));
  }
  std::string diag;
  check(plan::insert_measurement_series(st, s, &diag), "insert fake compute: " + diag);
}

// Four-layer Scenario B facts: 4 MB dense each, KV 4 KB/pos, copy 1 KB/pos,
// 8 refine pairs/row. VRAM budget and workspace leave a real choice.
plan::PlanFacts scen_facts() {
  plan::PlanFacts facts;
  facts.memory.version = 1;
  facts.memory.vram_budget_bytes = 64 * kMB;
  facts.memory.ring_slot_bytes = 4 * kMB;
  facts.memory.weight_buffer_slots = 2;
  facts.memory.workspaces = {{512, interfaces::PrefillOrder::pass_by_pass, 8 * kMB},
                             {1, interfaces::PrefillOrder::pass_by_pass, 1 * kMB}};
  facts.memory.max_ctx = 8192;
  facts.memory.kv_chunk_positions = 1024;
  facts.memory.decode_draft_cap_rows = 1;
  facts.memory.layers.resize(4);
  for (int l = 0; l < 4; ++l) {
    auto& lm = facts.memory.layers[size_t(l)];
    lm.kind = interfaces::LayerKind::transformer;
    lm.layer_index = l;
    lm.dense_bytes = 4 * kMB;
    lm.has_kv = true;
    lm.kv_bytes_per_pos = 4096;
    lm.host_copy_bytes_per_pos = 1024;
    lm.refine_pairs_per_row = 8.0;
  }
  facts.abilities.move_whole_layer_at_runtime = true;
  facts.abilities.per_layer_expert_counts = true;
  facts.abilities.kernel_widths = {512};
  facts.abilities.supported_orders = {interfaces::PrefillOrder::pass_by_pass};
  setup_bus_series(facts.speed_table);
  add_fake_compute(facts.speed_table);
  return facts;
}

struct ScenState {
  plan::PlanState state;
  std::vector<plan::SessionKv> sessions;
};

ScenState scen_state(int filled, int dev_pos, bool copy_on_device) {
  ScenState out;
  out.state.residency.assign(4, plan::LayerResidency{false, 0, dev_pos, copy_on_device});
  out.state.session_kv_layouts = {std::vector<int>(4, dev_pos)};
  out.sessions = {plan::SessionKv{0, filled, 0}};
  out.state.session_kv.sessions = out.sessions;
  return out;
}

// P1: all H2D classes share the one queue in B_bus/T(w).
void shared_queue_sums_all_classes() {
  auto facts = scen_facts();
  facts.forced_resident_layers = 0;  // stream every dense layer
  auto scen = scen_state(3000, 1000, false);
  auto& state = scen.state;
  const plan::WorkKey key = plan::make_single_key(512, 0);
  plan::SplitInput split;
  auto lays = plan::LayoutGenerator::layouts(facts, state, key, split);
  check(!lays.empty(), "Scenario B unit generates a layout");
  const auto& lay = lays.front();
  check(lay.transfer_ms.has_value(), "all-class T(w) priced from measured series");
  // Pre-existing hosted context: 3000 - 1000 = 2000 positions/layer.
  const plan::TimeSource time(facts.speed_table, plan::BatchKind::single);
  const double per_pass_h2d = 4.0 * 4 * kMB +  // dense weights every pass
                              4.0 * 2000.0 * 4096.0 +  // exact KV past the boundary
                              4.0 * 2000.0 * 1024.0 +  // low-bit copy staging
                              4.0 * 8.0 * 512.0 * 4096.0;  // refinement pairs
  const auto want = time.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d,
                                          plan::HostMemoryClass::pinned, per_pass_h2d);
  check(want.ok && near(*lay.transfer_ms, want.ms),
        "T(w) equals the single-queue price of ALL H2D classes (got " +
            std::to_string(lay.transfer_ms.value_or(-1)) + " want " + std::to_string(want.ms) + ")");
  check(lay.bus_bytes_per_pass == uint64_t(std::ceil(per_pass_h2d)),
        "bus_bytes_per_pass counts every H2D class");
  // A longer unit at the same width prices the same per-pass T(w): the
  // ranking-time price is per pass, not per unit (spec section 3).
  const plan::WorkKey key2 = plan::make_single_key(2048, 0);
  auto lays2 = plan::LayoutGenerator::layouts(facts, state, key2, split);
  check(!lays2.empty() && lays2.front().transfer_ms.has_value() &&
            near(*lays2.front().transfer_ms, *lay.transfer_ms),
        "T(w) is per-pass: 4 passes price like 1 pass at the same width");
  // Fresh context holds no pre-existing host KV: nothing to stage.
  auto fresh_scen = scen_state(0, 0, false);
  auto& fresh_state = fresh_scen.state;
  const plan::WorkKey key3 = plan::make_single_key(512, 0);
  auto lays3 = plan::LayoutGenerator::layouts(facts, fresh_state, key3, split);
  const auto want_w = time.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d,
                                            plan::HostMemoryClass::pinned, 4.0 * 4 * kMB);
  check(!lays3.empty() && lays3.front().transfer_ms.has_value() &&
            near(*lays3.front().transfer_ms, want_w.ms),
        "fresh context stages no KV or copies: T(w) is weights alone");
  // Copies resident on device: no copy staging, same KV.
  auto dev_scen = scen_state(3000, 1000, true);
  auto& dev_state = dev_scen.state;
  auto lays4 = plan::LayoutGenerator::layouts(facts, dev_state, key, split);
  const double dev_h2d =
      4.0 * 4 * kMB + 4.0 * 2000.0 * 4096.0 + 4.0 * 8.0 * 512.0 * 4096.0;
  const auto want_d = time.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d,
                                            plan::HostMemoryClass::pinned, dev_h2d);
  check(!lays4.empty() && lays4.front().transfer_ms.has_value() &&
            near(*lays4.front().transfer_ms, want_d.ms),
        "device-resident copies drop out of B_bus");
}

// P3: whole low-bit copies compete in R0; exact KV ranks first on ties.
void decode_layout_ranks_low_bit_copies() {
  plan::PlanFacts facts;
  facts.memory.vram_budget_bytes = 0;  // set below
  facts.memory.workspaces = {{1, interfaces::PrefillOrder::pass_by_pass, 1 * kMB}};
  facts.memory.max_ctx = 64;
  facts.memory.kv_chunk_positions = 64;
  facts.memory.decode_draft_cap_rows = 1;
  facts.memory.layers.resize(1);
  auto& lm = facts.memory.layers[0];
  lm.kind = interfaces::LayerKind::transformer;
  lm.dense_bytes = 0;
  lm.has_kv = true;
  lm.kv_bytes_per_pos = 1024;
  lm.host_copy_bytes_per_pos = 1024;
  setup_bus_series(facts.speed_table);
  facts.abilities.place_whole_layer_at_load = true;
  // Room for exactly one 64 KB item beside the 1 MB workspace.
  facts.memory.vram_budget_bytes = 1 * kMB + 64 * 1024;
  plan::DecodeLayoutReport rep;
  const auto res = plan::decode_layout(facts, &rep);
  check(rep.ok, "R0 solves with copies competing: " + rep.refusal_reason);
  check(res.size() == 1 && res[0].kv_device_positions == 64 && !res[0].copy_on_device,
        "exact KV chunk ranks ahead of the equal-sized low-bit copy on tie order");
  check(rep.resident_copy_bytes == 0 && rep.resident_kv_bytes == 64 * 1024,
        "trace accounts KV bytes, no copy bytes");
  // Forced copy in: the copy is kept whole, KV stays out.
  facts.forced_copy_on_device = {1};
  const auto res_f = plan::decode_layout(facts, &rep);
  check(rep.ok && res_f.size() == 1 && res_f[0].copy_on_device && res_f[0].kv_device_positions == 0,
        "forced copy in keeps the whole copy, KV stays host");
  // Solo weights-only: everything resident (budget fits the KV chunk and the copy).
  facts.forced_copy_on_device.clear();
  facts.decode_solo_mode = plan::PlanFacts::DecodeSoloMode::weights_only;
  facts.memory.vram_budget_bytes = 1 * kMB + 64 * 1024 + 64 * 1024;
  const auto res_w = plan::decode_layout(facts, &rep);
  check(rep.ok && res_w.size() == 1 && res_w[0].copy_on_device && res_w[0].kv_device_positions == 64,
        "solo weights-only forces copies and KV resident");
  // Solo kv-copy-only with dense weights present forces weights resident.
  facts.decode_solo_mode = plan::PlanFacts::DecodeSoloMode::kv_copy_only;
  facts.memory.layers[0].dense_bytes = 32 * 1024;
  facts.memory.vram_budget_bytes = 1 * kMB + 64 * 1024 + 64 * 1024 + 32 * 1024;
  const auto res_k = plan::decode_layout(facts, &rep);
  check(rep.ok && res_k.size() == 1 && res_k[0].dense_on_device,
        "solo kv-copy-only forces dense weights resident");
}

// P2 (seam): LayerStatic staging knobs reach LayerPlacementInput.
void staging_knobs_forward() {
  plan::BakedState baked;
  baked.residency = {plan::LayerResidency{false, 0, 100}};
  plan::LayerStatic st;
  st.kv_bytes_per_pos = 64.0;
  st.has_host_kv_copy = true;
  st.host_kv_copy_bytes_per_pos = 16.0;
  st.refine_pairs_per_row = 8.0;
  st.copy_chunks = 4;
  st.copy_ring_slots = 2;
  baked.layer_static = {st};
  const plan::OffloadPlan p = plan::make_uniform_plan(1, false, 0, 64);
  const auto in = plan::layer_inputs_for(p, baked, 0);
  check(in.has_host_kv_copy && near(in.host_kv_copy_bytes_per_pos, 16.0) &&
            near(in.refine_pairs_per_row, 8.0) && in.copy_chunks == 4 && in.copy_ring_slots == 2,
        "refine pairs, copy chunks and ring slots forward into the placement");
}

// P4: concurrent H2D+D2H needs joint rates when required; flags free overlap.
void joint_h2d_d2h_required() {
  plan::BakedState baked;
  baked.cpu_threads = 8;
  baked.residency = {plan::LayerResidency{false, 0, 100}};
  plan::LayerStatic st;
  st.kv_bytes_per_pos = 64.0;
  st.write_kv_to_host = true;
  st.stream_weight_bytes = double(1 << 20);
  baked.layer_static = {st};
  auto speed = plan::SpeedTable{};
  {
    plan::SpeedTable tmp;
    setup_bus_series(tmp);
    add_fake_compute(tmp);
    speed = tmp;
  }
  const plan::OffloadPlan p = plan::make_uniform_plan(1, false, 0, 64);
  const plan::PassShape pass{3000, 64};
  {
    // Default: priced on separate clocks, free overlap flagged.
    plan::PassPricer pricer(baked, speed, plan::BatchKind::single, fake_scenb, std::optional<int>(2));
    const auto t = pricer.pass_time(p, pass);
    check(t.ok, "H2D+D2H prices without a joint profile by default");
    std::vector<plan::ChunkView> chunks;
    std::vector<std::vector<interfaces::LayerWork>> work;
    check(pricer.build_passes_work(p, {&pass, 1}, nullptr, work), "build work for chunks");
    chunks.push_back({pass.context_pos, pass.context_pos + pass.rows, pass.rows, &work[0], 0});
    plan::ScheduleScratch scratch;
    scratch.reserve(64, 256, 4);
    const auto priced = plan::price_chunks(chunks, p, 2, pricer.filtered_speed(), pricer.series_index(),
                                           nullptr, plan::WorkPhase::prefill, "u", "u", 8, nullptr,
                                           &pricer.time_source(), &scratch, false, nullptr, false);
    check(priced.ok && priced.bidirectional_h2d_d2h && priced.assumes_free_bidirectional_overlap,
          "unmeasured bidirectional overlap is flagged, never silent");
  }
  {
    // Required: refuses without a joint profile.
    plan::BakedState req = baked;
    req.require_joint_h2d_d2h = true;
    plan::PassPricer pricer(req, speed, plan::BatchKind::single, fake_scenb, std::optional<int>(2));
    const auto t = pricer.pass_time(p, pass);
    check(!t.ok && t.missing.find("H2D+D2H") != std::string::npos,
          "required joint rates refuse cleanly when absent (" + t.missing + ")");
  }
  {
    // Required + measured: joint rates price the pass.
    plan::ConcurrentRamProfile prof;
    prof.memory_class = plan::HostMemoryClass::pinned;
    prof.cpu_threads = 8;
    prof.probe_bytes = double(1 << 20);
    prof.cpu_solo_bytes_per_ms = 100.0 * kMB;
    prof.dma_h2d_solo_bytes_per_ms = 50.0 * kMB;
    prof.dma_d2h_solo_bytes_per_ms = 50.0 * kMB;
    prof.concurrent_cpu_bytes_per_ms = 60.0 * kMB;
    prof.concurrent_dma_h2d_bytes_per_ms = 30.0 * kMB;
    prof.concurrent_dma_d2h_bytes_per_ms = 30.0 * kMB;
    prof.concurrent_h2d_with_d2h_bytes_per_ms = 30.0 * kMB;
    prof.concurrent_d2h_with_h2d_bytes_per_ms = 30.0 * kMB;
    prof.sample_count = 3;
    speed.concurrent_ram_profiles.push_back(prof);
    plan::BakedState req = baked;
    req.require_joint_h2d_d2h = true;
    plan::PassPricer pricer(req, speed, plan::BatchKind::single, fake_scenb, std::optional<int>(2));
    const auto t = pricer.pass_time(p, pass);
    check(t.ok, "joint profile prices the bidirectional pass");
    // The joint price must exceed the free-overlap price: degraded H2D and
    // D2H rates stretch the same bytes.
    plan::BakedState free = baked;
    plan::PassPricer free_pricer(free, speed, plan::BatchKind::single, fake_scenb, std::optional<int>(2));
    const auto f = free_pricer.pass_time(p, pass);
    check(f.ok && t.ms >= f.ms,
          "measured concurrent slowdown is reflected in the pass price");
  }
}

// P5: per-class bus summary balances and exposes queue vs compute.
void bus_summary_balances() {
  plan::BakedState baked;
  baked.cpu_threads = 8;
  baked.residency = {plan::LayerResidency{false, 0, 1000}};
  plan::LayerStatic st;
  st.kv_bytes_per_pos = 64.0;
  st.has_host_kv_copy = true;
  st.host_kv_copy_bytes_per_pos = 16.0;
  st.refine_pairs_per_row = 8.0;
  st.write_kv_to_host = true;  // prefill writes new KV to host: bidirectional pass
  st.stream_weight_bytes = double(1 << 20);
  baked.layer_static = {st};
  auto speed = plan::SpeedTable{};
  {
    plan::SpeedTable tmp;
    setup_bus_series(tmp);
    add_fake_compute(tmp);
    speed = tmp;
  }
  plan::PassPricer pricer(baked, speed, plan::BatchKind::single, fake_scenb, std::optional<int>(2));
  const plan::OffloadPlan p = plan::make_uniform_plan(1, false, 0, 64);
  const plan::PassShape pass{3000, 64};
  const auto sum = plan::summarize_bus_price(pricer, p, {&pass, 1});
  check(sum.ok, "bus summary prices: " + sum.missing);
  // Hosted span: 3000 - 1000 = 2000 positions.
  const double want_kv = 2000.0 * 64.0;
  const double want_copy = 2000.0 * 16.0;
  const double want_refine = 8.0 * 64.0 * 64.0;
  const double want_w = double(1 << 20);
  check(near(sum.bytes.weights_h2d, want_w) && near(sum.bytes.kv_host_h2d, want_kv) &&
            near(sum.bytes.copy_stage_h2d, want_copy) &&
            near(sum.bytes.refine_fetch_h2d, want_refine) &&
            near(sum.bytes.new_kv_d2h, 64.0 * 64.0),
        "per-class H2D bytes balance; new KV bills 64 rows x 64 B D2H");
  check(near(sum.total_h2d_bytes, want_w + want_kv + want_copy + want_refine),
        "direction totals equal the class sums on the dense path");
  check(sum.h2d_finish_ms > 0.0 && sum.gpu_finish_ms > 0.0 && sum.free_budget_bytes >= 0.0,
        "queue vs compute finish and free budget populated");
  check(sum.layer_waits_ms.size() == 1 && sum.layer_waits_ms[0] >= 0.0,
        "per-layer waits populated and non-negative");
  check(sum.ram_mode == plan::RamContentionMode::conservative_serialized &&
            sum.bidirectional_h2d_d2h && sum.assumes_free_bidirectional_overlap,
        "bidirectional demand flagged with the conservative RAM mode");
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  shared_queue_sums_all_classes();
  decode_layout_ranks_low_bit_copies();
  staging_knobs_forward();
  joint_h2d_d2h_required();
  bus_summary_balances();
  return flyx::test::finish("scenario_b_test");
}
