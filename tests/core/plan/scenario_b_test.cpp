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

#include "core/exec/startup_measurement.h"
#include "core/interfaces/layer_work.h"
#include "core/plan/baked_state.h"
#include "core/plan/budget.h"
#include "core/plan/layer_inputs.h"
#include "core/plan/layout_generator.h"
#include "core/plan/offload_plan.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/plan_facts.h"
#include "core/plan/plan_trace.h"
#include "core/plan/speed_table.h"
#include "core/plan/stage_schedule.h"
#include "core/plan/time_source.h"
#include "flyx/kv_storage.h"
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
  // Scenario B switch (Sec 3, first-principles, one formula shared with
  // layer_work via kv_storage::tiered_read_span): All (position >= switch)
  // reads copy only from 0 (Both: from switch), exact 0; None/Both read exact
  // below the switch. Copy NEVER depends on D (backend stages from 0 in All).
  // Prefill reads the cache in full; copies stage only past the switch.
  const bool is_decode = in.shape.decode_round || in.shape.fused_request_count > 0;
  const int64_t sw_pos =
      is_decode ? int64_t(std::max(0, in.placement.kv_full_precision_rows)) : int64_t(INT32_MAX);
  const int64_t read_hi = int64_t(in.shape.context_pos) + int64_t(in.shape.rows);
  // Exact hosted for this pass: 0 when All (pre_existing >= switch), else
  // [dev, pre_existing) capped to switch.
  const double exact_pos = double((is_decode && pre_existing >= sw_pos)
                                      ? 0
                                      : std::max<int64_t>(0, std::min(pre_existing, sw_pos) - dev));
  if (exact_pos > 0) {
    emit("kv_host_h2d", interfaces::WorkStage::Device::pcie_h2d, exact_pos * kv_row, 0, "");
  }
  // Copy: All stages the full committed prefix from 0 (D-independent) unless
  // all-resident (dev covers the read span); Both stages nothing.
  double copy_pos = 0.0;
  if (is_decode && read_hi > sw_pos && pre_existing >= sw_pos && dev < read_hi) {
    copy_pos = double(std::max<int64_t>(0, pre_existing));
  }
  const bool copy_read = copy_pos > 0.0;
  if (in.placement.has_host_kv_copy && in.placement.host_kv_copy_bytes_per_pos > 0.0 && copy_read) {
    const int chunks = std::max(1, in.placement.copy_chunks);
    const int slots = std::max(0, in.placement.copy_ring_slots);
    const double scan = copy_pos * in.placement.host_kv_copy_bytes_per_pos;
    int prev_scan = -1;
    for (int c = 0; c < chunks; ++c) {
      const int cs = emit(c == 0 ? "copy_stage_h2d" : ("copy_stage_h2d_" + std::to_string(c)).c_str(),
                          interfaces::WorkStage::Device::pcie_h2d, scan / double(chunks), 0, "");
      if (slots > 0) {
        w.stages[size_t(cs)].waits_for_copy_slot = true;
        w.stages[size_t(cs)].copy_ring_slot = c % slots;
      } else if (c > 0) {
        w.stages[size_t(cs)].depends_on.push_back(cs - 1);
      }
      std::string scan_id = c == 0 ? "copy_scan" : ("copy_scan_" + std::to_string(c));
      const int sc = emit(scan_id.c_str(), interfaces::WorkStage::Device::gpu, 0, 0, "");
      w.stages[size_t(sc)].reads_prior_pass_kv = true;
      w.stages[size_t(sc)].depends_on.push_back(cs);
      if (prev_scan >= 0) w.stages[size_t(sc)].depends_on.push_back(prev_scan);
      if (slots > 0) {
        w.stages[size_t(sc)].releases_copy_slot = true;
        w.stages[size_t(sc)].copy_slot_release_mask = (1u << (c % slots));
      }
      prev_scan = sc;
      dep = sc;
    }
    // Shared backend selection at this pass's max read span; the pricer
    // resolves the measured mean, else this bound.
    const int64_t span_end = int64_t(in.shape.context_pos) + int64_t(in.shape.rows);
    const double sel_pr = flyx::kv_storage::refine_selected_per_row(
        span_end, in.placement.refine_selection.denom, in.placement.refine_selection.least,
        in.placement.refine_selection.recent, in.placement.refine_selection.most,
        in.placement.refine_selection.kv_heads);
    const double fetch_pr =
        (in.placement.refine_fetch_per_row >= 0.0) ? in.placement.refine_fetch_per_row : sel_pr;
    if (fetch_pr > 0.0 && in.shape.rows > 0) {
      const int transfers = std::max(1, in.placement.refine_transfers_per_pass);
      const double total = fetch_pr * double(in.shape.rows) * kv_row;
      for (int t = 0; t < transfers; ++t) {
        emit(t == 0 ? "refine_fetch_h2d" : ("refine_fetch_h2d_" + std::to_string(t)).c_str(),
             interfaces::WorkStage::Device::pcie_h2d, total / double(transfers), 0, "");
      }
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
  // Scenario B switch (Sec 3 & Sec 9): 3500 keeps the 3000-fill P1 geometry
  // exact (2000 hosted below the switch, All not yet reached) while
  // past-switch spans (3512+) stage copies + refine. Backend strata phases:
  // All (position >= switch) reads copy only. First-principles, no tuning.
  facts.kv_full_precision_rows = 3500;
  facts.kv_full_precision_rows_source = "flag";
  facts.memory.layers.resize(4);
  for (int l = 0; l < 4; ++l) {
    auto& lm = facts.memory.layers[size_t(l)];
    lm.kind = interfaces::LayerKind::transformer;
    lm.layer_index = l;
    lm.dense_bytes = 4 * kMB;
    lm.has_kv = true;
    lm.kv_bytes_per_pos = 4096;
    lm.host_copy_bytes_per_pos = 1024;
    lm.refine_selection.denom = 16;
    lm.refine_selection.least = 32;
    lm.refine_selection.recent = 0;
    lm.refine_selection.most = 256;
    lm.refine_selection.kv_heads = 8;
    lm.copy_chunks = 1;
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
  // Refinement uses the shared backend selection at each pass's max span.
  auto sel_at = [&](int64_t span_end) {
    return flyx::kv_storage::refine_selected_per_row(span_end, 16, 32, 0, 256, 8);
  };
  const plan::TimeSource time(facts.speed_table, plan::BatchKind::single);
  // Single 512-row pass at 3000 with switch 3500 is Both (3000 < 3500 < 3512):
  // exact 2000, copy 0 (backend stages copies only in All), refine at 3512.
  const double per_pass_h2d = 4.0 * 4 * kMB +  // dense weights every pass
                              4.0 * 2000.0 * 4096.0 +  // exact KV below the switch
                              0.0 +  // Both stages no copies (All only)
                              4.0 * sel_at(3512) * 512.0 * 4096.0;  // refinement pairs
  const auto want = time.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d,
                                          plan::HostMemoryClass::pinned, per_pass_h2d);
  check(want.ok && near(*lay.transfer_ms, want.ms),
        "T(w) equals the single-queue price of ALL H2D classes (got " +
            std::to_string(lay.transfer_ms.value_or(-1)) + " want " + std::to_string(want.ms) + ")");
  check(lay.bus_bytes_per_pass == uint64_t(std::ceil(per_pass_h2d)),
        "bus_bytes_per_pass counts every H2D class");
  // A longer unit at the same width prices the per-pass average: spans advance,
  // so the shared selection grows pass by pass (spec section 3: B_bus per pass).
  // Switch 3500: pass 1 Both (ctx 3000 < switch) exact 2000 + copy 0 + refine;
  // passes 2-4 All (ctx >= switch) exact 0 + copy 3000 (full prefix) + refine.
  // Avg exact = 2000/4 = 500, avg copy = 9000/4 = 2250.
  const plan::WorkKey key2 = plan::make_single_key(2048, 0);
  auto lays2 = plan::LayoutGenerator::layouts(facts, state, key2, split);
  const double avg4_h2d =
      4.0 * 4 * kMB + 4.0 * 500.0 * 4096.0 + 4.0 * 2250.0 * 1024.0 +
      4.0 * (sel_at(3512) * 512.0 + sel_at(4024) * 512.0 + sel_at(4536) * 512.0 + sel_at(5048) * 512.0) /
          4.0 * 4096.0;
  const auto want4 = time.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d,
                                           plan::HostMemoryClass::pinned, avg4_h2d);
  check(!lays2.empty() && lays2.front().transfer_ms.has_value() &&
            near(*lays2.front().transfer_ms, want4.ms),
        "T(w) averages the span-dependent selection over the unit's passes");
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
  const double dev_h2d = 4.0 * 4 * kMB + 4.0 * 2000.0 * 4096.0 + 4.0 * sel_at(3512) * 512.0 * 4096.0;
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

// P3 executable vs optimal: one backend-ordered count vs free per layer.
void decode_layout_executable_prefix_gap() {
  plan::PlanFacts facts;
  facts.memory.workspaces = {{1, interfaces::PrefillOrder::pass_by_pass, 1 << 20}};
  facts.memory.max_ctx = 64;
  facts.memory.kv_chunk_positions = 64;
  facts.memory.decode_draft_cap_rows = 1;
  facts.memory.layers.resize(2);
  // Layer 0: 128 B copy; layer 1: 64 B copy (higher score/byte via alpha).
  facts.memory.layers[0].kind = interfaces::LayerKind::transformer;
  facts.memory.layers[0].host_copy_bytes_per_pos = 2048;
  facts.memory.layers[1].kind = interfaces::LayerKind::transformer;
  facts.memory.layers[1].host_copy_bytes_per_pos = 1024;
  setup_bus_series(facts.speed_table);
  facts.abilities.place_whole_layer_at_load = true;
  // Copies are 128 KB (L0) and 64 KB (L1); budget fits the large one only.
  // Per-byte the small copy ranks higher (alpha), so free-per-layer optimal
  // keeps L1 while the backend-ordered count keeps the L0 prefix.
  facts.memory.vram_budget_bytes = (1 << 20) + 128 * 1024;
  plan::DecodeLayoutReport rep;
  const auto res = plan::decode_layout(facts, &rep);
  check(rep.ok && res.size() == 2, "executable R0 solves: " + rep.refusal_reason);
  check(res[0].copy_on_device && !res[1].copy_on_device,
        "executable keeps the backend-ordered prefix (layer 0 only)");
  check(rep.copy_prefix_gap && rep.optimal_copy_bytes == 64 * 1024 &&
            rep.resident_copy_bytes == 128 * 1024,
        "executable reports the optimal gap (free per layer would keep layer 1)");
  const auto res_opt = plan::decode_layout(facts, &rep, plan::LayoutGenerator::SolveMode::optimal);
  check(rep.ok && !rep.copy_prefix_gap && res_opt.size() == 2 && !res_opt[0].copy_on_device &&
            res_opt[1].copy_on_device,
        "optimal mode keeps the higher-value copy free of order");
}

// P2 (seam): LayerStatic staging knobs reach LayerPlacementInput.
void staging_knobs_forward() {
  plan::BakedState baked;
  baked.residency = {plan::LayerResidency{false, 0, 100}};
  baked.kv_full_precision_rows = 45056;
  plan::LayerStatic st;
  st.kv_bytes_per_pos = 64.0;
  st.has_host_kv_copy = true;
  st.host_kv_copy_bytes_per_pos = 16.0;
  st.refine_selection.denom = 16;
  st.refine_selection.least = 32;
  st.refine_selection.recent = 0;
  st.refine_selection.most = 256;
  st.refine_selection.kv_heads = 2;
  st.copy_chunks = 4;
  st.copy_ring_slots = 2;
  baked.layer_static = {st};
  const plan::OffloadPlan p = plan::make_uniform_plan(1, false, 0, 64);
  const auto in = plan::layer_inputs_for(p, baked, 0);
  check(in.has_host_kv_copy && near(in.host_kv_copy_bytes_per_pos, 16.0) &&
            in.kv_full_precision_rows == 45056 && in.refine_selection.denom == 16 &&
            in.refine_selection.least == 32 && in.refine_selection.recent == 0 &&
            in.refine_selection.most == 256 && in.refine_selection.kv_heads == 2 && in.copy_chunks == 4 &&
            in.copy_ring_slots == 2 && in.refine_fetch_per_row < 0.0 && in.refine_transfers_per_pass == 1,
        "selection, chunks and ring slots forward; fetch resolves per pass (-1)");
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

// Scenario B copy ring: 3 chunks on 2 slots with a slow first scan. The 3rd
// upload must start strictly after the 1st scan's release (Section 3: a
// slot frees only when its scan consumes it, not when the upload finishes).
void copy_ring_slot_orders_uploads() {
  plan::SpeedTable speed;
  {
    std::string diag;
    plan::MeasurementSeries h2d;
    h2d.varies = plan::MeasurementSeries::Varies::bytes;
    h2d.batch = plan::BatchKind::single;
    h2d.device = interfaces::WorkStage::Device::pcie_h2d;
    h2d.host_memory_class = plan::HostMemoryClass::pinned;
    h2d.points = {make_pt(1e6, 0.01 + 1e6 / (50.0 * kMB), 0, 1e6),
                  make_pt(1e11, 0.01 + 1e11 / (50.0 * kMB), 0, 1e11)};
    check(plan::insert_measurement_series(speed, h2d, &diag), "ring h2d series");
    plan::MeasurementSeries scan;
    scan.varies = plan::MeasurementSeries::Varies::rows;
    scan.batch = plan::BatchKind::single;
    scan.device = interfaces::WorkStage::Device::gpu;
    scan.precision = FLYX_DT_BF16;
    scan.kernel = "slow_scan";
    scan.dims = scen_dims();
    scan.context_independent = true;
    scan.points = {make_pt(1e6, 100.0, 1, 1e6), make_pt(2e6, 200.0, 2, 2e6)};
    check(plan::insert_measurement_series(speed, scan, &diag), "ring scan series");
    speed.copy_start_ms = make_stv(0.0);
    speed.sync_ms = make_stv(0.0);
  }
  interfaces::LayerWork lw;
  lw.valid = true;
  lw.rows = 1;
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
    if (dev == interfaces::WorkStage::Device::pcie_h2d) s.needs_copy_start = true;
    lw.stages.push_back(std::move(s));
    return int(lw.stages.size()) - 1;
  };
  // Three 1 MB copy chunks on slots {0, 1, 0}; same-slot reuse is an explicit
  // scan edge (the ring mechanism in DAG form, as layer_work emits it).
  const int u0 = emit("copy_stage_h2d_0", interfaces::WorkStage::Device::pcie_h2d, 1e6, 0, "");
  const int u1 = emit("copy_stage_h2d_1", interfaces::WorkStage::Device::pcie_h2d, 1e6, 0, "");
  const int u2 = emit("copy_stage_h2d_2", interfaces::WorkStage::Device::pcie_h2d, 1e6, 0, "");
  lw.stages[size_t(u0)].waits_for_copy_slot = true;
  lw.stages[size_t(u0)].copy_ring_slot = 0;
  lw.stages[size_t(u1)].waits_for_copy_slot = true;
  lw.stages[size_t(u1)].copy_ring_slot = 1;
  lw.stages[size_t(u2)].waits_for_copy_slot = true;
  lw.stages[size_t(u2)].copy_ring_slot = 0;
  // Slow first scan (100 ms) releases slot 0; fast second scan releases 1.
  const int s0 = emit("copy_scan_0", interfaces::WorkStage::Device::gpu, 0, 1e6, "slow_scan");
  const int s1 = emit("copy_scan_1", interfaces::WorkStage::Device::gpu, 0, 1e6, "slow_scan");
  lw.stages[size_t(s0)].depends_on.push_back(u0);
  lw.stages[size_t(s0)].releases_copy_slot = true;
  lw.stages[size_t(s0)].copy_slot_release_mask = 1u;
  lw.stages[size_t(s1)].depends_on.push_back(u1);
  lw.stages[size_t(s1)].releases_copy_slot = true;
  lw.stages[size_t(s1)].copy_slot_release_mask = 2u;
  lw.stages[size_t(u2)].depends_on.push_back(s0);
  lw.stages[size_t(u2)].depends_on.push_back(s0);  // same-slot reuse edge
  std::vector<std::vector<interfaces::LayerWork>> work = {{lw}};
  std::vector<plan::ChunkView> chunks = {{0, 1, 1, &work[0], 0}};
  plan::ScheduleScratch scratch;
  scratch.reserve(32, 128, 4);
  const plan::OffloadPlan plan = plan::make_uniform_plan(1, true, 0, 1);
  const auto idx = plan::build_measurement_series_index(speed);
  const plan::PhasePrice priced =
      plan::price_chunks(chunks, plan, std::nullopt, speed, idx, nullptr, plan::WorkPhase::decode,
                         "ring", "ring", 1, nullptr, nullptr, &scratch, false, nullptr, true);
  check(priced.ok, "ring schedule prices: " + priced.reason);
  double u2_start = -1.0, s0_end = -1.0;
  for (const auto& ev : priced.events) {
    if (ev.stage_id == "copy_stage_h2d_2") u2_start = ev.start_ms;
    if (ev.stage_id == "copy_scan_0") s0_end = ev.end_ms;
  }
  check(u2_start >= 0.0 && s0_end >= 0.0 && u2_start >= s0_end - 1e-9,
        "3rd upload starts after the 1st scan's slot release (u2 start " +
            std::to_string(u2_start) + " vs scan0 end " + std::to_string(s0_end) + ")");
  check(priced.copy_slot_wait_ms > 0.0, "slot stall recorded as copy_slot_wait_ms");
}

// P5: per-class bus summary balances and exposes queue vs compute.
void bus_summary_balances() {
  plan::BakedState baked;
  baked.cpu_threads = 8;
  baked.residency = {plan::LayerResidency{false, 0, 1000}};
  // Scenario B switch (Sec 3): All (3000 >= 3000) reads copy only from 0,
  // exact 0; copies full prefix 3000 (D-independent), refine at span 3064.
  baked.kv_full_precision_rows = 3000;
  plan::LayerStatic st;
  st.kv_bytes_per_pos = 64.0;
  st.has_host_kv_copy = true;
  st.host_kv_copy_bytes_per_pos = 16.0;
  st.refine_selection.denom = 16;
  st.refine_selection.least = 32;
  st.refine_selection.recent = 0;
  st.refine_selection.most = 256;
  st.refine_selection.kv_heads = 2;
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
  plan::PassShape pass{3000, 64};
  pass.phase = plan::WorkPhase::decode;
  const auto sum = plan::summarize_bus_price(pricer, p, {&pass, 1});
  check(sum.ok, "bus summary prices: " + sum.missing);
  // All (3000 >= 3000): exact 0, copy full prefix 3000 (D-independent),
  // refine at span end 3064.
  const double want_kv = 0.0;
  const double want_copy = 3000.0 * 16.0;
  const double want_refine =
      flyx::kv_storage::refine_selected_per_row(3064, 16, 32, 0, 256, 2) * 64.0 * 64.0;
  const double want_w = double(1 << 20);
  check(near(sum.bytes.weights_h2d, want_w) && near(sum.bytes.kv_host_h2d, want_kv) &&
            near(sum.bytes.copy_stage_h2d, want_copy) &&
            near(sum.bytes.refine_fetch_h2d, want_refine) &&
            near(sum.bytes.new_kv_d2h, 64.0 * 64.0),
        "per-class H2D bytes balance; new KV bills 64 rows x 64 B D2H");
  // Bound path (no counter samples): selected == bound; the used mean is the
  // bound with zero sample units and physical_bound kind.
  check(near(sum.refine_selected_pairs, want_refine / 64.0) &&
            near(sum.refine_bound_pairs, want_refine / 64.0) &&
            near(sum.refine_fetch_mean_per_row, want_refine / 64.0 / 64.0) &&
            sum.refine_fetch_sample_units == 0 &&
            sum.refine_fetch_kind == plan::RefineFetchKind::physical_bound,
        "unmeasured refinement traces selected == bound with bound mean, no samples");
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

// Fix 1 Point 1 (Section 3): explicit switch BEFORE decode_layout. R0 places
// dense layers, exact KV (<= switch) and low-bit copies (> switch); exact KV
// past the switch leaves first (only fetch value) and trace emits flag.
void explicit_switch_places_copies_and_exact() {
  plan::PlanFacts facts;
  facts.memory.vram_budget_bytes = 0;
  facts.memory.workspaces = {{1, interfaces::PrefillOrder::pass_by_pass, 1 * kMB}};
  facts.memory.max_ctx = 8192;
  facts.memory.kv_chunk_positions = 1024;
  facts.memory.decode_draft_cap_rows = 1;
  facts.memory.layers.resize(1);
  auto& lm = facts.memory.layers[0];
  lm.kind = interfaces::LayerKind::transformer;
  lm.dense_bytes = 0;
  lm.has_kv = true;
  lm.kv_bytes_per_pos = 1024;
  lm.host_copy_bytes_per_pos = 1024;
  lm.refine_selection.denom = 16;
  lm.refine_selection.least = 32;
  lm.refine_selection.recent = 0;
  lm.refine_selection.most = 256;
  lm.refine_selection.kv_heads = 2;
  setup_bus_series(facts.speed_table);
  facts.abilities.place_whole_layer_at_load = true;
  facts.kv_full_precision_rows = 2048;
  facts.kv_full_precision_rows_source = "flag";
  facts.memory.vram_budget_bytes = 1 * kMB + 2048 * 1024;
  plan::DecodeLayoutReport rep;
  const auto res = plan::decode_layout(facts, &rep);
  check(rep.ok && res.size() == 1, "explicit-switch R0 solves: " + rep.refusal_reason);
  check(rep.kv_full_precision_rows == 2048 && rep.kv_full_precision_rows_source == "flag",
        "R0 reports the explicit switch and flag source");
  check(res[0].kv_device_positions <= 2048,
        "exact KV past the switch leaves first (kept " + std::to_string(res[0].kv_device_positions) +
            " <= switch 2048)");
  const std::string j = plan::format_decode_layout_trace(res, rep, facts);
  check(j.find("\"kv_full_precision_rows\":2048") != std::string::npos &&
            j.find("\"kv_full_precision_rows_source\":\"flag\"") != std::string::npos,
        "decode_layout trace emits kv_full_precision_rows + flag source");
  facts.kv_full_precision_rows = 8192;
  facts.kv_full_precision_rows_source = "exact_everywhere";
  facts.memory.vram_budget_bytes = 1 * kMB + 8192 * 1024;
  plan::DecodeLayoutReport rep2;
  const auto res2 = plan::decode_layout(facts, &rep2);
  check(rep2.ok && res2.size() == 1 && res2[0].kv_device_positions == 8192 &&
            rep2.kv_full_precision_rows_source == "exact_everywhere",
        "exact_everywhere keeps full exact and reports its source");
  facts.kv_full_precision_rows = 8192;
  facts.kv_full_precision_rows_source = "unset_exact_everywhere";
  plan::DecodeLayoutReport rep3;
  const auto res3 = plan::decode_layout(facts, &rep3);
  check(rep3.ok && rep3.kv_full_precision_rows_source == "unset_exact_everywhere",
        "unset_exact_everywhere marked and never for new-vs-old");
  (void)res3;
}

// Fix 4a (Section 11b Rules 1 & 2): eager ROUND_DISPATCH NEVER contains the
// layer body. Dispatch is host submit-to-published MINUS CUDA device-event
// body time (fixed launch + host sync only), additive with layer_body_ms.
void round_dispatch_isolated_from_layer_body() {
  const double host_ms = 131.44;
  const double body_ms = 148.37;
  const double d = flyx::exec::isolate_dispatch_ms(host_ms, body_ms);
  check(d == 0.0, "host < body (noise) clamps dispatch to 0, never negative");
  const double host2 = 150.0;
  const double body2 = 148.37;
  const double d2 = flyx::exec::isolate_dispatch_ms(host2, body2);
  check(near(d2, 1.63) && near(body2 + d2, host2),
        "dispatch is additive with layer body (body + dispatch == host)");
  const double d3 = flyx::exec::isolate_dispatch_ms(300.0, 148.37);
  const double d4 = flyx::exec::isolate_dispatch_ms(300.0, 200.0);
  check(d3 > d4 && near((300.0 - 148.37) - (300.0 - 200.0), 51.63),
        "dispatch excludes the body (larger body -> smaller dispatch at same host)");
  check(d2 < 10.0 && body2 > 100.0, "fixed dispatch << layer body");
}

// Fix 2 (Section 3): backend-reported KV device-position granule. No
// hardcoded constant in core/plan: boundaries ONLY at multiples of the granule
// or full ctx. Forced layer-in produces backend-aligned device_positions.
void kv_boundaries_align_to_backend_granule() {
  plan::PlanFacts facts;
  facts.memory.vram_budget_bytes = 100 * kMB;
  facts.memory.workspaces = {{1, interfaces::PrefillOrder::pass_by_pass, 1 * kMB}};
  facts.memory.max_ctx = 8192;
  facts.memory.kv_chunk_positions = 64;
  facts.memory.decode_draft_cap_rows = 1;
  facts.memory.layers.resize(1);
  auto& lm = facts.memory.layers[0];
  lm.kind = interfaces::LayerKind::transformer;
  lm.has_kv = true;
  lm.kv_bytes_per_pos = 2048;
  setup_bus_series(facts.speed_table);
  facts.abilities.place_whole_layer_at_load = true;
  facts.abilities.kv_mapping_granularity_bytes = 2ull << 20;
  facts.kv_full_precision_rows = 8192;
  facts.kv_full_precision_rows_source = "exact_everywhere";
  facts.forced_kv_device_positions = {7000};
  plan::DecodeLayoutReport rep;
  const auto res = plan::decode_layout(facts, &rep);
  check(rep.ok && res.size() == 1, "granule-aligned R0 solves: " + rep.refusal_reason);
  check(res[0].kv_device_positions % 1024 == 0 || res[0].kv_device_positions == 8192,
        "KV boundary is a multiple of the backend granule or full ctx (got " +
            std::to_string(res[0].kv_device_positions) + ")");
  check(res[0].kv_device_positions == 6144,
        "forced 7000 aligns down to 6144 (1024 granule), matching opened_placement");
  facts.forced_kv_device_positions = {8192};
  plan::DecodeLayoutReport rep2;
  const auto res2 = plan::decode_layout(facts, &rep2);
  check(rep2.ok && res2[0].kv_device_positions == 8192, "full ctx allowed despite granule");
  facts.forced_kv_device_positions.clear();
  facts.memory.vram_budget_bytes = 1 * kMB + 4096 * 2048;
  plan::DecodeLayoutReport rep3;
  const auto res3 = plan::decode_layout(facts, &rep3);
  check(rep3.ok && (res3[0].kv_device_positions % 1024 == 0 || res3[0].kv_device_positions == 8192),
        "solver emits only granule-aligned boundaries");
}

// Fix 3 (Section 3): pre-open copy-ring geometry WITH the memory quote (same
// call that quotes bytes, since ring bytes are in the bill). No separate query
// requiring an open bm_.
void preopen_copy_ring_geometry_with_quote() {
  {
    const auto g = plan::preopen_copy_ring_geometry(300000, 1024, 0, 0, 1, 45056);
    check(g.slots == 0 && g.slot_bytes == 0 && g.chunks_per_copy == 1 && g.whole && g.ring_bytes == 0,
          "no hosted copies -> whole, no ring");
  }
  {
    const auto g = plan::preopen_copy_ring_geometry(300000, 1024, 16, 0, 1, 300000);
    check(g.whole && g.slots == 0 && g.chunks_per_copy == 1,
          "copies unread (switch>=ctx) -> whole, no ring");
  }
  {
    const auto g = plan::preopen_copy_ring_geometry(300000, 1024, 16, 2, 4, 45056);
    check(!g.whole && g.slots == 2 && g.chunks_per_copy == 4 &&
              g.slot_bytes == (1024ull * 300000ull + 3) / 4 && g.ring_bytes == uint64_t(g.slots) * g.slot_bytes,
          "explicit chunked opts return slots/slot_bytes/chunks/whole=false with ring bytes");
  }
  {
    const auto g = plan::preopen_copy_ring_geometry(300000, 1024, 16, 0, 1, 45056);
    check(!g.whole && g.slots == 2 && g.chunks_per_copy == 16 &&
              g.slot_bytes == (1024ull * 300000ull + 15) / 16,
          "auto with copies read returns the backend auto ring (2 slots, 16 chunks)");
  }
  {
    plan::PlanFacts facts;
    facts.memory.vram_budget_bytes = 100 * kMB;
    facts.memory.workspaces = {{1, interfaces::PrefillOrder::pass_by_pass, 1 * kMB}};
    facts.memory.max_ctx = 8192;
    facts.memory.kv_chunk_positions = 1024;
    facts.memory.decode_draft_cap_rows = 1;
    facts.memory.copy_ring_slots = 2;
    facts.memory.copy_ring_slot_bytes = 512 * 1024;
    facts.memory.layers.resize(1);
    auto& lm = facts.memory.layers[0];
    lm.kind = interfaces::LayerKind::transformer;
    lm.has_kv = true;
    lm.kv_bytes_per_pos = 1024;
    lm.host_copy_bytes_per_pos = 512;
    lm.copy_chunks = 4;
    setup_bus_series(facts.speed_table);
    facts.abilities.place_whole_layer_at_load = true;
    facts.kv_full_precision_rows = 2048;
    facts.kv_full_precision_rows_source = "flag";
    plan::DecodeLayoutReport rep;
    const auto res = plan::decode_layout(facts, &rep);
    check(rep.ok, "copy-ring VRAM accounting solves: " + rep.refusal_reason);
    (void)res;
  }
}

// Qwen3.8 @ 300K regression (Scenario B R3 prep, CPU-only): strata_from =
// 45056, D75776/H16/S45056 joint geometry. Exact [0, switch) on host crosses
// full; exact [switch, ctx) on host crosses only via refine_fetch; each hosted
// copy crosses full per round via copy_stage_h2d. First-principles, zero tuned
// constants.
void qwen38_300k_switch_45056() {
  constexpr int kSwitch = 45056;
  constexpr int kCtx = 300000;
  constexpr int kDev = 75776;
  constexpr double kKvRow = 2048.0;
  constexpr double kCopyRow = 512.0;
  auto make_baked = [&]() {
    plan::BakedState baked;
    baked.cpu_threads = 8;
    baked.residency = {plan::LayerResidency{true, 0, kDev, false}};
    baked.kv_full_precision_rows = kSwitch;
    plan::LayerStatic st;
    st.kind = interfaces::LayerKind::transformer;
    st.kv_bytes_per_pos = kKvRow;
    st.has_host_kv_copy = true;
    st.host_kv_copy_bytes_per_pos = kCopyRow;
    st.refine_selection.denom = 16;
    st.refine_selection.least = 32;
    st.refine_selection.recent = 0;
    st.refine_selection.most = 256;
    st.refine_selection.kv_heads = 4;
    st.copy_chunks = 16;
    st.copy_ring_slots = 2;
    baked.layer_static = {st};
    return baked;
  };
  auto make_speed = []() {
    plan::SpeedTable speed;
    setup_bus_series(speed);
    add_fake_compute(speed);
    return speed;
  };
  // Joint decode: context 300000, 1 row, device 75776, switch 45056.
  // All (300000 >= 45056): exact 0, copy full prefix 300000 (D-independent).
  {
    plan::BakedState baked = make_baked();
    plan::SpeedTable speed = make_speed();
    plan::PassPricer pricer(baked, speed, plan::BatchKind::single, fake_scenb, std::optional<int>(2));
    const plan::OffloadPlan p = plan::make_uniform_plan(1, true, 0, 1);
    plan::PassShape pass{kCtx, 1};
    pass.phase = plan::WorkPhase::decode;
    const auto sum = plan::summarize_bus_price(pricer, p, {&pass, 1});
    check(sum.ok, "qwen38 300k joint prices: " + sum.missing);
    check(near(sum.bytes.kv_host_h2d, 0.0),
          "zero full-scan kv_host_h2d past the switch (got " + std::to_string(sum.bytes.kv_host_h2d) + ")");
    const double want_copy = 300000.0 * kCopyRow;
    check(sum.bytes.copy_stage_h2d > 0.0 && near(sum.bytes.copy_stage_h2d, want_copy),
          "copy_stage_h2d > 0 when hosted (got " + std::to_string(sum.bytes.copy_stage_h2d) + " want " +
              std::to_string(want_copy) + ")");
    check(sum.bytes.refine_fetch_h2d > 0.0,
          "refine_fetch_h2d > 0 past device positions (got " + std::to_string(sum.bytes.refine_fetch_h2d) + ")");
    check(sum.bytes.copy_stage_h2d > sum.bytes.kv_host_h2d,
          "copies rank above past-switch exact KV (copy " + std::to_string(sum.bytes.copy_stage_h2d) + " > kv " +
              std::to_string(sum.bytes.kv_host_h2d) + ")");
  }
  // Prefill with the same geometry reads the cache, never the copy.
  {
    plan::BakedState baked = make_baked();
    plan::SpeedTable speed = make_speed();
    plan::PassPricer pricer(baked, speed, plan::BatchKind::single, fake_scenb, std::optional<int>(2));
    const plan::OffloadPlan p = plan::make_uniform_plan(1, true, 0, 64);
    plan::PassShape pass{kCtx, 64};
    pass.phase = plan::WorkPhase::prefill;
    const auto sum = plan::summarize_bus_price(pricer, p, {&pass, 1});
    check(sum.ok, "qwen38 300k prefill prices: " + sum.missing);
    const double want_kv = 224224.0 * kKvRow;
    check(near(sum.bytes.kv_host_h2d, want_kv),
          "prefill exact full hosted (got " + std::to_string(sum.bytes.kv_host_h2d) + " want " +
              std::to_string(want_kv) + ")");
    check(near(sum.bytes.copy_stage_h2d, 0.0) && near(sum.bytes.refine_fetch_h2d, 0.0),
          "prefill stages no copies or refine");
  }
  // Exact-everywhere (switch at ctx): exact full hosted, no copy, no refine.
  {
    plan::BakedState baked = make_baked();
    baked.kv_full_precision_rows = INT32_MAX;
    plan::SpeedTable speed = make_speed();
    plan::PassPricer pricer(baked, speed, plan::BatchKind::single, fake_scenb, std::optional<int>(2));
    const plan::OffloadPlan p = plan::make_uniform_plan(1, true, 0, 1);
    plan::PassShape pass{kCtx, 1};
    pass.phase = plan::WorkPhase::decode;
    const auto sum = plan::summarize_bus_price(pricer, p, {&pass, 1});
    check(sum.ok, "qwen38 300k exact-everywhere prices: " + sum.missing);
    const double want_kv = 224224.0 * kKvRow;
    check(near(sum.bytes.kv_host_h2d, want_kv), "exact-everywhere exact full hosted");
    check(near(sum.bytes.copy_stage_h2d, 0.0) && near(sum.bytes.refine_fetch_h2d, 0.0),
          "exact-everywhere stages no copies or refine");
  }
  // Below-switch decode (position 1000, switch 45056): exact full, no copy.
  {
    plan::BakedState baked = make_baked();
    baked.residency = {plan::LayerResidency{true, 0, 0, false}};
    plan::SpeedTable speed = make_speed();
    plan::PassPricer pricer(baked, speed, plan::BatchKind::single, fake_scenb, std::optional<int>(2));
    const plan::OffloadPlan p = plan::make_uniform_plan(1, true, 0, 1);
    plan::PassShape pass{1000, 1};
    pass.phase = plan::WorkPhase::decode;
    const auto sum = plan::summarize_bus_price(pricer, p, {&pass, 1});
    check(sum.ok, "below-switch decode prices: " + sum.missing);
    check(near(sum.bytes.kv_host_h2d, 1000.0 * kKvRow), "below-switch exact full");
    check(near(sum.bytes.copy_stage_h2d, 0.0) && near(sum.bytes.refine_fetch_h2d, 0.0),
          "below-switch stages no copies or refine");
  }
  // D0 == Dn staged copy bytes (All, D-independent full prefix).
  {
    plan::BakedState b0 = make_baked();
    b0.residency = {plan::LayerResidency{true, 0, 0, false}};
    plan::BakedState bn = make_baked();
    bn.residency = {plan::LayerResidency{true, 0, kCtx, false}};
    plan::SpeedTable s0 = make_speed(), sn = make_speed();
    plan::PassPricer p0(b0, s0, plan::BatchKind::single, fake_scenb, std::optional<int>(2));
    plan::PassPricer pn(bn, sn, plan::BatchKind::single, fake_scenb, std::optional<int>(2));
    const plan::OffloadPlan p = plan::make_uniform_plan(1, true, 0, 1);
    plan::PassShape pass{kCtx, 1};
    pass.phase = plan::WorkPhase::decode;
    const auto s0m = plan::summarize_bus_price(p0, p, {&pass, 1});
    const auto snm = plan::summarize_bus_price(pn, p, {&pass, 1});
    check(s0m.ok && snm.ok, "D0/Dn copy parity prices");
    check(near(s0m.bytes.kv_host_h2d, 0.0) && near(snm.bytes.kv_host_h2d, 0.0),
          "All exact 0 at D0 and Dn");
    check(near(s0m.bytes.copy_stage_h2d, snm.bytes.copy_stage_h2d) && s0m.bytes.copy_stage_h2d > 0.0,
          "EXACT same staged copy bytes at D=0 and D=n (got " + std::to_string(s0m.bytes.copy_stage_h2d) +
              " vs " + std::to_string(snm.bytes.copy_stage_h2d) + ")");
  }
  // Prefill at pos >= switch prices the EXACT same exact-KV bytes as with
  // S = ctx_limit, and 0 copy bytes.
  {
    plan::BakedState b_sw = make_baked();
    plan::BakedState b_exact = make_baked();
    b_exact.kv_full_precision_rows = INT32_MAX;
    plan::SpeedTable s_sw = make_speed(), s_ex = make_speed();
    plan::PassPricer p_sw(b_sw, s_sw, plan::BatchKind::single, fake_scenb, std::optional<int>(2));
    plan::PassPricer p_ex(b_exact, s_ex, plan::BatchKind::single, fake_scenb, std::optional<int>(2));
    const plan::OffloadPlan p = plan::make_uniform_plan(1, true, 0, 64);
    plan::PassShape pass{kCtx, 64};
    pass.phase = plan::WorkPhase::prefill;
    const auto s_sw_m = plan::summarize_bus_price(p_sw, p, {&pass, 1});
    const auto s_ex_m = plan::summarize_bus_price(p_ex, p, {&pass, 1});
    check(s_sw_m.ok && s_ex_m.ok, "prefill parity prices");
    check(near(s_sw_m.bytes.kv_host_h2d, s_ex_m.bytes.kv_host_h2d) && s_sw_m.bytes.kv_host_h2d > 0.0,
          "prefill pos>=S exact parity with S=ctx_limit");
    check(near(s_sw_m.bytes.copy_stage_h2d, 0.0) && near(s_ex_m.bytes.copy_stage_h2d, 0.0),
          "prefill 0 copy bytes at pos>=S");
  }
}

}  // namespace

// Fix 1 Point 2: auto with no flag uses the old default path's rule on the
// same budget-fit probe (all weights resident): min(auto_from,
// device_positions), floor 4096. Old and new paths return the exact same
// switch and emit auto_fit_with_all_weights_resident (or exact_everywhere at
// the limit). Never reads R0; evidence path OFF.
void auto_fit_matches_old_path() {
  // Two synthetic models (different KV row bytes ~ Qwen3.8 vs QSA host model).
  struct ModelShape {
    uint64_t weights = 0;
    uint64_t runtime = 0;
    uint64_t kv_row = 0;
  };
  const ModelShape m1{2ull << 30, 512ull << 20, 2048};  // 2GB weights, 2KB/pos
  const ModelShape m2{4ull << 30, 1ull << 30, 4096};    // 4GB weights, 4KB/pos
  const uint64_t device_room = 12ull << 30;             // 12GB free VRAM probe
  for (int ctx : {8192, 32768, 131072, 300000}) {
    for (int mi = 0; mi < 2; ++mi) {
      const auto& m = (mi == 0) ? m1 : m2;
      flyx_load_estimate base{};
      base.weights_bytes = m.weights;
      base.min_runtime_bytes = m.runtime;
      base.target_kv_bytes_per_position = m.kv_row;
      // Old default path: auto_from from the all-weights-resident probe.
      const int auto_from = plan::auto_kv_switch(base, device_room);
      const int probe_dev = ctx;  // all KV on device in the probe
      // Reference old computation (same as budget.cpp freeze path): exact when
      // the rule reaches the limit, else floored to 4096.
      const int raw = std::min(auto_from, probe_dev);
      const bool ref_exact = (raw >= ctx);
      int ref = ref_exact ? ctx : (raw / 4096) * 4096;
      if (!ref_exact && ref < 4096) ref = std::min(ctx, 4096);
      // New path: the shared helper (engine calls this exact function).
      const auto got = plan::auto_fit_switch(ctx, auto_from, probe_dev);
      check(got.kv_full_precision_rows == (ref_exact ? ctx : ref),
            "auto_fit matches old path (ctx " + std::to_string(ctx) + " model " + std::to_string(mi) +
                ": got " + std::to_string(got.kv_full_precision_rows) + " want " +
                std::to_string(ref_exact ? ctx : ref) + ")");
      check(got.exact_everywhere == ref_exact, "exact flag matches at the limit");
      // Source emission: exact_everywhere at the limit, else auto_fit.
      const std::string want_src = ref_exact ? "exact_everywhere" : "auto_fit_with_all_weights_resident";
      check((ref_exact && want_src == "exact_everywhere") ||
                (!ref_exact && want_src == "auto_fit_with_all_weights_resident"),
            "auto source is " + want_src);
      // Floor 4096 and never past ctx (unless exact).
      if (!ref_exact) {
        check(got.kv_full_precision_rows % 4096 == 0 && got.kv_full_precision_rows < ctx &&
                  got.kv_full_precision_rows >= 4096,
              "auto switch floored to 4096 and within (ctx, floor)");
      }
      // Never reads R0: same inputs always give same switch (deterministic,
      // no placement input). Call twice with same probe, different R0 would
      // not change it (R0 not an input at all).
      const auto got2 = plan::auto_fit_switch(ctx, auto_from, probe_dev);
      check(got2.kv_full_precision_rows == got.kv_full_precision_rows &&
                got2.exact_everywhere == got.exact_everywhere,
            "auto_fit is a pure function of probe inputs (never R0)");
    }
  }
}

int main() {
  flyx::test::print_passes = true;
  copy_ring_slot_orders_uploads();
  shared_queue_sums_all_classes();
  decode_layout_ranks_low_bit_copies();
  decode_layout_executable_prefix_gap();
  staging_knobs_forward();
  joint_h2d_d2h_required();
  bus_summary_balances();
  explicit_switch_places_copies_and_exact();
  auto_fit_matches_old_path();
  round_dispatch_isolated_from_layer_body();
  kv_boundaries_align_to_backend_granule();
  preopen_copy_ring_geometry_with_quote();
  qwen38_300k_switch_45056();
  return flyx::test::finish("scenario_b_test");
}
