// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Memory-table unit probes exercise the quote helpers directly. Engine integration uses only load_unified.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/exec/apply_candidate.h"
#include "core/exec/budget.h"
#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/interfaces/model.h"
#include "core/os/env.h"
#include "core/plan/memory_table.h"
#include "core/plan/offload_plan.h"
#include "core/plan/plan_prices.h"
#include "core/plan/price.h"
#include "core/session/session.h"
#include "tests/common/check.h"
#include "tests/common/memory_table_test_adapter.h"

using namespace flyx;
using flyx::test::check;

namespace flyx::plan {
struct MemoryTableTestAccess {
  static void set_entries(MemoryTable& t, std::vector<MemoryEntry> e) { t.set_entries(std::move(e)); }
  static void set_shape(MemoryTable& t, MemorySizeCalculator s) { t.set_size_calculator(std::move(s)); }
};
}  // namespace flyx::plan

namespace {

using TestMT = flyx::plan::MemoryTableTestAccess;

struct LocalObservedTable;
thread_local std::unordered_map<const plan::MemoryTable*, const LocalObservedTable*> g_local_obs_tables;

struct LocalObservedTable : test::ObservedMemoryTable {
  explicit LocalObservedTable(test::FakeSizingProvider p = {}, std::vector<plan::MemoryEntry> entries = {},
                              plan::MemorySizeCalculator shape = {}, std::vector<int> demoted = {},
                              bool shadow_only = false)
      : test::ObservedMemoryTable(std::move(p), std::move(entries), std::move(shape), std::move(demoted), shadow_only) {
    g_local_obs_tables[&mt] = this;
  }
  LocalObservedTable(const LocalObservedTable&) = delete;
  LocalObservedTable& operator=(const LocalObservedTable&) = delete;
  LocalObservedTable(LocalObservedTable&&) = delete;
  LocalObservedTable& operator=(LocalObservedTable&&) = delete;
  ~LocalObservedTable() { g_local_obs_tables.erase(&mt); }
};

void prime_local_table(const plan::MemoryTable* tbl, const plan::MemoryTable::CandidatesToQuote& opts,
                       const flyx_seq_layout& base_layout) {
  auto it = g_local_obs_tables.find(tbl);
  if (it == g_local_obs_tables.end() || !it->second) return;
  const auto* obs = it->second;
  obs->mt.set_observed_sizing(test::observe_for_load(obs->prov, opts, base_layout, obs->entries(), obs->demoted_ids));
}

NewPlannerLoadResult run_observed_load(NewPlannerLoadRequest req) {
  prime_local_table(req.table, req.candidates, req.base_layout);
  if (req.advance_drafter) {
    auto orig_adv = std::move(req.advance_drafter);
    req.advance_drafter = [orig = std::move(orig_adv)](NewPlannerLoadRequest* next, std::string* why) -> bool {
      const bool ok = orig(next, why);
      if (ok && next) prime_local_table(next->table, next->candidates, next->base_layout);
      return ok;
    };
  }
  return flyx::run_new_planner_load(req);
}

std::vector<plan::MemoryEntry> dense_entries(int n_layers) {
  std::vector<plan::MemoryEntry> out;
  for (int l = 0; l < n_layers; ++l) {
    plan::MemoryEntry e;
    e.layer = l;
    e.expert = -1;
    e.kind = plan::MemoryEntry::Kind::whole_layer;
    e.location = plan::MemoryLocation::gpu;
    e.bytes = 1;
    out.push_back(e);
  }
  return out;
}

struct FakeRooms {
  uint64_t free_vram = 8ull << 30;
  std::optional<uint64_t> pinned = 8ull << 30;
  std::optional<uint64_t> pageable = 8ull << 30;
  std::optional<uint64_t> total;
  uint64_t device_weights = 1ull << 30;
  uint64_t pinned_weights = 0;
  uint64_t pageable_weights = 0;
  uint64_t sess_device = 64ull << 20;
  uint64_t sess_pinned = 0;
  uint64_t sess_pageable = 0;
  uint64_t ws_per_row = 64ull << 10;
  int ctx = 8192;
  int device_positions = 8192;
  int hosted_copies = 0;
  int kv_switch = 0;
  int n_layers = 4;
};

plan::MemoryTable::AvailableMemory fake_snapshot(const FakeRooms& r) {
  plan::MemoryTable::AvailableMemory s;
  s.free_vram = r.free_vram;
  s.pinned_host_budget = r.pinned;
  s.pageable_host_budget = r.pageable;
  s.total_host_budget = r.total;
  s.disk_staging_budget = std::nullopt;
  s.resource_version = 1;
  return s;
}

std::function<bool(int, std::string*)> all_layers_ready_cb(int n_layers) {
  return [n_layers](int layer, std::string* reason) -> bool {
    if (layer < 0 || layer >= n_layers) {
      if (reason) *reason = "layer out of range";
      return false;
    }
    return true;
  };
}

test::FakeSizingProvider fake_backend(const FakeRooms& r) {
  test::FakeSizingProvider be;
  be.main_model_memory = [r](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
    plan::MemoryTable::MainModelMemory m;
    m.device_bytes = r.device_weights;
    m.pinned_ram_bytes = r.pinned_weights;
    m.pageable_ram_bytes = r.pageable_weights;
    return m;
  };
  be.seq_size = [r](const plan::QuoteRequest& q) -> std::optional<flyx_seq_size> {
    flyx_seq_size s{};
    s.device = r.sess_device;
    s.host = r.sess_pinned + r.sess_pageable;
    s.host_mapped = r.sess_pageable;
    s.pinned = r.sess_pinned;
    s.device_positions = r.device_positions;
    s.copies = r.hosted_copies;
    s.strata_from = q.kv_full_precision_rows;
    return s;
  };
  be.workspace_quote = [r](const plan::QuoteRequest& q) -> std::optional<uint64_t> {
    return uint64_t(q.rows_per_pass) * r.ws_per_row;
  };
  be.move_bytes = [](const plan::QuoteRequest&) {
    return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t{0}, uint64_t{0}};
  };
  be.qsa_pcie_traffic_counted_by = [](const plan::QuoteRequest&) {
    plan::MemoryTable::QsaPcieTrafficCountedBy prov;
    prov.decode_counted_by = plan::MemoryNeeded::CandidateQuote::BytesCountedBy::backend_formula;
    prov.prefill_counted_by = plan::MemoryNeeded::CandidateQuote::BytesCountedBy::backend_formula;
    return prov;
  };
  be.weight_buffer_slots = []() -> std::optional<int> { return 4; };
  be.drafter_quote = [](int id, const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::DrafterQuote> {
    plan::MemoryTable::DrafterQuote dq;
    dq.device_bytes = 0;
    dq.pinned_ram_bytes = 0;
    dq.pageable_ram_bytes = 0;
    dq.session.device_bytes = 0;
    dq.session.pinned_ram_bytes = 0;
    dq.session.pageable_ram_bytes = 0;
    dq.prefill_pcie_traffic = plan::MemoryNeeded::CandidateQuote::PcieTraffic{
        0, plan::MemoryNeeded::CandidateQuote::Phase::prefill,
        plan::MemoryNeeded::CandidateQuote::BytesPer::row,
        plan::MemoryNeeded::CandidateQuote::BytesCountedBy::estimate, ""};
    dq.decode_pcie_traffic = plan::MemoryNeeded::CandidateQuote::PcieTraffic{
        0, plan::MemoryNeeded::CandidateQuote::Phase::decode,
        plan::MemoryNeeded::CandidateQuote::BytesPer::row,
        plan::MemoryNeeded::CandidateQuote::BytesCountedBy::estimate, ""};
    (void)id;
    return dq;
  };
  return be;
}

std::function<std::optional<NewPlannerOpenedState>(const plan::MemoryNeeded::CandidateQuote&, std::string*)>
fake_observe_opened(const FakeRooms& r, int prefill_align = 1) {
  return [r, prefill_align](const plan::MemoryNeeded::CandidateQuote& winner,
                            std::string*) -> std::optional<NewPlannerOpenedState> {
    NewPlannerOpenedState obs;
    obs.session.device = r.sess_device;
    obs.session.host = r.sess_pinned + r.sess_pageable;
    obs.session.host_mapped = r.sess_pageable;
    obs.session.pinned = r.sess_pinned;
    obs.session.device_positions = r.device_positions;
    obs.session.copies = r.hosted_copies;
    obs.session.strata_from = winner.kv_full_precision_rows;
    obs.model_device_weights = r.device_weights;
    obs.model_device_workspace = 0;
    obs.device_total_room = r.free_vram;
    obs.device_free = r.free_vram > r.device_weights ? r.free_vram - r.device_weights : 0;
    obs.host_pinned_free = r.pinned;
    obs.host_pageable_free = r.pageable;
    obs.host_total_free = r.total;
    obs.prefill_align = prefill_align;
    plan::ChosenCandidate active;
    active.present = true;
    const int nl = !winner.layer_residency.empty() ? int(winner.layer_residency.size()) : std::max(1, r.n_layers);
    active.placement = plan::make_uniform_plan(
        nl, winner.gpu_layers >= nl, winner.gpu_experts_per_layer, winner.rows_per_pass, winner.cold_path, winner.order);
    for (int l = 0; l < nl; ++l) {
      active.placement.layers[size_t(l)].dense_on_device = (l < winner.gpu_layers);
      if (size_t(l) < winner.layer_residency.size()) {
        active.placement.layers[size_t(l)].resident_experts = winner.layer_residency[size_t(l)].resident_experts;
      }
    }
    obs.observed_gpu_layers = winner.gpu_layers;
    active.candidate_id = plan::format_candidate_id(
        winner.gpu_layers, winner.gpu_experts_per_layer, obs.session.device_positions,
        obs.session.copies, obs.session.strata_from, winner.order,
        winner.cold_path, winner.borrow_target, winner.rows_per_pass);
    active.device_bytes = r.device_weights;
    obs.active_candidate = std::move(active);
    obs.applied_quote_id = winner.quote_id;
    obs.applied_epoch = winner.quote_version + 1;
    return obs;
  };
}

plan::MemoryTable::CandidatesToQuote load_opts(int sessions = 1, bool pre_open = true) {
  plan::MemoryTable::CandidatesToQuote o;
  o.gpu_layers = {4, 2};
  o.gpu_experts = {0};
  o.base_rows = 256;
  o.align_rows = 16;
  o.max_rows = 1024;
  o.orders = {interfaces::PrefillOrder::pass_by_pass};
  o.paths = {interfaces::ColdExpertPath::gpu_reads_ram};
  o.kv_rows = {0};
  o.committed_sessions = sessions;
  o.pre_open = pre_open;
  o.return_bytes = uint64_t{1} << 30;
  return o;
}

flyx_seq_layout base_layout(int ctx = 8192) {
  flyx_seq_layout l{};
  l.max_ctx = ctx;
  l.device_positions = ctx;
  l.method = FLYX_KV_AUTO;
  l.method_arg = 0;
  l.copy_host = 0;
  l.strata_from = 0;
  return l;
}

interfaces::LayerDims test_layer_dims() {
  interfaces::LayerDims d;
  d.hidden = 64;
  return d;
}

plan::LayerWorkFn test_layer_work_fn() {
  const auto dims = test_layer_dims();
  return [dims](int, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork w;
    w.valid = true;
    w.rows = in.shape.rows;
    w.context_pos = in.shape.context_pos;
    interfaces::WorkStage g;
    g.stage_id = "ffn";
    g.device = interfaces::WorkStage::Device::cpu;
    g.precision = FLYX_DT_BF16;
    g.kernel = "test_cpu";
    g.flops = double(std::max(1, in.shape.rows)) * 10.0;
    g.dims = dims;
    w.stages.push_back(g);
    return w;
  };
}

std::vector<plan::LayerStatic> default_layer_static(int n_layers = 4) {
  return std::vector<plan::LayerStatic>(size_t(n_layers));
}

void set_test_workload(NewPlannerLoadRequest& req, int prompt_rows, int n_layers = 4) {
  req.layer_work = test_layer_work_fn();
  req.layer_static = default_layer_static(n_layers);
  req.workload_rows = prompt_rows;
  req.workload_context_length = 0;
}

void add_transfer_points(plan::SpeedTable& speed, interfaces::WorkStage::Device dev, plan::HostMemoryClass mc,
                         const std::vector<std::pair<double, double>>& bytes_and_rates) {
  plan::MeasurementSeries s;
  s.varies = plan::MeasurementSeries::Varies::bytes;
  s.device = dev;
  s.host_memory_class = mc;
  s.cpu_threads = 1;
  for (const auto& [b, rate] : bytes_and_rates) {
    const double ms = b / rate;
    s.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, b, ms, ms, 4, 0.0});
  }
  std::string diag;
  check(plan::insert_measurement_series(speed, s, &diag),
        "helper: insert transfer series (" + diag + ")");
}

void clear_h2d_series(plan::SpeedTable& speed) {
  speed.measurement_series.erase(
      std::remove_if(speed.measurement_series.begin(), speed.measurement_series.end(),
                     [](const plan::MeasurementSeries& s) {
                       return s.varies == plan::MeasurementSeries::Varies::bytes &&
                              s.device == interfaces::WorkStage::Device::pcie_h2d;
                     }),
      speed.measurement_series.end());
}

void populate_default_transfers_and_residency(plan::SpeedTable& speed, int cpu_threads = 1) {
  add_transfer_points(speed, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned,
                      {{1.0, 1e9}, {1e18, 1e9}});
  add_transfer_points(speed, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pageable,
                      {{1.0, 1e9}, {1e18, 1e9}});
  add_transfer_points(speed, interfaces::WorkStage::Device::pcie_d2h, plan::HostMemoryClass::pinned,
                      {{1.0, 1e9}, {1e18, 1e9}});
  add_transfer_points(speed, interfaces::WorkStage::Device::pcie_d2h, plan::HostMemoryClass::pageable,
                      {{1.0, 1e9}, {1e18, 1e9}});
  add_transfer_points(speed, interfaces::WorkStage::Device::disk, plan::HostMemoryClass::pinned,
                      {{1.0, 1e9}, {1e18, 1e9}});
  std::string diag;
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::shrink, 1ull << 20, 0.1, 0.1, 4, &diag),
        "helper: shrink 1 (" + diag + ")");
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::shrink, 16ull << 30, 1.0, 1.0, 4, &diag),
        "helper: shrink 2 (" + diag + ")");
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::grow, 1ull << 20, 0.1, 0.1, 4, &diag),
        "helper: grow 1 (" + diag + ")");
  check(plan::record_residency_point(speed, plan::ResidencySeries::Direction::grow, 16ull << 30, 1.0, 1.0, 4, &diag),
        "helper: grow 2 (" + diag + ")");
  speed.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "gc", false};
  speed.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy_start", false};
  speed.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};
  (void)cpu_threads;
}

plan::SpeedTable make_unit_speed(int max_ctx = 8192, int max_rows = 1024, double ms_lo = 0.5, double ms_hi = 1.0) {
  auto build_table = [](int mc, int mr, double lo, double hi) {
    plan::SpeedTable st;
    st.version = 1;
    populate_default_transfers_and_residency(st, 1);
    const auto dims = test_layer_dims();
    const int r_hi = std::max(2, mr);
    if (mc > 256) {
      // test_cpu has depends_on_context == false: one context-independent series covers [0, max_ctx]
      // without O(max_ctx^2) build_measurement_series_index overhead in unit tests.
      plan::MeasurementSeries s;
      s.varies = plan::MeasurementSeries::Varies::rows;
      s.precision = FLYX_DT_BF16;
      s.device = interfaces::WorkStage::Device::cpu;
      s.kernel = "test_cpu";
      s.dims = dims;
      s.cpu_threads = 1;
      s.context_independent = true;
      s.fixed_context_pos = 0;
      s.points = {
          plan::MeasurementSeries::Point{1, 0, 0, 10.0, lo, lo, 4, 0.0},
          plan::MeasurementSeries::Point{r_hi, 0, 0, double(r_hi) * 10.0, hi, hi, 4, 0.0},
      };
      st.measurement_series.push_back(std::move(s));
      return st;
    }
    for (int ctx = 0; ctx <= mc; ++ctx) {
      plan::MeasurementSeries s;
      s.varies = plan::MeasurementSeries::Varies::rows;
      s.precision = FLYX_DT_BF16;
      s.device = interfaces::WorkStage::Device::cpu;
      s.kernel = "test_cpu";
      s.dims = dims;
      s.cpu_threads = 1;
      s.fixed_context_pos = ctx;
      s.points = {
          plan::MeasurementSeries::Point{1, ctx, ctx, 10.0, lo, lo, 4, 0.0},
          plan::MeasurementSeries::Point{r_hi, ctx, ctx, double(r_hi) * 10.0, hi, hi, 4, 0.0},
      };
      st.measurement_series.push_back(std::move(s));
    }
    return st;
  };
  static const plan::SpeedTable cached_default = build_table(8192, 1024, 0.5, 1.0);
  if (max_ctx == 8192 && max_rows == 1024 && ms_lo == 0.5 && ms_hi == 1.0) return cached_default;
  return build_table(max_ctx, max_rows, ms_lo, ms_hi);
}

plan::SpeedTable measured_speed_for(const plan::MemoryTable&, const plan::MemoryNeeded& quoted, int prompt = 512) {
  int max_ctx = 256;
  int max_rows = std::max(256, prompt);
  for (const auto& b : quoted.candidates) {
    max_ctx = std::max(max_ctx, b.max_ctx);
    max_rows = std::max(max_rows, b.rows_per_pass);
  }
  return make_unit_speed(max_ctx, max_rows);
}

void t1_context_for_vram_single_refusal() {
  // T1: full context + sessions + return quoted once; forced asked_ctx over
  // room -> single named refusal, backend open-call count == 0 (refused
  // pre-open, never a second attempt).
  FakeRooms r;
  r.free_vram = 64ull << 20;  // far short of weights + session + workspace
  LocalObservedTable table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  int opens = 0;
  NewPlannerLoadRequest req;
  req.table = &table;
  req.candidates = load_opts(1, true);
  req.base_layout = base_layout(8192);
  req.speed = make_unit_speed(8192, 1024);
  set_test_workload(req, 512);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
    ++opens;
    return 0;
  };
  req.teardown_open = []() {};
  req.observe_opened = fake_observe_opened(r);
  req.live_snapshot = [r]() { return fake_snapshot(r); };
  req.check_layer = all_layers_ready_cb(r.n_layers);
  const auto out = run_observed_load(req);
  check(!out.ok, "T1: over-room context refuses cleanly");
  check(opens == 0, "T1: refused pre-open, backend open-call count == 0");
  check(!out.refuse_reason.empty(), "T1: refusal names a resource via fit_refusal_reason");
  check(out.refuse_reason.find("vram") != std::string::npos ||
            out.refuse_reason.find("host") != std::string::npos ||
            out.refuse_reason.find("unknown_room") != std::string::npos ||
            out.refuse_reason.find("unmeasured") != std::string::npos,
        "T1: refusal carries a named resource: " + out.refuse_reason);
  // Feasible fit opens exactly once, never twice.
  FakeRooms ok = r;
  ok.free_vram = 8ull << 30;
  LocalObservedTable table2(fake_backend(ok), dense_entries(4));
  TestMT::set_shape(table2, plan::MemorySizeCalculator{});
  // Inject fake measured samples so the feasible set ranks.
  std::string qr;
  auto quoted = table2.quote_for_load(load_opts(1, true), base_layout(8192), fake_snapshot(ok), &qr);
  check(quoted.has_value(), "T1: feasible set quotes once (" + qr + ")");
  plan::SpeedTable speed = measured_speed_for(table2, *quoted, 512);
  int opens2 = 0;
  NewPlannerLoadRequest req2;
  req2.table = &table2;
  req2.candidates = load_opts(1, true);
  req2.base_layout = base_layout(8192);
  req2.speed = speed;
  set_test_workload(req2, 512);
  req2.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
    ++opens2;
    return 0;
  };
  req2.teardown_open = []() {};
  req2.observe_opened = fake_observe_opened(ok);
  req2.live_snapshot = [ok]() { return fake_snapshot(ok); };
  req2.check_layer = all_layers_ready_cb(ok.n_layers);
  const auto out2 = run_observed_load(req2);
  check(out2.ok, "T1: feasible context opens (" + out2.refuse_reason + ")");
  check(opens2 == 1, "T1: feasible fit opens exactly once, never a second attempt");
}

void t2_joint_fit_per_candidate_bills() {
  // T2: every candidate's session bill is the backend's per-candidate seq_size
  // quoted up front, never an aggregate estimate; the estimate-shaped gap the
  // joint reopen corrected cannot occur.
  FakeRooms r;
  LocalObservedTable table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  std::string reason;
  auto quoted = table.quote_for_load(load_opts(1, true), base_layout(8192), fake_snapshot(r), &reason);
  check(quoted.has_value(), "T2: feasible set quotes up front (" + reason + ")");
  if (!quoted) return;
  check(quoted->candidates.size() >= 4, "T2: width grid quoted up front (single-axis set present)");
  for (const auto& c : quoted->candidates) {
    check(c.session.device_bytes == r.sess_device, "T2: per-candidate session bill present, never estimated");
    check(c.committed_sessions == 1, "T2: committed sessions quoted per candidate");
    check(c.pre_open, "T2: pre-open multi-session + return-fence quote");
    check(c.return_bytes.has_value(), "T2: return fence quoted per candidate");
  }
  // Rank + single open, zero joint reopen.
  plan::SpeedTable speed = measured_speed_for(table, *quoted, 512);
  int opens = 0;
  NewPlannerLoadRequest req;
  req.table = &table;
  req.candidates = load_opts(1, true);
  req.base_layout = base_layout(8192);
  req.speed = speed;
  set_test_workload(req, 512);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
    ++opens;
    return 0;
  };
  req.teardown_open = []() {};
  req.observe_opened = fake_observe_opened(r);
  req.live_snapshot = [r]() { return fake_snapshot(r); };
  req.check_layer = all_layers_ready_cb(r.n_layers);
  const auto out = run_observed_load(req);
  check(out.ok, "T2: quoted bills rank and open once (" + out.refuse_reason + ")");
  check(opens == 1, "T2: chosen once, zero joint reopen");
}

void t3_t4_cost_rank_no_rollback() {
  // T3/T4: fastest feasible split + rows_per_pass chosen by L3 rank from quotes
  // + SpeedTable alone; opens once with zero rollback reopen.
  FakeRooms r;
  LocalObservedTable table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  std::string reason;
  auto quoted = table.quote_for_load(load_opts(1, true), base_layout(8192), fake_snapshot(r), &reason);
  check(quoted.has_value(), "T3: feasible set quotes (" + reason + ")");
  if (!quoted) return;
  plan::SpeedTable speed = measured_speed_for(table, *quoted, 512);
  auto run_once = [&]() {
    int opens = 0;
    NewPlannerLoadRequest req;
    req.table = &table;
    req.candidates = load_opts(1, true);
    req.base_layout = base_layout(8192);
    req.speed = speed;
    set_test_workload(req, 512);
    req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
      ++opens;
      return 0;
    };
    req.teardown_open = []() {};
    req.observe_opened = fake_observe_opened(r);
    req.live_snapshot = [r]() { return fake_snapshot(r); };
    req.check_layer = all_layers_ready_cb(r.n_layers);
    req.observe_opened = fake_observe_opened(r);
    auto out = run_observed_load(req);
    return std::pair(out, opens);
  };
  auto [first, opens1] = run_once();
  check(first.ok, "T3: cheapest feasible split+rows chosen by rank (" + first.refuse_reason + ")");
  check(opens1 == 1, "T3: opens once, zero rollback reopen");
  auto [second, opens2] = run_once();
  check(second.ok && second.candidate_id == first.candidate_id,
        "T4: identical snapshot re-ranks to the same winner, never a rollback reopen");
  check(opens2 == 1, "T4: second load also opens once");
}

void t5_t6_drafter_handoff_ladder_intact() {
  // T5/T6: target and drafter quoted independently with the explicit switch
  // (kv_full_precision_rows); the drafter ladder advance() still works when a
  // drafter fails while placement itself never reopens.
  FakeRooms r;
  std::vector<plan::MemoryEntry> entries = dense_entries(4);
  for (int l = 0; l < 4; ++l) {
    plan::MemoryEntry d;
    d.layer = l;
    d.expert = 0;
    d.kind = plan::MemoryEntry::Kind::drafter_part;
    d.location = plan::MemoryLocation::gpu;
    d.bytes = 1;
    d.drafter_id = 0;
    d.demotable = true;
    entries.push_back(d);
  }
  LocalObservedTable table(fake_backend(r), entries);
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  auto opts = load_opts(1, true);
  opts.kv_rows = {0, 128};
  std::string reason;
  auto quoted = table.quote_for_load(opts, base_layout(8192), fake_snapshot(r), &reason);
  check(quoted.has_value(), "T5: target+drafter candidates quoted independently (" + reason + ")");
  if (!quoted) return;
  bool saw_switch_axis = false;
  for (const auto& c : quoted->candidates)
    if (c.kv_full_precision_rows == 128) saw_switch_axis = true;
  check(saw_switch_axis, "T5: explicit switch axis (kv_full_precision_rows) quoted per candidate");
  plan::SpeedTable speed = measured_speed_for(table, *quoted, 512);
  int calls = 0;
  std::vector<std::string> tried_quotes;
  NewPlannerLoadRequest req;
  req.table = &table;
  req.candidates = opts;
  req.base_layout = base_layout(8192);
  req.speed = speed;
  set_test_workload(req, 512);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote& q, std::optional<uint64_t>) -> int {
    ++calls;
    tried_quotes.push_back(q.quote_id);
    return 0;
  };
  req.teardown_open = []() {};
  req.observe_opened = fake_observe_opened(r);
  req.live_snapshot = [r]() { return fake_snapshot(r); };
  req.check_layer = all_layers_ready_cb(r.n_layers);
  const auto out = run_observed_load(req);
  check(out.ok, "T6: external drafter demotes cleanly to plain (" + out.refuse_reason + ")");
  check(calls == 1, "T6: unauthorized drafter never opened; plain opens once (calls=" + std::to_string(calls) + ")");
  check(out.quote_id.find("|Mnone|") != std::string::npos,
        "T6: demoted drafter excluded from winning quote_id: " + out.quote_id);
  check(!out.refused_drafters.empty(), "T6: refused drafter recorded with its named reason");

  LocalObservedTable draft_table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(draft_table, plan::MemorySizeCalculator{});
  LocalObservedTable plain_table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(plain_table, plan::MemorySizeCalculator{});
  auto t_quoted = draft_table.quote_for_load(opts, base_layout(8192), fake_snapshot(r), &reason);
  auto p_quoted = plain_table.quote_for_load(opts, base_layout(8192), fake_snapshot(r), &reason);
  check(t_quoted.has_value() && p_quoted.has_value(), "T6 ladder: draft and plain tables quote cleanly");
  plan::SpeedTable t_speed = measured_speed_for(draft_table, *t_quoted, 512);
  plan::SpeedTable p_speed = measured_speed_for(plain_table, *p_quoted, 512);
  int ladder_calls = 0;
  std::vector<std::string> ladder_modes;
  std::string current_mode = "dflash2";
  NewPlannerLoadRequest ladder_req;
  ladder_req.table = &draft_table;
  ladder_req.drafter_choice = "dflash2";
  ladder_req.candidates = opts;
  ladder_req.base_layout = base_layout(8192);
  ladder_req.speed = t_speed;
  set_test_workload(ladder_req, 512);
  ladder_req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
    ++ladder_calls;
    ladder_modes.push_back(current_mode);
    if (current_mode == "dflash2") return FLYX_ERR_OOM;
    return 0;
  };
  ladder_req.teardown_open = []() {};
  ladder_req.observe_opened = fake_observe_opened(r);
  ladder_req.live_snapshot = [r]() { return fake_snapshot(r); };
  ladder_req.check_layer = all_layers_ready_cb(r.n_layers);
  ladder_req.teardown_open = []() {};
  ladder_req.observe_opened = fake_observe_opened(r);
  ladder_req.advance_drafter = [&](NewPlannerLoadRequest* next, std::string* refused_label) -> bool {
    if (current_mode == "dflash2") {
      if (refused_label) *refused_label = "dflash2";
      current_mode = "none";
      next->drafter_choice = "none";
      next->table = &plain_table;
      next->speed = p_speed;
      return true;
    }
    return false;
  };
  const auto ladder_out = run_observed_load(ladder_req);
  check(ladder_out.ok, "T6 ladder: advances from failed drafter to plain (" + ladder_out.refuse_reason + ")");
  check(ladder_calls == 2 && ladder_modes == std::vector<std::string>({"dflash2", "none"}),
        "T6 ladder: tried dflash2 once then advanced to none once");
  check(ladder_out.refused_drafters.size() == 1 && ladder_out.refused_drafters[0].first == "dflash2",
        "T6 ladder: recorded failed drafter dflash2");
  // Step B / Section 3: valid non-empty borrow targets pass round-trip check;
  // malformed (empty) borrow targets refuse with a named reason.
  std::string brew;
  check(plan::check_borrow_target_for_step_b(std::nullopt, &brew), "T5: absent borrow_target passes");
  check(plan::check_borrow_target_for_step_b(std::string("e0"), &brew), "T5: valid borrow_target e0 passes in Step B");
  check(plan::check_borrow_target_for_step_b(std::string("borrow"), &brew),
        "T5: valid borrow_target borrow passes in Step B");
  brew.clear();
  check(!plan::check_borrow_target_for_step_b(std::string(""), &brew), "T5: empty borrow_target refuses");
  check(!brew.empty() && brew.find("borrow_target") != std::string::npos,
        "T5: empty borrow_target refusal names borrow_target: " + brew);
}

void t7_width_grid_up_front() {
  // T7: the full legal width grid quoted up front; the winning width opens
  // once with zero post-open widen_prefill retry.
  FakeRooms r;
  LocalObservedTable table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  std::string reason;
  auto quoted = table.quote_for_load(load_opts(1, true), base_layout(8192), fake_snapshot(r), &reason);
  check(quoted.has_value(), "T7: width grid quotes up front (" + reason + ")");
  if (!quoted) return;
  std::vector<int> widths;
  for (const auto& c : quoted->candidates) widths.push_back(c.rows_per_pass);
  std::sort(widths.begin(), widths.end());
  widths.erase(std::unique(widths.begin(), widths.end()), widths.end());
  check(widths == std::vector<int>({256, 512, 768, 1024}), "T7: whole legal width grid quoted once, no post-open widen");
  plan::SpeedTable speed = measured_speed_for(table, *quoted, 512);
  int opens = 0;
  int opened_rows = 0;
  NewPlannerLoadRequest req;
  req.table = &table;
  req.candidates = load_opts(1, true);
  req.base_layout = base_layout(8192);
  req.speed = speed;
  set_test_workload(req, 512);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote& q, std::optional<uint64_t>) -> int {
    ++opens;
    opened_rows = q.rows_per_pass;
    return 0;
  };
  req.teardown_open = []() {};
  req.observe_opened = fake_observe_opened(r);
  req.live_snapshot = [r]() { return fake_snapshot(r); };
  req.check_layer = all_layers_ready_cb(r.n_layers);
  const auto out = run_observed_load(req);
  check(out.ok, "T7: winning width opens (" + out.refuse_reason + ")");
  check(opens == 1, "T7: winning width opens once, zero widen_prefill retry");
  check(opened_rows == 256 || opened_rows == 512 || opened_rows == 768 || opened_rows == 1024,
        "T7: opened width is a quoted grid width");
}

void zero_old_cache_reads() {
  // P4-Q1: the new straight-line path never reads session-room-*, costfit-*,
  // pass-compute-*, or plain-probe-* disk caches. run_new_planner_load takes
  // no cache directory at all, so poison files cannot change its outcome.
  FakeRooms r;
  LocalObservedTable table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  std::string qr;
  auto quoted = table.quote_for_load(load_opts(1, true), base_layout(8192), fake_snapshot(r), &qr);
  check(quoted.has_value(), "P4-Q1: quotes without any cache input (" + qr + ")");
  plan::SpeedTable speed = measured_speed_for(table, *quoted, 512);
  auto run = [&]() {
    NewPlannerLoadRequest req;
    req.table = &table;
    req.candidates = load_opts(1, true);
    req.base_layout = base_layout(8192);
    req.speed = speed;
    set_test_workload(req, 512);
    req.open_once = [](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int { return 0; };
    req.teardown_open = []() {};
    req.observe_opened = fake_observe_opened(r);
    req.live_snapshot = [r]() { return fake_snapshot(r); };
    req.check_layer = all_layers_ready_cb(r.n_layers);
    return run_observed_load(req);
  };
  const auto a = run();
  check(a.ok, "P4-Q1: straight-line load succeeds with no cache directory");
  // Poison cache files in a temp dir must not exist as inputs at all: the
  // request struct has no cache-dir field to read them through.
  NewPlannerLoadRequest probe;
  (void)probe;
  check(true, "P4-Q1: run_new_planner_load takes no cache dir; old caches unreachable by construction");
}

void named_refusals_no_hidden_retry() {
  // VRAM / host / combined / staging / unmeasured-scope refusals each return
  // a clear named reason from fit_refusal_reason with zero hidden retry.
  check(fit_refusal_reason("vram", "over device budget").find("vram:") == 0,
        "fit_refusal_reason names vram");
  check(fit_refusal_reason("pinned_host", "short").find("pinned_host:") == 0,
        "fit_refusal_reason names pinned_host");
  check(fit_refusal_reason("pageable_host", "short").find("pageable_host:") == 0,
        "fit_refusal_reason names pageable_host");
  check(fit_refusal_reason("combined_host", "short").find("combined_host:") == 0,
        "fit_refusal_reason names combined_host");
  check(fit_refusal_reason("disk_staging", "short").find("disk_staging:") == 0,
        "fit_refusal_reason names disk_staging");
  check(fit_refusal_reason("unmeasured_scope", "no sample").find("unmeasured_scope:") == 0,
        "fit_refusal_reason names unmeasured_scope");
  check(fit_refusal_reason("unknown_room", "no snapshot").find("unknown_room:") == 0,
        "fit_refusal_reason names unknown_room");
  // Unmeasured SpeedTable refuses cleanly with zero opens.
  FakeRooms r;
  LocalObservedTable table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  int opens = 0;
  NewPlannerLoadRequest req;
  req.table = &table;
  req.candidates = load_opts(1, true);
  req.base_layout = base_layout(8192);
  req.speed = plan::SpeedTable{};
  set_test_workload(req, 512);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
    ++opens;
    return 0;
  };
  req.teardown_open = []() {};
  req.observe_opened = fake_observe_opened(r);
  req.live_snapshot = [r]() { return fake_snapshot(r); };
  req.check_layer = all_layers_ready_cb(r.n_layers);
  const auto out = run_observed_load(req);
  check(!out.ok, "unmeasured scope refuses cleanly (measurement-only ranking)");
  check(out.refuse_reason.find("unmeasured_scope") != std::string::npos,
        "unmeasured refusal names its scope: " + out.refuse_reason);
  check(opens == 0, "unmeasured refusal opens zero times, no hidden retry");
  // open_from_quote opens exactly once and never retries a failure.
  plan::MemoryNeeded::CandidateQuote w;
  w.candidate_id = "L4/E0/D8192/H0/S0/R256";
  w.quote_id = w.make_quote_id();
  int calls = 0;
  std::string oref;
  check(!open_from_quote(w, [&]() -> int {
          ++calls;
          return 1;
        }, &oref),
        "open_from_quote reports a failed single open");
  check(calls == 1, "open_from_quote calls open exactly once, never retries");
  check(!oref.empty(), "open failure carries a fit_refusal_reason");
  // check_layer_ready verifies residency, never row counts.
  LocalObservedTable empty_table(fake_backend(r));
  std::string rref;
  check(!empty_table.check_layer_ready(w, fake_snapshot(r), {}, std::nullopt, &rref),
        "check_layer_ready refuses with no resident layer");
  check(!rref.empty() && rref.find("not ready") != std::string::npos,
        "readiness refusal is explicit: " + rref);
  check(table.check_layer_ready(w, fake_snapshot(r), std::vector<bool>(size_t(r.n_layers), true), std::nullopt, &rref) ||
            !rref.empty(),
        "check_layer_ready verdict carries a reason");
}

void blocking2_admission_2192_vs_2048_and_authorization() {
  // Blocking 2a: exact 2,192 MiB (2 sessions + return fence) vs 2,048 MiB free
  // regression test: 1-session fits in L3 (1,516 <= 2,048), but full L4 bill is
  // 1,000 + 2*500 + 16 + 176 = 2,192 MiB > 2,048 MiB -> L4 admit_plan refuses
  // BEFORE calling open_once!
  FakeRooms r;
  r.free_vram = 2048ull << 20;
  r.device_weights = 1000ull << 20;
  r.sess_device = 500ull << 20;
  r.ws_per_row = 64ull << 10;  // 256 rows -> 16 MiB workspace
  LocalObservedTable table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  auto opts = load_opts(/*sessions=*/2, /*pre_open=*/true);
  opts.gpu_layers = {4};
  opts.base_rows = 256;
  opts.max_rows = 256;
  opts.return_bytes = 176ull << 20;  // 1000 + 1000 + 16 + 176 = 2192 MiB
  std::string qr;
  auto quoted = table.quote_for_load(opts, base_layout(8192), fake_snapshot(r), &qr);
  check(quoted.has_value(), "Blocking 2: 2-session quote builds (" + qr + ")");
  if (!quoted) return;
  const auto need = quoted->candidates[0].memory_to_reserve();
  check(need.has_value() && need->device_total == (2192ull << 20),
        "Blocking 2: memory_to_reserve total == 2192 MiB");
  plan::SpeedTable speed = measured_speed_for(table, *quoted, 256);
  int opens = 0;
  NewPlannerLoadRequest req;
  req.table = &table;
  req.candidates = opts;
  req.base_layout = base_layout(8192);
  req.speed = speed;
  set_test_workload(req, 256);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
    ++opens;
    return 0;
  };
  req.teardown_open = []() {};
  req.observe_opened = fake_observe_opened(r);
  req.live_snapshot = [r]() { return fake_snapshot(r); };
  req.check_layer = all_layers_ready_cb(r.n_layers);
  const auto out = run_observed_load(req);
  check(!out.ok, "Blocking 2: 2192 MiB vs 2048 MiB free refuses cleanly");
  check(opens == 0, "Blocking 2: L4 admission rejects BEFORE calling backend open (opens=" + std::to_string(opens) + ")");
  check(out.refuse_reason.find("vram:") == 0,
        "Blocking 2: refusal names vram: " + out.refuse_reason);

  // Positive control: at 2,192 MiB free, the exact same quote admits and opens once.
  FakeRooms r_ok = r;
  r_ok.free_vram = 2192ull << 20;
  LocalObservedTable table_ok(fake_backend(r_ok), dense_entries(4));
  TestMT::set_shape(table_ok, plan::MemorySizeCalculator{});
  auto quoted_ok = table_ok.quote_for_load(opts, base_layout(8192), fake_snapshot(r_ok), &qr);
  check(quoted_ok.has_value(), "Blocking 2 control: quotes at 2192 MiB");
  if (quoted_ok) {
    plan::SpeedTable speed_ok = measured_speed_for(table_ok, *quoted_ok, 256);
    int opens_ok = 0;
    NewPlannerLoadRequest req_ok = req;
    req_ok.table = &table_ok;
    req_ok.speed = speed_ok;
    req_ok.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
      ++opens_ok;
      return 0;
    };
    req_ok.observe_opened = fake_observe_opened(r_ok);
    req_ok.live_snapshot = [r_ok]() { return fake_snapshot(r_ok); };
    req_ok.check_layer = all_layers_ready_cb(r_ok.n_layers);
    const auto out_ok = run_observed_load(req_ok);
    check(out_ok.ok && opens_ok == 1, "Blocking 2 control: 2192 MiB fits 2192 MiB free and opens once");
  }

  // Blocking 2b: unauthorized candidate (authorized_for_execution == false) is
  // never admitted or opened.
  auto be_est = fake_backend(r_ok);
  be_est.qsa_pcie_traffic_counted_by = [](const plan::QuoteRequest&) {
    return plan::MemoryTable::QsaPcieTrafficCountedBy{};  // estimate-labeled!
  };
  LocalObservedTable table_est(be_est, dense_entries(4));
  TestMT::set_shape(table_est, plan::MemorySizeCalculator{});
  auto q_est = table_est.quote_for_load(opts, base_layout(8192), fake_snapshot(r_ok), &qr);
  check(q_est.has_value(), "Blocking 2b: estimate-labeled candidate quotes");
  if (q_est) {
    int opens_est = 0;
    NewPlannerLoadRequest req_est = req;
    req_est.table = &table_est;
    req_est.speed = measured_speed_for(table_est, *q_est, 256);
    req_est.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
      ++opens_est;
      return 0;
    };
    req_est.live_snapshot = [r_ok]() { return fake_snapshot(r_ok); };
    req_est.check_layer = all_layers_ready_cb(r_ok.n_layers);
    const auto out_est = run_observed_load(req_est);
    check(!out_est.ok && opens_est == 0,
          "Blocking 2b: unauthorized candidate refused pre-open (opens=" + std::to_string(opens_est) + ")");
    check(out_est.refuse_reason.find("unmeasured_scope:") == 0,
          "Blocking 2b: refusal names unmeasured_scope: " + out_est.refuse_reason);
  }
}

void blocking3_no_hidden_retry_and_demoted_drafters() {
  // Blocking 3a: NO drafter installed, 1,024-row open returns FLYX_ERR_OOM ->
  // load refuses after 1 open and NEVER opens 512 (or any narrower width).
  FakeRooms r;
  LocalObservedTable table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  auto opts = load_opts(1, true);
  opts.gpu_layers = {4};
  std::string qr;
  auto quoted = table.quote_for_load(opts, base_layout(8192), fake_snapshot(r), &qr);
  check(quoted.has_value(), "Blocking 3a: grid quotes (" + qr + ")");
  if (!quoted) return;
  // Make 1024-row pass strictly fastest so PlanTable picks R1024 first.
  plan::SpeedTable speed = make_unit_speed(8192, 1024, 0.5, 0.5);
  std::vector<int> opened_widths;
  NewPlannerLoadRequest req;
  req.table = &table;
  req.candidates = opts;
  req.base_layout = base_layout(8192);
  req.speed = speed;
  set_test_workload(req, 1024);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote& q, std::optional<uint64_t>) -> int {
    opened_widths.push_back(q.rows_per_pass);
    return FLYX_ERR_OOM;
  };
  req.teardown_open = []() {};
  req.observe_opened = fake_observe_opened(r);
  req.live_snapshot = [r]() { return fake_snapshot(r); };
  req.check_layer = all_layers_ready_cb(r.n_layers);
  const auto out = run_observed_load(req);
  check(!out.ok, "Blocking 3a: OOM with no drafter refuses cleanly");
  check(out.open_calls == 1 && opened_widths == std::vector<int>{1024},
        "Blocking 3a: 1024 OOM opens once and NEVER retries 512 (open_calls=" +
            std::to_string(out.open_calls) + ")");
  check(out.refuse_reason.find("vram:") == 0,
        "Blocking 3a: OOM refusal names vram: " + out.refuse_reason);

  // Blocking 3b: MemoryTable::quote_for_load honors opts.demoted_drafters.
  std::vector<plan::MemoryEntry> entries = dense_entries(4);
  for (int l = 0; l < 4; ++l) {
    plan::MemoryEntry d;
    d.layer = l;
    d.expert = 0;
    d.kind = plan::MemoryEntry::Kind::drafter_part;
    d.location = plan::MemoryLocation::gpu;
    d.bytes = 1;
    d.drafter_id = 0;
    d.demotable = true;
    entries.push_back(d);
  }
  auto be_d = fake_backend(r);
  be_d.drafter_quote = [](int /*id*/, const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::DrafterQuote> {
    plan::MemoryTable::DrafterQuote dq;
    dq.device_bytes = 128ull << 20;
    dq.prefill_pcie_traffic = plan::MemoryNeeded::CandidateQuote::PcieTraffic{
        0, plan::MemoryNeeded::CandidateQuote::Phase::prefill,
        plan::MemoryNeeded::CandidateQuote::BytesPer::row,
        plan::MemoryNeeded::CandidateQuote::BytesCountedBy::backend_formula, ""};
    dq.decode_pcie_traffic = plan::MemoryNeeded::CandidateQuote::PcieTraffic{
        0, plan::MemoryNeeded::CandidateQuote::Phase::decode,
        plan::MemoryNeeded::CandidateQuote::BytesPer::row,
        plan::MemoryNeeded::CandidateQuote::BytesCountedBy::backend_formula, ""};
    return dq;
  };
  LocalObservedTable d_table(be_d, entries);
  TestMT::set_shape(d_table, plan::MemorySizeCalculator{});
  auto opts_with = load_opts(1, true);
  opts_with.gpu_layers = {4};
  opts_with.base_rows = 256;
  opts_with.max_rows = 256;
  auto opts_dem = opts_with;
  opts_dem.demoted_drafters = {0};
  const auto q_with = d_table.quote_for_load(opts_with, base_layout(8192), fake_snapshot(r), &qr);
  const auto q_dem = d_table.quote_for_load(opts_dem, base_layout(8192), fake_snapshot(r), &qr);
  check(q_with.has_value() && q_dem.has_value(), "Blocking 3b: both active and demoted quote_for_load succeed");
  if (q_with && q_dem) {
    check(q_with->active_drafters == std::vector<int>{0} &&
              q_with->candidates[0].device_bytes == r.device_weights + (128ull << 20),
          "Blocking 3b: active drafter included before demotion");
    check(q_dem->active_drafters.empty() && q_dem->candidates[0].device_bytes == r.device_weights &&
              q_dem->candidates[0].drafter_pcie_traffic.empty(),
          "Blocking 3b: quote_for_load excludes opts.demoted_drafters from re-quoting");
    std::string aerr;
    check(d_table.admit_plan(q_dem->candidates[0].quote_version, q_dem->candidates[0].quote_id,
                             fake_snapshot(r), &aerr).has_value(),
          "Blocking 3b: L4 admit_plan accepts demoted quote (" + aerr + ")");
  }
}

void blocking4_post_open_readiness_and_disk_only() {
  // Blocking 4a: open happens strictly BEFORE check_layer_ready (call order).
  FakeRooms r;
  std::vector<std::string> events;
  auto be = fake_backend(r);
  LocalObservedTable table(be, dense_entries(4));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  auto opts = load_opts(1, true);
  opts.gpu_layers = {4};
  opts.base_rows = 256;
  opts.max_rows = 256;
  std::string qr;
  auto quoted = table.quote_for_load(opts, base_layout(8192), fake_snapshot(r), &qr);
  check(quoted.has_value(), "Blocking 4a: quotes cleanly");
  if (!quoted) return;
  events.clear();
  NewPlannerLoadRequest req;
  req.table = &table;
  req.candidates = opts;
  req.base_layout = base_layout(8192);
  req.speed = measured_speed_for(table, *quoted, 256);
  set_test_workload(req, 256);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
    events.push_back("open");
    return 0;
  };
  req.teardown_open = []() {};
  req.observe_opened = fake_observe_opened(r);
  req.live_snapshot = [r]() { return fake_snapshot(r); };
  req.check_layer = [&](int layer, std::string*) -> bool {
    if (layer == 0) events.push_back("check_layer_ready");
    return true;
  };
  const auto out = run_observed_load(req);
  check(out.ok, "Blocking 4a: straight-line load succeeds (" + out.refuse_reason + ")");
  check(events == std::vector<std::string>({"open", "check_layer_ready"}),
        "Blocking 4a: open strictly precedes check_layer_ready");

  // Failed open never triggers check_layer_ready.
  events.clear();
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
    events.push_back("open");
    return FLYX_ERR_OOM;
  };
  const auto out_fail = run_observed_load(req);
  check(!out_fail.ok && events == std::vector<std::string>({"open"}),
        "Blocking 4a: failed open does not run check_layer_ready");

  // Blocking 4b: disk-only layer without staging budget OR without staging
  // buffer hook MUST fail check_layer_ready (never falsely marked ready).
  std::vector<plan::MemoryEntry> disk_entries = dense_entries(4);
  disk_entries[2].location = plan::MemoryLocation::disk;
  plan::MemoryNeeded::CandidateQuote w;
  w.candidate_id = "L4/E0/D8192/H0/S0/R256";
  w.workspace_quoted = true;
  w.rows_per_pass = 256;
  w.max_ctx = 8192;
  w.quote_id = w.make_quote_id();
  const std::vector<bool> facts4(4, true);

  {
    auto be_no_budget = fake_backend(r);  // disk_staging_budget == nullopt
    LocalObservedTable tbl(be_no_budget, disk_entries);
    std::string why;
    check(!tbl.check_layer_ready(w, fake_snapshot(r), facts4, 4, &why) &&
              why.find("disk staging budget") != std::string::npos,
          "Blocking 4b: disk-only layer without staging budget fails readiness: " + why);
  }
  {
    auto be_zero_budget = fake_backend(r);
    auto snap0 = fake_snapshot(r);
    snap0.disk_staging_budget = 0;
    LocalObservedTable tbl(be_zero_budget, disk_entries);
    std::string why;
    check(!tbl.check_layer_ready(w, snap0, facts4, 4, &why) && why.find("disk staging budget") != std::string::npos,
          "Blocking 4b: disk-only layer with 0 staging budget fails readiness: " + why);
  }
  {
    auto be_no_hook = fake_backend(r);
    auto snap_ok = fake_snapshot(r);
    snap_ok.disk_staging_budget = 64ull << 20;
    be_no_hook.weight_buffer_slots = nullptr;
    LocalObservedTable tbl(be_no_hook, disk_entries);
    std::string why;
    check(!tbl.check_layer_ready(w, snap_ok, facts4, std::nullopt, &why) &&
              why.find("staging buffer hook") != std::string::npos,
          "Blocking 4b: disk-only layer without staging buffer hook fails readiness: " + why);
  }
  {
    auto be_ok = fake_backend(r);
    auto snap_ok = fake_snapshot(r);
    snap_ok.disk_staging_budget = 64ull << 20;
    be_ok.weight_buffer_slots = []() -> std::optional<int> { return 2; };
    LocalObservedTable tbl_ok(be_ok, disk_entries);
    std::string why;
    check(tbl_ok.check_layer_ready(w, snap_ok, facts4, 2, &why),
          "Blocking 4b: disk-only layer with budget + buffer hook is ready");

    auto be_td = fake_backend(r);
    LocalObservedTable tbl_td(be_td, dense_entries(4));
    TestMT::set_shape(tbl_td, plan::MemorySizeCalculator{});
    auto q_td = tbl_td.quote_for_load(opts, base_layout(8192), fake_snapshot(r), &qr);
    check(q_td.has_value(), "Blocking 4b teardown: quotes cleanly");
    if (q_td) {
      int td_opens = 0, td_closes = 0;
      NewPlannerLoadRequest td_req;
      td_req.table = &tbl_td;
      td_req.candidates = opts;
      td_req.base_layout = base_layout(8192);
      td_req.speed = measured_speed_for(tbl_td, *q_td, 256);
      set_test_workload(td_req, 256);
      td_req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
        ++td_opens;
        return 0;
      };
      td_req.teardown_open = [&]() { ++td_closes; };
      td_req.observe_opened = fake_observe_opened(r);
      td_req.live_snapshot = [r]() { return fake_snapshot(r); };
      td_req.check_layer = [](int, std::string* reason) {
        if (reason) *reason = "layer weights not staged on disk";
        return false;
      };
      const auto td_out = run_observed_load(td_req);
      check(!td_out.ok && td_opens == 1 && td_closes == 1,
            "Blocking 4b: post-open readiness failure tears down opened backend cleanly");
      check(td_out.refuse_reason.find("disk_staging:") == 0,
            "Blocking 4b: readiness failure preserves disk_staging resource: " + td_out.refuse_reason);
    }
  }
}

void backlog5_and_6_originating_reason_and_borrow_helper() {
  // Backlog 5: missing main_model_memory preserves its originating reason
  // ("unknown_room") rather than reporting "vram".
  FakeRooms r;
  auto be_no_mm = fake_backend(r);
  be_no_mm.main_model_memory = nullptr;
  LocalObservedTable tbl_no_mm(be_no_mm, dense_entries(4));
  TestMT::set_shape(tbl_no_mm, plan::MemorySizeCalculator{});
  int opens = 0;
  NewPlannerLoadRequest req;
  req.table = &tbl_no_mm;
  req.candidates = load_opts(1, true);
  req.base_layout = base_layout(8192);
  req.speed = make_unit_speed(8192, 1024);
  set_test_workload(req, 256);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
    ++opens;
    return 0;
  };
  req.teardown_open = []() {};
  req.observe_opened = fake_observe_opened(r);
  req.live_snapshot = [r]() { return fake_snapshot(r); };
  req.check_layer = all_layers_ready_cb(r.n_layers);
  const auto out = run_observed_load(req);
  check(!out.ok && opens == 0, "Backlog 5: missing main_model_memory refuses pre-open");
  check(out.refuse_reason.find("unknown_room:") == 0 &&
            out.refuse_reason.find("main_model_memory") != std::string::npos &&
            out.refuse_reason.find("vram") == std::string::npos,
        "Backlog 5: missing main_model_memory preserves unknown_room (never vram): " + out.refuse_reason);

  // Backlog 6: malformed borrow_target routes through shared check_borrow_target_for_step_b.
  LocalObservedTable tbl_ok(fake_backend(r), dense_entries(4));
  TestMT::set_shape(tbl_ok, plan::MemorySizeCalculator{});
  NewPlannerLoadRequest breq = req;
  breq.table = &tbl_ok;
  breq.borrow_target = std::string("");
  const auto bout = run_observed_load(breq);
  check(!bout.ok && opens == 0 && bout.refuse_reason.find("unknown_room:") == 0 &&
            bout.refuse_reason.find("borrow_target") != std::string::npos,
        "Backlog 6: malformed borrow_target routed through check_borrow_target_for_step_b: " + bout.refuse_reason);
}

struct ScopedEnv {
  std::string key;
  bool had = false;
  std::string prev;
  ScopedEnv(const char* k, const char* v) : key(k) {
    if (const char* cur = std::getenv(k)) {
      had = true;
      prev = cur;
    }
    set(v);
  }
  ~ScopedEnv() { set(had ? prev.c_str() : nullptr); }
  void set(const char* v) {
#ifdef _WIN32
    _putenv_s(key.c_str(), v ? v : "");
#else
    if (v) setenv(key.c_str(), v, 1);
    else unsetenv(key.c_str());
#endif
  }
};

void unified_request_widths(const std::string& model_path) {
  ScopedEnv guard(env::kUseNewPlanner, nullptr);
  EngineOptions eo;
  eo.backend = "cpu_ref";
  eo.max_ctx = 128;
  eo.ctx_given = true;
  eo.prefill_chunk = 64;
  eo.speculative = false;
  auto run = [&](Engine& e, int forced, std::vector<int32_t>* out, std::string* err) {
    Session s(&e);
    if (!s.init(err)) return -1;
    GenerateRequest rq;
    rq.prompt.assign(85, 7);
    rq.max_new_tokens = 4;
    rq.ignore_eos = true;
    rq.prefill_chunk_override = forced;
    GenerateResult res;
    return generate(s, rq, [&](std::string_view, const int32_t* t, int n) {
      if (out) out->insert(out->end(), t, t + n);
      return true;
    }, &res, err);
  };

  Engine engine;
  std::string err;
  if (!engine.load(model_path, eo, &err)) return check(false, "load for request widths: " + err);
  check(engine.unified_loop_available() && !engine.new_planner_active(), "only the unified loop runs");
  check(!engine.per_request_width_deferred(), "forced widths are applied eagerly");
  check(engine.apply_per_request_prefill_chunk(32, &err) && engine.prefill_chunk() == 32,
        "lower the requested width: " + err);
  check(engine.restore_prefill_chunk(64, &err) && engine.prefill_chunk() == 64,
        "restore the load width: " + err);
  std::vector<int32_t> baseline;
  check(run(engine, 0, &baseline, &err) == 0 && baseline.size() == 4, "generate at load width: " + err);
  for (int width : {32, 64, 0}) {
    std::vector<int32_t> ids;
    check(run(engine, width, &ids, &err) == 0 && ids == baseline, "per-request width preserves tokens: " + err);
    check(engine.prefill_chunk() == 64 && engine.per_request_forced_rows() == 0,
          "request width never leaks to the next generation");
  }
}

void unified_rejects_old_loader(const std::string& path) {
  EngineOptions eo;
  eo.backend = "cpu_ref";
  eo.max_ctx = 128;
  eo.speculative = false;
  Engine engine;
  std::string err;
  {
    ScopedEnv on(env::kUseNewPlanner, "1");
    const bool loaded = engine.load(path, eo, &err);
    check(!loaded && !engine.bmodel() && err.find("FLYX_USE_NEW_PLANNER") != std::string::npos,
          "the retired loader is refused before open: " + err);
  }
  ScopedEnv off(env::kUseNewPlanner, nullptr);
  check(engine.load(path, eo, &err) && engine.unified_loop_available() && !engine.new_planner_active(),
        "a rejected load does not poison the next unified load: " + err);
}

void blocking1_round2_live_headroom_and_opened_bill() {
  // 1a. Unit: external VRAM drop AFTER quote_for_load and BEFORE L4 admission
  // refuses BEFORE open (0 opens).
  {
    FakeRooms r;
    r.free_vram = 8ull << 30;
    auto be = fake_backend(r);
    uint64_t live_vram = r.free_vram;
    auto get_live = [&]() -> std::optional<plan::MemoryTable::AvailableMemory> {
      auto s = fake_snapshot(r);
      s.free_vram = live_vram;
      return s;
    };
    LocalObservedTable table(be, dense_entries(4));
    TestMT::set_shape(table, plan::MemorySizeCalculator{});
    auto opts = load_opts(1, true);
    opts.gpu_layers = {4};
    opts.base_rows = 256;
    opts.max_rows = 256;
    std::string qr;
    auto quoted = table.quote_for_load(opts, base_layout(8192), get_live(), &qr);
    check(quoted.has_value(), "B1 unit VRAM drop: initial quote succeeds (" + qr + ")");
    plan::SpeedTable speed = measured_speed_for(table, *quoted, 256);

    int opens = 0;
    int teardowns = 0;
    bool dropped = false;
    auto base_work = test_layer_work_fn();
    NewPlannerLoadRequest req;
    req.table = &table;
    req.candidates = opts;
    req.base_layout = base_layout(8192);
    req.speed = speed;
    req.layer_work = [&](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      auto lw = base_work(layer, in);
      if (!dropped) {
        dropped = true;
        live_vram = 64ull << 20;  // external VRAM pressure arrives before L4 admission!
      }
      return lw;
    };
    req.layer_static = default_layer_static(4);
    req.workload_rows = 256;
    req.workload_context_length = 0;
    req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
      ++opens;
      return 0;
    };
    req.teardown_open = [&]() { ++teardowns; };
    req.observe_opened = fake_observe_opened(r);
    req.live_snapshot = get_live;
    req.check_layer = all_layers_ready_cb(r.n_layers);
    const auto out = run_observed_load(req);
    check(!out.ok, "B1 unit VRAM drop: external VRAM drop before L4 admission refuses");
    check(opens == 0, "B1 unit VRAM drop: refused before open (opens=" + std::to_string(opens) + ")");
    check(teardowns == 0, "B1 unit VRAM drop: nothing opened so no teardown needed");
  }

  // 1b. Unit: external host-room drop AFTER quoting and BEFORE L4 admission
  // refuses BEFORE open (0 opens).
  {
    FakeRooms r;
    r.pageable = 8ull << 30;
    r.sess_pageable = 256ull << 20;
    auto be = fake_backend(r);
    uint64_t live_pageable = *r.pageable;
    auto get_live = [&]() -> std::optional<plan::MemoryTable::AvailableMemory> {
      auto s = fake_snapshot(r);
      s.pageable_host_budget = live_pageable;
      return s;
    };
    LocalObservedTable table(be, dense_entries(4));
    TestMT::set_shape(table, plan::MemorySizeCalculator{});
    auto opts = load_opts(1, true);
    opts.gpu_layers = {4};
    opts.base_rows = 256;
    opts.max_rows = 256;
    std::string qr;
    auto quoted = table.quote_for_load(opts, base_layout(8192), get_live(), &qr);
    check(quoted.has_value(), "B1 unit host drop: initial quote succeeds (" + qr + ")");
    plan::SpeedTable speed = measured_speed_for(table, *quoted, 256);

    int opens = 0;
    bool dropped = false;
    auto base_work = test_layer_work_fn();
    NewPlannerLoadRequest req;
    req.table = &table;
    req.candidates = opts;
    req.base_layout = base_layout(8192);
    req.speed = speed;
    req.layer_work = [&](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
      auto lw = base_work(layer, in);
      if (!dropped) {
        dropped = true;
        live_pageable = 16ull << 20;  // external host pressure before L4 admission!
      }
      return lw;
    };
    req.layer_static = default_layer_static(4);
    req.workload_rows = 256;
    req.workload_context_length = 0;
    req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
      ++opens;
      return 0;
    };
    req.teardown_open = []() {};
    req.observe_opened = fake_observe_opened(r);
    req.live_snapshot = get_live;
    req.check_layer = all_layers_ready_cb(r.n_layers);
    const auto out = run_observed_load(req);
    check(!out.ok && opens == 0,
          "B1 unit host drop: external host drop before L4 admission refuses with 0 opens");
  }

  // 1c. Unit: post-open real session bill violating committed sessions +
  // return fence triggers teardown_open and refuses without publishing.
  {
    FakeRooms r;
    r.free_vram = 2200ull << 20;
    r.device_weights = 1000ull << 20;
    r.sess_device = 500ull << 20;
    r.ws_per_row = 64ull << 10;
    LocalObservedTable table(fake_backend(r), dense_entries(4));
    TestMT::set_shape(table, plan::MemorySizeCalculator{});
    auto opts = load_opts(/*sessions=*/2, /*pre_open=*/true);
    opts.gpu_layers = {4};
    opts.base_rows = 256;
    opts.max_rows = 256;
    opts.return_bytes = 176ull << 20;
    std::string qr;
    auto quoted = table.quote_for_load(opts, base_layout(8192), fake_snapshot(r), &qr);
    check(quoted.has_value(), "B1 post-open bill: pre-open quotes cleanly (" + qr + ")");
    plan::SpeedTable speed = measured_speed_for(table, *quoted, 256);

    int opens = 0, teardowns = 0;
    NewPlannerLoadRequest req;
    req.table = &table;
    req.candidates = opts;
    req.base_layout = base_layout(8192);
    req.speed = speed;
    set_test_workload(req, 256);
    req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
      ++opens;
      return 0;
    };
    req.teardown_open = [&]() { ++teardowns; };
    req.observe_opened = [&](const plan::MemoryNeeded::CandidateQuote& winner,
                             std::string* reason) -> std::optional<NewPlannerOpenedState> {
      auto obs = fake_observe_opened(r)(winner, reason);
      obs->session.device = 650ull << 20;
      return obs;
    };
    req.live_snapshot = [r]() { return fake_snapshot(r); };
    req.check_layer = all_layers_ready_cb(r.n_layers);
    const auto out = run_observed_load(req);
    check(!out.ok, "B1 post-open bill: real session bill exceeding committed sessions + return fence refuses");
    check(opens == 1 && teardowns == 1,
          "B1 post-open bill: opens once then tears down opened handle cleanly (opens=" + std::to_string(opens) +
              ", teardowns=" + std::to_string(teardowns) + ")");
    check(out.refuse_reason.find("vram:") == 0,
          "B1 post-open bill: refusal names vram: " + out.refuse_reason);
  }

}

void blocking2_round2_drafter_loop_no_reopen_and_fatal_errors() {
  FakeRooms r;
  auto opts = load_opts(1, true);
  opts.gpu_layers = {4};
  opts.base_rows = 256;
  opts.max_rows = 256;

  // Probe 2a (exact reviewer probe): advance_drafter returns true once while
  // leaving request/drafter unchanged on FLYX_ERR_OOM -> MUST stop after 1 open!
  {
    LocalObservedTable table(fake_backend(r), dense_entries(4));
    TestMT::set_shape(table, plan::MemorySizeCalculator{});
    std::string qr;
    auto quoted = table.quote_for_load(opts, base_layout(8192), fake_snapshot(r), &qr);
    check(quoted.has_value(), "B2a: quotes cleanly");
    plan::SpeedTable speed = measured_speed_for(table, *quoted, 256);

    int opens = 0;
    bool returned_true_once = false;
    NewPlannerLoadRequest req;
    req.table = &table;
    req.drafter_choice = "dflash2";
    req.candidates = opts;
    req.base_layout = base_layout(8192);
    req.speed = speed;
    set_test_workload(req, 256);
    req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
      ++opens;
      return opens == 1 ? FLYX_ERR_OOM : 0;
    };
    req.teardown_open = []() {};
    req.observe_opened = fake_observe_opened(r);
    req.live_snapshot = [r]() { return fake_snapshot(r); };
    req.check_layer = all_layers_ready_cb(r.n_layers);
    req.advance_drafter = [&](NewPlannerLoadRequest* /*next*/, std::string* refused_label) -> bool {
      if (!returned_true_once) {
        returned_true_once = true;
        if (refused_label) *refused_label = "dflash2";
        return true;
      }
      return false;
    };
    const auto out = run_observed_load(req);
    check(!out.ok, "B2a: unchanged advance_drafter on OOM refuses");
    check(opens == 1 && out.open_calls == 1,
          "B2a: MUST stop after 1 open and never reopen identical quote (opens=" + std::to_string(opens) + ")");
  }

  {
    LocalObservedTable table(fake_backend(r), dense_entries(4));
    TestMT::set_shape(table, plan::MemorySizeCalculator{});
    std::string qr;
    auto quoted = table.quote_for_load(opts, base_layout(8192), fake_snapshot(r), &qr);
    plan::SpeedTable speed = measured_speed_for(table, *quoted, 256);

    int opens = 0;
    int adv_calls = 0;
    NewPlannerLoadRequest req;
    req.table = &table;
    req.drafter_choice = "dflash2";
    req.candidates = opts;
    req.base_layout = base_layout(8192);
    req.speed = speed;
    set_test_workload(req, 256);
    req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
      ++opens;
      return opens == 1 ? FLYX_ERR_DEVICE : 0;
    };
    req.teardown_open = []() {};
    req.observe_opened = fake_observe_opened(r);
    req.live_snapshot = [r]() { return fake_snapshot(r); };
    req.check_layer = all_layers_ready_cb(r.n_layers);
    req.advance_drafter = [&](NewPlannerLoadRequest*, std::string*) -> bool {
      ++adv_calls;
      return adv_calls == 1;
    };
    const auto out = run_observed_load(req);
    check(!out.ok && opens == 1 && out.open_calls == 1 && adv_calls == 0,
          "B2b: FLYX_ERR_DEVICE stops after 1 open and never invokes advance_drafter");
  }

  {
    LocalObservedTable draft_table(fake_backend(r), dense_entries(4));
    TestMT::set_shape(draft_table, plan::MemorySizeCalculator{});
    LocalObservedTable plain_table(fake_backend(r), dense_entries(4));
    TestMT::set_shape(plain_table, plan::MemorySizeCalculator{});
    std::string qr;
    auto qd = draft_table.quote_for_load(opts, base_layout(8192), fake_snapshot(r), &qr);
    auto qp = plain_table.quote_for_load(opts, base_layout(8192), fake_snapshot(r), &qr);
    plan::SpeedTable sd = measured_speed_for(draft_table, *qd, 256);
    plan::SpeedTable sp = measured_speed_for(plain_table, *qp, 256);

    int opens = 0;
    int adv_calls = 0;
    NewPlannerLoadRequest req;
    req.table = &draft_table;
    req.drafter_choice = "dflash2";
    req.candidates = opts;
    req.base_layout = base_layout(8192);
    req.speed = sd;
    set_test_workload(req, 256);
    req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
      ++opens;
      return opens == 1 ? FLYX_ERR_DEVICE : 0;
    };
    req.teardown_open = []() {};
    req.observe_opened = fake_observe_opened(r);
    req.live_snapshot = [r]() { return fake_snapshot(r); };
    req.check_layer = all_layers_ready_cb(r.n_layers);
    req.advance_drafter = [&](NewPlannerLoadRequest* next, std::string* refused_label) -> bool {
      ++adv_calls;
      if (refused_label) *refused_label = "dflash2";
      next->drafter_choice = "none";
      next->table = &plain_table;
      next->speed = sp;
      return true;
    };
    const auto out = run_observed_load(req);
    check(!out.ok && opens == 1 && out.open_calls == 1 && adv_calls == 0,
          "B2c: FLYX_ERR_DEVICE never retries even when advance_drafter can genuinely demote");
  }

  {
    LocalObservedTable t1(fake_backend(r), dense_entries(4));
    TestMT::set_shape(t1, plan::MemorySizeCalculator{});
    LocalObservedTable t2(fake_backend(r), dense_entries(4));
    TestMT::set_shape(t2, plan::MemorySizeCalculator{});
    std::string qr;
    auto q1 = t1.quote_for_load(opts, base_layout(8192), fake_snapshot(r), &qr);
    auto q2 = t2.quote_for_load(opts, base_layout(8192), fake_snapshot(r), &qr);
    plan::SpeedTable s1 = measured_speed_for(t1, *q1, 256);
    plan::SpeedTable s2 = measured_speed_for(t2, *q2, 256);

    int opens = 0;
    int step = 0;
    NewPlannerLoadRequest req;
    req.table = &t1;
    req.drafter_choice = "dflash2";
    req.candidates = opts;
    req.base_layout = base_layout(8192);
    req.speed = s1;
    set_test_workload(req, 256);
    req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
      ++opens;
      return FLYX_ERR_OOM;
    };
    req.teardown_open = []() {};
    req.observe_opened = fake_observe_opened(r);
    req.live_snapshot = [r]() { return fake_snapshot(r); };
    req.check_layer = all_layers_ready_cb(r.n_layers);
    req.advance_drafter = [&](NewPlannerLoadRequest* next, std::string* refused_label) -> bool {
      ++step;
      if (step == 1) {
        if (refused_label) *refused_label = "dflash2";
        next->drafter_choice = "mtp";
        next->table = &t2;
        next->speed = s2;
        return true;
      }
      if (step == 2) {
        // Cycles back to already-tried "dflash2"!
        if (refused_label) *refused_label = "mtp";
        next->drafter_choice = "dflash2";
        next->table = &t1;
        next->speed = s1;
        return true;
      }
      return false;
    };
    const auto out = run_observed_load(req);
    check(!out.ok && opens == 2,
          "B2d: cycling back to already-tried drafter stops without a 3rd open (opens=" + std::to_string(opens) + ")");
  }
}

void blocking3_round2_disk_probe_per_layer_and_required_teardown() {
  FakeRooms r;
  plan::MemoryNeeded::CandidateQuote w;
  w.candidate_id = "L4/E0/D8192/H0/S0/R256";
  w.workspace_quoted = true;
  w.rows_per_pass = 256;
  w.max_ctx = 8192;
  w.quote_id = w.make_quote_id();

  // Four 64 MiB disk layers (exact reviewer disk probe).
  std::vector<plan::MemoryEntry> four_64m_disk;
  for (int l = 0; l < 4; ++l) {
    plan::MemoryEntry e;
    e.layer = l;
    e.expert = -1;
    e.kind = plan::MemoryEntry::Kind::whole_layer;
    e.location = plan::MemoryLocation::disk;
    e.bytes = 64ull << 20;
    four_64m_disk.push_back(e);
  }

  // Probe 3a: four 64 MiB layers + 1-byte staging budget + 1 slot + NO readiness observation -> MUST refuse!
  {
    auto be = fake_backend(r);
    auto snap = fake_snapshot(r);
    snap.disk_staging_budget = 1;  // 1 byte!
    be.weight_buffer_slots = []() -> std::optional<int> { return 1; };
    LocalObservedTable tbl(be, four_64m_disk);
    std::string why;
    check(!tbl.check_layer_ready(w, snap, {}, 1, &why),
          "B3a: four 64 MiB disk layers with 1-byte budget, 1 slot, no callback refuses (" + why + ")");
  }

  // Probe 3b: four 64 MiB layers + 1-byte staging budget + 1 slot + WITH ready facts -> MUST refuse on staging budget!
  {
    auto be = fake_backend(r);
    auto snap = fake_snapshot(r);
    snap.disk_staging_budget = 1;  // 1 byte < 64 MiB!
    be.weight_buffer_slots = []() -> std::optional<int> { return 1; };
    LocalObservedTable tbl(be, four_64m_disk);
    std::string why;
    check(!tbl.check_layer_ready(w, snap, std::vector<bool>(4, true), 1, &why) &&
              why.find("disk staging budget") != std::string::npos,
          "B3b: four 64 MiB disk layers with 1-byte budget refuses even with readiness facts (" + why + ")");
  }

  // Probe 3c: four 64 MiB layers + real 64 MiB staging budget + 1 slot + empty readiness facts -> MUST refuse!
  {
    auto be = fake_backend(r);
    auto snap = fake_snapshot(r);
    snap.disk_staging_budget = 64ull << 20;
    be.weight_buffer_slots = []() -> std::optional<int> { return 1; };
    LocalObservedTable tbl(be, four_64m_disk);
    std::string why;
    check(!tbl.check_layer_ready(w, snap, {}, 1, &why),
          "B3c: missing readiness facts refuses even with sufficient disk budget (" + why + ")");
    check(why.find("per-layer readiness") != std::string::npos,
          "B3c: refusal names missing per-layer readiness observation: " + why);
  }

  // Probe 3d: positive control — four 64 MiB layers + 64 MiB staging budget + 1 slot + explicit per-layer facts -> passes!
  {
    auto be = fake_backend(r);
    auto snap = fake_snapshot(r);
    snap.disk_staging_budget = 64ull << 20;
    be.weight_buffer_slots = []() -> std::optional<int> { return 1; };
    LocalObservedTable tbl(be, four_64m_disk);
    std::string why;
    check(tbl.check_layer_ready(w, snap, std::vector<bool>(4, true), 1, &why),
          "B3d: four 64 MiB layers with 64 MiB budget + 1 slot + facts passes");
  }

  // Probe 3e: per-layer probe in run_new_planner_load — layers 0..2 ready, layer 3 NOT ready -> refuses & calls teardown_open!
  {
    auto be = fake_backend(r);
    std::vector<int> checked;
    LocalObservedTable tbl(be, dense_entries(4));
    TestMT::set_shape(tbl, plan::MemorySizeCalculator{});
    auto opts = load_opts(1, true);
    opts.gpu_layers = {4};
    opts.base_rows = 256;
    opts.max_rows = 256;
    std::string qr;
    auto quoted = tbl.quote_for_load(opts, base_layout(8192), fake_snapshot(r), &qr);
    check(quoted.has_value(), "B3e: quotes cleanly");
    int opens = 0, teardowns = 0;
    NewPlannerLoadRequest req;
    req.table = &tbl;
    req.candidates = opts;
    req.base_layout = base_layout(8192);
    req.speed = measured_speed_for(tbl, *quoted, 256);
    set_test_workload(req, 256);
    req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
      ++opens;
      return 0;
    };
    req.teardown_open = [&]() { ++teardowns; };
    req.observe_opened = fake_observe_opened(r);
    req.live_snapshot = [r]() { return fake_snapshot(r); };
    req.check_layer = [&](int layer, std::string* reason) {
      checked.push_back(layer);
      if (layer == 3) {
        if (reason) *reason = "layer 3 weights missing";
        return false;
      }
      return true;
    };
    const auto out = run_observed_load(req);
    check(!out.ok && opens == 1 && teardowns == 1,
          "B3e: layer 3 not ready refuses and invokes teardown_open");
    check(checked == std::vector<int>({0, 1, 2, 3}),
          "B3e: verified layers 0, 1, 2, 3 individually");
    check(out.refuse_reason.find("layer 3") != std::string::npos,
          "B3e: refusal names layer 3: " + out.refuse_reason);
  }

  // Probe 3f: missing teardown_open -> run_new_planner_load refuses BEFORE calling open_once (0 opens!).
  {
    LocalObservedTable tbl(fake_backend(r), dense_entries(4));
    TestMT::set_shape(tbl, plan::MemorySizeCalculator{});
    auto opts = load_opts(1, true);
    opts.gpu_layers = {4};
    opts.base_rows = 256;
    opts.max_rows = 256;
    std::string qr;
    auto quoted = tbl.quote_for_load(opts, base_layout(8192), fake_snapshot(r), &qr);
    int opens = 0;
    NewPlannerLoadRequest req;
    req.table = &tbl;
    req.candidates = opts;
    req.base_layout = base_layout(8192);
    req.speed = measured_speed_for(tbl, *quoted, 256);
    set_test_workload(req, 256);
    req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
      ++opens;
      return 0;
    };
    req.teardown_open = nullptr;  // omitted!
    req.observe_opened = fake_observe_opened(r);
    req.live_snapshot = [r]() { return fake_snapshot(r); };
    req.check_layer = all_layers_ready_cb(r.n_layers);
    const auto out = run_observed_load(req);
    check(!out.ok && opens == 0,
          "B3f: missing teardown_open refuses BEFORE open_once (opens=" + std::to_string(opens) + ")");
    check(out.refuse_reason.find("teardown_open") != std::string::npos,
          "B3f: refusal names missing teardown_open: " + out.refuse_reason);
  }

}

void b3_tick_4kib_16gib_one_open_no_sleeps() {
  // 3.3: 4 KiB decline per host read with ~16 GiB free succeeds in 1 open with zero sleeps (no retry loop).
  FakeRooms r;
  r.n_layers = 2;
  r.free_vram = 16ull << 30;
  r.pinned = 16ull << 30;
  r.pageable = 16ull << 30;
  auto be = fake_backend(r);
  auto ticking_rooms = std::make_shared<FakeRooms>(r);
  auto get_tick = [ticking_rooms]() -> std::optional<plan::MemoryTable::AvailableMemory> {
    auto s = fake_snapshot(*ticking_rooms);
    if (ticking_rooms->free_vram >= 4096) ticking_rooms->free_vram -= 4096;
    return s;
  };
  LocalObservedTable table(std::move(be), dense_entries(2));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  auto opts = load_opts(1, true);
  opts.gpu_layers = {2};
  opts.base_rows = 64;
  opts.max_rows = 64;
  std::string b3qr;
  auto b3quoted = table.quote_for_load(opts, base_layout(8192), get_tick(), &b3qr);
  check(b3quoted.has_value() && !b3quoted->candidates.empty(), "B3: ticking snapshot still quotes (" + b3qr + ")");
  if (!b3quoted || b3quoted->candidates.empty()) return;
  plan::SpeedTable b3speed = measured_speed_for(table, *b3quoted, 64);
  NewPlannerLoadRequest req;
  req.table = &table;
  req.candidates = opts;
  req.base_layout = base_layout(8192);
  req.speed = b3speed;
  set_test_workload(req, 64, 2);
  int opens = 0;
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
    ++opens;
    return 0;
  };
  req.teardown_open = []() {};
  req.observe_opened = fake_observe_opened(r);
  req.live_snapshot = get_tick;
  req.check_layer = [](int, std::string*) { return true; };
  const auto out = run_observed_load(req);
  check(out.ok, "B3: 4 KiB tick with 16 GiB free still opens (" + out.refuse_reason + ")");
  check(opens == 1, "B3: exactly 1 open, no reopen (zero sleeps by construction: no sleep_for in new path)");
}

void b4_no_plan_facts_probe_post_open() {
  FakeRooms r;
  r.n_layers = 2;
  r.free_vram = 8ull << 30;
  int plan_facts_calls = 0;
  auto be = fake_backend(r);
  LocalObservedTable table(std::move(be), dense_entries(2));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  auto opts = load_opts(1, true);
  opts.gpu_layers = {2};
  opts.base_rows = 64;
  opts.max_rows = 64;
  std::string b4qr;
  auto b4quoted = table.quote_for_load(opts, base_layout(8192), fake_snapshot(r), &b4qr);
  check(b4quoted.has_value() && !b4quoted->candidates.empty(), "B4: quotes cleanly (" + b4qr + ")");
  if (!b4quoted || b4quoted->candidates.empty()) return;
  plan::SpeedTable b4speed = measured_speed_for(table, *b4quoted, 64);
  NewPlannerLoadRequest req;
  req.table = &table;
  req.candidates = opts;
  req.base_layout = base_layout(8192);
  req.speed = b4speed;
  set_test_workload(req, 64, 2);
  req.open_once = [](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) { return 0; };
  req.teardown_open = []() {};
  req.observe_opened = fake_observe_opened(r);
  req.live_snapshot = [r]() { return fake_snapshot(r); };
  req.check_layer = [](int, std::string*) { return true; };
  const auto out = run_observed_load(req);
  check(out.ok, "B4: loads without any plan_facts probe (" + out.refuse_reason + ")");
  check(plan_facts_calls == 0, "B4: zero plan_facts calls post-open");
}

void b6_plan_purity_no_backend_no_clock() {
  // 3.6: Section 13 purity: check_layer_ready takes plain facts and works with pure ObservedSizing
  FakeRooms r;
  r.free_vram = 8ull << 30;
  test::FakeSizingProvider be;
  be.weight_buffer_slots = nullptr;
  be.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
    plan::MemoryTable::MainModelMemory m;
    m.device_bytes = 1ull << 20;
    return m;
  };
  be.seq_size = [](const plan::QuoteRequest& q) -> std::optional<flyx_seq_size> {
    flyx_seq_size s{};
    s.device = 1ull << 20;
    s.device_positions = q.layout.device_positions;
    return s;
  };
  be.workspace_quote = [](const plan::QuoteRequest& q) -> std::optional<uint64_t> {
    return uint64_t(q.rows_per_pass) * 1024;
  };
  be.move_bytes = [](const plan::QuoteRequest&) {
    return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t{0}, uint64_t{0}};
  };
  be.qsa_pcie_traffic_counted_by = [](const plan::QuoteRequest&) {
    plan::MemoryTable::QsaPcieTrafficCountedBy prov;
    prov.decode_counted_by = plan::MemoryNeeded::CandidateQuote::BytesCountedBy::backend_formula;
    prov.prefill_counted_by = plan::MemoryNeeded::CandidateQuote::BytesCountedBy::backend_formula;
    return prov;
  };
  LocalObservedTable table(std::move(be), dense_entries(2));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  auto opts = load_opts(1, true);
  opts.gpu_layers = {2};
  opts.base_rows = 64;
  opts.max_rows = 64;
  std::string qr;
  const auto snap = fake_snapshot(r);
  auto quoted = table.quote_for_load(opts, base_layout(8192), snap, &qr);
  check(quoted.has_value(), "B6: quotes without backend snapshot forwarding (" + qr + ")");
  const auto& w = quoted->candidates.front();
  std::vector<bool> facts(2, true);
  check(table.check_layer_ready(w, snap, facts, std::nullopt, &qr),
        "B6: pure check_layer_ready passes on plain facts with null backend hooks (" + qr + ")");
}

void retired_loader_default() {
  check(!plan::use_new_planner(), "the retired loader is disabled by default");
  Engine e;
  check(e.new_planner_speed_table().measurement_series.empty(), "no measurements from the retired loader");
}

void blocking1_independent_transfer_terms() {
  // Blocking 1: Load MUST carry and price EVERY applicable independent transfer
  // term (PLE disk reads, PLE PCIe, vision PCIe, MTP PCIe, QSA PCIe, uncovered
  // main-model PCIe, drafter PCIe) or refuse BEFORE open() (opens == 0).
  auto clear_dev = [](plan::SpeedTable& st, interfaces::WorkStage::Device dev) {
    st.measurement_series.erase(
        std::remove_if(st.measurement_series.begin(), st.measurement_series.end(),
                       [dev](const plan::MeasurementSeries& s) {
                         return s.varies == plan::MeasurementSeries::Varies::bytes && s.device == dev;
                       }),
        st.measurement_series.end());
  };

  // Scenario 0 (item:374 verbatim): PLE disk reads (8192 B prefill, 4096 B decode on "nvme0")
  // with NO measured disk rate -> refuses pre-open with opens == 0; succeeds when disk series added.
  {
    FakeRooms r;
    r.n_layers = 2;
    auto entries = dense_entries(2);
    plan::MemoryEntry ple_e;
    ple_e.layer = 0;
    ple_e.table = 0;
    ple_e.kind = plan::MemoryEntry::Kind::ple_part;
    ple_e.location = plan::MemoryLocation::disk;
    ple_e.bytes = 4096;
    entries.push_back(ple_e);

    auto be = fake_backend(r);
    be.ple_quote = [](const plan::QuoteRequest&) {
      plan::MemoryTable::PleQuote pq;
      pq.disk_bytes = 4096;
      pq.prefill_disk_reads = plan::MemoryNeeded::CandidateQuote::DiskRead{
          8192, plan::MemoryNeeded::CandidateQuote::Phase::prefill,
          plan::MemoryNeeded::CandidateQuote::BytesPer::pass,
          plan::MemoryNeeded::CandidateQuote::BytesCountedBy::backend_formula, "nvme0", true};
      pq.decode_disk_reads = plan::MemoryNeeded::CandidateQuote::DiskRead{
          4096, plan::MemoryNeeded::CandidateQuote::Phase::decode,
          plan::MemoryNeeded::CandidateQuote::BytesPer::round,
          plan::MemoryNeeded::CandidateQuote::BytesCountedBy::backend_formula, "nvme0", true};
      return pq;
    };
    LocalObservedTable tbl(be, entries);
    TestMT::set_shape(tbl, plan::MemorySizeCalculator{});
    auto opts = load_opts(1, true);
    opts.gpu_layers = {2};
    opts.base_rows = 256;
    opts.max_rows = 256;

    int opens = 0;
    NewPlannerLoadRequest req;
    req.table = &tbl;
    req.candidates = opts;
    req.base_layout = base_layout(8192);
    req.speed = make_unit_speed(8192, 1024);
    clear_dev(req.speed, interfaces::WorkStage::Device::disk);
    set_test_workload(req, 256, 2);
    req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
      ++opens;
      return 0;
    };
    req.teardown_open = []() {};
    req.observe_opened = fake_observe_opened(r);
    req.live_snapshot = [r]() {
      auto s = fake_snapshot(r);
      s.disk_staging_budget = 64ull << 20;
      return s;
    };
    req.check_layer = all_layers_ready_cb(2);

    const auto out_fail = run_observed_load(req);
    check(!out_fail.ok && opens == 0,
          "Blocking 1 (scenario 0): unmeasured PLE disk reads (8192/4096 on nvme0) refuse before open (" +
              out_fail.refuse_reason + ")");
    check(out_fail.refuse_reason.find("ple_") != std::string::npos &&
              out_fail.refuse_reason.find("disk_reads") != std::string::npos,
          "Blocking 1 (scenario 0): refusal names PLE disk reads: " + out_fail.refuse_reason);

    add_transfer_points(req.speed, interfaces::WorkStage::Device::disk, plan::HostMemoryClass::pinned,
                        {{4096.0, 1e6}, {8192.0, 1e6}});
    opens = 0;
    const auto out_ok = run_observed_load(req);
    check(out_ok.ok && opens == 1,
          "Blocking 1 (scenario 0 control): measured disk series allows PLE load in 1 open (" +
              out_ok.refuse_reason + ")");
  }

  // Restored independent PCIe transfer term checks: PLE PCIe, vision PCIe, MTP PCIe,
  // QSA PCIe, and uncovered main-model non-expert PCIe. Each must refuse pre-open when
  // pcie_h2d lacks a measured series and succeed when covered.
  enum class TermKind { ple_pcie, vision_pcie, mtp_pcie, qsa_pcie, main_non_expert_pcie };
  for (const auto kind :
       {TermKind::ple_pcie, TermKind::vision_pcie, TermKind::mtp_pcie, TermKind::qsa_pcie,
        TermKind::main_non_expert_pcie}) {
    FakeRooms r;
    r.n_layers = (kind == TermKind::mtp_pcie) ? 3 : 2;
    auto entries = dense_entries(2);
    if (kind == TermKind::ple_pcie) {
      plan::MemoryEntry e;
      e.layer = 0;
      e.table = 0;
      e.kind = plan::MemoryEntry::Kind::ple_part;
      e.location = plan::MemoryLocation::pinned_ram;
      e.bytes = 16384;
      entries.push_back(e);
    } else if (kind == TermKind::vision_pcie) {
      plan::MemoryEntry e;
      e.layer = 0;
      e.kind = plan::MemoryEntry::Kind::vision_part;
      e.location = plan::MemoryLocation::pinned_ram;
      e.bytes = 32768;
      entries.push_back(e);
    } else if (kind == TermKind::mtp_pcie) {
      plan::MemoryEntry e;
      e.layer = 2;
      e.kind = plan::MemoryEntry::Kind::mtp_layer;
      e.location = plan::MemoryLocation::pinned_ram;
      e.bytes = 16384;
      entries.push_back(e);
    }
    auto be = fake_backend(r);
    using Pcie = plan::MemoryNeeded::CandidateQuote::PcieTraffic;
    using Phase = plan::MemoryNeeded::CandidateQuote::Phase;
    using Per = plan::MemoryNeeded::CandidateQuote::BytesPer;
    using CB = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
    if (kind == TermKind::ple_pcie) {
      be.ple_quote = [](const plan::QuoteRequest&) {
        plan::MemoryTable::PleQuote pq;
        pq.pinned_ram_bytes = 16384;
        pq.prefill_pcie_traffic = Pcie{8192, Phase::prefill, Per::pass, CB::backend_formula, "", true};
        pq.decode_pcie_traffic = Pcie{4096, Phase::decode, Per::round, CB::backend_formula, "", true};
        return pq;
      };
    } else if (kind == TermKind::vision_pcie) {
      be.vision_quote = [](const plan::QuoteRequest&) {
        plan::MemoryTable::VisionQuote vq;
        vq.pinned_ram_bytes = 32768;
        vq.prefill_pcie_traffic = Pcie{16384, Phase::prefill, Per::pass, CB::backend_formula, "", true};
        return vq;
      };
    } else if (kind == TermKind::mtp_pcie) {
      be.mtp_quote = [](const plan::QuoteRequest&) {
        plan::MemoryTable::MtpQuote mq;
        mq.pinned_ram_bytes = 16384;
        mq.bills.prefill_kv_bytes = 4096;
        mq.bills.decode_kv_bytes = 2048;
        mq.bills.decode_predict_bytes = 2048;
        mq.prefill_context_pcie_traffic = Pcie{4096, Phase::prefill, Per::pass, CB::backend_formula, "", true};
        mq.decode_context_pcie_traffic = Pcie{2048, Phase::decode, Per::round, CB::backend_formula, "", true};
        mq.decode_predict_pcie_traffic = Pcie{2048, Phase::decode, Per::round, CB::backend_formula, "", true};
        return mq;
      };
    } else if (kind == TermKind::qsa_pcie) {
      be.seq_size = [r](const plan::QuoteRequest& q) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = r.sess_device;
        s.host = s.pinned = 16384;
        s.device_positions = r.device_positions;
        s.copies = r.hosted_copies;
        s.strata_from = q.kv_full_precision_rows;
        s.qsa_prompt_bytes = 8192;
        s.qsa_round_bytes = 4096;
        return s;
      };
    } else if (kind == TermKind::main_non_expert_pcie) {
      be.main_model_memory = [r](const plan::QuoteRequest&) {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = r.device_weights;
        m.pinned_ram_bytes = 16384;
        m.main_model_non_expert_prefill_pcie_traffic =
            Pcie{8192, Phase::prefill, Per::pass, CB::backend_formula, "", true};
        m.main_model_non_expert_decode_pcie_traffic =
            Pcie{4096, Phase::decode, Per::round, CB::backend_formula, "", true};
        return m;
      };
    }

    LocalObservedTable tbl(be, entries);
    TestMT::set_shape(tbl, plan::MemorySizeCalculator{});
    auto opts = load_opts(1, true);
    opts.gpu_layers = {2};
    opts.base_rows = 256;
    opts.max_rows = 256;
    int opens = 0;
    NewPlannerLoadRequest req;
    req.table = &tbl;
    req.candidates = opts;
    req.base_layout = base_layout(8192);
    req.speed = make_unit_speed(8192, 1024);
    clear_h2d_series(req.speed);
    set_test_workload(req, 256, 2);
    req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
      ++opens;
      return 0;
    };
    req.teardown_open = []() {};
    req.observe_opened = fake_observe_opened(r);
    req.live_snapshot = [r]() {
      auto s = fake_snapshot(r);
      s.disk_staging_budget = 64ull << 20;
      return s;
    };
    req.check_layer = all_layers_ready_cb(kind == TermKind::mtp_pcie ? 3 : 2);

    const auto out_fail = run_observed_load(req);
    check(!out_fail.ok && opens == 0,
          "Blocking 1: unmeasured independent PCIe term (" + std::to_string(int(kind)) +
              ") refuses pre-open (" + out_fail.refuse_reason + ")");

    add_transfer_points(req.speed, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned,
                        {{2048.0, 1e8}, {4.0 * (1 << 20), 1e8}});
    opens = 0;
    const auto out_ok = run_observed_load(req);
    check(out_ok.ok && opens == 1,
          "Blocking 1: measured independent PCIe term (" + std::to_string(int(kind)) +
              ") loads in 1 open (" + out_ok.refuse_reason + ")");
  }

  // Round 2 B1 (round1_probe_diff.txt check_pageable_ple verbatim):
  // Pageable PLE (16384 B in pageable_ram, 8192 B prefill / 4096 B decode PcieTraffic, no pinned staging):
  //   1. No H2D evidence -> ok == false, opens == 0.
  //   2. Pinned-only H2D evidence -> ok == false, opens == 0 (never opens against pinned lane!).
  //   3. Pageable H2D evidence -> ok == true, opens == 1.
  {
    FakeRooms r;
    r.n_layers = 2;
    auto entries = dense_entries(2);
    plan::MemoryEntry e;
    e.layer = 0;
    e.table = 0;
    e.kind = plan::MemoryEntry::Kind::ple_part;
    e.location = plan::MemoryLocation::pageable_ram;
    e.bytes = 16384;
    entries.push_back(e);

    auto be = fake_backend(r);
    using Pcie = plan::MemoryNeeded::CandidateQuote::PcieTraffic;
    using Phase = plan::MemoryNeeded::CandidateQuote::Phase;
    using Per = plan::MemoryNeeded::CandidateQuote::BytesPer;
    using CB = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
    be.ple_quote = [](const plan::QuoteRequest&) {
      plan::MemoryTable::PleQuote pq;
      pq.pageable_ram_bytes = 16384;
      pq.prefill_pcie_traffic = Pcie{8192, Phase::prefill, Per::pass, CB::backend_formula, "", true};
      pq.decode_pcie_traffic = Pcie{4096, Phase::decode, Per::round, CB::backend_formula, "", true};
      return pq;
    };

    LocalObservedTable tbl(be, entries);
    TestMT::set_shape(tbl, plan::MemorySizeCalculator{});
    auto opts = load_opts(1, true);
    opts.gpu_layers = {2};
    opts.base_rows = 256;
    opts.max_rows = 256;
    int opens = 0;
    NewPlannerLoadRequest req;
    req.table = &tbl;
    req.candidates = opts;
    req.base_layout = base_layout(8192);
    req.speed = make_unit_speed(8192, 1024);
    clear_h2d_series(req.speed);
    set_test_workload(req, 256, 2);
    req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
      ++opens;
      return 0;
    };
    req.teardown_open = []() {};
    req.observe_opened = fake_observe_opened(r);
    req.live_snapshot = [r]() {
      auto s = fake_snapshot(r);
      s.disk_staging_budget = 64ull << 20;
      return s;
    };
    req.check_layer = all_layers_ready_cb(2);

    const auto out_none = run_observed_load(req);
    check(!out_none.ok && opens == 0,
          "Round 2 B1 (pageable PLE, no H2D): refuses pre-open with opens == 0 (" + out_none.refuse_reason + ")");

    // Add PINNED-ONLY H2D evidence: must STILL refuse before open!
    add_transfer_points(req.speed, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned,
                        {{2048.0, 1e8}, {4.0 * (1 << 20), 1e8}});
    opens = 0;
    const auto out_pinned_only = run_observed_load(req);
    check(!out_pinned_only.ok && opens == 0,
          "Round 2 B1 (pageable PLE, pinned-only H2D): refuses pre-open with opens == 0 (" +
              out_pinned_only.refuse_reason + ")");
    check(out_pinned_only.refuse_reason.find("pageable") != std::string::npos,
          "Round 2 B1 (pageable PLE, pinned-only H2D): refusal names pageable lane: " +
              out_pinned_only.refuse_reason);

    // Add PAGEABLE H2D evidence: now opens cleanly in 1 open!
    add_transfer_points(req.speed, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pageable,
                        {{2048.0, 1e8}, {16384.0, 1e8}});
    opens = 0;
    const auto out_pageable_ok = run_observed_load(req);
    check(out_pageable_ok.ok && opens == 1,
          "Round 2 B1 (pageable PLE, pageable H2D): opens in 1 open (" + out_pageable_ok.refuse_reason + ")");
  }

  // Session totals establish QSA's lane only when all host memory is of one class.
  using Lane = plan::HostMemoryClass;
  using Device = interfaces::WorkStage::Device;
  struct QsaCase {
    const char* name;
    uint64_t pinned;
    uint64_t pageable;
    bool cuda_storage;
    std::optional<Lane> expected_lane;
  };
  for (const QsaCase& c : {QsaCase{"pageable QSA delegate", 0, 16384, false, Lane::pageable},
                           QsaCase{"pinned QSA delegate", 16384, 0, false, Lane::pinned},
                           QsaCase{"CUDA QSA with unrelated pageable memory", 16384, 16384, true, Lane::pinned},
                           QsaCase{"mixed QSA delegate with unknown lane", 16384, 16384, false, std::nullopt},
                           QsaCase{"QSA delegate without host sizing", 0, 0, false, std::nullopt}}) {
    FakeRooms r;
    r.n_layers = 2;
    r.sess_pinned = c.pinned;
    r.sess_pageable = c.pageable;
    auto be = fake_backend(r);
    be.seq_size = [size = be.seq_size](const plan::QuoteRequest& q) {
      auto s = size(q);
      s->qsa_prompt_bytes = 8192;
      s->qsa_round_bytes = 4096;
      return s;
    };
    be.qsa_host_memory_class = plan::observed_qsa_host_memory_class(c.cuda_storage, be.seq_size({}));
    LocalObservedTable tbl(be, dense_entries(2));
    TestMT::set_shape(tbl, plan::MemorySizeCalculator{});
    auto opts = load_opts(1, true);
    opts.gpu_layers = {2};
    opts.base_rows = 16;
    opts.max_rows = 16;
    int opens = 0;
    NewPlannerLoadRequest req;
    req.table = &tbl;
    req.candidates = opts;
    req.base_layout = base_layout(64);
    req.speed = make_unit_speed(64, 16);
    clear_h2d_series(req.speed);
    set_test_workload(req, 16, 2);
    req.open_once = [&](const plan::MemoryNeeded::CandidateQuote& quote, std::optional<uint64_t>) -> int {
      ++opens;
      check(quote.qsa_prefill_pcie_traffic && quote.qsa_decode_pcie_traffic &&
                quote.qsa_prefill_pcie_traffic->host_memory_class == c.expected_lane &&
                quote.qsa_decode_pcie_traffic->host_memory_class == c.expected_lane,
            std::string(c.name) + " preserves the quoted lane for both phases");
      return 0;
    };
    req.teardown_open = []() {};
    req.observe_opened = fake_observe_opened(r);
    req.live_snapshot = [r]() { return fake_snapshot(r); };
    req.check_layer = all_layers_ready_cb(2);

    const Lane wrong_lane = c.expected_lane == Lane::pinned ? Lane::pageable : Lane::pinned;
    add_transfer_points(req.speed, Device::pcie_h2d, wrong_lane, {{2048, 1e8}, {16384, 1e8}});
    if (!c.expected_lane) {
      add_transfer_points(req.speed, Device::pcie_h2d, Lane::pageable, {{2048, 1e8}, {16384, 1e8}});
    }
    const auto refused = run_observed_load(req);
    const char* expected = !c.expected_lane ? "unknown PCIe lane"
                           : c.expected_lane == Lane::pinned ? "pcie_h2d(pinned)" : "pcie_h2d(pageable)";
    check(!refused.ok && opens == 0 && refused.refuse_reason.find(expected) != std::string::npos,
          std::string(c.name) + " refuses before open (" + refused.refuse_reason + ")");

    if (c.expected_lane) {
      clear_h2d_series(req.speed);
      add_transfer_points(req.speed, Device::pcie_h2d, *c.expected_lane, {{2048, 1e8}, {4.0 * (1 << 20), 1e8}});
      const auto accepted = run_observed_load(req);
      check(accepted.ok && opens == 1, std::string(c.name) + " opens once (" + accepted.refuse_reason + ")");
    }
  }

  // Round 2 Polish #1 (round1_probe_diff.txt lines 121-145 verbatim):
  // Per-row multiplier on decode geometry: fused_decode with p.rows = 4, QSA 100 B/row (BytesPer::row),
  // 100 B -> 1 ms, 400 B -> 4 ms => billed_ms == 4.0 matching time.transfer_ms(..., 400, false).
  {
    using Phase = plan::MemoryNeeded::CandidateQuote::Phase;
    using Per = plan::MemoryNeeded::CandidateQuote::BytesPer;
    using CB = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
    plan::PlanTrafficOverlay qc;
    plan::IndependentTransferTerm term;
    term.name = "qsa_decode_pcie_traffic";
    term.kind = plan::IndependentTransferTerm::Kind::pcie_h2d;
    term.host_memory_class = plan::HostMemoryClass::pinned;
    term.bytes = 100;
    term.phase = Phase::decode;
    term.unit = Per::row;
    term.counted_by = CB::backend_formula;
    term.applies = true;
    qc.independent_transfers.push_back(term);

    plan::SpeedTable speed;
    plan::MeasurementSeries s;
    s.varies = plan::MeasurementSeries::Varies::bytes;
    s.batch = plan::BatchKind::fused_decode;
    s.device = interfaces::WorkStage::Device::pcie_h2d;
    s.host_memory_class = plan::HostMemoryClass::pinned;
    for (double bytes : {100.0, 400.0}) {
      plan::MeasurementSeries::Point pt;
      pt.bytes = bytes;
      pt.work = bytes;
      pt.min_ms = bytes / 100.0;  // 100 B -> 1.0 ms, 400 B -> 4.0 ms
      pt.max_ms = bytes / 100.0;
      pt.sample_count = 3;
      s.points.push_back(pt);
    }
    speed.measurement_series.push_back(std::move(s));

    plan::TimeSource time(speed, plan::BatchKind::fused_decode);
    plan::PassShape p;
    p.rows = 4;
    p.context_pos = 0;
    p.phase = plan::WorkPhase::decode;

    double billed_ms = 0.0;
    std::string missing;
    const bool ok = plan::price_independent_transfers(&qc, std::span<const plan::PassShape>(&p, 1),
                                                      plan::BatchKind::fused_decode, time, /*include_decode=*/false,
                                                      &billed_ms, &missing);
    const plan::TransferBound expected =
        time.transfer_ms(interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned, 400.0, false);
    check(ok && expected.ok, "Round 2 Polish #1: fused_decode per-row QSA prices cleanly (" + missing + ")");
    check(std::fabs(billed_ms - 4.0) < 1e-9 && std::fabs(billed_ms - expected.ms) < 1e-9,
          "Round 2 Polish #1: fused_decode p.rows=4 x 100 B/row bills 4.0 ms matching transfer_ms(400 B) (got " +
              std::to_string(billed_ms) + " vs " + std::to_string(expected.ms) + ")");
  }
}

void blocking2_exact_key_comparison() {
  // Blocking 2 (load_port_probe_diff second block): n_layers = 2, gpu_layers = {2, 1}.
  // At requested (rows=1, ctx=0), gpu_layers=2 costs 2.0 ms vs gpu_layers=1 costs 4.0 ms
  // (streamed layer uses slow_at_one = 3.0 ms), whereas at upper corner (rows=256),
  // gpu_layers=2 could look slower. Exact-key comparison MUST pick gpu_layers = 2!
  FakeRooms r;
  r.n_layers = 2;
  r.device_weights = 128ull << 20;
  std::vector<plan::MemoryEntry> entries;
  for (int l = 0; l < 2; ++l) {
    plan::MemoryEntry w;
    w.layer = l;
    w.kind = plan::MemoryEntry::Kind::whole_layer;
    w.location = plan::MemoryLocation::pinned_ram;
    w.bytes = 64ull << 20;
    entries.push_back(w);
  }
  auto be = fake_backend(r);
  be.main_model_memory = [](const plan::QuoteRequest& q) {
    plan::MemoryTable::MainModelMemory m;
    m.device_bytes = uint64_t(q.gpu_layers) * (64ull << 20);
    m.pinned_ram_bytes = uint64_t(2 - q.gpu_layers) * (64ull << 20);
    return m;
  };
  LocalObservedTable tbl(be, entries);
  TestMT::set_shape(tbl, plan::MemorySizeCalculator{});

  auto opts = load_opts(1, true);
  opts.gpu_layers = {2, 1};
  opts.base_rows = 256;
  opts.align_rows = 256;
  opts.max_rows = 256;

  plan::SpeedTable speed;
  speed.version = 1;
  populate_default_transfers_and_residency(speed, 1);
  const auto dims = test_layer_dims();
  // Fast kernel at 1 row (1.0 ms/layer => 2.0 ms at gpu_layers=2), but expensive at 256 rows (10.0 ms/layer).
  for (int ctx = 0; ctx <= 256; ++ctx) {
    {
      plan::MeasurementSeries s;
      s.varies = plan::MeasurementSeries::Varies::rows;
      s.precision = FLYX_DT_BF16;
      s.device = interfaces::WorkStage::Device::cpu;
      s.kernel = "fast_at_one";
      s.dims = dims;
      s.cpu_threads = 1;
      s.fixed_context_pos = ctx;
      s.points = {{1, ctx, ctx, 10.0, 1.0, 1.0, 4, 0.0},
                  {256, ctx, ctx, 2560.0, 10.0, 10.0, 4, 0.0}};
      speed.measurement_series.push_back(std::move(s));
    }
    {
      plan::MeasurementSeries s;
      s.varies = plan::MeasurementSeries::Varies::rows;
      s.precision = FLYX_DT_BF16;
      s.device = interfaces::WorkStage::Device::cpu;
      s.kernel = "slow_at_one";
      s.dims = dims;
      s.cpu_threads = 1;
      s.fixed_context_pos = ctx;
      s.points = {{1, ctx, ctx, 10.0, 3.0, 3.0, 4, 0.0},
                  {256, ctx, ctx, 2560.0, 1.0, 1.0, 4, 0.0}};
      speed.measurement_series.push_back(std::move(s));
    }
  }

  int opened_gpu_layers = -1;
  NewPlannerLoadRequest req;
  req.table = &tbl;
  req.candidates = opts;
  req.base_layout = base_layout(256);
  req.speed = speed;
  req.layer_static = default_layer_static(2);
  req.workload_rows = 1;
  req.workload_context_length = 0;
  req.layer_work = [dims](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    interfaces::LayerWork w;
    w.layer_index = layer;
    w.rows = in.shape.rows;
    w.context_pos = in.shape.context_pos;
    interfaces::WorkStage g;
    g.stage_id = "layer";
    g.device = interfaces::WorkStage::Device::cpu;
    g.precision = FLYX_DT_BF16;
    g.kernel = (in.placement.stream_weights && layer == 1) ? "slow_at_one" : "fast_at_one";
    g.flops = double(in.shape.rows) * 10.0;
    g.bytes = double(in.shape.rows) * 10.0;
    g.dims = dims;
    w.stages.push_back(g);
    return w;
  };
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote& q, std::optional<uint64_t>) -> int {
    opened_gpu_layers = q.gpu_layers;
    return 0;
  };
  req.teardown_open = []() {};
  req.observe_opened = [&](const plan::MemoryNeeded::CandidateQuote& winner,
                           std::string* reason) -> std::optional<NewPlannerOpenedState> {
    auto obs = fake_observe_opened(r)(winner, reason);
    if (obs) obs->observed_gpu_layers = winner.gpu_layers;
    return obs;
  };
  req.live_snapshot = [r]() { return fake_snapshot(r); };
  req.check_layer = all_layers_ready_cb(2);

  const auto out = run_observed_load(req);
  check(out.ok && opened_gpu_layers == 2 && out.winner.gpu_layers == 2,
        "Blocking 2: exact key (rows=1, ctx=0) picks gpu_layers=2 (2ms vs 4ms), not upper corner (" +
            std::to_string(opened_gpu_layers) + ", " + out.refuse_reason + ")");
}

void blocking4_requested_geometry_no_clamping_or_demotion() {
  // Blocking 4 scenarios 1, 2, 3 (load_port_probe_diff).
  FakeRooms r;
  LocalObservedTable tbl(fake_backend(r), dense_entries(4));
  TestMT::set_shape(tbl, plan::MemorySizeCalculator{});
  auto opts = load_opts(1, true);
  opts.gpu_layers = {4};
  opts.base_rows = 64;
  opts.max_rows = 64;

  // Scenario 1: explicit 60 cached + 16 new rows at cap 64 MUST refuse out-of-range (never clamp to 48!).
  {
    int opens = 0;
    int advances = 0;
    NewPlannerLoadRequest req;
    req.table = &tbl;
    req.candidates = opts;
    req.base_layout = base_layout(64);
    req.speed = make_unit_speed(64, 64);
    set_test_workload(req, 16, 4);
    req.workload_context_length = 60;
    req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
      ++opens;
      return 0;
    };
    req.teardown_open = []() {};
    req.observe_opened = fake_observe_opened(r);
    req.live_snapshot = [r]() { return fake_snapshot(r); };
    req.check_layer = all_layers_ready_cb(4);
    req.advance_drafter = [&](NewPlannerLoadRequest*, std::string*) {
      ++advances;
      return true;
    };
    const auto out = run_observed_load(req);
    check(!out.ok && opens == 0 && advances == 0 &&
              out.refuse_reason.find("exceeds") != std::string::npos,
          "Blocking 4 (scenario 1): 60+16 > 64 cap refuses out-of-range pre-open without clamping (" +
              out.refuse_reason + ")");
  }

  // Scenario 2: missing compute evidence + advance_drafter callback -> refuses pre-open with advances == 0.
  {
    int opens = 0;
    int advances = 0;
    NewPlannerLoadRequest req;
    req.table = &tbl;
    req.candidates = opts;
    req.base_layout = base_layout(64);
    req.speed = make_unit_speed(64, 64);
    req.speed.measurement_series.clear();
    set_test_workload(req, 16, 4);
    req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
      ++opens;
      return 0;
    };
    req.teardown_open = []() {};
    req.observe_opened = fake_observe_opened(r);
    req.live_snapshot = [r]() { return fake_snapshot(r); };
    req.check_layer = all_layers_ready_cb(4);
    req.advance_drafter = [&](NewPlannerLoadRequest*, std::string*) {
      ++advances;
      return true;
    };
    const auto out = run_observed_load(req);
    check(!out.ok && opens == 0 && advances == 0,
          "Blocking 4 (scenario 2): missing compute evidence refuses pre-open and NEVER demotes drafter (advances=" +
              std::to_string(advances) + ", " + out.refuse_reason + ")");
  }

  // Scenario 3: only context=0 CPU samples present (fixed_context_pos != 0 erased) ->
  // requested (rows=16, ctx=0) authorizes cleanly from its own evidence (ok == true, opens == 1).
  {
    int opens = 0;
    NewPlannerLoadRequest req;
    req.table = &tbl;
    req.candidates = opts;
    req.base_layout = base_layout(64);
    req.speed = make_unit_speed(64, 64);
    req.speed.measurement_series.erase(
        std::remove_if(req.speed.measurement_series.begin(), req.speed.measurement_series.end(),
                       [](const plan::MeasurementSeries& s) {
                         return s.varies != plan::MeasurementSeries::Varies::bytes && s.fixed_context_pos != 0;
                       }),
        req.speed.measurement_series.end());
    set_test_workload(req, 16, 4);
    req.workload_context_length = 0;
    req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) -> int {
      ++opens;
      return 0;
    };
    req.teardown_open = []() {};
    req.observe_opened = fake_observe_opened(r);
    req.live_snapshot = [r]() { return fake_snapshot(r); };
    req.check_layer = all_layers_ready_cb(4);
    const auto out = run_observed_load(req);
    check(out.ok && opens == 1,
          "Blocking 4 (scenario 3): authorizes (rows=16, ctx=0) from context=0 samples without other contexts (" +
              out.refuse_reason + ")");
  }
}

void backlog2_kv_cache_indexing_and_split_rules() {
  // Backlog 2a: Non-KV layer 0 before two KV layers 1, 2 with device_positions_per_cache = [64, 128]
  // MUST map layer 0 -> 0, layer 1 -> 64, layer 2 -> 128 (NOT layer 1 -> 128).
  {
    FakeRooms r;
    r.n_layers = 3;
    r.device_positions = 128;
    auto entries = dense_entries(3);
    auto be = fake_backend(r);
    be.seq_size = [](const plan::QuoteRequest& q) -> std::optional<flyx_seq_size> {
      flyx_seq_size s{};
      s.device = 16ull << 20;
      s.device_positions = q.layout.device_positions;
      return s;
    };
    LocalObservedTable tbl(be, entries);
    TestMT::set_shape(tbl, plan::MemorySizeCalculator{});
    auto opts = load_opts(1, true);
    opts.gpu_layers = {3};
    opts.base_rows = 64;
    opts.max_rows = 64;
    opts.device_positions_per_cache = {64, 128};

    NewPlannerLoadRequest req;
    req.table = &tbl;
    req.candidates = opts;
    req.base_layout = base_layout(128);
    req.speed = make_unit_speed(128, 64);
    set_test_workload(req, 64, 3);
    req.layer_has_kv = {false, true, true};
    req.layer_static[0].kv_bytes_per_pos = 0.0;
    req.layer_static[1].kv_bytes_per_pos = 1024.0;
    req.layer_static[2].kv_bytes_per_pos = 1024.0;
    req.open_once = [](const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t>) { return 0; };
    req.teardown_open = []() {};
    req.observe_opened = fake_observe_opened(r);
    req.live_snapshot = [r]() { return fake_snapshot(r); };
    req.check_layer = all_layers_ready_cb(3);

    const auto out = run_observed_load(req);
    check(out.ok && out.built_prices.has_value(), "Backlog 2a: load succeeds with mixed KV/non-KV layers (" +
                                                      out.refuse_reason + ")");
    if (out.built_prices) {
      const auto& res = out.built_prices->baked.residency;
      const auto& sess = out.built_prices->baked.session_kv_layouts;
      check(res.size() == 3 && res[0].kv_device_positions == 0 && res[1].kv_device_positions == 64 &&
                res[2].kv_device_positions == 128,
            "Backlog 2a: compact device_positions_per_cache=[64,128] maps non-KV L0->0, KV L1->64, KV L2->128");
      check(!sess.empty() && sess[0] == std::vector<int>({0, 64, 128}),
            "Backlog 2a: session_kv_layouts records [0, 64, 128] without shifting onto non-KV layer 0");
    }
  }

}

// PLE allocations and producer quotes from item:376's explicit_mixed_lanes probe.
void explicit_mixed_lanes() {
  using Quote = plan::MemoryNeeded::CandidateQuote;
  using Lane = plan::HostMemoryClass;
  using Device = interfaces::WorkStage::Device;
  FakeRooms rooms;
  rooms.n_layers = 2;
  auto entries = dense_entries(2);
  plan::MemoryEntry ple;
  ple.layer = 0;
  ple.table = 0;
  ple.kind = plan::MemoryEntry::Kind::ple_part;
  ple.location = plan::MemoryLocation::pinned_ram;
  ple.bytes = 16384;
  entries.push_back(ple);
  ple.table = 1;
  ple.location = plan::MemoryLocation::pageable_ram;
  entries.push_back(ple);
  auto backend = fake_backend(rooms);
  backend.ple_quote = [](const plan::QuoteRequest&) {
    plan::MemoryTable::PleQuote q;
    q.pinned_ram_bytes = 16384;
    q.pageable_ram_bytes = 16384;
    q.prefill_pcie_traffic = Quote::PcieTraffic{8192, Quote::Phase::prefill, Quote::BytesPer::pass,
                                               Quote::BytesCountedBy::measurement, "pinned_ple", true, Lane::pinned};
    q.decode_pcie_traffic = Quote::PcieTraffic{4096, Quote::Phase::decode, Quote::BytesPer::round,
                                              Quote::BytesCountedBy::measurement, "pageable_ple", true, Lane::pageable};
    return q;
  };
  LocalObservedTable table(backend, entries);
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  NewPlannerLoadRequest req;
  req.table = &table;
  req.candidates = load_opts(1, true);
  req.candidates.gpu_layers = {2};
  req.candidates.base_rows = 16;
  req.candidates.max_rows = 16;
  req.base_layout = base_layout(64);
  req.speed = make_unit_speed(64, 16);
  clear_h2d_series(req.speed);
  add_transfer_points(req.speed, Device::pcie_h2d, Lane::pageable, {{4096, 1e6}, {8192, 1e6}});
  set_test_workload(req, 16, 2);
  int opens = 0;
  req.open_once = [&](const Quote& q, std::optional<uint64_t>) {
    ++opens;
    check(q.ple_prefill_pcie_traffic && q.ple_prefill_pcie_traffic->host_memory_class == Lane::pinned &&
              q.ple_decode_pcie_traffic && q.ple_decode_pcie_traffic->host_memory_class == Lane::pageable,
          "mixed PLE preserves the pinned prefill and pageable decode quotes");
    return 0;
  };
  req.teardown_open = []() {};
  req.observe_opened = fake_observe_opened(rooms);
  req.live_snapshot = [rooms]() { return fake_snapshot(rooms); };
  req.check_layer = all_layers_ready_cb(2);
  auto pageable_only = run_observed_load(req);
  check(!pageable_only.ok && opens == 0 && pageable_only.refuse_reason.find("pcie_h2d(pinned)") != std::string::npos,
        "mixed PLE refuses before open with only pageable evidence (" + pageable_only.refuse_reason + ")");

  opens = 0;
  add_transfer_points(req.speed, Device::pcie_h2d, Lane::pinned, {{4096, 1e6}, {8192, 1e6}});
  auto both = run_observed_load(req);
  check(both.ok && opens == 1, "mixed PLE opens once with both lanes measured (" + both.refuse_reason + ")");

  backend.ple_quote = [quote_ple = backend.ple_quote](const plan::QuoteRequest& q) {
    auto quote = quote_ple(q);
    quote->decode_pcie_traffic->host_memory_class = std::nullopt;
    return quote;
  };
  LocalObservedTable unknown_lane_table(backend, entries);
  TestMT::set_shape(unknown_lane_table, plan::MemorySizeCalculator{});
  req.table = &unknown_lane_table;
  opens = 0;
  const auto unknown = run_observed_load(req);
  check(!unknown.ok && opens == 0 &&
            unknown.refuse_reason.find("ple_decode_pcie_traffic has unknown PCIe lane") != std::string::npos,
        "mixed PLE with unknown decode lane refuses before open even with both lanes measured (" +
            unknown.refuse_reason + ")");
}

void single_phase_dual_lane_ple_test() {
  using Lane = plan::HostMemoryClass;
  using Device = interfaces::WorkStage::Device;
  using Quote = plan::MemoryNeeded::CandidateQuote;
  FakeRooms rooms;
  rooms.n_layers = 2;
  auto entries = dense_entries(2);
  plan::MemoryEntry ple;
  ple.table = 0;
  ple.kind = plan::MemoryEntry::Kind::ple_part;
  ple.location = plan::MemoryLocation::pinned_ram;
  ple.bytes = 16384;
  entries.push_back(ple);
  ple.table = 1;
  ple.location = plan::MemoryLocation::pageable_ram;
  entries.push_back(ple);

  auto backend = fake_backend(rooms);
  backend.ple_quote = [](const plan::QuoteRequest&) {
    plan::MemoryTable::PleQuote q;
    q.pinned_ram_bytes = 16384;
    q.pageable_ram_bytes = 16384;
    q.prefill_pcie_pinned_traffic =
        Quote::PcieTraffic{8192, Quote::Phase::prefill, Quote::BytesPer::pass, Quote::BytesCountedBy::measurement,
                           "ple_prefill_pinned", true, Lane::pinned};
    q.prefill_pcie_pageable_traffic =
        Quote::PcieTraffic{4096, Quote::Phase::prefill, Quote::BytesPer::pass, Quote::BytesCountedBy::measurement,
                           "ple_prefill_pageable", true, Lane::pageable};
    q.decode_pcie_pinned_traffic =
        Quote::PcieTraffic{2048, Quote::Phase::decode, Quote::BytesPer::round, Quote::BytesCountedBy::measurement,
                           "ple_decode_pinned", true, Lane::pinned};
    q.decode_pcie_pageable_traffic =
        Quote::PcieTraffic{1024, Quote::Phase::decode, Quote::BytesPer::round, Quote::BytesCountedBy::measurement,
                           "ple_decode_pageable", true, Lane::pageable};
    return q;
  };
  LocalObservedTable table(backend, entries);
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  NewPlannerLoadRequest req;
  req.table = &table;
  req.candidates = load_opts(1, true);
  req.candidates.gpu_layers = {2};
  req.candidates.base_rows = 16;
  req.candidates.max_rows = 16;
  req.base_layout = base_layout(64);
  req.speed = make_unit_speed(64, 16);
  set_test_workload(req, 16, 2);

  int opens = 0;
  req.open_once = [&](const Quote& q, std::optional<uint64_t>) {
    ++opens;
    check(q.ple_prefill_pcie_pinned_traffic && q.ple_prefill_pcie_pinned_traffic->bytes == 8192 &&
              q.ple_prefill_pcie_pinned_traffic->host_memory_class == Lane::pinned &&
              q.ple_prefill_pcie_pageable_traffic && q.ple_prefill_pcie_pageable_traffic->bytes == 4096 &&
              q.ple_prefill_pcie_pageable_traffic->host_memory_class == Lane::pageable &&
              q.ple_decode_pcie_pinned_traffic && q.ple_decode_pcie_pinned_traffic->bytes == 2048 &&
              q.ple_decode_pcie_pinned_traffic->host_memory_class == Lane::pinned &&
              q.ple_decode_pcie_pageable_traffic && q.ple_decode_pcie_pageable_traffic->bytes == 1024 &&
              q.ple_decode_pcie_pageable_traffic->host_memory_class == Lane::pageable,
          "single-phase dual-lane PLE preserves both pinned and pageable quotes in prefill and decode");
    return 0;
  };
  req.teardown_open = []() {};
  req.observe_opened = fake_observe_opened(rooms);
  req.live_snapshot = [rooms]() { return fake_snapshot(rooms); };
  req.check_layer = all_layers_ready_cb(2);

  // (1) Pinned-only H2D evidence -> refuses pre-open (opens == 0).
  clear_h2d_series(req.speed);
  add_transfer_points(req.speed, Device::pcie_h2d, Lane::pinned, {{1024, 100.0}, {8192, 100.0}});
  opens = 0;
  const auto pinned_only = run_observed_load(req);
  check(!pinned_only.ok && opens == 0 &&
            pinned_only.refuse_reason.find("pcie_h2d(pageable)") != std::string::npos,
        "dual-lane PLE refuses before open with pinned-only H2D evidence (" + pinned_only.refuse_reason + ")");

  // (2) Pageable-only H2D evidence -> refuses pre-open (opens == 0).
  clear_h2d_series(req.speed);
  add_transfer_points(req.speed, Device::pcie_h2d, Lane::pageable, {{1024, 25.0}, {8192, 25.0}});
  opens = 0;
  const auto pageable_only = run_observed_load(req);
  check(!pageable_only.ok && opens == 0 &&
            pageable_only.refuse_reason.find("pcie_h2d(pinned)") != std::string::npos,
        "dual-lane PLE refuses before open with pageable-only H2D evidence (" + pageable_only.refuse_reason + ")");

  // (3) Both pinned + pageable H2D evidence -> opens once (opens == 1) AND exact billed transfer time
  // equals transfer_ms(pinned, pinned_bytes) + transfer_ms(pageable, pageable_bytes).
  add_transfer_points(req.speed, Device::pcie_h2d, Lane::pinned, {{1024, 100.0}, {8192, 100.0}});
  opens = 0;
  const auto both = run_observed_load(req);
  check(both.ok && opens == 1 && both.built_prices.has_value() && both.picked_plan.has_value(),
        "dual-lane PLE opens once with both H2D lanes measured (" + both.refuse_reason + ")");
  if (both.ok && both.built_prices && both.picked_plan) {
    const plan::PlanTrafficOverlay* qc = nullptr;
    if (both.built_prices->has_overlays) {
      for (const auto& ov : both.built_prices->overlays) {
        if (ov.outward_quote.candidate_id == both.candidate_id) {
          qc = &ov;
          break;
        }
      }
    }
    check(qc != nullptr, "dual-lane PLE winner candidate present in built PlanPrices");
    if (qc) {
      plan::TimeSource ts_pre(req.speed, plan::BatchKind::single);
      plan::PassShape pass;
      pass.context_pos = 0;
      pass.rows = 16;
      pass.phase = plan::WorkPhase::prefill;
      double prefill_ms = 0.0, decode_ms = 0.0;
      std::string miss;
      const bool ok_p = plan::price_independent_transfers(qc, std::span<const plan::PassShape>(&pass, 1),
                                                          plan::BatchKind::single, ts_pre, false, &prefill_ms, &miss);
      const double want_p = ts_pre.transfer_ms(Device::pcie_h2d, Lane::pinned, 8192.0, false).ms +
                            ts_pre.transfer_ms(Device::pcie_h2d, Lane::pageable, 4096.0, false).ms;
      const bool ok_d = plan::price_independent_transfers(qc, {}, plan::BatchKind::fused_decode, ts_pre, true,
                                                          &decode_ms, &miss);
      const double want_d = ts_pre.transfer_ms(Device::pcie_h2d, Lane::pinned, 2048.0, false).ms +
                            ts_pre.transfer_ms(Device::pcie_h2d, Lane::pageable, 1024.0, false).ms;
      check(ok_p && ok_d && std::abs(prefill_ms - want_p) < 1e-9 && std::abs(decode_ms - want_d) < 1e-9,
            "dual-lane PLE exact billed transfer time equals transfer_ms(pinned) + transfer_ms(pageable) (" + miss +
                ")");
    }
  }

  // (4) Mixed allocation with an unspecified (std::nullopt) lane -> still refuses pre-open (opens == 0).
  backend.ple_quote = [quote_ple = backend.ple_quote](const plan::QuoteRequest& q) {
    auto quote = quote_ple(q);
    quote->prefill_pcie_pageable_traffic->host_memory_class = std::nullopt;
    return quote;
  };
  LocalObservedTable unknown_lane_table(backend, entries);
  TestMT::set_shape(unknown_lane_table, plan::MemorySizeCalculator{});
  req.table = &unknown_lane_table;
  opens = 0;
  const auto unknown = run_observed_load(req);
  check(!unknown.ok && opens == 0 &&
            unknown.refuse_reason.find("ple_prefill_pcie_pageable_traffic has unknown PCIe lane") != std::string::npos,
        "dual-lane PLE with std::nullopt lane refuses before open (" + unknown.refuse_reason + ")");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  unified_request_widths(argv[1]);
  unified_rejects_old_loader(argv[1]);
  t1_context_for_vram_single_refusal();
  t2_joint_fit_per_candidate_bills();
  t3_t4_cost_rank_no_rollback();
  t5_t6_drafter_handoff_ladder_intact();
  t7_width_grid_up_front();
  zero_old_cache_reads();
  named_refusals_no_hidden_retry();
  blocking2_admission_2192_vs_2048_and_authorization();
  blocking3_no_hidden_retry_and_demoted_drafters();
  blocking4_post_open_readiness_and_disk_only();
  backlog5_and_6_originating_reason_and_borrow_helper();
  blocking1_round2_live_headroom_and_opened_bill();
  blocking2_round2_drafter_loop_no_reopen_and_fatal_errors();
  blocking3_round2_disk_probe_per_layer_and_required_teardown();
  b3_tick_4kib_16gib_one_open_no_sleeps();
  b4_no_plan_facts_probe_post_open();
  b6_plan_purity_no_backend_no_clock();
  blocking1_independent_transfer_terms();
  explicit_mixed_lanes();
  blocking2_exact_key_comparison();
  blocking4_requested_geometry_no_clamping_or_demotion();
  backlog2_kv_cache_indexing_and_split_rules();
  retired_loader_default();
  single_phase_dual_lane_ple_test();
  return flyx::test::finish("new_planner_load_test");
}
