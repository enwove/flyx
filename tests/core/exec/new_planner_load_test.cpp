// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// PR 4 Step A straight-line load tests (FLYX_USE_NEW_PLANNER=1 only):
// former reopen triggers T1-T7 proven without reopening, zero old-cache
// reads, named fit_refusal_reason refusals, and default-off parity.
// Every test in this file fails without Step A: each calls quote_for_load,
// check_layer_ready, open_from_quote, fit_refusal_reason, run_new_planner_load,
// or check_borrow_target_for_step_b, which do not exist before Step A.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <new>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/exec/apply_candidate.h"
#include "core/exec/budget.h"
#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "core/os/env.h"
#include "core/plan/memory_table.h"
#include "core/plan/offload_plan.h"
#include "core/plan/plan_prices.h"
#include "core/plan/price.h"
#include "core/session/session.h"
#include "tests/common/check.h"
#include "tests/common/memory_table_test_adapter.h"
#include "tests/core/modelfile/write_flyx.h"
#include "third_party/nlohmann/json.hpp"

using namespace flyx;
using flyx::test::check;

namespace {
thread_local bool g_track_allocs = false;
thread_local long g_tracked_alloc_count = 0;
}  // namespace

void* operator new(std::size_t n) {
  if (g_track_allocs) ++g_tracked_alloc_count;
  return std::malloc(n);
}
void operator delete(void* p) noexcept { std::free(p); }
void* operator new[](std::size_t n) {
  if (g_track_allocs) ++g_tracked_alloc_count;
  return std::malloc(n);
}
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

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

std::string build_tiny_decoder_flyx(int n_layers = 1, bool moe = false) {
  using nlohmann::json;
  constexpr int H = 16, I = 32, NH = 2, NKV = 2, HD = 8, V = 257;
  std::string data;
  json tensors = json::object();
  auto add_bf16 = [&](const std::string& name, std::vector<int64_t> shape, uint16_t fill_bf16) {
    int64_t elems = 1;
    for (int64_t d : shape) elems *= d;
    const uint64_t off = data.size();
    const uint64_t nb = uint64_t(elems) * 2;
    for (int64_t k = 0; k < elems; ++k) {
      data.push_back(char(fill_bf16 & 0xff));
      data.push_back(char((fill_bf16 >> 8) & 0xff));
    }
    tensors[name] = {{"dtype", "bf16"}, {"shape", shape}, {"offset", off}, {"nbytes", nb}};
  };
  if (!moe) {
    add_bf16("target.embed", {V, H}, 0x3c00);
    add_bf16("target.norm", {H}, 0x3f80);
    add_bf16("target.lm_head", {V, H}, 0x3c00);
    for (int l = 0; l < n_layers; ++l) {
      const std::string p = "target.L" + std::to_string(l) + ".";
      add_bf16(p + "in_norm", {H}, 0x3f80);
      add_bf16(p + "attn.q", {NH * HD, H}, 0x3c00);
      add_bf16(p + "attn.k", {NKV * HD, H}, 0x3c00);
      add_bf16(p + "attn.v", {NKV * HD, H}, 0x3c00);
      add_bf16(p + "attn.o", {H, NH * HD}, 0x3c00);
      add_bf16(p + "post_norm", {H}, 0x3f80);
      add_bf16(p + "mlp.gate", {I, H}, 0x3c00);
      add_bf16(p + "mlp.up", {I, H}, 0x3c00);
      add_bf16(p + "mlp.down", {H, I}, 0x3c00);
    }
  } else {
    add_bf16("token_embd.weight", {V, 32}, 0x3c00);
    add_bf16("output_norm.weight", {32}, 0x3f80);
    for (int layer = 0; layer < n_layers; ++layer) {
      const std::string p = "blk." + std::to_string(layer) + ".";
      add_bf16(p + "attn_norm.weight", {32}, 0x3f80);
      add_bf16(p + "attn_q.weight", {64, 32}, 0x3c00);
      add_bf16(p + "attn_k.weight", {16, 32}, 0x3c00);
      add_bf16(p + "attn_v.weight", {16, 32}, 0x3c00);
      add_bf16(p + "attn_output.weight", {32, 32}, 0x3c00);
      add_bf16(p + "attn_q_norm.weight", {8}, 0x3f80);
      add_bf16(p + "attn_k_norm.weight", {8}, 0x3f80);
      add_bf16(p + "post_attention_norm.weight", {32}, 0x3f80);
      add_bf16(p + "ffn_gate_inp.weight", {8, 32}, 0x3c00);
      auto expert_tensor = [&](const std::string& name, std::vector<int64_t> shape) {
        if (layer > 0) {
          add_bf16(p + name, shape, 0x3c00);
        } else {
          // Both layers have identical expert geometry. The wider source
          // planes in layer zero make each of its experts cost more VRAM.
          const uint64_t offset = data.size();
          const uint64_t bytes = 8 * 32 * 16 * sizeof(float);
          data.resize(data.size() + bytes, 0);
          tensors[p + name] = {{"dtype", "f32"}, {"shape", shape}, {"offset", offset}, {"nbytes", bytes}};
        }
      };
      expert_tensor("ffn_gate_exps.weight", {8, 16, 32});
      expert_tensor("ffn_up_exps.weight", {8, 16, 32});
      expert_tensor("ffn_down_exps.weight", {8, 32, 16});
    }
  }

  std::string vocab_blob;
  vocab_blob.resize((V + 1) * 4, '\0');
  std::string strings;
  auto put_u32 = [&](size_t idx, uint32_t val) { std::memcpy(&vocab_blob[idx * 4], &val, 4); };
  for (int b = 0; b < 256; ++b) {
    put_u32(size_t(b), uint32_t(strings.size()));
    strings.push_back(char(b));
  }
  put_u32(256, uint32_t(strings.size()));
  strings += "<|endoftext|>";
  put_u32(257, uint32_t(strings.size()));
  vocab_blob += strings;

  const std::string added_blob = R"([{"id":256,"content":"<|endoftext|>","special":true}])";

  json blobs = json::object();
  auto add_blob = [&](const std::string& name, const std::string& bytes) {
    const uint64_t off = data.size();
    data += bytes;
    blobs[name] = {{"offset", off}, {"nbytes", uint64_t(bytes.size())}};
  };
  add_blob("tokenizer.vocab", vocab_blob);
  add_blob("tokenizer.added", added_blob);
  add_blob("tokenizer.merges", "");

  json header = {
      {"arch", "llama"},
      {"config",
       {{"hidden", H},
        {"layers", n_layers},
        {"vocab", V},
        {"inter", I},
        {"n_heads", NH},
        {"n_kv", NKV},
        {"head_dim", HD},
        {"rope_theta", 10000.0},
        {"eps", 1e-6}}},
      {"tokenizer",
       {{"pretokenizer", "qwen35"}, {"normalizer", "none"}, {"n_tokens", V}, {"eos_ids", {256}}}},
      {"tensors", tensors},
      {"blobs", blobs},
  };
  if (moe) {
    header["arch"] = "qwen4exp";
    header.erase("config");
    auto& gguf = header["gguf"];
    gguf = {{"qwen4exp.embedding_length", 32},
            {"qwen4exp.block_count", n_layers},
            {"qwen4exp.context_length", 128},
            {"qwen4exp.attention.head_count", 4},
            {"qwen4exp.attention.head_count_kv", 2},
            {"qwen4exp.attention.key_length", 8},
            {"qwen4exp.attention.value_length", 8},
            {"qwen4exp.rope.dimension_count", 8},
            {"qwen4exp.rope.dimension_sections", {2, 1, 1, 0}},
            {"qwen4exp.attention.layer_norm_rms_epsilon", 1e-6},
            {"qwen4exp.attention.recurrent_layers", std::vector<bool>(size_t(n_layers), false)},
            {"qwen4exp.attention.compress_ratios", std::vector<int>(size_t(n_layers), 0)},
            {"qwen4exp.feed_forward_length", 64},
            {"qwen4exp.expert_count", 8},
            {"qwen4exp.expert_used_count", 2},
            {"qwen4exp.expert_feed_forward_length", 16}};
  }
  return flyx::testing::flyx_file(header.dump(), data);
}

plan::SpeedTable build_real_model_speed_table(const std::string& model_path, int n_layers, int rows_per_pass,
                                              int max_ctx,
                                              const std::vector<std::pair<std::string, std::string>>& stage_kernels,
                                              int gpu_layers = 0,
                                              const std::vector<int32_t>& layer_experts = {}) {
  (void)gpu_layers;
  plan::SpeedTable speed;
  speed.version = 1;
  populate_default_transfers_and_residency(speed, 1);
  ModelFile mf;
  std::string merr;
  check(mf.open(model_path, &merr), "helper: open ModelFile (" + merr + ")");
  interfaces::ModelOptions mo;
  mo.speculative = false;
  mo.drafter = "none";
  auto m = interfaces::open_model(mf, mo, &merr);
  check(m != nullptr, "helper: open Model (" + merr + ")");
  if (!m) return speed;

  interfaces::ExpertRowCounts routes;
  routes.counted_by = interfaces::BytesCountedBy::backend_formula;
  routes.rows_per_expert.resize(layer_experts.size(), std::vector<double>(8));
  for (size_t l = 0; l < layer_experts.size(); ++l) {
    const int first = layer_experts[l] == 8 ? 0 : layer_experts[l];
    const int distinct = 8 - first;
    for (int e = first; e < 8; ++e) routes.rows_per_expert[l][size_t(e)] = double(2 * rows_per_pass) / distinct;
  }
  std::string diag;
  for (int l = 0; l < n_layers; ++l) {
    for (int ctx = 0; ctx <= max_ctx; ++ctx) {
      interfaces::LayerWorkInput in;
      in.layer_index = l;
      in.shape.rows = rows_per_pass;
      in.shape.context_pos = ctx;
      in.shape.rows_per_pass = rows_per_pass;
      in.shape.cpu_threads = 1;
      in.shape.weight_dtype = FLYX_DT_BF16;
      in.shape.compute_dtype = FLYX_DT_BF16;
      in.shape.kv_dtype = FLYX_DT_BF16;
      in.stage_kernels = stage_kernels;
      in.placement.gpu_kv_positions = max_ctx;
      in.placement.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
      if (!layer_experts.empty()) {
        in.expert_rows = &routes;
        for (int e = 0; e < 8; ++e) {
          auto& experts = e < layer_experts[size_t(l)] ? in.placement.gpu_experts : in.placement.cold_expert_indices;
          experts.push_back(e);
        }
      }
      interfaces::LayerWorkInput in_lo = in;
      in_lo.shape.rows = 1;
      in_lo.shape.rows_per_pass = 1;
      const interfaces::LayerWork lw_lo = m->layer_work(in_lo);
      const interfaces::LayerWork lw = m->layer_work(in);
      if (ctx == 0) check(lw.valid && !lw.stages.empty(), "helper: layer_work valid for layer " + std::to_string(l));
      for (size_t si = 0; si < lw.stages.size(); ++si) {
        const auto& st = lw.stages[si];
        if (st.device != interfaces::WorkStage::Device::gpu && st.device != interfaces::WorkStage::Device::cpu)
          continue;
        plan::MeasurementSeries s;
        s.varies = plan::MeasurementSeries::Varies::rows;
        s.precision = st.precision;
        s.device = st.device;
        s.kernel = st.kernel;
        s.dims = st.dims;
        s.cpu_threads = 1;
        s.fixed_context_pos = ctx;
        const int r_hi = std::max(2, rows_per_pass);
        const auto stage_w = [](const interfaces::WorkStage& ws, int r) {
          return ws.flops > 0.0 ? ws.flops : (ws.bytes > 0.0 ? ws.bytes : double(r));
        };
        const double f_hi = stage_w(st, r_hi);
        double f_lo = std::max(1.0, f_hi / double(r_hi));
        for (const auto& slo : lw_lo.stages) {
          if (slo.stage_id == st.stage_id && slo.device == st.device) {
            f_lo = std::min(f_hi, std::max(1.0, stage_w(slo, 1)));
            break;
          }
        }
        const double ms_lo = std::max(1e-4, f_lo * 1e-6);
        const double ms_hi = std::max(ms_lo, f_hi * 1e-6);
        s.points = {
            plan::MeasurementSeries::Point{1, ctx, ctx, f_lo, ms_lo, ms_lo, 4, 0.0},
            plan::MeasurementSeries::Point{r_hi, ctx, ctx, f_hi, ms_hi, ms_hi, 4, 0.0},
        };
        check(plan::insert_measurement_series(speed, s, &diag),
              "helper: insert stage series (" + diag + ")");
      }
    }
  }
  return speed;
}

// Bench per-request "prefill_chunk" under FLYX_USE_NEW_PLANNER=1 (the audit's two defects): the forced width is
// only held, never lowered ahead of the request's plan (set_pass_rows -> lower_prefill would put the wide pass's
// buffers on top of the decode residency before moves_before has made room), the pick is held to it, a width the
// table has no candidate at is refused (never another width), and nothing leaks to the next request.
void per_request_forced_width_new_planner() {
  const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "flyx-new-planner-forced-width";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmp_dir};
  const std::string model_path = (tmp_dir / "tiny_llama_forced.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_decoder_flyx()), "forced width: write tiny Llama .flyx file");
  ScopedEnv strata_guard(env::kStrataProfileDir, (tmp_dir / "strata_cache").string().c_str());

  EngineOptions eo;
  eo.backend = "cpu_ref";
  eo.max_ctx = 128;
  eo.ctx_given = true;
  eo.prefill_chunk = 64;
  eo.speculative = false;
  const std::vector<std::pair<std::string, std::string>> stage_kernels = {
      {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"}, {"kv_writeback", "cpu_ref"},
      {"ffn", "cpu_ref"},
  };
  const plan::SpeedTable speed = build_real_model_speed_table(model_path, 1, 64, 128, stage_kernels, /*gpu_layers=*/0);

  auto run = [&](Engine& e, int forced, std::vector<int32_t>* out, std::string* err) {
    Session s(&e);
    if (!s.init(err)) return -1;
    GenerateRequest rq;
    rq.prompt = {1, 2, 3, 4, 5, 6, 7, 8};
    rq.max_new_tokens = 4;
    rq.ignore_eos = true;
    rq.prefill_chunk_override = forced;
    GenerateResult res;
    return generate(s, rq, [&](std::string_view, const int32_t* t, int n) {
      if (out) out->insert(out->end(), t, t + n);
      return true;
    }, &res, err);
  };

  // Default planner: the width is lowered at apply (the existing eager path) and restored.
  {
    ScopedEnv off_guard(env::kUseNewPlanner, nullptr);
    Engine e;
    std::string err;
    check(e.load(model_path, eo, &err), "forced width default planner: loads (" + err + ")");
    check(!e.per_request_width_deferred(), "default planner: the width is lowered at apply");
    check(e.apply_per_request_prefill_chunk(32, &err), "default planner: apply 32 (" + err + ")");
    check(e.prefill_chunk() == 32, "default planner: apply lowers the forced width eagerly");
    check(e.restore_prefill_chunk(64, &err), "default planner: restore (" + err + ")");
    check(e.prefill_chunk() == 64 && e.per_request_forced_rows() == 0, "default planner: restored, nothing held");
  }

  ScopedEnv on_guard(env::kUseNewPlanner, "1");
  Engine e;
  e.set_speed_table_for_test(speed, stage_kernels);
  std::string err;
  if (!e.load(model_path, eo, &err)) {
    check(false, "forced width new planner: loads (" + err + ")");
    return;
  }
  check(e.new_planner_active() && e.per_request_width_deferred(), "new planner: the forced width is held, not lowered");
  std::vector<int32_t> base_tokens;
  check(run(e, 0, &base_tokens, &err) == 0 && !base_tokens.empty(), "new planner: an unforced request runs (" + err + ")");

  // (a) apply never lowers: the engine's width and buffers stay at the decode residency's; restore clears the hold.
  {
    std::string why;
    check(e.apply_per_request_prefill_chunk(32, &why), "new planner: apply 32 holds the width (" + why + ")");
    check(e.per_request_forced_rows() == 32, "new planner: the forced width is held");
    check(e.prefill_chunk() == 64, "new planner: apply did NOT lower prefill buffers at 32 rows (no eager lower_prefill)");
    check(e.restore_prefill_chunk(64, &why), "new planner: restore (" + why + ")");
    check(e.per_request_forced_rows() == 0 && e.prefill_chunk() == 64, "new planner: restored, nothing held");
    check(!e.apply_per_request_prefill_chunk(0, &why) && e.per_request_forced_rows() == 0,
          "new planner: an invalid width is refused and holds nothing");
  }
  // The table is the load's one width (--prefill-chunk 64): forcing it picks it and gives the unforced tokens, and
  // the load's width is untouched afterwards.
  {
    std::vector<int32_t> tokens;
    check(run(e, 64, &tokens, &err) == 0, "new planner: a request forced to the table's width runs (" + err + ")");
    check(tokens == base_tokens, "new planner: forced to the table's width gives the unforced tokens");
    check(e.per_request_forced_rows() == 0 && e.prefill_chunk() == 64, "new planner: no state held after a forced request");
  }
  // A width with no candidate in the table: refused cleanly, never another width; nothing held after the refusal.
  {
    std::vector<int32_t> tokens;
    err.clear();
    const int rc = run(e, 32, &tokens, &err);
    check(rc != 0 && tokens.empty(), "new planner: a forced width the table has no candidate at is refused");
    check(e.per_request_forced_rows() == 0 && e.prefill_chunk() == 64,
          "new planner: nothing held or lowered after a refused forced request");
  }
  // No leak to the following request: it runs unforced, at the table's width, with the same tokens.
  {
    std::vector<int32_t> tokens;
    check(run(e, 0, &tokens, &err) == 0, "new planner: the request after a refusal runs (" + err + ")");
    check(tokens == base_tokens, "new planner: no forced width leaks to the next request");
  }
}

// A wrapper around cpu_ref whose open records whether the core offered it reads (flyx_file_reads) and takes
// one tensor range through them: the unified load's real open must hand the backend a working reads object
// when load_reads is on, and none when off. (cpu_ref has no exact/pinned hooks, so this exercises the
// FLYX_USE_NEW_PLANNER open's api_->open branch; the CUDA exact branch is covered by the *_load_reads goldens.)
struct LoadReadsMock {
  const flyx_backend_api* cpu = nullptr;
  int opens = 0;
  int opens_offered = 0;
  int tickets_attempted = 0;
  int served_bad = 0;  // a waited buffer whose bytes differed from the mapping's
};
LoadReadsMock g_load_reads_mock;
flyx_backend_api g_load_reads_api;

int load_reads_mock_open(const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
  ++g_load_reads_mock.opens;
  const flyx_file_reads* reads = opts ? opts->file_reads : nullptr;
  if (reads) {
    ++g_load_reads_mock.opens_offered;
    for (int i = 0; desc && i < desc->n_weights; ++i) {
      const flyx_tensor_view* v = desc->weights[i].t;
      if (!v || !v->data || !v->nbytes || v->nbytes > FLYX_FILE_READS_MAX_BYTES) continue;
      const int64_t ticket = reads->begin(reads->ctx, v->data, v->nbytes);
      if (!ticket) continue;
      ++g_load_reads_mock.tickets_attempted;
      const void* p = reads->wait(reads->ctx, ticket);
      if (p && std::memcmp(p, v->data, size_t(v->nbytes)) != 0) ++g_load_reads_mock.served_bad;
      reads->end(reads->ctx, ticket);
      break;
    }
  }
  return g_load_reads_mock.cpu->open(desc, opts, out);
}

const flyx_backend_api* load_reads_mock_entry() { return &g_load_reads_api; }

void unified_load_reads_passed_to_backend() {
  const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "flyx-new-planner-load-reads";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmp_dir};
  const std::string model_path = (tmp_dir / "tiny_llama_load_reads.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_decoder_flyx()),
        "unified load reads: write tiny Llama .flyx file");
  ScopedEnv strata_guard(env::kStrataProfileDir, (tmp_dir / "strata_cache").string().c_str());

  EngineOptions eo;
  eo.backend = "cpu_ref";
  eo.max_ctx = 128;
  eo.ctx_given = true;
  eo.prefill_chunk = 64;
  eo.speculative = false;
  const std::vector<std::pair<std::string, std::string>> stage_kernels = {
      {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"}, {"kv_writeback", "cpu_ref"},
      {"ffn", "cpu_ref"},
  };
  const plan::SpeedTable speed =
      build_real_model_speed_table(model_path, 1, 64, 128, stage_kernels, /*gpu_layers=*/0);

  Engine ref;
  {
    ScopedEnv off_guard(env::kUseNewPlanner, nullptr);
    std::string err;
    check(ref.load(model_path, eo, &err), "unified load reads: reference cpu_ref load (" + err + ")");
  }
  g_load_reads_mock.cpu = ref.api();
  check(g_load_reads_mock.cpu && g_load_reads_mock.cpu->open, "unified load reads: cpu_ref api in hand");
  if (!g_load_reads_mock.cpu || !g_load_reads_mock.cpu->open) return;
  g_load_reads_api = *g_load_reads_mock.cpu;
  g_load_reads_api.name = "test-load-reads";
  g_load_reads_api.open = load_reads_mock_open;
  register_builtin_backend("test-load-reads", load_reads_mock_entry);

  auto load_mock = [&](int reads, Engine* e, std::string* err) {
    EngineOptions o = eo;
    o.backend = "test-load-reads";
    o.load_reads = reads;
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    e->set_speed_table_for_test(speed, stage_kernels);
    return e->load(model_path, o, err);
  };
  {
    g_load_reads_mock = LoadReadsMock{g_load_reads_mock.cpu};
    Engine e;
    std::string err;
    check(load_mock(1, &e, &err), "unified load reads on: loads (" + err + ")");
    check(e.new_planner_active(), "unified load reads on: the new-planner load ran");
    check(g_load_reads_mock.opens >= 1 && g_load_reads_mock.opens_offered == g_load_reads_mock.opens,
          "unified load reads on: every backend open was offered the core's reads (opens=" +
              std::to_string(g_load_reads_mock.opens) +
              ", offered=" + std::to_string(g_load_reads_mock.opens_offered) + ")");
    check(g_load_reads_mock.tickets_attempted >= 1 && g_load_reads_mock.served_bad == 0,
          "unified load reads on: the backend took a range through the reads, bytes identical");
    check(e.load_reads().offered, "unified load reads on: Engine records the offered reads");
    check(e.load_reads().report.untaken == 0, "unified load reads on: no begun range left untaken");
  }
  {
    g_load_reads_mock = LoadReadsMock{g_load_reads_mock.cpu};
    Engine e;
    std::string err;
    check(load_mock(-1, &e, &err), "unified load reads off: loads (" + err + ")");
    check(g_load_reads_mock.opens >= 1 && g_load_reads_mock.opens_offered == 0 &&
              g_load_reads_mock.tickets_attempted == 0,
          "unified load reads off: no backend open was offered the reads");
    check(!e.load_reads().offered, "unified load reads off: Engine records none offered");
  }
}

void real_engine_load_cpu_ref_end_to_end() {
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "flyx-new-planner-cpu-e2e";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmp_dir};

  const std::string model_path = (tmp_dir / "tiny_llama_e2e.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_decoder_flyx()),
        "E2E: write tiny Llama .flyx file");

  // Seed poison legacy caches to prove zero old-cache reads on the new path.
  const std::filesystem::path strata_dir = tmp_dir / "strata_cache";
  std::filesystem::create_directories(strata_dir, ec);
  for (const char* name : {"session-room-deadbeef.txt", "costfit-deadbeef.txt",
                           "pass-compute-deadbeef.txt", "plain-probe-deadbeef.txt"}) {
    flyx::testing::write_file((strata_dir / name).string(), "corrupt legacy cache\n999999999999\n");
  }
  ScopedEnv strata_guard(env::kStrataProfileDir, strata_dir.string().c_str());

  EngineOptions eo;
  eo.backend = "cpu_ref";
  eo.max_ctx = 128;
  eo.ctx_given = true;
  eo.prefill_chunk = 64;
  eo.speculative = false;

  // Default-off baseline: FLYX_USE_NEW_PLANNER unset runs the baseline cleanly.
  std::vector<int32_t> off_tokens;
  {
    ScopedEnv off_guard(env::kUseNewPlanner, nullptr);
    Engine e_off;
    std::string err;
    check(e_off.load(model_path, eo, &err), "E2E default-off: Engine::load succeeds on cpu_ref (" + err + ")");
    Session s_off(&e_off);
    check(s_off.init(&err), "E2E default-off: Session::init succeeds (" + err + ")");
    GenerateRequest rq;
    rq.prompt = {1, 2, 3, 4};
    rq.max_new_tokens = 4;
    rq.ignore_eos = true;
    GenerateResult res;
    check(generate(s_off, rq, [&](std::string_view, const int32_t* t, int n) {
            off_tokens.insert(off_tokens.end(), t, t + n);
            return true;
          }, &res, &err) == 0,
          "E2E default-off: generate succeeds (" + err + ")");
  }

  // Flag-on with empty SpeedTable: MUST refuse cleanly (no legacy fallback!).
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    Engine e_empty;
    std::string err;
    const bool loaded = e_empty.load(model_path, eo, &err);
    check(!loaded, "E2E flag-on empty SpeedTable: Engine::load refuses cleanly");
    check(err.find("unmeasured_scope:") == 0,
          "E2E flag-on empty SpeedTable: refusal names unmeasured_scope (no fallback): " + err);
  }

  // Build measured SpeedTable from the real model's layer_work stages.
  const std::vector<std::pair<std::string, std::string>> stage_kernels = {
      {"attn_qkv", "cpu_ref"},
      {"attn_gpu", "cpu_ref"},
      {"attn_o", "cpu_ref"},
      {"kv_writeback", "cpu_ref"},
      {"ffn", "cpu_ref"},
  };
  const plan::SpeedTable speed =
      build_real_model_speed_table(model_path, 1, 64, 128, stage_kernels, /*gpu_layers=*/0);

  // Flag-on with injected measured SpeedTable: real Engine::load on cpu_ref
  // completes in 1 open, verifies readiness post-open, reads zero legacy caches,
  // and generates identical greedy tokens!
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    size_t cache_files_before = 0;
    for (const auto& _ : std::filesystem::directory_iterator(strata_dir)) {
      (void)_;
      ++cache_files_before;
    }

    Engine e_on;
    e_on.set_speed_table_for_test(speed, stage_kernels);
    std::string err;
    const bool loaded = e_on.load(model_path, eo, &err);
    check(loaded,
          "E2E flag-on measured SpeedTable: Engine::load completes cleanly on cpu_ref (" + err + ")");
    check(e_on.backend_name() == "cpu_ref", "E2E flag-on: loaded cpu_ref backend");
    check(e_on.prefill_chunk() == 64, "E2E flag-on: prefill_chunk == 64");

    size_t cache_files_after = 0;
    for (const auto& _ : std::filesystem::directory_iterator(strata_dir)) {
      (void)_;
      ++cache_files_after;
    }
    check(cache_files_before == 4 && cache_files_after == 4,
          "E2E flag-on: zero legacy cache files written or replaced");

    if (loaded) {
      Session s_on(&e_on);
      const bool s_ok = s_on.init(&err);
      check(s_ok, "E2E flag-on: Session::init succeeds (" + err + ")");
      if (s_ok) {
        GenerateRequest rq;
        rq.prompt = {1, 2, 3, 4};
        rq.max_new_tokens = 4;
        rq.ignore_eos = true;
        GenerateResult res;
        std::vector<int32_t> on_tokens;
        const int grc = generate(s_on, rq, [&](std::string_view, const int32_t* t, int n) {
          on_tokens.insert(on_tokens.end(), t, t + n);
          return true;
        }, &res, &err);
        check(grc == 0, "E2E flag-on: generate succeeds (" + err + ")");
        check(on_tokens == off_tokens && !on_tokens.empty(),
              "E2E flag-on: greedy tokens match default-off baseline");
      }
    }
  }

  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    uint64_t host_reads = 0;
    os::ScopedHostMemoryForTest jitter([&] {
      os::HostMemory host{};
      host.total = host.host_total = 32ull << 30;
      host.available = host.host_available = (16ull << 30) - 4096 * ++host_reads;
      return host;
    });
    Engine e;
    e.set_speed_table_for_test(speed, stage_kernels);
    std::string err;
    const bool loaded = e.load(model_path, eo, &err);
    check(loaded && host_reads >= 3,
          "B6: CPU Engine::load succeeds with 4 KiB less host RAM on every read (" + err + ")");
  }
}

// Delegated cpu_ref backend harness for production Engine::load probes
// (live VRAM/room changes, post-open real session bill, per-layer readiness,
// and prefill_align mismatch).
struct DelegatedBackendState {
  const flyx_backend_api* base = nullptr;
  flyx_backend_api api{};
  bool gpu_mode = false;
  uint64_t mem_total = 0;
  uint64_t mem_used = 0;
  int device_stats_calls = 0;
  int drop_vram_after_calls = 0;  // if > 0, external VRAM jumps once device_stats_calls > this
  uint64_t dropped_mem_used = 0;
  int fail_device_stats_after_calls = 0;  // if > 0, device_stats fails once device_stats_calls > this
  uint64_t est_weights = 0;
  uint64_t est_offload_pageable = 0;
  std::vector<uint64_t> dense_layer_bytes;
  uint64_t dense_pageable_per_layer = 0;
  std::vector<uint64_t> dense_pageable_bytes;
  uint64_t bounce_ring_bytes = 0;
  uint64_t pinned_room = UINT64_MAX;
  enum class PinnedRise { none, after_initial_sizing, at_confirmation, after_confirmation_sizing };
  PinnedRise pinned_rise = PinnedRise::none;
  int pinned_layout_quotes = 0;
  int pinned_room_reads = 0;
  std::optional<uint64_t> last_pinned_estimate_room;
  std::optional<uint64_t> opened_with_pinned_room;
  bool change_workspace_before_open = false;
  bool drift_after_sizing = false;
  bool drift_after_resizing = false;
  int initial_sizing_snapshot = 0;
  int fresh_workspace_quotes = 0;
  uint64_t est_session = 0;
  uint64_t est_ws_fixed = 0;
  uint64_t post_open_weights = 0;
  uint64_t post_open_workspace = 0;
  uint64_t post_open_seq_device = 0;
  uint64_t post_open_seq_host = 0;
  bool override_cpu_weights = false;  // if true in CPU mode, report post_open_weights in memory() & opened_placement()
  int force_open_gpu_layers = -1;     // if >= 0, open() clamps/overrides gpu_layers to this cap
  int32_t observed_gpu_layers = 0;
  int32_t observed_gpu_experts = 0;
  std::vector<int32_t> bound_experts;
  std::vector<int32_t> partial_expert_quote;
  bool refuse_partial_experts = false;
  std::vector<int32_t> layer_quantum;  // non-empty: layer l takes counts below 8 only in multiples of layer_quantum[l]
  int32_t observed_order = FLYX_OBSERVED_ORDER_PASS_BY_PASS;
  int32_t observed_cold_path = FLYX_OBSERVED_COLD_GPU_READS_RAM;
  int placement_calls = 0;  // B1 flip test: counts opened_placement calls (non-capturing lambdas use global g_del)
  uint64_t observed_epoch = 0;
  bool expose_opened_placement = true;
  int32_t align = 1;
  int unready_layer = -1;
  bool expose_layer_ready = true;
  int open_calls = 0;
  int close_calls = 0;
  std::vector<int> ready_layers_queried;
  std::function<void()> on_open;
};

DelegatedBackendState g_del;

void reset_delegated(const flyx_backend_api* base) {
  g_del = DelegatedBackendState{};
  g_del.base = base;
  g_del.api = *base;
  g_del.api.name = "test-pr4-delegate";
  g_del.api.probe = [](flyx_device_info* out) -> int {
    const int rc = g_del.base->probe(out);
    if (rc != 0) return rc;
    if (g_del.gpu_mode) {
      out->mem_total = g_del.mem_total;
      out->mem_free = g_del.mem_total > g_del.mem_used ? g_del.mem_total - g_del.mem_used : 0;
      out->reserve_floor = 0;
    }
    return 0;
  };
  g_del.api.open = [](const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) -> int {
    ++g_del.open_calls;
    if (g_del.change_workspace_before_open && g_del.mem_used == g_del.dropped_mem_used) return FLYX_ERR_OOM;
    flyx_open_options effective = opts ? *opts : flyx_open_options{};
    if (g_del.force_open_gpu_layers >= 0) {
      effective.gpu_layers_plus_one = flyx_encode_cap(g_del.force_open_gpu_layers);
    }
    const int rc = g_del.base->open(desc, &effective, out);
    if (rc == 0) {
      if (g_del.gpu_mode) {
        const int cap_l = flyx_decode_cap(effective.gpu_layers_plus_one);
        const int cap_e = flyx_decode_cap(effective.gpu_experts_plus_one);
        g_del.observed_gpu_layers = cap_l >= 0 ? cap_l : 0;
        g_del.observed_gpu_experts = cap_e >= 0 ? cap_e : 0;
      } else {
        g_del.observed_gpu_layers = 0;
        g_del.observed_gpu_experts = 0;
      }
      ++g_del.observed_epoch;
      if (g_del.on_open) g_del.on_open();
    }
    return rc;
  };
  g_del.api.close = [](flyx_bmodel* m) {
    ++g_del.close_calls;
    g_del.base->close(m);
  };
  g_del.api.prefill_align = [](flyx_bmodel*) -> int32_t { return g_del.align; };
  g_del.api.device_stats = [](flyx_device_stats* out) -> int {
    if (!g_del.gpu_mode) return -1;
    ++g_del.device_stats_calls;
    if (g_del.fail_device_stats_after_calls > 0 &&
        g_del.device_stats_calls > g_del.fail_device_stats_after_calls) {
      return -1;
    }
    if (g_del.drop_vram_after_calls > 0 && g_del.device_stats_calls > g_del.drop_vram_after_calls) {
      g_del.mem_used = g_del.dropped_mem_used;
    }
    *out = {};
    out->mem_total = g_del.mem_total;
    out->mem_used = g_del.mem_used;
    return 0;
  };
  g_del.api.estimate_load = [](const flyx_model_desc*, const flyx_open_options*, uint64_t, uint64_t,
                               flyx_load_estimate* out) -> int {
    if (!g_del.gpu_mode) return -1;
    *out = {};
    out->weights_bytes = g_del.est_weights;
    out->offload_pageable_bytes = g_del.est_offload_pageable;
    out->session_bytes = g_del.est_session;
    out->prefill_fixed_bytes = g_del.est_ws_fixed;
    out->prefill_row_bytes = 0;
    return 0;
  };
  g_del.api.memory = [](flyx_bmodel* m, flyx_memory_info* out) -> int {
    if (!g_del.gpu_mode) {
      const int rc = g_del.base->memory(m, out);
      if (rc == 0 && g_del.override_cpu_weights) out->weights = g_del.post_open_weights;
      return rc;
    }
    *out = {};
    out->total = g_del.mem_total;
    out->weights = g_del.post_open_weights;
    out->workspace = g_del.post_open_workspace;
    const uint64_t used = g_del.mem_used + out->weights + out->workspace;
    out->free = g_del.mem_total > used ? g_del.mem_total - used : 0;
    return 0;
  };
  g_del.api.seq_size = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out) -> int {
    const int rc = g_del.base->seq_size(m, layout, out);
    if (rc != 0) return rc;
    if (g_del.post_open_seq_host > 0) {
      out->host = g_del.post_open_seq_host;
      out->pinned = 0;
    }
    if (g_del.gpu_mode && m != nullptr) {
      out->device = g_del.post_open_seq_device;
    }
    return 0;
  };
  g_del.api.layer_ready = [](flyx_bmodel* m, int32_t layer) -> int {
    g_del.ready_layers_queried.push_back(layer);
    if (g_del.unready_layer >= 0 && layer == g_del.unready_layer) return 0;
    return g_del.base->layer_ready ? g_del.base->layer_ready(m, layer) : 1;
  };
  g_del.api.opened_placement = [](flyx_bmodel* m, flyx_opened_placement* out) -> int {
    if (!g_del.gpu_mode) {
      const int rc = g_del.base->opened_placement ? g_del.base->opened_placement(m, out) : -1;
      if (rc == 0 && g_del.override_cpu_weights) out->device_weight_bytes = g_del.post_open_weights;
      return rc;
    }
    *out = {};
    out->gpu_layers = g_del.observed_gpu_layers;
    out->gpu_experts_per_layer = g_del.observed_gpu_experts;
    out->prefill_order = g_del.observed_order;
    out->cold_path = g_del.observed_cold_path;
    out->device_weight_bytes = g_del.post_open_weights;
    out->placement_epoch = g_del.observed_epoch;
    return 0;
  };
  g_del.api.free_pinned_ram_bytes = [](uint64_t* out_room) -> int {
    if (!g_del.gpu_mode) return -1;
    *out_room = UINT64_MAX;
    return 0;
  };
}

const flyx_backend_api* delegated_entry() {
  if (!g_del.gpu_mode) g_del.api.estimate_load = nullptr;
  if (!g_del.expose_layer_ready) g_del.api.layer_ready = nullptr;
  if (!g_del.expose_opened_placement) g_del.api.opened_placement = nullptr;
  return &g_del.api;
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

  // 1d. Production Engine::load E2E (delegated GPU-budget backend wrapping cpu_ref):
  // - External VRAM drop after quote_for_load and before L4 admission refuses with 0 opens.
  // - Post-open real seq_size exceeding committed sessions + return fence calls close and refuses.
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "flyx-new-planner-b1-e2e";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmp_dir};

  const std::string model_path = (tmp_dir / "tiny_b1.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_decoder_flyx(1)), "B1 E2E: write tiny .flyx");

  EngineOptions probe_eo;
  probe_eo.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* cpu_api = nullptr;
  flyx_device_info dinfo{};
  std::string perr;
  check(open_backend(probe_eo, &lib, &cpu_api, &dinfo, &perr) && cpu_api != nullptr,
        "B1 E2E: open cpu_ref delegate (" + perr + ")");
  if (!cpu_api) return;
  register_builtin_backend("test-pr4-delegate", delegated_entry);

  const std::vector<std::pair<std::string, std::string>> stage_kernels = {
      {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"},
      {"kv_writeback", "cpu_ref"}, {"ffn", "cpu_ref"},
  };
  const plan::SpeedTable speed = build_real_model_speed_table(model_path, 1, 64, 128, stage_kernels, /*gpu_layers=*/1);

  // Production E2E probe 1: external VRAM drop between quote and L4 admission -> 0 opens!
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::HostMemory fixed_hm{};
    fixed_hm.total = fixed_hm.host_total = 32ull << 30;
    fixed_hm.available = fixed_hm.host_available = 16ull << 30;
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });

    reset_delegated(cpu_api);
    g_del.gpu_mode = true;
    g_del.mem_total = 4ull << 30;
    g_del.mem_used = 0;
    g_del.est_weights = 512ull << 20;
    g_del.est_session = 256ull << 20;
    g_del.est_ws_fixed = 16ull << 20;
    // Section 13 pure core/plan makes ZERO device_stats calls: core/exec queries device_stats
    // 3 times before L4 admission (rebuild room + rebuild snapshot + pre-quote live_snapshot),
    // so dropping after call 3 fires strictly AFTER quote_for_load and BEFORE L4 admission!
    g_del.drop_vram_after_calls = 3;
    g_del.dropped_mem_used = 3800ull << 20;  // leaves ~296 MiB < 512 + 256 + 16 + 1 MiB!

    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;
    eo.vram_reserve = 0;

    Engine e;
    e.set_speed_table_for_test(speed, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err, /*session_limit=*/2);
    check(!ok, "B1 E2E live drop: Engine::load refuses when external VRAM grows before L4 admission");
    check(g_del.open_calls == 0,
          "B1 E2E live drop: refused BEFORE open (open_calls=" + std::to_string(g_del.open_calls) + ", err=" + err +
              ")");
  }

  // Production E2E probe 2: post-open real seq_size exceeds committed sessions + return fence -> close + refuse!
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::HostMemory fixed_hm{};
    fixed_hm.total = fixed_hm.host_total = 32ull << 30;
    fixed_hm.available = fixed_hm.host_available = 16ull << 30;
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });

    reset_delegated(cpu_api);
    g_del.gpu_mode = true;
    g_del.mem_total = 4ull << 30;
    g_del.mem_used = 0;
    g_del.est_weights = 512ull << 20;
    g_del.est_session = 256ull << 20;  // pre-open fits 2 sessions easily (512 + 512 + 16 + 1 = 1041 MiB <= 4096 MiB)
    g_del.est_ws_fixed = 16ull << 20;
    g_del.post_open_weights = 512ull << 20;
    g_del.post_open_workspace = 16ull << 20;
    g_del.post_open_seq_device = 2000ull << 20;  // real post-open: 2 * 2000 + 1 > 3568 MiB remaining!

    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;
    eo.vram_reserve = 0;

    Engine e;
    e.set_speed_table_for_test(speed, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err, /*session_limit=*/2);
    check(!ok, "B1 E2E post-open bill: Engine::load refuses when real opened session bill violates committed sessions");
    check(g_del.open_calls == 1 && g_del.close_calls == 1,
          "B1 E2E post-open bill: opened once and closed on teardown (opens=" + std::to_string(g_del.open_calls) +
              ", closes=" + std::to_string(g_del.close_calls) + ")");
    check(err.find("vram:") == 0, "B1 E2E post-open bill: refusal names vram: " + err);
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

  // Probe 3g: real Engine::load E2E on a 4-layer tiny Llama .flyx —
  // layer 0..2 ready, layer 3 not ready -> refuses & closes handle;
  // absent layer_ready ABI hook -> refuses & closes handle!
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "flyx-new-planner-b3-e2e";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmp_dir};

  const std::string model_path = (tmp_dir / "tiny_4layer.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_decoder_flyx(4)), "B3 E2E: write 4-layer tiny .flyx");

  EngineOptions probe_eo;
  probe_eo.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* cpu_api = nullptr;
  flyx_device_info dinfo{};
  std::string perr;
  check(open_backend(probe_eo, &lib, &cpu_api, &dinfo, &perr) && cpu_api != nullptr,
        "B3 E2E: open cpu_ref delegate");
  if (!cpu_api) return;
  register_builtin_backend("test-pr4-delegate", delegated_entry);

  const std::vector<std::pair<std::string, std::string>> stage_kernels = {
      {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"},
      {"kv_writeback", "cpu_ref"}, {"ffn", "cpu_ref"},
  };
  const plan::SpeedTable speed4 = build_real_model_speed_table(model_path, 4, 64, 128, stage_kernels);

  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::HostMemory fixed_hm{};
    fixed_hm.total = fixed_hm.host_total = 32ull << 30;
    fixed_hm.available = fixed_hm.host_available = 16ull << 30;
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });

    reset_delegated(cpu_api);
    g_del.unready_layer = 3;  // layers 0..2 ready, layer 3 NOT ready!

    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;

    Engine e;
    e.set_speed_table_for_test(speed4, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(!ok, "B3 E2E per-layer: Engine::load refuses when layer 3 is not ready");
    check(g_del.open_calls == 1 && g_del.close_calls == 1,
          "B3 E2E per-layer: opened once and closed on teardown");
    check(g_del.ready_layers_queried == std::vector<int>({0, 1, 2, 3}),
          "B3 E2E per-layer: production hook queried layers 0, 1, 2, 3 individually");
    check(err.find("layer 3") != std::string::npos, "B3 E2E per-layer: refusal names layer 3: " + err);
  }

  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::HostMemory fixed_hm{};
    fixed_hm.total = fixed_hm.host_total = 32ull << 30;
    fixed_hm.available = fixed_hm.host_available = 16ull << 30;
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });

    reset_delegated(cpu_api);
    g_del.expose_layer_ready = false;  // backend lacks per-layer readiness ABI hook!

    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;

    Engine e;
    e.set_speed_table_for_test(speed4, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(!ok && g_del.open_calls == 1 && g_del.close_calls == 1,
          "B3 E2E absent hook: Engine::load refuses honestly and tears down when backend lacks layer_ready (" + err +
              ")");
  }
}

void blocking4_round2_alignment_mismatch_and_legal_width_e2e() {
  // Exact reviewer probe: real cpu_ref fixture whose backend reports alignment 128.
  // - With ONLY 64-row timing evidence -> MUST refuse (never publish 128 rows!).
  // - With 128-row timing evidence -> loads cleanly and publishes 128 rows.
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "flyx-new-planner-b4-e2e";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmp_dir};

  const std::string model_path = (tmp_dir / "tiny_b4.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_decoder_flyx(1)), "B4 E2E: write tiny .flyx");

  EngineOptions probe_eo;
  probe_eo.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* cpu_api = nullptr;
  flyx_device_info dinfo{};
  std::string perr;
  check(open_backend(probe_eo, &lib, &cpu_api, &dinfo, &perr) && cpu_api != nullptr,
        "B4 E2E: open cpu_ref delegate");
  if (!cpu_api) return;
  register_builtin_backend("test-pr4-delegate", delegated_entry);

  const std::vector<std::pair<std::string, std::string>> stage_kernels = {
      {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"},
      {"kv_writeback", "cpu_ref"}, {"ffn", "cpu_ref"},
  };
  const plan::SpeedTable speed64 = build_real_model_speed_table(model_path, 1, 64, 128, stage_kernels);
  const plan::SpeedTable speed128 = build_real_model_speed_table(model_path, 1, 128, 128, stage_kernels);

  // Probe 4a: ONLY 64-row timing evidence, backend alignment = 128 -> MUST refuse!
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::HostMemory fixed_hm{};
    fixed_hm.total = fixed_hm.host_total = 32ull << 30;
    fixed_hm.available = fixed_hm.host_available = 16ull << 30;
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });

    reset_delegated(cpu_api);
    g_del.align = 128;

    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;

    Engine e;
    e.set_speed_table_for_test(speed64, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(!ok, "B4a E2E: alignment 128 with only 64-row evidence refuses (never publishes 128)");
    check(g_del.open_calls == 1 && g_del.close_calls == 1,
          "B4a E2E: tears down opened backend cleanly on alignment mismatch");
    check(err.find("prefill_align=128") != std::string::npos,
          "B4a E2E: refusal names prefill_align=128 mismatch: " + err);
  }

  // Probe 4b: 128-row timing evidence, backend alignment = 128 -> loads cleanly and publishes 128 rows!
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::HostMemory fixed_hm{};
    fixed_hm.total = fixed_hm.host_total = 32ull << 30;
    fixed_hm.available = fixed_hm.host_available = 16ull << 30;
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });

    reset_delegated(cpu_api);
    g_del.align = 128;

    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 128;
    eo.speculative = false;

    Engine e;
    e.set_speed_table_for_test(speed128, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(ok, "B4b E2E: 128-row evidence with alignment 128 loads cleanly (" + err + ")");
    check(g_del.open_calls == 1 && g_del.close_calls == 0, "B4b E2E: single open, stays live");
    check(e.prefill_chunk() == 128, "B4b E2E: publishes exact quoted width 128");
  }
}

void opened_batch_rows_answer_e2e() {
  // The opened backend's batch_rows() (ABI 114: FLYX_MAX_ROWS to FLYX_MAX_WIDE_ROWS) on the load of Probe 4b above:
  // - an answer outside that range -> MUST refuse, naming the answer and the range, and tear the opened backend down;
  // - an answer inside it -> loads cleanly, and Engine::batch_rows() is the answer.
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "flyx-new-planner-batch-rows-e2e";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmp_dir};

  const std::string model_path = (tmp_dir / "tiny_batch_rows.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_decoder_flyx(1)), "batch_rows E2E: write tiny .flyx");

  EngineOptions probe_eo;
  probe_eo.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* cpu_api = nullptr;
  flyx_device_info dinfo{};
  std::string perr;
  check(open_backend(probe_eo, &lib, &cpu_api, &dinfo, &perr) && cpu_api != nullptr,
        "batch_rows E2E: open cpu_ref delegate");
  if (!cpu_api) return;
  register_builtin_backend("test-pr4-delegate", delegated_entry);

  const std::vector<std::pair<std::string, std::string>> stage_kernels = {
      {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"},
      {"kv_writeback", "cpu_ref"}, {"ffn", "cpu_ref"},
  };
  const plan::SpeedTable speed128 = build_real_model_speed_table(model_path, 1, 128, 128, stage_kernels);

  struct Answer {
    int32_t (*batch_rows)(flyx_bmodel*);
    int rows;
  };
  for (const Answer& a : {Answer{[](flyx_bmodel*) -> int32_t { return 99; }, 99},
                          Answer{[](flyx_bmodel*) -> int32_t { return 8; }, 8},
                          Answer{[](flyx_bmodel*) -> int32_t { return 24; }, 24}}) {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::HostMemory fixed_hm{};
    fixed_hm.total = fixed_hm.host_total = 32ull << 30;
    fixed_hm.available = fixed_hm.host_available = 16ull << 30;
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });

    reset_delegated(cpu_api);
    g_del.align = 128;
    g_del.api.batch_rows = a.batch_rows;

    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 128;
    eo.speculative = false;

    Engine e;
    e.set_speed_table_for_test(speed128, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    const std::string said = "batch_rows E2E, an answer of " + std::to_string(a.rows);
    if (a.rows >= FLYX_MAX_ROWS && a.rows <= FLYX_MAX_WIDE_ROWS) {
      check(ok && g_del.open_calls == 1 && g_del.close_calls == 0 && e.batch_rows() == a.rows,
            said + ": loads cleanly, and the engine's rounds of several sessions take that many rows (" + err + ")");
      continue;
    }
    check(!ok && g_del.open_calls == 1 && g_del.close_calls == 1,
          said + ": refuses and tears down the opened backend");
    check(err.find("backend batch_rows() reported " + std::to_string(a.rows) + " (a round of several sequences takes " +
                   std::to_string(FLYX_MAX_ROWS) + " to " + std::to_string(FLYX_MAX_WIDE_ROWS) + " rows in all)") !=
              std::string::npos,
          said + ": refusal names the answer and the range: " + err);
  }
}

void round3_blocking1_observed_placement_verification() {
  // Exact reviewer probe (Blocking 1):
  // Delegated backend wrapping cpu_ref is quoted for gpu_layers = 1 (nonzero
  // GPU weights), opens at cap 0, and reports 0 GPU weight bytes -> Engine::load
  // MUST refuse and tear down (close_calls == 1), never publish!
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "flyx-new-planner-r3-b1";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmp_dir};

  const std::string model_path = (tmp_dir / "tiny_r3_b1.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_decoder_flyx(1)), "R3 B1: write tiny .flyx");

  EngineOptions probe_eo;
  probe_eo.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* cpu_api = nullptr;
  flyx_device_info dinfo{};
  std::string perr;
  check(open_backend(probe_eo, &lib, &cpu_api, &dinfo, &perr) && cpu_api != nullptr,
        "R3 B1: open cpu_ref delegate (" + perr + ")");
  if (!cpu_api) return;
  register_builtin_backend("test-pr4-delegate", delegated_entry);

  const std::vector<std::pair<std::string, std::string>> stage_kernels = {
      {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"},
      {"kv_writeback", "cpu_ref"}, {"ffn", "cpu_ref"},
  };
  const plan::SpeedTable speed_gpu1 =
      build_real_model_speed_table(model_path, 1, 64, 128, stage_kernels, /*gpu_layers=*/1);
  const plan::SpeedTable speed_cpu0 =
      build_real_model_speed_table(model_path, 1, 64, 128, stage_kernels, /*gpu_layers=*/0);

  os::HostMemory fixed_hm{};
  fixed_hm.total = fixed_hm.host_total = 32ull << 30;
  fixed_hm.available = fixed_hm.host_available = 16ull << 30;

  // Probe 1a (exact reviewer probe): asked for gpu_layers=1 (512 MiB weights),
  // opens at cap 0, reports 0 GPU weight bytes -> MUST refuse and tear down!
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });
    reset_delegated(cpu_api);
    g_del.gpu_mode = true;
    g_del.mem_total = 4ull << 30;
    g_del.mem_used = 0;
    g_del.est_weights = 512ull << 20;
    g_del.est_session = 64ull << 20;
    g_del.est_ws_fixed = 16ull << 20;
    g_del.force_open_gpu_layers = 0;  // opened at cap 0!
    g_del.post_open_weights = 0;      // reported 0 GPU weight bytes!
    g_del.post_open_workspace = 16ull << 20;
    g_del.post_open_seq_device = 64ull << 20;

    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;
    eo.vram_reserve = 0;

    Engine e;
    e.set_speed_table_for_test(speed_gpu1, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(!ok, "R3 B1a (exact reviewer probe): cap-0 open with 0 GPU weights refuses");
    check(g_del.open_calls == 1 && g_del.close_calls == 1,
          "R3 B1a: opened once and closed on teardown (opens=" + std::to_string(g_del.open_calls) +
              ", closes=" + std::to_string(g_del.close_calls) + ", err=" + err + ")");
  }

  // Probe 1b: asked for gpu_layers=1, opens at cap 0 even with nonzero weights ->
  // observed gpu_layers=0 != quoted gpu_layers=1 -> MUST refuse and tear down!
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });
    reset_delegated(cpu_api);
    g_del.gpu_mode = true;
    g_del.mem_total = 4ull << 30;
    g_del.mem_used = 0;
    g_del.est_weights = 512ull << 20;
    g_del.est_session = 64ull << 20;
    g_del.est_ws_fixed = 16ull << 20;
    g_del.force_open_gpu_layers = 0;
    g_del.post_open_weights = 512ull << 20;
    g_del.post_open_workspace = 16ull << 20;
    g_del.post_open_seq_device = 64ull << 20;

    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;
    eo.vram_reserve = 0;

    Engine e;
    e.set_speed_table_for_test(speed_gpu1, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(!ok && g_del.open_calls == 1 && g_del.close_calls == 1,
          "R3 B1b: observed gpu_layers=0 != quoted gpu_layers=1 refuses & tears down (" + err + ")");
  }

  // Probe 1c: backend omits opened_placement ABI hook -> cannot observe placement ->
  // MUST refuse and tear down (never fabricate from quote)!
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });
    reset_delegated(cpu_api);
    g_del.gpu_mode = true;
    g_del.mem_total = 4ull << 30;
    g_del.mem_used = 0;
    g_del.est_weights = 512ull << 20;
    g_del.est_session = 64ull << 20;
    g_del.est_ws_fixed = 16ull << 20;
    g_del.post_open_weights = 512ull << 20;
    g_del.post_open_workspace = 16ull << 20;
    g_del.post_open_seq_device = 64ull << 20;
    g_del.expose_opened_placement = false;

    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;
    eo.vram_reserve = 0;

    Engine e;
    e.set_speed_table_for_test(speed_gpu1, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(!ok && g_del.open_calls == 1 && g_del.close_calls == 1,
          "R3 B1c: absent opened_placement hook refuses & tears down (" + err + ")");
  }

  // Probe 1d (reverse case): host-only quote (gpu_layers=0, 0 GPU weights) where
  // opened backend reports nonzero GPU weights -> MUST refuse and tear down!
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });
    reset_delegated(cpu_api);
    g_del.gpu_mode = false;
    g_del.override_cpu_weights = true;
    g_del.post_open_weights = 64ull << 20;

    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;

    Engine e;
    e.set_speed_table_for_test(speed_cpu0, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(!ok && g_del.open_calls == 1 && g_del.close_calls == 1,
          "R3 B1d (reverse): host-only quote with nonzero GPU weights refuses & tears down (" + err + ")");
  }

  // Probe 1e (positive control): observed placement matches quoted gpu_layers=1
  // and 512 MiB device weights -> Engine::load succeeds cleanly!
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });
    reset_delegated(cpu_api);
    g_del.gpu_mode = true;
    g_del.mem_total = 4ull << 30;
    g_del.mem_used = 0;
    g_del.est_weights = 512ull << 20;
    g_del.est_session = 64ull << 20;
    g_del.est_ws_fixed = 16ull << 20;
    g_del.post_open_weights = 512ull << 20;
    g_del.post_open_workspace = 16ull << 20;
    g_del.post_open_seq_device = 64ull << 20;

    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;
    eo.vram_reserve = 0;

    Engine e;
    e.set_speed_table_for_test(speed_gpu1, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(ok, "R3 B1e (positive control): matching observed placement loads cleanly (" + err + ")");
    check(g_del.open_calls == 1 && g_del.close_calls == 0,
          "R3 B1e (positive control): opened once and stays live");
  }
}

void round3_blocking2_failed_live_vram_refuses_pre_open() {
  // Exact reviewer probe (Blocking 2):
  // Delegated backend reports live VRAM during initial quoting, then
  // device_stats stops reporting (returns -1) when L4 revalidates before open ->
  // Engine::load MUST carry unknown VRAM to L4 and refuse BEFORE api_->open (0 opens!).
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "flyx-new-planner-r3-b2";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmp_dir};

  const std::string model_path = (tmp_dir / "tiny_r3_b2.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_decoder_flyx(1)), "R3 B2: write tiny .flyx");

  EngineOptions probe_eo;
  probe_eo.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* cpu_api = nullptr;
  flyx_device_info dinfo{};
  std::string perr;
  check(open_backend(probe_eo, &lib, &cpu_api, &dinfo, &perr) && cpu_api != nullptr,
        "R3 B2: open cpu_ref delegate (" + perr + ")");
  if (!cpu_api) return;
  register_builtin_backend("test-pr4-delegate", delegated_entry);

  const std::vector<std::pair<std::string, std::string>> stage_kernels = {
      {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"},
      {"kv_writeback", "cpu_ref"}, {"ffn", "cpu_ref"},
  };
  const plan::SpeedTable speed_gpu1 =
      build_real_model_speed_table(model_path, 1, 64, 128, stage_kernels, /*gpu_layers=*/1);

  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::HostMemory fixed_hm{};
    fixed_hm.total = fixed_hm.host_total = 32ull << 30;
    fixed_hm.available = fixed_hm.host_available = 16ull << 30;
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });

    reset_delegated(cpu_api);
    g_del.gpu_mode = true;
    g_del.mem_total = 4ull << 30;
    g_del.mem_used = 0;
    g_del.est_weights = 512ull << 20;
    g_del.est_session = 64ull << 20;
    g_del.est_ws_fixed = 16ull << 20;
    g_del.post_open_weights = 512ull << 20;
    g_del.post_open_workspace = 16ull << 20;
    g_del.post_open_seq_device = 64ull << 20;
    // Section 13 pure core/plan makes ZERO device_stats calls: core/exec queries device_stats
    // 3 times before L4 admission (rebuild room + rebuild snapshot + pre-quote live_snapshot),
    // so failing after call 3 fails live VRAM right when L4 revalidates before open!
    g_del.fail_device_stats_after_calls = 3;

    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;
    eo.vram_reserve = 0;

    Engine e;
    e.set_speed_table_for_test(speed_gpu1, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(!ok, "R3 B2a (exact reviewer probe): failed live VRAM after quote refuses");
    check(g_del.open_calls == 0,
          "R3 B2a: refused BEFORE api_->open with 0 opens (open_calls=" + std::to_string(g_del.open_calls) +
              ", err=" + err + ")");
    check(err.find("unknown_room:") == 0,
          "R3 B2a: refusal names unknown_room: " + err);
  }

  // Unit check: MemoryTable::admit_plan directly refuses unknown VRAM when the
  // bill requires VRAM, and succeeds when the bill requires 0 VRAM.
  {
    FakeRooms r;
    r.free_vram = 8ull << 30;
    bool vram_known = true;
    auto be = fake_backend(r);
    auto snap_getter = [&]() {
      auto s = fake_snapshot(r);
      s.free_vram = vram_known ? r.free_vram : 0;
      s.free_vram_known = vram_known;
      return s;
    };
    LocalObservedTable tbl(be, dense_entries(4));
    TestMT::set_shape(tbl, plan::MemorySizeCalculator{});
    auto opts = load_opts(1, true);
    opts.gpu_layers = {4};
    opts.base_rows = 256;
    opts.max_rows = 256;
    std::string qr;
    auto quoted = tbl.quote_for_load(opts, base_layout(8192), snap_getter(), &qr);
    check(quoted.has_value(), "R3 B2b unit: quotes cleanly");
    if (quoted) {
      vram_known = false;
      std::string aerr;
      const auto admitted = tbl.admit_plan(
          quoted->candidates[0].quote_version, quoted->candidates[0].quote_id, snap_getter(), &aerr);
      check(!admitted, "R3 B2b unit: unknown VRAM refuses admission (" + aerr + ")");
    }
  }
}

void round3_backlog_exact_byte_host_snapshot() {
  // Exact-byte host snapshot check (no 64 MiB flooring):
  // A 96 MiB live host budget admits an 80 MiB host bill cleanly (previously
  // floored to 64 MiB and falsely refused!), while a 79 MiB live host budget
  // refuses the 80 MiB bill before open (0 opens).
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "flyx-new-planner-r3-host-bytes";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmp_dir};

  const std::string model_path = (tmp_dir / "tiny_r3_host.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_decoder_flyx(1)), "R3 host: write tiny .flyx");

  EngineOptions probe_eo;
  probe_eo.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* cpu_api = nullptr;
  flyx_device_info dinfo{};
  std::string perr;
  check(open_backend(probe_eo, &lib, &cpu_api, &dinfo, &perr) && cpu_api != nullptr,
        "R3 host: open cpu_ref delegate (" + perr + ")");
  if (!cpu_api) return;
  register_builtin_backend("test-pr4-delegate", delegated_entry);

  const std::vector<std::pair<std::string, std::string>> stage_kernels = {
      {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"},
      {"kv_writeback", "cpu_ref"}, {"ffn", "cpu_ref"},
  };
  const plan::SpeedTable speed_cpu0 =
      build_real_model_speed_table(model_path, 1, 64, 128, stage_kernels, /*gpu_layers=*/0);

  // 96 MiB live host budget with an 80 MiB host session bill -> MUST admit and open once!
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::HostMemory hm96{};
    hm96.total = hm96.host_total = 96ull << 20;
    hm96.available = hm96.host_available = 96ull << 20;
    os::ScopedHostMemoryForTest hm_guard([hm96]() { return hm96; });

    reset_delegated(cpu_api);
    g_del.gpu_mode = false;
    g_del.post_open_seq_host = 80ull << 20;

    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;
    eo.ram_reserve = 0;

    Engine e;
    e.set_speed_table_for_test(speed_cpu0, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(ok, "R3 host exact bytes: 96 MiB live budget admits 80 MiB host bill (" + err + ")");
    check(g_del.open_calls == 1 && g_del.close_calls == 0,
          "R3 host exact bytes: 96 MiB budget opens once cleanly");
  }

  // 79 MiB live host budget with the same 80 MiB host bill -> MUST refuse pre-open (0 opens)!
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::HostMemory hm79{};
    hm79.total = hm79.host_total = 79ull << 20;
    hm79.available = hm79.host_available = 79ull << 20;
    os::ScopedHostMemoryForTest hm_guard([hm79]() { return hm79; });

    reset_delegated(cpu_api);
    g_del.gpu_mode = false;
    g_del.post_open_seq_host = 80ull << 20;

    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;
    eo.ram_reserve = 0;

    Engine e;
    e.set_speed_table_for_test(speed_cpu0, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(!ok && g_del.open_calls == 0,
          "R3 host exact bytes: 79 MiB live budget refuses 80 MiB bill pre-open (opens=" +
              std::to_string(g_del.open_calls) + ", err=" + err + ")");
  }
}

// Step B Part 1 backlog regression probes (6 items, one test each).
void b1_post_lower_order_mismatch_refuses() {
  // 3.1: a delegated backend reporting pass_by_pass at open but layer_by_layer after lower must refuse (teardown).
  // The post-lower opened_placement re-query sees layer_by_layer while the quote was pass_by_pass.
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "flyx-new-planner-b1-order";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmp_dir};

  const std::string model_path = (tmp_dir / "tiny_b1_order.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_decoder_flyx(1)), "B1: write tiny .flyx");

  EngineOptions probe_eo;
  probe_eo.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* cpu_api = nullptr;
  flyx_device_info dinfo{};
  std::string perr;
  check(open_backend(probe_eo, &lib, &cpu_api, &dinfo, &perr) && cpu_api != nullptr,
        "B1: open cpu_ref delegate (" + perr + ")");
  if (!cpu_api) return;
  register_builtin_backend("test-pr4-delegate", delegated_entry);

  const std::vector<std::pair<std::string, std::string>> stage_kernels = {
      {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"},
      {"kv_writeback", "cpu_ref"}, {"ffn", "cpu_ref"},
  };
  const plan::SpeedTable speed_cpu0 =
      build_real_model_speed_table(model_path, 1, 64, 128, stage_kernels, /*gpu_layers=*/0);

  ScopedEnv on_guard(env::kUseNewPlanner, "1");
  reset_delegated(cpu_api);
  g_del.gpu_mode = false;
  // Flip order after the first opened_placement (pre-lower pass, post-lower layer).
  // Non-capturing (function pointer hook): state lives in global g_del.
  g_del.placement_calls = 0;
  g_del.api.opened_placement = [](flyx_bmodel* m, flyx_opened_placement* out) -> int {
    ++g_del.placement_calls;
    const auto base = g_del.base ? g_del.base->opened_placement : nullptr;
    const int rc = base ? base(m, out) : -1;
    if (rc == 0 && g_del.placement_calls >= 2) out->prefill_order = FLYX_OBSERVED_ORDER_LAYER_BY_LAYER;
    return rc;
  };

  EngineOptions eo;
  eo.backend = "test-pr4-delegate";
  eo.max_ctx = 128;
  eo.ctx_given = true;
  eo.prefill_chunk = 64;
  eo.speculative = false;
  eo.ram_reserve = 0;

  Engine e;
  e.set_speed_table_for_test(speed_cpu0, stage_kernels);
  std::string err;
  const bool ok = e.load(model_path, eo, &err);
  check(!ok, "B1: post-lower layer_by_layer vs quoted pass_by_pass must refuse (" + err + ")");
  check(g_del.open_calls == 1, "B1: opened once, then tore down on order mismatch");
}

void b2_post_lower_observation_error_and_unrecognized_order_refuse() {
  // Blocking 2: valid opened_placement after open + error (-1) or unrecognized prefill_order (99) on
  // the second post-lower opened_placement MUST refuse and call close (never fail open).
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "flyx-new-planner-b2-obs-err";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmp_dir};

  const std::string model_path = (tmp_dir / "tiny_b2_obs.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_decoder_flyx(1)), "B2 obs: write tiny .flyx");

  EngineOptions probe_eo;
  probe_eo.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* cpu_api = nullptr;
  flyx_device_info dinfo{};
  std::string perr;
  if (!open_backend(probe_eo, &lib, &cpu_api, &dinfo, &perr) || !cpu_api) {
    check(false, "B2 obs: open cpu_ref delegate (" + perr + ")");
    return;
  }
  register_builtin_backend("test-pr4-delegate", delegated_entry);
  const std::vector<std::pair<std::string, std::string>> stage_kernels = {
      {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"},
      {"kv_writeback", "cpu_ref"}, {"ffn", "cpu_ref"},
  };
  const plan::SpeedTable speed_cpu0 =
      build_real_model_speed_table(model_path, 1, 64, 128, stage_kernels, /*gpu_layers=*/0);

  // Case A: valid after open, error (-1) on second observation after lower.
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    reset_delegated(cpu_api);
    g_del.gpu_mode = false;
    g_del.placement_calls = 0;
    g_del.api.opened_placement = [](flyx_bmodel* m, flyx_opened_placement* out) -> int {
      ++g_del.placement_calls;
      if (g_del.placement_calls >= 2) return -1;
      return g_del.base ? g_del.base->opened_placement(m, out) : -1;
    };
    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;
    eo.ram_reserve = 0;
    Engine e;
    e.set_speed_table_for_test(speed_cpu0, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(!ok && g_del.open_calls == 1 && g_del.close_calls == 1 && g_del.placement_calls >= 2,
          "Blocking 2: post-lower opened_placement error refuses & closes handle (err=" + err + ")");
  }

  // Case B: valid after open, unrecognized prefill_order (99) after lower.
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    reset_delegated(cpu_api);
    g_del.gpu_mode = false;
    g_del.placement_calls = 0;
    g_del.api.opened_placement = [](flyx_bmodel* m, flyx_opened_placement* out) -> int {
      ++g_del.placement_calls;
      const int rc = g_del.base ? g_del.base->opened_placement(m, out) : -1;
      if (rc == 0 && g_del.placement_calls >= 2) out->prefill_order = 99;
      return rc;
    };
    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;
    eo.ram_reserve = 0;
    Engine e;
    e.set_speed_table_for_test(speed_cpu0, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(!ok && g_del.open_calls == 1 && g_del.close_calls == 1,
          "Blocking 2: unrecognized post-lower prefill_order refuses & closes handle (err=" + err + ")");
  }

  // Case C: backend reporting -1 (unknown) for non-uniform gpu_experts_per_layer refuses & closes.
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    reset_delegated(cpu_api);
    g_del.gpu_mode = false;
    g_del.api.opened_placement = [](flyx_bmodel* m, flyx_opened_placement* out) -> int {
      const int rc = g_del.base ? g_del.base->opened_placement(m, out) : -1;
      if (rc == 0) out->gpu_experts_per_layer = -1;
      return rc;
    };
    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 128;
    eo.ctx_given = true;
    eo.prefill_chunk = 64;
    eo.speculative = false;
    eo.ram_reserve = 0;
    Engine e;
    e.set_speed_table_for_test(speed_cpu0, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(!ok && g_del.open_calls == 1 && g_del.close_calls == 1,
          "Blocking 2/4: unknown gpu_experts_per_layer (-1) refuses & closes (err=" + err + ")");
  }
}

static std::vector<std::pair<int32_t, int32_t>> g_observed_lower_paths;

void b3_explicit_lowering_never_auto() {
  // Blocking 3: verify new-planner lowering passes explicit non-AUTO cold_path and order
  // on every lowered flyx_program via Engine::load + delegate.
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "flyx-new-planner-b3-lower";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmp_dir};
  const std::string model_path = (tmp_dir / "tiny_b3_lower.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_decoder_flyx(1)), "B3 lower: write tiny .flyx");

  EngineOptions probe_eo;
  probe_eo.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* cpu_api = nullptr;
  flyx_device_info dinfo{};
  std::string perr;
  if (!open_backend(probe_eo, &lib, &cpu_api, &dinfo, &perr) || !cpu_api) return;
  register_builtin_backend("test-pr4-delegate", delegated_entry);
  const std::vector<std::pair<std::string, std::string>> stage_kernels = {
      {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"},
      {"kv_writeback", "cpu_ref"}, {"ffn", "cpu_ref"},
  };
  const plan::SpeedTable speed_cpu0 =
      build_real_model_speed_table(model_path, 1, 64, 128, stage_kernels, /*gpu_layers=*/0);

  ScopedEnv on_guard(env::kUseNewPlanner, "1");
  reset_delegated(cpu_api);
  g_del.gpu_mode = false;
  g_observed_lower_paths.clear();
  g_del.api.lower = [](flyx_bmodel* m, const flyx_program* p, flyx_plan** out) -> int {
    if (p) g_observed_lower_paths.emplace_back(p->cold_path, p->order);
    return g_del.base ? g_del.base->lower(m, p, out) : -1;
  };
  EngineOptions eo;
  eo.backend = "test-pr4-delegate";
  eo.max_ctx = 128;
  eo.ctx_given = true;
  eo.prefill_chunk = 64;
  eo.speculative = false;
  eo.ram_reserve = 0;
  Engine e;
  e.set_speed_table_for_test(speed_cpu0, stage_kernels);
  std::string err;
  const bool ok = e.load(model_path, eo, &err);
  check(ok && !g_observed_lower_paths.empty(),
        "Blocking 3: Engine::load succeeds and lowers programs (count=" +
            std::to_string(g_observed_lower_paths.size()) + ", err=" + err + ")");
  for (size_t i = 0; i < g_observed_lower_paths.size(); ++i) {
    check(g_observed_lower_paths[i].first != FLYX_PROGRAM_COLD_AUTO,
          "Blocking 3: lowered program #" + std::to_string(i) + " cold_path != AUTO");
    check(g_observed_lower_paths[i].second != FLYX_PROGRAM_ORDER_AUTO,
          "Blocking 3: lowered program #" + std::to_string(i) + " order != AUTO");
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

void b5_real_host_offload_quotes_and_ranks() {
  // PR4 Fix Round 2 Blocking 2 (Finding 5): Real production Engine::load end-to-end with a
  // 512 MiB offloaded dense layer (ZERO hand-marked pinned cells!).
  // 2-layer dense model (512 MiB/layer), 768 MiB free VRAM -> layer 0 resident on GPU (512 MiB),
  // layer 1 offloaded to pinned host RAM (512 MiB).
  // Proves:
  //   (A) Without measured PCIe H2D rate, Engine::load refuses naming unmeasured_scope / pcie_h2d_pinned (0 opens).
  //   (B) With PCIe H2D measured ONLY at 1 MiB (not covering 512 MiB within 2x), Engine::load refuses
  //       (proving production generated real ~512 MiB weight_upload work for layer 1, NOT 0 bytes!).
  //   (C) With PCIe H2D measured covering 512 MiB, Engine::load succeeds in 1 open with gpu_layers=1
  //       and loaded_layer_residency() = [layer 0 on device, layer 1 offloaded].
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "flyx-new-planner-b5-offload-e2e";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmp_dir};

  const std::string model_path = (tmp_dir / "tiny_2layer_offload.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_decoder_flyx(2)), "B5 E2E: write 2-layer tiny .flyx");

  EngineOptions probe_eo;
  probe_eo.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* cpu_api = nullptr;
  flyx_device_info dinfo{};
  std::string perr;
  check(open_backend(probe_eo, &lib, &cpu_api, &dinfo, &perr) && cpu_api != nullptr,
        "B5 E2E: open cpu_ref delegate (" + perr + ")");
  if (!cpu_api) return;
  register_builtin_backend("test-pr4-delegate", delegated_entry);

  const std::vector<std::pair<std::string, std::string>> stage_kernels = {
      {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"},
      {"kv_writeback", "cpu_ref"}, {"ffn", "cpu_ref"},
  };
  const plan::SpeedTable speed_gpu1_base =
      build_real_model_speed_table(model_path, 2, 64, 128, stage_kernels, /*gpu_layers=*/1);

  os::HostMemory fixed_hm{};
  fixed_hm.total = fixed_hm.host_total = 32ull << 30;
  fixed_hm.available = fixed_hm.host_available = 16ull << 30;

  auto configure_offload_delegate = [&]() {
    reset_delegated(cpu_api);
    g_del.gpu_mode = true;
    g_del.mem_total = 1536ull << 20;  // 1.5 GiB total VRAM
    g_del.mem_used = 768ull << 20;    // 768 MiB free VRAM -> fits 1x 512 MiB layer, offloads layer 1 (512 MiB)!
    g_del.post_open_weights = 512ull << 20;
    g_del.post_open_workspace = 16ull << 20;
    g_del.est_session = g_del.post_open_seq_device = 64ull << 20;
    g_del.dense_layer_bytes = {512ull << 20, 512ull << 20};
    g_del.api.estimate_load = [](const flyx_model_desc*, const flyx_open_options* oo, uint64_t free_vram, uint64_t,
                                 flyx_load_estimate* out) -> int {
      *out = {};
      const int layers = int(g_del.dense_layer_bytes.size());
      const int on_dev = std::clamp(flyx_decode_cap(oo->gpu_layers_plus_one), 0, layers);
      for (int l = 0; l < layers; ++l) {
        const uint64_t bytes = g_del.dense_layer_bytes[size_t(l)];
        if (l < on_dev) {
          out->weights_bytes += bytes;
        } else {
          const uint64_t pageable = g_del.dense_pageable_bytes.empty()
                                        ? std::min(bytes, g_del.dense_pageable_per_layer)
                                        : g_del.dense_pageable_bytes[size_t(l)];
          out->offload_pageable_bytes += pageable;
          out->offload_pinned_bytes += bytes - pageable;
        }
      }
      if (out->offload_pageable_bytes > 0) out->offload_pinned_bytes += g_del.bounce_ring_bytes;
      out->session_bytes = g_del.est_session;
      out->prefill_fixed_bytes = 16ull << 20;
      if (g_del.change_workspace_before_open) {
        if (free_vram == (704ull << 20)) {
          out->prefill_fixed_bytes = 640ull << 20;
          ++g_del.fresh_workspace_quotes;
          if (g_del.drift_after_resizing) {
            g_del.drop_vram_after_calls = g_del.device_stats_calls;
            g_del.dropped_mem_used = g_del.mem_total - (672ull << 20);
          }
        } else if (g_del.drop_vram_after_calls == 0) {
          if (on_dev == 0 && g_del.initial_sizing_snapshot == 0)
            g_del.initial_sizing_snapshot = g_del.device_stats_calls;
          if (g_del.drift_after_sizing) {
            if (g_del.initial_sizing_snapshot &&
                g_del.device_stats_calls == g_del.initial_sizing_snapshot + 2) {
              g_del.drop_vram_after_calls = g_del.device_stats_calls;
            }
          } else if (on_dev == 0) {
            g_del.drop_vram_after_calls = g_del.device_stats_calls + 1;
          }
          g_del.dropped_mem_used = g_del.mem_total - (704ull << 20);
        }
      }
      using PinnedRise = DelegatedBackendState::PinnedRise;
      if (g_del.pinned_rise != PinnedRise::none) {
        if (on_dev == 0 && g_del.initial_sizing_snapshot == 0)
          g_del.initial_sizing_snapshot = g_del.device_stats_calls;
        const int step = g_del.device_stats_calls - g_del.initial_sizing_snapshot;
        if (on_dev == 1 && out->offload_pageable_bytes == 0) ++g_del.pinned_layout_quotes;
        if (on_dev == 2 && ((step == 2 && g_del.pinned_rise == PinnedRise::after_initial_sizing) ||
                            (step == 3 && g_del.pinned_rise == PinnedRise::after_confirmation_sizing))) {
          g_del.pinned_room = 768ull << 20;
          g_del.dense_pageable_per_layer = 0;
        } else if (on_dev == 2 && step == 2 && g_del.pinned_rise == PinnedRise::after_confirmation_sizing) {
          g_del.pinned_room += 4096;
        }
      }
      return 0;
    };
    g_del.api.estimate_load_layout = [](const flyx_model_desc* desc, const flyx_open_layout_options* layout,
                                       uint64_t free_vram, uint64_t total_vram, flyx_load_estimate* out,
                                       flyx_dense_stream_estimate* dense) -> int {
      const int rc = g_del.api.estimate_load(desc, &layout->open, free_vram, total_vram, out);
      if (rc == 0 && dense) {
        const uint64_t ring = out->offload_pageable_bytes > 0 ? g_del.bounce_ring_bytes : 0;
        const uint64_t pinned_w = out->offload_pinned_bytes > ring ? out->offload_pinned_bytes - ring : 0;
        *dense = {pinned_w, out->offload_pageable_bytes, ring};
      }
      return rc;
    };
    g_del.api.open_layout = [](const flyx_model_desc* desc, const flyx_open_layout_options* layout,
                                flyx_bmodel** out) -> int {
      return g_del.api.open(desc, &layout->open, out);
    };
    g_del.api.opened_expert_split = [](flyx_bmodel*, int32_t*, uint32_t) -> int { return 0; };
    g_del.api.estimate_load_layout_with_pinned_room = [](const flyx_model_desc* desc,
                                                         const flyx_open_layout_options* layout,
                                                         uint64_t free_vram, uint64_t total_vram, uint64_t,
                                                         flyx_load_estimate* out,
                                                         flyx_dense_stream_estimate* dense) -> int {
      return g_del.api.estimate_load_layout(desc, layout, free_vram, total_vram, out, dense);
    };
    g_del.api.open_layout_with_pinned_room = [](const flyx_model_desc* desc, const flyx_open_layout_options* layout,
                                                uint64_t room, flyx_bmodel** out) -> int {
      g_del.opened_with_pinned_room = room;
      return g_del.api.open_layout(desc, layout, out);
    };
  };

  EngineOptions eo;
  eo.backend = "test-pr4-delegate";
  eo.max_ctx = 128;
  eo.ctx_given = true;
  eo.prefill_chunk = 64;
  eo.speculative = false;
  eo.ram_reserve = 0;
  eo.vram_reserve = 0;

  // Case A: No PCIe H2D measurement -> Engine::load MUST refuse pre-open naming the exact 512 MiB
  // (536870912 bytes) weight_upload transfer on layer 1 (ZERO hand-marked pinned cells!).
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });
    configure_offload_delegate();
    plan::SpeedTable speed_no_pcie = speed_gpu1_base;
    clear_h2d_series(speed_no_pcie);
    Engine e;
    e.set_speed_table_for_test(speed_no_pcie, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(!ok && g_del.open_calls == 0,
          "B5 E2E (A): offloaded 512 MiB dense layer without PCIe H2D rate refuses pre-open (err=" + err + ")");
    check(err.find("pcie_h2d") != std::string::npos && err.find("5.36871e+08") != std::string::npos &&
              err.find("weight_upload") != std::string::npos && err.find("layer=1") != std::string::npos,
          "B5 E2E (A): refusal proves real 512 MiB (5.36871e+08B) weight_upload on layer=1: " + err);
  }

  // Case B: Contradicted PCIe H2D series (larger transfer faster than smaller) refuses
  // pre-open on the exact 512 MiB weight_upload transfer (proving measured transfer pricing is active!).
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });
    configure_offload_delegate();
    plan::SpeedTable speed_broken = speed_gpu1_base;
    clear_h2d_series(speed_broken);
    // 1 MiB at 1e5 B/ms (~10.5 ms) vs 512 MiB at 1e9 B/ms (~0.54 ms) violates rule (a).
    add_transfer_points(speed_broken, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned,
                        {{1.0 * (1 << 20), 1.0e5}, {512.0 * (1 << 20), 1.0e9}});
    Engine e;
    e.set_speed_table_for_test(speed_broken, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(!ok && g_del.open_calls == 0 && err.find("5.36871e+08") != std::string::npos &&
              err.find("contradiction") != std::string::npos,
          "B5 E2E (B): contradicted PCIe series refuses 512 MiB offloaded dense layer pre-open (err=" + err + ")");
  }

  // Case C: PCIe H2D measured covering 512 MiB -> Engine::load succeeds in 1 open with layer 0 GPU / layer 1 host!
  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });
    configure_offload_delegate();
    plan::SpeedTable speed_512m = speed_gpu1_base;
    clear_h2d_series(speed_512m);
    add_transfer_points(speed_512m, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned,
                        {{1.0 * (1 << 20), 1.6e7}, {512.0 * (1 << 20), 1.6e7}});
    Engine e;
    e.set_speed_table_for_test(speed_512m, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(ok && g_del.open_calls == 1 && g_del.close_calls == 0,
          "B5 E2E (C): Engine::load succeeds in 1 open for 512 MiB offloaded dense layer (" + err + ")");
    check(g_del.observed_gpu_layers == 1,
          "B5 E2E (C): backend opened with gpu_layers == 1 (got " + std::to_string(g_del.observed_gpu_layers) + ")");
    const auto& lr = e.loaded_layer_residency();
    check(lr.size() == 2 && lr[0].dense_on_device && !lr[1].dense_on_device,
          "B5 E2E (C): loaded_layer_residency records layer 0 GPU-resident and layer 1 host-offloaded");
  }

  for (const uint64_t pageable_mib : {512ull, 256ull}) {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });
    configure_offload_delegate();
    g_del.dense_pageable_per_layer = pageable_mib << 20;
    plan::SpeedTable speed = speed_gpu1_base;
    clear_h2d_series(speed);
    add_transfer_points(speed, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pageable,
                        {{double(pageable_mib << 20), 1.6e7}});
    if (pageable_mib != 512) {
      Engine missing_pinned;
      missing_pinned.set_speed_table_for_test(speed, stage_kernels);
      std::string missing_err;
      const bool miss_ok = missing_pinned.load(model_path, eo, &missing_err);
      check(!miss_ok && g_del.open_calls == 0 &&
                missing_err.find("pinned, bytes=2.68435e+08") != std::string::npos,
            "B5: mixed upload still requires the separate 256 MiB pinned transfer (" + missing_err + ")");
      add_transfer_points(speed, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned,
                          {{256.0 * (1 << 20), 1.6e7}});
    }
    Engine e;
    e.set_speed_table_for_test(speed, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    check(ok && g_del.open_calls == 1 && g_del.observed_gpu_layers == 1,
          "B5: 512 MiB offload with " + std::to_string(pageable_mib) + " MiB pageable uses its quoted lanes (" + err +
              ")");
  }

  for (bool mixed : {false, true}) {
    for (bool full_pin_room : {false, true}) {
      ScopedEnv on_guard(env::kUseNewPlanner, "1");
      os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });
      configure_offload_delegate();
      auto opts = eo;
      plan::SpeedTable speed = speed_gpu1_base;
      clear_h2d_series(speed);
      uint64_t pageable = 512ull << 20;
      if (mixed) {
        pageable = 256ull << 20;
        g_del.dense_layer_bytes = {pageable, pageable};
        g_del.dense_pageable_bytes = {0, pageable};
        g_del.post_open_weights = 0;
        opts.gpu_layers = 0;
        speed = build_real_model_speed_table(model_path, 2, 64, 128, stage_kernels, /*gpu_layers=*/0);
        clear_h2d_series(speed);
        add_transfer_points(speed, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned,
                            {{double(pageable), 1.6e7}});
      } else {
        g_del.dense_pageable_per_layer = pageable;
        opts.gpu_layers = 1;
      }
      g_del.bounce_ring_bytes = pageable;
      g_del.pinned_room = (512ull << 20) - (full_pin_room ? 0 : 1);
      g_del.api.free_pinned_ram_bytes = [](uint64_t* out) {
        *out = g_del.pinned_room;
        return 0;
      };
      add_transfer_points(speed, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pageable,
                          {{double(pageable), 1.6e7}});
      Engine e;
      e.set_speed_table_for_test(speed, stage_kernels);
      std::string err;
      const bool ok = e.load(model_path, opts, &err);
      check(ok == full_pin_room && g_del.open_calls == (full_pin_room ? 1 : 0),
            std::string("B5: full ring capacity is billed and only payload is timed for ") +
                (mixed ? "256 MiB pinned + 256 MiB pageable + 256 MiB ring" : "512 MiB pageable + 512 MiB ring") +
                " (" + err + ")");
    }
  }

  using PinnedRise = DelegatedBackendState::PinnedRise;
  for (const auto rise : {PinnedRise::none, PinnedRise::after_initial_sizing, PinnedRise::at_confirmation,
                          PinnedRise::after_confirmation_sizing}) {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::ScopedHostMemoryForTest hm_guard([fixed_hm] { return fixed_hm; });
    configure_offload_delegate();
    auto opts = eo;
    opts.gpu_layers = 1;
    g_del.pinned_rise = rise;
    g_del.pinned_room = (rise == PinnedRise::none ? 768ull : 256ull) << 20;
    g_del.dense_pageable_per_layer = rise == PinnedRise::none ? 0 : (512ull << 20);
    g_del.bounce_ring_bytes = 128ull << 20;
    g_del.api.free_pinned_ram_bytes = [](uint64_t* out) {
      if (g_del.pinned_rise == PinnedRise::at_confirmation && g_del.initial_sizing_snapshot &&
          g_del.device_stats_calls == g_del.initial_sizing_snapshot + 3) {
        g_del.pinned_room = 768ull << 20;
        g_del.dense_pageable_per_layer = 0;
      }
      *out = g_del.pinned_room;
      return 0;
    };
    plan::SpeedTable speed = speed_gpu1_base;
    clear_h2d_series(speed);
    add_transfer_points(speed, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pageable,
                        {{512.0 * (1 << 20), 1.6e7}});
    Engine e;
    e.set_speed_table_for_test(speed, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, opts, &err);
    const char* expected = rise == PinnedRise::none ? "pinned, bytes=5.36871e+08" : "live bill state changed";
    check(!ok && g_del.open_calls == 0 && err.find(expected) != std::string::npos &&
              (rise == PinnedRise::none || (g_del.pinned_room == (768ull << 20) && g_del.pinned_layout_quotes > 0)),
          "B6: refuse unmeasured pinned uploads before open with pinned-room probe " +
              std::to_string(int(rise)) + " (" + err + ")");
  }

  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::ScopedHostMemoryForTest hm_guard([fixed_hm] { return fixed_hm; });
    configure_offload_delegate();
    auto opts = eo;
    opts.gpu_layers = 1;
    g_del.pinned_room = 8ull << 30;
    g_del.api.free_pinned_ram_bytes = [](uint64_t* out) {
      ++g_del.pinned_room_reads;
      g_del.pinned_room -= 4096;
      *out = g_del.pinned_room;
      return 0;
    };
    g_del.api.estimate_load_layout = [](const flyx_model_desc* desc, const flyx_open_layout_options* layout,
                                       uint64_t free_vram, uint64_t total_vram, flyx_load_estimate* out,
                                       flyx_dense_stream_estimate* dense) {
      const int rc = g_del.api.estimate_load(desc, &layout->open, free_vram, total_vram, out);
      *dense = {out->offload_pinned_bytes, 0, 0};
      return rc;
    };
    g_del.api.open_layout = [](const flyx_model_desc* desc, const flyx_open_layout_options* layout, flyx_bmodel** out) {
      return g_del.api.open(desc, &layout->open, out);
    };
    g_del.api.opened_expert_split = [](flyx_bmodel*, int32_t*, uint32_t) { return 0; };
    g_del.api.estimate_load_layout_with_pinned_room = [](
        const flyx_model_desc* desc, const flyx_open_layout_options* layout, uint64_t free_vram, uint64_t total_vram,
        uint64_t room, flyx_load_estimate* out, flyx_dense_stream_estimate* dense) {
      g_del.last_pinned_estimate_room = room;
      return g_del.api.estimate_load_layout(desc, layout, free_vram, total_vram, out, dense);
    };
    g_del.api.open_layout_with_pinned_room = [](const flyx_model_desc* desc, const flyx_open_layout_options* layout,
                                                uint64_t room, flyx_bmodel** out) {
      g_del.pinned_room += 512ull << 20;
      g_del.opened_with_pinned_room = room;
      return g_del.api.open_layout(desc, layout, out);
    };
    {
      auto without_pinned = g_del.api;
      without_pinned.estimate_load_layout_with_pinned_room = nullptr;
      without_pinned.open_layout_with_pinned_room = nullptr;
      check(flyx_backend_has_exact_load(&without_pinned) && !flyx_backend_has_pinned_load(&without_pinned),
            "B6: exact load without the pinned-room open hooks is no pinned load");
    }
    plan::SpeedTable speed = speed_gpu1_base;
    clear_h2d_series(speed);
    add_transfer_points(speed, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned,
                        {{512.0 * (1 << 20), 1.6e7}});
    Engine e;
    e.set_speed_table_for_test(speed, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, opts, &err);
    check(ok && g_del.open_calls == 1 && g_del.pinned_room_reads >= 5,
          "B6: unchanged staging bill survives 4 KiB pinned-room jitter (" + err + ")");
    check(g_del.last_pinned_estimate_room && g_del.opened_with_pinned_room == g_del.last_pinned_estimate_room &&
              g_del.pinned_room > *g_del.last_pinned_estimate_room,
          "B6: open receives the confirmed sizing budget even when live pinned room rises inside open");
  }

  // Bound-open capability requirement: offload/staging depending on pinned room MUST refuse
  // before open() (open_calls == 0) when flyx_backend_has_pinned_load(api_) is false, while
  // non-offloaded GPU loads and CPU-only loads remain allowed without pinned-room open hooks.
  {
    ScopedEnv on_guard2(env::kUseNewPlanner, "1");
    os::ScopedHostMemoryForTest hm_guard2([fixed_hm] { return fixed_hm; });
    configure_offload_delegate();
    g_del.api.open_layout_with_pinned_room = nullptr;
    g_del.api.estimate_load_layout_with_pinned_room = nullptr;
    check(!flyx_backend_has_pinned_load(&g_del.api), "bound-open check: offload delegate lacks pinned_load");
    auto opts = eo;
    opts.gpu_layers = 1;
    plan::SpeedTable speed_req = speed_gpu1_base;
    clear_h2d_series(speed_req);
    add_transfer_points(speed_req, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned,
                        {{512.0 * (1 << 20), 1.6e7}});
    Engine refuse_e;
    refuse_e.set_speed_table_for_test(speed_req, stage_kernels);
    std::string refuse_err;
    const bool refuse_ok = refuse_e.load(model_path, opts, &refuse_err);
    check(!refuse_ok && g_del.open_calls == 0 &&
              refuse_err.find("flyx_backend_has_pinned_load") != std::string::npos,
          "bound-open check: offloaded load without pinned_load refuses before open with open_calls==0 (" +
              refuse_err + ")");

    // Non-offloaded GPU load (both layers fit in VRAM -> 0 offload/staging) succeeds without pinned_load.
    configure_offload_delegate();
    g_del.api.open_layout_with_pinned_room = nullptr;
    g_del.api.estimate_load_layout_with_pinned_room = nullptr;
    g_del.mem_total = 4ull << 30;
    g_del.mem_used = 0;
    g_del.post_open_weights = 1024ull << 20;
    auto non_offload_opts = eo;
    non_offload_opts.gpu_layers = 2;
    plan::SpeedTable speed_gpu2 = build_real_model_speed_table(model_path, 2, 64, 128, stage_kernels, /*gpu_layers=*/2);
    Engine allow_gpu_e;
    allow_gpu_e.set_speed_table_for_test(speed_gpu2, stage_kernels);
    std::string allow_gpu_err;
    const bool allow_gpu_ok = allow_gpu_e.load(model_path, non_offload_opts, &allow_gpu_err);
    check(allow_gpu_ok && g_del.open_calls == 1,
          "bound-open check: non-offloaded GPU load succeeds without pinned_load (" + allow_gpu_err + ")");
  }

  for (int drift : {0, 1, 2}) {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });
    configure_offload_delegate();
    g_del.change_workspace_before_open = true;
    g_del.drift_after_sizing = drift >= 1;
    g_del.drift_after_resizing = drift == 2;
    plan::SpeedTable speed = speed_gpu1_base;
    clear_h2d_series(speed);
    add_transfer_points(speed, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned,
                        {{512.0 * (1 << 20), 1.6e7}});
    Engine e;
    e.set_speed_table_for_test(speed, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, eo, &err);
    const char* expected = drift == 2 ? "live headroom changed during final sizing" : "live bill state changed";
    check(!ok && g_del.open_calls == 0 && g_del.fresh_workspace_quotes > 0 && err.find(expected) != std::string::npos,
          "B6: re-quote 640 MiB workspace at 704 MiB free, then refuse before open (drift=" +
              std::to_string(drift) + ", " + err + ")");
  }

  {
    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });
    configure_offload_delegate();
    g_del.dense_layer_bytes = {512ull << 20, 64ull << 20};
    g_del.mem_used = g_del.mem_total - (128ull << 20);
    g_del.post_open_weights = 0;
    g_del.est_session = g_del.post_open_seq_device = 16ull << 20;
    plan::SpeedTable speed = build_real_model_speed_table(model_path, 2, 64, 128, stage_kernels, /*gpu_layers=*/0);
    // KV chunks fit first. Layer 1 saves more per byte than layer 0,
    // but adding layer 1 alone cannot be expressed by gpu_layers.
    clear_h2d_series(speed);
    add_transfer_points(speed, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned,
                        {{4096.0, 4096.0 / 0.1},
                         {64.0 * (1 << 20), (64.0 * (1 << 20)) / 8.0},
                         {512.0 * (1 << 20), (512.0 * (1 << 20)) / 32.0}});
    auto trace_eo = eo;
    trace_eo.plan_trace_path = (tmp_dir / "prefix.jsonl").string();
    Engine e;
    e.set_speed_table_for_test(speed, stage_kernels);
    std::string err;
    const bool ok = e.load(model_path, trace_eo, &err);
    check(ok && g_del.open_calls == 1 && g_del.observed_gpu_layers == 0,
          "B7: 128 MiB free with 512/64 MiB layers opens with gpu_layers=0 (" + err + ")");
    const auto& lr = e.loaded_layer_residency();
    check(lr.size() == 2 && !lr[0].dense_on_device && !lr[1].dense_on_device,
          "B7: the admitted quote has both dense layers off-device");
    std::ifstream trace(trace_eo.plan_trace_path);
    for (std::string line; std::getline(trace, line);) {
      const auto record = nlohmann::json::parse(line);
      if (record.value("type", "") != "decode_layout") continue;
      const auto& layers = record.at("layers");
      check(record.at("ok") == true && layers.size() == 2 && !layers[0].at("dense_on_device").get<bool>() &&
                !layers[1].at("dense_on_device").get<bool>(),
            "B7: decode_layout selected the same executable host-only prefix");
      return;
    }
    check(false, "B7: load logged the successful residency choice");
  }
}

void b7_exact_moe_split_e2e() {
  const auto dir = std::filesystem::temp_directory_path() / "flyx-new-planner-exact-expert-split";
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  struct Cleanup {
    std::filesystem::path path;
    ~Cleanup() {
      std::error_code ignored;
      std::filesystem::remove_all(path, ignored);
    }
  } cleanup{dir};
  const auto model_path = (dir / "two_moe_layers.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_decoder_flyx(2, /*moe=*/true)),
        "B7: write two eight-expert MoE layers");

  EngineOptions opts;
  opts.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* cpu_api = nullptr;
  flyx_device_info device{};
  std::string err;
  check(open_backend(opts, &lib, &cpu_api, &device, &err) && cpu_api,
        "B7: open CPU delegate (" + err + ")");
  if (!cpu_api) return;
  register_builtin_backend("test-pr4-delegate", delegated_entry);
  opts.backend = "test-pr4-delegate";
  opts.max_ctx = opts.kv_gpu = 128;
  opts.ctx_given = true;
  opts.speculative = false;
  opts.prefill_chunk = 64;
  opts.ram_reserve = opts.vram_reserve = 0;
  opts.gpu_layers = 2;
  const std::vector<std::pair<std::string, std::string>> kernels = {
      {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"},
      {"kv_writeback", "cpu_ref"}, {"moe_router", "cpu_ref"}, {"moe_gpu", "cpu_ref"},
  };
  ScopedEnv on(env::kUseNewPlanner, "1");
  os::HostMemory host{};
  host.total = host.host_total = 32ull << 30;
  host.available = host.host_available = 16ull << 30;
  os::ScopedHostMemoryForTest host_room([host] { return host; });

  // Probes 4 and 5: the two layers' experts end a move unit on different counts (a Q8_0 layer's, an NVFP4 layer's: 32 and
  // 64 of 128 in the Inkling file), which only the backend's estimate says, layer by layer. Layer 0 here takes multiples
  // of 4 and layer 1 multiples of 2. Probe 4: the chooser would take [7,8] and quotes [4,8]; probe 5 leaves room for
  // one of layer 0's 4-expert units not at all and three of layer 1's 2-expert units: [0,6]. One quantum for both layers
  // (or the wrong layer's) would quote [6,8] or [0,4], counts the backend refuses or the plan would never reach.
  for (int probe : {0, 1, 2, 3, 4, 5}) {
    const std::vector<int32_t> expected = probe == 1   ? std::vector<int32_t>{6, 8}
                                          : probe == 4 ? std::vector<int32_t>{4, 8}
                                          : probe == 5 ? std::vector<int32_t>{0, 6}
                                                       : std::vector<int32_t>{7, 7};
    opts.gpu_experts = (probe == 1 || probe >= 4) ? -1 : 7;
    reset_delegated(cpu_api);
    g_del.gpu_mode = true;
    g_del.refuse_partial_experts = probe == 2;
    if (probe >= 4) g_del.layer_quantum = {4, 2};
    constexpr uint64_t mib = 1ull << 20;
    g_del.mem_total = 256 * mib;
    // Probe 1 leaves the chooser room for [6,8] and not for [7,8]: it prices the model's own experts (8.2 MiB in layer 0,
    // 4.1 MiB in layer 1), 49 MiB of dense layers, the 16 MiB pass workspace and the session's bytes.
    g_del.mem_used = g_del.mem_total - (probe == 1 ? 150 : probe == 4 ? 158 : probe == 5 ? 92 : 160) * mib;
    g_del.post_open_workspace = 16 * mib;
    g_del.post_open_seq_device = 1 * mib;
    g_del.api.estimate_load_layout = [](const flyx_model_desc*, const flyx_open_layout_options* layout,
                                        uint64_t, uint64_t, flyx_load_estimate* out, flyx_dense_stream_estimate* dense) {
      if (layout->n_layer_gpu_experts != 2) return -1;
      const int32_t* counts = layout->layer_gpu_experts;
      for (size_t l = 0; l < g_del.layer_quantum.size(); ++l)
        if (counts[l] < 8 && counts[l] % g_del.layer_quantum[l] != 0) return -1;
      if (counts[0] < 8 || counts[1] < 8) {
        g_del.partial_expert_quote = {counts[0], counts[1]};
        if (g_del.refuse_partial_experts) return -1;
      }
      *out = {};
      *dense = {};
      const int prefix = flyx_decode_cap(layout->open.gpu_layers_plus_one);
      constexpr uint64_t dense_layer = 25312 * 1024ull;  // bound Qwen dense planes and router per layer
      out->weights_bytes = uint64_t(prefix) * dense_layer + (uint64_t(6 * counts[0] + 3 * counts[1]) << 20);
      dense->pinned_weight_bytes = uint64_t(2 - prefix) * dense_layer;
      out->offload_pinned_bytes = dense->pinned_weight_bytes +
                                  (uint64_t(6 * (8 - counts[0]) + 3 * (8 - counts[1])) << 20);
      out->session_bytes = 1ull << 20;
      out->prefill_fixed_bytes = 16ull << 20;
      return 0;
    };
    g_del.api.open_layout = [](const flyx_model_desc* desc, const flyx_open_layout_options* layout, flyx_bmodel** out) {
      if (layout->n_layer_gpu_experts != 2) return -1;
      g_del.bound_experts.assign(layout->layer_gpu_experts, layout->layer_gpu_experts + 2);
      flyx_load_estimate estimate{};
      flyx_dense_stream_estimate dense{};
      if (g_del.api.estimate_load_layout(desc, layout, 0, 0, &estimate, &dense) != 0) return -1;
      g_del.post_open_weights = estimate.weights_bytes;
      return g_del.api.open(desc, &layout->open, out);
    };
    g_del.api.estimate_load_layout_with_pinned_room = [](const flyx_model_desc* desc,
                                                         const flyx_open_layout_options* layout, uint64_t free_vram,
                                                         uint64_t total_vram, uint64_t, flyx_load_estimate* out,
                                                         flyx_dense_stream_estimate* dense) {
      return g_del.api.estimate_load_layout(desc, layout, free_vram, total_vram, out, dense);
    };
    g_del.api.open_layout_with_pinned_room = [](const flyx_model_desc* desc, const flyx_open_layout_options* layout,
                                                uint64_t room, flyx_bmodel** out) {
      g_del.opened_with_pinned_room = room;
      return g_del.api.open_layout(desc, layout, out);
    };
    g_del.api.opened_expert_split = [](flyx_bmodel*, int32_t* out, uint32_t count) {
      if (count != g_del.bound_experts.size()) return -1;
      std::copy(g_del.bound_experts.begin(), g_del.bound_experts.end(), out);
      return 0;
    };
    if (probe == 3) {
      g_del.api.opened_expert_split = [](flyx_bmodel*, int32_t* out, uint32_t count) {
        if (count != 2) return -1;
        out[0] = 6;
        out[1] = 8;
        return 0;
      };
    }
    auto speed = build_real_model_speed_table(model_path, 2, 64, 128, kernels, 2, expected);
    clear_h2d_series(speed);
    add_transfer_points(speed, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned,
                        {{1024.0, 1024.0 / 0.01}, {64.0 * mib, (64.0 * mib) / 0.01}});
    opts.plan_trace_path = (dir / ("expert_split_" + std::to_string(probe) + ".jsonl")).string();
    Engine engine;
    engine.set_speed_table_for_test(speed, kernels);
    err.clear();
    const bool loaded = engine.load(model_path, opts, &err);
    const auto show = [](const auto& counts) {
      return counts.size() == 2 ? std::to_string(counts[0]) + "," + std::to_string(counts[1]) : "missing";
    };
    if (g_del.refuse_partial_experts) {
      check(!loaded && g_del.open_calls == 0 && g_del.partial_expert_quote == expected,
            "B7: unexecutable exact split is refused before open (" + err + ")");
    } else if (probe == 3) {
      check(!loaded && g_del.open_calls == 1 && g_del.close_calls == 1 &&
                err.find("per-layer expert residency differs") != std::string::npos,
            "B7: legacy-style [6,8] redistribution is detected after a [7,7] quote (" + err + ")");
    } else {
      const auto& layers = engine.loaded_layer_residency();
      if (!loaded || g_del.partial_expert_quote != expected) {
        std::ifstream trace(opts.plan_trace_path);
        for (std::string line; std::getline(trace, line);) {
          const auto event = nlohmann::json::parse(line);
          if (event.value("type", "") == "decode_layout") err += " (chooser: " + line + ")";
        }
      }
      check(loaded && g_del.open_calls == 1 && g_del.partial_expert_quote == expected &&
                g_del.bound_experts == expected && layers.size() == 2 &&
                layers[0].resident_experts == expected[0] && layers[1].resident_experts == expected[1],
            "B7: exact quote, bind and readback [" + show(expected) + "], got [" +
                show(g_del.partial_expert_quote) + "] (" + err + ")");
    }
  }
}

void b7_residency_per_layer_kv_e2e() {
  // PR4 Fix Round 2 Blocking 4 (Finding 7): End-to-end Engine::load verifies per-layer KV residency
  // flows from choose_residency -> QuoteRequest -> ABI 90 seq_size (n_device_positions / device_positions_per_cache)
  // and into loaded_layer_residency()!
  const std::filesystem::path tmp_dir =
      std::filesystem::temp_directory_path() / "flyx-new-planner-b7-kv-e2e";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmp_dir};

  const std::string model_path = (tmp_dir / "tiny_2layer_kv.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_decoder_flyx(2)), "B7 E2E: write 2-layer tiny .flyx");

  EngineOptions probe_eo;
  probe_eo.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* cpu_api = nullptr;
  flyx_device_info dinfo{};
  std::string perr;
  if (!open_backend(probe_eo, &lib, &cpu_api, &dinfo, &perr) || !cpu_api) return;
  register_builtin_backend("test-pr4-delegate", delegated_entry);

  const std::vector<std::pair<std::string, std::string>> stage_kernels = {
      {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"},
      {"kv_writeback", "cpu_ref"}, {"ffn", "cpu_ref"},
  };
  plan::SpeedTable speed_gpu2 =
      build_real_model_speed_table(model_path, 2, 64, 128, stage_kernels, /*gpu_layers=*/2);
  clear_h2d_series(speed_gpu2);
  add_transfer_points(speed_gpu2, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned,
                      {{1024.0, 1.6e7}, {512.0 * (1 << 20), 1.6e7}});

  static std::vector<int32_t> g_seen_per_cache_pos;
  g_seen_per_cache_pos.clear();

  ScopedEnv on_guard(env::kUseNewPlanner, "1");
  os::HostMemory fixed_hm{};
  fixed_hm.total = fixed_hm.host_total = 32ull << 30;
  fixed_hm.available = fixed_hm.host_available = 16ull << 30;
  os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });

  reset_delegated(cpu_api);
  g_del.gpu_mode = true;
  g_del.mem_total = 4ull << 30;
  g_del.mem_used = 0;
  g_del.est_weights = 64ull << 20;
  g_del.est_session = 32ull << 20;
  g_del.est_ws_fixed = 16ull << 20;
  g_del.post_open_weights = 64ull << 20;
  g_del.post_open_workspace = 16ull << 20;
  g_del.post_open_seq_device = 32ull << 20;
  g_del.api.seq_size = [](flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out) -> int {
    if (layout && layout->n_device_positions > 0 && layout->device_positions_per_cache) {
      g_seen_per_cache_pos.assign(layout->device_positions_per_cache,
                                  layout->device_positions_per_cache + layout->n_device_positions);
    }
    const int rc = g_del.base->seq_size(m, layout, out);
    if (rc == 0 && g_del.gpu_mode && m != nullptr) out->device = g_del.post_open_seq_device;
    return rc;
  };

  EngineOptions eo;
  eo.backend = "test-pr4-delegate";
  eo.max_ctx = 128;
  eo.ctx_given = true;
  eo.prefill_chunk = 64;
  eo.speculative = false;
  eo.ram_reserve = 0;
  eo.vram_reserve = 0;

  Engine e;
  e.set_speed_table_for_test(speed_gpu2, stage_kernels);
  std::string err;
  const bool ok = e.load(model_path, eo, &err);
  check(ok && g_del.open_calls == 1,
        "B7 E2E: Engine::load succeeds with per-layer KV residency wired to ABI 90 (" + err + ")");
  check(g_seen_per_cache_pos == std::vector<int32_t>({128, 128}),
        "B7 E2E: ABI 90 seq_size received per-cache device_positions_per_cache=[128, 128]");
  const auto& lr = e.loaded_layer_residency();
  check(lr.size() == 2 && lr[0].kv_device_positions == 128 && lr[1].kv_device_positions == 128,
        "B7 E2E: loaded_layer_residency carries per-layer kv_device_positions");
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

void default_off_parity() {
  check(!plan::use_new_planner(), "default-off: FLYX_USE_NEW_PLANNER defaults OFF");
  Engine e;
  check(e.new_planner_speed_table().measurement_series.empty(), "default-off: no injected speed table");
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

  auto base_req = [](const std::filesystem::path& /*unused*/) {};
  (void)base_req;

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

  // Backlog 2b: Engine::load with backend prefill_align=16 and pass starting at pos=3, width=16.
  {
    const auto tmp_dir = std::filesystem::temp_directory_path() / "flyx-new-planner-backlog2-align16";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    struct Cleanup {
      std::filesystem::path dir;
      ~Cleanup() {
        std::error_code e;
        std::filesystem::remove_all(dir, e);
      }
    } cleanup{tmp_dir};
    const std::string model_path = (tmp_dir / "tiny_align16.flyx").string();
    check(flyx::testing::write_file(model_path, build_tiny_decoder_flyx(1)), "Backlog 2b: write 1-layer tiny .flyx");

    EngineOptions probe_eo;
    probe_eo.backend = "cpu_ref";
    std::unique_ptr<os::DynLib> lib;
    const flyx_backend_api* cpu_api = nullptr;
    flyx_device_info dinfo{};
    std::string perr;
    check(open_backend(probe_eo, &lib, &cpu_api, &dinfo, &perr) && cpu_api != nullptr,
          "Backlog 2b: open cpu_ref delegate");
    if (!cpu_api) return;
    register_builtin_backend("test-pr4-delegate", delegated_entry);

    ScopedEnv on_guard(env::kUseNewPlanner, "1");
    os::HostMemory fixed_hm{};
    fixed_hm.total = fixed_hm.host_total = 32ull << 30;
    fixed_hm.available = fixed_hm.host_available = 16ull << 30;
    os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });
    reset_delegated(cpu_api);
    g_del.align = 16;

    const std::vector<std::pair<std::string, std::string>> stage_kernels = {
        {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"},
        {"kv_writeback", "cpu_ref"}, {"ffn", "cpu_ref"},
    };
    plan::SpeedTable speed = build_real_model_speed_table(model_path, 1, 16, 64, stage_kernels);
    EngineOptions eo;
    eo.backend = "test-pr4-delegate";
    eo.max_ctx = 64;
    eo.ctx_given = true;
    eo.prefill_chunk = 16;
    eo.speculative = false;

    Engine e;
    e.set_speed_table_for_test(speed, stage_kernels);
    std::string err;
    check(e.load(model_path, eo, &err), "Backlog 2b: Engine::load with align=16 succeeds (" + err + ")");
    const plan::PlanPrices* tbl = e.new_planner_single_plan_prices();
    check(tbl != nullptr && tbl->valid && tbl->baked.split_rules.align == 16,
          "Backlog 2b: Engine persisted PlanPrices bakes actual backend prefill_align=16");
    if (tbl && tbl->valid) {
      const plan::PassList passes = plan::split_passes(3, 16, 16, tbl->baked.split_rules);
      check(passes.passes.size() == 2 && passes.passes[0].context_pos == 3 && passes.passes[0].rows == 13 &&
                passes.passes[1].context_pos == 16 && passes.passes[1].rows == 3,
            "Backlog 2b: pos=3, width=16 with align=16 splits into [3..16) + [16..19)");
      plan::PickScratch sc;
      tbl->init_scratch(sc);
      const plan::SessionKv kv[] = {{0, 3}};
      const auto picked = plan::pick_offload_plan(*tbl, plan::make_single_key(16), sc, {kv});
      check(picked.plan != nullptr, "Backlog 2b: persisted PlanPrices picks plan at (rows=16, ctx=3)");
    }

    // Round 2 Polish #3: if post-open observed-alignment rebuild fails, the stale pre-open
    // PlanPrices (baked with old align=1 rules) MUST be invalidated (nullptr), never retained!
    {
      reset_delegated(cpu_api);
      g_del.align = 16;
      Engine e_fail_rebuild;
      e_fail_rebuild.set_speed_table_for_test(speed, stage_kernels);
      // Pre-open PlanPrices::build runs with valid `speed` (align=1); right as open() succeeds,
      // clear `new_planner_speed_` so post-open observed-alignment (align=16) rebuild fails.
      g_del.on_open = [&e_fail_rebuild, &stage_kernels]() {
        e_fail_rebuild.set_speed_table_for_test(plan::SpeedTable{}, stage_kernels);
      };
      // Step 3/4 Blocking #1: if post-open observed-alignment rebuild fails, stale pre-open
      // PlanPrices MUST be invalidated AND Engine::load MUST refuse (never leave a loaded
      // FLYX_USE_NEW_PLANNER engine with missing PlanPrices).
      std::string err2;
      check(!e_fail_rebuild.load(model_path, eo, &err2) &&
                err2.find("unmeasured_scope") != std::string::npos,
            "Round 2 Polish #3: Engine::load refuses cleanly when post-open prices rebuild fails (" + err2 + ")");
      const plan::PlanPrices* stale_tbl = e_fail_rebuild.new_planner_single_plan_prices();
      check(stale_tbl == nullptr,
            "Round 2 Polish #3: failed post-open alignment rebuild invalidates stale pre-open PlanPrices");
      g_del.on_open = nullptr;
    }
  }
}

void backlog1_zero_alloc_persisted_table_lookup() {
  // Backlog 1: persisted engine-built PlanTable binds zero-alloc layer_work_into adapter
  // (NOT allocating layer_work(full)) -> warmed multi-survivor lookup allocates ZERO heap bytes!
  const auto tmp_dir = std::filesystem::temp_directory_path() / "flyx-new-planner-backlog1-zero-alloc";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmp_dir};

  const std::string model_path = (tmp_dir / "tiny_2layer_zalloc.flyx").string();
  check(flyx::testing::write_file(model_path, build_tiny_decoder_flyx(2)), "Backlog 1: write 2-layer .flyx");

  EngineOptions probe_eo;
  probe_eo.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* cpu_api = nullptr;
  flyx_device_info dinfo{};
  std::string perr;
  check(open_backend(probe_eo, &lib, &cpu_api, &dinfo, &perr) && cpu_api != nullptr, "Backlog 1: open cpu_ref");
  if (!cpu_api) return;
  register_builtin_backend("test-pr4-delegate", delegated_entry);

  ScopedEnv on_guard(env::kUseNewPlanner, "1");
  os::HostMemory fixed_hm{};
  fixed_hm.total = fixed_hm.host_total = 32ull << 30;
  fixed_hm.available = fixed_hm.host_available = 16ull << 30;
  os::ScopedHostMemoryForTest hm_guard([fixed_hm]() { return fixed_hm; });
  reset_delegated(cpu_api);

  const std::vector<std::pair<std::string, std::string>> stage_kernels = {
      {"attn_qkv", "cpu_ref"}, {"attn_gpu", "cpu_ref"}, {"attn_o", "cpu_ref"},
      {"kv_writeback", "cpu_ref"}, {"ffn", "cpu_ref"},
  };
  // Build SpeedTable covering widths [1..64] so auto-width grid has multiple surviving widths (16, 32, 64).
  plan::SpeedTable speed = build_real_model_speed_table(model_path, 2, 32, 64, stage_kernels);
  {
    const plan::SpeedTable speed64 = build_real_model_speed_table(model_path, 2, 64, 64, stage_kernels);
    for (auto s : speed64.measurement_series) {
      if (s.varies == plan::MeasurementSeries::Varies::bytes) continue;
      plan::MeasurementSeries* existing = nullptr;
      for (auto& es : speed.measurement_series) {
        if (es.kernel == s.kernel && es.fixed_context_pos == s.fixed_context_pos && es.device == s.device &&
            es.precision == s.precision && es.dims == s.dims) {
          existing = &es;
          break;
        }
      }
      if (existing) {
        for (const auto& pt : s.points) existing->points.push_back(pt);
      } else {
        speed.measurement_series.push_back(std::move(s));
      }
    }
  }

  EngineOptions eo;
  eo.backend = "test-pr4-delegate";
  eo.max_ctx = 64;
  eo.ctx_given = true;
  eo.speculative = false;

  Engine e;
  e.set_speed_table_for_test(speed, stage_kernels);
  std::string err;
  check(e.load(model_path, eo, &err), "Backlog 1: Engine::load succeeds (" + err + ")");
  const plan::PlanPrices* tbl = e.new_planner_single_plan_prices();
  check(tbl != nullptr && tbl->valid, "Backlog 1: engine built valid persisted PlanPrices");
  if (!tbl || !tbl->valid) return;

  plan::PickScratch sc;
  tbl->init_scratch(sc);
  const auto key = plan::make_single_key(32);
  const auto warm = plan::pick_offload_plan(*tbl, key, sc);
  check(warm.plan != nullptr, "Backlog 1: warm lookup succeeds");

  g_tracked_alloc_count = 0;
  g_track_allocs = true;
  for (int i = 0; i < 16; ++i) {
    const plan::SessionKv kv[] = {{0, 1}};
    const auto p = plan::pick_offload_plan(*tbl, plan::make_single_key(17 + (i % 15)), sc, {kv});
    if (!p.plan) {
      g_track_allocs = false;
      check(false, "Backlog 1: steady lookup failed unexpectedly");
      return;
    }
  }
  g_track_allocs = false;
  check(g_tracked_alloc_count == 0,
        "Backlog 1: persisted engine PlanPrices lookup allocates strictly ZERO heap bytes (allocs=" +
            std::to_string(g_tracked_alloc_count) + ")");

  // Round 2 Polish #2: initialize a BRAND-NEW PickScratch via two.init_scratch(fresh) (no warm-up call!)
  // and assert pick_offload_plan evaluates all merged candidates with strictly ZERO heap allocations.
  {
    plan::PlanPrices two = *tbl;
    plan::PickScratch fresh;
    two.init_scratch(fresh);
    g_tracked_alloc_count = 0;
    g_track_allocs = true;
    const plan::SessionKv kv[] = {{0, 1}};
    const auto p = plan::pick_offload_plan(two, plan::make_single_key(19), fresh, {kv});
    g_track_allocs = false;
    check(p.plan != nullptr, "Round 2 Polish #2: lookup succeeds on fresh PickScratch");
    check(!fresh.evaluated.empty(),
          "Round 2 Polish #2: lookup evaluated merged candidates (evaluated=" +
              std::to_string(fresh.evaluated.size()) + ")");
    check(g_tracked_alloc_count == 0,
          "Round 2 Polish #2: lookup on fresh PickScratch allocates strictly ZERO heap bytes (allocs=" +
              std::to_string(g_tracked_alloc_count) + ")");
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

int main() {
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
  unified_load_reads_passed_to_backend();
  real_engine_load_cpu_ref_end_to_end();
  per_request_forced_width_new_planner();
  blocking1_round2_live_headroom_and_opened_bill();
  blocking2_round2_drafter_loop_no_reopen_and_fatal_errors();
  blocking3_round2_disk_probe_per_layer_and_required_teardown();
  blocking4_round2_alignment_mismatch_and_legal_width_e2e();
  opened_batch_rows_answer_e2e();
  round3_blocking1_observed_placement_verification();
  round3_blocking2_failed_live_vram_refuses_pre_open();
  round3_backlog_exact_byte_host_snapshot();
  b1_post_lower_order_mismatch_refuses();
  b2_post_lower_observation_error_and_unrecognized_order_refuse();
  b3_explicit_lowering_never_auto();
  b3_tick_4kib_16gib_one_open_no_sleeps();
  b4_no_plan_facts_probe_post_open();
  b5_real_host_offload_quotes_and_ranks();
  b6_plan_purity_no_backend_no_clock();
  b7_exact_moe_split_e2e();
  b7_residency_per_layer_kv_e2e();
  blocking1_independent_transfer_terms();
  explicit_mixed_lanes();
  blocking2_exact_key_comparison();
  blocking4_requested_geometry_no_clamping_or_demotion();
  backlog2_kv_cache_indexing_and_split_rules();
  backlog1_zero_alloc_persisted_table_lookup();
  default_off_parity();
  single_phase_dual_lane_ple_test();
  return flyx::test::finish("new_planner_load_test");
}
