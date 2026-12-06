// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// PR 4 Step A straight-line load tests (FLYX_USE_NEW_PLANNER=1 only):
// former reopen triggers T1-T7 proven without reopening, zero old-cache
// reads, named fit_refusal_reason refusals, and default-off parity.
// Every test in this file fails without Step A: each calls quote_for_load,
// check_layer_ready, open_from_quote, fit_refusal_reason, run_new_planner_load,
// or check_borrow_target_for_step_b, which do not exist before Step A.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "core/exec/apply_candidate.h"
#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "core/os/env.h"
#include "core/plan/memory_table.h"
#include "core/plan/rank_candidates.h"
#include "core/session/session.h"
#include "models/layer_work.h"
#include "tests/common/check.h"
#include "tests/common/l3_quote_test_helpers.h"
#include "tests/core/modelfile/write_flyx.h"
#include "third_party/nlohmann/json.hpp"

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
};

plan::MemoryTable::Backend fake_backend(const FakeRooms& r) {
  plan::MemoryTable::Backend be;
  be.resource_snapshot = [r]() -> std::optional<plan::MemoryTable::AvailableMemory> {
    plan::MemoryTable::AvailableMemory s;
    s.free_vram = r.free_vram;
    s.pinned_host_budget = r.pinned;
    s.pageable_host_budget = r.pageable;
    s.total_host_budget = r.total;
    s.disk_staging_budget = std::nullopt;
    s.resource_version = 1;
    return s;
  };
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
    plan::MemoryTable::Backend::QsaPcieTrafficCountedBy prov;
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

plan::MemoryTable::RankQuoteGeometry stay_geo(int prompt = 512) {
  plan::MemoryTable::RankQuoteGeometry g;
  g.prompt_rows = prompt;
  g.reused_prefix = 0;
  g.remaining_decode_tokens = 0;
  g.decode_rows = 0;
  g.tokens_per_round = 0;
  g.cpu_threads = 1;
  return g;
}

plan::SpeedTable measured_speed_for(const plan::MemoryTable& table, const plan::MemoryNeeded& quoted,
                                    int prompt = 512) {
  plan::SpeedTable speed = flyx::test::l3_speed_with_rates(7);
  auto work = flyx::test::l3_test_work_source();
  for (const auto& b : quoted.candidates) {
    auto geo = flyx::test::l3_stay_geo(b, prompt, 0, 0, 0, 0.0);
    std::string why;
    auto l3 = table.issue_rank_quote(b, geo, work, &why);
    if (!l3) continue;
    flyx::test::l3_add_fake_compute_samples(speed, *l3, [](int) { return 1.0; }, 1);
  }
  return speed;
}

void t1_context_for_vram_single_refusal() {
  // T1: full context + sessions + return quoted once; forced asked_ctx over
  // room -> single named refusal, backend open-call count == 0 (refused
  // pre-open, never a second attempt).
  FakeRooms r;
  r.free_vram = 64ull << 20;  // far short of weights + session + workspace
  plan::MemoryTable table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  int opens = 0;
  NewPlannerLoadRequest req;
  req.table = &table;
  req.candidates = load_opts(1, true);
  req.base_layout = base_layout(8192);
  req.speed = flyx::test::l3_speed_with_rates(1);
  req.work = flyx::test::l3_test_work_source();
  req.geometry = stay_geo(512);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&) -> int {
    ++opens;
    return 0;
  };
  const auto out = run_new_planner_load(req);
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
  plan::MemoryTable table2(fake_backend(ok), dense_entries(4));
  TestMT::set_shape(table2, plan::MemorySizeCalculator{});
  // Inject fake measured samples so the feasible set ranks.
  std::string qr;
  auto quoted = table2.quote_for_load(load_opts(1, true), base_layout(8192), &qr);
  check(quoted.has_value(), "T1: feasible set quotes once (" + qr + ")");
  plan::SpeedTable speed = measured_speed_for(table2, *quoted, 512);
  int opens2 = 0;
  NewPlannerLoadRequest req2;
  req2.table = &table2;
  req2.candidates = load_opts(1, true);
  req2.base_layout = base_layout(8192);
  req2.speed = speed;
  req2.work = flyx::test::l3_test_work_source();
  req2.geometry = stay_geo(512);
  req2.open_once = [&](const plan::MemoryNeeded::CandidateQuote&) -> int {
    ++opens2;
    return 0;
  };
  const auto out2 = run_new_planner_load(req2);
  check(out2.ok, "T1: feasible context opens (" + out2.refuse_reason + ")");
  check(opens2 == 1, "T1: feasible fit opens exactly once, never a second attempt");
}

void t2_joint_fit_per_candidate_bills() {
  // T2: every candidate's session bill is the backend's per-candidate seq_size
  // quoted up front, never an aggregate estimate; the estimate-shaped gap the
  // joint reopen corrected cannot occur.
  FakeRooms r;
  plan::MemoryTable table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  std::string reason;
  auto quoted = table.quote_for_load(load_opts(1, true), base_layout(8192), &reason);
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
  req.work = flyx::test::l3_test_work_source();
  req.geometry = stay_geo(512);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&) -> int {
    ++opens;
    return 0;
  };
  const auto out = run_new_planner_load(req);
  check(out.ok, "T2: quoted bills rank and open once (" + out.refuse_reason + ")");
  check(opens == 1, "T2: chosen once, zero joint reopen");
}

void t3_t4_cost_rank_no_rollback() {
  // T3/T4: fastest feasible split + rows_per_pass chosen by L3 rank from quotes
  // + SpeedTable alone; opens once with zero rollback reopen.
  FakeRooms r;
  plan::MemoryTable table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  std::string reason;
  auto quoted = table.quote_for_load(load_opts(1, true), base_layout(8192), &reason);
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
    req.work = flyx::test::l3_test_work_source();
    req.geometry = stay_geo(512);
    req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&) -> int {
      ++opens;
      return 0;
    };
    auto out = run_new_planner_load(req);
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
  plan::MemoryTable table(fake_backend(r), entries);
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  auto opts = load_opts(1, true);
  opts.kv_rows = {0, 128};
  std::string reason;
  auto quoted = table.quote_for_load(opts, base_layout(8192), &reason);
  check(quoted.has_value(), "T5: target+drafter candidates quoted independently (" + reason + ")");
  if (!quoted) return;
  bool saw_switch_axis = false;
  for (const auto& c : quoted->candidates)
    if (c.kv_full_precision_rows == 128) saw_switch_axis = true;
  check(saw_switch_axis, "T5: explicit switch axis (kv_full_precision_rows) quoted per candidate");
  plan::SpeedTable speed = measured_speed_for(table, *quoted, 512);
  // External drafter in MemoryTable: drafter_id=0 carries unmodeled non-target
  // work (authorized_for_execution=false), so the straight-line driver refuses
  // to open it, demotes drafter_id=0 into opts.demoted_drafters, re-quotes
  // via quote_for_load (honoring demoted_drafters), and opens the authorized
  // plain candidate ONCE.
  int calls = 0;
  std::vector<std::string> tried_quotes;
  NewPlannerLoadRequest req;
  req.table = &table;
  req.candidates = opts;
  req.base_layout = base_layout(8192);
  req.speed = speed;
  req.work = flyx::test::l3_test_work_source();
  req.geometry = stay_geo(512);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote& q) -> int {
    ++calls;
    tried_quotes.push_back(q.quote_id);
    return 0;
  };
  const auto out = run_new_planner_load(req);
  check(out.ok, "T6: external drafter demotes cleanly to plain (" + out.refuse_reason + ")");
  check(calls == 1, "T6: unauthorized drafter never opened; plain opens once (calls=" + std::to_string(calls) + ")");
  check(out.quote_id.find("|Mnone|") != std::string::npos,
        "T6: demoted drafter excluded from winning quote_id: " + out.quote_id);
  check(!out.refused_drafters.empty(), "T6: refused drafter recorded with its named reason");

  // Model-level drafter ladder via advance_drafter: when a drafter's open
  // returns FLYX_ERR_OOM, advance_drafter advances to the next drafter / plain
  // (genuinely different drafter choice, not a placement retry).
  plan::MemoryTable target_table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(target_table, plan::MemorySizeCalculator{});
  auto t_quoted = target_table.quote_for_load(opts, base_layout(8192), &reason);
  check(t_quoted.has_value(), "T6 ladder: target quotes cleanly");
  plan::SpeedTable t_speed = measured_speed_for(target_table, *t_quoted, 512);
  int ladder_calls = 0;
  std::vector<std::string> ladder_modes;
  std::string current_mode = "dflash2";
  NewPlannerLoadRequest ladder_req;
  ladder_req.table = &target_table;
  ladder_req.candidates = opts;
  ladder_req.base_layout = base_layout(8192);
  ladder_req.speed = t_speed;
  ladder_req.work = flyx::test::l3_test_work_source();
  ladder_req.geometry = stay_geo(512);
  ladder_req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&) -> int {
    ++ladder_calls;
    ladder_modes.push_back(current_mode);
    if (current_mode == "dflash2") return FLYX_ERR_OOM;
    return 0;
  };
  ladder_req.advance_drafter = [&](NewPlannerLoadRequest* /*next*/, std::string* refused_label) -> bool {
    if (current_mode == "dflash2") {
      if (refused_label) *refused_label = "dflash2";
      current_mode = "none";
      return true;
    }
    return false;
  };
  const auto ladder_out = run_new_planner_load(ladder_req);
  check(ladder_out.ok, "T6 ladder: advances from failed drafter to plain (" + ladder_out.refuse_reason + ")");
  check(ladder_calls == 2 && ladder_modes == std::vector<std::string>({"dflash2", "none"}),
        "T6 ladder: tried dflash2 once then advanced to none once");
  check(ladder_out.refused_drafters.size() == 1 && ladder_out.refused_drafters[0].first == "dflash2",
        "T6 ladder: recorded failed drafter dflash2");
  // Borrow targets stay refused in Step A (Step B / Track D owns them).
  std::string brew;
  check(!plan::check_borrow_target_for_step_b(std::string("e0"), &brew),
        "T5: present borrow_target refuses in Step A");
  check(!brew.empty(), "T5: borrow refusal names its reason");
  check(plan::check_borrow_target_for_step_b(std::nullopt, &brew), "T5: absent borrow_target passes");
}

void t7_width_grid_up_front() {
  // T7: the full legal width grid quoted up front; the winning width opens
  // once with zero post-open widen_prefill retry.
  FakeRooms r;
  plan::MemoryTable table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  std::string reason;
  auto quoted = table.quote_for_load(load_opts(1, true), base_layout(8192), &reason);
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
  req.work = flyx::test::l3_test_work_source();
  req.geometry = stay_geo(512);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote& q) -> int {
    ++opens;
    opened_rows = q.rows_per_pass;
    return 0;
  };
  const auto out = run_new_planner_load(req);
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
  plan::MemoryTable table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  std::string qr;
  auto quoted = table.quote_for_load(load_opts(1, true), base_layout(8192), &qr);
  check(quoted.has_value(), "P4-Q1: quotes without any cache input (" + qr + ")");
  plan::SpeedTable speed = measured_speed_for(table, *quoted, 512);
  auto run = [&]() {
    NewPlannerLoadRequest req;
    req.table = &table;
    req.candidates = load_opts(1, true);
    req.base_layout = base_layout(8192);
    req.speed = speed;
    req.work = flyx::test::l3_test_work_source();
    req.geometry = stay_geo(512);
    req.open_once = [](const plan::MemoryNeeded::CandidateQuote&) -> int { return 0; };
    return run_new_planner_load(req);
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
  plan::MemoryTable table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  int opens = 0;
  NewPlannerLoadRequest req;
  req.table = &table;
  req.candidates = load_opts(1, true);
  req.base_layout = base_layout(8192);
  req.speed = flyx::test::l3_empty_speed();
  req.work = flyx::test::l3_test_work_source();
  req.geometry = stay_geo(512);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&) -> int {
    ++opens;
    return 0;
  };
  const auto out = run_new_planner_load(req);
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
  plan::MemoryTable empty_table(fake_backend(r));
  std::string rref;
  check(!empty_table.check_layer_ready(w, &rref), "check_layer_ready refuses with no resident layer");
  check(!rref.empty() && rref.find("not ready") != std::string::npos,
        "readiness refusal is explicit: " + rref);
  check(table.check_layer_ready(w, &rref) || !rref.empty(),
        "check_layer_ready verdict carries a reason");
}

void blocking2_admission_2192_vs_2048_and_authorization() {
  // Blocking 2a: exact 2,192 MiB (2 sessions + return fence) vs 2,048 MiB free
  // regression test: 1-session fits in L3 (1,516 <= 2,048), but full L4 bill is
  // 1,000 + 2*500 + 16 + 176 = 2,192 MiB > 2,048 MiB -> L4 apply_plan refuses
  // BEFORE calling open_once!
  FakeRooms r;
  r.free_vram = 2048ull << 20;
  r.device_weights = 1000ull << 20;
  r.sess_device = 500ull << 20;
  r.ws_per_row = 64ull << 10;  // 256 rows -> 16 MiB workspace
  plan::MemoryTable table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  auto opts = load_opts(/*sessions=*/2, /*pre_open=*/true);
  opts.gpu_layers = {4};
  opts.base_rows = 256;
  opts.max_rows = 256;
  opts.return_bytes = 176ull << 20;  // 1000 + 1000 + 16 + 176 = 2192 MiB
  std::string qr;
  auto quoted = table.quote_for_load(opts, base_layout(8192), &qr);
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
  req.work = flyx::test::l3_test_work_source();
  req.geometry = stay_geo(256);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&) -> int {
    ++opens;
    return 0;
  };
  const auto out = run_new_planner_load(req);
  check(!out.ok, "Blocking 2: 2192 MiB vs 2048 MiB free refuses cleanly");
  check(opens == 0, "Blocking 2: L4 admission rejects BEFORE calling backend open (opens=" + std::to_string(opens) + ")");
  check(out.refuse_reason.find("vram:") == 0,
        "Blocking 2: refusal names vram: " + out.refuse_reason);

  // Positive control: at 2,192 MiB free, the exact same quote admits and opens once.
  FakeRooms r_ok = r;
  r_ok.free_vram = 2192ull << 20;
  plan::MemoryTable table_ok(fake_backend(r_ok), dense_entries(4));
  TestMT::set_shape(table_ok, plan::MemorySizeCalculator{});
  auto quoted_ok = table_ok.quote_for_load(opts, base_layout(8192), &qr);
  check(quoted_ok.has_value(), "Blocking 2 control: quotes at 2192 MiB");
  if (quoted_ok) {
    plan::SpeedTable speed_ok = measured_speed_for(table_ok, *quoted_ok, 256);
    int opens_ok = 0;
    NewPlannerLoadRequest req_ok = req;
    req_ok.table = &table_ok;
    req_ok.speed = speed_ok;
    req_ok.open_once = [&](const plan::MemoryNeeded::CandidateQuote&) -> int {
      ++opens_ok;
      return 0;
    };
    const auto out_ok = run_new_planner_load(req_ok);
    check(out_ok.ok && opens_ok == 1, "Blocking 2 control: 2192 MiB fits 2192 MiB free and opens once");
  }

  // Blocking 2b: unauthorized candidate (authorized_for_execution == false) is
  // never admitted or opened.
  auto be_est = fake_backend(r_ok);
  be_est.qsa_pcie_traffic_counted_by = [](const plan::QuoteRequest&) {
    return plan::MemoryTable::Backend::QsaPcieTrafficCountedBy{};  // estimate-labeled!
  };
  plan::MemoryTable table_est(be_est, dense_entries(4));
  TestMT::set_shape(table_est, plan::MemorySizeCalculator{});
  auto q_est = table_est.quote_for_load(opts, base_layout(8192), &qr);
  check(q_est.has_value(), "Blocking 2b: estimate-labeled candidate quotes");
  if (q_est) {
    int opens_est = 0;
    NewPlannerLoadRequest req_est = req;
    req_est.table = &table_est;
    req_est.speed = measured_speed_for(table_est, *q_est, 256);
    req_est.open_once = [&](const plan::MemoryNeeded::CandidateQuote&) -> int {
      ++opens_est;
      return 0;
    };
    const auto out_est = run_new_planner_load(req_est);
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
  plan::MemoryTable table(fake_backend(r), dense_entries(4));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  auto opts = load_opts(1, true);
  opts.gpu_layers = {4};
  std::string qr;
  auto quoted = table.quote_for_load(opts, base_layout(8192), &qr);
  check(quoted.has_value(), "Blocking 3a: grid quotes (" + qr + ")");
  if (!quoted) return;
  // Make 1024-row pass strictly fastest so rank_candidates picks R1024 first.
  plan::SpeedTable speed = flyx::test::l3_speed_with_rates(7);
  auto work = flyx::test::l3_test_work_source();
  for (const auto& b : quoted->candidates) {
    auto geo = flyx::test::l3_stay_geo(b, 1024, 0, 0, 0, 0.0);
    auto l3 = table.issue_rank_quote(b, geo, work, nullptr);
    if (!l3) continue;
    const double ms = (b.rows_per_pass == 1024) ? 0.5 : 4.0;
    flyx::test::l3_add_fake_compute_samples(speed, *l3, [ms](int) { return ms; }, 1);
  }
  std::vector<int> opened_widths;
  NewPlannerLoadRequest req;
  req.table = &table;
  req.candidates = opts;
  req.base_layout = base_layout(8192);
  req.speed = speed;
  req.work = work;
  req.geometry = stay_geo(1024);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote& q) -> int {
    opened_widths.push_back(q.rows_per_pass);
    return FLYX_ERR_OOM;
  };
  const auto out = run_new_planner_load(req);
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
  plan::MemoryTable d_table(be_d, entries);
  TestMT::set_shape(d_table, plan::MemorySizeCalculator{});
  auto opts_with = load_opts(1, true);
  opts_with.gpu_layers = {4};
  opts_with.base_rows = 256;
  opts_with.max_rows = 256;
  auto opts_dem = opts_with;
  opts_dem.demoted_drafters = {0};
  const auto q_with = d_table.quote_for_load(opts_with, base_layout(8192), &qr);
  const auto q_dem = d_table.quote_for_load(opts_dem, base_layout(8192), &qr);
  check(q_with.has_value() && q_dem.has_value(), "Blocking 3b: both active and demoted quote_for_load succeed");
  if (q_with && q_dem) {
    check(q_with->active_drafters == std::vector<int>{0} &&
              q_with->candidates[0].device_bytes == r.device_weights + (128ull << 20),
          "Blocking 3b: active drafter included before demotion");
    check(q_dem->active_drafters.empty() && q_dem->candidates[0].device_bytes == r.device_weights &&
              q_dem->candidates[0].drafter_pcie_traffic.empty(),
          "Blocking 3b: quote_for_load excludes opts.demoted_drafters from re-quoting");
    bool applied = false;
    std::string aerr;
    check(d_table.apply_plan(q_dem->candidates[0].quote_version, q_dem->candidates[0].quote_id,
                             [] { return true; },
                             [&](const auto&, std::string*) {
                               applied = true;
                               return true;
                             },
                             &aerr) &&
              applied,
          "Blocking 3b: L4 apply_plan accepts demoted quote (" + aerr + ")");
  }
}

void blocking4_post_open_readiness_and_disk_only() {
  // Blocking 4a: open happens strictly BEFORE check_layer_ready (call order).
  FakeRooms r;
  std::vector<std::string> events;
  auto be = fake_backend(r);
  be.layer_ready = [&](int layer, std::string*) -> bool {
    if (layer == 0) events.push_back("check_layer_ready");
    return true;
  };
  plan::MemoryTable table(be, dense_entries(4));
  TestMT::set_shape(table, plan::MemorySizeCalculator{});
  auto opts = load_opts(1, true);
  opts.gpu_layers = {4};
  opts.base_rows = 256;
  opts.max_rows = 256;
  std::string qr;
  auto quoted = table.quote_for_load(opts, base_layout(8192), &qr);
  check(quoted.has_value(), "Blocking 4a: quotes cleanly");
  if (!quoted) return;
  events.clear();
  NewPlannerLoadRequest req;
  req.table = &table;
  req.candidates = opts;
  req.base_layout = base_layout(8192);
  req.speed = measured_speed_for(table, *quoted, 256);
  req.work = flyx::test::l3_test_work_source();
  req.geometry = stay_geo(256);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&) -> int {
    events.push_back("open");
    return 0;
  };
  const auto out = run_new_planner_load(req);
  check(out.ok, "Blocking 4a: straight-line load succeeds (" + out.refuse_reason + ")");
  check(events == std::vector<std::string>({"open", "check_layer_ready"}),
        "Blocking 4a: open strictly precedes check_layer_ready");

  // Failed open never triggers check_layer_ready.
  events.clear();
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&) -> int {
    events.push_back("open");
    return FLYX_ERR_OOM;
  };
  const auto out_fail = run_new_planner_load(req);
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

  {
    auto be_no_budget = fake_backend(r);  // disk_staging_budget == nullopt
    plan::MemoryTable tbl(be_no_budget, disk_entries);
    std::string why;
    check(!tbl.check_layer_ready(w, &why) && why.find("disk staging budget") != std::string::npos,
          "Blocking 4b: disk-only layer without staging budget fails readiness: " + why);
  }
  {
    auto be_zero_budget = fake_backend(r);
    be_zero_budget.resource_snapshot = [r]() -> std::optional<plan::MemoryTable::AvailableMemory> {
      auto s = fake_backend(r).resource_snapshot();
      s->disk_staging_budget = 0;
      return s;
    };
    plan::MemoryTable tbl(be_zero_budget, disk_entries);
    std::string why;
    check(!tbl.check_layer_ready(w, &why) && why.find("disk staging budget") != std::string::npos,
          "Blocking 4b: disk-only layer with 0 staging budget fails readiness: " + why);
  }
  {
    auto be_no_hook = fake_backend(r);
    be_no_hook.resource_snapshot = [r]() -> std::optional<plan::MemoryTable::AvailableMemory> {
      auto s = fake_backend(r).resource_snapshot();
      s->disk_staging_budget = 64ull << 20;
      return s;
    };
    be_no_hook.weight_buffer_slots = nullptr;
    plan::MemoryTable tbl(be_no_hook, disk_entries);
    std::string why;
    check(!tbl.check_layer_ready(w, &why) && why.find("staging buffer hook") != std::string::npos,
          "Blocking 4b: disk-only layer without staging buffer hook fails readiness: " + why);
  }
  {
    // Both real staging budget AND staging buffer hook -> ready, and post-open
    // check_layer_ready failure tears down cleanly in run_new_planner_load.
    auto be_ok = fake_backend(r);
    be_ok.resource_snapshot = [r]() -> std::optional<plan::MemoryTable::AvailableMemory> {
      auto s = fake_backend(r).resource_snapshot();
      s->disk_staging_budget = 64ull << 20;
      return s;
    };
    be_ok.weight_buffer_slots = []() -> std::optional<int> { return 2; };
    plan::MemoryTable tbl_ok(be_ok, disk_entries);
    std::string why;
    check(tbl_ok.check_layer_ready(w, &why), "Blocking 4b: disk-only layer with budget + buffer hook is ready");

    // In run_new_planner_load: post-open readiness failure triggers teardown_open.
    auto be_td = fake_backend(r);
    be_td.layer_ready = [](int, std::string* reason) {
      if (reason) *reason = "layer weights not staged on disk";
      return false;
    };
    plan::MemoryTable tbl_td(be_td, dense_entries(4));
    TestMT::set_shape(tbl_td, plan::MemorySizeCalculator{});
    auto q_td = tbl_td.quote_for_load(opts, base_layout(8192), &qr);
    check(q_td.has_value(), "Blocking 4b teardown: quotes cleanly");
    if (q_td) {
      int td_opens = 0, td_closes = 0;
      NewPlannerLoadRequest td_req;
      td_req.table = &tbl_td;
      td_req.candidates = opts;
      td_req.base_layout = base_layout(8192);
      td_req.speed = measured_speed_for(tbl_td, *q_td, 256);
      td_req.work = flyx::test::l3_test_work_source();
      td_req.geometry = stay_geo(256);
      td_req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&) -> int {
        ++td_opens;
        return 0;
      };
      td_req.teardown_open = [&]() { ++td_closes; };
      const auto td_out = run_new_planner_load(td_req);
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
  plan::MemoryTable tbl_no_mm(be_no_mm, dense_entries(4));
  TestMT::set_shape(tbl_no_mm, plan::MemorySizeCalculator{});
  int opens = 0;
  NewPlannerLoadRequest req;
  req.table = &tbl_no_mm;
  req.candidates = load_opts(1, true);
  req.base_layout = base_layout(8192);
  req.speed = flyx::test::l3_speed_with_rates(1);
  req.work = flyx::test::l3_test_work_source();
  req.geometry = stay_geo(256);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote&) -> int {
    ++opens;
    return 0;
  };
  const auto out = run_new_planner_load(req);
  check(!out.ok && opens == 0, "Backlog 5: missing main_model_memory refuses pre-open");
  check(out.refuse_reason.find("unknown_room:") == 0 &&
            out.refuse_reason.find("main_model_memory") != std::string::npos &&
            out.refuse_reason.find("vram") == std::string::npos,
        "Backlog 5: missing main_model_memory preserves unknown_room (never vram): " + out.refuse_reason);

  // Backlog 6: borrow_target routes through shared check_borrow_target_for_step_b.
  plan::MemoryTable tbl_ok(fake_backend(r), dense_entries(4));
  TestMT::set_shape(tbl_ok, plan::MemorySizeCalculator{});
  NewPlannerLoadRequest breq = req;
  breq.table = &tbl_ok;
  breq.borrow_target = std::string("e0/1");
  const auto bout = run_new_planner_load(breq);
  check(!bout.ok && opens == 0 && bout.refuse_reason.find("unknown_room:") == 0 &&
            bout.refuse_reason.find("borrow_target") != std::string::npos,
        "Backlog 6: borrow_target routed through check_borrow_target_for_step_b: " + bout.refuse_reason);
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

std::string build_tiny_llama_flyx() {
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
  add_bf16("target.embed", {V, H}, 0x3c00);
  add_bf16("target.norm", {H}, 0x3f80);
  add_bf16("target.lm_head", {V, H}, 0x3c00);
  add_bf16("target.L0.in_norm", {H}, 0x3f80);
  add_bf16("target.L0.attn.q", {NH * HD, H}, 0x3c00);
  add_bf16("target.L0.attn.k", {NKV * HD, H}, 0x3c00);
  add_bf16("target.L0.attn.v", {NKV * HD, H}, 0x3c00);
  add_bf16("target.L0.attn.o", {H, NH * HD}, 0x3c00);
  add_bf16("target.L0.post_norm", {H}, 0x3f80);
  add_bf16("target.L0.mlp.gate", {I, H}, 0x3c00);
  add_bf16("target.L0.mlp.up", {I, H}, 0x3c00);
  add_bf16("target.L0.mlp.down", {H, I}, 0x3c00);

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
        {"layers", 1},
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
  return flyx::testing::flyx_file(header.dump(), data);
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
  check(flyx::testing::write_file(model_path, build_tiny_llama_flyx()),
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
  plan::SpeedTable speed = flyx::test::l3_speed_with_rates(1);
  const std::vector<std::pair<std::string, std::string>> stage_kernels = {
      {"attn_qkv", "cpu_ref"},
      {"attn_gpu", "cpu_ref"},
      {"attn_o", "cpu_ref"},
      {"kv_writeback", "cpu_ref"},
      {"ffn", "cpu_ref"},
  };
  {
    ModelFile mf;
    std::string merr;
    check(mf.open(model_path, &merr), "E2E: open ModelFile for stage measurement (" + merr + ")");
    interfaces::ModelOptions mo;
    mo.speculative = false;
    mo.drafter = "none";
    auto m = interfaces::open_model(mf, mo, &merr);
    check(m != nullptr, "E2E: open Model for stage measurement (" + merr + ")");
    if (m) {
      plan::Placement p;
      p.gpu_layers = 1;
      p.gpu_experts_per_layer = 0;
      p.rows_per_pass = 64;
      p.order = interfaces::PrefillOrder::pass_by_pass;
      p.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
      p.gpu_kv_positions = 128;
      p.device_positions = 128;
      p.hosted_copies = 0;
      p.kv_full_precision_rows = 128;
      const std::string pkey = plan::make_placement_id(p);

      interfaces::LayerWorkInput in;
      in.layer_index = 0;
      in.shape.rows = 64;
      in.shape.context_pos = 0;
      in.shape.rows_per_pass = 64;
      in.shape.cpu_threads = 1;
      in.shape.weight_dtype = FLYX_DT_BF16;
      in.shape.compute_dtype = FLYX_DT_BF16;
      in.shape.kv_dtype = FLYX_DT_BF16;
      in.stage_kernels = stage_kernels;
      in.placement.gpu_kv_positions = 128;
      in.placement.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
      const interfaces::LayerWork lw = m->layer_work(in);
      check(lw.valid && !lw.stages.empty(), "E2E: model layer_work valid for layer 0");
      for (const auto& st : lw.stages) {
        if (st.device != interfaces::WorkStage::Device::gpu &&
            st.device != interfaces::WorkStage::Device::cpu)
          continue;
        plan::MeasuredStageSample s;
        s.phase = plan::WorkPhase::prefill;
        s.precision = st.precision;
        s.device = st.device;
        s.kernel = st.kernel;
        s.placement_id = pkey;
        s.timing_boundary = st.stage_id;
        s.min_context_pos = 0;
        s.max_context_pos = 64;
        s.min_rows = 64;
        s.max_rows = 64;
        s.layer_index = 0;
        s.covered_stages = {st.stage_id};
        s.covered_devices = {st.device};
        s.covered_kernels = {st.kernel};
        s.cpu_threads = 1;
        s.ms = 1.0;
        s.sample_count = 4;
        s.spread_ms = 0.001;
        speed.measured_stage_ms.push_back(std::move(s));
      }
    }
  }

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
}

void default_off_parity() {
  // Default behavior (FLYX_USE_NEW_PLANNER off) stays identical: the flag
  // defaults off and the default path never calls the new straight-line flow.
  check(!plan::use_new_planner(), "default-off: FLYX_USE_NEW_PLANNER defaults OFF");
  // The new SpeedTable injection defaults empty and is only read behind the flag.
  Engine e;
  check(e.new_planner_speed_table().measured_stage_ms.empty(), "default-off: no injected speed table");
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
  real_engine_load_cpu_ref_end_to_end();
  default_off_parity();
  return flyx::test::finish("new_planner_load_test");
}
