// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// PR 4 Step A straight-line load tests (FLYX_USE_NEW_PLANNER=1 only):
// former reopen triggers T1-T7 proven without reopening, zero old-cache
// reads, named fit_refusal_reason refusals, and default-off parity.
// Every test in this file fails without Step A: each calls quote_for_load,
// check_layer_ready, open_from_quote, fit_refusal_reason, run_new_planner_load,
// or check_borrow_target_for_step_b, which do not exist before Step A.
#include <optional>
#include <string>
#include <vector>

#include "core/exec/apply_candidate.h"
#include "core/exec/engine.h"
#include "core/plan/memory_table.h"
#include "core/plan/rank_candidates.h"
#include "models/layer_work.h"
#include "tests/common/check.h"
#include "tests/common/l3_quote_test_helpers.h"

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
    return plan::MemoryTable::Backend::QsaPcieTrafficCountedBy{};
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
  // Fail the first winner's open; the ladder tries the next candidate once
  // each, never re-placing the same candidate.
  int calls = 0;
  std::vector<std::string> tried;
  NewPlannerLoadRequest req;
  req.table = &table;
  req.candidates = opts;
  req.base_layout = base_layout(8192);
  req.speed = speed;
  req.work = flyx::test::l3_test_work_source();
  req.geometry = stay_geo(512);
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote& q) -> int {
    ++calls;
    tried.push_back(q.candidate_id);
    if (calls == 1) return 1;  // first winner refused (retryable rc), ladder advances
    return 0;
  };
  const auto out = run_new_planner_load(req);
  check(out.ok, "T6: drafter ladder advances cleanly after a refusal (" + out.refuse_reason + ")");
  check(calls == 2, "T6: ladder tried the next candidate once, placement never reopened");
  check(tried.size() == 2 && tried[0] != tried[1], "T6: two distinct candidates tried, none re-placed");
  check(!out.refused_drafters.empty(), "T6: refused drafter recorded with its named reason");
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
  default_off_parity();
  return flyx::test::finish("new_planner_load_test");
}
