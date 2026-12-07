// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan_record_json omits the empty measured_time_diff field so the default
// telemetry payload is unchanged (the picked OffloadPlan plus its price parts
// log here from Step 4), and emits the key once populated.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "core/exec/plan_shadow.h"
#include "core/os/env.h"
#include "core/plan/memory_table.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/residency_fitter.h"
#include "core/resources/ledger.h"
#include "models/layer_work.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace flyx::plan {
struct MemoryTableTestAccess {
  static std::optional<std::string> check_entries(const std::vector<MemoryEntry>& entries) {
    return MemoryTable::check_entries(entries);
  }
};
}  // namespace flyx::plan

int main() {
  flyx::test::print_passes = true;

  {  // Empty selector fields stay out of the record, compact or not.
    PlanRecord r;
    r.present = true;
    const std::string full = plan_record_json(r, false);
    check(full.find("measured_time_diff") == std::string::npos,
          "empty measured_time_diff emits no key (full)");
    const std::string compact = plan_record_json(r, true);
    check(compact.find("measured_time_diff") == std::string::npos,
          "empty measured_time_diff emits no key (compact)");
  }

  {  // Populated fields are emitted with their entries.
    PlanRecord r;
    r.present = true;
    plan::MeasuredTimeDiff n;
    n.compared_with = plan::MeasuredTimeDiff::ComparedWith::narrower_pass;
    n.scope = "prefill";
    n.candidate_id = "L0/E0/R1024";
    n.pass_pos = 0;
    n.stage_id = "attn_gpu";
    n.measured_ms = 30.72;
    n.ratio = 1.2;
    n.sample_count = 4;
    n.has_enough_samples = true;
    n.narrower_rows = 256;
    n.wider_rows = 512;
    n.narrower_ms_per_row = 0.05;
    n.wider_ms_per_row = 0.06;
    r.measured_time_diff.push_back(n);
    plan::MeasuredTimeDiff d;
    d.compared_with = plan::MeasuredTimeDiff::ComparedWith::formula;
    d.scope = "prefill";
    d.candidate_id = "L0/E0/R1024";
    d.pass_pos = 0;
    d.stage_id = "attn_gpu";
    d.formula_ms = 10.0;
    d.measured_ms = 14.0;
    d.ratio = 1.4;
    d.spread_ms = 0.5;
    d.sample_count = 4;
    d.has_enough_samples = true;
    plan::MeasuredTimeDiff cs;
    cs.compared_with = plan::MeasuredTimeDiff::ComparedWith::combined_steps;
    cs.scope = "prefill";
    cs.candidate_id = "L0/E0/R1024";
    cs.pass_pos = 0;
    cs.stage_id = "pass";
    cs.formula_ms = 12.0;
    cs.measured_ms = 16.0;
    cs.ratio = 16.0 / 12.0;
    cs.spread_ms = 0.5;
    cs.sample_count = 4;
    cs.has_enough_samples = true;
    r.measured_time_diff.push_back(cs);
    r.measured_time_diff.push_back(d);
    for (const bool compact : {false, true}) {
      const std::string j = plan_record_json(r, compact);
      check(j.find("\"measured_time_diff\"") != std::string::npos &&
                j.find("\"narrower_pass\"") != std::string::npos &&
                j.find("\"combined_steps\"") != std::string::npos &&
                j.find("\"scheduled_ms\"") != std::string::npos &&
                j.find("\"formula\"") != std::string::npos &&
                j.find("attn_gpu") != std::string::npos && j.find("has_enough_samples") != std::string::npos,
            "populated measured_time_diff is emitted with compared_with, stage, and has_enough_samples");
    }
    // Untouched record emits no picked_plan key (default telemetry unchanged).
    check(plan_record_json(PlanRecord{}, false) == "null", "absent record stays null");
  }

  {  // Picked OffloadPlan plus price parts and seam names (Commit 6).
    PlanRecord r;
    r.present = true;
    r.picked_plan.attempted = true;
    r.picked_plan.picked = true;
    r.picked_plan.plan.experts_per_layer = 4;
    r.picked_plan.plan.rows_per_pass = 256;
    r.picked_plan.total_ms = 60.0;
    r.picked_plan.move_out_ms = 5.0;
    r.picked_plan.pass_ms = 50.0;
    r.picked_plan.move_back_ms = 5.0;
    r.picked_plan.runner_up_hi = 70.0;
    r.picked_plan.runner_up_lo = 65.0;
    r.picked_plan.seams.table = plan::PlanTable::implementation_name();
    r.picked_plan.seams.choose = plan::choose_implementation_name();
    for (const bool compact : {false, true}) {
      const std::string j = plan_record_json(r, compact);
      check(j.find("\"picked_plan\"") != std::string::npos, "picked plan emits its key");
      check(j.find("\"picked\":true") != std::string::npos, "picked flag true");
      check(j.find("\"experts_per_layer\":4") != std::string::npos, "picked plan carries experts");
      check(j.find("\"rows_per_pass\":256") != std::string::npos, "picked plan carries width");
      check(j.find("\"total_ms\":60") != std::string::npos, "picked plan carries total");
      check(j.find("\"move_out_ms\":5") != std::string::npos, "picked plan carries move out");
      check(j.find("\"pass_ms\":50") != std::string::npos, "picked plan carries passes");
      check(j.find("\"move_back_ms\":5") != std::string::npos, "picked plan carries move back");
      check(j.find("\"runner_up_hi\":70") != std::string::npos, "picked plan carries runner-up hi");
      check(j.find("\"runner_up_lo\":65") != std::string::npos, "picked plan carries runner-up lo");
      check(j.find("cells_plus_bisection") != std::string::npos, "picked plan carries table seam name");
      check(j.find("lowest_total_price") != std::string::npos, "picked plan carries choose seam name");
    }
    const std::string text = plan_record_text(r);
    check(text.find("picked E4/R256") != std::string::npos, "picked plan text names the plan");
    check(text.find("whole 60") != std::string::npos, "picked plan text carries the total");
    PlanRecord s;
    s.present = true;
    s.picked_plan.attempted = true;
    s.picked_plan.refusal = "unmeasured scope: k never measured";
    const std::string jq = plan_record_json(s, false);
    check(jq.find("\"picked\":false") != std::string::npos, "refusal keeps picked false");
    check(jq.find("never measured") != std::string::npos, "refusal names the missing scope");
    check(plan_record_text(s).find("refused") != std::string::npos, "refusal text names the refusal");
  }

  {  // Opt-in without a real new-planner result stays unknown, never copying.
    PlanRecord r;
    r.present = true;
    r.planner_comparison.active = true;
    r.planner_comparison.old_choice = "mapped-1024";
    r.planner_comparison.new_choice = "";
    r.planner_comparison.agrees = std::nullopt;
    r.planner_comparison.status = "unknown";
    for (const bool compact : {false, true}) {
      const std::string j = plan_record_json(r, compact);
      check(j.find("\"planner_comparison\"") != std::string::npos, "unknown comparison emits its key");
      check(j.find("mapped-1024") != std::string::npos, "unknown comparison emits old_choice");
      check(j.find("\"new_choice\":null") != std::string::npos, "unknown comparison emits null new_choice");
      check(j.find("\"agrees\":null") != std::string::npos, "unknown comparison emits null agrees");
      check(j.find("\"unknown\"") != std::string::npos, "unknown comparison emits unknown status");
      check(j.find("mapped-1024\",\"new_choice\"") == std::string::npos ||
                j.find("mapped-1024") < j.find("\"new_choice\""),
            "unknown never copies old_choice into new_choice");
    }
    const std::string text = plan_record_text(r);
    check(text.find("planner_comparison") != std::string::npos, "unknown comparison emits text");
    check(text.find("unknown") != std::string::npos, "unknown text never claims agrees");
    check(text.find("agrees") == std::string::npos || text.find("unknown") != std::string::npos,
          "unknown text never reports agrees true");
  }

  {  // Real comparison with an actual new_choice emits agrees or differs.
    for (const bool agree : {true, false}) {
      PlanRecord r;
      r.present = true;
      r.planner_comparison.active = true;
      r.planner_comparison.old_choice = "mapped-1024";
      r.planner_comparison.new_choice = "L8/E4/D2048/H0/S1024/R1024";
      r.planner_comparison.agrees = agree;
      r.planner_comparison.status = agree ? "agrees" : "differs";
      for (const bool compact : {false, true}) {
        const std::string j = plan_record_json(r, compact);
        check(j.find("\"planner_comparison\"") != std::string::npos, "real comparison emits its key");
        check(j.find("mapped-1024") != std::string::npos, "real comparison emits old_choice");
        check(j.find("L8/E4/D2048/H0/S1024/R1024") != std::string::npos,
              "real comparison emits new_choice");
        check(j.find(agree ? "\"agrees\":true" : "\"agrees\":false") != std::string::npos,
              "real comparison emits boolean agrees");
      }
      const std::string text = plan_record_text(r);
      check(text.find(agree ? "agrees" : "differs") != std::string::npos, "real comparison emits text verdict");
    }
  }

  {  // P6: request-boundary comparison with unavailable quotes stays null.
    // Real agrees and differs already covered above; unavailable keeps
    // new_choice null and agrees null with status unavailable, never copying.
    PlanRecord r;
    r.present = true;
    r.planner_comparison.active = true;
    r.planner_comparison.old_choice = "mapped-1024";
    r.planner_comparison.new_choice = "";
    r.planner_comparison.agrees = std::nullopt;
    r.planner_comparison.status = "unavailable";
    for (const bool compact : {false, true}) {
      const std::string j = plan_record_json(r, compact);
      check(j.find("\"planner_comparison\"") != std::string::npos, "unavailable comparison emits its key");
      check(j.find("\"new_choice\":null") != std::string::npos, "unavailable emits null new_choice");
      check(j.find("\"agrees\":null") != std::string::npos, "unavailable emits null agrees");
      check(j.find("\"unavailable\"") != std::string::npos, "unavailable emits unavailable status");
    }
    const std::string text = plan_record_text(r);
    check(text.find("unavailable") != std::string::npos, "unavailable text never claims agrees");
  }

  {  // Blocking 7: plan_shadow JSON wire dump preserves legacy "lent_scratch" key.
    PlanRecord r;
    r.present = true;
    plan::Forecast f;
    f.plan.prefill_path = plan::kMapped;
    f.plan.decode_path = plan::kMapped;
    f.plan.pass_rows = 1024;
    f.plan.borrowed_scratch = true;
    f.feasible = true;
    f.layout.fits = true;
    r.matched.push_back(f);
    const std::string j = plan_record_json(r, false);
    check(j.find("\"lent_scratch\":true") != std::string::npos &&
              j.find("\"borrowed_scratch\"") == std::string::npos,
          "Blocking 7: plan_shadow wire dump preserves lent_scratch key");
  }
  {  // Canonical placement comparison: display strings never compare.
    auto make_old = [] {
      plan::Forecast f;
      f.plan.prefill_path = plan::kMapped;
      f.plan.decode_path = plan::kMapped;
      f.plan.pass_rows = 1024;
      f.plan.borrowed_scratch = false;
      f.layout.device_positions = 0;
      f.layout.hosted = 0;
      f.layout.strata_from = 0;
      return f;
    };
    auto make_new = [] {
      plan::MemoryNeeded::CandidateQuote q;
      q.candidate_id = "L1/E8/D0/H0/S0/R1024";
      q.gpu_layers = 1;
      q.gpu_experts_per_layer = 8;
      q.device_positions = 0;
      q.hosted_copies = 0;
      q.kv_full_precision_rows = 0;
      q.order = interfaces::PrefillOrder::pass_by_pass;
      q.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
      q.rows_per_pass = 1024;
      q.borrow_target = std::nullopt;
      return q;
    };
    // Agrees despite different label vs ID strings.
    {
      const auto old = make_old();
      auto nq = make_new();
      const auto m = flyx::compare_placements(old, 1, 8, interfaces::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == true, "canonical agrees despite label vs id strings");
    }
    // Differs on rows.
    {
      auto old = make_old();
      auto nq = make_new();
      nq.rows_per_pass = 512;
      const auto m = flyx::compare_placements(old, 1, 8, interfaces::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == false, "canonical differs on rows");
    }
    // Differs on cold path.
    {
      auto old = make_old();
      auto nq = make_new();
      nq.cold_path = interfaces::ColdExpertPath::gpu_and_cpu;
      const auto m = flyx::compare_placements(old, 1, 8, interfaces::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == false, "canonical differs on cold path");
    }
    // Differs on KV (device positions).
    {
      auto old = make_old();
      auto nq = make_new();
      nq.device_positions = 512;
      const auto m = flyx::compare_placements(old, 1, 8, interfaces::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == false, "canonical differs on KV device positions");
    }
    // Differs on split prefill-decode path.
    {
      auto old = make_old();
      old.plan.decode_path = plan::kHybrid;
      auto nq = make_new();
      const auto m = flyx::compare_placements(old, 1, 8, interfaces::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == false, "canonical differs on split prefill-decode path");
    }
    // Differs on borrowed scratch.
    {
      auto old = make_old();
      old.plan.borrowed_scratch = true;
      auto nq = make_new();
      const auto m = flyx::compare_placements(old, 1, 8, interfaces::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == false, "canonical differs on borrowed scratch");
    }
    // Differs on order.
    {
      auto old = make_old();
      auto nq = make_new();
      nq.order = interfaces::PrefillOrder::layer_by_layer;
      const auto m = flyx::compare_placements(old, 1, 8, interfaces::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == false, "canonical differs on order");
    }
    // Unknown on kNoPath.
    {
      auto old = make_old();
      old.plan.prefill_path = plan::kNoPath;
      old.plan.decode_path = plan::kNoPath;
      auto nq = make_new();
      const auto m = flyx::compare_placements(old, 1, 8, interfaces::PrefillOrder::pass_by_pass, nq);
      check(!m.has_value(), "canonical unknown on kNoPath");
    }
    // Unknown on negative layers/experts.
    {
      auto old = make_old();
      auto nq = make_new();
      check(!flyx::compare_placements(old, -1, 8, interfaces::PrefillOrder::pass_by_pass, nq).has_value(),
            "canonical unknown on negative layers");
      check(!flyx::compare_placements(old, 1, -1, interfaces::PrefillOrder::pass_by_pass, nq).has_value(),
            "canonical unknown on negative experts");
    }
  }

  {  // Real PlanShadow::init -> set_shadow_snapshot -> begin -> end tests (P6).
    struct EnvGuard {
      std::string name;
      std::string prev;
      bool had = false;
      EnvGuard(const char* k, const char* v) : name(k) {
        if (const char* cur = std::getenv(k)) {
          had = true;
          prev = cur;
        }
        set_var(k, v);
      }
      ~EnvGuard() {
        if (had) set_var(name.c_str(), prev.c_str());
        else set_var(name.c_str(), nullptr);
      }
      static void set_var(const char* k, const char* v) {
#if defined(_WIN32)
        _putenv_s(k, v ? v : "");
#else
        if (v) setenv(k, v, 1);
        else unsetenv(k);
#endif
      }
    };

    class StubModel final : public flyx::interfaces::Model {
     public:
      StubModel() {
        desc_.vocab = 32;
        desc_.n_blocks = 1;
        desc_.blocks = blocks_;
        blocks_[0].kind = FLYX_BLOCK_ATTN;
        desc_.n_states = 1;
        desc_.states = states_;
        states_[0].kind = FLYX_STATE_KV;
        states_[0].layers = 1;
      }
      const flyx_model_desc& desc() const override { return desc_; }
      int drafters() const override { return 0; }
      const char* drafter_name(int) const override { return ""; }
      const char* drafter() const override { return "none"; }
      std::vector<int> draft_widths(int) const override { return {}; }
      int block_drafts(int) const override { return 0; }
      int trained_ctx() const override { return 1024; }
      bool kv_fp8_by_default() const override { return false; }
      std::vector<flyx_node> prefill_program() const override { return {}; }
      std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }

     private:
      flyx_model_desc desc_{};
      flyx_block blocks_[1]{};
      flyx_state states_[1]{};
    };

    struct FakeBackendState {
      PlanShadow* ps = nullptr;
      bool bump_in_memory = false;
      bool bump_in_cold_routes = false;
      bool bump_in_seq_size = false;
      int host_copy_rate_calls = 0;
    };
    static FakeBackendState g_fake;
    g_fake = {};

    auto fake_plan_facts = [](flyx_bmodel*, flyx_plan_facts* out) -> int {
      *out = {};
      out->choice = 1;
      out->path = plan::kMapped;
      out->link = 16000000000ULL;
      out->n_ddr = 1;
      out->ddr[0].gpu_read = 16e9;
      out->rounds = 0;
      return 0;
    };
    auto fake_seq_size = [](flyx_bmodel*, const flyx_seq_layout*, flyx_seq_size* out) -> int {
      if (g_fake.bump_in_seq_size && g_fake.ps) {
        g_fake.ps->advance_shadow_version();
        g_fake.bump_in_seq_size = false;
      }
      *out = {};
      out->device = 64ULL << 20;
      out->pinned = 0;
      out->host = 0;
      out->device_positions = 0;
      out->copies = 0;
      out->strata_from = 0;
      return 0;
    };
    auto fake_memory = [](flyx_bmodel*, flyx_memory_info* out) -> int {
      if (g_fake.bump_in_memory && g_fake.ps) {
        g_fake.ps->advance_shadow_version();
        g_fake.bump_in_memory = false;
      }
      *out = {};
      out->free = 16ULL << 30;
      out->total = 32ULL << 30;
      return 0;
    };
    auto fake_host_pinned = [](uint64_t* usage, uint64_t* cap) -> int {
      *usage = 0;
      *cap = 16ULL << 30;
      return 0;
    };
    auto fake_estimate_load = [](const flyx_model_desc*, const flyx_open_options*, uint64_t, uint64_t,
                                 flyx_load_estimate* out) -> int {
      *out = {};
      out->weights_bytes = 1ULL << 30;
      out->min_runtime_bytes = 128ULL << 20;
      out->dense_layers = 1;
      out->experts_per_layer = 0;
      out->cold_pad = FLYX_ESTIMATE_COLD_PATH_RESOLVED;
      out->cold_path = plan::kMapped;
      return 0;
    };
    auto fake_host_copy_rate = [](flyx_bmodel*, double* bytes_per_ms) -> int {
      ++g_fake.host_copy_rate_calls;
      *bytes_per_ms = 16e6;
      return 0;
    };
    auto fake_expert_cold_routes = [](flyx_bmodel*, int32_t, double* out, int32_t n_out) -> int32_t {
      if (g_fake.bump_in_cold_routes && g_fake.ps) {
        g_fake.ps->advance_shadow_version();
        g_fake.bump_in_cold_routes = false;
      }
      if (out && n_out > 0) out[0] = 0.0;
      return n_out > 0 ? 1 : 0;
    };

    flyx_backend_api api{};
    api.abi_version = FLYX_BACKEND_ABI_VERSION;
    api.struct_size = sizeof(api);
    api.name = "fake";
    api.plan_facts = fake_plan_facts;
    api.seq_size = fake_seq_size;
    api.memory = fake_memory;
    api.host_pinned = fake_host_pinned;
    api.estimate_load = fake_estimate_load;
    api.host_copy_rate = fake_host_copy_rate;
    api.expert_cold_routes = fake_expert_cold_routes;
    flyx_bmodel* fake_bm = reinterpret_cast<flyx_bmodel*>(uintptr_t(1));

    StubModel stub_model;
    ResourceLedger ledger;
    ledger.set_budget(32ULL << 30);
    plan::Budget budget;
    budget.workspace = ledger.reserve("workspace", "prefill", 64ULL << 20, nullptr);
    budget.sessions_room = 16ULL << 30;
    budget.host_budget = 16ULL << 30;
    budget.host_pageable_budget = 16ULL << 30;
    budget.layout = {1024, 0, FLYX_KV_READ_ALL, 0, 0, 0};

    PlanShadow::LoadState ls;
    ls.api = &api;
    ls.bm = fake_bm;
    ls.model = &stub_model;
    ls.budget = &budget;
    ls.prefill_chunk = 256;
    ls.prefill_align = 1;
    ls.max_ctx = 1024;
    ls.resident_experts = 0;
    ls.has_drafter = false;
    ls.estimate = [&](const std::string&, bool, flyx_load_estimate* out) {
      return fake_estimate_load(&stub_model.desc(), nullptr, 16ULL << 30, 32ULL << 30, out) == 0;
    };

    const std::string normal_id = plan::format_candidate_id(
        1, 0, 0, 0, 0, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
    const std::string borrowed_id =
        plan::format_candidate_id(1, 0, 0, 0, 0, interfaces::PrefillOrder::pass_by_pass,
                                  interfaces::ColdExpertPath::gpu_reads_ram, std::optional<std::string>("prefill_borrow"), 512);
    check(borrowed_id != normal_id, "borrowed id differs from normal (borrow target)");

    ShadowSnapshot base_snap;
    base_snap.generation = 7;
    base_snap.valid = true;
    base_snap.gpu_layers = 1;
    base_snap.gpu_experts_per_layer = 0;
    base_snap.rows_per_pass = 256;
    base_snap.order = interfaces::PrefillOrder::pass_by_pass;
    base_snap.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    base_snap.model = &stub_model;
    base_snap.workspace_bytes = budget.workspace.bytes();

    EnvGuard new_planner_guard(env::kUseNewPlanner, "1");

    // (a) Borrow returned before request end: borrowed wall never binds to normal; unavailable.
    {
      g_fake = {};
      PlanShadow ps;
      check(ps.init(ls), "PlanShadow::init succeeds (case a)");
      ps.set_shadow_snapshot(base_snap);
      auto b = ps.begin(&api, fake_bm, 0, 256, 0);
      check(b.ok && b.shadow_version == 7, "begin captures generation 7 (case a)");
      b.prefill_borrowed = true;
      b.pass_timings = {{borrowed_id, 0, 256, 10.0, 7}};
      ps.advance_shadow_version();
      const PlanRecord r = ps.end(&api, fake_bm, b, 0, 256, 1, 10.0, 0, 1, 0, 0.0);
      check(r.present && r.planner_comparison.active &&
                r.planner_comparison.new_choice.empty() && !r.planner_comparison.agrees.has_value() &&
                r.planner_comparison.status == "unavailable",
            "real PlanShadow::end rejects borrowed/returned request as unavailable");
    }

    // (b) Generation changes mid-capture inside PlanShadow::end() -> invalid -> unavailable.
    {
      g_fake = {};
      PlanShadow ps;
      check(ps.init(ls), "PlanShadow::init succeeds (case b)");
      ps.set_shadow_snapshot(base_snap);
      auto b = ps.begin(&api, fake_bm, 0, 256, 0);
      b.prefill_borrowed = false;
      b.pass_timings = {{normal_id, 0, 256, 10.0, 7}};
      g_fake.ps = &ps;
      g_fake.bump_in_memory = true;
      const PlanRecord r = ps.end(&api, fake_bm, b, 0, 256, 1, 10.0, 1, 2, 1, 5.0);
      check(r.present && r.planner_comparison.active &&
                r.planner_comparison.new_choice.empty() && !r.planner_comparison.agrees.has_value() &&
                r.planner_comparison.status == "unavailable",
            "real PlanShadow::end detects mid-capture generation change as unavailable");
    }

    // (c) Aggregate prefill_ms without bound b.pass_timings (negative control).
    {
      g_fake = {};
      PlanShadow ps;
      check(ps.init(ls), "PlanShadow::init succeeds (case c)");
      ps.set_shadow_snapshot(base_snap);
      auto b = ps.begin(&api, fake_bm, 0, 256, 0);
      b.prefill_borrowed = false;
      b.pass_timings.clear();
      const PlanRecord r = ps.end(&api, fake_bm, b, 0, 256, 1, 10.0, 1, 2, 1, 5.0);
      check(r.present && r.planner_comparison.active &&
                r.planner_comparison.new_choice.empty() && !r.planner_comparison.agrees.has_value() &&
                r.planner_comparison.status == "unavailable",
            "real PlanShadow::end never attaches aggregate prefill_ms when pass_timings is empty");
    }

    // (d) Bound non-borrowed pass timed at timing time with matching id/pos/rows & unchanged generation.
    // The stub model supplies no LayerWork and the shadow holds no measured
    // SpeedTable samples, so no L3 quote can price: the request publishes
    // unavailable (never a fabricated rank). The snapshot
    // path still runs, so the placement source reports estimated.
    {
      g_fake = {};
      PlanShadow ps;
      check(ps.init(ls), "PlanShadow::init succeeds (case d)");
      ps.set_shadow_snapshot(base_snap);
      auto b = ps.begin(&api, fake_bm, 0, 256, 0);
      b.prefill_borrowed = false;
      b.pass_timings = {{normal_id, 0, 256, 10.0, 7}};
      const PlanRecord r = ps.end(&api, fake_bm, b, 0, 256, 1, 10.0, 1, 2, 1, 5.0);
      check(r.present && r.planner_comparison.active &&
                r.planner_comparison.new_choice.empty() && !r.planner_comparison.agrees.has_value() &&
                r.planner_comparison.status == "unavailable",
            "real PlanShadow::end without measurements publishes unavailable");
      check(r.planner_comparison.placement_source == "estimated",
            "unmeasured end still reports the estimated placement source");
      check(g_fake.host_copy_rate_calls <= 1, "PlanShadow::end calls host_copy_rate at most once");
    }

    // (e) Generation changes DURING L2 quote (inside api.seq_size) -> unavailable.
    {
      g_fake = {};
      PlanShadow ps;
      check(ps.init(ls), "PlanShadow::init succeeds (case e)");
      ps.set_shadow_snapshot(base_snap);
      auto b = ps.begin(&api, fake_bm, 0, 256, 0);
      b.prefill_borrowed = false;
      b.pass_timings = {{normal_id, 0, 256, 10.0, 7}};
      g_fake.ps = &ps;
      g_fake.bump_in_seq_size = true;
      const PlanRecord r = ps.end(&api, fake_bm, b, 0, 256, 1, 10.0, 1, 2, 1, 5.0);
      check(r.present && r.planner_comparison.active && r.planner_comparison.new_choice.empty() &&
                !r.planner_comparison.agrees.has_value() && r.planner_comparison.status == "unavailable",
            "real PlanShadow::end rejects generation bump during L2 seq_size as unavailable");
    }

    // (f) Generation changes BETWEEN ranking and publication (via run_before_saving_for_test) -> unavailable.
    {
      g_fake = {};
      PlanShadow ps;
      check(ps.init(ls), "PlanShadow::init succeeds (case f)");
      ps.set_shadow_snapshot(base_snap);
      auto b = ps.begin(&api, fake_bm, 0, 256, 0);
      b.prefill_borrowed = false;
      b.pass_timings = {{normal_id, 0, 256, 10.0, 7}};
      ps.run_before_saving_for_test([&]() { ps.advance_shadow_version(); });
      const PlanRecord r = ps.end(&api, fake_bm, b, 0, 256, 1, 10.0, 1, 2, 1, 5.0);
      check(r.present && r.planner_comparison.active && r.planner_comparison.new_choice.empty() &&
                !r.planner_comparison.agrees.has_value() && r.planner_comparison.status == "unavailable",
            "real PlanShadow::end rejects generation bump between ranking and publication as unavailable");
      check(!r.picked_plan.attempted && !r.picked_plan.picked && r.picked_plan.refusal.empty() &&
                r.measured_time_diff.empty(),
            "generation bump clears picked_plan alongside measured_time_diff");
    }

    // (g) Monotonic set_shadow_snapshot: a delayed older generation never
    // rolls the shadow generation backwards after a bump.
    {
      g_fake = {};
      PlanShadow ps;
      check(ps.init(ls), "PlanShadow::init succeeds (case g)");
      ps.set_shadow_snapshot(base_snap);
      check(ps.shadow_version() == 7, "snapshot installs generation 7");
      ps.advance_shadow_version();
      check(ps.shadow_version() == 8, "bump advances to generation 8");
      ps.set_shadow_snapshot(base_snap);  // delayed gen-7 snapshot
      check(ps.shadow_version() == 8, "delayed gen-7 snapshot never rolls generation 8 backwards");
      auto b = ps.begin(&api, fake_bm, 0, 256, 0);
      b.shadow_version = 7;  // a request bound before the bump
      b.prefill_borrowed = false;
      b.pass_timings = {{normal_id, 0, 256, 10.0, 7}};
      const PlanRecord r = ps.end(&api, fake_bm, b, 0, 256, 1, 10.0, 1, 2, 1, 5.0);
      check(r.present && r.planner_comparison.active &&
                r.planner_comparison.new_choice.empty() && !r.planner_comparison.agrees.has_value() &&
                r.planner_comparison.status == "unavailable",
            "stale gen-7 request after gen-8 bump publishes unavailable");
    }

    // (h) Producer-level pinned room (ABI 89): finite zero vs uncapped vs unknown.
    {
      ShadowSnapshot snap = base_snap;
      flyx_memory_info mem{};
      mem.free = 16ULL << 30;
      mem.total = 32ULL << 30;
      snap.memory = mem;
      os::HostMemory ram{};
      ram.total = 64ULL << 30;
      ram.available = 48ULL << 30;
      snap.host_ram = ram;
      snap.host_reserved = 0;
      snap.ram_reserve = 0;
      flyx_seq_size seq{};
      seq.device_positions = 0;
      seq.pinned_short = 0;
      snap.seq_size = seq;
      snap.host_pinned = std::pair<uint64_t, uint64_t>{0, 0};
      // Finite zero with no usage and no shortfall still publishes 0 (never uncapped).
      snap.free_pinned_ram_bytes = uint64_t{0};
      const auto zero_room = make_shadow_available_memory(snap);
      check(zero_room.has_value() && zero_room->pinned_host_budget.has_value() &&
                *zero_room->pinned_host_budget == 0,
            "finite zero room publishes pinned room 0, never uncapped");
      // Uncapped publishes OS room (or UINT64_MAX where OS uncapped).
      snap.free_pinned_ram_bytes = UINT64_MAX;
      const auto uncapped_room = make_shadow_available_memory(snap);
      check(uncapped_room.has_value() && uncapped_room->pinned_host_budget.has_value(),
            "uncapped room publishes known budget (OS-capped or UINT64_MAX)");
      // Unknown (nullopt) stays unknown, never guessed uncapped.
      snap.free_pinned_ram_bytes = std::nullopt;
      const auto unknown_room = make_shadow_available_memory(snap);
      check(unknown_room.has_value() && !unknown_room->pinned_host_budget.has_value(),
            "unknown room publishes nullopt (unknown, never uncapped)");
      // Legacy cap == 0 without room also stays unknown.
      snap.host_pinned = std::pair<uint64_t, uint64_t>{1ULL << 30, 0};
      snap.free_pinned_ram_bytes = std::nullopt;
      const auto legacy_room = make_shadow_available_memory(snap);
      check(legacy_room.has_value() && !legacy_room->pinned_host_budget.has_value(),
            "legacy cap==0 without room stays unknown, never guessed");
    }

    // Blocking 1a: shadow adapter never issues bills for unqueried placements.
    {
      ShadowSnapshot snap = base_snap;
      flyx_memory_info mem{};
      mem.free = 16ULL << 30;
      mem.total = 32ULL << 30;
      snap.memory = mem;
      os::HostMemory ram{};
      ram.total = 64ULL << 30;
      ram.available = 48ULL << 30;
      snap.host_ram = ram;
      snap.free_pinned_ram_bytes = 16ULL << 30;
      flyx_seq_layout layout{128, 0, FLYX_KV_READ_ALL, 0, 0, 0};
      snap.seq_layout = layout;
      flyx_seq_size sz{};
      sz.device = 1ULL << 20;
      sz.host = 0;
      sz.pinned = 0;
      sz.device_positions = 0;
      sz.copies = 0;
      sz.strata_from = 0;
      snap.seq_size = sz;
      flyx_load_estimate est{};
      est.weights_bytes = 1ULL << 30;
      est.min_runtime_bytes = 128ULL << 20;
      snap.load_estimate = est;
      snap.plan_facts = flyx_plan_facts{};
      snap.workspace_bytes = 64ULL << 20;
      snap.valid = true;
      auto obs = make_shadow_observed_sizing(snap);
      plan::MemoryTable tbl(obs, shadow_memory_entries(snap), shadow_memory_size_calculator(snap), {},
                            /*shadow_only=*/true);
      const auto avail = make_shadow_available_memory(snap);
      plan::QuoteRequest good = make_shadow_quote_request(snap, 0);
      check(!obs.candidates.empty() && obs.candidates[0].main_model_memory.has_value(),
            "matching placement issues target bill");
      check(!obs.candidates.empty() && obs.candidates[0].seq_size.has_value(),
            "matching placement issues session bill");
      check(!obs.candidates.empty() && obs.candidates[0].workspace_quote.has_value(),
            "matching placement issues workspace bill");
      check(!obs.candidates.empty() && obs.candidates[0].has_qsa_pcie_traffic_counted_by,
            "matching placement issues QSA provenance");
      plan::QuoteRequest bad_rows = good;
      bad_rows.rows_per_pass = 512;
      check(!request_matches_shadow_snapshot(snap, bad_rows) &&
                !tbl.memory_needed(bad_rows, avail, nullptr).has_value(),
            "512 rows from 256-row snapshot refused");
      plan::QuoteRequest bad_ctx = good;
      bad_ctx.layout.max_ctx = 512;
      check(!request_matches_shadow_snapshot(snap, bad_ctx) &&
                !tbl.memory_needed(bad_ctx, avail, nullptr).has_value(),
            "512 context from 128-context snapshot refused");
      plan::QuoteRequest bad_kv = good;
      bad_kv.kv_full_precision_rows = 64;
      check(!request_matches_shadow_snapshot(snap, bad_kv) &&
                !tbl.memory_needed(bad_kv, avail, nullptr).has_value(),
            "mismatched KV rows refused");
      plan::QuoteRequest bad_borrow = good;
      bad_borrow.borrow_target = std::string("x");
      check(!request_matches_shadow_snapshot(snap, bad_borrow) &&
                !tbl.memory_needed(bad_borrow, avail, nullptr).has_value(),
            "borrow_target refused in shadow");
    }

    // Blocking 1b: missing model or unquoted non-target refuses; real model populates real cells + shape.
    {
      // Snapshot with missing model synthesizes no cells (refused).
      ShadowSnapshot nomodel = base_snap;
      nomodel.model = nullptr;
      nomodel.valid = true;
      auto entries_empty = shadow_memory_entries(nomodel);
      check(entries_empty.empty(), "snapshot with missing model synthesizes no cells (refused)");
      // Without load_estimate or observed_entries, target stays unplaced.
      check(shadow_memory_entries(base_snap).empty(),
            "stub model without load_estimate or observed_entries stays unplaced");
      // With load_estimate proving zero host offload (all GPU), stub model yields GPU entries.
      ShadowSnapshot base_est = base_snap;
      base_est.load_estimate = flyx_load_estimate{};
      base_est.load_estimate->weights_bytes = 1ULL << 30;
      base_est.load_estimate->dense_layers = 1;
      auto base_entries = shadow_memory_entries(base_est);
      check(!base_entries.empty(), "all-GPU stub model with zero-offload load_estimate yields GPU cells");
      auto shape = shadow_memory_size_calculator(base_snap);
      std::string shape_err;
      check(shape.valid(&shape_err), "shadow shape validates (" + shape_err + ")");
      // Snapshot with an active external drafter must refuse target-only bill (never fold).
      struct DrafterStub final : public flyx::interfaces::Model {
        flyx_model_desc desc_{};
        const flyx_model_desc& desc() const override { return desc_; }
        int drafters() const override { return 1; }
        const char* drafter_name(int) const override { return "drafter"; }
        const char* drafter() const override { return "drafter"; }
        std::vector<int> draft_widths(int) const override { return {}; }
        int block_drafts(int) const override { return 0; }
        int trained_ctx() const override { return 1024; }
        bool kv_fp8_by_default() const override { return false; }
        std::vector<flyx_node> prefill_program() const override { return {}; }
        std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
      };
      DrafterStub drafter_stub;
      ShadowSnapshot snap_d = base_snap;
      snap_d.model = &drafter_stub;
      snap_d.valid = true;
      snap_d.load_estimate = flyx_load_estimate{};
      snap_d.load_estimate->weights_bytes = 1ULL << 30;
      snap_d.seq_size = flyx_seq_size{};
      snap_d.seq_layout = flyx_seq_layout{128, 0, FLYX_KV_READ_ALL, 0, 0, 0};
      snap_d.workspace_bytes = 64ULL << 20;
      auto obs_d = make_shadow_observed_sizing(snap_d);
      check(obs_d.candidates.empty() || !obs_d.candidates[0].main_model_memory.has_value(),
            "snapshot with active drafter refuses target-only bill (never folded)");
    }

    // Vision vs PLE separation in the shadow adapter.
    {
      struct VisionStub final : public flyx::interfaces::Model {
        flyx_model_desc desc_{};
        flyx_block blocks_[2]{};
        const flyx_model_desc& desc() const override { return desc_; }
        VisionStub() {
          desc_.n_blocks = 2;
          desc_.blocks = blocks_;
          blocks_[0].kind = FLYX_BLOCK_VISION_STEM;
          blocks_[1].kind = FLYX_BLOCK_PLE;
        }
        int drafters() const override { return 0; }
        const char* drafter_name(int) const override { return ""; }
        const char* drafter() const override { return "none"; }
        std::vector<int> draft_widths(int) const override { return {}; }
        int block_drafts(int) const override { return 0; }
        int trained_ctx() const override { return 1024; }
        bool kv_fp8_by_default() const override { return false; }
        std::vector<flyx_node> prefill_program() const override { return {}; }
        std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
      };
      VisionStub vision_stub;
      ShadowSnapshot snap_v = base_snap;
      snap_v.model = &vision_stub;
      snap_v.valid = true;
      snap_v.gpu_layers = 0;
      snap_v.gpu_experts_per_layer = 0;
      snap_v.seq_size = flyx_seq_size{};
      snap_v.seq_size->device = 1ULL << 20;
      // Without observed_entries, PLE + Vision stay unplaced (never guessed as pinned/gpu).
      check(shadow_memory_entries(snap_v).empty(),
            "vision + PLE without observed_entries stays unplaced (no tier guessing)");
      // With observed_entries supplied, vision_part + ple_part stay separate and target-only bill refuses.
      {
        plan::MemoryEntry ve;
        ve.layer = 0;
        ve.kind = plan::MemoryEntry::Kind::vision_part;
        ve.location = plan::MemoryLocation::gpu;
        plan::MemoryEntry pe;
        pe.layer = -1;
        pe.table = 0;
        pe.kind = plan::MemoryEntry::Kind::ple_part;
        pe.location = plan::MemoryLocation::pinned_ram;
        snap_v.observed_entries = std::vector<plan::MemoryEntry>{ve, pe};
      }
      auto entries = shadow_memory_entries(snap_v);
      bool has_vision = false, has_table = false;
      for (const auto& e : entries) {
        if (e.kind == plan::MemoryEntry::Kind::vision_part) has_vision = true;
        if (e.kind == plan::MemoryEntry::Kind::ple_part) has_table = true;
      }
      check(has_vision && has_table, "observed vision model yields vision_part plus PLE ple_part (never folded)");
      // Vision without a separate quote is unavailable (never folded into main or PLE).
      flyx_memory_info vmem{};
      vmem.free = 16ULL << 30;
      vmem.total = 32ULL << 30;
      snap_v.memory = vmem;
      os::HostMemory vram{};
      vram.total = 64ULL << 30;
      vram.available = 48ULL << 30;
      snap_v.host_ram = vram;
      snap_v.free_pinned_ram_bytes = 16ULL << 30;
      snap_v.pcie_bytes_per_ms = 16e6;
      snap_v.plan_facts = flyx_plan_facts{};
      snap_v.load_estimate = flyx_load_estimate{};
      snap_v.load_estimate->weights_bytes = 1ULL << 30;
      snap_v.seq_layout = flyx_seq_layout{128, 0, FLYX_KV_READ_ALL, 0, 0, 0};
      snap_v.workspace_bytes = 64ULL << 20;
      auto obs_v = make_shadow_observed_sizing(snap_v);
      auto req_v = make_shadow_quote_request(snap_v, 0);
      check(obs_v.candidates.empty() || !obs_v.candidates[0].main_model_memory.has_value(),
            "vision model refuses target-only bill (vision never folded into main)");
      // No vision_quote in the shadow observed sizing, so a vision_part quote refuses naming vision.
      plan::MemoryTable t(obs_v, entries, shadow_memory_size_calculator(snap_v));
      std::string vre;
      auto vq = t.memory_needed(req_v, make_shadow_available_memory(snap_v), &vre);
      check(!vq.has_value() && (vre.find("vision") != std::string::npos ||
                                             vre.find("Vision") != std::string::npos ||
                                             vre.find("main_model") != std::string::npos),
            "vision_part without vision_quote refuses (unavailable, never folded)");
    }
  }

  {  // P1 #2: ABI compat (91 only) + new-hook capture (no legacy fallback on unknown).
    // ABI 91 changes the layout of the blocks a backend reads, so the tables ABI 90 took are refused: an ABI 88 one
    // (ending at warm_prefill_rows, no pinned-room hook) and full ABI 89 and 90 ones, whatever hooks they hold.
    {
      flyx_backend_api api88{};
      api88.abi_version = 88u;
      api88.struct_size = uint32_t(offsetof(flyx_backend_api, warm_prefill_rows) + sizeof(api88.warm_prefill_rows));
      api88.host_pinned = [](uint64_t* u, uint64_t* c) -> int {
        *u = 0;
        *c = 2048;
        return 0;
      };
      check(!flyx_backend_abi_compatible(&api88), "ABI 88 fails compat");
      check(!flyx_backend_has_free_pinned_mem(&api88), "ABI 88 has no free pinned memory hook");
      // NULL api fails compat.
      check(!flyx_backend_abi_compatible(nullptr), "null api fails compat");
      check(!flyx_backend_has_free_pinned_mem(nullptr), "null api has no hook");
      // ABI 89 fails compat at full size and with the hook: its backend reads the blocks by the earlier layout.
      flyx_backend_api api89{};
      api89.abi_version = 89u;
      api89.struct_size = uint32_t(sizeof(api89));
      api89.free_pinned_ram_bytes = [](uint64_t* out) -> int { *out = 1024; return 0; };
      check(!flyx_backend_abi_compatible(&api89), "ABI 89 fails compat");
      flyx_backend_api api90 = api89;
      api90.abi_version = 90u;
      check(!flyx_backend_abi_compatible(&api90), "ABI 90 fails compat");
      // ABI 91 with hook present passes.
      flyx_backend_api api91{};
      api91.abi_version = 91u;
      api91.struct_size = uint32_t(sizeof(api91));
      api91.free_pinned_ram_bytes = [](uint64_t* out) -> int { *out = 1024; return 0; };
      check(flyx_backend_abi_compatible(&api91), "ABI 91 passes compat");
      check(flyx_backend_has_free_pinned_mem(&api91), "ABI 91 with hook has hook");
      // ABI 91 with NULL hook has no hook (the capture below takes the legacy pair for such a table).
      flyx_backend_api api91null{};
      api91null.abi_version = 91u;
      api91null.struct_size = uint32_t(sizeof(api91null));
      api91null.free_pinned_ram_bytes = nullptr;
      check(flyx_backend_abi_compatible(&api91null), "ABI 91 NULL hook still compat");
      check(!flyx_backend_has_free_pinned_mem(&api91null), "ABI 91 NULL hook has no hook");
      // ABI 91 cut short (at warm_prefill_rows, where an ABI 88 table ended) fails compat: an ABI 91 table is whole.
      flyx_backend_api api91short = api91;
      api91short.struct_size = api88.struct_size;
      check(!flyx_backend_abi_compatible(&api91short), "ABI 91 short table fails compat");
      check(!flyx_backend_has_free_pinned_mem(&api91short), "ABI 91 short table has no hook");
      // A table of a later ABI than this build's fails compat.
      flyx_backend_api later = api91;
      later.abi_version = FLYX_BACKEND_ABI_VERSION + 1u;
      check(!flyx_backend_abi_compatible(&later), "later ABI fails compat");
    }
    // New hook unknown (-1) alongside legacy finite 1024 -> capture stays nullopt.
    {
      ShadowSnapshot base;
      base.valid = true;
      base.generation = 1;
      base.gpu_layers = 1;
      base.gpu_experts_per_layer = 0;
      base.rows_per_pass = 256;
      static flyx_model_desc dummy_desc{};
      struct DummyModel final : public flyx::interfaces::Model {
        const flyx_model_desc& desc() const override { return dummy_desc_; }
        int drafters() const override { return 0; }
        const char* drafter_name(int) const override { return ""; }
        const char* drafter() const override { return "none"; }
        std::vector<int> draft_widths(int) const override { return {}; }
        int block_drafts(int) const override { return 0; }
        int trained_ctx() const override { return 1024; }
        bool kv_fp8_by_default() const override { return false; }
        std::vector<flyx_node> prefill_program() const override { return {}; }
        std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
        flyx_model_desc dummy_desc_{};
      };
      DummyModel dm;
      base.model = &dm;
      flyx_backend_api api{};
      api.abi_version = FLYX_BACKEND_ABI_VERSION;
      api.struct_size = uint32_t(sizeof(api));
      api.host_pinned = [](uint64_t* u, uint64_t* c) -> int {
        *u = 0;
        *c = 1024;
        return 0;
      };
      api.free_pinned_ram_bytes = [](uint64_t*) -> int { return -1; };  // unknown
      api.memory = [](flyx_bmodel*, flyx_memory_info* out) -> int {
        out->free = 16ULL << 30;
        out->total = 32ULL << 30;
        return 0;
      };
      api.seq_size = [](flyx_bmodel*, const flyx_seq_layout*, flyx_seq_size* out) -> int {
        *out = {};
        out->device = 1ULL << 20;
        return 0;
      };
      flyx_bmodel* bm = reinterpret_cast<flyx_bmodel*>(uintptr_t(1));
      flyx_seq_layout layout{128, 0, FLYX_KV_READ_ALL, 0, 0, 0};
      ShadowSnapshot base_in = base;
      base_in.valid = true;
      const ShadowSnapshot got = capture_live_shadow_snapshot(base_in, &api, bm, layout, 0, 256, 64ULL << 20, nullptr, std::nullopt, []() -> uint64_t { return 1; });
      check(!got.free_pinned_ram_bytes.has_value(), "new hook unknown (-1) never falls back to legacy 1024");
      // The same full table with a NULL hook (the one way left to have none): the legacy pair's room is taken.
      api.free_pinned_ram_bytes = nullptr;
      const ShadowSnapshot legacy = capture_live_shadow_snapshot(
          base_in, &api, bm, layout, 0, 256, 64ULL << 20, nullptr, std::nullopt, []() -> uint64_t { return 1; });
      check(legacy.free_pinned_ram_bytes == std::optional<uint64_t>(1024), "NULL hook falls back to legacy 1024");
    }
  }

  {  // P1 #4a: shadow never invents residency; KV tiers; empty refuses.
    struct MoeStub final : public flyx::interfaces::Model {
      flyx_model_desc desc_{};
      flyx_block blocks_[1]{};
      flyx_moe_block moe_{};
      const flyx_model_desc& desc() const override { return desc_; }
      MoeStub(int n_experts) {
        desc_.n_blocks = 1;
        desc_.blocks = blocks_;
        blocks_[0].kind = FLYX_BLOCK_MOE;
        blocks_[0].moe.n_experts = n_experts;
        blocks_[0].moe.top_k = 1;
      }
      int drafters() const override { return 0; }
      const char* drafter_name(int) const override { return ""; }
      const char* drafter() const override { return "none"; }
      std::vector<int> draft_widths(int) const override { return {}; }
      int block_drafts(int) const override { return 0; }
      int trained_ctx() const override { return 1024; }
      bool kv_fp8_by_default() const override { return false; }
      std::vector<flyx_node> prefill_program() const override { return {}; }
      std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
    };
    // Partial MoE 2 of 4 without observed_entries -> empty (never 0..1).
    {
      MoeStub m(4);
      ShadowSnapshot s;
      s.valid = true;
      s.model = &m;
      s.gpu_layers = 0;
      s.gpu_experts_per_layer = 2;
      auto e = shadow_memory_entries(s);
      check(e.empty(), "partial MoE 2/4 without observed_entries refuses (never invents 0..1)");
      // All-GPU 4/4 without load_estimate stays unplaced; with zero-offload load_estimate yields 4 gpu entries.
      s.gpu_experts_per_layer = 4;
      check(shadow_memory_entries(s).empty(), "MoE 4/4 without load_estimate or observed_entries stays unplaced");
      s.load_estimate = flyx_load_estimate{};
      s.load_estimate->weights_bytes = 1ULL << 30;
      s.load_estimate->experts_per_layer = 4;
      auto e2 = shadow_memory_entries(s);
      check(e2.size() == 4, "all-GPU MoE 4/4 with zero-offload load_estimate yields 4 entries");
      if (e2.size() == 4) {
        bool all_gpu = true;
        for (auto& c : e2) if (c.location != plan::MemoryLocation::gpu) all_gpu = false;
        check(all_gpu, "all-GPU MoE entries are gpu");
      }
      // Explicit observed_entries wins even for partial.
      plan::MemoryEntry o;
      o.layer = 0;
      o.expert = 2;
      o.kind = plan::MemoryEntry::Kind::moe_expert;
      o.location = plan::MemoryLocation::gpu;
      s.gpu_experts_per_layer = 2;
      s.observed_entries = std::vector<plan::MemoryEntry>{o};
      auto e3 = shadow_memory_entries(s);
      check(e3.size() == 1 && e3[0].expert == 2, "observed_entries wins over invented first-N");
      s.observed_entries = std::nullopt;
    }
    // Empty descriptor -> empty.
    {
      struct EmptyStub final : public flyx::interfaces::Model {
        flyx_model_desc d_{};
        const flyx_model_desc& desc() const override { return d_; }
        int drafters() const override { return 0; }
        const char* drafter_name(int) const override { return ""; }
        const char* drafter() const override { return "none"; }
        std::vector<int> draft_widths(int) const override { return {}; }
        int block_drafts(int) const override { return 0; }
        int trained_ctx() const override { return 1024; }
        bool kv_fp8_by_default() const override { return false; }
        std::vector<flyx_node> prefill_program() const override { return {}; }
        std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
      };
      EmptyStub es;
      ShadowSnapshot s;
      s.valid = true;
      s.model = &es;
      s.gpu_layers = 1;
      s.gpu_experts_per_layer = 0;
      check(shadow_memory_entries(s).empty(), "empty descriptor yields empty (no synthetic fallback)");
    }
    // Hosted KV tiers: device/pinned/pageable split, never GPU-only.
    {
      struct KvStub final : public flyx::interfaces::Model {
        flyx_model_desc d_{};
        flyx_block b_[1]{};
        flyx_state st_[1]{};
        const flyx_model_desc& desc() const override { return d_; }
        KvStub() {
          d_.n_blocks = 1;
          d_.blocks = b_;
          b_[0].kind = FLYX_BLOCK_ATTN;
          d_.n_states = 1;
          d_.states = st_;
          st_[0].kind = FLYX_STATE_KV;
        }
        int drafters() const override { return 0; }
        const char* drafter_name(int) const override { return ""; }
        const char* drafter() const override { return "none"; }
        std::vector<int> draft_widths(int) const override { return {}; }
        int block_drafts(int) const override { return 0; }
        int trained_ctx() const override { return 1024; }
        bool kv_fp8_by_default() const override { return false; }
        std::vector<flyx_node> prefill_program() const override { return {}; }
        std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
      };
      KvStub ks;
      ShadowSnapshot s;
      s.valid = true;
      s.model = &ks;
      s.gpu_layers = 1;
      s.gpu_experts_per_layer = 0;
      s.load_estimate = flyx_load_estimate{};
      s.load_estimate->weights_bytes = 1ULL << 30;
      s.load_estimate->dense_layers = 1;
      flyx_seq_size sz{};
      sz.device = 10;
      sz.pinned = 6;
      sz.host = 16;  // pageable = 10
      s.seq_size = sz;
      auto e = shadow_memory_entries(s);
      bool has_gpu = false, has_pinned = false, has_page = false;
      for (auto& c : e) {
        if (c.kind != plan::MemoryEntry::Kind::kv_part) continue;
        if (c.location == plan::MemoryLocation::gpu && c.bytes == 10) has_gpu = true;
        if (c.location == plan::MemoryLocation::pinned_ram && c.bytes == 6) has_pinned = true;
        if (c.location == plan::MemoryLocation::pageable_ram && c.bytes == 10) has_page = true;
      }
      check(has_gpu && has_pinned && has_page, "hosted KV emits gpu/pinned/pageable kv_part tiers (never GPU-only)");
      check(plan::MemoryTableTestAccess::check_entries(e) == std::nullopt, "multi-tier kv_part passes check_entries");
    }
    // Dense partial: 1 of 2 dense layers without observed -> empty.
    {
      struct Dense2 final : public flyx::interfaces::Model {
        flyx_model_desc d_{};
        flyx_block b_[2]{};
        const flyx_model_desc& desc() const override { return d_; }
        Dense2() {
          d_.n_blocks = 2;
          d_.blocks = b_;
          b_[0].kind = FLYX_BLOCK_ATTN;
          b_[1].kind = FLYX_BLOCK_MLP;
        }
        int drafters() const override { return 0; }
        const char* drafter_name(int) const override { return ""; }
        const char* drafter() const override { return "none"; }
        std::vector<int> draft_widths(int) const override { return {}; }
        int block_drafts(int) const override { return 0; }
        int trained_ctx() const override { return 1024; }
        bool kv_fp8_by_default() const override { return false; }
        std::vector<flyx_node> prefill_program() const override { return {}; }
        std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
      };
      Dense2 d2;
      ShadowSnapshot s;
      s.valid = true;
      s.model = &d2;
      s.gpu_layers = 1;
      s.gpu_experts_per_layer = 0;
      s.load_estimate = flyx_load_estimate{};
      s.load_estimate->weights_bytes = 1ULL << 30;
      s.load_estimate->dense_layers = 1;
      // 1 ATTN + 1 MLP = 1 transformer layer (n_mixers=1): gpu==1 with zero offload is all-GPU.
      check(!shadow_memory_entries(s).empty(), "single-layer dense 1/1 yields entries (all-GPU)");
      s.gpu_layers = 0;
      s.load_estimate->offload_pinned_bytes = 1ULL << 30;
      check(shadow_memory_entries(s).empty(),
            "single-layer dense 0/1 without observed_entries stays unplaced (no pinned_ram guess)");
      // Realistic 2-layer Llama: 2 ATTN + 2 MLP = 4 blocks, 2 transformer layers.
      struct Llama2 final : public flyx::interfaces::Model {
        flyx_model_desc d_{};
        flyx_block b_[4]{};
        const flyx_model_desc& desc() const override { return d_; }
        Llama2() {
          d_.n_blocks = 4;
          d_.blocks = b_;
          b_[0].kind = FLYX_BLOCK_ATTN;
          b_[1].kind = FLYX_BLOCK_MLP;
          b_[2].kind = FLYX_BLOCK_ATTN;
          b_[3].kind = FLYX_BLOCK_MLP;
        }
        int drafters() const override { return 0; }
        const char* drafter_name(int) const override { return ""; }
        const char* drafter() const override { return "none"; }
        std::vector<int> draft_widths(int) const override { return {}; }
        int block_drafts(int) const override { return 0; }
        int trained_ctx() const override { return 1024; }
        bool kv_fp8_by_default() const override { return false; }
        std::vector<flyx_node> prefill_program() const override { return {}; }
        std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
      };
      Llama2 llama2;
      ShadowSnapshot s2;
      s2.valid = true;
      s2.model = &llama2;
      s2.gpu_experts_per_layer = 0;
      s2.gpu_layers = 2;
      s2.load_estimate = flyx_load_estimate{};
      s2.load_estimate->weights_bytes = 1ULL << 30;
      s2.load_estimate->dense_layers = 2;
      {
        auto e2 = shadow_memory_entries(s2);
        check(!e2.empty(), "2-layer Llama gpu==2 with zero offload succeeds with all GPU entries");
        if (!e2.empty()) {
          bool all_gpu = true;
          for (auto &c : e2) if (c.location != plan::MemoryLocation::gpu) all_gpu = false;
          check(all_gpu, "2-layer Llama all-GPU entries are gpu");
        }
      }
      s2.gpu_layers = 1;
      check(shadow_memory_entries(s2).empty(), "2-layer Llama gpu==1 refuses (partial unobserved)");
      s2.gpu_layers = 0;
      s2.load_estimate->offload_pageable_bytes = 1ULL << 30;
      check(shadow_memory_entries(s2).empty(),
            "2-layer Llama gpu==0 without observed_entries stays unplaced (no pinned_ram guess)");
    }

    // Round 3 Item 4 regression: capture with zero GPU experts, pageable CPU-path allocation,
    // and no per-cell observations -> topology stays unplaced and quote is refused (never stamped pinned).
    {
      MoeStub cpu_moe(4);
      ShadowSnapshot base_cpu;
      base_cpu.generation = 11;
      base_cpu.valid = true;
      base_cpu.gpu_layers = 0;
      base_cpu.gpu_experts_per_layer = 0;
      base_cpu.rows_per_pass = 256;
      base_cpu.order = interfaces::PrefillOrder::pass_by_pass;
      base_cpu.cold_path = interfaces::ColdExpertPath::cpu;
      base_cpu.model = &cpu_moe;
      base_cpu.workspace_bytes = 64ULL << 20;

      flyx_backend_api api_cpu{};
      api_cpu.abi_version = FLYX_BACKEND_ABI_VERSION;
      api_cpu.struct_size = uint32_t(sizeof(api_cpu));
      api_cpu.memory = [](flyx_bmodel*, flyx_memory_info* out) -> int {
        *out = {};
        out->free = 16ULL << 30;
        out->total = 32ULL << 30;
        return 0;
      };
      api_cpu.free_pinned_ram_bytes = [](uint64_t* out) -> int {
        *out = 16ULL << 30;
        return 0;
      };
      api_cpu.seq_size = [](flyx_bmodel*, const flyx_seq_layout*, flyx_seq_size* out) -> int {
        *out = {};
        out->device = 32ULL << 20;
        out->device_positions = 0;
        return 0;
      };
      api_cpu.estimate_load = [](const flyx_model_desc*, const flyx_open_options*, uint64_t, uint64_t,
                                 flyx_load_estimate* out) -> int {
        *out = {};
        out->weights_bytes = 100ULL << 20;
        out->offload_pinned_bytes = 0;
        out->offload_pageable_bytes = 900ULL << 20;  // pageable CPU-path allocation
        out->dense_layers = 0;
        out->experts_per_layer = 4;
        out->cpu_experts = 1;
        out->cold_pad = FLYX_ESTIMATE_COLD_PATH_RESOLVED;
        out->cold_path = plan::kCpuPath;
        return 0;
      };
      api_cpu.plan_facts = [](flyx_bmodel*, flyx_plan_facts* out) -> int {
        *out = {};
        out->path = plan::kCpuPath;
        out->link = 16000000000ULL;
        return 0;
      };
      flyx_bmodel* bm_cpu = reinterpret_cast<flyx_bmodel*>(uintptr_t(1));
      flyx_seq_layout layout_cpu{1024, 0, FLYX_KV_READ_ALL, 0, 0, 0};
      const ShadowSnapshot captured = capture_live_shadow_snapshot(
          base_cpu, &api_cpu, bm_cpu, layout_cpu, 0, 256, 64ULL << 20, nullptr, 16e6,
          []() -> uint64_t { return 11; });
      check(captured.valid && !captured.observed_entries.has_value() &&
                captured.load_estimate.has_value() && captured.load_estimate->offload_pageable_bytes > 0 &&
                captured.placement_source == ShadowSnapshot::PlacementSource::estimated &&
                !captured.has_observed_placement(),
            "Item 4 capture with preflight estimate_load and no observed_entries is tagged estimated, never observed");
      const auto entries = shadow_memory_entries(captured);
      check(entries.empty(),
            "Item 4 CPU-path all-cold MoE without observed_entries stays unplaced (never stamped pinned)");
      plan::MemoryTable tbl(make_shadow_observed_sizing(captured), entries,
                            shadow_memory_size_calculator(captured));
      std::string refuse_why;
      auto q = tbl.memory_needed(make_shadow_quote_request(captured, 0),
                                 make_shadow_available_memory(captured), &refuse_why);
      check(!q.has_value() && refuse_why.find("empty memory table") != std::string::npos,
            "Item 4 CPU-path all-cold MoE without observed_entries refuses quote");

      // Also verify MTP without observed_entries stays unplaced and refuses.
      struct MtpStub final : public flyx::interfaces::Model {
        flyx_model_desc d_{};
        flyx_block b_[2]{};
        const flyx_model_desc& desc() const override { return d_; }
        MtpStub() {
          d_.n_blocks = 2;
          d_.blocks = b_;
          b_[0].kind = FLYX_BLOCK_ATTN;
          b_[1].kind = FLYX_BLOCK_MTP;
        }
        int drafters() const override { return 0; }
        const char* drafter_name(int) const override { return ""; }
        const char* drafter() const override { return "none"; }
        std::vector<int> draft_widths(int) const override { return {}; }
        int block_drafts(int) const override { return 0; }
        int trained_ctx() const override { return 1024; }
        bool kv_fp8_by_default() const override { return false; }
        std::vector<flyx_node> prefill_program() const override { return {}; }
        std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
      };
      MtpStub mtp_stub;
      ShadowSnapshot snap_mtp = captured;
      snap_mtp.model = &mtp_stub;
      snap_mtp.gpu_layers = 1;
      snap_mtp.load_estimate->offload_pageable_bytes = 0;
      check(shadow_memory_entries(snap_mtp).empty(),
            "Item 4 MTP without observed_entries stays unplaced (never guessed gpu)");
    }
  }

  {  // P1 #4b: shadow adapter binds captured source & post-open stay.
    struct BindStub final : public flyx::interfaces::Model {
      flyx_model_desc d_{};
      flyx_block b_[1]{};
      const flyx_model_desc& desc() const override { return d_; }
      BindStub() {
        d_.n_blocks = 1;
        d_.blocks = b_;
        b_[0].kind = FLYX_BLOCK_ATTN;
      }
      int drafters() const override { return 0; }
      const char* drafter_name(int) const override { return ""; }
      const char* drafter() const override { return "none"; }
      std::vector<int> draft_widths(int) const override { return {}; }
      int block_drafts(int) const override { return 0; }
      int trained_ctx() const override { return 1024; }
      bool kv_fp8_by_default() const override { return false; }
      std::vector<flyx_node> prefill_program() const override { return {}; }
      std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
    };
    BindStub bs;
    ShadowSnapshot snap;
    snap.valid = true;
    snap.model = &bs;
    snap.gpu_layers = 1;
    snap.gpu_experts_per_layer = 0;
    snap.rows_per_pass = 256;
    snap.order = interfaces::PrefillOrder::pass_by_pass;
    snap.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    snap.seq_layout = flyx_seq_layout{128, 0, FLYX_KV_READ_ALL, 0, 0, 0};
    flyx_seq_size sz{};
    sz.device_positions = 0;
    sz.copies = 0;
    sz.strata_from = 0;
    snap.seq_size = sz;
    auto good = make_shadow_quote_request(snap, 0);
    check(request_matches_shadow_snapshot(snap, good), "P1#4b matching request binds");
    {
      auto bad = good;
      bad.pre_open = true;
      check(!request_matches_shadow_snapshot(snap, bad), "P1#4b pre_open refuses");
    }
    {
      auto bad = good;
      bad.committed_sessions = 2;
      check(!request_matches_shadow_snapshot(snap, bad), "P1#4b committed_sessions!=1 refuses");
    }
    {
      auto bad = good;
      bad.current_candidate_id = std::nullopt;
      check(!request_matches_shadow_snapshot(snap, bad), "P1#4b missing current_candidate_id refuses");
    }
    {
      auto bad = good;
      bad.current_candidate_id = std::string("WRONG");
      check(!request_matches_shadow_snapshot(snap, bad), "P1#4b different current_candidate_id refuses");
    }
  }

  {  // Finding 4: Preflight estimate_load facts are tagged "estimated"; "observed"
     // is claimed ONLY when observed_entries comes from the loaded backend.
    struct Dense1 final : public flyx::interfaces::Model {
      flyx_model_desc d_{};
      flyx_block b_[1]{};
      const flyx_model_desc& desc() const override { return d_; }
      Dense1() {
        d_.n_blocks = 1;
        d_.blocks = b_;
        b_[0].kind = FLYX_BLOCK_ATTN;
      }
      int drafters() const override { return 0; }
      const char* drafter_name(int) const override { return ""; }
      const char* drafter() const override { return "none"; }
      std::vector<int> draft_widths(int) const override { return {}; }
      int block_drafts(int) const override { return 0; }
      int trained_ctx() const override { return 1024; }
      bool kv_fp8_by_default() const override { return false; }
      std::vector<flyx_node> prefill_program() const override { return {}; }
      std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
    };
    Dense1 d1;

    static flyx_load_estimate est_ret{};
    est_ret = {};
    est_ret.weights_bytes = 1ULL << 30;
    est_ret.dense_layers = 1;
    flyx_backend_api api{};
    api.abi_version = FLYX_BACKEND_ABI_VERSION;
    api.struct_size = sizeof(api);
    api.memory = [](flyx_bmodel*, flyx_memory_info* out) -> int {
      out->total = 16ULL << 30;
      out->free = 8ULL << 30;
      out->weights = 1ULL << 30;
      out->workspace = 64ULL << 20;
      return 0;
    };
    api.seq_size = [](flyx_bmodel*, const flyx_seq_layout*, flyx_seq_size* out) -> int {
      *out = {};
      out->device = 128ULL << 20;
      out->device_positions = 128;
      return 0;
    };
    api.estimate_load = [](const flyx_model_desc*, const flyx_open_options*, uint64_t, uint64_t,
                           flyx_load_estimate* out) -> int {
      *out = est_ret;
      return 0;
    };
    api.plan_facts = [](flyx_bmodel*, flyx_plan_facts* out) -> int {
      *out = {};
      out->link = 16000.0;
      return 0;
    };
    api.free_pinned_ram_bytes = [](uint64_t* out) -> int {
      *out = 16ULL << 30;
      return 0;
    };

    ShadowSnapshot base;
    base.generation = 1;
    base.valid = true;
    base.gpu_layers = 1;
    base.gpu_experts_per_layer = 0;
    base.rows_per_pass = 256;
    base.model = &d1;
    flyx_seq_layout layout{128, 128, FLYX_KV_READ_ALL, 0, 0, 0};
    flyx_bmodel* fake_bm = reinterpret_cast<flyx_bmodel*>(uintptr_t(1));
    const ShadowSnapshot est_snap =
        capture_live_shadow_snapshot(base, &api, fake_bm, layout, 0, 256, 64ULL << 20, nullptr, 16e6, []() { return 1ULL; });
    check(est_snap.valid && est_snap.placement_source == ShadowSnapshot::PlacementSource::estimated &&
              !est_snap.has_observed_placement(),
          "Finding 4: preflight estimate_load snapshot without observed_entries is estimated, never observed");

    ShadowSnapshot base_obs = base;
    plan::MemoryEntry gpu_cell;
    gpu_cell.layer = 0;
    gpu_cell.expert = -1;
    gpu_cell.kind = plan::MemoryEntry::Kind::whole_layer;
    gpu_cell.location = plan::MemoryLocation::gpu;
    gpu_cell.bytes = 1ULL << 30;
    base_obs.seq_layout = layout;
    base_obs.observed_entries = std::vector<plan::MemoryEntry>{gpu_cell};
    const ShadowSnapshot obs_snap = capture_live_shadow_snapshot(
        base_obs, &api, fake_bm, layout, 0, 256, 64ULL << 20, nullptr, 16e6, []() { return 1ULL; });
    check(obs_snap.valid && obs_snap.placement_source == ShadowSnapshot::PlacementSource::observed &&
              obs_snap.has_observed_placement(),
          "Finding 4: snapshot with loaded-backend observed_entries is tagged observed");

    // Finding 3 (Round 5): Observations never relabeled across captures with same expert count
    // when generation changes OR sequence layout changes (direct capture + PlanShadow::end).
    {
      // Case A: Generation changed (observed at gen 1, capture at gen 2) with equal expert count (0 == 0).
      const ShadowSnapshot gen_changed = capture_live_shadow_snapshot(
          base_obs, &api, fake_bm, layout, 0, 256, 64ULL << 20, nullptr, 16e6, []() { return 2ULL; });
      check(gen_changed.valid && !gen_changed.observed_entries.has_value() &&
                gen_changed.placement_source == ShadowSnapshot::PlacementSource::estimated &&
                !gen_changed.has_observed_placement(),
            "Round 5 Finding 3: equal expert count across generation change drops observed_entries");

      // Case B: Layout changed (e.g. device_positions / method changed) at same generation and equal expert count.
      flyx_seq_layout layout_other = layout;
      layout_other.device_positions = 64;
      const ShadowSnapshot layout_changed = capture_live_shadow_snapshot(
          base_obs, &api, fake_bm, layout_other, 0, 256, 64ULL << 20, nullptr, 16e6, []() { return 1ULL; });
      check(layout_changed.valid && !layout_changed.observed_entries.has_value() &&
                layout_changed.placement_source == ShadowSnapshot::PlacementSource::estimated &&
                !layout_changed.has_observed_placement(),
            "Round 5 Finding 3: equal expert count across seq_layout change drops observed_entries");

      // Case C: Stale observed_generation or observed_layout stamped directly on ShadowSnapshot is refused
      // by shadow_memory_entries and PlanShadow::end (never classified as observed).
      ShadowSnapshot direct_stale = obs_snap;
      direct_stale.observed_generation = 99;
      check(shadow_memory_entries(direct_stale).empty() ||
                shadow_memory_entries(direct_stale).front().bytes != gpu_cell.bytes,
            "Round 5 Finding 3: mismatched observed_generation does not override shadow_memory_entries");

      ShadowSnapshot direct_bad_layout = obs_snap;
      direct_bad_layout.observed_layout = layout_other;
      check(shadow_memory_entries(direct_bad_layout).empty() ||
                shadow_memory_entries(direct_bad_layout).front().bytes != gpu_cell.bytes,
            "Round 5 Finding 3: mismatched observed_layout does not override shadow_memory_entries");

      const std::string saved_np_f3 = os::getenv_str(env::kUseNewPlanner);
      struct RestoreNpF3 {
        std::string saved;
        ~RestoreNpF3() {
#if defined(_WIN32)
          _putenv_s(env::kUseNewPlanner, saved.c_str());
#else
          if (saved.empty()) unsetenv(env::kUseNewPlanner);
          else setenv(env::kUseNewPlanner, saved.c_str(), 1);
#endif
        }
      } restore_np_f3{saved_np_f3};
#if defined(_WIN32)
      _putenv_s(env::kUseNewPlanner, "1");
#else
      setenv(env::kUseNewPlanner, "1", 1);
#endif

      PlanShadow ps_gen;
      plan::KvTiers tiers_f3{};
      plan::Budget budget_f3;
      budget_f3.layout = layout;
      PlanShadow::LoadState ls_f3;
      ls_f3.api = &api;
      ls_f3.bm = fake_bm;
      ls_f3.model = &d1;
      ls_f3.tiers = tiers_f3;
      ls_f3.budget = &budget_f3;
      ls_f3.prefill_chunk = 256;
      ls_f3.max_ctx = 128;
      ls_f3.resident_experts = 0;
      if (ps_gen.init(ls_f3)) {
        ps_gen.set_shadow_snapshot(direct_stale);
        auto b_g = ps_gen.begin(&api, fake_bm, 0, 16, 1, nullptr);
        auto r_g = ps_gen.end(&api, fake_bm, b_g, 0, 16, 1, 1.0, 1, 1, 1, 16.0);
        check(r_g.planner_comparison.active && r_g.planner_comparison.placement_source == "estimated",
              "Round 5 Finding 3: PlanShadow drops observed placement when observed_generation != generation");

        ps_gen.set_shadow_snapshot(direct_bad_layout);
        auto b_l = ps_gen.begin(&api, fake_bm, 0, 16, 1, nullptr);
        auto r_l = ps_gen.end(&api, fake_bm, b_l, 0, 16, 1, 1.0, 1, 1, 1, 16.0);
        check(r_l.planner_comparison.active && r_l.planner_comparison.placement_source == "estimated",
              "Round 5 Finding 3: PlanShadow drops observed placement when observed_layout != seq_layout");
      }
    }

    // Verify PlanShadow::end + plan_record_json emit placement_source honestly.
    const std::string saved_np = os::getenv_str(env::kUseNewPlanner);
    struct RestoreNp {
      std::string saved;
      ~RestoreNp() {
#if defined(_WIN32)
        _putenv_s(env::kUseNewPlanner, saved.c_str());
#else
        if (saved.empty()) unsetenv(env::kUseNewPlanner);
        else setenv(env::kUseNewPlanner, saved.c_str(), 1);
#endif
      }
    } restore_np{saved_np};
#if defined(_WIN32)
    _putenv_s(env::kUseNewPlanner, "1");
#else
    setenv(env::kUseNewPlanner, "1", 1);
#endif

    PlanRecord cmp_est;
    cmp_est.present = true;
    cmp_est.planner_comparison.active = true;
    cmp_est.planner_comparison.old_choice = "mapped-1024";
    cmp_est.planner_comparison.new_choice = "";
    cmp_est.planner_comparison.status = "unavailable";
    cmp_est.planner_comparison.placement_source = "estimated";
    check(plan_record_json(cmp_est, false).find("\"placement_source\":\"estimated\"") != std::string::npos,
          "Finding 4: active PlannerComparison JSON emits placement_source=estimated");

    PlanShadow ps;
    plan::KvTiers tiers{};
    plan::Budget budget;
    budget.layout = layout;
    PlanShadow::LoadState ls;
    ls.api = &api;
    ls.bm = fake_bm;
    ls.model = &d1;
    ls.tiers = tiers;
    ls.budget = &budget;
    ls.prefill_chunk = 256;
    ls.max_ctx = 128;
    ls.resident_experts = 0;
    if (ps.init(ls)) {
      ps.set_shadow_snapshot(est_snap);
      auto b = ps.begin(&api, fake_bm, 0, 16, 1, nullptr);
      auto rec_est = ps.end(&api, fake_bm, b, 0, 16, 1, 1.0, 1, 1, 1, 16.0);
      check(rec_est.planner_comparison.active && rec_est.planner_comparison.placement_source == "estimated",
            "Finding 4: PlanShadow::end tags preflight estimate_load as placement_source=estimated (got " +
                rec_est.planner_comparison.placement_source + ")");

      ps.set_shadow_snapshot(obs_snap);
      auto b2 = ps.begin(&api, fake_bm, 0, 16, 1, nullptr);
      auto rec_obs = ps.end(&api, fake_bm, b2, 0, 16, 1, 1.0, 1, 1, 1, 16.0);
      check(rec_obs.planner_comparison.active && rec_obs.planner_comparison.placement_source == "observed" &&
                rec_obs.planner_comparison.has_full_width_sample,
            "Finding 4: PlanShadow::end tags loaded observed_entries as placement_source=observed (got " +
                rec_obs.planner_comparison.placement_source + ")");

      ShadowSnapshot no_full = obs_snap;
      no_full.has_full_width_sample = false;
      ps.set_shadow_snapshot(no_full);
      auto b3 = ps.begin(&api, fake_bm, 0, 16, 1, nullptr);
      auto rec_nf = ps.end(&api, fake_bm, b3, 0, 16, 1, 1.0, 1, 1, 1, 16.0);
      const std::string nf_json = plan_record_json(rec_nf, false);
      const std::string nf_text = plan_record_text(rec_nf);
      check(rec_nf.planner_comparison.active && !rec_nf.planner_comparison.has_full_width_sample &&
                nf_json.find("\"has_full_width_sample\":false") != std::string::npos &&
                nf_text.find("no full-width sample") != std::string::npos,
            "Finding 4: PlanShadow publishes has_full_width_sample=false in JSON and text without Engine accessors");
      check(rec_obs.picked_plan.attempted && !rec_obs.picked_plan.picked && !rec_obs.picked_plan.refusal.empty() &&
                rec_obs.picked_plan.refusal.find("start_candidate_id") == std::string::npos &&
                std::string(rec_obs.picked_plan.seams.candidate_source) ==
                    plan::CandidateSource::implementation_name() &&
                plan_record_json(rec_obs, false).find("\"picked_plan\"") != std::string::npos,
            "PlanShadow::end binds start_candidate_id through CandidateSource and logs refusal/seams (refusal=" +
                rec_obs.picked_plan.refusal + ")");
    }

    // Production load-shadow entry point (engine.cpp make_load_shadow_baked_state ->
    // CandidateSource::enumerate): runs unconditionally!
    {
      plan::MemoryTable load_tbl(make_shadow_observed_sizing(obs_snap),
                                 shadow_memory_entries(obs_snap),
                                 shadow_memory_size_calculator(obs_snap), {}, /*shadow_only=*/true);
      const plan::QuoteRequest load_req = make_shadow_quote_request(obs_snap, obs_snap.seq_layout->strata_from);
      std::string load_q_err;
      const auto load_q = load_tbl.memory_needed(load_req, make_shadow_available_memory(obs_snap), &load_q_err);
      check(load_q.has_value() && !load_q->candidates.empty(),
            "engine load-shadow L2 stay quotes (" + load_q_err + ")");
      if (load_q) {
        const plan::BakedState baked_lite =
            make_load_shadow_baked_state(obs_snap, load_req, *load_q, obs_snap.rows_per_pass);
        check(baked_lite.start_candidate_id.has_value() && !baked_lite.start_candidate_id->empty() &&
                  baked_lite.end_candidate_id == baked_lite.start_candidate_id,
              "make_load_shadow_baked_state binds exact start_candidate_id and end_candidate_id");
        std::string enum_err;
        const auto unit_cands = plan::CandidateSource::enumerate(baked_lite, load_tbl, &enum_err);
        check(!unit_cands.empty() && unit_cands[0].outward_quote.valid() && unit_cands[0].return_quote.valid(),
              "engine load-shadow CandidateSource::enumerate yields bound unit candidates (" + enum_err + ")");
      }
    }

    // End-to-end formal L2 quote & shadow propagation of primary host-KV split vs
    // separate lower-bit hosted KV copy -> CandidateSource -> PassPricer -> 2-pass pricing!
    {
      interfaces::LayerDims d;
      d.hidden = 512;
      d.inter = 1024;
      d.n_heads = 8;
      d.n_kv = 2;
      d.head_dim = 64;
      auto real_layer_fn = [d](int /*layer*/, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                               std::vector<interfaces::WorkStage>* pool) -> bool {
        models::build_layer_work_into(in, d, out, pool);
        for (auto& ws : out.stages) {
          if (ws.device == interfaces::WorkStage::Device::gpu && ws.kernel.empty()) ws.kernel = ws.stage_id;
        }
        return out.valid;
      };

      // Case (i): Primary host-KV split WITH explicit pinned kv_part capacity cell
      // (pinned > 0, device_positions = 10, copy_host = 0, copies = 0).
      // Pinned kv_part MUST NOT set write_kv_to_host or has_host_kv_copy; at context=9,
      // rows=2 (kv_bytes_per_pos=64 -> 128 B total), PassPricer bills exact 64 B GPU
      // kv_writeback + 64 B host kv_writeback_host (NOT 128 B host)!
      {
        ShadowSnapshot snap_primary = obs_snap;
        snap_primary.gpu_layers = 1;
        snap_primary.gpu_experts_per_layer = 0;
        snap_primary.rows_per_pass = 2;
        snap_primary.seq_layout = flyx_seq_layout{256, 10, FLYX_KV_READ_ALL, 0, /*copy_host=*/0, 0};
        snap_primary.seq_size->device_positions = 10;
        snap_primary.seq_size->host = 16384;
        snap_primary.seq_size->pinned = 16384;
        snap_primary.seq_size->copies = 0;
        plan::MemoryEntry e0;
        e0.layer = 0;
        e0.kind = plan::MemoryEntry::Kind::whole_layer;
        e0.location = plan::MemoryLocation::gpu;
        e0.bytes = 64ull << 20;
        plan::MemoryEntry kv_pinned;
        kv_pinned.layer = 0;
        kv_pinned.kind = plan::MemoryEntry::Kind::kv_part;
        kv_pinned.location = plan::MemoryLocation::pinned_ram;
        kv_pinned.bytes = 16384;
        snap_primary.observed_entries = std::vector<plan::MemoryEntry>{e0, kv_pinned};
        snap_primary.observed_layout = snap_primary.seq_layout;
        snap_primary.observed_generation = snap_primary.generation;

        plan::MemoryTable tbl_p(make_shadow_observed_sizing(snap_primary),
                                shadow_memory_entries(snap_primary),
                                shadow_memory_size_calculator(snap_primary), {}, /*shadow_only=*/true);
        const plan::QuoteRequest req_p = make_shadow_quote_request(snap_primary, 0);
        std::string perr;
        const auto q_p = tbl_p.memory_needed(req_p, make_shadow_available_memory(snap_primary), &perr);
        check(q_p.has_value() && !q_p->candidates.empty(), "shadow primary host-KV quotes (" + perr + ")");
        if (q_p && !q_p->candidates.empty()) {
          plan::BakedState bk_p = make_load_shadow_baked_state(snap_primary, req_p, *q_p, 2);
          bk_p.layer_static[0].kv_bytes_per_pos = 64.0;
          std::string eerr;
          const auto cands_p = plan::CandidateSource::enumerate(bk_p, tbl_p, &eerr);
          check(!cands_p.empty() && !cands_p[0].write_kv_to_host && !cands_p[0].has_host_kv_copy,
                "primary host-KV split with pinned kv_part cell (hosted_copies=0) does NOT set write_kv_to_host or has_host_kv_copy (" +
                    eerr + ")");
          if (!cands_p.empty()) {
            interfaces::LayerWorkInput probe_in;
            probe_in.layer_index = 0;
            probe_in.placement.gpu_kv_positions = 10;
            probe_in.placement.kv_bytes_per_pos = 64.0;
            probe_in.shape.rows = 2;
            probe_in.shape.context_pos = 9;
            probe_in.shape.rows_per_pass = 2;
            probe_in.shape.cpu_threads = 1;
            interfaces::LayerWork probe_w;
            check(real_layer_fn(0, probe_in, probe_w, nullptr), "primary split real_layer_fn probe builds");

            plan::SpeedTable sp_p;
            sp_p.version = 1;
            std::string sp_diag;
            for (const auto& st : probe_w.stages) {
              if (st.device == interfaces::WorkStage::Device::pcie_d2h) {
                plan::MeasurementSeries ds;
                ds.varies = plan::MeasurementSeries::Varies::bytes;
                ds.device = interfaces::WorkStage::Device::pcie_d2h;
                ds.host_memory_class = plan::HostMemoryClass::pinned;
                // 1 ms per byte so 64 B host D2H = 64.0 ms (vs 128.0 ms if write_kv_to_host leaked!)
                ds.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 64.0, 64.0, 64.0, 4, 64.0});
                ds.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 128.0, 128.0, 128.0, 4, 128.0});
                plan::insert_measurement_series(sp_p, ds, &sp_diag);
              } else if (st.device == interfaces::WorkStage::Device::pcie_h2d) {
                plan::MeasurementSeries hs;
                hs.varies = plan::MeasurementSeries::Varies::bytes;
                hs.device = interfaces::WorkStage::Device::pcie_h2d;
                hs.host_memory_class = plan::HostMemoryClass::pinned;
                hs.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 1.0, 1e-6, 1e-6, 4, 1.0});
                hs.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 1e9, 1e-6, 1e-6, 4, 1e9});
                plan::insert_measurement_series(sp_p, hs, &sp_diag);
              } else if (st.device == interfaces::WorkStage::Device::gpu) {
                plan::MeasurementSeries gs;
                gs.varies = plan::MeasurementSeries::Varies::rows;
                gs.precision = st.precision;
                gs.device = interfaces::WorkStage::Device::gpu;
                gs.kernel = st.kernel;
                gs.dims = st.dims;
                gs.cpu_threads = 1;
                gs.fixed_context_pos = 9;
                // Give GPU kv_writeback 10.0 ms (only present if 64 B primary GPU write-back is kept!)
                const double ms = (st.stage_id == "kv_writeback") ? 10.0 : 1e-6;
                gs.points.push_back(plan::MeasurementSeries::Point{1, 9, 9, 1.0, ms, ms, 4, 1.0});
                gs.points.push_back(plan::MeasurementSeries::Point{2, 9, 9, 1e18, ms, ms, 4, 1e18});
                plan::insert_measurement_series(sp_p, gs, &sp_diag);
              }
            }
            sp_p.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
            sp_p.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};

            plan::PassPricer pricer_p(bk_p, sp_p, plan::BatchKind::single, real_layer_fn, 1);
            // Verify resolved layer input & exact split: 64 B GPU kv_writeback + 64 B host kv_writeback_host!
            std::vector<std::vector<interfaces::LayerWork>> built_p;
            const std::array<plan::PassShape, 1> pass1 = {plan::PassShape{9, 2}};
            check(pricer_p.build_passes_work(cands_p[0].plan, pass1, &cands_p[0], built_p) && !built_p.empty() &&
                      !built_p[0].empty(),
                  "primary split PassPricer builds real LayerWork");
            double gpu_wb_b = 0.0, host_wb_b = 0.0;
            if (!built_p.empty() && !built_p[0].empty()) {
              for (const auto& st : built_p[0][0].stages) {
                if (st.stage_id == "kv_writeback") gpu_wb_b += st.bytes;
                if (st.stage_id == "kv_writeback_host") host_wb_b += st.bytes;
              }
            }
            const plan::PricedTime pt_p = pricer_p.passes_time(cands_p[0].plan, pass1, nullptr, &cands_p[0]);
            // GPU kv_writeback (10 ms) + host D2H kv_writeback_host (64 ms) overlap after attn_gpu -> 64.0 ms!
            check(std::fabs(gpu_wb_b - 64.0) <= 1e-9 && std::fabs(host_wb_b - 64.0) <= 1e-9 && pt_p.ok &&
                      std::fabs(pt_p.ms - 64.0) < 1e-3,
                  "pinned kv_part at ctx=9, rows=2 splits strictly by gpu_kv_positions=10 into 64 B GPU + 64 B host (gpu=" +
                      std::to_string(gpu_wb_b) + ", host=" + std::to_string(host_wb_b) + ", ms=" +
                      std::to_string(pt_p.ms) + ", err=" + pt_p.missing + ")");
          }
        }
      }

      // Case (ii): GPU primary K/V (device_positions = 10) + active lower-bit hosted copy
      // (copy_host = 1, copies = 1, layer_host_kv_copy_bytes_per_pos = {16.0}) -> end-to-end
      // MemoryTable -> make_load_shadow_baked_state -> CandidateSource -> PassPricer -> 2-pass pricing!
      {
        ShadowSnapshot snap_copy = obs_snap;
        snap_copy.gpu_layers = 1;
        snap_copy.gpu_experts_per_layer = 0;
        snap_copy.rows_per_pass = 1;
        snap_copy.seq_layout = flyx_seq_layout{256, 10, FLYX_KV_AUTO, 2, /*copy_host=*/1, 0};
        snap_copy.seq_size->device_positions = 10;
        snap_copy.seq_size->host = 4096;
        snap_copy.seq_size->pinned = 4096;
        snap_copy.seq_size->copies = 1;
        snap_copy.layer_host_kv_copy_bytes_per_pos = {16.0};
        plan::MemoryEntry e0;
        e0.layer = 0;
        e0.kind = plan::MemoryEntry::Kind::whole_layer;
        e0.location = plan::MemoryLocation::gpu;
        e0.bytes = 64ull << 20;
        snap_copy.observed_entries = std::vector<plan::MemoryEntry>{e0};
        snap_copy.observed_layout = snap_copy.seq_layout;
        snap_copy.observed_generation = snap_copy.generation;

        plan::MemoryTable tbl_c(make_shadow_observed_sizing(snap_copy),
                                shadow_memory_entries(snap_copy),
                                shadow_memory_size_calculator(snap_copy), {}, /*shadow_only=*/true);
        const plan::QuoteRequest req_c = make_shadow_quote_request(snap_copy, 0);
        std::string cerr;
        const auto q_c = tbl_c.memory_needed(req_c, make_shadow_available_memory(snap_copy), &cerr);
        check(q_c.has_value() && !q_c->candidates.empty() &&
                  q_c->candidates[0].layer_host_kv_copy_bytes_per_pos.size() == 1 &&
                  q_c->candidates[0].layer_host_kv_copy_bytes_per_pos[0] == 16.0,
              "shadow hosted-copy L2 quote carries layer_host_kv_copy_bytes_per_pos = 16.0 (" + cerr + ")");
        if (q_c && !q_c->candidates.empty()) {
          plan::BakedState bk_c = make_load_shadow_baked_state(snap_copy, req_c, *q_c, 1);
          check(!bk_c.layer_static.empty() && bk_c.layer_static[0].has_host_kv_copy &&
                    bk_c.layer_static[0].host_kv_copy_bytes_per_pos == 16.0,
                "make_load_shadow_baked_state propagates has_host_kv_copy and host_kv_copy_bytes_per_pos=16.0");
          bk_c.layer_static[0].kv_bytes_per_pos = 64.0;
          std::string eerr;
          const auto cands_c = plan::CandidateSource::enumerate(bk_c, tbl_c, &eerr);
          check(!cands_c.empty() && cands_c[0].has_host_kv_copy && !cands_c[0].layer_overlays.empty() &&
                    cands_c[0].layer_overlays[0].has_host_kv_copy &&
                    cands_c[0].layer_overlays[0].host_kv_copy_bytes_per_pos == 16.0,
                "CandidateSource propagates hosted copy existence + 16 B/pos width from L2 quote (" + eerr + ")");

          if (!cands_c.empty()) {
            interfaces::LayerWorkInput probe_in;
            probe_in.layer_index = 0;
            probe_in.placement.gpu_kv_positions = 10;
            probe_in.placement.kv_bytes_per_pos = 64.0;
            probe_in.placement.has_host_kv_copy = true;
            probe_in.placement.host_kv_copy_bytes_per_pos = 16.0;
            probe_in.shape.rows = 1;
            probe_in.shape.context_pos = 0;
            probe_in.shape.rows_per_pass = 1;
            probe_in.shape.cpu_threads = 1;
            interfaces::LayerWork probe_w;
            check(real_layer_fn(0, probe_in, probe_w, nullptr), "hosted-copy real_layer_fn probe builds");

            plan::SpeedTable sp;
            sp.version = 1;
            std::string sp_diag;
            for (const auto& st : probe_w.stages) {
              if (st.device == interfaces::WorkStage::Device::pcie_d2h) {
                plan::MeasurementSeries ds;
                ds.varies = plan::MeasurementSeries::Varies::bytes;
                ds.device = interfaces::WorkStage::Device::pcie_d2h;
                ds.host_memory_class = plan::HostMemoryClass::pinned;
                ds.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 16.0, 22.0, 22.0, 4, 16.0});
                plan::insert_measurement_series(sp, ds, &sp_diag);
              } else if (st.device == interfaces::WorkStage::Device::gpu) {
                for (int ctx : {0, 1}) {
                  plan::MeasurementSeries gs;
                  gs.varies = plan::MeasurementSeries::Varies::rows;
                  gs.precision = st.precision;
                  gs.device = interfaces::WorkStage::Device::gpu;
                  gs.kernel = st.kernel;
                  gs.dims = st.dims;
                  gs.cpu_threads = 1;
                  gs.fixed_context_pos = ctx;
                  const double ms =
                      (st.stage_id == "kv_writeback") ? (ctx == 0 ? 21.0 : 1e-6)
                      : (st.stage_id == "attn_gpu" && ctx == 1) ? 1.0
                                                                : 1e-6;
                  gs.points.push_back(plan::MeasurementSeries::Point{1, ctx, ctx, 1.0, ms, ms, 4, 1.0});
                  gs.points.push_back(plan::MeasurementSeries::Point{2, ctx, ctx, 1e18, ms, ms, 4, 1e18});
                  plan::insert_measurement_series(sp, gs, &sp_diag);
                }
              }
            }
            sp.copy_start_ms = {0.0, plan::TimeCountedBy::measurement, 4, "copy", false};
            sp.sync_ms = {0.0, plan::TimeCountedBy::measurement, 4, "sync", false};

            plan::PassPricer pricer_c(bk_c, sp, plan::BatchKind::single, real_layer_fn, 1);
            std::vector<plan::PassShape> passes2 = {{0, 1}, {1, 1}};
            const plan::PricedTime pt = pricer_c.passes_time(cands_c[0].plan, passes2, nullptr, &cands_c[0]);
            check(pt.ok && std::fabs(pt.ms - 45.0) < 1e-3,
                  "end-to-end shadow hosted-copy 2-pass pricing bills BOTH primary GPU + 16 B host copy AND waits on 22 ms host producer (ms=" +
                      std::to_string(pt.ms) + ", err=" + pt.missing + ")");
          }
        }
      }
    }
    {
#if defined(_WIN32)
      _putenv_s(env::kUseNewPlanner, "");
#else
      unsetenv(env::kUseNewPlanner);
#endif
      PlanShadow ps_off;
      ls.resident_experts = 0;
      if (ps_off.init(ls)) {
        ps_off.set_shadow_snapshot(obs_snap);
        auto b_off = ps_off.begin(&api, fake_bm, 0, 16, 1, nullptr);
        auto rec_off = ps_off.end(&api, fake_bm, b_off, 0, 16, 1, 1.0, 1, 1, 1, 16.0);
        check(!rec_off.picked_plan.attempted &&
                  plan_record_json(rec_off, false).find("\"picked_plan\"") == std::string::npos,
              "Commit 6: default OFF path leaves picked_plan unattempted and omitted from JSON");
      }
    }
  }

  return flyx::test::finish("plan_shadow_json_test");
}
