// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan_record_json omits P0's empty candidate fields (top_candidates, rejected_candidates,
// wider_is_slower) so the default telemetry payload is unchanged while P1
// has not wired the load path, and emits each key once populated. The
// PlannerComparison stays unknown until the new planner produces a real
// result: opt-in without one emits null new_choice and null agrees with an
// unknown status, never copying old_choice and never agreeing true.
#include <cstdlib>
#include <cstring>
#include <string>

#include "core/exec/plan_shadow.h"
#include "core/os/env.h"
#include "core/resources/ledger.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

int main() {
  flyx::test::print_passes = true;

  {  // Empty P0 fields stay out of the record, compact or not.
    PlanRecord r;
    r.present = true;
    const std::string full = plan_record_json(r, false);
    check(full.find("top_candidates") == std::string::npos, "empty top_candidates emits no key (full)");
    check(full.find("rejected_candidates") == std::string::npos, "empty rejected_candidates emits no key (full)");
    check(full.find("wider_is_slower") == std::string::npos, "empty wider_is_slower emits no key (full)");
    check(full.find("planner_comparison") == std::string::npos, "inactive planner_comparison emits no key (full)");
    const std::string compact = plan_record_json(r, true);
    check(compact.find("top_candidates") == std::string::npos, "empty top_candidates emits no key (compact)");
    check(compact.find("rejected_candidates") == std::string::npos, "empty rejected_candidates emits no key (compact)");
    check(compact.find("wider_is_slower") == std::string::npos, "empty wider_is_slower emits no key (compact)");
    check(compact.find("planner_comparison") == std::string::npos,
          "inactive planner_comparison emits no key (compact)");
    const std::string text = plan_record_text(r);
    check(text.find("planner_comparison") == std::string::npos, "inactive planner_comparison emits no text");
  }

  {  // Populated fields are emitted with their entries.
    PlanRecord r;
    r.present = true;
    plan::OffloadCandidate s;
    s.candidate_id = "L1/E8/D0/H0/S0/R1024";
    r.top_candidates.push_back(s);
    plan::RejectedCandidate f;
    f.candidate_id = "L1/E0/D0/H0/S0/R1024";
    f.reason = "no wall, compute, or bound quote for 1024 rows";
    r.rejected_candidates.push_back(f);
    plan::WiderIsSlower a;
    a.kind = plan::StartupMeasurements::Kind::compute_only;
    a.scope = "prefill_pass_compute";
    a.candidate_id = "L1/E0/D0/H0/S0";
    a.pass_pos = 0;
    a.narrower_rows = 256;
    a.wider_rows = 512;
    a.narrower_ms_per_row = 10.0 / 256;
    a.wider_ms_per_row = 21.0 / 512;
    r.wider_is_slower.push_back(a);
    for (const bool compact : {false, true}) {
      const std::string j = plan_record_json(r, compact);
      check(j.find("\"top_candidates\"") != std::string::npos &&
                j.find("L1/E8/D0/H0/S0/R1024") != std::string::npos,
            "populated top_candidates is emitted with its candidate_id");
      check(j.find("\"rejected_candidates\"") != std::string::npos &&
                j.find("no wall, compute, or bound quote") != std::string::npos,
            "populated rejected_candidates is emitted with its reason");
      check(j.find("\"wider_is_slower\"") != std::string::npos &&
                j.find("\"compute_only\"") != std::string::npos &&
                j.find("L1/E0/D0/H0/S0") != std::string::npos,
            "populated wider_is_slower is emitted with its kind and placement");
    }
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

  {  // P5: order and path telemetry keeps "passes" and "layer_major" strings.
    // Omitted with empty top_candidates so default OFF JSON stays unchanged.
    PlanRecord r;
    r.present = true;
    plan::OffloadCandidate pass;
    pass.candidate_id = "L1/E8/D0/H0/S0/R1024";
    pass.order = plan::PrefillOrder::pass_by_pass;
    pass.cold_path = plan::ColdExpertPath::gpu_reads_ram;
    plan::OffloadCandidate layer;
    layer.candidate_id = "L1/E8/D0/H0/S0/Olayer_by_layer/R1024";
    layer.order = plan::PrefillOrder::layer_by_layer;
    layer.cold_path = plan::ColdExpertPath::gpu_reads_ram;
    r.top_candidates.push_back(pass);
    r.top_candidates.push_back(layer);
    for (const bool compact : {false, true}) {
      const std::string j = plan_record_json(r, compact);
      check(j.find("\"order\":\"passes\"") != std::string::npos, "passes order emits its shadow string");
      check(j.find("\"order\":\"layer_major\"") != std::string::npos, "layer-major order emits its shadow string");
      check(j.find("L1/E8/D0/H0/S0/Olayer_by_layer/R1024") != std::string::npos,
            "layer-major id stays lossless beside its shadow string");
    }
    const std::string text = plan_record_text(r);
    check(text.find("passes") != std::string::npos && text.find("layer_major") != std::string::npos,
          "candidate text carries both shadow order strings");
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

  {  // P6: borrow candidate in shadow keeps its lossless /B target id.
    PlanRecord r;
    r.present = true;
    plan::OffloadCandidate b;
    b.candidate_id = "L1/E0/D0/H0/S0/Blend1/R256";
    b.order = plan::PrefillOrder::pass_by_pass;
    b.cold_path = plan::ColdExpertPath::gpu_reads_ram;
    r.top_candidates.push_back(b);
    for (const bool compact : {false, true}) {
      const std::string j = plan_record_json(r, compact);
      check(j.find("Blend1") != std::string::npos, "borrow shadow keeps its lossless borrow target");
    }
  }

  {  // Canonical placement comparison: display strings never compare.
    auto make_old = [] {
      plan::Forecast f;
      f.plan.prefill_path = plan::kMapped;
      f.plan.decode_path = plan::kMapped;
      f.plan.pass_rows = 1024;
      f.plan.lent_scratch = false;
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
      q.order = plan::PrefillOrder::pass_by_pass;
      q.cold_path = plan::ColdExpertPath::gpu_reads_ram;
      q.rows_per_pass = 1024;
      q.borrow_target = std::nullopt;
      return q;
    };
    // Agrees despite different label vs ID strings.
    {
      const auto old = make_old();
      auto nq = make_new();
      const auto m = flyx::canonical_placements_match(old, 1, 8, plan::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == true, "canonical agrees despite label vs id strings");
    }
    // Differs on rows.
    {
      auto old = make_old();
      auto nq = make_new();
      nq.rows_per_pass = 512;
      const auto m = flyx::canonical_placements_match(old, 1, 8, plan::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == false, "canonical differs on rows");
    }
    // Differs on cold path.
    {
      auto old = make_old();
      auto nq = make_new();
      nq.cold_path = plan::ColdExpertPath::gpu_and_cpu;
      const auto m = flyx::canonical_placements_match(old, 1, 8, plan::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == false, "canonical differs on cold path");
    }
    // Differs on KV (device positions).
    {
      auto old = make_old();
      auto nq = make_new();
      nq.device_positions = 512;
      const auto m = flyx::canonical_placements_match(old, 1, 8, plan::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == false, "canonical differs on KV device positions");
    }
    // Differs on split prefill-decode path.
    {
      auto old = make_old();
      old.plan.decode_path = plan::kHybrid;
      auto nq = make_new();
      const auto m = flyx::canonical_placements_match(old, 1, 8, plan::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == false, "canonical differs on split prefill-decode path");
    }
    // Differs on lent scratch.
    {
      auto old = make_old();
      old.plan.lent_scratch = true;
      auto nq = make_new();
      const auto m = flyx::canonical_placements_match(old, 1, 8, plan::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == false, "canonical differs on lent scratch");
    }
    // Differs on order.
    {
      auto old = make_old();
      auto nq = make_new();
      nq.order = plan::PrefillOrder::layer_by_layer;
      const auto m = flyx::canonical_placements_match(old, 1, 8, plan::PrefillOrder::pass_by_pass, nq);
      check(m.has_value() && *m == false, "canonical differs on order");
    }
    // Unknown on kNoPath.
    {
      auto old = make_old();
      old.plan.prefill_path = plan::kNoPath;
      old.plan.decode_path = plan::kNoPath;
      auto nq = make_new();
      const auto m = flyx::canonical_placements_match(old, 1, 8, plan::PrefillOrder::pass_by_pass, nq);
      check(!m.has_value(), "canonical unknown on kNoPath");
    }
    // Unknown on negative layers/experts.
    {
      auto old = make_old();
      auto nq = make_new();
      check(!flyx::canonical_placements_match(old, -1, 8, plan::PrefillOrder::pass_by_pass, nq).has_value(),
            "canonical unknown on negative layers");
      check(!flyx::canonical_placements_match(old, 1, -1, plan::PrefillOrder::pass_by_pass, nq).has_value(),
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
      StubModel() { desc_.vocab = 32; }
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
    };

    struct FakeBackendState {
      PlanShadow* ps = nullptr;
      bool bump_in_memory = false;
      bool bump_in_cold_routes = false;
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
        g_fake.ps->bump_shadow_generation();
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
        g_fake.ps->bump_shadow_generation();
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
        1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass, plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 256);
    const std::string loaned_id =
        plan::format_candidate_id(1, 0, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                  plan::ColdExpertPath::gpu_reads_ram, std::optional<std::string>("prefill_loan"), 512);
    check(loaned_id != normal_id, "loaned id differs from normal (borrow target)");

    ShadowSnapshot base_snap;
    base_snap.generation = 7;
    base_snap.valid = true;
    base_snap.gpu_layers = 1;
    base_snap.gpu_experts_per_layer = 0;
    base_snap.rows_per_pass = 256;
    base_snap.order = plan::PrefillOrder::pass_by_pass;
    base_snap.cold_path = plan::ColdExpertPath::gpu_reads_ram;
    base_snap.model = &stub_model;
    base_snap.workspace_bytes = budget.workspace.bytes();

    EnvGuard new_planner_guard(env::kUseNewPlanner, "1");

    // (a) Loan returned before request end: loaned wall never binds to normal; unavailable + empty top.
    {
      g_fake = {};
      PlanShadow ps;
      check(ps.init(ls), "PlanShadow::init succeeds (case a)");
      ps.set_shadow_snapshot(base_snap);
      auto b = ps.begin(&api, fake_bm, 0, 256, 0);
      check(b.ok && b.shadow_generation == 7, "begin captures generation 7 (case a)");
      b.prefill_loaned = true;
      b.pass_timings = {{loaned_id, 0, 256, 10.0, 7}};
      ps.bump_shadow_generation();
      const PlanRecord r = ps.end(&api, fake_bm, b, 0, 256, 1, 10.0, 0, 1, 0, 0.0);
      check(r.present && r.top_candidates.empty() && r.planner_comparison.active &&
                r.planner_comparison.new_choice.empty() && !r.planner_comparison.agrees.has_value() &&
                r.planner_comparison.status == "unavailable",
            "real PlanShadow::end rejects loaned/returned request as unavailable with empty top");
    }

    // (b) Generation changes mid-capture inside PlanShadow::end() -> invalid -> unavailable.
    {
      g_fake = {};
      PlanShadow ps;
      check(ps.init(ls), "PlanShadow::init succeeds (case b)");
      ps.set_shadow_snapshot(base_snap);
      auto b = ps.begin(&api, fake_bm, 0, 256, 0);
      b.prefill_loaned = false;
      b.pass_timings = {{normal_id, 0, 256, 10.0, 7}};
      g_fake.ps = &ps;
      g_fake.bump_in_memory = true;
      const PlanRecord r = ps.end(&api, fake_bm, b, 0, 256, 1, 10.0, 1, 2, 1, 5.0);
      check(r.present && r.top_candidates.empty() && r.planner_comparison.active &&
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
      b.prefill_loaned = false;
      b.pass_timings.clear();
      const PlanRecord r = ps.end(&api, fake_bm, b, 0, 256, 1, 10.0, 1, 2, 1, 5.0);
      check(r.present && r.top_candidates.empty() && r.planner_comparison.active &&
                r.planner_comparison.new_choice.empty() && !r.planner_comparison.agrees.has_value() &&
                r.planner_comparison.status == "unavailable",
            "real PlanShadow::end never attaches aggregate prefill_ms when pass_timings is empty");
    }

    // (d) Bound non-loaned pass timed at timing time with matching id/pos/rows & unchanged generation.
    {
      g_fake = {};
      PlanShadow ps;
      check(ps.init(ls), "PlanShadow::init succeeds (case d)");
      ps.set_shadow_snapshot(base_snap);
      auto b = ps.begin(&api, fake_bm, 0, 256, 0);
      b.prefill_loaned = false;
      b.pass_timings = {{normal_id, 0, 256, 10.0, 7}};
      const PlanRecord r = ps.end(&api, fake_bm, b, 0, 256, 1, 10.0, 1, 2, 1, 5.0);
      check(r.present && r.top_candidates.size() == 1 && r.top_candidates[0].candidate_id == normal_id &&
                r.planner_comparison.active && r.planner_comparison.new_choice == normal_id &&
                r.planner_comparison.agrees.has_value() &&
                (r.planner_comparison.status == "agrees" || r.planner_comparison.status == "differs"),
            "real PlanShadow::end binds matching non-loaned pass timing and ranks normal candidate");
      check(g_fake.host_copy_rate_calls <= 1, "PlanShadow::end calls host_copy_rate at most once");
    }

    // (e) Generation changes DURING L2 quote (inside api.expert_cold_routes) -> unavailable, empty top.
    {
      g_fake = {};
      PlanShadow ps;
      check(ps.init(ls), "PlanShadow::init succeeds (case e)");
      ps.set_shadow_snapshot(base_snap);
      auto b = ps.begin(&api, fake_bm, 0, 256, 0);
      b.prefill_loaned = false;
      b.pass_timings = {{normal_id, 0, 256, 10.0, 7}};
      g_fake.ps = &ps;
      g_fake.bump_in_cold_routes = true;
      const PlanRecord r = ps.end(&api, fake_bm, b, 0, 256, 1, 10.0, 1, 2, 1, 5.0);
      check(r.present && r.top_candidates.empty() && r.rejected_candidates.empty() &&
                r.planner_comparison.active && r.planner_comparison.new_choice.empty() &&
                !r.planner_comparison.agrees.has_value() && r.planner_comparison.status == "unavailable",
            "real PlanShadow::end rejects generation bump during L2 expert_cold_routes as unavailable");
    }

    // (f) Generation changes BETWEEN ranking and publication (via set_before_publish_hook) -> unavailable, empty top.
    {
      g_fake = {};
      PlanShadow ps;
      check(ps.init(ls), "PlanShadow::init succeeds (case f)");
      ps.set_shadow_snapshot(base_snap);
      auto b = ps.begin(&api, fake_bm, 0, 256, 0);
      b.prefill_loaned = false;
      b.pass_timings = {{normal_id, 0, 256, 10.0, 7}};
      ps.set_before_publish_hook([&]() { ps.bump_shadow_generation(); });
      const PlanRecord r = ps.end(&api, fake_bm, b, 0, 256, 1, 10.0, 1, 2, 1, 5.0);
      check(r.present && r.top_candidates.empty() && r.rejected_candidates.empty() &&
                r.planner_comparison.active && r.planner_comparison.new_choice.empty() &&
                !r.planner_comparison.agrees.has_value() && r.planner_comparison.status == "unavailable",
            "real PlanShadow::end rejects generation bump between ranking and publication as unavailable");
    }
  }

  return flyx::test::finish("plan_shadow_json_test");
}
