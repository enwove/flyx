// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Step 4 plan_runtime tests (C3a): LoweredPlanCache, AdmissionKvLedger,
// PlanTableManager debounced background rebuild + atomic swap, DefaultPlanExecutor.
#include "core/exec/plan_runtime.h"

#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

#include "core/plan/plan_prices.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

plan::SpeedTable make_pcie_speed() {
  plan::SpeedTable s;
  s.version = 1;
  plan::MeasurementSeries pcie;
  pcie.varies = plan::MeasurementSeries::Varies::bytes;
  pcie.batch = plan::BatchKind::single;
  pcie.device = interfaces::WorkStage::Device::pcie_h2d;
  pcie.host_memory_class = plan::HostMemoryClass::pinned;
  for (double b : {1e5, 1e6, 1e8}) {
    plan::MeasurementSeries::Point p;
    p.bytes = b;
    p.work = b;
    p.min_ms = 0.02 + b / 2e7;
    p.max_ms = 0.025 + b / 2e7;
    p.sample_count = 4;
    pcie.points.push_back(p);
  }
  std::string diag;
  check(plan::insert_measurement_series(s, pcie, &diag), "pcie series inserts");
  return s;
}

void test_lowered_plan_cache() {
  int lower_calls = 0;
  int free_calls = 0;
  std::vector<int> dummy_plans(16, 0);
  {
    exec::LoweredPlanCache cache(
        [&](const plan::OffloadPlan&, std::string*) -> flyx_plan* {
          ++lower_calls;
          return reinterpret_cast<flyx_plan*>(&dummy_plans[size_t(lower_calls)]);
        },
        [&](flyx_plan*) { ++free_calls; });

    const plan::OffloadPlan p1{4, 1, interfaces::ColdExpertPath::gpu_reads_ram,
                               interfaces::PrefillOrder::pass_by_pass, false};
    const plan::OffloadPlan p2{2, 64, interfaces::ColdExpertPath::gpu_reads_ram,
                               interfaces::PrefillOrder::pass_by_pass, true};

    flyx_plan* a = cache.get_or_lower(p1);
    flyx_plan* b = cache.get_or_lower(p1);  // steady decode hit
    flyx_plan* c = cache.get_or_lower(p2);
    check(a != nullptr && a == b, "steady decode reuses cached lowered flyx_plan*");
    check(c != nullptr && c != a, "distinct OffloadPlan lowers a distinct flyx_plan*");
    check(lower_calls == 2 && cache.hits() == 1 && cache.misses() == 2 && cache.size() == 2,
          "cache hit/miss counts exact");
  }
  check(free_calls == 2, "destructor frees every lowered plan cleanly");
}

void test_admission_kv_ledger_and_per_token_invariance() {
  const auto speed = make_pcie_speed();
  exec::AdmissionKvLedger ledger;
  plan::ResidencyPolicyRequest req;
  req.kv_chunk_positions = 64;
  req.free_vram_bytes = 256ull << 20;
  req.decode_workspace_bytes = 32ull << 20;
  req.fixed_state_bytes = 8ull << 20;
  req.base_residency = {plan::LayerResidency{true, 4, 0}};
  plan::ResidencyLayerSpec spec;
  spec.experts = 4;
  spec.top_k = 1;
  spec.one_expert_bytes = 16ull << 20;
  spec.kv_bytes_per_pos = 256ull << 10;
  req.layers = {spec};

  const uint64_t v0 = ledger.memory_table_version();
  plan::ResidencyPolicyReport rep;
  check(ledger.open_session(1, 256, req, speed, &rep), "open_session reserves committed context KV");
  const uint64_t v1 = ledger.memory_table_version();
  check(v1 == v0 + 1 && ledger.open_session_count() == 1, "open_session bumps MemoryTable version");
  check(ledger.total_reserved_vram_bytes() > 0, "reserved VRAM includes committed context KV");

  // Per-token growth MUST NOT bump MemoryTable version or change session_kv_layouts.
  const auto layouts_before = ledger.session_kv_layouts();
  for (int tok = 1; tok <= 128; ++tok) {
    ledger.note_token_progress(1, tok);
  }
  check(ledger.memory_table_version() == v1 && ledger.session_kv_layouts() == layouts_before,
        "per-token growth never bumps MemoryTable version or layouts");

  // resplit v1 is a no-op.
  const auto rs = ledger.try_resplit(1, 512ull << 20, 512ull << 20, 128, speed);
  check(!rs.moved && rs.reason == "v1_noop_admission_only", "admission resplit v1 is a no-op");

  check(ledger.close_session(1), "close_session releases reservation");
  check(ledger.memory_table_version() == v1 + 1 && ledger.open_session_count() == 0,
        "close_session bumps MemoryTable version");
}

void test_background_rebuild_and_atomic_swap() {
  exec::PlanPricesManager mgr;
  std::atomic<int> builds{0};

  auto make_dummy_prices = [&](const plan::BakedState& baked, const std::string& reason) {
    auto p = std::make_shared<plan::PlanPrices>();
    p->valid = true;
    p->domain = plan::PlanDomain{plan::BatchKind::single, 128, 128};
    p->baked = baked;
    p->reason = reason;
    plan::OffloadPlan pl{baked.residency.empty() ? 0 : baked.residency[0].resident_experts, 8,
                         interfaces::ColdExpertPath::gpu_reads_ram,
                         interfaces::PrefillOrder::pass_by_pass, false};
    plan::MergedCandidate mc;
    mc.plan = pl;
    mc.canonical_index = 0;
    mc.merged_from_indices = {0};
    mc.program_id = 0;
    mc.effective_w = 8;
    mc.move.ok = true;
    mc.move.proven = true;
    p->merged_candidates.push_back(mc);
    p->distinct_widths = {8};
    plan::InternedProgram prog;
    prog.program_id = 0;
    prog.is_fenced_scalar = true;
    plan::CertifiedAffinePiece pc;
    pc.p_lo = 0;
    pc.p_hi = 127;
    pc.ok = true;
    pc.proven = true;
    pc.intercept = 10.0;
    pc.min_ms = 10.0;
    plan::CompiledWidthProfile hp;
    hp.width = 1;
    hp.max_p = 127;
    hp.form = plan::RunForm::certified_affine;
    hp.pieces.push_back(pc);
    hp.min_pass_ms = 10.0;
    hp.valid = true;
    prog.hot_decode_profiles[1] = hp;
    p->programs.push_back(std::move(prog));
    plan::SpeedTable empty_speed;
    p->lookup_pricer.emplace(p->baked, empty_speed, plan::BatchKind::single,
                             plan::LayerWorkFn([](int, const interfaces::LayerWorkInput&) {
                               return std::nullopt;
                             }));
    p->lookup_moves.emplace(p->lookup_pricer->time_source());
    p->lookup_chooser = plan::choose;
    return p;
  };

  mgr.start(
      [&](const plan::BakedState& baked, const plan::SpeedTable&, const std::string& reason) {
        ++builds;
        exec::PlanPricesManager::BuildResult r;
        r.ok = true;
        r.single = make_dummy_prices(baked, reason);
        r.fused = make_dummy_prices(baked, reason);
        r.build_ms = 0.5;
        return r;
      },
      /*debounce_ms=*/15);

  plan::BakedState b1;
  b1.residency = {plan::LayerResidency{true, 8, 256}};
  b1.memory_table_version = 1;
  b1.speed_table_version = 1;
  plan::SpeedTable speed;

  check(mgr.rebuild_now(b1, speed, "initial"), "initial synchronous rebuild succeeds");
  plan::PickScratch scratch;
  const auto u1 = mgr.lookup_unit(plan::make_single_key(1, 0), scratch);
  check(u1.picked.no_plan == plan::NoPlanReason::none && u1.picked.plan != nullptr &&
            u1.picked.plan->experts_per_layer == 8,
        "lookup_unit returns R0=8 plan via PickScratch");

  // Explicit NoPlanReason refusals (zero clamping, zero fallback):
  const auto u_rows = mgr.lookup_unit(plan::make_single_key(512, 0), scratch);
  check(u_rows.picked.plan == nullptr && u_rows.picked.no_plan == plan::NoPlanReason::rows_out_of_range,
        "out-of-range rows returns explicit NoPlanReason::rows_out_of_range");
  const auto u_ctx = mgr.lookup_unit(plan::make_single_key(1, 512), scratch);
  check(u_ctx.picked.plan == nullptr && u_ctx.picked.no_plan == plan::NoPlanReason::context_out_of_range,
        "out-of-range context returns explicit NoPlanReason::context_out_of_range");

  // Burst 3 rapid changes: debounce should coalesce and swap atomically without blocking lookups.
  for (int v = 2; v <= 4; ++v) {
    plan::BakedState bn = b1;
    bn.residency[0].resident_experts = v;
    bn.memory_table_version = uint64_t(v);
    mgr.notify_state_changed(bn, speed, "session_open");
  }

  for (int i = 0; i < 200; ++i) {
    auto snap = mgr.snapshot();
    if (snap && snap->build_generation >= 2 && snap->single &&
        snap->single->baked.memory_table_version == 4) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const auto snap = mgr.snapshot();
  check(snap && snap->single && snap->single->baked.memory_table_version == 4,
        "debounced background rebuild swapped latest BakedState atomically");
  const auto metrics = mgr.metrics();
  check(metrics.build_count == 2, "burst of 3 rapid updates coalesced into 1 background rebuild");
  check(metrics.last_build_ms > 0.0, "build time recorded");
  check(metrics.merged_candidates >= 1 && metrics.program_count >= 1 && metrics.memory_bytes > 0,
        "prices build telemetry records merged_candidates, program_count, memory_bytes");
  check(metrics.lookup_p99_ns >= metrics.lookup_p50_ns && metrics.lookup_worst_ns >= metrics.lookup_p99_ns,
        "lookup p50/p99/worst recorded");
  mgr.stop();
}

void test_plan_executor_seam() {
  int dummy_plan = 42;
  exec::LoweredPlanCache cache(
      [&](const plan::OffloadPlan&, std::string*) { return reinterpret_cast<flyx_plan*>(&dummy_plan); },
      [](flyx_plan*) {});

  std::vector<int> residency_seq;
  std::vector<std::string> quote_seq;
  exec::ExecutorBackendOps ops;
  ops.now_ms = []() { return 1.0; };
  ops.apply_move_out = [&](const plan::OffloadPlan& target, int /*r0_experts*/, uint64_t return_fence) {
    residency_seq.push_back(target.experts_per_layer);
    quote_seq.push_back("l2-quote-out");
    exec::ExecutorMoveOutcome mv;
    mv.valid = true;
    mv.status = plan::ApplyStatus::applied;
    mv.quote_id = "l2-quote-out";
    mv.candidate_id = "cand-out";
    mv.quote_version = 1;
    mv.return_fence_bytes = return_fence;
    mv.moved_bytes = 8ull << 20;
    mv.moved_pages = 2;
    mv.ms = 12.0;
    return mv;
  };
  ops.settle_move_back = [&](int r0_experts, const std::string& out_qid) {
    check(out_qid == "l2-quote-out", "settle_move_back receives out_quote_id");
    residency_seq.push_back(r0_experts);
    quote_seq.push_back("l2-quote-back");
    exec::ExecutorMoveOutcome mv;
    mv.valid = true;
    mv.status = plan::ApplyStatus::applied;
    mv.quote_id = "l2-quote-back";
    mv.candidate_id = "cand-r0";
    mv.quote_version = 2;
    mv.moved_bytes = 8ull << 20;
    mv.moved_pages = 2;
    mv.ms = 12.0;
    return mv;
  };
  ops.run_pass = [&](flyx_plan*, const exec::ExecutorPassRequest& pass, double* ms_out,
                     std::vector<exec::RouterRowCounts>* router_out, std::string* call_name) {
    *ms_out = 5.0;
    *call_name = "prefill";
    router_out->push_back(exec::RouterRowCounts{0, 2, 8, 2, pass.rows, 3, double(pass.rows)});
    return 0;
  };

  exec::DefaultPlanExecutor executor(ops);
  check(std::string(executor.implementation_name()) == "cached_plan_with_residency_roundtrip",
        "PlanExecutor seam reports implementation_name");
  exec::LiveMeasurementSink sink;

  exec::ExecutorUnitRequest req;
  req.r0_experts = 8;
  req.return_fence_bytes = 8ull << 20;
  req.plan = plan::OffloadPlan{2, 32, interfaces::ColdExpertPath::gpu_reads_ram,
                               interfaces::PrefillOrder::pass_by_pass, false};
  req.passes = {exec::ExecutorPassRequest{0, 32, 32, interfaces::ColdExpertPath::gpu_reads_ram,
                                          interfaces::PrefillOrder::pass_by_pass, 4.5}};

  const auto res = executor.run(req, cache, &sink);
  check(res.ok && !res.needs_rebuild, "executor completes L2-quoted residency round trip");
  check(res.residency_calls.size() == 2 && residency_seq == std::vector<int>({2, 8}) &&
            quote_seq == std::vector<std::string>({"l2-quote-out", "l2-quote-back"}),
        "executor shrinks and returns to R0 carrying L2 quotes");
  check(res.pass_outcomes.size() == 1 && res.pass_outcomes[0].actual_ms == 5.0, "executor records pass outcome");
  check(res.router_counts.size() == 1, "executor records router counts");

  // Missing L2 quote / callback must refuse cleanly without executing passes.
  exec::ExecutorBackendOps no_quote_ops = ops;
  no_quote_ops.apply_move_out = [](const plan::OffloadPlan&, int, uint64_t) {
    exec::ExecutorMoveOutcome mv;
    mv.valid = false;
    mv.status = plan::ApplyStatus::rejected;
    mv.reason = "unquoted move refused";
    return mv;
  };
  exec::DefaultPlanExecutor no_quote_exec(no_quote_ops);
  const auto refused = no_quote_exec.run(req, cache, &sink);
  check(!refused.ok && refused.needs_rebuild && refused.pass_outcomes.empty() &&
            refused.refusal_reason.find("unquoted move refused") != std::string::npos,
        "executor refuses unquoted residency move without running passes");

  plan::SpeedTable speed;
  plan::ExpertTouchSource touch;
  touch.set_layer(0, 8, 2);
  const size_t flushed = sink.flush_into(speed, &touch, nullptr, nullptr);
  check(flushed == 3, "executor fed move-out, router counts, and move-back into MeasurementSink");
}

}  // namespace

int main() {
  test_lowered_plan_cache();
  test_admission_kv_ledger_and_per_token_invariance();
  test_background_rebuild_and_atomic_swap();
  test_plan_executor_seam();
  return flyx::test::finish("plan_runtime_test");
}
