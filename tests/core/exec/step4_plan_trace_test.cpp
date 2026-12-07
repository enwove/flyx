// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Step 4 --plan-trace JSONL formatting & writer end-to-end tests (Section 8 R5).
#include "core/exec/step4_plan_trace.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "tests/common/check.h"

using namespace flyx;

namespace {

std::vector<std::string> split_lines(const std::string& text) {
  std::vector<std::string> lines;
  std::istringstream is(text);
  std::string line;
  while (std::getline(is, line)) {
    if (!line.empty()) lines.push_back(line);
  }
  return lines;
}

void assert_contains(const std::string& hay, const char* needle, const char* msg) {
  check(hay.find(needle) != std::string::npos, msg);
}

void test_disabled_trace_does_zero_work() {
  exec::PlanTraceWriter writer;
  check(!writer.enabled(), "default trace writer is disabled");
  exec::SpeedSeriesTraceRecord sr;
  sr.scope = "k_unused";
  writer.write_speed_series(sr);
  exec::UnitTraceRecord ur;
  ur.unit_id = 99;
  writer.write_unit(ur);
  exec::PricesTelemetryTraceRecord tr;
  tr.build_generation = 1;
  writer.write_prices_telemetry(tr);
  writer.write_refusal("unit", "missing_scope", "bad_scope");
  check(writer.lines_written() == 0, "disabled writer writes zero JSONL lines");
}

void test_enabled_trace_end_to_end_fake_data() {
  const std::string trace_path = "step4_plan_trace_test_out.jsonl";
  std::remove(trace_path.c_str());

  exec::PlanTraceWriter writer;
  std::string err;
  check(writer.open(trace_path, &err), "open trace file succeeds");
  check(writer.enabled(), "opened trace writer is enabled");

  {
    exec::StartupTraceRecord st;
    st.startup_measurement_ms = 1234.5;
    st.cache_hit = false;
    st.cache_key = "RTX5070Ti|591.44|build";
    st.scopes_measured = 14;
    writer.write_startup(st);
  }

  {
    exec::SpeedSeriesTraceRecord s1;
    s1.batch = plan::BatchKind::single;
    s1.scope = "gemm_bf16/gpu/bf16/t1";
    s1.axis = "rows";
    s1.bound_mode = "exact_point";
    s1.bound_ms = 0.42;
    s1.points = {{1, 0.40, 0.42, 4}, {32, 0.78, 0.81, 4}};
    writer.write_speed_series(s1);

    exec::SpeedSeriesTraceRecord s2;
    s2.batch = plan::BatchKind::fused_decode;
    s2.scope = "pcie_h2d/pinned";
    s2.axis = "bytes";
    s2.bound_mode = "two_rule_bound";
    s2.bound_ms = 1.65;
    s2.points = {{4194304.0, 0.80, 0.83, 3}, {16777216.0, 3.10, 3.30, 3}};
    writer.write_speed_series(s2);
  }

  {
    exec::PricesTelemetryTraceRecord pt;
    pt.build_generation = 3;
    pt.reason = "session_open";
    pt.merged_candidates = 24;
    pt.program_count = 6;
    pt.memory_bytes = 65536;
    pt.build_ms = 4.10;
    pt.lookup_p50_ns = 310.0;
    pt.lookup_p99_ns = 620.0;
    pt.lookup_worst_ns = 910.0;
    writer.write_prices_telemetry(pt);
  }

  plan::PlanPrices prices;
  prices.valid = true;
  prices.domain = {plan::BatchKind::single, 64, 4096};
  prices.baked.residency = {plan::LayerResidency{true, 8, 256}};
  plan::OffloadPlan chosen{4, 32, interfaces::ColdExpertPath::gpu_reads_ram,
                           interfaces::PrefillOrder::pass_by_pass, false};
  plan::MergedCandidate mc;
  mc.plan = chosen;
  mc.canonical_index = 0;
  mc.merged_from_indices = {0};
  mc.program_id = 0;
  mc.effective_w = 32;
  prices.merged_candidates.push_back(mc);
  plan::InternedProgram prog;
  prog.program_id = 0;
  prog.is_fenced_scalar = true;
  prices.programs.push_back(prog);
  writer.write_prices_built(prices, 4.10);

  plan::SplitInput si;
  plan::PickedPlan picked;
  picked.plan = &prices.merged_candidates[0].plan;
  picked.no_plan = plan::NoPlanReason::none;
  picked.optimality = plan::OptimalityStatus::certified_minimum;
  plan::PickScratch scratch;
  scratch.picked_total_ms = 12.5;
  scratch.picked_move_out_ms = 2.0;
  scratch.picked_pass_ms = 8.5;
  scratch.picked_move_back_ms = 2.0;
  writer.write_lookup(prices, plan::make_single_key(16, 512), si, picked, scratch, 0.31);

  {
    exec::UnitTraceRecord u;
    u.unit_id = 17;
    u.batch = plan::BatchKind::single;
    u.rows = 16;
    u.context_length = 512;
    u.draft_tokens = 4;
    u.hit = true;
    u.no_plan_reason = "none";
    u.optimality = "certified_minimum";
    u.lookup_ns = 310.0;
    u.steps_taken = 24;
    u.op_count = 36;
    u.pruned_count = 12;
    u.split_runs = {plan::SplitRun{512, 16, 1, 0, plan::WorkPhase::decode, false, {}}};
    u.chosen_plan = chosen;
    u.runner_up_ms = 15.0;
    u.runner_up_plan = plan::OffloadPlan{8, 16, interfaces::ColdExpertPath::cpu,
                                         interfaces::PrefillOrder::layer_by_layer, false};
    u.runner_up_reason = "higher total priced ms";
    u.priced_move_out_ms = 2.0;
    u.priced_pass_ms = 8.5;
    u.priced_move_back_ms = 2.0;
    u.priced_total_ms = 12.5;
    u.priced_noise_ms = 0.35;
    u.priced_pass_ms_list = {8.5};
    u.exposed_transfers = 2;
    u.hidden_transfers = 5;
    plan::JoinStats jn;
    jn.join_id = "dma_gpu_join";
    jn.record(4.0, 3.0);
    jn.record(3.0, 4.0);
    u.joins.push_back(jn);
    u.actual_move_out_ms = 1.95;
    u.actual_pass_ms = 8.10;
    u.actual_move_back_ms = 2.05;
    u.actual_total_ms = 12.10;
    u.residency_calls = {
        exec::ExecutorResidencyCall{4, 8ull << 20, 2, 1.95, 0},
        exec::ExecutorResidencyCall{8, 8ull << 20, 2, 2.05, 0},
    };
    u.pass_outcomes = {
        exec::ExecutorPassOutcome{512, 16, 32, interfaces::ColdExpertPath::gpu_reads_ram,
                                  interfaces::PrefillOrder::pass_by_pass, "prefill", 8.10, 8.5},
    };
    u.router_observations = {
        exec::RouterTraceEntry{0, 4, 16, 7, 22.0, 12, 32.0},
    };
    u.requests = {plan::RequestShape{512, 16, 0}};
    writer.write_unit(u);
  }

  {
    exec::UnitTraceRecord ref;
    ref.unit_id = 18;
    ref.batch = plan::BatchKind::single;
    ref.rows = 128;
    ref.context_length = 512;
    ref.hit = false;
    ref.no_plan_reason = "rows_out_of_range";
    ref.optimality = "none";
    ref.lookup_ns = 44.0;
    ref.refusal_reason = "rows_out_of_range";
    writer.write_unit(ref);
    writer.write_refusal("unit_lookup", "rows_out_of_range", "");
  }

  writer.close();
  check(writer.lines_written() == 9, "expected 9 JSONL trace lines written");

  std::ifstream in(trace_path);
  check(in.is_open(), "trace file readable after close");
  std::ostringstream buf;
  buf << in.rdbuf();
  in.close();
  const auto lines = split_lines(buf.str());
  check(lines.size() == 9, "read back 9 non-empty JSONL lines");

  assert_contains(lines[0], "\"type\":\"startup_measurement\"", "line 0 is startup_measurement");
  assert_contains(lines[1], "\"type\":\"speed_series\"", "line 1 is speed_series");
  assert_contains(lines[2], "\"bound_mode\":\"two_rule_bound\"", "line 2 has two_rule_bound");
  assert_contains(lines[3], "\"type\":\"prices_telemetry\"", "line 3 is prices_telemetry");
  assert_contains(lines[3], "\"merged_candidates\":24", "line 3 has merged_candidates");
  assert_contains(lines[3], "\"lookup_p50_ns\":310", "line 3 has lookup_p50_ns");
  assert_contains(lines[4], "\"type\":\"prices_built\"", "line 4 is prices_built");
  assert_contains(lines[5], "\"type\":\"lookup\"", "line 5 is lookup");
  assert_contains(lines[6], "\"type\":\"unit\"", "line 6 is hit unit trace");
  assert_contains(lines[6], "\"optimality\":\"certified_minimum\"", "line 6 has optimality");
  assert_contains(lines[6], "\"split_runs\":[", "line 6 has split_runs");
  assert_contains(lines[6], "\"exposed_transfers\":2", "line 6 has critical_path exposed_transfers");
  assert_contains(lines[6], "\"join_id\":\"dma_gpu_join\"", "line 6 has join stats");
  assert_contains(lines[7], "\"no_plan_reason\":\"rows_out_of_range\"", "line 7 records explicit NoPlanReason");
  assert_contains(lines[8], "\"type\":\"refusal\"", "line 8 records refusal");

  std::remove(trace_path.c_str());
}

void test_distinct_runner_up_tie_label_and_decode_reuse() {
  // 1. Distinct-passes runner_up excludes identical-pass widths on a 1-row unit and
  //    unstreamed layer_by_layer, and labels equal totals "tie decided by canonical order".
  plan::PlanPrices prices;
  prices.baked.residency = {plan::LayerResidency{true, 8, 256}};  // fully resident (no streamed layers)
  prices.baked.layer_static = {plan::LayerStatic{8, 2, 0, 0, false, false, false, std::nullopt, std::nullopt,
                                                 std::nullopt, 0.0}};
  prices.baked.split_rules.max_rows = 64;
  prices.baked.split_rules.align = 1;

  const plan::OffloadPlan p_win{8, 16, interfaces::ColdExpertPath::gpu_reads_ram,
                                interfaces::PrefillOrder::pass_by_pass, false};
  const plan::OffloadPlan p_same_width{8, 32, interfaces::ColdExpertPath::gpu_reads_ram,
                                       interfaces::PrefillOrder::pass_by_pass, false};
  const plan::OffloadPlan p_same_unstreamed_lbl{8, 16, interfaces::ColdExpertPath::gpu_reads_ram,
                                                interfaces::PrefillOrder::layer_by_layer, false};
  const plan::OffloadPlan p_distinct_tie{8, 16, interfaces::ColdExpertPath::cpu,
                                         interfaces::PrefillOrder::pass_by_pass, false};
  const plan::OffloadPlan p_unpriced{8, 16, interfaces::ColdExpertPath::gpu_and_cpu,
                                     interfaces::PrefillOrder::pass_by_pass, false};

  std::vector<plan::PickScratch::EvaluatedCandidate> evals;
  auto push_ev = [&](const plan::OffloadPlan* pl, int idx, bool ok, double ms, std::string miss = {}) {
    plan::PickScratch::EvaluatedCandidate ev;
    ev.plan = pl;
    ev.candidate_index = idx;
    ev.merged_index = -1;
    ev.ok = ok;
    ev.feasible_unpriced = !ok;
    ev.total_ms = ms;
    ev.missing = std::move(miss);
    evals.push_back(std::move(ev));
  };
  push_ev(&p_win, 0, true, 1.5);
  push_ev(&p_same_width, 1, true, 1.5);          // identical 1-row pass -> NOT distinct!
  push_ev(&p_same_unstreamed_lbl, 2, true, 1.5); // unstreamed layer_by_layer -> NOT distinct!
  push_ev(&p_distinct_tie, 3, true, 1.5);        // distinct cold_path, exact tie -> canonical tie label!
  push_ev(&p_unpriced, 4, false, 0.0, "unmeasured scope: cpu_moe_l3");

  const plan::WorkKey k1 = plan::make_single_key(1, 0);
  plan::SplitInput si;
  si.rules = prices.baked.split_rules;
  plan::CompressedSplit ws;
  const auto ru_tie = exec::select_distinct_runner_up(prices, k1, si, p_win, 1.5, ws, evals);
  check(ru_tie.found && ru_tie.plan == p_distinct_tie,
        "distinct runner_up skips identical-pass width & unstreamed layer_by_layer");
  check(ru_tie.reason == "tie decided by canonical order",
        "equal-total runner_up is labeled 'tie decided by canonical order' (got: " + ru_tie.reason + ")");

  // 2. UnitTraceRecord serializes missing scope, counts ONLY ok==true in candidates_priced,
  //    and reports per-cold-path priced/unpriced counts.
  exec::UnitTraceRecord rec;
  rec.unit_id = 42;
  rec.hit = true;
  rec.chosen_plan = p_win;
  rec.runner_up_plan = ru_tie.plan;
  rec.runner_up_ms = ru_tie.total_ms;
  rec.runner_up_reason = ru_tie.reason;
  for (const auto& ev : evals) {
    exec::CandidateTraceEntry ce;
    ce.candidate_index = ev.candidate_index;
    ce.plan = *ev.plan;
    ce.ok = ev.ok;
    ce.feasible_unpriced = ev.feasible_unpriced;
    ce.total_ms = ev.total_ms;
    ce.missing = ev.missing;
    rec.candidates.push_back(std::move(ce));
  }
  const std::string uj = exec::format_unit_trace(rec);
  assert_contains(uj, "\"candidates_evaluated\":5", "unit trace reports candidates_evaluated=5");
  assert_contains(uj, "\"candidates_priced\":4", "unit trace counts ONLY ok==true in candidates_priced=4");
  assert_contains(uj, "\"missing\":\"unmeasured scope: cpu_moe_l3\"", "unit trace emits exact missing scope");
  assert_contains(uj, "\"gpu_and_cpu\":{\"priced\":0,\"unpriced\":1}", "unit trace emits per-cold-path counts");
  assert_contains(uj, "\"why_lost\":\"tie decided by canonical order\"", "unit trace emits canonical tie label");

  // 3. Decode width reuse trace record.
  exec::DecodeReuseTraceRecord dr;
  dr.generation_id = 7;
  dr.first_lookup_unit_id = 42;
  dr.prices_generation = 1;
  dr.rows = 1;
  dr.reuse_count = 19;
  dr.chosen_plan = p_win;
  dr.priced_total_ms = 1.5;
  dr.actual_total_ms_sum = 28.5;
  dr.actual_min_ms = 1.4;
  dr.actual_max_ms = 1.6;
  const std::string dj = exec::format_decode_reuse_trace(dr);
  assert_contains(dj, "\"type\":\"decode_width_reuse\"", "decode reuse record type");
  assert_contains(dj, "\"first_lookup_unit_id\":42", "decode reuse records first lookup unit id");
  assert_contains(dj, "\"reuse_count\":19", "decode reuse records reuse_count");
}

}  // namespace

int main() {
  test_disabled_trace_does_zero_work();
  test_enabled_trace_end_to_end_fake_data();
  test_distinct_runner_up_tie_label_and_decode_reuse();
  return flyx::test::finish("step4_plan_trace_test");
}
