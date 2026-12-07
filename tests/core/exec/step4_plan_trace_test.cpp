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
  exec::LoadCapabilityTraceRecord lcr;
  lcr.layer_by_layer_offered = false;
  lcr.layer_by_layer_not_offered_reason = "deferred";
  lcr.opened_cold_path_source = "pick";
  writer.write_load_capability(lcr);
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
  plan::OffloadPlan chosen = plan::make_uniform_plan(
      1, true, 4, 32, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass, false);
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
  const plan::SessionKv kv[] = {{7, 512}};
  writer.write_lookup(prices, plan::make_single_key(16, 7), si, picked, scratch, 0.31, {kv});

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
    u.runner_up_plan = plan::make_uniform_plan(1, true, 8, 16, interfaces::ColdExpertPath::cpu,
                                               interfaces::PrefillOrder::layer_by_layer, false);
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
    u.requests = {{512, 16, 0}};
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

  const plan::OffloadPlan p_win = plan::make_uniform_plan(
      1, true, 8, 16, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass, false);
  const plan::OffloadPlan p_same_width = plan::make_uniform_plan(
      1, true, 8, 32, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass, false);
  const plan::OffloadPlan p_same_unstreamed_lbl = plan::make_uniform_plan(
      1, true, 8, 16, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::layer_by_layer, false);
  const plan::OffloadPlan p_distinct_tie = plan::make_uniform_plan(
      1, true, 8, 16, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::pass_by_pass, false);
  const plan::OffloadPlan p_unpriced = plan::make_uniform_plan(
      1, true, 8, 16, interfaces::ColdExpertPath::gpu_and_cpu, interfaces::PrefillOrder::pass_by_pass, false);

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

  const plan::WorkKey k1 = plan::make_single_key(1);
  plan::SplitInput si;
  si.rules = prices.baked.split_rules;
  plan::CompressedSplit ws;
  const auto ru_tie = exec::select_distinct_runner_up(prices, k1, si, p_win, 1.5, ws, evals);
  check(ru_tie.found && ru_tie.plan == p_distinct_tie,
        "distinct runner_up skips identical-pass width & unstreamed layer_by_layer");
  check(ru_tie.reason == "tie decided by canonical order",
        "equal-total runner_up is labeled 'tie decided by canonical order' (got: " + ru_tie.reason + ")");

  // 2. UnitTraceRecord serializes missing scope, counts ONLY ok==true in candidates_priced,
  //    separates priced/unpriced/pruned per cold path, and falls back if an unpriced missing reason was empty.
  const plan::OffloadPlan p_pruned = plan::make_uniform_plan(
      1, true, 4, 16, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass, false);
  const plan::OffloadPlan p_unpriced_empty = plan::make_uniform_plan(
      1, true, 2, 16, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::pass_by_pass, false);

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
  {
    exec::CandidateTraceEntry pruned_ce;
    pruned_ce.candidate_index = 5;
    pruned_ce.plan = p_pruned;
    pruned_ce.ok = false;
    pruned_ce.pruned = true;
    pruned_ce.lower_bound_ms = 3.0;
    rec.candidates.push_back(std::move(pruned_ce));

    exec::CandidateTraceEntry empty_miss_ce;
    empty_miss_ce.candidate_index = 6;
    empty_miss_ce.plan = p_unpriced_empty;
    empty_miss_ce.ok = false;
    empty_miss_ce.feasible_unpriced = true;
    rec.candidates.push_back(std::move(empty_miss_ce));
  }
  const std::string uj = exec::format_unit_trace(rec);
  assert_contains(uj, "\"candidates_evaluated\":7", "unit trace reports candidates_evaluated=7");
  assert_contains(uj, "\"candidates_priced\":4", "unit trace counts ONLY ok==true in candidates_priced=4");
  assert_contains(uj, "\"missing\":\"unmeasured scope: cpu_moe_l3\"", "unit trace emits exact missing scope");
  assert_contains(uj, "\"missing\":\"unmeasured scope\"", "unit trace never leaves unpriced candidate silent");
  assert_contains(uj, "\"gpu_reads_ram\":{\"priced\":3,\"unpriced\":0,\"pruned\":1}",
                  "gpu_reads_ram separates priced=3 and pruned=1");
  assert_contains(uj, "\"gpu_and_cpu\":{\"priced\":0,\"unpriced\":1,\"pruned\":0}",
                  "gpu_and_cpu emits priced=0 unpriced=1 pruned=0");
  assert_contains(uj, "\"cpu\":{\"priced\":1,\"unpriced\":1,\"pruned\":0}",
                  "cpu emits priced=1 unpriced=1 pruned=0");
  assert_contains(uj, "\"why_lost\":\"tie decided by canonical order\"", "unit trace emits canonical tie label");

  // 2b. Multi-pass streamed unit: layer_by_layer IS distinct from pass_by_pass and strictly higher ms gets
  //     "higher total priced ms"; no-distinct-candidate unit gets "no distinct priceable runner-up".
  {
    plan::PlanPrices streamed_prices;
    streamed_prices.baked.residency = {plan::LayerResidency{false, 4, 256}};  // streamed dense layer
    streamed_prices.baked.layer_static = {plan::LayerStatic{8, 2, 0, 0, false, false, false, std::nullopt,
                                                            std::nullopt, std::nullopt, 0.0}};
    streamed_prices.baked.split_rules.max_rows = 64;
    streamed_prices.baked.split_rules.align = 1;
    const plan::OffloadPlan p_lbl_higher = plan::make_uniform_plan(
        1, false, 8, 16, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::layer_by_layer, false);
    std::vector<plan::PickScratch::EvaluatedCandidate> mp_evals;
    auto push_mp = [&](const plan::OffloadPlan* pl, int idx, double ms) {
      plan::PickScratch::EvaluatedCandidate ev;
      ev.plan = pl;
      ev.candidate_index = idx;
      ev.ok = true;
      ev.total_ms = ms;
      mp_evals.push_back(ev);
    };
    push_mp(&p_win, 0, 2.0);
    push_mp(&p_lbl_higher, 1, 2.5);
    const plan::WorkKey k32 = plan::make_single_key(32);
    plan::CompressedSplit ws32;
    const auto ru_mp = exec::select_distinct_runner_up(streamed_prices, k32, si, p_win, 2.0, ws32, mp_evals);
    check(ru_mp.found && ru_mp.plan == p_lbl_higher && ru_mp.reason == "higher total priced ms",
          "multi-pass streamed layer_by_layer is distinct with 'higher total priced ms'");

    std::vector<plan::PickScratch::EvaluatedCandidate> no_ru_evals;
    push_mp(&p_win, 0, 1.5);
    push_mp(&p_same_width, 1, 1.5);
    const auto ru_none = exec::select_distinct_runner_up(prices, k1, si, p_win, 1.5, ws, no_ru_evals);
    check(!ru_none.found && ru_none.reason == "no distinct priceable runner-up",
          "no distinct runner-up returns expected reason");
  }

  // 3. Decode width reuse trace record (format + writer append mode).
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
  assert_contains(dj, "\"generation_id\":7", "decode reuse records generation_id");
  assert_contains(dj, "\"first_lookup_unit_id\":42", "decode reuse records first lookup unit id");
  assert_contains(dj, "\"rows\":1", "decode reuse records rows");
  assert_contains(dj, "\"reuse_count\":19", "decode reuse records reuse_count");

  const std::string reuse_path = "step4_decode_reuse_test_out.jsonl";
  std::remove(reuse_path.c_str());
  {
    exec::PlanTraceWriter w1;
    std::string werr;
    check(w1.open(reuse_path, &werr, false), "open reuse trace");
    w1.write_decode_reuse(dr);
    w1.close();
    exec::PlanTraceWriter w2;
    check(w2.open(reuse_path, &werr, true), "reopen reuse trace in append mode");
    w2.write_raw_line("{\"type\":\"marker\"}\n");
    w2.close();
  }
  {
    std::ifstream rin(reuse_path);
    std::ostringstream rbuf;
    rbuf << rin.rdbuf();
    const auto rlines = split_lines(rbuf.str());
    check(rlines.size() == 2, "append mode preserved decode_width_reuse + marker line");
    assert_contains(rlines[0], "\"type\":\"decode_width_reuse\"", "written line 0 is decode_width_reuse");
    assert_contains(rlines[1], "\"type\":\"marker\"", "written line 1 is marker");
  }
  std::remove(reuse_path.c_str());
}

void test_assumed_values_tags() {
  const plan::OffloadPlan p_unset = plan::make_uniform_plan(
      1, true, 4, 16, interfaces::ColdExpertPath::gpu_and_cpu, interfaces::PrefillOrder::pass_by_pass, false);
  const plan::OffloadPlan p_explicit = plan::make_uniform_plan(
      1, true, 4, 32, interfaces::ColdExpertPath::gpu_and_cpu, interfaces::PrefillOrder::pass_by_pass, false);

  plan::PlanPrices prices;
  prices.valid = true;
  prices.domain = {plan::BatchKind::single, 64, 512};

  plan::MergedCandidate mc_unset;
  mc_unset.plan = p_unset;
  mc_unset.canonical_index = 0;
  {
    interfaces::LayerPlacementInput li;
    li.cold_path = interfaces::ColdExpertPath::gpu_and_cpu;
    li.cpu_cold_share = std::nullopt;  // unset -> assumed 0.5
    li.cold_access_mode = interfaces::ColdExpertAccessMode::staged_projection_hold;
    li.staged_gate_bytes = -1.0;  // unset -> assumed 1/3 split
    li.staged_down_bytes = 512.0;
    mc_unset.layer_inputs.push_back(li);
  }

  plan::MergedCandidate mc_explicit;
  mc_explicit.plan = p_explicit;
  mc_explicit.canonical_index = 1;
  {
    interfaces::LayerPlacementInput li;
    li.cold_path = interfaces::ColdExpertPath::gpu_and_cpu;
    li.cpu_cold_share = 0.4;
    li.cold_access_mode = interfaces::ColdExpertAccessMode::staged_projection_hold;
    li.separate_gate_up = true;
    li.staged_gate_bytes = 256.0;
    li.staged_up_bytes = 256.0;
    li.staged_down_bytes = 256.0;
    mc_explicit.layer_inputs.push_back(li);
  }
  prices.merged_candidates = {mc_unset, mc_explicit};

  exec::UnitTraceRecord rec;
  rec.unit_id = 77;
  rec.hit = true;
  rec.chosen_plan = p_explicit;
  exec::CandidateTraceEntry c0;
  c0.candidate_index = 0;
  c0.plan = p_unset;
  c0.ok = true;
  c0.total_ms = 2.0;
  exec::CandidateTraceEntry c1;
  c1.candidate_index = 1;
  c1.plan = p_explicit;
  c1.ok = true;
  c1.total_ms = 1.5;
  rec.candidates = {c0, c1};

  // Direct format_unit_trace(rec, &prices) resolves both candidates cleanly.
  const std::string uj = exec::format_unit_trace(rec, &prices);
  assert_contains(uj,
                  "\"uses_assumed_values\":true,\"assumed_values\":[\"assumed hybrid share 0.5\",\"assumed projection "
                  "bytes 1/3 split\"]",
                  "unit trace marks unset hybrid share and projection split");
  assert_contains(uj, "\"uses_assumed_values\":false,\"assumed_values\":[]",
                  "unit trace marks explicit candidate with uses_assumed_values=false");

  // Also test populate_assumed_values + PlanTraceWriter caching from write_prices_built -> write_unit(rec).
  exec::UnitTraceRecord populated = rec;
  exec::populate_assumed_values(prices, populated);
  check(populated.candidates[0].uses_assumed_values && populated.candidates[0].assumed_values.size() == 2,
        "populate_assumed_values fills unset candidate");
  check(!populated.candidates[1].uses_assumed_values && populated.candidates[1].assumed_values.empty(),
        "populate_assumed_values leaves explicit candidate clean");

  const std::string path = "step4_assumed_values_test_out.jsonl";
  std::remove(path.c_str());
  {
    exec::PlanTraceWriter w;
    std::string err;
    check(w.open(path, &err), "open assumed values trace");
    w.write_prices_built(prices, 0.5);
    w.write_unit(rec);  // 1-arg call without prices uses cached assumed values from write_prices_built
    w.close();
  }
  {
    std::ifstream in(path);
    std::ostringstream buf;
    buf << in.rdbuf();
    const auto lines = split_lines(buf.str());
    check(lines.size() == 2, "wrote prices_built + unit lines");
    assert_contains(lines[1], "\"uses_assumed_values\":true", "1-arg write_unit preserves assumed-value tag");
    assert_contains(lines[1], "\"uses_assumed_values\":false,\"assumed_values\":[]",
                    "1-arg write_unit preserves explicit false");
  }
  std::remove(path.c_str());
}

void test_load_capability_trace() {
  exec::LoadCapabilityTraceRecord r_pick;
  r_pick.layer_by_layer_offered = false;
  r_pick.layer_by_layer_not_offered_reason =
      "backend refuses layer-major on GDN/window/all-resident/loan; split_passes group modeling deferred";
  r_pick.opened_cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  r_pick.opened_cold_path_source = "pick";
  const std::string j_pick = exec::format_load_capability_trace(r_pick);
  assert_contains(j_pick, "\"type\":\"load_capabilities\"", "load_capabilities type");
  assert_contains(j_pick, "\"layer_by_layer_offered\":false", "layer_by_layer_offered=false");
  assert_contains(j_pick, "\"layer_by_layer_not_offered_reason\":\"backend refuses layer-major",
                  "layer_by_layer_not_offered_reason serialized");
  assert_contains(j_pick, "\"opened_cold_path\":\"gpu_reads_ram\"", "opened_cold_path=gpu_reads_ram");
  assert_contains(j_pick, "\"opened_cold_path_source\":\"pick\"", "opened_cold_path_source=pick");

  exec::LoadCapabilityTraceRecord r_opt = r_pick;
  r_opt.opened_cold_path = interfaces::ColdExpertPath::gpu_and_cpu;
  r_opt.opened_cold_path_source = "option";
  const std::string j_opt = exec::format_load_capability_trace(r_opt);
  assert_contains(j_opt, "\"opened_cold_path\":\"gpu_and_cpu\"", "opened_cold_path=gpu_and_cpu");
  assert_contains(j_opt, "\"opened_cold_path_source\":\"option\"", "opened_cold_path_source=option");

  exec::LoadCapabilityTraceRecord r_cpu = r_pick;
  r_cpu.opened_cold_path = interfaces::ColdExpertPath::cpu;
  r_cpu.opened_cold_path_source = "option";
  const std::string j_cpu = exec::format_load_capability_trace(r_cpu);
  assert_contains(j_cpu, "\"opened_cold_path\":\"cpu\"", "opened_cold_path=cpu");

  const std::string cap_path = "step4_load_cap_test_out.jsonl";
  std::remove(cap_path.c_str());
  {
    exec::PlanTraceWriter w;
    std::string err;
    check(w.open(cap_path, &err), "open load capability trace");
    w.write_load_capability(r_pick);
    w.write_load_capability(r_opt);
    w.close();
    check(w.lines_written() == 2, "wrote 2 load_capabilities lines");
  }
  {
    std::ifstream in(cap_path);
    std::ostringstream buf;
    buf << in.rdbuf();
    const auto lines = split_lines(buf.str());
    check(lines.size() == 2, "read back 2 load_capabilities lines");
    assert_contains(lines[0], "\"opened_cold_path_source\":\"pick\"", "written line 0 has pick");
    assert_contains(lines[1], "\"opened_cold_path_source\":\"option\"", "written line 1 has option");
  }
  std::remove(cap_path.c_str());
}

void test_pre_open_pcie_trace() {
  exec::PlanTraceWriter disabled_w;
  exec::PreOpenPcieTraceRecord pre;
  pre.free_vram_before = 16ull << 30;
  pre.free_vram_after = (16ull << 30) - (8ull << 20);
  pre.free_vram_delta = static_cast<int64_t>(pre.free_vram_after) - static_cast<int64_t>(pre.free_vram_before);
  pre.elapsed_ms = 42.5;
  pre.cache_hit = false;
  pre.top_bytes = 200ull << 20;
  pre.scopes_measured = 24;
  pre.scopes_skipped_for_budget = {"transfer device=pcie_d2h memory=pageable bytes=209715200"};
  pre.scopes_skipped_for_vram = {};
  disabled_w.write_pre_open_pcie(pre);
  check(disabled_w.lines_written() == 0, "disabled writer emits 0 pre_open_pcie_measurement lines");

  const std::string formatted = exec::format_pre_open_pcie_trace(pre);
  assert_contains(formatted, "\"type\":\"pre_open_pcie_measurement\"", "pre_open_pcie_measurement type");
  assert_contains(formatted, "\"free_vram_before\":17179869184", "free_vram_before serialized");
  assert_contains(formatted, "\"free_vram_after\":17171480576", "free_vram_after serialized");
  assert_contains(formatted, "\"free_vram_delta\":-8388608", "negative free_vram_delta serialized");
  assert_contains(formatted, "\"elapsed_ms\":42.5", "elapsed_ms serialized");
  assert_contains(formatted, "\"cache_hit\":false", "cache_hit serialized");
  assert_contains(formatted, "\"top_bytes\":209715200", "top_bytes serialized");
  assert_contains(formatted, "\"scopes_measured\":24", "scopes_measured serialized");
  assert_contains(formatted, "\"scopes_skipped_for_budget\":[\"transfer device=pcie_d2h memory=pageable bytes=209715200\"]",
                  "scopes_skipped_for_budget serialized");
  assert_contains(formatted, "\"scopes_skipped_for_vram\":[]", "scopes_skipped_for_vram serialized");

  const std::string pre_path = "step4_pre_open_pcie_test_out.jsonl";
  std::remove(pre_path.c_str());
  {
    exec::PlanTraceWriter w;
    std::string err;
    check(w.open(pre_path, &err), "open pre_open_pcie trace file");
    w.write_pre_open_pcie(pre);
    pre.cache_hit = true;
    pre.scopes_measured = 0;
    pre.free_vram_before = pre.free_vram_after;
    pre.free_vram_delta = 0;
    w.write_pre_open_pcie(pre);
    w.close();
    check(w.lines_written() == 2, "wrote 2 pre_open_pcie_measurement lines");
  }
  {
    std::ifstream in(pre_path);
    std::ostringstream buf;
    buf << in.rdbuf();
    const auto lines = split_lines(buf.str());
    check(lines.size() == 2, "read back 2 pre_open_pcie_measurement lines");
    assert_contains(lines[0], "\"cache_hit\":false", "cold line cache_hit=false");
    assert_contains(lines[1], "\"cache_hit\":true", "warm line cache_hit=true");
  }
  std::remove(pre_path.c_str());
}

void test_router_observation_attribution_trace() {
  const std::string path = "step4_router_attr_trace_out.jsonl";
  std::remove(path.c_str());
  {
    exec::PlanTraceWriter w;
    std::string err;
    check(w.open(path, &err), "open router attr trace");
    exec::UnitTraceRecord u;
    u.unit_id = 99;
    u.rows = 1;
    u.hit = true;
    u.no_plan_reason = "none";
    u.optimality = "optimal";
    u.chosen_plan = plan::make_uniform_plan(1, true, 48, 1, interfaces::ColdExpertPath::gpu_reads_ram);
    u.router_observations = {
        exec::RouterTraceEntry{1, 48, 1, 2, 2.0, 8, 8.0, false, 1},
        exec::RouterTraceEntry{2, 48, 1, 1, 1.0, 8, 8.0, true, 4},
    };
    w.write_unit(u);
    w.close();
  }
  std::ifstream in(path);
  std::ostringstream buf;
  buf << in.rdbuf();
  const auto lines = split_lines(buf.str());
  check(lines.size() == 1, "wrote 1 unit with router attribution");
  assert_contains(lines[0], "\"used_observed\":false,\"sample_count\":1", "physical-bound attribution at <2 samples");
  assert_contains(lines[0], "\"used_observed\":true,\"sample_count\":4", "observed attribution at >=2 samples");
  std::remove(path.c_str());
}

}  // namespace

int main() {
  test_disabled_trace_does_zero_work();
  test_enabled_trace_end_to_end_fake_data();
  test_distinct_runner_up_tie_label_and_decode_reuse();
  test_assumed_values_tags();
  test_load_capability_trace();
  test_pre_open_pcie_trace();
  test_router_observation_attribution_trace();
  return flyx::test::finish("step4_plan_trace_test");
}
