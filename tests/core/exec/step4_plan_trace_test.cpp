// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Step 4 --plan-trace JSONL formatting & writer end-to-end tests.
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
  exec::TableTelemetryTraceRecord tr;
  tr.build_generation = 1;
  writer.write_table_telemetry(tr);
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

  // 1. SpeedTable series points + two_rule_bound / exact_point info.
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

  // 2. Table telemetry record (cell count, survivor histogram, K, t_price, build time, lookup p50/p99).
  {
    exec::TableTelemetryTraceRecord tt;
    tt.build_generation = 3;
    tt.reason = "session_open";
    tt.cell_count = 48;
    tt.max_survivors_k = 3;
    tt.survivor_histogram = {0, 30, 12, 6};
    tt.t_price_ms = 2.45;
    tt.build_ms = 4.10;
    tt.lookup_p50_ns = 85.0;
    tt.lookup_p99_ns = 190.0;
    writer.write_table_telemetry(tt);
  }

  // 3. PlanTable built + lookup from core/plan/plan_trace.
  plan::PlanTable tbl;
  tbl.valid = true;
  tbl.domain = {plan::BatchKind::single, 64, 4096};
  tbl.baked.residency = {plan::LayerResidency{true, 8, 256}};
  tbl.row_edges = {1, 32, 64};
  tbl.ctx_edges = {0, 2048, 4096};
  plan::PlanCell cell;
  cell.rows_lo = 1;
  cell.rows_hi = 32;
  cell.ctx_lo = 0;
  cell.ctx_hi = 2048;
  cell.plan = plan::OffloadPlan{4, 32, interfaces::ColdExpertPath::gpu_reads_ram,
                                interfaces::PrefillOrder::pass_by_pass, false};
  cell.price = 12.5;
  cell.move_out_ms = 2.0;
  cell.pass_ms = 8.5;
  cell.move_back_ms = 2.0;
  cell.runner_up_hi = 15.0;
  cell.runner_up_lo = 13.5;
  tbl.nodes.push_back(plan::PlanTable::Node{true, true, 0, -1, -1, cell});
  writer.write_table_built(tbl, 4.10);
  writer.write_lookup(tbl, plan::BatchKind::single, 512, 16, plan::make_single_key(16, 512), cell, 0.09);

  // 4. Hit UnitTraceRecord with executor actions, actual vs priced, router bounds, lookup_ns.
  {
    exec::UnitTraceRecord u;
    u.unit_id = 17;
    u.batch = plan::BatchKind::single;
    u.rows = 16;
    u.context_length = 512;
    u.draft_tokens = 4;
    u.attention_work = 8320.0;
    u.hit = true;
    u.no_plan_reason = "none";
    u.lookup_ns = 92.0;
    u.cell_rows_lo = 1;
    u.cell_rows_hi = 32;
    u.cell_ctx_lo = 0;
    u.cell_ctx_hi = 2048;
    u.chosen_plan = cell.plan;
    u.priced_move_out_ms = 2.0;
    u.priced_pass_ms = 8.5;
    u.priced_move_back_ms = 2.0;
    u.priced_total_ms = 12.5;
    u.priced_pass_ms_list = {8.5};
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
    writer.write_unit(u);
  }

  // 5. Explicit refusal UnitTraceRecord + core refusal line.
  {
    exec::UnitTraceRecord ref;
    ref.unit_id = 18;
    ref.batch = plan::BatchKind::single;
    ref.rows = 128;
    ref.context_length = 512;
    ref.draft_tokens = 0;
    ref.attention_work = 73792.0;
    ref.hit = false;
    ref.no_plan_reason = "rows_out_of_range";
    ref.lookup_ns = 44.0;
    ref.needs_rebuild = false;
    ref.refusal_reason = "rows_out_of_range";
    writer.write_unit(ref);
    writer.write_refusal("unit_lookup", "rows_out_of_range", "");
  }

  writer.close();
  check(writer.lines_written() == 8, "expected 8 JSONL trace lines written");

  // Parse and inspect every emitted line from disk.
  std::ifstream in(trace_path);
  check(in.is_open(), "trace file readable after close");
  std::ostringstream buf;
  buf << in.rdbuf();
  in.close();
  const auto lines = split_lines(buf.str());
  check(lines.size() == 8, "read back 8 non-empty JSONL lines");

  assert_contains(lines[0], "\"type\":\"speed_series\"", "line 0 is speed_series");
  assert_contains(lines[0], "\"bound_mode\":\"exact_point\"", "line 0 has bound_mode");
  assert_contains(lines[1], "\"bound_mode\":\"two_rule_bound\"", "line 1 has two_rule_bound");
  assert_contains(lines[2], "\"type\":\"table_telemetry\"", "line 2 is table_telemetry");
  assert_contains(lines[2], "\"cell_count\":48", "line 2 has cell_count");
  assert_contains(lines[2], "\"max_survivors_k\":3", "line 2 has K");
  assert_contains(lines[2], "\"survivor_histogram\":[0,30,12,6]", "line 2 has survivor_histogram");
  assert_contains(lines[2], "\"t_price_ms\":2.45", "line 2 has t_price_ms");
  assert_contains(lines[2], "\"lookup_p50_ns\":85", "line 2 has lookup_p50_ns");
  assert_contains(lines[2], "\"lookup_p99_ns\":190", "line 2 has lookup_p99_ns");
  assert_contains(lines[3], "\"type\":\"table_built\"", "line 3 is table_built");
  assert_contains(lines[4], "\"type\":\"lookup\"", "line 4 is lookup");
  assert_contains(lines[5], "\"type\":\"unit\"", "line 5 is hit unit trace");
  assert_contains(lines[5], "\"draft_tokens\":4", "line 5 carries draft_tokens");
  assert_contains(lines[5], "\"residency_calls\":[", "line 5 carries residency_calls");
  assert_contains(lines[5], "\"router\":[", "line 5 carries router counts vs bound");
  assert_contains(lines[5], "\"lookup_ns\":92", "line 5 carries lookup_ns");
  assert_contains(lines[6], "\"no_plan_reason\":\"rows_out_of_range\"", "line 6 records explicit NoPlanReason");
  assert_contains(lines[7], "\"type\":\"refusal\"", "line 7 records refusal");

  std::remove(trace_path.c_str());
}

}  // namespace

int main() {
  test_disabled_trace_does_zero_work();
  test_enabled_trace_end_to_end_fake_data();
  return flyx::test::finish("step4_plan_trace_test");
}
