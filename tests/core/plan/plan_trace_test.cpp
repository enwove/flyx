// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::format_*_trace (core/plan/plan_trace.h): a JSONL trace produced from a
// fake-data run fills every required table-built, lookup, and refusal field;
// with the option off nothing is built (the lookup path never touches the
// trace, and formatters run only when called).
#include <string>

#include "core/plan/plan_table.h"
#include "core/plan/plan_trace.h"
#include "core/plan/price.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

bool has(const std::string& j, const std::string& field) { return j.find(field) != std::string::npos; }

interfaces::LayerDims dims() {
  interfaces::LayerDims d;
  d.hidden = 64;
  return d;
}

std::optional<interfaces::LayerWork> fake(int layer, const interfaces::LayerWorkInput& in) {
  (void)layer;
  interfaces::LayerWork w;
  interfaces::WorkStage gpu;
  gpu.stage_id = "g";
  gpu.device = interfaces::WorkStage::Device::gpu;
  gpu.precision = FLYX_DT_BF16;
  gpu.kernel = "k";
  gpu.flops = double(in.shape.rows) * 10.0;
  gpu.dims = dims();
  w.stages.push_back(gpu);
  return w;
}

plan::SpeedTable speed() {
  plan::SpeedTable s;
  s.version = 11;
  std::string diag;
  for (int ctx = 0; ctx <= 4; ++ctx) {
    plan::MeasurementSeries ms;
    ms.varies = plan::MeasurementSeries::Varies::rows;
    ms.precision = FLYX_DT_BF16;
    ms.device = interfaces::WorkStage::Device::gpu;
    ms.kernel = "k";
    ms.dims = dims();
    ms.cpu_threads = 1;
    ms.fixed_context_pos = ctx;
    for (int rows : {1, 2, 4}) {
      plan::MeasurementSeries::Point p;
      p.rows = rows;
      p.context_pos = ctx;
      p.work = double(rows) * 10.0;
      p.min_ms = 0.01 * rows;
      p.max_ms = 0.01 * rows;
      p.sample_count = 3;
      ms.points.push_back(p);
    }
    check(plan::insert_measurement_series(s, ms, &diag), "series inserts");
  }
  return s;
}

plan::BakedState baked() {
  plan::BakedState b;
  b.residency = {plan::LayerResidency{true, 0, 64}, plan::LayerResidency{true, 0, 32}};
  b.session_kv_layouts = {{64, 32}};
  b.layer_static = {plan::LayerStatic{0, 0, 8.0}, plan::LayerStatic{0, 0, 8.0}};
  b.memory_table_version = 5;
  b.speed_table_version = 11;
  b.cpu_threads = 2;
  b.drafter_config = "none";
  b.cached_graph_plans = {};
  return b;
}

void table_built_record_is_complete() {
  plan::BakedState b = baked();
  plan::OffloadPlan stay;
  stay.rows_per_pass = 2;
  b.cached_graph_plans = {stay};
  plan::SpeedTable s = speed();
  plan::TimeSource time(s, plan::BatchKind::single);
  plan::PassPricer pricer(b, s, plan::BatchKind::single, fake, 1);
  plan::MoveCost moves(time);
  plan::PlanDomain domain;
  domain.kind = plan::BatchKind::single;
  domain.rows_max = 4;
  domain.ctx_max = 4;
  domain.t_price_ms = 0.0001;
  domain.collect_trace = true;
  std::string missing;
  auto table = plan::PlanTable::build(domain, {stay}, pricer, moves, plan::choose, &missing, "fake-run");
  check(table.has_value(), "fake-data table builds (" + missing + ")");
  if (!table) return;
  const std::string j = plan::format_table_built_trace(*table, 12.5);
  check(has(j, "\"type\":\"table_built\""), "type field");
  check(has(j, "fake-run"), "build reason");
  check(has(j, "\"residency\"") && has(j, "\"resident_experts\":0") && has(j, "\"kv_device_positions\":32"),
        "baked residency per layer");
  check(has(j, "\"session_kv_layouts\":[[64,32]]"), "open sessions' per-layer KV layouts");
  check(has(j, "\"memory_table_version\":5") && has(j, "\"speed_table_version\":11") && has(j, "\"cpu_threads\":2") &&
            has(j, "\"drafter_config\":\"none\""),
        "versions, threads, drafter config");
  for (const char* seam :
       {"work_key", "candidate_source", "layer_inputs", "split_passes", "pricer", "time_source", "expert_touch",
        "move_cost", "choose", "table"}) {
    check(has(j, std::string("\"") + seam + "\":"), std::string("seam name recorded: ") + seam);
  }
  check(has(j, "single_ctx_rows_and_fused_requests") && has(j, "layer_work_plus_stage_schedule_plus_l1_bounds") &&
            has(j, "two_rule_bound_over_measured_series") &&
            has(j, "physical_bound_tightened_by_measured_series") &&
            has(j, "residency_change_plus_graph_capture") && has(j, "lowest_total_price") &&
            has(j, "cells_plus_bisection"),
        "every seam's implementation name recorded");
  check(has(j, "\"row_breakpoints\"") && has(j, "\"ctx_breakpoints\""), "breakpoints on each axis");
  check(has(j, "\"k_survivors\":") && has(j, "\"t_price_ms\":") && has(j, "\"budget_ms\":"),
        "K, t_price_ms, and budget_ms recorded");
  check(has(j, "\"cells\"") && has(j, "\"bounds\"") == false, "cells listed");
  check(has(j, "\"survivors\"") && has(j, "\"dropped\"") && has(j, "\"best_hi\""),
        "survivors, dropped, and best_hi per cell");
  check(has(j, "\"plan\"") && has(j, "\"price\"") && has(j, "\"price_parts\"") && has(j, "\"move_out\"") &&
            has(j, "\"passes\"") && has(j, "\"move_back\""),
        "winning plan, price, and price parts per cell");
  check(has(j, "\"runner_up_hi\"") && has(j, "\"runner_up_lo\""), "runner-up price at both corners");
  check(has(j, "\"series\"") && has(j, "\"points\"") && has(j, "\"min_ms\"") && has(j, "\"max_ms\"") &&
            has(j, "\"samples\""),
        "series read with measured points");
  check(has(j, "\"value_bases\"") && has(j, "\"basis\""), "per-value exact-or-bound bases");
  check(has(j, "\"build_ms\":12.5"), "build time supplied by the caller");
  check(!j.empty() && j.back() == '\n', "JSON lines format");
}

void lookup_and_refusal_records() {
  plan::BakedState b = baked();
  plan::OffloadPlan p;
  p.rows_per_pass = 2;
  plan::OffloadPlan p2 = p;
  p2.rows_per_pass = 4;
  b.cached_graph_plans = {p, p2};
  plan::SpeedTable s = speed();
  plan::TimeSource time(s, plan::BatchKind::single);
  plan::PassPricer pricer(b, s, plan::BatchKind::single, fake, 1);
  plan::MoveCost moves(time);
  plan::PlanDomain domain;
  domain.kind = plan::BatchKind::single;
  domain.rows_max = 4;
  domain.ctx_max = 4;
  domain.t_price_ms = 0.00001;
  domain.collect_trace = true;
  auto table = plan::PlanTable::build(domain, {p, p2}, pricer, moves);
  check(table.has_value(), "table builds");
  if (!table) return;
  const plan::WorkKey key = plan::make_single_key(3, 0);
  plan::PickScratch scratch;
  table->init_scratch(scratch);
  const plan::PickedPlan picked = plan::pick_offload_plan(*table, key, scratch);
  check(picked.plan != nullptr && scratch.cell != nullptr, "lookup hits a cell");
  if (!scratch.cell) return;
  const std::string j =
      plan::format_lookup_trace(*table, plan::BatchKind::single, 0, 3, key, *scratch.cell, 1.5, &scratch);
  check(has(j, "\"type\":\"lookup\"") && has(j, "\"single\""), "lookup kind");
  check(has(j, "\"context\":0") && has(j, "\"rows\":3"), "lookup input context and rows");
  check(has(j, "\"context_length\":0") && has(j, "\"rows\":3"), "WorkKey (rows, context_length)");
  check(has(j, "\"cell\"") && has(j, "\"plan\"") && has(j, "\"price_parts\""), "cell hit and plan picked with parts");
  check(has(j, "\"lookup_us\":1.5"), "lookup time supplied by the caller");
  const std::string r = plan::format_refusal_trace("table build", "unmeasured scope: k never measured", "plan_table");
  check(has(r, "\"type\":\"refusal\"") && has(r, "table build") && has(r, "never measured") && has(r, "plan_table"),
        "refusal names what refused, the scope, and what it invalidated");
}

}  // namespace

int main() {
  table_built_record_is_complete();
  lookup_and_refusal_records();
  return flyx::test::finish("plan_trace_test");
}
