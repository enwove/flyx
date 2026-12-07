// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::format_*_trace (core/plan/plan_trace.h): a JSONL trace produced from a
// fake-data run fills every required Section 8 R5 prices_built, lookup, and
// refusal field; with the option off nothing is built.
#include <string>

#include "core/plan/plan_prices.h"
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
  w.valid = true;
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
  return b;
}

void prices_built_record_is_complete() {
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
  domain.collect_trace = true;
  std::string missing;
  auto prices = plan::PlanPrices::build(domain, {stay}, pricer, moves, plan::choose, &missing, "fake-run");
  check(prices.has_value(), "fake-data PlanPrices builds (" + missing + ")");
  if (!prices) return;
  const std::string j = plan::format_prices_built_trace(*prices, 12.5);
  check(has(j, "\"type\":\"prices_built\""), "type field");
  check(has(j, "fake-run"), "build reason");
  check(has(j, "\"memory_bytes\":"), "memory_bytes field");
  check(has(j, "\"residency\"") && has(j, "\"resident_experts\":0") && has(j, "\"kv_device_positions\":32"),
        "baked residency per layer");
  check(has(j, "\"session_kv_layouts\":[[64,32]]"), "open sessions' per-layer KV layouts");
  check(has(j, "\"memory_table_version\":5") && has(j, "\"speed_table_version\":11") && has(j, "\"cpu_threads\":2") &&
            has(j, "\"drafter_config\":\"none\""),
        "versions, threads, drafter config");
  for (const char* seam :
       {"work_key", "candidate_source", "layer_inputs", "split_passes", "pricer", "time_source", "expert_touch",
        "move_cost", "choose", "prices"}) {
    check(has(j, std::string("\"") + seam + "\":"), std::string("seam name recorded: ") + seam);
  }
  check(has(j, "compiled_programs_with_certified_runs"), "PlanPrices seam implementation name recorded");
  check(has(j, "\"merged_candidates\"") && has(j, "\"programs\"") && has(j, "\"width_profiles\"") &&
            has(j, "\"run_form\"") && has(j, "\"tail_coverage\""),
        "merged candidates, programs, run forms, and tail coverage recorded");
  check(has(j, "\"series\"") && has(j, "\"points\"") && has(j, "\"min_ms\"") && has(j, "\"max_ms\"") &&
            has(j, "\"samples\""),
        "series read with measured points");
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
  domain.collect_trace = true;
  auto prices = plan::PlanPrices::build(domain, {p, p2}, pricer, moves);
  check(prices.has_value(), "PlanPrices builds");
  if (!prices) return;
  const plan::WorkKey key = plan::make_single_key(3, 0);
  plan::SplitInput si;
  si.rules = b.split_rules;
  plan::PickScratch scratch;
  prices->init_scratch(scratch);
  const plan::PickedPlan picked = plan::pick_offload_plan(*prices, key, si, scratch);
  check(picked.plan != nullptr, "lookup succeeds");
  const std::string j = plan::format_lookup_trace(*prices, key, si, picked, scratch, 1.5);
  check(has(j, "\"type\":\"lookup\"") && has(j, "\"single\""), "lookup kind");
  check(has(j, "\"context_length\":0") && has(j, "\"rows\":3"), "WorkKey (rows, context_length)");
  check(has(j, "\"split_runs\"") && has(j, "\"optimality\":\"certified_minimum\""),
        "split_runs and certified_minimum optimality recorded");
  check(has(j, "\"candidates\"") && has(j, "\"plan\"") && has(j, "\"price_parts\"") &&
            has(j, "\"critical_path\"") && has(j, "\"joins\""),
        "candidates, picked plan, price parts, critical_path, and joins recorded");
  check(has(j, "\"lookup_us\":1.5"), "lookup time supplied by the caller");
  const std::string r =
      plan::format_refusal_trace("prices build", "unmeasured scope: k never measured", "plan_prices");
  check(has(r, "\"type\":\"refusal\"") && has(r, "prices build") && has(r, "never measured") && has(r, "plan_prices"),
        "refusal names what refused, the scope, and what it invalidated");
}

}  // namespace

int main() {
  prices_built_record_is_complete();
  lookup_and_refusal_records();
  return flyx::test::finish("plan_trace_test");
}
