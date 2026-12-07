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
  plan::OffloadPlan stay = plan::make_uniform_plan(2, true, 0, 2);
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
       {"work_key", "layout_generator", "layer_inputs", "split_passes", "pricer", "time_source", "expert_touch",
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
  plan::OffloadPlan p = plan::make_uniform_plan(2, true, 0, 2);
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
  const plan::WorkKey key = plan::make_single_key(3);
  plan::SplitInput si;
  si.rules = b.split_rules;
  plan::PickScratch scratch;
  prices->init_scratch(scratch);
  const plan::PickedPlan picked = plan::pick_offload_plan(*prices, key, si, scratch);
  check(picked.plan != nullptr, "lookup succeeds");
  const std::string j = plan::format_lookup_trace(*prices, key, si, picked, scratch, 1.5);
  check(has(j, "\"type\":\"lookup\"") && has(j, "\"single\""), "lookup kind");
  check(has(j, "\"context_length\":0") && has(j, "\"rows\":3"), "lookup records the work rows and filled KV length");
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

void lookup_trace_reports_missing_scope_pruned_and_cold_path_counts() {
  // Build a realistic MoE-like baked state with:
  // - gpu_reads_ram, experts=2 (resident): priced via measured GPU kernel "k"
  // - gpu_reads_ram, experts=0 (move): priced via measured PCIe move (4096B) exceeding winner -> pruned by lower bound!
  // - cpu, experts=1 (0B move, cold CPU): unmeasured CPU kernel "cold_k" -> unpriced with exact missing scope!
  plan::BakedState b;
  b.residency = {plan::LayerResidency{true, 2, 64}};
  b.session_kv_layouts = {{64}};
  b.layer_static = {plan::LayerStatic{2, 2, 8.0, 0}};
  b.memory_table_version = 1;
  b.speed_table_version = 1;
  b.cpu_threads = 2;
  b.drafter_config = "none";
  b.move_bytes = {
      plan::MoveByteQuote{2, 0, 4096, 0, false},
      plan::MoveByteQuote{0, 2, 0, 4096, false},
      plan::MoveByteQuote{2, 1, 0, 0, false},
      plan::MoveByteQuote{1, 2, 0, 0, false},
  };

  auto moe_work = [](int layer, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    (void)layer;
    interfaces::LayerWork w;
    interfaces::WorkStage st;
    if (in.placement.gpu_experts.size() < 2 && in.placement.cold_path == interfaces::ColdExpertPath::cpu) {
      st.stage_id = "cold_cpu";
      st.device = interfaces::WorkStage::Device::cpu;
      st.precision = FLYX_DT_BF16;
      st.kernel = "cold_k";
      st.flops = double(in.shape.rows) * 10.0;
      st.dims = dims();
    } else {
      st.stage_id = "g";
      st.device = interfaces::WorkStage::Device::gpu;
      st.precision = FLYX_DT_BF16;
      st.kernel = "k";
      st.flops = double(in.shape.rows) * 10.0;
      st.dims = dims();
    }
    w.stages.push_back(st);
    w.valid = true;
    return w;
  };

  plan::SpeedTable s = speed();
  s.graph_capture_ms = {0.001, plan::TimeCountedBy::measurement, 4, "graph_capture", false};
  std::string diag;
  for (auto dir : {plan::ResidencySeries::Direction::shrink, plan::ResidencySeries::Direction::grow}) {
    for (double bytes : {1024.0, 16.0 * 1024.0 * 1024.0}) {
      check(plan::record_residency_point(s, dir, bytes, 5.0, 5.0, 3, &diag),
            "residency series inserts (" + diag + ")");
    }
  }

  const plan::OffloadPlan p_win =
      plan::make_uniform_plan(1, true, 2, 2, interfaces::ColdExpertPath::gpu_reads_ram);
  const plan::OffloadPlan p_pruned =
      plan::make_uniform_plan(1, true, 0, 2, interfaces::ColdExpertPath::gpu_reads_ram);
  const plan::OffloadPlan p_unpriced_cpu =
      plan::make_uniform_plan(1, true, 1, 2, interfaces::ColdExpertPath::cpu);
  b.cached_graph_plans = {p_unpriced_cpu, p_win, p_pruned};

  plan::TimeSource time(s, plan::BatchKind::single);
  plan::PassPricer pricer(b, s, plan::BatchKind::single, moe_work, 1);
  plan::MoveCost moves(time);
  plan::PlanDomain domain;
  domain.kind = plan::BatchKind::single;
  domain.rows_max = 4;
  domain.ctx_max = 4;
  domain.collect_trace = true;
  std::string build_miss;
  auto prices = plan::PlanPrices::build(domain, {p_unpriced_cpu, p_win, p_pruned}, pricer, moves, plan::choose,
                                        &build_miss, "mixed-trace");
  check(prices.has_value(), "PlanPrices builds with mixed candidates (" + build_miss + ")");
  if (!prices) return;

  const plan::WorkKey key = plan::make_single_key(1);
  plan::SplitInput si;
  si.rules = b.split_rules;
  plan::PickScratch scratch;
  prices->init_scratch(scratch);
  const plan::PickedPlan picked = plan::pick_offload_plan(*prices, key, si, scratch);
  check(picked.plan != nullptr && *picked.plan == p_win, "winner picked");
  check(picked.optimality == plan::OptimalityStatus::cheapest_priceable, "unpriced candidate marks cheapest_priceable");

  const std::string j = plan::format_lookup_trace(*prices, key, si, picked, scratch, 2.0);
  check(has(j, "\"candidates_evaluated\":3"), "candidates_evaluated=3 (got: " + j + ")");
  check(has(j, "\"candidates_priced\":1"), "candidates_priced=1 (ok==true only, not total evaluated!) (got: " + j + ")");
  check(has(j, "\"gpu_reads_ram\":{\"priced\":1,\"unpriced\":0,\"pruned\":1}"),
        "gpu_reads_ram cold_path_counts separates priced=1 and pruned=1 (got: " + j + ")");
  check(has(j, "\"gpu_and_cpu\":{\"priced\":0,\"unpriced\":0,\"pruned\":0}"),
        "gpu_and_cpu cold_path_counts all zero");
  check(has(j, "\"cpu\":{\"priced\":0,\"unpriced\":1,\"pruned\":0}"),
        "cpu cold_path_counts reports unpriced=1");
  check(has(j, "\"feasible_unpriced\":true") && has(j, "\"missing\":") && has(j, "cold_k"),
        "unpriced cpu candidate names exact missing kernel cold_k (got: " + j + ")");

  // Also verify compiled 1-pass decode profile carries missing scope when a piece is unpriced at lookup ctx.
  plan::SpeedTable partial_s;
  partial_s.version = 12;
  for (int ctx : {0, 1}) {
    plan::MeasurementSeries ms;
    ms.varies = plan::MeasurementSeries::Varies::rows;
    ms.precision = FLYX_DT_BF16;
    ms.device = interfaces::WorkStage::Device::gpu;
    ms.kernel = "k";
    ms.dims = dims();
    ms.cpu_threads = 1;
    ms.fixed_context_pos = ctx;
    for (int rows : {1, 2}) {
      plan::MeasurementSeries::Point pt;
      pt.rows = rows;
      pt.context_pos = ctx;
      pt.work = double(rows) * 10.0;
      pt.min_ms = 0.02 * rows;
      pt.max_ms = 0.02 * rows;
      pt.sample_count = 3;
      ms.points.push_back(pt);
    }
    check(plan::insert_measurement_series(partial_s, ms, &diag), "partial series inserts");
  }
  const plan::OffloadPlan p_partial_win =
      plan::make_uniform_plan(1, true, 0, 2, interfaces::ColdExpertPath::gpu_reads_ram);
  plan::BakedState b2 = baked();
  b2.residency = {plan::LayerResidency{true, 0, 64}};
  b2.session_kv_layouts = {{64}};
  b2.layer_static = {plan::LayerStatic{0, 0, 8.0}};
  b2.cached_graph_plans = {p_partial_win};
  plan::TimeSource t2(partial_s, plan::BatchKind::single);
  plan::PassPricer pr2(b2, partial_s, plan::BatchKind::single, fake, 1);
  plan::MoveCost mv2(t2);
  plan::PlanDomain dom2;
  dom2.kind = plan::BatchKind::single;
  dom2.rows_max = 2;
  dom2.ctx_max = 3;  // ctx=0,1 priced, ctx=2 unpriced!
  auto prices2 = plan::PlanPrices::build(dom2, {p_partial_win}, pr2, mv2, plan::choose, &build_miss, "partial-ctx");
  check(prices2.has_value(), "partial ctx PlanPrices builds (" + build_miss + ")");
  if (prices2) {
    plan::PickScratch sc2;
    prices2->init_scratch(sc2);
    const plan::WorkKey k_miss = plan::make_single_key(1, 7);
    const plan::SessionKv kv[] = {{7, 2}};  // ctx=2 unmeasured
    const auto pk2 = plan::pick_offload_plan(*prices2, k_miss, si, sc2, {kv});
    check(pk2.plan == nullptr && sc2.evaluated.size() == 1, "ctx=2 lookup fails with 1 evaluated candidate");
    check(sc2.evaluated[0].feasible_unpriced && !sc2.evaluated[0].missing.empty(),
          "compiled 1-pass decode unpriced candidate preserves exact non-empty missing scope");
    const std::string j2 = plan::format_lookup_trace(*prices2, k_miss, si, pk2, sc2, 1.0, {kv});
    check(has(j2, "\"missing\":") && !has(j2, "\"missing\":\"\""),
          "lookup trace emits non-empty missing scope for compiled unpriced decode");
  }
}

void assumed_values_tags_appear_when_unset_and_disappear_when_explicit() {
  const plan::OffloadPlan p_hybrid_hold =
      plan::make_uniform_plan(1, true, 4, 16, interfaces::ColdExpertPath::gpu_and_cpu);
  const plan::OffloadPlan p_up_unset =
      plan::make_uniform_plan(1, true, 4, 32, interfaces::ColdExpertPath::gpu_reads_ram);
  const plan::OffloadPlan p_explicit =
      plan::make_uniform_plan(1, true, 4, 64, interfaces::ColdExpertPath::gpu_and_cpu);

  auto make_li = [](interfaces::ColdExpertPath cp, std::optional<double> share,
                    interfaces::ColdExpertAccessMode mode, bool sep_gu, double g, double u, double d) {
    interfaces::LayerPlacementInput li;
    li.cold_path = cp;
    li.cpu_cold_share = share;
    li.cold_access_mode = mode;
    li.separate_gate_up = sep_gu;
    li.staged_gate_bytes = g;
    li.staged_up_bytes = u;
    li.staged_down_bytes = d;
    return li;
  };

  // Unset defaults: candidate 0 has both (a) & (b); candidate 1 has only separate_gate_up with staged_up_bytes < 0.
  {
    plan::PlanPrices prices;
    prices.valid = true;
    prices.domain = {plan::BatchKind::single, 64, 512};
    plan::MergedCandidate mc0;
    mc0.plan = p_hybrid_hold;
    mc0.canonical_index = 0;
    mc0.layer_inputs = {make_li(interfaces::ColdExpertPath::gpu_and_cpu, std::nullopt,
                                interfaces::ColdExpertAccessMode::staged_projection_hold, false, -1.0, -1.0, 512.0)};
    plan::MergedCandidate mc1;
    mc1.plan = p_up_unset;
    mc1.canonical_index = 1;
    mc1.layer_inputs = {make_li(interfaces::ColdExpertPath::gpu_reads_ram, std::nullopt,
                                interfaces::ColdExpertAccessMode::staged_projection_hold, true, 512.0, -1.0, 512.0)};
    prices.merged_candidates = {mc0, mc1};

    const std::string pb = plan::format_prices_built_trace(prices, 1.0);
    check(has(pb, "\"uses_assumed_values\":true"), "prices_built marks uses_assumed_values=true when unset");
    check(has(pb, "\"assumed_values\":[\"assumed hybrid share 0.5\",\"assumed projection bytes 1/3 split\"]"),
          "prices_built names both hybrid share and projection 1/3 split");
    check(has(pb, "\"assumed_values\":[\"assumed projection bytes 1/3 split\"]"),
          "prices_built catches separate_gate_up with staged_up_bytes < 0");

    plan::PickScratch scratch;
    plan::PickScratch::EvaluatedCandidate ev0;
    ev0.plan = &prices.merged_candidates[0].plan;
    ev0.candidate_index = 0;
    ev0.merged_index = 0;
    ev0.ok = true;
    ev0.total_ms = 2.0;
    plan::PickScratch::EvaluatedCandidate ev1;
    ev1.plan = &prices.merged_candidates[1].plan;
    ev1.candidate_index = 1;
    ev1.merged_index = 1;
    ev1.ok = true;
    ev1.total_ms = 3.0;
    scratch.evaluated = {ev0, ev1};
    plan::PickedPlan picked;
    picked.plan = ev0.plan;
    const std::string lk =
        plan::format_lookup_trace(prices, plan::make_single_key(16), plan::SplitInput{}, picked, scratch, 1.0);
    check(has(lk, "\"uses_assumed_values\":true") && has(lk, "assumed hybrid share 0.5") &&
              has(lk, "assumed projection bytes 1/3 split"),
          "lookup trace marks and names both assumed defaults when unset");
  }

  // Explicit values supplied: both tags disappear!
  {
    plan::PlanPrices prices;
    prices.valid = true;
    prices.domain = {plan::BatchKind::single, 64, 512};
    plan::MergedCandidate mc;
    mc.plan = p_explicit;
    mc.canonical_index = 0;
    mc.layer_inputs = {make_li(interfaces::ColdExpertPath::gpu_and_cpu, 0.35,
                                interfaces::ColdExpertAccessMode::staged_projection_hold, true, 512.0, 512.0, 512.0)};
    prices.merged_candidates = {mc};

    const std::string pb = plan::format_prices_built_trace(prices, 1.0);
    check(has(pb, "\"uses_assumed_values\":false") && has(pb, "\"assumed_values\":[]") &&
              !has(pb, "assumed hybrid share 0.5") && !has(pb, "assumed projection bytes 1/3 split"),
          "prices_built omits assumed-value tags when explicit values are supplied");

    plan::PickScratch scratch;
    plan::PickScratch::EvaluatedCandidate ev;
    ev.plan = &prices.merged_candidates[0].plan;
    ev.candidate_index = 0;
    ev.merged_index = 0;
    ev.ok = true;
    ev.total_ms = 2.0;
    scratch.evaluated = {ev};
    plan::PickedPlan picked;
    picked.plan = ev.plan;
    const std::string lk =
        plan::format_lookup_trace(prices, plan::make_single_key(16), plan::SplitInput{}, picked, scratch, 1.0);
    check(has(lk, "\"uses_assumed_values\":false") && has(lk, "\"assumed_values\":[]") &&
              !has(lk, "assumed hybrid share 0.5") && !has(lk, "assumed projection bytes 1/3 split"),
          "lookup trace omits assumed-value tags when explicit values are supplied");

    // Scenario B: generated layouts carry per-pass all-class bus bytes and the
    // decode_layout record carries per-layer copy placement + copy bytes.
    plan::GeneratedLayoutTrace gl;
    gl.width = 2;
    gl.stream_bytes = 100;
    gl.bus_bytes_per_pass = 12345;
    scratch.generated_layouts.push_back(gl);
    const std::string lk2 =
        plan::format_lookup_trace(prices, plan::make_single_key(16), plan::SplitInput{}, picked, scratch, 1.0);
    check(has(lk2, "\"bus_bytes_per_pass\":12345"),
          "generated layout trace records all-class per-pass bus bytes");
  }
}

void decode_layout_trace_reports_low_bit_copies() {
  plan::PlanFacts facts;
  facts.memory.vram_budget_bytes = (1 << 20) + 64 * 1024;
  facts.memory.workspaces = {{1, interfaces::PrefillOrder::pass_by_pass, 1 << 20}};
  facts.memory.max_ctx = 64;
  facts.memory.kv_chunk_positions = 64;
  facts.memory.decode_draft_cap_rows = 1;
  facts.memory.layers.resize(1);
  auto& lm = facts.memory.layers[0];
  lm.kind = interfaces::LayerKind::transformer;
  lm.has_kv = true;
  lm.kv_bytes_per_pos = 1024;
  lm.host_copy_bytes_per_pos = 1024;
  std::string diag;
  plan::MeasurementSeries ms;
  ms.varies = plan::MeasurementSeries::Varies::bytes;
  ms.batch = plan::BatchKind::single;
  ms.device = interfaces::WorkStage::Device::pcie_h2d;
  ms.host_memory_class = plan::HostMemoryClass::pinned;
  plan::MeasurementSeries::Point p0;
  p0.bytes = 65536;
  p0.work = 65536;
  p0.min_ms = 1.0;
  p0.max_ms = 1.0;
  p0.sample_count = 4;
  plan::MeasurementSeries::Point p1 = p0;
  p1.bytes = 1 << 20;
  p1.work = double(1 << 20);
  p1.min_ms = 16.0;
  p1.max_ms = 16.0;
  ms.points = {p0, p1};
  check(plan::insert_measurement_series(facts.speed_table, ms, &diag), "copy trace series inserts");
  plan::DecodeLayoutReport rep;
  const auto res = plan::decode_layout(facts, &rep);
  check(rep.ok && res.size() == 1, "R0 solves for the copy trace fixture");
  const std::string j = plan::format_decode_layout_trace(res, rep, facts);
  check(has(j, "\"copy_on_device\"") && has(j, "\"resident_copy_bytes\"") &&
            has(j, "\"resident_kv_bytes\"") && has(j, "\"resident_weight_bytes\"") &&
            has(j, "\"optimal_copy_bytes\"") && has(j, "\"copy_prefix_gap\"") &&
            has(j, "\"copy_ring_slots\"") && has(j, "\"copy_ring_slot_bytes\"") &&
            has(j, "\"copy_chunks\""),
        "decode_layout trace records per-layer copy placement, copy bytes, prefix gap, and backend ring geometry");
}

}  // namespace

int main() {
  prices_built_record_is_complete();
  lookup_and_refusal_records();
  lookup_trace_reports_missing_scope_pruned_and_cold_path_counts();
  assumed_values_tags_appear_when_unset_and_disappear_when_explicit();
  decode_layout_trace_reports_low_bit_copies();
  return flyx::test::finish("plan_trace_test");
}
