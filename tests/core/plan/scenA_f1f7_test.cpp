// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Scenario A F1-F7 fix round: unit tests for every fix (CPU, no GPU).
// F1: whole-graph multi-width pricing (record/find + PassPricer fast path) and
//     mapped cold-expert step pricing (direct_mapped folds into GPU, no DMA).
// F2: direct distinct cold expert counting (no delta/max_d estimate).
// F3: shared memory accounting (workspace breakdown) + per-term refusal diff.
// F4: unified E[D] in layout_generator (observed after >=2 samples).
// F5: MoE prefill move-out option / executable gap.
// F7: off-thread --plan-trace deferred fields (no decode-thread blocking).
#include <cmath>
#include <string>
#include <vector>

#include "core/exec/step4_plan_trace.h"
#include "core/plan/expert_touch.h"
#include "core/plan/layer_inputs.h"
#include "core/plan/layout_generator.h"
#include "core/plan/offload_plan.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/prefill_borrow.h"
#include "core/plan/speed_table.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

bool near(double a, double b, double eps = 1e-9) { return std::fabs(a - b) <= eps; }

// ---- F2: direct distinct cold counting ----
void f2_direct_cold_counts() {
  // 256 experts, 160 resident (96 cold), top_k=8.
  // r=1: touched 2 resident + 2 cold => 2.
  check(plan::direct_cold_distinct_count(256, 160, 1, 8, {0, 1, 160, 161}) == 2,
        "F2 r=1 mixed resident+cold counts only cold IDs");
  // All resident => 0.
  check(plan::direct_cold_distinct_count(256, 160, 1, 8, {0, 1, 2, 3, 4, 5, 6, 7}) == 0,
        "F2 all-resident round gives D=0");
  // All cold, 8 distinct, cap min(96,8)=8.
  check(plan::direct_cold_distinct_count(256, 160, 1, 8, {160, 161, 162, 163, 164, 165, 166, 167}) == 8,
        "F2 r=1 all-cold gives D=8");
  // r=8: 64 pairs, cap min(96,64)=64; 70 touched cold capped to 64.
  std::vector<int> many;
  for (int e = 160; e < 230; ++e) many.push_back(e);
  check(plan::direct_cold_distinct_count(256, 160, 8, 8, many) == 64,
        "F2 r=8 caps at physical bound min(cold, rows*top_k)=64");
  // r=16: cap min(96,128)=96.
  std::vector<int> many16;
  for (int e = 160; e < 256; ++e) many16.push_back(e);
  check(plan::direct_cold_distinct_count(256, 160, 16, 8, many16) == 96,
        "F2 r=16 caps at cold_experts=96");
  // No cold experts => 0.
  check(plan::direct_cold_distinct_count(256, 256, 1, 8, {0, 1}) == 0, "F2 fully resident gives D=0");
}

// ---- F1a: whole-graph record/find ----
void f1_decode_graph_record_find() {
  plan::SpeedTable s;
  s.version = 1;
  std::string diag;
  check(plan::record_decode_graph_point(s, "pidA", 1, 2048, 7.288, 7.459, 1, &diag),
        "F1 record r=1 @2K");
  check(!plan::record_decode_graph_point(s, "", 1, 2048, 7.0, 7.1, 1, &diag),
        "F1 rejects empty placement");
  check(!plan::record_decode_graph_point(s, "pidA", 0, 2048, 7.0, 7.1, 1, &diag),
        "F1 rejects non-positive rows");
  const auto* f1 = plan::find_decode_graph(s, "pidA", 1, 2048);
  check(f1 != nullptr && near(f1->min_ms, 7.288), "F1 finds r=1 @2K");
  check(plan::find_decode_graph(s, "pidA", 1, 32768) == nullptr,
        "F1 2K sample does not match 32K ctx (tolerance 2048)");
  check(plan::record_decode_graph_point(s, "pidA", 1, 32768, 8.997, 9.138, 2, &diag),
        "F1 record r=1 @32K x2");
  const auto* f32 = plan::find_decode_graph(s, "pidA", 1, 32700);
  check(f32 != nullptr && f32->sample_count == 2 && near(f32->min_ms, 8.997),
        "F1 finds r=1 @32K within tolerance, sample_count=2 (proven)");
  // Merge into same (pid,rows,ctx): min/max + accumulate.
  check(plan::record_decode_graph_point(s, "pidA", 1, 32768, 8.5, 9.5, 1, &diag), "F1 merge same point");
  const auto* f32m = plan::find_decode_graph(s, "pidA", 1, 32768);
  check(f32m != nullptr && f32m->sample_count == 3 && near(f32m->min_ms, 8.5),
        "F1 merge keeps min and accumulates samples");
  // Multi-width: 2,4,6,8,16.
  for (int r : {2, 4, 6, 8, 16}) {
    check(plan::record_decode_graph_point(s, "pidA", r, 2048, 10.0 + r, 10.5 + r, 2, &diag),
          "F1 record graph width");
  }
  for (int r : {2, 4, 6, 8, 16}) {
    check(plan::find_decode_graph(s, "pidA", r, 2048) != nullptr, "F1 finds each graph width");
  }
  check(plan::find_decode_graph(s, "pidA", 3, 2048) == nullptr, "F1 no sample for non-graph width 3");
}

// ---- F1a continued: PassPricer whole-graph fast path ----
interfaces::LayerDims test_dims() {
  interfaces::LayerDims d;
  d.hidden = 512;
  d.inter = 1024;
  d.n_heads = 8;
  d.n_kv = 2;
  d.head_dim = 64;
  return d;
}

std::optional<interfaces::LayerWork> fake_gpu_work(int layer, const interfaces::LayerWorkInput& in) {
  (void)layer;
  interfaces::LayerWork w;
  w.layer_index = in.layer_index;
  w.rows = in.shape.rows;
  w.context_pos = in.shape.context_pos;
  interfaces::WorkStage gpu;
  gpu.stage_id = "dense_gpu";
  gpu.device = interfaces::WorkStage::Device::gpu;
  gpu.precision = FLYX_DT_BF16;
  gpu.kernel = "fake_gemm";
  gpu.flops = double(in.shape.rows) * 1000.0;
  gpu.dims = test_dims();
  w.stages.push_back(gpu);
  return w;
}

void f1_passer_uses_whole_graph() {
  plan::BakedState b;
  b.residency = {plan::LayerResidency{true, 0, 0}};
  b.layer_static = {plan::LayerStatic{0, 0, 0.0}};
  b.cpu_threads = 1;
  plan::SpeedTable sp;
  sp.version = 1;
  std::string diag;
  // Stage series for fallback (stage_sum): 1 row -> 5.0ms (deliberately wrong vs whole-graph 7.288).
  plan::MeasurementSeries gemm;
  gemm.varies = plan::MeasurementSeries::Varies::rows;
  gemm.precision = FLYX_DT_BF16;
  gemm.device = interfaces::WorkStage::Device::gpu;
  gemm.kernel = "fake_gemm";
  gemm.dims = test_dims();
  gemm.cpu_threads = 1;
  gemm.fixed_context_pos = 2048;
  gemm.points.push_back({1, 2048, 2048, 1000.0, 5.0, 5.0, 4, 0});
  check(plan::insert_measurement_series(sp, gemm, &diag), "F1 stage series inserts");
  plan::PassPricer pricer_no_graph(b, sp, plan::BatchKind::single, fake_gpu_work, 1);
  plan::OffloadPlan p = plan::make_uniform_plan(1, true, 0, 1);
  // No whole-graph sample: falls back to stage_sum (5.0ms). Use decode phase.
  const plan::PassShape decode_one{2048, 1, plan::WorkPhase::decode, 0, {}, true};
  const auto t_stage = pricer_no_graph.pass_time(p, decode_one);
  check(t_stage.ok && near(t_stage.ms, 5.0), "F1 without graph sample uses stage_sum");
  // With whole-graph sample (1 sample, unproven): uses whole-graph, not stage_sum.
  check(plan::record_decode_graph_point(sp, plan::make_placement_id(p), 1, 2048, 7.288, 7.459, 1, &diag),
        "F1 record whole-graph for plan");
  plan::PassPricer pricer_graph(b, sp, plan::BatchKind::single, fake_gpu_work, 1);
  const auto t_graph1 = pricer_graph.pass_time(p, decode_one);
  check(t_graph1.ok && near(t_graph1.ms, 7.288) && !t_graph1.proven,
        "F1 graph width uses whole-graph (1 sample, unproven prior)");
  // Second sample: proven.
  check(plan::record_decode_graph_point(sp, plan::make_placement_id(p), 1, 2048, 7.1, 7.5, 1, &diag),
        "F1 second sample");
  plan::PassPricer pricer_graph2(b, sp, plan::BatchKind::single, fake_gpu_work, 1);
  const auto t_graph2 = pricer_graph2.pass_time(p, decode_one);
  check(t_graph2.ok && t_graph2.proven, "F1 whole-graph proven at sample_count>=2");
  // Non-graph width (e.g. 3 rows, eager): stage_sum even with graph samples present.
  const plan::PassShape decode_three{2048, 3, plan::WorkPhase::decode, 0, {}, true};
  const auto t_eager = pricer_graph2.pass_time(p, decode_three);
  check(!t_eager.ok || !near(t_eager.ms, 7.288),
        "F1 non-graph width does not reuse r=1 whole-graph (stage_sum path)");
}

// ---- F1b: mapped cold path uses direct_mapped (no DMA) ----
void f1_mapped_uses_direct() {
  plan::BakedState b;
  b.residency = {plan::LayerResidency{true, 4, 0}};
  plan::LayerStatic st;
  st.experts = 8;
  st.top_k = 2;
  st.cold_access_mode = interfaces::ColdExpertAccessMode::route_gather;  // backend default
  b.layer_static = {st};
  b.cpu_threads = 1;
  plan::OffloadPlan p = plan::make_uniform_plan(1, true, 4, 1);
  p.layers[0].cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  const auto in = plan::layer_inputs_for(p, b, 0);
  check(in.cold_access_mode == interfaces::ColdExpertAccessMode::direct_mapped,
        "F1 mapped path uses direct_mapped (GPU in-kernel reads), not route_gather DMA");
  plan::OffloadPlan pcpu = plan::make_uniform_plan(1, true, 4, 1);
  pcpu.layers[0].cold_path = interfaces::ColdExpertPath::cpu;
  const auto incpu = plan::layer_inputs_for(pcpu, b, 0);
  check(incpu.cold_access_mode == interfaces::ColdExpertAccessMode::route_gather,
        "F1 cpu path keeps route_gather");
}

// ---- F3: shared memory accounting (workspace breakdown) ----
void f3_workspace_breakdown() {
  plan::PlanFacts facts;
  facts.memory.vram_budget_bytes = uint64_t(16) * 1024 * 1024 * 1024;
  facts.memory.fixed_scratch_bytes = uint64_t(100) * 1024 * 1024;
  facts.memory.committed_state_bytes = uint64_t(50) * 1024 * 1024;
  facts.memory.ring_slot_bytes = uint64_t(8) * 1024 * 1024;
  facts.memory.weight_buffer_slots = 2;
  facts.memory.ring_slots_always_reserved = false;
  facts.memory.workspaces.push_back(plan::WorkspaceSize{16, interfaces::PrefillOrder::pass_by_pass,
                                                        uint64_t(985) * 1024 * 1024});
  facts.memory.shared_row_buffers = 16;
  facts.memory.max_ctx = 2048;
  facts.memory.decode_draft_cap_rows = 16;
  // SpeedTable with PCIe H2D pinned measurement for dense reads (10 MiB).
  {
    plan::MeasurementSeries ms;
    ms.varies = plan::MeasurementSeries::Varies::bytes;
    ms.device = interfaces::WorkStage::Device::pcie_h2d;
    ms.host_memory_class = plan::HostMemoryClass::pinned;
    plan::MeasurementSeries::Point pt;
    pt.bytes = double(uint64_t(10) * 1024 * 1024);
    pt.work = pt.bytes;
    pt.min_ms = 1.0;
    pt.max_ms = 1.0;
    pt.sample_count = 4;
    ms.points.push_back(pt);
    std::string diag;
    check(plan::insert_measurement_series(facts.speed_table, ms, &diag), "F3 pcie series inserts");
    // KV reads use pinned too (same series covers); expert reads not needed (experts=0).
  }
  plan::PlanLayerMemory lm;
  lm.kind = interfaces::LayerKind::transformer;
  lm.dense_bytes = uint64_t(10) * 1024 * 1024;
  lm.dense_host_class = plan::HostMemoryClass::pinned;
  lm.experts = 0;
  facts.memory.layers.push_back(lm);
  plan::DecodeLayoutReport rep;
  const auto res = plan::decode_layout(facts, &rep);
  if (!rep.ok) std::printf("F3 decode_layout refused: %s scope=%s\n", rep.refusal_reason.c_str(),
                           rep.missing_scope.c_str());
  check(rep.ok, "F3 decode_layout fits with workspace accounting");
  // Term-by-term: reserved = workspace + fixed + committed + ring(if needed).
  const uint64_t expect_ws = uint64_t(985) * 1024 * 1024;
  check(rep.reserved_workspace_bytes == expect_ws, "F3 985 MiB workspace term recorded");
  check(rep.reserved_fixed_state_bytes == uint64_t(150) * 1024 * 1024,
        "F3 fixed+committed term recorded (100+50 MiB)");
  check(rep.vram_used_bytes >= rep.reserved_workspace_bytes + rep.resident_weight_bytes,
        "F3 used = reserved + resident (shared accounting, no hidden terms)");
}

// ---- F4: unified E[D] (layout uses observed after >=2) ----
// (Covered via expert_touch measured_mean + layout transfer using observed:
// verified in layout_generator_test extensions; here check the touch source
// contract layout relies on.)
void f4_observed_after_two() {
  plan::ExpertTouchSource src;
  src.set_layer(0, 256, 8);
  src.record(0, 160, plan::ExpertTouchPoint{1, 2.0, 2.0, 1});
  check(src.expert_touch(0, 160, 1).kind == plan::ExpertTouchKind::physical_bound,
        "F4 single sample keeps physical bound (layout + pricer agree)");
  src.record(0, 160, plan::ExpertTouchPoint{1, 2.3, 2.1, 1});
  check(src.expert_touch(0, 160, 1).kind == plan::ExpertTouchKind::measured_mean,
        "F4 two samples enter measured_mean (layout + pricer share it)");
}

// ---- F5: MoE prefill borrow offered ----
void f5_moe_borrow_offered() {
  plan::PassTimes times;
  times.add(plan::PassSample{256, 160, 26000.0}, true);
  times.add(plan::PassSample{256, 160, 26100.0}, true);
  times.add(plan::PassSample{512, 150, 14000.0}, true);
  times.add(plan::PassSample{512, 150, 14100.0}, true);
  check(!times.empty() && times.widths().size() >= 2, "F5 pass times cover narrow + wider");
  // Borrow widths offered above base (256) up to widest measured (512).
  const auto widths = plan::borrow_widths(29944, 256, 16, 4096);
  check(!widths.empty(), "F5 wider prefill widths offered for 32K prompt");
  // borrow_to_fit: freeing workspace by borrowing experts (MoE weights).
  auto weights_at = [](int e) -> std::optional<std::pair<uint64_t, uint64_t>> {
    if (e < 0 || e > 160) return std::nullopt;
    return std::pair<uint64_t, uint64_t>{uint64_t(e) * (1u << 20), uint64_t(160 - e) * (1u << 20)};
  };
  const auto fit = plan::borrow_to_fit(160, 64u << 20, weights_at);
  check(fit.has_value() && fit->experts < 160, "F5 MoE borrow frees VRAM by moving experts out");
}

// ---- F5a: session cap — Executable never exceeds split.rules.max_rows ----
void f5a_executable_capped_by_session() {
  plan::PassRules capped;
  capped.max_rows = 256;
  capped.align = 16;
  check(plan::effective_width(4096, capped) == 256,
        "F5a effective_width caps 4096 to session max_rows=256");
  plan::PassRules uncapped;
  uncapped.align = 16;
  check(plan::effective_width(4096, uncapped) == 4096,
        "F5a unconstrained split (Optimal) keeps 4096");
  // LayoutGenerator: executable emits only <=256, optimal emits wide.
  plan::PlanFacts facts;
  facts.memory.vram_budget_bytes = uint64_t(16) * 1024 * 1024 * 1024;
  facts.memory.workspaces.push_back({256, interfaces::PrefillOrder::pass_by_pass, 100u << 20});
  facts.memory.workspaces.push_back({512, interfaces::PrefillOrder::pass_by_pass, 150u << 20});
  facts.memory.workspaces.push_back({1024, interfaces::PrefillOrder::pass_by_pass, 250u << 20});
  facts.memory.workspaces.push_back({2048, interfaces::PrefillOrder::pass_by_pass, 450u << 20});
  facts.memory.workspaces.push_back({4096, interfaces::PrefillOrder::pass_by_pass, 850u << 20});
  facts.memory.max_ctx = 32768;
  facts.abilities.kernel_widths = {256, 512, 1024, 2048, 4096};
  facts.abilities.supported_orders = {interfaces::PrefillOrder::pass_by_pass};
  facts.abilities.max_prefill_rows = 32768;
  plan::PlanLayerMemory lm;
  lm.kind = interfaces::LayerKind::transformer;
  lm.dense_bytes = uint64_t(10) * 1024 * 1024;
  facts.memory.layers.push_back(lm);
  // SpeedTable with pinned H2D for dense reads.
  {
    plan::MeasurementSeries ms;
    ms.varies = plan::MeasurementSeries::Varies::bytes;
    ms.device = interfaces::WorkStage::Device::pcie_h2d;
    ms.host_memory_class = plan::HostMemoryClass::pinned;
    ms.points.push_back({0, 0, 0, double(10u << 20), 1.0, 1.0, 4, 0});
    ms.points.push_back({0, 0, 0, double(64u << 20), 2.0, 2.0, 4, 0});
    std::string diag;
    check(plan::insert_measurement_series(facts.speed_table, ms, &diag), "F5a pcie series inserts");
  }
  plan::PlanState state;
  state.residency = {plan::LayerResidency{true, 0, 0}};
  state.session_kv_layouts = {{0}};
  const plan::WorkKey key = plan::make_single_key(29944, 0);
  plan::SplitInput split;
  split.rules.max_rows = 256;  // session cap 256 (host-KV prefill)
  split.rules.align = 16;
  std::string miss;
  const auto exec_lays = plan::LayoutGenerator::layouts(
      facts, state, key, split, plan::LayoutGenerator::SolveMode::executable, &miss);
  check(!exec_lays.empty(), "F5a executable emits layouts under session cap");
  for (const auto& l : exec_lays) {
    // R3 choice 2b: executable layouts at or under the cap run as-is; wider
    // ones must carry the priced rebuild that lifts the cap (first move).
    bool has_relayout = false;
    if (!l.plan.moves_before.steps.empty() &&
        l.plan.moves_before.steps.front().action == plan::MoveStep::Action::relayout_session) {
      has_relayout = true;
      check(l.plan.moves_before.steps.front().rows_cap_to >= l.width,
            "R3 rebuild move lifts the cap to at least the layout width");
    }
    check(l.width <= 256 || has_relayout,
          "F5a/2b Executable respects split.rules.max_rows=256 unless a rebuild lifts it");
    // Priced passes equal ceil(rows/rows_per_pass) passes of that width.
    plan::SplitInput one_split = split;
    if (has_relayout) one_split.rules.max_rows = 0;  // post-rebuild session runs wide
    plan::CompressedSplit cs;
    plan::SessionKvState kv;
    plan::split_passes_compressed_into(key, l.plan.rows_per_pass, one_split, cs, kv);
    check(cs.valid && cs.total_rows == key.rows, "F5a executable priced passes cover all rows");
    for (const auto& r : cs.runs) {
      check(r.width <= (has_relayout ? l.width : 256), "F5a/2b no executed pass wider than the session cap");
    }
    if (has_relayout) {
      check(!cs.runs.empty() && cs.runs.front().width == l.width, "R3 rebuild runs wide from the first pass");
    }
  }
  const auto opt_lays = plan::LayoutGenerator::layouts(
      facts, state, key, split, plan::LayoutGenerator::SolveMode::optimal, &miss);
  bool has_wide = false;
  for (const auto& l : opt_lays) {
    if (l.width > 256) has_wide = true;
  }
  check(has_wide, "F5a Optimal stays unconstrained (emits wide past session cap, gap recorded)");
}

// ---- F2 addition: per-expert q_e/h_e + invariants ----
void f2_per_expert_frequencies() {
  plan::ExpertTouchSource src;
  src.set_layer(0, 8, 2);
  // r=1: two rounds, experts {0,1} then {0,2} (distinct sets, each 1 row per expert).
  src.record_per_expert(0, 1, {0, 1}, {1.0, 1.0});
  // Only one round -> not used yet (needs >=2).
  check(src.expert_touch(0, 0, 1).kind == plan::ExpertTouchKind::physical_bound,
        "F2 one per-expert round keeps physical bound");
  src.record_per_expert(0, 1, {0, 2}, {1.0, 1.0});
  std::vector<double> q, h;
  check(src.per_expert_means(0, 1, &q, &h), "F2 per-expert means available at 2 rounds");
  check(q.size() == 8 && h.size() == 8, "F2 per-expert vectors cover all experts");
  // q: e0 in 2/2 rounds=1.0, e1 in 1/2=0.5, e2 in 1/2=0.5, rest 0.
  check(near(q[0], 1.0) && near(q[1], 0.5) && near(q[2], 0.5) && near(q[3], 0.0),
        "F2 q_e = share of rounds routed");
  check(near(h[0], 1.0) && near(h[1], 0.5) && near(h[2], 0.5), "F2 h_e = mean rows per round");
  // E[D]/E[T] for S={0..5 resident} (cold 6,7): both 0.
  plan::ExpertTouch t;
  check(src.expert_touch_from_per_expert(0, 6, 1, &t), "F2 per-expert prices any S");
  check(t.distinct == 0 && near(t.touched_rows, 0.0), "F2 cold set empty => D=T=0");
  // S={0..0 resident} (cold 1..7): D = 0.5+0.5=1, T = 0.5+0.5=1, D==T at r==1.
  check(src.expert_touch_from_per_expert(0, 1, 1, &t), "F2 per-expert prices cold S");
  check(t.distinct == 1 && near(t.touched_rows, 1.0), "F2 D==T at r==1 (invariant)");
  // Invariants via public expert_touch (prefers per-expert when >=2 rounds).
  const auto eff = src.expert_touch(0, 1, 1);
  check(eff.kind == plan::ExpertTouchKind::measured_mean, "F2 expert_touch prefers per-expert sums");
  check(eff.distinct <= eff.touched_rows + 1e-9, "F2 invariant D<=T");
  check(eff.distinct <= 7 && eff.touched_rows <= 2.0 + 1e-9, "F2 invariants D<=cold, T<=r*top_k");
}

// ---- F5b: Rule 13 — large bytes accepted (row_buffer + residency) ----
void f5b_large_bytes_accepted() {
  plan::SpeedTable s;
  s.version = 1;
  std::string diag;
  // row_buffer_alloc up to largest workspace generator can ask for (2.6 GB for 32K).
  check(plan::record_row_buffer_point(s, false, double(2600u << 20), 4.0, 5.0, 2, &diag),
        "F5b row_buffer_alloc accepts GB-scale workspace");
  check(plan::record_row_buffer_point(s, true, double(2600u << 20), 3.0, 4.0, 2, &diag),
        "F5b row_buffer free accepts GB-scale workspace");
  // residency shrink/grow up to largest borrow (all MoE experts, ~10 GB).
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::shrink, double(10u << 30), 1000.0, 1200.0,
                                     2, &diag),
        "F5b shrink accepts GB-scale expert borrow");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::grow, double(10u << 30), 1000.0, 1200.0, 2,
                                     &diag),
        "F5b grow accepts GB-scale expert return");
}

// ---- F7: deferred trace fields ----
void f7_deferred_trace_fields() {
  exec::UnitTraceRecord rec;
  check(!rec.needs_opt_comparison, "F7 deferred flag defaults false (untraced path untouched)");
  rec.needs_opt_comparison = true;
  rec.trace_key = plan::make_single_key(1);
  check(rec.needs_opt_comparison && rec.trace_key.rows == 1, "F7 pick stashes key for background solve");
  // Formatting a deferred rec (gap unknown) must not crash and must mark unknown.
  const std::string j = exec::format_unit_trace(rec, nullptr);
  check(!j.empty() && j.find("unit_id") != std::string::npos, "F7 deferred rec formats without blocking solve");
}

}  // namespace

int main() {
  f2_direct_cold_counts();
  f1_decode_graph_record_find();
  f1_passer_uses_whole_graph();
  f1_mapped_uses_direct();
  f3_workspace_breakdown();
  f4_observed_after_two();
  f5_moe_borrow_offered();
  f5a_executable_capped_by_session();
  f2_per_expert_frequencies();
  f5b_large_bytes_accepted();
  f7_deferred_trace_fields();
  return flyx::test::finish("scenA_f1f7_test");
}
