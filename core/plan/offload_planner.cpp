// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// OffloadPlanner (2D offload, Sections 2, 3, 5, 13): definitions.
#include "core/plan/offload_planner.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>

#include "core/plan/move_cost.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/time_source.h"

namespace flyx::plan {

namespace {

struct FactsStateStamp {
  bool valid = false;
  uint64_t memory_ver = 0;
  uint64_t speed_ver = 0;
  uint64_t router_ver = 0;
  uint64_t abilities_ver = 0;
  uint64_t mix_ver = 0;
  uint64_t state_ver = 0;
  int forced_width = 0;
  int forced_resident_layers = -1;
  int min_resident_layers = 0;
  size_t n_layers = 0;
  size_t n_sessions = 0;
  int cpu_threads = 1;
  PassDtypes dtypes;
  PassRules split_rules;
  OffloadPlanner::Options options;

  bool matches(const PlanFacts& facts, const PlanState& state, const OffloadPlanner::Options& opts) const noexcept {
    return valid && memory_ver == facts.memory.version && speed_ver == facts.speed_table.version &&
           router_ver == facts.router_profile.version && abilities_ver == facts.abilities.version &&
           mix_ver == facts.decode_round_mix_version && state_ver == state.version &&
           forced_width == facts.forced_width && forced_resident_layers == facts.forced_resident_layers &&
           min_resident_layers == facts.min_resident_layers &&
           n_layers == facts.memory.layers.size() && n_sessions == state.session_kv_layouts.size() &&
           cpu_threads == facts.cpu_threads && dtypes == facts.dtypes && split_rules == facts.split_rules &&
           options == opts;
  }

  void capture(const PlanFacts& facts, const PlanState& state, const OffloadPlanner::Options& opts) noexcept {
    valid = true;
    memory_ver = facts.memory.version;
    speed_ver = facts.speed_table.version;
    router_ver = facts.router_profile.version;
    abilities_ver = facts.abilities.version;
    mix_ver = facts.decode_round_mix_version;
    state_ver = state.version;
    forced_width = facts.forced_width;
    forced_resident_layers = facts.forced_resident_layers;
    min_resident_layers = facts.min_resident_layers;
    n_layers = facts.memory.layers.size();
    n_sessions = state.session_kv_layouts.size();
    cpu_threads = facts.cpu_threads;
    dtypes = facts.dtypes;
    split_rules = facts.split_rules;
    options = opts;
  }
};

BakedState make_baked_state(const PlanFacts& facts, const PlanState& state) {
  BakedState baked;
  baked.memory_table_version = facts.memory.version;
  baked.speed_table_version = facts.speed_table.version;
  baked.shared_row_buffers = facts.memory.shared_row_buffers;
  baked.split_rules = facts.split_rules;
  baked.cpu_threads = facts.cpu_threads;
  baked.drafter_config = facts.drafter_config;
  baked.residency = state.residency;
  baked.end_residency = state.effective_next();
  baked.session_kv_layouts = state.session_kv_layouts;
  baked.session_kv_mirror_to_host = state.session_kv_mirror_to_host;
  baked.session_kv_host_copy_bytes_per_pos = state.session_kv_host_copy_bytes_per_pos;
  baked.cached_graph_plans = state.cached_graph_plans;
  baked.resident_decode_graph = facts.resident_decode_graph;

  const int n_layers = int(facts.memory.layers.size());
  baked.layer_static.resize(size_t(n_layers));
  for (int l = 0; l < n_layers; ++l) {
    baked.layer_static[size_t(l)] = facts.memory.effective_layer_static(l);
  }
  return baked;
}

PassPricer make_pricer_for_facts(const BakedState& baked, const PlanFacts& facts, BatchKind kind) {
  std::optional<int> slots =
      facts.memory.weight_buffer_slots > 0 ? std::optional<int>(facts.memory.weight_buffer_slots) : std::nullopt;
  PassPricer pr = facts.layer_work_into
                      ? PassPricer(baked, facts.speed_table, kind, facts.layer_work_into, slots, facts.dtypes)
                      : PassPricer(baked, facts.speed_table, kind, facts.layer_work, slots, facts.dtypes);
  if (!facts.stage_kernels.empty()) pr.set_stage_kernels(facts.stage_kernels);
  if (facts.branch_points) {
    pr.set_branch_points_fn(facts.branch_points);
  } else if (facts.branch_points_opt.has_value()) {
    pr.set_branch_points_fn(*facts.branch_points_opt);
  }
  for (const auto& tp : facts.router_profile.touch_points) {
    pr.record_expert_touch(tp.layer, tp.resident_experts, tp.point);
  }
  return pr;
}

void copy_plan_in_place(OffloadPlan& dst, const OffloadPlan& src) {
  dst.layers.assign(src.layers.begin(), src.layers.end());
  dst.rows_per_pass = src.rows_per_pass;
  dst.order = src.order;
  dst.moves_before.steps.assign(src.moves_before.steps.begin(), src.moves_before.steps.end());
  dst.moves_after.steps.assign(src.moves_after.steps.begin(), src.moves_after.steps.end());
  dst.own_row_buffers = src.own_row_buffers;
  dst.sub_rows = src.sub_rows;
  dst.carried_bytes_per_row = src.carried_bytes_per_row;
  dst.decode_layers = src.decode_layers;
  dst.expected_decode_ms = src.expected_decode_ms;
  dst.post_decode_restore_ms = src.post_decode_restore_ms;
}

void assign_string_in_place(std::string& dst, const std::string& src) { dst.assign(src.data(), src.size()); }

void assign_string_vec_in_place(std::vector<std::string>& dst, const std::vector<std::string>& src) {
  if (dst.size() < src.size()) dst.resize(src.size());
  for (size_t i = 0; i < src.size(); ++i) {
    assign_string_in_place(dst[i], src[i]);
  }
  if (dst.size() > src.size()) dst.erase(dst.begin() + std::ptrdiff_t(src.size()), dst.end());
}

NoPlanReason validate_work_key(const PlanFacts& facts, const WorkKey& key, SessionKvState session_kv, std::string* detail) {
  const int max_ctx = facts.memory.max_ctx > 0 ? facts.memory.max_ctx : std::numeric_limits<int>::max();
  if (key.kind == BatchKind::fused_decode) {
    if (key.rows <= 0 || key.requests.empty()) {
      if (detail) *detail = "fused_decode request count must be positive";
      return NoPlanReason::rows_out_of_range;
    }
    if (key.rows > FLYX_MAX_ROWS || key.requests.size() > size_t(FLYX_MAX_ROWS)) {
      if (detail) *detail = "fused_decode launch exceeds FLYX_MAX_ROWS";
      return NoPlanReason::launch_too_wide;
    }
    int sum_r = 0;
    for (const auto& rq : key.requests) {
      const int64_t filled = session_kv.get(rq.session).filled;
      if (rq.rows <= 0 || filled < 0) {
        if (detail) *detail = "invalid request rows/context in fused_decode";
        return NoPlanReason::rows_out_of_range;
      }
      if (filled > int64_t(max_ctx) - rq.rows) {
        if (detail) *detail = "context_length + rows exceeds max_ctx";
        return NoPlanReason::context_out_of_range;
      }
      sum_r += rq.rows;
    }
    if (sum_r != key.rows) {
      if (detail) *detail = "fused_decode request rows do not sum to WorkKey.rows";
      return NoPlanReason::rows_out_of_range;
    }
    return NoPlanReason::none;
  }

  const int64_t filled = session_kv.get(key.session).filled;
  if (key.rows <= 0 || filled < 0) {
    if (detail) *detail = "single WorkKey rows must be positive and context_length non-negative";
    return NoPlanReason::rows_out_of_range;
  }
  if (filled > int64_t(max_ctx) - key.rows) {
    if (detail) *detail = "context_length + rows exceeds max_ctx";
    return NoPlanReason::context_out_of_range;
  }
  return NoPlanReason::none;
}

PlanDomain make_domain(const PlanFacts& facts, const WorkKey& key, SessionKvState session_kv,
                       const OffloadPlanner::Options& opts) {
  PlanDomain dom;
  dom.kind = key.kind;
  int max_w = std::max(1, key.rows);
  for (int w : facts.abilities.kernel_widths) max_w = std::max(max_w, w);
  for (int w : facts.abilities.graph_widths) max_w = std::max(max_w, w);
  if (facts.forced_width > 0) max_w = std::max(max_w, facts.forced_width);
  if (facts.rows_max > 0) max_w = std::max(max_w, facts.rows_max);
  if (facts.memory.max_ctx > 0) max_w = std::min(std::max(max_w, facts.memory.max_ctx), facts.memory.max_ctx);
  dom.rows_max = (key.kind == BatchKind::fused_decode) ? FLYX_MAX_ROWS : std::max(max_w, key.rows);
  dom.ctx_max = facts.memory.max_ctx;
  if (key.kind == BatchKind::single) {
    dom.ctx_max = std::max(dom.ctx_max, int(session_kv.get(key.session).filled + key.rows));
  } else {
    for (const auto& req : key.requests) {
      dom.ctx_max = std::max(dom.ctx_max, int(session_kv.get(req.session).filled + req.rows));
    }
  }
  if (dom.ctx_max < dom.rows_max) dom.ctx_max = dom.rows_max;
  dom.collect_trace = opts.collect_trace;
  dom.evaluate_all_candidates = opts.collect_trace;
  dom.plain_mode = opts.plain_mode;
  dom.compile_hot_decode = opts.compile_hot_decode;
  return dom;
}

// Built PlanPrices bundle for a (BatchKind, pass-regime) cache entry inside OffloadPlanner.
struct BuiltDualPrices {
  bool valid = false;
  BatchKind kind = BatchKind::single;
  int key_rows_tag = 0;
  int64_t context_tag = 0;
  SplitInput split;
  size_t traced_requests = 0;
  std::array<RequestShape, FLYX_MAX_ROWS> requests;
  std::array<SessionKv, FLYX_MAX_ROWS> session_kv;
  uint64_t lru = 0;

  std::vector<LayoutGenerator::Layout> exec_layouts;
  std::vector<LayoutGenerator::Layout> opt_layouts;
  std::vector<double> exec_compute_ms;
  std::vector<uint8_t> exec_whole_graph;
  std::vector<double> opt_compute_ms;
  std::vector<uint8_t> opt_whole_graph;
  // Per optimal layout: 1 when it is an executable layout appended to the Optimal set, 0 when the Optimal generator produced it.
  std::vector<uint8_t> opt_from_exec;
  // Trace only (opts.collect_trace): per layout, where its move_out / move_back ms came from.
  std::vector<std::pair<MoveCostBreakdown, MoveCostBreakdown>> exec_move_parts;
  std::vector<std::pair<MoveCostBreakdown, MoveCostBreakdown>> opt_move_parts;
  std::optional<PlanPrices> exec_prices;
  std::optional<PlanPrices> opt_prices;
  PickScratch opt_scratch;
  std::string build_missing;
  std::string optimal_missing;
};

void compute_layout_balance_metrics(const PlanFacts& facts, const PassPricer& pricer,
                                    const WorkKey& key, SessionKvState session_kv, const SplitInput& split,
                                    const std::vector<LayoutGenerator::Layout>& lays,
                                    std::vector<double>& c_ms_out) {
  c_ms_out.assign(lays.size(), 0.0);
  PassPricerScratch psc;
  psc.reserve(1, std::max<size_t>(1, facts.memory.layers.size()), 64, 16,
              size_t(std::max(1, facts.memory.weight_buffer_slots)));

  for (size_t i = 0; i < lays.size(); ++i) {
    const auto& lay = lays[i];
    const int pass_w = std::max(1, std::min(lay.width, key.rows));
    PassShape ps{int(session_kv.get(key.session).filled), pass_w, split.decode_round ? WorkPhase::decode : WorkPhase::prefill, 0, {}};
    ps.emit_head = split.decode_round || pass_w == key.rows;
    if (key.kind == BatchKind::fused_decode) {
      ps.phase = WorkPhase::decode;
      ps.requests = key.requests;
      ps.session_kv = session_kv;
    }
    OffloadPlan compute_only = lay.plan;
    for (size_t l = 0; l < compute_only.layers.size() && l < facts.memory.layers.size(); ++l) {
      compute_only.layers[l].dense_on_device = (facts.memory.layers[l].dense_bytes > 0);
      compute_only.layers[l].resident_experts = facts.memory.layers[l].experts;
    }
    const PricedTime ct = pricer.passes_time(compute_only, std::span<const PassShape>(&ps, 1), nullptr, nullptr, &psc);
    if (ct.ok) {
      c_ms_out[i] = ct.ms;
    } else {
      std::vector<StageTimeBound> bounds;
      const PricedTime pt = pricer.passes_time(lay.plan, std::span<const PassShape>(&ps, 1), &bounds, nullptr, &psc);
      if (pt.ok) {
        double c_sum = 0.0;
        for (const auto& b : bounds) {
          if (b.scope.find("pcie") == std::string::npos && b.scope.find("disk") == std::string::npos) {
            c_sum += b.bound_ms;
          }
        }
        c_ms_out[i] = (c_sum > 0.0) ? c_sum : std::max(0.0, pt.ms - lay.transfer_ms.value_or(0.0));
      }
    }
  }
}

void compute_whole_graph_flags(const PlanFacts& facts, const WorkKey& key,
                               const std::vector<LayoutGenerator::Layout>& lays,
                               std::vector<uint8_t>& wg_out) {
  wg_out.assign(lays.size(), 0);
  const auto& blocks = facts.speed_table.measured_block_ms;
  if (blocks.empty()) return;
  for (size_t i = 0; i < lays.size(); ++i) {
    const std::string pid = make_placement_id(lays[i].plan);
    const int eff_w = std::max(1, std::min(lays[i].width, std::max(1, key.rows)));
    for (const auto& mb : blocks) {
      if (mb.layer_index >= 0) continue;
      if (mb.batch != key.kind) continue;
      if (!mb.placement_id.empty() && mb.placement_id != pid) continue;
      if (eff_w >= mb.min_rows && eff_w <= mb.max_rows) {
        wg_out[i] = 1;
        break;
      }
    }
  }
}

void build_dual_prices_bundle(const PlanFacts& facts, const PlanState& state, const BakedState& baked,
                              const PassPricer& pricer, const MoveCost& move_cost,
                              const WorkKey& key, const SplitInput& split, const OffloadPlanner::Options& opts,
                              BuiltDualPrices& out) {
  out.valid = false;
  out.kind = key.kind;
  out.build_missing.clear();
  out.optimal_missing.clear();

  std::string gen_miss;
  out.exec_layouts = LayoutGenerator::layouts(facts, state, key, split, LayoutGenerator::SolveMode::executable, &gen_miss);
  out.opt_layouts = LayoutGenerator::layouts(facts, state, key, split, LayoutGenerator::SolveMode::optimal,
                                            &out.optimal_missing);

  if (out.exec_layouts.empty()) {
    out.build_missing = gen_miss.empty() ? "no executable layout fits VRAM" : gen_miss;
    return;
  }
  // Optimal is the executable layouts and whatever the backend cannot yet do: its search holds every
  // executable layout, so its price is never above the executable pick and a gap is never negative.
  out.opt_from_exec.assign(out.opt_layouts.size(), 0);
  for (const auto& exec_layout : out.exec_layouts) {
    const bool held = std::any_of(out.opt_layouts.begin(), out.opt_layouts.end(), [&](const auto& opt_layout) {
      return opt_layout.width == exec_layout.width && opt_layout.order == exec_layout.order &&
             same_plan_layout(opt_layout.plan, exec_layout.plan);
    });
    if (!held) {
      out.opt_layouts.push_back(exec_layout);
      out.opt_from_exec.push_back(1);
    }
  }

  compute_layout_balance_metrics(facts, pricer, key, state.session_kv, split, out.exec_layouts, out.exec_compute_ms);
  compute_layout_balance_metrics(facts, pricer, key, state.session_kv, split, out.opt_layouts, out.opt_compute_ms);
  compute_whole_graph_flags(facts, key, out.exec_layouts, out.exec_whole_graph);
  compute_whole_graph_flags(facts, key, out.opt_layouts, out.opt_whole_graph);
  out.exec_move_parts.clear();
  out.opt_move_parts.clear();
  if (opts.collect_trace) {
    // An optimal layout may move weights at runtime the backend cannot yet (ideal PCIe); the executable ones may not.
    auto explain = [&](const std::vector<LayoutGenerator::Layout>& lays, bool optimal,
                       std::vector<std::pair<MoveCostBreakdown, MoveCostBreakdown>>& parts_out) {
      parts_out.resize(lays.size());
      for (size_t i = 0; i < lays.size(); ++i) {
        const OffloadPlan& plan = lays[i].plan;
        (void)move_cost.price_move_list(plan.moves_before, facts, state, &plan, true, optimal, nullptr,
                                        &parts_out[i].first);
        (void)move_cost.price_move_list(plan.moves_after, facts, state, nullptr, false, optimal, nullptr,
                                        &parts_out[i].second);
      }
    };
    explain(out.exec_layouts, false, out.exec_move_parts);
    explain(out.opt_layouts, true, out.opt_move_parts);
  }

  std::vector<OffloadPlan> exec_plans;
  exec_plans.reserve(out.exec_layouts.size());
  for (const auto& l : out.exec_layouts) exec_plans.push_back(l.plan);

  const PlanDomain dom = make_domain(facts, key, state.session_kv, opts);
  out.exec_prices = PlanPrices::build(dom, exec_plans, pricer, move_cost, choose, &out.build_missing,
                                      "offload_planner_executable", nullptr, state.residency, state.effective_next(),
                                      LayoutGenerator::implementation_name(), &facts, &state, false);
  if (!out.exec_prices.has_value()) {
    out.opt_prices.reset();
    return;
  }

  if (!out.opt_layouts.empty()) {
    std::vector<OffloadPlan> opt_plans;
    opt_plans.reserve(out.opt_layouts.size());
    for (const auto& l : out.opt_layouts) opt_plans.push_back(l.plan);
    out.opt_prices = PlanPrices::build(dom, opt_plans, pricer, move_cost, choose, &out.optimal_missing,
                                       "offload_planner_optimal", nullptr, state.residency, state.effective_next(),
                                       LayoutGenerator::implementation_name(), &facts, &state, true);
    if (out.opt_prices.has_value()) {
      out.opt_prices->init_scratch(out.opt_scratch);
    }
  } else {
    out.opt_prices.reset();
  }
  out.valid = true;
}

void record_generated_traces(const BuiltDualPrices& bundle, const PickScratch& exec_sc, PickScratch& out_sc) {
  const size_t n_exec = bundle.exec_layouts.size();
  const size_t n_opt = bundle.opt_layouts.size();
  const size_t total = n_exec + n_opt;
  if (out_sc.generated_layouts.size() != total) {
    out_sc.generated_layouts.resize(total);
  }

  auto populate_one = [&](size_t dst_idx, const LayoutGenerator::Layout& lay, double c_ms,
                          bool whole_graph, const PickScratch& eval_sc, size_t cand_idx, bool is_opt) {
    auto& tr = out_sc.generated_layouts[dst_idx];
    tr.optimal = is_opt;
    tr.width = lay.width;
    tr.order = lay.order;
    int dense_cnt = 0;
    int exp_cnt = 0;
    for (const auto& lp : lay.plan.layers) {
      if (lp.dense_on_device) ++dense_cnt;
      exp_cnt += lp.resident_experts;
    }
    tr.resident_dense_layers = dense_cnt;
    tr.resident_experts_total = exp_cnt;
    tr.embed_on_device = !lay.plan.layers.empty() && lay.plan.layers.front().dense_on_device;
    tr.head_on_device = lay.plan.layers.size() > 1 && lay.plan.layers.back().dense_on_device;
    tr.stream_bytes = lay.stream_bytes;
    tr.compute_ms = c_ms;
    tr.transfer_ms = lay.transfer_ms;
    assign_string_in_place(tr.transfer_missing, lay.transfer_missing);
    tr.priced_whole_graph = whole_graph;
    tr.from_executable = is_opt && cand_idx < bundle.opt_from_exec.size() && bundle.opt_from_exec[cand_idx] != 0;
    assign_string_vec_in_place(tr.missing_abilities, lay.missing_abilities);
    assign_string_vec_in_place(tr.kept_items, lay.kept_items);
    // Built once with the bundle (same lists, facts, state and TimeSource as the prices' own move pricing):
    // copied in place so a steady-state lookup allocates nothing.
    const auto& parts = is_opt ? bundle.opt_move_parts : bundle.exec_move_parts;
    if (cand_idx < parts.size()) {
      tr.move_out_parts = parts[cand_idx].first;
      tr.move_back_parts = parts[cand_idx].second;
    } else {
      tr.move_out_parts.parts.clear();
      tr.move_back_parts.parts.clear();
    }

    tr.priced_ok = false;
    tr.total_ms = 0.0;
    tr.move_out_ms = 0.0;
    tr.pass_ms = 0.0;
    tr.move_back_ms = 0.0;
    tr.missing.clear();
    for (const auto& ev : eval_sc.evaluated) {
      if (size_t(ev.candidate_index) == cand_idx) {
        tr.priced_ok = ev.ok;
        tr.priced_whole_graph = ev.measured_decode_graph || whole_graph;
        tr.total_ms = ev.total_ms;
        tr.move_out_ms = ev.move_out_ms;
        tr.pass_ms = ev.pass_ms;
        tr.move_back_ms = ev.move_back_ms;
        if (ev.excluded) {
          assign_string_in_place(tr.missing, "not at the forced width");
        } else {
          assign_string_in_place(tr.missing, ev.pruned ? "pruned by price lower bound" : ev.missing);
        }
        break;
      }
    }
    if (!tr.priced_ok && tr.missing.empty()) {
      const auto& missing = is_opt ? bundle.optimal_missing : bundle.build_missing;
      assign_string_in_place(tr.missing, missing.empty() ? "layout price unavailable" : missing);
    }
  };

  for (size_t i = 0; i < n_exec; ++i) {
    const double cm = i < bundle.exec_compute_ms.size() ? bundle.exec_compute_ms[i] : 0.0;
    const bool wg = i < bundle.exec_whole_graph.size() && bundle.exec_whole_graph[i] != 0;
    populate_one(i, bundle.exec_layouts[i], cm, wg, exec_sc, i, false);
  }
  for (size_t i = 0; i < n_opt; ++i) {
    const double cm = i < bundle.opt_compute_ms.size() ? bundle.opt_compute_ms[i] : 0.0;
    const bool wg = i < bundle.opt_whole_graph.size() && bundle.opt_whole_graph[i] != 0;
    populate_one(n_exec + i, bundle.opt_layouts[i], cm, wg, bundle.opt_scratch, i, true);
  }

  // Compute crossing w* (narrowest width with T(w) <= C(w)) and decision margin
  // on executable candidates.
  int w_star = 0;
  size_t w_star_idx = n_exec;
  for (size_t i = 0; i < n_exec; ++i) {
    const auto& layout = out_sc.generated_layouts[i];
    if (!layout.priced_ok || !layout.transfer_ms) continue;
    if (*layout.transfer_ms <= layout.compute_ms + 1e-12) {
      if (w_star == 0 || out_sc.generated_layouts[i].width < w_star) {
        w_star = out_sc.generated_layouts[i].width;
        w_star_idx = i;
      }
    }
  }
  out_sc.w_star = w_star;
  out_sc.picked_width_balance = 0;
  out_sc.balance_compute_saved_ms = 0.0;
  out_sc.balance_extra_return_ms = 0.0;
  if (w_star > 0 && w_star_idx < n_exec && exec_sc.picked_candidate_index >= 0 &&
      size_t(exec_sc.picked_candidate_index) < n_exec) {
    const int w_pick = exec_sc.owned_chosen_plan.rows_per_pass;
    if (w_pick == w_star) {
      out_sc.picked_width_balance = 1;
    } else if (w_pick > w_star) {
      out_sc.picked_width_balance = 2;
      const auto& at_star = out_sc.generated_layouts[w_star_idx];
      out_sc.balance_compute_saved_ms = std::max(0.0, at_star.pass_ms - exec_sc.picked_pass_ms);
      out_sc.balance_extra_return_ms = std::max(0.0, exec_sc.picked_move_back_ms - at_star.move_back_ms);
    } else {
      out_sc.picked_width_balance = -1;
    }
  }
}

PickedPlan run_dual_lookup(BuiltDualPrices& bundle, const WorkKey& key, SessionKvState session_kv,
                           const SplitInput& split,
                           PickScratch& scratch, std::string* refusal_detail) {
  if (!bundle.valid || !bundle.exec_prices.has_value()) {
    if (refusal_detail) *refusal_detail = bundle.build_missing;
    return PickedPlan{nullptr, NoPlanReason::no_table, OptimalityStatus::none};
  }

  PickedPlan exec_pick = flyx::plan::pick_offload_plan(*bundle.exec_prices, key, split, scratch, session_kv);
  scratch.optimal_picked = false;
  scratch.optimal_from_executable = false;
  scratch.gap.known = false;
  scratch.gap.has_gap = false;
  scratch.gap.missing_actions.clear();
  scratch.gap.executable_total_ms = 0.0;
  scratch.gap.optimal_total_ms = 0.0;
  scratch.gap.gap_ms = 0.0;

  if (exec_pick.plan == nullptr) {
    if (refusal_detail && refusal_detail->empty()) {
      for (const auto& ev : scratch.evaluated) {
        if (!ev.missing.empty()) {
          *refusal_detail = ev.missing;
          break;
        }
      }
    }
    return exec_pick;
  }

  copy_plan_in_place(scratch.owned_chosen_plan, *exec_pick.plan);
  exec_pick.plan = &scratch.owned_chosen_plan;

  if (bundle.opt_prices.has_value()) {
    PickedPlan opt_pick = flyx::plan::pick_offload_plan(*bundle.opt_prices, key, split, bundle.opt_scratch, session_kv);
    scratch.gap.known = opt_pick.plan &&
        std::all_of(bundle.opt_scratch.evaluated.begin(), bundle.opt_scratch.evaluated.end(),
                    [](const auto& ev) { return ev.ok; });
    if (opt_pick.plan != nullptr) {
      copy_plan_in_place(scratch.owned_optimal_plan, *opt_pick.plan);
      scratch.optimal_total_ms = opt_pick.total_ms;
      scratch.optimal_move_out_ms = opt_pick.move_out_ms;
      scratch.optimal_pass_ms = opt_pick.pass_ms;
      scratch.optimal_move_back_ms = opt_pick.move_back_ms;
      exec_pick.optimal_plan = &scratch.owned_optimal_plan;
      exec_pick.optimal_total_ms = opt_pick.total_ms;

      const size_t opt_idx = size_t(std::max(0, bundle.opt_scratch.picked_candidate_index));
      scratch.optimal_picked = true;
      scratch.optimal_from_executable = opt_idx < bundle.opt_from_exec.size() && bundle.opt_from_exec[opt_idx] != 0;
      if (opt_idx < bundle.opt_layouts.size()) {
        assign_string_vec_in_place(scratch.gap.missing_actions, bundle.opt_layouts[opt_idx].missing_abilities);
      }
      const auto& miss_acts = scratch.gap.missing_actions;
      const bool differs = !same_plan_layout(scratch.owned_chosen_plan, scratch.owned_optimal_plan);
      const double raw_gap = exec_pick.total_ms - opt_pick.total_ms;
      if ((raw_gap > 1e-12 || !miss_acts.empty()) && (differs || !miss_acts.empty())) {
        scratch.gap.has_gap = true;
        scratch.gap.executable_total_ms = exec_pick.total_ms;
        scratch.gap.optimal_total_ms = opt_pick.total_ms;
        scratch.gap.gap_ms = std::max(0.0, raw_gap);
        copy_plan_in_place(scratch.gap.optimal_plan, scratch.owned_optimal_plan);
        exec_pick.gap = &scratch.gap;
      }
    } else if (refusal_detail) {
      for (const auto& ev : bundle.opt_scratch.evaluated) {
        if (!ev.missing.empty()) {
          *refusal_detail = ev.missing;
          break;
        }
      }
    }
  } else if (refusal_detail) {
    *refusal_detail = bundle.optimal_missing;
  }

  if (bundle.exec_prices->domain.collect_trace) {
    record_generated_traces(bundle, scratch, scratch);
    if (std::any_of(scratch.generated_layouts.begin(), scratch.generated_layouts.end(),
                    [](const auto& layout) { return layout.optimal && !layout.priced_ok; })) {
      scratch.gap.known = false;
    }
  }
  if (!scratch.gap.known) {
    scratch.gap.has_gap = false;
    exec_pick.optimal_plan = nullptr;
    exec_pick.optimal_total_ms = 0.0;
    exec_pick.gap = &scratch.gap;
  }
  return exec_pick;
}

}  // namespace

std::optional<PlanPrices> build_request_prefill_prices(const PlanPrices& base, const PlanFacts& facts,
                                                       const OffloadPlan& opened, int64_t device_room,
                                                       const WorkKey& key, const SplitInput& split,
                                                       SessionKvState session_kv) {
  if (!base.lookup_pricer || !base.lookup_moves) return std::nullopt;
  auto layouts = LayoutGenerator::prefill_loans(facts, opened, device_room, key, split, session_kv);
  if (layouts.empty()) return std::nullopt;

  // Preserve the opened plan's KV and independent traffic. Its expert counts and move bills are replaced below.
  PlanTrafficOverlay home;
  for (size_t i = 0; i < base.overlays.size(); ++i) {
    if (base.candidates[i].layers == opened.layers && !base.overlays[i].is_load_candidate) {
      home = base.overlays[i];
      break;
    }
  }
  PlanState current;
  current.residency = base.baked.residency;
  current.session_kv = session_kv;
  current.cached_graph_plans = base.baked.cached_graph_plans;
  const auto& pricer = *base.lookup_pricer;
  const auto& mover = *base.lookup_moves;
  const auto memory = std::span<const PlanLayerMemory>(facts.memory.layers);
  auto traffic = [&](const OffloadPlan& placement) {
    PlanTrafficOverlay bill = home;
    bill.outward_quote = {};
    bill.return_quote = {};
    for (auto& layer : bill.layer_overlays) {
      layer.resident_experts = placement.layers[size_t(layer.layer)].resident_experts;
    }
    for (size_t l = 0; l < memory.size(); ++l) {
      if (!opened.layers[l].dense_on_device || placement.layers[l].dense_on_device) continue;
      auto it = std::find_if(bill.layer_overlays.begin(), bill.layer_overlays.end(),
                             [l](const auto& layer) { return layer.layer == int(l); });
      if (it == bill.layer_overlays.end()) {
        it = bill.layer_overlays.insert(bill.layer_overlays.end(), LayerTrafficOverlay{});
        it->layer = int(l);
      }
      it->weight_upload_bytes = memory[l].direct_weight_access && memory[l].kind == interfaces::LayerKind::embed
                                   ? memory[l].embed_row_bytes : double(memory[l].dense_bytes);
      it->weight_pageable_host = memory[l].dense_host_class == HostMemoryClass::pageable;
    }
    return bill;
  };
  const int context_end = int(session_kv.get(key.session).filled) + key.rows;
  const auto mix = decode_rounds(facts);
  const bool bootstrap_verify = facts.decode_retry_budget_fraction.has_value() &&
      facts.memory.decode_draft_cap_rows > 1 && !has_measured_verify_rounds(facts);
  std::vector<std::pair<std::vector<LayerPlan>, std::optional<double>>> decode_prices;
  auto decode_time = [&](const OffloadPlan& placement) -> std::optional<double> {
    if (split.expected_decode_tokens <= 0) return 0.0;
    for (const auto& [layers, ms] : decode_prices)
      if (placement.layers == layers) return ms;
    auto& result = decode_prices.emplace_back(placement.layers, std::nullopt).second;
    OffloadPlan round;
    round.layers = placement.layers;
    const auto bill = traffic(round);
    auto round_time = [&](int width) -> std::optional<double> {
      const auto measured = std::find_if(facts.decode_round_measurements.begin(), facts.decode_round_measurements.end(),
          [&](const DecodeRoundMeasurement& m) {
            return m.samples >= 2 && m.round_width == width && m.highest_context >= context_end &&
                   m.layers == placement.layers;
          });
      if (measured != facts.decode_round_measurements.end()) return measured->max_ms;
      const PassShape pass{context_end, width, WorkPhase::decode};
      round.rows_per_pass = width;
      const auto price = pricer.pass_time(round, pass, nullptr, &bill);
      if (!price.ok || !price.proven) return std::nullopt;
      return price.ms;
    };
    if (bootstrap_verify) {
      const auto plain = round_time(1);
      const auto verify = round_time(facts.memory.decode_draft_cap_rows);
      if (!plain || !verify || !(*verify > 0)) return result;
      // Until a drafter has acceptance evidence, budget one initial trial,
      // one accepted token per verify, and the controller's plain-time credit
      // for retry rounds. Every trial pays its measured multi-row stage price.
      const double tokens = split.expected_decode_tokens;
      const double paid_retries = std::floor((tokens - 1) * *plain * *facts.decode_retry_budget_fraction / *verify);
      const double drafted = std::clamp(1.0 + paid_retries, 1.0, tokens);
      result = (tokens - drafted) * *plain + drafted * *verify;
      return result;
    }
    double time = 0;
    uint64_t accepted = 0;
    for (const auto& entry : mix) {
      if (entry.round_width <= 0 || !entry.accepted_tokens) continue;
      const auto delay = round_time(entry.round_width);
      if (!delay) return result;
      time += *delay * double(entry.rounds);
      accepted += entry.accepted_tokens;
    }
    if (accepted) result = time * split.expected_decode_tokens / double(accepted);
    return result;
  };
  const auto home_decode = decode_time(opened);
  auto filled = opened;
  if (split.expected_decode_tokens > 0)
    filled.layers = fill_decode_expert_room(facts, opened, device_room > 0 ? uint64_t(device_room) : 0);
  const auto filled_decode = filled.layers != opened.layers ? decode_time(filled) : std::nullopt;
  auto uniform = opened;
  if (split.expected_decode_tokens > 0) uniform.layers = uniform_decode_expert_layout(facts, opened, device_room);
  const auto uniform_decode = !uniform.layers.empty() && (split.uniform_decode_experts ||
      (uniform.layers != filled.layers && uniform.layers != opened.layers)) ? decode_time(uniform) : std::nullopt;
  std::vector<OffloadPlan> plans;
  std::vector<PlanTrafficOverlay> overlays;
  if (!split.uniform_decode_experts) {
    plans = base.candidates;
    overlays = base.overlays;
  }
  overlays.resize(plans.size());
  for (size_t i = 0; i < plans.size(); ++i) {
    overlays[i].use_baked_move_bill = true;
    if (home_decode) plans[i].expected_decode_ms = *home_decode;
  }
  for (auto& loan : layouts) {
    auto& prefill = loan.plan;
    PlanTrafficOverlay bill = traffic(prefill);
    bill.workspace_bytes = loan.workspace_bytes;
    bill.evict_bytes = 0;
    for (const auto& step : prefill.moves_before.steps) {
      if (step.action == MoveStep::Action::drop_experts) bill.evict_bytes += step.bytes;
    }
    bill.reload_bytes = 0;
    bill.return_evict_bytes = 0;
    bill.return_reload_bytes = bill.evict_bytes;
    bill.return_fence_bytes = bill.evict_bytes;
    bill.invalidates_graph = bill.return_invalidates_graph = false;
    if (prefill.sub_rows && split.expected_decode_tokens > 0 && home_decode &&
        (prefill.layers != opened.layers || filled_decode || uniform_decode)) {
      auto to_residency = [](const std::vector<LayerPlan>& layers) {
        std::vector<LayerResidency> result;
        for (const auto& layer : layers) result.push_back({layer.dense_on_device, layer.resident_experts, 0});
        return result;
      };
      auto offer_decode = [&](const OffloadPlan& round, double cost) {
        const auto restore_moves = build_moves_after(round.layers, to_residency(opened.layers), facts,
                                                      false, 0, false);
        const auto restore = mover.price_move_list(restore_moves, facts, current, nullptr, false, false);
        if (!restore.ok || !restore.proven) return;
        auto offer = prefill;
        offer.decode_layers = round.layers;
        offer.expected_decode_ms = cost;
        offer.post_decode_restore_ms = restore.ms;
        offer.moves_after = build_moves_after(prefill.layers, to_residency(round.layers), facts, true,
                                              loan.workspace_bytes, false);
        plans.push_back(std::move(offer));
        overlays.push_back(bill);
      };
      if (uniform_decode) offer_decode(uniform, *uniform_decode);
      if (split.uniform_decode_experts) continue;
      if (filled_decode) offer_decode(filled, *filled_decode);
      if (const auto stay = prefill.layers != opened.layers ? decode_time(prefill) : std::nullopt) {
        offer_decode(prefill, *stay);
        OffloadPlan partial = prefill;
        // A sparse return restores independently profitable items. Rank those
        // items by their measured decode savings per byte of the return.
        struct ReturnItem { MoveStep step; double score; };
        std::vector<ReturnItem> profitable;
        auto restore = [&](OffloadPlan& plan, const MoveStep& step) {
          for (size_t l = 0; l < plan.layers.size(); ++l) {
            if (int(l) != step.layer && memory[l].shared_residency_layer != step.layer) continue;
            if (step.action == MoveStep::Action::bring_in_dense_layer)
              plan.layers[l].dense_on_device = opened.layers[l].dense_on_device;
            else
              plan.layers[l].resident_experts = opened.layers[l].resident_experts;
          }
        };
        for (const auto& step : prefill.moves_after.steps) {
          if (step.action != MoveStep::Action::bring_in_dense_layer &&
              step.action != MoveStep::Action::bring_in_experts) continue;
          OffloadPlan trial = prefill;
          restore(trial, step);
          const auto time = decode_time(trial);
          if (!time || !step.bytes) continue;
          const auto transfer = mover.price_move_list(MoveList{{step}}, facts, current, nullptr, false, false);
          if (transfer.ok && transfer.proven && *stay - *time > transfer.ms)
            profitable.push_back({step, (*stay - *time - transfer.ms) / double(step.bytes)});
        }
        std::stable_sort(profitable.begin(), profitable.end(), [](const ReturnItem& a, const ReturnItem& b) {
          return a.score > b.score;
        });
        for (const auto& item : profitable) restore(partial, item.step);
        if (partial.layers != prefill.layers && partial.layers != opened.layers)
          if (const auto time = decode_time(partial)) offer_decode(partial, *time);
      }
    }
    if (split.uniform_decode_experts) continue;
    if (home_decode) prefill.expected_decode_ms = *home_decode;
    plans.push_back(std::move(prefill));
    overlays.push_back(std::move(bill));
  }
  PlanDomain domain = base.domain;
  domain.compile_hot_decode = false;
  return PlanPrices::build(domain, plans, overlays, *base.lookup_pricer, *base.lookup_moves, base.lookup_chooser,
                           nullptr, "request_prefill", nullptr, {}, {}, nullptr, &facts, &current);
}

void trace_optimal_prefill_loans(const PlanPrices& base, const PlanFacts& facts, const OffloadPlan& opened,
                                int64_t device_room, const WorkKey& key, const SplitInput& split,
                                SessionKvState session_kv, PickScratch& scratch) {
  if (!base.lookup_pricer || !base.lookup_moves) return;
  using Mode = LayoutGenerator::SolveMode;
  const auto layouts = LayoutGenerator::prefill_loans(facts, opened, device_room, key, split, session_kv, Mode::optimal);
  PlanState state;
  state.residency = base.baked.residency;
  state.session_kv = session_kv;
  state.cached_graph_plans = base.baked.cached_graph_plans;
  const auto& move = *base.lookup_moves;
  const auto& pricer = *base.lookup_pricer;
  for (const auto& layout : layouts) {
    if (layout.missing_abilities.empty()) continue;
    auto& trace = scratch.generated_layouts.emplace_back();
    trace.request_layout = layout.plan;
    trace.optimal = true;
    trace.width = layout.width;
    trace.order = layout.order;
    trace.missing_abilities = layout.missing_abilities;
    trace.resident_dense_layers = plan_dense_layer_count(layout.plan);
    for (const auto& layer : layout.plan.layers) trace.resident_experts_total += layer.resident_experts;
    PlanTrafficOverlay bill;
    for (size_t l = 0; l < opened.layers.size(); ++l) {
      if (!opened.layers[l].dense_on_device || layout.plan.layers[l].dense_on_device) continue;
      auto& layer = bill.layer_overlays.emplace_back();
      layer.layer = int(l);
      layer.weight_upload_bytes = double(facts.memory.layers[l].dense_bytes);
      layer.weight_pageable_host = facts.memory.layers[l].dense_host_class == HostMemoryClass::pageable;
      trace.stream_bytes += facts.memory.layers[l].dense_bytes;
    }
    const auto move_out = move.price_move_list(layout.plan.moves_before, facts, state, &layout.plan, false, true,
                                                nullptr, &trace.move_out_parts);
    const auto move_back = move.price_move_list(layout.plan.moves_after, facts, state, nullptr, false, true,
                                                 nullptr, &trace.move_back_parts);
    if (!move_out.ok || !move_back.ok) {
      trace.missing = !move_out.ok ? move_out.missing : move_back.missing;
      continue;
    }
    const PrecomputedMove precomputed{true, move_out.proven && move_back.proven, move_out.ms, move_back.ms,
                                      move_out.noise_ms, move_back.noise_ms, {}};
    const auto price = price_detailed(base.baked, layout.plan, key, session_kv, pricer, move, split.rules, false,
                                       &bill, nullptr, nullptr, &precomputed);
    trace.priced_ok = price.total.ok && price.total.proven;
    trace.missing = price.total.missing;
    trace.total_ms = price.total.ms;
    trace.move_out_ms = price.move_out_ms;
    trace.pass_ms = price.pass_ms;
    trace.move_back_ms = price.move_back_ms;
  }
}

struct OffloadPlanner::Impl {
  Options opts;
  FactsStateStamp stamp;
  uint64_t builds = 0;
  BakedState baked;
  std::optional<TimeSource> time;
  std::optional<PassPricer> pricer_single;
  std::optional<PassPricer> pricer_fused;
  std::optional<MoveCost> move_cost;
  static constexpr size_t kCacheSlots = 16;
  std::array<BuiltDualPrices, kCacheSlots> cache;
  BuiltDualPrices uncached_bundle;
  uint64_t lru_clock = 0;
  std::string last_missing;

  explicit Impl(Options o) : opts(o) {}

  void ensure_base(const PlanFacts& facts, const PlanState& state) {
    if (stamp.matches(facts, state, opts)) return;
    stamp.capture(facts, state, opts);
    ++builds;
    baked = make_baked_state(facts, state);
    time.emplace(facts.speed_table, BatchKind::single);
    pricer_single.emplace(make_pricer_for_facts(baked, facts, BatchKind::single));
    pricer_fused.emplace(make_pricer_for_facts(baked, facts, BatchKind::fused_decode));
    move_cost.emplace(*time);
    for (auto& c : cache) c.valid = false;
    lru_clock = 0;
  }

  BuiltDualPrices* find_or_build(const PlanFacts& facts, const PlanState& state, const WorkKey& key,
                                 const SplitInput& split) {
    const PassPricer& pricer = (key.kind == BatchKind::fused_decode) ? *pricer_fused : *pricer_single;
    if (split.cuts.empty()) {
      const int64_t filled = key.kind == BatchKind::single ? state.session_kv.get(key.session).filled : 0;
      // With no cuts or fresh-tail rule, candidate layout costs depend on
      // pass widths. Lookup still prices the actual context on a cache hit.
      const int64_t context_tag = (opts.collect_trace || split.rules.fresh_last >= 0)
                                      ? filled
                                      : (split.decode_round ? 0 : filled % std::max(1, split.rules.align));
      const size_t traced_requests = opts.collect_trace ? key.requests.size() : 0;
      const int domain_ctx = make_domain(facts, key, state.session_kv, opts).ctx_max;
      auto same_traced_requests = [&](const BuiltDualPrices& c) {
        if (c.traced_requests != traced_requests) return false;
        for (size_t i = 0; i < traced_requests; ++i) {
          if (!(c.requests[i] == key.requests[i]) ||
              !(c.session_kv[i] == state.session_kv.get(key.requests[i].session))) return false;
        }
        return true;
      };
      for (auto& c : cache) {
        if (c.valid && c.kind == key.kind && c.key_rows_tag == key.rows && c.context_tag == context_tag &&
            c.split == split && c.exec_prices->domain.ctx_max >= domain_ctx && same_traced_requests(c)) {
          c.lru = ++lru_clock;
          return &c;
        }
      }
      size_t victim = 0;
      for (size_t i = 0; i < cache.size(); ++i) {
        if (!cache[i].valid) {
          victim = i;
          break;
        }
        if (cache[i].lru < cache[victim].lru) victim = i;
      }
      auto& c = cache[victim];
      c.key_rows_tag = key.rows;
      c.context_tag = context_tag;
      c.split = split;
      c.traced_requests = traced_requests;
      for (size_t i = 0; i < traced_requests; ++i) {
        c.requests[i] = key.requests[i];
        c.session_kv[i] = state.session_kv.get(key.requests[i].session);
      }
      c.lru = ++lru_clock;
      build_dual_prices_bundle(facts, state, baked, pricer, *move_cost, key, split, opts, c);
      return &c;
    }

    build_dual_prices_bundle(facts, state, baked, pricer, *move_cost, key, split, opts, uncached_bundle);
    return &uncached_bundle;
  }
};

const char* OffloadPlanner::implementation_name() { return "offload_planner_cached_plan_prices"; }

OffloadPlanner::OffloadPlanner() : impl_(std::make_unique<Impl>(Options{})) {}
OffloadPlanner::OffloadPlanner(Options options) : impl_(std::make_unique<Impl>(options)) {}
OffloadPlanner::~OffloadPlanner() = default;
OffloadPlanner::OffloadPlanner(OffloadPlanner&&) noexcept = default;
OffloadPlanner& OffloadPlanner::operator=(OffloadPlanner&&) noexcept = default;

void OffloadPlanner::invalidate_cache() noexcept {
  if (impl_) {
    impl_->stamp.valid = false;
    for (auto& c : impl_->cache) c.valid = false;
  }
}

uint64_t OffloadPlanner::cache_builds() const noexcept { return impl_ ? impl_->builds : 0; }

const std::string& OffloadPlanner::last_missing_detail() const noexcept {
  static const std::string kEmpty;
  return impl_ ? impl_->last_missing : kEmpty;
}

const OffloadPlanner::Options& OffloadPlanner::options() const noexcept {
  static const Options kDefault;
  return impl_ ? impl_->opts : kDefault;
}

void OffloadPlanner::init_scratch(const PlanFacts& facts, PickScratch& scratch) {
  const size_t n_widths =
      std::max<size_t>(16, facts.abilities.kernel_widths.size() + facts.abilities.graph_widths.size() + 4);
  const size_t n_orders = std::max<size_t>(2, facts.abilities.supported_orders.size());
  const size_t max_cand = n_widths * n_orders;
  const size_t n_layers = std::max<size_t>(1, facts.memory.layers.size());
  size_t max_experts = 0;
  for (const auto& lm : facts.memory.layers) {
    max_experts = std::max(max_experts, size_t(std::max(0, lm.experts)));
  }
  const int max_ctx = std::max(1, facts.memory.max_ctx);
  const size_t max_passes = std::max<size_t>(64, size_t(max_ctx));
  scratch.reserve(max_cand, n_widths, max_passes, n_layers, max_experts, 16,
                  size_t(std::max(1, facts.memory.weight_buffer_slots)), 1, 0, 32);
  if (scratch.generated_layouts.capacity() < max_cand * 2) {
    scratch.generated_layouts.reserve(max_cand * 2);
  }
}

PickedPlan OffloadPlanner::pick_offload_plan(const PlanFacts& facts, const PlanState& state, const WorkKey& key,
                                             const SplitInput& split, PickScratch& scratch) const {
  if (!impl_) return PickedPlan{nullptr, NoPlanReason::no_table, OptimalityStatus::none};
  impl_->last_missing.clear();

  const NoPlanReason key_err = validate_work_key(facts, key, state.session_kv, &impl_->last_missing);
  if (key_err != NoPlanReason::none) {
    return PickedPlan{nullptr, key_err, OptimalityStatus::none};
  }
  if (facts.memory.layers.empty()) {
    impl_->last_missing = "PlanFacts.memory.layers is empty";
    return PickedPlan{nullptr, NoPlanReason::no_table, OptimalityStatus::none};
  }

  impl_->ensure_base(facts, state);
  BuiltDualPrices* bundle = impl_->find_or_build(facts, state, key, split);
  return run_dual_lookup(*bundle, key, state.session_kv, split, scratch, &impl_->last_missing);
}

PickedPlan OffloadPlanner::solve_from_scratch(const PlanFacts& facts, const PlanState& state, const WorkKey& key,
                                                const SplitInput& split, PickScratch& scratch,
                                                std::string* refusal_detail, Options options) {
  const NoPlanReason key_err = validate_work_key(facts, key, state.session_kv, refusal_detail);
  if (key_err != NoPlanReason::none) {
    return PickedPlan{nullptr, key_err, OptimalityStatus::none};
  }
  if (facts.memory.layers.empty()) {
    if (refusal_detail) *refusal_detail = "PlanFacts.memory.layers is empty";
    return PickedPlan{nullptr, NoPlanReason::no_table, OptimalityStatus::none};
  }

  const BakedState baked = make_baked_state(facts, state);
  const TimeSource time(facts.speed_table, key.kind);
  const PassPricer pricer = make_pricer_for_facts(baked, facts, key.kind);
  const MoveCost moves(time);

  BuiltDualPrices bundle;
  build_dual_prices_bundle(facts, state, baked, pricer, moves, key, split, options, bundle);
  return run_dual_lookup(bundle, key, state.session_kv, split, scratch, refusal_detail);
}

}  // namespace flyx::plan
