// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan trace (2D offload, Section 8 R5): definitions. See plan_trace.h.
#include "core/plan/plan_trace.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace flyx::plan {
namespace {

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 2);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
          out += buf;
        } else {
          out += c;
        }
        break;
    }
  }
  return out;
}

std::string num(double v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.6g", v);
  return buf;
}

std::string plan_json(const OffloadPlan& p) {
  char buf[256];
  std::snprintf(
      buf, sizeof(buf),
      "{\"dense_layers\":%d,\"min_resident_experts\":%d,\"max_resident_experts\":%d,\"rows_per_pass\":%d,"
      "\"cold_path\":%d,\"order\":%d,\"own_row_buffers\":%s,\"moves_before\":%zu,\"moves_after\":%zu}",
      plan_dense_layer_count(p), plan_min_resident_experts(p), plan_max_resident_experts(p), p.rows_per_pass,
      int(plan_cold_path(p)), int(p.order), p.own_row_buffers ? "true" : "false", p.moves_before.steps.size(),
      p.moves_after.steps.size());
  return buf;
}

std::string string_array_json(const std::vector<std::string>& items) {
  std::string out = "[";
  for (size_t i = 0; i < items.size(); ++i) {
    if (i) out += ",";
    out += "\"" + json_escape(items[i]) + "\"";
  }
  out += "]";
  return out;
}

}  // namespace

std::vector<std::string> candidate_assumed_values(const PlanPrices& prices, const OffloadPlan* plan,
                                                  int merged_index, int candidate_index) {
  std::span<const interfaces::LayerPlacementInput> inputs;
  if (merged_index >= 0 && size_t(merged_index) < prices.merged_candidates.size()) {
    inputs = prices.merged_candidates[size_t(merged_index)].layer_inputs;
  } else if (candidate_index >= 0 && size_t(candidate_index) < prices.raw_layer_inputs.size()) {
    inputs = prices.raw_layer_inputs[size_t(candidate_index)];
  } else if (plan != nullptr) {
    for (const auto& mc : prices.merged_candidates) {
      if (mc.plan == *plan) {
        inputs = mc.layer_inputs;
        break;
      }
    }
    if (inputs.empty()) {
      const size_t n = std::min(prices.candidates.size(), prices.raw_layer_inputs.size());
      for (size_t i = 0; i < n; ++i) {
        if (prices.candidates[i] == *plan) {
          inputs = prices.raw_layer_inputs[i];
          break;
        }
      }
    }
  }
  bool has_hybrid_share = false;
  bool has_proj_split = false;
  for (const auto& li : inputs) {
    if (li.cold_path == interfaces::ColdExpertPath::gpu_and_cpu && !li.cpu_cold_share.has_value()) {
      has_hybrid_share = true;
    }
    if (li.cold_access_mode == interfaces::ColdExpertAccessMode::staged_projection_hold &&
        (li.staged_gate_bytes < 0.0 || li.staged_down_bytes < 0.0 ||
         (li.separate_gate_up && li.staged_up_bytes < 0.0))) {
      has_proj_split = true;
    }
    if (has_hybrid_share && has_proj_split) break;
  }
  std::vector<std::string> out;
  if (has_hybrid_share) out.emplace_back("assumed hybrid share 0.5");
  if (has_proj_split) out.emplace_back("assumed projection bytes 1/3 split");
  return out;
}

std::string format_prices_built_trace(const PlanPrices& prices, double build_ms) {
  std::string j = "{\"type\":\"prices_built\"";
  j += ",\"reason\":\"" + json_escape(prices.reason) + "\"";
  j += ",\"kind\":\"" + std::string(prices.domain.kind == BatchKind::single ? "single" : "fused_decode") + "\"";
  j += ",\"domain\":{\"rows_max\":" + std::to_string(prices.domain.rows_max) +
       ",\"ctx_max\":" + std::to_string(prices.domain.ctx_max) + "}";
  j += ",\"build_epoch\":" + std::to_string(prices.build_epoch);
  j += ",\"memory_bytes\":" + std::to_string(prices.memory_bytes());
  // Baked state.
  j += ",\"baked\":{\"residency\":[";
  for (size_t i = 0; i < prices.baked.residency.size(); ++i) {
    if (i) j += ",";
    const auto& r = prices.baked.residency[i];
    j += "{\"dense_on_device\":" + std::string(r.dense_on_device ? "true" : "false") +
         ",\"resident_experts\":" + std::to_string(r.resident_experts) +
         ",\"kv_device_positions\":" + std::to_string(r.kv_device_positions) +
         ",\"copy_on_device\":" + std::string(r.copy_on_device ? "true" : "false") + "}";
  }
  j += "],\"session_kv_layouts\":[";
  for (size_t i = 0; i < prices.baked.session_kv_layouts.size(); ++i) {
    if (i) j += ",";
    j += "[";
    for (size_t k = 0; k < prices.baked.session_kv_layouts[i].size(); ++k) {
      if (k) j += ",";
      j += std::to_string(prices.baked.session_kv_layouts[i][k]);
    }
    j += "]";
  }
  j += "],\"memory_table_version\":" + std::to_string(prices.baked.memory_table_version) +
       ",\"speed_table_version\":" + std::to_string(prices.baked.speed_table_version) +
       ",\"cpu_threads\":" + std::to_string(prices.baked.cpu_threads) +
       ",\"drafter_config\":\"" + json_escape(prices.baked.drafter_config) + "\"}";
  // Seam implementation names.
  j += ",\"seams\":{\"work_key\":\"" + json_escape(prices.seams.work_key) +
       "\",\"layout_generator\":\"" + json_escape(prices.seams.layout_generator) +
       "\",\"layer_inputs\":\"" + json_escape(prices.seams.layer_inputs) +
       "\",\"split_passes\":\"" + json_escape(prices.seams.split_passes) +
       "\",\"pricer\":\"" + json_escape(prices.seams.pricer) +
       "\",\"time_source\":\"" + json_escape(prices.seams.time_source) +
       "\",\"expert_touch\":\"" + json_escape(prices.seams.expert_touch) +
       "\",\"move_cost\":\"" + json_escape(prices.seams.move_cost) +
       "\",\"choose\":\"" + json_escape(prices.seams.choose) +
       "\",\"prices\":\"" + json_escape(prices.seams.prices) + "\"}";
  // Merged candidates (single: merged_candidates; fused_decode: fused_unchanged_by_rows + fused_move_by_rows).
  j += ",\"merged_candidates\":[";
  if (!prices.merged_candidates.empty()) {
    for (size_t i = 0; i < prices.merged_candidates.size(); ++i) {
      if (i) j += ",";
      const auto& mc = prices.merged_candidates[i];
      j += "{\"canonical_index\":" + std::to_string(mc.canonical_index) +
           ",\"program_id\":" + std::to_string(mc.program_id) +
           ",\"effective_w\":" + std::to_string(mc.effective_w) +
           ",\"plan\":" + plan_json(mc.plan) +
           ",\"move_out_ms\":" + num(mc.move.move_out_ms) +
           ",\"move_back_ms\":" + num(mc.move.move_back_ms) +
           ",\"merged_from\":[";
      for (size_t k = 0; k < mc.merged_from_indices.size(); ++k) {
        if (k) j += ",";
        j += std::to_string(mc.merged_from_indices[k]);
      }
      const auto assumed = candidate_assumed_values(prices, &mc.plan, int(i), mc.canonical_index);
      j += "],\"uses_assumed_values\":" + std::string(assumed.empty() ? "false" : "true") +
           ",\"assumed_values\":" + string_array_json(assumed) + "}";
    }
  } else if (prices.domain.kind == BatchKind::fused_decode) {
    bool first = true;
    auto emit_fused_entry = [&](const FusedCandidateEntry& fe) {
      if (!first) j += ",";
      first = false;
      const auto assumed = candidate_assumed_values(prices, &fe.plan, -1, fe.source_candidate_index);
      j += "{\"canonical_index\":" + std::to_string(fe.source_candidate_index) +
           ",\"program_id\":-1"
           ",\"effective_w\":" + std::to_string(fe.plan.rows_per_pass) +
           ",\"plan\":" + plan_json(fe.plan) +
           ",\"move_out_ms\":" + num(fe.move.move_out_ms) +
           ",\"move_back_ms\":" + num(fe.move.move_back_ms) +
           ",\"merged_from\":[" + std::to_string(fe.source_candidate_index) +
           "],\"uses_assumed_values\":" + std::string(assumed.empty() ? "false" : "true") +
           ",\"assumed_values\":" + string_array_json(assumed) + "}";
    };
    for (int r = 1; r <= FLYX_MAX_ROWS; ++r) {
      for (const auto& fe : prices.fused_unchanged_by_rows[size_t(r)]) emit_fused_entry(fe);
      for (const auto& fe : prices.fused_move_by_rows[size_t(r)]) emit_fused_entry(fe);
    }
  }
  j += "]";
  // Interned programs, execution-signature classes, run forms, certified pieces / prefix, and tail coverage.
  j += ",\"programs\":[";
  for (size_t i = 0; i < prices.programs.size(); ++i) {
    if (i) j += ",";
    const auto& pr = prices.programs[i];
    j += "{\"program_id\":" + std::to_string(pr.program_id) +
         ",\"fenced_scalar\":" + std::string(pr.is_fenced_scalar ? "true" : "false") +
         ",\"signature_classes\":[";
    for (size_t c = 0; c < pr.classes.size(); ++c) {
      if (c) j += ",";
      j += "{\"class_id\":" + std::to_string(pr.classes[c].class_id) +
           ",\"representative_layer\":" + std::to_string(pr.classes[c].representative_layer) +
           ",\"layer_count\":" + std::to_string(pr.classes[c].layer_count) + "}";
    }
    j += "],\"width_profiles\":[";
    for (size_t wi = 0; wi < pr.width_profiles.size(); ++wi) {
      if (wi) j += ",";
      const auto& wp = pr.width_profiles[wi];
      j += "{\"width\":" + std::to_string(wp.width) +
           ",\"run_form\":\"" + run_form_name(wp.form) +
           "\",\"min_pass_ms\":" + num(wp.min_pass_ms) +
           ",\"piece_count\":" + std::to_string(wp.pieces.size()) +
           ",\"prefix_len\":" + std::to_string(wp.prefix.prefix_ms.size()) +
           ",\"pieces\":[";
      for (size_t pi = 0; pi < wp.pieces.size(); ++pi) {
        if (pi) j += ",";
        const auto& pc = wp.pieces[pi];
        j += "{\"p_lo\":" + std::to_string(pc.p_lo) + ",\"p_hi\":" + std::to_string(pc.p_hi) +
             ",\"ok\":" + std::string(pc.ok ? "true" : "false") +
             ",\"on_demand\":" + std::string(pc.on_demand ? "true" : "false") +
             ",\"slope\":" + num(pc.slope) + ",\"intercept\":" + num(pc.intercept) +
             ",\"witness_len\":" + std::to_string(pc.witness_nodes.size()) +
             ",\"exposed_transfers\":" + std::to_string(pc.exposed_transfers) +
             ",\"hidden_transfers\":" + std::to_string(pc.hidden_transfers) + "}";
      }
      j += "]}";
    }
    j += "],\"tail_coverage\":[";
    for (size_t ti = 0; ti < pr.tail_coverage.size(); ++ti) {
      if (ti) j += ",";
      const auto& tc = pr.tail_coverage[ti];
      j += "{\"u_lo\":" + std::to_string(tc.u_lo) + ",\"u_hi\":" + std::to_string(tc.u_hi) +
           ",\"rule\":\"" + tail_coverage_kind_name(tc.kind) +
           "\",\"scope\":\"" + json_escape(tc.scope) + "\"}";
    }
    j += "]}";
  }
  j += "]";
  // Series read, with points.
  j += ",\"series\":[";
  for (size_t i = 0; i < prices.series.size(); ++i) {
    if (i) j += ",";
    const auto& s = prices.series[i];
    j += "{\"scope\":\"" + json_escape(s.scope) + "\",\"axis\":\"" + json_escape(s.axis) + "\",\"points\":[";
    for (size_t k = 0; k < s.points.size(); ++k) {
      if (k) j += ",";
      j += "{\"work\":" + num(s.points[k].work) + ",\"min_ms\":" + num(s.points[k].min_ms) +
           ",\"max_ms\":" + num(s.points[k].max_ms) + ",\"samples\":" + std::to_string(s.points[k].sample_count) + "}";
    }
    j += "]}";
  }
  j += "]";
  // Value bases.
  j += ",\"value_bases\":[";
  for (size_t i = 0; i < prices.value_bases.size(); ++i) {
    if (i) j += ",";
    j += "{\"scope\":\"" + json_escape(prices.value_bases[i].scope) +
         "\",\"basis\":\"" + json_escape(prices.value_bases[i].basis) + "\"}";
  }
  j += "]";
  j += ",\"build_ms\":" + num(build_ms);
  j += "}\n";
  return j;
}

std::string format_lookup_trace(const PlanPrices& prices, const WorkKey& key, const SplitInput& split_input,
                                const PickedPlan& picked, const PickScratch& scratch, double lookup_us, SessionKvState session_kv) {
  (void)prices;
  std::string j = "{\"type\":\"lookup\"";
  j += ",\"kind\":\"" + std::string(key.kind == BatchKind::single ? "single" : "fused_decode") + "\"";
  j += ",\"work_key\":{\"rows\":" + std::to_string(key.rows) +
       ",\"context_length\":" + std::to_string(key.kind == BatchKind::single ? session_kv.get(key.session).filled : 0);
  if (key.kind == BatchKind::single) j += ",\"session\":" + std::to_string(key.session);
  if (!key.requests.empty()) {
    j += ",\"requests\":[";
    for (size_t i = 0; i < key.requests.size(); ++i) {
      if (i) j += ",";
      j += "{\"context\":" + std::to_string(session_kv.get(key.requests[i].session).filled) +
           ",\"rows\":" + std::to_string(key.requests[i].rows) +
           ",\"session\":" + std::to_string(key.requests[i].session) + "}";
    }
    j += "]";
  }
  j += "}";
  j += ",\"cuts\":[";
  for (size_t i = 0; i < split_input.cuts.size(); ++i) {
    if (i) j += ",";
    j += std::to_string(split_input.cuts[i]);
  }
  j += "],\"split_runs\":[";
  for (size_t i = 0; i < scratch.winner_split.runs.size(); ++i) {
    if (i) j += ",";
    const auto& r = scratch.winner_split.runs[i];
    j += "{\"start_context\":" + std::to_string(r.start_context) + ",\"width\":" + std::to_string(r.width) +
         ",\"count\":" + std::to_string(r.count) + ",\"group_id\":" + std::to_string(r.group_id) +
         ",\"is_full_width\":" + std::string(r.is_full_width ? "true" : "false") + "}";
  }
  j += "],\"no_plan_reason\":\"" + std::string(no_plan_reason_name(picked.no_plan)) + "\"";
  j += ",\"optimality\":\"" + std::string(optimality_status_name(picked.optimality)) + "\"";
  bool winner_whole_graph = false;
  for (const auto& ev : scratch.evaluated) {
    if (ev.candidate_index == scratch.picked_candidate_index && ev.measured_decode_graph) {
      winner_whole_graph = true;
      break;
    }
  }
  j += ",\"plan\":" + (picked.plan ? plan_json(*picked.plan) : std::string("null"));
  j += ",\"pricing_method\":\"" + std::string(winner_whole_graph ? "whole_graph" : "stage_sum") + "\"";
  if (picked.plan) {
    const bool emb_on = !picked.plan->layers.empty() && picked.plan->layers.front().dense_on_device;
    const bool head_on = picked.plan->layers.size() > 1 && picked.plan->layers.back().dense_on_device;
    uint64_t mb_b = 0, ma_b = 0;
    for (const auto& st : picked.plan->moves_before.steps) mb_b += st.bytes;
    for (const auto& st : picked.plan->moves_after.steps) ma_b += st.bytes;
    j += ",\"embed_on_device\":" + std::string(emb_on ? "true" : "false") +
         ",\"head_on_device\":" + std::string(head_on ? "true" : "false") +
         ",\"moves_before_bytes\":" + std::to_string(mb_b) +
         ",\"moves_after_bytes\":" + std::to_string(ma_b);
  }
  j += ",\"price_parts\":{\"move_out\":" + num(scratch.picked_move_out_ms) +
       ",\"passes\":" + num(scratch.picked_pass_ms) +
       ",\"move_back\":" + num(scratch.picked_move_back_ms) +
       "},\"price\":" + num(scratch.picked_total_ms) +
       ",\"noise_ms\":" + num(scratch.picked_noise_ms);
  j += ",\"critical_path\":{\"exposed_transfers\":" + std::to_string(scratch.winner_exposed_transfers) +
       ",\"hidden_transfers\":" + std::to_string(scratch.winner_hidden_transfers) + "}";
  int priced_total = 0;
  int cp_priced[3] = {0, 0, 0};
  int cp_unpriced[3] = {0, 0, 0};
  int cp_pruned[3] = {0, 0, 0};
  j += ",\"candidates\":[";
  for (size_t i = 0; i < scratch.evaluated.size(); ++i) {
    if (i) j += ",";
    const auto& ev = scratch.evaluated[i];
    if (ev.ok) ++priced_total;
    if (ev.plan) {
      const int cpi = int(plan_cold_path(*ev.plan));
      if (cpi >= 0 && cpi < 3) {
        if (ev.ok) ++cp_priced[cpi];
        else if (ev.pruned) ++cp_pruned[cpi];
        else ++cp_unpriced[cpi];
      }
    }
    j += "{\"candidate_index\":" + std::to_string(ev.candidate_index) +
         ",\"plan\":" + (ev.plan ? plan_json(*ev.plan) : std::string("null")) +
         ",\"ok\":" + std::string(ev.ok ? "true" : "false") +
         ",\"pruned\":" + std::string(ev.pruned ? "true" : "false") +
         ",\"feasible_unpriced\":" + std::string(ev.feasible_unpriced ? "true" : "false") +
         ",\"pricing_method\":\"" + std::string(ev.measured_decode_graph ? "whole_graph" : "stage_sum") + "\"" +
         ",\"lower_bound_ms\":" + num(ev.lower_bound_ms) +
         ",\"total_ms\":" + num(ev.total_ms);
    if (!ev.missing.empty()) {
      j += ",\"missing\":\"" + json_escape(ev.missing) + "\"";
    } else if ((!ev.ok && !ev.pruned) || ev.feasible_unpriced) {
      j += ",\"missing\":\"unmeasured scope\"";
    }
    const auto assumed = candidate_assumed_values(prices, ev.plan, ev.merged_index, ev.candidate_index);
    j += ",\"uses_assumed_values\":" + std::string(assumed.empty() ? "false" : "true") +
         ",\"assumed_values\":" + string_array_json(assumed);
    j += "}";
  }
  j += "],\"candidates_evaluated\":" + std::to_string(scratch.evaluated.size()) +
       ",\"candidates_priced\":" + std::to_string(priced_total) +
       ",\"cold_path_counts\":{\"gpu_reads_ram\":{\"priced\":" + std::to_string(cp_priced[0]) +
       ",\"unpriced\":" + std::to_string(cp_unpriced[0]) + ",\"pruned\":" + std::to_string(cp_pruned[0]) +
       "},\"gpu_and_cpu\":{\"priced\":" + std::to_string(cp_priced[1]) + ",\"unpriced\":" +
       std::to_string(cp_unpriced[1]) + ",\"pruned\":" + std::to_string(cp_pruned[1]) +
       "},\"cpu\":{\"priced\":" + std::to_string(cp_priced[2]) + ",\"unpriced\":" +
       std::to_string(cp_unpriced[2]) + ",\"pruned\":" + std::to_string(cp_pruned[2]) + "}}";
  j += ",\"joins\":[";
  for (size_t i = 0; i < scratch.winner_joins.size(); ++i) {
    if (i) j += ",";
    const auto& jn = scratch.winner_joins[i];
    j += "{\"join_id\":\"" + json_escape(jn.join_id) + "\",\"n\":" + std::to_string(jn.n) +
         ",\"sum_x\":" + num(jn.sum_x) + ",\"sum_y\":" + num(jn.sum_y) +
         ",\"sum_z2\":" + num(jn.sum_z2) + ",\"sum_abs_z\":" + num(jn.sum_abs_z) +
         ",\"last_branch\":\"" + json_escape(jn.last_branch) +
         "\",\"bias_ms\":" + num(jn.bias_ms()) + "}";
  }
  j += "],\"steps_taken\":" + std::to_string(scratch.steps_taken) +
       ",\"op_count\":" + std::to_string(scratch.op_count) +
       ",\"pruned_count\":" + std::to_string(scratch.pruned_count) +
       ",\"lookup_us\":" + num(lookup_us);
  // Dual solve optimal plan, gap record, and generated layouts (Section 3 & 8).
  j += ",\"optimal_plan\":" + (picked.optimal_plan ? plan_json(*picked.optimal_plan) : std::string("null"));
  const bool gap_known = picked.gap ? picked.gap->known : picked.optimal_plan != nullptr;
  j += ",\"optimal_total_ms\":" + (gap_known ? num(picked.optimal_total_ms) : std::string("null"));
  if (picked.optimal_plan) {
    const auto bytes = [](const MoveList& moves) {
      uint64_t sum = 0;
      for (const auto& step : moves.steps) sum += step.bytes;
      return sum;
    };
    const auto uses_ideal = [](const MoveList& moves) {
      return std::any_of(moves.steps.begin(), moves.steps.end(), [](const auto& step) { return step.ideal_pcie; });
    };
    const auto& p = *picked.optimal_plan;
    j += ",\"optimal_moves_before_bytes\":" + std::to_string(bytes(p.moves_before)) +
         ",\"optimal_moves_after_bytes\":" + std::to_string(bytes(p.moves_after)) +
         ",\"optimal_ideal_pcie\":" + std::string(uses_ideal(p.moves_before) || uses_ideal(p.moves_after) ? "true" : "false");
  }
  j += ",\"has_gap\":" + std::string((picked.gap && picked.gap->has_gap) ? "true" : "false");
  j += ",\"gap_status\":\"" + std::string(gap_known ? "known" : "unknown") + "\"";
  j += ",\"gap_ms\":" + (gap_known ? num(picked.gap && picked.gap->has_gap ? picked.gap->gap_ms : 0.0)
                                    : std::string("null"));
  j += ",\"missing_actions\":" +
       (picked.gap ? string_array_json(picked.gap->missing_actions) : std::string("[]"));
  j += ",\"w_star\":" + std::to_string(scratch.w_star);
  const char* balance_label = (scratch.picked_width_balance == 1)
                                  ? "at_w_star"
                                  : (scratch.picked_width_balance == 2
                                         ? "past_w_star"
                                         : (scratch.picked_width_balance < 0 ? "below_w_star" : "none"));
  j += ",\"pick_vs_w_star\":\"" + std::string(balance_label) + "\"";
  j += ",\"compute_saved_ms\":" + num(scratch.balance_compute_saved_ms);
  j += ",\"extra_return_ms\":" + num(scratch.balance_extra_return_ms);
  j += ",\"generated_layouts\":[";
  for (size_t i = 0; i < scratch.generated_layouts.size(); ++i) {
    if (i) j += ",";
    const auto& gl = scratch.generated_layouts[i];
    j += "{\"optimal\":" + std::string(gl.optimal ? "true" : "false") +
         ",\"width\":" + std::to_string(gl.width) +
         ",\"order\":" + std::to_string(int(gl.order)) +
         ",\"resident_dense_layers\":" + std::to_string(gl.resident_dense_layers) +
         ",\"resident_experts_total\":" + std::to_string(gl.resident_experts_total) +
         ",\"embed_on_device\":" + std::string(gl.embed_on_device ? "true" : "false") +
         ",\"head_on_device\":" + std::string(gl.head_on_device ? "true" : "false") +
         ",\"stream_bytes\":" + std::to_string(gl.stream_bytes) +
         ",\"bus_bytes_per_pass\":" + std::to_string(gl.bus_bytes_per_pass) +
         ",\"copy_ring_bytes\":" + std::to_string(gl.copy_ring_bytes) +
         ",\"compute_ms\":" + num(gl.compute_ms) +
         ",\"transfer_ms\":" + (gl.transfer_ms ? num(*gl.transfer_ms) : std::string("null")) +
         ",\"transfer_missing\":\"" + json_escape(gl.transfer_missing) + "\"" +
         ",\"total_ms\":" + num(gl.total_ms) +
         ",\"move_out_ms\":" + num(gl.move_out_ms) +
         ",\"pass_ms\":" + num(gl.pass_ms) +
         ",\"move_back_ms\":" + num(gl.move_back_ms) +
         ",\"priced_ok\":" + std::string(gl.priced_ok ? "true" : "false") +
         ",\"pricing_method\":\"" + std::string(gl.priced_whole_graph ? "whole_graph" : "stage_sum") + "\"" +
         ",\"kept_items\":" + string_array_json(gl.kept_items);
    if (!gl.missing.empty()) j += ",\"missing\":\"" + json_escape(gl.missing) + "\"";
    j += "}";
  }
  j += "]";
  j += "}\n";
  return j;
}

std::string format_refusal_trace(const std::string& what, const std::string& missing,
                                 const std::string& invalidated) {
  return "{\"type\":\"refusal\",\"what\":\"" + json_escape(what) + "\",\"missing\":\"" + json_escape(missing) +
         "\",\"invalidated\":\"" + json_escape(invalidated) + "\"}\n";
}

std::string format_decode_layout_trace(const std::vector<LayerResidency>& res, const DecodeLayoutReport& report,
                                       const PlanFacts& facts) {
  std::string layers = "[";
  for (size_t i = 0; i < res.size(); ++i) {
    int chunks = 0;
    if (i < facts.memory.layers.size()) chunks = facts.memory.layers[i].copy_chunks;
    if (i) layers += ",";
    layers += "{\"dense_on_device\":" + std::string(res[i].dense_on_device ? "true" : "false") +
              ",\"resident_experts\":" + std::to_string(res[i].resident_experts) +
              ",\"kv_device_positions\":" + std::to_string(res[i].kv_device_positions) +
              ",\"copy_on_device\":" + std::string(res[i].copy_on_device ? "true" : "false") +
              ",\"copy_chunks\":" + std::to_string(chunks) + "}";
  }
  layers += "]";
  std::string mix = "[";
  for (size_t i = 0; i < facts.decode_round_mix.size(); ++i) {
    if (i) mix += ",";
    mix += "{\"rows\":" + std::to_string(facts.decode_round_mix[i].round_width) +
           ",\"accepted_tokens\":" + std::to_string(facts.decode_round_mix[i].accepted_tokens) +
           ",\"rounds\":" + std::to_string(facts.decode_round_mix[i].rounds) + "}";
  }
  mix += "]";
  return "{\"type\":\"decode_layout\",\"seam\":\"" + json_escape(report.seam) +
         "\",\"ok\":" + (report.ok ? "true" : "false") +
         ",\"n_layers\":" + std::to_string(facts.memory.layers.size()) + ",\"layers\":" + layers +
         ",\"workspace_bytes\":" + std::to_string(report.reserved_workspace_bytes) +
         ",\"committed_state_bytes\":" + std::to_string(report.reserved_fixed_state_bytes) +
         ",\"vram_budget_bytes\":" + std::to_string(report.vram_budget_bytes) +
         ",\"resident_weight_bytes\":" + std::to_string(report.resident_weight_bytes) +
         ",\"resident_kv_bytes\":" + std::to_string(report.resident_kv_bytes) +
         ",\"resident_copy_bytes\":" + std::to_string(report.resident_copy_bytes) +
         ",\"optimal_copy_bytes\":" + std::to_string(report.optimal_copy_bytes) +
         ",\"copy_prefix_gap\":" + std::string(report.copy_prefix_gap ? "true" : "false") +
         ",\"copy_gap_action\":\"" +
         std::string(report.copy_prefix_gap ? "per_layer_copies" : "") + "\"" +
         ",\"copy_ring_slots\":" + std::to_string(facts.memory.copy_ring_slots) +
         ",\"copy_ring_slot_bytes\":" + std::to_string(facts.memory.copy_ring_slot_bytes) +
         ",\"kv_full_precision_rows\":" + std::to_string(report.kv_full_precision_rows) +
         ",\"kv_full_precision_rows_source\":\"" + json_escape(report.kv_full_precision_rows_source) + "\"" +
         ",\"decode_round_mix\":" + mix +
         ",\"first_load\":" + std::string(report.used_plain_decode_prior ? "true" : "false") + "}\n";
}

std::string format_load_refusal_trace(const std::string& reason) {
  return "{\"type\":\"load_refusal\",\"reason\":\"" + json_escape(reason) + "\"}\n";
}

std::string format_load_admission_trace(const MemoryNeeded::CandidateQuote& winner,
                                          const std::string& kv_source) {
  return "{\"type\":\"load_admission\",\"quote_id\":\"" + json_escape(winner.quote_id) +
         "\",\"candidate_id\":\"" + json_escape(winner.candidate_id) +
         "\",\"gpu_layers\":" + std::to_string(winner.gpu_layers) +
         ",\"gpu_experts_per_layer\":" + std::to_string(winner.gpu_experts_per_layer) +
         ",\"rows_per_pass\":" + std::to_string(winner.rows_per_pass) +
         ",\"device_positions\":" + std::to_string(winner.device_positions) +
         ",\"max_ctx\":" + std::to_string(winner.max_ctx) +
         ",\"kv_full_precision_rows\":" + std::to_string(winner.kv_full_precision_rows) +
         ",\"kv_full_precision_rows_source\":\"" + json_escape(kv_source) + "\"}\n";
}

std::string format_opened_placement_trace(int prefill_align, int prefill_order, int cold_path, int gpu_layers,
                                          int gpu_experts_per_layer, uint64_t model_device_weights,
                                          uint64_t model_device_workspace, const std::string& applied_quote_id,
                                          uint64_t applied_epoch, int kv_full_precision_rows,
                                          const std::string& kv_source) {
  return "{\"type\":\"opened_placement\",\"prefill_align\":" + std::to_string(prefill_align) +
         ",\"prefill_order\":" + std::to_string(prefill_order) +
         ",\"cold_path\":" + std::to_string(cold_path) +
         ",\"gpu_layers\":" + std::to_string(gpu_layers) +
         ",\"gpu_experts_per_layer\":" + std::to_string(gpu_experts_per_layer) +
         ",\"model_device_weights\":" + std::to_string(model_device_weights) +
         ",\"model_device_workspace\":" + std::to_string(model_device_workspace) +
         ",\"applied_quote_id\":\"" + json_escape(applied_quote_id) +
         "\",\"applied_epoch\":" + std::to_string(applied_epoch) +
         ",\"kv_full_precision_rows\":" + std::to_string(kv_full_precision_rows) +
         ",\"kv_full_precision_rows_source\":\"" + json_escape(kv_source) + "\"}\n";
}

std::string format_plan_status_trace(const char* event_type, const std::string& from_cand,
                                     const std::string& to_cand, const std::string& quote_id, uint64_t epoch,
                                     const std::string& reason) {
  return std::string("{\"type\":\"") + (event_type ? event_type : "") + "\",\"from\":\"" + json_escape(from_cand) +
         "\",\"to\":\"" + json_escape(to_cand) + "\",\"quote_id\":\"" + json_escape(quote_id) +
         "\",\"epoch\":" + std::to_string(epoch) + ",\"reason\":\"" + json_escape(reason) + "\"}\n";
}

namespace {

bool stage_id_starts_with(const std::string& id, const char* prefix) {
  const size_t n = std::char_traits<char>::length(prefix);
  return id.size() >= n && id.compare(0, n, prefix) == 0;
}

}  // namespace

BusPriceSummary summarize_bus_price(const PassPricer& pricer, const OffloadPlan& plan,
                                    std::span<const PassShape> passes,
                                    const PlanTrafficOverlay* overlay) {
  BusPriceSummary out;
  if (passes.empty()) {
    out.missing = "unmeasured scope: no passes to summarize";
    return out;
  }
  std::vector<std::vector<interfaces::LayerWork>> work;
  std::string err;
  if (!pricer.build_passes_work(plan, passes, overlay, work, &err)) {
    out.missing = err.empty() ? "unmeasured scope: no layer work for bus summary" : err;
    return out;
  }
  using Device = interfaces::WorkStage::Device;
  for (const auto& pass_work : work) {
    for (const auto& lw : pass_work) {
      for (const auto& st : lw.stages) {
        if (!(st.bytes > 0.0)) continue;
        const bool h2d = (st.device == Device::pcie_h2d);
        const bool d2h = (st.device == Device::pcie_d2h);
        if (h2d) {
          out.total_h2d_bytes += st.bytes;
          const std::string& id = st.stage_id;
          if (stage_id_starts_with(id, "weight_upload") || stage_id_starts_with(id, "moe_cold_h2d") ||
              stage_id_starts_with(id, "moe_hold_") || stage_id_starts_with(id, "moe_prefetch_h2d") ||
              stage_id_starts_with(id, "moe_direct_mapped")) {
            out.bytes.weights_h2d += st.bytes;
          } else if (stage_id_starts_with(id, "kv_host_h2d")) {
            out.bytes.kv_host_h2d += st.bytes;
          } else if (stage_id_starts_with(id, "copy_stage_h2d")) {
            out.bytes.copy_stage_h2d += st.bytes;
          } else if (stage_id_starts_with(id, "refine_fetch_h2d")) {
            out.bytes.refine_fetch_h2d += st.bytes;
          }
          // Other H2D (e.g. attn_h2d CPU-merge return) counts in the
          // direction total only; the six named classes cover Scenario B's
          // dense gpu_reads_ram path exactly.
        } else if (d2h) {
          out.total_d2h_bytes += st.bytes;
          const std::string& id = st.stage_id;
          if (stage_id_starts_with(id, "kv_writeback") || stage_id_starts_with(id, "attn_d2h")) {
            out.bytes.new_kv_d2h += st.bytes;
          }
          // Other D2H (e.g. moe_d2h CPU-path expert input) counts in the
          // direction total only.
        } else if (st.device == Device::host_ram_stage && !stage_id_starts_with(st.stage_id, "weight_")) {
          // Non-weight host staging (pageable KV ring path); weight staging
          // legs bill through their weight_upload H2D stage.
          out.bytes.pageable_ring_h2d += st.bytes;
          out.total_h2d_bytes += 0.0;  // host-RAM staging is not PCIe H2D
        }
      }
    }
  }
  const int n_layers = pricer.baked().layer_count();
  std::vector<ChunkView> chunks;
  chunks.reserve(work.size());
  bool refine_meta_taken = false;
  for (size_t i = 0; i < work.size(); ++i) {
    const PassShape& ps = passes[i];
    chunks.push_back(ChunkView{ps.context_pos, ps.context_pos + ps.rows, ps.rows, &work[i], int(i)});
    // Scenario B refinement trace (Section 3): selected pairs, bound, and
    // the measured mean used, from the same shared selection the price used.
    int64_t span_end = int64_t(ps.context_pos) + int64_t(ps.rows);
    if (!ps.requests.empty()) {
      span_end = 0;
      for (const auto& rq : ps.requests) {
        if (rq.rows > 0) span_end = std::max(span_end, ps.session_kv.get(rq.session).filled + int64_t(rq.rows));
      }
    }
    for (int l = 0; l < n_layers; ++l) {
      const auto pin = pricer.resolved_layer_input(plan, l, overlay);
      if (!pin.has_host_kv_copy || pin.refine_selection.denom <= 0 || pin.refine_selection.kv_heads <= 0 ||
          ps.rows <= 0) {
        continue;
      }
      const double sel_pr = refine_selected_per_row(span_end, pin.refine_selection);
      if (!(sel_pr > 0.0)) continue;
      out.refine_selected_pairs += sel_pr * double(ps.rows);
      out.refine_bound_pairs += sel_pr * double(ps.rows);
      if (!refine_meta_taken) {
        const RefineFetch rf = pricer.rfetch_source().fetch(l, ps.rows, sel_pr);
        if (rf.fetched_per_row >= 0.0) {
          out.refine_fetch_mean_per_row = rf.fetched_per_row;
          out.refine_fetch_sample_units = rf.sample_units;
          out.refine_fetch_kind = rf.kind;
          refine_meta_taken = true;
        }
      }
    }
  }
  ScheduleScratch scratch;
  scratch.reserve(work.size() * size_t(std::max(1, n_layers)) * 8,
                  work.size() * size_t(std::max(1, n_layers)) * 32,
                  size_t(std::max(4, pricer.buffer_count().value_or(2))));
  const PhasePrice priced =
      price_chunks(chunks, plan, pricer.buffer_count(), pricer.filtered_speed(), pricer.series_index(),
                   /*peaks=*/nullptr, passes.front().phase, "bus_summary", "bus_summary",
                   pricer.baked().cpu_threads, /*measured_time_diffs=*/nullptr, &pricer.time_source(), &scratch,
                   /*collect_bounds=*/false, /*precomputed_pkey=*/nullptr, /*collect_trace=*/true,
                   pricer.baked().require_joint_h2d_d2h);
  if (!priced.ok) {
    out.missing = priced.reason.empty() ? "unmeasured scope: bus summary has no price" : priced.reason;
    return out;
  }
  out.h2d_finish_ms = priced.h2d_finish_ms;
  out.gpu_finish_ms = priced.gpu_finish_ms;
  out.ram_mode = priced.ram_contention_mode;
  out.copy_slot_wait_ms = priced.copy_slot_wait_ms;
  out.bidirectional_h2d_d2h = priced.bidirectional_h2d_d2h;
  out.assumes_free_bidirectional_overlap = priced.assumes_free_bidirectional_overlap;
  // Queue vs compute finish from the traced events (mode-independent: under
  // conservative_serialized all RAM users share one clock, so the direction
  // clocks do not advance; the event ends are the observable finishes).
  double ev_h2d_end = 0.0;
  double ev_gpu_end = 0.0;
  for (const auto& ev : priced.events) {
    if (ev.device == Device::pcie_h2d) ev_h2d_end = std::max(ev_h2d_end, ev.end_ms);
    if (ev.device == Device::gpu) ev_gpu_end = std::max(ev_gpu_end, ev.end_ms);
  }
  if (ev_h2d_end > 0.0) out.h2d_finish_ms = ev_h2d_end;
  if (ev_gpu_end > 0.0) out.gpu_finish_ms = ev_gpu_end;
  out.layer_waits_ms.assign(size_t(std::max(0, n_layers)), 0.0);
  double compute_span_lo = 0.0;
  double compute_span_hi = 0.0;
  bool have_compute = false;
  std::vector<double> upload_end(size_t(std::max(0, n_layers)), -1.0);
  std::vector<double> compute_start(size_t(std::max(0, n_layers)),
                                    std::numeric_limits<double>::infinity());
  for (const auto& ev : priced.events) {
    if (ev.layer < 0 || size_t(ev.layer) >= upload_end.size()) continue;
    if (ev.device == Device::pcie_h2d) {
      upload_end[size_t(ev.layer)] = std::max(upload_end[size_t(ev.layer)], ev.end_ms);
    }
    if (ev.device == Device::gpu && ev.end_ms > ev.start_ms) {
      compute_start[size_t(ev.layer)] = std::min(compute_start[size_t(ev.layer)], ev.start_ms);
      if (!have_compute) {
        compute_span_lo = ev.start_ms;
        compute_span_hi = ev.end_ms;
        have_compute = true;
      } else {
        compute_span_lo = std::min(compute_span_lo, ev.start_ms);
        compute_span_hi = std::max(compute_span_hi, ev.end_ms);
      }
    }
  }
  for (size_t l = 0; l < upload_end.size(); ++l) {
    if (upload_end[l] >= 0.0 && compute_start[l] < std::numeric_limits<double>::infinity()) {
      out.layer_waits_ms[l] = std::max(0.0, compute_start[l] - upload_end[l]);
    }
  }
  // Free budget BW x C: marginal H2D rate at the pass's total H2D bytes times
  // the GPU compute span. The rate comes from the same measured series that
  // prices the transfers (pinned; pageable legs are second order here).
  if (have_compute && out.total_h2d_bytes > 0.0) {
    const TransferBound tb = pricer.time_source().pcie_transfer_ms(
        Device::pcie_h2d, HostMemoryClass::pinned, out.total_h2d_bytes, /*collect_basis=*/false);
    if (tb.ok && tb.ms > 0.0) {
      const double rate = out.total_h2d_bytes / tb.ms;
      out.free_budget_bytes = rate * std::max(0.0, compute_span_hi - compute_span_lo);
    }
  }
  out.ok = true;
  return out;
}

}  // namespace flyx::plan
