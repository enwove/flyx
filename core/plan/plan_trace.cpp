// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan trace (2D offload): definitions. See plan_trace.h.
#include "core/plan/plan_trace.h"

#include <cstdio>
#include <string>
#include <vector>

namespace flyx::plan {
namespace {

// Minimal JSON string escaping (candidate IDs are path-safe, but be correct).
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
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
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
  char buf[128];
  std::snprintf(buf, sizeof(buf),
                "{\"experts_per_layer\":%d,\"rows_per_pass\":%d,\"cold_path\":%d,\"order\":%d,\"own_row_buffers\":%s}",
                p.experts_per_layer, p.rows_per_pass, int(p.cold_path), int(p.order),
                p.own_row_buffers ? "true" : "false");
  return buf;
}

}  // namespace

std::string format_table_built_trace(const PlanTable& table, double build_ms) {
  std::string j = "{\"type\":\"table_built\"";
  j += ",\"reason\":\"" + json_escape(table.reason) + "\"";
  j += ",\"kind\":\"" + std::string(table.domain.kind == BatchKind::single ? "single" : "fused_decode") + "\"";
  j += ",\"domain\":{\"rows_max\":" + std::to_string(table.domain.rows_max) +
       ",\"ctx_max\":" + std::to_string(table.domain.ctx_max) + "}";
  j += ",\"k_survivors\":" + std::to_string(table.k_survivors);
  j += ",\"t_price_ms\":" + num(table.domain.t_price_ms);
  j += ",\"shortest_unit_ms\":" + num(table.shortest_unit_ms);
  j += ",\"budget_ms\":" + num(table.budget_ms);
  // Baked state.
  j += ",\"baked\":{\"residency\":[";
  for (size_t i = 0; i < table.baked.residency.size(); ++i) {
    if (i) j += ",";
    const auto& r = table.baked.residency[i];
    j += "{\"dense_on_device\":" + std::string(r.dense_on_device ? "true" : "false") + ",\"resident_experts\":" +
         std::to_string(r.resident_experts) + ",\"kv_device_positions\":" + std::to_string(r.kv_device_positions) + "}";
  }
  j += "],\"session_kv_layouts\":[";
  for (size_t i = 0; i < table.baked.session_kv_layouts.size(); ++i) {
    if (i) j += ",";
    j += "[";
    for (size_t k = 0; k < table.baked.session_kv_layouts[i].size(); ++k) {
      if (k) j += ",";
      j += std::to_string(table.baked.session_kv_layouts[i][k]);
    }
    j += "]";
  }
  j += "],\"memory_table_version\":" + std::to_string(table.baked.memory_table_version) + ",\"speed_table_version\":" +
       std::to_string(table.baked.speed_table_version) + ",\"cpu_threads\":" +
       std::to_string(table.baked.cpu_threads) + ",\"drafter_config\":\"" +
       json_escape(table.baked.drafter_config) + "\"}";
  // Seam implementation names.
  j += ",\"seams\":{\"work_key\":\"" + json_escape(table.seams.work_key) + "\",\"candidate_source\":\"" +
       json_escape(table.seams.candidate_source) + "\",\"layer_inputs\":\"" + json_escape(table.seams.layer_inputs) +
       "\",\"split_passes\":\"" + json_escape(table.seams.split_passes) + "\",\"pricer\":\"" +
       json_escape(table.seams.pricer) + "\",\"time_source\":\"" + json_escape(table.seams.time_source) +
       "\",\"expert_touch\":\"" + json_escape(table.seams.expert_touch) + "\",\"move_cost\":\"" +
       json_escape(table.seams.move_cost) + "\",\"choose\":\"" + json_escape(table.seams.choose) +
       "\",\"table\":\"" + json_escape(table.seams.table) + "\"}";
  // Breakpoints.
  j += ",\"row_breakpoints\":[";
  for (size_t i = 0; i < table.row_edges.size(); ++i) {
    if (i) j += ",";
    j += std::to_string(table.row_edges[i]);
  }
  j += "],\"ctx_breakpoints\":[";
  for (size_t i = 0; i < table.ctx_edges.size(); ++i) {
    if (i) j += ",";
    j += std::to_string(table.ctx_edges[i]);
  }
  j += "]";
  // Leaves (reachable cells with survivors and dropped records).
  j += ",\"cells\":[";
  bool first = true;
  for (const auto& n : table.nodes) {
    if (!n.leaf || n.cell.unreachable) continue;
    if (!first) j += ",";
    first = false;
    const PlanCell& c = n.cell;
    j += "{\"rows\":[" + std::to_string(c.rows_lo) + "," + std::to_string(c.rows_hi) + "],\"ctx\":[" +
         std::to_string(c.ctx_lo) + "," + std::to_string(c.ctx_hi) + "],\"best_hi\":" + num(c.best_hi) +
         ",\"plan\":" + plan_json(c.plan) + ",\"price\":" + num(c.price) +
         ",\"price_parts\":{\"move_out\":" + num(c.move_out_ms) + ",\"passes\":" + num(c.pass_ms) +
         ",\"move_back\":" + num(c.move_back_ms) + "},\"runner_up_hi\":" + num(c.runner_up_hi) +
         ",\"runner_up_lo\":" + num(c.runner_up_lo) + ",\"survivors\":[";
    for (size_t i = 0; i < c.survivors.size(); ++i) {
      if (i) j += ",";
      const auto& s = c.survivors[i];
      j += "{\"plan\":" + plan_json(s.plan) + ",\"price_lo\":" + num(s.price_lo) +
           ",\"price_hi\":" + num(s.price_hi) + "}";
    }
    j += "],\"dropped\":[";
    for (size_t i = 0; i < c.dropped.size(); ++i) {
      if (i) j += ",";
      const auto& d = c.dropped[i];
      j += "{\"plan\":" + plan_json(d.plan) + ",\"price_lo\":" + num(d.price_lo) +
           ",\"best_hi\":" + num(d.best_hi) + ",\"reason\":\"" + json_escape(d.reason) + "\"}";
    }
    j += "]}";
  }
  j += "]";
  // Series read, with points.
  j += ",\"series\":[";
  for (size_t i = 0; i < table.series.size(); ++i) {
    if (i) j += ",";
    const auto& s = table.series[i];
    j += "{\"scope\":\"" + json_escape(s.scope) + "\",\"axis\":\"" + json_escape(s.axis) + "\",\"points\":[";
    for (size_t k = 0; k < s.points.size(); ++k) {
      if (k) j += ",";
      j += "{\"work\":" + num(s.points[k].work) + ",\"min_ms\":" + num(s.points[k].min_ms) +
           ",\"max_ms\":" + num(s.points[k].max_ms) + ",\"samples\":" + std::to_string(s.points[k].sample_count) + "}";
    }
    j += "]}";
  }
  j += "]";
  // Deduped value bases.
  j += ",\"value_bases\":[";
  for (size_t i = 0; i < table.value_bases.size(); ++i) {
    if (i) j += ",";
    j += "{\"scope\":\"" + json_escape(table.value_bases[i].scope) +
         "\",\"basis\":\"" + json_escape(table.value_bases[i].basis) + "\"}";
  }
  j += "]";
  j += ",\"build_ms\":" + num(build_ms);
  j += "}\n";
  return j;
}

std::string format_lookup_trace(const PlanTable& table, BatchKind kind, int context_or_mean, int rows,
                                const WorkKey& key, const PlanCell& cell, double lookup_us,
                                const PickScratch* scratch) {
  (void)table;
  std::string j = "{\"type\":\"lookup\"";
  j += ",\"kind\":\"" + std::string(kind == BatchKind::single ? "single" : "fused_decode") + "\"";
  j += ",\"input\":{\"context\":" + std::to_string(context_or_mean) + ",\"rows\":" + std::to_string(rows) + "}";
  j += ",\"work_key\":{\"rows\":" + std::to_string(key.rows) +
       ",\"context_length\":" + std::to_string(key.context_length);
  if (!key.requests.empty()) {
    j += ",\"requests\":[";
    for (size_t i = 0; i < key.requests.size(); ++i) {
      if (i) j += ",";
      j += "{\"context\":" + std::to_string(key.requests[i].context_length) +
           ",\"rows\":" + std::to_string(key.requests[i].rows) +
           ",\"session\":" + std::to_string(key.requests[i].session) + "}";
    }
    j += "]";
  }
  j += "}";
  j += ",\"cell\":{\"rows\":[" + std::to_string(cell.rows_lo) + "," + std::to_string(cell.rows_hi) + "],\"ctx\":[" +
       std::to_string(cell.ctx_lo) + "," + std::to_string(cell.ctx_hi) + "]}";
  const OffloadPlan* picked_plan = &cell.plan;
  double total_ms = cell.price;
  double move_out = cell.move_out_ms;
  double pass_ms = cell.pass_ms;
  double move_back = cell.move_back_ms;
  if (scratch && scratch->picked_survivor_index >= 0 &&
      size_t(scratch->picked_survivor_index) < cell.survivors.size()) {
    picked_plan = &cell.survivors[size_t(scratch->picked_survivor_index)].plan;
    total_ms = scratch->picked_total_ms;
    move_out = scratch->picked_move_out_ms;
    pass_ms = scratch->picked_pass_ms;
    move_back = scratch->picked_move_back_ms;
  }
  j += ",\"plan\":" + plan_json(*picked_plan);
  j += ",\"price_parts\":{\"move_out\":" + num(move_out) + ",\"passes\":" + num(pass_ms) +
       ",\"move_back\":" + num(move_back) + "},\"price\":" + num(total_ms);
  if (scratch && !scratch->evaluated.empty()) {
    j += ",\"survivor_prices\":[";
    for (size_t i = 0; i < scratch->evaluated.size(); ++i) {
      if (i) j += ",";
      const auto& ev = scratch->evaluated[i];
      j += "{\"plan\":" + (ev.plan ? plan_json(*ev.plan) : std::string("null")) +
           ",\"ok\":" + (ev.ok ? "true" : "false") + ",\"total_ms\":" + num(ev.total_ms) + "}";
    }
    j += "]";
  }
  j += ",\"lookup_us\":" + num(lookup_us);
  j += "}\n";
  return j;
}

std::string format_refusal_trace(const std::string& what, const std::string& missing,
                                 const std::string& invalidated) {
  return "{\"type\":\"refusal\",\"what\":\"" + json_escape(what) + "\",\"missing\":\"" + json_escape(missing) +
         "\",\"invalidated\":\"" + json_escape(invalidated) + "\"}\n";
}

std::string format_choose_residency_trace(const ResidencyResult& res, const ResidencyInput& in) {
  std::string layers = "[";
  for (size_t i = 0; i < res.layers.size(); ++i) {
    if (i) layers += ",";
    layers += "{\"dense_on_device\":" + std::string(res.layers[i].dense_on_device ? "true" : "false") +
              ",\"resident_experts\":" + std::to_string(res.layers[i].resident_experts) +
              ",\"kv_device_positions\":" + std::to_string(res.layers[i].kv_device_positions) + "}";
  }
  layers += "]";
  std::string dist = "[";
  for (size_t i = 0; i < in.dist.size(); ++i) {
    if (i) dist += ",";
    dist += "{\"rows\":" + std::to_string(in.dist[i].rows) +
            ",\"accepted_tokens\":" + std::to_string(in.dist[i].accepted_tokens) +
            ",\"count\":" + std::to_string(in.dist[i].count) + "}";
  }
  dist += "]";
  return "{\"type\":\"choose_residency\",\"seam\":\"" + json_escape(res.seam) + "\",\"note\":\"" +
         json_escape(res.note) + "\",\"ok\":" + (res.ok ? "true" : "false") +
         ",\"n_layers\":" + std::to_string(in.n_layers) + ",\"layers\":" + layers +
         ",\"workspace_bytes\":" + std::to_string(in.workspace_bytes) +
         ",\"committed_state_bytes\":" + std::to_string(in.committed_state_bytes) +
         ",\"vram_budget_bytes\":" + std::to_string(in.vram_budget_bytes) + ",\"dist\":" + dist +
         ",\"first_load\":" + std::string(in.dist.empty() ? "true" : "false") + "}\n";
}

std::string format_load_refusal_trace(const std::string& reason) {
  return "{\"type\":\"load_refusal\",\"reason\":\"" + json_escape(reason) + "\"}\n";
}

std::string format_load_admission_trace(const MemoryNeeded::CandidateQuote& winner) {
  return "{\"type\":\"load_admission\",\"quote_id\":\"" + json_escape(winner.quote_id) +
         "\",\"candidate_id\":\"" + json_escape(winner.candidate_id) +
         "\",\"gpu_layers\":" + std::to_string(winner.gpu_layers) +
         ",\"gpu_experts_per_layer\":" + std::to_string(winner.gpu_experts_per_layer) +
         ",\"rows_per_pass\":" + std::to_string(winner.rows_per_pass) +
         ",\"device_positions\":" + std::to_string(winner.device_positions) +
         ",\"max_ctx\":" + std::to_string(winner.max_ctx) + "}\n";
}

std::string format_opened_placement_trace(int prefill_align, int prefill_order, int cold_path, int gpu_layers,
                                          int gpu_experts_per_layer, uint64_t model_device_weights,
                                          uint64_t model_device_workspace, const std::string& applied_quote_id,
                                          uint64_t applied_epoch) {
  return "{\"type\":\"opened_placement\",\"prefill_align\":" + std::to_string(prefill_align) +
         ",\"prefill_order\":" + std::to_string(prefill_order) +
         ",\"cold_path\":" + std::to_string(cold_path) +
         ",\"gpu_layers\":" + std::to_string(gpu_layers) +
         ",\"gpu_experts_per_layer\":" + std::to_string(gpu_experts_per_layer) +
         ",\"model_device_weights\":" + std::to_string(model_device_weights) +
         ",\"model_device_workspace\":" + std::to_string(model_device_workspace) +
         ",\"applied_quote_id\":\"" + json_escape(applied_quote_id) +
         "\",\"applied_epoch\":" + std::to_string(applied_epoch) + "}\n";
}

std::string format_plan_status_trace(const char* event_type, const std::string& from_cand,
                                     const std::string& to_cand, const std::string& quote_id, uint64_t epoch,
                                     const std::string& reason) {
  return std::string("{\"type\":\"") + (event_type ? event_type : "") + "\",\"from\":\"" + json_escape(from_cand) +
         "\",\"to\":\"" + json_escape(to_cand) + "\",\"quote_id\":\"" + json_escape(quote_id) +
         "\",\"epoch\":" + std::to_string(epoch) + ",\"reason\":\"" + json_escape(reason) + "\"}\n";
}

}  // namespace flyx::plan
