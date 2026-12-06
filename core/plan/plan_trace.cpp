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
  // Leaves.
  j += ",\"cells\":[";
  bool first = true;
  for (const auto& n : table.nodes) {
    if (!n.leaf) continue;
    if (!first) j += ",";
    first = false;
    const PlanCell& c = n.cell;
    j += "{\"rows\":[" + std::to_string(c.rows_lo) + "," + std::to_string(c.rows_hi) + "],\"ctx\":[" +
         std::to_string(c.ctx_lo) + "," + std::to_string(c.ctx_hi) + "],\"plan\":" + plan_json(c.plan) +
         ",\"price\":" + num(c.price) + ",\"price_parts\":{\"move_out\":" + num(c.move_out_ms) +
         ",\"passes\":" + num(c.pass_ms) + ",\"move_back\":" + num(c.move_back_ms) +
         "},\"runner_up_hi\":" + num(c.runner_up_hi) + ",\"runner_up_lo\":" + num(c.runner_up_lo) + "}";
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
                                const WorkKey& key, const PlanCell& cell, double lookup_us) {
  (void)table;
  std::string j = "{\"type\":\"lookup\"";
  j += ",\"kind\":\"" + std::string(kind == BatchKind::single ? "single" : "fused_decode") + "\"";
  j += ",\"input\":{\"context\":" + std::to_string(context_or_mean) + ",\"rows\":" + std::to_string(rows) + "}";
  j += ",\"work_key\":{\"rows\":" + std::to_string(key.rows) + ",\"attention_work\":" + num(key.attention_work) + "}";
  j += ",\"cell\":{\"rows\":[" + std::to_string(cell.rows_lo) + "," + std::to_string(cell.rows_hi) + "],\"ctx\":[" +
       std::to_string(cell.ctx_lo) + "," + std::to_string(cell.ctx_hi) + "]}";
  j += ",\"plan\":" + plan_json(cell.plan);
  j += ",\"price_parts\":{\"move_out\":" + num(cell.move_out_ms) + ",\"passes\":" + num(cell.pass_ms) +
       ",\"move_back\":" + num(cell.move_back_ms) + "},\"price\":" + num(cell.price);
  j += ",\"lookup_us\":" + num(lookup_us);
  j += "}\n";
  return j;
}

std::string format_refusal_trace(const std::string& what, const std::string& missing,
                                 const std::string& invalidated) {
  return "{\"type\":\"refusal\",\"what\":\"" + json_escape(what) + "\",\"missing\":\"" + json_escape(missing) +
         "\",\"invalidated\":\"" + json_escape(invalidated) + "\"}\n";
}

}  // namespace flyx::plan
