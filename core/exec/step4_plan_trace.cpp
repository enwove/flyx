// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/step4_plan_trace.h"

#include <cstdio>
#include <iomanip>
#include <sstream>

namespace flyx::exec {

namespace {

void append_json_escaped(std::ostringstream& os, const std::string& s) {
  os << '"';
  for (unsigned char c : s) {
    if (c == '"') os << "\\\"";
    else if (c == '\\') os << "\\\\";
    else if (c == '\n') os << "\\n";
    else if (c == '\r') os << "\\r";
    else if (c == '\t') os << "\\t";
    else if (c < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
      os << buf;
    } else {
      os << char(c);
    }
  }
  os << '"';
}

const char* batch_name(plan::BatchKind k) {
  return k == plan::BatchKind::single ? "single" : "fused_decode";
}

const char* cold_path_name(interfaces::ColdExpertPath p) {
  switch (p) {
    case interfaces::ColdExpertPath::gpu_reads_ram: return "gpu_reads_ram";
    case interfaces::ColdExpertPath::gpu_and_cpu: return "gpu_and_cpu";
    case interfaces::ColdExpertPath::cpu: return "cpu";
  }
  return "unknown";
}

const char* order_name(interfaces::PrefillOrder o) {
  return o == interfaces::PrefillOrder::pass_by_pass ? "pass_by_pass" : "layer_by_layer";
}

}  // namespace

std::string format_startup_trace(const StartupTraceRecord& rec) {
  std::ostringstream os;
  os << std::setprecision(9);
  os << "{\"type\":\"startup_measurement\",\"startup_measurement_ms\":" << rec.startup_measurement_ms
     << ",\"cache_hit\":" << (rec.cache_hit ? "true" : "false")
     << ",\"cache_key\":";
  append_json_escaped(os, rec.cache_key);
  os << ",\"scopes_measured\":" << rec.scopes_measured
     << ",\"scopes_skipped_for_vram\":[";
  for (size_t i = 0; i < rec.scopes_skipped_for_vram.size(); ++i) {
    if (i > 0) os << ',';
    append_json_escaped(os, rec.scopes_skipped_for_vram[i]);
  }
  os << "]}";
  return os.str();
}

std::string format_speed_series_trace(const SpeedSeriesTraceRecord& rec) {
  std::ostringstream os;
  os << std::setprecision(9);
  os << "{\"type\":\"speed_series\",\"batch\":" << '"' << batch_name(rec.batch) << '"'
     << ",\"scope\":";
  append_json_escaped(os, rec.scope);
  os << ",\"axis\":";
  append_json_escaped(os, rec.axis);
  os << ",\"bound_mode\":";
  append_json_escaped(os, rec.bound_mode.empty() ? "exact_point" : rec.bound_mode);
  os << ",\"bound_ms\":" << rec.bound_ms << ",\"points\":[";
  for (size_t i = 0; i < rec.points.size(); ++i) {
    const auto& p = rec.points[i];
    if (i > 0) os << ',';
    os << "{\"work\":" << p.work << ",\"min_ms\":" << p.min_ms << ",\"max_ms\":" << p.max_ms
       << ",\"sample_count\":" << p.sample_count << '}';
  }
  os << "]}";
  return os.str();
}

std::string format_table_telemetry_trace(const TableTelemetryTraceRecord& rec) {
  std::ostringstream os;
  os << std::setprecision(9);
  os << "{\"type\":\"table_telemetry\",\"build_generation\":" << rec.build_generation
     << ",\"reason\":";
  append_json_escaped(os, rec.reason);
  os << ",\"cell_count\":" << rec.cell_count
     << ",\"max_survivors_k\":" << rec.max_survivors_k
     << ",\"k_1_slow_pricer_cells\":" << rec.k_1_slow_pricer_cells
     << ",\"t_price_ms\":" << rec.t_price_ms
     << ",\"fused_t_price_ms\":" << rec.fused_t_price_ms
     << ",\"build_ms\":" << rec.build_ms
     << ",\"lookup_p50_ns\":" << rec.lookup_p50_ns
     << ",\"lookup_p99_ns\":" << rec.lookup_p99_ns
     << ",\"survivor_histogram\":[";
  for (size_t i = 0; i < rec.survivor_histogram.size(); ++i) {
    if (i > 0) os << ',';
    os << rec.survivor_histogram[i];
  }
  os << "],\"k_histogram\":[";
  for (size_t i = 0; i < rec.k_histogram.size(); ++i) {
    if (i > 0) os << ',';
    os << "{\"k\":" << rec.k_histogram[i].first << ",\"cells\":" << rec.k_histogram[i].second << '}';
  }
  os << "],\"t_price_ladder\":[";
  for (size_t i = 0; i < rec.t_price_ladder.size(); ++i) {
    if (i > 0) os << ',';
    os << "{\"rows\":" << rec.t_price_ladder[i].rows << ",\"ms\":" << rec.t_price_ladder[i].ms << '}';
  }
  os << "]}";
  return os.str();
}

std::string format_unit_trace(const UnitTraceRecord& rec) {
  std::ostringstream os;
  os << std::setprecision(9);
  os << "{\"type\":\"unit\""
     << ",\"unit_id\":" << rec.unit_id
     << ",\"batch\":\"" << batch_name(rec.batch) << '"'
     << ",\"rows\":" << rec.rows
     << ",\"context_length\":" << rec.context_length
     << ",\"draft_tokens\":" << rec.draft_tokens
     << ",\"attention_work\":" << rec.attention_work;
  if (!rec.requests.empty()) {
    os << ",\"requests\":[";
    for (size_t i = 0; i < rec.requests.size(); ++i) {
      if (i > 0) os << ',';
      os << "{\"context_length\":" << rec.requests[i].context_length << ",\"rows\":" << rec.requests[i].rows
         << ",\"session\":" << rec.requests[i].session << '}';
    }
    os << ']';
  }
  os << ",\"hit\":" << (rec.hit ? "true" : "false")
     << ",\"no_plan_reason\":";
  append_json_escaped(os, rec.no_plan_reason.empty() ? "none" : rec.no_plan_reason);
  os << ",\"lookup_ns\":" << rec.lookup_ns
     << ",\"cell\":{\"rows_lo\":" << rec.cell_rows_lo << ",\"rows_hi\":" << rec.cell_rows_hi
     << ",\"ctx_lo\":" << rec.cell_ctx_lo << ",\"ctx_hi\":" << rec.cell_ctx_hi << '}'
     << ",\"offload_plan\":{\"experts_per_layer\":" << rec.chosen_plan.experts_per_layer
     << ",\"rows_per_pass\":" << rec.chosen_plan.rows_per_pass
     << ",\"cold_path\":\"" << cold_path_name(rec.chosen_plan.cold_path) << '"'
     << ",\"order\":\"" << order_name(rec.chosen_plan.order) << '"'
     << ",\"own_row_buffers\":" << (rec.chosen_plan.own_row_buffers ? "true" : "false")
     << ",\"placement_id\":";
  append_json_escaped(os, plan::make_placement_id(rec.chosen_plan));
  os << '}'
     << ",\"runner_up\":{\"hi_ms\":" << rec.runner_up_hi << ",\"lo_ms\":" << rec.runner_up_lo
     << ",\"experts_per_layer\":" << rec.runner_up_plan.experts_per_layer
     << ",\"rows_per_pass\":" << rec.runner_up_plan.rows_per_pass
     << ",\"cold_path\":\"" << cold_path_name(rec.runner_up_plan.cold_path) << '"'
     << ",\"order\":\"" << order_name(rec.runner_up_plan.order) << '"'
     << ",\"why_lost\":";
  append_json_escaped(os, rec.runner_up_reason);
  os << '}'
     << ",\"priced\":{\"move_out_ms\":" << rec.priced_move_out_ms
     << ",\"pass_ms\":" << rec.priced_pass_ms
     << ",\"move_back_ms\":" << rec.priced_move_back_ms
     << ",\"total_ms\":" << rec.priced_total_ms
     << ",\"noise_ms\":" << rec.priced_noise_ms
     << ",\"passes_ms\":[";
  for (size_t i = 0; i < rec.priced_pass_ms_list.size(); ++i) {
    if (i > 0) os << ',';
    os << rec.priced_pass_ms_list[i];
  }
  os << "]}"
     << ",\"actual\":{\"move_out_ms\":" << rec.actual_move_out_ms
     << ",\"pass_ms\":" << rec.actual_pass_ms
     << ",\"move_back_ms\":" << rec.actual_move_back_ms
     << ",\"total_ms\":" << rec.actual_total_ms << '}'
     << ",\"residency_calls\":[";
  for (size_t i = 0; i < rec.residency_calls.size(); ++i) {
    const auto& c = rec.residency_calls[i];
    if (i > 0) os << ',';
    os << "{\"target_experts\":" << c.target_experts << ",\"bytes\":" << c.bytes
       << ",\"pages\":" << c.pages << ",\"ms\":" << c.ms << ",\"rc\":" << c.rc << '}';
  }
  os << "],\"passes\":[";
  for (size_t i = 0; i < rec.pass_outcomes.size(); ++i) {
    const auto& p = rec.pass_outcomes[i];
    if (i > 0) os << ',';
    os << "{\"backend_call\":";
    append_json_escaped(os, p.backend_call);
    os << ",\"context_pos\":" << p.context_pos << ",\"rows\":" << p.rows << ",\"width\":" << p.width
       << ",\"actual_ms\":" << p.actual_ms << ",\"priced_ms\":" << p.priced_ms << '}';
  }
  os << "],\"router\":[";
  for (size_t i = 0; i < rec.router_observations.size(); ++i) {
    const auto& r = rec.router_observations[i];
    if (i > 0) os << ',';
    os << "{\"layer\":" << r.layer << ",\"resident_experts\":" << r.resident_experts
       << ",\"rows\":" << r.rows << ",\"observed_distinct\":" << r.observed_distinct
       << ",\"observed_touched\":" << r.observed_touched << ",\"physical_distinct\":" << r.physical_distinct
       << ",\"physical_touched\":" << r.physical_touched << '}';
  }
  os << "],\"needs_rebuild\":" << (rec.needs_rebuild ? "true" : "false") << ",\"refusal_reason\":";
  append_json_escaped(os, rec.refusal_reason);
  os << '}';
  return os.str();
}

PlanTraceWriter::~PlanTraceWriter() { close(); }

bool PlanTraceWriter::open(const std::string& path, std::string* err) {
  std::lock_guard<std::mutex> lock(mu_);
  if (out_.is_open()) out_.close();
  enabled_.store(false, std::memory_order_release);
  path_.clear();
  if (path.empty()) return true;
  out_.open(path, std::ios::out | std::ios::trunc);
  if (!out_.is_open()) {
    if (err) *err = "failed to open plan trace file: " + path;
    return false;
  }
  path_ = path;
  enabled_.store(true, std::memory_order_release);
  return true;
}

void PlanTraceWriter::close() {
  std::lock_guard<std::mutex> lock(mu_);
  enabled_.store(false, std::memory_order_release);
  if (out_.is_open()) {
    out_.flush();
    out_.close();
  }
}

void PlanTraceWriter::write_line(const std::string& json_line) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!out_.is_open()) return;
  out_ << json_line << '\n';
  out_.flush();
  lines_written_.fetch_add(1, std::memory_order_relaxed);
}

void PlanTraceWriter::write_startup(const StartupTraceRecord& rec) {
  if (!enabled()) return;
  write_line(format_startup_trace(rec));
}

void PlanTraceWriter::write_speed_series(const SpeedSeriesTraceRecord& rec) {
  if (!enabled()) return;
  write_line(format_speed_series_trace(rec));
}

void PlanTraceWriter::write_table_built(const plan::PlanTable& table, double build_ms) {
  if (!enabled()) return;
  write_line(plan::format_table_built_trace(table, build_ms));
}

void PlanTraceWriter::write_table_telemetry(const TableTelemetryTraceRecord& rec) {
  if (!enabled()) return;
  write_line(format_table_telemetry_trace(rec));
}

void PlanTraceWriter::write_lookup(const plan::PlanTable& table, plan::BatchKind kind, int context_or_mean, int rows,
                                   const plan::WorkKey& key, const plan::PlanCell& cell, double lookup_us,
                                   const plan::PickScratch* scratch) {
  if (!enabled()) return;
  write_line(plan::format_lookup_trace(table, kind, context_or_mean, rows, key, cell, lookup_us, scratch));
}

void PlanTraceWriter::write_unit(const UnitTraceRecord& rec) {
  if (!enabled()) return;
  write_line(format_unit_trace(rec));
}

void PlanTraceWriter::write_refusal(const std::string& what, const std::string& missing,
                                    const std::string& invalidated) {
  if (!enabled()) return;
  write_line(plan::format_refusal_trace(what, missing, invalidated));
}

}  // namespace flyx::exec
