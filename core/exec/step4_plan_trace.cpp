// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/step4_plan_trace.h"

#include <cmath>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <sstream>

#include "core/plan/plan_trace.h"
#include "core/plan/split_passes.h"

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
  for (size_t i = 0; i < rec.width_shortfalls.size(); ++i) {
    if (!rec.scopes_skipped_for_vram.empty() || i > 0) os << ',';
    const auto& room = rec.width_shortfalls[i];
    os << "{\"width\":" << room.width << ",\"required_bytes\":" << room.required_bytes
       << ",\"available_bytes\":" << room.available_bytes << ",\"shortfall_bytes\":" << room.shortfall_bytes()
       << '}';
  }
  os << "],\"layout_independent_widths\":[";
  for (size_t i = 0; i < rec.layout_independent_widths.size(); ++i) {
    if (i > 0) os << ',';
    os << rec.layout_independent_widths[i];
  }
  os << "],\"preopen_row_buffers\":[";
  for (size_t i = 0; i < rec.preopen_row_buffers.size(); ++i) {
    if (i > 0) os << ',';
    const auto& point = rec.preopen_row_buffers[i];
    os << "{\"width\":" << point.width << ",\"bytes\":" << point.bytes
       << ",\"free_before\":" << point.free_before << ",\"free_after\":" << point.free_after
       << ",\"alloc_ms\":" << point.alloc_ms << ",\"free_ms\":" << point.free_ms << '}';
  }
  os << "],\"width_notes\":[";
  for (size_t i = 0; i < rec.width_notes.size(); ++i) {
    if (i > 0) os << ',';
    append_json_escaped(os, rec.width_notes[i]);
  }
  os << "],\"preopen_refusal\":";
  append_json_escaped(os, rec.preopen_refusal);
  os << ",\"midpoints\":[";
  for (size_t i = 0; i < rec.midpoints.size(); ++i) {
    if (i > 0) os << ',';
    const auto& p = rec.midpoints[i];
    os << "{\"scope\":";
    append_json_escaped(os, p.scope);
    os << ",\"lo_rows\":" << p.lo << ",\"hi_rows\":" << p.hi << ",\"rows\":" << p.midpoint
       << ",\"sm_clock_mhz\":" << p.sm_clock_mhz << ",\"reason\":\"interval_b_dropped\"}";
  }
  os << "],\"clock_probes\":[";
  for (size_t i = 0; i < rec.clock_observations.size(); ++i) {
    if (i > 0) os << ',';
    const auto& probe = rec.clock_observations[i];
    os << "{\"scope\":";
    append_json_escaped(os, probe.scope);
    os << ",\"block\":" << probe.request.block_index << ",\"rows\":" << probe.request.rows
       << ",\"context\":" << probe.request.context_pos << ",\"mode\":" << probe.request.force_round
       << ",\"probe_work\":" << probe.request.bypass_cold_cpu
       << ",\"steady_sm_clock_mhz\":" << probe.report.steady.sm_clock_mhz
       << ",\"steady_mem_clock_mhz\":" << probe.report.steady.mem_clock_mhz
       << ",\"clock_warmup_ms\":" << probe.report.warmup_ms
       << ",\"rejected_samples\":" << probe.report.rejected_samples << ",\"samples\":[";
    for (size_t j = 0; j < probe.samples.size(); ++j) {
      if (j > 0) os << ',';
      const auto& sample = probe.samples[j];
      os << "{\"stage_id\":";
      append_json_escaped(os, sample.stage_id);
      os << ",\"stage_ms\":" << sample.stage_ms << ",\"block_ms\":" << sample.block_ms
         << ",\"sm_clock_mhz\":" << sample.before.sm_clock_mhz
         << ",\"mem_clock_mhz\":" << sample.before.mem_clock_mhz
         << ",\"sm_clock_mhz_after\":" << sample.after.sm_clock_mhz
         << ",\"mem_clock_mhz_after\":" << sample.after.mem_clock_mhz
         << ",\"accepted\":" << (sample.accepted == 1 ? "true" : "false");
      if (sample.accepted < 0) os << ",\"warmup\":true";
      os << '}';
    }
    os << "]}";
  }
  os << "],\"remeasured_work_contradictions\":[";
  for (size_t i = 0; i < rec.remeasured_contradictions.size(); ++i) {
    if (i > 0) os << ',';
    const auto& contradiction = rec.remeasured_contradictions[i];
    const auto& pair = contradiction.samples;
    os << "{\"scope\":";
    append_json_escaped(os, contradiction.scope);
    os << ",\"lo_rows\":" << pair.lo.rows << ",\"hi_rows\":" << pair.hi.rows
       << ",\"lo_min_ms\":" << pair.lo.min_ms << ",\"lo_max_ms\":" << pair.lo.max_ms
       << ",\"hi_min_ms\":" << pair.hi.min_ms << ",\"hi_max_ms\":" << pair.hi.max_ms << '}';
  }
  os << "]}";
  return os.str();
}

std::string format_load_capability_trace(const LoadCapabilityTraceRecord& rec) {
  std::ostringstream os;
  os << "{\"type\":\"load_capabilities\""
     << ",\"layer_by_layer_offered\":" << (rec.layer_by_layer_offered ? "true" : "false")
     << ",\"layer_by_layer_not_offered_reason\":";
  append_json_escaped(os, rec.layer_by_layer_not_offered_reason);
  os << ",\"opened_cold_path\":\"" << cold_path_name(rec.opened_cold_path) << '"'
     << ",\"opened_cold_path_source\":";
  append_json_escaped(os, rec.opened_cold_path_source.empty() ? "pick" : rec.opened_cold_path_source);
  os << '}';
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
       << ",\"sample_count\":" << p.sample_count;
    if (p.sm_clock_mhz >= 0) os << ",\"sm_clock_mhz\":" << p.sm_clock_mhz;
    if (p.mem_clock_mhz >= 0) os << ",\"mem_clock_mhz\":" << p.mem_clock_mhz;
    os << '}';
  }
  os << "]}";
  return os.str();
}

std::string format_prices_telemetry_trace(const PricesTelemetryTraceRecord& rec) {
  std::ostringstream os;
  os << std::setprecision(9);
  os << "{\"type\":\"prices_telemetry\",\"build_generation\":" << rec.build_generation
     << ",\"reason\":";
  append_json_escaped(os, rec.reason);
  os << ",\"merged_candidates\":" << rec.merged_candidates
     << ",\"program_count\":" << rec.program_count
     << ",\"memory_bytes\":" << rec.memory_bytes
     << ",\"build_ms\":" << rec.build_ms
     << ",\"lookup_p50_ns\":" << rec.lookup_p50_ns
     << ",\"lookup_p99_ns\":" << rec.lookup_p99_ns
     << ",\"lookup_worst_ns\":" << rec.lookup_worst_ns
     << "}";
  return os.str();
}

void populate_assumed_values(const plan::PlanPrices& prices, UnitTraceRecord& rec) {
  for (auto& c : rec.candidates) {
    c.assumed_values = plan::candidate_assumed_values(prices, &c.plan, -1, c.candidate_index);
    c.uses_assumed_values = !c.assumed_values.empty();
  }
}

void UnitTraceRecord::set_work(const plan::WorkKey& key, plan::SessionKvState session_kv) {
  batch = key.kind;
  rows = key.rows;
  session = key.session;
  context_length = batch == plan::BatchKind::single ? session_kv.get(session).filled : 0;
  requests.clear();
  requests.reserve(key.requests.size());
  for (const auto& req : key.requests) {
    requests.push_back({session_kv.get(req.session).filled, req.rows, req.session});
  }
}

std::string format_unit_trace(const UnitTraceRecord& rec, const plan::PlanPrices* prices) {
  std::ostringstream os;
  os << std::setprecision(9);
  os << "{\"type\":\"unit\""
     << ",\"unit_id\":" << rec.unit_id
     << ",\"batch\":\"" << batch_name(rec.batch) << '"'
     << ",\"rows\":" << rec.rows
     << ",\"context_length\":" << rec.context_length;
  if (rec.batch == plan::BatchKind::single) os << ",\"session\":" << rec.session;
  os << ",\"draft_tokens\":" << rec.draft_tokens
     << ",\"cuts\":[";
  for (size_t i = 0; i < rec.cuts.size(); ++i) {
    if (i > 0) os << ',';
    os << rec.cuts[i];
  }
  os << ']';
  if (!rec.requests.empty()) {
    os << ",\"requests\":[";
    for (size_t i = 0; i < rec.requests.size(); ++i) {
      if (i > 0) os << ',';
      os << "{\"context_length\":" << rec.requests[i].context_length << ",\"rows\":" << rec.requests[i].rows
         << ",\"session\":" << rec.requests[i].session << '}';
    }
    os << ']';
  }
  os << ",\"split_runs\":[";
  for (size_t i = 0; i < rec.split_runs.size(); ++i) {
    if (i > 0) os << ',';
    const auto& sr = rec.split_runs[i];
    os << "{\"start_context\":" << sr.start_context << ",\"width\":" << sr.width
       << ",\"count\":" << sr.count << ",\"group_id\":" << sr.group_id
       << ",\"is_full_width\":" << (sr.is_full_width ? "true" : "false") << '}';
  }
  os << "],\"hit\":" << (rec.hit ? "true" : "false")
     << ",\"no_plan_reason\":";
  append_json_escaped(os, rec.no_plan_reason.empty() ? "none" : rec.no_plan_reason);
  os << ",\"optimality\":";
  append_json_escaped(os, rec.optimality.empty() ? "none" : rec.optimality);
  os << ",\"implementation\":";
  append_json_escaped(os, rec.implementation.empty() ? "compiled" : rec.implementation);
  os << ",\"run_price_mode\":";
  append_json_escaped(os, rec.run_price_mode.empty() ? "exact" : rec.run_price_mode);
  os << ",\"lookup_ns\":" << rec.lookup_ns
     << ",\"plan_ms\":" << rec.plan_ms
     << ",\"steps_taken\":" << rec.steps_taken
     << ",\"op_count\":" << rec.op_count
     << ",\"pruned_count\":" << rec.pruned_count
     << ",\"offload_plan\":{\"dense_layers\":" << plan::plan_dense_layer_count(rec.chosen_plan)
     << ",\"min_resident_experts\":" << plan::plan_min_resident_experts(rec.chosen_plan)
     << ",\"max_resident_experts\":" << plan::plan_max_resident_experts(rec.chosen_plan)
     << ",\"rows_per_pass\":" << rec.chosen_plan.rows_per_pass
     << ",\"cold_path\":\"" << cold_path_name(plan::plan_cold_path(rec.chosen_plan)) << '"'
     << ",\"order\":\"" << order_name(rec.chosen_plan.order) << '"'
     << ",\"sub_rows\":" << rec.chosen_plan.sub_rows
     << ",\"expected_decode_ms\":" << rec.chosen_plan.expected_decode_ms
     << ",\"post_decode_restore_ms\":" << rec.chosen_plan.post_decode_restore_ms
     << ",\"carried_bytes_per_row\":" << rec.chosen_plan.carried_bytes_per_row
     << ",\"carried_state_bytes\":" << rec.chosen_plan.carried_bytes_per_row * uint64_t(rec.chosen_plan.rows_per_pass)
     << ",\"own_row_buffers\":" << (rec.chosen_plan.own_row_buffers ? "true" : "false")
     << ",\"moves_before\":" << rec.chosen_plan.moves_before.steps.size()
     << ",\"moves_after\":" << rec.chosen_plan.moves_after.steps.size()
     << ",\"placement_id\":";
  append_json_escaped(os, plan::make_placement_id(rec.chosen_plan));
  int priced_total = 0;
  int cp_priced[3] = {0, 0, 0};
  int cp_unpriced[3] = {0, 0, 0};
  int cp_pruned[3] = {0, 0, 0};
  os << "},\"chosen_layout\":" << plan::format_request_layout_json(rec.chosen_plan) << ",\"decode_residency\":[";
  for (size_t i = 0; i < rec.decode_residency.size(); ++i) {
    if (i) os << ',';
    const auto& layer = rec.decode_residency[i];
    os << "{\"dense_on_device\":" << (layer.dense_on_device ? "true" : "false")
       << ",\"resident_experts\":" << layer.resident_experts << '}';
  }
  os << ']';
  if (rec.decode_pinned_process_bytes)
    os << ",\"decode_pinned_process_bytes\":" << *rec.decode_pinned_process_bytes;
  os << ",\"candidates\":[";
  for (size_t i = 0; i < rec.candidates.size(); ++i) {
    if (i > 0) os << ',';
    const auto& c = rec.candidates[i];
    if (c.ok) ++priced_total;
    const int cpi = int(plan::plan_cold_path(c.plan));
    if (cpi >= 0 && cpi < 3) {
      if (c.ok) ++cp_priced[cpi];
      else if (c.pruned) ++cp_pruned[cpi];
      else ++cp_unpriced[cpi];
    }
    os << "{\"candidate_index\":" << c.candidate_index
       << ",\"dense_layers\":" << plan::plan_dense_layer_count(c.plan)
       << ",\"min_resident_experts\":" << plan::plan_min_resident_experts(c.plan)
       << ",\"rows_per_pass\":" << c.plan.rows_per_pass
       << ",\"sub_rows\":" << c.plan.sub_rows
       << ",\"cold_path\":\"" << cold_path_name(plan::plan_cold_path(c.plan)) << '"'
       << ",\"order\":\"" << order_name(c.plan.order) << '"'
       << ",\"ok\":" << (c.ok ? "true" : "false")
       << ",\"pruned\":" << (c.pruned ? "true" : "false")
       << ",\"feasible_unpriced\":" << (c.feasible_unpriced ? "true" : "false")
       << ",\"pricing_method\":\"" << (c.measured_decode_graph ? "whole_graph" : "stage_sum") << '"'
       << ",\"lower_bound_ms\":" << c.lower_bound_ms
       << ",\"total_ms\":" << c.total_ms
       << ",\"move_out_ms\":" << c.move_out_ms
       << ",\"pass_ms\":" << c.pass_ms
       << ",\"move_back_ms\":" << c.move_back_ms
       << ",\"expected_decode_ms\":" << c.plan.expected_decode_ms;
    if (!c.missing.empty()) {
      os << ",\"missing\":";
      append_json_escaped(os, c.missing);
    } else if ((!c.ok && !c.pruned) || c.feasible_unpriced) {
      os << ",\"missing\":\"unmeasured scope\"";
    }
    std::vector<std::string> resolved_assumed;
    const std::vector<std::string>* assumed_ptr = &c.assumed_values;
    bool uses_assumed = c.uses_assumed_values || !c.assumed_values.empty();
    if (!uses_assumed && prices != nullptr) {
      resolved_assumed = plan::candidate_assumed_values(*prices, &c.plan, -1, c.candidate_index);
      assumed_ptr = &resolved_assumed;
      uses_assumed = !resolved_assumed.empty();
    }
    os << ",\"uses_assumed_values\":" << (uses_assumed ? "true" : "false") << ",\"assumed_values\":[";
    for (size_t ai = 0; ai < assumed_ptr->size(); ++ai) {
      if (ai > 0) os << ',';
      append_json_escaped(os, (*assumed_ptr)[ai]);
    }
    os << ']';
    os << '}';
  }
  os << "],\"candidates_evaluated\":" << rec.candidates.size()
     << ",\"candidates_priced\":" << priced_total
     << ",\"cold_path_counts\":{\"gpu_reads_ram\":{\"priced\":" << cp_priced[0]
     << ",\"unpriced\":" << cp_unpriced[0] << ",\"pruned\":" << cp_pruned[0]
     << "},\"gpu_and_cpu\":{\"priced\":" << cp_priced[1]
     << ",\"unpriced\":" << cp_unpriced[1] << ",\"pruned\":" << cp_pruned[1]
     << "},\"cpu\":{\"priced\":" << cp_priced[2]
     << ",\"unpriced\":" << cp_unpriced[2] << ",\"pruned\":" << cp_pruned[2] << "}}"
     << ",\"runner_up\":{\"total_ms\":" << rec.runner_up_ms
     << ",\"dense_layers\":" << plan::plan_dense_layer_count(rec.runner_up_plan)
     << ",\"min_resident_experts\":" << plan::plan_min_resident_experts(rec.runner_up_plan)
     << ",\"rows_per_pass\":" << rec.runner_up_plan.rows_per_pass
     << ",\"sub_rows\":" << rec.runner_up_plan.sub_rows
     << ",\"cold_path\":\"" << cold_path_name(plan::plan_cold_path(rec.runner_up_plan)) << '"'
     << ",\"order\":\"" << order_name(rec.runner_up_plan.order) << '"'
     << ",\"why_lost\":";
  append_json_escaped(os, rec.runner_up_reason);
  os << "},\"priced\":{\"pricing_method\":\""
     << ((rec.priced_whole_graph || rec.priced_decode_graph_ms > 0) ? "whole_graph" : "stage_sum")
     << "\",\"move_out_ms\":" << rec.priced_move_out_ms
     << ",\"pass_ms\":" << rec.priced_pass_ms
     << ",\"move_back_ms\":" << rec.priced_move_back_ms
     << ",\"total_ms\":" << rec.priced_total_ms
     << ",\"noise_ms\":" << rec.priced_noise_ms
     << ",\"passes_ms\":[";
  for (size_t i = 0; i < rec.priced_pass_ms_list.size(); ++i) {
    if (i > 0) os << ',';
    os << rec.priced_pass_ms_list[i];
  }
  os << ']';
  if (rec.priced_decode_graph_ms > 0) os << ",\"decode_graph_ms\":" << rec.priced_decode_graph_ms;
  if (!rec.priced_boundary_stages.empty()) {
    os << ",\"layer_body_ms\":" << rec.priced_layer_body_ms << ",\"boundary_stages_ms\":{";
    for (size_t i = 0; i < rec.priced_boundary_stages.size(); ++i) {
      if (i > 0) os << ',';
      append_json_escaped(os, rec.priced_boundary_stages[i].first);
      os << ':' << rec.priced_boundary_stages[i].second;
    }
    os << '}';
  }
  if (!rec.priced_pass_breakdowns.empty()) {
    os << ",\"pass_breakdowns\":[";
    for (size_t i = 0; i < rec.priced_pass_breakdowns.size(); ++i) {
      const auto& b = rec.priced_pass_breakdowns[i];
      if (i > 0) os << ',';
      os << "{\"context_pos\":" << b.context_pos << ",\"rows\":" << b.rows
         << ",\"decode\":" << (b.decode ? "true" : "false") << ",\"pass_ms\":" << b.pass_ms
         << ",\"timeline_ms\":" << b.timeline_ms << ",\"stages\":[";
      for (size_t k = 0; k < b.stages.size(); ++k) {
        const auto& st = b.stages[k];
        if (k > 0) os << ',';
        os << "{\"stage_id\":";
        append_json_escaped(os, st.stage_id);
        os << ",\"kernel\":";
        append_json_escaped(os, st.kernel);
        os << ",\"device\":" << st.device << ",\"calls\":" << st.calls << ",\"ms\":" << st.ms
           << ",\"bytes\":" << st.bytes << ",\"flops\":" << st.flops
           << ",\"exposed_transfer_ms\":" << st.exposed_transfer_ms << '}';
      }
      os << "]}";
    }
    os << ']';
  }
  os << "},\"critical_path\":{\"exposed_transfers\":" << rec.exposed_transfers
     << ",\"hidden_transfers\":" << rec.hidden_transfers << '}'
     << ",\"joins\":[";
  for (size_t i = 0; i < rec.joins.size(); ++i) {
    if (i > 0) os << ',';
    const auto& jn = rec.joins[i];
    os << "{\"join_id\":";
    append_json_escaped(os, jn.join_id);
    os << ",\"n\":" << jn.n << ",\"sum_x\":" << jn.sum_x << ",\"sum_y\":" << jn.sum_y
       << ",\"sum_z2\":" << jn.sum_z2 << ",\"sum_abs_z\":" << jn.sum_abs_z
       << ",\"last_branch\":";
    append_json_escaped(os, jn.last_branch);
    os << ",\"bias_ms\":" << jn.bias_ms() << '}';
  }
  auto move_by_kind = [&](const ShapeMoveReport& move) {
    constexpr const char* names[] = {"dense_layer", "embed", "head", "routed_expert"};
    os << '{';
    for (int k = 0; k < FLYX_WEIGHT_KINDS; ++k) {
      if (k) os << ',';
      os << '"' << names[k] << "\":{\"to_host_bytes\":" << move.to_host[k].bytes
         << ",\"to_host_backing_bytes\":" << move.to_host[k].backing_bytes
         << ",\"to_host_ms\":" << move.to_host[k].ms
         << ",\"to_device_bytes\":" << move.to_device[k].bytes
         << ",\"to_device_backing_bytes\":" << move.to_device[k].backing_bytes
         << ",\"to_device_ms\":" << move.to_device[k].ms << '}';
    }
    os << '}';
  };
  os << "],\"actual\":{\"move_out_ms\":" << rec.actual_move_out_ms
     << ",\"pass_ms\":" << rec.actual_pass_ms
     << ",\"move_back_ms\":" << rec.actual_move_back_ms
     << ",\"weight_bytes_out\":" << rec.actual_weight_bytes_out
     << ",\"weight_bytes_back\":" << rec.actual_weight_bytes_back
     << ",\"total_ms\":" << rec.actual_total_ms << ",\"move_out_by_kind\":";
  move_by_kind(rec.move_out_by_kind);
  os << ",\"move_back_by_kind\":";
  move_by_kind(rec.move_back_by_kind);
  os << "},\"residency_calls\":[";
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
  os << ",\"optimal_total_ms\":";
  if (rec.gap_known) os << rec.optimal_total_ms;
  else os << "null";
  os << ",\"optimal_picked\":" << (rec.optimal_picked ? "true" : "false")
     << ",\"optimal_from_executable\":" << (rec.optimal_from_executable ? "true" : "false")
     << ",\"has_gap\":" << (rec.has_gap ? "true" : "false")
     << ",\"gap_status\":\"" << (rec.gap_known ? "known" : "unknown") << "\",\"gap_ms\":";
  if (rec.gap_known) os << rec.gap_ms;
  else os << "null";
  os << ",\"w_star\":" << rec.w_star;
  const char* balance_label = (rec.picked_width_balance == 1)
                                  ? "at_w_star"
                                  : (rec.picked_width_balance == 2
                                         ? "past_w_star"
                                         : (rec.picked_width_balance < 0 ? "below_w_star" : "none"));
  os << ",\"pick_vs_w_star\":\"" << balance_label << '"'
     << ",\"compute_saved_ms\":" << rec.balance_compute_saved_ms
     << ",\"extra_return_ms\":" << rec.balance_extra_return_ms
     << ",\"missing_actions\":[";
  for (size_t i = 0; i < rec.missing_actions.size(); ++i) {
    if (i > 0) os << ',';
    append_json_escaped(os, rec.missing_actions[i]);
  }
  os << ']';
  if (rec.optimal_plan.has_value()) {
    os << ",\"optimal_plan\":{\"dense_layers\":" << plan::plan_dense_layer_count(*rec.optimal_plan)
       << ",\"min_resident_experts\":" << plan::plan_min_resident_experts(*rec.optimal_plan)
       << ",\"rows_per_pass\":" << rec.optimal_plan->rows_per_pass
       << ",\"cold_path\":\"" << cold_path_name(plan::plan_cold_path(*rec.optimal_plan)) << '"'
       << ",\"order\":\"" << order_name(rec.optimal_plan->order) << '"'
       << ",\"own_row_buffers\":" << (rec.optimal_plan->own_row_buffers ? "true" : "false") << '}';
  } else {
    os << ",\"optimal_plan\":null";
  }
  os << ",\"generated_layouts\":[";
  for (size_t i = 0; i < rec.generated_layouts.size(); ++i) {
    if (i > 0) os << ',';
    const auto& gl = rec.generated_layouts[i];
    os << "{\"optimal\":" << (gl.optimal ? "true" : "false")
       << ",\"width\":" << gl.width
       << ",\"order\":\"" << order_name(gl.order) << '"'
       << ",\"resident_dense_layers\":" << gl.resident_dense_layers
       << ",\"resident_experts_total\":" << gl.resident_experts_total
       << ",\"from_executable\":" << (gl.from_executable ? "true" : "false")
       << ",\"stream_bytes\":" << gl.stream_bytes
       << ",\"compute_ms\":" << gl.compute_ms
       << ",\"transfer_ms\":";
    if (gl.transfer_ms) os << *gl.transfer_ms;
    else os << "null";
    os << ",\"transfer_missing\":";
    append_json_escaped(os, gl.transfer_missing);
    os << ",\"total_ms\":" << gl.total_ms
       << ",\"move_out_ms\":" << gl.move_out_ms
       << ",\"pass_ms\":" << gl.pass_ms
       << ",\"move_back_ms\":" << gl.move_back_ms
       << ",\"move_out_parts\":" << plan::format_move_parts_json(gl.move_out_parts)
       << ",\"move_back_parts\":" << plan::format_move_parts_json(gl.move_back_parts)
       << ",\"missing\":";
    append_json_escaped(os, gl.missing);
    os << ",\"priced_ok\":" << (gl.priced_ok ? "true" : "false")
       << ",\"pricing_method\":\"" << (gl.priced_whole_graph ? "whole_graph" : "stage_sum") << '"'
       << ",\"missing_abilities\":[";
    for (size_t k = 0; k < gl.missing_abilities.size(); ++k) {
      if (k > 0) os << ',';
      append_json_escaped(os, gl.missing_abilities[k]);
    }
    os << "],\"request_layout\":" << plan::format_request_layout_json(gl.request_layout) << ",\"kept_items\":[";
    for (size_t k = 0; k < gl.kept_items.size(); ++k) {
      if (k > 0) os << ',';
      append_json_escaped(os, gl.kept_items[k]);
    }
    os << "]}";
  }
  os << ']';
  os << '}';
  return os.str();
}

std::string format_decode_reuse_trace(const DecodeReuseTraceRecord& rec) {
  std::ostringstream os;
  os << std::setprecision(9);
  os << "{\"type\":\"decode_width_reuse\""
     << ",\"generation_id\":" << rec.generation_id
     << ",\"first_lookup_unit_id\":" << rec.first_lookup_unit_id
     << ",\"prices_generation\":" << rec.prices_generation
     << ",\"rows\":" << rec.rows
     << ",\"reuse_count\":" << rec.reuse_count
     << ",\"offload_plan\":{\"dense_layers\":" << plan::plan_dense_layer_count(rec.chosen_plan)
     << ",\"min_resident_experts\":" << plan::plan_min_resident_experts(rec.chosen_plan)
     << ",\"rows_per_pass\":" << rec.chosen_plan.rows_per_pass
     << ",\"cold_path\":\"" << cold_path_name(plan::plan_cold_path(rec.chosen_plan)) << '"'
     << ",\"order\":\"" << order_name(rec.chosen_plan.order) << '"'
     << ",\"own_row_buffers\":" << (rec.chosen_plan.own_row_buffers ? "true" : "false")
     << ",\"placement_id\":";
  append_json_escaped(os, plan::make_placement_id(rec.chosen_plan));
  os << "},\"priced_total_ms\":" << rec.priced_total_ms
     << ",\"actual_total_ms_sum\":" << rec.actual_total_ms_sum
     << ",\"actual_min_ms\":" << rec.actual_min_ms
     << ",\"actual_max_ms\":" << rec.actual_max_ms << '}';
  return os.str();
}

DistinctRunnerUp select_distinct_runner_up(const plan::PlanPrices& prices, const plan::WorkKey& key,
                                           const plan::SplitInput& split_input, const plan::OffloadPlan& winner_plan,
                                           double winner_ms, const plan::CompressedSplit& winner_split,
                                           const std::vector<plan::PickScratch::EvaluatedCandidate>& evaluated,
                                           plan::SessionKvState session_kv) {
  DistinctRunnerUp out;
  auto has_streamed_layers = [&](int merged_idx, const plan::OffloadPlan& p) -> bool {
    if (merged_idx >= 0 && size_t(merged_idx) < prices.merged_candidates.size()) {
      for (const auto& li : prices.merged_candidates[size_t(merged_idx)].layer_inputs) {
        if (li.stream_weights) return true;
      }
      return false;
    }
    for (size_t l = 0; l < prices.baked.residency.size(); ++l) {
      if (!prices.baked.residency[l].dense_on_device) return true;
      if (l < prices.baked.layer_static.size() && prices.baked.layer_static[l].experts > 0 &&
          (l >= p.layers.size() || p.layers[l].resident_experts < prices.baked.layer_static[l].experts)) {
        return true;
      }
    }
    return false;
  };
  auto same_runs = [](const plan::CompressedSplit& a, const plan::CompressedSplit& b) -> bool {
    if (a.total_passes != b.total_passes || a.runs.size() != b.runs.size()) return false;
    for (size_t i = 0; i < a.runs.size(); ++i) {
      if (a.runs[i].start_context != b.runs[i].start_context || a.runs[i].width != b.runs[i].width ||
          a.runs[i].count != b.runs[i].count) {
        return false;
      }
    }
    return true;
  };

  plan::CompressedSplit effective_win_split = winner_split;
  if (effective_win_split.runs.empty() && key.kind == plan::BatchKind::single) {
    plan::split_passes_compressed_into(key, winner_plan.rows_per_pass, split_input, effective_win_split, session_kv);
  }
  const bool multi_pass_win = (effective_win_split.total_passes > 1);

  double best_ru_ms = std::numeric_limits<double>::infinity();
  for (const auto& ev : evaluated) {
    if (!ev.ok || ev.pruned || !ev.plan) continue;
    const plan::OffloadPlan& cp = *ev.plan;
    if (cp == winner_plan) continue;

    bool identical_passes = (cp.layers == winner_plan.layers);
    if (identical_passes && key.kind == plan::BatchKind::single) {
      plan::CompressedSplit cand_split;
      plan::split_passes_compressed_into(key, cp.rows_per_pass, split_input, cand_split, session_kv);
      if (!same_runs(cand_split, effective_win_split)) {
        identical_passes = false;
      }
    }
    if (identical_passes && cp.order != winner_plan.order) {
      // layer_by_layer vs pass_by_pass only produces distinct passes when multiple
      // passes execute AND at least one layer streams weights.
      if (multi_pass_win && has_streamed_layers(ev.merged_index, cp)) {
        identical_passes = false;
      }
    }
    if (identical_passes) continue;

    if (ev.total_ms < best_ru_ms) {
      best_ru_ms = ev.total_ms;
      out.found = true;
      out.plan = cp;
      out.total_ms = ev.total_ms;
    }
  }
  if (out.found) {
    if (std::fabs(out.total_ms - winner_ms) <= 1e-9 * std::max(1.0, std::fabs(winner_ms))) {
      out.reason = "tie decided by canonical order";
    } else {
      out.reason = "higher total priced ms";
    }
  } else {
    out.reason = "no distinct priceable runner-up";
  }
  return out;
}

PlanTraceWriter::~PlanTraceWriter() { close(); }

bool PlanTraceWriter::open(const std::string& path, std::string* err, bool append) {
  std::lock_guard<std::mutex> lock(mu_);
  if (out_.is_open()) out_.close();
  enabled_.store(false, std::memory_order_release);
  path_.clear();
  if (path.empty()) return true;
  const std::ios::openmode mode = std::ios::out | (append ? std::ios::app : std::ios::trunc);
  out_.open(path, mode);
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
  cached_assumed_values_.clear();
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

void PlanTraceWriter::write_load_capability(const LoadCapabilityTraceRecord& rec) {
  if (!enabled()) return;
  write_line(format_load_capability_trace(rec));
}

void PlanTraceWriter::write_speed_series(const SpeedSeriesTraceRecord& rec) {
  if (!enabled()) return;
  write_line(format_speed_series_trace(rec));
}

void PlanTraceWriter::write_prices_built(const plan::PlanPrices& prices, double build_ms) {
  if (!enabled()) return;
  {
    std::vector<std::pair<plan::OffloadPlan, std::vector<std::string>>> cached;
    for (size_t i = 0; i < prices.merged_candidates.size(); ++i) {
      const auto& mc = prices.merged_candidates[i];
      auto av = plan::candidate_assumed_values(prices, &mc.plan, int(i), mc.canonical_index);
      if (!av.empty()) cached.emplace_back(mc.plan, std::move(av));
    }
    if (cached.empty()) {
      const size_t n = std::min(prices.candidates.size(), prices.raw_layer_inputs.size());
      for (size_t i = 0; i < n; ++i) {
        auto av = plan::candidate_assumed_values(prices, &prices.candidates[i], -1, int(i));
        if (!av.empty()) cached.emplace_back(prices.candidates[i], std::move(av));
      }
    }
    std::lock_guard<std::mutex> lock(mu_);
    cached_assumed_values_ = std::move(cached);
  }
  std::string line = plan::format_prices_built_trace(prices, build_ms);
  if (!line.empty() && line.back() == '\n') line.pop_back();
  write_line(line);
}

void PlanTraceWriter::write_prices_telemetry(const PricesTelemetryTraceRecord& rec) {
  if (!enabled()) return;
  write_line(format_prices_telemetry_trace(rec));
}

void PlanTraceWriter::write_lookup(const plan::PlanPrices& prices, const plan::WorkKey& key,
                                   const plan::SplitInput& split_input, const plan::PickedPlan& picked,
                                   const plan::PickScratch& scratch, double lookup_us, plan::SessionKvState session_kv) {
  if (!enabled()) return;
  std::string line = plan::format_lookup_trace(prices, key, split_input, picked, scratch, lookup_us, session_kv);
  if (!line.empty() && line.back() == '\n') line.pop_back();
  write_line(line);
}

void PlanTraceWriter::write_unit(const UnitTraceRecord& rec, const plan::PlanPrices* prices) {
  if (!enabled()) return;
  if (prices != nullptr) {
    write_line(format_unit_trace(rec, prices));
    return;
  }
  std::vector<std::pair<plan::OffloadPlan, std::vector<std::string>>> cached;
  {
    std::lock_guard<std::mutex> lock(mu_);
    cached = cached_assumed_values_;
  }
  if (!cached.empty()) {
    bool needs_fill = false;
    for (const auto& c : rec.candidates) {
      if (!c.uses_assumed_values && c.assumed_values.empty()) {
        needs_fill = true;
        break;
      }
    }
    if (needs_fill) {
      UnitTraceRecord enriched = rec;
      for (auto& c : enriched.candidates) {
        if (c.uses_assumed_values || !c.assumed_values.empty()) continue;
        for (const auto& [pl, av] : cached) {
          if (pl == c.plan) {
            c.assumed_values = av;
            c.uses_assumed_values = !av.empty();
            break;
          }
        }
      }
      write_line(format_unit_trace(enriched));
      return;
    }
  }
  write_line(format_unit_trace(rec));
}

void PlanTraceWriter::write_decode_reuse(const DecodeReuseTraceRecord& rec) {
  if (!enabled()) return;
  write_line(format_decode_reuse_trace(rec));
}

void PlanTraceWriter::write_refusal(const std::string& what, const std::string& missing,
                                    const std::string& invalidated) {
  if (!enabled()) return;
  std::string line = plan::format_refusal_trace(what, missing, invalidated);
  if (!line.empty() && line.back() == '\n') line.pop_back();
  write_line(line);
}

void PlanTraceWriter::write_raw_line(const std::string& json_line) {
  if (!enabled()) return;
  std::string line = json_line;
  while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
  write_line(line);
}

}  // namespace flyx::exec
