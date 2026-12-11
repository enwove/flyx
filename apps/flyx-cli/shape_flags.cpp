// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "apps/flyx-cli/shape_flags.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <sstream>

#include "apps/common/numbers.h"

namespace flyx::apps {

namespace {

[[noreturn]] void shape_usage_error(const std::string& why) {
  std::fprintf(stderr, "error: %s (flyx bench --help lists the --shape-* options)\n", why.c_str());
  std::exit(2);
}

// "3-5,7,embed,head" into layer numbers (embed and head by name, the rest as the executor numbers them).
void parse_layer_list(const std::string& text, ShapeFlags* out) {
  std::stringstream in(text);
  std::string item;
  while (std::getline(in, item, ',')) {
    if (item.empty()) continue;
    if (item == "embed") {
      out->stream_embed = true;
    } else if (item == "head") {
      out->stream_head = true;
    } else if (const size_t dash = item.find('-'); dash != std::string::npos && dash > 0) {
      const int lo = whole_flag("--shape-stream", item.substr(0, dash), 1, INT_MAX);
      const int hi = whole_flag("--shape-stream", item.substr(dash + 1), lo, INT_MAX);
      for (int i = lo; i <= hi; ++i) out->stream.push_back(i);
    } else {
      out->stream.push_back(whole_flag("--shape-stream", item, 1, INT_MAX));
    }
  }
}

const char* order_name(interfaces::PrefillOrder o) {
  return o == interfaces::PrefillOrder::layer_by_layer ? "layer_by_layer" : "pass_by_pass";
}

nlohmann::json kind_costs_json(const MoveKindCost* by_kind) {
  static const char* const names[FLYX_WEIGHT_KINDS] = {"dense_layer", "embed", "head", "routed_expert"};
  nlohmann::json j = nlohmann::json::object();
  for (int k = 0; k < FLYX_WEIGHT_KINDS; ++k) j[names[k]] = {{"bytes", by_kind[k].bytes}, {"ms", by_kind[k].ms}};
  return j;
}

nlohmann::json move_report_json(const ShapeMoveReport& m) {
  return {{"moved", m.moved},
          {"wall_ms", m.wall_ms},
          {"call_ms", m.call_ms},
          {"to_host", kind_costs_json(m.to_host)},
          {"to_device", kind_costs_json(m.to_device)},
          {"dense_bytes", m.dense_bytes()},
          {"expert_bytes", m.expert_bytes()},
          {"dense_layers_changed", m.dense_layers_changed},
          {"expert_layers_changed", m.expert_layers_changed},
          {"embed_changed", m.embed_changed},
          {"head_changed", m.head_changed}};
}

}  // namespace

bool shape_flag(const std::string& flag, const std::function<std::string()>& next, ShapeFlags* out) {
  if (flag.rfind("--shape-", 0) != 0) return false;
  if (flag == "--shape-facts") {
    out->facts = true;
    return true;
  }
  if (flag == "--shape-facts-file") {
    out->facts = true;
    out->facts_file = next();
    return true;
  }
  out->given = true;
  if (flag == "--shape-width") {
    out->width = whole_flag(flag.c_str(), next(), 1, INT_MAX);
  } else if (flag == "--shape-order") {
    const std::string v = next();
    if (v == "pass_by_pass") out->order = interfaces::PrefillOrder::pass_by_pass;
    else if (v == "layer_by_layer") out->order = interfaces::PrefillOrder::layer_by_layer;
    else shape_usage_error("--shape-order is pass_by_pass or layer_by_layer");
  } else if (flag == "--shape-sub-rows") {
    out->sub_rows = whole_flag(flag.c_str(), next(), 1, INT_MAX);
  } else if (flag == "--shape-stream") {
    parse_layer_list(next(), out);
  } else if (flag == "--shape-stream-last") {
    out->stream_last = whole_flag(flag.c_str(), next(), 0, INT_MAX);
  } else if (flag == "--shape-experts") {
    out->experts = whole_flag(flag.c_str(), next(), 0, INT_MAX);
  } else if (flag == "--shape-decode") {
    if (!parse_decode_layout(next(), &out->decode))
      shape_usage_error("--shape-decode is return_to_default (default), stay_in_prefill or planner_choice");
  } else {
    shape_usage_error("unknown option " + flag);
  }
  return true;
}

std::string shape_flags_help() {
  return "  --shape-width N      bench: force every prefill pass to N rows (a layer_by_layer pass may be as wide as\n"
         "                       the context; pass_by_pass up to the backend's 16384)\n"
         "  --shape-order O      pass_by_pass (default) or layer_by_layer\n"
         "  --shape-sub-rows N   layer_by_layer: rows of a sub-pass (N >= the width is one sub-pass a layer;\n"
         "                       pass_by_pass is the case N == the width)\n"
         "  --shape-stream LIST  stream these layers' dense weights from host for the request: target layers\n"
         "                       numbered from 1 (\"3-5,7\"), embed, head\n"
         "  --shape-stream-last N  stream the last N target layers' dense weights\n"
         "  --shape-experts N    keep at most N routed experts a layer on the device for the request\n"
         "  --shape-decode D     return_to_default (move back before the first round), stay_in_prefill or\n"
         "                       planner_choice (leave the residency to the caller)\n"
         "  --shape-facts[-file F]  bench: write what the executor can move, what each layer's move costs both\n"
         "                       ways and the exact workspace quotes as JSON (stdout, or F), before the run\n"
         "                       (with no prompt set and no --shape-width: instead of it)\n";
}

bool build_forced_shape(const Engine& e, const ShapeFlags& f, ForcedShape* out, std::string* err) {
  *out = {};
  if (f.width < 1) {
    *err = "--shape-width is required with the other --shape-* options";
    return false;
  }
  out->width = f.width;
  out->order = f.order;
  out->sub_rows = f.order == interfaces::PrefillOrder::layer_by_layer ? f.sub_rows : 0;
  if (f.order == interfaces::PrefillOrder::layer_by_layer && f.sub_rows < 1) {
    *err = "--shape-order layer_by_layer needs --shape-sub-rows";
    return false;
  }
  if (f.order == interfaces::PrefillOrder::pass_by_pass && f.sub_rows != 0 && f.sub_rows != f.width) {
    *err = "--shape-sub-rows with pass_by_pass must equal the width";
    return false;
  }
  out->decode = f.decode;
  const bool moves = !f.stream.empty() || f.stream_embed || f.stream_head || f.stream_last > 0 || f.experts >= 0;
  if (!moves) return true;
  ResidencyFacts facts;
  if (!e.shape_executor().residency_facts(&facts, err)) return false;
  if (!facts.available) {
    *err = "the backend does not move layer residency";
    return false;
  }
  const int n = int(facts.current.size());
  std::vector<int> streamed = f.stream;
  if (f.stream_embed) streamed.push_back(0);
  if (f.stream_head) streamed.push_back(n - 1);
  for (int i = 0; i < f.stream_last; ++i) streamed.push_back(n - 2 - i);
  for (int i : streamed) {
    if (i < 0 || i >= n) {
      *err = "a streamed layer is outside the model's " + std::to_string(n - 2) + " layers";
      return false;
    }
  }
  out->layers = shape_layers_from(facts.current, streamed, f.experts);
  return true;
}

nlohmann::json forced_shape_json(const ForcedShape& s) {
  nlohmann::json layers = nlohmann::json::array();
  for (const auto& l : s.layers) layers.push_back({l.dense_on_device ? 1 : 0, l.resident_experts});
  return {{"width", s.width},
          {"order", order_name(s.order)},
          {"sub_rows", s.sub_rows},
          {"decode", decode_layout_name(s.decode)},
          {"layers_dense_on_device_and_resident_experts", layers}};
}

nlohmann::json forced_report_json(const Engine::ForcedShapeReport& r) {
  nlohmann::json j = {{"ran", r.ran},
                      {"refused", r.refused},
                      {"shape", forced_shape_json(r.shape)},
                      {"out_move", move_report_json(r.out_move)},
                      {"back_move", move_report_json(r.back_move)},
                      {"returned", r.returned},
                      {"workspace_device_bytes", r.workspace.device_bytes},
                      {"workspace_carried_bytes_per_row", r.workspace.carried_bytes_per_row},
                      {"lower_ms", r.lower_ms},
                      {"free_ms", r.free_ms},
                      {"graph_captures", r.graph_captures},
                      {"graph_capture_ms", r.graph_capture_ms},
                      {"peak_device_process_bytes", r.peak_device_process_bytes},
                      {"peak_pinned_host_bytes", r.peak_pinned_host_bytes}};
  j["device_process_bytes_at"] = {{"before", r.device_process_bytes[0]},
                                  {"lowered", r.device_process_bytes[1]},
                                  {"prefill_end", r.device_process_bytes[2]},
                                  {"returned", r.device_process_bytes[3]}};
  j["pinned_host_bytes_at"] = {{"before", r.pinned_host_bytes[0]},
                               {"lowered", r.pinned_host_bytes[1]},
                               {"prefill_end", r.pinned_host_bytes[2]},
                               {"returned", r.pinned_host_bytes[3]}};
  return j;
}

nlohmann::json shape_facts_json(const Engine& e) {
  const ShapeExecutor ex = e.shape_executor();
  nlohmann::json j = nlohmann::json::object();
  ResidencyFacts facts;
  std::string err;
  if (!ex.residency_facts(&facts, &err)) {
    j["error"] = err;
    return j;
  }
  static const char* const names[FLYX_WEIGHT_KINDS] = {"dense_layer", "embed", "head", "routed_expert"};
  nlohmann::json can = nlohmann::json::object();
  for (int k = 0; k < FLYX_WEIGHT_KINDS; ++k) can[names[k]] = facts.can_move(flyx_weight_kind(k));
  j["residency_available"] = facts.available;
  j["can_move_at_runtime"] = can;
  j["layer_count"] = facts.current.size();
  if (facts.pinned_budget_bytes) j["pinned_budget_bytes"] = *facts.pinned_budget_bytes;
  if (facts.pinned_process_bytes) j["pinned_process_bytes"] = *facts.pinned_process_bytes;
  nlohmann::json current = nlohmann::json::array();
  for (const auto& l : facts.current) current.push_back({l.dense_on_device ? 1 : 0, l.resident_experts});
  j["current_dense_on_device_and_resident_experts"] = current;
  std::vector<LayerMove> moves;
  std::string merr;
  ex.measure_layer_moves(facts, &moves, &merr);
  nlohmann::json measured = nlohmann::json::array();
  for (const auto& m : moves) {
    nlohmann::json row = {{"layer", m.layer}, {"wall_ms", m.cost.ms}};
    for (int k = 0; k < FLYX_WEIGHT_KINDS; ++k) {
      if (m.cost.to_host[k].bytes == 0 && m.cost.to_device[k].bytes == 0) continue;
      row[std::string("to_host_") + names[k]] = {{"bytes", m.cost.to_host[k].bytes}, {"ms", m.cost.to_host[k].ms}};
      row[std::string("to_device_") + names[k]] = {{"bytes", m.cost.to_device[k].bytes},
                                                   {"ms", m.cost.to_device[k].ms}};
    }
    measured.push_back(std::move(row));
  }
  j["measured_layer_moves"] = measured;
  if (!merr.empty()) j["measure_error"] = merr;
  // The workspace quotes for a ladder: nothing is chosen among them, the planner reads the ones it wants.
  nlohmann::json quotes = nlohmann::json::array();
  const int ctx = e.options().max_ctx;
  const int widths[] = {1, 16, 17, 64, 256, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072};
  const int subs[] = {256, 512, 1024, 2048, 4096, 8192, 16384};
  for (int w : widths) {
    if (w > ctx) continue;
    PrefillWorkspaceQuote q;
    if (w <= 16384 && ex.prefill_workspace(w, interfaces::PrefillOrder::pass_by_pass, 0, &q, nullptr))
      quotes.push_back({{"width", w}, {"order", "pass_by_pass"}, {"sub_rows", w}, {"device_bytes", q.device_bytes},
                        {"carried_bytes_per_row", q.carried_bytes_per_row}});
    for (int s : ex.legal_sub_rows(w, subs)) {
      if (!ex.prefill_workspace(w, interfaces::PrefillOrder::layer_by_layer, s, &q, nullptr)) continue;
      quotes.push_back({{"width", w}, {"order", "layer_by_layer"}, {"sub_rows", s}, {"device_bytes", q.device_bytes},
                        {"carried_bytes_per_row", q.carried_bytes_per_row}});
    }
  }
  j["prefill_workspace"] = quotes;
  return j;
}

}  // namespace flyx::apps
