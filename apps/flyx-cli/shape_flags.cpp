// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "apps/flyx-cli/shape_flags.h"

#include <string>
#include <vector>

namespace flyx::apps {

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
