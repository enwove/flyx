// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Views of the target weights used before a session exists. The exact open layout is indexed by
// visit, while weights belong to physical layers. Keep that conversion at the MemoryTable boundary.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/plan/memory_table.h"

namespace flyx::exec {

struct LoadLayerMeta {
  int n_experts = 0;
  int top_k = 0;
  uint64_t dense_bytes = 0;
  uint64_t per_expert_bytes = 0;
  bool has_kv = false;
  uint64_t kv_bytes_per_pos = 0;
  int kv_window = 0;
  int kv_token_budget = 0;
  int expert_quantum = 1;
  std::optional<bool> expert_pages_movable;
  int expert_owner = -1;  // first visit sharing the physical expert table
};

// Project the unbound weight manifest into the visit-indexed view required by the opening solver.
// A loop reuses the same objects on every visit. The old solver identifies shared expert tables by
// their first visit. Neither a layer's tensors nor an expert stride are reconstructed from the file.
inline bool project_load_weights(const interfaces::GeneratedManifest& gen, plan::MemoryLocation initial,
                                 std::vector<LoadLayerMeta>& layers, int& max_experts,
                                 std::vector<plan::MemoryEntry>& cells, std::string* why) {
  using namespace interfaces;
  auto refuse = [&](const std::string& error) {
    if (why) *why = "load weight view: " + error;
    return false;
  };
  if (!gen.manifest.refusal.empty()) return refuse(gen.manifest.refusal);
  if (gen.target_visits.empty() || gen.target_visits.size() != size_t(gen.manifest.visits))
    return refuse("missing target visits");

  struct Physical {
    int first_visit = -1;
    uint64_t dense = 0;
    std::vector<uint64_t> experts;
  };
  std::map<int, Physical> physical;
  for (const auto& object : gen.manifest.objects) {
    if (object.kind != ObjectKind::dense_weights && object.kind != ObjectKind::expert_group) continue;
    if (object.owner.kind != OwnerKind::layer || object.owner.index < 0)
      return refuse("a target weight has no physical layer");
    auto& p = physical[object.owner.index];
    if (object.kind == ObjectKind::dense_weights) {
      if (object.bytes > std::numeric_limits<uint64_t>::max() - p.dense) return refuse("dense byte count overflows");
      p.dense += object.bytes;
    } else {
      if (object.expert_first != p.experts.size() || object.expert_count != 1 || !object.bytes)
        return refuse("missing or unordered expert object");
      p.experts.push_back(object.bytes);
    }
  }

  std::vector<LoadLayerMeta> meta;
  std::vector<plan::MemoryEntry> entries;
  entries.reserve(gen.manifest.objects.size());
  meta.reserve(gen.target_visits.size());
  int widest = 0;
  for (const auto& shape : gen.target_visits) {
    const int visit = int(meta.size());
    auto& p = physical[shape.physical_layer];
    if (!p.dense || size_t(shape.experts) != p.experts.size() ||
        (shape.experts && (shape.top_k <= 0 || shape.top_k > shape.experts)))
      return refuse("target visit disagrees with its physical weights");
    auto& lm = meta.emplace_back();
    lm.dense_bytes = p.dense;
    lm.n_experts = shape.experts;
    lm.top_k = shape.top_k;
    lm.kv_bytes_per_pos = shape.kv_row_bytes;
    lm.has_kv = shape.kv_row_bytes != 0;
    lm.kv_window = shape.window;
    lm.kv_token_budget = shape.index_budget;
    if (p.first_visit < 0) p.first_visit = visit;
    if (lm.n_experts) lm.expert_owner = p.first_visit;
    widest = std::max(widest, lm.n_experts);
    auto emit = [&](int expert, uint64_t bytes) {
      auto& cell = entries.emplace_back();
      cell.layer = visit;
      cell.expert = expert;
      cell.kind = expert < 0 ? plan::MemoryEntry::Kind::whole_layer : plan::MemoryEntry::Kind::moe_expert;
      cell.bytes = bytes;
      cell.location = initial;
    };
    for (int e = 0; e < lm.n_experts; ++e) {
      emit(e, p.experts[e]);
      lm.per_expert_bytes = std::max(lm.per_expert_bytes, p.experts[e]);
    }
    emit(-1, lm.dense_bytes);
  }
  layers = std::move(meta);
  max_experts = widest;
  cells = std::move(entries);
  return true;
}

}  // namespace flyx::exec
