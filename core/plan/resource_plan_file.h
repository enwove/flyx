// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Hand-written resource plan file loader and validator: lets a user or benchmark specify shape (pass width, order,
// sub-batch rows), per-layer dense and expert-group residency, pull-ahead depth, and class placements in a small JSON
// file. Validates against the model's ResourceManifest and VRAM/pinned budgets per the walk, with zero automatic
// planning decisions.
#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <string>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/resource_walk.h"

namespace flyx::plan {

struct ResourcePlanFile {
  // Optional shape overrides (0 / empty = keep caller's request shape).
  int width = 0;
  std::string order;  // "", "pass_by_pass", or "layer_by_layer"
  int sub_rows = 0;

  // How many steps ahead to issue H2D pulls (>= 1). ring_visits = x (x >= 2) sets pull_ahead = x - 1.
  int pull_ahead = 1;
  int ring_visits = 2;

  // Optional decode-layout preloads issued during the last prefill visits (empty = reload after pass).
  int decode_preload_from_visit = -1;
  std::map<int, std::set<int>> decode_preload_expert_groups;

  // Base placement for host-backed objects when not overridden below (default: Keep::streamed = floor placement).
  Keep default_keep = Keep::streamed;

  // Dense weights: default + per-physical-layer overrides (resident vs streamed).
  bool has_dense_default = false;
  Keep dense_default = Keep::streamed;
  std::set<int> resident_dense_layers;
  std::map<int, Keep> dense_layer_keep;

  // Expert groups: default + per-physical-layer resident group indices (or all groups resident).
  bool has_expert_default = false;
  Keep expert_default = Keep::streamed;
  std::map<int, std::set<int>> resident_expert_groups;
  std::set<int> all_experts_resident_layers;

  // Optional class-level placement overrides (by ObjectKind).
  std::map<interfaces::ObjectKind, Keep> class_keep;

  // Optional per-class hold_between_uses flags (true = keep across reuse gaps instead of release + repull).
  std::set<interfaces::ObjectKind> hold_between_uses_classes;
};

bool parse_resource_plan_json(const std::string& json_text, ResourcePlanFile* out, std::string* err);
bool load_resource_plan_file(const std::string& path, ResourcePlanFile* out, std::string* err);

// Build a validated WalkPlan from `pf` against `manifest`. Refuses out-of-range layers or expert groups.
bool build_walk_plan_from_file(const ResourcePlanFile& pf, const interfaces::ResourceManifest& manifest, WalkPlan* out,
                               std::string* err);

// Validate walk VRAM peak and pinned host requirement against the machine budgets (0 = unchecked).
bool check_resource_plan_fit(const WalkResult& wr, uint64_t vram_budget_bytes, uint64_t pinned_budget_bytes,
                             std::string* err);

}  // namespace flyx::plan
