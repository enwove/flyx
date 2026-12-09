// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A hand-written plan file (tools/plans/README.md): the owner writes, in JSON, the shape one request runs as, for
// each object of a model's resource manifest whether it is resident, streamed, lent or read in place, and how many
// steps ahead to pull.  plan::walk (core/plan/resource_walk.h) turns it into the per-step pull, release and
// write-back lists; the executor only follows them.  There is no automatic planner here: every placement in the
// file is the owner's, and a file that does not fit the device or pinned budgets, or whose shape is not the shape
// the request runs, is refused with the physical reason, never silently replaced by floor_plan().
#pragma once

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/resource_walk.h"

namespace flyx::plan {

// The shape one request runs as, in the manifest's own variables (core/interfaces/resource_manifest.h).
struct HandPlanShape {
  int rows = 0;  // total prompt rows of the prefill request the plan names
  interfaces::ManifestOrder order = interfaces::ManifestOrder::pass_by_pass;
  int sub_rows = 0;   // layer_by_layer: rows of one sub-batch within a pass (sub_rows >= pass_rows is one sub-batch a
                      // visit, the same steps as pass_by_pass); pass_by_pass: 0 (the pass's rows)
  int pass_rows = 0;  // rows per prefill pass (chunk); 0 or >= rows: one pass of all `rows`
};

// Where an object's host copy lives: pinned memory (counts against the pinned cap) or pageable RAM (counts
// against available RAM; staged into the pinned ring before each pull).
enum class HostTier : uint8_t { pinned = 0, pageable = 1 };

// One placement rule.  A rule matches the objects of `kind` its selectors name (layers: the objects owned by that
// physical layer, visits: by that logical visit, parts: part siblings); a selector that is absent (or "all" in the
// file) matches any.  Rules apply in file order: later rules win, per field they set.
struct HandPlanRule {
  interfaces::ObjectKind kind = interfaces::ObjectKind::dense_weights;
  Keep keep = Keep::streamed;
  bool has_hold_between_uses = false;
  uint8_t hold_between_uses = 0;
  bool has_host = false;
  HostTier host = HostTier::pinned;
  bool has_layers = false;
  std::vector<int> layers;
  bool has_visits = false;
  std::vector<int> visits;
  bool has_parts = false;
  std::vector<int> parts;
};

struct HandPlan {
  std::string name;   // the file's "name", if any (informational)
  std::string model;  // the file's "model", if any (informational: core/plan knows no model names)
  HandPlanShape shape;
  int pull_ahead = 1;  // steps ahead a pull is issued; 1 is a ring of 2 visits (the owner's "keep x visits" is x - 1);
                       // the executor waits on a pull_ahead + 1 event ring indexed by issuing step
  Keep default_keep = Keep::streamed;
  int stage_ahead = 0;  // steps before the pull issue to stage pageable pieces (0 = pull_ahead)
  std::vector<HandPlanRule> rules;
};

// The canonical name of an object kind in a plan file (core/interfaces/resource_manifest.h's kinds), for messages.
const char* hand_plan_object_kind_name(interfaces::ObjectKind kind);

bool parse_hand_plan_json(const std::string& text, HandPlan* out, std::string* err);
bool load_hand_plan_file(const std::string& path, HandPlan* out, std::string* err);

// The walk plan `plan` names on `manifest`: default_keep everywhere, then each rule in order over the objects it
// matches (keep, and hold_between_uses where the rule sets it), pull_ahead carried into the WalkPlan.  Refuses a
// rule naming a kind, layer, visit or part the manifest has no such object of, naming it; and a graph left
// unresident, because a graph exists only on the device.
bool build_hand_plan_walk(const HandPlan& plan, const interfaces::ResourceManifest& manifest, WalkPlan* out,
                          std::string* err);

// Force objects whose stable identity keys appear in `pinned_keys` onto pinned host memory (`host_pageable[id] = 0`)
// because another phase the session publishes reads them in place (Keep::host_read needs pinned, GPU-accessible RAM).
void apply_pinned_object_keys(const interfaces::ResourceManifest& manifest,
                              const std::unordered_set<uint64_t>& pinned_keys, WalkPlan* wp);

// The manifest request for the plan's shape over `base` (phase prefill; context, speculation and the KV/expert
// variables stay base's, as the engine that runs the request set them).
interfaces::ManifestRequest hand_plan_request(const HandPlan& plan, const interfaces::ManifestRequest& base);

// Refuses (false, *err naming both shapes) when the shape `actual` runs is not the plan's shape.  One sub-batch a
// visit (sub_rows >= rows) and pass_by_pass are the same steps, so they are the same shape here.
bool check_hand_plan_shape(const HandPlan& plan, const interfaces::ManifestRequest& actual, std::string* err);

// Refuses (false, *err naming the peak step, what is live there, the need, the budget and the shortfall) when the
// walk's peak live bytes exceed `device_budget_bytes`, or its LIVE host-backed peak (host_peak_bytes, not the
// ever-touched sum) exceeds `pinned_budget_bytes`.
// A budget of 0 is unchecked (the engine does not know one).  For the by-kind breakdown of the peak step, walk
// with WalkOptions::detail; without it the breakdown is by placement category.
bool check_hand_plan_fit(const WalkResult& walk_result, const interfaces::ResourceManifest& manifest,
                         uint64_t device_budget_bytes, uint64_t pinned_budget_bytes, std::string* err,
                         uint64_t ram_budget_bytes = 0, uint64_t legacy_freed_host_bytes = 0);

}  // namespace flyx::plan
