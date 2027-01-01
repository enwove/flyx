// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A solved walk written as a plan file.
#pragma once

#include <string>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hand_plan.h"
#include "core/plan/resource_walk.h"

namespace flyx::plan {

// What a plan file states of a walk plan, per object: keep, ownership, hold_between_uses (streamed objects only: no
// other placement reads it) and the host tier (every object but a single-copy resident, which keeps no host copy in
// the pass), plus pull_ahead and stage_ahead.  The runtime's facts are not plan-file decisions and are neither
// written nor compared: moves_off_device_in_other_phase (another phase's layout), host_file_backed (how the host
// copy is mapped), and the host tiers the session fixes at load or pins for another phase.
//
// Whether `got` (built from a plan file) carries every such decision of `want`; false (*why naming the first object
// that differs, or the decision of `want` no file can state) otherwise.
bool same_hand_plan_decisions(const interfaces::ResourceManifest& manifest, const WalkPlan& want, const WalkPlan& got,
                              std::string* why);

// The rules, pull_ahead, stage_ahead and default_keep of a plan file whose build_hand_plan_walk over `manifest`
// reproduces every decision of `wp` a file states (same_hand_plan_decisions), exact by kind, layer, visit and part:
// per kind its most common decision, then the exceptions of objects no layer or visit owns (by part), then those of
// each visit and each layer (whole, or by part), with only the fields a rule changes.  name, model and shape are the
// caller's.  Refuses (false, *err naming the object) a decision no file can state: an explicit host_tier, a
// compute_target other than the keep's own, single_copy on a streamed or lent object, a pageable host_read object, a
// graph not resident, and two objects of one kind no selector tells apart (neither layer- nor visit-owned, same part)
// with different decisions.
bool hand_plan_rules_from_walk(const interfaces::ResourceManifest& manifest, const WalkPlan& wp, HandPlan* out,
                               std::string* err);

// Serializes a HandPlan into the canonical JSON schema accepted by parse_hand_plan_json (tools/plans/*.json).
std::string format_hand_plan_json(const HandPlan& plan, const std::string& description = {});

// Export the selected walk without solving again. Refuse JSON that changes a decision on replay.
bool export_hand_plan(const interfaces::ResourceManifest& manifest, const WalkPlan& walk, const HandPlanShape& shape,
                      const std::string& name, const std::string& model, const std::string& description,
                      HandPlan* plan, std::string* json, std::string* err);

}  // namespace flyx::plan
