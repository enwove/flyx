// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A solved walk written as a plan file.
#pragma once

#include <string>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hand_plan.h"
#include "core/plan/resource_walk.h"

namespace flyx::plan {

// Serializes a HandPlan into the canonical JSON schema accepted by parse_hand_plan_json (tools/plans/*.json).
std::string format_hand_plan_json(const HandPlan& plan, const std::string& description = {});

// Export the selected walk without solving again. Refuse JSON that changes a decision on replay.
bool export_hand_plan(const interfaces::ResourceManifest& manifest, const WalkPlan& walk, const HandPlanShape& shape,
                      const std::string& name, const std::string& model, const std::string& description,
                      HandPlan* plan, std::string* json, std::string* err);

}  // namespace flyx::plan
