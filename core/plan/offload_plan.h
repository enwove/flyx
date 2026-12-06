// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// OffloadPlan (2D offload): one rule from rows to plan to execution.
// Section 2 of docs/design/offload-plan.md: one type in core/plan (rename of
// Placement; one type, no copy). Residency for the unit plus per-pass
// execution; price parts live beside the plan in the table entry, never here.
#pragma once

#include <string>

#include "core/interfaces/layer_work.h"

namespace flyx::plan {

struct OffloadPlan {
  // Residency for this unit (persistent part; a move when it differs from R0).
  int experts_per_layer = 0;  // resident routed experts per MoE layer (set_expert_residency)
  // Per-pass execution (no move).
  int rows_per_pass = 0;  // pass width w
  interfaces::ColdExpertPath cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass;
  bool own_row_buffers = false;  // w exceeds the load's shared buffers (ABI flyx_program::temporary)
  bool operator==(const OffloadPlan&) const = default;
};

// Canonical identity string for logs, samples, and the plan trace.
std::string make_placement_id(const OffloadPlan& p);

}  // namespace flyx::plan
