// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Backend plan lowering and freeing (core/exec: the only layer that calls flyx_backend_api::lower / plan_free).
#pragma once

#include <string>

#include "core/interfaces/model.h"
#include "core/plan/offload_plan.h"
#include "core/plan/plans.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

void free_plans(const flyx_backend_api* api, Plans* plans);

// A prefill plan of `rows` rows; `temporary`: with row buffers of its own (flyx_program::temporary, a prefill loan's),
// the load's shared ones and width left as they are.
int lower_prefill(const flyx_backend_api* api, flyx_bmodel* bm, const interfaces::Model& model, int rows,
                  flyx_plan** out, bool temporary = false);

// Whether a user-requested prefill width must be refused before lowering, against the opened model's
// reported abilities (never the device grid ceiling): an explicit pass-by-pass width against
// prefill_launch_rows, an explicit layer-by-layer width against max_layer_by_layer_rows where reported,
// and an automatic-order width against the launch limit unless the layered path is reported available
// for it (or layer-major passes were asked for, whose hard limits lower() enforces). On refusal `err`
// names the limit and where it comes from.
bool user_prefill_width_refused(const flyx_backend_api* api, flyx_bmodel* bm, const std::string& backend_options,
                                int rows, interfaces::PrefillOrder order, bool explicit_order, std::string* err);

// New planner (ABI 90): lower a prefill plan with explicit OffloadPlan cold_path, order, and own_row_buffers.
int lower_prefill_with_plan(const flyx_backend_api* api, flyx_bmodel* bm, const interfaces::Model& model,
                            const OffloadPlan& plan, int rows, flyx_plan** out);

// New planner (ABI 90): lower a decode round plan with explicit cold_path.
int lower_round_with_cold_path(const flyx_backend_api* api, flyx_bmodel* bm, const interfaces::Model& model, int k,
                               int drafter, bool given_drafts, bool tree, interfaces::ColdExpertPath cold_path,
                               flyx_plan** out, bool adaptive = false);

// Lower the prefill plan and round plans via the backend API (see core/plan/plans.h for Plans fields).
bool build(const flyx_backend_api* api, flyx_bmodel* bm, const interfaces::Model& model, int prefill_chunk,
           int fixed_width, bool given, bool draft_trees, Plans* out, std::string* err, bool adaptive = true);

}  // namespace flyx::plan
