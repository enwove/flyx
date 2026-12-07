// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Backend plan lowering and freeing (core/exec: the only layer that calls flyx_backend_api::lower / plan_free).
#pragma once

#include <string>

#include "core/interfaces/model.h"
#include "core/plan/plans.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

void free_plans(const flyx_backend_api* api, Plans* plans);

// A prefill plan of `rows` rows; `temporary`: with row buffers of its own (flyx_program::temporary, a prefill loan's),
// the load's shared ones and width left as they are.
int lower_prefill(const flyx_backend_api* api, flyx_bmodel* bm, const interfaces::Model& model, int rows,
                  flyx_plan** out, bool temporary = false);

// Lower the prefill plan and round plans via the backend API (see core/plan/plans.h for Plans fields).
bool build(const flyx_backend_api* api, flyx_bmodel* bm, const interfaces::Model& model, int prefill_chunk,
           int fixed_width, bool given, bool draft_trees, Plans* out, std::string* err, bool adaptive = true);

}  // namespace flyx::plan
