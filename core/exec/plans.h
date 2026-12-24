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

// The plan of prompt passes of up to `rows` rows on a session's bound decode layout, in the row buffers each session
// keeps for them (flyx_program::bound, flyx_seq_layout::bound_pass_rows).
int lower_bound_prefill(const flyx_backend_api* api, flyx_bmodel* bm, const interfaces::Model& model, int rows,
                        flyx_plan** out);

// Reject widths beyond the model's launch limit.
bool user_prefill_width_refused(const flyx_backend_api* api, flyx_bmodel* bm, int rows, std::string* err);

// Lower the load's prefill, vision and round programs with explicit placement and order.  fixed_width >= 0 pins each
// drafter's round at that many drafts (0: plain decoding only); draft_trees: each drafter's tree rounds beside its
// chains (draft_tree_widths), or with a pinned width its tree of that many drafts (at most FLYX_MAX_ROWS - 1) in place
// of its chain, where the backend lowers one (else the chain).
bool build(const flyx_backend_api* api, flyx_bmodel* bm, const interfaces::Model& model, int prefill_chunk,
           int fixed_width, bool given, bool draft_trees, Plans* out, std::string* err, bool adaptive = true);

}  // namespace flyx::plan
