// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The device memory of a walk whose pieces are placed and whose arena is sized (core/plan/resource_walk.h): what the
// pool holds at each step, and what mapping it costs.
#pragma once

#include "core/plan/resource_walk.h"
#include "core/plan/walk_index.h"

namespace flyx::plan {

// Each step's arena_live_bytes, with the arena mapped once, and its peak.
void measure_arena_live(const WalkOptions& options, WalkResult& r);

// Each step's held_bytes and its peak: the granules the pool holds, as PagedRuntime::load_plan's simulation counts
// them.
void measure_held(const WalkIndex& index, const WalkPlan& plan, const WalkOptions& options, WalkResult& r);

// Each step's map, unmap and access calls and their time by options.vmm (nothing without one).
void price_mapping(const WalkIndex& index, const WalkPlan& plan, const WalkOptions& options, WalkResult& r);

}  // namespace flyx::plan
