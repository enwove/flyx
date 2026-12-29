// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The pinned ring a pass stages its pageable pieces through.  kept_stage_ring_bytes, which says when a pass keeps the
// ring of the one before, is declared beside WalkOptions::stage_ring_floor_bytes (core/plan/resource_walk.h).
#pragma once

#include <cstdint>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/resource_walk.h"

namespace flyx::plan {

// The fewest bytes the ring of a walk's stage and pull lists works in: no slot overwritten while a pull reads it, no
// stall mid-pass where it wraps.  `max_stage_piece_bytes`: the largest piece staged (0: none, no ring).
uint64_t compute_stage_ring_bytes(const interfaces::ResourceManifest& m, const WalkResult& r, int pull_ahead,
                                  uint64_t max_stage_piece_bytes);

}  // namespace flyx::plan
