// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// In-place promotion: a prompt pass pulls weights the decode after it keeps resident.  A pull whose last use is near
// the pass's end can land at the very address its decode slot has, and stay: the decode then finds it there and copies
// nothing.  The arena never grows for it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/arena_blocks.h"
#include "core/plan/arena_packer.h"
#include "core/plan/pool_layout.h"

namespace flyx::plan {

struct PromotedArena {
  std::vector<ArenaBlock> blocks;  // the pass's, with each promoted lifetime a block of its own (same members list)
  Packing packing;
};

struct PromotionLimits {
  uint64_t arena_base = 0;  // where the packed range begins in the pool the decode's slots are placed in
  uint64_t align = 0;
  int n_steps = 0;
  uint64_t cap_end = 0;             // no packing may end past it
  bool avoid_write_backs = false;   // nor, where set, have more write-back overlaps than this
  size_t write_back_overlaps = 0;
};

// The most pulls, latest first used, that fit pinned at their slots of `decode` until the pass's end with everything
// else packed again around them, inside `limits`.  Nothing where none fits.
std::optional<PromotedArena> promote_in_place(const interfaces::ResourceManifest& m, const PassLifetimes& pass,
                                              const ArenaBlocks& arena, const PoolLayout& decode,
                                              const PromotionLimits& limits, ArenaPacker& packer);

}  // namespace flyx::plan
