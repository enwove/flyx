// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a pass puts in the streaming arena, read from its walk: each streamed piece's lifetime, and the blocks they are
// packed as (arena_packer.h).  Also what the arena takes and which experts lie side by side, which the plan's checker
// (stream_arena_check.cpp) asks again.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/arena_packer.h"
#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"

namespace flyx::plan {

// Whether the arena holds objects placed so (`include_lent`: lent ones too), and objects of that kind.
bool keep_in_arena(Keep keep, bool include_lent);
bool kind_in_mask(interfaces::ObjectKind kind, uint32_t mask);

// Every streamed piece's lifetime, in the order the walk acquires them (its id is its index).
struct PassLifetimes {
  std::string error;  // empty: the walk's acquires and releases match
  std::vector<StreamLifetime> all;
  // Per lifetime, whether its bytes are written back as it is released; empty unless options.optimize_wb_overlap.
  std::vector<uint8_t> written_back;

  bool is_written_back(int id) const { return !written_back.empty() && written_back[size_t(id)] != 0; }
};
PassLifetimes read_lifetimes(const interfaces::ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk,
                             const StreamArenaOptions& options);

// Which of a layer's expert groups are neighbours in host memory.  A layer's groups lie back to back in one slab for
// each host tier (pinned, pageable), in expert order.
struct ExpertSlabs {
  std::vector<int> rank;  // per object: its place in its slab, -1 for what is no layer's expert group
  // Every slab holds disjoint expert ranges in object order, so groups that are not neighbours by rank are not
  // neighbours by expert index either.
  bool disjoint = true;

  bool adjacent(int prev, int next) const {
    return rank[size_t(prev)] >= 0 && rank[size_t(next)] == rank[size_t(prev)] + 1;
  }
};
ExpertSlabs read_expert_slabs(const interfaces::ResourceManifest& m, const WalkPlan& wp);
// The host tier an expert group's copy is in: 0 pinned, 1 pageable.
uint8_t expert_host_tier(const WalkPlan& wp, int object);
// Adjacent in model order, whatever the tiers.
bool are_experts_adjacent(const interfaces::ResourceObject& prev, const interfaces::ResourceObject& next);

struct ArenaBlocks {
  std::vector<ArenaBlock> blocks;
  std::vector<int> members;  // lifetime ids; a block's are a range of these, in ascending model order
};
// Groups the lifetimes into blocks: experts pulled and released together that one copy can bring; every piece of one
// object that leaves together; and, with `workspace`, each step's workspace.
ArenaBlocks group_into_blocks(const interfaces::ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk,
                              const StreamArenaOptions& options, const PassLifetimes& pass, bool workspace);

}  // namespace flyx::plan
