// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What each step of a pass pulls, allocates, writes back and releases, as the resource walk planned it: what
// StepExecutor runs (step_executor.h).
#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace flyx::cuda::paged {

inline constexpr size_t kNoArenaOffset = ~size_t(0);

struct StepPiece {
  int object = -1;
  int slice = 0;
  size_t bytes = 0;
  size_t offset = 0;
  size_t arena_offset = kNoArenaOffset;  // byte offset inside streaming arena, or kNoArenaOffset (lent/fixed-VA)
  int copy_group = -1;                   // >= 0: consecutive pull pieces sharing copy_group form one CoalescedCopy
  bool promote_in_place = false;         // FLYX_RES_PIECE_PROMOTE: lands at its decode slot and survives to pass end
  bool in_arena() const { return bytes > 0 && arena_offset != kNoArenaOffset; }
};

struct StepEntry {
  int kind = 0;  // matches core/interfaces/resource_manifest.h StepKind
  int visit = -1;
  int physical_layer = -1;
  int chunk = 0;
  int slice = 0;
  int rows = 0;
  size_t workspace_bytes = 0;
  size_t workspace_arena_offset = kNoArenaOffset;  // where in the streaming arena
  bool has_workspace() const { return workspace_bytes > 0 && workspace_arena_offset != kNoArenaOffset; }
  std::vector<StepPiece> pull_for_next;
  std::vector<StepPiece> allocate;
  std::vector<StepPiece> write_back;
  std::vector<StepPiece> release;
  std::vector<StepPiece> release_host;  // whole objects whose host backing is freed after this step (walk-driven)
  std::vector<StepPiece> stage;         // pageable pieces to copy into the pinned staging ring at this step
};

struct StepLists {
  int workspace_object = -1;  // ObjectTable id the steps' workspaces are bound to (-1 if none)
  int pull_ahead = 1;         // steps ahead to issue pull_for_next pieces (>= 1): step i's are for step i + pull_ahead
  int stage_ahead = 0;        // steps before the pull issue a stage is emitted (informational; lists carry timing)
  size_t arena_begin = 0;            // where the arena begins in the pool
  size_t carried_prefill_bytes = 0;  // the arena's first bytes, written by prefill compute from step 0
  size_t stage_ring_bytes = 0;  // capacity priced by ResourceWalk, including FIFO wrap
  std::vector<StepPiece> pull_before_first;
  std::vector<StepPiece> stage_before_first;
  std::vector<StepEntry> steps;

  // The step's workspace as a piece; one of no bytes where it has none.
  StepPiece workspace(const StepEntry& step) const {
    if (workspace_object < 0 || !step.has_workspace()) return {};
    return {workspace_object, 0, step.workspace_bytes, 0, step.workspace_arena_offset};
  }

  size_t largest_stage() const {
    size_t largest = 0;
    for (const auto& p : stage_before_first) largest = std::max(largest, p.bytes);
    for (const auto& st : steps)
      for (const auto& p : st.stage) largest = std::max(largest, p.bytes);
    return largest;
  }
};

}  // namespace flyx::cuda::paged
