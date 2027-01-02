// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The device ranges a pass holds: what its steps pulled or allocated and have not released yet.
#pragma once

#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/paged/step_lists.h"

#include <cstddef>
#include <optional>
#include <vector>

namespace flyx::cuda::paged {

class PassRanges {
 public:
  struct Range {
    StepPiece piece;
    int step = -1;      // the step that acquired it (-1: before the first)
    int for_step = -1;  // the step that uses it
  };

  PassRanges(ObjectTable& table, VmmStats& vmm) : table_(table), vmm_(vmm) {}

  // Binds the piece to its place in the streaming arena; one without a place there is mapped at its own address.
  void acquire(const StepPiece& piece, int step, int for_step);
  // Lets go of the piece.  The range it was acquired as, where that is this very piece at its place in the arena.
  std::optional<Range> release(const StepPiece& piece);
  // Lets go of everything acquired since the list held `count` ranges, the newest first.
  void release_since(size_t count) noexcept;
  // The ranges stay held, and are another's to release.
  void hand_over() { ranges_.clear(); }

  const std::vector<Range>& ranges() const { return ranges_; }

 private:
  void let_go(const StepPiece& piece);
  void forget(const StepPiece& piece);

  ObjectTable& table_;
  VmmStats& vmm_;
  std::vector<Range> ranges_;  // in the order they were acquired
};

}  // namespace flyx::cuda::paged
