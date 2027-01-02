// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The copies of a pass that may still run, by the step that issued them.  Its pull leaves the pieces' host copies
// clean, and its write-backs make theirs valid, once the copies are over: when that is known, a slot is settled.  There
// are `pull_ahead + 1` slots, which the steps take in turn (the pull before the first step counts as step -1's).
#pragma once

#include "backends/cuda/runtime/paged/cuda_handles.h"
#include "backends/cuda/runtime/paged/intervals.h"
#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/paged/step_lists.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

class StepCopies {
 public:
  struct WriteBack {
    int object = -1;
    size_t offset = 0;
    size_t bytes = 0;
    const uint8_t* bounce = nullptr;  // the pinned memory it went to, on its way to a pageable host copy
  };
  struct Slot {
    Slot();
    CudaEvent pulled, written;  // recorded behind the copies
    std::vector<StepPiece> pulls;
    std::vector<WriteBack> writes;
    bool awaited = false;  // the step that reads the pull has not started
  };

  // `pull_over`: what else a slot's pull held, once it is settled.
  StepCopies(ObjectTable& table, std::function<void(size_t slot)> pull_over)
      : table_(table), pull_over_(std::move(pull_over)) {}

  // Slots for a pass whose pulls are for `pull_ahead` steps later.  Nothing runs yet.
  void resize(int pull_ahead);
  int pull_ahead() const { return slots_.empty() ? 1 : int(slots_.size()) - 1; }
  size_t slot_of(int step) const { return size_t(step + int(slots_.size())) % slots_.size(); }
  Slot& operator[](size_t slot) { return slots_[slot]; }

  // Each waits for the copies to be over.
  void settle_pull(size_t slot);
  void settle_writes(size_t slot);
  void settle_pulls();
  void settle_writes();
  void settle_pulls_of(int object);
  void settle_writes_of(int object);
  // The pulls that are over already.
  void poll_pulls();
  // Settles the write-backs, and forgets those whose copy failed: their bytes stay dirty on the device.
  void land_writes() noexcept;
  void forget() noexcept;

  bool writing() const;
  // Whether the link copies for the pass, or is about to.
  bool busy() const;

  // Takes the object's bytes that the copies on their way will make valid, or clean, off `ranges`.
  void subtract_writes(int object, Intervals* ranges) const;
  void subtract_pulls(int object, Intervals* ranges) const;

 private:
  ObjectTable& table_;
  const std::function<void(size_t)> pull_over_;
  std::vector<Slot> slots_;
};

}  // namespace flyx::cuda::paged
