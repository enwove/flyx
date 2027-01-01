// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The objects whose bytes the phase pool holds, whole and current, each in one slot.  Writing an object into the pool
// ends the entries of what lay there.
#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <unordered_map>

namespace flyx::cuda::paged {

struct PoolSlot {
  int tid = -1;
  size_t offset = 0;
  size_t bytes = 0;
};

class PoolContents {
 public:
  // The pool's memory is at `base`: what it held elsewhere is gone.
  void move_to(const uint8_t* base);
  bool is_at(const uint8_t* base) const { return base && base == base_; }

  void mark(PoolSlot slot);
  void erase(int tid);
  template <class Pred>
  void erase_if(Pred&& pred) {
    for (auto it = slots_.begin(); it != slots_.end();) it = pred(it->second) ? erase(it) : std::next(it);
  }
  void clear();

  const PoolSlot* find(int tid) const {
    const auto it = slots_.find(tid);
    return it == slots_.end() ? nullptr : &it->second;
  }
  bool holds(const PoolSlot& slot) const {
    const PoolSlot* const held = find(slot.tid);
    return held && held->offset == slot.offset && held->bytes == slot.bytes;
  }
  const std::unordered_map<int, PoolSlot>& slots() const { return slots_; }
  // Advances with every change.
  uint64_t changes() const { return changes_; }

 private:
  using Slots = std::unordered_map<int, PoolSlot>;
  Slots::iterator erase(Slots::iterator it);

  const uint8_t* base_ = nullptr;
  Slots slots_;
  std::map<size_t, int> by_offset_;  // no two overlap
  uint64_t changes_ = 0;
};

}  // namespace flyx::cuda::paged
