// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/pool_contents.h"

#include <iterator>

namespace flyx::cuda::paged {

void PoolContents::move_to(const uint8_t* base) {
  if (base == base_) return;
  clear();
  base_ = base;
}

void PoolContents::clear() {
  ++changes_;
  slots_.clear();
  by_offset_.clear();
}

PoolContents::Slots::iterator PoolContents::erase(Slots::iterator it) {
  ++changes_;
  by_offset_.erase(it->second.offset);
  return slots_.erase(it);
}

void PoolContents::erase(int tid) {
  if (const auto it = slots_.find(tid); it != slots_.end()) (void)erase(it);
}

void PoolContents::mark(PoolSlot slot) {
  if (!slot.bytes) return;
  ++changes_;
  erase(slot.tid);
  const size_t end = slot.offset + slot.bytes;
  auto under = by_offset_.lower_bound(slot.offset);
  if (under != by_offset_.begin()) {
    const auto before = std::prev(under);
    const PoolSlot& s = slots_.at(before->second);
    if (s.offset + s.bytes > slot.offset) under = before;
  }
  while (under != by_offset_.end() && under->first < end) {
    slots_.erase(under->second);
    under = by_offset_.erase(under);
  }
  slots_[slot.tid] = slot;
  by_offset_[slot.offset] = slot.tid;
}

}  // namespace flyx::cuda::paged
