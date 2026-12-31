// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// An open-addressed hash table in one allocation: the tokenizer's tokens by their text, its merges by their pair, the
// pieces it met before.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <vector>

#include "core/prefetch.h"

namespace flyx {

// A Slot is a few words that hold an entry or nothing (empty(), as one made by default is) and know their key's
// hash().  At most half of the slots are used, and an entry is in the first free one from its hash on.
template <class Slot>
class FlatTable {
 public:
  size_t size() const { return used_; }
  void clear() { *this = FlatTable{}; }

  // The entry of this hash that `is` the one asked for; null: none.
  template <class Is>
  const Slot* find(size_t hash, Is&& is) const {
    if (slots_.empty()) return nullptr;
    for (size_t i = hash & mask_;; i = (i + 1) & mask_) {
      const Slot& s = slots_[i];
      if (s.empty()) return nullptr;
      if (is(s)) return &s;
    }
  }
  // An entry of this hash is asked for soon.
  void prefetch(size_t hash) const {
    if (!slots_.empty()) prefetch_read(&slots_[hash & mask_]);
  }

  // Adds an entry, unless one that `is` it is there already; the one that is in the table then.
  template <class Is>
  const Slot& insert(const Slot& entry, Is&& is) {
    reserve(used_ + 1);
    size_t i = entry.hash() & mask_;
    for (; !slots_[i].empty(); i = (i + 1) & mask_)
      if (is(slots_[i])) return slots_[i];
    ++used_;
    return slots_[i] = entry;
  }

  void reserve(size_t entries) {
    if (2 * entries <= slots_.size()) return;
    std::vector<Slot> old(std::bit_ceil(std::max<size_t>(2 * entries, 16)));
    old.swap(slots_);
    mask_ = slots_.size() - 1;
    for (const Slot& s : old) {
      if (s.empty()) continue;
      size_t i = s.hash() & mask_;
      while (!slots_[i].empty()) i = (i + 1) & mask_;
      slots_[i] = s;
    }
  }

  // The table of n entries, entry(i) the i-th; of those that are the `same`, the first.  A vocabulary's table is
  // larger than the caches: each entry's slot is asked of memory some entries before it is written.
  template <class Entry, class Same>
  void build(size_t n, Entry&& entry, Same&& same) {
    constexpr size_t kAhead = 16;
    clear();
    reserve(n);
    std::array<Slot, kAhead> next;
    for (size_t i = 0; i < n + kAhead; ++i) {
      Slot& turn = next[i % kAhead];
      if (!turn.empty()) insert(turn, [&](const Slot& s) { return same(s, turn); });
      turn = i < n ? entry(i) : Slot{};
      if (i < n) prefetch_write(&slots_[turn.hash() & mask_]);
    }
  }

 private:
  std::vector<Slot> slots_;
  size_t mask_ = 0, used_ = 0;
};

}  // namespace flyx
