// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// An open-addressed hash table in one allocation: a vocabulary's tokens by their text, its merges by their pair, the
// pieces a tokenizer met before.
#pragma once

#include <algorithm>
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

  // The table of n entries, entry(i) the i-th; of those that are the `same`, the first.
  template <class Entry, class Same>
  void build(size_t n, Entry&& entry, Same&& same) {
    clear();
    reserve(n);
    look_ahead(
        n,
        [&](size_t i) {
          const Slot s = entry(i);
          prefetch_write(&slots_[s.hash() & mask_]);
          return s;
        },
        [&](size_t, const Slot& s) {
          if (!s.empty()) insert(s, [&](const Slot& o) { return same(o, s); });
        });
  }

 private:
  std::vector<Slot> slots_;
  size_t mask_ = 0, used_ = 0;
};

}  // namespace flyx
