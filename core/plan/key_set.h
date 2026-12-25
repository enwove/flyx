// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// KeySet and KeyMap: a set of 64-bit object keys, and a map from them, as the planner and the allocator hold them per
// plan (a model with many experts names ~10^4 keys).  The entries lie in one array with an open-addressed index over
// it, and copies share both until one of them changes: copying one, and comparing it with a copy of itself, take
// constant time.  Iteration runs in no particular order, and a change invalidates every iterator.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace flyx::plan {

// What both hold in common: the entries (Entry: the key itself, or a pair starting with it) and the index over them.
template <class Entry>
class SharedKeyTable {
 public:
  using key_type = uint64_t;
  using value_type = Entry;
  using const_iterator = const Entry*;
  using iterator = const_iterator;

  size_t size() const { return t_ ? t_->entries.size() : 0; }
  bool empty() const { return size() == 0; }
  const_iterator begin() const { return t_ ? t_->entries.data() : nullptr; }
  const_iterator end() const { return begin() + size(); }

  const_iterator find(uint64_t key) const {
    if (empty()) return end();
    const uint32_t at = t_->index[t_->slot(key)];
    return at != 0 ? begin() + (at - 1) : end();
  }
  // find for a caller that asks for keys in the order they were added: *next (begin() at first) is looked at before
  // the index, and left past the entry found.
  const_iterator find_next(uint64_t key, const_iterator* next) const {
    const const_iterator at = *next != end() && key_of(**next) == key ? *next : find(key);
    if (at != end()) *next = at + 1;
    return at;
  }
  bool contains(uint64_t key) const { return !empty() && t_->index[t_->slot(key)] != 0; }
  size_t count(uint64_t key) const { return contains(key) ? 1 : 0; }

  void clear() { t_.reset(); }
  void reserve(size_t n) {
    if (n > 0) own().grow(n);
  }

  size_t erase(uint64_t key) {
    if (!contains(key)) return 0;
    Table& t = own();
    size_t hole = t.slot(key);
    const size_t at = t.index[hole] - 1;
    // The last entry takes the erased one's place in the array.
    if (at + 1 != t.entries.size()) {
      t.index[t.slot(key_of(t.entries.back()))] = uint32_t(at + 1);
      std::swap(t.entries[at], t.entries.back());
    }
    // Entries probed past the hole move back into it, so no search stops short of them.
    const size_t mask = t.index.size() - 1;
    for (size_t i = (hole + 1) & mask; t.index[i] != 0; i = (i + 1) & mask) {
      const size_t home = mix(key_of(t.entries[t.index[i] - 1])) & mask;
      if (((i - home) & mask) < ((i - hole) & mask)) continue;
      t.index[hole] = t.index[i];
      hole = i;
    }
    t.index[hole] = 0;
    t.entries.pop_back();
    t.mixed ^= mix(key);
    return 1;
  }

  // Of the keys alone: equal for equal sets of keys, whatever order they were added in.
  uint64_t hash() const { return uint64_t(size()) * 0x9e3779b97f4a7c15ull ^ (t_ ? t_->mixed : 0); }

 protected:
  static uint64_t key_of(uint64_t key) { return key; }
  template <class V>
  static uint64_t key_of(const std::pair<uint64_t, V>& entry) {
    return entry.first;
  }

  // splitmix64's finalizer: object keys pack small fields into high bits, so every bit is spread before masking.
  static uint64_t mix(uint64_t k) {
    uint64_t z = k + 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }

  struct Table {
    std::vector<Entry> entries;
    std::vector<uint32_t> index;  // a power of two of slots, at most half taken: an entry's place + 1, or 0
    uint64_t mixed = 0;           // the XOR of every key's mix()

    // The slot of `key`, or the empty one where it would go.
    size_t slot(uint64_t key) const {
      const size_t mask = index.size() - 1;
      size_t i = mix(key) & mask;
      while (index[i] != 0 && key_of(entries[index[i] - 1]) != key) i = (i + 1) & mask;
      return i;
    }
    void grow(size_t n) {
      if (2 * n <= index.size()) return;
      size_t slots = index.empty() ? 16 : index.size();
      while (slots < 2 * n) slots *= 2;
      entries.reserve(slots / 2);
      index.assign(slots, 0);
      for (size_t i = 0; i < entries.size(); ++i) index[slot(key_of(entries[i]))] = uint32_t(i + 1);
    }
  };

  // The table to change: this one's own (a shared one is copied first).
  Table& own() {
    if (!t_) {
      t_ = std::make_shared<Table>();
    } else if (t_.use_count() != 1) {
      t_ = std::make_shared<Table>(*t_);
    } else {
      std::atomic_thread_fence(std::memory_order_acquire);  // a copy another thread just dropped was read before this
    }
    return *t_;
  }

  // The place of `key`'s entry, added as `entry` when there is none (`added`).
  template <class E>
  size_t place_of(uint64_t key, E&& entry, bool* added) {
    if (!empty()) {
      if (const uint32_t at = t_->index[t_->slot(key)]) {
        *added = false;
        return at - 1;
      }
    }
    Table& t = own();
    t.grow(t.entries.size() + 1);
    t.entries.push_back(std::forward<E>(entry));
    t.index[t.slot(key)] = uint32_t(t.entries.size());
    t.mixed ^= mix(key);
    *added = true;
    return t.entries.size() - 1;
  }

  std::shared_ptr<Table> t_;
};

class KeySet : public SharedKeyTable<uint64_t> {
 public:
  KeySet() = default;
  KeySet(std::initializer_list<uint64_t> keys) { insert(keys.begin(), keys.end()); }

  std::pair<const_iterator, bool> insert(uint64_t key) {
    bool added = false;
    const size_t at = place_of(key, key, &added);
    return {begin() + at, added};
  }
  template <class It>
  void insert(It first, It last) {
    for (; first != last; ++first) insert(uint64_t(*first));
  }

  void swap(KeySet& o) noexcept { t_.swap(o.t_); }

  bool operator==(const KeySet& o) const {
    if (t_ == o.t_) return true;
    if (size() != o.size() || hash() != o.hash()) return false;
    for (uint64_t k : *this)
      if (!o.contains(k)) return false;
    return true;
  }
};

template <class V>
class KeyMap : public SharedKeyTable<std::pair<uint64_t, V>> {
  using Base = SharedKeyTable<std::pair<uint64_t, V>>;
  using Base::t_;

 public:
  using mapped_type = V;

  const V& at(uint64_t key) const {
    const auto it = this->find(key);
    if (it == this->end()) throw std::out_of_range("KeyMap::at: no such key");
    return it->second;
  }
  // The value of `key` to write, added when there is none.
  V& operator[](uint64_t key) {
    bool added = false;
    const size_t at = this->place_of(key, std::pair<uint64_t, V>{key, V{}}, &added);
    return this->own().entries[at].second;
  }

  void swap(KeyMap& o) noexcept { t_.swap(o.t_); }

  bool operator==(const KeyMap& o) const {
    if (t_ == o.t_) return true;
    if (this->size() != o.size() || this->hash() != o.hash()) return false;
    // Maps filled in one order hold each key at one place: only an entry elsewhere is searched for.
    const auto* theirs = o.begin();
    for (const auto& e : *this) {
      const auto* t = theirs++;
      if (t->first != e.first) t = o.find(e.first);
      if (t == o.end() || !(t->second == e.second)) return false;
    }
    return true;
  }
};

}  // namespace flyx::plan
