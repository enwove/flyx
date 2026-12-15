// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Allocation-light sets for the paged runtime's per-plan CPU work (pure C++, no CUDA).  A plan names ~10^4 objects;
// node-based std::unordered_set / unordered_map allocate one heap node per entry on every load_plan.
//   FlatU64Set: open-addressed set of 64-bit object keys in one power-of-two array (linear probing, key 0 kept aside).
//   TidFlags:   membership of dense table ids (0..table size) in one byte per id; negative ids in a side list.
// Membership only: neither is iterated, so callers that walk a set in its order keep their node-based containers.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace flyx::cuda::paged {

class FlatU64Set {
 public:
  explicit FlatU64Set(size_t expected = 0) { rehash(capacity_for(expected)); }

  // True when `key` was not in the set (and is now).
  bool insert(uint64_t key) {
    if (key == 0) {
      if (has_zero_) return false;
      has_zero_ = true;
      ++size_;
      return true;
    }
    if ((nonzero_ + 1u) * 2u > slots_.size()) rehash(slots_.size() * 2u);
    size_t i = mix(key) & mask_;
    for (;;) {
      if (slots_[i] == key) return false;
      if (slots_[i] == 0) {
        slots_[i] = key;
        ++nonzero_;
        ++size_;
        return true;
      }
      i = (i + 1u) & mask_;
    }
  }

  bool contains(uint64_t key) const {
    if (key == 0) return has_zero_;
    size_t i = mix(key) & mask_;
    for (;;) {
      if (slots_[i] == key) return true;
      if (slots_[i] == 0) return false;
      i = (i + 1u) & mask_;
    }
  }

  size_t size() const { return size_; }

 private:
  static size_t capacity_for(size_t expected) {
    size_t cap = 16;
    while (cap < expected * 2u) cap *= 2u;
    return cap;
  }

  // splitmix64's finalizer: object keys pack small fields into high bits, so spread every bit before masking.
  static size_t mix(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return size_t(x);
  }

  void rehash(size_t cap) {
    std::vector<uint64_t> old;
    old.swap(slots_);
    slots_.assign(cap, 0);
    mask_ = cap - 1u;
    for (uint64_t k : old) {
      if (k == 0) continue;
      size_t i = mix(k) & mask_;
      while (slots_[i] != 0) i = (i + 1u) & mask_;
      slots_[i] = k;
    }
  }

  std::vector<uint64_t> slots_;
  size_t mask_ = 0;
  size_t nonzero_ = 0;
  size_t size_ = 0;
  bool has_zero_ = false;
};

class TidFlags {
 public:
  explicit TidFlags(size_t n = 0) : flags_(n, 0) {}

  // True when `tid` was not set (and is now).
  bool insert(int tid) {
    if (tid < 0) {
      if (std::find(negative_.begin(), negative_.end(), tid) != negative_.end()) return false;
      negative_.push_back(tid);
      return true;
    }
    const size_t i = size_t(tid);
    if (i >= flags_.size()) flags_.resize(i + 1u, 0);
    if (flags_[i]) return false;
    flags_[i] = 1;
    return true;
  }

  bool contains(int tid) const {
    if (tid < 0) return std::find(negative_.begin(), negative_.end(), tid) != negative_.end();
    return size_t(tid) < flags_.size() && flags_[size_t(tid)] != 0;
  }

 private:
  std::vector<uint8_t> flags_;
  std::vector<int> negative_;
};

}  // namespace flyx::cuda::paged
