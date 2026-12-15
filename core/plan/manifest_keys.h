// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace flyx::plan {

// A walk or projection inserts at most one key per manifest object. Keep the
// load below one half and compare the full key, including a possible zero key.
class ManifestKeys {
 public:
  explicit ManifestKeys(size_t objects) : table_(std::bit_ceil(2 * objects + 1)) {}

  bool insert(uint64_t key) {
    if (!key) {
      if (zero_) return false;
      zero_ = true;
      return true;
    }
    const size_t mask = table_.size() - 1;
    size_t i = size_t(((key ^ (key >> 32)) * 0x9e3779b97f4a7c15ull) >> 16) & mask;
    while (table_[i]) {
      if (table_[i] == key) return false;
      i = (i + 1) & mask;
    }
    table_[i] = key;
    return true;
  }

 private:
  std::vector<uint64_t> table_;
  bool zero_ = false;
};

// ManifestKeys that also maps each key to a non-negative value (an object id): the first insert of a key wins.
class ManifestKeyIndex {
 public:
  explicit ManifestKeyIndex(size_t objects) : keys_(std::bit_ceil(2 * objects + 1)), values_(keys_.size(), -1) {}

  bool insert(uint64_t key, int value) {
    if (!key) {
      if (zero_value_ >= 0) return false;
      zero_value_ = value;
      return true;
    }
    const size_t i = slot(key);
    if (keys_[i]) return false;
    keys_[i] = key;
    values_[i] = value;
    return true;
  }

  // The value inserted with `key`, or -1.
  int find(uint64_t key) const {
    if (!key) return zero_value_;
    const size_t i = slot(key);
    return keys_[i] ? values_[i] : -1;
  }

 private:
  // The slot holding `key`, or the empty slot where it would go.
  size_t slot(uint64_t key) const {
    const size_t mask = keys_.size() - 1;
    size_t i = size_t(((key ^ (key >> 32)) * 0x9e3779b97f4a7c15ull) >> 16) & mask;
    while (keys_[i] && keys_[i] != key) i = (i + 1) & mask;
    return i;
  }

  std::vector<uint64_t> keys_;
  std::vector<int> values_;
  int zero_value_ = -1;
};

}  // namespace flyx::plan
