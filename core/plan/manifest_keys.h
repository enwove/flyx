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

}  // namespace flyx::plan
