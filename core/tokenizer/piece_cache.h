// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The tokens of the pieces a tokenizer met before: words come back, so most of a text's are here.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <shared_mutex>
#include <string_view>
#include <vector>

#include "core/tokenizer/flat_table.h"

namespace flyx {

class PieceCache {
 public:
  using Encode = std::function<void(std::string_view piece, std::vector<int32_t>* ids)>;

  // Appends the tokens of each piece (none empty) in turn: those kept here, and `encode`'s for the pieces that are not,
  // asked once a piece, with no lock held, and kept from then on.  Safe to call from several threads at once.
  void append(const std::vector<std::string_view>& pieces, const Encode& encode, std::vector<int32_t>* out);
  void clear();

 private:
  // Long pieces (a run of letters without a space) are rare and would take the room of thousands of words: they are
  // encoded each time.
  static constexpr size_t kPieces = 200000, kPieceBytes = 256;
  struct Key {
    std::string_view text;
    uint32_t packed = 0;  // a text of up to 4 bytes itself
    uint32_t hash = 0;
    explicit Key(std::string_view t);
  };
  struct Slot {
    uint32_t key_hash = 0;
    uint32_t key = 0;       // a text of up to 4 bytes itself, else where in keys_ it is
    uint32_t ids = 0;       // a single token itself, else where in ids_ they are
    uint16_t key_bytes = 0;  // 0: no entry
    uint16_t n_ids = 0;
    bool empty() const { return key_bytes == 0; }
    size_t hash() const { return key_hash; }
  };
  const Slot* find(const Key& key) const;
  void keep(const Key& key, const int32_t* ids, size_t n);

  std::shared_mutex mu_;
  FlatTable<Slot> slots_;
  std::vector<char> keys_;
  std::vector<int32_t> ids_;
};

}  // namespace flyx
