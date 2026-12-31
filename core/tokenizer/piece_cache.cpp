// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/tokenizer/piece_cache.h"

#include <cstring>
#include <mutex>

#include "core/tokenizer/text_hash.h"

namespace flyx {

PieceCache::Key::Key(std::string_view t) : text(t) {
  if (t.size() <= 4) {
    packed = pack_text(t);
    hash = fold_hash(mix_bits((uint64_t(packed) | (uint64_t(t.size()) << 32)) ^ 0x9e3779b97f4a7c15ULL));
  } else {
    hash = hash_text(t);
  }
}

const PieceCache::Slot* PieceCache::find(const Key& key) const {
  const size_t n = key.text.size();
  if (n > kPieceBytes) return nullptr;
  if (n <= 4)
    return slots_.find(key.hash, [&](const Slot& s) {
      return s.key == key.packed && s.key_bytes == n;
    });
  const char* const keys = keys_.data();
  return slots_.find(key.hash, [&](const Slot& s) {
    return s.key_hash == key.hash && s.key_bytes == n && std::memcmp(keys + s.key, key.text.data(), n) == 0;
  });
}

void PieceCache::keep(const Key& key, const int32_t* ids, size_t n) {
  if (key.text.size() > kPieceBytes || slots_.size() >= kPieces || n == 0 || find(key)) return;
  slots_.reserve(2048);
  Slot s{key.hash, key.packed, uint32_t(ids[0]), uint16_t(key.text.size()), uint16_t(n)};
  if (key.text.size() > 4) {
    s.key = uint32_t(keys_.size());
    keys_.insert(keys_.end(), key.text.begin(), key.text.end());
  }
  if (n > 1) {
    s.ids = uint32_t(ids_.size());
    ids_.insert(ids_.end(), ids, ids + n);
  }
  slots_.insert(s, [](const Slot&) { return false; });
}

void PieceCache::append(const std::vector<std::string_view>& pieces, const Encode& encode, std::vector<int32_t>* out) {
  // From the first piece that is not kept on: each piece's tokens, `n` of `ids` from `at` on, and the pieces that are
  // to be encoded, each once.
  struct Span {
    uint32_t at, n;
  };
  struct Missing {
    Key key;
    Span ids;
  };
  struct MissingSlot {
    uint32_t key_hash = 0, index = UINT32_MAX;
    bool empty() const { return index == UINT32_MAX; }
    size_t hash() const { return key_hash; }
  };
  std::vector<int32_t> ids;
  std::vector<Span> spans;  // n 0: of missing piece `at`
  std::vector<Missing> missing;
  bool room;
  {
    std::shared_lock lock(mu_);
    const int32_t* const kept_ids = ids_.data();
    size_t i = 0;
    for (; i < pieces.size(); ++i) {
      const Slot* kept = find(Key(pieces[i]));
      if (!kept) break;
      if (kept->n_ids == 1) out->push_back(int32_t(kept->ids));
      else out->insert(out->end(), kept_ids + kept->ids, kept_ids + kept->ids + kept->n_ids);
    }
    if (i == pieces.size()) return;
    room = slots_.size() < kPieces;
    spans.reserve(pieces.size() - i);
    FlatTable<MissingSlot> known;
    for (; i < pieces.size(); ++i) {
      const Key key(pieces[i]);
      if (const Slot* kept = find(key)) {
        spans.push_back({uint32_t(ids.size()), kept->n_ids});
        if (kept->n_ids == 1) ids.push_back(int32_t(kept->ids));
        else ids.insert(ids.end(), kept_ids + kept->ids, kept_ids + kept->ids + kept->n_ids);
        continue;
      }
      const uint32_t index = known.insert({key.hash, uint32_t(missing.size())}, [&](const MissingSlot& s) {
        return s.key_hash == key.hash && missing[s.index].key.text == key.text;
      }).index;
      if (index == missing.size()) missing.push_back({key, {0, 0}});
      spans.push_back({index, 0});
    }
  }
  std::vector<int32_t> piece_ids;
  piece_ids.reserve(64);
  for (Missing& m : missing) {
    encode(m.key.text, &piece_ids);
    m.ids = {uint32_t(ids.size()), uint32_t(piece_ids.size())};
    ids.insert(ids.end(), piece_ids.begin(), piece_ids.end());
  }
  if (room) {
    std::unique_lock lock(mu_);
    for (const Missing& m : missing) keep(m.key, ids.data() + m.ids.at, m.ids.n);
  }
  for (Span s : spans) {
    if (s.n == 0) s = missing[s.at].ids;
    out->insert(out->end(), ids.begin() + s.at, ids.begin() + s.at + s.n);
  }
}

void PieceCache::clear() {
  std::unique_lock lock(mu_);
  slots_.clear();
  keys_.clear();
  ids_.clear();
}

}  // namespace flyx
