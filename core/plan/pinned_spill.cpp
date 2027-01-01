// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/pinned_spill.h"

#include "core/plan/manifest_objects.h"
#include "core/plan/sort_value.h"

#include <algorithm>
#include <tuple>

namespace flyx::plan {

namespace {

// The pinned bytes, counted in whole granules.
class Ledger {
 public:
  Ledger(const PinnedRoom& room, const std::vector<PinnedCopy>& copies) : room_(room), taken_(room.taken) {
    int last = -1;
    for (const PinnedCopy& c : copies) last = std::max(last, c.arena);
    arenas_.resize(size_t(last + 1));
    for (const auto& [arena, bytes] : room.arena_bytes)
      if (arena >= 0 && arena <= last) arenas_[size_t(arena)].whole = granules(bytes);
  }

  uint64_t taken() const { return taken_; }

  // Every copy pinned: an arena's lie side by side in it.
  uint64_t with_all(const std::vector<PinnedCopy>& copies) const {
    std::vector<uint64_t> packed(arenas_.size(), 0);
    uint64_t sum = taken_;
    for (const PinnedCopy& c : copies) {
      if (c.arena >= 0) packed[size_t(c.arena)] += c.bytes;
      else sum += granules(c.bytes);
    }
    for (size_t i = 0; i < packed.size(); ++i) sum += arenas_[i].holds(granules(packed[i]));
    return sum;
  }

  // Pins one more copy; false where the limit does not hold it.  One of an arena takes the granules it lies in and
  // one it shares with its neighbour, and all of them together no more than the arena.
  bool pin(const PinnedCopy& c) {
    uint64_t more = granules(c.bytes);
    Arena* const arena = c.arena >= 0 ? &arenas_[size_t(c.arena)] : nullptr;
    const uint64_t apart = arena ? arena->apart + more + room_.granule : 0;
    if (arena) more = arena->holds(apart) - arena->holds(arena->apart);
    if (!room_.cap.holds(taken_ + more)) return false;
    if (arena) arena->apart = apart;
    taken_ += more;
    return true;
  }

 private:
  struct Arena {
    uint64_t whole = 0;  // its own bytes (0: not known)
    uint64_t apart = 0;  // its pinned copies', were each on its own
    uint64_t holds(uint64_t bytes) const { return whole > 0 ? std::min(bytes, whole) : bytes; }
  };
  uint64_t granules(uint64_t bytes) const { return whole_granules(bytes, room_.granule); }

  const PinnedRoom& room_;
  uint64_t taken_;
  std::vector<Arena> arenas_;  // by layer
};

// The copies by what a pinned byte of each saves, the most first.
std::vector<const PinnedCopy*> by_worth(const std::vector<PinnedCopy>& copies) {
  struct Key {
    float saves_per_byte;
    int tie, arena, id;
    const PinnedCopy* copy;
  };
  std::vector<Key> keys;
  keys.reserve(copies.size());
  for (const PinnedCopy& c : copies)
    if (c.bytes > 0) keys.push_back({sort_value(c.saves_ms / double(c.bytes)), c.tie, c.arena, c.id, &c});
  std::sort(keys.begin(), keys.end(), [](const Key& a, const Key& b) {
    if (a.saves_per_byte != b.saves_per_byte) return a.saves_per_byte > b.saves_per_byte;
    return std::tie(a.tie, a.arena, a.id) < std::tie(b.tie, b.arena, b.id);
  });
  std::vector<const PinnedCopy*> order;
  order.reserve(keys.size());
  for (const Key& k : keys) order.push_back(k.copy);
  return order;
}

}  // namespace

PinnedSpill spill_past(const PinnedRoom& room, const std::vector<PinnedCopy>& copies) {
  Ledger ledger(room, copies);
  if (const uint64_t all = ledger.with_all(copies); room.cap.holds(all)) return {{}, all};
  PinnedSpill out;
  for (const PinnedCopy* c : by_worth(copies))
    if (!ledger.pin(*c)) out.ids.push_back(c->id);
  out.pinned_bytes = ledger.taken();
  return out;
}

}  // namespace flyx::plan
