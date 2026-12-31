// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The free gaps among a pool's slots, and the placements that fill them (pool_layout.h, its .cpp files only).  Offsets
// and alignments are bytes; an alignment is a power of two.
#pragma once

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "core/plan/pool_layout.h"

namespace flyx::plan::pool {

inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

using Gap = std::pair<uint64_t, uint64_t>;  // [lo, hi)

inline bool slot_by_offset(const PoolSlotLayout& a, const PoolSlotLayout& b) { return a.offset < b.offset; }

bool slots_disjoint(std::span<const PoolSlotLayout> slots);

// The sorted, merged ranges `slots` occupy (touching ranges merge).
std::vector<Gap> occupied_ranges(std::span<const PoolSlotLayout> slots);

// The aligned free intervals [lo, hi) inside [floor, ceiling) around sorted disjoint `occupied` ranges / slots.
std::vector<Gap> free_gaps(const std::vector<Gap>& occupied, uint64_t floor, uint64_t ceiling, uint64_t align);
std::vector<Gap> free_gaps(std::span<const PoolSlotLayout> occupied, uint64_t floor, uint64_t ceiling, uint64_t align);

// Sorted, disjoint free gaps that find the lowest gap at least n bytes long without visiting every gap: they sit in
// runs of at most 2 * kRun gaps, each run knowing its longest.  Taking a range out keeps the parts of each gap below
// and above it.  A gap list free_gaps made over an occupancy, with a slot's aligned range [offset,
// align_up(offset + bytes)) taken out, is the list free_gaps makes once that slot joins the occupancy: a gap starts
// where an occupied range's aligned end leaves off and stops where the next range starts.
class FirstFitGaps {
 public:
  explicit FirstFitGaps(const std::vector<Gap>& sorted);

  // The start of the lowest gap at least `bytes` long; false when no gap is.
  bool first_fit(uint64_t bytes, uint64_t* lo) const;

  // Takes [lo, hi) out of every gap it meets.
  void subtract(uint64_t lo, uint64_t hi);

 private:
  static constexpr size_t kRun = 32;
  struct Run {
    std::vector<Gap> gaps;  // non-empty
    uint64_t longest = 0;
  };
  static void refresh(Run& r);
  std::vector<Run> runs_;
};

// Places `ids` largest first (then by id) into `gaps` (ascending, disjoint) by best fit: each takes the shortest gap
// that holds it, the lowest of equally short ones, and leaves that gap's rest from the next aligned offset.  `added`
// gets the placed slots in placement order.  When `left` is null, fails (returns false) if any id fits nowhere; when
// non-null, puts every id no gap held in `left` (largest first) and returns true iff all fit.
bool best_fit(const interfaces::ResourceManifest& m, const std::vector<Gap>& gaps, std::vector<int> ids, uint64_t align,
              std::vector<PoolSlotLayout>* added, std::vector<int>* left = nullptr);

// `kept` and `added` (slots best_fit placed in gaps around `kept`) in one list by offset, as a sort of the two lists
// one after the other gives.
void merge_by_offset(std::span<const PoolSlotLayout> kept, std::vector<PoolSlotLayout> added,
                     std::vector<PoolSlotLayout>* merged_out);

// best_fit into `gaps`, which `kept` leaves, merged with `kept`; false if any id fits nowhere.
bool best_fit_into(const interfaces::ResourceManifest& m, std::span<const PoolSlotLayout> kept,
                   const std::vector<Gap>& gaps, const std::vector<int>& ids, uint64_t align,
                   std::vector<PoolSlotLayout>* merged_out);

// Fills each gap, the shortest first, with the set of `ids` that leaves the least of it free, so that objects of
// several sizes go where they fit whole (two 1.86 MiB experts in a 3.72 MiB hole, a 2.23 MiB one in its own), where
// largest-first best fit puts the larger object in the first hole that takes it and strands the rest as pieces too
// short for anything.  The search for a gap's set is over the distinct sizes left and stops at kMaxNodes visits (then
// the best set found so far); a gap that holds more than kMaxCount of the shortest object takes the largest first.
// `added` gets the placed slots (each gap's from its start), `left` the ids no gap held.
void fill_gaps_by_size(const interfaces::ResourceManifest& m, std::vector<Gap> gaps, const std::vector<int>& ids,
                       uint64_t align, std::vector<PoolSlotLayout>* added, std::vector<int>* left);

// The layout that keeps the longest prefix of `kept` (ascending offsets) it can where it is and lays out the rest again
// above it, under `ceiling`: the incoming objects first fill the holes among the kept prefix where they fit, then the
// slots past the prefix, in their order, and the incoming objects no hole held pack one after another from the prefix's
// aligned end, so a slot past the prefix that already sits where the packing puts it does not move.  Nothing goes below
// `base` (aligned; every kept slot is at or above it).  False where even every object packed from `base` passes the
// ceiling.
bool keep_longest_prefix_pack_rest(const interfaces::ResourceManifest& m, const std::vector<PoolSlotLayout>& kept,
                                   const std::vector<int>& incoming, uint64_t align, uint64_t ceiling,
                                   std::vector<PoolSlotLayout>* best, uint64_t base = 0);

// Bytes of `slots` sitting at the exact offset and size recorded in `ref_slot` (empty: 0).
uint64_t stayed_bytes(const std::vector<PoolSlotLayout>& slots, const std::vector<const PoolSlotLayout*>& ref_slot);

// Conditions best_fit needs of a set of gaps to place `ids`, kept current as gaps come and go, so a placement bound
// to fail is not tried: the gaps hold the objects' bytes, and for each of the largest object sizes t, they have room
// for every object at least t long (a gap of length len holds at most (len - t) / align_up(t) + 1 of them, each
// starting aligned past the one before).
class FitBound {
 public:
  FitBound(const interfaces::ResourceManifest& m, const std::vector<int>& ids, uint64_t align);

  void add_gap(uint64_t len) { change(len, true); }
  void drop_gap(uint64_t len) { change(len, false); }

  // False when best_fit surely fails on the gaps added (less those dropped) and one more of length `extra`.
  bool may_fit(uint64_t extra) const {
    if (room_ + extra < need_) return false;
    for (size_t k = 0; k < sizes_.size(); ++k)
      if (room_for_[k] + holds(extra, sizes_[k]) < count_[k]) return false;
    return true;
  }

 private:
  static constexpr size_t kSizes = 8;
  uint64_t holds(uint64_t len, uint64_t t) const { return len < t ? 0 : (len - t) / align_up(t, align_) + 1; }
  void change(uint64_t len, bool add) {
    room_ = add ? room_ + len : room_ - len;
    for (size_t k = 0; k < sizes_.size(); ++k) {
      const uint64_t h = holds(len, sizes_[k]);
      room_for_[k] = add ? room_for_[k] + h : room_for_[k] - h;
    }
  }
  uint64_t align_, need_ = 0, room_ = 0;
  std::vector<uint64_t> sizes_, count_, room_for_;  // the largest sizes, the objects at least that long, room for them
};

}  // namespace flyx::plan::pool
