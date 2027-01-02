// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Where a prefill's resident weights sit in the decode phase pool beside its arena (pool_layout.h).
#include <algorithm>
#include <optional>
#include <span>

#include "core/plan/pool_entries.h"
#include "core/plan/pool_gaps.h"
#include "core/plan/pool_layout.h"

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using namespace pool;

namespace {

// A prefill's resident weights on their way to slots at or above `floor`, where its arena ends: the stationary ones
// stay in their decode slots, the displaced ones need a place.
struct PrefillSlots {
  const ResourceManifest& m;
  uint64_t align;
  uint64_t floor;
  uint64_t hard_ceiling;                           // 0: none
  const PoolLayout* decode;                        // null: none
  std::vector<const PoolSlotLayout*> decode_slot;  // by object id; empty without a decode layout
  std::vector<PoolSlotLayout> stationary;          // ascending offsets
  std::vector<PackEntry> displaced;                // in watermark order
  std::vector<PoolSlotLayout> placed;              // the layout so far

  // Splits `entries` into the two.
  void split(const std::vector<PackEntry>& entries, bool by_heat) {
    stationary.reserve(entries.size());
    for (const PackEntry& e : entries) {
      if (const PoolSlotLayout* s = decode ? decode_slot[size_t(e.id)] : nullptr; s && stays(*s))
        stationary.push_back({e.id, s->offset, s->bytes, s->dual_copy});
      else
        displaced.push_back(e);
    }
    if (displaced.empty() && std::is_sorted(decode->slots.begin(), decode->slots.end(), slot_by_offset)) {
      take_decode_order(entries);
    } else {
      std::sort(stationary.begin(), stationary.end(), slot_by_offset);
    }
    sort_entries(displaced, by_heat);
  }

  // Whether every offset and end place_displaced can choose stays within 64 bits: at or under the highest decode end,
  // aligned, plus every displaced object's aligned bytes, so no sum or align_up there wraps.
  bool within_64_bits() const {
    uint64_t top = floor;
    if (decode) {
      top = std::max(top, decode->end_bytes);
      for (const PoolSlotLayout& s : decode->slots) {
        if (s.offset + s.bytes < s.offset) return false;
        top = std::max(top, s.offset + s.bytes);
      }
    }
    if (top > UINT64_MAX - (align - 1)) return false;
    top = align_up(top, align);
    for (const PackEntry& e : displaced) {
      const uint64_t bytes = m.objects[size_t(e.id)].bytes;
      if (bytes > UINT64_MAX - (align - 1) || align_up(bytes, align) > UINT64_MAX - top) return false;
      top += align_up(bytes, align);
    }
    return true;
  }

  // Each displaced object takes the lowest free gap in [floor, the decode layout's end) that also misses every decode
  // slot reaching past floor (so a prefill clobbers no warm decode weight it need not, nor grows the pool past that
  // end), else the lowest gap from floor up among the slots placed so far (the last gap is open-ended).  Both gap lists
  // are built once and lose each placed slot's aligned range as it lands.
  void place_displaced() {
    placed = stationary;
    if (displaced.empty()) return;
    std::optional<FirstFitGaps> beside_decode;
    if (decode && decode->end_bytes > floor) {
      std::vector<PoolSlotLayout> occupied = stationary;
      for (const PoolSlotLayout& s : decode->slots)
        if (s.offset + s.bytes > floor) occupied.push_back(s);
      beside_decode.emplace(free_gaps(occupied_ranges(occupied), floor, decode->end_bytes, align));
    }
    FirstFitGaps beside_placed(free_gaps(occupied_ranges(stationary), floor, UINT64_MAX, align));
    // A slot absent from the pass's manifest is still occupied, even when the new weight must go past the old end.
    if (decode) {
      for (const auto& s : decode->slots)
        if (s.object_id < 0) beside_placed.subtract(s.offset, align_up(s.offset + s.bytes, align));
    }
    for (const PackEntry& e : displaced) {
      const uint64_t bytes = m.objects[size_t(e.id)].bytes;
      uint64_t at = 0;
      if (!(beside_decode && beside_decode->first_fit(bytes, &at))) beside_placed.first_fit(bytes, &at);
      const uint64_t taken_end = align_up(at + bytes, align);
      beside_placed.subtract(at, taken_end);
      if (beside_decode) beside_decode->subtract(at, taken_end);
      placed.push_back({e.id, at, bytes, false});
    }
    std::sort(placed.begin(), placed.end(), slot_by_offset);
  }

  bool past_hard_ceiling() const { return hard_ceiling > 0 && end_of(placed) > hard_ceiling; }

  // Whether `placed` left less than half of the stationary bytes in place.
  bool moved_most() const {
    uint64_t stationary_bytes = 0;
    for (const PoolSlotLayout& s : stationary) stationary_bytes += s.bytes;
    return stayed_bytes(placed, decode_slot) < stationary_bytes / 2;
  }

  std::vector<int> displaced_ids() const {
    std::vector<int> ids;
    ids.reserve(displaced.size());
    for (const PackEntry& e : displaced) ids.push_back(e.id);
    return ids;
  }

 private:
  // Whether a decode slot sits where the pass can leave it.
  bool stays(const PoolSlotLayout& s) const {
    return s.bytes == m.objects[size_t(s.object_id)].bytes && s.offset >= floor && (s.offset % align) == 0 &&
           (hard_ceiling == 0 || s.offset + s.bytes <= hard_ceiling);
  }

  // Every entry stays: the decode layout's order is theirs.
  void take_decode_order(const std::vector<PackEntry>& entries) {
    std::vector<uint8_t> requested(m.objects.size(), 0);
    for (const PackEntry& e : entries) requested[size_t(e.id)] = 1;
    stationary.clear();
    for (const PoolSlotLayout& s : decode->slots)
      if (s.object_id >= 0 && size_t(s.object_id) < requested.size() && decode_slot[size_t(s.object_id)] == &s &&
          requested[size_t(s.object_id)])
        stationary.push_back(s);
  }
};

// The slide: the lowest stationary slots move, with the displaced objects, into the gaps the others leave under a
// ceiling, by largest-first best fit.
class LowSlide {
 public:
  explicit LowSlide(const PrefillSlots& s) : s_(s), disjoint_(slots_disjoint(s.stationary)) {}

  // The layout under `ceiling` that moves the fewest slots the slide tries; false where none fits.
  bool under(uint64_t ceiling, std::vector<PoolSlotLayout>* out) {
    const std::vector<PoolSlotLayout>& stationary = s_.stationary;
    std::vector<int> ids = s_.displaced_ids();
    if (fits(0, ids, ceiling, out)) return true;
    // The stationary slots in [floor, floor + front) move, front being the displaced bytes and those of each large
    // weight that moves: displaced large weights (a drafter and a head on short prompts) get one span there while
    // displaced small experts settle into interior holes.
    uint64_t front = 0;
    for (const PackEntry& e : s_.displaced) front += align_up(s_.m.objects[size_t(e.id)].bytes, s_.align);
    size_t moved = 0;
    for (; moved < stationary.size() && stationary[moved].offset < s_.floor + front; ++moved) {
      const ResourceObject& o = s_.m.objects[size_t(stationary[moved].object_id)];
      ids.push_back(o.id);
      if (needs_front(o)) front += align_up(o.bytes, s_.align);
    }
    if (moved == 0) return false;
    if (fits(moved, ids, ceiling, out)) return true;
    // Where interior holes still straddle slightly, up to kMoreSlots more of the lowest slots move.
    for (size_t extra = 0; extra < kMoreSlots && moved < stationary.size(); ++extra) {
      ids.push_back(stationary[moved++].object_id);
      if (fits(moved, ids, ceiling, out)) return true;
    }
    return false;
  }

 private:
  static constexpr size_t kMoreSlots = 32;

  bool needs_front(const ResourceObject& o) const {
    constexpr uint64_t kLargeNonExpertBytes = uint64_t(4) << 20;
    constexpr uint64_t kLargeAnyBytes = uint64_t(16) << 20;
    const uint64_t bytes = align_up(o.bytes, s_.align);
    return bytes >= kLargeAnyBytes || (o.kind != ObjectKind::expert_group && bytes >= kLargeNonExpertBytes);
  }

  bool fits(size_t first_kept, const std::vector<int>& ids, uint64_t ceiling, std::vector<PoolSlotLayout>* out) {
    const auto kept = std::span<const PoolSlotLayout>(s_.stationary).subspan(first_kept);
    return best_fit_into(s_.m, kept, gaps_beside(kept, ceiling), ids, s_.align, out);
  }

  // The gaps a suffix of the stationary slots leaves in [floor, ceiling).  Where the stationary slots are ascending and
  // disjoint (a valid decode layout's are), they are [floor, its first offset) and the gaps every stationary slot
  // leaves above that offset: past the suffix's first slot both walks see the same ranges.
  std::vector<Gap> gaps_beside(std::span<const PoolSlotLayout> kept, uint64_t ceiling) {
    if (!disjoint_) return free_gaps(occupied_ranges(kept), s_.floor, ceiling, s_.align);
    if (all_gaps_ceiling_ != ceiling) {
      all_gaps_ = free_gaps(occupied_ranges(s_.stationary), s_.floor, ceiling, s_.align);
      all_gaps_ceiling_ = ceiling;
    }
    const uint64_t first = kept.empty() ? UINT64_MAX : kept.front().offset;
    std::vector<Gap> gaps;
    if (s_.floor < std::min(first, ceiling)) gaps.push_back({s_.floor, std::min(first, ceiling)});
    gaps.insert(gaps.end(),
                std::upper_bound(all_gaps_.begin(), all_gaps_.end(), first,
                                 [](uint64_t off, const Gap& g) { return off < g.first; }),
                all_gaps_.end());
    return gaps;
  }

  const PrefillSlots& s_;
  bool disjoint_;
  std::vector<Gap> all_gaps_;  // the gaps every stationary slot leaves under all_gaps_ceiling_
  std::optional<uint64_t> all_gaps_ceiling_;
};

// Brings a layout that passes `ceiling` (a large displaced object appended, such as the head on a short prompt) under
// it by the slide, stepping up slightly within the hard ceiling where a sliver smaller than a slot blocks an exact fit.
// Whether a slide fit; `s.placed` is then its layout.
bool slide_under(PrefillSlots& s, uint64_t ceiling) {
  const uint64_t hard = s.hard_ceiling > 0 ? s.hard_ceiling : UINT64_MAX;
  std::vector<uint64_t> ceilings{std::min(ceiling, hard)};
  const auto then = [&](uint64_t c) {
    if (std::min(c, hard) > ceilings.back()) ceilings.push_back(std::min(c, hard));
  };
  for (const uint64_t pad : {uint64_t(4) << 20, uint64_t(16) << 20, uint64_t(64) << 20})
    if (ceiling <= UINT64_MAX - pad) then(ceiling + pad);
  if (s.hard_ceiling > 0) then(hard);

  LowSlide slide(s);
  std::vector<PoolSlotLayout> fitted;
  for (const uint64_t c : ceilings) {
    if (!slide.under(c, &fitted)) continue;
    s.placed = std::move(fitted);
    return true;
  }
  return false;
}

// The shortest prefix of the stationary slots moved, best fit with the displaced objects into the gaps the rest leaves
// under the hard ceiling (the slide, unbounded).  The length is binary searched; only one that was tried and fit is
// taken.
bool move_shortest_prefix(const PrefillSlots& s, const std::vector<int>& displaced, std::vector<PoolSlotLayout>* best) {
  const auto move_prefix = [&](size_t k, std::vector<PoolSlotLayout>* out) {
    std::vector<int> ids = displaced;
    for (size_t i = 0; i < k; ++i) ids.push_back(s.stationary[i].object_id);
    const auto rest = std::span<const PoolSlotLayout>(s.stationary).subspan(k);
    return best_fit_into(s.m, rest, free_gaps(occupied_ranges(rest), s.floor, s.hard_ceiling, s.align), ids, s.align,
                         out);
  };
  if (!move_prefix(s.stationary.size(), best)) return false;
  for (size_t lo = 0, hi = s.stationary.size(); lo < hi;) {
    const size_t mid = lo + (hi - lo) / 2;
    std::vector<PoolSlotLayout> trial;
    if (move_prefix(mid, &trial)) {
      hi = mid;
      best->swap(trial);
    } else {
      lo = mid + 1;
    }
  }
  return true;
}

// Takes the layout within the hard ceiling that leaves the most of the decode slots' bytes in place, of: the longest
// prefix of the stationary slots kept with the rest packed above it (keep_prefix_pack_rest from floor); the shortest
// prefix moved (move_shortest_prefix); every object packed again from floor (the dense repack: it moves nearly every
// slot, which the pass and the decode layout after it then reload from host memory, GiB over PCIe).  A long prompt on a
// full pool, whose displaced objects pass the ceiling by a few MiB, gets here.  A layout already within the ceiling (a
// slide's) is replaced only by one that leaves more in place.  False where an offset passes 64 bits.
bool stay_within_hard_ceiling(PrefillSlots& s, std::vector<PackEntry>& entries, bool by_heat) {
  std::vector<PoolSlotLayout> dense;
  if (!pack_entries_from(s.m, entries, by_heat, s.floor, s.align, &dense)) return false;
  std::vector<PoolSlotLayout> best;
  bool found = false;
  // Stationary slots that overlap (a decode layout that is not valid) leave the dense repack alone.
  if (slots_disjoint(s.stationary)) {
    const std::vector<int> displaced = s.displaced_ids();
    found = keep_longest_prefix_pack_rest(s.m, s.stationary, displaced, s.align, s.hard_ceiling, &best, s.floor);
    std::vector<PoolSlotLayout> moved;
    if (move_shortest_prefix(s, displaced, &moved) &&
        (!found || stayed_bytes(moved, s.decode_slot) > stayed_bytes(best, s.decode_slot))) {
      best.swap(moved);
      found = true;
    }
  }
  const uint64_t best_stayed = found ? stayed_bytes(best, s.decode_slot) : 0;
  const bool past = s.past_hard_ceiling();
  const bool dense_is_shorter = end_of(dense) < end_of(s.placed);
  const bool take_best = found && (past ? !dense_is_shorter || best_stayed >= stayed_bytes(dense, s.decode_slot)
                                        : best_stayed > stayed_bytes(s.placed, s.decode_slot));
  if (take_best) {
    // A slot where the decode layout has it keeps that slot's dual_copy, as a stationary slot does.
    for (PoolSlotLayout& sl : best)
      if (const PoolSlotLayout* d = s.decode ? s.decode_slot[size_t(sl.object_id)] : nullptr;
          d && d->offset == sl.offset && d->bytes == sl.bytes)
        sl.dual_copy = d->dual_copy;
    s.placed = std::move(best);
  } else if (past && dense_is_shorter) {
    s.placed = std::move(dense);
  }
  return true;
}

}  // namespace

PoolLayout build_prefill_resident_slots(const ResourceManifest& m, const PoolLayoutRequest& req, uint64_t arena_bytes,
                                        const PoolLayout* decode_layout, uint64_t ceiling_bytes,
                                        uint64_t hard_ceiling_bytes) {
  PoolLayout out;
  std::vector<PackEntry> entries;
  if (std::string err = collect_entries(m, req, &out.fixed_objects, &entries); !err.empty()) return refused(err);
  if (entries.empty()) return out;

  const bool by_heat = !req.heat.empty();
  const PoolLayout* decode = decode_layout && decode_layout->valid ? decode_layout : nullptr;
  PrefillSlots slots{.m = m,
                     .align = req.alignment,
                     .floor = align_up(arena_bytes, req.alignment),
                     .hard_ceiling = hard_ceiling_bytes,
                     .decode = decode};
  if (decode) slots.decode_slot = slots_by_object(*decode, m.objects.size());
  slots.split(entries, by_heat);
  constexpr const char* kOverflow = "the prefill pool layout overflows 64-bit offsets";
  if (!slots.displaced.empty() && !slots.within_64_bits()) return refused(kOverflow);
  slots.place_displaced();
  const bool slid = ceiling_bytes > 0 && end_of(slots.placed) > ceiling_bytes && slide_under(slots, ceiling_bytes);
  // The slide's prefix grows by each large slot it moves, so where the stationary slots are as large as what they make
  // room for (a dense model's layers above the head an arena displaces) it moves every one of them to stay under the
  // soft ceiling, where a layout within the hard ceiling moves one of them, or none.  A slide that moved most of the
  // stationary bytes is weighed against the layouts within the hard ceiling.
  if (hard_ceiling_bytes > 0 && (slots.past_hard_ceiling() || (slid && slots.moved_most())) &&
      !stay_within_hard_ceiling(slots, entries, by_heat))
    return refused(kOverflow);
  out.end_bytes = end_of(slots.placed);
  out.slots = std::move(slots.placed);
  return out;
}

std::optional<uint64_t> prefill_arena_offset(const PoolLayout& decode_layout, const std::vector<uint8_t>& kept,
                                             uint64_t arena_bytes, uint64_t ceiling_bytes, uint64_t alignment) {
  const uint64_t top = ceiling_bytes ? ceiling_bytes : UINT64_MAX;
  const auto keeps = [&](const PoolSlotLayout& s) {
    return s.object_id < 0 || (size_t(s.object_id) < kept.size() && kept[size_t(s.object_id)] != 0);
  };
  for (const PoolSlotLayout& s : decode_layout.slots)
    if (s.bytes && keeps(s) && s.offset + s.bytes > top) return std::nullopt;
  for (const bool every_slot : {true, false}) {
    uint64_t cursor = 0;  // the end of the slots passed so far, aligned
    for (const PoolSlotLayout& s : decode_layout.slots) {
      if (s.bytes == 0 || !(every_slot || keeps(s))) continue;
      if (s.offset >= cursor && s.offset - cursor >= arena_bytes) break;
      cursor = std::max(cursor, align_up(s.offset + s.bytes, alignment));
    }
    if (cursor <= top && top - cursor >= arena_bytes) return cursor;
  }
  return std::nullopt;
}

std::optional<PrefillPlacement> prefill_beside_slots(const ResourceManifest& m, const PoolLayoutRequest& req,
                                                      const PoolLayout& decode, const std::vector<uint8_t>& kept,
                                                      uint64_t arena_bytes, uint64_t ceiling_bytes) {
  if (decode.slots.empty()) return std::nullopt;
  // Without a floor or a slide the shared slots stay put. Reserve the newly filled gaps as well when searching
  // for the arena, including on the second pass that can overwrite weights the prompt gives up.
  auto pool = build_prefill_resident_slots(m, req, 0, &decode);
  if (!pool.valid || (ceiling_bytes && pool.end_bytes > ceiling_bytes)) return std::nullopt;
  const auto prev = slots_by_object(decode, m.objects.size());
  PoolLayout occupied;
  for (const auto& s : pool.slots) {
    if (const auto* old = prev[size_t(s.object_id)]) {
      if (old->offset != s.offset || old->bytes != s.bytes) return std::nullopt;
    } else {
      occupied.slots.push_back({-1, s.offset, s.bytes});
    }
  }
  // With no shared weight there is nothing to save by shifting the arena off its planned pulls.
  if (!pool.slots.empty() && occupied.slots.size() == pool.slots.size()) return std::nullopt;
  if (!occupied.slots.empty()) {
    occupied.slots.insert(occupied.slots.end(), decode.slots.begin(), decode.slots.end());
    std::sort(occupied.slots.begin(), occupied.slots.end(), slot_by_offset);
  }
  const auto at = prefill_arena_offset(occupied.slots.empty() ? decode : occupied, kept, arena_bytes, ceiling_bytes,
                                       req.alignment);
  if (!at) return std::nullopt;
  return PrefillPlacement{std::move(pool), *at};
}

bool prefill_arena_keeps_slots(const PoolLayout& decode_layout, const std::vector<uint8_t>& kept, uint64_t arena_bytes,
                               uint64_t ceiling_bytes, uint64_t alignment) {
  if (prefill_arena_offset(decode_layout, kept, arena_bytes, ceiling_bytes, alignment)) return true;
  const auto keeps = [&](const PoolSlotLayout& s) {
    return s.object_id >= 0 && size_t(s.object_id) < kept.size() && kept[size_t(s.object_id)] != 0;
  };
  const uint64_t floor = align_up(arena_bytes, alignment);
  const auto past_ceiling = [&](const PoolSlotLayout& s) {
    return ceiling_bytes && s.offset + s.bytes > ceiling_bytes;
  };
  uint64_t kept_bytes = 0, reached_bytes = 0, freed_bytes = 0;
  for (const PoolSlotLayout& s : decode_layout.slots) {
    if (s.bytes == 0) continue;
    if (keeps(s)) kept_bytes += align_up(s.bytes, alignment);
    if (keeps(s) && (s.offset < floor || past_ceiling(s)))
      reached_bytes += align_up(s.bytes, alignment);
    else if (!keeps(s) && s.offset >= floor)
      freed_bytes += align_up(s.bytes, alignment);
  }
  // PlanAllocator's soft ceiling: the decode layout's end, raised by what the slots given up above the arena do not
  // cover, and never below the compact layout's end (the arena, then every kept slot).
  uint64_t top = std::max(decode_layout.end_bytes, align_up(floor + kept_bytes, alignment));
  if (reached_bytes > freed_bytes) top = std::max(top, decode_layout.end_bytes + (reached_bytes - freed_bytes));
  if (ceiling_bytes) top = std::min(top, ceiling_bytes);

  std::vector<Gap> staying;       // the kept slots past the arena
  std::vector<uint64_t> reached;  // the bytes of those to place again, in slot order
  for (const PoolSlotLayout& s : decode_layout.slots) {
    if (!keeps(s) || s.bytes == 0) continue;
    if (s.offset < floor || past_ceiling(s))
      reached.push_back(s.bytes);
    else
      staying.push_back({s.offset, s.offset + s.bytes});
  }
  FirstFitGaps gaps(free_gaps(staying, floor, top, alignment));
  for (const uint64_t bytes : reached) {
    uint64_t at = 0;
    if (!gaps.first_fit(bytes, &at)) return false;
    gaps.subtract(at, align_up(at + bytes, alignment));
  }
  return true;
}

}  // namespace flyx::plan
