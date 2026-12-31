// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/pool_layout.h"

#include <algorithm>
#include <climits>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>

#include "core/plan/manifest_objects.h"
#include "core/plan/pool_entries.h"
#include "core/plan/pool_gaps.h"

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::ResourceManifest;
using namespace pool;

std::vector<const PoolSlotLayout*> slots_by_object(const PoolLayout& layout, size_t object_count) {
  std::vector<const PoolSlotLayout*> by_object(object_count, nullptr);
  for (const PoolSlotLayout& s : layout.slots) {
    if (s.object_id < 0 || size_t(s.object_id) >= object_count) continue;
    if (!by_object[size_t(s.object_id)]) by_object[size_t(s.object_id)] = &s;
  }
  return by_object;
}

bool pool_layout_fixed_kind(ObjectKind kind) {
  return kind == ObjectKind::kv_exact || kind == ObjectKind::kv_draft || kind == ObjectKind::recurrent_state;
}

PoolLayout build_pool_layout(const ResourceManifest& m, const PoolLayoutRequest& req) {
  PoolLayout out;
  std::vector<PackEntry> entries;
  if (std::string err = collect_entries(m, req, &out.fixed_objects, &entries); !err.empty()) return refused(err);
  if (!pack_entries_from(m, entries, !req.heat.empty(), 0, req.alignment, &out.slots))
    return refused("the pool layout overflows 64-bit offsets");
  out.end_bytes = end_of(out.slots);
  return out;
}

uint64_t decode_pool_fragment_bytes(const std::vector<uint64_t>& largest_expert_bytes) {
  uint64_t room = 0;
  for (const uint64_t b : largest_expert_bytes) room += align_pool_slot(b);
  return room;
}

namespace {

// Closes interior holes: the highest kept slots move down into holes a whole number of them fills, so scattered holes
// become one free span at the pool's end (cross-size MoE swaps in O(delta) moves).  Each move changes the holes
// (free_gaps of the kept slots below their end) in two places: the hole the slot lands in keeps its part past the
// slot's aligned end, and the slot's old range joins the holes beside it (or, from the last slot, lowers the end).
// The holes, the slots by offset and their sizes are kept current move by move, and FitBound says when a placement is
// worth trying.  Offsets stay distinct: the kept slots are ascending and disjoint, and a slot moves into a free gap.
class HoleCloser {
 public:
  HoleCloser(const ResourceManifest& m, const std::vector<PoolSlotLayout>& kept, const std::vector<int>& incoming,
             uint64_t align)
      : align_(align), slots_(kept), end_(end_of(kept)), bound_(m, incoming, align) {
    for (size_t i = 0; i < slots_.size(); ++i) {
      at_.emplace(slots_[i].offset, i);
      offsets_by_size_[align_up(slots_[i].bytes, align)].insert(slots_[i].offset);
    }
    for (const auto& [lo, hi] : free_gaps(slots_, 0, end_, align)) add_hole(lo, hi);
  }

  // Moves one slot into the lowest hole that one above it fills; false where none does.
  bool move_one() {
    for (auto hole = holes_.begin(); hole != holes_.end(); ++hole) {
      if (const std::optional<Fill> fill = highest_fill(hole->first, hole->second)) {
        move(*fill, hole);
        return true;
      }
    }
    return false;
  }

  // The gaps the slots leave under `ceiling`; none where the incoming objects surely do not fit them.
  std::optional<std::vector<Gap>> gaps_under(uint64_t ceiling) const {
    const uint64_t tail_lo = align_up(end_, align_);
    const uint64_t tail = tail_lo < ceiling ? ceiling - tail_lo : 0;
    if (!bound_.may_fit(tail)) return std::nullopt;
    std::vector<Gap> gaps(holes_.begin(), holes_.end());
    if (tail > 0) gaps.push_back({tail_lo, ceiling});
    return gaps;
  }

  std::vector<PoolSlotLayout> slots() const {
    std::vector<PoolSlotLayout> by_offset;
    by_offset.reserve(slots_.size());
    for (const auto& [off, i] : at_) by_offset.push_back(slots_[i]);
    return by_offset;
  }

 private:
  using Holes = std::map<uint64_t, uint64_t>;  // lo -> hi
  struct Fill {
    uint64_t from = 0;  // the slot's offset
    uint64_t size = 0;  // its aligned bytes
  };

  // Of the slots above the hole whose aligned size evenly divides it, the highest.
  std::optional<Fill> highest_fill(uint64_t lo, uint64_t hi) const {
    std::optional<Fill> fill;
    for (const auto& [size, offsets] : offsets_by_size_) {
      if (size > hi - lo) break;
      if (size == 0 || (hi - lo) % size != 0) continue;
      const uint64_t top = *offsets.rbegin();
      if (top > lo && (!fill || top > fill->from)) fill = {top, size};
    }
    return fill;
  }

  void move(const Fill& fill, Holes::iterator hole) {
    const auto [lo, hi] = *hole;
    const size_t i = at_.at(fill.from);
    drop_holes(hole, std::next(hole));
    if (lo + fill.size < hi) add_hole(lo + fill.size, hi);
    at_.erase(fill.from);
    at_.emplace(lo, i);
    slots_[i].offset = lo;
    std::set<uint64_t>& offsets = offsets_by_size_[fill.size];
    offsets.erase(fill.from);
    offsets.insert(lo);
    open_left_range(fill.from);
  }

  // The range a slot left at `from` joins the holes beside it.
  void open_left_range(uint64_t from) {
    const auto above = at_.upper_bound(from);
    const PoolSlotLayout& below = slots_[std::prev(above)->second];  // the moved slot at least sits below
    const uint64_t below_end = below.offset + below.bytes;
    if (above == at_.end()) {
      end_ = below_end;
      drop_holes(holes_.lower_bound(end_), holes_.end());
      return;
    }
    const uint64_t lo = align_up(below_end, align_), hi = slots_[above->second].offset;
    drop_holes(holes_.lower_bound(lo), holes_.lower_bound(hi));
    add_hole(lo, hi);
  }

  void add_hole(uint64_t lo, uint64_t hi) {
    holes_.emplace(lo, hi);
    bound_.add_gap(hi - lo);
  }

  void drop_holes(Holes::iterator first, Holes::iterator last) {
    for (auto it = first; it != last; ++it) bound_.drop_gap(it->second - it->first);
    holes_.erase(first, last);
  }

  uint64_t align_;
  std::vector<PoolSlotLayout> slots_;  // indices stay; offsets change
  uint64_t end_;                       // of the last slot
  FitBound bound_;                     // of holes_
  Holes holes_;
  std::map<uint64_t, size_t> at_;                            // offset -> index in slots_
  std::map<uint64_t, std::set<uint64_t>> offsets_by_size_;  // aligned slot size -> the offsets of its slots
};

// An update of a decode pool's layout under way: the slots that stay where the previous layout has them, and the
// objects to place around them.  The ways to place them come in the order of how much they move; each says whether
// every object found a place, and `placed` is then the layout.
struct PoolUpdate {
  const ResourceManifest& m;
  uint64_t align;
  uint64_t ceiling;
  uint64_t hard_ceiling;             // at least `ceiling`
  std::vector<PoolSlotLayout> kept;  // ascending, disjoint
  std::vector<int> incoming;
  std::vector<PoolSlotLayout> placed;

  // Best fit into the gaps the kept slots leave.
  bool fill_gaps() { return best_fit_into(m, kept, free_gaps(kept, 0, ceiling, align), incoming, align, &placed); }

  // The holes filled by size (fill_gaps_by_size) under the ceiling, then up to the hard ceiling, whose room past the
  // ceiling the caller holds for this (an expert swap on a full pool whose sizes do not match the holes it leaves;
  // decode_pool_fragment_bytes).
  bool fill_by_size() {
    return fill_by_size_under(ceiling) || (hard_ceiling > ceiling && fill_by_size_under(hard_ceiling));
  }

  // Interior holes closed one slot at a time (HoleCloser) until the objects fit, then a bounded tail slide: up to
  // min(kept / 4, 24) of the highest slots placed again with the objects, to absorb slack that straddles them.
  bool move_tail() {
    HoleCloser closer(m, kept, incoming, align);
    for (size_t i = 0; i < kept.size() && closer.move_one(); ++i) {
      const std::optional<std::vector<Gap>> gaps = closer.gaps_under(ceiling);
      std::vector<PoolSlotLayout> added;
      if (!gaps || !best_fit(m, *gaps, incoming, align, &added)) continue;
      merge_by_offset(closer.slots(), std::move(added), &placed);
      return true;
    }
    std::vector<PoolSlotLayout> rest = closer.slots();
    std::vector<int> to_place = incoming;
    for (size_t pops = std::min(rest.size() / 4, size_t(24)); pops > 0; --pops) {
      to_place.push_back(rest.back().object_id);
      rest.pop_back();
      if (best_fit_into(m, rest, free_gaps(rest, 0, ceiling, align), to_place, align, &placed)) return true;
    }
    return false;
  }

  // The longest prefix of the kept slots stays and the rest packs above it (keep_prefix_pack_rest), instead of every
  // object again from 0.  On a pool filled to within a few MiB, an expert swap whose sizes do not match the holes it
  // leaves (other layers' experts, other counts a layer) gets here; a fresh pack moved nearly every slot, which a phase
  // switch then reloaded from host memory (GiB over PCIe a swap).
  bool pack_above_prefix() {
    return keep_longest_prefix_pack_rest(m, kept, incoming, align, hard_ceiling, &placed);
  }

 private:
  bool fill_by_size_under(uint64_t top) {
    std::vector<PoolSlotLayout> added;
    std::vector<int> left;
    fill_gaps_by_size(m, free_gaps(kept, 0, top, align), incoming, align, &added, &left);
    if (left.empty()) merge_by_offset(kept, std::move(added), &placed);
    return left.empty();
  }
};

// Moves the slots of `kept` (any order) that overlap one below them into `incoming`, as a malformed layout may have
// them, and leaves the others in ascending order.
void drop_overlaps(std::vector<PoolSlotLayout>& kept, std::vector<int>& incoming) {
  std::sort(kept.begin(), kept.end(), slot_by_offset);
  std::vector<PoolSlotLayout> clean;
  clean.reserve(kept.size());
  for (const PoolSlotLayout& s : kept) {
    if (s.offset >= end_of(clean))
      clean.push_back(s);
    else
      incoming.push_back(s.object_id);
  }
  kept.swap(clean);
}

}  // namespace

PoolLayout update_pool_layout(const ResourceManifest& m, const PoolLayoutRequest& req, const PoolLayout* prev,
                              uint64_t ceiling_bytes, uint64_t hard_ceiling_bytes) {
  if (!prev || !prev->valid || prev->slots.empty()) return build_pool_layout(m, req);
  PoolLayout out;
  std::vector<PackEntry> entries;
  if (std::string err = collect_entries(m, req, &out.fixed_objects, &entries); !err.empty()) return refused(err);
  if (entries.empty()) return out;
  const auto laid_out = [&](std::vector<PoolSlotLayout> slots) {
    out.end_bytes = end_of(slots);
    out.slots = std::move(slots);
    return std::move(out);
  };

  const uint64_t align = req.alignment;
  uint64_t packed_bytes = 0;
  for (const PackEntry& e : entries) packed_bytes += align_up(m.objects[size_t(e.id)].bytes, align);
  const uint64_t ceiling = ceiling_bytes > 0 ? ceiling_bytes : std::max(prev->end_bytes, packed_bytes);
  if (ceiling < packed_bytes) return build_pool_layout(m, req);

  const std::vector<const PoolSlotLayout*> prev_slot = slots_by_object(*prev, m.objects.size());
  // The slot of `prev` an entry stays in; null where it has none it can keep.
  const auto kept_slot = [&](const PackEntry& e) -> const PoolSlotLayout* {
    const PoolSlotLayout* s = prev_slot[size_t(e.id)];
    const uint64_t bytes = m.objects[size_t(e.id)].bytes;
    return s && s->bytes == bytes && (s->offset % align) == 0 && s->offset + bytes <= ceiling ? s : nullptr;
  };
  // A layout that holds exactly the requested objects stays as it is.
  if (prev->slots.size() == entries.size() &&
      std::all_of(entries.begin(), entries.end(), [&](const PackEntry& e) { return kept_slot(e) != nullptr; }) &&
      slots_disjoint(prev->slots)) {
    std::vector<PoolSlotLayout> slots = prev->slots;
    for (PoolSlotLayout& s : slots) s.dual_copy = false;
    return laid_out(std::move(slots));
  }

  PoolUpdate update{m, align, ceiling, std::max(ceiling, hard_ceiling_bytes), {}, {}, {}};
  sort_entries(entries, !req.heat.empty());
  update.kept.reserve(entries.size());
  for (const PackEntry& e : entries) {
    if (const PoolSlotLayout* s = kept_slot(e))
      update.kept.push_back({e.id, s->offset, s->bytes, false});
    else
      update.incoming.push_back(e.id);
  }
  drop_overlaps(update.kept, update.incoming);

  if (update.fill_gaps() || update.fill_by_size() || update.move_tail()) return laid_out(std::move(update.placed));
  // Never more moves than a fresh pack: of the two, the one that leaves more bytes in place.
  PoolLayout fresh = build_pool_layout(m, req);
  if (!update.pack_above_prefix() ||
      (fresh.valid && stayed_bytes(fresh.slots, prev_slot) > stayed_bytes(update.placed, prev_slot)))
    return fresh;
  return laid_out(std::move(update.placed));
}

void tag_dual_copy(PoolLayout& layout, uint64_t boundary) {
  layout.dual_copy_boundary = boundary;
  layout.dual_copy_bytes = 0;
  for (PoolSlotLayout& s : layout.slots) {
    s.dual_copy = s.offset + s.bytes <= boundary;
    if (s.dual_copy) layout.dual_copy_bytes += s.bytes;
  }
}

namespace {

bool overlaps(uint64_t lo, uint64_t hi, const PoolSlotLayout& s) { return lo < s.offset + s.bytes && s.offset < hi; }

}  // namespace

std::vector<int> clobber_list(const PoolLayout& decode_layout, const std::vector<StepArenaWrite>& writes) {
  const auto& slots = decode_layout.slots;
  std::vector<uint8_t> written(slots.size(), 0);
  for (const StepArenaWrite& w : writes) {
    if (w.hi <= w.lo) continue;
    // Slots are ascending and disjoint: the first one that ends past w.lo is the first that can overlap.
    auto it = std::upper_bound(slots.begin(), slots.end(), w.lo,
                               [](uint64_t lo, const PoolSlotLayout& s) { return lo < s.offset + s.bytes; });
    for (; it != slots.end() && it->offset < w.hi; ++it) {
      if (overlaps(w.lo, w.hi, *it)) written[size_t(it - slots.begin())] = 1;
    }
  }
  std::vector<int> out;
  for (size_t i = 0; i < slots.size(); ++i) {
    if (written[i]) out.push_back(slots[i].object_id);
  }
  return out;
}

void compute_in_place_promotions(const PoolLayout& decode_layout, const std::vector<StepArenaWrite>& writes,
                                 std::vector<StreamedPull>& pulls) {
  if (pulls.empty()) return;
  const auto& slots = decode_layout.slots;
  // Per slot, from one pass over the writes: the latest step of a write overlapping it, and the latest step of one by
  // another object.  A pull of the slot's object at step t is overwritten when some write is later than t, or one by
  // another object is at t (or later).
  struct Latest {
    int any = INT_MIN, other = INT_MIN;
    bool has_any = false, has_other = false;
  };
  std::vector<Latest> latest(slots.size());
  auto note = [&](size_t i, const StepArenaWrite& w) {
    Latest& l = latest[i];
    if (!l.has_any || w.step > l.any) l.any = w.step;
    l.has_any = true;
    if (w.object_id != slots[i].object_id) {
      if (!l.has_other || w.step > l.other) l.other = w.step;
      l.has_other = true;
    }
  };
  // Ascending offsets and ends (any valid layout) let a write visit only the slots it can reach.
  bool ordered = true;
  for (size_t i = 1; i < slots.size() && ordered; ++i) {
    ordered = slots[i - 1].offset <= slots[i].offset &&
              slots[i - 1].offset + slots[i - 1].bytes <= slots[i].offset + slots[i].bytes;
  }
  for (const StepArenaWrite& w : writes) {
    if (w.hi <= w.lo) continue;
    if (!ordered) {
      for (size_t i = 0; i < slots.size(); ++i)
        if (overlaps(w.lo, w.hi, slots[i])) note(i, w);
      continue;
    }
    auto it = std::upper_bound(slots.begin(), slots.end(), w.lo,
                               [](uint64_t lo, const PoolSlotLayout& s) { return lo < s.offset + s.bytes; });
    for (; it != slots.end() && it->offset < w.hi; ++it)
      if (overlaps(w.lo, w.hi, *it)) note(size_t(it - slots.begin()), w);
  }
  int max_id = -1;
  for (const StreamedPull& p : pulls) max_id = std::max(max_id, p.object_id);
  const std::vector<const PoolSlotLayout*> slot_of = slots_by_object(decode_layout, size_t(max_id + 1));
  for (StreamedPull& p : pulls) {
    p.promote_in_place = false;
    const PoolSlotLayout* s = p.object_id >= 0 ? slot_of[size_t(p.object_id)] : nullptr;
    if (!s) continue;  // (a) not decode-resident
    if (p.arena_offset != s->offset || p.piece_offset != 0 || p.bytes < s->bytes) continue;  // (b)
    const Latest& l = latest[size_t(s - slots.data())];  // (c); p.object_id is the slot's object
    const bool overwritten = (l.has_any && l.any > p.step) || (l.has_other && l.other >= p.step);
    p.promote_in_place = !overwritten;
  }
}

void BoundPool::seal() {
  const auto before = [](const Slot& a, const Slot& b) {
    return a.offset != b.offset ? a.offset < b.offset : a.key < b.key;
  };
  if (!std::is_sorted(slots.begin(), slots.end(), before)) std::sort(slots.begin(), slots.end(), before);
  hash = 0;
  if (slots.empty()) return;
  // splitmix64 finalizer of each word, folded in order.
  const auto mix = [](uint64_t h, uint64_t v) {
    v += 0x9e3779b97f4a7c15ull;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
    v ^= v >> 31;
    return (h ^ v) * 0x100000001b3ull + (h >> 29);
  };
  uint64_t h = 0xD3C0DE9001A7051ull;
  for (const Slot& s : slots) {
    h = mix(h, s.key);
    h = mix(h, s.offset);
    h = mix(h, s.bytes);
    h = mix(h, s.dual_copy ? 1ull : 0ull);
  }
  hash = h ? h : 1ull;
}

void bound_pool_on(const interfaces::ResourceManifest& manifest, const BoundPool& pool, PoolLayout* known,
                   PoolLayout* taken) {
  *known = PoolLayout{};
  *taken = PoolLayout{};
  std::unordered_map<uint64_t, int> by_key;
  by_key.reserve(manifest.objects.size());
  for (const interfaces::ResourceObject& o : manifest.objects)
    if (is_weight_object_kind(o.kind)) by_key.emplace(object_key_of(o), o.id);
  known->slots.reserve(pool.slots.size());
  taken->slots.reserve(pool.slots.size());
  uint64_t prev_end = 0;
  for (const BoundPool::Slot& s : pool.slots) {
    int id = -1;
    const bool hinted = s.object >= 0 && size_t(s.object) < manifest.objects.size() &&
                        object_key_of(manifest.objects[size_t(s.object)]) == s.key;
    if (hinted) {
      id = s.object;
    } else if (const auto it = by_key.find(s.key); it != by_key.end()) {
      id = it->second;
    }
    if (id >= 0) {
      const interfaces::ResourceObject& o = manifest.objects[size_t(id)];
      if (!is_weight_object_kind(o.kind) || o.bytes == 0 || o.bytes != s.bytes || s.offset < prev_end) id = -1;
    }
    taken->slots.push_back({id, s.offset, s.bytes, s.dual_copy});
    if (id < 0) continue;
    known->slots.push_back(taken->slots.back());
    prev_end = s.offset + s.bytes;
    if (s.dual_copy) {
      known->dual_copy_bytes += s.bytes;
      known->dual_copy_boundary = prev_end;
    }
  }
  known->end_bytes = prev_end;
  taken->end_bytes = std::max(pool.end_bytes, prev_end);
}

}  // namespace flyx::plan
