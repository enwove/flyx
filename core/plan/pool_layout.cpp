// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/pool_layout.h"
#include "core/plan/manifest_objects.h"

#include <algorithm>
#include <climits>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

namespace {

// Watermark zones, lowest offset first.
enum Zone : int { kDrafter = 0, kHead = 1, kLayer = 2, kEmbed = 3 };

Zone zone_of(const ResourceObject& o) {
  switch (o.kind) {
    case ObjectKind::drafter_weights: return kDrafter;
    case ObjectKind::embed_weights: return kEmbed;
    case ObjectKind::head_weights: return kHead;
    default: return o.owner.kind == OwnerKind::layer ? kLayer : kHead;
  }
}

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) & ~(a - 1); }

bool overlaps(uint64_t lo, uint64_t hi, const PoolSlotLayout& s) { return lo < s.offset + s.bytes && s.offset < hi; }

PoolLayout refused(std::string why) {
  PoolLayout l;
  l.valid = false;
  l.error = std::move(why);
  return l;
}

struct PackEntry {
  int id;
  Zone zone;
  int layer;  // descending within kLayer
  int sub;    // within a layer: expert groups (0) below dense weights (1)
  double heat;
  uint32_t expert_first;
};

// Validates `req` and partitions requested objects into fixed_objects (ascending id) and packable entries in the
// request's order (sort_entries puts them in watermark order).  Returns an empty string on success.
std::string collect_entries(const ResourceManifest& m, const PoolLayoutRequest& req, std::vector<int>* fixed_objects,
                            std::vector<PackEntry>* entries) {
  const size_t n = m.objects.size();
  if (req.alignment == 0 || (req.alignment & (req.alignment - 1)) != 0)
    return "pool alignment " + std::to_string(req.alignment) + " is not a power of two";
  if (!req.heat.empty() && req.heat.size() != n) return "heat does not match the manifest's objects";
  if (!req.fixed_va.empty() && req.fixed_va.size() != n) return "fixed_va does not match the manifest's objects";

  std::vector<uint8_t> seen(n, 0);
  entries->reserve(req.objects.size());
  for (int id : req.objects) {
    if (id < 0 || size_t(id) >= n) return "object id " + std::to_string(id) + " is outside the manifest";
    if (seen[size_t(id)]++) return "object id " + std::to_string(id) + " is requested twice";
    const ResourceObject& o = m.objects[size_t(id)];
    if (o.id != id) return "manifest object " + std::to_string(id) + " carries id " + std::to_string(o.id);
    if (pool_layout_fixed_kind(o.kind) || (!req.fixed_va.empty() && req.fixed_va[size_t(id)] != 0)) {
      fixed_objects->push_back(id);
      continue;
    }
    if (!is_weight_object_kind(o.kind)) return "object '" + o.name + "' is not a kind a decode phase pool holds";
    if (o.bytes == 0) continue;
    const Zone z = zone_of(o);
    entries->push_back({id, z, z == kLayer ? o.owner.index : 0, o.kind == ObjectKind::expert_group ? 0 : 1,
                        req.heat.empty() ? 0.0 : req.heat[size_t(id)], o.expert_first});
  }
  if (!std::is_sorted(fixed_objects->begin(), fixed_objects->end()))
    std::sort(fixed_objects->begin(), fixed_objects->end());
  return {};
}

void sort_entries(std::vector<PackEntry>& entries, bool by_heat) {
  std::sort(entries.begin(), entries.end(), [by_heat](const PackEntry& a, const PackEntry& b) {
    if (a.zone != b.zone) return a.zone < b.zone;
    if (a.layer != b.layer) return a.layer > b.layer;  // L_{N-1} lowest, L_0 highest
    if (a.sub != b.sub) return a.sub < b.sub;
    if (a.sub == 0) {
      if (by_heat && a.heat != b.heat) return a.heat < b.heat;  // coldest lowest
      if (a.expert_first != b.expert_first) return a.expert_first > b.expert_first;
    }
    return a.id < b.id;
  });
}

using Gap = std::pair<uint64_t, uint64_t>;  // [lo, hi)

// Computes aligned free intervals [lo, hi) inside [floor, ceiling) around sorted disjoint `occupied` slots.
std::vector<Gap> free_gaps(const std::vector<Gap>& occupied, uint64_t floor, uint64_t ceiling, uint64_t align) {
  std::vector<Gap> gaps;
  uint64_t cursor = align_up(floor, align);
  for (const auto& [lo, hi] : occupied) {
    if (hi <= cursor) continue;
    if (lo >= ceiling) break;
    if (lo > cursor) gaps.push_back({cursor, lo});
    cursor = align_up(hi, align);
    if (cursor >= ceiling) break;
  }
  if (cursor < ceiling) gaps.push_back({cursor, ceiling});
  return gaps;
}

// The sorted, merged ranges `slots` occupy (touching ranges merge).
std::vector<Gap> occupied_ranges(std::span<const PoolSlotLayout> slots) {
  std::vector<Gap> occ;
  occ.reserve(slots.size());
  for (const PoolSlotLayout& s : slots) occ.push_back({s.offset, s.offset + s.bytes});
  if (!std::is_sorted(occ.begin(), occ.end())) std::sort(occ.begin(), occ.end());
  std::vector<Gap> merged;
  merged.reserve(occ.size());
  for (const Gap& iv : occ) {
    if (!merged.empty() && iv.first <= merged.back().second) {
      merged.back().second = std::max(merged.back().second, iv.second);
    } else {
      merged.push_back(iv);
    }
  }
  return merged;
}

// Sorted, disjoint free gaps that find the lowest gap at least n bytes long without visiting every gap: they sit in
// runs of at most 2 * kRun gaps, each run knowing its longest.  Taking a range out keeps the parts of each gap below
// and above it.  A gap list free_gaps made over an occupancy, with a slot's aligned range [offset,
// align_up(offset + bytes)) taken out, is the list free_gaps makes once that slot joins the occupancy: a gap starts
// where an occupied range's aligned end leaves off and stops where the next range starts.
class FirstFitGaps {
 public:
  explicit FirstFitGaps(const std::vector<Gap>& sorted) {
    for (size_t i = 0; i < sorted.size(); i += kRun) {
      Run r;
      r.gaps.assign(sorted.begin() + ptrdiff_t(i), sorted.begin() + ptrdiff_t(std::min(sorted.size(), i + kRun)));
      refresh(r);
      runs_.push_back(std::move(r));
    }
  }

  // The start of the lowest gap at least `bytes` long; false when no gap is.
  bool first_fit(uint64_t bytes, uint64_t* lo) const {
    for (const Run& r : runs_) {
      if (r.longest < bytes) continue;
      for (const Gap& g : r.gaps) {
        if (g.second - g.first >= bytes) {
          *lo = g.first;
          return true;
        }
      }
    }
    return false;
  }

  // Takes [lo, hi) out of every gap it meets.  Only the first gap met can keep a part below lo and only the last a
  // part from hi up, so a run grows by one gap at most.
  void subtract(uint64_t lo, uint64_t hi) {
    if (lo >= hi) return;
    size_t ri = size_t(std::partition_point(runs_.begin(), runs_.end(),
                                            [&](const Run& r) { return r.gaps.back().second <= lo; }) -
                       runs_.begin());
    while (ri < runs_.size() && runs_[ri].gaps.front().first < hi) {
      std::vector<Gap>& gaps = runs_[ri].gaps;
      auto first = std::partition_point(gaps.begin(), gaps.end(), [&](const Gap& g) { return g.second <= lo; });
      auto last = first;
      Gap rest[2];
      size_t n = 0;
      for (; last != gaps.end() && last->first < hi; ++last) {
        if (last->first < lo) rest[n++] = {last->first, lo};
        if (hi < last->second) rest[n++] = {hi, last->second};
      }
      gaps.insert(gaps.erase(first, last), rest, rest + n);
      if (gaps.empty()) {
        runs_.erase(runs_.begin() + ptrdiff_t(ri));
        continue;
      }
      if (gaps.size() > 2 * kRun) {
        Run upper;
        upper.gaps.assign(gaps.begin() + ptrdiff_t(kRun), gaps.end());
        gaps.resize(kRun);
        refresh(upper);
        runs_.insert(runs_.begin() + ptrdiff_t(ri) + 1, std::move(upper));
      }
      refresh(runs_[ri]);
      ++ri;
    }
  }

 private:
  static constexpr size_t kRun = 32;
  struct Run {
    std::vector<Gap> gaps;  // non-empty
    uint64_t longest = 0;
  };
  static void refresh(Run& r) {
    r.longest = 0;
    for (const Gap& g : r.gaps) r.longest = std::max(r.longest, g.second - g.first);
  }
  std::vector<Run> runs_;
};

// Places `ids` largest first (then by id) into `gaps` (ascending, disjoint) by best fit: each takes the shortest gap
// that holds it, the lowest of equally short ones, and leaves that gap's rest from the next aligned offset.  `added`
// gets the placed slots in placement order.  False when one fits nowhere.
bool best_fit(const ResourceManifest& m, const std::vector<Gap>& gaps, std::vector<int> ids, uint64_t align,
              std::vector<PoolSlotLayout>* added) {
  // A placement takes at least its bytes out of one gap: an object longer than every gap, or more bytes than the gaps
  // hold, fails some placement.
  uint64_t longest = 0, room = 0, largest = 0, need = 0;
  for (const auto& [lo, hi] : gaps) {
    longest = std::max(longest, hi - lo);
    room = hi - lo > UINT64_MAX - room ? UINT64_MAX : room + (hi - lo);
  }
  for (int id : ids) {
    const uint64_t bytes = m.objects[size_t(id)].bytes;
    largest = std::max(largest, bytes);
    need = bytes > UINT64_MAX - need ? UINT64_MAX : need + bytes;
  }
  if (largest > longest || need > room) return false;
  std::sort(ids.begin(), ids.end(), [&](int a, int b) {
    const uint64_t ba = m.objects[size_t(a)].bytes, bb = m.objects[size_t(b)].bytes;
    return ba != bb ? ba > bb : a < b;
  });
  std::set<std::tuple<uint64_t, uint64_t, uint64_t>> by_length;  // (hi - lo, lo, hi)
  for (const auto& [lo, hi] : gaps) by_length.insert({hi - lo, lo, hi});
  added->clear();
  added->reserve(ids.size());
  for (int id : ids) {
    const uint64_t bytes = m.objects[size_t(id)].bytes;
    const auto it = by_length.lower_bound({bytes, 0, 0});
    if (it == by_length.end()) return false;
    const auto [len, lo, hi] = *it;
    by_length.erase(it);
    added->push_back({id, lo, bytes, false});
    const uint64_t next_lo = align_up(lo + bytes, align);
    if (next_lo < hi) by_length.insert({hi - next_lo, next_lo, hi});
  }
  return true;
}

// `kept` and `added` (slots best_fit placed in gaps around `kept`) in one list by offset, as a sort of the two lists
// one after the other gives.
void merge_by_offset(std::span<const PoolSlotLayout> kept, std::vector<PoolSlotLayout> added,
                     std::vector<PoolSlotLayout>* merged_out) {
  merged_out->clear();
  merged_out->reserve(kept.size() + added.size());
  const auto by_offset = [](const PoolSlotLayout& a, const PoolSlotLayout& b) { return a.offset < b.offset; };
  // Placed offsets sit in gaps, apart from each other and from every kept offset: with kept offsets ascending and
  // distinct the merge is the one order a sort can give.
  bool distinct = true;
  for (size_t i = 1; i < kept.size() && distinct; ++i) distinct = kept[i - 1].offset < kept[i].offset;
  if (distinct) {
    std::sort(added.begin(), added.end(), by_offset);
    std::merge(kept.begin(), kept.end(), added.begin(), added.end(), std::back_inserter(*merged_out), by_offset);
  } else {
    merged_out->insert(merged_out->end(), kept.begin(), kept.end());
    merged_out->insert(merged_out->end(), added.begin(), added.end());
    std::sort(merged_out->begin(), merged_out->end(), by_offset);
  }
}

bool best_fit_into(const ResourceManifest& m, std::span<const PoolSlotLayout> kept, const std::vector<Gap>& gaps,
                   const std::vector<int>& ids, uint64_t align, std::vector<PoolSlotLayout>* merged_out) {
  std::vector<PoolSlotLayout> added;
  if (!best_fit(m, gaps, ids, align, &added)) return false;
  merge_by_offset(kept, std::move(added), merged_out);
  return true;
}

// Places what it can of `ids` (largest first, each in the shortest gap that holds it) in `gaps`: `added` gets the placed
// slots, `left` the ids no gap held, largest first.
void best_fit_some(const ResourceManifest& m, const std::vector<Gap>& gaps, std::vector<int> ids, uint64_t align,
                   std::vector<PoolSlotLayout>* added, std::vector<int>* left) {
  std::sort(ids.begin(), ids.end(), [&](int a, int b) {
    const uint64_t ba = m.objects[size_t(a)].bytes, bb = m.objects[size_t(b)].bytes;
    return ba != bb ? ba > bb : a < b;
  });
  std::set<std::tuple<uint64_t, uint64_t, uint64_t>> by_length;  // (hi - lo, lo, hi)
  for (const auto& [lo, hi] : gaps)
    if (hi > lo) by_length.insert({hi - lo, lo, hi});
  added->clear();
  left->clear();
  for (int id : ids) {
    const uint64_t bytes = m.objects[size_t(id)].bytes;
    const auto it = by_length.lower_bound({bytes, 0, 0});
    if (it == by_length.end()) {
      left->push_back(id);
      continue;
    }
    const auto [len, lo, hi] = *it;
    by_length.erase(it);
    added->push_back({id, lo, bytes, false});
    const uint64_t next_lo = align_up(lo + bytes, align);
    if (next_lo < hi) by_length.insert({hi - next_lo, next_lo, hi});
  }
}

// Fills each gap, the shortest first, with the set of `ids` that leaves the least of it free, so that objects of
// several sizes go where they fit whole (two 1.86 MiB experts in a 3.72 MiB hole, a 2.23 MiB one in its own), where
// largest-first best fit puts the larger object in the first hole that takes it and strands the rest as pieces too
// short for anything.  The search for a gap's set is over the distinct sizes left and stops at kMaxNodes visits (then
// the best set found so far); a gap that holds more than kMaxCount of the shortest object takes the largest first.
// `added` gets the placed slots (each gap's from its start), `left` the ids no gap held.
void fill_gaps_by_size(const ResourceManifest& m, std::vector<Gap> gaps, const std::vector<int>& ids, uint64_t align,
                       std::vector<PoolSlotLayout>* added, std::vector<int>* left) {
  constexpr int kMaxNodes = 4096;
  constexpr uint64_t kMaxCount = 16;
  added->clear();
  left->clear();
  std::map<uint64_t, std::vector<int>, std::greater<uint64_t>> by_size;  // bytes -> ids, largest first
  for (int id : ids) by_size[m.objects[size_t(id)].bytes].push_back(id);
  for (auto& [bytes, v] : by_size) std::sort(v.begin(), v.end(), std::greater<int>());  // pop_back takes the lowest id
  std::stable_sort(gaps.begin(), gaps.end(), [](const Gap& a, const Gap& b) { return a.second - a.first < b.second - b.first; });
  for (const auto& [lo, hi] : gaps) {
    if (by_size.empty()) break;
    const uint64_t cap = hi - lo;
    std::vector<std::pair<uint64_t, uint64_t>> sizes;  // (bytes, available), largest first
    for (const auto& [bytes, v] : by_size)
      if (!v.empty() && bytes <= cap) sizes.push_back({bytes, v.size()});
    if (sizes.empty()) continue;
    std::vector<uint64_t> take(sizes.size(), 0);
    if (cap / align_up(sizes.back().first, align) > kMaxCount) {
      uint64_t used = 0;  // aligned bytes taken so far (the next object starts there)
      for (size_t i = 0; i < sizes.size(); ++i) {
        const uint64_t a = align_up(sizes[i].first, align);
        while (take[i] < sizes[i].second && used + sizes[i].first <= cap) {
          ++take[i];
          used += a;
        }
      }
    } else {
      std::vector<uint64_t> cur(sizes.size(), 0);
      uint64_t best_used = 0;
      int nodes = 0;
      // `used`: the aligned bytes the objects taken so far span (each object's own bytes rounded up to `align`).
      auto dfs = [&](auto&& self, size_t k, uint64_t used) -> void {
        if (++nodes > kMaxNodes || best_used == cap) return;
        if (used > best_used) {
          best_used = used;
          take = cur;
        }
        if (k == sizes.size()) return;
        const uint64_t a = align_up(sizes[k].first, align);
        const uint64_t most = std::min<uint64_t>(sizes[k].second, used <= cap ? (cap - used) / a : 0);
        for (uint64_t c = most + 1; c-- > 0;) {
          cur[k] = c;
          self(self, k + 1, used + c * a);
          if (best_used == cap) break;
        }
        cur[k] = 0;
      };
      dfs(dfs, 0, 0);
    }
    uint64_t at = lo;
    for (size_t i = 0; i < sizes.size(); ++i) {
      std::vector<int>& v = by_size[sizes[i].first];
      for (uint64_t c = 0; c < take[i]; ++c) {
        added->push_back({v.back(), at, sizes[i].first, false});
        v.pop_back();
        at = align_up(at + sizes[i].first, align);
      }
      if (v.empty()) by_size.erase(sizes[i].first);
    }
  }
  for (const auto& [bytes, v] : by_size) left->insert(left->end(), v.rbegin(), v.rend());
}

// The layout that keeps kept[0, k) (ascending offsets) where it is and lays out the rest again above it: the incoming
// objects first fill the holes among the kept prefix where they fit, then the slots past the prefix, in their order,
// and the incoming objects no hole held pack one after another from the prefix's aligned end, so a slot past the
// prefix that already sits where the packing puts it does not move.  False where they pass `ceiling`.  Nothing goes
// below `base` (aligned; every kept slot is at or above it).  k = 0 packs every object from `base`, which fits whenever
// their aligned bytes do.
bool keep_prefix_pack_rest(const ResourceManifest& m, const std::vector<PoolSlotLayout>& kept, size_t k,
                           const std::vector<int>& incoming, uint64_t align, uint64_t ceiling,
                           std::vector<PoolSlotLayout>* out, uint64_t base = 0) {
  std::vector<Gap> occ;
  occ.reserve(k);
  for (size_t i = 0; i < k; ++i) occ.push_back({kept[i].offset, kept[i].offset + kept[i].bytes});
  const uint64_t start = k > 0 ? align_up(kept[k - 1].offset + kept[k - 1].bytes, align) : base;
  if (start > ceiling) return false;
  std::vector<PoolSlotLayout> in_holes;
  std::vector<int> left;
  best_fit_some(m, start > base ? free_gaps(occ, base, start, align) : std::vector<Gap>{}, incoming, align,
                &in_holes, &left);
  std::vector<PoolSlotLayout> slots(kept.begin(), kept.begin() + std::ptrdiff_t(k));
  slots.reserve(kept.size() + incoming.size());
  uint64_t cursor = start;
  auto pack = [&](int id, uint64_t bytes) {
    const uint64_t offset = align_up(cursor, align);
    if (offset < cursor || offset > ceiling || bytes > ceiling - offset) return false;
    slots.push_back({id, offset, bytes, false});
    cursor = offset + bytes;
    return true;
  };
  for (size_t i = k; i < kept.size(); ++i)
    if (!pack(kept[i].object_id, kept[i].bytes)) return false;
  for (int id : left)
    if (!pack(id, m.objects[size_t(id)].bytes)) return false;
  std::sort(in_holes.begin(), in_holes.end(),
            [](const PoolSlotLayout& a, const PoolSlotLayout& b) { return a.offset < b.offset; });
  merge_by_offset(slots, std::move(in_holes), out);
  return true;
}

// Conditions best_fit needs of a set of gaps to place `ids`, kept current as gaps come and go, so a placement bound
// to fail is not tried: the gaps hold the objects' bytes, and for each of the largest object sizes t, they have room
// for every object at least t long (a gap of length len holds at most (len - t) / align_up(t) + 1 of them, each
// starting aligned past the one before).
class FitBound {
 public:
  FitBound(const ResourceManifest& m, const std::vector<int>& ids, uint64_t align) : align_(align) {
    std::vector<uint64_t> bytes;
    for (int id : ids) {
      bytes.push_back(m.objects[size_t(id)].bytes);
      need_ = bytes.back() > UINT64_MAX - need_ ? UINT64_MAX : need_ + bytes.back();
    }
    std::sort(bytes.rbegin(), bytes.rend());
    for (size_t i = 0; i < bytes.size(); ++i) {
      if (i + 1 < bytes.size() && bytes[i + 1] == bytes[i]) continue;  // the last of a run: i + 1 objects this long
      if (sizes_.size() == kSizes) break;
      sizes_.push_back(bytes[i]);
      count_.push_back(i + 1);
    }
    room_for_.assign(sizes_.size(), 0);
  }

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

}  // namespace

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
  sort_entries(entries, !req.heat.empty());
  out.slots.reserve(entries.size());
  uint64_t cursor = 0;
  for (const PackEntry& e : entries) {
    const uint64_t bytes = m.objects[size_t(e.id)].bytes;
    const uint64_t offset = align_up(cursor, req.alignment);
    if (offset < cursor || offset + bytes < offset) return refused("the pool layout overflows 64-bit offsets");
    out.slots.push_back({e.id, offset, bytes, false});
    cursor = offset + bytes;
  }
  out.end_bytes = cursor;
  return out;
}

uint64_t decode_pool_fragment_bytes(const std::vector<uint64_t>& largest_expert_bytes) {
  uint64_t room = 0;
  for (const uint64_t b : largest_expert_bytes) room += (b + kPoolSlotAlignment - 1) & ~(kPoolSlotAlignment - 1);
  return room;
}

PoolLayout update_pool_layout(const ResourceManifest& m, const PoolLayoutRequest& req, const PoolLayout* prev,
                              uint64_t ceiling_bytes, uint64_t hard_ceiling_bytes) {
  if (!prev || !prev->valid || prev->slots.empty()) return build_pool_layout(m, req);
  PoolLayout out;
  std::vector<PackEntry> entries;
  if (std::string err = collect_entries(m, req, &out.fixed_objects, &entries); !err.empty()) return refused(err);
  if (entries.empty()) return out;

  const uint64_t align = req.alignment;
  uint64_t packed_bytes = 0;
  for (const PackEntry& e : entries) packed_bytes += align_up(m.objects[size_t(e.id)].bytes, align);
  const uint64_t eff_ceiling = ceiling_bytes > 0 ? ceiling_bytes : std::max(prev->end_bytes, packed_bytes);
  if (eff_ceiling < packed_bytes) return build_pool_layout(m, req);

  const std::vector<const PoolSlotLayout*> prev_slot = slots_by_object(*prev, m.objects.size());
  // The slot of `prev` an entry stays in; null where it has none it can keep.
  const auto kept_slot = [&](const PackEntry& e) -> const PoolSlotLayout* {
    const PoolSlotLayout* s = prev_slot[size_t(e.id)];
    const uint64_t bytes = m.objects[size_t(e.id)].bytes;
    return s && s->bytes == bytes && (s->offset % align) == 0 && s->offset + bytes <= eff_ceiling ? s : nullptr;
  };
  // A layout that holds exactly the requested objects stays as it is.
  if (prev->slots.size() == entries.size() &&
      std::all_of(entries.begin(), entries.end(), [&](const PackEntry& e) { return kept_slot(e) != nullptr; })) {
    bool disjoint = true;
    uint64_t end = 0;
    for (const PoolSlotLayout& s : prev->slots) {
      disjoint = disjoint && s.offset >= end;
      end = s.offset + s.bytes;
    }
    if (disjoint) {
      out.slots = prev->slots;
      for (PoolSlotLayout& s : out.slots) s.dual_copy = false;
      out.end_bytes = end;
      return out;
    }
  }
  sort_entries(entries, !req.heat.empty());

  std::vector<PoolSlotLayout> kept;
  std::vector<int> incoming;
  kept.reserve(entries.size());
  for (const PackEntry& e : entries) {
    if (const PoolSlotLayout* s = kept_slot(e)) {
      kept.push_back({e.id, s->offset, s->bytes, false});
    } else {
      incoming.push_back(e.id);
    }
  }
  // Drop any overlapping slots from a malformed `prev` into `incoming`.
  std::sort(kept.begin(), kept.end(), [](const PoolSlotLayout& a, const PoolSlotLayout& b) {
    return a.offset < b.offset;
  });
  {
    std::vector<PoolSlotLayout> clean;
    clean.reserve(kept.size());
    uint64_t prev_end = 0;
    for (const PoolSlotLayout& s : kept) {
      if (s.offset >= prev_end) {
        clean.push_back(s);
        prev_end = s.offset + s.bytes;
      } else {
        incoming.push_back(s.object_id);
      }
    }
    kept.swap(clean);
  }

  auto try_place = [&](const std::vector<PoolSlotLayout>& cur_kept, const std::vector<int>& to_place,
                       std::vector<PoolSlotLayout>* merged_out) -> bool {
    std::vector<Gap> occ;
    occ.reserve(cur_kept.size());
    for (const PoolSlotLayout& s : cur_kept) occ.push_back({s.offset, s.offset + s.bytes});
    return best_fit_into(m, cur_kept, free_gaps(occ, 0, eff_ceiling, align), to_place, align, merged_out);
  };

  auto finish = [&](std::vector<PoolSlotLayout> slots) {
    out.slots = std::move(slots);
    out.end_bytes = out.slots.empty() ? 0 : (out.slots.back().offset + out.slots.back().bytes);
    return out;
  };

  std::vector<PoolSlotLayout> merged;
  if (try_place(kept, incoming, &merged)) return finish(std::move(merged));
  // The kept slots as `prev` placed them, for the last resort below (the passes in between move some).
  const std::vector<PoolSlotLayout> kept_as_placed = kept;
  const std::vector<int> incoming_as_given = incoming;
  // Before moving any kept slot: the holes filled by size (fill_gaps_by_size) under the ceiling, then up to the hard
  // ceiling, whose room past the ceiling the caller holds for this (an expert swap on a full pool whose sizes do not
  // match the holes it leaves; decode_pool_fragment_bytes).
  const uint64_t eff_hard = std::max(eff_ceiling, hard_ceiling_bytes);
  std::vector<uint64_t> tops{eff_ceiling};
  if (eff_hard > eff_ceiling) tops.push_back(eff_hard);
  for (const uint64_t top : tops) {
    std::vector<Gap> occ;
    occ.reserve(kept.size());
    for (const PoolSlotLayout& sl : kept) occ.push_back({sl.offset, sl.offset + sl.bytes});
    std::vector<PoolSlotLayout> added;
    std::vector<int> left;
    fill_gaps_by_size(m, free_gaps(occ, 0, top, align), incoming, align, &added, &left);
    if (left.empty()) {
      merge_by_offset(kept, std::move(added), &merged);
      return finish(std::move(merged));
    }
  }

  // Same-size interior hole closing: pull tail kept slots down into same-size interior holes so scattered holes
  // coalesce into one contiguous free span at the slab boundary (handles cross-size MoE swaps in O(delta) moves).
  // Each move changes the holes (free_gaps of the kept slots below their end) in two places: the hole the slot lands
  // in keeps its part past the slot's aligned end, and the slot's old range joins the holes beside it (or, from the
  // last slot, lowers the end).  The holes, the slots by offset and their sizes are kept current move by move, and a
  // placement is tried only when FitBound allows it.  Offsets stay distinct: `kept` is ascending and disjoint, and a
  // slot moves into a free gap.
  {
    std::vector<PoolSlotLayout> pool = kept;  // indices stay; offsets change
    std::map<uint64_t, size_t> at;            // offset -> index in `pool`
    std::map<uint64_t, std::set<uint64_t>> offsets_by_size;  // aligned slot size -> the offsets of its slots
    for (size_t i = 0; i < pool.size(); ++i) {
      at.emplace(pool[i].offset, i);
      offsets_by_size[align_up(pool[i].bytes, align)].insert(pool[i].offset);
    }
    uint64_t cur_end = pool.empty() ? 0 : pool.back().offset + pool.back().bytes;
    FitBound bound(m, incoming, align);
    std::map<uint64_t, uint64_t> holes;  // lo -> hi
    auto add_hole = [&](uint64_t lo, uint64_t hi) {
      holes.emplace(lo, hi);
      bound.add_gap(hi - lo);
    };
    auto drop_holes = [&](std::map<uint64_t, uint64_t>::iterator first, std::map<uint64_t, uint64_t>::iterator last) {
      for (auto it = first; it != last; ++it) bound.drop_gap(it->second - it->first);
      holes.erase(first, last);
    };
    {
      std::vector<Gap> occ;
      occ.reserve(pool.size());
      for (const PoolSlotLayout& s : pool) occ.push_back({s.offset, s.offset + s.bytes});
      for (const auto& [lo, hi] : free_gaps(occ, 0, cur_end, align)) add_hole(lo, hi);
    }
    auto by_offset = [&] {
      std::vector<PoolSlotLayout> sorted;
      sorted.reserve(pool.size());
      for (const auto& [off, i] : at) sorted.push_back(pool[i]);
      return sorted;
    };
    for (size_t iter = 0; iter < pool.size(); ++iter) {
      // The lowest hole with a kept slot above it whose aligned size evenly divides the hole: of those, the highest
      // slot (the highest of each such size, the highest of those).
      std::optional<std::pair<uint64_t, uint64_t>> pick;  // (offset, aligned size)
      auto hole = holes.begin();
      for (; hole != holes.end() && !pick; ++hole) {
        const uint64_t g_len = hole->second - hole->first;
        for (const auto& [sb, offs] : offsets_by_size) {
          if (sb > g_len) break;
          if (sb == 0 || g_len % sb != 0) continue;
          const uint64_t top = *offs.rbegin();
          if (top > hole->first && (!pick || top > pick->first)) pick = {top, sb};
        }
      }
      if (!pick) break;
      const auto [g_lo, g_hi] = *std::prev(hole);
      const auto [from, sb] = *pick;
      const size_t i = at.at(from);
      drop_holes(std::prev(hole), hole);
      if (g_lo + sb < g_hi) add_hole(g_lo + sb, g_hi);
      at.erase(from);
      at.emplace(g_lo, i);
      pool[i].offset = g_lo;
      std::set<uint64_t>& offs = offsets_by_size[sb];
      offs.erase(from);
      offs.insert(g_lo);
      const auto above = at.upper_bound(from);
      const PoolSlotLayout& below = pool[std::prev(above)->second];  // the moved slot at least sits below
      if (above == at.end()) {
        cur_end = below.offset + below.bytes;
        drop_holes(holes.lower_bound(cur_end), holes.end());
      } else {
        const uint64_t lo = align_up(below.offset + below.bytes, align), hi = pool[above->second].offset;
        drop_holes(holes.lower_bound(lo), holes.lower_bound(hi));
        add_hole(lo, hi);
      }

      // try_place's gaps: the holes, then the span from the last slot's aligned end to the ceiling.
      const uint64_t tail_lo = align_up(cur_end, align);
      const uint64_t tail = tail_lo < eff_ceiling ? eff_ceiling - tail_lo : 0;
      if (!bound.may_fit(tail)) continue;
      std::vector<Gap> gaps(holes.begin(), holes.end());
      if (tail > 0) gaps.push_back({tail_lo, eff_ceiling});
      std::vector<PoolSlotLayout> added;
      if (best_fit(m, gaps, incoming, align, &added)) {
        merge_by_offset(by_offset(), std::move(added), &merged);
        return finish(std::move(merged));
      }
    }
    kept = by_offset();
  }

  // Bounded tail slide: vacate up to min(kept/4, 24) highest-offset kept slots to absorb straddling slack.
  const size_t max_pops = std::min(kept.size() / 4, size_t(24));
  for (size_t pop = 0; pop < max_pops && !kept.empty(); ++pop) {
    incoming.push_back(kept.back().object_id);
    kept.pop_back();
    if (try_place(kept, incoming, &merged)) return finish(std::move(merged));
  }

  // Last resort: keep the longest prefix of the kept slots in place and pack the rest above it (keep_prefix_pack_rest),
  // instead of packing every object again from 0.  On a pool filled to within a few MiB, an expert swap whose sizes do
  // not match the holes it leaves (other layers' experts, other counts a layer) reaches here; a fresh pack moved
  // nearly every slot, which a phase switch then reloaded from host memory (GiB over PCIe a swap).  Prefix length k is
  // binary searched over [0, kept]: k = 0 always fits (it is the fresh pack in the kept order), and only a k that was
  // tried and fit is taken, so the result is a valid layout even where fitting is not monotone in k.
  {
    size_t lo = 0, hi = kept_as_placed.size();
    std::vector<PoolSlotLayout> best;
    if (!keep_prefix_pack_rest(m, kept_as_placed, 0, incoming_as_given, align, eff_hard, &best))
      return build_pool_layout(m, req);
    while (lo < hi) {
      const size_t mid = lo + (hi - lo + 1) / 2;
      std::vector<PoolSlotLayout> trial;
      if (keep_prefix_pack_rest(m, kept_as_placed, mid, incoming_as_given, align, eff_hard, &trial)) {
        lo = mid;
        best.swap(trial);
      } else {
        hi = mid - 1;
      }
    }
    // Never more moves than the fresh pack this replaces: of the two, the one that leaves more bytes in place.
    PoolLayout fresh = build_pool_layout(m, req);
    auto stayed = [&](const std::vector<PoolSlotLayout>& slots) {
      uint64_t b = 0;
      for (const PoolSlotLayout& sl : slots)
        if (const PoolSlotLayout* p = prev_slot[size_t(sl.object_id)];
            p && p->offset == sl.offset && p->bytes == sl.bytes)
          b += sl.bytes;
      return b;
    };
    if (fresh.valid && stayed(fresh.slots) > stayed(best)) return fresh;
    return finish(std::move(best));
  }
}

PoolLayout build_prefill_resident_slots(const ResourceManifest& m, const PoolLayoutRequest& req, uint64_t arena_bytes,
                                        const PoolLayout* decode_layout, uint64_t ceiling_bytes,
                                        uint64_t hard_ceiling_bytes) {
  PoolLayout out;
  std::vector<PackEntry> entries;
  if (std::string err = collect_entries(m, req, &out.fixed_objects, &entries); !err.empty()) return refused(err);
  if (entries.empty()) return out;

  const uint64_t align = req.alignment;
  const uint64_t floor = align_up(arena_bytes, align);
  const uint64_t eff_hard = hard_ceiling_bytes;
  const bool have_decode = decode_layout && decode_layout->valid;
  const std::vector<const PoolSlotLayout*> decode_slot =
      have_decode ? slots_by_object(*decode_layout, m.objects.size()) : std::vector<const PoolSlotLayout*>{};
  std::vector<PoolSlotLayout> stationary;
  std::vector<PackEntry> displaced;
  stationary.reserve(entries.size());
  // Whether a slot sits where the pass can leave it.
  const auto stays = [&](const PoolSlotLayout& s, uint64_t bytes) {
    return s.bytes == bytes && s.offset >= floor && (s.offset % align) == 0 &&
           (eff_hard == 0 || s.offset + bytes <= eff_hard);
  };
  const auto by_offset = [](const PoolSlotLayout& a, const PoolSlotLayout& b) { return a.offset < b.offset; };
  for (const PackEntry& e : entries) {
    const uint64_t bytes = m.objects[size_t(e.id)].bytes;
    if (const PoolSlotLayout* s = have_decode ? decode_slot[size_t(e.id)] : nullptr; s && stays(*s, bytes))
      stationary.push_back({e.id, s->offset, bytes, s->dual_copy});
    else
      displaced.push_back(e);
  }
  if (displaced.empty() && std::is_sorted(decode_layout->slots.begin(), decode_layout->slots.end(), by_offset)) {
    // Every entry stays: the decode layout's order is theirs.
    std::vector<uint8_t> requested(m.objects.size(), 0);
    for (const PackEntry& e : entries) requested[size_t(e.id)] = 1;
    stationary.clear();
    for (const PoolSlotLayout& s : decode_layout->slots)
      if (s.object_id >= 0 && size_t(s.object_id) < requested.size() && decode_slot[size_t(s.object_id)] == &s &&
          requested[size_t(s.object_id)])
        stationary.push_back(s);
  } else {
    std::sort(stationary.begin(), stationary.end(), by_offset);
  }
  sort_entries(displaced, !req.heat.empty());

  std::vector<PoolSlotLayout> placed = stationary;
  const uint64_t dec_end = have_decode ? decode_layout->end_bytes : 0;
  if (!displaced.empty()) {
    // Every offset and end below stays at or under `top` (the highest decode end, aligned, plus every displaced
    // object's aligned bytes), so no sum or align_up here wraps.  A layout that reaches within that of 2^64 is
    // refused.
    bool overflow = false;
    uint64_t top = std::max(floor, dec_end);
    if (have_decode) {
      for (const PoolSlotLayout& s : decode_layout->slots) {
        if (s.offset + s.bytes < s.offset) overflow = true;
        top = std::max(top, s.offset + s.bytes);
      }
    }
    if (top > UINT64_MAX - (align - 1)) overflow = true;
    top = align_up(top, align);
    for (const PackEntry& e : displaced) {
      const uint64_t bytes = m.objects[size_t(e.id)].bytes;
      if (overflow || bytes > UINT64_MAX - (align - 1) || align_up(bytes, align) > UINT64_MAX - top) {
        overflow = true;
        break;
      }
      top += align_up(bytes, align);
    }
    if (overflow) return refused("the prefill pool layout overflows 64-bit offsets");

    // Each displaced object takes the lowest free gap in [floor, dec_end) that also misses every decode slot reaching
    // past floor (so a prefill clobbers no warm decode weight it need not, nor grows the pool past dec_end), else the
    // lowest gap from floor up among the slots placed so far (the last gap is open-ended).  Both gap lists are built
    // once and lose each placed slot's aligned range as it lands.
    std::optional<FirstFitGaps> avoid_gaps;
    if (dec_end > floor) {
      std::vector<PoolSlotLayout> occupied = stationary;
      for (const PoolSlotLayout& s : decode_layout->slots) {
        if (s.offset + s.bytes > floor) occupied.push_back(s);
      }
      avoid_gaps.emplace(free_gaps(occupied_ranges(occupied), floor, dec_end, align));
    }
    std::vector<Gap> open;
    uint64_t cursor = floor;
    for (const auto& [lo, hi] : occupied_ranges(stationary)) {
      if (hi <= cursor) continue;
      if (lo > cursor) open.push_back({cursor, lo});
      cursor = align_up(hi, align);
    }
    open.push_back({cursor, UINT64_MAX});
    FirstFitGaps placed_gaps(open);
    for (const PackEntry& e : displaced) {
      const uint64_t bytes = m.objects[size_t(e.id)].bytes;
      uint64_t chosen = 0;
      if (!(avoid_gaps && avoid_gaps->first_fit(bytes, &chosen))) placed_gaps.first_fit(bytes, &chosen);
      const uint64_t taken_end = align_up(chosen + bytes, align);
      placed_gaps.subtract(chosen, taken_end);
      if (avoid_gaps) avoid_gaps->subtract(chosen, taken_end);
      placed.push_back({e.id, chosen, bytes, false});
    }
  }

  if (!displaced.empty()) std::sort(placed.begin(), placed.end(), by_offset);
  uint64_t end_b = placed.empty() ? 0 : (placed.back().offset + placed.back().bytes);
  // The bytes of `slots` that sit where the decode layout has them.
  auto stayed = [&](const std::vector<PoolSlotLayout>& slots) {
    uint64_t b = 0;
    for (const PoolSlotLayout& sl : slots)
      if (const PoolSlotLayout* d = have_decode ? decode_slot[size_t(sl.object_id)] : nullptr;
          d && d->offset == sl.offset && d->bytes == sl.bytes)
        b += sl.bytes;
    return b;
  };

  // If appending a large displaced object (e.g., head on a short prompt) overflowed `ceiling_bytes`, slide the
  // minimum lowest stationary prefix above `floor` into interior holes inside [floor, ceiling) via largest-first
  // best-fit, stepping up slightly within `eff_hard` if a sub-slot fragmentation sliver blocks an exact fit.
  bool slid = false;
  if (ceiling_bytes > 0 && end_b > ceiling_bytes) {
    // The slide keeps a suffix of `stationary`.  When stationary slots are ascending and disjoint (a valid decode
    // layout's are), the gaps a suffix leaves in [floor, ceil) are [floor, its first offset) and the gaps every
    // stationary slot leaves above that offset: past the suffix's first slot both walks see the same ranges.
    bool disjoint = true;
    for (size_t i = 1; i < stationary.size() && disjoint; ++i)
      disjoint = stationary[i - 1].offset + stationary[i - 1].bytes <= stationary[i].offset;
    std::vector<Gap> all_gaps;
    std::optional<uint64_t> all_gaps_ceil;
    auto suffix_gaps = [&](size_t k, uint64_t ceil) {
      const std::span<const PoolSlotLayout> kept_slots = std::span<const PoolSlotLayout>(stationary).subspan(k);
      if (!disjoint) return free_gaps(occupied_ranges(kept_slots), floor, ceil, align);
      if (all_gaps_ceil != ceil) {
        all_gaps = free_gaps(occupied_ranges(stationary), floor, ceil, align);
        all_gaps_ceil = ceil;
      }
      const uint64_t first = kept_slots.empty() ? UINT64_MAX : kept_slots.front().offset;
      std::vector<Gap> gaps;
      if (floor < std::min(first, ceil)) gaps.push_back({floor, std::min(first, ceil)});
      gaps.insert(gaps.end(),
                  std::upper_bound(all_gaps.begin(), all_gaps.end(), first,
                                   [](uint64_t off, const Gap& g) { return off < g.first; }),
                  all_gaps.end());
      return gaps;
    };
    auto try_fit_ceiling = [&](size_t first_kept, const std::vector<int>& ids, uint64_t ceil,
                               std::vector<PoolSlotLayout>* merged_out) -> bool {
      return best_fit_into(m, std::span<const PoolSlotLayout>(stationary).subspan(first_kept),
                           suffix_gaps(first_kept, ceil), ids, align, merged_out);
    };

    auto try_slide_under = [&](uint64_t ceil, std::vector<PoolSlotLayout>* out_slots) -> bool {
      std::vector<int> to_fit;
      to_fit.reserve(displaced.size() + 64);
      uint64_t front_need = 0;
      for (const PackEntry& e : displaced) {
        to_fit.push_back(e.id);
        front_need += align_up(m.objects[size_t(e.id)].bytes, align);
      }
      if (try_fit_ceiling(0, to_fit, ceil, out_slots)) return true;
      if (stationary.empty()) return false;
      // Slide lowest stationary slots past [floor, floor + front_need) so displaced large weights (e.g., drafter +
      // head on short prompts) open a contiguous front span while displaced small experts settle into interior holes.
      constexpr uint64_t kLargeNonExpertBytes = uint64_t(4) << 20;
      constexpr uint64_t kLargeAnyBytes = uint64_t(16) << 20;
      size_t drop_n = 0;
      while (drop_n < stationary.size() && stationary[drop_n].offset < floor + front_need) {
        const int sid = stationary[drop_n].object_id;
        const ResourceObject& so = m.objects[size_t(sid)];
        const uint64_t sb = align_up(so.bytes, align);
        to_fit.push_back(sid);
        if (sb >= kLargeAnyBytes || (so.kind != ObjectKind::expert_group && sb >= kLargeNonExpertBytes)) {
          front_need += sb;
        }
        ++drop_n;
      }
      if (drop_n == 0) return false;
      if (try_fit_ceiling(drop_n, to_fit, ceil, out_slots)) return true;
      // If interior holes still straddle slightly, slide up to 32 additional lowest stationary slots.
      for (size_t extra = 0; extra < 32 && drop_n < stationary.size(); ++extra, ++drop_n) {
        to_fit.push_back(stationary[drop_n].object_id);
        if (try_fit_ceiling(drop_n + 1, to_fit, ceil, out_slots)) return true;
      }
      return false;
    };

    std::vector<uint64_t> cand_ceils;
    auto push_ceil = [&](uint64_t c) {
      if (eff_hard > 0 && c > eff_hard) c = eff_hard;
      if (c > 0 && (cand_ceils.empty() || c > cand_ceils.back())) cand_ceils.push_back(c);
    };
    push_ceil(ceiling_bytes);
    for (uint64_t pad : {uint64_t(4) << 20, uint64_t(16) << 20, uint64_t(64) << 20}) {
      if (ceiling_bytes <= UINT64_MAX - pad) push_ceil(ceiling_bytes + pad);
    }
    if (eff_hard > 0) push_ceil(eff_hard);

    std::vector<PoolSlotLayout> fitted;
    for (uint64_t cand : cand_ceils) {
      if (try_slide_under(cand, &fitted)) {
        placed = std::move(fitted);
        end_b = placed.empty() ? 0 : (placed.back().offset + placed.back().bytes);
        slid = true;
        break;
      }
    }
  }
  // The slide's prefix grows by each large slot it moves, so where the stationary slots are as large as what they make
  // room for (a dense model's layers above the head an arena displaces) it moves every one of them to stay under the
  // soft ceiling, where a layout within the hard ceiling moves one of them, or none.  A slide that moved most of the
  // stationary bytes is weighed against the layouts within the hard ceiling below.
  bool cascaded = false;
  if (slid) {
    uint64_t stationary_bytes = 0;
    for (const PoolSlotLayout& s : stationary) stationary_bytes += s.bytes;
    cascaded = stayed(placed) < stationary_bytes / 2;
  }

  // Where the layout still passes the hard VRAM ceiling, or the slide moved most of the stationary slots, the layout
  // within it that leaves the most of the decode slots' bytes in place, of: the longest prefix of the stationary slots
  // kept with the rest packed above it (keep_prefix_pack_rest from floor); the shortest prefix moved, best fit with the
  // displaced objects into the gaps the rest leaves (the slide above, unbounded); every object packed again from floor
  // (the dense repack: it moves nearly every slot, which the pass and the decode layout after it then reload from host
  // memory, GiB over PCIe).  A long prompt on a full pool, whose displaced objects pass the ceiling by a few MiB, gets
  // here.  A slide's layout is replaced only by one that leaves more in place.
  if (eff_hard > 0 && (end_b > eff_hard || cascaded)) {
    std::vector<PoolSlotLayout> dense;
    dense.reserve(entries.size());
    sort_entries(entries, !req.heat.empty());
    uint64_t cursor = floor;
    for (const PackEntry& e : entries) {
      const uint64_t bytes = m.objects[size_t(e.id)].bytes;
      const uint64_t off = align_up(cursor, align);
      if (off < cursor || off + bytes < off) return refused("the prefill pool layout overflows 64-bit offsets");
      dense.push_back({e.id, off, bytes, false});
      cursor = off + bytes;
    }
    // Both prefix lengths are binary searched over [0, stationary]; only a length tried that fit is taken.  Stationary
    // slots that overlap (a decode layout that is not valid) keep the dense repack alone.
    bool disjoint = true;
    for (size_t i = 1; i < stationary.size() && disjoint; ++i)
      disjoint = stationary[i - 1].offset + stationary[i - 1].bytes <= stationary[i].offset;
    std::vector<int> displaced_ids;
    displaced_ids.reserve(displaced.size());
    for (const PackEntry& e : displaced) displaced_ids.push_back(e.id);
    std::vector<PoolSlotLayout> kept_prefix;
    const bool have_prefix =
        disjoint && keep_prefix_pack_rest(m, stationary, 0, displaced_ids, align, eff_hard, &kept_prefix, floor);
    if (have_prefix) {
      size_t lo = 0, hi = stationary.size();
      while (lo < hi) {
        const size_t mid = lo + (hi - lo + 1) / 2;
        std::vector<PoolSlotLayout> trial;
        if (keep_prefix_pack_rest(m, stationary, mid, displaced_ids, align, eff_hard, &trial, floor)) {
          lo = mid;
          kept_prefix.swap(trial);
        } else {
          hi = mid - 1;
        }
      }
    }
    auto move_prefix = [&](size_t k, std::vector<PoolSlotLayout>* out_slots) {
      std::vector<int> ids = displaced_ids;
      for (size_t i = 0; i < k; ++i) ids.push_back(stationary[i].object_id);
      const std::span<const PoolSlotLayout> rest = std::span<const PoolSlotLayout>(stationary).subspan(k);
      return best_fit_into(m, rest, free_gaps(occupied_ranges(rest), floor, eff_hard, align), ids, align, out_slots);
    };
    std::vector<PoolSlotLayout> moved_prefix;
    const bool have_moved = disjoint && move_prefix(stationary.size(), &moved_prefix);
    if (have_moved) {
      size_t lo = 0, hi = stationary.size();
      while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        std::vector<PoolSlotLayout> trial;
        if (move_prefix(mid, &trial)) {
          hi = mid;
          moved_prefix.swap(trial);
        } else {
          lo = mid + 1;
        }
      }
    }
    std::vector<PoolSlotLayout>* best = nullptr;
    uint64_t best_stayed = 0;
    for (auto [ok, cand] : {std::pair{have_prefix, &kept_prefix}, std::pair{have_moved, &moved_prefix}}) {
      if (!ok) continue;
      const uint64_t b = stayed(*cand);
      if (!best || b > best_stayed) {
        best = cand;
        best_stayed = b;
      }
    }
    const bool take_best = end_b <= eff_hard ? best && best_stayed > stayed(placed)
                                             : best && (cursor >= end_b || best_stayed >= stayed(dense));
    if (take_best) {
      // A slot where the decode layout has it keeps that slot's dual_copy, as a stationary slot does.
      for (PoolSlotLayout& sl : *best)
        if (const PoolSlotLayout* d = have_decode ? decode_slot[size_t(sl.object_id)] : nullptr;
            d && d->offset == sl.offset && d->bytes == sl.bytes)
          sl.dual_copy = d->dual_copy;
      placed = std::move(*best);
      end_b = placed.empty() ? 0 : (placed.back().offset + placed.back().bytes);
    } else if (end_b > eff_hard && cursor < end_b) {
      placed = std::move(dense);
      end_b = cursor;
    }
  }

  out.slots = std::move(placed);
  out.end_bytes = end_b;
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

  std::vector<std::pair<uint64_t, uint64_t>> gaps;  // [lo, hi): what the kept slots past the arena leave free
  std::vector<uint64_t> reached;                    // the kept slots to place again, in slot order
  uint64_t cursor = floor;
  for (const PoolSlotLayout& s : decode_layout.slots) {
    if (!keeps(s) || s.bytes == 0) continue;
    if (s.offset < floor || past_ceiling(s)) {
      reached.push_back(s.bytes);
      continue;
    }
    if (s.offset > cursor) gaps.push_back({cursor, s.offset});
    cursor = std::max(cursor, align_up(s.offset + s.bytes, alignment));
  }
  if (top > cursor) gaps.push_back({cursor, top});
  for (const uint64_t bytes : reached) {
    bool placed = false;
    for (auto& [lo, hi] : gaps) {
      if (hi - lo < bytes) continue;
      lo = std::min(hi, align_up(lo + bytes, alignment));
      placed = true;
      break;
    }
    if (!placed) return false;
  }
  return true;
}

void tag_dual_copy(PoolLayout& layout, uint64_t boundary) {
  layout.dual_copy_boundary = boundary;
  layout.dual_copy_bytes = 0;
  for (PoolSlotLayout& s : layout.slots) {
    s.dual_copy = s.offset + s.bytes <= boundary;
    if (s.dual_copy) layout.dual_copy_bytes += s.bytes;
  }
}

std::vector<ClobberEntry> clobber_list(const PoolLayout& decode_layout, const std::vector<StepArenaWrite>& writes) {
  const auto& slots = decode_layout.slots;
  std::vector<int> first_step(slots.size(), -1);
  for (const StepArenaWrite& w : writes) {
    if (w.step < 0) throw std::invalid_argument("clobber_list: a write has a negative step");
    if (w.hi <= w.lo) continue;
    // Slots are ascending and disjoint: the first one that ends past w.lo is the first that can overlap.
    auto it = std::upper_bound(slots.begin(), slots.end(), w.lo,
                               [](uint64_t lo, const PoolSlotLayout& s) { return lo < s.offset + s.bytes; });
    for (; it != slots.end() && it->offset < w.hi; ++it) {
      if (!overlaps(w.lo, w.hi, *it)) continue;
      int& f = first_step[size_t(it - slots.begin())];
      if (f < 0 || w.step < f) f = w.step;
    }
  }
  std::vector<std::pair<int, size_t>> hit;  // (first step, slot index): slot index orders by offset
  for (size_t i = 0; i < slots.size(); ++i)
    if (first_step[i] >= 0) hit.push_back({first_step[i], i});
  std::sort(hit.begin(), hit.end());
  std::vector<ClobberEntry> out;
  out.reserve(hit.size());
  for (const auto& [step, i] : hit)
    out.push_back({slots[i].object_id, step, slots[i].dual_copy ? ClobberAction::drop : ClobberAction::evict});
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
