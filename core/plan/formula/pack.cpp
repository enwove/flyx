// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/footprint.h"

#include <bit>
#include <numeric>
#include <set>

namespace flyx::plan {
using namespace interfaces;
namespace {
uint64_t align_to(uint64_t value, uint64_t unit) {
  if (!unit || value > UINT64_MAX - (unit - 1)) return UINT64_MAX;
  return (value + unit - 1) / unit * unit;
}
bool intersects(uint64_t x, uint64_t size, uint64_t lo, uint64_t hi) {
  return x < hi && x + size > lo;
}
using Slot = PoolSlotLayout;
uint64_t end_of(const Slot& s) {
  return s.offset + s.bytes;
}
auto by_offset = [](const Slot& x, const Slot& y) { return x.offset < y.offset; };

// Reuse addresses where possible. Under pressure, progressively free the prefix covering the
// arena, then compact the remaining suffix. The compact layout is the hard capacity fallback.
PoolLayout pack(const ResourceManifest& m, const PoolLayoutRequest& req, uint64_t start, const PoolLayout* previous,
                uint64_t soft, uint64_t hard) {
  PoolLayout l;
  auto fail = [&](const char* why) {
    l.valid = false;
    l.error = why;
    return l;
  };
  const size_t n = m.objects.size();
  const auto a = req.alignment;
  if (!std::has_single_bit(a) || (!req.heat.empty() && req.heat.size() != n) ||
      (!req.fixed_va.empty() && req.fixed_va.size() != n))
    return fail("invalid pool data");
  std::vector<uint8_t> selected(n);
  std::vector<int> ids;
  for (int i : req.objects) {
    if (size_t(i) >= n || selected[i]++) return fail("invalid pool object");
    const auto& obj = m.objects[i];
    if (!obj.bytes) continue;
    if (pool_layout_fixed_kind(obj.kind) || (!req.fixed_va.empty() && req.fixed_va[i]))
      l.fixed_objects.push_back(i);
    else if (is_weight_object_kind(obj.kind))
      ids.push_back(i);
    else
      return fail("non-weight requested in weight pool");
  }
  std::sort(l.fixed_objects.begin(), l.fixed_objects.end());
  auto rank = [&](int i) {
    const auto& o = m.objects[i];
    const int band = o.kind == ObjectKind::drafter_weights ? 3
                     : o.kind == ObjectKind::head_weights  ? 2
                     : o.kind == ObjectKind::embed_weights ? 0
                                                           : 1;
    return std::tuple(band, o.owner.index, o.kind == ObjectKind::expert_group, req.heat.empty() ? 0. : -req.heat[i],
                      o.expert_first, o.part, i);
  };
  std::sort(ids.begin(), ids.end(), [&](int x, int y) { return rank(x) > rank(y); });
  const uint64_t base = align_to(start, a);
  l.end_bytes = base;
  for (int i : ids) {
    uint64_t offset = align_to(l.end_bytes, a);
    if (m.objects[i].bytes > UINT64_MAX - offset) return fail("pool address overflow");
    l.slots.push_back({i, offset, m.objects[i].bytes});
    l.end_bytes = end_of(l.slots.back());
  }
  if (!previous || !previous->valid || !n) return l;
  uint64_t cap = hard ? hard : UINT64_MAX;
  if (!hard && soft) cap = std::max(l.end_bytes, soft);
  if (hard && soft && start && soft >= l.end_bytes) {
    uint64_t slack = 0;
    for (int id : ids)
      if (m.objects[id].kind == ObjectKind::expert_group) slack = std::max(slack, m.objects[id].bytes);
    cap = std::min(cap, std::max(l.end_bytes, soft + std::min(slack, UINT64_MAX - soft)));
  }
  auto old = slots_by_object(*previous, n);
  std::vector<Slot> kept, fresh;
  for (Slot s : l.slots) {
    auto p = old[s.object_id];
    if (p && p->offset >= base && p->offset % a == 0 && p->bytes == s.bytes && end_of(*p) <= cap)
      kept.push_back(*p);
    else
      fresh.push_back(s);
  }
  std::sort(kept.begin(), kept.end(), by_offset);
  for (size_t i = 1; i < kept.size(); ++i)
    if (end_of(kept[i - 1]) > kept[i].offset) return l;
  auto fit = [&](size_t skip, bool suffix = false) {
    auto filled = suffix ? std::vector<Slot>(kept.begin(), kept.end() - skip)
                         : std::vector<Slot>(kept.begin() + skip, kept.end());
    std::multimap<uint64_t, uint64_t> holes;
    auto gap = [&](uint64_t lo, uint64_t hi) {
      lo = align_to(lo, a);
      if (hi > lo) holes.emplace(hi - lo, lo);
    };
    uint64_t tail = base;
    for (auto s : filled) {
      gap(tail, s.offset);
      tail = end_of(s);
    }
    auto pending = fresh;
    if (suffix)
      pending.insert(pending.end(), kept.end() - skip, kept.end());
    else
      pending.insert(pending.end(), kept.begin(), kept.begin() + skip);
    std::stable_sort(pending.begin(), pending.end(), [](Slot x, Slot y) { return x.bytes > y.bytes; });
    for (auto s : pending) {
      if (auto h = holes.lower_bound(s.bytes); h != holes.end()) {
        s.offset = h->second;
        gap(end_of(s), s.offset + h->first);
        holes.erase(h);
      } else {
        s.offset = align_to(tail, a);
        if (s.offset > cap || s.bytes > cap - s.offset) return false;
        tail = end_of(s);
      }
      filled.push_back(s);
    }
    std::sort(filled.begin(), filled.end(), by_offset);
    l.slots = std::move(filled);
    l.end_bytes = tail;
    return true;
  };
  if (kept.empty() || fit(0)) return l;
  // Keep as many stable addresses as fit. A constrained suffix can have
  // unusable holes even when the prefix can be packed without moving.
  if (hard && cap < hard) {
    if (kept.size() > 1 && fit(1)) return l;
    cap = hard;
  }
  size_t lo = 0, hi = kept.size();
  while (hi - lo > 1) {
    auto count = (lo + hi) / 2;
    if (fit(count, true) || fit(count))
      hi = count;
    else
      lo = count;
  }
  return l;
}
}  // namespace

const Slot* PoolLayout::find(int id) const {
  for (const auto& slot : slots)
    if (slot.object_id == id) return &slot;
  return nullptr;
}

std::vector<const Slot*> slots_by_object(const PoolLayout& pool, size_t n) {
  std::vector<const Slot*> index(n);
  for (const auto& s : pool.slots)
    if (size_t(s.object_id) < n) index[s.object_id] = &s;
  return index;
}

bool pool_layout_fixed_kind(ObjectKind k) {
  return k == ObjectKind::kv_exact || k == ObjectKind::kv_draft || k == ObjectKind::recurrent_state;
}

PoolLayout build_pool_layout(const ResourceManifest& m, const PoolLayoutRequest& req) {
  return pack(m, req, 0, nullptr, 0, 0);
}
PoolLayout update_pool_layout(const ResourceManifest& m, const PoolLayoutRequest& req, const PoolLayout* p,
                              uint64_t soft, uint64_t hard) {
  return pack(m, req, 0, p, soft, hard);
}
PoolLayout build_prefill_resident_slots(const ResourceManifest& m, const PoolLayoutRequest& req, uint64_t start,
                                        const PoolLayout* p, uint64_t soft, uint64_t hard) {
  return pack(m, req, start, p, soft, hard);
}
uint64_t decode_pool_fragment_bytes(const std::vector<uint64_t>& sizes) {
  uint64_t sum = 0;
  for (auto bytes : sizes) sum += align_to(bytes, kPoolSlotAlignment);
  return sum;
}
std::string validate_pool_layout(const ResourceManifest& m, const PoolLayout& p, uint64_t a) {
  if (!p.valid || !std::has_single_bit(a)) return "invalid pool";
  uint64_t last = 0;
  std::set<int> found;
  for (const Slot& s : p.slots) {
    const int i = s.object_id;
    if (size_t(i) >= m.objects.size() || !found.insert(i).second || !is_weight_object_kind(m.objects[i].kind) ||
        !s.bytes || s.bytes != m.objects[i].bytes || s.offset % a || s.offset < last || end_of(s) < s.offset ||
        end_of(s) > p.end_bytes)
      return "invalid resident slot";
    last = end_of(s);
  }
  return {};
}
uint64_t DualCopyBudget::dual_copy_watermark() const {
  return std::min(max_prefill_arena_bytes, safe_free_pinned_bytes);
}
uint64_t DualCopyBudget::device_resident_span() const {
  const auto free = device_room_bytes - std::min(device_room_bytes, fixed_bytes);
  return free - std::min(free, max_prefill_arena_bytes);
}
void tag_dual_copy(PoolLayout& p, uint64_t limit) {
  p.dual_copy_boundary = limit;
  p.dual_copy_bytes = 0;
  for (auto& s : p.slots) {
    s.dual_copy = end_of(s) <= limit;
    if (s.dual_copy) p.dual_copy_bytes += s.bytes;
  }
}
std::vector<ClobberEntry> clobber_list(const PoolLayout& pool, const std::vector<StepArenaWrite>& writes) {
  if (std::any_of(writes.begin(), writes.end(), [](auto& w) { return w.step < 0; }))
    throw std::invalid_argument("negative arena write step");
  std::vector<ClobberEntry> out;
  for (auto& s : pool.slots) {
    int first = INT_MAX;
    for (auto& w : writes)
      if (w.hi > w.lo && intersects(s.offset, s.bytes, w.lo, w.hi)) first = std::min(w.step, first);
    if (first != INT_MAX) out.push_back({s.object_id, first, s.dual_copy ? ClobberAction::drop : ClobberAction::evict});
  }
  return out;
}
void compute_in_place_promotions(const PoolLayout& pool, const std::vector<StepArenaWrite>& writes,
                                 std::vector<StreamedPull>& pulls) {
  std::unordered_map<int, Slot> slots;
  for (auto& s : pool.slots) slots.emplace(s.object_id, s);
  for (auto& p : pulls) {
    auto it = slots.find(p.object_id);
    p.promote_in_place = false;
    if (it == slots.end() || p.piece_offset || it->second.offset != p.arena_offset || it->second.bytes != p.bytes)
      continue;
    p.promote_in_place = std::none_of(writes.begin(), writes.end(), [&](auto w) {
      return w.step > p.step && intersects(p.arena_offset, p.bytes, w.lo, w.hi);
    });
  }
}

namespace {

using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

constexpr uint64_t align_up(uint64_t value, uint64_t align) {
  return align > 0 ? (value + align - 1) / align * align : value;
}

bool is_power_of_two(uint64_t x) { return x > 0 && (x & (x - 1)) == 0; }

struct AllocationBlock {
  int block_id = 0;
  int acquire_step = -1;
  int first_live_step = 0;
  int release_step = 0;
  bool from_pull = true;
  bool has_write_back = false;  // true if any member lifetime is written back (D2H) at end of release_step
  int workspace_step = -1;  // >= 0: per-step transient workspace [s, s] packed into the same arena
  bool sparse = false;  // keep object-relative offsets, never coalesce copies across gaps
  uint64_t total_bytes = 0;
  uint64_t arena_offset = 0;
  std::vector<int> lifetime_ids;  // ordered in ascending model order (empty for workspace blocks)
};

StreamArenaPlan fail_plan(std::string why) {
  StreamArenaPlan p;
  p.valid = false;
  p.error = std::move(why);
  return p;
}

bool is_coalescable_expert(const ResourceObject& obj, const StreamLifetime& lt) {
  return lt.from_pull && obj.kind == ObjectKind::expert_group && obj.owner.kind == OwnerKind::layer && lt.slice == 0 &&
         lt.piece_offset == 0 && lt.bytes > 0;
}

bool are_experts_adjacent(const ResourceObject& prev, const ResourceObject& next) {
  if (prev.owner.kind != next.owner.kind || prev.owner.index != next.owner.index) return false;
  if (prev.expert_count > 0 && next.expert_count > 0) {
    return next.expert_first == prev.expert_first + prev.expert_count;
  }
  return next.part == prev.part + 1;
}

uint64_t expert_sort_key(const ResourceObject& obj) {
  if (obj.expert_count > 0) return (uint64_t(obj.expert_first) << 32) | uint64_t(uint32_t(obj.part));
  return uint64_t(uint32_t(obj.part));
}

uint8_t expert_host_tier(const WalkPlan& wp, int obj_id) {
  return (obj_id >= 0 && size_t(obj_id) < wp.host_pageable.size() && wp.host_pageable[size_t(obj_id)] != 0) ? 1u : 0u;
}

std::vector<int> compute_expert_slab_ranks(const ResourceManifest& m, const WalkPlan& wp,
                                           bool* out_strict_disjoint = nullptr) {
  constexpr int kFlatLayerLimit = 4096;
  struct FlatTierState {
    uint64_t prev_key = 0;
    uint64_t prev_expert_end = 0;
    int count = 0;
    bool unsorted = false;
  };
  std::vector<FlatTierState> flat_state;
  std::map<std::pair<int, uint8_t>, std::vector<int>> fallback_order;
  std::vector<int> slab_rank(m.objects.size(), -1);
  bool any_unsorted = false;
  bool strict_disjoint = true;

  for (const ResourceObject& obj : m.objects) {
    if (obj.kind == ObjectKind::expert_group && obj.owner.kind == OwnerKind::layer && obj.bytes > 0) {
      const uint8_t tier = expert_host_tier(wp, obj.id);
      if (obj.owner.index >= 0 && obj.owner.index < kFlatLayerLimit) {
        const size_t bidx = size_t(obj.owner.index) * 2u + size_t(tier);
        if (bidx >= flat_state.size()) flat_state.resize(bidx + 1);
        FlatTierState& st = flat_state[bidx];
        const uint64_t key = expert_sort_key(obj);
        if (st.count > 0 && key < st.prev_key) {
          st.unsorted = true;
          any_unsorted = true;
          strict_disjoint = false;
        }
        if (obj.expert_count == 0) {
          strict_disjoint = false;
        } else {
          if (st.count > 0 && uint64_t(obj.expert_first) < st.prev_expert_end) strict_disjoint = false;
          st.prev_expert_end = uint64_t(obj.expert_first) + uint64_t(obj.expert_count);
        }
        slab_rank[size_t(obj.id)] = st.count++;
        st.prev_key = key;
      } else {
        strict_disjoint = false;
        fallback_order[{obj.owner.index, tier}].push_back(obj.id);
      }
    }
  }

  auto before = [&](int a, int b) {
    return expert_sort_key(m.objects[size_t(a)]) < expert_sort_key(m.objects[size_t(b)]);
  };

  if (any_unsorted) {
    std::vector<std::vector<int>> unsorted_buckets(flat_state.size());
    for (size_t bidx = 0; bidx < flat_state.size(); ++bidx) {
      if (flat_state[bidx].unsorted) unsorted_buckets[bidx].reserve(size_t(flat_state[bidx].count));
    }
    for (const ResourceObject& obj : m.objects) {
      if (obj.kind == ObjectKind::expert_group && obj.owner.kind == OwnerKind::layer && obj.bytes > 0 &&
          obj.owner.index >= 0 && obj.owner.index < kFlatLayerLimit) {
        const size_t bidx = size_t(obj.owner.index) * 2u + size_t(expert_host_tier(wp, obj.id));
        if (flat_state[bidx].unsorted) unsorted_buckets[bidx].push_back(obj.id);
      }
    }
    for (size_t bidx = 0; bidx < unsorted_buckets.size(); ++bidx) {
      auto& oids = unsorted_buckets[bidx];
      if (oids.empty()) continue;
      std::sort(oids.begin(), oids.end(), before);
      for (size_t idx = 0; idx < oids.size(); ++idx) slab_rank[size_t(oids[idx])] = int(idx);
    }
  }

  for (auto& [tkey, oids] : fallback_order) {
    if (!std::is_sorted(oids.begin(), oids.end(), before)) std::sort(oids.begin(), oids.end(), before);
    for (size_t idx = 0; idx < oids.size(); ++idx) slab_rank[size_t(oids[idx])] = int(idx);
  }
  if (out_strict_disjoint) *out_strict_disjoint = strict_disjoint;
  return slab_rank;
}

using Interval = std::pair<uint64_t, uint64_t>;  // [begin, end) bytes
constexpr size_t kMaxMergedLists = 16;

uint64_t lowest_free_aligned_offset(std::vector<Interval>& occupied, uint64_t size, uint64_t align) {
  if (size == 0 || occupied.empty()) return 0;
  std::sort(occupied.begin(), occupied.end());
  uint64_t candidate = 0;
  const uint64_t mask = align - 1;
  for (const auto& [occ_begin, occ_end] : occupied) {
    if (candidate + size <= occ_begin) return candidate;
    if (occ_end > candidate) candidate = (occ_end + mask) & ~mask;
  }
  return candidate;
}

uint64_t lowest_free_aligned_sorted(const Interval* occupied, size_t n, uint64_t size, uint64_t align) {
  if (size == 0 || n == 0) return 0;
  uint64_t candidate = 0;
  const uint64_t mask = align - 1;
  for (size_t i = 0; i < n; ++i) {
    if (candidate + size <= occupied[i].first) return candidate;
    if (occupied[i].second > candidate) candidate = (occupied[i].second + mask) & ~mask;
  }
  return candidate;
}

uint64_t lowest_free_aligned_two_sorted(const Interval* a, size_t na, const Interval* b, size_t nb, uint64_t size,
                                        uint64_t align) {
  if (size == 0) return 0;
  uint64_t candidate = 0;
  const uint64_t mask = align - 1;
  size_t i = 0, j = 0;
  while (i < na && j < nb) {
    const Interval& iv = (a[i].first <= b[j].first) ? a[i++] : b[j++];
    if (candidate + size <= iv.first) return candidate;
    if (iv.second > candidate) candidate = (iv.second + mask) & ~mask;
  }
  while (i < na) {
    const Interval& iv = a[i++];
    if (candidate + size <= iv.first) return candidate;
    if (iv.second > candidate) candidate = (iv.second + mask) & ~mask;
  }
  while (j < nb) {
    const Interval& iv = b[j++];
    if (candidate + size <= iv.first) return candidate;
    if (iv.second > candidate) candidate = (iv.second + mask) & ~mask;
  }
  return candidate;
}

uint64_t lowest_free_aligned_three_sorted(const Interval* a, size_t na, const Interval* b, size_t nb,
                                          const Interval* c, size_t nc, uint64_t size, uint64_t align) {
  if (size == 0) return 0;
  if (na == 0) return lowest_free_aligned_two_sorted(b, nb, c, nc, size, align);
  if (nb == 0) return lowest_free_aligned_two_sorted(a, na, c, nc, size, align);
  if (nc == 0) return lowest_free_aligned_two_sorted(a, na, b, nb, size, align);
  uint64_t candidate = 0;
  const uint64_t mask = align - 1;
  size_t i = 0, j = 0, k = 0;
  while (i < na || j < nb || k < nc) {
    const uint64_t fa = (i < na) ? a[i].first : UINT64_MAX;
    const uint64_t fb = (j < nb) ? b[j].first : UINT64_MAX;
    const uint64_t fc = (k < nc) ? c[k].first : UINT64_MAX;
    Interval iv;
    if (fa <= fb && fa <= fc) {
      iv = a[i++];
    } else if (fb <= fc) {
      iv = b[j++];
    } else {
      iv = c[k++];
    }
    if (candidate + size <= iv.first) return candidate;
    if (iv.second > candidate) candidate = (iv.second + mask) & ~mask;
  }
  return candidate;
}

uint64_t lowest_free_aligned_merged(const Interval* const* lists, const size_t* sizes, size_t* pos, size_t k,
                                    uint64_t size, uint64_t align) {
  if (size == 0) return 0;
  std::fill(pos, pos + k, size_t(0));
  uint64_t candidate = 0;
  const uint64_t mask = align - 1;
  for (;;) {
    size_t best = k;
    uint64_t best_first = UINT64_MAX;
    for (size_t l = 0; l < k; ++l) {
      if (pos[l] < sizes[l] && (best == k || lists[l][pos[l]].first < best_first)) {
        best = l;
        best_first = lists[l][pos[l]].first;
      }
    }
    if (best == k) return candidate;
    const Interval& iv = lists[best][pos[best]++];
    if (candidate + size <= iv.first) return candidate;
    if (iv.second > candidate) candidate = (iv.second + mask) & ~mask;
  }
}

struct SmallIntervals {
  static constexpr size_t kInlineCap = 4;
  Interval inline_buf[kInlineCap];
  uint32_t inline_size = 0;
  std::vector<Interval> heap_buf;

  bool using_heap() const { return !heap_buf.empty(); }
  size_t size() const { return using_heap() ? heap_buf.size() : size_t(inline_size); }
  const Interval* data() const { return using_heap() ? heap_buf.data() : inline_buf; }
  void clear() {
    inline_size = 0;
    heap_buf.clear();
  }

  void spill_to_heap() {
    heap_buf.assign(inline_buf, inline_buf + inline_size);
    inline_size = 0;
  }

  void insert_merged(uint64_t lo, uint64_t hi) {
    if (lo >= hi) return;
    if (!using_heap()) {
      if (inline_size == 0) {
        inline_buf[0] = {lo, hi};
        inline_size = 1;
        return;
      }
      if (lo >= inline_buf[inline_size - 1].second) {
        if (lo == inline_buf[inline_size - 1].second) {
          inline_buf[inline_size - 1].second = hi;
          return;
        }
        if (inline_size < kInlineCap) {
          inline_buf[inline_size++] = {lo, hi};
          return;
        }
        spill_to_heap();
        heap_buf.push_back({lo, hi});
        return;
      }
      size_t i = 0;
      while (inline_buf[i].second < lo) ++i;
      if (hi < inline_buf[i].first) {
        if (inline_size < kInlineCap) {
          for (size_t k = inline_size; k > i; --k) inline_buf[k] = inline_buf[k - 1];
          inline_buf[i] = {lo, hi};
          ++inline_size;
          return;
        }
        spill_to_heap();
        heap_buf.insert(heap_buf.begin() + ptrdiff_t(i), {lo, hi});
        return;
      }
      const uint64_t new_lo = std::min(lo, inline_buf[i].first);
      uint64_t new_hi = std::max(hi, inline_buf[i].second);
      size_t j = i + 1;
      while (j < inline_size && inline_buf[j].first <= new_hi) {
        new_hi = std::max(new_hi, inline_buf[j].second);
        ++j;
      }
      inline_buf[i] = {new_lo, new_hi};
      if (j > i + 1) {
        const size_t shift = j - (i + 1);
        for (size_t k = j; k < inline_size; ++k) inline_buf[k - shift] = inline_buf[k];
        inline_size -= uint32_t(shift);
      }
      return;
    }

    auto& v = heap_buf;
    if (lo >= v.back().second) {
      if (lo == v.back().second) {
        v.back().second = hi;
      } else {
        v.push_back({lo, hi});
      }
      return;
    }
    size_t i = 0;
    if (v.size() <= 16) {
      while (v[i].second < lo) ++i;
    } else {
      i = size_t(std::lower_bound(v.begin(), v.end(), lo,
                                  [](const Interval& iv, uint64_t val) { return iv.second < val; }) -
                 v.begin());
    }
    if (hi < v[i].first) {
      v.insert(v.begin() + ptrdiff_t(i), {lo, hi});
      return;
    }
    const uint64_t new_lo = std::min(lo, v[i].first);
    uint64_t new_hi = std::max(hi, v[i].second);
    size_t j = i + 1;
    while (j < v.size() && v[j].first <= new_hi) {
      new_hi = std::max(new_hi, v[j].second);
      ++j;
    }
    v[i] = {new_lo, new_hi};
    if (j > i + 1) v.erase(v.begin() + ptrdiff_t(i + 1), v.begin() + ptrdiff_t(j));
  }
};

void merge_intervals(std::vector<Interval>& v) {
  std::sort(v.begin(), v.end());
  size_t kept = 0;
  for (const Interval& iv : v) {
    if (kept > 0 && iv.first <= v[kept - 1].second) {
      v[kept - 1].second = std::max(v[kept - 1].second, iv.second);
    } else {
      v[kept++] = iv;
    }
  }
  v.resize(kept);
}

bool kind_in_mask(ObjectKind k, uint32_t mask) {
  const uint32_t bit = uint32_t(k);
  return bit < 32u && (mask & (1u << bit)) != 0u;
}

bool keep_in_arena(Keep k, bool include_lent) {
  return k == Keep::streamed || (include_lent && k == Keep::lent);
}

void count_legacy_vmm_granules(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk, uint64_t gran,
                               uint32_t object_kind_mask, uint64_t* out_mapped, uint64_t* out_unmapped) {
  *out_mapped = 0;
  *out_unmapped = 0;
  if (gran == 0) return;
  std::vector<std::vector<uint32_t>> refs(m.objects.size());

  auto acquire = [&](const Piece& p) {
    if (p.bytes == 0 || p.object < 0 || size_t(p.object) >= wp.keep.size() ||
        wp.keep[size_t(p.object)] != Keep::streamed || !kind_in_mask(m.objects[size_t(p.object)].kind, object_kind_mask))
      return;
    auto& r = refs[size_t(p.object)];
    const uint64_t g0 = p.offset / gran;
    const uint64_t g1 = (p.offset + p.bytes + gran - 1) / gran;
    if (r.size() < g1) r.resize(size_t(g1), 0);
    for (uint64_t g = g0; g < g1; ++g) {
      if (r[size_t(g)]++ == 0) ++(*out_mapped);
    }
  };
  auto release = [&](const Piece& p) {
    if (p.bytes == 0 || p.object < 0 || size_t(p.object) >= wp.keep.size() ||
        wp.keep[size_t(p.object)] != Keep::streamed || !kind_in_mask(m.objects[size_t(p.object)].kind, object_kind_mask))
      return;
    auto& r = refs[size_t(p.object)];
    const uint64_t g0 = p.offset / gran;
    const uint64_t g1 = (p.offset + p.bytes + gran - 1) / gran;
    for (uint64_t g = g0; g < g1 && g < r.size(); ++g) {
      if (r[size_t(g)] > 0 && --r[size_t(g)] == 0) ++(*out_unmapped);
    }
  };

  for (const Piece& p : walk.pull_before_first) acquire(p);
  for (const StepWalk& sw : walk.steps) {
    for (const Piece& p : sw.allocate) acquire(p);
    for (const Piece& p : sw.pull_for_next) acquire(p);
    for (const Piece& p : sw.release) release(p);
  }
}

// The search and final binding must use the same lifetime order and offsets.
// Size-only probes skip materializing copy lists, never the packing constraints.
StreamArenaPlan pack_stream_arena(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk,
                                  const StreamArenaOptions& options, bool emit) {
  if (!walk.valid) return fail_plan(std::string("walk is invalid: ") + (walk.error ? walk.error : "unknown"));
  if (wp.keep.size() != m.objects.size()) return fail_plan("WalkPlan::keep size does not match manifest objects");
  if (walk.steps.size() != m.steps.size()) return fail_plan("WalkResult::steps size does not match manifest steps");
  if (!is_power_of_two(options.alignment_bytes)) return fail_plan("alignment_bytes must be a positive power of two");

  StreamArenaPlan plan;
  plan.alignment_bytes = options.alignment_bytes;
  plan.strategy = options.strategy;
  plan.object_kind_mask = options.object_kind_mask;
  const bool pack_workspace = options.include_workspace && ((options.object_kind_mask & kWorkspaceClassBit) != 0u);
  plan.include_workspace = pack_workspace;
  plan.include_lent = options.include_lent;
  const uint64_t carried_prefix = align_up(options.carried_prefill_bytes, options.alignment_bytes);
  plan.carried_prefill_bytes = carried_prefix;
  plan.peak_transient_bytes = carried_prefix;
  const int n_steps = int(walk.steps.size());
  if (emit) {
    plan.step_pull_copies.resize(size_t(n_steps));
    plan.step_workspace_offsets.assign(size_t(n_steps), ~uint64_t(0));
  }

  if (emit && options.compute_legacy_vmm) {
    count_legacy_vmm_granules(m, wp, walk, options.legacy_vmm_granule_bytes, options.object_kind_mask,
                              &plan.legacy_vmm_mapped_granules, &plan.legacy_vmm_unmapped_granules);
  }

  size_t est_lifetimes = walk.pull_before_first.size();
  for (const StepWalk& sw : walk.steps) est_lifetimes += sw.allocate.size() + sw.pull_for_next.size();
  plan.lifetimes.reserve(est_lifetimes);

  const bool track_wb = options.optimize_wb_overlap;
  std::vector<uint8_t> lifetime_has_wb;
  if (track_wb) lifetime_has_wb.reserve(est_lifetimes);

  PieceFifo open(m);
  auto open_piece = [&](const Piece& p, int acquire_step, bool from_pull) -> bool {
    if (p.object < 0 || size_t(p.object) >= m.objects.size()) return false;
    if (!keep_in_arena(wp.keep[size_t(p.object)], options.include_lent)) return true;  // resident / host_read / unarena'd lent skip arena
    if (!kind_in_mask(m.objects[size_t(p.object)].kind, options.object_kind_mask)) return true;
    if (p.bytes == 0) return true;
    StreamLifetime lt;
    lt.id = int(plan.lifetimes.size());
    lt.object = p.object;
    lt.slice = p.slice;
    lt.piece_offset = p.offset;
    lt.bytes = p.bytes;
    lt.acquire_step = acquire_step;
    lt.first_live_step = std::max(acquire_step, 0);
    lt.release_step = -1;
    lt.from_pull = from_pull;
    plan.lifetimes.push_back(lt);
    if (track_wb) lifetime_has_wb.push_back(0);
    if (from_pull) ++plan.raw_pull_pieces;
    open.push(p, lt.id);
    return true;
  };

  for (const Piece& p : walk.pull_before_first) {
    if (!open_piece(p, -1, true)) return fail_plan("pull_before_first references invalid object id");
  }
  for (int s = 0; s < n_steps; ++s) {
    const StepWalk& sw = walk.steps[size_t(s)];
    for (const Piece& p : sw.allocate) {
      if (!open_piece(p, s, false)) return fail_plan("step allocate references invalid object id");
    }
    for (const Piece& p : sw.pull_for_next) {
      if (!open_piece(p, s, true)) return fail_plan("step pull_for_next references invalid object id");
    }
    const bool check_wb = track_wb && !sw.write_back.empty();
    for (const Piece& p : sw.release) {
      if (p.object < 0 || size_t(p.object) >= m.objects.size()) return fail_plan("step release references invalid id");
      if (!keep_in_arena(wp.keep[size_t(p.object)], options.include_lent) ||
          !kind_in_mask(m.objects[size_t(p.object)].kind, options.object_kind_mask) || p.bytes == 0)
        continue;
      const int lid = open.pop(p);
      if (lid < 0)
        return fail_plan("release without matching open streamed lifetime on object " + m.objects[size_t(p.object)].name);
      auto& lt = plan.lifetimes[size_t(lid)];
      lt.release_step = s;
      if (check_wb) {
        for (const Piece& wb : sw.write_back) {
          if (wb.bytes > 0 && wb.object == lt.object && wb.slice == lt.slice &&
              wb.offset < lt.piece_offset + lt.bytes && lt.piece_offset < wb.offset + wb.bytes) {
            lifetime_has_wb[size_t(lid)] = 1;
            break;
          }
        }
      }
    }
  }
  if (!open.empty()) {
    for (const auto& lt : plan.lifetimes)
      if (lt.release_step < 0)
        return fail_plan("unreleased streamed lifetime at end of walk on object " + m.objects[size_t(lt.object)].name);
  }

  uint64_t pack_lower_bound = 0;  // max_s(live lifetime bytes + workspace_in_arena); unpadded lower bound on max_end
  if (n_steps > 0) {
    std::vector<int64_t> step_diff(size_t(n_steps) + 1, 0);
    for (const StreamLifetime& lt : plan.lifetimes) {
      const int s0 = std::max(0, lt.first_live_step);
      const int s1 = std::min(n_steps - 1, lt.release_step);
      if (s0 <= s1) {
        step_diff[size_t(s0)] += int64_t(lt.bytes);
        step_diff[size_t(s1 + 1)] -= int64_t(lt.bytes);
      }
    }
    int64_t cur_st = 0;
    for (int s = 0; s < n_steps; ++s) {
      cur_st += step_diff[size_t(s)];
      const uint64_t raw_st = uint64_t(std::max<int64_t>(cur_st, 0));
      const uint64_t ws_b = pack_workspace ? walk.steps[size_t(s)].workspace_bytes : 0;
      pack_lower_bound = std::max(pack_lower_bound, raw_st + ws_b);
      const uint64_t padding = options.object_kind_mask == ~0u ? walk.steps[size_t(s)].streamed_padding_bytes : 0;
      const uint64_t st_b = raw_st + padding;
      if (st_b > plan.peak_streamed_bytes || plan.peak_streamed_step < 0) {
        plan.peak_streamed_bytes = st_b;
        plan.peak_streamed_step = s;
      }
      const uint64_t tr_b = carried_prefix + st_b + ws_b;
      if (tr_b > plan.peak_transient_bytes || plan.peak_transient_step < 0) {
        plan.peak_transient_bytes = tr_b;
        plan.peak_transient_step = s;
      }
    }
  }

  std::vector<AllocationBlock> blocks;
  struct ExpertEntry {
    int acquire_step;
    int release_step;
    int phys_layer;
    int slab_rank;
    int lid;
    uint8_t host_tier;
  };
  struct SameRunEntry {
    int object;
    int slice;
    int release_step;
    uint64_t piece_offset;
    int lid;
  };
  std::vector<ExpertEntry> expert_entries;
  std::vector<SameRunEntry> same_run_entries;
  std::vector<int> slab_rank;
  bool strict_disjoint_experts = false;
  if (!plan.lifetimes.empty()) {
    if (options.coalesce_adjacent_experts) {
      expert_entries.reserve(plan.lifetimes.size());
    } else {
      same_run_entries.reserve(plan.lifetimes.size());
    }
    for (const StreamLifetime& lt : plan.lifetimes) {
      const ResourceObject& obj = m.objects[size_t(lt.object)];
      if (options.coalesce_adjacent_experts && is_coalescable_expert(obj, lt)) {
        if (slab_rank.empty()) slab_rank = compute_expert_slab_ranks(m, wp, &strict_disjoint_experts);
        expert_entries.push_back({lt.acquire_step, lt.release_step, obj.owner.index, slab_rank[size_t(lt.object)],
                                  lt.id, expert_host_tier(wp, lt.object)});
      } else {
        same_run_entries.push_back({lt.object, lt.slice, lt.release_step, lt.piece_offset, lt.id});
      }
    }
  }

  if (!expert_entries.empty()) {
    blocks.reserve(expert_entries.size() * 5 / 8 + same_run_entries.size() + (pack_workspace ? size_t(n_steps) : 0));
    auto expert_before = [](const ExpertEntry& a, const ExpertEntry& b) {
      if (a.acquire_step != b.acquire_step) return a.acquire_step < b.acquire_step;
      if (a.release_step != b.release_step) return a.release_step < b.release_step;
      if (a.phys_layer != b.phys_layer) return a.phys_layer < b.phys_layer;
      if (a.host_tier != b.host_tier) return a.host_tier < b.host_tier;
      if (a.slab_rank != b.slab_rank) return a.slab_rank < b.slab_rank;
      return a.lid < b.lid;
    };
    if (!std::is_sorted(expert_entries.begin(), expert_entries.end(), expert_before)) {
      std::sort(expert_entries.begin(), expert_entries.end(), expert_before);
    }
    size_t i = 0;
    while (i < expert_entries.size()) {
      const ExpertEntry& first_e = expert_entries[i];
      const StreamLifetime& first_lt = plan.lifetimes[size_t(first_e.lid)];
      AllocationBlock blk;
      blk.block_id = int(blocks.size());
      blk.acquire_step = first_lt.acquire_step;
      blk.first_live_step = first_lt.first_live_step;
      blk.release_step = first_lt.release_step;
      blk.from_pull = true;
      blk.total_bytes = first_lt.bytes;
      size_t j = i + 1;
      while (j < expert_entries.size()) {
        const ExpertEntry& prev_e = expert_entries[j - 1];
        const ExpertEntry& next_e = expert_entries[j];
        if (next_e.acquire_step != first_e.acquire_step || next_e.release_step != first_e.release_step ||
            next_e.phys_layer != first_e.phys_layer || next_e.host_tier != first_e.host_tier) {
          break;
        }
        const bool slab_adjacent = (prev_e.slab_rank >= 0 && next_e.slab_rank == prev_e.slab_rank + 1);
        if (!slab_adjacent) {
          if (strict_disjoint_experts && prev_e.slab_rank >= 0 && next_e.slab_rank >= 0) break;
          const int prev_oid = plan.lifetimes[size_t(prev_e.lid)].object;
          const int next_oid = plan.lifetimes[size_t(next_e.lid)].object;
          if (!are_experts_adjacent(m.objects[size_t(prev_oid)], m.objects[size_t(next_oid)])) break;
        }
        blk.total_bytes += plan.lifetimes[size_t(next_e.lid)].bytes;
        ++j;
      }
      if (emit) {
        blk.lifetime_ids.reserve(j - i);
        for (size_t k = i; k < j; ++k) blk.lifetime_ids.push_back(expert_entries[k].lid);
      }
      blocks.push_back(std::move(blk));
      i = j;
    }
  }

  if (!same_run_entries.empty()) {
    auto run_before = [](const SameRunEntry& a, const SameRunEntry& b) {
      if (a.object != b.object) return a.object < b.object;
      if (a.slice != b.slice) return a.slice < b.slice;
      if (a.release_step != b.release_step) return a.release_step < b.release_step;
      if (a.piece_offset != b.piece_offset) return a.piece_offset < b.piece_offset;
      return a.lid < b.lid;
    };
    if (!std::is_sorted(same_run_entries.begin(), same_run_entries.end(), run_before)) {
      std::sort(same_run_entries.begin(), same_run_entries.end(), run_before);
    }
    size_t i = 0;
    while (i < same_run_entries.size()) {
      const SameRunEntry& first_e = same_run_entries[i];
      const StreamLifetime& first_lt = plan.lifetimes[size_t(first_e.lid)];
      AllocationBlock blk;
      blk.block_id = int(blocks.size());
      blk.acquire_step = first_lt.acquire_step;
      blk.first_live_step = first_lt.first_live_step;
      blk.release_step = first_lt.release_step;
      blk.from_pull = first_lt.from_pull;
      blk.has_write_back = track_wb && (lifetime_has_wb[size_t(first_e.lid)] != 0);
      blk.total_bytes = first_lt.bytes;
      uint64_t cur_end = first_lt.piece_offset + first_lt.bytes;
      size_t j = i + 1;
      while (j < same_run_entries.size()) {
        const SameRunEntry& next_e = same_run_entries[j];
        if (next_e.object != first_e.object || next_e.slice != first_e.slice ||
            next_e.release_step != first_e.release_step) {
          break;
        }
        const StreamLifetime& next_lt = plan.lifetimes[size_t(next_e.lid)];
        if (next_lt.piece_offset < cur_end) break;
        if (next_lt.piece_offset > cur_end) blk.sparse = true;
        blk.total_bytes = next_lt.piece_offset - first_lt.piece_offset + next_lt.bytes;
        blk.acquire_step = std::min(blk.acquire_step, next_lt.acquire_step);
        blk.first_live_step = std::min(blk.first_live_step, next_lt.first_live_step);
        blk.from_pull = blk.from_pull && next_lt.from_pull;
        if (track_wb) blk.has_write_back = blk.has_write_back || (lifetime_has_wb[size_t(next_e.lid)] != 0);
        cur_end = next_lt.piece_offset + next_lt.bytes;
        ++j;
      }
      if (emit) {
        blk.lifetime_ids.reserve(j - i);
        for (size_t k = i; k < j; ++k) blk.lifetime_ids.push_back(same_run_entries[k].lid);
      }
      blocks.push_back(std::move(blk));
      i = j;
    }
  }

  if (pack_workspace) {
    for (int s = 0; s < n_steps; ++s) {
      const uint64_t ws_b = walk.steps[size_t(s)].workspace_bytes;
      if (ws_b == 0) continue;
      AllocationBlock blk;
      blk.block_id = int(blocks.size());
      blk.acquire_step = s;
      blk.first_live_step = s;
      blk.release_step = s;
      blk.from_pull = false;
      blk.workspace_step = s;
      blk.total_bytes = ws_b;
      blocks.push_back(std::move(blk));
    }
  }

  const uint64_t align = options.alignment_bytes;
  uint64_t max_end = 0;

  if (options.strategy == StreamArenaStrategy::step_order_first_fit) {
    std::vector<std::vector<int>> blocks_at_acquire(size_t(n_steps + 1));
    for (const AllocationBlock& b : blocks) {
      blocks_at_acquire[size_t(b.acquire_step + 1)].push_back(b.block_id);
    }
    std::vector<int> active;
    std::vector<std::pair<uint64_t, uint64_t>> occupied;

    for (int acq_idx = 0; acq_idx <= n_steps; ++acq_idx) {
      auto& b_ids = blocks_at_acquire[size_t(acq_idx)];
      if (b_ids.empty()) continue;
      const int acq = acq_idx - 1;
      const int live_start = std::max(acq, 0);
      active.erase(std::remove_if(active.begin(), active.end(),
                                  [&](int bid) { return blocks[size_t(bid)].release_step < live_start; }),
                   active.end());
      std::sort(b_ids.begin(), b_ids.end(), [&](int a, int b) {
        const auto& ba = blocks[size_t(a)];
        const auto& bb = blocks[size_t(b)];
        if (ba.total_bytes != bb.total_bytes) return ba.total_bytes > bb.total_bytes;
        if (ba.release_step != bb.release_step) return ba.release_step > bb.release_step;
        return ba.block_id < bb.block_id;
      });
      for (int bid : b_ids) {
        AllocationBlock& blk = blocks[size_t(bid)];
        occupied.clear();
        occupied.reserve(active.size());
        for (int aid : active) {
          const AllocationBlock& other = blocks[size_t(aid)];
          occupied.push_back({other.arena_offset, other.arena_offset + other.total_bytes});
        }
        blk.arena_offset = lowest_free_aligned_offset(occupied, blk.total_bytes, align);
        max_end = std::max(max_end, blk.arena_offset + blk.total_bytes);
        active.push_back(bid);
      }
    }
  } else {
    struct PackItem {
      uint64_t total_bytes = 0;
      int first_live_step = 0;
      int release_step = 0;
      int block_id = 0;
      uint8_t has_write_back = 0;
    };
    struct SortKey {
      uint64_t k0 = 0;
      uint64_t k1 = 0;
    };
    struct PlacedSpan {
      int first_live_step = 0;
      int release_step = 0;
      Interval bytes;
    };
    struct PackScratch {
      std::vector<uint8_t> is_pinned;
      std::vector<PackItem> order;
      std::vector<SortKey> compact_order;
      std::vector<SortKey> compact_tmp;
      std::vector<uint32_t> bucket_counts;
      std::vector<uint32_t> bucket_pos;
      std::vector<SmallIntervals> step_occ;
      std::vector<PlacedSpan> long_placed;
      std::vector<std::vector<int>> starts_at_step;
      std::vector<std::vector<int>> wb_releases_at_step;
      std::vector<std::vector<Interval>> first_live_at;
      std::vector<std::vector<Interval>> pinned_unions;
      std::vector<int> pinned_union_at;
      std::vector<Interval> occupied;
      std::vector<Interval> occupied_wb;
      std::vector<Interval> long_occ;
    };
    PackScratch scratch;

    auto pack_order = [&](const std::vector<AllocationBlock>& pack_blocks,
                          const std::vector<std::pair<int, uint64_t>>& pinned, int pack_mode,
                          bool avoid_wb_overlap, uint64_t cap_end, std::vector<uint64_t>* out_offsets,
                          size_t* out_wb_overlaps) -> uint64_t {
      const size_t n_blocks = pack_blocks.size();
      const size_t n_unpinned = n_blocks - pinned.size();
      const size_t n_steps_u = size_t(std::max(n_steps, 0));

      if (out_offsets) out_offsets->assign(n_blocks, 0);
      const bool capped = cap_end > 0;
      constexpr int kShortSpanMax = 64;
      constexpr size_t kMergedLists = kMaxMergedLists;
      auto& step_occ = scratch.step_occ;
      step_occ.resize(n_steps_u);
      for (auto& so : step_occ) so.clear();
      auto& long_placed = scratch.long_placed;
      long_placed.clear();
      const bool track_starts = (avoid_wb_overlap || out_wb_overlaps) && n_steps > 0;
      auto& starts_at_step = scratch.starts_at_step;
      auto& wb_releases_at_step = scratch.wb_releases_at_step;
      if (track_starts) {
        starts_at_step.resize(n_steps_u);
        for (auto& v : starts_at_step) v.clear();
        if (avoid_wb_overlap) {
          wb_releases_at_step.resize(n_steps_u);
          for (auto& v : wb_releases_at_step) v.clear();
        }
      }
      uint64_t end_max = 0;
      auto& pinned_unions = scratch.pinned_unions;
      auto& pinned_union_at = scratch.pinned_union_at;
      pinned_unions.clear();
      pinned_union_at.clear();
      if (!pinned.empty()) {
        auto& first_live_at = scratch.first_live_at;
        first_live_at.resize(n_steps_u);
        for (auto& v : first_live_at) v.clear();
        for (const auto& [bid, fixed_off] : pinned) {
          const AllocationBlock& blk = pack_blocks[size_t(bid)];
          if (out_offsets) (*out_offsets)[size_t(bid)] = fixed_off;
          end_max = std::max(end_max, fixed_off + blk.total_bytes);
          if (capped && end_max > cap_end) return end_max;
          first_live_at[size_t(blk.first_live_step)].push_back({fixed_off, fixed_off + blk.total_bytes});
          if (track_starts) starts_at_step[size_t(blk.first_live_step)].push_back(bid);
        }
        pinned_union_at.assign(n_steps_u, -1);
        for (int s = 0; s < n_steps; ++s) {
          const std::vector<Interval>& fresh = first_live_at[size_t(s)];
          if (!fresh.empty()) {
            std::vector<Interval> merged = pinned_unions.empty() ? std::vector<Interval>{} : pinned_unions.back();
            merged.insert(merged.end(), fresh.begin(), fresh.end());
            merge_intervals(merged);
            pinned_unions.push_back(std::move(merged));
          }
          pinned_union_at[size_t(s)] = int(pinned_unions.size()) - 1;
        }
      }

      if (!pinned.empty()) {
        scratch.is_pinned.assign(n_blocks, 0);
        for (const auto& [pid, _] : pinned) scratch.is_pinned[size_t(pid)] = 1;
      }

      auto& occupied = scratch.occupied;
      auto& occupied_wb = scratch.occupied_wb;
      auto place_block = [&](int bid, int L, int R, uint64_t bytes, bool has_wb_block) -> bool {
        const std::vector<Interval>* pin =
            (!pinned_union_at.empty() && pinned_union_at[size_t(R)] >= 0)
                ? &pinned_unions[size_t(pinned_union_at[size_t(R)])]
                : nullptr;
        const bool has_wb_next =
            avoid_wb_overlap && has_wb_block && R + 1 < n_steps && !starts_at_step[size_t(R + 1)].empty();
        const bool has_wb_prev = avoid_wb_overlap && L > 0 && !wb_releases_at_step[size_t(L - 1)].empty();
        const bool has_wb = has_wb_next || has_wb_prev;

        uint64_t off = 0;
        if (!has_wb && (!long_placed.empty() || R - L > 1) && size_t(R - L) + 3 <= kMergedLists) {
          auto& long_occ = scratch.long_occ;
          long_occ.clear();
          for (const PlacedSpan& other : long_placed) {
            if (other.first_live_step <= R && L <= other.release_step) long_occ.push_back(other.bytes);
          }
          const Interval* lists[kMergedLists];
          size_t sizes[kMergedLists];
          size_t pos[kMergedLists];
          size_t k = 0;
          if (pin) {
            lists[k] = pin->data();
            sizes[k++] = pin->size();
          }
          if (!long_occ.empty()) {
            lists[k] = long_occ.data();
            sizes[k++] = long_occ.size();
          }
          for (int st = L; st <= R; ++st) {
            const auto& so = step_occ[size_t(st)];
            if (so.size() == 0) continue;
            lists[k] = so.data();
            sizes[k++] = so.size();
          }
          off = lowest_free_aligned_merged(lists, sizes, pos, k, bytes, align);
        } else if (!has_wb && long_placed.empty() && R - L <= 1) {
          const auto& soL = step_occ[size_t(L)];
          if (L == R) {
            off = pin ? lowest_free_aligned_two_sorted(pin->data(), pin->size(), soL.data(), soL.size(), bytes, align)
                      : lowest_free_aligned_sorted(soL.data(), soL.size(), bytes, align);
          } else {
            const auto& soR = step_occ[size_t(R)];
            off = pin ? lowest_free_aligned_three_sorted(pin->data(), pin->size(), soL.data(), soL.size(), soR.data(),
                                                         soR.size(), bytes, align)
                      : lowest_free_aligned_two_sorted(soL.data(), soL.size(), soR.data(), soR.size(), bytes, align);
          }
        } else {
          occupied.clear();
          if (pin) occupied.assign(pin->begin(), pin->end());
          for (const PlacedSpan& other : long_placed) {
            if (other.first_live_step <= R && L <= other.release_step) {
              occupied.push_back(other.bytes);
            }
          }
          for (int s = L; s <= R; ++s) {
            const auto& so = step_occ[size_t(s)];
            occupied.insert(occupied.end(), so.data(), so.data() + so.size());
          }
          if (has_wb) {
            occupied_wb = occupied;
            auto add_wb = [&](int pid) {
              const uint64_t poff = (*out_offsets)[size_t(pid)];
              occupied_wb.push_back({poff, poff + pack_blocks[size_t(pid)].total_bytes});
            };
            if (has_wb_next) {
              for (int pid : starts_at_step[size_t(R + 1)]) add_wb(pid);
            }
            if (has_wb_prev) {
              for (int pid : wb_releases_at_step[size_t(L - 1)]) add_wb(pid);
            }
            const uint64_t cand = lowest_free_aligned_offset(occupied_wb, bytes, align);
            if (cand + bytes <= cap_end) {
              off = cand;
            } else {
              off = lowest_free_aligned_offset(occupied, bytes, align);
            }
          } else {
            off = lowest_free_aligned_offset(occupied, bytes, align);
          }
        }
        if (out_offsets) (*out_offsets)[size_t(bid)] = off;
        end_max = std::max(end_max, off + bytes);
        if (capped && end_max > cap_end) return false;
        if (bytes > 0) {
          const uint64_t hi = off + bytes;
          if (R - L <= kShortSpanMax) {
            for (int s = L; s <= R; ++s) step_occ[size_t(s)].insert_merged(off, hi);
          } else {
            const auto at = std::upper_bound(long_placed.begin(), long_placed.end(), off,
                                             [](uint64_t v, const PlacedSpan& p) { return v < p.bytes.first; });
            long_placed.insert(at, PlacedSpan{L, R, {off, hi}});
          }
        }
        if (track_starts) {
          starts_at_step[size_t(L)].push_back(bid);
          if (avoid_wb_overlap && has_wb_block) wb_releases_at_step[size_t(R)].push_back(bid);
        }
        return true;
      };

      constexpr uint32_t kStepMask = 0x7FFFFu;    // 19 bits (up to 524,287 steps)
      constexpr uint32_t kBlockMask = 0x1FFFFFFu; // 25 bits (up to 33,554,431 blocks)
      const bool can_compact = (n_steps <= int(kStepMask) + 1) && (n_blocks <= size_t(kBlockMask) + 1);
      auto sort_key_lt = [](const SortKey& a, const SortKey& b) {
        return a.k0 != b.k0 ? a.k0 < b.k0 : a.k1 < b.k1;
      };

      if (can_compact && pack_mode == 0) {
        auto& keys = scratch.compact_order;
        keys.clear();
        keys.reserve(n_unpinned);
        const bool has_pin = !pinned.empty();
        uint64_t first_k0 = 0;
        uint64_t diff_k0 = 0;
        for (size_t i = 0; i < n_blocks; ++i) {
          if (has_pin && scratch.is_pinned[i]) continue;
          const AllocationBlock& b = pack_blocks[i];
          const uint32_t dur = uint32_t(b.release_step - b.first_live_step);
          const uint64_t k0 = ~b.total_bytes;
          const uint64_t k1 = (uint64_t(kStepMask - dur) << 45) | (uint64_t(uint32_t(b.first_live_step)) << 26) |
                              (uint64_t(uint32_t(b.block_id)) << 1) | uint64_t(b.has_write_back ? 1u : 0u);
          if (keys.empty()) first_k0 = k0;
          diff_k0 |= (k0 ^ first_k0);
          keys.push_back({k0, k1});
        }
        const size_t n = keys.size();
        SortKey* sorted_ptr = keys.data();
        if (n < 256) {
          std::sort(keys.begin(), keys.end(), sort_key_lt);
        } else {
          scratch.compact_tmp.resize(n);
          SortKey* dst = scratch.compact_tmp.data();
          for (int shift = 0; shift < 64; shift += 8) {
            if (((diff_k0 >> shift) & 0xFFu) == 0u) continue;
            uint32_t cnt[256] = {};
            for (size_t i = 0; i < n; ++i) ++cnt[(sorted_ptr[i].k0 >> shift) & 0xFFu];
            uint32_t sum = 0;
            for (int b = 0; b < 256; ++b) {
              const uint32_t c = cnt[b];
              cnt[b] = sum;
              sum += c;
            }
            for (size_t i = 0; i < n; ++i) dst[cnt[(sorted_ptr[i].k0 >> shift) & 0xFFu]++] = sorted_ptr[i];
            std::swap(sorted_ptr, dst);
          }
          size_t i = 0;
          while (i < n) {
            const uint64_t k0 = sorted_ptr[i].k0;
            size_t j = i + 1;
            bool sorted_k1 = true;
            while (j < n && sorted_ptr[j].k0 == k0) {
              if (sorted_ptr[j].k1 < sorted_ptr[j - 1].k1) sorted_k1 = false;
              ++j;
            }
            if (!sorted_k1) {
              std::sort(sorted_ptr + i, sorted_ptr + j,
                        [](const SortKey& a, const SortKey& b) { return a.k1 < b.k1; });
            }
            i = j;
          }
        }
        for (size_t i = 0; i < n; ++i) {
          const SortKey& sk = sorted_ptr[i];
          const uint64_t bytes = ~sk.k0;
          const int dur = int(kStepMask - uint32_t(sk.k1 >> 45));
          const int L = int((sk.k1 >> 26) & kStepMask);
          const int bid = int((sk.k1 >> 1) & kBlockMask);
          if (!place_block(bid, L, L + dur, bytes, (sk.k1 & 1u) != 0u)) return end_max;
        }
      } else if (can_compact && pack_mode == 2 && n_steps > 0) {
        auto& counts = scratch.bucket_counts;
        auto& pos = scratch.bucket_pos;
        counts.assign(n_steps_u, 0);
        const bool has_pin = !pinned.empty();
        for (size_t i = 0; i < n_blocks; ++i) {
          if (has_pin && scratch.is_pinned[i]) continue;
          ++counts[size_t(pack_blocks[i].release_step)];
        }
        pos.resize(n_steps_u);
        uint32_t total = 0;
        for (int s = n_steps - 1; s >= 0; --s) {
          pos[size_t(s)] = total;
          total += counts[size_t(s)];
        }
        auto& keys = scratch.compact_order;
        keys.resize(total);
        for (size_t i = 0; i < n_blocks; ++i) {
          if (has_pin && scratch.is_pinned[i]) continue;
          const AllocationBlock& b = pack_blocks[i];
          const uint64_t k0 = ~b.total_bytes;
          const uint64_t k1 = (uint64_t(uint32_t(b.first_live_step)) << 26) |
                              (uint64_t(uint32_t(b.block_id)) << 1) | uint64_t(b.has_write_back ? 1u : 0u);
          keys[pos[size_t(b.release_step)]++] = {k0, k1};
        }
        uint32_t cursor = 0;
        for (int s = n_steps - 1; s >= 0; --s) {
          const uint32_t c = counts[size_t(s)];
          if (c == 0) continue;
          const uint32_t end = cursor + c;
          if (c > 1) std::sort(keys.begin() + ptrdiff_t(cursor), keys.begin() + ptrdiff_t(end), sort_key_lt);
          for (uint32_t idx = cursor; idx < end; ++idx) {
            const SortKey& sk = keys[idx];
            const uint64_t bytes = ~sk.k0;
            const int L = int((sk.k1 >> 26) & kStepMask);
            const int bid = int((sk.k1 >> 1) & kBlockMask);
            if (!place_block(bid, L, s, bytes, (sk.k1 & 1u) != 0u)) return end_max;
          }
          cursor = end;
        }
      } else {
        auto& order = scratch.order;
        order.clear();
        order.reserve(n_unpinned);
        const bool has_pin = !pinned.empty();
        for (size_t i = 0; i < n_blocks; ++i) {
          if (has_pin && scratch.is_pinned[i]) continue;
          const AllocationBlock& b = pack_blocks[i];
          order.push_back({b.total_bytes, b.first_live_step, b.release_step, b.block_id, uint8_t(b.has_write_back)});
        }
        if (pack_mode == 2) {
          std::sort(order.begin(), order.end(), [](const PackItem& ba, const PackItem& bb) {
            if (ba.release_step != bb.release_step) return ba.release_step > bb.release_step;
            if (ba.total_bytes != bb.total_bytes) return ba.total_bytes > bb.total_bytes;
            if (ba.first_live_step != bb.first_live_step) return ba.first_live_step < bb.first_live_step;
            return ba.block_id < bb.block_id;
          });
        } else if (pack_mode == 1) {
          std::sort(order.begin(), order.end(), [](const PackItem& ba, const PackItem& bb) {
            const int dur_a = ba.release_step - ba.first_live_step;
            const int dur_b = bb.release_step - bb.first_live_step;
            if (dur_a != dur_b) return dur_a > dur_b;
            if (ba.total_bytes != bb.total_bytes) return ba.total_bytes > bb.total_bytes;
            if (ba.first_live_step != bb.first_live_step) return ba.first_live_step < bb.first_live_step;
            return ba.block_id < bb.block_id;
          });
        } else {
          std::sort(order.begin(), order.end(), [](const PackItem& ba, const PackItem& bb) {
            if (ba.total_bytes != bb.total_bytes) return ba.total_bytes > bb.total_bytes;
            const int dur_a = ba.release_step - ba.first_live_step;
            const int dur_b = bb.release_step - bb.first_live_step;
            if (dur_a != dur_b) return dur_a > dur_b;
            if (ba.first_live_step != bb.first_live_step) return ba.first_live_step < bb.first_live_step;
            return ba.block_id < bb.block_id;
          });
        }
        for (const PackItem& item : order) {
          if (!place_block(item.block_id, item.first_live_step, item.release_step, item.total_bytes,
                           item.has_write_back != 0)) {
            return end_max;
          }
        }
      }
      if (out_wb_overlaps) {
        size_t ovs = 0;
        for (size_t i = 0; i < pack_blocks.size(); ++i) {
          if (!pack_blocks[i].has_write_back) continue;
          const int next_s = pack_blocks[i].release_step + 1;
          if (next_s < 0 || next_s >= n_steps) continue;
          const uint64_t a0 = (*out_offsets)[i];
          const uint64_t a1 = a0 + pack_blocks[i].total_bytes;
          for (int j : starts_at_step[size_t(next_s)]) {
            const uint64_t b0 = (*out_offsets)[size_t(j)];
            const uint64_t b1 = b0 + pack_blocks[size_t(j)].total_bytes;
            if (a0 < b1 && b0 < a1) ++ovs;
          }
        }
        *out_wb_overlaps = ovs;
      }
      return end_max;
    };

    const std::vector<std::pair<int, uint64_t>> no_pinned;
    std::vector<uint64_t> off_size, off_dur;
    size_t wb_ov_size = 0, wb_ov_dur = 0;
    size_t* wb_ptr_size = options.optimize_wb_overlap ? &wb_ov_size : nullptr;
    size_t* wb_ptr_dur = options.optimize_wb_overlap ? &wb_ov_dur : nullptr;
    const bool need_offsets = emit || options.optimize_wb_overlap;
    const uint64_t end_size = pack_order(blocks, no_pinned, /*pack_mode=*/0, /*avoid_wb_overlap=*/false, 0,
                                         need_offsets ? &off_size : nullptr, wb_ptr_size);
    if (!need_offsets && align_up(end_size, align) <= align_up(pack_lower_bound, align)) {
      plan.arena_bytes = carried_prefix + align_up(end_size, align);
      return plan;
    }
    uint64_t end_dur = end_size;
    if (end_size > pack_lower_bound) {
      const uint64_t dur_cap = end_size > 1 ? end_size - 1 : end_size;
      end_dur = pack_order(blocks, no_pinned, /*pack_mode=*/1, /*avoid_wb_overlap=*/false, dur_cap,
                           need_offsets ? &off_dur : nullptr, wb_ptr_dur);
    }
    const uint64_t cap_end = std::min(end_size, end_dur);
    if (!need_offsets) {
      plan.arena_bytes = carried_prefix + align_up(cap_end, align);
      return plan;
    }
    std::vector<uint64_t> best_off = (end_dur < end_size) ? std::move(off_dur) : std::move(off_size);
    size_t best_wb_ov = (end_dur < end_size) ? wb_ov_dur : wb_ov_size;
    max_end = cap_end;

    if (options.optimize_wb_overlap && best_wb_ov > 0) {
      for (int mode : {1, 0}) {
        std::vector<uint64_t> cand_off;
        size_t cand_ov = 0;
        const uint64_t cand_end =
            pack_order(blocks, no_pinned, mode, /*avoid_wb_overlap=*/true, cap_end, &cand_off, &cand_ov);
        if (cand_end <= cap_end && (cand_ov < best_wb_ov || (cand_ov == best_wb_ov && cand_end < max_end))) {
          best_off = std::move(cand_off);
          best_wb_ov = cand_ov;
          max_end = cand_end;
        }
      }
    }

    if (emit && options.decode_layout && options.decode_layout->valid && !options.decode_layout->slots.empty() &&
        n_steps > 0) {
      std::vector<int> last_rel(m.objects.size(), -1);
      for (const StreamLifetime& lt : plan.lifetimes) {
        if (lt.object >= 0 && size_t(lt.object) < last_rel.size()) {
          last_rel[size_t(lt.object)] = std::max(last_rel[size_t(lt.object)], lt.release_step);
        }
      }
      std::vector<const PoolSlotLayout*> dec_slot(m.objects.size(), nullptr);
      for (const PoolSlotLayout& s : options.decode_layout->slots) {
        if (s.object_id >= 0 && size_t(s.object_id) < dec_slot.size() && dec_slot[size_t(s.object_id)] == nullptr) {
          dec_slot[size_t(s.object_id)] = &s;
        }
      }

      struct PromCand {
        int lid = -1;
        int first_live_step = 0;
        uint64_t rel_offset = 0;  // relative to carried_prefix
      };
      std::vector<PromCand> cands;
      std::vector<uint8_t> block_has_cand(blocks.size(), 0);
      bool volume_bound_holds = true;
      for (size_t b = 0; b < blocks.size(); ++b) {
        const AllocationBlock& blk = blocks[b];
        if (blk.workspace_step >= 0 || blk.sparse || !blk.from_pull || blk.lifetime_ids.empty()) continue;
        const size_t cands_before = cands.size();
        bool uniform = true;
        uint64_t member_bytes = 0;
        for (int lid : blk.lifetime_ids) {
          const StreamLifetime& lt = plan.lifetimes[size_t(lid)];
          uniform = uniform && lt.first_live_step == blk.first_live_step && lt.release_step == blk.release_step;
          member_bytes += lt.bytes;
          if (!lt.from_pull || lt.slice != 0 || lt.piece_offset != 0 || lt.bytes == 0 ||
              lt.bytes != m.objects[size_t(lt.object)].bytes || lt.release_step != last_rel[size_t(lt.object)]) {
            continue;
          }
          if (dec_slot[size_t(lt.object)] == nullptr) continue;
          const PoolSlotLayout& s = *dec_slot[size_t(lt.object)];
          if (s.bytes != lt.bytes || s.offset < carried_prefix) continue;
          const uint64_t rel = s.offset - carried_prefix;
          if ((rel % align) != 0 || rel + s.bytes > cap_end) continue;
          cands.push_back({lid, lt.first_live_step, rel});
        }
        if (cands.size() > cands_before) {
          block_has_cand[b] = 1;
          if (!uniform || member_bytes != blk.total_bytes) volume_bound_holds = false;
        }
      }
      std::sort(cands.begin(), cands.end(), [](const PromCand& a, const PromCand& b) {
        if (a.first_live_step != b.first_live_step) return a.first_live_step > b.first_live_step;
        if (a.rel_offset != b.rel_offset) return a.rel_offset < b.rel_offset;
        return a.lid < b.lid;
      });
      if (!cands.empty()) {
        if (volume_bound_holds) {
          std::vector<Interval> slots;
          slots.reserve(cands.size());
          for (const PromCand& c : cands) {
            slots.push_back({c.rel_offset, c.rel_offset + plan.lifetimes[size_t(c.lid)].bytes});
          }
          std::sort(slots.begin(), slots.end());
          for (size_t i = 1; i < slots.size() && volume_bound_holds; ++i) {
            volume_bound_holds = slots[i].first >= slots[i - 1].second;
          }
        }
        size_t volume_max_k = cands.size();
        if (volume_bound_holds) {
          std::vector<int64_t> step_diff(size_t(n_steps) + 1, 0);
          for (const AllocationBlock& blk : blocks) {
            step_diff[size_t(blk.first_live_step)] += int64_t(blk.total_bytes);
            step_diff[size_t(blk.release_step) + 1] -= int64_t(blk.total_bytes);
          }
          std::vector<uint64_t> step_live(size_t(n_steps), 0);
          int64_t live = 0;
          for (int s = 0; s < n_steps; ++s) {
            live += step_diff[size_t(s)];
            step_live[size_t(s)] = uint64_t(live);
          }
          for (size_t i = 0; i < cands.size() && volume_max_k == cands.size(); ++i) {
            const StreamLifetime& lt = plan.lifetimes[size_t(cands[i].lid)];
            for (int s = lt.release_step + 1; s < n_steps; ++s) {
              step_live[size_t(s)] += lt.bytes;
              if (step_live[size_t(s)] > cap_end) volume_max_k = i;
            }
          }
        }

        constexpr uint64_t kUnpromoted = ~uint64_t(0);
        std::vector<uint64_t> promoted_at(plan.lifetimes.size(), kUnpromoted);  // rel slot offset per lifetime id
        std::vector<AllocationBlock> blocks_without_members = blocks;
        for (AllocationBlock& blk : blocks_without_members) blk.lifetime_ids = {};
        std::vector<AllocationBlock> trial_blocks;
        std::vector<std::pair<int, uint64_t>> pinned_vec;
        auto try_promote = [&](size_t k, bool polish, std::vector<AllocationBlock>* out_blks,
                               std::vector<uint64_t>* out_offs, uint64_t* out_end) -> bool {
          if (k > volume_max_k) return false;
          for (size_t i = 0; i < k; ++i) promoted_at[size_t(cands[i].lid)] = cands[i].rel_offset;
          auto promoted = [&](int lid) { return promoted_at[size_t(lid)] != kUnpromoted; };

          trial_blocks.clear();
          trial_blocks.reserve(blocks.size() + k);
          pinned_vec.clear();
          pinned_vec.reserve(k);

          for (size_t b = 0; b < blocks.size(); ++b) {
            const AllocationBlock& blk = blocks[b];
            if (!block_has_cand[b] || std::none_of(blk.lifetime_ids.begin(), blk.lifetime_ids.end(), promoted)) {
              AllocationBlock copy = polish ? blk : blocks_without_members[b];
              copy.block_id = int(trial_blocks.size());
              trial_blocks.push_back(std::move(copy));
              continue;
            }
            size_t i = 0;
            while (i < blk.lifetime_ids.size()) {
              const int lid = blk.lifetime_ids[i];
              if (promoted(lid)) {
                const StreamLifetime& lt = plan.lifetimes[size_t(lid)];
                AllocationBlock pblk;
                pblk.block_id = int(trial_blocks.size());
                pblk.acquire_step = lt.acquire_step;
                pblk.first_live_step = lt.first_live_step;
                pblk.release_step = lt.release_step;
                pblk.from_pull = true;
                pblk.has_write_back = track_wb && (lifetime_has_wb[size_t(lid)] != 0);
                pblk.total_bytes = lt.bytes;
                if (polish) pblk.lifetime_ids.push_back(lid);
                pinned_vec.push_back({pblk.block_id, promoted_at[size_t(lid)]});
                trial_blocks.push_back(std::move(pblk));
                ++i;
              } else {
                AllocationBlock run;
                run.block_id = int(trial_blocks.size());
                const StreamLifetime& first_lt = plan.lifetimes[size_t(lid)];
                run.acquire_step = first_lt.acquire_step;
                run.first_live_step = first_lt.first_live_step;
                run.release_step = first_lt.release_step;
                run.from_pull = first_lt.from_pull;
                while (i < blk.lifetime_ids.size() && !promoted(blk.lifetime_ids[i])) {
                  const int rlid = blk.lifetime_ids[i];
                  const StreamLifetime& rlt = plan.lifetimes[size_t(rlid)];
                  if (polish) run.lifetime_ids.push_back(rlid);
                  run.total_bytes += rlt.bytes;
                  run.acquire_step = std::min(run.acquire_step, rlt.acquire_step);
                  run.first_live_step = std::min(run.first_live_step, rlt.first_live_step);
                  run.from_pull = run.from_pull && rlt.from_pull;
                  if (track_wb) run.has_write_back = run.has_write_back || (lifetime_has_wb[size_t(rlid)] != 0);
                  ++i;
                }
                trial_blocks.push_back(std::move(run));
              }
            }
          }
          for (size_t i = 0; i < k; ++i) promoted_at[size_t(cands[i].lid)] = kUnpromoted;

          uint64_t best_cand_end = UINT64_MAX;
          size_t best_cand_ov = SIZE_MAX;
          std::vector<uint64_t> best_cand_off;
          for (int mode : {2, 1, 0}) {
            std::vector<uint64_t> cand_off;
            size_t cand_ov = 0;
            size_t* ov_ptr = options.optimize_wb_overlap ? &cand_ov : nullptr;
            const uint64_t cand_end = pack_order(trial_blocks, pinned_vec, mode, options.optimize_wb_overlap,
                                                 cap_end, (polish || options.optimize_wb_overlap) ? &cand_off : nullptr,
                                                 ov_ptr);
            if (cand_end <= cap_end && (!options.optimize_wb_overlap || cand_ov <= best_wb_ov)) {
              if (!polish) return true;
              if (cand_ov < best_cand_ov || (cand_ov == best_cand_ov && cand_end < best_cand_end)) {
                best_cand_end = cand_end;
                best_cand_ov = cand_ov;
                best_cand_off = std::move(cand_off);
              }
            }
          }
          if (best_cand_end > cap_end) return false;
          *out_blks = std::move(trial_blocks);
          *out_offs = std::move(best_cand_off);
          *out_end = best_cand_end;
          return true;
        };

        size_t lo = 0, hi = cands.size();
        while (lo < hi) {
          const size_t mid = lo + (hi - lo + 1) / 2;
          if (try_promote(mid, /*polish=*/false, nullptr, nullptr, nullptr)) {
            lo = mid;
          } else {
            hi = mid - 1;
          }
        }
        if (lo > 0) {
          std::vector<AllocationBlock> prom_blocks;
          std::vector<uint64_t> prom_off;
          uint64_t prom_end = 0;
          if (try_promote(lo, /*polish=*/true, &prom_blocks, &prom_off, &prom_end)) {
            blocks = std::move(prom_blocks);
            best_off = std::move(prom_off);
            max_end = prom_end;
          }
        }
      }
    }
    for (size_t i = 0; i < blocks.size(); ++i) blocks[i].arena_offset = best_off[i];
  }

  if (carried_prefix > 0) {
    for (AllocationBlock& blk : blocks) blk.arena_offset += carried_prefix;
  }
  plan.arena_bytes = carried_prefix + align_up(max_end, align);
  if (!emit) return plan;

  for (const AllocationBlock& blk : blocks) {
    if (blk.workspace_step >= 0) {
      plan.step_workspace_offsets[size_t(blk.workspace_step)] = blk.arena_offset;
      continue;
    }
    uint64_t cursor = blk.arena_offset;
    bool all_pull = true;
    int common_acq = plan.lifetimes[size_t(blk.lifetime_ids.front())].acquire_step;
    bool same_acq = true;
    for (int lid : blk.lifetime_ids) {
      StreamLifetime& lt = plan.lifetimes[size_t(lid)];
      if (blk.sparse) {
        const auto& first = plan.lifetimes[size_t(blk.lifetime_ids.front())];
        cursor = blk.arena_offset + (lt.piece_offset - first.piece_offset);
      }
      lt.arena_offset = cursor;
      lt.coalesced_block_id = blk.block_id;
      cursor += lt.bytes;
      all_pull = all_pull && lt.from_pull;
      same_acq = same_acq && (lt.acquire_step == common_acq);
    }
    if (all_pull && same_acq && !blk.sparse) {
      CoalescedCopy copy;
      copy.acquire_step = common_acq;
      copy.release_step = blk.release_step;
      copy.arena_offset = blk.arena_offset;
      copy.bytes = blk.total_bytes;
      copy.first_object = plan.lifetimes[size_t(blk.lifetime_ids.front())].object;
      copy.object_count = int(blk.lifetime_ids.size());
      copy.lifetime_ids = blk.lifetime_ids;
      if (common_acq < 0) {
        plan.pull_before_first_copies.push_back(std::move(copy));
      } else {
        plan.step_pull_copies[size_t(common_acq)].push_back(std::move(copy));
      }
      ++plan.coalesced_pull_copies;
    } else {
      for (int lid : blk.lifetime_ids) {
        const StreamLifetime& lt = plan.lifetimes[size_t(lid)];
        if (!lt.from_pull) continue;
        CoalescedCopy copy;
        copy.acquire_step = lt.acquire_step;
        copy.release_step = lt.release_step;
        copy.arena_offset = lt.arena_offset;
        copy.bytes = lt.bytes;
        copy.first_object = lt.object;
        copy.object_count = 1;
        copy.lifetime_ids = {lid};
        if (lt.acquire_step < 0) {
          plan.pull_before_first_copies.push_back(std::move(copy));
        } else {
          plan.step_pull_copies[size_t(lt.acquire_step)].push_back(std::move(copy));
        }
        ++plan.coalesced_pull_copies;
      }
    }
  }

  auto sort_copies = [](std::vector<CoalescedCopy>& cs) {
    std::sort(cs.begin(), cs.end(), [](const CoalescedCopy& a, const CoalescedCopy& b) {
      if (a.arena_offset != b.arena_offset) return a.arena_offset < b.arena_offset;
      return a.first_object < b.first_object;
    });
  };
  sort_copies(plan.pull_before_first_copies);
  for (auto& cs : plan.step_pull_copies) sort_copies(cs);

  return plan;
}

}  // namespace

StreamArenaPlan plan_stream_arena(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk,
                                  const StreamArenaOptions& options) {
  return pack_stream_arena(m, wp, walk, options, true);
}

StreamArenaSize measure_stream_arena(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk,
                                     const StreamArenaOptions& options) {
  const auto p = pack_stream_arena(m, wp, walk, options, false);
  return {p.valid, p.arena_bytes, p.peak_streamed_bytes, p.peak_transient_bytes};
}

namespace {
using Life = StreamLifetime;
bool during(const Life& a, const Life& b) {
  return a.first_live_step <= b.release_step && b.first_live_step <= a.release_step;
}
bool arena_object(const ResourceManifest& m, const WalkPlan& w, int id, const StreamArenaOptions& opts) {
  if (size_t(id) >= m.objects.size() || size_t(id) >= w.keep.size()) return false;
  return (opts.object_kind_mask & (1u << int(m.objects[id].kind))) &&
         (w.keep[id] == Keep::streamed || (w.keep[id] == Keep::lent && opts.include_lent));
}
}  // namespace
bool validate_stream_arena(const ResourceManifest& m, const WalkPlan& w, const WalkResult& r, const StreamArenaPlan& p,
                           std::string* err) {
  auto bad = [&](std::string why) {
    if (err) *err = std::move(why);
    return false;
  };
  if (!p.valid || !p.alignment_bytes || p.step_pull_copies.size() != r.steps.size()) return bad("invalid arena");
  std::vector<std::map<uint64_t, uint64_t>> rows(m.steps.size());
  std::map<std::tuple<int, int, int>, uint64_t> bases;
  if (p.step_workspace_offsets.size() != rows.size()) return bad("missing workspace offsets");
  for (size_t t = 0; t < rows.size(); ++t) {
    auto off = p.step_workspace_offsets[t];
    if (off == FLYX_RES_NO_ARENA_OFFSET) continue;
    auto bytes = m.steps[t].workspace_bytes();
    if (off > p.arena_bytes || bytes > p.arena_bytes - off || off % p.alignment_bytes) return bad("invalid workspace");
    rows[t][off] = off + bytes;
  }
  for (const Life& l : p.lifetimes) {
    auto [base, first] = bases.emplace(std::tuple(l.object, l.slice, l.release_step), l.arena_offset - l.piece_offset);
    if (!l.piece_offset && l.arena_offset % p.alignment_bytes) return bad("misaligned arena offset");
    if (!first && base->second != l.arena_offset - l.piece_offset) return bad("state planes have different bases");
    if (l.first_live_step < 0 || l.first_live_step > l.release_step || size_t(l.release_step) >= rows.size() ||
        l.arena_offset > p.arena_bytes || l.bytes > p.arena_bytes - l.arena_offset)
      return bad("invalid arena lifetime or alignment");
    if (l.object >= 0 && size_t(l.object) >= w.keep.size()) return bad("bad object");
    for (int t = l.first_live_step; t <= l.release_step; ++t) {
      auto& row = rows[t];
      auto it = row.lower_bound(l.arena_offset + l.bytes);
      if (it != row.begin() && std::prev(it)->second > l.arena_offset) return bad("overlapping live intervals");
      row[l.arena_offset] = l.arena_offset + l.bytes;
    }
  }
  auto check = [&](auto& list) {
    for (auto& c : list) {
      uint64_t off = c.arena_offset;
      for (int id : c.lifetime_ids) {
        if (size_t(id) >= p.lifetimes.size() || p.lifetimes[id].arena_offset != off) return false;
        off += p.lifetimes[id].bytes;
      }
      if (off - c.arena_offset != c.bytes) return false;
    }
    return true;
  };
  if (!check(p.pull_before_first_copies)) return bad("bad initial copy");
  for (auto& copies : p.step_pull_copies)
    if (!check(copies)) return bad("bad arena copy");
  return true;
}
}  // namespace flyx::plan
