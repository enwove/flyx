// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/stream_arena.h"
#include "core/plan/piece_fifo.h"

#include <algorithm>
#include <map>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

namespace flyx::plan {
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

// Adjacent in model order: prefer ResourceObject::expert_first / expert_count when populated; fall back to `part` for
// manifests that predate explicit expert ranges.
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

// Compute each expert_group object's ordinal position inside its physical host slab (layer_host_pinned or
// layer_host_pageable). Two experts of the same (physical_layer, host_pageable) tier are back-to-back in their host
// slab iff slab_rank[next] == slab_rank[prev] + 1.
// If `out_strict_disjoint` is non-null, sets it to true iff every expert_group object has expert_count > 0, fits in
// the flat layer range, and within each (layer, tier) bucket appears in strictly non-overlapping expert_first order
// (so non-consecutive slab_rank values can never satisfy are_experts_adjacent).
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
// Past this many lists, gathering and sorting them all (the first fit of a wide span visits nearly every interval)
// is quicker than choosing each next interval among the lists.
constexpr size_t kMaxMergedLists = 16;

// Find the lowest aligned offset >= 0 that does not overlap any occupied [begin, end) interval in `occupied`.
// For size > 0 and non-empty intervals the answer depends only on the union of `occupied`: the scan skips every
// candidate overlapping an interval, and touching intervals [a, b) [b, c) leave no hole between them.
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

// Fast scans over already-sorted, disjoint, non-touching interval spans (power-of-two `align`).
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

// lowest_free_aligned_offset over the union of `k` interval lists, each sorted by begin, without copying or sorting:
// the scan visits the intervals in ascending begin, as the sorted copy would (an interval's place among others of the
// same begin never changes the answer: the candidate only grows, and each of them is checked against the same begin),
// and stops at the first gap that fits.  `pos` is scratch of `k` entries; k <= kMaxMergedLists.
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

// Inline-buffered sorted, disjoint, non-touching interval set (invariant: v[i].second < v[i+1].first).
// Merged per-step occupancy almost always holds 1..4 intervals, so storing 4 inline eliminates per-step heap allocs.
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

// Sorts `v` and merges its overlapping and touching intervals in place.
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

// Simulate per-object 2 MiB VMM granule map/unmap refcounts for streamed pieces (mirrors resource_walk.cpp).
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

  // ---- 2. Extract exact [acquire_step, release_step] lifetimes for every arena-packed piece in object_kind_mask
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

  // ---- 2b. Compute walk lower bounds: peak streamed-only bytes and peak combined transient bytes (streamed +
  // workspace when workspace is packed into the same arena).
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
      // The unfiltered walk also prices untouched gaps reserved for linear addressing.
      // A filtered walk can omit the object containing a gap, so use its lifetimes alone.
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

  // ---- 3. Group adjacent same-layer, same-host-tier expert pulls (same acquire_step & release_step) into coalesced
  // blocks matching PagedWeights' packed layer_host_pinned and layer_host_pageable slabs.
  // Two streamed experts of the same (layer, host_pageable) tier are slab-adjacent when no other expert of the same
  // layer and same host_pageable tier sits strictly between them (so arbitrary non-contiguous hot/cold pinned vs
  // pageable splits still coalesce into at most 2 contiguous DMA runs per layer, while Keep::resident gaps inside the
  // same tier still break runs accurately).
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

  // ---- 3b. All intervals of one (object, slice, release_step) share one linear base. Preserve
  // gaps between sparse KV planes in the address layout without acquiring or copying those gaps.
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

  // ---- 3c. Add per-step transient workspace [s, s] blocks into the same arena so steps whose streamed peak and
  // workspace peak occur at different steps share one pre-mapped transient pool instead of summing two maxima.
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

  // ---- 4. Assign non-overlapping aligned offsets to all AllocationBlocks
  const uint64_t align = options.alignment_bytes;
  uint64_t max_end = 0;

  if (options.strategy == StreamArenaStrategy::step_order_first_fit) {
    // Process steps in order: -1 (pull_before_first), then 0..n_steps-1.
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
      // Free blocks whose release_step < live_start (closed intervals: release at s stays live through step s).
      active.erase(std::remove_if(active.begin(), active.end(),
                                  [&](int bid) { return blocks[size_t(bid)].release_step < live_start; }),
                   active.end());
      // Place larger blocks acquired at the same step first to avoid tiny objects pinning low offsets.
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
    // Offline static interval packing: evaluate two deterministic orders — (1) largest-first (bytes desc,
    // duration desc) and (2) longest-first (duration desc, bytes desc) — and keep whichever packs into the
    // smaller arena. Long-lived row_result bands packed first form flat shelves at low offsets so single-step
    // [s, s] workspaces drop cleanly atop each step's ceiling without cross-step height fragmentation; when
    // workspaces dominate without long shelves, largest-first wins.
    // pack_mode: 0 = size-first, 1 = duration-first, 2 = reverse-step (release_step desc, propagates pinned suffix parity).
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
      // A capped caller (cap_end > 0) rejects any packing that ends past cap_end, and end_max only grows: stop at the
      // first block that crosses it.
      const bool capped = cap_end > 0;
      // Every block lives in 0 <= first_live_step <= release_step < n_steps (a lifetime is released at or after the
      // step that opens it). Maintain per-step sorted, disjoint, non-touching merged occupied intervals for short-span
      // unpinned blocks (`step_occ`), keeping long-span blocks in `long_placed`: for size > 0, first-fit depends only
      // on the point-set union of occupied intervals, so adjacent expert blocks coalesce into 1..few intervals/step.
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
      // Promoted pinned blocks sit at their fixed decode slots, held through n_steps - 1 so no later step's pull,
      // allocate, or workspace overwrites them before the pass finishes.  Every other block is released by then, so a
      // pinned block is live beside block b exactly when it is first live by b's release_step: b sees the union of
      // those slots, merged once per step (first fit depends only on that union).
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
          // The same first fit as the sorting path below, read straight from the sorted lists: the pinned union, the
          // long spans live beside [L, R] (long_placed is kept sorted by begin, so they are too), each step's union.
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
            // Soft write-back drain anti-overlap: a piece written back at end of step s is read by async D2H during
            // step s+1. Keeping step s+1's workspace/allocate disjoint from step s's write-back bytes avoids
            // cudaStreamWaitEvent(compute_stream_, wb_done_[s]) without growing arena_bytes past cap_end.
            // Neither list holds a block live beside blk (one starts after its release, the other ends before its first
            // step), and no block is in both.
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
            // Sorted by begin (the order the merged scan above reads; the sorting path below reads any order).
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

      // Compact 16-byte (k0, k1) sort keys avoid multi-branch comparators and 80-byte AllocationBlock indirection.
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
          // Stable LSD radix sort on varying bytes of k0 (~total_bytes), then sort equal-k0 runs by k1 only if needed.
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
        // Counting-sort by release_step desc, then sort each per-step bucket by (total_bytes desc, L asc, block_id asc).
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
      // mode=1 only wins when end_dur < end_size strictly; cap at end_size - 1 (when > 1) so any run reaching
      // end_size aborts early with bit-identical min(end_size, end_dur) and winner selection.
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

    // Zero-growth write-back anti-overlap refinement: re-pack within the exact same cap_end to eliminate
    // compute_stream_ -> wb_done_ stalls on steps with slack inside the pre-mapped arena.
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

    // Zero-growth in-place promotion refinement: pin the largest suffix of late-step decode-resident pulls at their
    // exact decode slot S.offset (with occupancy held through n_steps - 1) without growing arena_bytes past cap_end.
    if (emit && options.decode_layout && options.decode_layout->valid && !options.decode_layout->slots.empty() &&
        n_steps > 0) {
      std::vector<int> last_rel(m.objects.size(), -1);
      for (const StreamLifetime& lt : plan.lifetimes) {
        if (lt.object >= 0 && size_t(lt.object) < last_rel.size()) {
          last_rel[size_t(lt.object)] = std::max(last_rel[size_t(lt.object)], lt.release_step);
        }
      }
      // Per object id: its decode slot (the first one listed for it), or none.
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
      // A probe of k candidates fails when some step holds more than cap_end live bytes, provided the candidates'
      // slots are disjoint (every block live at one step then sits apart inside [0, cap_end)) and every block a
      // candidate splits has one first_live_step and release_step and no gap across its members (splitting it then
      // keeps every step's live bytes, and the pin adds the lifetime's bytes from release_step + 1 to n_steps - 1).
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
        // Packing reads no member lists, so the search's probes copy blocks without theirs.
        std::vector<AllocationBlock> blocks_without_members = blocks;
        for (AllocationBlock& blk : blocks_without_members) blk.lifetime_ids = {};
        std::vector<AllocationBlock> trial_blocks;
        std::vector<std::pair<int, uint64_t>> pinned_vec;
        // Without `polish`, stops at the first packing order that fits (the search only asks whether k fits);
        // with it, keeps the order with the fewest write-back overlaps, then the lowest end, and the member lists.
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
            // Split coalesced block into maximal unpromoted contiguous runs (keeping slab adjacency) and standalone
            // pinned blocks for each promoted lifetime.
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
          // The search's last fitting probe was k = lo: pack it again, keeping its best packing order.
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

  // ---- 5. Propagate offsets to member lifetimes (back-to-back inside coalesced/contiguous blocks) and emit copies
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
      // Mixed or sparse run. Never copy the allocated tail or gaps between the pulled intervals.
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

  // Deterministic copy order per step (ascending arena_offset).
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

bool validate_stream_arena(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& walk,
                           const StreamArenaPlan& plan, std::string* err) {
  auto fail = [&](const std::string& msg) {
    if (err) *err = msg;
    return false;
  };
  if (!plan.valid) return fail("plan marked invalid: " + plan.error);
  if (!walk.valid) return fail("walk marked invalid");
  if (wp.keep.size() != m.objects.size()) return fail("WalkPlan::keep mismatch");
  if (!is_power_of_two(plan.alignment_bytes)) return fail("alignment_bytes is not a power of two");
  if (plan.carried_prefill_bytes % plan.alignment_bytes != 0)
    return fail("carried_prefill_bytes is not aligned to alignment_bytes");
  if (plan.arena_bytes < plan.carried_prefill_bytes) {
    return fail("arena_bytes (" + std::to_string(plan.arena_bytes) + ") < carried_prefill_bytes (" +
                std::to_string(plan.carried_prefill_bytes) + ")");
  }
  if (plan.arena_bytes < plan.peak_streamed_bytes) {
    return fail("arena_bytes (" + std::to_string(plan.arena_bytes) + ") < peak_streamed_bytes (" +
                std::to_string(plan.peak_streamed_bytes) + ")");
  }
  if (plan.arena_bytes < plan.peak_transient_bytes) {
    return fail("arena_bytes (" + std::to_string(plan.arena_bytes) + ") < peak_transient_bytes (" +
                std::to_string(plan.peak_transient_bytes) + ")");
  }

  const int n_steps = int(walk.steps.size());
  if (plan.step_workspace_offsets.size() != size_t(n_steps)) {
    return fail("step_workspace_offsets size mismatch");
  }
  std::vector<uint64_t> step_sum(size_t(n_steps), 0);

  // Check bounds and accumulate per-step live sum.
  std::unordered_map<int, uint64_t> block_min_offset;
  struct RunKey {
    int object, slice, release_step;
    bool operator==(const RunKey& o) const {
      return object == o.object && slice == o.slice && release_step == o.release_step;
    }
  };
  struct RunKeyHash {
    size_t operator()(const RunKey& k) const {
      return std::hash<uint64_t>{}((uint64_t(uint32_t(k.object)) << 32) ^ (uint64_t(uint32_t(k.slice)) << 20) ^
                                   uint64_t(uint32_t(k.release_step)));
    }
  };
  std::unordered_map<RunKey, const StreamLifetime*, RunKeyHash> first_piece;
  first_piece.reserve(plan.lifetimes.size());
  for (const StreamLifetime& lt : plan.lifetimes) {
    if (lt.object < 0 || size_t(lt.object) >= m.objects.size()) return fail("lifetime has invalid object id");
    if (!keep_in_arena(wp.keep[size_t(lt.object)], plan.include_lent))
      return fail("non-streamed object placed in streaming arena");
    if (!kind_in_mask(m.objects[size_t(lt.object)].kind, plan.object_kind_mask))
      return fail("filtered-out object kind placed in streaming arena");
    if (lt.first_live_step < 0 || lt.release_step < lt.first_live_step || lt.release_step >= n_steps) {
      return fail("lifetime step range out of bounds on object " + m.objects[size_t(lt.object)].name);
    }
    if (lt.arena_offset < plan.carried_prefill_bytes) {
      return fail("lifetime offset overlaps carried_prefill_bytes prefix on object " +
                  m.objects[size_t(lt.object)].name);
    }
    if (lt.arena_offset > plan.arena_bytes || lt.bytes > plan.arena_bytes - lt.arena_offset) {
      return fail("lifetime range exceeds arena_bytes on object " + m.objects[size_t(lt.object)].name);
    }
    const auto [pos, inserted] = first_piece.emplace(RunKey{lt.object, lt.slice, lt.release_step}, &lt);
    if (!inserted) {
      const StreamLifetime& first = *pos->second;
      if (lt.arena_offset - first.arena_offset != lt.piece_offset - first.piece_offset)
        return fail("nonlinear address layout on object " + m.objects[size_t(lt.object)].name);
    }
    auto it = block_min_offset.find(lt.coalesced_block_id);
    if (it == block_min_offset.end() || lt.arena_offset < it->second) {
      block_min_offset[lt.coalesced_block_id] = lt.arena_offset;
    }
    for (int s = lt.first_live_step; s <= lt.release_step; ++s) {
      step_sum[size_t(s)] += lt.bytes;
    }
  }

  for (int s = 0; s < n_steps; ++s) {
    const uint64_t ws_b = walk.steps[size_t(s)].workspace_bytes;
    const uint64_t ws_off = plan.step_workspace_offsets[size_t(s)];
    if (plan.include_workspace && ws_b > 0) {
      if (ws_off == ~uint64_t(0)) return fail("step " + std::to_string(s) + " missing workspace arena offset");
      if (ws_off % plan.alignment_bytes != 0)
        return fail("step " + std::to_string(s) + " workspace arena offset is not aligned");
      if (ws_off < plan.carried_prefill_bytes)
        return fail("step " + std::to_string(s) + " workspace arena offset overlaps carried_prefill_bytes prefix");
      if (ws_off > plan.arena_bytes || ws_b > plan.arena_bytes - ws_off)
        return fail("step " + std::to_string(s) + " workspace range exceeds arena_bytes");
      step_sum[size_t(s)] += ws_b;
    } else if (ws_off != ~uint64_t(0)) {
      return fail("step " + std::to_string(s) + " has unexpected workspace arena offset");
    }
  }

  // Name the lowest misaligned block id, whatever order the map holds them in.
  bool any_misaligned = false;
  int misaligned_block = 0;
  for (const auto& [bid, base_off] : block_min_offset) {
    if (base_off % plan.alignment_bytes != 0 && (!any_misaligned || bid < misaligned_block)) {
      any_misaligned = true;
      misaligned_block = bid;
    }
  }
  if (any_misaligned) {
    return fail("allocation block " + std::to_string(misaligned_block) + " base offset is not aligned");
  }

  if (plan.object_kind_mask == ~0u) {
    for (int s = 0; s < n_steps; ++s) {
      const uint64_t want = walk.steps[size_t(s)].streamed_bytes + walk.steps[size_t(s)].prefetch_bytes +
                            (plan.include_lent ? walk.steps[size_t(s)].lent_bytes : 0) +
                            (plan.include_workspace ? walk.steps[size_t(s)].workspace_bytes : 0);
      // Gaps between planes reserve address space but have no pull or allocate lifetime.
      step_sum[size_t(s)] += walk.steps[size_t(s)].streamed_padding_bytes;
      if (step_sum[size_t(s)] != want) {
        return fail("step " + std::to_string(s) + " transient live sum (" + std::to_string(step_sum[size_t(s)]) +
                    ") != walk streamed+prefetch+lent+workspace (" + std::to_string(want) + ")");
      }
    }
  }

  // Check coalesced copies: base alignment (for multi-object or block-start copies), exact back-to-back layout,
  // ascending slab/model order within the same host tier, and full pull coverage.
  const std::vector<int> slab_rank = compute_expert_slab_ranks(m, wp);
  std::vector<uint8_t> covered_pull(plan.lifetimes.size(), 0);
  auto check_copy_list = [&](const std::vector<CoalescedCopy>& copies, int expected_acquire) -> bool {
    for (const CoalescedCopy& c : copies) {
      if (c.acquire_step != expected_acquire) return fail("copy acquire_step mismatch");
      if (c.lifetime_ids.empty()) return fail("empty coalesced copy");
      const int first_bid = plan.lifetimes[size_t(c.lifetime_ids.front())].coalesced_block_id;
      if (c.lifetime_ids.size() > 1 && c.arena_offset % plan.alignment_bytes != 0) {
        return fail("coalesced copy base offset is not aligned");
      }
      if (c.arena_offset == block_min_offset[first_bid] && c.arena_offset % plan.alignment_bytes != 0) {
        return fail("block-start copy base offset is not aligned");
      }
      uint64_t cursor = c.arena_offset;
      for (size_t i = 0; i < c.lifetime_ids.size(); ++i) {
        const int lid = c.lifetime_ids[i];
        if (lid < 0 || size_t(lid) >= plan.lifetimes.size()) return fail("copy references out-of-range lifetime");
        if (covered_pull[size_t(lid)]) return fail("lifetime appears in more than one coalesced copy");
        covered_pull[size_t(lid)] = 1;
        const StreamLifetime& lt = plan.lifetimes[size_t(lid)];
        if (!lt.from_pull || lt.acquire_step != expected_acquire || lt.release_step != c.release_step) {
          return fail("coalesced copy member lifetime step mismatch");
        }
        if (lt.arena_offset != cursor) {
          return fail("coalesced copy members are not strictly back-to-back in arena");
        }
        if (i > 0) {
          const int prev_oid = plan.lifetimes[size_t(c.lifetime_ids[i - 1])].object;
          const int cur_oid = lt.object;
          const ResourceObject& prev_obj = m.objects[size_t(prev_oid)];
          const ResourceObject& cur_obj = m.objects[size_t(cur_oid)];
          const bool same_tier_layer =
              (prev_obj.kind == ObjectKind::expert_group && cur_obj.kind == ObjectKind::expert_group &&
               prev_obj.owner.kind == OwnerKind::layer && cur_obj.owner.kind == OwnerKind::layer &&
               prev_obj.owner.index == cur_obj.owner.index &&
               expert_host_tier(wp, prev_oid) == expert_host_tier(wp, cur_oid));
          const bool slab_adjacent = same_tier_layer && slab_rank[size_t(prev_oid)] >= 0 &&
                                     slab_rank[size_t(cur_oid)] == slab_rank[size_t(prev_oid)] + 1;
          if (!slab_adjacent && !are_experts_adjacent(prev_obj, cur_obj)) {
            return fail("coalesced copy members are not adjacent in slab or model order");
          }
        }
        cursor += lt.bytes;
      }
      if (cursor - c.arena_offset != c.bytes) return fail("coalesced copy byte total mismatch");
    }
    return true;
  };
  if (!check_copy_list(plan.pull_before_first_copies, -1)) return false;
  if (plan.step_pull_copies.size() != size_t(n_steps)) return fail("step_pull_copies size mismatch");
  for (int s = 0; s < n_steps; ++s) {
    if (!check_copy_list(plan.step_pull_copies[size_t(s)], s)) return false;
  }

  // Every pull lifetime covered once; every standalone allocate lifetime starts on alignment_bytes.
  for (const StreamLifetime& lt : plan.lifetimes) {
    if (lt.from_pull) {
      if (!covered_pull[size_t(lt.id)]) return fail("pull lifetime missing from coalesced copy lists");
    } else if (lt.arena_offset == block_min_offset[lt.coalesced_block_id]) {
      if (lt.arena_offset % plan.alignment_bytes != 0) {
        return fail("allocate lifetime offset is not aligned on object " + m.objects[size_t(lt.object)].name);
      }
    }
  }

  // Pairwise non-overlap check at every step: bucket lifetimes into steps once (O(sum(dur)) instead of O(S * N)).
  std::vector<std::vector<std::pair<uint64_t, uint64_t>>> step_ranges(size_t(std::max(n_steps, 0)));
  for (const StreamLifetime& lt : plan.lifetimes) {
    if (lt.bytes == 0) continue;
    const std::pair<uint64_t, uint64_t> iv{lt.arena_offset, lt.arena_offset + lt.bytes};
    const int s0 = std::max(0, lt.first_live_step);
    const int s1 = std::min(n_steps - 1, lt.release_step);
    for (int s = s0; s <= s1; ++s) step_ranges[size_t(s)].push_back(iv);
  }
  for (int s = 0; s < n_steps; ++s) {
    auto& live_ranges = step_ranges[size_t(s)];
    if (plan.include_workspace && walk.steps[size_t(s)].workspace_bytes > 0) {
      const uint64_t ws_off = plan.step_workspace_offsets[size_t(s)];
      live_ranges.push_back({ws_off, ws_off + walk.steps[size_t(s)].workspace_bytes});
    }
    std::sort(live_ranges.begin(), live_ranges.end());
    for (size_t i = 1; i < live_ranges.size(); ++i) {
      if (live_ranges[i].first < live_ranges[i - 1].second) {
        return fail("address overlap at step " + std::to_string(s) + ": [" + std::to_string(live_ranges[i - 1].first) +
                    "," + std::to_string(live_ranges[i - 1].second) + ") overlaps [" +
                    std::to_string(live_ranges[i].first) + "," + std::to_string(live_ranges[i].second) + ")");
      }
    }
  }
  return true;
}

}  // namespace flyx::plan
