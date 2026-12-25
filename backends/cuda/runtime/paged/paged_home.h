// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Where a paged K/V plane or ShortConv window range lives between passes (checkpoints, snapshots, resets), and where a
// restore writes it: the rules alone, on an object's facts (pure CPU, no CUDA), so a host test states them
// (tests/backends/cuda/runtime/paged/paged_home_test.cpp).  bind_kv.h applies them to the ObjectTable.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

// A range's value: on the device pages backing it now (a decode pin, a pool slot, a direct hold: what a round reads and
// writes), else in the host ranges a write-back or a restore committed (host_valid), else nowhere this sequence can read
// (never written, or another owner's bytes cleared at a claim).  Device first: while pages back a range, the kernels
// keep its value there, and a host copy beside it is at most as new.
enum class PagedHome : uint8_t { device, host, none };
inline PagedHome paged_home(bool device_mapped, bool host_valid) {
  return device_mapped ? PagedHome::device : host_valid ? PagedHome::host : PagedHome::none;
}

// Where a restore writes a range: the device pages when mapped; the host backing too when unmapped (the next pass pulls
// it from there) or when the object holds any host copy (a later publish replays host_valid onto the device: the
// restored bytes there, never an older copy over the device's).
struct PagedLoadTargets {
  bool device = false;
  bool host = false;
};
inline PagedLoadTargets paged_load_targets(bool device_mapped, bool any_host_copy) {
  return {device_mapped, !device_mapped || any_host_copy};
}

// The parts of [lo, hi) outside `valid` (sorted, disjoint [begin, end) intervals, as ObjectRecord::host_valid).
inline std::vector<std::pair<size_t, size_t>> paged_uncovered(const std::vector<std::pair<size_t, size_t>>& valid,
                                                              size_t lo, size_t hi) {
  std::vector<std::pair<size_t, size_t>> out;
  size_t at = lo;
  for (const auto& [b, e] : valid) {
    if (at >= hi) break;
    if (e <= at) continue;
    if (b >= hi) break;
    if (b > at) out.push_back({at, b});
    at = e > at ? e : at;
  }
  if (at < hi) out.push_back({at, hi});
  return out;
}

// A byte range [lo, hi) of one object.
struct PagedObjectRange {
  int object = -1;
  size_t lo = 0, hi = 0;
  bool operator==(const PagedObjectRange&) const = default;
};

// What a pass with no matching plan mapped directly (PagedRuntime's direct K/V holds, bind_kv.cpp): `prefix_end`, an
// object's range from offset 0 (ensure_direct_range: a K/V data plane, a ShortConv window), and `span_end`, each range
// from a base inside an object ((object, base) -> end; ensure_direct_span: an FP8 K/V scale plane at its scale offset).
// The value of every one of them is on those pages alone, so load_plan's preserve step saves all of them to host memory
// before it unmaps them: a data plane saved without its scale plane leaves the scales a later plan pulls (the walk's
// prior range covers both planes) with no host copy -- and a decode plan reading them, the bytes a page held before.
// Sorted by object, then offset; an object's overlapping or touching ranges merged into one; empty ranges dropped.
template <class PrefixEnds, class SpanEnds>
std::vector<PagedObjectRange> paged_direct_ranges(const PrefixEnds& prefix_end, const SpanEnds& span_end) {
  std::vector<PagedObjectRange> all;
  for (const auto& [object, end] : prefix_end)
    if (end > 0) all.push_back({object, 0, end});
  for (const auto& [key, end] : span_end)
    if (end > key.second) all.push_back({key.first, key.second, end});
  std::sort(all.begin(), all.end(), [](const PagedObjectRange& a, const PagedObjectRange& b) {
    return a.object != b.object ? a.object < b.object : a.lo < b.lo;
  });
  std::vector<PagedObjectRange> out;
  for (const PagedObjectRange& r : all) {
    if (!out.empty() && out.back().object == r.object && r.lo <= out.back().hi)
      out.back().hi = std::max(out.back().hi, r.hi);
    else
      out.push_back(r);
  }
  return out;
}

// Whether a prefill pass of one sequence keeps a plan's piece of `object` in its executor lists
// (PagedPassScope::active_lists).  `cache_plane`: the object is a cache's plane -- a visit's K/V plane or 2-bit draft
// (kv_exact / kv_draft, FLYX_RES_OWNER_VISIT) or a drafter cache's K/V plane (FLYX_RES_OWNER_DRAFTER) -- and the pass
// is a sequence's; `bound`: the objects that sequence's caches bind (KvBuf paged_k_id / paged_v_id / paged_draft_id).
// The manifest states every visit's planes whatever its cache's home (model_tree_builder: homes change nothing), but a
// cache in tiers (positions in host memory read through staging windows; alloc_state's slot_eligible) never takes the
// slots, nor a drafter cache its sequence keeps in its own memory: no kernel of the sequence reads or writes those
// planes, and a pass with no matching plan maps only the bound ones (ensure_direct_kv_mapped).  A plan's pull of such
// a plane's prior range would rest on bytes no kernel wrote -- after a planned pass, its write-back of unwritten
// pages; after a direct one, on no host copy at all ("no valid host copy for K/V visit 1 (L1) K").  Every other
// object stays.
inline bool paged_pass_keeps_cache_plane(bool cache_plane, int object, const std::vector<int>& bound) {
  return !cache_plane || std::find(bound.begin(), bound.end(), object) != bound.end();
}

}  // namespace flyx::cuda::paged
