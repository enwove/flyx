// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A visit's K/V plane objects against the cache a sequence sizes (bind_kv.h paged_kv_planes), checked before any
// kernel writes them.  Each object is [data plane: slots x plane_row][scale plane: slots x scale_row] (the scale plane
// only when fp8), its slots its logical bytes over the bytes of a slot.  The cache writes `positions` rows of each plane:
// the data from byte 0, the scales from the scale plane's start.  A ring cache's slots are the manifest's, exactly; a
// linear cache's may be more, never fewer: fewer would put an fp8 cache's last data rows over its own scales, and a
// binary16 cache's past what the manifest declared, however much VA the granule rounding leaves mapped behind it.
// Plain C++: tested without a GPU (tests/backends/cuda/runtime/paged/kv_plane_fit_test.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

// One plane object as the check reads it (its ObjectRecord's sizes).
struct KvPlaneObject {
  size_t logical_bytes = 0;  // what the manifest declared
  size_t va_bytes = 0;       // the VA reserved for it
};

struct KvPlaneFit {
  std::string need;      // "" when the object holds the cache; else what the cache needs of it, and what it has
  size_t slots = 0;      // the object's slots (once its logical bytes are known to be whole slots)
  size_t scale_off = 0;  // the scale plane's offset in the object (fp8; else 0)
};

// One plane object against a cache of `positions` slots of `plane_row` data bytes (and `scale_row` scale bytes when
// fp8).  The need reads after "the sequence's cache needs ".
inline KvPlaneFit fit_kv_plane(const KvPlaneObject& obj, int64_t positions, size_t plane_row, bool fp8,
                               size_t scale_row, bool ring) {
  KvPlaneFit out;
  const size_t scales = fp8 ? scale_row : 0;
  const std::string row_text =
      std::to_string(plane_row) + " B data" + (fp8 ? " + " + std::to_string(scales) + " B scales" : "");
  if (positions <= 0) {
    out.need = "at least one position (it sized " + std::to_string(positions) + ")";
    return out;
  }
  if (scales > std::numeric_limits<size_t>::max() - plane_row) {
    out.need = "slots of " + row_text + ", more bytes a slot than size_t holds";
    return out;
  }
  const size_t row_all = plane_row + scales;
  if (row_all == 0) {
    out.need = "slots of at least one byte (" + row_text + " a slot)";
    return out;
  }
  if (obj.logical_bytes % row_all != 0) {
    out.need = "a whole number of slots at " + std::to_string(row_all) + " B a slot";
    return out;
  }
  out.slots = obj.logical_bytes / row_all;
  const uint64_t want = uint64_t(positions);
  if (ring ? want != out.slots : want > out.slots) {
    out.need = (ring ? "exactly " : "at least ") + std::to_string(want) + (ring ? " ring slots" : " slots") + " of " +
               std::to_string(row_all) + " B (" + row_text + ") for its " + std::to_string(want) +
               " positions, where the manifest declared " + std::to_string(out.slots) + " slots" +
               (ring ? " (ring slots must match exactly)"
                     : " (" + std::to_string(want - out.slots) + " short)");
    return out;
  }
  // positions <= slots from here: each term below is at most its plane's declared bytes, the sum at most logical_bytes.
  out.scale_off = fp8 ? out.slots * plane_row : 0;
  const size_t need_end = out.slots * plane_row + size_t(want) * scales;
  if (obj.va_bytes < need_end) {
    out.need = std::to_string(need_end) + " B of VA for " + std::to_string(out.slots) + " slots of " +
               std::to_string(row_all) + " B per plane object";
    return out;
  }
  return out;
}

struct KvPlanesFit {
  bool bound = false;  // both planes hold the cache
  int part = -1;       // the plane object a refusal names: 0 K, 1 V (a V the manifest did not declare names K's)
  std::string need;    // "" unless refused
  KvPlaneFit k, v;
};

// A visit's K and V plane objects (nullptr: the manifest declared none).  No K: not bound and no refusal (the visit is
// not the manifest's: the old allocation path serves it).  A K without a V, or a plane that cannot hold the cache: a
// refusal naming the plane.
inline KvPlanesFit fit_kv_planes(const KvPlaneObject* k, const KvPlaneObject* v, int64_t positions, size_t plane_row,
                                 bool fp8, size_t scale_row, bool ring) {
  KvPlanesFit out;
  if (!k) return out;
  if (!v) {
    out.part = 0;
    out.need = "a V plane the manifest did not declare";
    return out;
  }
  out.k = fit_kv_plane(*k, positions, plane_row, fp8, scale_row, ring);
  if (!out.k.need.empty()) {
    out.part = 0;
    out.need = out.k.need;
    return out;
  }
  out.v = fit_kv_plane(*v, positions, plane_row, fp8, scale_row, ring);
  if (!out.v.need.empty()) {
    out.part = 1;
    out.need = out.v.need;
    return out;
  }
  out.bound = true;
  return out;
}

// ---- A session's own layout (ABI 113 FLYX_PAGED_KV_OWNER) ----
// An OWNER session's requests carry its own geometry (flyx_seq_size::{kv_cap, rows_cap, wide_rows}), so every manifest
// published for it lays each plane object out for the session's own slots: kv_cap for a linear cache, swa_ring_slots
// for a ring (core/interfaces/model_tree.h KvCache::total_slots of a bound request), the scale plane at slots x
// plane_row (models/common/model_tree_builder.cpp).  The record's logical bytes when the session is built are another
// cache's: the load's phase-3 reservation, or the last plan published without a session, longer or shorter.  Read as
// slots they put a shorter session's fp8 scales past the planes its own manifests declare (unmapped, never written
// back), and refuse a longer session the VA holds.  So the binding takes the session's own slots, bound when the VA its
// key reserved holds them (never past it: a key's reservation never grows), and its use waits for a manifest that
// states them (kv_plane_live below).
inline KvPlaneFit fit_kv_plane_own(const KvPlaneObject& obj, int64_t slots, size_t plane_row, bool fp8,
                                   size_t scale_row) {
  KvPlaneFit out;
  const size_t scales = fp8 ? scale_row : 0;
  if (slots <= 0) {
    out.need = "at least one slot of its own layout (it sized " + std::to_string(slots) + ")";
    return out;
  }
  if (scales > std::numeric_limits<size_t>::max() - plane_row || plane_row + scales == 0) {
    out.need = "slots of " + std::to_string(plane_row) + " B data" + (fp8 ? " + " + std::to_string(scales) + " B scales" : "") +
               " (no byte, or more than size_t holds, a slot)";
    return out;
  }
  const size_t row_all = plane_row + scales;
  if (uint64_t(slots) > std::numeric_limits<size_t>::max() / row_all) {
    out.need = std::to_string(slots) + " slots of " + std::to_string(row_all) + " B, more bytes than size_t holds";
    return out;
  }
  out.slots = size_t(slots);
  out.scale_off = fp8 ? out.slots * plane_row : 0;
  const size_t need_end = out.slots * row_all;
  if (obj.va_bytes < need_end) {
    out.need = std::to_string(need_end) + " B of VA for its own " + std::to_string(out.slots) + " slots of " +
               std::to_string(row_all) + " B (" + std::to_string(need_end - obj.va_bytes) +
               " B more than its key reserved)";
    out.slots = 0;
    out.scale_off = 0;
    return out;
  }
  return out;
}

// Both planes of a visit in the session's own layout: as fit_kv_planes, the record's logical bytes unread.
inline KvPlanesFit fit_kv_planes_own(const KvPlaneObject* k, const KvPlaneObject* v, int64_t slots, size_t plane_row,
                                     bool fp8, size_t scale_row) {
  KvPlanesFit out;
  if (!k) return out;
  if (!v) {
    out.part = 0;
    out.need = "a V plane the manifest did not declare";
    return out;
  }
  out.k = fit_kv_plane_own(*k, slots, plane_row, fp8, scale_row);
  if (!out.k.need.empty()) {
    out.part = 0;
    out.need = out.k.need;
    return out;
  }
  out.v = fit_kv_plane_own(*v, slots, plane_row, fp8, scale_row);
  if (!out.v.need.empty()) {
    out.part = 1;
    out.need = out.v.need;
    return out;
  }
  out.bound = true;
  return out;
}

// Whether the live record (the manifest published last) lays a plane bound in its own layout of `slots` out as the
// binding does, so a pass's or a round's ranges name the bytes its kernels address.  The same slots: always.  More
// slots: only a linear binary16 cache, whose rows sit at the same offsets under any slot count and whose longer
// manifest's ranges cover every row the session writes; never an fp8 cache (its scale plane starts at slots x
// plane_row: elsewhere under another count) nor a ring (slot_of wraps at the slots), which a stacked cache's planes
// are checked as (its layers start at multiples of its slots).  Fewer: never.  Integer comparisons only: it runs at
// every round's and every pass step's binding.
inline bool kv_plane_live(size_t logical_bytes, size_t slots, size_t plane_row, bool fp8, size_t scale_row,
                          bool ring) {
  const size_t row_all = plane_row + (fp8 ? scale_row : 0);
  if (row_all == 0 || slots > std::numeric_limits<size_t>::max() / row_all) return false;
  const size_t own = slots * row_all;
  if (logical_bytes == own) return true;
  return !fp8 && !ring && logical_bytes > own && logical_bytes % row_all == 0;
}

// The (offset, bytes) spans of one plane object its cache's first `slots` positions take: their rows in each of its
// `layers` stacked caches (a drafter's layers, `layer_bytes` apart from byte 0), then, where the object has a scale
// plane (scale_off and scale_row nonzero: a scaled cache, one layer or stacked), their scales per layer from
// `scale_off` (`scale_layer_bytes` apart; 0 derives `(layer_bytes / plane_row) * scale_row`).  Every mapping, commit,
// trim and snapshot prefix of a cache's planes takes these spans, so a stacked cache's layers (data and scales) past
// the first are never left out.
inline void kv_plane_spans(int layers, size_t layer_bytes, size_t slots, size_t plane_row, size_t scale_off,
                           size_t scale_row, std::vector<std::pair<size_t, size_t>>& out,
                           size_t scale_layer_bytes = 0) {
  out.clear();
  if (slots == 0 || plane_row == 0) return;
  for (int l = 0; l < layers; ++l) out.push_back({size_t(l) * layer_bytes, slots * plane_row});
  if (scale_off > 0 && scale_row > 0) {
    const size_t slb = scale_layer_bytes > 0 ? scale_layer_bytes : (layer_bytes / plane_row) * scale_row;
    for (int l = 0; l < layers; ++l) out.push_back({scale_off + size_t(l) * slb, slots * scale_row});
  }
}

// What a use of a plane in its own layout needs of the live record, when kv_plane_live refuses it (reads after "the
// sequence's cache needs ").
inline std::string kv_plane_live_need(size_t logical_bytes, size_t slots, size_t plane_row, bool fp8,
                                      size_t scale_row, bool ring) {
  const size_t row_all = plane_row + (fp8 ? scale_row : 0);
  const std::string own = std::to_string(slots) + (ring ? " ring slots" : " slots") + " of " +
                          std::to_string(row_all) + " B";
  return "a published manifest laying out its own " + own + " (" +
         std::to_string(row_all ? slots * row_all : 0) + " B" +
         (!fp8 && !ring ? ", or more whole slots" : "") + "), where the live one declared " +
         std::to_string(logical_bytes) + " B: a pass or a round of this session runs only after its own manifest " +
         "is published";
}

}  // namespace flyx::cuda::paged
