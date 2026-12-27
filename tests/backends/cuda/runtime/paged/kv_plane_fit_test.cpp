// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A visit's K/V plane objects against the cache a sequence sizes (backends/cuda/runtime/paged/kv_plane_fit.h): a
// linear cache's object declares at least its positions' slots, a ring's exactly, each of K and V on its own, whatever
// VA the granule rounding reserves past the declaration.  An OWNER session's planes (ABI 113) in its own layout instead:
// its own slots whatever the record declares, bound when the key's VA holds them, used only under a record that lays
// them out the same (kv_plane_live), and that layout is the one the walk gives every manifest of its requests.  And the
// spans a cache's positions take of a plane (kv_plane_spans), each of a stacked cache's layers among them.  No GPU.
#include "backends/cuda/runtime/paged/kv_plane_fit.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <memory>

#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "tests/common/check.h"

using flyx::test::check;
using namespace flyx::cuda::paged;

namespace {

constexpr size_t kGranule = size_t(2) << 20;  // a VMM granule: the VA an object's reservation rounds up to
constexpr int kNkv = 2, kHd = 64;
constexpr int64_t kPositions = 64;

struct Layout {
  flyx::kv_storage::KvFormat fmt;
  bool fp8;  // has scale plane (FP8 or NVFP4)
  size_t plane_row, scale_row;
  size_t row_all() const { return plane_row + (fp8 ? scale_row : 0); }
  const char* label() const {
    return fmt == flyx::kv_storage::KvFormat::nvfp4 ? "nvfp4: "
           : fmt == flyx::kv_storage::KvFormat::fp8 ? "fp8: "
                                                    : "binary16: ";
  }
};

// The three layouts a visit's cache takes: binary16 K/V (no scales), fp8 K/V and nvfp4 K/V with a float scale a head.
constexpr Layout kBf16{flyx::kv_storage::KvFormat::binary16, false, size_t(kNkv) * kHd * 2, 0};
constexpr Layout kFp8{flyx::kv_storage::KvFormat::fp8, true, size_t(kNkv) * kHd, size_t(kNkv) * sizeof(float)};
constexpr Layout kNvfp4{flyx::kv_storage::KvFormat::nvfp4, true,
                        size_t(flyx::kv_storage::row_bytes(kNkv, kHd, flyx::kv_storage::KvFormat::nvfp4)),
                        size_t(kNkv) * sizeof(float)};

KvPlaneObject object(const Layout& l, size_t slots, size_t va = kGranule) { return {slots * l.row_all(), va}; }

bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

// One slot fewer than the positions, the VA a whole granule (far more than the declaration): refused, naming the slots
// the cache needs and those declared, for K, and for V beside a K that fits.  The check before this one passed it: its
// end (data plane of the declared slots, then the positions' scales) fit the VA, while the cache's last data row lay
// past the declared data plane (over the scale plane's first bytes when fp8).
void short_by_one_refused() {
  for (const Layout& l : {kBf16, kFp8, kNvfp4}) {
    const KvPlaneObject k = object(l, kPositions - 1);
    const size_t old_end = size_t(kPositions - 1) * l.plane_row + size_t(kPositions) * (l.fp8 ? l.scale_row : 0);
    check(old_end <= k.va_bytes, "short: the VA alone would have passed it");
    check(size_t(kPositions) * l.plane_row > size_t(kPositions - 1) * l.plane_row,
          "short: the last data row lies past the declared data plane");

    const KvPlaneFit f = fit_kv_plane(k, kPositions, l.plane_row, l.fp8, l.scale_row, false);
    check(!f.need.empty(), "short: one slot fewer than the positions is refused");
    check(has(f.need, "at least 64 slots"), "short: the refusal names the slots the cache needs");
    check(has(f.need, "declared 63 slots"), "short: the refusal names the slots the manifest declared");
    check(has(f.need, "(1 short)"), "short: and how many are missing");

    const KvPlaneObject fits = object(l, kPositions);
    const KvPlanesFit kr = fit_kv_planes(&k, &fits, kPositions, l.plane_row, l.fp8, l.scale_row, false);
    check(!kr.bound && kr.part == 0 && kr.need == f.need, "short: a short K is refused, naming K");
    const KvPlanesFit vr = fit_kv_planes(&fits, &k, kPositions, l.plane_row, l.fp8, l.scale_row, false);
    check(!vr.bound && vr.part == 1 && vr.need == f.need, "short: a short V beside a K that fits is refused, naming V");
  }
}

// As many slots as positions, the VA no larger than the declaration: bound, the scale plane right after the data's.
void equal_bound() {
  for (const Layout& l : {kBf16, kFp8, kNvfp4}) {
    const KvPlaneObject o{size_t(kPositions) * l.row_all(), size_t(kPositions) * l.row_all()};
    const KvPlanesFit r = fit_kv_planes(&o, &o, kPositions, l.plane_row, l.fp8, l.scale_row, false);
    check(r.bound && r.need.empty() && r.part == -1, "equal: as many slots as positions bind");
    check(r.k.slots == size_t(kPositions) && r.v.slots == size_t(kPositions), "equal: the declared slots");
    check(r.k.scale_off == (l.fp8 ? size_t(kPositions) * l.plane_row : 0), "equal: the scale plane after the data's");
  }
}

// More slots than positions (a linear cache): bound, each plane's scales after its own declared data plane.
void more_bound() {
  for (const Layout& l : {kBf16, kFp8, kNvfp4}) {
    const KvPlaneObject k = object(l, 80), v = object(l, 96);
    const KvPlanesFit r = fit_kv_planes(&k, &v, kPositions, l.plane_row, l.fp8, l.scale_row, false);
    check(r.bound, "more: a linear cache binds to more slots than its positions");
    check(r.k.slots == 80 && r.v.slots == 96, "more: each plane's own slots");
    check(r.k.scale_off == (l.fp8 ? 80 * l.plane_row : 0) && r.v.scale_off == (l.fp8 ? 96 * l.plane_row : 0),
          "more: each plane's scales after its own data plane");
  }
}

// A ring: exactly its slots, neither more nor fewer.
void ring_exact() {
  constexpr int64_t kRing = 48;
  for (const Layout& l : {kBf16, kFp8, kNvfp4}) {
    const KvPlaneObject o = object(l, kRing);
    const KvPlanesFit r = fit_kv_planes(&o, &o, kRing, l.plane_row, l.fp8, l.scale_row, true);
    check(r.bound && r.k.slots == size_t(kRing), "ring: the manifest's slots bind");
    check(r.k.scale_off == (l.fp8 ? size_t(kRing) * l.plane_row : 0), "ring: the scale plane after the ring's data");
    for (const size_t slots : {size_t(kRing - 1), size_t(kRing + 1)}) {
      const KvPlaneFit f = fit_kv_plane(object(l, slots), kRing, l.plane_row, l.fp8, l.scale_row, true);
      check(!f.need.empty(), "ring: a ring of other slots is refused, more as well as fewer");
      check(has(f.need, "exactly 48 ring slots") && has(f.need, "declared " + std::to_string(slots) + " slots") &&
                has(f.need, "must match exactly"),
            "ring: the refusal names the ring's slots and the declared ones");
    }
  }
}

// No K: not the manifest's visit (the old allocation serves it), no refusal.  A K without a V: refused, naming K.
void missing_planes() {
  for (const Layout& l : {kBf16, kFp8, kNvfp4}) {
    const KvPlaneObject o = object(l, kPositions);
    const KvPlanesFit none = fit_kv_planes(nullptr, nullptr, kPositions, l.plane_row, l.fp8, l.scale_row, false);
    check(!none.bound && none.need.empty() && none.part == -1, "missing: no K plane leaves the visit unbound");
    const KvPlanesFit none_k = fit_kv_planes(nullptr, &o, kPositions, l.plane_row, l.fp8, l.scale_row, false);
    check(!none_k.bound && none_k.need.empty(), "missing: no K plane leaves the visit unbound, a V beside it or not");
    const KvPlanesFit no_v = fit_kv_planes(&o, nullptr, kPositions, l.plane_row, l.fp8, l.scale_row, false);
    check(!no_v.bound && no_v.part == 0 && has(no_v.need, "V plane the manifest did not declare"),
          "missing: a K without a V is refused, naming K");
  }
}

// Sizes the arithmetic must not trip on: a slot of no bytes (no division by it), a slot past size_t, positions far
// past the declaration, a declaration up to the top of size_t, bytes that are not whole slots, VA short of the
// declaration, no positions.
void degenerate_sizes() {
  constexpr size_t kMax = std::numeric_limits<size_t>::max();
  const KvPlaneObject o = object(kFp8, kPositions);
  check(has(fit_kv_plane(o, kPositions, 0, false, 0, false).need, "at least one byte"), "zero: a 0 B slot is refused");
  check(has(fit_kv_plane(o, kPositions, 0, true, 0, false).need, "at least one byte"),
        "zero: a 0 B fp8 slot is refused");
  check(has(fit_kv_plane({0, 0}, kPositions, 0, false, 0, true).need, "at least one byte"),
        "zero: a 0 B ring slot is refused");
  check(has(fit_kv_plane(o, kPositions, kMax, true, 1, false).need, "more bytes a slot than size_t holds"),
        "overflow: a slot past size_t is refused");
  check(fit_kv_plane(o, kPositions, kMax, false, 1, false).need.find("size_t") == std::string::npos,
        "overflow: the scales count only when fp8");

  const KvPlaneFit far = fit_kv_plane(o, std::numeric_limits<int64_t>::max(), kFp8.plane_row, true, kFp8.scale_row,
                                      false);
  check(has(far.need, "at least " + std::to_string(std::numeric_limits<int64_t>::max()) + " slots"),
        "overflow: positions far past the declaration are refused as short, not summed");

  // Slots of 2 B (1 B data + 1 B scales) up to the top of size_t: as many as the largest int64, all of size_t's VA.
  const KvPlaneObject top{kMax - 1, kMax};
  const KvPlaneFit t = fit_kv_plane(top, std::numeric_limits<int64_t>::max(), 1, true, 1, false);
  check(t.need.empty() && t.slots == size_t(std::numeric_limits<int64_t>::max()) && t.scale_off == t.slots,
        "overflow: a declaration up to the top of size_t binds without wrapping");

  const KvPlaneFit ragged = fit_kv_plane({size_t(kPositions) * kFp8.row_all() + 1, kGranule}, kPositions,
                                         kFp8.plane_row, true, kFp8.scale_row, false);
  check(has(ragged.need, "a whole number of slots at 136 B a slot"), "ragged: bytes not whole slots are refused");

  const size_t decl = size_t(kPositions) * kFp8.row_all();
  const KvPlaneFit va = fit_kv_plane({decl, decl - 1}, kPositions, kFp8.plane_row, true, kFp8.scale_row, false);
  check(has(va.need, std::to_string(decl) + " B of VA"), "va: VA short of the bytes the cache touches is refused");

  check(has(fit_kv_plane(o, 0, kFp8.plane_row, true, kFp8.scale_row, false).need, "at least one position"),
        "positions: none is refused");
}

// ---- An OWNER session's own layout ----

namespace fi = flyx::interfaces;

// The load's phase-3 reservation (a primary session of 8192 positions and its round's headroom) and a shorter owner a
// multi-session server opens beside it (5120 positions): scheduler plan_for_capacity.
constexpr int64_t kLongCap = 8192 + 32, kShortCap = 5120 + 32;
constexpr int kRowsCap = 512, kWideRows = 16;
size_t granules(size_t bytes) { return (bytes + kGranule - 1) / kGranule * kGranule; }

// The slots, scale offset and per-plane bytes the walk gives every manifest of a session bound to its own geometry: the
// K/V objects of models/common/model_tree_builder.cpp, KvCache::total_slots(req) slots, fp8 scales from total_slots x
// plane_row.
struct WalkPlane {
  int64_t slots;
  uint64_t scale_base, bytes;
};
WalkPlane walk_plane(const Layout& l, int window, int64_t kv_cap) {
  fi::KvCache c;
  c.n_kv = kNkv;
  c.head_dim = kHd;
  c.window = window;
  fi::ManifestRequest req;
  req.kv_format = l.fmt;
  req.context = kv_cap;
  auto g = std::make_shared<fi::SessionKvGeometry>();
  g->kv_cap = kv_cap;
  g->rows_cap = kRowsCap;
  g->wide_rows = kWideRows;
  req.kv_geometry = g;
  const int64_t slots = c.total_slots(req);
  // K and V are one object each (part 0, 1): the cache's bytes split in two, each [data slots][scale slots].
  const uint64_t plane = uint64_t(slots) * l.row_all();
  check(c.capacity_bytes(req) == 2 * plane, "walk: a cache's bytes are its K and V planes'");
  return {slots, l.fp8 ? uint64_t(slots) * l.plane_row : 0, plane};
}

// The counterexample: the record states the load's long layout when a shorter owner is built.  Read as slots (the LIVE
// fit), the binding puts the fp8 scales at the long data plane's end, past every byte the session's own manifests
// declare (they lay out kShortCap slots: the walk maps, pulls and writes back only those), so the scales its kernels
// write are never written back, and read pages no plan of its maps.  The own fit puts them where the walk does.
void owner_short_after_long() {
  for (const Layout& l : {kBf16, kFp8, kNvfp4}) {
    const std::string at = l.label();
    const WalkPlane own = walk_plane(l, 0, kShortCap);
    check(own.slots == kShortCap && own.bytes == uint64_t(kShortCap) * l.row_all(),
          at + "short after long: the walk lays the session's planes out for its own kv_cap");
    const KvPlaneObject rec = object(l, size_t(kLongCap), granules(size_t(kLongCap) * l.row_all()));

    const KvPlaneFit live = fit_kv_plane(rec, kShortCap, l.plane_row, l.fp8, l.scale_row, false);
    check(live.need.empty() && live.slots == size_t(kLongCap), at + "short after long: the LIVE fit binds the record's");
    if (l.fp8) {
      const uint64_t scales_end = uint64_t(live.scale_off) + uint64_t(kShortCap) * l.scale_row;
      check(live.scale_off != own.scale_base && scales_end > own.bytes,
            at + "short after long: the LIVE fit's scales lie past the bytes the session's own manifests declare "
                 "(the counterexample)");
    } else {
      check(live.scale_off == 0 && own.scale_base == 0, at + "short after long: no scale plane to misplace");
    }

    const KvPlaneFit mine = fit_kv_plane_own(rec, own.slots, l.plane_row, l.fp8, l.scale_row);
    check(mine.need.empty() && mine.slots == size_t(kShortCap), at + "short after long: the own fit binds its slots");
    check(mine.scale_off == own.scale_base, at + "short after long: its scales where the walk puts them");
    check(uint64_t(mine.slots) * l.row_all() == own.bytes && own.bytes <= rec.va_bytes,
          at + "short after long: its bytes are its manifests', inside the key's VA");
    // Its use waits for its own manifest: the long record lays the fp8 scales elsewhere; binary16 rows are the same.
    check(kv_plane_live(rec.logical_bytes, mine.slots, l.plane_row, l.fp8, l.scale_row, false) == !l.fp8,
          at + "short after long: under the long record, only binary16 planes may be used");
    check(kv_plane_live(size_t(own.bytes), mine.slots, l.plane_row, l.fp8, l.scale_row, false),
          at + "short after long: under its own manifest, its planes may be used");
    if (l.fp8)
      check(has(kv_plane_live_need(rec.logical_bytes, mine.slots, l.plane_row, true, l.scale_row, false),
                "own 5152 slots"),
            at + "short after long: the refusal names its own slots");
  }
}

// A longer owner after a shorter one published: the record declares the short layout while the key's VA is the load's.
// The LIVE fit refused it ("at least" its slots); the own fit binds it; a VA one byte short of its own layout is still
// refused (a key's reservation never grows: nothing binds past it), whatever the record declares.
void owner_long_after_short() {
  for (const Layout& l : {kBf16, kFp8, kNvfp4}) {
    const std::string at = l.label();
    const WalkPlane own = walk_plane(l, 0, kLongCap);
    const size_t va = granules(size_t(kLongCap) * l.row_all());
    const KvPlaneObject rec = object(l, size_t(kShortCap), va);

    const KvPlaneFit live = fit_kv_plane(rec, kLongCap, l.plane_row, l.fp8, l.scale_row, false);
    check(has(live.need, "at least 8224 slots") && has(live.need, "declared 5152 slots"),
          at + "long after short: the LIVE fit refuses the VA that holds it (the counterexample)");

    const KvPlanesFit mine = fit_kv_planes_own(&rec, &rec, own.slots, l.plane_row, l.fp8, l.scale_row);
    check(mine.bound && mine.k.slots == size_t(kLongCap) && mine.k.scale_off == own.scale_base,
          at + "long after short: the own fit binds its own layout");
    check(!kv_plane_live(rec.logical_bytes, mine.k.slots, l.plane_row, l.fp8, l.scale_row, false),
          at + "long after short: no use under the short record (fewer slots than its own)");

    const size_t own_end = size_t(kLongCap) * l.row_all();
    const KvPlaneObject tight{rec.logical_bytes, own_end};
    check(fit_kv_plane_own(tight, own.slots, l.plane_row, l.fp8, l.scale_row).need.empty(),
          at + "long after short: VA exactly its own bytes binds");
    const KvPlaneObject short_va{rec.logical_bytes, own_end - 1};
    const KvPlanesFit refused = fit_kv_planes_own(&short_va, &rec, own.slots, l.plane_row, l.fp8, l.scale_row);
    check(!refused.bound && refused.part == 0 && has(refused.need, std::to_string(own_end) + " B of VA") &&
              has(refused.need, "1 B more than its key reserved"),
          at + "long after short: VA one byte short is refused, naming K");
    const KvPlanesFit v_short = fit_kv_planes_own(&rec, &short_va, own.slots, l.plane_row, l.fp8, l.scale_row);
    check(!v_short.bound && v_short.part == 1, at + "long after short: and naming V beside a K that fits");
  }
}

// A sliding-window cache: the ring the walk gives a bound session is window_ring_slots of its own rows_cap and kv_cap
// (the backend's swa_ring_slots), which another session's record need not state (another rows_cap).  The own fit binds
// the session's ring; its use needs exactly that ring.
void owner_ring() {
  constexpr int kWindow = 1024;
  for (const Layout& l : {kBf16, kFp8, kNvfp4}) {
    const std::string at = l.label();
    const WalkPlane own = walk_plane(l, kWindow, kShortCap);
    const int64_t ring = fi::op_sizing::window_ring_slots(kWindow, 0, kRowsCap, kWideRows, kShortCap);
    check(ring > 0 && own.slots == ring, at + "ring: the walk's ring is window_ring_slots of the session's own");
    const int64_t other = fi::op_sizing::window_ring_slots(kWindow, 0, 2048, kWideRows, kLongCap);
    check(other != ring, at + "ring: another session's rows_cap gives another ring");
    const KvPlaneObject rec = object(l, size_t(other), granules(size_t(std::max(other, ring)) * l.row_all()));
    const KvPlaneFit mine = fit_kv_plane_own(rec, ring, l.plane_row, l.fp8, l.scale_row);
    check(mine.need.empty() && mine.slots == size_t(ring) && mine.scale_off == own.scale_base,
          at + "ring: the own fit binds the session's ring");
    check(!kv_plane_live(rec.logical_bytes, mine.slots, l.plane_row, l.fp8, l.scale_row, true),
          at + "ring: no use under another ring, more slots or fewer");
    check(!kv_plane_live(size_t(ring - 1) * l.row_all(), mine.slots, l.plane_row, l.fp8, l.scale_row, true) &&
              !kv_plane_live(size_t(ring + 1) * l.row_all(), mine.slots, l.plane_row, l.fp8, l.scale_row, true),
          at + "ring: one slot either way refused");
    check(kv_plane_live(size_t(own.bytes), mine.slots, l.plane_row, l.fp8, l.scale_row, true),
          at + "ring: its own ring used");
  }
}

// kv_plane_live, case by case: the same slots always; more whole slots only binary16 linear; fewer never; bytes not
// whole slots never; no slot bytes never.
void live_table() {
  constexpr size_t kSlots = 64;
  for (const Layout& l : {kBf16, kFp8, kNvfp4}) {
    const size_t own = kSlots * l.row_all();
    check(kv_plane_live(own, kSlots, l.plane_row, l.fp8, l.scale_row, false), "live: the same slots");
    check(kv_plane_live(own + l.row_all(), kSlots, l.plane_row, l.fp8, l.scale_row, false) == !l.fp8,
          "live: one more slot only binary16");
    check(!kv_plane_live(own - l.row_all(), kSlots, l.plane_row, l.fp8, l.scale_row, false), "live: one fewer never");
    check(!kv_plane_live(own + 1, kSlots, l.plane_row, l.fp8, l.scale_row, false), "live: a ragged longer record never");
    check(!kv_plane_live(0, kSlots, l.plane_row, l.fp8, l.scale_row, false), "live: a record of no bytes never");
  }
  check(!kv_plane_live(0, 0, 0, false, 0, false), "live: no slot bytes never");
  check(!kv_plane_live(std::numeric_limits<size_t>::max(), std::numeric_limits<size_t>::max(), 2, false, 0, false),
        "live: slots past size_t never");
}

// The own fit's degenerate sizes: no slots, a slot of no bytes, slots past size_t.
void owner_degenerate() {
  const KvPlaneObject o = object(kFp8, kPositions);
  check(has(fit_kv_plane_own(o, 0, kFp8.plane_row, true, kFp8.scale_row).need, "at least one slot"),
        "own: no slots refused");
  check(has(fit_kv_plane_own(o, kPositions, 0, false, 0).need, "no byte"), "own: a 0 B slot refused");
  check(has(fit_kv_plane_own(o, std::numeric_limits<int64_t>::max(), kFp8.plane_row, true, kFp8.scale_row).need,
            "more bytes than size_t holds") ||
            has(fit_kv_plane_own(o, std::numeric_limits<int64_t>::max(), kFp8.plane_row, true, kFp8.scale_row).need,
                "B of VA"),
        "own: slots far past the VA refused, not wrapped");
  const KvPlanesFit none = fit_kv_planes_own(nullptr, nullptr, kPositions, kFp8.plane_row, true, kFp8.scale_row);
  check(!none.bound && none.need.empty(), "own: no K plane leaves the visit unbound");
  const KvPlanesFit no_v = fit_kv_planes_own(&o, nullptr, kPositions, kFp8.plane_row, true, kFp8.scale_row);
  check(!no_v.bound && no_v.part == 0 && has(no_v.need, "V plane"), "own: a K without a V refused");
}

// The spans a cache's first positions take of one plane object (kv_plane_spans): each stacked cache's rows from its
// layer's start (a drafter's layers, a layer's bytes apart), then a scaled cache's scales per layer from its scale
// plane's start (explicit scale_layer_bytes or derived from layer_bytes / plane_row).
void plane_spans() {
  using Spans = std::vector<std::pair<size_t, size_t>>;
  constexpr size_t kRow = 256, kSlots = 100, kUsed = 10;
  Spans out{{1, 1}};
  kv_plane_spans(3, kSlots * kRow, kUsed, kRow, 0, 0, out);
  check(out == Spans{{0, kUsed * kRow}, {kSlots * kRow, kUsed * kRow}, {2 * kSlots * kRow, kUsed * kRow}},
        "spans: each of three stacked caches' first positions, a layer apart");
  kv_plane_spans(1, kSlots * kFp8.plane_row, kUsed, kFp8.plane_row, kSlots * kFp8.plane_row, kFp8.scale_row, out);
  check(out == Spans{{0, kUsed * kFp8.plane_row}, {kSlots * kFp8.plane_row, kUsed * kFp8.scale_row}},
        "spans: an fp8 cache's data, then its scales from the scale plane's start");
  // Stacked scaled drafter caches (FP8 & NVFP4, 3 layers): 3 data spans followed by 3 scale spans, both with default
  // derived scale_layer_bytes and explicit scale_layer_bytes.
  for (const Layout& l : {kFp8, kNvfp4}) {
    const size_t dlb = kSlots * l.plane_row, slb = kSlots * l.scale_row, soff = 3 * dlb;
    const Spans want{{0, kUsed * l.plane_row},       {dlb, kUsed * l.plane_row},       {2 * dlb, kUsed * l.plane_row},
                     {soff, kUsed * l.scale_row},    {soff + slb, kUsed * l.scale_row},
                     {soff + 2 * slb, kUsed * l.scale_row}};
    kv_plane_spans(3, dlb, kUsed, l.plane_row, soff, l.scale_row, out);
    check(out == want, std::string(l.label()) + "spans: 3 stacked scaled layers emit 3 data + 3 scale spans (derived)");
    kv_plane_spans(3, dlb, kUsed, l.plane_row, soff, l.scale_row, out, slb);
    check(out == want, std::string(l.label()) + "spans: 3 stacked scaled layers emit 3 data + 3 scale spans (explicit)");
    // Stacked own-layout fit & live check (slots = layers * cap, ring = true as own_planes checks stacked caches).
    const size_t total_slots = 3 * kSlots;
    const KvPlaneObject rec = object(l, total_slots, granules(total_slots * l.row_all()));
    const KvPlanesFit fit = fit_kv_planes_own(&rec, &rec, int64_t(total_slots), l.plane_row, true, l.scale_row);
    check(fit.bound && fit.k.slots == total_slots && fit.k.scale_off == soff,
          std::string(l.label()) + "stacked own fit: scale plane sits after all 3 layers' data");
    check(kv_plane_live(rec.logical_bytes, total_slots, l.plane_row, true, l.scale_row, true) &&
              !kv_plane_live(rec.logical_bytes + l.row_all(), total_slots, l.plane_row, true, l.scale_row, true),
          std::string(l.label()) + "stacked own live: requires exact total slots");
  }
  kv_plane_spans(2, kSlots * kRow, kUsed, kRow, 0, kFp8.scale_row, out);
  check(out.size() == 2, "spans: no scale plane without its offset");
  kv_plane_spans(2, kSlots * kRow, 0, kRow, 0, 0, out);
  check(out.empty(), "spans: none for no position");
  kv_plane_spans(2, kSlots * kRow, kUsed, 0, 0, 0, out);
  check(out.empty(), "spans: none for a row of no bytes");
}

}  // namespace

int main() {
  short_by_one_refused();
  equal_bound();
  more_bound();
  ring_exact();
  missing_planes();
  degenerate_sizes();
  owner_short_after_long();
  owner_long_after_short();
  owner_ring();
  live_table();
  owner_degenerate();
  plane_spans();
  return flyx::test::finish("kv_plane_fit_test");
}
