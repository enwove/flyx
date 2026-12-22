// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Where a paged K/V plane or ShortConv window range lives between passes, and where a restore writes it
// (backends/cuda/runtime/paged/paged_home.h), on a host model of one ObjectTable object: device pages that may be
// unmapped, a host backing with its committed ranges (host_valid), and the decode publish's replay of those ranges onto
// the pinned pages (bind_paged_kv).  The model applies the rules as bind_kv.cpp's paged_move, paged_fill_host_window and
// paged_zero_host_valid do, on real bytes:
//   - an unmapped plane's committed host copy is what a save reads, and a restore into it (positive length, non-zero
//     bytes) is what the next pull and the publish's replay give back;
//   - a mapped plane is read from the device even beside an older host copy, and a restore leaves no older copy to be
//     replayed over the restored device bytes;
//   - a range with neither home is refused before any byte moves (the save's and a delta load's prefix);
//   - what a pass with no matching plan held directly -- an FP8 plane's scales from their offset too -- is what a
//     publish that keeps the state saves, whole (paged_direct_ranges);
//   - an unmapped window restored into one round slot is whole afterwards (the other slots the zero state), and a reset
//     turns a committed window copy into the zero state without dropping it.
// And the sparse KV homes SparseKvFetcher shares between Strata's pageable layers and a QSA layer's page-locked home
// (backends/cuda/runtime/paged/sparse_kv_plan.h):
//   - a span of positions moves run by run through the device cells KvRef::slot_of gives (Strata's tail ring after its
//     device part, QSA's sink, slots and ring), every position into its own cell, no run across the sink or the wrap,
//     none before a home's origin; a home and its cells round-trip byte for byte; a packed QSA checkpoint's exact
//     window moves as the copies its hand walk issued, from the window's first position;
//   - the tier a home is in (pageable wins over in place);
//   - each byte layout is one count for the dry sizing and the allocation (page gather head and drains, the fetcher's
//     tail ring, a QSA home, the QSA staging), and a QSA checkpoint follows the cache's own device part, never the
//     sequence's scalar, in both directions the scalar errs;
//   - a QSA layer's group and keep are the planner's grouped_indexer_of_budget spec (sink, windows, an unwhole budget
//     no selection), and the pinned split quotes the page gather's laid-out head while the packed count stays the gate;
//   - a QSA wide pass's staging schedule is the stage lane's calendar: two layers in flight, each copy after the layer
//     that last held its slot, the same items, slots and waits the two-slot ring issued;
//   - each home's KvIndexerTraits: Strata rebuildable, QSA not; host and device bytes as the allocations count them,
//     the same for the same rows in either home; the shadow check and the budget query by indexer.
// No GPU.
#include "backends/cuda/runtime/paged/paged_home.h"
#include "backends/cuda/runtime/paged/sparse_kv_plan.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tests/common/check.h"

using flyx::test::check;
using namespace flyx::cuda::paged;

namespace {

using Ranges = std::vector<std::pair<size_t, size_t>>;

void add_range(Ranges& r, size_t b, size_t e) {  // as ObjectTable::add_host_valid_range: sorted, disjoint, merged
  r.push_back({b, e});
  std::sort(r.begin(), r.end());
  Ranges out;
  for (const auto& iv : r) {
    if (!out.empty() && iv.first <= out.back().second) out.back().second = std::max(out.back().second, iv.second);
    else out.push_back(iv);
  }
  r.swap(out);
}

bool covered(const Ranges& r, size_t b, size_t e) { return paged_uncovered(r, b, e).empty(); }

// One object: its device pages (mapped or not) and its host backing (made on demand, as ensure_host_backing_range).
struct Object {
  std::vector<uint8_t> device;
  bool mapped = false;
  std::vector<uint8_t> host;  // empty: no host backing
  Ranges host_valid;

  explicit Object(size_t bytes) : device(bytes, 0xEE) {}
  PagedHome home(size_t off, size_t n) const {
    return paged_home(mapped, !host.empty() && covered(host_valid, off, off + n));
  }
  void ensure_host() {
    if (host.empty()) host.assign(device.size(), 0xCD);  // fresh pages: garbage until written
  }
  // bind_kv.cpp paged_move
  bool save(size_t off, uint8_t* out, size_t n) const {
    switch (home(off, n)) {
      case PagedHome::device: std::copy_n(device.data() + off, n, out); return true;
      case PagedHome::host: std::copy_n(host.data() + off, n, out); return true;
      case PagedHome::none: return false;
    }
    return false;
  }
  void load(size_t off, const uint8_t* in, size_t n) {
    const PagedLoadTargets to = paged_load_targets(mapped, !host_valid.empty() && !host.empty());
    if (to.device) std::copy_n(in, n, device.data() + off);
    if (to.host) {
      ensure_host();
      std::copy_n(in, n, host.data() + off);
      add_range(host_valid, off, off + n);
    }
  }
  // bind_kv.cpp paged_fill_host_window, paged_zero_host_valid
  void fill_window(size_t lo, size_t hi) {
    ensure_host();
    for (const auto& [b, e] : paged_uncovered(host_valid, lo, hi))
      std::fill(host.begin() + b, host.begin() + e, uint8_t(0));
    add_range(host_valid, lo, hi);
  }
  void zero_valid(size_t lo, size_t hi) {
    for (const auto& [b, e] : host_valid) {
      const size_t from = std::max(b, lo), to = std::min(e, hi);
      if (from < to) std::fill(host.begin() + from, host.begin() + to, uint8_t(0));
    }
  }
  // A streamed pass's pull: the committed host copy, refused where there is none (StepExecutor::issue_pull).
  bool pull(size_t off, size_t n, std::vector<uint8_t>* out) const {
    if (host.empty() || !covered(host_valid, off, off + n)) return false;
    out->assign(host.begin() + off, host.begin() + off + n);
    return true;
  }
  // A decode publish pinning the object: the committed ranges onto the pages, then dropped (bind_paged_kv).
  void publish_resident() {
    mapped = true;
    for (const auto& [b, e] : host_valid) std::copy(host.begin() + b, host.begin() + e, device.begin() + b);
    host_valid.clear();
  }
};

std::vector<uint8_t> pattern(size_t n, uint8_t seed) {
  std::vector<uint8_t> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = uint8_t(seed + 7 * i + (i >> 5));  // non-zero, position-dependent
  for (auto& b : v)
    if (b == 0) b = 1;
  return v;
}

constexpr size_t kRow = 96;    // a position's K (or V) bytes
constexpr size_t kSlots = 64;  // the plane's positions
constexpr size_t kScaleOff = kSlots * kRow;
constexpr size_t kScaleRow = 8;  // fp8 scales a position
constexpr size_t kBytes = kScaleOff + kSlots * kScaleRow;

void rules() {
  check(paged_home(true, true) == PagedHome::device, "mapped pages are the home even beside a host copy");
  check(paged_home(false, true) == PagedHome::host, "unmapped: the committed host copy");
  check(paged_home(false, false) == PagedHome::none, "neither: no home");
  check(paged_load_targets(true, false).device && !paged_load_targets(true, false).host,
        "a mapped range with no host copy: the device only");
  check(paged_load_targets(true, true).device && paged_load_targets(true, true).host,
        "a mapped range beside a host copy: both (no older copy left to replay)");
  check(!paged_load_targets(false, false).device && paged_load_targets(false, false).host,
        "an unmapped range: the host copy the next pass pulls");
  const Ranges v{{10, 20}, {30, 40}};
  check(paged_uncovered(v, 0, 50) == Ranges{{0, 10}, {20, 30}, {40, 50}}, "uncovered: the gaps and both ends");
  check(paged_uncovered(v, 12, 18).empty(), "uncovered: none inside one range");
  check(paged_uncovered(v, 15, 35) == Ranges{{20, 30}}, "uncovered: across two ranges");
  check(paged_uncovered({}, 4, 9) == Ranges{{4, 9}}, "uncovered: all of it with nothing valid");
  check(paged_uncovered(v, 7, 7).empty(), "uncovered: an empty range");
}

// A snapshot of positions [0, pos) of one fp8 plane: data then scales, as snapshot_parts routes them.
struct Snap {
  std::vector<uint8_t> bytes;
  int pos = 0;
};
bool save_plane(const Object& o, int begin, int pos, Snap* out) {
  const size_t d0 = size_t(begin) * kRow, dn = size_t(pos - begin) * kRow;
  const size_t s0 = kScaleOff + size_t(begin) * kScaleRow, sn = size_t(pos - begin) * kScaleRow;
  if (o.home(d0, dn) == PagedHome::none || o.home(s0, sn) == PagedHome::none) return false;  // refused before a byte
  out->bytes.assign(dn + sn, 0);
  out->pos = pos;
  return o.save(d0, out->bytes.data(), dn) && o.save(s0, out->bytes.data() + dn, sn);
}
bool load_plane(Object& o, int begin, const Snap& snap) {
  if (begin > 0) {  // a delta keeps [0, begin): it must live somewhere
    if (o.home(0, size_t(begin) * kRow) == PagedHome::none ||
        o.home(kScaleOff, size_t(begin) * kScaleRow) == PagedHome::none)
      return false;
  }
  const size_t dn = size_t(snap.pos - begin) * kRow, sn = size_t(snap.pos - begin) * kScaleRow;
  o.load(size_t(begin) * kRow, snap.bytes.data(), dn);
  o.load(kScaleOff + size_t(begin) * kScaleRow, snap.bytes.data() + dn, sn);
  return true;
}

// An OWNER before its own plan: the planes unmapped, the prompt's K/V committed on the host by its passes.
void unmapped_round_trip() {
  const int pos = 37;
  Object o(kBytes);
  o.ensure_host();
  const auto data = pattern(size_t(pos) * kRow, 3), scales = pattern(size_t(pos) * kScaleRow, 101);
  std::copy(data.begin(), data.end(), o.host.begin());
  std::copy(scales.begin(), scales.end(), o.host.begin() + kScaleOff);
  add_range(o.host_valid, 0, data.size());
  add_range(o.host_valid, kScaleOff, kScaleOff + scales.size());
  Snap snap;
  check(save_plane(o, 0, pos, &snap), "unmapped: a save of 37 positions reads the committed host copy");
  check(std::equal(data.begin(), data.end(), snap.bytes.begin()) &&
            std::equal(scales.begin(), scales.end(), snap.bytes.begin() + data.size()),
        "unmapped: the saved bytes are the plane's data and its fp8 scales, from the scale plane's offset");

  Object fresh(kBytes);  // a new owner: its claim cleared the host ranges, no host backing yet
  check(load_plane(fresh, 0, snap), "unmapped: a whole load into a fresh owner's planes");
  check(!fresh.mapped && covered(fresh.host_valid, 0, data.size()) &&
            covered(fresh.host_valid, kScaleOff, kScaleOff + scales.size()),
        "unmapped: the load committed the data and scale ranges on the host");
  std::vector<uint8_t> pulled;
  check(fresh.pull(0, data.size(), &pulled) && pulled == data, "unmapped: the next pass pulls the restored K/V");
  check(fresh.pull(kScaleOff, scales.size(), &pulled) && pulled == scales, "unmapped: and the restored scales");
  check(std::all_of(fresh.device.begin(), fresh.device.end(), [](uint8_t b) { return b == 0xEE; }),
        "unmapped: no device byte written");
  fresh.publish_resident();
  check(std::equal(data.begin(), data.end(), fresh.device.begin()) &&
            std::equal(scales.begin(), scales.end(), fresh.device.begin() + kScaleOff),
        "unmapped: a decode publish's replay puts the restored bytes on the pinned pages");
  Snap again;
  check(save_plane(fresh, 0, pos, &again) && again.bytes == snap.bytes, "unmapped: saved again, the same snapshot");
}

// A decode plan pins the planes; a stale host copy (a previous position's write-back) sits beside them.
void mapped_beside_stale_host() {
  const int pos = 21;
  Object o(kBytes);
  o.mapped = true;
  const auto live = pattern(size_t(pos) * kRow, 9), live_sc = pattern(size_t(pos) * kScaleRow, 77);
  std::copy(live.begin(), live.end(), o.device.begin());
  std::copy(live_sc.begin(), live_sc.end(), o.device.begin() + kScaleOff);
  o.ensure_host();
  const auto stale = pattern(size_t(pos) * kRow, 200);
  std::copy(stale.begin(), stale.end(), o.host.begin());
  add_range(o.host_valid, 0, stale.size());
  Snap snap;
  check(save_plane(o, 0, pos, &snap) && std::equal(live.begin(), live.end(), snap.bytes.begin()),
        "mapped: a save reads the device's bytes, never the older host copy");

  std::fill(o.device.begin(), o.device.end(), uint8_t(0x55));  // the rounds moved on
  check(load_plane(o, 0, snap), "mapped: a load");
  check(std::equal(live.begin(), live.end(), o.device.begin()), "mapped: the device holds the restored bytes");
  o.publish_resident();  // a later publish replays what the host holds
  check(std::equal(live.begin(), live.end(), o.device.begin()) &&
            std::equal(live_sc.begin(), live_sc.end(), o.device.begin() + kScaleOff),
        "mapped: the replay after it leaves the restored bytes (the older host copy was overwritten too)");
}

void refusals() {
  const int pos = 12;
  Object o(kBytes);  // unmapped, nothing committed: a fresh owner's planes before any pass
  Snap snap;
  check(!save_plane(o, 0, pos, &snap) && snap.bytes.empty(), "no home: a save refuses before a byte moves");
  o.ensure_host();
  add_range(o.host_valid, 0, size_t(pos) * kRow);  // data committed, scales not
  check(!save_plane(o, 0, pos, &snap), "no home for the scales: refused, not a partial snapshot");

  Object src(kBytes);
  src.mapped = true;
  const auto d = pattern(kBytes, 5);
  std::copy(d.begin(), d.end(), src.device.begin());
  Snap delta;
  check(save_plane(src, 8, 20, &delta), "a delta snapshot from 8");
  Object dst(kBytes);  // its [0, 8) nowhere
  const auto before = dst.host;
  check(!load_plane(dst, 8, delta), "a delta whose kept prefix has no home: refused");
  check(dst.host == before && dst.host_valid.empty() && !dst.mapped, "the refused delta wrote nothing");
  dst.ensure_host();
  std::copy(d.begin(), d.begin() + 8 * kRow, dst.host.begin());
  std::copy(d.begin() + kScaleOff, d.begin() + kScaleOff + 8 * kScaleRow, dst.host.begin() + kScaleOff);
  add_range(dst.host_valid, 0, 8 * kRow);
  add_range(dst.host_valid, kScaleOff, kScaleOff + 8 * kScaleRow);
  check(load_plane(dst, 8, delta), "the delta with its prefix committed on the host");
  std::vector<uint8_t> pulled;
  check(dst.pull(0, 20 * kRow, &pulled) && std::equal(pulled.begin(), pulled.end(), d.begin()),
        "the pass after it pulls [0, 20): the kept prefix and the delta, in order");
}

// A ShortConv window of 4 round slots: an unmapped restore into slot 2, then a reset.
void window() {
  constexpr size_t kSlot = 48, kWin = 4 * kSlot, kSl = 2;
  Object w(kWin);
  const auto state = pattern(kSlot, 41);
  w.fill_window(0, kWin);  // the load's preparation (the round slot unmapped)
  w.load(kSl * kSlot, state.data(), kSlot);
  std::vector<uint8_t> pulled;
  check(w.pull(0, kWin, &pulled), "window: a restore into one slot leaves the whole window pullable");
  check(std::equal(state.begin(), state.end(), pulled.begin() + kSl * kSlot), "window: its slot holds the state");
  check(std::all_of(pulled.begin(), pulled.begin() + kSl * kSlot, [](uint8_t b) { return b == 0; }) &&
            std::all_of(pulled.begin() + (kSl + 1) * kSlot, pulled.end(), [](uint8_t b) { return b == 0; }),
        "window: the other slots the zero state, never fresh pages' garbage");

  Object old(kWin);  // a previous owner's committed history in slots 0..1
  old.ensure_host();
  const auto hist = pattern(2 * kSlot, 13);
  std::copy(hist.begin(), hist.end(), old.host.begin());
  add_range(old.host_valid, 0, 2 * kSlot);
  old.zero_valid(0, kWin);  // the claim's / reset's zeroing
  check(covered(old.host_valid, 0, 2 * kSlot) && !covered(old.host_valid, 0, kWin),
        "reset: the committed ranges stay committed, nothing more is made valid");
  check(old.pull(0, 2 * kSlot, &pulled) &&
            std::all_of(pulled.begin(), pulled.end(), [](uint8_t b) { return b == 0; }),
        "reset: a pull of the window reads the zero state, not the previous history");
  check(std::all_of(old.host.begin() + 2 * kSlot, old.host.end(), [](uint8_t b) { return b == 0xCD; }),
        "reset: bytes outside the committed ranges untouched");
  old.publish_resident();
  check(std::all_of(old.device.begin(), old.device.begin() + 2 * kSlot, [](uint8_t b) { return b == 0; }),
        "reset: a decode publish replays zeros, not the history");
}

// ---- sparse KV homes (sparse_kv_plan.h) --------------------------------------------------------------------------
// KvRef's cells as the kernels address them (kernels/launchers/kv.cuh KvRef::slot_of), for a host-only test.
struct Cells {
  int ring = 0, sink = 0, ring_pad = 0;
  int slot_of(int pos) const {
    if (ring <= 0 || pos < sink) return pos;
    const int base = sink + ring_pad;
    return base + (pos - sink) % (ring - base);
  }
};

struct Run {
  int pos, cell, count;
};
std::vector<Run> runs_of(const Cells& c, int lo, int hi) {
  std::vector<Run> out;
  for_each_cell_run(c, lo, hi, [&](int p, int cell, int n) { out.push_back({p, cell, n}); });
  return out;
}

// Runs that cover [lo, hi) in order, every position in its own cell, none across the sink or the ring's end.
bool runs_exact(const Cells& c, int lo, int hi, const std::vector<Run>& runs) {
  int next = lo;
  for (const Run& r : runs) {
    if (r.pos != next || r.count <= 0) return false;
    for (int i = 0; i < r.count; ++i)
      if (c.slot_of(r.pos + i) != r.cell + i) return false;
    if (c.ring > 0 && r.pos < c.sink && r.pos + r.count > c.sink) return false;
    if (c.ring > 0 && r.cell + r.count > c.ring) return false;
    next += r.count;
  }
  return next == hi || (lo >= hi && runs.empty());
}

// A move between a home and its cells as move_home_rows makes it (run by run, from home_move_lo), on host bytes.
void move_rows(const SparseKvHome& h, const Cells& c, std::vector<uint8_t>& cells, int lo, int hi, bool to_host) {
  lo = home_move_lo(h, lo);
  if (lo >= hi) return;
  for_each_cell_run(c, lo, hi, [&](int p, int cell, int n) {
    uint8_t* dev = cells.data() + size_t(cell) * h.row;
    uint8_t* host = h.k + h.at(p);
    if (to_host) std::copy_n(dev, size_t(n) * h.row, host);
    else std::copy_n(host, size_t(n) * h.row, dev);
  });
}

void sparse_cell_runs() {
  // Strata's pageable layer (KvBuf::ref()): 1000 positions on the device, the tail ring after a pad cell, 512 slots.
  const int dp = 1000, base = dp + 1, tail = 512;
  const Cells strata{base + tail, dp, base - dp};
  for (const auto& [lo, hi] : {std::pair{dp, dp + 1}, std::pair{dp, dp + tail}, std::pair{dp + 7, dp + 3 * tail + 9},
                               std::pair{dp + 500, dp + 530}, std::pair{2000, 2000}}) {
    const std::vector<Run> r = runs_of(strata, lo, hi);
    check(runs_exact(strata, lo, hi, r), "strata: runs of [" + std::to_string(lo) + ", " + std::to_string(hi) +
                                             ") cover it, each position in its slot_of cell, none across the wrap");
  }
  {
    const std::vector<Run> r = runs_of(strata, dp + 500, dp + 530);
    check(r.size() == 2 && r[0].count == 12 && r[1].cell == base,
          "strata: a span across the tail ring's end splits at it and goes on from the ring's first cell");
    check(strata.slot_of(dp + 500) + 30 > strata.ring,
          "strata: (the case wraps: one copy of the whole span would write past the ring)");
  }
  // QSA's cells (KvBuf::ref() with qsa_host()): sink 72 in place, 64 slots of group 8, a ring of 200 after them.
  const int sink = 72, pad = 64 * 8, ring_tail = 200;
  const Cells qsa{sink + pad + ring_tail, sink, pad};
  for (const auto& [lo, hi] : {std::pair{0, 72}, std::pair{0, 1000}, std::pair{60, 90}, std::pair{71, 73},
                               std::pair{272, 873}}) {
    const std::vector<Run> r = runs_of(qsa, lo, hi);
    check(runs_exact(qsa, lo, hi, r), "qsa: runs of [" + std::to_string(lo) + ", " + std::to_string(hi) +
                                          ") cover it, each position in its slot_of cell, none across sink or wrap");
  }
  {
    const std::vector<Run> r = runs_of(qsa, 60, 90);
    check(r.size() == 2 && r[0].count == 12 && r[0].cell == 60 && r[1].cell == sink + pad,
          "qsa: a span across the sink: the sink's cells in place, then the ring's first cell (the slots skipped)");
  }
  // A home and its cells round-trip byte for byte, for either home; a Strata home holds nothing below its origin.
  constexpr size_t kRowB = 4;
  for (const bool is_qsa : {false, true}) {
    const Cells& c = is_qsa ? qsa : strata;
    const int origin = is_qsa ? 0 : dp, cap = is_qsa ? 1200 : dp + 2048;
    std::vector<uint8_t> home_bytes(size_t(cap - origin) * kRowB), cells(size_t(c.ring) * kRowB, 0);
    for (size_t i = 0; i < home_bytes.size(); ++i) home_bytes[i] = uint8_t(1 + (i * 131 + (i >> 7)) % 251);
    SparseKvHome h;
    h.k = home_bytes.data();
    h.row = kRowB;
    h.origin = origin;
    h.tier = is_qsa ? home_tier(false, true) : home_tier(true, false);
    const int hi = cap - 3, lo = hi - (is_qsa ? ring_tail : tail);  // the window a reload (resync) puts back
    move_rows(h, c, cells, lo, hi, /*to_host=*/false);
    bool cells_ok = true;
    for (int p = lo; p < hi; ++p)
      cells_ok = cells_ok && std::equal(cells.begin() + size_t(c.slot_of(p)) * kRowB,
                                        cells.begin() + size_t(c.slot_of(p) + 1) * kRowB, h.k + h.at(p));
    check(cells_ok, std::string(is_qsa ? "qsa" : "strata") + ": a reload puts each position's row in its cell");
    std::vector<uint8_t> back(home_bytes.size(), 0);
    SparseKvHome h2 = h;
    h2.k = back.data();
    move_rows(h2, c, cells, lo, hi, /*to_host=*/true);
    check(std::equal(back.begin() + std::ptrdiff_t(h.at(lo)), back.begin() + std::ptrdiff_t(h.at(hi)),
                     home_bytes.begin() + std::ptrdiff_t(h.at(lo))),
          std::string(is_qsa ? "qsa" : "strata") + ": a flush writes the same rows back, in their places");
  }
  SparseKvHome strata_home;
  strata_home.origin = dp;
  check(home_move_lo(strata_home, 0) == dp && home_move_lo(strata_home, dp + 5) == dp + 5,
        "strata: a move never touches positions before the device part's end (the home starts there)");
  SparseKvHome qsa_home;
  check(home_move_lo(qsa_home, 0) == 0, "qsa: the home holds every position, the sink's included");
}

// A packed QSA layer's checkpoint (runner.cpp copy_checkpoint_state): its exact window [win_lo, pos) as a home of
// origin win_lo moves through the same copies the hand walk it replaced issued (a ring slot sink + slots * group +
// (p - sink) % tail, a chunk up to the ring's end), its rows and scales a position each from the checkpoint's first.
void sparse_qsa_checkpoint_window() {
  const int sink = 72, group = 8, slots = 64, tail = 200, exact = 8 * group, nkv = 2;
  const int ring_base = sink + slots * group;
  const Cells qsa{ring_base + tail, sink, slots * group};
  constexpr size_t kRowB = 4;
  for (const int pos : {sink + 1, sink + exact, sink + exact + 5, sink + tail - 10, sink + tail + 30,
                        sink + 3 * tail + 7, 5000}) {
    const int win_lo = std::max(sink, pos - exact), win_n = pos - win_lo;
    std::vector<Run> want;  // the hand walk's copies
    for (int done = 0; done < win_n;) {
      const int p = win_lo + done, off = (p - sink) % tail, chunk = std::min(win_n - done, tail - off);
      want.push_back({p, ring_base + off, chunk});
      done += chunk;
    }
    SparseKvHome h;
    h.row = kRowB;
    h.nkv = nkv;
    h.origin = win_lo;
    const std::vector<Run> got = runs_of(qsa, home_move_lo(h, win_lo), pos);
    bool same = got.size() == want.size();
    for (size_t i = 0; same && i < got.size(); ++i)
      same = got[i].pos == want[i].pos && got[i].cell == want[i].cell && got[i].count == want[i].count &&
             h.at(got[i].pos) == size_t(got[i].pos - win_lo) * kRowB &&
             h.scale_at(got[i].pos) == size_t(got[i].pos - win_lo) * size_t(nkv);
    check(same, "qsa checkpoint at " + std::to_string(pos) +
                    ": the shared runs are the hand walk's copies, rows and scales from the window's first position");
    // A save then a restore into cleared cells gives every window position's row back in its slot_of cell.
    std::vector<uint8_t> cells(size_t(qsa.ring) * kRowB, 0), ckp(size_t(exact) * kRowB, 0);
    for (int p = win_lo; p < pos; ++p)
      for (size_t b = 0; b < kRowB; ++b) cells[size_t(qsa.slot_of(p)) * kRowB + b] = uint8_t(1 + (p * 5 + b) % 251);
    const std::vector<uint8_t> saved_cells = cells;
    h.k = ckp.data();
    move_rows(h, qsa, cells, win_lo, pos, /*to_host=*/true);
    std::fill(cells.begin(), cells.end(), uint8_t(0));
    move_rows(h, qsa, cells, win_lo, pos, /*to_host=*/false);
    bool back = true;
    for (int p = win_lo; p < pos; ++p)
      back = back && std::equal(cells.begin() + std::ptrdiff_t(size_t(qsa.slot_of(p)) * kRowB),
                                cells.begin() + std::ptrdiff_t(size_t(qsa.slot_of(p) + 1) * kRowB),
                                saved_cells.begin() + std::ptrdiff_t(size_t(qsa.slot_of(p)) * kRowB));
    check(back, "qsa checkpoint at " + std::to_string(pos) + ": a save and a restore round-trip the exact window");
  }
}

void sparse_tiers() {
  using flyx::interfaces::SparseKvTier;
  check(home_tier(true, false) == SparseKvTier::pageable_staged &&
            home_tier(true, true) == SparseKvTier::pageable_staged,
        "tier: a pageable home is staged through the tail ring and bounce, never read in place");
  check(home_tier(false, true) == SparseKvTier::pinned_zero_copy,
        "tier: page-locked memory read in place (a QSA home, Strata's pinned part or a host_read object)");
  check(home_tier(false, false) == SparseKvTier::vram, "tier: else the device");
}

void sparse_bytes_one_count() {
  // The page gather's head, as the four counts had it each (alloc_state's buffers, its worst-case reservation, the
  // fetcher's estimate and its allocation).
  const size_t misses = 16 * 4 * 512;
  const int hd = 256, elem = 1;
  const PageGatherLayout g = page_gather_layout(misses, hd, elem);
  const size_t req = sparse_align(misses * sizeof(flyx::kv_storage::PageGatherReq));
  const size_t bkv = sparse_align(misses * 4 * size_t(hd) * size_t(elem));
  const size_t bsc = sparse_align(misses * 4 * sizeof(float));
  check(g.req == 0 && g.cnt == req && g.bounce_kv == req + 256 && g.bounce_scale == req + 256 + bkv &&
            g.drains_at == req + 256 + bkv + bsc,
        "gather: requests, the count's word, bounce rows, bounce scales, each 256-aligned, in that order");
  check(g.req % 256 == 0 && g.cnt % 256 == 0 && g.bounce_kv % 256 == 0 && g.bounce_scale % 256 == 0,
        "gather: every part starts 256-aligned");
  // A drain: kRing (8) entries of wide_rows rows of K, of V, and an FP8 cache's scales.
  const size_t row = 4 * 256;
  const PageDrainBytes d8 = page_drain_bytes(8, 64, row, 4, true), d16 = page_drain_bytes(8, 64, 2 * row, 4, false);
  check(d8.kv == sparse_align(8 * 64 * row) && d8.scale == sparse_align(8 * 64 * 4 * sizeof(float)) &&
            d8.total() == 2 * d8.kv + 2 * d8.scale,
        "drain: K and V planes and an FP8 cache's scales");
  check(d16.scale == 0 && d16.total() == 2 * d16.kv, "drain: a binary16 cache has no scales");
  // The fetcher's dry estimate (the widest layer's dims for each) covers what a bind of the same rows lays out.
  const int layers = 3;
  const size_t est = g.drains_at + layers * page_drain_bytes(8, 64, row, 4, true).total();
  size_t live = g.drains_at;
  for (const size_t r : {row, row / 2, row}) live += page_drain_bytes(8, 64, r, 4, true).total();
  check(live <= est, "estimate: a bind of the round's rows lays out no more than the dry estimate counted");
  const size_t wider = page_gather_layout(misses * 2, hd, elem).drains_at + layers * d8.total();
  check(wider > est, "estimate: a bind of more rows than the dry count's needs more (the dry count is per rows)");
  // The fetcher's tail ring.
  const TailRingBytes t = tail_ring_bytes(512, row, 4, true);
  check(t.kv == sparse_align(512 * row) && t.scale == sparse_align(512 * 4 * sizeof(float)) &&
            t.total() == 2 * t.kv + 2 * t.scale,
        "tail ring: K and V slots and their scales, one count for the estimate and the ring");
  // A QSA home: what host_alloc takes for each part is what the pinned budget's split counts.
  const int cap = 1 << 16, nkv = 4, qhd = 128;
  const QsaHomeBytes exact16 = qsa_home_bytes(cap, nkv * qhd * 2, nkv * qhd * 2, nkv, false);
  const QsaHomeBytes exact8 = qsa_home_bytes(cap, nkv * qhd, nkv * qhd, nkv, true);
  const QsaHomeBytes q4 = qsa_home_bytes(cap, nkv * (qhd / 32) * 18, nkv * (qhd / 32) * 18, nkv, false);
  check(exact16.k == size_t(cap) * nkv * qhd * 2 && exact16.scale_floats == 0 &&
            exact16.pinned() == 2 * flyx::cuda::checkpoint_align(exact16.k),
        "qsa home: an exact binary16 store, K and V rows of every position");
  check(exact8.scale_floats == size_t(cap) * nkv &&
            exact8.pinned() == 2 * flyx::cuda::checkpoint_align(exact8.k) +
                                   2 * flyx::cuda::checkpoint_align(exact8.scale_floats * sizeof(float)),
        "qsa home: an FP8 store adds K's and V's scales");
  check(q4.pinned() < exact16.pinned(), "qsa home: a packed q4_0 store's rows are its own, fewer bytes");
  // The QSA staging: the parts placed where the dry count counted them.
  const size_t kv_b = 1000 * 512, sc_b = 1000 * 4 * sizeof(float), enc_b = 8192 * 72, map_b = 300 * sizeof(int);
  const QsaStageLayout two = qsa_stage_layout(2, kv_b, sc_b, enc_b, enc_b, map_b);
  const size_t per_slot = 2 * sparse_align(kv_b) + 2 * sparse_align(sc_b) + 2 * sparse_align(enc_b);
  check(two.k[0] == 0 && two.v[0] == sparse_align(kv_b) && two.k[1] == per_slot && two.map == 2 * per_slot &&
            two.bytes == 2 * per_slot + sparse_align(map_b),
        "qsa stage: each slot's K, V, scales and encoded chunks, then the map; bytes what the dry count says");
  const QsaStageLayout bare = qsa_stage_layout(1, kv_b, 0, 0, 0, map_b);
  check(bare.ks[0] == QsaStageLayout::kNoPart && bare.enc_k[0] == QsaStageLayout::kNoPart &&
            bare.k[1] == QsaStageLayout::kNoPart && bare.map == 2 * sparse_align(kv_b),
        "qsa stage: a binary16 exact store on one slot: no scales, no encoded chunks, no second slot");
}

// materialize_from_pageable's device staging (materialize_staging_bytes): the chunk a span takes, the bytes a chunk
// lays out (as the fetcher's temporary cudaMalloc counted them), and the one buffer at the session's capacity that the
// dry quote counts and every later span and layer of no wider dims reuses.
void sparse_materialize_staging() {
  // Chunks: Strata's 16-position tiles, at most kMaterializeChunk, none for an empty or negative span.
  check(materialize_chunk_positions(0) == 0 && materialize_chunk_positions(-7) == 0,
        "materialize: an empty span takes no chunk");
  check(materialize_chunk_positions(1) == 16 && materialize_chunk_positions(16) == 16 &&
            materialize_chunk_positions(17) == 32,
        "materialize: a span rounds up to whole 16-position tiles");
  check(materialize_chunk_positions(kMaterializeChunk) == kMaterializeChunk &&
            materialize_chunk_positions(kMaterializeChunk + 1) == kMaterializeChunk &&
            materialize_chunk_positions(INT32_MAX) == kMaterializeChunk,
        "materialize: a chunk never passes kMaterializeChunk positions, even at INT32_MAX (no overflow)");
  // Bytes: K and V rows and an FP8 cache's scales, each 256-aligned, as the old per-call allocation took them.
  const int nkv = 4;
  const size_t row8 = size_t(nkv) * 256;  // FP8: 1 byte an element
  const MaterializeStagingBytes f8 = materialize_staging_bytes(4096, row8, nkv, true);
  check(f8.kv == sparse_align(4096 * row8) && f8.scale == sparse_align(4096 * nkv * sizeof(float)) &&
            f8.total() == 2 * f8.kv + 2 * f8.scale,
        "materialize: FP8 K, V and their scales");
  check(f8.total() == 8 * 1024 * 1024 + 128 * 1024, "materialize: a 4096-position FP8 chunk of 4x256 is 8.125 MiB");
  const MaterializeStagingBytes b16 = materialize_staging_bytes(4096, 2 * row8, nkv, false);
  check(b16.scale == 0 && b16.total() == 2 * sparse_align(4096 * 2 * row8), "materialize: binary16 has no scales");
  const MaterializeStagingBytes odd = materialize_staging_bytes(48, 100, 3, true);
  check(odd.kv == 4864 && odd.scale == 768 && odd.total() == 11264, "materialize: a part not a 256 multiple aligns up");
  check(materialize_staging_bytes(0, row8, nkv, true).total() == 0 &&
            materialize_staging_bytes(4096, 0, nkv, true).total() == 0,
        "materialize: no positions or no row: no staging");
  // The quote at the capacity bounds every span the session can materialize, at the widest layer's dims.
  for (const int cap : {1, 15, 100, 4095, 4096, 4097, 1 << 20}) {
    const size_t quoted = materialize_staging_bytes(materialize_chunk_positions(cap), row8, nkv, true).total();
    for (const int span : {1, 16, 17, cap / 2, cap - 1, cap}) {
      if (span <= 0 || span > cap) continue;
      const size_t one = materialize_staging_bytes(materialize_chunk_positions(span), row8, nkv, true).total();
      const size_t narrower = materialize_staging_bytes(materialize_chunk_positions(span), row8 / 2, nkv, true).total();
      check(one <= quoted && narrower <= quoted,
            "materialize: a span within the capacity, of a layer no wider, fits the quoted buffer (reused)");
    }
  }
  // Shape, not the worst case: a short session quotes its own tiles, never kMaterializeChunk positions.
  check(materialize_staging_bytes(materialize_chunk_positions(100), row8, nkv, true).total() ==
            2 * sparse_align(112 * row8) + 2 * sparse_align(112 * nkv * sizeof(float)),
        "materialize: a 100-position session quotes 112 positions");
  check(materialize_staging_bytes(materialize_chunk_positions(1 << 20), row8, nkv, true).total() == f8.total(),
        "materialize: a 1M-position session quotes one 4096-position chunk, not its whole context");
}

// checkpoint_slot_bytes counts a QSA cache's checkpoint window where alloc_state hosts it: by the cache's own device
// part.  The sequence's scalar (the least of the tiered caches' parts) errs both ways.
void sparse_checkpoint_follows_cache_part() {
  const int cap = 32768, max_ctx = 32768;
  auto hosted = [&](int dp) { return dp >= 0 && dp < max_ctx; };  // qsa_hosted, option qsa_host=auto
  // A full-attention cache whole on the device (cache 0, in tiers) beside a QSA cache placed in host memory (cache 1).
  const std::vector<int> qsa_out = {cap, 4096};
  const int scalar_all_dev = cap;  // alloc_state: the least of the tiered caches' parts
  check(cache_device_positions(qsa_out, 1, scalar_all_dev, cap) == 4096 &&
            hosted(cache_device_positions(qsa_out, 1, scalar_all_dev, cap)),
        "checkpoint: the hosted QSA cache's window is counted (its own part)");
  check(!hosted(scalar_all_dev),
        "checkpoint: (the scalar would leave it out: ensure_checkpoint_slot past checkpoint_slot_bytes)");
  // The other way: a tiered cache with a host part beside a QSA cache kept on the device.
  const std::vector<int> qsa_in = {2048, cap};
  const int scalar_some_host = 2048;
  check(!hosted(cache_device_positions(qsa_in, 1, scalar_some_host, cap)),
        "checkpoint: a QSA cache on the device adds no window");
  check(hosted(scalar_some_host), "checkpoint: (the scalar would count one: pinned bytes never used)");
  check(cache_device_positions({}, 0, 1234, cap) == 1234, "checkpoint: no per-cache layout: the sequence's part");
  check(cache_device_positions(qsa_out, -1, 1234, cap) == cap, "checkpoint: a drafter's cache is whole on the device");
}

// A QSA block's group and keep are the planner's spec's (KvIndexerSpec::grouped_indexer_of_budget): the backend's sink
// is the spec's first sparse row, a checkpoint's and a packed store's window the spec's budget.  A budget that is not
// whole groups is no selection on either side (the dry bind does not refuse it as a load does), never floor(b / g).
void sparse_qsa_shape_is_the_spec() {
  using flyx::interfaces::KvIndexerSpec;
  const std::pair<int, int> whole[] = {{64, 2048}, {16, 16}, {128, 4096}, {64, 64}};  // budget == group: keep 1
  for (const auto& [g, b] : whole) {
    const QsaGroupKeep q = qsa_group_keep(g, b);
    const KvIndexerSpec s = KvIndexerSpec::grouped_indexer_of_budget(g, b);
    const std::string at = " (group " + std::to_string(g) + ", budget " + std::to_string(b) + ")";
    check(s.valid() && q.group == g && q.keep == b / g, "qsa shape: whole groups keep budget / group" + at);
    check(int64_t(q.keep) * q.group == s.budget_tokens() &&
              s.expected_selected_tokens(int64_t(1) << 30) == int64_t(q.keep) * q.group,
          "qsa shape: the checkpoint's and packed store's window (keep * group) is the planner's budget" + at);
    check(flyx::kv_storage::qsa_sink(q.group, q.keep) == s.sparse_from_tokens(),
          "qsa shape: the device sink is the first row the planner prices sparse" + at);
  }
  // Each side of the rule bind's load applies (group > 0, budget >= group, budget % group == 0).
  const std::pair<int, int> not_whole[] = {{64, 63}, {64, 2047}, {64, 2049}, {0, 2048}, {-64, 2048}, {64, 0}};
  for (const auto& [g, b] : not_whole) {
    const QsaGroupKeep q = qsa_group_keep(g, b);
    check(q.group == 0 && q.keep == 0 && !KvIndexerSpec::grouped_indexer_of_budget(g, b).valid(),
          "qsa shape: group " + std::to_string(g) + ", budget " + std::to_string(b) +
              " is no selection, as the planner's spec is invalid");
  }
  // Floor division kept 31 groups at 2047 (and 32 at 2049): a hosted window the planner never priced.
  check(2047 / 64 == 31 && qsa_group_keep(64, 2047).keep == 0 && qsa_group_keep(64, 2048).keep == 32,
        "qsa shape: one token off whole groups drops the selection, the whole budget keeps it");
}

// The pinned split's quote for the page gather's head is the head the page buffers lay out (page_gather_layout's
// drains_at at the same misses), never kv_storage::pageable_gather_bytes, which packs the parts (no alignment, no count
// word) and stays the eligibility gate (kPageableBounceLimit).
void sparse_page_bounce_quote() {
  namespace kvs = flyx::kv_storage;
  for (const int nkv : {1, 4, 8})
    for (const int hd : {64, 128, 256})
      for (const int elem : {1, 2})
        for (const int groups : {1, 3, 512}) {
          const int rows = 16;
          const uint64_t packed = kvs::pageable_gather_bytes(rows, nkv, hd, elem, groups);
          const size_t laid = page_gather_layout(size_t(rows) * nkv * groups, hd, elem).drains_at;
          check(laid > packed && laid - packed <= 3 * 255 + 256,
                "bounce quote: the laid-out head is the packed count plus its alignment and count word (" +
                    std::to_string(nkv) + "x" + std::to_string(hd) + "x" + std::to_string(elem) + ", " +
                    std::to_string(groups) + " groups)");
        }
  for (const int nkv : {1, 2, 4})
    for (const int hd : {32, 64, 128, 256})
      for (const int groups : {1, 3, 256}) {
        const int rows = 16;
        const size_t hb = size_t(kvs::row_bytes(1, hd, kvs::KvFormat::nvfp4));
        const uint64_t packed = kvs::pageable_gather_bytes(rows, nkv, hd, kvs::KvFormat::nvfp4, groups);
        const size_t laid = page_gather_layout_head(size_t(rows) * nkv * groups, hb).drains_at;
        check(laid > packed && laid - packed <= 3 * 255 + 256,
              "bounce quote (nvfp4): laid-out head is packed count plus alignment and count word (" +
                  std::to_string(nkv) + "x" + std::to_string(hd) + ", " + std::to_string(groups) + " groups)");
      }
  // At the split's boundary: a budget the packed quote meets to the byte is short of the head the buffers take.
  const size_t misses = 16 * 4 * 3;
  const uint64_t packed = kvs::pageable_gather_bytes(16, 4, 128, 2, 3);
  const size_t laid = page_gather_layout(misses, 128, 2).drains_at;
  const uint64_t base = 32u << 20, drains = 2 * page_drain_bytes(8, 64, 4 * 128 * 2, 4, false).total();
  const uint64_t budget = base + packed + drains;
  check(base + packed + drains <= budget && base + laid + drains > budget,
        "bounce quote: the packed count fits a budget the laid-out head overruns (the split now books the head)");
  check(base + laid + drains <= budget + (laid - packed), "bounce quote: one alignment's bytes more fits it");
  // The gate keeps the packed count: a shape at the limit stays eligible, although its laid-out head is past it.
  const uint64_t per_pair = 4ull * 128 * 2 + 4 * sizeof(float) + sizeof(kvs::PageGatherReq);
  const int at_limit = int(kvs::kPageableBounceLimit / per_pair);
  const uint64_t gate = kvs::pageable_gather_bytes(1, 1, 128, 2, at_limit);
  check(gate <= kvs::kPageableBounceLimit && kvs::pageable_gather_bytes(1, 1, 128, 2, at_limit + 1) >
                                                 kvs::kPageableBounceLimit,
        "bounce gate: eligibility is the packed count against the limit, unchanged");
  check(page_gather_layout(size_t(at_limit), 128, 2).drains_at > kvs::kPageableBounceLimit,
        "bounce gate: (that shape's laid-out head is past the limit: the quote books it, the gate does not move)");
}

// The QSA wide pass's staging by the stage lane's calendar, against the two-slot ring it replaced.
void sparse_stage_schedule() {
  namespace cal = flyx::cuda::calendar;
  for (const int slots : {1, 2}) {
    for (const size_t n : {size_t(1), size_t(2), size_t(5), size_t(9)}) {
      std::vector<cal::Use> uses;
      staged_slot_uses(n, slots, &uses);
      const std::vector<int> waits = cal::waits(uses);
      // The calendar's issue order: the startable prefix, then after each layer gives its slot back what may start.
      std::vector<std::tuple<size_t, int, int>> got;  // item, slot, item waited for
      size_t issued = size_t(cal::startable(waits, 0, 0));
      for (size_t i = 0; i < issued; ++i) got.emplace_back(i, int(i % size_t(slots)), -1);
      for (size_t next = 0; next < n; ++next) {
        const size_t end = size_t(cal::startable(waits, int(issued), int(next) + 1));
        for (; issued < end; ++issued) got.emplace_back(issued, int(issued % size_t(slots)), waits[issued]);
      }
      // The ring's: min(n, slots) at the start; then after layer `next`, layer issued++ into next's slot, after it.
      std::vector<std::tuple<size_t, int, int>> want;
      size_t ring_issued = std::min(n, size_t(slots));
      for (size_t i = 0; i < ring_issued; ++i) want.emplace_back(i, int(i % size_t(slots)), -1);
      for (size_t next = 0; next < n; ++next)
        if (ring_issued < n) want.emplace_back(ring_issued++, int(next % size_t(slots)), int(next));
      check(got == want && issued == n, "stage: " + std::to_string(n) + " layers on " + std::to_string(slots) +
                                            " slot(s): the calendar issues the ring's items, slots and waits");
    }
  }
  // An encoding that put every layer in one staging would serialize the copies: the first layer alone ahead.
  std::vector<cal::Use> one(4, cal::Use{1, 0, 1, 0}), two;
  staged_slot_uses(4, 2, &two);
  check(cal::startable(cal::waits(two), 0, 0) == 2 && cal::startable(cal::waits(one), 0, 0) == 1,
        "stage: two slots keep two layers' copies ahead of the attention (one staging would keep one)");
  const size_t had = two.capacity();
  staged_slot_uses(3, 2, &two);
  check(two.size() == 3 && two.capacity() == had, "stage: a later pass's uses reuse the vector (no allocation)");
}

// A pass with no matching plan (a layer-major pass the published plan's order or sub-rows do not match) holds its K/V
// planes directly, as ensure_direct_kv_mapped asks them: an FP8 object's data plane from offset 0 and its scale plane
// from the scale offset, a ShortConv window from 0.  What load_plan's preserve step saves (paged_direct_ranges) is every
// one of them: the Inkling-2 tiny model's L0 ring (window 8, two K/V heads of 32, FP8: 128 slots of 64 data bytes and 8
// scale bytes) saved whole, so the next pass's pulls -- the walk's, positions 185..191 of a pass from 192: data
// [3648, 4096) and scales [8648, 8704) -- find host copies, where the prefixes alone ([0, 8192)) leave the scales none.
void direct_ranges_saved_whole() {
  const size_t slots = 128, prow = 64, srow = 8, data = slots * prow, scale = slots * srow;
  const int k = 14, v = 15, window = 40;
  std::unordered_map<int, size_t> prefix_end;                // PagedRuntime::direct_held_end_
  std::map<std::pair<int, size_t>, size_t> span_end;         // PagedRuntime::direct_span_held_end_
  for (const int object : {k, v}) {
    prefix_end[object] = data;                               // ensure_direct_range(object, data)
    span_end[{object, data}] = data + scale;                 // ensure_direct_span(object, data, scale)
  }
  prefix_end[window] = 3 * 256;                              // a ShortConv window: a prefix alone
  span_end[{window, 4096}] = 4096;                           // a span never grown past its base: nothing held
  const auto got = paged_direct_ranges(prefix_end, span_end);
  const std::vector<PagedObjectRange> want = {{k, 0, data + scale}, {v, 0, data + scale}, {window, 0, 3 * 256}};
  check(got == want, "direct holds: each object's prefix and its scale span saved, merged into one range, by object");

  // The saved ranges become host_valid (add_host_valid_range): the next pass's pulls are covered.
  Ranges valid, prefixes_only;
  for (const PagedObjectRange& r : got)
    if (r.object == k) add_range(valid, r.lo, r.hi);
  add_range(prefixes_only, 0, prefix_end[k]);
  check(covered(valid, 3648, 4096) && covered(valid, 8648, 8704),
        "direct holds: the pass from 192's pulls of positions 185..191 (data and scales) have host copies");
  check(!covered(prefixes_only, 8648, 8704) && covered(prefixes_only, 3648, 4096),
        "direct holds: (the data prefix alone covers the data pull, never the scales: the v14 failure)");

  // A span held apart from its prefix (an object whose data plane was not mapped directly) is saved apart; one that
  // overlaps the prefix merges; ranges come sorted by object and offset whatever the maps' order.
  std::unordered_map<int, size_t> p2{{7, 100}, {3, 50}};
  std::map<std::pair<int, size_t>, size_t> s2{{{7, 80}, 120}, {{3, 200}, 260}, {{9, 16}, 32}};
  const std::vector<PagedObjectRange> want2 = {{3, 0, 50}, {3, 200, 260}, {7, 0, 120}, {9, 16, 32}};
  check(paged_direct_ranges(p2, s2) == want2, "direct holds: disjoint spans kept apart, overlapping ones merged, sorted");
  check(paged_direct_ranges(std::unordered_map<int, size_t>{}, std::map<std::pair<int, size_t>, size_t>{}).empty(),
        "direct holds: none held, nothing saved");
}

// The cut run of inkling2_test's "K/V in host memory, staging windows" (third27/lm28): the tiny Inkling-2's 10 visits,
// sliding-window ones (0, 2, 4, 6, 8) bound to the slots, the global ones (1, 3, 5, 7, 9) in tiers (no slot binding).
// A direct pass of [0, 192) saves what it held (the bound planes); the plan of [192, 256) states every visit's planes
// and pulls each one's prior range.  The pass keeps only the bound visit planes (and every object of another kind):
// each pull it keeps finds its host copy.  Kept whole (the v27 lists), visit 1's K [0, 12288) has none.
void tiered_visit_kv_left_out() {
  constexpr int kVisits = 10;
  constexpr size_t kGlobalPrior = 192 * 64;  // 192 rows of 2 kv heads x 32 dims, FP8
  const auto k_of = [](int v) { return 2 * v; };
  const auto v_of = [](int v) { return 2 * v + 1; };
  const int shortconv = 2 * kVisits, weights = 2 * kVisits + 1;
  std::vector<int> bound;
  for (int v = 0; v < kVisits; v += 2) bound.insert(bound.end(), {k_of(v), v_of(v)});
  struct Piece {
    int object;
    bool visit_kv;
    size_t lo, hi;
  };
  std::vector<Piece> pulls;
  for (int v = 0; v < kVisits; ++v)
    for (const int o : {k_of(v), v_of(v)}) pulls.push_back({o, true, 0, v % 2 ? kGlobalPrior : size_t(9216)});
  pulls.push_back({shortconv, false, 0, 4096});  // a ShortConv window: recurrent_state, never filtered here
  pulls.push_back({weights, false, 0, 1 << 20});  // a streamed weight
  // What host memory holds after the direct pass: its holds (the bound planes and the windows), saved by load_plan's
  // preserve step; the weights' host copy, as at load.
  std::map<int, Ranges> host_valid;
  for (const int o : bound) add_range(host_valid[o], 0, 9216);
  add_range(host_valid[shortconv], 0, 4096);
  add_range(host_valid[weights], 0, 1 << 20);
  const auto missing = [&](bool filtered) {
    std::vector<int> out;
    for (const Piece& p : pulls) {
      if (filtered && !paged_pass_keeps_visit_kv(p.visit_kv, p.object, bound)) continue;
      if (!covered(host_valid[p.object], p.lo, p.hi)) out.push_back(p.object);
    }
    return out;
  };
  check(missing(true).empty(), "tiered visits: every pull the pass keeps finds its host copy");
  check(missing(false) == std::vector<int>({k_of(1), v_of(1), k_of(3), v_of(3), k_of(5), v_of(5), k_of(7), v_of(7),
                                            k_of(9), v_of(9)}),
        "tiered visits: the lists kept whole pull the global planes no pass wrote (visit 1's K first)");
  for (int v = 0; v < kVisits; ++v)
    check(paged_pass_keeps_visit_kv(true, k_of(v), bound) == (v % 2 == 0) &&
              paged_pass_keeps_visit_kv(true, v_of(v), bound) == (v % 2 == 0),
          "tiered visits: visit " + std::to_string(v) + "'s planes kept exactly when bound");
  check(paged_pass_keeps_visit_kv(false, shortconv, bound) && paged_pass_keeps_visit_kv(false, weights, {}),
        "tiered visits: objects of other kinds, or no sequence's pass, keep every piece");
  check(!paged_pass_keeps_visit_kv(true, k_of(0), {}), "tiered visits: a sequence binding nothing keeps no visit plane");
}

// KvIndexerTraits: which indexer a home serves, whether its index can be rebuilt from the exact K/V (Strata) or must be
// saved with the state (QSA), and the bytes each home reports, counted as the allocations take them.
void sparse_indexer_traits() {
  check(indexer_rebuildable(KvIndexerKind::kStrata) && !indexer_rebuildable(KvIndexerKind::kQsa) &&
            !indexer_rebuildable(KvIndexerKind::kNone),
        "traits: Strata's codes are rebuilt from exact K; QSA's group keys and no indexer are not");
  constexpr int kCap = 4096, kOrigin = 1024, kNkv = 4, kRing = 512;
  constexpr size_t kRow = 4 * 128;  // nkv * hd * one byte
  const KvIndexerTraits strata = strata_home_traits(kCap, kOrigin, kRow, kNkv, /*scales_in_home=*/true, kRing);
  check(strata.kind == KvIndexerKind::kStrata && strata.rebuildable, "traits: a Strata home is rebuildable");
  // Its planes as tiered_alloc's pageable_alloc_raw takes them (one a plane, the positions past the device part) and
  // the scales the paged objects hold beside them; its tail ring as the fetcher carves it.
  const size_t plane = size_t(kCap - kOrigin) * kRow, scales = size_t(kCap - kOrigin) * kNkv * sizeof(float);
  check(strata.host_bytes == 2 * plane + 2 * scales, "traits: a Strata home's host bytes are its planes and scales");
  check(strata.device_bytes == tail_ring_bytes(kRing, kRow, kNkv, true).total(),
        "traits: a Strata home's device bytes are its tail ring");
  check(strata_home_traits(kCap, kOrigin, kRow, kNkv, false, kRing).host_bytes == 2 * plane,
        "traits: the legacy tiers keep Strata's scales outside the home");
  check(strata_home_traits(0, 0, kRow, kNkv, true, kRing).host_bytes == 0 &&
            strata_home_traits(kCap, kOrigin, kRow, kNkv, true, 0).device_bytes == 0,
        "traits: no capacity, no host bytes known; no ring, no device bytes");

  const KvIndexerTraits qsa = qsa_home_traits(kCap, int(kRow), int(kRow), kNkv, /*fp8=*/true);
  check(qsa.kind == KvIndexerKind::kQsa && !qsa.rebuildable, "traits: a QSA home must be checkpointed");
  check(qsa.host_bytes == qsa_home_bytes(kCap, int(kRow), int(kRow), kNkv, true).pinned() && qsa.device_bytes == 0,
        "traits: a QSA home's host bytes are qsa_home_bytes' pinned parts; its cells are the cache's");
  // The dry count host_alloc keeps: each part checkpoint_align'd.
  const size_t dry = flyx::cuda::checkpoint_align(size_t(kCap) * kRow) * 2 +
                     flyx::cuda::checkpoint_align(size_t(kCap) * kNkv * sizeof(float)) * 2;
  check(qsa.host_bytes == dry, "traits: a QSA home reports what alloc_state's host_alloc parts take");
  check(qsa_home_traits(0, int(kRow), int(kRow), kNkv, true).host_bytes == 0, "traits: no capacity, no bytes known");
  // Sizing parity: the same positions, rows and scales in either home report the same host bytes (rows here whole
  // 256-byte multiples: the QSA parts' alignment adds nothing), packed QSA rows fewer.
  check(strata_home_traits(kCap, 0, kRow, kNkv, true, kRing).host_bytes == qsa.host_bytes,
        "traits: Strata and QSA homes of the same exact rows report the same host bytes");
  check(qsa_home_traits(kCap, int(kRow) / 2, int(kRow) / 4, kNkv, true).host_bytes < qsa.host_bytes,
        "traits: a packed QSA store reports its packed rows");

  // The shadow check: unmeasured sides pass, measured ones must be equal.
  check(home_bytes_match(strata, {}), "reconcile: nothing measured, nothing to differ");
  check(home_bytes_match(strata, {strata.host_bytes, strata.device_bytes}), "reconcile: equal bytes match");
  check(!home_bytes_match(strata, {strata.host_bytes + 1, kUnknownBytes}) &&
            !home_bytes_match(qsa, {kUnknownBytes, 256}),
        "reconcile: a byte off on either side is a mismatch");

  // The budget query sums each indexer's homes.
  SparseHomeBudget budget;
  budget.add(strata);
  budget.add(strata);
  budget.add(qsa);
  const size_t s = size_t(KvIndexerKind::kStrata), q = size_t(KvIndexerKind::kQsa);
  check(budget.homes[s] == 2 && budget.homes[q] == 1 && budget.host[s] == 2 * strata.host_bytes &&
            budget.host[q] == qsa.host_bytes && budget.device[s] == 2 * strata.device_bytes && budget.device[q] == 0,
        "budget: by indexer");
  check(budget.host_total() == 2 * strata.host_bytes + qsa.host_bytes &&
            budget.device_total() == 2 * strata.device_bytes,
        "budget: totals");
  // A home carries its traits by value.
  SparseKvHome home;
  home.indexer = qsa;
  const SparseKvHome copy = home;
  check(copy.indexer.kind == KvIndexerKind::kQsa && copy.indexer.host_bytes == qsa.host_bytes,
        "traits: copied with the home");
}

}  // namespace

int main() {
  rules();
  unmapped_round_trip();
  mapped_beside_stale_host();
  refusals();
  window();
  sparse_cell_runs();
  sparse_qsa_checkpoint_window();
  sparse_tiers();
  sparse_bytes_one_count();
  sparse_materialize_staging();
  sparse_checkpoint_follows_cache_part();
  sparse_qsa_shape_is_the_spec();
  sparse_page_bounce_quote();
  sparse_stage_schedule();
  sparse_indexer_traits();
  direct_ranges_saved_whole();
  tiered_visit_kv_left_out();
  return flyx::test::finish("paged_home_test");
}
