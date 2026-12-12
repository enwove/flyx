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
//   - an unmapped window restored into one round slot is whole afterwards (the other slots the zero state), and a reset
//     turns a committed window copy into the zero state without dropping it.
// No GPU.
#include "backends/cuda/runtime/paged/paged_home.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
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

}  // namespace

int main() {
  rules();
  unmapped_round_trip();
  mapped_beside_stale_host();
  refusals();
  window();
  return flyx::test::finish("paged_home_test");
}
