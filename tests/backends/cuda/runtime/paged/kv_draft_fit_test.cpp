// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A visit's packed Strata copy against the cache a sequence sizes (backends/cuda/runtime/paged/kv_draft_fit.h): the
// binding's planes are always kv_draft_layout(cap)'s; an object laid out for the same planes or for more positions
// binds, one laid out for fewer, or in bytes no layout of the shape takes, or with VA short of the binding's, is refused
// whatever VA the granule rounding reserves past it.  An OWNER session's copy (ABI 113) is bound in its own layout
// whatever the record declares, when the key's VA holds it, and activated only under a record whose whole hold contains
// it (kv_draft_live).  No GPU.
#include "backends/cuda/runtime/paged/kv_draft_fit.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include "tests/common/check.h"

using flyx::test::check;
using namespace flyx::cuda::paged;
namespace os = flyx::interfaces::op_sizing;

namespace {

constexpr size_t kGranule = size_t(2) << 20;  // a VMM granule: the VA a key's reservation rounds up to
constexpr size_t kBigVa = size_t(1) << 30;    // a reservation sized for a far longer context
constexpr int64_t kCap = 4096 + 32;           // a session's cap: its context and 2 x FLYX_MAX_ROWS past it

struct Shape {
  int nkv, hd, bits;
};
// Global attention of 8 heads of 128 (the Strata copy's own 2 bits), narrower and wider heads, and 3/4-bit codes.
constexpr Shape kShapes[] = {{8, 128, 2}, {1, 64, 2}, {4, 256, 2}, {2, 128, 3}, {8, 128, 4}};

uint64_t total(const Shape& s, int64_t cap) { return os::kv_draft_layout(cap, s.nkv, s.hd, s.bits).total_bytes; }
size_t granules(uint64_t bytes) { return size_t((bytes + kGranule - 1) / kGranule * kGranule); }
// The object a manifest laying the copy out for `cap` positions publishes: its bytes, its VA rounded to a granule.
KvDraftObject laid_out(const Shape& s, int64_t cap) {
  const uint64_t b = total(s, cap);
  return {size_t(b), granules(b)};
}
KvDraftFit fit(const KvDraftObject& o, const Shape& s, int64_t cap) { return fit_kv_draft(o, cap, s.nkv, s.hd, s.bits); }
bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }
std::string tag(const Shape& s) {
  return std::to_string(s.nkv) + "x" + std::to_string(s.hd) + "@" + std::to_string(s.bits) + "b: ";
}
// The binding's planes are cap's layout, plane by plane.
bool planes_of(const KvDraftFit& f, const Shape& s, int64_t cap) {
  const os::KvDraftLayout l = os::kv_draft_layout(cap, s.nkv, s.hd, s.bits);
  return f.layout.words == l.words && f.layout.kq_off == 0 && f.layout.vq_off == l.vq_off &&
         f.layout.kqs_off == l.kqs_off && f.layout.vqs_off == l.vqs_off && f.layout.total_bytes == l.total_bytes;
}

// The saturating total the search walks is kv_draft_layout's, and the caps found for a layout's bytes are every cap
// laying out those bytes, no more.
void caps_match_layout() {
  for (const Shape& s : kShapes) {
    const int words = os::strata_words(s.hd, s.bits);
    for (int64_t cap : {int64_t(1), int64_t(31), int64_t(32), int64_t(33), int64_t(64), int64_t(1000), kCap,
                        int64_t(131072 + 64), int64_t(1) << 20, (int64_t(1) << 24) + 7}) {
      const uint64_t t = total(s, cap);
      check(kv_draft_fit_detail::packed_total(uint64_t(cap), uint64_t(s.nkv), uint64_t(words)) == t,
            tag(s) + "the search's total is kv_draft_layout's");
      const KvDraftCaps c = kv_draft_caps_of(t, s.nkv, words);
      check(c.lo >= 1 && c.lo <= cap && cap <= c.hi, tag(s) + "a layout's bytes name its cap");
      check(total(s, c.lo) == t && total(s, c.hi) == t, tag(s) + "the caps found lay out those bytes");
      check((c.lo == 1 || total(s, c.lo - 1) < t) && total(s, c.hi + 1) > t, tag(s) + "and every such cap");
      check(c.above == c.hi + 1, tag(s) + "the next cap lays out more");
    }
    for (int64_t cap = 1; cap <= 600; ++cap)
      check(kv_draft_fit_detail::packed_total(uint64_t(cap), uint64_t(s.nkv), uint64_t(words)) == total(s, cap),
            tag(s) + "the search's total is kv_draft_layout's at every small cap");
  }
}

// The manifest's layout of the sequence's own cap, VA a granule: bound, the planes cap's.
void same_cap_bound() {
  for (const Shape& s : kShapes) {
    const KvDraftFit f = fit(laid_out(s, kCap), s, kCap);
    check(f.bound && f.need.empty() && !f.wider, tag(s) + "same: the session's own layout binds");
    check(planes_of(f, s, kCap), tag(s) + "same: kq, vq, kqs, vqs where kv_draft_layout(cap) puts them");
    check(f.declared.lo <= kCap && kCap <= f.declared.hi, tag(s) + "same: the declared caps hold cap");
    // VA exactly the layout's: no granule past it needed.
    const uint64_t t = total(s, kCap);
    check(fit({size_t(t), size_t(t)}, s, kCap).bound, tag(s) + "same: VA no larger than the layout binds");
  }
}

// Caps that round to the same spans lay out the same planes: the copy of another such cap binds as the same layout,
// above cap as well as below it.
void equivalent_bound() {
  for (const Shape& s : kShapes) {
    int found = 0;
    for (int64_t other = kCap - 64; other <= kCap + 64; ++other) {
      if (other == kCap || total(s, other) != total(s, kCap)) continue;
      ++found;
      const KvDraftFit f = fit(laid_out(s, other), s, kCap);
      check(f.bound && !f.wider, tag(s) + "equivalent: another cap of the same spans binds as the same layout");
      check(planes_of(f, s, kCap) && planes_of(f, s, other), tag(s) + "equivalent: the same planes either way");
    }
    // kCap is a whole 32-position q block whose last scale row ends a 256 B unit: the cap before it rounds alike.
    check(found > 0, tag(s) + "equivalent: some other cap lays out the same planes");
  }
}

// cap +/- 32 and 64 (2 x FLYX_MAX_ROWS, FLYX_MAX_WIDE_ROWS: the rows a cap adds past its context), both ways.
void more_or_fewer_positions() {
  for (const Shape& s : kShapes) {
    for (const int64_t d : {int64_t(32), int64_t(64)}) {
      const std::string at = tag(s) + "+/-" + std::to_string(d) + ": ";
      // More: the record states a larger cache's manifest (a load reservation, a longer session's plan, the load
      // geometry a shortened session is sized from).  Bound, the planes still cap's, every byte inside the object.
      const KvDraftObject more = laid_out(s, kCap + d);
      const KvDraftFit w = fit(more, s, kCap);
      check(w.bound && w.wider, at + "a copy laid out for more positions binds, as a wider one");
      check(planes_of(w, s, kCap), at + "wider: the planes are cap's");
      check(w.layout.vq_off != os::kv_draft_layout(kCap + d, s.nkv, s.hd, s.bits).vq_off,
            at + "wider: never the object's (its vq starts elsewhere)");
      check(w.layout.vqs_off + w.layout.grid_span <= more.logical_bytes,
            at + "wider: every plane of the binding inside the object's declared bytes");
      check(w.declared.lo > kCap, at + "wider: the declared caps are past cap");
      // The same pair the other way: a cache of cap + d against a copy laid out for cap (VA to spare: the layout
      // decides).
      const KvDraftFit nw = fit({size_t(total(s, kCap)), kBigVa}, s, kCap + d);
      check(!nw.bound && has(nw.need, "at most " + std::to_string(nw.declared.hi) + " positions"),
            at + "a cache of more positions than the copy's is refused");

      // Fewer: refused, its VA a granule past the layout or a reservation far larger.  The check before this one passed
      // it: the VA alone held the binding's bytes.
      for (const size_t va : {granules(total(s, kCap)), kBigVa}) {
        const KvDraftObject fewer{size_t(total(s, kCap - d)), va};
        check(fewer.va_bytes >= total(s, kCap), at + "fewer: the VA alone would have passed it");
        const KvDraftFit f = fit(fewer, s, kCap);
        check(!f.bound && !f.wider, at + "fewer: a copy laid out for fewer positions is refused");
        check(f.declared.hi < kCap && f.declared.hi >= kCap - d, at + "fewer: the caps it was laid out for");
        check(has(f.need, std::to_string(total(s, kCap)) + " B for a packed " + std::to_string(s.bits) + "-bit"),
              at + "fewer: the refusal names the bytes the cache needs");
        check(has(f.need, "at most " + std::to_string(f.declared.hi) + " positions in " +
                              std::to_string(fewer.logical_bytes) + " B (" +
                              std::to_string(total(s, kCap) - fewer.logical_bytes) + " B short)"),
              at + "fewer: and the positions and bytes the manifest declared");
      }
      // The same pair the other way: a cache of cap - d against a copy laid out for cap binds, wider.
      const KvDraftFit sw = fit(laid_out(s, kCap), s, kCap - d);
      check(sw.bound && sw.wider && planes_of(sw, s, kCap - d), at + "a cache of fewer positions binds its own planes");
    }
  }
}

// VA one byte short of the binding's bytes: refused, however exact the declaration; exactly the bytes: bound.
void va_one_byte_short() {
  for (const Shape& s : kShapes) {
    const uint64_t t = total(s, kCap);
    const KvDraftFit f = fit({size_t(t), size_t(t - 1)}, s, kCap);
    check(!f.bound && has(f.need, "1 B more VA than its key reserved"), tag(s) + "va: one byte short is refused");
    check(has(f.need, "kq and vq " + std::to_string(f.layout.q_span) + " B each"), tag(s) + "va: naming the planes");
    // A copy laid out for more positions in a VA one byte short of this cache's (the VA of no real record, which holds
    // its declaration): the VA decides.
    check(!fit({size_t(total(s, kCap + 64)), size_t(t - 1)}, s, kCap).bound, tag(s) + "va: whatever the declaration");
    check(fit({size_t(t), size_t(t)}, s, kCap).bound, tag(s) + "va: exactly the bytes binds");
  }
}

// Bytes one off a layout, or between two layouts: no layout of the shape, refused naming the nearest two.
void bytes_no_layout() {
  for (const Shape& s : kShapes) {
    const uint64_t t = total(s, kCap);
    for (const uint64_t b : {t - 1, t + 1}) {
      const KvDraftFit f = fit({size_t(b), kBigVa}, s, kCap);
      check(!f.bound && f.declared.lo == 0, tag(s) + "ragged: a byte off a layout is no layout");
      check(has(f.need, "declared " + std::to_string(b) + " B, no layout of that copy at any cap"),
            tag(s) + "ragged: the refusal says so");
      check(has(f.need, "another shape"), tag(s) + "ragged: and that the copy is another");
    }
    // Whole 256 B units, yet no cap's layout: between two consecutive caps' totals (a q block's step is wider than
    // 256 B for every shape here).
    int64_t c = kCap;
    while (total(s, c + 1) - total(s, c) <= 256) ++c;
    const uint64_t gap = total(s, c) + 256;
    const KvDraftFit g = fit({size_t(gap), kBigVa}, s, kCap);
    check(!g.bound && g.declared.lo == 0, tag(s) + "gap: whole units between two layouts are no layout");
    check(has(g.need, "between " + std::to_string(total(s, c)) + " B for " + std::to_string(c) + " positions and " +
                          std::to_string(total(s, c + 1)) + " B for " + std::to_string(c + 1) + " positions"),
          tag(s) + "gap: naming the nearest layouts");
  }
  const Shape s = kShapes[0];
  const KvDraftFit tiny = fit({size_t(256), kBigVa}, s, kCap);
  check(!tiny.bound && has(tiny.need, "less than the " + std::to_string(total(s, 1)) + " B for 1 position"),
        "tiny: less than one position's layout names it");
}

// A copy of another head count, head dim or bit width: where its bytes are no layout of the cache's shape, refused.
void other_shape() {
  const Shape mine = kShapes[0];
  const Shape others[] = {{4, 128, 2}, {16, 128, 2}, {8, 64, 2}, {8, 256, 2}, {8, 128, 3}, {8, 128, 4}};
  int refused = 0;
  for (const Shape& o : others) {
    const KvDraftObject obj{size_t(total(o, kCap)), kBigVa};
    const KvDraftFit f = fit(obj, mine, kCap);
    if (kv_draft_caps_of(obj.logical_bytes, mine.nkv, os::strata_words(mine.hd, mine.bits)).lo != 0) continue;
    ++refused;
    check(!f.bound && has(f.need, "another shape"), tag(o) + "other: its copy is refused");
  }
  check(refused >= 4, "other: most other shapes' copies are no layout of this one");
}

// No bytes declared: refused.
void none_declared() {
  for (const Shape& s : kShapes) {
    const KvDraftFit f = fit({0, kBigVa}, s, kCap);
    check(!f.bound && has(f.need, "declared none of it (0 B)"), tag(s) + "none: a copy of no bytes is refused");
  }
}

// Sizes the arithmetic must not trip on.
void degenerate_sizes() {
  const Shape s = kShapes[0];
  const KvDraftObject o = laid_out(s, kCap);
  for (const int64_t cap : {int64_t(0), int64_t(-1)})
    check(has(fit_kv_draft(o, cap, s.nkv, s.hd, s.bits).need, "at least one position"), "zero: no positions");
  check(has(fit_kv_draft(o, kCap, 0, s.hd, s.bits).need, "at least one position, head"), "zero: no heads");
  check(has(fit_kv_draft(o, kCap, s.nkv, 0, s.bits).need, "head dim"), "zero: no head dim");
  check(has(fit_kv_draft(o, kCap, s.nkv, 4, 2).need, "no code words for head dim 4 at 2 bits"),
        "shape: a head dim without code words is refused");
  check(has(fit_kv_draft(o, kCap, s.nkv, s.hd, 5).need, "no code words"), "shape: 5 bits have no layout");
  check(has(fit_kv_draft({SIZE_MAX, SIZE_MAX}, std::numeric_limits<int64_t>::max(), s.nkv, s.hd, s.bits).need,
            "more bytes than size_t holds"),
        "overflow: a cap past size_t is refused, not wrapped");
  // A declaration up to the top of size_t: the search ends, the cache's own planes bound inside it or refused.
  const size_t top = SIZE_MAX / 256 * 256;
  const KvDraftFit t = fit({top, SIZE_MAX}, s, kCap);
  check(t.bound ? t.wider && planes_of(t, s, kCap) : has(t.need, "another shape"), "overflow: the top of size_t");
  check(kv_draft_caps_of(SIZE_MAX, s.nkv, os::strata_words(s.hd, s.bits)).lo == 0, "overflow: SIZE_MAX is no layout");
}

// ---- An OWNER session's own layout ----

constexpr int64_t kLongCap = 8192 + 32, kShortCap = 5120 + 32;  // the load's reservation, a shorter owner

// A longer owner after a shorter one published: the record lays the copy out for the short cap, the key's VA is the
// load's.  The LIVE fit refused it (a layout of fewer positions); the own fit binds cap's planes; a VA one byte short of
// them is still refused.  Its activation waits for a record holding its layout whole.
void owner_long_after_short() {
  for (const Shape& s : kShapes) {
    const KvDraftObject rec{size_t(total(s, kShortCap)), granules(total(s, kLongCap))};
    check(!fit(rec, s, kLongCap).bound && has(fit(rec, s, kLongCap).need, "at most"),
          tag(s) + "long after short: the LIVE fit refuses the VA that holds it (the counterexample)");
    const KvDraftFit mine = fit_kv_draft_own(rec, kLongCap, s.nkv, s.hd, s.bits);
    check(mine.bound && !mine.wider && planes_of(mine, s, kLongCap), tag(s) + "long after short: the own fit binds");
    const size_t own = size_t(total(s, kLongCap));
    check(!kv_draft_live(rec.logical_bytes, own, kLongCap, s.nkv, s.hd, s.bits),
          tag(s) + "long after short: no activation under the short record");
    check(kv_draft_live(own, own, kLongCap, s.nkv, s.hd, s.bits),
          tag(s) + "long after short: activation under its own manifest");
    const KvDraftObject tight{rec.logical_bytes, own - 1};
    const KvDraftFit refused = fit_kv_draft_own(tight, kLongCap, s.nkv, s.hd, s.bits);
    check(!refused.bound && has(refused.need, "1 B more VA than its key reserved"),
          tag(s) + "long after short: VA one byte short refused");
  }
}

// A shorter owner after the load's long layout: both fits bind (the LIVE one as a wider copy); the own fit's planes are
// the short cap's and its activation under the long record is the wider hold's (held whole, rematerialized), under its
// own manifest the same bytes.
void owner_short_after_long() {
  for (const Shape& s : kShapes) {
    const KvDraftObject rec = laid_out(s, kLongCap);
    const KvDraftFit mine = fit_kv_draft_own(rec, kShortCap, s.nkv, s.hd, s.bits);
    check(mine.bound && planes_of(mine, s, kShortCap), tag(s) + "short after long: the own fit binds its planes");
    const size_t own = size_t(total(s, kShortCap));
    check(kv_draft_live(rec.logical_bytes, own, kShortCap, s.nkv, s.hd, s.bits),
          tag(s) + "short after long: a wider layout's whole hold contains it");
    check(!kv_draft_live(rec.logical_bytes + 256, own, kShortCap, s.nkv, s.hd, s.bits) ||
              kv_draft_caps_of(rec.logical_bytes + 256, s.nkv, os::strata_words(s.hd, s.bits)).lo > 0,
          tag(s) + "short after long: longer bytes that are no layout of the shape are refused");
    check(!kv_draft_live(own - 256, own, kShortCap, s.nkv, s.hd, s.bits) && !kv_draft_live(0, own, kShortCap, s.nkv,
                                                                                           s.hd, s.bits),
          tag(s) + "short after long: a shorter record, or none, never activates it");
  }
  check(!kv_draft_live(0, 0, kShortCap, 8, 128, 2), "own: a binding of no bytes never activates");
  const Shape s = kShapes[0];
  check(has(fit_kv_draft_own({0, kBigVa}, 0, s.nkv, s.hd, s.bits).need, "at least one position"),
        "own: no positions refused");
  check(has(fit_kv_draft_own({0, kBigVa}, kShortCap, s.nkv, 4, 2).need, "no code words"),
        "own: a shape without a layout refused");
  check(fit_kv_draft_own({0, kBigVa}, kShortCap, s.nkv, s.hd, s.bits).bound,
        "own: a record of no bytes (never published) binds: its use waits for a manifest");
}

}  // namespace

int main() {
  caps_match_layout();
  same_cap_bound();
  equivalent_bound();
  more_or_fewer_positions();
  va_one_byte_short();
  bytes_no_layout();
  other_shape();
  none_declared();
  degenerate_sizes();
  owner_long_after_short();
  owner_short_after_long();
  return flyx::test::finish("kv_draft_fit_test");
}
