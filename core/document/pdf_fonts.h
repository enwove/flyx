// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A PDF font as its text needs it: what its codes are as Unicode (its ToUnicode map, its encoding and differences) and
// how far each one's glyph advances.
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/document/pdf_object.h"

namespace flyx::document::pdf {

class Doc;

// A code point as text: ligatures spelled out, a no-break space as a space, controls, soft hyphens, replacement
// characters and private-use symbols (a symbol font's glyphs) left out.
void put_text(uint32_t cp, std::string* out);
// UTF-16BE code units as text.
void put_utf16(const uint16_t* units, size_t n, std::string* out);

// A code of up to four bytes, the first the highest.
uint32_t code_of(std::string_view bytes);

struct CMap {
  struct Space {
    uint32_t lo, hi;
    int bytes;
  };
  // Compact UTF-16 sequence: 1-2 code units stored inline, longer sequences sliced out of `pool`.
  struct Units {
    uint32_t u0_or_off = 0;
    uint16_t len = 0;
    uint16_t u1 = 0;
  };
  struct Range {
    uint32_t lo, hi;
    Units base;                  // ToUnicode: the first code's UTF-16, the last unit counting up
    uint32_t cid = 0;            // an encoding CMap: the first code's CID
  };
  std::vector<Space> space;
  std::vector<uint16_t> pool;
  std::unordered_map<uint32_t, Units> chars;
  std::unordered_map<uint32_t, uint32_t> cid_chars;
  // Sorted by their first code once read (finish()); reach[k]: the highest last code of ranges[0..k].
  std::vector<Range> ranges, cid_ranges;
  std::vector<uint32_t> reach, cid_reach;
  size_t mappings = 0;
  // Direct lookup table for codes 0..255 populated by finish() to bypass unordered_map/range search per glyph.
  Units fast_units[256] = {};
  uint64_t fast_hit[4] = {};

  Units store_units(const uint16_t* u, size_t n);
  void put_units(const Units& u, std::string* out) const {
    if (u.len == 0) return;
    if (u.len == 1) {
      put_text(u.u0_or_off, out);
      return;
    }
    if (u.len == 2) {
      const uint16_t pair[2] = {uint16_t(u.u0_or_off), u.u1};
      put_utf16(pair, 2, out);
      return;
    }
    put_utf16(pool.data() + u.u0_or_off, u.len, out);
  }
  bool empty() const { return chars.empty() && ranges.empty() && cid_chars.empty() && cid_ranges.empty(); }
  // The code at bytes[i...] and its length, by the codespace ranges (else `fallback` bytes).
  int code_length(std::string_view bytes, size_t i, int fallback) const;
  static void sort(std::vector<Range>* rs, std::vector<uint32_t>* reach);
  void finish();
  static constexpr size_t kMaxRangeUnits = 8;
  // The UTF-16 of `code` in a range whose text is two units or more: the first code's, the last unit counted up.
  size_t range_units(const Range& r, uint32_t code, uint16_t (&units)[kMaxRangeUnits]) const;
  // The range holding `code`: the last that starts at or before it, else (overlapping ranges) one of the few before
  // that whose reach still covers it.
  static const Range* range_of(const std::vector<Range>& rs, const std::vector<uint32_t>& reach, uint32_t code) {
    auto it = std::upper_bound(rs.begin(), rs.end(), code, [](uint32_t c, const Range& r) { return c < r.lo; });
    for (int tries = 0; it != rs.begin() && tries < 8; ++tries) {
      --it;
      if (reach[size_t(it - rs.begin())] < code) return nullptr;
      if (code <= it->hi) return &*it;
    }
    return nullptr;
  }
  bool unicode(uint32_t code, std::string* out) const {
    if (code < 256) {
      if (!(fast_hit[code >> 6] & (uint64_t(1) << (code & 63)))) return false;
      put_units(fast_units[code], out);
      return true;
    }
    if (!chars.empty()) {
      if (const auto it = chars.find(code); it != chars.end()) {
        put_units(it->second, out);
        return true;
      }
    }
    const Range* r = range_of(ranges, reach, code);
    if (!r || r->base.len == 0) return false;
    if (r->base.len == 1) {
      put_text(uint16_t(r->base.u0_or_off + (code - r->lo)), out);
      return true;
    }
    uint16_t units[kMaxRangeUnits];
    put_utf16(units, range_units(*r, code, units), out);
    return true;
  }
  bool cid(uint32_t code, uint32_t* out) const;
};

// A CMap's codespace, character and range mappings.  Its tokens are steps of b's work, the operands of each block an
// allowance of transient objects, and its entries kept nodes of b.
void parse_cmap(std::string_view data, CMap* m, Budget* b);

struct Font {
  bool composite = false, identity = true, utf16 = false, mono = false, symbolic = false;
  int code_bytes = 1;
  std::shared_ptr<const CMap> to_unicode, encoding;  // null: none (shared by the fonts whose stream it is)
  uint32_t simple[256] = {};
  int first_char = 0;
  std::vector<double> widths;
  double missing = 0, dw = 1000, scale = 0.001;
  struct CidWidth {
    uint32_t lo, hi;
    double w;
  };
  std::vector<CidWidth> cid_widths;  // sorted by lo

  // A glyph's advance in thousandths of the font size (the size's units for a Type3 font, by its FontMatrix).
  double width(uint32_t code, uint32_t cp) const;
};

// The font `dict` describes.
void load_font(Doc& doc, const Obj& dict, Font* f);

}  // namespace flyx::document::pdf
