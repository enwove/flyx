// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/document/pdf_fonts.h"

#include <cmath>
#include <cstring>

#include "core/document/pdf_file.h"
#include "core/document/pdf_glyphs.h"
#include "core/document/text.h"

namespace flyx::document::pdf {

void put_text(uint32_t cp, std::string* out) {
  if (cp >= 0x20 && cp < 0x7f) {
    out->push_back(char(cp));
    return;
  }
  switch (cp) {
    case 0xfb00: *out += "ff"; return;
    case 0xfb01: *out += "fi"; return;
    case 0xfb02: *out += "fl"; return;
    case 0xfb03: *out += "ffi"; return;
    case 0xfb04: *out += "ffl"; return;
    case 0xfb05: case 0xfb06: *out += "st"; return;
    case 0xa0: out->push_back(' '); return;
    case 0xad: case 0xfffd: case 0xfeff: return;
    default: break;
  }
  if (cp == '\t' || cp == '\n') {
    out->push_back(' ');
    return;
  }
  if (cp < 0x20 || cp == 0x7f || (cp >= 0x80 && cp < 0xa0) || (cp >= 0xd800 && cp <= 0xdfff) ||
      (cp >= 0xe000 && cp <= 0xf8ff) || cp > 0x10ffff)
    return;
  put_utf8(cp, out);
}

void put_utf16(const uint16_t* units, size_t n, std::string* out) {
  for (size_t i = 0; i < n; ++i) {
    uint32_t cp = units[i];
    if (cp >= 0xd800 && cp < 0xdc00 && i + 1 < n && units[i + 1] >= 0xdc00 && units[i + 1] < 0xe000)
      cp = 0x10000 + ((cp - 0xd800) << 10) + (units[++i] - 0xdc00);
    put_text(cp, out);
  }
}

uint32_t code_of(std::string_view bytes) {
  uint32_t v = 0;
  for (size_t i = 0; i < bytes.size() && i < 4; ++i) v = v << 8 | uint8_t(bytes[i]);
  return v;
}

CMap::Units CMap::store_units(const uint16_t* u, size_t n) {
  if (n == 0) return {};
  if (n == 1) return {u[0], 1, 0};
  if (n == 2) return {u[0], 2, u[1]};
  const uint32_t off = uint32_t(pool.size());
  pool.insert(pool.end(), u, u + n);
  return {off, uint16_t(n), 0};
}

int CMap::code_length(std::string_view bytes, size_t i, int fallback) const {
  for (int len = 1; len <= 4 && i + size_t(len) <= bytes.size(); ++len) {
    const uint32_t v = code_of(bytes.substr(i, size_t(len)));
    for (const auto& s : space)
      if (s.bytes == len && v >= s.lo && v <= s.hi) return len;
  }
  return std::min<int>(fallback, int(bytes.size() - i));
}

void CMap::sort(std::vector<Range>* rs, std::vector<uint32_t>* reach) {
  std::stable_sort(rs->begin(), rs->end(), [](const Range& x, const Range& y) { return x.lo < y.lo; });
  reach->clear();
  uint32_t top = 0;
  for (const auto& r : *rs) reach->push_back(top = std::max(top, r.hi));
}

void CMap::finish() {
  sort(&ranges, &reach);
  sort(&cid_ranges, &cid_reach);
  std::memset(fast_hit, 0, sizeof(fast_hit));
  for (uint32_t code = 0; code < 256; ++code) {
    if (const auto it = chars.find(code); it != chars.end()) {
      fast_units[code] = it->second;
      fast_hit[code >> 6] |= uint64_t(1) << (code & 63);
      continue;
    }
    const Range* r = range_of(ranges, reach, code);
    if (!r || r->base.len == 0) continue;
    if (r->base.len == 1) {
      fast_units[code] = {uint16_t(r->base.u0_or_off + (code - r->lo)), 1, 0};
    } else {
      uint16_t units[kMaxRangeUnits];
      const size_t n = range_units(*r, code, units);
      fast_units[code] = store_units(units, n);
    }
    fast_hit[code >> 6] |= uint64_t(1) << (code & 63);
  }
}

size_t CMap::range_units(const Range& r, uint32_t code, uint16_t (&units)[kMaxRangeUnits]) const {
  const size_t n = std::min<size_t>(r.base.len, kMaxRangeUnits);
  if (r.base.len == 2) {
    units[0] = uint16_t(r.base.u0_or_off);
    units[1] = r.base.u1;
  } else {
    std::memcpy(units, pool.data() + r.base.u0_or_off, n * sizeof(uint16_t));
  }
  units[n - 1] = uint16_t(units[n - 1] + (code - r.lo));
  return n;
}

bool CMap::cid(uint32_t code, uint32_t* out) const {
  if (const auto it = cid_chars.find(code); it != cid_chars.end()) return *out = it->second, true;
  if (const Range* r = range_of(cid_ranges, cid_reach, code)) return *out = r->cid + (code - r->lo), true;
  return false;
}

namespace {

constexpr size_t kMaxMappings = size_t(1) << 20;  // a CMap's entries (each also a kept node of the budget)
constexpr size_t kMaxSpaces = 64;                 // a CMap's codespace ranges (writers give one to four)

// A ToUnicode mapping's text: at most kMaxUnits UTF-16 units (a ligature's few letters; a longer one is cut).
constexpr size_t kMaxUnits = 32;
size_t utf16_units(std::string_view s, uint16_t* out) {
  s = s.substr(0, 2 * kMaxUnits);
  size_t n = 0;
  for (size_t i = 0; i + 1 < s.size(); i += 2) out[n++] = uint16_t(uint8_t(s[i]) << 8 | uint8_t(s[i + 1]));
  if (s.size() == 1) out[n++] = uint8_t(s[0]);
  return n;
}

}  // namespace

void parse_cmap(std::string_view data, CMap* m, Budget* b) {
  uint64_t allowance = kMaxTransient;
  Lexer L{reinterpret_cast<const uint8_t*>(data.data()), data.size(), 0, b, &allowance, false, false, false};
  std::vector<Obj> ops;
  ops.reserve(16);
  size_t nops = 0;
  Obj overflow;
  auto take = [&](auto&& each, size_t arity) {
    for (size_t k = 0; k + arity <= nops && b->ok(); k += arity) each(&ops[k]);
  };
  auto mapping = [&] { return m->mappings < kMaxMappings && b->take(&b->nodes, 1, Budget::kNodes) && ++m->mappings; };
  uint16_t ubuf[kMaxUnits];
  for (;;) {
    Obj* dst = nops < 3 * 10000 ? (nops == ops.size() ? &ops.emplace_back() : &ops[nops]) : &overflow;
    if (L.value(dst)) {
      if (nops < 3 * 10000) ++nops;
      continue;
    }
    if (L.stopped() || L.end()) break;
    const std::string_view w = L.word();
    if (w.empty()) {
      ++L.i;
      nops = 0;
      allowance = kMaxTransient;
      continue;
    }
    if (w == "endcodespacerange") {
      take([&](Obj* o) {
        if (o[0].t == Obj::kStr && o[1].t == Obj::kStr && !o[0].s.empty() && o[0].s.size() <= 4 &&
            m->space.size() < kMaxSpaces)
          m->space.push_back({code_of(o[0].s), code_of(o[1].s), int(o[0].s.size())});
      }, 2);
    } else if (w == "endbfchar") {
      take([&](Obj* o) {
        if (o[0].t != Obj::kStr || !mapping()) return;
        if (o[1].t == Obj::kStr) {
          const size_t n = utf16_units(o[1].s, ubuf);
          m->chars[code_of(o[0].s)] = m->store_units(ubuf, n);
        } else if (o[1].t == Obj::kName) {
          uint32_t cps[4];
          int k = 0;
          if (!glyph_unicode(o[1].s, cps, &k)) return;
          size_t n = 0;
          for (int j = 0; j < k; ++j) {
            if (cps[j] >= 0x10000) {
              ubuf[n++] = uint16_t(0xd800 + ((cps[j] - 0x10000) >> 10));
              ubuf[n++] = uint16_t(0xdc00 + ((cps[j] - 0x10000) & 0x3ff));
            } else {
              ubuf[n++] = uint16_t(cps[j]);
            }
          }
          m->chars[code_of(o[0].s)] = m->store_units(ubuf, n);
        }
      }, 2);
    } else if (w == "endbfrange") {
      take([&](Obj* o) {
        if (o[0].t != Obj::kStr || o[1].t != Obj::kStr) return;
        const uint32_t lo = code_of(o[0].s), hi = std::min(code_of(o[1].s), lo + 0xffffu);
        if (hi < lo) return;
        if (o[2].t == Obj::kStr) {
          if (mapping()) {
            const size_t n = utf16_units(o[2].s, ubuf);
            m->ranges.push_back({lo, hi, m->store_units(ubuf, n)});
          }
        } else if (o[2].t == Obj::kArr) {
          for (size_t k = 0; k < o[2].a.size() && lo + k <= hi && mapping(); ++k)
            if (o[2].a[k].t == Obj::kStr) {
              const size_t n = utf16_units(o[2].a[k].s, ubuf);
              m->chars[lo + uint32_t(k)] = m->store_units(ubuf, n);
            }
        }
      }, 3);
    } else if (w == "endcidrange") {
      take([&](Obj* o) {
        if (o[0].t == Obj::kStr && o[1].t == Obj::kStr && o[2].t == Obj::kNum && mapping())
          m->cid_ranges.push_back({code_of(o[0].s), code_of(o[1].s), {}, uint32_t(whole(o[2].n, 0, UINT32_MAX))});
      }, 3);
    } else if (w == "endcidchar") {
      take([&](Obj* o) {
        if (o[0].t == Obj::kStr && o[1].t == Obj::kNum && mapping())
          m->cid_chars[code_of(o[0].s)] = uint32_t(whole(o[1].n, 0, UINT32_MAX));
      }, 2);
    }
    nops = 0;
    allowance = kMaxTransient;
  }
  m->finish();
}

namespace {

constexpr std::array<uint16_t, 128> make_ascii_width() {
  std::array<uint16_t, 128> t{};
  for (int c = 0; c < 128; ++c) {
    if (c >= 'A' && c <= 'Z') t[size_t(c)] = 667;
    else if (c >= '0' && c <= '9') t[size_t(c)] = 556;
    else t[size_t(c)] = 500;
  }
  t[' '] = 278;
  for (const char c : std::string_view("iljtfI!|.,:;'")) t[size_t(uint8_t(c))] = 278;
  for (const char c : std::string_view("rs()[]-\"")) t[size_t(uint8_t(c))] = 333;
  for (const char c : std::string_view("mwMW")) t[size_t(uint8_t(c))] = 833;
  return t;
}
constexpr auto kDefaultAsciiWidth = make_ascii_width();

}  // namespace

double Font::width(uint32_t code, uint32_t cp) const {
  if (composite) {
    uint32_t cid = code;
    if (!identity && encoding && !encoding->cid(code, &cid)) cid = code;
    auto it = std::upper_bound(cid_widths.begin(), cid_widths.end(), cid,
                               [](uint32_t c, const CidWidth& r) { return c < r.lo; });
    if (it != cid_widths.begin() && cid <= (it - 1)->hi) return (it - 1)->w;
    return dw;
  }
  if (code >= uint32_t(first_char) && code - uint32_t(first_char) < widths.size() &&
      widths[code - uint32_t(first_char)] > 0)
    return widths[code - uint32_t(first_char)];
  if (missing > 0) return missing;
  // No widths (a standard font): a rough advance by the kind of character.
  if (mono) return 600;
  return cp < 128 ? double(kDefaultAsciiWidth[cp]) : 500.0;
}

void load_font(Doc& doc, const Obj& dict, Font* f) {
  Budget* const b = doc.budget();
  const Obj& subtype = doc.at(dict, "Subtype");
  const Obj& base = doc.at(dict, "BaseFont");
  const std::string& base_name = base.s;
  f->mono = base_name.find("Courier") != std::string::npos || base_name.find("Mono") != std::string::npos;
  f->to_unicode = doc.cmap(doc.at(dict, "ToUnicode"));
  if (f->to_unicode && f->to_unicode->empty()) f->to_unicode.reset();
  b->take(&b->nodes, 8, Budget::kNodes);  // the font itself
  if (subtype.s == "Type0") {
    f->composite = true;
    f->code_bytes = 2;
    const Obj& enc = doc.at(dict, "Encoding");
    if (enc.t == Obj::kName) {
      const std::string& e = enc.s;
      f->identity = e == "Identity-H" || e == "Identity-V";
      f->utf16 = e.starts_with("Uni") && (e.find("-UCS2-") != std::string::npos ||
                                          e.find("-UTF16-") != std::string::npos);
    } else if (enc.t == Obj::kStream) {
      f->encoding = doc.cmap(enc);
      f->identity = false;
    }
    const Obj& kids = doc.at(dict, "DescendantFonts");
    const Obj& desc = kids.t == Obj::kArr && !kids.a.empty() ? doc.get(kids.a[0]) : kNull;
    f->dw = num(doc.at(desc, "DW"), 1000);
    const Obj& w = doc.at(desc, "W");
    auto width_entry = [&] {
      return f->cid_widths.size() < kMaxMappings && b->take(&b->nodes, 1, Budget::kNodes);
    };
    for (size_t k = 0; w.t == Obj::kArr && k < w.a.size() && b->ok();) {
      const double first = num(doc.get(w.a[k]));
      if (k + 1 < w.a.size() && doc.get(w.a[k + 1]).t == Obj::kArr) {
        const Obj& list = doc.get(w.a[k + 1]);
        for (size_t j = 0; j < list.a.size() && width_entry(); ++j) {
          const uint32_t cid = uint32_t(whole(first, 0, 1 << 24)) + uint32_t(j);
          f->cid_widths.push_back({cid, cid, num(doc.get(list.a[j]), f->dw)});
        }
        k += 2;
      } else if (k + 2 < w.a.size()) {
        if (!width_entry()) break;
        const long long last = whole(doc.get(w.a[k + 1]), 0, 0, 1 << 24);
        f->cid_widths.push_back({uint32_t(whole(first, 0, 1 << 24)), uint32_t(last), num(doc.get(w.a[k + 2]), f->dw)});
        k += 3;
      } else {
        break;
      }
    }
    std::stable_sort(f->cid_widths.begin(), f->cid_widths.end(),
                     [](const Font::CidWidth& x, const Font::CidWidth& y) { return x.lo < y.lo; });
    const Obj& fd = doc.at(desc, "FontDescriptor");
    f->mono = f->mono || (whole(doc.at(fd, "Flags"), 0, 0, 1 << 30) & 1);
    return;
  }
  // A simple font: its encoding, then its differences.
  const Obj& fd = doc.at(dict, "FontDescriptor");
  const int flags = int(whole(doc.at(fd, "Flags"), 0, 0, 1 << 30));
  f->mono = f->mono || (flags & 1);
  f->symbolic = base_name.find("Symbol") != std::string::npos || base_name.find("Dingbats") != std::string::npos;
  BaseEncoding enc = subtype.s == "TrueType" ? BaseEncoding::kWinAnsi : BaseEncoding::kStandard;
  const Obj& e = doc.at(dict, "Encoding");
  const Obj& named = e.t == Obj::kName ? e : doc.at(e, "BaseEncoding");
  if (named.s == "WinAnsiEncoding") enc = BaseEncoding::kWinAnsi;
  else if (named.s == "MacRomanEncoding") enc = BaseEncoding::kMacRoman;
  else if (named.s == "StandardEncoding") enc = BaseEncoding::kStandard;
  if (!f->symbolic || named.t == Obj::kName)
    for (int c = 0; c < 256; ++c) f->simple[c] = encoding_unicode(enc, uint8_t(c));
  const Obj& diffs = doc.at(e, "Differences");
  int code = 0;
  for (const auto& item : diffs.t == Obj::kArr ? diffs.a : kNull.a) {
    const Obj& v = doc.get(item);
    if (v.t == Obj::kNum) {
      code = int(whole(v.n, -1, 256));
    } else if (v.t == Obj::kName) {
      if (code >= 0 && code < 256) {
        uint32_t cps[4];
        int k = 0;
        f->simple[code] = 0;
        if (glyph_unicode(v.s, cps, &k)) {
          // A ligature named by its letters ("f_f_i") as its ligature character, which is spelled out again.
          const std::string letters(cps, cps + k);
          f->simple[code] = k == 1               ? cps[0]
                            : letters == "ff"    ? 0xfb00
                            : letters == "fi"    ? 0xfb01
                            : letters == "fl"    ? 0xfb02
                            : letters == "ffi"   ? 0xfb03
                            : letters == "ffl"   ? 0xfb04
                                                 : cps[0];
        }
      }
      ++code;
    }
  }
  f->first_char = int(whole(doc.at(dict, "FirstChar"), 0, 0, 1 << 24));
  const Obj& widths = doc.at(dict, "Widths");
  if (widths.t == Obj::kArr && b->take(&b->nodes, widths.a.size() / 4, Budget::kNodes))
    for (const auto& item : widths.a) f->widths.push_back(num(doc.get(item)));
  f->missing = num(doc.at(fd, "MissingWidth"));
  if (subtype.s == "Type3") {
    const Obj& fm = doc.at(dict, "FontMatrix");
    if (fm.a.size() >= 1) f->scale = std::abs(num(doc.get(fm.a[0]), 0.001));
    if (!std::isfinite(f->scale) || f->scale <= 0) f->scale = 0.001;
  }
}

}  // namespace flyx::document::pdf
