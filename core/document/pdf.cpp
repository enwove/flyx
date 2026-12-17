// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// PDF (ISO 32000) read for its text: the cross-reference tables and streams (and object streams) that locate the
// objects, the page tree, each page's content streams through FlateDecode, LZWDecode, ASCIIHexDecode, ASCII85Decode
// and RunLengthDecode (PNG and TIFF predictors), its fonts' ToUnicode maps and simple encodings (Standard, WinAnsi,
// MacRoman, /Differences), and the text operators (BT ... ET: Tj, TJ, ', ", Td, TD, Tm, T*) with the positions
// their glyphs are drawn at (a new line where the baseline moves, a space where a gap opens).  A page that shows
// almost no text but draws a raster image (a scan) can give that image (JPEG as it is; Flate or raw samples in
// gray, RGB, CMYK or indexed color as a BMP), at most 2048 pixels a side.  A damaged cross-reference is rebuilt by
// scanning the file for its objects.  Encrypted files are refused.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define FLYX_PDF_SSE2 1
#else
#define FLYX_PDF_SSE2 0
#endif

#include "core/document/formats.h"
#include "core/document/inflate.h"
#include "core/document/pdf_glyphs.h"
#include "core/document/text.h"
#include "core/vision/image.h"

namespace flyx::document {
namespace pdf {
namespace {

// ---- objects ------------------------------------------------------------------------------------------------------

struct Obj {
  struct Dict {
    std::vector<std::string> keys;
    std::vector<Obj> vals;
    size_t data = 0, len = 0;  // kStream: its bytes in the file
  };
  enum Type : uint8_t { kNull, kBool, kNum, kName, kStr, kArr, kDict, kRef, kStream } t = kNull;
  bool b = false;
  int ref = 0;
  double n = 0;
  std::string s;            // kName (without the slash), kStr (bytes)
  std::vector<Obj> a;       // kArr
  std::unique_ptr<Dict> d;  // kDict, kStream: allocated only for dictionaries/streams

  Obj() = default;
  Obj(Obj&&) noexcept = default;
  Obj& operator=(Obj&&) noexcept = default;
  Obj(const Obj& o)
      : t(o.t), b(o.b), ref(o.ref), n(o.n), s(o.s), a(o.a), d(o.d ? std::make_unique<Dict>(*o.d) : nullptr) {}
  Obj& operator=(const Obj& o) {
    if (this == &o) return *this;
    t = o.t;
    b = o.b;
    ref = o.ref;
    n = o.n;
    s = o.s;
    a = o.a;
    if (o.d) d = std::make_unique<Dict>(*o.d);
    else d.reset();
    return *this;
  }

  bool dict() const { return t == kDict || t == kStream; }
  Dict& ensure_dict() {
    if (!d) d = std::make_unique<Dict>();
    return *d;
  }
  size_t dict_size() const { return d ? d->keys.size() : 0; }
  size_t stream_data() const { return d ? d->data : 0; }
  size_t stream_len() const { return d ? d->len : 0; }
  void reset() {
    t = kNull;
    b = false;
    ref = 0;
    n = 0;
    if (!s.empty()) s.clear();
    if (!a.empty()) a.clear();
    if (d) {
      d->keys.clear();
      d->vals.clear();
      d->data = 0;
      d->len = 0;
    }
  }
  const Obj* find(std::string_view key) const {
    if (!d) return nullptr;
    for (size_t i = 0; i < d->keys.size(); ++i)
      if (d->keys[i] == key) return &d->vals[i];
    return nullptr;
  }
};
const Obj kNull;

constexpr std::array<uint8_t, 256> make_char_class() {
  std::array<uint8_t, 256> t{};
  for (uint8_t c : {uint8_t(0), uint8_t(9), uint8_t(10), uint8_t(12), uint8_t(13), uint8_t(32)}) t[c] = 1;
  for (uint8_t c : {'(', ')', '<', '>', '[', ']', '{', '}', '/', '%'}) t[c] = 2;
  return t;
}
constexpr std::array<int8_t, 256> make_hex_val() {
  std::array<int8_t, 256> t{};
  for (auto& v : t) v = -1;
  for (int c = '0'; c <= '9'; ++c) t[size_t(c)] = int8_t(c - '0');
  for (int c = 'a'; c <= 'f'; ++c) t[size_t(c)] = int8_t(c - 'a' + 10);
  for (int c = 'A'; c <= 'F'; ++c) t[size_t(c)] = int8_t(c - 'A' + 10);
  return t;
}
constexpr auto kCharClass = make_char_class();
constexpr auto kHexVal = make_hex_val();

inline bool ws(uint8_t c) { return kCharClass[c] == 1; }
inline bool delim(uint8_t c) { return kCharClass[c] == 2; }
inline bool regular(uint8_t c) { return kCharClass[c] == 0; }
inline int hexval(uint8_t c) { return kHexVal[c]; }

// Decode PDF hex digits in [p, p + end), skipping whitespace/non-hex and padding an odd final nibble with 0.
void decode_hex_bytes(const uint8_t* p, size_t end, std::string* out) {
  constexpr size_t kBuf = 1024;
  char buf[kBuf];
  size_t bn = 0;
  auto flush = [&]() {
    if (bn) {
      out->append(buf, bn);
      bn = 0;
    }
  };
  if (end >= 32) out->reserve(out->size() + std::min<size_t>((end + 1) / 2, 65536));
  int hi = -1;
  size_t i = 0;
  while (i < end) {
    if (hi < 0) {
      while (i + 8 <= end && bn + 4 <= kBuf) {
        const int d0 = kHexVal[p[i]], d1 = kHexVal[p[i + 1]];
        const int d2 = kHexVal[p[i + 2]], d3 = kHexVal[p[i + 3]];
        const int d4 = kHexVal[p[i + 4]], d5 = kHexVal[p[i + 5]];
        const int d6 = kHexVal[p[i + 6]], d7 = kHexVal[p[i + 7]];
        if ((d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7) < 0) break;
        buf[bn] = char((d0 << 4) | d1);
        buf[bn + 1] = char((d2 << 4) | d3);
        buf[bn + 2] = char((d4 << 4) | d5);
        buf[bn + 3] = char((d6 << 4) | d7);
        bn += 4;
        i += 8;
      }
      while (i + 2 <= end && bn < kBuf) {
        const int d0 = kHexVal[p[i]], d1 = kHexVal[p[i + 1]];
        if ((d0 | d1) < 0) break;
        buf[bn++] = char((d0 << 4) | d1);
        i += 2;
      }
      if (bn >= kBuf - 4) flush();
      if (i >= end) break;
    }
    const int d = kHexVal[p[i++]];
    if (d < 0) continue;
    if (hi < 0) {
      hi = d;
    } else {
      if (bn == kBuf) flush();
      buf[bn++] = char((hi << 4) | d);
      hi = -1;
    }
  }
  if (hi >= 0) {
    if (bn == kBuf) flush();
    buf[bn++] = char(hi << 4);
  }
  flush();
}

inline size_t scan_literal_run(const uint8_t* p, size_t n) noexcept {
  // Fast inline check for the very common 1..7-byte PDF TJ kerning literal strings before touching SSE2.
  const size_t short_lim = n < 8 ? n : 8;
  for (size_t k = 0; k < short_lim; ++k) {
    const uint8_t c = p[k];
    if (c == '\\' || c == '(' || c == ')') return k;
  }
  size_t run = short_lim;
#if FLYX_PDF_SSE2
  if (n - run >= 16) {
    const __m128i v_bs = _mm_set1_epi8('\\');
    const __m128i v_lp = _mm_set1_epi8('(');
    const __m128i v_rp = _mm_set1_epi8(')');
    while (run + 16 <= n) {
      const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + run));
      const __m128i m =
          _mm_or_si128(_mm_cmpeq_epi8(v, v_bs), _mm_or_si128(_mm_cmpeq_epi8(v, v_lp), _mm_cmpeq_epi8(v, v_rp)));
      const unsigned mask = unsigned(_mm_movemask_epi8(m));
      if (mask != 0) return run + size_t(std::countr_zero(mask));
      run += 16;
    }
  }
#endif
  while (run < n && p[run] != '\\' && p[run] != '(' && p[run] != ')') ++run;
  return run;
}

const uint8_t* find_bytes(const uint8_t* p, const uint8_t* end, const char* needle, size_t nlen) {
  if (nlen == 0) return p;
  const uint8_t first = uint8_t(needle[0]);
  while (p + nlen <= end) {
    const auto* hit = static_cast<const uint8_t*>(std::memchr(p, first, size_t(end - p) - nlen + 1));
    if (!hit) return end;
    if (nlen == 1 || std::memcmp(hit + 1, needle + 1, nlen - 1) == 0) return hit;
    p = hit + 1;
  }
  return end;
}

constexpr int kMaxDepth = 64;
constexpr size_t kMaxArrayItems = size_t(1) << 16;  // elements of one array kept
constexpr size_t kMaxDictKeys = size_t(1) << 12;    // keys of one dictionary kept (a lookup scans them)
constexpr long long kMaxObjects = 1 << 21;          // object numbers
constexpr size_t kMaxLoaded = 500000;               // objects parsed and kept for one document
constexpr int kMaxNesting = 64;                     // objects loading other objects (object streams, lengths)
// Objects one operator's operands may hold, or one object parsed and dropped (the file scanned for its objects).
constexpr uint64_t kMaxTransient = uint64_t(1) << 17;

// PDF's tokens over bytes: objects, and the keywords (operators) between them.  Each object read is a step of b's
// work and one of *nodes (b's kept objects, or an allowance for objects parsed and soon dropped); with `soft`, the
// allowance running out only ends the parse (exhausted), without failing the document.  The bytes scanned (white
// space, comments, strings, names, keywords) are work too, and a kept object's strings and names are bytes kept
// (b's expand): one object of a huge string, named by many numbers, is refused rather than kept once for each.
struct Lexer {
  const uint8_t* p = nullptr;
  size_t n = 0, i = 0;
  Budget* b = nullptr;
  uint64_t* nodes = nullptr;
  bool soft = false, exhausted = false, allow_refs = true;

  bool stopped() const { return exhausted || (b && !b->ok()); }
  void scanned(size_t from) {
    if (b && i > from) b->scan(i - from);
  }
  bool keep(const std::string& s) {
    return !b || nodes != &b->nodes || b->take(&b->expand, s.size(), Budget::kExpand);
  }
  bool spend() {
    if (!b) return true;
    if (!b->step_fast()) return false;
    if (!nodes) return true;
    if (*nodes == 0) {
      exhausted = true;
      if (!soft && b->ok()) b->hit = Budget::kNodes;
      return false;
    }
    --*nodes;
    return true;
  }
  void skip() {
    const uint8_t* const ptr = p;
    const size_t len = n;
    size_t pos = i;
    const size_t from = pos;
    while (pos < len) {
      if (ws(ptr[pos])) {
        ++pos;
      } else if (ptr[pos] == '%') {
        // A comment, to its line's end: looked for a block at a time, so a long one is cheap (each byte is looked at
        // at most twice).
        for (;;) {
          const size_t block = std::min<size_t>(len - pos, 4096);
          const auto* lf = static_cast<const uint8_t*>(std::memchr(ptr + pos, '\n', block));
          const size_t span = lf ? size_t(lf - (ptr + pos)) : block;
          if (const auto* cr = static_cast<const uint8_t*>(std::memchr(ptr + pos, '\r', span))) {
            pos = size_t(cr - ptr);
            break;
          }
          pos += span;
          if (lf || pos >= len) break;
        }
      } else {
        break;
      }
    }
    i = pos;
    scanned(from);
  }
  bool end() {
    skip();
    return i >= n;
  }
  std::string_view word() {
    skip();
    const size_t s = i;
    while (i < n && regular(p[i])) ++i;
    scanned(s);
    return {reinterpret_cast<const char*>(p) + s, i - s};
  }
  // A non-negative integer here (and nothing more of a number), or false with i unchanged.
  bool integer(long long* v) {
    skip();
    size_t j = i;
    long long x = 0;
    while (j < n && p[j] >= '0' && p[j] <= '9' && x < (1ll << 40)) x = x * 10 + (p[j++] - '0');
    if (b && j > i) b->scan(j - i);
    if (j == i || (j < n && regular(p[j]))) return false;
    *v = x;
    i = j;
    return true;
  }
  double number() {
    const size_t from = i;
    bool neg = false, any = false;
    while (i < n && (p[i] == '+' || p[i] == '-')) neg = p[i++] == '-' ? !neg : neg;
    uint64_t iv = 0;
    int idigits = 0;
    while (i < n && p[i] >= '0' && p[i] <= '9' && idigits < 15) {
      iv = iv * 10 + uint64_t(p[i++] - '0');
      ++idigits;
      any = true;
    }
    double v = double(iv), scale = 0;
    for (; i < n && ((p[i] >= '0' && p[i] <= '9') || p[i] == '.'); ++i) {
      if (p[i] == '.') {
        if (scale) break;
        scale = 1;
        continue;
      }
      any = true;
      v = v * 10 + (p[i] - '0');
      if (scale) scale *= 10;
    }
    while (i < n && regular(p[i])) ++i;  // the rest of a malformed number
    scanned(from);
    if (!any) return 0;
    if (scale) v /= scale;
    return neg ? -v : v;
  }
  void literal(std::string* out) {
    const size_t from = i++;
    const size_t first = scan_literal_run(p + i, n - i);
    if (i + first < n && p[i + first] == ')') {
      out->assign(reinterpret_cast<const char*>(p) + i, first);
      i += first + 1;
      scanned(from);
      return;
    }
    if (first > 0) {
      out->append(reinterpret_cast<const char*>(p) + i, first);
      i += first;
    }
    int depth = 1;
    while (i < n) {
      const uint8_t c = p[i++];
      if (c == '\\') {
        if (i >= n) break;
        const uint8_t e = p[i++];
        switch (e) {
          case 'n': out->push_back('\n'); break;
          case 'r': out->push_back('\r'); break;
          case 't': out->push_back('\t'); break;
          case 'b': out->push_back('\b'); break;
          case 'f': out->push_back('\f'); break;
          case '\r':
            if (i < n && p[i] == '\n') ++i;
            break;
          case '\n': break;
          default:
            if (e >= '0' && e <= '7') {
              int v = e - '0';
              for (int k = 0; k < 2 && i < n && p[i] >= '0' && p[i] <= '7'; ++k) v = v * 8 + (p[i++] - '0');
              out->push_back(char(v & 0xff));
            } else {
              out->push_back(char(e));
            }
        }
      } else if (c == '(') {
        ++depth;
        out->push_back('(');
      } else if (c == ')') {
        if (--depth == 0) break;
        out->push_back(')');
      } else {
        out->push_back(char(c));
      }
      const size_t span = scan_literal_run(p + i, n - i);
      if (span > 0) {
        out->append(reinterpret_cast<const char*>(p) + i, span);
        i += span;
      }
    }
    scanned(from);
  }
  void hex(std::string* out) {
    const size_t from = i++;
    const auto* end_ptr = static_cast<const uint8_t*>(std::memchr(p + i, '>', n - i));
    const size_t end = end_ptr ? size_t(end_ptr - p) : n;
    decode_hex_bytes(p + i, end - i, out);
    i = end < n ? end + 1 : end;
    scanned(from);
  }
  void name(std::string* out) {
    const size_t from = i++;
    while (i < n && regular(p[i])) {
      size_t run = i;
      while (run < n && regular(p[run]) && p[run] != '#') ++run;
      if (run > i) {
        out->append(reinterpret_cast<const char*>(p) + i, run - i);
        i = run;
        if (i >= n || !regular(p[i])) break;
      }
      if (p[i] == '#' && i + 2 < n && hexval(p[i + 1]) >= 0 && hexval(p[i + 2]) >= 0) {
        out->push_back(char(hexval(p[i + 1]) * 16 + hexval(p[i + 2])));
        i += 3;
      } else {
        out->push_back(char(p[i++]));
      }
    }
    scanned(from);
  }
  // One object here.  False at a keyword (i left at it), at a stray delimiter (i past it), at the end, or where the
  // budget ran out (stopped()).
  bool value(Obj* out, int depth = 0) {
    skip();
    return value_at(out, depth, /*fresh=*/false);
  }
  bool value_at(Obj* out, int depth, bool fresh) {
    if (i >= n || depth > kMaxDepth || stopped() || !spend()) return false;
    const uint8_t c = p[i];
    if (!fresh) out->reset();
    if (c == '(') {
      out->t = Obj::kStr;
      literal(&out->s);
      return keep(out->s);
    }
    if (c == '+' || c == '-' || c == '.' || (c >= '0' && c <= '9')) {
      if (allow_refs && c >= '0' && c <= '9') {
        const size_t start = i;
        long long num = 0, gen = 0;
        if (integer(&num)) {
          const size_t after = i;
          if (integer(&gen)) {
            skip();
            if (i < n && p[i] == 'R' && (i + 1 >= n || !regular(p[i + 1]))) {
              ++i;
              out->t = Obj::kRef;
              out->ref = num < (1ll << 31) ? int(num) : 0;
              return true;
            }
          }
          i = after;
          out->t = Obj::kNum;
          out->n = double(num);
          return true;
        }
        i = start;
      }
      out->t = Obj::kNum;
      out->n = number();
      return true;
    }
    if (c == '/') {
      out->t = Obj::kName;
      name(&out->s);
      return keep(out->s);
    }
    if (c == '<') {
      if (i + 1 < n && p[i + 1] == '<') {
        i += 2;
        out->t = Obj::kDict;
        Obj::Dict& dict = out->ensure_dict();
        for (;;) {
          skip();
          if (i >= n || stopped()) return true;
          if (p[i] == '>') {
            i += (i + 1 < n && p[i + 1] == '>') ? 2 : 1;
            return true;
          }
          if (p[i] != '/') {
            Obj ignored;
            const size_t at = i;
            if (!value_at(&ignored, depth + 1, /*fresh=*/true) && i == at && !stopped()) {
              if (word().empty()) ++i;
            }
            continue;
          }
          std::string key;
          name(&key);
          if (!keep(key)) return true;
          Obj v;
          const size_t at = i;
          if (!value(&v, depth + 1)) {
            if (stopped()) return true;
            skip();
            if (i < n && p[i] == '>') v = Obj{};
            else if (i == at && word().empty() && i < n) ++i;
          }
          if (dict.keys.size() < kMaxDictKeys) {
            dict.keys.push_back(std::move(key));
            dict.vals.push_back(std::move(v));
          }
        }
      }
      out->t = Obj::kStr;
      hex(&out->s);
      return keep(out->s);
    }
    if (c == '[') {
      ++i;
      out->t = Obj::kArr;
      for (;;) {
        skip();
        if (i >= n || stopped()) return true;
        if (p[i] == ']') {
          ++i;
          return true;
        }
        const size_t at = i;
        if (out->a.size() < kMaxArrayItems) {
          Obj& elem = out->a.emplace_back();
          if (value_at(&elem, depth + 1, /*fresh=*/true)) continue;
          out->a.pop_back();
        } else {
          Obj discarded;
          if (value_at(&discarded, depth + 1, /*fresh=*/true)) continue;
        }
        if (i == at && !stopped() && word().empty() && i < n) ++i;
      }
    }
    if (c == ')' || c == '>' || c == ']' || c == '{' || c == '}') {
      ++i;
      return false;
    }
    const size_t at = i;
    const std::string_view w = word();
    if (w == "true" || w == "false") {
      out->t = Obj::kBool;
      out->b = w == "true";
      return true;
    }
    if (w == "null") return true;
    i = at;
    return false;
  }
};

double num(const Obj& o, double dflt = 0) { return o.t == Obj::kNum && std::isfinite(o.n) ? o.n : dflt; }
// A whole number from an object, within [lo, hi] (dflt where it is not a number).
long long whole(const Obj& o, long long dflt, long long lo, long long hi) {
  const double v = num(o, double(dflt));
  if (!(v >= double(lo))) return lo;
  if (v >= double(hi)) return hi;
  return (long long)v;
}
long long whole(double v, long long lo, long long hi) {
  if (!(v >= double(lo))) return lo;
  if (v >= double(hi)) return hi;
  return (long long)v;
}

// ---- streams ------------------------------------------------------------------------------------------------------

bool ascii_hex(std::string_view in, std::string* out) {
  const auto* p = reinterpret_cast<const uint8_t*>(in.data());
  const auto* end_ptr = static_cast<const uint8_t*>(std::memchr(p, '>', in.size()));
  const size_t end = end_ptr ? size_t(end_ptr - p) : in.size();
  decode_hex_bytes(p, end, out);
  return true;
}

bool ascii85(std::string_view in, std::string* out) {
  const auto* p = reinterpret_cast<const uint8_t*>(in.data());
  const auto* end_ptr = static_cast<const uint8_t*>(std::memchr(p, '~', in.size()));
  const size_t n = end_ptr ? size_t(end_ptr - p) : in.size();
  if (n >= 32) out->reserve(out->size() + std::min<size_t>((n / 5) * 4 + 4, 65536));
  constexpr size_t kBuf = 1024;
  char buf[kBuf];
  size_t bn = 0;
  auto flush = [&]() {
    if (bn) {
      out->append(buf, bn);
      bn = 0;
    }
  };
  auto put4 = [&](uint32_t v) {
    if (bn + 4 > kBuf) flush();
    buf[bn] = char(v >> 24);
    buf[bn + 1] = char((v >> 16) & 0xff);
    buf[bn + 2] = char((v >> 8) & 0xff);
    buf[bn + 3] = char(v & 0xff);
    bn += 4;
  };
  uint32_t group = 0;
  int k = 0;
  size_t i = 0;
  while (i < n) {
    if (k == 0) {
      while (i + 5 <= n) {
        const uint32_t c0 = uint32_t(p[i]) - '!';
        const uint32_t c1 = uint32_t(p[i + 1]) - '!';
        const uint32_t c2 = uint32_t(p[i + 2]) - '!';
        const uint32_t c3 = uint32_t(p[i + 3]) - '!';
        const uint32_t c4 = uint32_t(p[i + 4]) - '!';
        if (c0 >= 85u || c1 >= 85u || c2 >= 85u || c3 >= 85u || c4 >= 85u) break;
        put4((((c0 * 85u + c1) * 85u + c2) * 85u + c3) * 85u + c4);
        i += 5;
      }
      if (i >= n) break;
    }
    const uint8_t c = p[i++];
    if (ws(c)) continue;
    if (c == 'z' && k == 0) {
      put4(0);
      continue;
    }
    if (c < '!' || c > 'u') {
      flush();
      return false;
    }
    group = group * 85u + uint32_t(c - '!');
    if (++k == 5) {
      put4(group);
      group = 0;
      k = 0;
    }
  }
  if (k > 1) {
    for (int pad = k; pad < 5; ++pad) group = group * 85u + 84u;
    if (bn + 4 > kBuf) flush();
    for (int b = 0; b < k - 1; ++b) buf[bn++] = char((group >> (24 - 8 * b)) & 0xff);
  }
  flush();
  return true;
}

bool run_length(std::string_view in, std::string* out, size_t limit) {
  for (size_t i = 0; i < in.size();) {
    const uint8_t len = uint8_t(in[i++]);
    if (len == 128) break;
    if (len < 128) {
      const size_t take = std::min<size_t>(len + 1, in.size() - i);
      if (out->size() + take > limit) return false;
      out->append(in.substr(i, take));
      i += take;
    } else {
      if (i >= in.size()) break;
      if (out->size() + (257 - len) > limit) return false;
      out->append(size_t(257 - len), in[i++]);
    }
  }
  return true;
}

// LZW as TIFF and PDF write it: 9 to 12 bit codes, 256 clears, 257 ends.
bool lzw(std::string_view in, bool early, std::string* out, size_t limit) {
  int16_t prefix[4096];
  uint8_t suffix[4096];
  char rev[4098];
  for (int c = 0; c < 258; ++c) {
    prefix[c] = -1;
    suffix[c] = uint8_t(c);
  }
  int tbl_size = 258;
  const auto* p = reinterpret_cast<const uint8_t*>(in.data());
  const size_t n = in.size();
  const size_t cap_left = limit - std::min(out->size(), limit);
  out->reserve(out->size() + std::min<size_t>(n * 2, std::min<size_t>(cap_left, 65536)));
  char obuf[1024];
  size_t obn = 0;
  size_t total = out->size();
  auto flush = [&]() {
    if (obn) {
      out->append(obuf, obn);
      obn = 0;
    }
  };
  uint64_t buf = 0;
  int bits = 0, width = 9, last = -1;
  size_t i = 0;
  for (;;) {
    if (bits < width) {
      if (i + 4 <= n && bits <= 32) {
        const uint32_t w = (uint32_t(p[i]) << 24) | (uint32_t(p[i + 1]) << 16) | (uint32_t(p[i + 2]) << 8) | p[i + 3];
        buf = (buf << 32) | w;
        bits += 32;
        i += 4;
      } else {
        while (bits < width && i < n) {
          buf = (buf << 8) | p[i++];
          bits += 8;
        }
      }
      if (bits < width) break;
    }
    const int code = int((buf >> (bits - width)) & ((uint64_t(1) << width) - 1));
    bits -= width;
    if (code == 256) {
      tbl_size = 258;
      width = 9;
      last = -1;
      continue;
    }
    if (code == 257) break;
    if (code < 256) {
      if (total + 1 > limit) {
        flush();
        return false;
      }
      if (obn == sizeof(obuf)) flush();
      obuf[obn++] = char(code);
      ++total;
      if (last >= 0 && tbl_size < 4096) {
        prefix[tbl_size] = int16_t(last);
        suffix[tbl_size] = uint8_t(code);
        ++tbl_size;
      }
    } else {
      const bool kw = (code == tbl_size && last >= 0);
      if (code > tbl_size || (code == tbl_size && last < 0)) {
        flush();
        return total > 0;
      }
      char* end_r = rev + 4097;
      char* cur = end_r;
      int c = kw ? last : code;
      while (c >= 0 && cur > rev) {
        *--cur = char(suffix[c]);
        c = prefix[c];
      }
      const uint8_t first_ch = uint8_t(*cur);
      if (kw) *end_r++ = char(first_ch);
      const size_t elen = size_t(end_r - cur);
      if (last >= 0 && tbl_size < 4096) {
        prefix[tbl_size] = int16_t(last);
        suffix[tbl_size] = first_ch;
        ++tbl_size;
      }
      if (total + elen > limit) {
        flush();
        return false;
      }
      total += elen;
      if (elen <= sizeof(obuf) - obn) {
        std::memcpy(obuf + obn, cur, elen);
        obn += elen;
      } else {
        flush();
        if (elen <= sizeof(obuf)) {
          std::memcpy(obuf, cur, elen);
          obn = elen;
        } else {
          out->append(cur, elen);
        }
      }
    }
    last = code;
    const int next = tbl_size + (early ? 1 : 0);
    width = next >= 2048 ? 12 : next >= 1024 ? 11 : next >= 512 ? 10 : 9;
  }
  flush();
  return true;
}

// PNG (10..15) and TIFF (2) predictors, as /DecodeParms gives them.
void unpredict(const Obj* parms, std::string* data) {
  if (!parms || !parms->dict()) return;
  const Obj* pred = parms->find("Predictor");
  const int predictor = pred ? int(whole(*pred, 1, 0, 100)) : 1;
  if (predictor < 2) return;
  const Obj* c = parms->find("Colors");
  const Obj* b = parms->find("BitsPerComponent");
  const Obj* w = parms->find("Columns");
  const int colors = c ? int(whole(*c, 1, 1, 32)) : 1;
  const int bpc = b ? int(whole(*b, 8, 1, 16)) : 8;
  const int columns = w ? int(whole(*w, 1, 1, 1 << 20)) : 1;
  const size_t row = (size_t(colors) * bpc * columns + 7) / 8;
  if (row + 1 > data->size()) return;  // not one whole row
  const size_t bpp = std::max<size_t>(1, size_t(colors) * bpc / 8);
  if (predictor == 2) {
    if (bpc != 8) return;
    for (size_t r = 0; r + row <= data->size(); r += row)
      for (size_t x = bpp; x < row; ++x)
        (*data)[r + x] = char(uint8_t((*data)[r + x]) + uint8_t((*data)[r + x - bpp]));
    return;
  }
  const size_t head = std::min(bpp, row);
  const size_t nrows = data->size() / (1 + row);
  std::string out(nrows * row, '\0');
  const auto* raw_bytes = reinterpret_cast<const uint8_t*>(data->data());
  auto* out_bytes = reinterpret_cast<uint8_t*>(out.data());
  for (size_t r = 0; r < nrows; ++r) {
    const uint8_t type = raw_bytes[r * (1 + row)];
    const uint8_t* src = raw_bytes + r * (1 + row) + 1;
    uint8_t* dst = out_bytes + r * row;
    if (r == 0) {
      // Prior row is all zeros: Up(2) is identity, Paeth(4) always selects left (pa=0 <= pb,pc).
      switch (type) {
        case 1:
        case 4:
          std::memcpy(dst, src, head);
          for (size_t x = head; x < row; ++x) dst[x] = uint8_t(src[x] + dst[x - bpp]);
          break;
        case 3:
          std::memcpy(dst, src, head);
          for (size_t x = head; x < row; ++x) dst[x] = uint8_t(src[x] + (dst[x - bpp] >> 1));
          break;
        default:
          std::memcpy(dst, src, row);
          break;
      }
      continue;
    }
    const uint8_t* up_row = dst - row;
    switch (type) {
      case 1:
        std::memcpy(dst, src, head);
        for (size_t x = head; x < row; ++x) dst[x] = uint8_t(src[x] + dst[x - bpp]);
        break;
      case 2:
        for (size_t x = 0; x < row; ++x) dst[x] = uint8_t(src[x] + up_row[x]);
        break;
      case 3:
        for (size_t x = 0; x < head; ++x) dst[x] = uint8_t(src[x] + (up_row[x] >> 1));
        for (size_t x = head; x < row; ++x) dst[x] = uint8_t(src[x] + ((int(dst[x - bpp]) + int(up_row[x])) >> 1));
        break;
      case 4:
        for (size_t x = 0; x < head; ++x) dst[x] = uint8_t(src[x] + up_row[x]);
        for (size_t x = head; x < row; ++x) {
          const int left = dst[x - bpp], up = up_row[x], corner = up_row[x - bpp];
          const int pa = std::abs(up - corner), pb = std::abs(left - corner), pc = std::abs(left + up - 2 * corner);
          dst[x] = uint8_t(src[x] + (pa <= pb && pa <= pc ? left : pb <= pc ? up : corner));
        }
        break;
      default:
        std::memcpy(dst, src, row);
        break;
    }
  }
  *data = std::move(out);
}

// ---- text helpers -------------------------------------------------------------------------------------------------

// A code point as text: ligatures spelled out, a no-break space as a space, controls, soft hyphens, replacement
// characters and private-use symbols (a symbol font's glyphs) left out.
inline void put_text(uint32_t cp, std::string* out) {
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

// UTF-16BE code units as text.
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

// ---- CMaps --------------------------------------------------------------------------------------------------------

constexpr size_t kMaxMappings = size_t(1) << 20;  // a CMap's entries (each also a kept node of the budget)
constexpr size_t kMaxSpaces = 64;                 // a CMap's codespace ranges (writers give one to four)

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

  Units store_units(const uint16_t* u, size_t n) {
    if (n == 0) return {};
    if (n == 1) return {u[0], 1, 0};
    if (n == 2) return {u[0], 2, u[1]};
    const uint32_t off = uint32_t(pool.size());
    pool.insert(pool.end(), u, u + n);
    return {off, uint16_t(n), 0};
  }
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
  int code_length(std::string_view bytes, size_t i, int fallback) const {
    for (int len = 1; len <= 4 && i + size_t(len) <= bytes.size(); ++len) {
      const uint32_t v = code_of(bytes.substr(i, size_t(len)));
      for (const auto& s : space)
        if (s.bytes == len && v >= s.lo && v <= s.hi) return len;
    }
    return std::min<int>(fallback, int(bytes.size() - i));
  }
  static void sort(std::vector<Range>* rs, std::vector<uint32_t>* reach) {
    std::stable_sort(rs->begin(), rs->end(), [](const Range& x, const Range& y) { return x.lo < y.lo; });
    reach->clear();
    uint32_t top = 0;
    for (const auto& r : *rs) reach->push_back(top = std::max(top, r.hi));
  }
  void finish() {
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
        uint16_t units[8];
        const size_t n = std::min<size_t>(r->base.len, 8);
        if (r->base.len == 2) {
          units[0] = uint16_t(r->base.u0_or_off);
          units[1] = r->base.u1;
        } else {
          std::memcpy(units, pool.data() + r->base.u0_or_off, n * sizeof(uint16_t));
        }
        units[n - 1] = uint16_t(units[n - 1] + (code - r->lo));
        fast_units[code] = store_units(units, n);
      }
      fast_hit[code >> 6] |= uint64_t(1) << (code & 63);
    }
  }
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
    uint16_t units[8];
    const size_t n = std::min<size_t>(r->base.len, 8);
    if (r->base.len == 2) {
      units[0] = uint16_t(r->base.u0_or_off);
      units[1] = r->base.u1;
    } else {
      std::memcpy(units, pool.data() + r->base.u0_or_off, n * sizeof(uint16_t));
    }
    units[n - 1] = uint16_t(units[n - 1] + (code - r->lo));
    put_utf16(units, n, out);
    return true;
  }
  bool cid(uint32_t code, uint32_t* out) const {
    if (const auto it = cid_chars.find(code); it != cid_chars.end()) return *out = it->second, true;
    if (const Range* r = range_of(cid_ranges, cid_reach, code)) return *out = r->cid + (code - r->lo), true;
    return false;
  }
};

// A ToUnicode mapping's text: at most kMaxUnits UTF-16 units (a ligature's few letters; a longer one is cut).
constexpr size_t kMaxUnits = 32;
size_t utf16_units(std::string_view s, uint16_t* out) {
  s = s.substr(0, 2 * kMaxUnits);
  size_t n = 0;
  for (size_t i = 0; i + 1 < s.size(); i += 2) out[n++] = uint16_t(uint8_t(s[i]) << 8 | uint8_t(s[i + 1]));
  if (s.size() == 1) out[n++] = uint8_t(s[0]);
  return n;
}

// A CMap's codespace, character and range mappings.  Its tokens are steps of b's work, the operands of each block an
// allowance of transient objects, and its entries kept nodes of b.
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

// ---- matrices -----------------------------------------------------------------------------------------------------

struct M {
  double a = 1, b = 0, c = 0, d = 1, e = 0, f = 0;
};
// p * x then * y, as PDF composes them (row vectors).
M mul(const M& x, const M& y) {
  return {x.a * y.a + x.b * y.c,       x.a * y.b + x.b * y.d,       x.c * y.a + x.d * y.c,
          x.c * y.b + x.d * y.d,       x.e * y.a + x.f * y.c + y.e, x.e * y.b + x.f * y.d + y.f};
}
M matrix(const Obj* ops) {
  M m{num(ops[0], 1), num(ops[1]), num(ops[2]), num(ops[3], 1), num(ops[4]), num(ops[5])};
  for (double* v : {&m.a, &m.b, &m.c, &m.d, &m.e, &m.f})
    if (!std::isfinite(*v)) *v = 0;
  return m;
}

// ---- the document -------------------------------------------------------------------------------------------------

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
  double width(uint32_t code, uint32_t cp) const {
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
};

constexpr size_t kMaxPageObjects = 100000;         // pages in a page tree
constexpr uint64_t kMaxPageVisits = uint64_t(1) << 20;  // page-tree nodes visited (kids shared by many nodes)
constexpr size_t kMaxTrailerTries = 256;           // a damaged file's "trailer" dictionaries tried, the last first
constexpr size_t kTrailerWindow = size_t(1) << 16;  // the bytes one of them is read from

class Doc {
 public:
  Doc(const uint8_t* p, size_t n, Budget* b) : p_(p), n_(n), b_(b) {}

  // The cross-reference and the page tree.  A cross-reference that cannot be read, or whose trailer leads to no
  // pages, is rebuilt by scanning the file for its objects (scan()).  The trailer is replaced only here, while nothing
  // refers into it (the old one is kept aside, so a reference taken from it anyway stays good); later, a failed load
  // rescans the cross-reference alone.
  bool open(std::string* err) {
    const bool chain = read_xref() && trailer_.find("Root");
    xref_read_ = true;
    if (!chain) {
      scan();
      adopt_scanned_trailer();
    }
    if (!b_->ok()) return false;
    if (encrypted()) return *err = "is encrypted (password-protected PDFs are not supported)", false;
    if (open_pages(err)) return true;
    if (!b_->ok() || adopted_) return false;
    pages.clear();
    scan();
    if (!adopt_scanned_trailer() || !b_->ok()) return false;
    if (encrypted()) return *err = "is encrypted (password-protected PDFs are not supported)", false;
    return open_pages(err);
  }

  Budget* budget() const { return b_; }

  const Obj& get(const Obj& o) {
    const Obj* cur = &o;
    for (int hop = 0; cur->t == Obj::kRef && hop < 16; ++hop) cur = &object(cur->ref);
    return cur->t == Obj::kRef ? kNull : *cur;
  }
  // A dictionary's value, resolved; a step of work, and more for a dictionary of many keys (the lookup scans them).
  const Obj& at(const Obj& dict, std::string_view key) {
    if (!dict.dict() || !b_->step_fast(1 + dict.dict_size() / 8)) return kNull;
    const Obj* v = dict.find(key);
    return v ? get(*v) : kNull;
  }

  // A stream's bytes through its filters.  An image codec (DCT, JPX, CCITT, JBIG2) as the last filter is not
  // decoded: *codec names it.  The raw bytes copied and every filter's output are spent from the budget's expand
  // bytes (one stream's at most kMaxStream).  False (and *why) where a filter is unknown or the budget ran out.
  bool decode(const Obj& s, std::string* out, std::string* codec, std::string* why) {
    out->clear();
    if (codec) codec->clear();
    if (s.t != Obj::kStream) return *why = "not a stream", false;
    if (!b_->take(&b_->expand, s.stream_len(), Budget::kExpand)) return *why = "expands past the limit", false;
    const std::string_view raw_stream(reinterpret_cast<const char*>(p_ + s.stream_data()), s.stream_len());
    std::vector<const Obj*> filters, parms;
    const Obj& f = at(s, "Filter");
    const Obj& dp = at(s, s.find("DecodeParms") ? "DecodeParms" : "DP");
    if (f.t == Obj::kName) filters.push_back(&f);
    if (f.t == Obj::kArr)
      for (const auto& x : f.a) filters.push_back(&get(x));
    if (dp.t == Obj::kArr) {
      for (const auto& x : dp.a) parms.push_back(&get(x));
    } else {
      parms.push_back(&dp);
    }
    if (filters.empty()) {
      out->assign(raw_stream.data(), raw_stream.size());
      return true;
    }
    std::string cur;
    for (size_t k = 0; k < filters.size(); ++k) {
      const std::string_view src = k == 0 ? raw_stream : std::string_view(cur);
      const std::string& name = filters[k]->s;
      const Obj* parm = k < parms.size() ? parms[k] : nullptr;
      std::string next;
      const size_t limit = size_t(std::min<uint64_t>(b_->expand, kMaxStream));
      auto past = [&] {
        if (b_->ok()) b_->hit = Budget::kExpand;
        *why = "expands past the limit";
        return false;
      };
      if (name == "FlateDecode" || name == "Fl") {
        std::vector<uint8_t> bytes;
        const auto* in = reinterpret_cast<const uint8_t*>(src.data());
        Inflated r = inflate(in, src.size(), true, limit, &bytes, &b_->work);
        if (r == Inflated::kCorrupt && bytes.empty()) r = inflate(in, src.size(), false, limit, &bytes, &b_->work);
        if (r == Inflated::kWork) return b_->hit = Budget::kWork, *why = "too many blocks", false;
        if (r == Inflated::kLimit) return past();
        next.assign(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        unpredict(parm, &next);
      } else if (name == "LZWDecode" || name == "LZW") {
        const Obj* early = parm && parm->dict() ? parm->find("EarlyChange") : nullptr;
        if (!b_->step(1 + src.size() / 16)) return *why = "too complex", false;
        if (!lzw(src, !early || num(*early, 1) != 0, &next, limit)) {
          if (next.size() >= limit) return past();
          return *why = "LZW data cannot be read", false;
        }
        unpredict(parm, &next);
      } else if (name == "ASCIIHexDecode" || name == "AHx") {
        ascii_hex(src, &next);
      } else if (name == "ASCII85Decode" || name == "A85") {
        if (!ascii85(src, &next)) return *why = "ASCII85 data cannot be read", false;
      } else if (name == "RunLengthDecode" || name == "RL") {
        if (!run_length(src, &next, limit)) return past();
      } else if (name == "DCTDecode" || name == "DCT" || name == "JPXDecode" || name == "CCITTFaxDecode" ||
                 name == "CCF" || name == "JBIG2Decode") {
        if (k + 1 != filters.size() || !codec) return *why = "an image codec inside a stream", false;
        *codec = name == "DCT" ? "DCTDecode" : name == "CCF" ? "CCITTFaxDecode" : name;
        if (k == 0) out->assign(src.data(), src.size());
        else *out = std::move(cur);
        return true;
      } else {
        return *why = "uses the unsupported filter " + name, false;
      }
      if (next.size() > kMaxStream || !b_->take(&b_->expand, next.size(), Budget::kExpand)) return past();
      if (!b_->scan(src.size() + next.size())) return *why = "too complex", false;
      cur = std::move(next);
    }
    *out = std::move(cur);
    return true;
  }

  // A form XObject's content, decoded once for the document (a header drawn on every page is spent from the budget
  // once; each drawing of it is still steps of work).  Null where it cannot be decoded.
  const std::string* form(const Obj& x) {
    auto [it, fresh] = forms_.try_emplace(&x, std::string(), true);
    std::string why;
    if (fresh && !decode(x, &it->second.first, nullptr, &why)) it->second.second = false;
    return it->second.second && !it->second.first.empty() ? &it->second.first : nullptr;
  }

  const Font* font(const Obj& resources, const std::string& name) {
    const Obj& fonts = at(resources, "Font");
    const Obj& dict = at(fonts, name);
    if (!dict.dict()) return nullptr;
    if (const auto it = fonts_.find(&dict); it != fonts_.end()) return it->second.get();
    auto f = std::make_unique<Font>();
    load_font(dict, f.get());
    return (fonts_[&dict] = std::move(f)).get();
  }

  bool over_budget() const { return !b_->ok(); }
  struct Page {
    const Obj* dict;
    const Obj* resources;
  };
  std::vector<Page> pages;

 private:
  struct Entry {
    uint8_t type = 0;  // 0 free, 1 at an offset, 2 in an object stream
    uint64_t a = 0;    // the offset, or the object stream's number
    uint32_t b = 0;    // the index in the object stream
  };
  // An object stream's objects.  Each lies in data[offset, end): end is where the next object (by offset) starts, so
  // no two objects share bytes.  An entry that repeats an offset is dropped (offset npos), the first in the stream's
  // order kept: otherwise one object's bytes (a huge string, say) would be parsed and kept again for every number.
  struct ObjStm {
    struct Slot {
      int number;
      size_t offset, end;
    };
    std::string data;
    std::vector<Slot> index;                // in the stream's order
    std::unordered_map<int, size_t> where;  // object number -> its first slot that holds one
  };

  // An /Encrypt entry in the trailer; or, where the trailer came from scanning the file, an /Encrypt key anywhere in
  // it (the rebuilt trailer can lack it).  That also refuses a damaged file that merely quotes "/Encrypt" in a raw
  // stream: such a file is read on a best effort, and an encrypted one read as plain text would give garbage.
  bool encrypted() const {
    if (const Obj* e = trailer_.find("Encrypt"); e && e->t != Obj::kNull) return true;
    static constexpr char kKey[] = "/Encrypt";
    return adopted_ && find_bytes(p_, p_ + n_, kKey, 8) != p_ + n_;
  }

  // The trailer scanning found, as this document's (the old one kept aside).
  bool adopt_scanned_trailer() {
    if (!scanned_trailer_.find("Root")) return false;
    retired_.push_back(std::make_unique<Obj>(std::move(trailer_)));
    trailer_ = Obj{};
    trailer_.t = Obj::kDict;
    merge_trailer(scanned_trailer_);
    adopted_ = true;
    return true;
  }

  bool open_pages(std::string* err) {
    const Obj* root = trailer_.find("Root");
    if (!root) return *err = "has no document catalog (not a PDF, or damaged)", false;
    const Obj& catalog = get(*root);
    const Obj& tree = at(catalog, "Pages");
    std::unordered_set<const Obj*> seen;
    visits_ = 0;
    collect(tree, nullptr, 0, &seen);
    if (!b_->ok()) return false;
    if (pages.size() >= kMaxPageObjects) return *err = "has more than 100000 pages", false;
    if (visits_ > kMaxPageVisits) return *err = "has a page tree too large to read", false;
    if (pages.empty()) return *err = "has no pages (or its page tree is damaged)", false;
    return true;
  }

  void collect(const Obj& node, const Obj* resources, int depth, std::unordered_set<const Obj*>* seen) {
    if (!node.dict() || depth > kMaxDepth || pages.size() >= kMaxPageObjects || ++visits_ > kMaxPageVisits ||
        !b_->step())
      return;
    const Obj& own = at(node, "Resources");
    if (own.dict()) resources = &own;
    const Obj& kids = at(node, "Kids");
    const Obj* type = node.find("Type");
    const bool tree = kids.t == Obj::kArr && !(type && type->t == Obj::kName && type->s == "Page");
    if (!tree) {
      pages.push_back({&node, resources});
      return;
    }
    if (!seen->insert(&node).second) return;
    for (const auto& kid : kids.a) {
      if (!b_->ok() || visits_ > kMaxPageVisits) return;
      collect(get(kid), resources, depth + 1, seen);
    }
  }

  const Obj& object(int number) {
    if (number <= 0 || !b_->ok()) return kNull;
    if (const auto it = cache_.find(number); it != cache_.end()) return *it->second;
    if (failed_.count(number) || loading_.count(number) || loading_.size() >= size_t(kMaxNesting)) return kNull;
    if (cache_.size() >= kMaxLoaded) return b_->hit = Budget::kNodes, kNull;
    loading_.insert(number);
    auto obj = std::make_unique<Obj>();
    bool ok = load(number, obj.get());
    // A cross-reference whose offsets are wrong: the objects found in the file instead (the trailer stays).
    if (!ok && b_->ok() && !scanned_ && xref_read_ && loading_.size() == 1) {
      scan();
      ok = load(number, obj.get());
    }
    loading_.erase(number);
    if (!ok) {
      failed_.insert(number);
      return kNull;
    }
    return *(cache_[number] = std::move(obj));
  }

  bool load(int number, Obj* out) {
    const auto it = xref_.find(number);
    if (it == xref_.end() || it->second.type == 0) return false;
    if (it->second.type == 1) {
      // Where the cross-reference came from scanning the file, an object's tokens end where the next object found
      // starts (as the scan read them): a string left open in each of many objects is not read, and kept, to the end
      // of the file for every one of them.
      size_t tokens_end = SIZE_MAX;
      if (scanned_) {
        const auto after = std::upper_bound(starts_.begin(), starts_.end(), size_t(it->second.a));
        tokens_end = after == starts_.end() ? n_ : *after;
      }
      int found = 0;
      return it->second.a < n_ && indirect(size_t(it->second.a), &found, out, &b_->nodes, false, tokens_end) &&
             found == number;
    }
    ObjStm* stm = object_stream(int(it->second.a));
    if (!stm) return false;
    const ObjStm::Slot* slot = nullptr;
    if (it->second.b < stm->index.size() && stm->index[it->second.b].number == number &&
        stm->index[it->second.b].offset != std::string::npos) {
      slot = &stm->index[it->second.b];
    } else if (const auto w = stm->where.find(number); w != stm->where.end()) {
      slot = &stm->index[w->second];
    }
    if (!slot) return false;
    Lexer L{reinterpret_cast<const uint8_t*>(stm->data.data()), slot->end, slot->offset, b_, &b_->nodes};
    if (!L.value(out)) return false;
    if (out->t == Obj::kStream) out->t = Obj::kDict;  // object streams hold no streams
    return true;
  }

  ObjStm* object_stream(int number) {
    if (const auto it = streams_.find(number); it != streams_.end()) return it->second.get();
    auto stm = std::make_unique<ObjStm>();
    const Obj& s = object(number);
    std::string why;
    ObjStm* result = nullptr;
    if (s.t == Obj::kStream && decode(s, &stm->data, nullptr, &why)) {
      const int count = int(whole(at(s, "N"), 0, 0, 1000000));
      const size_t first = size_t(whole(at(s, "First"), 0, 0, 1ll << 40));
      Lexer L{reinterpret_cast<const uint8_t*>(stm->data.data()), std::min(first, stm->data.size())};
      for (int k = 0; k < count && b_->step() && b_->take(&b_->nodes, 1, Budget::kNodes); ++k) {
        long long objnum = 0, off = 0;
        if (!L.integer(&objnum) || !L.integer(&off)) break;
        stm->index.push_back({int(std::min<long long>(objnum, INT32_MAX)), first + size_t(off), 0});
      }
      // The slots by offset (the stream's order among equal ones): the first of an offset keeps it, ending where the
      // next offset starts.
      std::vector<std::pair<size_t, size_t>> by_offset;  // offset, slot
      by_offset.reserve(stm->index.size());
      for (size_t k = 0; k < stm->index.size(); ++k) by_offset.push_back({stm->index[k].offset, k});
      std::sort(by_offset.begin(), by_offset.end());
      for (size_t j = 0, next = 0; j < by_offset.size(); ++j) {
        const auto [offset, k] = by_offset[j];
        if ((j > 0 && by_offset[j - 1].first == offset) || offset >= stm->data.size()) {
          stm->index[k].offset = std::string::npos;
          continue;
        }
        next = std::max(next, j + 1);
        while (next < by_offset.size() && by_offset[next].first == offset) ++next;
        stm->index[k].end = next < by_offset.size() ? std::min(by_offset[next].first, stm->data.size())
                                                    : stm->data.size();
      }
      for (size_t k = 0; k < stm->index.size(); ++k)
        if (stm->index[k].offset != std::string::npos) stm->where.try_emplace(stm->index[k].number, k);
      result = stm.get();
    }
    streams_[number] = std::move(stm);
    return result;
  }

  // Where the first "endstream" at or after `from` starts (n_ where none): the file is searched for them once.
  size_t endstream_after(size_t from) {
    if (!endstreams_found_) {
      endstreams_found_ = true;
      b_->step(1 + n_ / 64);
      static constexpr char kEnd[] = "endstream";
      for (const uint8_t* q = p_; (q = find_bytes(q, p_ + n_, kEnd, 9)) != p_ + n_; ++q)
        endstreams_.push_back(size_t(q - p_));
    }
    const auto it = std::lower_bound(endstreams_.begin(), endstreams_.end(), from);
    return it == endstreams_.end() ? n_ : *it;
  }

  // "N G obj ... endobj" at `offset`, a stream's data located; its objects spent from *nodes.  The object's own
  // tokens are read up to `tokens_end` (a stream's data may run past it).
  bool indirect(size_t offset, int* number, Obj* out, uint64_t* nodes, bool soft = false,
                size_t tokens_end = SIZE_MAX) {
    Lexer L{p_, std::min(n_, tokens_end), offset, b_, nodes, soft};
    long long num_v = 0, gen = 0;
    if (!L.integer(&num_v) || !L.integer(&gen) || L.word() != "obj") return false;
    *number = int(std::min<long long>(num_v, INT32_MAX));
    if (!L.value(out)) *out = Obj{};
    if (L.stopped()) return !soft ? false : out->dict();
    if (out->t != Obj::kDict) return true;
    const size_t after = L.i;
    if (L.word() != "stream") {
      L.i = after;
      return true;
    }
    size_t start = L.i;
    if (start < n_ && p_[start] == '\r') ++start;
    if (start < n_ && p_[start] == '\n') ++start;
    out->t = Obj::kStream;
    Obj::Dict& sd = out->ensure_dict();
    sd.data = start;
    const Obj* length = out->find("Length");
    double len = -1;
    if (length && length->t == Obj::kNum) len = length->n;
    else if (length && length->t == Obj::kRef) len = num(get(*length), -1);
    // Whether "endstream" follows `end` after a little white space: a fixed few bytes looked at, whatever lies there.
    auto ends_at = [&](size_t end) {
      static constexpr std::string_view kEnd = "endstream";
      size_t k = end;
      while (k < n_ && k - end < 32 && ws(p_[k])) ++k;
      return n_ - k >= kEnd.size() && std::memcmp(p_ + k, kEnd.data(), kEnd.size()) == 0 &&
             (k + kEnd.size() == n_ || !regular(p_[k + kEnd.size()]));
    };
    if (len >= 0 && double(start) + len <= double(n_) && ends_at(start + size_t(len))) {
      sd.len = size_t(len);
      return true;
    }
    // A wrong or missing /Length: the data runs to "endstream".
    size_t end = endstream_after(start);
    if (end > start && p_[end - 1] == '\n') --end;
    if (end > start && p_[end - 1] == '\r') --end;
    sd.len = end - start;
    return true;
  }

  void set(int number, Entry e, bool replace_free = false) {
    if (number <= 0 || number >= kMaxObjects) return;
    auto [it, fresh] = xref_.try_emplace(number, e);
    if (!fresh && replace_free && it->second.type == 0) it->second = e;
  }

  void merge_trailer(const Obj& t) {
    if (!t.d) return;
    Obj::Dict& dst = trailer_.ensure_dict();
    for (size_t k = 0; k < t.d->keys.size(); ++k)
      if (!trailer_.find(t.d->keys[k]) && t.d->keys[k] != "Prev" && t.d->keys[k] != "XRefStm") {
        dst.keys.push_back(t.d->keys[k]);
        dst.vals.push_back(t.d->vals[k]);
      }
  }

  // The cross-reference chain from startxref (newest first, its entries winning), false where it is unusable.
  bool read_xref() {
    trailer_ = Obj{};
    trailer_.t = Obj::kDict;
    static constexpr char kStart[] = "startxref";
    const size_t tail = n_ > 2048 ? n_ - 2048 : 0;
    const uint8_t* hit = nullptr;
    for (const uint8_t* q = p_ + tail; (q = find_bytes(q, p_ + n_, kStart, 9)) != p_ + n_; ++q) hit = q;
    if (!hit) return false;
    Lexer L{p_, n_, size_t(hit - p_) + 9};
    long long offset = 0;
    if (!L.integer(&offset)) return false;
    std::unordered_set<long long> visited;
    bool any = false;
    for (int sections = 0; sections < 64 && offset > 0 && size_t(offset) < n_ && visited.insert(offset).second;
         ++sections) {
      Obj trailer;
      if (!section(size_t(offset), &trailer)) return any;
      any = true;
      merge_trailer(trailer);
      if (const Obj* stm = trailer.find("XRefStm"); stm && stm->t == Obj::kNum) {
        Obj ignored;
        stream_section(size_t(whole(*stm, 0, 0, 1ll << 40)), &ignored, true);
      }
      const Obj* prev = trailer.find("Prev");
      offset = prev ? whole(*prev, 0, 0, 1ll << 40) : 0;
    }
    return any;
  }

  bool section(size_t offset, Obj* trailer) {
    Lexer L{p_, n_, offset, b_, &b_->nodes};
    const size_t at = L.i;
    if (L.word() != "xref") return stream_section(at, trailer, false);
    for (;;) {
      long long first = 0, count = 0;
      const size_t here = L.i;
      if (!L.integer(&first) || !L.integer(&count)) {
        L.i = here;
        break;
      }
      for (long long k = 0; k < count && !L.end(); ++k) {
        long long off = 0, gen = 0;
        if (!b_->step() || !L.integer(&off) || !L.integer(&gen)) return false;
        const std::string_view kind = L.word();
        if (first + k < kMaxObjects) set(int(first + k), {uint8_t(kind == "n" ? 1 : 0), uint64_t(off), 0});
      }
    }
    if (L.word() != "trailer" || !L.value(trailer) || trailer->t != Obj::kDict) return false;
    return true;
  }

  // An xref stream ("N G obj << /Type /XRef ... >> stream").
  bool stream_section(size_t offset, Obj* trailer, bool supplement) {
    Obj s;
    int number = 0;
    if (offset >= n_ || !indirect(offset, &number, &s, &b_->nodes) || s.t != Obj::kStream) return false;
    const Obj* w = s.find("W");
    if (!w || w->t != Obj::kArr || w->a.size() < 3) return false;
    int width[3];
    for (int k = 0; k < 3; ++k) width[k] = int(whole(w->a[size_t(k)], 0, 0, 8));
    const size_t row = size_t(width[0] + width[1] + width[2]);
    std::string data, why;
    if (row == 0 || !decode(s, &data, nullptr, &why)) return false;
    std::vector<std::pair<long long, long long>> index;
    if (const Obj* idx = s.find("Index"); idx && idx->t == Obj::kArr) {
      for (size_t k = 0; k + 1 < idx->a.size(); k += 2)
        index.push_back({whole(idx->a[k], 0, 0, kMaxObjects), whole(idx->a[k + 1], 0, 0, kMaxObjects)});
    } else {
      index.push_back({0, whole(s.find("Size") ? *s.find("Size") : kNull, 0, 0, kMaxObjects)});
    }
    size_t at = 0;
    auto field = [&](int k, uint64_t dflt) {
      uint64_t v = 0;
      for (int b = 0; b < width[k]; ++b) v = v << 8 | uint8_t(data[at++]);
      return width[k] ? v : dflt;
    };
    for (const auto& [first, count] : index)
      for (long long k = 0; k < count && at + row <= data.size() && b_->step(); ++k) {
        const uint64_t type = field(0, 1), a = field(1, 0), b = field(2, 0);
        if (first + k >= 0 && first + k < kMaxObjects && type <= 2)
          set(int(first + k), {uint8_t(type), a, uint32_t(std::min<uint64_t>(b, UINT32_MAX))}, supplement);
      }
    *trailer = s;
    trailer->t = Obj::kDict;
    return true;
  }

  // The objects found by scanning the file ("N G obj"), the last of a number winning, and those in their object
  // streams, as the cross-reference; and the trailer they suggest (scanned_trailer_): the last "trailer" with a /Root
  // (the last kMaxTrailerTries tried, each read from kTrailerWindow bytes), else a cross-reference stream's, else a
  // catalog's.  Each number's object is parsed once, as an allowance of transient objects.
  void scan() {
    if (scanned_) return;
    scanned_ = true;
    std::unordered_map<int, Entry> found;
    std::vector<size_t>& starts = starts_;
    static constexpr char kObj[] = "obj";
    if (!b_->scan(n_)) return;
    for (const uint8_t* q = p_; (q = find_bytes(q, p_ + n_, kObj, 3)) != p_ + n_; ++q) {
      const size_t at = size_t(q - p_);
      if (at + 3 < n_ && regular(p_[at + 3])) continue;
      size_t j = at;
      auto back_digits = [&] {
        const size_t end = j;
        while (j > 0 && p_[j - 1] >= '0' && p_[j - 1] <= '9') --j;
        return end - j;
      };
      auto back_space = [&] {
        const size_t end = j;
        while (j > 0 && ws(p_[j - 1])) --j;
        return end - j;
      };
      if (!back_space() || !back_digits() || !back_space()) continue;
      const size_t num_end = j;
      if (!back_digits() || (j > 0 && regular(p_[j - 1]))) continue;
      long long number = 0;
      for (size_t k = j; k < num_end; ++k) number = std::min<long long>(number * 10 + (p_[k] - '0'), kMaxObjects);
      if (number > 0 && number < kMaxObjects) {
        found[int(number)] = {1, j, 0};
        starts.push_back(j);
      }
      if (!b_->step()) return;
    }
    std::vector<size_t> trailers;
    static constexpr char kTrailer[] = "trailer";
    if (!b_->scan(n_)) return;
    for (const uint8_t* q = p_; (q = find_bytes(q, p_ + n_, kTrailer, 7)) != p_ + n_; ++q)
      trailers.push_back(size_t(q - p_));
    Obj last;
    for (size_t tried = 0; tried < kMaxTrailerTries && tried < trailers.size() && b_->ok(); ++tried) {
      const size_t from = trailers[trailers.size() - 1 - tried] + 7;
      uint64_t allowance = kMaxTransient;
      Lexer L{p_, std::min(n_, from + kTrailerWindow), from, b_, &allowance, true};
      Obj t;
      if (L.value(&t) && t.t == Obj::kDict && t.find("Root")) {
        last = std::move(t);
        break;
      }
    }
    xref_ = found;
    failed_.clear();
    std::vector<int> numbers;
    numbers.reserve(found.size());
    for (const auto& kv : found) numbers.push_back(kv.first);
    std::sort(numbers.begin(), numbers.end());
    std::unordered_map<int, Entry> packed;
    for (const int number : numbers) {
      if (!b_->ok()) return;
      // An object's tokens end where the next object found starts: a string left open in each of many objects is
      // read to that object's end, not to the end of the file.
      Obj o;
      int got = 0;
      uint64_t allowance = kMaxTransient;
      const size_t at = size_t(found[number].a);
      const auto after = std::upper_bound(starts.begin(), starts.end(), at);
      if (!indirect(at, &got, &o, &allowance, true, after == starts.end() ? n_ : *after) || !o.dict()) continue;
      const Obj* type = o.find("Type");
      if (!type || type->t != Obj::kName) continue;
      if (type->s == "Catalog" && !last.find("Root")) {
        last = Obj{};
        last.t = Obj::kDict;
        Obj ref;
        ref.t = Obj::kRef;
        ref.ref = number;
        Obj::Dict& ld = last.ensure_dict();
        ld.keys.push_back("Root");
        ld.vals.push_back(ref);
      } else if (type->s == "XRef" && !last.find("Root") && o.find("Root")) {
        last = o;
        last.t = Obj::kDict;
      } else if (type->s == "ObjStm") {
        if (ObjStm* stm = object_stream(number))
          for (size_t k = 0; k < stm->index.size(); ++k)
            if (stm->index[k].offset != std::string::npos)
              packed.try_emplace(stm->index[k].number, Entry{2, uint64_t(number), uint32_t(k)});
      }
    }
    for (const auto& [number, e] : packed) xref_.try_emplace(number, e);
    if (last.find("Root")) {
      scanned_trailer_ = std::move(last);
      scanned_trailer_.t = Obj::kDict;
    }
  }

  // A stream's CMap, parsed once for every font that names it.
  std::shared_ptr<const CMap> cmap(const Obj& stream) {
    if (stream.t != Obj::kStream) return nullptr;
    if (const auto it = cmaps_.find(&stream); it != cmaps_.end()) return it->second;
    std::string data, why;
    std::shared_ptr<CMap> m;
    if (decode(stream, &data, nullptr, &why)) {
      m = std::make_shared<CMap>();
      parse_cmap(data, m.get(), b_);
      if (m->empty() && m->space.empty()) m.reset();
    }
    return cmaps_[&stream] = m;
  }

  void load_font(const Obj& dict, Font* f) {
    const Obj& subtype = at(dict, "Subtype");
    const Obj& base = at(dict, "BaseFont");
    const std::string& base_name = base.s;
    f->mono = base_name.find("Courier") != std::string::npos || base_name.find("Mono") != std::string::npos;
    f->to_unicode = cmap(at(dict, "ToUnicode"));
    if (f->to_unicode && f->to_unicode->empty()) f->to_unicode.reset();
    b_->take(&b_->nodes, 8, Budget::kNodes);  // the font itself
    if (subtype.s == "Type0") {
      f->composite = true;
      f->code_bytes = 2;
      const Obj& enc = at(dict, "Encoding");
      if (enc.t == Obj::kName) {
        const std::string& e = enc.s;
        f->identity = e == "Identity-H" || e == "Identity-V";
        f->utf16 = e.starts_with("Uni") && (e.find("-UCS2-") != std::string::npos ||
                                            e.find("-UTF16-") != std::string::npos);
      } else if (enc.t == Obj::kStream) {
        f->encoding = cmap(enc);
        f->identity = false;
      }
      const Obj& kids = at(dict, "DescendantFonts");
      const Obj& desc = kids.t == Obj::kArr && !kids.a.empty() ? get(kids.a[0]) : kNull;
      f->dw = num(at(desc, "DW"), 1000);
      const Obj& w = at(desc, "W");
      auto width_entry = [&] {
        return f->cid_widths.size() < kMaxMappings && b_->take(&b_->nodes, 1, Budget::kNodes);
      };
      for (size_t k = 0; w.t == Obj::kArr && k < w.a.size() && b_->ok();) {
        const double first = num(get(w.a[k]));
        if (k + 1 < w.a.size() && get(w.a[k + 1]).t == Obj::kArr) {
          const Obj& list = get(w.a[k + 1]);
          for (size_t j = 0; j < list.a.size() && width_entry(); ++j) {
            const uint32_t cid = uint32_t(whole(first, 0, 1 << 24)) + uint32_t(j);
            f->cid_widths.push_back({cid, cid, num(get(list.a[j]), f->dw)});
          }
          k += 2;
        } else if (k + 2 < w.a.size()) {
          if (!width_entry()) break;
          f->cid_widths.push_back({uint32_t(whole(first, 0, 1 << 24)), uint32_t(whole(get(w.a[k + 1]), 0, 0, 1 << 24)),
                                   num(get(w.a[k + 2]), f->dw)});
          k += 3;
        } else {
          break;
        }
      }
      std::stable_sort(f->cid_widths.begin(), f->cid_widths.end(),
                       [](const Font::CidWidth& x, const Font::CidWidth& y) { return x.lo < y.lo; });
      const Obj& fd = at(desc, "FontDescriptor");
      f->mono = f->mono || (whole(at(fd, "Flags"), 0, 0, 1 << 30) & 1);
      return;
    }
    // A simple font: its encoding, then its differences.
    const Obj& fd = at(dict, "FontDescriptor");
    const int flags = int(whole(at(fd, "Flags"), 0, 0, 1 << 30));
    f->mono = f->mono || (flags & 1);
    f->symbolic = base_name.find("Symbol") != std::string::npos || base_name.find("Dingbats") != std::string::npos;
    BaseEncoding enc = subtype.s == "TrueType" ? BaseEncoding::kWinAnsi : BaseEncoding::kStandard;
    const Obj& e = at(dict, "Encoding");
    const Obj& named = e.t == Obj::kName ? e : at(e, "BaseEncoding");
    if (named.s == "WinAnsiEncoding") enc = BaseEncoding::kWinAnsi;
    else if (named.s == "MacRomanEncoding") enc = BaseEncoding::kMacRoman;
    else if (named.s == "StandardEncoding") enc = BaseEncoding::kStandard;
    if (!f->symbolic || named.t == Obj::kName)
      for (int c = 0; c < 256; ++c) f->simple[c] = encoding_unicode(enc, uint8_t(c));
    const Obj& diffs = at(e, "Differences");
    int code = 0;
    for (const auto& item : diffs.t == Obj::kArr ? diffs.a : kNull.a) {
      const Obj& v = get(item);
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
    f->first_char = int(whole(at(dict, "FirstChar"), 0, 0, 1 << 24));
    const Obj& widths = at(dict, "Widths");
    if (widths.t == Obj::kArr && b_->take(&b_->nodes, widths.a.size() / 4, Budget::kNodes))
      for (const auto& item : widths.a) f->widths.push_back(num(get(item)));
    f->missing = num(at(fd, "MissingWidth"));
    if (subtype.s == "Type3") {
      const Obj& fm = at(dict, "FontMatrix");
      if (fm.a.size() >= 1) f->scale = std::abs(num(get(fm.a[0]), 0.001));
      if (!std::isfinite(f->scale) || f->scale <= 0) f->scale = 0.001;
    }
  }

  const uint8_t* p_;
  size_t n_;
  Budget* b_;
  bool xref_read_ = false, scanned_ = false, adopted_ = false, endstreams_found_ = false;
  Obj trailer_, scanned_trailer_;
  std::vector<std::unique_ptr<Obj>> retired_;  // trailers replaced: what referred into them stays good
  std::vector<size_t> starts_;                  // scanning: every "N G obj" found, in file order
  uint64_t visits_ = 0;
  std::vector<size_t> endstreams_;
  std::unordered_map<int, Entry> xref_;
  std::unordered_map<int, std::unique_ptr<Obj>> cache_;
  std::unordered_set<int> failed_, loading_;
  std::unordered_map<int, std::unique_ptr<ObjStm>> streams_;
  std::unordered_map<const Obj*, std::unique_ptr<Font>> fonts_;
  std::unordered_map<const Obj*, std::shared_ptr<const CMap>> cmaps_;
  std::unordered_map<const Obj*, std::pair<std::string, bool>> forms_;  // decoded, and whether that worked
};

// ---- a page's content ---------------------------------------------------------------------------------------------

struct Image {
  const Obj* obj = nullptr;
  int w = 0, h = 0;
};

constexpr size_t kMaxOperators = size_t(4) << 20;  // a page's operators, its forms' included

class PageReader {
 public:
  // A page's text may take what the document's text budget has left.
  explicit PageReader(Doc& doc) : doc_(doc), b_(doc.budget()), cap_(doc.budget()->text) {}
  std::string text;
  Image largest;

  void run(const Obj& page, const Obj* resources) {
    const Obj& contents = doc_.at(page, "Contents");
    std::string data, part, why;
    if (contents.t == Obj::kStream) {
      doc_.decode(contents, &data, nullptr, &why);
    } else if (contents.t == Obj::kArr) {
      // Every part is spent from the budget as it is decoded (a raw stream named many times too), and the page's
      // content together is at most kMaxStream.
      for (const auto& c : contents.a) {
        const Obj& s = doc_.get(c);
        if (s.t == Obj::kStream && doc_.decode(s, &part, nullptr, &why)) {
          if (data.size() + part.size() + 1 > kMaxStream) {
            if (b_->ok()) b_->hit = Budget::kExpand;
            return;
          }
          data += part;
          data += '\n';
        }
        if (!b_->ok()) return;
      }
    }
    if (!b_->take(&b_->content, data.size(), Budget::kContent)) return;
    State st;
    interpret(data, resources ? *resources : kNull, st, 0);
  }

 private:
  struct State {
    M ctm, tm, tlm;
    double tc = 0, tw = 0, th = 1, tl = 0, ts = 0, size = 0;
    const Font* font = nullptr;
  };

  double glyph_height(const State& st) const {
    const double bc = st.size * st.tm.c, bd = st.size * st.tm.d;
    const double start_c = bc * st.ctm.a + bd * st.ctm.c;
    const double start_d = bc * st.ctm.b + bd * st.ctm.d;
    const double h = start_c == 0 ? std::abs(start_d) : start_d == 0 ? std::abs(start_c) : std::hypot(start_c, start_d);
    return h > 1e-9 ? h : std::max(1e-3, std::abs(st.size));
  }

  // The text of a string shown in the current font, each glyph a step of work; the page's text stops the document
  // (kText) the moment it passes what the document's text budget has left.
  void show_with_height(State& st, const std::string& bytes, double height) {
    if (!st.font || bytes.empty()) return;
    const Font& f = *st.font;
    const double be = st.ts * st.tm.c + st.tm.e, bf = st.ts * st.tm.d + st.tm.f;
    const double start_e = be * st.ctm.a + bf * st.ctm.c + st.ctm.e;
    const double start_f = be * st.ctm.b + bf * st.ctm.d + st.ctm.f;
    if (have_last_) {
      const double dy = start_f - last_y_, scale = std::max(height, last_h_);
      if (std::abs(dy) > 0.5 * scale) {
        if (!text.empty() && text.back() != '\n') text.push_back('\n');
      } else {
        const double dx = start_e - last_x_;
        if ((dx > 0.15 * height || dx < -0.5 * scale) && !text.empty() && text.back() != ' ' && text.back() != '\n')
          text.push_back(' ');
      }
    }
    const double tm_a = st.tm.a, tm_b = st.tm.b;
    const CMap* const tu = f.to_unicode.get();
    if (!f.composite) {
      for (size_t i = 0; i < bytes.size(); ++i) {
        if (!b_->step_fast()) return;
        if (text.size() > cap_) {
          if (b_->ok()) b_->hit = Budget::kText;
          return;
        }
        const uint32_t code = uint8_t(bytes[i]);
        uint32_t cp = 0;
        const size_t before = text.size();
        if (tu && tu->unicode(code, &text)) {
          cp = before < text.size() ? uint8_t(text[before]) : 0;
        } else {
          cp = f.simple[code];
          if (cp) put_text(cp, &text);
          else if (!f.symbolic && code >= 0x20 && code < 0x7f) put_text(cp = code, &text);
        }
        const double w = f.width(code, cp) * f.scale;
        const double tx = (w * st.size + st.tc + (code == 32 ? st.tw : 0)) * st.th;
        st.tm.e += tx * tm_a;
        st.tm.f += tx * tm_b;
      }
    } else {
      for (size_t i = 0; i < bytes.size();) {
        if (!b_->step_fast()) return;
        if (text.size() > cap_) {
          if (b_->ok()) b_->hit = Budget::kText;
          return;
        }
        const int len = f.encoding                   ? f.encoding->code_length(bytes, i, f.code_bytes)
                        : !f.identity && tu          ? tu->code_length(bytes, i, f.code_bytes)
                                                     : std::min<int>(f.code_bytes, int(bytes.size() - i));
        const size_t step = size_t(std::max(len, 1));
        const uint32_t code = code_of(std::string_view(bytes).substr(i, step));
        i += step;
        uint32_t cp = 0;
        const size_t before = text.size();
        if (tu && tu->unicode(code, &text)) {
          cp = before < text.size() ? uint8_t(text[before]) : 0;
        } else if (f.utf16) {
          cp = code;
          put_text(code, &text);
        }
        const double w = f.width(code, cp) * f.scale;
        const double tx = (w * st.size + st.tc + (len == 1 && code == 32 ? st.tw : 0)) * st.th;
        st.tm.e += tx * tm_a;
        st.tm.f += tx * tm_b;
      }
    }
    const double end_be = st.ts * st.tm.c + st.tm.e, end_bf = st.ts * st.tm.d + st.tm.f;
    last_x_ = end_be * st.ctm.a + end_bf * st.ctm.c + st.ctm.e;
    last_y_ = start_f;
    last_h_ = height;
    have_last_ = true;
  }

  void show(State& st, const std::string& bytes) {
    if (!st.font || bytes.empty()) return;
    show_with_height(st, bytes, glyph_height(st));
  }

  void line(State& st, double tx, double ty) {
    st.tlm.e += tx * st.tlm.a + ty * st.tlm.c;
    st.tlm.f += tx * st.tlm.b + ty * st.tlm.d;
    st.tm = st.tlm;
  }

  void inline_image(Lexer& L) {
    // The image dictionary up to ID, then its data up to an EI between white space.
    for (;;) {
      Obj v;
      if (L.value(&v)) continue;
      if (L.end()) return;
      const std::string_view w = L.word();
      if (w == "ID") break;
      if (w.empty()) ++L.i;
    }
    if (L.i < L.n) ++L.i;
    const size_t from = L.i;
    L.i = L.n;
    for (size_t j = from; j + 1 < L.n;) {
      const auto* hit = static_cast<const uint8_t*>(std::memchr(L.p + j, 'E', L.n - 1 - j));
      if (!hit) break;
      j = size_t(hit - L.p);
      if (L.p[j + 1] == 'I' && (j == 0 || ws(L.p[j - 1])) && (j + 2 >= L.n || ws(L.p[j + 2]))) {
        L.i = j + 2;
        break;
      }
      ++j;
    }
    L.scanned(from);
  }

  // A content stream's operators.  Its operands are steps of work and, until their operator has run, an allowance
  // of transient objects (an operand of more objects than that stops the document).
  void interpret(std::string_view content, const Obj& resources, State st, int depth) {
    uint64_t allowance = kMaxTransient;
    Lexer L{reinterpret_cast<const uint8_t*>(content.data()), content.size(), 0, b_, &allowance, false, false, false};
    std::vector<Obj> ops;
    ops.reserve(16);
    size_t nops = 0;
    std::vector<State> saved;
    Obj overflow;
    auto nums = [&](size_t k) { return nops >= k; };
    for (;;) {
      Obj* dst = nops < 64 ? (nops == ops.size() ? &ops.emplace_back() : &ops[nops]) : &overflow;
      if (L.value(dst)) {
        if (nops < 64) ++nops;
        continue;
      }
      if (L.stopped() || L.end() || !b_->ok() || ++operators_ > kMaxOperators) break;
      const std::string_view op = L.word();
      if (op.empty()) {
        ++L.i;
        nops = 0;
        allowance = kMaxTransient;
        continue;
      }
      if (op.size() <= 2) {
        switch (op[0]) {
          case 'T':
            if (op.size() == 2) {
              switch (op[1]) {
                case 'j':
                  if (nums(1) && ops[nops - 1].t == Obj::kStr) show(st, ops[nops - 1].s);
                  break;
                case 'J':
                  if (nums(1)) {
                    const double h = st.font ? glyph_height(st) : 0;
                    for (const auto& item : ops[nops - 1].a) {
                      if (item.t == Obj::kStr) {
                        show_with_height(st, item.s, h);
                      } else if (item.t == Obj::kNum) {
                        const double tx = -item.n / 1000 * st.size * st.th;
                        st.tm.e += tx * st.tm.a;
                        st.tm.f += tx * st.tm.b;
                      }
                    }
                  }
                  break;
                case 'd':
                  if (nums(2)) line(st, num(ops[nops - 2]), num(ops[nops - 1]));
                  break;
                case 'D':
                  if (nums(2)) {
                    st.tl = -num(ops[nops - 1]);
                    line(st, num(ops[nops - 2]), num(ops[nops - 1]));
                  }
                  break;
                case 'm':
                  if (nums(6)) st.tm = st.tlm = matrix(&ops[nops - 6]);
                  break;
                case '*':
                  line(st, 0, -st.tl);
                  break;
                case 'f':
                  if (nums(2)) {
                    const Obj& name = ops[nops - 2];
                    if (name.t == Obj::kName) st.font = doc_.font(resources, name.s);
                    st.size = num(ops[nops - 1]);
                  }
                  break;
                case 'c':
                  if (nums(1)) st.tc = num(ops[nops - 1]);
                  break;
                case 'w':
                  if (nums(1)) st.tw = num(ops[nops - 1]);
                  break;
                case 'z':
                  if (nums(1)) st.th = num(ops[nops - 1], 100) / 100;
                  break;
                case 'L':
                  if (nums(1)) st.tl = num(ops[nops - 1]);
                  break;
                case 's':
                  if (nums(1)) st.ts = num(ops[nops - 1]);
                  break;
                default: break;
              }
            }
            break;
          case 'q':
            if (op.size() == 1 && saved.size() < 64) saved.push_back(st);
            break;
          case 'Q':
            if (op.size() == 1 && !saved.empty()) {
              const State back = saved.back();
              saved.pop_back();
              st.ctm = back.ctm;
              st.font = back.font;
              st.size = back.size;
              st.tc = back.tc;
              st.tw = back.tw;
              st.th = back.th;
              st.tl = back.tl;
              st.ts = back.ts;
            }
            break;
          case 'B':
            if (op.size() == 2) {
              if (op[1] == 'T') st.tm = st.tlm = M{};
              else if (op[1] == 'I') inline_image(L);
            }
            break;
          case 'c':
            if (op.size() == 2 && op[1] == 'm' && nums(6)) st.ctm = mul(matrix(&ops[nops - 6]), st.ctm);
            break;
          case '\'':
            if (op.size() == 1 && nums(1)) {
              line(st, 0, -st.tl);
              if (ops[nops - 1].t == Obj::kStr) show(st, ops[nops - 1].s);
            }
            break;
          case '"':
            if (op.size() == 1 && nums(3)) {
              st.tw = num(ops[nops - 3]);
              st.tc = num(ops[nops - 2]);
              line(st, 0, -st.tl);
              if (ops[nops - 1].t == Obj::kStr) show(st, ops[nops - 1].s);
            }
            break;
          case 'D':
            if (op.size() == 2 && op[1] == 'o' && nums(1) && ops[nops - 1].t == Obj::kName && b_->step()) {
              const Obj& x = doc_.at(doc_.at(resources, "XObject"), ops[nops - 1].s);
              const Obj& subtype = doc_.at(x, "Subtype");
              if (subtype.s == "Image") {
                const int w = int(whole(doc_.at(x, "Width"), 0, 0, 1000000));
                const int h = int(whole(doc_.at(x, "Height"), 0, 0, 1000000));
                if (int64_t(w) * h > int64_t(largest.w) * largest.h) largest = {&x, w, h};
              } else if (subtype.s == "Form" && depth < 8 && active_.insert(&x).second) {
                if (const std::string* form = doc_.form(x);
                    form && b_->take(&b_->content, form->size(), Budget::kContent)) {
                  const std::string& data = *form;
                  State inner = st;
                  const Obj& fm = doc_.at(x, "Matrix");
                  if (fm.a.size() >= 6) {
                    Obj m6[6];
                    for (int k = 0; k < 6; ++k) m6[k] = doc_.get(fm.a[size_t(k)]);
                    inner.ctm = mul(matrix(m6), st.ctm);
                  }
                  const Obj& own = doc_.at(x, "Resources");
                  interpret(data, own.dict() ? own : resources, inner, depth + 1);
                }
                active_.erase(&x);
              }
            }
            break;
          default: break;
        }
      }
      nops = 0;
      allowance = kMaxTransient;
    }
  }

  Doc& doc_;
  Budget* b_;
  size_t cap_;
  bool have_last_ = false;
  double last_x_ = 0, last_y_ = 0, last_h_ = 0;
  size_t operators_ = 0;
  std::unordered_set<const Obj*> active_;
};

// ---- page images --------------------------------------------------------------------------------------------------

constexpr int kMaxSide = 2048;  // a page image's longest side once scaled down

std::vector<uint8_t> init_bmp(int ow, int oh, size_t* stride_out) {
  const size_t stride = (size_t(ow) * 3 + 3) & ~size_t(3);
  *stride_out = stride;
  std::vector<uint8_t> file(54 + stride * size_t(oh), 0);
  auto put32 = [&](size_t at, uint32_t v) {
    for (int k = 0; k < 4; ++k) file[at + size_t(k)] = uint8_t(v >> (8 * k));
  };
  file[0] = 'B';
  file[1] = 'M';
  put32(2, uint32_t(file.size()));
  put32(10, 54);
  put32(14, 40);
  put32(18, uint32_t(ow));
  put32(22, uint32_t(oh));
  file[26] = 1;
  file[28] = 24;
  put32(34, uint32_t(stride * size_t(oh)));
  put32(38, 2835);
  put32(42, 2835);
  return file;
}

std::shared_ptr<const interfaces::ImageInput> finish_bmp(std::vector<uint8_t> file) {
  auto img = std::make_shared<interfaces::ImageInput>();
  std::string err;
  if (!vision::make_image_from_bytes(std::move(file), "image/bmp", "", img.get(), &err)) return nullptr;
  return img;
}

// An image of w x h pixels, pixel(x, y, rgb) giving each, as a 24-bit BMP scaled down by a whole factor (a box
// average) to at most kMaxSide a side; the samples are read a band of rows at a time.
template <class Pixel>
std::shared_ptr<const interfaces::ImageInput> bmp(int w, int h, Pixel pixel) {
  const int factor = std::max(1, (std::max(w, h) + kMaxSide - 1) / kMaxSide);
  const int ow = std::max(1, w / factor), oh = std::max(1, h / factor);
  size_t stride = 0;
  std::vector<uint8_t> file = init_bmp(ow, oh, &stride);
  if (factor == 1) {
    for (int y = 0; y < oh; ++y) {  // not scaled: each pixel as it is
      uint8_t* row = file.data() + 54 + stride * size_t(oh - 1 - y);
      for (int x = 0; x < ow; ++x) {
        uint8_t rgb[3];
        pixel(x, y, rgb);
        row[x * 3] = rgb[2];
        row[x * 3 + 1] = rgb[1];
        row[x * 3 + 2] = rgb[0];
      }
    }
  } else {
    std::vector<uint32_t> sum(size_t(ow) * 3);
    const uint32_t area = uint32_t(factor) * uint32_t(factor);
    for (int y = 0; y < oh; ++y) {
      std::fill(sum.begin(), sum.end(), 0u);
      for (int dy = 0; dy < factor; ++dy) {
        const int sy = y * factor + dy;
        for (int ox = 0; ox < ow; ++ox) {
          uint32_t* acc = sum.data() + size_t(ox) * 3;
          const int x0 = ox * factor;
          for (int dx = 0; dx < factor; ++dx) {
            uint8_t rgb[3];
            pixel(x0 + dx, sy, rgb);
            acc[0] += rgb[0];
            acc[1] += rgb[1];
            acc[2] += rgb[2];
          }
        }
      }
      uint8_t* row = file.data() + 54 + stride * size_t(oh - 1 - y);  // BMP rows go bottom up, in BGR order
      for (int x = 0; x < ow; ++x)
        for (int c = 0; c < 3; ++c) row[x * 3 + c] = uint8_t(sum[size_t(x) * 3 + size_t(2 - c)] / area);
    }
  }
  return finish_bmp(std::move(file));
}

// The image an image XObject draws, or null (*why) where it is in a codec or color space not read here.
std::shared_ptr<const interfaces::ImageInput> page_image(Doc& doc, const Obj& x, std::string* why) {
  std::string data, codec;
  if (!doc.decode(x, &data, &codec, why)) return nullptr;
  if (codec == "DCTDecode") {
    const auto* bytes = reinterpret_cast<const uint8_t*>(data.data());
    int width = 0, height = 0;
    if (!vision::image_size(bytes, data.size(), &width, &height, why)) return nullptr;
    if (width <= kMaxSide && height <= kMaxSide) {
      auto img = std::make_shared<interfaces::ImageInput>();
      if (!vision::make_image_from_bytes(std::vector<uint8_t>(data.begin(), data.end()), "image/jpeg", "", img.get(),
                                         why))
        return nullptr;
      return img;
    }
    if (!doc.budget()->step(1 + uint64_t(width) * uint64_t(height) / 64)) return *why = "too complex", nullptr;
    interfaces::RgbImage rgb;
    if (!vision::decode_image_bytes(bytes, data.size(), &rgb, why)) return nullptr;
    const int w = rgb.width;
    return bmp(rgb.width, rgb.height, [&](int x, int y, uint8_t* o) {
      std::memcpy(o, rgb.rgb.data() + (size_t(y) * size_t(w) + size_t(x)) * 3, 3);
    });
  }
  if (!codec.empty()) return *why = "its image is " + codec + " data, which is not read here", nullptr;
  const int w = int(whole(doc.at(x, "Width"), 0, 0, 1000000)), h = int(whole(doc.at(x, "Height"), 0, 0, 1000000));
  if (w <= 0 || h <= 0 || w > 20000 || h > 20000 || int64_t(w) * h > (int64_t(1) << 26))
    return *why = "its image is too large", nullptr;
  const bool mask = doc.at(x, "ImageMask").b;
  int bpc = mask ? 1 : int(whole(doc.at(x, "BitsPerComponent"), 8, 0, 64));
  if (bpc != 1 && bpc != 2 && bpc != 4 && bpc != 8 && bpc != 16) return *why = "unsupported bits per sample", nullptr;
  const Obj& cs = doc.at(x, "ColorSpace");
  int comps = 1;
  bool invert = false;
  std::string lookup;
  int base_comps = 0, hival = 0;
  auto family = [&](const Obj& o) -> int {
    const std::string& name = o.t == Obj::kArr && !o.a.empty() ? doc.get(o.a[0]).s : o.s;
    if (name == "DeviceGray" || name == "G" || name == "CalGray") return 1;
    if (name == "DeviceRGB" || name == "RGB" || name == "CalRGB" || name == "Lab") return 3;
    if (name == "DeviceCMYK" || name == "CMYK") return 4;
    if (name == "ICCBased" && o.a.size() > 1) return int(whole(doc.at(doc.get(o.a[1]), "N"), 3, 0, 8));
    if (name == "Separation") return -1;
    return 0;
  };
  if (!mask) {
    const std::string& name = cs.t == Obj::kArr && !cs.a.empty() ? doc.get(cs.a[0]).s : cs.s;
    if ((name == "Indexed" || name == "I") && cs.a.size() >= 4) {
      base_comps = family(doc.get(cs.a[1]));
      hival = int(whole(doc.get(cs.a[2]), 0, 0, 255));
      const Obj& table = doc.get(cs.a[3]);
      std::string why2;
      if (table.t == Obj::kStr) lookup = table.s;
      else if (table.t == Obj::kStream) doc.decode(table, &lookup, nullptr, &why2);
      if (base_comps != 1 && base_comps != 3 && base_comps != 4) return *why = "unsupported color space", nullptr;
      comps = 1;
    } else {
      comps = family(cs);
      if (comps == -1) {
        comps = 1;
        invert = true;  // one ink: none is white
      }
      if (comps != 1 && comps != 3 && comps != 4) return *why = "unsupported color space", nullptr;
    }
  }
  const Obj& decode = doc.at(x, "Decode");
  if (decode.a.size() >= 2 && num(doc.get(decode.a[0])) > num(doc.get(decode.a[1]))) invert = !invert;
  const size_t row = (size_t(w) * size_t(comps) * size_t(bpc) + 7) / 8;
  if (row * size_t(h) > size_t(kMaxStream)) return *why = "its image is too large", nullptr;
  data.resize(row * size_t(h), char(0));  // rows the stream lacks are black
  const uint8_t* src = reinterpret_cast<const uint8_t*>(data.data());
  auto sample = [&](size_t r, size_t index) -> uint32_t {
    const size_t bit = index * size_t(bpc);
    const uint8_t* q = src + r * row;
    switch (bpc) {
      case 8: return q[index];
      case 16: return q[index * 2];
      default: return (q[bit / 8] >> (8 - bpc - bit % 8)) & ((1u << bpc) - 1);
    }
  };
  const uint32_t top = bpc == 16 ? 255 : (1u << bpc) - 1;
  uint8_t level[256];  // a sample's 8-bit value, inverted where the image says so
  for (uint32_t v = 0; v <= top; ++v) level[v] = uint8_t(invert ? 255 - v * 255 / top : v * 255 / top);
  if (!doc.budget()->step(1 + uint64_t(w) * uint64_t(h) / 64)) return *why = "too complex", nullptr;
  // Direct row path for unscaled 8-bit non-indexed rasters (avoids per-pixel switches/LUTs on multi-MP scans).
  if (!base_comps && bpc == 8 && w <= kMaxSide && h <= kMaxSide) {
    size_t stride = 0;
    std::vector<uint8_t> file = init_bmp(w, h, &stride);
    for (int y = 0; y < h; ++y) {
      const uint8_t* s = src + size_t(y) * row;
      uint8_t* d = file.data() + 54 + stride * size_t(h - 1 - y);
      if (comps == 3) {
        if (!invert) {
          for (int px = 0; px < w; ++px, s += 3, d += 3) {
            d[0] = s[2];
            d[1] = s[1];
            d[2] = s[0];
          }
        } else {
          for (int px = 0; px < w; ++px, s += 3, d += 3) {
            d[0] = uint8_t(255 - s[2]);
            d[1] = uint8_t(255 - s[1]);
            d[2] = uint8_t(255 - s[0]);
          }
        }
      } else if (comps == 1) {
        if (!invert) {
          for (int px = 0; px < w; ++px, d += 3) d[0] = d[1] = d[2] = s[px];
        } else {
          for (int px = 0; px < w; ++px, d += 3) d[0] = d[1] = d[2] = uint8_t(255 - s[px]);
        }
      } else {  // comps == 4 (CMYK)
        for (int px = 0; px < w; ++px, s += 4, d += 3) {
          const int k = invert ? 255 - s[3] : s[3];
          const int c0 = invert ? 255 - s[0] : s[0];
          const int c1 = invert ? 255 - s[1] : s[1];
          const int c2 = invert ? 255 - s[2] : s[2];
          d[0] = uint8_t(255 - std::min(255, c2 + k));
          d[1] = uint8_t(255 - std::min(255, c1 + k));
          d[2] = uint8_t(255 - std::min(255, c0 + k));
        }
      }
    }
    return finish_bmp(std::move(file));
  }
  return bmp(w, h, [&](int px, int y, uint8_t* o) {
      uint8_t c[4] = {};
      if (base_comps) {
        const uint32_t index = std::min<uint32_t>(sample(size_t(y), size_t(px)), uint32_t(hival));
        for (int k = 0; k < base_comps; ++k) {
          const size_t at = size_t(index) * size_t(base_comps) + size_t(k);
          c[k] = at < lookup.size() ? uint8_t(lookup[at]) : 0;
        }
      } else {
        for (int k = 0; k < comps; ++k) c[k] = level[sample(size_t(y), size_t(px) * size_t(comps) + size_t(k))];
      }
      const int n = base_comps ? base_comps : comps;
      if (n == 1) {
        o[0] = o[1] = o[2] = c[0];
      } else if (n == 3) {
        o[0] = c[0];
        o[1] = c[1];
        o[2] = c[2];
      } else {
        for (int k = 0; k < 3; ++k) o[k] = uint8_t(255 - std::min(255, int(c[k]) + int(c[3])));
      }
  });
}

size_t code_points(std::string_view s) {
  size_t n = 0;
  for (const char c : s)
    if ((uint8_t(c) & 0xc0) != 0x80 && c != ' ' && c != '\n') ++n;
  return n;
}

}  // namespace
}  // namespace pdf

bool read_pdf(const uint8_t* data, size_t n, std::string_view pages, const PdfOptions& opt, Budget* b, Body* out,
              std::string* err) {
  static constexpr char kMagic[] = "%PDF-";
  const size_t head = std::min<size_t>(n, 1024);
  const uint8_t* magic = pdf::find_bytes(data, data + head, kMagic, 5);
  if (magic == data + head) return *err = "is not a PDF file (no %PDF- header)", false;
  // Offsets count from the header: bytes before it (a mail gateway's, say) are not the file's.
  const size_t skip = size_t(magic - data);
  pdf::Doc doc(data + skip, n - skip, b);
  if (!doc.open(err)) return false;
  const int count = int(doc.pages.size());
  std::vector<int> chosen;
  if (!select_pages(pages, count, "page", &chosen, err)) return false;
  if (int(chosen.size()) > kMaxPages) {
    *err = pages.empty() ? "has " + std::to_string(count) + " pages; at most " + std::to_string(kMaxPages) +
                               " are read at once: name the ones to read in `pages` (\"1-" +
                               std::to_string(kMaxPages) + "\")"
                         : "selects " + std::to_string(chosen.size()) + " pages; at most " +
                               std::to_string(kMaxPages) + " are read at once";
    return false;
  }
  out->attrs = " pages=\"" + std::to_string(count) + "\"";
  if (!pages.empty()) out->attrs += " selected=\"" + std::string(pages) + "\"";
  int images = 0;
  size_t image_bytes = 0;
  // A page image drawn on several pages is decoded once, and sent (and counted) with each page that draws it.  An
  // image is decoded only where the document's bytes left (expand) cover it, and kept only while it is sent: one that
  // does not fit the request's page images is released at once, and no page image after it is decoded (`full`).
  std::unordered_map<const pdf::Obj*, std::pair<std::shared_ptr<const interfaces::ImageInput>, std::string>> seen;
  bool full = false;
  const std::string full_note =
      "the request's page images already take " + std::to_string(opt.max_image_bytes >> 20) + " MiB";
  for (const int k : chosen) {
    const auto& page = doc.pages[size_t(k - 1)];
    pdf::PageReader reader(doc);
    reader.run(*page.dict, page.resources);
    const std::string number = std::to_string(k);
    if (!b->ok()) return *err = "page " + number, false;
    const std::string text = tidy_text(reader.text);
    // The page's text with its marker, spent from the document's text before it is written.
    auto put = [&](const std::string& s) {
      if (!b->take_text(s.size())) return false;
      out->text(s);
      return true;
    };
    const bool scan = pdf::code_points(text) < 200 && reader.largest.obj && reader.largest.w >= 128 &&
                      reader.largest.h >= 128;
    if (scan && opt.images && images < opt.max_images) {
      auto [it, fresh] = seen.try_emplace(reader.largest.obj);
      auto& [img, note] = it->second;
      if (fresh && full) {
        note = full_note;
      } else if (fresh) {
        img = pdf::page_image(doc, *reader.largest.obj, &note);
        if (!b->ok()) return *err = "page " + number + "'s image", false;
        if (img && img->bytes.size() > b->expand) {
          img.reset();
          note = "its image would take the document past its 256 MiB of decoded data";
          full = true;
        }
      }
      if (img && image_bytes + img->bytes.size() <= opt.max_image_bytes) {
        ++images;
        image_bytes += img->bytes.size();
        if (!put(text.empty() ? "[page " + number + ": scanned, as an image]\n"
                              : "[page " + number + ", with its image]\n"))
          return *err = "page " + number, false;
        out->image(img);
        if (!put(text.empty() ? "\n\n" : "\n" + text + "\n\n")) return *err = "page " + number, false;
        continue;
      }
      if (img) {  // decoded but not sent: not kept
        img.reset();
        note = full_note;
        full = true;
      }
      if (text.empty()) {
        if (!put("[page " + number + ": no text; " + note + "]\n\n")) return *err = "page " + number, false;
        continue;
      }
    } else if (scan && opt.images && text.empty()) {
      if (!put("[page " + number + ": no text; at most " + std::to_string(opt.max_images) +
               " pages of the request's documents are sent as images]\n\n"))
        return *err = "page " + number, false;
      continue;
    }
    if (!put(text.empty() ? "[page " + number + ": no text]\n\n" : "[page " + number + "]\n" + text + "\n\n"))
      return *err = "page " + number, false;
  }
  return true;
}

}  // namespace flyx::document
