// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A PDF's objects, and its tokens read out of bytes: an indirect object, a dictionary, a content stream's operands.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "core/document/formats.h"

namespace flyx::document::pdf {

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
inline const Obj kNull;

constexpr std::array<uint8_t, 256> make_char_class() {
  std::array<uint8_t, 256> t{};
  for (uint8_t c : {uint8_t(0), uint8_t(9), uint8_t(10), uint8_t(12), uint8_t(13), uint8_t(32)}) t[c] = 1;
  for (uint8_t c : {'(', ')', '<', '>', '[', ']', '{', '}', '/', '%'}) t[c] = 2;
  return t;
}
inline constexpr auto kCharClass = make_char_class();
inline bool ws(uint8_t c) { return kCharClass[c] == 1; }
inline bool regular(uint8_t c) { return kCharClass[c] == 0; }

// The bytes the hex digits of p[0, end) give, anything else skipped, an odd last digit's other half 0.
void decode_hex_bytes(const uint8_t* p, size_t end, std::string* out);

// Where `needle` first is in [p, end); `end` where it is not.
const uint8_t* find_bytes(const uint8_t* p, const uint8_t* end, const char* needle, size_t nlen);

constexpr int kMaxDepth = 64;  // objects inside each other, and page-tree nodes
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
  bool integer(long long* v);
  double number();
  void literal(std::string* out);
  void hex(std::string* out);
  void name(std::string* out);
  // One object here.  False at a keyword (i left at it), at a stray delimiter (i past it), at the end, or where the
  // budget ran out (stopped()).
  bool value(Obj* out, int depth = 0) {
    skip();
    return value_at(out, depth, /*fresh=*/false);
  }
  bool value_at(Obj* out, int depth, bool fresh);
};

inline double num(const Obj& o, double dflt = 0) { return o.t == Obj::kNum && std::isfinite(o.n) ? o.n : dflt; }
// A whole number from an object, within [lo, hi] (dflt where it is not a number).
inline long long whole(const Obj& o, long long dflt, long long lo, long long hi) {
  const double v = num(o, double(dflt));
  if (!(v >= double(lo))) return lo;
  if (v >= double(hi)) return hi;
  return (long long)v;
}
inline long long whole(double v, long long lo, long long hi) {
  if (!(v >= double(lo))) return lo;
  if (v >= double(hi)) return hi;
  return (long long)v;
}

}  // namespace flyx::document::pdf
