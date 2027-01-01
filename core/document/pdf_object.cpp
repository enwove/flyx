// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/document/pdf_object.h"

#include <algorithm>
#include <utility>

#include "core/interfaces/byte_scan.h"
#include "core/interfaces/hex_digit.h"

namespace flyx::document::pdf {
using interfaces::hex_digit;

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
        const int d0 = hex_digit(p[i]), d1 = hex_digit(p[i + 1]);
        const int d2 = hex_digit(p[i + 2]), d3 = hex_digit(p[i + 3]);
        const int d4 = hex_digit(p[i + 4]), d5 = hex_digit(p[i + 5]);
        const int d6 = hex_digit(p[i + 6]), d7 = hex_digit(p[i + 7]);
        if ((d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7) < 0) break;
        buf[bn] = char((d0 << 4) | d1);
        buf[bn + 1] = char((d2 << 4) | d3);
        buf[bn + 2] = char((d4 << 4) | d5);
        buf[bn + 3] = char((d6 << 4) | d7);
        bn += 4;
        i += 8;
      }
      while (i + 2 <= end && bn < kBuf) {
        const int d0 = hex_digit(p[i]), d1 = hex_digit(p[i + 1]);
        if ((d0 | d1) < 0) break;
        buf[bn++] = char((d0 << 4) | d1);
        i += 2;
      }
      if (bn >= kBuf - 4) flush();
      if (i >= end) break;
    }
    const int d = hex_digit(p[i++]);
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

namespace {

constexpr size_t kMaxArrayItems = size_t(1) << 16;  // elements of one array kept
constexpr size_t kMaxDictKeys = size_t(1) << 12;    // keys of one dictionary kept (a lookup scans them)

// The bytes of a literal string that stand for themselves: up to a backslash or a parenthesis.
inline size_t scan_literal_run(const uint8_t* p, size_t n) noexcept {
  return interfaces::find_byte<interfaces::AnyOf<'\\', '(', ')'>>(reinterpret_cast<const char*>(p), 0, n);
}

}  // namespace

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

bool Lexer::integer(long long* v) {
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

double Lexer::number() {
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

void Lexer::literal(std::string* out) {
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

void Lexer::hex(std::string* out) {
  const size_t from = i++;
  const auto* end_ptr = static_cast<const uint8_t*>(std::memchr(p + i, '>', n - i));
  const size_t end = end_ptr ? size_t(end_ptr - p) : n;
  decode_hex_bytes(p + i, end - i, out);
  i = end < n ? end + 1 : end;
  scanned(from);
}

void Lexer::name(std::string* out) {
  const size_t from = i++;
  while (i < n && regular(p[i])) {
    size_t run = i;
    while (run < n && regular(p[run]) && p[run] != '#') ++run;
    if (run > i) {
      out->append(reinterpret_cast<const char*>(p) + i, run - i);
      i = run;
      if (i >= n || !regular(p[i])) break;
    }
    if (p[i] == '#' && i + 2 < n && hex_digit(p[i + 1]) >= 0 && hex_digit(p[i + 2]) >= 0) {
      out->push_back(char(hex_digit(p[i + 1]) * 16 + hex_digit(p[i + 2])));
      i += 3;
    } else {
      out->push_back(char(p[i++]));
    }
  }
  scanned(from);
}

bool Lexer::value_at(Obj* out, int depth, bool fresh) {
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

}  // namespace flyx::document::pdf
