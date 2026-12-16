// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/formats/pytext.h"

#include <algorithm>
#include <charconv>
#include <cstdint>

namespace flyx::models::formats {
namespace {

// Length of the Unicode whitespace character (as Python's str.isspace sees
// it) starting at s[i], or 0.
size_t space_len(std::string_view s, size_t i) {
  unsigned char c = static_cast<unsigned char>(s[i]);
  if (c == ' ' || (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x1F)) return 1;
  if (c < 0x80) return 0;
  uint32_t cp = 0;
  size_t n = 0;
  if ((c >> 5) == 6) cp = c & 0x1F, n = 2;
  else if ((c >> 4) == 14) cp = c & 0x0F, n = 3;
  else return 0;
  if (i + n > s.size()) return 0;
  for (size_t k = 1; k < n; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
  bool sp = cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
            cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
  return sp ? n : 0;
}

bool is_cont(unsigned char c) { return (c & 0xC0) == 0x80; }

// Valid UTF-8 sequence length starting at s[i] (RFC 3629), or 0 on invalid byte.
size_t valid_utf8_len(const unsigned char* p, size_t n, size_t i) {
  const unsigned char b0 = p[i];
  if (b0 < 0x80) return 1;
  if (b0 >= 0xC2 && b0 <= 0xDF) {
    return (i + 1 < n && is_cont(p[i + 1])) ? 2 : 0;
  }
  if (b0 >= 0xE0 && b0 <= 0xEF) {
    if (i + 2 >= n || !is_cont(p[i + 1]) || !is_cont(p[i + 2])) return 0;
    const unsigned char b1 = p[i + 1];
    if (b0 == 0xE0 && b1 < 0xA0) return 0;
    if (b0 == 0xED && b1 >= 0xA0) return 0;
    return 3;
  }
  if (b0 >= 0xF0 && b0 <= 0xF4) {
    if (i + 3 >= n || !is_cont(p[i + 1]) || !is_cont(p[i + 2]) || !is_cont(p[i + 3])) return 0;
    const unsigned char b1 = p[i + 1];
    if (b0 == 0xF0 && b1 < 0x90) return 0;
    if (b0 == 0xF4 && b1 >= 0x90) return 0;
    return 4;
  }
  return 0;
}

// Appends `s` as a JSON string literal byte-identical to ojson(s).dump(-1, ' ', false, replace).
void append_json_string(const std::string& s, std::string* out) {
  static constexpr char kHex[] = "0123456789abcdef";
  const size_t orig = out->size();
  const auto* p = reinterpret_cast<const unsigned char*>(s.data());
  const size_t n = s.size();
  out->push_back('"');
  size_t i = 0;
  while (i < n) {
    const size_t start = i;
    while (i < n) {
      const unsigned char c = p[i];
      if (c < 0x20 || c >= 0x80 || c == '"' || c == '\\') break;
      ++i;
    }
    if (i > start) out->append(s.data() + start, i - start);
    if (i >= n) break;
    const unsigned char c = p[i];
    if (c < 0x80) {
      switch (c) {
        case '"': out->append("\\\"", 2); break;
        case '\\': out->append("\\\\", 2); break;
        case '\b': out->append("\\b", 2); break;
        case '\f': out->append("\\f", 2); break;
        case '\n': out->append("\\n", 2); break;
        case '\r': out->append("\\r", 2); break;
        case '\t': out->append("\\t", 2); break;
        default: {
          const char esc[6] = {'\\', 'u', '0', '0', kHex[c >> 4], kHex[c & 0x0f]};
          out->append(esc, 6);
          break;
        }
      }
      ++i;
    } else {
      const size_t mb_start = i;
      while (i < n && p[i] >= 0x80) {
        const size_t len = valid_utf8_len(p, n, i);
        if (!len) {
          out->resize(orig);
          *out += ojson(s).dump(-1, ' ', false, ojson::error_handler_t::replace);
          return;
        }
        i += len;
      }
      out->append(s.data() + mb_start, i - mb_start);
    }
  }
  out->push_back('"');
}

void dump(const ojson& j, std::string* out) {
  switch (j.type()) {
    case ojson::value_t::object: {
      if (j.empty()) {
        *out += "{}";
        return;
      }
      out->push_back('{');
      bool first = true;
      for (auto it = j.begin(); it != j.end(); ++it) {
        if (!first) out->append(", ", 2);
        first = false;
        append_json_string(it.key(), out);
        out->append(": ", 2);
        dump(it.value(), out);
      }
      out->push_back('}');
      return;
    }
    case ojson::value_t::array: {
      if (j.empty()) {
        *out += "[]";
        return;
      }
      out->push_back('[');
      bool first = true;
      for (const auto& v : j) {
        if (!first) out->append(", ", 2);
        first = false;
        dump(v, out);
      }
      out->push_back(']');
      return;
    }
    case ojson::value_t::string:
      append_json_string(j.get_ref<const std::string&>(), out);
      return;
    case ojson::value_t::null:
      out->append("null", 4);
      return;
    case ojson::value_t::boolean:
      if (j.get<bool>()) out->append("true", 4);
      else out->append("false", 5);
      return;
    case ojson::value_t::number_integer: {
      char buf[32];
      const auto res = std::to_chars(buf, buf + sizeof(buf), j.get<int64_t>());
      out->append(buf, size_t(res.ptr - buf));
      return;
    }
    case ojson::value_t::number_unsigned: {
      char buf[32];
      const auto res = std::to_chars(buf, buf + sizeof(buf), j.get<uint64_t>());
      out->append(buf, size_t(res.ptr - buf));
      return;
    }
    default:
      *out += j.dump(-1, ' ', false, ojson::error_handler_t::replace);
  }
}

}  // namespace

std::string_view py_strip(std::string_view s) {
  size_t b = 0;
  while (b < s.size()) {
    size_t n = space_len(s, b);
    if (!n) break;
    b += n;
  }
  size_t e = s.size();
  while (e > b) {
    size_t k = e - 1;  // start of the last character
    while (k > b && is_cont(static_cast<unsigned char>(s[k]))) --k;
    size_t n = space_len(s, k);
    if (!n || k + n != e) break;
    e = k;
  }
  return s.substr(b, e - b);
}

std::string py_json(const ojson& j) {
  std::string out;
  dump(j, &out);
  return out;
}

std::string py_str(const ojson& j) {
  switch (j.type()) {
    case ojson::value_t::string: return j.get<std::string>();
    case ojson::value_t::boolean: return j.get<bool>() ? "True" : "False";
    case ojson::value_t::null: return "None";
    case ojson::value_t::object:
    case ojson::value_t::array: return py_json(j);
    default: return j.dump();
  }
}

bool holds_client_text(const ojson& j) {
  if (j.is_string() || (j.is_object() && !j.empty())) return true;
  if (j.is_array())
    for (const auto& v : j)
      if (holds_client_text(v)) return true;
  return false;
}

}  // namespace flyx::models::formats
