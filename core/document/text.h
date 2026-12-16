// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Small text helpers the document readers share: UTF-8 out of code points, ASCII case and blanks, a client's string
// cut for an error message without splitting a character, and markup in the <document> wrapper made inert.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace flyx::document {

inline void put_utf8(uint32_t cp, std::string* out) {
  if (cp < 0x80) {
    out->push_back(char(cp));
  } else if (cp < 0x800) {
    out->push_back(char(0xc0 | (cp >> 6)));
    out->push_back(char(0x80 | (cp & 0x3f)));
  } else if (cp < 0x10000) {
    out->push_back(char(0xe0 | (cp >> 12)));
    out->push_back(char(0x80 | ((cp >> 6) & 0x3f)));
    out->push_back(char(0x80 | (cp & 0x3f)));
  } else {
    out->push_back(char(0xf0 | (cp >> 18)));
    out->push_back(char(0x80 | ((cp >> 12) & 0x3f)));
    out->push_back(char(0x80 | ((cp >> 6) & 0x3f)));
    out->push_back(char(0x80 | (cp & 0x3f)));
  }
}

inline std::string ascii_lower(std::string_view s) {
  std::string out(s);
  for (char& c : out)
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
  return out;
}

inline std::string trim_blanks(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
  return std::string(s);
}

// At most `max` bytes of `s`, cut before a UTF-8 continuation byte rather than inside a character.
inline std::string clip_utf8(std::string_view s, size_t max) {
  if (s.size() <= max) return std::string(s);
  size_t n = max;
  while (n > 0 && (uint8_t(s[n]) & 0xc0) == 0x80) --n;
  return std::string(s.substr(0, n));
}

namespace detail {

constexpr auto make_escape_table(bool attribute) {
  struct Table {
    uint8_t cls[256]{};
  } t{};
  for (int c = 0; c < 0x20; ++c) {
    if (attribute || (c != '\n' && c != '\t')) t.cls[c] = 5;
  }
  t.cls[static_cast<unsigned char>('&')] = 1;
  t.cls[static_cast<unsigned char>('"')] = 2;
  t.cls[static_cast<unsigned char>('<')] = 3;
  t.cls[static_cast<unsigned char>('>')] = 4;
  return t;
}

inline constexpr auto kEscapeText = make_escape_table(false);
inline constexpr auto kEscapeAttr = make_escape_table(true);

constexpr auto make_escaped_extra_table() {
  struct Table {
    uint8_t extra[256]{};
  } t{};
  t.extra[static_cast<unsigned char>('&')] = 4;
  t.extra[static_cast<unsigned char>('"')] = 5;
  t.extra[static_cast<unsigned char>('<')] = 3;
  t.extra[static_cast<unsigned char>('>')] = 3;
  return t;
}

inline constexpr auto kEscapedExtra = make_escaped_extra_table();

}  // namespace detail

// The bytes escape_markup(s, attribute) gives, counted without building it.
inline size_t escaped_size(std::string_view s) {
  size_t n = s.size();
  for (const unsigned char c : s) n += detail::kEscapedExtra.extra[c];
  return n;
}

// Text that goes inside the wrapper's markup (a name attribute, the context, a sheet's name): &, <, > and " as
// entities; control characters as spaces (in an attribute, line breaks and tabs too).
inline std::string escape_markup(std::string_view s, bool attribute = false) {
  const uint8_t* tbl = attribute ? detail::kEscapeAttr.cls : detail::kEscapeText.cls;
  const char* p = s.data();
  const size_t n = s.size();
  size_t i = 0;
  while (i < n && !tbl[static_cast<unsigned char>(p[i])]) ++i;
  if (i == n) return std::string(s);
  std::string out;
  out.reserve(n + 16);
  out.append(p, i);
  while (i < n) {
    const uint8_t cls = tbl[static_cast<unsigned char>(p[i++])];
    if (cls == 1) out.append("&amp;", 5);
    else if (cls == 2) out.append("&quot;", 6);
    else if (cls == 3) out.append("&lt;", 4);
    else if (cls == 4) out.append("&gt;", 4);
    else out.push_back(' ');
    const size_t run = i;
    while (i < n && !tbl[static_cast<unsigned char>(p[i])]) ++i;
    if (i > run) out.append(p + run, i - run);
  }
  return out;
}

// Where the next "</document" (in any case) starts at or after `from` in s; npos where there is none.
inline size_t find_wrapper_close(std::string_view s, size_t from) {
  static constexpr std::string_view kRest = "/document";
  for (size_t at = s.find('<', from); at != std::string_view::npos; at = s.find('<', at + 1)) {
    if (s.size() - at <= kRest.size()) return std::string_view::npos;
    bool same = true;
    for (size_t k = 0; k < kRest.size() && same; ++k) {
      const char c = s[at + 1 + k];
      same = (c >= 'A' && c <= 'Z' ? char(c - 'A' + 'a') : c) == kRest[k];
    }
    if (same) return at;
  }
  return std::string_view::npos;
}

// A document's own text with every "</document" (in any case) written "&lt;/document": the text cannot close its
// wrapper early and seem to be outside it.  One pass over the text, which is left as it is when there is none.
inline void defuse_wrapper(std::string* text) {
  size_t at = find_wrapper_close(*text, 0);
  if (at == std::string::npos) return;
  size_t count = 0;
  for (size_t k = at; k != std::string::npos; k = find_wrapper_close(*text, k + 1)) ++count;
  std::string out;
  out.reserve(text->size() + 3 * count);
  size_t from = 0;
  for (; at != std::string::npos; at = find_wrapper_close(*text, at + 1)) {
    out.append(*text, from, at - from);
    out += "&lt;";
    from = at + 1;
  }
  out.append(*text, from, std::string::npos);
  *text = std::move(out);
}

}  // namespace flyx::document
