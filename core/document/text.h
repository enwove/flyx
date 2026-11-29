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

// Text that goes inside the wrapper's markup (a name attribute, the context, a sheet's name): &, <, > and " as
// entities; control characters as spaces (in an attribute, line breaks and tabs too).
inline std::string escape_markup(std::string_view s, bool attribute = false) {
  std::string out;
  out.reserve(s.size());
  for (const char c : s) {
    switch (c) {
      case '&': out += "&amp;"; break;
      case '"': out += "&quot;"; break;
      case '<': out += "&lt;"; break;
      case '>': out += "&gt;"; break;
      default:
        const bool control = uint8_t(c) < 0x20 && (attribute || (c != '\n' && c != '\t'));
        out.push_back(control ? ' ' : c);
    }
  }
  return out;
}

// A document's own text with every "</document" written "&lt;/document": the text cannot close its wrapper early and
// seem to be outside it.
inline void defuse_wrapper(std::string* text) {
  static constexpr std::string_view kClose = "</document";
  for (size_t at = text->find(kClose); at != std::string::npos; at = text->find(kClose, at + 4))
    text->replace(at, 1, "&lt;");
}

}  // namespace flyx::document
