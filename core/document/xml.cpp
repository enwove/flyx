// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/document/xml.h"

#include <cstdint>

namespace flyx::document {
namespace {

bool space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

void put_utf8(uint32_t cp, std::string* out) {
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

}  // namespace

std::string_view xml_local(std::string_view qname) {
  const size_t colon = qname.find(':');
  return colon == std::string_view::npos ? qname : qname.substr(colon + 1);
}

std::string xml_unescape(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  for (size_t i = 0; i < raw.size();) {
    if (raw[i] != '&') {
      out.push_back(raw[i++]);
      continue;
    }
    const size_t semi = raw.find(';', i + 1);
    if (semi == std::string_view::npos || semi - i > 12) {
      out.push_back(raw[i++]);
      continue;
    }
    const std::string_view ref = raw.substr(i + 1, semi - i - 1);
    uint32_t cp = 0;
    bool ok = true;
    if (ref == "lt") cp = '<';
    else if (ref == "gt") cp = '>';
    else if (ref == "amp") cp = '&';
    else if (ref == "quot") cp = '"';
    else if (ref == "apos") cp = '\'';
    else if (ref.size() > 1 && ref[0] == '#') {
      const bool hex = ref[1] == 'x' || ref[1] == 'X';
      const std::string_view digits = ref.substr(hex ? 2 : 1);
      ok = !digits.empty();
      for (const char c : digits) {
        uint32_t d = 0;
        if (c >= '0' && c <= '9') d = uint32_t(c - '0');
        else if (hex && c >= 'a' && c <= 'f') d = uint32_t(c - 'a' + 10);
        else if (hex && c >= 'A' && c <= 'F') d = uint32_t(c - 'A' + 10);
        else ok = false;
        cp = cp * (hex ? 16 : 10) + d;
        if (cp > 0x10ffff) ok = false;
        if (!ok) break;
      }
      ok = ok && cp != 0 && !(cp >= 0xd800 && cp <= 0xdfff);
    } else {
      ok = false;
    }
    if (!ok) {
      out.push_back(raw[i++]);
      continue;
    }
    put_utf8(cp, &out);
    i = semi + 1;
  }
  return out;
}

XmlReader::Event XmlReader::next() {
  if (pending_end_) {
    pending_end_ = false;
    return kEnd;
  }
  while (i_ < s_.size()) {
    if (s_[i_] != '<') {
      const size_t lt = s_.find('<', i_);
      const size_t end = lt == std::string_view::npos ? s_.size() : lt;
      text_ = xml_unescape(s_.substr(i_, end - i_));
      i_ = end;
      return kText;
    }
    const std::string_view rest = s_.substr(i_);
    if (rest.starts_with("<?")) {
      const size_t e = s_.find("?>", i_ + 2);
      if (e == std::string_view::npos) return kError;
      i_ = e + 2;
      continue;
    }
    if (rest.starts_with("<!--")) {
      const size_t e = s_.find("-->", i_ + 4);
      if (e == std::string_view::npos) return kError;
      i_ = e + 3;
      continue;
    }
    if (rest.starts_with("<![CDATA[")) {
      const size_t e = s_.find("]]>", i_ + 9);
      if (e == std::string_view::npos) return kError;
      text_ = std::string(s_.substr(i_ + 9, e - i_ - 9));
      i_ = e + 3;
      return kText;
    }
    if (rest.starts_with("<!")) {  // a DOCTYPE, its internal subset in brackets: skipped whole
      int depth = 0;
      size_t j = i_ + 2;
      for (; j < s_.size(); ++j) {
        if (s_[j] == '[') ++depth;
        else if (s_[j] == ']') --depth;
        else if (s_[j] == '>' && depth <= 0) break;
      }
      if (j >= s_.size()) return kError;
      i_ = j + 1;
      continue;
    }
    // A tag: '>' outside quoted attribute values ends it.
    size_t j = i_ + 1;
    char quote = 0;
    for (; j < s_.size(); ++j) {
      const char c = s_[j];
      if (quote) {
        if (c == quote) quote = 0;
      } else if (c == '"' || c == '\'') {
        quote = c;
      } else if (c == '>') {
        break;
      }
    }
    if (j >= s_.size()) return kError;
    std::string_view tag = s_.substr(i_ + 1, j - i_ - 1);
    i_ = j + 1;
    const bool closing = !tag.empty() && tag.front() == '/';
    if (closing) tag.remove_prefix(1);
    const bool empty = !closing && !tag.empty() && tag.back() == '/';
    if (empty) tag.remove_suffix(1);
    size_t k = 0;
    while (k < tag.size() && !space(tag[k])) ++k;
    if (k == 0) return kError;
    name_ = xml_local(tag.substr(0, k));
    attrs_ = tag.substr(k);
    if (closing) return kEnd;
    pending_end_ = empty;
    return kStart;
  }
  return kDone;
}

std::string XmlReader::attr(std::string_view local, bool prefixed) const {
  size_t i = 0;
  const std::string_view a = attrs_;
  while (i < a.size()) {
    while (i < a.size() && space(a[i])) ++i;
    const size_t name_start = i;
    while (i < a.size() && a[i] != '=' && !space(a[i])) ++i;
    const std::string_view qname = a.substr(name_start, i - name_start);
    while (i < a.size() && space(a[i])) ++i;
    if (i >= a.size() || a[i] != '=') {
      if (i == name_start) ++i;
      continue;
    }
    ++i;
    while (i < a.size() && space(a[i])) ++i;
    if (i >= a.size() || (a[i] != '"' && a[i] != '\'')) break;
    const char q = a[i++];
    const size_t value_end = a.find(q, i);
    if (value_end == std::string_view::npos) break;
    if (xml_local(qname) == local && (!prefixed || qname.find(':') != std::string_view::npos))
      return xml_unescape(a.substr(i, value_end - i));
    i = value_end + 1;
  }
  return {};
}

}  // namespace flyx::document
