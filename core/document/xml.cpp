// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/document/xml.h"

#include <bit>
#include <cstdint>
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define FLYX_XML_SSE2 1
#else
#define FLYX_XML_SSE2 0
#endif

#include "core/document/text.h"

namespace flyx::document {
namespace {

bool space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

}  // namespace

std::string_view xml_local(std::string_view qname) {
  const size_t colon = qname.find(':');
  return colon == std::string_view::npos ? qname : qname.substr(colon + 1);
}

void xml_unescape_into(std::string_view raw, std::string* out) {
  out->clear();
  const size_t first = raw.find('&');
  if (first == std::string_view::npos) {
    out->assign(raw.data(), raw.size());
    return;
  }
  out->reserve(raw.size());
  out->append(raw.data(), first);
  for (size_t i = first; i < raw.size();) {
    if (raw[i] != '&') {
      const size_t next = raw.find('&', i);
      if (next == std::string_view::npos) {
        out->append(raw.data() + i, raw.size() - i);
        break;
      }
      out->append(raw.data() + i, next - i);
      i = next;
      continue;
    }
    // A reference ends within 12 bytes of its '&' (only those are looked at: text of many '&' and no ';' stays
    // linear).
    const size_t near = raw.substr(i + 1, 12).find(';');
    if (near == std::string_view::npos) {
      out->push_back(raw[i++]);
      continue;
    }
    const size_t semi = i + 1 + near;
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
      out->push_back(raw[i++]);
      continue;
    }
    put_utf8(cp, out);
    i = semi + 1;
  }
}

std::string xml_unescape(std::string_view raw) {
  std::string out;
  xml_unescape_into(raw, &out);
  return out;
}

std::string_view XmlReader::text() const {
  if (!text_needs_unescape_) return text_raw_;
  if (!text_decoded_) {
    if (text_raw_.find('&') == std::string_view::npos) {
      text_needs_unescape_ = false;
      return text_raw_;
    }
    xml_unescape_into(text_raw_, &text_);
    text_decoded_ = true;
  }
  return text_;
}

XmlReader::Event XmlReader::next() {
  if (pending_end_) {
    pending_end_ = false;
    if (depth_ > 0) --depth_;
    return kEnd;
  }
  while (i_ < s_.size()) {
    if (s_[i_] != '<') {
      const size_t lt = s_.find('<', i_);
      const size_t end = lt == std::string_view::npos ? s_.size() : lt;
      text_raw_ = s_.substr(i_, end - i_);
      text_needs_unescape_ = true;
      text_decoded_ = false;
      i_ = end;
      return kText;
    }
    if (i_ + 1 < s_.size() && (s_[i_ + 1] == '!' || s_[i_ + 1] == '?')) {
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
        text_raw_ = s_.substr(i_ + 9, e - i_ - 9);
        text_needs_unescape_ = false;
        text_decoded_ = false;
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
    }
    // A tag: '>' outside quoted attribute values ends it.
    size_t j = i_ + 1;
    const char* const p = s_.data();
    const size_t n = s_.size();
#if FLYX_XML_SSE2
    const __m128i v_gt = _mm_set1_epi8('>');
    const __m128i v_dq = _mm_set1_epi8('"');
    const __m128i v_sq = _mm_set1_epi8('\'');
#endif
    while (j < n) {
#if FLYX_XML_SSE2
      while (j + 16 <= n) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + j));
        const __m128i m =
            _mm_or_si128(_mm_cmpeq_epi8(v, v_gt), _mm_or_si128(_mm_cmpeq_epi8(v, v_dq), _mm_cmpeq_epi8(v, v_sq)));
        const int mask = _mm_movemask_epi8(m);
        if (mask != 0) {
          j += size_t(std::countr_zero(unsigned(mask)));
          goto tag_delim;
        }
        j += 16;
      }
#endif
      while (j < n && p[j] != '>' && p[j] != '"' && p[j] != '\'') ++j;
      if (j >= n) break;
#if FLYX_XML_SSE2
    tag_delim:
#endif
      const char c = p[j];
      if (c == '>') break;
      const size_t close = s_.find(c, j + 1);
      if (close == std::string_view::npos) return kError;
      j = close + 1;
    }
    if (j >= n) return kError;
    std::string_view tag = s_.substr(i_ + 1, j - i_ - 1);
    i_ = j + 1;
    const bool closing = !tag.empty() && tag.front() == '/';
    if (closing) tag.remove_prefix(1);
    const bool empty = !closing && !tag.empty() && tag.back() == '/';
    if (empty) tag.remove_suffix(1);
    size_t k = 0, colon = std::string_view::npos;
    for (; k < tag.size(); ++k) {
      const char c = tag[k];
      if (space(c)) break;
      if (c == ':' && colon == std::string_view::npos) colon = k;
    }
    if (k == 0) return kError;
    name_ = colon == std::string_view::npos ? tag.substr(0, k) : tag.substr(colon + 1, k - colon - 1);
    attrs_ = tag.substr(k);
    if (closing) {
      if (depth_ > 0) --depth_;
      return kEnd;
    }
    pending_end_ = empty;
    ++depth_;
    return kStart;
  }
  return kDone;
}

namespace {

template <class Fn>
void for_each_raw_attr(std::string_view a, Fn&& fn) {
  size_t i = 0;
  while (i < a.size()) {
    while (i < a.size() && space(a[i])) ++i;
    const size_t name_start = i;
    size_t colon = std::string_view::npos;
    while (i < a.size() && a[i] != '=' && !space(a[i])) {
      if (a[i] == ':' && colon == std::string_view::npos) colon = i;
      ++i;
    }
    const size_t name_end = i;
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
    const bool has_prefix = colon != std::string_view::npos;
    const size_t loc_start = has_prefix ? colon + 1 : name_start;
    if (!fn(a.substr(loc_start, name_end - loc_start), has_prefix, a.substr(i, value_end - i))) return;
    i = value_end + 1;
  }
}

}  // namespace

std::string_view XmlReader::raw_attr(std::string_view local, bool prefixed) const {
  std::string_view found;
  for_each_raw_attr(attrs_, [&](std::string_view loc, bool has_prefix, std::string_view val) {
    if ((!prefixed || has_prefix) && loc == local) {
      found = val;
      return false;
    }
    return true;
  });
  return found;
}

void XmlReader::raw_attr_pair(std::string_view a_local, std::string_view b_local, std::string_view* a_out,
                              std::string_view* b_out) const {
  *a_out = {};
  *b_out = {};
  bool got_a = false, got_b = false;
  for_each_raw_attr(attrs_, [&](std::string_view loc, bool /*has_prefix*/, std::string_view val) {
    if (!got_a && loc == a_local) {
      *a_out = val;
      got_a = true;
    } else if (!got_b && loc == b_local) {
      *b_out = val;
      got_b = true;
    }
    return !(got_a && got_b);
  });
}

std::string XmlReader::attr(std::string_view local, bool prefixed) const {
  const std::string_view raw = raw_attr(local, prefixed);
  return raw.empty() ? std::string() : xml_unescape(raw);
}

}  // namespace flyx::document
