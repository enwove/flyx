// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A minimal XML reader for the parts of Office documents: start and end tags, attributes and text, the five
// predefined entities and character references decoded.  A DOCTYPE is skipped and its entities never expanded (no
// "billion laughs"), comments and processing instructions are skipped, CDATA is text.  Names are compared by their
// local part (after the namespace prefix), as OOXML's own prefixes vary from writer to writer.
#pragma once

#include <string>
#include <string_view>

namespace flyx::document {

class XmlReader {
 public:
  explicit XmlReader(std::string_view text) : s_(text) {}
  enum Event { kStart, kEnd, kText, kDone, kError };
  Event next();
  // kStart and kEnd: the element's local name.  kStart of <x/> is followed by its kEnd at once.
  std::string_view name() const { return name_; }
  // kStart: an attribute's raw (un-unescaped) slice by its local name ("" when absent); prefixed: only a namespaced
  // one (r:id, not id).  Valid while the input text lives.
  std::string_view raw_attr(std::string_view local, bool prefixed = false) const;
  // kStart: up to two unprefixed attributes' raw slices in a single pass over the tag's attributes.
  void raw_attr_pair(std::string_view a_local, std::string_view b_local, std::string_view* a_out,
                     std::string_view* b_out) const;
  // kStart: an attribute's decoded value by its local name ("" when absent); prefixed: only a namespaced one (r:id,
  // not id).
  std::string attr(std::string_view local, bool prefixed = false) const;
  // kText: the text, decoded. Valid until the next next() call (and while the input text lives).
  std::string_view text() const;
  // Where reading has got to in the text (the bytes read so far).
  size_t offset() const { return i_; }
  // Elements open: an element's kStart counts itself, its kEnd no longer.
  int depth() const { return depth_; }

 private:
  std::string_view s_;
  size_t i_ = 0;
  int depth_ = 0;
  std::string_view name_, attrs_, text_raw_;
  mutable std::string text_;
  mutable bool text_needs_unescape_ = false;
  mutable bool text_decoded_ = false;
  bool pending_end_ = false;  // <x/>: its kEnd comes next
};

// `raw` with its entity and character references decoded (an unknown or malformed one kept as it is).
void xml_unescape_into(std::string_view raw, std::string* out);
std::string xml_unescape(std::string_view raw);
// The local part of a qualified name ("w:t" -> "t").
std::string_view xml_local(std::string_view qname);

}  // namespace flyx::document
