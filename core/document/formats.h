// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The readers behind core/document/document.h: each turns one kind of file into the body of its <document> element
// (its text, with [page K] / [slide K] / [sheet NAME] markers, and for a scanned PDF page its image).  Each spends a
// Budget as it reads and stops the moment any part of it runs out.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "core/document/document.h"
#include "core/interfaces/chat.h"

namespace flyx::document {

class Zip;

// What reading one document may cost, spent as it is read: what it expands to and keeps, what it keeps parsed, the
// page content it interprets, the steps it takes and the time; and the text it may give.  A reader that runs out of
// one stops at once and fails; `hit` says which ran out (the request's error names it).  Every limit is the
// request's (HTTP 400).
struct Budget {
  // Bytes taken out of the file or kept from it: streams decompressed or copied, archive members, the strings and
  // names of kept PDF objects, an Excel workbook's shared strings.
  uint64_t expand = kMaxExpanded;
  uint64_t nodes = kMaxNodes;        // PDF objects parsed and kept, CMap entries, object stream index entries,
                                     // shared strings
  uint64_t content = kMaxContent;    // page content interpreted: each page's, and a form's each time it is drawn
  // Steps: tokens, operators, glyphs, lookups, page-tree visits, XML events, DEFLATE blocks, and every
  // kBytesPerStep bytes scanned (comments, strings, XML text, searches).
  uint64_t work = kMaxWork;
  size_t text = kMaxText;            // text bytes the document may still give
  double deadline_ms = 0;            // os::now_ms() past this, the document took too long (0: no deadline)
  enum Hit { kNone, kExpand, kNodes, kContent, kWork, kTime, kText, kDepth } hit = kNone;
  static constexpr uint64_t kBytesPerStep = 16;

  bool ok() const { return hit == kNone; }
  // Takes n of *left, or records `why` and refuses.
  bool take(uint64_t* left, uint64_t n, Hit why) {
    if (hit != kNone) return false;
    if (n > *left) return hit = why, false;
    *left -= n;
    return true;
  }
  bool take_text(size_t n) {
    if (hit != kNone) return false;
    if (n > text) return hit = kText, false;
    text -= n;
    return true;
  }
  // n steps of work; now and then the clock too.
  bool step(uint64_t n = 1);
  // Inline fast path for step(n): delegates to step(n) only on exhaustion or clock-check boundaries.
  bool step_fast(uint64_t n = 1) {
    if (hit == kNone && n <= work && since_clock_ + n < 4096) {
      work -= n;
      since_clock_ += n;
      return true;
    }
    return step(n);
  }
  // n bytes scanned: a step of work for every kBytesPerStep of them.
  bool scan(uint64_t n) {
    bytes_ += n;
    const uint64_t steps = bytes_ / kBytesPerStep;
    bytes_ %= kBytesPerStep;
    return steps ? step_fast(steps) : ok();
  }
  // Markup or tables nested past what is read: the document is refused (kDepth).
  bool too_deep() { return hit == kNone ? (hit = kDepth, false) : false; }

 private:
  uint64_t since_clock_ = 0, bytes_ = 0;
};

// What a reader gives: attributes for the <document> tag (` pages="12"`), and its content in order.
struct Body {
  std::string attrs;
  std::vector<interfaces::ContentPart> parts;
  void text(std::string_view s) {
    if (s.empty()) return;
    if (parts.empty() || parts.back().kind != interfaces::ContentPart::kText)
      parts.push_back(interfaces::ContentPart::make_text(""));
    parts.back().text += s;
  }
  void image(std::shared_ptr<const interfaces::ImageInput> img) {
    parts.push_back(interfaces::ContentPart::make_image(std::move(img)));
  }
  size_t text_bytes() const {
    size_t n = 0;
    for (const auto& p : parts) n += p.text.size();
    return n;
  }
  int images() const {
    int n = 0;
    for (const auto& p : parts) n += p.kind == interfaces::ContentPart::kImage;
    return n;
  }
  size_t image_bytes() const {
    size_t n = 0;
    for (const auto& p : parts) n += p.image ? p.image->bytes.size() : 0;
    return n;
  }
};

// Sorted, distinct 1-based numbers in [1, count] from "1-5,8", "3", "2-" (to the last); "" selects all.  False (and
// *err) where the spec is malformed, longer than kMaxPagesSpec bytes, or names a number past `count` (`unit`:
// "page", "slide").
bool select_pages(std::string_view spec, int count, const char* unit, std::vector<int>* out, std::string* err);

// Office Open XML: the main parts read from the archive.  At most kMaxPages slides or sheets.
bool read_docx(const Zip& zip, Budget* b, Body* out, std::string* err);
bool read_pptx(const Zip& zip, std::string_view pages, Budget* b, Body* out, std::string* err);
bool read_xlsx(const Zip& zip, Budget* b, Body* out, std::string* err);

// PDF.  images: a scanned page (almost no text, a raster image of some size) gives that image after its marker,
// while max_images and max_image_bytes allow; else the marker says the page has no text.
struct PdfOptions {
  bool images = false;
  int max_images = 0;
  size_t max_image_bytes = 0;
};
bool read_pdf(const uint8_t* data, size_t n, std::string_view pages, const PdfOptions& opt, Budget* b, Body* out,
              std::string* err);

// Text tidied for the model: CR LF and lone CR as LF, no spaces or tabs before a line's end, at most one empty line in
// a row, none at the start or the end.
std::string tidy_text(std::string_view s);

}  // namespace flyx::document
