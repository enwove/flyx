// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The readers behind core/document/document.h: each turns one kind of file into the body of its <document> element
// (its text, with [page K] / [slide K] / [sheet NAME] markers, and for a scanned PDF page its image).  All of them
// expand at most `budget` bytes (decompressed streams and archive members) and refuse what would go past it.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "core/interfaces/chat.h"

namespace flyx::document {

class Zip;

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
};

// Why a reader failed, beyond its message: a limit refused the input (HTTP 400 either way; the limit is named).
struct Failure {
  bool limit = false;
};

// Sorted, distinct 1-based numbers in [1, count] from "1-5,8", "3", "2-" (to the last); "" selects all.  False (and
// *err) where the spec is malformed or names a number past `count` (`unit`: "page", "slide").
bool select_pages(std::string_view spec, int count, const char* unit, std::vector<int>* out, std::string* err);

// Office Open XML: the main parts read from the archive.
bool read_docx(const Zip& zip, uint64_t* budget, Body* out, std::string* err, Failure* why);
bool read_pptx(const Zip& zip, std::string_view pages, uint64_t* budget, Body* out, std::string* err, Failure* why);
bool read_xlsx(const Zip& zip, uint64_t* budget, Body* out, std::string* err, Failure* why);

// PDF.  images: a scanned page (almost no text, a raster image of some size) gives that image after its marker; else
// the marker says the page has no text.  max_pages: the most pages read at once.
struct PdfOptions {
  bool images = false;
  int max_pages = 600;
  int max_images = 64;
};
bool read_pdf(const uint8_t* data, size_t n, std::string_view pages, const PdfOptions& opt, uint64_t* budget, Body* out,
              std::string* err, Failure* why);

// Text tidied for the model: CR LF and lone CR as LF, no spaces or tabs before a line's end, at most one empty line in
// a row, none at the start or the end.
std::string tidy_text(std::string_view s);

}  // namespace flyx::document
