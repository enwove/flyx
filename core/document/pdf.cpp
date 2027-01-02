// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// PDF (ISO 32000) read for its text, step by step: pdf_file finds the file's objects and pages (pdf_object reads one,
// pdf_filters decodes its stream), pdf_page runs a page's content for the text it draws in the fonts of pdf_fonts, and
// pdf_images gives a page that shows almost no text but draws a raster image (a scan) as that image.  Encrypted files
// are refused.
#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/document/formats.h"
#include "core/document/pdf_file.h"
#include "core/document/pdf_images.h"
#include "core/document/pdf_page.h"

namespace flyx::document {
namespace {

size_t code_points(std::string_view s) {
  size_t n = 0;
  for (const char c : s)
    if ((uint8_t(c) & 0xc0) != 0x80 && c != ' ' && c != '\n') ++n;
  return n;
}

}  // namespace

bool read_pdf(const uint8_t* data, size_t n, std::string_view pages, const PdfOptions& opt, Budget* b, Body* out,
              std::string* err) {
  static constexpr char kMagic[] = "%PDF-";
  const size_t head = std::min<size_t>(n, 1024);
  const uint8_t* magic = pdf::find_bytes(data, data + head, kMagic, 5);
  if (magic == data + head) return *err = "is not a PDF file (no %PDF- header)", false;
  // Offsets count from the header: bytes before it (a mail gateway's, say) are not the file's.
  const size_t skip = size_t(magic - data);
  pdf::Doc doc(data + skip, n - skip, b);
  if (!doc.open(err)) return false;
  const int count = int(doc.pages.size());
  std::vector<int> chosen;
  if (!select_pages(pages, count, "page", &chosen, err)) return false;
  if (int(chosen.size()) > kMaxPages) {
    *err = pages.empty() ? "has " + std::to_string(count) + " pages; at most " + std::to_string(kMaxPages) +
                               " are read at once: name the ones to read in `pages` (\"1-" +
                               std::to_string(kMaxPages) + "\")"
                         : "selects " + std::to_string(chosen.size()) + " pages; at most " +
                               std::to_string(kMaxPages) + " are read at once";
    return false;
  }
  out->attrs = " pages=\"" + std::to_string(count) + "\"";
  if (!pages.empty()) out->attrs += " selected=\"" + std::string(pages) + "\"";
  int images = 0;
  size_t image_bytes = 0;
  // A page image drawn on several pages is decoded once, and sent (and counted) with each page that draws it.  An
  // image is decoded only where the document's bytes left (expand) cover it, and kept only while it is sent: one that
  // does not fit the request's page images is released at once, and no page image after it is decoded (`full`).
  std::unordered_map<const pdf::Obj*, std::pair<std::shared_ptr<const interfaces::ImageInput>, std::string>> seen;
  bool full = false;
  const std::string full_note =
      "the request's page images already take " + std::to_string(opt.max_image_bytes >> 20) + " MiB";
  for (const int k : chosen) {
    const auto& page = doc.pages[size_t(k - 1)];
    const pdf::PageContent content = pdf::read_page(doc, page);
    const std::string number = std::to_string(k);
    if (!b->ok()) return *err = "page " + number, false;
    const std::string text = tidy_text(content.text);
    // The page's text with its marker, spent from the document's text before it is written.
    auto put = [&](const std::string& s) {
      if (!b->take_text(s.size())) return false;
      out->text(s);
      return true;
    };
    const bool scan = code_points(text) < 200 && content.largest.obj && content.largest.w >= 128 &&
                      content.largest.h >= 128;
    if (scan && opt.images && images < opt.max_images) {
      auto [it, fresh] = seen.try_emplace(content.largest.obj);
      auto& [img, note] = it->second;
      if (fresh && full) {
        note = full_note;
      } else if (fresh) {
        img = pdf::page_image(doc, *content.largest.obj, &note);
        if (!b->ok()) return *err = "page " + number + "'s image", false;
        if (img && img->bytes.size() > b->expand) {
          img.reset();
          note = "its image would take the document past its 256 MiB of decoded data";
          full = true;
        }
      }
      if (img && image_bytes + img->bytes.size() <= opt.max_image_bytes) {
        ++images;
        image_bytes += img->bytes.size();
        if (!put(text.empty() ? "[page " + number + ": scanned, as an image]\n"
                              : "[page " + number + ", with its image]\n"))
          return *err = "page " + number, false;
        out->image(img);
        if (!put(text.empty() ? "\n\n" : "\n" + text + "\n\n")) return *err = "page " + number, false;
        continue;
      }
      if (img) {  // decoded but not sent: not kept
        img.reset();
        note = full_note;
        full = true;
      }
      if (text.empty()) {
        if (!put("[page " + number + ": no text; " + note + "]\n\n")) return *err = "page " + number, false;
        continue;
      }
    } else if (scan && opt.images && text.empty()) {
      if (!put("[page " + number + ": no text; at most " + std::to_string(opt.max_images) +
               " pages of the request's documents are sent as images]\n\n"))
        return *err = "page " + number, false;
      continue;
    }
    if (!put(text.empty() ? "[page " + number + ": no text]\n\n" : "[page " + number + "]\n" + text + "\n\n"))
      return *err = "page " + number, false;
  }
  return true;
}

}  // namespace flyx::document
