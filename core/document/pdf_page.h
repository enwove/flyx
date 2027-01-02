// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A page's content streams run for their text (BT ... ET: Tj, TJ, ', ", Td, TD, Tm, T*), with the positions its glyphs
// are drawn at (a new line where the baseline moves, a space where a gap opens), and for its largest image.
#pragma once

#include <string>

#include "core/document/pdf_file.h"

namespace flyx::document::pdf {

struct Image {
  const Obj* obj = nullptr;
  int w = 0, h = 0;
};

struct PageContent {
  std::string text;
  Image largest;
};
PageContent read_page(Doc& doc, const Doc::Page& page);

}  // namespace flyx::document::pdf
