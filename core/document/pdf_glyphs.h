// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a simple PDF font's codes are as Unicode where the font has no ToUnicode map: the base encodings of ISO 32000
// Annex D (StandardEncoding, WinAnsiEncoding, MacRomanEncoding), and glyph names as /Differences give them
// ("eacute", "quotedblleft", "uni00E9", "u1F600", "f_f", "one.oldstyle").
#pragma once

#include <cstdint>
#include <string_view>

namespace flyx::document::pdf {

enum class BaseEncoding { kStandard, kWinAnsi, kMacRoman };

// The code point of `code` in `enc`; 0 where the encoding leaves it undefined.
uint32_t encoding_unicode(BaseEncoding enc, uint8_t code);

// The code points a glyph name stands for (at most 4, *n set); false for a name with no known meaning ("g12",
// "glyph7", "cid321").
bool glyph_unicode(std::string_view name, uint32_t out[4], int* n);

}  // namespace flyx::document::pdf
