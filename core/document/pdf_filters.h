// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The stream filters a PDF names beside FlateDecode (inflate.h): each appends to *out, at most to `limit` bytes of it.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

#include "core/document/pdf_object.h"

namespace flyx::document::pdf {

void ascii_hex(std::string_view in, std::string* out);
bool ascii85(std::string_view in, std::string* out);
bool run_length(std::string_view in, std::string* out, size_t limit);
// LZW as TIFF and PDF write it: 9 to 12 bit codes, 256 clears, 257 ends.
bool lzw(std::string_view in, bool early, std::string* out, size_t limit);
// PNG (10..15) and TIFF (2) predictors, as /DecodeParms gives them.
void unpredict(const Obj* parms, std::string* data);

}  // namespace flyx::document::pdf
