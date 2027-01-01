// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A page's image as the model takes one: JPEG as it is; Flate or raw samples in gray, RGB, CMYK or indexed color as a
// BMP, at most 2048 pixels a side.
#pragma once

#include <memory>
#include <string>

#include "core/document/pdf_file.h"

namespace flyx::document::pdf {

// The image an image XObject draws, or null (*why) where it is in a codec or color space not read here.
std::shared_ptr<const interfaces::ImageInput> page_image(Doc& doc, const Obj& x, std::string* why);

}  // namespace flyx::document::pdf
