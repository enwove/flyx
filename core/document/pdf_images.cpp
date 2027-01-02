// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/document/pdf_images.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "core/vision/image.h"

namespace flyx::document::pdf {
namespace {

constexpr int kMaxSide = 2048;  // a page image's longest side once scaled down

// w pixels of 1 (gray), 3 (RGB) or 4 (CMYK) values each as BGR; with `invert` 255 stands for 0 and 0 for 255.
void to_bgr(const uint8_t* s, int comps, int w, bool invert, uint8_t* out) {
  const int flip = invert ? 255 : 0;
  if (comps == 1) {
    for (int x = 0; x < w; ++x, ++s, out += 3) out[0] = out[1] = out[2] = uint8_t(*s ^ flip);
  } else if (comps == 3) {
    for (int x = 0; x < w; ++x, s += 3, out += 3) {
      out[0] = uint8_t(s[2] ^ flip);
      out[1] = uint8_t(s[1] ^ flip);
      out[2] = uint8_t(s[0] ^ flip);
    }
  } else {
    for (int x = 0; x < w; ++x, s += 4, out += 3) {
      const int k = s[3] ^ flip;
      out[0] = uint8_t(255 - std::min(255, (s[2] ^ flip) + k));
      out[1] = uint8_t(255 - std::min(255, (s[1] ^ flip) + k));
      out[2] = uint8_t(255 - std::min(255, (s[0] ^ flip) + k));
    }
  }
}

// An image of w x h pixels, row(y, bgr) giving a row of them, as a 24-bit BMP scaled down by a whole factor (a box
// average) to at most kMaxSide a side.  A side shorter than the factor gives one pixel, averaged over what it has.
template <class Row>
std::shared_ptr<const interfaces::ImageInput> bmp(int w, int h, Row row) {
  const int factor = std::max(1, (std::max(w, h) + kMaxSide - 1) / kMaxSide);
  const int ow = std::max(1, w / factor), oh = std::max(1, h / factor);
  const int bw = std::min(factor, w), bh = std::min(factor, h);  // the box
  const size_t stride = (size_t(ow) * 3 + 3) & ~size_t(3);
  std::vector<uint8_t> file(54 + stride * size_t(oh), 0);
  auto put32 = [&](size_t at, size_t v) {
    for (int k = 0; k < 4; ++k) file[at + size_t(k)] = uint8_t(v >> (8 * k));
  };
  file[0] = 'B';
  file[1] = 'M';
  put32(2, file.size());
  put32(10, 54);
  put32(14, 40);
  put32(18, size_t(ow));
  put32(22, size_t(oh));
  file[26] = 1;
  file[28] = 24;
  put32(34, stride * size_t(oh));
  put32(38, 2835);
  put32(42, 2835);
  std::vector<uint8_t> line(factor > 1 ? size_t(w) * 3 : 0);
  std::vector<uint32_t> sum(factor > 1 ? size_t(ow) * 3 : 0);
  for (int y = 0; y < oh; ++y) {
    uint8_t* to = file.data() + 54 + stride * size_t(oh - 1 - y);  // BMP rows go bottom up
    if (factor == 1) {
      row(y, to);
      continue;
    }
    std::fill(sum.begin(), sum.end(), 0u);
    for (int dy = 0; dy < bh; ++dy) {
      row(y * factor + dy, line.data());
      const uint8_t* from = line.data();
      for (size_t x = 0; x < sum.size(); x += 3)
        for (int dx = 0; dx < bw; ++dx, from += 3)
          for (size_t c = 0; c < 3; ++c) sum[x + c] += from[c];
    }
    for (size_t x = 0; x < sum.size(); ++x) to[x] = uint8_t(sum[x] / uint32_t(bw * bh));
  }
  auto img = std::make_shared<interfaces::ImageInput>();
  std::string err;
  if (!vision::make_image_from_bytes(std::move(file), "image/bmp", "", img.get(), &err)) return nullptr;
  return img;
}

}  // namespace

std::shared_ptr<const interfaces::ImageInput> page_image(Doc& doc, const Obj& x, std::string* why) {
  std::string data, codec;
  if (!doc.decode(x, &data, &codec, why)) return nullptr;
  if (codec == "DCTDecode") {
    const auto* bytes = reinterpret_cast<const uint8_t*>(data.data());
    int width = 0, height = 0;
    if (!vision::image_size(bytes, data.size(), &width, &height, why)) return nullptr;
    if (width <= kMaxSide && height <= kMaxSide) {
      auto img = std::make_shared<interfaces::ImageInput>();
      if (!vision::make_image_from_bytes(std::vector<uint8_t>(data.begin(), data.end()), "image/jpeg", "", img.get(),
                                         why))
        return nullptr;
      return img;
    }
    if (!doc.budget()->step(1 + uint64_t(width) * uint64_t(height) / 64)) return *why = "too complex", nullptr;
    interfaces::RgbImage rgb;
    if (!vision::decode_image_bytes(bytes, data.size(), &rgb, why)) return nullptr;
    return bmp(rgb.width, rgb.height, [&](int y, uint8_t* out) {
      to_bgr(rgb.rgb.data() + size_t(y) * size_t(rgb.width) * 3, 3, rgb.width, false, out);
    });
  }
  if (!codec.empty()) return *why = "its image is " + codec + " data, which is not read here", nullptr;
  const int w = int(whole(doc.at(x, "Width"), 0, 0, 1000000)), h = int(whole(doc.at(x, "Height"), 0, 0, 1000000));
  if (w <= 0 || h <= 0 || w > 20000 || h > 20000 || int64_t(w) * h > (int64_t(1) << 26))
    return *why = "its image is too large", nullptr;
  const bool mask = doc.at(x, "ImageMask").b;
  int bpc = mask ? 1 : int(whole(doc.at(x, "BitsPerComponent"), 8, 0, 64));
  if (bpc != 1 && bpc != 2 && bpc != 4 && bpc != 8 && bpc != 16) return *why = "unsupported bits per sample", nullptr;
  const Obj& cs = doc.at(x, "ColorSpace");
  int comps = 1;
  bool invert = false;
  std::string lookup;
  int base_comps = 0, hival = 0;
  auto family = [&](const Obj& o) -> int {
    const std::string& name = o.t == Obj::kArr && !o.a.empty() ? doc.get(o.a[0]).s : o.s;
    if (name == "DeviceGray" || name == "G" || name == "CalGray") return 1;
    if (name == "DeviceRGB" || name == "RGB" || name == "CalRGB" || name == "Lab") return 3;
    if (name == "DeviceCMYK" || name == "CMYK") return 4;
    if (name == "ICCBased" && o.a.size() > 1) return int(whole(doc.at(doc.get(o.a[1]), "N"), 3, 0, 8));
    if (name == "Separation") return -1;
    return 0;
  };
  if (!mask) {
    const std::string& name = cs.t == Obj::kArr && !cs.a.empty() ? doc.get(cs.a[0]).s : cs.s;
    if ((name == "Indexed" || name == "I") && cs.a.size() >= 4) {
      base_comps = family(doc.get(cs.a[1]));
      hival = int(whole(doc.get(cs.a[2]), 0, 0, 255));
      const Obj& table = doc.get(cs.a[3]);
      std::string why2;
      if (table.t == Obj::kStr) lookup = table.s;
      else if (table.t == Obj::kStream) doc.decode(table, &lookup, nullptr, &why2);
      if (base_comps != 1 && base_comps != 3 && base_comps != 4) return *why = "unsupported color space", nullptr;
      comps = 1;
    } else {
      comps = family(cs);
      if (comps == -1) {
        comps = 1;
        invert = true;  // one ink: none is white
      }
      if (comps != 1 && comps != 3 && comps != 4) return *why = "unsupported color space", nullptr;
    }
  }
  const Obj& decode = doc.at(x, "Decode");
  if (decode.a.size() >= 2 && num(doc.get(decode.a[0])) > num(doc.get(decode.a[1]))) invert = !invert;
  const size_t row = (size_t(w) * size_t(comps) * size_t(bpc) + 7) / 8;
  if (row * size_t(h) > size_t(kMaxStream)) return *why = "its image is too large", nullptr;
  data.resize(row * size_t(h), char(0));  // rows the stream lacks are black
  if (!doc.budget()->step(1 + uint64_t(w) * uint64_t(h) / 64)) return *why = "too complex", nullptr;
  std::vector<uint8_t> palette;  // 256 colors as BGR, those past the last one as it
  if (base_comps) {
    lookup.resize(size_t(hival + 1) * size_t(base_comps), char(0));  // entries the table lacks are 0
    palette.resize(256 * 3);
    to_bgr(reinterpret_cast<const uint8_t*>(lookup.data()), base_comps, hival + 1, false, palette.data());
    for (size_t k = size_t(hival + 1) * 3; k < palette.size(); ++k) palette[k] = palette[k - 3];
  }
  std::vector<uint8_t> unpacked(bpc == 8 ? 0 : size_t(w) * size_t(comps));
  return bmp(w, h, [&](int y, uint8_t* out) {
    const auto* samples = reinterpret_cast<const uint8_t*>(data.data()) + size_t(y) * row;
    if (bpc != 8) {  // a byte each: 16 bits' high one, or fewer bits' share of their highest value (an index: itself)
      const int top = (1 << bpc) - 1, scale = palette.empty() ? 255 / top : 1;
      for (size_t k = 0, bit = 0; k < unpacked.size(); ++k, bit += size_t(bpc))
        unpacked[k] = bpc == 16 ? samples[bit / 8] : uint8_t(((samples[bit / 8] >> (8 - bpc - bit % 8)) & top) * scale);
      samples = unpacked.data();
    }
    if (palette.empty()) return to_bgr(samples, comps, w, invert, out);
    for (int x = 0; x < w; ++x, out += 3) std::memcpy(out, &palette[size_t(samples[x]) * 3], 3);
  });
}

}  // namespace flyx::document::pdf
