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

std::vector<uint8_t> init_bmp(int ow, int oh, size_t* stride_out) {
  const size_t stride = (size_t(ow) * 3 + 3) & ~size_t(3);
  *stride_out = stride;
  std::vector<uint8_t> file(54 + stride * size_t(oh), 0);
  auto put32 = [&](size_t at, uint32_t v) {
    for (int k = 0; k < 4; ++k) file[at + size_t(k)] = uint8_t(v >> (8 * k));
  };
  file[0] = 'B';
  file[1] = 'M';
  put32(2, uint32_t(file.size()));
  put32(10, 54);
  put32(14, 40);
  put32(18, uint32_t(ow));
  put32(22, uint32_t(oh));
  file[26] = 1;
  file[28] = 24;
  put32(34, uint32_t(stride * size_t(oh)));
  put32(38, 2835);
  put32(42, 2835);
  return file;
}

std::shared_ptr<const interfaces::ImageInput> finish_bmp(std::vector<uint8_t> file) {
  auto img = std::make_shared<interfaces::ImageInput>();
  std::string err;
  if (!vision::make_image_from_bytes(std::move(file), "image/bmp", "", img.get(), &err)) return nullptr;
  return img;
}

// An image of w x h pixels, pixel(x, y, rgb) giving each, as a 24-bit BMP scaled down by a whole factor (a box
// average) to at most kMaxSide a side; the samples are read a band of rows at a time.  A side shorter than the factor
// gives one pixel, averaged over what it has.
template <class Pixel>
std::shared_ptr<const interfaces::ImageInput> bmp(int w, int h, Pixel pixel) {
  const int factor = std::max(1, (std::max(w, h) + kMaxSide - 1) / kMaxSide);
  const int ow = std::max(1, w / factor), oh = std::max(1, h / factor);
  size_t stride = 0;
  std::vector<uint8_t> file = init_bmp(ow, oh, &stride);
  if (factor == 1) {
    for (int y = 0; y < oh; ++y) {  // not scaled: each pixel as it is
      uint8_t* row = file.data() + 54 + stride * size_t(oh - 1 - y);
      for (int x = 0; x < ow; ++x) {
        uint8_t rgb[3];
        pixel(x, y, rgb);
        row[x * 3] = rgb[2];
        row[x * 3 + 1] = rgb[1];
        row[x * 3 + 2] = rgb[0];
      }
    }
  } else {
    std::vector<uint32_t> sum(size_t(ow) * 3);
    const int bw = std::min(factor, w), bh = std::min(factor, h);  // the box
    const uint32_t area = uint32_t(bw) * uint32_t(bh);
    for (int y = 0; y < oh; ++y) {
      std::fill(sum.begin(), sum.end(), 0u);
      for (int dy = 0; dy < bh; ++dy) {
        const int sy = y * factor + dy;
        for (int ox = 0; ox < ow; ++ox) {
          uint32_t* acc = sum.data() + size_t(ox) * 3;
          const int x0 = ox * factor;
          for (int dx = 0; dx < bw; ++dx) {
            uint8_t rgb[3];
            pixel(x0 + dx, sy, rgb);
            acc[0] += rgb[0];
            acc[1] += rgb[1];
            acc[2] += rgb[2];
          }
        }
      }
      uint8_t* row = file.data() + 54 + stride * size_t(oh - 1 - y);  // BMP rows go bottom up, in BGR order
      for (int x = 0; x < ow; ++x)
        for (int c = 0; c < 3; ++c) row[x * 3 + c] = uint8_t(sum[size_t(x) * 3 + size_t(2 - c)] / area);
    }
  }
  return finish_bmp(std::move(file));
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
    const int w = rgb.width;
    return bmp(rgb.width, rgb.height, [&](int x, int y, uint8_t* o) {
      std::memcpy(o, rgb.rgb.data() + (size_t(y) * size_t(w) + size_t(x)) * 3, 3);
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
  const uint8_t* src = reinterpret_cast<const uint8_t*>(data.data());
  auto sample = [&](size_t r, size_t index) -> uint32_t {
    const size_t bit = index * size_t(bpc);
    const uint8_t* q = src + r * row;
    switch (bpc) {
      case 8: return q[index];
      case 16: return q[index * 2];
      default: return (q[bit / 8] >> (8 - bpc - bit % 8)) & ((1u << bpc) - 1);
    }
  };
  const uint32_t top = bpc == 16 ? 255 : (1u << bpc) - 1;
  uint8_t level[256];  // a sample's 8-bit value, inverted where the image says so
  for (uint32_t v = 0; v <= top; ++v) level[v] = uint8_t(invert ? 255 - v * 255 / top : v * 255 / top);
  if (!doc.budget()->step(1 + uint64_t(w) * uint64_t(h) / 64)) return *why = "too complex", nullptr;
  // Direct row path for unscaled 8-bit non-indexed rasters (avoids per-pixel switches/LUTs on multi-MP scans).
  if (!base_comps && bpc == 8 && w <= kMaxSide && h <= kMaxSide) {
    size_t stride = 0;
    std::vector<uint8_t> file = init_bmp(w, h, &stride);
    for (int y = 0; y < h; ++y) {
      const uint8_t* s = src + size_t(y) * row;
      uint8_t* d = file.data() + 54 + stride * size_t(h - 1 - y);
      if (comps == 3) {
        if (!invert) {
          for (int px = 0; px < w; ++px, s += 3, d += 3) {
            d[0] = s[2];
            d[1] = s[1];
            d[2] = s[0];
          }
        } else {
          for (int px = 0; px < w; ++px, s += 3, d += 3) {
            d[0] = uint8_t(255 - s[2]);
            d[1] = uint8_t(255 - s[1]);
            d[2] = uint8_t(255 - s[0]);
          }
        }
      } else if (comps == 1) {
        if (!invert) {
          for (int px = 0; px < w; ++px, d += 3) d[0] = d[1] = d[2] = s[px];
        } else {
          for (int px = 0; px < w; ++px, d += 3) d[0] = d[1] = d[2] = uint8_t(255 - s[px]);
        }
      } else {  // comps == 4 (CMYK)
        for (int px = 0; px < w; ++px, s += 4, d += 3) {
          const int k = invert ? 255 - s[3] : s[3];
          const int c0 = invert ? 255 - s[0] : s[0];
          const int c1 = invert ? 255 - s[1] : s[1];
          const int c2 = invert ? 255 - s[2] : s[2];
          d[0] = uint8_t(255 - std::min(255, c2 + k));
          d[1] = uint8_t(255 - std::min(255, c1 + k));
          d[2] = uint8_t(255 - std::min(255, c0 + k));
        }
      }
    }
    return finish_bmp(std::move(file));
  }
  return bmp(w, h, [&](int px, int y, uint8_t* o) {
      uint8_t c[4] = {};
      if (base_comps) {
        const uint32_t index = std::min<uint32_t>(sample(size_t(y), size_t(px)), uint32_t(hival));
        for (int k = 0; k < base_comps; ++k) {
          const size_t at = size_t(index) * size_t(base_comps) + size_t(k);
          c[k] = at < lookup.size() ? uint8_t(lookup[at]) : 0;
        }
      } else {
        for (int k = 0; k < comps; ++k) c[k] = level[sample(size_t(y), size_t(px) * size_t(comps) + size_t(k))];
      }
      const int n = base_comps ? base_comps : comps;
      if (n == 1) {
        o[0] = o[1] = o[2] = c[0];
      } else if (n == 3) {
        o[0] = c[0];
        o[1] = c[1];
        o[2] = c[2];
      } else {
        for (int k = 0; k < 3; ++k) o[k] = uint8_t(255 - std::min(255, int(c[k]) + int(c[3])));
      }
  });
}

}  // namespace flyx::document::pdf
