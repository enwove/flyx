// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/vision/image.h"

#include <algorithm>
#include <cctype>
#include <cstring>

#include "core/base64.h"
#include "core/hub/sha256.h"
#include "core/interfaces/options.h"
#include "core/os/os.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STBI_FAILURE_USERMSG
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4244 4456 4457)
#endif
#include "stb/stb_image.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace flyx::vision {
namespace {

bool iequals_prefix(std::string_view s, std::string_view pfx) {
  if (s.size() < pfx.size()) return false;
  for (size_t i = 0; i < pfx.size(); ++i)
    if (std::tolower(static_cast<unsigned char>(s[i])) != std::tolower(static_cast<unsigned char>(pfx[i])))
      return false;
  return true;
}

bool iequals(std::string_view a, std::string_view b) {
  return a.size() == b.size() && iequals_prefix(a, b);
}

std::string mime_from_path(const std::string& path) {
  const size_t dot = path.rfind('.');
  if (dot == std::string::npos) return "image/octet-stream";
  std::string ext = path.substr(dot + 1);
  for (char& c : ext) c = char(std::tolower(static_cast<unsigned char>(c)));
  if (ext == "jpg" || ext == "jpeg") return "image/jpeg";
  if (ext == "png") return "image/png";
  if (ext == "bmp") return "image/bmp";
  if (ext == "gif") return "image/gif";
  if (ext == "tga") return "image/tga";
  return "image/" + ext;
}

}  // namespace

std::array<uint8_t, 32> sha256_bytes(const void* data, size_t n) {
  hub::Sha256 h;
  h.update(data, n);
  return h.digest();
}

bool decode_base64(std::string_view in, std::vector<uint8_t>* out, std::string* err) {
  return flyx::decode_base64(
      in, out, err,
      {kMaxRawImageBytes, "image exceeds maximum allowed size (32 MiB)", /*strict=*/true, /*allow_empty=*/false,
       "empty base64 image data"});
}

bool decode_image_bytes(const uint8_t* data, size_t n, interfaces::RgbImage* out, std::string* err,
                        interfaces::AlphaBackground bg) {
  if (!data || n == 0) {
    if (err) *err = "empty image data";
    return false;
  }
  if (n > kMaxRawImageBytes || n > size_t(INT32_MAX)) {
    if (err) *err = "image exceeds maximum allowed size (32 MiB)";
    return false;
  }
  int w = 0, h = 0, comp = 0;
  if (!stbi_info_from_memory(data, int(n), &w, &h, &comp)) {
    if (err) *err = std::string("failed to decode image: ") + (stbi_failure_reason() ? stbi_failure_reason() : "unsupported format");
    return false;
  }
  if (w <= 0 || h <= 0 || w > kMaxImageDim || h > kMaxImageDim ||
      size_t(w) * size_t(h) * 3 > kMaxDecodedBytes) {
    if (err) *err = "image dimensions too large (" + std::to_string(w) + "x" + std::to_string(h) + ")";
    return false;
  }
  if (comp == 2 || comp == 4) {
    int dw = 0, dh = 0, dcomp = 0;
    unsigned char* rgba = stbi_load_from_memory(data, int(n), &dw, &dh, &dcomp, 4);
    if (!rgba) {
      if (err) *err = std::string("failed to decode image: ") + (stbi_failure_reason() ? stbi_failure_reason() : "corrupt image");
      return false;
    }
    const size_t npx = size_t(dw) * size_t(dh);
    out->width = dw;
    out->height = dh;
    out->rgb.resize(npx * 3);
    // Exact (v + 127) / 255 for all v in [0, 255 * 255].
    auto div255_round = [](uint32_t v) -> uint8_t {
      const uint32_t t = v + 127u;
      return uint8_t((t + 1u + (t >> 8)) >> 8);
    };
    auto blend_px = [&](const unsigned char* src, uint8_t* dst, uint32_t bg_val) {
      const uint32_t alpha = src[3];
      if (alpha == 255u) {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
      } else if (alpha == 0u) {
        dst[0] = dst[1] = dst[2] = uint8_t(bg_val);
      } else {
        const uint32_t bg_term = bg_val * (255u - alpha);
        dst[0] = div255_round(src[0] * alpha + bg_term);
        dst[1] = div255_round(src[1] * alpha + bg_term);
        dst[2] = div255_round(src[2] * alpha + bg_term);
      }
    };
    uint8_t* dst_base = out->rgb.data();
    if (bg.tile_size <= 0) {
      const uint32_t bg_val = bg.even;
      for (size_t i = 0; i < npx; ++i) blend_px(rgba + 4 * i, dst_base + 3 * i, bg_val);
    } else {
      const int tile = bg.tile_size;
      for (int y = 0; y < dh; ++y) {
        bool odd = ((y / tile) & 1) != 0;
        const unsigned char* src = rgba + size_t(y) * size_t(dw) * 4;
        uint8_t* dst = dst_base + size_t(y) * size_t(dw) * 3;
        for (int x = 0; x < dw;) {
          const int span = std::min(tile, dw - x);
          const uint32_t bg_val = odd ? bg.odd : bg.even;
          for (int k = 0; k < span; ++k) blend_px(src + 4 * k, dst + 3 * k, bg_val);
          src += size_t(span) * 4;
          dst += size_t(span) * 3;
          x += span;
          odd = !odd;
        }
      }
    }
    stbi_image_free(rgba);
    return true;
  }
  unsigned char* rgb = stbi_load_from_memory(data, int(n), &w, &h, &comp, 3);
  if (!rgb) {
    if (err) *err = std::string("failed to decode image: ") + (stbi_failure_reason() ? stbi_failure_reason() : "corrupt image");
    return false;
  }
  out->width = w;
  out->height = h;
  out->rgb.assign(rgb, rgb + size_t(w) * size_t(h) * 3);
  stbi_image_free(rgb);
  return true;
}

bool image_size(const uint8_t* data, size_t n, int* width, int* height, std::string* err) {
  int comp = 0;
  if (!data || n == 0 || n > size_t(INT32_MAX) || !stbi_info_from_memory(data, int(n), width, height, &comp)) {
    if (err) *err = std::string("failed to read the image's header: ") +
                    (stbi_failure_reason() ? stbi_failure_reason() : "unsupported format");
    return false;
  }
  return true;
}

bool make_image_from_bytes(std::vector<uint8_t> bytes, std::string mime, std::string detail,
                           interfaces::ImageInput* out, std::string* err) {
  if (bytes.empty()) {
    if (err) *err = "empty image data";
    return false;
  }
  if (bytes.size() > kMaxRawImageBytes) {
    if (err) *err = "image exceeds maximum allowed size (32 MiB)";
    return false;
  }
  std::string norm_detail;
  if (!interfaces::normalize_image_detail(detail, &norm_detail, err)) return false;
  out->sha256 = sha256_bytes(bytes.data(), bytes.size());
  out->bytes = std::move(bytes);
  out->mime = std::move(mime);
  out->detail = std::move(norm_detail);
  return true;
}

bool parse_image_data_uri(std::string_view uri, interfaces::ImageInput* out, std::string* err) {
  if (iequals_prefix(uri, "http://") || iequals_prefix(uri, "https://")) {
    if (err) *err = "remote image URLs are not fetched; send a base64 data:image/... URI";
    return false;
  }
  if (!iequals_prefix(uri, "data:")) {
    if (err) *err = "image url must be a data:image/...;base64,... URI";
    return false;
  }
  const size_t comma = uri.find(',');
  if (comma == std::string_view::npos) {
    if (err) *err = "malformed data URI: missing comma";
    return false;
  }
  const std::string_view meta = uri.substr(5, comma - 5);
  const std::string_view payload = uri.substr(comma + 1);
  const size_t last_semi = meta.rfind(';');
  if (last_semi == std::string_view::npos || !iequals(meta.substr(last_semi + 1), "base64")) {
    if (err) *err = "data URI must be base64-encoded (data:image/...;base64,...)";
    return false;
  }
  const size_t first_semi = meta.find(';');
  std::string mime(meta.substr(0, first_semi));
  if (!iequals_prefix(mime, "image/")) {
    if (err) *err = "data URI media type must be image/* (got '" + mime + "')";
    return false;
  }
  std::vector<uint8_t> bytes;
  if (!decode_base64(payload, &bytes, err)) return false;
  return make_image_from_bytes(std::move(bytes), std::move(mime), "", out, err);
}

bool load_image_file(const std::string& path, interfaces::ImageInput* out, std::string* err) {
  os::MappedFile mf;
  if (!mf.open(path, err)) return false;
  if (mf.size() == 0) {
    if (err) *err = "image file is empty: " + path;
    return false;
  }
  if (mf.size() > kMaxRawImageBytes) {
    if (err) *err = "image file exceeds maximum allowed size (32 MiB): " + path;
    return false;
  }
  std::vector<uint8_t> bytes(mf.data(), mf.data() + mf.size());
  return make_image_from_bytes(std::move(bytes), mime_from_path(path), "", out, err);
}

bool VisionCache::get(const VisionCacheKey& key, std::shared_ptr<const CachedVision>* out) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = index_.find(key);
  if (it == index_.end()) return false;
  lru_.splice(lru_.begin(), lru_, it->second);
  *out = it->second->val;
  return true;
}

void VisionCache::put(const VisionCacheKey& key, std::shared_ptr<const CachedVision> val) {
  if (!val) return;
  const size_t b = val->embeds.size() * sizeof(float) + val->tokens.size() * sizeof(int32_t);
  std::lock_guard<std::mutex> lock(mu_);
  auto it = index_.find(key);
  if (it != index_.end()) {
    cur_bytes_ -= it->second->bytes;
    it->second->val = std::move(val);
    it->second->bytes = b;
    cur_bytes_ += b;
    lru_.splice(lru_.begin(), lru_, it->second);
  } else {
    if (max_bytes_ > 0 && b > max_bytes_) return;
    lru_.push_front(Entry{key, std::move(val), b});
    index_[key] = lru_.begin();
    cur_bytes_ += b;
  }
  while (max_bytes_ > 0 && cur_bytes_ > max_bytes_ && lru_.size() > 1) {
    const Entry& back = lru_.back();
    cur_bytes_ -= back.bytes;
    index_.erase(back.key);
    lru_.pop_back();
  }
}

bool VisionCache::granted(const VisionCacheKey& key, VisionGrant* out) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = grant_index_.find(key);
  if (it == grant_index_.end()) return false;
  grant_lru_.splice(grant_lru_.begin(), grant_lru_, it->second);
  *out = it->second->grant;
  return true;
}

void VisionCache::grant(const VisionCacheKey& key, VisionGrant g) {
  const size_t b = sizeof(GrantEntry) + key.detail.size();
  std::lock_guard<std::mutex> lock(mu_);
  auto it = grant_index_.find(key);
  if (it != grant_index_.end()) {
    it->second->grant = g;
    grant_lru_.splice(grant_lru_.begin(), grant_lru_, it->second);
    return;
  }
  grant_lru_.push_front(GrantEntry{key, g, b});
  grant_index_[key] = grant_lru_.begin();
  grant_bytes_ += b;
  while (max_bytes_ > 0 && grant_bytes_ > max_bytes_ && grant_lru_.size() > 1) {
    grant_bytes_ -= grant_lru_.back().bytes;
    grant_index_.erase(grant_lru_.back().key);
    grant_lru_.pop_back();
  }
}

void VisionCache::clear() {
  std::lock_guard<std::mutex> lock(mu_);
  lru_.clear();
  index_.clear();
  cur_bytes_ = 0;
  grant_lru_.clear();
  grant_index_.clear();
  grant_bytes_ = 0;
}

void VisionCache::clear_embeddings() {
  std::lock_guard<std::mutex> lock(mu_);
  lru_.clear();
  index_.clear();
  cur_bytes_ = 0;
}

size_t VisionCache::grants() const {
  std::lock_guard<std::mutex> lock(mu_);
  return grant_lru_.size();
}

size_t VisionCache::bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return cur_bytes_;
}

}  // namespace flyx::vision
