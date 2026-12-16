// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared base64 decoder used by core/document and core/vision.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace flyx {

struct Base64Options {
  size_t max_bytes = size_t(64) << 20;
  const char* too_large_msg = "base64 input exceeds maximum allowed size";
  bool strict = false;
  bool allow_empty = true;
  const char* empty_msg = "empty base64 data";
};

namespace detail {

// Lookup table for base64 decoding: 0..63 = valid 6-bit value, -1 = invalid, -2 = whitespace, -3 = '=' padding.
constexpr auto make_base64_lut() {
  struct Table {
    int8_t v[256];
  } t{};
  for (int i = 0; i < 256; ++i) t.v[i] = -1;
  for (int c = 'A'; c <= 'Z'; ++c) t.v[c] = int8_t(c - 'A');
  for (int c = 'a'; c <= 'z'; ++c) t.v[c] = int8_t(c - 'a' + 26);
  for (int c = '0'; c <= '9'; ++c) t.v[c] = int8_t(c - '0' + 52);
  t.v[static_cast<unsigned char>('+')] = 62;
  t.v[static_cast<unsigned char>('-')] = 62;
  t.v[static_cast<unsigned char>('/')] = 63;
  t.v[static_cast<unsigned char>('_')] = 63;
  t.v[static_cast<unsigned char>(' ')] = -2;
  t.v[static_cast<unsigned char>('\t')] = -2;
  t.v[static_cast<unsigned char>('\r')] = -2;
  t.v[static_cast<unsigned char>('\n')] = -2;
  t.v[static_cast<unsigned char>('=')] = -3;
  return t;
}

inline constexpr auto kBase64Lut = make_base64_lut();

}  // namespace detail

inline bool decode_base64(std::string_view in, std::vector<uint8_t>* out, std::string* err,
                          const Base64Options& opt = {}) {
  auto fail = [&](const char* msg) {
    if (err) *err = msg;
    return false;
  };
  const int8_t* lut = detail::kBase64Lut.v;
  const auto* p = reinterpret_cast<const unsigned char*>(in.data());
  const size_t n = in.size();
  out->clear();
  out->reserve(std::min<size_t>((n / 4) * 3 + 3, opt.max_bytes + 1));
  uint32_t buf = 0;
  int bits = 0, pad = 0;
  size_t data_chars = 0;
  uint8_t tmp[3072];
  size_t i = 0;
  while (i < n) {
    if (bits == 0 && pad == 0 && n - i >= 4 && opt.max_bytes >= out->size() + 3) {
      size_t quads = std::min<size_t>({(n - i) / 4, (opt.max_bytes - out->size()) / 3, sizeof(tmp) / 3});
      uint8_t* dst = tmp;
      const size_t start_i = i;
      while (quads > 0) {
        const int8_t d0 = lut[p[i]];
        const int8_t d1 = lut[p[i + 1]];
        const int8_t d2 = lut[p[i + 2]];
        const int8_t d3 = lut[p[i + 3]];
        if ((d0 | d1 | d2 | d3) < 0) break;
        const uint32_t v =
            (uint32_t(d0) << 18) | (uint32_t(d1) << 12) | (uint32_t(d2) << 6) | uint32_t(d3);
        dst[0] = uint8_t(v >> 16);
        dst[1] = uint8_t(v >> 8);
        dst[2] = uint8_t(v);
        dst += 3;
        i += 4;
        --quads;
      }
      if (dst != tmp) {
        data_chars += i - start_i;
        out->insert(out->end(), tmp, dst);
        if (i < n && lut[p[i]] >= 0 && opt.max_bytes >= out->size() + 3) continue;
        if (i >= n) break;
      }
    }
    const int8_t v = lut[p[i++]];
    if (v == -2) continue;
    if (v == -3) {
      if (++pad > 2) return fail("invalid base64 padding");
      continue;
    }
    if (pad > 0) return fail("invalid base64 data: characters after padding");
    if (v < 0) return fail("invalid base64 character");
    ++data_chars;
    buf = (buf << 6) | uint32_t(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out->push_back(uint8_t((buf >> bits) & 0xFFu));
      if (out->size() > opt.max_bytes) return fail(opt.too_large_msg);
    }
  }
  if (opt.strict) {
    if (bits == 6 || (pad > 0 && ((data_chars + size_t(pad)) % 4 != 0))) return fail("invalid base64 length or padding");
    if (bits > 0 && (buf & ((1u << bits) - 1u)) != 0) return fail("invalid base64 trailing bits");
  } else if (bits >= 6) {
    return fail("invalid base64 length");
  }
  if (!opt.allow_empty && out->empty()) return fail(opt.empty_msg);
  return true;
}

}  // namespace flyx
