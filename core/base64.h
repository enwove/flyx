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

inline bool decode_base64(std::string_view in, std::vector<uint8_t>* out, std::string* err,
                          const Base64Options& opt = {}) {
  auto fail = [&](const char* msg) {
    if (err) *err = msg;
    return false;
  };
  auto val = [](unsigned char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
  };
  out->clear();
  out->reserve(std::min<size_t>((in.size() / 4) * 3 + 3, opt.max_bytes + 1));
  uint32_t buf = 0;
  int bits = 0, pad = 0;
  size_t data_chars = 0;
  for (const unsigned char c : in) {
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
    if (c == '=') {
      if (++pad > 2) return fail("invalid base64 padding");
      continue;
    }
    if (pad > 0) return fail("invalid base64 data: characters after padding");
    const int v = val(c);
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
