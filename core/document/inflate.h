// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// DEFLATE (RFC 1951) and zlib (RFC 1950) streams inflated in memory, never past a limit the caller gives: what
// ZIP archives (Office documents) and PDF streams are compressed with.  A stream that would expand past the limit
// stops there and says so, so a small input that claims to expand without bound (a "zip bomb") costs at most the
// limit; a damaged or cut-off stream gives what it held before the damage (PDF readers keep that much).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace flyx::document {

enum class Inflated {
  kOk,         // the whole stream
  kLimit,      // it holds more than `limit` bytes: *out has the first `limit` of them
  kCorrupt,    // invalid data: *out has what came before it
  kTruncated,  // the input ended inside the stream: *out has what it held
};

// Appends the bytes of in[0, n) (zlib: a zlib stream, its header checked; else raw DEFLATE) to *out, at most `limit`
// of them.  The zlib trailer (Adler-32) is not checked: PDF writers get it wrong, and a ZIP member has a CRC-32.
Inflated inflate(const uint8_t* in, size_t n, bool zlib, size_t limit, std::vector<uint8_t>* out);

// CRC-32 (ISO 3309, the polynomial ZIP checks its members with).
uint32_t crc32(const uint8_t* p, size_t n);

}  // namespace flyx::document
