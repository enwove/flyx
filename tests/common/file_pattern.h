// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Deterministic byte-pattern generator and binary file writer shared by file I/O unit tests.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>

namespace flyx::test {

inline std::vector<uint8_t> make_pattern(size_t n, uint32_t seed) {
  std::vector<uint8_t> buf(n);
  uint32_t x = seed;
  for (size_t i = 0; i < n; ++i) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    buf[i] = static_cast<uint8_t>((x ^ uint32_t(i * 31u)) & 0xFFu);
  }
  return buf;
}

inline void write_file(const std::filesystem::path& path, const std::vector<uint8_t>& data) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.exceptions(std::ios::badbit | std::ios::failbit);
  f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
}

}  // namespace flyx::test
