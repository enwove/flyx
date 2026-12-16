// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Router tensor fingerprinting and default-score table lookup shared by MoE architectures with shipped expert priors
// (bench/expert_profiles/generate.py).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <span>
#include <string_view>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx::models::common {

inline constexpr uint64_t kExpertRouterFingerprintSeed = 14695981039346656037ull;

// FNV-1a over 8-byte words, the tail's bytes zero-padded (matches bench/expert_profiles/generate.py).
inline uint64_t fingerprint_bytes(uint64_t h, const void* data, size_t bytes) {
  const auto* p = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < bytes; i += 8) {
    uint64_t word = 0;
    std::memcpy(&word, p + i, std::min<size_t>(8, bytes - i));
    h = (h ^ word) * 1099511628211ull;
  }
  return h;
}

inline uint64_t fingerprint_tensor_whole(uint64_t h, const flyx_tensor_view* v) {
  if (!v) return h;
  const int64_t meta[6] = {v->dtype, v->ndim, v->shape[0], v->shape[1], v->shape[2], int64_t(v->nbytes)};
  h = fingerprint_bytes(h, meta, sizeof(meta));
  if (!v->data) return h;
  return fingerprint_bytes(h, v->data, v->nbytes);
}

inline uint64_t fingerprint_expert_router(const flyx_tensor_view* router, const flyx_tensor_view* bias) {
  return fingerprint_tensor_whole(fingerprint_tensor_whole(kExpertRouterFingerprintSeed, router), bias);
}

// One layer's bundled routing count prior: router fingerprint plus Base64-encoded unsigned LEB128 uint16_t counts
// (lossless; emitted by bench/expert_profiles/generate.py).
struct PackedPriorRow {
  uint64_t router;
  const char* scores_b64;
};

struct PackedPriorCache {
  std::once_flag once;
  std::vector<uint16_t> decoded;
};

inline void decode_packed_prior_row(std::string_view b64, uint16_t* dst, size_t n_experts) {
  constexpr std::array<int8_t, 256> kLut = []() {
    std::array<int8_t, 256> t{};
    t.fill(-1);
    for (int i = 0; i < 26; ++i) t[size_t('A' + i)] = int8_t(i);
    for (int i = 0; i < 26; ++i) t[size_t('a' + i)] = int8_t(26 + i);
    for (int i = 0; i < 10; ++i) t[size_t('0' + i)] = int8_t(52 + i);
    t[size_t('+')] = 62;
    t[size_t('/')] = 63;
    return t;
  }();
  std::vector<uint8_t> raw;
  raw.reserve((b64.size() / 4) * 3);
  uint32_t acc = 0;
  int bits = 0;
  for (unsigned char ch : b64) {
    if (ch == '=') break;
    const int8_t v = kLut[ch];
    if (v < 0) continue;
    acc = (acc << 6) | uint32_t(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      raw.push_back(uint8_t((acc >> bits) & 0xFFu));
    }
  }
  size_t pos = 0;
  for (size_t i = 0; i < n_experts; ++i) {
    uint32_t val = 0;
    unsigned shift = 0;
    while (pos < raw.size()) {
      const uint8_t b = raw[pos++];
      val |= uint32_t(b & 0x7Fu) << shift;
      if ((b & 0x80u) == 0) break;
      shift += 7;
    }
    dst[i] = static_cast<uint16_t>(val);
  }
}

template <size_t N>
std::span<const uint16_t> lookup_default_scores(const PackedPriorRow (&rows)[N], size_t row_experts,
                                                PackedPriorCache* cache, uint64_t router, size_t experts) {
  if (experts != row_experts) return {};
  size_t match = N;
  for (size_t i = 0; i < N; ++i) {
    if (rows[i].router == router) {
      match = i;
      break;
    }
  }
  if (match == N) return {};
  std::call_once(cache->once, [&]() {
    cache->decoded.resize(N * row_experts);
    for (size_t i = 0; i < N; ++i)
      decode_packed_prior_row(rows[i].scores_b64, cache->decoded.data() + i * row_experts, row_experts);
  });
  return std::span<const uint16_t>(cache->decoded.data() + match * row_experts, row_experts);
}

}  // namespace flyx::models::common
