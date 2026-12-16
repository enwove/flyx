// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Router tensor fingerprinting and default-score table lookup shared by MoE architectures with shipped expert priors
// (bench/expert_profiles/generate.py).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <span>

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

template <typename Row, size_t N>
std::span<const uint16_t> lookup_default_scores(const Row (&rows)[N], uint64_t router, size_t experts) {
  for (const auto& row : rows)
    if (router == row.router && experts == std::size(row.scores)) return row.scores;
  return {};
}

}  // namespace flyx::models::common
