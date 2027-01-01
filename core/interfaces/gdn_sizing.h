// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Gated delta prefill geometry, shared by the kernels and the carve of the scratch they run in.
#pragma once

#include <algorithm>
#include <cstdint>

namespace flyx::interfaces::op_sizing {

constexpr int kGdnChunkSize = 32;

namespace detail {
// T and A stored as bf16 plus fp32 gam and beta, including a possible partial first chunk.
inline uint64_t gdn_chunk_floats(uint64_t rg, int nv) {
  const uint64_t max_chunks = (rg + 2ull * kGdnChunkSize - 2ull) / uint64_t(kGdnChunkSize);
  return max_chunks * uint64_t(nv) * (uint64_t(kGdnChunkSize) * kGdnChunkSize + 2ull * kGdnChunkSize);
}
}  // namespace detail

// Float offsets in a fused gated delta product's prefill set. Only the keys, values and betas need a row
// per update. Queries and keys are already bf16 at the handoff to the scan. Keep both planes 16-byte aligned.
struct GdpPackedLayout {
  uint64_t v, q, k, beta, g, floats;
};

inline GdpPackedLayout gdp_packed_layout(uint64_t tokens, int nk, int nv, int dk, int dv, int updates) {
  const uint64_t rows = tokens * uint64_t(updates), kd = uint64_t(nk) * uint64_t(dk);
  const auto bf16_span = [](uint64_t count) { return (count + 7) / 8 * 4; };
  GdpPackedLayout p;
  p.v = detail::gdn_chunk_floats(rows, nv);
  p.q = (p.v + rows * uint64_t(nv) * uint64_t(dv) + 3) / 4 * 4;
  p.k = p.q + bf16_span(tokens * kd);
  p.beta = p.k + bf16_span(rows * kd);
  p.g = p.beta + rows * uint64_t(nv);
  p.floats = p.g + tokens * uint64_t(nv);
  return p;
}

}  // namespace flyx::interfaces::op_sizing
