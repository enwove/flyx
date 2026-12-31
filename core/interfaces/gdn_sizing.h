// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Gated delta prefill geometry shared by the workspace quote and the kernels.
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

// A pass's GDN scratch in slot a, at least two chunks of tokens. Multi-update blocks use the packed scan.
// The backend raises the floor where it needs the float32 token set or the unfused pass's full pseudo-rows.
inline uint64_t gdn_prefill_floats(int rows, int nk, int nv, int dk, int dv, int updates = 1) {
  if (rows <= 0 || nk <= 0 || nv <= 0 || dk <= 0 || dv <= 0) return 0;
  const uint64_t rg = uint64_t(std::max(rows, 2 * kGdnChunkSize));
  if (updates > 1) return gdp_packed_layout(rg, nk, nv, dk, dv, updates).floats;
  return detail::gdn_chunk_floats(rg, nv) + rg * (uint64_t(nv) * dv + 2ull * uint64_t(nk) * dk + 2ull * nv);
}

}  // namespace flyx::interfaces::op_sizing
