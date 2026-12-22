// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The PLE n-gram hash over a pass's tokens on the host, bit for bit the CUDA kernel's (hash_rows in
// backends/cuda/kernels/ple.cu) and ple_indices' (ops/ple/ref.h): the table rows a pass will read, known before it
// runs, so that a backend can fetch them from disk ahead of the pass.
#pragma once

#include <cstdint>

#include "flyx/backend_types.h"

namespace flyx::ops::ple {

// The (ngram - 1) * heads_per_order table rows of row r of a pass of n tokens starting at position pos0, into out_ids
// (order-major, as the kernel writes them).  An ancestor before the pass (at < 0) is prev_tokens[n_prev + at], the
// tokens just before the pass in order (prev_tokens[n_prev - 1] at pos0 - 1); one before position 0, or before what
// prev_tokens holds, reads as PLE EOS, as does every ancestor older than a PLE EOS.  With fewer prev_tokens than the
// order needs, a row near the pass's start hashes as though the sequence began there: a prediction, not the pass's
// rows, where the sequence holds older tokens.
inline void hash_row(const flyx_ple_block& b, const uint64_t* multipliers, const uint64_t* offsets,
                     const uint64_t* moduli, int32_t pos0, const int32_t* tokens, int32_t r,
                     const int32_t* prev_tokens, int32_t n_prev, int32_t* out_ids) noexcept {
  const int32_t heads = (b.ngram - 1) * b.heads_per_order;
  for (int32_t head = 0; head < heads; ++head) {
    // uint64_t of the int32_t token sign-extends, as the kernel's uint64_t(int) does.
    uint64_t hash = uint64_t(tokens[r]) * multipliers[0];
    bool ended = false;
    for (int32_t i = 1; i <= head / b.heads_per_order + 1; ++i) {
      const int32_t at = r - i;
      int32_t id = b.eos;
      if (!ended && int64_t(pos0) + at >= 0) {
        if (at >= 0)
          id = tokens[at];
        else if (prev_tokens && n_prev + at >= 0)
          id = prev_tokens[n_prev + at];
      }
      ended = ended || id == b.eos;
      hash ^= uint64_t(id) * multipliers[i];
    }
    out_ids[head] = int32_t(offsets[head] + hash % moduli[head]);
  }
}

// hash_row for every row of the pass: out_ids[r * heads + head].
inline void hash_pass(const flyx_ple_block& b, const uint64_t* multipliers, const uint64_t* offsets,
                      const uint64_t* moduli, int32_t pos0, const int32_t* tokens, int32_t n_tokens,
                      const int32_t* prev_tokens, int32_t n_prev, int32_t* out_ids) noexcept {
  const int64_t heads = int64_t(b.ngram - 1) * b.heads_per_order;
  for (int32_t r = 0; r < n_tokens; ++r)
    hash_row(b, multipliers, offsets, moduli, pos0, tokens, r, prev_tokens, n_prev, out_ids + r * heads);
}

}  // namespace flyx::ops::ple
