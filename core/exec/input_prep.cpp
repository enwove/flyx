// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/input_prep.h"

#include <algorithm>

namespace flyx::input_prep {

void prefetch_vision(const flyx_backend_api* api, const flyx_bmodel* m) {
  if (!api || !api->prefetch_inputs || !m) return;
  flyx_prefetch_req req{};
  req.flags = FLYX_PREFETCH_VISION;
  api->prefetch_inputs(m, &req);
}

void prefetch_prompt_tables(const flyx_backend_api* api, const flyx_bmodel* m, flyx_seq* seq,
                            std::span<const int32_t> prompt, int pos, int chunk) {
  if (!api || !api->prefetch_inputs || !m || !seq || pos < 0 || size_t(pos) >= prompt.size()) return;
  const int most = chunk > 0 ? std::min(chunk, kEarlyPrefetchCap) : kEarlyPrefetchCap;
  const int rows = int(std::min<size_t>(size_t(most), prompt.size() - size_t(pos)));
  const int n_prev = std::min(pos, kMaxPrevTokens);
  flyx_prefetch_req req{};
  req.flags = FLYX_PREFETCH_PLE | FLYX_PREFETCH_EMBED;
  req.seq = seq;
  req.pos = pos;
  req.tokens = prompt.data() + pos;
  req.n = rows;
  req.prev_tokens = n_prev > 0 ? prompt.data() + pos - n_prev : nullptr;
  req.n_prev = n_prev;
  api->prefetch_inputs(m, &req);
}

}  // namespace flyx::input_prep
