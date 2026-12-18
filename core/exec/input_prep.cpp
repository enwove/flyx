// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/input_prep.h"

#include <algorithm>

namespace flyx::input_prep {

int lookahead_rows(const PassWindow& w) {
  if (w.pos < 0 || w.pos >= w.n) return 0;
  const int align = std::max(w.align, 1);
  int cap = kEarlyPrefetchCap;
  if (w.explicit_chunk > 0) cap = std::min(cap, std::max(align, w.explicit_chunk / align * align));
  if (!w.unified && w.active_chunk > 0) cap = std::min(cap, w.active_chunk);
  // Automatic passes in the unified loop: across passes and cuts, so that reads keep streaming through the passes'
  // boundaries instead of starting again at each.
  if (w.unified && w.explicit_chunk <= 0) return std::min(w.n - w.pos, cap);
  if (w.unified && w.planned_next_rows > 0) return std::min(w.planned_next_rows, cap);
  // With an alignment above 1 a pass may cross the next cut (keeping its snapshot inside the pass) but never a second;
  // with none it crosses no cut.
  const size_t stop_cut = w.align > 1 ? w.cut + 1 : w.cut;
  const int end = stop_cut < w.cuts.size() && w.cuts[stop_cut] > w.pos && w.cuts[stop_cut] < w.n ? w.cuts[stop_cut]
                                                                                                  : w.n;
  return std::max(0, std::min(end - w.pos, cap));
}

void prefetch_vision(const flyx_backend_api* api, const flyx_bmodel* m) {
  if (!api || !api->prefetch_inputs || !m) return;
  flyx_prefetch_req req{};
  req.flags = FLYX_PREFETCH_VISION;
  api->prefetch_inputs(m, &req);
}

void prefetch_prompt_tables(const flyx_backend_api* api, const flyx_bmodel* m, flyx_seq* seq,
                            std::span<const int32_t> prompt, int pos, int rows) {
  if (!api || !api->prefetch_inputs || !m || !seq || pos < 0 || rows <= 0 || size_t(pos) >= prompt.size()) return;
  rows = int(std::min<size_t>(size_t(rows), prompt.size() - size_t(pos)));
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
