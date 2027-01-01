// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "backends/cpu_ref/drafters.h"
#include "backends/cpu_ref/head.h"
#include "backends/cpu_ref/sequence.h"
#include "flyx/backend_abi.h"
#include "ops/ops.h"

namespace flyx::backends::cpu_ref {
using namespace ops;

int32_t forced_draft(const RefSeq* s, int pos) {
  if (s->gen.drafts && s->gen.n_drafts > 0) {
    const int k = pos - s->gen.drafts_at;
    return k >= 0 && k < s->gen.n_drafts ? s->gen.drafts[k] : 0;
  }
  return pos < static_cast<int>(s->oracle.size()) ? s->oracle[pos] : 0;
}

int32_t choose_draft(const RefSeq* s, const int32_t* ids, const float* score, int n, int step, int vocab) {
  const int64_t pos = int64_t(s->position) + 1 + step;
  if (forced_drafts(s)) return forced_draft(s, int(pos));
  const int k = std::min(ops::kMtpCands, n);
  std::vector<int> order(static_cast<size_t>(n));
  for (int c = 0; c < n; ++c) order[size_t(c)] = c;
  // a NaN score below every other (draft_choice skips it), so the order stays a strict weak one
  auto key = [&](int c) { return score[c] != score[c] ? -INFINITY : score[c]; };
  std::partial_sort(order.begin(), order.begin() + k, order.end(),
                    [&](int a, int b) { return key(a) != key(b) ? key(a) > key(b) : ids[a] < ids[b]; });
  int32_t cand[ops::kMtpCands];
  int count[ops::kMtpCands];
  float val[ops::kMtpCands];
  const bool pen = penalized(s->gen);
  for (int c = 0; c < k; ++c) {
    cand[c] = ids[order[size_t(c)]];
    val[c] = score[order[size_t(c)]];
    count[c] = pen && !s->counts.empty() ? s->counts[size_t(cand[c])] : 0;
    for (int j = 0; pen && j < step; ++j) count[c] += s->drafts[size_t(j)] == cand[c];
  }
  const flyx_gen_params& g = s->gen;
  return ops::draft_choice(cand, val, pen ? count : nullptr, k, vocab, g.temperature, g.top_p, g.top_k,
                                 g.presence_penalty, g.frequency_penalty, g.seed, pos);
}

void draft(RefSeq* s, const flyx_block& b, int width) {
  switch (b.kind) {
    case FLYX_BLOCK_MTP: return mtp_draft(s, b.mtp, width);
    case FLYX_BLOCK_EAGLE4: return eagle4_draft(s, b.eagle4, width);
    case FLYX_BLOCK_KV_SHARED_MTP: return kv_shared_mtp_draft(s, b.kv_shared_mtp, width);
    case FLYX_BLOCK_DSPARK: return dspark_draft(s, b.dspark, width);
    case FLYX_BLOCK_DSPINE: return dspine_draft(s, b.dspine, width);
    default: return dflash2_draft(s, b.dflash2, width);
  }
}

void draft_context(RefSeq* s, const flyx_block& b, int rows) {
  switch (b.kind) {
    case FLYX_BLOCK_MTP: return mtp_context(s, b.mtp, rows);
    case FLYX_BLOCK_EAGLE4: return eagle4_context(s, b.eagle4, rows);
    case FLYX_BLOCK_KV_SHARED_MTP: return kv_shared_mtp_context(s, b.kv_shared_mtp, rows);
    case FLYX_BLOCK_DSPARK: return dspark_context(s, b.dspark, rows);
    case FLYX_BLOCK_DSPINE: return dspine_context(s, b.dspine, rows);
    default: return dflash2_context(s, b.dflash2, rows);
  }
}

}  // namespace flyx::backends::cpu_ref
