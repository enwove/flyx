// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "backends/cpu_ref/head.h"
#include "backends/cpu_ref/parts.h"
#include "backends/cpu_ref/sequence.h"
#include "flyx/backend_abi.h"
#include "ops/ops.h"

namespace flyx::backends::cpu_ref {
using namespace ops;

void count_token(RefSeq* s, int32_t t) {
  if (!penalized(s->gen)) return;
  if (s->counts.empty()) s->counts.assign(size_t(s->m->vocab), 0);
  ++s->counts[size_t(t)];
}

void scale_and_cap(const flyx_head_block& B, double* logits, int V) {
  const double scale = B.logit_scale > 0.f ? double(B.logit_scale) : 1.0;
  for (int v = 0; v < V; ++v) {
    logits[v] *= scale;
    if (B.softcap > 0.f) logits[v] = softcap(logits[v], double(B.softcap));
  }
}

void record_ring_logprobs(RefSeq* s, uint64_t seq_no, std::vector<flyx_token_logprob> lps) {
  s->ring_logprobs[seq_no] = std::move(lps);
  constexpr uint64_t kKeep = 16;
  if (s->ring_logprobs.size() > kKeep) {
    for (auto it = s->ring_logprobs.begin(); it != s->ring_logprobs.end();) {
      if (it->first + kKeep <= seq_no) it = s->ring_logprobs.erase(it);
      else ++it;
    }
  }
}

int32_t head_sample_one(RefSeq* s, const flyx_head_block& B, const double* hn, int dst_row, int64_t sample_pos) {
  const int H = B.hidden, V = B.vocab_out > 0 ? B.vocab_out : B.vocab;
  Vec logits(V);
  lin(s->m, B.w, hn, 1, H, V, logits.data(), 1);
  lora(s->m, B.lora, hn, 1, H, V, logits.data());  // the head's adapter (ABI 92), before the softcap
  scale_and_cap(B, logits.data(), V);
  if (s->head_logits.size() < size_t(dst_row + 1) * V) s->head_logits.resize(size_t(dst_row + 1) * V);
  std::copy(logits.begin(), logits.end(), s->head_logits.begin() + ptrdiff_t(dst_row) * V);
  const double* eval = logits.data();
  Vec pen_logits;
  if (penalized(s->gen)) {
    pen_logits = logits;
    const int n_cnt = std::min(V, int(s->counts.size()));
    for (int v = 0; v < n_cnt; ++v)
      if (s->counts[size_t(v)] > 0)
        pen_logits[size_t(v)] -=
            penalty(double(s->gen.presence_penalty), double(s->gen.frequency_penalty), s->counts[size_t(v)]);
    eval = pen_logits.data();
  }
  const int32_t chosen = sample_token(eval, V, s->gen, sample_pos, s->gen.mask, nullptr);
  if (s->gen.want_logprobs) {
    if (s->row_logprobs.size() <= size_t(dst_row)) s->row_logprobs.resize(size_t(dst_row + 1));
    logprobs_ref(eval, V, chosen, s->gen.top_logprobs, &s->row_logprobs[size_t(dst_row)]);
  }
  return chosen;
}

void head_rows(RefSeq* s, const flyx_head_block& B, int r0, int r1, bool round) {
  const int H = B.hidden, V = B.vocab_out > 0 ? B.vocab_out : B.vocab;
  Vec hn(H), logits(V), pen_logits;
  std::vector<int> counts;
  if (penalized(s->gen)) {
    counts = s->counts;
    counts.resize(size_t(V), 0);
    pen_logits.resize(size_t(V));
  }
  if (s->gen.want_logprobs && int(s->row_logprobs.size()) < r1) s->row_logprobs.resize(size_t(r1));
  for (int r = r0; r < r1; ++r) {
    norm(s->m, B.norm, &s->x[size_t(r) * H], H, hn.data());
    lin(s->m, B.w, hn.data(), 1, H, V, logits.data(), r1 - r0);
    lora(s->m, B.lora, hn.data(), 1, H, V, logits.data());
    scale_and_cap(B, logits.data(), V);
    if (s->head_logits.size() < size_t(r + 1) * V) s->head_logits.resize(size_t(r + 1) * V);
    std::copy(logits.begin(), logits.end(), s->head_logits.begin() + ptrdiff_t(r) * V);
    if (round && r > 0 && !counts.empty()) ++counts[size_t(s->drafts[size_t(r) - 1])];
    const double* eval = logits.data();
    if (!counts.empty()) {
      pen_logits = logits;
      for (int v = 0; v < V; ++v)
        if (counts[size_t(v)] > 0)
          pen_logits[size_t(v)] -=
              penalty(double(s->gen.presence_penalty), double(s->gen.frequency_penalty), counts[size_t(v)]);
      eval = pen_logits.data();
    }
    // The first row the head chooses is the token this call emits first: the mask applies there only.
    s->choice[r] =
        sample_token(eval, V, s->gen, int64_t(s->start) + r + 1, r == r0 ? s->gen.mask : nullptr, nullptr);
    if (s->gen.want_logprobs)
      logprobs_ref(eval, V, s->choice[r], s->gen.top_logprobs, &s->row_logprobs[size_t(r)]);
  }
}

}  // namespace flyx::backends::cpu_ref
