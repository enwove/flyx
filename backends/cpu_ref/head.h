// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The output head: logits, penalties, the token chosen, log-probabilities.
#pragma once

#include <cstdint>
#include <vector>

#include "backends/cpu_ref/model.h"
#include "backends/cpu_ref/sequence.h"
#include "flyx/backend_abi.h"

namespace flyx::backends::cpu_ref {

inline bool penalized(const flyx_gen_params& g) { return g.presence_penalty != 0.f || g.frequency_penalty != 0.f; }

// A token the reply now has (accept, the first token of a reply).
void count_token(RefSeq* s, int32_t t);

// The head's logit scale (ABI 133; 0: 1), then its softcap (ABI 45), in place.
void scale_and_cap(const flyx_head_block& B, double* logits, int V);

// Keep only recent seq_nos in ring_logprobs so long-lived sessions never accumulate unbounded memory.
void record_ring_logprobs(RefSeq* s, uint64_t seq_no, std::vector<flyx_token_logprob> lps);

// Evaluate a single post-norm pre-head hidden vector through the output head and sampler.
int32_t head_sample_one(RefSeq* s, const flyx_head_block& B, const double* hn, int dst_row, int64_t sample_pos);

// round: rows after the first read drafts, which count as the reply for the rows after them.
void head_rows(RefSeq* s, const flyx_head_block& B, int r0, int r1, bool round);

}  // namespace flyx::backends::cpu_ref
