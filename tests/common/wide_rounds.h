// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Wide lookup rounds (the backend option wide=1: up to FLYX_MAX_WIDE_ROWS rows) held to plain decoding's tokens: the
// walk golden_test.cpp, gguf_test.cpp and expert_cache_test.cpp take them on (wide_lookup_walk).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/exec/engine.h"
#include "core/session/session.h"
#include "flyx/backend_abi.h"
#include "tests/common/shared_rounds.h"

namespace flyx::test {

// The lookup plans of an engine with wide rows (wide=1) whose rounds take more drafts than a round of FLYX_MAX_ROWS
// rows holds: rounds of 31, 47 and 63 given drafts.
inline std::vector<size_t> wide_lookup_plans(const Engine& wide) {
  std::vector<size_t> ks;
  for (size_t k = 0; k < wide.lookup_widths().size(); ++k)
    if (wide.lookup_widths()[k] > FLYX_MAX_ROWS - 1) ks.push_back(k);
  return ks;
}

// What a walk of wide lookup rounds found (wide_lookup_walk): every token of its rounds plain decoding's (same), every
// launch and read done (launched); its rounds, the most drafts a round accepted (longest), the rounds a wrong draft
// cut (cut), and how far into plain decoding's tokens its rounds went (at).
struct WideWalk {
  bool same = true, launched = true;
  int rounds = 0, longest = 0, cut = 0;
  size_t at = 1;
};

// Wide lookup rounds on s, a session of `wide` at the end of `prompt` with ref[0] its next input (ref: plain
// decoding's tokens after the prompt): round after round the plans of 31, 47 and 63 drafts in turn, each given plain
// decoding's own continuation, so that every row is accepted, and every fourth round one draft wrong past the first
// 16 rows, so that the round is cut there.  It goes on while the tokens are plain decoding's and ref holds a round.
// Each round goes out under the session's decode home.
inline WideWalk wide_lookup_walk(Engine& wide, Session& s, const std::vector<int32_t>& prompt,
                                 const std::vector<int32_t>& ref) {
  const std::vector<size_t> ks = wide_lookup_plans(wide);
  WideWalk walk;
  if (ks.empty()) return walk;
  for (int i = 0; walk.same; ++i) {
    const size_t k = ks[size_t(i) % ks.size()];
    const int w = wide.lookup_widths()[k];
    if (walk.at + size_t(w) + 1 > ref.size()) break;
    std::vector<int32_t> d(ref.begin() + std::ptrdiff_t(walk.at), ref.begin() + std::ptrdiff_t(walk.at) + w);
    const bool wrong = i % 4 == 3;  // one draft wrong past the first 16 rows (after a whole round of each width)
    if (wrong) {
      const size_t j = size_t(FLYX_MAX_ROWS + (i * 7) % (w - FLYX_MAX_ROWS));
      d[j] = d[j] == 1 ? 2 : 1;
    }
    flyx_gen_params g{};
    g.top_p = 1.f;
    g.drafts = d.data();
    g.n_drafts = w;
    g.drafts_at = static_cast<int32_t>(prompt.size() + walk.at);
    flyx_round_result r{};
    const DecodeHome home(&wide, s, "a wide lookup round");
    if (wide.api()->launch(wide.lookup_plan(k), s.seq(), &g) != 0 || wide.api()->read(s.seq(), &r) != 0) {
      walk.launched = false;
      break;
    }
    for (int t = 0; t < r.n_tokens && walk.same; ++t)
      walk.same = walk.at + size_t(t) < ref.size() && r.tokens[t] == ref[walk.at + size_t(t)];
    if (wrong) walk.cut += r.n_accepted < w;
    walk.longest = std::max(walk.longest, r.n_accepted);
    walk.at += size_t(r.n_tokens);
    ++walk.rounds;
  }
  return walk;
}

}  // namespace flyx::test

using flyx::test::WideWalk;
using flyx::test::wide_lookup_plans;
using flyx::test::wide_lookup_walk;
