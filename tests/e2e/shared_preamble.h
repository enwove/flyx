// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A prompt that shares only its first tokens with the one before it in a session, as two chats share their template's
// preamble: whatever state it starts from (a rollback to where they part, a checkpoint, nothing), it gives a fresh
// session's tokens (numerics.md, K).
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/session/session.h"
#include "tests/common/check.h"
#include "tests/e2e/e2e_common.h"

namespace flyx::test {

// Whether a model's state is its K/V by position alone: its sequence goes back to any position its caches hold
// (flyx_backend_api::rewind).
inline bool by_position(const Engine& e) {
  const auto& d = e.model().desc();
  return std::all_of(d.states, d.states + d.n_states, [](const flyx_state& s) { return s.kind == FLYX_STATE_KV; });
}

struct Turn {
  std::vector<int32_t> tokens;
  int reused = 0;
  std::string how;
};
inline Turn turn(Session& s, const std::vector<int32_t>& prompt, int n, std::vector<int32_t> boundaries) {
  GenerateRequest rq;
  rq.prompt = prompt;
  rq.max_new_tokens = n;
  rq.ignore_eos = true;
  rq.checkpoints = std::move(boundaries);
  GenerateResult res;
  std::string err;
  Turn t;
  const TextSink collect = [&](std::string_view, const int32_t* ids, int count) {
    t.tokens.insert(t.tokens.end(), ids, ids + count);
    return true;
  };
  require(generate(s, rq, collect, &res, &err) == 0, "a prompt behind a shared preamble: " + err);
  t.reused = res.usage.reused_tokens;
  t.how = res.reuse;
  return t;
}

// On engine e, `seed`'s tokens over and over for the prompts.  Plain decoding by position (by_position) starts the
// second prompt where it parts from the first while the caches hold it; a drafter's own caches may reach less far
// back.  `ring` > 0: e keeps some of the K/V in a ring, which a reply of `ring` tokens goes round.
inline void shared_preamble(Engine& e, const std::vector<int32_t>& seed, int ring, const std::string& what) {
  constexpr int kShared = 40, kPrompt = 70, kReply = 16;
  const bool deep = by_position(e) && !e.options().speculative;
  // Where a rollback goes (Session::rewind_target): as far as a fresh prefill runs in passes longer than a round's rows
  // (FreshPasses::long_end; on a backend that keeps states inside its passes, any past a round's rows where the chunk
  // lets them be), so do the passes after it, and it goes back as far as that takes.  Where the last pass is a round's
  // rows, so was the last prompt's, and a rollback goes on inside it.
  const int chunk = e.prefill_chunk();
  const int fresh_last = chunk <= FLYX_MAX_ROWS ? -1
                         : e.api()->prefill_snapshot && Session::first_long_pass(kPrompt, chunk) > 0
                             ? kPrompt - FLYX_MAX_ROWS - 1
                             : (kPrompt - 1) / chunk * chunk;
  const int64_t long_end = FreshPasses{0, fresh_last}.long_end(kPrompt);
  int reach = kPrompt - 5;  // where `late` parts from b
  while (fresh_last >= 0 && reach < long_end && Session::first_long_pass(long_end - reach, chunk) == 0) --reach;
  const int vocab = e.model().desc().vocab;
  auto prompt = [&](int own) {
    std::vector<int32_t> p;
    for (int i = 0; i < kPrompt; ++i)
      p.push_back(int32_t((seed[size_t(i) % seed.size()] + (i < kShared ? 0 : own + i % 5)) % std::min(vocab, 256)));
    return p;
  };
  const std::vector<int32_t> a = prompt(1), b = prompt(9);
  std::vector<int32_t> late = b;  // parts from b within the last rows
  for (size_t i = late.size() - 5; i < late.size(); ++i) late[i] = (late[i] + 3) % std::min(vocab, 256);
  auto fresh = [&](const std::vector<int32_t>& p, int n) {
    Session s(&e);
    std::string err;
    require(s.init(&err), err);
    return turn(s, p, n, {}).tokens;
  };
  auto same = [&](const Turn& got, const std::vector<int32_t>& p, int reused, const std::string& which) {
    check(same_tokens(got.tokens, fresh(p, int(got.tokens.size()))) && (reused < 0 || got.reused == reused),
          what + ": " + which + " gives a fresh session's tokens (" + std::to_string(got.reused) + " of " +
              std::to_string(p.size()) + " reused" +
              (reused < 0 || got.reused == reused ? "" : ", not " + std::to_string(reused)) + "; " + got.how + ")");
  };
  std::string err;
  if (!by_position(e) && !ring) {
    // A state that is not K/V by position alone (a drafter's hidden ring, a recurrent state) goes back no further than
    // the last rounds (backend_abi.h: rewind): before them it is reset.
    Session r(&e);
    require(r.init(&err), err);
    turn(r, a, 48, {});
    check(e.api()->rewind(r.seq(), kShared, a[kShared]) == 0,
          what + ": a rewind before the last rounds resets the state");
  }
  Session s(&e);
  require(s.init(&err), err);
  turn(s, a, 48, {});
  same(turn(s, b, 48, {}), b, deep ? kShared : -1, "a prompt that shares 40 tokens with the last one");
  same(turn(s, late, 48, {}), late, deep ? reach : -1, "one that shares all but 5");
  same(turn(s, late, kReply, {}), late, deep ? kPrompt : -1, "the same one again");
  if (!ring) return;
  same(turn(s, a, ring, {}), a, deep ? kShared : -1, "the first one again");
  same(turn(s, b, ring, {kShared}), b, -1, "the second one, after a reply round the window's ring");
  same(turn(s, a, kReply, {}), a, deep ? kShared : -1, "the first one, from the state kept where they part");
}

}  // namespace flyx::test
