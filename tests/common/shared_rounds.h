// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Rounds of several sequences (flyx_backend_api::launch_batch) held to each sequence's rounds alone: what the tests of
// the stacks whose sequences share rounds have in common (inkling2_test.cpp: relative-position attention and MoE
// blocks, regions/batch_rel.cpp; qwen4exp_test.cpp: hyper-connections, regions/batch_hc.cpp; shared_faults_test.cpp:
// such rounds that fail).  The sequences of a round and their twins, which run the same rounds alone: their ring
// entries, their rows of the head's logits and the bytes of their checkpoints compared (shared_rounds, mixed_rounds,
// rounds_in_flight), and the head's row a sequence reads after a launch of its own that follows such rounds
// (own_head_after_shared); and what the backend's report says, as a model closes, of the rounds it ran with their
// rows together (shared_rounds_reported, shared_rounds_rows, shared_rounds_by_sequence, shared_rounds_graphs), and of
// the DSpark drafting of those a test counts as it launches them (DraftTally, tally_drafts).
// twin_rounds drives a round's sequences and their twins: for shared_rounds, and through its hooks for the tests that
// hold such rounds to more on the CUDA backend's own structures (tests/backends/cuda/batch_rounds.h, for
// wide_batch_test.cpp: more than FLYX_MAX_ROWS rows in all, and round_seqs_test.cpp: one launch for a round's
// sequences; eagle4_batch_test.cpp: sequences that draft EAGLE-4 chains).
// A prompt pass, a replayed head and a round go out under the decode home of the sessions they read (DecodeHome).
// The n sequences of a helper and their n twins are 2n sessions alive at once, each with K/V and state of its own,
// and the backend runs a round's rows together only while the model's weights and the K/V of the round's sequences
// are on the device: a caller that holds the backend's report to the rounds a helper returns loads a model whose
// weights and whose 2n sessions the device holds together.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/generation.h"
#include "core/session/session.h"
#include "tests/common/check.h"
#include "tests/common/decode_home.h"

namespace flyx::test {

// A sequence of a round several sequences run together (shared_rounds): its prompt, its rounds' plan (plain decoding,
// a drafter's width, or a lookup plan with the drafts each round is given) and its request.
struct RoundMember {
  std::vector<int32_t> prompt;
  flyx_plan* plan = nullptr;
  int given = 0;        // a lookup plan's drafts a round
  flyx_gen_params g{};  // sampling, penalties, stop ids, limit
  bool masked = false;  // each round's first row chooses among the even tokens only
  bool oracle = false;  // its drafter drafts the tokens plain greedy decoding gives it, one in seven of them changed
  // Plain decoding's tokens from the one its prompt's end chooses on, as its caller decoded them (plain_reply): its
  // lookup rounds are given these and its oracle drafts these, in place of plain greedy decoding's.
  std::vector<int32_t> reply{};
  // The plan its sessions are made by (Engine::session_plan: where their K/V caches lie); null: the engine's own.
  const flyx::plan::SessionPlan* placed = nullptr;
};

inline flyx_gen_params greedy_params() {
  flyx_gen_params g{};
  g.top_p = 1.f;
  return g;
}

// Sampling with top-p, top-k and both penalties, by a seed of its own.
inline flyx_gen_params sampled_params() {
  flyx_gen_params g = greedy_params();
  g.temperature = 0.8f;
  g.top_p = 0.9f;
  g.top_k = 20;
  g.seed = 42;
  g.presence_penalty = 0.4f;
  g.frequency_penalty = 0.15f;
  return g;
}

// Sampling at temperature 1 by `seed`.
inline flyx_gen_params seeded_params(uint64_t seed) {
  flyx_gen_params g = greedy_params();
  g.temperature = 1.f;
  g.seed = seed;
  return g;
}

// A prompt of n tokens from `first` on, `step` apart within `span` (the model's vocabulary holds first + span).
inline std::vector<int32_t> seeded_prompt(int n, int first, int step, int span = 200) {
  std::vector<int32_t> p(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) p[size_t(i)] = first + (i * step) % span;
  return p;
}

// The engine's round plan of `drafts` drafts (plain decoding: 0).
inline flyx_plan* round_plan_of(Engine& e, int drafts) {
  for (size_t i = 0; i < e.widths().size(); ++i)
    if (e.widths()[i] == drafts) return e.round_plan(i);
  throw std::runtime_error("no round of " + std::to_string(drafts) + " drafts");
}

// The engine's lookup plan of `drafts` given drafts.
inline flyx_plan* lookup_plan_of(Engine& e, int drafts) {
  for (size_t i = 0; i < e.lookup_widths().size(); ++i)
    if (e.lookup_widths()[i] == drafts) return e.lookup_plan(i);
  throw std::runtime_error("no lookup round of " + std::to_string(drafts) + " drafts");
}

// Two ring entries of one round: the same tokens, drafts, accepted count, position and stop.
inline bool same_entry(const flyx_round_result& x, const flyx_round_result& y) {
  return x.n_tokens == y.n_tokens && x.n_accepted == y.n_accepted && x.position == y.position &&
         x.stopped == y.stopped && x.n_drafts == y.n_drafts &&
         std::equal(x.tokens, x.tokens + x.n_tokens, y.tokens) &&
         std::equal(x.drafts, x.drafts + x.n_drafts, y.drafts);
}

// Two ring entries of one round: same_entry, and the bits of the drafts' probabilities and margins as the drafter's
// head gave them (both arrays whole: a plain round's are zero).
inline bool same_round(const flyx_round_result& x, const flyx_round_result& y) {
  return same_entry(x, y) && std::memcmp(x.draft_prob, y.draft_prob, sizeof(x.draft_prob)) == 0 &&
         std::memcmp(x.draft_margin, y.draft_margin, sizeof(x.draft_margin)) == 0;
}

// A sequence's state as a checkpoint of it saves it (its K/V, its ShortConv windows, a drafter's caches and ring):
// the bytes into `out`; the checkpoint's position, or -1.
inline int saved_state(const flyx_backend_api* api, flyx_seq* s, std::vector<uint8_t>* out) {
  const int pos = api->checkpoint(s, 0);
  uint64_t bytes = 0;
  if (pos < 0 || api->snapshot_bytes(s, 0, 0, &bytes) != 0) return -1;
  out->resize(size_t(bytes));
  void* at = out->data();
  const flyx_host_pieces pieces{&at, 1, 0, std::max<uint64_t>(4096, bytes)};
  return api->snapshot_save(s, 0, 0, &pieces, bytes) == pos ? pos : -1;
}

// The decode home of the sessions a launch reads, published as a Generation publishes its own before each of its
// rounds (tests/common/decode_home.h: publish_session_decode_home for one session, publish_batch_decode_home for a
// batch's members, in the call's order), and the engine's resource_plan_mu held from the publication on while the
// guard lives: a prompt pass, a replayed head or a round launched through the backend ABI goes out inside one.  A
// home that the allocator holds active (the plan of its last bind, not invalidated since, and the decode homes of
// other sessions that it keeps beside it, each unless the publication's device limit has no room for the holes that
// its layout keeps: PlanAllocator::prepare) publishes nothing.  Before the CUDA backend binds one that is published,
// its enter_decode goes through the sequences of that home's session and synchronizes the stream of each whose
// kept_state is set (a pass or a round sets it before it goes out), and so waits for the session's passes and rounds
// in flight: rounds that are to be in flight together go out under one guard of all their sessions.  Throws where a
// home is refused, naming `what`.
class DecodeHome {
 public:
  DecodeHome(Engine* e, Session& s, const std::string& what) : hold_(e->resource_plan_mu()) {
    std::string err;
    if (!publish_session_decode_home(s, &err)) throw std::runtime_error(what + ": a decode home: " + err);
  }
  DecodeHome(Engine* e, Session* const* members, size_t n, const std::string& what) : hold_(e->resource_plan_mu()) {
    std::string err;
    if (!publish_batch_decode_home(members, n, &err)) throw std::runtime_error(what + ": a decode home: " + err);
  }

 private:
  std::lock_guard<std::recursive_mutex> hold_;
};

// `prompt` into s's sequence from where it stands, in passes of the load's rows at most (Engine::prefill_chunk), each
// under the session's decode home, the last one choosing the next token by g: that token's entry.  end_state: the
// last pass keeps the state at its end for a checkpoint, where it would keep the one at the last multiple of the
// passes' alignment it crosses.
inline flyx_round_result prompt_passes(Engine* e, Session& s, const std::vector<int32_t>& prompt,
                                       const flyx_gen_params& g, const std::string& what, bool end_state = false) {
  const auto* api = e->api();
  auto must = [&](bool ok, const char* at) {
    if (!ok) throw std::runtime_error(what + ": " + at + ": " + api->last_error());
  };
  const int P = int(prompt.size());
  for (int done = 0; done < P;) {
    const int k = std::min(e->prefill_chunk(), P - done);
    if (end_state && done + k == P && api->prefill_snapshot)
      must(api->prefill_snapshot(s.seq(), FLYX_PREFILL_SNAP_NONE) == 0, "prefill_snapshot");
    const DecodeHome home(e, s, what);
    must(api->prefill(e->prefill_plan(), s.seq(), prompt.data() + done, k, done + k == P ? &g : nullptr) == 0,
         "prefill");
    done += k;
  }
  flyx_round_result r{};
  must(api->read(s.seq(), &r) == 0, "the first token");
  return r;
}

// A session at the end of `prompt` (prompt_passes, by g and end_state): its position and its first token into
// *position and *next.  placed: the plan the session is made by (Engine::session_plan: where its K/V caches lie;
// null: the engine's own).
inline std::unique_ptr<Session> prompted_session(Engine* e, const std::vector<int32_t>& prompt,
                                                 const flyx_gen_params& g, const std::string& what, int* position,
                                                 int32_t* next, bool end_state = false,
                                                 const plan::SessionPlan* placed = nullptr) {
  const auto* api = e->api();
  auto s = std::make_unique<Session>(e);
  std::string err;
  if (!(placed ? s->init(*placed, &err) : s->init(&err))) throw std::runtime_error(what + ": session: " + err);
  if ((g.presence_penalty != 0.f || g.frequency_penalty != 0.f) && api->set_reply(s->seq(), nullptr, 0) != 0)
    throw std::runtime_error(what + ": set_reply: " + api->last_error());
  const flyx_round_result r = prompt_passes(e, *s, prompt, g, what, end_state);
  *position = r.position;
  *next = r.tokens[0];
  return s;
}

// The number the backend's report (verbose, as a model closes) gives right before `key`, summed over the report's
// lines that have it; -1 where none does.
inline long reported_before(const std::string& log, const std::string& key) {
  long total = -1;
  for (size_t at = log.find(key); at != std::string::npos; at = log.find(key, at + 1)) {
    size_t b = at;
    while (b > 0 && log[b - 1] >= '0' && log[b - 1] <= '9') --b;
    if (b < at) total = std::max(total, 0L) + std::stol(log.substr(b, at - b));
  }
  return total;
}

// What a model is to report of the DSpark drafting of its rounds of several sequences on the two-stage head
// (regions/batch_rel.cpp rel_draft): the sequences that drafted together, summed over the rounds, and the rounds with
// such sequences.  A test whose rounds are counted points g_draft_tally at one; the helpers below count every round
// they launch (tally_drafts).
struct DraftTally {
  long rounds = 0, seqs = 0;
};
inline DraftTally* g_draft_tally = nullptr;

// A round's part of the tally: its drafting sequences, those whose plan is one of the engine's rounds with a
// drafter's drafts.
inline void tally_drafts(Engine* e, flyx_plan* const* plans, size_t n) {
  if (!g_draft_tally) return;
  long seqs = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t w = 0; w < e->widths().size(); ++w)
      if (e->round_plan(w) == plans[i] && e->widths()[w] > 0) ++seqs;
  if (seqs == 0) return;
  ++g_draft_tally->rounds;
  g_draft_tally->seqs += seqs;
}

// The mask of a masked member's rounds: the even tokens.
inline std::vector<uint32_t> even_tokens(Engine* e) {
  return std::vector<uint32_t>(size_t(e->model().desc().vocab + 31) / 32, 0x55555555u);
}

// Plain decoding of `prompt` by g: the token the prompt's end chooses and those of `rounds` rounds of one row after
// it, as far as they go (the round that stops the reply is its last).  masked: each round chooses among the even
// tokens, as the first row of a masked member's rounds does.  placed: prompted_session's.
inline std::vector<int32_t> plain_reply(Engine* e, const std::vector<int32_t>& prompt, flyx_gen_params g, bool masked,
                                        int rounds, const std::string& what,
                                        const plan::SessionPlan* placed = nullptr) {
  const auto* api = e->api();
  flyx_plan* plain = round_plan_of(*e, 0);
  const std::vector<uint32_t> mask = masked ? even_tokens(e) : std::vector<uint32_t>();
  int position = 0;
  int32_t first = 0;
  const auto s = prompted_session(e, prompt, g, what, &position, &first, false, placed);
  std::vector<int32_t> reply{first};
  if (masked) g.mask = mask.data();
  flyx_round_result r{};
  for (int t = 0; t < rounds && !r.stopped; ++t) {
    const DecodeHome home(e, *s, what);
    if (api->launch(plain, s->seq(), &g) != 0 || api->read(s->seq(), &r) != 0)
      throw std::runtime_error(what + ": a plain round: " + api->last_error());
    reply.insert(reply.end(), r.tokens, r.tokens + r.n_tokens);
  }
  return reply;
}

// How twin_rounds' rounds go out, and its hooks: what its caller reads of the rounds as they go.
struct TwinRounds {
  int rounds = 12;
  // Before that round every sequence goes back to where its last round started, with another anchor.
  int rewind_at = -1;
  // The state every sequence keeps before the one round, it takes back before the other.
  int checkpoint_at = -1, restore_at = -1;
  // After each round every sequence without drafts also reads its row of the head's logits (the ABI's logits) and no
  // row beyond its own; and once the round's lead sequence, whose buffers hold them, has run another round, the other
  // sequences' rows are refused (an engine whose rounds here all run together, none of them a sequence's own).
  bool logits = false;
  // Every own_every-th round each sequence launches by itself between the rounds with the others (0: none).
  int own_every = 0;
  // A sequence's round is read and nothing launched since: member i's twin's sequence (twin), or its own.
  std::function<void(size_t i, bool twin, flyx_seq* s)> read{};
  // A round is over: member i's twin's sequence and entry (a), its own sequence and entry (b).
  std::function<void(size_t i, flyx_seq* twin, const flyx_round_result& a, flyx_seq* s, const flyx_round_result& b)>
      round{};
  // Set: a batch the backend refuses, nothing of it out, is its caller's to look at (the error, the batch's
  // sequences), and each sequence then launches that round by itself.  Not set: a refused batch throws.
  std::function<void(const std::string& error, const std::vector<flyx_seq*>& seqs)> refused{};
};

// What twin_rounds counts of its rounds.
struct TwinTally {
  int launched = 0;               // the batches given to launch_batch
  int total = 0, same = 0;        // the sequences' ring entries, and those that are their twins' (same_entry)
  int accepted = 0, stopped = 0;  // the drafts the twins' rounds accepted, and their entries of a stopped sequence
  int states = 0;                 // the sequences whose checkpoint is, byte for byte, their twin's
  bool rooms = true;              // every sequence's graphs within its room
  // With logits: the rows read of the rounds with the others, those of them the bits of the twin's row, and the rows
  // read beyond a sequence's own; after the lead's next round, its row the bits of its twin's, the others' refused.
  int scored = 0, scored_same = 0, past = 0;
  bool lead_same = true, others_refused = true;
};

// Rounds of several sequences (launch_batch) beside the same rounds of their twins alone, the one driver of them: the
// sequences, each at the end of its own prompt, run how.rounds rounds together, each by its own plan and request,
// each round after its twin has run it alone.  It counts (TwinTally) the ring entries (tokens, drafts, how many
// accepted, position, stopped) that are the twins', and after the rounds the sequences left in the state their twins
// are left in: the bytes a checkpoint of it saves (its K/V, its ShortConv windows, its drafter's caches and ring).
// It makes no check: its caller holds the counts to what it expects of the rounds (shared_rounds), and reads what
// else it holds a round to through how's hooks.  said: each sequence's tokens of the rounds it ran, after the one its
// prompt's end chose (its reply so far, where no round is rewound or restored).
inline TwinTally twin_rounds(Engine* e, const std::vector<RoundMember>& members, const TwinRounds& how,
                             const std::string& what, std::vector<std::vector<int32_t>>* said = nullptr) {
  const auto* api = e->api();
  const size_t n = members.size();
  const int vocab = e->model().desc().vocab;
  auto must = [&](bool ok, const char* at) {
    if (!ok) throw std::runtime_error(what + ": " + at + ": " + api->last_error());
  };
  struct Seq {
    std::unique_ptr<Session> s;
    int position = 0, before = 0;  // the tokens in its state, and before its last round
    int32_t next = 0, anchor = 0;  // its next input, and its last round's
    int kept = -1;                 // its checkpoint's position and next input
    int32_t kept_next = 0;
    std::vector<int32_t> drafts;   // a lookup round's
  };
  auto start = [&](Seq& q, const RoundMember& m, const flyx_gen_params& g) {
    q.s = prompted_session(e, m.prompt, g, what, &q.position, &q.next, false, m.placed);
  };
  // A lookup sequence's reply (the member's, else by plain greedy rounds): its rounds are given those tokens as
  // drafts, one in five of them changed, so that a round accepts some of its drafts and rejects the rest.  A sequence
  // with an oracle: its drafter's drafts are that reply's tokens, one in seven changed (its rounds accept runs of
  // drafts, where the drafter's own are mostly rejected).
  std::vector<std::vector<int32_t>> reply(n), oracle(n);
  std::vector<std::vector<uint32_t>> mask(n);
  for (size_t i = 0; i < n; ++i) {
    if (members[i].masked) mask[i] = even_tokens(e);
    if (members[i].given <= 0 && !members[i].oracle) continue;
    const int each = members[i].oracle ? 8 : members[i].given + 1;  // a round's tokens at most (a drafter's: 7 drafts)
    reply[i] = members[i].reply;
    if (reply[i].empty())
      reply[i] = plain_reply(e, members[i].prompt, greedy_params(), false, (how.rounds + 2) * each, what,
                             members[i].placed);
    if (!members[i].oracle) continue;
    oracle[i] = members[i].prompt;  // a draft for position p is oracle[p]
    for (const int32_t t : reply[i]) oracle[i].push_back(oracle[i].size() % 7 == 3 ? (t + 1) % 240 : t);
  }
  auto params = [&](Seq& q, size_t i) {
    flyx_gen_params g = members[i].g;
    if (members[i].masked) g.mask = mask[i].data();
    if (members[i].given > 0) {
      const int P = int(members[i].prompt.size());
      q.drafts.assign(size_t(members[i].given), 0);
      for (int j = 0; j < members[i].given; ++j) {
        const int at = q.position + 1 + j;  // the position the draft is for
        const size_t k = size_t(at - P);
        int32_t d = k < reply[i].size() ? reply[i][k] : 0;
        if (at % 5 == 2) d = (d + 1) % 240;
        q.drafts[size_t(j)] = d;
      }
      g.drafts = q.drafts.data();
      g.n_drafts = members[i].given;
      g.drafts_at = q.position + 1;
    }
    return g;
  };
  std::vector<Seq> alone(n), together(n);
  std::vector<flyx_plan*> plans(n);
  std::vector<flyx_seq*> seqs(n);
  std::vector<Session*> sessions(n);  // seqs' sessions: a call's decode homes are theirs, in its order
  for (size_t i = 0; i < n; ++i) {
    start(alone[i], members[i], members[i].g);
    start(together[i], members[i], members[i].g);
    plans[i] = members[i].plan;
    seqs[i] = together[i].s->seq();
    sessions[i] = together[i].s.get();
    if (members[i].oracle)
      for (Seq* q : {&alone[i], &together[i]})
        must(api->set_oracle(q->s->seq(), oracle[i].data(), int32_t(oracle[i].size())) == 0, "set_oracle");
  }
  if (said) {
    said->assign(n, {});
    for (size_t i = 0; i < n; ++i) (*said)[i].push_back(together[i].next);
  }
  // A sequence's rows of the last round's logits; false where the backend refuses one.
  auto head_rows = [&](flyx_seq* s, int count, std::vector<float>* out) {
    out->assign(size_t(count) * size_t(vocab), 0.f);
    for (int row = 0; row < count; ++row)
      if (api->logits(s, row, out->data() + size_t(row) * size_t(vocab)) != 0) return false;
    return true;
  };
  auto same_bits = [](const std::vector<float>& x, const std::vector<float>& y) {
    return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
  };
  std::vector<float> beyond(static_cast<size_t>(vocab));
  int launched = 0, same = 0, total = 0, accepted = 0, stopped = 0, scored = 0, scored_same = 0, past = 0;
  for (int r = 0; r < how.rounds; ++r) {
    for (auto* set : {&alone, &together})
      for (Seq& q : *set) {
        flyx_seq* s = q.s->seq();
        if (r == how.rewind_at) {
          const int32_t anchor = (q.anchor + 1) % 240;
          must(api->rewind(s, q.before, anchor) == 1, "a rewind into the last round");
          q.position = q.before;
          q.next = anchor;
        }
        if (r == how.checkpoint_at) {
          q.kept = api->checkpoint(s, 0);
          must(q.kept == q.position, "a checkpoint between rounds");
          q.kept_next = q.next;
        }
        if (r == how.restore_at) {
          must(api->restore(s, 0, q.kept_next) == q.kept, "the checkpoint restored");
          q.position = q.kept;
          q.next = q.kept_next;
        }
      }
    std::vector<flyx_gen_params> ga(n), gb(n);
    std::vector<const flyx_gen_params*> gens(n);
    std::vector<flyx_round_result> a(n), b(n);
    std::vector<std::vector<float>> la(n);
    for (size_t i = 0; i < n; ++i) {
      ga[i] = params(alone[i], i);
      const DecodeHome home(e, *alone[i].s, what);
      must(api->launch(plans[i], alone[i].s->seq(), &ga[i]) == 0 && api->read(alone[i].s->seq(), &a[i]) == 0,
           "a round alone");
      if (how.logits && a[i].n_drafts == 0) must(head_rows(alone[i].s->seq(), 1, &la[i]), "a round's logits alone");
      if (how.read) how.read(i, true, alone[i].s->seq());
      gb[i] = params(together[i], i);
      gens[i] = &gb[i];
    }
    // The sequences' round: a batch of them all, or, every own_every-th round and where the backend refused the batch
    // (nothing of it is out), each sequence's own launch.
    bool own = how.own_every > 0 && r % how.own_every == how.own_every - 1;
    if (!own) {
      {
        const DecodeHome home(e, sessions.data(), n, what);
        own = api->launch_batch(plans.data(), seqs.data(), gens.data(), int32_t(n)) != 0;
      }
      ++launched;
      if (!own) tally_drafts(e, plans.data(), n);
      must(!own || how.refused, "launch_batch");
      if (own) how.refused(api->last_error(), seqs);
    }
    if (own) {
      for (size_t i = 0; i < n; ++i) {
        const DecodeHome home(e, *sessions[i], what);
        must(api->launch(plans[i], seqs[i], &gb[i]) == 0 && api->read(seqs[i], &b[i]) == 0, "a sequence's own round");
        if (how.read) how.read(i, false, seqs[i]);
      }
    } else {
      for (size_t i = 0; i < n; ++i) must(api->read(seqs[i], &b[i]) == 0, "a round's entry");
      for (size_t i = 0; how.read && i < n; ++i) how.read(i, false, seqs[i]);
    }
    for (size_t i = 0; said && i < n; ++i)
      (*said)[i].insert((*said)[i].end(), b[i].tokens, b[i].tokens + b[i].n_tokens);
    for (size_t i = 0; how.logits && i < n; ++i) {
      if (b[i].n_drafts != 0) continue;
      std::vector<float> lb;
      must(head_rows(seqs[i], 1, &lb), "a sequence's logits of a round with others");
      ++scored;
      scored_same += same_bits(lb, la[i]);
      past += api->logits(seqs[i], 1, beyond.data()) == 0;  // (row 1 of the round is another sequence's)
    }
    for (size_t i = 0; i < n; ++i, ++total) {
      const flyx_round_result &x = a[i], &y = b[i];
      same += same_entry(x, y);
      accepted += x.n_accepted;
      stopped += x.stopped;
      if (how.round) how.round(i, alone[i].s->seq(), x, seqs[i], y);
      const std::pair<Seq*, const flyx_round_result*> ends[2] = {{&alone[i], &x}, {&together[i], &y}};
      for (const auto& [q, res] : ends) {
        q->before = q->position;
        q->anchor = q->next;
        q->position = res->position;
        if (res->n_tokens > 0) q->next = res->tokens[res->n_tokens - 1];
      }
    }
  }
  // The lead sequence of the last round (the one at the lowest address: its buffers hold that round's rows) runs
  // another round, alone, as its twin does: it reads that round's logits, and the other sequences' rows of the
  // round they shared, which the lead's buffers no longer hold, are refused.
  bool lead_same = true, others_refused = true;
  if (how.logits) {
    size_t lead = 0;
    for (size_t i = 1; i < n; ++i)
      if (std::less<const flyx_seq*>()(seqs[i], seqs[lead])) lead = i;
    const flyx_gen_params gx = params(alone[lead], lead), gy = params(together[lead], lead);
    flyx_round_result x{}, y{};
    {
      const DecodeHome home(e, *alone[lead].s, what);
      must(api->launch(plans[lead], alone[lead].s->seq(), &gx) == 0 && api->read(alone[lead].s->seq(), &x) == 0,
           "the lead's round alone");
    }
    {
      const DecodeHome home(e, *sessions[lead], what);
      must(api->launch(plans[lead], seqs[lead], &gy) == 0 && api->read(seqs[lead], &y) == 0,
           "the lead's round alone");
    }
    std::vector<float> lx, ly;
    must(head_rows(alone[lead].s->seq(), 1, &lx) && head_rows(seqs[lead], 1, &ly), "the lead's logits");
    lead_same = same_bits(lx, ly);
    for (size_t i = 0; i < n; ++i)
      if (i != lead) others_refused = others_refused && api->logits(seqs[i], 0, beyond.data()) != 0;
  }
  bool rooms = true;
  for (size_t i = 0; i < n; ++i) {
    flyx_graph_stats st{};
    if (api->graph_stats && api->graph_stats(seqs[i], &st) == 0) rooms = rooms && st.held <= st.room;
  }
  // Each sequence's state after its rounds: a checkpoint of it saved, byte for byte the one of the sequence that ran
  // the rounds alone (equal tokens alone would not show a cache row, a window or a drafter's ring written amiss).
  int states = 0;
  for (size_t i = 0; i < n; ++i) {
    std::vector<uint8_t> x, y;
    const int px = saved_state(api, alone[i].s->seq(), &x), py = saved_state(api, together[i].s->seq(), &y);
    must(px >= 0 && py >= 0, "a checkpoint's bytes");
    states += px == py && x == y;
  }
  return {.launched = launched, .total = total, .same = same, .accepted = accepted, .stopped = stopped,
          .states = states, .rooms = rooms, .scored = scored, .scored_same = scored_same, .past = past,
          .lead_same = lead_same, .others_refused = others_refused};
}

// twin_rounds held to each sequence's rounds alone: each sequence gets, round after round, the ring entry the same
// rounds give its twin, and is left in the state they leave its twin in.  rewind_at, checkpoint_at, restore_at and
// logits: TwinRounds'; with logits the row a sequence reads is, bit for bit, its twin's.  said: twin_rounds'.  Returns
// the rounds launched together.
inline int shared_rounds(Engine* e, const std::vector<RoundMember>& members, const std::string& what, int rounds = 12,
                         int rewind_at = -1, int checkpoint_at = -1, int restore_at = -1, bool logits = false,
                         std::vector<std::vector<int32_t>>* said = nullptr) {
  const TwinRounds how{.rounds = rounds, .rewind_at = rewind_at, .checkpoint_at = checkpoint_at,
                       .restore_at = restore_at, .logits = logits};
  const TwinTally t = twin_rounds(e, members, how, what, said);
  check(t.total > 0 && t.same == t.total && t.rooms,
        what + ": each sequence gets what it gets alone (" + std::to_string(t.same) + " of " +
            std::to_string(t.total) + " ring entries, " + std::to_string(t.accepted) + " drafts accepted, " +
            std::to_string(t.stopped) + " stopped), its graphs within its room");
  check(t.states == int(members.size()),
        what + ": each sequence's state is the one its rounds alone leave (" + std::to_string(t.states) + " of " +
            std::to_string(members.size()) + " checkpoints, byte for byte)");
  if (logits) {
    check(t.scored > 0 && t.scored_same == t.scored && t.past == 0,
          what + ": each sequence reads its own row of the round's logits, the bits of its round alone (" +
              std::to_string(t.scored_same) + " of " + std::to_string(t.scored) + "), and no other sequence's (" +
              std::to_string(t.past) + " read)");
    check(t.lead_same && t.others_refused,
          what + ": after the lead's next round it reads that round's logits, and the other sequences' rows of the "
                 "round they shared are refused");
  }
  return t.launched;
}

// The head of a sequence's own launch after rounds it ran with others (launch_batch): the sequences, each at the end
// of its own prompt, run `rounds` plain rounds together, whose rows of the head lie in the buffers of the round's
// lead (the sequence at the lowest address).  Then each one in turn, the lead last, launches something of its own
// that scores its head's row 0: a prompt pass of four more tokens that chooses the next one, and, in a second run of
// the same rounds, the head replayed at its prompt's end, which a checkpoint taken there restores (the ABI's
// replay_head).  The row it then reads (the ABI's logits) is that launch's, the bits its twin reads, which ran the
// same rounds alone: not a row of the round it shared, which the lead's buffers still hold, and no refusal either.
// Last, a round together and a prompt pass of its lead's that chooses no token: it makes no ring entry, and its
// kernels may still write where the round's logits are, so no sequence reads its row of the round any longer.
// Returns the rounds launched together.
inline int own_head_after_shared(Engine* e, const std::vector<std::vector<int32_t>>& prompts, const std::string& what,
                                 int rounds = 3) {
  const auto* api = e->api();
  const size_t n = prompts.size();
  const size_t vocab = size_t(e->model().desc().vocab);
  auto must = [&](bool ok, const char* at) {
    if (!ok) throw std::runtime_error(what + ": " + at + ": " + api->last_error());
  };
  must(e->widths()[0] == 0, "the engine's first round is plain decoding");
  flyx_plan* plain = e->round_plan(0);
  const flyx_gen_params g = greedy_params();
  struct Seq {
    std::unique_ptr<Session> s;
    int position = 0, end = 0;     // the tokens in its state, and at its prompt's end
    int32_t next = 0, first = 0;   // its next input, and the one its prompt's end chose
  };
  int launched = 0, entries = 0, same_entries = 0, heads = 0, same_heads = 0, refused = 0, stale = 0;
  for (const bool replay : {false, true}) {
    if (replay && !api->replay_head) continue;
    std::vector<Seq> alone(n), together(n);
    std::vector<flyx_plan*> plans(n, plain);
    std::vector<const flyx_gen_params*> gens(n, &g);
    std::vector<flyx_seq*> seqs(n);
    std::vector<Session*> sessions(n);  // seqs' sessions: a round's decode homes are theirs
    for (size_t i = 0; i < n; ++i) {
      for (Seq* q : {&alone[i], &together[i]}) {
        // (the last pass of a prompt whose end is replayed keeps its own end's state for the checkpoint, not the
        // state at a multiple of the passes' alignment inside it: the head is replayed where the state is)
        q->s = prompted_session(e, prompts[i], g, what, &q->position, &q->next, replay);
        q->end = q->position;
        q->first = q->next;
        if (replay) must(api->checkpoint(q->s->seq(), 0) == q->end, "a checkpoint at the prompt's end");
      }
      seqs[i] = together[i].s->seq();
      sessions[i] = together[i].s.get();
    }
    for (int r = 0; r < rounds; ++r, ++launched) {
      std::vector<flyx_round_result> a(n), b(n);
      for (size_t i = 0; i < n; ++i) {
        const DecodeHome home(e, *alone[i].s, what);
        must(api->launch(plain, alone[i].s->seq(), &g) == 0 && api->read(alone[i].s->seq(), &a[i]) == 0,
             "a round alone");
      }
      const DecodeHome home(e, sessions.data(), n, what);
      must(api->launch_batch(plans.data(), seqs.data(), gens.data(), int32_t(n)) == 0, "launch_batch");
      for (size_t i = 0; i < n; ++i) must(api->read(seqs[i], &b[i]) == 0, "a round's entry");
      for (size_t i = 0; i < n; ++i, ++entries) {
        same_entries += same_entry(a[i], b[i]);
        const std::pair<Seq*, const flyx_round_result*> ends[2] = {{&alone[i], &a[i]}, {&together[i], &b[i]}};
        for (const auto& [q, res] : ends) {
          q->position = res->position;
          if (res->n_tokens > 0) q->next = res->tokens[res->n_tokens - 1];
        }
      }
    }
    size_t lead = 0;
    for (size_t i = 1; i < n; ++i)
      if (std::less<const flyx_seq*>()(seqs[i], seqs[lead])) lead = i;
    std::vector<size_t> order;
    for (size_t i = 0; i < n; ++i)
      if (i != lead) order.push_back(i);
    order.push_back(lead);
    for (const size_t i : order) {
      flyx_round_result chosen[2]{};
      int k = 0;
      for (Seq* q : {&alone[i], &together[i]}) {
        flyx_seq* s = q->s->seq();
        if (replay) {
          must(api->restore(s, 0, q->first) == q->end, "the prompt's end restored");
          const DecodeHome home(e, *q->s, what);
          must(api->replay_head(e->prefill_plan(), s, &g) == 0, "the head replayed at the prompt's end");
        } else {
          const int32_t more[4] = {q->next, 10 + (q->next + 7) % 200, 10 + (q->next + 31) % 200,
                                   10 + (q->next + 53) % 200};
          const DecodeHome home(e, *q->s, what);
          must(api->prefill(e->prefill_plan(), s, more, 4, &g) == 0, "a prompt pass after the rounds");
        }
        must(api->read(s, &chosen[k++]) == 0, "the token its own launch chooses");
      }
      std::vector<float> la(vocab), lb(vocab);
      must(api->logits(alone[i].s->seq(), 0, la.data()) == 0, "its twin's logits");
      const bool read = api->logits(seqs[i], 0, lb.data()) == 0;
      ++heads;
      refused += !read;
      same_heads += read && same_entry(chosen[0], chosen[1]) &&
                    std::memcmp(la.data(), lb.data(), vocab * sizeof(float)) == 0;
    }
    if (!replay) {
      const DecodeHome home(e, sessions.data(), n, what);
      must(api->launch_batch(plans.data(), seqs.data(), gens.data(), int32_t(n)) == 0, "the last launch_batch");
      ++launched;
      flyx_round_result last{};
      for (size_t i = 0; i < n; ++i) must(api->read(seqs[i], &last) == 0, "the last round's entry");
      const int32_t more[4] = {11, 47, 83, 119};
      must(api->prefill(e->prefill_plan(), seqs[lead], more, 4, nullptr) == 0, "the lead's prompt pass");
      std::vector<float> row(vocab);
      for (size_t i = 0; i < n; ++i) stale += api->logits(seqs[i], 0, row.data()) == 0;
    }
  }
  check(entries > 0 && same_entries == entries,
        what + ": each sequence gets what it gets alone (" + std::to_string(same_entries) + " of " +
            std::to_string(entries) + " ring entries)");
  check(heads > 0 && same_heads == heads,
        what + ": after a prompt pass of its own that chooses a token, and after the head's replay at its prompt's "
               "end, a sequence reads that launch's logits, the bits of the same sequence alone (" +
            std::to_string(same_heads) + " of " + std::to_string(heads) + ", " + std::to_string(refused) +
            " refused)");
  check(stale == 0, what + ": after a prompt pass of the round's lead that chooses no token, no sequence reads its "
                           "rows of the round (" + std::to_string(stale) + " did)");
  return launched;
}

// The rounds of several sequences a model ran with their rows together, by the backend's own report as its model
// closes (verbose): 0 where it says none.
inline long shared_rounds_reported(const std::string& log) {
  return std::max(0L, reported_before(log, " rounds of several sequences"));
}

// The rows of one of those rounds, on average, by the same report of one model: 0 where it says none.
inline double shared_rounds_rows(const std::string& log) {
  const size_t end = log.find(" rows each)");
  if (end == std::string::npos) return 0;
  size_t begin = end;
  while (begin > 0 && (log[begin - 1] == '.' || (log[begin - 1] >= '0' && log[begin - 1] <= '9'))) --begin;
  return begin < end ? std::stod(log.substr(begin, end - begin)) : 0;
}

// Of those rounds, the ones the backend reports it launched a sequence at a time on the sequences' own state (the
// generic layers do; the fused ones launch once for every sequence's rows): -1 where its report does not say.
inline long shared_rounds_by_sequence(const std::string& log) {
  return reported_before(log, " of them a launch a sequence");
}

// The DSpark drafting the backend reports of those rounds: the sequences that drafted together (-1 where its report
// does not say); whether they are a test's tally of the rounds it launched (as), and the two side by side for a
// check's name (counts).
struct DraftsReported {
  long drafted = -1;
  bool as(const DraftTally& t) const { return t.seqs > 0 && drafted == t.seqs; }
  std::string counts(const DraftTally& t) const {
    return std::to_string(drafted) + " sequences reported; " + std::to_string(t.seqs) + " in the " +
           std::to_string(t.rounds) + " rounds launched";
  }
};
inline DraftsReported drafting_reported(const std::string& log) {
  return {reported_before(log, " drafting sequences")};
}

// The rounds of several sequences a model launched from a graph, and the graphs it captured for them, by the
// backend's report as its model closes (verbose): -1 where it says neither.
inline std::pair<long, long> shared_rounds_graphs(const std::string& log) {
  return {reported_before(log, " of them from the "), reported_before(log, " graphs captured")};
}

// Rounds of several sequences whose members change from round to round (launch_batch): each round a seeded choice
// of the sequences that run it together (two of them to all), their order, the plan each runs it by (plain decoding
// or a drafter's width, FLYX_MAX_ROWS rows in all at most), and of the others the ones that run a round alone
// meanwhile.  Every sequence gets, round after round, the ring entry the same rounds give its twin, whose rounds all
// run alone, and ends in its twin's state (a checkpoint's bytes).  widths: the plans to choose among, by their
// drafts (Engine::widths), plain decoding (0) among them.  fixed: instead, every round's sequences run these widths
// (as many sequences as widths, so the rows are the same round after round), the sequence at the lowest address
// always among them (the backend's lead: its buffers hold the rows), the others and the order still by the seed.
// led (with fixed): the lead is a sequence like the others, in some rounds and out of others, and each sequence's
// count of the rounds it led (the lowest address among the round's) is written there.  Returns the rounds launched
// together.
inline int mixed_rounds(Engine* e, const std::vector<std::vector<int32_t>>& prompts, const std::vector<int>& widths,
                        const std::string& what, int rounds, uint32_t seed, const std::vector<int>& fixed = {},
                        std::vector<int>* led = nullptr) {
  const auto* api = e->api();
  const size_t n = prompts.size();
  auto must = [&](bool ok, const char* at) {
    if (!ok) throw std::runtime_error(what + ": " + at + ": " + api->last_error());
  };
  std::vector<flyx_plan*> plan_of;
  for (const int w : widths) plan_of.push_back(round_plan_of(*e, w));
  const flyx_gen_params seeded = seeded_params(11);
  struct Seq {
    std::unique_ptr<Session> s;
    int position = 0;
    int32_t next = 0;
    flyx_gen_params g{};
  };
  std::vector<Seq> alone(n), together(n);
  for (size_t i = 0; i < n; ++i)
    for (Seq* q : {&alone[i], &together[i]}) {
      q->g = i % 3 == 2 ? seeded : greedy_params();  // every third sequence samples, with its seed
      q->s = prompted_session(e, prompts[i], q->g, what, &q->position, &q->next);
    }
  size_t lead = 0;  // the sequence at the lowest address
  for (size_t i = 1; i < n; ++i)
    if (std::less<const flyx_seq*>()(together[i].s->seq(), together[lead].s->seq())) lead = i;
  std::mt19937 rng(seed);
  auto pick = [&](uint32_t below) { return uint32_t(rng() % below); };
  if (led) led->assign(n, 0);
  int launched = 0, same = 0, total = 0;
  for (int r = 0; r < rounds; ++r) {
    // The round's sequences, in the order they are given: the first `shared` of a shuffle together, of the rest
    // every other one alone.
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    for (size_t i = n; i > 1; --i) std::swap(order[i - 1], order[pick(uint32_t(i))]);
    const size_t shared = fixed.empty() ? 2 + pick(uint32_t(n - 1)) : fixed.size();
    if (!fixed.empty() && !led)  // the lead among the round's sequences, at a place of the seed's
      std::swap(*std::find(order.begin(), order.end(), lead), order[pick(uint32_t(shared))]);
    std::vector<size_t> who;       // the sequences that run this round
    std::vector<flyx_plan*> plan;  // each one's plan
    int rows = 0;
    for (size_t k = 0; k < n; ++k) {
      if (k >= shared && pick(2) == 0) continue;  // (idle this round)
      if (k < shared && !fixed.empty()) {
        who.push_back(order[k]);
        plan.push_back(round_plan_of(*e, fixed[k]));
        continue;
      }
      size_t w = pick(uint32_t(widths.size()));
      // Together: FLYX_MAX_ROWS rows at most, a row for each of the sequences still to come.
      while (k < shared && rows + widths[w] + 1 + int(shared - k - 1) > FLYX_MAX_ROWS)
        w = pick(uint32_t(widths.size()));  // (plain decoding, among the widths, always fits)
      if (k < shared) rows += widths[w] + 1;
      who.push_back(order[k]);
      plan.push_back(plan_of[w]);
    }
    std::vector<flyx_round_result> a(who.size()), b(who.size());
    for (size_t k = 0; k < who.size(); ++k) {
      const DecodeHome home(e, *alone[who[k]].s, what);
      must(api->launch(plan[k], alone[who[k]].s->seq(), &alone[who[k]].g) == 0 &&
               api->read(alone[who[k]].s->seq(), &a[k]) == 0,
           "a round alone");
    }
    std::vector<flyx_seq*> seqs;
    std::vector<const flyx_gen_params*> gens;
    for (size_t k = 0; k < shared; ++k) {
      seqs.push_back(together[who[k]].s->seq());
      gens.push_back(&together[who[k]].g);
    }
    if (led) {
      size_t first = 0;
      for (size_t k = 1; k < shared; ++k)
        if (std::less<const flyx_seq*>()(seqs[k], seqs[first])) first = k;
      ++(*led)[who[first]];
    }
    // The decode homes of all the round's sequences in one publication, the ones together first and in the call's
    // order: the others' rounds alone then go out while the shared round is in flight.
    std::vector<Session*> sessions;
    for (const size_t i : who) sessions.push_back(together[i].s.get());
    const DecodeHome home(e, sessions.data(), sessions.size(), what);
    must(api->launch_batch(plan.data(), seqs.data(), gens.data(), int32_t(shared)) == 0, "launch_batch");
    tally_drafts(e, plan.data(), shared);
    ++launched;
    for (size_t k = shared; k < who.size(); ++k)
      must(api->launch(plan[k], together[who[k]].s->seq(), &together[who[k]].g) == 0, "a round alone, meanwhile");
    for (size_t k = 0; k < who.size(); ++k) must(api->read(together[who[k]].s->seq(), &b[k]) == 0, "a round's entry");
    for (size_t k = 0; k < who.size(); ++k, ++total) {
      const flyx_round_result &x = a[k], &y = b[k];
      same += same_entry(x, y);
      const std::pair<Seq*, const flyx_round_result*> ends[2] = {{&alone[who[k]], &x}, {&together[who[k]], &y}};
      for (const auto& [q, res] : ends) {
        q->position = res->position;
        if (res->n_tokens > 0) q->next = res->tokens[res->n_tokens - 1];
      }
    }
  }
  int states = 0;
  for (size_t i = 0; i < n; ++i) {
    std::vector<uint8_t> x, y;
    const int px = saved_state(api, alone[i].s->seq(), &x), py = saved_state(api, together[i].s->seq(), &y);
    must(px >= 0 && py >= 0, "a checkpoint's bytes");
    states += px == py && x == y;
  }
  check(total > 0 && same == total,
        what + ": each sequence gets what it gets alone (" + std::to_string(same) + " of " + std::to_string(total) +
            " ring entries over " + std::to_string(launched) + " rounds)");
  check(states == int(n), what + ": each sequence's state is the one its rounds alone leave (" +
                              std::to_string(states) + " of " + std::to_string(n) + " checkpoints, byte for byte)");
  return launched;
}

// Rounds of several sequences in flight together, as a scheduler keeps two rounds of a session in flight: the
// sequences in groups of `group` (launch_batch a group), every group's round launched `depth` times over before an
// entry is read, then each sequence's entries read in the order its rounds were launched.  Each sequence gets the
// entries the same rounds give its twin, launched alone as many at a time, and ends in its twin's state (a
// checkpoint's bytes).  The members run plain decoding or a drafter's width, by requests without drafts of their
// own.  With more rounds in flight than the round's tables have copies in host memory (BatchRounds::kSeqSlots), a
// launch waits for the copy it takes to have gone to the device.  Returns the rounds launched together.
inline int rounds_in_flight(Engine* e, const std::vector<RoundMember>& members, size_t group, int depth,
                            const std::string& what, int steps) {
  const auto* api = e->api();
  const size_t n = members.size();
  auto must = [&](bool ok, const char* at) {
    if (!ok) throw std::runtime_error(what + ": " + at + ": " + api->last_error());
  };
  struct Seq {
    std::unique_ptr<Session> s;
    int position = 0;
    int32_t next = 0;
  };
  std::vector<Seq> alone(n), together(n);
  std::vector<Session*> sessions(n);  // the sessions of the sequences that run together
  for (size_t i = 0; i < n; ++i) {
    for (Seq* q : {&alone[i], &together[i]})
      q->s = prompted_session(e, members[i].prompt, members[i].g, what, &q->position, &q->next, false,
                              members[i].placed);
    sessions[i] = together[i].s.get();
  }
  int launched = 0, same = 0, total = 0;
  for (int step = 0; step < steps; ++step) {
    for (size_t i = 0; i < n; ++i) {
      const DecodeHome home(e, *alone[i].s, what);  // (once for its `depth` rounds, which are in flight together)
      for (int d = 0; d < depth; ++d)
        must(api->launch(members[i].plan, alone[i].s->seq(), &members[i].g) == 0, "a round alone");
    }
    // Every sequence's decode home in one publication for all the step's rounds.  A home published again between them
    // publishes nothing where the allocator holds it active (as the comment on DecodeHome has it); one that follows
    // another sequence's and is not held reaches the backend and waits for its own sequence's round in flight
    // (DecodeHome), and no two rounds of that sequence are out at once.  What this helper holds the sequences to is
    // their entries and their checkpoints' bytes against their twins'; that the rounds were in flight together, and
    // ran their rows together, it does not check: the second is its caller's, by the backend's report against the
    // count returned.
    const DecodeHome home(e, sessions.data(), n, what);
    for (int d = 0; d < depth; ++d)
      for (size_t at = 0; at < n; at += group) {
        std::vector<flyx_plan*> plans;
        std::vector<flyx_seq*> seqs;
        std::vector<const flyx_gen_params*> gens;
        for (size_t i = at; i < std::min(n, at + group); ++i) {
          plans.push_back(members[i].plan);
          seqs.push_back(together[i].s->seq());
          gens.push_back(&members[i].g);
        }
        must(api->launch_batch(plans.data(), seqs.data(), gens.data(), int32_t(seqs.size())) == 0, "launch_batch");
        tally_drafts(e, plans.data(), plans.size());
        ++launched;
      }
    for (int d = 0; d < depth; ++d)
      for (size_t i = 0; i < n; ++i, ++total) {
        flyx_round_result x{}, y{};
        must(api->read(alone[i].s->seq(), &x) == 0 && api->read(together[i].s->seq(), &y) == 0, "a round's entry");
        same += same_entry(x, y);
      }
  }
  int states = 0;
  for (size_t i = 0; i < n; ++i) {
    std::vector<uint8_t> x, y;
    const int px = saved_state(api, alone[i].s->seq(), &x), py = saved_state(api, together[i].s->seq(), &y);
    must(px >= 0 && py >= 0, "a checkpoint's bytes");
    states += px == py && x == y;
  }
  check(total > 0 && same == total,
        what + ": each sequence gets what it gets alone (" + std::to_string(same) + " of " + std::to_string(total) +
            " ring entries, " + std::to_string(launched) + " rounds of several sequences)");
  check(states == int(n), what + ": each sequence's state is the one its rounds alone leave (" +
                              std::to_string(states) + " of " + std::to_string(n) + " checkpoints, byte for byte)");
  return launched;
}

}  // namespace flyx::test

using flyx::test::RoundMember;
using flyx::test::greedy_params;
using flyx::test::sampled_params;
using flyx::test::seeded_params;
using flyx::test::seeded_prompt;
using flyx::test::round_plan_of;
using flyx::test::lookup_plan_of;
using flyx::test::same_entry;
using flyx::test::same_round;
using flyx::test::DecodeHome;
using flyx::test::prompt_passes;
using flyx::test::prompted_session;
using flyx::test::reported_before;
using flyx::test::DraftTally;
using flyx::test::g_draft_tally;
using flyx::test::tally_drafts;
using flyx::test::plain_reply;
using flyx::test::TwinRounds;
using flyx::test::TwinTally;
using flyx::test::twin_rounds;
using flyx::test::shared_rounds;
using flyx::test::own_head_after_shared;
using flyx::test::shared_rounds_reported;
using flyx::test::shared_rounds_rows;
using flyx::test::shared_rounds_by_sequence;
using flyx::test::DraftsReported;
using flyx::test::drafting_reported;
using flyx::test::shared_rounds_graphs;
using flyx::test::mixed_rounds;
using flyx::test::rounds_in_flight;
