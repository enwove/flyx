// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Rounds of several sequences (flyx_backend_api::launch_batch) on the CUDA backend linked into a test's program: what
// the tests that hold such rounds to the backend's own structures have in common (wide_batch_test.cpp: more than
// FLYX_MAX_ROWS rows in all; round_seqs_test.cpp: one launch for a round's sequences on run_batch's own blocks;
// eagle4_batch_test.cpp: sequences that draft EAGLE-4 chains).  A model file and the engine that opens it (ModelCase,
// load); the model's own count of the rounds whose rows it ran together (Shared, shared_of, counted); a round's
// members and their rounds by the driver of such rounds (tests/common/shared_rounds.h: twin_rounds), each sequence
// held to its twin and to plain decoding, the model to that count (Member, Rounds, batch_rounds); and the kernels a
// part of a round launches, counted on the graph that records them (recorded, recorded_kernels).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/backend.h"
#include "core/exec/engine.h"
#include "tests/common/shared_rounds.h"

extern "C" const flyx_backend_api* flyx_backend_get_api(void);

namespace flyx::test {

// A model file and how its engine opens it.
struct ModelCase {
  std::string what;
  std::string file;                 // in the tiny models' directory
  std::string drafter = "none";     // EngineOptions::drafter
  std::string drafter_file{};       // EngineOptions::drafter_files' one, beside the file ("": the file's own drafter)
  std::string activations{};        // EngineOptions::activations ("": as the file has it)
  std::string options{};            // the backend's options ("": none), after those of load's caller
  std::string lora{};               // EngineOptions::lora_file, a directory beside the file ("": none)
  int kv = FLYX_KV_16;              // EngineOptions::kv
  std::string kv_method = "exact";  // EngineOptions::kv_method
  bool host = false;                // its sessions' K/V in host memory (EngineOptions::kv_gpu = 0)
};

// The engine of a model file on the CUDA backend linked into the program, by the backend options `ahead` (a test's own
// for the models it opens; "": none) and then the case's, with lookup rounds and its drafter's chains, neither draft
// trees nor adaptive widths.
inline std::unique_ptr<Engine> load(const std::string& dir, const ModelCase& c, const std::string& ahead = {}) {
  EngineOptions opt;
  opt.backend = "cuda";
  opt.backend_options = ahead.empty() || c.options.empty() ? ahead + c.options : ahead + "," + c.options;
  opt.activations = c.activations;
  if (!c.lora.empty()) opt.lora_file = dir + "/" + c.lora;
  opt.max_ctx = 512;
  opt.prefill_chunk = 16;
  opt.kv = c.kv;
  opt.kv_gpu = c.host ? 0 : -1;
  opt.kv_ram = c.host ? 1'000'000'000 : 0;
  opt.kv_method = c.kv_method;
  opt.speculative = true;
  opt.drafter = c.drafter;
  if (!c.drafter_file.empty()) opt.drafter_files = {dir + "/" + c.drafter_file};
  opt.lookup = opt.lookup_given = true;
  opt.draft_trees = false;
  opt.draft_trees_given = true;
  opt.adaptive = false;
  opt.adaptive_given = true;
  auto e = std::make_unique<Engine>();
  std::string err;
  if (!e->load(dir + "/" + c.file, opt, &err)) throw std::runtime_error(c.what + ": load: " + err);
  if (e->api() != flyx_backend_get_api())
    throw std::runtime_error(c.what + ": the engine took another CUDA backend than the one linked into this test");
  return e;
}

// What a model counts of its rounds of several sequences whose rows it ran together: the rounds, their rows, and the
// rounds it launched from a graph.
struct Shared {
  long rounds = 0, rows = 0, graphed = 0;
};

inline Shared shared_of(Engine* e) {
  const cuda::BatchRounds* B = e->bmodel()->batch.get();
  return B ? Shared{B->launched, B->rows, B->graphed} : Shared{};
}

// The model's count, from `before` to `after`, of `batches` batches of `rows` rows each, the same sequences and plans
// every time.  together: it ran every batch's rows together, and rounds of them from the batch's graph where they
// came BatchRounds::kGraphWarmHits times and more (the launch that captures it); else it ran none so, each batch one
// sequence after the other.
inline void counted(const Shared& before, const Shared& after, int batches, int rows, bool together,
                    const std::string& what) {
  const long ran = after.rounds - before.rounds, ran_rows = after.rows - before.rows;
  const long graphed = after.graphed - before.graphed;
  if (together)
    check(ran == batches && ran_rows == long(batches) * rows &&
              (batches < int(cuda::BatchRounds::kGraphWarmHits) || graphed > 0),
          what + ": the model ran each round's " + std::to_string(rows) + " rows together (" + std::to_string(ran) +
              " of " + std::to_string(batches) + " rounds, " + std::to_string(ran_rows) + " rows; " +
              std::to_string(graphed) + " of the rounds from a graph)");
  else
    check(ran == 0, what + ": the model ran each round's sequences one after the other (" + std::to_string(ran) +
                        " rounds with their rows together)");
}

// A sequence of a round: its prompt and its round's drafts: given (a lookup round: plain decoding's own tokens by its
// request, one in five changed), else the engine's drafter's (0: plain decoding); its request.  masked: each round's
// first row chooses among the even tokens only.  oracle: its drafter drafts plain decoding's tokens by its request,
// one in seven changed (its rounds accept runs of drafts, where a tiny drafter's own are mostly rejected).  placed:
// the plan its sessions are made by (where their K/V lie); null: the engine's own.
struct Member {
  std::vector<int32_t> prompt;
  int drafts = 0;
  bool given = false;
  flyx_gen_params g = greedy_params();
  bool masked = false;
  bool oracle = false;
  const plan::SessionPlan* placed = nullptr;
};

// How the members' rounds go out.
struct Rounds {
  int rounds = 12;
  // Every own_every-th round each sequence launches by itself, on its own fused layers, between the rounds with the
  // others (0: none).
  int own_every = 0;
  // The model runs each batch's rows together; else one sequence after the other.
  bool together = true;
  // Not empty: the backend refuses every batch, its error naming this, and each sequence then launches its round by
  // itself.
  std::string refused{};
};

// The members' rounds (how), by the driver the tests of such rounds share (twin_rounds): each round a batch of all of
// them (launch_batch), each by its own plan and request, and before it the same round of each one's twin alone.
// Every sequence gets, round after round, its twin's ring entry (tokens, drafts, accepted count, position, stop) and,
// of a round without a drafter, every row of the head's logits, bit for bit; at the end the bytes of its checkpoint
// are its twin's.  All it says is plain decoding's by its request, the request's limit left out (a round of several
// rows may end past the limit, where plain decoding under it has stopped), and once stopped it gets no token in the
// rounds after.  The model's count says it ran each batch's rows together, or as `how` says otherwise.
inline void batch_rounds(Engine* e, const std::vector<Member>& members, const Rounds& how, const std::string& what) {
  const auto* api = e->api();
  const size_t n = members.size();
  const size_t V = size_t(e->model().desc().vocab);
  auto must = [&](bool ok, const char* at) {
    if (!ok) throw std::runtime_error(what + ": " + at + ": " + api->last_error());
  };
  auto of = [](long x, long y) { return std::to_string(x) + " of " + std::to_string(y); };
  // Each member with its plan, and with plain decoding by its request without the request's limit (a round of one row
  // after the other, as many as its rounds' rows: all it can say): the tokens from the one its prompt's end chooses
  // on, which its lookup rounds are given as drafts and its oracle drafts.
  std::vector<RoundMember> twins;
  int rows = 0;
  bool accepts = false, stops = false;
  bool scores = false;  // a member's rounds have no drafter: its rows of the head's logits are read (head_rows)
  for (const Member& mb : members) {
    flyx_gen_params g = mb.g;
    g.limit = 0;
    twins.push_back({mb.prompt, mb.given ? lookup_plan_of(*e, mb.drafts) : round_plan_of(*e, mb.drafts),
                     mb.given ? mb.drafts : 0, mb.g, mb.masked, mb.oracle,
                     plain_reply(e, mb.prompt, g, mb.masked, how.rounds * (mb.drafts + 1), what, mb.placed),
                     mb.placed});
    rows += mb.drafts + 1;
    accepts = accepts || mb.given || mb.oracle;
    stops = stops || mb.g.limit > 0;
    scores = scores || mb.given || mb.drafts == 0;
  }
  // A sequence's rows of its last round's logits as the ABI reads them (its first FLYX_MAX_ROWS), where the round
  // has no drafter and the sequence had not stopped before it (`ended`: a stopped sequence's rows are no round's).
  std::vector<bool> ended(n, false);
  auto head_rows = [&](flyx_seq* s, size_t i, std::vector<float>* out) {
    const bool reads = !ended[i] && (members[i].given || members[i].drafts == 0);
    const int count = reads ? std::min(members[i].drafts + 1, FLYX_MAX_ROWS) : 0;
    out->assign(size_t(count) * V, 0.f);
    for (int row = 0; row < count; ++row)
      must(api->logits(s, row, out->data() + size_t(row) * V) == 0, "a round's logits");
  };
  std::vector<std::vector<float>> la(n), lb(n);  // a round's rows: the twin's, the sequence's
  int refusals = 0, idle = 0, scored = 0, scored_same = 0;
  int late = 0;  // the tokens of a sequence's rounds after the one that stopped it
  TwinRounds twin;
  twin.rounds = how.rounds;
  twin.own_every = how.own_every;
  twin.read = [&](size_t i, bool alone, flyx_seq* s) { head_rows(s, i, alone ? &la[i] : &lb[i]); };
  twin.round = [&](size_t i, flyx_seq*, const flyx_round_result&, flyx_seq*, const flyx_round_result& b) {
    if (ended[i]) late += b.n_tokens;
    for (size_t row = 0; row * V < la[i].size(); ++row, ++scored)
      scored_same += std::memcmp(la[i].data() + row * V, lb[i].data() + row * V, V * sizeof(float)) == 0;
    ended[i] = b.stopped != 0;
  };
  if (!how.refused.empty())  // (nothing of a refused batch is out: each sequence then launches its round by itself)
    twin.refused = [&](const std::string& error, const std::vector<flyx_seq*>& seqs) {
      refusals += error.find(how.refused) != std::string::npos;
      bool pending = false;
      for (const flyx_seq* s : seqs) pending = pending || !s->pending.empty();
      idle += !pending;
    };
  std::vector<std::vector<int32_t>> said;
  const Shared before = shared_of(e);
  const TwinTally t = twin_rounds(e, twins, twin, what, &said);
  const Shared after = shared_of(e);
  int held = 0, held_same = 0;
  for (size_t i = 0; i < n; ++i) {
    // (a lookup round's mask is its first row's alone, plain decoding's every token's: not held to it)
    if (members[i].masked && members[i].drafts > 0) continue;
    ++held;
    // All it said: a round of several rows ends past the request's limit where its drafts are accepted past it (the
    // reply ends after the round, ops/sampling/sampling.h reply_ends), and those tokens too are the ones plain
    // decoding gives without the limit.
    const std::vector<int32_t>& plain = twins[i].reply;
    held_same += said[i].size() <= plain.size() && std::equal(said[i].begin(), said[i].end(), plain.begin());
  }
  check(t.total > 0 && t.same == t.total && (!accepts || t.accepted > 0) && (!stops || t.stopped > 0),
        what + ": each sequence gets what its rounds alone give it (" + of(t.same, t.total) + " ring entries, " +
            std::to_string(t.accepted) + " drafts accepted, " + std::to_string(t.stopped) + " of a stopped sequence)");
  if (scores)
    check(scored > 0 && scored_same == scored,
          what + ": every row of the head's logits of a round without a drafter is, bit for bit, the row of the "
                 "sequence's round alone (" + of(scored_same, scored) + " rows)");
  check(t.states == int(n), what + ": each sequence's state is the one its rounds alone leave (" +
                                of(t.states, long(n)) + " checkpoints, byte for byte)");
  check(held_same == held && late == 0,
        what + ": all a sequence said is plain decoding's by its request, a limit of its left out (" +
            of(held_same, held) + " sequences), and once stopped it says nothing in the rounds after (" +
            std::to_string(late) + " tokens)");
  if (!how.refused.empty())
    check(refusals == t.launched && idle == t.launched && after.rounds == before.rounds,
          what + ": every batch is refused before a round of it went out (" + of(refusals, t.launched) +
              " refused naming " + how.refused + ", " + of(idle, t.launched) +
              " with nothing of a sequence's to read)");
  else
    counted(before, after, t.launched, rows, how.together, what);
}

// The kernels `launches` puts on the stream of a round (the round as cuda::batch_pass builds it): those of the graph
// that records them, as the backend counts a graph's (cuda::graph_size).  They are captured: nothing of them runs.
template <class F>
int recorded(const cuda::BatchPass& bp, F&& launches) {
  const cudaStream_t st = bp.v.L.st;
  cudaGraph_t g = nullptr;
  CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  try {
    launches();
  } catch (...) {
    cudaStreamEndCapture(st, &g);
    if (g) cudaGraphDestroy(g);
    throw;
  }
  CK(cudaStreamEndCapture(st, &g));
  const size_t kernels = cuda::graph_size(g, bp.seq[0].s->m->graph_prices).kernels;
  CK(cudaGraphDestroy(g));
  return int(kernels);
}

// The kernels a part of a round launches (cuda::run_batch).
inline int recorded_kernels(const cuda::BatchPass& bp, cuda::BatchPart part) {
  return recorded(bp, [&] { cuda::run_batch(bp, part); });
}

}  // namespace flyx::test

using flyx::test::ModelCase;
using flyx::test::load;
using flyx::test::Shared;
using flyx::test::shared_of;
using flyx::test::counted;
using flyx::test::Member;
using flyx::test::Rounds;
using flyx::test::batch_rounds;
using flyx::test::recorded;
using flyx::test::recorded_kernels;
