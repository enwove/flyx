// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Rounds of several sequences of more than FLYX_MAX_ROWS rows in all (flyx_backend_api::launch_batch on a model with
// wide rows, the backend option wide=1: up to FLYX_MAX_WIDE_ROWS rows, each sequence's own round FLYX_MAX_ROWS at
// most), on the CUDA backend linked into this program: the model's own count of the rounds whose rows it ran together
// is read from its structures (BatchRounds).
//   - Every sequence gets, round after round, what its twin gets, which runs the same rounds alone: its ring entry
//     (tokens, drafts, accepted count, position, stop), every row of the head's logits of a round without a drafter,
//     bit for bit (numerics.md: R), and at the end the bytes of its checkpoint.  All it says is plain decoding's by
//     its request, the request's limit left out (a round of several rows may end past the limit, where plain decoding
//     under it has stopped), and once stopped it gets no token in the rounds after.
//   - The model's count says each batch's rows ran together, and of a batch launched twelve times that rounds came
//     from its graph (BatchRounds::kGraphWarmHits; every model here has a graph that takes its batches).
//   - Every model without a drafter: lookup rounds of 7 and 3 beside two plain ones (14 rows, as on any model); of
//     15, 7, 7 and 3 beside a plain one (37 rows), every fourth round each sequence's own launch between the rounds
//     with the others; four of 15 (64 rows, the most).  Their requests are greedy, sample by a seed, carry a presence
//     penalty, stop at a limit part way (and stay in the rounds after that), and choose each round's first token
//     under a mask.
//   - Every model with a drafter (its narrowest chain is one draft or three): that chain and its widest of 7 drafts
//     at most beside a lookup round of 3 and a plain one (15 rows or 17); those chains, some drafting by an oracle
//     (drafts accepted), beside lookup rounds of 15 and 7 and a plain one (43 rows or 45), every fourth round each
//     sequence's own; sixteen sequences that all draft their narrowest chain (32 rows or 64); and five sequences'
//     rounds launched again while the rounds before are unread, two a sequence in flight (27 rows or 29,
//     rounds_in_flight).
//   - The tiny Qwen3, the tiny Qwen3.5's NVFP4 copy and the tiny Gemma 4's NVFP4 copy besides (ModelCase::every):
//     sixteen sequences, three of them lookup rounds of 15 (61 rows).  Two sequences whose own rounds are 32 rows run
//     one after the other, each what it is alone, its tokens plain decoding's.  A batch of more rows than any round
//     holds (80), or of more sequences than a round's tables (17), is refused before any sequence's round went out:
//     nothing is pending, and the rounds launched one by one after it are the twins'.
// The models: bf16 linears (the tiny Qwen3), NVFP4 linears (the tiny Llama's NVFP4 copy), packed GGML blocks with
// inputs in 8 bits (a tiny Qwen3 of Q8_0 blocks; with the MLP's gate|up and down as one exact SwiGLU the tiny Qwen3 of
// Q4_K blocks, and the Q8_0 one under moe_situ=exact), a gated delta net beside attention (the tiny Qwen3.5, its NVFP4
// copy and the one of 128-wide heads), experts beside attention (the tiny gpt-oss at gpt-oss's head dimension), Gemma
// 4 (the tiny Gemma 4 E, the tiny Gemma 4's NVFP4 copy, whose MLPs' down projections read a K that is no multiple of
// 64, and the tiny Gemma 4 MoE), drafters drafting (the tiny Qwen3.5's MTP layer and its DFlash2 drafter, EAGLE-4
// beside bf16 linears and beside NVFP4 ones, DSpine, DFlash, a DFlash2 drafter of blocks of 8 whose chains are drafted
// in groups, Gemma 4's assistant on the tiny Gemma 4 E and on the NVFP4 copy), and adapters beside the linears (a
// PEFT adapter on the tiny Qwen3.5's attention, MLP and gated delta nets; the tiny Llama's NVFP4 copy with the file's
// own).  A head of packed blocks with binary16 inputs scores 16 rows at a time (wide_head_test.cpp): its model's
// rounds of several sequences hold FLYX_MAX_ROWS rows in all, and a batch of more runs one sequence after the other,
// each what it is alone.  So do an NVFP4 model's without the wide option, whether or not its sequences' own rounds
// are wide (default_rounds, the tiny Qwen3.5's NVFP4 copy).  Each model's backend says those rows
// (flyx_backend_api::batch_rows), and its engine plans by them.
//   wide_batch_test <the tiny models' directory>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/backend.h"
#include "core/exec/engine.h"
#include "tests/common/shared_rounds.h"

extern "C" const flyx_backend_api* flyx_backend_get_api(void);

using namespace flyx;

namespace {

// A model file and how its engines open it; the rows its rounds of several sequences hold in all.
struct ModelCase {
  std::string what;
  std::string file;                // in the tiny models' directory
  std::string drafter = "none";    // EngineOptions::drafter
  std::string drafter_file{};      // EngineOptions::drafter_files' one, beside the file ("": the file's own drafter)
  std::string activations{};       // EngineOptions::activations ("": as the file has it)
  std::string options = "wide=1";  // EngineOptions::backend_options
  std::string lora{};              // EngineOptions::lora_file, a directory beside the file ("": none)
  int batch_rows = FLYX_MAX_WIDE_ROWS;
  // The batches of sixteen sequences, of sequences whose own rounds are wide, and the refused ones too (model_rounds).
  bool every = false;
};

// A sequence of a round: its prompt and its round's drafts: given (a lookup round: plain decoding's own tokens by its
// request, one in five changed), else the engine's drafter's (0: plain decoding); its request.  masked: each round's
// first row chooses among the even tokens only.  oracle: its drafter drafts plain decoding's tokens by its request,
// one in seven changed (its rounds accept runs of drafts, where a tiny drafter's own are mostly rejected).
struct Member {
  std::vector<int32_t> prompt;
  int drafts = 0;
  bool given = false;
  flyx_gen_params g = greedy_params();
  bool masked = false;
  bool oracle = false;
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

// What a model counts of its rounds of several sequences whose rows it ran together: the rounds, their rows, and the
// rounds it launched from a graph.
struct Shared {
  long rounds = 0, rows = 0, graphed = 0;
};

Shared shared_of(Engine* e) {
  const cuda::BatchRounds* B = e->bmodel()->batch.get();
  return B ? Shared{B->launched, B->rows, B->graphed} : Shared{};
}

// The model's count, from `before` to `after`, of `batches` batches of `rows` rows each, the same sequences and plans
// every time.  together: it ran every batch's rows together, and rounds of them from the batch's graph where they
// came BatchRounds::kGraphWarmHits times and more (the launch that captures it); else it ran none so, each batch one
// sequence after the other.
void counted(const Shared& before, const Shared& after, int batches, int rows, bool together,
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

// The engine of a model file on the CUDA backend linked into this program, by the case's backend options (wide rows),
// with lookup rounds and the drafter's chains; its K/V binary16 on the device, every position read.
std::unique_ptr<Engine> load(const std::string& dir, const ModelCase& c) {
  EngineOptions opt;
  opt.backend = "cuda";
  opt.backend_options = c.options;
  opt.activations = c.activations;
  if (!c.lora.empty()) opt.lora_file = dir + "/" + c.lora;
  opt.max_ctx = 512;
  opt.prefill_chunk = 16;
  opt.kv = FLYX_KV_16;
  opt.kv_ram = 0;
  opt.kv_method = "exact";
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

// The members' rounds (how): each round a batch of all of them (launch_batch), each by its own plan and request, and
// before it the same round of each one's twin alone.  What the header says of a sequence and its twin, of plain
// decoding, and of the model's count of the rounds whose rows it ran together.
void batch_rounds(Engine* e, const std::vector<Member>& members, const Rounds& how, const std::string& what) {
  const auto* api = e->api();
  const size_t n = members.size();
  const size_t V = size_t(e->model().desc().vocab);
  auto must = [&](bool ok, const char* at) {
    if (!ok) throw std::runtime_error(what + ": " + at + ": " + api->last_error());
  };
  auto of = [](long x, long y) { return std::to_string(x) + " of " + std::to_string(y); };
  flyx_plan* plain_plan = round_plan_of(*e, 0);
  // Each member's plan and mask, and plain decoding by its request without the request's limit (a round of one row
  // after the other, as many as its rounds' rows: all it can say): the tokens from the one its prompt's end chooses
  // on, which its lookup rounds are given as drafts and its oracle drafts.
  std::vector<flyx_plan*> plans(n);
  std::vector<std::vector<uint32_t>> mask(n);
  std::vector<std::vector<int32_t>> plain(n), oracle(n);
  int rows = 0;
  bool accepts = false, stops = false;
  bool scores = false;  // a member's rounds have no drafter: its rows of the head's logits are read (head_rows)
  for (size_t i = 0; i < n; ++i) {
    const Member& mb = members[i];
    plans[i] = mb.given ? lookup_plan_of(*e, mb.drafts) : round_plan_of(*e, mb.drafts);
    rows += mb.drafts + 1;
    accepts = accepts || mb.given || mb.oracle;
    stops = stops || mb.g.limit > 0;
    scores = scores || mb.given || mb.drafts == 0;
    if (mb.masked) mask[i].assign((V + 31) / 32, 0x55555555u);
    flyx_gen_params g = mb.g;
    g.limit = 0;
    int position = 0;
    int32_t first = 0;
    auto s = prompted_session(e, mb.prompt, g, what, &position, &first);
    plain[i].push_back(first);
    if (mb.masked) g.mask = mask[i].data();
    for (int t = 0; t < how.rounds * (mb.drafts + 1); ++t) {
      flyx_round_result r{};
      const DecodeHome home(e, *s, what);
      must(api->launch(plain_plan, s->seq(), &g) == 0 && api->read(s->seq(), &r) == 0, "a plain round");
      plain[i].insert(plain[i].end(), r.tokens, r.tokens + r.n_tokens);
    }
    if (!mb.oracle) continue;
    oracle[i] = mb.prompt;  // a draft for position p is oracle[p]
    for (const int32_t t : plain[i]) oracle[i].push_back(oracle[i].size() % 7 == 3 ? (t + 1) % 240 : t);
  }
  struct Seq {
    std::unique_ptr<Session> s;
    int position = 0;
    std::vector<int32_t> drafts;  // a lookup round's
  };
  std::vector<Seq> alone(n), with(n);
  std::vector<flyx_seq*> seqs(n);
  std::vector<Session*> sessions(n);  // seqs' sessions: a batch's decode homes are theirs, in its order
  std::vector<std::vector<int32_t>> said(n);
  for (size_t i = 0; i < n; ++i) {
    for (Seq* q : {&alone[i], &with[i]}) {
      int32_t first = 0;
      q->s = prompted_session(e, members[i].prompt, members[i].g, what, &q->position, &first);
      if (members[i].oracle)
        must(api->set_oracle(q->s->seq(), oracle[i].data(), int32_t(oracle[i].size())) == 0, "set_oracle");
      if (q == &with[i]) said[i].push_back(first);
    }
    seqs[i] = with[i].s->seq();
    sessions[i] = with[i].s.get();
  }
  auto params = [&](Seq& q, size_t i) {
    flyx_gen_params g = members[i].g;
    if (members[i].masked) g.mask = mask[i].data();
    if (members[i].given) {
      const int P = int(members[i].prompt.size());
      q.drafts.assign(size_t(members[i].drafts), 0);
      for (int j = 0; j < members[i].drafts; ++j) {
        const int at = q.position + 1 + j;  // the position the draft is for
        const size_t k = size_t(at - P);
        const int32_t d = k < plain[i].size() ? plain[i][k] : 0;
        q.drafts[size_t(j)] = at % 5 == 2 ? (d + 1) % 240 : d;
      }
      g.drafts = q.drafts.data();
      g.n_drafts = members[i].drafts;
      g.drafts_at = q.position + 1;
    }
    return g;
  };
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
  const Shared before = shared_of(e);
  int batches = 0, refusals = 0, idle = 0, same = 0, total = 0, accepted = 0, stopped = 0, scored = 0, scored_same = 0;
  int late = 0;  // the tokens of a sequence's rounds after the one that stopped it
  for (int r = 0; r < how.rounds; ++r) {
    std::vector<flyx_gen_params> ga(n), gb(n);
    std::vector<const flyx_gen_params*> gens(n);
    std::vector<flyx_round_result> a(n), b(n);
    std::vector<std::vector<float>> la(n), lb(n);
    for (size_t i = 0; i < n; ++i) {
      ga[i] = params(alone[i], i);
      const DecodeHome home(e, *alone[i].s, what);
      must(api->launch(plans[i], alone[i].s->seq(), &ga[i]) == 0 && api->read(alone[i].s->seq(), &a[i]) == 0,
           "a round alone");
      head_rows(alone[i].s->seq(), i, &la[i]);
      gb[i] = params(with[i], i);
      gens[i] = &gb[i];
    }
    bool own = how.own_every > 0 && r % how.own_every == how.own_every - 1;
    if (!own) {
      int rc = 0;
      {
        const DecodeHome home(e, sessions.data(), n, what);
        rc = api->launch_batch(plans.data(), seqs.data(), gens.data(), int32_t(n));
      }
      ++batches;
      if (how.refused.empty()) must(rc == 0, "launch_batch");
      if (rc != 0) {  // nothing of the batch is out: each sequence launches its round by itself
        refusals += std::string(api->last_error()).find(how.refused) != std::string::npos;
        bool pending = false;
        for (size_t i = 0; i < n; ++i) pending = pending || !seqs[i]->pending.empty();
        idle += !pending;
        own = true;
      }
    }
    if (own) {
      for (size_t i = 0; i < n; ++i) {
        const DecodeHome home(e, *with[i].s, what);
        must(api->launch(plans[i], seqs[i], &gb[i]) == 0 && api->read(seqs[i], &b[i]) == 0, "a sequence's own round");
        head_rows(seqs[i], i, &lb[i]);
      }
    } else {
      for (size_t i = 0; i < n; ++i) must(api->read(seqs[i], &b[i]) == 0, "a round's entry");
      for (size_t i = 0; i < n; ++i) head_rows(seqs[i], i, &lb[i]);
    }
    for (size_t i = 0; i < n; ++i, ++total) {
      same += same_entry(a[i], b[i]);
      accepted += b[i].n_accepted;
      stopped += b[i].stopped != 0;
      if (ended[i]) late += b[i].n_tokens;
      said[i].insert(said[i].end(), b[i].tokens, b[i].tokens + b[i].n_tokens);
      alone[i].position = a[i].position;
      with[i].position = b[i].position;
      for (size_t row = 0; row * V < la[i].size(); ++row, ++scored)
        scored_same += std::memcmp(la[i].data() + row * V, lb[i].data() + row * V, V * sizeof(float)) == 0;
      ended[i] = b[i].stopped != 0;
    }
  }
  const Shared after = shared_of(e);
  // Each sequence's state after its rounds: a checkpoint of it saved, byte for byte its twin's.
  int states = 0, held = 0, held_same = 0;
  for (size_t i = 0; i < n; ++i) {
    std::vector<uint8_t> x, y;
    const int px = test::saved_state(api, alone[i].s->seq(), &x), py = test::saved_state(api, seqs[i], &y);
    must(px >= 0 && py >= 0, "a checkpoint's bytes");
    states += px == py && x == y;
    // (a lookup round's mask is its first row's alone, plain decoding's every token's: not held to it)
    if (members[i].masked && members[i].drafts > 0) continue;
    ++held;
    // All it said: a round of several rows ends past the request's limit where its drafts are accepted past it (the
    // reply ends after the round, ops/sampling/sampling.h reply_ends), and those tokens too are the ones plain
    // decoding gives without the limit.
    held_same += said[i].size() <= plain[i].size() && std::equal(said[i].begin(), said[i].end(), plain[i].begin());
  }
  check(total > 0 && same == total && (!accepts || accepted > 0) && (!stops || stopped > 0),
        what + ": each sequence gets what its rounds alone give it (" + of(same, total) + " ring entries, " +
            std::to_string(accepted) + " drafts accepted, " + std::to_string(stopped) + " of a stopped sequence)");
  if (scores)
    check(scored > 0 && scored_same == scored,
          what + ": every row of the head's logits of a round without a drafter is, bit for bit, the row of the "
                 "sequence's round alone (" + of(scored_same, scored) + " rows)");
  check(states == int(n), what + ": each sequence's state is the one its rounds alone leave (" + of(states, long(n)) +
                              " checkpoints, byte for byte)");
  check(held_same == held && late == 0,
        what + ": all a sequence said is plain decoding's by its request, a limit of its left out (" +
            of(held_same, held) + " sequences), and once stopped it says nothing in the rounds after (" +
            std::to_string(late) + " tokens)");
  if (!how.refused.empty())
    check(refusals == batches && idle == batches && after.rounds == before.rounds,
          what + ": every batch is refused before a round of it went out (" + of(refusals, batches) +
              " refused naming " + how.refused + ", " + of(idle, batches) + " with nothing of a sequence's to read)");
  else
    counted(before, after, batches, rows, how.together, what);
}

// A model's rounds of several sequences: of 16 rows and fewer, and of more; where the case says so (ModelCase::every)
// the batches of sixteen sequences, of sequences whose own rounds are wide, and the refused ones too.
void model_rounds(const std::string& dir, const ModelCase& c) {
  auto e = load(dir, c);
  const flyx_bmodel* m = e->bmodel();
  const bool wide = c.batch_rows > FLYX_MAX_ROWS;
  check(m->wide_rows == FLYX_MAX_WIDE_ROWS && m->head_once_rows == c.batch_rows,
        c.what + ": a sequence's round holds " + std::to_string(m->wide_rows) + " rows, and its head scores " +
            std::to_string(m->head_once_rows) + " at once");
  const int says = e->api()->batch_rows(e->bmodel());
  check(says == c.batch_rows && e->batch_rows() == c.batch_rows,
        c.what + ": the backend says its rounds of several sequences hold " + std::to_string(says) +
            " rows in all, and the engine plans them of " + std::to_string(e->batch_rows()));
  const std::vector<int32_t> p1 = seeded_prompt(20, 10, 7), p2 = seeded_prompt(16, 30, 11),
                             p3 = seeded_prompt(9, 50, 13), p4 = seeded_prompt(14, 70, 17),
                             p5 = seeded_prompt(18, 90, 19), p6 = seeded_prompt(12, 40, 23);
  const flyx_gen_params greedy = greedy_params(), seeded = seeded_params(7), sampled = sampled_params();
  flyx_gen_params limited = greedy, pressed = greedy;
  limited.limit = int(p3.size()) + 6;  // its prompt's tokens and 6 more
  pressed.presence_penalty = 1.5f;
  const Rounds wide_rounds{12, 0, wide}, mixed_rounds{15, 4, wide};
  if (c.drafter == "none") {
    batch_rounds(e.get(),
                 {{p1, 7, true, greedy},
                  {p2, 3, true, pressed, true},
                  {p3, 0, false, limited},
                  {p4, 0, false, sampled}},
                 Rounds{}, c.what + ": lookup rounds of 7 and 3 beside plain ones (14 rows)");
    batch_rounds(e.get(),
                 {{p1, 15, true, greedy},
                  {p2, 7, true, seeded},
                  {p3, 7, true, limited},
                  {p4, 3, true, pressed, true},
                  {p5, 0, false, sampled}},
                 mixed_rounds, c.what + ": lookup rounds of 15, 7, 7 and 3 beside a plain one (37 rows)");
    batch_rounds(e.get(),
                 {{p1, 15, true, greedy}, {p2, 15, true, seeded}, {p3, 15, true, sampled}, {p4, 15, true, greedy}},
                 wide_rounds, c.what + ": four lookup rounds of 15 (64 rows)");
  } else {
    // The drafter's narrowest chain and its widest of 7 drafts at most.
    int lo = 0, hi = 0;
    for (const int w : e->widths()) {
      if (w <= 0 || w > 7) continue;
      lo = lo == 0 ? w : std::min(lo, w);
      hi = std::max(hi, w);
    }
    if (hi == 0) throw std::runtime_error(c.what + ": no round of the drafter's drafts");
    const std::string a = std::to_string(lo), b = std::to_string(hi);
    batch_rounds(e.get(),
                 {{p1, lo, false, greedy}, {p2, hi, false, seeded}, {p3, 3, true, greedy}, {p4, 0, false, greedy}},
                 Rounds{}, c.what + ": the drafter's rounds of " + a + " and " + b + ", a lookup round of 3 and a "
                               "plain one (" + std::to_string(lo + hi + 7) + " rows)");
    batch_rounds(e.get(),
                 {{p1, hi, false, greedy, false, true},
                  {p2, lo, false, sampled},
                  {p3, hi, false, limited, false, true},
                  {p4, 15, true, greedy},
                  {p5, 7, true, seeded},
                  {p6, 0, false, pressed, true}},
                 mixed_rounds, c.what + ": the drafter's rounds of " + b + ", " + a + " and " + b + ", lookup rounds "
                                   "of 15 and 7 and a plain one (" + std::to_string(2 * hi + lo + 28) + " rows)");
    // As many sequences as a round's tables hold, and the model's rows of the narrowest chain, every one of them
    // drafting: the MTP layer's steps for all of them together, a DFlash2 block's chains in their groups (run_batch).
    const int most = std::min(FLYX_MAX_ROWS, c.batch_rows / (lo + 1));
    std::vector<Member> drafting;
    for (int i = 0; i < most; ++i)
      drafting.push_back({seeded_prompt(5 + i, 10 + 6 * i, 3 + 2 * i), lo, false, i % 5 == 4 ? seeded : greedy, false,
                          i % 3 == 0});
    batch_rounds(e.get(), drafting, Rounds{},
                 c.what + ": " + std::to_string(most) + " sequences, each the drafter's round of " + a + " (" +
                     std::to_string(most * (lo + 1)) + " rows)");
    // A batch launched again while its sequences' rounds before are unread, as a scheduler keeps two rounds of a
    // session in flight: each sequence its twin's entries and state (rounds_in_flight), the model's count as above.
    const std::vector<RoundMember> flight = {{p1, round_plan_of(*e, hi), 0, greedy},
                                             {p2, round_plan_of(*e, lo), 0, seeded},
                                             {p3, round_plan_of(*e, hi), 0, sampled},
                                             {p4, round_plan_of(*e, 0), 0, greedy},
                                             {p5, round_plan_of(*e, hi), 0, greedy}};
    const int flight_rows = 3 * hi + lo + 5;
    const std::string flying = c.what + ": the drafter's rounds of " + b + ", " + a + ", " + b + " and " + b +
                               " and a plain one (" + std::to_string(flight_rows) +
                               " rows), two rounds of every sequence in flight";
    const Shared before = shared_of(e.get());
    const int launched = rounds_in_flight(e.get(), flight, flight.size(), 2, flying, 6);
    counted(before, shared_of(e.get()), launched, flight_rows, wide, flying);
  }
  if (!c.every) return;
  // Sixteen sequences, the most a round's tables hold: three lookup rounds of 15 and thirteen plain ones.
  std::vector<Member> sixteen, eighty, seventeen;
  for (int i = 0; i < FLYX_MAX_ROWS; ++i) {
    const bool looks_up = i < 3;
    sixteen.push_back({seeded_prompt(5 + i, 10 + 6 * i, 3 + 2 * i), looks_up ? 15 : 0, looks_up,
                       i % 5 == 4 ? seeded : greedy});
  }
  batch_rounds(e.get(), sixteen, wide_rounds,
               c.what + ": sixteen sequences, three of them lookup rounds of 15 (61 rows)");
  // A sequence's own round of more than FLYX_MAX_ROWS rows shares none (plans_share): a sequence's choice, its
  // accept and its own state's kernels take a round's rows, not a wide round's.
  batch_rounds(e.get(), {{p1, 31, true, greedy}, {p2, 31, true, seeded}}, Rounds{4, 0, false},
               c.what + ": two lookup rounds of 31 (64 rows, 32 a sequence), one after the other");
  for (int i = 0; i < 5; ++i) eighty.push_back({seeded_prompt(8 + 3 * i, 15 + 11 * i, 7 + 2 * i), 15, true, greedy});
  for (int i = 0; i <= FLYX_MAX_ROWS; ++i) seventeen.push_back({seeded_prompt(5 + i, 10 + 6 * i, 3 + 2 * i)});
  batch_rounds(e.get(), eighty, Rounds{3, 0, false, "FLYX_MAX_WIDE_ROWS rows"},
               c.what + ": five lookup rounds of 15 (80 rows)");
  batch_rounds(e.get(), seventeen, Rounds{3, 0, false, "FLYX_MAX_ROWS sequences"},
               c.what + ": seventeen plain sequences");
}

// The backend's own choice of wide rows (no wide option), on an NVFP4 model: its sequences' own rounds are wide where
// the device has the room for them (settle_rows), and its rounds of several sequences hold FLYX_MAX_ROWS rows in all
// either way (batch_row_limit).  A batch of fewer rows runs them together; a batch of more runs one sequence after
// the other, each what it is alone.
void default_rounds(const std::string& dir) {
  const ModelCase c{.what = "the backend's own choice of wide rows (the tiny Qwen3.5's NVFP4 copy, no wide option)",
                    .file = "tiny_nvfp4.flyx",
                    .options = "",
                    .batch_rows = FLYX_MAX_ROWS};
  auto e = load(dir, c);
  const int says = e->api()->batch_rows(e->bmodel());
  check(says == c.batch_rows && e->batch_rows() == c.batch_rows,
        c.what + ": the backend says its rounds of several sequences hold " + std::to_string(says) +
            " rows in all, and the engine plans them of " + std::to_string(e->batch_rows()) +
            " (a sequence's own round holds " + std::to_string(e->bmodel()->wide_rows) + " rows)");
  const std::vector<int32_t> p1 = seeded_prompt(20, 10, 7), p2 = seeded_prompt(16, 30, 11),
                             p3 = seeded_prompt(9, 50, 13);
  const flyx_gen_params greedy = greedy_params(), seeded = seeded_params(7);
  batch_rounds(e.get(), {{p1, 7, true, greedy}, {p2, 3, true, seeded}, {p3, 0, false, greedy}}, Rounds{},
               c.what + ": lookup rounds of 7 and 3 beside a plain one (13 rows)");
  batch_rounds(e.get(), {{p1, 15, true, greedy}, {p2, 7, true, seeded}, {p3, 0, false, greedy}}, Rounds{4, 0, false},
               c.what + ": lookup rounds of 15 and 7 beside a plain one (25 rows), one after the other");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: wide_batch_test <the tiny models' directory>\n");
    return 2;
  }
  flyx::test::print_passes = true;
  register_builtin_backend("cuda", flyx_backend_get_api);
  const std::string dir = argv[1];
  const ModelCase cases[] = {
      {.what = "bf16 linears (the tiny Qwen3)", .file = "tiny_qwen3.flyx", .every = true},
      {.what = "NVFP4 linears (the tiny Llama's NVFP4 copy)", .file = "tiny_llama_nvfp4.flyx"},
      {.what = "packed blocks, 8-bit inputs (the tiny Qwen3 of Q8_0 blocks)", .file = "quant_Q8_0.gguf"},
      // (the MLP's gate|up and down as one exact SwiGLU on 8-bit inputs: the default of Q4_K blocks, an option of Q8_0)
      {.what = "packed blocks, 8-bit inputs, the exact SwiGLU (the tiny Qwen3 of Q4_K blocks)",
       .file = "quant_Q4_K.gguf"},
      {.what = "packed blocks, 8-bit inputs, the exact SwiGLU (the tiny Qwen3 of Q8_0 blocks, moe_situ=exact)",
       .file = "quant_Q8_0.gguf",
       .options = "wide=1,moe_situ=exact"},
      {.what = "a gated delta net beside attention (the tiny Qwen3.5)", .file = "tiny.flyx"},
      {.what = "a gated delta net of NVFP4 linears (the tiny Qwen3.5's NVFP4 copy)",
       .file = "tiny_nvfp4.flyx",
       .every = true},
      {.what = "a gated delta net of 128-wide heads", .file = "tiny_gdn128.flyx"},
      {.what = "experts beside attention (the tiny gpt-oss at gpt-oss's head dimension)",
       .file = "tiny_gpt_oss_hd64.gguf"},
      {.what = "the MTP layer drafting (the tiny Qwen3.5)", .file = "tiny.flyx", .drafter = "mtp"},
      {.what = "the DFlash2 drafter drafting (the tiny Qwen3.5)", .file = "tiny.flyx", .drafter = "dflash2"},
      {.what = "an EAGLE-4 drafter", .file = "tiny_eagle4.flyx", .drafter = "eagle4"},
      {.what = "an EAGLE-4 drafter beside NVFP4 linears", .file = "tiny_eagle4_nvfp4.flyx", .drafter = "eagle4"},
      {.what = "a DSpine drafter", .file = "tiny_dspine.flyx", .drafter = "dspine"},
      {.what = "a DFlash drafter", .file = "tiny_dflash.flyx", .drafter = "dflash"},
      {.what = "a DFlash2 drafter of blocks of 8, its chains drafted in groups",
       .file = "tiny_block8.flyx",
       .drafter = "dflash2"},
      {.what = "a PEFT adapter on attention, MLP and gated delta net linears (the tiny Qwen3.5)",
       .file = "tiny.flyx",
       .lora = "peft_qwen35"},
      {.what = "NVFP4 linears with the file's own adapters (the tiny Llama's NVFP4 copy)",
       .file = "tiny_llama_nvfp4_lora.flyx"},
      // Gemma 4 (tests/e2e/gguf_test.cpp loads the files so): sliding and global layers, the head's logits capped.
      {.what = "Gemma 4's E2B and E4B layers, an input of its own for every layer (the tiny Gemma 4 E)",
       .file = "tiny_gemma4_e.gguf"},
      {.what = "Gemma 4's assistant drafting, its head clustered (the tiny Gemma 4 E)",
       .file = "tiny_gemma4_e.gguf",
       .drafter = "mtp",
       .drafter_file = "tiny_gemma4_e_assistant"},
      // (its MLPs' down projections read 96 inputs: NVFP4 rows whose K is no multiple of 64, gemm_fp4_rows)
      {.what = "Gemma 4 with NVFP4 MLPs (the tiny Gemma 4's NVFP4 copy)",
       .file = "tiny_gemma4_nvfp4.flyx",
       .activations = "exact",
       .every = true},
      {.what = "Gemma 4's assistant drafting (the tiny Gemma 4's NVFP4 copy)",
       .file = "tiny_gemma4_nvfp4.flyx",
       .drafter = "mtp",
       .drafter_file = "tiny_gemma4_assistant",
       .activations = "exact"},
      {.what = "Gemma 4 with experts beside every MLP (the tiny Gemma 4 MoE)", .file = "tiny_gemma4_moe.gguf"},
      {.what = "a packed head, binary16 inputs (the tiny Qwen3 of Q8_0 blocks, --activations exact)",
       .file = "quant_Q8_0.gguf",
       .activations = "exact",
       .batch_rows = FLYX_MAX_ROWS},
  };
  for (const ModelCase& c : cases) {
    try {
      model_rounds(dir, c);
    } catch (const std::exception& ex) {
      check(false, c.what + ": " + ex.what());
    }
  }
  try {
    default_rounds(dir);
  } catch (const std::exception& ex) {
    check(false, std::string("the backend's own choice of wide rows: ") + ex.what());
  }
  return flyx::test::finish("wide_batch_test");
}
