// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Rounds of several sequences on run_batch's own blocks (flyx_backend_api::launch_batch on a model without a stack of
// a shared round, regions/batch.cpp), on the CUDA backend linked into this program: where a round's fused layers
// give a gated delta net's round, an attention's rotary and K/V append and the attention one launch for all the
// round's sequences (kernels/launchers/gdn.cuh and attention.cuh: gdn_round_seqs, attn_prep_seqs, attention_seqs),
// and where they stay a launch a sequence.  A sequence's state is read as the ABI reads it, the model's own count of
// the rounds whose rows it ran together from its structures (BatchRounds), and the kernels the rows' pass of a round
// launches are counted on the graph that records it.
//   - Every sequence gets, round after round, what its twin gets, which runs the same rounds alone: its ring entry
//     (tokens, drafts, accepted count, position, stop), every row of the head's logits, bit for bit, and at the end
//     the bytes of its checkpoint (its K/V, its gated delta nets' states and windows).  All it says is plain
//     decoding's by its own request, a limit of its left out (a round of several rows may end past the limit), and
//     once stopped it says nothing in the rounds it stays in.
//   - The sequences: lookup rounds of 7 and 3 given drafts beside plain decoding (14 rows), by requests that are
//     greedy, sample by a seed, carry penalties, stop at a limit part way (and stay in the rounds after that) and
//     choose each round's first token under a mask; sixteen sequences, the most a launch's table holds; and, under
//     the backend option wide=1, 37 rows in all, more than FLYX_MAX_ROWS: that round's nodes run on the generic
//     regions, a launch a sequence.
//   - One launch for the round's sequences: the rows' pass of a round launches as many kernels whichever sequences'
//     its rows are: 16 rows of two, four, six or sixteen sequences, 8 rows of one, two, five or eight (sequences of
//     8 rows at most, the most a fused gated delta net's round takes of one; a card's table may say fewer).  A layer
//     that the model's regions leave to each sequence's own launches whatever the caches (a gated delta net off the
//     fused round, a layer on the generic region) is counted apart: a further sequence launches that layer's own
//     kernels, three for such a gated delta net, and no other.
//   - A launch a sequence where one launch does not take the round's caches: beside a sequence whose K/V lie in host
//     memory, the sequences whose K/V are on the device have their attention launched a sequence at a time too, and
//     so have sequences that keep a low-bit copy of their K/V (--kv-method auto): three or four kernels a sequence
//     and attention layer (rotary and the K/V append, the attention's one or two, their sum), and the gated delta
//     net's round still once for all of them.
// The models: the tiny Qwen3.5 (gated delta nets beside attention, bf16 linears) with its K/V binary16, FP8 and
// NVFP4, its attention's rows on the float32 kernels and split with the tensor-core rows kernel
// (rows_attention_from=16), its gated delta nets' round without clusters (gdn_round_cluster=0) and off the fused
// round (gdn_round=0: each sequence's convolution, gates and recurrence beside one launch of the attention); its
// NVFP4 copy; the one of 128-wide heads; the one of packed GGML blocks, whose producers stage 8-bit inputs; a PEFT
// adapter on its attention, MLP and gated delta net linears; and models of attention without gated delta nets: the
// tiny gpt-oss (sinks, biases and a sliding window, beside experts), the tiny Qwen3, the tiny Llama's NVFP4 copy,
// the tiny Gemma 4 E (sliding layers of a window of 8, global heads of 512, an input of its own for every layer,
// the last two layers reading another layer's K/V) and the tiny Gemma 4 MoE (a global layer's v its k's projection,
// experts beside every MLP).
//   round_seqs_test <the tiny models' directory>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "backends/cuda/backend.h"
#include "backends/cuda/regions/layers.h"
#include "core/exec/engine.h"
#include "tests/common/shared_rounds.h"

extern "C" const flyx_backend_api* flyx_backend_get_api(void);

using namespace flyx;

namespace {

// A model file and how its engine opens it.
struct ModelCase {
  std::string what;
  std::string file;                 // in the tiny models' directory
  std::string options{};            // the backend's options ("": none)
  int kv = FLYX_KV_16;              // EngineOptions::kv
  std::string lora{};               // EngineOptions::lora_file, a directory beside the file ("": none)
  std::string kv_method = "exact";  // EngineOptions::kv_method
  bool host = false;                // its sessions' K/V in host memory (EngineOptions::kv_gpu = 0)
  bool reads_other = false;         // some of its attention layers read another layer's K/V (Gemma 4's E2B, E4B)
};

// A sequence of a round: its prompt, its round's given drafts (a lookup round: plain decoding's own tokens by its
// request, one in five changed; 0: plain decoding) and its request.  masked: each round's first row chooses among
// the even tokens only.  placed: the plan its sessions are made by (where their K/V lie); null: the engine's own.
struct Member {
  std::vector<int32_t> prompt;
  int drafts = 0;
  flyx_gen_params g = greedy_params();
  bool masked = false;
  const plan::SessionPlan* placed = nullptr;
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

// The engine of a model file on the CUDA backend linked into this program, with lookup rounds and no drafter.
std::unique_ptr<Engine> load(const std::string& dir, const ModelCase& c) {
  EngineOptions opt;
  opt.backend = "cuda";
  opt.backend_options = c.options;
  if (!c.lora.empty()) opt.lora_file = dir + "/" + c.lora;
  opt.max_ctx = 512;
  opt.prefill_chunk = 16;
  opt.kv = c.kv;
  opt.kv_gpu = c.host ? 0 : -1;
  opt.kv_ram = c.host ? 1'000'000'000 : 0;
  opt.kv_method = c.kv_method;
  opt.speculative = true;
  opt.drafter = "none";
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

std::string of(long x, long y) { return std::to_string(x) + " of " + std::to_string(y); }

// The members' rounds: each round a batch of all of them (launch_batch), each by its own plan and request, and
// before it the same round of each one's twin alone.  What the header says of a sequence and its twin, of plain
// decoding, and of the model's count of the rounds whose rows it ran together: rounds of them from the batch's graph
// where they come BatchRounds::kGraphWarmHits times and more (the launch that captures it).
void twin_rounds(Engine* e, const std::vector<Member>& members, int rounds, const std::string& what) {
  const auto* api = e->api();
  const size_t n = members.size();
  const size_t V = size_t(e->model().desc().vocab);
  auto must = [&](bool ok, const char* at) {
    if (!ok) throw std::runtime_error(what + ": " + at + ": " + api->last_error());
  };
  flyx_plan* plain_plan = round_plan_of(*e, 0);
  // Each member's plan and mask, and plain decoding by its request without the request's limit (a round of one row
  // after the other, as many as its rounds' rows: all it can say): the tokens from the one its prompt's end chooses
  // on, which its lookup rounds are given as drafts.
  std::vector<flyx_plan*> plans(n);
  std::vector<std::vector<uint32_t>> mask(n);
  std::vector<std::vector<int32_t>> plain(n);
  int rows = 0;
  bool accepts = false, stops = false;
  for (size_t i = 0; i < n; ++i) {
    const Member& mb = members[i];
    plans[i] = mb.drafts > 0 ? lookup_plan_of(*e, mb.drafts) : plain_plan;
    rows += mb.drafts + 1;
    accepts = accepts || mb.drafts > 0;
    stops = stops || mb.g.limit > 0;
    if (mb.masked) mask[i].assign((V + 31) / 32, 0x55555555u);
    flyx_gen_params g = mb.g;
    g.limit = 0;
    int position = 0;
    int32_t first = 0;
    auto s = prompted_session(e, mb.prompt, g, what, &position, &first, false, mb.placed);
    plain[i].push_back(first);
    if (mb.masked) g.mask = mask[i].data();
    for (int t = 0; t < rounds * (mb.drafts + 1); ++t) {
      flyx_round_result r{};
      const DecodeHome home(e, *s, what);
      must(api->launch(plain_plan, s->seq(), &g) == 0 && api->read(s->seq(), &r) == 0, "a plain round");
      plain[i].insert(plain[i].end(), r.tokens, r.tokens + r.n_tokens);
    }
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
      q->s = prompted_session(e, members[i].prompt, members[i].g, what, &q->position, &first, false,
                              members[i].placed);
      if (q == &with[i]) said[i].push_back(first);
    }
    seqs[i] = with[i].s->seq();
    sessions[i] = with[i].s.get();
  }
  auto params = [&](Seq& q, size_t i) {
    flyx_gen_params g = members[i].g;
    if (members[i].masked) g.mask = mask[i].data();
    if (members[i].drafts > 0) {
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
  // A sequence's rows of its last round's logits as the ABI reads them, where the sequence had not stopped before
  // the round (`ended`: a stopped sequence's rows are no round's).
  std::vector<bool> ended(n, false);
  auto head_rows = [&](flyx_seq* s, size_t i, std::vector<float>* out) {
    const int count = ended[i] ? 0 : members[i].drafts + 1;
    out->assign(size_t(count) * V, 0.f);
    for (int row = 0; row < count; ++row)
      must(api->logits(s, row, out->data() + size_t(row) * V) == 0, "a round's logits");
  };
  const Shared before = shared_of(e);
  int same = 0, total = 0, accepted = 0, stopped = 0, scored = 0, scored_same = 0;
  int late = 0;  // the tokens of a sequence's rounds after the one that stopped it
  for (int r = 0; r < rounds; ++r) {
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
    {
      const DecodeHome home(e, sessions.data(), n, what);
      must(api->launch_batch(plans.data(), seqs.data(), gens.data(), int32_t(n)) == 0, "launch_batch");
    }
    for (size_t i = 0; i < n; ++i) must(api->read(seqs[i], &b[i]) == 0, "a round's entry");
    for (size_t i = 0; i < n; ++i) head_rows(seqs[i], i, &lb[i]);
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
    // All it said: a round of several rows ends past the request's limit where its drafts are accepted past it, and
    // those tokens too are the ones plain decoding gives without the limit.
    held_same += said[i].size() <= plain[i].size() && std::equal(said[i].begin(), said[i].end(), plain[i].begin());
  }
  check(total > 0 && same == total && (!accepts || accepted > 0) && (!stops || stopped > 0),
        what + ": each sequence gets what its rounds alone give it (" + of(same, total) + " ring entries, " +
            std::to_string(accepted) + " drafts accepted, " + std::to_string(stopped) + " of a stopped sequence)");
  check(scored > 0 && scored_same == scored,
        what + ": every row of the head's logits is, bit for bit, the row of the sequence's round alone (" +
            of(scored_same, scored) + " rows)");
  check(states == int(n), what + ": each sequence's state is the one its rounds alone leave (" + of(states, long(n)) +
                              " checkpoints, byte for byte)");
  check(held_same == held && late == 0,
        what + ": all a sequence said is plain decoding's by its request, a limit of its left out (" +
            of(held_same, held) + " sequences), and once stopped it says nothing in the rounds after (" +
            std::to_string(late) + " tokens)");
  const long ran = after.rounds - before.rounds, ran_rows = after.rows - before.rows;
  const long graphed = after.graphed - before.graphed;
  check(ran == rounds && ran_rows == long(rounds) * rows &&
            (rounds < int(cuda::BatchRounds::kGraphWarmHits) || graphed > 0),
        what + ": the model ran each round's " + std::to_string(rows) + " rows together (" + of(ran, rounds) +
            " rounds, " + std::to_string(ran_rows) + " rows; " + std::to_string(graphed) +
            " of the rounds from a graph)");
}

// The kernels a call launches on `st`: the kernel nodes of the graph that records it (the call captured: nothing
// runs).
template <class F>
int launched_kernels(cudaStream_t st, F&& call) {
  cudaGraph_t g = nullptr;
  CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  try {
    call();
  } catch (...) {
    cudaStreamEndCapture(st, &g);
    if (g) cudaGraphDestroy(g);
    throw;
  }
  CK(cudaStreamEndCapture(st, &g));
  size_t count = 0;
  CK(cudaGraphGetNodes(g, nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  CK(cudaGraphGetNodes(g, nodes.data(), &count));
  int kernels = 0;
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type;
    CK(cudaGraphNodeGetType(node, &type));
    kernels += type == cudaGraphNodeTypeKernel;
  }
  CK(cudaGraphDestroy(g));
  return kernels;
}

// A round of these sequences by these plans as launch_batch hands one to run_batch (runtime/runner.cpp): the
// sequences in the order of their addresses, the rows in the first one's row buffers on the model's stream of such
// rounds, each sequence's pass on its slice of them.  Of launch_batch's own around the pass (the sequences' copies
// and waits, the round's graphs) there is nothing here: run_batch launches none of it.
cuda::BatchPass round_of(const std::vector<flyx_plan*>& plans, const std::vector<flyx_seq*>& seqs) {
  const flyx_bmodel* m = seqs[0]->m;
  cuda::BatchRounds& B = *m->batch;
  std::vector<size_t> ord(seqs.size());
  std::iota(ord.begin(), ord.end(), size_t(0));
  std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return uintptr_t(seqs[a]) < uintptr_t(seqs[b]); });
  flyx_seq* lead = seqs[ord[0]];
  cuda::BatchPass bp;
  bp.v.b = lead->own;
  bp.v.logits = lead->logits;
  bp.v.ld_proj = m->need.proj;
  bp.v.ld_act = m->need.act;
  bp.v.ld_feats = m->need.feats;
  bp.v.ld_ckv = m->need.ckv;
  bp.v.L = cuda::Launch{B.st, &lead->own.scratch, &m->opt.kernels, nullptr, &B.side};
  bp.v.L.round_rows = true;
  for (const size_t i : ord) {
    cuda::Pass ps{plans[i], seqs[i], plans[i]->width + 1, true, false, false};
    ps.strata = seqs[i]->strata_phase(ps.rows);
    ps.v = cuda::slice(bp.v, m, bp.rows);
    bp.seq.push_back(ps);
    bp.first.push_back(bp.rows);
    bp.rows += ps.rows;
  }
  return bp;
}

// A session at the end of a prompt of its own, for the rounds that are counted.
struct Counted {
  std::unique_ptr<Session> s;
  int position = 0;
};

// `count` such sessions, by the prompts from the `from`-th on; placed: the plan they are made by (null: the
// engine's own).
std::vector<Counted> counted_sessions(Engine* e, int from, int count, const std::string& what,
                                      const plan::SessionPlan* placed = nullptr) {
  std::vector<Counted> all(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    const int at = from + i;
    int32_t first = 0;
    all[size_t(i)].s = prompted_session(e, seeded_prompt(5 + at, 10 + 6 * at, 3 + 2 * at), greedy_params(), what,
                                        &all[size_t(i)].position, &first, false, placed);
  }
  return all;
}

// The rows' pass of a round (run_batch's kBatchRows: the embedding of every row, the layers, the head's logits): the
// kernels it launches; and, of its target's layers, those the model's regions leave to each sequence's own launches
// whatever the sequences' caches: a gated delta net off the fused round (a node on the generic region, or sequences
// of more rows than this card's fused round takes: gdn_rounds_fit) and an attention on the generic region.
struct RowsPass {
  int seqs = 0, kernels = 0;
  int gdn_apart = 0, attn_apart = 0;  // such layers
  int attn = 0, attn_other = 0;       // its attention layers, all of them; those reading another layer's K/V
};

// The rows' pass of the round of these sequences, each by a lookup round of so many given drafts (0: plain
// decoding).  First the backend runs that round (launch_batch; one sequence's is that sequence's own launch), so
// that the pass counted is one of a round whose rows the model runs together; then the same round, as launch_batch
// builds it (round_of), is recorded and its kernels counted: nothing of it runs.
RowsPass rows_pass(Engine* e, const std::vector<Counted*>& who, const std::vector<int>& drafts,
                   const std::string& what) {
  const auto* api = e->api();
  const size_t n = who.size();
  auto must = [&](bool ok, const char* at) {
    if (!ok) throw std::runtime_error(what + ": " + at + ": " + api->last_error());
  };
  if (!e->bmodel()->batch) throw std::runtime_error(what + ": the model keeps no rounds of several sequences");
  std::vector<flyx_plan*> plans(n);
  std::vector<flyx_seq*> seqs(n);
  std::vector<Session*> sessions(n);
  std::vector<std::vector<int32_t>> given(n);
  std::vector<flyx_gen_params> g(n, greedy_params());
  std::vector<const flyx_gen_params*> gens(n);
  int rows = 0;
  for (size_t i = 0; i < n; ++i) {
    plans[i] = drafts[i] > 0 ? lookup_plan_of(*e, drafts[i]) : round_plan_of(*e, 0);
    seqs[i] = who[i]->s->seq();
    sessions[i] = who[i]->s.get();
    given[i].assign(size_t(drafts[i]), 0);
    if (drafts[i] > 0) {
      g[i].drafts = given[i].data();
      g[i].n_drafts = drafts[i];
      g[i].drafts_at = who[i]->position + 1;
    }
    gens[i] = &g[i];
    rows += drafts[i] + 1;
  }
  const Shared before = shared_of(e);
  {
    const DecodeHome home(e, sessions.data(), n, what);
    must(api->launch_batch(plans.data(), seqs.data(), gens.data(), int32_t(n)) == 0, "launch_batch");
  }
  for (size_t i = 0; i < n; ++i) {
    flyx_round_result r{};
    must(api->read(seqs[i], &r) == 0, "a round's entry");
    who[i]->position = r.position;
  }
  const Shared after = shared_of(e);
  const long together = n > 1 ? 1 : 0;
  if (after.rounds - before.rounds != together || after.rows - before.rows != together * rows)
    throw std::runtime_error(what + ": a round of " + std::to_string(n) + " sequences and " + std::to_string(rows) +
                             " rows did not run with its rows together");
  CK(cudaDeviceSynchronize());
  const cuda::BatchPass bp = round_of(plans, seqs);
  RowsPass out{int(n), launched_kernels(bp.v.L.st, [&] { cuda::run_batch(bp, cuda::kBatchRows); })};
  const flyx_plan* p = bp.seq[0].p;
  for (size_t k = cuda::target_start(p); k < p->nodes.size(); ++k) {
    const cuda::Block* b = p->nodes[k].kind == FLYX_NODE_RUN ? p->block[k] : nullptr;
    if (!b) continue;
    const bool fused = !cuda::generic_impl(p->impl[k]);
    if (const auto* gdn = std::get_if<cuda::GdnBlock>(b)) {
      out.gdn_apart += !(fused && cuda::gdn_rounds_fit(bp, *gdn));
    } else if (const auto* attn = std::get_if<cuda::AttnBlock>(b)) {
      ++out.attn;
      out.attn_apart += !fused;
      out.attn_other += attn->kv_shared;
    }
  }
  return out;
}

// The rounds counted, as lookup rounds (0: plain decoding): 16 rows in all, the most of a round on the fused layers,
// and 8, of sequences of 8 rows at most (the most a fused gated delta net's round takes of one sequence), each
// group from the fewest sequences to the most.
const std::vector<std::vector<std::vector<int>>> kSplits = {
    {{7, 7}, {3, 3, 3, 3}, {7, 3, 0, 0, 0, 0}, std::vector<int>(16, 0)},
    {{7}, {3, 3}, {3, 0, 0, 0, 0}, std::vector<int>(8, 0)}};

// The rows' passes of kSplits' rounds, the sequences of each the first ones of `all` (sixteen).
std::vector<std::vector<RowsPass>> split_passes(Engine* e, std::vector<Counted>& all, const std::string& what) {
  std::vector<std::vector<RowsPass>> out;
  for (const std::vector<std::vector<int>>& group : kSplits) {
    out.emplace_back();
    for (const std::vector<int>& drafts : group) {
      std::vector<Counted*> who;
      for (size_t i = 0; i < drafts.size(); ++i) who.push_back(&all[i]);
      out.back().push_back(rows_pass(e, who, drafts, what));
    }
  }
  return out;
}

// Whether the pass of more sequences launches, past the pass of fewer (as many rows in all, their gated delta nets
// run the same way), only what each further sequence launches for itself: three kernels for a gated delta net off
// the fused round (gdn_seq: its convolution, its gates and its recurrence), three or four for an attention of its
// own (rotary and the K/V append, the attention's one or two, their sum; apart: every attention layer is each
// sequence's own, else those on the generic region), and nothing for any other layer.
bool further_only(const RowsPass& fewer, const RowsPass& more, bool apart) {
  const int n = more.seqs - fewer.seqs, layers = apart ? more.attn : more.attn_apart;
  const int rest = more.kernels - fewer.kernels - n * 3 * more.gdn_apart;
  return fewer.gdn_apart == more.gdn_apart && rest >= n * 3 * layers && rest <= n * 4 * layers;
}

// further_only of each pass of a group against the nearest one before it whose gated delta nets run the same way.
bool counts_hold(const std::vector<std::vector<RowsPass>>& groups, bool apart) {
  bool ok = true;
  for (const std::vector<RowsPass>& k : groups)
    for (size_t i = 1; i < k.size(); ++i)
      for (size_t j = i; j-- > 0;)
        if (k[j].gdn_apart == k[i].gdn_apart) {
          ok = ok && further_only(k[j], k[i], apart);
          break;
        }
  return ok;
}

// "K for N sequences" of each pass, a group of kSplits after the other; *: its gated delta nets off the fused round.
std::string listed(const std::vector<std::vector<RowsPass>>& groups) {
  std::string out;
  for (size_t at = 0; at < groups.size(); ++at) {
    int rows = 0;
    for (const int drafts : kSplits[at][0]) rows += drafts + 1;
    out += (at ? "; " : "") + std::to_string(rows) + " rows: ";
    for (size_t i = 0; i < groups[at].size(); ++i) {
      const RowsPass& k = groups[at][i];
      out += (i ? ", " : "") + std::to_string(k.kernels) + (k.gdn_apart ? "*" : "") + " for " +
             std::to_string(k.seqs);
    }
    out += " sequences";
  }
  return out;
}

// Whether a sequence keeps a low-bit copy beside its K/V; and whether its K/V are read through host memory, by the
// terms a stack's round has for a cache off the device (regions/batch.cpp: shared_round_rows).
bool keeps_copy(const flyx_seq* s) {
  return std::any_of(s->kv.begin(), s->kv.end(), [](const cuda::KvBuf& kb) { return kb.kq != nullptr; });
}
bool reads_host(const flyx_seq* s) {
  return std::any_of(s->kv.begin(), s->kv.end(), [](const cuda::KvBuf& kb) {
    return kb.vk || kb.pageable || kb.qsa_host() || kb.paged_kv_host_read || kb.paged_draft_host_read;
  });
}

// The sequences of the header's rounds of 14 rows: prompts and requests.
struct Requests {
  std::vector<int32_t> p1 = seeded_prompt(20, 10, 7), p2 = seeded_prompt(16, 30, 11), p3 = seeded_prompt(9, 50, 13),
                       p4 = seeded_prompt(14, 70, 17), p5 = seeded_prompt(18, 90, 19);
  flyx_gen_params greedy = greedy_params(), seeded = seeded_params(7), sampled = sampled_params();
  flyx_gen_params limited = greedy, pressed = greedy;
  Requests() {
    limited.limit = int(p3.size()) + 6;  // its prompt's tokens and 6 more
    pressed.presence_penalty = 1.5f;
  }
};

// A model whose rounds give the gated delta net's round and the attention one launch for the round's sequences.
// every: sixteen sequences' rounds too (they are the same on every model).
void one_launch(const std::string& dir, const ModelCase& c, bool every) {
  auto e = load(dir, c);
  const Requests q;
  twin_rounds(e.get(),
              {{q.p1, 7, q.greedy}, {q.p2, 3, q.pressed, true}, {q.p3, 0, q.limited}, {q.p4, 0, q.sampled}}, 12,
              c.what + ": lookup rounds of 7 and 3 beside plain ones (14 rows)");
  if (every) {
    std::vector<Member> sixteen;
    for (int i = 0; i < FLYX_MAX_ROWS; ++i)
      sixteen.push_back({seeded_prompt(5 + i, 10 + 6 * i, 3 + 2 * i), 0, i % 5 == 4 ? q.seeded : q.greedy});
    twin_rounds(e.get(), sixteen, 10, c.what + ": sixteen plain sequences (16 rows)");
  }
  std::vector<Counted> all = counted_sessions(e.get(), 0, FLYX_MAX_ROWS, c.what);
  const std::vector<std::vector<RowsPass>> k = split_passes(e.get(), all, c.what);
  check(counts_hold(k, false),
        c.what + ": the rows' pass of a round launches as many kernels whichever sequences' its rows are, a layer "
                 "of each sequence's own launches by the model's regions apart (*: a gated delta net off the fused "
                 "round, three kernels a sequence) (" + listed(k) + ")");
  check((k[0][0].attn_other > 0) == c.reads_other,
        c.what + ": " + of(k[0][0].attn_other, k[0][0].attn) + " attention layers read another layer's K/V");
}

// Sequences that keep a low-bit copy of their K/V, every position still read (--kv-method auto, the switch to the
// copy past every position here): rotary and the K/V append write the copy's codes too, which the launch of several
// sequences does not, so the round's attention is a launch a sequence, and the gated delta net's round one launch.
void copy_kept(const std::string& dir) {
  ModelCase c{"a low-bit copy beside the K/V (--kv-method auto, the tiny Qwen3.5)", "tiny.flyx",
              "strata_denom=8,strata_least=1,strata_from=200"};
  c.kv_method = "auto";
  auto e = load(dir, c);
  const Requests q;
  twin_rounds(e.get(),
              {{q.p1, 7, q.greedy}, {q.p2, 3, q.pressed, true}, {q.p3, 0, q.limited}, {q.p4, 0, q.sampled}}, 12,
              c.what + ": lookup rounds of 7 and 3 beside plain ones (14 rows)");
  std::vector<Counted> all = counted_sessions(e.get(), 0, FLYX_MAX_ROWS, c.what);
  const std::vector<std::vector<RowsPass>> k = split_passes(e.get(), all, c.what);
  bool copies = true;
  for (const Counted& s : all) copies = copies && keeps_copy(s.s->seq());
  check(copies && k[0][0].attn > 0 && counts_hold(k, true),
        c.what + ": every sequence keeps the copy" + (copies ? "" : " (some do not)") + ", and each further "
            "sequence of a round launches three or four kernels for each of the " + std::to_string(k[0][0].attn) +
            " attention layers and none for a gated delta net on the fused round (" + listed(k) + ")");
}

// A sequence whose K/V lie in host memory beside sequences whose K/V are on the device (an engine that places its
// sessions' K/V in host memory, and a plan of it that places a session's on the device).
void host_beside(const std::string& dir) {
  ModelCase c{"K/V in host memory beside K/V on the device (the tiny Qwen3.5)", "tiny.flyx"};
  c.host = true;
  auto e = load(dir, c);
  flyx_seq_layout gpu = e->kv_layout();
  gpu.device_positions = INT32_MAX;  // every position, the cache's rows past the context too
  gpu.copy_host = 0;
  plan::SessionPlan on_gpu;
  std::string err;
  if (!e->session_plan(gpu, &on_gpu, &err)) throw std::runtime_error(c.what + ": the device's plan: " + err);
  const Requests q;
  twin_rounds(e.get(),
              {{q.p1, 7, q.greedy, false, &on_gpu},
               {q.p2, 3, q.pressed, true},
               {q.p3, 0, q.limited, false, &on_gpu},
               {q.p4, 0, q.sampled, false, &on_gpu}},
              12, c.what + ": a lookup round of 3 in host memory, one of 7 and plain ones on the device (14 rows)");
  std::vector<Counted> dev = counted_sessions(e.get(), 0, FLYX_MAX_ROWS, c.what, &on_gpu);
  std::vector<Counted> host = counted_sessions(e.get(), FLYX_MAX_ROWS, 1, c.what);
  const bool hosted = reads_host(host[0].s->seq());
  long off = 0;
  for (const Counted& s : dev) off += reads_host(s.s->seq());
  check(hosted && off == 0,
        c.what + ": the session by the engine's plan reads its K/V through host memory" +
            (hosted ? "" : " (it does not)") + ", the sessions by the device's plan do not (" +
            of(off, long(dev.size())) + " do)");
  // Sequences on the device alone: one launch, whichever sequences' the rows are.
  const std::vector<std::vector<RowsPass>> k = split_passes(e.get(), dev, c.what);
  check(counts_hold(k, false),
        c.what + ": the rows' pass of a round of sequences on the device launches as many kernels whichever "
                 "sequences' its rows are (" + listed(k) + ")");
  // 8 rows in all: the sequence in host memory (a lookup round of 3) beside one on the device (a lookup round of 3),
  // beside four on the device (plain decoding), and two on the device alone (lookup rounds of 3).
  const RowsPass two = rows_pass(e.get(), {&host[0], &dev[0]}, {3, 3}, c.what);
  const RowsPass five =
      rows_pass(e.get(), {&host[0], &dev[0], &dev[1], &dev[2], &dev[3]}, {3, 0, 0, 0, 0}, c.what);
  const RowsPass device = rows_pass(e.get(), {&dev[0], &dev[1]}, {3, 3}, c.what);
  check(two.attn > 0 && further_only(two, five, true) && two.kernels - device.kernels >= 3 * two.attn,
        c.what + ": beside the sequence in host memory the rows' pass of a round of 8 rows launches, for each "
                 "further sequence on the device, three or four kernels for each of the " +
            std::to_string(two.attn) + " attention layers and none for a gated delta net on the fused round, and "
            "three or more an attention layer past the round of two sequences on the device (" +
            std::to_string(two.kernels) + " kernels beside one sequence on the device, " +
            std::to_string(five.kernels) + " beside four; " + std::to_string(device.kernels) +
            " for two sequences on the device alone)");
}

// More than FLYX_MAX_ROWS rows in all (the backend option wide=1): the rows' nodes on the generic regions.
void wide_round(const std::string& dir) {
  const ModelCase c{"more than FLYX_MAX_ROWS rows in all (wide=1, the tiny Qwen3.5)", "tiny.flyx", "wide=1"};
  auto e = load(dir, c);
  const Requests q;
  twin_rounds(e.get(),
              {{q.p1, 15, q.greedy},
               {q.p2, 7, q.seeded},
               {q.p3, 7, q.limited},
               {q.p4, 3, q.pressed, true},
               {q.p5, 0, q.sampled}},
              10, c.what + ": lookup rounds of 15, 7, 7 and 3 beside a plain one (37 rows)");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: round_seqs_test <the tiny models' directory>\n");
    return 2;
  }
  flyx::test::print_passes = true;
  register_builtin_backend("cuda", flyx_backend_get_api);
  const std::string dir = argv[1];
  const std::string cut = "rows_attention_from=16";
  const ModelCase cases[] = {
      {"the tiny Qwen3.5", "tiny.flyx"},
      {"the tiny Qwen3.5, attention split with the rows kernel (" + cut + ")", "tiny.flyx", cut},
      {"the tiny Qwen3.5, FP8 K/V (" + cut + ")", "tiny.flyx", cut, FLYX_KV_FP8},
      {"the tiny Qwen3.5, NVFP4 K/V", "tiny.flyx", "", FLYX_KV_NVFP4},
      {"the tiny Qwen3.5, the gated delta net's round without clusters (gdn_round_cluster=0)", "tiny.flyx",
       "gdn_round_cluster=0"},
      {"the tiny Qwen3.5, its gated delta nets off the fused round (gdn_round=0)", "tiny.flyx", "gdn_round=0"},
      {"NVFP4 linears (the tiny Qwen3.5's NVFP4 copy)", "tiny_nvfp4.flyx"},
      {"a gated delta net of 128-wide heads", "tiny_gdn128.flyx"},
      {"packed blocks, 8-bit inputs (the tiny Qwen3.5 of quantized blocks)", "tiny_q8.gguf"},
      {"a PEFT adapter on attention, MLP and gated delta net linears (the tiny Qwen3.5)", "tiny.flyx", "",
       FLYX_KV_16, "peft_qwen35"},
      {"attention with sinks and a window beside experts (the tiny gpt-oss at gpt-oss's head dimension)",
       "tiny_gpt_oss_hd64.gguf"},
      {"attention and MLPs alone (the tiny Qwen3)", "tiny_qwen3.flyx"},
      {"attention and MLPs alone, NVFP4 linears (the tiny Llama's NVFP4 copy)", "tiny_llama_nvfp4.flyx"},
      // Gemma 4: sliding layers of a window of 8 and global ones whose rotary is proportional, v normed without a
      // weight.  E: an input of its own for every layer, global heads of 512, the last two layers q and o alone.
      {.what = "Gemma 4's E2B and E4B layers, the last two reading the K/V of the layer of their kind before them "
               "(the tiny Gemma 4 E)",
       .file = "tiny_gemma4_e.gguf",
       .reads_other = true},
      {"Gemma 4 with experts beside every MLP, its global layers' v their k's projection (the tiny Gemma 4 MoE)",
       "tiny_gemma4_moe.gguf"},
  };
  bool first = true;
  for (const ModelCase& c : cases) {
    try {
      one_launch(dir, c, std::exchange(first, false));
    } catch (const std::exception& ex) {
      check(false, c.what + ": " + ex.what());
    }
  }
  const std::pair<const char*, void (*)(const std::string&)> others[] = {
      {"a low-bit copy beside the K/V", copy_kept},
      {"K/V in host memory beside K/V on the device", host_beside},
      {"more than FLYX_MAX_ROWS rows in all", wide_round},
  };
  for (const auto& [what, run] : others) {
    try {
      run(dir);
    } catch (const std::exception& ex) {
      check(false, std::string(what) + ": " + ex.what());
    }
  }
  return flyx::test::finish("round_seqs_test");
}
