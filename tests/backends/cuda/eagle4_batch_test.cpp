// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Rounds of several sequences that draft with an EAGLE-4 chain (flyx_backend_api::launch_batch), on the CUDA backend
// linked into this program: a sequence's state is read where it lies on the device, and the kernels a part of a
// round launches are counted on the graph that records it.
//   - A round leaves of every sequence what the same round leaves of its twin, which runs its rounds alone, bit for
//     bit: its drafts, their margins, its chain's state (the chain's tokens, the last step's normed output, that
//     step's candidates and their logits), the drafter's K/V and the ring of the positions' hidden rows; and its
//     drafts' probabilities to the rounding of a sum (same_prob: a pick sums over its candidates in the order its
//     launch listed them, which is another the next time the sequence's own round runs).  Its ring entry is its
//     twin's, the drafts' margins and probabilities in it held the same way, and at the end the bytes of its
//     checkpoint are.
//   - The sequences: chains of the drafter's narrowest width, a middle one and its widest of 7 drafts at most (a
//     sequence is in the others' steps while its own chain lasts), by requests that are greedy, sample by a seed,
//     carry penalties, stop at a limit part way (and stay in the rounds after that) and choose each round's first
//     token under a mask; some draft plain decoding's tokens by their request through the oracle, one in seven
//     changed, so that their rounds accept runs of drafts; beside them a lookup round and plain decoding, whose rows
//     the drafter's context takes too.  Rounds of four chains; of more than FLYX_MAX_ROWS rows in all (the backend
//     option wide=1), some of them each sequence's own launch between the rounds with the others; and of sixteen
//     sequences that all draft.  The model's own count says it ran each round's rows together, some from a graph.
//   - The sequences' draft steps run together, and so does their context after the rows: a round's drafting launches
//     fewer kernels than the same sequences' drafting one after the other, by one at least for every sequence past
//     the first at a step (the step's q|k|v and output projections, its MLP, its norm, cand_down and cand_up run once
//     for the step's sequences, each in the kernels the GPU's tables give it), and what follows the rows by one at
//     least for every sequence past the first (the context's fc over the taps and its q|k|v run once for the round's
//     rows).  Counted on the graphs that record run_batch's parts ahead of the rows and after them, of the round and
//     of each sequence alone, in a round of FLYX_MAX_ROWS rows at most (the context's projections of more rows are a
//     wide round's launches).
// The drafter's linears in NVFP4 (as they load beside a float target), in bf16 (draft_weights=exact) and as Q8_0
// blocks (draft_weights=q8), its draft step on the fused region and on the generic one (fusion=0), beside the
// target's NVFP4 copy, with a sliding window, and beside a target of attention alone (the tiny Qwen3).
//   eagle4_batch_test <the tiny models' directory>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/backend.h"
#include "core/exec/engine.h"
#include "ops/sampling/sampling.h"
#include "tests/common/shared_rounds.h"

extern "C" const flyx_backend_api* flyx_backend_get_api(void);

using namespace flyx;

namespace {

// A model file with an EAGLE-4 drafter and how its engines open it: the backend options beside wide=1, how the
// drafter's linears are then held (held_as), and whether its chain's draft node runs on the fused region.
struct ModelCase {
  std::string what;
  std::string file;     // in the tiny models' directory
  std::string options;  // "": none
  std::string linears = "NVFP4";
  bool fused = true;
};

// A sequence of a round: its prompt and its round's drafts: the drafter's chain of that width, or given (a lookup
// round: plain decoding's own tokens by its request, one in five changed); 0: plain decoding.  masked: each round's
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

// How the members' rounds go out: every own_every-th round each sequence launches by itself between the rounds with
// the others (0: none).
struct Rounds {
  int rounds = 12;
  int own_every = 0;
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

// The engine of a model file on the CUDA backend linked into this program, with wide rows, lookup rounds and the
// EAGLE-4 drafter's chains; its K/V binary16 on the device, every position read.
std::unique_ptr<Engine> load(const std::string& dir, const ModelCase& c) {
  EngineOptions opt;
  opt.backend = "cuda";
  opt.backend_options = c.options.empty() ? "wide=1" : "wide=1," + c.options;
  opt.max_ctx = 512;
  opt.prefill_chunk = 16;
  opt.kv = FLYX_KV_16;
  opt.kv_ram = 0;
  opt.kv_method = "exact";
  opt.speculative = true;
  opt.drafter = "eagle4";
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

const cuda::Eagle4Block& eagle4_of(const flyx_bmodel* m) {
  return cuda::block<cuda::Eagle4Block>(m, m->drafters.block_of(cuda::DrafterKind::kEagle4));
}

// How a linear's weights are held.
std::string held_as(const cuda::Lin& l) { return l.packed() ? "blocks" : l.q ? "NVFP4" : "bf16"; }

// Two probabilities of one draft.  A pick's is 1 over the sum of its candidates' exp(logit - the best logit), summed
// in the order the candidates stand in (kernels/draft_head.cu: draft_topk_row), and the threads of the launch that
// selects them list them in the order they get to it (draft_select_radix): one sequence's own round gives a draft's
// probability other last bits the next time.  Two such sums of the same terms (kDraftCandCap at most: a term goes
// through 20 additions at most) and their reciprocals are 42 roundings apart at most, under 2^-18 of the value.
bool same_prob(float x, float y) { return std::fabs(x - y) <= std::ldexp(std::max(std::fabs(x), std::fabs(y)), -18); }

// Two ring entries of one round: same_entry, the drafts' margins bit for bit and their probabilities the same
// (same_prob); both arrays whole (a plain round's are zero).
bool same_drafted(const flyx_round_result& x, const flyx_round_result& y) {
  return same_entry(x, y) && std::memcmp(x.draft_margin, y.draft_margin, sizeof(x.draft_margin)) == 0 &&
         std::equal(std::begin(x.draft_prob), std::end(x.draft_prob), std::begin(y.draft_prob), same_prob);
}

// What a round leaves of a sequence's drafting on the device, as bytes: its drafts; their margins; its chain's state
// (the chain's tokens, the last step's normed output, that step's candidates and their logits); the drafter's K/V
// planes; the ring of the positions' hidden rows.  And the drafts' probabilities.
struct Left {
  std::vector<uint8_t> drafts, margins, chain, kv, ring;
  std::vector<float> probs;
};

template <class T>
void read_device(const T* at, size_t count, std::vector<uint8_t>* out) {
  const size_t have = out->size();
  out->resize(have + count * sizeof(T));
  CK(cudaMemcpy(out->data() + have, at, count * sizeof(T), cudaMemcpyDeviceToHost));
}

// (after the device has finished the sequence's round: the caller's cudaDeviceSynchronize)
Left left_of(flyx_seq* s) {
  const flyx_bmodel* m = s->m;
  const cuda::Eagle4Block& b = eagle4_of(m);
  const cuda::KvBuf& kv = s->kv[size_t(b.attn.kv)];
  const cuda::StepDrafterScratch& sd = s->drafter.step;
  const size_t plane = kv.layer_stride / (size_t(b.attn.nkv) * size_t(b.attn.hd)) * kv.row;  // its one layer's bytes
  Left x;
  read_device(s->drafts, size_t(m->wide_rows), &x.drafts);
  read_device(s->draft_margin, FLYX_MAX_ROWS, &x.margins);
  x.probs.resize(FLYX_MAX_ROWS);
  CK(cudaMemcpy(x.probs.data(), s->draft_prob, FLYX_MAX_ROWS * sizeof(float), cudaMemcpyDeviceToHost));
  read_device(sd.mtok, FLYX_MAX_ROWS + 1, &x.chain);
  read_device(sd.mg, size_t(std::max(m->hidden, m->states.ring_width)), &x.chain);
  read_device(sd.mcand, ops::kMtpCands, &x.chain);
  read_device(sd.mval, ops::kMtpCands, &x.chain);
  read_device(static_cast<const uint8_t*>(kv.k), plane, &x.kv);
  read_device(static_cast<const uint8_t*>(kv.v), plane, &x.kv);
  read_device(s->ring, size_t(cuda::kHring) * size_t(m->states.ring_width), &x.ring);
  return x;
}

// The members' rounds (how): each round a batch of all of them (launch_batch), each by its own plan and request, and
// before it the same round of each one's twin alone.  What the header says of a sequence and its twin, and of the
// model's count of the rounds whose rows it ran together.
void member_rounds(Engine* e, const std::vector<Member>& members, const Rounds& how, const std::string& what) {
  const auto* api = e->api();
  const size_t n = members.size();
  const size_t V = size_t(e->model().desc().vocab);
  auto must = [&](bool ok, const char* at) {
    if (!ok) throw std::runtime_error(what + ": " + at + ": " + api->last_error());
  };
  auto of = [](long x, long y) { return std::to_string(x) + " of " + std::to_string(y); };
  flyx_plan* plain_plan = round_plan_of(*e, 0);
  // Each member's plan and mask; and where its rounds are given drafts or its drafter drafts by the oracle, plain
  // decoding by its request (a round of one row after the other) from the token its prompt's end chooses on.
  std::vector<flyx_plan*> plans(n);
  std::vector<std::vector<uint32_t>> mask(n);
  std::vector<std::vector<int32_t>> plain(n), oracle(n);
  int rows = 0;
  bool accepts = false, stops = false;
  for (size_t i = 0; i < n; ++i) {
    const Member& mb = members[i];
    plans[i] = mb.given ? lookup_plan_of(*e, mb.drafts) : round_plan_of(*e, mb.drafts);
    rows += mb.drafts + 1;
    accepts = accepts || mb.given || mb.oracle;
    stops = stops || mb.g.limit > 0;
    if (mb.masked) mask[i].assign((V + 31) / 32, 0x55555555u);
    if (!mb.given && !mb.oracle) continue;
    flyx_gen_params g = mb.g;
    if (mb.masked) g.mask = mask[i].data();
    int position = 0;
    int32_t first = 0;
    auto s = prompted_session(e, mb.prompt, mb.g, what, &position, &first);
    plain[i].push_back(first);
    bool stopped = false;
    for (int t = 0; t < how.rounds * (mb.drafts + 1) && !stopped; ++t) {
      flyx_round_result r{};
      const DecodeHome home(e, *s, what);
      must(api->launch(plain_plan, s->seq(), &g) == 0 && api->read(s->seq(), &r) == 0, "a plain round");
      plain[i].insert(plain[i].end(), r.tokens, r.tokens + r.n_tokens);
      stopped = r.stopped != 0;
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
  for (size_t i = 0; i < n; ++i) {
    for (Seq* q : {&alone[i], &with[i]}) {
      int32_t first = 0;
      q->s = prompted_session(e, members[i].prompt, members[i].g, what, &q->position, &first);
      if (members[i].oracle)
        must(api->set_oracle(q->s->seq(), oracle[i].data(), int32_t(oracle[i].size())) == 0, "set_oracle");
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
  const Shared before = shared_of(e);
  int batches = 0, same = 0, total = 0, drafted = 0, accepted = 0, stopped = 0;
  int same_drafts = 0, same_margins = 0, same_probs = 0, same_chain = 0, same_kv = 0, same_ring = 0;
  for (int r = 0; r < how.rounds; ++r) {
    std::vector<flyx_gen_params> ga(n), gb(n);
    std::vector<const flyx_gen_params*> gens(n);
    std::vector<flyx_round_result> a(n), b(n);
    for (size_t i = 0; i < n; ++i) {
      ga[i] = params(alone[i], i);
      const DecodeHome home(e, *alone[i].s, what);
      must(api->launch(plans[i], alone[i].s->seq(), &ga[i]) == 0 && api->read(alone[i].s->seq(), &a[i]) == 0,
           "a round alone");
      gb[i] = params(with[i], i);
      gens[i] = &gb[i];
    }
    if (how.own_every > 0 && r % how.own_every == how.own_every - 1) {
      for (size_t i = 0; i < n; ++i) {
        const DecodeHome home(e, *with[i].s, what);
        must(api->launch(plans[i], seqs[i], &gb[i]) == 0 && api->read(seqs[i], &b[i]) == 0, "a sequence's own round");
      }
    } else {
      {
        const DecodeHome home(e, sessions.data(), n, what);
        must(api->launch_batch(plans.data(), seqs.data(), gens.data(), int32_t(n)) == 0, "launch_batch");
      }
      ++batches;
      for (size_t i = 0; i < n; ++i) must(api->read(seqs[i], &b[i]) == 0, "a round's entry");
    }
    CK(cudaDeviceSynchronize());
    for (size_t i = 0; i < n; ++i, ++total) {
      same += same_drafted(a[i], b[i]);
      if (!members[i].given) drafted += b[i].n_drafts;
      accepted += b[i].n_accepted;
      stopped += b[i].stopped != 0;
      alone[i].position = a[i].position;
      with[i].position = b[i].position;
      const Left x = left_of(alone[i].s->seq()), y = left_of(seqs[i]);
      same_drafts += x.drafts == y.drafts;
      same_margins += x.margins == y.margins;
      same_probs += std::equal(x.probs.begin(), x.probs.end(), y.probs.begin(), same_prob);
      same_chain += x.chain == y.chain;
      same_kv += x.kv == y.kv;
      same_ring += x.ring == y.ring;
    }
  }
  const Shared after = shared_of(e);
  int states = 0;
  for (size_t i = 0; i < n; ++i) {
    std::vector<uint8_t> x, y;
    const int px = test::saved_state(api, alone[i].s->seq(), &x), py = test::saved_state(api, seqs[i], &y);
    must(px >= 0 && py >= 0, "a checkpoint's bytes");
    states += px == py && x == y;
  }
  check(total > 0 && same == total && drafted > 0 && (!accepts || accepted > 0) && (!stops || stopped > 0),
        what + ": each sequence gets its twin's ring entries, the drafts' margins in them bit for bit and their " +
            "probabilities to the rounding of a sum (" + of(same, total) + " entries, " + std::to_string(drafted) +
            " of the drafter's drafts, " + std::to_string(accepted) + " drafts accepted, " + std::to_string(stopped) +
            " of a stopped sequence)");
  check(same_drafts == total && same_margins == total && same_probs == total && same_chain == total &&
            same_kv == total && same_ring == total,
        what + ": a round leaves of each sequence on the device what it leaves of its twin (of " +
            std::to_string(total) + " rounds, bit for bit: the drafts " + std::to_string(same_drafts) +
            ", their margins " + std::to_string(same_margins) + ", the chain's state " + std::to_string(same_chain) +
            ", the drafter's K/V " + std::to_string(same_kv) + ", the ring " + std::to_string(same_ring) +
            "; to the rounding of a sum: the drafts' probabilities " + std::to_string(same_probs) + ")");
  check(states == int(n), what + ": each sequence's state is the one its rounds alone leave (" + of(states, long(n)) +
                              " checkpoints, byte for byte)");
  const long ran = after.rounds - before.rounds, ran_rows = after.rows - before.rows;
  const long graphed = after.graphed - before.graphed;
  check(ran == batches && ran_rows == long(batches) * rows && (how.own_every > 0 || graphed > 0),
        what + ": the model ran each round's " + std::to_string(rows) + " rows together (" + of(ran, batches) +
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
// rounds, each sequence's pass on its slice of them; no request with penalties (the sequences counted are greedy).
// Of launch_batch's own around the pass (the sequences' copies and waits, the round's graphs) there is nothing here:
// run_batch launches none of it.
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

// The draft steps and the context of a round of sequences that draft chains of these widths (0: plain decoding), each
// at the end of a prompt of its own: what the header says of the kernels the round's drafting and what follows its
// rows launch, beside the same sequences' own.  A round of FLYX_MAX_ROWS rows at most, two chains at its first step.
void steps_together(Engine* e, const std::vector<int>& widths, const std::string& what) {
  const size_t n = widths.size();
  std::vector<std::unique_ptr<Session>> sessions(n);
  std::vector<flyx_plan*> plans(n);
  std::vector<flyx_seq*> seqs(n);
  int rows = 0, chains = 0, widest = 0;
  for (size_t i = 0; i < n; ++i) {
    int position = 0;
    int32_t first = 0;
    sessions[i] = prompted_session(e, seeded_prompt(9 + 2 * int(i), 20 + 10 * int(i), 7 + 2 * int(i)),
                                   greedy_params(), what, &position, &first);
    plans[i] = round_plan_of(*e, widths[i]);
    seqs[i] = sessions[i]->seq();
    rows += widths[i] + 1;
    chains += widths[i] > 0;
    widest = std::max(widest, widths[i]);
  }
  if (!e->bmodel()->batch) throw std::runtime_error(what + ": the model keeps no rounds of several sequences");
  if (rows > FLYX_MAX_ROWS || chains < 2)
    throw std::runtime_error(what + ": the round counted is of " + std::to_string(chains) + " chains and " +
                             std::to_string(rows) + " rows");
  CK(cudaDeviceSynchronize());
  const auto kernels = [](const std::vector<flyx_plan*>& p, const std::vector<flyx_seq*>& q, cuda::BatchPart part) {
    const cuda::BatchPass bp = round_of(p, q);
    return launched_kernels(bp.v.L.st, [&] { cuda::run_batch(bp, part); });
  };
  int own_drafting = 0, own_after = 0;
  for (size_t i = 0; i < n; ++i) {
    own_drafting += kernels({plans[i]}, {seqs[i]}, cuda::kBatchBefore);
    own_after += kernels({plans[i]}, {seqs[i]}, cuda::kBatchAfter);
  }
  const int drafting = kernels(plans, seqs, cuda::kBatchBefore), after = kernels(plans, seqs, cuda::kBatchAfter);
  int beside = 0;  // at each draft step, the sequences past the first
  for (int i = 0; i < widest; ++i) {
    int at = 0;
    for (const int w : widths) at += w > i;
    beside += std::max(at - 1, 0);
  }
  const std::string round = what + ": a round of " + std::to_string(chains) + " chains and " + std::to_string(rows) +
                            " rows";
  check(own_drafting - drafting >= beside,
        round + ": the sequences' draft steps run together (its drafting launches " + std::to_string(drafting) +
            " kernels, the same sequences' own drafting " + std::to_string(own_drafting) + ": " +
            std::to_string(own_drafting - drafting) + " fewer, one at least for each of the " +
            std::to_string(beside) + " sequences past the first over its steps)");
  check(own_after - after >= int(n) - 1,
        round + ": the sequences' context runs together (what follows its rows launches " + std::to_string(after) +
            " kernels, the same sequences' own " + std::to_string(own_after) + ": " +
            std::to_string(own_after - after) + " fewer, one at least for each of the " + std::to_string(n - 1) +
            " sequences past the first)");
}

// A model's rounds of several sequences whose members draft with its EAGLE-4 drafter.
void model_rounds(const std::string& dir, const ModelCase& c) {
  auto e = load(dir, c);
  const flyx_bmodel* m = e->bmodel();
  if (!m->drafters.has(cuda::DrafterKind::kEagle4)) throw std::runtime_error(c.what + ": no EAGLE-4 drafter");
  const cuda::Eagle4Block& b = eagle4_of(m);
  // The drafter's chains: its narrowest, a middle one and its widest of 7 drafts at most.
  std::vector<int> chains;
  for (const int w : e->widths())
    if (w > 0 && w <= 7) chains.push_back(w);
  std::sort(chains.begin(), chains.end());
  if (chains.empty()) throw std::runtime_error(c.what + ": no round of the drafter's drafts");
  const int lo = chains.front(), mid = chains[(chains.size() - 1) / 2], hi = chains.back();
  bool as_said = true;
  for (const cuda::Lin* l : {&b.fc, &b.attn.w_in, &b.attn.w_out, &b.mlp.w_gu, &b.mlp.w_down})
    as_said = as_said && held_as(*l) == c.linears;
  const bool fused = !cuda::generic_impl(round_plan_of(*e, hi)->impl[0]);
  check(as_said && fused == c.fused && e->batch_rows() == FLYX_MAX_WIDE_ROWS,
        c.what + ": the drafter's linears are held as " + held_as(b.attn.w_in) + ", its chain's draft node runs on " +
            "the " + (fused ? "fused" : "generic") + " region, and the model's rounds of several sequences hold " +
            std::to_string(e->batch_rows()) + " rows in all");
  const std::vector<int32_t> p1 = seeded_prompt(20, 10, 7), p2 = seeded_prompt(16, 30, 11),
                             p3 = seeded_prompt(9, 50, 13), p4 = seeded_prompt(14, 70, 17),
                             p5 = seeded_prompt(18, 90, 19), p6 = seeded_prompt(12, 40, 23);
  const flyx_gen_params greedy = greedy_params(), seeded = seeded_params(7), sampled = sampled_params();
  flyx_gen_params limited = greedy, pressed = greedy;
  limited.limit = int(p3.size()) + 6;  // its prompt's tokens and 6 more
  pressed.presence_penalty = 1.5f;
  const std::string x = std::to_string(lo), y = std::to_string(mid), z = std::to_string(hi);
  member_rounds(e.get(),
                {{p1, hi, false, greedy, false, true},
                 {p2, mid, false, pressed, true},
                 {p3, lo, false, limited},
                 {p4, lo, false, sampled}},
                Rounds{}, c.what + ": chains of " + z + ", " + y + ", " + x + " and " + x + " drafts (" +
                              std::to_string(hi + mid + 2 * lo + 4) + " rows)");
  member_rounds(e.get(),
                {{p1, hi, false, greedy, false, true},
                 {p2, hi, false, sampled},
                 {p3, mid, false, limited, false, true},
                 {p4, lo, false, pressed, true},
                 {p5, 7, true, seeded},
                 {p6, 0, false, greedy}},
                Rounds{15, 4}, c.what + ": chains of " + z + ", " + z + ", " + y + " and " + x + " drafts, a lookup " +
                                   "round of 7 and a plain one (" + std::to_string(2 * hi + mid + lo + 13) + " rows)");
  // Sixteen sequences, the most a round's tables hold, every one drafting: a step's rows are the round's sequences.
  // Each its narrowest chain, and in turn a wider one where the model's rounds still hold the rows.
  std::vector<Member> sixteen;
  int rows = FLYX_MAX_ROWS * (lo + 1);
  if (rows > e->batch_rows()) throw std::runtime_error(c.what + ": no round of sixteen of the drafter's chains");
  for (int i = 0; i < FLYX_MAX_ROWS; ++i) {
    const int turn = i % 4 == 0 ? hi : i % 4 == 1 ? mid : lo;
    const int w = rows + turn - lo <= e->batch_rows() ? turn : lo;
    rows += w - lo;
    sixteen.push_back({seeded_prompt(5 + i, 10 + 6 * i, 3 + 2 * i), w, false,
                       i % 5 == 4 ? seeded : i % 5 == 2 ? pressed : greedy, i % 5 == 2, i % 3 == 0});
  }
  member_rounds(e.get(), sixteen, Rounds{},
                c.what + ": sixteen chains of " + z + " drafts at most (" + std::to_string(rows) + " rows)");
  // The round whose kernels are counted: the three chains for as far as FLYX_MAX_ROWS rows hold them beside a
  // sequence that decodes plainly.
  std::vector<int> counted;
  int held = 1;
  for (const int w : {hi, mid, lo}) {
    if (held + w + 1 > FLYX_MAX_ROWS) continue;
    counted.push_back(w);
    held += w + 1;
  }
  counted.push_back(0);
  steps_together(e.get(), counted, c.what);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: eagle4_batch_test <the tiny models' directory>\n");
    return 2;
  }
  flyx::test::print_passes = true;
  register_builtin_backend("cuda", flyx_backend_get_api);
  const std::string dir = argv[1];
  const ModelCase cases[] = {
      {"NVFP4 drafter linears (the tiny Qwen3.5)", "tiny_eagle4.flyx", ""},
      {"bf16 drafter linears (draft_weights=exact)", "tiny_eagle4.flyx", "draft_weights=exact", "bf16"},
      {"drafter linears of Q8_0 blocks (draft_weights=q8)", "tiny_eagle4.flyx", "draft_weights=q8", "blocks"},
      {"the generic regions (fusion=0)", "tiny_eagle4.flyx", "fusion=0", "NVFP4", false},
      {"the target's NVFP4 copy", "tiny_eagle4_nvfp4.flyx", ""},
      {"a sliding window", "tiny_eagle4_window.flyx", ""},
      {"a target of attention alone (the tiny Qwen3)", "tiny_qwen3_eagle4.flyx", ""},
  };
  for (const ModelCase& c : cases) {
    try {
      model_rounds(dir, c);
    } catch (const std::exception& ex) {
      check(false, c.what + ": " + ex.what());
    }
  }
  return flyx::test::finish("eagle4_batch_test");
}
