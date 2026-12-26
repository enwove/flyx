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
//     the first at a step, and what follows the rows by one at least for every sequence past the first, whatever
//     kernels the GPU's tables give the projections of a step's and of the context's rows.  By the defaults' rules
//     (an engine of the model without the GPU's table, the backend option tuning=defaults), under which these models'
//     projections of several rows launch the kernels of one row's, the counts are exact where one launch takes the
//     sequences' drafter caches (cuda::attention_seqs_takes; the round counted is such a round): a draft step
//     launches K kernels however many sequences stand at it, K what a draft more costs a chain of its own, so the
//     round's drafting launches the same sequences' own drafting less K for every sequence past the first at a step
//     (beside an embedding table in blocks a step of several sequences launches one kernel more, which lays their
//     tokens side by side for the table's rows: cuda::copy_ints_seqs, then one launch of the table for them all);
//     and the round's context launches the C kernels of a sequence's own context (its plan's context node,
//     cuda::run_node), so what follows the rows launches the same sequences' own less C for every sequence past the
//     first.  Counted on the graphs that record run_batch's parts ahead of the rows and after them, of the round and
//     of each sequence alone, in a round of FLYX_MAX_ROWS rows at most (the context's projections of more rows are a
//     wide round's launches); the tiny models' vocabularies are ones whose rows a pick selects in one launch whatever
//     their number (cuda::draft_select_rows: a vocabulary of 16384 tokens or more a launch for the rows whose pools
//     the scratch holds).
// The drafter's linears in NVFP4 (as they load beside a float target), in bf16 (draft_weights=exact) and as Q8_0
// blocks (draft_weights=q8), its draft step on the fused region and on the generic one (fusion=0), beside the
// target's NVFP4 copy, with a sliding window, beside a target of attention alone (the tiny Qwen3), and beside a
// target of GGML blocks (the tiny Qwen3.5's GGUF of them, the drafter's directory given with it): the embedding
// table a draft step reads the sequences' tokens' rows of is then in blocks.
//   eagle4_batch_test <the tiny models' directory>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/backend.h"
#include "core/exec/engine.h"
#include "ops/sampling/sampling.h"
#include "tests/backends/cuda/batch_rounds.h"
#include "tests/common/shared_rounds.h"

using namespace flyx;

namespace {

// A model file with an EAGLE-4 drafter as its engines open it (ModelCase; model_rounds opens it with wide rows), how
// the drafter's linears are then held (held_as), whether its chain's draft node runs on the fused region, and how the
// target's embedding table is held, whose rows a draft step reads.
struct ChainCase : ModelCase {
  std::string linears = "NVFP4";
  bool fused = true;
  std::string table = "bf16";
};

const cuda::Eagle4Block& eagle4_of(const flyx_bmodel* m) {
  return cuda::block<cuda::Eagle4Block>(m, m->drafters.block_of(cuda::DrafterKind::kEagle4));
}

// How a linear's weights are held, and an embedding table.
std::string held_as(const cuda::Lin& l) { return l.packed() ? "blocks" : l.q ? "NVFP4" : "bf16"; }
std::string held_as(const cuda::EmbedBlock& e) { return e.blk.data ? "blocks" : "bf16"; }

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

// The members' rounds, by the driver the tests of such rounds share (twin_rounds): `rounds` of them, each a batch of
// all the members (launch_batch), each by its own plan and request, and before it the same round of each one's twin
// alone; every own_every-th round each sequence launches by itself between the rounds with the others (0: none).
// What the header says of a sequence and its twin, and of the model's count of the rounds whose rows it ran together.
void member_rounds(Engine* e, const std::vector<Member>& members, int rounds, int own_every, const std::string& what) {
  const size_t n = members.size();
  auto of = [](long x, long y) { return std::to_string(x) + " of " + std::to_string(y); };
  // Each member with its plan; and where its rounds are given drafts or its drafter drafts by the oracle, with plain
  // decoding by its request (a round of one row after the other) from the token its prompt's end chooses on.
  std::vector<RoundMember> twins;
  int rows = 0;
  bool accepts = false, stops = false;
  for (const Member& mb : members) {
    twins.push_back({mb.prompt, mb.given ? lookup_plan_of(*e, mb.drafts) : round_plan_of(*e, mb.drafts),
                     mb.given ? mb.drafts : 0, mb.g, mb.masked, mb.oracle});
    rows += mb.drafts + 1;
    accepts = accepts || mb.given || mb.oracle;
    stops = stops || mb.g.limit > 0;
    if (mb.given || mb.oracle)
      twins.back().reply = plain_reply(e, mb.prompt, mb.g, mb.masked, rounds * (mb.drafts + 1), what);
  }
  int same = 0, drafted = 0;
  int same_drafts = 0, same_margins = 0, same_probs = 0, same_chain = 0, same_kv = 0, same_ring = 0;
  TwinRounds twin;
  twin.rounds = rounds;
  twin.own_every = own_every;
  twin.round = [&](size_t i, flyx_seq* alone, const flyx_round_result& a, flyx_seq* s, const flyx_round_result& b) {
    CK(cudaDeviceSynchronize());  // (the device has finished the round: left_of)
    same += same_drafted(a, b);
    if (!members[i].given) drafted += b.n_drafts;
    const Left x = left_of(alone), y = left_of(s);
    same_drafts += x.drafts == y.drafts;
    same_margins += x.margins == y.margins;
    same_probs += std::equal(x.probs.begin(), x.probs.end(), y.probs.begin(), same_prob);
    same_chain += x.chain == y.chain;
    same_kv += x.kv == y.kv;
    same_ring += x.ring == y.ring;
  };
  const Shared before = shared_of(e);
  const TwinTally t = twin_rounds(e, twins, twin, what);
  const Shared after = shared_of(e);
  const int total = t.total;
  check(total > 0 && same == total && drafted > 0 && (!accepts || t.accepted > 0) && (!stops || t.stopped > 0),
        what + ": each sequence gets its twin's ring entries, the drafts' margins in them bit for bit and their " +
            "probabilities to the rounding of a sum (" + of(same, total) + " entries, " + std::to_string(drafted) +
            " of the drafter's drafts, " + std::to_string(t.accepted) + " drafts accepted, " +
            std::to_string(t.stopped) + " of a stopped sequence)");
  check(same_drafts == total && same_margins == total && same_probs == total && same_chain == total &&
            same_kv == total && same_ring == total,
        what + ": a round leaves of each sequence on the device what it leaves of its twin (of " +
            std::to_string(total) + " rounds, bit for bit: the drafts " + std::to_string(same_drafts) +
            ", their margins " + std::to_string(same_margins) + ", the chain's state " + std::to_string(same_chain) +
            ", the drafter's K/V " + std::to_string(same_kv) + ", the ring " + std::to_string(same_ring) +
            "; to the rounding of a sum: the drafts' probabilities " + std::to_string(same_probs) + ")");
  check(t.states == int(n), what + ": each sequence's state is the one its rounds alone leave (" +
                                of(t.states, long(n)) + " checkpoints, byte for byte)");
  const long ran = after.rounds - before.rounds, ran_rows = after.rows - before.rows;
  const long graphed = after.graphed - before.graphed;
  check(ran == t.launched && ran_rows == long(t.launched) * rows && (own_every > 0 || graphed > 0),
        what + ": the model ran each round's " + std::to_string(rows) + " rows together (" + of(ran, t.launched) +
            " rounds, " + std::to_string(ran_rows) + " rows; " + std::to_string(graphed) +
            " of the rounds from a graph)");
}

// What the drafting of a round of several sequences and what follows its rows launch, beside the same sequences' own
// (counted_round).
struct RoundKernels {
  std::string round;            // the round, as a check names it
  int sequences, beside;        // its sequences; the sequences past the first at a draft step, over its steps
  int laid;                     // its steps of several sequences beside an embedding table in blocks (else 0)
  int drafting, after;          // the round's kernels ahead of its rows and after them
  int own_drafting, own_after;  // the same sequences' there, each alone
  int step, context;            // a draft step's of a chain of its own; a sequence's own context's
  bool taken, alike;            // one launch takes the sequences' drafter caches; that step and context are every one's
};

// The kernels of a round of sequences that draft chains of these widths (0: plain decoding), each at the end of a
// prompt of its own, on the graphs that record its parts.  A round of FLYX_MAX_ROWS rows at most, two chains at its
// first step, its widest chain wider than its narrowest.
RoundKernels counted_round(Engine* e, const std::vector<int>& widths, const std::string& what) {
  const size_t n = widths.size();
  std::vector<std::unique_ptr<Session>> sessions(n);
  std::vector<flyx_plan*> plans(n);
  std::vector<flyx_seq*> seqs(n);
  const flyx_gen_params greedy = greedy_params();
  const std::vector<const flyx_gen_params*> gens(n, &greedy);
  int rows = 0, chains = 0;
  size_t widest = 0, narrowest = n;  // the widest chain and the narrowest
  for (size_t i = 0; i < n; ++i) {
    int position = 0;
    int32_t first = 0;
    sessions[i] = prompted_session(e, seeded_prompt(9 + 2 * int(i), 20 + 10 * int(i), 7 + 2 * int(i)), greedy, what,
                                   &position, &first);
    plans[i] = round_plan_of(*e, widths[i]);
    seqs[i] = sessions[i]->seq();
    rows += widths[i] + 1;
    chains += widths[i] > 0;
    if (widths[i] > widths[widest]) widest = i;
    if (widths[i] > 0 && (narrowest == n || widths[i] < widths[narrowest])) narrowest = i;
  }
  if (!e->bmodel()->batch) throw std::runtime_error(what + ": the model keeps no rounds of several sequences");
  if (rows > FLYX_MAX_ROWS || chains < 2 || widths[narrowest] == widths[widest])
    throw std::runtime_error(what + ": the round counted is of " + std::to_string(chains) + " chains and " +
                             std::to_string(rows) + " rows, its widest chain of " + std::to_string(widths[widest]) +
                             " drafts");
  CK(cudaDeviceSynchronize());
  // (the round as launch_batch hands it to run_batch; of launch_batch's own around it, the sequences' copies and
  // waits and the round's graphs, there is nothing here: run_batch launches none of it)
  int order[FLYX_MAX_ROWS];
  const auto round_of = [&](const std::vector<flyx_plan*>& p, const std::vector<flyx_seq*>& q) {
    return cuda::batch_pass(p.data(), q.data(), gens.data(), int(p.size()), order);
  };
  const auto kernels = [&](const std::vector<flyx_plan*>& p, const std::vector<flyx_seq*>& q, cuda::BatchPart part) {
    return recorded_kernels(round_of(p, q), part);
  };
  // A sequence's own context: its plan's context node, as its own round runs it.
  const auto context = [&](size_t i) {
    const cuda::BatchPass alone = round_of({plans[i]}, {seqs[i]});
    const cuda::Pass& ps = alone.seq[0];
    for (size_t k = 0; k < ps.p->nodes.size(); ++k)
      if (ps.p->nodes[k].kind == FLYX_NODE_CONTEXT)
        return recorded(alone, [&] { cuda::run_node(ps, ps.p->nodes[k], ps.p->block[k]); });
    throw std::runtime_error(what + ": a round's plan without the drafter's context");
  };
  RoundKernels k{};
  k.round = what + ": a round of " + std::to_string(chains) + " chains and " + std::to_string(rows) + " rows";
  k.sequences = int(n);
  std::vector<int> own(n);
  for (size_t i = 0; i < n; ++i) {
    own[i] = kernels({plans[i]}, {seqs[i]}, cuda::kBatchBefore);
    k.own_drafting += own[i];
    k.own_after += kernels({plans[i]}, {seqs[i]}, cuda::kBatchAfter);
  }
  // A draft step's kernels: what a draft more costs a chain of its own, from the narrowest chain to each wider one.
  // A sequence's context's: the same for every sequence.
  k.step = (own[widest] - own[narrowest]) / (widths[widest] - widths[narrowest]);
  k.context = context(0);
  k.alike = true;
  for (size_t i = 0; i < n; ++i)
    k.alike = k.alike && context(i) == k.context &&
              (widths[i] == 0 || own[i] - own[narrowest] == (widths[i] - widths[narrowest]) * k.step);
  // The round: whether one launch takes its sequences, as its context has them (each one's rows of the round's).
  const cuda::BatchPass bp = round_of(plans, seqs);
  const cuda::Eagle4Block& b = eagle4_of(e->bmodel());
  const cuda::AttnBlock& a = b.attn;
  std::vector<cuda::AttnSeq> caches;
  for (size_t i = 0; i < n; ++i)
    caches.push_back(cuda::AttnSeq{bp.seq[i].s->kv[size_t(a.kv)].ref(), bp.seq[i].s->P, bp.first[i], bp.seq[i].rows});
  k.taken = cuda::attention_seqs_takes(caches.data(), int(n), a.nh, a.nkv, a.hd, b.window, bp.v.L);
  k.drafting = recorded_kernels(bp, cuda::kBatchBefore);
  k.after = recorded_kernels(bp, cuda::kBatchAfter);
  const bool blocks = cuda::block<cuda::EmbedBlock>(e->bmodel(), b.embed).blk.data != nullptr;
  for (int i = 0; i < widths[widest]; ++i) {
    int at = 0;
    for (const int w : widths) at += w > i;
    k.beside += std::max(at - 1, 0);
    k.laid += blocks && at > 1;
  }
  return k;
}

// The sequences' draft steps and their context run together, whatever kernels the GPU's tables give the projections of
// their rows: fewer kernels than the same sequences' own, by one at least for every sequence past the first.
void steps_together(const RoundKernels& k) {
  check(k.own_drafting - k.drafting >= k.beside,
        k.round + ": the sequences' draft steps run together (its drafting launches " + std::to_string(k.drafting) +
            " kernels, the same sequences' own drafting " + std::to_string(k.own_drafting) + ": " +
            std::to_string(k.own_drafting - k.drafting) + " fewer, one at least for each of the " +
            std::to_string(k.beside) + " sequences past the first over its steps)");
  check(k.own_after - k.after >= k.sequences - 1,
        k.round + ": the sequences' context runs together (what follows its rows launches " +
            std::to_string(k.after) + " kernels, the same sequences' own " + std::to_string(k.own_after) + ": " +
            std::to_string(k.own_after - k.after) + " fewer, one at least for each of the " +
            std::to_string(k.sequences - 1) + " sequences past the first)");
}

// The counts of a round whose sequences one launch takes, by rules that give a projection of several rows the kernels
// of one row's: a draft step and the context launch the kernels of one sequence's own however many sequences they
// have, and beside an embedding table in blocks a step of several sequences one more, which lays their tokens side by
// side for the table's rows.
void steps_once(const RoundKernels& k) {
  const int past = k.sequences - 1;
  const std::string step = std::to_string(k.step), laid = std::to_string(k.laid);
  check(k.taken && k.alike,
        k.round + ": one launch takes its sequences' drafter caches" + (k.taken ? "" : " (it does not)") +
            ", a draft step of a chain of its own launches " + std::to_string(k.step) +
            " kernels and a sequence's own context " + std::to_string(k.context) +
            (k.alike ? "" : " (not for every sequence)"));
  check(k.drafting == k.own_drafting - k.beside * k.step + k.laid,
        k.round + ": a draft step launches " + step + " kernels however many sequences stand at it" +
            (k.laid ? ", and one more that lays the tokens of several side by side for the embedding table's blocks"
                    : "") +
            " (its drafting launches " + std::to_string(k.drafting) + " kernels; the same sequences' own drafting " +
            std::to_string(k.own_drafting) + ", less " + step + " for each of the " + std::to_string(k.beside) +
            " sequences past the first over its steps" +
            (k.laid ? ", plus one for each of its " + laid + " steps of several sequences" : "") + ": " +
            std::to_string(k.own_drafting - k.beside * k.step + k.laid) + ")");
  check(k.after == k.own_after - past * k.context,
        k.round + ": its context launches the " + std::to_string(k.context) + " kernels of one sequence's (what "
            "follows its rows launches " + std::to_string(k.after) + " kernels; the same sequences' own " +
            std::to_string(k.own_after) + ", less " + std::to_string(k.context) + " for each of the " +
            std::to_string(past) + " sequences past the first: " +
            std::to_string(k.own_after - past * k.context) + ")");
}

// A model's rounds of several sequences whose members draft with its EAGLE-4 drafter.
void model_rounds(const std::string& dir, const ChainCase& c) {
  auto e = load(dir, c, "wide=1");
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
  const std::string table = held_as(cuda::block<cuda::EmbedBlock>(m, b.embed));
  check(as_said && table == c.table && fused == c.fused && e->batch_rows() == FLYX_MAX_WIDE_ROWS,
        c.what + ": the drafter's linears are held as " + held_as(b.attn.w_in) + ", the embedding table its steps " +
            "read as " + table + ", its chain's draft node runs on the " + (fused ? "fused" : "generic") +
            " region, and the model's rounds of several sequences hold " + std::to_string(e->batch_rows()) +
            " rows in all");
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
                12, 0, c.what + ": chains of " + z + ", " + y + ", " + x + " and " + x + " drafts (" +
                           std::to_string(hi + mid + 2 * lo + 4) + " rows)");
  member_rounds(e.get(),
                {{p1, hi, false, greedy, false, true},
                 {p2, hi, false, sampled},
                 {p3, mid, false, limited, false, true},
                 {p4, lo, false, pressed, true},
                 {p5, 7, true, seeded},
                 {p6, 0, false, greedy}},
                15, 4, c.what + ": chains of " + z + ", " + z + ", " + y + " and " + x + " drafts, a lookup " +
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
  member_rounds(e.get(), sixteen, 12, 0,
                c.what + ": sixteen chains of " + z + " drafts at most (" + std::to_string(rows) + " rows)");
  // The round whose kernels are counted: the three chains for as far as FLYX_MAX_ROWS rows hold them beside a
  // sequence that decodes plainly, on the model's engine and on one of the model without the GPU's table.
  std::vector<int> counted;
  int held = 1;
  for (const int w : {hi, mid, lo}) {
    if (held + w + 1 > FLYX_MAX_ROWS) continue;
    counted.push_back(w);
    held += w + 1;
  }
  counted.push_back(0);
  steps_together(counted_round(e.get(), counted, c.what));
  steps_once(counted_round(load(dir, c, "tuning=defaults").get(), counted, c.what + ", by the defaults' rules"));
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
  const ChainCase cases[] = {
      {{.what = "NVFP4 drafter linears (the tiny Qwen3.5)", .file = "tiny_eagle4.flyx", .drafter = "eagle4"}},
      {{.what = "bf16 drafter linears (draft_weights=exact)",
        .file = "tiny_eagle4.flyx",
        .drafter = "eagle4",
        .options = "draft_weights=exact"},
       "bf16"},
      {{.what = "drafter linears of Q8_0 blocks (draft_weights=q8)",
        .file = "tiny_eagle4.flyx",
        .drafter = "eagle4",
        .options = "draft_weights=q8"},
       "blocks"},
      {{.what = "the generic regions (fusion=0)",
        .file = "tiny_eagle4.flyx",
        .drafter = "eagle4",
        .options = "fusion=0"},
       "NVFP4", false},
      {{.what = "the target's NVFP4 copy", .file = "tiny_eagle4_nvfp4.flyx", .drafter = "eagle4"}},
      {{.what = "a sliding window", .file = "tiny_eagle4_window.flyx", .drafter = "eagle4"}},
      {{.what = "a target of attention alone (the tiny Qwen3)", .file = "tiny_qwen3_eagle4.flyx", .drafter = "eagle4"}},
      {{.what = "a target of GGML blocks, its embedding table too (the tiny Qwen3.5's GGUF, the drafter beside it)",
        .file = "tiny_q8.gguf",
        .drafter = "eagle4",
        .drafter_file = "hf_eagle4"},
       "blocks", true, "blocks"},
  };
  for (const ChainCase& c : cases) {
    try {
      model_rounds(dir, c);
    } catch (const std::exception& ex) {
      check(false, c.what + ": " + ex.what());
    }
  }
  return flyx::test::finish("eagle4_batch_test");
}
