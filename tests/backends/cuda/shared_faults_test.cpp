// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A round of several sequences that fails (flyx_backend_api::launch_batch, backends/cuda/runtime/runner.cpp), by the
// backend's own fault point (batch_fault_for_test): a driver call refused at the launch of the round's rows, behind
// its sequences' accept and commit, at its events, or ahead of a sequence's submission where a batch's rounds go out
// one after the other.  What the ABI says of it:
//   - launch_batch fails only before anything of the round is out.  Its caller then launches the batch's rounds one
//     by one, and each sequence gets what it gets alone: nothing of the refused round ran.
//   - A round is out once its launches begin (a first kernel's refusal too: a graph of the whole round that is
//     refused is the one launch that leaves nothing out).  A round that fails once it is out is not launch_batch's
//     failure but each of its sequences' own: the sequence's read reports it, after its rounds before, and once.
//     The round is in no sequence's accounts, and what it wrote of a sequence's state is unknown: no round is
//     launched on it (launch and launch_batch refuse the sequence) and no row of its logits is read (logits refuses
//     the sequence, the round's lead too, whose buffers may hold the failed round's rows) before its state is
//     recovered, by a rewind to zero and its prompt again or by a checkpoint restored.  Its rounds after that, with
//     the other sequences again, are those of a sequence that never failed, and the row it reads after its prompt
//     again is its twin's.
//   - Where a batch's rounds go out one after the other (a model whose PLE table is read from its file), a sequence
//     refused at its submission once another's round is out fails alone, nothing of its round out: its read reports
//     the failure where that round's entry would be, after its rounds before and before any it launched since
//     (refused_member).
// The sequences' twins run every round alone and never fail: a sequence is held to its twin's ring entries, each
// draft's probability and margin among them (a sequence that drafts in a shared round drafts by its own plan's node).
// On a stack of relative-position attention (regions/batch_rel.cpp: the rows' pass a graph of its own between the
// sequences' own launches; plain decoding and DSpark's drafts) and on one of hyper-connections (regions/batch_hc.cpp:
// whole rounds; plain decoding and the MTP layer's drafts): two sequences and four, rounds launched kernel by kernel
// and from their graph, with and without a round before the failing one still unread.  And on run_batch's own blocks,
// which no stack runs, in rounds of more than FLYX_MAX_ROWS rows in all (the tiny Qwen3.5 under the backend option
// wide=1: whole rounds; plain decoding beside the MTP layer's widest chain): the same of two sequences and four.
//   shared_faults_test rel <the tiny Inkling-2 models' directory> | hc <the tiny Qwen4Exp models' directory> |
//                      wide <the tiny models' directory>
// (a run a stack and one for the rounds no stack runs, so that one's failure does not hide another's)
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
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

// A sequence of the failing round: its prompt, and its rounds' plan by the drafts of the engine's drafter (0: plain
// decoding).
struct Member {
  std::vector<int32_t> prompt;
  int drafts = 0;
};

// How a sequence's state is recovered after the failure: a rewind to zero and its prompt again, or the checkpoint
// taken at its prompt's end restored.
enum class Recovery { kRewind, kRestore };

// How the failing round's rows are launched.  kKernels: one kernel after the other (the round is the first its
// sequences run together: no graph is captured at a first launch).  kGraph: from their graph (nine rounds before it:
// a graph is captured by the eighth launch of the same sequences and plans at the latest).  kEither: whichever the
// rounds before it make it, where the outcome is the same.
enum class Rows { kEither, kKernels, kGraph };

struct Case {
  std::string what;
  std::vector<Member> members;
  int before = 2;                     // the rounds the sequences run together before the failing one
  int point = cuda::kBatchFaultRows;  // where the failing round fails (cuda::BatchFault)
  Rows rows = Rows::kEither;
  bool own = true;     // the failure is the sequences' own (false: launch_batch's, nothing of the round out)
  bool unread = false; // a round of theirs before the failing one is still unread when it fails
  Recovery recovery = Recovery::kRewind;
  // Each sequence's row 0 of the head's logits is asked for after the failure, and again once a rewind to zero and
  // its prompt again have recovered it (that prompt's last pass scores the row).
  bool logits = false;
};

// The ring entries of rounds the sequences ran together: those that are their twins' (same_round), those of a round
// with drafts, and of these the ones that carry their drafts' probability.
struct Tally {
  int entries = 0, same = 0, drafted = 0, scored = 0;
  bool holds() const { return entries > 0 && same == entries && scored == drafted; }
  std::string text() const {
    return std::to_string(same) + " of " + std::to_string(entries) + " ring entries, " + std::to_string(scored) +
           " of the " + std::to_string(drafted) + " with drafts carrying their probability and margin";
  }
};

void failed_round(Engine* e, const Case& c) {
  const auto* api = e->api();
  const size_t n = c.members.size();
  const flyx_gen_params g = greedy_params();
  auto must = [&](bool ok, const char* at) {
    if (!ok) throw std::runtime_error(c.what + ": " + at + ": " + api->last_error());
  };
  auto said = [&](const char* text) { return std::string(api->last_error()).find(text) != std::string::npos; };
  auto of = [](int x, size_t y) { return std::to_string(x) + " of " + std::to_string(y); };
  const bool restores = c.recovery == Recovery::kRestore;
  struct Seq {
    std::unique_ptr<Session> s;
    int end = 0;        // the tokens at its prompt's end
    int32_t first = 0;  // the token its prompt's end chose
  };
  std::vector<Seq> alone(n), together(n);
  std::vector<flyx_plan*> plans(n);
  std::vector<const flyx_gen_params*> gens(n, &g);
  std::vector<flyx_seq*> seqs(n);
  std::vector<Session*> sessions(n);  // seqs' sessions: a round's decode homes are theirs
  for (size_t i = 0; i < n; ++i) {
    plans[i] = round_plan_of(*e, c.members[i].drafts);
    for (Seq* q : {&alone[i], &together[i]}) {
      q->s = prompted_session(e, c.members[i].prompt, g, c.what, &q->end, &q->first, restores);
      if (restores) must(api->checkpoint(q->s->seq(), 0) == q->end, "a checkpoint at the prompt's end");
    }
    seqs[i] = together[i].s->seq();
    sessions[i] = together[i].s.get();
  }
  // The model's rounds of several sequences, by the backend's own count of them and of its graphs' launches.
  const cuda::BatchRounds* B = seqs[0]->m->batch.get();
  if (!B) throw std::runtime_error(c.what + ": a model whose sequences share no rounds");
  // A round of each twin alone, under its decode home, read.  A round of the sequences together, launched: under
  // their decode homes (together_round), or under the ones its caller holds (launch_together).
  auto alone_round = [&](std::vector<flyx_round_result>* out) {
    out->assign(n, flyx_round_result{});
    for (size_t i = 0; i < n; ++i) {
      const DecodeHome home(e, *alone[i].s, c.what);
      must(api->launch(plans[i], alone[i].s->seq(), &g) == 0 && api->read(alone[i].s->seq(), &(*out)[i]) == 0,
           "a round alone");
    }
  };
  auto launch_together = [&] { return api->launch_batch(plans.data(), seqs.data(), gens.data(), int32_t(n)); };
  auto together_round = [&] {
    const DecodeHome home(e, sessions.data(), n, c.what);
    return launch_together();
  };
  // `rounds` rounds of the sequences together, each read and held to its twin's.
  auto same_rounds = [&](int rounds) {
    Tally t;
    for (int r = 0; r < rounds; ++r) {
      std::vector<flyx_round_result> a;
      alone_round(&a);
      must(together_round() == 0, "launch_batch");
      for (size_t i = 0; i < n; ++i) {
        flyx_round_result b{};
        must(api->read(seqs[i], &b) == 0, "a round's entry");
        ++t.entries;
        t.same += same_round(a[i], b);
        t.drafted += b.n_drafts > 0;
        t.scored += b.n_drafts > 0 && b.draft_prob[0] > 0.f;
      }
    }
    return t;
  };

  if ((c.rows == Rows::kKernels && (c.before != 0 || c.unread)) || (c.rows == Rows::kGraph && c.before < 9))
    throw std::logic_error(c.what + ": the case's rounds before the failing one do not give its rows that launch");
  if (c.logits && (!c.own || restores))
    throw std::logic_error(c.what + ": logits are asked for where the failure is the sequences' own and a rewind "
                                    "recovers them");
  std::vector<float> row(c.logits ? size_t(e->model().desc().vocab) : 0), twin_row(row.size());
  const long launched = B->launched;
  Tally t = same_rounds(c.before);
  if (c.before > 0)
    check(t.holds() && B->launched - launched == c.before,
          c.what + ": before the failure the sequences run " + std::to_string(B->launched - launched) +
              " rounds with their rows together, each one what it gets alone (" + t.text() + ")");
  std::vector<flyx_round_result> unread;
  if (c.unread) alone_round(&unread);

  // The failing round, and the round before it that stays unread, under one publication of the sequences' decode
  // homes, made before the fault point is set: a home published between the two, where the allocator does not hold
  // it among its active decode homes (PlanAllocator::prepare), would wait for the round in flight (DecodeHome), and
  // with the point set nothing is launched but the failing round.
  const int rc = [&] {
    const DecodeHome home(e, sessions.data(), n, c.what);
    if (c.unread) must(launch_together() == 0, "the round before the failing one");
    cuda::batch_fault_for_test(c.point);
    return launch_together();
  }();
  const bool named = rc != 0 && said("batch_fault_for_test");
  cuda::batch_fault_for_test(cuda::kBatchFaultNone);  // (taken once: none is left for a later round)
  bool at_graph = false;  // a graph whose last launch is this round's (BatchRounds::CachedGraph::used)
  for (const auto& kept : B->graphs) at_graph = at_graph || kept.second.used == uint64_t(B->launched);
  if (c.rows != Rows::kEither)
    check(at_graph == (c.rows == Rows::kGraph),
          c.what + (c.rows == Rows::kGraph ? ": the failing round comes to its graph's launch"
                                           : ": the failing round's rows are launched kernel by kernel"));
  check((rc == 0) == c.own,
        c.what + (c.own ? ": a round that fails once its launches have begun is not launch_batch's failure"
                        : ": a round refused before anything of it is out is launch_batch's failure") +
            " (it returned " + std::to_string(rc) +
            (at_graph ? "; its rows from their graph)" : "; its rows kernel by kernel)"));

  if (rc != 0) {
    // The caller's part with a refused batch: its rounds again, one by one.
    check(named, c.what + ": launch_batch's error names the failure");
    std::vector<flyx_round_result> a;
    alone_round(&a);
    int earlier = 0, again = 0;
    for (size_t i = 0; i < n; ++i) {
      flyx_round_result b{};
      if (c.unread) earlier += api->read(seqs[i], &b) == 0 && same_round(unread[i], b);
      const DecodeHome home(e, *sessions[i], c.what);
      again += api->launch(plans[i], seqs[i], &g) == 0 && api->read(seqs[i], &b) == 0 && same_round(a[i], b);
    }
    if (c.unread)
      check(earlier == int(n), c.what + ": each sequence reads its round before the refused one (" + of(earlier, n) +
                                   ")");
    check(again == int(n), c.what + ": the refused batch's rounds launched one by one give each sequence what it "
                                    "gets alone (" + of(again, n) + ")");
  } else {
    int earlier = 0, reported = 0, once = 0, refused = 0;
    for (size_t i = 0; i < n; ++i) {
      flyx_round_result b{};
      if (c.unread) earlier += api->read(seqs[i], &b) == 0 && same_round(unread[i], b);
      reported += api->read(seqs[i], &b) != 0 && said("batch_fault_for_test");
      once += api->read(seqs[i], &b) != 0 && said("no round in flight");
      const DecodeHome home(e, *sessions[i], c.what);
      refused += api->launch(plans[i], seqs[i], &g) != 0 && said("failed round");
    }
    const bool batch_refused = together_round() != 0 && said("failed round");
    if (c.unread)
      check(earlier == int(n), c.what + ": each sequence reads its round before the failed one first (" +
                                   of(earlier, n) + ")");
    check(reported == int(n), c.what + ": each sequence's read reports the round's failure (" + of(reported, n) + ")");
    check(once == int(n), c.what + ": and reports it once (" + of(once, n) + ")");
    check(refused == int(n) && batch_refused,
          c.what + ": no round is launched on what the failed round left, alone (" + of(refused, n) +
              " refused) or together (" + (batch_refused ? "refused" : "launched") + ")");
    if (c.logits) {
      int unknown = 0;
      for (size_t i = 0; i < n; ++i) unknown += api->logits(seqs[i], 0, row.data()) != 0 && said("failed round");
      check(unknown == int(n), c.what + ": no row of the logits is read of what the failed round left (" +
                                   of(unknown, n) + " refused)");
    }
    // Each sequence's state recovered, and its twin's brought to the same place the same way.
    for (size_t i = 0; i < n; ++i)
      for (Seq* q : {&alone[i], &together[i]}) {
        flyx_seq* s = q->s->seq();
        if (restores) {
          must(api->restore(s, 0, q->first) == q->end, "the checkpoint at the prompt's end restored");
        } else {
          must(api->rewind(s, 0, 0) == 1, "a rewind to zero");
          prompt_passes(e, *q->s, c.members[i].prompt, g, c.what);
        }
      }
    if (c.logits) {
      int own_rows = 0;
      for (size_t i = 0; i < n; ++i)
        own_rows += api->logits(alone[i].s->seq(), 0, twin_row.data()) == 0 &&
                    api->logits(seqs[i], 0, row.data()) == 0 &&
                    std::memcmp(row.data(), twin_row.data(), row.size() * sizeof(float)) == 0;
      check(own_rows == int(n), c.what + ": after a rewind to zero and its prompt again a sequence reads that "
                                    "prompt's row of the logits, its twin's bits (" + of(own_rows, n) + ")");
    }
  }
  t = same_rounds(3);
  check(t.holds(),
        c.what + (rc != 0 ? ": the rounds after it, together again, give each sequence what it gets alone ("
                  : restores ? ": after its checkpoint is restored a sequence's rounds with the others are those "
                               "of a sequence that never failed ("
                             : ": after a rewind to zero and its prompt again a sequence's rounds with the others "
                               "are those of a sequence that never failed (") +
            t.text() + ")");
}

// A batch of two plain sequences whose rounds go out one after the other, the second one refused at its submission
// (cuda::kBatchFaultSerial) with a round of its own before the batch still unread.  launch_batch does not fail (the
// first sequence's round is out, and would run again), and the first sequence reads its round.  The refused one has
// two rounds launched and unread, the failed one among them (FLYX_MAX_IN_FLIGHT): it reads the round before the
// batch, launches its next round with the failure unread, and reads the failure, once, ahead of that round.  Each
// round it reads is its twin's round alone.
void refused_member(Engine* e, const std::string& what) {
  const auto* api = e->api();
  const flyx_gen_params g = greedy_params();
  auto must = [&](bool ok, const char* at) {
    if (!ok) throw std::runtime_error(what + ": " + at + ": " + api->last_error());
  };
  auto said = [&](const char* text) { return std::string(api->last_error()).find(text) != std::string::npos; };
  flyx_plan* plain = round_plan_of(*e, 0);
  const std::vector<int32_t> prompt = seeded_prompt(16, 30, 11, 150);
  int end = 0;
  int32_t first = 0;
  const auto lead = prompted_session(e, seeded_prompt(20, 10, 7, 150), g, what, &end, &first);
  const auto twin = prompted_session(e, prompt, g, what, &end, &first);
  const auto refused = prompted_session(e, prompt, g, what, &end, &first);
  flyx_round_result alone[2]{};
  for (flyx_round_result& r : alone) {
    const DecodeHome home(e, *twin, what);
    must(api->launch(plain, twin->seq(), &g) == 0 && api->read(twin->seq(), &r) == 0, "a round alone");
  }
  flyx_plan* plans[] = {plain, plain};
  flyx_seq* seqs[] = {lead->seq(), refused->seq()};
  const flyx_gen_params* gens[] = {&g, &g};
  Session* sessions[] = {lead.get(), refused.get()};
  const cuda::BatchRounds& B = *seqs[0]->m->batch;
  const long together = B.launched;
  // The round before the batch and the batch under one publication of the two sequences' decode homes, as
  // failed_round's.
  const int rc = [&] {
    const DecodeHome home(e, sessions, 2, what);
    must(api->launch(plain, seqs[1], &g) == 0, "the round before the batch");
    cuda::batch_fault_for_test(cuda::kBatchFaultSerial);
    const int batch = api->launch_batch(plans, seqs, gens, 2);
    cuda::batch_fault_for_test(cuda::kBatchFaultNone);  // (taken once: none is left for a later round)
    return batch;
  }();
  check(rc == 0 && B.launched == together,
        what + ": a sequence refused once another's round is out is not launch_batch's failure (it returned " +
            std::to_string(rc) + "), the batch's rounds one after the other");
  check(seqs[1]->failed_launch.find("batch_fault_for_test") != std::string::npos && seqs[1]->pending.size() == 1,
        what + ": the refused sequence keeps the failure, the round before the batch its one entry to read");
  flyx_round_result r{};
  check(api->read(seqs[0], &r) == 0 && api->read(seqs[0], &r) != 0 && said("no round in flight"),
        what + ": the sequence before it reads its round, once");
  check(api->read(seqs[1], &r) == 0 && same_round(alone[0], r),
        what + ": the refused sequence reads the round it launched before the batch first");
  {
    const DecodeHome home(e, *sessions[1], what);
    must(api->launch(plain, seqs[1], &g) == 0, "the round after the batch");  // (the failure still to read)
  }
  check(api->read(seqs[1], &r) != 0 && said("batch_fault_for_test"),
        what + ": then its failure, before the round it launched after the batch");
  check(api->read(seqs[1], &r) == 0 && same_round(alone[1], r), what + ": then that round, the one it gets alone");
  check(api->read(seqs[1], &r) != 0 && said("no round in flight"), what + ": and its failure once");
}

// The engine of a model file on the CUDA backend linked into this program (the fault point is that backend's).
std::unique_ptr<Engine> load(const std::string& path, EngineOptions opt, const std::string& what) {
  opt.backend = "cuda";
  opt.prefill_chunk = 32;
  auto e = std::make_unique<Engine>();
  std::string err;
  if (!e->load(path, opt, &err)) throw std::runtime_error(what + ": load: " + err);
  if (e->api() != flyx_backend_get_api())
    throw std::runtime_error(what + ": the engine took another CUDA backend than the one linked into this test");
  return e;
}

void run(Engine* e, std::initializer_list<Case> cases) {
  for (const Case& c : cases) {
    try {
      failed_round(e, c);
    } catch (const std::exception& ex) {
      cuda::batch_fault_for_test(cuda::kBatchFaultNone);
      check(false, std::string(ex.what()));
    }
  }
}

// A stack of relative-position attention and MoE blocks (the tiny Inkling-2): the rows' pass a graph of its own, each
// sequence's drafting and its rows' tokens launched ahead of it, its accept and commit behind it.  The default load:
// its weights paged objects the decode plan holds on the GPU (the tiny file's every one), so its rounds share their
// rows.
void rel_stack(const std::string& model, const std::string& dspark) {
  const std::vector<int32_t> p1 = seeded_prompt(20, 10, 7), p2 = seeded_prompt(16, 30, 11),
                             p3 = seeded_prompt(9, 50, 13), p4 = seeded_prompt(14, 70, 17);
  {
    EngineOptions opt;
    opt.max_ctx = 512;
    opt.lookup = false;
    opt.speculative = true;
    opt.drafter = "dspark";
    opt.drafter_files = {dspark};
    auto e = load(model, opt, "relative attention, DSpark");
    const std::vector<Member> two = {{p1, 0}, {p2, 0}}, four = {{p1, 0}, {p2, 2}, {p3, 1}, {p4, 0}};
    const std::string t = "relative attention: ";
    run(e.get(),
        {{t + "two plain sequences, the first kernel of the rows refused", two, 0, cuda::kBatchFaultRows,
          Rows::kKernels},
         {t + "four sequences (plain, DSpark 2 and 1, plain), the rows' graph refused", four, 9,
          cuda::kBatchFaultRows, Rows::kGraph},
         {t + "two plain sequences, the rows' graph refused, a round before it unread", two, 9,
          cuda::kBatchFaultRows, Rows::kGraph, true, true},
         {t + "four sequences (plain, DSpark 2 and 1, plain), refused behind their accept and commit, a round "
              "before it unread",
          four, 2, cuda::kBatchFaultOwn, Rows::kEither, true, true},
         {t + "two plain sequences, refused behind their accept and commit, the rows from their graph", two, 9,
          cuda::kBatchFaultOwn, Rows::kGraph},
         {t + "four sequences (plain, DSpark 2 and 1, plain), refused behind their accept and commit, its first "
              "round",
          four, 0, cuda::kBatchFaultOwn, Rows::kKernels},
         {t + "four sequences (plain, DSpark 2 and 1, plain), refused at the round's events", four, 2,
          cuda::kBatchFaultDone}});
  }
  {
    EngineOptions opt;
    opt.max_ctx = 512;
    opt.lookup = false;
    opt.speculative = false;
    opt.drafter = "none";
    opt.width = 0;
    auto e = load(model, opt, "relative attention, plain decoding");
    const std::vector<Member> two = {{p1, 0}, {p2, 0}}, four = {{p1, 0}, {p2, 0}, {p3, 0}, {p4, 0}};
    const std::string t = "relative attention, checkpoints: ";
    run(e.get(),
        {{t + "two plain sequences, refused behind their accept and commit", two, 3, cuda::kBatchFaultOwn,
          Rows::kEither, true, false, Recovery::kRestore},
         {t + "four plain sequences, the rows' graph refused, a round before it unread", four, 9,
          cuda::kBatchFaultRows, Rows::kGraph, true, true, Recovery::kRestore}});
    // The sequences' first round together, failed behind its last launch: until then each one's logits were its own
    // (its prompt's last pass scored them), and the lead's now hold the failed round's rows.
    run(e.get(), {{"relative attention, logits: two plain sequences, refused at the round's events, its first round",
                   two, 0, cuda::kBatchFaultDone, Rows::kEither, true, false, Recovery::kRewind, true}});
  }
}

// A stack of hyper-connections (the tiny Qwen4-35B-A3B's shape, its PLE table on the GPU): whole rounds, launched
// kernel by kernel or as one graph, which launches nothing where it is refused.  Both engines read every position of
// the K/V (kv_method exact): the planner may otherwise keep the sparse layers' K/V in page-locked host memory, read in
// place, and the rounds of a model whose K/V is read from the host run one sequence after the other.  A third engine,
// the same but for the PLE table, read from its file: no stack takes such a model (hc_model), and a batch's rounds
// go out one after the other.
void hc_stack(const std::string& model) {
  const std::vector<int32_t> p1 = seeded_prompt(20, 10, 7, 150), p2 = seeded_prompt(16, 30, 11, 150),
                             p3 = seeded_prompt(9, 50, 13, 150), p4 = seeded_prompt(14, 70, 17, 150);
  {
    EngineOptions opt;
    opt.max_ctx = 256;
    opt.ple_placement = FLYX_PLE_GPU;
    opt.drafter = "none";
    opt.kv_method = "exact";
    auto e = load(model, opt, "hyper-connections, plain decoding");
    const std::vector<Member> two = {{p1, 0}, {p2, 0}}, four = {{p1, 0}, {p2, 0}, {p3, 0}, {p4, 0}};
    const std::string t = "hyper-connections: ";
    run(e.get(),
        {{t + "two plain sequences, the round's first kernel refused", two, 0, cuda::kBatchFaultRows, Rows::kKernels},
         {t + "four plain sequences, the whole round's graph refused", four, 9, cuda::kBatchFaultRows, Rows::kGraph,
          false},
         {t + "two plain sequences, the whole round's graph refused, a round before it unread", two, 9,
          cuda::kBatchFaultRows, Rows::kGraph, false, true},
         {t + "four plain sequences, refused at the round's events, the round from its graph, a round before it "
              "unread",
          four, 9, cuda::kBatchFaultDone, Rows::kGraph, true, true},
         {t + "two plain sequences, refused at the round's events, a checkpoint restored", two, 2,
          cuda::kBatchFaultDone, Rows::kEither, true, false, Recovery::kRestore}});
  }
  {
    EngineOptions opt;
    opt.max_ctx = 256;
    opt.ple_placement = FLYX_PLE_GPU;
    opt.drafter = "mtp";
    opt.kv_method = "exact";
    auto e = load(model, opt, "hyper-connections, the MTP layer");
    const std::string t = "hyper-connections: ";
    run(e.get(), {{t + "four sequences (plain, MTP 1, 3 and 1), refused at the round's events",
                   {{p1, 0}, {p2, 1}, {p3, 3}, {p4, 1}},
                   2,
                   cuda::kBatchFaultDone}});
  }
  {
    EngineOptions opt;
    opt.max_ctx = 256;
    opt.ple_placement = FLYX_PLE_DISK;
    opt.drafter = "none";
    opt.kv_method = "exact";
    auto e = load(model, opt, "hyper-connections, the PLE table on disk");
    refused_member(e.get(), "hyper-connections, the PLE table on disk: two plain sequences, the second refused at "
                            "its submission");
  }
}

// run_batch's own blocks (the tiny Qwen3.5: no stack) under the backend option wide=1: whole rounds of more than
// FLYX_MAX_ROWS rows in all, launched kernel by kernel or as one graph, which launches nothing where it is refused.
// One sequence of a round drafts with the MTP layer, its widest chain, by its own plan's node (the layer's steps for
// two sequences and more together carry no probability into their entries), and the others decode plainly.  The
// load is wide_batch_test.cpp's: chains of fixed widths, the K/V binary16 on the device, every position read.
void wide_rounds(const std::string& model) {
  const std::vector<int32_t> p1 = seeded_prompt(20, 10, 7), p2 = seeded_prompt(16, 30, 11),
                             p3 = seeded_prompt(9, 50, 13), p4 = seeded_prompt(14, 70, 17);
  EngineOptions opt;
  opt.backend_options = "wide=1";
  opt.max_ctx = 512;
  opt.kv = FLYX_KV_16;
  opt.kv_ram = 0;
  opt.kv_method = "exact";
  opt.lookup = false;
  opt.speculative = true;
  opt.drafter = "mtp";
  opt.draft_trees = false;
  opt.draft_trees_given = true;
  opt.adaptive = false;
  opt.adaptive_given = true;
  auto e = load(model, opt, "wide rounds, the MTP layer");
  const int widest = *std::max_element(e->widths().begin(), e->widths().end());
  if (e->batch_rows() <= FLYX_MAX_ROWS || widest + 2 <= FLYX_MAX_ROWS || widest + 4 > e->batch_rows())
    throw std::runtime_error("wide rounds: the MTP layer's widest chain of " + std::to_string(widest) +
                             " drafts beside plain sequences is no round of more than FLYX_MAX_ROWS rows of the " +
                             std::to_string(e->batch_rows()) + " the model's rounds of several sequences hold");
  const std::vector<Member> two = {{p1, widest}, {p2, 0}}, four = {{p1, widest}, {p2, 0}, {p3, 0}, {p4, 0}};
  const std::string mtp = "MTP " + std::to_string(widest);
  const std::string t2 = "wide rounds: two sequences (" + mtp + ", plain: " + std::to_string(widest + 2) + " rows), ";
  const std::string t4 = "wide rounds: four sequences (" + mtp + ", three plain: " + std::to_string(widest + 4) +
                         " rows), ";
  run(e.get(),
      {{t2 + "the round's first kernel refused", two, 0, cuda::kBatchFaultRows, Rows::kKernels},
       {t4 + "the whole round's graph refused", four, 9, cuda::kBatchFaultRows, Rows::kGraph, false},
       {t2 + "the whole round's graph refused, a round before it unread", two, 9, cuda::kBatchFaultRows, Rows::kGraph,
        false, true},
       {t4 + "refused at the round's events, the round from its graph, a round before it unread", four, 9,
        cuda::kBatchFaultDone, Rows::kGraph, true, true},
       {t2 + "refused at the round's events, a checkpoint restored", two, 2, cuda::kBatchFaultDone, Rows::kEither,
        true, false, Recovery::kRestore},
       {t4 + "refused at the round's events, its first round, the logits asked for", four, 0, cuda::kBatchFaultDone,
        Rows::kEither, true, false, Recovery::kRewind, true}});
}

}  // namespace

int main(int argc, char** argv) {
  const std::string which = argc == 3 ? argv[1] : "";
  if (which != "rel" && which != "hc" && which != "wide") {
    std::fprintf(stderr, "usage: shared_faults_test rel <inkling2 models' directory> | hc <qwen4exp models' "
                         "directory> | wide <tiny models' directory>\n");
    return 2;
  }
  flyx::test::print_passes = true;
  register_builtin_backend("cuda", flyx_backend_get_api);
  const std::string dir = argv[2];
  try {
    if (which == "rel")
      rel_stack(dir + "/tiny_inkling2_bf16.gguf", dir + "/dspark-tiny-q8.gguf");
    else if (which == "hc")
      hc_stack(dir + "/qwen4_35b.gguf");
    else
      wide_rounds(dir + "/tiny.flyx");
  } catch (const std::exception& ex) {
    check(false, std::string(ex.what()));
  }
  return flyx::test::finish("shared_faults_test " + which);
}
