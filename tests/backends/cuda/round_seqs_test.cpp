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
//     so have sequences that keep a low-bit copy of their K/V (--kv-method auto; none of them stops at a limit,
//     copy_kept): three or four kernels a sequence and attention layer (rotary and the K/V append, the attention's
//     one or two, their sum), and the gated delta net's round still once for all of them.
//   - A launch a sequence where a GPU's table decides a sequence's own launch: a table may give a launch of FP8
//     caches' rows on the tensor-core rows kernel warps and blocks of its own, which the launch of several sequences
//     does not run.  Under the RTX 5070 Ti's table, which has them for every row count (named, tuning=rtx5070ti, so
//     that the rule is held on every GPU that table's kernels run on), the round's attention is a launch a sequence;
//     the one launch of FP8 caches is counted without a table (tuning=defaults: the default warps and blocks).
//   - A launch a sequence where the launch of several sequences has no kernel of the layer's rule: a Mamba-2 mixer
//     (gdn_round_seqs' kernels are the gated delta net's), one kernel a sequence on the fused region, beside one
//     launch of the round's attention.
// The models: the tiny Qwen3.5 (gated delta nets beside attention, bf16 linears) with its K/V binary16, FP8 and
// NVFP4, its attention's rows on the float32 kernels and split with the tensor-core rows kernel
// (rows_attention_from=16), its gated delta nets' round without clusters (gdn_round_cluster=0) and off the fused
// round (gdn_round=0: each sequence's convolution, gates and recurrence beside one launch of the attention); its
// NVFP4 copy; the one of 128-wide heads; the one of packed GGML blocks, whose producers stage 8-bit inputs; a PEFT
// adapter on its attention, MLP and gated delta net linears; and models of attention without gated delta nets: the
// tiny gpt-oss (sinks, biases and a sliding window, beside experts), the tiny Qwen3, the tiny Llama's NVFP4 copy,
// the tiny Gemma 4 E (sliding layers of a window of 8, global heads of 512, an input of its own for every layer,
// the last two layers reading another layer's K/V) and the tiny Gemma 4 MoE (a global layer's v its k's projection,
// experts beside every MLP); and Mamba-2 mixers beside attention without a rotary and gateless experts (the tiny
// Nemotron-H).
//   round_seqs_test <the tiny models' directory>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "backends/cuda/backend.h"
#include "backends/cuda/regions/layers.h"
#include "core/exec/engine.h"
#include "tests/backends/cuda/batch_rounds.h"
#include "tests/common/shared_rounds.h"

using namespace flyx;

namespace {

// A model file as its engine opens it (ModelCase), and whether some of its attention layers read another layer's K/V
// (Gemma 4's E2B, E4B).
struct SeqsCase : ModelCase {
  bool reads_other = false;
};

std::string of(long x, long y) { return std::to_string(x) + " of " + std::to_string(y); }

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
  int mixers = 0;                     // its Mamba-2 mixers, all of them
};

// The rows' pass of the round of these sequences, each by a lookup round of so many given drafts (0: plain
// decoding).  First the backend runs that round (launch_batch; one sequence's is that sequence's own launch), so
// that the pass counted is one of a round whose rows the model runs together; then the same round, as launch_batch
// hands it to run_batch (cuda::batch_pass), is recorded and its kernels counted: nothing of it runs.  Of
// launch_batch's own around the pass (the sequences' copies and waits, the round's graphs) there is nothing in it:
// run_batch launches none of that.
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
  int order[FLYX_MAX_ROWS];
  const cuda::BatchPass bp = cuda::batch_pass(plans.data(), seqs.data(), gens.data(), int(n), order);
  RowsPass out{int(n), recorded_kernels(bp, cuda::kBatchRows)};
  const flyx_plan* p = bp.seq[0].p;
  for (size_t k = cuda::target_start(p); k < p->nodes.size(); ++k) {
    const cuda::Block* b = p->nodes[k].kind == FLYX_NODE_RUN ? p->block[k] : nullptr;
    if (!b) continue;
    const bool fused = !cuda::generic_impl(p->impl[k]);
    if (const auto* gdn = std::get_if<cuda::GdnBlock>(b)) {
      out.gdn_apart += !(fused && cuda::gdn_rounds_fit(bp, *gdn));
      out.mixers += gdn->gd.ssm != 0;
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
// the fused round (gdn_seq: its convolution, its gates and its recurrence; a Mamba-2 mixer's are counted by
// mamba_mixers), three or four for an attention of its own (rotary and the K/V append, the attention's one or two,
// their sum; apart: every attention layer is each sequence's own, else those on the generic region), and nothing for
// any other layer.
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
  // Lookup rounds of 7 and 3 given drafts, the second's first row under the mask, beside two plain ones, the first of
  // them stopping at its limit part way (stops).  placed: the plan the sessions of the first and the plain ones are
  // made by (null: the engine's own, as the second's are).
  std::vector<Member> fourteen(const plan::SessionPlan* placed = nullptr, bool stops = true) const {
    return {{p1, 7, true, greedy, false, false, placed},
            {p2, 3, true, pressed, true},
            {p3, 0, false, stops ? limited : greedy, false, false, placed},
            {p4, 0, false, sampled, false, false, placed}};
  }
};

// A model whose rounds give the gated delta net's round and the attention one launch for the round's sequences.
// every: sixteen sequences' rounds too (they are the same on every model).
void one_launch(const std::string& dir, const SeqsCase& c, bool every) {
  auto e = load(dir, c);
  const Requests q;
  batch_rounds(e.get(), q.fourteen(), Rounds{},
               c.what + ": lookup rounds of 7 and 3 beside plain ones (14 rows)");
  if (every) {
    std::vector<Member> sixteen;
    for (int i = 0; i < FLYX_MAX_ROWS; ++i)
      sixteen.push_back({seeded_prompt(5 + i, 10 + 6 * i, 3 + 2 * i), 0, false, i % 5 == 4 ? q.seeded : q.greedy});
    batch_rounds(e.get(), sixteen, Rounds{10}, c.what + ": sixteen plain sequences (16 rows)");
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
// No sequence of these rounds stops at a limit: a checkpoint saves the copy's codes a tile of 16 positions at a time,
// the slot at the sequence's position among them, and there the rows a stopped sequence runs in the rounds after
// leave what its gated delta nets made of them: the fused round's outputs, or the rows as the buffers held them (the
// convolution, gates and recurrence off the fused round skip a stopped sequence), by what the GPU's table and the
// round's rows have the layer run.  It is no state: the next round's append writes the slot before a row reads it.
void copy_kept(const std::string& dir) {
  const ModelCase c{.what = "a low-bit copy beside the K/V (--kv-method auto, the tiny Qwen3.5)",
                    .file = "tiny.flyx",
                    .options = "strata_denom=8,strata_least=1,strata_from=200",
                    .kv_method = "auto"};
  auto e = load(dir, c);
  const Requests q;
  batch_rounds(e.get(), q.fourteen(nullptr, false), Rounds{},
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
  const ModelCase c{.what = "K/V in host memory beside K/V on the device (the tiny Qwen3.5)",
                    .file = "tiny.flyx",
                    .host = true};
  auto e = load(dir, c);
  flyx_seq_layout gpu = e->kv_layout();
  gpu.device_positions = INT32_MAX;  // every position, the cache's rows past the context too
  gpu.copy_host = 0;
  plan::SessionPlan on_gpu;
  std::string err;
  if (!e->session_plan(gpu, &on_gpu, &err)) throw std::runtime_error(c.what + ": the device's plan: " + err);
  const Requests q;
  batch_rounds(e.get(), q.fourteen(&on_gpu), Rounds{},
               c.what + ": a lookup round of 3 in host memory, one of 7 and plain ones on the device (14 rows)");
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

// A GPU's table that gives a launch of FP8 caches' rows on the tensor-core rows kernel warps and blocks of its own
// (variants/attention_rows.h; the RTX 5070 Ti's, named): each sequence's own launch runs them and the launch of
// several sequences the default ones, so the table keeps the round's attention a launch a sequence; a gated delta
// net's round is one launch where the table's fused round takes the sequences' rows (*: where it does not).  A build
// without that table's kernels for the loaded code refuses the name: there the rounds are passed over.
void table_rows(const std::string& dir) {
  const ModelCase c{.what = "FP8 K/V under a table with warps and blocks for the rows kernel (tuning=rtx5070ti, the "
                            "tiny Qwen3.5)",
                    .file = "tiny.flyx",
                    .options = "tuning=rtx5070ti,rows_attention_from=16",
                    .kv = FLYX_KV_FP8};
  std::unique_ptr<Engine> e;
  try {
    e = load(dir, c);
  } catch (const std::runtime_error& refused) {
    if (std::string(refused.what()).find("is not compiled for") == std::string::npos) throw;
    std::printf("  (this build has no kernels of table rtx5070ti for the loaded code: a round's attention under a "
                "table's warps and blocks is not checked here)\n");
    return;
  }
  const Requests q;
  batch_rounds(e.get(), q.fourteen(), Rounds{},
               c.what + ": lookup rounds of 7 and 3 beside plain ones (14 rows)");
  std::vector<Counted> all = counted_sessions(e.get(), 0, FLYX_MAX_ROWS, c.what);
  const std::vector<std::vector<RowsPass>> k = split_passes(e.get(), all, c.what);
  check(k[0][0].attn > 0 && counts_hold(k, true),
        c.what + ": each further sequence of a round launches three or four kernels for each of the " +
            std::to_string(k[0][0].attn) + " attention layers, and three for a gated delta net off the table's "
            "fused round (*) (" + listed(k) + ")");
}

// Mamba-2 mixers beside attention without a rotary and gateless experts (the tiny Nemotron-H).  A mixer's rows are each
// sequence's own launch, gdn_round_seqs' kernels being the gated delta net's rule: one kernel a sequence on the fused
// region, the fused recurrence's (ssm_round_recur: the fixture's heads of 16 are narrower than a mixer's fused round
// takes, so its passes are listed with *), and the round's attention is one launch.
void mamba_mixers(const std::string& dir) {
  const ModelCase c{.what = "Mamba-2 mixers beside attention without a rotary and gateless experts (the tiny "
                            "Nemotron-H)",
                    .file = "tiny_nemotron_h.gguf"};
  auto e = load(dir, c);
  const Requests q;
  batch_rounds(e.get(), q.fourteen(), Rounds{},
               c.what + ": lookup rounds of 7 and 3 beside plain ones (14 rows)");
  std::vector<Counted> all = counted_sessions(e.get(), 0, FLYX_MAX_ROWS, c.what);
  const std::vector<std::vector<RowsPass>> k = split_passes(e.get(), all, c.what);
  const int mixers = k[0][0].mixers;
  bool own = mixers > 0 && k[0][0].attn > 0;
  for (const std::vector<RowsPass>& group : k)
    for (size_t i = 1; i < group.size(); ++i)
      own = own && group[i].kernels - group[i - 1].kernels == (group[i].seqs - group[i - 1].seqs) * mixers;
  check(own, c.what + ": each further sequence of a round launches one kernel for each of the " +
                 std::to_string(mixers) + " Mamba-2 mixers and none for any of the " +
                 std::to_string(k[0][0].attn) + " attention layers (" + listed(k) + ")");
}

// More than FLYX_MAX_ROWS rows in all (the backend option wide=1): the rows' nodes on the generic regions.
void wide_round(const std::string& dir) {
  const ModelCase c{.what = "more than FLYX_MAX_ROWS rows in all (wide=1, the tiny Qwen3.5)",
                    .file = "tiny.flyx",
                    .options = "wide=1"};
  auto e = load(dir, c);
  const Requests q;
  batch_rounds(e.get(),
               {{q.p1, 15, true, q.greedy},
                {q.p2, 7, true, q.seeded},
                {q.p3, 7, true, q.limited},
                {q.p4, 3, true, q.pressed, true},
                {q.p5, 0, false, q.sampled}},
               Rounds{10}, c.what + ": lookup rounds of 15, 7, 7 and 3 beside a plain one (37 rows)");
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
  const SeqsCase cases[] = {
      {{.what = "the tiny Qwen3.5", .file = "tiny.flyx"}},
      {{.what = "the tiny Qwen3.5, attention split with the rows kernel (" + cut + ")",
        .file = "tiny.flyx",
        .options = cut}},
      // (no GPU's table: a table may give a sequence's own launch of FP8 caches' rows warps and blocks of its own, and
      // the round's attention is then a launch a sequence: table_rows)
      {{.what = "the tiny Qwen3.5, FP8 K/V (tuning=defaults, " + cut + ")",
        .file = "tiny.flyx",
        .options = "tuning=defaults," + cut,
        .kv = FLYX_KV_FP8}},
      {{.what = "the tiny Qwen3.5, NVFP4 K/V", .file = "tiny.flyx", .kv = FLYX_KV_NVFP4}},
      {{.what = "the tiny Qwen3.5, the gated delta net's round without clusters (gdn_round_cluster=0)",
        .file = "tiny.flyx",
        .options = "gdn_round_cluster=0"}},
      {{.what = "the tiny Qwen3.5, its gated delta nets off the fused round (gdn_round=0)",
        .file = "tiny.flyx",
        .options = "gdn_round=0"}},
      {{.what = "NVFP4 linears (the tiny Qwen3.5's NVFP4 copy)", .file = "tiny_nvfp4.flyx"}},
      {{.what = "a gated delta net of 128-wide heads", .file = "tiny_gdn128.flyx"}},
      {{.what = "packed blocks, 8-bit inputs (the tiny Qwen3.5 of quantized blocks)", .file = "tiny_q8.gguf"}},
      {{.what = "a PEFT adapter on attention, MLP and gated delta net linears (the tiny Qwen3.5)",
        .file = "tiny.flyx",
        .lora = "peft_qwen35"}},
      {{.what = "attention with sinks and a window beside experts (the tiny gpt-oss at gpt-oss's head dimension)",
        .file = "tiny_gpt_oss_hd64.gguf"}},
      {{.what = "attention and MLPs alone (the tiny Qwen3)", .file = "tiny_qwen3.flyx"}},
      {{.what = "attention and MLPs alone, NVFP4 linears (the tiny Llama's NVFP4 copy)",
        .file = "tiny_llama_nvfp4.flyx"}},
      // Gemma 4: sliding layers of a window of 8 and global ones whose rotary is proportional, v normed without a
      // weight.  E: an input of its own for every layer, global heads of 512, the last two layers q and o alone.
      {{.what = "Gemma 4's E2B and E4B layers, the last two reading the K/V of the layer of their kind before them "
                "(the tiny Gemma 4 E)",
        .file = "tiny_gemma4_e.gguf"},
       true},
      {{.what = "Gemma 4 with experts beside every MLP, its global layers' v their k's projection (the tiny Gemma 4 "
                "MoE)",
        .file = "tiny_gemma4_moe.gguf"}},
  };
  bool first = true;
  for (const SeqsCase& c : cases) {
    try {
      one_launch(dir, c, std::exchange(first, false));
    } catch (const std::exception& ex) {
      check(false, c.what + ": " + ex.what());
    }
  }
  const std::pair<const char*, void (*)(const std::string&)> others[] = {
      {"a low-bit copy beside the K/V", copy_kept},
      {"K/V in host memory beside K/V on the device", host_beside},
      {"FP8 K/V under a table with warps and blocks for the rows kernel", table_rows},
      {"Mamba-2 mixers beside attention without a rotary and gateless experts", mamba_mixers},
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
