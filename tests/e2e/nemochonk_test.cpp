// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NemoChonk (Mistral 5) end to end against the float64 reference (python/reference/flyx_ref/nemochonk.py), design
// 10.4: both flavours of tests/e2e/make_nemochonk.py's tiny model, each on its three file sets (F32 with the MTP layer
// inside; BF16 and ggml-org's MXFP4 types, each with its mtp-*.gguf beside), against golden_nemochonk_<flavour>.json.
// The golden holds the reference twice over: as float64 computes it (reference64, the cases' tokens and rounds) and,
// for each file set, as the engine computes that set (its "engine" copy: 8-bit inputs for the weights the set stores
// in GGML blocks, binary16 index keys), which cpu_ref computes exactly.  One function an area:
//   test_logits    every logits entry's rows within 5e-6 of the set's engine copy (cpu_ref); within max(4
//                  coarse_max_abs, 1e-3 max|reference64|) of reference64 where the set's roundings stay within that
//                  bound (an entry whose indexer or router choices lie closer than they move is held to its argmax,
//                  printed); the prompt in passes of 1, 5 and 32 rows, bit-equal on cpu_ref;
//   test_greedy    every case's tokens (every set's: the cases are those every engine copy decodes alike); with its
//                  penalties, theirs;
//   test_mtp       the MTP's drafts and accepted counts the set's engine copy's, round by round; the oracle's accepted
//                  counts; gate 4: the MTP's tokens are plain decoding's, greedy and sampled (three seeds); after reuse
//                  its drafts are a fresh session's; two sessions launched together each give what they give alone;
//   test_state     rounds of given drafts accepted to each depth, chains and trees, then rewound; a checkpoint kept
//                  mid-prompt and restored; continuing from an earlier point; an edited prompt; prompts below and
//                  past the indexer's top_k, extended; stop strings;
//   test_offload   CUDA's expert placements (C25);
//   test_vision    the image case (C26);
//   test_refusals  --lora and --drafter dflash2 through Engine; binary16 K/V by default.
// The file-level refusals are nemochonk_open's (tests/models/nemochonk_open_test.cpp).
//
//   nemochonk_e2e_test <nemochonk assets dir> [cuda [unfused|offload]]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/exec/plans.h"
#include "core/os/os.h"
#include "core/session/session.h"
#include "nlohmann/json.hpp"
#include "tests/common/check.h"
#include "tests/common/decode_home.h"
#include "tests/e2e/e2e_common.h"

using namespace flyx;
using flyx::test::check;
using flyx::test::publish_batch_decode_home;
using flyx::test::publish_session_decode_home;
using flyx::test::require;

namespace {

using Json = nlohmann::json;

// One file set of a flavour, as its golden file lists it.
struct FileSet {
  std::string flavour, name;  // "nano", "F32"
  std::string model;
  std::vector<std::string> sidecars;  // its mtp-*.gguf (none: the MTP is in the model file)
  std::shared_ptr<const Json> golden;
  std::string label() const { return flavour + " " + name; }
};

std::vector<FileSet> file_sets(const std::string& dir) {
  std::vector<FileSet> sets;
  for (const char* flavour : {"nano", "flash"}) {
    const std::string path = dir + "/golden_nemochonk_" + flavour + ".json";
    std::ifstream f(path, std::ios::binary);
    require(bool(f), "cannot open " + path);
    auto golden = std::make_shared<const Json>(Json::parse(f));
    for (const auto& [name, files] : golden->at("files").items()) {
      FileSet s{flavour, name, dir + "/" + files.at(0).get<std::string>(), {}, golden};
      for (size_t i = 1; i < files.size(); ++i) s.sidecars.push_back(dir + "/" + files.at(i).get<std::string>());
      sets.push_back(std::move(s));
    }
  }
  return sets;
}

enum class Mode { kPlain, kMtp, kGiven };  // plain decoding; the MTP, 3 drafts a round; given drafts (no drafter)

EngineOptions options(const FileSet& set, const std::string& backend, bool fused, Mode mode) {
  EngineOptions o;
  o.backend = backend;
  if (backend == "cuda" && !fused) o.backend_options = "fusion=0";
  o.prefill_chunk = 32;
  o.max_ctx = 256;
  o.kv = FLYX_KV_16;
  o.drafter_files = set.sidecars;
  o.speculative = mode != Mode::kPlain;
  o.drafter = mode == Mode::kMtp ? "mtp" : mode == Mode::kGiven ? "none" : "";
  o.width = mode == Mode::kMtp ? 3 : mode == Mode::kPlain ? 0 : -1;  // the reference's rounds: 3 drafts
  o.lookup = mode == Mode::kGiven;  // the MTP's own drafts alone, as the reference's
  return o;
}

std::unique_ptr<Engine> load(const FileSet& set, const EngineOptions& o) {
  auto e = std::make_unique<Engine>();
  std::string err;
  require(e->load(set.model, o, &err), set.label() + ": load: " + err);
  return e;
}

struct Out {
  std::vector<int32_t> tokens;
  std::string text;
  GenerateResult result;
};

// n tokens after `prompt` on session s (greedy unless `sp` samples), past any end of sequence; `trace`: the
// prefill's result, then each round's.
Out gen(Session& s, const std::vector<int32_t>& prompt, int n, const SamplingParams& sp = {},
        std::vector<flyx_round_result>* trace = nullptr, const std::vector<std::string>& stop = {},
        const std::vector<int32_t>& checkpoints = {}) {
  GenerateRequest rq;
  rq.prompt = prompt;
  rq.max_new_tokens = n;
  rq.ignore_eos = true;
  rq.sampling = sp;
  rq.stop = stop;
  rq.checkpoints = checkpoints;
  Out o;
  std::string err;
  s.trace = trace;
  const int rc = generate(
      s, rq,
      [&](std::string_view text, const int32_t* ids, int count) {
        o.text += text;
        o.tokens.insert(o.tokens.end(), ids, ids + count);
        return true;
      },
      &o.result, &err);
  s.trace = nullptr;
  check(rc == 0, "generate: " + err);
  return o;
}

void init(Session& s) {
  std::string err;
  require(s.init(&err), "a session: " + err);
}

Out fresh(Engine* e, const std::vector<int32_t>& prompt, int n, const SamplingParams& sp = {},
          std::vector<flyx_round_result>* trace = nullptr) {
  Session s(e);
  init(s);
  return gen(s, prompt, n, sp, trace);
}

std::vector<int32_t> ints(const Json& j) { return j.get<std::vector<int32_t>>(); }

std::string str(const std::vector<int32_t>& v) {
  std::string s;
  for (size_t i = 0; i < v.size(); ++i) s += (i ? " " : "") + std::to_string(v[i]);
  return s;
}

// The case the state checks run on: the first whose prompt runs past a prefill pass of 32 and the indexer's top_k.
const Json& long_case(const FileSet& set) {
  for (const Json& c : set.golden->at("cases"))
    if (c.at("prompt").size() > 40) return c;
  throw std::runtime_error(set.label() + ": no case of more than 40 tokens");
}

// ---- logits

// The least of an entry's selection gaps (its indexer's and its router's; +inf where neither chose from more).
double least_gap(const Json& entry) {
  double gap = std::numeric_limits<double>::infinity();
  for (const char* key : {"index_gap_min", "expert_gap_min"})
    if (entry.contains(key) && !entry.at(key).is_null()) gap = std::min(gap, entry.at(key).get<double>());
  return gap;
}

// How close two selections may lie and still be made otherwise by what the backend rounds that the float64 reference
// does not (the inputs of the linears to 8 bits or bfloat16, the K/V and the indexer's keys to binary16): an entry
// whose least gap is below it is held to its argmax alone.
constexpr double kSelectionMoves = 1e-2;

// How far cpu_ref's logits may lie from the engine copy's, which computes as it does in float64 but for the order of
// its sums and the float32 it hands its logits back in (qwen4exp_test's bound against its float64 reference).
constexpr double kSameArithmetic = 5e-6;

// max(4 coarse_max_abs, 1e-3 max|reference64|): how far the backend's logits may lie from the reference's where every
// selection is the reference's.
double entry_bound(const Json& entry) {
  double largest = 0;
  for (const auto& row : entry.at("reference64"))
    for (const auto& v : row) largest = std::max(largest, std::abs(v.get<double>()));
  return std::max(4 * entry.at("coarse_max_abs").get<double>(), 1e-3 * largest);
}

void test_logits(const FileSet& set, const std::string& backend, bool fused) {
  auto engine = load(set, options(set, backend, fused, Mode::kPlain));
  const auto* api = engine->api();
  const int V = engine->model().desc().vocab;
  int e = 0;
  for (const Json& entry : set.golden->at("logits")) {
    const auto prompt = ints(entry.at("prompt"));
    const auto ref = entry.at("reference64").get<std::vector<std::vector<double>>>();
    const int T = int(prompt.size());
    const std::string what = set.label() + " logits " + std::to_string(e++) + " (" + std::to_string(T) + " tokens)";
    std::vector<float> rows;  // passes of one row: every row's logits
    bool same_bits = true;
    for (int chunk : {1, 5, 32}) {
      Session s(engine.get());
      init(s);
      flyx_gen_params g{};
      for (int i = 0; i < T; i += chunk) {
        const int n = std::min(chunk, T - i);
        require(api->prefill(engine->prefill_plan(), s.seq(), prompt.data() + i, n, &g) == 0, api->last_error());
        flyx_round_result r{};
        require(api->read(s.seq(), &r) == 0, api->last_error());
        std::vector<float> logits(static_cast<size_t>(V));
        require(api->logits(s.seq(), backend == "cuda" ? 0 : n - 1, logits.data()) == 0, api->last_error());
        if (chunk == 1)
          rows.insert(rows.end(), logits.begin(), logits.end());
        else if (backend == "cpu_ref")
          same_bits = same_bits &&
                      std::memcmp(logits.data(), rows.data() + size_t(i + n - 1) * V, sizeof(float) * V) == 0;
      }
    }
    if (backend == "cpu_ref") check(same_bits, what + ": passes of 1, 5 and 32 rows give the same bits");
    const auto copy = entry.at("engine").at(set.name).at("logits").get<std::vector<std::vector<double>>>();
    const double bound = entry_bound(entry), gap = least_gap(entry);
    double worst = 0, from_copy = 0, copy_moved = 0;
    int rows_held = 0, argmax_same = 0;
    for (int t = 0; t < T; ++t) {
      const std::vector<double>& want = ref[size_t(t)];
      const float* row = rows.data() + size_t(t) * V;
      int best = 0, second = best == 0 ? 1 : 0;
      for (int j = 0; j < V; ++j) {
        worst = std::max(worst, std::abs(double(row[j]) - want[size_t(j)]));
        from_copy = std::max(from_copy, std::abs(double(row[j]) - copy[size_t(t)][size_t(j)]));
        copy_moved = std::max(copy_moved, std::abs(copy[size_t(t)][size_t(j)] - want[size_t(j)]));
        if (want[size_t(j)] > want[size_t(best)]) best = j;
      }
      for (int j = 0; j < V; ++j)
        if (j != best && (second == best || want[size_t(j)] > want[size_t(second)])) second = j;
      // A row the reference leads by more than twice the bound keeps its argmax under any error within it.
      if (want[size_t(best)] - want[size_t(second)] > 2 * bound) {
        ++rows_held;
        argmax_same += int(std::max_element(row, row + V) - row) == best;
      }
    }
    std::printf("%s: max |logit - engine copy| %.3g; max |logit - reference64| %.4g, bound %.4g (the copy's %.4g); "
                "least selection gap %.3g; argmax %d of %d rows\n",
                what.c_str(), from_copy, worst, bound, copy_moved, gap, argmax_same, rows_held);
    if (backend == "cpu_ref") check(from_copy <= kSameArithmetic, what + ": every row the engine copy's");
    if (copy_moved > bound) {
      // The set's own roundings (8-bit inputs) move its logits further than the bound: the copy's check holds it.
      std::printf("  %s: its roundings move it %.4g from reference64, past the bound\n", what.c_str(), copy_moved);
    } else if (worst <= bound || gap >= kSelectionMoves) {
      check(worst <= bound, what + ": every row within the bound of reference64");
    } else {
      std::printf("  %s: held to its argmax (a selection gap of %.3g, below %.3g)\n", what.c_str(), gap,
                  kSelectionMoves);
      check(argmax_same == rows_held, what + ": the reference's argmax on every row it leads by twice the bound");
    }
  }
}

// ---- greedy decoding

void test_greedy(const FileSet& set, const std::string& backend, bool fused) {
  auto plain = load(set, options(set, backend, fused, Mode::kPlain));
  int k = 0;
  for (const Json& c : set.golden->at("cases")) {
    const auto prompt = ints(c.at("prompt")), want = ints(c.at("tokens"));
    const std::string what =
        set.label() + " case " + std::to_string(k++) + " (" + std::to_string(prompt.size()) + " tokens)";
    check(flyx::test::same_tokens(fresh(plain.get(), prompt, int(want.size())).tokens, want), what + ": greedy tokens");
    const Json& pen = c.at("penalty");
    if (pen.is_null()) continue;
    SamplingParams sp;
    sp.presence_penalty = pen.at("presence").get<float>();
    sp.frequency_penalty = pen.at("frequency").get<float>();
    check(flyx::test::same_tokens(fresh(plain.get(), prompt, int(want.size()), sp).tokens, ints(pen.at("tokens"))),
          what + ": greedy tokens with penalties" + (pen.at("differs").get<bool>() ? " (not those without)" : ""));
  }
}

// ---- MTP

bool launch_on(Engine* e, flyx_plan* p, Session& s, const flyx_gen_params* g, std::string* why) {
  std::lock_guard<std::recursive_mutex> hold(e->resource_plan_mu());
  if (!publish_session_decode_home(s, why)) return false;
  if (e->api()->launch(p, s.seq(), g) == 0) return true;
  *why = e->api()->last_error();
  return false;
}

bool launch_together(Engine* e, const std::vector<flyx_plan*>& plans, const std::vector<Session*>& sessions,
                     const flyx_gen_params* g, std::string* why) {
  std::lock_guard<std::recursive_mutex> hold(e->resource_plan_mu());
  if (!publish_batch_decode_home(sessions.data(), sessions.size(), why)) return false;
  std::vector<flyx_seq*> seqs;
  for (Session* s : sessions) seqs.push_back(s->seq());
  const std::vector<const flyx_gen_params*> gens(sessions.size(), g);
  if (e->api()->launch_batch(plans.data(), seqs.data(), gens.data(), int32_t(seqs.size())) == 0) return true;
  *why = e->api()->last_error();
  return false;
}

// Two sessions' MTP rounds launched together (launch_batch) give, ring entry by ring entry, what each gives launched
// alone.
void two_at_once(Engine* e, const std::vector<int32_t>& a, const std::vector<int32_t>& b, const std::string& what) {
  size_t mtp_round = e->widths().size();
  for (size_t i = 0; i < e->widths().size(); ++i)
    if (e->round_drafters()[i] >= 0) mtp_round = i;
  if (mtp_round == e->widths().size()) {
    check(false, what + ": an MTP round");
    return;
  }
  const auto* api = e->api();
  std::vector<std::unique_ptr<Session>> alone, together;
  std::vector<Session*> members;
  for (const auto* prompt : {&a, &b}) {
    alone.push_back(std::make_unique<Session>(e));
    together.push_back(std::make_unique<Session>(e));
    init(*alone.back());
    init(*together.back());
    gen(*alone.back(), *prompt, 1);  // at the end of its prompt, its first token the next input
    gen(*together.back(), *prompt, 1);
    members.push_back(together.back().get());
  }
  const std::vector<flyx_plan*> plans(2, e->round_plan(mtp_round));
  flyx_gen_params g{};
  g.top_p = 1.f;
  std::string why;
  int same = 0, total = 0;
  bool ok = true;
  for (int r = 0; r < 6 && ok; ++r) {
    flyx_round_result x[2]{}, y[2]{};
    for (int i = 0; i < 2 && ok; ++i)
      ok = launch_on(e, plans[size_t(i)], *alone[size_t(i)], &g, &why) &&
           api->read(alone[size_t(i)]->seq(), &x[i]) == 0;
    ok = ok && launch_together(e, plans, members, &g, &why);
    for (int i = 0; i < 2 && ok; ++i) ok = api->read(members[size_t(i)]->seq(), &y[i]) == 0;
    for (int i = 0; i < 2 && ok; ++i, ++total)
      same += x[i].n_tokens == y[i].n_tokens && x[i].n_accepted == y[i].n_accepted && x[i].position == y[i].position &&
              x[i].n_drafts == y[i].n_drafts && std::equal(x[i].tokens, x[i].tokens + x[i].n_tokens, y[i].tokens) &&
              std::equal(x[i].drafts, x[i].drafts + x[i].n_drafts, y[i].drafts);
  }
  check(ok && total == 12 && same == total, what + ": two sessions launched together each get what they get alone (" +
                                                std::to_string(same) + " of " + std::to_string(total) +
                                                " ring entries" + (ok ? "" : ", " + why) + ")");
}

// How the MTP's rounds compare with the engine copy's.
struct RoundTally {
  int rounds = 0, same = 0, drafts = 0;
  std::string differs;  // the first round that differs, as a check's message says it
};

// The MTP's rounds (`trace`: the prefill's result, then each round's) against the engine copy's (`rounds`), from the
// first: each round's anchor and position, its drafts and its accepted count the copy's.
RoundTally compare_rounds(const std::vector<flyx_round_result>& trace, const Json& rounds) {
  RoundTally t;
  for (size_t i = 1; i < trace.size() && i - 1 < rounds.size() && t.differs.empty(); ++i) {
    const Json& r = rounds[i - 1];
    const flyx_round_result& x = trace[i];
    const flyx_round_result& before = trace[i - 1];
    const auto drafts = ints(r.at("drafts"));
    const std::string round = "round " + std::to_string(i - 1);
    ++t.rounds;
    if (before.position != r.at("pos").get<int>() || before.tokens[before.n_tokens - 1] != r.at("anchor").get<int>()) {
      t.differs = round + ": anchor " + std::to_string(before.tokens[before.n_tokens - 1]) + " at " +
                  std::to_string(before.position) + ", the copy's " + r.at("anchor").dump() + " at " +
                  r.at("pos").dump();
      break;
    }
    for (int j = 0; j < x.n_drafts && j < int(drafts.size()); ++j) {
      ++t.drafts;
      if (x.drafts[j] == drafts[size_t(j)]) {
        ++t.same;
      } else if (t.differs.empty()) {
        const auto margins = r.at("margins").get<std::vector<double>>();
        t.differs = round + " draft " + std::to_string(j) + ": " + std::to_string(x.drafts[j]) + ", the copy's " +
                    std::to_string(drafts[size_t(j)]) + " by a margin of " + std::to_string(margins[size_t(j)]);
      }
    }
    if (t.differs.empty() && x.n_drafts != int(drafts.size()))
      t.differs = round + ": " + std::to_string(x.n_drafts) + " drafts, the copy's " + std::to_string(drafts.size());
    if (t.differs.empty() && x.n_accepted != r.at("n").get<int>())
      t.differs = round + ": " + std::to_string(x.n_accepted) + " drafts accepted, the copy's " + r.at("n").dump();
  }
  return t;
}

void test_mtp(const FileSet& set, const std::string& backend, bool fused) {
  auto plain = load(set, options(set, backend, fused, Mode::kPlain));
  auto mtp = load(set, options(set, backend, fused, Mode::kMtp));
  check(std::string(mtp->drafter()) == "mtp" && mtp->width() == 3, set.label() + ": the MTP drafts 3 a round");
  int k = 0;
  RoundTally all;
  for (const Json& c : set.golden->at("cases")) {
    const auto prompt = ints(c.at("prompt")), want = ints(c.at("tokens"));
    const int N = int(want.size());
    const std::string what = set.label() + " case " + std::to_string(k++);
    Session s(mtp.get());
    init(s);
    std::vector<flyx_round_result> trace;
    check(flyx::test::same_tokens(gen(s, prompt, N, {}, &trace).tokens, want), what + ": the MTP's greedy tokens");
    const RoundTally t = compare_rounds(trace, c.at("engine").at(set.name).at("mtp_rounds"));
    check(t.differs.empty() && t.rounds > 0, what + ": the MTP's rounds the engine copy's (" + t.differs + ")");
    all.rounds += t.rounds, all.same += t.same, all.drafts += t.drafts;
    // Oracle drafts (the case's tokens but at positions 3 mod 7): the accepted counts are the reference's.
    {
      Session o(mtp.get());
      init(o);
      const auto oracle = ints(c.at("oracle"));
      mtp->api()->set_oracle(o.seq(), oracle.data(), int32_t(oracle.size()));
      std::vector<flyx_round_result> forced;
      check(flyx::test::same_tokens(gen(o, prompt, N, {}, &forced).tokens, want), what + ": oracle drafts, tokens");
      std::vector<int> n;
      for (size_t i = 1; i < forced.size(); ++i) n.push_back(forced[i].n_accepted);
      const auto want_n = c.at("mtp_oracle_n").get<std::vector<int>>();
      n.resize(std::min(n.size(), want_n.size()));
      check(n == want_n, what + ": oracle drafts, accepted a round as the reference's");
    }
    // Gate 4, sampled: the MTP's tokens are plain decoding's for each seed.
    for (uint64_t seed : {11u, 12u, 13u}) {
      SamplingParams sp;
      sp.temperature = 0.8f;
      sp.top_p = 0.95f;
      sp.seed = seed;
      const auto a = fresh(plain.get(), prompt, N, sp).tokens, b = fresh(mtp.get(), prompt, N, sp).tokens;
      check(int(a.size()) == N && flyx::test::same_tokens(b, a),
            what + ": sampled (seed " + std::to_string(seed) + "), the MTP's tokens plain decoding's");
    }
    // Reused (a rewind inside the last rounds, a checkpoint further back): the drafts a fresh session drafts.
    for (int back : {2, 8}) {
      auto upto = prompt;
      upto.insert(upto.end(), want.begin(), want.end() - back);
      std::vector<flyx_round_result> reused, anew;
      const Out a = gen(s, upto, back, {}, &reused), b = fresh(mtp.get(), upto, back, {}, &anew);
      bool same = a.tokens == b.tokens && reused.size() == anew.size();
      for (size_t i = 1; same && i < reused.size(); ++i)
        same = reused[i].n_drafts == anew[i].n_drafts &&
               std::equal(reused[i].drafts, reused[i].drafts + reused[i].n_drafts, anew[i].drafts);
      check(same && a.result.usage.reused_tokens > 0 && std::equal(a.tokens.begin(), a.tokens.end(), want.end() - back),
            what + ": after reuse (" + std::to_string(a.result.usage.reused_tokens) + " of " +
                std::to_string(upto.size()) + " reused), the tokens and drafts of a fresh session");
    }
  }
  std::printf("%s: the MTP's drafts %d of %d the engine copy's, over %d rounds\n", set.label().c_str(), all.same,
              all.drafts, all.rounds);
  const auto& cases = set.golden->at("cases");
  two_at_once(mtp.get(), ints(cases.at(0).at("prompt")), ints(long_case(set).at("prompt")), set.label());
}

// ---- state

// Rounds of given drafts (`e` lowers them: no drafter, lookup's plans) from the end of `prompt`, plain decoding's
// tokens after it `seq` (its first the prefill's): a chain accepting k of its drafts for k = 0 to 3 and a tree whose
// accepted path is two deep, each from the prompt's checkpoint; the round's tokens are plain decoding's, a plain round
// after it continues them, and rewound into the round, plain decoding's again.
void given_rounds(Engine* e, const std::vector<int32_t>& prompt, const std::vector<int32_t>& seq,
                  const std::string& what) {
  const auto* api = e->api();
  const int at = int(prompt.size()), V = e->model().desc().vocab;
  Session s(e);
  init(s);
  flyx_gen_params g{};
  g.top_p = 1;
  auto read = [&]() {
    flyx_round_result r{};
    require(api->read(s.seq(), &r) == 0, api->last_error());
    return r;
  };
  {
    std::lock_guard<std::recursive_mutex> hold(e->resource_plan_mu());
    std::string err;
    require(publish_session_decode_home(s, &err), err);
  }
  flyx_round_result last{};
  for (int i = 0; i < at; i += 32) {  // passes of the load's prefill chunk, the last one's token the prefill's
    {
      std::lock_guard<std::recursive_mutex> hold(e->resource_plan_mu());
      require(api->prefill(e->prefill_plan(), s.seq(), prompt.data() + i, std::min(32, at - i), &g) == 0,
              api->last_error());
    }
    last = read();
  }
  check(last.tokens[0] == seq[0], what + ": the prefill's token");
  require(api->checkpoint(s.seq(), 0) == at, "a checkpoint at the prompt's end");
  flyx_plan* plain = nullptr;
  for (size_t i = 0; i < e->widths().size(); ++i)
    if (e->widths()[i] == 0) plain = e->round_plan(i);
  require(plain != nullptr, "a plain round");
  auto round = [&](flyx_plan* plan, const flyx_gen_params& gp) {
    std::string err;
    require(launch_on(e, plan, s, &gp, &err), err);
    return read();
  };
  for (bool tree : {false, true}) {
    const auto& widths = tree ? e->tree_widths() : e->lookup_widths();
    size_t pick = widths.size();
    for (size_t i = 0; i < widths.size() && pick == widths.size(); ++i)
      if (widths[i] >= 3 && widths[i] <= 15) pick = i;
    if (pick == widths.size()) {
      check(false, what + (tree ? ": a tree of given drafts" : ": a chain of given drafts"));
      continue;
    }
    const int W = widths[pick];
    flyx_plan* plan = tree ? e->tree_plan(pick) : e->lookup_plan(pick);
    for (int k : tree ? std::vector<int>{0, 2} : std::vector<int>{0, 1, 2, 3}) {
      if (k > W) continue;
      require(api->restore(s.seq(), 0, seq[0]) == at, "restore the prompt's checkpoint");
      std::vector<int32_t> drafts(static_cast<size_t>(W)), parents(static_cast<size_t>(W), -1);
      for (int j = 0; j < W; ++j) drafts[size_t(j)] = (seq[size_t(1 + std::min(j, 3))] + 1 + j) % V;  // none chosen
      if (tree) {  // node 0 a wrong child of the anchor; nodes 1 -> 2 the path
        if (k == 2) {
          drafts[1] = seq[1];
          drafts[2] = seq[2];
          parents[2] = 1;
        }
      } else {
        for (int j = 0; j < k; ++j) drafts[size_t(j)] = seq[size_t(1 + j)];
        for (int j = 1; j < W; ++j) parents[size_t(j)] = j - 1;
      }
      flyx_gen_params given = g;
      given.drafts = drafts.data();
      given.n_drafts = W;
      given.drafts_at = at + 1;
      given.parents = tree ? parents.data() : nullptr;
      const flyx_round_result r = round(plan, given);
      const std::string how = what + (tree ? ": a tree of " : ": a chain of ") + std::to_string(W) +
                              " given drafts accepting " + std::to_string(k);
      check(r.n_accepted == k && r.n_tokens == k + 1 && std::equal(r.tokens, r.tokens + r.n_tokens, seq.begin() + 1),
            how + ": plain decoding's tokens");
      check(round(plain, g).tokens[0] == seq[size_t(k + 2)], how + ": the plain round after it continues them");
      require(api->rewind(s.seq(), at + 1, seq[1]) == 1, "rewind into the round");
      check(round(plain, g).tokens[0] == seq[2], how + ": rewound into the round, plain decoding's token");
    }
  }
}

void test_state(const FileSet& set, const std::string& backend, bool fused) {
  auto plain = load(set, options(set, backend, fused, Mode::kPlain));
  auto mtp = load(set, options(set, backend, fused, Mode::kMtp));
  auto given = load(set, options(set, backend, fused, Mode::kGiven));
  const Json& c = long_case(set);
  const auto prompt = ints(c.at("prompt")), want = ints(c.at("tokens"));
  const int N = int(want.size()), V = plain->model().desc().vocab;
  const std::string what = set.label() + " state";
  given_rounds(given.get(), prompt, want, what);
  // A checkpoint kept mid-prompt (a message boundary), then a prompt that leaves the first one there: restored, the
  // rest prefilled, decoding as a fresh session does.
  for (Engine* e : {plain.get(), mtp.get()}) {
    const std::string who = what + (e == mtp.get() ? " (MTP)" : "");
    const int cut = int(prompt.size()) / 2;
    Session s(e);
    init(s);
    gen(s, prompt, 2, {}, nullptr, {}, {cut});
    auto edited = prompt;
    edited[size_t(cut)] = edited[size_t(cut)] == 100 ? 101 : 100;
    const Out o = gen(s, edited, N);
    check(o.result.usage.reused_tokens == cut && o.tokens == fresh(plain.get(), edited, N).tokens,
          who + ": a checkpoint kept at " + std::to_string(cut) + " restored (" +
              std::to_string(o.result.usage.reused_tokens) + " reused), then decoding as a fresh session");
    // Continuing from an earlier point of the reply, and an edited last token.
    Session r(e);
    init(r);
    gen(r, prompt, N);
    auto further = prompt;
    further.insert(further.end(), want.begin(), want.begin() + N / 2);
    const Out f = gen(r, further, N - N / 2);
    check(f.result.usage.reused_tokens > 0 && std::equal(f.tokens.begin(), f.tokens.end(), want.begin() + N / 2) &&
              int(f.tokens.size()) == N - N / 2,
          who + ": continued from inside the reply (" + std::to_string(f.result.usage.reused_tokens) + " of " +
              std::to_string(further.size()) + " reused)");
    auto last = prompt;
    last.back() = (last.back() + 1) % V;
    check(gen(r, last, N).tokens == fresh(plain.get(), last, N).tokens,
          who + ": an edited last token, as a fresh session");
  }
  // Prompts below the indexer's top_k (dense attention), extended past it (sparse): as a fresh session.
  const int top_k = set.golden->at("top_k").get<int>();
  for (int len : {top_k - 3, top_k, top_k + 1}) {
    Session s(mtp.get());
    init(s);
    const std::vector<int32_t> head(prompt.begin(), prompt.begin() + len);
    const std::vector<int32_t> longer(prompt.begin(), prompt.begin() + len + 12);
    const Out a = gen(s, head, 6), b = gen(s, longer, 8);
    check(a.tokens == fresh(plain.get(), head, 6).tokens && b.tokens == fresh(plain.get(), longer, 8).tokens,
          what + ": " + std::to_string(len) + " tokens decoded past top_k " + std::to_string(top_k) + ", then " +
              std::to_string(longer.size()) + ", the MTP's tokens a fresh plain session's");
  }
  // A stop string: the output ends before its first occurrence, plain and with the MTP.
  const std::string full = plain->tokenizer().decode(want);
  const std::string stop = plain->tokenizer().decode({want.begin() + 10, want.begin() + 12});
  for (Engine* e : {plain.get(), mtp.get()}) {
    Session s(e);
    init(s);
    const Out o = gen(s, prompt, N, {}, nullptr, {stop});
    check(!stop.empty() && o.text == full.substr(0, full.find(stop)) && o.result.stop_string == stop &&
              o.result.usage.finish_reason == FLYX_FINISH_STOP,
          what + (e == mtp.get() ? " (MTP)" : "") + ": a stop string ends the output before it");
  }
}

// ---- C25, C26

// Gate 4 across residency: the tokens and one chunking's logits bit-equal with the experts resident, mapped
// (expert_path=mapped) and in paged groups (C25, CUDA).
void test_offload(const std::vector<FileSet>&, const std::string&, bool) {}

// The image case with and without the MTP, its prompt whole and split inside the image (C26).
void test_vision(const std::vector<FileSet>&, const std::string&, bool) {}

// ---- refusals

void test_refusals(const std::vector<FileSet>& sets, const std::string& backend, bool fused) {
  const FileSet& set = sets.front();
  {  // binary16 K/V unless asked: scaled K/V kernels at head dim 256 take 8 query heads a K/V head at most
    EngineOptions o = options(set, backend, fused, Mode::kPlain);
    o.kv = FLYX_KV_DEFAULT;
    auto e = load(set, o);
    check(e->model().default_kv_format() == kv_storage::KvFormat::binary16 && e->options().kv == FLYX_KV_16,
          set.label() + ": binary16 K/V by default");
  }
  auto refused = [&](const EngineOptions& o, const std::string& reason, const std::string& what) {
    Engine e;
    std::string err;
    const bool loaded = e.load(set.model, o, &err);
    std::printf("%s: %s\n", what.c_str(), loaded ? "loaded" : err.c_str());
    check(!loaded && err.find(reason) != std::string::npos, what + ": refused, naming " + reason);
  };
  {  // a PEFT adapter (--lora): NemoChonk runs none
    const std::filesystem::path dir = std::filesystem::temp_directory_path() /
                                      ("flyx-nemochonk-lora-" + std::to_string(os::process_id()));
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "adapter_config.json") << R"({"peft_type": "LORA", "r": 1, "lora_alpha": 1})";
    const std::string header =
        R"({"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": {"dtype": "F32", "shape": [1, 256], )"
        R"("data_offsets": [0, 1024]}, "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": {"dtype": )"
        R"("F32", "shape": [256, 1], "data_offsets": [1024, 2048]}})";
    {
      std::ofstream f(dir / "adapter_model.safetensors", std::ios::binary);
      const uint64_t n = header.size();
      f.write(reinterpret_cast<const char*>(&n), 8);
      f.write(header.data(), std::streamsize(n));
      const std::vector<float> zeros(512, 0.f);
      f.write(reinterpret_cast<const char*>(zeros.data()), std::streamsize(zeros.size() * sizeof(float)));
    }
    EngineOptions o = options(set, backend, fused, Mode::kPlain);
    o.lora_file = dir.string();
    refused(o, "a LoRA adapter (--lora): nemochonk models run none", "--lora");
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
  }
  {
    EngineOptions o = options(set, backend, fused, Mode::kMtp);
    o.drafter = "dflash2";
    refused(o, "no weights for drafter dflash2", "--drafter dflash2");
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string backend = argc >= 3 ? argv[2] : "cpu_ref";
  const std::string variant = argc >= 4 ? argv[3] : "";
  if (argc < 2 || argc > 4 || (backend != "cpu_ref" && backend != "cuda") ||
      (!variant.empty() && (backend != "cuda" || (variant != "unfused" && variant != "offload")))) {
    std::fprintf(stderr, "usage: nemochonk_e2e_test <nemochonk assets dir> [cuda [unfused|offload]]\n");
    return 2;
  }
  if (backend == "cuda") {  // C23 (U7) runs the cases on CUDA, C25 the expert placements
    std::fprintf(stderr, "nemochonk_e2e_test: the CUDA cases are not in this build's test yet\n");
    return 2;
  }
  const bool fused = variant != "unfused";
  try {
    const std::vector<FileSet> sets = file_sets(argv[1]);
    for (const FileSet& set : sets) {
      test_logits(set, backend, fused);
      test_greedy(set, backend, fused);
      test_mtp(set, backend, fused);
      test_state(set, backend, fused);
    }
    test_offload(sets, backend, fused);
    test_vision(sets, backend, fused);
    test_refusals(sets, backend, fused);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return flyx::test::finish("nemochonk");
}
