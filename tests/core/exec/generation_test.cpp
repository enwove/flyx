// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Regression tests for Generation and Session edge cases:
// 1. Grammar rollback near max_ctx must not launch a speculative round past flyx_room(at, max_ctx).
// 2. Failed Session::prepare() (rewind error) must reset device and host session state cleanly.
// 3. Session::tokenize() must not match an empty history_text_ against every subsequent prompt.
// 4. A backend error taking a round tail's end checkpoint fails a prefill-only request.
// 5. A state an aligned backend keeps inside a longer pass never restarts a round's rows or fewer of its prompt.
// 6. A decode layout move that waits for a reply's first output is made once it is shown, between two rounds, and
//    changes no token.
// 7. A conversation at rest is priced out of the device and back at each way's rate.
// 8. A round goes out behind the one in flight where the reply's objective prices it so: counted, held back while the
//    round ahead may well bring the first output and not where that is long in coming, behind a lookup round, never
//    where every round is masked; how late a launch makes the read ahead measured over a whole reply; the round before
//    the first output; each of two sessions weighing the other's time; no token changed.
// 9. What each reply's first output weighs is measured as it begins, whoever runs it.
// 10. A block drafter's adaptive round that verified no draft is told the planner as one, by the plan of the block it
//     drafted, and never as a round of the plan the chooser prefers.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/exec/score.h"
#include "core/grammar/grammar.h"
#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "core/os/env.h"
#include "core/os/os.h"
#include "core/session/session.h"
#include "nlohmann/json.hpp"
#include "tests/common/batched_pair.h"
#include "tests/common/check.h"
#include "tests/core/modelfile/write_flyx.h"

using namespace flyx;

extern "C" void flyx_test_delegate(const flyx_backend_api*);

namespace {

const flyx_backend_api* g_cpu = nullptr;
int32_t g_tracked_pos = 0;
int32_t g_max_ctx = 64;
bool g_oob_launch = false;
bool g_fail_rewind = false;

const Engine* sharing_during_launch = nullptr;
int interrupt_launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  if (sharing_during_launch) {
    sharing_during_launch->generation_began();
    sharing_during_launch->generation_ended();
  }
  return g_cpu->launch(p, s, g);
}

int hook_prefill(flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
  g_tracked_pos += n;
  return g_cpu->prefill(p, s, t, n, g);
}

int hook_prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
  const int rc = g_cpu->prefill_ex(p, s, in, g);
  if (rc == 0 && in) g_tracked_pos += in->n;
  return rc;
}

int hook_launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  if (!flyx_room(g_tracked_pos, g_max_ctx)) {
    g_oob_launch = true;
    return -1;
  }
  return g_cpu->launch(p, s, g);
}

int hook_read(flyx_seq* s, flyx_round_result* r) {
  const int rc = g_cpu->read(s, r);
  if (rc == 0) g_tracked_pos = r->position;
  return rc;
}

int hook_rewind(flyx_seq* s, int32_t pos, int32_t anchor) {
  if (g_fail_rewind) return -1;
  const int rc = g_cpu->rewind(s, pos, anchor);
  if (rc == 1) g_tracked_pos = pos;
  return rc;
}

void test_grammar_rollback_near_max_ctx(const char* model, const flyx_backend_api* cpu) {
  g_cpu = cpu;
  g_max_ctx = 64;
  g_tracked_pos = 0;
  g_oob_launch = false;
  g_fail_rewind = false;

  auto delegated = *cpu;
  delegated.prefill = hook_prefill;
  delegated.prefill_ex = hook_prefill_ex;
  delegated.launch = hook_launch;
  delegated.read = hook_read;
  delegated.rewind = hook_rewind;
  flyx_test_delegate(&delegated);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = g_max_ctx;
  eo.speculative = true;
  eo.drafter = "mtp";
  eo.width = 3;
  eo.lookup = false;
  eo.adaptive = false;

  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    check(false, "load engine for grammar rollback test: " + err);
    return;
  }

  // Prompt of length max_ctx - FLYX_MAX_ROWS (48): flyx_room(48, 64) is true, flyx_room(49, 64) is false.
  // Pick a prompt whose unconstrained greedy continuation [t0, t1] is valid non-empty UTF-8 so we can
  // construct a real XGrammar const_string grammar accepting t0, t1 and rejecting t2.
  const int prompt_len = g_max_ctx - FLYX_MAX_ROWS;
  std::vector<int32_t> prompt, greedy;
  std::string tag;
  {
    EngineOptions eo_plain = eo;
    eo_plain.max_ctx = 128;
    eo_plain.speculative = false;
    g_max_ctx = 128;
    Engine plain;
    if (!plain.load(model, eo_plain, &err)) {
      check(false, "load plain engine: " + err);
      return;
    }
    for (int attempt = 0; attempt < 64 && tag.empty(); ++attempt) {
      prompt.clear();
      while (static_cast<int>(prompt.size()) < prompt_len) {
        auto ids = engine.tokenizer().encode("hello " + std::to_string(attempt) + " world ");
        prompt.insert(prompt.end(), ids.begin(), ids.end());
      }
      prompt.resize(size_t(prompt_len));
      greedy.clear();
      Session sp(&plain);
      if (!sp.init(&err)) {
        check(false, "plain session init: " + err);
        return;
      }
      GenerateRequest rq;
      rq.prompt = prompt;
      rq.max_new_tokens = 4;
      rq.ignore_eos = true;
      GenerateResult res;
      generate(sp, rq,
               [&](std::string_view, const int32_t* t, int nt) {
                 greedy.insert(greedy.end(), t, t + nt);
                 return true;
               },
               &res, &err);
      if (greedy.size() < 3) continue;
      const std::string t0_str = engine.tokenizer().decode({greedy[0]});
      const std::string t1_str = engine.tokenizer().decode({greedy[1]});
      const std::string t2_str = engine.tokenizer().decode({greedy[2]});
      if (t0_str.empty() || t1_str.empty() || t2_str.rfind("~~~", 0) == 0) continue;
      try {
        const std::string target = t0_str + t1_str + "~~~NEVER_MATCH_SENTINEL~~~";
        const std::string cand = nlohmann::json{
            {"type", "structural_tag"},
            {"format", {{"type", "const_string"}, {"value", target}}},
        }.dump();
        std::string gerr;
        auto m = engine.grammar().matcher(cand, &gerr);
        if (m && m->accept(greedy[0]) && m->accept(greedy[1]) && !m->accept(greedy[2])) tag = cand;
      } catch (const std::exception&) {
      }
    }
  }
  g_max_ctx = 64;
  g_tracked_pos = 0;
  g_oob_launch = false;
  if (tag.empty()) {
    check(false, "could not find a valid UTF-8 greedy prefix for grammar rollback test");
    return;
  }

  auto matcher = engine.grammar().matcher(tag, &err);
  if (!matcher) {
    check(false, "compile const_string grammar: " + err);
    return;
  }

  Session s(&engine);
  if (!s.init(&err)) {
    check(false, "session init: " + err);
    return;
  }
  // Force the drafter oracle (indexed by absolute sequence position) so the speculative round at pos=48
  // verifies [greedy[1], greedy[2]] together and crosses max_ctx - FLYX_MAX_ROWS.
  std::vector<int32_t> oracle = prompt;
  oracle.insert(oracle.end(), greedy.begin(), greedy.end());
  engine.api()->set_oracle(s.seq(), oracle.data(), static_cast<int32_t>(oracle.size()));

  GenerateRequest rq;
  rq.prompt = prompt;
  rq.max_new_tokens = 0;  // unlimited -> relies on flyx_room(at, max_ctx) to stop near context limit
  rq.ignore_eos = true;
  rq.grammar = matcher.get();
  GenerateResult res;
  std::vector<int32_t> out;
  const int rc = generate(s, rq,
                          [&](std::string_view, const int32_t* t, int nt) {
                            out.insert(out.end(), t, t + nt);
                            return true;
                          },
                          &res, &err);
  check(rc == 0 && !g_oob_launch && res.usage.finish_reason == FLYX_FINISH_LENGTH && res.grammar_fixes >= 1,
        "grammar rollback past max_ctx - FLYX_MAX_ROWS finishes cleanly without OOB round launch (rc=" +
            std::to_string(rc) + ", oob=" + std::to_string(g_oob_launch) +
            ", fixes=" + std::to_string(res.grammar_fixes) + ", err=" + err + ")");
}

void test_prepare_failure_resets_session(const char* model, const flyx_backend_api* cpu) {
  g_cpu = cpu;
  g_max_ctx = 128;
  g_tracked_pos = 0;
  g_oob_launch = false;
  g_fail_rewind = false;

  auto delegated = *cpu;
  delegated.prefill = hook_prefill;
  delegated.prefill_ex = hook_prefill_ex;
  delegated.launch = hook_launch;
  delegated.read = hook_read;
  delegated.rewind = hook_rewind;
  flyx_test_delegate(&delegated);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = g_max_ctx;
  eo.speculative = false;

  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    check(false, "load engine for prepare reset test: " + err);
    return;
  }

  Session s(&engine);
  if (!s.init(&err)) {
    check(false, "session init: " + err);
    return;
  }

  const auto p1 = engine.tokenizer().encode("The quick brown fox jumps over the lazy dog.");
  const auto p2 = engine.tokenizer().encode("A completely different prompt that triggers rewind.");
  GenerateRequest rq1;
  rq1.prompt = p1;
  rq1.max_new_tokens = 4;
  rq1.ignore_eos = true;
  GenerateResult r1;
  check(generate(s, rq1, [](std::string_view, const int32_t*, int) { return true; }, &r1, &err) == 0 &&
            s.state_pos() > 0,
        "initial generation populates session state");

  // Inject a rewind error during Session::prepare() on a diverging prompt.
  g_fail_rewind = true;
  GenerateRequest rq2;
  rq2.prompt = p2;
  rq2.max_new_tokens = 4;
  rq2.ignore_eos = true;
  GenerateResult r2;
  const int rc2 = generate(s, rq2, [](std::string_view, const int32_t*, int) { return true; }, &r2, &err);
  g_fail_rewind = false;
  check(rc2 != 0 && s.state_pos() == 0 && s.tokens().empty(),
        "failed Session::prepare() resets state_pos and tokens (rc=" + std::to_string(rc2) +
            ", state_pos=" + std::to_string(s.state_pos()) + ", tokens=" + std::to_string(s.tokens().size()) + ")");

  // Subsequent generation on the same session must succeed from cold start and match a fresh session.
  std::vector<int32_t> after_toks, fresh_toks;
  GenerateResult r3, rf;
  const int rc3 = generate(s, rq2,
                           [&](std::string_view, const int32_t* t, int nt) {
                             after_toks.insert(after_toks.end(), t, t + nt);
                             return true;
                           },
                           &r3, &err);
  Session fresh(&engine);
  fresh.init(&err);
  const int rcf = generate(fresh, rq2,
                           [&](std::string_view, const int32_t* t, int nt) {
                             fresh_toks.insert(fresh_toks.end(), t, t + nt);
                             return true;
                           },
                           &rf, &err);
  check(rc3 == 0 && rcf == 0 && r3.usage.reused_tokens == 0 && after_toks == fresh_toks,
        "session recovers cleanly after prepare() failure and matches fresh session");
}

void test_empty_history_text_tokenize(const char* model, const flyx_backend_api* cpu) {
  g_cpu = cpu;
  flyx_test_delegate(cpu);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 128;
  eo.speculative = false;
  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    check(false, "load engine for empty history_text test: " + err);
    return;
  }

  // Find a token id in [0, vocab) whose decode() is empty (e.g. padding id >= n_tokens or empty piece).
  int32_t empty_id = -1;
  const int vocab = engine.model().desc().vocab;
  for (int32_t id = vocab - 1; id >= 0; --id) {
    if (engine.tokenizer().decode({id}).empty()) {
      empty_id = id;
      break;
    }
  }
  if (empty_id < 0) {  // the tiny model has one: without it the history text below would be tested on nothing
    check(false, "the tiny model has a token whose decode() is empty (a padding id or an empty piece)");
    return;
  }

  Session s(&engine);
  if (!s.init(&err)) {
    check(false, "session init: " + err);
    return;
  }
  s.publish({empty_id, empty_id}, {}, 0, -1);
  check(!s.history().empty() && s.history_text().empty(), "published history has non-empty ids with empty decoded text");

  const std::string next = "Hello world";
  const auto got = s.tokenize(next);
  const auto expected = engine.tokenizer().encode(next);
  check(got == expected, "Session::tokenize() does not prepend empty-text history tokens to a new text prompt");

  const std::vector<TextSpan> literal{{0, next.size()}};
  const PromptEncoding encoding{true, literal};
  s.publish(expected, {empty_id}, 1, -1, nullptr, nullptr, nullptr, &encoding);
  auto longer = expected;
  longer.push_back(empty_id);
  const auto rest = engine.tokenizer().encode(" again", &literal);
  longer.insert(longer.end(), rest.begin(), rest.end());
  check(s.history_text() == next && s.tokenize(next, &literal) == expected && s.tokenize(next + " again", &literal) == longer,
        "the same prompt again is its own tokens; one that goes on keeps the reply's, text or none");
}

// The costs the rounds read teach (Engine::round_costs, lookup_costs): text that repeats, so that rounds draft by
// lookup, one in flight (each launched with none ahead of it, timed from its launch), and MTP's rounds besides.
void test_round_costs_learned(const char* model, const flyx_backend_api* cpu) {
  g_cpu = cpu;
  auto delegated = *cpu;
  delegated.launch = interrupt_launch;
  flyx_test_delegate(&delegated);
  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 512;
  eo.speculative = true;
  eo.drafter = "mtp";
  eo.lookup = true;
  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    check(false, "load engine for learned costs: " + err);
    return;
  }
  Session s(&engine);
  if (!s.init(&err)) {
    check(false, "session init: " + err);
    return;
  }
  GenerateRequest rq;
  for (int k = 0; k < 12; ++k) {
    const auto ids = engine.tokenizer().encode("one two three four five six seven eight ");
    rq.prompt.insert(rq.prompt.end(), ids.begin(), ids.end());
  }
  rq.max_new_tokens = 160;
  rq.ignore_eos = true;
  const int at = int(rq.prompt.size()) + rq.max_new_tokens;
  auto costs_of = [&](const RoundCosts* costs) {
    std::vector<double> c;
    for (size_t k = 0; costs && k < costs->size(); ++k) c.push_back(costs->cost(k, at));
    return c;
  };
  for (const char* name : {"dspark", "dflash2"}) {
    Engine parallel;
    EngineOptions block = eo;
    block.drafter = name;
    const auto path = block.drafter == "dspark" ? std::filesystem::path(model).parent_path() / "tiny_dspark.flyx"
                                                : std::filesystem::path(model);
    if (!parallel.load(path.string(), block, &err)) { check(false, err); return; }
    RoundChoice round;
    round.drafter = 0;
    check(round.measures_fixed_cost(parallel.model()), block.drafter + " fixed rounds teach fixed costs");
    round.adaptive = true;
    check(!round.measures_fixed_cost(parallel.model()), block.drafter + " adaptive rounds pay for the full block");
  }
  RoundChoice sequential;
  sequential.drafter = 0;
  sequential.adaptive = true;
  check(sequential.measures_fixed_cost(engine.model()), "stopped MTP rounds teach the verified width's cost");
  // A wide round's calibrated price can stay at its narrower neighbour's floor even after an observation.
  // Start below the duration of a cpu_ref round so every timed sample changes the price deterministically.
  for (RoundCosts* costs : {engine.lookup_costs(), engine.round_costs()}) {
    if (!costs) { check(false, "missing learned cost table"); return; }
    costs->reset(std::vector<double>(costs->size(), 0.001), 0);
  }
  const std::vector<double> lookup_before = costs_of(engine.lookup_costs()), before = costs_of(engine.round_costs());
  GenerateResult res;
  const int rc = generate(s, rq, [](std::string_view, const int32_t*, int) { return true; }, &res, &err);
  check(rc == 0 && res.lookup_rounds > 1, "rounds drafted by lookup: " + std::to_string(res.lookup_rounds));
  auto list = [](const std::vector<double>& v) {
    std::string t;
    for (double x : v) t += (t.empty() ? "" : " ") + std::to_string(x);
    return t;
  };
  check(!lookup_before.empty() && costs_of(engine.lookup_costs()) != lookup_before,
        "a lookup round's cost learned from the rounds read (launched with none in flight): " + list(lookup_before) +
            " -> " + list(costs_of(engine.lookup_costs())));
  check(!before.empty() && costs_of(engine.round_costs()) != before, "a round's cost learned from the rounds read");

  // Two sessions of the engine generating at once (as the C API lets threads do, here in turn on one): neither's
  // rounds are timed, the other's work in its clock.
  Session a(&engine), b(&engine);
  if (!a.init(&err) || !b.init(&err)) {
    check(false, "two sessions: " + err);
    return;
  }
  const std::vector<double> lookup_shared = costs_of(engine.lookup_costs()), shared = costs_of(engine.round_costs());
  {
    TextSink none = [](std::string_view, const int32_t*, int) { return true; };
    Generation ga(&a, rq, none), gb(&b, rq, none);
    check(engine.generations() == 2, "two generations under way");
    bool a_done = false, b_done = false;
    while (!a_done || !b_done) {
      if (!a_done) a_done = ga.advance(true) == Generation::Progress::kDone;
      if (!b_done) b_done = gb.advance(true) == Generation::Progress::kDone;
    }
    check(!ga.failed() && !gb.failed() && ga.result().usage.new_tokens > 0 &&
              gb.result().usage.new_tokens == ga.result().usage.new_tokens,
          "both generate: " + std::to_string(ga.result().usage.new_tokens) + " and " +
              std::to_string(gb.result().usage.new_tokens) + " tokens" + (ga.failed() ? ", " + ga.error() : "") +
              (gb.failed() ? ", " + gb.error() : ""));
  }
  sharing_during_launch = &engine;
  const int interrupted = generate(a, rq, [](std::string_view, const int32_t*, int) { return true; }, &res, &err);
  sharing_during_launch = nullptr;
  check(interrupted == 0 && res.usage.rounds > 2 && costs_of(engine.round_costs()) == shared &&
            costs_of(engine.lookup_costs()) == lookup_shared, "overlap entirely inside backend launch excludes its timing");
  check(engine.generations() == 0, "none under way after");
  check(costs_of(engine.round_costs()) == shared && costs_of(engine.lookup_costs()) == lookup_shared,
        "two generations at once: no round's cost learned");
}

// A request naming no limit (max_new_tokens 0): the engine's default (EngineOptions::max_new_tokens, serve's
// --max-tokens), else the end of the context; one that names a limit keeps it.
void test_default_max_new_tokens(const char* model, const flyx_backend_api* cpu) {
  g_cpu = cpu;
  flyx_test_delegate(cpu);
  auto run = [&](int engine_default, int asked, int* got) {
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 96;
    eo.speculative = false;
    eo.max_new_tokens = engine_default;
    Engine engine;
    std::string err;
    if (!engine.load(model, eo, &err)) return check(false, "load engine for the default reply limit: " + err), false;
    Session s(&engine);
    if (!s.init(&err)) return check(false, "session init: " + err), false;
    GenerateRequest rq;
    rq.prompt = engine.tokenizer().encode("one two three");
    rq.max_new_tokens = asked;
    rq.ignore_eos = true;
    GenerateResult res;
    if (generate(s, rq, [](std::string_view, const int32_t*, int) { return true; }, &res, &err) != 0)
      return check(false, "generate: " + err), false;
    *got = res.usage.new_tokens;
    return true;
  };
  int got = 0;
  if (run(7, 0, &got)) check(got == 7, "no limit asked: the engine's default, 7 tokens (" + std::to_string(got) + ")");
  if (run(7, 3, &got)) check(got == 3, "a limit asked: its own, 3 tokens (" + std::to_string(got) + ")");
  if (run(0, 0, &got))
    check(got > 7 && got <= 96, "no limit anywhere: up to the context's end (" + std::to_string(got) + " tokens)");
}

// A spent thinking budget's rule of the test's own (interfaces::SpentBudget), on token ids written as text ("#ID "):
// the tokens `refused` right after the token `after` (-1: after any token, right after the close too); the reply may
// end (a stop token come) wherever `stop` says.
class Refuse final : public interfaces::SpentBudget {
 public:
  Refuse(int32_t after, std::vector<int32_t> refused, bool stop = true)
      : after_(after < 0 ? "" : text(after)), stop_(stop) {
    for (int32_t t : refused) refused_.push_back(text(t));
  }
  static std::string text(int32_t id) { return "#" + std::to_string(id) + " "; }
  Hold holds(std::string_view, std::string_view) const override { return Hold::kFree; }
  bool may_refuse(std::string_view token) const override {
    return std::find(refused_.begin(), refused_.end(), token) != refused_.end();
  }
  bool refuses(std::string_view after, std::string_view token) const override {
    return may_refuse(token) && (after_.empty() || after == after_);
  }
  bool may_stop(std::string_view) const override { return stop_; }
  void follow(std::string* after, std::string_view token) const override { *after = token; }

 private:
  std::string after_;
  bool stop_;
  std::vector<std::string> refused_;
};

// Each round's result as it was read: where its first token sits in the sequence, and how many it has (a test's own
// record).
struct RoundRead {
  int32_t first, n;
};
std::vector<RoundRead> g_round_reads;
int record_read(flyx_seq* s, flyx_round_result* r) {
  const int rc = g_cpu->read(s, r);
  if (rc == 0) g_round_reads.push_back({r->position - r->n_tokens + 1, r->n_tokens});
  return rc;
}

// A thinking budget (GenerateRequest::thinking_budget): the reply thinks that many tokens and then writes the closing
// marker, with a drafter as without one (the budget is held as a grammar is: a speculative round gives plain
// decoding's tokens), then goes on as the model would from there, nothing written for it.  The markers are ordinary
// words, so the model writes them only when made to; or the close is one of the model's own tokens where it first
// comes in the reply with no budget, the budget running out there.  Where the budget runs out the model chooses first:
// a close it writes there is its own, the reply the one with no budget; another token is refused and the close chosen
// in its place, the budget's.  A close of one token (harmony's <|end|>) at the first round's first token (budget 1, the
// round launched with nothing in flight) and later (rounds in flight), plain, with prompt lookup's rounds and with
// MTP's and lookup's.  Once the budget is spent what the format's rule refuses is refused (thinking_refusals:
// harmony's: what would not make the reply its final message or a tool call), here a rule of the test's own: a pair of
// the model's own tokens after the close (its second, where it follows the first, chosen again in its place), or one
// token (wherever it would come), whether the budget's close spent the budget or the model's own did; a stop token of
// the request's where the rule says the reply may not end yet, refused as such a token is (where it may end, the
// reply ends at it); two tokens at once, the model's choice and the one that would come in its place, so that a third
// comes; and where the reply's grammar takes only tokens the rule refuses, the budget gives way and the grammar's
// token comes.
// Sampled (a reply unlike the greedy one) too, and with drafts given that the model accepts, so that the budget runs
// out, or the refused token comes, in a drafted row; and under a presence penalty.  The budget's refusals are counted
// apart from the grammar's; a budget of 0 is refused.
void test_thinking_budget(const char* model, const flyx_backend_api* cpu) {
  g_cpu = cpu;
  flyx_backend_api delegated = *cpu;
  delegated.read = record_read;
  flyx_test_delegate(&delegated);
  constexpr int kBudget = 9, kReply = 40;
  constexpr float kHot = 4.f;  // sampled replies far from the greedy ones
  struct Budget {
    int tokens = -1;  // -1: none
    std::vector<int32_t> close;
    std::shared_ptr<const ThinkingBudget::Refusals> refusals;
    float presence = 0;
    float temperature = 0;  // above 0: sampled, with a fixed seed
    std::string grammar;    // a structural tag the reply must match (none: empty)
    std::vector<int32_t> stops;  // the request's stop tokens (GenerateRequest::stop_tokens)
  };
  // The rounds: none drafted (plain decoding); prompt lookup's; MTP's and lookup's; MTP's of 3 drafts, the drafts
  // given (set_oracle).
  enum Mode { kPlain, kLookup, kMtp, kGiven };
  const char* const kModeNames[] = {"plain", "lookup", "MTP and lookup", "drafts given"};
  std::vector<int32_t> open, words;  // the markers
  // The reply to `prompt` under `how`: its tokens, and the generation's result; kGiven's drafts are `given`'s tokens
  // (a reply to the prompt).  The rounds read: g_round_reads.
  auto run = [&](Mode mode, const std::vector<int32_t>& prompt, const Budget& how, int max_new,
                 std::vector<int32_t>* out, GenerateResult* result = nullptr,
                 const std::vector<int32_t>* given = nullptr) {
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 160;
    eo.speculative = mode != kPlain;
    if (mode != kPlain) eo.drafter = mode == kLookup ? "none" : "mtp";
    if (mode == kGiven) eo.lookup = false, eo.lookup_given = true, eo.width = 3, eo.adaptive = false;
    Engine engine;
    std::string err;
    if (!engine.load(model, eo, &err)) return check(false, "load engine for the thinking budget: " + err), false;
    engine.unified_planner().note_host_turn(1.0);  // a turn to hide: rounds in flight from the reply's second on
    Session s(&engine);
    if (!s.init(&err)) return check(false, "session init: " + err), false;
    std::vector<int32_t> drafts;
    if (given) {
      drafts = prompt;
      drafts.insert(drafts.end(), given->begin(), given->end());
      engine.api()->set_oracle(s.seq(), drafts.data(), int32_t(drafts.size()));
    }
    GenerateRequest rq;
    rq.prompt = prompt;
    rq.max_new_tokens = max_new;
    rq.ignore_eos = true;
    rq.thinking_budget = how.tokens;
    rq.thinking_open = open;
    rq.thinking_close = how.close;
    rq.thinking_refusals = how.refusals;
    rq.thinking_inside = true;
    rq.stop_tokens = how.stops;
    std::unique_ptr<GrammarMatcher> matcher;
    if (!how.grammar.empty()) {
      matcher = engine.grammar().matcher(how.grammar, &err);
      if (!matcher) return check(false, "compile the reply's grammar: " + err), false;
      rq.grammar = matcher.get();
    }
    rq.sampling.presence_penalty = how.presence;
    rq.sampling.temperature = how.temperature;
    rq.sampling.seed = 20261129;
    g_round_reads.clear();
    GenerateResult res;
    if (generate(s, rq, [](std::string_view, const int32_t*, int) { return true; }, &res, &err) != 0)
      return check(false, "generate: " + err), false;
    // The reply: the tokens after the prompt (a drafter's session may hold a round's past the reply's end).
    const auto from = s.tokens().begin() + long(rq.prompt.size());
    *out = std::vector<int32_t>(from, from + res.usage.new_tokens);
    if (result) *result = res;
    return true;
  };
  auto join = [](std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
  };
  auto head = [](const std::vector<int32_t>& r, size_t n) {
    return std::vector<int32_t>(r.begin(), r.begin() + long(std::min(n, r.size())));
  };
  // Where two replies part: their lengths, and the tokens around the first difference (a's/b's).
  auto first_difference = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    size_t differ = 0;
    while (differ < a.size() && differ < b.size() && a[differ] == b[differ]) ++differ;
    std::string around;
    for (size_t k = differ > 2 ? differ - 2 : 0; k < std::max(a.size(), b.size()) && k < differ + 3; ++k)
      around += " " + (k < a.size() ? std::to_string(a[k]) : "-") + "/" + (k < b.size() ? std::to_string(b[k]) : "-");
    return std::to_string(a.size()) + " and " + std::to_string(b.size()) + " tokens; first difference at " +
           std::to_string(differ) + ":" + around;
  };
  // Where a token first comes in a reply.
  auto firsts = [](const std::vector<int32_t>& r) {
    std::vector<size_t> at;
    for (size_t k = 0; k < r.size(); ++k)
      if (std::find(r.begin(), r.begin() + long(k), r[k]) == r.begin() + long(k)) at.push_back(k);
    return at;
  };
  // A token of the words that is not among the reply's first k + 1: a close of one token the model has not written
  // by the budget's end at k, nor writes there (-1: none).
  auto unwritten = [&](const std::vector<int32_t>& r, size_t k) {
    const std::vector<int32_t> upto = head(r, k + 1);
    for (int32_t t : words)
      if (std::find(upto.begin(), upto.end(), t) == upto.end()) return t;
    return int32_t(-1);
  };
  // Whether the reply's token k (after a prompt of n tokens) came in a round's drafted rows, after its first token, in
  // the rounds the last run read.
  auto drafted_row = [](size_t n, size_t k) {
    const int32_t at = int32_t(n + k);
    for (const RoundRead& r : g_round_reads)
      if (r.n > 1 && at > r.first && at < r.first + r.n) return true;
    return false;
  };
  // Whether the reply has b right after a, a at k or later and b before `until`.
  auto follows = [](const std::vector<int32_t>& r, size_t k, int32_t a, int32_t b, size_t until = SIZE_MAX) {
    for (size_t q = k; q + 1 < r.size() && q + 1 < until; ++q)
      if (r[q] == a && r[q + 1] == b) return true;
    return false;
  };
  // The place of the second of the first pair of unlike tokens from k on (0: none): a choice for a budget spent before
  // k to refuse, its second token where it follows the first (the reply has the pair nowhere before it).
  auto pair_from = [](const std::vector<int32_t>& r, size_t k) {
    for (size_t q = k; q + 1 < r.size(); ++q)
      if (r[q] != r[q + 1]) return q + 1;
    return size_t(0);
  };
  // A spent budget's refusal of the tokens bs right after a, or after any token (a: -1): the test's rule, on the
  // vocabulary's tokens as Refuse writes them.
  std::deque<Refuse> rules;
  std::vector<std::string> texts;  // each token's text as Refuse writes it
  auto refusal = [&](int32_t a, std::vector<int32_t> bs, bool stop = true) {
    const Refuse& rule = rules.emplace_back(a, std::move(bs), stop);
    return std::make_shared<const ThinkingBudget::Refusals>(
        rule, int32_t(texts.size()), [&texts](int32_t id) { return std::string_view(texts[size_t(id)]); });
  };
  // The reply under the refusal of the pair (r[at - 1], r[at]) after the budget's end: r's tokens before the pair's
  // second, then another in its place, and nowhere b after a from `from` on.
  auto refused_at = [&](const std::vector<int32_t>& got, const std::vector<int32_t>& r, size_t at, size_t from) {
    return got.size() > at && std::equal(r.begin(), r.begin() + long(at), got.begin()) && got[at] != r[at] &&
           !follows(got, from, r[at - 1], r[at]);
  };
  auto fixes = [](const GenerateResult& r) {
    return std::to_string(r.thinking_fixes) + " refused by the budget, " + std::to_string(r.grammar_fixes) +
           " by the grammar";
  };
  std::vector<int32_t> base;
  std::vector<std::vector<int32_t>> prompts;  // the base prompt, then the same with a few words after it
  {
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.speculative = false;
    Engine engine;
    std::string err;
    if (!engine.load(model, eo, &err)) return check(false, "load engine for the thinking budget: " + err);
    const Tokenizer& tok = engine.tokenizer();
    for (int k = 0; k < 3; ++k) base = join(base, tok.encode("one two three four five six seven eight "));
    prompts.push_back(base);
    for (const char* more : {"nine", "ten eleven", "twelve", "thirteen fourteen", "fifteen", "sixteen seventeen"})
      prompts.push_back(join(base, tok.encode(more)));
    open = tok.encode(" open the gate");
    words = tok.encode(" lighthouse harbor");
    for (int32_t id = 0; id < engine.model().desc().vocab; ++id) texts.push_back(Refuse::text(id));
  }
  std::vector<int32_t> own;  // the reply with no budget
  if (!run(kPlain, base, {}, kReply, &own)) return;
  check(std::search(own.begin(), own.end(), open.begin(), open.end()) == own.end() &&
            std::search(own.begin(), own.end(), words.begin(), words.end()) == own.end(),
        "the reply with no budget writes neither marker of words");

  // The budget's close of words: after its tokens, the reply with no budget's, the marker, whatever the model would
  // write there; then the model's own continuation, nothing written for it (two rounds in flight must not write a
  // second marker, nor drop a token).  Then that continuation's first token as a choice the spent budget refuses after
  // any token (the greedy continuation may be one token over and over): refused right after the close and wherever it
  // would come after, another token chosen in its place.
  for (int tokens : {kBudget, 1}) {
    const Budget how{tokens, words, {}};
    const std::string what = "budget " + std::to_string(tokens);
    std::vector<int32_t> plain, mtp, looked;
    GenerateResult res;
    if (!run(kPlain, base, how, kReply, &plain, &res) || !run(kMtp, base, how, kReply, &mtp) ||
        !run(kLookup, base, how, kReply, &looked))
      return;
    const size_t marked = size_t(tokens) + words.size();
    const bool at_budget = plain.size() > marked && std::equal(own.begin(), own.begin() + tokens, plain.begin()) &&
                           std::equal(words.begin(), words.end(), plain.begin() + tokens);
    check(res.rounds_behind > 0, what + ": rounds in flight behind another: " + std::to_string(res.rounds_behind));
    check(at_budget && res.thinking_fixes >= 1 && res.grammar_fixes == 0,
          what + ": the closing marker written right after the reply's first " + std::to_string(tokens) +
              " tokens (" + fixes(res) + ")");
    check(mtp == plain && looked == plain, "  MTP's and lookup's rounds give plain decoding's reply (" +
                                               first_difference(mtp, plain) + "; " + first_difference(looked, plain) +
                                               ")");
    if (!at_budget) continue;
    std::vector<int32_t> after;
    if (!run(kPlain, join(base, head(plain, marked)), {}, kReply - int(marked), &after)) return;
    const std::vector<int32_t> tail(plain.begin() + long(marked), plain.end());
    check(tail == after, "  after it, the model's own continuation, nothing written for it (" +
                             std::to_string(tail.size()) + " tokens against " + std::to_string(after.size()) + ")");
    const int32_t first = plain[marked];
    Budget refusing = how;
    refusing.refusals = refusal(-1, {first});
    std::vector<int32_t> refused;
    GenerateResult rres;
    if (!run(kPlain, base, refusing, kReply, &refused, &rres)) return;
    check(refused.size() > marked && std::equal(plain.begin(), plain.begin() + long(marked), refused.begin()) &&
              std::find(refused.begin() + long(marked), refused.end(), first) == refused.end() &&
              rres.thinking_fixes > res.thinking_fixes && rres.grammar_fixes == 0,
          "  its first token after the close, " + std::to_string(first) + ", refused: the reply up to the close, then "
          "other tokens only (" + first_difference(refused, plain) + "; " + fixes(rres) + ")");
    for (Mode m : {kLookup, kMtp}) {
      std::vector<int32_t> got;
      if (!run(m, base, refusing, kReply, &got, &rres)) return;
      check(got == refused, "    " + std::string(kModeNames[m]) + ": plain decoding's reply (" +
                                first_difference(got, refused) + "; " + fixes(rres) + ")");
    }
    // That token a stop token of the request's: where the rule lets the reply end there, the reply ends at it; where
    // it does not yet (SpentBudget::may_stop), the stop is refused as a token the rule refuses is, another chosen in
    // its place, plain and drafted alike.
    Budget ending = how, held = how;
    ending.stops = held.stops = {first};
    ending.refusals = refusal(-1, {}, true);
    held.refusals = refusal(-1, {}, false);
    std::vector<int32_t> ended, going;
    GenerateResult eres;
    if (!run(kPlain, base, ending, kReply, &ended, &eres) || !run(kPlain, base, held, kReply, &going, &rres)) return;
    check(ended == head(plain, marked) && eres.stop_token == first && going.size() > marked &&
              std::equal(plain.begin(), plain.begin() + long(marked), going.begin()) && going[marked] != first &&
              rres.thinking_fixes > res.thinking_fixes && rres.grammar_fixes == 0,
          "  it the request's stop token: the reply ends at it where the rule lets it end, else another token in its "
          "place, " + (going.size() > marked ? std::to_string(going[marked]) : std::string("none")) + " (" +
              fixes(rres) + ")");
    for (Mode m : {kLookup, kMtp}) {
      std::vector<int32_t> got;
      if (!run(m, base, held, kReply, &got, &rres)) return;
      check(got == going, "    " + std::string(kModeNames[m]) + ": plain decoding's reply (" +
                              first_difference(got, going) + "; " + fixes(rres) + ")");
    }
    // Two tokens refused at once, the model's choice and the token that came in its place: the mask leaves out both,
    // and a third comes.
    const int32_t second = refused[marked];
    Budget both = how;
    both.refusals = refusal(-1, {first, second});
    std::vector<int32_t> third;
    if (!run(kPlain, base, both, kReply, &third, &rres)) return;
    auto none_of = [&](const std::vector<int32_t>& r, int32_t t) {
      return std::find(r.begin() + long(marked), r.end(), t) == r.end();
    };
    check(third.size() > marked && std::equal(plain.begin(), plain.begin() + long(marked), third.begin()) &&
              third[marked] != first && third[marked] != second && none_of(third, first) && none_of(third, second) &&
              rres.grammar_fixes == 0,
          "  it and " + std::to_string(second) + ", the token in its place, refused together: a third in their "
          "place, " + std::to_string(third[marked]) + ", and neither after (" + first_difference(third, refused) +
              "; " + fixes(rres) + ")");
    for (Mode m : {kLookup, kMtp}) {
      std::vector<int32_t> got;
      if (!run(m, base, both, kReply, &got, &rres)) return;
      check(got == third, "    " + std::string(kModeNames[m]) + ": plain decoding's reply (" +
                              first_difference(got, third) + "; " + fixes(rres) + ")");
    }
  }

  // A grammar that takes, right after the budget's close, only tokens the spent budget refuses: holding to both would
  // leave no token there, so the budget gives way and the grammar's token comes, plain and drafted alike.  The grammar:
  // the reply with no budget's first tokens, the close, then a text the model never writes (the first prompt and
  // budget whose reply's first tokens are whole UTF-8 text); the rule refuses each token the grammar takes after the
  // close.
  {
    std::string tag;
    std::vector<int32_t> takes, prompt, free_reply;  // the tokens the grammar takes after the close
    int budget = 0;
    {
      EngineOptions eo;
      eo.backend = "test-host-kv";
      eo.speculative = false;
      Engine engine;
      std::string err;
      if (!engine.load(model, eo, &err)) return check(false, "load engine for the grammar: " + err);
      for (size_t k = 0; k < prompts.size() && tag.empty(); ++k) {
        if (!run(kPlain, prompts[k], {}, kReply, &free_reply)) return;
        for (int b = kBudget; b >= 2 && tag.empty(); --b) {
          try {
            const std::string text = engine.tokenizer().decode(join(head(free_reply, size_t(b)), words)) + "~~~";
            tag = nlohmann::json{{"type", "structural_tag"}, {"format", {{"type", "const_string"}, {"value", text}}}}
                      .dump();
            prompt = prompts[k], budget = b;
          } catch (const std::exception&) {  // not whole UTF-8 text
          }
        }
      }
      auto m = tag.empty() ? nullptr : engine.grammar().matcher(tag, &err);
      bool on = m != nullptr;
      for (int32_t t : join(head(free_reply, size_t(budget)), words)) on = on && m->accept(t);
      if (on) {
        std::vector<uint32_t> mask(size_t(engine.grammar().words()));
        m->allowed(mask.data());
        for (size_t w = 0; w < mask.size(); ++w)
          for (int bit = 0; bit < 32; ++bit)
            if (mask[w] >> bit & 1u) takes.push_back(int32_t(w * 32 + size_t(bit)));
      }
      check(on && !takes.empty(), "a grammar of a reply's first " + std::to_string(budget) + " tokens, the close and "
                                  "a text no reply writes: " + std::to_string(takes.size()) + " tokens it takes after "
                                  "the close " + err);
      if (!on || takes.empty()) return;
    }
    Budget held{budget, words, refusal(-1, takes)};
    held.grammar = tag;
    const size_t closed = size_t(budget) + words.size();
    std::vector<int32_t> plain, got;
    GenerateResult res;
    if (!run(kPlain, prompt, held, int(closed) + 4, &plain, &res)) return;
    check(plain.size() > closed && std::equal(free_reply.begin(), free_reply.begin() + budget, plain.begin()) &&
              std::equal(words.begin(), words.end(), plain.begin() + budget) &&
              std::find(takes.begin(), takes.end(), plain[closed]) != takes.end() && res.thinking_fixes >= 1,
          "  under it, budget " + std::to_string(budget) + ": the close, then the grammar's token, " +
              std::to_string(plain[closed]) + ", which the budget refuses: the budget gave way (" + fixes(res) + ")");
    for (Mode m : {kLookup, kMtp}) {
      if (!run(m, prompt, held, int(closed) + 4, &got, &res)) return;
      check(got == plain, "    " + std::string(kModeNames[m]) + ": plain decoding's reply (" +
                              first_difference(got, plain) + "; " + fixes(res) + ")");
    }
  }

  // The prompt for a close of one of the model's own tokens: the first of a few whose reply with no budget has a new
  // token at 1 and after it (a random model may write its first token again), and no open marker.
  std::vector<int32_t> prompt, mine;  // the prompt, and its reply with no budget
  std::vector<size_t> ends;           // the budget's ends: 1, and the next place a token first comes in the reply
  std::string seen;
  for (const auto& p : prompts) {
    if (!run(kPlain, p, {}, kReply, &mine)) return;
    const std::vector<size_t> at = firsts(mine);
    seen += " [";
    for (size_t k = 0; k < std::min<size_t>(mine.size(), 4); ++k) seen += (k ? " " : "") + std::to_string(mine[k]);
    seen += "]";
    if (at.size() >= 3 && at[1] == 1 && std::search(mine.begin(), mine.end(), open.begin(), open.end()) == mine.end()) {
      prompt = p, ends = {1, at[2]};
      break;
    }
  }
  check(!prompt.empty(), "a prompt whose reply with no budget has a new token at 1 and after it (" + seen + ")");
  if (prompt.empty()) return;

  // The rule where the budget runs out, on a close of one token: at the first round's first token (budget 1: the
  // first token is the prompt's, and the round is launched with nothing in flight) and at the next new token (rounds
  // in flight).  The close the model writes there itself is its own: the reply with no budget, nothing refused.  A
  // close it does not write there comes in place of its token, the budget's, then the model's own continuation.  The
  // budget spent by the model's own close: a pair of the model's tokens after it refused (the second right after the
  // first), the reply with no budget up to the pair's second, then another token in its place.
  for (size_t at : ends) {
    const std::string budget = "budget " + std::to_string(at) + ", a close of one token";
    const Budget mine_close{int(at), {mine[at]}, {}};
    const int32_t c = unwritten(mine, at);
    const Budget cut{int(at), {c}, {}};
    check(c >= 0, budget + ": a token of the words the reply has not written by then");
    if (c < 0) return;
    const std::vector<int32_t> want = join(head(mine, at), {c});
    const size_t pair_at = pair_from(mine, at + 1);
    Budget own_spent = mine_close;
    if (pair_at > 0) own_spent.refusals = refusal(mine[pair_at - 1], {mine[pair_at]});
    check(pair_at > 0, budget + ": a pair of unlike tokens after the model's own close");
    std::vector<int32_t> plain_cut, plain_refused;
    for (Mode m : {kPlain, kLookup, kMtp}) {
      std::vector<int32_t> got;
      GenerateResult res;
      if (!run(m, prompt, mine_close, kReply, &got, &res)) return;
      check(got == mine && res.thinking_fixes == 0 && res.grammar_fixes == 0,
            budget + ", the model's own token there the close, " + kModeNames[m] + ": its own close, the reply the "
            "one with no budget (" + first_difference(got, mine) + "; " + fixes(res) + ")");
      if (!run(m, prompt, cut, kReply, &got, &res)) return;
      if (m == kPlain) {
        plain_cut = got;
        check(got.size() > want.size() && std::equal(want.begin(), want.end(), got.begin()) &&
                  res.thinking_fixes >= 1 && res.grammar_fixes == 0,
              budget + ", another token the close, plain: the close in place of the model's token, the budget's (" +
                  first_difference(got, want) + "; " + fixes(res) + ")");
      } else {
        check(got == plain_cut && res.thinking_fixes >= 1,
              "  " + std::string(kModeNames[m]) + ": plain decoding's reply (" + first_difference(got, plain_cut) +
                  "; " + fixes(res) + ")");
      }
      if (pair_at == 0) continue;
      if (!run(m, prompt, own_spent, kReply, &got, &res)) return;
      if (m == kPlain) {
        plain_refused = got;
        check(refused_at(got, mine, pair_at, at + 1) && res.thinking_fixes >= 1 && res.grammar_fixes == 0,
              budget + ", the model's own close, then the pair " + std::to_string(mine[pair_at - 1]) + " " +
                  std::to_string(mine[pair_at]) + " refused: the reply with no budget up to the pair's second, then "
                  "another token in its place (" + first_difference(got, mine) + "; " + fixes(res) + ")");
      } else {
        check(got == plain_refused, "    " + std::string(kModeNames[m]) + ": plain decoding's reply (" +
                                        first_difference(got, plain_refused) + "; " + fixes(res) + ")");
      }
    }
    if (plain_cut.size() <= want.size()) continue;
    std::vector<int32_t> after;
    if (!run(kPlain, join(prompt, want), {}, kReply - int(want.size()), &after)) return;
    check(std::vector<int32_t>(plain_cut.begin() + long(want.size()), plain_cut.end()) == after,
          "  after the budget's close, the model's own continuation");
  }

  // Sampled, the seed fixed, at a temperature whose reply is not the greedy one.  Drafts given, the sampled reply's
  // own: the model accepts them, the rounds three drafts wide, so that the budget runs out in a drafted row.  The
  // budget's close there: the model's token in that row refused, the close chosen at the next round's first token, the
  // reply plain decoding's (drafts given the sampled reply's, or the budget's reply's); the model's own close in a
  // drafted row: its own, the sampled reply.  Then a pair refused in a drafted row of the budget's reply given as
  // drafts: the pair's second refused there, another token chosen at the next round's first.
  {
    Budget sampled;
    sampled.temperature = kHot;
    std::vector<int32_t> hot, got;
    GenerateResult res;
    if (!run(kPlain, prompt, sampled, kReply, &hot) || !run(kGiven, prompt, sampled, kReply, &got, &res, &hot)) return;
    std::vector<size_t> rows;  // the reply's tokens that came in drafted rows
    for (size_t k = 1; k < hot.size(); ++k)
      if (drafted_row(prompt.size(), k)) rows.push_back(k);
    check(hot != mine && got == hot && !rows.empty() && res.usage.accepted_drafts > 0,
          "sampled at temperature " + std::to_string(int(kHot)) + ": a reply unlike the greedy one (" +
              first_difference(hot, mine) + "), drafts given its own accepted (" +
              std::to_string(res.usage.accepted_drafts) + "), " + std::to_string(rows.size()) +
              " of its tokens in drafted rows");
    // Drafted rows to end the budget in, the first and the last with room for tokens after them: for the budget's
    // close, where a word is not yet written; for the model's own, where a token first comes.
    const std::vector<size_t> new_at = firsts(hot);
    std::vector<size_t> cut_at, own_at;
    for (size_t k : rows) {
      if (k + 4 >= hot.size()) break;
      if (unwritten(hot, k) >= 0) cut_at.push_back(k);
      if (std::find(new_at.begin(), new_at.end(), k) != new_at.end()) own_at.push_back(k);
    }
    for (auto* v : {&cut_at, &own_at})
      if (v->size() > 2) *v = {v->front(), v->back()};
    check(!cut_at.empty() && !own_at.empty(), "  drafted rows to end the budget in");
    bool refused_in_row = false;  // a pair's second refused in a drafted row, for one of the budget's ends
    for (size_t at : cut_at) {
      Budget cut = sampled;
      cut.tokens = int(at), cut.close = {unwritten(hot, at)};
      const std::vector<int32_t> want = join(head(hot, at), cut.close);
      std::vector<int32_t> plain_cut;
      if (!run(kPlain, prompt, cut, kReply, &plain_cut, &res)) return;
      check(plain_cut.size() > want.size() && std::equal(want.begin(), want.end(), plain_cut.begin()) &&
                res.thinking_fixes >= 1,
            "  budget " + std::to_string(at) + ", a close of one token: the sampled reply's first tokens, the close in "
            "place of the model's token (" + first_difference(plain_cut, want) + "; " + fixes(res) + ")");
      for (Mode m : {kLookup, kMtp, kGiven}) {
        if (!run(m, prompt, cut, kReply, &got, &res, m == kGiven ? &hot : nullptr)) return;
        const bool in_row = drafted_row(prompt.size(), at);
        check(got == plain_cut && (m != kGiven || (in_row && res.thinking_fixes >= 1)),
              "    " + std::string(kModeNames[m]) + ": plain decoding's reply" +
                  (m == kGiven ? std::string(", the budget's end in a drafted row (") + (in_row ? "yes" : "no") +
                                     "), the model's token there refused"
                               : std::string()) +
                  " (" + first_difference(got, plain_cut) + "; " + fixes(res) + ")");
      }
      if (!run(kGiven, prompt, cut, kReply, &got, &res, &plain_cut)) return;
      check(got == plain_cut, "    drafts given, the budget's reply: plain decoding's (" +
                                  first_difference(got, plain_cut) + "; " + fixes(res) + ")");
      // The budget's reply given as drafts: its tokens after the close that came in drafted rows, the first whose pair
      // with the token before it is one the reply has not had since the close.
      size_t pair_at = 0;
      for (size_t k = want.size() + 1; k < plain_cut.size() && pair_at == 0; ++k)
        if (drafted_row(prompt.size(), k) && plain_cut[k - 1] != plain_cut[k] &&
            !follows(plain_cut, want.size(), plain_cut[k - 1], plain_cut[k], k))
          pair_at = k;
      if (pair_at == 0) continue;
      Budget refusing = cut;
      refusing.refusals = refusal(plain_cut[pair_at - 1], {plain_cut[pair_at]});
      std::vector<int32_t> plain_refused;
      if (!run(kPlain, prompt, refusing, kReply, &plain_refused, &res)) return;
      check(refused_at(plain_refused, plain_cut, pair_at, want.size()) && res.thinking_fixes >= 2,
            "    then the pair " + std::to_string(plain_cut[pair_at - 1]) + " " + std::to_string(plain_cut[pair_at]) +
                " refused: the reply up to the pair's second, then another token in its place (" +
                first_difference(plain_refused, plain_cut) + "; " + fixes(res) + ")");
      for (Mode m : {kLookup, kMtp, kGiven}) {
        if (!run(m, prompt, refusing, kReply, &got, &res, m == kGiven ? &plain_cut : nullptr)) return;
        const bool in_row = drafted_row(prompt.size(), pair_at);
        refused_in_row = refused_in_row || (m == kGiven && in_row);
        check(got == plain_refused && (m != kGiven || (in_row && res.thinking_fixes >= 2)),
              "      " + std::string(kModeNames[m]) + ": plain decoding's reply" +
                  (m == kGiven ? std::string(", the refused token in a drafted row (") + (in_row ? "yes" : "no") + ")"
                               : std::string()) +
                  " (" + first_difference(got, plain_refused) + "; " + fixes(res) + ")");
      }
    }
    check(refused_in_row, "  a pair's second refused in a drafted row");
    for (size_t at : own_at) {
      Budget own_close = sampled;
      own_close.tokens = int(at), own_close.close = {hot[at]};
      for (Mode m : {kPlain, kLookup, kMtp, kGiven}) {
        if (!run(m, prompt, own_close, kReply, &got, &res, m == kGiven ? &hot : nullptr)) return;
        const bool in_row = drafted_row(prompt.size(), at);
        check(got == hot && res.thinking_fixes == 0 && (m != kGiven || in_row),
              "  budget " + std::to_string(at) + ", the model's sampled token there the close, " + kModeNames[m] +
                  ": its own, the sampled reply" +
                  (m == kGiven ? std::string(", the close accepted in a drafted row (") + (in_row ? "yes" : "no") + ")"
                               : std::string()) +
                  " (" + first_difference(got, hot) + "; " + fixes(res) + ")");
      }
    }
  }

  // Under a presence penalty: the budget's close at the first round's first token, then a pair refused after it,
  // MTP's and lookup's rounds plain decoding's reply (a refused token rolled back out of the reply the penalties
  // count).
  {
    Budget penalized{-1, {}, {}, 1.5f};
    std::vector<int32_t> free_reply, plain, got;
    if (!run(kPlain, prompt, penalized, kReply, &free_reply)) return;
    penalized.tokens = 1, penalized.close = {unwritten(free_reply, 1)};
    const std::vector<int32_t> want = join(head(free_reply, 1), penalized.close);
    if (!run(kPlain, prompt, penalized, kReply, &plain)) return;
    check(penalized.close[0] >= 0 && plain.size() > want.size() && std::equal(want.begin(), want.end(), plain.begin()),
          "under a presence penalty, budget 1: the close after the first token (" + first_difference(plain, want) +
              ")");
    for (Mode m : {kLookup, kMtp}) {
      if (!run(m, prompt, penalized, kReply, &got)) return;
      check(got == plain, "  " + std::string(kModeNames[m]) + ": plain decoding's reply (" +
                              first_difference(got, plain) + ")");
    }
    const size_t pair_at = pair_from(plain, want.size());
    check(pair_at > 0, "  a pair of unlike tokens after the close");
    if (pair_at > 0) {
      penalized.refusals = refusal(plain[pair_at - 1], {plain[pair_at]});
      std::vector<int32_t> refused;
      if (!run(kPlain, prompt, penalized, kReply, &refused)) return;
      check(refused_at(refused, plain, pair_at, want.size()),
            "  the pair " + std::to_string(plain[pair_at - 1]) + " " + std::to_string(plain[pair_at]) +
                " refused after it: the reply up to the pair's second, then another token in its place (" +
                first_difference(refused, plain) + ")");
      for (Mode m : {kLookup, kMtp}) {
        if (!run(m, prompt, penalized, kReply, &got)) return;
        check(got == refused, "    " + std::string(kModeNames[m]) + ": plain decoding's reply (" +
                                  first_difference(got, refused) + ")");
      }
    }
  }

  // A budget of 0 is refused: nothing runs.
  {
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 160;
    Engine engine;
    std::string err;
    if (!engine.load(model, eo, &err)) return check(false, "load engine for the thinking budget: " + err);
    Session s(&engine);
    if (!s.init(&err)) return check(false, "session init: " + err);
    GenerateRequest rq;
    rq.prompt = base;
    rq.max_new_tokens = 8;
    rq.thinking_budget = 0;
    rq.thinking_open = open;
    rq.thinking_close = words;
    rq.thinking_inside = true;
    GenerateResult res;
    size_t shown = 0;
    const int rc = generate(s, rq, [&](std::string_view, const int32_t*, int n) { return shown += size_t(n), true; },
                            &res, &err);
    check(rc != 0 && err == kZeroThinkingBudget && shown == 0 && res.usage.new_tokens == 0,
          "a thinking budget of 0 is refused, nothing generated (\"" + err + "\")");
  }
}

void test_capacity_parity(const char* model) {
  EngineOptions options;
  options.backend = "cpu_ref";
  options.speculative = true;
  options.drafter = "none";  // allow lookup speculation without a capacity-dependent learned drafter
  options.max_ctx = 16384;
  options.kv_ram = 0;
  options.kv_method = "exact";
  options.max_new_tokens = 48;
  Engine e;
  std::string err;
  if (!e.load(model, options, &err)) return check(false, err);
  GenerateRequest rq;
  rq.ignore_eos = true;
  rq.prompt.assign(820, 7);
  check(request_kv_end(e, rq) == 868 && request_capacity(e, rq) == 5120,
        "shared KV prices prompt plus default reply independently of the sequence tier");
  for (float temperature : {0.f, 0.85f}) {
    rq.sampling = SamplingParams{temperature, 0.9f, 16, 731};
    auto collect = [&](Session& s) {
      std::vector<int32_t> ids;
      GenerateResult result;
      const int rc = generate(s, rq, [&](std::string_view, const int32_t* t, int n) {
        if (n) ids.insert(ids.end(), t, t + n);
        return true;
      }, &result, &err);
      check(rc == 0 && ids.size() == 48, "engine reply default honored through the last output row: " + err);
      return ids;
    };
    Session standalone(&e), bounded(&e);
    const auto plan = e.plan_for_capacity(request_capacity(e, rq));
    if (!standalone.init(&err) || !bounded.init(plan, &err)) return check(false, err);
    check(standalone.capacity() == options.max_ctx && bounded.capacity() == 5120 &&
              plan.size.host > 0 && plan.size.host < e.full_session().size.host,
          "bounded cpu_ref bills only its smaller host allocation");
    check(collect(standalone) == collect(bounded), "full and bounded cpu_ref generate identical token IDs");
  }
  rq.max_new_tokens = 6144 - int(rq.prompt.size());
  check(request_kv_end(e, rq) == 6144, "KV admission leaves the physical guard to the planner");
  check(request_capacity(e, rq) == 7168, "exact half-step retains one aligned headroom allowance");
  ++rq.max_new_tokens;
  check(request_capacity(e, rq) == 9216, "one logical position over the half-step advances to the next tier");
  rq.max_new_tokens = INT32_MAX;
  check(request_kv_end(e, rq) == options.max_ctx, "KV admission saturates before adding a large output limit");
  check(request_capacity(e, rq) == options.max_ctx, "wide prompt plus limit arithmetic saturates at model context");
  rq.prefill_only = true;
  check(request_kv_end(e, rq) == int(rq.prompt.size()), "prewarm forecasts only the prompt");
  check(request_capacity(e, rq) == options.max_ctx, "prewarm reserves the requested follow-up envelope");
  rq.max_new_tokens = 0;
  rq.prompt.resize(4090);
  check(request_capacity(e, rq) == 7168, "prewarm crosses the tier boundary with the engine reply default");
}

int g_replay_miss_calls = 0;
int hook_replay_head_miss(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  if (!g) return g_cpu->replay_head(p, s, nullptr);
  ++g_replay_miss_calls;
  return 1;  // ABI 58: pre-head vector unavailable; caller must fall back to prefill
}
const char* hook_stale_last_error() { return "stale unrelated error"; }

// A prefill-only prompt whose last pass is a round's rows (passes of 32): its restore point is the pass's start, and
// the checkpoint at its end serves only the same prompt again (Session::round_tail).  A backend error taking that
// checkpoint fails the request, as one taking any other prompt-end checkpoint does.
int g_ck_calls = 0, g_fail_ck_at = -1;
int hook_counted_checkpoint(flyx_seq* s, int32_t c) {
  if (++g_ck_calls == g_fail_ck_at) return -1;
  return g_cpu->checkpoint(s, c);
}

void test_round_tail_checkpoint_error(const char* model, const flyx_backend_api* cpu) {
  g_cpu = cpu;
  auto delegated = *cpu;
  delegated.checkpoint = hook_counted_checkpoint;
  flyx_test_delegate(&delegated);
  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 128;
  eo.prefill_chunk = 32;
  eo.speculative = false;
  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    check(false, "load engine for the round tail's checkpoint error: " + err);
    return;
  }
  const auto seed = engine.tokenizer().encode("The quick brown fox jumps over the lazy dog.");
  GenerateRequest rq;
  for (int i = 0; i < 40; ++i) rq.prompt.push_back(seed[size_t(i) % seed.size()]);
  rq.prefill_only = true;
  for (const bool fail : {false, true}) {
    Session s(&engine);
    if (!s.init(&err)) {
      check(false, "session init: " + err);
      return;
    }
    g_ck_calls = 0;
    g_fail_ck_at = fail ? 2 : -1;
    GenerateResult res;
    std::string gerr;
    const int rc = generate(s, rq, [](std::string_view, const int32_t*, int) { return true; }, &res, &gerr);
    if (!fail)
      check(rc == 0 && g_ck_calls == 2,
            "a prefill-only prompt ending in a round's pass checkpoints the pass's start and its end (" +
                std::to_string(g_ck_calls) + " checkpoints)");
    else
      check(rc != 0 && gerr.find("could not checkpoint") != std::string::npos && s.state_pos() == 0,
            "a backend error checkpointing the end of a round tail fails the prefill-only request (" + gerr + ")");
  }
  g_fail_ck_at = -1;
}

void test_replay_head_miss_falls_back(const char* model, const flyx_backend_api* cpu) {
  g_cpu = cpu;
  g_replay_miss_calls = 0;
  auto delegated = *cpu;
  delegated.replay_head = hook_replay_head_miss;
  delegated.last_error = hook_stale_last_error;
  flyx_test_delegate(&delegated);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 128;
  eo.speculative = false;
  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    check(false, "load engine for replay_head miss fallback: " + err);
    return;
  }
  Session s(&engine), fresh(&engine);
  if (!s.init(&err) || !fresh.init(&err)) {
    check(false, "session init: " + err);
    return;
  }
  const auto p = engine.tokenizer().encode("The quick brown fox jumps over the lazy dog.");
  auto run = [&](Session& sess, const SamplingParams& sp, GenerateResult* out_res, std::vector<int>* passes) {
    GenerateRequest rq;
    rq.prompt = p;
    rq.max_new_tokens = 8;
    rq.ignore_eos = true;
    rq.sampling = sp;
    if (passes) {
      passes->clear();
      rq.on_prefill = [passes](int done, int) { passes->push_back(done); };
    }
    std::vector<int32_t> toks;
    std::string gerr;
    const int rc = generate(sess, rq,
                            [&](std::string_view, const int32_t* t, int nt) {
                              toks.insert(toks.end(), t, t + nt);
                              return true;
                            },
                            out_res, &gerr);
    check(rc == 0, "replay_head miss fallback generate: " + gerr);
    return toks;
  };
  GenerateResult r1, r2, rf;
  std::vector<int> passes;
  run(s, SamplingParams{}, &r1, nullptr);
  const SamplingParams sp{0.9f, 0.9f, 16, 4242};
  const auto got = run(s, sp, &r2, &passes);
  const auto want = run(fresh, sp, &rf, nullptr);
  check(g_replay_miss_calls == 1 && r2.usage.reused_tokens < int(p.size()) && !passes.empty() &&
            passes.front() == r2.usage.reused_tokens && passes.back() == int(p.size()) && got == want,
        "replay_head returning 1 falls back cleanly to normal prefill and matches fresh (calls=" +
            std::to_string(g_replay_miss_calls) + ", reused=" + std::to_string(r2.usage.reused_tokens) + "/" +
            std::to_string(p.size()) + ")");
}

int g_unaligned_ck_calls = 0;
int g_unaligned_pos = 0;
int hook_unaligned_prefill(flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
  const int rc = g_cpu->prefill(p, s, t, n, g);
  if (rc == 0) g_unaligned_pos += n;
  return rc;
}
int hook_unaligned_prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
  const int rc = g_cpu->prefill_ex(p, s, in, g);
  if (rc == 0) g_unaligned_pos += in->n;
  return rc;
}
int hook_unaligned_rewind(flyx_seq* s, int32_t pos, int32_t anchor) {
  const int rc = g_cpu->rewind(s, pos, anchor);
  if (rc == 1) g_unaligned_pos = pos;
  else if (rc == 0) g_unaligned_pos = 0;
  return rc;
}
int hook_unaligned_restore(flyx_seq* s, int32_t c, int32_t anchor) {
  const int rc = g_cpu->restore(s, c, anchor);
  if (rc >= 0) g_unaligned_pos = rc;
  return rc;
}
int hook_unaligned_checkpoint(flyx_seq* s, int32_t c) {
  ++g_unaligned_ck_calls;
  if (g_unaligned_pos % 16 != 0) return -1;  // aligned-only backend refuses unaligned checkpoint
  return g_cpu->checkpoint(s, c);
}

void test_unaligned_prompt_end_replay(const char* model, const flyx_backend_api* cpu) {
  g_cpu = cpu;
  g_unaligned_ck_calls = 0;
  g_unaligned_pos = 0;
  auto delegated = *cpu;
  delegated.prefill_align = [](flyx_bmodel*) -> int32_t { return 16; };
  delegated.prefill = hook_unaligned_prefill;
  delegated.prefill_ex = hook_unaligned_prefill_ex;
  delegated.rewind = hook_unaligned_rewind;
  delegated.restore = hook_unaligned_restore;
  delegated.checkpoint = hook_unaligned_checkpoint;
  flyx_test_delegate(&delegated);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 128;
  eo.prefill_chunk = 16;
  eo.speculative = false;
  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    check(false, "load engine for unaligned prompt-end replay: " + err);
    return;
  }
  check(engine.prefill_align() == 16, "delegated prefill_align is 16");
  const int align = engine.prefill_align();
  const int n_u = 2 * align + 5;               // 37: non-aligned
  const int aligned_ck = n_u / align * align;  // 32
  std::vector<int32_t> pu;
  const auto seed = engine.tokenizer().encode("The quick brown fox jumps over the lazy dog.");
  for (int i = 0; i < n_u; ++i) pu.push_back(seed[size_t(i) % seed.size()]);

  auto run = [&](Session& sess, int max_new, const SamplingParams& sp, std::vector<int32_t> cks,
                 GenerateResult* out_res, std::vector<int>* passes) {
    GenerateRequest rq;
    rq.prompt = pu;
    rq.max_new_tokens = max_new;
    rq.ignore_eos = true;
    rq.sampling = sp;
    rq.checkpoints = std::move(cks);
    if (passes) {
      passes->clear();
      rq.on_prefill = [passes](int done, int) { passes->push_back(done); };
    }
    std::vector<int32_t> toks;
    std::string gerr;
    const int rc = generate(sess, rq,
                            [&](std::string_view, const int32_t* t, int nt) {
                              toks.insert(toks.end(), t, t + nt);
                              return true;
                            },
                            out_res, &gerr);
    check(rc == 0, "unaligned prompt-end replay generate: " + gerr);
    return toks;
  };
  const SamplingParams greedy{};
  const SamplingParams sampled{0.9f, 0.9f, 16, 2026};
  Session sf1(&engine), sf2(&engine), s(&engine);
  if (!sf1.init(&err) || !sf2.init(&err) || !s.init(&err)) {
    check(false, "session init: " + err);
    return;
  }
  GenerateResult rf1, rf2, r1, r2, r3, r4;
  g_unaligned_pos = 0;
  const auto want_g = run(sf1, 8, greedy, {}, &rf1, nullptr);
  g_unaligned_pos = 0;
  const auto want_s = run(sf2, 8, sampled, {}, &rf2, nullptr);

  std::vector<int> passes;
  g_unaligned_pos = 0;
  run(s, 2, greedy, {aligned_ck}, &r1, nullptr);  // 1 round: inside FLYX_ROUND_SLOTS - 1 (= 2) rollback window
  g_unaligned_ck_calls = 0;
  const auto got_rw_g = run(s, 2, greedy, {}, &r2, &passes);
  check(r2.usage.reused_tokens == n_u && passes == std::vector<int>{n_u} && g_unaligned_ck_calls == 0 &&
            r2.reuse.find("rolled back to prompt end") != std::string::npos &&
            got_rw_g == std::vector<int32_t>(want_g.begin(), want_g.begin() + 2),
        "unaligned n=" + std::to_string(n_u) + " in-window greedy replay skips unaligned checkpoint (" + r2.reuse +
            ", ck_calls=" + std::to_string(g_unaligned_ck_calls) + ")");
  g_unaligned_ck_calls = 0;
  const auto got_rw_s = run(s, 8, sampled, {}, &r3, &passes);
  check(r3.usage.reused_tokens == n_u && passes == std::vector<int>{n_u} && g_unaligned_ck_calls == 0 &&
            r3.reuse.find("rolled back to prompt end") != std::string::npos && got_rw_s == want_s,
        "unaligned n=" + std::to_string(n_u) + " in-window sampled replay (" + r3.reuse + ")");

  // Advance past rollback window: no prompt-end checkpoint exists at 37, so retry safely falls back to 32.
  run(s, 40, greedy, {aligned_ck}, &r1, nullptr);
  const auto got_past = run(s, 8, greedy, {}, &r4, &passes);
  check(r4.usage.reused_tokens == aligned_ck && got_past == want_g,
        "unaligned n=" + std::to_string(n_u) + " past-window safely falls back to aligned checkpoint " +
            std::to_string(aligned_ck) + " (reused=" + std::to_string(r4.usage.reused_tokens) + ", " + r4.reuse + ")");
}

// cpu_ref as a backend whose passes keep a state inside them (the CUDA backend's chunked GDN prefill, alignment 32):
// after a pass, checkpoint() saves the state at the multiple of the alignment it crossed (prefill_snapshot's, else its
// last), short of the pass end.  cpu_ref keeps no such state, so the checkpoint computes it again: the sequence reset,
// the tokens up to it prefilled, saved, and the rest of the pass prefilled after it (cpu_ref's rows give the same
// values in any passes).
constexpr int kKeptAlign = 32;
struct KeptSeq {
  std::vector<int32_t> tokens;  // the sequence's, as far as they are known
  std::vector<int32_t> slot_tokens[FLYX_CHECKPOINTS];
  int32_t pos = 0, anchor = 0;  // its position and next input
  int32_t want = -1, snap = -1; // prefill_snapshot's position; the state the last pass kept (-1: none)
};
struct KeptInside {
  std::map<flyx_seq*, KeptSeq> seqs;
  flyx_plan* plan = nullptr;     // the last pass's
  std::vector<int32_t> loads;    // the tokens of the snapshots the test loads
  int kept_inside = 0;           // checkpoints taken short of the pass end
  bool lost = false;             // a state the emulation could not compute again
} g_kept;
int32_t kept_align(flyx_bmodel*) { return kKeptAlign; }
int kept_seq_new(flyx_bmodel* m, int32_t max_ctx, flyx_seq** out) {
  const int rc = g_cpu->seq_new(m, max_ctx, out);
  if (rc == 0) g_kept.seqs[*out] = {};
  return rc;
}
int kept_seq_new_in(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq** out) {
  const int rc = g_cpu->seq_new_in(m, layout, out);
  if (rc == 0) g_kept.seqs[*out] = {};
  return rc;
}
void kept_seq_free(flyx_seq* s) {
  g_kept.seqs.erase(s);
  g_cpu->seq_free(s);
}
int kept_prefill_snapshot(flyx_seq* s, int32_t pos) {
  g_kept.seqs[s].want = pos;
  return 0;
}
int kept_prefill(flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
  KeptSeq& k = g_kept.seqs[s];
  const int32_t from = k.pos, want = k.want;
  const bool wanted = want >= from && want < from + n && want % kKeptAlign == 0;
  const int32_t boundary = want == FLYX_PREFILL_SNAP_NONE ? -1 : wanted ? want : (from + n) / kKeptAlign * kKeptAlign;
  k.want = -1;
  const int rc = g_cpu->prefill(p, s, t, n, g);
  if (rc != 0) return rc;
  g_kept.plan = p;
  if (k.tokens.size() != size_t(from)) g_kept.lost = true;
  k.tokens.resize(size_t(from));
  k.tokens.insert(k.tokens.end(), t, t + n);
  k.pos = from + n;
  k.snap = boundary >= from && boundary < from + n ? boundary : -1;
  return 0;
}
int kept_prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
  return kept_prefill(p, s, in->tokens, in->n, g);  // the prompts here are text
}
int kept_launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  g_kept.seqs[s].snap = -1;  // rounds write the round slots
  return g_cpu->launch(p, s, g);
}
int kept_read(flyx_seq* s, flyx_round_result* r) {
  const int rc = g_cpu->read(s, r);
  if (rc != 0 || r->n_tokens < 1) return rc;
  KeptSeq& k = g_kept.seqs[s];
  if (r->position > k.pos) {  // a round: the anchor and all but the last token it emitted are the sequence's
    k.tokens.push_back(k.anchor);
    k.tokens.insert(k.tokens.end(), r->tokens, r->tokens + r->n_tokens - 1);
    if (k.tokens.size() != size_t(r->position)) g_kept.lost = true;
  }
  k.pos = r->position;
  k.anchor = r->tokens[r->n_tokens - 1];
  return rc;
}
int kept_rewind(flyx_seq* s, int32_t pos, int32_t anchor) {
  const int rc = g_cpu->rewind(s, pos, anchor);
  KeptSeq& k = g_kept.seqs[s];
  k.snap = -1;
  k.pos = rc == 1 ? pos : 0;
  k.tokens.resize(std::min(k.tokens.size(), size_t(k.pos)));
  k.anchor = anchor;
  return rc;
}
int kept_restore(flyx_seq* s, int32_t c, int32_t anchor) {
  const int rc = g_cpu->restore(s, c, anchor);
  if (rc < 0) return rc;
  KeptSeq& k = g_kept.seqs[s];
  k.snap = -1;
  k.pos = rc;
  k.tokens = k.slot_tokens[c];
  k.anchor = anchor;
  return rc;
}
int kept_snapshot_load(flyx_seq* s, const flyx_host_pieces* src, uint64_t bytes, int32_t anchor) {
  const int rc = g_cpu->snapshot_load(s, src, bytes, anchor);
  if (rc < 0) return rc;
  KeptSeq& k = g_kept.seqs[s];
  k.snap = -1;
  k.pos = rc;
  k.tokens.assign(size_t(rc), -1);  // not known, unless one the test loads (the engine's own loads: never needed)
  if (size_t(rc) <= g_kept.loads.size()) std::copy_n(g_kept.loads.begin(), rc, k.tokens.begin());
  k.anchor = anchor;
  return rc;
}
int kept_checkpoint(flyx_seq* s, int32_t c) {
  KeptSeq& k = g_kept.seqs[s];
  const int32_t at = k.snap, end = k.pos;
  if (at < 0 || at >= end) {
    const int rc = g_cpu->checkpoint(s, c);
    if (rc >= 0) k.slot_tokens[c].assign(k.tokens.begin(), k.tokens.begin() + std::min(k.tokens.size(), size_t(rc)));
    return rc;
  }
  if (k.tokens.size() != size_t(end) || std::count(k.tokens.begin(), k.tokens.end(), -1)) {
    g_kept.lost = true;
    return -1;
  }
  const std::vector<int32_t> all = k.tokens;
  ++g_kept.kept_inside;
  if (g_cpu->rewind(s, 0, all[0]) != 1 || (at > 0 && g_cpu->prefill(g_kept.plan, s, all.data(), at, nullptr) != 0))
    return -1;
  const int rc = g_cpu->checkpoint(s, c);
  if (rc != at || g_cpu->prefill(g_kept.plan, s, all.data() + at, end - at, nullptr) != 0 ||
      g_cpu->rewind(s, end, k.anchor) != 1)
    return -1;
  k.slot_tokens[c].assign(all.begin(), all.begin() + at);
  return rc;
}

// An aligned backend keeps a prompt's checkpoint at the multiple of its alignment its last pass crossed (a prompt of
// 265 tokens in one pass: 256).  The same prompt again, past the rollback window, would restart the 9 rows after it as
// a pass of a round's rows (numerics.md: K), not the bits its first prefill gave them in the longer pass (Qwen4-35B
// on CUDA: a sampled list and a long greedy reply that differed from the first request's).  It is recomputed from the
// start instead, from this session's checkpoint and from a snapshot another session parked alike; a prompt that
// continues more than a round's rows past it resumes there.
void test_kept_inside_pass_restart(const char* model, const flyx_backend_api* cpu) {
  g_cpu = cpu;
  g_kept = {};
  auto delegated = *cpu;
  delegated.seq_new = kept_seq_new;
  delegated.seq_new_in = cpu->seq_new_in ? kept_seq_new_in : nullptr;
  delegated.seq_free = kept_seq_free;
  delegated.snapshot_load = kept_snapshot_load;
  delegated.prefill_align = kept_align;
  delegated.prefill_snapshot = kept_prefill_snapshot;
  delegated.prefill = kept_prefill;
  delegated.prefill_ex = kept_prefill_ex;
  delegated.launch = kept_launch;
  delegated.launch_batch = nullptr;
  delegated.read = kept_read;
  delegated.rewind = kept_rewind;
  delegated.restore = kept_restore;
  delegated.checkpoint = kept_checkpoint;
  delegated.replay_head = nullptr;  // the prompt-end state is not at the prompt's end
  flyx_test_delegate(&delegated);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 1024;
  eo.prefill_chunk = 512;
  eo.speculative = false;
  eo.lookup = false;
  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    check(false, "load engine for a state kept inside a pass: " + err);
    return;
  }
  check(engine.prefill_align() == kKeptAlign && engine.prefill_chunk() == 512,
        "kept inside a pass: alignment " + std::to_string(engine.prefill_align()) + ", passes of " +
            std::to_string(engine.prefill_chunk()));
  const auto seed = engine.tokenizer().encode("The quick brown fox jumps over the lazy dog.");
  const int n = 265, kept = n / kKeptAlign * kKeptAlign;  // 9 rows past the kept state
  std::vector<int32_t> prompt, longer;
  for (int i = 0; i < n; ++i) prompt.push_back(seed[size_t(i) % seed.size()]);
  longer = prompt;
  for (int i = 0; i < 20; ++i) longer.push_back(seed[size_t(i * 7) % seed.size()]);
  auto run = [&](Session& sess, const std::vector<int32_t>& p, int max_new, GenerateResult* res) {
    GenerateRequest rq;
    rq.prompt = p;
    rq.max_new_tokens = max_new;
    rq.ignore_eos = true;
    std::vector<int32_t> toks;
    std::string gerr;
    const int rc = generate(sess, rq,
                            [&](std::string_view, const int32_t* t, int nt) {
                              toks.insert(toks.end(), t, t + nt);
                              return true;
                            },
                            res, &gerr);
    check(rc == 0, "kept inside a pass: generate: " + gerr);
    return toks;
  };
  auto said = [](const GenerateResult& r) {
    return "reused " + std::to_string(r.usage.reused_tokens) + ", prefill " + std::to_string(r.usage.prefill_ms) +
           " ms: " + r.reuse;
  };
  GenerateResult rf, rl, r1, r2, r3, r4, r5;
  std::vector<int32_t> want, want_longer;
  {
    Session fresh(&engine), fresh_longer(&engine);
    if (!fresh.init(&err) || !fresh_longer.init(&err)) {
      check(false, "session init: " + err);
      return;
    }
    want = run(fresh, prompt, 8, &rf);
    want_longer = run(fresh_longer, longer, 8, &rl);
  }
  Session s(&engine);
  if (!s.init(&err)) {
    check(false, "session init: " + err);
    return;
  }
  // A reply past the rollback window: the prompt's checkpoint is the state kept inside its one pass.
  g_kept.kept_inside = 0;
  run(s, prompt, 40, &r1);
  check(g_kept.kept_inside > 0 && !g_kept.lost,
        "kept inside a pass: the prompt's checkpoint is the state at " + std::to_string(kept) + " inside its pass (" +
            std::to_string(g_kept.kept_inside) + " such checkpoints)");
  const auto again = run(s, prompt, 8, &r2);
  check(again == want && n - r2.usage.reused_tokens > FLYX_MAX_ROWS,
        "the same prompt again does not restart the " + std::to_string(n - kept) +
            " rows past a state kept inside a longer pass as a round's pass (" + said(r2) + "; fresh: " + said(rf) +
            ")");
  const auto cont = run(s, longer, 8, &r3);
  check(cont == want_longer && r3.usage.reused_tokens == kept,
        "a prompt " + std::to_string(longer.size() - kept) + " rows past it resumes there (" + said(r3) + ")");
  // The same through a snapshot the session parks and another session loads.
  SnapshotStore store(64ull << 20);
  run(s, prompt, 40, &r1);
  std::string why;
  const int parked = s.save_to(store, &why);
  Session t(&engine), u(&engine);
  if (!t.init(&err) || !u.init(&err)) {
    check(false, "session init: " + err);
    return;
  }
  t.set_store(&store);
  u.set_store(&store);
  g_kept.loads.assign(prompt.begin(), prompt.begin() + kept);
  const auto loaded = run(t, prompt, 8, &r4);
  check(parked == kept && loaded == want && n - r4.usage.reused_tokens > FLYX_MAX_ROWS,
        "parked, the same prompt in another session is not restarted past it either (parked " +
            std::to_string(parked) + ": " + why + "; " + said(r4) + ")");
  const auto loaded_longer = run(u, longer, 8, &r5);
  check(loaded_longer == want_longer && r5.usage.reused_tokens == kept,
        "parked, a prompt more than a round's rows past it loads it (" + said(r5) + ")");
  check(!g_kept.lost, "kept inside a pass: every state the emulation computed again was known");
}

// What a conversation at rest costs to leave the device and come back (Session::round_trip), on one that copies to
// host memory at half the rate it copies back: what save_to copies of its checkpoints, the newest one's way back and
// the rows past it, without a store every row.
std::map<int, uint64_t> g_copied;  // the bytes snapshot_save took of each checkpoint

void test_round_trip(const char* model, const flyx_backend_api* cpu) {
  g_cpu = cpu;
  auto device = *cpu;
  device.name = "test_gpu";
  device.startup_measure_pcie = [](int32_t direction, int32_t, uint64_t, int32_t, flyx_startup_point_result* out) {
    *out = {};
    out->ok = 1;
    out->min_ms = direction == 1 ? 4.0 : 2.0;
    return 0;
  };
  device.snapshot_save = [](flyx_seq* s, int32_t slot, int32_t begin, const flyx_host_pieces* dst, uint64_t bytes) {
    g_copied[slot] = bytes;  // the whole of it, however many calls take its pieces
    return g_cpu->snapshot_save(s, slot, begin, dst, bytes);
  };
  flyx_test_delegate(&device);
#ifdef _WIN32  // no other load's rates, and none kept
  _putenv_s(env::kStrataProfileDir, "off");
#else
  setenv(env::kStrataProfileDir, "off", 1);
#endif
  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 1024;
  eo.speculative = false;
  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) return check(false, "round trip: load: " + err);
  const auto reply = [&](Session& session, int kept, bool marked = false) {
    GenerateRequest rq;
    rq.max_new_tokens = 8;
    rq.ignore_eos = true;
    for (int i = 0; i < 400; ++i) rq.prompt.push_back(5 + i % 90);
    if (kept > 0) rq.checkpoints = {kept};
    if (marked) rq.cache_prefixes = {kept};
    rq.keep_checkpoint = kept;
    GenerateResult res;
    const bool ran = (session.capacity() > 0 || session.init(&err)) &&
                     generate(session, rq, [](std::string_view, const int32_t*, int) { return true; }, &res, &err) == 0;
    check(ran, "round trip: a reply to 400 tokens: " + err);
    return ran;
  };
  const auto said = [](const std::optional<plan::StateRoundTrip>& way) {
    return way ? std::to_string(way->save_ms) + " + " + std::to_string(way->load_ms) + " + " +
                     std::to_string(way->recompute_ms)
               : std::string("no price");
  };
  // Gives the conversation up to `store`: the way out priced before is of the bytes copied, at half the rate of the way
  // back, which is the newest checkpoint's.  Returns how many checkpoints were copied.
  const auto given_up = [&](Session& session, SnapshotStore& store, const std::string& what) {
    const auto way = session.round_trip(store, 0.5);
    uint64_t newest = 0, copied = 0;
    size_t rows = 0;
    const auto checkpoints = session.checkpoints();
    for (const auto& [pos, kind] : checkpoints) rows = std::max(rows, size_t(pos));
    for (int slot = 0; slot < FLYX_CHECKPOINTS; ++slot) {
      uint64_t bytes = 0;
      if (cpu->snapshot_bytes(session.seq(), slot, 0, &bytes) == 0) newest = std::max(newest, bytes);
    }
    g_copied.clear();
    std::string why;
    const int longest = session.save_to(store, &why);
    store.settle();
    for (const auto& [slot, bytes] : g_copied) copied += bytes;
    check(way && longest == int(rows) && way->load_ms > 0.0 &&
              std::abs(way->save_ms * double(newest) - 2.0 * way->load_ms * double(copied)) <=
                  1e-9 * way->load_ms * double(newest) &&
              way->recompute_ms == double(session.tokens().size() - rows) * 0.5,
          "round trip: " + what + ": what is copied at each rate, the reply's rows again (" + said(way) + ", " +
              std::to_string(copied) + " bytes out, " + std::to_string(newest) + " back; " + why + ")");
    return int(g_copied.size());
  };
  {
    Session session(&engine);
    if (reply(session, -1)) {
      SnapshotStore store(64ull << 20, 4096), none(0);
      const double rows = double(session.tokens().size());
      const auto dropped = session.round_trip(none, 0.5);
      check(dropped && dropped->save_ms == 0.0 && dropped->load_ms == 0.0 && dropped->recompute_ms == rows * 0.5,
            "round trip: with a zero-budget store, every row again");
      check(!session.round_trip(store, 0.0), "round trip: no price where a prompt row has none");
      check(given_up(session, store, "one checkpoint") == 1, "round trip: one checkpoint copied");
    }
  }
  {
    Session session(&engine);
    SnapshotStore store(64ull << 20, 4096);
    if (reply(session, 300))
      check(given_up(session, store, "the question's and the prompt's end") == 2, "round trip: both copied whole");
  }
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / ("flyx-round-trip-" + std::to_string(os::process_id()));
  for (const bool lineage : {false, true}) {
    // Host memory that holds neither: they go to disk, the later one from the end of the earlier one, which the client
    // marked and the session's passes have put there already where it has the store.
    SnapshotStore store(4096, 4096);
    check(store.set_disk((dir / (lineage ? "live" : "parked")).string(), 64ull << 20, &err),
          "round trip: a disk: " + err);
    Session session(&engine);
    if (lineage && session.init(&err)) session.set_store(&store);
    if (!reply(session, 300, /*marked=*/true)) continue;
    const std::string how = lineage ? "on its disk lineage" : "to disk";
    check(given_up(session, store, how) == (lineage ? 1 : 2), "round trip: " + how + ": what is there is not copied");
    if (lineage) check(given_up(session, store, how + ", again") == 0, "round trip: nothing copied twice");
  }
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  flyx_test_delegate(nullptr);
}

// Two prepared decode layouts whose move pays at the first weighing, the reply's first output weighing 10: the reply
// decodes in the one it is in until that output is shown, then moves, once, and is timed anew from there.  Beside
// another generation it moves once that one has ended.  With a weight of 0, or where no output is ever shown, it moves
// at its decode home, before its second token.  Its tokens are the same whatever moves.
std::atomic<int> g_rounds_launched{0}, g_rounds_read{0};  // read counts the prompt pass's token too

void test_move_once_shown(const char* model, const flyx_backend_api* cpu) {
  g_cpu = cpu;
  auto counted = *cpu;
  counted.launch = [](flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
    ++g_rounds_launched;
    return g_cpu->launch(p, s, g);
  };
  counted.read = [](flyx_seq* s, flyx_round_result* r) {
    ++g_rounds_read;
    return g_cpu->read(s, r);
  };
  flyx_test_delegate(&counted);
  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 256;
  eo.speculative = false;
  eo.lookup = false;
  constexpr int kTokens = 12;
  // One reply after the layouts are prepared and `decoded` tokens were copied by lookup rounds, eight times as fast in
  // the layout decoding is not in.
  struct Reply {
    double weight = 10.0;
    int shown_at = 1;                      // the tokens given once the client is shown the first output
    double decoded = 1000.0;
    int refused_at = 0;                    // the client leaves at this token (0: never)
    int beside_from = 0, beside_until = 0;  // another generation is under way between these tokens (0: none)
    bool prefill_only = false;
  };
  struct Run {
    std::vector<int32_t> tokens;
    std::vector<int> layout;  // the layout decoding was in as each token was given
    int ended_in = -1;
    double since = 0.0, rounds = 0.0;  // the tokens and the rounds the next weighing goes by
    double ahead = 0.0;                // the tokens it takes a reply to decode
    int behind_shown = -1;               // the rounds in flight as the first output is shown
  };
  const auto run = [&](const Reply& asked) {
    Run out;
    Engine engine;
    std::string err;
    if (!engine.load(model, eo, &err)) return check(false, "move once shown: load: " + err), out;
    check(engine.unified_loop_available(), "move once shown: the unified loop places the rounds");
    auto& planner = const_cast<plan::UnifiedPlanner&>(engine.unified_planner());
    const plan::HardwareSpeeds speeds;
    plan::LayoutRounds rounds;
    rounds.plans.resize(1);
    rounds.lookup_widths = {7};
    rounds.speeds = &speeds;
    plan::PreparedLayout held, in_host;
    held.round = {.sessions = 1, .cls = plan::ReplyClass::drafted};
    in_host.round = {.sessions = 1, .cls = plan::ReplyClass::plain};
    held.prices.ms = held.together.ms = {1.0};
    in_host.prices.ms = in_host.together.ms = {2.0};
    held.prices.lookup_ms = held.together.lookup_ms = {8.0};
    in_host.prices.lookup_ms = in_host.together.lookup_ms = {1.0};
    held.move_ms = {0.0, 50.0};
    in_host.move_ms = {50.0, 0.0};
    planner.take_decode_layouts({held, in_host}, rounds, /*solve_ms=*/0.0);
    if (const double decoded = asked.decoded; decoded > 0.0) {
      const plan::DecodedMix copied{
          .tokens = decoded, .lookup_tokens = decoded, .lookup_rounds = {decoded / 8.0}};
      planner.round_read(copied, 0, true);
      planner.generation_decoded(int(decoded), int(decoded / 8.0));
    }
    Session session(&engine), other(&engine);
    if (!session.init(&err) || !other.init(&err)) return check(false, "move once shown: session: " + err), out;
    GenerateRequest rq;
    rq.prompt.assign(20, 7);
    rq.max_new_tokens = kTokens;
    rq.ignore_eos = true;
    rq.workload.first_output_weight = asked.weight;
    rq.shown = [&] { return int(out.tokens.size()) >= asked.shown_at; };
    rq.prefill_only = asked.prefill_only;
    GenerateRequest side = rq;
    side.shown = {};
    std::unique_ptr<Generation> beside;
    GenerateResult res;
    g_rounds_launched = g_rounds_read = 0;
    const int rc = generate(session, rq,
                            [&](std::string_view, const int32_t* t, int n) {
                              out.tokens.insert(out.tokens.end(), t, t + n);
                              out.layout.insert(out.layout.end(), size_t(n), planner.entered_layout());
                              const int given = int(out.tokens.size());
                              // The host's turn long, no read held back by a launch, whatever the CPU's load: two
                              // rounds in flight as the first output is shown.
                              planner.note_host_turn(100.0);
                              for (int k = 0; k < 50; ++k) planner.note_read_late(false, false, 0.0);
                              if (n > 0 && given == asked.shown_at)
                                out.behind_shown = g_rounds_launched - (g_rounds_read - 1);
                              if (n > 0 && given == asked.beside_from)
                                beside = std::make_unique<Generation>(&other, side, TextSink{});
                              if (n > 0 && given == asked.beside_until) beside.reset();
                              return n == 0 || given != asked.refused_at;
                            },
                            &res, &err);
    const int expected = asked.prefill_only ? 0 : asked.refused_at ? asked.refused_at : kTokens;
    check(rc == 0 && int(out.tokens.size()) == expected, "move once shown: generate: " + err);
    out.ended_in = planner.entered_layout();
    const plan::DecodeHomeChoice next =
        planner.weigh_decode_layouts({.budget = 1000, .request = [] { return plan::PlanRequest{}; },
                                      .rounds = [&] { return rounds; }, .prices_at = 0, .cache_layers = {}});
    out.since = whole_mix(next.weighing.mix).tokens;
    out.rounds = plan::round_count(whole_mix(next.weighing.mix));
    out.ahead = next.weighing.ahead;
    return out;
  };
  const auto in = [](const Run& r) {
    std::string s;
    for (const int l : r.layout) s += std::to_string(l);
    return s + ", then " + std::to_string(r.ended_in) + "; " + std::to_string(r.since) + " tokens since, " +
           std::to_string(r.ahead) + " ahead";
  };
  const auto moved_after = [](const Run& r, int given) {
    if (int(r.layout.size()) != kTokens || r.ended_in != 1) return false;
    for (int i = 0; i < kTokens; ++i)
      if (r.layout[size_t(i)] != (i < given ? 0 : 1)) return false;
    return true;
  };
  const Run stays = run({.decoded = 0.0}), whole = run({.weight = 0.0, .shown_at = 4}), first = run({}),
            fourth = run({.shown_at = 4}), last = run({.shown_at = kTokens}),
            left = run({.shown_at = 4, .refused_at = 5}),
            beside = run({.shown_at = 4, .beside_from = 2, .beside_until = 6}),
            prepared = run({.shown_at = 4, .prefill_only = true}),
            nearly = run({.decoded = 57.0, .prefill_only = true}), follows = run({.weight = 0.0, .decoded = 57.0});
  // The prompt gives the first token, rounds the others.
  check(stays.ended_in == 0 && stays.since == kTokens - 1.0,
        "move once shown: nothing measured, no move (" + in(stays) + ")");
  check(moved_after(whole, 1), "move once shown: at weight 0 at the decode home (" + in(whole) + ")");
  check(moved_after(first, 1), "move once shown: shown with its first token, moved after it (" + in(first) + ")");
  // The round already in flight behind the fourth is read in the layout it was launched in.
  const int given = int(std::count(fourth.layout.begin(), fourth.layout.end(), 0));
  check((given == 4 || given == 5) && moved_after(fourth, given),
        "move once shown: shown with its fourth token, moved after it (" + in(fourth) + ")");
  // What it decoded before the move is not weighed against the layout it moved to; its length is a whole reply's.
  check(fourth.since == double(kTokens - given) && fourth.rounds == fourth.since &&
            fourth.ahead == (1000.0 + kTokens) / 2.0,
        "move once shown: the tokens since the move are the layout's (" + in(fourth) + ")");
  check(last.ended_in == 0 && last.since == 999.0 + kTokens,
        "move once shown: a reply shown at its end moves nothing, and nothing measured is lost (" + in(last) + ")");
  // The round behind the shown one ends the reply: no move holds its end up.
  check(left.behind_shown == 1 && left.ended_in == 0 && left.since == 999.0 + 5.0,
        "move once shown: a reply that ends in the round behind the shown one moves nothing (" +
            std::to_string(left.behind_shown) + " in flight; " + in(left) + ")");
  const int with_other = int(std::count(beside.layout.begin(), beside.layout.end(), 0));
  check((with_other == 4 || with_other == 5) && moved_after(beside, with_other),
        "move once shown: shown beside another generation, moved all the same (" + in(beside) + ")");
  check(prepared.ended_in == 1,
        "move once shown: a prompt only prepared shows no output to wait for: moved at its home");
  check(nearly.ended_in == 0 && follows.ended_in == 1,
        "move once shown: 49.7 ms lost of a move of 50: no move for a prompt only prepared, which has no token ahead, "
        "but one for a reply (" + in(follows) + ")");
  check(!stays.tokens.empty() && whole.tokens == stays.tokens && first.tokens == stays.tokens &&
            fourth.tokens == stays.tokens && last.tokens == stays.tokens && beside.tokens == stays.tokens,
        "move once shown: the same tokens wherever it moves");
  flyx_test_delegate(nullptr);
}

// A trial of a layout that runs slower than the one left, entered at the home of a reply of 200 tokens: it ends within
// the reply, once 32 cold rounds and 32 more tell, whatever short reply runs beside it, or by the homes of a long one,
// which moves decoding under the first.  The reply's tokens are the same.
void test_trial_within_a_reply(const char* model, const flyx_backend_api* cpu) {
  flyx_test_delegate(cpu);
  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 400;
  eo.speculative = false;
  eo.lookup = false;
  constexpr int kTokens = 200;
  struct Run {
    std::vector<int32_t> tokens;
    std::vector<int> layout;  // the layout decoding was in as each token was given
    int ended_in = -1;
    int beside_after = 0;  // the tokens of the reply beside it given after the trial
    double since = 0.0;            // the tokens the next weighing goes by
  };
  // As this token is given (0: none) another reply of `beside` tokens runs whole.
  const auto run = [&](bool tried, int beside_at, int beside = 4) {
    Run out;
    Engine engine;
    std::string err;
    if (!engine.load(model, eo, &err)) return check(false, "trial: load: " + err), out;
    auto& planner = const_cast<plan::UnifiedPlanner&>(engine.unified_planner());
    const plan::HardwareSpeeds speeds;
    plan::LayoutRounds rounds;
    rounds.plans.resize(1);
    rounds.speeds = &speeds;
    plan::PreparedLayout entered, other;
    entered.round = {.sessions = 1, .cls = plan::ReplyClass::drafted};
    other.round = {.sessions = 1, .cls = plan::ReplyClass::plain};
    entered.prices.ms = entered.together.ms = {1.0};
    other.prices.ms = other.together.ms = {2.0};
    entered.move_ms = {0.0, 50.0};
    other.move_ms = {50.0, 0.0};
    planner.take_decode_layouts({entered, other}, rounds, /*solve_ms=*/0.0);
    // The cold rounds in the layout decoding is in, then 10 s of a microsecond each, which none here comes near: they
    // pay for a trial of the other at the reply's home.
    if (tried) {
      const plan::DecodedMix cold{.tokens = 1.0, .round_tokens = 1.0, .rounds = {1.0}};
      for (int n = 0; n < plan::kColdRounds; ++n) planner.round_read(cold, plan::kFirstTokens, true);
      planner.round_read({.tokens = 1e7, .round_tokens = 1e7, .ms = 1e4, .rounds = {1e7}}, plan::kFirstTokens, true);
    }
    Session session(&engine), second(&engine);
    if (!session.init(&err) || !second.init(&err)) return check(false, "trial: session: " + err), out;
    GenerateRequest rq;
    rq.prompt.assign(20, 7);
    rq.max_new_tokens = kTokens;
    rq.ignore_eos = true;
    GenerateRequest side = rq;
    side.max_new_tokens = beside;
    GenerateResult res, side_res;
    std::string side_err;
    int side_rc = 0;
    const auto count = [&](std::string_view, const int32_t*, int n) {
      if (planner.entered_layout() == 0) out.beside_after += n;
      return true;
    };
    const int rc = generate(session, rq,
                            [&](std::string_view, const int32_t* t, int n) {
                              out.tokens.insert(out.tokens.end(), t, t + n);
                              out.layout.insert(out.layout.end(), size_t(n), planner.entered_layout());
                              if (n > 0 && int(out.tokens.size()) == beside_at)
                                side_rc = generate(second, side, count, &side_res, &side_err);
                              return true;
                            },
                            &res, &err);
    check(rc == 0 && side_rc == 0 && int(out.tokens.size()) == kTokens,
          "trial: generate: " + err + side_err);
    out.ended_in = planner.entered_layout();
    out.since = whole_mix(planner
                              .weigh_decode_layouts({.budget = 0, .request = [] { return plan::PlanRequest{}; },
                                                     .rounds = [&] { return rounds; }, .prices_at = 0,
                                                     .cache_layers = {}})
                              .weighing.mix)
                    .tokens;
    return out;
  };
  const Run plain = run(false, 0), whole = run(true, 0), beside = run(true, 10), longer = run(true, 10, 100);
  const auto there = [](const Run& r) { return int(std::count(r.layout.begin(), r.layout.end(), 1)); };
  const auto once = [](const Run& r) {  // decoding went there once and came back
    int changes = 0;
    for (size_t i = 1; i < r.layout.size(); ++i) changes += r.layout[i] != r.layout[i - 1];
    return r.layout.size() == size_t(kTokens) && r.layout.front() == 0 && r.layout.back() == 0 && changes == 2;
  };
  check(there(plain) == 0 && plain.ended_in == 0, "trial: none paid, no move");
  // A round is in flight behind each of the two that tell.
  check(once(whole) && there(whole) >= 64 && there(whole) <= 68 && whole.ended_in == 0,
        "trial: over within the reply, " + std::to_string(there(whole)) + " of its 200 tokens in the slower layout");
  check(once(beside) && there(beside) >= 60 && there(beside) <= 72 && beside.ended_in == 0,
        "trial: a short reply beside it, whose rounds there count too, over all the same after " +
            std::to_string(there(beside)) + " tokens there");
  check(once(longer) && there(longer) == 9 && longer.beside_after > 0 && longer.beside_after < 60 &&
            longer.ended_in == 0,
        "trial: a long reply beside it, over at that one's homes, " + std::to_string(longer.beside_after) +
            " tokens before its end");
  // Both replies' tokens since: none the first read in the layout tried, though it was not the one to move.
  check(std::abs(longer.since - double(kTokens - 10 + longer.beside_after)) <= 1.0,
        "trial: what counts for the layout decoding is back in was decoded there (" + std::to_string(longer.since) +
            " tokens)");
  check(!plain.tokens.empty() && whole.tokens == plain.tokens && beside.tokens == plain.tokens &&
            longer.tokens == plain.tokens,
        "trial: the same tokens wherever they are decoded");
  flyx_test_delegate(nullptr);
}

// The rounds launched, in order, as the backend sees them.
struct RoundLaunched {
  bool behind = false;  // another in flight
  bool lookup = false;  // its drafts given
  const flyx_plan* plan = nullptr;
};
std::vector<RoundLaunched> g_launches;
int g_unread = 0;     // the rounds launched and not read
int g_launch_ms = 0;  // what a launch takes beyond the round it runs

flyx_backend_api launches_recorded(const flyx_backend_api* cpu) {
  g_cpu = cpu;
  auto recorded = *cpu;
  recorded.launch = [](flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
    g_launches.push_back({.behind = g_unread > 0, .lookup = g && g->n_drafts > 0, .plan = p});
    ++g_unread;
    if (g_launch_ms > 0) os::sleep_ms(g_launch_ms);
    return g_cpu->launch(p, s, g);
  };
  recorded.read = [](flyx_seq* s, flyx_round_result* r) {
    if (g_unread > 0) --g_unread;  // the prompt pass's token is no round's
    return g_cpu->read(s, r);
  };
  return recorded;
}

int count_behind() {
  return int(std::count_if(g_launches.begin(), g_launches.end(), [](const RoundLaunched& r) { return r.behind; }));
}

std::string launches_text() {
  std::string s;
  for (const RoundLaunched& r : g_launches) s += r.behind ? (r.lookup ? 'L' : 'B') : (r.lookup ? 'l' : 'a');
  return s;  // a: alone, B: behind another; l, L: the same of a lookup round
}

// The reply of `max_new` tokens to `prompt` on a session of its own, its launches in g_launches.
struct RecordedReply {
  double weight = 0.0;
  int shown_at = 1;                   // the tokens given once the client is shown the first output
  GrammarMatcher* masked = nullptr;   // every round masked by it
  const std::vector<double>* round_ms = nullptr;   // the rounds' costs, whatever they take (null: the engine's)
  const std::vector<double>* lookup_ms = nullptr;  // the lookup rounds' (null: the engine's)
  SharedTokens* seen = nullptr;                    // what earlier replies' drafts showed (null: the engine's)
};
// The session's rounds chosen by the costs and the acceptance asked for.
void configure_rounds(Session& s, Engine& engine, const RecordedReply& asked) {
  if (!asked.round_ms && !asked.lookup_ms && !asked.seen) return;
  std::vector<int> chains(size_t(std::max(engine.model().drafters(), 0)));
  for (size_t d = 0; d < chains.size(); ++d) chains[d] = engine.model().block_drafts(int(d));
  s.rounds().configure(&engine.widths(), &engine.round_drafters(), asked.round_ms ? asked.round_ms : &engine.round_ms(),
                       &engine.lookup_widths(), &engine.round_trunks(),
                       asked.lookup_ms ? asked.lookup_ms : &engine.lookup_ms(), &engine.adaptive_checkpoints(),
                       asked.seen ? asked.seen : engine.round_tokens(), asked.round_ms ? nullptr : engine.round_costs(),
                       asked.lookup_ms ? nullptr : engine.lookup_costs(), &chains);
}
std::vector<int32_t> recorded_reply(Engine& engine, const std::vector<int32_t>& prompt, int max_new,
                                    const RecordedReply& asked, GenerateResult* res) {
  std::vector<int32_t> out;
  std::string err;
  Session s(&engine);
  if (!s.init(&err)) return check(false, "rounds in flight: session: " + err), out;
  configure_rounds(s, engine, asked);
  GenerateRequest rq;
  rq.prompt = prompt;
  rq.max_new_tokens = max_new;
  rq.ignore_eos = true;
  rq.workload.first_output_weight = asked.weight;
  rq.shown = [&] { return int(out.size()) >= asked.shown_at; };
  rq.grammar = asked.masked;
  rq.grammar_reference = asked.masked != nullptr;
  g_launches.clear();
  g_unread = 0;
  const int rc = generate(s, rq,
                          [&](std::string_view, const int32_t* t, int n) {
                            out.insert(out.end(), t, t + n);
                            return true;
                          },
                          res, &err);
  if (rc != 0 || int(out.size()) != max_new) check(false, "rounds in flight: generate: " + err);
  if (res->rounds_behind != count_behind())
    check(false, "rounds in flight: the rounds launched behind another counted: " + std::to_string(res->rounds_behind) +
                     " of " + launches_text());
  return out;
}

EngineOptions recorded_options(bool speculative, bool lookup) {
  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 256;
  eo.speculative = speculative;
  eo.lookup = lookup;
  if (speculative) eo.drafter = "mtp";
  return eo;
}

// The CPU backend as one that runs adaptive rounds: each as the fixed round of its whole block, every other one as the
// round of a stop that verifies none of it, plain decoding's.
struct StopsEveryOther {
  std::set<const flyx_plan*> adaptive;
  flyx_plan* plain = nullptr;
  int launched = 0;
} g_stops;

flyx_backend_api stops_every_other(const flyx_backend_api* cpu) {
  g_cpu = cpu;
  g_stops = {};
  auto stops = *cpu;
  stops.lower = [](flyx_bmodel* m, const flyx_program* program, flyx_plan** out) {
    flyx_program fixed = *program;
    fixed.n_checkpoints = 0;
    fixed.checkpoints = nullptr;
    fixed.stop_mode = FLYX_STOP_NONE;
    const int rc = g_cpu->lower(m, &fixed, out);
    if (rc == 0 && program->n_checkpoints > 0) g_stops.adaptive.insert(*out);
    return rc;
  };
  stops.seq_stops_on_device = [](const flyx_seq*, const flyx_plan* p) { return int(g_stops.adaptive.count(p)); };
  stops.launch = [](flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
    if (!g_stops.adaptive.count(p)) return g_cpu->launch(p, s, g);
    flyx_gen_params fixed = *g;
    fixed.stop_policy = nullptr;
    return g_cpu->launch(++g_stops.launched % 2 ? g_stops.plain : p, s, &fixed);
  };
  return stops;
}

// `model`: a sparse MoE, beside whose block drafter `drafter` the engine lowers adaptive rounds.
void test_stopped_rounds_told(const char* model, const char* drafter, const flyx_backend_api* cpu) {
  const flyx_backend_api stops = stops_every_other(cpu);
  flyx_test_delegate(&stops);
  constexpr int kTokens = 40;
  const auto reply = [&](bool drafts) {
    std::vector<int32_t> out;
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 256;
    eo.speculative = drafts;
    if (drafts) eo.drafter = "dflash2", eo.drafter_files = {drafter};
    eo.lookup = false;
    eo.lookup_given = true;
    Engine engine;
    std::string err;
    if (!engine.load(model, eo, &err)) return check(false, "stopped rounds: load: " + err), out;
    const std::vector<int>& widths = engine.widths();
    const std::vector<int>& drafters = engine.round_drafters();
    // Drafted rounds cost next to nothing, the narrowest chain the least: the chooser prefers it, not the block's plan.
    std::vector<double> round_ms;
    size_t block = 0, preferred = 0;
    int widest = 0;
    for (const std::vector<int>& checkpoints : engine.adaptive_checkpoints())
      if (!checkpoints.empty()) widest = checkpoints.back();
    for (size_t i = 0; i < widths.size(); ++i) {
      round_ms.push_back(drafters[i] < 0 ? 1e4 : double(widths[i]));
      if (drafters[i] < 0) g_stops.plain = engine.round_plan(i);
      if (drafters[i] < 0 || engine.round_trees()[i]) continue;
      if (widths[i] == widest) block = i;
      if (preferred == 0 || widths[i] < widths[preferred]) preferred = i;
    }
    check(!drafts || (g_stops.adaptive.size() == 1 && block > 0 && preferred > 0 && block != preferred),
          "stopped rounds: an adaptive plan whose block is not the narrowest chain");
    Session session(&engine);
    if (!session.init(&err)) return check(false, "stopped rounds: session: " + err), out;
    configure_rounds(session, engine, {.round_ms = &round_ms});
    GenerateRequest rq;
    rq.prompt.assign(20, 7);
    rq.max_new_tokens = kTokens;
    rq.ignore_eos = true;
    int stopped = 0, verified = 0, chosen = 0;
    rq.on_round_detail = [&](const GenerateRequest::RoundDetail& d) {
      ++(d.drafted == 0 ? stopped : verified);
      chosen += d.round == int(preferred);
    };
    GenerateResult res;
    const int rc = generate(session, rq,
                            [&](std::string_view, const int32_t* t, int n) {
                              out.insert(out.end(), t, t + n);
                              return true;
                            },
                            &res, &err);
    check(rc == 0 && int(out.size()) == kTokens, "stopped rounds: generate: " + err);
    if (!drafts) return out;
    const plan::DecodedMix told = whole_mix(
        const_cast<plan::UnifiedPlanner&>(engine.unified_planner())
            .weigh_decode_layouts({.budget = 0, .request = [] { return plan::PlanRequest{}; },
                                   .rounds = [] { return plan::LayoutRounds{}; }, .prices_at = 0, .cache_layers = {}})
            .weighing.mix);
    std::vector<double> none_verified(block + 1, 0.0), all_verified(block + 1, 0.0);
    none_verified[block] = stopped;
    all_verified[block] = verified;
    check(stopped >= 3 && verified >= 2 && chosen >= 3 && told.stopped == none_verified && told.rounds == all_verified,
          "stopped rounds: " + std::to_string(stopped) + " that verified nothing told apart by their block's plan, " +
              std::to_string(verified) + " that verified it by it, none at the plan preferred " +
              std::to_string(chosen) + " times");
    // The counts by plan the reply reports name the plan chosen.
    check(res.round_choices.size() > preferred && res.round_choices[preferred] == stopped,
          "stopped rounds: reported by the plan preferred");
    return out;
  };
  const std::vector<int32_t> plain = reply(false), drafted = reply(true);
  check(!plain.empty() && drafted == plain, "stopped rounds: plain decoding's tokens");
  flyx_test_delegate(nullptr);
}

// The second launch captures a graph. Only the tail of its work may remain when the call returns.
void test_capture_timing(const char* model, const flyx_backend_api* cpu) {
  auto recorded = launches_recorded(cpu);
  recorded.graph_capture_attempts = [](const flyx_seq*) -> uint64_t { return g_launches.size() >= 2; };
  flyx_test_delegate(&recorded);
  {
    Engine engine;
    std::string err;
    if (!engine.load(model, recorded_options(false, false), &err))
      return check(false, "capture timing: load: " + err);
    auto* costs = engine.round_costs();
    costs->reset({4.0}, 0);
    const std::vector<int32_t> prompt(20, 7);
    GenerateResult res;
    recorded_reply(engine, prompt, 3, {}, &res);
    check(launches_text() == "aa" && costs->learns() && !costs->learned(0),
          "the time left after capture does not teach the round's cost");
    engine.unified_planner().note_host_turn(1.0);
    recorded_reply(engine, prompt, 3, {}, &res);
    check(launches_text() == "aB" && !costs->learned(0),
          "capture behind another round leaves neither with a cost reading");
    recorded_reply(engine, prompt, 4, {}, &res);
    check(costs->learned(0), "the next ordinary launch teaches its cost");
  }
  flyx_test_delegate(nullptr);
}

// Plain rounds: a fresh engine has timed no turn of the host's, so its first two go one at a time; from there each
// goes out behind another at weight 0.  At a weight above it, with a launch known to hold the read ahead back a round,
// none does while the round in flight may well bring the first output; where a reply has long shown nothing, that
// chance is small and rounds go out behind others again.
void test_rounds_behind(const char* model, const flyx_backend_api* cpu) {
  const flyx_backend_api recorded = launches_recorded(cpu);
  flyx_test_delegate(&recorded);
  constexpr int kTokens = 12;
  const std::vector<int32_t> prompt(20, 7);
  std::string err;
  std::vector<std::vector<int32_t>> replies;
  GenerateResult res;
  {
    Engine engine;
    if (!engine.load(model, recorded_options(false, false), &err))
      return check(false, "rounds in flight: load: " + err);
    replies.push_back(recorded_reply(engine, prompt, kTokens, {}, &res));
    check(launches_text() == "aa" + std::string(kTokens - 3, 'B'),
          "rounds in flight: a fresh engine's first two one at a time, then each behind another: " + launches_text());
  }
  const std::vector<double> round_ms = {1000.0};
  struct Asked {
    double weight, turn_ms;
    int shown_at;
    std::string launches, what;
  };
  for (const Asked& a : {Asked{10.0, 4.0, 4, "aaaa" + std::string(kTokens - 5, 'B'), "none before the first output"},
                         Asked{0.0, 4.0, 4, "a" + std::string(kTokens - 2, 'B'), "each behind another"},
                         // Behind a round that shows it once in g + 2 (g tokens given): from the third token on.
                         Asked{10.0, 400.0, kTokens + 1, "aa" + std::string(kTokens - 3, 'B'),
                               "a first output long in coming, behind others again"}}) {
    Engine engine;
    if (!engine.load(model, recorded_options(false, false), &err))
      return check(false, "rounds in flight: load: " + err);
    const plan::UnifiedPlanner& planner = engine.unified_planner();
    if (a.shown_at < kTokens) planner.note_first_shown(a.shown_at);
    planner.note_host_turn(a.turn_ms);
    planner.note_read_late(/*decode_ring=*/false, /*drafter_runs=*/false, 1.0);
    replies.push_back(recorded_reply(engine, prompt, kTokens,
                                     {.weight = a.weight, .shown_at = a.shown_at, .round_ms = &round_ms}, &res));
    check(launches_text() == a.launches,
          "rounds in flight: weight " + std::to_string(a.weight) + ", " + a.what + ": " + launches_text());
  }
  for (const auto& reply : replies) check(reply == replies[0], "rounds in flight: the same tokens however many");
  flyx_test_delegate(nullptr);
}

// Text the model goes on copying, on an engine whose copies have broken off at once so far: lookup rounds cost next to
// nothing, so each is taken, and none is expected at the read after it, so another round goes out behind it: of a price
// beside which what its launch holds a read back is nothing.  The tokens are plain decoding's with and without a
// drafter, whatever the first output weighs.
void test_rounds_behind_lookup(const char* model, const flyx_backend_api* cpu) {
  const flyx_backend_api recorded = launches_recorded(cpu);
  flyx_test_delegate(&recorded);
  constexpr int kCopied = 24, kLongest = 24;
  std::string err;
  Engine plain;
  if (!plain.load(model, recorded_options(false, false), &err))
    return check(false, "behind a lookup round: load: " + err);
  std::vector<int32_t> prompt;
  for (int k = 0; k < 6; ++k) {
    const auto ids = plain.tokenizer().encode("one two three four five six seven eight ");
    prompt.insert(prompt.end(), ids.begin(), ids.end());
  }
  GenerateResult res;
  // The model's own reply to the prompt repeats itself: with its first part in the prompt, the rest is copied.
  const std::vector<int32_t> reply = recorded_reply(plain, prompt, kCopied + kLongest, {}, &res);
  if (int(reply.size()) != kCopied + kLongest) return;
  prompt.insert(prompt.end(), reply.begin(), reply.begin() + kCopied);
  const std::vector<int32_t> own = recorded_reply(plain, prompt, kLongest, {}, &res);
  for (const bool drafter : {false, true}) {
    EngineOptions eo = recorded_options(true, true);
    if (!drafter) eo.drafter = "none";
    Engine engine;
    if (!engine.load(model, eo, &err)) return check(false, "behind a lookup round: load: " + err);
    const std::vector<double> round_ms(engine.widths().size(), 100.0);
    const std::vector<double> lookup_ms(engine.lookup_widths().size(), SpecController::kLeastMs);
    for (const double weight : {0.0, 10.0}) {
      int behind_lookup = 0, lookups = 0;
      bool same = true;
      for (int max_new = 8; max_new <= kLongest; ++max_new) {
        engine.unified_planner().note_host_turn(1e3);
        SharedTokens seen;
        seen.resize(engine.widths().size());
        seen.lookup_add(0.0, 0.0, 1.0, 16.0, 8 * 16.0);  // 16 drafts put to the test, missed at any copy's length
        for (const bool start : {false, true}) seen.lookup_entry_add(start, 0.0, 1.0, 100.0, 0.0);  // none due
        const RecordedReply asked{
            .weight = weight, .shown_at = 4, .round_ms = &round_ms, .lookup_ms = &lookup_ms, .seen = &seen};
        const std::vector<int32_t> got = recorded_reply(engine, prompt, max_new, asked, &res);
        same = same && std::equal(got.begin(), got.end(), own.begin());
        for (size_t k = 0; k < g_launches.size(); ++k) {
          lookups += g_launches[k].lookup;
          behind_lookup += k > 0 && g_launches[k].behind && g_launches[k - 1].lookup;
        }
      }
      const std::string what = std::string(drafter ? "MTP" : "no drafter") + ", weight " + std::to_string(weight);
      check(behind_lookup > 0, "behind a lookup round: " + what + ": " + std::to_string(behind_lookup) +
                                   " rounds behind one of " + std::to_string(lookups) + " lookup rounds");
      check(same, "behind a lookup round: " + what + ": plain decoding's tokens");
    }
  }
  flyx_test_delegate(nullptr);
}

// A launch that returns as its own round ends (the reference's) holds the read of the round ahead back a round, each
// time: measured so over a whole reply, in the cell of the layout and the drafter that ran and no other, though every
// read comes that late.  The next reply at a weight then launches nothing behind another before its first output.
// Beside another generation nothing is measured.
void test_read_held_back_measured(const char* model, const flyx_backend_api* cpu) {
  const flyx_backend_api recorded = launches_recorded(cpu);
  flyx_test_delegate(&recorded);
  g_launch_ms = 5;
  const std::vector<int32_t> prompt(20, 7);
  std::string err;
  GenerateResult res;
  for (const bool drafter : {false, true}) {
    EngineOptions eo = recorded_options(drafter, false);
    eo.adaptive = false;
    eo.adaptive_given = true;
    Engine engine;
    if (!engine.load(model, eo, &err)) {
      check(false, "a read held back: load: " + err);
      break;
    }
    const plan::UnifiedPlanner& planner = engine.unified_planner();
    std::vector<double> round_ms;  // the drafter's rounds alone, or plain decoding
    for (const int d : engine.round_drafters()) round_ms.push_back(d < 0 && drafter ? 1e3 : 6.0);
    {
      Session beside(&engine);
      if (!beside.init(&err)) check(false, "a read held back: session: " + err);
      GenerateRequest rq;
      rq.prompt = prompt;
      const Generation other(&beside, rq, nullptr);
      recorded_reply(engine, prompt, 12, {.shown_at = 4, .round_ms = &round_ms}, &res);
      const plan::InFlightTimes untimed = planner.in_flight_times(false, drafter);
      check(untimed.turn_ms == 0.0 && untimed.late_share == plan::kQueuedLateShare,
            "a read held back: neither it nor the host's turn measured beside another generation");
    }
    recorded_reply(engine, prompt, 80, {.shown_at = 4, .round_ms = &round_ms}, &res);
    std::string shares;
    bool others = true;
    for (const bool ring : {false, true})
      for (const bool drafts : {false, true}) {
        const double share = planner.in_flight_times(ring, drafts).late_share;
        shares += " " + std::to_string(share);
        if (!ring && drafts == drafter) continue;
        others = others && share == (ring ? plan::kRingLateShare : plan::kQueuedLateShare);
      }
    const double late = planner.in_flight_times(false, drafter).late_share;
    check(res.rounds_behind > 10 && late > 0.5 && others,
          std::string("a read held back, ") + (drafter ? "MTP" : "plain") + ": a round's time after " +
              std::to_string(res.rounds_behind) + " rounds behind another (" + shares + ")");
    if (drafter) continue;
    recorded_reply(engine, prompt, 12, {.weight = 10.0, .shown_at = 4, .round_ms = &round_ms}, &res);
    check(launches_text() == "aaaa" + std::string(7, 'B'),
          "a read held back: none behind another before the next reply's first output: " + launches_text());
  }
  g_launch_ms = 0;
  flyx_test_delegate(nullptr);
}

// The round launched while the first output waits (plan::first_output_round), as the reply asks for it: at a weight,
// the narrowest where the reply's last token shows it, and a wider one where it is tokens off, whatever the load's
// replies had given by then; at weight 0, once the output is shown, or where each round costs a host's turn beside which
// the wait is nothing, the fastest a token.  A new drafter's rounds, a millisecond apart in all.
void test_round_before_first_output(const char* model, const flyx_backend_api* cpu) {
  const flyx_backend_api recorded = launches_recorded(cpu);
  flyx_test_delegate(&recorded);
  const std::vector<int32_t> prompt(20, 7);
  std::string err;
  GenerateResult res;
  for (const int awaited : {1, 8}) {  // after the prompt's own token
    EngineOptions eo = recorded_options(true, false);
    eo.adaptive = false;
    eo.adaptive_given = true;
    Engine engine;
    if (!engine.load(model, eo, &err)) {
      check(false, "before the first output: load: " + err);
      break;
    }
    const int shown_at = 1 + awaited;
    // (The load's mean, whatever the replies below add to it.)
    for (int k = 0; k < 1000; ++k) engine.unified_planner().note_first_shown(awaited > 1 ? shown_at : 1);
    std::vector<double> round_ms;
    int narrowest = FLYX_MAX_ROWS;
    for (size_t i = 0; i < engine.widths().size(); ++i) {
      const int w = engine.widths()[i];
      round_ms.push_back(w > 0 ? 11.0 + 0.1 * w : 10.0);
      if (w > 0) narrowest = std::min(narrowest, w);
    }
    // The drafts of the reply's first round, and of the round its session would give the scheduler.  shown_at: the
    // tokens given by then; turn_ms: the host's, a lone reply's timed by the planner, then the scheduler's alone.
    const auto first = [&](double weight, int shown_at, int max_new, double turn_ms = 0.0) {
      const auto lone_turn = [&](double ms) {
        for (int k = 0; k < 400; ++k) engine.unified_planner().note_host_turn(ms);
      };
      if (turn_ms > 0.0) lone_turn(turn_ms);
      SharedTokens seen;
      seen.resize(engine.widths().size());
      const RecordedReply asked{.weight = weight, .shown_at = shown_at, .round_ms = &round_ms, .seen = &seen};
      recorded_reply(engine, prompt, max_new, asked, &res);
      int width = -1;
      for (size_t i = 0; i < engine.widths().size(); ++i)
        if (!g_launches.empty() && engine.round_plan(i) == g_launches[0].plan) width = engine.widths()[i];

      Session s(&engine);
      if (!s.init(&err)) check(false, "before the first output: session: " + err);
      configure_rounds(s, engine, asked);
      GenerateRequest rq;
      rq.prompt = prompt;
      rq.max_new_tokens = max_new;
      rq.ignore_eos = true;
      rq.workload.first_output_weight = weight;
      int given = 0;
      rq.shown = [&] { return given >= shown_at; };
      Generation g(&s, rq, [&](std::string_view, const int32_t*, int n) { return given += n, true; });
      g.set_batched(true);
      if (turn_ms > 0.0) lone_turn(0.0), g.set_in_step(turn_ms, 0.0);
      while (!g.done() && !g.in_rounds()) g.advance(true);
      std::vector<RoundCandidate> options;
      int offered = -1;
      if (g.round_candidates(&options))
        for (const RoundCandidate& c : options)
          if (c.preferred) offered = c.choice.width;
      check(offered == width, "before the first output: the scheduler is offered the round a lone reply launches (" +
                                  std::to_string(offered) + ", " + std::to_string(width) + ")");
      return width;
    };
    const int fastest = first(0.0, shown_at, 24), waiting = first(100.0, shown_at, 24), shown = first(100.0, 1, 24);
    const std::string widths = std::to_string(fastest) + ", " + std::to_string(waiting) + ", " + std::to_string(shown);
    check(fastest > narrowest && shown == fastest && waiting > narrowest,
          "before the first output, " + std::to_string(awaited) + " awaited: drafts at weight 0, 100 and once shown: " +
              widths);
    const int last = first(100.0, shown_at, 2);
    check(last == narrowest, "before the first output: the reply's last token shows it, whatever is awaited (" +
                                 std::to_string(last) + ")");
    const int turned = first(100.0, shown_at, 2, 1e5);
    check(turned == fastest, "before the first output: a host's turn that outweighs the wait: the fastest round (" +
                                 std::to_string(turned) + ")");
  }
  flyx_test_delegate(nullptr);
}

// Two sessions whose rounds go out in step (weigh_in_step), no first output ever shown and every launch known to hold
// the read ahead back a round of 1000 ms: with g tokens given, the round ahead of a reply of weight 10 shows its output
// once in g + 2, at ten times that round, and a round behind it gains it the host's turn of 50 ms otherwise, and what
// the other's time weighs of it always.  Its own time is not among the others', and a scheduler that has timed no turn
// yet, but only slept, hides none.
void test_sessions_in_step(const char* model, const flyx_backend_api* cpu) {
  // The reference's rounds are over as they are launched: here one is seen running at the first look after its launch.
  static std::map<flyx_seq*, bool> running;
  g_cpu = cpu;
  auto looked = *cpu;
  looked.launch_batch = [](flyx_plan* const* p, flyx_seq* const* s, const flyx_gen_params* const* g, int32_t n) {
    for (int32_t i = 0; i < n; ++i) running[s[i]] = true;
    return g_cpu->launch_batch(p, s, g, n);
  };
  looked.ready = [](flyx_seq* s) { return std::exchange(running[s], false) ? 0 : 1; };
  flyx_test_delegate(&looked);
  std::string err;
  Engine engine;
  if (!engine.load(model, recorded_options(false, false), &err)) return check(false, "in step: load: " + err);
  engine.unified_planner().note_read_late(false, false, 1.0);
  std::vector<int32_t> replies[2];
  const std::vector<double> round_ms = {1000.0};
  const auto behind = [&](double weight_a, double weight_b, const plan::HostTurn& turn) {
    Session sa(&engine), sb(&engine);
    if (!sa.init(&err) || !sb.init(&err)) check(false, "in step: session: " + err);
    for (Session* s : {&sa, &sb}) configure_rounds(*s, engine, {.round_ms = &round_ms});
    GenerateRequest a;
    a.prompt = std::vector<int32_t>(20, 7);
    a.max_new_tokens = 12;
    a.ignore_eos = true;
    a.shown = [] { return false; };
    GenerateRequest b = a;
    a.workload.first_output_weight = weight_a;
    b.workload.first_output_weight = weight_b;
    std::vector<int32_t> given[2];
    const auto into = [&given](int k) {
      return [&given, k](std::string_view, const int32_t* t, int n) {
        given[k].insert(given[k].end(), t, t + n);
        return true;
      };
    };
    Generation ga(&sa, a, into(0)), gb(&sb, b, into(1));
    test::run_batched_pair(engine, ga, gb, nullptr, turn);
    for (int k = 0; k < 2; ++k) {
      if (replies[k].empty()) replies[k] = given[k];
      check(given[k] == replies[k] && given[k].size() == 12, "in step: the same tokens however many in flight");
    }
    return std::pair(ga.result().rounds_behind, gb.result().rounds_behind);
  };
  const auto text = [](const std::pair<int, int>& n) {
    return std::to_string(n.first) + " and " + std::to_string(n.second) + " rounds behind another";
  };
  const auto both = behind(10.0, 10.0, test::host_turn(50.0)), one = behind(10.0, 0.0, test::host_turn(50.0));
  check(both.first > 0 && both.second > 0, "in step: two replies that wait, each for the other: " + text(both));
  check(one.first == 0 && one.second > 0, "in step: one that waits beside one of weight 0: " + text(one));
  plan::HostTurn slept;
  slept.slept(0.1);
  const auto none = behind(0.0, 0.0, slept);
  check(none.first == 0 && none.second == 0, "in step: no turn timed yet, only a sleep: " + text(none));
  flyx_test_delegate(nullptr);
}

// Every reply that begins tells the planner once what its first output weighs, whoever runs it (no scheduler here); a
// prompt only prepared or scored has none to weigh.
void test_weight_measured(const char* model, const flyx_backend_api* cpu) {
  flyx_test_delegate(cpu);
  Engine engine;
  std::string err;
  if (!engine.load(model, recorded_options(false, false), &err)) return check(false, "weight measured: load: " + err);
  const auto run = [&](double weight, bool prefill_only, bool scored) {
    Session s(&engine);
    if (!s.init(&err)) check(false, "weight measured: session: " + err);
    GenerateRequest rq;
    rq.prompt.assign(20, 7);
    rq.max_new_tokens = 6;
    rq.ignore_eos = true;
    rq.workload.first_output_weight = weight;
    rq.prefill_only = prefill_only;
    if (scored) {
      rq.score = std::make_shared<ScoreSpec>();
      rq.score->continuations = {{3, 5}};
    }
    GenerateResult res;
    if (generate(s, rq, [](std::string_view, const int32_t*, int) { return true; }, &res, &err) != 0)
      check(false, "weight measured: generate: " + err);
    return engine.unified_planner().reply_estimates().first_output_weight;
  };
  check(run(4.0, false, false) == 4.0 && run(1.0, false, false) == 2.5, "weight measured: each reply's, once");
  check(run(4.0, true, false) == 2.5 && run(4.0, false, true) == 2.5,
        "weight measured: not a prompt's only prepared or scored");
  flyx_test_delegate(nullptr);
}

// A reply whose every round is masked (GenerateRequest::grammar_reference) keeps one round in flight, however long the
// host's turn: the mask of the next round is of the tokens this one gives.
void test_masked_rounds_one_at_a_time(const char* model, const flyx_backend_api* cpu) {
  const flyx_backend_api recorded = launches_recorded(cpu);
  flyx_test_delegate(&recorded);
  std::string err;
  const std::string tag = nlohmann::json{
      {"type", "structural_tag"},
      {"format", {{"type", "const_string"}, {"value", "one two three four five six seven eight nine ten"}}},
  }.dump();
  std::vector<std::vector<int32_t>> replies;
  for (const bool drafter : {false, true}) {
    Engine engine;
    if (!engine.load(model, recorded_options(drafter, false), &err)) return check(false, "masked rounds: load: " + err);
    engine.unified_planner().note_host_turn(1e3);
    const auto matcher = engine.grammar().matcher(tag, &err);
    if (!matcher) return check(false, "masked rounds: compile the grammar: " + err);
    GenerateResult res;
    replies.push_back(recorded_reply(engine, std::vector<int32_t>(20, 7), 8, {.masked = matcher.get()}, &res));
    check(res.usage.rounds > 0 && res.rounds_behind == 0, std::string("masked rounds: one in flight, ") +
                                                              (drafter ? "MTP: " : "plain: ") + launches_text());
  }
  check(replies[0] == replies[1], "masked rounds: MTP's give plain decoding's tokens");
  flyx_test_delegate(nullptr);
}

int g_count_launches = 0;
bool g_first_launch_masked = false;

int hook_count_launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  if (g_count_launches == 0) g_first_launch_masked = (g && g->mask != nullptr);
  ++g_count_launches;
  return g_cpu->launch(p, s, g);
}

void test_trailing_round_not_launched(const char* model, const flyx_backend_api* cpu) {
  g_cpu = cpu;
  g_count_launches = 0;
  g_first_launch_masked = false;
  auto delegated = *cpu;
  delegated.launch = hook_count_launch;
  flyx_test_delegate(&delegated);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 128;
  eo.speculative = false;
  eo.lookup = false;
  eo.adaptive = false;

  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    check(false, "load engine for trailing-round test: " + err);
    return;
  }
  Session s(&engine);
  if (!s.init(&err)) {
    check(false, "session init for trailing-round test: " + err);
    return;
  }
  const int max_new = 6;
  GenerateRequest rq;
  rq.prompt = engine.tokenizer().encode("The quick brown fox");
  rq.max_new_tokens = max_new;
  rq.ignore_eos = true;
  std::vector<int32_t> toks;
  GenerateResult res;
  g_count_launches = 0;
  const int rc = generate(s, rq,
                          [&](std::string_view, const int32_t* t, int nt) {
                            toks.insert(toks.end(), t, t + nt);
                            return true;
                          },
                          &res, &err);
  check(rc == 0, "trailing-round generate succeeded: " + err);
  check(static_cast<int>(toks.size()) == max_new,
        "trailing-round emitted exact max_new=" + std::to_string(max_new) + " (got " + std::to_string(toks.size()) +
            ")");
  check(g_count_launches == max_new - 1,
        "trailing-round skips wasted final launch (expected " + std::to_string(max_new - 1) + ", got " +
            std::to_string(g_count_launches) + ")");
}

void test_opening_single_token_grammar_mask(const char* model, const flyx_backend_api* cpu) {
  g_cpu = cpu;
  auto delegated = *cpu;
  delegated.launch = hook_count_launch;
  flyx_test_delegate(&delegated);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 128;
  eo.speculative = true;
  eo.drafter = "mtp";
  eo.width = 3;
  eo.lookup = false;
  eo.adaptive = false;

  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    check(false, "load engine for opening grammar mask test: " + err);
    return;
  }

  // Find a prompt and a const_string grammar where token 0 matches greedy[0] and the grammar allows
  // strictly one token after token 0, which differs from greedy[1].
  const int vocab = engine.model().desc().vocab;
  const size_t mask_words = size_t((vocab + 31) / 32);
  auto count_allowed = [&](GrammarMatcher& m, int32_t* only_id) {
    std::vector<uint32_t> bits(mask_words, 0);
    m.allowed(bits.data());
    int count = 0;
    int32_t last = -1;
    for (int32_t id = 0; id < vocab; ++id) {
      if (bits[size_t(id / 32)] & (1u << (id & 31))) {
        ++count;
        last = id;
      }
    }
    if (only_id) *only_id = last;
    return count;
  };

  std::vector<int32_t> prompt, greedy;
  std::string single_tag;
  int32_t forced_t1 = -1;
  {
    EngineOptions eo_plain = eo;
    eo_plain.speculative = false;
    Engine plain;
    if (!plain.load(model, eo_plain, &err)) {
      check(false, "load plain engine for opening grammar mask test: " + err);
      return;
    }
    for (int attempt = 0; attempt < 32 && single_tag.empty(); ++attempt) {
      prompt = engine.tokenizer().encode("hello " + std::to_string(attempt) + " world");
      greedy.clear();
      Session sp(&plain);
      if (!sp.init(&err)) {
        check(false, "plain session init: " + err);
        return;
      }
      GenerateRequest rq;
      rq.prompt = prompt;
      rq.max_new_tokens = 4;
      rq.ignore_eos = true;
      GenerateResult res;
      generate(sp, rq,
               [&](std::string_view, const int32_t* t, int nt) {
                 greedy.insert(greedy.end(), t, t + nt);
                 return true;
               },
               &res, &err);
      if (greedy.size() < 2) continue;
      const std::string t0_str = engine.tokenizer().decode({greedy[0]});
      if (t0_str.empty()) continue;
      for (const char* suffix : {"XYZ_UNIQUE_918273", "QWERTY_SENTINEL_42", "ALPHA_BETA_GAMMA_99"}) {
        try {
          const std::string cand = nlohmann::json{
              {"type", "structural_tag"},
              {"format", {{"type", "const_string"}, {"value", t0_str + suffix}}},
          }.dump();
          std::string gerr;
          auto m = engine.grammar().matcher(cand, &gerr);
          int32_t only = -1;
          if (m && m->accept(greedy[0]) && count_allowed(*m, &only) == 1 && only >= 0 && only != greedy[1]) {
            single_tag = cand;
            forced_t1 = only;
            break;
          }
        } catch (const std::exception&) {
        }
      }
    }
  }
  if (single_tag.empty()) {
    check(false, "could not construct single-allowed opening grammar");
    return;
  }

  // Case 1: Single-token opening grammar masks round 0 proactively (grammar_fixes == 0).
  {
    auto matcher = engine.grammar().matcher(single_tag, &err);
    if (!matcher) {
      check(false, "compile single-allowed grammar: " + err);
      return;
    }
    Session s(&engine);
    if (!s.init(&err)) {
      check(false, "session init: " + err);
      return;
    }
    std::vector<int32_t> oracle = prompt;
    oracle.insert(oracle.end(), greedy.begin(), greedy.end());
    engine.api()->set_oracle(s.seq(), oracle.data(), static_cast<int32_t>(oracle.size()));

    g_count_launches = 0;
    g_first_launch_masked = false;
    GenerateRequest rq;
    rq.prompt = prompt;
    rq.max_new_tokens = 2;
    rq.ignore_eos = true;
    rq.grammar = matcher.get();
    std::vector<int32_t> toks;
    GenerateResult res;
    const int rc = generate(s, rq,
                            [&](std::string_view, const int32_t* t, int nt) {
                              toks.insert(toks.end(), t, t + nt);
                              return true;
                            },
                            &res, &err);
    check(rc == 0, "opening single-token grammar generate succeeded: " + err);
    check(g_first_launch_masked, "opening round was masked proactively for single-allowed grammar");
    check(res.grammar_fixes == 0,
          "opening single-token grammar avoided opening rejection (grammar_fixes=" +
              std::to_string(res.grammar_fixes) + ")");
    check(toks.size() == 2 && toks[0] == greedy[0] && toks[1] == forced_t1,
          "opening single-token grammar emitted exact forced tokens");
  }

  // Case 2: Multi-token opening grammar leaves round 0 unmasked (normal speculative path).
  {
    const std::string multi_tag = nlohmann::json{
        {"type", "structural_tag"},
        {"format", {{"type", "regex"}, {"pattern", "[a-zA-Z0-9 ]+"}}},
    }.dump();
    auto matcher = engine.grammar().matcher(multi_tag, &err);
    if (!matcher) {
      check(false, "compile multi-allowed grammar: " + err);
      return;
    }
    Session s(&engine);
    if (!s.init(&err)) {
      check(false, "session init for multi-allowed grammar: " + err);
      return;
    }
    g_count_launches = 0;
    g_first_launch_masked = false;
    GenerateRequest rq;
    rq.prompt = prompt;
    rq.max_new_tokens = 3;
    rq.ignore_eos = true;
    rq.grammar = matcher.get();
    std::vector<int32_t> toks;
    GenerateResult res;
    const int rc = generate(s, rq,
                            [&](std::string_view, const int32_t* t, int nt) {
                              toks.insert(toks.end(), t, t + nt);
                              return true;
                            },
                            &res, &err);
    check(rc == 0, "multi-token opening grammar generate succeeded: " + err);
    check(!g_first_launch_masked, "multi-token opening grammar keeps round 0 unmasked");
  }
}

const flyx_backend_api* g_prefill_cpu = nullptr;
// The unified loop uses prefill_ex for text too. Delay each completion once so a
// non-blocking caller must resume the pending pass, never submit it twice.
std::vector<int> pending_rows;
bool pending_ready = false;
int pending_polls = 0;

int record_prefill(flyx_plan* p, flyx_seq* seq, const flyx_prefill_input* in, const flyx_gen_params* gp) {
  const int rc = g_prefill_cpu->prefill_ex(p, seq, in, gp);
  if (!rc) {
    pending_rows.push_back(in->n);
    pending_ready = true;
  }
  return rc;
}

int delayed_ready(flyx_seq* seq) {
  if (pending_ready) {
    pending_ready = false;
    ++pending_polls;
    return 0;
  }
  return g_prefill_cpu->ready(seq);
}

void test_unified_pass_completion(const char* model, const flyx_backend_api* cpu) {
  g_prefill_cpu = cpu;
  auto delegated = *cpu;
  delegated.prefill_ex = record_prefill;
  delegated.ready = delayed_ready;
  flyx_test_delegate(&delegated);
  struct Reset {
    ~Reset() {
      flyx_test_delegate(nullptr);
      g_prefill_cpu = nullptr;
    }
  } reset;
  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 256;
  eo.prefill_chunk = 32;
  eo.speculative = false;
  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) return check(false, "load for prefill completion: " + err);
  check(engine.unified_loop_available(), "pending passes use the unified loop");
  GenerateRequest rq;
  rq.prompt.assign(84, 7);
  rq.max_new_tokens = 4;
  rq.ignore_eos = true;
  std::vector<int32_t> reference;
  for (bool wait : {true, false}) {
    Session session(&engine);
    if (!session.init(&err)) return check(false, "init for prefill completion: " + err);
    pending_rows.clear();
    pending_ready = false;
    pending_polls = 0;
    std::vector<int32_t> ids;
    Generation gen(&session, rq, [&](std::string_view, const int32_t* t, int n) {
      if (n) ids.insert(ids.end(), t, t + n);
      return true;
    });
    int busy = 0;
    for (int steps = 0; !gen.done() && steps < 10000; ++steps)
      if (gen.advance(wait) == Generation::Progress::kBusy) ++busy;
    check(gen.done() && !gen.failed() && ids.size() == 4, "finish all passes: " + gen.error());
    check(pending_rows == std::vector<int>({32, 32, 20}), "each full pass and the tail launch exactly once");
    if (wait) reference = ids;
    else {
      check(busy > 0 && pending_polls > 0, "advance(false) yields while the backend is busy");
      check(ids == reference, "resuming a pending pass preserves generated tokens");
    }
  }
}

// The passes a prompt takes and where it is cut (Generation::next_prefill_pass):
// 1. a prompt without a cut takes the engine's own pass width: seq_limits is not called, and its max_rows caps nothing;
// 2. a prompt that crosses a cut on an aligned backend still submits whole passes, seq_limits governing only what
//    snapshot stays restorable (max_snap_lag).
std::vector<int32_t> g_pass_prefill_rows;
int g_pass_seq_limits_calls = 0;
int32_t g_pass_seq_max_rows = 8;
int32_t g_pass_seq_max_snap_lag = 1024;
int32_t g_checkpoint_floor = 0;
int32_t g_limit_prompt_end = 0;
int32_t g_pass_align = 1;

int32_t pass_prefill_align(flyx_bmodel*) { return g_pass_align; }

int pass_seq_limits(flyx_seq*, int32_t prompt_end, flyx_seq_limits* out) {
  ++g_pass_seq_limits_calls;
  g_limit_prompt_end = prompt_end;
  out->max_rows = g_pass_seq_max_rows;
  out->max_snap_lag = g_pass_seq_max_snap_lag;
  out->checkpoint_floor = g_checkpoint_floor;
  return 0;
}

int pass_prefill(flyx_plan* p, flyx_seq* s, const int32_t* toks, int32_t n, const flyx_gen_params* gp) {
  g_pass_prefill_rows.push_back(n);
  return g_prefill_cpu->prefill(p, s, toks, n, gp);
}
int pass_prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* gp) {
  g_pass_prefill_rows.push_back(in->n);
  return g_prefill_cpu->prefill_ex(p, s, in, gp);
}

void test_pass_prefill_and_loan_geometry(const char* model, const flyx_backend_api* cpu) {
  g_prefill_cpu = cpu;
  g_pass_prefill_rows.clear();
  g_pass_seq_limits_calls = 0;
  g_pass_seq_max_rows = 8;
  g_pass_seq_max_snap_lag = 1024;
  g_pass_align = 1;

  auto delegated = *cpu;
  delegated.seq_limits = pass_seq_limits;
  delegated.prefill = pass_prefill;
  delegated.prefill_ex = pass_prefill_ex;
  flyx_test_delegate(&delegated);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 128;
  eo.prefill_chunk = 32;
  eo.speculative = false;

  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    flyx_test_delegate(nullptr);
    check(false, "pass geometry load: " + err);
    return;
  }

  Session s(&engine);
  if (!s.init(&err)) {
    flyx_test_delegate(nullptr);
    check(false, "pass geometry session init: " + err);
    return;
  }

  // Reset counters after load/init so we observe only Generation::prefill.
  g_pass_prefill_rows.clear();
  g_pass_seq_limits_calls = 0;

  // Part 1: 40-token prompt with prefill_chunk=32 and seq_limits.max_rows=8: passes of more than a round's rows,
  // [23, 17] (plan::first_long_pass), never [8, 8, 8, 8, 8], and seq_limits asked once, when the prompt starts (the
  // widest pass its workspace takes on a bound decode layout), never on every pass.
  std::vector<int32_t> prompt(40, 1);
  GenerateRequest rq;
  rq.prompt = prompt;
  rq.max_new_tokens = 1;
  rq.ignore_eos = true;
  GenerateResult res;
  const int rc = generate(s, rq, [](std::string_view, const int32_t*, int) { return true; }, &res, &err);
  check(rc == 0, "a 40-token prompt generates cleanly (err=" + err + ")");
  check(g_pass_prefill_rows == std::vector<int32_t>({23, 17}),
        "a prompt without a cut submits [23, 17], never capped by seq_limits.max_rows=8");
  check(g_pass_seq_limits_calls == 1,
        "a prompt without a cut asks seq_limits once, when it starts, never on every pass");

  // Part 2: Cut inside pass with aligned backend (n=24, align=16, cut=16 ->
  // end/align*align == 16 == c): seq_limits governs only snapshot retention
  // (max_snap_lag), still submitting the full 24-row pass!
  g_pass_align = 16;
  delegated.prefill_align = pass_prefill_align;
  flyx_test_delegate(&delegated);
  Engine engine_al;
  if (engine_al.load(model, eo, &err)) {
    Session s_al(&engine_al);
    if (s_al.init(&err)) {
      g_pass_prefill_rows.clear();
      g_pass_seq_limits_calls = 0;
      GenerateRequest rq_cut;
      rq_cut.prompt = std::vector<int32_t>(24, 2);
      rq_cut.checkpoints = {16};
      rq_cut.max_new_tokens = 1;
      rq_cut.ignore_eos = true;
      GenerateResult res_cut;
      const int rc_cut =
          generate(s_al, rq_cut, [](std::string_view, const int32_t*, int) { return true; }, &res_cut, &err);
      check(rc_cut == 0, "an aligned cut prompt generates cleanly (err=" + err + ")");
      check(g_pass_prefill_rows == std::vector<int32_t>({24}),
            "an aligned cut crosses at 16 and submits the full 24-row pass despite seq_limits.max_rows=8");
      check(g_pass_seq_limits_calls == 1 && g_limit_prompt_end == 24,
            "checkpoint selection and splitting share the prompt's limits");

      // A saved checkpoint may outlive the raw state used to capture it. Test expiry separately from
      // the in-pass snapshot lag, including the exact boundary and independently saved prefixes.
      g_pass_seq_max_snap_lag = 0;
      rq_cut.prompt.resize(48, 2);
      rq_cut.prefix_reuse = false;
      auto passes = [&](int floor, int keep, int share) {
        g_checkpoint_floor = floor;
        g_pass_seq_limits_calls = 0;
        g_pass_prefill_rows.clear();
        rq_cut.keep_checkpoint = keep;
        rq_cut.share_system_prefix = share;
        GenerateResult result;
        const int rc = generate(s_al, rq_cut, [](std::string_view, const int32_t*, int) { return true; },
                                &result, &err);
        check(rc == 0 && g_limit_prompt_end == 48 && g_pass_seq_limits_calls == 1,
              "pending prompt end reaches seq_limits exactly once: " + err);
        return g_pass_prefill_rows;
      };
      const std::vector<int32_t> split = {16, 32};
      check(passes(0, -1, -1) == split, "a short capture horizon alone cannot discard a checkpoint");
      check(passes(16, -1, -1) == split, "the oldest restorable checkpoint remains eligible");
      check(passes(17, -1, -1) == std::vector<int32_t>({32, 16}), "an expiring local cut no longer ends a pass");
      check(passes(17, 16, -1) == split, "retain an explicit keep request");
      check(passes(17, -1, 19) == split, "retain the checkpoint before a shared prefix");
      g_checkpoint_floor = 0;
      g_pass_seq_max_snap_lag = 1024;
    } else {
      check(false, "aligned session init: " + err);
    }
  } else {
    check(false, "aligned engine load: " + err);
  }

  g_prefill_cpu = nullptr;
  flyx_test_delegate(nullptr);
}

// flyx_prefill_input::return_to_decode, as Generation::prefill submits each pass: only the prompt's last pass says the
// plan returns to decode after it (prefill_only's too, which does not sample), every earlier pass, a pass of a request
// cancelled or failed before its end, and the engine's own probes at load say not.
struct ReturnPass {
  int32_t rows = 0;
  int32_t return_to_decode = -1;  // -1: submitted through prefill(), which carries no flag
  bool sample = false;
};
const flyx_backend_api* g_rtd_cpu = nullptr;
std::vector<ReturnPass> g_rtd_passes;
int g_rtd_fail_at = -1;  // the pass (counted in g_rtd_passes) whose prefill_ex fails

int rtd_prefill(flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
  g_rtd_passes.push_back({n, -1, g != nullptr});
  return g_rtd_cpu->prefill(p, s, t, n, g);
}

int rtd_prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
  const int at = int(g_rtd_passes.size());
  g_rtd_passes.push_back({in->n, in->return_to_decode, g != nullptr});
  if (at == g_rtd_fail_at) return -1;
  return g_rtd_cpu->prefill_ex(p, s, in, g);
}

std::string rtd_trace() {
  std::string out;
  for (const auto& r : g_rtd_passes) {
    out += "[" + std::to_string(r.rows);
    out += r.return_to_decode < 0 ? " prefill" : " rtd=" + std::to_string(r.return_to_decode);
    out += r.sample ? " sample]" : "]";
  }
  return out;
}

// Every pass through prefill_ex, only the last one returning to decode.
bool rtd_last_only() {
  if (g_rtd_passes.empty()) return false;
  for (size_t i = 0; i < g_rtd_passes.size(); ++i)
    if (g_rtd_passes[i].return_to_decode != (i + 1 == g_rtd_passes.size() ? 1 : 0)) return false;
  return true;
}

bool rtd_none_return() {
  return std::none_of(g_rtd_passes.begin(), g_rtd_passes.end(),
                      [](const ReturnPass& r) { return r.return_to_decode == 1; });
}

void test_return_to_decode_last_pass_only(const char* model, const flyx_backend_api* cpu) {
  g_rtd_cpu = cpu;
  g_rtd_fail_at = -1;
  g_rtd_passes.clear();
  auto delegated = *cpu;
  delegated.prefill = rtd_prefill;
  delegated.prefill_ex = rtd_prefill_ex;
  flyx_test_delegate(&delegated);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 256;
  eo.prefill_chunk = 32;
  eo.speculative = false;

  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    flyx_test_delegate(nullptr);
    check(false, "return_to_decode: load engine: " + err);
    return;
  }
  check(rtd_none_return(), "return_to_decode: no probe or calibration pass at load returns to decode " + rtd_trace());
  check(engine.unified_loop_available(), "return_to_decode: the CPU engine runs the unified loop");

  auto prompt_of = [](int n, int salt) {
    std::vector<int32_t> p(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) p[size_t(i)] = 3 + (i * 7 + salt) % 50;
    return p;
  };
  auto run = [&](Session& s, GenerateRequest& rq, GenerateResult* res, std::vector<int32_t>* out) {
    g_rtd_passes.clear();
    std::string gen_err;
    const int rc = generate(s, rq,
                            [&](std::string_view, const int32_t* t, int nt) {
                              if (out) out->insert(out->end(), t, t + nt);
                              return true;
                            },
                            res, &gen_err);
    return rc;
  };

  // 1. A 100-token prompt in passes of 32 rows at most: one flag, on the last pass, which samples.
  {
    Session s(&engine);
    check(s.init(&err), "return_to_decode: session init: " + err);
    GenerateRequest rq;
    rq.prompt = prompt_of(100, 1);
    rq.max_new_tokens = 4;
    rq.ignore_eos = true;
    GenerateResult res;
    check(run(s, rq, &res, nullptr) == 0, "return_to_decode: 3+ pass prompt generates");
    check(g_rtd_passes.size() >= 3 && rtd_last_only(),
          "return_to_decode: only the last of 3+ passes returns to decode " + rtd_trace());
    check(!g_rtd_passes.empty() && g_rtd_passes.back().sample &&
              std::none_of(g_rtd_passes.begin(), g_rtd_passes.end() - 1, [](const ReturnPass& r) { return r.sample; }),
          "return_to_decode: only the last pass samples " + rtd_trace());
  }
  // 2. prefill_only: its last pass returns to decode (the end checkpoint reads the decode layout) without sampling.
  {
    Session s(&engine);
    check(s.init(&err), "return_to_decode: prefill_only session init: " + err);
    GenerateRequest rq;
    rq.prompt = prompt_of(100, 2);
    rq.prefill_only = true;
    GenerateResult res;
    check(run(s, rq, &res, nullptr) == 0, "return_to_decode: prefill_only prompt prepares");
    check(g_rtd_passes.size() >= 3 && rtd_last_only(),
          "return_to_decode: prefill_only's last pass alone returns to decode " + rtd_trace());
    check(std::none_of(g_rtd_passes.begin(), g_rtd_passes.end(), [](const ReturnPass& r) { return r.sample; }),
          "return_to_decode: prefill_only samples on no pass " + rtd_trace());
  }
  // 3. Cancelled after its first pass: the request ends before its last pass, and no pass returned to decode.
  {
    Session s(&engine);
    check(s.init(&err), "return_to_decode: cancel session init: " + err);
    std::atomic<bool> cancel{false};
    GenerateRequest rq;
    rq.prompt = prompt_of(100, 3);
    rq.max_new_tokens = 4;
    rq.ignore_eos = true;
    rq.cancel = &cancel;
    rq.on_prefill = [&](int done, int total) {
      if (done > 0 && done < total) cancel.store(true);
    };
    GenerateResult res;
    run(s, rq, &res, nullptr);
    check(res.usage.finish_reason == FLYX_FINISH_CANCEL && g_rtd_passes.size() == 1 && rtd_none_return(),
          "return_to_decode: a request cancelled between passes never returned to decode " + rtd_trace());
  }
  // 4. A failed second pass: nothing after it, and the next request's passes flag only its own last pass.
  {
    Session s(&engine);
    check(s.init(&err), "return_to_decode: failure session init: " + err);
    GenerateRequest rq;
    rq.prompt = prompt_of(100, 4);
    rq.max_new_tokens = 4;
    rq.ignore_eos = true;
    GenerateResult res;
    g_rtd_fail_at = 1;
    const int rc_failed = run(s, rq, &res, nullptr);
    g_rtd_fail_at = -1;
    check(rc_failed != 0, "return_to_decode: a failed pass fails the request");
    check(g_rtd_passes.size() == 2 && rtd_none_return(),
          "return_to_decode: no pass returned to decode before or at the failure " + rtd_trace());
    Session s2(&engine);
    check(s2.init(&err), "return_to_decode: session after failure init: " + err);
    GenerateRequest rq2;
    rq2.prompt = prompt_of(100, 5);
    rq2.max_new_tokens = 4;
    rq2.ignore_eos = true;
    GenerateResult res2;
    const int rc_after = run(s2, rq2, &res2, nullptr);
    check(rc_after == 0 && g_rtd_passes.size() >= 3 && rtd_last_only(),
          "return_to_decode: the request after a failure flags its last pass alone " + rtd_trace());
  }

  // 5. A load without resource plans solves and publishes nothing: the same passes, boundaries and tokens.
  {
    GenerateRequest rq;
    rq.prompt = prompt_of(150, 6);
    rq.checkpoints = {41, 90};
    rq.max_new_tokens = 4;
    rq.ignore_eos = true;
    auto passes = [&](Engine& e, std::vector<int32_t>* tokens) {
      Session s(&e);
      check(s.init(&err), "return_to_decode: session for a prompt with boundaries: " + err);
      GenerateResult res;
      check(run(s, rq, &res, tokens) == 0, "return_to_decode: a prompt with boundaries generates");
      return rtd_trace();
    };
    std::vector<int32_t> planned_tokens, fixed_tokens;
    const std::string planned = passes(engine, &planned_tokens);
    auto fixed = delegated;
    fixed.reserve_resources = nullptr;
    fixed.place_weights = nullptr;
    fixed.enter_prefill = nullptr;
    fixed.enter_decode = nullptr;
    flyx_test_delegate(&fixed);
    Engine plain;
    check(plain.load(model, eo, &err), "return_to_decode: load without resource plans: " + err);
    check(!plain.unified_loop_available(), "return_to_decode: a load without resource plans runs no unified loop");
    const std::string unplanned = passes(plain, &fixed_tokens);
    check(g_rtd_passes.size() >= 5 && rtd_last_only() && unplanned == planned && fixed_tokens == planned_tokens &&
              fixed_tokens.size() == 4,
          "return_to_decode: without resource plans the same passes and tokens (" + unplanned + ", planned " +
              planned + ")");
  }

  g_rtd_cpu = nullptr;
  flyx_test_delegate(nullptr);
}

// A prompt-end replay after another session's request: the replayed head runs on this session's own decode plan.
// golden_test's repeated_prompt_replay (an OWNER session, a fresh FLYX_PAGED_KV_OFF session's request, then the
// OWNER session's whole prompt again) read freed addresses on CUDA: the replay returned from admit() before the
// unified loop bound the session, so replay_head, the read and the first rounds ran on the other session's plan.  The
// CPU reference carries no K/V geometry, so the stale plan here is the other session's prefill pass (a request
// cancelled after its first pass never returns to decode): at replay_head the allocator must have published this
// session's decode layout (the decode phase), and the replay must still be a replay with fresh's tokens.
const Engine* g_rb_engine = nullptr;
const flyx_backend_api* g_rb_cpu = nullptr;
int g_rb_replays = 0;
int g_rb_phase_at_replay = -2;
uint64_t g_rb_epoch_at_replay = 0;
int rb_replay_head(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  if (g && g_rb_engine) {
    ++g_rb_replays;
    g_rb_phase_at_replay = g_rb_engine->plan_allocator().active_phase();
    g_rb_epoch_at_replay = g_rb_engine->plan_allocator().epoch();
  }
  return g_rb_cpu->replay_head(p, s, g);
}

void test_replay_binds_own_decode_plan(const char* model, const flyx_backend_api* cpu) {
  g_rb_cpu = cpu;
  auto delegated = *cpu;
  delegated.replay_head = rb_replay_head;
  flyx_test_delegate(&delegated);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 256;
  eo.prefill_chunk = 32;
  eo.speculative = false;
  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    flyx_test_delegate(nullptr);
    check(false, "replay bind: load engine: " + err);
    return;
  }
  check(engine.unified_loop_available(), "replay bind: the CPU engine runs the unified loop");
  g_rb_engine = &engine;

  auto prompt_of = [](int n, int salt) {
    std::vector<int32_t> p(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) p[size_t(i)] = 3 + (i * 7 + salt) % 50;
    return p;
  };
  const std::vector<int32_t> p = prompt_of(64, 11);
  const int n = int(p.size());
  auto run = [&](Session& s, GenerateRequest& rq, GenerateResult* res, std::vector<int32_t>* out,
                 std::vector<int>* passes) {
    if (passes) {
      passes->clear();
      rq.on_prefill = [passes](int done, int) { passes->push_back(done); };
    }
    std::string gen_err;
    const int rc = generate(s, rq,
                            [&](std::string_view, const int32_t* t, int nt) {
                              if (out) out->insert(out->end(), t, t + nt);
                              return true;
                            },
                            res, &gen_err);
    check(rc == 0 || res->usage.finish_reason == FLYX_FINISH_CANCEL, "replay bind: generate: " + gen_err);
    return rc;
  };
  auto make_req = [](const std::vector<int32_t>& prompt, int max_new) {
    GenerateRequest rq;
    rq.prompt = prompt;
    rq.max_new_tokens = max_new;
    rq.ignore_eos = true;
    return rq;
  };

  std::vector<int32_t> want;
  {
    Session fresh(&engine);
    check(fresh.init(&err), "replay bind: fresh session init: " + err);
    GenerateRequest rq = make_req(p, 8);
    GenerateResult res;
    run(fresh, rq, &res, &want, nullptr);
  }

  Session owner(&engine);
  check(owner.init(&err), "replay bind: owner session init: " + err);
  {
    GenerateRequest rq = make_req(p, 2);
    GenerateResult res;
    run(owner, rq, &res, nullptr, nullptr);
  }
  const int decode_phase = engine.plan_allocator().active_phase();

  // Another session's request leaves its own plan bound: cancelled after its first pass, a prefill pass's.
  {
    Session other(&engine);
    check(other.init(&err), "replay bind: other session init: " + err);
    std::atomic<bool> cancel{false};
    GenerateRequest rq = make_req(prompt_of(100, 12), 4);
    rq.cancel = &cancel;
    rq.on_prefill = [&](int done, int total) {
      if (done > 0 && done < total) cancel.store(true);
    };
    GenerateResult res;
    run(other, rq, &res, nullptr, nullptr);
    check(res.usage.finish_reason == FLYX_FINISH_CANCEL, "replay bind: the other session's request was cancelled");
  }
  const int stale_phase = engine.plan_allocator().active_phase();
  const uint64_t stale_epoch = engine.plan_allocator().epoch();
  check(stale_phase != decode_phase,
        "replay bind: the other session left a plan other than the owner's decode plan bound (phase " +
            std::to_string(stale_phase) + ", decode " + std::to_string(decode_phase) +
            "; equal makes the replay check below vacuous)");

  g_rb_replays = 0;
  g_rb_phase_at_replay = -2;
  std::vector<int32_t> got;
  std::vector<int> passes;
  GenerateRequest rq = make_req(p, 8);
  GenerateResult res;
  run(owner, rq, &res, &got, &passes);
  check(g_rb_replays == 1 && res.usage.reused_tokens == n && passes == std::vector<int>{n},
        "replay bind: the owner's whole prompt again is a prompt-end replay (" + std::to_string(g_rb_replays) +
            " replays, reused " + std::to_string(res.usage.reused_tokens) + "/" + std::to_string(n) + ", " +
            res.reuse + ")");
  check(g_rb_phase_at_replay == decode_phase && g_rb_epoch_at_replay != stale_epoch,
        "replay bind: replay_head runs on the owner's own decode plan, published after the other session's (phase " +
            std::to_string(g_rb_phase_at_replay) + ", want " + std::to_string(decode_phase) + ")");
  check(got == want, "replay bind: the replayed reply matches a fresh session's");

  g_rb_engine = nullptr;
  g_rb_cpu = nullptr;
  flyx_test_delegate(nullptr);
}

// ABI 131: Generation::prefill() invokes api->prefetch_inputs (FLYX_PREFETCH_PLE | FLYX_PREFETCH_EMBED, the session's
// seq) strictly before enter_prefill (and before prefill/prefill_ex) with exact (pos, tokens, n, prev_tokens, n_prev),
// works seamlessly when prefetch_inputs is nullptr, and produces identical tokens either way.
struct EarlyPrefetchEvent {
  enum Kind { kPrefetch, kEnterPrefill, kPrefill, kPrefillEx } kind = kPrefetch;
  int32_t pos = -1;
  int32_t n = 0;
  uint32_t flags = 0;
  bool has_seq = false;
  std::vector<int32_t> tokens;
  std::vector<int32_t> prev;
  bool prev_null = true;
};
const flyx_backend_api* g_ep_cpu = nullptr;
std::vector<EarlyPrefetchEvent> g_ep_events;
bool g_ep_recording = false;

void ep_prefetch_inputs(const flyx_bmodel*, const flyx_prefetch_req* req) {
  if (!g_ep_recording || !req) return;
  EarlyPrefetchEvent ev;
  ev.kind = EarlyPrefetchEvent::kPrefetch;
  ev.pos = req->pos;
  ev.n = req->n;
  ev.flags = req->flags;
  ev.has_seq = req->seq != nullptr;
  if (req->tokens && req->n > 0) ev.tokens.assign(req->tokens, req->tokens + req->n);
  ev.prev_null = req->prev_tokens == nullptr;
  if (req->prev_tokens && req->n_prev > 0) ev.prev.assign(req->prev_tokens, req->prev_tokens + req->n_prev);
  g_ep_events.push_back(std::move(ev));
}

int ep_enter_prefill(flyx_bmodel* m, const flyx_res_pass_plan* plan) {
  if (g_ep_recording) {
    EarlyPrefetchEvent ev;
    ev.kind = EarlyPrefetchEvent::kEnterPrefill;
    g_ep_events.push_back(std::move(ev));
  }
  return g_ep_cpu->enter_prefill(m, plan);
}

int ep_prefill(flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
  if (g_ep_recording) {
    EarlyPrefetchEvent ev;
    ev.kind = EarlyPrefetchEvent::kPrefill;
    ev.n = n;
    if (t && n > 0) ev.tokens.assign(t, t + n);
    g_ep_events.push_back(std::move(ev));
  }
  return g_ep_cpu->prefill(p, s, t, n, g);
}

int ep_prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
  if (g_ep_recording) {
    EarlyPrefetchEvent ev;
    ev.kind = EarlyPrefetchEvent::kPrefillEx;
    ev.n = in ? in->n : 0;
    if (in && in->tokens && in->n > 0) ev.tokens.assign(in->tokens, in->tokens + in->n);
    ev.prev_null = !in || in->prev_tokens == nullptr;
    if (in && in->prev_tokens && in->n_prev_tokens > 0)
      ev.prev.assign(in->prev_tokens, in->prev_tokens + in->n_prev_tokens);
    g_ep_events.push_back(std::move(ev));
  }
  return g_ep_cpu->prefill_ex(p, s, in, g);
}

void test_early_prefill_prefetch(const char* model, const flyx_backend_api* cpu) {
  g_ep_cpu = cpu;
  g_ep_events.clear();
  g_ep_recording = false;

  auto delegated = *cpu;
  delegated.prefetch_inputs = ep_prefetch_inputs;
  delegated.enter_prefill = ep_enter_prefill;
  delegated.prefill = ep_prefill;
  delegated.prefill_ex = ep_prefill_ex;
  flyx_test_delegate(&delegated);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 256;
  eo.prefill_chunk = 32;
  eo.speculative = false;

  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    flyx_test_delegate(nullptr);
    check(false, "early_prefill_prefetch: load engine: " + err);
    return;
  }
  check(engine.unified_loop_available(), "early_prefill_prefetch: CPU engine runs unified loop");

  auto prompt_of = [](int n, int salt) {
    std::vector<int32_t> p(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) p[size_t(i)] = 3 + (i * 11 + salt) % 50;
    return p;
  };
  auto run = [&](Engine& eng, Session& s, const GenerateRequest& rq, GenerateResult* res, std::vector<int32_t>* out) {
    (void)eng;
    g_ep_events.clear();
    g_ep_recording = true;
    std::string gen_err;
    const int rc = generate(s, rq,
                            [&](std::string_view, const int32_t* t, int nt) {
                              if (out) out->insert(out->end(), t, t + nt);
                              return true;
                            },
                            res, &gen_err);
    g_ep_recording = false;
    return rc;
  };

  // 1. Multi-pass unified prefill (100 tokens, chunk 32 -> 4 passes, each longer than a round's rows): each pass calls
  //    prefetch_inputs before enter_prefill and prefill_ex with exact (pos, tokens, n, prev_tokens, n_prev), a chunk's
  //    rows from the pass's start however many the pass takes.
  const std::vector<int32_t> p100 = prompt_of(100, 7);
  std::vector<int32_t> toks_with_hook;
  {
    Session s(&engine);
    check(s.init(&err), "early_prefill_prefetch: session init: " + err);
    GenerateRequest rq;
    rq.prompt = p100;
    rq.max_new_tokens = 4;
    rq.ignore_eos = true;
    GenerateResult res;
    check(run(engine, s, rq, &res, &toks_with_hook) == 0, "early_prefill_prefetch: 100-token prompt generates");

    // Extract per-pass ordering: every pass begins with kPrefetch, then any kEnterPrefill, then kPrefillEx.
    std::vector<EarlyPrefetchEvent> prefetches;
    bool order_ok = true;
    bool saw_prefetch_for_pass = false;
    bool saw_enter_prefill = false;
    int pass_execs = 0;
    for (const auto& ev : g_ep_events) {
      if (ev.kind == EarlyPrefetchEvent::kPrefetch) {
        if (saw_prefetch_for_pass) order_ok = false;  // two prefetches without a pass between them
        saw_prefetch_for_pass = true;
        prefetches.push_back(ev);
      } else if (ev.kind == EarlyPrefetchEvent::kEnterPrefill) {
        if (!saw_prefetch_for_pass) order_ok = false;  // enter_prefill ran before prefetch_inputs!
        saw_enter_prefill = true;
      } else if (ev.kind == EarlyPrefetchEvent::kPrefillEx || ev.kind == EarlyPrefetchEvent::kPrefill) {
        if (!saw_prefetch_for_pass) order_ok = false;
        ++pass_execs;
        saw_prefetch_for_pass = false;
      }
    }
    check(order_ok && saw_enter_prefill && pass_execs == 4 && prefetches.size() == 4,
          "early_prefill_prefetch: prefetch_inputs fires strictly before enter_prefill and prefill_ex on all 4 passes");
    const int32_t want_pos[4] = {0, 32, 64, 83};
    const int32_t want_n[4] = {32, 32, 32, 17};
    for (size_t i = 0; i < 4 && i < prefetches.size(); ++i) {
      const auto& pf = prefetches[i];
      const int32_t pos = want_pos[i], n = want_n[i];
      const int32_t want_prev = std::min(pos, 8);
      const std::vector<int32_t> exp_toks(p100.begin() + pos, p100.begin() + pos + n);
      const std::vector<int32_t> exp_prev =
          want_prev > 0 ? std::vector<int32_t>(p100.begin() + pos - want_prev, p100.begin() + pos)
                        : std::vector<int32_t>{};
      check(pf.pos == pos && pf.n == n && pf.tokens == exp_toks && pf.prev == exp_prev &&
                pf.prev_null == (want_prev == 0) && pf.flags == (FLYX_PREFETCH_PLE | FLYX_PREFETCH_EMBED) &&
                pf.has_seq,
            "early_prefill_prefetch: pass " + std::to_string(i) + " receives exact (pos, tokens, n, prev_tokens, n_prev)");
    }
  }

  // 2a. Reused prefix with pos = 20 (> FLYX_MAX_ROWS so not a round tail, >= 8 so n_prev = 8):
  {
    Session s(&engine);
    check(s.init(&err), "early_prefill_prefetch: reuse20 session init: " + err);
    const std::vector<int32_t> full = prompt_of(60, 17);
    GenerateRequest rq1;
    rq1.prompt.assign(full.begin(), full.begin() + 20);
    rq1.prefill_only = true;
    GenerateResult r1;
    check(run(engine, s, rq1, &r1, nullptr) == 0, "early_prefill_prefetch: 20-token prefix prefill");

    GenerateRequest rq2;
    rq2.prompt = full;
    rq2.prefill_only = true;
    GenerateResult r2;
    check(run(engine, s, rq2, &r2, nullptr) == 0, "early_prefill_prefetch: extended 60-token prompt prefill");
    check(r2.usage.reused_tokens == 20, "early_prefill_prefetch: reused 20-token prefix");
    bool found_pos20 = false;
    bool prefetch_before_enter = true;
    bool seen_pf = false;
    for (const auto& ev : g_ep_events) {
      if (ev.kind == EarlyPrefetchEvent::kPrefetch) {
        seen_pf = true;
        if (ev.pos == 20) {
          const std::vector<int32_t> exp_prev(full.begin() + 12, full.begin() + 20);
          const std::vector<int32_t> exp_toks(full.begin() + 20, full.begin() + 20 + ev.n);
          found_pos20 = !ev.prev_null && ev.prev == exp_prev && ev.tokens == exp_toks && ev.n == 32;
        }
      } else if (ev.kind == EarlyPrefetchEvent::kEnterPrefill) {
        if (!seen_pf) prefetch_before_enter = false;
      } else if (ev.kind == EarlyPrefetchEvent::kPrefillEx || ev.kind == EarlyPrefetchEvent::kPrefill) {
        seen_pf = false;
      }
    }
    check(found_pos20 && prefetch_before_enter,
          "early_prefill_prefetch: reused prefix pos=20 passes n_prev=8 exact history before enter_prefill");
  }

  // 2b. Reused prefix with pos = 5 (< 8 so n_prev = 5): use prefill_chunk = 16 (<= FLYX_MAX_ROWS, no round tail).
  {
    EngineOptions eo16 = eo;
    eo16.prefill_chunk = 16;
    Engine eng16;
    if (!eng16.load(model, eo16, &err)) {
      check(false, "early_prefill_prefetch: load chunk-16 engine: " + err);
    } else {
      Session s(&eng16);
      check(s.init(&err), "early_prefill_prefetch: reuse5 session init: " + err);
      const std::vector<int32_t> full = prompt_of(30, 19);
      GenerateRequest rq1;
      rq1.prompt.assign(full.begin(), full.begin() + 5);
      rq1.prefill_only = true;
      GenerateResult r1;
      check(run(eng16, s, rq1, &r1, nullptr) == 0, "early_prefill_prefetch: 5-token prefix prefill");

      GenerateRequest rq2;
      rq2.prompt = full;
      rq2.prefill_only = true;
      GenerateResult r2;
      check(run(eng16, s, rq2, &r2, nullptr) == 0, "early_prefill_prefetch: extended 30-token prompt prefill");
      check(r2.usage.reused_tokens == 5, "early_prefill_prefetch: reused 5-token prefix");
      bool found_pos5 = false;
      bool prefetch_before_enter = true;
      bool seen_pf = false;
      for (const auto& ev : g_ep_events) {
        if (ev.kind == EarlyPrefetchEvent::kPrefetch) {
          seen_pf = true;
          if (ev.pos == 5) {
            const std::vector<int32_t> exp_prev(full.begin(), full.begin() + 5);
            const std::vector<int32_t> exp_toks(full.begin() + 5, full.begin() + 5 + ev.n);
            found_pos5 = !ev.prev_null && ev.prev == exp_prev && ev.tokens == exp_toks && ev.n == 16;
          }
        } else if (ev.kind == EarlyPrefetchEvent::kEnterPrefill) {
          if (!seen_pf) prefetch_before_enter = false;
        } else if (ev.kind == EarlyPrefetchEvent::kPrefillEx || ev.kind == EarlyPrefetchEvent::kPrefill) {
          seen_pf = false;
        }
      }
      check(found_pos5 && prefetch_before_enter,
            "early_prefill_prefetch: reused prefix pos=5 passes n_prev=5 exact history before enter_prefill");
    }
  }

  // 3. Default chunking (prefill_chunk == 0) with prompt cuts looks ahead across cuts up to the 32K cap so a
  //    double-buffered backend can stream across pass/cut boundaries without restarting on every cut.
  {
    EngineOptions eo_auto = eo;
    eo_auto.prefill_chunk = 0;
    Engine eng_auto;
    if (!eng_auto.load(model, eo_auto, &err)) {
      check(false, "early_prefill_prefetch: load auto-chunk engine: " + err);
    } else {
      Session s(&eng_auto);
      check(s.init(&err), "early_prefill_prefetch: auto-chunk session init: " + err);
      const std::vector<int32_t> p90 = prompt_of(90, 29);
      GenerateRequest rq;
      rq.prompt = p90;
      rq.checkpoints = {24, 56};
      rq.prefill_only = true;
      GenerateResult r;
      check(run(eng_auto, s, rq, &r, nullptr) == 0, "early_prefill_prefetch: auto-chunk with cuts prefills");
      std::vector<EarlyPrefetchEvent> pfs;
      for (const auto& ev : g_ep_events)
        if (ev.kind == EarlyPrefetchEvent::kPrefetch) pfs.push_back(ev);
      bool all_to_end = !pfs.empty();
      for (const auto& pf : pfs) {
        const int32_t exp_n = int32_t(p90.size()) - pf.pos;
        const int32_t exp_prev_n = std::min(pf.pos, 8);
        const std::vector<int32_t> exp_toks(p90.begin() + pf.pos, p90.end());
        const std::vector<int32_t> exp_prev =
            exp_prev_n > 0 ? std::vector<int32_t>(p90.begin() + pf.pos - exp_prev_n, p90.begin() + pf.pos)
                           : std::vector<int32_t>{};
        if (pf.n != exp_n || pf.tokens != exp_toks || pf.prev != exp_prev || pf.prev_null != (exp_prev_n == 0))
          all_to_end = false;
      }
      check(all_to_end && pfs.front().pos == 0 && pfs.front().n == 90,
            "early_prefill_prefetch: auto-chunk looks ahead across cuts to prompt end with exact history");
    }
  }

  // 4. Optional hook == nullptr works seamlessly and produces bit-identical output tokens.
  {
    auto no_prefetch = *cpu;
    check(no_prefetch.prefetch_inputs == nullptr, "early_prefill_prefetch: cpu_ref leaves prefetch_inputs nullptr");
    flyx_test_delegate(&no_prefetch);
    Engine plain;
    if (!plain.load(model, eo, &err)) {
      check(false, "early_prefill_prefetch: load null-hook engine: " + err);
    } else {
      Session s(&plain);
      check(s.init(&err), "early_prefill_prefetch: null-hook session init: " + err);
      GenerateRequest rq;
      rq.prompt = p100;
      rq.max_new_tokens = 4;
      rq.ignore_eos = true;
      GenerateResult res;
      std::vector<int32_t> toks_no_hook;
      check(run(plain, s, rq, &res, &toks_no_hook) == 0, "early_prefill_prefetch: null-hook generates cleanly");
      check(!toks_with_hook.empty() && toks_no_hook == toks_with_hook,
            "early_prefill_prefetch: prefetch_inputs == nullptr matches output tokens");
    }
  }

  g_ep_cpu = nullptr;
  g_ep_events.clear();
  flyx_test_delegate(nullptr);
}

// Regression test: when Pass 1 succeeds (advancing device position) and Pass 2's next_prefill_pass() fails,
// Generation resets the session so the next request on the same Session starts from 0 rather than appending at a stale
// device position. Conversely, failing Pass 1 before any prefill_ex ran preserves prior idle session state.
const flyx_backend_api* g_p2_cpu = nullptr;
flyx_seq* g_p2_target_seq = nullptr;
int g_p2_fail_enter_on = -1;
int g_p2_enter_calls = 0;
int g_p2_prefill_ex_calls = 0;
int g_p2_rewind_zero_calls = 0;
int32_t g_p2_device_pos = 0;
int32_t g_p2_first_prefill_pos = -1;
bool g_p2_armed = false;
bool g_p2_injected_err = false;

int p2_enter_prefill(flyx_bmodel* m, const flyx_res_pass_plan* plan) {
  if (g_p2_armed) {
    ++g_p2_enter_calls;
    if (g_p2_enter_calls == g_p2_fail_enter_on) {
      g_p2_injected_err = true;
      return -1;
    }
  }
  return g_p2_cpu->enter_prefill(m, plan);
}

int p2_prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
  if (g_p2_armed && s == g_p2_target_seq) {
    if (g_p2_first_prefill_pos < 0) g_p2_first_prefill_pos = g_p2_device_pos;
    ++g_p2_prefill_ex_calls;
  }
  const int rc = g_p2_cpu->prefill_ex(p, s, in, g);
  if (rc == 0 && in && s == g_p2_target_seq) g_p2_device_pos += in->n;
  return rc;
}

int p2_rewind(flyx_seq* s, int32_t pos, int32_t anchor) {
  const int rc = g_p2_cpu->rewind(s, pos, anchor);
  if (s == g_p2_target_seq) {
    if (rc == 1) {
      g_p2_device_pos = pos;
      if (g_p2_armed && pos == 0) ++g_p2_rewind_zero_calls;
    } else if (rc == 0) {
      g_p2_device_pos = 0;
    }
  }
  return rc;
}

int p2_read(flyx_seq* s, flyx_round_result* r) {
  const int rc = g_p2_cpu->read(s, r);
  if (rc == 0 && r && s == g_p2_target_seq) g_p2_device_pos = r->position;
  return rc;
}

int p2_restore(flyx_seq* s, int32_t slot, int32_t anchor) {
  const int rc = g_p2_cpu->restore(s, slot, anchor);
  if (rc >= 0 && s == g_p2_target_seq) g_p2_device_pos = rc;
  return rc;
}

const char* p2_last_error() {
  if (g_p2_injected_err) {
    g_p2_injected_err = false;
    return "injected pass plan failure";
  }
  return g_p2_cpu->last_error();
}

void test_pass2_plan_failure_resets_session(const char* model, const flyx_backend_api* cpu) {
  g_p2_cpu = cpu;
  g_p2_target_seq = nullptr;
  g_p2_fail_enter_on = -1;
  g_p2_enter_calls = 0;
  g_p2_prefill_ex_calls = 0;
  g_p2_rewind_zero_calls = 0;
  g_p2_device_pos = 0;
  g_p2_first_prefill_pos = -1;
  g_p2_armed = false;
  g_p2_injected_err = false;

  auto delegated = *cpu;
  delegated.enter_prefill = p2_enter_prefill;
  delegated.prefill_ex = p2_prefill_ex;
  delegated.rewind = p2_rewind;
  delegated.read = p2_read;
  delegated.restore = p2_restore;
  delegated.last_error = p2_last_error;
  flyx_test_delegate(&delegated);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 256;
  eo.prefill_chunk = 32;
  eo.speculative = false;

  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    g_p2_cpu = nullptr;
    flyx_test_delegate(nullptr);
    check(false, "pass2_plan_failure: load engine: " + err);
    return;
  }
  check(engine.unified_loop_available(), "pass2_plan_failure: CPU engine runs unified loop");

  auto prompt_of = [](int n, int salt) {
    std::vector<int32_t> p(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) p[size_t(i)] = 3 + (i * 7 + salt) % 50;
    return p;
  };
  // 20-token canonical prefix (> FLYX_MAX_ROWS) + 50 remaining tokens -> Pass 1 [20, 52) (32 rows), Pass 2 [52, 70) (18).
  const std::vector<int32_t> p_long = prompt_of(70, 13);
  const std::vector<int32_t> p_prefix(p_long.begin(), p_long.begin() + 20);
  const std::vector<int32_t> p_next = prompt_of(40, 29);

  std::vector<int32_t> want_next;
  {
    Session fresh(&engine);
    check(fresh.init(&err), "pass2_plan_failure: fresh session init: " + err);
    GenerateRequest rq;
    rq.prompt = p_next;
    rq.max_new_tokens = 6;
    rq.ignore_eos = true;
    GenerateResult res;
    check(generate(fresh, rq,
                   [&](std::string_view, const int32_t* t, int nt) {
                     want_next.insert(want_next.end(), t, t + nt);
                     return true;
                   },
                   &res, &err) == 0,
          "pass2_plan_failure: fresh reference generation: " + err);
  }

  Session s(&engine);
  if (!s.init(&err)) {
    g_p2_cpu = nullptr;
    flyx_test_delegate(nullptr);
    check(false, "pass2_plan_failure: session init: " + err);
    return;
  }
  g_p2_target_seq = s.seq();
  g_p2_device_pos = 0;

  // Populate idle session state at position 20.
  {
    GenerateRequest rq0;
    rq0.prompt = p_prefix;
    rq0.prefill_only = true;
    GenerateResult r0;
    err.clear();
    const int rc0 = generate(s, rq0, [](std::string_view, const int32_t*, int) { return true; }, &r0, &err);
    check(rc0 == 0 && s.state_pos() == 20 && g_p2_device_pos == 20,
          "pass2_plan_failure: initial prefill_only establishes idle state at 20 (state_pos=" +
              std::to_string(s.state_pos()) + ", dev_pos=" + std::to_string(g_p2_device_pos) + ")");
  }

  // 1. Pass 1 plan failure (before any prefill_ex runs) preserves prior idle session state.
  {
    g_p2_enter_calls = 0;
    g_p2_prefill_ex_calls = 0;
    g_p2_rewind_zero_calls = 0;
    g_p2_first_prefill_pos = -1;
    g_p2_fail_enter_on = 1;
    g_p2_armed = true;

    GenerateRequest rq1;
    rq1.prompt = p_long;
    rq1.max_new_tokens = 4;
    rq1.ignore_eos = true;
    GenerateResult r1;
    const int rc1 = generate(s, rq1, [](std::string_view, const int32_t*, int) { return true; }, &r1, &err);
    g_p2_armed = false;
    g_p2_fail_enter_on = -1;

    check(rc1 != 0 && g_p2_enter_calls == 1 && g_p2_prefill_ex_calls == 0 && g_p2_rewind_zero_calls == 0 &&
              s.state_pos() == 20 && g_p2_device_pos == 20,
          "pass2_plan_failure: Pass 1 failure preserves prior idle state at 20 (rc=" + std::to_string(rc1) +
              ", enter=" + std::to_string(g_p2_enter_calls) + ", prefill=" + std::to_string(g_p2_prefill_ex_calls) +
              ", rewind0=" + std::to_string(g_p2_rewind_zero_calls) + ", state_pos=" + std::to_string(s.state_pos()) +
              ", dev_pos=" + std::to_string(g_p2_device_pos) + ")");
  }

  // 2. Pass 1 succeeds (advancing device position to 52) and Pass 2's plan fails -> session resets to 0.
  {
    g_p2_enter_calls = 0;
    g_p2_prefill_ex_calls = 0;
    g_p2_rewind_zero_calls = 0;
    g_p2_first_prefill_pos = -1;
    g_p2_fail_enter_on = 2;
    g_p2_armed = true;

    GenerateRequest rq2;
    rq2.prompt = p_long;
    rq2.max_new_tokens = 4;
    rq2.ignore_eos = true;
    GenerateResult r2;
    const int rc2 = generate(s, rq2, [](std::string_view, const int32_t*, int) { return true; }, &r2, &err);
    g_p2_armed = false;
    g_p2_fail_enter_on = -1;

    check(rc2 != 0 && g_p2_prefill_ex_calls == 1 && g_p2_first_prefill_pos == 20 && g_p2_enter_calls == 2 &&
              g_p2_rewind_zero_calls == 1 && s.state_pos() == 0 && s.tokens().empty() && g_p2_device_pos == 0,
          "pass2_plan_failure: Pass 2 failure resets advanced device state (rc=" + std::to_string(rc2) +
              ", enter=" + std::to_string(g_p2_enter_calls) + ", prefill=" + std::to_string(g_p2_prefill_ex_calls) +
              ", first_pos=" + std::to_string(g_p2_first_prefill_pos) +
              ", rewind0=" + std::to_string(g_p2_rewind_zero_calls) + ", state_pos=" + std::to_string(s.state_pos()) +
              ", dev_pos=" + std::to_string(g_p2_device_pos) + ")");
  }

  // 3. The next request on the same Session starts cleanly from position 0 and matches a fresh session.
  {
    g_p2_first_prefill_pos = -1;
    g_p2_prefill_ex_calls = 0;
    g_p2_fail_enter_on = -1;
    g_p2_armed = true;

    GenerateRequest rq3;
    rq3.prompt = p_next;
    rq3.max_new_tokens = 6;
    rq3.ignore_eos = true;
    GenerateResult r3;
    std::vector<int32_t> got_next;
    err.clear();
    const int rc3 = generate(s, rq3,
                             [&](std::string_view, const int32_t* t, int nt) {
                               got_next.insert(got_next.end(), t, t + nt);
                               return true;
                             },
                             &r3, &err);
    g_p2_armed = false;

    check(rc3 == 0 && r3.usage.reused_tokens == 0 && g_p2_first_prefill_pos == 0 && got_next == want_next,
          "pass2_plan_failure: next request starts cleanly at pos 0 and matches fresh session (rc=" +
              std::to_string(rc3) + ", reused=" + std::to_string(r3.usage.reused_tokens) +
              ", first_pos=" + std::to_string(g_p2_first_prefill_pos) + ", err=" + err + ")");
  }

  g_p2_target_seq = nullptr;
  g_p2_cpu = nullptr;
  flyx_test_delegate(nullptr);
}

}  // namespace

// A stop string that completes inside a round of several tokens: the reply's tokens (usage.new_tokens, what a server
// bills as completion tokens) are the ones up to the token that completes it, as in plain decoding.  The round's tokens
// after that one are no reply's: the client never sees them and the session does not keep them, so counting them
// would make the same reply's usage depend on how many drafts its rounds accepted (AGENTS.md gate 4).
void test_stop_string_usage_under_drafts(const char* model, const flyx_backend_api* cpu) {
  g_cpu = cpu;
  flyx_backend_api delegated = *cpu;
  delegated.read = record_read;
  flyx_test_delegate(&delegated);
  constexpr int kReply = 40;
  const std::vector<int32_t> prompt = {1, 5, 9, 13, 17, 21, 25, 29};
  // The reply under `stop`, plain or with every round's 3 drafts given (the plain reply, so the model accepts them).
  auto run = [&](bool drafted, const std::vector<std::string>& stop, const std::vector<int32_t>* given,
                 GenerateResult* res, std::string* shown) {
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 160;
    eo.speculative = drafted;
    if (drafted) eo.drafter = "mtp", eo.lookup = false, eo.lookup_given = true, eo.width = 3, eo.adaptive = false;
    Engine engine;
    std::string err;
    if (!engine.load(model, eo, &err)) return check(false, "load engine for stop-string usage: " + err), false;
    Session s(&engine);
    if (!s.init(&err)) return check(false, "session init: " + err), false;
    std::vector<int32_t> drafts;
    if (given) {
      drafts = prompt;
      drafts.insert(drafts.end(), given->begin(), given->end());
      engine.api()->set_oracle(s.seq(), drafts.data(), int32_t(drafts.size()));
    }
    GenerateRequest rq;
    rq.prompt = prompt;
    rq.max_new_tokens = kReply;
    rq.ignore_eos = true;
    rq.stop = stop;
    g_round_reads.clear();
    shown->clear();
    if (generate(s, rq, [&](std::string_view t, const int32_t*, int) { return *shown += t, true; }, res, &err) != 0)
      return check(false, "generate: " + err), false;
    return true;
  };
  // The plain reply's tokens (no stop: they are its first kReply), and the byte each one's text ends at.
  Engine ref_engine;
  std::vector<int32_t> reply;
  {
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 160;
    std::string err;
    if (!ref_engine.load(model, eo, &err)) return check(false, "load reference engine: " + err);
    Session s(&ref_engine);
    if (!s.init(&err)) return check(false, "session init: " + err);
    GenerateRequest rq;
    rq.prompt = prompt;
    rq.max_new_tokens = kReply;
    rq.ignore_eos = true;
    GenerateResult res;
    if (generate(s, rq, [](std::string_view, const int32_t*, int) { return true; }, &res, &err) != 0)
      return check(false, "generate the reference reply: " + err);
    if (res.usage.new_tokens != kReply) return check(false, "the reference reply has its kReply tokens");
    reply.assign(s.tokens().begin() + long(prompt.size()), s.tokens().begin() + long(prompt.size()) + kReply);
  }
  const Tokenizer& tk = ref_engine.tokenizer();
  std::string full;
  std::vector<size_t> ends;
  for (int32_t t : reply) ends.push_back((full += tk.token_bytes(t)).size());
  // Stop strings of two of the reply's tokens; one of them that completes at a token with more of its round after it
  // (in the drafted run's rounds) is the case.
  int tried = 0, mid_round = 0;
  std::vector<size_t> seen;  // the completing tokens tried: each case ends the reply at another
  for (size_t k = 2; k + 2 < reply.size() && mid_round < 3; ++k) {
    const std::string stop = full.substr(ends[k - 1], ends[k + 1] - ends[k - 1]);
    if (stop.empty()) continue;
    const size_t at = full.find(stop);
    const size_t end = at + stop.size();
    // The token that completes the stop string's first occurrence: the reply is the tokens up to it.
    const size_t completing = size_t(std::lower_bound(ends.begin(), ends.end(), end) - ends.begin());
    if (std::find(seen.begin(), seen.end(), completing) != seen.end()) continue;
    seen.push_back(completing);
    GenerateResult given_res;
    std::string given_text;
    if (!run(true, {stop}, &reply, &given_res, &given_text)) return;
    bool inside = false;  // the completing token came with more of its round after it
    const int32_t pos = int32_t(prompt.size() + completing);
    for (const RoundRead& r : g_round_reads)
      if (r.n > 1 && pos >= r.first && pos < r.first + r.n - 1) inside = true;
    ++tried;
    if (!inside) continue;
    ++mid_round;
    GenerateResult plain_stop;
    std::string plain_stop_text;
    if (!run(false, {stop}, nullptr, &plain_stop, &plain_stop_text)) return;
    check(given_text == full.substr(0, at) && plain_stop_text == given_text && given_res.stop_string == stop &&
              given_res.usage.finish_reason == FLYX_FINISH_STOP,
          "stop string inside a drafted round: the text ends before it, as plain decoding's (k=" + std::to_string(k) +
              ")");
    check(given_res.usage.new_tokens == int32_t(completing + 1) &&
              plain_stop.usage.new_tokens == given_res.usage.new_tokens,
          "  its usage counts the tokens up to the one completing it, as plain decoding's (want " +
              std::to_string(completing + 1) + ", drafted " + std::to_string(given_res.usage.new_tokens) +
              ", plain " + std::to_string(plain_stop.usage.new_tokens) + ")");
  }
  check(mid_round > 0, "a stop string completes inside a drafted round (of " + std::to_string(tried) + " tried)");
}

// Regression: mid-loop cancellation inside Generation::run_score_continuation and
// Generation::run_score_prompt_tail must keep s->tokens().size() == size_t(s->state_pos())
// so a reused pooled session never desyncs on subsequent requests.
std::atomic<bool>* g_score_cancel_flag = nullptr;
int g_score_cancel_hits = 0;
int g_score_cancel_at = 0;
bool g_score_force_head_miss = false;

int hook_score_cancel_prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
  const int rc = g_cpu->prefill_ex(p, s, in, g);
  if (rc == 0 && g_score_cancel_flag && in && in->score && g_score_cancel_at > 0) {
    ++g_score_cancel_hits;
    if (g_score_cancel_hits == g_score_cancel_at) g_score_cancel_flag->store(true);
  }
  return rc;
}

int hook_score_cancel_head(flyx_plan* p, flyx_seq* s, int32_t target_id, int32_t top_k, flyx_token_logprob* out) {
  if (g_score_force_head_miss) return 1;
  return g_cpu->score_head(p, s, target_id, top_k, out);
}

void test_score_mid_cancel_session_clean(const char* model, const flyx_backend_api* cpu) {
  g_cpu = cpu;
  g_score_cancel_flag = nullptr;
  g_score_cancel_hits = 0;
  g_score_cancel_at = 0;
  g_score_force_head_miss = false;

  auto delegated = *cpu;
  delegated.prefill_ex = hook_score_cancel_prefill_ex;
  delegated.score_head = hook_score_cancel_head;
  flyx_test_delegate(&delegated);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 128;
  eo.prefill_chunk = 32;
  eo.speculative = false;
  eo.lookup = false;

  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    check(false, "load engine for score mid-cancel test: " + err);
    return;
  }

  const int vocab = engine.model().desc().vocab;
  std::vector<int32_t> prompt;
  for (int i = 0; i < 12; ++i) prompt.push_back((i * 7 + 3) % vocab);
  std::vector<int32_t> cont;
  for (int i = 0; i < 12; ++i) cont.push_back((i * 11 + 5) % vocab);

  auto run_ref = [&](Session& s) -> ScoreResult {
    GenerateRequest req;
    req.prompt = prompt;
    req.ignore_eos = true;
    auto spec = std::make_shared<ScoreSpec>();
    spec->continuations = {cont};
    spec->top_logprobs = 3;
    spec->no_prefix_reuse = true;
    req.score = spec;
    GenerateResult res;
    std::string e;
    if (generate(s, req, [](std::string_view, const int32_t*, int) { return true; }, &res, &e) != 0 || !res.score) {
      check(false, "score mid-cancel ref failed: " + e);
      return {};
    }
    return *res.score;
  };

  Session ref_s(&engine);
  if (!ref_s.init(&err)) {
    check(false, "ref session init: " + err);
    return;
  }
  const ScoreResult cold_ref = run_ref(ref_s);

  Session s(&engine);
  if (!s.init(&err)) {
    check(false, "session init: " + err);
    return;
  }

  // Case 1: cancel after chunk 1 of run_score_continuation (off > 0, chunk_rows = 4 of 11).
  {
    std::atomic<bool> cancel{false};
    g_score_cancel_flag = &cancel;
    g_score_cancel_hits = 0;
    // Hit 1 = prompt last chunk (scores cont[0]); Hit 2 = first continuation chunk (off=0..4).
    g_score_cancel_at = 2;

    GenerateRequest req;
    req.prompt = prompt;
    req.ignore_eos = true;
    req.prefill_chunk_override = 4;
    req.prefix_reuse = false;
    req.cancel = &cancel;
    auto spec = std::make_shared<ScoreSpec>();
    spec->continuations = {cont};
    spec->top_logprobs = 3;
    spec->no_prefix_reuse = true;
    req.score = spec;
    GenerateResult res;
    const int rc = generate(s, req, [](std::string_view, const int32_t*, int) { return true; }, &res, &err);
    g_score_cancel_flag = nullptr;
    g_score_cancel_at = 0;

    check(rc == 0 && res.usage.finish_reason == FLYX_FINISH_CANCEL && !res.score.has_value(),
          "mid-continuation score cancel returns FLYX_FINISH_CANCEL");
    check(s.tokens().size() == size_t(s.state_pos()) && s.state_pos() > int(prompt.size()),
          "mid-continuation score cancel syncs s.tokens().size() == s.state_pos() (tokens=" +
              std::to_string(s.tokens().size()) + ", pos=" + std::to_string(s.state_pos()) + ")");

    // Follow-up normal score on the same pooled session must match cold reference exactly.
    GenerateRequest follow;
    follow.prompt = prompt;
    follow.ignore_eos = true;
    auto fspec = std::make_shared<ScoreSpec>();
    fspec->continuations = {cont};
    fspec->top_logprobs = 3;
    follow.score = fspec;
    GenerateResult fres;
    const int frc = generate(s, follow, [](std::string_view, const int32_t*, int) { return true; }, &fres, &err);
    double max_diff = 0.0;
    if (frc == 0 && fres.score && fres.score->results.size() == 1 &&
        fres.score->results[0].tokens.size() == cold_ref.results[0].tokens.size()) {
      for (size_t i = 0; i < cont.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(double(fres.score->results[0].tokens[i].lp.logprob) -
                                                double(cold_ref.results[0].tokens[i].lp.logprob)));
      }
    } else {
      max_diff = 1e9;
    }
    check(frc == 0 && max_diff < 1e-6 && s.tokens().size() == size_t(s.state_pos()),
          "post mid-continuation cancel follow-up score matches cold ref (max_diff=" + std::to_string(max_diff) + ")");
  }

  // Case 2: cancel after chunk 1 inside run_score_prompt_tail (k=1 misses score_head and re-prefills tail).
  {
    std::atomic<bool> cancel{false};
    g_score_force_head_miss = true;
    // First continuation (k=0) runs cleanly (length 1 so no continuation chunks); then k=1 misses score_head and
    // rewinds to position 0 (no mid-prompt checkpoint) and runs run_score_prompt_tail in 4-token chunks.
    // Hook cancels after 1st prompt-tail chunk (non-scored chunk has in->score == nullptr, so cancel inside a
    // dedicated prefill_ex hook on chunk count).
    int prefill_calls = 0;
    static int* s_calls = nullptr;
    static std::atomic<bool>* s_cancel = nullptr;
    s_calls = &prefill_calls;
    s_cancel = &cancel;
    delegated.prefill_ex = [](flyx_plan* p, flyx_seq* seq, const flyx_prefill_input* in, const flyx_gen_params* g) {
      const int rc = g_cpu->prefill_ex(p, seq, in, g);
      if (rc == 0 && s_calls && s_cancel) {
        ++(*s_calls);
        // Prompt has 12 tokens in 4-token chunks (3 chunks) for k=0; then k=1 runs prompt tail starting at call 4.
        if (*s_calls == 4) s_cancel->store(true);
      }
      return rc;
    };
    flyx_test_delegate(&delegated);

    GenerateRequest req;
    req.prompt = prompt;
    req.ignore_eos = true;
    req.prefill_chunk_override = 4;
    req.prefix_reuse = false;
    req.cancel = &cancel;
    auto spec = std::make_shared<ScoreSpec>();
    spec->continuations = {{cont[0]}, cont};
    spec->top_logprobs = 3;
    spec->no_prefix_reuse = true;
    req.score = spec;
    GenerateResult res;
    const int rc = generate(s, req, [](std::string_view, const int32_t*, int) { return true; }, &res, &err);
    g_score_force_head_miss = false;
    s_calls = nullptr;
    s_cancel = nullptr;
    delegated.prefill_ex = hook_score_cancel_prefill_ex;
    flyx_test_delegate(&delegated);

    check(rc == 0 && res.usage.finish_reason == FLYX_FINISH_CANCEL && !res.score.has_value(),
          "mid-prompt-tail score cancel returns FLYX_FINISH_CANCEL");
    check(s.tokens().size() == size_t(s.state_pos()),
          "mid-prompt-tail score cancel syncs s.tokens().size() == s.state_pos() (tokens=" +
              std::to_string(s.tokens().size()) + ", pos=" + std::to_string(s.state_pos()) + ")");

    GenerateRequest follow;
    follow.prompt = prompt;
    follow.ignore_eos = true;
    auto fspec = std::make_shared<ScoreSpec>();
    fspec->continuations = {cont};
    fspec->top_logprobs = 3;
    follow.score = fspec;
    GenerateResult fres;
    const int frc = generate(s, follow, [](std::string_view, const int32_t*, int) { return true; }, &fres, &err);
    double max_diff = 0.0;
    if (frc == 0 && fres.score && fres.score->results.size() == 1 &&
        fres.score->results[0].tokens.size() == cold_ref.results[0].tokens.size()) {
      for (size_t i = 0; i < cont.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(double(fres.score->results[0].tokens[i].lp.logprob) -
                                                double(cold_ref.results[0].tokens[i].lp.logprob)));
      }
    } else {
      max_diff = 1e9;
    }
    check(frc == 0 && max_diff < 1e-6 && s.tokens().size() == size_t(s.state_pos()),
          "post mid-prompt-tail cancel follow-up score matches cold ref (max_diff=" + std::to_string(max_diff) + ")");
  }
}

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc != 4) {
    std::fprintf(stderr, "usage: generation_test TINY.flyx MOE.gguf MOE_DFLASH2.gguf\n");
    return 2;
  }
  EngineOptions probe;
  probe.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> cpu_lib;
  const flyx_backend_api* cpu = nullptr;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(probe, &cpu_lib, &cpu, &device, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  test_grammar_rollback_near_max_ctx(argv[1], cpu);
  test_prepare_failure_resets_session(argv[1], cpu);
  test_empty_history_text_tokenize(argv[1], cpu);
  test_round_costs_learned(argv[1], cpu);
  test_default_max_new_tokens(argv[1], cpu);
  test_thinking_budget(argv[1], cpu);
  test_capacity_parity(argv[1]);
  test_replay_head_miss_falls_back(argv[1], cpu);
  test_unaligned_prompt_end_replay(argv[1], cpu);
  test_kept_inside_pass_restart(argv[1], cpu);
  test_round_tail_checkpoint_error(argv[1], cpu);
  test_move_once_shown(argv[1], cpu);
  test_trial_within_a_reply(argv[1], cpu);
  test_round_trip(argv[1], cpu);
  test_stopped_rounds_told(argv[2], argv[3], cpu);
  test_capture_timing(argv[1], cpu);
  test_rounds_behind(argv[1], cpu);
  test_rounds_behind_lookup(argv[1], cpu);
  test_read_held_back_measured(argv[1], cpu);
  test_round_before_first_output(argv[1], cpu);
  test_sessions_in_step(argv[1], cpu);
  test_weight_measured(argv[1], cpu);
  test_masked_rounds_one_at_a_time(argv[1], cpu);
  test_trailing_round_not_launched(argv[1], cpu);
  test_opening_single_token_grammar_mask(argv[1], cpu);
  test_unified_pass_completion(argv[1], cpu);
  test_pass_prefill_and_loan_geometry(argv[1], cpu);
  test_return_to_decode_last_pass_only(argv[1], cpu);
  test_replay_binds_own_decode_plan(argv[1], cpu);
  test_early_prefill_prefetch(argv[1], cpu);
  test_pass2_plan_failure_resets_session(argv[1], cpu);
  test_stop_string_usage_under_drafts(argv[1], cpu);
  test_score_mid_cancel_session_clean(argv[1], cpu);
  return flyx::test::finish("generation_test");
}
