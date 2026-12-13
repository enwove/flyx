// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Regression tests for Generation and Session edge cases:
// 1. Grammar rollback near max_ctx must not launch a speculative round past flyx_room(at, max_ctx).
// 2. Failed Session::prepare() (rewind error) must reset device and host session state cleanly.
// 3. Session::tokenize() must not match an empty history_text_ against every subsequent prompt.
// 4. A backend error taking a round tail's end checkpoint fails a prefill-only request.
// 5. A state an aligned backend keeps inside a longer pass never restarts a round's rows or fewer of its prompt.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/grammar/grammar.h"
#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "core/os/env.h"
#include "core/plan/offload_plan.h"
#include "core/plan/speed_table.h"
#include "core/session/session.h"
#include "nlohmann/json.hpp"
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
    costs->reset(std::vector<double>(costs->size(), 0.001), nullptr, 0);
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

// FLYX_PLAN=live's plan between requests runs only while its generation is the engine's only one, and a generation
// that begins on another thread meanwhile waits for it (Engine::while_sole_generation; review of PR 140: the check and
// the apply were apart, a race for C API callers on several threads).
void test_while_sole_generation() {
  Engine e;
  bool ran = false;
  check(!e.while_sole_generation([&] { ran = true; }) && !ran, "no generation under way: nothing runs");
  e.generation_began();
  std::thread other;
  std::atomic<bool> began{false};
  const bool sole = e.while_sole_generation([&] {
    ran = true;
    other = std::thread([&] {
      e.generation_began();
      began = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    check(!began.load() && e.generations() == 1, "a generation beginning meanwhile waits for the live plan");
  });
  other.join();
  check(sole && ran && began.load() && e.generations() == 2, "the sole generation's plan ran, then the other began");
  ran = false;
  check(!e.while_sole_generation([&] { ran = true; }) && !ran, "two generations under way: nothing runs");
  e.generation_ended();
  e.generation_ended();
  check(e.generations() == 0, "none under way after");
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

// Session::first_long_pass against every split: for each chunk of 17 to 160 rows and up to 700 rows, it gives a first
// pass exactly where some passes of 17 rows to a chunk each hold the rows, one that leaves rows such passes still
// hold, and the longest such pass.
void test_first_long_pass() {
  const int least = FLYX_MAX_ROWS + 1, most_rows = 700;
  int wrong = 0;
  std::string first_wrong;
  for (int chunk = least; chunk <= 160; ++chunk) {
    std::vector<char> fits(size_t(most_rows) + 1, 0);  // fits[r]: r rows go in such passes (0 rows: none needed)
    fits[0] = 1;
    for (int r = least; r <= most_rows; ++r)
      for (int p = least; p <= std::min(chunk, r) && !fits[size_t(r)]; ++p) fits[size_t(r)] = fits[size_t(r - p)];
    for (int r = 0; r <= most_rows; ++r) {
      int longest = 0;
      for (int p = least; p <= std::min(chunk, r); ++p)
        if (fits[size_t(r - p)]) longest = p;
      if (Session::first_long_pass(r, chunk) != (r > 0 && fits[size_t(r)] ? longest : 0) && wrong++ == 0)
        first_wrong = std::to_string(r) + " rows in passes of " + std::to_string(chunk) + ": " +
                      std::to_string(Session::first_long_pass(r, chunk)) + ", not " + std::to_string(longest);
    }
  }
  check(wrong == 0 && Session::first_long_pass(33, 32) == 0 && Session::first_long_pass(65, 32) == 31 &&
            Session::first_long_pass(34, 32) == 17 && Session::first_long_pass(140, 128) == 123 &&
            Session::first_long_pass(16, 128) == 0 && Session::first_long_pass(40, 16) == 0,
        "the first of passes longer than a round's rows, up to a chunk, is the longest that leaves rows such passes "
        "hold, and there is one exactly where such passes hold the rows (" + std::to_string(wrong) + " wrong" +
            (first_wrong.empty() ? "" : ", first " + first_wrong) + ")");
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
// The unified path's text passes (prefill_ex, ABI 112's return_to_decode).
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
  delegated.prefill_ex = nullptr;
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

void test_shadow_pass_capture_end_to_end(const char* model, const flyx_backend_api* cpu);

// RAII env guard for FLYX_USE_NEW_PLANNER.
struct ShadowEnvGuard {
  std::string key;
  bool had = false;
  std::string prev;
  ShadowEnvGuard(const char* k, const char* v) : key(k) {
    if (const char* cur = std::getenv(k)) {
      had = true;
      prev = cur;
    }
    set(v);
  }
  ~ShadowEnvGuard() { set(had ? prev.c_str() : nullptr); }
  void set(const char* v) {
#ifdef _WIN32
    _putenv_s(key.c_str(), v ? v : "");
#else
    if (v) {
      setenv(key.c_str(), v, 1);
    } else {
      unsetenv(key.c_str());
    }
#endif
  }
};

const flyx_backend_api* g_shadow_cpu = nullptr;
Engine* g_shadow_engine = nullptr;
int g_shadow_prefill_calls = 0;
int g_shadow_ready_polls_pending = 0;
int g_shadow_async_polls = 0;
bool g_shadow_bump_on_prefill = false;

int shadow_hook_probe(flyx_device_info* out) {
  const int rc = (g_shadow_cpu && g_shadow_cpu->probe) ? g_shadow_cpu->probe(out) : 0;
  if (out) {
    out->mem_total = 32ULL << 30;
    out->mem_free = 16ULL << 30;
    std::snprintf(out->name, sizeof(out->name), "test_gpu");
  }
  return rc;
}

int shadow_hook_memory(flyx_bmodel*, flyx_memory_info* out) {
  *out = flyx_memory_info{};
  out->total = 32ULL << 30;
  out->free = 16ULL << 30;
  out->weights = 1ULL << 30;
  out->workspace = 64ULL << 20;
  return 0;
}

int shadow_hook_device_stats(flyx_device_stats* out) {
  *out = flyx_device_stats{};
  out->mem_total = 32ULL << 30;
  out->mem_used = 16ULL << 30;
  return 0;
}

int shadow_hook_opened_placement(flyx_bmodel* m, flyx_opened_placement* out) {
  static uint64_t s_epoch = 0;
  (void)m;
  *out = flyx_opened_placement{};
  out->gpu_layers = 1;
  out->gpu_experts_per_layer = 0;
  out->prefill_order = FLYX_OBSERVED_ORDER_PASS_BY_PASS;
  out->cold_path = FLYX_OBSERVED_COLD_GPU_READS_RAM;
  out->device_weight_bytes = 1ULL << 30;
  out->placement_epoch = ++s_epoch;
  return 0;
}

int shadow_hook_plan_facts(flyx_bmodel*, flyx_plan_facts* out) {
  *out = flyx_plan_facts{};
  out->choice = 1;
  out->path = 1;  // plan::kMapped
  out->link = 16000000000.0;
  out->n_ddr = 1;
  out->ddr[0].gpu_read = 16e9;
  return 0;
}

int shadow_hook_estimate_load(const flyx_model_desc*, const flyx_open_options*, uint64_t, uint64_t,
                              flyx_load_estimate* out) {
  *out = flyx_load_estimate{};
  out->weights_bytes = 1ULL << 30;
  out->min_runtime_bytes = 128ULL << 20;
  out->dense_layers = 16;
  out->experts_per_layer = 0;
  out->cold_path = 1;  // plan::kMapped
  out->session_bytes = 64ULL << 20;
  out->link_rate = 16e9;
  return 0;
}

int shadow_hook_host_pinned(uint64_t* usage, uint64_t* cap) {
  if (usage) *usage = 0;
  if (cap) *cap = 16ULL << 30;
  return 0;
}

int shadow_hook_host_copy_rate(flyx_bmodel*, double* bytes_per_ms) {
  if (bytes_per_ms) *bytes_per_ms = 16e6;
  return 0;
}

int shadow_hook_link_rate(double* bytes_per_ms) {
  if (bytes_per_ms) *bytes_per_ms = 16e6;
  return 0;
}

int shadow_hook_prefill(flyx_plan* p, flyx_seq* s, const int32_t* toks, int32_t n,
                        const flyx_gen_params* gp) {
  ++g_shadow_prefill_calls;
  if (g_shadow_prefill_calls == 2 && !g_shadow_bump_on_prefill) {
    // Exercise the async pending -> finish_prefill() completion path on pass 2.
    g_shadow_ready_polls_pending = 1;
  }
  const int rc = g_shadow_cpu->prefill(p, s, toks, n, gp);
  if (g_shadow_bump_on_prefill && g_shadow_engine) {
    g_shadow_engine->advance_shadow_version(false);
  }
  return rc;
}

int shadow_hook_ready(flyx_seq* s) {
  if (g_shadow_ready_polls_pending > 0) {
    --g_shadow_ready_polls_pending;
    ++g_shadow_async_polls;
    return 0;
  }
  return g_shadow_cpu->ready(s);
}

std::string make_shadow_llama_bytes() {
  using json = nlohmann::json;
  constexpr int H = 32, I = 64, NH = 2, NKV = 2, HD = 16, V = 257;
  std::string data;
  json tensors = json::object();
  auto add_bf16 = [&](const std::string& name, std::vector<int64_t> shape, uint16_t fill_bf16) {
    int64_t elems = 1;
    for (int64_t d : shape) elems *= d;
    const uint64_t off = data.size();
    const uint64_t nb = uint64_t(elems) * 2;
    for (int64_t k = 0; k < elems; ++k) {
      data.push_back(char(fill_bf16 & 0xff));
      data.push_back(char((fill_bf16 >> 8) & 0xff));
    }
    tensors[name] = {{"dtype", "bf16"}, {"shape", shape}, {"offset", off}, {"nbytes", nb}};
  };
  add_bf16("target.embed", {V, H}, 0x3c00);
  add_bf16("target.norm", {H}, 0x3f80);
  add_bf16("target.lm_head", {V, H}, 0x3c00);
  add_bf16("target.L0.in_norm", {H}, 0x3f80);
  add_bf16("target.L0.attn.q", {NH * HD, H}, 0x3c00);
  add_bf16("target.L0.attn.k", {NKV * HD, H}, 0x3c00);
  add_bf16("target.L0.attn.v", {NKV * HD, H}, 0x3c00);
  add_bf16("target.L0.attn.o", {H, NH * HD}, 0x3c00);
  add_bf16("target.L0.post_norm", {H}, 0x3f80);
  add_bf16("target.L0.mlp.gate", {I, H}, 0x3c00);
  add_bf16("target.L0.mlp.up", {I, H}, 0x3c00);
  add_bf16("target.L0.mlp.down", {H, I}, 0x3c00);

  std::string vocab_blob;
  vocab_blob.resize((V + 1) * 4, '\0');
  std::string strings;
  auto put_u32 = [&](size_t idx, uint32_t val) { std::memcpy(&vocab_blob[idx * 4], &val, 4); };
  for (int b = 0; b < 256; ++b) {
    put_u32(size_t(b), uint32_t(strings.size()));
    strings.push_back(char(b));
  }
  put_u32(256, uint32_t(strings.size()));
  strings += "<|endoftext|>";
  put_u32(257, uint32_t(strings.size()));
  vocab_blob += strings;
  const std::string added_blob = R"([{"id":256,"content":"<|endoftext|>","special":true}])";
  json blobs = json::object();
  auto add_blob = [&](const std::string& name, const std::string& bytes) {
    const uint64_t off = data.size();
    data += bytes;
    blobs[name] = {{"offset", off}, {"nbytes", uint64_t(bytes.size())}};
  };
  add_blob("tokenizer.vocab", vocab_blob);
  add_blob("tokenizer.added", added_blob);
  add_blob("tokenizer.merges", "");

  json header = {
      {"arch", "llama"},
      {"config",
       {{"hidden", H}, {"layers", 1}, {"vocab", V}, {"inter", I},
        {"n_heads", NH}, {"n_kv", NKV}, {"head_dim", HD}, {"rope_theta", 10000.0}, {"eps", 1e-6}}},
      {"tokenizer",
       {{"pretokenizer", "qwen35"}, {"normalizer", "none"}, {"n_tokens", V}, {"eos_ids", {256}}}},
      {"tensors", tensors},
      {"blobs", blobs},
  };
  return flyx::testing::flyx_file(header.dump(), data);
}

struct ShadowTestFixture {
  std::filesystem::path dir;
  std::string model_path;
  plan::SpeedTable speed;
  std::vector<std::pair<std::string, std::string>> stage_kernels;
  ShadowTestFixture() = default;
  ShadowTestFixture(const ShadowTestFixture&) = delete;
  ShadowTestFixture& operator=(const ShadowTestFixture&) = delete;
  ~ShadowTestFixture() {
    if (!dir.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  }
};

void init_shadow_fixture(ShadowTestFixture& fx, const std::string& tag, int ctx, int chunk, const char* kernel_name) {
  fx.dir = std::filesystem::temp_directory_path() / ("flyx-gen-shadow-" + tag);
  std::error_code ec;
  std::filesystem::remove_all(fx.dir, ec);
  std::filesystem::create_directories(fx.dir, ec);
  fx.model_path = (fx.dir / "tiny_llama.flyx").string();
  flyx::testing::write_file(fx.model_path, make_shadow_llama_bytes());

  fx.stage_kernels = {
      {"attn_qkv", kernel_name},
      {"attn_gpu", kernel_name},
      {"attn_o", kernel_name},
      {"kv_writeback", kernel_name},
      {"ffn", kernel_name},
  };
  fx.speed.version = 1;
  fx.speed.copy_start_ms = {0.005, plan::TimeCountedBy::measurement, 4, "copy_start", false};
  fx.speed.sync_ms = {0.005, plan::TimeCountedBy::measurement, 4, "sync", false};
  fx.speed.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "graph_capture", false};
  fx.speed.disk_read_bytes_per_ms = {3e6, plan::TimeCountedBy::measurement, 4, "disk", false};
  fx.speed.shared_ram_bytes_per_ms = {3e7, plan::TimeCountedBy::measurement, 4, "ram", false};
  std::string diag;
  auto add_xfer = [&](interfaces::WorkStage::Device dev, plan::HostMemoryClass mc) {
    plan::MeasurementSeries s;
    s.varies = plan::MeasurementSeries::Varies::bytes;
    s.device = dev;
    s.host_memory_class = mc;
    s.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 1.0, 1.0 / 1.6e7, 1.0 / 1.6e7, 4, 1.0});
    s.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 1e18, 1e18 / 1.6e7, 1e18 / 1.6e7, 4, 1e18});
    plan::insert_measurement_series(fx.speed, s, &diag);
  };
  for (auto dev : {interfaces::WorkStage::Device::pcie_h2d, interfaces::WorkStage::Device::pcie_d2h}) {
    add_xfer(dev, plan::HostMemoryClass::pinned);
    add_xfer(dev, plan::HostMemoryClass::pageable);
  }

  ModelFile mf;
  std::string err;
  if (mf.open(fx.model_path, &err)) {
    interfaces::ModelOptions mo;
    mo.speculative = false;
    mo.drafter = "none";
    if (auto m = interfaces::open_model(mf, mo, &err)) {
      interfaces::LayerWorkInput in;
      in.layer_index = 0;
      in.shape.rows = chunk;
      in.shape.context_pos = 0;
      in.shape.rows_per_pass = chunk;
      in.shape.cpu_threads = 1;
      in.shape.weight_dtype = FLYX_DT_BF16;
      in.shape.compute_dtype = FLYX_DT_BF16;
      in.shape.kv_dtype = FLYX_DT_BF16;
      in.stage_kernels = fx.stage_kernels;
      in.placement.gpu_kv_positions = ctx;
      in.placement.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
      const interfaces::LayerWork lw = m->layer_work(in);
      for (const auto& st : lw.stages) {
        if (st.device != interfaces::WorkStage::Device::gpu &&
            st.device != interfaces::WorkStage::Device::cpu)
          continue;
        for (int c = 0; c <= ctx; ++c) {
          plan::MeasurementSeries gs;
          gs.varies = plan::MeasurementSeries::Varies::rows;
          gs.precision = st.precision;
          gs.device = st.device;
          gs.kernel = st.kernel;
          gs.dims = st.dims;
          gs.cpu_threads = 1;
          gs.fixed_context_pos = c;
          gs.points.push_back(plan::MeasurementSeries::Point{1, c, c, 1.0, 1.0, 1.0, 4, 1.0});
          gs.points.push_back(plan::MeasurementSeries::Point{std::max(2, chunk), c, c, 1e18, 1.0, 1.0, 4, 1e18});
          plan::insert_measurement_series(fx.speed, gs, &diag);
        }
      }
    }
  }
}

void test_shadow_pass_capture_end_to_end(const char* /*model*/, const flyx_backend_api* cpu) {
  ShadowEnvGuard env_guard(env::kUseNewPlanner, "1");
  ShadowTestFixture fx;
  init_shadow_fixture(fx, "sync-async", 64, 8, "test_gpu");
  g_shadow_cpu = cpu;
  g_shadow_engine = nullptr;
  g_shadow_prefill_calls = 0;
  g_shadow_ready_polls_pending = 0;
  g_shadow_async_polls = 0;
  g_shadow_bump_on_prefill = false;

  auto delegated = *cpu;
  delegated.name = "test_gpu";
  delegated.probe = shadow_hook_probe;
  delegated.device_stats = shadow_hook_device_stats;
  delegated.memory = shadow_hook_memory;
  delegated.opened_placement = shadow_hook_opened_placement;
  delegated.plan_facts = shadow_hook_plan_facts;
  delegated.estimate_load = shadow_hook_estimate_load;
  delegated.host_pinned = shadow_hook_host_pinned;
  delegated.host_copy_rate = shadow_hook_host_copy_rate;
  delegated.link_rate = shadow_hook_link_rate;
  delegated.prefill = shadow_hook_prefill;
  delegated.ready = shadow_hook_ready;
  flyx_test_delegate(&delegated);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 64;
  eo.prefill_chunk = 8;
  eo.plan_shadow = true;
  eo.speculative = false;

  Engine engine;
  engine.set_speed_table_for_test(fx.speed, fx.stage_kernels);
  std::string err;
  if (!engine.load(fx.model_path, eo, &err)) {
    flyx_test_delegate(nullptr);
    check(false, "load engine for shadow pass capture test: " + err);
    return;
  }
  g_shadow_engine = &engine;

  std::vector<int32_t> prompt = engine.tokenizer().encode("The quick brown fox jumps over the lazy dog.");
  if (prompt.size() > 20) prompt.resize(20);
  if (prompt.size() < 20) prompt.resize(20, 1);

  Session s(&engine);
  if (!s.init(&err)) {
    flyx_test_delegate(nullptr);
    check(false, "session init for shadow pass capture test: " + err);
    return;
  }

  g_shadow_prefill_calls = 0;
  g_shadow_ready_polls_pending = 0;
  g_shadow_async_polls = 0;

  GenerateRequest rq1;
  rq1.prompt = prompt;
  rq1.max_new_tokens = 2;
  rq1.ignore_eos = true;
  GenerateResult res1;
  const int rc1 = generate(s, rq1, [](std::string_view, const int32_t*, int) { return true; }, &res1, &err);
  const auto rec1 = engine.plan_shadow() ? engine.plan_shadow()->last() : PlanRecord{};
  check(rc1 == 0 && g_shadow_prefill_calls == 3 && g_shadow_async_polls >= 1 && rec1.passes == 3,
        "end-to-end Generation captures all full-width and short-tail prefill passes (sync + async) "
        "(rc1=" + std::to_string(rc1) + ", err=" + err + ", calls=" + std::to_string(g_shadow_prefill_calls) +
            ", polls=" + std::to_string(g_shadow_async_polls) +
            ", ps=" + std::to_string(engine.plan_shadow() != nullptr) +
            ", passes=" + std::to_string(rec1.passes) + ")");
  check(rec1.planner_comparison.active && rec1.planner_comparison.new_choice.empty() &&
            !rec1.planner_comparison.agrees.has_value() &&
            rec1.planner_comparison.status == "unavailable",
        "PlanShadow::end without measured SpeedTable samples publishes unavailable (status=" +
            rec1.planner_comparison.status + ")");

  // Now simulate a mid-pass shadow generation bump via Engine::advance_shadow_version() during prefill().
  g_shadow_bump_on_prefill = true;
  std::vector<int32_t> prompt2 = engine.tokenizer().encode("Another distinct prompt for shadow bump.");
  if (prompt2.size() > 12) prompt2.resize(12);
  if (prompt2.size() < 12) prompt2.resize(12, 2);
  if (prompt2[0] == prompt[0]) prompt2[0] = (prompt[0] == 1 ? 2 : 1);
  GenerateRequest rq2;
  rq2.prompt = prompt2;
  rq2.max_new_tokens = 2;
  rq2.ignore_eos = true;
  GenerateResult res2;
  const int rc2 = generate(s, rq2, [](std::string_view, const int32_t*, int) { return true; }, &res2, &err);
  const auto rec2 = engine.plan_shadow() ? engine.plan_shadow()->last() : PlanRecord{};
  check(rc2 == 0 && rec2.planner_comparison.status == "unavailable",
        "mid-pass Engine::advance_shadow_version discards stale timings cleanly (rc2=" + std::to_string(rc2) +
            ", err=" + err + ", status=" + rec2.planner_comparison.status + ")");

  g_shadow_engine = nullptr;
  g_shadow_cpu = nullptr;
  flyx_test_delegate(nullptr);
}

int g_9c_zero_next_ready = 0;

int shadow_9c_ready(flyx_seq* s) {
  if (g_9c_zero_next_ready > 0) {
    --g_9c_zero_next_ready;
    return 0;
  }
  return g_shadow_cpu && g_shadow_cpu->ready ? g_shadow_cpu->ready(s) : 1;
}

int shadow_9c_prefill(flyx_plan* p, flyx_seq* s, const int32_t* toks, int32_t n,
                       const flyx_gen_params* gp) {
  ++g_shadow_prefill_calls;
  const int rc = g_shadow_cpu->prefill(p, s, toks, n, gp);
  // The device reports busy once per launched pass, so advance(false) observes
  // Progress::kBusy and every shadow pass completes through the async pending
  // path (pending_shadow_pass_ -> complete_pending_shadow_pass()).
  g_9c_zero_next_ready = 1;
  return rc;
}

// Real Generation::advance(false) regression: drives a Generation directly in
// a loop calling advance(/*wait=*/false) with FLYX_USE_NEW_PLANNER=1 and
// api.ready returning 0 on pass boundaries, exercising pending_shadow_pass_
// across multiple passes and finish_prefill().
void test_shadow_advance_no_wait_pending_passes(const char* /*model*/, const flyx_backend_api* cpu) {
  ShadowEnvGuard env_guard(env::kUseNewPlanner, "1");
  ShadowTestFixture fx;
  init_shadow_fixture(fx, "advance-async", 64, 8, "test_gpu");
  g_shadow_cpu = cpu;
  g_shadow_engine = nullptr;
  g_shadow_prefill_calls = 0;
  g_shadow_ready_polls_pending = 0;
  g_shadow_async_polls = 0;
  g_shadow_bump_on_prefill = false;
  g_9c_zero_next_ready = 0;

  auto delegated = *cpu;
  delegated.name = "test_gpu";
  delegated.probe = shadow_hook_probe;
  delegated.device_stats = shadow_hook_device_stats;
  delegated.memory = shadow_hook_memory;
  delegated.opened_placement = shadow_hook_opened_placement;
  delegated.plan_facts = shadow_hook_plan_facts;
  delegated.estimate_load = shadow_hook_estimate_load;
  delegated.host_pinned = shadow_hook_host_pinned;
  delegated.host_copy_rate = shadow_hook_host_copy_rate;
  delegated.link_rate = shadow_hook_link_rate;
  delegated.prefill = shadow_9c_prefill;
  delegated.ready = shadow_9c_ready;
  flyx_test_delegate(&delegated);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 64;
  eo.prefill_chunk = 8;
  eo.plan_shadow = true;
  eo.speculative = false;

  Engine engine;
  engine.set_speed_table_for_test(fx.speed, fx.stage_kernels);
  std::string err;
  if (!engine.load(fx.model_path, eo, &err)) {
    flyx_test_delegate(nullptr);
    check(false, "load engine for advance(false) shadow test: " + err);
    return;
  }

  std::vector<int32_t> prompt = engine.tokenizer().encode("The quick brown fox jumps over the lazy dog.");
  if (prompt.size() > 20) prompt.resize(20);
  if (prompt.size() < 20) prompt.resize(20, 1);

  Session s(&engine);
  if (!s.init(&err)) {
    flyx_test_delegate(nullptr);
    check(false, "session init for advance(false) shadow test: " + err);
    return;
  }
  // Reset after load: the load's own warm-up prefills already ran.
  g_shadow_prefill_calls = 0;

  // Part 1+2: drive advance(false) to completion; kBusy must occur during
  // prefill and every pass must publish through the async pending path.
  bool saw_busy = false;
  {
    GenerateRequest rq;
    rq.prompt = prompt;
    rq.max_new_tokens = 2;
    rq.ignore_eos = true;
    Generation gen(&s, rq, [](std::string_view, const int32_t*, int) { return true; });
    int steps = 0;
    for (; !gen.done() && steps < 100000; ++steps) {
      if (gen.advance(false) == Generation::Progress::kBusy) saw_busy = true;
    }
    check(gen.done() && !gen.failed(), "advance(false) loop runs the request to done (err=" + gen.error() + ")");
    check(saw_busy, "advance(false) returns Progress::kBusy while the device works a prefill pass");
    check(g_shadow_prefill_calls == 3, "all three prefill passes launched (calls=" +
                                           std::to_string(g_shadow_prefill_calls) + ")");
  }
  const auto rec1 = engine.plan_shadow() ? engine.plan_shadow()->last() : PlanRecord{};
  check(rec1.passes == 3, "all passes captured through the async pending path (passes=" +
                              std::to_string(rec1.passes) + ")");
  check(rec1.planner_comparison.active &&
            !rec1.planner_comparison.agrees.has_value() && rec1.planner_comparison.status == "unavailable",
        "async pending passes publish unavailable absent measurements (status=" +
            rec1.planner_comparison.status + ")");

  // Part 3: bumping the shadow generation while a pass is pending discards
  // the timing cleanly and publishes unavailable.
  {
    std::vector<int32_t> prompt2 = engine.tokenizer().encode("Another distinct prompt for shadow bump.");
    if (prompt2.size() > 12) prompt2.resize(12);
    if (prompt2.size() < 12) prompt2.resize(12, 2);
    if (prompt2[0] == prompt[0]) prompt2[0] = (prompt[0] == 1 ? 2 : 1);
    GenerateRequest rq2;
    rq2.prompt = prompt2;
    rq2.max_new_tokens = 2;
    rq2.ignore_eos = true;
    g_shadow_prefill_calls = 0;
    Generation gen(&s, rq2, [](std::string_view, const int32_t*, int) { return true; });
    int steps = 0;
    bool bumped = false;
    for (; !gen.done() && steps < 100000; ++steps) {
      (void)gen.advance(false);
      // The first launched pass is pending (wait=false always defers shadow
      // completion): bump now, before it completes.
      if (!bumped && g_shadow_prefill_calls >= 1) {
        engine.advance_shadow_version(false);
        bumped = true;
      }
    }
    check(gen.done() && !gen.failed() && bumped, "bumped run completes (err=" + gen.error() + ")");
  }
  const auto rec2 = engine.plan_shadow() ? engine.plan_shadow()->last() : PlanRecord{};
  check(rec2.planner_comparison.status == "unavailable",
        "bump while pending discards timing: unavailable (status=" +
            rec2.planner_comparison.status + ")");

  g_shadow_engine = nullptr;
  g_shadow_cpu = nullptr;
  flyx_test_delegate(nullptr);
}

// Blocking #1 regression: with FLYX_USE_NEW_PLANNER unset (default-off),
// Generation::prefill and Engine::prefill_end / Engine::active_prefill_end MUST
// preserve 100% legacy pass and checkpoint geometry:
// 1. seq_limits is NOT called on every pass and does NOT cap normal prefill
//    submissions to seq_limits.max_rows when FLYX_USE_NEW_PLANNER is OFF.
// 2. When a prompt crosses a cut on an aligned backend, seq_limits governs only
//    snapshot retention (max_snap_lag), still submitting the full legacy pass width.
// 3. Engine::prefill_end preserves exact legacy base-grid geometry for a narrower
//    sequence on a widened base grid (including the loan path when widened).
std::vector<int32_t> g_default_off_prefill_rows;
int g_default_off_seq_limits_calls = 0;
int32_t g_default_off_seq_max_rows = 8;
int32_t g_default_off_seq_max_snap_lag = 1024;
int32_t g_default_off_align = 1;

int32_t default_off_prefill_align(flyx_bmodel*) { return g_default_off_align; }

int default_off_seq_limits(flyx_seq*, flyx_seq_limits* out) {
  ++g_default_off_seq_limits_calls;
  out->max_rows = g_default_off_seq_max_rows;
  out->max_snap_lag = g_default_off_seq_max_snap_lag;
  return 0;
}

int default_off_prefill(flyx_plan* p, flyx_seq* s, const int32_t* toks, int32_t n, const flyx_gen_params* gp) {
  g_default_off_prefill_rows.push_back(n);
  return g_shadow_cpu->prefill(p, s, toks, n, gp);
}
// The unified path's text passes (prefill_ex, ABI 112's return_to_decode).
int default_off_prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* gp) {
  g_default_off_prefill_rows.push_back(in->n);
  return g_shadow_cpu->prefill_ex(p, s, in, gp);
}

void test_default_off_prefill_and_loan_geometry(const char* model, const flyx_backend_api* cpu) {
  ShadowEnvGuard env_off(env::kUseNewPlanner, nullptr);
  g_shadow_cpu = cpu;
  g_default_off_prefill_rows.clear();
  g_default_off_seq_limits_calls = 0;
  g_default_off_seq_max_rows = 8;
  g_default_off_seq_max_snap_lag = 1024;
  g_default_off_align = 1;

  auto delegated = *cpu;
  delegated.seq_limits = default_off_seq_limits;
  delegated.prefill = default_off_prefill;
  delegated.prefill_ex = default_off_prefill_ex;
  flyx_test_delegate(&delegated);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 128;
  eo.prefill_chunk = 32;
  eo.speculative = false;
  eo.plan_shadow = false;

  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) {
    flyx_test_delegate(nullptr);
    check(false, "default-off load engine: " + err);
    return;
  }

  Session s(&engine);
  if (!s.init(&err)) {
    flyx_test_delegate(nullptr);
    check(false, "default-off session init: " + err);
    return;
  }

  // Reset counters after load/init so we observe only Generation::prefill.
  g_default_off_prefill_rows.clear();
  g_default_off_seq_limits_calls = 0;

  // Part 1: 40-token prompt with prefill_chunk=32 and seq_limits.max_rows=8.
  // Default-off legacy geometry MUST submit [32, 8] (NOT [8, 8, 8, 8, 8]!) and
  // MUST NOT call seq_limits when no message cut is crossed.
  std::vector<int32_t> prompt(40, 1);
  GenerateRequest rq;
  rq.prompt = prompt;
  rq.max_new_tokens = 1;
  rq.ignore_eos = true;
  GenerateResult res;
  const int rc = generate(s, rq, [](std::string_view, const int32_t*, int) { return true; }, &res, &err);
  check(rc == 0, "default-off 40-token prompt generates cleanly (err=" + err + ")");
  check(g_default_off_prefill_rows == std::vector<int32_t>({32, 8}),
        "default-off normal prefill submits exact legacy [32, 8], never capped by seq_limits.max_rows=8");
  check(g_default_off_seq_limits_calls == 0,
        "default-off prefill without cuts never calls seq_limits on every pass");

  // Part 2: Narrower pass cap (most=16) on Engine::prefill_end matches exact
  // legacy calculation with FLYX_USE_NEW_PLANNER unset.
  check(engine.prefill_end(0, 40, 40, 16) == 16 && engine.prefill_end(0, 40, 40, 32) == 32 &&
            engine.prefill_end(0, 40, 40, 0) == 32,
        "default-off Engine::prefill_end matches legacy geometry");

  // Part 3: Cut inside pass with aligned backend (n=24, align=16, cut=16 ->
  // end/align*align == 16 == c): seq_limits governs only snapshot retention
  // (max_snap_lag), still submitting the full legacy 24-row pass!
  g_default_off_align = 16;
  delegated.prefill_align = default_off_prefill_align;
  flyx_test_delegate(&delegated);
  Engine engine_al;
  if (engine_al.load(model, eo, &err)) {
    Session s_al(&engine_al);
    if (s_al.init(&err)) {
      g_default_off_prefill_rows.clear();
      g_default_off_seq_limits_calls = 0;
      GenerateRequest rq_cut;
      rq_cut.prompt = std::vector<int32_t>(24, 2);
      rq_cut.checkpoints = {16};
      rq_cut.max_new_tokens = 1;
      rq_cut.ignore_eos = true;
      GenerateResult res_cut;
      const int rc_cut =
          generate(s_al, rq_cut, [](std::string_view, const int32_t*, int) { return true; }, &res_cut, &err);
      check(rc_cut == 0, "default-off aligned cut prompt generates cleanly (err=" + err + ")");
      check(g_default_off_prefill_rows == std::vector<int32_t>({24}),
            "default-off aligned cut crosses at 16 and submits full legacy 24-row pass despite seq_limits.max_rows=8");
      check(g_default_off_seq_limits_calls == 1,
            "default-off aligned cut consults seq_limits once for max_snap_lag only");
    } else {
      check(false, "default-off aligned session init: " + err);
    }
  } else {
    check(false, "default-off aligned engine load: " + err);
  }

  g_shadow_cpu = nullptr;
  flyx_test_delegate(nullptr);
}

// ABI 112 flyx_prefill_input::return_to_decode, as Generation::prefill submits each text pass: only the prompt's last
// pass says the plan returns to decode after it (prefill_only's too, which does not sample), every earlier pass, a
// pass of a request cancelled or failed before its end, and the engine's own probes at load say not; the unified
// path's passes give the same tokens through prefill_ex as through prefill().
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
  ShadowEnvGuard env_off(env::kUseNewPlanner, nullptr);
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
  eo.plan_shadow = false;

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
  std::vector<int32_t> via_ex;
  {
    Session s(&engine);
    check(s.init(&err), "return_to_decode: session init: " + err);
    GenerateRequest rq;
    rq.prompt = prompt_of(100, 1);
    rq.max_new_tokens = 4;
    rq.ignore_eos = true;
    GenerateResult res;
    check(run(s, rq, &res, &via_ex) == 0, "return_to_decode: 3+ pass prompt generates");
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
  // 5. The same prompt through prefill() (a text-only backend: no prefill_ex) gives the same tokens.
  {
    auto text_only = delegated;
    text_only.prefill_ex = nullptr;
    flyx_test_delegate(&text_only);
    Engine plain;
    if (!plain.load(model, eo, &err)) {
      check(false, "return_to_decode: load text-only engine: " + err);
    } else {
      Session s(&plain);
      check(s.init(&err), "return_to_decode: text-only session init: " + err);
      GenerateRequest rq;
      rq.prompt = prompt_of(100, 1);
      rq.max_new_tokens = 4;
      rq.ignore_eos = true;
      GenerateResult res;
      std::vector<int32_t> via_prefill;
      check(run(s, rq, &res, &via_prefill) == 0, "return_to_decode: text-only engine generates");
      check(!g_rtd_passes.empty() && std::all_of(g_rtd_passes.begin(), g_rtd_passes.end(),
                                                 [](const ReturnPass& r) { return r.return_to_decode < 0; }),
            "return_to_decode: a text-only backend's passes go through prefill() " + rtd_trace());
      check(!via_ex.empty() && via_prefill == via_ex,
            "return_to_decode: prefill_ex and prefill() passes give the same tokens");
    }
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
  ShadowEnvGuard env_off(env::kUseNewPlanner, nullptr);
  g_rb_cpu = cpu;
  auto delegated = *cpu;
  delegated.replay_head = rb_replay_head;
  flyx_test_delegate(&delegated);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 256;
  eo.prefill_chunk = 32;
  eo.speculative = false;
  eo.plan_shadow = false;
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

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc != 2) {
    std::fprintf(stderr, "usage: generation_test TINY.flyx\n");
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
  test_first_long_pass();
  test_while_sole_generation();
  test_trailing_round_not_launched(argv[1], cpu);
  test_opening_single_token_grammar_mask(argv[1], cpu);
  test_shadow_pass_capture_end_to_end(argv[1], cpu);
  test_shadow_advance_no_wait_pending_passes(argv[1], cpu);
  test_default_off_prefill_and_loan_geometry(argv[1], cpu);
  test_return_to_decode_last_pass_only(argv[1], cpu);
  test_replay_binds_own_decode_plan(argv[1], cpu);
  return flyx::test::finish("generation_test");
}
