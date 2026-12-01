// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Regression tests for Generation and Session edge cases:
// 1. Grammar rollback near max_ctx must not launch a speculative round past flyx_room(at, max_ctx).
// 2. Failed Session::prepare() (rewind error) must reset device and host session state cleanly.
// 3. Session::tokenize() must not match an empty history_text_ against every subsequent prompt.
// 4. A backend error taking a round tail's end checkpoint fails a prefill-only request.
// 5. A state an aligned backend keeps inside a longer pass never restarts a round's rows or fewer of its prompt.
// 6. A launch refused with a round still in flight: the request fails, its round is read and the session is reset, so
//    that its next request runs as on a new session (a backend that refuses to reset a sequence with a round unread).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/exec/prefill_passes.h"
#include "core/grammar/grammar.h"
#include "core/session/session.h"
#include "nlohmann/json.hpp"
#include "tests/common/check.h"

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

// A backend that refuses a rewind, a restore or a checkpoint while a round (or the entry of a prefill or a head replay
// that samples) is unread, on the CPU one (the CUDA backend's rule for a checkpoint; its rewind and restore wait for
// such rounds and drop them); and the g_refuse_launch-th launch is refused.
std::map<flyx_seq*, int> g_unread;
int g_launches = 0, g_refuse_launch = -1;
std::string g_hook_error;

const char* idle_error() { return g_hook_error.empty() ? g_cpu->last_error() : g_hook_error.c_str(); }
bool refused_busy(flyx_seq* s) {
  g_hook_error.clear();
  if (g_unread[s] <= 0) return false;
  g_hook_error = "rounds still in flight";
  return true;
}
int idle_prefill(flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
  g_hook_error.clear();
  const int rc = g_cpu->prefill(p, s, t, n, g);
  if (rc == 0 && g) ++g_unread[s];
  return rc;
}
int idle_prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* g) {
  g_hook_error.clear();
  const int rc = g_cpu->prefill_ex(p, s, in, g);
  if (rc == 0 && g) ++g_unread[s];
  return rc;
}
int idle_replay(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  g_hook_error.clear();
  const int rc = g_cpu->replay_head(p, s, g);
  if (rc == 0 && g) ++g_unread[s];
  return rc;
}
int idle_launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  g_hook_error.clear();
  if (++g_launches == g_refuse_launch) {
    g_hook_error = "launch refused (test)";
    return -1;
  }
  const int rc = g_cpu->launch(p, s, g);
  if (rc == 0) ++g_unread[s];
  return rc;
}
int idle_read(flyx_seq* s, flyx_round_result* r) {
  g_hook_error.clear();
  const int rc = g_cpu->read(s, r);
  if (rc == 0) --g_unread[s];
  return rc;
}
int idle_rewind(flyx_seq* s, int32_t pos, int32_t anchor) {
  return refused_busy(s) ? -1 : g_cpu->rewind(s, pos, anchor);
}
int idle_restore(flyx_seq* s, int32_t c, int32_t anchor) {
  return refused_busy(s) ? -1 : g_cpu->restore(s, c, anchor);
}
int idle_checkpoint(flyx_seq* s, int32_t c) { return refused_busy(s) ? -1 : g_cpu->checkpoint(s, c); }

void test_launch_refused_with_round_in_flight(const char* model, const flyx_backend_api* cpu) {
  g_cpu = cpu;
  g_unread.clear();
  g_launches = 0;
  g_refuse_launch = -1;
  auto delegated = *cpu;
  delegated.prefill = idle_prefill;
  delegated.launch = idle_launch;
  delegated.read = idle_read;
  delegated.rewind = idle_rewind;
  delegated.restore = idle_restore;
  delegated.checkpoint = idle_checkpoint;
  delegated.last_error = idle_error;
  if (cpu->prefill_ex) delegated.prefill_ex = idle_prefill_ex;
  if (cpu->replay_head) delegated.replay_head = idle_replay;
  flyx_test_delegate(&delegated);
  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 128;
  eo.speculative = false;
  Engine engine;
  std::string err;
  if (!engine.load(model, eo, &err)) return check(false, "load engine for the refused launch test: " + err);
  const auto prompt = engine.tokenizer().encode("The quick brown fox jumps over the lazy dog.");
  GenerateRequest rq;
  rq.prompt = prompt;
  rq.max_new_tokens = 6;
  rq.ignore_eos = true;
  auto run = [&](Session& s, std::vector<int32_t>* tokens, GenerateResult* res, std::string* why) {
    return generate(s, rq, [&](std::string_view, const int32_t* t, int nt) {
      tokens->insert(tokens->end(), t, t + nt);
      return true;
    }, res, why);
  };
  Session s(&engine), fresh(&engine);
  if (!s.init(&err) || !fresh.init(&err)) return check(false, "sessions: " + err);
  // Plain decoding keeps two rounds in flight: the second launch, with the first unread, refused.
  g_launches = 0;
  g_refuse_launch = 2;
  std::vector<int32_t> failed, again, want;
  GenerateResult r1, r2, rf;
  std::string why1, why2, whyf;
  const int rc1 = run(s, &failed, &r1, &why1);
  g_refuse_launch = -1;
  check(rc1 != 0 && why1.rfind("launch:", 0) == 0 && g_unread[s.seq()] == 0,
        "a launch refused with a round in flight fails the request, its round read (" + why1 + "; " +
            std::to_string(g_unread[s.seq()]) + " unread)");
  const int rc2 = run(s, &again, &r2, &why2);
  const int rcf = run(fresh, &want, &rf, &whyf);
  check(rc2 == 0 && rcf == 0 && r2.usage.reused_tokens == 0 && !want.empty() && again == want,
        "the session's next request then runs as on a new session (" + why2 + whyf + ")");
  flyx_test_delegate(cpu);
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

// A thinking budget (GenerateRequest::thinking_budget): the reply thinks that many tokens and then writes the closing
// marker, with a drafter as without one (the budget is held as a grammar is: a speculative round gives plain
// decoding's tokens).  The markers here are ordinary words, so the model writes them only when made to.
void test_thinking_budget(const char* model, const flyx_backend_api* cpu) {
  g_cpu = cpu;
  flyx_test_delegate(cpu);
  constexpr int kBudget = 9, kReply = 40;
  // A reply from `prompt`: under the budget (budget >= 0) or none; its tokens.
  auto run = [&](bool speculative, const std::vector<int32_t>* prompt, int budget, int max_new,
                 std::vector<int32_t>* out, std::vector<int32_t>* base, std::vector<int32_t>* close) {
    EngineOptions eo;
    eo.backend = "test-host-kv";
    eo.max_ctx = 160;
    eo.speculative = speculative;
    if (speculative) eo.drafter = "mtp";
    Engine engine;
    std::string err;
    if (!engine.load(model, eo, &err)) return check(false, "load engine for the thinking budget: " + err), false;
    Session s(&engine);
    if (!s.init(&err)) return check(false, "session init: " + err), false;
    GenerateRequest rq;
    if (prompt) {
      rq.prompt = *prompt;
    } else {
      for (int k = 0; k < 3; ++k) {
        const auto ids = engine.tokenizer().encode("one two three four five six seven eight ");
        rq.prompt.insert(rq.prompt.end(), ids.begin(), ids.end());
      }
    }
    if (base) *base = rq.prompt;
    rq.max_new_tokens = max_new;
    rq.ignore_eos = true;
    rq.thinking_budget = budget;
    rq.thinking_open = engine.tokenizer().encode(" open");
    rq.thinking_close = engine.tokenizer().encode(" lighthouse harbor");
    if (close) *close = rq.thinking_close;
    rq.thinking_inside = true;
    GenerateResult res;
    if (generate(s, rq, [](std::string_view, const int32_t*, int) { return true; }, &res, &err) != 0)
      return check(false, "generate: " + err), false;
    // The reply: the tokens after the prompt (a drafter's session may hold a round's past the reply's end).
    const auto from = s.tokens().begin() + long(rq.prompt.size());
    *out = std::vector<int32_t>(from, from + res.usage.new_tokens);
    return true;
  };
  std::vector<int32_t> plain, spec, base, close;
  if (!run(false, nullptr, kBudget, kReply, &plain, &base, &close) ||
      !run(true, nullptr, kBudget, kReply, &spec, nullptr, nullptr))
    return;
  const size_t marked = kBudget + close.size();
  const bool at_budget = plain.size() > marked && std::equal(close.begin(), close.end(), plain.begin() + kBudget);
  check(at_budget, "the closing marker written right after the " + std::to_string(kBudget) + " tokens of the budget");
  size_t differ = 0;
  while (differ < spec.size() && differ < plain.size() && spec[differ] == plain[differ]) ++differ;
  std::string around;
  for (size_t k = differ > 2 ? differ - 2 : 0; k < std::min(plain.size(), differ + 3); ++k)
    around += " " + std::to_string(plain[k]) + "/" + (k < spec.size() ? std::to_string(spec[k]) : "-");
  check(spec == plain, "a drafter's reply under a thinking budget is plain decoding's (" +
                           std::to_string(spec.size()) + " and " + std::to_string(plain.size()) +
                           " tokens; first difference at " + std::to_string(differ) + ", plain/drafted:" + around + ")");
  if (!at_budget) return;
  // After the marker the reply goes on as the model would from it: what follows the prompt, the thought and the
  // marker with no budget (two rounds in flight must not write a second marker, nor drop a token).
  std::vector<int32_t> head = base, after;
  head.insert(head.end(), plain.begin(), plain.begin() + long(marked));
  if (!run(false, &head, -1, kReply - int(marked), &after, nullptr, nullptr)) return;
  const std::vector<int32_t> tail(plain.begin() + long(marked), plain.end());
  check(tail == after, "after the marker, the model's own continuation (" + std::to_string(tail.size()) +
                           " tokens against " + std::to_string(after.size()) + ")");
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
    check(standalone.capacity() == options.max_ctx && bounded.capacity() == 5120 && plan.size.host == 0 &&
              collect(standalone) == collect(bounded), "full and bounded cpu_ref generate identical token IDs");
  }
  rq.max_new_tokens = 6144 - int(rq.prompt.size());
  check(request_capacity(e, rq) == 7168, "exact half-step retains one aligned headroom allowance");
  ++rq.max_new_tokens;
  check(request_capacity(e, rq) == 9216, "one logical position over the half-step advances to the next tier");
  rq.max_new_tokens = INT32_MAX;
  check(request_capacity(e, rq) == options.max_ctx, "wide prompt plus limit arithmetic saturates at model context");
  rq.prefill_only = true;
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

// first_long_pass against every split: for each chunk of 17 to 160 rows and up to 700 rows, it gives a first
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
      if (first_long_pass(r, chunk) != (r > 0 && fits[size_t(r)] ? longest : 0) && wrong++ == 0)
        first_wrong = std::to_string(r) + " rows in passes of " + std::to_string(chunk) + ": " +
                      std::to_string(first_long_pass(r, chunk)) + ", not " + std::to_string(longest);
    }
  }
  check(wrong == 0 && first_long_pass(33, 32) == 0 && first_long_pass(65, 32) == 31 &&
            first_long_pass(34, 32) == 17 && first_long_pass(140, 128) == 123 &&
            first_long_pass(16, 128) == 0 && first_long_pass(40, 16) == 0,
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
  test_launch_refused_with_round_in_flight(argv[1], cpu);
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
  return flyx::test::finish("generation_test");
}
