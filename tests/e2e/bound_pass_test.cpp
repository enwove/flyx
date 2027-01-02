// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A short prompt in a session whose decode layout is bound runs its pass on that layout (Generation's
// unified_bound_prefill_pass, UnifiedPlanner::bound_decode_pass), end to end: MoE models whose decode layouts leave
// experts in host memory, a session that answered a prompt and then gets others.  With EngineOptions::bound_pass_rows
// those publish nothing (no prompt layout, no decode layout after it), their rounds replay the session's graphs, and
// every token is the one a fresh session gives it, greedy and sampled, and the one of bound_pass_rows=0, where each
// prompt publishes its own layout.  The session's bytes count the workspace it keeps, and the decode layout kept after
// each such prompt (UnifiedPlanner::keep_decode_layout) serves the rounds that follow: none solves a decode layout.  A
// decode layout that keeps experts in pageable host memory takes such a prompt too, its pass staging the ones its rows
// route to as the rounds do, with the tokens of a prompt that publishes its own layout and streams every one of them.
// A prompt of exactly the rows the sequence keeps room for (flyx_seq_limits' bound_rows) runs on the bound layout and
// one of a row more does not; so does a prompt that extends the last (its pass from the reused prefix), with the MTP
// sidecar drafting, and two sessions taking turns, each reply bound_pass_rows=0's.  A new session's first short prompt
// joins the bound layout (UnifiedPlanner::join_bound_decode: one publish of its own objects, no weight moved), a
// session of the load's capacity and one of what its request asks, with the tokens of a fresh load's first prompt.  A
// prompt wider than the load's own pass (no prefill_chunk given) runs there as one pass of the bound plan in its
// sequence's own row buffers, in two sessions, with the tokens of a load whose prompts publish their own layouts in
// passes of those rows.
//
//   bound_pass_test <qwen4exp dir> <nemochonk dir>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/session/session.h"
#include "tests/common/check.h"
#include "tests/common/shared_rounds.h"
#include "tests/common/stderr_capture.h"
#include "tests/e2e/e2e_common.h"

using namespace flyx;
using flyx::test::check;
using flyx::test::require;
using flyx::test::same_tokens;

namespace {

struct Model {
  std::string file, name;
  int experts;  // the most of a layer's experts its decode layout keeps on the device
};

// `bound_rows`: EngineOptions::bound_pass_rows, the room every session keeps for a prompt pass on its bound layout.
EngineOptions options(int bound_rows, bool cache, int experts, const std::string& more,
                      const std::string& sidecar = "") {
  EngineOptions o;
  o.backend = "cuda";
  o.bound_pass_rows = bound_rows;
  o.backend_options = std::string(cache ? "" : "expert_cache=0") + more;
  if (!o.backend_options.empty() && o.backend_options.front() == ',') o.backend_options.erase(0, 1);
  o.prefill_chunk = 64;
  o.max_ctx = 512;
  o.decode_experts = experts;
  o.drafter = sidecar.empty() ? "none" : "mtp";
  if (!sidecar.empty()) o.drafter_files = {sidecar};
  o.adaptive = false;
  o.adaptive_given = true;
  o.verbose = 1;
  return o;
}

GenerateRequest request(const std::vector<int32_t>& prompt, int n, bool sampled) {
  GenerateRequest r;
  r.prompt = prompt;
  r.max_new_tokens = n;
  r.ignore_eos = true;
  if (sampled) {
    r.sampling.temperature = 0.8f;
    r.sampling.top_p = 0.9f;
    r.sampling.seed = 4242;
  }
  return r;
}

std::vector<int32_t> reply(Session& s, const GenerateRequest& r) {
  std::string err;
  std::vector<int32_t> tokens;
  GenerateResult res{};
  const int rc = generate(s, r,
                          [&](std::string_view, const int32_t* ids, int count) {
                            tokens.insert(tokens.end(), ids, ids + count);
                            return true;
                          },
                          &res, &err);
  require(rc == 0, "generate: " + err);
  return tokens;
}

size_t count(const std::string& text, const std::string& key) {
  size_t n = 0;
  for (size_t at = text.find(key); at != std::string::npos; at = text.find(key, at + key.size())) ++n;
  return n;
}

// One load: a session answers a prompt, then four more of its length, none sharing a prefix with another: the last
// two (greedy, sampled) between the log's markers.  A round's graph is keyed by its head's way, so the two before
// them are greedy and sampled too: both ways are captured before the markers.  (The second one's rounds may capture
// graphs again: those the first one's rounds ran were captured before its publishes.)  Fresh sessions answer the last
// two again, each first prompt joining the bound decode layout.
struct Run {
  std::vector<int32_t> reused_greedy, reused_sampled, fresh_greedy, fresh_sampled;
  uint64_t session_bytes = 0, epoch_before = 0, epoch_after = 0;
  size_t publishes = 0, bound_passes = 0, graphs = 0;  // in the short prompts' part of the log
  size_t staged_passes = 0;  // of those bound passes, the ones that staged pageable experts
  // The planner's decode layouts missed in its cache from the second prompt on (each one solved), and the layout it
  // kept last with the rounds that ran on it.
  uint64_t decode_misses = 0;
  plan::KeptDecodeRent kept;
  // The whole log: the generation's passes on the bound layout, and the backend's that carved their workspace in the
  // sequence's own memory (close_model's line; -1 where it has none).
  size_t bound_passes_all = 0;
  long long own_ws_passes = -1;
  // After the markers: the fresh sessions' first prompts that joined the bound layout.
  size_t fresh_joins = 0;
  // The decode layout the short prompts ran on: its experts read from host memory, pageable and pinned (the stage's
  // line at its publish; -1 where it has no pageable experts).
  int decode_pageable_experts = -1, decode_pinned_experts = -1;
};

constexpr const char* kBegin = "bound_pass_test: the short prompts begin\n";
constexpr const char* kEnd = "bound_pass_test: the short prompts end\n";

Run run(const Model& m, int bound_rows, bool cache, const std::string& what, const std::string& more = "",
        const std::string& sidecar = "") {
  const std::filesystem::path log_file =
      std::filesystem::temp_directory_path() /
      ("bound_pass_test_" + m.name + "_" + std::to_string(bound_rows) + (cache ? "_cache" : "") +
       (more.empty() ? "" : "_more") + (sidecar.empty() ? "" : "_mtp") + ".log");
  Run out;
  test::StderrCapture log(log_file);
  {
    auto e = std::make_unique<Engine>();
    std::string err;
    if (!e->load(m.file, options(bound_rows, cache, m.experts, more, sidecar), &err)) {
      log.finish();
      throw std::runtime_error(what + ": " + err);
    }
    out.session_bytes = e->session_bytes();
    const auto first = test::seeded_prompt(30, 10, 7, 150), second = test::seeded_prompt(30, 30, 11, 150),
               third = test::seeded_prompt(30, 50, 19, 150), greedy = test::seeded_prompt(30, 90, 13, 150),
               sampled = test::seeded_prompt(30, 70, 17, 150);
    Session s(e.get());
    require(s.init(&err), err);
    (void)reply(s, request(first, 16, false));
    const uint64_t misses = e->unified_planner().decode_layout_cache_misses();
    (void)reply(s, request(second, 16, false));
    (void)reply(s, request(third, 16, true));
    std::fflush(stderr);
    out.epoch_before = e->plan_allocator().epoch();
    std::fputs(kBegin, stderr);
    out.reused_greedy = reply(s, request(greedy, 16, false));
    out.reused_sampled = reply(s, request(sampled, 16, true));
    std::fputs(kEnd, stderr);
    std::fflush(stderr);
    out.epoch_after = e->plan_allocator().epoch();
    out.decode_misses = e->unified_planner().decode_layout_cache_misses() - misses;
    out.kept = e->unified_planner().kept_decode_rent();
    Session t(e.get()), u(e.get());
    require(t.init(&err) && u.init(&err), err);
    out.fresh_greedy = reply(t, request(greedy, 16, false));
    out.fresh_sampled = reply(u, request(sampled, 16, true));
  }
  const std::string text = log.finish();
  const size_t begin = text.find(kBegin), end = text.find(kEnd);
  require(begin != std::string::npos && end != std::string::npos, what + ": the log has the markers");
  const std::string part = text.substr(begin, end - begin);
  out.publishes = count(part, "paged publish (phase=");
  out.bound_passes = count(part, "on the bound decode layout: nothing solved or published");
  out.staged_passes = count(part, "nothing solved or published; pageable experts in ");
  out.graphs = count(part, "round graph (");
  out.bound_passes_all = count(text, "on the bound decode layout: nothing solved or published");
  out.fresh_joins = count(text.substr(end), "the session's objects published onto it");
  constexpr std::string_view kOwn = "prompt passes on the bound decode layout: ";
  if (const size_t at = text.find(kOwn); at != std::string::npos)
    out.own_ws_passes = std::atoll(text.c_str() + at + kOwn.size());
  constexpr std::string_view kStage = "experts read from host memory: ";
  if (const size_t at = text.rfind(kStage, begin); at != std::string::npos)
    (void)std::sscanf(text.c_str() + at + kStage.size(), "%d pageable, %d pinned", &out.decode_pageable_experts,
                      &out.decode_pinned_experts);
  return out;
}

void model_cases(const Model& m) {
  for (const bool cache : {false, true}) {
    const std::string what = m.name + (cache ? ", the decode expert cache on" : ", the cache off");
    const Run off = run(m, 0, cache, what + ", bound_pass_rows=0");
    const Run on = run(m, 64, cache, what + ", bound_pass_rows=64");
    std::printf("%s: the short prompts: %zu publishes and %zu graphs captured (bound_pass_rows=0: %zu and %zu), "
                "%zu passes on the bound layout; a session %.2f MiB (bound_pass_rows=0: %.2f MiB)\n",
                what.c_str(), on.publishes, on.graphs, off.publishes, off.graphs, on.bound_passes,
                double(on.session_bytes) / double(1 << 20), double(off.session_bytes) / double(1 << 20));
    check(same_tokens(on.reused_greedy, on.fresh_greedy) && same_tokens(on.reused_sampled, on.fresh_sampled),
          what + ": a short prompt on the bound decode layout gives a fresh session's tokens, greedy and sampled");
    check(same_tokens(on.reused_greedy, off.reused_greedy) && same_tokens(on.reused_sampled, off.reused_sampled),
          what + ": and the tokens of bound_pass_rows=0, which publishes its own layout");
    check(on.bound_passes == 2, what + ": both short prompts ran on the bound decode layout (" +
                                    std::to_string(on.bound_passes) + ")");
    check(on.publishes == 0 && on.epoch_after == on.epoch_before,
          what + ": the short prompts published nothing (" + std::to_string(on.publishes) + " publishes)");
    check(on.graphs == 0, what + ": their rounds replayed the session's graphs (" + std::to_string(on.graphs) +
                              " captured)");
    check(off.bound_passes == 0 && off.publishes > 0,
          what + ": bound_pass_rows=0: every prompt publishes its own layout (" + std::to_string(off.publishes) +
              " publishes)");
    check(on.session_bytes > off.session_bytes, what + ": a session's bytes count the workspace it keeps");
    check(on.own_ws_passes >= (long long)on.bound_passes_all && on.bound_passes_all >= 4 && off.own_ws_passes < 0,
          what + ": those passes carved their workspace in the sequence's own memory (" +
              std::to_string(on.own_ws_passes) + " of " + std::to_string(on.bound_passes_all) +
              "), and bound_pass_rows=0 keeps none");
    check(on.decode_misses == 0 && on.kept.layout_hash != 0 && on.kept.rounds > 0,
          what + ": the rounds after each such prompt ran on the decode layout kept for them, none solved (" +
              std::to_string(on.decode_misses) + " solved, " + std::to_string(on.kept.rounds) + " rounds kept)");
    check(on.fresh_joins == 2 && off.fresh_joins == 0 && same_tokens(on.fresh_greedy, off.fresh_greedy) &&
              same_tokens(on.fresh_sampled, off.fresh_sampled),
          what + ": the fresh sessions' first prompts joined the bound layout, with bound_pass_rows=0's tokens (" +
              std::to_string(on.fresh_joins) + " joined)");
  }
}

// A load of `bound_rows`: a session answers a prompt, then one of `rows` rows (-1: the rows its sequence keeps room
// for, seq_limits' bound_rows), one of a row more, and one that extends that last prompt and its reply by 20
// rows; each between the log's markers.  Where the rows it learns are not between a round's and a pass's, none.
struct LimitRun {
  int bound_rows = 0;
  bool ran = false;
  std::vector<std::vector<int32_t>> replies;
  std::vector<std::string> parts;  // the log of each prompt after the first
};

LimitRun limit_run(const Model& m, int bound_rows, int rows, const std::string& what) {
  const std::filesystem::path log_file = std::filesystem::temp_directory_path() /
                                         ("bound_pass_test_" + m.name + "_limit_" + std::to_string(bound_rows) +
                                          ".log");
  LimitRun out;
  test::StderrCapture log(log_file);
  {
    EngineOptions o = options(bound_rows, false, m.experts, "");
    o.prefill_chunk = 256;
    o.max_ctx = 1024;
    auto e = std::make_unique<Engine>();
    std::string err;
    if (!e->load(m.file, o, &err)) {
      log.finish();
      throw std::runtime_error(what + ": " + err);
    }
    Session s(e.get());
    require(s.init(&err), err);
    out.replies.push_back(reply(s, request(test::seeded_prompt(30, 10, 7, 150), 16, false)));
    out.bound_rows = rows >= 0 ? rows : e->pass_limits(s).bound_rows;
    out.ran = out.bound_rows > FLYX_MAX_ROWS && out.bound_rows < o.prefill_chunk;
    if (!out.ran) {
      log.finish();
      return out;
    }
    const auto at = test::seeded_prompt(out.bound_rows, 30, 11, 150);
    const auto past = test::seeded_prompt(out.bound_rows + 1, 90, 13, 150);
    for (const auto* p : {&at, &past}) {
      std::fputs("bound_pass_test: a prompt begins\n", stderr);
      out.replies.push_back(reply(s, request(*p, 16, false)));
    }
    std::vector<int32_t> longer = past;
    longer.insert(longer.end(), out.replies.back().begin(), out.replies.back().end());
    const auto more = test::seeded_prompt(20, 70, 17, 150);
    longer.insert(longer.end(), more.begin(), more.end());
    std::fputs("bound_pass_test: a prompt begins\n", stderr);
    out.replies.push_back(reply(s, request(longer, 16, true)));
    std::fputs("bound_pass_test: a prompt begins\n", stderr);
  }
  const std::string text = log.finish();
  constexpr std::string_view kMark = "bound_pass_test: a prompt begins\n";
  size_t at = text.find(kMark);
  while (at != std::string::npos) {
    const size_t next = text.find(kMark, at + kMark.size());
    if (next == std::string::npos) break;
    out.parts.push_back(text.substr(at, next - at));
    at = next;
  }
  require(out.parts.size() == 3, what + ": the log has the markers");
  return out;
}

// Generation runs a prompt on the bound decode layout where its rows are at most the sequence's bound_rows: exactly
// those rows run there, a row more publishes its own layout, and the pass of a prompt that extends the last starts at
// the reused prefix's end.
void limit_cases(const Model& m) {
  constexpr int kRoom = 100;  // more rows than a round's, fewer than a pass's (prefill_chunk 256)
  const std::string what = m.name + ", bound_pass_rows=" + std::to_string(kRoom);
  const LimitRun on = limit_run(m, kRoom, -1, what);
  std::printf("%s: a sequence keeps room for %d rows\n", what.c_str(), on.bound_rows);
  require(on.ran && on.bound_rows == kRoom, what + ": the sequence keeps room for the rows the load asks (" +
                                                std::to_string(on.bound_rows) + ")");
  const LimitRun off = limit_run(m, 0, on.bound_rows, what + ", bound_pass_rows=0");
  const std::string rows = std::to_string(on.bound_rows);
  bool same = on.replies.size() == off.replies.size();
  for (size_t i = 0; same && i < on.replies.size(); ++i) same = same_tokens(on.replies[i], off.replies[i]);
  check(same, what + ": every reply is bound_pass_rows=0's, greedy and sampled");
  const std::string bound_key = "on the bound decode layout: nothing solved or published";
  check(count(on.parts[0], "(rows=" + rows + ", pos=0) " + bound_key) == 1 &&
            count(on.parts[0], "paged publish (phase=") == 0,
        what + ": a prompt of " + rows + " rows, the sequence's bound_rows, ran on the bound decode layout");
  check(count(on.parts[1], bound_key) == 0 && count(on.parts[1], "paged publish (phase=") > 0,
        what + ": one of a row more published its own layout");
  check(count(on.parts[2], bound_key) == 1 && count(on.parts[2], "(rows=" + rows + ", pos=0)") == 0 &&
            count(on.parts[2], ", pos=0) " + bound_key) == 0,
        what + ": a prompt extending the last ran its pass from the reused prefix on the bound decode layout");
}

// With the MTP sidecar drafting, the short prompts run on the bound decode layout as plain decoding's do, and every
// reply is a fresh session's and bound_pass_rows=0's.
void drafter_cases(const Model& m, const std::string& sidecar) {
  const std::string what = m.name + ", the MTP sidecar drafting";
  const Run off = run(m, 0, false, what + ", bound_pass_rows=0", "", sidecar);
  const Run on = run(m, 64, false, what + ", bound_pass_rows=64", "", sidecar);
  std::printf("%s: the short prompts: %zu publishes (bound_pass_rows=0: %zu), %zu passes on the bound layout\n",
              what.c_str(), on.publishes, off.publishes, on.bound_passes);
  check(same_tokens(on.reused_greedy, on.fresh_greedy) && same_tokens(on.reused_sampled, on.fresh_sampled) &&
            same_tokens(on.reused_greedy, off.reused_greedy) && same_tokens(on.reused_sampled, off.reused_sampled),
        what + ": the tokens of a fresh session and of bound_pass_rows=0, greedy and sampled");
  check(on.bound_passes == 2 && on.publishes == 0,
        what + ": both short prompts ran on the bound decode layout, nothing published (" +
            std::to_string(on.bound_passes) + " passes, " + std::to_string(on.publishes) + " publishes)");
}

// Two sessions of one load take turns of two short prompts each, after a prompt each (the second session's joining the
// first's decode layout).  The decode layout bound serves both, so every prompt of a turn runs on it, the first of a
// turn walking it again for its session (bound already: nothing published), and none publishes a layout of its own.
// Every reply is bound_pass_rows=0's.
struct TurnsRun {
  std::vector<std::vector<int32_t>> replies;
  size_t bound_passes = 0, joins = 0, prompt_publishes = 0;
  std::string log;  // the engine's, of the turns
};

TurnsRun turns_run(const Model& m, int bound_rows, const std::string& what) {
  const std::filesystem::path log_file = std::filesystem::temp_directory_path() /
                                         ("bound_pass_test_" + m.name + "_turns_" + std::to_string(bound_rows) +
                                          ".log");
  TurnsRun out;
  test::StderrCapture log(log_file);
  {
    auto e = std::make_unique<Engine>();
    std::string err;
    if (!e->load(m.file, options(bound_rows, false, m.experts, ""), &err)) {
      log.finish();
      throw std::runtime_error(what + ": " + err);
    }
    Session a(e.get()), b(e.get());
    require(a.init(&err) && b.init(&err), err);
    out.replies.push_back(reply(a, request(test::seeded_prompt(30, 10, 7, 150), 16, false)));
    out.replies.push_back(reply(b, request(test::seeded_prompt(30, 20, 9, 150), 16, false)));
    std::fputs(kBegin, stderr);
    int seed = 0;
    for (int turn = 0; turn < 2; ++turn)
      for (Session* s : {&a, &b})
        for (int k = 0; k < 2; ++k) {
          ++seed;
          out.replies.push_back(reply(*s, request(test::seeded_prompt(30, 30 + 10 * seed, 11 + 2 * seed, 150), 16,
                                                  (seed & 1) != 0)));
        }
    std::fputs(kEnd, stderr);
  }
  const std::string text = log.finish();
  const size_t begin = text.find(kBegin), end = text.find(kEnd);
  require(begin != std::string::npos && end != std::string::npos, what + ": the log has the markers");
  const std::string part = text.substr(begin, end - begin);
  out.bound_passes = count(part, "on the bound decode layout: nothing solved or published");
  out.joins = count(part, "the session's objects published onto it");
  out.prompt_publishes = count(part, "paged publish (phase=0)");
  out.log = part;
  return out;
}

void two_session_cases(const Model& m) {
  const std::string what = m.name + ", two sessions taking turns";
  const TurnsRun off = turns_run(m, 0, what + ", bound_pass_rows=0");
  const TurnsRun on = turns_run(m, 64, what + ", bound_pass_rows=64");
  bool same = on.replies.size() == off.replies.size();
  for (size_t i = 0; same && i < on.replies.size(); ++i) same = same_tokens(on.replies[i], off.replies[i]);
  check(same, what + ": every reply is bound_pass_rows=0's, greedy and sampled");
  const bool on_bound = on.bound_passes + on.joins == 8 && on.prompt_publishes == 0;
  if (!on_bound) std::printf("%s, the engine's log of the turns:\n%s\n", what.c_str(), on.log.c_str());
  check(on_bound && off.bound_passes == 0,
        what + ": every prompt of the four turns ran on the bound decode layout (" + std::to_string(on.bound_passes) +
            " bound, " + std::to_string(on.joins) + " joined, " + std::to_string(on.prompt_publishes) +
            " prompt layouts)");
}

// A new session's first short prompt on a load whose decode layout another session's prompt left bound joins it
// (UnifiedPlanner::join_bound_decode): no prompt layout, one publish placing the session's own objects with every
// weight where it was, and the tokens of the same prompt as a fresh load's first, greedy and sampled.  The greedy
// prompt's session has the load's capacity, the sampled one's what its request asks (request_capacity: another K/V
// geometry, as a server sizes a request's session); with experts in host memory, and with the whole model on the
// device (the settled layout, whose publish keeps the weights where they are).
struct JoinRun {
  std::vector<std::vector<int32_t>> replies;
  size_t joins = 0, bound = 0, prompt_publishes = 0, decode_publishes = 0, weights_stay = 0, weights_moved = 0;
};

constexpr int kJoinCtx = 8192;  // past the 5120 positions a short request's session takes

JoinRun join_run(const Model& m, int experts, bool fresh_loads, const std::string& what) {
  const std::filesystem::path log_file =
      std::filesystem::temp_directory_path() / ("bound_pass_test_" + m.name + "_join_" + std::to_string(experts) +
                                                (fresh_loads ? "_fresh" : "") + ".log");
  JoinRun out;
  test::StderrCapture log(log_file);
  {
    std::string err;
    const auto load = [&] {
      auto e = std::make_unique<Engine>();
      EngineOptions o = options(64, false, experts, "");
      o.max_ctx = kJoinCtx;
      if (!e->load(m.file, o, &err)) throw std::runtime_error(what + ": " + err);
      return e;
    };
    const auto greedy = test::seeded_prompt(30, 90, 13, 150), sampled = test::seeded_prompt(30, 70, 17, 150);
    const auto open = [&](Engine& e, Session& s, bool sized) {
      if (!sized) return require(s.init(&err), what + ": " + err);
      const int capacity = request_capacity(e, request(sampled, 16, true));
      require(capacity < kJoinCtx, what + ": the sampled request asks less than the load's capacity");
      require(s.init(e.plan_for_capacity(capacity), &err), what + ": " + err);
    };
    try {
      if (fresh_loads) {
        for (const bool sized : {false, true}) {
          auto e = load();
          Session s(e.get());
          open(*e, s, sized);
          out.replies.push_back(reply(s, request(sized ? sampled : greedy, 16, sized)));
        }
      } else {
        auto e = load();
        Session a(e.get()), b(e.get()), c(e.get());
        open(*e, a, false);
        (void)reply(a, request(test::seeded_prompt(30, 10, 7, 150), 16, false));
        open(*e, b, false);
        open(*e, c, true);
        std::fflush(stderr);
        std::fputs(kBegin, stderr);
        out.replies.push_back(reply(b, request(greedy, 16, false)));
        out.replies.push_back(reply(c, request(sampled, 16, true)));
        std::fputs(kEnd, stderr);
        std::fflush(stderr);
      }
    } catch (...) {
      log.finish();
      throw;
    }
  }
  const std::string text = log.finish();
  if (fresh_loads) return out;
  const size_t begin = text.find(kBegin), end = text.find(kEnd);
  require(begin != std::string::npos && end != std::string::npos, what + ": the log has the markers");
  const std::string part = text.substr(begin, end - begin);
  out.joins = count(part, "the session's objects published onto it");
  out.bound = count(part, "on the bound decode layout: nothing solved or published");
  out.prompt_publishes = count(part, "paged publish (phase=0)");
  // Each decode publish: the weights it kept where they were (weights=stay), or the ones it relocated, promoted or
  // copied in.
  for (size_t at = part.find("paged publish (phase=1)"); at != std::string::npos;
       at = part.find("paged publish (phase=1)", at + 1)) {
    const std::string line = part.substr(at, part.find('\n', at) - at);
    ++out.decode_publishes;
    if (line.find(" weights=stay") != std::string::npos) ++out.weights_stay;
    if (line.find("promo=0(") == std::string::npos || line.find("reloc=0(") == std::string::npos ||
        line.find("stepC=0(") == std::string::npos)
      ++out.weights_moved;
  }
  return out;
}

void join_cases(const Model& m) {
  for (const int experts : {m.experts, -1}) {
    const std::string what = m.name + ", a new session joining the bound decode layout" +
                             (experts < 0 ? ", the whole model on the device" : ", experts in host memory");
    const JoinRun fresh = join_run(m, experts, true, what + ", fresh loads");
    const JoinRun on = join_run(m, experts, false, what);
    std::printf("%s: %zu joined, %zu bound, %zu prompt layouts, %zu decode publishes (%zu keeping the weights, %zu "
                "moving one)\n",
                what.c_str(), on.joins, on.bound, on.prompt_publishes, on.decode_publishes, on.weights_stay,
                on.weights_moved);
    check(on.replies.size() == 2 && fresh.replies.size() == 2 && same_tokens(on.replies[0], fresh.replies[0]) &&
              same_tokens(on.replies[1], fresh.replies[1]),
          what + ": a new session's first prompt gives a fresh load's tokens, greedy and sampled, the load's capacity "
                 "and what the request asks");
    check(on.joins == 2 && on.bound == 0 && on.prompt_publishes == 0 && on.decode_publishes == 2,
          what + ": both sessions' first prompts joined the bound layout, one publish each and no prompt layout (" +
              std::to_string(on.joins) + " joined, " + std::to_string(on.prompt_publishes) + " prompt layouts, " +
              std::to_string(on.decode_publishes) + " decode publishes)");
    check(on.weights_moved == 0 && (experts >= 0 || on.weights_stay == on.decode_publishes),
          what + ": no weight moved (" + std::to_string(on.weights_moved) + " publishes moved one, " +
              std::to_string(on.weights_stay) + " kept them)");
  }
}

// A decode layout with experts in pageable host memory (no pinned room for weights): its rounds stage the experts they
// route to, and a short prompt on it stages the ones its rows route to the same way (seq_limits' bound_rows; the
// planner prices it against the prompt's own layout, plan::price_bound_pass_stage), its GEMMs reading them through the
// group tables the stage points at.  Each short prompt runs on the bound layout and publishes nothing, and the tokens
// are a fresh session's and those of bound_pass_rows=0, where each prompt publishes its own layout and streams every
// pageable expert through its arena, greedy and sampled, with the decode expert cache on and off.  (Pinned experts
// beside pageable ones: the tiny Nano's 0.5 MiB of experts take whole 2 MiB granules of pinned room, so a pinned room
// holds all of the ones its decode layouts keep off the device or leaves its prompts none; NemoChonk Flash on a 96 GB
// card is that case, checked by its texts.)
void pageable_cases(const Model& m) {
  for (const bool cache : {false, true}) {
    const std::string what = m.name + ", experts off the device in pageable memory" +
                             (cache ? ", the decode expert cache on" : ", the cache off");
    const Run off = run(m, 0, cache, what + ", bound_pass_rows=0", ",pinned_host_mb=0");
    const Run on = run(m, 64, cache, what + ", bound_pass_rows=64", ",pinned_host_mb=0");
    std::printf("%s: the short prompts: %zu publishes (bound_pass_rows=0: %zu), %zu passes on the bound layout, %zu "
                "staging pageable experts; the decode layout's experts read from host memory: %d pageable, %d pinned\n",
                what.c_str(), on.publishes, off.publishes, on.bound_passes, on.staged_passes,
                on.decode_pageable_experts, on.decode_pinned_experts);
    check(same_tokens(on.reused_greedy, on.fresh_greedy) && same_tokens(on.reused_sampled, on.fresh_sampled) &&
              same_tokens(on.reused_greedy, off.reused_greedy) && same_tokens(on.reused_sampled, off.reused_sampled),
          what + ": the tokens of a fresh session and of bound_pass_rows=0, greedy and sampled");
    check(on.decode_pageable_experts > 0 && on.decode_pinned_experts == 0,
          what + ": the decode layout reads experts from pageable host memory, none pinned");
    check(on.bound_passes == 2 && on.staged_passes == 2 && on.publishes == 0,
          what + ": both short prompts ran on the bound layout, staging the pageable experts they route to (" +
              std::to_string(on.bound_passes) + " bound, " + std::to_string(on.staged_passes) + " staged, " +
              std::to_string(on.publishes) + " publishes)");
    check(off.bound_passes_all == 0 && off.publishes > 0,
          what + ": bound_pass_rows=0: every prompt publishes its own layout (" + std::to_string(off.publishes) +
              " publishes)");
  }
}

// A prompt wider than the load's own pass (no prefill_chunk given) on the bound decode layout: one pass of the bound
// plan (flyx_program::bound), in the row buffers its sequence keeps (flyx_seq_limits' bound_rows past the shared
// buffers' rows), nothing published.  Two sessions of one load, each after a short prompt, take one such prompt each,
// the greedy one and the sampled one, in their own buffers; the tokens are those of a load that keeps no such room and
// whose prompts publish their own layouts, each run as one pass of the same rows.
struct WideRun {
  std::vector<std::vector<int32_t>> replies;
  std::vector<std::string> parts;  // the log of each wide prompt
  int bound_rows = 0;
  double row_bufs_mib = -1.0;  // the sequence's row buffers for such a pass (close_model's line; -1: none)
};

constexpr int kWideRows = 1000, kWideRoom = 1024;

WideRun wide_run(const Model& m, int experts, int bound_rows, int chunk, const std::string& what) {
  const std::filesystem::path log_file =
      std::filesystem::temp_directory_path() /
      ("bound_pass_test_" + m.name + "_wide_" + std::to_string(experts) + "_" + std::to_string(bound_rows) + ".log");
  constexpr std::string_view kMark = "bound_pass_test: a wide prompt begins\n";
  WideRun out;
  test::StderrCapture log(log_file);
  {
    EngineOptions o = options(bound_rows, false, experts, "");
    o.prefill_chunk = chunk;
    o.max_ctx = 2048;
    auto e = std::make_unique<Engine>();
    std::string err;
    if (!e->load(m.file, o, &err)) {
      log.finish();
      throw std::runtime_error(what + ": " + err);
    }
    Session a(e.get()), b(e.get());
    require(a.init(&err) && b.init(&err), err);
    out.replies.push_back(reply(a, request(test::seeded_prompt(30, 10, 7, 150), 16, false)));
    out.replies.push_back(reply(b, request(test::seeded_prompt(30, 20, 9, 150), 16, false)));
    out.bound_rows = e->pass_limits(a).bound_rows;
    for (Session* s : {&a, &b}) {
      const bool sampled = s == &b;
      std::fputs(kMark.data(), stderr);
      out.replies.push_back(
          reply(*s, request(test::seeded_prompt(kWideRows, sampled ? 40 : 30, sampled ? 13 : 11, 150), 16, sampled)));
    }
    std::fputs(kMark.data(), stderr);
  }
  const std::string text = log.finish();
  for (size_t at = text.find(kMark); at != std::string::npos;) {
    const size_t next = text.find(kMark, at + kMark.size());
    if (next == std::string::npos) break;
    out.parts.push_back(text.substr(at, next - at));
    at = next;
  }
  require(out.parts.size() == 2, what + ": the log has the markers");
  constexpr std::string_view kBufs = "MiB of row buffers)";
  if (const size_t at = text.find(kBufs); at != std::string::npos) {
    const size_t open = text.rfind('(', at);
    if (open != std::string::npos) out.row_bufs_mib = std::atof(text.c_str() + open + 1);
  }
  return out;
}

void wide_cases(const Model& m) {
  for (const int experts : {-1, m.experts}) {
    const std::string what = m.name + ", a prompt wider than a pass of the load" +
                             (experts < 0 ? ", the whole model on the device" : ", experts in host memory");
    const WideRun off = wide_run(m, experts, 0, kWideRoom, what + ", bound_pass_rows=0");
    const WideRun on = wide_run(m, experts, kWideRoom, 0, what + ", bound_pass_rows=" + std::to_string(kWideRoom));
    const std::string rows = std::to_string(kWideRows);
    const std::string bound_key = "(rows=" + rows + ", pos=0) on the bound decode layout: nothing solved or published";
    const std::string own_key = "unified plan (rows=" + rows + ", pos=0): pass_rows=" + rows + " ";
    size_t bound = 0, own = 0, publishes = 0;
    for (const std::string& part : on.parts) {
      bound += count(part, bound_key);
      publishes += count(part, "paged publish (phase=");
    }
    for (const std::string& part : off.parts) own += count(part, own_key);
    std::printf("%s: a sequence keeps room for %d rows (%.2f MiB of row buffers); the wide prompts: %zu on the bound "
                "layout, %zu publishes (bound_pass_rows=0: %zu passes of %d rows on their own layouts)\n",
                what.c_str(), on.bound_rows, on.row_bufs_mib, bound, publishes, own, kWideRows);
    bool same = on.replies.size() == off.replies.size();
    for (size_t i = 0; same && i < on.replies.size(); ++i) same = same_tokens(on.replies[i], off.replies[i]);
    check(same, what + ": every reply is bound_pass_rows=0's, greedy and sampled");
    check(own == 2 && off.bound_rows == 0,
          what + ": bound_pass_rows=0: each wide prompt ran as one pass of " + rows + " rows on its own layout (" +
              std::to_string(own) + ")");
    check(on.bound_rows == kWideRoom && on.row_bufs_mib > 0.0,
          what + ": the sequence keeps room for " + std::to_string(kWideRoom) + " rows, its row buffers too (" +
              std::to_string(on.bound_rows) + " rows)");
    // With the whole model on the device every prompt the room takes runs there; with experts in host memory the
    // planner may price the prompt's own layout lower (its rows route to most of them), and the tokens are the same.
    if (experts < 0)
      check(bound == 2 && publishes == 0,
            what + ": both wide prompts ran on the bound decode layout as one pass each, nothing published (" +
                std::to_string(bound) + " bound, " + std::to_string(publishes) + " publishes)");
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: bound_pass_test <qwen4exp dir> <nemochonk dir>\n");
    return 2;
  }
  const std::string qwen = argv[1], nemo = argv[2];
  test::print_passes = true;
  try {
    const std::vector<Model> models = {
        {nemo + "/nemochonk-nano-MXFP4.gguf", "nemochonk_nano", 6},  // the passes copy their cold experts
        {qwen + "/qwen4_35b_q8.gguf", "qwen4_35b_q8", 24},           // gate and up apart: read in place
    };
    for (const Model& m : models) model_cases(m);
    pageable_cases(models[0]);
    limit_cases(models[0]);
    drafter_cases(models[0], nemo + "/mtp-nemochonk-nano-MXFP4.gguf");
    two_session_cases(models[0]);
    join_cases(models[0]);
    wide_cases(models[0]);
  } catch (const std::exception& e) {
    check(false, e.what());
  }
  return test::finish("bound_pass_test");
}
