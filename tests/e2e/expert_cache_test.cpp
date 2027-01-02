// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode expert cache end to end (backends/cuda/runtime/paged/expert_cache.h): MoE models whose decode layout may
// keep only a few experts of a layer on the device (EngineOptions::decode_experts), their rounds replacing them by the
// experts they route to.  Every token, every row of logits and every saved state is the one the model gives with all
// of its experts on the device: in replies, continued and edited conversations, sessions taking turns round by round,
// rounds of several sessions at once, rewinds, checkpoints, lookup rounds (wide ones too) and MTP rounds, with and
// without graphs and fused layers, and with residents whose only copy is the device's.  The backend's counters say that
// the rounds did replace experts (or, where a case turns the cache off, that none did).
// Latent experts also run with timely and late CPU answers for cache misses. A server's requests
// (the scheduler's sessions) publish about as many layouts as with every expert on the device.  A plain reply's
// rounds run from their graph, and so do an MTP reply's with the cache live.
//   expert_cache_test <qwen4exp dir> <gguf assets dir> <nemochonk dir> [<one model's name> [<its one case's options>]]
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/exec/scheduler.h"
#include "core/interfaces/options.h"
#include "core/session/session.h"
#include "tests/common/batched_pair.h"
#include "tests/common/check.h"
#include "tests/common/placement_plan.h"
#include "tests/common/shared_rounds.h"
#include "tests/common/stderr_capture.h"
#include "tests/common/wide_rounds.h"
#include "tests/e2e/e2e_common.h"

using namespace flyx;
using flyx::test::check;
using flyx::test::require;
using flyx::test::same_tokens;

namespace {

struct Model {
  std::string file, name;
  int experts;  // the most of a layer's experts its decode layout keeps on the device
  bool mtp;     // it has an MTP layer
  std::string sidecar;  // the file of its MTP layer (none: the model's own)
  bool shares_rounds = false;  // its rounds of several sequences run their rows together (one launch, BatchRounds)
  // Its MoE blocks run on latent rows. With expert_path=hybrid the CPU takes a share of the cache's misses
  // (expert_cache_cpu_share) alongside the cache's copies and the block's projections.
  bool latent = false;
  // Its rounds route their latent experts from the side rows ahead of the mixer (a router of more than 256 experts):
  // it runs only the cases whose rounds do, each checking in the backend's verbose report as the model closes that
  // they did.
  bool routes_ahead = false;
};

// The latent MoE blocks the backend reports it routed ahead of their mixers, counted as they launched or were captured
// (its verbose report as the model closes; -1 where it does not say).
long routed_ahead(const std::string& log) { return test::reported_before(log, " latent MoE blocks routed ahead"); }

// The CPU's experts that the cases with expert_hybrid_wait_us=0 found late or refused, over the whole run: whether one
// case's CPU answers all come in time is up to the machine, so only their sum is checked (main).
long late_cases = 0, late_experts = 0;

// What the backend's verbose report must say of a case's rounds, from construction to check_ran, the engines closed
// by then.  `part` names its file, one for each that may be open at once.  A case with no checks captures nothing.
struct RoundsLog {
  RoundsLog(const Model& m, const std::string& backend_options, const char* part) : ahead(m.routes_ahead) {
    const auto path = interfaces::backend_opt_get(backend_options, "expert_path");
    const auto share = interfaces::backend_opt_get(backend_options, "expert_cache_cpu_share");
    split = m.latent && path == "hybrid" && share != "0";
    late = interfaces::backend_opt_get(backend_options, "expert_hybrid_wait_us") == "0";
    all_misses = split && share == "1000";
    gpu_only = m.latent && (path == "mapped" || path == "exact" || (path == "hybrid" && share == "0"));
    if (reported())
      log = std::make_unique<StderrCapture>(std::filesystem::temp_directory_path() /
                                            ("expert_cache_test_rounds_" + m.name + "_" + part + ".log"));
  }
  bool reported() const { return ahead || split || gpu_only; }
  void check_ran(const std::string& what) {
    if (!reported()) return;
    const std::string said = log->finish();
    if (gpu_only)
      check(said.find("experts taken by the CPU") == std::string::npos &&
                said.find("automatic CPU split of cache misses") == std::string::npos,
            what + ": GPU-only override");
    if (ahead) {
      const long n = routed_ahead(said);
      check(n > 0, what + ": its rounds routed their latent experts ahead of the mixer (" + std::to_string(n) +
                       " blocks)");
    }
    if (split) {
      const long cpu = test::reported_before(said, " experts taken by the CPU");
      const long missed = test::reported_before(said, " of them late or refused");
      copied = test::reported_before(said, " experts copied");
      // With the full share, every miss can fit the mailbox. A busy mailbox can still leave copies to the GPU.
      late_cases += late;
      late_experts += late ? missed : 0;
      check(cpu > 0 && copied >= (all_misses ? 0 : 1) && missed >= 0 && missed <= cpu,
            what + ": the CPU took " + std::to_string(cpu) + " missing experts (" + std::to_string(missed) +
                " late or refused), the link " + std::to_string(copied));
    }
  }
  bool ahead, split, late, all_misses, gpu_only;
  long copied = -1;
  std::unique_ptr<StderrCapture> log;
};

EngineOptions options(const std::string& extra, int experts, const std::string& drafter = "none") {
  EngineOptions o;
  o.backend = "cuda";
  o.backend_options = extra;
  o.prefill_chunk = 32;
  o.max_ctx = 256;
  o.decode_experts = experts;
  o.drafter = drafter;
  o.adaptive = false;
  o.adaptive_given = true;
  return o;
}

std::unique_ptr<Engine> load(const Model& m, const EngineOptions& o, const std::string& what) {
  auto e = std::make_unique<Engine>();
  std::string err;
  if (!e->load(m.file, o, &err)) throw std::runtime_error(what + ": " + err);
  return e;
}

flyx_expert_cache_stats stats_of(Engine& e) {
  flyx_expert_cache_stats s{};
  require(e.api()->expert_cache_stats && e.api()->expert_cache_stats(e.bmodel(), &s) == 0, "expert_cache_stats");
  return s;
}

std::string counted(const flyx_expert_cache_stats& s) {
  return std::to_string(s.layers) + " layers, " + std::to_string(s.slots) + " slots, " +
         std::to_string(s.hits) + " found, " + std::to_string(s.fills) + " copied, " +
         std::to_string(s.mapped) + " read in place, " + std::to_string(s.route_reads) + " waits for routes";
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
    r.sampling.presence_penalty = 0.2f;
  }
  return r;
}

std::vector<int32_t> reply(Session& s, const GenerateRequest& r) {
  std::vector<int32_t> tokens;
  std::string err;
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

std::vector<int32_t> prompt_of(int n, int first, int step) { return test::seeded_prompt(n, first, step, 150); }

// What a user's requests give: each prompt in a session of its own, then one conversation that grows by its replies
// and more text, is edited in the middle and asked again (a prompt pass between every two replies).
std::vector<std::vector<int32_t>> conversations(Engine& e) {
  std::vector<std::vector<int32_t>> out;
  auto open = [&] {
    auto s = std::make_unique<Session>(&e);
    std::string err;
    require(s->init(&err), err);
    return s;
  };
  for (const bool sampled : {false, true})
    for (const auto& p : {prompt_of(20, 10, 7), prompt_of(57, 30, 11), prompt_of(3, 90, 13)})
      out.push_back(reply(*open(), request(p, 32, sampled)));
  auto s = open();
  std::vector<int32_t> p = prompt_of(30, 50, 17);
  for (int turn = 0; turn < 4; ++turn) {
    out.push_back(reply(*s, request(p, 12, turn == 2)));
    p.insert(p.end(), out.back().begin(), out.back().end());
    const auto more = prompt_of(5 + 9 * turn, 20 + 31 * turn, 19);
    p.insert(p.end(), more.begin(), more.end());
  }
  p[p.size() / 2] = (p[p.size() / 2] + 1) % 150;
  out.push_back(reply(*s, request(p, 12, false)));
  return out;
}

bool same_replies(const std::vector<std::vector<int32_t>>& got, const std::vector<std::vector<int32_t>>& want) {
  bool same = got.size() == want.size();
  for (size_t i = 0; same && i < got.size(); ++i) same = same_tokens(got[i], want[i]);
  return same;
}

// One sequence's rounds through the ABI.
struct Rounds {
  Engine* e;
  std::unique_ptr<Session> s;
  int position = 0;
  int32_t next = 0;
  int before = 0;
  int32_t anchor = 0;

  Rounds(Engine* engine, const std::vector<int32_t>& prompt, const std::string& what) : e(engine) {
    s = test::prompted_session(e, prompt, test::greedy_params(), what, &position, &next);
  }
  // A plain round (or one of the plan's drafts), under the sequence's decode home.
  void launch(flyx_plan* plan, const std::string& what) {
    const flyx_gen_params g = test::greedy_params();
    const test::DecodeHome home(e, *s, what);
    require(e->api()->launch(plan, s->seq(), &g) == 0, what + ": launch: " + e->api()->last_error());
  }
  // The launched round's entry, and its first row of logits.
  flyx_round_result read(const std::string& what, std::vector<float>* logits) {
    const auto* api = e->api();
    flyx_round_result r{};
    require(api->read(s->seq(), &r) == 0, what + ": read: " + api->last_error());
    logits->assign(size_t(e->model().desc().vocab), 0.f);
    require(api->logits(s->seq(), 0, logits->data()) == 0, what + ": logits: " + api->last_error());
    before = position;
    anchor = next;
    position = r.position;
    if (r.n_tokens > 0) next = r.tokens[r.n_tokens - 1];
    return r;
  }
};

// Sequences taking turns on `cached`, in an order of their own each time, beside the same rounds on `whole`: every
// round's entry and logits, two sequences' rounds launched one after the other before either is read (on the GPU at
// once, but for the cache), through rewinds into the last round, restored checkpoints and layouts solved from nothing,
// which name other experts than the rounds left on the device; and the states they end in.
void turns(Engine& whole, Engine& cached, int drafts, const std::string& what) {
  constexpr int kSeqs = 4, kTurns = 60;
  std::vector<Rounds> a, b;
  for (int i = 0; i < kSeqs; ++i) {
    const auto p = prompt_of(9 + 11 * i, 15 + 23 * i, 5 + 2 * i);
    a.emplace_back(&whole, p, what);
    b.emplace_back(&cached, p, what);
  }
  std::mt19937 rng(20261221);
  std::vector<int> kept(kSeqs, -1);
  std::vector<int32_t> kept_next(kSeqs, 0);
  int rounds = 0, entries = 0, bits = 0, undone = 0, restored = 0, pairs = 0;
  for (int t = 0; t < kTurns; ++t) {
    const size_t i = rng() % kSeqs;
    const unsigned act = rng() % 8;
    if (act == 0 && b[i].before > 0 && b[i].before != b[i].position) {
      const int32_t anchor = (b[i].anchor + 1) % 150;
      for (Rounds* r : {&a[i], &b[i]}) {
        require(r->e->api()->rewind(r->s->seq(), r->before, anchor) == 1, what + ": a rewind into the last round");
        r->position = r->before;
        r->next = anchor;
        r->before = 0;
      }
      ++undone;
    } else if (act == 1 && kept[i] < 0) {
      // (At the latest position a fresh prefill reproduces: the current one, or one before it.)
      kept[i] = b[i].e->api()->checkpoint(b[i].s->seq(), 0);
      require(kept[i] > 0 && a[i].e->api()->checkpoint(a[i].s->seq(), 0) == kept[i],
              what + ": a checkpoint between rounds");
      kept_next[i] = kept[i] == b[i].position ? b[i].next : (7 * t + 3) % 150;
    } else if (act == 2 && kept[i] >= 0) {
      for (Rounds* r : {&a[i], &b[i]}) {
        require(r->e->api()->restore(r->s->seq(), 0, kept_next[i]) == kept[i], what + ": the checkpoint restored");
        r->position = kept[i];
        r->next = kept_next[i];
        r->before = 0;
      }
      kept[i] = -1;
      ++restored;
    }
    std::vector<size_t> turn = {i};
    if (act >= 4) turn.push_back((i + 1 + rng() % (kSeqs - 1)) % kSeqs);
    pairs += turn.size() == 2;
    // (Twice with one sequence's round between: the second such layout is the first one, the experts are not.)
    for (int solve = act == 3 ? 2 : 0; solve >= 0; --solve) {
      if (solve > 0) cached.make_unified_loop_context(b[i].s->plan_session_id()).allocator->invalidate();
      for (const size_t j : turn) a[j].launch(test::round_plan_of(whole, drafts), what);
      for (const size_t j : turn) b[j].launch(test::round_plan_of(cached, drafts), what);
      for (const size_t j : turn) {
        std::vector<float> x, y;
        const auto ra = a[j].read(what, &x), rb = b[j].read(what, &y);
        ++rounds;
        entries += test::same_round(ra, rb);
        bits += x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
      }
    }
  }
  int states = 0;
  for (int i = 0; i < kSeqs; ++i) {
    std::vector<uint8_t> x, y;
    const int px = test::saved_state(whole.api(), a[size_t(i)].s->seq(), &x);
    const int py = test::saved_state(cached.api(), b[size_t(i)].s->seq(), &y);
    states += px >= 0 && px == py && x == y;
  }
  check(entries == rounds && bits == rounds && states == kSeqs && undone > 0 && restored > 0,
        what + ": sequences taking turns: " + std::to_string(entries) + " of " + std::to_string(rounds) + " entries, " +
            std::to_string(bits) + " rows of logits, " + std::to_string(states) + " of " + std::to_string(kSeqs) +
            " states (" + std::to_string(undone) + " rewinds, " + std::to_string(restored) + " checkpoints restored, " +
            std::to_string(pairs) + " pairs of rounds at once)");
}

// Two sessions' replies by rounds of both and nothing else, then a third session's prompt and reply, so the prompt pass
// binds what those rounds left on the device; greedy, then sampled.  Every token is the one of every expert on the
// device.  `behind_others`: some of the rounds must go out while others are in flight.
void paired_replies(Engine& whole, Engine& cached, bool behind_others, const std::string& what) {
  auto open = [](Engine& on) {
    auto s = std::make_unique<Session>(&on);
    std::string err;
    require(s->init(&err), err);
    return s;
  };
  for (const bool sampled : {false, true}) {
    // (Prompts of one pass each and replies of one length: the two sessions' rounds all run together.)
    const auto pa = prompt_of(20, 12, 7), pb = prompt_of(17, 40, 9), pc = prompt_of(25, 70, 5);
    GenerateRequest ra = request(pa, 24, sampled), rb = request(pb, 24, sampled), rc = request(pc, 16, sampled);
    if (sampled) rb.sampling.seed = 9001;
    const auto want_a = reply(*open(whole), ra), want_b = reply(*open(whole), rb), want_c = reply(*open(whole), rc);
    auto sa = open(cached), sb = open(cached);
    std::vector<int32_t> got_a, got_b;
    Generation ga(sa.get(), ra, [&](std::string_view, const int32_t* ids, int n) {
      got_a.insert(got_a.end(), ids, ids + n);
      return true;
    });
    Generation gb(sb.get(), rb, [&](std::string_view, const int32_t* ids, int n) {
      got_b.insert(got_b.end(), ids, ids + n);
      return true;
    });
    int behind = 0;
    const int paired = test::run_batched_pair(cached, ga, gb, &behind);
    const auto got_c = reply(*open(cached), rc);
    const std::string kind = what + (sampled ? ", sampled" : ", greedy");
    const std::string held = " is the one of every expert on the device";
    check(paired > 0, kind + ": two sessions' replies by " + std::to_string(paired) + " rounds of both at once");
    if (behind_others)
      check(behind > 0, kind + ": " + std::to_string(behind) + " of these " + std::to_string(paired) +
                            " rounds launched behind others");
    check(same_tokens(got_a, want_a), kind + ": the first session's reply" + held);
    check(same_tokens(got_b, want_b), kind + ": the second session's reply" + held);
    check(same_tokens(got_c, want_c), kind + ": a new prompt's reply after them" + held);
  }
}

// Rounds of several sessions at once (launch_batch: one launch of every sequence's rows where the model shares its
// rounds, BatchRounds): the replies of paired_replies; then rounds of two sequences at once in flight beside a third's
// round alone, launched in either order before any is read.  Every token, entry and row of logits is the one of every
// expert on the device.  Then paired_replies in a load without lookup, whose rounds must also go out behind others:
// with it a round may wait for the one in flight, whose tokens can make a lookup round due.  Each load's counters say
// that its rounds replaced experts.  Returns the rounds the first load's backend ran with their rows together (its
// verbose report as the model closes).
long batched(const Model& m, Engine& whole, const std::string& extra, const std::string& what) {
  const std::filesystem::path log_file =
      std::filesystem::temp_directory_path() / ("expert_cache_test_batched_" + m.name + ".log");
  StderrCapture log(log_file);
  {
    EngineOptions o = options(extra, m.experts);
    o.verbose = 1;
    auto e = load(m, o, what);
    paired_replies(whole, *e, /*behind_others=*/false, what);
    constexpr int kTurns = 24;
    std::vector<Rounds> a, b;
    for (int i = 0; i < 3; ++i) {
      const auto p = prompt_of(11 + 7 * i, 33 + 19 * i, 3 + 4 * i);
      a.emplace_back(&whole, p, what);
      b.emplace_back(e.get(), p, what);
    }
    int rounds = 0, entries = 0, bits = 0;
    for (int t = 0; t < kTurns; ++t) {
      for (std::vector<Rounds>* set : {&a, &b}) {
        Engine& on = *(*set)[0].e;
        const auto* api = on.api();
        const flyx_gen_params g = test::greedy_params();
        auto both = [&] {
          flyx_plan* plans[2] = {test::round_plan_of(on, 0), test::round_plan_of(on, 0)};
          flyx_seq* seqs[2] = {(*set)[0].s->seq(), (*set)[1].s->seq()};
          Session* sessions[2] = {(*set)[0].s.get(), (*set)[1].s.get()};
          const flyx_gen_params* gens[2] = {&g, &g};
          const test::DecodeHome home(&on, sessions, 2, what);
          require(api->launch_batch(plans, seqs, gens, 2) == 0, what + ": launch_batch: " + api->last_error());
        };
        if (t % 2 == 0) both();
        (*set)[2].launch(test::round_plan_of(on, 0), what);
        if (t % 2 == 1) both();
      }
      for (int i = 0; i < 3; ++i) {
        std::vector<float> x, y;
        const auto ra = a[size_t(i)].read(what, &x), rb = b[size_t(i)].read(what, &y);
        ++rounds;
        entries += test::same_round(ra, rb);
        bits += x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
      }
    }
    check(entries == rounds && bits == rounds,
          what + ": rounds of two sequences at once beside a third's alone, in flight together: " +
              std::to_string(entries) + " of " + std::to_string(rounds) + " entries, " + std::to_string(bits) +
              " rows of logits");
    const auto s = stats_of(*e);
    check(s.layers > 0 && s.fills > 0, what + ": rounds at once replaced experts (" + counted(s) + ")");
  }
  const long together = test::shared_rounds_reported(log.finish());
  EngineOptions o = options(extra, m.experts);
  o.lookup = false;
  o.lookup_given = true;
  const std::string plain = what + ", no lookup";
  auto e = load(m, o, plain);
  paired_replies(whole, *e, /*behind_others=*/true, plain);
  const auto s = stats_of(*e);
  check(s.layers > 0 && s.fills > 0, plain + ": rounds at once replaced experts (" + counted(s) + ")");
  return together;
}

// A server's requests (Scheduler, its sessions as a server's: a second one made ahead beside the rounds): each reply's
// rounds through its decode home.  The replies are those of every expert on the device, and what the rounds' caches
// exchanged republishes no layout: a reply publishes about as often as with every expert on the device, not once a
// round.
void served(const Model& m, const std::string& what) {
  constexpr int kReplies = 3, kTokens = 40;
  std::vector<std::string> texts[2];
  uint64_t publishes[2] = {0, 0};
  flyx_expert_cache_stats cache{};
  for (const int cached : {0, 1}) {
    SchedulerOptions so;
    so.host_cache_bytes = 0;
    Scheduler sched(m.file, options("", cached ? m.experts : -1), so);
    std::string err;
    require(sched.ok(&err), what + ": scheduler: " + err);
    Engine& e = *sched.engine();
    const auto published = [&] {
      std::lock_guard<std::recursive_mutex> hold(e.resource_plan_mu());
      return e.plan_allocator().compile_cache_hits() + e.plan_allocator().compile_cache_misses();
    };
    const uint64_t before = published();
    for (int r = 0; r < kReplies; ++r) {
      Request rq;
      rq.chat = false;
      rq.tokens = prompt_of(14 + 9 * r, 21 + 17 * r, 3 + 2 * r);
      rq.gen.max_new_tokens = kTokens;
      rq.gen.ignore_eos = true;
      int status = 0;
      const auto job = sched.submit(rq, &err, &status);
      require(job != nullptr, what + ": submit: " + err);
      std::string text;
      int tokens = -1;
      for (JobEvent ev; tokens < 0;) {
        require(job->next(&ev, 120000), what + ": no event for two minutes");
        require(ev.kind != JobEvent::kError, what + ": " + ev.text);
        if (ev.kind == JobEvent::kContent) text += ev.text;
        if (ev.kind == JobEvent::kDone) tokens = ev.result.usage.new_tokens;
      }
      require(tokens == kTokens, what + ": a reply of " + std::to_string(tokens) + " tokens");
      texts[cached].push_back(text);
    }
    publishes[cached] = published() - before;
    if (cached) cache = stats_of(e);
  }
  check(texts[0] == texts[1], what + ": a server's replies: those of every expert on the device");
  check(cache.layers > 0 && cache.fills > 0 && publishes[1] <= publishes[0] + kReplies,
        what + ": a server's " + std::to_string(kReplies) + " replies of " + std::to_string(kTokens) + " tokens: " +
            std::to_string(publishes[1]) + " layouts published (" + std::to_string(publishes[0]) +
            " with every expert on the device; " + counted(cache) + ")");
}

// A reply's rounds run from their graph: the room a session keeps for its graphs counts the cache's kernels ahead of
// each cached block's GEMMs, and the branches to its copies beside them (expert_overlap=1), which the
// rounds the load counted ran without (no decode plan was bound yet).  Plain rounds alone (no lookup), so the room
// holds their graph and no other; no gathers, whose flags would have the rounds counted again. MTP rounds also
// exercise the drafter's own cache where it has one, routing before attention (Nano) or after it (Flash).
void graphed(const Model& m, const std::string& what, const std::string& extra, bool mtp = false) {
  RoundsLog log(m, extra, "graphed");
  EngineOptions o = options("expert_gather=0" + (extra.empty() ? "" : "," + extra), m.experts, mtp ? "mtp" : "none");
  o.lookup = false;
  o.lookup_given = true;
  o.verbose = log.reported() ? 1 : o.verbose;
  if (mtp && !m.sidecar.empty()) o.drafter_files = {m.sidecar};
  auto engine = load(m, o, what);
  Engine& e = *engine;
  auto s = std::make_unique<Session>(&e);
  std::string err;
  require(s->init(&err), err);
  const bool split_drafts = mtp && log.split;
  const uint64_t before = split_drafts ? stats_of(e).fills : 0;
  (void)reply(*s, request(prompt_of(16, 44, 9), 32, false));
  const uint64_t fills = split_drafts ? stats_of(e).fills - before : 0;
  flyx_graph_stats g{};
  require(e.api()->graph_stats && e.api()->graph_stats(s->seq(), &g) == 0, what + ": graph_stats");
  const std::string rounds = std::to_string(g.from_graph) + " from it, " + std::to_string(g.without_graph) +
                             " without (" + std::to_string(g.held) + " of " + std::to_string(g.room) + " bytes held)";
  std::printf("%s: a reply's rounds: %s\n", what.c_str(), rounds.c_str());
  check(g.from_graph > 0 && g.without_graph == 0, what + ": a reply's rounds from their graph: " + rounds);
  if (mtp) {
    flyx_expert_cache_layer layers[512];
    uint32_t n = 0;
    require(e.api()->expert_cache_layers && e.api()->expert_cache_layers(e.bmodel(), layers, 512, &n) == 0 &&
                n <= 512,
            what + ": expert_cache_layers");
    const auto live = std::count_if(layers, layers + n, [](const flyx_expert_cache_layer& l) { return l.live != 0; });
    check(live > 0, what + ": the reply's layout ran the cache on " + std::to_string(live) + " of " +
                        std::to_string(n) + " layers");
  }
  s.reset();
  engine.reset();
  log.check_ran(what + ", a reply's rounds from their graph");
  // The split kernel counts every fill, including visits that handed no jobs to the CPU. The target alone
  // can satisfy the CPU-work check even if all of the drafter's misses silently bypassed the split.
  if (split_drafts)
    check(log.copied >= 0 && uint64_t(log.copied) == fills,
          what + ": split visits accounted for " + std::to_string(log.copied) + " of " + std::to_string(fills) +
              " cache fills across the target and drafts");
}

// Wide lookup rounds (wide=1: up to FLYX_MAX_WIDE_ROWS rows, which may route to more experts than a layer has slots):
// plain decoding's tokens, from the experts the slots hold and those in host memory.
void wide_rounds(const Model& m, Engine& whole, const std::string& what) {
  const auto p = prompt_of(20, 26, 7);
  auto alone = std::make_unique<Session>(&whole);
  std::string err;
  require(alone->init(&err), err);
  const auto ref = reply(*alone, request(p, 230, false));
  EngineOptions o = options("wide=1", m.experts);
  o.lookup = o.lookup_given = true;
  auto e = load(m, o, what);
  int position = 0;
  int32_t next = 0;
  auto s = test::prompted_session(e.get(), p, test::greedy_params(), what, &position, &next);
  require(next == ref[0], what + ": the prompt's first token");
  const auto before = stats_of(*e);
  const test::WideWalk walk = test::wide_lookup_walk(*e, *s, p, ref);
  const auto after = stats_of(*e);
  check(walk.launched && walk.same && walk.rounds >= 4 && walk.longest > FLYX_MAX_ROWS && walk.cut > 0,
        what + ": " + std::to_string(walk.rounds) + " wide lookup rounds, " + std::to_string(walk.longest) +
            " drafts accepted at most, " + std::to_string(walk.cut) + " cut: plain decoding's tokens");
  check(after.layers > 0 && after.hits > before.hits && after.fills + after.mapped > before.fills + before.mapped,
        what + ": they found experts in slots and in host memory (" + counted(after) + ")");
}

struct Case {
  std::string options;
  enum { kCache, kNone, kEither } layers;  // whether its decode layout's layers have a cache
  bool own = false;  // its kernels round otherwise than the fused regions: held to full residency under its options
};

void model_cases(const Model& m, const char* only) {
  std::vector<Case> cases = {{"", Case::kCache},
                                   {"graphs=0", Case::kCache},
                                   {"fusion=0", Case::kCache, true},
                                   {"pdl=1", Case::kCache},
                                   {"pdl=0", Case::kCache},
                                   {"expert_cache=0", Case::kNone},
                                   // The copies in line, before the experts.
                                   {"expert_overlap=0", Case::kCache}};
  if (only) cases = {{only, Case::kEither}};
  else if (m.routes_ahead) cases.erase(cases.begin() + 5, cases.end());  // plain, graphs=0, fusion=0 and pdl
  if (!only && m.latent) {
    cases.push_back({"expert_path=mapped", Case::kCache});
    cases.push_back({"expert_path=hybrid,expert_cache_cpu_share=0", Case::kCache});
    // The CPU computes part of each layer's missing experts, or every one it may; answers no round waits for, which
    // the GPU computes itself (and the next visit leaves the CPU nothing where the last is still unanswered).
    for (const Case& c : {Case{"expert_path=hybrid", Case::kCache},
                          Case{"expert_path=hybrid,graphs=0", Case::kCache},
                          Case{"expert_path=hybrid,fusion=0", Case::kCache, true},
                          Case{"expert_path=hybrid,expert_cache_cpu_share=1000", Case::kCache},
                          Case{"expert_path=hybrid,expert_hybrid_wait_us=0", Case::kCache}})
      cases.push_back(c);
  } else if (!only) {
    // The CPU computes the cold experts it has kernels for; the others are cached.
    cases.push_back({"expert_path=hybrid", Case::kEither});
  }
  auto whole = load(m, options("", -1), m.name);
  const auto want = conversations(*whole);
  const auto ws = stats_of(*whole);
  check(ws.enabled && ws.layers == 0 && ws.route_reads == 0,
        m.name + ": no cache, nor a wait for its order, where the device holds every expert (" + counted(ws) + ")");
  if (!only && !m.routes_ahead) {
    const std::string what = m.name + ", " + std::to_string(m.experts) + " experts a layer, rounds at once";
    const long together = batched(m, *whole, "", what);
    check(together > 0 || !m.shares_rounds,
          what + ": " + std::to_string(together) + " of them with their rows together");
    if (m.latent) {
      // Shared rounds leave the CPU none of their misses, the same sessions' rounds alone some.
      const std::string split = what + ", expert_path=hybrid";
      check(batched(m, *whole, "expert_path=hybrid", split) > 0 || !m.shares_rounds,
            split + ": rounds with their rows together");
    }
    served(m, m.name + ", " + std::to_string(m.experts) + " experts a layer, a server's requests");
    wide_rounds(m, *whole, m.name + ", " + std::to_string(m.experts) + " experts a layer, wide rounds");
  }
  for (const Case& c : cases) {
    const std::string what =
        m.name + ", " + std::to_string(m.experts) + " experts a layer" + (c.options.empty() ? "" : ", " + c.options);
    RoundsLog log(m, c.options, "case");
    EngineOptions o = options(c.options, m.experts);
    o.verbose = log.reported() ? 1 : o.verbose;
    auto e = load(m, o, what);
    const auto got = conversations(*e);
    const auto s = stats_of(*e);
    check(same_replies(got, want), what + ": the replies of every expert on the device");
    if (c.options.empty()) {
      check(same_replies(conversations(*e), want), what + ": and again, from the experts the first ones left there");
      graphed(m, what, "");
    }
    if (c.layers == Case::kCache)
      check(s.layers > 0 && (s.fills > 0 || (log.all_misses && s.mapped > 0)) && s.hits > 0 && s.route_reads > 0,
            what + ": rounds served cache misses (" + counted(s) + ")");
    else if (c.layers == Case::kNone)
      check(s.layers == 0 && s.fills == 0 && s.route_reads == 0,
            what + ": no round replaced an expert (" + counted(s) + ")");
    if (only) std::printf("%s: %s\n", what.c_str(), counted(s).c_str());
    // (turns' prompt passes run under a decode layout: the GPU must reach every expert from there.)
    if (!m.latent && interfaces::backend_opt_get(c.options, "expert_path") == "hybrid") continue;
    std::unique_ptr<Engine> same;
    if (c.own) same = load(m, options(c.options, -1), what);
    turns(same ? *same : *whole, *e, 0, what);
    e.reset();
    log.check_ran(what);
    if (c.options == "expert_path=hybrid") graphed(m, what, c.options);
  }
  if (!only && !m.routes_ahead) {
    // A load whose plan leaves each layer's residents no host copy: a round that replaces one puts its bytes in the
    // host place of the expert that comes in.
    const std::string what = m.name + ", " + std::to_string(m.experts) + " experts a layer, single-copy residents";
    EngineOptions o = options("", m.experts);
    using Json = test::PlacementPlan::Json;
    Json parts = Json::array();
    for (int e = 0; e < m.experts; ++e) parts.push_back(e);
    const test::PlacementPlan plan(o.prefill_chunk,
                                   Json::array({{{"kind", "expert_group"}, {"keep", "host_read"}},
                                                {{"kind", "expert_group"},
                                                 {"keep", "resident"},
                                                 {"parts", parts},
                                                 {"ownership", "single_copy"}}}),
                                   1);
    o.resource_plan_file = plan.path();
    auto e = load(m, o, what);
    check(same_replies(conversations(*e), want), what + ": the replies of every expert on the device");
    const auto s = stats_of(*e);
    check(s.layers > 0 && s.fills > 0, what + ": rounds replaced experts (" + counted(s) + ")");
    turns(*whole, *e, 0, what);
  }
  // Drafted rounds, of several rows: lookup's and the MTP layer's (whose experts are a layer of their own); a latent
  // model's also with part of the misses the CPU's, all it may take, and its answers late.
  struct Drafted {
    bool mtp;
    std::string options;
  };
  std::vector<Drafted> drafted = {{false, ""}, {true, ""}};
  if (m.latent)
    for (const char* split : {"expert_path=hybrid", "expert_path=hybrid,expert_cache_cpu_share=1000",
                              "expert_path=hybrid,expert_hybrid_wait_us=0"})
      drafted.push_back({true, split});
  for (const auto& [mtp, extra] : drafted) {
    if (only || (mtp && !m.mtp) || (!mtp && m.routes_ahead)) continue;
    const std::string what = m.name + ", " + std::to_string(m.experts) + " experts a layer, " +
                             (mtp ? "the MTP layer's rounds" : "prompt lookup's rounds") +
                             (extra.empty() ? "" : ", " + extra);
    RoundsLog log(m, extra, "drafted");
    EngineOptions o = options(extra, m.experts, mtp ? "mtp" : "none"), full = options("", -1, mtp ? "mtp" : "none");
    o.lookup = o.lookup_given = full.lookup = full.lookup_given = true;
    o.verbose = log.reported() ? 1 : o.verbose;
    if (mtp && !m.sidecar.empty()) o.drafter_files = full.drafter_files = {m.sidecar};
    auto e = load(m, o, what);
    check(same_replies(conversations(*e), want), what + ": plain decoding's replies");
    const auto s = stats_of(*e);
    check(s.layers > 0 && (s.fills > 0 || (log.all_misses && s.mapped > 0)),
          what + ": rounds served cache misses (" + counted(s) + ")");
    if (mtp) {
      auto all = load(m, full, what);
      turns(*all, *e, 3, what);
    }
    e.reset();
    log.check_ran(what);
    if (mtp) graphed(m, what, extra, /*mtp=*/true);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: expert_cache_test <qwen4exp dir> <gguf assets dir> <nemochonk dir> [<model> "
                         "[<options>]]\n");
    return 2;
  }
  const std::string qwen = argv[1], gguf = argv[2], nemo = argv[3];
  test::print_passes = true;
  try {
    const std::vector<Model> models = {
        {qwen + "/qwen4_35b_q8.gguf", "qwen4_35b_q8", 24, true, {}},  // 256 experts, 8 a token, blocks of 8 bits
        {qwen + "/qwen4exp_nvfp4.gguf", "qwen4exp_nvfp4", 8, false, {}},  // 64, 4 a token, mma
        {gguf + "/tiny_gemma4_moe_nvfp4.gguf", "tiny_gemma4_moe_nvfp4", 3, false, {}, true},
        {gguf + "/tiny_gpt_oss.gguf", "tiny_gpt_oss", 3, false, {}, true},
        // Experts held as rows of bf16: GELU ones, and biased ones, which the CPU leaves to the GPU.
        {gguf + "/tiny_gemma4_moe_f32.gguf", "tiny_gemma4_moe_f32", 3, false, {}, true},
        {gguf + "/tiny_gpt_oss_f32.gguf", "tiny_gpt_oss_f32", 3, false, {}, true},
        // Squared-ReLU experts on latent rows, in MXFP4.
        {nemo + "/nemochonk-nano-MXFP4.gguf", "nemochonk_nano", 6, true, nemo + "/mtp-nemochonk-nano-MXFP4.gguf",
         false, true},
        {nemo + "/nemochonk-flash-MXFP4.gguf", "nemochonk_flash", 8, true, nemo + "/mtp-nemochonk-flash-MXFP4.gguf",
         false, true},
        // A router of 512 experts, as the real models': its rounds route ahead of the mixer.
        {nemo + "/nemochonk-wide-MXFP4.gguf", "nemochonk_wide", 6, true, nemo + "/mtp-nemochonk-wide-MXFP4.gguf",
         false, true, true},
    };
    for (const Model& m : models)
      if (argc < 5 || m.name == argv[4]) model_cases(m, argc > 5 ? argv[5] : nullptr);
    if (late_cases)
      check(late_experts > 0, std::to_string(late_cases) + " cases that do not wait for the CPU: " +
                                  std::to_string(late_experts) + " of its experts late or refused");
  } catch (const std::exception& e) {
    check(false, e.what());
  }
  return test::finish("expert_cache_test");
}
