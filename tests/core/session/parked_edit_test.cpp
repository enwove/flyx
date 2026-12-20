// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Editing a long branch when a finite cache already holds the checkpoint it should resume.
#include <cstdio>
#include <stdexcept>
#include <string>

#include "core/exec/scheduler.h"

using namespace flyx;

namespace {
struct Reply {
  std::string text;
  GenerateResult result;
};

Reply ask(Scheduler& scheduler, const std::string& prompt, const SamplingParams& sp = {}) {
  Request rq;
  rq.chat = false;
  rq.text = prompt;
  rq.gen.max_new_tokens = 4;
  rq.gen.ignore_eos = true;
  rq.gen.sampling = sp;
  std::string err;
  int status = 0;
  auto job = scheduler.submit(std::move(rq), &err, &status);
  if (!job) throw std::runtime_error(err);
  Reply reply;
  JobEvent ev;
  while (job->next(&ev, 30000)) {
    if (ev.kind == JobEvent::kError) throw std::runtime_error(ev.text);
    if (ev.kind == JobEvent::kContent) reply.text += ev.text;
    if (ev.kind == JobEvent::kDone) {
      reply.result = std::move(ev.result);
      return reply;
    }
  }
  throw std::runtime_error("timed out");
}

std::string repeat(const char* text, int n) {
  std::string out;
  while (n-- > 0) out += text;
  return out;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  EngineOptions engine;
  engine.max_ctx = 2048;
  engine.backend = "cpu_ref";
  engine.speculative = false;
  SchedulerOptions options;
  options.max_sessions = 1;
  options.host_cache_bytes = SnapshotStore::kPieceBytes;
  const std::string base = repeat(" Common instruction.", 28);
  const std::string common = base + " Additional shared detail.";
  const std::string edited = common + " Corrected ending.";
  try {
    Scheduler scheduler(argv[1], engine, options);
    std::string err;
    if (!scheduler.ok(&err)) throw std::runtime_error(err);
    const Reply known = ask(scheduler, base);
    ask(scheduler, repeat(" Independent title.", 30));
    const Reply branch = ask(scheduler, common + repeat(" Much longer original history.", 35));
    const Reply back = ask(scheduler, edited);
    const int checkpoint = known.result.usage.prompt_tokens;
    std::printf("checkpoint %d, original branch reused %d, deep edit reused %d (%s); parking: %s\n",
                checkpoint, branch.result.usage.reused_tokens, back.result.usage.reused_tokens,
                back.result.reuse.c_str(), back.result.parked.c_str());
    if (checkpoint < 256 || branch.result.usage.reused_tokens != checkpoint ||
        back.result.parked.empty() || back.result.usage.reused_tokens != checkpoint) {
      std::fprintf(stderr, "FAIL the branch and the deep edit both reuse the checkpoint of at least 256 tokens, the "
                           "edit with the branch parked\n");
      return 1;
    }
    Scheduler cold(argv[1], engine, options);
    if (!cold.ok(&err)) throw std::runtime_error(err);
    const Reply fresh = ask(cold, edited);
    if (back.result.usage.new_tokens != 4 || fresh.result.usage.new_tokens != 4 || back.text.empty() ||
        back.text != fresh.text) {
      std::fprintf(stderr, "FAIL the edited prompt's reply (%d tokens) is a cold start's (%d tokens, 4 each): \"%s\" "
                           "vs \"%s\"\n", back.result.usage.new_tokens, fresh.result.usage.new_tokens,
                   back.text.c_str(), fresh.text.c_str());
      return 1;
    }

    // Multi-session PrefixCache prompt-end replay, tight-budget park_for protection, and eviction fallback.
    const std::string pa = repeat(" Alpha prompt block.", 32);
    const std::string pb = repeat(" Beta prompt block.", 32);
    const std::string pc = repeat(" Gamma prompt block.", 32);
    const SamplingParams sampled{0.9f, 0.9f, 16, 1337};
    Scheduler cold_a(argv[1], engine, options);
    if (!cold_a.ok(&err)) throw std::runtime_error(err);
    const Reply want_a = ask(cold_a, pa, sampled);
    const int na = want_a.result.usage.prompt_tokens;
    if (na < 256) throw std::runtime_error("test prompt A must reach kSnapshotFloorTokens");

    {
      // Two sessions: C evicts LRU session A into SnapshotStore; returning A with changed sampling restores A's
      // prompt-end snapshot through PrefixCache::acquire while protecting it during parking.
      SchedulerOptions multi = options;
      multi.max_sessions = 2;
      multi.host_cache_bytes = 4 * SnapshotStore::kPieceBytes;
      Scheduler sched(argv[1], engine, multi);
      if (!sched.ok(&err)) throw std::runtime_error(err);
      ask(sched, pa);
      ask(sched, pb);
      ask(sched, pc);
      const Reply replay_a = ask(sched, pa, sampled);
      std::printf("multi-session replay A: reused %d/%d (%s)\n",
                  replay_a.result.usage.reused_tokens, na, replay_a.result.reuse.c_str());
      if (replay_a.result.usage.reused_tokens != na ||
          replay_a.result.reuse.find("loaded a snapshot") == std::string::npos ||
          replay_a.text != want_a.text) {
        std::fprintf(stderr, "FAIL multi-session PrefixCache prompt-end replay (reused %d/%d, reuse=\"%s\")\n",
                     replay_a.result.usage.reused_tokens, na, replay_a.result.reuse.c_str());
        return 1;
      }
    }
    {
      // Single session with tight 1-piece cache:
      // 1) A -> B (parks A) -> A (changed sampling): park_for protects A's prompt-end snapshot so B does not evict it.
      // 2) B -> C (evicts A's parked snapshot) -> A (changed sampling): cleanly falls back to cold prefill.
      Scheduler sched(argv[1], engine, options);
      if (!sched.ok(&err)) throw std::runtime_error(err);
      ask(sched, pa);
      ask(sched, pb);
      const Reply protected_a = ask(sched, pa, sampled);
      std::printf("tight-budget protected replay A: reused %d/%d (%s)\n",
                  protected_a.result.usage.reused_tokens, na, protected_a.result.reuse.c_str());
      if (protected_a.result.usage.reused_tokens != na ||
          protected_a.result.reuse.find("loaded a snapshot") == std::string::npos ||
          protected_a.text != want_a.text) {
        std::fprintf(stderr, "FAIL tight-budget park_for protection of prompt-end snapshot (reused %d/%d, reuse=\"%s\")\n",
                     protected_a.result.usage.reused_tokens, na, protected_a.result.reuse.c_str());
        return 1;
      }
      ask(sched, pb);
      ask(sched, pc);  // parks B, evicting A's parked snapshot since only one piece fits
      const Reply evicted_a = ask(sched, pa, sampled);
      std::printf("evicted fallback A: reused %d/%d (%s)\n",
                  evicted_a.result.usage.reused_tokens, na, evicted_a.result.reuse.c_str());
      if (evicted_a.result.usage.reused_tokens != 0 || evicted_a.text != want_a.text) {
        std::fprintf(stderr, "FAIL eviction between parking and reuse fallback (reused %d/%d, text match=%d)\n",
                     evicted_a.result.usage.reused_tokens, na, evicted_a.text == want_a.text);
        return 1;
      }
    }
    std::printf("parked_edit: ok\n");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
