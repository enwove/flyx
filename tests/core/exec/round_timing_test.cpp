// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Clean per-round decode device time (GenerateResult::decode_round_ms):
// one entry per counted decode round, each the round's own backend execution
// alone (its api_->launch call plus its matching api_->read call, timed
// tightly around those two calls).  The entries exclude the prefill, the
// post-prefill host work (prompt-end checkpointing, plan-shadow and
// --plan-trace serialization, JSON) and prompt-end teardown, so traced and
// untraced runs report the same per-round times.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/os/os.h"
#include "core/session/session.h"
#include "tests/common/check.h"

using namespace flyx;

extern "C" void flyx_test_delegate(const flyx_backend_api*);

namespace {

const flyx_backend_api* g_cpu = nullptr;

// A fake clock the test advances only inside backend calls: prefill passes
// add 1000 ms each, decode launches 5 ms and decode reads 1 ms.  Any host
// work between and around the backend calls advances nothing.
double g_fake_now = 0;
double fake_now_fn() { return g_fake_now; }

int fake_prefill(flyx_plan* p, flyx_seq* s, const int32_t* t, int32_t n, const flyx_gen_params* g) {
  const int rc = g_cpu->prefill(p, s, t, n, g);
  g_fake_now += 1000.0;
  return rc;
}

int fake_launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  const int rc = g_cpu->launch(p, s, g);
  g_fake_now += 5.0;
  return rc;
}

int fake_read(flyx_seq* s, flyx_round_result* r) {
  const int rc = g_cpu->read(s, r);
  g_fake_now += 1.0;
  return rc;
}

void delegate_fake_clock() {
  auto delegated = *g_cpu;
  delegated.prefill = fake_prefill;
  delegated.launch = fake_launch;
  delegated.read = fake_read;
  flyx_test_delegate(&delegated);
}

bool load_engine(const char* model, const EngineOptions& eo, Engine* engine, std::string* err) {
  return engine->load(model, eo, err);
}

// The entries' accounting on the real clock, plain decoding: one entry per
// counted round, each finite and non-negative, their sum (the device alone)
// strictly inside the decode window (the host's gaps between the entries in
// it too).
void test_round_timing_plain(const char* model) {
  flyx_test_delegate(g_cpu);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 256;
  eo.speculative = false;
  Engine engine;
  std::string err;
  if (!load_engine(model, eo, &engine, &err)) {
    check(false, "load engine for plain round timing: " + err);
    return;
  }
  Session s(&engine);
  if (!s.init(&err)) {
    check(false, "session init: " + err);
    return;
  }
  GenerateRequest rq;
  rq.prompt = engine.tokenizer().encode("one two three four five six seven eight ");
  rq.max_new_tokens = 48;
  rq.ignore_eos = true;
  GenerateResult res;
  const int rc = generate(s, rq, [](std::string_view, const int32_t*, int) { return true; }, &res, &err);
  check(rc == 0, "plain generation runs: " + err);
  if (rc != 0) return;
  check(res.usage.rounds > 0, "plain generation runs decode rounds");
  check(res.decode_round_ms.size() == size_t(res.usage.rounds), "one per-round entry per counted decode round (" +
                                                                     std::to_string(res.decode_round_ms.size()) +
                                                                     " entries, " + std::to_string(res.usage.rounds) +
                                                                     " rounds)");
  double sum = 0;
  bool finite_nonneg = true;
  for (double x : res.decode_round_ms) {
    if (!std::isfinite(x) || x < 0) finite_nonneg = false;
    sum += x;
  }
  check(finite_nonneg, "every per-round entry finite and non-negative");
  check(sum > 0, "the device time summed over the rounds is positive");
  check(sum <= res.usage.decode_ms, "the per-round entries fit inside decode_ms (" + std::to_string(sum) + " of " +
                                        std::to_string(res.usage.decode_ms) + " ms)");
  check(res.usage.rounds == 0 || sum < res.usage.decode_ms, "strictly inside it: the host's gaps are not entries");
}

// The entries' accounting on a fake clock the test advances only inside
// backend calls: each entry is exactly its round's launch plus its read
// (5 + 1 ms), the prefill's passes (+1000 ms each) in no entry, and decode_ms
// exactly the rounds' device time.  Post-prefill host work and prompt-end
// teardown advance nothing, so they are in no entry either.
void test_round_timing_excludes_overhead(const char* model, bool speculative) {
  delegate_fake_clock();
  const os::ScopedNowMsForTest scoped(fake_now_fn);

  EngineOptions eo;
  eo.backend = "test-host-kv";
  eo.max_ctx = 256;
  eo.speculative = speculative;
  Engine engine;
  std::string err;
  g_fake_now = 1000000.0;
  if (!load_engine(model, eo, &engine, &err)) {
    check(false, std::string(speculative ? "drafted" : "plain") + " load for overhead exclusion: " + err);
    return;
  }
  Session s(&engine);
  if (!s.init(&err)) {
    check(false, "session init: " + err);
    return;
  }
  GenerateRequest rq;
  rq.prompt = engine.tokenizer().encode("one two three four five six seven eight ");
  rq.max_new_tokens = 24;
  rq.ignore_eos = true;
  GenerateResult res;
  const int rc = generate(s, rq, [](std::string_view, const int32_t*, int) { return true; }, &res, &err);
  check(rc == 0, std::string(speculative ? "drafted" : "plain") + " generation runs: " + err);
  if (rc != 0) return;
  const std::string what = speculative ? "a drafted round" : "a plain round";
  check(res.usage.rounds > 0, "rounds ran");
  check(res.decode_round_ms.size() == size_t(res.usage.rounds), "one per-round entry per counted round");
  bool exact = true;
  for (double x : res.decode_round_ms)
    if (x != 6.0) exact = false;
  check(exact, "every entry is its round's launch plus its read alone (5 + 1 ms), " + what);
  check(res.usage.decode_ms == 6.0 * res.usage.rounds, "decode_ms is exactly the rounds' device time: the prefill's " +
                                                           std::to_string(res.usage.prefill_ms) +
                                                           " ms and the host's gaps are in neither");
  flyx_test_delegate(g_cpu);
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc != 2) {
    std::fprintf(stderr, "usage: round_timing_test TINY.flyx\n");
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
  g_cpu = cpu;
  test_round_timing_plain(argv[1]);
  test_round_timing_excludes_overhead(argv[1], false);
  test_round_timing_excludes_overhead(argv[1], true);
  return flyx::test::finish("round_timing_test");
}
