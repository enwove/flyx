// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Two callers opening sessions on the same engine. The first waits inside the backend allocator while the second
// asks for the last slot. The CPU backend uses the tiny model, and its adapter reports a host budget of one session.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <future>
#include <thread>

#include "core/exec/generation.h"
#include "core/session/prefix_cache.h"

using namespace flyx;

extern "C" void flyx_test_delegate(const flyx_backend_api*);

namespace {
const flyx_backend_api* cpu = nullptr;
std::promise<void> entered, resume;
std::atomic<int> allocations{0};
int failures_left = 0;
std::function<void()> observe_allocation;
uint64_t host_per_position = 1;

int allocate(flyx_bmodel* model, const flyx_seq_layout* layout, flyx_seq** seq) {
  if (++allocations == 1) {
    entered.set_value();
    resume.get_future().wait();
  }
  if (observe_allocation) observe_allocation();
  auto requested = *layout;
  if (failures_left > 0) {
    --failures_left;
    return FLYX_ERR_OOM;
  }
  return cpu->seq_new_in(model, &requested, seq);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  EngineOptions options;
  options.backend = "cpu_ref";
  options.max_ctx = 64;
  options.speculative = false;
  options.kv_gpu = 0;
  options.kv_ram = options.max_ctx;
  options.kv_method = "exact";
  std::unique_ptr<os::DynLib> cpu_lib;
  flyx_device_info device{};
  std::string err;
  if (!open_backend(options, &cpu_lib, &cpu, &device, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  auto delegated = *cpu;
  delegated.seq_size = [](flyx_bmodel*, const flyx_seq_layout* layout, flyx_seq_size* size) {
    const int dev = std::min(layout->device_positions, layout->max_ctx);
    const uint64_t host = (layout->max_ctx - dev) * host_per_position;
    *size = {8, host, dev, 0, 0, host};
    return 0;
  };
  delegated.seq_new_in = allocate;
  flyx_test_delegate(&delegated);
  options.backend = "test-host-kv";
  Engine engine;
  if (!engine.load(argv[1], options, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  int failures = 0;
  auto check = [&](bool ok, const char* message) {
    std::printf("%s %s\n", ok ? "ok" : "FAIL", message);
    failures += !ok;
  };
  check(engine.sessions_that_fit() == 1, "one session fits the host even when device memory is unknown");
  const auto idle_device_bytes = engine.ledger().used();
  {
    Session first(&engine), second(&engine);
    std::string first_error, second_error;
    bool first_ok = false;
    std::thread worker([&] { first_ok = first.init(&first_error); });
    const bool pending = entered.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    check(pending, "first session reached the allocator");
    if (pending) {
      check(engine.sessions_that_fit() == 0, "the pending allocation holds the only host slot");
      check(!second.init(&second_error) && second_error.find("--kv-ram") != std::string::npos && allocations == 1,
            "another caller is refused before entering the allocator");
    }
    resume.set_value();
    worker.join();
    check(first_ok && engine.sessions_that_fit() == 0, "the session holds its slot through its lifetime");
  }
  check(engine.sessions_that_fit() == 1 && engine.ledger().used() == idle_device_bytes,
        "closing the session gives both budgets back");
  {
    Session retry(&engine);
    failures_left = 1;
    check(!retry.init(&err) && err.find("seq_new:") != std::string::npos && engine.host_in_use() == 0 &&
              engine.sessions_that_fit() == 1 && engine.ledger().used() == idle_device_bytes,
          "a backend allocation failure gives both budgets back");
    check(retry.init(&err) && engine.sessions_that_fit() == 0, "the failed allocation can be retried");
  }
  // The device is unmetered here. Only host byte pressure can cause these evictions.
  PrefixCache cache(&engine, 2);
  auto grant = [&](const plan::SessionPlan& p) {
    PrefixCache::Choice c;
    return cache.acquire(p, {}, {}, &c, &err);
  };
  const auto small = engine.plan_for_capacity(32);
  check(grant(engine.full_session()) != nullptr && engine.host_in_use() == 64, "full host lease");
  auto* half = grant(small);
  if (half) half->set_in_use(true);
  check(half && grant(small) && cache.size() == 2 && engine.host_mapped_in_use() == 64,
        "host pressure alone retires a full idle slot to admit two half-sized slots");
  PrefixCache::Choice waiting;
  waiting.id = cache.slots().front().id;  // its idle history wants to grow, but the other half is busy
  const int before_wait = allocations;
  check(!cache.acquire(engine.full_session(), {}, {}, &waiting, &err) && waiting.pressure && cache.size() == 2 &&
            engine.host_in_use() == 64 && allocations == before_wait, "a host-infeasible waiter leaves idle KV intact");
  if (half) half->set_in_use(false);
  check(grant(engine.full_session()) && cache.size() == 1 && engine.host_in_use() == 64,
        "host pressure alone retires both smaller idle sessions for one full grant");
  cache.clear();
  {
    PrefixCache one(&engine, 1);
    PrefixCache::Choice c;
    auto* s = one.acquire(small, {}, {}, &c, &err);
    check(s && s->capacity() == options.max_ctx && engine.host_in_use() == 64,
          "one resident slot gets the full layout even for a bounded request");
  }
  {
    const auto quarter = engine.plan_for_capacity(16);
    auto* oldest = grant(quarter);
    auto* recent = grant(quarter);
    const int before = allocations;
    auto* reused = grant(engine.plan_for_capacity(8));
    check(oldest && recent && oldest != recent && reused == oldest && allocations == before,
          "at the slot ceiling a larger compatible idle LRU is reused without reallocating");
  }
  cache.clear();
  {
    PrefixCache pool(&engine, 4);
    PrefixCache::Choice preferred, other, latest;
    const auto tiny = engine.plan_for_capacity(8);
    pool.acquire(tiny, {}, {}, &preferred, &err);
    pool.acquire(tiny, {}, {}, &other, &err);
    pool.acquire(tiny, {}, {}, &latest, &err);
    const int before = allocations;
    const int previous = preferred.id;
    observe_allocation = [&] {
      const auto slots = pool.slots();
      check(std::any_of(slots.begin(), slots.end(), [previous](auto s) { return s.id == previous; }),
            "the growing conversation remains live through each backend allocation attempt");
    };
    failures_left = 1;
    auto* grown = pool.acquire(small, {}, {}, &preferred, &err);
    observe_allocation = {};
    const auto survivors = pool.slots();
    auto retained = [&](int id) { return std::any_of(survivors.begin(), survivors.end(),
                                                      [id](auto s) { return s.id == id; }); };
    check(grown && grown->capacity() == 32 && allocations == before + 2 && survivors.size() == 2 &&
              !retained(previous) && !retained(other.id) && retained(latest.id) && engine.host_in_use() == 40,
          "backend OOM reclaims the oldest unrelated resident, retries, then retires the growing history");
    failures_left = 4;
    // The room fits a fresh small sequence even before reclaiming a resident.
    PrefixCache::Choice incoming;
    check(!pool.acquire(tiny, {}, {}, &incoming, &err) && !incoming.pressure && err.find("seq_new:") != err.npos &&
              pool.size() == 0 && engine.host_in_use() == 0 && engine.ledger().used() == idle_device_bytes,
          "persistent backend OOM exhausts idle reclamation and returns an error with both ledgers clean");
    failures_left = 0;
  }
  {
    host_per_position = 128;
    options.kv_ram = 8192;
    Engine tiered;
    if (!tiered.load(argv[1], options, &err)) return 1;
    SnapshotStore store(8192, 4096);
    auto snapshot = *cpu;
    snapshot.snapshot_bytes = [](flyx_seq*, int, int, uint64_t* n) { *n = 16; return 0; };
    snapshot.snapshot_save = [](flyx_seq*, int, int, const flyx_host_pieces* dst, uint64_t) {
      *static_cast<int*>(dst->pieces[0]) = 43;
      return 2;
    };
    snapshot.snapshot_load = [](flyx_seq*, const flyx_host_pieces* src, uint64_t, int) {
      return *static_cast<const int*>(src->pieces[0]) == 43 ? 2 : -1;
    };
    std::vector<int32_t> prompt{1, 2, 3};
    if (!store.put(&snapshot, nullptr, 0, {1, 2}, &err) || !store.put(&snapshot, nullptr, 0, {4, 5}, &err)) return 1;
    PrefixCache pool(&tiered, 2, &store);
    PrefixCache::Choice c;
    auto* s = pool.acquire(tiered.plan_for_capacity(32), prompt, {}, &c, &err);
    const auto* held = store.find(prompt, 2, 0);
    check(s && held && store.load(&snapshot, s->seq(), *held, 3, &err) == 2 && !store.find({4, 5}, 2, 0) &&
              store.reserved() == 4096 && tiered.host_in_use() == 4096,
          "host-tier admission preserves the older incoming snapshot while shrinking the cache");

    GenerateRequest request;
    request.prompt = prompt;
    request.max_new_tokens = 1;
    request.ignore_eos = true;
    for (int attempt = 0; attempt < 2; ++attempt) {
      // The first full grant has to free both the short resident and its matching RAM-only checkpoint.
      // Force fresh admission on retry as well, so live reuse cannot mask a sticky cache error.
      auto* full = pool.acquire(tiered.full_session(), prompt, {}, &c, &err);
      GenerateResult result;
      check(full && !c.pressure && !store.find(prompt, 2, 0) && store.reserved() == 0 &&
                tiered.host_in_use() == 8192 && generate(*full, request, {}, &result, &err) == 0 &&
                result.usage.reused_tokens == 0 && result.reuse == "cold start" && result.usage.new_tokens == 1,
            attempt ? "a fresh retry also completes cold" : "an unspillable checkpoint yields to full host admission");
      pool.clear();
      c = {};
    }
  }
  {
    options.max_ctx = 16384;
    host_per_position = 4096;
    options.kv_ram = options.max_ctx * host_per_position;
    Engine tiered;
    if (!tiered.load(argv[1], options, &err)) return 1;
    SnapshotStore store(tiered.host_room(), 4096);
    PrefixCache pool(&tiered, 2, &store);
    PrefixCache::Choice choice;
    GenerateRequest request;
    request.prompt.assign(320, 7);
    request.prefill_only = true;
    request.max_new_tokens = 1;
    const auto small = tiered.plan_for_capacity(request_capacity(tiered, request));
    auto* first = pool.acquire(small, request.prompt, {}, &choice, &err);
    GenerateResult result;
    if (!first || generate(*first, request, {}, &result, &err)) return 1;
    request.prompt.push_back(8);
    const auto larger = tiered.plan_for_capacity(2 * small.layout.max_ctx);
    observe_allocation = [&] {
      check(store.find(request.prompt, 320, 0) && store.budget() == tiered.host_room() - small.size.host - larger.size.host,
            "the growing history is parked and protected under the reduced cache budget before allocation");
    };
    auto* next = pool.acquire(larger, request.prompt, {}, &choice, &err);
    observe_allocation = {};
    check(next && pool.size() == 1 && generate(*next, request, {}, &result, &err) == 0 &&
              result.usage.reused_tokens == 320 && result.reuse.find("host memory") != std::string::npos,
          "a compatible snapshot carries the original prompt into the larger sequence");
  }
  return failures != 0;
}
