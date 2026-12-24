// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Two callers opening sessions on the same engine. The first waits inside the backend allocator while the second
// asks for the last slot. The CPU backend uses the tiny model, and its adapter reports a host budget of one session.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <future>
#include <thread>

#include "core/exec/generation.h"
#include "core/os/os.h"
#include "core/plan/host_keep.h"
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

// The allocate mock below (first-call latch, counting, observe_allocation and failures_left) applies only inside
// the formal-request period a scenario arms with AllocationMockScope. Engine load allocates through the same entry
// point -- calibration and warm-up scratch sequences are seq_new_in with FLYX_PAGED_KV_OFF
// (core/speculation/calibrate.cpp) -- and the mock is necessarily installed before load, so unarmed calls pass
// straight through: never counted, latched, observed or failed. Arming is by period, never by paged_kv mode, or a
// formal OFF request would slip the counting and failure injection it is meant to exercise.
std::atomic<bool> allocation_mock_armed{false};
std::atomic<bool> allocation_latch_timed_out{false};
constexpr std::chrono::seconds kAllocationLatchTimeout{30};

struct AllocationMockScope {
  AllocationMockScope() : previous_(allocation_mock_armed.exchange(true)) {}
  ~AllocationMockScope() { disarm(); }
  AllocationMockScope(const AllocationMockScope&) = delete;
  AllocationMockScope& operator=(const AllocationMockScope&) = delete;
  void disarm() {
    if (active_) {
      allocation_mock_armed = previous_;
      active_ = false;
    }
  }
  bool previous_ = false;
  bool active_ = true;
};

// Scoped sessions share the pool. Any OFF quote or anonymous allocation is a regression.
bool paged_owner_huge = false;
int scoped_allocations = 0;
int off_quotes = 0;
constexpr uint64_t kHugeHost = uint64_t(1) << 60;

int paged_bill(flyx_bmodel* bm, const flyx_seq_layout* layout, flyx_seq_size* out) {
  if (cpu->seq_size(bm, layout, out) != 0) return -1;
  const int32_t mode = layout ? layout->paged_kv : FLYX_PAGED_KV_LIVE;
  out->device = 8;
  out->unpaged_device = 8;
  out->host = uint64_t(layout ? layout->max_ctx : 0) * host_per_position;
  out->host_mapped = out->host;
  out->paged = mode == FLYX_PAGED_KV_OWNER ? 1 : 0;
  if (allocation_mock_armed.load() && mode == FLYX_PAGED_KV_OFF) ++off_quotes;
  if (paged_owner_huge && mode == FLYX_PAGED_KV_SESSION)
    out->host = out->host_mapped = kHugeHost;
  return 0;
}

int paged_geometry(flyx_bmodel* bm, const flyx_seq_layout* layout, flyx_seq_size* out, int32_t* homes, int32_t n) {
  if (!bm || !layout || !out || n < 0 || (n > 0 && !homes)) return -1;
  if (paged_bill(bm, layout, out) != 0) return -1;
  for (int32_t i = 0; i < std::min(n, out->n_kv_home); ++i) homes[i] = FLYX_KV_HOME_ARENA;
  return 0;
}

int paged_allocate(flyx_bmodel* model, const flyx_seq_layout* layout, flyx_seq** seq) {
  if (allocation_mock_armed.load()) {
    if (!layout || !layout->session_id || layout->paged_kv != FLYX_PAGED_KV_SESSION) return -1;
    ++scoped_allocations;
  }
  return cpu->seq_new_in(model, layout, seq);
}

// The geometry entry of the same adapter bill: a unified manifest load quotes a session through seq_kv_geometry,
// not seq_size, so the adapter's host bill must ride on both or the geometry route (the CPU backend's own, host 0)
// silently replaces it and no host budget is ever refused. Fill from the CPU backend's geometry, then re-bill.
int host_geometry(flyx_bmodel* bm, const flyx_seq_layout* layout, flyx_seq_size* out, int32_t* homes, int32_t n) {
  if (!bm || !layout || !out || n < 0 || (n > 0 && !homes)) return -1;
  if (cpu->seq_kv_geometry(bm, layout, out, homes, n) != 0) return -1;
  const int32_t dev = std::min(layout->device_positions, layout->max_ctx);
  out->device = 8;
  out->device_positions = dev;
  out->host = uint64_t(layout->max_ctx - dev) * host_per_position;
  out->host_mapped = out->host;
  out->paged = 0;
  return 0;
}

int allocate(flyx_bmodel* model, const flyx_seq_layout* layout, flyx_seq** seq) {
  if (!allocation_mock_armed.load()) return cpu->seq_new_in(model, layout, seq);  // load/warm-up: pass through
  if (++allocations == 1) {
    entered.set_value();
    if (resume.get_future().wait_for(kAllocationLatchTimeout) != std::future_status::ready) {
      allocation_latch_timed_out = true;
      std::fprintf(stderr, "FAIL allocator latch: not released within %lld s; returning FLYX_ERR_OOM\n",
                   static_cast<long long>(kAllocationLatchTimeout.count()));
      return FLYX_ERR_OOM;
    }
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
  delegated.seq_kv_geometry = host_geometry;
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
    AllocationMockScope allocation_mock;  // armed before the worker starts: its first allocation is the formal one
    std::thread worker([&] { first_ok = first.init(&first_error); });
    const bool pending = entered.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    check(pending, "first session reached the allocator within 5 s");
    if (pending) {
      check(engine.sessions_that_fit() == 0, "the pending allocation holds the only host slot");
      check(!second.init(&second_error) && second_error.find("--kv-ram") != std::string::npos && allocations == 1,
            "another caller is refused before entering the allocator");
    }
    resume.set_value();
    worker.join();  // bounded even if never released: the latch wait above times out and fails the init
    check(!allocation_latch_timed_out.load(), "the allocator latch was released by the test, not by its timeout");
    check(first_ok && engine.sessions_that_fit() == 0, "the session holds its slot through its lifetime");
  }
  check(engine.sessions_that_fit() == 1 && engine.ledger().used() == idle_device_bytes,
        "closing the session gives both budgets back");
  {
    Session retry(&engine);
    AllocationMockScope allocation_mock;
    failures_left = 1;
    check(!retry.init(&err) && err.find("seq_new:") != std::string::npos && engine.host_in_use() == 0 &&
              engine.sessions_that_fit() == 1 && engine.ledger().used() == idle_device_bytes,
          "a backend allocation failure gives both budgets back");
    check(retry.init(&err) && engine.sessions_that_fit() == 0, "the failed allocation can be retried");
  }
  // The device is unmetered here. Only host byte pressure can cause these evictions.
  PrefixCache cache(&engine, 2);
  AllocationMockScope cache_allocation_mock;  // formal cache acquisitions below count; no load runs in this span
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
  cache_allocation_mock.disarm();  // the loads and pools below arm their own formal periods
  cache.clear();
  {
    PrefixCache pool(&engine, 4);
    AllocationMockScope allocation_mock;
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
    AllocationMockScope allocation_mock;  // armed only after load: its calibration allocations were pass-through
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
    AllocationMockScope allocation_mock;  // armed only after load, as above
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
    const uint64_t grow_finds_before = store.find_calls();
    auto* next = pool.acquire(larger, request.prompt, {}, &choice, &err);
    observe_allocation = {};
    const uint64_t max_finds_per_eval = tiered.api()->replay_head ? 2 : 1;
    // 1 eval before park + 1 eval after store mutation + 1 call inside observe_allocation; release reuses cache.
    const uint64_t grow_finds = store.find_calls() - grow_finds_before;
    check(grow_finds <= 2 * max_finds_per_eval + 1,
          "growing-history acquire invalidates on park mutation and reuses restore cache across release");
    check(next && pool.size() == 1 && generate(*next, request, {}, &result, &err) == 0 &&
              result.usage.reused_tokens == 320 && result.reuse.find("host memory") != std::string::npos,
          "a compatible snapshot carries the original prompt into the larger sequence");
  }
  {
    // PrefixCache::acquire() eviction loop memoizes restore lookup across park/release/OOM retries
    // without redundant SnapshotStore::find() scans while preserving exact eviction and restore protection.
    options.max_ctx = 64;
    host_per_position = 128;
    options.kv_ram = 12288;
    Engine tiered;
    if (!tiered.load(argv[1], options, &err)) return 1;
    AllocationMockScope allocation_mock;
    SnapshotStore store(12288, 4096);
    auto snapshot = *cpu;
    snapshot.snapshot_bytes = [](flyx_seq*, int, int, uint64_t* n) { *n = 16; return 0; };
    snapshot.snapshot_save = [](flyx_seq*, int, int, const flyx_host_pieces* dst, uint64_t) {
      *static_cast<int*>(dst->pieces[0]) = 77;
      return 2;
    };
    snapshot.snapshot_load = [](flyx_seq*, const flyx_host_pieces* src, uint64_t, int) {
      return *static_cast<const int*>(src->pieces[0]) == 77 ? 2 : -1;
    };
    std::vector<int32_t> prompt{1, 2, 3};
    if (!store.put(&snapshot, nullptr, 0, {1, 2}, &err) || !store.put(&snapshot, nullptr, 0, {4, 5}, &err)) return 1;
    PrefixCache pool(&tiered, 4, &store);
    const auto tiny = tiered.plan_for_capacity(8);  // 1024 host bytes
    const auto med = tiered.plan_for_capacity(32);  // 4096 host bytes
    PrefixCache::Choice c1, c2, c3, grow;
    check(pool.acquire(tiny, {}, {}, &c1, &err) != nullptr && pool.acquire(tiny, {}, {}, &c2, &err) != nullptr &&
              pool.acquire(tiny, {}, {}, &c3, &err) != nullptr,
          "memoization test: seeded 3 tiny idle slots");
    const uint64_t max_finds_per_eval = tiered.api()->replay_head ? 2 : 1;
    const uint64_t before = store.find_calls();
    failures_left = 2;  // forces 2 OOM retries + 2 idle victim evictions before succeeding on attempt 3
    auto* got = pool.acquire(med, prompt, {}, &grow, &err);
    failures_left = 0;
    const uint64_t finds = store.find_calls() - before;
    const auto* held = store.find(prompt, 2, 0);
    check(got && got->capacity() == 32 && pool.size() == 2 && held &&
              store.load(&snapshot, got->seq(), *held, 3, &err) == 2 && !store.find({4, 5}, 2, 0) &&
              finds <= max_finds_per_eval,
          "PrefixCache::acquire eviction & OOM retry loop memoizes restore lookup without redundant find() scans");
    pool.clear();
  }
  {
    // Both sessions must use scoped page mappings. Under pressure protect active and
    // selected histories, then release only the idle peer.
    host_per_position = 1;
    auto paged = *cpu;
    paged.seq_size = paged_bill;
    paged.seq_kv_geometry = paged_geometry;
    paged.seq_new_in = paged_allocate;
    flyx_test_delegate(&paged);
    EngineOptions opt;
    opt.backend = "test-host-kv";
    opt.max_ctx = 64;
    opt.speculative = false;
    Engine paged_engine;
    if (!paged_engine.load(argv[1], opt, &err)) return 1;
    AllocationMockScope allocation_mock;
    check(paged_engine.unified_loop_available(), "the shared KV scenario runs on the unified path");
    PrefixCache pool(&paged_engine, 2);
    const auto plan8 = paged_engine.plan_for_capacity(8);
    PrefixCache::Choice owner_choice;
    auto* owner = pool.acquire(plan8, {}, {}, &owner_choice, &err);
    check(owner && scoped_allocations == 1 && pool.size() == 1, "first scoped session created");
    PrefixCache::Choice second_choice;
    auto* second = pool.acquire(plan8, {}, {}, &second_choice, &err);
    check(owner && second && second != owner && pool.size() == 2 && scoped_allocations == 2 &&
              owner->plan_session_id() != second->plan_session_id() && !off_quotes,
          "the second session gets its own ID without an OFF quote");
    if (owner && second && second != owner) {
      second->set_in_use(true);
      check(!pool.release_idle_prefix(owner) && pool.size() == 2, "pressure protects active and selected sessions");
      second->set_in_use(false);
      check(pool.release_idle_prefix(owner) && pool.size() == 1 && pool.slots().front().id == owner_choice.id,
            "release the idle peer while keeping the incoming history");
    }
    if (owner && pool.size() == 1) {
      // Room for the weights: of the conversations at rest beside a continuing one, those asked for leave.
      PrefixCache::Choice peer, incoming;
      auto* third = pool.acquire(plan8, {}, {}, &peer, &err);
      check(third && pool.at_rest(nullptr) == std::vector<Session*>{owner, third} &&
                pool.at_rest(owner) == std::vector<Session*>{third},
            "the conversations at rest come least recently used first, without the one kept");
      pool.make_way(1, owner, 8, &incoming);
      check(!incoming.place && pool.size() == 1 && pool.slots().front().id == owner_choice.id,
            "a continuing conversation's peer leaves, and the conversation keeps its own session");
      // A new conversation takes the slot of one that leaves over: no session is made for it.
      const int made = scoped_allocations;
      pool.make_way(1, nullptr, 8, &incoming);
      check(incoming.place == owner_choice.id && pool.size() == 1 &&
                pool.acquire(plan8, {}, {}, &incoming, &err) == owner && scoped_allocations == made,
            "a new conversation takes the place of the one at rest without a new session");
      PrefixCache::Choice larger;
      pool.make_way(1, nullptr, 16, &larger);
      check(!larger.place && pool.size() == 0, "a slot too small for the new conversation is released");
      owner = pool.acquire(plan8, {}, {}, &owner_choice, &err);
    }
    if (owner && pool.size() == 1) {
      // A session made ahead, beside the conversation there: one at a time, in a free slot.
      check(pool.has_room(plan8), "a free slot and room for a session");
      auto* ahead = pool.reserve(plan8, &err);
      check(ahead && ahead != owner && pool.reserved() == ahead && pool.size() == 2 && !pool.has_room(plan8) &&
                !pool.reserve(plan8, &err),
            "one session is made ahead");
      check(!pool.makes_one(nullptr) && pool.at_rest(nullptr) == std::vector<Session*>{owner} &&
                pool.at_rest(owner) == std::vector<Session*>{ahead},
            "it waits for a new conversation, and is at rest beside a continuing one");
      const int made = scoped_allocations;
      PrefixCache::Choice fresh;
      check(pool.acquire(plan8, {}, {}, &fresh, &err) == ahead && !pool.reserved() && scoped_allocations == made,
            "the new conversation takes it: none is made for it");
      check(pool.release_idle_prefix(owner) && pool.size() == 1 && pool.reserve(plan8, &err) &&
                pool.release_idle_prefix(owner) && !pool.reserved() && pool.size() == 1,
            "under pressure the session made ahead goes");
      // One a new conversation has outgrown gives its slot up; the conversation at rest beside it stays.
      const bool reserved = pool.reserve(plan8, &err) != nullptr;
      PrefixCache::Choice wide;
      auto* grown = pool.acquire(paged_engine.plan_for_capacity(16), {}, {}, &wide, &err);
      check(reserved && grown && grown->capacity() >= 16 && !pool.reserved() && pool.size() == 2 &&
                pool.at_rest(grown) == std::vector<Session*>{owner} && pool.release_idle_prefix(owner),
            "a longer new conversation takes the slot of the session made ahead, not a conversation's");
    }
    paged_owner_huge = true;
    PrefixCache::Choice plain;
    auto* refused = pool.acquire(plan8, {}, {}, &plain, &err);
    check(!refused && plain.pressure && plain.need_host == plan8.size.host && pool.size() == 1 &&
              pool.slots().front().id == owner_choice.id,
          "fixed arena pressure waits without moving the selected history");
    paged_owner_huge = false;
    check(!off_quotes, "no private quote on a scoped session budget refusal");
    pool.clear();
    flyx_test_delegate(&delegated);
  }
  {
    // PrefixCache::discard() and discard_idle() drop slots without parking into RAM, and live host/pinned headroom
    // clamps SnapshotStore's budget dynamically when OS memory or pinned headroom tightens.
    static uint64_t mock_pinned_usage = 0, mock_pinned_cap = 0;
    mock_pinned_usage = mock_pinned_cap = 0;
    auto live = *cpu;
    live.seq_size = [](flyx_bmodel*, const flyx_seq_layout* layout, flyx_seq_size* size) {
      const int dev = std::min(layout->device_positions, layout->max_ctx);
      const uint64_t host = uint64_t(layout->max_ctx - dev) * host_per_position;
      *size = {8, host, dev, 0, 0, host};
      return 0;
    };
    live.seq_kv_geometry = host_geometry;
    live.host_pinned = [](uint64_t* usage, uint64_t* cap) {
      *usage = mock_pinned_usage;
      *cap = mock_pinned_cap;
      return 0;
    };
    live.host_alloc = [](uint64_t bytes) -> void* { return new uint8_t[bytes]; };
    live.host_free = [](void* p) { delete[] static_cast<uint8_t*>(p); };
    host_per_position = 32;
    flyx_test_delegate(&live);
    EngineOptions live_opt;
    live_opt.backend = "test-host-kv";
    live_opt.max_ctx = 64;
    live_opt.speculative = false;
    live_opt.kv_gpu = 0;
    live_opt.kv_ram = 20480;
    live_opt.kv_method = "exact";
    Engine live_engine;
    if (!live_engine.load(argv[1], live_opt, &err)) return 1;
    SnapshotStore store(3 * 4096, 4096);
    PrefixCache pool(&live_engine, 3, &store);
    const auto small8 = live_engine.plan_for_capacity(8);
    PrefixCache::Choice c1, c2, c3;
    auto* s1 = pool.acquire(small8, {}, {}, &c1, &err);
    auto* s2 = pool.acquire(small8, {}, {}, &c2, &err);
    auto* s3 = pool.acquire(small8, {}, {}, &c3, &err);
    check(s1 && s2 && s3 && pool.size() == 3, "discard test: acquired 3 sessions");
    if (s1 && s2 && s3) {
      s1->set_in_use(true);
      check(pool.any_in_use(), "any_in_use() reports true while a slot is busy");
      check(!pool.discard(s1) && pool.size() == 3, "discard() refuses an in-use session");
      check(pool.discard(s2) && !pool.discard(s2) && pool.size() == 2 && store.size() == 0,
            "discard() removes a non-busy session without parking");
      check(pool.discard_idle() == 1 && pool.size() == 1 && pool.slots().front().id == c1.id && store.size() == 0,
            "discard_idle() removes all idle sessions without parking while preserving busy ones");
      s1->set_in_use(false);
      check(!pool.any_in_use(), "any_in_use() reports false when all slots are idle");
      check(pool.discard(s1) && pool.size() == 0 && live_engine.host_in_use() == 0,
            "discard() releases the final session and its host lease");
    }
    // Live OS host headroom: healthy full cache does NOT self-evict when avail == keep, while genuine deficits
    // (including available == 0) tighten SnapshotStore cleanly.
    check(store.make_ready(live_engine.api(), 2) && store.make_ready(live_engine.api(), 2) &&
              store.reserved() == 2 * 4096 && store.pinned_reserved() == 2 * 4096,
          "live headroom test: pre-allocated 2 backend-owned pinned spare pieces");
    const auto make_host_mem = [&](uint64_t avail_delta_from_keep, bool sub_delta, bool force_zero_avail) {
      os::HostMemory m;
      m.total = m.host_total = 16ull << 30;
      m.watermark_headroom = 8192;
      const uint64_t keep = plan::host_keep(m, live_engine.host_keep_profile());
      const uint64_t avail = force_zero_avail ? 0
                             : sub_delta      ? (keep > avail_delta_from_keep ? keep - avail_delta_from_keep : 0)
                                              : keep + avail_delta_from_keep;
      m.available = m.host_available = avail;
      return m;
    };
    {
      const os::ScopedHostMemoryForTest balanced([&] { return make_host_mem(0, false, false); });
      pool.refresh_cache_budget();
      check(store.budget() == 2 * 4096 && store.reserved() == 2 * 4096 && store.pinned_reserved() == 2 * 4096,
            "healthy full RAM cache does not self-evict when live OS available == keep");
    }
    {
      const os::ScopedHostMemoryForTest deficit([&] { return make_host_mem(4096, true, false); });
      pool.refresh_cache_budget();
      check(store.budget() == 4096 && store.reserved() == 4096 && store.pinned_reserved() == 4096,
            "live OS deficit of 1 piece shrinks SnapshotStore proportionally without wiping it");
    }
    {
      const os::ScopedHostMemoryForTest zero_avail([&] { return make_host_mem(0, false, true); });
      pool.refresh_cache_budget();
      check(store.budget() == 0 && store.reserved() == 0 && store.pinned_reserved() == 0,
            "live OS available == 0 still clamps SnapshotStore to zero (mem.total > 0 guard)");
    }
    // Live pinned headroom: healthy full pinned cache does NOT self-evict, no double reserve subtraction (cap < 512M),
    // and external pinned pressure shrinks or empties the store proportionally.
    {
      const os::ScopedHostMemoryForTest roomy([] {
        os::HostMemory m;
        m.total = m.host_total = 16ull << 30;
        m.available = m.host_available = 8ull << 30;
        return m;
      });
      mock_pinned_cap = mock_pinned_usage = 0;
      pool.refresh_cache_budget();
      check(store.budget() == 3 * 4096 && store.make_ready(live_engine.api(), 2) &&
                store.make_ready(live_engine.api(), 2) && store.pinned_reserved() == 2 * 4096,
            "restored headroom lets SnapshotStore budget recover and re-pin 2 spare pieces");
      // pinned_cap == 2*4096 (<< 512 MiB) and pinned_usage == 2*4096 (all store's own): must NOT self-evict or
      // subtract pinned_left's reserve a second time!
      mock_pinned_cap = 2 * 4096;
      mock_pinned_usage = 2 * 4096;
      pool.refresh_cache_budget();
      check(store.budget() == 2 * 4096 && store.reserved() == 2 * 4096 && store.pinned_reserved() == 2 * 4096,
            "healthy full pinned store does not self-evict and does not double-subtract pinned_left reserve");
      // External pinned usage of 4096 (total usage = 3*4096, store = 2*4096 -> other = 4096 -> room = 4096).
      mock_pinned_usage = 3 * 4096;
      pool.refresh_cache_budget();
      check(store.budget() == 4096 && store.reserved() == 4096 && store.pinned_reserved() == 4096,
            "external pinned usage shrinks SnapshotStore proportionally");
      // Once usage reflects the freed piece (total usage = 2*4096, store = 4096 -> other = 4096), steady state holds.
      mock_pinned_usage = 2 * 4096;
      pool.refresh_cache_budget();
      check(store.budget() == 4096 && store.reserved() == 4096 && store.pinned_reserved() == 4096,
            "pinned headroom clamp reaches fixed point without further self-eviction");
      // External pinned usage consumes entire cap (total usage = 3*4096, store = 4096 -> other = 2*4096 -> room = 0).
      mock_pinned_usage = 3 * 4096;
      pool.refresh_cache_budget();
      check(store.budget() == 0 && store.reserved() == 0 && store.pinned_reserved() == 0,
            "exhausted live host_pinned headroom clamps SnapshotStore budget to zero");
      mock_pinned_cap = mock_pinned_usage = 0;
      pool.refresh_cache_budget();
      check(store.budget() == 3 * 4096, "cleared pinned cap restores full SnapshotStore budget");
    }
    // Regression for restore-pointer UAF in release_idle_prefix() and make_way():
    // when live OS budget drops to 0 during save_if_resident(), restore is evicted and must be cleared for callers
    // so subsequent iterations and trailing cache_room() never dereference a freed Entry*.
    {
      auto snap_api = live;
      snap_api.snapshot_bytes = [](flyx_seq*, int, int, uint64_t* n) { *n = 16; return 0; };
      snap_api.snapshot_save = [](flyx_seq*, int, int, const flyx_host_pieces* dst, uint64_t) {
        *static_cast<int*>(dst->pieces[0]) = 91;
        return 2;
      };
      std::vector<int32_t> p_restore{1, 2, 3};
      std::vector<int32_t> p_res{10, 11, 12, 13};
      GenerateRequest prefill_req;
      prefill_req.prompt = p_res;
      prefill_req.prefill_only = true;
      prefill_req.max_new_tokens = 1;
      const auto full_plan = live_engine.plan_for_capacity(request_capacity(live_engine, prefill_req));
      {
        const os::ScopedHostMemoryForTest roomy([] {
          os::HostMemory m;
          m.total = m.host_total = 16ull << 30;
          m.available = m.host_available = 8ull << 30;
          return m;
        });
        pool.refresh_cache_budget();
        check(store.put(&snap_api, nullptr, 0, {1, 2}, &err), "restore-UAF setup: seeded restore entry");
        const auto* restore_entry = store.find(p_restore, 2, 0);
        PrefixCache::Choice k1, k2;
        auto* keep = pool.acquire(full_plan, {}, {}, &k1, &err);
        auto* victim = pool.acquire(full_plan, {}, {}, &k2, &err);
        GenerateResult gr;
        check(restore_entry && keep && victim && generate(*victim, prefill_req, {}, &gr, &err) == 0 &&
                  victim->resident_tokens() == p_res.size(),
              "restore-UAF setup: resident victim ready for release_idle_prefix");
        {
          const os::ScopedHostMemoryForTest zero_budget([&] { return make_host_mem(0, false, true); });
          check(pool.release_idle_prefix(keep, restore_entry) && pool.size() == 1 && store.reserved() == 0 &&
                    store.size() == 0,
                "release_idle_prefix() clears evicted restore pointer before trailing cache_room()");
        }
        // Now exercise make_way() with 2 leaving resident sessions so iteration 1 evicts restore and iteration 2 +
        // trailing cache_room() run safely with restore cleared.
        pool.refresh_cache_budget();
        check(store.put(&snap_api, nullptr, 0, {1, 2}, &err), "make_way UAF setup: re-seeded restore entry");
        const auto* restore2 = store.find(p_restore, 2, 0);
        PrefixCache::Choice k3, k4;
        auto* v1 = pool.acquire(full_plan, {}, {}, &k3, &err);
        auto* v2 = pool.acquire(full_plan, {}, {}, &k4, &err);
        check(restore2 && v1 && v2 && generate(*v1, prefill_req, {}, &gr, &err) == 0 &&
                  v1->resident_tokens() == p_res.size() && generate(*v2, prefill_req, {}, &gr, &err) == 0 &&
                  v2->resident_tokens() == p_res.size(),
              "make_way UAF setup: 2 resident idle victims ready");
        {
          const os::ScopedHostMemoryForTest zero_budget([&] { return make_host_mem(0, false, true); });
          PrefixCache::Choice mw;
          pool.make_way(2, keep, 16, &mw, restore2);
          check(pool.size() == 1 && store.reserved() == 0 && store.size() == 0,
                "make_way() clears evicted restore pointer across multi-victim loop and trailing cache_room()");
        }
        pool.clear();
      }
    }
    flyx_test_delegate(&delegated);
  }
  return failures != 0;
}
