// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a layout's flyx_seq_layout::paged_kv (ABI 113) asks of the paged K/V slots, as runtime/state.cpp's new_seq and
// seq_size apply it (backends/cuda/runtime/paged/kv_slot_policy.h) over the one owner (slot_owner.h): OFF never claims,
// LIVE claims where nobody holds the slots and else builds in its own memory, OWNER claims or is FLYX_ERR_BUSY (an
// owner, a build in flight), never its own memory instead; a dry sizing prices OWNER as if the slots were free and LIVE
// as the claim now would go; each cache's FLYX_KV_HOME_* follows the build's placement.  Builds started together behind
// a barrier: one OWNER wins, the rest are busy, the LIVE ones beside it build in their own memory.  No GPU.
#include "backends/cuda/runtime/paged/kv_slot_policy.h"
#include "backends/cuda/runtime/paged/slot_owner.h"

#include <atomic>
#include <barrier>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "tests/common/check.h"

using flyx::test::check;
namespace paged = flyx::cuda::paged;

namespace {

struct Seq {
  bool bound = false;  // it bound the slots' objects (flyx_seq::binds_paged_slots)
};

struct Model {
  paged::SlotOwner<Seq> owner;
  std::mutex mu;
  bool has_slots = true;  // a paged runtime (flyx_bmodel::paged)
};

enum class Built { own_memory, slots, busy };

// new_seq's claim, as state.cpp runs it: the claim from the mode, OWNER refused when not held, the build (binding the
// slots' objects when it may and `objects` exist), settled where the sequence is made live.  `hold` runs while the
// build is in flight (the claim held, nothing settled).
template <class Hold>
Built build(Model& m, int paged_kv, bool capture_only, bool objects, Seq* seq, Hold&& hold) {
  const paged::SlotRequest want = paged::slot_request(paged_kv, capture_only, m.has_slots);
  paged::SlotClaim<Seq> slots(m.owner, m.mu, want.wanted);
  if (want.required && !slots.held()) return Built::busy;
  seq->bound = slots.held() && objects;
  hold();
  if (!capture_only) {
    std::lock_guard<std::mutex> lock(m.mu);
    slots.settle_locked(seq, seq->bound);
  }
  return seq->bound ? Built::slots : Built::own_memory;
}
Built build(Model& m, int paged_kv, Seq* seq, bool objects = true) {
  return build(m, paged_kv, false, objects, seq, [] {});
}

// seq_size's allow_paged_kv now: the claim read under the mutex for LIVE only.
bool dry(Model& m, int paged_kv, bool can_page = true) {
  bool claimed = false;
  if (m.has_slots && paged_kv == FLYX_PAGED_KV_LIVE) {
    std::lock_guard<std::mutex> lock(m.mu);
    claimed = m.owner.claimed();
  }
  return paged::dry_takes_slots(paged_kv, m.has_slots, claimed, can_page);
}

void modes() {
  check(paged::paged_kv_mode_known(FLYX_PAGED_KV_LIVE) && paged::paged_kv_mode_known(FLYX_PAGED_KV_OFF) &&
            paged::paged_kv_mode_known(FLYX_PAGED_KV_OWNER),
        "LIVE, OFF and OWNER are modes");
  check(!paged::paged_kv_mode_known(-1) && !paged::paged_kv_mode_known(3) && !paged::paged_kv_mode_known(1 << 30),
        "a mode past OWNER, or below LIVE, is refused");
  check(FLYX_PAGED_KV_LIVE == 0, "a layout written before ABI 113 (paged_kv 0) is LIVE");

  for (bool capture : {false, true})
    for (bool has : {false, true}) {
      const std::string at = std::string(capture ? "capture-only" : "a session") + (has ? ", slots" : ", no slots");
      const auto live = paged::slot_request(FLYX_PAGED_KV_LIVE, capture, has);
      const auto off = paged::slot_request(FLYX_PAGED_KV_OFF, capture, has);
      const auto own = paged::slot_request(FLYX_PAGED_KV_OWNER, capture, has);
      check(live.wanted == (!capture && has) && !live.required, at + ": LIVE claims where it can, never required");
      check(!off.wanted && !off.required, at + ": OFF never claims");
      check(own.wanted == (!capture && has) && own.required == own.wanted,
            at + ": OWNER claims and requires it wherever there are slots to claim");
    }

  for (bool has : {false, true})
    for (bool claimed : {false, true})
      for (bool can_page : {false, true}) {
        const std::string at = std::string(has ? "slots" : "no slots") + (claimed ? ", held" : ", free") +
                               (can_page ? ", VMM" : ", no VMM");
        check(paged::dry_takes_slots(FLYX_PAGED_KV_LIVE, has, claimed, can_page) == (has && !claimed),
              at + ": a LIVE dry sizing takes what a build would claim now");
        check(!paged::dry_takes_slots(FLYX_PAGED_KV_OFF, has, claimed, can_page),
              at + ": an OFF dry sizing never takes the slots");
        check(paged::dry_takes_slots(FLYX_PAGED_KV_OWNER, has, claimed, can_page) == can_page,
              at + ": an OWNER dry sizing takes them as if free, wherever the backend pages K/V at all");
      }
  check(!paged::dry_takes_slots(7, true, false, true), "an unknown mode takes nothing (refused before it is read)");
}

void homes() {
  for (int mode : {FLYX_PAGED_KV_LIVE, FLYX_PAGED_KV_OFF, FLYX_PAGED_KV_OWNER}) {
    const std::string at = "mode " + std::to_string(mode);
    check(paged::kv_home(mode, true, true, false, false) == FLYX_KV_HOME_PAGED, at + ": bound planes are PAGED");
    check(paged::kv_home(mode, false, false, false, false) == FLYX_KV_HOME_ARENA, at + ": else the arena");
    check(paged::kv_home(mode, false, false, true, false) == FLYX_KV_HOME_HOSTED_QSA, at + ": a hosted QSA cache");
    check(paged::kv_home(mode, false, false, false, true) == FLYX_KV_HOME_TIERED, at + ": a cache in tiers");
  }
  check(paged::kv_home(FLYX_PAGED_KV_OWNER, false, true, false, false) == FLYX_KV_HOME_PAGED,
        "OWNER: an eligible cache is PAGED before the resource plan made its objects");
  check(paged::kv_home(FLYX_PAGED_KV_LIVE, false, true, false, false) == FLYX_KV_HOME_ARENA,
        "LIVE: an eligible cache without objects is where it went, the arena");
  check(paged::kv_home(FLYX_PAGED_KV_OFF, false, false, false, false) == FLYX_KV_HOME_ARENA,
        "OFF: never eligible, its real home");
  int8_t seen[5] = {};
  for (int i = 0; i < 16; ++i) {
    const int h = paged::kv_home(FLYX_PAGED_KV_OWNER, (i & 1) != 0, (i & 2) != 0, (i & 4) != 0, (i & 8) != 0);
    if (h >= 1 && h <= 4) seen[h] = 1;
    check(h != 0, "0 is never a home");
  }
  check(seen[1] && seen[2] && seen[3] && seen[4], "every FLYX_KV_HOME_* is reachable");
}

void claims() {
  {
    Model m;
    Seq a, b, c;
    check(build(m, FLYX_PAGED_KV_OWNER, &a) == Built::slots && m.owner.owner() == &a,
          "OWNER with the slots free: it owns them");
    check(build(m, FLYX_PAGED_KV_OWNER, &b) == Built::busy && m.owner.owner() == &a && !b.bound,
          "OWNER beside an owner: FLYX_ERR_BUSY, the owner kept, nothing built");
    check(build(m, FLYX_PAGED_KV_LIVE, &b) == Built::own_memory && !b.bound && m.owner.owner() == &a,
          "LIVE beside an owner: its own memory, as before ABI 113");
    check(build(m, FLYX_PAGED_KV_OFF, &c) == Built::own_memory && m.owner.owner() == &a, "OFF: its own memory");
    check(!dry(m, FLYX_PAGED_KV_LIVE) && dry(m, FLYX_PAGED_KV_OWNER) && !dry(m, FLYX_PAGED_KV_OFF),
          "dry sizing beside an owner: LIVE the non-owner's, OWNER the owner's, OFF the non-owner's");
    check(!dry(m, FLYX_PAGED_KV_OWNER, false), "OWNER where nothing pages: no slots priced");
    {
      std::lock_guard<std::mutex> lock(m.mu);
      m.owner.release(&a);
    }
    check(!m.owner.claimed() && build(m, FLYX_PAGED_KV_OWNER, &b) == Built::slots && m.owner.owner() == &b,
          "the owner freed: OWNER takes the slots");
  }
  {
    Model m;
    Seq a, b, live, off;
    Built inner = Built::slots, beside_live = Built::slots, beside_off = Built::slots;
    bool dry_live = true, dry_owner = false;
    const Built outer = build(m, FLYX_PAGED_KV_OWNER, false, true, &a, [&] {
      inner = build(m, FLYX_PAGED_KV_OWNER, &b);
      beside_live = build(m, FLYX_PAGED_KV_LIVE, &live);
      beside_off = build(m, FLYX_PAGED_KV_OFF, &off);
      dry_live = dry(m, FLYX_PAGED_KV_LIVE);
      dry_owner = dry(m, FLYX_PAGED_KV_OWNER);
    });
    check(inner == Built::busy, "OWNER beside a build in flight: FLYX_ERR_BUSY");
    check(beside_live == Built::own_memory && beside_off == Built::own_memory,
          "LIVE and OFF beside a build in flight: their own memory");
    check(!dry_live && dry_owner, "dry sizing beside a build in flight: LIVE the non-owner's, OWNER the owner's");
    check(outer == Built::slots && m.owner.owner() == &a, "the build in flight then owns them");
  }
  {
    Model m;
    Seq a, b;
    check(build(m, FLYX_PAGED_KV_OWNER, &a, /*objects=*/false) == Built::own_memory && !m.owner.claimed(),
          "OWNER before the resource plan made the objects: binds nothing, the claim given back");
    check(build(m, FLYX_PAGED_KV_OWNER, &b) == Built::slots, "and the next OWNER takes them once they exist");
  }
  {
    Model m;
    Seq a, b;
    check(build(m, FLYX_PAGED_KV_OFF, &a) == Built::own_memory && !m.owner.claimed(),
          "OFF with the slots free: never claimed, still free");
    check(build(m, FLYX_PAGED_KV_LIVE, &b) == Built::slots && m.owner.owner() == &b, "then LIVE takes them");
  }
  {
    Model m;
    m.has_slots = false;
    Seq a, b;
    check(build(m, FLYX_PAGED_KV_OWNER, &a) == Built::own_memory && build(m, FLYX_PAGED_KV_OWNER, &b) ==
              Built::own_memory && !m.owner.claimed(),
          "no slots (no paged runtime): OWNER has nothing to claim or be busy over");
    check(dry(m, FLYX_PAGED_KV_OWNER) && !dry(m, FLYX_PAGED_KV_LIVE),
          "no slots yet: OWNER still prices them (phase 3 makes them), LIVE does not");
  }
  {
    Model m;
    Seq owner, capture;
    check(build(m, FLYX_PAGED_KV_OWNER, &owner) == Built::slots, "an owner");
    check(build(m, FLYX_PAGED_KV_OWNER, true, true, &capture, [] {}) == Built::own_memory && m.owner.owner() == &owner,
          "a capture-only OWNER never claims, never busy");
  }
}

// Builds started together: one OWNER takes the slots, every other OWNER is busy, every LIVE beside them builds in its
// own memory, and whoever wins owns them afterwards.
void concurrent() {
  constexpr int kThreads = 8, kRounds = 200;
  int bad_rounds = 0;
  for (int round = 0; round < kRounds; ++round) {
    Model m;
    std::vector<Seq> seqs(kThreads);
    std::vector<Built> got(kThreads, Built::busy);
    std::barrier start(kThreads);
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t)
      threads.emplace_back([&, t] {
        const int mode = t % 4 == 3 ? FLYX_PAGED_KV_LIVE : t % 4 == 2 ? FLYX_PAGED_KV_OFF : FLYX_PAGED_KV_OWNER;
        start.arrive_and_wait();
        got[size_t(t)] = build(m, mode, &seqs[size_t(t)]);
      });
    for (auto& th : threads) th.join();
    int owners = 0, busy = 0, owner_t = -1;
    bool ok = true;
    for (int t = 0; t < kThreads; ++t) {
      const int mode = t % 4 == 3 ? FLYX_PAGED_KV_LIVE : t % 4 == 2 ? FLYX_PAGED_KV_OFF : FLYX_PAGED_KV_OWNER;
      if (got[size_t(t)] == Built::slots) ++owners, owner_t = t;
      if (got[size_t(t)] == Built::busy) {
        ++busy;
        ok = ok && mode == FLYX_PAGED_KV_OWNER;  // only OWNER is ever busy
      }
      if (mode == FLYX_PAGED_KV_OFF) ok = ok && got[size_t(t)] == Built::own_memory;
    }
    // Every OWNER that did not win was busy, unless a LIVE won (then every OWNER was busy).
    int owner_modes = 0;
    for (int t = 0; t < kThreads; ++t) owner_modes += t % 4 < 2;
    ok = ok && owners == 1 && m.owner.owner() == &seqs[size_t(owner_t)];
    ok = ok && busy == owner_modes - (owner_t % 4 < 2 ? 1 : 0);
    if (!ok) ++bad_rounds;
  }
  check(bad_rounds == 0, "builds started together: one owner, the other OWNERs busy, LIVE and OFF in their own memory (" +
                             std::to_string(bad_rounds) + " bad of " + std::to_string(kRounds) + " rounds)");
}

}  // namespace

int main() {
  modes();
  homes();
  claims();
  concurrent();
  return flyx::test::finish("kv_slot_policy_test");
}
