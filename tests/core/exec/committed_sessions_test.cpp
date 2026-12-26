// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The committed sessions' budget (core/exec/committed_sessions.h): N = max(1, --sessions) sessions, the first at
// B1 (FLYX_PAGED_KV_OWNER's dry build, the paged K/V slots' owner) and each other at Bn (FLYX_PAGED_KV_OFF's), every
// session already made off a live figure and never taken from it again, one leased or in flight still pending, all at
// Bn once an owner holds the slots; the reserve one bound of --vram-reserve and both floors.  Then the Engine's side:
// the owner count the Session side notes, and the counts it reads (the same where session_mu_ is held elsewhere).
#include <cstdint>
#include <future>
#include <string>
#include <thread>

#include "core/exec/engine.h"
#include "core/plan/budget.h"
#include "core/resources/ledger.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;
constexpr uint64_t kGranule = 2 * kMiB;
constexpr int64_t kNoReserveFlag = -1;

// B1 = 300 MiB (its K/V in the pool: 1200 MiB in all, 300 outside it), Bn = 900 MiB (all of it its own).
exec::CommittedSessionBills bills_300_900() {
  flyx_seq_size owner{}, off{};
  owner.device = 1200 * kMiB;
  owner.unpaged_device = 300 * kMiB;
  owner.paged = 1;
  owner.pinned = 64 * kMiB;
  owner.host = 80 * kMiB;
  owner.host_mapped = 16 * kMiB;
  owner.graph_device = 48 * kMiB;
  owner.graph_batch_device = 12 * kMiB;
  off.device = 900 * kMiB;
  off.unpaged_device = 900 * kMiB;
  off.pinned = 96 * kMiB;
  off.host = 128 * kMiB;
  off.host_mapped = 32 * kMiB;
  off.graph_device = 48 * kMiB;
  off.graph_batch_device = 12 * kMiB;
  return exec::committed_session_bills(owner, off);
}

exec::SessionCounts counts(int committed, int leased, int in_flight, int owners) {
  exec::SessionCounts c;
  c.committed = committed;
  c.leased = leased;
  c.in_flight = in_flight;
  c.paged_owners = owners;
  return c;
}

exec::PendingSessions pending_of(const exec::SessionCounts& c) {
  return exec::pending_sessions(bills_300_900(), c.committed, exec::sessions_in_live_free(c), c.paged_owners > 0);
}

void check_bills() {
  const exec::CommittedSessionBills b = bills_300_900();
  check(b.known, "both dry builds sized: the bills are known");
  check(b.first_device == 300 * kMiB, "B1 is the owner's device bytes outside the paged pool (300 of 1200)");
  check(b.additional_device == 900 * kMiB, "Bn is the non-owner's whole device bill (900)");
  check(b.first_pinned == 64 * kMiB && b.additional_pinned == 96 * kMiB, "pinned: 64 first, 96 each other");
  check(b.first_host == 80 * kMiB && b.additional_host == 128 * kMiB, "host: 80 first, 128 each other");
  check(b.first_unmapped == 64 * kMiB && b.additional_unmapped == 96 * kMiB,
        "unmapped: host less host_mapped (80-16, 128-32)");
  check(b.graph_device == 48 * kMiB && b.graph_batch_device == 12 * kMiB,
        "round-graph room carried from seq_size (48 MiB own, 12 MiB batch)");
  flyx_seq_size cpu{};
  cpu.device = 700 * kMiB;  // a backend reporting no unpaged part: its whole bill
  const exec::CommittedSessionBills c = exec::committed_session_bills(cpu, cpu);
  check(c.first_device == 700 * kMiB && c.additional_device == 700 * kMiB, "no unpaged part: the whole device bill");
}

void check_pending_n2() {
  // N = 2, nothing made: B1 + Bn.
  exec::PendingSessions p = pending_of(counts(2, 0, 0, 0));
  check(p.sessions == 2 && !p.owner_taken, "N=2, none made: both pending, the slots free");
  check(p.device == 1200 * kMiB, "N=2, none made: B1 + Bn = 300 + 900");
  check(p.pinned == 160 * kMiB && p.host == 208 * kMiB && p.unmapped == 160 * kMiB,
        "N=2, none made: every tier first + additional (64+96, 80+128, 64+96)");
  // One made, the owner: the other at Bn.
  p = pending_of(counts(2, 1, 0, 1));
  check(p.sessions == 1 && p.owner_taken && p.device == 900 * kMiB, "N=2, the owner made: the other at Bn (900)");
  check(p.pinned == 96 * kMiB && p.host == 128 * kMiB, "N=2, the owner made: pinned and host at Bn's too");
  // Both made: nothing pending, whatever owns the slots.
  p = pending_of(counts(2, 2, 0, 1));
  check(p.sessions == 0 && p.device == 0 && p.pinned == 0 && p.host == 0 && p.unmapped == 0,
        "N=2, both made: nothing pending (they are in the live figures already)");
  p = pending_of(counts(2, 2, 0, 0));
  check(p.sessions == 0 && p.device == 0, "N=2, both made, no owner: still nothing pending");
  // More made than committed (a server past its limit): never negative.
  p = pending_of(counts(2, 3, 0, 1));
  check(p.sessions == 0 && p.device == 0, "three made of two committed: nothing pending, never wrapped");
}

void check_leased_not_made() {
  // One leased, its build in flight: in no live figure yet, so pending at B1 (it is the slots' would-be owner).
  exec::SessionCounts c = counts(2, 1, 1, 0);
  check(exec::sessions_in_live_free(c) == 0, "leased and in flight: not counted made");
  check(pending_of(c).device == 1200 * kMiB, "leased and in flight: both still pending (B1 + Bn)");
  // Made, its owner noted, its count not yet dropped (EngineAdmission::make notes before it lands): over, never under.
  c = counts(2, 1, 1, 1);
  check(exec::sessions_in_live_free(c) == 0 && pending_of(c).device == 1800 * kMiB,
        "owner noted, still in flight: both pending at Bn (1800: more kept, never less)");
  // One made, one in flight.
  c = counts(2, 2, 1, 1);
  check(exec::sessions_in_live_free(c) == 1 && pending_of(c).device == 900 * kMiB,
        "owner made, a non-owner in flight: the in-flight one pending at Bn");
  // A refused build gives its lease back before its count drops: never a negative count.
  c = counts(2, 0, 1, 0);
  check(exec::sessions_in_live_free(c) == 0 && pending_of(c).device == 1200 * kMiB,
        "lease back, count not yet dropped: none made, both pending");
}

void check_owner_released() {
  // The owner freed (its note gone), a non-owner still made: the next session can take the slots, at B1.
  exec::SessionCounts c = counts(2, 1, 0, 0);
  exec::PendingSessions p = pending_of(c);
  check(p.sessions == 1 && !p.owner_taken && p.device == 300 * kMiB, "owner freed, non-owner made: the other at B1");
  check(p.pinned == 64 * kMiB && p.host == 80 * kMiB, "owner freed: the pending one's pinned and host at B1's");
  // A new owner made before the old one's free was noted: two counted, still taken.
  c = counts(2, 1, 0, 2);
  check(pending_of(c).owner_taken && pending_of(c).device == 900 * kMiB, "two owners counted for a moment: taken, Bn");
}

void check_n1_and_limits() {
  check(pending_of(counts(1, 0, 0, 0)).device == 300 * kMiB, "N=1, none made: B1");
  check(pending_of(counts(0, 0, 0, 0)).device == 300 * kMiB, "session limit 0: one committed, B1");
  check(pending_of(counts(-3, 0, 0, 0)).sessions == 1, "a negative limit: one committed");
  check(pending_of(counts(1, 1, 0, 1)).device == 0, "N=1, the owner made: nothing pending");
  check(pending_of(counts(3, 0, 0, 0)).device == (300 + 2 * 900) * kMiB, "N=3, none made: B1 + 2 Bn");
  exec::CommittedSessionBills unknown;
  const exec::PendingSessions p = exec::pending_sessions(unknown, 2, 0, false);
  check(p.sessions == 2 && p.device == 0 && p.pinned == 0, "bills unknown: sessions counted, no bytes invented");
}

void check_reserve_floors() {
  const uint64_t total = 16 * kGiB;
  check(exec::session_device_reserve(total, false, kNoReserveFlag, 256 * kMiB, 0, kGranule) == 256 * kMiB,
        "no --vram-reserve: the live floor alone");
  check(exec::session_device_reserve(total, false, kNoReserveFlag, 256 * kMiB, 768 * kMiB, kGranule) == 768 * kMiB,
        "the device's floor above the live one: the device's, not their sum");
  check(exec::session_device_reserve(total, false, kNoReserveFlag, 768 * kMiB, 256 * kMiB, kGranule) == 768 * kMiB,
        "the live floor above the device's: the live one");
  check(exec::session_device_reserve(total, false, int64_t(1 * kGiB), 512 * kMiB, 256 * kMiB, kGranule) == 1 * kGiB,
        "--vram-reserve 1 GiB above both floors: 1 GiB, never 1.5");
  check(exec::session_device_reserve(total, false, int64_t(128 * kMiB), 512 * kMiB, 0, kGranule) == 512 * kMiB,
        "--vram-reserve under the floor: the floor");
}

plan::SessionRoomInputs base(uint64_t free, uint64_t reserve, uint64_t leased = 13 * kGiB) {
  plan::SessionRoomInputs in;
  in.total = 16 * kGiB;
  in.free = free;
  in.reserve = reserve;
  in.leased = leased;
  return in;
}

void check_room() {
  const exec::CommittedSessionBills b = bills_300_900();
  // N = 2, none made, 1500 free less 256 kept: room 1244, need 1200.
  exec::CommittedRoom r = exec::committed_session_room(base(1500 * kMiB, 256 * kMiB), b, counts(2, 0, 0, 0));
  check(r.in.sessions == 2 && r.in.session_bill == 300 * kMiB && r.in.additional_session_bill == 900 * kMiB,
        "room inputs: two sessions, the first at B1, each other at Bn");
  check(r.room.known && r.room.room == 1244 * kMiB && r.need == 1200 * kMiB && r.need == r.room.need,
        "room: 1500 free less 256 leaves 1244, two sessions need 1200 (session_room's need)");
  check(r.fits() && r.shortfall == 0, "room: they fit");
  check(r.room.ledger_budget == 13 * kGiB + 1244 * kMiB, "room: the ledger's budget is its leases and the room");
  // 1400 free: 56 short (the floor once, the bills once).
  r = exec::committed_session_room(base(1400 * kMiB, 256 * kMiB), b, counts(2, 0, 0, 0));
  check(!r.fits() && r.shortfall == 56 * kMiB, "1400 free: 56 short");
  // Priced at one bill for all (B1 twice) it would have fit: the second session is Bn, not B1.
  plan::SessionRoomInputs flat = base(1400 * kMiB, 256 * kMiB);
  flat.session_bill = 300 * kMiB;
  flat.sessions = 2;
  check(plan::session_room(flat).fits(), "priced at B1 for both the same report fits: the old bill under-counts");

  // The floor moves from 256 to 512 MiB: the room loses 256 exactly, once.
  const uint64_t r256 = exec::session_device_reserve(16 * kGiB, false, kNoReserveFlag, 256 * kMiB, 0, kGranule);
  const uint64_t r512 = exec::session_device_reserve(16 * kGiB, false, kNoReserveFlag, 512 * kMiB, 256 * kMiB, kGranule);
  const exec::CommittedRoom lo = exec::committed_session_room(base(1500 * kMiB, r256), b, counts(2, 0, 0, 0));
  const exec::CommittedRoom hi = exec::committed_session_room(base(1500 * kMiB, r512), b, counts(2, 0, 0, 0));
  check(lo.room.room - hi.room.room == 256 * kMiB, "a floor 256 MiB higher takes 256 MiB of room, not 512");
  check(lo.fits() && !hi.fits() && hi.shortfall == 212 * kMiB, "at 512 kept the two sessions are 212 short");

  // The owner made (its bytes out of free already): the other at Bn, not B1 + Bn again.
  r = exec::committed_session_room(base(1000 * kMiB, 256 * kMiB), b, counts(2, 1, 0, 1));
  check(r.in.sessions == 1 && r.in.session_bill == 900 * kMiB && r.need == 900 * kMiB,
        "owner made: one pending at Bn (900)");
  check(r.room.room == 744 * kMiB, "owner made, 1000 free less 256: 744 room");
  check(!r.fits() && r.shortfall == 156 * kMiB, "owner made, 1000 free less 256: 156 short of Bn");
  // A non-owner made, the owner freed: the other at B1.
  r = exec::committed_session_room(base(1000 * kMiB, 256 * kMiB), b, counts(2, 1, 0, 0));
  check(r.in.session_bill == 300 * kMiB && r.need == 300 * kMiB && r.fits(), "owner freed: one pending at B1, fits");
  // Both made: nothing pending even where the reserve exceeds free.
  r = exec::committed_session_room(base(100 * kMiB, 256 * kMiB), b, counts(2, 2, 0, 1));
  check(r.need == 0 && r.fits() && r.room.room == 0, "both made: nothing pending, fits at no room");
  // Leased, in flight: still pending.
  r = exec::committed_session_room(base(1000 * kMiB, 256 * kMiB), b, counts(2, 1, 1, 0));
  check(r.need == 1200 * kMiB && !r.fits(), "leased, in flight: both pending, 456 short");
  // No device report: nothing binds.
  plan::SessionRoomInputs none = base(0, 0);
  none.total = 0;
  r = exec::committed_session_room(none, b, counts(2, 0, 0, 0));
  check(!r.room.known && r.fits(), "no device: nothing binds");
}

void check_stored_bills() {
  exec::CommittedSessions s;
  check(s.limit() == 1 && s.committed() == 1 && !s.bills(), "before a load: one session, no bills");
  s.reset(0);
  check(s.limit() == 0 && s.committed() == 1, "the server's automatic number commits one");
  s.reset(3);
  check(s.limit() == 3 && s.committed() == 3, "three sessions");
  s.store_bills(bills_300_900(), /*epoch=*/7);
  check(s.bills() && s.bills(7) && s.bills(7)->first_device == 300 * kMiB, "stored for the sizing they were probed at");
  check(!s.bills(8), "another sizing has none of its own");
  s.store_bills({}, 8);
  check(!s.bills() && !s.bills(8), "unknown bills are none");
  s.store_bills(bills_300_900(), 8);
  s.forget_bills();
  check(!s.bills(), "forgotten");
  s.store_bills(bills_300_900(), 8);
  s.reset(2);
  check(!s.bills(), "a new load forgets the last one's");
}

void check_builds_in_flight() {
  exec::CommittedSessions s;
  ResourceLedger device;
  std::string why;
  Lease lease;
  {
    const auto lock = s.lock_counts();
    lease = device.reserve("session", "a", 300 * kMiB, &why);
    s.build_began();
  }
  exec::SessionCounts c = s.counts(device);
  check(c.leased == 1 && c.in_flight == 1 && exec::sessions_in_live_free(c) == 0, "leased, being made: not made yet");
  s.note_owner(true);
  s.build_ended();
  c = s.counts(device);
  check(c.in_flight == 0 && c.paged_owners == 1 && exec::sessions_in_live_free(c) == 1, "made, holding the slots");
}

void check_engine_owner_count() {
  auto e = std::make_unique<Engine>();
  check(e->paged_owners() == 0, "a fresh engine: no owner");
  e->note_paged_owner(true);
  check(e->paged_owners() == 1, "an owner made: 1");
  e->note_paged_owner(true);  // a new owner made before the old one's free is noted
  check(e->paged_owners() == 2, "a new owner made before the old free: 2 for a moment");
  e->note_paged_owner(false);
  check(e->paged_owners() == 1, "the old owner's free: 1, still taken");
  e->note_paged_owner(false);
  check(e->paged_owners() == 0, "the new owner's free: 0");
  e->note_paged_owner(false);
  check(e->paged_owners() == 0, "a free with none counted: ignored, never below 0");
  // Interleaved from two threads: the count ends where the notes balance.
  std::thread a([&] {
    for (int i = 0; i < 2000; ++i) {
      e->note_paged_owner(true);
      e->note_paged_owner(false);
    }
  });
  std::thread b([&] {
    for (int i = 0; i < 2000; ++i) {
      e->note_paged_owner(true);
      e->note_paged_owner(false);
    }
  });
  a.join();
  b.join();
  check(e->paged_owners() == 0, "balanced notes from two threads: 0");
}

void check_engine_counts() {
  auto e = std::make_unique<Engine>();
  check(!e->committed_session_bills().known, "an unloaded engine: no bills");
  exec::SessionCounts c = e->session_counts();
  check(c.committed == 1 && c.leased == 0 && c.in_flight == 0 && c.paged_owners == 0,
        "an unloaded engine: one committed, nothing leased");
  std::string why;
  Lease first = e->ledger().reserve("session", "a", 300 * kMiB, &why);
  Lease second = e->ledger().reserve("session", "b", 900 * kMiB, &why);
  Lease weights = e->ledger().reserve("weights", "engine", 4 * kGiB, &why);
  e->note_paged_owner(true);
  c = e->session_counts();
  check(c.leased == 2 && c.paged_owners == 1, "two session leases (weights apart), one owner");
  check(exec::sessions_in_live_free(c) == 2, "two leases, none in flight: two made");
  // session_mu_ held on another thread (as an admission holds it while it waits for resource_plan_mu_): the counts
  // are read without waiting for it, and the same as with it free.
  std::promise<void> held, done;
  std::thread holder([&] {
    auto admission = e->acquire_admission_lock(true);
    held.set_value();
    done.get_future().wait();
  });
  held.get_future().wait();
  c = e->session_counts();
  done.set_value();
  holder.join();
  check(c.leased == 2 && exec::sessions_in_live_free(c) == 2, "session_mu_ held elsewhere: read at once, two made");
  c = e->session_counts();
  check(exec::sessions_in_live_free(c) == 2, "the lock given back: two made");
  second.release();
  c = e->session_counts();
  check(c.leased == 1 && exec::sessions_in_live_free(c) == 1, "one lease back: one made");
  e->note_paged_owner(false);
  first.release();
  check(e->session_counts().leased == 0 && e->paged_owners() == 0, "all back: nothing leased, no owner");
}

}  // namespace

int main() {
  check_bills();
  check_pending_n2();
  check_leased_not_made();
  check_owner_released();
  check_n1_and_limits();
  check_reserve_floors();
  check_room();
  check_stored_bills();
  check_builds_in_flight();
  check_engine_owner_count();
  check_engine_counts();
  return flyx::test::finish("committed_sessions_test");
}
