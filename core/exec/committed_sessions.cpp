// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/committed_sessions.h"

#include <algorithm>

#include "core/plan/hand_plan.h"

namespace flyx::exec {

CommittedSessionBills committed_session_bills(const flyx_seq_size& owner, const flyx_seq_size& off) {
  const auto unmapped = [](const flyx_seq_size& s) { return s.host > s.host_mapped ? s.host - s.host_mapped : 0; };
  CommittedSessionBills b;
  b.known = true;
  // Outside the pool: the pool's K/V objects are the manifest's, and a sequence without them reports its whole bill.
  b.first_device = plan::session_device_bill(owner, /*manifest_ready=*/true);
  b.additional_device = plan::session_device_bill(off, /*manifest_ready=*/true);
  b.first_pinned = owner.pinned;
  b.additional_pinned = off.pinned;
  b.first_host = owner.host;
  b.additional_host = off.host;
  b.first_unmapped = unmapped(owner);
  b.additional_unmapped = unmapped(off);
  b.graph_device = off.graph_device;
  b.graph_batch_device = off.graph_batch_device;
  return b;
}

int sessions_in_live_free(const SessionCounts& c) { return std::max(0, c.leased - std::max(0, c.in_flight)); }

PendingSessions pending_sessions(const CommittedSessionBills& bills, int committed, int counted, bool owner_taken) {
  PendingSessions p;
  const int n = std::max(1, committed);
  p.sessions = std::max(0, n - std::max(0, counted));
  p.owner_taken = owner_taken;
  if (!bills.known) return p;
  const auto tier = [&](uint64_t first, uint64_t additional) {
    return plan::pending_session_bytes(n, counted, owner_taken, first, additional);
  };
  p.device = tier(bills.first_device, bills.additional_device);
  p.pinned = tier(bills.first_pinned, bills.additional_pinned);
  p.host = tier(bills.first_host, bills.additional_host);
  p.unmapped = tier(bills.first_unmapped, bills.additional_unmapped);
  return p;
}

uint64_t session_device_reserve(uint64_t total, bool gpu_paged, int64_t user_reserve, uint64_t live_floor,
                                uint64_t device_floor, uint64_t granularity) {
  return plan::paged_prefill_device_reserve(total, gpu_paged, user_reserve, std::max(live_floor, device_floor),
                                            granularity);
}

CommittedRoom committed_session_room(plan::SessionRoomInputs in, const CommittedSessionBills& bills,
                                     const SessionCounts& counts) {
  CommittedRoom out;
  out.pending =
      pending_sessions(bills, counts.committed, sessions_in_live_free(counts), counts.paged_owners > 0);
  // session_room prices its first session at session_bill and each later at additional_session_bill: the pending
  // ones start at B1 while the slots are free, at Bn once an owner holds them.
  in.sessions = std::max(1, out.pending.sessions);
  in.session_bill = out.pending.owner_taken ? bills.additional_device : bills.first_device;
  in.additional_session_bill = bills.additional_device;
  out.in = in;
  out.room = plan::session_room(in);
  out.need = out.pending.sessions > 0 ? out.room.need : 0;
  out.shortfall = out.room.known && out.need > out.room.room ? out.need - out.room.room : 0;
  return out;
}

void CommittedSessions::reset(int limit) {
  limit_ = limit;
  committed_.store(std::max(1, limit), std::memory_order_release);
  forget_bills();
}

void CommittedSessions::note_owner(bool live) {
  if (live) {
    owners_.fetch_add(1, std::memory_order_acq_rel);
    return;
  }
  int n = owners_.load(std::memory_order_acquire);
  while (n > 0 && !owners_.compare_exchange_weak(n, n - 1, std::memory_order_acq_rel)) {
  }
}

SessionCounts CommittedSessions::counts(const ResourceLedger& device) const {
  SessionCounts c;
  std::lock_guard lock(counts_mu_);
  c.committed = committed();
  c.leased = device.reservations("session");
  // In flight before owners: a build notes its owner before its count drops, so a count read as dropped has its owner.
  c.in_flight = building_.load(std::memory_order_acquire);
  c.paged_owners = owners();
  return c;
}

std::optional<CommittedSessionBills> CommittedSessions::bills() const {
  std::lock_guard lock(bills_mu_);
  return bills_;
}

std::optional<CommittedSessionBills> CommittedSessions::bills(uint64_t epoch) const {
  std::lock_guard lock(bills_mu_);
  return bills_epoch_ == epoch ? bills_ : std::nullopt;
}

void CommittedSessions::store_bills(const CommittedSessionBills& bills, uint64_t epoch) {
  std::lock_guard lock(bills_mu_);
  bills_ = bills.known ? std::optional(bills) : std::nullopt;
  bills_epoch_ = epoch;
}

void CommittedSessions::forget_bills() {
  std::lock_guard lock(bills_mu_);
  bills_.reset();
}

}  // namespace flyx::exec
