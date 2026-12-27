// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The sessions a load commits to: what each takes outside the shared pool, which of them are made, being made or still
// to come, and what the ones to come still need of each kind of memory.
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <optional>

#include "core/plan/budget.h"
#include "core/resources/ledger.h"
#include "flyx/backend_abi.h"

namespace flyx::exec {

// Fixed bytes outside the shared pool, per committed session. The unified path fills both
// positions from one dry build. Separate first/additional prices remain for legacy layouts.
struct CommittedSessionBills {
  bool known = false;        // the backend sized both (else nothing is pending: no bill is read as 0 bytes taken)
  uint64_t first_device = 0, additional_device = 0;
  uint64_t first_pinned = 0, additional_pinned = 0;        // page-locked host bytes (flyx_seq_size::pinned)
  uint64_t first_host = 0, additional_host = 0;            // all host bytes (flyx_seq_size::host)
  uint64_t first_unmapped = 0, additional_unmapped = 0;    // host less host_mapped: the pageable ledger's part
  uint64_t graph_device = 0, graph_batch_device = 0;       // round-graph room per session (flyx_seq_size::graph_*)
};
CommittedSessionBills committed_session_bills(const flyx_seq_size& owner, const flyx_seq_size& off);

// The committed sessions and what holds them now.  `leased` is the device ledger's session leases (one per Session
// from reserve_session until its leases go back: made, or between its lease and the end of its build); `in_flight` is
// the builds under way (CommittedSessions::build_began to build_ended: a Session counts one from its lease until its
// build made the sequence, or until the lease went back where none was made).
struct SessionCounts {
  int committed = 1;     // N = max(1, the load's session limit)
  int leased = 0;
  int in_flight = 0;
  int paged_owners = 0;  // made sequences holding the paged K/V slots (CommittedSessions::note_owner)
};
// Sessions a live figure (the device's free memory, the process's pinned usage, the RAM available) already holds:
// leased less in flight (never a session leased or in flight taken as made).  A live figure read after the counts holds
// each of them.  The one moment it counts one made that is not: a Session frees its sequence before its leases go back.
int sessions_in_live_free(const SessionCounts& c);

// What the committed sessions still take on each tier: N = max(1, committed), `counted` of them already in the
// figure the bytes are taken from (plan::pending_session_bytes per tier), all at Bn once an owner holds the slots.
struct PendingSessions {
  int sessions = 0;  // N - counted, at least 0
  bool owner_taken = false;
  uint64_t device = 0, pinned = 0, host = 0, unmapped = 0;
};
PendingSessions pending_sessions(const CommittedSessionBills& bills, int committed, int counted, bool owner_taken);

// The device bytes kept free under the sessions: --vram-reserve, the live allocator floor and the device's floor as
// one bound (their larger, never a sum), through plan::paged_prefill_device_reserve.
uint64_t session_device_reserve(uint64_t total, bool gpu_paged, int64_t user_reserve, uint64_t live_floor,
                                uint64_t device_floor, uint64_t granularity);

// The end of a unified load: its committed sessions against one live report (`in`: total, free, reserve, leased; the
// bills and sessions are filled here from `bills` and `counts`, the sessions already in `free` not taken again).
struct CommittedRoom {
  plan::SessionRoomInputs in;  // as passed to plan::session_room
  plan::SessionRoom room;
  PendingSessions pending;     // the live tiers' pending sessions (device, pinned)
  uint64_t need = 0;           // pending.device: room.need where any session is pending, else 0
  uint64_t shortfall = 0;      // need past room.room (0 where unknown)
  bool fits() const { return shortfall == 0; }
};
CommittedRoom committed_session_room(plan::SessionRoomInputs in, const CommittedSessionBills& bills,
                                     const SessionCounts& counts);

// One load's committed sessions, on any thread.  Both locks are leaves but for the ledger's own.
class CommittedSessions {
 public:
  // A load for `limit` sessions (0: the server's automatic number, one committed); the last load's bills go.
  void reset(int limit);
  int limit() const { return limit_; }
  int committed() const { return committed_.load(std::memory_order_acquire); }

  // A session's device lease and build_began() go together under this lock, and counts() reads both under it: every
  // lease it reads is made or counted in flight.  What changes outside it only lowers what counts as made: a refused
  // build gives its lease back before build_ended(), and one that made its sequence notes its owner before.
  [[nodiscard]] std::unique_lock<std::mutex> lock_counts() { return std::unique_lock(counts_mu_); }
  void build_began() { building_.fetch_add(1, std::memory_order_acq_rel); }
  void build_ended() { building_.fetch_sub(1, std::memory_order_acq_rel); }
  // A sequence holding the paged K/V slots was made, or freed (one never noted: ignored).
  void note_owner(bool live);
  int owners() const { return owners_.load(std::memory_order_acquire); }
  // device: the ledger the sessions' device leases ("session") are taken from.
  SessionCounts counts(const ResourceLedger& device) const;

  // The bills last stored, with the session sizing (Engine's session_bill_epoch_) they were probed at: any sizing's, or
  // `epoch`'s alone.
  std::optional<CommittedSessionBills> bills() const;
  std::optional<CommittedSessionBills> bills(uint64_t epoch) const;
  void store_bills(const CommittedSessionBills& bills, uint64_t epoch);
  void forget_bills();

 private:
  int limit_ = 1;
  std::atomic<int> committed_{1};
  mutable std::mutex counts_mu_;
  std::atomic<int> building_{0};
  std::atomic<int> owners_{0};
  mutable std::mutex bills_mu_;
  std::optional<CommittedSessionBills> bills_;
  uint64_t bills_epoch_ = 0;
};

}  // namespace flyx::exec
