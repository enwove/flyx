// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// CoreLedger: the CPU cores this process's busy threads take, one account for all of them (RFC step 5).
//
// Built from the process's CPU budget (cpu_budget.h).  The backend's CPU pools (the CPU cold-expert path's workers or
// the hybrid's, the round's own thread among them) get pools() threads: as many as they took by themselves before,
// the physical cores within a quota.  A client that keeps a core busy beside them (a document read) takes a lease;
// under a quota the leases count against the quota rounded down: the pools keep their threads while it has room for
// the leases beside them (a quota above the physical cores leaves that much) and give up one for each lease past it
// (never their last), and the pools read that number (cap()) as they start work, so the busy threads stay within the
// quota and CFS never throttles them mid-visit.  Without a quota leases change nothing: the pools keep every core
// they had.  A thread holds one core at most: a lease taken on a thread that already holds one (a document read
// inside a request the server leased for) takes none.  A lease is given back on the thread that took it.
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>

#include "core/resources/cpu_budget.h"

namespace flyx::resources {

class CoreLedger {
 public:
  explicit CoreLedger(const CpuBudget& budget, std::string brand = {});
  CoreLedger(const CoreLedger&) = delete;
  CoreLedger& operator=(const CoreLedger&) = delete;
  // This process's: its budget and the CPU's brand read at first use.
  static CoreLedger& process();

  class Lease {
   public:
    Lease() = default;
    Lease(Lease&& o) noexcept : ledger_(o.ledger_), owns_(o.owns_) {
      o.ledger_ = nullptr;
      o.owns_ = false;
    }
    Lease& operator=(Lease&& o) noexcept;
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    ~Lease() { release(); }
    void release();
    bool held() const { return ledger_ != nullptr; }
    bool owns_core() const { return owns_; }  // false: nested in another lease of its thread

   private:
    friend class CoreLedger;
    Lease(CoreLedger* l, bool owns) : ledger_(l), owns_(owns) {}
    CoreLedger* ledger_ = nullptr;
    bool owns_ = false;
  };
  // A core for a client that runs beside the pools while the lease is held (none more where its thread holds one).
  Lease lease();

  const CpuBudget& budget() const { return budget_; }
  const std::string& brand() const { return brand_; }
  // The cores busy threads may take: the physical cores (half the hardware threads where they are not known) within
  // the quota rounded down; at least one.
  int usable() const { return usable_; }
  // The threads the pools may keep busy now, their submitting thread included, and the word they read it from.
  int pools() const { return cap_.load(std::memory_order_relaxed); }
  const volatile int32_t* cap() const { return reinterpret_cast<const volatile int32_t*>(&cap_); }
  // The quota in thousandths of a CPU (0: none), for the backend's measurements' keys.
  int32_t quota_milli() const;
  int leases() const;

 private:
  void update_locked();
  const CpuBudget budget_;
  const std::string brand_;
  const int usable_;
  mutable std::mutex mu_;
  int leased_ = 0;
  std::atomic<int32_t> cap_{1};
};

static_assert(sizeof(std::atomic<int32_t>) == sizeof(int32_t) && std::atomic<int32_t>::is_always_lock_free,
              "the pools read the cap as a plain 32-bit word");

}  // namespace flyx::resources
