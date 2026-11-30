// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// CoreLedger: the CPU cores this process's busy threads take, one account for all of them (RFC step 5).
//
// Built from the process's CPU budget (cpu_budget.h).  The backend's CPU pools (the CPU cold-expert path's workers or
// the hybrid's, the round's own thread among them) get pools() threads: as many as they took by themselves before,
// the physical cores within a quota.  A client that keeps a core busy beside them (a document read) takes a lease;
// under a quota each lease lowers the threads the pools may use by one (never below one), and the pools read that
// number (cap()) as they start work, so the busy threads stay within the quota and CFS never throttles them
// mid-visit.  Without a quota leases change nothing: the pools keep every core they had.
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
    Lease(Lease&& o) noexcept : ledger_(o.ledger_) { o.ledger_ = nullptr; }
    Lease& operator=(Lease&& o) noexcept;
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    ~Lease() { release(); }
    void release();
    bool held() const { return ledger_ != nullptr; }

   private:
    friend class CoreLedger;
    explicit Lease(CoreLedger* l) : ledger_(l) {}
    CoreLedger* ledger_ = nullptr;
  };
  // A core for a client that runs beside the pools while the lease is held.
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
