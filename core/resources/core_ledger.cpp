// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/resources/core_ledger.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace flyx::resources {
namespace {

thread_local int t_depth = 0;  // this thread's leases held: only the outermost takes a core

// The quota rounded down (at least one); 0 without one.
int quota_cores(const CpuBudget& b) { return b.quota > 0 ? std::max(1, int(std::floor(b.quota + 1e-9))) : 0; }

int usable_cores(const CpuBudget& b) {
  const int logical = std::max(1, b.logical);
  const int cores = b.cores > 0 ? std::min(b.cores, logical) : std::max(1, logical / 2);
  return b.quota > 0 ? std::min(quota_cores(b), cores) : cores;
}

}  // namespace

CoreLedger::CoreLedger(const CpuBudget& budget, std::string brand)
    : budget_(budget), brand_(std::move(brand)), usable_(usable_cores(budget)) {
  std::lock_guard lock(mu_);
  update_locked();
}

CoreLedger& CoreLedger::process() {
  static CoreLedger ledger(cpu_budget(), cpu_brand());
  return ledger;
}

int32_t CoreLedger::quota_milli() const {
  return budget_.quota > 0 ? int32_t(std::lround(budget_.quota * 1000.0)) : 0;
}

int CoreLedger::leases() const {
  std::lock_guard lock(mu_);
  return leased_;
}

void CoreLedger::update_locked() {
  // The pools' threads and the leases' cores within the quota: the pools keep theirs while it has room beside them.
  const int pools = budget_.quota > 0 ? std::clamp(quota_cores(budget_) - leased_, 1, usable_) : usable_;
  cap_.store(pools, std::memory_order_release);
}

CoreLedger::Lease CoreLedger::lease() {
  if (t_depth++ > 0) return Lease(this, false);
  std::lock_guard lock(mu_);
  ++leased_;
  update_locked();
  return Lease(this, true);
}

void CoreLedger::Lease::release() {
  if (!ledger_) return;
  --t_depth;
  if (owns_) {
    std::lock_guard lock(ledger_->mu_);
    --ledger_->leased_;
    ledger_->update_locked();
  }
  ledger_ = nullptr;
  owns_ = false;
}

CoreLedger::Lease& CoreLedger::Lease::operator=(Lease&& o) noexcept {
  if (this != &o) {
    release();
    ledger_ = o.ledger_;
    owns_ = o.owns_;
    o.ledger_ = nullptr;
  }
  return *this;
}

}  // namespace flyx::resources
