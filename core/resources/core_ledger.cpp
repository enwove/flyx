// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/resources/core_ledger.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <utility>
#include <vector>

namespace flyx::resources {
namespace {

// Per-ledger nesting depth on this thread: only the outermost lease for a ledger takes a core.
thread_local std::vector<std::pair<const CoreLedger*, int>> t_depths;

int& thread_depth(const CoreLedger* l) {
  for (auto& [k, v] : t_depths)
    if (k == l) return v;
  t_depths.emplace_back(l, 0);
  return t_depths.back().second;
}

void drop_thread_depth(const CoreLedger* l) {
  for (auto it = t_depths.begin(); it != t_depths.end(); ++it) {
    if (it->first == l) {
      if (--it->second <= 0) t_depths.erase(it);
      return;
    }
  }
}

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
  if (!(budget_.quota > 0) || !std::isfinite(budget_.quota)) return 0;
  const double scaled = std::round(budget_.quota * 1000.0);
  return scaled >= double(INT32_MAX) ? INT32_MAX : int32_t(scaled);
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
  if (thread_depth(this)++ > 0) return Lease(this, false);
  std::lock_guard lock(mu_);
  ++leased_;
  update_locked();
  return Lease(this, true);
}

void CoreLedger::Lease::release() {
  if (!ledger_) return;
  drop_thread_depth(ledger_);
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
    o.owns_ = false;
  }
  return *this;
}

}  // namespace flyx::resources
