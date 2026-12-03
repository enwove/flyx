// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/resources/ledger.h"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace flyx {

std::string gb(uint64_t bytes) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.2f GB", bytes / 1e9);
  return buf;
}

Lease& Lease::operator=(Lease&& o) noexcept {
  if (this != &o) {
    release();
    ledger_ = o.ledger_;
    key_ = std::move(o.key_);
    bytes_ = o.bytes_;
    o.ledger_ = nullptr;
    o.bytes_ = 0;
  }
  return *this;
}

void Lease::release() {
  if (ledger_) ledger_->give_back(key_, bytes_);
  ledger_ = nullptr;
  bytes_ = 0;
}

uint64_t ResourceLedger::used_locked() const {
  uint64_t u = 0;
  for (const auto& [k, v] : held_) u += v;
  return u;
}

uint64_t ResourceLedger::used() const {
  std::lock_guard<std::mutex> lock(mu_);
  return used_locked();
}

int ResourceLedger::reservations(const std::string& category) const {
  const std::string prefix = category + ": ";
  std::lock_guard lock(mu_);
  int count = 0;
  for (auto it = held_.lower_bound(prefix); it != held_.end() && it->first.starts_with(prefix); ++it)
    ++count;
  return count;
}

uint64_t ResourceLedger::shortfall(const std::string& category, uint64_t bytes, int slots,
                                  std::optional<uint64_t> own) const {
  if (slots <= 0 || bytes == 0) return 0;
  const std::string prefix = category + ": ";
  std::lock_guard lock(mu_);
  std::vector<uint64_t> deficits;
  for (auto it = held_.lower_bound(prefix); it != held_.end() && it->first.starts_with(prefix); ++it) {
    if (own && it->second == *own) {
      own.reset();
      continue;
    }
    if (it->second < bytes) deficits.push_back(bytes - it->second);
  }
  if (deficits.size() > size_t(slots)) {
    std::sort(deficits.rbegin(), deficits.rend());
    deficits.resize(size_t(slots));
  }
  uint64_t total = 0;
  for (const uint64_t extra : deficits) {
    if (extra > UINT64_MAX - total) return UINT64_MAX;
    total += extra;
  }
  return total;
}

uint64_t ResourceLedger::available() const {
  std::lock_guard<std::mutex> lock(mu_);
  const uint64_t u = used_locked();
  return budget_ > u ? budget_ - u : 0;
}

Lease ResourceLedger::reserve(const std::string& category, const std::string& owner, uint64_t bytes,
                              std::string* why) {
  Lease l;
  const std::string key = category + ": " + owner;
  l.key_ = key;  // finish allocating the lease handle before charging bytes
  {
    std::lock_guard<std::mutex> lock(mu_);
    const uint64_t u = used_locked();
    if (bytes > UINT64_MAX - u || (budget_ && (bytes > budget_ || u > budget_ - bytes))) {
      if (why) {
        *why = key + " needs " + gb(bytes) + ", " + gb(budget_ > u ? budget_ - u : 0) + " left of " + gb(budget_) +
               " (in use:";
        for (const auto& [k, v] : held_) *why += " " + k + " " + gb(v) + ";";
        *why += ")";
      }
      return l;
    }
    held_[key] += bytes;
  }
  l.ledger_ = this;
  l.bytes_ = bytes;
  return l;
}

bool ResourceLedger::resize(Lease* lease, uint64_t bytes, std::string* why, bool past_budget) {
  if (!lease || lease->ledger_ != this) {
    if (why) *why = "not a lease of this ledger";
    return false;
  }
  std::lock_guard<std::mutex> lock(mu_);
  bool held_in_budget = true;
  if (bytes > lease->bytes_) {
    const uint64_t more = bytes - lease->bytes_, u = used_locked();
    if (more > UINT64_MAX - u) {
      if (why) *why = lease->key_ + " needs " + gb(more) + " more, past any count";
      return false;
    }
    if (budget_ && (more > budget_ || u > budget_ - more)) {
      if (why) *why = lease->key_ + " needs " + gb(more) + " more, " + gb(budget_ > u ? budget_ - u : 0) + " left";
      if (!past_budget) return false;
      held_in_budget = false;
    }
    held_[lease->key_] += more;
  } else if (const auto it = held_.find(lease->key_); it != held_.end()) {
    it->second -= std::min(it->second, lease->bytes_ - bytes);
    if (it->second == 0) held_.erase(it);
  }
  lease->bytes_ = bytes;
  return held_in_budget;
}

void ResourceLedger::give_back(const std::string& key, uint64_t bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = held_.find(key);
  if (it == held_.end()) return;
  it->second -= std::min(it->second, bytes);
  if (it->second == 0) held_.erase(it);
}

std::string ResourceLedger::report() const {
  std::lock_guard<std::mutex> lock(mu_);
  std::string s;
  uint64_t u = 0;
  for (const auto& [k, v] : held_) {
    s += (s.empty() ? "" : ", ") + k + " " + gb(v);
    u += v;
  }
  if (budget_) s += " | " + gb(u) + " of " + gb(budget_) + " budget";
  return s;
}

}  // namespace flyx
