// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A limit on page-locked (pinned) host memory, the one form every planner check and tier allocator reads it in.
//
// "No limit" and "a limit with no room left" are different values: taking bytes off a limit saturates at a limit of
// 0 bytes, which holds nothing, and never turns into no limit.
#pragma once

#include <cstdint>

namespace flyx::plan {

class PinnedCap {
 public:
  constexpr PinnedCap() = default;  // no limit

  static constexpr PinnedCap none() { return PinnedCap(); }
  static constexpr PinnedCap of(uint64_t bytes) { return PinnedCap(true, bytes); }

  constexpr bool capped() const { return capped_; }
  // The room the limit leaves (0 without a limit: read it only where capped()).
  constexpr uint64_t bytes() const { return bytes_; }
  constexpr bool holds(uint64_t need) const { return !capped_ || need <= bytes_; }
  // The limit after `used` bytes of it are spent elsewhere.
  constexpr PinnedCap less(uint64_t used) const {
    return capped_ ? of(bytes_ > used ? bytes_ - used : 0) : *this;
  }

 private:
  constexpr PinnedCap(bool capped, uint64_t bytes) : capped_(capped), bytes_(bytes) {}

  bool capped_ = false;
  uint64_t bytes_ = 0;
};

}  // namespace flyx::plan
