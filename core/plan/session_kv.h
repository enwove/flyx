// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>

namespace flyx::plan {

struct SessionKv {
  uint64_t session = 0;
  int64_t filled = 0;
  // A launch session can share a placement template with another session.
  std::optional<uint64_t> layout_index;
  bool operator==(const SessionKv&) const = default;
};

// The changing part of PlanState, borrowed for one lookup. An empty view
// describes fresh sessions with layout indices matching their identities.
struct SessionKvState {
  std::span<const SessionKv> sessions{};

  SessionKv get(uint64_t session) const noexcept {
    for (const auto& kv : sessions) {
      if (kv.session == session) return kv;
    }
    return {session, 0, std::nullopt};
  }

  bool operator==(const SessionKvState& o) const {
    return std::ranges::equal(sessions, o.sessions);
  }
};

}  // namespace flyx::plan
