// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <cstddef>
#include <cstdint>

#include "core/plan/budget.h"

namespace flyx::plan {

// Prefer changing a single axis. Probe each legal cap because changing a staging bank's size can increase VRAM.
class ResidencyFitter {
 public:
  using Caps = std::array<int, 2>;
  // ram_reserve: EngineOptions::ram_reserve, bytes kept free in place of host_keep() (-1: measured host_keep()).
  // Unknown (UINT64_MAX) only where the machine reports no memory at all: none available is no room (a memory cgroup
  // at its limit reports 0, and offloading past it gets the process killed).
  static uint64_t host_room(const os::HostMemory& mem, uint64_t reserved, int64_t ram_reserve = -1,
                            const HostKeepProfile& profile = {}) {
    if (!mem.total) return UINT64_MAX;
    return host_room_for(mem, reserved, ram_reserve, profile, /*for_pinned=*/true);
  }
  // The host room a PLE table may take: host_room()'s, less the same reserves, so the table's placement and the
  // offloaded weights' fit agree on what the host has; none where the machine reports no memory.
  static uint64_t ple_host_room(const os::HostMemory& mem, uint64_t reserved, int64_t ram_reserve = -1,
                                const HostKeepProfile& profile = {}) {
    return mem.total && mem.available ? host_room(mem, reserved, ram_reserve, profile) : 0;
  }

  // The split with the most on the GPU among those that fit it but not the host room (fit_weights), and its host bytes
  // (pinned and pageable); cpu_path: it leaves its cold experts to the CPU's arithmetic; axes: the fit's (limits).
  struct HostShort {
    Caps split{-1, -1};
    uint64_t bytes = 0;
    bool cpu_path = false;
    Caps axes{0, 0};
  };

  template <class Probe, class Room, class Reclaim>
  std::optional<Caps> fit_weights(Caps before, Caps limits, bool retry, Probe probe, Room room, Reclaim reclaim) {
    host_limited_ = false;
    for (int pass = 0; pass < 2; ++pass) {
      const uint64_t available = room();
      host_room_ = available;
      bool host_limited = false;
      HostShort host_short;
      auto cap = fit(before, limits, retry, [&](Caps trial) {
        const auto estimate = probe(trial);
        if (!estimate) return false;
        if (estimate->offload_pinned_bytes <= available &&
            estimate->offload_pageable_bytes <= available - estimate->offload_pinned_bytes)
          return true;
        host_limited = true;
        if (trial > host_short.split)
          host_short = {trial, estimate->offload_pinned_bytes + estimate->offload_pageable_bytes,
                        estimate->cpu_experts != 0, limits};
        return false;
      });
      if (cap || !host_limited || pass) {
        host_limited_ = !cap && host_limited;
        host_short_ = host_short;
        return cap;
      }
      reclaim();
    }
    return std::nullopt;
  }

  template <class Fits>
  std::optional<Caps> fit(Caps before, Caps limits, bool retry, Fits fits) {
    for (size_t axis = 0; axis < before.size(); ++axis) {
      if (!limits[axis]) continue;
      Caps trial = before;
      const int high = before[axis] - 1;
      const int start = retry ? std::max(0, before[axis] - backoff_[axis]) : high;
      for (int pass = 0; pass < 2; ++pass) {
        const int end = pass ? start + 1 : 0;
        for (int i = pass ? high : start; i >= end; --i) {
          trial[axis] = i;
          if (!fits(trial)) continue;
          if (retry) backoff_[axis] += std::min(backoff_[axis], limits[axis] - backoff_[axis]);
          return trial;
        }
      }
    }
    if (limits[0] && limits[1]) {
      for (int l = before[1] - 1; l >= 0; --l)
        for (int e = before[0] - 1; e >= 0; --e)
          if (Caps trial{e, l}; fits(trial)) return trial;
    }
    return std::nullopt;
  }

  // Whether the last fit_weights found no split because the host room held none of the GPU-fitting ones' host bytes,
  // and that room.
  bool host_limited() const { return host_limited_; }
  uint64_t last_host_room() const { return host_room_; }
  // Where host_limited(): the split the host room stopped (not the deepest one tried, whose host bytes can be another
  // path's: the CPU's arithmetic keeps a second copy of the experts).
  const HostShort& host_short() const { return host_short_; }

 private:
  bool host_limited_ = false;
  HostShort host_short_;
  uint64_t host_room_ = 0;
  Caps backoff_{1, 1};
};
}  // namespace flyx::plan
