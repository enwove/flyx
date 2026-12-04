// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>

#include "core/plan/budget.h"
#include "core/plan/chooser.h"

namespace flyx::plan {

// Prefer changing a single axis. Probe each legal cap because changing a staging bank's size can increase VRAM.
class ResidencyFitter {
 public:
  using Caps = std::array<int, 2>;
  // Pinned (`cuMemCreate(HOST)`) vs pageable (`malloc`) host room.  Normally pageable >= pinned, except inside a
  // memory-limited cgroup v2 holding idle driver-pooled kernel pages (Linux >= 7.0 KReclaimable - SReclaimable),
  // which `cuMemCreate(HOST)` reuses in place while cgroup-local anonymous/pageable reclaim cannot shrink them.
  struct HostRoom {
    uint64_t pinned = UINT64_MAX;
    uint64_t pageable = UINT64_MAX;
    bool fits(uint64_t offload_pinned, uint64_t offload_pageable) const {
      return offload_pinned <= pinned && offload_pageable <= pinned - offload_pinned && offload_pageable <= pageable;
    }
    HostRoom minus(uint64_t bytes) const {
      return {pinned == UINT64_MAX ? UINT64_MAX : pinned - std::min(pinned, bytes),
              pageable == UINT64_MAX ? UINT64_MAX : pageable - std::min(pageable, bytes)};
    }
    HostRoom minus_mapped(uint64_t bytes) const {
      const uint64_t p = pinned == UINT64_MAX ? UINT64_MAX : pinned - std::min(pinned, bytes);
      return {p, std::min(pageable, p)};
    }
    HostRoom capped(int64_t session_cap) const {
      if (session_cap < 0) return *this;
      const auto cap = uint64_t(session_cap);
      return {std::min(pinned, cap), std::min(pageable, cap)};
    }
    uint64_t limiting(uint64_t offload_pinned, uint64_t offload_pageable) const {
      if (offload_pinned <= pinned && offload_pageable <= pinned - offload_pinned && offload_pageable > pageable)
        return pageable;
      return pinned;
    }
  };
  // ram_reserve: EngineOptions::ram_reserve, bytes kept free in place of host_keep() (-1: measured host_keep()).
  // Unknown (UINT64_MAX) only where the machine reports no memory at all: none available is no room (a memory cgroup
  // at its limit reports 0, and offloading past it gets the process killed).
  static uint64_t host_room(const os::HostMemory& mem, uint64_t reserved, int64_t ram_reserve = -1,
                            const HostKeepProfile& profile = {}) {
    if (!mem.total) return UINT64_MAX;
    return host_room_for(mem, reserved, ram_reserve, profile, /*for_pinned=*/true);
  }
  static HostRoom host_rooms(const os::HostMemory& mem, uint64_t reserved, int64_t ram_reserve = -1,
                             const HostKeepProfile& profile = {}) {
    if (!mem.total) return {};
    return {host_room_for(mem, reserved, ram_reserve, profile, /*for_pinned=*/true),
            host_room_for(mem, reserved, ram_reserve, profile, /*for_pinned=*/false)};
  }
  // The host room a PLE table may take: bounded by both pinned and pageable host room so a pageable PLE table never
  // overcommits a cgroup whose extra headroom exists only in an idle driver-pooled kernel cache; none where unknown.
  static uint64_t ple_host_room(const os::HostMemory& mem, uint64_t reserved, int64_t ram_reserve = -1,
                                const HostKeepProfile& profile = {}) {
    if (!mem.total || !mem.available) return 0;
    const HostRoom r = host_rooms(mem, reserved, ram_reserve, profile);
    return std::min(r.pinned, r.pageable);
  }

  // The split with the most on the GPU among those that fit it but not the host room (fit_weights), and its host bytes
  // (pinned and pageable); cpu_path: it leaves its cold experts to the CPU's arithmetic; axes: the fit's (limits).
  struct HostShort {
    Caps split{-1, -1};
    uint64_t bytes = 0;
    bool cpu_path = false;
    Caps axes{0, 0};
  };

  // Host offload bytes split by allocator: only cuMemCreate(HOST) mapped-expert pages (`pool_pinned`) can reuse an
  // idle Linux >= 7.0 driver kernel pool; cudaHostAlloc (streamed dense layers, CPU cold experts' pinned copy) and
  // malloc/pageable allocations (`non_pool`) must fit within both `pinned` and `pageable` ceilings.
  struct OffloadHostBytes {
    uint64_t pool_pinned = 0;
    uint64_t non_pool = 0;
    uint64_t unknown_pinned = 0;  // included in non_pool for admission, with no ordinary room credited on release
  };
  // The room with the host bytes an open placement holds (`from`) given back, as closing it would: what a placement
  // measured while it is open may take in its stead.
  static HostRoom with_released(HostRoom room, const OffloadHostBytes& from) {
    auto add = [](uint64_t limit, uint64_t bytes) { return limit + std::min(bytes, UINT64_MAX - limit); };
    room.pinned = add(add(room.pinned, from.pool_pinned), from.non_pool);
    room.pageable = add(room.pageable, from.non_pool - from.unknown_pinned);
    return room;
  }
  static std::optional<HostRoom> host_after_reopen(HostRoom room, OffloadHostBytes from, OffloadHostBytes to,
                                                  int64_t kv_ram = -1) {
    room = with_released(room, from);
    if (!room.fits(to.pool_pinned, to.non_pool)) return std::nullopt;
    return room.minus(to.non_pool).minus_mapped(to.pool_pinned).capped(kv_ram);
  }
  static bool maps_experts(const flyx_load_estimate& est) {
    return est.cold_pad == FLYX_ESTIMATE_COLD_PATH_RESOLVED &&
           (est.cold_path == kMapped || est.cold_path == kHybrid);
  }
  static OffloadHostBytes classify_offload(const flyx_load_estimate& est, Caps trial, Caps limits,
                                           uint64_t mapped_only_pinned = UINT64_MAX) {
    const uint64_t p = est.offload_pinned_bytes;
    const uint64_t q = est.offload_pageable_bytes;
    const int n_lay = est.dense_layers > 0 ? est.dense_layers : limits[1];
    const bool streams_layers = n_lay > 0 && trial[1] >= 0 && trial[1] < n_lay;
    if (!maps_experts(est)) return {0, p + q, est.cold_pad == FLYX_ESTIMATE_COLD_PATH_RESOLVED ? 0 : p};
    if (!streams_layers) return {p, q};
    if (mapped_only_pinned == UINT64_MAX) return {0, p + q, p};
    const uint64_t mapped = std::min(p, mapped_only_pinned);
    return {mapped, (p - mapped) + q};
  }

  template <class Probe, class Room, class Reclaim, class MappedPinned = std::nullptr_t>
  std::optional<Caps> fit_weights(Caps before, Caps limits, bool retry, Probe probe, Room room, Reclaim reclaim,
                                  MappedPinned mapped_pinned = nullptr) {
    host_limited_ = false;
    for (int pass = 0; pass < 2; ++pass) {
      HostRoom available;
      if constexpr (std::is_same_v<std::decay_t<decltype(room())>, HostRoom>) {
        available = room();
      } else {
        const uint64_t r = room();
        available = {r, r};
      }
      host_room_ = available.pinned;
      bool host_limited = false;
      HostShort host_short;
      auto cap = fit(before, limits, retry, [&](Caps trial) {
        const auto estimate = probe(trial);
        if (!estimate) return false;
        uint64_t mapped_only = UINT64_MAX;
        if constexpr (!std::is_same_v<std::decay_t<MappedPinned>, std::nullptr_t>) {
          const int n_lay = estimate->dense_layers > 0 ? estimate->dense_layers : limits[1];
          if (available.pinned > available.pageable && maps_experts(*estimate) && n_lay > 0 && trial[1] >= 0 &&
              trial[1] < n_lay) {
            mapped_only = mapped_pinned(trial[0]);
          }
        }
        const OffloadHostBytes hb = classify_offload(*estimate, trial, limits, mapped_only);
        if (available.fits(hb.pool_pinned, hb.non_pool)) return true;
        host_limited = true;
        if (trial > host_short.split) {
          host_short = {trial, hb.pool_pinned + hb.non_pool, estimate->cpu_experts != 0, limits};
          host_room_ = available.limiting(hb.pool_pinned, hb.non_pool);
        }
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
