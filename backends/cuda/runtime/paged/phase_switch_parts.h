// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the parts of a phase switch share: the moves one publish plans (PhaseSwitch::ReservePlan) and the steps more
// than one part takes.  phase_retire.cpp saves what leaves the device, phase_swaps.cpp moves what stays within the pool, and
// phase_switch.cpp plans, commits, and sets up what comes after.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "backends/cuda/runtime/paged/flat_key_set.h"
#include "backends/cuda/runtime/paged/host_copy.h"
#include "backends/cuda/runtime/paged/phase_switch.h"
#include "backends/cuda/runtime/paged/span_overlap.h"
#include "backends/cuda/runtime/paged/vmm.h"

namespace flyx::cuda::paged {

namespace phase_switch_detail {

// A weight that leaves its pool slot for host memory, one that enters one from there, and what moves between two slots.
struct PoolWaveEvict {
  int tid = -1;
  size_t old_off = 0, bytes = 0;
};
struct PoolWavePromote {
  int tid = -1;
  size_t new_off = 0, bytes = 0;
};
struct PoolD2dReloc {
  int tid = -1;
  size_t old_off = 0, new_off = 0, bytes = 0;
  bool is_kv = false, has_host_copy = false, scratch_used = false;
};

// (object, bytes) pairs backed together.
using HostBatch = std::vector<std::pair<int, size_t>>;

constexpr size_t kNoCap = std::numeric_limits<size_t>::max();
constexpr FenceStream kH2d = FenceStream::kH2DCritical;
constexpr FenceStream kD2h = FenceStream::kD2H;

constexpr size_t sat_sub(size_t a, size_t b) noexcept { return a > b ? (a - b) : 0; }
constexpr size_t align_up_256(size_t n) noexcept { return (n + 255u) & ~size_t(255); }

inline bool exceeds_pinned_cap(size_t active_lent, size_t raw_bytes, size_t free_backed, size_t gran,
                               size_t cap) noexcept {
  return cap < kNoCap && active_lent + vmm::round_up(sat_sub(raw_bytes, free_backed), gran) > cap;
}
inline bool is_persistent_kv_or_state(ObjectClass k) noexcept {
  return k == ObjectClass::kv_exact || k == ObjectClass::recurrent_state;
}
// A weight whose one copy is the device's.
inline bool is_single_copy_weight(const ObjectRecord& rec) noexcept {
  return is_weight_object_kind(rec.kind) && !rec.has_host_copy();
}

template <class Fn>
void ignore_errors(Fn&& fn) noexcept {
  try {
    fn();
  } catch (...) {
  }
}

struct ScopedAddMs {
  double& dst;
  vmm::Clock::time_point t0 = vmm::Clock::now();
  explicit ScopedAddMs(double& target) noexcept : dst(target) {}
  ~ScopedAddMs() { dst += vmm::elapsed_ms(t0); }
};

template <class Fn>
void for_each_pull(const StepLists& lists, Fn&& fn) {
  for (const auto& p : lists.pull_before_first) fn(p);
  for (const auto& st : lists.steps)
    for (const auto& p : st.pull_for_next) fn(p);
}

template <class Fn>
void for_each_hold(const std::vector<StepPiece>& a, const std::vector<StepPiece>& b, Fn&& fn) {
  for (const auto& sp : a) fn(sp);
  for (const auto& sp : b) fn(sp);
}

inline void release_recreatable_pinned(PagedRuntime& rt, VmmStats* stats, bool drop_stage_ring) {
  if (drop_stage_ring) rt.executor().release_stage_ring();
  rt.transfer_engine().release_transient_buffers();
  rt.trim_host_pool_reclaiming(0, stats);
}

// [lo, lo + len) of object tid backed in `tier`, a refused pinned request in pageable memory at once (no reclaim: what
// leaves the device has its new home priced there).  The tier it is backed in.
inline HostTier ensure_backing_immediate_spill(PagedRuntime& rt, VmmStats* stats, int tid, size_t lo, size_t len,
                                               HostTier tier) {
  if (tier == HostTier::pinned) {
    try {
      rt.objects().ensure_host_backing_range(tid, lo, len, HostTier::pinned, stats);
      return HostTier::pinned;
    } catch (const OutOfHostMemory&) {
      (void)cudaGetLastError();
      rt.note_pinned_oom();
      tier = HostTier::pageable;
    }
  }
  rt.objects().ensure_host_backing_range(tid, lo, len, tier, stats);
  return tier;
}

// Queues [lo, lo + len) of object tid to its host backing, valid there from now on: the caller drains the lane before
// anything reads it.  *any_async: set where the bytes are not there yet; *any_issued: set.
inline void enqueue_d2h_save(PagedRuntime& rt, int tid, size_t lo, size_t len, const uint8_t* dev_src, bool* any_async,
                             bool* any_issued = nullptr) {
  const auto& rec = rt.objects().get(tid);
  (void)rt.lanes().d2h([&](cudaStream_t lane) {
    const auto copy = copy_d2h_host_aware(rt.transfer_engine(), rec.host_ptr() + lo, rec.host_tier, dev_src, len, lane);
    if (any_async && !copy.destination_ready) *any_async = true;
  });
  if (any_issued) *any_issued = true;
  rt.objects().add_host_valid_range(tid, lo, len);
}

inline void enqueue_h2d_copy(PagedRuntime& rt, int tid, size_t lo, size_t len, const uint8_t* host_src,
                             HostTier host_tier, bool* any_async) {
  (void)rt.lanes().h2d([&](cudaStream_t lane) {
    const auto copy = copy_h2d_host_aware(rt.transfer_engine(), rt.objects().current_device_ptr(tid, lo, len),
                                          host_src, host_tier, len, lane);
    if (any_async && !copy.destination_ready) *any_async = true;
  });
}

}  // namespace phase_switch_detail

// What one publish moves: the fixed ranges it takes and gives back, the residents that leave, and in the pool the
// weights that enter, leave and move.
struct PhaseSwitch::ReservePlan {
  ReservePlan(uint32_t next_phase, size_t table_size)
      : phase(next_phase), next_res_tids(table_size), async_evict_flags(table_size) {}
  uint32_t phase;  // the plan's being published (0: a prompt pass)
  std::vector<StepPiece> to_acquire, to_retire, retired_from_residency, relocated_persistent;
  TidFlags next_res_tids, async_evict_flags;
  bool can_use_arena_inplace = false, has_pinned_promote = false, has_stepc_pinned_release = false;
  std::vector<phase_switch_detail::PoolWavePromote> wave_promote;
  std::vector<phase_switch_detail::PoolWaveEvict> wave_evict;
  std::vector<phase_switch_detail::PoolD2dReloc> d2d_reloc;
  std::vector<std::vector<std::pair<size_t, size_t>>> incoming_pulls;

  const std::vector<std::pair<size_t, size_t>>* pulled_ranges(int tid) const noexcept {
    if (tid < 0 || size_t(tid) >= incoming_pulls.size() || incoming_pulls[size_t(tid)].empty()) return nullptr;
    return &incoming_pulls[size_t(tid)];
  }
  // Whether the coming pass pulls the object from pinned memory: what retires it puts it there.
  bool is_streamed_pinned_retire(int tid, const ObjectRecord& rec) const noexcept {
    return phase == 0u && pulled_ranges(tid) != nullptr && rec.planned_host_tier == HostTier::pinned;
  }
  // Whether a retiring object may go to pageable memory where pinned memory is short.  One the pass pulls from pinned
  // memory may only where a promotion frees some after the switch, to take it there.
  bool may_spill(int tid, const ObjectRecord& rec) const noexcept {
    return !is_streamed_pinned_retire(tid, rec) || has_stepc_pinned_release;
  }
};

}  // namespace flyx::cuda::paged
