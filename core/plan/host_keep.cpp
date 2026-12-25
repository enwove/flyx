// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/host_keep.h"

#include <algorithm>
#include <limits>

namespace flyx::plan {
namespace {

constexpr uint64_t kOneMillion = 1'000'000ull;
// Sanity ceiling on proportional pinning overhead (5% = 50,000 ppm) so an unrelated background process allocating
// gigabytes on a shared host during a single session cannot corrupt pin_overhead_ppm. Real Linux/CUDA pinning
// overhead (page tables + driver tracking + allocator rounding) is ~1.0-1.8%.
constexpr uint64_t kMaxPinOverheadPpm = 50'000ull;
// Absolute sanity ceiling on measured_extra (16 GiB; callers also clamp to host_total / 2).
constexpr uint64_t kMaxMeasuredExtra = 16ull << 30;
// Minimum pinned allocation required before inferring cgroup v2 kernel accounting or proportional pin overhead.
constexpr uint64_t kKernelDetectMinBytes = 16ull << 20;
constexpr uint64_t kOverheadMinBytes = 256ull << 20;
// Change thresholds for reporting updates once a measurement exists (suppresses noisy logs when run-to-run
// allocator jitter is below 16 MiB or 2,000 ppm (0.2%); in-memory values still update).
constexpr uint64_t kReportExtraDelta = 16ull << 20;
constexpr uint64_t kReportPpmDelta = 2'000ull;

uint64_t sat_add(uint64_t a, uint64_t b) {
  return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
}

uint64_t sat_sub(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }

uint64_t effective_extra_cap(uint64_t max_measured_extra) {
  return max_measured_extra > 0 ? std::min(max_measured_extra, kMaxMeasuredExtra) : kMaxMeasuredExtra;
}

// Exact floor(value * num / den) without 64-bit overflow.
uint64_t scale_down(uint64_t value, uint64_t num, uint64_t den) {
  if (den == 0 || num >= den) return value;
  const uint64_t q = value / den;
  const uint64_t r = value % den;
  return q * num + (r * num) / den;
}

uint64_t cgroup_live_kernel(const os::HostMemory& mem) {
  return sat_sub(mem.cgroup_kernel, sat_add(mem.cgroup_slab_reclaimable, mem.cgroup_kernel_reclaimable));
}

uint64_t cgroup_non_file(const os::HostMemory& mem) {
  const uint64_t live_held = sat_sub(mem.cgroup_held(), mem.cgroup_kernel_reclaimable);
  const uint64_t parts = sat_add(sat_add(mem.cgroup_anon, mem.cgroup_shmem), cgroup_live_kernel(mem));
  return std::max(live_held, parts);
}

uint64_t fallback_exec_working_set(const os::HostMemory& mem) {
  if (mem.process_file > 0) return mem.process_file;
  const uint64_t non_file = sat_add(mem.process_anon, mem.process_shmem);
  return sat_sub(mem.process_rss, non_file);
}

uint64_t measure_pin_ppm(uint64_t avail_drop, uint64_t accounted_delta, uint64_t pinned_bytes) {
  if (pinned_bytes < kOverheadMinBytes || avail_drop <= accounted_delta) return 0;
  const uint64_t extra = avail_drop - accounted_delta;
  const uint64_t ppm =
      extra > std::numeric_limits<uint64_t>::max() / kOneMillion ? kMaxPinOverheadPpm + 1
                                                                 : (extra * kOneMillion) / pinned_bytes;
  return ppm <= kMaxPinOverheadPpm ? ppm : 0;
}

}  // namespace

uint64_t sample_exec_working_set(const os::HostMemory& before_model) {
  uint64_t ws = fallback_exec_working_set(before_model);
  if (before_model.cgroup_v2 && before_model.cgroup_file_mapped > before_model.cgroup_shmem) {
    // Before mapping the model file, cgroup file_mapped minus shmem holds the executable and shared-library
    // working set of all processes in the cgroup (cannot be evicted without thrashing/OOMing).
    ws = std::max(ws, before_model.cgroup_file_mapped - before_model.cgroup_shmem);
  }
  return ws;
}

uint64_t physical_host_floor(const os::HostMemory& mem, const HostKeepProfile& profile) {
  // Linux's /proc/meminfo MemAvailable already subtracts totalreserve_pages (WMARK_HIGH + lowmem_reserve per zone,
  // while counting reclaimable file/slab pages buffered by WMARK_LOW). Keeping one kswapd watermark hysteresis band
  // (sum_zones(high - low) * page_size from /proc/zoneinfo, or min_free / 4 fallback) buffers transient kernel and
  // page-cache bursts without a fixed RAM fraction. exec_ws protects active file-backed executable/shared-library
  // pages that MemAvailable and cgroup_available treat as reclaimable.
  const uint64_t watermark = mem.watermark_headroom > 0 ? mem.watermark_headroom : (mem.min_free / 4);
  const uint64_t exec_ws = profile.exec_working_set > 0 ? profile.exec_working_set : fallback_exec_working_set(mem);
  return sat_add(watermark, exec_ws);
}

uint64_t host_keep(const os::HostMemory& mem, const HostKeepProfile& profile) {
  const uint64_t growth = profile.has_measurement ? profile.measured_extra : profile.load_runtime_growth;
  return sat_add(physical_host_floor(mem, profile), growth);
}

uint64_t ram_keep(const os::HostMemory& mem, int64_t ram_reserve, const HostKeepProfile& profile) {
  return ram_reserve >= 0 ? uint64_t(ram_reserve) : host_keep(mem, profile);
}

uint64_t host_pinnable_available(const os::HostMemory& mem, const HostKeepProfile& profile) {
  const uint64_t machine_raw = mem.host_available > 0 ? mem.host_available : mem.available;
  // On Linux kernels with CMA regions (CmaTotal / CmaFree > 0, e.g. Linux 7.0), unmovable pinned host allocations
  // (cuMemCreate(HOST) / cudaHostAlloc) cannot allocate from MIGRATE_CMA even when MemAvailable counts those pages.
  const uint64_t machine_pinnable = sat_sub(machine_raw, mem.cma_free);
  if (!mem.cgroup_limited()) return machine_pinnable;
  uint64_t cg_avail = mem.cgroup_available;
  if (mem.cgroup_v2) {
    if (mem.cgroup_pinnable_available != UINT64_MAX) {
      // Per-level cgroup v2 pinnable headroom computed by cgroup_memory(): excludes active/inactive file,
      // slab_reclaimable, and idle driver-pooled kernel pages (KReclaimable - SReclaimable) that cuMemCreate(HOST)
      // reuses in place without increasing memory.current.
      if (profile.cgroup_kernel_accounted || mem.cgroup_kernel > 0)
        cg_avail = mem.cgroup_pinnable_available;
      else
        cg_avail = std::max(cg_avail, mem.cgroup_pinnable_available);
    } else if (profile.cgroup_kernel_accounted || mem.cgroup_kernel > 0 || mem.cgroup_kernel_reclaimable > 0) {
      // Fallback for synthetic HostMemory snapshots that populate cgroup counters without cgroup_pinnable_available.
      if (mem.cgroup_kernel_reclaimable > 0) {
        cg_avail = sat_sub(mem.cgroup_limit, cgroup_non_file(mem));
      } else {
        const uint64_t cg_non_file_avail = mem.cgroup_non_file_available != UINT64_MAX
                                               ? mem.cgroup_non_file_available
                                               : sat_sub(mem.cgroup_limit, cgroup_non_file(mem));
        cg_avail = std::min(cg_avail, cg_non_file_avail);
      }
    }
  }
  return std::min(machine_pinnable, cg_avail);
}

uint64_t host_room_for(const os::HostMemory& mem, uint64_t reserved, int64_t ram_reserve,
                       const HostKeepProfile& profile, bool for_pinned) {
  if (mem.total == 0) return 0;
  const uint64_t avail = for_pinned ? host_pinnable_available(mem, profile) : mem.available;
  const uint64_t keep = ram_keep(mem, ram_reserve, profile);
  uint64_t spare = sat_sub(avail, keep);
  spare = sat_sub(spare, reserved);
  if (for_pinned && ram_reserve < 0 && profile.pin_overhead_ppm > 0) {
    const uint64_t ppm = std::min(profile.pin_overhead_ppm, kMaxPinOverheadPpm);
    spare = scale_down(spare, kOneMillion, kOneMillion + ppm);
  }
  return spare;
}

HostBudget kv_host_budget(const os::HostMemory& mem, int64_t kv_ram, uint64_t reserved, int64_t ram_reserve,
                          const HostKeepProfile& profile) {
  if (kv_ram > 0) return {uint64_t(kv_ram), uint64_t(kv_ram)};
  const uint64_t pinned = host_room_for(mem, reserved, ram_reserve, profile, /*for_pinned=*/true);
  const uint64_t pageable = std::min(pinned, host_room_for(mem, reserved, ram_reserve, profile, /*for_pinned=*/false));
  // Disabling K/V offload still leaves room for the session's pageable bookkeeping.
  return {kv_ram == 0 ? pageable : pinned, pageable};
}

uint64_t ple_host_room(const os::HostMemory& mem, uint64_t reserved, int64_t ram_reserve,
                       const HostKeepProfile& profile) {
  return kv_host_budget(mem, -1, reserved, ram_reserve, profile).pageable;
}

bool observe_open(HostKeepProfile* profile, const os::HostMemory& before_open, const os::HostMemory& after_open,
                  uint64_t offloaded_pinned_bytes, uint64_t offloaded_pageable_bytes) {
  if (!profile) return false;
  bool persisted_changed = false;
  if (after_open.cgroup_v2 && offloaded_pinned_bytes >= kKernelDetectMinBytes) {
    const uint64_t dk = sat_sub(cgroup_live_kernel(after_open), cgroup_live_kernel(before_open));
    const uint64_t cg_held_delta = sat_sub(cgroup_non_file(after_open), cgroup_non_file(before_open));
    const uint64_t cg_anon_shmem_delta = sat_add(sat_sub(after_open.cgroup_anon, before_open.cgroup_anon),
                                                 sat_sub(after_open.cgroup_shmem, before_open.cgroup_shmem));
    const uint64_t d_unattributed_held = sat_sub(cg_held_delta, cg_anon_shmem_delta);
    const uint64_t threshold = std::min<uint64_t>(offloaded_pinned_bytes / 2, 64ull << 20);
    if (std::max(dk, d_unattributed_held) >= threshold && !profile->cgroup_kernel_accounted) {
      profile->cgroup_kernel_accounted = true;
      persisted_changed = true;
    }
  }
  // Measure non-weight runtime growth during backend open (CUDA context, host metadata) for cold-start floor.
  // On Linux, pinned weights appear in RssShmem or cgroup kernel; on Windows, pinned allocations raise
  // PrivateWorkingSetSize (process_anon) while process_shmem stays near 0. Test against offloaded_pinned_bytes / 2
  // directly (not offloaded_pageable_bytes + offloaded_pinned_bytes / 2) so partially-faulted pageable weights can
  // never hide pinned weights in proc_delta and falsely charge up to offloaded_pinned_bytes / 2 to load_runtime_growth.
  const uint64_t anon_delta = sat_sub(after_open.process_anon, before_open.process_anon);
  const uint64_t shmem_delta = sat_sub(after_open.process_shmem, before_open.process_shmem);
  const uint64_t proc_delta = sat_add(anon_delta, shmem_delta);
  const bool proc_includes_pinned = offloaded_pinned_bytes > 0 && proc_delta >= offloaded_pinned_bytes / 2;
  const uint64_t planned_open_in_proc =
      sat_add(offloaded_pageable_bytes, proc_includes_pinned ? offloaded_pinned_bytes : 0);
  const uint64_t open_runtime = sat_sub(proc_delta, planned_open_in_proc);
  profile->attempt_open_growth = open_runtime;
  profile->attempt_lower_growth = 0;
  profile->load_runtime_growth = std::max(profile->load_runtime_growth, open_runtime);

  // If open() pinned substantial offloaded weights, we can already measure proportional pinning overhead on Load #1.
  if (offloaded_pinned_bytes >= kOverheadMinBytes && before_open.host_available > 0 && after_open.host_available > 0) {
    const uint64_t avail_drop = sat_sub(before_open.host_available, after_open.host_available);
    const uint64_t accounted = sat_add(sat_add(offloaded_pinned_bytes, offloaded_pageable_bytes), open_runtime);
    const uint64_t ppm = measure_pin_ppm(avail_drop, accounted, offloaded_pinned_bytes);
    if (ppm > profile->pin_overhead_ppm) {
      if (ppm - profile->pin_overhead_ppm >= kReportPpmDelta || !profile->has_measurement) persisted_changed = true;
      profile->pin_overhead_ppm = ppm;
    }
  }
  return persisted_changed;
}

void observe_lower(HostKeepProfile* profile, const os::HostMemory& before_lower, const os::HostMemory& after_lower) {
  if (!profile) return;
  const uint64_t proc_growth = sat_add(sat_sub(after_lower.process_anon, before_lower.process_anon),
                                       sat_sub(after_lower.process_shmem, before_lower.process_shmem));
  uint64_t cg_growth = 0;
  if (after_lower.cgroup_v2) cg_growth = sat_sub(cgroup_non_file(after_lower), cgroup_non_file(before_lower));
  const uint64_t growth = std::max(proc_growth, cg_growth);
  profile->attempt_lower_growth = std::max(profile->attempt_lower_growth, growth);
  profile->load_runtime_growth =
      std::max(profile->load_runtime_growth, sat_add(profile->attempt_open_growth, profile->attempt_lower_growth));
}

bool observe_first_session(HostKeepProfile* profile, const os::HostMemory& before_alloc,
                           const os::HostMemory& after_peak, uint64_t planned_host_bytes,
                           uint64_t planned_mapped_bytes, bool allow_decrease, uint64_t floor_extra,
                           uint64_t floor_ppm, SessionObservation* obs_out) {
  if (!profile || planned_host_bytes == 0) return false;
  bool changed = false;

  // 1. Detect Linux cgroup v2 accounting of pinned / device-mapped K/V.
  // On Linux >= 5.18 this appears in memory.stat's `kernel` counter; on older cgroup v2 kernels (e.g. Linux 5.15)
  // that omit `kernel` from memory.stat, driver allocations are still charged to `memory.current` and appear as
  // non-file cgroup growth beyond `anon + shmem`.
  const uint64_t mapped = std::min(planned_mapped_bytes, planned_host_bytes);
  const uint64_t cg_held_delta =
      after_peak.cgroup_v2 ? sat_sub(cgroup_non_file(after_peak), cgroup_non_file(before_alloc)) : 0;
  const uint64_t cg_anon_shmem_delta =
      after_peak.cgroup_v2 ? sat_add(sat_sub(after_peak.cgroup_anon, before_alloc.cgroup_anon),
                                     sat_sub(after_peak.cgroup_shmem, before_alloc.cgroup_shmem))
                           : 0;
  if (after_peak.cgroup_v2 && mapped >= kKernelDetectMinBytes) {
    const uint64_t dk = sat_sub(cgroup_live_kernel(after_peak), cgroup_live_kernel(before_alloc));
    const uint64_t d_unattributed_held = sat_sub(cg_held_delta, cg_anon_shmem_delta);
    const uint64_t threshold = std::min<uint64_t>(mapped / 2, 64ull << 20);
    if (std::max(dk, d_unattributed_held) >= threshold) {
      if (!profile->cgroup_kernel_accounted) {
        profile->cgroup_kernel_accounted = true;
        changed = true;
      }
    } else if (allow_decrease && profile->cgroup_kernel_accounted && before_alloc.cgroup_kernel < mapped / 2) {
      // Only clear a cached true flag when pre-existing cgroup kernel pages are strictly less than mapped / 2, so
      // reusing a warm NVIDIA driver pool on Linux >= 7.0 can never falsely clear cgroup_kernel_accounted.
      profile->cgroup_kernel_accounted = false;
      changed = true;
    }
  }

  // 2. Measure fixed host growth beyond planned_host_bytes directly against before_alloc (process- and cgroup-scoped
  // so unrelated host processes cannot inflate measured_extra, and lazy checkpoints/pageable K/V already budgeted in
  // planned_host_bytes are never double-counted).
  // On Linux, cuMemCreate(HOST) + cuMemMap is counted in RssShmem alongside cudaHostAlloc; on Windows, pinned/mapped
  // allocations raise PrivateWorkingSetSize (process_anon). Because `mapped` is allocated eagerly while
  // `planned_in_proc` (pageable K/V and checkpoints) may be faulted lazily (0..planned_in_proc), compare p_delta
  // against `mapped / 2` rather than `planned_in_proc + mapped / 2`: when process counters include `mapped`,
  // p_delta >= mapped >= mapped / 2 always holds even on hybrid sessions with planned_in_proc > mapped / 2, so
  // partially faulted lazy bytes can never cause up to mapped / 2 to be miscounted as measured_extra.
  const uint64_t planned_in_proc = sat_sub(planned_host_bytes, mapped);
  const uint64_t p_anon = sat_sub(after_peak.process_anon, before_alloc.process_anon);
  const uint64_t p_shmem = sat_sub(after_peak.process_shmem, before_alloc.process_shmem);
  const uint64_t p_delta = sat_add(p_anon, p_shmem);
  const bool proc_includes_mapped = mapped > 0 && p_delta >= mapped / 2;
  const uint64_t planned_for_proc = proc_includes_mapped ? planned_host_bytes : planned_in_proc;
  uint64_t ov = sat_sub(p_delta, planned_for_proc);
  uint64_t accounted_delta = sat_add(planned_host_bytes, ov);
  if (after_peak.cgroup_v2) {
    const uint64_t planned_in_cg = profile->cgroup_kernel_accounted ? planned_host_bytes : planned_in_proc;
    const uint64_t cg_ov = sat_sub(cg_held_delta, planned_in_cg);
    if (cg_ov > ov) {
      ov = cg_ov;
      accounted_delta = profile->cgroup_kernel_accounted ? cg_held_delta : sat_add(planned_host_bytes, ov);
    }
  }
  const uint64_t extra = std::max(ov, floor_extra);

  // Reject implausible spikes past the sanity ceiling (e.g. a cgroup sibling allocating gigabytes during measurement)
  // so they cannot poison the persisted profile.
  const uint64_t sane_cap =
      effective_extra_cap(before_alloc.host_total > 0 ? before_alloc.host_total / 2 : 0);
  if (extra > sane_cap) return false;

  if (obs_out) {
    obs_out->extra = extra;
    obs_out->pin_overhead_ppm = 0;
    obs_out->pin_overhead_measured = false;
  }

  // 3. Measure proportional pinning overhead (page tables + driver tracking beyond 1:1) when a session pins >= 256 MiB.
  if (planned_host_bytes >= kOverheadMinBytes && before_alloc.host_available > 0 && after_peak.host_available > 0) {
    const uint64_t avail_drop = sat_sub(before_alloc.host_available, after_peak.host_available);
    const uint64_t ppm = std::min(std::max(measure_pin_ppm(avail_drop, accounted_delta, planned_host_bytes), floor_ppm),
                                  kMaxPinOverheadPpm);
    if (obs_out) {
      obs_out->pin_overhead_ppm = ppm;
      obs_out->pin_overhead_measured = true;
    }
    if (ppm > profile->pin_overhead_ppm) {
      if (ppm - profile->pin_overhead_ppm >= kReportPpmDelta) changed = true;
      profile->pin_overhead_ppm = ppm;
    } else if (allow_decrease && profile->pin_overhead_ppm > ppm) {
      if (profile->pin_overhead_ppm - ppm >= kReportPpmDelta) changed = true;
      profile->pin_overhead_ppm = ppm;
    }
  }

  if (!profile->has_measurement) {
    profile->has_measurement = true;
    profile->measured_extra = extra;
    changed = true;
  } else if (extra > profile->measured_extra) {
    if (extra - profile->measured_extra >= kReportExtraDelta) changed = true;
    profile->measured_extra = extra;
  } else if (allow_decrease && profile->measured_extra > extra) {
    if (profile->measured_extra - extra >= kReportExtraDelta) changed = true;
    profile->measured_extra = extra;
  }
  return changed;
}

}  // namespace flyx::plan
