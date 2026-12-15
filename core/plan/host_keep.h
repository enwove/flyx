// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Measured per-machine host memory reserve and cgroup v2 pinned-memory cap.
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "core/os/os.h"

namespace flyx::plan {

// Per-machine host-memory reserve profile.
//
// Persisted fields (stored in host-keep-<hash>.txt under os::strata_profile_dir()):
// - measured_extra: peak host memory growth past a session's planned host bytes (flyx_seq_size::host)
//   observed across first-session allocation (seq_new_in) and first request completion.
// - pin_overhead_ppm: proportional extra host-memory drop per pinned byte (parts per million: kernel page tables,
//   driver tracking, allocator rounding), measured when pinning >= 256 MiB.
// - cgroup_kernel_accounted: true when Linux cgroup v2 charges pinned / device-mapped host allocations
//   (e.g. cuMemCreate(HOST) / cudaHostAlloc) to memory.stat's `kernel` counter.
//
// Transient per-load fields (not persisted; ground the cold-start floor before a measurement exists):
// - exec_working_set: file-backed executable/shared-library RSS sampled before mapping model weights, which
//   MemAvailable and cgroup_available treat as reclaimable even though evicting it thrashes or OOMs the process.
// - load_runtime_growth: peak non-weight anonymous + shared runtime growth observed across open() + lower_and_time()
//   for any single load attempt (retries replace the attempt's counters instead of summing across attempts).
struct HostKeepProfile {
  bool has_measurement = false;
  uint64_t measured_extra = 0;
  uint64_t pin_overhead_ppm = 0;
  bool cgroup_kernel_accounted = false;

  uint64_t exec_working_set = 0;
  uint64_t load_runtime_growth = 0;
  uint64_t attempt_open_growth = 0;
  uint64_t attempt_lower_growth = 0;
};

struct SessionObservation {
  uint64_t extra = 0;
  uint64_t pin_overhead_ppm = 0;
  bool pin_overhead_measured = false;
};

// Physical floor derived solely from OS and process counters (zero hardcoded GiB or RAM fractions):
//   watermark_headroom (Linux /proc/zoneinfo sum_zones(high - low), Linux's kswapd watermark hysteresis band;
//   falls back to min_free / 4 when zoneinfo is unavailable) + active executable/shared-library working set.
uint64_t physical_host_floor(const os::HostMemory& mem, const HostKeepProfile& profile);

// Host bytes kept free for the kernel, executable working set, and post-plan runtime/first-request growth:
//   physical_host_floor(mem, profile) + (profile.has_measurement ? profile.measured_extra : profile.load_runtime_growth).
uint64_t host_keep(const os::HostMemory& mem, const HostKeepProfile& profile);

// Host bytes available to pin before subtracting host_keep() and reserved:
// - Subtracts Linux max(CmaTotal, CmaFree) (unclaimable by unmovable pinned allocations).
// - Bounds by the tightest per-level cgroup v2 non-file headroom when cgroup-limited.
uint64_t host_pinnable_available(const os::HostMemory& mem, const HostKeepProfile& profile);

// Host bytes available for offloaded weights or pinned K/V after subtracting the reserve (ram_reserve >= 0 overrides
// host_keep()) and `reserved`, and accounting for measured proportional pinning overhead when `for_pinned` is true and
// ram_reserve < 0.
uint64_t host_room_for(const os::HostMemory& mem, uint64_t reserved, int64_t ram_reserve,
                       const HostKeepProfile& profile, bool for_pinned = true);

// A warm driver pool can increase pinned capacity without adding pageable room.
struct HostBudget {
  uint64_t total, pageable;
};
HostBudget kv_host_budget(const os::HostMemory& mem, int64_t kv_ram, uint64_t reserved, int64_t ram_reserve,
                          const HostKeepProfile& profile = {});

// A PLE table may use either kind of host memory.
uint64_t ple_host_room(const os::HostMemory& mem, uint64_t reserved, int64_t ram_reserve,
                       const HostKeepProfile& profile = {});

// Extract the process/cgroup file-backed executable working set from a snapshot taken before mapping model weights.
uint64_t sample_exec_working_set(const os::HostMemory& before_model);

// Update transient and cgroup-accounting signals across backend open() (with known offloaded weight bytes).
// Resets per-attempt lower growth so retries never accumulate across attempts.
// Returns true if persisted fields (cgroup_kernel_accounted or pin_overhead_ppm) changed.
bool observe_open(HostKeepProfile* profile, const os::HostMemory& before_open, const os::HostMemory& after_open,
                  uint64_t offloaded_pinned_bytes, uint64_t offloaded_pageable_bytes);

// Update cold-start runtime growth across lower_and_time() (CUDA graphs, workspaces, driver init) for the current
// attempt without summing across retries.
void observe_lower(HostKeepProfile* profile, const os::HostMemory& before_lower, const os::HostMemory& after_lower);

// Measure first-session + first-request host growth past `planned_host_bytes` (of which `planned_mapped_bytes` is
// device-mapped) by comparing `after_peak` directly against `before_alloc` (so lazy checkpoints and pageable K/V
// budgeted in `planned_host_bytes` are never double-counted). A GPU-only session (`planned_host_bytes == 0`) has no
// host allocation to measure and returns false without modifying `profile`. Detects cgroup v2 kernel accounting,
// updates measured_extra and pin_overhead_ppm, and when `allow_decrease` is true (a clean completed first request),
// allows downward correction across loads (keeping `floor_extra` / `floor_ppm` from earlier in the same load and
// guarding `cgroup_kernel_accounted` against warm driver pool reuse). Returns true if persisted fields changed.
bool observe_first_session(HostKeepProfile* profile, const os::HostMemory& before_alloc,
                           const os::HostMemory& after_peak, uint64_t planned_host_bytes,
                           uint64_t planned_mapped_bytes, bool allow_decrease = false, uint64_t floor_extra = 0,
                           uint64_t floor_ppm = 0, SessionObservation* obs_out = nullptr);

// Machine cache key for host-keep-<hash>.txt (OS release, GPU driver version, backend, backend build, device, cgroup).
std::string host_keep_key(const std::string& os_release, const std::string& driver_version, const std::string& backend,
                          const std::string& backend_build, const std::string& device, const os::HostMemory& mem);

// True when host-keep disk caching is enabled (dir non-empty and backend_opts does not set strata_profile=off|nocache).
bool host_keep_cache_enabled(const std::string& dir, const std::string& backend_opts);

// Atomic per-machine persistence in os::strata_profile_dir() (same directory and "wbx" staging as session-room).
// `max_measured_extra` (0 = default 16 GiB ceiling) bounds sane measured_extra values (callers pass host_total / 2).
std::string host_keep_path(const std::string& dir, const std::string& key);
std::optional<HostKeepProfile> read_host_keep(const std::string& dir, const std::string& key,
                                              uint64_t max_measured_extra = 0);
bool write_host_keep(const std::string& dir, const std::string& key, const HostKeepProfile& profile,
                     uint64_t max_measured_extra = 0);

}  // namespace flyx::plan
