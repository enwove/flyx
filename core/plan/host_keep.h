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
// - load_runtime_growth: non-weight anonymous + shared runtime growth observed across open() + lower_and_time().
struct HostKeepProfile {
  bool has_measurement = false;
  uint64_t measured_extra = 0;
  uint64_t pin_overhead_ppm = 0;
  bool cgroup_kernel_accounted = false;

  uint64_t exec_working_set = 0;
  uint64_t load_runtime_growth = 0;
};

// Physical floor derived solely from OS and process counters (zero hardcoded GiB or RAM fractions):
//   2 * min_free (kernel wmark_high + atomic DMA reserve) + active executable/shared-library working set.
uint64_t physical_host_floor(const os::HostMemory& mem, const HostKeepProfile& profile);

// Host bytes kept free for the kernel, executable working set, and post-plan runtime/first-request growth:
//   physical_host_floor(mem, profile) + (profile.has_measurement ? profile.measured_extra : profile.load_runtime_growth).
uint64_t host_keep(const os::HostMemory& mem, const HostKeepProfile& profile);

// Host bytes available to pin before subtracting host_keep() and reserved:
// - Subtracts Linux CmaFree (included in MemAvailable, unclaimable by unmovable pinned allocations).
// - Bounds by the tightest cgroup v2 headroom (limit - max(held, anon + shmem + kernel)) when cgroup-limited.
uint64_t host_pinnable_available(const os::HostMemory& mem, const HostKeepProfile& profile);

// Host bytes available for offloaded weights or pinned K/V after subtracting the reserve (ram_reserve >= 0 overrides
// host_keep()) and `reserved`, and accounting for measured proportional pinning overhead when `for_pinned` is true and
// ram_reserve < 0.
uint64_t host_room_for(const os::HostMemory& mem, uint64_t reserved, int64_t ram_reserve,
                       const HostKeepProfile& profile, bool for_pinned = true);

// Extract the process/cgroup file-backed executable working set from a snapshot taken before mapping model weights.
uint64_t sample_exec_working_set(const os::HostMemory& before_model);

// Update transient and cgroup-accounting signals across backend open() (with known offloaded weight bytes).
// Returns true if persisted fields (cgroup_kernel_accounted or pin_overhead_ppm) changed.
bool observe_open(HostKeepProfile* profile, const os::HostMemory& before_open, const os::HostMemory& after_open,
                  uint64_t offloaded_pinned_bytes, uint64_t offloaded_pageable_bytes);

// Update cold-start runtime growth across lower_and_time() (CUDA graphs, workspaces, driver init).
void observe_lower(HostKeepProfile* profile, const os::HostMemory& before_lower, const os::HostMemory& after_lower);

// Measure first-session + request host growth past `planned_host_bytes` (of which `planned_mapped_bytes` is
// device-mapped). When `after_alloc` (sampled immediately after seq_new_in) is provided, post-allocation runtime
// growth (after_alloc -> after_peak: CUDA graphs, prefill staging, checkpoints) is also captured directly even when
// seq_new_in allocates some planned bytes lazily. Detects cgroup v2 kernel accounting, updates measured_extra and
// pin_overhead_ppm, and returns true if persisted fields changed and should be saved.
bool observe_first_session(HostKeepProfile* profile, const os::HostMemory& before_alloc,
                           const os::HostMemory& after_peak, uint64_t planned_host_bytes,
                           uint64_t planned_mapped_bytes, const os::HostMemory* after_alloc = nullptr);

// Machine cache key for host-keep-<hash>.txt (OS release, backend, device, cgroup v2 mode).
std::string host_keep_key(const std::string& os_release, const std::string& backend, const std::string& device,
                          const os::HostMemory& mem);

// True when host-keep disk caching is enabled (dir non-empty and backend_opts does not set strata_profile=off|nocache).
bool host_keep_cache_enabled(const std::string& dir, const std::string& backend_opts);

// Atomic per-machine persistence in os::strata_profile_dir() (same directory and "wbx" staging as session-room).
std::string host_keep_path(const std::string& dir, const std::string& key);
std::optional<HostKeepProfile> read_host_keep(const std::string& dir, const std::string& key);
bool write_host_keep(const std::string& dir, const std::string& key, const HostKeepProfile& profile);

}  // namespace flyx::plan
