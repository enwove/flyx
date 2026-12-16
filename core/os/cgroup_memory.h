// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The memory a Linux cgroup (a container's, a systemd unit's) still lets its processes take, read from its files.
// /proc/meminfo is the machine's: in a container it can show far more available memory than the container's own
// limit allows (Vast.ai, an RTX 5070 Ti instance: 53 GB MemAvailable beside a 42.5 GiB memory.max), and a load sized
// by it would be stopped by the kernel's out-of-memory killer instead of a clear refusal.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace flyx::os {

struct CgroupMemory {
  uint64_t limit = UINT64_MAX;               // the tightest limit of the process's cgroup and its parents
  uint64_t available = UINT64_MAX;           // the least headroom among them: limit less what that cgroup holds for good
  uint64_t non_file_available = UINT64_MAX;  // v2: least per-level (limit - max(held, anon + shmem + unreclaimable kernel))
  uint64_t pinnable_available = UINT64_MAX;  // v2: least per-level headroom for cuMemCreate(HOST) (reuses kernel_reclaimable pool)
  bool v2 = false;                           // true when a cgroup v2 hierarchy was read
  uint64_t current = 0;                      // memory.current of the limiting cgroup (or deepest v2 cgroup when unlimited)
  uint64_t anon = 0;                         // memory.stat: anonymous pages
  uint64_t shmem = 0;                        // memory.stat: shared / cudaHostAlloc page-locked pages
  uint64_t kernel = 0;                       // memory.stat: kernel pages (on Linux >= 7.0, cuMemCreate(HOST) / pinned driver pages)
  uint64_t slab_reclaimable = 0;             // memory.stat: reclaimable slab (part of kernel, reclaimed by cgroup v2)
  uint64_t kernel_reclaimable = 0;           // idle driver-pooled kernel pages (bounded by misc kernel and host KReclaimable - SReclaimable)
  uint64_t file_mapped = 0;                  // memory.stat: mapped file pages (executables, shared libraries, mmaps)
  uint64_t active_file = 0;                  // memory.stat: active reclaimable file cache
  uint64_t inactive_file = 0;                // memory.stat: inactive reclaimable file cache
  uint64_t swap_limit = UINT64_MAX;          // tightest memory.swap.max (0 when swap is disabled; UINT64_MAX when unlimited)

  bool limited() const { return limit != UINT64_MAX; }
  uint64_t held() const {
    const uint64_t file = active_file > UINT64_MAX - inactive_file ? UINT64_MAX : active_file + inactive_file;
    const uint64_t reclaimable = file > UINT64_MAX - slab_reclaimable ? UINT64_MAX : file + slab_reclaimable;
    return current - std::min(current, reclaimable);
  }
};

struct HostKernelMisc {
  uint64_t reclaimable = 0;  // /proc/meminfo KReclaimable - SReclaimable (NR_KERNEL_MISC_RECLAIMABLE)
  uint64_t total = 0;        // Upper bound on host unaccounted/misc-kernel bytes (MemTotal minus non-overlapping categories)
};

// Parses Linux /proc/meminfo for host-wide NR_KERNEL_MISC_RECLAIMABLE (KReclaimable - SReclaimable) and an upper bound
// on unaccounted/misc-kernel host memory (`MemTotal - (MemFree + Buffers + Cached + AnonPages + Slab + KernelStack +
// PageTables + SecPageTables + Percpu + Hugetlb + Zswap)`).  `SwapCached` is deliberately omitted because swapcache
// pages that are still mapped are also counted in `AnonPages` (`NR_ANON_MAPPED`); leaving any unmapped swapcache in
// `total` can only increase `outside_kernel_misc` and shrink the pigeonhole credit, never over-admit.
HostKernelMisc parse_meminfo_kernel_misc(const std::string& proc_meminfo);

// read(path) returns a file's text, empty when it cannot be read.  proc_self_cgroup: /proc/self/cgroup's text.
// A cgroup's headroom is its limit less what it holds, its reclaimable file cache (active_file + inactive_file) and
// reclaimable slab (slab_reclaimable) not counted.  Pinned host memory is shared memory (shmem) or, on Linux >= 7.0
// with cgroup v2, kernel memory (kernel), not file pages, so live pinned pages count as held.  On Linux >= 7.0 with
// NVIDIA drivers that keep freed cuMemCreate(HOST) pages in a reclaimable driver pool (NR_KERNEL_MISC_RECLAIMABLE =
// KReclaimable - SReclaimable in /proc/meminfo), those idle pool pages stay charged to cgroup v2's `kernel` counter
// and are not shrunk by cgroup-local anonymous reclaim, but subsequent cuMemCreate(HOST) allocations reuse them in
// place without raising memory.current.  Because NR_KERNEL_MISC_RECLAIMABLE is host-global (and can include ZFS ARC,
// DRM/TTM pools, or other containers' pools), each cgroup level bounds its own `kernel_reclaimable` by the pigeonhole
// lower bound `min(kernel_misc, sat_sub(host.reclaimable, sat_sub(host.total, kernel_misc)))`, ensuring external pools
// are never falsely attributed to live `kernel_misc` in this cgroup (or a sibling's in nested hierarchies).  cgroup v2
// (memory.max, memory.high, memory.current, memory.stat, memory.swap.max) is read first, then v1
// (memory.limit_in_bytes, memory.usage_in_bytes, memory.stat's total_ fields); a private cgroup namespace shows its
// own cgroup as the root, which is read as well.  No limit anywhere: limit and available are UINT64_MAX (v2 stat
// counters are still filled from the deepest readable v2 cgroup).
CgroupMemory cgroup_memory(const std::string& proc_self_cgroup,
                           const std::function<std::string(const std::string&)>& read,
                           HostKernelMisc host_kernel_misc = {});

// The path of the process's cgroup in a hierarchy: v2's "0::/path" line (controller ""), or v1's line naming
// `controller` among its comma-separated controllers.  Empty where none says.
std::string cgroup_path(std::string_view proc_self_cgroup, std::string_view controller, bool* found = nullptr);
// The cgroup's directory and its parents' up to the mount point, deepest first.
std::vector<std::string> cgroup_dirs(const std::string& mount, std::string path);

// Parses Linux /proc/zoneinfo and returns sum_zones(max(0, high - low)) * page_size.
// /proc/meminfo MemAvailable already deducts totalreserve_pages (WMARK_HIGH + lowmem_reserve per zone, while counting
// reclaimable file/slab pages buffered by WMARK_LOW); this returns Linux's kswapd watermark hysteresis band
// (WMARK_HIGH - WMARK_LOW) to buffer transient kernel/page-cache bursts without a fixed RAM fraction.
uint64_t zoneinfo_watermark_headroom(const std::string& proc_zoneinfo, uint64_t page_size);

}  // namespace flyx::os
