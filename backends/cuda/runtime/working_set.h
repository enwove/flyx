// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The model file's pages a load has copied, out of this process's working set as it goes.  On Windows a page of a
// file mapping the load read stays in the process's working set until the process lets go of it, so a load of a file
// larger than half the RAM leaves the system little available memory, and emptying the working set at the end
// (core's os::release_working_set, before the host memory for K/V is measured) took 1.1 to 1.6 s of one core for
// about 15 GB of a GGUF's pages (Qwen4-35B-A3B, 31 GB of RAM).  A page taken out of the working set this way stays in
// the system's file cache (standby): its contents are the file's, and a later read finds it there.  Elsewhere nothing
// to do: Linux counts clean file pages as available whether a process maps them or not.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace flyx::cuda {

// Point-in-time process physical residency counters (Windows: K32GetProcessMemoryInfo + GlobalMemoryStatusEx; Linux:
// linux_memory_sample's files; elsewhere zeros). Used to diagnose working-set trims and hard/soft page faults on
// pageable weight slabs, and to tell when host RAM is short.
struct ProcessMemorySample {
  uint64_t working_set_bytes = 0;
  uint64_t private_bytes = 0;
  uint64_t page_faults = 0;
  uint64_t avail_phys_bytes = 0;
  uint64_t total_phys_bytes = 0;
};
ProcessMemorySample sample_process_memory();

// The text of the files Linux tells a process's memory in (empty: not there).  In a container the cgroup's limit is
// the RAM the process has, not the machine's.
struct LinuxMemoryFiles {
  std::string cgroup_max;      // memory.max of the process's cgroup (v2): bytes, or "max"
  std::string cgroup_current;  // memory.current: what the cgroup holds, its page cache included
  std::string cgroup_stat;     // memory.stat: active_file and inactive_file are page cache the kernel takes back
  std::string meminfo;         // /proc/meminfo: MemTotal, MemAvailable
  std::string self_status;     // /proc/self/status: VmRSS, RssAnon
};
// The tighter of the cgroup's room (its limit less what it holds, its page cache counted free) and the machine's
// MemAvailable; the working set is VmRSS and the private bytes RssAnon.  Whatever cannot be read stays 0.
ProcessMemorySample linux_memory_sample(const LinuxMemoryFiles& files);

// Outcome of raising the process's working-set minimum so Windows' balance-set manager does not trim private
// pageable weight slabs to Memory Compression (~6-7 GB/s) or the pagefile (~1-4 GB/s) when they fit in RAM.
struct WorkingSetFloorResult {
  bool ok = false;
  bool hard_min = false;
  size_t applied_min_bytes = 0;
  uint32_t os_error = 0;
};
WorkingSetFloorResult set_working_set_floor(size_t min_bytes);

// The physical memory left to Windows and WDDM (dxgmms2.sys) beside a working-set floor and locked weight slabs: an
// eighth of total_phys, at least 2 GiB and at most 8 GiB (2 GiB on a 16 GiB PC, 8 GiB from 64 GiB on).
size_t os_memory_reserve(size_t total_phys) noexcept;

// Maximum bytes of private pageable weight slabs safe to VirtualLock given the machine's current
// physical memory sample and remaining unallocated pinned-pool demand. Leaves OS, WDDM
// (dxgmms2.sys), and runtime pinned allocations generous free physical RAM so VirtualLock never
// starves MmResidentAvailablePages: os_memory_reserve plus 512 MiB.
size_t pageable_ws_lock_budget(size_t pageable_total, const ProcessMemorySample& pm, size_t rem_pinned_need) noexcept;

// Locks/unlocks a private pageable range into the process working set (Windows VirtualLock/VirtualUnlock; does NOT
// consume WDDM GPU pinned quota). Returns false if the OS denies the lock; callers fall back to prefetch_host_range.
bool lock_working_set_range(void* p, size_t bytes);
void unlock_working_set_range(void* p, size_t bytes) noexcept;

// Advises the OS to fault a host range back into the process working set ahead of reading it
// (Windows PrefetchVirtualMemory; no-op elsewhere or when already resident).
void prefetch_host_range(const void* p, size_t bytes) noexcept;

// Takes the whole pages inside [p, p + bytes) that belong to a read-only view of a file (Windows) out of this
// process's working set, and returns their bytes.  Pages the range covers in part, private memory (the heap,
// page-locked buffers) and an image's pages stay as they are; elsewhere it does nothing and returns 0.  Its cost goes
// with the pages it takes out, not with the view's size.
size_t trim_mapped_pages(const void* p, size_t bytes);

// trim_mapped_pages on a thread of its own, in the order given, so that a load's next reads go on while the pages it
// has finished with leave the working set.  A thread starts at the first range where trimming does something.
class MappedPageTrimmer {
 public:
  MappedPageTrimmer() = default;
  ~MappedPageTrimmer();  // the ranges still queued are dropped (left to the working set's own release)
  MappedPageTrimmer(const MappedPageTrimmer&) = delete;
  MappedPageTrimmer& operator=(const MappedPageTrimmer&) = delete;

  void trim(const void* p, size_t bytes);
  // Trims what is queued, then ends the thread; trim() may start another after.
  void finish();

  struct Totals {
    size_t ranges = 0;
    size_t bytes = 0;      // trim_mapped_pages's
    double busy_s = 0;     // the thread's time in it
    double waited_s = 0;   // finish()'s for what was still queued
  };
  Totals totals() const;

 private:
  void run();
  void stop(bool drain);

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::pair<const void*, size_t>> queue_;
  bool closing_ = false, drain_ = false;
  std::thread thread_;
  Totals totals_;
};

}  // namespace flyx::cuda
