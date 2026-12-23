// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Its own file: windows.h's macros stay out of the backend's other sources.
#include "backends/cuda/runtime/working_set.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <system_error>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace flyx::cuda {

#if defined(_WIN32)
constexpr bool kTrimsPages = true;

ProcessMemorySample sample_process_memory() {
  ProcessMemorySample out;
  PROCESS_MEMORY_COUNTERS_EX pmc{};
  pmc.cb = sizeof(pmc);
  if (K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
    out.working_set_bytes = uint64_t(pmc.WorkingSetSize);
    out.private_bytes = uint64_t(pmc.PrivateUsage);
    out.page_faults = uint64_t(pmc.PageFaultCount);
  }
  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof(ms);
  if (GlobalMemoryStatusEx(&ms)) {
    out.avail_phys_bytes = uint64_t(ms.ullAvailPhys);
    out.total_phys_bytes = uint64_t(ms.ullTotalPhys);
  }
  return out;
}

WorkingSetFloorResult set_working_set_floor(size_t min_bytes) {
  WorkingSetFloorResult res;
  if (min_bytes == 0) {
    res.ok = true;
    return res;
  }
  const HANDLE proc = GetCurrentProcess();
  SIZE_T cur_min = 0, cur_max = 0;
  DWORD cur_flags = 0;
  (void)GetProcessWorkingSetSizeEx(proc, &cur_min, &cur_max, &cur_flags);

  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof(ms);
  size_t cap = min_bytes;
  if (GlobalMemoryStatusEx(&ms)) {
    const size_t total = size_t(ms.ullTotalPhys);
    const size_t os_reserve = os_memory_reserve(total);
    if (total > os_reserve) cap = std::min(min_bytes, total - os_reserve);
  }
  const size_t target_min = std::max(size_t(cur_min), cap);
  // Windows requires max >= min. Use a soft working-set minimum (never HARDWS_MIN_ENABLE):
  // VirtualLock enforces its quota against MinimumWorkingSetSize without hard-locking unrelated
  // process working-set pages (CUDA VMM mappings, mapped file views, heaps) against WDDM's
  // MmResidentAvailablePages budget.
  const size_t target_max = std::max(size_t(cur_max), target_min + (size_t(512) << 20));
  if (SetProcessWorkingSetSizeEx(proc, target_min, target_max,
                                 QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE)) {
    res.ok = true;
    res.hard_min = false;
    res.applied_min_bytes = target_min;
    return res;
  }
  const DWORD flags_err = GetLastError();
  if (SetProcessWorkingSetSizeEx(proc, target_min, target_max, 0)) {
    res.ok = true;
    res.hard_min = false;
    res.applied_min_bytes = target_min;
    res.os_error = uint32_t(flags_err);
    return res;
  }
  res.os_error = uint32_t(GetLastError());
  return res;
}

bool lock_working_set_range(void* p, size_t bytes) {
  if (!p || bytes == 0) return true;
  return VirtualLock(p, bytes) != 0;
}

void unlock_working_set_range(void* p, size_t bytes) noexcept {
  if (!p || bytes == 0) return;
  (void)VirtualUnlock(p, bytes);
}

void prefetch_host_range(const void* p, size_t bytes) noexcept {
  if (!p || bytes == 0) return;
  WIN32_MEMORY_RANGE_ENTRY range{};
  range.VirtualAddress = const_cast<void*>(p);
  range.NumberOfBytes = bytes;
  (void)PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
}

namespace {
// The allocation holding an address (for a file, its whole view), read from the address space's tree alone.
// VirtualQuery would say the same of a view, but it finds where a region ends by walking its page table entries up to
// there: 13 to 25 ns for each page the process has touched, some 0.1 s a call near the start of a 20 GB GGUF's view,
// for each of a load's thousands of tensors.  Windows 10 1607 and later; looked up at run time, as kernel32.lib does
// not import it.  Without it ranges stay in the working set until its release.
using QueryRegion = decltype(&QueryVirtualMemoryInformation);
QueryRegion query_region() {
  static const QueryRegion f = [] {
    const HMODULE m = GetModuleHandleW(L"kernelbase.dll");
    return m ? reinterpret_cast<QueryRegion>(GetProcAddress(m, "QueryVirtualMemoryInformation")) : nullptr;
  }();
  return f;
}
}  // namespace

size_t trim_mapped_pages(const void* p, size_t bytes) {
  static const uintptr_t page = [] {
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    return uintptr_t(si.dwPageSize);
  }();
  const QueryRegion query = query_region();
  const uintptr_t at = reinterpret_cast<uintptr_t>(p);
  if (!query || !p || bytes == 0 || at > UINTPTR_MAX - page) return 0;
  uintptr_t begin = (at + page - 1) / page * page;
  const uintptr_t end = (bytes > UINTPTR_MAX - at ? UINTPTR_MAX : at + bytes) / page * page;
  size_t trimmed = 0;
  while (begin < end) {
    WIN32_MEMORY_REGION_INFORMATION r{};
    if (!query(GetCurrentProcess(), reinterpret_cast<const void*>(begin), MemoryRegionInfo, &r, sizeof(r), nullptr))
      break;
    const uintptr_t base = reinterpret_cast<uintptr_t>(r.AllocationBase);
    const uintptr_t stop = std::min(end, r.RegionSize > UINTPTR_MAX - base ? UINTPTR_MAX : base + r.RegionSize);
    if (stop <= begin) break;
    // A read-only view of a file: its pages are the file's, never written through it, so the working set lets go of
    // them as they are (to the standby list).  On pages no VirtualLock holds VirtualUnlock does that, and fails with
    // ERROR_NOT_LOCKED.
    if (r.MappedDataFile && (r.AllocationProtect & 0xFF) == PAGE_READONLY) {
      VirtualUnlock(reinterpret_cast<void*>(begin), size_t(stop - begin));
      trimmed += size_t(stop - begin);
    }
    begin = stop;
  }
  return trimmed;
}
#else
constexpr bool kTrimsPages = false;

#if defined(__linux__)
namespace {
std::string read_text(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return {};
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}
}  // namespace

ProcessMemorySample sample_process_memory() {
  LinuxMemoryFiles files;
  // The process's cgroup (v2), "0::<path>" in /proc/self/cgroup: "/" in a container with its own cgroup namespace.
  const std::string cgroup = read_text("/proc/self/cgroup");
  size_t at = cgroup.rfind("\n0::");
  at = cgroup.compare(0, 3, "0::") == 0 ? 0 : (at == std::string::npos ? at : at + 1);
  if (at != std::string::npos) {
    const size_t end = std::min(cgroup.find('\n', at), cgroup.size());
    std::string dir = "/sys/fs/cgroup" + cgroup.substr(at + 3, end - at - 3);
    if (dir.back() != '/') dir += '/';
    files.cgroup_max = read_text(dir + "memory.max");
    files.cgroup_current = read_text(dir + "memory.current");
    files.cgroup_stat = read_text(dir + "memory.stat");
  }
  files.meminfo = read_text("/proc/meminfo");
  files.self_status = read_text("/proc/self/status");
  return linux_memory_sample(files);
}
#else
ProcessMemorySample sample_process_memory() { return {}; }
#endif
WorkingSetFloorResult set_working_set_floor(size_t) { return {}; }
bool lock_working_set_range(void*, size_t) { return false; }
void unlock_working_set_range(void*, size_t) noexcept {}
void prefetch_host_range(const void*, size_t) noexcept {}

size_t trim_mapped_pages(const void*, size_t) { return 0; }
#endif

namespace {
// The number after `key` at the start of a line of `text` ("key value [kB]"), times 1024 for a kB figure; 0 if absent.
uint64_t keyed_value(const std::string& text, const char* key) {
  const size_t key_len = std::strlen(key);
  for (size_t line = 0; line < text.size();) {
    const size_t end = std::min(text.find('\n', line), text.size());
    if (end - line > key_len && text.compare(line, key_len, key) == 0 &&
        (text[line + key_len] == ' ' || text[line + key_len] == '\t')) {
      size_t i = line + key_len;
      while (i < end && (text[i] == ' ' || text[i] == '\t')) ++i;
      uint64_t v = 0;
      while (i < end && text[i] >= '0' && text[i] <= '9') v = v * 10 + uint64_t(text[i++] - '0');
      while (i < end && text[i] == ' ') ++i;
      return text.compare(i, 2, "kB") == 0 ? v * 1024 : v;
    }
    line = end + 1;
  }
  return 0;
}

// A file of one number ("123\n"); 0 for anything else ("max\n", empty).
uint64_t single_value(const std::string& text) {
  size_t i = 0;
  uint64_t v = 0;
  if (text.empty() || text[0] < '0' || text[0] > '9') return 0;
  while (i < text.size() && text[i] >= '0' && text[i] <= '9') v = v * 10 + uint64_t(text[i++] - '0');
  return v;
}
}  // namespace

ProcessMemorySample linux_memory_sample(const LinuxMemoryFiles& files) {
  ProcessMemorySample out;
  out.working_set_bytes = keyed_value(files.self_status, "VmRSS:");
  out.private_bytes = keyed_value(files.self_status, "RssAnon:");
  out.total_phys_bytes = keyed_value(files.meminfo, "MemTotal:");
  out.avail_phys_bytes = keyed_value(files.meminfo, "MemAvailable:");
  const uint64_t limit = single_value(files.cgroup_max);
  if (limit > 0 && (out.total_phys_bytes == 0 || limit < out.total_phys_bytes)) {
    const uint64_t held = single_value(files.cgroup_current);
    const uint64_t cache =
        keyed_value(files.cgroup_stat, "active_file") + keyed_value(files.cgroup_stat, "inactive_file");
    const uint64_t used = held - std::min(held, cache);
    const uint64_t room = limit - std::min(limit, used);
    out.total_phys_bytes = limit;
    out.avail_phys_bytes = out.avail_phys_bytes == 0 ? room : std::min(out.avail_phys_bytes, room);
  }
  return out;
}

size_t os_memory_reserve(size_t total_phys) noexcept {
  // An eighth of the RAM, at least 2 GiB and at most 8 GiB: Windows and WDDM's own needs (the kernel's paged pools,
  // dxgmms2.sys's resident pages, the desktop) do not grow with the RAM installed, so the eighth that leaves a 16 to
  // 64 GiB PC its 2 to 8 GiB would withhold 64 GiB of a 512 GiB workstation.
  constexpr size_t kGiB = size_t(1) << 30;
  return std::clamp(total_phys / 8, 2 * kGiB, 8 * kGiB);
}

size_t pageable_ws_lock_budget(size_t pageable_total, const ProcessMemorySample& pm,
                               size_t rem_pinned_need) noexcept {
  if (pageable_total == 0) return 0;
  const size_t total_phys = size_t(pm.total_phys_bytes);
  const size_t avail_phys = size_t(pm.avail_phys_bytes);
  // Reserve os_memory_reserve for Windows + WDDM plus 512 MiB for runtime pinned allocations
  // (WC ring, mailboxes, CUDA events/staging) on top of remaining reserved host_pool demand. Never add
  // pm.working_set_bytes: it already includes resident pinned and pageable allocations.
  constexpr size_t kRuntimePinnedReserve = size_t(512) << 20;
  const size_t os_wddm_reserve = os_memory_reserve(total_phys) + kRuntimePinnedReserve;
  const size_t headroom_needed =
      rem_pinned_need > SIZE_MAX - os_wddm_reserve ? SIZE_MAX : rem_pinned_need + os_wddm_reserve;
  if (avail_phys <= headroom_needed) return 0;
  return std::min(pageable_total, avail_phys - headroom_needed);
}

namespace {
double seconds_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}
}  // namespace

MappedPageTrimmer::~MappedPageTrimmer() { stop(false); }

void MappedPageTrimmer::trim(const void* p, size_t bytes) {
  if (!kTrimsPages || !p || bytes == 0) return;
  std::unique_lock lock(mu_);
  if (!thread_.joinable()) {
    closing_ = drain_ = false;
    try {
      thread_ = std::thread([this] { run(); });
    } catch (const std::system_error&) {
      // No thread to be had: the caller trims (the same pages, in its own time).
      lock.unlock();
      const auto t0 = std::chrono::steady_clock::now();
      const size_t n = trim_mapped_pages(p, bytes);
      const double s = seconds_since(t0);
      lock.lock();
      ++totals_.ranges;
      totals_.bytes += n;
      totals_.busy_s += s;
      return;
    }
  }
  queue_.emplace_back(p, bytes);
  cv_.notify_one();
}

void MappedPageTrimmer::run() {
  std::unique_lock lock(mu_);
  for (;;) {
    cv_.wait(lock, [&] { return closing_ || !queue_.empty(); });
    if (closing_ && (!drain_ || queue_.empty())) return;
    const auto [p, bytes] = queue_.front();
    queue_.pop_front();
    lock.unlock();
    const auto t0 = std::chrono::steady_clock::now();
    const size_t n = trim_mapped_pages(p, bytes);
    const double s = seconds_since(t0);
    lock.lock();
    ++totals_.ranges;
    totals_.bytes += n;
    totals_.busy_s += s;
  }
}

void MappedPageTrimmer::stop(bool drain) {
  {
    std::lock_guard lock(mu_);
    if (!thread_.joinable()) return;
    closing_ = true;
    drain_ = drain;
    if (!drain) queue_.clear();
  }
  cv_.notify_one();
  thread_.join();
}

void MappedPageTrimmer::finish() {
  const auto t0 = std::chrono::steady_clock::now();
  stop(true);
  const double s = seconds_since(t0);
  std::lock_guard lock(mu_);
  totals_.waited_s += s;
}

MappedPageTrimmer::Totals MappedPageTrimmer::totals() const {
  std::lock_guard lock(mu_);
  return totals_;
}

}  // namespace flyx::cuda
