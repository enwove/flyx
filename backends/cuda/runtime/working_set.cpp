// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Its own file: windows.h's macros stay out of the backend's other sources.
#include "backends/cuda/runtime/working_set.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <system_error>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace flyx::cuda {

#if defined(_WIN32)
constexpr bool kTrimsPages = true;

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

size_t trim_mapped_pages(const void*, size_t) { return 0; }
#endif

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
