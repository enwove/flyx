// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The file pages a load has copied, out of the process's working set (backends/cuda/runtime/working_set.h).  On
// Windows, read through QueryWorkingSetEx: trim_mapped_pages takes the whole pages inside a range of a read-only file
// mapping out of the working set and no other page (not one the range covers in part, not the rest of the view, not
// the heap's), also where the range runs past the view's end, and the mapping reads the file's bytes after; MappedPageTrimmer does the same on its own thread by
// finish(), and starts again after it.  Elsewhere both do nothing.
#include "backends/cuda/runtime/working_set.h"
#include "core/os/os.h"
#include "tests/common/check.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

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

namespace {

using flyx::cuda::MappedPageTrimmer;
using flyx::cuda::trim_mapped_pages;
using flyx::test::check;

constexpr size_t kPages = 64;

size_t page_size() {
#if defined(_WIN32)
  SYSTEM_INFO si{};
  GetSystemInfo(&si);
  return si.dwPageSize;
#else
  return 4096;
#endif
}

// Reads a byte of each page: the pages enter the working set.
void touch(const uint8_t* p, size_t pages, size_t page) {
  const volatile uint8_t* v = p;
  unsigned sum = 0;
  for (size_t i = 0; i < pages; ++i) sum += v[i * page];
  (void)sum;
}

#if defined(_WIN32)
// Which of the pages from p on are in this process's working set.
std::vector<bool> resident(const uint8_t* p, size_t pages, size_t page) {
  std::vector<PSAPI_WORKING_SET_EX_INFORMATION> info(pages);
  for (size_t i = 0; i < pages; ++i) info[i].VirtualAddress = const_cast<uint8_t*>(p + i * page);
  std::vector<bool> out(pages, false);
  if (!QueryWorkingSetEx(GetCurrentProcess(), info.data(), DWORD(pages * sizeof(info[0])))) return out;
  for (size_t i = 0; i < pages; ++i) out[i] = info[i].VirtualAttributes.Valid != 0;
  return out;
}

// Whether pages [first, last) are out of the working set and every other one in it.
bool out_exactly(const std::vector<bool>& in, size_t first, size_t last) {
  for (size_t i = 0; i < in.size(); ++i)
    if (in[i] == (i >= first && i < last)) return false;
  return true;
}
#endif

void test_mapping(const std::filesystem::path& path) {
  const size_t page = page_size(), bytes = kPages * page;
  std::vector<uint8_t> content(bytes);
  for (size_t i = 0; i < bytes; ++i) content[i] = uint8_t(i * 7 + i / page);
  {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(content.data()), std::streamsize(bytes));
  }
  flyx::os::MappedFile mf;
  std::string err;
  if (!mf.open(path.string(), &err)) {
    check(false, "the test file maps: " + err);
    return;
  }
  const uint8_t* data = mf.data();
  check(trim_mapped_pages(nullptr, bytes) == 0 && trim_mapped_pages(data, 0) == 0, "no range, nothing trimmed");
  check(trim_mapped_pages(data + 1, page - 2) == 0, "a range inside one page covers no whole page");

#if defined(_WIN32)
  touch(data, kPages, page);
  check(resident(data, kPages, page) == std::vector<bool>(kPages, true), "every page read is in the working set");
  // Half a page into page 0 to half a page into page 10: pages 1 to 9 whole.
  check(trim_mapped_pages(data + page / 2, 10 * page) == 9 * page, "the bytes of the 9 whole pages inside");
  check(out_exactly(resident(data, kPages, page), 1, 10),
        "pages 1 to 9 leave the working set; 0 and 10, which the range covers in part, and the rest stay");
  check(std::memcmp(data, content.data(), bytes) == 0, "the mapping reads the file's bytes after");
  check(resident(data, kPages, page) == std::vector<bool>(kPages, true), "and its pages are back once read");
  // From page 60 to 6 pages past the view's end: the view's last 4 pages leave (what lies past the view is not its).
  check(trim_mapped_pages(data + 60 * page, 10 * page) >= 4 * page, "at least the view's 4 pages inside the range");
  check(out_exactly(resident(data, kPages, page), 60, kPages), "pages 60 to 63 leave the working set, the rest stay");
  touch(data, kPages, page);

  std::vector<uint8_t> heap(16 * page + page, 1);
  uint8_t* aligned = heap.data() + (page - reinterpret_cast<uintptr_t>(heap.data()) % page) % page;
  touch(aligned, 16, page);
  check(trim_mapped_pages(aligned, 16 * page) == 0, "private memory: nothing trimmed");
  check(resident(aligned, 16, page) == std::vector<bool>(16, true), "and the heap's pages stay in the working set");

  MappedPageTrimmer trimmer;
  trimmer.trim(data + 16 * page, 8 * page);
  trimmer.trim(data + 32 * page, 8 * page);
  trimmer.trim(aligned, 16 * page);
  trimmer.finish();
  auto in = resident(data, kPages, page);
  bool ok = true;
  for (size_t i = 0; i < kPages; ++i) ok = ok && in[i] == !((i >= 16 && i < 24) || (i >= 32 && i < 40));
  check(ok, "the trimmer's two ranges are out of the working set by finish(), the pages between them in it");
  check(trimmer.totals().ranges == 3 && trimmer.totals().bytes == 16 * page,
        "three ranges trimmed, 16 pages of them mapped");
  check(resident(aligned, 16, page) == std::vector<bool>(16, true), "the heap's range stays in the working set");

  touch(data, kPages, page);
  trimmer.trim(data, bytes);
  trimmer.finish();
  check(resident(data, kPages, page) == std::vector<bool>(kPages, false), "a trimmer finished trims again");
  check(trimmer.totals().ranges == 4 && trimmer.totals().bytes == 16 * page + bytes, "its totals add up");
  {
    MappedPageTrimmer dropped;  // ends without finish(): what is still queued is dropped, the thread joined
    dropped.trim(data, bytes);
  }
  check(std::memcmp(data, content.data(), bytes) == 0, "the mapping reads the file's bytes at the end");
#else
  touch(data, kPages, page);
  check(trim_mapped_pages(data, bytes) == 0, "nothing to trim outside Windows");
  MappedPageTrimmer trimmer;
  trimmer.trim(data, bytes);
  trimmer.finish();
  check(trimmer.totals().ranges == 0, "the trimmer starts no thread outside Windows");
  check(std::memcmp(data, content.data(), bytes) == 0, "the mapping reads the file's bytes");
#endif
}

void test_pageable_ws_lock_budget() {
  using flyx::cuda::ProcessMemorySample;
  using flyx::cuda::pageable_ws_lock_budget;
  constexpr size_t kGiB = size_t(1) << 30;
  constexpr size_t kMiB = size_t(1) << 20;

  // Tight 32 GiB Windows machine: 16 GiB working set already holds pinned + pageable weights,
  // leaving only 1.4 GiB avail_phys. Must return 0 (never add working_set_bytes to avail_phys).
  {
    ProcessMemorySample pm{};
    pm.total_phys_bytes = 32 * kGiB;
    pm.working_set_bytes = 16 * kGiB;
    pm.avail_phys_bytes = 1400 * kMiB;
    check(pageable_ws_lock_budget(6 * kGiB, pm, 0) == 0,
          "tight RAM refuses VirtualLock even when working_set_bytes is large");
  }
  // 32 GiB machine right at the 4.5 GiB reserve boundary (max(2 GiB, 32/8=4 GiB) + 512 MiB).
  {
    ProcessMemorySample pm{};
    pm.total_phys_bytes = 32 * kGiB;
    pm.working_set_bytes = 16 * kGiB;
    pm.avail_phys_bytes = 4 * kGiB + 512 * kMiB;
    check(pageable_ws_lock_budget(6 * kGiB, pm, 0) == 0, "at exact reserve boundary budget is 0");
    pm.avail_phys_bytes += 1 * kGiB;
    check(pageable_ws_lock_budget(6 * kGiB, pm, 0) == 1 * kGiB,
          "partial headroom above reserve locks only the excess");
    check(pageable_ws_lock_budget(6 * kGiB, pm, 1 * kGiB) == 0,
          "remaining reserved pinned pool demand reduces lock budget");
  }
  // Spacious 64 GiB machine: 32 GiB avail_phys easily covers 8.5 GiB reserve + 6 GiB pageable.
  {
    ProcessMemorySample pm{};
    pm.total_phys_bytes = 64 * kGiB;
    pm.working_set_bytes = 18 * kGiB;
    pm.avail_phys_bytes = 32 * kGiB;
    check(pageable_ws_lock_budget(6 * kGiB, pm, 2 * kGiB) == 6 * kGiB,
          "ample free RAM permits locking full pageable slab");
  }
  // The reserve for Windows and WDDM: an eighth of the RAM from 16 to 64 GiB (as before), held at 8 GiB above that:
  // a 512 GiB workstation keeps 8 GiB (not 64) and locks the rest it has free.
  {
    using flyx::cuda::os_memory_reserve;
    check(os_memory_reserve(8 * kGiB) == 2 * kGiB && os_memory_reserve(16 * kGiB) == 2 * kGiB,
          "os_memory_reserve: at least 2 GiB (16 GiB and smaller hosts)");
    check(os_memory_reserve(32 * kGiB) == 4 * kGiB && os_memory_reserve(64 * kGiB) == 8 * kGiB,
          "os_memory_reserve: an eighth of 32 and 64 GiB, as before");
    check(os_memory_reserve(128 * kGiB) == 8 * kGiB && os_memory_reserve(512 * kGiB) == 8 * kGiB,
          "os_memory_reserve: at most 8 GiB (128 and 512 GiB hosts)");
    const struct {
      size_t total, reserve;
    } hosts[] = {{16 * kGiB, 2 * kGiB}, {32 * kGiB, 4 * kGiB}, {64 * kGiB, 8 * kGiB}, {512 * kGiB, 8 * kGiB}};
    for (const auto& h : hosts) {
      ProcessMemorySample pm{};
      pm.total_phys_bytes = h.total;
      pm.avail_phys_bytes = h.total / 2;
      const size_t headroom = h.reserve + 512 * kMiB;
      check(pageable_ws_lock_budget(h.total, pm, 0) == h.total / 2 - headroom,
            "budget leaves the reserve and 512 MiB of the free RAM (" + std::to_string(h.total / kGiB) + " GiB)");
      pm.avail_phys_bytes = headroom;
      check(pageable_ws_lock_budget(h.total, pm, 0) == 0,
            "budget 0 at the reserve's boundary (" + std::to_string(h.total / kGiB) + " GiB)");
    }
    ProcessMemorySample big{};
    big.total_phys_bytes = 512 * kGiB;
    big.avail_phys_bytes = 330 * kGiB;
    check(pageable_ws_lock_budget(300 * kGiB, big, 20 * kGiB) == 300 * kGiB,
          "512 GiB host: a 300 GiB slab locks whole beside 20 GiB of pinned demand (64.5 GiB withheld: 245.5 GiB)");
    big.avail_phys_bytes = 320 * kGiB;
    check(pageable_ws_lock_budget(300 * kGiB, big, 20 * kGiB) == 320 * kGiB - 20 * kGiB - 8 * kGiB - 512 * kMiB,
          "512 GiB host: 8.5 GiB withheld beside the pinned demand");
  }
  // Zero pageable or zero avail_phys always returns 0.
  {
    ProcessMemorySample pm{};
    pm.total_phys_bytes = 32 * kGiB;
    pm.avail_phys_bytes = 20 * kGiB;
    check(pageable_ws_lock_budget(0, pm, 0) == 0, "zero pageable returns 0");
    pm.avail_phys_bytes = 0;
    check(pageable_ws_lock_budget(1 * kGiB, pm, 0) == 0, "zero avail_phys returns 0");
  }
#if defined(_WIN32)
  // Soft working-set floor never enables HARDWS_MIN_ENABLE (which double-charges WDDM physical quota).
  const auto fl = flyx::cuda::set_working_set_floor(64 * kMiB);
  check(!fl.hard_min, "set_working_set_floor never sets HARDWS_MIN_ENABLE");
#endif
}

// Linux's memory files as a container (a cgroup v2 limit of 175 GiB on a 1.5 TB machine) and a plain machine give them.
void test_linux_memory_sample() {
  using flyx::cuda::LinuxMemoryFiles;
  using flyx::cuda::linux_memory_sample;
  constexpr uint64_t kGiB = uint64_t(1) << 30;
  const std::string meminfo =
      "MemTotal:       1584398336 kB\nMemFree:        415236096 kB\nMemAvailable:   1156579328 kB\n"
      "Buffers:          123456 kB\n";
  const std::string status = "Name:\tflyx\nVmPeak:\t  999 kB\nVmRSS:\t 1048576 kB\nRssAnon:\t  524288 kB\n";

  LinuxMemoryFiles pod;
  pod.cgroup_max = "187999997952\n";
  pod.cgroup_current = std::to_string(180 * kGiB) + "\n";
  pod.cgroup_stat = "anon " + std::to_string(170 * kGiB) + "\nfile " + std::to_string(10 * kGiB) +
                    "\ninactive_anon 0\nactive_anon " + std::to_string(170 * kGiB) + "\ninactive_file " +
                    std::to_string(6 * kGiB) + "\nactive_file " + std::to_string(4 * kGiB) + "\n";
  pod.meminfo = meminfo;
  pod.self_status = status;
  const auto in_pod = linux_memory_sample(pod);
  check(in_pod.total_phys_bytes == 187999997952ull, "a cgroup's limit below the RAM is the total");
  check(in_pod.avail_phys_bytes == 187999997952ull - 170 * kGiB,
        "the cgroup's room: its limit less what it holds, its page cache counted free");
  check(in_pod.working_set_bytes == 1024 * 1024 * 1024ull && in_pod.private_bytes == 512 * 1024 * 1024ull,
        "VmRSS and RssAnon in kB");

  LinuxMemoryFiles full = pod;
  full.cgroup_current = std::to_string(190 * kGiB) + "\n";  // more than the limit with the cache: no room
  full.cgroup_stat = "active_file 0\ninactive_file 0\n";
  check(linux_memory_sample(full).avail_phys_bytes == 0, "a cgroup at its limit has no room");

  LinuxMemoryFiles machine = pod;
  machine.cgroup_max = "max\n";
  const auto plain = linux_memory_sample(machine);
  check(plain.total_phys_bytes == 1584398336ull * 1024 && plain.avail_phys_bytes == 1156579328ull * 1024,
        "no cgroup limit: MemTotal and MemAvailable");

  LinuxMemoryFiles wide = pod;
  wide.cgroup_max = std::to_string(4096 * kGiB) + "\n";  // a limit above the RAM does not bind
  check(linux_memory_sample(wide).total_phys_bytes == 1584398336ull * 1024, "a limit above the RAM is not the total");

  const auto nothing = linux_memory_sample(LinuxMemoryFiles{});
  check(nothing.total_phys_bytes == 0 && nothing.avail_phys_bytes == 0 && nothing.working_set_bytes == 0,
        "nothing read, nothing known");
}

}  // namespace

int main() {
  test_pageable_ws_lock_budget();
  test_linux_memory_sample();
  const auto path =
      std::filesystem::temp_directory_path() / ("flyx-working-set-" + std::to_string(flyx::os::process_id()) + ".bin");
  test_mapping(path);
  std::error_code ec;
  std::filesystem::remove(path, ec);
  return flyx::test::finish("working_set");
}
