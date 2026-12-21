// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/cold_pool.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace flyx::cuda {
namespace {
void relax() {
#if defined(_M_X64) || defined(__x86_64__)
  _mm_pause();
#else
  std::this_thread::yield();
#endif
}

#if defined(__linux__)
std::string first_line(const std::string& path) {
  std::string s;
  if (FILE* f = std::fopen(path.c_str(), "r")) {
    char buf[128];
    if (std::fgets(buf, sizeof(buf), f)) s = buf;
    std::fclose(f);
  }
  return s;
}
#endif

int count_physical_cores() {
#if defined(_WIN32)
  DWORD_PTR process = 0, system = 0;
  if (!GetProcessAffinityMask(GetCurrentProcess(), &process, &system) || process == 0) process = ~DWORD_PTR(0);
  DWORD bytes = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
  std::vector<char> buf(bytes);
  auto* info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data());
  if (!bytes || !GetLogicalProcessorInformationEx(RelationProcessorCore, info, &bytes))
    return int(std::max(1u, std::thread::hardware_concurrency()));
  constexpr size_t kMinCore =
      offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor) + sizeof(PROCESSOR_RELATIONSHIP);
  int cores = 0;
  for (size_t at = 0; at + kMinCore <= bytes;) {
    const auto* p = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + at);
    if (p->Size < kMinCore || at + p->Size > bytes) break;
    if (p->Relationship == RelationProcessorCore && p->Processor.GroupCount > 0 &&
        (p->Processor.GroupMask[0].Group != 0 || (p->Processor.GroupMask[0].Mask & process)))
      ++cores;
    at += p->Size;
  }
  return std::max(1, cores);
#elif defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) != 0) return int(std::max(1u, std::thread::hardware_concurrency()));
  std::set<std::pair<std::string, std::string>> cores;
  int cpus = 0;
  for (int c = 0; c < CPU_SETSIZE; ++c) {
    if (!CPU_ISSET(c, &set)) continue;
    ++cpus;
    const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
    const std::string core = first_line(base + "core_id"), package = first_line(base + "physical_package_id");
    cores.emplace(package, core.empty() ? std::to_string(c) : core);
  }
  return std::max(1, cores.empty() ? cpus : int(cores.size()));
#else
  return int(std::max(1u, std::thread::hardware_concurrency()));
#endif
}

// Counted once: on Linux the count reads two files for every processor, milliseconds on a server, and every publish of
// a plan asks for the pools' threads, once for each layer the CPU computes.
int physical_cores() {
  static const int cores = count_physical_cores();
  return cores;
}
}  // namespace

int cpu_pool_threads(const volatile int32_t* cap) {
  return std::clamp(cap ? int(std::atomic_ref<int32_t>(*const_cast<int32_t*>(cap)).load(std::memory_order_acquire))
                        : physical_cores(),
                    1, 64);
}

int cpu_static_threads(int cpu_quota_milli) {
  const int cores = physical_cores();
  const int usable = cpu_quota_milli > 0 ? std::min(std::max(1, cpu_quota_milli / 1000), cores) : cores;
  return std::clamp(usable, 1, 64);
}

namespace {
#if defined(_WIN32)
// The processor information of one relationship (RelationProcessorCore, RelationCache); empty where none is given.
std::vector<char> processor_info(LOGICAL_PROCESSOR_RELATIONSHIP relation) {
  DWORD bytes = 0;
  GetLogicalProcessorInformationEx(relation, nullptr, &bytes);
  std::vector<char> buf(bytes);
  auto* info = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data());
  if (!bytes || !GetLogicalProcessorInformationEx(relation, info, &bytes)) return {};
  buf.resize(bytes);
  return buf;
}
// Group 0's processors this process may run on (all of them where the mask says nothing: a process with threads in
// several groups gets zeros); the other groups' are counted whole, as physical_cores counts their cores.
KAFFINITY process_mask() {
  DWORD_PTR process = 0, system = 0;
  if (!GetProcessAffinityMask(GetCurrentProcess(), &process, &system) || process == 0) return ~KAFFINITY(0);
  return KAFFINITY(process);
}
KAFFINITY usable(const GROUP_AFFINITY& g, KAFFINITY process) { return g.Group != 0 ? g.Mask : g.Mask & process; }
#elif defined(__linux__)
// A sysfs cache size ("32768K", "1M"), bytes; 0 where unreadable.
size_t cache_size_bytes(const std::string& text) {
  char* end = nullptr;
  const unsigned long long n = std::strtoull(text.c_str(), &end, 10);
  if (!end || end == text.c_str()) return 0;
  switch (*end) {
    case 'K': case 'k': return size_t(n) << 10;
    case 'M': case 'm': return size_t(n) << 20;
    case 'G': case 'g': return size_t(n) << 30;
    default: return size_t(n);
  }
}
#endif
}  // namespace

int process_cpus() {
#if defined(_WIN32)
  const std::vector<char> buf = processor_info(RelationProcessorCore);
  const KAFFINITY process = process_mask();
  constexpr size_t kMinCore =
      offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor) + sizeof(PROCESSOR_RELATIONSHIP);
  int cpus = 0;
  for (size_t at = 0; at + kMinCore <= buf.size();) {
    const auto* p = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + at);
    if (p->Size < kMinCore || at + p->Size > buf.size()) break;
    if (p->Relationship == RelationProcessorCore && p->Processor.GroupCount > 0)
      cpus += std::popcount(uint64_t(usable(p->Processor.GroupMask[0], process)));
    at += p->Size;
  }
  return cpus > 0 ? cpus : int(std::max(1u, std::thread::hardware_concurrency()));
#elif defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0) return std::max(1, CPU_COUNT(&set));
  return int(std::max(1u, std::thread::hardware_concurrency()));
#else
  return int(std::max(1u, std::thread::hardware_concurrency()));
#endif
}

size_t last_level_cache_bytes() {
#if defined(_WIN32)
  const std::vector<char> buf = processor_info(RelationCache);
  const KAFFINITY process = process_mask();
  constexpr size_t kMinCache =
      offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Cache) + sizeof(CACHE_RELATIONSHIP);
  size_t total = 0;
  for (size_t at = 0; at + kMinCache <= buf.size();) {
    const auto* p = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + at);
    if (p->Size < kMinCache || at + p->Size > buf.size()) break;
    // One entry a cache; its processors in GroupMask (the first of GroupMasks where a cache spans groups).
    if (p->Relationship == RelationCache && p->Cache.Level == 3 &&
        (p->Cache.Type == CacheUnified || p->Cache.Type == CacheData) && usable(p->Cache.GroupMask, process) != 0)
      total += size_t(p->Cache.CacheSize);
    at += p->Size;
  }
  return total;
#elif defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  const bool own = sched_getaffinity(0, sizeof(set), &set) == 0;
  const int last = own ? CPU_SETSIZE : int(std::max(1u, std::thread::hardware_concurrency()));
  std::set<std::string> seen;  // a cache's processors (shared_cpu_map): each cache once
  size_t total = 0;
  for (int c = 0; c < last; ++c) {
    if (own && !CPU_ISSET(c, &set)) continue;
    const std::string cpu = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cache/index";
    for (int i = 0; i < 16; ++i) {
      const std::string base = cpu + std::to_string(i) + "/";
      const std::string level = first_line(base + "level");
      if (level.empty()) break;
      const std::string type = first_line(base + "type");
      if (std::atoi(level.c_str()) != 3 || type.rfind("Instruction", 0) == 0) continue;
      if (seen.insert(first_line(base + "shared_cpu_map")).second) total += cache_size_bytes(first_line(base + "size"));
    }
  }
  return total;
#else
  return 0;
#endif
}

ColdPool::ColdPool(int threads, int spin_us, const volatile int32_t* cap)
    : spin_us_(std::max(0, spin_us)), cap_(cap) {
  const int n = std::clamp(threads, 1, 64);
  workers_.reserve(size_t(n - 1));
  try {
    for (int i = 1; i < n; ++i) workers_.emplace_back([this, i] { worker(i); });
  } catch (...) {
    stop_.store(true);
    epoch_.fetch_add(1);
    epoch_.notify_all();
    for (auto& t : workers_) t.join();
    throw;
  }
}

ColdPool::~ColdPool() {
  stop_.store(true, std::memory_order_seq_cst);
  epoch_.fetch_add(1, std::memory_order_seq_cst);
  epoch_.notify_all();
  for (auto& t : workers_)
    if (t.joinable()) t.join();
}

void ColdPool::drain(uint32_t epoch) {
  uint64_t h = head_.load(std::memory_order_acquire);
  for (;;) {
    if (uint32_t(h >> 32) != epoch || (h & 0xFFFF) >= ((h >> 16) & 0xFFFF)) return;
    if (!head_.compare_exchange_weak(h, h + 1, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
    try {
      (*fn_)(base_ + int(h & 0xFFFF));
    } catch (...) {
      std::lock_guard lock(error_mu_);
      if (!error_) error_ = std::current_exception();
    }
    done_.fetch_add(1, std::memory_order_release);
    h = head_.load(std::memory_order_acquire);
  }
}

void ColdPool::worker(int index) {
  uint32_t seen = epoch_.load(std::memory_order_acquire);
  auto awake = std::chrono::steady_clock::now();
  for (;;) {
    // Past the ledger's threads: no claim, no spin, a look at the cap a millisecond (no batch wakes it).
    while (parked(index)) {
      if (stop_.load(std::memory_order_relaxed)) return;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      seen = epoch_.load(std::memory_order_acquire);
      awake = std::chrono::steady_clock::now() - std::chrono::microseconds(spin_us_);
    }
    uint32_t spins = 0;
    while (epoch_.load(std::memory_order_acquire) == seen) {
      if (stop_.load(std::memory_order_relaxed)) return;
      if (parked(index)) break;
      relax();
      if ((++spins & 63u) || std::chrono::steady_clock::now() - awake < std::chrono::microseconds(spin_us_)) continue;
      // Past the spin window: sleep until the next batch.  seq_cst against run(): it sees this sleeper, or this
      // sees its epoch, so no batch is slept through.
      sleepers_.fetch_add(1, std::memory_order_seq_cst);
      epoch_.wait(seen, std::memory_order_seq_cst);
      sleepers_.fetch_sub(1, std::memory_order_relaxed);
    }
    if (stop_.load(std::memory_order_acquire)) return;
    if (parked(index)) continue;
    seen = epoch_.load(std::memory_order_acquire);
    drain(seen);
    awake = std::chrono::steady_clock::now();
  }
}

void ColdPool::run(int n, const std::function<void(int)>& fn) {
  error_ = nullptr;
  for (int base = 0; base < n; base += kMaxBatch) batch(base, std::min(kMaxBatch, n - base), fn);
  if (error_) std::rethrow_exception(error_);
}

void ColdPool::batch(int base, int n, const std::function<void(int)>& fn) {
  fn_ = &fn;
  base_ = base;
  done_.store(0, std::memory_order_relaxed);
  const uint32_t epoch = epoch_.load(std::memory_order_relaxed) + 1;
  // The batch (fn_, base_, done_) before its head, the head before the epoch the workers watch.  No claim of the
  // previous batch is open: they all ended (done_), and its head's index has reached its count.
  head_.store(uint64_t(epoch) << 32 | uint64_t(n) << 16, std::memory_order_release);
  epoch_.store(epoch, std::memory_order_seq_cst);
  if (sleepers_.load(std::memory_order_seq_cst)) epoch_.notify_all();
  drain(epoch);
  while (done_.load(std::memory_order_acquire) < n) relax();
  fn_ = nullptr;
}

}  // namespace flyx::cuda
