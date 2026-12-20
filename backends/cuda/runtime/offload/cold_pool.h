// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The CPU cold-expert path's workers with expert_cpu_pool=1 (weight-offload.md).  A layer visit is one batch of small
// tasks that the workers and the caller claim one at a time, so a worker that a CPU quota throttles or another process
// slows takes fewer of them instead of holding the visit up with a fixed share.  Between batches the workers spin for
// spin_us after the last one they saw, then sleep: a decode round's visits come every 100-300 us and find them awake,
// and an idle engine costs no CPU.  Which worker computes a task never changes its result (cold_visit).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace flyx::cuda {

// The threads the backend's CPU pools may keep busy (their submitting thread included), at least one and at most 64:
// the core's ledger's (BackendOptions::cpu_cap: core/resources/core_ledger.h, the physical cores within a quota, fewer
// while a document is read beside them) where the engine gave one; else the physical cores of this process's affinity
// (two hardware threads of one core count once), no quota known.  Spinning workers past a quota are throttled
// together, mid-visit, and a core's second hardware thread adds little to these memory-bound dots.
int cpu_pool_threads(const volatile int32_t* cap);
// Static usable cores from process affinity and CPU quota (millicores; 0 = no quota), ignoring live CoreLedger leases.
int cpu_static_threads(int cpu_quota_milli);
// The logical processors of this process's affinity (both hardware threads of a core), at least one: a container's
// cpuset or a job's mask, not the machine's (std::thread::hardware_concurrency) where the system tells them apart.
int process_cpus();
// The bytes of the last-level (L3) caches serving this process's processors, each cache once (a server's chiplets'
// or sockets' caches add up: threads spread over them hold that much between them); 0 where the system reports none.
size_t last_level_cache_bytes();
// The host copy workers for a process of `cpus` logical processors (paged/host_transfer_engine.cpp's striped memcpy
// pool): one for every four, as many as a desktop's dual-channel memory feeds beside the copy engines' DMA (2 on 8,
// 4 on 16), at least two (the caller's stripe and one helper; one where the process has a single processor) and at
// most 16, where a stripe of the 4 MiB copies the pool takes first stays 256 KiB and the workers' wake-up stays small
// beside it (a 64-core server: 16, not 4).
inline int host_copy_threads(int cpus) { return cpus <= 1 ? 1 : std::clamp(cpus / 4, 2, 16); }

class ColdPool {
 public:
  // cap (null: none): the ledger's threads now (cpu_pool_threads); workers past it, the caller counted, take no task
  // of a batch started while it is lower and sleep instead of spinning.
  ColdPool(int threads, int spin_us, const volatile int32_t* cap = nullptr);
  ~ColdPool();
  ColdPool(const ColdPool&) = delete;
  ColdPool& operator=(const ColdPool&) = delete;
  int threads() const { return int(workers_.size()) + 1; }
  // fn(task) for every task in [0, n), on the workers and the calling thread; returns once every call has returned,
  // rethrowing the first exception one threw.
  void run(int n, const std::function<void(int)>& fn);
  static constexpr int kMaxBatch = 0xFFFF;  // tasks a batch claims (run splits more into batches)

 private:
  void worker(int index);
  static int read_cpu_cap(const volatile int32_t* cap) {
    return int(std::atomic_ref<int32_t>(*const_cast<int32_t*>(cap)).load(std::memory_order_acquire));
  }
  bool parked(int index) const { return cap_ && index >= std::clamp(read_cpu_cap(cap_), 1, 64); }
  void drain(uint32_t epoch);
  void batch(int base, int n, const std::function<void(int)>& fn);
  // One word holds the batch's epoch (bits 32..63), its task count (16..31) and its next unclaimed task (0..15), so a
  // claim sees a count and an index of the same batch, and a claim made for an older batch fails: a worker that read
  // a new count beside an old head would claim a task the new batch's claims then take again.
  std::atomic<uint64_t> head_{0};
  std::atomic<uint32_t> epoch_{0};
  std::atomic<int> done_{0}, sleepers_{0};
  std::atomic<bool> stop_{false};
  int base_ = 0;
  const std::function<void(int)>* fn_ = nullptr;
  const int spin_us_;
  const volatile int32_t* const cap_;
  std::mutex error_mu_;
  std::exception_ptr error_;
  std::vector<std::thread> workers_;
};

}  // namespace flyx::cuda
