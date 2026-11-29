// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/hybrid_pool.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

#if defined(__linux__)
#include <sched.h>
#endif

#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif

namespace flyx::cuda {
namespace {
int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
void relax() {
#if defined(_M_X64) || defined(__x86_64__)
  _mm_pause();
#else
  std::this_thread::yield();
#endif
}
std::string read_line(const char* path) {
  std::string s;
  if (FILE* f = std::fopen(path, "r")) {
    char buf[128];
    if (std::fgets(buf, sizeof(buf), f)) s = buf;
    std::fclose(f);
  }
  return s;
}
// The CPUs this process may run on: its affinity mask's and, on Linux, at most its cgroup's CPU quota.
int usable_cpus() {
  int n = int(std::thread::hardware_concurrency());
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0 && CPU_COUNT(&set) > 0)
    n = n > 0 ? std::min(n, CPU_COUNT(&set)) : CPU_COUNT(&set);
  int quota = cgroup_cpu_max_cpus(read_line("/sys/fs/cgroup/cpu.max"));
  if (!quota)  // cgroup v1: the quota and the period in two files (-1: none)
    quota = cgroup_cpu_max_cpus(read_line("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") + " " +
                                read_line("/sys/fs/cgroup/cpu/cpu.cfs_period_us"));
  if (quota > 0) n = n > 0 ? std::min(n, quota) : quota;
#endif
  return std::max(1, n);
}
}  // namespace

int cgroup_cpu_max_cpus(const std::string& cpu_max) {
  long long quota = 0, period = 0;
  if (std::sscanf(cpu_max.c_str(), "%lld %lld", &quota, &period) != 2 || quota <= 0 || period <= 0) return 0;
  return int(std::max(1LL, quota / period));
}

int hybrid_default_threads(int logical, int usable) {
  const int cores = logical > 1 ? logical / 2 : 1;
  return std::clamp(std::min(cores, usable) - 1, 1, 16);
}

HybridPool::HybridPool(int threads, CpuIsa isa) : isa_(isa) {
  const int n = threads > 0 ? std::min(threads, 64)
                            : hybrid_default_threads(int(std::thread::hardware_concurrency()), usable_cpus());
  for (int i = 0; i < n; ++i) workers_.emplace_back([this, i] {
    while (!stop_.load(std::memory_order_relaxed)) {
      if (take_chunk()) continue;
      // One worker starts the visits: the others only take chunks, so the boxes' lock is not contended.
      if (i == 0 && lead()) continue;
      if (now_ns() < awake_until_.load()) {
        relax();
        continue;
      }
      std::unique_lock lock(sleep_mu_);
      ++sleeping_;
      sleep_cv_.wait_for(lock, std::chrono::milliseconds(200),
                         [&] { return stop_.load() || now_ns() < awake_until_.load(); });
      --sleeping_;
    }
  });
}

HybridPool::~HybridPool() {
  stop_ = true;
  {
    std::lock_guard lock(sleep_mu_);
  }
  sleep_cv_.notify_all();
  for (auto& t : workers_) t.join();
}

void HybridPool::add_plane(const uint8_t* base, size_t pages, size_t granule) {
  std::lock_guard lock(planes_mu_);
  planes_.push_back({base, pages, granule, std::vector<uint8_t>(pages, 0)});
}

void HybridPool::set_readable(const uint8_t* base, size_t page, bool readable) {
  std::lock_guard lock(planes_mu_);
  for (auto& p : planes_)
    if (p.base == base && page < p.pages) p.readable[page] = readable ? 1 : 0;
}

bool HybridPool::readable(const void* at, size_t bytes) {
  if (!bytes) return true;
  std::lock_guard lock(planes_mu_);
  const auto* a = static_cast<const uint8_t*>(at);
  for (const auto& p : planes_) {
    const uint8_t* end = p.base + p.pages * p.granule;
    if (a < p.base || a >= end) continue;
    if (bytes > size_t(end - a)) return false;
    const size_t first = size_t(a - p.base) / p.granule, last = (size_t(a - p.base) + bytes - 1) / p.granule;
    for (size_t i = first; i <= last; ++i)
      if (!p.readable[i]) return false;
    return true;
  }
  return false;
}

void HybridPool::add(HybridMailbox* box) {
  std::lock_guard lead(lead_mu_);
  std::lock_guard lock(boxes_mu_);
  box->ticket = box->doorbell;  // nothing outstanding
  boxes_.push_back({box, box->doorbell});
}

void HybridPool::remove(HybridMailbox* box) {
  std::lock_guard lead(lead_mu_);
  if (visits_[visit_id_ & 1].box == box) wait_current();
  std::lock_guard lock(boxes_mu_);
  boxes_.erase(std::remove_if(boxes_.begin(), boxes_.end(), [&](const Box& b) { return b.box == box; }),
               boxes_.end());
  next_box_ = 0;
}

void HybridPool::wake() {
  awake_until_.store(now_ns() + int64_t(kAwakeMs) * 1000000);
  if (sleeping_.load()) {
    std::lock_guard lock(sleep_mu_);
    sleep_cv_.notify_all();
  }
}

void HybridPool::quiesce() {
  paused_.store(true);
  std::lock_guard lead(lead_mu_);
  wait_current();
  std::lock_guard lock(boxes_mu_);
  for (Box& b : boxes_) {
    const uint32_t bell = b.box->doorbell;
    if (bell == b.seen) continue;
    b.seen = bell;
    b.box->ticket = bell | kHybridRefused;
  }
}

void HybridPool::resume() { paused_.store(false); }

bool HybridPool::current_done() const {
  return visit_id_ == 0 || visits_[visit_id_ & 1].answered.load(std::memory_order_acquire);
}

void HybridPool::wait_current() {
  while (!current_done()) relax();
}

bool HybridPool::take_chunk() {
  uint64_t c = cursor_.load(std::memory_order_acquire);
  for (;;) {
    Visit& v = visits_[(c >> 32) & 1];
    const int next = int(uint32_t(c));
    if (next >= v.chunks.load(std::memory_order_acquire)) return false;
    if (!cursor_.compare_exchange_weak(c, c + 1, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
    run_chunk(v, next);
    // The last chunk's worker answers, after every chunk's outputs (acq_rel on done orders them before), and only then
    // marks the visit answered: until then the visit, and so its slot, stays the current one.
    if (v.done.fetch_add(1, std::memory_order_acq_rel) + 1 == v.chunks.load(std::memory_order_relaxed)) {
      std::atomic_thread_fence(std::memory_order_seq_cst);
      v.box->ticket = v.failed.load(std::memory_order_relaxed) ? (v.gen | kHybridRefused) : v.gen;
      v.answered.store(true, std::memory_order_release);
    }
    return true;
  }
}

void HybridPool::run_chunk(Visit& v, int chunk) {
  const int j = chunk / v.per_job, c0 = (chunk % v.per_job) * v.columns, c1 = std::min(v.N, c0 + v.columns);
  const HybridJob& hj = v.job[j];
  CpuGateUpJob job;
  job.dtype = v.dtype;
  job.K = v.K;
  job.payload = reinterpret_cast<const uint8_t*>(uintptr_t(hj.payload));
  job.scales = reinterpret_cast<const uint16_t*>(uintptr_t(hj.scales));
  job.gain = hj.gain;
  job.x = v.box->x();
  job.dx = v.box->dx();
  job.rows = hj.rows;
  job.x_rows = hj.x_rows;
  job.out_rows = hj.out_rows;
  job.out = v.box->out();
  job.ld_out = v.box->ld_out;
  try {
    cpu_gate_up(job, c0, c1, isa_);
  } catch (...) {
    v.failed.store(true, std::memory_order_relaxed);
  }
}

bool HybridPool::lead() {
  if (paused_.load()) return false;
  std::unique_lock lead(lead_mu_, std::try_to_lock);
  if (!lead || paused_.load() || !current_done()) return false;
  std::lock_guard lock(boxes_mu_);
  for (size_t i = 0; i < boxes_.size(); ++i) {
    Box& b = boxes_[(next_box_ + i) % boxes_.size()];
    const uint32_t bell = b.box->doorbell;
    if (bell == b.seen) continue;
    next_box_ = (next_box_ + i + 1) % boxes_.size();
    b.seen = bell;
    // Awake until kAwakeMs past the last visit, not only the round's launch: a round longer than that (a narrow link's,
    // 130 ms at width 3) would otherwise find the workers asleep for its last visits.
    awake_until_.store(now_ns() + int64_t(kAwakeMs) * 1000000);
    std::atomic_thread_fence(std::memory_order_acquire);  // the visit's contents after its doorbell
    if (!start(b, bell)) b.box->ticket = bell | kHybridRefused;
    return true;
  }
  return false;
}

// A visit's jobs, checked before any worker reads a page: a block type the CPU computes, shapes within the mailbox's,
// rows and outputs within its arrays, and every byte of the experts' rows in pages marked readable.
bool HybridPool::start(Box& b, uint32_t bell) {
  HybridMailbox& m = *b.box;
  const int dtype = m.dtype, K = m.K, N = m.N, jobs = m.jobs;
  if (!cpu_gate_up_type(dtype) || K <= 0 || K % 256 || uint32_t(K) > m.K_max || N <= 0 || uint32_t(N) > m.N_max ||
      uint32_t(N) > m.ld_out || jobs <= 0 || jobs > kHybridMaxJobs)
    return false;
  Visit& v = visits_[(visit_id_ + 1) & 1];
  const size_t blocks = size_t(K) / 256, stride = size_t(cpu_gate_up_stride(dtype));
  for (int j = 0; j < jobs; ++j) {
    v.job[j] = m.job[j];
    const HybridJob& job = v.job[j];
    if (job.rows <= 0 || job.rows > kHybridMaxRows) return false;
    for (int r = 0; r < job.rows; ++r)
      if (uint32_t(job.x_rows[r]) >= m.rows || uint32_t(job.out_rows[r]) >= uint32_t(kHybridMaxPairs)) return false;
    if (!readable(reinterpret_cast<const void*>(uintptr_t(job.payload)), size_t(N) * blocks * stride) ||
        !readable(reinterpret_cast<const void*>(uintptr_t(job.scales)), size_t(N) * blocks * sizeof(uint16_t)))
      return false;
  }
  v.box = b.box;
  v.gen = bell;
  v.dtype = dtype;
  v.K = K;
  v.N = N;
  v.jobs = jobs;
  // About three chunks a worker, of whole 32-column runs.
  const int target = std::max(1, int(workers_.size()) * 3);
  const int columns = std::clamp(((N * jobs + target - 1) / target + 31) / 32 * 32, 32, N);
  v.columns = columns;
  v.per_job = (N + columns - 1) / columns;
  v.failed.store(false, std::memory_order_relaxed);
  v.answered.store(false, std::memory_order_relaxed);
  v.done.store(0, std::memory_order_relaxed);
  v.chunks.store(jobs * v.per_job, std::memory_order_release);
  ++visit_id_;
  cursor_.store(visit_id_ << 32, std::memory_order_release);
  return true;
}

double HybridPool::time_visit(HybridMailbox* box, int repeat) {
  add(box);
  double total = 0;
  bool refused = false;
  for (int i = 0; i < repeat && !refused; ++i) {
    wake();
    const uint32_t bell = hybrid_next_gen(box->doorbell);
    const auto t0 = std::chrono::steady_clock::now();
    box->doorbell = bell;
    while ((box->ticket & ~kHybridRefused) != bell) relax();
    total += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    refused = (box->ticket & kHybridRefused) != 0;
  }
  remove(box);
  return refused ? -1 : total / std::max(1, repeat);
}

}  // namespace flyx::cuda
