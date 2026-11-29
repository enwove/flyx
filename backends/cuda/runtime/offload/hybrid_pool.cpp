// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/hybrid_pool.h"

#include <algorithm>
#include <chrono>
#include <thread>

#include "backends/cuda/runtime/offload/cpu_budget.h"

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
}  // namespace

HybridPool::HybridPool(int threads, CpuIsa isa) : isa_(isa) {
  const int n = threads > 0 ? std::min(threads, 64) : pool_threads(cpu_budget(), kDefaultMaxThreads);
  for (int i = 0; i < n; ++i) workers_.emplace_back([this, i] {
    uint64_t seen = 0;  // a helper's: the last visit it woke for
    while (!stop_.load(std::memory_order_relaxed)) {
      if (take_chunk()) continue;
      if (i == 0) {
        // One worker, the lead, watches the doorbells (the GPU writes them into host memory: nothing wakes a
        // sleeper) and starts the visits, so the boxes' lock is not contended.
        if (lead()) continue;
        if (now_ns() < awake_until_.load()) {
          relax();
          continue;
        }
        std::unique_lock lock(sleep_mu_);
        ++sleeping_;
        sleep_cv_.wait_for(lock, std::chrono::milliseconds(200),
                           [&] { return stop_.load() || now_ns() < awake_until_.load(); });
        --sleeping_;
        continue;
      }
      // The helpers block between visits: the lead wakes them as it starts one (a visit's chunks outlast their
      // wake-up), so a decoding round keeps one core spinning, not the pool's.
      std::unique_lock lock(visit_mu_);
      ++helpers_waiting_;
      visit_cv_.wait_for(lock, std::chrono::milliseconds(200),
                         [&] { return stop_.load() || visits_started_ != seen; });
      --helpers_waiting_;
      seen = visits_started_;
    }
  });
}

HybridPool::~HybridPool() {
  stop_ = true;
  {
    std::lock_guard lock(sleep_mu_);
  }
  sleep_cv_.notify_all();
  {
    std::lock_guard lock(visit_mu_);
  }
  visit_cv_.notify_all();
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

void HybridPool::awake_at_least(int64_t until) {
  int64_t was = awake_until_.load();
  while (was < until && !awake_until_.compare_exchange_weak(was, until)) {
  }
}

void HybridPool::wake() {
  // Rounds launch back to back while a sequence decodes, so the time between launches is a round's.  The workers
  // watch for twice the rounds' recent length past this launch: a narrow link's rounds outlast kAwakeMs (PCIe 3.0 x4:
  // 104 ms plain, over 200 ms at width 3), and a visit late in one found the lead asleep, the GPU waiting its whole
  // wait_us and then computing the pairs itself (29% of hand-offs late there at a 25% share, 3% at 50%).
  const int64_t now = now_ns(), last = last_wake_ns_.exchange(now);
  int64_t round = round_ns_.load(std::memory_order_relaxed);
  if (last && now - last < int64_t(kRoundMaxMs) * 1000000) {
    round = round ? (3 * round + (now - last)) / 4 : now - last;
    round_ns_.store(round, std::memory_order_relaxed);
  }
  awake_at_least(now + std::max<int64_t>(int64_t(kAwakeMs) * 1000000, 2 * round));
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
    // Awake until kAwakeMs past the last visit too, never shortening the launch's window (wake).
    awake_at_least(now_ns() + int64_t(kAwakeMs) * 1000000);
    std::atomic_thread_fence(std::memory_order_acquire);  // the visit's contents after its doorbell
    // The box's last visit's wait, which the GPU recorded before it rang this one.
    if (share_ && b.gen && b.box->waited_gen == b.gen) {
      if (int share = 0; tuner_.measured(b.slot, b.box->waited_ns, now_ns(), &share)) share_[b.slot] = uint8_t(share);
      std::lock_guard lock(stats_mu_);
      stats_ = tuner_.stats();
    }
    if (!start(b, bell)) b.box->ticket = bell | kHybridRefused;
    b.gen = bell;
    b.slot = b.box->slot;
    return true;
  }
  if (share_ && now_ns() >= next_probe_ns_) {
    next_probe_ns_ = now_ns() + 1000000;  // a look a millisecond
    for (auto [slot, share] : tuner_.probe(now_ns())) set_share(slot, share);
  }
  return false;
}

void HybridPool::tune(volatile uint8_t* share, int start) {
  std::lock_guard lead(lead_mu_);
  share_ = share;
  tuner_ = HybridTuner(start);
  if (share_)
    for (int i = 0; i < kHybridSlots; ++i) share_[i] = uint8_t(std::clamp(start, 0, 255));
}

HybridTuner::Stats HybridPool::tune_stats() const {
  std::lock_guard lock(stats_mu_);
  return stats_;
}

void HybridPool::set_share(int slot, int share) {
  share_[slot] = uint8_t(share);
  std::lock_guard lock(stats_mu_);
  stats_ = tuner_.stats();
}

HybridTuner::HybridTuner(int start) {
  for (Tune& t : tune_) t.share = std::clamp(start, 0, 255);
}

bool HybridTuner::measured(int slot, uint32_t waited_ns, int64_t now, int* out) {
  if (slot < 0 || slot >= kHybridSlots) return false;
  Tune& t = tune_[slot];
  t.used = true;
  t.last_ns = now;
  int share = t.share;
  ++stats_.visits;
  if (waited_ns == kHybridWaitedLate) {  // late or refused: the CPU's share cost the round its wait
    share -= std::max(kStep, share / 4);
    t.early = 0;
    t.probe_ms = std::min<int64_t>(t.probe_ms * 2, kProbeMaxMs);
    ++stats_.late;
  } else if (waited_ns > kSlowNs) {  // the GPU waited for the CPU: a smaller part
    share -= kStep;
    t.early = 0;
    ++stats_.slow;
  } else if (++t.early >= kEarlyVisits) {  // the CPU's part ended before the GPU's, again and again: a larger one
    share += kStep;
    t.early = 0;
    t.probe_ms = kProbeMinMs;
  }
  share = std::clamp(share, 0, 255);
  if (share == t.share) return false;
  (share > t.share ? stats_.raised : stats_.lowered) += 1;
  t.share = *out = share;
  stats_.low = std::min(stats_.low, share);
  stats_.high = std::max(stats_.high, share);
  return true;
}

std::vector<std::pair<int, int>> HybridTuner::probe(int64_t now) {
  std::vector<std::pair<int, int>> raised;
  for (int slot = 0; slot < kHybridSlots; ++slot) {
    Tune& t = tune_[slot];
    if (!t.used || t.share >= 255 || now - t.last_ns < t.probe_ms * 1000000) continue;
    // No answer measured for a while: perhaps its share now hands none.  Try a larger one.
    t.last_ns = now;
    t.share = std::min(255, t.share + kStep);
    raised.emplace_back(slot, t.share);
    ++stats_.probes;
    stats_.high = std::max(stats_.high, t.share);
  }
  return raised;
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
  {
    std::lock_guard lock(visit_mu_);
    ++visits_started_;
  }
  if (helpers_waiting_.load(std::memory_order_relaxed)) visit_cv_.notify_all();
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
