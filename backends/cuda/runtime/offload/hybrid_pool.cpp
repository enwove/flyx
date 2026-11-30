// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/hybrid_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iterator>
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
  round_sample_ns_.store(last && now - last < int64_t(kRoundMaxMs) * 1000000 ? now - last : 0,
                         std::memory_order_relaxed);
  launches_.fetch_add(1, std::memory_order_release);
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
    if (!v.down_dtype) {
      run_chunk(v, next);
      // The last chunk's worker answers, after every chunk's outputs (acq_rel on done orders them before), and only then
      // marks the visit answered: until then the visit, and so its slot, stays the current one.
      if (v.done.fetch_add(1, std::memory_order_acq_rel) + 1 == v.gu_chunks) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        v.box->ticket = v.failed.load(std::memory_order_relaxed) ? (v.gen | kHybridRefused) : v.gen;
        v.answered.store(true, std::memory_order_release);
      }
      return true;
    }
    if (next < v.gu_chunks) {
      run_chunk(v, next);
      const int j = next / v.per_job;
      if (v.job_done[j].fetch_add(1, std::memory_order_acq_rel) + 1 == v.per_job) {
        if (!v.failed.load(std::memory_order_relaxed)) {
          const HybridJob& hj = v.job[j];
          const int units = v.I / 32;
          for (int r = 0; r < hj.rows; ++r) {
            const size_t q = size_t(hj.out_rows[r]);
            cpu_situ_exact_stage_q8(v.gu_scratch.data() + q * v.N, v.I, v.situ_beta, v.situ_linear_beta,
                                    v.act_q8.data() + q * v.I, v.act_dx.data() + q * units);
          }
        }
        if (v.jobs_ready.fetch_add(1, std::memory_order_acq_rel) + 1 == v.jobs) {
          if (v.failed.load(std::memory_order_relaxed)) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            v.box->ticket = v.gen | kHybridRefused;
            v.answered.store(true, std::memory_order_release);
          } else {
            v.chunks.store(v.gu_chunks + v.down_chunks, std::memory_order_release);
            bool wake = false;
            {
              std::lock_guard lock(visit_mu_);
              ++visits_started_;
              wake = helpers_waiting_.load(std::memory_order_relaxed) > 0;
            }
            if (wake) visit_cv_.notify_all();
          }
        }
      }
    } else {
      run_down_chunk(v, next - v.gu_chunks);
      if (v.done.fetch_add(1, std::memory_order_acq_rel) + 1 == v.down_chunks) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        v.box->ticket = v.failed.load(std::memory_order_relaxed) ? (v.gen | kHybridRefused) : v.gen;
        v.answered.store(true, std::memory_order_release);
      }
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
  if (cpu_gate_up_f32(v.dtype)) job.xf = reinterpret_cast<const float*>(v.box->x());
  job.rows = hj.rows;
  job.x_rows = hj.x_rows;
  job.out_rows = hj.out_rows;
  job.out = v.down_dtype ? v.gu_scratch.data() : v.box->out();
  job.ld_out = v.down_dtype ? size_t(v.N) : size_t(v.box->ld_out);
  try {
    cpu_gate_up(job, c0, c1, isa_);
  } catch (...) {
    v.failed.store(true, std::memory_order_relaxed);
  }
}

void HybridPool::run_down_chunk(Visit& v, int chunk) {
  const int j = chunk / v.down_per_job, c0 = (chunk % v.down_per_job) * v.down_columns,
            c1 = std::min(v.down_N, c0 + v.down_columns);
  const HybridJob& hj = v.job[j];
  CpuGateUpJob job;
  job.dtype = v.down_dtype;
  job.K = v.I;
  job.payload = reinterpret_cast<const uint8_t*>(uintptr_t(hj.down_payload));
  job.scales = reinterpret_cast<const void*>(uintptr_t(hj.down_scales));
  job.gain = hj.down_gain;
  job.x = v.act_q8.data();
  job.dx = v.act_dx.data();
  job.rows = hj.rows;
  job.x_rows = hj.out_rows;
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
  // A launch: the round before it for the cap's trials, and the shares of the round starting (HybridTuner::round).
  // A launch missed (two since the last look) gives no length.
  if (share_) {
    const uint64_t launches = launches_.load(std::memory_order_acquire);
    if (launches != launches_seen_) {
      const int64_t ns = launches == launches_seen_ + 1 ? round_sample_ns_.load(std::memory_order_relaxed) : 0;
      launches_seen_ = launches;
      if (tuner_.round(ns))
        for (int slot = 0; slot < kHybridSlots; ++slot) share_[slot] = uint8_t(tuner_.share(slot));
      std::lock_guard lock(stats_mu_);
      stats_ = tuner_.stats();
    }
  }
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
    for (auto [slot, raised] : tuner_.probe(now_ns())) set_share(slot, tuner_.share(slot));
  }
  return false;
}

void HybridPool::tune(volatile uint8_t* share, int start) {
  std::lock_guard lead(lead_mu_);
  share_ = share;
  tuner_ = HybridTuner(start);
  launches_seen_ = launches_.load();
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
  // A share above the cap takes the cap: a slow or late answer lowers the share it came at.
  if (waited_ns == kHybridWaitedLate) {  // late or refused: the CPU's share cost the round its wait
    share = std::min(share, cap());
    share -= std::max(kStep, share / 4);
    t.early = 0;
    t.probe_ms = std::min<int64_t>(t.probe_ms * 2, kProbeMaxMs);
    ++stats_.late;
  } else if (waited_ns > kSlowNs) {  // the GPU waited for the CPU: a smaller part
    share = std::min(share, cap()) - kStep;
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
  t.share = share;
  *out = this->share(slot);
  stats_.low = std::min(stats_.low, share);
  stats_.high = std::max(stats_.high, share);
  return true;
}

bool HybridTuner::round(int64_t ns) {
  const int before = cap();
  // A length of three times the recent ones or more spans something else (a prompt pass, an idle gap): not used.
  const bool usable = ns > 0 && (!round_ewma_ns_ || ns < 3 * round_ewma_ns_);
  if (usable) round_ewma_ns_ = round_ewma_ns_ ? (3 * round_ewma_ns_ + ns) / 4 : ns;
  if (trial_.on) {
    (candidate_round(trial_.round) ? trial_.at_candidate_ns : trial_.at_cap_ns) = usable ? ns : -1;
    if (trial_.round & 1) {  // a pair's second round ended
      if (trial_.at_candidate_ns > 0 && trial_.at_cap_ns > 0) {
        const double d = double(trial_.at_candidate_ns - trial_.at_cap_ns) / double(trial_.at_cap_ns);
        trial_.sum += d;
        trial_.sum2 += d * d;
        ++trial_.pairs;
      }
      trial_.at_candidate_ns = trial_.at_cap_ns = 0;
    }
    ++trial_.round;
    if (trial_.pairs >= kTrialPairs || trial_.round >= 4 * kTrialPairs) decide();
  } else if (--wait_ <= 0) {
    start_trial();
  }
  return cap() != before;
}

void HybridTuner::start_trial() {
  wait_ = gap_;
  int top = 0;  // the highest share any slot takes
  for (const Tune& t : tune_)
    if (t.used) top = std::max(top, std::min(t.share, cap_));
  if (top == 0) return;  // nothing handed: nothing to compare
  int candidate;
  if (dir_ > 0 && cap_ < 255 && std::any_of(std::begin(tune_), std::end(tune_),
                                            [&](const Tune& t) { return t.used && t.share > cap_; })) {
    candidate = std::min(255, cap_ + step_);  // shares press against the cap: try it higher
  } else {
    dir_ = -1;
    candidate = std::max(0, top - step_);
  }
  trial_ = Trial{};
  trial_.on = true;
  trial_.candidate = candidate;
  ++stats_.trials;
}

void HybridTuner::decide() {
  trial_.on = false;
  const int n = trial_.pairs;
  bool move = false, leaning = false;
  if (n >= kTrialPairs / 2) {
    const double mean = trial_.sum / n, var = std::max(0.0, (trial_.sum2 - n * mean * mean) / (n - 1));
    const double se = std::sqrt(var / n);
    move = mean < -kMovePermille / 1000.0 && (se == 0 || mean / se < -kMoveT);
    leaning = mean < 0;
  }
  if (move) {  // the candidate's rounds were shorter: take it, and look on that way at once, a larger step
    cap_ = trial_.candidate;
    ++stats_.moves;
    stats_.cap = cap_;
    stats_.cap_low = std::min(stats_.cap_low, cap_);
    step_ = std::min(2 * step_, kCapStepMax);
    gap_ = kTrialGapMin;
    wait_ = 1;
  } else if (leaning) {
    // Shorter but not surely: a step that binds a few slots may show too little, so try twice as far that way soon
    // (down to off).
    step_ = std::min(2 * step_, 255);
    wait_ = kTrialGapMin;
  } else {  // longer: the other way, later, from the smallest step
    dir_ = -dir_;
    step_ = kCapStep;
    gap_ = std::min<int64_t>(gap_ * 2, kTrialGapMax);
    wait_ = gap_;
  }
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
  const int down_dtype = m.down_dtype, down_N = m.down_N, I = m.I;
  const int k_align = (dtype == FLYX_DT_GGML_NVFP4 || dtype == FLYX_DT_GGML_Q8_0) ? 32 : 256;
  if (!cpu_gate_up_type(dtype) || K <= 0 || K % k_align || uint32_t(K) > m.K_max || N <= 0 || jobs <= 0 ||
      jobs > kHybridMaxJobs)
    return false;
  if (!down_dtype) {
    if (uint32_t(N) > m.N_max || uint32_t(N) > m.ld_out) return false;
  } else {
    if ((down_dtype != FLYX_DT_GGML_NVFP4 && down_dtype != FLYX_DT_GGML_Q8_0) || cpu_gate_up_f32(dtype) || I <= 0 ||
        2 * I != N || I % 32 != 0 || down_N <= 0 || uint32_t(down_N) > m.N_max || uint32_t(down_N) > m.ld_out)
      return false;
  }
  Visit& v = visits_[(visit_id_ + 1) & 1];
  const size_t gu_p_bytes = size_t(N) * size_t(K) * size_t(cpu_gate_up_stride(dtype)) / 256,
               gu_s_bytes = size_t(N) * size_t(K) * size_t(cpu_gate_up_scale_bytes(dtype)) / 256;
  const size_t down_p_bytes =
                   down_dtype ? size_t(down_N) * size_t(I) * size_t(cpu_gate_up_stride(down_dtype)) / 256 : 0,
               down_s_bytes =
                   down_dtype ? size_t(down_N) * size_t(I) * size_t(cpu_gate_up_scale_bytes(down_dtype)) / 256 : 0;
  for (int j = 0; j < jobs; ++j) {
    v.job[j] = m.job[j];
    const HybridJob& job = v.job[j];
    if (job.rows <= 0 || job.rows > kHybridMaxRows) return false;
    for (int r = 0; r < job.rows; ++r)
      if (uint32_t(job.x_rows[r]) >= m.rows || uint32_t(job.out_rows[r]) >= uint32_t(kHybridMaxPairs)) return false;
    if (!readable(reinterpret_cast<const void*>(uintptr_t(job.payload)), gu_p_bytes) ||
        !readable(reinterpret_cast<const void*>(uintptr_t(job.scales)), gu_s_bytes))
      return false;
    if (down_dtype && (!readable(reinterpret_cast<const void*>(uintptr_t(job.down_payload)), down_p_bytes) ||
                       !readable(reinterpret_cast<const void*>(uintptr_t(job.down_scales)), down_s_bytes)))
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
  v.gu_chunks = jobs * v.per_job;
  v.down_dtype = down_dtype;
  v.down_N = down_N;
  v.I = I;
  v.situ_beta = m.situ_beta;
  v.situ_linear_beta = m.situ_linear_beta;
  if (down_dtype) {
    const int dcols = std::clamp(((down_N * jobs + target - 1) / target + 31) / 32 * 32, 32, down_N);
    v.down_columns = dcols;
    v.down_per_job = (down_N + dcols - 1) / dcols;
    v.down_chunks = jobs * v.down_per_job;
    const size_t gu_need = size_t(kHybridMaxPairs) * size_t(N);
    const size_t act_need = size_t(kHybridMaxPairs) * size_t(I);
    const size_t dx_need = size_t(kHybridMaxPairs) * size_t(I / 32);
    if (v.gu_scratch.size() < gu_need) v.gu_scratch.resize(gu_need);
    if (v.act_q8.size() < act_need) v.act_q8.resize(act_need);
    if (v.act_dx.size() < dx_need) v.act_dx.resize(dx_need);
    for (int j = 0; j < jobs; ++j) v.job_done[j].store(0, std::memory_order_relaxed);
    v.jobs_ready.store(0, std::memory_order_relaxed);
  } else {
    v.down_columns = 0;
    v.down_per_job = 0;
    v.down_chunks = 0;
  }
  v.failed.store(false, std::memory_order_relaxed);
  v.answered.store(false, std::memory_order_relaxed);
  v.done.store(0, std::memory_order_relaxed);
  v.chunks.store(v.gu_chunks, std::memory_order_release);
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
