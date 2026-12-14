// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/hybrid_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iterator>
#include <new>
#include <system_error>
#include <thread>

#include "backends/cuda/runtime/offload/cold_pool.h"
#include "ops/activation/ref.h"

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
  for (auto& s : slot_shares_) s.store(-1, std::memory_order_relaxed);
  slot_pinned_.fill(false);
  const int n =
      threads > 0 ? std::min(threads, 64) : std::clamp(cpu_pool_threads(nullptr) - 1, 1, kDefaultMaxThreads);
  worker_scratch_.resize(size_t(n));
  workers_.reserve(size_t(n));
  try {
    for (int i = 0; i < n; ++i) {
      if (i == fail_worker_for_test.load(std::memory_order_relaxed))
        throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again), "a hybrid worker");
      workers_.emplace_back([this, i] { work(i); });
    }
  } catch (...) {
    stop_workers();  // else the started threads' destructors, still joinable, would terminate the process
    throw;
  }
}

void HybridPool::work(int index) {
  uint64_t seen = 0;  // a helper's: the last visit it woke for
  while (!stop_.load(std::memory_order_relaxed)) {
    if (take_chunk(index)) continue;
    if (index == 0) {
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
    // Keep helpers spinning on cursor_ while a decode round is active (within awake_until_) so the 48 sub-100us
    // layer visits do not pay 96 OS scheduler condition_variable wakes per round (~3-5 ms on Windows). Once idle past
    // awake_until_ (50 ms), helpers block on visit_cv_ with zero CPU burn.
    if (now_ns() < awake_until_.load(std::memory_order_relaxed)) {
      relax();
      continue;
    }
    std::unique_lock lock(visit_mu_);
    helpers_waiting_.fetch_add(1, std::memory_order_seq_cst);
    visit_cv_.wait_for(lock, std::chrono::milliseconds(200), [&] {
      return stop_.load(std::memory_order_relaxed) || visits_started_ != seen ||
             now_ns() < awake_until_.load(std::memory_order_acquire);
    });
    helpers_waiting_.fetch_sub(1, std::memory_order_relaxed);
    seen = visits_started_;
  }
}

HybridPool::~HybridPool() { stop_workers(); }

void HybridPool::stop_workers() noexcept {
  stop_ = true;
  {
    std::lock_guard lock(sleep_mu_);
  }
  sleep_cv_.notify_all();
  {
    std::lock_guard lock(visit_mu_);
  }
  visit_cv_.notify_all();
  for (auto& t : workers_)
    if (t.joinable()) t.join();
}

bool HybridPool::reserve_scratch(const HybridScratchShape& s) noexcept {
  if (s.max_K < 0 || (s.max_K > 0 && (s.max_K & 31)) || s.max_down_I < 0 || (s.max_down_I > 0 && (s.max_down_I & 31)) ||
      s.worker_K < 0)
    return false;
  const size_t in_f32_need = s.max_K > 0 && s.need_f32 ? size_t(kHybridMaxRows) * size_t(s.max_K) : 0;
  const size_t in_q8_need = s.max_K > 0 && s.need_q8 ? size_t(kHybridMaxRows) * size_t(s.max_K / 32) : 0;
  const size_t gu_need = s.max_down_I > 0 ? size_t(kHybridMaxPairs) * size_t(2) * size_t(s.max_down_I) : 0;
  const size_t act_need = s.max_down_I > 0 ? size_t(kHybridMaxPairs) * size_t(s.max_down_I) : 0;
  const size_t q8_need = s.max_down_I > 0 ? size_t(kHybridMaxPairs) * size_t(s.max_down_I / 32) : 0;
  const size_t worker_need = s.worker_K > 0 ? cold_split_scratch_bytes(s.worker_K) : 0;
  std::lock_guard lock(lead_mu_);
  wait_current();
  try {
    if (fail_scratch_for_test.load(std::memory_order_relaxed)) throw std::bad_alloc();
    for (auto& v : visits_) {
      if (v.in_float.size() < in_f32_need) v.in_float.resize(in_f32_need);
      if (v.in_q8.size() < in_q8_need) v.in_q8.resize(in_q8_need);
      if (v.gu_scratch.size() < gu_need) v.gu_scratch.resize(gu_need);
      if (v.act_float.size() < act_need) v.act_float.resize(act_need);
      if (v.act_q8.size() < q8_need) v.act_q8.resize(q8_need);
    }
    if (worker_need > 0) {
      for (auto& ws : worker_scratch_)
        if (ws.size() < worker_need) ws.resize(worker_need);
    }
  } catch (const std::bad_alloc&) {
    if (s.max_down_I > 0) {
      for (auto& v : visits_) {
        v.gu_scratch.clear();
        v.gu_scratch.shrink_to_fit();
        v.act_float.clear();
        v.act_float.shrink_to_fit();
        v.act_q8.clear();
        v.act_q8.shrink_to_fit();
      }
    }
    return false;
  }
  return true;
}

bool HybridPool::reserve_whole(int max_I) noexcept {
  if (max_I <= 0 || (max_I & 31)) return false;
  HybridScratchShape s;
  s.max_down_I = max_I;
  return reserve_scratch(s);
}

size_t HybridPool::scratch_bytes() const {
  size_t total = 0;
  for (const auto& v : visits_) {
    total += v.gu_scratch.size() * sizeof(float) + v.act_float.size() * sizeof(float) +
             v.act_q8.size() * sizeof(ColdQ8) + v.in_float.size() * sizeof(float) + v.in_q8.size() * sizeof(ColdQ8);
  }
  for (const auto& ws : worker_scratch_) total += ws.size();
  return total;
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

void HybridPool::clear_planes() {
  std::lock_guard lock(planes_mu_);
  planes_.clear();
}

void HybridPool::register_readable_slab(const uint8_t* base, size_t bytes) {
  if (!base || bytes == 0) return;
  constexpr size_t kPage = 4096;
  const size_t pages = (bytes + kPage - 1) / kPage;
  std::lock_guard lock(planes_mu_);
  planes_.push_back({base, pages, kPage, std::vector<uint8_t>(pages, 1)});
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

void HybridPool::wake(bool hands_off) {
  if (paused_.load(std::memory_order_acquire)) hands_off = false;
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
  if (hands_off) awake_at_least(now + std::max<int64_t>(int64_t(kAwakeMs) * 1000000, 2 * round));
  round_sample_ns_.store(last && now - last < int64_t(kRoundMaxMs) * 1000000 ? now - last : 0,
                         std::memory_order_relaxed);
  launches_.fetch_add(1, std::memory_order_release);
  if (hands_off && sleeping_.load(std::memory_order_seq_cst)) {
    std::lock_guard lock(sleep_mu_);
    sleep_cv_.notify_all();
  }
  if (hands_off && helpers_waiting_.load(std::memory_order_seq_cst) > 0) {
    std::lock_guard lock(visit_mu_);
    visit_cv_.notify_all();
  }
}

void HybridPool::quiesce() {
  paused_.store(true, std::memory_order_release);
  std::lock_guard lead(lead_mu_);
  wait_current();
  awake_until_.store(0, std::memory_order_release);
  std::lock_guard lock(boxes_mu_);
  for (Box& b : boxes_) {
    const uint32_t bell = b.box->doorbell;
    if (bell == b.seen) continue;
    b.seen = bell;
    b.box->ticket = bell | kHybridRefused;
  }
}

void HybridPool::resume() { paused_.store(false, std::memory_order_release); }

bool HybridPool::current_done() const {
  return visit_id_ == 0 || visits_[visit_id_ & 1].answered.load(std::memory_order_acquire);
}

void HybridPool::wait_current() {
  while (!current_done()) relax();
}

bool HybridPool::take_chunk(int worker_index) {
  uint64_t c = cursor_.load(std::memory_order_acquire);
  for (;;) {
    Visit& v = visits_[(c >> 32) & 1];
    const int next = int(uint32_t(c));
    if (next >= v.chunks.load(std::memory_order_acquire)) return false;
    if (!cursor_.compare_exchange_weak(c, c + 1, std::memory_order_acq_rel, std::memory_order_acquire)) continue;
    if (!v.down_dtype) {
      // The chunk count is read before this worker's chunk counts as done: from then on the others can finish the visit
      // and the lead start the next two, the second in this slot (start() writes its count), and a worker preempted
      // after its increment would compare it with that visit's count and answer it early.
      const int gu_chunks = v.gu_chunks;
      run_chunk(v, next, worker_index);
      // The last chunk's worker answers, after every chunk's outputs (acq_rel on done orders them before), and only then
      // marks the visit answered: until then the visit, and so its slot, stays the current one.
      if (v.done.fetch_add(1, std::memory_order_acq_rel) + 1 == gu_chunks) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        v.box->ticket = v.failed.load(std::memory_order_relaxed) ? (v.gen | kHybridRefused) : v.gen;
        v.answered.store(true, std::memory_order_release);
      }
      return true;
    }
    const int gu_chunks = v.gu_chunks;
    if (next < gu_chunks) {
      const int per_job = v.per_job;
      const int jobs = v.jobs;
      const int j = next / per_job;
      run_chunk(v, next, worker_index);
      if (v.job_done[j].fetch_add(1, std::memory_order_acq_rel) + 1 == per_job) {
        if (!v.failed.load(std::memory_order_relaxed)) {
          // Exact IEEE-754 float32 SiTU (matching GPU moe_situ) or SwiGLU, then full float32-scaled 8-bit
          // quantization (prepare_cold_q8, matching GPU k_moe_stage_q8) where down takes integer SIMD.
          const HybridJob& hj = v.job[j];
          for (int r = 0; r < hj.rows; ++r) {
            const size_t q = size_t(hj.out_rows[r]);
            const float* gu = v.gu_scratch.data() + q * v.N;
            float* act = v.act_float.data() + q * size_t(v.I);
            cold_situ_exact(gu, gu + v.I, v.I, v.situ_beta, v.situ_linear_beta, act);
            if (v.down_dtype != FLYX_DT_GGML_Q4_K)
              prepare_cold_q8(act, v.act_q8.data() + q * size_t(v.I / 32), v.I, isa_);
          }
        }
        if (v.jobs_ready.fetch_add(1, std::memory_order_acq_rel) + 1 == jobs) {
          if (v.failed.load(std::memory_order_relaxed)) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            v.box->ticket = v.gen | kHybridRefused;
            v.answered.store(true, std::memory_order_release);
          } else {
            v.chunks.store(gu_chunks + v.down_chunks, std::memory_order_release);
            if (helpers_waiting_.load(std::memory_order_seq_cst) > 0) {
              std::lock_guard lock(visit_mu_);
              ++visits_started_;
              visit_cv_.notify_all();
            }
          }
        }
      }
    } else {
      const int down_chunks = v.down_chunks;
      run_down_chunk(v, next - gu_chunks, worker_index);
      if (v.done.fetch_add(1, std::memory_order_acq_rel) + 1 == down_chunks) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        v.box->ticket = v.failed.load(std::memory_order_relaxed) ? (v.gen | kHybridRefused) : v.gen;
        v.answered.store(true, std::memory_order_release);
      }
    }
    return true;
  }
}

void HybridPool::run_chunk(Visit& v, int chunk, int worker_index) {
  const int j = chunk / v.per_job, local = chunk % v.per_job;
  const bool is_up = v.up_dtype != 0 && local >= v.half_per_job;
  const int half = v.up_dtype ? v.N / 2 : v.N;
  const int c0 = (is_up ? local - v.half_per_job : local) * v.columns, c1 = std::min(half, c0 + v.columns);
  const HybridJob& hj = v.job[j];
  const int dtype = is_up ? v.up_dtype : v.dtype;
  const uint8_t* payload = reinterpret_cast<const uint8_t*>(uintptr_t(is_up ? hj.up_payload : hj.payload));
  const uint8_t* scales = reinterpret_cast<const uint8_t*>(uintptr_t(is_up ? hj.up_scales : hj.scales));
  const float gain = is_up ? hj.up_gain : hj.gain;
  const size_t p_row = cold_row_payload_bytes(dtype, v.K), s_row = cold_row_scale_bytes(dtype, v.K);
  float* out = (v.down_dtype ? v.gu_scratch.data() : v.box->out()) + (is_up ? half : 0);
  const size_t ld_out = v.down_dtype ? size_t(v.N) : size_t(v.box->ld_out);
  const ColdQ8* q8_in[kHybridMaxRows]{};
  const float* f32_in[kHybridMaxRows]{};
  const int q8_units = v.K / 32;
  const bool use_f32 = cold_split_f32_input(dtype) || dtype == FLYX_DT_GGML_Q4_K;
  for (int r = 0; r < hj.rows; ++r) {
    if (!cold_split_f32_input(dtype)) q8_in[r] = v.in_q8.data() + size_t(hj.x_rows[r]) * size_t(q8_units);
    if (use_f32) f32_in[r] = v.in_float.data() + size_t(hj.x_rows[r]) * size_t(v.K);
  }
  try {
    bool ok = false;
    if (dtype == FLYX_DT_GGML_Q8_0 || dtype == FLYX_DT_GGML_NVFP4) {
      ok = cold_split_q8_project(dtype, payload, p_row, scales, s_row, c0, c1, v.K, q8_in, hj.out_rows, hj.rows, gain,
                                 out, ld_out, isa_);
    } else {
      std::vector<uint8_t>& row_tmp = worker_scratch_[size_t(worker_index)];
      const size_t need = cold_split_scratch_bytes(v.K);
      if (row_tmp.size() < need) {
        if (fail_scratch_for_test.load(std::memory_order_relaxed)) throw std::bad_alloc();
        row_tmp.resize(need);
      }
      ok = cold_split_project(dtype, payload, p_row, scales, s_row, c0, c1, v.K,
                                   use_f32 ? nullptr : q8_in, use_f32 ? f32_in : nullptr, hj.out_rows, hj.rows, gain,
                                   out, ld_out, row_tmp.data(), isa_);
    }
    if (!ok) v.failed.store(true, std::memory_order_relaxed);
  } catch (...) {
    v.failed.store(true, std::memory_order_relaxed);
  }
}

void HybridPool::run_down_chunk(Visit& v, int chunk, int worker_index) {
  const int j = chunk / v.down_per_job, c0 = (chunk % v.down_per_job) * v.down_columns,
            c1 = std::min(v.down_N, c0 + v.down_columns);
  const HybridJob& hj = v.job[j];
  const uint8_t* payload = reinterpret_cast<const uint8_t*>(uintptr_t(hj.down_payload));
  const uint8_t* scales = reinterpret_cast<const uint8_t*>(uintptr_t(hj.down_scales));
  const size_t p_row = cold_row_payload_bytes(v.down_dtype, v.I), s_row = cold_row_scale_bytes(v.down_dtype, v.I);
  float* out = v.box->out();
  const size_t ld_out = v.box->ld_out;
  const ColdQ8* q8_in[kHybridMaxRows]{};
  const float* f32_in[kHybridMaxRows]{};
  const int q8_units = v.I / 32;
  for (int r = 0; r < hj.rows; ++r) {
    const size_t q = size_t(hj.out_rows[r]);
    q8_in[r] = v.act_q8.data() + q * size_t(q8_units);
    f32_in[r] = v.act_float.data() + q * size_t(v.I);
  }
  try {
    bool ok = false;
    if (v.down_dtype == FLYX_DT_GGML_Q8_0 || v.down_dtype == FLYX_DT_GGML_NVFP4) {
      ok = cold_split_q8_project(v.down_dtype, payload, p_row, scales, s_row, c0, c1, v.I, q8_in, hj.out_rows, hj.rows,
                                 hj.down_gain, out, ld_out, isa_);
    } else {
      std::vector<uint8_t>& row_tmp = worker_scratch_[size_t(worker_index)];
      const size_t need = cold_split_scratch_bytes(v.I);
      if (row_tmp.size() < need) {
        if (fail_scratch_for_test.load(std::memory_order_relaxed)) throw std::bad_alloc();
        row_tmp.resize(need);
      }
      ok = cold_split_project(v.down_dtype, payload, p_row, scales, s_row, c0, c1, v.I,
                                   v.down_dtype == FLYX_DT_GGML_Q4_K ? nullptr : q8_in, f32_in, hj.out_rows, hj.rows,
                                   hj.down_gain, out, ld_out, row_tmp.data(), isa_);
    }
    if (!ok) v.failed.store(true, std::memory_order_relaxed);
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
  if (share_ && !wide_) {
    const uint64_t launches = launches_.load(std::memory_order_acquire);
    if (launches != launches_seen_) {
      const int64_t ns = launches == launches_seen_ + 1 ? round_sample_ns_.load(std::memory_order_relaxed) : 0;
      launches_seen_ = launches;
      if (tuner_.round(ns))  // the shares, and the mode where the controller chooses it (the round's graph key)
        for (int wide = 0; wide < 2; ++wide) publish_arm(wide);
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
      auto& tuner = controller(b.slot);
      // The visit's own mode's take; published where the arm hands visits in that mode now (else when it does).
      if (int share = 0; tuner.measured(b.slot, b.box->waited_ns, now_ns(), &share, b.whole) &&
                         (b.whole != 0) == tuner.whole_pair())
        share_[b.slot] = uint8_t(share);
      std::lock_guard lock(stats_mu_);
      (wide_ && (b.slot & 1) ? wide_stats_ : stats_) = tuner.stats();
    }
    if (!start(b, bell)) b.box->ticket = bell | kHybridRefused;
    b.gen = bell;
    b.slot = b.box->slot;
    b.whole = b.box->down_dtype != 0;
    return true;
  }
  if (wide_) {
    consume_observation(0);
    consume_observation(1);
  }
  if (share_ && now_ns() >= next_probe_ns_) {
    next_probe_ns_ = now_ns() + 1000000;  // a look a millisecond
    for (auto* t : {&tuner_, wide_.get()})
      if (t) for (auto [slot, raised] : t->probe(now_ns())) set_share(slot, t->share(slot));
  }
  return false;
}

void HybridPool::apply_slot_shares() {
  for (int s = 0; s < kHybridSlots; ++s) {
    const int16_t v = slot_shares_[size_t(s)].load(std::memory_order_relaxed);
    if (v >= 0) controller(s).seed_slot(s, int(v), slot_pinned_[size_t(s)]);
  }
}

void HybridPool::set_layer_share(int layer_index, uint8_t share, bool pin_ceiling) {
  if (layer_index < 0 || 2 * layer_index + 1 >= kHybridSlots) return;
  std::lock_guard lead(lead_mu_);
  for (int s : {2 * layer_index, 2 * layer_index + 1}) {
    slot_shares_[size_t(s)].store(int16_t(share), std::memory_order_release);
    slot_pinned_[size_t(s)] = pin_ceiling;
    controller(s).seed_slot(s, int(share), pin_ceiling);
    if (share_) set_share(s, controller(s).share(s));
  }
}

int HybridPool::layer_share(int layer_index, int rows) const {
  if (layer_index < 0 || 2 * layer_index + 1 >= kHybridSlots) return 0;
  const int slot = 2 * layer_index + int(rows >= kHybridTakeWideRows);
  if (share_) return int(share_[slot]);
  const int16_t v = slot_shares_[size_t(slot)].load(std::memory_order_acquire);
  return v >= 0 ? int(v) : load_start_;
}

void HybridPool::tune(volatile uint8_t* share, int start, int ceiling, bool per_token, bool spin_first,
                      bool whole_pair, bool both_modes) {
  std::lock_guard lead(lead_mu_);
  share_ = share;
  load_start_ = std::clamp(start, 0, 255);
  load_ceiling_ = std::clamp(ceiling, 0, 255);
  both_modes_ = both_modes;
  tuner_ = HybridTuner(start, ceiling, per_token, spin_first);
  tuner_.set_modes(both_modes, whole_pair);
  if (per_token) {
    wide_ = std::make_unique<HybridTuner>(start, ceiling, true, spin_first);
    wide_->set_modes(both_modes, whole_pair);
  }
  apply_slot_shares();
  launches_seen_ = launches_.load();
  if (share_)
    for (int i = 0; i < kHybridSlots; ++i) share_[i] = uint8_t(controller(i).share(i));
  for (int wide = 0; wide < 2; ++wide) {
    down_mode_[wide] = whole_pair;
    window_[wide] = {};
    const bool plain = wide_ && controller(wide).plain();
    revision_[wide].store((uint64_t(whole_pair) << 1) | uint64_t(plain), std::memory_order_release);
  }
}

void HybridPool::set_mode(int rows, bool whole_pair) {
  std::lock_guard lead(lead_mu_);
  const int wide = rows >= kHybridTakeWideRows;
  if (share_ && both_modes_) {  // the controllers choose: a prior only
    tuner_.seed_mode(whole_pair);
    if (wide_) wide_->seed_mode(whole_pair);
    for (int w = 0; w < 2; ++w) publish_arm(w);
    return;
  }
  if (down_mode_[wide] == whole_pair) return;
  down_mode_[wide] = whole_pair;
  window_[wide] = {};
  publish_arm(wide);
}

void HybridPool::completed(int rows, int tokens, int64_t ns, uint64_t revision) {
  if (tokens <= 0 || ns <= 0) return;
  auto& o = observation_[rows >= kHybridTakeWideRows];
  int empty = 0;
  if (!o.state.compare_exchange_strong(empty, 1, std::memory_order_acquire)) return;
  o.tokens = tokens;
  o.ns = ns;
  o.revision = revision;
  o.state.store(2, std::memory_order_release);
  // Plain rounds leave the workers asleep, the lead with them: take the observation here unless a worker leads.
  if (std::unique_lock lead(lead_mu_, std::try_to_lock); lead && wide_) {
    consume_observation(0);
    consume_observation(1);
  }
}

void HybridPool::captured(int rows, int64_t ns, bool plain) {
  std::lock_guard lead(lead_mu_);
  if (!wide_) return;
  const int wide = rows >= kHybridTakeWideRows;
  controller(wide).captured(ns, plain);
  std::lock_guard lock(stats_mu_);
  (wide ? wide_stats_ : stats_) = controller(wide).stats();
}

void HybridPool::publish_arm(int wide) {
  if (share_) {
    auto& tuner = controller(wide);
    for (int slot = wide; slot < kHybridSlots; slot += 2) share_[slot] = uint8_t(tuner.share(slot));
    if (both_modes_) down_mode_[wide] = tuner.whole_pair();
    std::lock_guard lock(stats_mu_);
    (wide_ && wide ? wide_stats_ : stats_) = tuner.stats();
  }
  const bool plain = wide_ && controller(wide).plain();
  const uint64_t prev = revision_[wide].load(std::memory_order_relaxed);
  const uint64_t next = (((prev >> 2) + 1) << 2) | (uint64_t(down_mode_[wide]) << 1) | uint64_t(plain);
  revision_[wide].store(next, std::memory_order_release);
}

void HybridPool::consume_observation(int wide) {
  auto& o = observation_[wide];
  if (o.state.load(std::memory_order_acquire) != 2) return;
  const int tokens = o.tokens;
  const int64_t ns = o.ns;
  const bool current = o.revision == revision_[wide].load();
  o.state.store(0, std::memory_order_release);
  if (!current) return;
  Window& w = window_[wide];
  w.tokens += tokens;
  w.ns += ns;
  auto& tuner = controller(wide);
  // The spin control can be much slower than the incumbent. One round per matched arm
  // suffices here because the decision pools sixteen pairs across independent trials.
  if (++w.rounds < (tuner.spin_trial() ? 1 : 2)) return;
  if (tuner.round(w.ns, w.tokens, w.rounds)) publish_arm(wide);
  w = {};
  std::lock_guard lock(stats_mu_);
  (wide ? wide_stats_ : stats_) = tuner.stats();
}

bool HybridPool::seed(int share) {
  std::lock_guard lead(lead_mu_);
  if (!share_) return false;
  tuner_.seed(share);
  if (wide_) wide_->seed(share);
  for (int wide = 0; wide < 2; ++wide) publish_arm(wide);
  return true;
}

void HybridTuner::set_modes(bool both, bool whole) {
  modes_ = both;
  whole_ = whole;
  stats_.whole = whole;
}

void HybridTuner::seed_mode(bool whole) {
  if (!modes_ || mode_decided_ || (trial_.on && trial_.mode)) return;
  whole_ = whole;
  stats_.whole = whole;
}

void HybridTuner::seed(int share) {
  for (int s = 0; s < kHybridSlots; ++s) {
    const int cap_slot = std::min(ceiling_, int(slot_ceiling_[s]));
    const int val = std::clamp(share, std::min(kStep, cap_slot), cap_slot);
    for (auto& mode : tune_)
      if (!mode[s].used) mode[s].share = val;
  }
}

void HybridTuner::seed_slot(int slot, int share, bool pin_ceiling) {
  if (slot < 0 || slot >= kHybridSlots) return;
  const int s = std::clamp(share, 0, ceiling_);
  slot_ceiling_[slot] = pin_ceiling ? uint8_t(s) : uint8_t(255);
  const int val = std::min(s, int(slot_ceiling_[slot]));
  for (auto& mode : tune_) {
    mode[slot].share = val;
    mode[slot].used = false;
    mode[slot].early = 0;
  }
}

bool HybridPool::restart(int start, int cap, int mode) {
  std::lock_guard lead(lead_mu_);
  if (!share_) return false;
  if (mode != 0) {
    if ((mode != 1 && mode != 2) || !(modes() & (1 << mode))) return false;
    down_mode_[0] = down_mode_[1] = (mode == 2);
  }
  const int ceiling = std::clamp(cap < 0 ? load_ceiling_ : cap, 0, load_ceiling_);
  start = std::clamp(start < 0 ? load_start_ : start, 0, ceiling);
  const bool per_token = wide_ != nullptr, spin_first = per_token && start == 0;
  tuner_ = HybridTuner(start, ceiling, per_token, spin_first);
  tuner_.set_modes(both_modes_, down_mode_[0]);
  if (per_token) {
    wide_ = std::make_unique<HybridTuner>(start, ceiling, true, spin_first);
    wide_->set_modes(both_modes_, down_mode_[1]);
  }
  apply_slot_shares();
  window_[0] = window_[1] = Window{};
  for (int wide = 0; wide < 2; ++wide) publish_arm(wide);
  std::lock_guard lock(stats_mu_);
  stats_ = tuner_.stats();
  wide_stats_ = per_token ? wide_->stats() : HybridTuner::Stats{};
  return true;
}

HybridTuner::Stats HybridPool::tune_stats() const {
  std::lock_guard lock(stats_mu_);
  // A row class with no visits, plain rounds or trials took no part.
  auto used = [](const HybridTuner::Stats& t) { return t.visits || t.plain_rounds || t.trials; };
  if (!used(wide_stats_)) return stats_;
  if (!used(stats_)) return wide_stats_;
  auto s = stats_;
  s.visits += wide_stats_.visits;
  s.late += wide_stats_.late;
  s.slow += wide_stats_.slow;
  s.probes += wide_stats_.probes;
  s.trials += wide_stats_.trials;
  s.moves += wide_stats_.moves;
  s.raised += wide_stats_.raised;
  s.lowered += wide_stats_.lowered;
  s.low = std::min(s.low, wide_stats_.low);
  s.high = std::max(s.high, wide_stats_.high);
  s.cap_low = std::min(s.cap_low, wide_stats_.cap_low);
  s.cap = std::min(s.cap, wide_stats_.cap);
  s.plain_rounds += wide_stats_.plain_rounds;
  s.zero_probes += wide_stats_.zero_probes;
  s.plain_ns += wide_stats_.plain_ns;
  s.explore_ns += wide_stats_.explore_ns;
  s.mode_trials += wide_stats_.mode_trials;
  s.mode_moves += wide_stats_.mode_moves;
  if (wide_stats_.mode_trials) {  // the last mode trial reported: the wide class's where it ran any
    s.mode_pairs = wide_stats_.mode_pairs;
    s.mode_effect = wide_stats_.mode_effect;
    s.mode_t = wide_stats_.mode_t;
  }
  return s;
}

void HybridPool::set_share(int slot, int share) {
  share_[slot] = uint8_t(share);
  std::lock_guard lock(stats_mu_);
  (wide_ && (slot & 1) ? wide_stats_ : stats_) = controller(slot).stats();
}

HybridTuner::HybridTuner(int start, int ceiling, bool per_token, bool spin_first)
    : ceiling_(std::clamp(ceiling, 0, 255)), restart_share_(std::clamp(start, 1, 255)),
      per_token_(per_token), cap_(per_token && spin_first ? 0 : ceiling_) {
  stats_.cap = stats_.cap_low = cap_;
  if (per_token_) wait_ = 2;
  std::fill_n(slot_ceiling_, kHybridSlots, uint8_t(255));
  for (auto& mode : tune_)
    for (Tune& t : mode) t.share = std::clamp(start, 0, 255);
}

bool HybridTuner::measured(int slot, uint32_t waited_ns, int64_t now, int* out, int mode) {
  if (slot < 0 || slot >= kHybridSlots) return false;
  const int m = mode < 0 ? arm_mode() : mode ? 1 : 0;
  Tune& t = tune_[m][slot];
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
    // A slow answer can drop the share below the next whole-expert handoff. Back off the probe just as for a late
    // answer, so an unprofitable handoff does not repeat at the minimum interval.
    t.probe_ms = std::min<int64_t>(t.probe_ms * 2, kProbeMaxMs);
    ++stats_.slow;
  } else if (++t.early >= kEarlyVisits) {  // the CPU's part ended before the GPU's, again and again: a larger one
    share += kStep;
    t.early = 0;
    t.probe_ms = kProbeMinMs;
  }
  const int cap_slot = std::min(255, int(slot_ceiling_[slot]));
  share = std::clamp(share, 0, cap_slot);
  if (share == t.share) return false;
  (share > t.share ? stats_.raised : stats_.lowered) += 1;
  t.share = share;
  *out = std::min({share, cap(), int(slot_ceiling_[slot])});
  stats_.low = std::min(stats_.low, share);
  stats_.high = std::max(stats_.high, share);
  return true;
}

void HybridTuner::captured(int64_t ns, bool plain_graph) {
  if (!per_token_ || ns <= 0) return;
  if (!plain_graph && trial_.on && trial_.mode) {  // the other mode's graph, captured for a mode trial
    explore_ns_ += ns;
    trial_.captured = true;  // the capture's pair measures the capture, not the mode: not counted
    stats_.explore_ns = explore_ns_;
    return;
  }
  if (plain_graph) {
    // Before the hybrid's graph exists, a probe from zero would capture it: the plain graph's capture, the same
    // rounds less the hand-off's kernels, prices that before it happens.
    if (!hybrid_captured_ && capture_predicted_ns_ < 0) {
      capture_predicted_ns_ = ns;
      explore_ns_ += ns;
    }
  } else {
    if (!hybrid_captured_) {
      hybrid_captured_ = true;
      if (capture_predicted_ns_ > 0) explore_ns_ -= capture_predicted_ns_;
      capture_predicted_ns_ = 0;
    }
    if (!cap_) explore_ns_ += ns;  // captured for a probe (again after an eviction or a longer prefix)
  }
  stats_.explore_ns = explore_ns_;
}

void HybridTuner::explored(const Trial::Pair& pair) {
  if (pair.tokens[0] <= 0 || pair.tokens[1] <= 0) return;
  // What the candidate's window took beyond the incumbent's time for the same tokens (negative: it saved).
  explore_ns_ += int64_t(pair.ns[1] - pair.ns[0] * pair.tokens[1] / pair.tokens[0]);
  if (!cap_) ++stats_.zero_probes;
}

double HybridTuner::per_token_effect(int n, double* variance) const {
  Trial::Pair total{};
  for (int i = 0; i < n; ++i)
    for (int arm = 0; arm < 2; ++arm) {
      total.ns[arm] += trial_.sample[i].ns[arm];
      total.tokens[arm] += trial_.sample[i].tokens[arm];
    }
  const double cost[2] = {total.ns[0] / total.tokens[0], total.ns[1] / total.tokens[1]};
  const double mean = cost[1] / cost[0] - 1;
  if (variance) {
    // Paired influence of each window on the ratio of aggregate costs per token.
    *variance = 0;
    for (int i = 0; i < n && n > 1; ++i) {
      const auto& p = trial_.sample[i];
      const double d = (1 + mean) * n * (p.ns[1] / total.ns[1] - p.tokens[1] / total.tokens[1] -
                                          p.ns[0] / total.ns[0] + p.tokens[0] / total.tokens[0]);
      *variance += d * d / (n - 1);
    }
  }
  return mean;
}

bool HybridTuner::round(int64_t ns, int tokens, int rounds) {
  const int before = cap();
  const bool was_plain = plain(), was_whole = whole_pair();
  // A length of three times the recent ones or more spans something else (a prompt pass, an idle gap): not used.
  const bool usable = ns > 0 && (!round_ewma_ns_ || ns < 3 * round_ewma_ns_);
  if (usable) round_ewma_ns_ = round_ewma_ns_ ? (3 * round_ewma_ns_ + ns) / 4 : ns;
  if (usable && per_token_) {
    elapsed_ns_ += ns;
    if (was_plain) {
      plain_ns_ += ns;
      stats_.plain_rounds += uint64_t(std::max(1, rounds));
    }
  }
  if (trial_.on) {
    const int arm = candidate_round(trial_.round);
    (arm ? trial_.at_candidate_ns : trial_.at_cap_ns) = usable && tokens > 0 ? ns : -1;
    if (per_token_) {
      trial_.pending.ns[arm] = double(ns);
      trial_.pending.tokens[arm] = tokens;
    }
    bool paired = false;
    if (trial_.round & 1) {  // a pair's second round ended
      if (trial_.captured) {
        trial_.captured = false;
        if (per_token_) explored(trial_.pending);  // its spend still counts against the budget
      } else if (trial_.at_candidate_ns > 0 && trial_.at_cap_ns > 0) {
        const double d = double(trial_.at_candidate_ns - trial_.at_cap_ns) / double(trial_.at_cap_ns);
        trial_.sum += d;
        trial_.sum2 += d * d;
        if (per_token_) {
          trial_.sample[trial_.pairs] = trial_.pending;
          explored(trial_.pending);
        }
        ++trial_.pairs;
        paired = true;
      }
      trial_.at_candidate_ns = trial_.at_cap_ns = 0;
    }
    ++trial_.round;
    if (trial_.spin && trial_.round >= 2) {
      // A spinning zero-share window is expensive on a slow link. Collect its paired
      // controls across trials at the same incumbent instead of running them back to back.
      if (spin_cap != cap_) {
        spin_cap = cap_;
        spin_pairs = 0;
      }
      if (trial_.pairs) spin_pairs_[spin_pairs++] = trial_.sample[0];
      if (spin_pairs == kTrialPairs) {
        std::copy_n(spin_pairs_, spin_pairs, trial_.sample);
        trial_.pairs = spin_pairs;
        spin_pairs = 0;
        decide();
      } else {
        trial_.on = false;
        // Keep a spinning incumbent between positive challenges while the evidence accumulates.
        wait_ = cap_ ? 1 : kEarlyVisits;
      }
    } else if (trial_.pairs >= kTrialPairs || trial_.round >= 4 * kTrialPairs) {
      decide();
    } else if (per_token_ && paired && over_budget() &&
               (trial_.mode ? trial_.pairs >= kTrialPairs / 2 && trial_.sum >= 0
                            : per_token_effect(trial_.pairs, nullptr) >= 0)) {
      // A candidate not ahead once the trials' budget is spent: it ends here, as a longer one.  A mode trial first runs
      // the pairs a verdict needs: its other mode's graph capture alone can spend a young load's budget, and a mode
      // trial ended on a pair or two decides nothing yet would make the next one wait twice as long.
      decide();
    }
  } else if (--wait_ <= 0) {
    start_trial();
  }
  stats_.plain_ns = plain_ns_;
  stats_.explore_ns = explore_ns_;
  return cap() != before || plain() != was_plain || whole_pair() != was_whole;
}

void HybridTuner::start_trial() {
  wait_ = gap_;
  int top = 0;  // the highest share any slot takes
  const auto& incumbent = tune_[whole_ ? 1 : 0];  // the incumbent mode's take
  for (const Tune& t : incumbent)
    if (t.used) top = std::max(top, std::min(t.share, cap_));
  const bool restart = per_token_ && !cap_ && ceiling_ > 0;
  if (!top && !restart) return;
  if (per_token_ && over_budget()) {
    wait_ = kEarlyVisits;  // the trials are over their budget: the incumbent goes on, a look again later
    return;
  }
  // A mode trial: the other mode at the cap, where something is handed (not the spin reference's turn).
  if (modes_ && cap_ > 0 && top > 0 && stats_.trials >= mode_due_ && !(per_token_ && stats_.trials % 8 == 0)) {
    // The other mode's take starts where the incumbent's learned to, slot by slot (it then tunes on its own visits): an
    // untrained take at the load's start share would make the other mode look worse than it is.
    const int from = whole_ ? 1 : 0;
    for (int slot = 0; slot < kHybridSlots; ++slot) {
      Tune& t = tune_[1 - from][slot];
      if (!t.used && tune_[from][slot].used) t.share = tune_[from][slot].share;
    }
    trial_ = Trial{};
    trial_.on = true;
    trial_.mode = true;
    trial_.candidate = mode_cap_[1 - from] >= 0 ? mode_cap_[1 - from] : ceiling_;  // the other mode at its own cap
    ++stats_.trials;
    ++stats_.mode_trials;
    return;
  }
  int candidate;
  if (per_token_ && stats_.trials % 8 == 0 && cap_) {
    // Spin-only reference. Both arms keep the same workers, kernels and launch wake policy.
    candidate = 0;
    dir_ = -1;
  } else if (restart) {
    candidate = std::min(ceiling_, restart_share_);
    dir_ = 1;
  } else if (dir_ > 0 && cap_ < ceiling_ && std::any_of(std::begin(incumbent), std::end(incumbent),
                                            [&](const Tune& t) { return t.used && t.share > cap_; })) {
    candidate = std::min(ceiling_, cap_ + step_);  // shares press against the cap: try it higher
  } else {
    dir_ = -1;
    candidate = std::max(0, top - step_);
  }
  trial_ = Trial{};
  trial_.on = true;
  trial_.candidate = candidate;
  trial_.spin = restart || (per_token_ && candidate == 0 && cap_ && stats_.trials % 8 == 0);
  trial_.reversed = trial_.spin && (spin_pairs % 2);
  ++stats_.trials;
}

void HybridTuner::decide() {
  trial_.on = false;
  const int n = trial_.pairs;
  bool move = false, leaning = false;
  double mean = 0, se = 0;
  if (n >= kTrialPairs / 2) {
    mean = trial_.sum / n;
    double variance = std::max(0.0, (trial_.sum2 - n * mean * mean) / (n - 1));
    // A mode trial compares the rounds' own lengths (the windows' relative differences): both modes give the same
    // bits, so the same drafts and the same rows a round, and a round's length is what a mode changes; the cost per
    // committed token adds each window's acceptance to it, noise that hid a 6% gain under DSpark (t 0.7, 16 pairs).
    if (per_token_ && !trial_.mode) mean = per_token_effect(n, &variance);
    se = std::sqrt(variance / n);
    move = mean < -kMovePermille / 1000.0 && (se == 0 || mean / se < -kMoveT);
    leaning = mean < 0;
  }
  if (trial_.mode && n < kTrialPairs / 2) {  // too few usable pairs (long rounds): no verdict, the next trial again
    mode_due_ = stats_.trials;
    wait_ = std::max<int64_t>(1, gap_);
    return;
  }
  if (trial_.mode) {  // a mode trial: the other mode where its rounds were surely shorter
    mode_decided_ = true;
    stats_.mode_pairs = n;
    stats_.mode_effect = mean;
    stats_.mode_t = se > 0 ? mean / se : 0;
    if (move) {  // the other mode, at the cap it ran at; the cap's search starts afresh from there
      mode_cap_[whole_ ? 1 : 0] = cap_;
      whole_ = !whole_;
      cap_ = trial_.candidate;
      stats_.cap = cap_;
      stats_.cap_low = std::min(stats_.cap_low, cap_);
      spin_pairs = 0;
      dir_ = -1;
      step_ = kCapStep;
      gap_ = kTrialGapMin;
      ++stats_.mode_moves;
      mode_gap_ = kModeGapMin;
      mode_due_ = stats_.trials + uint64_t(mode_gap_);
      wait_ = 1;
    } else if (leaning) {
      // Shorter but not surely: the next trial is a mode trial again, soon (a mode's gain shows from the first rounds,
      // unlike a cap step's, so the evidence is worth the budget's spend at once rather than after a backed-off gap).
      mode_due_ = stats_.trials;
      wait_ = kTrialGapMin;
    } else {  // longer: the incumbent stays, mode trials rarer
      mode_gap_ = std::min(2 * mode_gap_, kModeGapMax);
      mode_due_ = stats_.trials + uint64_t(mode_gap_);
      wait_ = std::max<int64_t>(1, gap_);
    }
    stats_.whole = whole_;
    return;
  }
  if (move) {  // the candidate's rounds were shorter: take it, and look on that way at once, a larger step
    cap_ = trial_.candidate;
    spin_pairs = 0;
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
    Tune& t = tune_[arm_mode()][slot];  // the arm's mode: its take is the one the next visits measure
    const int cap_slot = int(slot_ceiling_[slot]);
    if (!t.used || t.share >= cap_slot || now - t.last_ns < t.probe_ms * 1000000) continue;
    // No answer measured for a while: perhaps its share now hands none.  Try a larger one.
    t.last_ns = now;
    t.share = std::min(cap_slot, t.share + kStep);
    raised.emplace_back(slot, t.share);
    ++stats_.probes;
    stats_.high = std::max(stats_.high, t.share);
  }
  return raised;
}

// A visit's jobs, checked before any worker reads a page: all 9 hybrid block types (cold_split_dot_type),
// cold_expert work_kind only, aligned shapes within the mailbox and pool buffers, and readable split planes.
bool HybridPool::start(Box& b, uint32_t bell) {
  HybridMailbox& m = *b.box;
  const int active_rows = m.active_rows;
  if (m.work_kind != 0 || m.rows == 0 || m.rows > kHybridMaxRows || active_rows < 1 ||
      uint32_t(active_rows) > m.rows)
    return false;
  const int dtype = m.dtype, up_dtype = m.up_dtype, K = m.K, N = m.N, jobs = m.jobs;
  const int down_dtype = m.down_dtype, down_N = m.down_N, I = m.I;
  auto block_ok = [](int dt, int cols) {
    const int align = cold_split_block_align(dt);
    return align > 0 && cols > 0 && cols % align == 0;
  };
  if (!block_ok(dtype, K) || K > kColdSplitMaxK || uint32_t(K) > m.K_max || N <= 0 || jobs <= 0 ||
      jobs > kHybridMaxJobs)
    return false;
  if (up_dtype) {
    if (!block_ok(up_dtype, K) || cold_split_f32_input(up_dtype) != cold_split_f32_input(dtype) || N % 2 != 0)
      return false;
  }
  if (!down_dtype) {
    if (uint32_t(N) > m.N_max || uint32_t(N) > m.ld_out) return false;
  } else {
    if (cold_split_f32_input(dtype) || !cold_hybrid_down_type(down_dtype) || I <= 0 || 2 * I != N ||
        !block_ok(down_dtype, I) || I > kColdSplitMaxK || down_N <= 0 || uint32_t(down_N) > m.N_max ||
        uint32_t(down_N) > m.ld_out)
      return false;
  }
  Visit& v = visits_[(visit_id_ + 1) & 1];
  const int half = up_dtype ? N / 2 : N;
  const size_t gu_p_bytes = size_t(half) * cold_row_payload_bytes(dtype, K),
               gu_s_bytes = size_t(half) * cold_row_scale_bytes(dtype, K);
  const size_t up_p_bytes = up_dtype ? size_t(half) * cold_row_payload_bytes(up_dtype, K) : 0,
               up_s_bytes = up_dtype ? size_t(half) * cold_row_scale_bytes(up_dtype, K) : 0;
  const size_t down_p_bytes = down_dtype ? size_t(down_N) * cold_row_payload_bytes(down_dtype, I) : 0,
               down_s_bytes = down_dtype ? size_t(down_N) * cold_row_scale_bytes(down_dtype, I) : 0;
  for (int j = 0; j < jobs; ++j) {
    v.job[j] = m.job[j];
    const HybridJob& job = v.job[j];
    if (job.rows <= 0 || job.rows > active_rows) return false;
    for (int r = 0; r < job.rows; ++r)
      if (uint32_t(job.x_rows[r]) >= uint32_t(active_rows) || uint32_t(job.out_rows[r]) >= uint32_t(kHybridMaxPairs))
        return false;
    if (!readable(reinterpret_cast<const void*>(uintptr_t(job.payload)), gu_p_bytes) ||
        !readable(reinterpret_cast<const void*>(uintptr_t(job.scales)), gu_s_bytes))
      return false;
    if (up_dtype && (!readable(reinterpret_cast<const void*>(uintptr_t(job.up_payload)), up_p_bytes) ||
                     !readable(reinterpret_cast<const void*>(uintptr_t(job.up_scales)), up_s_bytes)))
      return false;
    if (down_dtype && (!readable(reinterpret_cast<const void*>(uintptr_t(job.down_payload)), down_p_bytes) ||
                       !readable(reinterpret_cast<const void*>(uintptr_t(job.down_scales)), down_s_bytes)))
      return false;
  }
  const bool f32_in = cold_split_f32_input(dtype);
  const bool need_f32 = f32_in || dtype == FLYX_DT_GGML_Q4_K || up_dtype == FLYX_DT_GGML_Q4_K;
  const bool need_q8 = !f32_in;
  {
    const size_t gu_need = down_dtype ? size_t(kHybridMaxPairs) * size_t(N) : 0;
    const size_t act_need = down_dtype ? size_t(kHybridMaxPairs) * size_t(I) : 0;
    const size_t act_q8_need = down_dtype && down_dtype != FLYX_DT_GGML_Q4_K
                                   ? size_t(kHybridMaxPairs) * size_t(I / 32)
                                   : 0;
    const size_t in_float_need = need_f32 ? size_t(active_rows) * size_t(K) : 0;
    const size_t in_q8_need = need_q8 ? size_t(active_rows) * size_t(K / 32) : 0;
    if (v.gu_scratch.size() < gu_need || v.act_float.size() < act_need || v.act_q8.size() < act_q8_need ||
        v.in_float.size() < in_float_need || v.in_q8.size() < in_q8_need) {
      try {
        if (fail_scratch_for_test.load(std::memory_order_relaxed)) throw std::bad_alloc();
        if (v.gu_scratch.size() < gu_need) v.gu_scratch.resize(gu_need);
        if (v.act_float.size() < act_need) v.act_float.resize(act_need);
        if (v.act_q8.size() < act_q8_need) v.act_q8.resize(act_q8_need);
        if (v.in_float.size() < in_float_need) v.in_float.resize(in_float_need);
        if (v.in_q8.size() < in_q8_need) v.in_q8.resize(in_q8_need);
      } catch (const std::bad_alloc&) {
        return false;
      }
    }
  }
  if (need_q8) {
    // Pack staged 8-bit mailbox inputs directly into ColdQ8 groups (zero float32 dequantize on hot path).
    const int8_t* x = m.x();
    const float* dx = m.dx();
    const int units = K / 32;
    for (int r = 0; r < active_rows; ++r) {
      for (int g = 0; g < units; ++g) {
        ColdQ8& dst = v.in_q8[size_t(r) * size_t(units) + size_t(g)];
        dst.d = dx[size_t(r) * size_t(units) + size_t(g)];
        std::memcpy(dst.q, x + size_t(r) * size_t(K) + size_t(g) * 32, 32);
      }
    }
  }
  if (f32_in) {
    const float* xf = reinterpret_cast<const float*>(m.x());
    std::copy_n(xf, size_t(active_rows) * size_t(K), v.in_float.data());
  } else if (need_f32) {
    const int8_t* x = m.x();
    const float* dx = m.dx();
    const int units = K / 32;
    for (int r = 0; r < active_rows; ++r)
      for (int i = 0; i < K; ++i)
        v.in_float[size_t(r) * size_t(K) + i] = float(x[size_t(r) * K + i]) * dx[size_t(r) * units + i / 32];
  }
  v.box = b.box;
  v.gen = bell;
  v.dtype = dtype;
  v.up_dtype = up_dtype;
  v.K = K;
  v.N = N;
  v.jobs = jobs;
  // About three chunks a worker, of whole 32-column runs.
  const int target = std::max(1, int(workers_.size()) * 3);
  const int columns = std::clamp(((N * jobs + target - 1) / target + 31) / 32 * 32, std::min(32, half), half);
  v.columns = columns;
  v.half_per_job = (half + columns - 1) / columns;
  v.per_job = up_dtype ? 2 * v.half_per_job : v.half_per_job;
  v.gu_chunks = jobs * v.per_job;
  v.down_dtype = down_dtype;
  v.down_N = down_N;
  v.I = I;
  v.situ_beta = m.situ_beta;
  v.situ_linear_beta = m.situ_linear_beta;
  if (down_dtype) {
    const int dcols = std::clamp(((down_N * jobs + target - 1) / target + 31) / 32 * 32, std::min(32, down_N), down_N);
    v.down_columns = dcols;
    v.down_per_job = (down_N + dcols - 1) / dcols;
    v.down_chunks = jobs * v.down_per_job;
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
  if (helpers_waiting_.load(std::memory_order_seq_cst) > 0) {
    std::lock_guard lock(visit_mu_);
    ++visits_started_;
    visit_cv_.notify_all();
  }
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
