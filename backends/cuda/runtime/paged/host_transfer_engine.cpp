// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/host_transfer_engine.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define FLYX_HAS_X86_SFENCE 1
#else
#define FLYX_HAS_X86_SFENCE 0
#endif

namespace flyx::cuda::paged {

HostTransferEngine::HostTransferEngine(BytesCallback on_pinned_bytes, bool use_write_combined)
    : on_pinned_bytes_(std::move(on_pinned_bytes)), use_write_combined_(use_write_combined) {
  const unsigned hw = std::thread::hardware_concurrency();
  n_workers_ = std::clamp<size_t>(hw / 4u, size_t(2), size_t(4));
}

HostTransferEngine::~HostTransferEngine() {
  release_d2h_ring();
  stop_workers();
  release_wb_bounce();
  release_pass_stage_ring();
  release_transient_bounces();
  release_wc_ring();
}

void HostTransferEngine::wc_store_fence() noexcept {
#if FLYX_HAS_X86_SFENCE
  _mm_sfence();
#else
  std::atomic_thread_fence(std::memory_order_release);
#endif
}

void HostTransferEngine::account_pinned(int64_t delta) noexcept {
  if (delta == 0) return;
  if (delta > 0) {
    accounted_pinned_bytes_ += size_t(delta);
  } else {
    const size_t sub = size_t(-delta);
    accounted_pinned_bytes_ = accounted_pinned_bytes_ >= sub ? (accounted_pinned_bytes_ - sub) : 0;
  }
  if (on_pinned_bytes_) {
    try {
      on_pinned_bytes_(delta);
    } catch (...) {
    }
  }
}

void HostTransferEngine::run_stripe_copy(uint8_t* dst, const uint8_t* src, size_t bytes, size_t stripe,
                                         size_t n_stripes, bool dst_write_combined) noexcept {
  if (bytes == 0 || !dst || !src) return;
  const size_t n = std::max<size_t>(1, n_stripes);
  constexpr size_t kAlign = 4096;
  const size_t raw_chunk = (bytes + n - 1) / n;
  const size_t chunk = ((raw_chunk + kAlign - 1) / kAlign) * kAlign;
  const size_t lo = std::min(stripe * chunk, bytes);
  const size_t hi = (stripe + 1 == n) ? bytes : std::min(lo + chunk, bytes);
  if (hi > lo) {
    std::memcpy(dst + lo, src + lo, hi - lo);
    if (dst_write_combined) wc_store_fence();
  }
}

void HostTransferEngine::set_async_concurrency_limit(size_t limit) noexcept {
  {
    std::lock_guard<std::mutex> lock(pool_mu_);
    async_concurrency_limit_ = limit;
  }
  pool_cv_.notify_all();
}

size_t HostTransferEngine::async_concurrency_limit() const noexcept { return async_concurrency_limit_; }

void HostTransferEngine::worker_loop() {
  for (;;) {
    WorkItem item;
    bool counted_async = false;
    {
      std::unique_lock<std::mutex> lock(pool_mu_);
      pool_cv_.wait(lock, [this] {
        if (pool_stop_) return true;
        if (work_queue_.empty()) return false;
        if (work_queue_.front().sync_task != nullptr) return true;
        const size_t lim = async_concurrency_limit_ > 0 ? async_concurrency_limit_ : n_workers_;
        return async_active_workers_ < lim;
      });
      if (work_queue_.empty()) return;
      item = std::move(work_queue_.front());
      work_queue_.pop();
      if (item.async_task) {
        ++async_active_workers_;
        counted_async = true;
      }
    }
    if (item.async_task) {
      const auto& task = item.async_task;
      if (task->bytes > 0) {
        const auto t_now = std::chrono::steady_clock::now();
        const int64_t start_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_now - task->time_origin).count();
        int64_t expected = 0;
        task->first_start_ns.compare_exchange_strong(expected, start_ns, std::memory_order_relaxed);
        run_stripe_copy(task->dst, task->src, task->bytes, item.stripe, task->n_stripes,
                        task->dst_write_combined && use_write_combined_);
        if (task->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          const auto t1 = std::chrono::steady_clock::now();
          const int64_t end_ns =
              std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - task->time_origin).count();
          const int64_t t0_ns = task->first_start_ns.load(std::memory_order_relaxed);
          const uint64_t dur_ns = end_ns > t0_ns ? uint64_t(end_ns - t0_ns) : 0;
          if (task->on_complete) task->on_complete(t0_ns, end_ns, dur_ns);
        }
      } else {
        if (task->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          if (task->on_complete) task->on_complete(0, 0, 0);
        }
      }
    } else if (item.sync_task) {
      SyncCopyState* st = item.sync_task;
      if (st->spans) {
        for (;;) {
          const size_t idx = st->next_span.fetch_add(1, std::memory_order_relaxed);
          if (idx >= st->span_count) break;
          const CopySpan& sp = st->spans[idx];
          if (sp.bytes > 0 && sp.dst && sp.src) std::memcpy(sp.dst, sp.src, sp.bytes);
        }
      } else {
        run_stripe_copy(st->dst, st->src, st->bytes, item.stripe, st->n_stripes,
                        st->dst_write_combined && use_write_combined_);
      }
      {
        std::lock_guard<std::mutex> lk(st->mu);
        if (st->remaining > 0 && --st->remaining == 0) st->done_cv.notify_one();
      }
    }
    if (counted_async) {
      {
        std::lock_guard<std::mutex> lock(pool_mu_);
        if (async_active_workers_ > 0) --async_active_workers_;
      }
      pool_cv_.notify_one();
    }
  }
}

void HostTransferEngine::ensure_workers() {
  std::lock_guard<std::mutex> lock(pool_mu_);
  if (pool_running_) return;
  pool_stop_ = false;
  workers_.clear();
  workers_.reserve(n_workers_);
  for (size_t i = 0; i < n_workers_; ++i) {
    workers_.emplace_back([this] { worker_loop(); });
  }
  pool_running_ = true;
}

void HostTransferEngine::stop_workers() noexcept {
  std::vector<std::thread> to_join;
  {
    std::lock_guard<std::mutex> lock(pool_mu_);
    if (!pool_running_) return;
    pool_stop_ = true;
    to_join.swap(workers_);
    pool_running_ = false;
  }
  pool_cv_.notify_all();
  for (auto& t : to_join) {
    if (t.joinable()) t.join();
  }
  {
    std::lock_guard<std::mutex> lock(pool_mu_);
    pool_stop_ = false;
  }
}

void HostTransferEngine::submit_async_copy(std::shared_ptr<AsyncCopyTask> task) {
  if (!task) return;
  ensure_workers();
  const size_t stripes = std::max<size_t>(1, task->n_stripes);
  task->n_stripes = stripes;
  task->remaining.store(stripes, std::memory_order_relaxed);
  {
    std::lock_guard<std::mutex> lock(pool_mu_);
    for (size_t si = 0; si < stripes; ++si) {
      work_queue_.push(WorkItem{task, nullptr, si});
    }
  }
  if (stripes > 1) pool_cv_.notify_all();
  else pool_cv_.notify_one();
}

void HostTransferEngine::parallel_memcpy(uint8_t* dst, const uint8_t* src, size_t bytes, bool dst_write_combined,
                                         size_t max_stripes) {
  if (bytes == 0) return;
  if (!dst || !src) throw std::invalid_argument("HostTransferEngine::parallel_memcpy: null pointer");
  const size_t cap_stripes = max_stripes > 0 ? std::min(n_workers_, max_stripes) : n_workers_;
  if (bytes < kParallelThreshold || cap_stripes <= 1) {
    std::memcpy(dst, src, bytes);
    if (dst_write_combined && use_write_combined_) wc_store_fence();
    return;
  }
  ensure_workers();
  SyncCopyState st;
  st.dst = dst;
  st.src = src;
  st.bytes = bytes;
  st.n_stripes = cap_stripes;
  st.dst_write_combined = dst_write_combined;
  st.remaining = cap_stripes - 1;
  {
    std::lock_guard<std::mutex> lock(pool_mu_);
    for (size_t si = 1; si < cap_stripes; ++si) {
      work_queue_.push(WorkItem{nullptr, &st, si});
    }
  }
  pool_cv_.notify_all();
  // Caller executes stripe 0 concurrently with helper workers executing stripes 1..cap_stripes-1.
  run_stripe_copy(dst, src, bytes, 0, cap_stripes, dst_write_combined && use_write_combined_);
  {
    std::unique_lock<std::mutex> lk(st.mu);
    st.done_cv.wait(lk, [&] { return st.remaining == 0; });
  }
}

void HostTransferEngine::parallel_memcpy_batch(const CopySpan* spans, size_t count, size_t max_stripes) {
  if (!spans || count == 0) return;
  size_t total_bytes = 0;
  for (size_t i = 0; i < count; ++i) total_bytes += spans[i].bytes;
  if (total_bytes == 0) return;
  const size_t cap_stripes = max_stripes > 0 ? std::min(n_workers_, max_stripes) : n_workers_;
  if (count == 1) {
    parallel_memcpy(spans[0].dst, spans[0].src, spans[0].bytes, /*dst_write_combined=*/false, cap_stripes);
    return;
  }
  if (total_bytes < kParallelThreshold || cap_stripes <= 1) {
    for (size_t i = 0; i < count; ++i) {
      if (spans[i].bytes > 0 && spans[i].dst && spans[i].src) {
        std::memcpy(spans[i].dst, spans[i].src, spans[i].bytes);
      }
    }
    return;
  }
  const size_t n_threads = std::min(cap_stripes, count);
  ensure_workers();
  SyncCopyState st;
  st.spans = spans;
  st.span_count = count;
  st.next_span.store(0, std::memory_order_relaxed);
  st.remaining = n_threads - 1;
  {
    std::lock_guard<std::mutex> lock(pool_mu_);
    for (size_t si = 1; si < n_threads; ++si) {
      work_queue_.push(WorkItem{nullptr, &st, si});
    }
  }
  pool_cv_.notify_all();
  for (;;) {
    const size_t idx = st.next_span.fetch_add(1, std::memory_order_relaxed);
    if (idx >= count) break;
    const CopySpan& sp = spans[idx];
    if (sp.bytes > 0 && sp.dst && sp.src) std::memcpy(sp.dst, sp.src, sp.bytes);
  }
  {
    std::unique_lock<std::mutex> lk(st.mu);
    st.done_cv.wait(lk, [&] { return st.remaining == 0; });
  }
}

uint8_t* HostTransferEngine::allocate_pass_stage_ring(size_t bytes, double* out_alloc_ms) {
  if (out_alloc_ms) *out_alloc_ms = 0.0;
  if (bytes == 0) return nullptr;
  if (pass_stage_buf_ && pass_stage_bytes_ == bytes) return pass_stage_buf_;
  release_pass_stage_ring();
  const auto t0 = std::chrono::steady_clock::now();
  uint8_t* ptr = nullptr;
  CK(cudaHostAlloc(reinterpret_cast<void**>(&ptr), bytes, wc_alloc_flags()));
  if (out_alloc_ms) {
    *out_alloc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  pass_stage_buf_ = ptr;
  pass_stage_bytes_ = bytes;
  account_pinned(int64_t(bytes));
  return pass_stage_buf_;
}

void HostTransferEngine::release_pass_stage_ring() noexcept {
  if (!pass_stage_buf_) return;
  (void)cudaFreeHost(pass_stage_buf_);
  pass_stage_buf_ = nullptr;
  const size_t freed = pass_stage_bytes_;
  pass_stage_bytes_ = 0;
  if (freed > 0) account_pinned(-int64_t(freed));
}

void HostTransferEngine::ensure_wc_ring() {
  std::lock_guard<std::mutex> lk(wc_ring_mu_);
  for (int s = 0; s < kWcRingSlots; ++s) {
    if (!wc_buf_[s]) {
      CK(cudaHostAlloc(reinterpret_cast<void**>(&wc_buf_[s]), kWcRingChunkBytes, wc_alloc_flags()));
      wc_ring_alloc_bytes_ += kWcRingChunkBytes;
      account_pinned(int64_t(kWcRingChunkBytes));
    }
    if (!wc_done_[s]) {
      CK(cudaEventCreateWithFlags(&wc_done_[s], cudaEventDisableTiming));
    }
  }
}

void HostTransferEngine::copy_pageable_h2d(uint8_t* dev_dst, const uint8_t* host_src, size_t bytes,
                                           cudaStream_t stream, bool parallel,
                                           const std::function<bool()>& before_chunk, size_t max_stripes) {
  if (bytes == 0) return;
  if (!dev_dst || !host_src) {
    throw std::logic_error("HostTransferEngine::copy_pageable_h2d: null device or host pointer");
  }
  std::lock_guard<std::mutex> lk(wc_ring_mu_);
  for (int s = 0; s < kWcRingSlots; ++s) {
    if (!wc_buf_[s]) {
      CK(cudaHostAlloc(reinterpret_cast<void**>(&wc_buf_[s]), kWcRingChunkBytes, wc_alloc_flags()));
      wc_ring_alloc_bytes_ += kWcRingChunkBytes;
      account_pinned(int64_t(kWcRingChunkBytes));
    }
    if (!wc_done_[s]) {
      CK(cudaEventCreateWithFlags(&wc_done_[s], cudaEventDisableTiming));
    }
  }
  size_t off = 0;
  while (off < bytes) {
    if (before_chunk && !before_chunk()) return;
    const int slot = wc_next_slot_;
    if (wc_pending_[slot]) {
      CK(cudaEventSynchronize(wc_done_[slot]));
      wc_pending_[slot] = false;
    }
    const size_t chunk = std::min(bytes - off, kWcRingChunkBytes);
    if (parallel) {
      // DDR5 contention backoff (Design C): when other ring slots have active H2D DMA in flight, 1-thread WC copy
      // saturates pipelined DDR5 without colliding with the PCIe root complex (4-thread contention drops GPU DMA).
      bool dma_inflight = false;
      for (int s = 0; s < kWcRingSlots; ++s) {
        if (wc_pending_[s]) {
          dma_inflight = true;
          break;
        }
      }
      const size_t eff_stripes = (max_stripes > 0) ? max_stripes : (dma_inflight ? size_t(1) : size_t(0));
      parallel_memcpy(wc_buf_[slot], host_src + off, chunk, /*dst_write_combined=*/true, eff_stripes);
    } else {
      std::memcpy(wc_buf_[slot], host_src + off, chunk);
      if (use_write_combined_) wc_store_fence();
    }
    CK(cudaMemcpyAsync(dev_dst + off, wc_buf_[slot], chunk, cudaMemcpyHostToDevice, stream));
    CK(cudaEventRecord(wc_done_[slot], stream));
    wc_pending_[slot] = true;
    wc_next_slot_ = (slot + 1) % kWcRingSlots;
    off += chunk;
  }
}

void HostTransferEngine::clear_wc_ring_pending() noexcept {
  std::lock_guard<std::mutex> lk(wc_ring_mu_);
  for (int s = 0; s < kWcRingSlots; ++s) wc_pending_[s] = false;
}

void HostTransferEngine::release_wc_ring() noexcept {
  std::lock_guard<std::mutex> lk(wc_ring_mu_);
  for (int s = 0; s < kWcRingSlots; ++s) {
    if (wc_done_[s]) {
      (void)cudaEventDestroy(wc_done_[s]);
      wc_done_[s] = nullptr;
    }
    if (wc_buf_[s]) {
      (void)cudaFreeHost(wc_buf_[s]);
      wc_buf_[s] = nullptr;
    }
    wc_pending_[s] = false;
  }
  wc_next_slot_ = 0;
  if (wc_ring_alloc_bytes_ > 0) {
    const size_t freed = wc_ring_alloc_bytes_;
    wc_ring_alloc_bytes_ = 0;
    account_pinned(-int64_t(freed));
  }
}

uint8_t* HostTransferEngine::acquire_h2d_wc_bounce(size_t want_bytes, size_t* out_bytes, size_t gran,
                                                   bool can_borrow_stage_buf,
                                                   const std::function<void()>& on_oom_trim) {
  if (out_bytes) *out_bytes = 0;
  const size_t g = std::max<size_t>(gran, 4096);
  const size_t target = std::max(g, vmm::round_up(want_bytes, g));
  // H2D-only caller: safe to borrow idle WC pass_stage_buf_ with zero extra pinned RAM.
  if (can_borrow_stage_buf && pass_stage_buf_ && pass_stage_bytes_ >= g) {
    if (out_bytes) *out_bytes = std::min(pass_stage_bytes_, target);
    return pass_stage_buf_;
  }
  if (!h2d_wc_bounce_ || h2d_wc_bounce_bytes_ < target) {
    if (h2d_wc_bounce_) {
      const size_t old = h2d_wc_bounce_bytes_;
      (void)cudaFreeHost(h2d_wc_bounce_);
      h2d_wc_bounce_ = nullptr;
      h2d_wc_bounce_bytes_ = 0;
      account_pinned(-int64_t(old));
    }
    if (on_oom_trim) on_oom_trim();
    size_t try_bytes = target;
    cudaError_t err = cudaErrorMemoryAllocation;
    while (try_bytes >= g) {
      err = cudaHostAlloc(reinterpret_cast<void**>(&h2d_wc_bounce_), try_bytes, wc_alloc_flags());
      if (err == cudaSuccess) {
        h2d_wc_bounce_bytes_ = try_bytes;
        account_pinned(int64_t(try_bytes));
        break;
      }
      h2d_wc_bounce_ = nullptr;
      if (try_bytes == g) break;
      try_bytes = std::max(g, vmm::round_up(try_bytes / 2u, g));
    }
    CK(err);
  }
  if (out_bytes) *out_bytes = h2d_wc_bounce_bytes_;
  return h2d_wc_bounce_;
}

uint8_t* HostTransferEngine::acquire_d2h_cached_bounce(size_t want_bytes, size_t* out_bytes, size_t gran,
                                                       const std::function<void()>& on_oom_trim) {
  if (out_bytes) *out_bytes = 0;
  const size_t g = std::max<size_t>(gran, 4096);
  const size_t target = std::max(g, vmm::round_up(want_bytes, g));
  // NEVER borrow WC pass_stage_buf_ for D2H: CPU reads from WC memory drop to ~0.1-0.5 GB/s!
  if (!d2h_cached_bounce_ || d2h_cached_bounce_bytes_ < target) {
    if (d2h_cached_bounce_) {
      const size_t old = d2h_cached_bounce_bytes_;
      (void)cudaFreeHost(d2h_cached_bounce_);
      d2h_cached_bounce_ = nullptr;
      d2h_cached_bounce_bytes_ = 0;
      account_pinned(-int64_t(old));
    }
    size_t try_bytes = target;
    cudaError_t err = cudaHostAlloc(reinterpret_cast<void**>(&d2h_cached_bounce_), try_bytes, cudaHostAllocDefault);
    if (err == cudaSuccess) {
      d2h_cached_bounce_bytes_ = try_bytes;
      account_pinned(int64_t(try_bytes));
    } else {
      d2h_cached_bounce_ = nullptr;
      if (on_oom_trim) on_oom_trim();
      while (try_bytes >= g) {
        err = cudaHostAlloc(reinterpret_cast<void**>(&d2h_cached_bounce_), try_bytes, cudaHostAllocDefault);
        if (err == cudaSuccess) {
          d2h_cached_bounce_bytes_ = try_bytes;
          account_pinned(int64_t(try_bytes));
          break;
        }
        d2h_cached_bounce_ = nullptr;
        if (try_bytes == g) break;
        try_bytes = std::max(g, vmm::round_up(try_bytes / 2u, g));
      }
      CK(err);
    }
  }
  if (out_bytes) *out_bytes = d2h_cached_bounce_bytes_;
  return d2h_cached_bounce_;
}

uint8_t* HostTransferEngine::acquire_exact_cached_bounce(size_t exact_bytes) {
  if (exact_bytes == 0) return nullptr;
  if (d2h_cached_bounce_ && d2h_cached_bounce_bytes_ == exact_bytes) return d2h_cached_bounce_;
  if (d2h_cached_bounce_) {
    const size_t old = d2h_cached_bounce_bytes_;
    (void)cudaFreeHost(d2h_cached_bounce_);
    d2h_cached_bounce_ = nullptr;
    d2h_cached_bounce_bytes_ = 0;
    account_pinned(-int64_t(old));
  }
  CK(cudaHostAlloc(reinterpret_cast<void**>(&d2h_cached_bounce_), exact_bytes, cudaHostAllocDefault));
  d2h_cached_bounce_bytes_ = exact_bytes;
  account_pinned(int64_t(exact_bytes));
  return d2h_cached_bounce_;
}

uint8_t* HostTransferEngine::ensure_wb_bounce_slot(size_t slot, size_t need_bytes) {
  if (need_bytes == 0) return nullptr;
  if (slot >= wb_bounce_slots_.size()) {
    wb_bounce_slots_.resize(slot + 1, nullptr);
    wb_bounce_slot_cap_.resize(slot + 1, 0);
  }
  const size_t aligned = (need_bytes + 4095u) & ~size_t(4095u);
  if (wb_bounce_slots_[slot] && wb_bounce_slot_cap_[slot] >= aligned) return wb_bounce_slots_[slot];
  if (wb_bounce_slots_[slot]) {
    const size_t old_cap = wb_bounce_slot_cap_[slot];
    (void)cudaFreeHost(wb_bounce_slots_[slot]);
    wb_bounce_slots_[slot] = nullptr;
    wb_bounce_slot_cap_[slot] = 0;
    if (old_cap > 0) account_pinned(-int64_t(old_cap));
  }
  uint8_t* ptr = nullptr;
  // Write-back bounce is read by CPU -> MUST remain cached (cudaHostAllocDefault).
  CK(cudaHostAlloc(reinterpret_cast<void**>(&ptr), aligned, cudaHostAllocDefault));
  wb_bounce_slots_[slot] = ptr;
  wb_bounce_slot_cap_[slot] = aligned;
  account_pinned(int64_t(aligned));
  return ptr;
}

void HostTransferEngine::release_wb_bounce() noexcept {
  size_t total_freed = 0;
  for (size_t i = 0; i < wb_bounce_slots_.size(); ++i) {
    if (wb_bounce_slots_[i]) {
      (void)cudaFreeHost(wb_bounce_slots_[i]);
      wb_bounce_slots_[i] = nullptr;
    }
    total_freed += wb_bounce_slot_cap_[i];
    wb_bounce_slot_cap_[i] = 0;
  }
  wb_bounce_slots_.clear();
  wb_bounce_slot_cap_.clear();
  if (total_freed > 0) account_pinned(-int64_t(total_freed));
}

void HostTransferEngine::release_transient_bounces() noexcept {
  if (h2d_wc_bounce_) {
    const size_t freed = h2d_wc_bounce_bytes_;
    (void)cudaFreeHost(h2d_wc_bounce_);
    h2d_wc_bounce_ = nullptr;
    h2d_wc_bounce_bytes_ = 0;
    account_pinned(-int64_t(freed));
  }
  if (d2h_cached_bounce_) {
    const size_t freed = d2h_cached_bounce_bytes_;
    (void)cudaFreeHost(d2h_cached_bounce_);
    d2h_cached_bounce_ = nullptr;
    d2h_cached_bounce_bytes_ = 0;
    account_pinned(-int64_t(freed));
  }
}

void HostTransferEngine::d2h_ring_worker_loop() {
  try {
    CK(cudaSetDevice(d2h_ring_device_));
  } catch (...) {
    std::function<void(std::exception_ptr)> err_cb;
    std::exception_ptr ep = std::current_exception();
    {
      std::lock_guard<std::mutex> lk(d2h_ring_mu_);
      if (!d2h_ring_err_) d2h_ring_err_ = ep;
      d2h_ring_pending_jobs_.clear();
      d2h_ring_outstanding_ = 0;
      d2h_ring_outstanding_atomic_.store(0, std::memory_order_release);
      err_cb = d2h_ring_on_error_;
    }
    d2h_ring_done_cv_.notify_all();
    if (err_cb) err_cb(ep);
    return;
  }

  struct PendingJob {
    uint64_t jid = 0;
    PageableD2hJob job;
    size_t offset = 0;
  };
  struct JobDoneInfo {
    int object_id = -1;
    size_t bytes = 0;
    std::function<void(int, size_t)> on_job_host_done;
  };
  struct SlotSlice {
    uint64_t jid = 0;
    const uint8_t* dev_src = nullptr;
    uint8_t* pageable_dst = nullptr;
    size_t slot_off = 0;
    size_t bytes = 0;
    bool job_last = false;
    bool seg_last = false;
    size_t seg_idx = 0;
    cudaEvent_t seg_d2h_event = nullptr;
    std::function<void(size_t)> on_seg_d2h_recorded;
  };
  struct SlotState {
    bool busy = false;
    bool d2h_done = false;
    std::vector<SlotSlice> slices;
  };

  uint64_t next_jid = 1;
  std::deque<PendingJob> queue;
  std::unordered_map<uint64_t, JobDoneInfo> done_map;
  SlotState slots[kD2hRingSlots];
  int issue_slot = 0;
  int drain_slot = 0;
  size_t inflight_slots = 0;

  auto complete_job = [&](uint64_t jid) {
    const auto it = done_map.find(jid);
    if (it == done_map.end()) return;
    JobDoneInfo info = std::move(it->second);
    done_map.erase(it);
    if (info.on_job_host_done) info.on_job_host_done(info.object_id, info.bytes);
    {
      std::lock_guard<std::mutex> lk(d2h_ring_mu_);
      if (d2h_ring_outstanding_ > 0) --d2h_ring_outstanding_;
      d2h_ring_outstanding_atomic_.store(d2h_ring_outstanding_, std::memory_order_release);
      if (d2h_ring_outstanding_ == 0) d2h_ring_done_cv_.notify_all();
    }
  };

  for (;;) {
    // 1. Absorb newly queued jobs (block only when completely idle).
    {
      std::unique_lock<std::mutex> lk(d2h_ring_mu_);
      if (inflight_slots == 0 && queue.empty() && d2h_ring_pending_jobs_.empty()) {
        d2h_ring_cv_.wait(lk, [this] { return d2h_ring_stop_ || !d2h_ring_pending_jobs_.empty(); });
        if (d2h_ring_stop_ && d2h_ring_pending_jobs_.empty()) return;
      }
      while (!d2h_ring_pending_jobs_.empty()) {
        PageableD2hJob job = std::move(d2h_ring_pending_jobs_.front());
        d2h_ring_pending_jobs_.pop_front();
        const uint64_t jid = next_jid++;
        done_map.emplace(jid, JobDoneInfo{job.object_id, job.bytes, std::move(job.on_job_host_done)});
        queue.push_back(PendingJob{jid, std::move(job), 0});
      }
    }

    try {
      // Handle leading zero-byte jobs immediately.
      while (!queue.empty() && queue.front().job.bytes == 0) {
        PendingJob pj = std::move(queue.front());
        queue.pop_front();
        if (pj.job.seg_last && pj.job.seg_d2h_event) {
          CK(cudaEventRecord(pj.job.seg_d2h_event, d2h_ring_stream_));
          if (pj.job.on_seg_d2h_recorded) pj.job.on_seg_d2h_recorded(pj.job.seg_idx);
        }
        complete_job(pj.jid);
      }

      // 2. Pack multiple small experts into each full 16 MiB ring slot and coalesce contiguous VRAM D2H runs
      //    so WDDM sees ~16 MiB PCIe Gen5 bursts with 1 event per 16 MiB slot instead of 1 per 1.69 MiB expert.
      while (!queue.empty() && !slots[issue_slot].busy) {
        SlotState& st = slots[issue_slot];
        st.slices.clear();
        size_t used = 0;
        while (!queue.empty() && used < kD2hRingChunkBytes) {
          PendingJob& front = queue.front();
          if (front.job.bytes == 0) {
            if (!st.slices.empty()) break;
            PendingJob pj = std::move(front);
            queue.pop_front();
            if (pj.job.seg_last && pj.job.seg_d2h_event) {
              CK(cudaEventRecord(pj.job.seg_d2h_event, d2h_ring_stream_));
              if (pj.job.on_seg_d2h_recorded) pj.job.on_seg_d2h_recorded(pj.job.seg_idx);
            }
            complete_job(pj.jid);
            continue;
          }
          const size_t rem = front.job.bytes - front.offset;
          const size_t take = std::min(rem, kD2hRingChunkBytes - used);
          const bool is_last = (front.offset + take >= front.job.bytes);
          SlotSlice sl;
          sl.jid = front.jid;
          sl.dev_src = front.job.dev_src + front.offset;
          sl.pageable_dst = front.job.pageable_dst + front.offset;
          sl.slot_off = used;
          sl.bytes = take;
          sl.job_last = is_last;
          if (is_last && front.job.seg_last) {
            sl.seg_last = true;
            sl.seg_idx = front.job.seg_idx;
            sl.seg_d2h_event = front.job.seg_d2h_event;
            sl.on_seg_d2h_recorded = std::move(front.job.on_seg_d2h_recorded);
          }
          st.slices.push_back(std::move(sl));
          used += take;
          front.offset += take;
          if (is_last) queue.pop_front();
        }
        if (st.slices.empty()) break;

        uint8_t* const sbuf = d2h_ring_buf_[issue_slot];
        size_t i = 0;
        while (i < st.slices.size()) {
          const uint8_t* run_src = st.slices[i].dev_src;
          const size_t run_off = st.slices[i].slot_off;
          size_t run_bytes = st.slices[i].bytes;
          size_t j = i + 1;
          while (j < st.slices.size() && !st.slices[j - 1].seg_last && st.slices[j].dev_src == run_src + run_bytes &&
                 st.slices[j].slot_off == run_off + run_bytes) {
            run_bytes += st.slices[j].bytes;
            ++j;
          }
          CK(cudaMemcpyAsync(sbuf + run_off, run_src, run_bytes, cudaMemcpyDeviceToHost, d2h_ring_stream_));
          const SlotSlice& tail = st.slices[j - 1];
          if (tail.seg_last && tail.seg_d2h_event) {
            CK(cudaEventRecord(tail.seg_d2h_event, d2h_ring_stream_));
            if (tail.on_seg_d2h_recorded) tail.on_seg_d2h_recorded(tail.seg_idx);
          }
          i = j;
        }
        CK(cudaEventRecord(d2h_ring_ev_[issue_slot], d2h_ring_stream_));
        st.busy = true;
        st.d2h_done = false;
        ++inflight_slots;
        issue_slot = (issue_slot + 1) % kD2hRingSlots;
      }

      // 3. Non-blocking poll of in-flight slots.
      for (int s = 0; s < kD2hRingSlots; ++s) {
        if (!slots[s].busy || slots[s].d2h_done) continue;
        const cudaError_t q = cudaEventQuery(d2h_ring_ev_[s]);
        if (q == cudaSuccess) {
          slots[s].d2h_done = true;
        } else if (q != cudaErrorNotReady) {
          CK(q);
        }
      }

      // 4. Drain the oldest ready slot into pageable RAM via direct 1-thread coalesced memcpy (zero worker-pool
      //    contention with PLE disk readers or StepExecutor staging workers).
      if (slots[drain_slot].busy && slots[drain_slot].d2h_done) {
        SlotState& st = slots[drain_slot];
        const uint8_t* const sbuf = d2h_ring_buf_[drain_slot];
        size_t i = 0;
        while (i < st.slices.size()) {
          uint8_t* dst = st.slices[i].pageable_dst;
          const size_t off = st.slices[i].slot_off;
          size_t len = st.slices[i].bytes;
          size_t j = i + 1;
          while (j < st.slices.size() && st.slices[j].pageable_dst == dst + len &&
                 st.slices[j].slot_off == off + len) {
            len += st.slices[j].bytes;
            ++j;
          }
          std::memcpy(dst, sbuf + off, len);
          i = j;
        }
        for (const SlotSlice& sl : st.slices) {
          if (sl.job_last) complete_job(sl.jid);
        }
        st.slices.clear();
        st.busy = false;
        st.d2h_done = false;
        --inflight_slots;
        drain_slot = (drain_slot + 1) % kD2hRingSlots;
        continue;
      }

      // 5. Block on the oldest in-flight slot only when no slot is ready yet (typically once per batch).
      if (slots[drain_slot].busy && !slots[drain_slot].d2h_done) {
        CK(cudaEventSynchronize(d2h_ring_ev_[drain_slot]));
        slots[drain_slot].d2h_done = true;
      }
    } catch (...) {
      std::function<void(std::exception_ptr)> err_cb;
      std::exception_ptr ep = std::current_exception();
      (void)cudaStreamSynchronize(d2h_ring_stream_);
      for (int s = 0; s < kD2hRingSlots; ++s) {
        slots[s].slices.clear();
        slots[s].busy = false;
        slots[s].d2h_done = false;
      }
      inflight_slots = 0;
      issue_slot = 0;
      drain_slot = 0;
      queue.clear();
      done_map.clear();
      {
        std::lock_guard<std::mutex> lk(d2h_ring_mu_);
        if (!d2h_ring_err_) d2h_ring_err_ = ep;
        d2h_ring_pending_jobs_.clear();
        d2h_ring_outstanding_ = 0;
        d2h_ring_outstanding_atomic_.store(0, std::memory_order_release);
        err_cb = d2h_ring_on_error_;
      }
      d2h_ring_done_cv_.notify_all();
      if (err_cb) err_cb(ep);
    }
  }
}

void HostTransferEngine::submit_pageable_d2h_batch(int device, std::vector<PageableD2hJob> jobs,
                                                   std::function<void(std::exception_ptr)> on_error) {
  if (jobs.empty()) return;
  {
    std::lock_guard<std::mutex> lk(d2h_ring_mu_);
    for (int s = 0; s < kD2hRingSlots; ++s) {
      if (!d2h_ring_buf_[s]) {
        // Cached pinned staging (cudaHostAllocDefault) — NEVER write-combined (CPU reads from this ring!).
        CK(cudaHostAlloc(reinterpret_cast<void**>(&d2h_ring_buf_[s]), kD2hRingChunkBytes, cudaHostAllocDefault));
        d2h_ring_alloc_bytes_ += kD2hRingChunkBytes;
        account_pinned(int64_t(kD2hRingChunkBytes));
      }
      if (!d2h_ring_ev_[s]) {
        CK(cudaEventCreateWithFlags(&d2h_ring_ev_[s], cudaEventDisableTiming | cudaEventBlockingSync));
      }
    }
    if (!d2h_ring_stream_) {
      CK(cudaStreamCreateWithFlags(&d2h_ring_stream_, cudaStreamNonBlocking));
    }
    d2h_ring_device_ = device;
    d2h_ring_on_error_ = std::move(on_error);
    if (!d2h_ring_running_) {
      d2h_ring_stop_ = false;
      d2h_ring_err_ = nullptr;
      d2h_ring_thread_ = std::thread([this] { d2h_ring_worker_loop(); });
      d2h_ring_running_ = true;
    }
    const size_t n_added = jobs.size();
    for (auto& job : jobs) d2h_ring_pending_jobs_.push_back(std::move(job));
    d2h_ring_outstanding_ += n_added;
    d2h_ring_outstanding_atomic_.store(d2h_ring_outstanding_, std::memory_order_release);
  }
  d2h_ring_cv_.notify_one();
}

void HostTransferEngine::drain_d2h_ring() {
  std::exception_ptr err;
  {
    std::unique_lock<std::mutex> lk(d2h_ring_mu_);
    d2h_ring_done_cv_.wait(lk, [this] { return d2h_ring_outstanding_ == 0; });
    err = d2h_ring_err_;
    d2h_ring_err_ = nullptr;
  }
  if (err) std::rethrow_exception(err);
}

void HostTransferEngine::release_d2h_ring() noexcept {
  std::thread to_join;
  {
    std::lock_guard<std::mutex> lk(d2h_ring_mu_);
    if (d2h_ring_running_) {
      d2h_ring_stop_ = true;
      to_join = std::move(d2h_ring_thread_);
      d2h_ring_running_ = false;
    }
  }
  d2h_ring_cv_.notify_all();
  if (to_join.joinable()) to_join.join();
  std::lock_guard<std::mutex> lk(d2h_ring_mu_);
  d2h_ring_stop_ = false;
  d2h_ring_pending_jobs_.clear();
  d2h_ring_outstanding_ = 0;
  d2h_ring_outstanding_atomic_.store(0, std::memory_order_release);
  d2h_ring_err_ = nullptr;
  d2h_ring_on_error_ = nullptr;
  if (d2h_ring_stream_) {
    (void)cudaStreamSynchronize(d2h_ring_stream_);
    (void)cudaStreamDestroy(d2h_ring_stream_);
    d2h_ring_stream_ = nullptr;
  }
  for (int s = 0; s < kD2hRingSlots; ++s) {
    if (d2h_ring_ev_[s]) {
      (void)cudaEventDestroy(d2h_ring_ev_[s]);
      d2h_ring_ev_[s] = nullptr;
    }
    if (d2h_ring_buf_[s]) {
      (void)cudaFreeHost(d2h_ring_buf_[s]);
      d2h_ring_buf_[s] = nullptr;
    }
  }
  if (d2h_ring_alloc_bytes_ > 0) {
    const size_t freed = d2h_ring_alloc_bytes_;
    d2h_ring_alloc_bytes_ = 0;
    account_pinned(-int64_t(freed));
  }
}

}  // namespace flyx::cuda::paged
