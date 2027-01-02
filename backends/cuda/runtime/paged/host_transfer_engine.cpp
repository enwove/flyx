// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/host_transfer_engine.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/commit_room.h"
#include "backends/cuda/runtime/cuda_alloc.h"
#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/own_pages.h"
#include "backends/cuda/runtime/paged/host_copy.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define FLYX_HAS_X86_SFENCE 1
#else
#define FLYX_HAS_X86_SFENCE 0
#endif

namespace flyx::cuda::paged {

HostTransferEngine::HostTransferEngine(BytesCallback on_pinned_bytes, bool use_write_combined)
    : on_pinned_bytes_(std::move(on_pinned_bytes)), use_write_combined_(use_write_combined) {
  // The processors this process may run on (a container's cpuset, not the machine's), one worker for every four of
  // them: the 2 to 4 of a desktop as before, up to 16 on a server whose memory has the channels for them.
  n_workers_ = size_t(host_copy_threads(process_cpus()));
}

HostTransferEngine::~HostTransferEngine() {
  d2h_ring_.release();
  stop_workers();
  release_wb_bounce();
  release_pass_stage_ring();
  release_transient_bounces();
  release_wc_ring();
}

void HostTransferEngine::release_transient_buffers() noexcept {
  release_transient_bounces();
  release_wc_ring();
  d2h_ring_.release();
  release_wb_bounce();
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
  // Buffers are allocated and freed from several threads (a lease on any, the D2H ring's worker, the executor).
  if (delta > 0) {
    accounted_pinned_bytes_.fetch_add(size_t(delta), std::memory_order_relaxed);
  } else {
    const size_t sub = size_t(-delta);
    size_t cur = accounted_pinned_bytes_.load(std::memory_order_relaxed);
    while (!accounted_pinned_bytes_.compare_exchange_weak(cur, cur >= sub ? cur - sub : 0,
                                                          std::memory_order_relaxed)) {
    }
  }
  if (on_pinned_bytes_) {
    try {
      on_pinned_bytes_(delta);
    } catch (...) {
    }
  }
}

void HostTransferEngine::set_transient_pin_limit(size_t bytes) noexcept {
  transient_budget_.set_limit(bytes);
  // Under a new limit, ask the driver again for the ring slots and the own pages it refused before.
  wc_alloc_refused_.store(false, std::memory_order_relaxed);
  own_pages_refused_.store(false, std::memory_order_relaxed);
}

namespace {

// A driver call's answer forced by a test: `error` for the next `left` calls.
struct DriverFault {
  std::atomic<int> error{0};
  std::atomic<int> left{0};
  void set(int e, int count) {
    error.store(e, std::memory_order_relaxed);
    left.store(count, std::memory_order_relaxed);
  }
  // The forced answer while calls of it are left, else success: the driver is asked.
  cudaError_t take() {
    int n = left.load(std::memory_order_relaxed);
    while (n > 0 && !left.compare_exchange_weak(n, n - 1, std::memory_order_relaxed)) {
    }
    return n > 0 ? cudaError_t(error.load(std::memory_order_relaxed)) : cudaSuccess;
  }
};
DriverFault g_alloc_fault;
DriverFault g_register_fault;

cudaError_t driver_alloc(uint8_t** ptr, size_t bytes, unsigned flags) {
  const cudaError_t forced = g_alloc_fault.take();
  return forced != cudaSuccess ? forced : cuda_alloc_pinned(ptr, bytes, flags);
}

}  // namespace

void HostTransferEngine::pinned_alloc_fault_for_test(int error, int count) { g_alloc_fault.set(error, count); }
void HostTransferEngine::host_register_fault_for_test(int error, int count) { g_register_fault.set(error, count); }

size_t HostTransferEngine::own_pinned_buffers_for_test() {
  std::lock_guard<std::mutex> lk(own_pinned_mu_);
  return own_pinned_.size();
}

uint8_t* HostTransferEngine::register_own_pages(size_t bytes, cudaError_t* answer) {
  // Whole pages: a range the driver locks is made of them.
  const size_t page_bytes = vmm::round_up(bytes, size_t(4096));
  const auto lock = [&](void* pages) {
    const cudaError_t forced = g_register_fault.take();
    return forced != cudaSuccess ? forced : cuda_register_host(pages, page_bytes, cudaHostRegisterDefault);
  };
  auto* pages = static_cast<uint8_t*>(locked_own_pages(page_bytes, lock, answer));
  if (pages) {
    std::lock_guard<std::mutex> lk(own_pinned_mu_);
    own_pinned_.push_back({pages, page_bytes});
  } else if (cuda_address_refused(*answer)) {
    own_pages_refused_.store(true, std::memory_order_relaxed);
  }
  return pages;
}

uint8_t* HostTransferEngine::alloc_pinned(size_t bytes, bool write_combined, PinUse use, StagingFallback* why) {
  if (bytes == 0) return nullptr;
  const bool budgeted = use != PinUse::planned;
  if (budgeted && !transient_budget_.try_reserve(bytes)) {
    if (why) *why = StagingFallback::pin_limit;
    return nullptr;
  }
  // A planned buffer is a pass's staging ring, up to gigabytes: the page file grown for it first (commit_room.h),
  // since an allocation the driver refuses while the file grows leaves its next ones refused as already mapped.
  if (use == PinUse::planned && !ensure_commit_headroom(bytes)) {
    staging_counter_.pin_alloc_failure();
    throw OutOfHostMemory("HostTransferEngine: a prompt pass's staging ring (" + std::to_string(bytes) +
                          " B of page-locked host memory) could not be committed (system commit limit reached)");
  }
  uint8_t* ptr = nullptr;
  const unsigned int flags = write_combined ? wc_alloc_flags() : cudaHostAllocDefault;
  cudaError_t err = driver_alloc(&ptr, bytes, flags);
  if (err == cudaErrorMemoryAllocation && flags != cudaHostAllocDefault) {
    (void)cudaGetLastError();
    ptr = nullptr;
    err = driver_alloc(&ptr, bytes, cudaHostAllocDefault);
  }
  const cudaError_t alloc_err = err;
  const bool own_pages_tried = cuda_address_refused(alloc_err) && !own_pages_refused_.load(std::memory_order_relaxed);
  if (own_pages_tried) {
    // The driver refused the address it picked, not the memory, and a retry meets the same answer (own_pages.h).
    (void)cudaGetLastError();
    ptr = register_own_pages(bytes, &err);
  }
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    if (budgeted) transient_budget_.release(bytes);
    if (err != cudaErrorMemoryAllocation && !cuda_address_refused(err)) CK(err);
    if (err == cudaErrorMemoryAllocation) staging_counter_.pin_alloc_failure();
    if (use != PinUse::planned) {
      if (why) *why = StagingFallback::pin_alloc_failed;
      return nullptr;
    }
    // Page-locked host memory refused: the host's refusal, not the device's.
    throw OutOfHostMemory("HostTransferEngine: a prompt pass's staging ring (" + std::to_string(bytes) +
                          " B of page-locked host memory) was refused: allocated, " + cuda_refusal(alloc_err) +
                          (own_pages_tried ? "; registered, " + cuda_refusal(err) : std::string()));
  }
  account_pinned(int64_t(bytes));
  return ptr;
}

void HostTransferEngine::free_pinned(uint8_t* ptr, size_t bytes, PinUse use) noexcept {
  if (!ptr) return;
  size_t own_bytes = 0;
  {
    std::lock_guard<std::mutex> lk(own_pinned_mu_);
    const auto it = std::find_if(own_pinned_.begin(), own_pinned_.end(), [&](const auto& b) { return b.first == ptr; });
    if (it != own_pinned_.end()) {
      own_bytes = it->second;
      own_pinned_.erase(it);
    }
  }
  if (own_bytes > 0) {
    (void)cudaHostUnregister(ptr);
    free_own_pages(ptr, own_bytes);
  } else {
    (void)cudaFreeHost(ptr);
  }
  if (bytes > 0) account_pinned(-int64_t(bytes));
  if (use != PinUse::planned) transient_budget_.release(bytes);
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
          const HostCopySpan& sp = st->spans[idx];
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

void HostTransferEngine::parallel_memcpy_batch(const HostCopySpan* spans, size_t count, size_t max_stripes) {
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
    const HostCopySpan& sp = spans[idx];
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
  // The caller (StepExecutor) has retired every DMA and host copy that used the old ring.
  release_pass_stage_ring();
  const auto t0 = std::chrono::steady_clock::now();
  uint8_t* ptr = alloc_pinned(bytes, /*write_combined=*/true, PinUse::planned);
  if (out_alloc_ms) {
    *out_alloc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
  pass_stage_buf_ = ptr;
  pass_stage_bytes_ = bytes;
  return pass_stage_buf_;
}

void HostTransferEngine::release_pass_stage_ring() noexcept {
  if (!pass_stage_buf_) return;
  free_pinned(pass_stage_buf_, pass_stage_bytes_, PinUse::planned);
  pass_stage_buf_ = nullptr;
  pass_stage_bytes_ = 0;
}

int HostTransferEngine::ensure_wc_ring_locked(StagingFallback* why) {
  int n = wc_slots_.load(std::memory_order_relaxed);
  if (n < kWcRingSlots && !wc_alloc_refused_.load(std::memory_order_relaxed)) {
    for (int s = n; s < kWcRingSlots; ++s) {
      if (!wc_done_[s]) CK(cudaEventCreateWithFlags(&wc_done_[s], cudaEventDisableTiming));
      StagingFallback r = StagingFallback::pin_limit;
      uint8_t* buf = alloc_pinned(kWcRingChunkBytes, /*write_combined=*/true, PinUse::transient, &r);
      if (!buf) {
        if (r == StagingFallback::pin_alloc_failed) wc_alloc_refused_.store(true, std::memory_order_relaxed);
        if (why) *why = r;
        break;
      }
      wc_buf_[s] = buf;
      wc_pending_[s] = false;
      n = s + 1;
      wc_slots_.store(n, std::memory_order_relaxed);
    }
  } else if (n == 0 && why) {
    *why = StagingFallback::pin_alloc_failed;
  }
  return n;
}

void HostTransferEngine::ensure_wc_ring() {
  // Best effort (a warm-up): a ring the budget or the driver keeps short serves with the slots it has.
  std::lock_guard<std::mutex> lk(wc_ring_mu_);
  (void)ensure_wc_ring_locked();
}

void HostTransferEngine::copy_pageable_h2d(uint8_t* dev_dst, const uint8_t* host_src, size_t bytes,
                                           cudaStream_t stream, bool parallel,
                                           const std::function<bool()>& before_chunk, size_t max_stripes) {
  if (bytes == 0) return;
  if (!dev_dst || !host_src) {
    throw std::logic_error("HostTransferEngine::copy_pageable_h2d: null device or host pointer");
  }
  std::unique_lock<std::mutex> lk(wc_ring_mu_);
  const int n_slots = ensure_wc_ring_locked();
  if (n_slots > 0) {
    copy_pageable_h2d_locked(dev_dst, host_src, bytes, stream, parallel, before_chunk, max_stripes, n_slots);
    return;
  }
  lk.unlock();  // no ring state to guard: let other copies try the ring meanwhile
  copy_pageable_h2d_fallback(dev_dst, host_src, bytes, stream, before_chunk);
}

bool HostTransferEngine::try_copy_pageable_h2d(uint8_t* dev_dst, const uint8_t* host_src, size_t bytes,
                                               cudaStream_t stream) {
  if (bytes == 0) return true;
  if (!dev_dst || !host_src) {
    throw std::logic_error("HostTransferEngine::try_copy_pageable_h2d: null device or host pointer");
  }
  std::unique_lock<std::mutex> lk(wc_ring_mu_, std::try_to_lock);
  if (!lk.owns_lock()) {
    record_ring_redirect(bytes);
    return false;
  }
  const int n_slots = ensure_wc_ring_locked();
  if (n_slots == 0) {
    record_ring_redirect(bytes);
    return false;  // slots the budget admits later serve the next copy
  }
  copy_pageable_h2d_locked(dev_dst, host_src, bytes, stream, /*parallel=*/true, {}, 0, n_slots);
  return true;
}

void HostTransferEngine::copy_pageable_h2d_fallback(uint8_t* dev_dst, const uint8_t* host_src, size_t bytes,
                                                    cudaStream_t stream, const std::function<bool()>& before_chunk) {
  record_ring_redirect(bytes);
  const StagingLease lease = lease_staging(bytes);
  const HostMemcpyFn stripe_copy = [this](uint8_t* d, const uint8_t* s, size_t n) {
    parallel_memcpy(d, s, n, /*dst_write_combined=*/false);
  };
  // Chunked so before_chunk (tail preload's cancel / yield) is asked as often as with the ring.
  const size_t chunk_cap = lease ? std::max(lease.bytes(), kWcRingChunkBytes) : kWcRingChunkBytes;
  for (size_t off = 0; off < bytes;) {
    if (before_chunk && !before_chunk()) return;
    const size_t n = std::min(bytes - off, chunk_cap);
    if (lease) {
      // Finished at return: the lease's halves are reused only after their DMA completed.
      (void)host_copy::copy_staged<cudaMemcpyHostToDevice>(dev_dst + off, host_src + off, n, stream, lease.data(),
                                                           lease.bytes(), stripe_copy);
    } else {
      // The driver's pageable path: the source is consumed when the call returns, as with the ring.
      CK(cudaMemcpyAsync(dev_dst + off, host_src + off, n, cudaMemcpyHostToDevice, stream));
      record_unstaged(lease.fallback_reason(), n);
    }
    off += n;
  }
}

void HostTransferEngine::copy_pageable_h2d_locked(uint8_t* dev_dst, const uint8_t* host_src, size_t bytes,
                                                  cudaStream_t stream, bool parallel,
                                                  const std::function<bool()>& before_chunk, size_t max_stripes,
                                                  int n_slots) {
  size_t off = 0;
  while (off < bytes) {
    if (before_chunk && !before_chunk()) return;
    const int slot = wc_next_slot_ % n_slots;
    if (wc_pending_[slot]) {
      // A slot is overwritten only after the DMA that read it, whichever stream queued it, has completed.
      const cudaError_t q = cudaEventQuery(wc_done_[slot]);
      if (q == cudaErrorNotReady) {
        staging_counter_.ring_slot_wait();
        CK(cudaEventSynchronize(wc_done_[slot]));
      } else {
        CK(q);
      }
      wc_pending_[slot] = false;
    }
    const size_t chunk = std::min(bytes - off, kWcRingChunkBytes);
    if (parallel) {
      // DDR5 contention backoff (Design C): when other ring slots have active H2D DMA in flight, 1-thread WC copy
      // saturates pipelined DDR5 without colliding with the PCIe root complex (4-thread contention drops GPU DMA),
      // unless the machine's DDR envelope keeps the GPU's reads at their rate beside more threads.
      bool dma_inflight = false;
      for (int s = 0; s < n_slots; ++s) {
        if (wc_pending_[s]) {
          dma_inflight = true;
          break;
        }
      }
      const size_t beside = stripes_beside_dma();
      const size_t eff_stripes = (max_stripes > 0) ? max_stripes
                                 : dma_inflight    ? (beside > kContendedStripes ? beside : size_t(1))
                                                   : size_t(0);
      parallel_memcpy(wc_buf_[slot], host_src + off, chunk, /*dst_write_combined=*/true, eff_stripes);
    } else {
      std::memcpy(wc_buf_[slot], host_src + off, chunk);
      if (use_write_combined_) wc_store_fence();
    }
    CK(cudaMemcpyAsync(dev_dst + off, wc_buf_[slot], chunk, cudaMemcpyHostToDevice, stream));
    try {
      CK(cudaEventRecord(wc_done_[slot], stream));
    } catch (...) {
      // The copy was submitted but there is no event guarding this slot.
      (void)cudaStreamSynchronize(stream);
      throw;
    }
    wc_pending_[slot] = true;
    wc_next_slot_ = (slot + 1) % n_slots;
    off += chunk;
  }
}

void HostTransferEngine::clear_wc_ring_pending() noexcept {
  std::lock_guard<std::mutex> lk(wc_ring_mu_);
  for (int s = 0; s < kWcRingSlots; ++s) {
    // cudaErrorNotReady is not sticky; any real error surfaces on the next copy's event synchronize.
    if (wc_pending_[s] && cudaEventQuery(wc_done_[s]) == cudaSuccess) wc_pending_[s] = false;
  }
}

void HostTransferEngine::release_wc_ring() noexcept {
  std::lock_guard<std::mutex> lk(wc_ring_mu_);
  for (int s = 0; s < kWcRingSlots; ++s) {
    if (wc_done_[s]) {
      // Never free a slot a queued DMA still reads.
      if (wc_pending_[s]) (void)cudaEventSynchronize(wc_done_[s]);
      (void)cudaEventDestroy(wc_done_[s]);
      wc_done_[s] = nullptr;
    }
    if (wc_buf_[s]) {
      free_pinned(wc_buf_[s], kWcRingChunkBytes, PinUse::transient);
      wc_buf_[s] = nullptr;
    }
    wc_pending_[s] = false;
  }
  wc_next_slot_ = 0;
  wc_slots_.store(0, std::memory_order_relaxed);
  wc_alloc_refused_.store(false, std::memory_order_relaxed);
}

uint8_t* HostTransferEngine::ensure_wb_bounce_slot(size_t slot, size_t need_bytes) {
  if (need_bytes == 0) return nullptr;
  std::lock_guard<std::mutex> lk(wb_bounce_mu_);
  if (slot >= wb_bounce_slots_.size()) {
    wb_bounce_slots_.resize(slot + 1, nullptr);
    wb_bounce_slot_cap_.resize(slot + 1, 0);
  }
  const size_t aligned = (need_bytes + 4095u) & ~size_t(4095u);
  if (wb_bounce_slots_[slot] && wb_bounce_slot_cap_[slot] >= aligned) return wb_bounce_slots_[slot];
  if (wb_bounce_slots_[slot]) {
    // Free first so a grow never holds both blocks pinned (the caller retired this slot's write-back).
    free_pinned(wb_bounce_slots_[slot], wb_bounce_slot_cap_[slot], PinUse::transient);
    wb_bounce_slots_[slot] = nullptr;
    wb_bounce_slot_cap_[slot] = 0;
  }
  // Write-back bounce is read by CPU -> MUST remain cached (cudaHostAllocDefault).
  StagingFallback why = StagingFallback::pin_limit;
  uint8_t* ptr = alloc_pinned(aligned, /*write_combined=*/false, PinUse::transient, &why);
  if (!ptr) {
    throw OutOfHostMemory(std::string("HostTransferEngine::ensure_wb_bounce_slot(") + std::to_string(aligned) +
                          "): " + staging_fallback_name(why));
  }
  wb_bounce_slots_[slot] = ptr;
  wb_bounce_slot_cap_[slot] = aligned;
  return ptr;
}

void HostTransferEngine::release_wb_bounce() noexcept {
  std::lock_guard<std::mutex> lk(wb_bounce_mu_);
  for (size_t i = 0; i < wb_bounce_slots_.size(); ++i) {
    free_pinned(wb_bounce_slots_[i], wb_bounce_slot_cap_[i], PinUse::transient);
    wb_bounce_slots_[i] = nullptr;
    wb_bounce_slot_cap_[i] = 0;
  }
  wb_bounce_slots_.clear();
  wb_bounce_slot_cap_.clear();
}

HostTransferEngine::StagingLease HostTransferEngine::lease_staging(size_t want_bytes) {
  uint64_t waited_ns = 0;
  const LeaseGate::Result got =
      staging_gate_.acquire(std::chrono::duration_cast<std::chrono::nanoseconds>(kLeaseWaitBound), &waited_ns);
  if (waited_ns > 0) staging_counter_.lease_wait(waited_ns);
  if (got == LeaseGate::Result::reentrant) return StagingLease(StagingFallback::lease_reentrant);
  if (got == LeaseGate::Result::timed_out) return StagingLease(StagingFallback::lease_contended);
  // The gate is held from here: hand it to the lease, or release it before returning an empty one.
  StagingFallback why = StagingFallback::pin_limit;
  try {
    const size_t target = std::clamp(vmm::round_up(std::max<size_t>(want_bytes, 1), 4096), kStagingMinBytes,
                                     kStagingMaxBytes);
    const size_t have = staging_bytes_.load(std::memory_order_relaxed);
    if (have < target) {
      // What the budget admits once the current block is given back; keep the current block when that is no more.
      const size_t room = transient_budget_.headroom();
      const size_t fit = have + room >= have ? have + room : TransientPinBudget::kUnlimited;
      const size_t grow_to = std::min(target, fit & ~size_t(4095));
      if (grow_to > have && grow_to >= kStagingMinBytes) {
        // Free first so a grow never holds both blocks pinned; on failure halve down to kStagingMinBytes.
        if (staging_buf_) {
          const size_t old = staging_bytes_.exchange(0, std::memory_order_relaxed);
          free_pinned(staging_buf_, old, PinUse::transient);
          staging_buf_ = nullptr;
        }
        for (size_t try_bytes = grow_to;;) {
          // Cached (never write-combined): the CPU reads staged D2H bytes back out of this buffer.
          uint8_t* ptr = alloc_pinned(try_bytes, /*write_combined=*/false, PinUse::transient, &why);
          if (ptr) {
            staging_buf_ = ptr;
            staging_bytes_.store(try_bytes, std::memory_order_relaxed);
            break;
          }
          if (try_bytes <= kStagingMinBytes) break;
          try_bytes = std::max(kStagingMinBytes, vmm::round_up(try_bytes / 2u, 4096));
        }
      } else if (!staging_buf_) {
        why = StagingFallback::pin_limit;
      }
    }
  } catch (...) {
    staging_gate_.release();
    throw;
  }
  if (!staging_buf_) {
    staging_gate_.release();
    return StagingLease(why);
  }
  return StagingLease(&staging_gate_, staging_buf_, staging_bytes_.load(std::memory_order_relaxed));
}

void HostTransferEngine::release_transient_bounces() noexcept {
  // The lease's own holder cannot free the buffer it is using; it keeps it until its lease ends.
  LeaseGate::Result got = LeaseGate::Result::timed_out;
  try {
    got = staging_gate_.acquire(LeaseGate::kForever);
  } catch (...) {
    return;
  }
  if (got != LeaseGate::Result::acquired) return;
  if (staging_buf_) {
    const size_t freed = staging_bytes_.exchange(0, std::memory_order_relaxed);
    free_pinned(staging_buf_, freed, PinUse::transient);
    staging_buf_ = nullptr;
  }
  staging_gate_.release();
}

}  // namespace flyx::cuda::paged
