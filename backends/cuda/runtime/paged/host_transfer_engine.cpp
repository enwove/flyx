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
  release_d2h_ring();
  stop_workers();
  release_wb_bounce();
  release_pass_stage_ring();
  release_transient_bounces();
  release_wc_ring();
}

void HostTransferEngine::release_transient_buffers() noexcept {
  release_transient_bounces();
  release_wc_ring();
  release_d2h_ring();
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
  for (int at = 0; at < kOwnPageAddresses; ++at) {
    void* pages = own_pages(page_bytes);
    if (!pages) {
      *answer = cudaErrorMemoryAllocation;
      return nullptr;
    }
    const cudaError_t forced = g_register_fault.take();
    *answer = forced != cudaSuccess ? forced : cuda_register_host(pages, page_bytes, cudaHostRegisterDefault);
    if (*answer == cudaSuccess) {
      std::lock_guard<std::mutex> lk(own_pinned_mu_);
      own_pinned_.push_back({static_cast<uint8_t*>(pages), page_bytes});
      return static_cast<uint8_t*>(pages);
    }
    (void)cudaGetLastError();
    if (!cuda_address_refused(*answer)) {
      free_own_pages(pages, page_bytes);
      return nullptr;
    }
    set_aside_own_pages(pages, page_bytes);  // the address refused: the next pages elsewhere
  }
  own_pages_refused_.store(true, std::memory_order_relaxed);
  return nullptr;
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
      wc_ring_alloc_bytes_ += kWcRingChunkBytes;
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
  wc_ring_alloc_bytes_ = 0;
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

  // The ring's slot count is fixed while this worker runs (submit allocates before starting it; release joins it
  // before freeing).
  int n_slots = 1;
  {
    std::lock_guard<std::mutex> lk(d2h_ring_mu_);
    n_slots = d2h_ring_slots_;
  }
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
      // Zero-slot worker: preserve queue and segment ordering without borrowing a pinned page.
      while (!queue.empty() && (n_slots == 0 || queue.front().job.bytes == 0)) {
        PendingJob pj = std::move(queue.front());
        queue.pop_front();
        if (pj.job.bytes) {
          host_copy::copy_staged<cudaMemcpyDeviceToHost>(pj.job.pageable_dst, pj.job.dev_src, pj.job.bytes,
                                                          d2h_ring_stream_, nullptr, 0, {});
          record_unstaged(d2h_fallback_, pj.job.bytes);
        }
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
        issue_slot = (issue_slot + 1) % n_slots;
      }

      // 3. Non-blocking poll of in-flight slots.
      for (int s = 0; s < n_slots; ++s) {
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
        drain_slot = (drain_slot + 1) % n_slots;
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
        err_cb = d2h_ring_on_error_;
      }
      d2h_ring_done_cv_.notify_all();
      if (err_cb) err_cb(ep);
    }
  }
}

void HostTransferEngine::submit_pageable_d2h_batch(int device, cudaStream_t stream, std::vector<PageableD2hJob> jobs,
                                                   std::function<void(std::exception_ptr)> on_error) {
  if (jobs.empty()) return;
  if (!stream) throw std::invalid_argument("HostTransferEngine::submit_pageable_d2h_batch: no stream for the ring");
  {
    std::lock_guard<std::mutex> lk(d2h_ring_mu_);
    if (!d2h_ring_running_ && d2h_ring_slots_ == 0) {
      // Slot count stays fixed until release joins the worker.
      for (int s = 0; s < kD2hRingSlots; ++s) {
        if (!d2h_ring_ev_[s]) {
          CK(cudaEventCreateWithFlags(&d2h_ring_ev_[s], cudaEventDisableTiming | cudaEventBlockingSync));
        }
        // Cached pinned staging (cudaHostAllocDefault) — NEVER write-combined (CPU reads from this ring!).
        StagingFallback why = StagingFallback::pin_limit;
        d2h_ring_buf_[s] = alloc_pinned(kD2hRingChunkBytes, /*write_combined=*/false, PinUse::transient, &why);
        if (!d2h_ring_buf_[s]) {
          d2h_fallback_ = why;
          break;
        }
        d2h_ring_alloc_bytes_ += kD2hRingChunkBytes;
        d2h_ring_slots_ = s + 1;
      }
    }
    if (d2h_ring_running_ && d2h_ring_stream_ != stream)
      throw std::logic_error("HostTransferEngine::submit_pageable_d2h_batch: the running ring is on another stream");
    d2h_ring_stream_ = stream;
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
  d2h_ring_err_ = nullptr;
  d2h_ring_on_error_ = nullptr;
  if (d2h_ring_stream_) {
    (void)cudaStreamSynchronize(d2h_ring_stream_);  // the caller's lane: drained, never destroyed here
    d2h_ring_stream_ = nullptr;
  }
  for (int s = 0; s < kD2hRingSlots; ++s) {
    if (d2h_ring_ev_[s]) {
      (void)cudaEventDestroy(d2h_ring_ev_[s]);
      d2h_ring_ev_[s] = nullptr;
    }
    if (d2h_ring_buf_[s]) {
      // The worker has been joined and the stream synchronized: no DMA reads or writes the slot.
      free_pinned(d2h_ring_buf_[s], kD2hRingChunkBytes, PinUse::transient);
      d2h_ring_buf_[s] = nullptr;
    }
  }
  d2h_ring_alloc_bytes_ = 0;
  d2h_ring_slots_ = 0;
}

}  // namespace flyx::cuda::paged
