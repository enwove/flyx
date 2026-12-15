// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unified host<->GPU transfer engine for the paged runtime:
//   - H2D staging path (cudaHostAllocDefault by default; opt-in cudaHostAllocWriteCombined via ctor flag):
//       Defaulting to cached pinned memory avoids OS/WDDM PAT write-combining attribute flips (WBINVD + cross-core
//       TLB shootdowns, 4-6x slower on large cold allocations), matches HardwareProbeRegistry's host_pin_alloc_bpms
//       probe, and sustains full PCIe H2D DMA and staging bandwidth.
//       1) Contiguous pass staging ring (StepExecutor pageable -> GPU streaming pipeline), borrowable ONLY by H2D.
//       2) Shared 4 x 16 MiB pipelined H2D ring (bind_weights resident populate, tail preload, decode pageable
//          expert staging, PagedRuntime Step C, and SparseKvFetcher pageable KV block staging).
//       3) Transient H2D bounce buffer for PhaseTransitionExecutor when the pass staging ring is absent/busy.
//   - Cached D2H path (cudaHostAllocDefault, NEVER write-combined — CPU reads from these buffers):
//       1) Per-slot async write-back cached bounce buffers (StepExecutor end_step pageable write-back).
//       2) Transient D2H cached bounce buffer (PagedRuntime retirement, relocation, and seesaw deadlock breaker).
//   - Single unified striped memcpy worker pool (`clamp(hw/4, 2, 4)` threads) shared across async staging tasks
//     and synchronous `parallel_memcpy` calls, eliminating duplicate thread pools and supporting per-task stripe caps.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace flyx::cuda::paged {

class HostTransferEngine {
 public:
  using BytesCallback = std::function<void(int64_t)>;

  static constexpr int kWcRingSlots = 4;
  static constexpr size_t kWcRingChunkBytes = size_t(16) << 20;
  static constexpr int kD2hRingSlots = 4;
  static constexpr size_t kD2hRingChunkBytes = size_t(16) << 20;
  static constexpr size_t kParallelThreshold = size_t(4) << 20;

  // One asynchronous pageable D2H eviction job driven through the 4 x 16 MiB cached D2H ring.
  struct PageableD2hJob {
    int object_id = -1;
    size_t seg_idx = 0;
    const uint8_t* dev_src = nullptr;
    uint8_t* pageable_dst = nullptr;
    size_t bytes = 0;
    bool seg_last = false;
    cudaEvent_t seg_d2h_event = nullptr;
    std::function<void(size_t seg_idx)> on_seg_d2h_recorded;
    std::function<void(int object_id, size_t bytes)> on_job_host_done;
  };

  // Async striped copy descriptor submitted by StepExecutor's pageable staging queue.
  // The engine splits [0, bytes) into `n_stripes` 4 KiB-aligned slices across its worker pool and invokes
  // `on_complete(t0_ns, t1_ns, dur_ns)` once when the final stripe completes.
  struct AsyncCopyTask {
    const uint8_t* src = nullptr;
    uint8_t* dst = nullptr;
    size_t bytes = 0;
    size_t n_stripes = 1;
    bool dst_write_combined = true;
    std::chrono::steady_clock::time_point time_origin{};
    std::atomic<size_t> remaining{1};
    std::atomic<int64_t> first_start_ns{0};
    std::function<void(int64_t t0_ns, int64_t t1_ns, uint64_t dur_ns)> on_complete;
  };

  explicit HostTransferEngine(BytesCallback on_pinned_bytes = {}, bool use_write_combined = false);
  HostTransferEngine(const HostTransferEngine&) = delete;
  HostTransferEngine& operator=(const HostTransferEngine&) = delete;
  ~HostTransferEngine();

  void set_pinned_bytes_callback(BytesCallback cb) { on_pinned_bytes_ = std::move(cb); }
  bool write_combined_enabled() const noexcept { return use_write_combined_; }

  // Flush CPU Write-Combining buffers to global visibility before signalling completion or issuing GPU H2D DMA.
  static void wc_store_fence() noexcept;

  // --- Unified striped memcpy worker pool ---
  size_t worker_count() const noexcept { return n_workers_; }
  void ensure_workers();
  void stop_workers() noexcept;

  // Cap maximum concurrent async copy worker threads active on host DDR simultaneously (0 = uncapped = worker_count()).
  // Prevents N separate 1-stripe tasks from waking all workers at once and collapsing concurrent PCIe DMA on DDR5.
  void set_async_concurrency_limit(size_t limit) noexcept;
  size_t async_concurrency_limit() const noexcept;
  // Submit an asynchronous striped copy to the worker pool (thread-safe).
  void submit_async_copy(std::shared_ptr<AsyncCopyTask> task);

  // Synchronous striped memcpy: caller runs stripe 0 while worker threads execute stripes 1..n-1.
  // `max_stripes == 0` uses all `worker_count()` stripes above `kParallelThreshold`; pass 1 for single-threaded.
  void parallel_memcpy(uint8_t* dst, const uint8_t* src, size_t bytes, bool dst_write_combined,
                       size_t max_stripes = 0);

  struct CopySpan {
    uint8_t* dst = nullptr;
    const uint8_t* src = nullptr;
    size_t bytes = 0;
  };
  // Synchronous work-stealing memcpy across a batch of independent (dst, src, bytes) spans with a single wakeup.
  void parallel_memcpy_batch(const CopySpan* spans, size_t count, size_t max_stripes = 0);

  // --- Write-Combined H2D Buffers (CPU-write-only -> GPU DMA ONLY; NEVER pass to D2H!) ---
  // 1) Contiguous pass staging ring (owned here, driven by StepExecutor).
  uint8_t* allocate_pass_stage_ring(size_t bytes, double* out_alloc_ms = nullptr);
  void release_pass_stage_ring() noexcept;
  uint8_t* pass_stage_buf() const noexcept { return pass_stage_buf_; }
  size_t pass_stage_bytes() const noexcept { return pass_stage_bytes_; }

  // 2) Shared 4 x 16 MiB pipelined WC H2D ring (thread-safe across main thread and tail_preload).
  void ensure_wc_ring();
  // Copy `bytes` from pageable `host_src` to device `dev_dst` on `stream` via the 4 x 16 MiB WC ring.
  // If `before_chunk` is set and returns false before a chunk, stops early cleanly (used by tail_preload cancel/yield).
  void copy_pageable_h2d(uint8_t* dev_dst, const uint8_t* host_src, size_t bytes, cudaStream_t stream,
                         bool parallel = true, const std::function<bool()>& before_chunk = {},
                         size_t max_stripes = 0);
  // Clear pending slot events after caller has synchronized the stream(s) that used `copy_pageable_h2d`.
  void clear_wc_ring_pending() noexcept;
  void release_wc_ring() noexcept;

  // 3) Transient WC H2D bounce (may borrow idle `pass_stage_buf_` when `can_borrow_stage_buf` is true).
  uint8_t* acquire_h2d_wc_bounce(size_t want_bytes, size_t* out_bytes, size_t gran, bool can_borrow_stage_buf,
                                 const std::function<void()>& on_oom_trim = {});
  size_t h2d_wc_bounce_bytes() const noexcept { return h2d_wc_bounce_bytes_; }

  // --- Cached D2H Buffers (cudaHostAllocDefault, NEVER write-combined — safe for CPU reads!) ---
  // 1) Transient D2H cached bounce (NEVER borrows WC `pass_stage_buf_`).
  uint8_t* acquire_d2h_cached_bounce(size_t want_bytes, size_t* out_bytes, size_t gran,
                                     const std::function<void()>& on_oom_trim = {});
  // Exact-size cached bounce (honors test `bounce_bytes_override` strictly).
  uint8_t* acquire_exact_cached_bounce(size_t exact_bytes);
  size_t d2h_cached_bounce_bytes() const noexcept { return d2h_cached_bounce_bytes_; }

  // 2) Per-slot async write-back cached bounce buffers (StepExecutor end_step pageable D2H).
  uint8_t* ensure_wb_bounce_slot(size_t slot, size_t need_bytes);
  uint8_t* wb_bounce_slot(size_t slot) const noexcept {
    return slot < wb_bounce_slots_.size() ? wb_bounce_slots_[slot] : nullptr;
  }
  void release_wb_bounce() noexcept;

  // 3) Async 4 x 16 MiB cached D2H ring for direct eviction to PageablePool (Decision 3, cudaHostAllocDefault).
  void submit_pageable_d2h_batch(int device, std::vector<PageableD2hJob> jobs,
                                 std::function<void(std::exception_ptr)> on_error = {});
  void drain_d2h_ring();
  bool d2h_ring_busy() const noexcept { return d2h_ring_outstanding_atomic_.load(std::memory_order_acquire) > 0; }
  size_t d2h_ring_bytes() const noexcept { return d2h_ring_alloc_bytes_; }
  void release_d2h_ring() noexcept;

  // Release transient H2D/D2H bounce buffers (does not touch pass_stage_buf_ or wc_ring_).
  void release_transient_bounces() noexcept;
  size_t transient_bounce_bytes() const noexcept { return h2d_wc_bounce_bytes_ + d2h_cached_bounce_bytes_; }
  size_t total_accounted_pinned_bytes() const noexcept { return accounted_pinned_bytes_; }

 private:
  struct SyncCopyState {
    uint8_t* dst = nullptr;
    const uint8_t* src = nullptr;
    size_t bytes = 0;
    size_t n_stripes = 1;
    bool dst_write_combined = false;
    const CopySpan* spans = nullptr;
    size_t span_count = 0;
    std::atomic<size_t> next_span{0};
    std::mutex mu;
    std::condition_variable done_cv;
    size_t remaining = 0;
  };

  struct WorkItem {
    std::shared_ptr<AsyncCopyTask> async_task;
    SyncCopyState* sync_task = nullptr;
    size_t stripe = 0;
  };

  unsigned int wc_alloc_flags() const noexcept {
    return use_write_combined_ ? cudaHostAllocWriteCombined : cudaHostAllocDefault;
  }
  void account_pinned(int64_t delta) noexcept;
  void worker_loop();
  void d2h_ring_worker_loop();
  static void run_stripe_copy(uint8_t* dst, const uint8_t* src, size_t bytes, size_t stripe, size_t n_stripes,
                              bool dst_write_combined) noexcept;

  BytesCallback on_pinned_bytes_;
  bool use_write_combined_ = false;
  size_t accounted_pinned_bytes_ = 0;

  // Unified striped memcpy worker pool.
  size_t n_workers_ = 2;
  std::mutex pool_mu_;
  std::condition_variable pool_cv_;
  std::vector<std::thread> workers_;
  std::queue<WorkItem> work_queue_;
  size_t async_active_workers_ = 0;
  size_t async_concurrency_limit_ = 0;  // 0 = uncapped (n_workers_)
  bool pool_running_ = false;
  bool pool_stop_ = false;

  // Write-Combined pass staging ring (StepExecutor).
  uint8_t* pass_stage_buf_ = nullptr;
  size_t pass_stage_bytes_ = 0;

  // Shared 4 x 16 MiB Write-Combined pipelined H2D ring.
  std::mutex wc_ring_mu_;
  uint8_t* wc_buf_[kWcRingSlots] = {nullptr, nullptr, nullptr, nullptr};
  cudaEvent_t wc_done_[kWcRingSlots] = {nullptr, nullptr, nullptr, nullptr};
  bool wc_pending_[kWcRingSlots] = {false, false, false, false};
  int wc_next_slot_ = 0;
  size_t wc_ring_alloc_bytes_ = 0;

  // Transient H2D WC bounce & D2H cached bounce (strictly separated).
  uint8_t* h2d_wc_bounce_ = nullptr;
  size_t h2d_wc_bounce_bytes_ = 0;
  uint8_t* d2h_cached_bounce_ = nullptr;
  size_t d2h_cached_bounce_bytes_ = 0;

  // Per-slot cached write-back bounce buffers (StepExecutor).
  std::vector<uint8_t*> wb_bounce_slots_;
  std::vector<size_t> wb_bounce_slot_cap_;

  // Async 4 x 16 MiB cached D2H ring (cudaHostAllocDefault, NEVER WC).
  std::mutex d2h_ring_mu_;
  std::condition_variable d2h_ring_cv_;
  std::condition_variable d2h_ring_done_cv_;
  uint8_t* d2h_ring_buf_[kD2hRingSlots] = {nullptr, nullptr, nullptr, nullptr};
  cudaEvent_t d2h_ring_ev_[kD2hRingSlots] = {nullptr, nullptr, nullptr, nullptr};
  cudaStream_t d2h_ring_stream_ = nullptr;
  int d2h_ring_device_ = 0;
  size_t d2h_ring_alloc_bytes_ = 0;
  std::deque<PageableD2hJob> d2h_ring_pending_jobs_;
  std::function<void(std::exception_ptr)> d2h_ring_on_error_;
  size_t d2h_ring_outstanding_ = 0;
  std::atomic<size_t> d2h_ring_outstanding_atomic_{0};
  std::exception_ptr d2h_ring_err_;
  bool d2h_ring_running_ = false;
  bool d2h_ring_stop_ = false;
  std::thread d2h_ring_thread_;
};

}  // namespace flyx::cuda::paged
