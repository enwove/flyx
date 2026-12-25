// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unified host<->GPU transfer engine for the paged runtime:
//   - H2D staging path (cudaHostAllocDefault by default; opt-in cudaHostAllocWriteCombined via ctor flag):
//       Defaulting to cached pinned memory avoids OS/WDDM PAT write-combining attribute flips (WBINVD + cross-core
//       TLB shootdowns, 4-6x slower on large cold allocations), matches HardwareProbeRegistry's host_pin_alloc_bpms
//       probe, and sustains full PCIe H2D DMA and staging bandwidth.
//       1) Contiguous pass staging ring (StepExecutor pageable -> GPU streaming pipeline), borrowable ONLY by H2D.
//       2) Shared 4 x 16 MiB pipelined H2D ring (bind_weights resident populate, tail preload, decode pageable
//          expert staging, PagedRuntime Step C, and SparseKvFetcher pageable KV block staging).
//   - CPU-readable staging always uses cached pins. Per-slot write-back bounces and
//     the async eviction ring stay live through completion. Blocking copies and
//     relocation cycles borrow the same exclusive staging buffer.
//   - Single unified striped memcpy worker pool (`clamp(hw/4, 2, 4)` threads) shared across async staging tasks
//     and synchronous `parallel_memcpy` calls, eliminating duplicate thread pools and supporting per-task stripe caps.
//   - One allocation path for every pinned buffer: the planned pass ring is booked as before; the transient ones
//     (staging lease, pageable H2D ring, D2H ring, write-back bounces) also draw on one bounded
//     TransientPinBudget. Without room or pinned memory a copy degrades step by step and never stops: H2D ring with
//     the slots it has -> staging lease -> the driver's pageable path, each fallback counted by reason in
//     staging_stats(). No buffer is freed or shrunk while a DMA may still use it.
#pragma once

#include "backends/cuda/runtime/paged/transient_pin_budget.h"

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
#include <utility>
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
  static constexpr size_t kStagingMaxBytes = size_t(32) << 20;
  static constexpr size_t kStagingMinBytes = size_t(256) << 10;

  // The longest a lease request waits for another thread's lease before its copy goes unstaged. A liveness bound,
  // not a tuning value: a staged copy holds the lease for one chunk round trip (milliseconds), so only a lease held
  // across other waits (a relocation cycle) reaches it, and the unstaged copy is correct, only slower.
  static constexpr std::chrono::milliseconds kLeaseWaitBound{50};

  // Exclusive use of the engine's cached staging buffer until destroyed; empty when no staging can be had (the
  // caller then copies unstaged, and fallback_reason() says why). The lease also protects a staged relocation until
  // its final copy. A thread holding a lease that asks again gets an empty one at once instead of waiting for itself.
  class StagingLease {
   public:
    StagingLease() = default;
    StagingLease(StagingLease&& o) noexcept
        : gate_(std::exchange(o.gate_, nullptr)),
          data_(std::exchange(o.data_, nullptr)),
          bytes_(std::exchange(o.bytes_, 0)),
          reason_(o.reason_) {}
    StagingLease(const StagingLease&) = delete;
    StagingLease& operator=(const StagingLease&) = delete;
    StagingLease& operator=(StagingLease&&) = delete;
    ~StagingLease() {
      if (gate_) gate_->release();
    }
    uint8_t* data() const noexcept { return data_; }
    size_t bytes() const noexcept { return bytes_; }
    explicit operator bool() const noexcept { return data_ != nullptr; }
    // Why the lease is empty (meaningful only when it is).
    StagingFallback fallback_reason() const noexcept { return reason_; }

   private:
    friend class HostTransferEngine;
    StagingLease(LeaseGate* gate, uint8_t* data, size_t bytes) noexcept : gate_(gate), data_(data), bytes_(bytes) {}
    explicit StagingLease(StagingFallback reason) noexcept : reason_(reason) {}
    LeaseGate* gate_ = nullptr;
    uint8_t* data_ = nullptr;
    size_t bytes_ = 0;
    StagingFallback reason_ = StagingFallback::pin_limit;
  };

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

  bool write_combined_enabled() const noexcept { return use_write_combined_; }

  // Testing: the next `count` page-locked allocations any engine asks of the driver (pinned_alloc_fault_for_test), or
  // registrations of its own pages (host_register_fault_for_test), answer `error` without the driver being asked.
  static void pinned_alloc_fault_for_test(int error, int count);
  static void host_register_fault_for_test(int error, int count);
  // Testing: the buffers that are registered own pages.
  size_t own_pinned_buffers_for_test();

  // --- Transient pinned budget (staging lease, H2D ring, D2H ring, write-back bounces) ---
  // Lowering the limit frees nothing by itself: idle buffers go at release_transient_bounces / release_wc_ring /
  // release_d2h_ring / release_wb_bounce, and a buffer a DMA or a lease still uses is never freed early. Buffers
  // allocate again only within the limit. TransientPinBudget::kUnlimited (the default) keeps the old behaviour.
  void set_transient_pin_limit(size_t bytes) noexcept;
  size_t transient_headroom() const noexcept { return transient_budget_.headroom(); }
  size_t transient_pin_limit() const noexcept { return transient_budget_.limit(); }
  size_t transient_pinned_bytes() const noexcept { return transient_budget_.used(); }
  StagingStats staging_stats() const noexcept { return staging_counter_.snapshot(transient_budget_.peak()); }
  void reset_staging_stats() noexcept {
    staging_counter_.reset();
    transient_budget_.reset_peak();
  }
  // A copy that went without staging (host_copy.h's unstaged fallbacks report here).
  void record_unstaged(StagingFallback reason, size_t bytes) noexcept { staging_counter_.unstaged(reason, bytes); }
  void record_ring_redirect(size_t bytes) noexcept { staging_counter_.ring_redirect(bytes); }
  bool staging_lease_held_by_this_thread() const noexcept { return staging_gate_.held_by_this_thread(); }

  // Flush CPU Write-Combining buffers to global visibility before signalling completion or issuing GPU H2D DMA.
  static void wc_store_fence() noexcept;

  // --- Unified striped memcpy worker pool ---
  size_t worker_count() const noexcept { return n_workers_; }
  void ensure_workers();
  void stop_workers() noexcept;

  // The CPU stripes a staging copy may take while the GPU's DMA reads host memory: the model's DDR envelope's
  // threads_beside_gpu_reads, set where its plan is placed or entered; 0 until it is measured.  kContendedStripes or
  // fewer: the DDR contends with the DMA, and a stage beside it backs off (StepExecutor::submit_stage_copy).
  static constexpr size_t kContendedStripes = 2;
  void set_stripes_beside_dma(size_t stripes) noexcept {
    stripes_beside_dma_.store(stripes, std::memory_order_relaxed);
  }
  size_t stripes_beside_dma() const noexcept { return stripes_beside_dma_.load(std::memory_order_relaxed); }

  // Cap maximum concurrent async copy worker threads active on host DDR simultaneously (0 = uncapped = worker_count()).
  // Prevents N separate 1-stripe tasks from waking all workers at once and collapsing concurrent PCIe DMA on DDR5.
  void set_async_concurrency_limit(size_t limit) noexcept;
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
  // The source is consumed at return; the destination is written once `stream` reaches the copies. Never throws for
  // want of pinned memory: with fewer ring slots it uses those it has, with none it goes through the staging lease
  // or, without one, the driver's pageable path (staging_stats() counts each).
  void copy_pageable_h2d(uint8_t* dev_dst, const uint8_t* host_src, size_t bytes, cudaStream_t stream,
                         bool parallel = true, const std::function<bool()>& before_chunk = {},
                         size_t max_stripes = 0);
  // Same copy, but only when the ring is free and has a slot: returns false, having copied nothing, when another
  // copy holds the ring (tail preload holds it while it waits for StepExecutor's staging to go idle, so a pass-time
  // caller must not block on it) or not one slot can be pinned.
  bool try_copy_pageable_h2d(uint8_t* dev_dst, const uint8_t* host_src, size_t bytes, cudaStream_t stream);
  // Forget slot events that have completed. A slot whose DMA still runs (another stream's copy) stays pending, so
  // a caller that synchronized only its own stream cannot hand a slot still being read to the next copy.
  void clear_wc_ring_pending() noexcept;
  void release_wc_ring() noexcept;
  size_t wc_ring_slots() const noexcept { return wc_slots_.load(std::memory_order_relaxed); }

  // Per-slot async write-back cached bounce buffers (StepExecutor end_step pageable D2H). Throws OutOfHostMemory
  // when neither the budget nor the driver has room (the caller then writes back through copy_d2h_host_aware). The
  // caller must have retired the slot's previous write-back: a grown slot frees its old buffer.
  uint8_t* ensure_wb_bounce_slot(size_t slot, size_t need_bytes);
  void release_wb_bounce() noexcept;

  // The worker uses as many cached slots as fit, or copies directly to pageable destinations with no slots.  Its
  // copies go on `stream` (not owned: a paged runtime's D2H lane, TransferLanes::stream(kD2H)), the same one for
  // every batch until release_d2h_ring.
  void submit_pageable_d2h_batch(int device, cudaStream_t stream, std::vector<PageableD2hJob> jobs,
                                 std::function<void(std::exception_ptr)> on_error = {});
  void drain_d2h_ring();
  size_t d2h_ring_bytes() const noexcept { return d2h_ring_alloc_bytes_; }
  void release_d2h_ring() noexcept;

  // Cached staging for synchronous staged copies: at least `want_bytes` (clamped to
  //    [kStagingMinBytes, kStagingMaxBytes]) when memory and the transient budget allow, less when only a smaller
  //    block fits, empty when none does. Waits at most kLeaseWaitBound for another thread's lease, and not at all
  //    when this thread holds it (empty lease, fallback_reason() says which).
  StagingLease lease_staging(size_t want_bytes);

  // Release the shared staging buffer (waits for another thread's staging lease; does not touch
  // pass_stage_buf_ or wc_ring_). Called by the lease's own holder it frees nothing: the buffer is in use.
  void release_transient_bounces() noexcept;
  // At a pass boundary, after pending host write-backs and eviction jobs have been retired.
  void release_transient_buffers() noexcept;
  size_t transient_bounce_bytes() const noexcept {
    return staging_bytes_.load(std::memory_order_relaxed);
  }
  size_t total_accounted_pinned_bytes() const noexcept {
    return accounted_pinned_bytes_.load(std::memory_order_relaxed);
  }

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
  enum class PinUse : uint8_t { planned, transient };
  // One pinned allocation, booked in the accounting and (unless planned) the transient budget. nullptr when the
  // budget has no room (pin_limit) or the driver gives no pinned memory (pin_alloc_failed, `*why` says which); a
  // planned buffer's caller has no fallback and gets OutOfHostMemory. Any other CUDA error throws. `write_combined`
  // falls back to cached memory when WC cannot be had. An allocation whose address the driver refuses
  // (cuda_address_refused) is pages of the process's own, registered (register_own_pages): the engine's buffers are
  // written and read by the host and by the driver's copies alone, never by a kernel at their host address. Only
  // memory the host does not have counts as a pin_alloc_failure (it lowers the pinned ceiling): a refused address
  // says nothing of the memory left.
  uint8_t* alloc_pinned(size_t bytes, bool write_combined, PinUse use, StagingFallback* why = nullptr);
  void free_pinned(uint8_t* ptr, size_t bytes, PinUse use) noexcept;
  // `bytes` of own pages (own_pages.h) registered with the driver, an address it refuses set aside for the next;
  // null with the driver's last answer in `*answer`, and own_pages_refused_ set when it refused every address.
  uint8_t* register_own_pages(size_t bytes, cudaError_t* answer);
  // Slots [0, n) of the H2D ring, pinned as the budget allows (a prefix: allocation stops at the first refusal);
  // returns n, 0 when not one slot can be had (`*why` says why).
  int ensure_wc_ring_locked(StagingFallback* why = nullptr);
  void copy_pageable_h2d_locked(uint8_t* dev_dst, const uint8_t* host_src, size_t bytes, cudaStream_t stream,
                                bool parallel, const std::function<bool()>& before_chunk, size_t max_stripes,
                                int n_slots);
  // copy_pageable_h2d without a ring slot: through the staging lease, chunk by chunk (before_chunk between them),
  // or the driver's pageable path when no lease can be had.
  void copy_pageable_h2d_fallback(uint8_t* dev_dst, const uint8_t* host_src, size_t bytes, cudaStream_t stream,
                                  const std::function<bool()>& before_chunk);
  void account_pinned(int64_t delta) noexcept;
  void worker_loop();
  void d2h_ring_worker_loop();
  static void run_stripe_copy(uint8_t* dst, const uint8_t* src, size_t bytes, size_t stripe, size_t n_stripes,
                              bool dst_write_combined) noexcept;

  BytesCallback on_pinned_bytes_;
  bool use_write_combined_ = false;
  std::atomic<size_t> accounted_pinned_bytes_{0};
  // The buffers that are registered own pages, with the bytes registered: how free_pinned gives each back.
  std::mutex own_pinned_mu_;
  std::vector<std::pair<uint8_t*, size_t>> own_pinned_;
  // The driver refused own pages at every address tried: no more addresses are set aside for a buffer it refuses
  // (the buffer is refused at once) until the limit changes.
  std::atomic<bool> own_pages_refused_{false};
  TransientPinBudget transient_budget_;
  StagingStatsCounter staging_counter_;

  // Unified striped memcpy worker pool.
  size_t n_workers_ = 2;
  std::atomic<size_t> stripes_beside_dma_{0};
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
  std::atomic<int> wc_slots_{0};  // slots [0, wc_slots_) allocated
  // The driver refused a ring slot: do not retry on every copy (a refused cudaHostAlloc is slow on WDDM) until the
  // ring is released or the limit changes.
  std::atomic<bool> wc_alloc_refused_{false};
  size_t wc_ring_alloc_bytes_ = 0;

  // Cached staging buffer behind StagingLease (the gate guards the pointer and every write of the size).
  LeaseGate staging_gate_;
  uint8_t* staging_buf_ = nullptr;
  std::atomic<size_t> staging_bytes_{0};

  // Per-slot cached write-back bounce buffers (StepExecutor).
  std::vector<uint8_t*> wb_bounce_slots_;
  std::vector<size_t> wb_bounce_slot_cap_;
  std::mutex wb_bounce_mu_;

  // Async 4 x 16 MiB cached D2H ring (cudaHostAllocDefault, NEVER WC).
  std::mutex d2h_ring_mu_;
  std::condition_variable d2h_ring_cv_;
  std::condition_variable d2h_ring_done_cv_;
  uint8_t* d2h_ring_buf_[kD2hRingSlots] = {nullptr, nullptr, nullptr, nullptr};
  cudaEvent_t d2h_ring_ev_[kD2hRingSlots] = {nullptr, nullptr, nullptr, nullptr};
  cudaStream_t d2h_ring_stream_ = nullptr;  // the caller's (submit_pageable_d2h_batch), not owned
  int d2h_ring_device_ = 0;
  StagingFallback d2h_fallback_ = StagingFallback::pin_limit;
  int d2h_ring_slots_ = 0;  // slots [0, d2h_ring_slots_) allocated; the worker runs with these
  size_t d2h_ring_alloc_bytes_ = 0;
  std::deque<PageableD2hJob> d2h_ring_pending_jobs_;
  std::function<void(std::exception_ptr)> d2h_ring_on_error_;
  size_t d2h_ring_outstanding_ = 0;
  std::exception_ptr d2h_ring_err_;
  bool d2h_ring_running_ = false;
  bool d2h_ring_stop_ = false;
  std::thread d2h_ring_thread_;
};

}  // namespace flyx::cuda::paged
