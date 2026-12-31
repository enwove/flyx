// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// TransferEngine's CUDA backend: the critical copy stream (kH2DCritical), the tail stream (kH2DBackground), the d2h
// stream (kD2H), the caller's compute stream, and one event per token (pooled: an event is reused once the engine saw
// its token complete).  What a copy moves is the caller's: its work enqueues the bytes on the stream it is given.
//
// It is also the background lane's device (BackgroundDevice): restores on the tail stream, timed in two chunk slots,
// pageable ones through BackgroundHooks::copy_pageable.
//
// One per paged runtime (TransferLanes), the only owner of a copy stream in the paged runtime: StepExecutor issues its
// pulls and write-backs on the critical stream with its own event ring (record_on / wait_on), the phase switch its
// in-place swaps as online batches on the critical and d2h streams, the tail preload its restores on the background
// lane, and every other bulk copy (a load's materialization, a bind's uploads and tables, sparse K/V, checkpoints,
// resident uploads, pinned evictions, a phase switch's restores and relocations) goes through TransferLanes::issue.
#pragma once

#include "backends/cuda/runtime/paged/cuda_handles.h"
#include "backends/cuda/runtime/paged/transfer_engine.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace flyx::cuda::paged {

// The compute step and the write-backs a background restore into a released slot follows (phase_copies.cpp); a decode
// round's points the decode dense ring's copies follow, and the copies themselves (decode_dense_ring.cpp).
enum class PassMark : uint8_t { kCompute = 0, kWriteBack = 1, kDecodeRing = 2 };

class CudaTransferBackend final : public TransferBackend, public BackgroundDevice {
 public:
  struct BackgroundHooks {
    std::function<size_t()> granule;  // the device pool's allocation granule
    std::function<bool()> host_busy;  // a pass's CPU staging is running
    // A pageable source through the host's ring on `stream`; `before_chunk` returning false stops it.
    std::function<void(uint8_t* dst, const uint8_t* src, size_t bytes, cudaStream_t stream,
                       const std::function<bool()>& before_chunk)>
        copy_pageable;
  };

  // Hooks the caller's restores never need may be empty.
  explicit CudaTransferBackend(BackgroundHooks background = {});
  ~CudaTransferBackend() override;
  CudaTransferBackend(const CudaTransferBackend&) = delete;
  CudaTransferBackend& operator=(const CudaTransferBackend&) = delete;

  cudaStream_t stream(FenceStream s) const;
  // The pass's compute stream (not owned).
  void set_compute_stream(cudaStream_t compute) noexcept { compute_ = compute; }

  // A caller's own fixed events (StepExecutor's ring): recorded on / waited for from a lane by name, no token.
  void record_on(FenceStream s, cudaEvent_t ev) const { CK(cudaEventRecord(ev, stream(s))); }
  void wait_on(FenceStream waiter, cudaEvent_t ev) const { CK(cudaStreamWaitEvent(stream(waiter), ev, 0)); }
  // Later work on `waiter` (a caller's stream: the decode dense ring's compute stream) follows everything the
  // background lane issued so far (no host wait).  bg_order_after is the same for one of the backend's lanes.
  void order_after_background(cudaStream_t waiter);
  // Later work on `waiter` (a caller's stream) follows GPU token `token` (nothing when the engine saw it complete:
  // its event went back to the pool).
  void wait_token(cudaStream_t waiter, FenceRef token);
  // Later work on GPU lane `lane` follows everything enqueued on `on` (a caller's stream) so far.
  void order_after_stream(FenceStream lane, cudaStream_t on);
  // Records pass mark (`kind`, `step`) on `on` (its event made once, reused by later passes); the event, for a
  // background restore to follow.
  cudaEvent_t mark(PassMark kind, size_t step, cudaStream_t on);
  // The event of a mark recorded at least once (nullptr: never).
  cudaEvent_t mark_event(PassMark kind, size_t step) const;

  void stream_wait(FenceStream waiter, FenceRef token) override;
  void enqueue_custom(FenceStream stream, const CustomCopy& work, FenceRef token) override;
  bool done(FenceRef token) override;
  void wait_progress(FenceRef hint) override;
  void sync_stream(FenceStream s) override;
  void discard(FenceRef token) noexcept override;

  void bg_thread_start() override;
  void bg_wait(const std::vector<void*>& events) override;
  void bg_mark(void* event) override;
  void bg_chunk_start(int slot) override;
  void bg_copy(uint8_t* dst, const uint8_t* src, size_t bytes) override;
  void bg_chunk_end(int slot) override;
  double bg_chunk_finish(int slot, bool timed) override;
  void bg_copy_pageable(uint8_t* dst, const uint8_t* src, size_t bytes,
                        const std::function<bool()>& before_chunk) override;
  size_t bg_granule() override;
  bool bg_host_busy() override;
  void bg_sync() override;
  void bg_order_after(FenceStream waiter) override;

 private:
  static uint64_t key(FenceRef t) { return uint64_t(t.stream) << 32 | t.seq; }
  void record(FenceRef token, cudaStream_t on);

  int device_ = 0;
  cudaStream_t compute_ = nullptr;
  BackgroundHooks bg_hooks_;
  CudaStream copy_, tail_, d2h_;
  // The background lane's chunk slots: each one's start (timed) and end (blocking sync), on the tail stream.
  CudaEvent bg_start_[2], bg_end_[2];
  CudaEvent bg_after_;
  CudaEvent order_[kFenceStreamCount];  // order_after_stream's, one per lane (re-recorded once its wait is enqueued)
  std::vector<CudaEvent> marks_[3];
  std::vector<std::unique_ptr<CudaEvent>> free_events_;
  std::unordered_map<uint64_t, std::unique_ptr<CudaEvent>> live_events_;
};

// What a bulk copy outside a pass's step lists enqueues on the lane's stream it is given.
using LaneWork = std::function<void(cudaStream_t stream)>;

// One paged runtime's transfer stack: the CUDA backend and the engine driving it (the engine first out: its background
// lane's thread joins before the streams go).
//
// Bulk copies outside a pass's step lists (a load's materialization and tail saves, a bind's resident uploads and
// pointer tables, sparse K/V, checkpoints, resident uploads, pinned evictions, a phase switch's restores and
// relocations) go through issue(): `work` enqueues them on the lane's stream (kH2DCritical: anything landing in device
// memory, a memset of it included; kD2H: anything landing in host memory), issued now through the engine (run_now /
// submit_d2h) under the background lane's critical hold, behind a token the engine retires.  With `on` (a caller's
// stream, e.g. a sequence's compute stream), the lane first follows what `on` enqueued so far and `on`'s later work
// follows the copies: the order issuing them on `on` itself gave, on the copy engine's lane (a graph being captured on
// `on` keeps them: `work` then enqueues on `on`, and the token is none).  issue, sync and order_after_background
// serialize their callers (sequences call them under the shared residency lock); `work` must not call them.  The
// engine's own API (online batches) runs under the exclusive lock.
struct TransferLanes {
  explicit TransferLanes(CudaTransferBackend::BackgroundHooks background = {})
      : backend(std::move(background)), engine(backend, &backend) {}
  CudaTransferBackend backend;
  TransferEngine engine;

  FenceRef issue(FenceStream lane, const LaneWork& work, cudaStream_t on = nullptr);
  FenceRef h2d(const LaneWork& work, cudaStream_t on = nullptr) { return issue(FenceStream::kH2DCritical, work, on); }
  FenceRef d2h(const LaneWork& work, cudaStream_t on = nullptr) { return issue(FenceStream::kD2H, work, on); }
  // Blocks until everything issued on `lane` completed (its retired tokens' events back in the pool).
  void sync(FenceStream lane);
  void sync_all() {
    sync(FenceStream::kH2DCritical);
    sync(FenceStream::kD2H);
  }
  // Later work on `lane` follows every copy the background lane issued (after BackgroundLane::drain or cancel).
  void order_after_background(FenceStream lane);
  cudaStream_t stream(FenceStream lane) const { return backend.stream(lane); }

 private:
  std::mutex mu_;
};

}  // namespace flyx::cuda::paged
