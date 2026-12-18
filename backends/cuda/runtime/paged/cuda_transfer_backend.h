// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// TransferEngine's CUDA backend: the critical copy stream (kH2DCritical), the tail stream (kH2DBackground), the d2h
// stream (kD2H), the caller's compute stream, one event per runtime token (pooled: an event is reused once the engine
// saw its token complete), and two host workers (the disk lane; the CPU memcpy pool: stages, drains, restore host
// phases).  What a copy moves is the caller's: Hooks::enqueue_copy enqueues an op's bytes on the stream it is given,
// Hooks::run_host runs a host op to completion on a worker.
#pragma once

#include "backends/cuda/runtime/paged/staging_ring.h"
#include "backends/cuda/runtime/paged/transfer_engine.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace flyx::cuda::paged {

class CudaTransferBackend final : public TransferBackend {
 public:
  struct Hooks {
    // Enqueue bytes [lo, lo + bytes) of `op`'s copy (a pull, write-back, eviction or restore chunk) on `stream`.
    std::function<void(const FenceOp& op, size_t lo, size_t bytes, cudaStream_t stream)> enqueue_copy;
    // Run host op `op` (a disk read, stage or drain; with host_phase, a restore's pageable-to-pinned copy) to the end.
    std::function<void(const FenceOp& op, bool host_phase)> run_host;
  };

  // `compute` is the pass's compute stream (not owned).
  CudaTransferBackend(cudaStream_t compute, Hooks hooks);
  ~CudaTransferBackend() override;
  CudaTransferBackend(const CudaTransferBackend&) = delete;
  CudaTransferBackend& operator=(const CudaTransferBackend&) = delete;

  cudaStream_t stream(FenceStream s) const;

  void stream_wait(FenceStream waiter, FenceRef token) override;
  void enqueue_copy(const FenceOp& op, size_t chunk_lo, size_t chunk_bytes, FenceRef token) override;
  void start_host(const FenceOp& op, bool host_phase, FenceRef token) override;
  void record_compute(FenceRef token) override;
  void enqueue_custom(FenceStream stream, const CustomCopy& work, FenceRef token) override;
  bool done(FenceRef token) override;
  void wait_progress(FenceRef hint) override;

 private:
  struct HostJob {
    FenceRef token;
    const FenceOp* op = nullptr;
    bool host_phase = false;
  };
  static uint64_t key(FenceRef t) { return uint64_t(t.stream) << 32 | t.seq; }
  static bool host_token(FenceRef t) { return stream_on_host(t.stream); }
  void record(FenceRef token, cudaStream_t on);
  void worker(std::deque<HostJob>* jobs);
  void rethrow_host_error();

  cudaStream_t compute_ = nullptr;
  Hooks hooks_;
  CudaStream copy_, tail_, d2h_;
  std::vector<std::unique_ptr<CudaEvent>> free_events_;
  std::unordered_map<uint64_t, std::unique_ptr<CudaEvent>> live_events_;

  std::mutex mu_;
  std::condition_variable work_cv_, done_cv_;
  std::deque<HostJob> disk_jobs_, pool_jobs_;
  std::unordered_set<uint64_t> host_done_;
  std::exception_ptr host_error_;
  bool stop_ = false;
  std::thread disk_thread_, pool_thread_;
};

}  // namespace flyx::cuda::paged
