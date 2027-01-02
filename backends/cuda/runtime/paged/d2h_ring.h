// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The way off the device to pageable memory, beside the caller: a thread packs the queued copies into pinned slots of
// 16 MiB, in order, and copies each slot on to the pages once the device has written it.  Small objects share a slot,
// so the link sees copies of about 16 MiB and the driver one event a slot.
#pragma once

#include "backends/cuda/runtime/paged/transient_pin_budget.h"

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace flyx::cuda::paged {

class HostTransferEngine;

class D2hRing {
 public:
  static constexpr int kSlots = 4;
  static constexpr size_t kSlotBytes = size_t(16) << 20;

  struct Job {
    const uint8_t* src = nullptr;  // on the device
    uint8_t* dst = nullptr;        // pageable
    size_t bytes = 0;
    // Recorded on the stream behind the job's last copy, for a stream that reuses its source; then `on_recorded`.
    cudaEvent_t read = nullptr;
    std::function<void()> on_recorded;
    std::function<void()> on_done;  // the bytes are in dst
  };

  // The engine gives the slots their pinned memory and counts the bytes copied without one.
  explicit D2hRing(HostTransferEngine& engine) : engine_(engine) {}
  D2hRing(const D2hRing&) = delete;
  D2hRing& operator=(const D2hRing&) = delete;

  // Queues jobs, in order.  The ring runs with the slots that fit when it starts; with none, each job is one copy by
  // the driver.  Its copies go on `stream` (not owned), the same one until release().  After an error, which
  // `on_error` gets and then the next drain(), the jobs queued are dropped.
  void submit(int device, cudaStream_t stream, std::vector<Job> jobs,
              std::function<void(std::exception_ptr)> on_error = {});
  // Waits until every job is done.
  void drain();
  size_t bytes() const noexcept { return size_t(n_slots_) * kSlotBytes; }
  // Ends the thread and frees the slots.
  void release() noexcept;

 private:
  // A piece of a job in a slot.
  struct Slice {
    const uint8_t* src = nullptr;
    uint8_t* dst = nullptr;
    size_t at = 0, bytes = 0;
    std::optional<Job> ends;  // the job whose last piece this is
  };
  struct Slot {
    uint8_t* buf = nullptr;
    cudaEvent_t written = nullptr;
    std::vector<Slice> slices;
  };

  void make_slots();
  // The thread's.
  void work();
  bool take_jobs();
  void copy_unstaged(const Job& job);
  void send(Slot& slot);
  void land(Slot& slot);
  void mark_read(const Job& job);
  void finish(const Job& job);
  void fail(std::exception_ptr error);

  HostTransferEngine& engine_;
  Slot slots_[kSlots];
  int n_slots_ = 0;  // those with memory, while the thread runs
  StagingFallback refused_ = StagingFallback::pin_limit;  // why the others have none
  cudaStream_t stream_ = nullptr;
  int device_ = 0;
  std::thread thread_;

  // The thread's: the jobs taken, the bytes of the first that are in slots; the slots sent, oldest first.
  std::deque<Job> queue_;
  size_t sent_ = 0;
  int first_ = 0, in_flight_ = 0;

  std::mutex mu_;  // of what follows
  std::condition_variable wake_, idle_;
  std::deque<Job> pending_;
  size_t outstanding_ = 0;  // jobs submitted, not yet done
  std::function<void(std::exception_ptr)> on_error_;
  std::exception_ptr error_;
  bool stop_ = false;
};

}  // namespace flyx::cuda::paged
