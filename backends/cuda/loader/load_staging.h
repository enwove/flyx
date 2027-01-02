// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The memory and the stream the load's copies go through.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

#include "backends/cuda/backend.h"
#include "backends/cuda/loader/layout.h"

namespace flyx::cuda {

// Every copy is queued on `st`, so two copies and a kernel between them run in that order.  Nothing is allocated before
// it is asked for.
class LoadStaging {
 public:
  // Page-locked room of kLoadSlotBytes.  Two take turns: the rows of one are laid out while the other is copied.
  struct Slot {
    uint8_t* buf = nullptr;
    cudaEvent_t done = nullptr;
    std::function<void()> then;  // what is left to do with its bytes once the copies queued are done
  };
  // Room for some bytes on their way to the device: a slot's, or for a small piece a part of a ring.
  struct Room {
    uint8_t* at = nullptr;
    Slot* slot = nullptr;
  };

  LoadStaging();
  ~LoadStaging();
  LoadStaging(const LoadStaging&) = delete;
  LoadStaging& operator=(const LoadStaging&) = delete;

  cudaStream_t stream() const { return st_; }
  // The slot whose turn it is, once the copies out of it are done.
  Slot& take();
  Room room(size_t bytes);
  void send(void* device, const void* host, size_t bytes) {
    CK(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, st_));
  }
  void fetch(void* host, const void* device, size_t bytes) {
    CK(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, st_));
  }
  // The copies queued so far are the last to read or write the slot.
  void sent(Slot& slot) { CK(cudaEventRecord(slot.done, st_)); }
  void sent(const Room& room) {
    if (room.slot) sent(*room.slot);
  }
  // Waits for every copy, and does what the slots have left.
  void settle();
  // Device memory for rows of `row_bytes` each in up to kDeviceParts planes from 256-byte boundaries: *rows of them, or
  // as many as the memory free has room for (one at least).  The next call may give the same memory.
  static constexpr size_t kDeviceParts = 10;
  uint8_t* device_rows(size_t row_bytes, size_t* rows);

 private:
  static constexpr size_t kRingBytes = size_t(4) << 20, kSmallBytes = size_t(1) << 20;

  void finish_slot(Slot& slot);

  cudaStream_t st_ = nullptr;
  Slot slots_[2];
  int next_ = 0;
  uint8_t* ring_ = nullptr;
  size_t ring_at_ = 0;
  uint8_t* device_ = nullptr;
  size_t device_bytes_ = 0;
};

}  // namespace flyx::cuda
