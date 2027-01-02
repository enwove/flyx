// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/loader/load_staging.h"

#include <algorithm>
#include <utility>

#include "backends/cuda/runtime/cuda_alloc.h"

namespace flyx::cuda {

LoadStaging::LoadStaging() {
  CK(create_stream_flags(&st_, cudaStreamDefault));  // work on the legacy stream after waits for its copies
}

LoadStaging::~LoadStaging() {
  if (st_) (void)cudaStreamSynchronize(st_);
  for (Slot& slot : slots_) {
    if (slot.done) cudaEventDestroy(slot.done);
    if (slot.buf) cudaFreeHost(slot.buf);
  }
  if (ring_) cudaFreeHost(ring_);
  if (device_) cudaFree(device_);
  if (st_) cudaStreamDestroy(st_);
}

void LoadStaging::finish_slot(Slot& slot) {
  if (slot.done) CK(cudaEventSynchronize(slot.done));
  if (const auto then = std::exchange(slot.then, nullptr)) then();
}

LoadStaging::Slot& LoadStaging::take() {
  Slot& slot = slots_[std::exchange(next_, next_ ^ 1)];
  if (!slot.done) CK(create_event_flags(&slot.done, cudaEventDisableTiming));
  if (!slot.buf) CK(cuda_alloc_pinned(&slot.buf, kLoadSlotBytes, cudaHostAllocDefault));
  finish_slot(slot);
  return slot;
}

LoadStaging::Room LoadStaging::room(size_t bytes) {
  if (bytes > kSmallBytes) {
    Slot& slot = take();
    return {slot.buf, &slot};
  }
  if (!ring_) CK(cuda_alloc_pinned(&ring_, kRingBytes, cudaHostAllocDefault));
  if (ring_at_ + bytes > kRingBytes) {
    CK(cudaStreamSynchronize(st_));
    ring_at_ = 0;
  }
  return {ring_ + std::exchange(ring_at_, ring_at_ + (bytes + 63) / 64 * 64), nullptr};
}

void LoadStaging::settle() {
  finish_slot(slots_[next_]);  // the one taken first
  finish_slot(slots_[next_ ^ 1]);
  CK(cudaStreamSynchronize(st_));
}

uint8_t* LoadStaging::device_rows(size_t row_bytes, size_t* rows) {
  const size_t edges = kDeviceParts * 256;
  const size_t asked = *rows;
  for (const size_t budget : {size_t(16) << 20, size_t(4) << 20, size_t(1) << 20, size_t(0)}) {
    *rows = std::clamp<size_t>(budget / row_bytes, 1, asked);
    const size_t bytes = *rows * row_bytes + edges;
    if (bytes <= device_bytes_) return device_;
    if (device_) {
      CK(cudaStreamSynchronize(st_));
      cudaFree(std::exchange(device_, nullptr));
      device_bytes_ = 0;
    }
    try {
      device_ = static_cast<uint8_t*>(device_malloc(bytes));
      device_bytes_ = bytes;
      return device_;
    } catch (const OutOfDeviceMemory&) {
      if (*rows == 1) throw;
    }
  }
  return nullptr;  // not reached: the last budget is one row's
}

}  // namespace flyx::cuda
