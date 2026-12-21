// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Owning CUDA stream and event handles.  In the paged runtime only CudaTransferBackend creates a CudaStream (its
// critical, tail and d2h lanes): every other copy goes through TransferLanes (tools/check_cuda_runtime.py keeps it so).
#pragma once

#include "backends/cuda/backend.h"

#include <utility>

namespace flyx::cuda {

class CudaStream {
 public:
  CudaStream() = default;
  ~CudaStream() {
    if (handle_) cudaStreamDestroy(handle_);
  }
  CudaStream(CudaStream&& rhs) noexcept : handle_(std::exchange(rhs.handle_, nullptr)) {}
  CudaStream(const CudaStream&) = delete;
  void create() { CK(create_stream_flags(&handle_, cudaStreamNonBlocking)); }
  operator cudaStream_t() const { return handle_; }

 private:
  cudaStream_t handle_ = nullptr;
};

class CudaEvent {
 public:
  CudaEvent() = default;
  ~CudaEvent() {
    if (handle_) cudaEventDestroy(handle_);
  }
  CudaEvent(CudaEvent&& rhs) noexcept : handle_(std::exchange(rhs.handle_, nullptr)) {}
  CudaEvent(const CudaEvent&) = delete;
  void create(unsigned flags = cudaEventDisableTiming) { CK(create_event_flags(&handle_, flags)); }
  operator cudaEvent_t() const { return handle_; }

 private:
  cudaEvent_t handle_ = nullptr;
};

}  // namespace flyx::cuda
