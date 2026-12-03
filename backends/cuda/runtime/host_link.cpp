// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/host_link.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <mutex>

namespace flyx::cuda {

namespace {

// One sample size's rate: an untimed copy (the driver's first DMA setup), then the fastest of three; 0 on any error.
double measure(size_t bytes) {
  void *host = nullptr, *device = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t begin = nullptr, end = nullptr;
  double best = 0;
  if (cudaHostAlloc(&host, bytes, cudaHostAllocDefault) == cudaSuccess && cudaMalloc(&device, bytes) == cudaSuccess &&
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
      cudaEventCreate(&begin) == cudaSuccess && cudaEventCreate(&end) == cudaSuccess) {
    bool ok = cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess &&
              cudaStreamSynchronize(stream) == cudaSuccess;
    for (int i = 0; ok && i < 3; ++i) {
      float ms = 0;
      ok = cudaEventRecord(begin, stream) == cudaSuccess &&
           cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess &&
           cudaEventRecord(end, stream) == cudaSuccess && cudaEventSynchronize(end) == cudaSuccess &&
           cudaEventElapsedTime(&ms, begin, end) == cudaSuccess;
      if (ok && ms > 0) best = std::max(best, double(bytes) / ms);
    }
  }
  if (end) cudaEventDestroy(end);
  if (begin) cudaEventDestroy(begin);
  if (stream) cudaStreamDestroy(stream);
  if (device) cudaFree(device);
  if (host) cudaFreeHost(host);
  cudaGetLastError();  // a refused allocation leaves no sticky error, but clear what the attempt set
  return best;
}

}  // namespace

double host_copy_bytes_per_ms() {
  static std::mutex mu;
  static double measured = 0.0;  // 0: not yet measured successfully
  std::lock_guard<std::mutex> lock(mu);
  if (measured <= 0.0) {
    double v = measure(64ull << 20);
    if (v <= 0.0) v = measure(16ull << 20);
    if (v > 0.0) measured = v;
  }
  return measured;
}

}  // namespace flyx::cuda
