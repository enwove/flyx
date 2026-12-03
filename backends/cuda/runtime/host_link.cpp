// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/host_link.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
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

CopyRingTiming measure_copy_graphs(int chunks) {
  constexpr size_t bytes = 16ull << 20;  // the host link probe's smaller transfer
  void *host = nullptr, *device = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t begin = nullptr, end = nullptr;
  CopyRingTiming out;
  if (cudaHostAlloc(&host, bytes, cudaHostAllocDefault) == cudaSuccess &&
      cudaMalloc(&device, 2 * bytes) == cudaSuccess &&
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
      cudaEventCreate(&begin) == cudaSuccess && cudaEventCreate(&end) == cudaSuccess) {
    std::memset(host, 0, bytes);
    auto time_graph = [&](int copies, bool compute) {
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      double best = 0;
      if (cudaGraphCreate(&graph, 0) != cudaSuccess) return best;
      bool ok = true;
      cudaGraphNode_t tail = nullptr;
      for (int i = 0; ok && i < copies; ++i) {
        cudaGraphNode_t node = nullptr;
        const size_t part = bytes / copies, offset = part * i;
        ok = cudaGraphAddMemcpyNode1D(&node, graph, tail ? &tail : nullptr, tail ? 1 : 0,
                                      static_cast<char*>(device) + offset, static_cast<char*>(host) + offset,
                                      part, cudaMemcpyHostToDevice) == cudaSuccess;
        tail = node;
      }
      // Repeated device writes provide a second lane with work between copies. Compare the same lane alone and
      // running independently of the copy, so neither its launch overhead nor its bandwidth is assumed.
      tail = nullptr;
      for (int i = 0; ok && compute && i < chunks; ++i) {
        cudaGraphNode_t node = nullptr;
        cudaMemsetParams fill{};
        fill.dst = static_cast<char*>(device) + bytes;
        fill.elementSize = 4;
        fill.width = bytes / 4;
        fill.height = 1;
        ok = cudaGraphAddMemsetNode(&node, graph, tail ? &tail : nullptr, tail ? 1 : 0, &fill) == cudaSuccess;
        tail = node;
      }
      ok = ok && cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess &&
           cudaGraphLaunch(exec, stream) == cudaSuccess && cudaStreamSynchronize(stream) == cudaSuccess;
      for (int i = 0; ok && i < 3; ++i) {
        float ms = 0;
        ok = cudaEventRecord(begin, stream) == cudaSuccess && cudaGraphLaunch(exec, stream) == cudaSuccess &&
             cudaEventRecord(end, stream) == cudaSuccess && cudaEventSynchronize(end) == cudaSuccess &&
             cudaEventElapsedTime(&ms, begin, end) == cudaSuccess;
        if (ok && ms > 0 && (best == 0 || ms < best)) best = ms;
      }
      cudaStreamSynchronize(stream);
      if (exec) cudaGraphExecDestroy(exec);
      cudaGraphDestroy(graph);
      return best;
    };
    const double whole = time_graph(1, false), split = time_graph(chunks, false);
    const double device_only = time_graph(0, true), overlapped = time_graph(1, true);
    if (whole > 0 && split > 0 && device_only > 0 && overlapped > 0)
      out = {bytes / whole, std::max(0.0, (split - whole) / (chunks - 1)),
             std::clamp((whole + device_only - overlapped) / std::min(whole, device_only), 0.0, 1.0)};
  }
  if (end) cudaEventDestroy(end);
  if (begin) cudaEventDestroy(begin);
  if (stream) cudaStreamDestroy(stream);
  if (device) cudaFree(device);
  if (host) cudaFreeHost(host);
  cudaGetLastError();
  return out;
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

CopyRingTiming copy_ring_timing(int chunks) {
  static const CopyRingTiming timing = measure_copy_graphs(chunks);
  return timing;
}

}  // namespace flyx::cuda
