// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/host_link.h"
#include "backends/cuda/runtime/cuda_alloc.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>

namespace flyx::cuda {
namespace {

// GPU UUID, PCI slot and CUDA driver. Empty if the target's link cannot be identified.
std::string host_link_identity(int device) {
  cudaDeviceProp properties{};
  int driver = 0;
  char bus[32];
  if (cudaGetDeviceProperties(&properties, device) != cudaSuccess ||
      cudaDeviceGetPCIBusId(bus, sizeof(bus), device) != cudaSuccess ||
      cudaDriverGetVersion(&driver) != cudaSuccess) {
    (void)cudaGetLastError();
    return {};
  }
  std::string identity;
  char part[16];
  for (unsigned char byte : properties.uuid.bytes) {
    std::snprintf(part, sizeof(part), "%02x", unsigned(byte));
    identity += part;
  }
  std::snprintf(part, sizeof(part), "%d", driver);
  return identity + "|" + bus + "|" + part;
}

}  // namespace

std::optional<int> HostLinkRateCache::measure(int device, const Shape& shape, double* bytes_per_ms,
                                             const std::function<int(double*)>& probe) {
  *bytes_per_ms = 0;
  std::string identity = host_link_identity(device);
  if (identity.empty()) return std::nullopt;
  auto key = std::make_pair(std::move(identity), shape);
  std::lock_guard lock(mutex_);
  if (const auto it = rates_.find(key); it != rates_.end()) {
    *bytes_per_ms = it->second;
    return 0;
  }

  int caller = 0;
  if (cudaGetDevice(&caller) != cudaSuccess || (caller != device && cudaSetDevice(device) != cudaSuccess)) {
    (void)cudaGetLastError();
    return std::nullopt;
  }
  struct RestoreDevice {
    int caller, device;
    ~RestoreDevice() {
      if (caller != device && cudaSetDevice(caller) != cudaSuccess) (void)cudaGetLastError();
    }
  } restore{caller, device};

  const int status = probe(bytes_per_ms);
  if (status == 0 && *bytes_per_ms > 0) rates_.emplace(std::move(key), *bytes_per_ms);
  return status;
}

namespace {

// One sample size's rate: an untimed copy (the driver's first DMA setup), then the fastest of three; 0 on any error.
double measure_bulk(size_t bytes) {
  void *host = nullptr, *device = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t begin = nullptr, end = nullptr;
  double best = 0;
  if (cuda_alloc_pinned(&host, bytes, cudaHostAllocDefault) == cudaSuccess && cuda_alloc_device(&device, bytes) == cudaSuccess &&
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

double host_copy_bytes_per_ms(int device) {
  static HostLinkRateCache bulk;
  double rate = 0;
  bulk.measure(device, {}, &rate, [](double* out) {
    *out = measure_bulk(size_t(64) << 20);
    if (*out <= 0) *out = measure_bulk(size_t(16) << 20);
    return *out > 0 ? 0 : -1;
  });
  return rate;
}

}  // namespace flyx::cuda
