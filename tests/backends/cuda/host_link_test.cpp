// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "backends/cuda/runtime/alloc_audit.h"
#include "backends/cuda/runtime/host_link.h"
#include "tests/common/check.h"

// The allocation audit host_link.cpp's allocations report to (cuda_alloc.h): off, as in a run without alloc_audit.
namespace flyx::cuda::audit {
std::atomic<bool> g_on{false};
void alloc_slow(const void*, size_t, const char*, const std::source_location&) {}
}  // namespace flyx::cuda::audit

namespace {
constexpr size_t kMiB = size_t(1) << 20;
int current = 1;
int pci_slot[] = {1, 2};
char uuid[] = {1, 2};
int copies = 0, timed = 0, largest_mib = 64;
}  // namespace

cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int device) {
  p->uuid.bytes[0] = uuid[device];
  return cudaSuccess;
}
cudaError_t cudaDeviceGetPCIBusId(char* id, int capacity, int device) {
  std::snprintf(id, size_t(capacity), "0000:%02x:00.0", pci_slot[device]);
  return cudaSuccess;
}
cudaError_t cudaDriverGetVersion(int* version) {
  *version = 13000;
  return cudaSuccess;
}
cudaError_t cudaGetDevice(int* device) {
  *device = current;
  return cudaSuccess;
}
cudaError_t cudaSetDevice(int device) {
  current = device;
  return cudaSuccess;
}
cudaError_t cudaGetLastError() { return cudaSuccess; }
cudaError_t cudaHostAlloc(void** out, size_t bytes, unsigned) {
  *out = std::malloc(bytes);
  return *out ? cudaSuccess : cudaErrorUnknown;
}
cudaError_t cudaMalloc(void** out, size_t bytes) {
  if (bytes / kMiB > size_t(largest_mib)) return cudaErrorUnknown;
  *out = &current;
  return cudaSuccess;
}
cudaError_t cudaStreamCreateWithFlags(cudaStream_t* out, unsigned) {
  *out = &current;
  return cudaSuccess;
}
cudaError_t cudaEventCreate(cudaEvent_t* out) {
  *out = &current;
  return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void*, const void*, size_t, int, cudaStream_t) {
  ++copies;
  return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) {
  const float noise[] = {1, 7, 3};
  *ms = noise[timed++ % 3] + current;
  return cudaSuccess;
}
cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
cudaError_t cudaFree(void*) { return cudaSuccess; }
cudaError_t cudaFreeHost(void* host) {
  std::free(host);
  return cudaSuccess;
}

int main() {
  using flyx::cuda::host_copy_bytes_per_ms;
  using flyx::test::check;
  const double device0 = double(64 * kMiB), device1 = double(64 * kMiB) / 2;
  check(host_copy_bytes_per_ms(0) == device0 && current == 1 && copies == 4,
        "one warmup and the fastest of three timed copies on the selected GPU; restore the caller");
  check(host_copy_bytes_per_ms(1) == device1 && copies == 8, "another GPU takes its own measurement");
  check(host_copy_bytes_per_ms(0) == device0 && current == 1 && copies == 8, "bulk result shared per link");
  pci_slot[0] = 3;
  largest_mib = 0;
  check(host_copy_bytes_per_ms(0) == 0 && current == 1 && copies == 8,
        "another PCI slot cannot reuse the rate, and a refused allocation restores the caller");
  largest_mib = 16;
  check(host_copy_bytes_per_ms(0) == double(16 * kMiB) && current == 1 && copies == 12,
        "a failed measurement is retried with the smaller copy");
  uuid[0] = 3;
  check(host_copy_bytes_per_ms(0) == double(16 * kMiB) && copies == 16,
        "a different GPU in the same slot takes its own measurement");

  flyx::cuda::HostLinkRateCache scattered;
  using Shape = flyx::cuda::HostLinkRateCache::Shape;
  const Shape tile{36, 36, 1, 16, 32};
  int probes = 0;
  auto fetch = [&](int device, const Shape& shape) {
    double rate = 0;
    auto status = scattered.measure(device, shape, &rate, [&](double* out) {
      check(current == device, "scattered fetch uses the selected GPU");
      *out = ++probes;
      return 0;
    });
    check(status == 0 && current == 1, "scattered fetch restores the caller");
    return rate;
  };
  check(fetch(0, tile) == 1 && fetch(0, tile) == 1, "the same link and tile share a scattered result");
  check(fetch(1, tile) == 2 && fetch(0, {36, 36, 1, 16, 64}) == 3, "scattered rates depend on link and tile");
  pci_slot[0] = 4;
  check(fetch(0, tile) == 4, "scattered rates follow the PCI slot");
  try {
    double unused;
    scattered.measure(0, {36, 36, 1, 16, 4}, &unused, [](double*) -> int { throw std::runtime_error("probe"); });
    check(false, "scattered callback throws");
  } catch (const std::runtime_error&) {
    check(current == 1, "scattered probe restores the caller on exceptions");
  }
  return flyx::test::finish("host_link");
}
