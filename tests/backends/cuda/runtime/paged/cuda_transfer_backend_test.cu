// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The compute of cuda_transfer_backend_test.cpp's passes: each step checks the bytes it reads against the pattern the
// plan's sequential meaning puts there, and writes the bytes it produces.  A block waits `delay_cycles` before it
// touches memory, so a copy that is not ordered after the step (a missing fence) lands while the step still runs.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace flyx::cuda::transfer_test {

namespace {

__device__ __host__ inline uint32_t pattern_word(uint32_t seed, size_t i) {
  return seed * 0x9E3779B1u + uint32_t(i) * 0x85EBCA77u + uint32_t(i >> 7);
}

__global__ void region_kernel(uint32_t* words, size_t n, uint32_t seed, int write, unsigned* errors,
                              unsigned long long delay_cycles) {
  if (threadIdx.x == 0 && delay_cycles > 0) {
    const unsigned long long start = clock64();
    while (clock64() - start < delay_cycles) {
    }
  }
  __syncthreads();
  unsigned bad = 0;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    if (write) {
      words[i] = pattern_word(seed, i);
    } else if (words[i] != pattern_word(seed, i)) {
      ++bad;
    }
  }
  if (bad) atomicAdd(errors, bad);
}

}  // namespace

cudaError_t launch_region(uint32_t* words, size_t n, uint32_t seed, bool write, unsigned* errors,
                          unsigned long long delay_cycles, cudaStream_t stream) {
  if (n == 0) return cudaSuccess;
  const unsigned blocks = unsigned(n / 256 < 64 ? (n + 255) / 256 : 64);
  region_kernel<<<blocks, 256, 0, stream>>>(words, n, seed, write ? 1 : 0, errors, delay_cycles);
  return cudaPeekAtLastError();
}

}  // namespace flyx::cuda::transfer_test
