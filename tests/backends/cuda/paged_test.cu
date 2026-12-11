// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Minimal CUDA kernels used by paged_test.cpp to verify GPU access through VMM fixed-VA pointers.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace flyx::cuda::paged_test {

namespace {

__global__ void fill_u32_kernel(uint32_t* dst, size_t n, uint32_t seed) {
  const size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
  if (i < n) dst[i] = seed + uint32_t(i);
}

__global__ void add_u32_kernel(uint32_t* dst, const uint32_t* src, size_t n, uint32_t bias) {
  const size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
  if (i < n) dst[i] = src[i] + bias;
}

__global__ void slow_add_u32_kernel(uint32_t* dst, const uint32_t* src, size_t n, uint32_t bias,
                                    unsigned long long delay_cycles) {
  const size_t i = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
  if (i == 0 && delay_cycles > 0) {
    const unsigned long long start = clock64();
    while (clock64() - start < delay_cycles) {
    }
  }
  if (i < n) dst[i] = src[i] + bias;
}

}  // namespace

cudaError_t launch_fill_u32(uint32_t* dst, size_t n, uint32_t seed, cudaStream_t stream) {
  if (n == 0) return cudaSuccess;
  fill_u32_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(dst, n, seed);
  return cudaPeekAtLastError();
}

cudaError_t launch_add_u32(uint32_t* dst, const uint32_t* src, size_t n, uint32_t bias, cudaStream_t stream) {
  if (n == 0) return cudaSuccess;
  add_u32_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(dst, src, n, bias);
  return cudaPeekAtLastError();
}

cudaError_t launch_slow_add_u32(uint32_t* dst, const uint32_t* src, size_t n, uint32_t bias,
                                unsigned long long delay_cycles, cudaStream_t stream) {
  if (n == 0) return cudaSuccess;
  slow_add_u32_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(dst, src, n, bias, delay_cycles);
  return cudaPeekAtLastError();
}

}  // namespace flyx::cuda::paged_test
