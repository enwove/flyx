// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <cstdint>

namespace flyx::cuda {
namespace {
// A coalesced read from mapped host pages. Consume every word and check the sum in the caller.
__global__ void scan(const uint4* src, size_t count, unsigned* check) {
  unsigned sum = 0;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
    const uint4 v = src[i];
    sum += v.x + v.y + v.z + v.w;
  }
  for (int step = 16; step; step >>= 1) sum += __shfl_down_sync(0xffffffff, sum, step);
  if ((threadIdx.x & 31) == 0) atomicAdd(check, sum);
}
}  // namespace
cudaError_t ddr_mapped_read(const void* mapped, size_t bytes, unsigned* check, int sms, cudaStream_t st) {
  (void)cudaGetLastError();
  scan<<<sms * 8, 256, 0, st>>>(static_cast<const uint4*>(mapped), bytes / sizeof(uint4), check);
  return cudaGetLastError();
}
}  // namespace flyx::cuda
