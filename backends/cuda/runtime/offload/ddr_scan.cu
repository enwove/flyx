// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>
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
// Publish a visit ticket to mapped host memory, then wait until the host publishes the same generation.
__global__ void handoff_signal(uint32_t* mapped_ticket, uint32_t generation) {
  ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_system> word(*mapped_ticket);
  word.store(generation, ::cuda::memory_order_release);
}
__global__ void handoff_wait(const uint32_t* mapped_published, uint32_t generation) {
  ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_system> word(*const_cast<uint32_t*>(mapped_published));
  while (int32_t(word.load(::cuda::memory_order_acquire) - generation) < 0) __nanosleep(64);
}
}  // namespace
void ddr_mapped_read(const void* mapped, size_t bytes, unsigned* check, int sms, cudaStream_t st) {
  scan<<<sms * 8, 256, 0, st>>>(static_cast<const uint4*>(mapped), bytes / sizeof(uint4), check);
}
void ddr_handoff_visit(uint32_t* mapped_ticket, const uint32_t* mapped_published, uint32_t generation,
                       cudaStream_t st) {
  handoff_signal<<<1, 1, 0, st>>>(mapped_ticket, generation);
  handoff_wait<<<1, 1, 0, st>>>(mapped_published, generation);
}
}  // namespace flyx::cuda
