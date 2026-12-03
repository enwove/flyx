// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <cstdint>

namespace flyx::cuda {
namespace {
__device__ __forceinline__ uint64_t gpu_globaltimer_ns() {
  uint64_t t = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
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
// Publish a visit ticket to mapped host memory, then wait until the host publishes the same generation,
// sets mapped_abort, or deadline_ns elapses.
__global__ void handoff_signal(uint32_t* mapped_ticket, uint32_t generation) {
  ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_system> word(*mapped_ticket);
  word.store(generation, ::cuda::memory_order_release);
}
__global__ void handoff_wait(const uint32_t* mapped_published, const uint32_t* mapped_abort,
                             uint32_t* mapped_timed_out, uint32_t generation, uint64_t deadline_ns) {
  ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_system> pub(*const_cast<uint32_t*>(mapped_published));
  ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_system> abort(*const_cast<uint32_t*>(mapped_abort));
  const uint64_t t0 = deadline_ns ? gpu_globaltimer_ns() : 0;
  while (int32_t(pub.load(::cuda::memory_order_acquire) - generation) < 0) {
    if (abort.load(::cuda::memory_order_acquire) != 0) return;
    if (deadline_ns && gpu_globaltimer_ns() - t0 >= deadline_ns) {
      if (mapped_timed_out) {
        ::cuda::atomic_ref<uint32_t, ::cuda::thread_scope_system> to(*mapped_timed_out);
        to.store(1u, ::cuda::memory_order_release);
      }
      return;
    }
    __nanosleep(64);
  }
}
}  // namespace
cudaError_t ddr_mapped_read(const void* mapped, size_t bytes, unsigned* check, int sms, cudaStream_t st) {
  (void)cudaGetLastError();
  scan<<<sms * 8, 256, 0, st>>>(static_cast<const uint4*>(mapped), bytes / sizeof(uint4), check);
  return cudaGetLastError();
}
cudaError_t ddr_handoff_visit(uint32_t* mapped_ticket, const uint32_t* mapped_published, const uint32_t* mapped_abort,
                              uint32_t* mapped_timed_out, uint32_t generation, uint64_t deadline_ns, cudaStream_t st) {
  (void)cudaGetLastError();
  handoff_signal<<<1, 1, 0, st>>>(mapped_ticket, generation);
  const cudaError_t sig = cudaGetLastError();
  if (sig != cudaSuccess) return sig;
  handoff_wait<<<1, 1, 0, st>>>(mapped_published, mapped_abort, mapped_timed_out, generation, deadline_ns);
  return cudaGetLastError();
}
}  // namespace flyx::cuda
