// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {
namespace {

__device__ unsigned long long now_ns() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Holds its stream until the host sets *open (mapped host memory), or for 2 s at most: a host that never opens it
// cannot hold the device.
__global__ void k_probe_gate(const volatile int* open) {
  const unsigned long long t0 = now_ns();
  while (!*open && now_ns() - t0 < 2000000000ull) __nanosleep(256);
}

}  // namespace

void probe_gate(const int* open, cudaStream_t st) { k_probe_gate<<<1, 1, 0, st>>>(open); }

}  // namespace flyx::cuda
