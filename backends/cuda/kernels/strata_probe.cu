// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/kernels/kernels.cuh"

namespace flyx::cuda {
namespace {

// Mix the logical element index so adjacent keys and heads get independent scores. In particular,
// selector ties must not send almost every refinement to the beginning of the device prefix.
__device__ uint32_t sample_bits(uint64_t index, uint32_t seed) {
  uint32_t x = uint32_t(index) + uint32_t(index >> 32) * 0x9b705ea5u + seed * 0x7216bdb5u;
  x = (x ^ (x >> 15)) * 0xac9d563bu;
  x = (x ^ (x >> 13)) * 0xd35e4a9du;
  return x ^ (x >> 16);
}

__global__ void k_probe_fill(void* dst, size_t count, ProbeValues type, uint32_t seed, size_t first, int bits) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
    const uint32_t x = sample_bits(first + i, seed);
    const float magnitude = float(1u + (x & 65535u)) * (1.f / 65536.f);
    const float value = (x >> 31) ? -magnitude : magnitude;
    switch (type) {
      case ProbeValues::f16: static_cast<kv16*>(dst)[i] = __float2half_rn(value); break;
      case ProbeValues::e4m3:
        // Sign and a normal, finite E4M3 magnitude in [1/8, 1.875].
        static_cast<uint8_t*>(dst)[i] = uint8_t(((x >> 24) & 0x80u) | 0x20u | (x & 31u));
        break;
      case ProbeValues::scale: static_cast<float*>(dst)[i] = 0.5f + 0.5f * magnitude; break;
      case ProbeValues::codes: static_cast<uint32_t*>(dst)[i] = x ? x : 1u; break;
      case ProbeValues::grid: {
        const float radius = 1.f + magnitude;
        static_cast<__half2*>(dst)[i] = __floats2half2_rn(-radius, 2.f * radius / float(1 << bits));
        break;
      }
      case ProbeValues::f32: static_cast<float*>(dst)[i] = value; break;
    }
  }
}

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

void strata_probe_gate(const int* open, cudaStream_t st) { k_probe_gate<<<1, 1, 0, st>>>(open); }

void strata_probe_fill(void* dst, size_t count, ProbeValues type, uint32_t seed, size_t first, cudaStream_t st,
                       int bits) {
  if (count == 0) return;
  constexpr unsigned threads = 256;
  const size_t blocks = 1 + (count - 1) / threads;
  k_probe_fill<<<unsigned(blocks < 65535 ? blocks : 65535), threads, 0, st>>>(dst, count, type, seed, first, bits);
}

}  // namespace flyx::cuda
