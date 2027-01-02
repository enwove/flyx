// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Host side the kernel families share: options and scratch of a launch, where
// a fused producer leaves a GEMM's input, programmatic dependent launch.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <string>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

__host__ __device__ constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }

// The launch's scratch (aborts when it has none; its members: launchers/scratch.cuh); its options: opts
// (launchers/options.cuh).
const Scratch& scratch(const Launch& L);
// Whether the launch's options turn programmatic dependent launch on (KernelOptions::pdl): asked here so that a kernel
// that reads no option of its own is not rebuilt with every new one.
bool pdl_on(const Launch& L);
// Aborts with a message when n elements do not fit (a sizing bug in the backend, not a condition to recover from).
void check_fits(size_t n, size_t cap, const char* what);
// Where a fused producer leaves `rows` rows of K values for gemm_presplit / gemm_fp4_presplit.
Out split_out(const Launch& L, int rows, int K, bool q8 = false);
// A sequence's slice starting at `row_offset` inside a `total_rows` presplit buffer (batched rounds).
Out split_out_slice(const Launch& L, int total_rows, int row_offset, int K, bool q8 = false);
// Cached device hardware queries (single-GPU backend).
int device_sm_count();
// Whether the device's tensor cores sum binary16 products in float32 at half the rate they sum them in binary16: the
// GeForce cards of every generation (their FP16 tensor rate is quoted for each sum), not the others.
bool tensor_cores_halve_f32();
size_t device_l2_cache_bytes();
size_t device_max_smem_optin();
// Pack float32 rows [rows][ldx] into contiguous bf16 rows [rows][K] (K even).
void rows_to_bf16(const float* x, int ldx, int rows, int K, bf16* out, cudaStream_t st);

// Opt in to the maximum dynamic shared memory a kernel's block may request beside its static shared memory.
template <class Kernel>
int optin_dynamic_smem(Kernel kernel) {
  int optin = int(device_max_smem_optin());
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, kernel) == cudaSuccess)
    optin = std::max(0, optin - int(fa.sharedSizeBytes));
  else
    cudaGetLastError();
  if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, optin) != cudaSuccess) {
    cudaGetLastError();
    optin = 48 * 1024 - int(fa.sharedSizeBytes);
  }
  return std::max(0, optin);
}

// Request `bytes` of dynamic shared memory (and optionally max shared carveout) on a kernel.
template <class Kernel>
bool set_dynamic_smem(Kernel kernel, size_t bytes, bool max_carveout = false) {
  if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (max_carveout) {
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                             int(cudaSharedmemCarveoutMaxShared)) != cudaSuccess)
      cudaGetLastError();
  }
  return true;
}

// The least preferred shared memory carveout (percent of an SM's shared memory) at which blocks of `threads` threads of
// a kernel of these attributes keep as many blocks an SM as the most shared memory gives them, the rest of the SM's
// L1 / shared memory as L1: the occupancy calculator (cuda_occupancy.h) searched over the preferences that hold one
// block at least (the driver overrides a smaller one), which sets nothing on the kernel.  -1 where it does not know the
// device or no block fits: the driver's choice.
int least_carveout(const cudaFuncAttributes& kernel, int threads);

// The least preferred carveout (percent of an SM's shared memory) that holds one block of `smem` dynamic bytes; -1
// where the device does not say its shared memory or a block takes more: the driver's choice.
int one_block_carveout(size_t smem);

// Active blocks of `kernel` resident across the GPU at once.
template <class Kernel>
int resident_blocks(Kernel kernel, int threads, size_t smem = 0) {
  int per_sm = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, threads, smem);
  return std::max(per_sm, 1) * device_sm_count();
}

// Wave-balanced persistent grid size: fewest blocks that take the same number of passes as `resident`.
inline int balanced_grid(int work_items, int per_block, int resident) {
  const int grid = std::min(ceil_div(work_items, per_block), resident);
  const int passes = ceil_div(work_items, grid * per_block);
  return ceil_div(work_items, per_block * passes);
}

// Lock-free-read cache for resident_blocks() keyed by dynamic shared memory size (a handful of K values per model).
struct ResidentCache {
  struct Entry {
    size_t smem = 0;
    int resident = 0;
    std::atomic<bool> ready{false};
  };
  Entry slots[8]{};
  std::mutex mu;

  template <class Kernel>
  int get(Kernel kernel, int threads, size_t smem) {
    for (int i = 0; i < 8; ++i) {
      if (!slots[i].ready.load(std::memory_order_acquire)) break;
      if (slots[i].smem == smem) return slots[i].resident;
    }
    const int resident = resident_blocks(kernel, threads, smem);
    std::lock_guard<std::mutex> lock(mu);
    for (int i = 0; i < 8; ++i) {
      if (slots[i].ready.load(std::memory_order_relaxed)) {
        if (slots[i].smem == smem) return slots[i].resident;
        continue;
      }
      slots[i].smem = smem;
      slots[i].resident = resident;
      slots[i].ready.store(true, std::memory_order_release);
      break;
    }
    return resident;
  }
};

// A launch as a programmatic dependent of the kernel before it on the stream where `dependent` (and sm_90+), an
// ordinary one otherwise; carveout as launch_dependent_carved's.  The launches below pass KernelOptions::pdl; a kernel
// that is a dependent in some of its launches only passes its own (a round's relative attention after its far kernel:
// where KernelOptions::pdl is on and the launch has that kernel and the counters).
template <class... KArgs, class... Args>
void launch_dependent_if(bool dependent, void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, int carveout,
                         cudaStream_t st, Args... args) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[2]{};
  unsigned n = 0;
  if (dependent && sm90_or_newer()) {
    at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[n++].val.programmaticStreamSerializationAllowed = 1;
  }
  if (carveout >= 0) {
    at[n].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
    at[n++].val.sharedMemCarveout = unsigned(carveout);
  }
  cfg.attrs = at;
  cfg.numAttrs = n;
  const auto err = cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
  if (err != cudaSuccess) throw std::runtime_error(std::string("cudaLaunchKernelEx: ") + cudaGetErrorString(err));
}

// A launch as a programmatic dependent of the kernel before it (KernelOptions::pdl, sm_90+): it may start while
// that one finishes and waits (pdl_wait) before reading what it wrote. On by GPU: the RTX 5090's
// table turns it on (Qwen3.8-27B: plain +0.9%, MTP +2.3%); elsewhere off (Qwen3.5-4B NVFP4 in 2026-11: +0.7% plain
// decode, 16-row rounds 4% slower).  carveout: this launch's preferred shared memory carveout (percent of an SM's
// shared memory, least_carveout; a graph's kernel node keeps it), -1 none: the driver's choice.  It changes no
// instruction.
template <class... KArgs, class... Args>
void launch_dependent_carved(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, int carveout,
                             const Launch& L, Args... args) {
  launch_dependent_if(pdl_on(L), kernel, grid, block, smem, carveout, L.st, args...);
}

template <class... KArgs, class... Args>
void launch_dependent_smem(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, const Launch& L, Args... args) {
  launch_dependent_carved(kernel, grid, block, smem, -1, L, args...);
}

template <class... KArgs, class... Args>
void launch_dependent(void (*kernel)(KArgs...), dim3 grid, dim3 block, const Launch& L, Args... args) {
  launch_dependent_carved(kernel, grid, block, 0, -1, L, args...);
}

}  // namespace flyx::cuda
