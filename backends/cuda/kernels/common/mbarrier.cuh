// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// mbarriers in shared memory, and the copies that arrive on them (cp.async, TMA): what the pipelined GEMMs' rings of
// stages hand their stages over with.  A barrier is named by its shared address, or by its generic pointer.
// The waits, the byte-counting arrival and the TMA load are sm_90's: a launcher takes such a kernel from sm_90 on.
#pragma once

#include <cstdint>

namespace flyx::cuda {

__device__ __forceinline__ uint32_t saddr(const void* p) { return uint32_t(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
// The inits before it are seen by the block's other threads and by the copies' proxies.
__device__ __forceinline__ void mbar_init_fence() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
}
// One arrival (release).
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
// One arrival that also has the phase wait for `bytes` of TMA copies.
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
#else
  (void)bar;
  (void)bytes;
#endif
}
// The thread's earlier cp.async copies' completion as one arrival, without stalling the thread.
__device__ __forceinline__ void mbar_arrive_copies(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
// Until the phase of this parity completes (acquire).
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n .reg .pred done;\n wait_%=:\n mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
      " @!done bra wait_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
#else
  (void)bar;
  (void)parity;
#endif
}
// mbar_wait, a try's thread suspended for up to 10 ms (the hint is in nanoseconds), not the system's own limit:
// the FP4 tensor-core pipelines' wait (gemm_w4a4.cu, moe_w4a4.cu), and the bf16 prefill GEMM's on gemm_w4a4.cu's ring
// (gemm_prefill_tma.cu).
__device__ __forceinline__ void mbar_wait_suspended(uint32_t bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n.reg .pred done;\nwait_loop_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
      "@done bra wait_done_%=;\nbra wait_loop_%=;\nwait_done_%=:\n}\n" ::"r"(bar),
      "r"(parity), "r"(0x989680u)
      : "memory");
#else
  (void)bar;
  (void)parity;
#endif
}
// The box of `map` (a tensor map in device-readable memory) at (x, y) into shared memory at dst; its bytes complete a
// transaction on bar.  x times the element's bytes must be a multiple of 16.
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const void* map, int x, int y, uint32_t bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
          dst),
      "l"(map), "r"(x), "r"(y), "r"(bar)
      : "memory");
#else
  (void)dst;
  (void)map;
  (void)x;
  (void)y;
  (void)bar;
#endif
}

template <class T>
__device__ __forceinline__ void mbar_init(T* bar, uint32_t count) { mbar_init(saddr(bar), count); }
template <class T>
__device__ __forceinline__ void mbar_arrive(T* bar) { mbar_arrive(saddr(bar)); }
template <class T>
__device__ __forceinline__ void mbar_expect_tx(T* bar, uint32_t bytes) { mbar_expect_tx(saddr(bar), bytes); }
template <class T>
__device__ __forceinline__ void mbar_arrive_copies(T* bar) { mbar_arrive_copies(saddr(bar)); }
template <class T>
__device__ __forceinline__ void mbar_wait(T* bar, uint32_t parity) { mbar_wait(saddr(bar), parity); }
template <class T>
__device__ __forceinline__ void mbar_wait_suspended(T* bar, uint32_t parity) {
  mbar_wait_suspended(saddr(bar), parity);
}
template <class T>
__device__ __forceinline__ void tma_load_2d(void* dst, const void* map, int x, int y, T* bar) {
  tma_load_2d(saddr(dst), map, x, y, saddr(bar));
}

}  // namespace flyx::cuda
