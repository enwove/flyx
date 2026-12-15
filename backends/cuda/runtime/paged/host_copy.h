// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Bidirectional host-tier-aware CUDA copy helpers (pinned direct DMA vs pageable double-buffered bounce).
//
// Shared by M1 (paged KV reload / retirement / pageable write-back) and M2 (symmetric single-copy moves and
// deadlock-free PhaseTransitionExecutor).
#pragma once

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/host_transfer_engine.h"
#include "backends/cuda/runtime/paged/object_table.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>

namespace flyx::cuda::paged {

using HostMemcpyFn = std::function<void(uint8_t* dst, const uint8_t* src, size_t bytes)>;

// Pinned transfers return false with DMA still queued. Pageable transfers drain both slots before returning.
template<cudaMemcpyKind Direction>
inline bool copy_host_aware(uint8_t* dst, const uint8_t* src, HostTier tier, size_t bytes, cudaStream_t stream,
                            uint8_t* bounce_pinned, size_t bounce_bytes, const HostMemcpyFn& memcpy_fn) {
  static_assert(Direction == cudaMemcpyHostToDevice || Direction == cudaMemcpyDeviceToHost);
  if (bytes == 0) return true;
  if (tier != HostTier::pageable) {
    CK(cudaMemcpyAsync(dst, src, bytes, Direction, stream));
    return false;
  }

  constexpr size_t kMinBounce = size_t(2) << 20;
  constexpr size_t kDefaultBounce = size_t(32) << 20;
  uint8_t* owned_bounce = nullptr;
  if (!bounce_pinned || bounce_bytes < kMinBounce) {
    bounce_bytes = std::min(bytes, kDefaultBounce);
    if (bounce_bytes < size_t(64) << 10) bounce_bytes = size_t(64) << 10;
    bounce_bytes = (bounce_bytes + 4095u) & ~size_t(4095u);
    constexpr size_t kMinFallbackBounce = size_t(256) << 10;
    cudaError_t err = cudaErrorMemoryAllocation;
    for (size_t try_b = bounce_bytes;;) {
      err = cudaHostAlloc(reinterpret_cast<void**>(&owned_bounce), try_b, cudaHostAllocDefault);
      if (err == cudaSuccess) {
        bounce_bytes = try_b;
        break;
      }
      owned_bounce = nullptr;
      if (err != cudaErrorMemoryAllocation || try_b <= kMinFallbackBounce) break;
      (void)cudaGetLastError();
      try_b = std::max(kMinFallbackBounce, ((try_b / 2u) + 4095u) & ~size_t(4095u));
    }
    if (err != cudaSuccess) {
      if (err == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        // Zero-bounce fallback when OS pinned RAM is completely exhausted: direct pageable copy + sync.
        CK(cudaMemcpyAsync(dst, src, bytes, Direction, stream));
        CK(cudaStreamSynchronize(stream));
        return true;
      }
      CK(err);
    }
    bounce_pinned = owned_bounce;
  }

  const size_t half = std::max<size_t>(1, (bounce_bytes / 2u) & ~size_t(255u));
  const bool double_buf = (bytes > half && bounce_bytes >= 2 * half && half >= 4096);
  const size_t chunk_cap = double_buf ? half : bounce_bytes;
  struct Slot {
    uint8_t* data;
    cudaEvent_t done = nullptr;
    size_t off = 0, len = 0;
  } slots[2] = {{bounce_pinned}, {bounce_pinned + half}};

  auto host_copy = [&](uint8_t* d, const uint8_t* s, size_t n) {
    if (memcpy_fn) {
      memcpy_fn(d, s, n);
    } else {
      std::memcpy(d, s, n);
      if constexpr (Direction == cudaMemcpyHostToDevice) HostTransferEngine::wc_store_fence();
    }
  };
  auto drain = [&](Slot& slot) {
    if (!slot.len) return;
    CK(cudaEventSynchronize(slot.done));
    if constexpr (Direction == cudaMemcpyDeviceToHost) host_copy(dst + slot.off, slot.data, slot.len);
    slot.len = 0;
  };

  try {
    CK(cudaEventCreateWithFlags(&slots[0].done, cudaEventDisableTiming));
    if (double_buf) CK(cudaEventCreateWithFlags(&slots[1].done, cudaEventDisableTiming));
    int cur = 0;
    for (size_t off = 0; off < bytes;) {
      Slot& slot = slots[cur];
      drain(slot);
      const size_t n = std::min(bytes - off, chunk_cap);
      if constexpr (Direction == cudaMemcpyHostToDevice) {
        host_copy(slot.data, src + off, n);
        CK(cudaMemcpyAsync(dst + off, slot.data, n, Direction, stream));
      } else {
        CK(cudaMemcpyAsync(slot.data, src + off, n, Direction, stream));
      }
      CK(cudaEventRecord(slot.done, stream));
      slot.off = off;
      slot.len = n;
      off += n;
      if (double_buf) cur ^= 1;
    }
    for (auto& slot : slots) drain(slot);
  } catch (...) {
    (void)cudaStreamSynchronize(stream);
    for (auto& slot : slots)
      if (slot.done) (void)cudaEventDestroy(slot.done);
    if (owned_bounce) (void)cudaFreeHost(owned_bounce);
    throw;
  }

  for (auto& slot : slots)
    if (slot.done) CK(cudaEventDestroy(slot.done));
  if (owned_bounce) CK(cudaFreeHost(owned_bounce));
  return true;
}

inline bool copy_d2h_host_aware(uint8_t* host_dst, HostTier dst_tier, const uint8_t* dev_src, size_t bytes,
                                cudaStream_t stream, uint8_t* bounce_pinned = nullptr, size_t bounce_bytes = 0,
                                const HostMemcpyFn& memcpy_fn = {}) {
  return copy_host_aware<cudaMemcpyDeviceToHost>(host_dst, dev_src, dst_tier, bytes, stream, bounce_pinned,
                                                bounce_bytes, memcpy_fn);
}

inline bool copy_h2d_host_aware(uint8_t* dev_dst, const uint8_t* host_src, HostTier src_tier, size_t bytes,
                                cudaStream_t stream, uint8_t* bounce_pinned = nullptr, size_t bounce_bytes = 0,
                                const HostMemcpyFn& memcpy_fn = {}) {
  return copy_host_aware<cudaMemcpyHostToDevice>(dev_dst, host_src, src_tier, bytes, stream, bounce_pinned,
                                                bounce_bytes, memcpy_fn);
}

}  // namespace flyx::cuda::paged
