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

// Copy `bytes` from device `dev_src` to host `host_dst`.
// - HostTier::pinned (or non-pageable): enqueues one async cudaMemcpyAsync(D2H) on `stream` and returns false
//   (caller must synchronize `stream` before reading `host_dst` or releasing `dev_src`).
// - HostTier::pageable: pipelines 2-slot double-buffered D2H -> bounce_pinned -> memcpy(host_dst) and drains
//   before returning true (all bytes have landed in `host_dst` on return).
inline bool copy_d2h_host_aware(uint8_t* host_dst, HostTier dst_tier, const uint8_t* dev_src, size_t bytes,
                                cudaStream_t stream, uint8_t* bounce_pinned = nullptr, size_t bounce_bytes = 0,
                                const HostMemcpyFn& memcpy_fn = {}) {
  if (bytes == 0) return true;
  if (dst_tier != HostTier::pageable) {
    CK(cudaMemcpyAsync(host_dst, dev_src, bytes, cudaMemcpyDeviceToHost, stream));
    return false;
  }

  constexpr size_t kMinBounce = size_t(2) << 20;
  constexpr size_t kDefaultBounce = size_t(32) << 20;
  uint8_t* owned_bounce = nullptr;
  if (!bounce_pinned || bounce_bytes < kMinBounce) {
    bounce_bytes = std::min(bytes, kDefaultBounce);
    if (bounce_bytes < size_t(64) << 10) bounce_bytes = size_t(64) << 10;
    bounce_bytes = (bounce_bytes + 4095u) & ~size_t(4095u);
    CK(cudaHostAlloc(reinterpret_cast<void**>(&owned_bounce), bounce_bytes, cudaHostAllocDefault));
    bounce_pinned = owned_bounce;
  }

  const size_t half = std::max<size_t>(1, (bounce_bytes / 2u) & ~size_t(255u));
  const bool double_buf = (bytes > half && bounce_bytes >= 2 * half && half >= 4096);
  const size_t chunk_cap = double_buf ? half : bounce_bytes;
  uint8_t* slots[2] = {bounce_pinned, double_buf ? (bounce_pinned + half) : bounce_pinned};
  cudaEvent_t ev[2] = {nullptr, nullptr};
  size_t pending_off[2] = {0, 0};
  size_t pending_len[2] = {0, 0};
  bool pending[2] = {false, false};

  auto do_copy = [&](uint8_t* d, const uint8_t* s, size_t n) {
    if (memcpy_fn) memcpy_fn(d, s, n);
    else std::memcpy(d, s, n);
  };

  try {
    CK(cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming));
    if (double_buf) CK(cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming));

    size_t off = 0;
    int idx = 0;
    while (off < bytes) {
      const int cur = double_buf ? (idx & 1) : 0;
      if (pending[cur]) {
        CK(cudaEventSynchronize(ev[cur]));
        do_copy(host_dst + pending_off[cur], slots[cur], pending_len[cur]);
        pending[cur] = false;
      }
      const size_t n = std::min(bytes - off, chunk_cap);
      CK(cudaMemcpyAsync(slots[cur], dev_src + off, n, cudaMemcpyDeviceToHost, stream));
      CK(cudaEventRecord(ev[cur], stream));
      pending_off[cur] = off;
      pending_len[cur] = n;
      pending[cur] = true;
      off += n;
      ++idx;
    }
    for (int s = 0; s < 2; ++s) {
      if (pending[s]) {
        CK(cudaEventSynchronize(ev[s]));
        do_copy(host_dst + pending_off[s], slots[s], pending_len[s]);
        pending[s] = false;
      }
    }
  } catch (...) {
    (void)cudaStreamSynchronize(stream);
    for (int s = 0; s < 2; ++s) {
      if (ev[s]) (void)cudaEventDestroy(ev[s]);
    }
    if (owned_bounce) (void)cudaFreeHost(owned_bounce);
    throw;
  }

  for (int s = 0; s < 2; ++s) {
    if (ev[s]) CK(cudaEventDestroy(ev[s]));
  }
  if (owned_bounce) CK(cudaFreeHost(owned_bounce));
  return true;
}

// Copy `bytes` from host `host_src` to device `dev_dst`.
// - HostTier::pinned (or non-pageable): enqueues one async cudaMemcpyAsync(H2D) on `stream` and returns false.
// - HostTier::pageable: pipelines 2-slot double-buffered memcpy(host_src -> bounce_pinned) -> H2D on `stream`
//   and synchronizes `stream` before returning true (safe to release `host_src` or `bounce_pinned` immediately).
inline bool copy_h2d_host_aware(uint8_t* dev_dst, const uint8_t* host_src, HostTier src_tier, size_t bytes,
                                cudaStream_t stream, uint8_t* bounce_pinned = nullptr, size_t bounce_bytes = 0,
                                const HostMemcpyFn& memcpy_fn = {}) {
  if (bytes == 0) return true;
  if (src_tier != HostTier::pageable) {
    CK(cudaMemcpyAsync(dev_dst, host_src, bytes, cudaMemcpyHostToDevice, stream));
    return false;
  }

  constexpr size_t kMinBounce = size_t(2) << 20;
  constexpr size_t kDefaultBounce = size_t(32) << 20;
  uint8_t* owned_bounce = nullptr;
  if (!bounce_pinned || bounce_bytes < kMinBounce) {
    bounce_bytes = std::min(bytes, kDefaultBounce);
    if (bounce_bytes < size_t(64) << 10) bounce_bytes = size_t(64) << 10;
    bounce_bytes = (bounce_bytes + 4095u) & ~size_t(4095u);
    // Cached pinned H2D bounce avoids OS/WDDM PAT write-combining attribute flips on alloc/free while sustaining full
    // PCIe H2D DMA and staging throughput.
    CK(cudaHostAlloc(reinterpret_cast<void**>(&owned_bounce), bounce_bytes, cudaHostAllocDefault));
    bounce_pinned = owned_bounce;
  }

  const size_t half = std::max<size_t>(1, (bounce_bytes / 2u) & ~size_t(255u));
  const bool double_buf = (bytes > half && bounce_bytes >= 2 * half && half >= 4096);
  const size_t chunk_cap = double_buf ? half : bounce_bytes;
  uint8_t* slots[2] = {bounce_pinned, double_buf ? (bounce_pinned + half) : bounce_pinned};
  cudaEvent_t ev[2] = {nullptr, nullptr};
  bool pending[2] = {false, false};

  auto do_copy = [&](uint8_t* d, const uint8_t* s, size_t n) {
    if (memcpy_fn) {
      memcpy_fn(d, s, n);
    } else {
      std::memcpy(d, s, n);
      HostTransferEngine::wc_store_fence();
    }
  };

  try {
    CK(cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming));
    if (double_buf) CK(cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming));

    size_t off = 0;
    int idx = 0;
    while (off < bytes) {
      const int cur = double_buf ? (idx & 1) : 0;
      if (pending[cur]) {
        CK(cudaEventSynchronize(ev[cur]));
        pending[cur] = false;
      }
      const size_t n = std::min(bytes - off, chunk_cap);
      do_copy(slots[cur], host_src + off, n);
      CK(cudaMemcpyAsync(dev_dst + off, slots[cur], n, cudaMemcpyHostToDevice, stream));
      CK(cudaEventRecord(ev[cur], stream));
      pending[cur] = true;
      off += n;
      ++idx;
    }
    for (int s = 0; s < 2; ++s) {
      if (pending[s]) {
        CK(cudaEventSynchronize(ev[s]));
        pending[s] = false;
      }
    }
  } catch (...) {
    (void)cudaStreamSynchronize(stream);
    for (int s = 0; s < 2; ++s) {
      if (ev[s]) (void)cudaEventDestroy(ev[s]);
    }
    if (owned_bounce) (void)cudaFreeHost(owned_bounce);
    throw;
  }

  for (int s = 0; s < 2; ++s) {
    if (ev[s]) CK(cudaEventDestroy(ev[s]));
  }
  if (owned_bounce) CK(cudaFreeHost(owned_bounce));
  return true;
}

}  // namespace flyx::cuda::paged
