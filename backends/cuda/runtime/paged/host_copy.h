// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// HostTransferEngine owns the pinned storage. A relocation holding a staging
// lease can lend the unused part to a synchronous copy to break a cycle.
//
// One completion rule for every host-aware copy (HostCopyStatus): the source may be reused once the copy reports
// source_released, the destination read once it reports destination_ready, and whatever it does not report is
// finished once `stream` drains. A pinned staging buffer is reused only after the DMA that read or wrote it has
// completed, and never handed to another copy while one of its DMAs is queued. Without pinned staging (no budget,
// no pinned memory, or the lease held: see StagingFallback) a copy takes the driver's pageable path, which keeps
// the same rule, and the engine counts its bytes by reason.
#pragma once

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/host_transfer_engine.h"
#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/paged/staging_ring.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>

namespace flyx::cuda::paged {

using HostMemcpyFn = std::function<void(uint8_t* dst, const uint8_t* src, size_t bytes)>;

// What a host-aware copy has finished when it returns. The two ends finish separately: a pinned copy reads its
// source until `stream` reaches it, while a pageable H2D staged on the host has consumed its source at return and
// still writes its destination from the stream. Whatever is not finished yet is finished once `stream` drains.
struct HostCopyStatus {
  bool source_released = false;    // the source may be overwritten or freed now
  bool destination_ready = false;  // the destination holds the bytes now, with no wait on `stream`
};

namespace host_copy {

inline constexpr HostCopyStatus kQueued{false, false};
inline constexpr HostCopyStatus kSourceReleased{true, false};
inline constexpr HostCopyStatus kFinished{true, true};
inline constexpr size_t kMinStagingBytes = 4096;

// Double-buffered copy through `staging` (two halves when the copy spans more than one), finished at return.
// Each half is reused only after its event shows the DMA that read (H2D) or wrote (D2H) it has completed.
template<cudaMemcpyKind Direction>
HostCopyStatus copy_staged(uint8_t* dst, const uint8_t* src, size_t bytes, cudaStream_t stream, uint8_t* staging,
                           size_t staging_bytes, const HostMemcpyFn& memcpy_fn) {
  static_assert(Direction == cudaMemcpyHostToDevice || Direction == cudaMemcpyDeviceToHost);
  if (!staging || staging_bytes < kMinStagingBytes) {
    CK(cudaMemcpyAsync(dst, src, bytes, Direction, stream));
    CK(cudaStreamSynchronize(stream));
    return kFinished;
  }
  const size_t half = (staging_bytes / 2u) & ~size_t(255u);
  const bool double_buf = bytes > half && half >= kMinStagingBytes;
  const size_t chunk_cap = double_buf ? half : staging_bytes;
  struct Slot {
    uint8_t* data;
    CudaEvent done;
    size_t off = 0, len = 0;
  } slots[2] = {{staging}, {staging + half}};

  auto host_copy = [&](uint8_t* d, const uint8_t* s, size_t n) {
    if (memcpy_fn) {
      memcpy_fn(d, s, n);
    } else {
      std::memcpy(d, s, n);
      // A lent H2D buffer may be write-combined: make the stores visible before the DMA reads them.
      if constexpr (Direction == cudaMemcpyHostToDevice) HostTransferEngine::wc_store_fence();
    }
  };
  auto drain = [&](Slot& slot) {
    if (!slot.len) return;
    CK(cudaEventSynchronize(slot.done));
    if constexpr (Direction == cudaMemcpyDeviceToHost) host_copy(dst + slot.off, slot.data, slot.len);
    slot.len = 0;
  };
  slots[0].done.create();
  if (double_buf) slots[1].done.create();
  try {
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
    // Oldest slot first (`cur` is next to reuse), following the stream's completion order.
    drain(slots[cur]);
    drain(slots[cur ^ 1]);
  } catch (...) {
    // The staging buffer outlives this call only if no queued DMA still touches it.
    (void)cudaStreamSynchronize(stream);
    throw;
  }
  return kFinished;
}

// Staged through the engine's cached staging lease (host copies striped across its workers when large), or
// unstaged when no pinned block can be had (counted under the lease's fallback reason). Finished at return.
template<cudaMemcpyKind Direction>
HostCopyStatus copy_staged_by_lease(HostTransferEngine& xfer, uint8_t* dst, const uint8_t* src, size_t bytes,
                                    cudaStream_t stream) {
  const HostTransferEngine::StagingLease lease = xfer.lease_staging(bytes);
  if (!lease || lease.bytes() < kMinStagingBytes) xfer.record_unstaged(lease.fallback_reason(), bytes);
  // The staging buffer is cached, so no write-combining fence is needed before its H2D DMA.
  const HostMemcpyFn host_copy = [&xfer](uint8_t* d, const uint8_t* s, size_t n) {
    xfer.parallel_memcpy(d, s, n, /*dst_write_combined=*/false);
  };
  return copy_staged<Direction>(dst, src, bytes, stream, lease.data(), lease.bytes(), host_copy);
}

}  // namespace host_copy

inline HostCopyStatus copy_h2d_host_aware(HostTransferEngine& xfer, uint8_t* dev_dst, const uint8_t* host_src,
                                          HostTier src_tier, size_t bytes, cudaStream_t stream) {
  using namespace host_copy;
  if (bytes == 0) return kFinished;
  if (src_tier != HostTier::pageable) {
    CK(cudaMemcpyAsync(dev_dst, host_src, bytes, cudaMemcpyHostToDevice, stream));
    return kQueued;
  }
  // The ring copies each chunk on the host before queueing its DMA, so the source is consumed at return.
  if (xfer.try_copy_pageable_h2d(dev_dst, host_src, bytes, stream)) return kSourceReleased;
  return copy_staged_by_lease<cudaMemcpyHostToDevice>(xfer, dev_dst, host_src, bytes, stream);
}

inline HostCopyStatus copy_d2h_host_aware(HostTransferEngine& xfer, uint8_t* host_dst, HostTier dst_tier,
                                          const uint8_t* dev_src, size_t bytes, cudaStream_t stream) {
  using namespace host_copy;
  if (bytes == 0) return kFinished;
  if (dst_tier != HostTier::pageable) {
    CK(cudaMemcpyAsync(host_dst, dev_src, bytes, cudaMemcpyDeviceToHost, stream));
    return kQueued;
  }
  return copy_staged_by_lease<cudaMemcpyDeviceToHost>(xfer, host_dst, dev_src, bytes, stream);
}

}  // namespace flyx::cuda::paged
