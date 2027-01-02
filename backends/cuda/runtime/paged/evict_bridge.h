// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a pass asks about the evictions of the phase switch before it: the arena's bytes they still read, the host
// copies they still write.  PagedRuntime answers.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

namespace flyx::cuda::paged {

// An object whose only copy a pull left in the arena, whole, at its place in the decode pool.
struct PromotedArenaSlot {
  int object = -1;
  size_t offset = 0;
  size_t bytes = 0;
};

struct EvictFenceBridge {
  virtual ~EvictFenceBridge() = default;
  virtual bool has_pending_eviction_for_object(int object) const noexcept = 0;
  virtual void wait_evict_fences_for_range(cudaStream_t stream, size_t lo, size_t hi) = 0;
  virtual void wait_evict_for_object(int object, cudaStream_t stream, bool host_cpu_read) = 0;
  virtual bool poll_evict_object_ready(int object) = 0;
  virtual void poll_evictions() = 0;
  virtual void drain_evictions() = 0;
  virtual void record_promoted_slots(const std::vector<PromotedArenaSlot>& slots) = 0;
};

}  // namespace flyx::cuda::paged
