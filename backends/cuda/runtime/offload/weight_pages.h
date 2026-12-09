// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "backends/cuda/runtime/offload/staging_ring.h"

#include <utility>

namespace flyx::cuda {

struct WeightPageTiming {
  double create = 0, release = 0, map = 0, unmap = 0, access = 0, copy = 0, sync = 0, wall = 0;
  double donor_remap = 0, host_materialize = 0;
  size_t copied = 0, backing = 0, handles = 0;
  size_t pool_bytes = 0, pool_reclaimable_before = 0, pool_reclaimable_after = 0;
};

struct WeightSwapTiming {
  size_t host = 0, gpu_host = 0, device_to_host = 0, host_to_device = 0, device_to_device = 0;
  size_t submissions = 0, fences = 0;
  double submit_ms = 0, fence_ms = 0, host_ms = 0, plan_ms = 0;

  void copy(void* dest, const void* source, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream);
  void wait(cudaStream_t stream);
  void swap_host(uint8_t* a, uint8_t* b, uint8_t* scratch, size_t bytes);
  void report(size_t slots) const;
};

// Physical GPU pages keep the kernels' fixed addresses over residency changes.
// Host-backed pages keep their DMA alias even while the GPU has the active mapping.
class WeightPages {
 public:
  struct Chunk {
    size_t offset = 0, bytes = 0;
    bool resident() const { return device != 0; }

   private:
    friend class WeightPages;
    uint64_t device = 0;
    bool granular = false;
    size_t host_mapped = 0;
    std::vector<uint64_t> host;
    size_t host_slots() const { return granular ? host.size() : 1; }
    size_t host_granule() const { return bytes / host_slots(); }
  };
  struct Placement {
    size_t bytes;
    bool resident;
    bool cached = false;
    bool granular_host = false;  // a whole dense band can lend individual pinned slots
  };
  struct Change {
    WeightPages* plane;
    size_t first, end;  // a contiguous range of chunks, all changing in the same direction
    bool to_device;
    flyx_weight_kind kind;
  };
  struct Exchange { size_t a, b; };  // byte offsets of two expert slots

  WeightPages() = default;
  WeightPages(const WeightPages&) = delete;
  WeightPages& operator=(const WeightPages&) = delete;
  ~WeightPages();
  void bind(std::span<const Placement> placement, bool map_host_for_upload = true);
  uint8_t* data() const { return reinterpret_cast<uint8_t*>(object_); }
  uint8_t* host_data() const { return reinterpret_cast<uint8_t*>(host_); }
  std::span<const Chunk> chunks() const { return chunks_; }
  size_t bytes() const { return bytes_; }
  size_t pinned_bytes() const;
  size_t unbacked_prefix_bytes(size_t prefix) const;
  size_t reclaimable_pinned_bytes() const;
  // Cache this resident chunk at load. Every serving-time demotion requires room
  // for a canonical copy; a resident chunk with a cache needs no D2H transfer.
  void pin(size_t chunk);
  bool has_host(size_t chunk) const;
  void enable_cpu_access();
  void exchange_slots(std::span<const Exchange> swaps, size_t bytes, cudaStream_t stream, WeightSwapTiming& timing);
  void map_host_on_read();
  void copy_to(uint8_t* dest, size_t bytes, cudaStream_t stream) const;
  void copy_range_to(size_t src_off, void* dest, size_t len, cudaStream_t stream) const;
  size_t release_resident_host_caches() noexcept;
  void clear() noexcept;
  void measure(cudaStream_t stream, WeightPageTiming* to_device, WeightPageTiming* to_host) const;

  static void move(std::span<const Change> changes, std::span<WeightPages* const> pool, cudaStream_t stream,
                   WeightPageTiming (&out)[2][FLYX_WEIGHT_KINDS],
                   const std::function<void()>& publish, bool* restore_failed,
                   const std::function<void()>& prepare = {},
                   const std::function<void(WeightPages*)>& prepare_plane = {});
  static void report(flyx_bmodel* model, const WeightPageTiming (&timing)[2][FLYX_WEIGHT_KINDS],
                     flyx_layer_residency_cost& cost);

 private:
  std::vector<Chunk> chunks_;
  uintptr_t object_ = 0, host_ = 0;
  size_t bytes_ = 0, granule_ = 0;
  bool cpu_access_ = false;
};

// How a move's destination pinned slots split between spare reuse and fresh allocation.
// Reuse is an optimisation (it avoids a cuMemCreate per slot); the hard limit is the system commit
// limit, which creation itself enforces. A layout that fits the device budget can still leave
// spare short (measured: 137 granules on the 32K forced shape), so the remainder is allocated
// fresh, never refused on the spare estimate alone. Returns {reused_from_spare, fresh}.
inline std::pair<size_t, size_t> plan_pinned_slots(size_t demand, size_t spare) {
  const size_t reused = demand < spare ? demand : spare;
  return {reused, demand - reused};
}

}  // namespace flyx::cuda
