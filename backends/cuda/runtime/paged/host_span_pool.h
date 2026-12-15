// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// One host span allocator for both host pools, in plain C++ (tested without a GPU:
// tests/backends/cuda/runtime/paged/host_span_pool_test.cpp).
//
// A pool reserves one virtual range of va_capacity_bytes and maps it in coarse chunks of granule_bytes through its
// backing's callbacks: the pinned pool's cuMemCreate(HOST) + cuMemMap + cuMemSetAccess per chunk, the pageable pool's
// VirtualAlloc(MEM_COMMIT) / mmap commit per chunk.  The mapped part is always a prefix [0, mapped_bytes) of the range,
// never past budget_bytes (rounded down to a granule) or the reservation, so trimming is "unmap the empty chunks at the
// top".  Inside it, spans are 256-byte aligned and the free spans are kept fully coalesced (one canonical free list for
// a given set of live spans, which is what makes a failed batch's rollback exact):
//   - persistent spans take the lowest free span that fits (first fit from the bottom), so they pack low;
//   - transient spans (a step's scratch, a tier move's bounce) take the highest free span that fits and are carved from
//     its top, so once they are freed the top chunks are empty again and trim_to can give them back.
// A batch is all or nothing: if any span of it does not fit the budget or a map callback refuses or throws, every
// span it took is freed and every chunk it mapped is unmapped again, and the pool is as it was before the call.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <vector>

namespace flyx::cuda::paged {

enum class HostSpanLifetime : uint8_t { persistent, transient };

struct HostSpan {
  static constexpr size_t kNone = std::numeric_limits<size_t>::max();
  size_t offset = kNone;   // from the start of the pool's range
  size_t bytes = 0;        // what the span holds: requested rounded up to 256 bytes
  size_t requested = 0;    // what was asked for
  HostSpanLifetime lifetime = HostSpanLifetime::persistent;
  uint32_t tag = 0;        // the caller's (an object class, a tier); telemetry only
  bool valid() const { return offset != kNone; }
  size_t end() const { return offset + bytes; }
};

struct HostSpanRequest {
  size_t bytes = 0;
  HostSpanLifetime lifetime = HostSpanLifetime::persistent;
  uint32_t tag = 0;
};

// Where a pool's bytes come from.  map_chunk(offset, bytes) maps one chunk (bytes == granule_bytes, offset a multiple of
// it) and returns false when it cannot (or throws); unmap_chunk undoes exactly one earlier map_chunk and must not fail.
struct HostSpanBacking {
  size_t granule_bytes = size_t(2) << 20;
  size_t va_capacity_bytes = 0;  // the reserved range; rounded down to a granule
  size_t budget_bytes = 0;       // the mapped bytes' cap; rounded down to a granule
  std::function<bool(size_t offset, size_t bytes)> map_chunk;
  std::function<void(size_t offset, size_t bytes)> unmap_chunk;
};

enum class HostSpanStatus : uint8_t {
  ok,
  invalid_request,  // zero bytes, or an empty batch
  over_budget,      // the chunks it needs would pass budget_bytes
  over_capacity,    // the chunks it needs would pass the reserved range
  map_failed,       // map_chunk returned false
};

struct HostSpanStats {
  size_t live_spans = 0;
  size_t live_bytes = 0;  // 256-aligned bytes the live spans hold
  size_t requested_live_bytes = 0;
  size_t persistent_live_bytes = 0;
  size_t transient_live_bytes = 0;
  size_t transient_live_spans = 0;
  size_t mapped_bytes = 0;
  size_t mapped_chunks = 0;
  size_t budget_bytes = 0;  // the cap mapped_bytes keeps under (a granule multiple)
  size_t free_bytes = 0;    // mapped_bytes - live_bytes
  size_t free_spans = 0;
  size_t largest_free_bytes = 0;
  size_t trimmable_bytes = 0;  // empty whole chunks at the top of the mapped prefix
  double fragmentation = 0.0;  // 1 - largest_free_bytes / free_bytes (0 when nothing is free)
  size_t high_watermark_live_bytes = 0;
  size_t high_watermark_mapped_bytes = 0;
  uint64_t map_calls = 0;
  uint64_t unmap_calls = 0;
  uint64_t failed_allocs = 0;
  uint64_t unmap_failures = 0;  // an unmap_chunk that threw (its chunk stays mapped)
};

struct HostSpanTrim {
  size_t unmapped_bytes = 0;
  size_t mapped_bytes = 0;  // after the trim
  bool over_budget = false;  // a live span sits above the new budget: mapped_bytes stays past it until it is freed
};

class HostSpanPool {
 public:
  static constexpr size_t kAlign = 256;

  explicit HostSpanPool(HostSpanBacking backing);
  ~HostSpanPool();  // unmaps every chunk still mapped (top down)
  HostSpanPool(const HostSpanPool&) = delete;
  HostSpanPool& operator=(const HostSpanPool&) = delete;

  // One span; an invalid span (and *status) when it cannot be had.  A throwing map_chunk rethrows after the rollback.
  HostSpan alloc(size_t bytes, uint32_t tag = 0, HostSpanLifetime lifetime = HostSpanLifetime::persistent,
                 HostSpanStatus* status = nullptr);
  // Every span or none (empty result, *status the first failure's).  The spans come back in the requests' order.
  std::vector<HostSpan> alloc_batch(const std::vector<HostSpanRequest>& requests, HostSpanStatus* status = nullptr);
  // Frees a live span (its bytes coalesce with their free neighbours); false for a span that is not live as given.
  // Chunks stay mapped: trim_to gives them back.
  bool free(const HostSpan& span);
  // Frees every transient span (the end of a step's scratch); returns how many.
  size_t free_transients();
  // Sets the budget and unmaps the empty chunks at the top of the mapped prefix down to it.  Only whole empty chunks
  // are unmapped; a live span above the new budget keeps its chunk (and those below it) mapped.
  HostSpanTrim trim_to(size_t new_budget_bytes);

  std::optional<HostSpan> lookup(size_t offset) const;
  HostSpanStats stats() const;
  size_t granule_bytes() const { return granule_; }
  size_t va_capacity_bytes() const { return capacity_; }
  size_t mapped_bytes() const { return mapped_end_; }
  size_t budget_bytes() const { return budget_cap_; }
  const std::map<size_t, size_t>& free_spans() const { return free_; }
  // The free list is canonical (sorted, disjoint, coalesced, inside the mapped prefix) and free + live tile it.
  bool check_invariants() const;

 private:
  HostSpanStatus alloc_one(const HostSpanRequest& request, HostSpan* out);
  HostSpanStatus grow_for(size_t need);  // maps chunks at the top until the top free span holds `need`
  // Frees `taken`, unmaps back to `mapped_before` and restores the live high watermark (the mapped one keeps the peak
  // that was committed).
  void rollback(const std::vector<HostSpan>& taken, size_t mapped_before, size_t hw_live_before);
  void unmap_top_to(size_t target, bool swallow);
  void insert_free(size_t offset, size_t bytes);
  void take_free(size_t offset, size_t bytes);  // carves [offset, offset+bytes) out of the free span holding it
  void release(HostSpan span);
  void note_marks();

  size_t granule_;
  size_t capacity_;
  size_t budget_cap_;
  std::function<bool(size_t, size_t)> map_chunk_;
  std::function<void(size_t, size_t)> unmap_chunk_;

  size_t mapped_end_ = 0;
  std::map<size_t, size_t> free_;      // offset -> bytes
  std::map<size_t, HostSpan> live_;    // offset -> span
  size_t live_bytes_ = 0;
  size_t requested_live_bytes_ = 0;
  size_t transient_live_bytes_ = 0;
  size_t transient_live_spans_ = 0;
  size_t hw_live_ = 0;
  size_t hw_mapped_ = 0;
  uint64_t map_calls_ = 0;
  uint64_t unmap_calls_ = 0;
  uint64_t failed_allocs_ = 0;
  uint64_t unmap_failures_ = 0;
};

}  // namespace flyx::cuda::paged
