// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The host copies that come and go whole (weights, a step's rows) in one reserved range a tier, pinned or pageable:
// HostSpanPool says where each lies, and the granules under them are backed in as few driver calls as their runs need.
// Freed spans keep their memory until trim() or reclaim().
#pragma once

#include "backends/cuda/runtime/paged/backed_range.h"
#include "backends/cuda/runtime/paged/host_span_pool.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace flyx::cuda::paged {

class HostArena {
 public:
  HostArena(PagePool& pool) : range_(pool, "pinned host memory") {}
  HostArena(PageablePool& pool) : range_(pool, "pageable host memory") {}
  HostArena(const HostArena&) = delete;
  HostArena& operator=(const HostArena&) = delete;
  ~HostArena();

  // The addresses, once: `bytes` of them, or as many as the system gives down to `least`.
  bool reserved() const noexcept { return pool_ != nullptr; }
  void reserve(size_t bytes, size_t least);

  // A span for each request, or none of them where it throws.  With `unopened`, pinned memory mapped for them is not
  // open to the CPU and the GPU yet: its runs are added there, for the caller to open().
  std::vector<HostSpan> alloc(const std::vector<HostSpanRequest>& requests, VmmStats* stats,
                              std::vector<GranuleRange>* unopened = nullptr);
  void open(const GranuleRange& run, VmmStats* stats) { range_.open(run, stats); }
  void free(const HostSpan& span) noexcept;
  void free_transients() noexcept;

  // Takes memory back from under free spans until no more than `target` bytes are backed, or `need` bytes came back:
  // the empty end first, then whole granules between spans, the highest first.  Returns the bytes taken.
  size_t trim(size_t target, VmmStats* stats = nullptr) noexcept;
  size_t reclaim(size_t need, VmmStats* stats = nullptr) noexcept;

  uint8_t* base() const noexcept { return range_.ptr(); }
  BackedRange& range() noexcept { return range_; }
  const BackedRange& range() const noexcept { return range_; }
  size_t backed_bytes() const noexcept { return range_.backed_bytes(); }
  size_t live_bytes() const noexcept { return pool_ ? pool_->stats().live_bytes : 0; }
  size_t persistent_live_bytes() const noexcept { return pool_ ? pool_->stats().persistent_live_bytes : 0; }
  // Of the backed bytes, those no span holds: all of them, or those in whole granules (what reclaim can take).
  size_t free_bytes() const noexcept;
  size_t idle_bytes() const noexcept;

 private:
  void back_spans(const std::vector<HostSpan>& spans, VmmStats* stats);
  void open_backed(VmmStats* stats, std::vector<GranuleRange>* unopened);
  size_t reclaim_between_spans(size_t need, VmmStats* stats) noexcept;

  BackedRange range_;
  std::unique_ptr<HostSpanPool> pool_;
  // An alloc() may have the PagePool ask this arena for memory (its reclaim callback): a trim() inside one leaves the
  // span pool, which is at work, alone.
  bool busy_ = false;
  VmmStats* stats_ = nullptr;  // of the call the span pool's callbacks run in
};

}  // namespace flyx::cuda::paged
