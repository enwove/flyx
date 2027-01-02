// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A reserved range of addresses whose granules get memory one by one: VRAM or pinned host memory (a PagePool's
// granules, mapped there) or pageable host memory (a PageablePool's, committed there).
//
// cuMemUnmap waits for no stream: whoever takes memory back has drained the streams that read or write it.
#pragma once

#include "backends/cuda/runtime/paged/granule_runs.h"
#include "backends/cuda/runtime/paged/page_pool.h"
#include "backends/cuda/runtime/paged/pageable_pool.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace flyx::cuda::paged {

class BackedRange {
 public:
  BackedRange() = default;
  // `name`: what lies there, for messages (a string literal).
  BackedRange(PagePool& pool, const char* name) : pool_(&pool), name_(name) {}
  BackedRange(PageablePool& pool, const char* name) : pageable_(&pool), name_(name) {}

  // The addresses: someone else's, or reserved here (half as many again and again where the driver refuses, down to
  // `least`) and freed with free_addresses().  Nothing is backed in them yet, and nothing may be when they go.
  void place(uintptr_t va, size_t bytes);
  void reserve(size_t bytes, size_t least);
  void free_addresses() noexcept;

  uintptr_t va() const noexcept { return va_; }
  uint8_t* ptr() const noexcept { return reinterpret_cast<uint8_t*>(va_); }
  size_t va_bytes() const noexcept { return slots_.size() * granule(); }
  size_t granule() const noexcept { return pool_ ? pool_->granule() : pageable_ ? pageable_->granule() : 0; }
  size_t granules() const noexcept { return slots_.size(); }

  bool backed(size_t g) const noexcept { return g < slots_.size() && slots_[g] != 0; }
  bool backed(const GranuleRange& range) const noexcept;  // every granule of it
  size_t backed_bytes() const noexcept { return backed_bytes_; }
  // The granules of `range` without memory, after those already in *out.
  void missing(const GranuleRange& range, std::vector<size_t>* out) const;

  // Memory for `slots` (in order, none of them backed): for all, or for none where it throws.  With `open` false the
  // CPU and the GPU may not touch it before open(), which the caller runs on take_unopened()'s runs.
  void back(const std::vector<size_t>& slots, VmmStats* stats, bool open = true);
  std::vector<GranuleRange> take_unopened();
  // Throws where the driver refuses, with the run's memory taken back.
  void open(const GranuleRange& run, VmmStats* stats);

  // Takes back the memory of `range`'s backed granules and returns their bytes.  Where the driver refuses an unmap, the
  // granules stay backed: unback throws, try_unback goes on.
  size_t unback(const GranuleRange& range, VmmStats* stats) { return take_back(range, stats, true); }
  size_t try_unback(const GranuleRange& range, VmmStats* stats) noexcept { return take_back(range, stats, false); }
  GranuleRange all() const noexcept { return {0, slots_.size()}; }

  // Gives every granule back to the PagePool at rest, mapped as it is (PagePool::give_back_at_rest): a later back()
  // takes those the pool has not used since, with no driver call.
  void rest();
  bool rested() const noexcept { return !rest_.empty(); }

  // Keeps committed granules in the process's working set, in order, until *locked reaches `budget` or the system
  // refuses; taking their memory back lets them go.
  void lock(size_t budget, size_t* locked);
  size_t locked_bytes() const noexcept;

  // Each run of backed granules.
  void for_each_run(const std::function<void(const uint8_t* base, size_t bytes)>& fn) const;

 private:
  uintptr_t at(size_t g) const noexcept { return va_ + g * granule(); }
  void map(const std::vector<size_t>& slots, VmmStats* stats, bool open);
  void grant(const GranuleRange& run, VmmStats* stats);
  void commit(const std::vector<size_t>& slots);
  size_t take_back(const GranuleRange& range, VmmStats* stats, bool must);
  bool unmap(const GranuleRange& run, VmmStats* stats, bool must);
  void decommit(const GranuleRange& run) noexcept;
  void rest(const std::vector<size_t>& slots);

  PagePool* pool_ = nullptr;
  PageablePool* pageable_ = nullptr;
  const char* name_ = "";
  uintptr_t va_ = 0;
  std::vector<uint64_t> slots_;    // by granule: 0 without memory, else the pool's handle (1 in a PageablePool's)
  std::vector<uint64_t> rest_;     // by granule: the handle it went to rest with; empty until the first rest()
  std::vector<uint8_t> locked_;    // by granule; empty until the first lock()
  std::vector<size_t> unopened_;   // backed with `open` false, in the order they came
  size_t backed_bytes_ = 0;
};

}  // namespace flyx::cuda::paged
