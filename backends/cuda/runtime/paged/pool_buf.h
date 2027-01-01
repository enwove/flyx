// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Device buffers that grow and shrink in whole granules, each mapped at one range of addresses:
// - paged::PoolBuf: workspace lent by the paged runtime's device pool (prefill rows, QSA's stage, Strata's scratch,
//   the pageable layers' rings, experts staged from pageable memory, one image's encode), which may move to grow.
// - VmmDemandBuf: a sequence's state at a fixed address, its whole capacity reserved and mapped as positions need it.
#pragma once

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

struct flyx_bmodel;

namespace flyx::cuda::paged {

class PagePool;
// The device pool of the model's paged runtime, null where it has none.
PagePool* pool_of(const flyx_bmodel* m) noexcept;

// Granules of a PagePool, or one allocation of its own where there is no pool (the driver maps no memory).
class PoolBuf {
 public:
  // `lent`: a count of the pool bytes such buffers hold, kept up to date by each.
  explicit PoolBuf(std::atomic<size_t>* lent = nullptr) : lent_(lent) {}
  PoolBuf(const PoolBuf&) = delete;
  PoolBuf& operator=(const PoolBuf&) = delete;
  ~PoolBuf() { release(); }

  void count_in(std::atomic<size_t>* lent) noexcept;

  // Holds `bytes` from now on (none: 0) and returns how many, from the start, are still what they were.  A pool's
  // buffer keeps all it can: in place while its addresses, laid out for `reserve` bytes, suffice, else mapped again
  // elsewhere.  Work in flight must not read what goes or moves (unmaps).  Refused for want of memory, the buffer
  // is as it was; one of its own allocation is gone.
  size_t hold(PagePool* pool, size_t bytes, size_t reserve = 0);
  // Whether holding `bytes` unmaps a byte held now.
  bool unmaps(size_t bytes) const;
  void release() noexcept;

  void* data() const noexcept { return reinterpret_cast<void*>(va_); }
  uint8_t* bytes_ptr() const noexcept { return reinterpret_cast<uint8_t*>(va_); }
  size_t bytes() const noexcept { return bytes_; }        // mapped: whole granules
  size_t asked_bytes() const noexcept { return asked_; }  // hold()'s
  bool empty() const noexcept { return bytes_ == 0; }

 private:
  void map_more(size_t want);
  void move_to(size_t range, size_t want);
  void set_bytes(size_t bytes) noexcept;

  std::atomic<size_t>* lent_ = nullptr;
  PagePool* pool_ = nullptr;  // null: va_ is an allocation of its own
  uintptr_t va_ = 0;
  size_t va_bytes_ = 0, bytes_ = 0, asked_ = 0;
  std::vector<uint64_t> handles_;
};

}  // namespace flyx::cuda::paged

namespace flyx::cuda {

class VmmDemandBuf {
 public:
  VmmDemandBuf() = default;
  VmmDemandBuf(const VmmDemandBuf&) = delete;
  VmmDemandBuf& operator=(const VmmDemandBuf&) = delete;
  ~VmmDemandBuf() { release(); }

  // Reserve a fixed device VA span covering at least `max_bytes` (rounded up to VMM granularity).
  // Commits zero physical bytes until ensure() is called.
  void* reserve(int device, size_t max_bytes, std::atomic<size_t>* tracker = nullptr,
                const char* audit_name = "vmm_demand", paged::PagePool* pool = nullptr);

  // Ensure physical device memory backs [0, need_bytes). O(1) no-op when already mapped.
  // Returns true if new granules were mapped.
  bool ensure(size_t need_bytes, cudaStream_t zero_stream = nullptr);

  bool would_shrink(size_t keep_bytes) const noexcept;
  // Unmap tail granules strictly past `keep_bytes`. Caller MUST have drained every GPU stream touching this VA.
  bool shrink(size_t keep_bytes);
  void release() noexcept;

  void* data() const noexcept { return reinterpret_cast<void*>(va_); }
  size_t va_bytes() const noexcept { return va_bytes_; }
  size_t mapped_bytes() const noexcept { return mapped_bytes_; }
  size_t granule() const noexcept { return gran_; }

 private:
  size_t kept_bytes(size_t keep_bytes) const noexcept;
  void return_page(uint64_t h);

  paged::PagePool* pool_ = nullptr;
  int device_ = 0;
  uintptr_t va_ = 0;
  size_t va_bytes_ = 0;
  size_t mapped_bytes_ = 0;
  size_t gran_ = 0;
  std::vector<uint64_t> handles_;
  std::atomic<size_t>* tracker_ = nullptr;
  bool audit_registered_ = false;
};

}  // namespace flyx::cuda
