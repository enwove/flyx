// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Physical pageable host page pool (uniform 2 MiB block granularity matching DevicePool and PinnedPool).
//
// Virtual-address range reservation + granule-granular commit/decommit (Windows: VirtualAlloc MEM_RESERVE /
// MEM_COMMIT / VirtualFree MEM_DECOMMIT; POSIX: mmap PROT_NONE / mprotect / madvise MADV_DONTNEED). This keeps each
// object's or packed arena's host_ptr() strictly contiguous while returning 100% of physical RAM and commit charge
// immediately when granules are released.
//
// Lifetime requirement: a PageablePool must outlive every ObjectTable that borrows memory from it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>

namespace flyx::cuda::paged {

class PageablePool {
 public:
  // Optional callback invoked with signed byte delta whenever lent_bytes_ changes (for backend pageable RAM ledger).
  using BytesCallback = std::function<void(int64_t delta_bytes)>;

  explicit PageablePool(size_t granule_bytes = (size_t(2) << 20), BytesCallback on_bytes_changed = {});
  PageablePool(const PageablePool&) = delete;
  PageablePool& operator=(const PageablePool&) = delete;
  ~PageablePool();

  // Reserve address space without committing physical RAM or OS commit charge (`bytes` must be a granule multiple).
  static uint8_t* reserve_va(size_t bytes);
  static void free_va(uint8_t* base, size_t bytes) noexcept;

  // Commit [offset, offset + bytes) inside a reserved VA range (offset and bytes must be granule multiples).
  // Throws OutOfHostMemory if the OS refuses the commit.
  void commit_range(uint8_t* base, size_t offset, size_t bytes);

  // Decommit [offset, offset + bytes) inside a reserved VA range, immediately returning physical pages and OS
  // commit charge. Caller must unlock any working-set lock on the range beforehand.
  void decommit_range(uint8_t* base, size_t offset, size_t bytes) noexcept;

  size_t granule() const { return granule_; }
  size_t lent_bytes() const;

 private:
  void notify_delta_locked(int64_t delta);

  size_t granule_ = size_t(2) << 20;
  BytesCallback on_bytes_changed_;
  mutable std::mutex mu_;
  size_t lent_bytes_ = 0;  // committed bytes of the reserved VA ranges
};

}  // namespace flyx::cuda::paged
