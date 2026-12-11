// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Physical pageable host page pool (uniform 2 MiB block granularity matching DevicePool and PinnedPool).
//
// Supports two allocation patterns under one unified cap and accounting ledger:
// 1) Virtual-address range reservation + granule-granular commit/decommit (Windows: VirtualAlloc MEM_RESERVE /
//    MEM_COMMIT / VirtualFree MEM_DECOMMIT; POSIX: mmap PROT_NONE / mprotect / madvise MADV_DONTNEED). This keeps
//    each object's or packed arena's host_ptr() strictly contiguous while returning 100% of physical RAM and commit
//    charge immediately when granules are released.
// 2) Standalone 1-granule block acquire/give_back/trim matching PagePool's API.
//
// Lifetime requirement: a PageablePool must outlive every ObjectTable that borrows memory from it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace flyx::cuda::paged {

class PageablePool {
 public:
  // Optional callback invoked with signed byte delta whenever created_bytes_ changes (for backend pageable RAM ledger).
  using BytesCallback = std::function<void(int64_t delta_bytes)>;
  // Optional callback invoked by trim(0) so lazy-decommit caches release idle committed slabs before trimming.
  using ReclaimCallback = std::function<void(size_t need_bytes)>;

  explicit PageablePool(size_t granule_bytes = (size_t(2) << 20),
                        size_t cap_bytes = std::numeric_limits<size_t>::max(), BytesCallback on_bytes_changed = {});
  PageablePool(const PageablePool&) = delete;
  PageablePool& operator=(const PageablePool&) = delete;
  ~PageablePool();

  // --- Contiguous virtual-address reservation + granule commit/decommit ---
  // Reserve address space without committing physical RAM or OS commit charge (`bytes` must be a granule multiple).
  static uint8_t* reserve_va(size_t bytes);
  static void free_va(uint8_t* base, size_t bytes) noexcept;

  // Commit [offset, offset + bytes) inside a reserved VA range (offset and bytes must be granule multiples).
  // Enforces cap_bytes_ against created_bytes_ (releasing idle standalone blocks first if needed).
  // Throws OutOfHostMemory if cap_bytes_ would be exceeded or the OS refuses the commit.
  void commit_range(uint8_t* base, size_t offset, size_t bytes);

  // Decommit [offset, offset + bytes) inside a reserved VA range, immediately returning physical pages and OS
  // commit charge. Caller must unlock any working-set lock on the range beforehand.
  void decommit_range(uint8_t* base, size_t offset, size_t bytes) noexcept;

  // --- Standalone 1-granule block API (matching PagePool) ---
  void acquire_blocks(size_t count, std::vector<uint8_t*>* out);
  void give_back(uint8_t* block);
  void give_back(std::vector<uint8_t*>& blocks);
  void trim(size_t target_free_bytes = 0);

  void set_cap_bytes(size_t cap_bytes);
  void set_reclaim_callback(ReclaimCallback cb);

  size_t granule() const { return granule_; }
  size_t created_bytes() const;
  size_t lent_bytes() const;
  size_t free_bytes() const;
  size_t peak_lent_bytes() const;
  size_t cap_bytes() const;

 private:
  void notify_delta_locked(int64_t delta);
  size_t release_idle_locked(size_t needed_bytes);

  size_t granule_ = size_t(2) << 20;
  BytesCallback on_bytes_changed_;
  ReclaimCallback on_reclaim_;
  mutable std::mutex mu_;
  std::vector<uint8_t*> free_;
  std::unordered_set<uint8_t*> lent_blocks_;
  size_t cap_bytes_ = std::numeric_limits<size_t>::max();
  size_t created_bytes_ = 0;  // total committed bytes (standalone blocks + committed VA ranges)
  size_t lent_bytes_ = 0;     // currently lent standalone blocks + committed VA ranges
  size_t free_bytes_ = 0;     // idle standalone blocks held in free_
  size_t peak_lent_bytes_ = 0;
};

}  // namespace flyx::cuda::paged
