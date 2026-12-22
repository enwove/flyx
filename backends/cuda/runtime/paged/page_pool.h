// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Physical VMM page pool (VRAM or pinned host), reusing the shared VMM helpers.
//
// Uniform 1-granule physical handles: measured WDDM driver costs on RTX 5070 Ti (driver 610.88, P2_REPORT.md §F2)
// scale linearly with granules rather than call count (cuMemUnmap ~0.09-0.115 ms/granule regardless of batching,
// cuMemSetAccess ~0.09-0.17 ms/granule, while cuMemMap is ~0.5-0.8 us/granule and cuMemCreate ~2.3-2.7 us/call).
// Uniform 1-granule handles eliminate size-class fragmentation, allow exact interval mapping/unmapping, and guarantee
// shrink never discards retained prefix bytes.
//
// Lifetime requirement: a PagePool must outlive every ObjectTable that borrows handles from it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace flyx::cuda::paged {

struct VmmStats {
  uint64_t map_calls = 0;
  uint64_t unmap_calls = 0;
  uint64_t access_calls = 0;
  uint64_t map_granules = 0;
  uint64_t unmap_granules = 0;
  uint64_t access_granules = 0;
  uint64_t create_calls = 0;
  uint64_t release_calls = 0;
  double map_ms = 0.0;
  double unmap_ms = 0.0;
  double access_ms = 0.0;
  double create_ms = 0.0;
  double release_ms = 0.0;

  void reset() { *this = {}; }
  void add(const VmmStats& o) {
    map_calls += o.map_calls;
    unmap_calls += o.unmap_calls;
    access_calls += o.access_calls;
    map_granules += o.map_granules;
    unmap_granules += o.unmap_granules;
    access_granules += o.access_granules;
    create_calls += o.create_calls;
    release_calls += o.release_calls;
    map_ms += o.map_ms;
    unmap_ms += o.unmap_ms;
    access_ms += o.access_ms;
    create_ms += o.create_ms;
    release_ms += o.release_ms;
  }
  double total_ms() const { return map_ms + unmap_ms + access_ms + create_ms + release_ms; }
};

class PagePool {
 public:
  // Optional callback invoked with signed byte delta whenever created_bytes_ changes (for backend VRAM/pinned ledger).
  using BytesCallback = std::function<void(int64_t delta_bytes)>;
  // Optional callback invoked by trim(0) before releasing idle handles so lazy-unmap caches return handles first.
  using ReclaimCallback = std::function<void(size_t need_bytes, VmmStats* stats)>;

  explicit PagePool(bool host, int device = -1, BytesCallback on_bytes_changed = {});
  PagePool(const PagePool&) = delete;
  PagePool& operator=(const PagePool&) = delete;
  ~PagePool();

  // Borrow `count` 1-granule physical handles. Appends exactly `count` handles to *out (atomic: all or none).
  void acquire_granules(size_t count, std::vector<uint64_t>* out, VmmStats* stats = nullptr);

  // Return previously borrowed 1-granule handles to the free list (no cuMemRelease while serving).
  // Throws std::logic_error if any handle is not currently lent by this pool (catches double-return aliasing).
  void give_back(uint64_t handle);
  void give_back(std::vector<uint64_t>& handles);

  // Pre-create idle handles at load so serving makes zero cuMemCreate calls up to `bytes`.
  // Does not touch lent_bytes_ or peak_lent_bytes_.
  void prewarm(size_t bytes, VmmStats* stats = nullptr);

  // Release idle handles back to the driver until free_bytes() <= target_free_bytes.
  void trim(size_t target_free_bytes = 0, VmmStats* stats = nullptr);

  // Testing: acquire_granules refuses to create a handle past `cap_bytes`, as the driver does where memory is short.
  void set_cap_bytes(size_t cap_bytes);
  void set_reclaim_callback(ReclaimCallback cb);

  bool is_host() const { return host_; }
  int device() const { return device_; }
  size_t granule() const { return granule_; }
  // A loan remains charged while any stream is still using it.
  struct Usage {
    size_t lent, idle;
    size_t created() const { return lent + idle; }
  };
  Usage usage() const {
    std::lock_guard<std::mutex> lock(mu_);
    return {lent_bytes_, free_bytes_};
  }
  size_t created_bytes() const;
  size_t lent_bytes() const;
  size_t free_bytes() const;
  size_t peak_lent_bytes() const;

 private:
  void notify_delta_locked(int64_t delta);
  size_t release_idle_locked(size_t needed_bytes, VmmStats* stats);

  bool host_ = false;
  int device_ = 0;
  size_t granule_ = 0;
  BytesCallback on_bytes_changed_;
  ReclaimCallback on_reclaim_;
  mutable std::mutex mu_;
  std::vector<uint64_t> free_;
  std::unordered_set<uint64_t> lent_handles_;
  size_t cap_bytes_ = std::numeric_limits<size_t>::max();
  size_t created_bytes_ = 0;
  size_t lent_bytes_ = 0;
  size_t free_bytes_ = 0;
  size_t peak_lent_bytes_ = 0;
};

}  // namespace flyx::cuda::paged
