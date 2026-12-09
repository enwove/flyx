// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Physical VMM page pool (VRAM or pinned host), reusing the shared VMM helpers.
//
// Multi-granule size classes (16x, 4x, 1x VMM granularity — 32 / 8 / 2 MiB on 2 MiB GPUs) keep rounding to a single
// granule while cutting cuMemMap driver calls ~16x compared to mapping 2 MiB granules one by one.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

namespace flyx::cuda::paged {

struct PageExtent {
  uint64_t handle = 0;
  size_t bytes = 0;
};

struct VmmStats {
  uint64_t map_calls = 0;
  uint64_t unmap_calls = 0;
  uint64_t access_calls = 0;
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
  static constexpr size_t kClasses = 3;  // 16x, 4x, 1x granule

  explicit PagePool(bool host, int device = -1, size_t cap_bytes = std::numeric_limits<size_t>::max());
  PagePool(const PagePool&) = delete;
  PagePool& operator=(const PagePool&) = delete;
  ~PagePool();

  // Borrow physical handles covering at least `bytes` (rounded up to granule()). Appends to *out.
  void acquire(size_t bytes, std::vector<PageExtent>* out, VmmStats* stats = nullptr);

  // Return previously borrowed handles to the free lists (no cuMemRelease while serving).
  void give_back(std::vector<PageExtent>& pages);
  void give_back(PageExtent page);

  // Pre-create handles at load so serving makes zero cuMemCreate calls up to `bytes`.
  void prewarm(size_t bytes, VmmStats* stats = nullptr);

  // Release idle handles back to the driver until free_bytes() <= target_free_bytes.
  void trim(size_t target_free_bytes = 0, VmmStats* stats = nullptr);

  void set_cap_bytes(size_t cap_bytes);

  bool is_host() const { return host_; }
  int device() const { return device_; }
  size_t granule() const { return granule_; }
  size_t created_bytes() const;
  size_t lent_bytes() const;
  size_t free_bytes() const;
  size_t peak_lent_bytes() const;
  size_t cap_bytes() const;

 private:
  size_t class_index(size_t bytes) const;
  size_t release_idle_locked(size_t needed_bytes, VmmStats* stats);

  bool host_ = false;
  int device_ = 0;
  size_t granule_ = 0;
  std::array<size_t, kClasses> class_bytes_{};  // descending: 16x, 4x, 1x
  mutable std::mutex mu_;
  std::array<std::vector<uint64_t>, kClasses> free_{};
  size_t cap_bytes_ = std::numeric_limits<size_t>::max();
  size_t created_bytes_ = 0;
  size_t lent_bytes_ = 0;
  size_t free_bytes_ = 0;
  size_t peak_lent_bytes_ = 0;
};

}  // namespace flyx::cuda::paged
