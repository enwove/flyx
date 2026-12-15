// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Contiguous VMM device buffer backed by 1-granule handles borrowed from a PagePool.
// Unifies transient/auxiliary GPU buffers (pageable_stage, qsa_stage, Strata scratch, SparseKvFetcher,
// prefill buffers) onto PagedRuntime's single DevicePool so granules recycle without cuMemCreate/cuMemRelease.
#pragma once

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/page_pool.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

class PoolVmmBuf {
 public:
  PoolVmmBuf() = default;
  PoolVmmBuf(const PoolVmmBuf&) = delete;
  PoolVmmBuf& operator=(const PoolVmmBuf&) = delete;
  PoolVmmBuf(PoolVmmBuf&& o) noexcept { move_from(std::move(o)); }
  PoolVmmBuf& operator=(PoolVmmBuf&& o) noexcept {
    if (this != &o) {
      release();
      move_from(std::move(o));
    }
    return *this;
  }
  ~PoolVmmBuf() { release(); }

  void* data() const noexcept { return mapped_bytes_ ? reinterpret_cast<void*>(va_) : nullptr; }
  uint8_t* bytes_ptr() const noexcept { return mapped_bytes_ ? reinterpret_cast<uint8_t*>(va_) : nullptr; }
  size_t mapped_bytes() const noexcept { return mapped_bytes_; }
  size_t logical_bytes() const noexcept { return logical_bytes_; }
  size_t va_bytes() const noexcept { return va_bytes_; }
  PagePool* pool() const noexcept { return pool_; }
  bool empty() const noexcept { return mapped_bytes_ == 0; }

  // Allocate or resize to cover `bytes` (rounded up to pool->granule()) from `pool`.
  // When `bytes == 0`, releases all mapped granules and VA reservation.
  // When `check_wddm_room` is true, checks `device_room(from_driver, pieces_floor())` before asking the
  // driver for new physical handles past `pool->free_bytes()`.
  void allocate(PagePool* pool, size_t bytes, bool check_wddm_room = true, size_t va_reserve_hint = 0) {
    if (!pool || bytes == 0) {
      release();
      return;
    }
    if (pool_ && pool_ != pool) release();

    const size_t gran = pool->granule();
    const size_t need = vmm::round_up(bytes, gran);
    const size_t need_g = need / gran;
    const size_t cur_g = mapped_bytes_ / gran;
    const auto& api = vmm::driver();
    const int dev = pool->device();

    if (need == mapped_bytes_) {
      logical_bytes_ = bytes;
      return;
    }

    if (need < mapped_bytes_) {
      const size_t drop_g = cur_g - need_g;
      vmm::check(api.unmap(va_ + need, drop_g * gran), "PoolVmmBuf shrink unmap");
      std::vector<uint64_t> excess(handles_.begin() + ptrdiff_t(need_g), handles_.end());
      handles_.resize(need_g);
      mapped_bytes_ = need;
      logical_bytes_ = bytes;
      pool_->give_back(excess);
      return;
    }

    const size_t grow_bytes = need - mapped_bytes_;
    const size_t grow_g = need_g - cur_g;
    if (check_wddm_room) {
      const size_t avail_idle = pool->free_bytes();
      if (grow_bytes > avail_idle) {
        device_room(grow_bytes - avail_idle, pieces_floor());
      }
    }

    if (va_ && need <= va_bytes_) {
      std::vector<uint64_t> fresh;
      pool->acquire_granules(grow_g, &fresh);
      size_t mapped_now = 0;
      try {
        for (size_t i = 0; i < grow_g; ++i) {
          vmm::check(api.map(va_ + (cur_g + i) * gran, gran, 0, fresh[i], 0), "PoolVmmBuf grow map");
          ++mapped_now;
        }
        vmm::access(va_ + cur_g * gran, grow_bytes, dev, /*cpu=*/false);
      } catch (...) {
        for (size_t i = 0; i < mapped_now; ++i) api.unmap(va_ + (cur_g + i) * gran, gran);
        pool->give_back(fresh);
        throw;
      }
      handles_.insert(handles_.end(), fresh.begin(), fresh.end());
      pool_ = pool;
      mapped_bytes_ = need;
      logical_bytes_ = bytes;
      return;
    }

    const size_t reserve_bytes = vmm::round_up(std::max(need, va_reserve_hint), gran);
    uintptr_t new_va = vmm::reserve(reserve_bytes);
    std::vector<uint64_t> fresh;
    try {
      pool->acquire_granules(grow_g, &fresh);
    } catch (...) {
      api.free_va(new_va, reserve_bytes);
      throw;
    }

    std::vector<uint64_t> all_handles;
    all_handles.reserve(need_g);
    all_handles.insert(all_handles.end(), handles_.begin(), handles_.end());
    all_handles.insert(all_handles.end(), fresh.begin(), fresh.end());

    const uintptr_t old_va = va_;
    const size_t old_va_bytes = va_bytes_;
    const size_t old_mapped = mapped_bytes_;
    if (old_va && old_mapped > 0) {
      const CUresult rc = api.unmap(old_va, old_mapped);
      if (rc != CUDA_SUCCESS) {
        pool->give_back(fresh);
        api.free_va(new_va, reserve_bytes);
        vmm::check(rc, "PoolVmmBuf relocate unmap");
      }
    }
    if (old_va && old_va_bytes > 0) {
      api.free_va(old_va, old_va_bytes);
    }
    va_ = 0;
    va_bytes_ = 0;
    mapped_bytes_ = 0;
    logical_bytes_ = 0;
    handles_.clear();

    size_t mapped_now = 0;
    try {
      for (size_t i = 0; i < need_g; ++i) {
        vmm::check(api.map(new_va + i * gran, gran, 0, all_handles[i], 0), "PoolVmmBuf map");
        ++mapped_now;
      }
      vmm::access(new_va, need, dev, /*cpu=*/false);
    } catch (...) {
      for (size_t i = 0; i < mapped_now; ++i) api.unmap(new_va + i * gran, gran);
      api.free_va(new_va, reserve_bytes);
      pool->give_back(all_handles);
      pool_ = nullptr;
      throw;
    }

    pool_ = pool;
    va_ = new_va;
    va_bytes_ = reserve_bytes;
    mapped_bytes_ = need;
    logical_bytes_ = bytes;
    handles_ = std::move(all_handles);
  }

  void release() noexcept {
    if (va_ && mapped_bytes_ > 0) {
      try {
        (void)vmm::driver().unmap(va_, mapped_bytes_);
      } catch (...) {
      }
    }
    if (pool_ && !handles_.empty()) {
      try {
        pool_->give_back(handles_);
      } catch (...) {
      }
    }
    if (va_ && va_bytes_ > 0) {
      try {
        (void)vmm::driver().free_va(va_, va_bytes_);
      } catch (...) {
      }
    }
    pool_ = nullptr;
    va_ = 0;
    va_bytes_ = 0;
    mapped_bytes_ = 0;
    logical_bytes_ = 0;
    handles_.clear();
  }

 private:
  void move_from(PoolVmmBuf&& o) noexcept {
    pool_ = std::exchange(o.pool_, nullptr);
    va_ = std::exchange(o.va_, 0);
    va_bytes_ = std::exchange(o.va_bytes_, 0);
    mapped_bytes_ = std::exchange(o.mapped_bytes_, 0);
    logical_bytes_ = std::exchange(o.logical_bytes_, 0);
    handles_ = std::move(o.handles_);
  }

  PagePool* pool_ = nullptr;
  uintptr_t va_ = 0;
  size_t va_bytes_ = 0;
  size_t mapped_bytes_ = 0;
  size_t logical_bytes_ = 0;
  std::vector<uint64_t> handles_;
};

}  // namespace flyx::cuda::paged
