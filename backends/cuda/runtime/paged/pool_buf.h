// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Contiguous VMM device buffers backed by uniform 1-granule handles (via PagePool or standalone vmm::create):
// - paged::PoolVmmBuf: resizable transient/auxiliary GPU buffers (pageable_stage, qsa_stage, Strata scratch,
//   SparseKvFetcher, prefill buffers) borrowing granules from PagedRuntime's DevicePool.
// - VmmDemandBuf: fixed-VA demand-paged device buffer reserving max sequence capacity once, committing prefix
//   granules on demand, and tail-unmapping on reset/rewind/teardown.
#pragma once

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/alloc_audit.h"
#include "backends/cuda/runtime/paged/page_pool.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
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
      vmm::unmap_range(va_ + need, drop_g * gran, "PoolVmmBuf shrink unmap");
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
      bool unmap_ok = true;
      try {
        vmm::map_handles(va_ + cur_g * gran, gran, fresh.data(), grow_g, dev, /*cpu=*/false, /*set_access=*/true,
                         "PoolVmmBuf grow map", &unmap_ok);
      } catch (...) {
        if (unmap_ok) pool->give_back(fresh);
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

    bool unmap_ok = true;
    try {
      vmm::map_handles(new_va, gran, all_handles.data(), need_g, dev, /*cpu=*/false, /*set_access=*/true,
                       "PoolVmmBuf map", &unmap_ok);
    } catch (...) {
      if (unmap_ok) {
        api.free_va(new_va, reserve_bytes);
        pool->give_back(all_handles);
      }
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
      (void)vmm::try_unmap_range(va_, mapped_bytes_);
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
                const char* audit_name = "vmm_demand", paged::PagePool* pool = nullptr) {
    release();
    if (max_bytes == 0) return nullptr;
    if (device < 0) CK(cudaGetDevice(&device));
    device_ = device;
    gran_ = vmm::granularity(/*host=*/false, device_);
    if (pool && (pool->is_host() || pool->device() != device_ || pool->granule() != gran_))
      throw std::invalid_argument("incompatible demand page pool");
    pool_ = pool;
    va_bytes_ = vmm::round_up(max_bytes, gran_);
    va_ = vmm::reserve(va_bytes_);
    tracker_ = tracker;
    if (audit::on()) {
      const audit::Scope scope("session", audit_name ? audit_name : "vmm_demand");
      audit::dynamic(this, "vmm_demand", [this]() -> size_t { return mapped_bytes_; });
      audit_registered_ = true;
    }
    return reinterpret_cast<void*>(va_);
  }

  // Ensure physical device memory backs [0, need_bytes). O(1) no-op when already mapped.
  // Returns true if new granules were mapped.
  bool ensure(size_t need_bytes, cudaStream_t zero_stream = nullptr) {
    if (need_bytes <= mapped_bytes_ || va_ == 0 || gran_ == 0) return false;
    if (need_bytes > va_bytes_) {
      throw std::out_of_range("VmmDemandBuf::ensure: requested " + std::to_string(need_bytes) +
                              " B exceeds reserved VA (" + std::to_string(va_bytes_) + " B)");
    }
    const size_t target = std::min(va_bytes_, vmm::round_up(need_bytes, gran_));
    if (target <= mapped_bytes_) return false;
    const size_t old_bytes = mapped_bytes_;
    const size_t add_bytes = target - old_bytes;
    const size_t add_g = add_bytes / gran_;
    std::vector<uint64_t> created;
    created.reserve(add_g);
    handles_.reserve(target / gran_);
    bool unmap_ok = true;
    try {
      if (pool_) {
        pool_->acquire_granules(add_g, &created);
      } else {
        for (size_t i = 0; i < add_g; ++i) created.push_back(vmm::create(gran_, /*host=*/false, device_));
      }
      vmm::map_handles(va_ + old_bytes, gran_, created.data(), add_g, device_, /*cpu=*/false, /*set_access=*/true,
                       "mapping demand buffer granule", &unmap_ok);
    } catch (...) {
      if (unmap_ok) {
        for (uint64_t h : created) return_page(h);
      }
      throw;
    }
    handles_.insert(handles_.end(), created.begin(), created.end());
    mapped_bytes_ = target;
    if (tracker_) tracker_->fetch_add(add_bytes, std::memory_order_relaxed);
    if (zero_stream) {
      CK(cudaMemsetAsync(reinterpret_cast<void*>(va_ + old_bytes), 0, add_bytes, zero_stream));
    }
    return true;
  }

  bool would_shrink(size_t keep_bytes) const noexcept {
    if (mapped_bytes_ == 0 || gran_ == 0) return false;
    const size_t target = keep_bytes == 0 ? 0 : std::min(va_bytes_, vmm::round_up(keep_bytes, gran_));
    return target < mapped_bytes_;
  }

  // Unmap tail granules strictly past `keep_bytes`. Caller MUST have drained every GPU stream touching this VA.
  bool shrink(size_t keep_bytes) {
    if (mapped_bytes_ == 0 || gran_ == 0) return false;
    const size_t target = keep_bytes == 0 ? 0 : std::min(va_bytes_, vmm::round_up(keep_bytes, gran_));
    if (target >= mapped_bytes_) return false;
    const size_t drop_bytes = mapped_bytes_ - target;
    const size_t keep_g = target / gran_;
    vmm::unmap_range(va_ + target, drop_bytes, "unmapping demand buffer tail");
    for (size_t i = keep_g; i < handles_.size(); ++i) {
      return_page(handles_[i]);
    }
    handles_.resize(keep_g);
    mapped_bytes_ = target;
    if (tracker_) tracker_->fetch_sub(drop_bytes, std::memory_order_relaxed);
    return true;
  }

  void release() noexcept {
    if (audit_registered_) {
      audit::dynamic_drop(this);
      audit_registered_ = false;
    }
    if (va_ == 0) return;
    try {
      if (mapped_bytes_ > 0) {
        vmm::unmap_range(va_, mapped_bytes_, "releasing demand pages");
        if (tracker_) tracker_->fetch_sub(mapped_bytes_, std::memory_order_relaxed);
        mapped_bytes_ = 0;
      }
      for (uint64_t h : handles_) return_page(h);
      handles_.clear();
      if (va_bytes_ > 0) (void)vmm::driver().free_va(va_, va_bytes_);
    } catch (...) {
    }
    handles_.clear();
    mapped_bytes_ = 0;
    va_ = 0;
    va_bytes_ = 0;
    gran_ = 0;
    tracker_ = nullptr;
  }

  void* data() const noexcept { return reinterpret_cast<void*>(va_); }
  size_t va_bytes() const noexcept { return va_bytes_; }
  size_t mapped_bytes() const noexcept { return mapped_bytes_; }
  size_t granule() const noexcept { return gran_; }

 private:
  void return_page(uint64_t h) {
    if (pool_) pool_->give_back(h);
    else (void)vmm::driver().release(h);
  }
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
