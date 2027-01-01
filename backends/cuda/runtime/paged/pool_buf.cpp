// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/pool_buf.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/alloc_audit.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace flyx::cuda::paged {

PagePool* pool_of(const flyx_bmodel* m) noexcept { return m && m->paged ? &m->paged->device_pool() : nullptr; }

void PoolBuf::count_in(std::atomic<size_t>* lent) noexcept {
  if (lent == lent_) return;
  const size_t held = bytes_;
  set_bytes(0);
  lent_ = lent;
  set_bytes(held);
}

void PoolBuf::set_bytes(size_t bytes) noexcept {
  if (pool_ && lent_) lent_->fetch_add(bytes - bytes_, std::memory_order_relaxed);  // unsigned: less is a wrap
  bytes_ = bytes;
}

bool PoolBuf::unmaps(size_t bytes) const {
  if (!pool_ || empty()) return !empty() && bytes != bytes_;
  const size_t want = vmm::round_up(bytes, pool_->granule());
  return want < bytes_ || want > va_bytes_;
}

size_t PoolBuf::hold(PagePool* pool, size_t bytes, size_t reserve) {
  const size_t had = pool == pool_ ? bytes_ : 0;
  if (pool != pool_ || bytes == 0 || (!pool && bytes != bytes_)) release();
  if (bytes == 0) return 0;
  if (!pool) {
    if (!va_) va_ = reinterpret_cast<uintptr_t>(device_malloc(bytes));
    asked_ = bytes_ = bytes;
    return had;
  }
  const size_t want = vmm::round_up(bytes, pool->granule());
  pool_ = pool;
  if (want < bytes_) {
    vmm::unmap_range(va_ + want, bytes_ - want, "giving back a buffer's last granules");
    std::vector<uint64_t> excess(handles_.begin() + ptrdiff_t(want / pool->granule()), handles_.end());
    handles_.resize(want / pool->granule());
    set_bytes(want);
    pool->give_back(excess);
  } else if (want > bytes_) {
    if (const size_t more = want - bytes_, idle = pool->free_bytes(); more > idle)
      device_room(more - idle, pieces_floor());
    if (want <= va_bytes_) map_more(want);
    else move_to(vmm::round_up(std::max(want, reserve), pool->granule()), want);
  }
  asked_ = bytes;
  return std::min(had, want);
}

void PoolBuf::map_more(size_t want) {
  const size_t gran = pool_->granule();
  std::vector<uint64_t> fresh;
  pool_->acquire_granules((want - bytes_) / gran, &fresh);
  bool unmapped = true;
  try {
    handles_.reserve(want / gran);
    vmm::map_handles(va_ + bytes_, gran, fresh.data(), fresh.size(), pool_->device(), /*cpu=*/false,
                     /*set_access=*/true, "mapping a buffer's new granules", &unmapped);
  } catch (...) {
    if (unmapped) pool_->give_back(fresh);
    throw;
  }
  handles_.insert(handles_.end(), fresh.begin(), fresh.end());
  set_bytes(want);
}

// The same granules and the new ones at `range` new addresses.  What fails once the old ones are unmapped leaves none.
void PoolBuf::move_to(size_t range, size_t want) {
  const size_t gran = pool_->granule();
  const uintptr_t to = vmm::reserve(range);
  std::vector<uint64_t> fresh;
  try {
    pool_->acquire_granules((want - bytes_) / gran, &fresh);
    handles_.reserve(want / gran);
    vmm::unmap_range(va_, bytes_, "moving a buffer");
  } catch (...) {
    if (!fresh.empty()) pool_->give_back(fresh);
    vmm::driver().free_va(to, range);
    throw;
  }
  if (va_bytes_ > 0) vmm::driver().free_va(va_, va_bytes_);
  set_bytes(0);
  va_ = to;
  va_bytes_ = range;
  handles_.insert(handles_.end(), fresh.begin(), fresh.end());
  bool unmapped = true;
  try {
    vmm::map_handles(va_, gran, handles_.data(), handles_.size(), pool_->device(), /*cpu=*/false,
                     /*set_access=*/true, "mapping a buffer", &unmapped);
  } catch (...) {
    if (!unmapped) {  // still mapped somewhere in the range: neither may be used again
      handles_.clear();
      va_bytes_ = 0;
    }
    release();
    throw;
  }
  set_bytes(want);
}

void PoolBuf::release() noexcept {
  if (!pool_) {
    if (va_) (void)cudaFree(data());
  } else {
    if (bytes_ > 0) (void)vmm::try_unmap_range(va_, bytes_);
    try {
      if (!handles_.empty()) pool_->give_back(handles_);
      if (va_bytes_ > 0) (void)vmm::driver().free_va(va_, va_bytes_);
    } catch (...) {
    }
  }
  set_bytes(0);
  handles_.clear();
  pool_ = nullptr;
  va_ = 0;
  va_bytes_ = asked_ = 0;
}

}  // namespace flyx::cuda::paged

namespace flyx::cuda {

void* VmmDemandBuf::reserve(int device, size_t max_bytes, std::atomic<size_t>* tracker, const char* audit_name,
                            paged::PagePool* pool) {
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

bool VmmDemandBuf::ensure(size_t need_bytes, cudaStream_t zero_stream) {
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

size_t VmmDemandBuf::kept_bytes(size_t keep_bytes) const noexcept {
  if (mapped_bytes_ == 0 || gran_ == 0) return mapped_bytes_;
  return std::min(mapped_bytes_, vmm::round_up(keep_bytes, gran_));
}

bool VmmDemandBuf::would_shrink(size_t keep_bytes) const noexcept { return kept_bytes(keep_bytes) < mapped_bytes_; }

bool VmmDemandBuf::shrink(size_t keep_bytes) {
  const size_t target = kept_bytes(keep_bytes);
  if (target >= mapped_bytes_) return false;
  const size_t drop_bytes = mapped_bytes_ - target;
  vmm::unmap_range(va_ + target, drop_bytes, "unmapping demand buffer tail");
  for (size_t i = target / gran_; i < handles_.size(); ++i) return_page(handles_[i]);
  handles_.resize(target / gran_);
  mapped_bytes_ = target;
  if (tracker_) tracker_->fetch_sub(drop_bytes, std::memory_order_relaxed);
  return true;
}

void VmmDemandBuf::release() noexcept {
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

void VmmDemandBuf::return_page(uint64_t h) {
  if (pool_) pool_->give_back(h);
  else (void)vmm::driver().release(h);
}

}  // namespace flyx::cuda
