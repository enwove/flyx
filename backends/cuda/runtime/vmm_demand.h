// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Demand-paged CUDA VMM device buffer: reserves a fixed virtual address range once for the maximum
// sequence capacity (keeping kernel and CUDA-graph pointers invariant), commits physical VRAM in
// VMM granules only for active prefix positions, and releases tail granules on reset/rewind/teardown.
#pragma once

#include "backends/cuda/runtime/alloc_audit.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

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
                const char* audit_name = "vmm_demand") {
    release();
    if (max_bytes == 0) return nullptr;
    if (device < 0) CK(cudaGetDevice(&device));
    device_ = device;
    gran_ = vmm::granularity(/*host=*/false, device_);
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
    const auto& api = vmm::driver();
    std::vector<uint64_t> created;
    created.reserve(add_g);
    size_t mapped_now = 0;
    try {
      for (size_t i = 0; i < add_g; ++i) {
        const uint64_t h = vmm::create(gran_, /*host=*/false, device_);
        created.push_back(h);
        vmm::check(api.map(va_ + old_bytes + i * gran_, gran_, 0, h, 0), "mapping demand buffer granule");
        mapped_now += gran_;
      }
      vmm::access(va_ + old_bytes, add_bytes, device_, /*cpu=*/false);
    } catch (...) {
      if (mapped_now > 0) (void)api.unmap(va_ + old_bytes, mapped_now);
      for (uint64_t h : created) (void)api.release(h);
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
    const auto& api = vmm::driver();
    vmm::check(api.unmap(va_ + target, drop_bytes), "unmapping demand buffer tail");
    for (size_t i = keep_g; i < handles_.size(); ++i) {
      (void)api.release(handles_[i]);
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
      const auto& api = vmm::driver();
      if (mapped_bytes_ > 0) {
        (void)api.unmap(va_, mapped_bytes_);
        if (tracker_) tracker_->fetch_sub(mapped_bytes_, std::memory_order_relaxed);
        mapped_bytes_ = 0;
      }
      for (uint64_t h : handles_) (void)api.release(h);
      handles_.clear();
      if (va_bytes_ > 0) (void)api.free_va(va_, va_bytes_);
    } catch (...) {
    }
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
