// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/page_pool.h"

#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <stdexcept>

namespace flyx::cuda::paged {

PagePool::PagePool(bool host, int device, size_t cap_bytes) : host_(host), cap_bytes_(cap_bytes) {
  if (device < 0) {
    CK(cudaGetDevice(&device_));
  } else {
    device_ = device;
  }
  granule_ = vmm_granularity();
  if (granule_ == 0) throw std::runtime_error("paged PagePool: VMM granularity is 0");
  class_bytes_ = {16 * granule_, 4 * granule_, granule_};
}

PagePool::~PagePool() {
  std::lock_guard<std::mutex> lock(mu_);
  const auto& api = vmm::driver();
  for (size_t c = 0; c < kClasses; ++c) {
    for (uint64_t h : free_[c]) {
      if (h) api.release(h);
    }
    free_[c].clear();
  }
  created_bytes_ -= free_bytes_;
  free_bytes_ = 0;
}

size_t PagePool::class_index(size_t bytes) const {
  for (size_t c = 0; c < kClasses; ++c) {
    if (class_bytes_[c] == bytes) return c;
  }
  return kClasses;
}

size_t PagePool::release_idle_locked(size_t needed_bytes, VmmStats* stats) {
  const auto& api = vmm::driver();
  size_t freed = 0;
  // Release larger idle blocks first when making room for a new allocation.
  for (size_t c = 0; c < kClasses && freed < needed_bytes; ++c) {
    while (!free_[c].empty() && freed < needed_bytes) {
      const uint64_t h = free_[c].back();
      free_[c].pop_back();
      const size_t blk = class_bytes_[c];
      const auto t0 = vmm::Clock::now();
      api.release(h);
      if (stats) {
        stats->release_calls += 1;
        stats->release_ms += vmm::elapsed_ms(t0);
      }
      free_bytes_ -= blk;
      created_bytes_ -= blk;
      freed += blk;
    }
  }
  return freed;
}

void PagePool::acquire(size_t bytes, std::vector<PageExtent>* out, VmmStats* stats) {
  if (!out) throw std::invalid_argument("paged PagePool::acquire: null output");
  const size_t want = vmm::round_up(bytes, granule_);
  if (want == 0) return;

  std::lock_guard<std::mutex> lock(mu_);
  std::vector<PageExtent> taken;
  size_t remaining = want;
  try {
    // 1. Reuse already-pooled physical handles greedily (largest fitting class first).
    for (size_t c = 0; c < kClasses && remaining > 0; ++c) {
      const size_t blk = class_bytes_[c];
      while (remaining >= blk && !free_[c].empty()) {
        const uint64_t h = free_[c].back();
        free_[c].pop_back();
        free_bytes_ -= blk;
        taken.push_back({h, blk});
        remaining -= blk;
      }
    }

    // 2. Create physical handles for whatever the free lists did not cover.
    while (remaining > 0) {
      size_t c = kClasses - 1;
      for (size_t k = 0; k < kClasses; ++k) {
        if (class_bytes_[k] <= remaining) {
          c = k;
          break;
        }
      }
      const size_t blk = class_bytes_[c];
      if (cap_bytes_ < std::numeric_limits<size_t>::max() && created_bytes_ + blk > cap_bytes_) {
        const size_t over = created_bytes_ + blk - cap_bytes_;
        release_idle_locked(over, stats);
        if (created_bytes_ + blk > cap_bytes_) {
          const std::string detail = "paged pool cap reached (" + std::to_string(cap_bytes_) + " B, need +" +
                                     std::to_string(blk) + " B)";
          if (host_) throw OutOfHostMemory(detail);
          throw OutOfDeviceMemory(detail);
        }
      }
      uint64_t h = 0;
      const auto t0 = vmm::Clock::now();
      try {
        h = vmm::create(blk, host_, device_);
      } catch (const OutOfDeviceMemory&) {
        if (host_ || release_idle_locked(blk, stats) == 0) throw;
        h = vmm::create(blk, host_, device_);
      } catch (const OutOfHostMemory&) {
        if (!host_ || release_idle_locked(blk, stats) == 0) throw;
        h = vmm::create(blk, host_, device_);
      }
      if (stats) {
        stats->create_calls += 1;
        stats->create_ms += vmm::elapsed_ms(t0);
      }
      created_bytes_ += blk;
      taken.push_back({h, blk});
      remaining -= blk;
    }
  } catch (...) {
    // Roll back every block taken in this call.
    for (const auto& p : taken) {
      const size_t c = class_index(p.bytes);
      if (c < kClasses) {
        free_[c].push_back(p.handle);
        free_bytes_ += p.bytes;
      } else if (p.handle) {
        vmm::driver().release(p.handle);
        created_bytes_ -= p.bytes;
      }
    }
    throw;
  }

  lent_bytes_ += want;
  if (lent_bytes_ > peak_lent_bytes_) peak_lent_bytes_ = lent_bytes_;
  out->insert(out->end(), taken.begin(), taken.end());
}

void PagePool::give_back(PageExtent page) {
  if (!page.handle || page.bytes == 0) return;
  std::lock_guard<std::mutex> lock(mu_);
  const size_t c = class_index(page.bytes);
  if (c < kClasses) {
    free_[c].push_back(page.handle);
    free_bytes_ += page.bytes;
  } else {
    vmm::driver().release(page.handle);
    created_bytes_ -= page.bytes;
  }
  lent_bytes_ -= std::min(lent_bytes_, page.bytes);
}

void PagePool::give_back(std::vector<PageExtent>& pages) {
  if (pages.empty()) return;
  std::lock_guard<std::mutex> lock(mu_);
  for (const auto& p : pages) {
    if (!p.handle || p.bytes == 0) continue;
    const size_t c = class_index(p.bytes);
    if (c < kClasses) {
      free_[c].push_back(p.handle);
      free_bytes_ += p.bytes;
    } else {
      vmm::driver().release(p.handle);
      created_bytes_ -= p.bytes;
    }
    lent_bytes_ -= std::min(lent_bytes_, p.bytes);
  }
  pages.clear();
}

void PagePool::prewarm(size_t bytes, VmmStats* stats) {
  std::vector<PageExtent> tmp;
  acquire(bytes, &tmp, stats);
  give_back(tmp);
  std::lock_guard<std::mutex> lock(mu_);
  peak_lent_bytes_ = lent_bytes_;
}

void PagePool::trim(size_t target_free_bytes, VmmStats* stats) {
  std::lock_guard<std::mutex> lock(mu_);
  if (free_bytes_ <= target_free_bytes) return;
  release_idle_locked(free_bytes_ - target_free_bytes, stats);
}

void PagePool::set_cap_bytes(size_t cap_bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  cap_bytes_ = cap_bytes;
}

size_t PagePool::created_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return created_bytes_;
}

size_t PagePool::lent_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return lent_bytes_;
}

size_t PagePool::free_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return free_bytes_;
}

size_t PagePool::peak_lent_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return peak_lent_bytes_;
}

size_t PagePool::cap_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return cap_bytes_;
}

}  // namespace flyx::cuda::paged
