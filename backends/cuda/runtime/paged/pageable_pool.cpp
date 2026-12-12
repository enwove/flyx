// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Its own file: windows.h's macros stay out of the backend's other sources.
#include "backends/cuda/runtime/paged/pageable_pool.h"

#include "backends/cuda/backend.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif

namespace flyx::cuda::paged {

namespace {

uint8_t* os_reserve(size_t bytes) {
  if (bytes == 0) return nullptr;
#if defined(_WIN32)
  void* p = VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_NOACCESS);
  if (!p) {
    throw OutOfHostMemory("paged PageablePool::reserve_va: VirtualAlloc(MEM_RESERVE, " + std::to_string(bytes) +
                          " B) failed (err=" + std::to_string(GetLastError()) + ")");
  }
  return static_cast<uint8_t*>(p);
#else
  void* p = mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) {
    throw OutOfHostMemory("paged PageablePool::reserve_va: mmap(PROT_NONE, " + std::to_string(bytes) + " B) failed");
  }
  return static_cast<uint8_t*>(p);
#endif
}

void os_release_va(uint8_t* base, size_t bytes) noexcept {
  if (!base) return;
#if defined(_WIN32)
  (void)bytes;
  (void)VirtualFree(base, 0, MEM_RELEASE);
#else
  if (bytes > 0) (void)munmap(base, bytes);
#endif
}

bool os_commit(uint8_t* addr, size_t bytes) noexcept {
  if (!addr || bytes == 0) return true;
#if defined(_WIN32)
  return VirtualAlloc(addr, bytes, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#else
  return mprotect(addr, bytes, PROT_READ | PROT_WRITE) == 0;
#endif
}

void os_decommit(uint8_t* addr, size_t bytes) noexcept {
  if (!addr || bytes == 0) return;
#if defined(_WIN32)
  (void)VirtualFree(addr, bytes, MEM_DECOMMIT);
#else
  (void)madvise(addr, bytes, MADV_DONTNEED);
  (void)mprotect(addr, bytes, PROT_NONE);
#endif
}

uint8_t* os_alloc_block(size_t bytes) {
#if defined(_WIN32)
  void* p = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  if (!p) {
    throw OutOfHostMemory("paged PageablePool: VirtualAlloc(" + std::to_string(bytes) +
                          " B) failed (err=" + std::to_string(GetLastError()) + ")");
  }
  return static_cast<uint8_t*>(p);
#else
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) {
    throw OutOfHostMemory("paged PageablePool: mmap(" + std::to_string(bytes) + " B) failed");
  }
  return static_cast<uint8_t*>(p);
#endif
}

void os_free_block(uint8_t* p, size_t bytes) noexcept {
  if (!p) return;
#if defined(_WIN32)
  (void)bytes;
  (void)VirtualFree(p, 0, MEM_RELEASE);
#else
  if (bytes > 0) (void)munmap(p, bytes);
#endif
}

}  // namespace

PageablePool::PageablePool(size_t granule_bytes, size_t cap_bytes, BytesCallback on_bytes_changed)
    : granule_(granule_bytes > 0 ? granule_bytes : (size_t(2) << 20)),
      on_bytes_changed_(std::move(on_bytes_changed)),
      cap_bytes_(cap_bytes) {}

PageablePool::~PageablePool() {
  std::lock_guard<std::mutex> lock(mu_);
  size_t released = 0;
  for (uint8_t* p : free_) {
    os_free_block(p, granule_);
    released += granule_;
  }
  free_.clear();
  if (!lent_blocks_.empty()) {
    std::fprintf(stderr,
                 "flyx-cuda: paged PageablePool destroyed with %zu standalone blocks still lent (%zu B) -- "
                 "PageablePool must outlive ObjectTable\n",
                 lent_blocks_.size(), lent_blocks_.size() * granule_);
    for (uint8_t* p : lent_blocks_) {
      os_free_block(p, granule_);
      released += granule_;
    }
    lent_blocks_.clear();
  }
  if (lent_bytes_ > released) {
    std::fprintf(stderr,
                 "flyx-cuda: paged PageablePool destroyed with %zu committed VA bytes still lent -- "
                 "PageablePool must outlive ObjectTable\n",
                 lent_bytes_ - released);
    released = created_bytes_;
  }
  if (released > 0) {
    created_bytes_ -= std::min(created_bytes_, released);
    notify_delta_locked(-int64_t(released));
  }
  free_bytes_ = 0;
  lent_bytes_ = 0;
}

void PageablePool::notify_delta_locked(int64_t delta) {
  if (on_bytes_changed_ && delta != 0) on_bytes_changed_(delta);
}

size_t PageablePool::release_idle_locked(size_t needed_bytes) {
  size_t freed = 0;
  while (!free_.empty() && freed < needed_bytes) {
    uint8_t* p = free_.back();
    free_.pop_back();
    os_free_block(p, granule_);
    free_bytes_ -= granule_;
    created_bytes_ -= granule_;
    freed += granule_;
  }
  if (freed > 0) notify_delta_locked(-int64_t(freed));
  return freed;
}

uint8_t* PageablePool::reserve_va(size_t bytes) { return os_reserve(bytes); }

void PageablePool::free_va(uint8_t* base, size_t bytes) noexcept { os_release_va(base, bytes); }

void PageablePool::commit_range(uint8_t* base, size_t offset, size_t bytes) {
  if (bytes == 0) return;
  if (!base) throw std::invalid_argument("paged PageablePool::commit_range: null base");
  if ((offset % granule_) != 0 || (bytes % granule_) != 0) {
    throw std::invalid_argument("paged PageablePool::commit_range: offset/bytes must be multiples of granule (" +
                                std::to_string(granule_) + " B)");
  }

  std::lock_guard<std::mutex> lock(mu_);
  if (cap_bytes_ < std::numeric_limits<size_t>::max() && created_bytes_ + bytes > cap_bytes_) {
    const size_t excess = (created_bytes_ + bytes) - cap_bytes_;
    release_idle_locked(excess);
    if (created_bytes_ + bytes > cap_bytes_) {
      throw OutOfHostMemory("paged pageable pool cap reached (" + std::to_string(cap_bytes_) + " B, need +" +
                            std::to_string(bytes) + " B)");
    }
  }
  if (!os_commit(base + offset, bytes)) {
    throw OutOfHostMemory("paged PageablePool::commit_range: OS refused to commit " + std::to_string(bytes) + " B");
  }
  created_bytes_ += bytes;
  lent_bytes_ += bytes;
  if (lent_bytes_ > peak_lent_bytes_) peak_lent_bytes_ = lent_bytes_;
  notify_delta_locked(int64_t(bytes));
}

void PageablePool::decommit_range(uint8_t* base, size_t offset, size_t bytes) noexcept {
  if (!base || bytes == 0) return;
  os_decommit(base + offset, bytes);
  std::lock_guard<std::mutex> lock(mu_);
  const size_t dec = std::min(bytes, lent_bytes_);
  lent_bytes_ -= dec;
  const size_t cdec = std::min(bytes, created_bytes_);
  created_bytes_ -= cdec;
  if (cdec > 0) notify_delta_locked(-int64_t(cdec));
}

void PageablePool::acquire_blocks(size_t count, std::vector<uint8_t*>* out) {
  if (!out) throw std::invalid_argument("paged PageablePool::acquire_blocks: null output");
  if (count == 0) return;

  std::lock_guard<std::mutex> lock(mu_);
  std::vector<uint8_t*> taken;
  taken.reserve(count);
  size_t newly_created = 0;
  try {
    while (taken.size() < count && !free_.empty()) {
      uint8_t* p = free_.back();
      free_.pop_back();
      free_bytes_ -= granule_;
      taken.push_back(p);
    }
    while (taken.size() < count) {
      if (cap_bytes_ < std::numeric_limits<size_t>::max() && created_bytes_ + granule_ > cap_bytes_) {
        throw OutOfHostMemory("paged pageable pool cap reached (" + std::to_string(cap_bytes_) + " B, need +" +
                              std::to_string(granule_) + " B)");
      }
      uint8_t* p = os_alloc_block(granule_);
      created_bytes_ += granule_;
      newly_created += granule_;
      taken.push_back(p);
    }
  } catch (...) {
    for (uint8_t* p : taken) {
      free_.push_back(p);
      free_bytes_ += granule_;
    }
    if (newly_created > 0) notify_delta_locked(int64_t(newly_created));
    throw;
  }

  if (newly_created > 0) notify_delta_locked(int64_t(newly_created));
  for (uint8_t* p : taken) lent_blocks_.insert(p);
  lent_bytes_ += count * granule_;
  if (lent_bytes_ > peak_lent_bytes_) peak_lent_bytes_ = lent_bytes_;
  out->insert(out->end(), taken.begin(), taken.end());
}

void PageablePool::give_back(uint8_t* block) {
  if (!block) return;
  std::lock_guard<std::mutex> lock(mu_);
  if (lent_blocks_.erase(block) == 0) {
    throw std::logic_error("paged PageablePool::give_back: double or unknown block return");
  }
  free_.push_back(block);
  free_bytes_ += granule_;
  lent_bytes_ -= granule_;
}

void PageablePool::give_back(std::vector<uint8_t*>& blocks) {
  if (blocks.empty()) return;
  std::lock_guard<std::mutex> lock(mu_);
  std::unordered_set<uint8_t*> seen;
  seen.reserve(blocks.size());
  for (uint8_t* p : blocks) {
    if (!p) continue;
    if (!seen.insert(p).second || lent_blocks_.find(p) == lent_blocks_.end()) {
      throw std::logic_error("paged PageablePool::give_back: double or unknown block return");
    }
  }
  for (uint8_t* p : blocks) {
    if (!p) continue;
    lent_blocks_.erase(p);
    free_.push_back(p);
    free_bytes_ += granule_;
    lent_bytes_ -= granule_;
  }
  blocks.clear();
}

void PageablePool::trim(size_t target_free_bytes) {
  if (target_free_bytes == 0) {
    ReclaimCallback cb;
    {
      std::lock_guard<std::mutex> lock(mu_);
      cb = on_reclaim_;
    }
    if (cb) cb(std::numeric_limits<size_t>::max());
  }
  std::lock_guard<std::mutex> lock(mu_);
  if (free_bytes_ <= target_free_bytes) return;
  release_idle_locked(free_bytes_ - target_free_bytes);
}

void PageablePool::set_cap_bytes(size_t cap_bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  cap_bytes_ = cap_bytes;
}

void PageablePool::set_reclaim_callback(ReclaimCallback cb) {
  std::lock_guard<std::mutex> lock(mu_);
  on_reclaim_ = std::move(cb);
}

size_t PageablePool::created_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return created_bytes_;
}

size_t PageablePool::lent_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return lent_bytes_;
}

size_t PageablePool::free_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return free_bytes_;
}

size_t PageablePool::peak_lent_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return peak_lent_bytes_;
}

size_t PageablePool::cap_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return cap_bytes_;
}

}  // namespace flyx::cuda::paged
