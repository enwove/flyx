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

}  // namespace

PageablePool::PageablePool(size_t granule_bytes, BytesCallback on_bytes_changed)
    : granule_(granule_bytes > 0 ? granule_bytes : (size_t(2) << 20)), on_bytes_changed_(std::move(on_bytes_changed)) {}

PageablePool::~PageablePool() {
  std::lock_guard<std::mutex> lock(mu_);
  if (lent_bytes_ == 0) return;
  std::fprintf(stderr,
               "flyx-cuda: paged PageablePool destroyed with %zu committed VA bytes still lent -- "
               "PageablePool must outlive ObjectTable\n",
               lent_bytes_);
  notify_delta_locked(-int64_t(lent_bytes_));
  lent_bytes_ = 0;
}

void PageablePool::notify_delta_locked(int64_t delta) {
  if (on_bytes_changed_ && delta != 0) on_bytes_changed_(delta);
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
  if (!os_commit(base + offset, bytes)) {
    throw OutOfHostMemory("paged PageablePool::commit_range: OS refused to commit " + std::to_string(bytes) + " B");
  }
  lent_bytes_ += bytes;
  notify_delta_locked(int64_t(bytes));
}

void PageablePool::decommit_range(uint8_t* base, size_t offset, size_t bytes) noexcept {
  if (!base || bytes == 0) return;
  os_decommit(base + offset, bytes);
  std::lock_guard<std::mutex> lock(mu_);
  const size_t dec = std::min(bytes, lent_bytes_);
  lent_bytes_ -= dec;
  if (dec > 0) notify_delta_locked(-int64_t(dec));
}

size_t PageablePool::lent_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return lent_bytes_;
}

}  // namespace flyx::cuda::paged
