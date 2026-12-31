// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/own_pages.h"

#include "backends/cuda/runtime/cuda_alloc.h"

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

namespace flyx::cuda {

// The addresses tried: at most this many buffer sizes of addresses stay reserved for each refused buffer.
static constexpr int kOwnPageAddresses = 2;

static void* own_pages(size_t bytes) {
#if defined(_WIN32)
  return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  return p == MAP_FAILED ? nullptr : p;
#endif
}

void free_own_pages(void* p, size_t bytes) {
#if defined(_WIN32)
  (void)bytes;
  VirtualFree(p, 0, MEM_RELEASE);
#else
  munmap(p, bytes);
#endif
}

static void set_aside_own_pages(void* p, size_t bytes) {
#if defined(_WIN32)
  VirtualFree(p, bytes, MEM_DECOMMIT);
#else
  mmap(p, bytes, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
#endif
}

void* locked_own_pages(size_t bytes, const std::function<cudaError_t(void*)>& lock, cudaError_t* answer) {
  for (int at = 0; at < kOwnPageAddresses; ++at) {
    void* pages = own_pages(bytes);
    if (!pages) {
      *answer = cudaErrorMemoryAllocation;
      return nullptr;
    }
    *answer = lock(pages);
    if (*answer == cudaSuccess) return pages;
    (void)cudaGetLastError();
    if (!cuda_address_refused(*answer)) {
      free_own_pages(pages, bytes);
      return nullptr;
    }
    set_aside_own_pages(pages, bytes);
  }
  return nullptr;
}

}  // namespace flyx::cuda
