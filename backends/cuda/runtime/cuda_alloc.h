// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The backend's one door to the CUDA runtime's allocators: device memory (cudaMalloc), page-locked host memory
// (cudaHostAlloc; cudaMallocHost is its default flags) and host pages locked in place (cudaHostRegister).  Physical
// memory for a mapped range (cuMemCreate) comes through the driver's entry points in paged/vmm.h (vmm::Driver,
// vmm::create) and the pools built on them.  tools/check_cuda_runtime.py (ctest cuda_runtime) refuses a raw call
// anywhere else in backends/cuda/ but the low-level pools that own memory, so every allocation has one place where it
// is audited and one name an error message carries.
//
// Each entry is the runtime's call, inline, with the same result: a caller still sees cudaErrorMemoryAllocation and
// clears it as before.  The audit (alloc_audit.h) records device memory at the caller's line once the driver gave it
// (off, one relaxed load and a branch); host memory is not device memory and is not recorded.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <source_location>
#include <string>

#include "backends/cuda/runtime/alloc_audit.h"

namespace flyx::cuda {

// cudaMalloc.  The audit sees it as "cudaMalloc", as device_malloc's: its free is found at the next step.
inline cudaError_t cuda_alloc_device(void** p, size_t bytes,
                                     const std::source_location& where = std::source_location::current()) {
  const cudaError_t e = cudaMalloc(p, bytes);
  if (e == cudaSuccess && p) audit::alloc(*p, bytes, "cudaMalloc", where);
  return e;
}
template <class T>
inline cudaError_t cuda_alloc_device(T** p, size_t bytes,
                                     const std::source_location& where = std::source_location::current()) {
  return cuda_alloc_device(reinterpret_cast<void**>(p), bytes, where);
}

// cudaHostAlloc with `flags` (cudaHostAllocDefault: what cudaMallocHost gives).  CK names a refusal by the
// expression's text: ck() throws OutOfHostMemory for an out-of-memory error of a call whose text holds this name.
inline cudaError_t cuda_alloc_pinned(void** p, size_t bytes, unsigned flags = cudaHostAllocDefault) {
  return cudaHostAlloc(p, bytes, flags);
}
template <class T>
inline cudaError_t cuda_alloc_pinned(T** p, size_t bytes, unsigned flags = cudaHostAllocDefault) {
  return cuda_alloc_pinned(reinterpret_cast<void**>(p), bytes, flags);
}

// cudaHostRegister of [p, p + bytes) with `flags`.
inline cudaError_t cuda_register_host(void* p, size_t bytes, unsigned flags) {
  return cudaHostRegister(p, bytes, flags);
}

// A refused call's answer for an error message: the runtime's text and its number.
inline std::string cuda_refusal(cudaError_t e) {
  return std::string(cudaGetErrorString(e)) + " (" + std::to_string(int(e)) + ")";
}

// The driver refused the address of page-locked memory, not the memory: pages at another address may serve.
inline bool cuda_address_refused(cudaError_t e) {
  return e == cudaErrorAlreadyMapped || e == cudaErrorHostMemoryAlreadyRegistered;
}

}  // namespace flyx::cuda
