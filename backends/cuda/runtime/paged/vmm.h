// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared CUDA driver VMM helpers (one VMM layer for WeightPages, the paged executor and the K/V tiers of tiers.cpp).
#pragma once

#include "backends/cuda/backend.h"

#include <cuda.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace flyx::cuda::vmm {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

template <class Fn>
inline Fn driver_entry(const char* name) {
  void* pointer = nullptr;
  cudaDriverEntryPointQueryResult found{};
  CK(cudaGetDriverEntryPointByVersion(name, &pointer, 12000, cudaEnableDefault, &found));
  if (!pointer || found != cudaDriverEntryPointSuccess)
    throw std::runtime_error(std::string("paged weights require ") + name);
  return reinterpret_cast<Fn>(pointer);
}

struct Driver {
  decltype(&cuMemGetAllocationGranularity) granularity =
      driver_entry<decltype(granularity)>("cuMemGetAllocationGranularity");
  decltype(&cuMemAddressReserve) reserve = driver_entry<decltype(reserve)>("cuMemAddressReserve");
  decltype(&cuMemAddressFree) free_va = driver_entry<decltype(free_va)>("cuMemAddressFree");
  decltype(&cuMemCreate) create = driver_entry<decltype(create)>("cuMemCreate");
  decltype(&cuMemRelease) release = driver_entry<decltype(release)>("cuMemRelease");
  decltype(&cuMemMap) map = driver_entry<decltype(map)>("cuMemMap");
  decltype(&cuMemUnmap) unmap = driver_entry<decltype(unmap)>("cuMemUnmap");
  decltype(&cuMemSetAccess) access = driver_entry<decltype(access)>("cuMemSetAccess");
  decltype(&cuPointerGetAttribute) pointer_get_attr = driver_entry<decltype(pointer_get_attr)>("cuPointerGetAttribute");
  decltype(&cuDeviceGetAttribute) attribute = driver_entry<decltype(attribute)>("cuDeviceGetAttribute");
};

inline const Driver& driver() {
  static const Driver api;
  return api;
}

inline void check(CUresult code, const char* action) {
  if (code != CUDA_SUCCESS)
    throw std::runtime_error(std::string("paged VMM: ") + action + " (" + std::to_string(int(code)) + ")");
}

inline size_t granularity(bool host, int device) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location =
      host ? CUmemLocation{CU_MEM_LOCATION_TYPE_HOST, 0} : CUmemLocation{CU_MEM_LOCATION_TYPE_DEVICE, device};
  size_t gran = 0;
  check(driver().granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "querying allocation granularity");
  if (gran == 0) throw std::runtime_error("paged VMM: allocation granularity is 0");
  return gran;
}

inline uint64_t create(size_t bytes, bool host, int device) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location =
      host ? CUmemLocation{CU_MEM_LOCATION_TYPE_HOST, 0} : CUmemLocation{CU_MEM_LOCATION_TYPE_DEVICE, device};
  CUmemGenericAllocationHandle handle = 0;
  const auto rc = driver().create(&handle, bytes, &prop, 0);
  if (rc == CUDA_ERROR_OUT_OF_MEMORY) {
    const std::string detail = "paged VMM: driver refused " + std::to_string(bytes) + " destination bytes";
    if (host) throw OutOfHostMemory(detail);
    throw OutOfDeviceMemory(detail);
  }
  check(rc, "creating physical backing");
  return handle;
}

inline std::array<CUmemAccessDesc, 2> permissions(int device) {
  return {{{{CU_MEM_LOCATION_TYPE_DEVICE, device}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE},
           {{CU_MEM_LOCATION_TYPE_HOST, 0}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE}}};
}

inline void access(uintptr_t at, size_t bytes, int device, bool cpu = false) {
  const auto mode = permissions(device);
  const std::string what =
      std::string(cpu ? "setting host+device access for " : "setting device access for ") +
      std::to_string(bytes) + " B";
  const auto rc = driver().access(at, bytes, mode.data(), cpu ? mode.size() : 1);
  if (rc == CUDA_ERROR_OUT_OF_MEMORY) {
    const std::string detail = "paged VMM: " + what + " (" + std::to_string(int(rc)) + ")";
    if (cpu) throw OutOfHostMemory(detail);
    throw OutOfDeviceMemory(detail);
  }
  check(rc, what.c_str());
}

inline uintptr_t reserve(size_t bytes) {
  CUdeviceptr result = 0;
  check(driver().reserve(&result, bytes, 0, 0, 0), "reserving a fixed range");
  return result;
}

inline size_t round_up(size_t bytes, size_t granule) {
  if (bytes == 0 || granule == 0) return bytes;
  return ((bytes + granule - 1) / granule) * granule;
}

}  // namespace flyx::cuda::vmm
