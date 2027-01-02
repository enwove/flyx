// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared CUDA driver VMM helpers (one VMM layer for WeightPages, the paged executor and the K/V tiers of tiers.cpp).
#pragma once

#include "backends/cuda/backend.h"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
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

inline CUmemAllocationProp alloc_prop(bool host, int device) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location =
      host ? CUmemLocation{CU_MEM_LOCATION_TYPE_HOST, 0} : CUmemLocation{CU_MEM_LOCATION_TYPE_DEVICE, device};
  return prop;
}

inline size_t granularity(bool host, int device) {
  const CUmemAllocationProp prop = alloc_prop(host, device);
  size_t gran = 0;
  check(driver().granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "querying allocation granularity");
  if (gran == 0) throw std::runtime_error("paged VMM: allocation granularity is 0");
  return gran;
}

inline uint64_t create(size_t bytes, bool host, int device) {
  const CUmemAllocationProp prop = alloc_prop(host, device);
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

// Atomically map `count` contiguous 1-granule handles at `va` and optionally grant device (or host+device) access.
// Rolls back any mapped granules on failure before rethrowing; sets `*rolled_back_ok` to false only if rollback
// `cuMemUnmap` itself fails so callers never return still-mapped handles to a pool.
inline void map_handles(uintptr_t va, size_t granule, const uint64_t* handles, size_t count, int device,
                        bool cpu = false, bool set_access = true, const char* what = "mapping VMM granules",
                        bool* rolled_back_ok = nullptr) {
  if (rolled_back_ok) *rolled_back_ok = true;
  if (count == 0) return;
  const auto& api = driver();
  size_t mapped_now = 0;
  try {
    for (size_t i = 0; i < count; ++i) {
      check(api.map(va + i * granule, granule, 0, handles[i], 0), what);
      ++mapped_now;
    }
    if (set_access) access(va, count * granule, device, cpu);
  } catch (...) {
    if (mapped_now > 0) {
      const CUresult urc = api.unmap(va, mapped_now * granule);
      if (rolled_back_ok) *rolled_back_ok = (urc == CUDA_SUCCESS);
    }
    throw;
  }
}

inline void unmap_range(uintptr_t va, size_t bytes, const char* what = "unmapping VMM range") {
  if (va && bytes > 0) check(driver().unmap(va, bytes), what);
}

inline bool try_unmap_range(uintptr_t va, size_t bytes) noexcept {
  if (!va || bytes == 0) return true;
  try {
    return driver().unmap(va, bytes) == CUDA_SUCCESS;
  } catch (...) {
    return false;
  }
}

inline size_t round_up(size_t bytes, size_t granule) {
  if (bytes == 0 || granule == 0) return bytes;
  return ((bytes + granule - 1) / granule) * granule;
}

// Reserves *bytes of addresses with `reserve(bytes)`, or half as many again and again where it throws, down to `least`.
template <class Reserve>
uintptr_t reserve_most(size_t* bytes, size_t least, size_t granule, Reserve&& reserve) {
  for (;;) {
    try {
      return reserve(*bytes);
    } catch (...) {
      if (*bytes <= least) throw;
      *bytes = round_up(std::max(*bytes / 2, least), granule);
    }
  }
}

// One-time VMM capability and end-to-end probe for the current CUDA device (shared by tiers.cpp and paged runtime).
// `missing` says why VMM cannot be used (empty when usable, with `api` non-null and `gran` = max(dev, host)).
struct Caps {
  const Driver* api = nullptr;
  size_t gran = 0;
  int device = 0;
  std::string missing;
  bool ok() const noexcept { return missing.empty() && api != nullptr && gran > 0; }
};

inline const Caps& caps() {
  static const Caps probed = [] {
    Caps v;
    try {
      v.api = &driver();
    } catch (const std::exception& e) {
      v.missing = std::string("the driver lacks an entry point (") + e.what() + ")";
      (void)cudaGetLastError();
      return v;
    }
    const Driver& d = *v.api;
    cudaGetDevice(&v.device);
    int vmm_device = 0;
    if (d.attribute(&vmm_device, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, CUdevice(v.device)) !=
            CUDA_SUCCESS ||
        !vmm_device) {
      v.missing = "the device maps no memory (virtual memory management)";
      return v;
    }
    const CUmemAllocationProp dev = alloc_prop(/*host=*/false, v.device);
    const CUmemAllocationProp host = alloc_prop(/*host=*/true, v.device);
    size_t gd = 0, gh = 0;
    if (d.granularity(&gd, &dev, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
        d.granularity(&gh, &host, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || !gd || !gh) {
      v.missing = "the driver maps no host memory into a device's address range";
      return v;
    }
    v.gran = std::max(gd, gh);
    // Probe one granularity of VMM end-to-end (reserve -> create -> map -> set_access -> release) so drivers
    // that advertise VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED yet return CUDA_ERROR_NOT_SUPPORTED on VMM calls
    // report the fallback reserve floor before planning accepts a tighter memory budget.
    CUdeviceptr probe_va = 0;
    CUmemGenericAllocationHandle probe_h = 0;
    bool probe_mapped = false;
    CUresult pr = d.reserve(&probe_va, v.gran, v.gran, 0, 0);
    if (pr == CUDA_SUCCESS) pr = d.create(&probe_h, v.gran, &dev, 0);
    if (pr == CUDA_SUCCESS) {
      pr = d.map(probe_va, v.gran, 0, probe_h, 0);
      probe_mapped = (pr == CUDA_SUCCESS);
    }
    if (pr == CUDA_SUCCESS) {
      const auto mode = permissions(v.device);
      pr = d.access(probe_va, v.gran, mode.data(), 1);
    }
    if (probe_mapped) d.unmap(probe_va, v.gran);
    if (probe_va) d.free_va(probe_va, v.gran);
    if (probe_h) d.release(probe_h);
    if (pr == CUDA_ERROR_NOT_SUPPORTED) {
      v.missing = "the driver does not support virtual memory management operations";
      return v;
    }
    return v;
  }();
  return probed;
}

}  // namespace flyx::cuda::vmm
