// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/vmm_cost.h"

#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <array>
#include <mutex>
#include <unordered_map>

namespace flyx::cuda::paged {

namespace {

constexpr size_t kSamples = 5;
using Samples = std::array<double, kSamples>;

// The median; a positive number where the clock saw no time pass.
double typical_ms(Samples samples) {
  std::sort(samples.begin(), samples.end());
  return std::max(samples[kSamples / 2], 1e-6);
}

flyx_res_vmm_cost measure(int device, size_t granule) {
  const auto& api = vmm::driver();
  uintptr_t va = 0;
  uint64_t handle = 0;
  bool mapped = false;
  const auto give_back = [&] {
    if (mapped) api.unmap(va, granule);
    if (handle) api.release(handle);
    if (va) api.free_va(va, granule);
  };
  Samples map{}, access{}, unmap{}, create_release{};
  try {
    va = vmm::reserve(granule);
    for (size_t i = 0; i < kSamples; ++i) {
      auto start = vmm::Clock::now();
      handle = vmm::create(granule, /*host=*/false, device);
      create_release[i] = vmm::elapsed_ms(start);
      start = vmm::Clock::now();
      vmm::check(api.map(va, granule, 0, handle, 0), "probing VMM map");
      map[i] = vmm::elapsed_ms(start);
      mapped = true;
      start = vmm::Clock::now();
      vmm::access(va, granule, device, /*cpu=*/false);
      access[i] = vmm::elapsed_ms(start);
      start = vmm::Clock::now();
      vmm::check(api.unmap(va, granule), "probing VMM unmap");
      unmap[i] = vmm::elapsed_ms(start);
      mapped = false;
      start = vmm::Clock::now();
      vmm::check(api.release(handle), "probing VMM release");
      handle = 0;
      create_release[i] += vmm::elapsed_ms(start);
    }
  } catch (...) {
    give_back();
    throw;
  }
  give_back();
  flyx_res_vmm_cost cost{};
  cost.granule_bytes = granule;
  cost.map_ms_per_granule = typical_ms(map);
  cost.access_ms_per_granule = typical_ms(access);
  cost.unmap_ms_per_granule = typical_ms(unmap);
  cost.create_release_ms_per_granule = typical_ms(create_release);
  return cost;
}

}  // namespace

flyx_res_vmm_cost vmm_call_cost(int device, size_t granule) {
  static std::mutex mu;
  static std::unordered_map<int, flyx_res_vmm_cost> by_device;
  std::lock_guard<std::mutex> lock(mu);
  flyx_res_vmm_cost& cost = by_device[device];
  if (cost.granule_bytes != granule) cost = measure(device, granule);
  return cost;
}

}  // namespace flyx::cuda::paged
