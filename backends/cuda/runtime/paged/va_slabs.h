// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Address ranges for thousands of objects, cut from a few large reservations: cuMemAddressReserve and its free take
// up to 100 ms each on WDDM once a process holds thousands of ranges, a slab of 64 GiB under 0.1 ms.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

namespace flyx::cuda::paged {

class VaSlabs {
 public:
  explicit VaSlabs(size_t granule) : granule_(granule) {}
  VaSlabs(const VaSlabs&) = delete;
  VaSlabs& operator=(const VaSlabs&) = delete;
  ~VaSlabs();

  // The lowest free range that holds `bytes` (rounded up to granules), from a new slab where none does.
  uintptr_t take(size_t bytes);
  void give_back(uintptr_t va, size_t bytes) noexcept;

 private:
  struct Slab {
    uintptr_t base = 0;
    size_t bytes = 0;
    std::map<size_t, size_t> free;  // offset -> bytes, no two touching
  };
  size_t granule_;
  std::vector<Slab> slabs_;
};

}  // namespace flyx::cuda::paged
