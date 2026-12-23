// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The page-locked bytes the process's mappings leave its host pools (backends/cuda/runtime/map_room.h).
#include "backends/cuda/runtime/map_room.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace {

constexpr uint64_t MiB = 1ull << 20;

void check(bool cond, const char* what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
  }
}

using flyx::cuda::count_maps;
using flyx::cuda::map_reserve;
using flyx::cuda::other_maps;
using flyx::cuda::pinned_map_cap;

// Linux's default limit keeps 4096 mappings for the rest of the process; a raised one a sixteenth of it.
void test_reserve() {
  check(map_reserve(65530) == 4096, "the default limit keeps 4096 mappings");
  check(map_reserve(1u << 20) == (1u << 16), "a raised limit keeps a sixteenth");
  check(map_reserve(0) == 4096, "no limit read keeps the floor");
}

// One mapping a 2 MiB granule: on Linux's default limit, with 152 other mappings (a Flash load's before its pinned
// experts), the host pools may hold 61282 granules, 119.7 GiB, and not the 165 GB the placement asked for (82690
// granules), which the driver refused.
void test_cap_default_limit() {
  const uint64_t cap = pinned_map_cap(65530, 152, 2 * MiB);
  check(cap == (65530ull - 152 - 4096) * 2 * MiB, "the granules the limit leaves past the others and the reserve");
  check(cap < 165380ull * MiB, "165 GB of granules do not fit the default limit");
  check(cap > 120000ull * MiB, "120000 MiB, which loaded, does");
}

void test_cap_edges() {
  check(pinned_map_cap(0, 10, 2 * MiB) == std::numeric_limits<uint64_t>::max(), "no limit read: no cap");
  check(pinned_map_cap(65530, 10, 0) == std::numeric_limits<uint64_t>::max(), "no granule: no cap");
  check(pinned_map_cap(65530, 61434, 2 * MiB) == 0, "the others and the reserve take every mapping: none left");
  check(pinned_map_cap(65530, 70000, 2 * MiB) == 0, "more others than the limit: none left");
  check(pinned_map_cap(65530, 61433, 2 * MiB) == 2 * MiB, "one mapping left: one granule");
  check(pinned_map_cap(std::numeric_limits<uint64_t>::max(), 0, 1ull << 40) == std::numeric_limits<uint64_t>::max(),
        "a product past 64 bits saturates");
}

void test_count_maps() {
  check(count_maps("") == 0, "no text: no mapping");
  check(count_maps("a\nb\nc\n") == 3, "one mapping a line");
  check(count_maps("a\nb\nc") == 3, "a last line without its newline counts");
}

// The other mappings are those listed less one a granule the pools hold (rounded up), never below 0.
void test_other_maps() {
  check(other_maps(53459, 53307 * 2 * MiB, 2 * MiB) == 152, "a pinned load's listing less its granules");
  check(other_maps(100, 0, 2 * MiB) == 100, "no pools: every mapping is another's");
  check(other_maps(100, 3 * MiB, 2 * MiB) == 98, "a partial granule is a mapping");
  check(other_maps(10, 100 * MiB, 2 * MiB) == 0, "never below 0");
  check(other_maps(10, 100 * MiB, 0) == 10, "no granule known: every mapping is another's");
}

}  // namespace

int main() {
  test_reserve();
  test_cap_default_limit();
  test_cap_edges();
  test_count_maps();
  test_other_maps();
  std::printf("map_room_test: ok\n");
  return 0;
}
