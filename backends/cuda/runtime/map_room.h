// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The process's room for page-locked host memory where its mappings bound it (Linux).  The paged runtime holds its
// page-locked host memory as one-granule handles (cuMemCreate(HOST)), and each granule mapped with host access
// (cuMemMap, cuMemSetAccess) is a mapping of the process of its own (a line of /proc/self/maps on /dev/nvidiactl).  The
// kernel refuses mappings past vm.max_map_count (65530 by default): the driver then refuses the access
// (CUDA_ERROR_OUT_OF_MEMORY) and malloc's mmap fails (std::bad_alloc), however much memory the machine has.  So the
// page-locked bytes the process may hold are the granules its mappings leave room for.
//
// CUDA-free so CPU-only unit tests share the implementation.
#pragma once

#include <cstdint>
#include <string_view>

namespace flyx::cuda {

// Mappings kept for everything but the page-locked granules: thread stacks, malloc's arenas, the model files'
// mappings, cudaHostAlloc buffers, sessions opened later.  A sixteenth of the limit, 4096 at least.
uint64_t map_reserve(uint64_t max_map_count);

// The page-locked bytes the process may hold in all: the granules left once `other_maps` and the reserve are taken
// from `max_map_count`; 0 where none are left.  UINT64_MAX where the limit or the granule is not known (0).
uint64_t pinned_map_cap(uint64_t max_map_count, uint64_t other_maps, uint64_t granule);

// The mappings a /proc/<pid>/maps text lists (one a line).
uint64_t count_maps(std::string_view proc_maps);

// The mappings of the process that are not page-locked granules: those it lists less the granules `held_bytes` takes
// (none below 0).
uint64_t other_maps(uint64_t listed_maps, uint64_t held_bytes, uint64_t granule);

struct PinnedMapRoom {
  uint64_t held = 0;  // the page-locked bytes the runtime's host pools hold
  uint64_t cap = 0;   // the most they may hold; 0: nothing caps them here (not Linux, or the limit not readable)
};

// This process's figures for host pools holding `held_bytes` in handles of `granule` bytes: vm.max_map_count and the
// other mappings are read at the first call that has a granule (the other mappings then, with the reserve for their
// growth), and kept.
PinnedMapRoom pinned_map_room(uint64_t held_bytes, uint64_t granule);

}  // namespace flyx::cuda
