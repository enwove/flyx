// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a pool layout's request asks to pack (pool_layout.h, its .cpp files only): the requested objects as entries,
// their watermark order, and the plain pack of them one after another.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/plan/pool_layout.h"

namespace flyx::plan::pool {

// Watermark zones, lowest offset first.
enum Zone : int { kDrafter = 0, kHead = 1, kLayer = 2, kEmbed = 3 };

struct PackEntry {
  int id;
  Zone zone;
  int layer;  // descending within kLayer
  int sub;    // within a layer: expert groups (0) below dense weights (1)
  double heat;
  uint32_t expert_first;
};

// Validates `req` and partitions requested objects into fixed_objects (ascending id) and packable entries in the
// request's order (sort_entries puts them in watermark order).  Returns an empty string on success.
std::string collect_entries(const interfaces::ResourceManifest& m, const PoolLayoutRequest& req,
                            std::vector<int>* fixed_objects, std::vector<PackEntry>* entries);

void sort_entries(std::vector<PackEntry>& entries, bool by_heat);

// Sorts `entries` and packs them one after another from `start`, each at an aligned offset.  False where an offset
// passes 64 bits.
bool pack_entries_from(const interfaces::ResourceManifest& m, std::vector<PackEntry>& entries, bool by_heat,
                       uint64_t start, uint64_t align, std::vector<PoolSlotLayout>* out);

PoolLayout refused(std::string why);

// The end of the last of `slots` (ascending offsets).
inline uint64_t end_of(const std::vector<PoolSlotLayout>& slots) {
  return slots.empty() ? 0 : slots.back().offset + slots.back().bytes;
}

}  // namespace flyx::plan::pool
