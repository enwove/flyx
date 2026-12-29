// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Where a session keeps the K/V of its caches in tiers (kv_cache_rules.h tiered_cache): how many positions of each on
// the device, whether attention reads them through a low-bit copy and which copies lie in host memory, and which
// layers' positions spill from pinned to pageable memory.  Decided before anything is allocated, so a dry count and the
// session built after it take one layout.
#pragma once

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/spill_split.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace flyx::cuda {

// The attention blocks that read low-bit copies, the most of each: what their scratch is sized for.
struct StrataShape {
  int nh = 0;    // query heads; 0: no such block
  int nkv = 0;   // K/V heads
  int hd = 0;    // head dim
  int g_hd = 0;  // query heads a K/V head, times the head dim
  void take(int block_nh, int block_nkv, int block_hd);
};

struct KvTierPlan {
  // By cache of the state table.
  std::vector<int> target_ord;        // its place among the target's caches; -1: a drafter's
  std::vector<int> device_positions;  // its positions in device memory

  bool can_page_draft = false;    // the paged runtime could hold both the exact K/V and its 2-bit copies
  bool paged_draft = false;       // and this session lets it
  bool strata = false;            // else the session keeps the copies itself
  StrataShape session_copies;     // of the blocks that read those
  StrataShape paged_copies;       // of the blocks that read the paged runtime's

  // By cache in tiers, in order ("layer").
  std::vector<uint8_t> copy_hosted;  // its copy lies in host memory
  bool may_spill = false;            // layers may go to pageable memory
  int spilled = 0;                   // and so many do, spread evenly

  size_t head_bytes = 0;    // the most a head's row takes in any cache in tiers
  int spill_ring_safe = 0;  // the latest positions a spilled layer always finds in its device ring
  int spill_ring_rows = 0;  // and that ring's slots

  bool keeps_copies() const { return session_copies.nh > 0; }
  bool spills(int layer) const { return spills_at(layer, int(copy_hosted.size()), spilled); }
};

// Decides it for `s`, whose method, bounds and pinned budget are set, and records on `s` what the rest of the backend
// reads there: device_positions, copies, stage_window and stage_reach.  Refuses a strata method the model's attention
// has no kernels for.
KvTierPlan plan_kv_tiers(const flyx_bmodel* m, flyx_seq* s);

// How strata attention selects the positions it reads exactly, by the kernel options.
StrataSel strata_selection(const flyx_bmodel* m, int bits);

}  // namespace flyx::cuda
