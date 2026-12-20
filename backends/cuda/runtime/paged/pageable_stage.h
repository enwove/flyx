// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The device room a decode round's pageable expert stage takes (bind_weights.cpp stage_pageable_decode_experts): the
// routed expert groups of one MoE layer that the decode plan left in pageable host RAM (HostTier::pageable,
// planned_host_tier == HostTier::pageable), each copied to the next 256-byte boundary of one model-wide buffer that every layer of the
// round reuses in turn (stream-ordered: a layer's copies follow the previous layer's kernels on the round's stream).
// The formula is core/interfaces/pageable_stage.h's, the one the planner prices a decode plan's stage by
// (core/plan/formula/footprint.h).  Plain C++: tested without a GPU (tests/backends/cuda/prefill_resources_test.cpp).
//
// The buffer is the bound decode plan's: its publish sizes it to the largest layer's bound for the widest round a
// lowered plan runs (bind_paged_weights, hold_pageable_stage), every executable publish gives it back first
// (release_pageable_stage: the plan it publishes was priced with these bytes free), and memory() reports it with the
// paged pool, which every budget counts as the next publish's to place.  A round past what the publish sized (a round
// plan lowered after it) still runs: it grows straight to the layer's bound for its own pairs
// (pageable_stage_capacity), once for each wider round, never a creep of a few MiB per new routing.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/interfaces/pageable_stage.h"

namespace flyx::cuda::paged {

constexpr size_t pageable_stage_align(size_t n) { return size_t(interfaces::pageable_stage::align(n)); }

// Where the stage's packing ends after one more group of `slab` bytes placed at the next boundary past `off`.
constexpr size_t pageable_stage_next(size_t off, size_t slab) {
  return size_t(interfaces::pageable_stage::next(off, slab));
}

// The most a round of `pairs` routed pairs can pack for a layer whose pageable groups hold `slabs` bytes each: its
// min(pairs, groups) largest slabs, each 256-aligned (an upper bound on the packed end of any routing order).
inline size_t pageable_stage_bound(const std::vector<size_t>& slabs, int pairs) {
  if (pairs <= 0) return 0;
  return size_t(interfaces::pageable_stage::bound(std::vector<uint64_t>(slabs.begin(), slabs.end()), pairs));
}

// The bytes the buffer holds after a round that packs `need`: what it holds when that suffices (reuse), else the
// layer's `bound` for the round's pairs (never less than `need`).
constexpr size_t pageable_stage_capacity(size_t held, size_t need, size_t bound) {
  return need <= held ? held : std::max(need, bound);
}

}  // namespace flyx::cuda::paged
