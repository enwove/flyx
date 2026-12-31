// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the K/V layers in pageable host memory share: the mapped pages their missed pairs are gathered through and
// each one's drain of a round's rows, and what a session counts for layers a later budget may spill.
#pragma once

#include "backends/cuda/runtime/kv_tier_plan.h"
#include "backends/cuda/runtime/paged/sparse_kv_plan.h"

namespace flyx::cuda {

// Points a cache whose exact rows lie in pageable host memory (its host planes, device part and ring set) at the mapped
// block (`host` and `dev`: its two addresses): the gather every such cache shares, whose misses are counted behind
// miss_map's block.max_misses entries, and the block's `layer`th drain, which joins s->page_drain_host.
void bind_page_gather(flyx_seq* s, KvBuf& b, int hd, const paged::PageGatherBlock& block, size_t layer, void* host,
                      void* dev, int32_t* miss_map);

// The gather and the drains of s->page_layers; nothing where no layer is pageable.
void alloc_spill_buffers(const flyx_bmodel* m, flyx_seq* s, const KvTierPlan& plan);

// Windows automatic mode: seq_new_in() re-queries the live WDDM non-local budget, so concurrent sessions or other
// processes using shared GPU memory may spill more (or fewer) layers than seq_size() saw at planning time.
// Unconditionally reserve the worst-case VRAM, host memory, and graph room across all possible spill counts
// 0..s->copies so real allocations never exceed what seq_size() reported to core/plan/budget.cpp (AGENTS.md).
// s->page_spill_auto on both dry and live sessions, so graph_room(live) matches the room leased by seq_size().
void reserve_worst_spill(const flyx_bmodel* m, flyx_seq* s, const KvTierPlan& plan);

}  // namespace flyx::cuda
