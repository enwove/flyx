// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Paged Inkling Classes 3 & 4 (dense_weights, expert_group, plus embed_weights & head_weights):
// binds pinned external host slabs into PagedRuntime's ObjectTable, deletes legacy LayerRing /
// ExpertAddressSpace backing, populates newly resident VRAM objects, and updates block pointers.
#pragma once

#include "flyx/backend_abi.h"

#include <vector>

struct flyx_bmodel;

namespace flyx::cuda::paged {

// Called right after PagedRuntime::load_plan(plan).
void bind_paged_weights(flyx_bmodel* m);

// True if `m` has migrated its weights onto PagedRuntime.
bool has_paged_weights(const flyx_bmodel* m);

// True if `block_index`'s dense/embed/head weight object is currently resident on device.
bool is_paged_block_dense_resident(const flyx_bmodel* m, int block_index);

// Observed per-layer residency (dense_on_device, resident_experts) in LayerRing::weight_layers() order.
std::vector<flyx_layer_residency> read_paged_weight_residency(const flyx_bmodel* m);

// Called when PagedRuntime::load_plan(nullptr) drops all resident pins.
void on_paged_plan_cleared(flyx_bmodel* m);

}  // namespace flyx::cuda::paged
