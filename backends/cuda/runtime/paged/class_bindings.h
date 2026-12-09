// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Active paged object classes (incremental rollout mask) and class-binding hooks.
//
// Each class switch (Class 1 workspace, Class 2 K/V, Class 3 dense weights, Class 4 expert groups, Class 5 row
// results) enables its bit in kActivePagedClasses, registers its objects' fixed-VA / host bindings in PagedRuntime,
// and deletes its old allocation in the same commit. StepExecutor strictly executes every piece whose ObjectClass bit
// is set in active_classes_mask and skips not-yet-migrated classes.
#pragma once

#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"

#include <cstdint>

struct flyx_bmodel;

namespace flyx::cuda::paged {

// Classes 1, 3, and 4 (workspace, dense weights, expert groups, embed, head) are live on the paged executor.
// Subsequent class commits OR in their class bit(s) here:
//   Class 2 (K/V):            | object_class_bit(ObjectClass::kv_exact) | object_class_bit(ObjectClass::kv_draft)
//   Class 5 (row results):    | object_class_bit(ObjectClass::row_result) | object_class_bit(ObjectClass::feature_tap)
constexpr uint32_t kActivePagedClasses =
    object_class_bit(ObjectClass::workspace) | object_class_bit(ObjectClass::dense_weights) |
    object_class_bit(ObjectClass::expert_group) | object_class_bit(ObjectClass::embed_weights) |
    object_class_bit(ObjectClass::head_weights);

// Called by set_resource_plan right after PagedRuntime::load_plan(plan).
inline void bind_active_class_objects(flyx_bmodel* m) { bind_paged_weights(m); }

}  // namespace flyx::cuda::paged
