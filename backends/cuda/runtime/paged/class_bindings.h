// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Active paged object classes (incremental rollout mask) and class-binding hooks.
//
// Each class switch (Class 1 workspace, Class 2 K/V, Class 3 dense weights, Class 4 expert groups, Class 5 row
// results) enables its bit in kActivePagedClasses, registers its objects' fixed-VA / host bindings in PagedRuntime,
// and deletes its old allocation in the same commit. StepExecutor strictly executes every piece whose ObjectClass bit
// is set in active_classes_mask and skips not-yet-migrated classes.
#pragma once

#include "backends/cuda/runtime/paged/paged_runtime.h"

#include <cstdint>

struct flyx_bmodel;

namespace flyx::cuda::paged {

// Class 1 (per-layer workspace) is live on the paged fixed-VA ObjectTable and StepExecutor.
// Subsequent class commits OR in their class bit(s) here:
//   Class 2 (K/V):            | object_class_bit(ObjectClass::kv_exact) | object_class_bit(ObjectClass::kv_draft)
//   Class 3 (dense weights):  | object_class_bit(ObjectClass::dense_weights)
//   Class 4 (expert groups):  | object_class_bit(ObjectClass::expert_group)
//   Class 5 (row results):    | object_class_bit(ObjectClass::row_result) | object_class_bit(ObjectClass::feature_tap)
constexpr uint32_t kActivePagedClasses = object_class_bit(ObjectClass::workspace);

// Called by set_resource_plan right after PagedRuntime::load_plan(plan).
// Each class commit binds its objects' fixed device VAs and pinned host sources (F-02) here via one helper call:
//   Class 2 (K/V):            bind_paged_kv(m);
//   Class 3-4 (weights):      bind_paged_weights(m);
//   Class 5 (row results):    bind_paged_row_results(m);
inline void bind_active_class_objects(flyx_bmodel* m) { (void)m; }

}  // namespace flyx::cuda::paged
