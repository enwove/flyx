// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Active paged object classes (incremental rollout mask) and class-binding hooks.
//
// Each class switch (Class 1 workspace, Class 2 K/V, Class 3 dense weights, Class 4 expert groups, Class 5 row
// results) enables its bit in kActivePagedClasses, registers its objects' fixed-VA / host bindings in PagedRuntime,
// and deletes its old allocation in the same commit. StepExecutor strictly executes every piece whose ObjectClass bit
// is set in active_classes_mask and skips not-yet-migrated classes.
#pragma once

#include "backends/cuda/runtime/paged/bind_kv.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"

#include <cstdint>

struct flyx_bmodel;

namespace flyx::cuda::paged {

// Classes 1-7 + kv_draft (workspace, K/V planes + ShortConv window, 2-bit KV draft indexer, dense weights,
// expert groups, embed, head, row results, drafter weights, and feature taps) are live on the paged ObjectTable,
// streaming arena, and StepExecutor.
constexpr uint32_t kActivePagedClasses =
    object_class_bit(ObjectClass::workspace) | object_class_bit(ObjectClass::kv_exact) |
    object_class_bit(ObjectClass::kv_draft) | object_class_bit(ObjectClass::recurrent_state) |
    object_class_bit(ObjectClass::dense_weights) | object_class_bit(ObjectClass::expert_group) |
    object_class_bit(ObjectClass::embed_weights) | object_class_bit(ObjectClass::head_weights) |
    object_class_bit(ObjectClass::row_result) | object_class_bit(ObjectClass::drafter_weights) |
    object_class_bit(ObjectClass::feature_tap);

// The workspace can be mapped before the first plan. Both entry points must choose the same object classes.
void ensure_runtime(flyx_bmodel* m);

// Called right after PagedRuntime place / enter_prefill / enter_decode. Sequence allocations bind
// their fixed VAs at sequence creation (bind_kv.h paged_kv_planes / paged_recurrent_win); this hook
// fills a decode plan's resident pins from the host write-backs, binds weight planes, and prepares row bindings.
inline void bind_active_class_objects(flyx_bmodel* m, const flyx_cold_split* cold_splits = nullptr,
                                      uint32_t n_cold_splits = 0, const flyx_res_pass_plan* pass = nullptr) {
  bool kv_copies_pending = false;
  bind_paged_kv(m, &kv_copies_pending);
  bind_paged_weights(m, cold_splits, n_cold_splits, pass);
  if (kv_copies_pending) m->paged->lanes().sync(FenceStream::kH2DCritical);
}

}  // namespace flyx::cuda::paged
