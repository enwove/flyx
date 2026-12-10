// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Class 5 (row results): generic ObjectTable primitives (no model-specific bank roles or conventions).
// Model-specific row-bank state, hidden-object resolution, and per-step pointer rebinding live in
// backends/cuda/regions/paged_row_banks.h.
#pragma once

#include <cstddef>

struct flyx_bmodel;

namespace flyx::cuda::paged {

class ObjectTable;

// Returns true when ObjectClass::row_result is enabled in active_classes_mask() and the loaded ObjectTable holds
// active row_result objects. Non-manifest models return false.
bool has_paged_row_results(const flyx_bmodel* m);

// Returns true when ObjectClass::feature_tap is enabled in active_classes_mask() and the loaded ObjectTable holds
// active feature_tap objects. Non-manifest models return false.
bool has_paged_feature_taps(const flyx_bmodel* m);

// Called by bind_active_class_objects() after PagedRuntime::load_plan(plan).
void bind_paged_rows(flyx_bmodel* m);

// Resolves a live device pointer for `tid` over [slice_offset_bytes, slice_offset_bytes + slice_bytes) from
// ObjectTable (streaming-arena address when arena-bound, fixed VA when resident or direct-mapped). Throws if
// `tid < 0` or the range is neither arena-bound nor device-mapped.
float* resolve_live_row_ptr(const ObjectTable& objs, int tid, size_t slice_offset_bytes, size_t slice_bytes,
                            const char* role);

// Returns the fixed VA pointer for `tid` + `slice_offset_bytes` (or nullptr if invalid/out of range), used on
// pass exit so zero streaming-arena pointers survive a pass.
float* fixed_row_ptr(const ObjectTable& objs, int tid, size_t slice_offset_bytes);

}  // namespace flyx::cuda::paged
