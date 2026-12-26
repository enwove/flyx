// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/bind_rows.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"

#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {

namespace {

bool has_active_object_class(const flyx_bmodel* m, ObjectClass kind) {
  if (!m || !m->paged) return false;
  if ((m->paged->active_classes_mask() & object_class_bit(kind)) == 0) return false;
  const auto& objs = m->paged->objects();
  for (size_t id = 0; id < objs.size(); ++id) {
    const auto& rec = objs.get(int(id));
    if (rec.active && rec.kind == kind) return true;
  }
  return false;
}

}  // namespace

bool has_paged_row_results(const flyx_bmodel* m) { return has_active_object_class(m, ObjectClass::row_result); }

bool has_paged_feature_taps(const flyx_bmodel* m) { return has_active_object_class(m, ObjectClass::feature_tap); }

float* resolve_live_row_ptr(const ObjectTable& objs, int tid, size_t slice_offset_bytes, size_t slice_bytes,
                            const char* role) {
  if (tid < 0) {
    throw std::logic_error(std::string("paged bind_rows: missing ObjectTable id for ") + role);
  }
  const ObjectRecord& rec = objs.get(tid);
  if (slice_bytes > 0 && !objs.device_range_resident_or_bound(tid, slice_offset_bytes, slice_bytes)) {
    throw std::logic_error(std::string("paged bind_rows: ") + role + " ('" + rec.name + "' range [" +
                           std::to_string(slice_offset_bytes) + ", " +
                           std::to_string(slice_offset_bytes + slice_bytes) +
                           ")) is neither bound in the streaming arena nor mapped on its fixed VA");
  }
  return reinterpret_cast<float*>(objs.current_device_ptr(tid, slice_offset_bytes, slice_bytes));
}

float* fixed_row_ptr(const ObjectTable& objs, int tid, size_t slice_offset_bytes) {
  if (tid < 0) return nullptr;
  const ObjectRecord& rec = objs.get(tid);
  if (!rec.fixed_device_ptr() || slice_offset_bytes > rec.va_bytes) return nullptr;
  return reinterpret_cast<float*>(rec.fixed_device_ptr() + slice_offset_bytes);
}

}  // namespace flyx::cuda::paged
