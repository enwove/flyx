// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/bind_rows.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"

#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {

bool has_paged_row_results(const flyx_bmodel* m) {
  if (!m || !m->paged) return false;
  if ((m->paged->active_classes_mask() & object_class_bit(ObjectClass::row_result)) == 0) return false;
  const auto& objs = m->paged->objects();
  for (size_t id = 0; id < objs.size(); ++id) {
    const auto& rec = objs.get(int(id));
    if (rec.active && rec.kind == ObjectClass::row_result) return true;
  }
  return false;
}

bool has_paged_feature_taps(const flyx_bmodel* m) {
  if (!m || !m->paged) return false;
  if ((m->paged->active_classes_mask() & object_class_bit(ObjectClass::feature_tap)) == 0) return false;
  const auto& objs = m->paged->objects();
  for (size_t id = 0; id < objs.size(); ++id) {
    const auto& rec = objs.get(int(id));
    if (rec.active && rec.kind == ObjectClass::feature_tap) return true;
  }
  return false;
}

void bind_paged_rows(flyx_bmodel* /*m*/) {
  // Row results are transient activations produced during a prefill pass (no load-time contents to copy into
  // resident pins; PagedRuntime already maps/pins any Keep::resident row_result objects at load_plan, and
  // regions/paged_row_banks.cpp resolves resident fixed VAs and streamed arena addresses at every step).
}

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
