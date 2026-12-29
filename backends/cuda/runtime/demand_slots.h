// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Planes with a slot a token (or a group of them), whose memory is mapped only as far as the session's positions have
// reached (flyx_seq::demand_bufs).
#pragma once

#include "backends/cuda/backend.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace flyx::cuda {

// The bytes a plane needs mapped for positions [0, end): a slot for each `group` of them, and `pad` after the last.
// Dry admission, live projections and the growth itself round each plane separately.
inline size_t demand_bytes(int64_t end, size_t stride, int64_t max_slots, int group, int pad) {
  if (end <= 0 || !stride || max_slots <= 0) return 0;
  const int64_t slots = std::min(max_slots, (end - 1) / group + 1 + pad);
  return size_t(slots) * stride;
}

struct DemandPlane {
  size_t stride = 0;  // bytes a slot
  int64_t slots = 0;
  int group = 1;      // positions a slot
  int pad = 0;        // slots read or written past the last position's
  bool zero = false;  // new slots start as zeros
  const char* name = nullptr;
};

// One such plane of the session's, counted where s->dry; a plain allocation where mapping cannot grow it or the whole
// is no more than a granule.
void* alloc_demand(const flyx_bmodel* m, flyx_seq* s, const DemandPlane& p);

}  // namespace flyx::cuda
