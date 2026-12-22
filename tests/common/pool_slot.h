// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The slot a decode pool layout gives an object (core/plan/pool_layout.h), null where it gives none.
#pragma once

#include "core/plan/pool_layout.h"

namespace flyx::test {

inline const plan::PoolSlotLayout* slot_of(const plan::PoolLayout& l, int object_id) {
  for (const plan::PoolSlotLayout& s : l.slots)
    if (s.object_id == object_id) return &s;
  return nullptr;
}

}  // namespace flyx::test
