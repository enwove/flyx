// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <set>

namespace flyx::cuda {

// New sequences need room for the widest live permanent plan. A retained shared allocation can be wider.
inline int sequence_prefill_width(const std::multiset<int>& live_rows, int allocated_rows) {
  return live_rows.empty() ? allocated_rows : *live_rows.rbegin();
}

}  // namespace flyx::cuda
