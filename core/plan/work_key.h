// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Work key (2D offload): what decides the plan. Section 1 of
// docs/design/offload-plan.md: batch kind + total rows R + attention work A,
// where A = sum over requests of (r_i x c_i + r_i(r_i+1)/2). A rows-weighted
// mean context drops the r_i^2 term, so 1+3 and 2+2 rows at the same context
// collide (7 vs 6 new causal pairs at c = 0). Each kind is priced only from
// measurements of that kind. Pure plain data + pure arithmetic: no backend
// calls, no clocks.
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace flyx::plan {

// Batch kind is discrete: single (one request: a prompt or one decode round)
// or fused_decode (launch_batch, at most FLYX_MAX_ROWS rows).
enum class BatchKind { single = 0, fused_decode = 1 };

struct WorkKey {
  BatchKind kind = BatchKind::single;
  int rows = 0;                // R: total rows of the unit
  int64_t context_length = 0;  // single only: KV already present (0 for fused_decode)
  double attention_work = 0;   // A: attention over KV present plus causal pairs among new rows
  bool operator==(const WorkKey&) const = default;
};

// Sections 1 and 5 seam (one implementation + dedicated unit tests in
// tests/core/plan/work_key_test.cpp). A new axis (e.g. CPU attention ranges,
// multi-GPU) adds a field here; the table and the callers keep their shape.
inline const char* work_key_implementation_name() { return "total_rows_plus_attention_work"; }
inline WorkKey make_work_key(BatchKind kind, const std::vector<std::pair<int, int>>& requests) {
  WorkKey key;
  key.kind = kind;
  for (const auto& [rows, context] : requests) {
    if (rows <= 0) continue;
    key.rows += rows;
    key.attention_work += double(rows) * double(context) + double(rows) * double(rows + 1) / 2.0;
  }
  if (kind == BatchKind::single && !requests.empty()) {
    for (const auto& [rows, context] : requests) {
      if (rows > 0) {
        key.context_length = int64_t(context);
        break;
      }
    }
  }
  return key;
}

// Convenience for the single-request case (one prompt or one decode round).
inline WorkKey make_single_key(int rows, int context) { return make_work_key(BatchKind::single, {{rows, context}}); }

}  // namespace flyx::plan
