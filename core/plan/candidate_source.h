// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Candidate source (2D offload): which plans exist. Section 3 of
// docs/design/offload-plan.md: L2 enumerates a small, finite set from memory
// facts only. Section 13 seam: one small interface, exactly one
// implementation today (width grid x expert eviction x cold path x order),
// dedicated unit tests in tests/core/plan/candidate_source_test.cpp. Whole-layer
// runtime residency for dense models, CPU attention, or a new backend primitive
// would add candidates here only. Pure plain data in and out: reads only the
// table's cached authoritative bills and resource snapshot (no backend calls,
// no clocks).
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/plan/baked_state.h"
#include "core/plan/memory_table.h"
#include "core/plan/offload_plan.h"

namespace flyx::plan {

// One quoted candidate: the plan plus L2's per-candidate facts.
struct QuotedCandidate {
  OffloadPlan plan;
  bool fits = false;         // resident weights + workspace + reserved KV fit the VRAM budget
  uint64_t workspace_bytes = 0;  // workspace_bytes(w)
  uint64_t evict_bytes = 0;      // device to host (0 where the host copy exists: the backend's answer)
  uint64_t reload_bytes = 0;     // host to device
  bool invalidates_graph = false;  // the move invalidates captured graphs
  bool write_kv_to_host = false;   // L2 session KV writes back to host
  std::vector<LayerUploadQuote> layer_uploads;  // L2 per-layer streaming bytes & memory classes
  bool operator==(const QuotedCandidate&) const = default;
};

// Candidate source seam (section 13). Today's implementation:
// - Width grid W = {1, 2, 4, ..., w_max}. w_max is the largest width whose row
//   buffers fit when every routed expert is evicted (derives from workspace
//   bytes vs free VRAM, never from a constant).
// - For each w in W, the largest fitting experts_per_layer (resident weights +
//   workspace(w) + reserved KV fit the VRAM budget). When even zero resident
//   experts do not fit, w is dropped.
// - cold_path in the paths the backend reported (the issued bills' paths);
//   order in {pass_by_pass, layer_by_layer}; own_row_buffers = (w >
//   shared_row_buffers).
// Unknown (no authoritative bills, no resource snapshot, no shared width,
// unquoted move bytes) refuses: enumerate yields no candidates and names the
// gap in refuse_reason. Borrow-target and pre-open bills are not steady-state
// unit residencies and are skipped.
class CandidateSource {
 public:
  static const char* implementation_name();  // recorded in PlanTable, printed in logs/trace

  static std::vector<QuotedCandidate> enumerate(const BakedState& baked, const MemoryTable& table,
                                               std::string* refuse_reason = nullptr);
};

}  // namespace flyx::plan
