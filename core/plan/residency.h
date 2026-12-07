// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Per-layer residency & KV boundary seam (offload-plan.md Sections 7, 9, 13):
// decode_layout (defined in layout_generator.h/.cpp) and resplit.
// Pure: plain data in/out, zero backend calls, zero clocks.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/plan/baked_state.h"
#include "core/plan/layout_generator.h"
#include "core/plan/speed_table.h"

namespace flyx::plan {

inline const char* resplit_implementation_name() { return "v1_noop_admission_only"; }

// Section 13 seam: mid-session KV boundary re-split when VRAM frees or tightens.
// v1 implementation is a no-op (boundaries remain fixed at admission).
// Second implementation (no backend change needed): Session::relayout
// (core/session/session.h: detach saves state snapshot to host RAM -> attach
// creates sequence with new per-layer flyx_seq_layout -> loads snapshot),
// priced by whole filled state down and back up plus fixed relayout_ms,
// conditioned on host snapshot room and payback within committed tokens.
struct ResplitRequest {
  std::vector<LayerResidency> current;
  uint64_t free_vram_bytes = 0;
  uint64_t free_host_snapshot_bytes = 0;
  int committed_remaining_tokens = 0;
};

struct ResplitResult {
  bool moved = false;
  std::string implementation = resplit_implementation_name();
  std::string reason = "v1_noop_admission_only";
  std::vector<LayerResidency> next;
};

ResplitResult resplit(const ResplitRequest& req, const SpeedTable& speed);

}  // namespace flyx::plan
