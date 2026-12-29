// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The bound weight layout as candidate plans move away from it: what each object's move costs, and what leaves.
#pragma once

#include <cstdint>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/key_set.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "core/plan/unified_planner.h"

namespace flyx::plan {

// The bound layout (RuntimeStateSnapshot::active_weights) read against candidate manifests: a kMoveIn* code per object
// (ResidencySolverInput::move_in_source) and what the layout holds outside a manifest. Shared weights only, compared by
// object key, so the same count of different experts still moves; KV and state are never read as missing. Built once
// per plan() call, never on the steady decode fast path; each manifest then costs one pass over its objects.
class MoveInSource {
 public:
  MoveInSource(const RuntimeStateSnapshot& st, uint64_t granule_bytes);

  std::vector<uint8_t> codes(const interfaces::ResourceManifest& m) const;

  std::vector<uint8_t> must_be_resident(const interfaces::ResourceManifest& m) const;

  // Residents of the bound layout the manifest does not name: every candidate of it retires them (the runtime retires
  // a resident outside the next plan when its class is migrated; session-permanent weights never leave).
  MoveInCost outside(const interfaces::ResourceManifest& m) const;

  MoveInCost price(const interfaces::ResourceManifest& m, const WalkPlan& wp, const HardwareSpeeds& speeds,
                   bool packed) const;

  uint64_t bound_retirable_bytes() const { return all_.leave_bytes; }
  uint64_t bound_single_copy_bytes() const { return all_.d2h_bytes; }

 private:
  // Whether a resident of the bound layout leaves when the next plan does not keep it. The class comes from the key's
  // top byte (default_object_key); a byte that names no class is taken as migrated (the conservative side).
  bool retires(uint64_t key) const;
  uint64_t granules(uint64_t bytes) const { return (bytes > 0 && gran_ > 0) ? (bytes + gran_ - 1) / gran_ : 0; }

  const ActiveWeightLayout* src_ = nullptr;  // nullptr: unknown
  uint32_t active_mask_ = ~0u;
  const KeySet* session_resident_ = nullptr;
  uint64_t gran_ = 0;
  bool weights_on_disk_ = false;
  MoveInCost all_;  // every retirable resident of the bound layout
  int all_single_ = 0;
};

}  // namespace flyx::plan
