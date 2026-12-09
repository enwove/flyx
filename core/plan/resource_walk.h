// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The walk: a pure function over a model's resource manifest (core/interfaces/resource_manifest.h) and a placement
// of its objects.  It goes through the steps in execution order and says, for each one, what is live on the card (by
// object and owner), what crosses PCIe before and after it, which pieces to pull for the next step, which to release,
// and which to write back; then the peak step and the peak bytes.  Peak = the largest step, not the sum of what
// exists.  It knows no model, backend or kernel.
//
// A piece is (object, slice): what one use touches.  Placements:
//   resident   on the card for the whole walk, the object's bytes once.
//   streamed   in host memory; a run of consecutive steps that use the piece pulls it in (copied during the step
//              before), and releases it after the run; a run that wrote it writes it back first (D2H).
//   lent       on the card from its first use to its last, no PCIe: lent from the pool between layers.
//   host_read  never on the card; each use reads its bytes in place over PCIe.
// A streamed piece used again later is released and pulled again (`hold_between_uses` 0) or held (1): the walk
// lists both costs in `gaps` so the planner can choose.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

enum class Keep : uint8_t { resident, streamed, lent, host_read };

struct WalkPlan {
  std::vector<Keep> keep;                      // per object id
  std::vector<uint8_t> hold_between_uses;      // per object id (empty: release between runs)
};

// Every object on the card for the whole walk; used where a manifest is checked against a backend that keeps all.
WalkPlan keep_everything(const interfaces::ResourceManifest& m, Keep how = Keep::resident);

// Floor placement: every object streamed from host memory (pull before use, release after; write-back only changed).
WalkPlan floor_plan(const interfaces::ResourceManifest& m);

struct Piece {
  int object = 0;
  int slice = 0;
  uint64_t bytes = 0;
};

struct LiveItem {
  int object = -1;  // -1: the step's workspace
  int slice = 0;
  interfaces::ObjectKind kind = interfaces::ObjectKind::dense_weights;
  interfaces::ObjectOwner owner;
  Keep how = Keep::resident;
  bool prefetch = false;  // on the card for the next step, not this one
  uint64_t bytes = 0;
};

struct StepWalk {
  uint64_t live_bytes = 0;       // everything on the card during the step, its workspace included
  uint64_t resident_bytes = 0, lent_bytes = 0, streamed_bytes = 0, prefetch_bytes = 0, workspace_bytes = 0;
  uint64_t h2d_before = 0;       // pulled before the step (copied during the step before)
  uint64_t d2h_after = 0;        // written back after it
  uint64_t host_read_bytes = 0;  // read in place over PCIe during it
  std::vector<Piece> pull_for_next;  // pieces the next step needs that are not on the card now
  std::vector<Piece> release;        // pieces that leave the card after this step
  std::vector<Piece> write_back;     // pieces of host-resident objects this step changed (D2H before release)
  std::vector<LiveItem> live;        // when WalkOptions::detail
  // VMM mapping cost of this step's pulls, releases, and workspace delta (0 when WalkOptions::vmm_granule_bytes == 0).
  uint32_t vmm_map_calls = 0;
  uint32_t vmm_unmap_calls = 0;
  uint32_t vmm_access_calls = 0;
  double vmm_overhead_ms = 0.0;
};

// A streamed piece used at steps `from` and `to` with none between: hold it (live_steps steps of its bytes held)
// or release it and pull it again (h2d bytes, and d2h if it was written).
struct ReuseGap {
  Piece piece;
  int from = 0, to = 0;
  uint64_t hold_byte_steps = 0;
  uint64_t repull_h2d = 0, repull_d2h = 0;
};

struct WalkOptions {
  bool detail = false;  // fill StepWalk::live
  // Optional VMM call cost model (measured per-call times in ms, with 16x/4x/1x granule block composition).
  uint64_t vmm_granule_bytes = 2ull << 20;
  double vmm_map_ms_per_call = 0.0;
  double vmm_unmap_ms_per_call = 0.0;
  double vmm_access_ms_per_call = 0.0;
};

struct WalkResult {
  std::vector<StepWalk> steps;
  std::vector<Piece> pull_before_first;  // the first step's pieces: nothing runs before them
  std::vector<ReuseGap> gaps;
  int peak_step = -1;
  uint64_t peak_bytes = 0;
  uint64_t resident_bytes = 0;  // objects resident for the whole walk
  uint64_t h2d_total = 0, d2h_total = 0, host_read_total = 0;
  uint64_t vmm_map_calls_total = 0;
  uint64_t vmm_unmap_calls_total = 0;
  uint64_t vmm_access_calls_total = 0;
  double vmm_overhead_total_ms = 0.0;
  bool valid = true;
  const char* error = nullptr;
};

WalkResult walk(const interfaces::ResourceManifest& manifest, const WalkPlan& plan, const WalkOptions& options = {});

// Owning flat C-ABI representation of a manifest + walk result for flyx_backend_api::set_resource_plan (ABI 100).
struct FlatResourcePlan {
  std::vector<std::string> names;
  std::vector<flyx_res_object> objects;
  std::vector<flyx_res_step> steps;
  std::vector<flyx_res_piece> pull_before_first;
  std::vector<flyx_res_piece> pieces;
  flyx_resource_plan header{};

  const flyx_resource_plan* c_plan() const { return &header; }
};

FlatResourcePlan flatten_resource_plan(const interfaces::ResourceManifest& manifest, const WalkResult& walk_result,
                                       const interfaces::ManifestRequest& req, uint64_t max_workspace_bytes = 0);

}  // namespace flyx::plan
