// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The live bridge: what the engine knows when it plans a step (the bound session's resource manifest, the measured
// HardwareSpeeds, the live budgets, the bound weight layout and the expert heat) as the planner's inputs (TreeIndex,
// HardwareProbe, RealProbe, Formula, RequestShape), and the planner's answer back in the manifest's own terms: which
// manifest objects it keeps on the device, most valuable first, the pass shape and the ring depths.
//
// The bridge decides nothing itself and knows no phase: a step is its rows, position, capacity and the width it returns
// to.  It never materializes a plan either: the caller walks the answer once over the exact manifest (resource_walk,
// the pool layout, every pass's budgets), which is the only proof a placement fits; a placement the walk refuses is
// trimmed from the tail of `resident` (the least valuable first) by the measured deficit, never published unchecked.
//
// Indexing a manifest (ManifestTreeIndex): every movable weight object is one tree object, keyed by its manifest id (so
// object keys, tiers and copy sets map one to one, whatever model emitted the manifest).  A non-expert weight is a leaf;
// a physical layer's routed expert objects are one MoE group (one entry per expert object: a group of G experts is one
// entry of their summed heat).  Steps are visits in manifest order, and a weight a later step reads again is the same
// leaf or group visited again: one physical copy, as many visits as steps read it (Inkling's loop, a tied head, the
// drafter's reads of the target's head).  Each step's own work (its FLOPs, activations, K/V and the reads of weights the
// planner does not place) is a weightless leaf of that step.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/planner/planner.h"
#include "core/plan/planner/tree_index.h"

namespace flyx::plan {

// One step's work at `rows` rows (StepWorkEstimate: FLOPs, weight / K/V / activation bytes, MoE geometry).
using StepWorkAtRowsFn = std::function<StepWorkEstimate(size_t step, int rows)>;

struct ManifestTreeIndex {
  TreeIndex index;
  std::vector<int> manifest_id;  // per tree object: its manifest object id
  std::vector<int> tree_obj;     // per manifest object: its tree object (-1: not placed by the planner)
  std::vector<int> group_layer;  // per tree group: its physical layer
  std::vector<int> group_top_k;  // per tree group: routed experts per row
  int work_rows = 0;             // the rows the leaves' work was read at
};

// Indexes `m`'s weight objects with `candidate[id]` set (one entry per manifest object).  `work` (optional) gives each
// step's work at a row count; the leaves' FLOPs, activations and scratch are read at 1 and `work_rows` rows and
// interpolated linearly in rows (no work: weights only, every visit memory bound).  `top_k_of_layer` (optional) gives a
// layer's routed experts per row when its steps' work does not.
ManifestTreeIndex index_manifest(const interfaces::ResourceManifest& m, const std::vector<uint8_t>& candidate,
                                 const StepWorkAtRowsFn& work, int work_rows,
                                 const std::function<int(int)>& top_k_of_layer = {});

// The live inputs of one planner call over an indexed manifest.
struct LiveStep {
  ManifestTreeIndex* tree = nullptr;  // reordered in place by the step's heat and copy sets
  const HardwareSpeeds* speeds = nullptr;
  // Per manifest object: its share of its layer's routing (expert objects; empty or 0 everywhere: uniform).
  std::vector<double> expert_share;
  // Per manifest object: the bound layout holds a device copy (the copy set's device bit).
  std::vector<uint8_t> on_device;
  // Per manifest object: its host copy is pageable (staged through the pinned ring), else pinned.
  std::vector<uint8_t> host_pageable;
  // The device bytes the planner's objects may take, its stream arena and scratch included (what the walk leaves for
  // them once every object the planner does not place is charged).
  uint64_t device_room_bytes = 0;
  uint64_t granule_bytes = 2ull << 20;
  RequestShape shape;
  Formula formula;
};

struct LiveAnswer {
  bool ok = false;
  std::string error;
  Plan plan;
  // Manifest ids the plan keeps on the device during the step, most valuable per byte first.
  std::vector<int> resident;
  // Manifest ids it does not, most valuable per byte first (what a caller with room left would add next).
  std::vector<int> rest;
  // Each one's value per byte held: the bytes of it the step is expected to read per byte (a leaf: its visits; an
  // expert: its touch chance over a pass's rows times its group's visits).  Parallel to resident and rest.
  std::vector<double> resident_value, rest_value;
};

// The planner's answer for `step`: one Planner::plan call on the indexed tree, reordered in place by the live heat and
// copy sets first (the order is a function of those alone, whatever order the tree was left in).
LiveAnswer plan_live_step(const LiveStep& step);

// The machine as the planner sees it: one GPU (device memory of `device_room_bytes`, the VMM granule), pinned and
// pageable host memory, the disk, and the measured links between them; the GPU's roofline from the GEMM anchors, the
// attention rate, the HBM rate and the launch floor.  No CPU device: cold experts stay on the GPU's paths (Gate 4:
// an automatic CPU choice needs bit-exact evidence the speeds carry, which the walk's own policy keeps).
HardwareProbe hardware_probe_of(const HardwareSpeeds& speeds, uint64_t device_room_bytes, uint64_t granule_bytes);

// What indexing reads of a manifest (its weight objects, their bytes, owners and heat priors, and every step's reads):
// manifests that differ only in session stamps, positions or K/V sizes index alike.
uint64_t manifest_fingerprint(const interfaces::ResourceManifest& m);

// A cache of indexed manifests, one per (manifest fingerprint, candidate set, work rows): the TreeIndex of a loaded
// model is built once and reused by every later step whose manifest indexes alike (a new session, a later position).
// The leaves' work is the first build's (a later context moves attention FLOPs only, which price shapes, never
// residency); clear() drops it with the planner's other caches.
class ManifestTreeCache {
 public:
  // `m` is held while it is the last manifest asked for, so its fingerprint is read once per manifest object.
  ManifestTreeIndex& get(const std::shared_ptr<const interfaces::ResourceManifest>& m,
                         const std::vector<uint8_t>& candidate, const StepWorkAtRowsFn& work, int work_rows,
                         const std::function<int(int)>& top_k_of_layer = {});
  void clear() {
    entries_.clear();
    last_.reset();
  }
  uint64_t builds() const { return builds_; }
  uint64_t hits() const { return hits_; }

 private:
  struct Entry {
    uint64_t key = 0;
    std::unique_ptr<ManifestTreeIndex> index;
  };
  static constexpr size_t kCap = 8;
  std::vector<Entry> entries_;
  std::shared_ptr<const interfaces::ResourceManifest> last_;
  uint64_t last_fingerprint_ = 0;
  uint64_t builds_ = 0, hits_ = 0;
};

}  // namespace flyx::plan
