// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The live bridge: what the engine knows when it plans a step (the bound session's resource manifest, the measured
// HardwareSpeeds, the room the exact walk leaves, the bound weight layout and the expert heat) as the planner's inputs
// (TreeIndex, HardwareProbe, RealProbe, Formula, RequestShape), and the planner's answer back in the manifest's own
// terms: which manifest objects it keeps on the device and what each one saves a step per byte held.
//
// The bridge decides nothing itself and knows no phase: a step is its rows, its reads and the ways the backend's
// kernels reach a cold weight.  It never materializes a plan either: the caller walks the answer once over the exact
// manifest (resource_walk, the pool layout), which is the only proof a placement fits; a placement the walk refuses is
// trimmed from its least valuable end by the measured deficit, never published unchecked.
//
// Indexing a manifest (ManifestTreeIndex): every movable weight object is one tree object, keyed by its manifest id (so
// object keys, tiers and copy sets map one to one, whatever model emitted the manifest).  A non-expert weight is a leaf;
// a physical layer's routed expert objects are one MoE group (one entry per expert object: an object of G experts is
// one entry of their summed share).  Steps are visits in manifest order, and a weight a later step reads again is the
// same leaf or group visited again: one physical copy, as many visits as steps read it (Inkling's loop, a tied head).
// The index holds weights only: the room the planner gets is what the walk leaves once every other byte (K/V, scratch,
// ports, weights the planner does not place) is charged, so nothing is counted twice.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/planner/planner.h"
#include "core/plan/planner/tree_index.h"

namespace flyx::plan {

struct ManifestTreeIndex {
  TreeIndex index;
  std::vector<int> manifest_id;  // per tree object: its manifest object id
  std::vector<int> tree_obj;     // per manifest object: its tree object (-1: not placed by the planner)
  // Per manifest step: its work leaves (a weightless leaf each, its GEMMs and its attention; -1 when indexed without
  // work).  set_step_work() prices them for a request.
  std::vector<int> gemm_leaf, attn_leaf;
  PlanScratch scratch;  // the plans of this index reuse its buffers
  // plan_live_step()'s buffers and its last answer's lists (an equal plan's lists are the same lists).
  struct BridgeScratch {
    std::vector<double> heat, bonus;
    std::vector<uint8_t> emitted, on_device;
    std::vector<int> density_order;  // the last plan's, with its densities and device bits: the lists' inputs
    std::vector<double> density;
    std::vector<int> resident, rest;
    std::vector<double> resident_density, rest_density;
    bool valid = false;
  } bridge;
};

// A layer's routed experts per row and FLOPs per route (0: unknown).
struct LayerMoe {
  int top_k = 0;
  double flops_per_route = 0.0;
};
using LayerMoeFn = std::function<LayerMoe(int physical_layer)>;

// Indexes `m`'s weight objects with `movable[id]` set (one entry per manifest object).  with_work: every step also
// gets two weightless leaves before its weights, its GEMM work and its attention (priced by set_step_work).
ManifestTreeIndex index_manifest(const interfaces::ResourceManifest& m, const std::vector<uint8_t>& movable,
                                 const LayerMoeFn& moe_of_layer, bool with_work = false);

// One step's work at two widths, as the step's work estimate reads it: what the planner prices a slice of `rows`
// rows at a position with (GEMM FLOPs linear in rows, attention FLOPs in rows times position, activation and K/V
// traffic, its scratch and its live outputs).
struct StepWorkLine {
  formula::LinearCost gemm_flops;  // the dense GEMMs (routed experts are their groups' own)
  double attn_flops_per_row_ctx = 0.0;
  double kv_bytes_per_tok = 0.0;    // K/V read per position of context (and held, as the step's K/V)
  double act_bytes_per_row = 0.0;   // activations read and written
  formula::LinearCost scratch;      // the step's workspace at a slice's rows
  double port_bytes_per_row = 0.0;  // its outputs, live for the pass
  int physical_layer = -1;
};
void set_step_work(ManifestTreeIndex& t, size_t step, const StepWorkLine& w);

// What indexing reads of a manifest (its weight objects, their bytes, owners and heat priors, and every step's reads):
// manifests that differ only in session stamps, positions or K/V sizes index alike.
uint64_t manifest_fingerprint(const interfaces::ResourceManifest& m);

// A cache of indexed manifests, one per (manifest fingerprint, movable set): the TreeIndex of a loaded model is built
// once and reused by every later step whose manifest indexes alike (a new session, a later position), whether or not
// the caller caches its own plans.  The groups' order and shares are the last step's (reorder() redoes them).
class ManifestTreeCache {
 public:
  // `m` is held while it is the last manifest asked for, so its fingerprint is read once per manifest.
  ManifestTreeIndex& get(const std::shared_ptr<const interfaces::ResourceManifest>& m,
                         const std::vector<uint8_t>& movable, const LayerMoeFn& moe_of_layer, bool with_work = false);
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

// The machine as the planner sees it: one GPU of `device_bytes` (its VMM granule and measured page-table costs),
// pinned and pageable host memory, the disk, the shared Host DDR ceiling (HardwareSpeeds::effective_host_ddr_bytes_per_ms,
// incorporating ddr_contention_curve), and the measured links between them (using HardwareSpeeds::mapped_read_bytes_per_ms
// for the in-place mapped read, with its gather alternative); the GPU's roofline from the GEMM anchors, the attention rate,
// the HBM rate and the launch floor; and, when cpu_cold_bytes_per_ms > 0, the host CPU ComputeDevice (marked with
// cpu_cold_bit_exact_with_gpu for Gate 4).
HardwareProbe hardware_probe_of(const HardwareSpeeds& speeds, uint64_t device_bytes, uint64_t granule_bytes);

// The live inputs of one residency choice over an indexed manifest.
struct LiveStep {
  ManifestTreeIndex* tree = nullptr;  // reordered in place by the step's heat and copy sets, its reads set
  const HardwareSpeeds* speeds = nullptr;
  // Per manifest object: its share of its layer's routes (expert objects; empty or 0 everywhere: uniform).
  std::vector<double> expert_share;
  // Per manifest object: a retention bonus in share units (expert ordering only; empty: none).
  std::vector<double> expert_bonus;
  // Per manifest object: the bytes a step reads of it (weights the step reads other than once per visit: a
  // speculative round's head and drafter, an embedding table's gathered rows; < 0: every visit reads it whole).
  std::vector<double> step_read_bytes;
  // Per manifest object: the bound layout holds a device copy.
  std::vector<uint8_t> on_device;
  // Per manifest object: its host copy is pageable (staged through the pinned ring), else pinned.
  std::vector<uint8_t> host_pageable;
  // No layout is bound yet (a load places every weight straight into its tier, or nothing is known of the device):
  // placing a weight on the device costs no more than placing it on the host, so no move is charged.
  bool free_placement = false;
  // The device bytes the planner's weights may take (what the walk leaves them, granule-floored).
  uint64_t room_bytes = 0;
  // The host's pinned and private RAM budgets for the step's host copies (0: unchecked).  Past the pinned budget the
  // planner prices the cold weights it spills to pageable memory (staged through the ring each time they are read).
  uint64_t host_pinned_bytes = 0;
  uint64_t host_ram_bytes = 0;
  // A resident routed expert gives up its host copy while it is resident (formula::Formula::single_copy_experts).
  bool single_copy_experts = false;
  uint64_t granule_bytes = 2ull << 20;
  RequestShape shape;
  Formula formula;
};

struct LiveAnswer {
  bool ok = false;
  std::string error;
  Plan plan;
  // Manifest ids the plan keeps on the device, with what each saves a step per byte held (ms / byte).
  std::vector<int> resident;
  std::vector<double> resident_density;
  // Every other indexed object with a positive density (what a caller with more room would add, densest first).
  std::vector<int> rest;
  std::vector<double> rest_density;
};

// The planner's residency for `step`: one Planner::plan call on the indexed tree.
LiveAnswer plan_live_step(const LiveStep& step);

}  // namespace flyx::plan
