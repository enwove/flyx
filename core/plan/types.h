// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The planner's plain value types: the machine (HardwareProbe), what is live on it now (RealProbe), the request
// (RequestShape: objective physical quantities only), the formula's own constants (Formula) and the plan it returns
// (Plan, with its flat ScheduleOp / ScheduleDep schedule).
//
// One request shape for every kind of step.  A step is its rows (1: one token; 1 + draft_k: a speculative verify or a
// batch of sessions; 89: a short continuation; 32768: a long prompt; a vision tree's patches), the position it starts
// at, the session's capacity, the width the session is expected to come back to and how many steps of a width are
// expected: there is no phase.  The same formula prices all of them; what differs is only the numbers.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/plan/formula/bandwidth.h"
#include "core/plan/formula/compute.h"
#include "core/plan/formula/space.h"
#include "core/plan/formula/topology.h"

namespace flyx::plan {

// The machine: its memory nodes, buses and links, and its compute devices (the CPU and every GPU alike).
struct HardwareProbe {
  formula::HardwareTopology topo;
  std::vector<formula::ComputeDevice> devices;
};

// A copy already in flight when planning starts (an image's projector weights, host embedding rows, a PLE table
// being read): the planner does not issue it again; the visit reading `obj` waits for ready_ms instead.
struct PrefetchOfferSummary {
  int obj = -1;
  formula::NodeId dst = 0;
  uint64_t bytes = 0;
  double ready_ms = 0.0;  // from the plan's start (<= 0: already there)
};

// What is live now.
struct RealProbe {
  std::vector<formula::CopySet> copy_sets;  // per tree object: the nodes holding a clean replica now
  std::vector<formula::DeviceMemoryInputs> device_memory;  // one live report per GPU node
  formula::HostMemoryInputs host_memory;
  uint64_t pinned_kv_bytes = 0;      // K/V in pinned host memory
  uint64_t pinned_lease_bytes = 0;   // transient pin and prefetch leases
  uint64_t pageable_kv_bytes = 0;    // K/V in private pageable memory
  uint64_t clean_standby_bytes = 0;  // clean disk-backed stores (a vision disk store's standby pages): billed 0
  std::vector<formula::HostSpaceDemand> other_host_parts;  // other GPUs' plans and other models on this host
  std::vector<formula::ActiveTransfer> background_transfers;  // copies other work keeps running on shared buses
  std::vector<PrefetchOfferSummary> offers;

  // The layout the executor runs now.
  bool active_layout_valid = false;
  uint64_t layout_version = 0;         // bumped by every change of copy_sets
  uint64_t active_layout_version = 0;  // the version the active graphs were captured on
  int64_t replan_at = 0;               // the position past which the active layout must be planned again
  int active_max_rows = 0;             // the widest step its ports, arena and graphs hold
  int active_device = -1;              // the HardwareProbe device it computes on
  formula::DeviceSpaceDemand active_device_demand;
  formula::HostSpaceDemand active_host_demand;
};

// A pass width the backend runs: pass_rows rows a pass, its visits cut into slices of slice_rows (0: the pass).
struct PassShape {
  int pass_rows = 0;
  int slice_rows = 0;
};

// One step: only physical quantities.
struct RequestShape {
  int rows = 1;                 // tokens or patches processed now (1, 1 + draft_k, 89, 32768, ...)
  int64_t pos_begin = 0;        // the session's K/V position before this step
  int64_t max_ctx = 0;          // the session's K/V capacity
  uint64_t session_id = 0;
  int next_expected_rows = 1;   // the width of the steps expected after this one (0: none, nothing to return to)
  int graph_reuse_hint = 0;     // steps expected at this width (amortizes moves and graph capture)
  int max_slice_rows = 16384;   // the kernels' widest slice
  std::vector<PassShape> allowed_shapes;  // the backend's legal widths for this step (empty: the planner's own grid)
  // The ways cold weights may reach the GPU (bit 1 << formula::ColdMode per mode: streamed, read in place); 0: every
  // way the device's links can price.  A backend whose kernels only read cold weights in place names that one.
  uint8_t cold_modes = 0;
};

// The formula's own constants (not the machine's: those are in HardwareProbe).
struct Formula {
  double graph_recapture_ms = 0.5;     // capturing the graphs of a new layout or width
  double unmap_ms_per_object = 0.002;  // dropping a device copy that has a clean replica elsewhere
  double next_eval_plan_ms = 0.02;     // what evaluating one more candidate costs: the search stops when the best
                                       // plan is within this of its own lower bound
  int64_t replan_interval_tokens = 4096;  // a steady layout's validity before heat is looked at again
  bool allow_host_compute = true;      // cold experts may run on a CPU device
  int max_prefetch_depth = 2;
  int min_pass_rows = 512;             // the narrowest pass a wide step is cut into
  int min_slice_rows = 256;            // the narrowest slice
  uint64_t staging_slot_bytes = 0;     // 0: one staging-ring slot holds a visit's largest stage
  // No layout is bound yet (a load places every weight straight into its tier): keeping or dropping a device copy is
  // worth nothing, so residency is filled by its reads alone.
  bool free_placement = false;
  // A resident routed expert (single_copy_experts) or other weight (single_copy_leaves) gives up its host copy while it
  // is resident (single-copy ownership): its pinned bytes leave the host demand.  Otherwise the host copy stays (a
  // mirror the step never reads, the first bytes a short pinned budget sends to pageable memory).
  bool single_copy_experts = false;
  bool single_copy_leaves = false;
};

// ---- the plan ----

enum class ScheduleKind : uint8_t {
  kMoveIn = 0,   // host -> device before the first visit (newly resident weights)
  kWriteback,    // device -> host for a single-copy weight leaving the device
  kDrop,         // a mirrored weight leaving the device (unmap only)
  kDiskRead,     // file -> pageable for a visit
  kStage,        // pageable -> pinned for a visit
  kPull,         // pinned -> device for a visit (its streamed weights)
  kCompute,      // the visit's GPU work (all its slices)
  kHostCompute,  // the visit's cold experts on the CPU
  kRestore,      // device copies the steady layout needs back after the step (tail return home)
};

struct ScheduleOp {
  ScheduleKind kind = ScheduleKind::kCompute;
  int unit = -1;    // the visit in the step's unfolded order (-1: before the first, or after the last)
  int pass = 0;
  int leaf = -1;    // the tree leaf (or -1)
  int group = -1;   // the MoE group (or -1)
  formula::NodeId src = 0, dst = 0;
  uint64_t bytes = 0;
  double start_ms = 0.0, end_ms = 0.0;  // predicted
};

struct ScheduleDep {
  int before = -1;  // index into Plan::ops
  int after = -1;
};

struct PoolSummary {
  formula::NodeId node = 0;
  uint64_t resident_bytes = 0;
  uint64_t stream_arena_bytes = 0;
  uint64_t fixed_bytes = 0;
  uint64_t mapped_bytes = 0;  // granule-rounded pool + fixed (inequality 1's left side)
  uint64_t staging_ring_bytes = 0;
};

struct Plan {
  bool feasible = false;
  bool reused_active_graph = false;  // the fast path: the active layout and graphs hold this step
  std::string refusal;               // why no plan fits (feasible = false)

  int device = -1;                   // the HardwareProbe device computing the step
  formula::NodeId device_node = 0;
  int pass_rows = 0, slice_rows = 0, prefetch_depth = 0, stage_ahead = 0, passes = 0;

  std::vector<formula::CopySet> pass_copy_sets;    // per object, during the step
  std::vector<formula::CopySet> target_copy_sets;  // per object, after it (the steady layout it returns to)
  std::vector<int> group_resident;                 // per MoE group: resident experts during the step
  std::vector<int> target_group_resident;          // per MoE group: after it
  std::vector<uint8_t> group_host_compute;         // per MoE group: its cold experts run on the CPU
  std::vector<uint8_t> group_cold;                 // per MoE group: formula::ColdMode of its cold experts
  std::vector<uint8_t> leaf_place;                 // per tree leaf: formula::LeafPlace during the step
  // Per tree object: what holding it saves the step per byte (ms / byte, moves amortized): its leaf's reads or its
  // hull segment of its group's gain curve, under the winner's cold mode.  0 for an object worth nothing held.
  std::vector<double> object_density;
  // The tree objects worth something held, densest first (the fill's order; equal densities in the order it met
  // them): a caller ranking objects reads this instead of sorting object_density.
  std::vector<int> density_order;
  int64_t replan_at = 0;
  int active_max_rows = 0;
  std::vector<PoolSummary> pools;
  // What the layout left after the step holds (the fast path checks it against the next live report).
  formula::DeviceSpaceDemand steady_device_demand;
  formula::HostSpaceDemand steady_host_demand;
  std::vector<ScheduleOp> ops;
  std::vector<ScheduleDep> deps;

  // Predicted (milliseconds).
  double total_ms = 0.0, move_in_ms = 0.0, compute_ms = 0.0, exposed_stall_ms = 0.0, exposed_return_ms = 0.0;
  double lower_bound_ms = 0.0;
  double score_ms = 0.0;  // what the search minimized: the step plus amortized moves and graph capture
  // Host copies the pinned budget sends to pageable memory (resident mirrors, then cold weights staged when read).
  uint64_t spill_bytes = 0, spill_cold_bytes = 0;
  formula::FourTierResult space;

  // The best candidate of another width than the winner's (pass_rows 0: none was searched).
  int runner_up_pass_rows = 0, runner_up_slice_rows = 0, runner_up_prefetch_depth = 0;
  double runner_up_score_ms = 0.0;

  // Search.
  int candidates = 0, evaluated = 0;
  bool early_stopped = false;
  int packing_checked = 0;   // winners verified by exact pool packing
  bool packing_verified = false;
};

}  // namespace flyx::plan
