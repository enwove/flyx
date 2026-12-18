// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The tree formula: the time and space of one step of a model tree under one residency decision and one shape, in
// O(logical visits) (max, +) arithmetic.  No search: the planner (core/plan/planner/) chooses the decision and the
// shape; this file only prices them.
//
// The tree (IndexedTree) has four node kinds:
//   Leaf      one op's weights and work (embedding, attention, a recurrent mixer, a dense MLP, the head, an encoder op)
//   MoEGroup  a layer's routed experts, each its own object, in an order fixed by whoever built the tree (hottest per
//             byte first), with prefix sums so that "the first k resident" prices in O(1) for any k
//   Loop      a body visited R times: its weights are one physical copy (Space counts them once) and R logical visits
//             (Time pulls and computes them R times, and each visit has its own K/V)
//   Sequence  children in order
// One pass visits the units (leaves and groups) in order, loops unfolded.  A step of `rows` rows runs ceil(rows / p)
// passes of at most p rows, each visit's work cut into slices of at most s rows.
//
// The time of a pass is three clocks over its visits t (all passes in order), stage S, transfer X and GPU G:
//   S_t = max(S_{t-1}, X_{t-K_ring}, G_{t-d-a-1}) + disk_t + stage_t      (the staging ring holds K_ring = a + 1 visits)
//   X_t = max(X_{t-1}, S_t, G_{t-d-1}) + pull_t                           (d visits of prefetch)
//   G_t = max(G_{t-1}, X_t, offer_t) + c_t                                (offer_t: a copy in flight before the plan)
// with rates from max-min water-filling over the links active together (bandwidth.h), background copies included.
// Before the first visit the decision's moves run (move_in_ms): weights it makes resident come in, weights it drops
// leave (0 bytes when another clean replica exists: an unmap; a single copy is written back first).
//
// When the step is wider than the steady width the session returns to (0 < next_expected_rows < rows), the weights the
// steady layout keeps and this step does not are restored at the end of the last pass, in the H2D link's idle time,
// strictly after each is released (its last visit):
//   q_0 = 0,  q_{t+1} = max(0, q_t - a_t v_H2D) + r_t,  T_return = q_T / v_H2D
// a_t the H2D idle time during visit t, r_t the bytes visit t releases.  Nothing borrows idle time before its release.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "core/plan/formula/compute.h"
#include "core/plan/formula/space.h"
#include "core/plan/formula/topology.h"
#include "core/plan/types.h"

namespace flyx::plan::formula {

// The touch tables' rows grid: every integer rows 1 .. kTouchExactRows (a decode or speculative round is priced
// exactly), then 2^5 .. 2^16, interpolated linearly in log2(rows) between those.
inline constexpr int kTouchExactRows = 16;
inline constexpr int kTouchGrid = kTouchExactRows + 12;
inline double touch_grid_rows(int i) { return i < kTouchExactRows ? double(i + 1) : double(1u << (i - 11)); }

// fixed + per_row * s + per_row_ctx * s * min(u, ctx_window)  (ctx_window <= 0: no clamp)
struct LinearCost {
  double fixed = 0.0;
  double per_row = 0.0;
  double per_row_ctx = 0.0;
  double ctx_window = 0.0;
  double at(double rows, double ctx) const {
    const double u = ctx_window > 0.0 && ctx > ctx_window ? ctx_window : ctx;
    return fixed + per_row * rows + per_row_ctx * rows * u;
  }
};

enum class TreeNodeKind : uint8_t { kLeaf = 0, kMoeGroup, kLoop, kSequence };

struct TreeLeaf {
  int obj = -1;               // its weights' object (-1: none)
  uint64_t weight_bytes = 0;
  OpKind op = OpKind::kDense;
  DtypeBucket dtype = DtypeBucket::kWide;
  int physical_id = -1;
  LinearCost flops;               // F(s, u)
  LinearCost scratch;             // device scratch bytes at slice s
  double port_bytes_per_row = 0;  // its outputs, live for the pass
  double act_bytes_per_row = 0;   // activation bytes read and written per row (local memory traffic)
  double kv_bytes_per_tok = 0;    // per logical visit: K/V written and read per position
  // Its weights' reads per visit: read_multiplier times (a head a speculative round reads once a draft step, a drafter
  // a round without speculation never reads: 0), read_fraction of them each time (an embedding table's gathered rows).
  double read_multiplier = 1.0;
  double read_fraction = 1.0;
  double read_bytes() const { return double(weight_bytes) * read_fraction * read_multiplier; }
  double pull_bytes() const { return read_multiplier > 0.0 ? double(weight_bytes) * std::min(read_fraction, 1.0) : 0.0; }
};

struct ExpertEntry {
  int obj = -1;
  uint64_t bytes = 0;
  double share = 0.0;      // its share of the group's routing (sums to 1 over a group)
  int expert_count = 1;    // the model's experts it holds (each read only when routed to)
  double p_row = 0.0;      // expected routes per row to it: top_k * share (sums to top_k over a group)
  double sort_bonus = 0.0;  // added to its heat per byte when ordering (a caller's retention preference), never priced
  // The chance one route picks a given expert of it.  A row's top_k routes are independent draws, so an expert is
  // touched by `rows` rows with 1 - (1 - p_single)^(rows * top_k): exact, strictly monotone, never saturating.
  double p_single() const {
    const double p = share / double(expert_count > 0 ? expert_count : 1);
    return p < 0.0 ? 0.0 : (p > 0.999999 ? 0.999999 : p);
  }
};

struct MoeGroup {
  int physical_id = -1;
  DtypeBucket dtype = DtypeBucket::kWide;
  int top_k = 0;
  double flops_per_pair = 0;      // per routed (row, expert)
  double act_bytes_per_row = 0;
  double port_bytes_per_row = 0;
  LinearCost scratch;
  int first = 0, count = 0;       // its experts: IndexedTree::experts[first, first + count), in residency order
  std::vector<uint64_t> prefix_bytes;   // count + 1
  std::vector<uint64_t> prefix_packed;  // count + 1: the same objects packed at 256-byte slots (the device pool's)
  std::vector<double> prefix_p;         // count + 1: expected routed experts per row among the first k
  // count: the chance one row touches a given expert of entry j, t_j(1) = 1 - (1 - p_j)^top_k, as p_j times the
  // geometric sum of (1 - p_j)^i over i < top_k (no transcendental, no 1 - q cancellation).
  std::vector<double> touch_one_row;
  std::vector<int> entry_experts;  // count: the model's experts entry j holds (G_j >= 1)

  // The touch tables at one rows value, read in O(1) per k: column(s) of kTouchGrid x (count + 1) suffix sums
  //   sum_{j >= k} b_j t_j(r),  sum_{j >= k} G_j t_j(r),  prod_{j >= k} (1 - t_j(r))^G_j,  t_j(r) = 1 - (1 - t_j(1))^r
  // filled on first use only (a decode round reads one column, a wide step a few), each in O(count) from
  // touch_one_row: t_{r+1} = t_r + (1 - t_r) t_1 to kTouchExactRows rows, then t (2 - t) a doubling.  Between grid
  // rows the bytes and experts interpolate linearly in log2(rows); the all-resident cliff is exact at any rows.
  struct TouchView {
    const MoeGroup* group = nullptr;  // nullptr: nothing is touched (no rows, or no experts)
    const double* b0 = nullptr;
    const double* b1 = nullptr;
    const double* c0 = nullptr;
    const double* c1 = nullptr;
    const double* h0 = nullptr;  // the cliff column, when the rows lie on the grid
    double w = 0.0;              // the weight of column 1
    double scale = 1.0;          // below one row: the one-row column times the row's share
    double rows = 0.0;
    double bytes(int k) const {
      if (!group || k >= group->count) return 0.0;
      const size_t i = size_t(k < 0 ? 0 : k);
      return scale * (w > 0.0 ? b0[i] + w * (b1[i] - b0[i]) : b0[i]);
    }
    double experts(int k) const {
      if (!group || k >= group->count) return 0.0;
      const size_t i = size_t(k < 0 ? 0 : k);
      return scale * (w > 0.0 ? c0[i] + w * (c1[i] - c0[i]) : c0[i]);
    }
    double all_hit(int k) const;
  };
  TouchView touch(double rows) const;

  uint64_t bytes() const { return prefix_bytes.empty() ? 0 : prefix_bytes.back(); }
  uint64_t suffix_bytes(int k) const { return bytes() - prefix_bytes[size_t(k)]; }
  // Expected bytes of experts j >= k touched by at least one of `rows` rows (continuous in rows, exact at integer
  // rows up to kTouchExactRows and at the grid's powers of two).
  double touched_suffix_bytes(int k, double rows) const { return touch(rows).bytes(k); }
  // Expected distinct experts j >= k touched (each gathered or launched once).
  double touched_suffix_experts(int k, double rows) const { return touch(rows).experts(k); }
  // The chance `rows` rows touch none of the experts j >= k: the all-resident cliff (1 at k == count), exact at any
  // rows (a grid column's product; elsewhere exp(rows * top_k sum_{j >= k} G_j log(1 - p_j))).
  double p_all_hit(int k, double rows) const;
  // Drops the filled columns (IndexedTree::finalize_group: the order or the shares moved); their buffers are kept.
  void reset_touch() const;

 private:
  // Per grid row: its three columns (3 x (count + 1)), valid while its bit is set in columns_ready_.  A planner works
  // on one index at a time (its owner's caches are not shared between threads either).
  mutable std::vector<double> columns_[kTouchGrid];
  mutable uint32_t columns_ready_ = 0;
  // count + 1: top_k sum_{j >= k} G_j log(1 - p_j), filled on the first off-grid cliff read.
  mutable std::vector<double> suffix_log_miss_;
  mutable bool suffix_log_miss_ready_ = false;
  const double* column(int i) const;
};
static_assert(kTouchGrid <= 32, "columns_ready_ holds one bit a grid row");

struct TreeNode {
  TreeNodeKind kind = TreeNodeKind::kSequence;
  int ref = -1;  // leaf or group index
  int first_child = 0, child_count = 0;  // into IndexedTree::child_ids
  int repeat = 1;  // loops
};

// One visit of a pass, loops unfolded.
struct TreeUnit {
  TreeNodeKind kind = TreeNodeKind::kLeaf;  // kLeaf or kMoeGroup
  int ref = -1;
  bool last_visit = false;  // the ref's last visit in the pass (its restore is released here)
};

struct IndexedTree {
  std::vector<TreeNode> nodes;
  std::vector<int> child_ids;
  int root = -1;
  std::vector<TreeLeaf> leaves;
  std::vector<MoeGroup> groups;
  std::vector<ExpertEntry> experts;
  std::vector<uint64_t> object_bytes;
  std::vector<uint8_t> object_clean_backed;  // its host copy is a clean file mapping (billed 0 private RAM)
  std::vector<TreeUnit> units;               // one pass
  std::vector<int> leaf_visits, group_visits;  // visits per pass

  int object_count() const { return int(object_bytes.size()); }
  // Recomputes `units` and the visit counts from the nodes (loops unfolded).
  void unfold();
  // Recomputes a group's prefix and touch tables from its experts' current order.
  void finalize_group(int g);
};

// The host nodes of a topology (the first of each kind; kMaxNodes when there is none).
struct HostNodes {
  NodeId pinned = NodeId(kMaxNodes), pageable = NodeId(kMaxNodes), disk = NodeId(kMaxNodes);
};
HostNodes host_nodes(const HardwareTopology& topo);

// How a copy from `src` reaches `dst`: the direct link, else through host pinned memory (two links: a device of
// another vendor has no link to this one).  hops = 0: no route.
struct CopyRoute {
  int hops = 0;
  LinkId links[2] = {kNoLink, kNoLink};
};
CopyRoute route_copy(const HardwareTopology& topo, NodeId src, NodeId dst);

// What the live copy sets mean for one target device, as prefix tables over each group's order (O(objects) to build,
// O(1) to read).  Sources: on the device; pinned; another device (through host pinned: its D2H first); pageable
// (staged); disk only (read, then staged).
struct GroupLive {
  std::vector<uint64_t> on_dev_prefix;  // sum_{j<k} b_j [on the device]
  std::vector<uint64_t> stage_prefix;   // sum_{j<k} b_j [off the device, no pinned copy, a pageable or disk copy]
  std::vector<uint64_t> disk_prefix;    // sum_{j<k} b_j [off the device, disk only]
  std::vector<uint64_t> peer_prefix;    // sum_{j<k} b_j [off the device, only on another device]
  std::vector<uint64_t> pinned_prefix;  // sum_{j<k} b_j [a pinned copy]
  std::vector<uint64_t> d2h_suffix;     // sum_{j>=k} b_j [on the device, its only copy]
  std::vector<int> drop_suffix;         // count_{j>=k} [on the device, mirrored elsewhere]
  std::vector<uint64_t> drop_bytes_suffix;  // sum_{j>=k} b_j [on the device, mirrored elsewhere]
  std::vector<uint64_t> unpinned_suffix;  // sum_{j>=k} b_j [streamed through staging: no pinned copy after moves]
  std::vector<uint64_t> diskonly_suffix;  // sum_{j>=k} b_j [streamed from disk]
  std::vector<uint64_t> peer_suffix;      // sum_{j>=k} b_j [only on another device: written back through host first]
  std::vector<int> next_off_dev;        // the first j >= k not on the device (count when none)
};

struct LiveTables {
  NodeId device = 0;
  HostNodes host;
  std::vector<GroupLive> groups;
  std::vector<uint8_t> leaf_source;   // per leaf: 0 on device, 1 pinned, 2 pageable, 3 disk only, 4 another device
  std::vector<uint8_t> leaf_mirrored;  // per leaf on the device: another clean replica exists
  std::vector<uint8_t> leaf_pinned;    // per leaf: a pinned copy exists
  std::vector<double> leaf_offer_ready;  // per leaf: a copy to this device in flight (NaN: none)
  uint64_t pinned_weight_bytes = 0;     // objects with a pinned copy
  uint64_t private_pageable_bytes = 0;  // objects with a pageable copy that is not a clean file mapping
  uint64_t clean_backed_bytes = 0;      // objects with a pageable copy that is
};

LiveTables build_live_tables(const IndexedTree& tree, const HardwareTopology& topo, const std::vector<CopySet>& copy_sets,
                             NodeId device, const std::vector<PrefetchOfferSummary>& offers);
// The same tables written over `out` (its buffers reused: a planner rebuilding them every step allocates nothing).
void build_live_tables(LiveTables& out, const IndexedTree& tree, const HardwareTopology& topo,
                       const std::vector<CopySet>& copy_sets, NodeId device,
                       const std::vector<PrefetchOfferSummary>& offers);

// Where a leaf's weights are read from: resident on the device, streamed through the arena (copied in before its
// visit), or read in place from host pinned memory by its kernels (no copy, no arena: over the in-place link).
enum class LeafPlace : uint8_t { kResident = 0, kStreamed, kHostRead };

// What a group's cold experts (j >= k) do: streamed through the arena (pulled whole, then read at HBM), read in place
// from host pinned memory (only the routed experts' bytes, over the in-place link, no arena), or computed on the CPU.
// One continuous formula prices all three at any rows: at a few rows the in-place read wins (tiny touched bytes and
// no arena, so more residents); at thousands every expert is touched and the overlapped DMA wins.
enum class ColdMode : uint8_t { kStreamed = 0, kHostRead, kHostCompute };

struct ResidencyDecision {
  int device = -1;  // the HardwareProbe device computing (a GPU)
  int cpu = -1;     // the CPU device cold experts may run on (-1: none)
  std::vector<uint8_t> leaf_place;  // LeafPlace per leaf
  std::vector<int> group_k;         // resident prefix per group
  std::vector<uint8_t> group_cold;  // ColdMode per group
};

struct TreeShape {
  int pass_rows = 1;
  int slice_rows = 1;
  int prefetch_depth = 1;  // d
  int stage_ahead = 0;     // a
};

// Per visit of the whole step (passes x units), when a trace is asked for.
struct TreeTraceUnit {
  int pass = 0, unit = 0;
  uint64_t disk_bytes = 0, stage_bytes = 0, pull_bytes = 0;
  double stage_start = 0, stage_end = 0, pull_start = 0, pull_end = 0, gpu_start = 0, gpu_end = 0;
  double host_ms = 0;  // the CPU's share (cold experts), inside [gpu_start, gpu_end]
  uint64_t restore_bytes = 0;  // released after it
};

struct TreeTrace {
  std::vector<TreeTraceUnit> units;
  uint64_t move_h2d_bytes = 0, move_stage_bytes = 0, move_disk_bytes = 0, move_peer_bytes = 0;
  uint64_t writeback_bytes = 0;
  int drops = 0;
};

struct TreeEval {
  bool feasible = false;
  bool finishes = true;
  double total_ms = 0.0;           // move_in + the passes + exposed_return
  double move_in_ms = 0.0;
  double compute_ms = 0.0;         // sum of c_t
  double exposed_stall_ms = 0.0;   // GPU idle before visits
  double exposed_return_ms = 0.0;  // T_return
  double lower_bound_ms = 0.0;     // move_in + max(compute, each link's bytes at its uncontended rate) <= total_ms
  FourTierResult space;
  std::vector<double> per_visit_stall;  // per unit of a pass, summed over passes
  int passes = 0;
  uint64_t resident_bytes = 0, fixed_bytes = 0, arena_bytes = 0, staging_ring_bytes = 0;
  uint64_t pull_bytes = 0, restore_bytes = 0, move_in_bytes = 0, writeback_bytes = 0;
  // Host copies the pinned budget sends to pageable memory: resident weights' mirrors first (never read during the
  // step), then cold weights (staged through the ring each time a visit reads them).
  uint64_t spill_bytes = 0, spill_cold_bytes = 0;
  DeviceSpaceDemand device_demand;
  HostSpaceDemand host_demand;
  // Stopped once its GPU clock passed the caller's cutoff (evaluate_tree's gpu_cutoff_ms): not priced, not feasible.
  bool cut = false;
};

// The rows a step's space is sized for: the pass, or the steady width when it is wider (the layout keeps it).
int capacity_rows(const TreeShape& shape, const RequestShape& req);

// Prices `decision` at `shape` for `req`.  return_target: the steady layout to return to (nullptr: none).
// gpu_cutoff_ms: a search's bar; the GPU clock only grows and the step's time is at least where it ends, so once it
// passes the bar the rest is not priced (TreeEval::cut).
TreeEval evaluate_tree(const IndexedTree& tree, const LiveTables& live, const TreeShape& shape,
                       const ResidencyDecision& decision, const HardwareProbe& hw, const RealProbe& real,
                       const Formula& formula, const RequestShape& req, const ResidencyDecision* return_target = nullptr,
                       TreeTrace* trace = nullptr, double gpu_cutoff_ms = std::numeric_limits<double>::infinity());

// What one visit copies for `rows` rows of a pass: its streamed weights (pull), the share of them staged from pageable
// memory (stage) and read from disk first (disk).  A cold expert group on the CPU pulls nothing.
struct VisitBytes {
  double pull = 0, stage = 0, disk = 0;
  double mapped = 0;          // read in place over the in-place link (inside the visit's kernels)
  double mapped_objects = 0;  // expected distinct cold experts it reads in place (a gather's per-object saving)
  double cold_any = 0;        // the chance it reads any cold expert at all (1 - the all-resident cliff)
};
VisitBytes visit_bytes(const IndexedTree& tree, const LiveTables& live, const ResidencyDecision& decision, bool has_cpu,
                       const TreeUnit& unit, double rows);

// The decision's space terms without its time: resident weights, fixed bytes (K/V for the session's capacity, two live
// ports and the widest slice's scratch), the stream arena ((d + 1) visits' largest pull: 0 when nothing streams, as
// under in-place reads) and the staging ring ((a + 1) slots).
struct TreeSpaceTerms {
  uint64_t resident_bytes = 0, fixed_bytes = 0, arena_bytes = 0, staging_ring_bytes = 0;
};
TreeSpaceTerms tree_space_terms(const IndexedTree& tree, const LiveTables& live, const TreeShape& shape,
                                const ResidencyDecision& decision, bool has_cpu, const Formula& formula,
                                const RequestShape& req);

// The bytes `decision` keeps resident on its device (each physical object once).
uint64_t resident_bytes(const IndexedTree& tree, const ResidencyDecision& decision);

}  // namespace flyx::plan::formula
