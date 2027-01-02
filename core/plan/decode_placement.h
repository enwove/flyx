// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode placement search: which movable weights a decode round keeps on the device.
//
// Decode's kernels read a weight that is not on the device in place, from pinned host memory over the link.  Holding
// it saves a round the time of those reads less that of the same bytes from device memory, so every weight has a
// saving per byte of room, and the densest get the room first:
//
//   - A weight that is no routed expert is held whole or not at all: (bytes read) x (1 / mapped rate - 1 / HBM rate).
//   - A layer's routed experts are held hottest per byte first.  With the first k held a visit takes
//       C(k) = max(touched held bytes / HBM rate, FLOPs / GEMM rate) + the touched cold experts' reads in place,
//     where the touched bytes are expectations at the round's rows and the reads take the mapped read's time or, where
//     it is faster, a gather's (a copy of the touched cold experts into device scratch).  The curve
//     G(k) = visits x (C(0) - C(k)) is cut into the segments of its upper concave hull, each taken at its slope.  A
//     drafter's own routed experts (an expert layer only its draft round reads: an MTP's) save that in the rounds
//     that draft alone, G(k) x their share.
//   - Where the user has the CPU compute a layer's cold experts, C(k) is the two processors' time side by side
//     (HardwareSpeeds::expected_split_ms).
//
// This is the greedy fill of a multiple-choice knapsack's LP relaxation.  Where the weights held whole leave room
// beside one that did not fit, the fill is tried again without each of them in turn.
//
// A kernel cannot read pageable host memory in place, so a weight left off the device takes pinned memory.  Where that
// has no room for all of them, the densest are held before anything else, until it holds the rest.  The experts left
// cold take what pinned memory the layout then finds them (decode_host_copies.cpp); where there is none for any
// (DecodeStep::staged_experts), a round copies those it routes to before it reads them.
//
// The room is a count of bytes, not a proof: the caller walks the answer over the exact manifest (resource_walk) and
// drops from its least valuable end what that walk refuses.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/pinned_cap.h"

namespace flyx::plan {

// A manifest's movable weights as a decode round reads them.  A weight several steps read (a looped layer's, a tied
// head's table) is one weight of as many visits.
struct PlacementIndex {
  struct Weight {
    int id = -1;  // its manifest object
    uint64_t bytes = 0;
    int visits = 0;  // the steps reading it
  };
  struct Expert {
    int id = -1;
    uint64_t bytes = 0;
    int count = 1;       // the model's experts it holds
    double heat = -1.0;  // the last round's DecodeStep::expert_share and expert_bonus (-1: no round yet)
    double bonus = 0.0;
    double share = 0.0;  // its part of the group's routes (sums to 1 over the group)
    double touch = 0.0;  // the chance one row routes to a given expert of it
  };
  // A layer's routed experts, hottest per byte first: (share + bonus) / bytes, then the lower id.
  struct Group {
    int layer = -1;
    int top_k = 1;
    int hidden = 0;
    double flops_per_route = 0.0;
    int visits = 0;
    bool drafter = false;  // only a drafter's round reads them (StepKind::drafter_round): DecodeStep::draft_share
    std::vector<Expert> experts;
    std::vector<uint64_t> packed;  // bytes of the first k in the pool's slots, k = 0 .. experts.size()
    double routes_per_row = 0.0;
  };
  // The rates a round reads (bytes a second) and computes at.
  struct Rates {
    double mapped = 0.0;          // a read in place
    double cold = 0.0;            // ... of an expert, or its way through a copy (DecodeStep::staged_experts)
    double hbm = 0.0;             // device memory
    double copy = 0.0;            // a gather's copy to the device
    double gather_ms = 0.0;       // what a gather costs a visit with any cold expert, and saves per expert it copies
    double gather_save_ms = 0.0;  // (either 0: unmeasured, never chosen)
    double gemm_flops_per_ms = 0.0;
    bool operator==(const Rates&) const = default;
  };
  // A part of the room's choice: a weight, or the experts [first, last) of a group once its first `first` are held.
  struct Segment {
    double density;  // ms saved a round per byte
    int item;        // a weight (>= 0) or ~group (< 0)
    int first, last;
  };
  // Each in the order the steps first read them (equal savings keep it), then the weights no step reads.
  std::vector<Weight> weights;
  std::vector<Group> groups;
  // Everything worth holding, densest first, and the round it was priced for: the solves of one round differ in the
  // room they leave, and a steady round's shares do not move.
  std::vector<Segment> segments;
  Rates priced_rates;
  int priced_rows = 0;  // 0: not priced since the groups last moved
  double priced_draft_share = 1.0;
  std::vector<double> priced_reads;  // per weight
};

// A layer's routed experts per row, FLOPs per route and the width of its rows (0: unknown).
struct LayerMoe {
  int top_k = 0;
  double flops_per_route = 0.0;
  int hidden = 0;
};
using LayerMoeFn = std::function<LayerMoe(int physical_layer)>;

// Indexes `m`'s weight objects with `movable[id]` set (one entry per manifest object).  A step reads the routed experts
// of one layer at most; those of a layer no step reads are left out (holding them saves nothing).
PlacementIndex index_placement(const interfaces::ResourceManifest& m, const std::vector<uint8_t>& movable,
                               const LayerMoeFn& moe_of_layer);

// Indexed manifests, one per (weights and reads of the manifest, movable set): a loaded model's is built once and
// serves every later solve whose manifest indexes alike (a new session, a later position).
class PlacementIndexCache {
 public:
  // `m` is held while it is the last manifest asked for, so its fingerprint is read once per manifest.
  PlacementIndex& get(const std::shared_ptr<const interfaces::ResourceManifest>& m,
                      const std::vector<uint8_t>& movable, const LayerMoeFn& moe_of_layer);

 private:
  struct Entry {
    uint64_t key = 0;
    std::unique_ptr<PlacementIndex> index;
  };
  static constexpr size_t kCap = 8;
  std::vector<Entry> entries_;
  std::shared_ptr<const interfaces::ResourceManifest> last_;
  uint64_t last_fingerprint_ = 0;
};

// One decode round to place weights for.  The spans hold one entry per manifest object.
struct DecodeStep {
  const HardwareSpeeds* speeds = nullptr;
  int rows = 1;                            // the round's rows (1 + its drafts)
  double draft_share = 1.0;                // the rounds that draft, of all (plan::WorkBatch::draft_share)
  bool cpu_experts = false;                // the CPU computes the cold experts of every layer it can
  bool staged_experts = false;             // no cold expert's host copy is pinned
  std::span<const double> expert_share;    // an expert object's part of its layer's routes (all 0: uniform)
  std::span<const double> expert_bonus;    // what holding it on is worth besides, in share units (order only)
  std::span<const double> read_bytes;      // the bytes the round reads of a weight that is no routed expert
  std::span<const uint8_t> needs_pinned;   // ... off the device, pinned memory alone serves it
  PinnedCap pinned_room;                   // the pinned memory there is for those
  uint64_t room_bytes = 0;                 // the device bytes the held weights may take
  uint64_t granule_bytes = 1;              // the pool is mapped in whole granules
};

struct DecodePlacement {
  std::vector<int> resident;  // manifest ids, densest first (a segment's experts hottest first)
  std::vector<double> density;  // what each saves the round per byte held (ms / byte)
};

// Orders `index`'s groups by the step's shares, then fills the room.
DecodePlacement place_decode_weights(PlacementIndex& index, const DecodeStep& step);

}  // namespace flyx::plan
