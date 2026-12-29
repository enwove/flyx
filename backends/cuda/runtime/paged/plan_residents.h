// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a plan keeps on the device for as long as it is bound, and what it reads from the host in place.
#pragma once

#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/plan_objects.h"
#include "backends/cuda/runtime/paged/plan_steps.h"

#include <cstddef>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace flyx::cuda::paged {

struct PlanInput;

struct PlanResidents {
  std::vector<StepPiece> pieces;   // every resident range, in the plan's order
  std::vector<StepPiece> fixed;    // those at their objects' own addresses
  std::vector<PagedRuntime::PoolSlot> slots;  // those in the pool, by offset
  std::unordered_set<int> decode_streamed;    // a decode plan's dense weights, copied into the dense ring
  std::vector<int> host_read;                 // active objects read from the host in place
};

// What place_weights says of the resident weights for the first pack to come.
struct LoadPlacement {
  std::unordered_set<int> session_resident;  // resident in every plan of the session
  std::unordered_set<int> first_pack;        // still to be laid out in the pool, each at its slot
  std::unordered_map<int, PagedRuntime::PoolSlot> first_pack_slots;
  std::unordered_set<int> dual_copy;         // keep a pinned host mirror
};

// The parts of sparse objects the plan keeps resident, by table id.
using ResidentSpans = std::unordered_map<int, std::vector<StepPiece>>;
ResidentSpans read_resident_spans(const PlanInput& plan, const PlanObjects& objects);

// `arena_end` is 0 where the plan writes no arena.  A plan that places weights at the load fills `load` and leaves the
// result empty; `packed` are the weights its first pack has placed already.
PlanResidents read_plan_residents(const PlanInput& plan, const PlanObjects& objects, const ResidentSpans& spans,
                                  size_t arena_begin, size_t arena_end, size_t table_size,
                                  const std::unordered_set<int>& packed, LoadPlacement* load);

// The device memory of fixed ranges: the whole granules of their objects they touch, each once.  A decode plan's
// objects that live in the sequence's own allocation take none.
size_t fixed_resident_bytes(const std::vector<StepPiece>& fixed, const PlanInput& plan, const PlanObjects& objects,
                            size_t granule);

}  // namespace flyx::cuda::paged
