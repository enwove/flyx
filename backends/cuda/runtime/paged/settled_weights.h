// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The weights of a model that all fit on the device, as a decode publish left them: every weight object resident in
// its shared-pool slot with its bytes there.  A pass plan that states this same placement moves, frees and rebinds none
// of them, so its publish takes the plan without its weights (PagedRuntime::apply_plan): their bindings, contents and
// host state stay as they are, whatever the plan does to the arena, the K/V and the state around them.
#pragma once

#include "backends/cuda/runtime/paged/object_table.h"
#include "flyx/backend_abi.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

struct PlanInput;

// A plan that leaves the weights where they are, without them.
struct StayingWeights {
  std::vector<flyx_res_object> objects;  // the plan's other objects, their ids the whole plan's
  std::vector<flyx_res_slot> slots;      // and the slots of those
  std::vector<int> manifest_to_table;    // by the whole plan's object ids: the weights' table ids, -1 for the others
  size_t pool_end = 0;                   // where the slots of the weights the plan names end
};

class SettledWeights {
 public:
  struct Weight {
    uint64_t key = 0;
    uint64_t bytes = 0;     // the plan's bytes, all valid in the slot
    uint64_t va_bytes = 0;  // the object's reserved address range
    uint64_t pool_offset = 0;
    int32_t tid = -1;
    int32_t kind = 0;
    int32_t compute_target = 0;
    uint8_t live_host_tier = kLiveHostNone;  // its host copy, as fill_live_host_tier codes it
    bool keeps_host_copy = false;            // whatever a plan states (PagedRuntime::is_dual_copy_host)
  };

  // `weights` in the decode plan's order, no two the same object; their slots do not overlap.
  void set(std::vector<Weight> weights);
  void clear() noexcept;
  size_t size() const noexcept { return weights_.size(); }

  // Whether `plan` keeps every weight it names resident in its slot, moves no piece of one, writes its arena over none,
  // and neither releases nor re-tiers a host copy (stated for a weight without one, a host tier asks for nothing).  A
  // decode plan names them all, a prefill may leave some out (a drafter's: they keep their slots).  Then `out` is the
  // plan without them.  Anything else, an invalid plan included, is the whole publish's to handle.
  bool match(const PlanInput& plan, const ObjectTable& table, StayingWeights* out) const;

  // The weight with `key`, nullptr for none.  *cursor (0 to begin with) walks along with the caller: plans list the
  // weights in one order, a prefill perhaps not all of them, so only after a gap is one looked up in the table.
  const Weight* find(uint64_t key, const ObjectTable& table, size_t* cursor) const;

 private:
  std::vector<Weight> weights_;
  std::vector<int32_t> index_of_tid_;                  // by table id: its place in weights_, -1 for another object
  std::vector<std::pair<uint64_t, uint64_t>> slots_;  // [begin, end), sorted
};

}  // namespace flyx::cuda::paged
