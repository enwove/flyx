// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The objects a plan names, in the runtime's table: what a plan may ask of them, their registration, and what the rest
// of the translation asks about them.
#pragma once

#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/plan_refusal.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace flyx::cuda::paged {

struct PlanInput;

// The session each private object belongs to, by table id.
using SessionOfObject = std::unordered_map<int, uint64_t>;

// Refuses a plan with an object that states something the runtime cannot do.  Changes nothing.
void check_plan_objects(const PlanInput& plan, const ObjectTable& table, const SessionOfObject& sessions,
                        uint32_t active_classes);

// What a plan's objects are called in the table.
struct PlanObjectIds {
  static constexpr int32_t kNotInPlan = std::numeric_limits<int32_t>::min();
  std::vector<int> table_ids;       // by the plan's object id, -1 for none
  std::vector<int32_t> keep_by_tid;  // flyx_res_keep, by table id
};

// Adds the plan's new objects to the table and records on the known ones what the plan states of them; they keep their
// addresses.  `table_ids` holds the ids known already (weights that stay), or is empty.  The objects of
// `keeps_host_copy` never release theirs on a move.
PlanObjectIds register_plan_objects(const PlanInput& plan, std::vector<int> table_ids,
                                    const std::unordered_set<int>& keeps_host_copy, ObjectTable* table);

class PlanObjects {
 public:
  PlanObjects(const ObjectTable& table, const SessionOfObject& sessions, uint32_t active_classes, uint64_t session,
              const PlanObjectIds& ids)
      : table_(table),
        sessions_(sessions),
        active_classes_(active_classes),
        session_(session),
        ids_(ids),
        active_(table.size(), int8_t(-1)) {}

  const ObjectRecord& operator[](int tid) const { return table_.get(tid); }

  // The table id of the plan's object `object`; `who` is the entry that names it, for the refusal where there is none.
  int tid(int32_t object, const char* who) const {
    if (!has(object)) refuse_plan<std::out_of_range>(who, " references invalid object id ", object);
    return ids_.table_ids[size_t(object)];
  }

  bool in_range(int32_t object) const { return object >= 0 && size_t(object) < ids_.table_ids.size(); }
  bool has(int32_t object) const { return in_range(object) && ids_.table_ids[size_t(object)] >= 0; }

  bool streamed(int tid) const {
    return size_t(tid) < ids_.keep_by_tid.size() && ids_.keep_by_tid[size_t(tid)] == FLYX_RES_KEEP_STREAMED;
  }

  // Whether an object belongs to the plan's session and to the classes the runtime places.  A translation changes
  // neither, so each object's answer is worked out once: pieces ask some 10^5 times.
  bool active(int tid) const {
    if (tid < 0) return false;
    if (size_t(tid) >= active_.size()) return works_out_active(tid);
    int8_t& known = active_[size_t(tid)];
    if (known < 0) known = works_out_active(tid) ? int8_t(1) : int8_t(0);
    return known != 0;
  }

 private:
  bool works_out_active(int tid) const {
    const auto owner = sessions_.find(tid);
    if (owner != sessions_.end() && owner->second != session_) return false;
    return (active_classes_ & object_class_bit(table_.get(tid).kind)) != 0;
  }

  const ObjectTable& table_;
  const SessionOfObject& sessions_;
  const uint32_t active_classes_;
  const uint64_t session_;
  const PlanObjectIds& ids_;
  mutable std::vector<int8_t> active_;  // by table id: 1 or 0, -1 not asked yet
};

}  // namespace flyx::cuda::paged
