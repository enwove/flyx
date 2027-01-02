// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/plan_objects.h"

#include "backends/cuda/runtime/paged/flat_key_set.h"
#include "backends/cuda/runtime/paged/plan_translate.h"

#include <algorithm>
#include <string>
#include <utility>

namespace flyx::cuda::paged {

namespace {

const char* name_of(const flyx_res_object& fo) { return fo.name ? fo.name : ""; }
uint64_t key_of(const flyx_res_object& fo) { return fo.key ? fo.key : fallback_object_key(fo); }

// What the plan states of an object by itself: its class, and where its bytes are to be.
void check_placement(const flyx_res_object& fo, const PlanInput& plan, uint32_t active_classes) {
  if (fo.kind < 0 || fo.kind > kMaxObjectClass) {
    refuse_plan<std::invalid_argument>("out-of-range ObjectClass ", fo.kind);
  }
  const auto kind = static_cast<ObjectClass>(fo.kind);
  // Of a decode plan's objects only dense layer weights may be streamed: the decode rounds copy them into the dense
  // decode ring ahead of their reads, between the segments of their graph (bind_weights.h decode_dense_*).  The head's
  // weights do not go through that ring.
  if (plan.decodes() && (active_classes & object_class_bit(kind)) != 0 && fo.keep == FLYX_RES_KEEP_STREAMED &&
      kind != ObjectClass::dense_weights) {
    refuse_plan<std::invalid_argument>("decode plan marks active object '", name_of(fo),
                                       "' as streamed; captured CUDA graphs hold fixed pointers, so decode objects "
                                       "must be resident, lent, or host_read");
  }
  if (!plan.loads() && fo.keep == FLYX_RES_KEEP_RESIDENT && fo.bytes > 0 && fo.resident == 0) {
    refuse_plan<std::invalid_argument>("object '", name_of(fo), "' declares keep=resident with resident=0");
  }
  if (fo.host_tier < FLYX_RES_HOST_UNSPECIFIED || fo.host_tier > FLYX_RES_HOST_PAGEABLE) {
    refuse_plan<std::invalid_argument>("out-of-range host_tier ", fo.host_tier);
  }
  const bool pageable = fo.host_tier == FLYX_RES_HOST_PAGEABLE;
  if (fo.keep == FLYX_RES_KEEP_HOST_READ && pageable && kind != ObjectClass::expert_group &&
      kind != ObjectClass::kv_exact) {
    refuse_plan<std::invalid_argument>("object '", name_of(fo),
                                       "' declares keep=host_read with host_tier=pageable (host_read requires pinned "
                                       "memory outside expert_group and kv_exact)");
  }
  if (fo.compute_target < FLYX_RES_COMPUTE_GPU || fo.compute_target > FLYX_RES_COMPUTE_CPU) {
    refuse_plan<std::invalid_argument>("out-of-range compute_target ", fo.compute_target);
  }
  if (fo.compute_target == FLYX_RES_COMPUTE_CPU && pageable) {
    refuse_plan<std::invalid_argument>("object '", name_of(fo),
                                       "' declares compute_target=cpu with host_tier=pageable (CPU compute requires "
                                       "pinned slab)");
  }
}

}  // namespace

void check_plan_objects(const PlanInput& plan, const ObjectTable& table, const SessionOfObject& sessions,
                        uint32_t active_classes) {
  FlatU64Set seen(plan.n_objects);
  for (uint32_t i = 0; i < plan.n_objects; ++i) {
    const flyx_res_object& fo = plan.objects[i];
    check_placement(fo, plan, active_classes);
    const uint64_t key = key_of(fo);
    const int tid = table.find_by_key(key);
    if (plan.session_id && is_kv_or_state_kind(static_cast<ObjectClass>(fo.kind))) {
      const auto owner = sessions.find(tid);
      if (tid < 0 || owner == sessions.end() || owner->second != plan.session_id) {
        throw std::invalid_argument("missing session binding for " + std::string(fo.name ? fo.name : "KV"));
      }
    }
    if (!seen.insert(key)) refuse_plan<std::invalid_argument>("duplicate object key in plan");
    if (tid < 0) continue;
    const ObjectRecord& rec = table.get(tid);
    const size_t need = size_t(std::max(fo.max_bytes, fo.bytes));
    if (need > rec.va_bytes) {
      refuse_plan<std::out_of_range>("object '", rec.name, "' need (", need, " B) exceeds reserved VA (", rec.va_bytes,
                                     " B)");
    }
  }
}

PlanObjectIds register_plan_objects(const PlanInput& plan, std::vector<int> table_ids,
                                    const std::unordered_set<int>& keeps_host_copy, ObjectTable* table) {
  PlanObjectIds ids;
  ids.table_ids = std::move(table_ids);
  if (ids.table_ids.empty()) ids.table_ids.assign(plan.n_objects, -1);
  ids.keep_by_tid.assign(table->size(), PlanObjectIds::kNotInPlan);
  for (uint32_t i = 0; i < plan.n_objects; ++i) {
    const flyx_res_object& fo = plan.objects[i];
    const uint64_t key = key_of(fo);
    const HostTier tier = fo.host_tier == FLYX_RES_HOST_PAGEABLE ? HostTier::pageable
                          : fo.host_tier == FLYX_RES_HOST_PINNED ? HostTier::pinned
                                                                 : HostTier::none;
    const bool release_host = fo.release_source_on_move != 0;
    int tid = table->find_by_key(key);
    if (tid < 0) {
      ObjectDesc d;
      d.name = name_of(fo);
      d.kind = static_cast<ObjectClass>(fo.kind);
      d.owner_kind = fo.owner_kind;
      d.owner_index = fo.owner_index;
      d.part = fo.part;
      d.expert_first = fo.expert_first;
      d.expert_count = fo.expert_count;
      d.key = key;
      d.slices = fo.slices;
      d.persistent = fo.persistent != 0;
      d.release_host_on_move = release_host;
      d.planned_host_tier = tier;
      d.compute_target = int8_t(fo.compute_target);
      d.logical_bytes = size_t(fo.bytes);
      d.va_bytes = size_t(std::max(fo.max_bytes, fo.bytes));
      tid = table->add_object(d);
    } else {
      table->set_logical_bytes(tid, size_t(fo.bytes));
      table->set_planned_host_tier(tid, tier);
      table->set_release_host_on_move(tid, release_host && keeps_host_copy.count(tid) == 0);
      table->set_compute_target(tid, int8_t(fo.compute_target));
    }
    if (size_t(tid) >= ids.keep_by_tid.size()) ids.keep_by_tid.resize(size_t(tid) + 1u, PlanObjectIds::kNotInPlan);
    ids.keep_by_tid[size_t(tid)] = fo.keep;
    const bool stated = fo.id >= 0 && uint32_t(fo.id) < ids.table_ids.size();
    ids.table_ids[stated ? size_t(fo.id) : size_t(i)] = tid;
  }
  return ids;
}

}  // namespace flyx::cuda::paged
