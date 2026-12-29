// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/plan_translate.h"

#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/paged/flat_key_set.h"
#include "backends/cuda/runtime/paged/host_write_backs.h"
#include "backends/cuda/runtime/paged/plan_objects.h"
#include "backends/cuda/runtime/paged/plan_refusal.h"
#include "backends/cuda/runtime/paged/plan_residents.h"
#include "backends/cuda/runtime/paged/plan_steps.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace flyx::cuda::paged {

namespace {

using PoolSlot = PagedRuntime::PoolSlot;

void check_arrays(const PlanInput& plan) {
  if (plan.pull_ahead < 0) refuse_plan<std::invalid_argument>("pull_ahead must be at least 1");
  if (plan.n_objects > 0 && !plan.objects) {
    refuse_plan<std::invalid_argument>("null objects array with n_objects > 0");
  }
  if (plan.n_steps > 0 && !plan.steps) refuse_plan<std::invalid_argument>("null steps array with n_steps > 0");
  if (plan.n_pull_before_first > 0 && !plan.pull_before_first) {
    refuse_plan<std::invalid_argument>("null pull_before_first array");
  }
  if (plan.n_stage_before_first > 0 && !plan.stage_before_first) {
    refuse_plan<std::invalid_argument>("null stage_before_first array");
  }
  if (plan.stage_ahead < 0) refuse_plan<std::invalid_argument>("stage_ahead must be at least 0");
  if (plan.n_pieces > 0 && !plan.pieces) refuse_plan<std::invalid_argument>("null pieces array");
  if (plan.n_resident > 0 && !plan.resident) {
    refuse_plan<std::invalid_argument>("null resident array with n_resident > 0");
  }
  if (plan.n_clobbers > 0 && !plan.clobbers) {
    refuse_plan<std::invalid_argument>("null clobbers array with n_clobbers > 0");
  }
}

// How many steps ahead the plan pulls; one that states none pulls one ahead.
int pull_ahead_of(const PlanInput& plan) {
  const int pull_ahead = plan.pull_ahead == 0 ? 1 : plan.pull_ahead;
  const int64_t most = std::max<int64_t>(1, int64_t(plan.n_steps));
  if (int64_t(pull_ahead) > most) {
    refuse_plan<std::invalid_argument>("pull_ahead ", pull_ahead, " is outside [1, ", most, "] for ", plan.n_steps,
                                       " steps (the executor ring holds pull_ahead + 1 event slots; a deeper "
                                       "lookahead has no step to serve)");
  }
  return pull_ahead;
}

void check_step_workspaces(const PlanInput& plan) {
  for (uint32_t i = 0; i < plan.n_steps; ++i) {
    if (plan.steps[i].workspace_bytes <= plan.max_workspace_bytes) continue;
    refuse_plan<std::out_of_range>("step ", i, " workspace (", plan.steps[i].workspace_bytes,
                                   " B) exceeds plan->max_workspace_bytes (", plan.max_workspace_bytes, " B)");
  }
}

// `slots` sorted by offset.
size_t end_of(const std::vector<PoolSlot>& slots) {
  return slots.empty() ? 0 : slots.back().offset + slots.back().bytes;
}

// Whether a slot of `sorted` (by offset, none overlapping another) other than `slot.tid`'s own overlaps `slot`.
bool overlaps_another(const std::vector<PoolSlot>& sorted, const PoolSlot& slot) {
  const size_t end = slot.offset + slot.bytes;
  auto it = std::upper_bound(sorted.begin(), sorted.end(), slot.offset,
                             [](size_t at, const PoolSlot& s) { return at < s.offset + s.bytes; });
  for (; it != sorted.end() && it->offset < end; ++it) {
    if (it->tid != slot.tid) return true;
  }
  return false;
}

}  // namespace

PlanInput layout_to_input(const flyx_res_layout& lay, uint32_t phase, const char* op) {
  if (lay.struct_size != sizeof(flyx_res_layout)) {
    throw std::invalid_argument(std::string("paged PagedRuntime::") + op + ": unexpected flyx_res_layout struct_size");
  }
  PlanInput in;
  in.phase = phase;
  in.session_id = lay.session_id;
  in.objects = lay.objects;
  in.n_objects = lay.n_objects;
  in.resident = lay.resident;
  in.n_resident = lay.n_resident;
  in.resident_spans = lay.resident_spans;
  in.n_resident_spans = lay.n_resident_spans;
  in.stream_arena_bytes = lay.device_pool_va_bytes;
  in.max_workspace_bytes = lay.max_workspace_bytes;
  in.peak_bytes = lay.held_peak_bytes;
  in.host_peak_bytes = lay.pinned_peak_bytes;
  in.host_pageable_peak_bytes = lay.pageable_peak_bytes;
  in.device_budget_bytes = lay.device_budget_bytes;
  in.out_vmm_cost = lay.out_vmm_cost;
  in.out_active_classes_mask = lay.out_active_classes_mask;
  in.out_object_host_tier = lay.out_object_host_tier;
  return in;
}

PlanInput pass_to_input(const flyx_res_pass_plan& p, uint32_t phase, const char* op) {
  if (p.struct_size != sizeof(flyx_res_pass_plan)) {
    throw std::invalid_argument(std::string("paged PagedRuntime::") + op +
                                ": unexpected flyx_res_pass_plan struct_size");
  }
  PlanInput in;
  in.phase = phase;
  in.rows = p.rows;
  in.pass_rows = p.pass_rows;
  in.sub_rows = p.sub_rows;
  in.order = p.order;
  in.pull_ahead = p.pull_ahead;
  in.stage_ahead = p.stage_ahead;
  in.session_id = p.session_id;
  in.objects = p.objects;
  in.n_objects = p.n_objects;
  in.steps = p.steps;
  in.n_steps = p.n_steps;
  in.pieces = p.pieces;
  in.n_pieces = p.n_pieces;
  in.pull_before_first = p.pull_before_first;
  in.n_pull_before_first = p.n_pull_before_first;
  in.stage_before_first = p.stage_before_first;
  in.n_stage_before_first = p.n_stage_before_first;
  in.resident = p.resident;
  in.n_resident = p.n_resident;
  in.clobbers = p.clobbers;
  in.n_clobbers = p.n_clobbers;
  in.resident_spans = p.resident_spans;
  in.n_resident_spans = p.n_resident_spans;
  in.stream_arena_bytes = p.stream_arena_bytes;
  in.stream_arena_offset = p.stream_arena_offset;
  in.carried_prefill_bytes = p.carried_prefill_bytes;
  in.max_workspace_bytes = p.max_workspace_bytes;
  in.peak_bytes = p.held_peak_bytes;
  in.host_peak_bytes = p.pinned_peak_bytes;
  in.host_pageable_peak_bytes = p.pageable_peak_bytes;
  in.stage_ring_bytes = p.stage_ring_bytes;
  in.device_budget_bytes = p.device_budget_bytes;
  in.out_vmm_cost = p.out_vmm_cost;
  in.out_active_classes_mask = p.out_active_classes_mask;
  in.out_object_host_tier = p.out_object_host_tier;
  return in;
}

// One translation: each stage reads what the ones before it settled.
class PlanTranslator {
 public:
  PlanTranslator(PagedRuntime& rt, const PlanInput& plan, size_t pool_ceiling, const StayingWeights* stay)
      : rt_(rt), plan_(plan), pool_ceiling_(pool_ceiling), stay_(stay), granule_(rt.dev_pool_.granule()) {}

  TranslatedPlan translate() {
    check_arrays(plan_);
    tp_.pull_ahead = pull_ahead_of(plan_);
    if (plan_.out_vmm_cost) *plan_.out_vmm_cost = rt_.vmm_cost_;
    if (plan_.out_active_classes_mask) *plan_.out_active_classes_mask = rt_.active_classes_mask_;
    tp_.simulate_pools = rt_.active_classes_mask_ != 0 && !plan_.loads();
    tp_.weights_stay = stay_ != nullptr;

    PlanObjectIds ids = register_objects();
    const PlanObjects objects(rt_.table_, rt_.session_of_, rt_.active_classes_mask_, plan_.session_id, ids);
    const PlanSteps steps = read_steps(objects);
    read_residents(objects);
    lay_out_pool();
    tp_.prev_arena_mapped = rt_.table_.stream_arena_mapped_bytes();
    tp_.arena_mapped_target = tp_.prev_arena_mapped;
    if (tp_.simulate_pools) {
      fit_device(objects, steps);
      size_host_memory(objects);
    }
    if (!plan_.loads() && !stay_) {  // weights that stay each keep their slot
      find_pool_contents(objects);
      find_survivors(objects);
    }
    read_clobbers(objects);
    if (tp_.simulate_pools) size_stage_ring();
    tp_.manifest_to_table = std::move(ids.table_ids);
    return std::move(tp_);
  }

 private:
  // Everything a refusal can find in the objects is checked before the first of them enters the table.
  PlanObjectIds register_objects() {
    check_plan_objects(plan_, rt_.table_, rt_.session_of_, rt_.active_classes_mask_);
    check_step_workspaces(plan_);
    if (rt_.workspace_id_ >= 0 && plan_.max_workspace_bytes > 0 && !plan_.loads()) {
      const size_t need = vmm::round_up(size_t(plan_.max_workspace_bytes), granule_);
      if (need > rt_.workspace_va_bytes_) {
        refuse_plan<std::out_of_range>("workspace need (", need, " B) exceeds load-time reserved VA (",
                                       rt_.workspace_va_bytes_, " B)");
      }
    }
    PlanObjectIds ids = register_plan_objects(plan_, stay_ ? stay_->manifest_to_table : std::vector<int>(),
                                              rt_.dual_copy_host_tids_, &rt_.table_);
    if (plan_.max_workspace_bytes > 0) rt_.ensure_workspace_va(size_t(plan_.max_workspace_bytes));
    return ids;
  }

  PlanSteps read_steps(const PlanObjects& objects) {
    const ArenaRange arena = plan_arena_range(plan_);
    tp_.arena_begin = arena.begin;
    tp_.carried_bytes = arena.carried_end - arena.begin;
    tp_.ws_active = (rt_.active_classes_mask_ & object_class_bit(ObjectClass::workspace)) != 0;
    PlanSteps steps = read_plan_steps(plan_, objects, arena, granule_, tp_.ws_active);
    tp_.saw_ws_in_arena = steps.workspace_in_arena;
    tp_.saw_ws_outside_arena = steps.workspace_outside_arena;
    // A decode plan's arena is its dense ring's two slots (decode_dense_ring.cpp): mapped with the pool, no piece in it.
    const bool dense_ring = plan_.decodes() && plan_.stream_arena_bytes > 0;
    tp_.arena_end = steps.uses_arena || tp_.carried_bytes > 0 || dense_ring ? arena.end : 0;

    tp_.lists = std::move(steps.lists);
    tp_.lists.workspace_object = rt_.workspace_id_;
    tp_.lists.stage_ring_bytes = plan_.stage_ring_bytes;
    tp_.lists.pull_ahead = tp_.pull_ahead;
    tp_.lists.stage_ahead = plan_.stage_ahead;
    tp_.lists.arena_begin = tp_.arena_begin;
    tp_.lists.carried_prefill_bytes = tp_.carried_bytes;
    return steps;
  }

  // What stays on the device, and what is read from the host in place.  Another session's objects are read as before.
  void read_residents(const PlanObjects& objects) {
    tp_.active_spans_by_tid = read_resident_spans(plan_, objects);
    for (int tid : rt_.host_read_tids_) {
      if (!objects.active(tid)) tp_.host_read_tids.insert(tid);
    }
    if (plan_.phase != 3u) {
      LoadPlacement load;
      PlanResidents residents = read_plan_residents(plan_, objects, tp_.active_spans_by_tid, tp_.arena_begin,
                                                    tp_.arena_end, rt_.table_.size(), rt_.first_pack_pool_tids_, &load);
      tp_.resident = std::move(residents.pieces);
      tp_.fixed_resident = std::move(residents.fixed);
      tp_.pool_slots = std::move(residents.slots);
      tp_.decode_streamed_tids = std::move(residents.decode_streamed);
      for (int tid : residents.host_read) {
        tp_.host_read_tids.insert(tid);
        if (is_kv_or_state_kind(objects[tid].kind)) tp_.host_read_kv_tids.push_back(tid);
      }
      if (plan_.phase == 2u) place_weights(std::move(load));
    }
    if (!plan_.loads()) rt_.adopt_first_pack_candidates();
  }

  void place_weights(LoadPlacement load) {
    rt_.shared_phase_pool_enabled_ = true;
    rt_.session_resident_tids_ = std::move(load.session_resident);
    rt_.first_pack_candidates_ = std::move(load.first_pack);
    rt_.first_pack_planned_slots_ = std::move(load.first_pack_slots);
    rt_.dual_copy_host_tids_ = std::move(load.dual_copy);
    rt_.load_arena_bytes_ = size_t(plan_.stream_arena_bytes);
  }

  // The decode layout after this plan, and how far each phase's part of the pool reaches.
  void lay_out_pool() {
    tp_.next_shared_pool_enabled = rt_.shared_phase_pool_enabled_ || !tp_.pool_slots.empty() || tp_.arena_end > 0 ||
                                   rt_.table_.stream_arena_mapped_bytes() > 0;
    tp_.next_decode_pool_end = rt_.decode_pool_end_bytes_;
    tp_.next_prefill_pool_end = rt_.prefill_pool_end_bytes_;
    tp_.next_prefill_pool_reach = rt_.prefill_pool_reach_bytes_;
    const size_t plan_end = std::max(tp_.arena_end, end_of(tp_.pool_slots));
    if (plan_.decodes() && !stay_) {  // weights that stay are the runtime's own layout
      tp_.decode_layout_changed = true;
      tp_.next_decode_layout.reserve(tp_.pool_slots.size());
      for (const PoolSlot& slot : tp_.pool_slots) tp_.next_decode_layout[slot.tid] = slot;
      tp_.next_decode_pool_end = plan_end;
    } else if (plan_.prefills()) {
      tp_.next_prefill_pool_end = std::max(plan_end, stay_ ? stay_->pool_end : size_t(0));
      tp_.next_prefill_pool_reach = std::max(tp_.next_prefill_pool_reach, tp_.next_prefill_pool_end);
      take_fixed_from_decode_layout();
    }
  }

  // What a prefill plan keeps at its own addresses leaves its slot of the decode layout.
  void take_fixed_from_decode_layout() {
    const auto& layout = rt_.decode_pool_layout_;
    const auto& fixed = tp_.fixed_resident;
    if (std::none_of(fixed.begin(), fixed.end(), [&](const StepPiece& p) { return layout.count(p.object) != 0; })) {
      return;  // the runtime keeps its own layout, some 10^4 entries, without a copy
    }
    tp_.decode_layout_changed = true;
    tp_.next_decode_layout = layout;
    for (const StepPiece& piece : fixed) tp_.next_decode_layout.erase(piece.object);
    tp_.next_decode_pool_end = 0;
    for (const auto& [_, slot] : tp_.next_decode_layout) {
      tp_.next_decode_pool_end = std::max(tp_.next_decode_pool_end, slot.offset + slot.bytes);
    }
  }

  struct PoolNeed {
    size_t least = 0;   // for this plan to run
    size_t wanted = 0;  // to spare the other phase mapping it again
  };

  PoolNeed pool_need() const {
    if (!tp_.next_shared_pool_enabled) return {};
    const size_t mapped = tp_.prev_arena_mapped;
    const size_t prefill = vmm::round_up(tp_.next_prefill_pool_end, granule_);
    const size_t decode = vmm::round_up(tp_.next_decode_pool_end, granule_);
    const size_t both = std::max(prefill, decode);
    // A prefill publish keeps what is mapped, unless it just shrank the decode layout.
    if (plan_.prefills()) return {prefill, tp_.decode_layout_changed ? both : std::max(mapped, both)};
    // A decode publish gives back the granules past its own end that only earlier decode layouts or the load mapped (a
    // compacted layout: the load's retry after the gather, a repack), and keeps those a prompt mapped, as far as the
    // farthest prefill reached and no farther than they are mapped. The farthest, not the last: a long prompt's passes
    // end on a narrower one, and the next long prompt would map the wide passes' arena again.
    return {decode, std::max(both, std::min(mapped, vmm::round_up(tp_.next_prefill_pool_reach, granule_)))};
  }

  void fit_device(const PlanObjects& objects, const PlanSteps& steps) {
    const PoolNeed pool = pool_need();
    size_t outside_pool = size_add(fixed_resident_bytes(tp_.fixed_resident, plan_, objects, granule_),
                                   steps.outside_workspace_bytes);
    // Ranges mapped step by step are in no list above, only in the peak the plan states.
    if (steps.maps_own_addresses && plan_.peak_bytes > pool.least) {
      outside_pool = std::max(outside_pool, size_t(plan_.peak_bytes) - pool.least);
    }
    const size_t limit = active_device_limit(pool_ceiling_, plan_.device_budget_bytes);
    tp_.device = {limit, pool.least, outside_pool};
    if (!tp_.device.fits()) {
      // A live ceiling can shrink between planning and publication. No old slot has been overwritten yet.
      const size_t peak = size_add(pool.least, outside_pool);
      throw OutOfDeviceMemory("out of memory: paged PagedRuntime::load_plan: simulated device peak (" +
                              std::to_string(peak) + " B at step " + std::to_string(steps.outside_workspace_step) +
                              ") exceeds device pool cap (" + std::to_string(limit) + " B) by " +
                              std::to_string(peak - limit) + " B");
    }
    tp_.arena_mapped_target = tp_.device.arena_target(pool.wanted, granule_);
    tp_.peak_dev_bytes = outside_pool + tp_.arena_mapped_target;
  }

  // The pinned memory of what is read in place and of what the steps write back.
  void size_host_memory(const PlanObjects& objects) {
    HostWriteBacks host(granule_);
    for (int tid : tp_.host_read_kv_tids) {
      const ObjectRecord& rec = objects[tid];
      if (rec.logical_bytes == 0 || rec.planned_host_tier == HostTier::pageable) continue;
      const auto keep = [&](size_t begin, size_t end) {
        host.keep(tid, begin, end);
        add_range(&tp_.pers_wb_ranges[tid], begin, end);
      };
      const auto spans = tp_.active_spans_by_tid.find(tid);
      if (spans == tp_.active_spans_by_tid.end()) {
        keep(0, rec.logical_bytes);
      } else {
        for (const StepPiece& piece : spans->second) keep(piece.offset, piece.offset + piece.bytes);
      }
    }
    host.mark_peak();
    for (const StepEntry& step : tp_.lists.steps) {
      for (const StepPiece& piece : step.write_back) {
        if (piece.bytes > 0 && objects.active(piece.object)) write_back(piece, objects[piece.object], &host);
      }
      host.mark_peak();
      for (const StepPiece& piece : step.release_host) host.release(piece.object);
    }
    tp_.sim_host_peak = host.peak();
    tp_.non_pers_host_peak = host.scratch_peak();
    tp_.pers_host_total = host.kept_bytes();
  }

  void write_back(const StepPiece& piece, const ObjectRecord& rec, HostWriteBacks* host) {
    const size_t end = piece.offset + piece.bytes;
    const HostTier tier = rec.planned_host_tier != HostTier::none ? rec.planned_host_tier : rec.host_tier;
    if (rec.persistent) {
      add_range(&tp_.pers_wb_ranges[piece.object], piece.offset, end);
      if (tier != HostTier::pageable) host->keep(piece.object, piece.offset, end);
    } else if (tier != HostTier::pageable) {
      size_t& reach = tp_.non_pers_max_wb[piece.object];
      reach = std::max(reach, end);
      host->write_scratch(piece.object, end);
    }
  }

  bool pool_bytes_valid() const {
    const uintptr_t base = uintptr_t(rt_.table_.stream_arena_ptr());
    return base != 0 && base == rt_.pool_valid_va_base_;
  }

  // A weight whose bytes are nowhere but in the pool.
  static bool only_in_pool(const ObjectRecord& rec) {
    return is_weight_object_class(rec.kind) && !rec.has_host_copy() && !rec.has_host_backing();
  }

  // What the pool holds before the publish: the objects bound to a slot, and the weights left in it by an earlier plan
  // that have no other copy.
  void find_pool_contents(const PlanObjects& objects) {
    for (size_t i = 0; i < rt_.table_.size(); ++i) {
      const ObjectRecord& rec = objects[int(i)];
      if (!rec.is_pool_resident()) continue;
      const PoolSlot slot{int(i), rec.resident_pool_offset, rec.resident_pool_bytes};
      tp_.prev_pool_bindings.push_back(slot);
      tp_.prev_pool_by_tid[int(i)] = slot;
    }
    if (!pool_bytes_valid()) return;
    for (const auto& [tid, slot] : rt_.pool_valid_contents_) {
      if (tp_.prev_pool_by_tid.count(tid) != 0 || !objects.active(tid) || !only_in_pool(objects[tid])) continue;
      if (slot.bytes == 0 || slot.offset + slot.bytes > tp_.prev_arena_mapped) continue;
      tp_.prev_high_zone_single_copy[tid] = slot;
      tp_.prev_pool_by_tid[tid] = slot;
    }
  }

  // The weights with no other copy that a prefill plan streams and yet leaves whole where they are: outside its arena,
  // in the part of the pool that stays mapped, under no slot of this plan or of the decode layout.  They need no
  // staging.
  void find_survivors(const PlanObjects& objects) {
    if (!plan_.prefills() || tp_.arena_end == 0 || !pool_bytes_valid()) return;
    const size_t mapped_end = std::min(tp_.prev_arena_mapped, tp_.arena_mapped_target);
    TidFlags resident(rt_.table_.size());
    for (const StepPiece& piece : tp_.resident) resident.insert(piece.object);
    const auto& layout = tp_.decode_layout_changed ? tp_.next_decode_layout : rt_.decode_pool_layout_;
    std::vector<PoolSlot> decode_slots;
    decode_slots.reserve(layout.size());
    for (const auto& [_, slot] : layout) decode_slots.push_back(slot);
    std::sort(decode_slots.begin(), decode_slots.end(),
              [](const PoolSlot& a, const PoolSlot& b) { return a.offset < b.offset; });

    for (const auto& [tid, slot] : tp_.prev_pool_by_tid) {
      if (!objects.active(tid) || resident.contains(tid) || tp_.host_read_tids.count(tid) != 0) continue;
      const ObjectRecord& rec = objects[tid];
      if (!only_in_pool(rec)) continue;
      const size_t need = rec.logical_bytes > 0 ? rec.logical_bytes : slot.bytes;
      const size_t end = slot.offset + slot.bytes;
      if (need == 0 || slot.bytes < need || end > mapped_end) continue;
      if (slot.offset < tp_.arena_end && tp_.arena_begin < end) continue;
      const auto valid = rt_.pool_valid_contents_.find(tid);
      if (valid == rt_.pool_valid_contents_.end() || valid->second.offset != slot.offset ||
          valid->second.bytes < need) {
        continue;
      }
      if (overlaps_another(tp_.pool_slots, slot) || overlaps_another(decode_slots, slot)) continue;
      tp_.high_zone_surviving[tid] = slot;
      ++tp_.high_zone_surviving_count;
      tp_.high_zone_surviving_bytes += slot.bytes;
    }
    if (tp_.high_zone_surviving.empty()) return;
    const auto survives = [&](const StepPiece& p) { return tp_.high_zone_surviving.count(p.object) != 0; };
    std::erase_if(tp_.lists.stage_before_first, survives);
    for (StepEntry& step : tp_.lists.steps) std::erase_if(step.stage, survives);
  }

  // The objects whose decode slots a prefill plan overwrites.
  void read_clobbers(const PlanObjects& objects) {
    if (!plan_.prefills()) return;
    tp_.clobbered_tids.reserve(plan_.n_clobbers);
    for (uint32_t i = 0; i < plan_.n_clobbers; ++i) {
      const int tid = objects.tid(plan_.clobbers[i], "clobber");
      if (objects.active(tid)) tp_.clobbered_tids.insert(tid);
    }
  }

  // The ring keeps the capacity the plan's walk was charged for, also where fewer pieces are staged now: some may be
  // another session's, or survive in the pool.  Only a pass that stages nothing has none.
  void size_stage_ring() {
    const size_t largest = tp_.lists.largest_stage();
    if (largest == 0) tp_.lists.stage_ring_bytes = 0;
    if (largest > tp_.lists.stage_ring_bytes) throw std::invalid_argument("paged: invalid staging ring capacity");
    tp_.sim_stage_ring_bytes = tp_.lists.stage_ring_bytes;
  }

  PagedRuntime& rt_;
  const PlanInput& plan_;
  const size_t pool_ceiling_;
  const StayingWeights* const stay_;
  const size_t granule_;
  TranslatedPlan tp_;
};

TranslatedPlan translate_plan(PagedRuntime& rt, const PlanInput& plan, size_t phase0_pool_ceiling,
                              const StayingWeights* stay) {
  return PlanTranslator(rt, plan, phase0_pool_ceiling, stay).translate();
}

}  // namespace flyx::cuda::paged
