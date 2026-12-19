// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/plan_translate.h"

#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/paged/flat_key_set.h"
#include "backends/cuda/runtime/paged/span_overlap.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {

namespace {

void strip_stage_pieces_for(StepLists& lists, const std::unordered_map<int, PagedRuntime::PoolSlot>& skip) {
  if (skip.empty()) return;
  auto prune = [&](std::vector<StepPiece>& pieces) {
    pieces.erase(std::remove_if(pieces.begin(), pieces.end(),
                                [&](const StepPiece& p) { return skip.count(p.object) != 0; }),
                 pieces.end());
  };
  prune(lists.stage_before_first);
  for (auto& st : lists.steps) prune(st.stage);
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

TranslatedPlan translate_plan(PagedRuntime& rt, const PlanInput& plan, size_t phase0_pool_ceiling) {
  using PoolSlot = PagedRuntime::PoolSlot;
  TranslatedPlan tp;
  int pull_ahead = plan.pull_ahead;
  if (pull_ahead == 0) pull_ahead = 1;
  if (pull_ahead < 1) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: pull_ahead must be at least 1");
  }
  if (plan.n_objects > 0 && !plan.objects) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: null objects array with n_objects > 0");
  }
  if (plan.n_steps > 0 && !plan.steps) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: null steps array with n_steps > 0");
  }
  if (plan.n_pull_before_first > 0 && !plan.pull_before_first) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: null pull_before_first array");
  }
  if (plan.n_stage_before_first > 0 && !plan.stage_before_first) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: null stage_before_first array");
  }
  if (plan.stage_ahead < 0) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: stage_ahead must be at least 0");
  }
  if (plan.n_pieces > 0 && !plan.pieces) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: null pieces array");
  }
  if (plan.n_resident > 0 && !plan.resident) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: null resident array with n_resident > 0");
  }
  if (plan.n_clobbers > 0 && !plan.clobbers) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: null clobbers array with n_clobbers > 0");
  }
  const int64_t max_pull_ahead = std::max<int64_t>(1, int64_t(plan.n_steps));
  if (int64_t(pull_ahead) > max_pull_ahead) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: pull_ahead " + std::to_string(pull_ahead) +
                                " is outside [1, " + std::to_string(max_pull_ahead) + "] for " +
                                std::to_string(plan.n_steps) +
                                " steps (the executor ring holds pull_ahead + 1 event slots; a deeper lookahead "
                                "has no step to serve)");
  }
  tp.pull_ahead = pull_ahead;

  // Report live GPU measured VMM costs and active ObjectClass bitmask back to core if requested.
  if (plan.out_vmm_cost) *plan.out_vmm_cost = rt.vmm_cost_;
  if (plan.out_active_classes_mask) *plan.out_active_classes_mask = rt.active_classes_mask_;

  // Phase 1: validate every object and step header BEFORE mutating ObjectTable or active lists.
  const bool is_load_va_phase = (plan.phase == 2u || plan.phase == 3u);
  tp.is_load_va_phase = is_load_va_phase;
  tp.simulate_pools = rt.active_classes_mask_ != 0 && !is_load_va_phase;
  tp.keep_resident_holds = is_load_va_phase;

  const size_t gran = rt.dev_pool_.granule();
  FlatU64Set seen_keys(plan.n_objects);
  for (uint32_t i = 0; i < plan.n_objects; ++i) {
    const flyx_res_object& fo = plan.objects[i];
    if (fo.kind < 0 || fo.kind > kMaxObjectClass) {
      throw std::invalid_argument("paged PagedRuntime::load_plan: out-of-range ObjectClass " +
                                  std::to_string(fo.kind));
    }
    const auto kind = static_cast<ObjectClass>(fo.kind);
    // A dense-class weight (a layer's dense object, the output head) streamed by a decode plan: the decode rounds copy
    // it into the dense decode ring a layer ahead and run without captured graphs (bind_weights.h decode_dense_*).
    const bool decode_stream_class = kind == ObjectClass::dense_weights || kind == ObjectClass::head_weights;
    if (plan.phase == 1u && (rt.active_classes_mask_ & object_class_bit(kind)) != 0 &&
        fo.keep == FLYX_RES_KEEP_STREAMED && !decode_stream_class) {
      throw std::invalid_argument(std::string("paged PagedRuntime::load_plan: decode plan marks active object '") +
                                  (fo.name ? fo.name : "") +
                                  "' as streamed; captured CUDA graphs hold fixed pointers, so decode objects must be "
                                  "resident, lent, or host_read");
    }
    if (!is_load_va_phase && fo.keep == FLYX_RES_KEEP_RESIDENT && fo.bytes > 0 && fo.resident == 0) {
      throw std::invalid_argument(std::string("paged PagedRuntime::load_plan: object '") + (fo.name ? fo.name : "") +
                                  "' declares keep=resident with resident=0");
    }
    if (fo.host_tier < FLYX_RES_HOST_UNSPECIFIED || fo.host_tier > FLYX_RES_HOST_PAGEABLE) {
      throw std::invalid_argument("paged PagedRuntime::load_plan: out-of-range host_tier " +
                                  std::to_string(fo.host_tier));
    }
    if (fo.keep == FLYX_RES_KEEP_HOST_READ && fo.host_tier == FLYX_RES_HOST_PAGEABLE &&
        kind != ObjectClass::expert_group && kind != ObjectClass::kv_exact) {
      throw std::invalid_argument(std::string("paged PagedRuntime::load_plan: object '") + (fo.name ? fo.name : "") +
                                  "' declares keep=host_read with host_tier=pageable (host_read requires pinned memory "
                                  "outside expert_group and kv_exact)");
    }
    if (fo.compute_target < FLYX_RES_COMPUTE_GPU || fo.compute_target > FLYX_RES_COMPUTE_CPU) {
      throw std::invalid_argument("paged PagedRuntime::load_plan: out-of-range compute_target " +
                                  std::to_string(fo.compute_target));
    }
    if (fo.compute_target == FLYX_RES_COMPUTE_CPU && fo.host_tier == FLYX_RES_HOST_PAGEABLE) {
      throw std::invalid_argument(std::string("paged PagedRuntime::load_plan: object '") + (fo.name ? fo.name : "") +
                                  "' declares compute_target=cpu with host_tier=pageable (CPU compute requires pinned slab)");
    }
    const uint64_t key = fo.key ? fo.key : fallback_object_key(fo);
    if (plan.session_id && is_kv_or_state_kind(kind)) {
      const auto found = rt.key_to_id_.find(key);
      if (found == rt.key_to_id_.end() || !rt.session_of_.count(found->second) ||
          rt.session_of_.at(found->second) != plan.session_id)
        throw std::invalid_argument("missing session binding for " + std::string(fo.name ? fo.name : "KV"));
    }
    if (!seen_keys.insert(key)) {
      throw std::invalid_argument("paged PagedRuntime::load_plan: duplicate object key in plan");
    }
    const auto it = rt.key_to_id_.find(key);
    if (it != rt.key_to_id_.end()) {
      const auto& rec = rt.table_.get(it->second);
      const size_t need_bytes = size_t(std::max(fo.max_bytes, fo.bytes));
      if (need_bytes > rec.va_bytes) {
        throw std::out_of_range("paged PagedRuntime::load_plan: object '" + rec.name + "' need (" +
                                std::to_string(need_bytes) + " B) exceeds reserved VA (" +
                                std::to_string(rec.va_bytes) + " B)");
      }
    }
  }
  for (uint32_t i = 0; i < plan.n_steps; ++i) {
    if (plan.steps[i].workspace_bytes > plan.max_workspace_bytes) {
      throw std::out_of_range("paged PagedRuntime::load_plan: step " + std::to_string(i) + " workspace (" +
                              std::to_string(plan.steps[i].workspace_bytes) +
                              " B) exceeds plan->max_workspace_bytes (" +
                              std::to_string(plan.max_workspace_bytes) + " B)");
    }
  }
  if (rt.workspace_id_ >= 0 && plan.max_workspace_bytes > 0 && !is_load_va_phase) {
    const size_t ws_rounded = vmm::round_up(size_t(plan.max_workspace_bytes), gran);
    if (ws_rounded > rt.workspace_va_bytes_) {
      throw std::out_of_range("paged PagedRuntime::load_plan: workspace need (" + std::to_string(ws_rounded) +
                              " B) exceeds load-time reserved VA (" + std::to_string(rt.workspace_va_bytes_) + " B)");
    }
  }

  // Phase 2: bind/register objects into ObjectTable (reusing fixed VAs for existing keys).
  tp.manifest_to_table.assign(plan.n_objects, -1);
  // Each registered object's keep, by table id (kNoKeep: not in this plan).
  constexpr int32_t kNoKeep = std::numeric_limits<int32_t>::min();
  std::vector<int32_t> keep_by_tid(rt.table_.size(), kNoKeep);
  for (uint32_t i = 0; i < plan.n_objects; ++i) {
    const flyx_res_object& fo = plan.objects[i];
    const auto kind = static_cast<ObjectClass>(fo.kind);
    const uint64_t key = fo.key ? fo.key : fallback_object_key(fo);
    auto it = rt.key_to_id_.find(key);
    int tid = -1;
    const int8_t stated_tier =
        (fo.host_tier == FLYX_RES_HOST_PAGEABLE)
            ? int8_t(1)
            : ((fo.host_tier == FLYX_RES_HOST_PINNED) ? int8_t(0) : int8_t(-1));
    const bool release_host = (fo.release_source_on_move != 0);
    if (it == rt.key_to_id_.end()) {
      ObjectDesc d;
      d.name = fo.name ? fo.name : "";
      d.kind = kind;
      d.owner_kind = fo.owner_kind;
      d.owner_index = fo.owner_index;
      d.part = fo.part;
      d.expert_first = fo.expert_first;
      d.expert_count = fo.expert_count;
      d.key = key;
      d.slices = std::max<int>(fo.slices, 1);
      d.persistent = fo.persistent != 0;
      d.host_pageable = (stated_tier > 0);
      d.release_host_on_move = release_host;
      d.planned_host_pageable = stated_tier;
      d.compute_target = int8_t(fo.compute_target);
      d.bytes = size_t(fo.bytes);
      d.va_bytes = size_t(std::max(fo.max_bytes, fo.bytes));
      tid = rt.table_.add_object(d);
      rt.key_to_id_.emplace(key, tid);
    } else {
      tid = it->second;
      const bool has_backing = rt.table_.get(tid).has_host_backing();
      rt.table_.set_logical_bytes(tid, size_t(fo.bytes));
      rt.table_.set_planned_host_pageable(tid, stated_tier);
      rt.table_.set_release_host_on_move(tid, release_host && !rt.is_dual_copy_host(tid));
      rt.table_.set_compute_target(tid, int8_t(fo.compute_target));
      if (stated_tier >= 0 && !has_backing && (plan.phase == 2u || fo.keep != FLYX_RES_KEEP_RESIDENT)) {
        rt.table_.set_host_pageable(tid, stated_tier != 0);
      }
    }
    if (size_t(tid) >= keep_by_tid.size()) keep_by_tid.resize(size_t(tid) + 1u, kNoKeep);
    keep_by_tid[size_t(tid)] = fo.keep;
    if (fo.id >= 0 && uint32_t(fo.id) < tp.manifest_to_table.size()) {
      tp.manifest_to_table[size_t(fo.id)] = tid;
    } else {
      tp.manifest_to_table[i] = tid;
    }
  }

  if (plan.max_workspace_bytes > 0) {
    rt.ensure_workspace_va(size_t(plan.max_workspace_bytes));
  }

  // Whether an object belongs to this plan's session and active classes.  Nothing below changes an object's kind,
  // its session or the active classes, so each table id's answer is computed once (pieces ask it ~10^5 times).
  auto is_active_uncached = [&](int tid) -> bool {
    const auto owner = rt.session_of_.find(tid);
    if (owner != rt.session_of_.end() && owner->second != plan.session_id) return false;
    return (rt.active_classes_mask_ & object_class_bit(rt.table_.get(tid).kind)) != 0;
  };
  std::vector<int8_t> active_by_tid(rt.table_.size(), int8_t(-1));
  auto is_active = [&](int tid) -> bool {
    if (tid < 0) return false;
    if (size_t(tid) >= active_by_tid.size()) return is_active_uncached(tid);
    int8_t& known = active_by_tid[size_t(tid)];
    if (known < 0) known = is_active_uncached(tid) ? int8_t(1) : int8_t(0);
    return known != 0;
  };

  // Phase 3: validate and translate every piece into tp.lists before mutating runtime state.
  tp.carried_bytes = (plan.phase == 0u) ? size_t(plan.carried_prefill_bytes) : 0;
  if (tp.carried_bytes > plan.stream_arena_bytes) {
    throw std::out_of_range("paged PagedRuntime::load_plan: carried_prefill_bytes (" +
                            std::to_string(tp.carried_bytes) + ") exceeds stream_arena_bytes (" +
                            std::to_string(plan.stream_arena_bytes) + ")");
  }
  size_t active_arena_end = tp.carried_bytes;
  bool has_unarena_step_pieces = false;
  // A decode plan's streamed dense-class weights move through the dense decode ring, not the step lists: their pieces
  // are dropped here (the plan's walk states them so its arena and lanes are priced).
  const auto decode_streamed_piece = [&](const flyx_res_piece& fp) {
    if (plan.phase != 1u || fp.object < 0 || size_t(fp.object) >= tp.manifest_to_table.size()) return false;
    const int tid = tp.manifest_to_table[size_t(fp.object)];
    if (tid < 0 || size_t(tid) >= keep_by_tid.size() || keep_by_tid[size_t(tid)] != FLYX_RES_KEEP_STREAMED) return false;
    const ObjectClass k = rt.table_.get(tid).kind;
    return k == ObjectClass::dense_weights || k == ObjectClass::head_weights;
  };
  auto translate_piece = [&](const flyx_res_piece& fp, bool is_pull, bool is_device_lifecycle) -> StepPiece {
    if (fp.object < 0 || size_t(fp.object) >= tp.manifest_to_table.size() ||
        tp.manifest_to_table[size_t(fp.object)] < 0) {
      throw std::out_of_range("paged PagedRuntime::load_plan: piece references invalid object id " +
                              std::to_string(fp.object));
    }
    const int tid = tp.manifest_to_table[size_t(fp.object)];
    const auto& rec = rt.table_.get(tid);
    if (fp.offset > rec.va_bytes || fp.bytes > rec.va_bytes - fp.offset) {
      throw std::out_of_range("paged PagedRuntime::load_plan: piece range [" + std::to_string(fp.offset) + ", " +
                              std::to_string(fp.offset + fp.bytes) + ") exceeds reserved VA (" +
                              std::to_string(rec.va_bytes) + ") for " + rec.name);
    }
    StepPiece sp;
    sp.object = tid;
    sp.slice = fp.slice;
    sp.bytes = size_t(fp.bytes);
    sp.offset = size_t(fp.offset);
    sp.arena_offset = (fp.arena_offset == FLYX_RES_NO_ARENA_OFFSET) ? kNoArenaOffset : size_t(fp.arena_offset);
    sp.copy_group = fp.copy_group;
    sp.promote_in_place = is_pull && ((fp.flags & FLYX_RES_PIECE_PROMOTE) != 0u);
    if (!is_load_va_phase && is_active(tid) && sp.bytes > 0) {
      const bool obj_streamed =
          (size_t(tid) < keep_by_tid.size() && keep_by_tid[size_t(tid)] == FLYX_RES_KEEP_STREAMED);
      if (sp.arena_offset != kNoArenaOffset) {
        if (plan.phase == 1u) {
          throw std::invalid_argument("paged PagedRuntime::load_plan: decode plan uses streaming-arena offset on '" +
                                      rec.name + "' (captured CUDA graphs hold fixed pointers)");
        }
        if (sp.arena_offset < tp.carried_bytes) {
          throw std::out_of_range("paged PagedRuntime::load_plan: piece arena offset (" +
                                  std::to_string(sp.arena_offset) + ") overlaps carried_prefill_bytes (" +
                                  std::to_string(tp.carried_bytes) + ") for " + rec.name);
        }
        if (sp.arena_offset > plan.stream_arena_bytes || sp.bytes > plan.stream_arena_bytes - sp.arena_offset) {
          throw std::out_of_range("paged PagedRuntime::load_plan: piece arena range [" +
                                  std::to_string(sp.arena_offset) + ", " +
                                  std::to_string(sp.arena_offset + sp.bytes) + ") exceeds stream_arena_bytes (" +
                                  std::to_string(plan.stream_arena_bytes) + ") for " + rec.name);
        }
        active_arena_end = std::max(active_arena_end, sp.arena_offset + sp.bytes);
      } else if (is_pull || (is_device_lifecycle && obj_streamed)) {
        throw std::invalid_argument("paged PagedRuntime::load_plan: streamed piece on '" + rec.name +
                                    "' has no arena_offset (per-pull VMM mapping is deleted; provide a StreamArenaPlan)");
      } else if (is_device_lifecycle) {
        const bool decode_seq_obj =
            (plan.phase == 1u) &&
            (rec.kind == ObjectClass::row_result || rec.kind == ObjectClass::feature_tap ||
             ((rec.kind == ObjectClass::kv_exact || rec.kind == ObjectClass::recurrent_state) &&
              rec.owner_kind != FLYX_RES_OWNER_VISIT));
        if (!decode_seq_obj) has_unarena_step_pieces = true;
      }
    }
    return sp;
  };

  tp.lists.workspace_object = rt.workspace_id_;
  tp.lists.stage_ring_bytes = plan.stage_ring_bytes;
  tp.lists.pull_ahead = pull_ahead;
  tp.lists.stage_ahead = plan.stage_ahead;
  tp.lists.carried_prefill_bytes = tp.carried_bytes;
  tp.lists.pull_before_first.reserve(plan.n_pull_before_first);
  for (uint32_t i = 0; i < plan.n_pull_before_first; ++i) {
    if (decode_streamed_piece(plan.pull_before_first[i])) continue;
    tp.lists.pull_before_first.push_back(translate_piece(plan.pull_before_first[i], /*is_pull=*/true, /*is_dev=*/true));
  }
  tp.lists.stage_before_first.reserve(plan.n_stage_before_first);
  for (uint32_t i = 0; i < plan.n_stage_before_first; ++i) {
    if (decode_streamed_piece(plan.stage_before_first[i])) continue;
    tp.lists.stage_before_first.push_back(
        translate_piece(plan.stage_before_first[i], /*is_pull=*/false, /*is_dev=*/false));
  }

  tp.ws_active = (rt.active_classes_mask_ & object_class_bit(ObjectClass::workspace)) != 0;
  size_t max_unarena_ws_bytes = 0;
  int max_unarena_ws_step = 0;
  tp.lists.steps.reserve(plan.n_steps);
  for (uint32_t i = 0; i < plan.n_steps; ++i) {
    const flyx_res_step& fs = plan.steps[i];
    StepEntry e;
    e.kind = fs.kind;
    e.visit = fs.visit;
    e.physical_layer = fs.physical_layer;
    e.chunk = fs.chunk;
    e.slice = fs.slice;
    e.rows = fs.rows;
    e.workspace_bytes = size_t(fs.workspace_bytes);
    e.workspace_arena_offset =
        (fs.workspace_arena_offset == FLYX_RES_NO_ARENA_OFFSET) ? kNoArenaOffset : size_t(fs.workspace_arena_offset);
    if (!is_load_va_phase && tp.ws_active && e.workspace_bytes > 0) {
      if (e.workspace_arena_offset != kNoArenaOffset) {
        tp.saw_ws_in_arena = true;
      } else {
        tp.saw_ws_outside_arena = true;
        const size_t ws_r = vmm::round_up(e.workspace_bytes, gran);
        if (ws_r > max_unarena_ws_bytes) {
          max_unarena_ws_bytes = ws_r;
          max_unarena_ws_step = int(i);
        }
      }
    }
    if (!is_load_va_phase && tp.ws_active && e.workspace_bytes > 0 && e.workspace_arena_offset != kNoArenaOffset) {
      if (plan.phase == 1u) {
        throw std::invalid_argument("paged PagedRuntime::load_plan: decode plan places workspace in streaming arena "
                                    "(captured CUDA graphs hold fixed pointers)");
      }
      if (e.workspace_arena_offset < tp.carried_bytes) {
        throw std::out_of_range("paged PagedRuntime::load_plan: step " + std::to_string(i) +
                                " workspace arena offset (" + std::to_string(e.workspace_arena_offset) +
                                ") overlaps carried_prefill_bytes (" + std::to_string(tp.carried_bytes) + " B)");
      }
      if (e.workspace_arena_offset > plan.stream_arena_bytes ||
          e.workspace_bytes > plan.stream_arena_bytes - e.workspace_arena_offset) {
        throw std::out_of_range("paged PagedRuntime::load_plan: step " + std::to_string(i) +
                                " workspace arena range [" + std::to_string(e.workspace_arena_offset) + ", " +
                                std::to_string(e.workspace_arena_offset + e.workspace_bytes) +
                                ") exceeds stream_arena_bytes (" + std::to_string(plan.stream_arena_bytes) + " B)");
      }
      active_arena_end = std::max(active_arena_end, e.workspace_arena_offset + e.workspace_bytes);
    }
    auto copy_range = [&](uint32_t off, uint32_t cnt, std::vector<StepPiece>* dst, bool is_pull, bool is_dev) {
      if (cnt == 0) return;
      if (uint64_t(off) + uint64_t(cnt) > plan.n_pieces) {
        throw std::out_of_range("paged PagedRuntime::load_plan: piece range out of bounds");
      }
      dst->reserve(cnt);
      for (uint32_t k = 0; k < cnt; ++k) {
        if (decode_streamed_piece(plan.pieces[off + k])) continue;
        dst->push_back(translate_piece(plan.pieces[off + k], is_pull, is_dev));
      }
    };
    copy_range(fs.pull_offset, fs.pull_count, &e.pull_for_next, /*is_pull=*/true, /*is_dev=*/true);
    copy_range(fs.alloc_offset, fs.alloc_count, &e.allocate, /*is_pull=*/false, /*is_dev=*/true);
    copy_range(fs.write_back_offset, fs.write_back_count, &e.write_back, /*is_pull=*/false, /*is_dev=*/false);
    copy_range(fs.release_offset, fs.release_count, &e.release, /*is_pull=*/false, /*is_dev=*/true);
    copy_range(fs.host_release_offset, fs.host_release_count, &e.release_host, /*is_pull=*/false, /*is_dev=*/false);
    copy_range(fs.stage_offset, fs.stage_count, &e.stage, /*is_pull=*/false, /*is_dev=*/false);

    if (tp.ws_active && e.workspace_bytes > 0 && e.workspace_arena_offset != kNoArenaOffset) {
      for (const auto& p : e.pull_for_next) {
        if (p.bytes == 0 || !is_active(p.object) || p.arena_offset == kNoArenaOffset) continue;
        if (e.workspace_arena_offset < p.arena_offset + p.bytes &&
            p.arena_offset < e.workspace_arena_offset + e.workspace_bytes) {
          throw std::logic_error("paged PagedRuntime::load_plan: step " + std::to_string(i) +
                                 " workspace arena range overlaps pull_for_next");
        }
      }
    }
    // The exact indexed check (span_overlap.h) first: only a step with an overlapping (release, pull) pair runs the
    // pairwise scan, which throws the same error for the same first pair.  A valid MoE step skips ~10^4 pairs.
    if (release_overlaps_pull(e.release, e.pull_for_next, gran, kNoArenaOffset, is_active)) {
      for (const auto& r : e.release) {
        if (r.bytes == 0 || !is_active(r.object)) continue;
        for (const auto& p : e.pull_for_next) {
          if (p.bytes == 0 || !is_active(p.object)) continue;
          if (r.arena_offset != kNoArenaOffset && p.arena_offset != kNoArenaOffset) {
            if (r.arena_offset < p.arena_offset + p.bytes && p.arena_offset < r.arena_offset + r.bytes) {
              throw std::logic_error("paged PagedRuntime::load_plan: step " + std::to_string(i) +
                                     " release arena range overlaps pull_for_next");
            }
            continue;
          }
          if (p.object != r.object) continue;
          const size_t rg0 = r.offset / gran, rg1 = (r.offset + r.bytes + gran - 1) / gran;
          const size_t pg0 = p.offset / gran, pg1 = (p.offset + p.bytes + gran - 1) / gran;
          if (rg0 < pg1 && pg0 < rg1) {
            throw std::logic_error("paged PagedRuntime::load_plan: step " + std::to_string(i) +
                                   " release overlaps pull_for_next on object " + rt.table_.get(r.object).name);
          }
        }
      }
    }
    tp.lists.steps.push_back(std::move(e));
  }

  // Phase 3b: validate and consume core-owned resident slot assignments (plan.resident[]), host_read sets, and
  // sparse resident_spans.
  tp.needed_arena_bytes = active_arena_end > 0 ? size_t(plan.stream_arena_bytes) : 0;
  if (!tp.keep_resident_holds && plan.resident_spans && plan.n_resident_spans > 0) {
    for (uint32_t i = 0; i < plan.n_resident_spans; ++i) {
      const flyx_res_piece& fp = plan.resident_spans[i];
      if (fp.bytes == 0) continue;
      if (fp.object < 0 || size_t(fp.object) >= tp.manifest_to_table.size() ||
          tp.manifest_to_table[size_t(fp.object)] < 0) {
        throw std::out_of_range("paged PagedRuntime::load_plan: resident_span references invalid object id " +
                                std::to_string(fp.object));
      }
      const int tid = tp.manifest_to_table[size_t(fp.object)];
      const auto& rec = rt.table_.get(tid);
      if (fp.offset > rec.va_bytes || fp.bytes > rec.va_bytes - fp.offset) {
        throw std::out_of_range("paged PagedRuntime::load_plan: resident_span range exceeds reserved VA for " +
                                rec.name);
      }
      tp.active_spans_by_tid[tid].push_back({tid, fp.slice, size_t(fp.bytes), size_t(fp.offset)});
    }
  }

  for (int tid : rt.host_read_tids_) {
    if (!is_active(tid)) tp.host_read_tids.insert(tid);
  }

  if (plan.phase != 3u) {
    TidFlags seen_slot_objs(plan.n_objects);
    TidFlags covered_tids(rt.table_.size());
    std::vector<PoolSlot> core_pool_slots;
    core_pool_slots.reserve(plan.n_resident);
    for (uint32_t i = 0; i < plan.n_resident; ++i) {
      const flyx_res_slot& slot = plan.resident[i];
      if (slot.object < 0 || uint32_t(slot.object) >= plan.n_objects ||
          size_t(slot.object) >= tp.manifest_to_table.size() ||
          tp.manifest_to_table[size_t(slot.object)] < 0) {
        throw std::out_of_range("paged PagedRuntime::load_plan: resident slot references invalid object id " +
                                std::to_string(slot.object));
      }
      if (!seen_slot_objs.insert(slot.object)) {
        throw std::invalid_argument("paged PagedRuntime::load_plan: duplicate object id " +
                                    std::to_string(slot.object) + " in resident[]");
      }
      const int tid = tp.manifest_to_table[size_t(slot.object)];
      if (!is_active(tid) || slot.bytes == 0) continue;
      const ObjectRecord& rec = rt.table_.get(tid);
      if (slot.bytes > rec.va_bytes) {
        throw std::out_of_range("paged PagedRuntime::load_plan: resident slot bytes (" +
                                std::to_string(slot.bytes) + ") exceed reserved VA (" +
                                std::to_string(rec.va_bytes) + ") for '" + rec.name + "'");
      }
      covered_tids.insert(tid);
      if (slot.pool_offset == FLYX_RES_FIXED_VA) {
        if (plan.phase == 2u) {
          if (rt.first_pack_pool_tids_.count(tid) == 0) tp.session_resident.insert(tid);
        } else {
          const auto sit = tp.active_spans_by_tid.find(tid);
          if (sit != tp.active_spans_by_tid.end() && !sit->second.empty()) {
            for (const StepPiece& sp : sit->second) {
              tp.fixed_resident.push_back(sp);
              tp.resident.push_back(sp);
            }
          } else {
            const StepPiece sp{tid, 0, size_t(slot.bytes), 0};
            tp.fixed_resident.push_back(sp);
            tp.resident.push_back(sp);
          }
        }
      } else {
        if (is_kv_or_state_kind(rec.kind)) {
          throw std::invalid_argument("paged PagedRuntime::load_plan: persistent state object '" + rec.name +
                                      "' cannot sit in DevicePool (must use FLYX_RES_FIXED_VA)");
        }
        if ((slot.pool_offset & 255u) != 0) {
          throw std::invalid_argument("paged PagedRuntime::load_plan: resident pool slot offset " +
                                      std::to_string(slot.pool_offset) + " for '" + rec.name +
                                      "' is not 256-byte aligned");
        }
        if (slot.pool_offset + slot.bytes < slot.pool_offset) {
          throw std::invalid_argument("paged PagedRuntime::load_plan: resident pool slot offset overflows on '" +
                                      rec.name + "'");
        }
        if (plan.phase == 0u && tp.needed_arena_bytes > 0 && slot.pool_offset < tp.needed_arena_bytes) {
          throw std::invalid_argument("paged PagedRuntime::load_plan: prefill resident pool slot '" + rec.name +
                                      "' at offset " + std::to_string(slot.pool_offset) +
                                      " overlaps streaming arena [0, " + std::to_string(tp.needed_arena_bytes) + ")");
        }
        const PoolSlot ps{tid, size_t(slot.pool_offset), size_t(slot.bytes)};
        core_pool_slots.push_back(ps);
        if (plan.phase == 2u) {
          if ((slot.flags & FLYX_RES_SLOT_DUAL_COPY) != 0u) tp.dual_copy_tids.insert(tid);
          if (rt.first_pack_pool_tids_.count(tid) == 0) {
            if (is_weight_object_class(rec.kind) && !rec.has_host_backing() && rec.mapped_bytes == 0 &&
                !rec.is_pool_resident() && rec.arena_bindings.empty()) {
              tp.first_pack_cands.insert(tid);
              tp.first_pack_slots[tid] = ps;
            } else {
              tp.session_resident.insert(tid);
            }
          }
        } else {
          tp.resident.push_back({tid, 0, ps.bytes, 0});
        }
      }
    }
    std::sort(core_pool_slots.begin(), core_pool_slots.end(),
              [](const PoolSlot& a, const PoolSlot& b) { return a.offset < b.offset; });
    for (size_t i = 1; i < core_pool_slots.size(); ++i) {
      if (core_pool_slots[i].offset < core_pool_slots[i - 1].offset + core_pool_slots[i - 1].bytes) {
        throw std::invalid_argument("paged PagedRuntime::load_plan: overlapping resident pool slots at offset " +
                                    std::to_string(core_pool_slots[i].offset));
      }
    }
    for (uint32_t i = 0; i < plan.n_objects; ++i) {
      const flyx_res_object& fo = plan.objects[i];
      if (fo.bytes == 0) continue;
      const int tid = (fo.id >= 0 && uint32_t(fo.id) < tp.manifest_to_table.size())
                            ? tp.manifest_to_table[size_t(fo.id)]
                            : tp.manifest_to_table[i];
      if (tid < 0 || !is_active(tid)) continue;
      if (fo.resident != 0 && !covered_tids.contains(tid)) {
        throw std::invalid_argument("paged PagedRuntime::load_plan: resident object '" + rt.table_.get(tid).name +
                                    "' has no entry in resident[]");
      }
      if (!tp.keep_resident_holds && plan.phase == 1u && fo.resident == 0 && fo.keep == FLYX_RES_KEEP_STREAMED) {
        const ObjectClass k = rt.table_.get(tid).kind;
        if (k == ObjectClass::dense_weights || k == ObjectClass::head_weights) tp.decode_streamed_tids.insert(tid);
      }
      if (!tp.keep_resident_holds && fo.resident == 0 && fo.keep == FLYX_RES_KEEP_HOST_READ) {
        tp.host_read_tids.insert(tid);
        if (is_kv_or_state_kind(rt.table_.get(tid).kind)) tp.host_read_kv_tids.push_back(tid);
      }
    }
    if (!tp.keep_resident_holds) {
      tp.pool_slots = std::move(core_pool_slots);
    }
  }

  if (plan.phase == 2u) {
    rt.has_seen_phase2_ = true;
    rt.shared_phase_pool_enabled_ = true;
    rt.session_resident_tids_ = std::move(tp.session_resident);
    rt.first_pack_candidates_ = std::move(tp.first_pack_cands);
    rt.first_pack_planned_slots_ = std::move(tp.first_pack_slots);
    rt.dual_copy_host_tids_ = std::move(tp.dual_copy_tids);
    rt.load_arena_bytes_ = size_t(plan.stream_arena_bytes);
  } else if (!is_load_va_phase) {
    rt.adopt_first_pack_candidates();
  }

  tp.next_shared_pool_enabled = rt.shared_phase_pool_enabled_ || (plan.phase == 2u) || !tp.pool_slots.empty() ||
                                tp.needed_arena_bytes > 0 || rt.table_.stream_arena_mapped_bytes() > 0;
  // next_decode_layout is filled only when this plan changes the decode layout (decode_layout_changed); otherwise the
  // runtime keeps its own (~10^4 entries) instead of a deep copy on every prefill load_plan.
  tp.next_decode_pool_end = rt.decode_pool_end_bytes_;
  tp.next_prefill_pool_end = rt.prefill_pool_end_bytes_;
  if (!tp.keep_resident_holds) {
    if (plan.phase == 1u) {
      tp.decode_layout_changed = true;
      tp.next_decode_layout.clear();
      tp.next_decode_layout.reserve(tp.pool_slots.size());
      for (const PoolSlot& slot : tp.pool_slots) tp.next_decode_layout[slot.tid] = slot;
      tp.next_decode_pool_end =
          tp.pool_slots.empty() ? 0 : (tp.pool_slots.back().offset + tp.pool_slots.back().bytes);
    } else if (plan.phase == 0u) {
      tp.next_prefill_pool_end = std::max(
          tp.needed_arena_bytes,
          tp.pool_slots.empty() ? 0 : (tp.pool_slots.back().offset + tp.pool_slots.back().bytes));
      for (const StepPiece& sp : tp.fixed_resident) {
        if (rt.decode_pool_layout_.count(sp.object) != 0) {
          tp.pool_shrunk_for_fixed = true;
          break;
        }
      }
      if (tp.pool_shrunk_for_fixed) {
        tp.decode_layout_changed = true;
        tp.next_decode_layout = rt.decode_pool_layout_;
        for (const StepPiece& sp : tp.fixed_resident) tp.next_decode_layout.erase(sp.object);
        tp.next_decode_pool_end = 0;
        for (const auto& [_, slot] : tp.next_decode_layout) {
          tp.next_decode_pool_end = std::max(tp.next_decode_pool_end, slot.offset + slot.bytes);
        }
      }
    }
  }

  // Phase 4a: O(1) peak check against live pool caps plus lean write-back metadata scan.
  tp.prev_arena_mapped = rt.table_.stream_arena_mapped_bytes();
  tp.arena_mapped_target = tp.prev_arena_mapped;
  TidFlags next_res_tids_sim(rt.table_.size());
  for (const auto& sp : tp.resident) next_res_tids_sim.insert(sp.object);

  auto add_pers_wb_range = [&](int tid, size_t lo, size_t hi) {
    if (hi <= lo) return;
    auto& rs = tp.pers_wb_ranges[tid];
    rs.push_back({lo, hi});
    std::sort(rs.begin(), rs.end());
    std::vector<std::pair<size_t, size_t>> merged;
    for (const auto& iv : rs) {
      if (!merged.empty() && iv.first <= merged.back().second) {
        merged.back().second = std::max(merged.back().second, iv.second);
      } else {
        merged.push_back(iv);
      }
    }
    rs = std::move(merged);
  };

  size_t host_peak = 0;
  size_t pageable_peak = 0;
  int host_peak_step = -1;
  if (tp.simulate_pools) {
    const size_t cur_mapped_pool = tp.prev_arena_mapped;
    size_t min_pool_need = 0;
    size_t desired_pool_need = 0;
    if (!tp.next_shared_pool_enabled) {
      const bool release_arena_for_decode = (plan.phase == 1u && tp.needed_arena_bytes == 0);
      min_pool_need = release_arena_for_decode
                          ? 0
                          : (tp.needed_arena_bytes > 0
                                 ? std::max(cur_mapped_pool, vmm::round_up(tp.needed_arena_bytes, gran))
                                 : cur_mapped_pool);
      desired_pool_need = min_pool_need;
    } else {
      const size_t this_phase_need =
          vmm::round_up(plan.phase == 0u ? tp.next_prefill_pool_end : tp.next_decode_pool_end, gran);
      const size_t other_phase_need =
          vmm::round_up(plan.phase == 0u ? tp.next_decode_pool_end : tp.next_prefill_pool_end, gran);
      min_pool_need = this_phase_need;
      desired_pool_need = tp.pool_shrunk_for_fixed
                              ? std::max(this_phase_need, other_phase_need)
                              : std::max({cur_mapped_pool, this_phase_need, other_phase_need});
    }
    size_t fixed_dev = 0;
    {
      std::unordered_map<int, std::vector<uint8_t>> fg;
      for (const StepPiece& sp : tp.fixed_resident) {
        if (sp.bytes == 0 || !is_active(sp.object)) continue;
        const auto& rec = rt.table_.get(sp.object);
        if (plan.phase == 1u &&
            (rec.kind == ObjectClass::row_result || rec.kind == ObjectClass::feature_tap ||
             ((rec.kind == ObjectClass::kv_exact || rec.kind == ObjectClass::recurrent_state) &&
              rec.owner_kind != FLYX_RES_OWNER_VISIT)))
          continue;
        const size_t g0 = sp.offset / gran;
        const size_t g1 = (sp.offset + sp.bytes + gran - 1) / gran;
        auto& bits = fg[sp.object];
        if (bits.size() < g1) bits.resize(g1, 0);
        for (size_t g = g0; g < g1; ++g) {
          if (!bits[g]) {
            bits[g] = 1;
            fixed_dev += gran;
          }
        }
      }
    }
    const size_t dev_cap = rt.dev_pool_.cap_bytes();
    const size_t limit = active_device_limit(dev_cap, phase0_pool_ceiling, plan.device_budget_bytes);
    size_t peak_non_arena_dev = size_add(fixed_dev, max_unarena_ws_bytes);
    if (has_unarena_step_pieces && plan.peak_bytes > min_pool_need) {
      peak_non_arena_dev = std::max(peak_non_arena_dev, size_t(plan.peak_bytes) - min_pool_need);
    }
    tp.device = {limit, min_pool_need, peak_non_arena_dev};
    if (!tp.device.fits()) {
      const size_t peak = size_add(min_pool_need, peak_non_arena_dev);
      const auto detail = "paged PagedRuntime::load_plan: simulated device peak (" + std::to_string(peak) +
                          " B at step " + std::to_string(max_unarena_ws_step) + ") exceeds device pool cap (" +
                          std::to_string(limit) + " B) by " + std::to_string(peak - limit) + " B";
      if (peak > dev_cap) throw std::out_of_range(detail);
      // A live ceiling can shrink between planning and publication. No old slot has been overwritten yet.
      throw OutOfDeviceMemory("out of memory: " + detail);
    }
    tp.arena_mapped_target = tp.device.arena_target(desired_pool_need, gran);
    tp.peak_dev_bytes = peak_non_arena_dev + tp.arena_mapped_target;

    // Live host bytes and granule bitmaps per write-back object, by table id (0 / empty: none live).
    std::vector<size_t> host_live_by_obj(rt.table_.size(), 0);
    std::vector<size_t> pageable_live_by_obj(rt.table_.size(), 0);
    std::vector<std::vector<uint8_t>> host_gran_by_obj(rt.table_.size());
    std::vector<std::vector<uint8_t>> pageable_gran_by_obj(rt.table_.size());
    std::vector<size_t> non_pers_live_by_obj(rt.table_.size(), 0);
    auto slot_of = [](auto& by_tid, int tid) -> auto& {
      if (size_t(tid) >= by_tid.size()) by_tid.resize(size_t(tid) + 1u);
      return by_tid[size_t(tid)];
    };
    size_t host_total = 0;
    size_t pageable_total = 0;
    size_t non_pers_live = 0;
    auto add_sparse_granules = [&](std::vector<std::vector<uint8_t>>& gmap, std::vector<size_t>& lmap, int tid,
                                   size_t g0, size_t g1, size_t& total_out) -> size_t {
      auto& bits = slot_of(gmap, tid);
      if (bits.size() < g1) bits.resize(g1, 0);
      size_t added = 0;
      for (size_t g = g0; g < g1; ++g) {
        if (!bits[g]) {
          bits[g] = 1;
          added += gran;
        }
      }
      if (added > 0) {
        slot_of(lmap, tid) += added;
        total_out += added;
      }
      return added;
    };
    for (int tid : tp.host_read_kv_tids) {
      const auto& rec = rt.table_.get(tid);
      if (!rec.external_host && rec.logical_bytes > 0) {
        const bool dst_pageable = (rec.planned_host_pageable == 1);
        const auto sit = tp.active_spans_by_tid.find(tid);
        auto add_hr_range = [&](size_t lo, size_t hi) {
          if (hi <= lo) return;
          const size_t g0 = lo / gran;
          const size_t g1 = (hi + gran - 1) / gran;
          if (dst_pageable) {
            (void)add_sparse_granules(pageable_gran_by_obj, pageable_live_by_obj, tid, g0, g1, pageable_total);
          } else {
            tp.pers_host_total += add_sparse_granules(host_gran_by_obj, host_live_by_obj, tid, g0, g1, host_total);
            add_pers_wb_range(tid, lo, hi);
          }
        };
        if (sit != tp.active_spans_by_tid.end() && !sit->second.empty()) {
          for (const StepPiece& sp : sit->second) add_hr_range(sp.offset, sp.offset + sp.bytes);
        } else {
          add_hr_range(0, rec.logical_bytes);
        }
      }
    }
    if (host_total > host_peak) {
      host_peak = host_total;
      host_peak_step = 0;
    }
    if (pageable_total > pageable_peak) pageable_peak = pageable_total;
    for (size_t si = 0; si < tp.lists.steps.size(); ++si) {
      const auto& st = tp.lists.steps[si];
      for (const auto& p : st.write_back) {
        if (p.bytes == 0 || !is_active(p.object)) continue;
        const auto& rec = rt.table_.get(p.object);
        if (rec.external_host) continue;
        const size_t raw_end = p.offset + p.bytes;
        const size_t need = vmm::round_up(raw_end, gran);
        const bool dst_pageable =
            (rec.planned_host_pageable == 1) ||
            (rec.planned_host_pageable != 0 &&
             (rec.host_tier == HostTier::pageable || (rec.host_tier == HostTier::none && rec.host_pageable)));
        if (rec.persistent) {
          const size_t g0 = p.offset / gran;
          const size_t g1 = (raw_end + gran - 1) / gran;
          add_pers_wb_range(p.object, p.offset, raw_end);
          if (dst_pageable) {
            (void)add_sparse_granules(pageable_gran_by_obj, pageable_live_by_obj, p.object, g0, g1, pageable_total);
          } else {
            tp.pers_host_total +=
                add_sparse_granules(host_gran_by_obj, host_live_by_obj, p.object, g0, g1, host_total);
          }
        } else if (dst_pageable) {
          size_t& pslot = slot_of(pageable_live_by_obj, p.object);
          if (need > pslot) {
            pageable_total += need - pslot;
            pslot = need;
          }
        } else {
          size_t& slot = slot_of(host_live_by_obj, p.object);
          if (need > slot) {
            host_total += need - slot;
            slot = need;
          }
          size_t& nm = tp.non_pers_max_wb[p.object];
          if (raw_end > nm) nm = raw_end;
          const size_t need_256 = vmm::round_up(raw_end, size_t(256));
          size_t& nslot = slot_of(non_pers_live_by_obj, p.object);
          if (need_256 > nslot) {
            non_pers_live += need_256 - nslot;
            nslot = need_256;
          }
        }
      }
      if (host_total > host_peak) {
        host_peak = host_total;
        host_peak_step = int(si);
      }
      if (pageable_total > pageable_peak) pageable_peak = pageable_total;
      if (non_pers_live > tp.non_pers_host_peak) tp.non_pers_host_peak = non_pers_live;
      for (const auto& p : st.release_host) {
        // A released object's live bytes leave the totals (zero when it had none).
        size_t& hl = slot_of(host_live_by_obj, p.object);
        host_total -= hl;
        hl = 0;
        slot_of(host_gran_by_obj, p.object).clear();
        size_t& pl = slot_of(pageable_live_by_obj, p.object);
        pageable_total -= pl;
        pl = 0;
        slot_of(pageable_gran_by_obj, p.object).clear();
        size_t& nl = slot_of(non_pers_live_by_obj, p.object);
        non_pers_live -= nl;
        nl = 0;
      }
    }
  }

  // Unified live single-copy VRAM inventory & high-zone survivor detection.
  if (!tp.keep_resident_holds) {
    const uintptr_t cur_va = uintptr_t(rt.table_.stream_arena_ptr());
    const bool va_valid = (cur_va != 0 && cur_va == rt.pool_valid_va_base_);
    for (size_t i = 0; i < rt.table_.size(); ++i) {
      const auto& rec = rt.table_.get(int(i));
      if (rec.is_pool_resident()) {
        const PoolSlot ps{int(i), rec.resident_pool_offset, rec.resident_pool_bytes};
        tp.prev_pool_bindings.push_back(ps);
        tp.prev_pool_by_tid[int(i)] = ps;
      }
    }
    if (va_valid) {
      for (const auto& [tid, slot] : rt.pool_valid_contents_) {
        if (tp.prev_pool_by_tid.count(tid) != 0 || !is_active(tid)) continue;
        const auto& rec = rt.table_.get(tid);
        if (!is_weight_object_class(rec.kind) || rec.has_host_copy() || rec.external_host || rec.has_host_backing()) {
          continue;
        }
        if (slot.bytes == 0 || slot.offset + slot.bytes > tp.prev_arena_mapped) continue;
        tp.prev_high_zone_single_copy[tid] = slot;
        tp.prev_pool_by_tid[tid] = slot;
      }
    }
    if (plan.phase == 0u && tp.needed_arena_bytes > 0 && tp.next_shared_pool_enabled && va_valid) {
      const size_t preserved_end = std::min(tp.prev_arena_mapped, tp.arena_mapped_target);
      std::vector<PoolSlot> decode_sorted;
      const auto& next_layout = tp.decode_layout_changed ? tp.next_decode_layout : rt.decode_pool_layout_;
      decode_sorted.reserve(next_layout.size());
      for (const auto& [dtid, dslot] : next_layout) decode_sorted.push_back(dslot);
      std::sort(decode_sorted.begin(), decode_sorted.end(),
                [](const PoolSlot& a, const PoolSlot& b) { return a.offset < b.offset; });
      auto overlaps_other = [](const std::vector<PoolSlot>& sorted, size_t lo, size_t hi, int self_tid) -> bool {
        auto it = std::upper_bound(sorted.begin(), sorted.end(), lo,
                                   [](size_t val, const PoolSlot& s) { return val < s.offset + s.bytes; });
        for (; it != sorted.end() && it->offset < hi; ++it) {
          if (it->tid != self_tid) return true;
        }
        return false;
      };
      for (const auto& [tid, slot] : tp.prev_pool_by_tid) {
        if (!is_active(tid) || next_res_tids_sim.contains(tid) || tp.host_read_tids.count(tid) != 0) continue;
        const auto& rec = rt.table_.get(tid);
        if (!is_weight_object_class(rec.kind) || rec.has_host_copy() || rec.external_host || rec.has_host_backing()) {
          continue;
        }
        const size_t need_b = rec.logical_bytes > 0 ? rec.logical_bytes : slot.bytes;
        if (need_b == 0 || slot.bytes < need_b) continue;
        if (slot.offset < tp.needed_arena_bytes || slot.offset + slot.bytes > preserved_end) continue;
        const auto vit = rt.pool_valid_contents_.find(tid);
        if (vit == rt.pool_valid_contents_.end() || vit->second.offset != slot.offset || vit->second.bytes < need_b) {
          continue;
        }
        const size_t lo = slot.offset, hi = slot.offset + slot.bytes;
        if (overlaps_other(tp.pool_slots, lo, hi, tid)) continue;
        if (overlaps_other(decode_sorted, lo, hi, tid)) continue;
        tp.high_zone_surviving[tid] = slot;
        ++tp.high_zone_surviving_count;
        tp.high_zone_surviving_bytes += slot.bytes;
      }
      if (!tp.high_zone_surviving.empty()) {
        strip_stage_pieces_for(tp.lists, tp.high_zone_surviving);
      }
    }
  }

  // Translate core's clobber list (for async eviction scheduling in prefill).
  if (plan.phase == 0u && plan.n_clobbers > 0 && plan.clobbers) {
    tp.clobbers.reserve(plan.n_clobbers);
    for (uint32_t i = 0; i < plan.n_clobbers; ++i) {
      const flyx_res_clobber& fc = plan.clobbers[i];
      if (fc.object < 0 || size_t(fc.object) >= tp.manifest_to_table.size() ||
          tp.manifest_to_table[size_t(fc.object)] < 0) {
        throw std::out_of_range("paged PagedRuntime::load_plan: clobber references invalid object id " +
                                std::to_string(fc.object));
      }
      if (fc.action != FLYX_RES_CLOBBER_DROP && fc.action != FLYX_RES_CLOBBER_EVICT) {
        throw std::invalid_argument("paged PagedRuntime::load_plan: invalid clobber action " +
                                    std::to_string(fc.action));
      }
      const int tid = tp.manifest_to_table[size_t(fc.object)];
      if (!is_active(tid)) continue;
      const auto pit = tp.prev_pool_by_tid.find(tid);
      if (pit == tp.prev_pool_by_tid.end() || pit->second.bytes == 0) continue;
      EvictClobber ec;
      ec.object_id = tid;
      ec.slot_offset = pit->second.offset;
      ec.slot_bytes = pit->second.bytes;
      ec.first_write_step = std::max(0, fc.first_write_step);
      ec.is_evict = (fc.action == FLYX_RES_CLOBBER_EVICT);
      tp.clobbers.push_back(ec);
    }
  }

  // Host & pageable cap check accounting for single-copy releases, retirements, and demotions.
  size_t weight_pinned_bytes = 0;
  size_t weight_pageable_bytes = 0;
  {
    size_t releasing_weight_pinned = 0;
    size_t releasing_weight_pageable = 0;
    size_t demoting_weight_pinned = 0;
    size_t retiring_weight_pinned = 0;
    size_t retiring_weight_pageable = 0;
    if (!tp.keep_resident_holds) {
      for (const auto& sp : tp.resident) {
        const auto& rec = rt.table_.get(sp.object);
        if (!is_weight_object_class(rec.kind) || !rec.release_host_on_move || !rec.has_host_backing() ||
            rec.external_host) {
          continue;
        }
        const size_t b = rec.logical_bytes;
        if (rec.host_tier == HostTier::pinned) releasing_weight_pinned += b;
        else if (rec.host_tier == HostTier::pageable) releasing_weight_pageable += b;
      }
      auto charge_retiring = [&](int tid, size_t fallback_bytes) {
        if (next_res_tids_sim.contains(tid) || tp.high_zone_surviving.count(tid) != 0 || !is_active(tid)) return;
        const auto& rec = rt.table_.get(tid);
        if (!is_weight_object_class(rec.kind) || rec.has_host_copy() || rec.external_host) return;
        const size_t b = rec.logical_bytes > 0 ? rec.logical_bytes : fallback_bytes;
        const bool dst_pg = (resolve_retire_host_tier(rec, tp.host_read_tids.count(tid) != 0) == HostTier::pageable);
        if (dst_pg) retiring_weight_pageable += b;
        else retiring_weight_pinned += b;
      };
      for (const auto& old : rt.resident_holds_) charge_retiring(old.object, old.bytes);
      for (const auto& [tid, slot] : tp.prev_high_zone_single_copy) charge_retiring(tid, slot.bytes);
      for (size_t i = 0; i < rt.table_.size(); ++i) {
        const int tid = int(i);
        if (next_res_tids_sim.contains(tid)) continue;
        const auto& rec = rt.table_.get(tid);
        if (!is_weight_object_class(rec.kind) || rec.external_host) continue;
        if (rec.host_tier == HostTier::pinned && rec.planned_host_pageable == 1) {
          demoting_weight_pinned += rec.logical_bytes;
        }
      }
    }
    const size_t raw_weight_pinned = rt.table_.weight_pinned_host_bytes();
    const size_t raw_weight_pageable = rt.table_.weight_pageable_host_bytes();
    weight_pinned_bytes =
        (raw_weight_pinned > (releasing_weight_pinned + demoting_weight_pinned)
             ? (raw_weight_pinned - releasing_weight_pinned - demoting_weight_pinned)
             : 0) +
        retiring_weight_pinned;
    weight_pageable_bytes =
        (raw_weight_pageable > releasing_weight_pageable ? (raw_weight_pageable - releasing_weight_pageable) : 0) +
        demoting_weight_pinned + retiring_weight_pageable;
  }
  if (tp.simulate_pools) {
    // Filtering inactive visits or retained high-zone pieces may remove work. Keep the
    // capacity already charged by the walk, unless there is no staging left at all.
    const size_t largest = tp.lists.largest_stage();
    if (!largest) tp.lists.stage_ring_bytes = 0;
    const size_t stage_ring_bytes = tp.lists.stage_ring_bytes;
    if (largest > stage_ring_bytes || host_peak > std::numeric_limits<size_t>::max() - weight_pinned_bytes ||
        stage_ring_bytes > std::numeric_limits<size_t>::max() - weight_pinned_bytes - host_peak)
      throw std::invalid_argument("paged: invalid staging ring capacity");
    tp.sim_stage_ring_bytes = stage_ring_bytes;
    tp.sim_host_peak = host_peak;
    const size_t host_total_need = weight_pinned_bytes + host_peak + stage_ring_bytes;
    const size_t pageable_total_need = weight_pageable_bytes + pageable_peak;
    const size_t host_cap = rt.host_pool_.cap_bytes();
    if (host_cap < std::numeric_limits<size_t>::max() && host_total_need > host_cap) {
      const int step = host_peak_step >= 0 ? host_peak_step : int(tp.lists.steps.size()) - 1;
      throw std::out_of_range("paged PagedRuntime::load_plan: simulated pinned-host peak (" +
                              std::to_string(host_total_need) + " B at step " + std::to_string(step) +
                              ", stage_ring=" + std::to_string(stage_ring_bytes) +
                              " B) exceeds host pool cap (" + std::to_string(host_cap) + " B) by " +
                              std::to_string(host_total_need - host_cap) +
                              " B; the cap is the pinned-RAM budget for write-back backing and staging, so raise it "
                              "or shrink the plan's pinned footprint");
    }
    const size_t pageable_cap = rt.pageable_pool_.cap_bytes();
    if (pageable_cap < std::numeric_limits<size_t>::max() && pageable_total_need > pageable_cap) {
      throw std::out_of_range("paged PagedRuntime::load_plan: simulated pageable-host peak (" +
                              std::to_string(pageable_total_need) + " B) exceeds pageable pool cap (" +
                              std::to_string(pageable_cap) + " B) by " +
                              std::to_string(pageable_total_need - pageable_cap) + " B");
    }
  }
  return tp;
}

}  // namespace flyx::cuda::paged
