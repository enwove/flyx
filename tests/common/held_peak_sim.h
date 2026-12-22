// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The device bytes a flattened pass plan holds, simulated piece by piece: a second computation of
// WalkResult::held_peak_bytes from what the backend is given rather than from the walk's own books.
#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "core/plan/manifest_objects.h"
#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"

namespace flyx::test {

// The granule-rounded peak (resident pins + the one pre-mapped transient arena + active lent pieces + any workspace
// outside the arena).  A decode plan leaves out every piece of an object lives_in_decode_seq_allocation() names, as
// PagedRuntime does.
inline uint64_t simulate_flat_plan_held_peak(const flyx_res_pass_plan& plan, bool is_decode,
                                             uint32_t active_classes_mask, uint64_t granule_bytes,
                                             uint64_t existing_arena_mapped_bytes = 0, int* peak_step_out = nullptr) {
  if (peak_step_out) *peak_step_out = 0;
  if (active_classes_mask == 0) return 0;
  const uint64_t gran = granule_bytes > 0 ? granule_bytes : plan::kLegacyVmmGranuleBytes;
  auto round_up_g = [&](uint64_t b) { return plan::ceil_granules(b, gran) * gran; };
  auto obj_active = [&](int32_t obj_idx) -> bool {
    if (obj_idx < 0 || uint32_t(obj_idx) >= plan.n_objects) return false;
    const int32_t k = plan.objects[obj_idx].kind;
    return k >= 0 && k < 32 && (active_classes_mask & (1u << uint32_t(k))) != 0u;
  };
  const bool ws_active = (active_classes_mask & plan::kWorkspaceClassBit) != 0u;

  uint64_t active_arena_end =
      !is_decode && plan.carried_prefill_bytes ? plan.stream_arena_offset + plan.carried_prefill_bytes : 0;
  auto scan_piece = [&](const flyx_res_piece& p) {
    if (p.bytes > 0 && obj_active(p.object) && p.arena_offset != FLYX_RES_NO_ARENA_OFFSET) {
      active_arena_end = std::max(active_arena_end, p.arena_offset + p.bytes);
    }
  };
  for (uint32_t i = 0; i < plan.n_pull_before_first; ++i) scan_piece(plan.pull_before_first[i]);
  for (uint32_t i = 0; i < plan.n_steps; ++i) {
    const auto& st = plan.steps[i];
    if (ws_active && st.workspace_bytes > 0 && st.workspace_arena_offset != FLYX_RES_NO_ARENA_OFFSET) {
      active_arena_end = std::max(active_arena_end, st.workspace_arena_offset + st.workspace_bytes);
    }
    for (uint32_t k = 0; k < st.pull_count; ++k) scan_piece(plan.pieces[st.pull_offset + k]);
    for (uint32_t k = 0; k < st.alloc_count; ++k) scan_piece(plan.pieces[st.alloc_offset + k]);
    for (uint32_t k = 0; k < st.release_count; ++k) scan_piece(plan.pieces[st.release_offset + k]);
  }
  const uint64_t needed_arena_bytes = active_arena_end > 0 ? plan.stream_arena_offset + plan.stream_arena_bytes : 0;
  const bool release_arena_for_decode = (is_decode && needed_arena_bytes == 0);
  const uint64_t arena_mapped_target =
      release_arena_for_decode
          ? 0
          : (needed_arena_bytes > 0 ? std::max(existing_arena_mapped_bytes, round_up_g(needed_arena_bytes))
                                    : existing_arena_mapped_bytes);

  uint64_t cur_dev_bytes = 0;
  uint64_t peak_dev_bytes = 0;
  int peak_step = 0;
  std::unordered_map<int32_t, std::vector<uint32_t>> sim_refs;
  // PagedRuntime skips these for every piece of a decode plan, resident pins included.
  auto skip_decode_seq_object = [&](int32_t obj_idx) {
    if (!is_decode || obj_idx < 0 || uint32_t(obj_idx) >= plan.n_objects) return false;
    const flyx_res_object& fo = plan.objects[obj_idx];
    return plan::lives_in_decode_seq_allocation(interfaces::ObjectKind(fo.kind), interfaces::OwnerKind(fo.owner_kind));
  };
  auto sim_add = [&](int32_t obj_idx, uint64_t offset, uint64_t bytes, uint64_t arena_off) {
    if (bytes == 0 || !obj_active(obj_idx) || arena_off != FLYX_RES_NO_ARENA_OFFSET) return;
    if (skip_decode_seq_object(obj_idx)) return;
    auto& refs = sim_refs[obj_idx];
    const uint64_t g0 = offset / gran;
    const uint64_t g1 = (offset + bytes + gran - 1) / gran;
    if (refs.size() < g1) refs.resize(size_t(g1), 0);
    for (uint64_t g = g0; g < g1; ++g) {
      if (refs[size_t(g)]++ == 0) cur_dev_bytes += gran;
    }
  };
  auto sim_sub = [&](int32_t obj_idx, uint64_t offset, uint64_t bytes, uint64_t arena_off) {
    if (bytes == 0 || !obj_active(obj_idx) || arena_off != FLYX_RES_NO_ARENA_OFFSET) return;
    if (skip_decode_seq_object(obj_idx)) return;
    auto& refs = sim_refs[obj_idx];
    const uint64_t g0 = offset / gran;
    const uint64_t g1 = (offset + bytes + gran - 1) / gran;
    for (uint64_t g = g0; g < g1 && g < refs.size(); ++g) {
      if (refs[size_t(g)] > 0 && --refs[size_t(g)] == 0) cur_dev_bytes -= gran;
    }
  };
  auto consider_peak = [&](int step, uint64_t ws_bytes) {
    const uint64_t total = cur_dev_bytes + arena_mapped_target + ws_bytes;
    if (total > peak_dev_bytes) {
      peak_dev_bytes = total;
      peak_step = step;
    }
  };

  std::unordered_map<int32_t, std::vector<flyx_res_piece>> res_spans_by_obj;
  if (plan.resident_spans && plan.n_resident_spans > 0) {
    for (uint32_t i = 0; i < plan.n_resident_spans; ++i) {
      const auto& sp = plan.resident_spans[i];
      if (sp.bytes > 0) res_spans_by_obj[sp.object].push_back(sp);
    }
  }
  for (uint32_t i = 0; i < plan.n_objects; ++i) {
    const auto& fo = plan.objects[i];
    if (fo.resident != 0 && fo.bytes > 0) {
      const auto it = res_spans_by_obj.find(int32_t(i));
      if (it != res_spans_by_obj.end()) {
        for (const auto& sp : it->second) sim_add(int32_t(i), sp.offset, sp.bytes, FLYX_RES_NO_ARENA_OFFSET);
      } else {
        sim_add(int32_t(i), 0, fo.bytes, FLYX_RES_NO_ARENA_OFFSET);
      }
    }
  }
  for (uint32_t i = 0; i < plan.n_pull_before_first; ++i) {
    const auto& p = plan.pull_before_first[i];
    sim_add(p.object, p.offset, p.bytes, p.arena_offset);
  }
  consider_peak(0, 0);
  for (uint32_t si = 0; si < plan.n_steps; ++si) {
    const auto& st = plan.steps[si];
    const uint64_t cur_ws_bytes =
        (ws_active && st.workspace_bytes > 0 && st.workspace_arena_offset == FLYX_RES_NO_ARENA_OFFSET)
            ? round_up_g(st.workspace_bytes)
            : 0;
    for (uint32_t k = 0; k < st.alloc_count; ++k) {
      const auto& p = plan.pieces[st.alloc_offset + k];
      sim_add(p.object, p.offset, p.bytes, p.arena_offset);
    }
    for (uint32_t k = 0; k < st.pull_count; ++k) {
      const auto& p = plan.pieces[st.pull_offset + k];
      sim_add(p.object, p.offset, p.bytes, p.arena_offset);
    }
    consider_peak(int(si), cur_ws_bytes);
    for (uint32_t k = 0; k < st.release_count; ++k) {
      const auto& p = plan.pieces[st.release_offset + k];
      sim_sub(p.object, p.offset, p.bytes, p.arena_offset);
    }
  }
  if (peak_step_out) *peak_step_out = peak_step;
  return peak_dev_bytes;
}

}  // namespace flyx::test
