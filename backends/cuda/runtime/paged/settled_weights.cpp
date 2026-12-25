// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/settled_weights.h"

#include "backends/cuda/runtime/paged/plan_translate.h"

#include <algorithm>
#include <limits>

namespace flyx::cuda::paged {

void SettledWeights::clear() noexcept {
  weights_.clear();
  index_of_tid_.clear();
  slots_.clear();
}

void SettledWeights::set(std::vector<Weight> weights) {
  clear();
  slots_.reserve(weights.size());
  for (size_t i = 0; i < weights.size(); ++i) {
    const Weight& w = weights[i];
    if (size_t(w.tid) >= index_of_tid_.size()) index_of_tid_.resize(size_t(w.tid) + 1u, -1);
    index_of_tid_[size_t(w.tid)] = int32_t(i);
    slots_.push_back({w.pool_offset, w.pool_offset + w.bytes});
  }
  std::sort(slots_.begin(), slots_.end());
  weights_ = std::move(weights);
}

const SettledWeights::Weight* SettledWeights::find(uint64_t key, const ObjectTable& table, size_t* cursor) const {
  if (*cursor >= weights_.size() || weights_[*cursor].key != key) {
    const int tid = table.find_by_key(key);
    if (tid < 0 || size_t(tid) >= index_of_tid_.size() || index_of_tid_[size_t(tid)] < 0) return nullptr;
    *cursor = size_t(index_of_tid_[size_t(tid)]);
  }
  return &weights_[(*cursor)++];
}

bool SettledWeights::match(const PlanInput& plan, const ObjectTable& table, StayingWeights* out) const {
  if (weights_.empty() || (plan.phase != 0u && plan.phase != 1u) || !plan.objects || !plan.resident) return false;
  const uint32_t n = plan.n_objects;
  StayingWeights stay;
  stay.manifest_to_table.assign(n, -1);
  std::vector<int32_t> weight_of(n, -1);              // by object id: its place in weights_
  std::vector<uint8_t> found(weights_.size(), 0);  // 1: the plan names it; 2: and its slot
  size_t cursor = 0, named = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const flyx_res_object& fo = plan.objects[i];
    if (fo.id != int32_t(i) || fo.kind < 0 || fo.kind > kMaxObjectClass) return false;
    const uint64_t key = fo.key ? fo.key : fallback_object_key(fo);
    if (!is_weight_object_class(ObjectClass(fo.kind))) {
      const int tid = table.find_by_key(key);
      if (tid >= 0 && is_weight_object_class(table.get(tid).kind)) return false;
      stay.objects.push_back(fo);
      continue;
    }
    const Weight* const known = find(key, table, &cursor);
    if (!known) return false;
    const Weight& w = *known;
    const size_t wi = cursor - 1;
    if (found[wi] != 0 || fo.kind != w.kind || fo.bytes != w.bytes || fo.max_bytes > w.va_bytes ||
        fo.resident == 0 || fo.keep != FLYX_RES_KEEP_RESIDENT || fo.compute_target != w.compute_target) {
      return false;
    }
    // The whole publish refuses these (plan_translate.cpp): a tier out of range, CPU compute from pageable memory.
    if (fo.host_tier < FLYX_RES_HOST_UNSPECIFIED || fo.host_tier > FLYX_RES_HOST_PAGEABLE ||
        (fo.compute_target == FLYX_RES_COMPUTE_CPU && fo.host_tier == FLYX_RES_HOST_PAGEABLE)) {
      return false;
    }
    if (w.live_host_tier != kLiveHostNone &&
        ((fo.release_source_on_move != 0 && !w.keeps_host_copy) ||
         (w.live_host_tier == kLiveHostPinned && fo.host_tier == FLYX_RES_HOST_PAGEABLE))) {
      return false;
    }
    found[wi] = 1;
    weight_of[i] = int32_t(wi);
    stay.manifest_to_table[i] = w.tid;
    ++named;
  }
  if (plan.phase == 1u && named != weights_.size()) return false;

  size_t slotted = 0;
  for (uint32_t i = 0; i < plan.n_resident; ++i) {
    const flyx_res_slot& slot = plan.resident[i];
    if (slot.object < 0 || uint32_t(slot.object) >= n) return false;
    const int32_t wi = weight_of[size_t(slot.object)];
    if (wi < 0) {
      if (slot.pool_offset != FLYX_RES_FIXED_VA) return false;
      stay.slots.push_back(slot);
      continue;
    }
    const Weight& w = weights_[size_t(wi)];
    if (found[size_t(wi)] != 1 || slot.pool_offset != w.pool_offset || slot.bytes != w.bytes) return false;
    found[size_t(wi)] = 2;
    ++slotted;
    stay.pool_end = std::max(stay.pool_end, size_t(w.pool_offset + w.bytes));
  }
  if (slotted != named) return false;

  auto names_weight = [&](int32_t object) {
    return object >= 0 && uint32_t(object) < n && weight_of[size_t(object)] >= 0;
  };
  auto any_weight_piece = [&](const flyx_res_piece* pieces, uint32_t count) {
    return pieces &&
           std::any_of(pieces, pieces + count, [&](const flyx_res_piece& p) { return names_weight(p.object); });
  };
  if (any_weight_piece(plan.pieces, plan.n_pieces) ||
      any_weight_piece(plan.pull_before_first, plan.n_pull_before_first) ||
      any_weight_piece(plan.stage_before_first, plan.n_stage_before_first) ||
      any_weight_piece(plan.resident_spans, plan.n_resident_spans)) {
    return false;
  }
  if (plan.clobbers && std::any_of(plan.clobbers, plan.clobbers + plan.n_clobbers,
                                   [&](const flyx_res_clobber& c) { return names_weight(c.object); })) {
    return false;
  }
  if (plan.phase == 0u && plan.stream_arena_bytes > 0) {
    const uint64_t lo = plan.stream_arena_offset;
    if (lo > std::numeric_limits<uint64_t>::max() - plan.stream_arena_bytes) return false;
    const uint64_t hi = lo + plan.stream_arena_bytes;
    const auto it = std::upper_bound(slots_.begin(), slots_.end(), lo,
                                     [](uint64_t at, const std::pair<uint64_t, uint64_t>& s) { return at < s.second; });
    if (it != slots_.end() && it->first < hi) return false;
  }
  *out = std::move(stay);
  return true;
}

}  // namespace flyx::cuda::paged
