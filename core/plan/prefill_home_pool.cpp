// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode pool under a prompt's arena: what the prompt's plan moves of it, and fewer residents where that moves
// less.
#include <algorithm>
#include <unordered_set>
#include <utility>

#include "core/plan/manifest_objects.h"
#include "core/plan/plan_contents.h"
#include "core/plan/prefill_layout.h"
#include "core/plan/request_walk.h"
#include "core/plan/stream_arena.h"
#include "core/plan/walk_index.h"

namespace flyx::plan {

using interfaces::ManifestRequest;
using interfaces::ObjectKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

uint64_t min_device_budget(uint64_t prefill_device_bytes, const std::optional<PrefillBudgets>& decode_budgets) {
  if (!decode_budgets || decode_budgets->device_bytes == 0) return prefill_device_bytes;
  return prefill_device_bytes == 0 ? decode_budgets->device_bytes
                                   : std::min(prefill_device_bytes, decode_budgets->device_bytes);
}

uint64_t effective_pool_granule(const RuntimeStateSnapshot& st) {
  const uint64_t g = held_granule_of(st);
  return g > 0 ? g : kLegacyVmmGranuleBytes;
}

bool in_packed_pool(const WalkPlan& wp, const ResourceObject& o, uint32_t kind_mask) {
  return o.id >= 0 && size_t(o.id) < wp.keep.size() && wp.keep[size_t(o.id)] == Keep::resident && o.bytes &&
         is_weight_object_kind(o.kind) && uint32_t(o.kind) < 32 && (kind_mask & (1u << uint32_t(o.kind)));
}

uint64_t packed_pool_ceiling(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& wr, uint64_t dev_budget,
                             uint32_t kind_mask, uint64_t granule) {
  if (dev_budget == 0) return 0;
  const uint64_t g = granule > 0 ? granule : kLegacyVmmGranuleBytes;
  const uint64_t need = walk_held_vram(wr);
  const uint64_t left = need < dev_budget ? dev_budget - need : 0;
  uint64_t pool = wr.stream_arena_bytes;
  for (const ResourceObject& o : m.objects)
    if (in_packed_pool(wp, o, kind_mask)) pool += align_pool_slot(o.bytes);
  return ceil_granules(pool, g) * g + (left / g) * g;
}

HomePool::HomePool(const PrefillTask& t) : t_(t), manifest_(t.home.manifest.get()) {
  const std::vector<Keep>& keep = t.home.walk_plan.keep;
  if (!manifest_ || keep.size() != manifest_->objects.size()) return;
  const BoundPool* bound = t.req.state.decode_pool.get();
  if (bound && !bound->slots.empty()) {
    bound_pool_on(*manifest_, *bound, &slots_, &taken_);
    end_bytes_ = taken_.end_bytes;
  } else {
    PoolLayoutRequest residents;
    for (const ResourceObject& o : manifest_->objects) {
      if (keep[size_t(o.id)] != Keep::resident || o.bytes == 0 || !is_weight_object_kind(o.kind)) continue;
      if (t.session_resident(o)) continue;
      residents.objects.push_back(o.id);
      end_bytes_ += align_pool_slot(o.bytes);
    }
    slots_ = taken_ = build_pool_layout(*manifest_, residents);
  }
  offset_.assign(manifest_->objects.size(), UINT64_MAX);
  for (const PoolSlotLayout& s : slots_.slots)
    if (s.object_id >= 0 && size_t(s.object_id) < offset_.size()) offset_[size_t(s.object_id)] = s.offset;
  sources_ = t.moves.codes(*manifest_);
}

uint8_t HomePool::source_of(int object) const {
  return object >= 0 && size_t(object) < sources_.size() ? sources_[size_t(object)] : kMoveInUnknown;
}

const ResourceObject* HomePool::weight_in(const PoolSlotLayout& s) const {
  return s.object_id >= 0 && size_t(s.object_id) < manifest_->objects.size() ? &manifest_->objects[size_t(s.object_id)]
                                                                            : nullptr;
}

HomePool::Residents HomePool::residents_of(const ResourceManifest& m, const WalkPlan& wp) {
  Residents r;
  r.kept.assign(manifest_->objects.size(), 0);
  r.pool.objects.reserve(slots_.slots.size());
  const std::unordered_map<uint64_t, size_t> by_key = weight_index_by_key(m);
  for (const PoolSlotLayout& s : slots_.slots) {
    const ResourceObject* o = weight_in(s);
    if (!o) continue;
    const auto it = by_key.find(object_key_of(*o));
    if (it == by_key.end() || it->second >= wp.keep.size() || wp.keep[it->second] != Keep::resident) continue;
    r.kept[size_t(s.object_id)] = 1;
    r.pool.objects.push_back(s.object_id);
    r.bytes += align_pool_slot(s.bytes);
  }
  if (by_key_.empty()) by_key_ = weight_index_by_key(*manifest_);
  for (const ResourceObject& o : m.objects) {
    if (!is_weight_object_kind(o.kind) || o.bytes == 0 || size_t(o.id) >= wp.keep.size() ||
        wp.keep[size_t(o.id)] != Keep::resident || t_.session_resident(o))
      continue;
    const auto it = by_key_.find(object_key_of(o));
    if (it == by_key_.end() || it->second >= offset_.size() || offset_[it->second] != UINT64_MAX) continue;
    r.pool.objects.push_back(int(it->second));
    r.added_bytes += align_pool_slot(o.bytes);
  }
  r.bytes += r.added_bytes;
  return r;
}

uint64_t HomePool::roomy_end(const Residents& r, uint64_t arena_bytes, uint64_t granule, uint64_t ceiling) const {
  const uint64_t end = std::max(slots_.end_bytes, taken_.end_bytes);
  const uint64_t floor = align_pool_slot(arena_bytes);
  uint64_t displaced = r.added_bytes, freed = 0;
  for (const PoolSlotLayout& s : slots_.slots) {
    const uint64_t bytes = align_pool_slot(s.bytes);
    const bool stays = s.object_id >= 0 && size_t(s.object_id) < r.kept.size() && r.kept[size_t(s.object_id)] != 0;
    if (s.offset < floor) {
      if (stays) displaced += bytes;
    } else if (!stays) {
      freed += bytes;
    }
  }
  uint64_t roomy = std::max(end, floor + r.bytes);
  if (displaced > freed) roomy = std::max(roomy, ceil_granules(end + (displaced - freed), granule) * granule);
  return ceiling > 0 ? std::min(roomy, ceiling) : roomy;
}

double HomePool::repack_ms(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& wr,
                           const PrefillBudgets& budgets) {
  const RuntimeStateSnapshot& st = t_.req.state;
  if (st.weights_on_disk || !holds_any() || !wr.valid || wr.stream_arena_bytes == 0) return 0.0;
  const Residents r = residents_of(m, wp);
  if (r.pool.objects.empty()) return 0.0;
  const uint64_t g = effective_pool_granule(st);
  const uint64_t ceiling = packed_pool_ceiling(m, wp, wr, min_device_budget(budgets.device_bytes, st.decode_budgets),
                                               st.active_classes_mask, g);
  // With a resident added, the publish places no arena beside the slots at all.
  if (r.added_bytes == 0 && prefill_arena_offset(taken_, r.kept, wr.stream_arena_bytes, ceiling)) return 0.0;
  const PoolLayout next = build_prefill_resident_slots(*manifest_, r.pool, wr.stream_arena_bytes, &slots_,
                                                       roomy_end(r, wr.stream_arena_bytes, g, ceiling), ceiling);
  if (!next.valid) return 0.0;
  uint64_t moved_bytes = 0;
  for (const PoolSlotLayout& s : next.slots)
    if (s.object_id >= 0 && size_t(s.object_id) < offset_.size() && offset_[size_t(s.object_id)] != s.offset)
      moved_bytes += s.bytes;
  // A slot that moves is read and written within the device, on the way in and back.
  const double hbm_rate = std::max(t_.req.speeds->gpu_hbm_bytes_per_ms, 1.0);
  return 2.0 * 2.0 * double(moved_bytes) / hbm_rate;
}

// The residents of a plan to give up for the pool's sake, first first: those the pool holds no slot for, which cost the
// decode nothing to give up; then the slots past the ceiling, and any expert group, from the top, which open room for
// the ones the arena reaches; then the rest from the bottom, where the arena lies.
std::vector<size_t> HomePool::eviction_order(const ResourceManifest& m, const WalkPlan& wp, uint64_t ceiling) const {
  std::vector<size_t> order;
  std::vector<uint8_t> queued(m.objects.size(), 0);
  const auto queue = [&](size_t id) {
    if (id >= queued.size() || queued[id] || id >= wp.keep.size() || wp.keep[id] != Keep::resident) return;
    queued[id] = 1;
    order.push_back(id);
  };
  std::unordered_set<uint64_t> held;
  held.reserve(slots_.slots.size());
  for (const PoolSlotLayout& s : slots_.slots)
    if (const ResourceObject* o = weight_in(s)) held.insert(object_key_of(*o));
  for (const ResourceObject& o : m.objects)
    if (is_weight_object_kind(o.kind) && o.bytes && !t_.session_resident(o) && !held.count(object_key_of(o)))
      queue(size_t(o.id));

  const std::unordered_map<uint64_t, size_t> by_key = weight_index_by_key(m);
  const auto queue_slot = [&](const PoolSlotLayout& s, bool top_only) {
    const ResourceObject* o = weight_in(s);
    if (!o || t_.session_resident(*o)) return;
    if (top_only && s.offset + align_pool_slot(s.bytes) <= ceiling && o->kind != ObjectKind::expert_group) return;
    if (const auto it = by_key.find(object_key_of(*o)); it != by_key.end()) queue(it->second);
  };
  for (auto s = slots_.slots.rbegin(); s != slots_.slots.rend(); ++s) queue_slot(*s, /*top_only=*/true);
  for (const PoolSlotLayout& s : slots_.slots) queue_slot(s, /*top_only=*/false);
  return order;
}

std::optional<HomePool::Sparing> HomePool::cheapest_eviction(const ResourceManifest& m, const WalkPlan& from,
                                                             const std::vector<size_t>& order,
                                                             const WalkOptions& options, const PrefillBudgets& budgets,
                                                             double repack_now_ms) {
  constexpr int kTrials = 3;
  constexpr double kGainMs = 4.0;  // a trial must spare more than this over the last best, and is enough at this little
  std::optional<Sparing> best;
  double best_ms = repack_now_ms;
  WalkPlan wp = from;
  const WalkIndex index(m);
  uint64_t evicted_bytes = 0, trial_bytes = uint64_t{128} << 20;  // 128 MiB, then three times as much each
  int trials = 0;
  for (size_t i = 0; i < order.size() && trials < kTrials; ++i) {
    const size_t id = order[i];
    const bool pageable = id < wp.host_pageable.size() && wp.host_pageable[id] != 0;
    wp.keep[id] = Keep::streamed;
    if (id < wp.ownership.size()) wp.ownership[id] = OwnershipPolicy::keep_host_for_streaming;
    if (id < wp.host_tier.size()) wp.host_tier[id] = int8_t(pageable ? FLYX_RES_HOST_PAGEABLE : FLYX_RES_HOST_PINNED);
    if (pageable && wp.stage_ahead == 0) wp.stage_ahead = 2;
    evicted_bytes += m.objects[id].bytes;
    if (evicted_bytes < trial_bytes && i + 1 < order.size()) continue;
    trial_bytes = std::max(evicted_bytes * 3u, trial_bytes * 3u);
    ++trials;
    WalkResult wr = walk(index, wp, options);
    if (!wr.valid) break;
    const double ms = repack_ms(m, wp, wr, budgets);
    if (ms + kGainMs < best_ms) {
      best_ms = ms;
      best = Sparing{wp, std::move(wr), ms};
      if (ms <= kGainMs) break;
    }
  }
  return best;
}

void HomePool::spare_repack(const std::shared_ptr<const ResourceManifest>& manifest, const ManifestRequest& request,
                            ResidencySolverResult* solved) {
  const RuntimeStateSnapshot& st = t_.req.state;
  if (st.weights_on_disk || !holds_any()) return;
  const ResourceManifest& m = *manifest;
  const PrefillBudgets budgets = t_.budgets_or_state(solved->hand_plan.shape);
  const double now_ms = repack_ms(m, solved->walk_plan, solved->walk_result, budgets);
  constexpr double kWorthSparingMs = 8.0;  // less is not worth the walks and the quote below
  if (now_ms <= kWorthSparingMs) return;
  const uint64_t g = effective_pool_granule(st);
  const uint64_t device = min_device_budget(budgets.device_bytes, st.decode_budgets);
  const uint64_t ceiling = device > 0 ? packed_pool_ceiling(m, solved->walk_plan, solved->walk_result, device,
                                                            st.active_classes_mask, g)
                                      : UINT64_MAX;
  WalkOptions options = state_walk_options(st, 0, budgets.carried_prefill_bytes);
  options.held_granule_bytes = g;
  std::optional<Sparing> best = cheapest_eviction(m, solved->walk_plan, eviction_order(m, solved->walk_plan, ceiling),
                                                  options, budgets, now_ms);
  if (!best) return;

  UnifiedPlan spared;  // what a quote reads of a plan
  spared.ok = true;
  spared.phase = 0;
  spared.shape = solved->hand_plan.shape;
  spared.walk_plan = best->walk_plan;
  spared.walk_result = best->walk_result;
  spared.manifest = manifest;
  spared.manifest_req = request;
  stamp_walk_contract(&spared, options, best->walk_result.carried_prefill_bytes);
  populate_key_sets(m, best->walk_plan, &spared);
  PrefillQuote quote = t_.pricer.quote(spared, manifest, &request);
  const double solved_ms = solved->prefill_quote->keys.total_ms + now_ms;
  if (!quote.feasible || !(quote.keys.total_ms + best->repack_ms + 1e-6 < solved_ms)) return;
  solved->walk_plan = std::move(best->walk_plan);
  solved->walk_result = std::move(best->walk_result);
  solved->prefill_quote = std::make_shared<const PrefillQuote>(std::move(quote));
}

}  // namespace flyx::plan
