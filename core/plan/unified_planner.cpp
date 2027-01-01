// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/unified_planner.h"

#include <algorithm>
#include <cstring>
#include <tuple>
#include <unordered_set>
#include <utility>

#include "core/plan/decode_layout.h"
#include "core/plan/host_tier_allocator.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/move_in_source.h"
#include "core/plan/plan_contents.h"
#include "core/plan/prefill_layout.h"
#include "core/plan/prefill_pricer.h"
#include "core/plan/request_walk.h"
#include "core/plan/walk_projection.h"

namespace flyx::plan {
namespace {

using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ObjectKind;
using interfaces::ObjectLocation;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

// The decode request of the rounds after `req`'s work on a bound layout of K/V indexing `indexed`: its widest round at
// the bucket its context ends in.
ManifestRequest bound_round_request(const PlanRequest& req, bool indexed) {
  const int64_t end = req.work.post_ctx();
  const int64_t cap = std::max<int64_t>({req.work.max_ctx, end, 1});
  const int width = std::max(1, 1 + req.work.round_width);
  return decode_request(req, width, cap, req.work.decode_bucket_end(end, cap), indexed);
}

// Whether decode layout `d`'s walk fits the budgets `req` holds a decode layout to (its decode budgets, else its
// budgets), the device's with the graph room it was lent as far as the sessions' room still lends it.
bool fits_decode_budgets(const UnifiedPlan& d, const PlanRequest& req) {
  const auto b = req.state.decode_budgets.value_or(req.state.budgets);
  const auto& wr = d.walk_result;
  const uint64_t lent = std::min(d.lent_graph_bytes, req.state.graph_room.lent(round_graph_bits(d)));
  return fits_device(walk_device_need(wr), b.device_bytes, lent) && b.pinned_cap().holds(wr.host_peak_bytes) &&
         !(b.ram_bytes && wr.host_peak_bytes + wr.private_pageable_bytes > b.ram_bytes);
}

bool same_shape(const HandPlanShape& a, const HandPlanShape& b) {
  return a.rows == b.rows && a.order == b.order && a.sub_rows == b.sub_rows && a.pass_rows == b.pass_rows;
}

bool rebind_session_objects(ResourceManifest* m, uint64_t session_id) {
  bool session_weight = false;
  for (ResourceObject& o : m->objects) {
    if (o.scope != interfaces::ObjectScope::session) continue;
    session_weight = session_weight || is_weight_object_kind(o.kind);
    o.session_id = session_id;
    o.key = interfaces::scoped_object_key(o.kind, o.owner, o.part, o.scope, session_id);
  }
  return session_weight;
}

// A rate (or a time per unit) as a log-scale bucket in decode layout's cache key: 8 to the octave (steps of ~9%), so the same
// value written again with float noise keeps its bucket while a real change moves it.  Unset (<= 0, NaN, infinite)
// has its own bucket, INT32_MIN.
int32_t decode_rate_bucket(double v) {
  if (!(v > 0.0) || !std::isfinite(v)) return INT32_MIN;
  return int32_t(std::lround(std::log2(v) * 8.0));
}

// A rate online calibration moves (HardwareSpeeds::ingest), at its value at the last version bump: between bumps only
// its anchor holds still.  Before the first sample there is no anchor, and the rate itself has not moved.
double versioned_rate(double live, double anchor) { return anchor > 0.0 ? anchor : live; }

// Every input of a wide solve that WideCacheKey does not already name (budgets are re-checked on the hit itself, and
// the bound layout is held by the entry).
uint64_t wide_constraints_hash(const PlanRequest& req) {
  const RuntimeStateSnapshot& st = req.state;
  uint64_t h = 14695981039346656037ull;
  h = fnv1a_mix(h, uint64_t(st.host_tiers_fixed) |
                       (uint64_t(st.allow_layer_by_layer) << 2) | (uint64_t(req.work.allow_host_compute) << 3) |
                       (uint64_t(req.work.force_host_compute) << 4) | (uint64_t(st.decode_budgets.has_value()) << 5) |
                       (uint64_t(st.single_copy_experts) << 7) |
                       (uint64_t(st.weights_on_disk) << 8) | (uint64_t(st.pageable_weights_only) << 9));
  h = fnv1a_mix(h, uint64_t(int64_t(st.max_prefill_rows)));
  h = fnv1a_mix(h, uint64_t(int64_t(st.min_shape_rows)));
  h = fnv1a_mix(h, st.held_granule_bytes);
  if (st.decode_budgets) {
    h = fnv1a_mix(h, st.decode_budgets->device_bytes);
    h = fnv1a_mix(h, st.decode_budgets->pinned_bytes);
    h = fnv1a_mix(h, st.decode_budgets->ram_bytes);
  }
  h = fnv1a_mix(h, req.expert_heat ? req.expert_heat->version() : 0ull);
  h = fnv1a_mix(h, req.manifest_revision);
  // decode layout's payback horizons: a wide plan priced toward a decode layout solved under one policy is not served under
  // another, even where both decode layouts hash alike.
  h = fnv1a_mix(h, uint64_t(uint32_t(req.amortization.expert_swap_rounds)));
  h = fnv1a_mix(h, uint64_t(uint32_t(req.amortization.kv_pin_rounds)));
  h = fnv1a_mix(h, uint64_t(uint32_t(req.amortization.kv_switch_rounds)));
  h = fnv1a_mix(h, st.host_tiers_fixed ? st.fixed_host_pageable_keys.hash() : 0ull);
  // The allocator's host-tier facts every pass is projected and priced with (HostTierFacts): a plan priced while other
  // keys were read in place or moved off the device by another phase is never served under the new ones.
  h = fnv1a_mix(h, st.session_pinned_keys.hash());
  h = fnv1a_mix(h, st.other_phase_off_gpu_keys.hash());
  h = fnv1a_mix(h, uint64_t(req.candidate_shapes.size()));
  for (const HandPlanShape& sh : req.candidate_shapes) {
    h = fnv1a_mix(h, uint64_t(int64_t(sh.rows)));
    h = fnv1a_mix(h, uint64_t(int(sh.order)));
    h = fnv1a_mix(h, uint64_t(int64_t(sh.sub_rows)));
    h = fnv1a_mix(h, uint64_t(int64_t(sh.pass_rows)));
  }
  // Either cap can change the result.
  h = fnv1a_mix(h, req.prefill_policy.max_walks);
  h = fnv1a_mix(h, req.prefill_policy.max_stay_passes);
  return h;
}

// Whether the split a plan of `shape` gets (prefill_passes.h) is decided by the work's own inputs alone.  A split that
// needs seq_limits the inputs did not freeze reads them live (PrefillPassLimitsReader) at every bind, and an invalid
// one is refused at the bind: a plan of either is never assumed to repeat.
bool passes_fixed_by_inputs(const WorkBatch& work, const HandPlanShape& shape) {
  if (!work.prefill_passes) return true;
  PrefillPassSplit split;
  std::string err;
  return PrefillPassSplit::make(*work.prefill_passes, shape, PrefillPassLimitsReader{}, &split, &err) ==
         PrefillSplitStatus::ok;
}

// Whether a cached wide plan still answers under `live` budgets: device, pinned and private RAM, the three the solve
// optimizes against (0 = unlimited).  Safety: the plan's own peaks fit `live`.  Optimality: under budgets that only
// shrank or stayed, the cached winner is still the best of a subset of the plans it beat; under one that grew a
// better plan may fit, so growth past `band` (one held granule, the smallest step a held peak takes) re-solves.
// Noise against hits: a live read moves by tens of MiB between calls on paged (WDDM) drivers and host RAM moves with
// every other process, so a grown read misses and pays one solve (milliseconds), where a wider band would serve a
// plan that leaves that room unused for a whole prompt; a shrunken read that still fits keeps the hit.  The entry is
// keyed by exact position and session, so hits are re-prepares of the same rows (a recompute after a refused pass
// or another session's publish), where the budgets moving is the reason to solve again.
bool peaks_serve(uint64_t device_need_bytes, uint64_t pinned_peak_bytes, uint64_t private_ram_bytes,
                 const PrefillBudgets& solved, const PrefillBudgets& live, uint64_t band) {
  auto fits = [](uint64_t need, uint64_t cap) { return cap == 0 || need <= cap; };  // (the device's and the RAM's)
  auto grew = [band](uint64_t was, uint64_t now) {
    if (was == 0) return false;  // solved without a limit: no larger budget exists
    if (now == 0) return true;   // a limit lifted
    return now > was && now - was > band;
  };
  return fits(device_need_bytes, live.device_bytes) && live.pinned_cap().holds(pinned_peak_bytes) &&
         fits(private_ram_bytes, live.ram_bytes) && !grew(solved.device_bytes, live.device_bytes) &&
         !grew(solved.pinned_bytes, live.pinned_bytes) && !grew(solved.ram_bytes, live.ram_bytes);
}

bool wide_entry_serves(const UnifiedPlan& plan, uint64_t private_ram_bytes, const PrefillBudgets& solved,
                       const PrefillBudgets& live, uint64_t band) {
  return peaks_serve(plan.held_peak_bytes, plan.walk_result.host_peak_bytes, private_ram_bytes, solved, live, band);
}

}  // namespace

namespace {

// Rounds exchange experts of the same bytes one for one, whichever layers' they are (the expert cache): each takes the
// decisions of the one it changed places with, so that the device keeps what it holds now (`on_device`).  Where the
// residents of a size are not as many as the plan's, they did not change so, and keep the plan's.
void follow_expert_exchanges(const ResourceManifest& m, const KeySet& on_device, WalkPlan* wp,
                             std::vector<interfaces::ObjectLocation>* locations) {
  struct Moved {
    std::vector<int> out, in;
  };
  std::map<uint64_t, Moved> sizes;
  for (const ResourceObject& o : m.objects) {
    if (o.kind != ObjectKind::expert_group) continue;
    const bool planned = wp->keep[size_t(o.id)] == Keep::resident;
    if (planned == on_device.contains(object_key_of(o))) continue;
    Moved& moved = sizes[o.bytes];
    (planned ? moved.out : moved.in).push_back(o.id);
  }
  const auto exchange = [](auto* decisions, size_t a, size_t b) {
    if (std::max(a, b) < decisions->size()) std::swap((*decisions)[a], (*decisions)[b]);
  };
  for (const auto& [bytes, moved] : sizes) {
    if (moved.out.size() != moved.in.size()) continue;
    for (size_t i = 0; i < moved.out.size(); ++i) {
      const size_t a = size_t(moved.out[i]), b = size_t(moved.in[i]);
      exchange(&wp->keep, a, b);
      exchange(&wp->hold_between_uses, a, b);
      exchange(&wp->host_pageable, a, b);
      exchange(&wp->host_file_backed, a, b);
      exchange(&wp->moves_off_device_in_other_phase, a, b);
      exchange(&wp->compute_target, a, b);
      exchange(&wp->ownership, a, b);
      exchange(&wp->host_tier, a, b);
      exchange(locations, a, b);
    }
  }
}

}  // namespace

UnifiedPlan decode_layout_for_session(const UnifiedPlan& from, std::shared_ptr<const ResourceManifest> target,
                                      const ManifestRequest& target_req, const RuntimeStateSnapshot& state) {
  UnifiedPlan out;
  const auto refused = [&out](const std::string& why) {
    out.error = "decode_layout_for_session: " + why;
    return out;
  };
  if (!from.ok || !from.is_decode_layout || from.phase != 1 || !from.manifest || !target)
    return refused("no decode layout or no manifest");
  if (from.decode_ring_bytes > 0) return refused("the layout carries a decode dense ring");
  // `from`'s manifest with its session's objects named as the target session's: every decision then follows its key.
  ResourceManifest source = *from.manifest;
  if (rebind_session_objects(&source, target_req.session_id)) return refused("a weight in its session's scope");
  const ProjectionIndexMap map = build_projection_index_map(&source, *target);
  WalkPlan held = from.walk_plan;
  std::vector<interfaces::ObjectLocation> locations = from.object_locations;
  follow_expert_exchanges(source, state.prev_decode_resident_keys, &held, &locations);
  WalkSource src;
  src.phase = 1;
  src.walk_plan = &held;
  src.manifest = &source;
  src.layout_hash = from.layout_hash;
  src.shape = from.shape;
  src.hashed_classes_mask = state.active_classes_mask;
  src.kv_indexed = from.kv_indexed;
  // The facts PlanAllocator::prepare binds a decode plan with, so that it binds this walk plan as it is.
  PassProjection proj = project_by_index_map(src, *target, map, from.kv_indexed, host_tier_facts_of(state));
  if (!proj.ok) return refused(proj.error);
  if (proj.missing > 0 || proj.dropped > 0) return refused("an object one manifest has and the other lacks");
  WalkPlan& wp = proj.wp;
  const ResourceManifest& m = *target;
  // Walked as the decode solve walks its candidates (solve_decode_layout).
  WalkOptions wopt = state_walk_options(state, 1);
  wopt.held_granule_bytes = from.walk_granule_bytes;
  wopt.stream_arena_kind_mask = from.walk_arena_mask;
  WalkResult wr = walk(m, wp, wopt);
  if (!wr.valid) return refused(wr.error ? wr.error : "decode walk invalid");
  if (from.pageable_stage_rounds.round_rows > 0)
    wr.pageable_stage_bytes = decode_pageable_stage_bytes(m, wp, from.pageable_stage_rounds);

  out = from;
  out.cache_hit = false;
  out.manifest = std::move(target);
  out.manifest_req = target_req;
  out.held_peak_bytes = wr.held_peak_bytes;
  // Each object where the object of its key is (every target object has one: none missing).
  out.object_locations.assign(m.objects.size(), interfaces::ObjectLocation::streamed);
  for (size_t t = 0; t < m.objects.size(); ++t) {
    const size_t s = map.same_keys ? t : size_t(map.from[t]);
    if (s < locations.size()) out.object_locations[t] = locations[s];
  }
  out.walk_plan = std::move(wp);
  out.walk_result = std::move(wr);
  populate_key_sets(m, out.walk_plan, &out);
  out.layout_hash = compute_plan_layout_hash(m, out.walk_plan, out.shape, out.phase, state.active_classes_mask,
                                             out.kv_indexed);
  // Nothing moves into it: its weights are where the bound layout holds them.
  out.move_in = {};
  out.move_in_ms = 0.0;
  return out;
}

// The keys compare every field; their hashes mix the ones that differ between the plans of one cache.
size_t UnifiedPlanner::DecodeLayoutCacheKeyHash::operator()(const DecodeLayoutCacheKey& k) const noexcept {
  uint64_t h = 14695981039346656037ull;
  for (uint64_t v : {uint64_t(k.ctx_bucket), k.session_id, k.device_budget, k.pinned_budget, k.speeds_version,
                     k.expert_heat_version, k.prev_decode_resident_hash, uint64_t(k.round_width),
                     uint64_t(k.decode_sessions), uint64_t(k.speculation)})
    h = fnv1a_mix(h, v);
  return size_t(h);
}

size_t UnifiedPlanner::WideCacheKeyHash::operator()(const WideCacheKey& k) const noexcept {
  uint64_t h = 14695981039346656037ull;
  for (uint64_t v : {uint64_t(k.rows), uint64_t(k.pos_begin), k.session_id, k.home_hash, k.constraints_hash,
                     k.price_revision, uint64_t(k.passes.begin), uint64_t(k.passes.end), uint64_t(k.speculation)})
    h = fnv1a_mix(h, v);
  return size_t(h);
}

void UnifiedPlanner::clear_cache() {
  decode_layout_cache_.clear();
  settled_.clear();
  last_decode_.reset();
  kept_ = {};
  anchors_ = {};
  wide_cache_.clear();
  kv_geometries_.clear();
}

UnifiedPlanner::DecodeLayoutCacheKey UnifiedPlanner::decode_key(const PlanRequest& req, int64_t post_ctx,
                                                                uint64_t previous_hash) {
  const int64_t alloc_ctx = std::max<int64_t>({post_ctx, req.work.max_ctx, 1});
  const int64_t active_ctx = std::clamp<int64_t>(post_ctx, 1, alloc_ctx);
  const int64_t bucket_end = req.work.decode_bucket_end(active_ctx, alloc_ctx);
  const auto home_b = req.state.decode_budgets.value_or(req.state.budgets);
  const auto& amort = req.amortization;
  const uint8_t force_mode = req.work.force_kv_indexed.has_value() ? (*req.work.force_kv_indexed ? 2u : 1u) : 0u;
  DecodeLayoutCacheKey ckey;
  ckey.ctx_bucket = bucket_end;
  ckey.max_ctx = alloc_ctx;
  ckey.device_budget = home_b.device_bytes;
  ckey.pinned_budget = home_b.pinned_bytes;
  ckey.ram_budget = home_b.ram_bytes;
  {
    // Every rate the solve below reads, a scalar each (no table is hashed per round).  The first five are the ones
    // HardwareSpeeds::ingest moves, read at their versioned value; the rest change only when a probe writes them.
    static const HardwareSpeeds kNoSpeeds{};
    const HardwareSpeeds& sp = req.speeds ? *req.speeds : kNoSpeeds;
    const VmmCostModel sp_vmm = sp.vmm.value_or(VmmCostModel{});
    const double rates[] = {
        versioned_rate(sp.pcie_h2d_bytes_per_ms, sp.version_anchor_h2d),
        versioned_rate(sp.pcie_d2h_bytes_per_ms, sp.version_anchor_d2h),
        versioned_rate(sp.stage_bytes_per_ms, sp.version_anchor_stage),
        versioned_rate(sp.gpu_hbm_bytes_per_ms, sp.version_anchor_hbm),
        versioned_rate(sp.gpu_compute_flops_per_ms, sp.version_anchor_compute),
        sp.decode_copy_bytes_per_ms,
        sp.host_read_bytes_per_ms,
        sp.cpu_cold_bytes_per_ms,
        sp.cpu_cold_flops_per_ms,
        sp.gpu_attn_flops_per_ms,
        sp.gpu_launch_overhead_ms,
        sp.kv_index_scan_overhead_ms,
        sp.gather_overhead_ms,
        sp.gather_save_per_cold_ms,
        sp_vmm.map_ms_per_granule,
        sp_vmm.unmap_ms_per_granule,
        sp_vmm.access_ms_per_granule,
    };
    static_assert(std::size(rates) == DecodeLayoutCacheKey::kRateCount);
    for (size_t i = 0; i < DecodeLayoutCacheKey::kRateCount; ++i) ckey.rates[i] = decode_rate_bucket(rates[i]);
    ckey.has_speeds = req.speeds != nullptr;
    ckey.speeds_valid = sp.valid();
    ckey.cpu_backend = sp.is_cpu_backend;
    ckey.cpu_cold_bit_exact = sp.cpu_cold_bit_exact_with_gpu;
    ckey.cache_split_measured = sp.cache_split_measured;
    ckey.cold_worker_threads = sp.cold_worker_threads;
    ckey.speeds_version = req.speeds ? sp.version : 0;
    ckey.speeds_vmm_granule = sp_vmm.granule_bytes;
    ckey.held_granule = req.state.held_granule_bytes;
  }
  ckey.amortization = amort;
  ckey.active_classes_mask = req.state.active_classes_mask;
  ckey.session_id = req.work.session_id;
  ckey.kv_geometry = kv_geometries_.key_of(request_kv_geometry(req));
  ckey.kv_price = kv_geometry_price_of(request_kv_geometry(req).get());
  ckey.kv_format = req.work.kv_format;
  ckey.kv_draft = req.work.kv_draft;
  ckey.force_kv_indexed_mode = force_mode;
  ckey.prev_kv_indexed = req.state.active_kv_indexed;
  ckey.speculation = req.work.speculation;
  ckey.draft_share = req.work.draft_share;
  ckey.draft_steps = req.work.draft_steps;
  ckey.context_read_rows = req.work.context_read_rows;
  ckey.allow_host_compute = req.work.allow_host_compute;
  ckey.force_host_compute = req.work.force_host_compute;
  ckey.host_tiers_fixed = req.state.host_tiers_fixed;
  ckey.pageable_weights_only = req.state.pageable_weights_only;
  ckey.single_copy_experts = req.state.single_copy_experts;
  ckey.decode_streamed_weights = req.state.decode_streamed_weights;
  ckey.decode_stream_all = req.state.decode_stream_all;
  ckey.expert_cache = req.state.expert_cache;
  for (const int layer : req.state.expert_cache_layers) {
    if (!ckey.expert_cache_layers_hash) ckey.expert_cache_layers_hash = 14695981039346656037ull;
    ckey.expert_cache_layers_hash = fnv1a_mix(ckey.expert_cache_layers_hash, uint64_t(uint32_t(layer)));
  }
  ckey.decode_experts = req.state.decode_experts;
  ckey.decode_sessions = std::max(1, req.state.decode_sessions);
  ckey.graph_own = req.state.graph_room.own;
  ckey.graph_batch = req.state.graph_room.batch;
  ckey.graph_own_taken = req.state.graph_room.own_taken;
  ckey.graph_batch_taken = req.state.graph_room.batch_taken;
  {
    uint64_t h = req.dense_cpu_fits.empty() ? 0 : 14695981039346656037ull;
    for (const DenseCpuFit& f : req.dense_cpu_fits) {
      h = fnv1a_mix(h, uint64_t(uint32_t(f.physical_layer)));
      h = fnv1a_mix(h, f.mlp_bytes);
      uint64_t fl = 0;
      static_assert(sizeof(fl) == sizeof(f.mlp_flops_per_row));
      std::memcpy(&fl, &f.mlp_flops_per_row, sizeof(fl));
      h = fnv1a_mix(h, fl);
      h = fnv1a_mix(h, uint64_t(uint32_t(f.hidden)) | (uint64_t(f.executable) << 32) | (uint64_t(f.bit_exact) << 33));
    }
    ckey.dense_cpu_fits_hash = h;
  }
  ckey.round_width = std::max(req.work.round_width, 0);
  ckey.widest_round_rows = std::max(req.work.widest_round_rows, 0);
  ckey.bound_pass_rows = std::max(req.work.bound_pass_rows, 0);
  ckey.expert_group_size = req.work.expert_group_size > 0 ? req.work.expert_group_size : 8;
  ckey.expert_heat_version = req.expert_heat ? req.expert_heat->version() : 0;
  ckey.prev_decode_resident_hash = previous_hash;
  return ckey;
}

std::shared_ptr<const UnifiedPlan> UnifiedPlanner::active_decode(const PlanRequest& req, uint64_t previous_hash) {
  if (!req.work.is_decode_round || req.state.active_phase != 1 || !req.amortization.valid()) return {};
  auto it = decode_layout_cache_.find(decode_key(req, req.work.post_ctx(), previous_hash));
  if (it == decode_layout_cache_.end() || it->second.plan->layout_hash != req.state.active_layout_hash ||
      it->second.plan->kv_indexed != req.state.active_kv_indexed) return {};
  ++decode_layout_cache_hits_;
  it->second.last_use = ++decode_layout_clock_;
  last_decode_ = it->second.plan;
  return last_decode_;
}

void UnifiedPlanner::count_kept_round(const UnifiedPlan& launched) {
  if (kept_.layout_hash != 0 && kept_.layout_hash == launched.layout_hash) ++kept_.rounds;
}

std::shared_ptr<const UnifiedPlan> UnifiedPlanner::bound_decode(const PlanRequest& req) const {
  if (!last_decode_ || !req.reusable_tree_manifest || !req.bound_model || !req.bound_model->valid() ||
      !req.amortization.valid())
    return {};
  const auto& anchor = anchors_[size_t(last_decode_->kv_indexed)];
  if (anchor.tree != req.bound_model->tree || anchor.manifest != last_decode_->manifest) return {};
  // A prompt the layout takes, unless the rounds paid as much for keeping it as moving to the heat's own layout costs:
  // then the prompt solves.
  if (!req.work.is_decode_round &&
      (!prompt_may_take_layout(req) || (kept_.layout_hash == last_decode_->layout_hash && kept_.due())))
    return {};
  if (req.state.active_phase != 1 || req.state.active_layout_hash != last_decode_->layout_hash ||
      req.state.active_kv_indexed != last_decode_->kv_indexed ||
      (req.work.force_kv_indexed && *req.work.force_kv_indexed != last_decode_->kv_indexed))
    return {};
  auto mr = bound_round_request(req, last_decode_->kv_indexed);
  // Another session's request names its own objects: the layout serves it only where its sessions are canonical.
  const bool same_session = mr.session_id == last_decode_->manifest_req.session_id;
  mr.session_id = last_decode_->manifest_req.session_id;
  if (!same_manifest_request(mr, last_decode_->manifest_req) || (!same_session && !anchor.canonical_sessions))
    return {};
  if (!fits_decode_budgets(*last_decode_, req)) return {};
  return last_decode_;
}

std::shared_ptr<const UnifiedPlan> UnifiedPlanner::bound_decode_pass(const PlanRequest& req) const {
  auto bound = bound_decode(req);
  if (!bound || !prompt_reads_layout(*bound, req, 0)) return {};
  return bound;
}

bool UnifiedPlanner::prompt_reads_layout(const UnifiedPlan& d, const PlanRequest& req, int publishes) const {
  const int rows = std::max(req.work.rows, 1);
  bool stage_holds = false;
  const BoundPassStagePrice stage = bound_pass_pageable_price(d, req, rows, &stage_holds, publishes);
  if (!pass_reads_decode_weights(d, req.state, rows, stage.pays() && stage_holds)) return false;
  bound_stage_ = stage;
  return true;
}

std::shared_ptr<const UnifiedPlan> UnifiedPlanner::join_bound_decode(const PlanRequest& req) {
  if (!last_decode_ || req.work.is_decode_round || !req.reusable_tree_manifest || !req.bound_model ||
      !req.bound_model->valid() || !req.amortization.valid())
    return {};
  const UnifiedPlan& from = *last_decode_;
  const size_t slot = size_t(from.kv_indexed);
  const auto& anchor = anchors_[slot];
  if (anchor.tree != req.bound_model->tree || anchor.manifest != from.manifest) return {};
  if (req.state.active_phase != 1 ||
      std::find(req.state.bound_layout_hashes.begin(), req.state.bound_layout_hashes.end(), from.layout_hash) ==
          req.state.bound_layout_hashes.end() ||
      req.state.active_kv_indexed != from.kv_indexed ||
      (req.work.force_kv_indexed && *req.work.force_kv_indexed != from.kv_indexed))
    return {};
  // The rounds paid as much for keeping it as moving to the heat's own layout costs: the prompt solves.  A prompt the
  // layout would not take publishing nothing walks nothing.
  if ((kept_.layout_hash == from.layout_hash && kept_.due()) || !prompt_may_take_layout(req) ||
      !prompt_reads_layout(from, req, 0))
    return {};
  const ManifestRequest mr = bound_round_request(req, from.kv_indexed);
  // The layout's own session: bound_decode_pass's to serve.
  if (mr.session_id == from.manifest_req.session_id) return {};
  // The session's manifest: the layout's with its session objects renamed where only the session differs, else that
  // of its own geometry (another context, another K/V size), built.
  bool kept = false, canonical = false;
  const auto target = session_manifest(req, mr, slot, &kept, &canonical);
  if (!target || !canonical || !target->refusal.empty()) return {};
  UnifiedPlan walked = decode_layout_for_session(from, target, mr, req.state);
  if (!walked.ok || !fits_decode_budgets(walked, req)) return {};
  // A session whose bound walk is this one already publishes nothing.
  if (!prompt_reads_layout(walked, req, req.state.active_layout_hash == walked.layout_hash ? 0 : 1)) return {};
  auto plan = std::make_shared<const UnifiedPlan>(std::move(walked));
  if (!kept) anchors_[slot] = {req.bound_model->tree, mr, target, canonical};
  // The same weights where they were: the rent the rounds paid on them stands.
  if (kept_.layout_hash == from.layout_hash) kept_.layout_hash = plan->layout_hash;
  last_decode_ = plan;
  return plan;
}

void UnifiedPlanner::keep_decode_layout(const PlanRequest& req, uint64_t previous_hash,
                                        std::shared_ptr<const UnifiedPlan> bound, double publish_overhead_ms) {
  if (!bound || !req.work.is_decode_round || !req.amortization.valid()) return;
  if (kept_.layout_hash != bound->layout_hash) kept_ = {bound->layout_hash};
  kept_.paid_ms = kept_.owed_ms();
  kept_.rounds = 0;
  kept_.rate_ms = kept_.swap_ms = 0.0;
  if (req.expert_heat && req.speeds && req.speeds->valid()) {
    const RebalanceEval gap =
        heat_layout_gap(*bound, *req.expert_heat, *req.speeds, req.state.fixed_host_pageable_keys,
                        std::max<int64_t>(req.work.post_ctx(), 1), req.estimate_step_work, publish_overhead_ms);
    kept_.rate_ms = std::max(0.0, gap.saving_per_round_ms - bound->heat_gap_ms);
    kept_.swap_ms = gap.swap_cost_ms;
  }
  store_decode_layout(decode_key(req, req.work.post_ctx(), previous_hash), std::move(bound));
}

UnifiedPlan UnifiedPlanner::solve_decode_layout(const PlanRequest& req, int64_t post_ctx, bool use_cache) {
  UnifiedPlan out;
  if (!req.build_manifest) {
    out.error = "UnifiedPlanner::solve_decode_layout: missing build_manifest callback";
    return out;
  }
  const DecodeLayoutAmortization& amort = req.amortization;
  if (!amort.valid()) {
    out.error = "UnifiedPlanner::solve_decode_layout: invalid DecodeLayoutAmortization (expert_swap_rounds " +
                std::to_string(amort.expert_swap_rounds) + ", kv_pin_rounds " + std::to_string(amort.kv_pin_rounds) +
                ", kv_switch_rounds " + std::to_string(amort.kv_switch_rounds) + "): each must be >= 1 decode round";
    return out;
  }
  const DecodeProblem problem(req, post_ctx);
  const auto ckey = decode_key(req, post_ctx, req.state.prev_decode_resident_keys.hash());
  if (use_cache) {
    // A layout kept until its rent came due (KeptDecodeRent) is no answer: the heat's own is solved.
    if (auto it = decode_layout_cache_.find(ckey);
        it != decode_layout_cache_.end() && !(kept_.due() && it->second.plan->layout_hash == kept_.layout_hash)) {
      ++decode_layout_cache_hits_;
      it->second.last_use = ++decode_layout_clock_;
      last_decode_ = it->second.plan;
      return *last_decode_;
    }
    ++decode_layout_cache_misses_;
    if (!settled_.empty() && !DecodeLayoutSolver::must_index(problem) && !DecodeLayoutSolver::may_index(problem)) {
      if (auto plan = settled_layout(
              req, ckey, decode_request(req, problem.rows, problem.capacity, problem.bucket_end, false))) {
        ++decode_layout_reuses_;
        last_decode_ = plan;
        store_decode_layout(ckey, plan);
        return *plan;
      }
    }
  }
  const auto manifest_of = [&](const ManifestRequest& mr, bool kv_indexed) {
    return use_cache ? manifest_for(req, mr, size_t(kv_indexed))
                     : std::make_shared<const ResourceManifest>(req.build_manifest(mr));
  };
  auto [winner, settles] = DecodeLayoutSolver(problem, manifest_of, placement_index_).solve();

  auto& plan = winner.plan;
  if (!plan.ok) return std::move(plan);
  const auto& manifest = *plan.manifest;
  plan.layers = summarize_layers(manifest, plan.walk_plan, plan.object_locations, req.expert_heat);
  populate_key_sets(manifest, plan.walk_plan, &plan);
  plan.layout_hash = compute_plan_layout_hash(manifest, plan.walk_plan, plan.shape, plan.phase,
                                              req.state.active_classes_mask, plan.kv_indexed);
  if (req.expert_heat && req.speeds && req.speeds->valid())
    plan.heat_gap_ms = heat_layout_gap(plan, *req.expert_heat, *req.speeds, req.state.fixed_host_pageable_keys,
                                       problem.context, req.estimate_step_work, 0.0)
                           .saving_per_round_ms;
  if (use_cache) {
    // A layout solved for the heat as it is: nothing kept past its heat.
    kept_ = {};
    auto cached = std::make_shared<const UnifiedPlan>(plan);
    last_decode_ = cached;
    store_decode_layout(ckey, cached);
    const auto& anchor = anchors_[0];
    if (settles && !plan.kv_indexed && !winner.variant.native_kv_host && !winner.kv_demoted &&
        !plan.walk_plan.disable_own_graphs && plan.lent_graph_bytes == 0 && holds_every_weight(plan) &&
        anchor.manifest == plan.manifest && anchor.canonical_sessions) {
      SettledLayout settled{anchor.tree, settled_key(ckey), ckey.device_budget,
                            req.state.fixed_host_pageable_keys, cached, {}, {}};
      std::unordered_set<int> native_visits;
      for (const auto& st : manifest.steps)
        if (const interfaces::KvIndexerSpec* spec = manifest.kv_indexer_of(st); spec && spec->native)
          native_visits.insert(st.visit);
      for (const ResourceObject& o : manifest.objects) {
        if (o.scope != interfaces::ObjectScope::session) continue;
        settled.session_objects.push_back(o.id);
        if (o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::visit && native_visits.contains(o.owner.index))
          settled.native_kv.push_back(o.id);
      }
      store_settled_layout(std::move(settled));
    }
  }
  return std::move(plan);
}

UnifiedPlanner::DecodeLayoutCacheKey UnifiedPlanner::settled_key(DecodeLayoutCacheKey key) {
  key.device_budget = 0;
  key.session_id = 0;
  key.expert_heat_version = 0;
  key.prev_decode_resident_hash = 0;
  return key;
}

void UnifiedPlanner::store_settled_layout(SettledLayout settled) {
  std::erase_if(settled_, [&](const SettledLayout& s) { return s.tree == settled.tree && s.key == settled.key; });
  if (settled_.size() >= kSettledLayoutCap) settled_.pop_back();
  settled_.insert(settled_.begin(), std::move(settled));
}

void UnifiedPlanner::store_decode_layout(const DecodeLayoutCacheKey& ckey, std::shared_ptr<const UnifiedPlan> plan) {
  // A state that already is this layout asks for it with its own residents as the previous ones.
  DecodeLayoutCacheKey own = ckey;
  own.prev_kv_indexed = plan->kv_indexed;
  own.prev_decode_resident_hash = plan->resident_keys.hash();
  for (const DecodeLayoutCacheKey& key : {own, ckey}) {
    if (decode_layout_cache_.size() >= kDecodeLayoutCacheCap && !decode_layout_cache_.contains(key))
      decode_layout_cache_.erase(std::min_element(
          decode_layout_cache_.begin(), decode_layout_cache_.end(),
          [](const auto& a, const auto& b) { return a.second.last_use < b.second.last_use; }));
    decode_layout_cache_[key] = {plan, ++decode_layout_clock_};
  }
}

std::shared_ptr<const UnifiedPlan> UnifiedPlanner::settled_layout(const PlanRequest& req,
                                                                  const DecodeLayoutCacheKey& ckey,
                                                                  const ManifestRequest& dec_req) {
  if (!req.reusable_tree_manifest || !req.bound_model || !req.bound_model->valid()) return {};
  const DecodeLayoutCacheKey key = settled_key(ckey);
  const auto found = std::find_if(settled_.begin(), settled_.end(), [&](const SettledLayout& s) {
    return s.tree == req.bound_model->tree && s.key == key;
  });
  if (found == settled_.end() ||
      (ckey.device_budget != found->device_budget &&
       (found->device_budget == 0 || ckey.device_budget < found->device_budget)) ||  // 0: no limit
      !(found->host_pageable == req.state.fixed_host_pageable_keys))
    return {};
  std::rotate(settled_.begin(), found, found + 1);
  SettledLayout& settled = settled_.front();
  const UnifiedPlan& from = *settled.plan;
  // A round that moves between two decode layouts weighs flipping where a native indexer's K/V is against the layout
  // before it: only the session's own K/V on the device there leaves nothing to weigh.
  if (req.work.is_decode_round && req.state.active_phase == 1 && !settled.native_kv.empty() &&
      std::none_of(settled.native_kv.begin(), settled.native_kv.end(), [&](int id) {
        const ResourceObject& o = from.manifest->objects[size_t(id)];
        return req.state.prev_decode_resident_keys.contains(
            interfaces::scoped_object_key(o.kind, o.owner, o.part, o.scope, dec_req.session_id));
      }))
    return {};
  if (from.manifest_req.session_id == dec_req.session_id)
    return same_manifest_request(from.manifest_req, dec_req) ? settled.plan : nullptr;
  ManifestRequest as_from = dec_req;
  as_from.session_id = from.manifest_req.session_id;
  if (!same_manifest_request(from.manifest_req, as_from)) return {};
  const auto manifest = manifest_for(req, dec_req, 0);
  if (manifest->objects.size() != from.manifest->objects.size()) return {};

  auto plan = std::make_shared<UnifiedPlan>(from);
  plan->manifest = manifest;
  plan->manifest_req = dec_req;
  for (const int id : settled.session_objects) {
    const uint64_t was = object_key_of(from.manifest->objects[size_t(id)]);
    const uint64_t now = object_key_of(manifest->objects[size_t(id)]);
    for (KeySet* keys : {&plan->resident_keys, &plan->host_read_keys, &plan->host_compute_keys, &plan->off_gpu_keys})
      if (keys->erase(was)) keys->insert(now);
  }
  plan->layout_hash = compute_plan_layout_hash(*manifest, plan->walk_plan, plan->shape, plan->phase,
                                               req.state.active_classes_mask, plan->kv_indexed);
  settled.plan = plan;
  return plan;
}

namespace {
// The revision a manifest is built at: a prompt's is PlanRequest::manifest_revision, any other's 0.
uint64_t manifest_revision_of(const PlanRequest& req, const ManifestRequest& mr) {
  return mr.phase == interfaces::ManifestPhase::prefill ? req.manifest_revision : 0;
}
}  // namespace

// A bound model's manifest only depends on its request, and a prompt's on the revision of what the builder folds in
// (PlanRequest::manifest_revision). Keep one entry per recurring geometry. Heat, prices, tiers and budgets are never
// stored here.
std::shared_ptr<const ResourceManifest> UnifiedPlanner::manifest_for(
    const PlanRequest& req, const ManifestRequest& mr, size_t slot) {
  if (!req.reusable_tree_manifest || !req.bound_model || !req.bound_model->valid())
    return std::make_shared<ResourceManifest>(req.build_manifest(mr));
  bool kept = false, canonical = false;
  auto m = session_manifest(req, mr, slot, &kept, &canonical);
  if (m && !kept && m->refusal.empty() && !m->objects.empty())
    anchors_[slot] = {req.bound_model->tree, mr, m, canonical, manifest_revision_of(req, mr)};
  return m;
}

std::shared_ptr<const ResourceManifest> UnifiedPlanner::session_manifest(const PlanRequest& req,
                                                                         const ManifestRequest& mr, size_t slot,
                                                                         bool* kept, bool* canonical) const {
  *kept = *canonical = false;
  const uint64_t revision = manifest_revision_of(req, mr);
  // The width estimate and the short pass can describe the very same request.
  for (const auto& cached : anchors_) {
    if (cached.manifest && cached.tree == req.bound_model->tree && cached.revision == revision &&
        same_manifest_request(cached.request, mr)) {
      *kept = true;
      *canonical = cached.canonical_sessions;
      return cached.manifest;
    }
  }
  const auto& a = anchors_[slot];
  if (a.manifest && a.canonical_sessions && a.tree == req.bound_model->tree && a.revision == revision) {
    auto shape = a.request;
    shape.session_id = mr.session_id;
    if (same_manifest_request(shape, mr)) {
      // Only metadata is copied. Steps address object indices. Re-key every session
      // object (including fixed state), leaving previous plans and their KV untouched.
      auto copy = std::make_shared<ResourceManifest>(*a.manifest);
      (void)rebind_session_objects(copy.get(), mr.session_id);
      *canonical = true;
      return copy;
    }
  }
  auto m = std::make_shared<ResourceManifest>(req.build_manifest(mr));
  if (m->refusal.empty() && !m->objects.empty()) {
    const auto is_canonical = [&](const ResourceObject& o) {
      if (o.scope != interfaces::ObjectScope::session) return true;
      return !is_weight_object_kind(o.kind) && o.session_id == mr.session_id &&
             object_key_of(o) == interfaces::scoped_object_key(o.kind, o.owner, o.part, o.scope, mr.session_id);
    };
    *canonical = std::all_of(m->objects.begin(), m->objects.end(), is_canonical);
  }
  return m;
}

std::optional<PrefillBudgets> UnifiedPlanner::budgets_of(const PlanRequest& req, const HandPlanShape& shape) {
  if (!req.budget_for_shape) return req.state.budgets;
  if (budget_live_ != &req.budget_for_shape) return req.budget_for_shape(shape);
  for (const auto& [s, b] : budget_reads_) {
    if (same_shape(s, shape)) return b;
  }
  return budget_reads_.emplace_back(shape, req.budget_for_shape(shape)).second;
}

BudgetForShapeQueryFn UnifiedPlanner::budget_callback(const PlanRequest& req) {
  if (!req.budget_for_shape) return {};
  if (budget_live_ != &req.budget_for_shape) return req.budget_for_shape;
  return [this, &req](const HandPlanShape& shape) { return budgets_of(req, shape); };
}

UnifiedPlan UnifiedPlanner::plan(const PlanRequest& req) {
  // One reading of the live budgets per distinct shape for this call (budgets_of), dropped when it returns.
  struct BudgetReading {
    UnifiedPlanner& p;
    BudgetReading(UnifiedPlanner& planner, const PlanRequest& r) : p(planner) {
      p.budget_reads_.clear();
      p.budget_live_ = r.budget_for_shape ? &r.budget_for_shape : nullptr;
    }
    ~BudgetReading() {
      p.budget_reads_.clear();
      p.budget_live_ = nullptr;
    }
  } reading(*this, req);
  // A prompt pass's walks were all sized with the request's stage ring floor: its bind walks with the same.
  auto with_ring_floor = [&req](UnifiedPlan p) {
    p.stage_ring_floor_bytes = p.phase == 0 ? req.state.stage_ring_floor_bytes : 0;
    return p;
  };
  // A short prefill can borrow the *published* layout, priced with the residents it was solved with.  A decode solve
  // never does: a decode layout to publish is solved with the current heat and prices.
  if (!req.work.is_decode_round) {
    if (const auto bound = bound_decode(req); bound && req.state.prev_decode_resident_keys == bound->resident_keys) {
      auto borrowed = plan_request(req, bound.get());
      if (borrowed.ok) return with_ring_floor(std::move(borrowed));
    }
  }
  return with_ring_floor(plan_request(req, nullptr));
}

UnifiedPlanner::WideCacheKey UnifiedPlanner::wide_key(const PlanRequest& req, int rows, int64_t post_ctx,
                                                      uint64_t home_hash) {
  WideCacheKey key;
  key.rows = rows;
  key.stage_ring_floor_bytes = req.state.stage_ring_floor_bytes;
  key.pos_begin = std::max<int64_t>(req.work.pos_begin, 0);
  key.session_id = req.work.session_id;
  key.kv_geometry = kv_geometries_.key_of(request_kv_geometry(req));
  key.kv_price = kv_geometry_price_of(request_kv_geometry(req).get());
  key.max_ctx = std::max<int64_t>(req.work.max_ctx, post_ctx);
  key.home_hash = home_hash;
  key.speeds_version = req.speeds ? req.speeds->version : 0;
  key.price_revision = req.speeds ? req.speeds->price_revision : 0;
  key.active_classes_mask = req.state.active_classes_mask;
  key.kv_format = req.work.kv_format;
  key.kv_draft = req.work.kv_draft;
  key.speculation = req.work.speculation;
  key.expert_group_size = req.work.expert_group_size > 0 ? req.work.expert_group_size : 8;
  key.constraints_hash = wide_constraints_hash(req);
  if (!req.work.prefill_passes) return key;
  const PrefillPassInputs& in = *req.work.prefill_passes;
  PassSplitKey& passes = key.passes;
  passes.present = true;
  passes.begin = in.begin;
  passes.end = in.end;
  passes.align = in.align;
  passes.explicit_chunk = in.explicit_chunk;
  passes.base_chunk = in.base_chunk;
  passes.prefill_snapshot = in.prefill_snapshot;
  passes.keeps_any = in.keeps_any;
  passes.fresh = in.fresh;
  passes.cut_count = in.cut_count;  // past kMaxCuts: refused by the split, kept as it is so it keys apart
  const int held_cuts = std::clamp(in.cut_count, 0, PrefillPassInputs::kMaxCuts);
  for (int i = 0; i < held_cuts; ++i) passes.cuts[size_t(i)] = in.cuts[size_t(i)];
  passes.limits_frozen = in.limits.has_value();
  if (in.limits) {
    passes.max_rows = in.limits->max_rows;
    passes.max_snap_lag = in.limits->max_snap_lag;
  }
  return key;
}

// A hit must come from the same bound layout: the winner and its move-in were chosen against it, so a changed layout
// is solved anew (never the old winner, never the old move-in price).  Its shape must still have a budget and the plan
// serve under it, and so must every pass shape of its split under its own (never the first pass's alone).
std::optional<UnifiedPlan> UnifiedPlanner::serve_wide(const WideCacheKey& key, const PlanRequest& req) {
  const auto it = wide_cache_.find(key);
  if (it != wide_cache_.end() && req.candidate_shapes.empty() &&
      same_weight_layout(it->second.source, req.state.active_weights) &&
      same_bound_pool(it->second.pool, req.state.decode_pool)) {
    const WideCacheEntry& entry = it->second;
    const uint64_t band = req.state.held_granule_bytes;
    const std::optional<PrefillBudgets> live = budgets_of(req, entry.plan.shape);
    bool available = live.has_value();
    bool serves =
        available && wide_entry_serves(entry.plan, entry.private_ram_bytes, entry.solved_budgets, *live, band);
    for (size_t k = 0; serves && k < entry.passes.size(); ++k) {
      const WidePassFit& f = entry.passes[k];
      const std::optional<PrefillBudgets> pass_live = budgets_of(req, f.shape);
      available = pass_live.has_value();
      serves = available &&
               peaks_serve(f.held_vram_bytes, f.pinned_peak_bytes, f.private_ram_bytes, f.solved, *pass_live, band);
    }
    if (!available) {
      wide_cache_.erase(it);  // its shape, or a pass shape of it, is unavailable now: never served
    } else if (serves) {
      ++wide_cache_hits_;
      UnifiedPlan cached = entry.plan;
      cached.cache_hit = true;
      // The walk counts are what this call spent.  The budget and exact flags and every probe field stay as stored:
      // they describe the search that made the plan (see UnifiedPlan).
      cached.prefill_solver_walks_evaluated = 0;
      cached.prefill_depth_probe_walks = 0;
      return cached;
    }
  }
  ++wide_cache_misses_;
  return std::nullopt;
}

// Stores only what a later hit can check like a solve: the winner's shape and every pass shape of its quote have a
// budget to compare against, its passes follow from the key alone (passes_fixed_by_inputs), and the search was free (a
// constrained one cannot supply the winner for an unconstrained request).
void UnifiedPlanner::store_wide(const WideCacheKey& key, const PlanRequest& req, const PrefillAnswer& answer) {
  const UnifiedPlan& plan = answer.plan;
  if (!req.candidate_shapes.empty()) return;
  const std::optional<PrefillBudgets> solved = budgets_of(req, plan.shape);
  if (!solved || answer.quote.passes.empty() || !passes_fixed_by_inputs(req.work, plan.shape)) return;
  std::vector<WidePassFit> fits;
  for (const PrefillPassPrice& pass : answer.quote.passes) {
    const HandPlanShape shape = prefill_pass_shape(pass.pass);
    auto f = std::find_if(fits.begin(), fits.end(), [&](const WidePassFit& e) { return same_shape(e.shape, shape); });
    if (f == fits.end()) {
      const std::optional<PrefillBudgets> pass_budgets = budgets_of(req, shape);
      if (!pass_budgets) return;
      fits.push_back(WidePassFit{shape, *pass_budgets});
      f = fits.end() - 1;
    }
    f->held_vram_bytes = std::max(f->held_vram_bytes, pass.held_vram_bytes);
    f->pinned_peak_bytes = std::max(f->pinned_peak_bytes, pass.pinned_peak_bytes);
    f->private_ram_bytes = std::max(f->private_ram_bytes, pass.private_ram_bytes);
  }
  if (wide_cache_.size() >= kWideCacheCap && wide_cache_.find(key) == wide_cache_.end()) wide_cache_.clear();
  wide_cache_[key] = WideCacheEntry{plan,           *solved, answer.private_ram_bytes, std::move(fits),
                                    req.state.active_weights, req.state.decode_pool};
}

UnifiedPlan UnifiedPlanner::plan_request(const PlanRequest& req, const UnifiedPlan* home) {
  UnifiedPlan out;
  if (!req.build_manifest) {
    out.error = "UnifiedPlanner::plan: missing build_manifest callback";
    return out;
  }
  const int rows = std::max(req.work.rows, 1);
  const int64_t post_ctx = req.work.post_ctx();

  UnifiedPlan solved_home;
  if (!home) {
    solved_home = solve_decode_layout(req, post_ctx);
    if (!solved_home.ok) return solved_home;
  }

  // Step 2: Fast path for steady decode rounds (tokens #2..#256): microsecond cache hit when layout == decode layout.
  if (req.work.is_decode_round && !req.hand_plan_override) {
    if (req.state.active_phase == 1 && req.state.active_layout_hash == solved_home.layout_hash) {
      solved_home.cache_hit = true;
      solved_home.move_in_ms = 0.0;
      solved_home.move_to_decode_ms = 0.0;
      return solved_home;
    }
    // Round #1 right after a wide pass (e.g. 32K prefill -> decode): the move from the bound layout into decode layout, by
    // object key over decode layout's own manifest and walk plan (packed into the resident pool, as solve_decode_layout walks).
    solved_home.cache_hit = false;
    if (req.speeds && solved_home.manifest) {
      solved_home.move_in = MoveInSource(req.state).price(*solved_home.manifest, solved_home.walk_plan, *req.speeds);
      solved_home.move_in_ms = solved_home.move_in.ms;
      solved_home.total_cost_ms = solved_home.move_in_ms + solved_home.exec_ms;
    }
    return solved_home;
  }
  const UnifiedPlan& decode_plan = home ? *home : solved_home;
  // The rest is made once a wide or hand-planned request, never on the steady decode path above.
  const MoveInSource moves(req.state);
  const PrefillPricer pricer(req, rows, decode_plan, moves, budget_callback(req), quote_workers_);
  const PrefillTask task{
      .req = req,
      .rows = rows,
      .post_ctx = post_ctx,
      .home = decode_plan,
      .borrowed_from = home ? std::optional(home->manifest_req.session_id) : std::nullopt,
      .moves = moves,
      .pricer = pricer,
      .budgets_of = [&](const HandPlanShape& shape) { return budgets_of(req, shape); },
      .budget_callback = budget_callback(req),
      .manifest_for = [&](const ManifestRequest& mr, size_t slot) { return manifest_for(req, mr, slot); }};
  if (req.hand_plan_override) return plan_by_hand(task);

  // min [ move(bound layout -> P) + exec(P, work) + move(P -> the decode layout) ]
  const WideCacheKey key = wide_key(req, rows, post_ctx, decode_plan.layout_hash);
  if (std::optional<UnifiedPlan> cached = serve_wide(key, req)) return *std::move(cached);
  PrefillAnswer answer = solve_prefill(task);
  if (answer.plan.ok) store_wide(key, req, answer);
  return std::move(answer.plan);
}

std::optional<int> UnifiedPlanner::exact_kv_positions(
    int ctx, const std::function<std::optional<ContextQuote>(int positions)>& quote) const {
  int kept = std::min(kLeastExactKv, ctx);
  const std::optional<ContextQuote> least = quote(kept);
  if (!least) return std::nullopt;
  for (int over = ctx; least->fits && over - kept > kExactKvStep;) {
    const int mid = kept + (over - kept) / 2;
    const std::optional<ContextQuote> at = quote(mid);
    if (!at) return std::nullopt;
    (at->fits && at->end_ms <= least->end_ms * kNoSlowerRound ? kept : over) = mid;
  }
  return kept;
}

}  // namespace flyx::plan
