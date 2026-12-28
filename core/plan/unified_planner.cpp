// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/unified_planner.h"
#include "core/plan/decode_layout.h"
#include "core/plan/decode_round_cost.h"
#include "core/plan/host_tier_allocator.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/move_in_source.h"
#include "core/plan/plan_contents.h"
#include "core/plan/prefill_layout.h"
#include "core/plan/prefill_pricer.h"
#include "core/plan/request_walk.h"
#include "core/plan/walk_projection.h"

#include <algorithm>
#include <cstring>
#include <array>
#include <bit>
#include <cmath>
#include <numeric>
#include <tuple>
#include <unordered_set>
#include <utility>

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

uint64_t fnv1a_mix(uint64_t h, uint64_t v) {
  h ^= v;
  h *= 1099511628211ull;
  return h;
}

// The decode request of the rounds after `req`'s work on a bound layout of K/V indexing `indexed`: its widest round at
// the bucket its context ends in.
ManifestRequest bound_round_request(const PlanRequest& req, bool indexed) {
  const int64_t end = req.work.post_ctx();
  const int64_t cap = std::max<int64_t>({req.work.max_ctx, end, 1});
  const int width = std::max(1, 1 + req.work.round_width);
  return decode_request(req, width, cap, req.work.decode_bucket_end(end, cap), indexed);
}

// Whether decode layout `d`'s walk fits the budgets `req` holds a decode layout to (decode_home_budgets; one that takes
// the room for a prompt pass, the whole decode budget), the device's with the graph room it was lent as far as the
// sessions' room still lends it.
bool fits_decode_budgets(const UnifiedPlan& d, const PlanRequest& req) {
  const auto b = d.takes_pass_room ? req.state.decode_budgets.value_or(req.state.budgets) : decode_home_budgets(req);
  const auto& wr = d.walk_result;
  const uint64_t lent = std::min(d.lent_graph_bytes, req.state.graph_room.lent(round_graph_bits(d)));
  return !(b.device_bytes && walk_device_need(wr) > b.device_bytes + lent) && b.pinned_cap().holds(wr.host_peak_bytes) &&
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
  h = fnv1a_mix(h, uint64_t(st.host_tiers_fixed) | (uint64_t(st.include_lent_in_arena) << 1) |
                       (uint64_t(st.allow_layer_by_layer) << 2) | (uint64_t(req.work.allow_host_compute) << 3) |
                       (uint64_t(req.work.force_host_compute) << 4) | (uint64_t(st.decode_budgets.has_value()) << 5) |
                       (uint64_t(st.vmm_cost.has_value()) << 6) | (uint64_t(st.single_copy_experts) << 7) |
                       (uint64_t(st.weights_on_disk) << 8) | (uint64_t(st.pageable_weights_only) << 9));
  h = fnv1a_mix(h, uint64_t(int64_t(st.max_prefill_rows)));
  h = fnv1a_mix(h, uint64_t(int64_t(st.min_shape_rows)));
  h = fnv1a_mix(h, st.held_granule_bytes);
  if (st.vmm_cost) {
    h = fnv1a_mix(h, st.vmm_cost->granule_bytes);
    h = fnv1a_mix(h, std::bit_cast<uint64_t>(st.vmm_cost->map_ms_per_granule));
    h = fnv1a_mix(h, std::bit_cast<uint64_t>(st.vmm_cost->unmap_ms_per_granule));
    h = fnv1a_mix(h, std::bit_cast<uint64_t>(st.vmm_cost->access_ms_per_granule));
  }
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

// Whether decode layout `d` keeps weight `o` (of the snapshot `st`) in pageable host memory: by the live tier, else the
// plan's.
bool decode_weight_pageable(const UnifiedPlan& d, const RuntimeStateSnapshot& st, const ResourceObject& o) {
  const WalkPlan& wp = d.walk_plan;
  const size_t id = size_t(o.id);
  if (o.id < 0) return false;
  return st.pageable_weight(object_key_of(o)) || host_copy_pageable(wp, id);
}

// Whether a prompt pass of `rows` rows reads every weight of decode layout `d` where its own layout would put it
// (stay_home_weight_keep, cold experts read in place) and where the decode rounds read it: on the device, or in place
// from pinned host memory on the GPU.  Then the pass costs what that layout would, short of the publishes; the variant
// that streams cold experts is the planner's alone (a pass on the decode layout reads them in place).  Expert groups in
// pageable host memory where `stage_pageable_experts` (the pass stages the ones its rows route to, as the rounds do:
// price_bound_pass_stage); not any other weight there, one the CPU computes (the pass would run every row's cold
// experts there), one streamed (the decode dense ring serves rounds alone), or a dense layer in host memory under a
// pass wider than a round.
bool pass_reads_decode_weights(const UnifiedPlan& d, const RuntimeStateSnapshot& st, int rows,
                               bool stage_pageable_experts) {
  if (!d.manifest) return false;
  const WalkPlan& wp = d.walk_plan;
  for (const ResourceObject& o : d.manifest->objects) {
    if (!is_weight_object_kind(o.kind)) continue;
    const size_t id = size_t(o.id);
    if (o.id < 0 || id >= wp.keep.size()) return false;
    const Keep home = wp.keep[id];
    if (home != Keep::resident && home != Keep::host_read) return false;
    if (id < wp.compute_target.size() && wp.compute_target[id] == FLYX_RES_COMPUTE_CPU) return false;
    const bool pageable = decode_weight_pageable(d, st, o);
    if (pageable && stage_pageable_experts && home == Keep::host_read && o.kind == ObjectKind::expert_group &&
        o.owner.kind == OwnerKind::layer)
      continue;
    if (stay_home_weight_keep(home, o.kind, pageable, rows, /*stream_cold_experts=*/false) != home)
      return false;
  }
  return true;
}

// A prompt the bound decode layout may take, as its home or to run on: no hand plan or chosen shapes, its weights in
// memory, within the session's prefill rows, and narrower than the shapes the planner solves unless its session keeps
// room for it on the layout (WorkBatch::bound_pass_rows).
bool prompt_may_take_layout(const PlanRequest& req) {
  const int rows = std::max(req.work.rows, 1);
  const bool shaped = rows >= req.state.min_shape_rows && rows > req.work.bound_pass_rows;
  return !req.hand_plan_override && req.candidate_shapes.empty() && !shaped &&
         (req.state.max_prefill_rows <= 0 || rows <= req.state.max_prefill_rows) && !req.state.weights_on_disk;
}

// A prompt pass of `rows` rows on decode layout `d` over the expert groups `d` keeps in pageable host memory
// (price_bound_pass_stage): its routed groups' expected bytes from the heat's shares (the prior's or an even share
// without one), each layer's top_k from the work estimate, the copies at the measured pageable rate, a layer's wait for
// its router as two launches, the publishes of the prompt's own layout at what a publish has cost past its copies.
// `stage_holds`: whether the stage the layout was priced with (WalkResult::pageable_stage_bytes) holds such a pass's
// routed groups in every layer, so that the backend never grows it past the plan.  `publishes`: those the pass pays
// first (one where the session's objects join the layout).  No groups: a price of 0 layers.
BoundPassStagePrice bound_pass_pageable_price(const UnifiedPlan& d, const PlanRequest& req, int rows,
                                              bool* stage_holds, int publishes) {
  *stage_holds = false;
  if (!d.manifest) return {};
  const ResourceManifest& m = *d.manifest;
  std::vector<const ResourceObject*> pageable;
  for (const ResourceObject& o : m.objects) {
    if (o.kind != ObjectKind::expert_group || o.owner.kind != OwnerKind::layer) continue;
    const size_t id = size_t(o.id);
    if (o.id >= 0 && id < d.walk_plan.keep.size() && d.walk_plan.keep[id] == Keep::host_read &&
        decode_weight_pageable(d, req.state, o))
      pageable.push_back(&o);
  }
  if (pageable.empty()) return {};
  const ExpertGroupShares shares(m, req.expert_heat);
  const int64_t ctx = std::max<int64_t>(req.work.post_ctx(), 1);
  PageableStageRounds rounds;
  rounds.round_rows = rows;
  for (size_t s = 0; s < m.steps.size(); ++s) {
    const int pl = m.steps[s].physical_layer;
    if (pl < 0 || shares.total(pl) == 0 || rounds.top_k_by_layer.count(pl) != 0) continue;
    rounds.top_k_by_layer[pl] =
        req.estimate_step_work ? std::max(req.estimate_step_work(m, int(s), rows, ctx).moe_top_k, 0) : 0;
  }
  std::vector<PageableGroupRoute> groups;
  groups.reserve(pageable.size());
  for (const ResourceObject* o : pageable) {
    const int layer = o->owner.index;
    const auto tk = rounds.top_k_by_layer.find(layer);
    groups.push_back({layer, o->bytes, shares.share(*o), tk == rounds.top_k_by_layer.end() ? 0 : tk->second});
  }
  *stage_holds = decode_pageable_stage_bytes(m, d.walk_plan, rounds) <= d.walk_result.pageable_stage_bytes;
  if (!req.speeds || !req.speeds->valid()) return {};
  const HardwareSpeeds& sp = *req.speeds;
  return price_bound_pass_stage(groups, rows, sp.copy_back_bytes_per_ms(), 2.0 * sp.gpu_launch_overhead_ms,
                                req.publish_overhead_ms, publishes);
}

}  // namespace

bool parse_workload_kind(std::string_view text, WorkloadKind* out) {
  for (const WorkloadKind k : {WorkloadKind::automatic, WorkloadKind::chat, WorkloadKind::agent, WorkloadKind::batch})
    if (text == workload_kind_name(k)) return *out = k, true;
  return false;
}

const char* workload_kind_name(WorkloadKind kind) {
  switch (kind) {
    case WorkloadKind::chat: return "chat";
    case WorkloadKind::agent: return "agent";
    case WorkloadKind::batch: return "batch";
    case WorkloadKind::automatic: break;
  }
  return "auto";
}

ReplyObjective reply_objective(const WorkloadChoice& load, const WorkloadChoice& request, bool streams,
                               bool shows_output) {
  const WorkloadKind kind = workload_in_force(load, request);
  const auto weight_of = [&](WorkloadKind k) {
    const bool read_as_chat = k == WorkloadKind::chat || (k == WorkloadKind::automatic && streams);
    return read_as_chat ? kChatFirstOutputWeight : 0.0;
  };
  ReplyObjective out;
  out.queue_counts = kind != WorkloadKind::batch;
  if (!shows_output) return out;
  if (request.first_output_weight) out.first_output_weight = *request.first_output_weight;
  else if (request.kind) out.first_output_weight = weight_of(*request.kind);
  else if (load.first_output_weight) out.first_output_weight = *load.first_output_weight;
  else out.first_output_weight = weight_of(kind);
  return out;
}

ReportedObjective reported_objective(const WorkloadChoice& load) {
  const ReplyObjective streamed = reply_objective(load, {}, /*streams=*/true, /*shows_output=*/true);
  return {workload_in_force(load, {}), streamed.first_output_weight};
}

uint64_t compute_plan_layout_hash(const ResourceManifest& manifest, const WalkPlan& wp, const HandPlanShape& shape,
                                  int phase, uint32_t active_classes_mask, bool kv_indexed) {
  const int eff_pass_rows = (shape.pass_rows > 0 && shape.pass_rows < shape.rows) ? shape.pass_rows : shape.rows;
  uint64_t h = 14695981039346656037ull;
  h = fnv1a_mix(h, uint64_t(phase));
  h = fnv1a_mix(h, uint64_t(active_classes_mask));
  h = fnv1a_mix(h, uint64_t(kv_indexed ? 1 : 0));
  h = fnv1a_mix(h, uint64_t(int(shape.order)));
  h = fnv1a_mix(h, uint64_t(eff_pass_rows));
  h = fnv1a_mix(h, uint64_t(shape.sub_rows));
  h = fnv1a_mix(h, uint64_t(wp.pull_ahead));
  h = fnv1a_mix(h, uint64_t(wp.stage_ahead));
  if (wp.disable_own_graphs) h = fnv1a_mix(h, 0x6469736f776e6772ull);
  for (const auto& split : wp.cold_splits)
    for (uint32_t v : std::bit_cast<std::array<uint32_t, 10>>(split)) h = fnv1a_mix(h, v);
  for (size_t i = 0; i < manifest.objects.size() && i < wp.keep.size(); ++i) {
    h = fnv1a_mix(h, object_key_of(manifest.objects[i]));
    h = fnv1a_mix(h, uint64_t(wp.keep[i]));
    if (i < wp.compute_target.size()) h = fnv1a_mix(h, uint64_t(wp.compute_target[i]));
    if (i < wp.host_pageable.size()) h = fnv1a_mix(h, uint64_t(wp.host_pageable[i]));
    if (i < wp.host_tier.size()) h = fnv1a_mix(h, uint64_t(uint8_t(wp.host_tier[i])));
    if (i < wp.ownership.size()) h = fnv1a_mix(h, uint64_t(wp.ownership[i]));
    if (i < wp.hold_between_uses.size()) h = fnv1a_mix(h, uint64_t(wp.hold_between_uses[i]));
  }
  return h;
}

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
  wopt.include_lent_in_arena = from.walk_include_lent;
  WalkResult wr = walk(m, wp, wopt);
  if (!wr.valid) return refused(wr.error ? wr.error : "decode walk invalid");
  if (from.pageable_stage_rounds.round_rows > 0)
    wr.pageable_stage_bytes = decode_pageable_stage_bytes(m, wp, from.pageable_stage_rounds);

  out = from;
  out.cache_hit = false;
  out.manifest = std::move(target);
  out.manifest_req = target_req;
  out.held_peak_bytes = walk_held_vram(wr);
  // Each object where the object of its key is (every target object has one: none missing).
  out.object_locations.assign(m.objects.size(), interfaces::ObjectLocation::streamed);
  std::vector<int> to(from.manifest->objects.size(), -1);
  for (size_t t = 0; t < m.objects.size(); ++t) {
    const size_t s = map.same_keys ? t : size_t(map.from[t]);
    if (s < locations.size()) out.object_locations[t] = locations[s];
    if (s < to.size()) to[s] = int(t);
  }
  for (ResidentValue& v : out.resident_values) v.object = to[size_t(v.object)];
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

void UnifiedPlan::update_pinned_reads(KeySet& pinned) const {
  pinned.insert(host_read_keys.begin(), host_read_keys.end());
  if (!manifest) return;
  for (const auto& o : manifest->objects)
    if (pageable_host_read(walk_plan, size_t(o.id))) pinned.erase(object_key_of(o));
}

uint64_t weight_bytes_off_gpu(const UnifiedPlan& plan) {
  uint64_t bytes = 0;
  for (const ResourceObject& o : plan.manifest->objects) {
    if (!is_weight_object_kind(o.kind)) continue;
    if (o.id < 0 || size_t(o.id) >= plan.walk_plan.keep.size() || plan.walk_plan.keep[size_t(o.id)] != Keep::resident)
      bytes += o.bytes;
  }
  return bytes;
}

bool holds_every_weight(const UnifiedPlan& plan) {
  if (!plan.ok) return false;
  if (plan.manifest) return weight_bytes_off_gpu(plan) == 0;
  return std::all_of(plan.layers.begin(), plan.layers.end(), [](const LayerResidency2D& l) {
    return l.dense_on_device && l.resident_experts >= l.total_experts;
  });
}

std::optional<double> bound_pass_saving_ms(const UnifiedPlan& d, const PlanRequest& req, int rows) {
  if (rows <= 0) return std::nullopt;
  bool stage_holds = false;
  const BoundPassStagePrice stage = bound_pass_pageable_price(d, req, rows, &stage_holds, 0);
  if (!pass_reads_decode_weights(d, req.state, rows, stage.pays() && stage_holds)) return std::nullopt;
  // Past the copies and publishes, the round graphs its own layout's publish back drops and the pass keeps.
  return (stage.layers > 0 ? stage.own_layout_ms - stage.routed_ms : 2.0 * std::max(req.publish_overhead_ms, 0.0)) +
         kLayoutGraphRecaptureMs;
}

bool holds_every_layer(const UnifiedPlan& plan) {
  if (!plan.ok || !plan.manifest) return false;
  for (const ResourceObject& o : plan.manifest->objects) {
    if (o.bytes == 0 || !(o.kind == ObjectKind::dense_weights || o.kind == ObjectKind::expert_group ||
                          o.kind == ObjectKind::head_weights))
      continue;
    if (size_t(o.id) >= plan.walk_plan.keep.size() || plan.walk_plan.keep[size_t(o.id)] != Keep::resident) return false;
  }
  return true;
}

bool rounds_share_launch(const UnifiedPlan& plan) {
  return plan.ok && rounds_share_launch(plan.walk_plan, plan.walk_result);
}

uint32_t round_graph_bits(const UnifiedPlan& plan) {
  return plan.ok && plan.manifest ? round_graph_bits(*plan.manifest, plan.walk_plan, plan.walk_result) : 0u;
}

uint64_t RuntimeStateSnapshot::GraphRoom::lent(uint32_t round_graphs) const {
  const auto left = [](uint64_t room, uint64_t taken) { return room > taken ? room - taken : 0; };
  return ((round_graphs & FLYX_ROUND_GRAPHS_OWN) ? 0 : left(own, own_taken)) +
         ((round_graphs & FLYX_ROUND_GRAPHS_BATCH) ? 0 : left(batch, batch_taken));
}

uint64_t bytes_off_gpu(const UnifiedPlan& plan) {
  uint64_t bytes = 0;
  for (const ResourceObject& o : plan.manifest->objects) {
    const Keep keep = o.id >= 0 && size_t(o.id) < plan.walk_plan.keep.size() ? plan.walk_plan.keep[size_t(o.id)]
                                                                             : Keep::streamed;
    const bool off = o.kind == ObjectKind::kv_exact ? keep == Keep::streamed || keep == Keep::host_read
                     : is_weight_object_kind(o.kind) && o.kind != ObjectKind::embed_weights ? keep != Keep::resident
                                                                                     : false;
    if (off) bytes += o.bytes;
  }
  return bytes;
}

bool holds_weights_and_kv(const UnifiedPlan& plan) {
  return plan.ok && plan.manifest && !plan.kv_indexed && bytes_off_gpu(plan) == 0;
}

UnifiedPlanner::DecodeLayoutCacheKey UnifiedPlanner::decode_key(const PlanRequest& req, int64_t post_ctx,
                                                                uint64_t previous_hash) {
  const int64_t alloc_ctx = std::max<int64_t>({post_ctx, req.work.max_ctx, 1});
  const int64_t active_ctx = std::clamp<int64_t>(post_ctx, 1, alloc_ctx);
  const int64_t bucket_end = req.work.decode_bucket_end(active_ctx, alloc_ctx);
  const auto home_b = decode_home_budgets(req);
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
    const VmmCostModel st_vmm = req.state.vmm_cost.value_or(VmmCostModel{});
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
        st_vmm.map_ms_per_granule,
        st_vmm.unmap_ms_per_granule,
        st_vmm.access_ms_per_granule,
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
    ckey.held_granule = held_granule_of(req.state);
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
  if (req.work.pass_room_bytes > 0 && (!plan.ok || !fits_decode_budgets(plan, req))) {
    PlanRequest whole = req;
    whole.work.pass_room_bytes = 0;
    UnifiedPlan solved = solve_decode_layout(whole, post_ctx, use_cache);
    if (!solved.ok) return solved;
    solved.takes_pass_room = true;
    if (use_cache) {
      last_decode_ = std::make_shared<const UnifiedPlan>(solved);
      store_decode_layout(ckey, last_decode_);
    }
    return solved;
  }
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
    const uint64_t band = held_granule_of(req.state);
    const std::optional<PrefillBudgets> live = budgets_of(req, entry.plan.shape);
    bool available = live.has_value();
    bool serves =
        available && wide_entry_serves(entry.plan, entry.private_ram_bytes, entry.solved_budgets, *live, band);
    for (size_t k = 0; serves && k < entry.passes.size(); ++k) {
      const WidePassFit& f = entry.passes[k];
      const std::optional<PrefillBudgets> pass_live = budgets_of(req, f.shape);
      available = pass_live.has_value();
      serves = available &&
               peaks_serve(f.device_need_bytes, f.pinned_peak_bytes, f.private_ram_bytes, f.solved, *pass_live, band);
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
    f->device_need_bytes = std::max(f->device_need_bytes, pass.device_need_bytes);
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
      solved_home.move_in = MoveInSource(req.state, move_in_granule_bytes(req.speeds->vmm, held_granule_of(req.state)))
                           .price(*solved_home.manifest, solved_home.walk_plan, *req.speeds, /*packed=*/true);
      solved_home.move_in_ms = solved_home.move_in.ms;
      solved_home.total_cost_ms = solved_home.move_in_ms + solved_home.exec_ms;
    }
    return solved_home;
  }
  const UnifiedPlan& decode_plan = home ? *home : solved_home;
  // The rest is made once a wide or hand-planned request, never on the steady decode path above.
  const MoveInSource moves(req.state,
                           move_in_granule_bytes(req.speeds ? req.speeds->vmm : std::optional<VmmCostModel>{},
                                                 held_granule_of(req.state)));
  const PrefillPricer pricer(req, rows, decode_plan, moves, budget_callback(req));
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

// The VMM granules an exchange of weights on the device maps: a batched full-duplex wave swap reuses the granules it
// frees across waves (zero VMM in steady state), so it maps only the bounded wave-slack buffer (64 MiB at most) and
// what the bytes added and evicted do not pair.
static uint64_t exchange_vmm_granules(uint64_t added, uint64_t evicted, const HardwareSpeeds& speeds) {
  const uint64_t gran = (speeds.vmm && speeds.vmm->granule_bytes > 0) ? speeds.vmm->granule_bytes : (2ull << 20);
  const uint64_t paired = std::min(added, evicted);
  const uint64_t net = added > evicted ? added - evicted : evicted - added;
  const uint64_t bytes = std::min<uint64_t>(paired, 64ull << 20) + net;
  return (bytes + gran - 1) / gran;
}

RouterHits DecodeRoutes::since(const DecodeRoutes& prefix) const {
  if (prefix.rounds <= 0 || rounds <= prefix.rounds || generation_epoch != prefix.generation_epoch ||
      layout_epoch != prefix.layout_epoch || hits.size() != prefix.hits.size()) return {};
  RouterHits tail;
  for (const auto& [layer, counts] : hits) {
    const auto old = prefix.hits.find(layer);
    if (old == prefix.hits.end() || old->second.size() != counts.size()) return {};
    auto& delta = tail[layer];
    delta.reserve(counts.size());
    for (size_t i = 0; i < counts.size(); ++i) {
      if (counts[i] < old->second[i]) return {};  // counter reset
      delta.push_back(counts[i] - old->second[i]);
    }
  }
  return tail;
}

RebalanceEval evaluate_mid_decode_rebalance(
    const std::vector<LayerResidency2D>& cur_layers, const UnifiedPlan& cand_plan,
    const RouterHits& held_out, const HardwareSpeeds& speeds, const KeySet& pageable_keys,
    int64_t active_ctx,
    const EstimateWorkForStepFn& estimate_step_work, double elapsed_rounds, double remaining_rounds_cap,
    double publish_overhead_ms, double previous_savings_ms, const std::vector<int>& cache_layers) {
  RebalanceEval ev;
  if (!cand_plan.ok || !cand_plan.manifest || cur_layers.empty() || cand_plan.layers.empty()) return ev;
  const auto& manifest = *cand_plan.manifest;
  const int R = std::max(cand_plan.shape.rows, 1);

  // A physical layer can be visited many times but moves its experts only once.
  struct Layer {
    int visits = 0, top_k = 0;
    const LayerResidency2D* current = nullptr;
    std::vector<const ResourceObject*> groups;
  };
  std::unordered_map<int, Layer> layers;
  for (size_t s = 0; s < manifest.steps.size(); ++s) {
    const auto& st = manifest.steps[s];
    if (st.kind != interfaces::StepKind::layer || st.physical_layer < 0) continue;
    auto& layer = layers[st.physical_layer];
    if (++layer.visits == 1) {
      int tk = 0;
      if (estimate_step_work) {
        tk = estimate_step_work(manifest, int(s), 1, active_ctx).moe_top_k;
      }
      if (tk <= 0) {
        double full_b = 0.0, read_b = 0.0;
        int total_e = 0;
        for (const auto& u : st.uses) {
          if (u.object < 0 || size_t(u.object) >= manifest.objects.size()) continue;
          const auto& o = manifest.objects[size_t(u.object)];
          if (o.kind != ObjectKind::expert_group) continue;
          full_b += double(u.bytes);
          read_b += double(u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
          total_e += int(std::max<uint32_t>(o.expert_count, 1));
        }
        if (full_b > 0.0 && read_b > 0.0 && total_e > 0) {
          tk = std::clamp(int(std::llround((read_b / full_b) * double(total_e) / double(R))), 1, total_e);
        }
      }
      layer.top_k = std::max(tk, 1);
    }
  }

  for (const auto& o : manifest.objects) {
    if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer && o.bytes)
      layers[o.owner.index].groups.push_back(&o);
  }
  for (const auto& lr : cur_layers) {
    if (lr.physical_layer < 0 || lr.total_experts <= 0) continue;
    auto& current = layers[lr.physical_layer].current;
    if (!current || current->resident_expert_ids.empty()) current = &lr;
  }

  const double hbm_rate = std::max(speeds.gpu_hbm_bytes_per_ms, 1.0);
  const double host_rate = std::max(speeds.mapped_read_bytes_per_ms(), 1.0);
  const double base_per_byte_save = std::max(0.0, 1.0 / host_rate - 1.0 / hbm_rate);

  uint64_t h2d_pinned_b = 0;
  uint64_t h2d_pageable_b = 0;
  double cur_hit_weighted = 0.0;
  double new_hit_weighted = 0.0;
  double total_weight = 0.0;
  struct Expert {
    uint64_t bytes = 0, key = 0;
    bool before = false, after = false;
  };
  std::vector<Expert> experts;
  for (const auto& lr : cand_plan.layers) {
    const int p = lr.physical_layer;
    if (p < 0 || lr.total_experts <= 0) continue;
    if (std::find(cache_layers.begin(), cache_layers.end(), p) != cache_layers.end()) continue;
    auto& layer = layers[p];
    if (!layer.current || layer.groups.empty()) continue;

    // Expert IDs index the heat table. Reuse one row of scratch across physical layers.
    experts.assign(size_t(lr.total_experts), {});
    for (const auto* o : layer.groups) {
      const uint32_t n = std::max<uint32_t>(o->expert_count, 1);
      const uint64_t key = o->key ? o->key : default_object_key(o->kind, o->owner, o->part);
      const size_t end = std::min(experts.size(), size_t(o->expert_first) + n);
      for (size_t i = o->expert_first; i < end; ++i) experts[i] = {o->bytes / n, key};
    }
    for (int i : layer.current->resident_expert_ids)
      if (size_t(i) < experts.size()) experts[size_t(i)].before = true;
    for (int i : lr.resident_expert_ids)
      if (size_t(i) < experts.size()) experts[size_t(i)].after = true;
    layer.current = nullptr;  // charged for every visit below
    const int visits = std::max(1, layer.visits);
    const int top_k = std::max(1, layer.top_k);
    const double draws = double(R) * double(top_k);
    double per_byte_save = base_per_byte_save;
    if (lr.cold_on_cpu && speeds.cpu_cold_bytes_per_ms > host_rate) {
      per_byte_save = std::max(0.0, 1.0 / speeds.cpu_cold_bytes_per_ms - 1.0 / hbm_rate);
    }

    // Selecting and pricing on the same routes rewards even random fluctuations near the cutoff.
    const auto sample = held_out.find(p);
    if (sample == held_out.end() || sample->second.size() != experts.size()) return {};
    const auto& counts = sample->second;
    const double total = std::accumulate(counts.begin(), counts.end(), 0.0);
    if (total == 0.0) return {};
    total_weight += double(visits);
    for (int e = 0; e < lr.total_experts; ++e) {
      const double p_e = double(counts[size_t(e)]) / total;
      const auto& [e_bytes, e_key, in_cur, in_cand] = experts[size_t(e)];
      if (in_cur) cur_hit_weighted += double(visits) * p_e;
      if (in_cand) new_hit_weighted += double(visits) * p_e;
      if (in_cur == in_cand) continue;

      // Exact coupon-collector probability that expert e is routed at least once in an R-row round.
      const double q_e = 1.0 - std::pow(1.0 - p_e, draws);
      const double delta_ms = double(visits) * q_e * double(e_bytes) * per_byte_save;
      if (in_cand) {
        ++ev.added_experts;
        ev.added_bytes += e_bytes;
        if (e_key != 0 && pageable_keys.count(e_key) != 0) h2d_pageable_b += e_bytes;
        else h2d_pinned_b += e_bytes;
        ev.saving_per_round_ms += delta_ms;
      } else {
        ++ev.evicted_experts;
        ev.evicted_bytes += e_bytes;
        ev.saving_per_round_ms -= delta_ms;
      }
    }
  }
  if (total_weight > 0.0) {
    ev.cur_hit_rate = cur_hit_weighted / total_weight;
    ev.new_hit_rate = new_hit_weighted / total_weight;
  }

  TransitionBytes tr{};
  tr.h2d_pinned_bytes = h2d_pinned_b;
  tr.h2d_pageable_bytes = h2d_pageable_b;
  tr.d2h_bytes = ev.evicted_bytes;
  tr.vmm_granules = exchange_vmm_granules(ev.added_bytes, ev.evicted_bytes, speeds);
  ev.transfer_ms = speeds.price_transition_ms(tr);
  ev.swap_cost_ms = ev.transfer_ms + std::max(0.0, publish_overhead_ms) + kLayoutGraphRecaptureMs;

  // Accumulate only on disjoint validation windows. Reversals pay down earlier savings.
  // The remaining token budget can rule out a move but cannot predict the output length.
  const bool enough_swaps = (ev.added_experts >= kRebalanceLeastExperts);
  const bool enough_saving = (ev.saving_per_round_ms > kRebalanceLeastSavingMs);
  ev.validated_ms = std::max(0.0, previous_savings_ms + std::max(0.0, elapsed_rounds) * ev.saving_per_round_ms);
  const bool rent_paid = ev.validated_ms >= ev.swap_cost_ms;
  const bool remaining_ok =
      (remaining_rounds_cap <= 0.0) ||
      (remaining_rounds_cap * ev.saving_per_round_ms >= kRebalanceRoundsLeftMoves * ev.swap_cost_ms);
  ev.worth_swapping = enough_swaps && enough_saving && rent_paid && remaining_ok;
  return ev;
}

int next_heat_check_tokens(int emitted) {
  return emitted + std::clamp((emitted * kHeatCheckSpacingFifths) / 5, kHeatCheckLeastTokens, kHeatCheckMostTokens);
}

bool rebalance_may_pay(int64_t max_new, int64_t emitted) {
  return max_new <= 0 || std::max<int64_t>(0, max_new - emitted) >= kLeastRebalanceTokens;
}

double rebalance_rounds_left(int64_t max_new, int64_t emitted, int rounds) {
  if (max_new <= 0) return 0.0;
  const double tokens_a_round = std::max(1.0, double(emitted) / double(rounds));
  return double(std::max<int64_t>(0, max_new - emitted)) / tokens_a_round;
}

bool UnifiedPlanner::heat_check_due(HeatCheckLedger* ledger, const HeatCheckAt& at) const {
  if (at.batched || at.replan_due || at.emitted < ledger->next_check_tokens) return false;
  ledger->next_check_tokens = next_heat_check_tokens(at.emitted);
  return rebalance_may_pay(at.max_new, at.emitted);
}

HeatCheckChoice UnifiedPlanner::check_heat_rebalance(HeatCheckLedger* ledger, const HeatCheckAt& at,
                                                     const HeatCheckSource& source) {
  HeatCheckChoice choice;
  // No expert to bring in: no route counts read (a copy and a wait each layer) and no candidate layout solved (some
  // 20 ms of host time on a 40-layer MoE) between the reply's rounds.
  if (source.cache_takes_every_miss || source.keeps_every_expert) return choice;
  const DecodeRoutes prefix = std::exchange(ledger->routes, source.sample_routes(at.rounds));
  if (prefix.hits.empty() || ledger->routes.hits.empty()) return choice;
  choice.elapsed_rounds = double(at.rounds - prefix.rounds);
  choice.rounds_left = rebalance_rounds_left(at.max_new, at.emitted, at.rounds);
  choice.eval = quote_mid_decode_rebalance(prefix, ledger->routes, choice.rounds_left, source);
  if (choice.eval.worth_swapping)
    ledger->pending_transfer_ms = choice.eval.transfer_ms;
  else
    ledger->routes.validated_ms = choice.eval.validated_ms;
  return choice;
}

RebalanceEval UnifiedPlanner::quote_mid_decode_rebalance(const DecodeRoutes& prefix, const DecodeRoutes& current,
                                                         double rounds_left, const HeatCheckSource& source) {
  if (!source.decode_bound || !source.speeds || !source.heat) return {};
  const RouterHits held_out = current.since(prefix);
  // A layer with a live expert cache: its rounds bring in the experts they route to.
  const std::vector<int>& cache_layers = source.cache_layers;
  if (std::all_of(held_out.begin(), held_out.end(), [&](const auto& hits) {
        return std::find(cache_layers.begin(), cache_layers.end(), hits.first) != cache_layers.end();
      }))
    return {};
  ExpertHeatTable preview_heat = *source.heat;
  const auto version = preview_heat.version();
  for (const auto& [layer, counts] : prefix.hits) preview_heat.observe_active_decode(layer, counts);
  if (preview_heat.version() == version) return {};

  PlanRequest preq = source.request();
  const RuntimeStateSnapshot& state = preq.state;
  preq.expert_heat = &preview_heat;
  const UnifiedPlan cand = solve_decode_layout(preq, source.post_ctx, /*use_cache=*/false);
  if (!cand.ok || cand.layout_hash == state.active_layout_hash) return {};

  // The solved layout owns its manifest, including the actual index mode and session binding.
  const int64_t active_ctx = std::max<int64_t>(source.post_ctx, 1);
  return evaluate_mid_decode_rebalance(state.current_layers, cand, held_out, *source.speeds,
                                       state.fixed_host_pageable_keys, active_ctx, source.estimate_step_work,
                                       current.rounds - prefix.rounds, rounds_left, source.publish_overhead_ms,
                                       prefix.validated_ms, cache_layers);
}

double layout_move_ms(const UnifiedPlan& from, const UnifiedPlan& to, const HardwareSpeeds& speeds,
                      const std::vector<DenseCpuFit>& fits) {
  const auto resident = [](const UnifiedPlan& p, const ResourceObject& o) {
    return size_t(o.id) < p.walk_plan.keep.size() && p.walk_plan.keep[size_t(o.id)] == Keep::resident;
  };
  // The MLP bytes of a layer's dense weights the plan runs on the CPU (decode_ring_carried_bytes' rule), else 0.
  const auto cpu_mlp_bytes = [&](const UnifiedPlan& p, const ResourceObject& o) -> uint64_t {
    const WalkPlan& wp = p.walk_plan;
    const size_t id = size_t(o.id);
    if (o.kind != ObjectKind::dense_weights || o.owner.kind != OwnerKind::layer || id >= wp.keep.size() ||
        wp.keep[id] != Keep::host_read || id >= wp.compute_target.size() ||
        wp.compute_target[id] != FLYX_RES_COMPUTE_CPU)
      return 0;
    for (const DenseCpuFit& f : fits)
      if (f.physical_layer == o.owner.index) return f.mlp_bytes;
    return 0;
  };
  // `from`'s weights by key: on the device, else whether in pageable memory; and whether the CPU runs their MLP.
  struct Place {
    bool resident, pageable, cpu_mlp;
  };
  std::unordered_map<uint64_t, Place> was;
  for (const ResourceObject& o : from.manifest->objects) {
    if (!is_weight_object_kind(o.kind)) continue;
    const size_t id = size_t(o.id);
    was[object_key_of(o)] = {resident(from, o), host_copy_pageable(from.walk_plan, id), cpu_mlp_bytes(from, o) > 0};
  }
  TransitionBytes tr{};
  uint64_t added = 0, evicted = 0, laid_out = 0;
  for (const ResourceObject& o : to.manifest->objects) {
    if (!is_weight_object_kind(o.kind)) continue;
    const auto it = was.find(object_key_of(o));
    if (it == was.end() || !it->second.cpu_mlp) laid_out += cpu_mlp_bytes(to, o);
    if (it == was.end()) continue;
    const bool held = resident(to, o);
    if (held && !it->second.resident) {
      (it->second.pageable ? tr.h2d_pageable_bytes : tr.h2d_pinned_bytes) += o.bytes;
      added += o.bytes;
    } else if (!held && it->second.resident) {
      evicted += o.bytes;
    }
  }
  tr.vmm_granules = exchange_vmm_granules(added, evicted, speeds);
  const double layout_ms =
      speeds.dense_cpu_repack_bytes_per_ms > 0.0 ? double(laid_out) / speeds.dense_cpu_repack_bytes_per_ms : 0.0;
  // The bind queues every copy, bounces the pageable ones through the CPU, then lays the MLPs out while the copy
  // engines run: the layout follows the bounce on the host and runs beside the copies on the link.
  const TransitionTiming t = speeds.price_transition_components(tr);
  const double copies_and_layout_ms =
      std::max({t.decode_copy_back_ms + t.kv_reload_ms, t.d2h_ms, t.cpu_bounce_ms + layout_ms});
  return copies_and_layout_ms + t.vmm_ms + t.stage_ring_alloc_ms + kLayoutGraphRecaptureMs;
}

bool holds_all_of(const UnifiedPlan& a, const UnifiedPlan& b) {
  if (a.walk_plan.disable_own_graphs != b.walk_plan.disable_own_graphs) return false;
  const auto& sa = a.walk_plan.cold_splits;
  const auto& sb = b.walk_plan.cold_splits;
  if (sa.size() != sb.size() || (!sa.empty() && std::memcmp(sa.data(), sb.data(), sa.size() * sizeof(sa[0])) != 0))
    return false;
  using Place = std::tuple<Keep, uint8_t, int8_t>;  // kept as, run on, host copy's tier
  const auto place = [](const UnifiedPlan& p, const ResourceObject& o) {
    const WalkPlan& wp = p.walk_plan;
    const size_t id = size_t(o.id);
    return Place{id < wp.keep.size() ? wp.keep[id] : Keep{},
                 id < wp.compute_target.size() ? wp.compute_target[id] : uint8_t(0),
                 id < wp.host_tier.size() ? wp.host_tier[id] : int8_t(0)};
  };
  std::unordered_map<uint64_t, Place> in_a;
  for (const ResourceObject& o : a.manifest->objects)
    if (is_weight_object_kind(o.kind)) in_a.emplace(object_key_of(o), place(a, o));
  size_t matched = 0;
  for (const ResourceObject& o : b.manifest->objects) {
    if (!is_weight_object_kind(o.kind)) continue;
    const auto it = in_a.find(object_key_of(o));
    if (it == in_a.end()) return false;
    const Place in_b = place(b, o);
    const bool more_held = std::get<0>(it->second) == Keep::resident && std::get<0>(in_b) != Keep::resident;
    if (!more_held && it->second != in_b) return false;
    ++matched;
  }
  return matched == in_a.size();
}

LayoutRoundPrices price_layout_rounds(const LayoutRounds& rounds, const UnifiedPlan& decode_plan,
                                      const ResourceManifest& manifest, int context,
                                      const std::vector<int>& cache_layers, int sessions) {
  const double hbm_bpms = std::max(rounds.speeds->gpu_hbm_bytes_per_ms, kLeastDeviceReadBytesPerMs);
  const double launch_ms = std::max(rounds.speeds->gpu_launch_overhead_ms, kLeastLaunchMs);
  // The target's share of a round: the layout's layers as price_decode_round prices them (heat-skewed distinct expert
  // reads, the CPU/GPU split's overlap, native sparse K/V), at `context`: what a longer context adds, the clock learns
  // (RoundCosts::observe).
  DecodeRoundModel round_model;
  round_model.manifest = decode_plan.manifest ? decode_plan.manifest.get() : &manifest;
  if (decode_plan.ok && round_model.manifest == decode_plan.manifest.get()) {
    round_model.walk = &decode_plan.walk_plan;
    round_model.locations = &decode_plan.object_locations;
  }
  round_model.estimate = rounds.estimate;
  round_model.heat = rounds.heat;
  round_model.speeds = rounds.speeds;
  round_model.dense_cpu = rounds.dense_cpu;
  round_model.cache_layers = &cache_layers;
  round_model.tree = rounds.model_tree;
  std::map<int, double> target_prices;  // by verified rows
  const auto target = [&](int verify_rows) -> double {
    const int r = std::max(1, verify_rows);
    if (const auto it = target_prices.find(r); it != target_prices.end()) return it->second;
    double ms = kLeastRoundMs;
    const DecodeRoundPrice near = price_decode_round(round_model, r, context);
    if (near.ok) ms = std::max(kLeastRoundMs, near.ms);
    return target_prices.emplace(r, ms).first->second;
  };
  // Every one of `sessions` sessions' rounds of `rows` rows once: those of a launch (rounds_per_launch) go out
  // together, the weights read once for them, the launches one after another.
  const int together = sessions;
  const bool shared = together > 1 && rounds_share_launch(decode_plan);
  const auto target_all = [&](int rows) -> double {
    const int r = std::max(1, rows);
    const int per_launch = rounds_per_launch(r, shared);
    const int full = together / per_launch, rest = together % per_launch;
    return double(full) * target(per_launch * r) + (rest > 0 ? target(rest * r) : 0.0);
  };

  // The drafters' weights where the placement keeps them (price_drafter_reads): every round reads those their context
  // step reads, a plain or a lookup round too, but those whose context step may wait where the backend keeps the taps
  // (context_read_rows): a round of no drafts reads them once in so many of its rows.  A drafted round reads every
  // part in each of its steps, and each step the routed experts of a drafter's own expert layer (an MTP's) it touches.
  // A manifest with none (a drafter whose weights the target's description holds): the bytes the description states,
  // from device memory.
  DrafterReadPrice drafter = price_drafter_reads(round_model);
  if (drafter.bytes <= 0.0) drafter.draft_ms = drafter.draft_hbm_ms = rounds.described_drafter_bytes / hbm_bpms;
  const auto draft_ms = [&](const LayoutRoundPlan& p) -> double {
    if (p.drafter < 0 || p.width <= 0) return 0.0;
    const double share = p.sequential && !drafter.own_experts ? kSequentialDraftStepShare : 1.0;
    const double least_ms = kLeastDraftStepBytes / hbm_bpms;
    const double step_ms = std::max(drafter.draft_ms * share, least_ms) + kDraftStepLaunches * launch_ms;
    if (p.sequential) return double(p.width) * (step_ms + drafter.experts_ms);
    return step_ms + kBlockDraftRowShare * double(p.width) *
                         (std::max(drafter.draft_hbm_ms * share, least_ms) + kDraftStepLaunches * launch_ms);
  };
  const auto undrafted_context_ms = [&](int rows) {
    if (rounds.context_read_rows <= 0) return drafter.context_ms;
    return drafter.context_ms - drafter.waiting_ms +
           drafter.waiting_ms * double(rows) / double(rounds.context_read_rows);
  };
  LayoutRoundPrices out;
  for (const LayoutRoundPlan& p : rounds.plans) {
    const bool drafts = p.drafter >= 0 && p.width > 0;
    const double context_ms = drafts ? drafter.context_ms : undrafted_context_ms(p.width + 1);
    out.ms.push_back(
        std::max(kLeastRoundMs, target_all(p.width + 1) + double(together) * (context_ms + draft_ms(p))));
  }
  for (const int k : rounds.lookup_widths)
    out.lookup_ms.push_back(target_all(k + 1) + double(together) * undrafted_context_ms(k + 1));
  return out;
}

double layout_rate(const LayoutRounds& rounds, const LayoutRoundPrices& prices, const DecodedMix& mix, int sessions) {
  double chain = 0.0;
  for (size_t i = 0; i < prices.ms.size(); ++i) {
    if (rounds.plans[i].draft_tree) continue;
    chain = std::max(chain, rounds.plans[i].tokens / prices.ms[i]);
  }
  return mixed_rate(mix, double(sessions) * chain, prices.ms, prices.lookup_ms, sessions);
}

double RoundRowsPrices::at(double r) const {
  if (rows.empty()) return 0.0;
  const size_t i = size_t(std::lower_bound(rows.begin(), rows.end(), r) - rows.begin());
  if (i == rows.size()) return ms.back();
  if (i == 0 || rows[i] == r) return ms[i];
  return ms[i - 1] + (ms[i] - ms[i - 1]) * ((r - rows[i - 1]) / (rows[i] - rows[i - 1]));
}

RoundRowsPrices round_rows_prices(const LayoutRounds& rounds, const LayoutRoundPrices& prices) {
  RoundRowsPrices scale;
  std::map<int, double> least;  // by rows
  const auto note = [&](std::vector<int>* of, int drafts, double ms) {
    const int rows = std::max(0, drafts) + 1;
    of->push_back(rows);
    const auto [it, added] = least.emplace(rows, ms);
    if (!added) it->second = std::min(it->second, ms);
  };
  for (size_t i = 0; i < std::min(rounds.plans.size(), prices.ms.size()); ++i)
    note(&scale.plan_rows, rounds.plans[i].width, prices.ms[i]);
  for (size_t k = 0; k < std::min(rounds.lookup_widths.size(), prices.lookup_ms.size()); ++k)
    note(&scale.lookup_rows, rounds.lookup_widths[k], prices.lookup_ms[k]);
  for (const auto& [rows, ms] : least) {
    scale.rows.push_back(double(rows));
    scale.ms.push_back(scale.ms.empty() ? ms : std::max(ms, scale.ms.back()));
  }
  return scale;
}

double price_equivalent_rows(const DecodedMix& block, const RoundRowsPrices& scale, double settled_rows) {
  double rounds = 0.0, ms = 0.0, least = std::numeric_limits<double>::infinity(), most = 0.0;
  const auto count = [&](const std::vector<double>& counts, const std::vector<int>& rows) {
    for (size_t i = 0; i < std::min(counts.size(), rows.size()); ++i) {
      if (!(counts[i] > 0.0)) continue;
      rounds += counts[i];
      ms += counts[i] * scale.at(rows[i]);
      least = std::min(least, double(rows[i]));
      most = std::max(most, double(rows[i]));
    }
  };
  count(block.rounds, scale.plan_rows);
  count(block.lookup_rounds, scale.lookup_rows);
  if (!(rounds > 0.0)) return std::numeric_limits<double>::quiet_NaN();
  if (least == most) return least;
  const double mean = ms / rounds;
  // Prices this close (relative) are one: the mean of equal prices is off by its rounding.
  constexpr double kSamePrice = 1e-9;
  const auto same = [&](double price) { return std::abs(price - mean) <= kSamePrice * mean; };
  const size_t n = scale.rows.size();
  size_t first = 0;
  while (first < n && scale.ms[first] < mean && !same(scale.ms[first])) ++first;
  double rows;
  if (first == n) {
    rows = scale.rows.back();
  } else if (same(scale.ms[first])) {
    size_t last = first;
    while (last + 1 < n && same(scale.ms[last + 1])) ++last;
    rows = std::clamp(settled_rows, scale.rows[first], scale.rows[last]);
  } else if (first == 0) {
    rows = scale.rows.front();
  } else {
    const double below = scale.ms[first - 1], above = scale.ms[first];
    rows = scale.rows[first - 1] +
           (scale.rows[first] - scale.rows[first - 1]) * ((mean - below) / (above - below));
  }
  return std::clamp(rows, least, most);
}

double grid_point(double x, double anchor, double least, double most) {
  x = std::clamp(x, least, most);
  double below = anchor;  // the largest anchor x kSettleStep^j not above x
  while (below > x) below /= kSettleStep;
  while (below * kSettleStep <= x) below *= kSettleStep;
  const double lower = std::max(below, least), upper = std::min(below * kSettleStep, most);
  return lower == x || upper * lower > x * x ? lower : upper;
}

double settle_on_grid(double settled, double x, double anchor, double least, double most) {
  if (!(x > 0.0) || (settled / kSettleStep < x && x < settled * kSettleStep)) return settled;
  return grid_point(x, anchor, least, most);
}

double settle_round_rows(double settled, double x, const RoundRowsPrices& scale) {
  const double added = scale.added(settled), now = scale.added(x);
  if (added / kSettleStep < now && now < added * kSettleStep) return settled;
  return settle_on_grid(settled, x, 1.0, 1.0, double(FLYX_MAX_ROWS));
}

std::vector<double> layout_round_tokens(const LayoutRounds& rounds) {
  std::vector<double> tokens;
  if (std::any_of(rounds.plans.begin(), rounds.plans.end(), [](const LayoutRoundPlan& p) { return p.drafter >= 0; }))
    for (const LayoutRoundPlan& p : rounds.plans) tokens.push_back(p.draft_tree ? 0.0 : p.tokens);
  return tokens;
}

DecodedTokenPrice layout_token_price(const LayoutRounds& rounds, const UnifiedPlan& layout, int context) {
  DecodedTokenPrice p;
  const std::vector<double> tokens = layout_round_tokens(rounds);
  if (!tokens.empty() && layout.manifest)
    p = decoded_token_price(price_layout_rounds(rounds, layout, *layout.manifest, context, /*cache_layers=*/{}).ms,
                            tokens);
  if (p.round < 0) p.ms = layout.exec_ms;
  return p;
}

BoundPassRoom UnifiedPlanner::bound_pass_room(const UnifiedPlan& decode, int64_t post_ctx, const LayoutRounds& rounds,
                                              const BoundPassFacts& facts, const BoundPassBuilders& build) {
  BoundPassRoom room;
  if (!decode.ok) return room;
  const std::optional<SessionBytes> none = build.session_bytes(0);
  if (!none) return room;
  room.priced = true;
  // Every session keeps the room, and it never takes what the full-context sessions the load holds without it need:
  // priced for those sessions or the ones the decode layouts are solved for, the more.
  BoundPassSessionPromise promise;
  promise.decode_budget = facts.decode_budgets.device_bytes;
  promise.held_bytes = decode.held_peak_bytes;
  promise.holds_every_weight = holds_every_weight(decode);
  promise.session_bytes = none->device;
  promise.bill_bytes = none->bill;
  promise.committed_sessions = std::max(1, facts.committed_sessions);
  promise.decode_sessions = facts.session_limit == 0 ? kAutomaticDecodeSessions : std::max(1, facts.session_limit);
  promise.ceiling = facts.session_limit > 0 ? facts.session_limit : facts.default_sessions;
  room.full_sessions = promise.full_sessions();
  room.sessions = uint64_t(std::max(room.full_sessions, promise.decode_sessions));
  // Before any publish has run, what one costs past its copies is timed here: solving a prompt's own layout, with the
  // decode layout it returns to, is what the two publishes solve.  On a planner of its own, its manifests built first
  // by a narrower pass; the prompt's own layout solved as without the room (the whole budget, no bound layout
  // borrowed).  A publish timed so leaves out its mapping: what the prompt's own layout maps past the decode layout is
  // priced beside it (own_layout_vmm_ms).  Its move back to the decode layout is the planner's price of that layout.
  std::optional<UnifiedPlanner> own_planner;
  if (!facts.publish_observed) own_planner.emplace();
  const uint64_t decode_need = walk_device_need(decode.walk_result);
  room.round_tokens = layout_round_tokens(rounds);
  room.base = layout_token_price(rounds, decode, kLayoutPriceContext);
  std::vector<PlanRequest> kept_rounds;
  // Widths from two rounds' rows, doubling.
  for (int rows = 2 * FLYX_MAX_ROWS; rows <= facts.widest_rows; rows *= 2) {
    const std::optional<SessionBytes> size = build.session_bytes(rows);
    if (!size) break;
    const uint64_t each = size->bill - std::min(size->bill, none->bill);
    if (each == 0) break;  // the backend keeps no room for such passes (no paged runtime, or no such passes at all)
    BoundPassWidthQuote q;
    q.rows = rows;
    q.device_bytes = each * room.sessions;
    PrefillBudgets budgets = facts.decode_budgets;
    const std::optional<uint64_t> room_budget = promise.budget_with_room(each);
    if (!room_budget) break;
    budgets.device_bytes = *room_budget;
    // The rounds' pageable expert stage covers such a pass's routed groups (WorkBatch::bound_pass_rows).
    WorkBatch round = build.work(1, 0, /*decode=*/true);
    round.bound_pass_rows = rows;
    PlanRequest req = build.request(round);
    req.state.budgets = budgets;
    req.state.decode_budgets = budgets;
    const UnifiedPlan kept_layout = solve_decode_layout(req, post_ctx, /*use_cache=*/false);
    if (!kept_layout.ok) break;
    q.token_ms = layout_token_price(rounds, kept_layout, kLayoutPriceContext).ms;
    PlanRequest pass = req;
    pass.work = build.work(rows, 0, /*decode=*/false);
    pass.work.bound_pass_rows = rows;
    if (own_planner) {
      PlanRequest own = pass;
      own.work.bound_pass_rows = 0;
      own.state.active_phase = 0;
      own.state.budgets = facts.decode_budgets;
      own.state.decode_budgets = own.state.budgets;
      if (room.quotes.empty()) {
        PlanRequest first = own;
        first.work = build.work(FLYX_MAX_ROWS, 0, /*decode=*/false);
        (void)own_planner->plan(first);
      }
      // Solved from nothing each time (the solved layouts dropped, the manifests kept), as a prompt's two publishes
      // solve the two layouts.
      std::vector<double> solves_ms;
      UnifiedPlan own_layout;
      for (int i = 0; i < kPublishSolves; ++i) {
        own_planner->clear_cache();
        const double ms = build.time_ms([&] { own_layout = own_planner->plan(own); });
        if (!own_layout.ok) break;
        solves_ms.push_back(ms);
      }
      if (own_layout.ok) {
        pass.publish_overhead_ms = publish_from_solves_ms(std::move(solves_ms));
        if (facts.vmm && facts.vmm->granule_bytes > 0) {
          const VmmCostModel& vmm = *facts.vmm;
          const uint64_t need = walk_device_need(own_layout.walk_result);
          q.extras.maps_ms =
              own_layout_vmm_ms(need, decode_need, vmm.granule_bytes,
                                vmm.map_ms_per_granule + vmm.access_ms_per_granule + vmm.unmap_ms_per_granule);
          q.extras.unmaps_ms = own_layout_vmm_ms(need, decode_need, vmm.granule_bytes, vmm.unmap_ms_per_granule);
        }
        q.extras.move_back_ms = own_layout.move_to_decode_ms;
      }
    }
    q.publish_ms = pass.publish_overhead_ms;
    kept_rounds.push_back(std::move(req));
    if (const auto saved = bound_pass_saving_ms(kept_layout, pass, rows)) q.saved_ms = *saved + q.extras.ms();
    room.quotes.push_back(q);
  }
  room.tokens = kPriorPassTokens;
  room.first_output_weight = choices_.workload.first_output_weight;
  // The end of the served context, with a width's room and without any: a decoded token on the decode layout there, and
  // the passes of a prompt that fills it.  That prompt is solved as the loop solves one, on a planner of its own (the
  // caches keep only what the load's rounds solve), the room of the sessions its budgets bill taken off them.  Its last
  // kFullPromptRows rows are solved, where the K/V is largest, and each solve is bounded: a longer prompt has a manifest
  // and a walk more for every pass, and where the host's RAM holds it at no width, the search goes on to ever narrower
  // passes.  A prompt unsolved within the bound counts as one that fits at no width.
  // The K/V a session maps outside the manifest as it grows (the MTP layer's) comes off them too: at the start of a
  // session it is empty, and no session is open here to report it.
  const int full_ctx = std::max(facts.max_ctx, 1);
  const int full_rows = std::min(full_ctx, kFullPromptRows);
  const auto less = [](PrefillBudgets b, uint64_t bytes) {
    if (b.device_bytes > 0) b.device_bytes = b.device_bytes > bytes ? b.device_bytes - bytes : 1;  // 0: unbounded
    return b;
  };
  const auto full_token_ms = [&](PlanRequest round) {
    round.state.budgets = less(round.state.budgets, none->demand);
    round.state.decode_budgets = round.state.budgets;
    const UnifiedPlan layout = solve_decode_layout(round, full_ctx, /*use_cache=*/false);
    return layout.ok ? layout_token_price(rounds, layout, full_ctx).ms : std::numeric_limits<double>::infinity();
  };
  UnifiedPlanner full_planner;
  const auto full_prompt = [&](int rows, uint64_t room_bytes, const PrefillBudgets& decode_budgets) {
    WorkBatch work = build.work(full_rows, full_ctx - full_rows, /*decode=*/false);
    work.bound_pass_rows = rows;
    PlanRequest req = build.request(work);
    req.state.active_phase = 0;
    req.prefill_policy.max_walks = kFullPromptWalks;
    req.prefill_policy.max_stay_passes = kFullPromptStayPasses;
    // No sub-batch is wider than an explicit prefill_chunk.
    if (facts.prefill_chunk > 0) req.state.max_prefill_rows = std::min(req.state.max_prefill_rows, facts.prefill_chunk);
    const uint64_t taken = room_bytes + none->demand;
    req.state.budgets = less(req.state.budgets, taken);
    req.state.decode_budgets = less(decode_budgets, none->demand);
    if (req.budget_for_shape)
      req.budget_for_shape = [live = req.budget_for_shape, less,
                              taken](const HandPlanShape& shape) -> std::optional<PrefillBudgets> {
        const auto b = live(shape);
        return b ? std::optional(less(*b, taken)) : std::nullopt;
      };
    const UnifiedPlan prompt = full_planner.plan(req);
    std::optional<HandPlanShape> shape;
    if (prompt.ok) shape = prompt.shape;
    if (shape && facts.prefill_chunk > 0)
      shape->pass_rows = std::min(shape->pass_rows > 0 ? shape->pass_rows : full_rows, facts.prefill_chunk);
    return shape;
  };
  std::optional<double> bare_token_ms;
  const auto full_token_extra_ms = [&](size_t i) {
    if (!bare_token_ms) {
      PlanRequest bare = kept_rounds[i];
      bare.work.bound_pass_rows = 0;
      bare.state.budgets = facts.decode_budgets;
      bare_token_ms = full_token_ms(bare);
    }
    return std::isfinite(*bare_token_ms) ? full_token_ms(kept_rounds[i]) - *bare_token_ms : 0.0;
  };
  std::optional<HandPlanShape> bare_prompt;
  const auto narrows_full_prompt = [&](size_t i) {
    if (!bare_prompt) bare_prompt = full_prompt(0, 0, facts.decode_budgets);
    if (!bare_prompt) return false;
    const uint64_t each = room.quotes[i].device_bytes / room.sessions;
    const auto prompt = full_prompt(room.quotes[i].rows, each * uint64_t(promise.committed_sessions),
                                    kept_rounds[i].state.budgets);
    return !prompt || narrower_prompt_passes(*prompt, *bare_prompt, full_rows);
  };
  room.rows = settle_bound_pass_rows(room.quotes, room.base.ms, room.tokens, room.first_output_weight,
                                     full_token_extra_ms, narrows_full_prompt);
  return room;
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

Workload workload_prior(bool drafts, int expected_width, const std::vector<int>& lookup_widths,
                        double first_output_weight) {
  Workload w;
  w.first_output_weight = first_output_weight;
  if (drafts) w.round_width[size_t(ReplyClass::drafted)] = expected_width;
  int& lookup = w.round_width[size_t(ReplyClass::lookup)];
  for (const int k : lookup_widths)
    if (k < FLYX_MAX_ROWS) lookup = std::max(lookup, k);
  return w;
}

Workload settle_workload(const Workload& was, const WorkloadEvidence& evidence,
                         const std::array<RoundRowsPrices, kReplyClasses>& scale, int least_pass_rows,
                         int most_pass_rows) {
  constexpr double kMostRounds = double(1 << 30);  // for each pass: no limit but the count's own
  const double least = std::max(least_pass_rows, 1), most = std::max(least, double(most_pass_rows));
  Workload now = was;
  for (size_t k = 0; k < kReplyClasses; ++k) {
    now.round_width[k] =
        int(std::lround(settle_round_rows(1.0 + was.round_width[k], evidence.round_rows[k], scale[k]))) - 1;
    now.prompt_rows[k] =
        int(std::lround(settle_on_grid(was.prompt_rows[k], evidence.pass_rows[k], 1.0, least, most)));
    now.reply_rounds[k] =
        int(std::lround(settle_on_grid(was.reply_rounds[k], evidence.pass_rounds[k], 1.0, 1.0, kMostRounds)));
  }
  const double weight = 1.0 + was.first_output_weight;
  const double settled = settle_on_grid(weight, 1.0 + evidence.first_output_weight, 1.0 + kChatFirstOutputWeight, 1.0,
                                        1.0 + kMaxFirstOutputWeight);
  if (settled != weight) now.first_output_weight = settled - 1.0;
  return now;
}

DecodeLayoutRound class_round(const Workload& workload, ReplyClass cls) {
  return {.sessions = workload.sessions, .round_width = int8_t(workload.round_width[size_t(cls)]), .cls = cls};
}

PrefillBudgets decode_home_budgets(const PlanRequest& req) {
  PrefillBudgets b = req.state.decode_budgets.value_or(req.state.budgets);
  if (b.device_bytes > req.work.pass_room_bytes) b.device_bytes -= req.work.pass_room_bytes;
  return b;
}

int round_launches(int sessions, int round_rows, bool shares_launch) {
  const int per_launch = rounds_per_launch(round_rows, shares_launch);
  return (sessions + per_launch - 1) / per_launch;
}

int pass_geometry_rows(const PlanRequest& req, int rows) {
  const int min_shape = std::min({rows, widest_sub_pass(req), std::max(req.state.min_shape_rows, 1)});
  return std::min(rows, std::max({min_shape, 4096, 2}));
}

PassFootprint pass_footprint(const ResourceManifest& lo, const ResourceManifest& hi, int hi_rows,
                             const KeySet& home_resident, uint64_t granule) {
  const auto workspace_peak = [](const ResourceManifest& m) {
    uint64_t peak = 0;
    for (const auto& s : m.steps) peak = std::max(peak, s.workspace_bytes());
    return double(peak);
  };
  const auto row_result_peak = [](const ResourceManifest& m) {
    uint64_t peak = 0;
    for (const auto& s : m.steps) {
      uint64_t step_sum = 0;
      for (const auto& u : s.uses) {
        if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
        const auto& o = m.objects[size_t(u.object)];
        if (o.kind == ObjectKind::row_result || o.kind == ObjectKind::feature_tap) step_sum += o.bytes;
      }
      peak = std::max(peak, step_sum);
    }
    return double(peak);
  };
  PassFootprint f;
  const double ws_lo = workspace_peak(lo), act_lo = row_result_peak(lo);
  const double more_rows = double(hi_rows - 1);
  f.ws_per_row = std::max(0.0, (workspace_peak(hi) - ws_lo) / more_rows);
  f.ws_base = std::max(0.0, ws_lo - f.ws_per_row);
  f.act_per_row = std::max(0.0, (row_result_peak(hi) - act_lo) / more_rows);
  f.act_base = std::max(0.0, act_lo - f.act_per_row);

  const WalkIndex index(hi);
  for (const auto& o : hi.objects) {
    if (o.kind != ObjectKind::kv_exact && o.kind != ObjectKind::recurrent_state) continue;
    const uint64_t committed = index.committed_bytes(size_t(o.id), granule);
    f.kv_bytes += committed;
    if (home_resident.count(object_key_of(o)) == 0) f.kv_off_home_bytes += committed;
  }
  uint64_t step_before = 0;
  for (const auto& s : hi.steps) {
    uint64_t weights = 0, kv = 0;
    for (const auto& u : s.uses) {
      if (u.object < 0 || size_t(u.object) >= hi.objects.size()) continue;
      const ObjectKind kind = hi.objects[size_t(u.object)].kind;
      if (is_weight_kind(kind)) weights += u.bytes;
      else if (kind == ObjectKind::kv_exact || kind == ObjectKind::kv_draft) kv += u.bytes;
    }
    f.weight_pair_bytes = std::max(f.weight_pair_bytes, step_before + weights);
    step_before = weights;
    f.kv_step_bytes = std::max(f.kv_step_bytes, kv);
  }
  return f;
}

double low_zone_bytes(const PassFootprint& f, uint64_t carried_prefill_bytes, int pass_rows, int kernel_rows) {
  const double workspace = f.ws_base + f.ws_per_row * double(kernel_rows);
  const double row_results = f.act_base + f.act_per_row * double(pass_rows);
  return double(carried_prefill_bytes) + double(f.weight_pair_bytes) + workspace + row_results +
         double(std::max(f.kv_step_bytes, f.kv_bytes - f.kv_off_home_bytes));
}

PassCharge pass_charge(int sessions, double first_output_weight, const HardwareSpeeds& speeds) {
  const double all = double(sessions);
  const double link = std::max(speeds.pcie_h2d_bytes_per_ms, 1.0);
  const double device = std::max(speeds.gpu_hbm_bytes_per_ms, 1.0);
  return {.back = all / link, .read = (all + first_output_weight) * std::max(0.0, 1.0 / link - 1.0 / device)};
}

PassRoomQuote quote_pass_room(const UnifiedPlan& layout, const KeySet& session_resident, const KeySet& read_weights,
                              uint64_t pass_read_bytes, double low_zone, uint64_t pass_budget,
                              const PassCharge& charge, int reply_rounds, int launches) {
  PassRoomQuote q;
  if (pass_budget == 0 || !layout.manifest) return q;
  q.quoted = true;
  for (const ResourceObject& o : layout.manifest->objects) {
    if (!is_weight_kind(o.kind) || o.bytes == 0 || size_t(o.id) >= layout.walk_plan.keep.size() ||
        layout.walk_plan.keep[size_t(o.id)] != Keep::resident)
      continue;
    const uint64_t key = object_key_of(o);
    if (session_resident.count(key) != 0) continue;
    q.weight_bytes += align_pool_slot(o.bytes);
    if (read_weights.count(key) != 0) q.read_bytes += align_pool_slot(o.bytes);
  }
  q.weight_room_bytes = uint64_t(std::llround(std::max(0.0, double(pass_budget) - low_zone)));
  q.displaced_bytes =
      uint64_t(std::llround(prefill::displaced_bytes(double(q.weight_bytes), low_zone, double(pass_budget))));
  q.link_read_bytes = pass_read_bytes - std::min({pass_read_bytes, q.weight_room_bytes, q.read_bytes});
  q.pass_ms = charge.back * double(q.displaced_bytes) + charge.read * double(q.link_read_bytes);
  if (reply_rounds > 0) q.reply_ms = q.pass_ms + double(reply_rounds) * double(launches) * layout.exec_ms;
  return q;
}

PassShed pass_room_shed(std::vector<PassShedItem> items, uint64_t displaced, uint64_t past_room,
                        const PassCharge& charge, int reply_rounds, int launches) {
  std::stable_sort(items.begin(), items.end(),
                   [](const PassShedItem& a, const PassShedItem& b) { return a.saves < b.saves; });
  const double rounds = double(reply_rounds) * double(launches);
  PassShed shed, best;
  const auto take = [&](uint64_t bytes, double net_ms_a_byte) {
    shed.bytes += bytes;
    shed.saves_ms += net_ms_a_byte * double(bytes);
    if (shed.saves_ms > best.saves_ms) best = shed;
  };
  for (const PassShedItem& item : items) {
    if (displaced == 0) break;
    if (item.saves <= 0.0) continue;
    const uint64_t bytes = std::min(item.bytes, displaced);
    const uint64_t spares_no_read = item.read ? std::min(bytes, past_room) : bytes;
    const double net = charge.back - rounds * item.saves;
    take(spares_no_read, net);
    take(bytes - spares_no_read, net - charge.read);
    if (item.read) past_room -= spares_no_read;
    displaced -= bytes;
  }
  return best;
}

bool serves_alone(const PreparedLayout& one, const PassRoomQuote& one_for_other, const PreparedLayout& other) {
  return holds_all_of(one.plan, other.plan) && (!other.pass.quoted || one_for_other.pass_ms <= other.pass.pass_ms);
}

void price_prepared_layout(PreparedLayout* layout, const LayoutRounds& rounds, const UnifiedPlan& plan,
                           const ResourceManifest& manifest, int context, const std::vector<int>& cache_layers,
                           const LayoutRoundPrices* one) {
  const int sessions = layout->round.sessions;
  layout->prices = one ? *one : price_layout_rounds(rounds, plan, manifest, context, cache_layers);
  layout->together =
      sessions > 1 ? price_layout_rounds(rounds, plan, manifest, context, cache_layers, sessions) : layout->prices;
}

std::vector<double> prepared_rates(const std::vector<PreparedLayout>& layouts, const LayoutRounds& rounds,
                                   const DecodedMix& mix, const std::vector<LayoutTimes>& times, int here,
                                   double passes) {
  std::vector<double> rates(layouts.size());
  for (size_t i = 0; i < layouts.size(); ++i) {
    const double priced = layout_rate(rounds, layouts[i].together, mix, layouts[i].round.sessions);
    rates[i] = i < times.size() ? times[i].rate(priced) : priced;
  }
  if (here < 0 || !(passes > 0.0) || !(mix.tokens > 0.0) || !layouts[size_t(here)].pass.quoted) return rates;
  const PreparedLayout& in = layouts[size_t(here)];
  const double sessions = double(in.round.sessions);
  for (size_t i = 0; i < layouts.size(); ++i) {
    const PreparedLayout& l = layouts[i];
    if (int(i) == here || l.round.cls != in.round.cls || !l.pass.quoted) continue;
    const double ms = mix.tokens / rates[i] + passes * (l.pass.pass_ms - in.pass.pass_ms) / sessions;
    rates[i] = ms > 0.0 ? mix.tokens / ms : std::numeric_limits<double>::infinity();
  }
  return rates;
}

int fastest_layout(const std::vector<double>& rates, int but) {
  int best = -1;
  for (int i = 0; i < int(rates.size()); ++i)
    if (i != but && (best < 0 || rates[size_t(i)] > rates[size_t(best)])) best = i;
  return best;
}

int start_layout(const std::vector<PreparedLayout>& layouts, const LayoutRounds& rounds) {
  return layouts.size() < 2 ? 0 : fastest_layout(prepared_rates(layouts, rounds, DecodedMix{}));
}

double least_resident_saving(const std::vector<PreparedLayout>& layouts, ReplyClass cls) {
  const bool own = std::any_of(layouts.begin(), layouts.end(),
                               [&](const PreparedLayout& l) { return l.round.cls == cls; });
  double least = std::numeric_limits<double>::infinity();
  for (const PreparedLayout& l : layouts)
    if (!own || l.round.cls == cls) least = std::min(least, l.least_saves);
  return least;
}

bool preparation_needed(const Workload& was, const Workload& now, const std::vector<PreparedLayout>& layouts,
                        double back) {
  for (size_t k = 0; k < kReplyClasses; ++k) {
    if (was.round_width[k] != now.round_width[k]) return true;
    if (now.prompt_rows[k] <= 0 ||
        (was.prompt_rows[k] == now.prompt_rows[k] && was.reply_rounds[k] == now.reply_rounds[k] &&
         was.first_output_weight == now.first_output_weight))
      continue;
    const ReplyClass cls = ReplyClass(k);
    int own = 0;
    bool room = false;
    for (const PreparedLayout& l : layouts) {
      if (l.round.cls != cls) continue;
      ++own;
      room |= l.round.pass_room_mib > 0;
    }
    if (room || own > 1) return true;
    if (now.reply_rounds[k] > 0 && double(now.reply_rounds[k]) * least_resident_saving(layouts, cls) < back)
      return true;
  }
  return false;
}

PreparedMerge merge_prepared(std::vector<PreparedLayout> old, const std::vector<LayoutTimes>& times,
                             const std::vector<LayoutRental>& rentals, int entered,
                             std::vector<PreparedLayout> fresh, int twin) {
  PreparedMerge m;
  PreparedLayout& in = old[size_t(entered)];
  const auto class_times = [&](ReplyClass cls) {
    if (in.round.cls == cls) return LayoutTimes(times[size_t(entered)].factor());
    for (size_t i = 0; i < old.size(); ++i)
      if (old[i].round.cls == cls) return LayoutTimes(times[i].factor());
    return LayoutTimes();
  };
  for (const PreparedLayout& l : fresh) m.times.push_back(class_times(l.round.cls));
  m.layouts = std::move(fresh);
  m.kept.assign(m.layouts.size(), false);
  m.rentals.assign(m.layouts.size(), {});
  for (size_t i = 0; i < m.layouts.size(); ++i)
    for (size_t j = 0; j < old.size(); ++j)
      if (int(i) != twin && int(j) != entered && old[j].round == m.layouts[i].round) m.rentals[i] = rentals[j];
  if (twin >= 0) {
    PreparedLayout& l = m.layouts[size_t(twin)];
    if (l.round != in.round) m.next_round = l.round;
    in.pass = l.pass;
    in.passed_over = l.passed_over;
    in.least_saves = l.least_saves;
    in.move_ms = std::move(l.move_ms);
    l = std::move(in);
    m.times[size_t(twin)] = times[size_t(entered)];
    m.kept[size_t(twin)] = true;
    m.entered = twin;
    return m;
  }
  m.entered = m.stale = int(m.layouts.size());
  m.layouts.push_back(std::move(in));
  m.times.push_back(times[size_t(entered)]);
  m.rentals.push_back({});
  m.kept.push_back(true);
  return m;
}

double round_count(const DecodedMix& mix) {
  double rounds = 0.0;
  for (const double n : mix.lookup_rounds) rounds += n;
  for (const double n : mix.rounds) rounds += n;
  return rounds;
}

DecodedMix decoded_since(const DecodedMix& now, const DecodedMix& then) {
  DecodedMix d = now;
  // A stop string can take back tokens given before `then`.
  d.tokens = std::max(0.0, d.tokens - then.tokens);
  d.lookup_tokens = std::clamp(d.lookup_tokens - then.lookup_tokens, 0.0, d.tokens);
  d.round_tokens = std::clamp(d.round_tokens - then.round_tokens, 0.0, d.tokens - d.lookup_tokens);
  d.ms -= then.ms;
  const auto less = [](std::vector<double>& counts, const std::vector<double>& earlier) {
    for (size_t k = 0; k < std::min(counts.size(), earlier.size()); ++k) counts[k] -= earlier[k];
  };
  less(d.lookup_rounds, then.lookup_rounds);
  less(d.rounds, then.rounds);
  return d;
}

ReplyEstimates reply_estimates(const DecodeMeasurements& m) {
  ReplyEstimates e{.first_output_weight = m.prior_weight, .queued = m.queued};
  if (m.generations > 0) {
    e.reply_tokens = m.generation_tokens / double(m.generations);
    e.decode_rounds = m.generation_rounds / double(m.generations);
  }
  if (m.shown > 0) e.tokens_until_shown = m.shown_tokens / double(m.shown);
  if (m.begun > 0) e.first_output_weight = m.begun_weight / double(m.begun);
  return e;
}

MoveWaiters move_waiters(const ReplyEstimates& e, const ReplyObjective& o, bool shown, int given, double ahead) {
  if (shown) return {.queued = e.queued};
  return {.first_output_weight = o.first_output_weight,
          .unshown_tokens = std::min(std::max(ahead, 0.0), tokens_to_show(e.tokens_until_shown, given)),
          .queued = e.queued};
}

void ConversationReturns::arrived(int came_for, int ranked) {
  const int reached = came_for > 0 ? came_for : ranked;
  if (reached > int(ranks_.size())) ranks_.resize(size_t(reached));
  for (int rank = 1; rank <= reached; ++rank) {
    Rank& r = ranks_[size_t(rank - 1)];
    r.reached = kArrivalKeep * r.reached + 1.0;
    r.came = kArrivalKeep * r.came + (rank == came_for ? 1.0 : 0.0);
  }
}

std::vector<double> ConversationReturns::comes_for(int sessions) const {
  std::vector<double> chances;
  for (int rank = 1; rank <= sessions; ++rank) {
    // The prior's 1 / (2 sessions) a rank, of the requests that passed those before it.
    const double prior = 1.0 / double(2 * sessions - rank + 1);
    const Rank r = rank <= int(ranks_.size()) ? ranks_[size_t(rank - 1)] : Rank{};
    chances.push_back((r.came + kPriorArrivals * prior) / (r.reached + kPriorArrivals));
  }
  return chances;
}

double return_chance(const std::vector<double>& comes_for, int rank) {
  double gone = 1.0;
  for (size_t at = size_t(std::max(rank, 1)); at <= comes_for.size(); ++at) gone *= 1.0 - comes_for[at - 1];
  return 1.0 - gone;
}

double keeping_ms(const std::vector<double>& comes_for, int rank, double saves_ms, double out_ms, double back_ms) {
  const int sessions = int(comes_for.size());
  saves_ms = std::max(saves_ms, 0.0);
  std::vector<double> reaches(comes_for.size() + 1, 1.0);  // by rank - 1: the share of requests that pass those before
  for (size_t at = 0; at < comes_for.size(); ++at) reaches[at + 1] = reaches[at] * (1.0 - comes_for[at]);
  // From the last rank up: what one beside a request costs from there on, the cheaper of leaving at that request and
  // staying until one comes for it or passes it to the next rank.
  double next = out_ms, returns = 0.0;
  for (int at = sessions; at >= std::max(rank, 1); --at) {
    const double comes = comes_for[size_t(at - 1)], reached = reaches[size_t(at - 1)];
    returns = comes + (1.0 - comes) * returns;
    const double here = std::min(out_ms + returns * back_ms, saves_ms / reached + (1.0 - comes) * next);
    // The next request after this one comes for it (nothing more), passes it, or comes for one before it.
    if (at == std::max(rank, 1)) return reached * (1.0 - comes) * next + (1.0 - reached) * here;
    next = here;
  }
  return out_ms;
}

double PromptPrice::ms(int rows) const {
  if (rows <= 0) return 0.0;
  const int passes = (rows - 1) / std::max(pass_rows, 1) + 1;
  return passes * pass_ms + (rows - passes) * row_ms;
}

ReplyRounds reply_rounds(const ReplyEstimates& e, int reply_tokens) {
  const double all = std::min(double(std::max(reply_tokens, 0)), e.decode_rounds);
  // The prompt's last pass gives the first token.
  const double a_token = e.reply_tokens > 0.0 ? e.decode_rounds / e.reply_tokens : 1.0;
  return {.all = all, .unshown = std::min(all, std::max(e.tokens_until_shown - 1.0, 0.0) * a_token)};
}

ParkingGain parking_gain(const IdleStates& idle, const IdleStateQuote& without, const ReplyEstimates& replies) {
  const PromptPrice& gone = without.prompt.priced() ? without.prompt : idle.prompt;
  const int kept_rows = without.prompt_rows + without.shared_rows;
  const double round_ms = idle.round_ms - without.round_ms, prompt_ms = idle.prompt.ms(kept_rows);
  const auto saves = [&](int reply_tokens, double weight, int rows) {
    const ReplyRounds rounds = reply_rounds(replies, reply_tokens);
    return (rounds.all + weight * rounds.unshown) * round_ms + (1.0 + weight) * (prompt_ms - gone.ms(rows));
  };
  return {.now_ms = saves(idle.reply_tokens, idle.objective.first_output_weight, without.prompt_rows),
          .later_ms = saves(std::numeric_limits<int>::max(), replies.first_output_weight, kept_rows)};
}

LayoutChoice weigh_prepared_layouts(const std::vector<PreparedLayout>& layouts, int here, double solve_ms,
                                    const DecodeWeighing& w, const LayoutRounds& rounds,
                                    std::vector<LayoutTimes>* times, std::vector<LayoutRental>* rentals) {
  const PreparedLayout& in = layouts[size_t(here)];
  // A generation timed decoded alone: its rounds at a session's prices of them.
  (*times)[size_t(here)].note(w.timed.ms, rounds_ms(w.timed, in.prices.ms, in.prices.lookup_ms, 1));
  const std::vector<double> rates = prepared_rates(layouts, rounds, w.mix, *times, here, w.passes);
  LayoutChoice c;
  int there = -1;
  double most = 0.0;
  for (size_t i = 0; i < layouts.size(); ++i) {
    if (int(i) == here) continue;
    LayoutRental& rental = (*rentals)[i];
    const double rate = rates[size_t(here)], other = rates[i], move_ms = in.move_ms[i] + solve_ms;
    const double lost_ms = rental.lost_ms();
    const MoveTiming timing = rental.leave(w.mix.tokens, rate, other, move_ms, w.ahead, w.who);
    if (timing == MoveTiming::stay) continue;
    const double gain = lost_ms + (w.mix.tokens + std::max(0.0, w.ahead)) * (1.0 / rate - 1.0 / other) - move_ms;
    if (there >= 0 && !(gain > most)) continue;
    there = int(i);
    most = gain;
    c.timing = timing;
  }
  if (there < 0) there = fastest_layout(rates, here);
  c.from = here;
  c.to = there;
  c.from_class = in.round.cls;
  c.to_class = layouts[size_t(there)].round.cls;
  c.rate = rates[size_t(here)];
  c.other = rates[size_t(there)];
  c.factor = (*times)[size_t(here)].factor();
  c.other_factor = (*times)[size_t(there)].factor();
  c.move_ms = in.move_ms[size_t(there)] + solve_ms;
  c.from_room_mib = in.round.pass_room_mib;
  c.to_room_mib = layouts[size_t(there)].round.pass_room_mib;
  c.ahead = w.ahead;
  c.lost_ms = c.timing == MoveTiming::now ? c.move_ms : (*rentals)[size_t(there)].lost_ms();
  if (c.timing == MoveTiming::now) rentals->assign(rentals->size(), {});
  return c;
}

LayoutChoice weigh_session_layouts(const SessionsQuote& quote, int current, double solve_ms, const DecodeWeighing& w,
                                   const LayoutRounds& rounds, LayoutRental* rental) {
  LayoutChoice c;
  c.from = current;
  c.to = w.together;
  c.rate = layout_rate(rounds, quote.current, w.mix, w.together);
  c.other = layout_rate(rounds, quote.measured, w.mix, w.together);
  c.move_ms = quote.move_ms + solve_ms;
  c.ahead = w.ahead;
  c.timing = rental->leave(w.mix.tokens, c.rate, c.other, c.move_ms, w.ahead, w.who);
  c.lost_ms = c.timing == MoveTiming::now ? c.move_ms : rental->lost_ms();
  return c;
}

void UnifiedPlanner::start_workload(bool drafts, int expected_width, const std::vector<int>& lookup_widths,
                                    double first_output_weight) {
  choices_ = {};
  choices_.workload = workload_prior(drafts, expected_width, lookup_widths, first_output_weight);
  decode_round_ = class_round(choices_.workload, expected_class(drafts));
  std::lock_guard<std::mutex> lock(measured_mu_);
  measured_.prior_weight = first_output_weight;
  choices_.counts.begun_at = measured_.begun;
  choices_.counts.weight_at = measured_.begun_weight;
}

void UnifiedPlanner::clear_choices() {
  choices_ = {};
  decode_solve_ms_ = 0.0;
  decode_round_ = DecodeLayoutRound{};
  forget_in_flight();
  std::lock_guard<std::mutex> lock(measured_mu_);
  measured_ = {};
}

DecodeLayoutRound UnifiedPlanner::whole_budget_round() const {
  DecodeLayoutRound round = choices_.next_round.value_or(decode_round());
  round.pass_room_mib = 0;
  return round;
}

void UnifiedPlanner::enter_layout(int i) {
  // One left with its next round not taken is entered again for it.
  if (choices_.next_round) choices_.prepared[size_t(choices_.entered)].round = *choices_.next_round;
  choices_.next_round.reset();
  choices_.entered = i;
  decode_round_ = choices_.prepared[size_t(i)].round;
}

void UnifiedPlanner::take_scales(const LayoutRounds& rounds) {
  std::vector<RoundRowsPrices> prices;
  for (const PreparedLayout& l : choices_.prepared) prices.push_back(round_rows_prices(rounds, l.prices));
  for (size_t k = 0; k < kReplyClasses; ++k) {
    const double rows = 1.0 + choices_.workload.round_width[k];
    size_t of = 0;
    for (size_t i = 1; i < prices.size(); ++i) {
      const bool own = choices_.prepared[i].round.cls == ReplyClass(k);
      if (own || (choices_.prepared[of].round.cls != ReplyClass(k) && prices[i].at(rows) < prices[of].at(rows))) of = i;
    }
    choices_.scale[k] = prices[of];
  }
}

LayoutsTaken UnifiedPlanner::take_decode_layouts(std::vector<PreparedLayout> layouts, const LayoutRounds& rounds,
                                                 double solve_ms) {
  choices_.prepared = std::move(layouts);
  // Solved anew: what replies took in the last ones tells none.
  choices_.times.assign(choices_.prepared.size(), {});
  choices_.rentals.assign(choices_.prepared.size(), {});
  choices_.stale = -1;
  choices_.next_round.reset();
  take_scales(rounds);
  forget_in_flight();
  decode_solve_ms_ = solve_ms;
  enter_layout(start_layout(choices_.prepared, rounds));
  LayoutsTaken taken;
  taken.entered = choices_.entered;
  if (choices_.prepared.size() > 1) taken.rates = prepared_rates(choices_.prepared, rounds, {});
  for (const PreparedLayout& l : choices_.prepared)
    taken.layouts.push_back({.round = l.round, .move_ms = l.move_ms, .pass = l.pass, .passed_over = l.passed_over});
  return taken;
}

LayoutsTaken UnifiedPlanner::prepare_load_layouts(const PlanRequest& req, int64_t post_ctx, UnifiedPlan decode,
                                                  double solve_ms, const LayoutRounds& rounds, UnifiedPlan* entered) {
  std::optional<LayoutsTaken::SolvedRound> solved;
  if (decode.ok && decode.manifest) solved = {.ms = decode.exec_ms, .off_gpu = bytes_off_gpu(decode)};
  LayoutsTaken taken =
      take_decode_layouts(prepare_decode_layouts(req, post_ctx, std::move(decode), choices_.workload, rounds,
                                                 kLayoutPriceContext, /*cache_layers=*/nullptr),
                          rounds, solve_ms);
  taken.solved = solved;
  *entered = std::exchange(choices_.prepared[size_t(choices_.entered)].plan, {});
  std::lock_guard<std::mutex> lock(measured_mu_);
  measured_.least_pass_rows = least_weighed_pass_rows(req.state.min_shape_rows, req.work.bound_pass_rows);
  // A prompt adds no more rows than a pass takes at most, nor than its context holds.
  if (req.state.max_prefill_rows > 0) measured_.most_pass_rows = req.state.max_prefill_rows;
  if (req.work.max_ctx > 0)
    measured_.most_pass_rows = int(std::min<int64_t>(measured_.most_pass_rows, req.work.max_ctx));
  return taken;
}

LayoutRoundPrices UnifiedPlanner::price_published_layouts(const LayoutRounds& rounds, const UnifiedPlan& published,
                                                          const interfaces::ResourceManifest& manifest, int context,
                                                          const std::vector<int>& cache_layers) {
  LayoutRoundPrices seeded = price_layout_rounds(rounds, published, manifest, context, cache_layers);
  std::vector<PreparedLayout>& prepared = choices_.prepared;
  if (prepared.empty()) return seeded;
  price_prepared_layout(&prepared[size_t(choices_.entered)], rounds, published, manifest, context, cache_layers,
                        &seeded);
  // A layout not entered is held until now, for this price alone.
  for (size_t i = 0; i < prepared.size(); ++i) {
    if (int(i) == choices_.entered) continue;
    if (const UnifiedPlan other = std::exchange(prepared[i].plan, {}); other.ok && other.manifest)
      price_prepared_layout(&prepared[i], rounds, other, *other.manifest, context, cache_layers);
  }
  take_scales(rounds);
  return seeded;
}

void UnifiedPlanner::generation_decoded(const DecodedMix& reply, const DecodedMix& since) const {
  std::lock_guard<std::mutex> lock(measured_mu_);
  measured_.decoded.add(since);
  if (since.ms > 0.0) measured_.timed.add(since);
  if (!(reply.tokens > 0.0)) return;
  measured_.generation_tokens += reply.tokens;
  measured_.generation_rounds += round_count(reply);
  ++measured_.generations;
}

void UnifiedPlanner::prompt_passed(int rows) const {
  std::lock_guard<std::mutex> lock(measured_mu_);
  if (rows < measured_.least_pass_rows) return;
  measured_.passes += 1.0;
  measured_.pass_rows += double(rows);
}

int UnifiedPlanner::least_pass_rows() const {
  std::lock_guard<std::mutex> lock(measured_mu_);
  return measured_.least_pass_rows;
}

void UnifiedPlanner::note_first_shown(int given) const {
  std::lock_guard<std::mutex> lock(measured_mu_);
  measured_.shown_tokens += double(given);
  ++measured_.shown;
}

void UnifiedPlanner::reply_begun(const ReplyObjective& objective) const {
  std::lock_guard<std::mutex> lock(measured_mu_);
  measured_.begun_weight += objective.first_output_weight;
  ++measured_.begun;
}

void UnifiedPlanner::request_admitted(int came_for, int ranked, double queued, bool goes_on) const {
  std::lock_guard<std::mutex> lock(measured_mu_);
  if (!goes_on) measured_.returns.arrived(came_for, ranked);
  measured_.behind.admitted(queued);
}

void UnifiedPlanner::sessions_decoding(double now_ms, int decoding) const {
  std::lock_guard<std::mutex> lock(measured_mu_);
  measured_.concurrency.note(now_ms, decoding);
}

void UnifiedPlanner::requests_queued(double weight) const {
  std::lock_guard<std::mutex> lock(measured_mu_);
  measured_.queued = weight;
}

ReplyEstimates UnifiedPlanner::reply_estimates() const {
  std::lock_guard<std::mutex> lock(measured_mu_);
  return plan::reply_estimates(measured_);
}

DecodeHomeChoice UnifiedPlanner::weigh_decode_layouts(const DecodeHome& home) {
  using Preparation = DecodeHomeChoice::WorkloadSettled::Preparation;
  DecodeHomeChoice c;
  DecodeWeighing& w = c.weighing;
  DecodeConcurrency concurrency;  // as measured before it is taken
  double begun = 0.0, begun_weight = 0.0;
  int generations = 0;  // ended by now
  int least_pass_rows = 0, most_pass_rows = 0;
  {
    std::lock_guard<std::mutex> lock(measured_mu_);
    generations = measured_.generations;
    std::swap(w.mix, measured_.decoded);
    std::swap(w.timed, measured_.timed);
    if (w.mix.tokens > 0.0) {
      const ReplyEstimates replies = plan::reply_estimates(measured_);
      w.ahead = tokens_ahead(replies, home.budget);
      w.who = move_waiters(replies, home.objective, home.first_output_shown, home.given, w.ahead);
      concurrency = measured_.concurrency;
      w.together = measured_.concurrency.take();
      w.passes = std::exchange(measured_.passes, 0.0);
      w.pass_rows = std::exchange(measured_.pass_rows, 0.0);
      begun = measured_.begun;
      begun_weight = measured_.begun_weight;
      least_pass_rows = measured_.least_pass_rows;
      most_pass_rows = measured_.most_pass_rows;
    }
  }
  std::optional<LayoutRounds> asked;
  const std::function<const LayoutRounds&()> rounds = [&]() -> const LayoutRounds& {
    if (!asked) asked = home.rounds();
    return *asked;
  };
  // Decoding enters a layout prepared here at a later weighing at the earliest: prepared once a first output that
  // weighs is shown, none enters later for it.  It waits for the output of the reply it first waited in alone.
  const auto prepare_where_due = [&] {
    if (!choices_.prepare_due) return;
    c.prepare_once_shown = !home.first_output_shown && home.objective.first_output_weight > 0.0 &&
                           choices_.prepare_waits_from.value_or(generations) == generations;
    if (c.prepare_once_shown) {
      choices_.prepare_waits_from = generations;
      return;
    }
    choices_.prepare_due = false;
    choices_.prepare_waits_from.reset();
    c.prepared = prepare_settled(home, rounds());
  };
  if (!c.weighed()) {  // nothing decoded since the last weighing
    prepare_where_due();
    take_next_round(home);
    return c;
  }
  // On copies: a move that waits for the reply's first output leaves the losses and the factors as they were, and gives
  // back what was taken above, beside what was measured since.  The rentals keep only since when it waits.
  LayoutRental sessions_rental = choices_.sessions_rental;
  std::vector<LayoutRental> rentals = choices_.rentals;
  std::vector<LayoutTimes> times = choices_.times;
  const auto wait_until_shown = [&] {
    c.once_shown = true;
    choices_.sessions_rental.keep_wait(sessions_rental);
    for (size_t i = 0; i < rentals.size(); ++i) choices_.rentals[i].keep_wait(rentals[i]);
    DecodedMix decoded = w.mix, timed = w.timed;
    std::lock_guard<std::mutex> lock(measured_mu_);
    decoded.add(measured_.decoded);
    timed.add(measured_.timed);
    measured_.decoded = std::move(decoded);
    measured_.timed = std::move(timed);
    measured_.concurrency.give_back(concurrency);
    measured_.passes += w.passes;
    measured_.pass_rows += w.pass_rows;
    return c;
  };
  // What was decoded settles the workload, on a copy too.
  WorkloadCounts counts = choices_.counts;
  std::optional<DecodeHomeChoice::WorkloadSettled> settled;
  if (!choices_.prepared.empty())
    settled = settle_blocks(w, begun, begun_weight, least_pass_rows, most_pass_rows, &counts);
  // The sessions first: a move there prepares the layouts again for them.  None measured (no scheduler counts them:
  // the C API's generations): the layouts stay solved for one.
  if (w.together > 0 && w.together != choices_.workload.sessions) {
    const MoveTiming timing =
        weigh_sessions(home, rounds, settled ? settled->now : choices_.workload, &sessions_rental, &c);
    if (timing == MoveTiming::now) {
      choices_.counts = std::move(counts);
      choices_.prepare_due = false;
      choices_.prepare_waits_from.reset();
      if (settled) settled->prepare = Preparation::with_sessions;
      c.settled = std::move(settled);
      return c;
    }
    if (timing == MoveTiming::once_shown) return wait_until_shown();
  } else {
    sessions_rental.forget();  // the entered layout is the one for them
  }
  if (choices_.prepared.size() > 1) {
    c.drafters = weigh_prepared_layouts(choices_.prepared, choices_.entered, decode_solve_ms_, w, rounds(), &times,
                                        &rentals);
    if (c.drafters->timing == MoveTiming::once_shown) return wait_until_shown();
  }
  choices_.sessions_rental = sessions_rental;
  choices_.rentals = std::move(rentals);
  choices_.times = std::move(times);
  choices_.counts = std::move(counts);
  if (c.drafters && c.drafters->timing == MoveTiming::now) {
    enter_layout(c.drafters->to);
    c.install = choices_.prepared[size_t(choices_.entered)].prices;
    if (choices_.stale >= 0) {  // left, and the last: no other's index moves
      choices_.prepared.pop_back();
      choices_.times.pop_back();
      choices_.rentals.pop_back();
      for (PreparedLayout& l : choices_.prepared) l.move_ms.pop_back();
      choices_.stale = -1;
    }
  }
  if (settled) {
    choices_.workload = settled->now;
    const double back =
        pass_charge(settled->now.sessions, settled->now.first_output_weight, *rounds().speeds).back;
    for (size_t k = 0; k < kReplyClasses; ++k)
      if (settled->closed[k] && settled->now.prompt_rows[k] > 0)
        settled->shed_margin[k] = double(settled->now.reply_rounds[k]) *
                                  least_resident_saving(choices_.prepared, ReplyClass(k)) / back;
    choices_.prepare_due |= preparation_needed(settled->was, settled->now, choices_.prepared, back);
    if (choices_.prepare_due) settled->prepare = Preparation::now;
    c.settled = std::move(settled);
  }
  prepare_where_due();
  if (c.settled && c.prepare_once_shown) c.settled->prepare = Preparation::once_shown;
  take_next_round(home);
  return c;
}

std::optional<DecodeHomeChoice::WorkloadSettled> UnifiedPlanner::settle_blocks(
    const DecodeWeighing& w, double begun, double begun_weight, int least_pass_rows, int most_pass_rows,
    WorkloadCounts* counts) const {
  const Workload& was = choices_.workload;
  DecodeHomeChoice::WorkloadSettled settled{.was = was};
  WorkloadBlock& block = counts->blocks[size_t(decode_round().cls)];
  block.rounds += round_count(w.mix);
  block.passes += w.passes;
  block.pass_rows += w.pass_rows;
  counts->kinds[size_t(ReplyClass::lookup)].add({.lookup_rounds = w.mix.lookup_rounds});
  if (constexpr size_t k = size_t(ReplyClass::drafted); decode_round().cls == ReplyClass::drafted) {
    DecodedMix drafted{.rounds = w.mix.rounds};
    for (size_t i = 0; i < std::min(drafted.rounds.size(), choices_.scale[k].plan_rows.size()); ++i)
      if (choices_.scale[k].plan_rows[i] <= 1) drafted.rounds[i] = 0.0;  // plain decoding's
    counts->kinds[k].add(drafted);
  }
  WorkloadEvidence evidence;
  for (size_t k = 0; k < kReplyClasses; ++k) {
    WorkloadBlock& b = counts->blocks[k];
    const double rounds = b.rounds;
    if (rounds < kPriorDecodeRounds) continue;
    settled.closed[k] = true;
    settled.rounds[k] = rounds;
    settled.passes[k] = b.passes;
    if (b.passes > 0.0) evidence.pass_rows[k] = b.pass_rows / b.passes;
    double& since_pass = counts->rounds_since_pass[k];
    since_pass += rounds;
    if (b.passes > 0.0)
      evidence.pass_rounds[k] = std::exchange(since_pass, 0.0) / b.passes;
    else  // no pass yet: the rounds for one are these or more
      evidence.pass_rounds[k] = std::max(since_pass, double(was.reply_rounds[k]));
    b = {};
  }
  for (size_t k = 0; k < kReplyClasses; ++k) {
    DecodedMix& kind = counts->kinds[k];
    const double rounds = round_count(kind);
    if (rounds < kPriorDecodeRounds) continue;
    settled.kind_rounds[k] = rounds;
    evidence.round_rows[k] = price_equivalent_rows(kind, choices_.scale[k], 1.0 + was.round_width[k]);
    kind = {};
  }
  counts->weight_rounds += round_count(w.mix);
  if (counts->weight_rounds >= kPriorDecodeRounds) {
    settled.replies = begun - counts->begun_at;
    if (settled.replies > 0.0)
      evidence.first_output_weight = (begun_weight - counts->weight_at) / settled.replies;
    counts->weight_rounds = 0.0;
    counts->begun_at = begun;
    counts->weight_at = begun_weight;
  }
  settled.now = settle_workload(was, evidence, choices_.scale, least_pass_rows, most_pass_rows);
  if (settled.now == was) return std::nullopt;
  return settled;
}

MoveTiming UnifiedPlanner::weigh_sessions(const DecodeHome& home, const std::function<const LayoutRounds&()>& rounds,
                                          const Workload& workload, LayoutRental* rental,
                                          DecodeHomeChoice* choice) {
  const int current = choices_.workload.sessions, together = choice->weighing.together;
  // Both leave a prompt pass the room the layout decoding is in leaves it: the sessions are weighed, not the room,
  // which is weighed as the layouts are prepared.
  const DecodeLayoutRound in = decode_round();
  DecodeLayoutRound measured = class_round(workload, in.cls);
  measured.sessions = together;
  PlanRequest here = home.request(), there = here;
  in.stamp(&here);
  DecodeLayoutRound beside = measured;
  beside.pass_room_mib = in.pass_room_mib;
  beside.stamp(&there);
  const int64_t post_ctx = here.work.post_ctx();
  const UnifiedPlan from = solve_decode_layout(here, post_ctx);
  UnifiedPlan to = solve_decode_layout(there, post_ctx);
  if (!from.ok || !to.ok || !from.manifest || !to.manifest) return MoveTiming::stay;
  const LayoutRounds& r = rounds();
  const std::vector<DenseCpuFit> no_fits;
  // Both for the sessions that decoded together, on the layers the published expert cache serves, as the prepared
  // layouts are priced (price_published_layouts).
  const auto priced = [&](const UnifiedPlan& p) {
    return price_layout_rounds(r, p, *p.manifest, kLayoutPriceContext, home.cache_layers, together);
  };
  const SessionsQuote quote{.current = priced(from),
                            .measured = priced(to),
                            .move_ms = layout_move_ms(from, to, *r.speeds, r.dense_cpu ? *r.dense_cpu : no_fits)};
  LayoutRental weighed = *rental;
  const LayoutChoice weighing = weigh_session_layouts(quote, current, decode_solve_ms_, choice->weighing, r, &weighed);
  if (weighing.timing == MoveTiming::now && in.pass_room_mib > 0) {
    measured.stamp(&there);
    to = solve_decode_layout(there, post_ctx);
    if (!to.ok || !to.manifest) return MoveTiming::stay;
  }
  *rental = weighed;
  choice->sessions = weighing;
  if (weighing.timing != MoveTiming::now) return weighing.timing;
  choices_.sessions_rental = *rental;
  choices_.workload = workload;
  choices_.workload.sessions = together;
  choice->taken = take_decode_layouts(prepare_decode_layouts(there, post_ctx, std::move(to), choices_.workload, r,
                                                             home.prices_at, &home.cache_layers),
                                      r, decode_solve_ms_);
  // Priced on the layers the published expert cache serves, no plan is read again.
  for (PreparedLayout& layout : choices_.prepared) layout.plan = {};
  choice->install = choices_.prepared[size_t(choices_.entered)].prices;
  return MoveTiming::now;
}

DecodeHomeChoice::LayoutsPrepared UnifiedPlanner::prepare_settled(const DecodeHome& home, const LayoutRounds& rounds) {
  DecodeHomeChoice::LayoutsPrepared done;
  PlanRequest at = home.request(), here = at;
  const int64_t post_ctx = at.work.post_ctx();
  const DecodeLayoutRound in = decode_round();
  in.stamp(&at);
  class_round(choices_.workload, in.cls).stamp(&here);
  // The layout decoding is in, as this home publishes it.  What a launch on the bound layout reads (bound_decode) is
  // left as it was where that layout serves this home, else as this solve leaves it.
  auto last = last_decode_;
  auto kept = kept_;
  auto anchors = anchors_;
  const bool bound = bound_decode(at) != nullptr;
  const UnifiedPlan entered = solve_decode_layout(at, post_ctx);
  if (!bound) {
    last = last_decode_;
    kept = kept_;
    anchors = anchors_;
  }
  UnifiedPlan first;
  std::vector<PreparedLayout> fresh;
  if (entered.ok && entered.manifest) first = solve_decode_layout(here, post_ctx);
  if (first.ok && first.manifest)
    fresh = prepare_decode_layouts(here, post_ctx, std::move(first), choices_.workload, rounds, home.prices_at,
                                   &home.cache_layers);
  if (fresh.empty()) {
    done.error = !entered.error.empty() ? entered.error : !first.error.empty() ? first.error : "no layout solved";
  } else {
    int twin = -1;
    for (size_t i = 0; i < fresh.size(); ++i) {
      const PreparedLayout& l = fresh[i];
      if (l.round.cls == in.cls && l.round.pass_room_mib == in.pass_room_mib && holds_all_of(l.plan, entered) &&
          holds_all_of(entered, l.plan))
        twin = int(i);
    }
    std::vector<PreparedLayout> old = std::move(choices_.prepared);
    if (twin < 0) {
      PreparedLayout& stays = old[size_t(choices_.entered)];
      quote_class_pass(&stays, entered, at, choices_.workload);
      const std::vector<DenseCpuFit> no_fits;
      const std::vector<DenseCpuFit>& fits = rounds.dense_cpu ? *rounds.dense_cpu : no_fits;
      stays.move_ms.clear();
      for (PreparedLayout& l : fresh) {
        stays.move_ms.push_back(layout_move_ms(entered, l.plan, *rounds.speeds, fits));
        l.move_ms.push_back(layout_move_ms(l.plan, entered, *rounds.speeds, fits));
      }
      stays.move_ms.push_back(0.0);
    }
    PreparedMerge merged =
        merge_prepared(std::move(old), choices_.times, choices_.rentals, choices_.entered, std::move(fresh), twin);
    choices_.prepared = std::move(merged.layouts);
    choices_.times = std::move(merged.times);
    choices_.rentals = std::move(merged.rentals);
    choices_.entered = merged.entered;
    choices_.stale = done.stale = merged.stale;
    choices_.next_round = merged.next_round;
    done.kept = std::move(merged.kept);
    // Priced on the layers the published expert cache serves, no plan is read again.
    for (PreparedLayout& l : choices_.prepared) {
      l.plan = {};
      done.room_mib.push_back(l.round.pass_room_mib);
      done.classes.push_back(l.round.cls);
    }
  }
  last_decode_ = std::move(last);
  kept_ = kept;
  anchors_ = std::move(anchors);
  return done;
}

void UnifiedPlanner::take_next_round(const DecodeHome& home) {
  if (!choices_.next_round) return;
  PlanRequest at = home.request();
  if (bound_decode(at)) return;
  // What stays published where the layout bound is this home's too.
  UnifiedPlan stays;
  if (at.state.active_phase == 1) stays = solve_decode_layout(at, at.work.post_ctx());
  choices_.next_round->stamp(&at);
  const UnifiedPlan next = solve_decode_layout(at, at.work.post_ctx());
  if (!next.ok || !next.manifest || !fits_decode_budgets(next, at)) return;
  if (stays.ok && stays.manifest && stays.layout_hash == at.state.active_layout_hash && holds_all_of(stays, next) &&
      holds_all_of(next, stays))
    return;
  enter_layout(choices_.entered);
}

std::optional<UnifiedPlanner::PromptPassShape> UnifiedPlanner::prompt_pass_shape(const PlanRequest& req, int rows) {
  PlanRequest prompt = req;
  prompt.work.rows = rows;
  prompt.work.is_decode_round = false;
  PromptPassShape shape;
  shape.rows = pass_geometry_rows(prompt, rows);
  shape.pass_rows = std::min(shape.rows, widest_sub_pass(prompt));
  if (prompt.work.max_ctx > 0)
    prompt.work.pos_begin =
        std::min(prompt.work.pos_begin, std::max<int64_t>(0, int64_t(prompt.work.max_ctx) - shape.rows));
  // The width ranking's two geometry manifests, by its requests and slots (plan_request).
  const auto manifest_of = [&](int n) {
    ManifestRequest mr = make_manifest_request(prompt, n, /*is_decode=*/false, ManifestOrder::pass_by_pass, 0, n);
    // Where the pass is, not where the session bound is.
    mr.pos_begin = std::max<int64_t>(prompt.work.pos_begin, 0);
    mr.context = std::max<int64_t>(prompt.work.max_ctx, prompt.work.post_ctx());
    return manifest_for(prompt, mr, n == 1 ? 2 : 3);
  };
  shape.lo = manifest_of(1);
  shape.hi = manifest_of(shape.rows);
  if (shape.lo->objects.empty() || shape.hi->objects.empty()) return std::nullopt;
  const auto budgets =
      budgets_of(prompt, HandPlanShape{shape.pass_rows, ManifestOrder::pass_by_pass, 0, shape.pass_rows});
  if (!budgets) return std::nullopt;
  shape.budget_bytes = min_device_budget(budgets->device_bytes, prompt.state.decode_budgets);
  if (shape.budget_bytes == 0) return std::nullopt;
  shape.carried_prefill_bytes = budgets->carried_prefill_bytes;
  for (const auto& step : shape.hi->steps) {
    for (const auto& u : step.uses) {
      if (u.object < 0 || size_t(u.object) >= shape.hi->objects.size()) continue;
      const ResourceObject& o = shape.hi->objects[size_t(u.object)];
      if (!is_weight_kind(o.kind)) continue;
      const uint64_t key = object_key_of(o);
      const bool gathered = o.kind == ObjectKind::embed_weights && u.read_in_place_bytes > 0 &&
                            u.read_in_place_bytes < o.bytes && !prompt.state.pageable_weight(key);
      if (gathered) continue;
      if (shape.read_weights.insert(key).second && prompt.state.session_resident_keys.count(key) == 0)
        shape.read_bytes += align_pool_slot(o.bytes);
    }
  }
  return shape;
}

PassRoomQuote UnifiedPlanner::quote_layout_for_pass(const UnifiedPlan& layout, const PlanRequest& at,
                                                    const PromptPassShape& shape, const PassCharge& charge,
                                                    int reply_rounds, int sessions) const {
  const PassFootprint footprint =
      pass_footprint(*shape.lo, *shape.hi, shape.rows, layout.resident_keys, held_granule_of(at.state));
  const double low_zone = low_zone_bytes(footprint, shape.carried_prefill_bytes, shape.pass_rows, shape.pass_rows);
  PassRoomQuote quote = quote_pass_room(layout, at.state.session_resident_keys, shape.read_weights, shape.read_bytes,
                                        low_zone, shape.budget_bytes, charge, reply_rounds,
                                        round_launches(sessions, layout.shape.rows, rounds_share_launch(layout)));
  quote.pass_rows = shape.pass_rows;
  return quote;
}

std::optional<UnifiedPlanner::PromptPassShape> UnifiedPlanner::quote_class_pass(PreparedLayout* layout,
                                                                                const UnifiedPlan& plan,
                                                                                const PlanRequest& req,
                                                                                const Workload& workload) {
  layout->pass = layout->passed_over = {};
  layout->least_saves = std::numeric_limits<double>::infinity();
  if (!plan.ok || !plan.manifest) return std::nullopt;
  for (const ResidentValue& v : plan.resident_values)
    if (v.saves > 0.0 &&
        req.state.session_resident_keys.count(object_key_of(plan.manifest->objects[size_t(v.object)])) == 0)
      layout->least_saves = std::min(layout->least_saves, v.saves);
  const size_t k = size_t(layout->round.cls);
  const int rows = workload.prompt_rows[k];
  // A prompt the width ranking does not shape runs on the decode layout, or in the room its session keeps on it.
  if (!req.speeds || !req.speeds->valid() ||
      rows < least_weighed_pass_rows(req.state.min_shape_rows, req.work.bound_pass_rows))
    return std::nullopt;
  PlanRequest at = req;
  layout->round.stamp(&at);
  std::optional<PromptPassShape> shape = prompt_pass_shape(at, rows);
  if (shape)
    layout->pass = quote_layout_for_pass(
        plan, at, *shape, pass_charge(workload.sessions, workload.first_output_weight, *at.speeds),
        workload.reply_rounds[k], workload.sessions);
  return shape;
}

double UnifiedPlanner::pass_room_end_extra_ms(const PlanRequest& req, const DecodeLayoutRound& whole,
                                              const DecodeLayoutRound& cut, int64_t post_ctx) {
  const int64_t end = req.work.max_ctx;
  if (end <= post_ctx) return 0.0;
  PlanRequest at = req;
  if (at.kv_outside_manifest) {
    const uint64_t now = at.kv_outside_manifest(at.work.decode_demand_end(post_ctx));
    const uint64_t then = at.kv_outside_manifest(at.work.decode_demand_end(end));
    PrefillBudgets& budgets = at.state.decode_budgets ? *at.state.decode_budgets : at.state.budgets;
    const uint64_t grown = then - std::min(then, now);
    if (budgets.device_bytes > 0)  // 0: unbounded
      budgets.device_bytes = budgets.device_bytes > grown ? budgets.device_bytes - grown : 1;
  }
  whole.stamp(&at);
  const UnifiedPlan without = solve_decode_layout(at, end, /*use_cache=*/false);
  if (!without.ok) return 0.0;
  // A room the budget does not hold is not taken off it (decode_home_budgets): nothing to solve beside it.
  constexpr double kNoPlace = std::numeric_limits<double>::infinity();
  cut.stamp(&at);
  if (at.work.pass_room_bytes >= at.state.decode_budgets.value_or(at.state.budgets).device_bytes) return kNoPlace;
  const UnifiedPlan with = solve_decode_layout(at, end, /*use_cache=*/false);
  if (!with.ok || with.takes_pass_room || !fits_decode_budgets(with, at)) return kNoPlace;
  return with.exec_ms - without.exec_ms;
}

void UnifiedPlanner::weigh_pass_room(PreparedLayout* layout, const PlanRequest& req, int64_t post_ctx,
                                     const Workload& workload, std::optional<PromptPassShape>* shape) {
  const UnifiedPlan& whole = layout->plan;
  *shape = quote_class_pass(layout, whole, req, workload);
  const int reply_rounds = workload.reply_rounds[size_t(layout->round.cls)];
  if (!*shape || reply_rounds <= 0 || layout->pass.displaced_bytes == 0) return;
  PlanRequest at = req;
  layout->round.stamp(&at);
  const PassCharge charge = pass_charge(workload.sessions, workload.first_output_weight, *at.speeds);

  std::vector<PassShedItem> items;
  for (const ResidentValue& v : whole.resident_values) {
    const ResourceObject& o = whole.manifest->objects[size_t(v.object)];
    const uint64_t key = object_key_of(o);
    if (at.state.session_resident_keys.count(key) != 0) continue;
    items.push_back({align_pool_slot(o.bytes), v.saves, (*shape)->read_weights.count(key) != 0});
  }
  const uint64_t past_room =
      layout->pass.read_bytes - std::min(layout->pass.read_bytes, layout->pass.weight_room_bytes);
  const PassShed shed =
      pass_room_shed(std::move(items), layout->pass.displaced_bytes, past_room, charge, reply_rounds,
                     round_launches(workload.sessions, whole.shape.rows, rounds_share_launch(whole)));
  if (shed.bytes == 0) return;

  // The room is the budget the layout leaves free and the bytes shed: the shed alone would solve the same layout
  // wherever it leaves some free.
  const uint64_t budget = decode_home_budgets(at).device_bytes;
  const uint64_t need = walk_device_need(whole.walk_result);
  const uint64_t admitted = need - std::min(need, whole.lent_graph_bytes);
  const uint64_t keep = admitted - std::min(admitted, shed.bytes);
  const uint64_t granule = effective_pool_granule(at.state);
  const uint64_t room = ceil_granules(budget - std::min(budget, keep), granule) * granule;
  const uint64_t room_mib = ceil_granules(room, kPassRoomUnitBytes);
  if (room_mib == 0 || room_mib > UINT16_MAX || room_mib * kPassRoomUnitBytes >= budget) return;
  DecodeLayoutRound cut = layout->round;
  cut.pass_room_mib = uint16_t(room_mib);
  PlanRequest there = at;
  cut.stamp(&there);
  UnifiedPlan solved = solve_decode_layout(there, post_ctx);
  if (!solved.ok || !solved.manifest || solved.takes_pass_room || solved.layout_hash == whole.layout_hash) return;
  PassRoomQuote quote = quote_layout_for_pass(solved, there, **shape, charge, reply_rounds, workload.sessions);
  // The room stays as the context fills: a round costs the dearer of its two ends, the far one priced only for a cut
  // that pays at this one.
  if (quote.reply_ms < layout->pass.reply_ms) {
    const double round_ms = dearer_position_ms(
        solved.exec_ms, whole.exec_ms, pass_room_end_extra_ms(at, layout->round, cut, post_ctx));
    quote.reply_ms += double(reply_rounds) *
                      double(round_launches(workload.sessions, solved.shape.rows, rounds_share_launch(solved))) *
                      (round_ms - solved.exec_ms);
  }
  if (quote.reply_ms < layout->pass.reply_ms) {
    layout->passed_over = layout->pass;
    layout->round = cut;
    layout->plan = std::move(solved);
    layout->pass = quote;
  } else {
    layout->passed_over = quote;
  }
}

std::vector<PreparedLayout> UnifiedPlanner::prepare_decode_layouts(const PlanRequest& req, int64_t post_ctx,
                                                                   UnifiedPlan decode, const Workload& workload,
                                                                   const LayoutRounds& rounds, int context,
                                                                   const std::vector<int>* cache_layers) {
  const ReplyClass own = reply_class(req.work);
  std::vector<PreparedLayout> layouts;
  if (!decode.ok) {
    layouts.push_back({.round = class_round(workload, own), .plan = std::move(decode)});
    return layouts;
  }
  // A load of rounds of a stated width with a drafter runs no plain round.
  const bool plain_rounds = std::any_of(rounds.plans.begin(), rounds.plans.end(),
                                        [](const LayoutRoundPlan& p) { return p.width == 0; });
  for (const ReplyClass cls : {ReplyClass::drafted, ReplyClass::plain, ReplyClass::lookup}) {
    const DecodeLayoutRound round = class_round(workload, cls);
    if (cls == own) {
      layouts.push_back({.round = round, .plan = std::move(decode)});
      continue;
    }
    if ((cls == ReplyClass::drafted && !req.work.speculation) || (cls == ReplyClass::plain && !plain_rounds) ||
        (cls == ReplyClass::lookup && round.round_width <= 0))
      continue;
    PlanRequest there = req;
    round.stamp(&there);
    if (UnifiedPlan solved = solve_decode_layout(there, post_ctx); solved.ok)
      layouts.push_back({.round = round, .plan = std::move(solved)});
  }
  std::vector<std::optional<PromptPassShape>> shapes(layouts.size());
  for (size_t i = 0; i < layouts.size(); ++i) weigh_pass_room(&layouts[i], req, post_ctx, workload, &shapes[i]);
  const auto served_by = [&](size_t i, const PreparedLayout& one) {
    PassRoomQuote for_other;
    if (shapes[i])
      for_other = quote_layout_for_pass(one.plan, req, *shapes[i],
                                        pass_charge(workload.sessions, workload.first_output_weight, *req.speeds), 0,
                                        workload.sessions);
    return serves_alone(one, for_other, layouts[i]);
  };
  for (size_t i = layouts.size() - 1; i > 0; --i)
    for (size_t j = 0; j < layouts.size(); ++j) {
      if (j == i || !served_by(i, layouts[j])) continue;
      layouts.erase(layouts.begin() + std::ptrdiff_t(i));
      shapes.erase(shapes.begin() + std::ptrdiff_t(i));
      break;
    }
  // Before a layout is published, each on the layers its solve gave the expert cache.  Priced without them, a fresh
  // load's rounds read every cold expert they route to over the bus, a cost the layouts share that hides what the
  // drafter's place makes them differ by.
  const std::vector<DenseCpuFit> no_fits;
  const std::vector<DenseCpuFit>& fits = rounds.dense_cpu ? *rounds.dense_cpu : no_fits;
  for (size_t i = 0; i < layouts.size(); ++i) {
    PreparedLayout& l = layouts[i];
    price_prepared_layout(&l, rounds, l.plan, *l.plan.manifest, context,
                          cache_layers ? *cache_layers : l.plan.expert_cache_layers);
    l.move_ms.assign(layouts.size(), 0.0);
    for (size_t j = 0; j < layouts.size(); ++j)
      if (j != i) l.move_ms[j] = layout_move_ms(l.plan, layouts[j].plan, *rounds.speeds, fits);
  }
  return layouts;
}

RebalanceEval heat_layout_gap(const UnifiedPlan& plan, const ExpertHeatTable& heat, const HardwareSpeeds& speeds,
                              const KeySet& pageable_keys, int64_t active_ctx,
                              const EstimateWorkForStepFn& estimate_step_work, double publish_overhead_ms) {
  if (!plan.ok || !plan.manifest || plan.layers.empty()) return {};
  UnifiedPlan ranked;
  ranked.ok = true;
  ranked.manifest = plan.manifest;
  ranked.shape = plan.shape;
  ranked.layers = plan.layers;
  RouterHits shares;
  std::vector<int> order;
  for (LayerResidency2D& l : ranked.layers) {
    const int p = l.physical_layer, n = l.total_experts;
    if (p < 0 || n <= 0) continue;
    std::vector<uint64_t>& counts = shares[p];
    if (counts.empty()) {
      counts.resize(size_t(n));
      constexpr double kHitsPerShare = 1e6;  // a share as RouterHits counts, to a millionth
      for (int e = 0; e < n; ++e)
        counts[size_t(e)] = uint64_t(std::llround(heat.expert_share(p, e, n) * kHitsPerShare));
    }
    const size_t keep = std::min(l.resident_expert_ids.size(), size_t(n));
    if (keep == 0) continue;
    order.resize(size_t(n));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return counts[size_t(a)] > counts[size_t(b)]; });
    l.resident_expert_ids.assign(order.begin(), order.begin() + std::ptrdiff_t(keep));
  }
  return evaluate_mid_decode_rebalance(plan.layers, ranked, shares, speeds, pageable_keys, active_ctx,
                                       estimate_step_work, 0.0, 0.0, publish_overhead_ms, 0.0,
                                       plan.expert_cache_layers);
}

// ---- Rounds of several sessions

namespace {

constexpr double kMinMs = 1e-6;
constexpr double kNegInf = -std::numeric_limits<double>::infinity();
constexpr double kSameCapMs = 1e-9;       // drafting times this close are one cap
constexpr size_t kMostCapCombos = 64;     // more combinations of caps than this: one, of unbounded caps
constexpr int kTangentPasses = 6;         // the most passes, each around the batch's time the last one gave
constexpr double kTangentSettled = 1e-6;  // a pass that moves that time by no more (relative) is the last
constexpr double kOneBatchMargin = 1e-6;  // log U: the one batch wins by more than rounding

// The session's preferred option, its first where it marks none.
size_t preferred_of(const std::vector<BatchOption>& options) {
  for (size_t k = 0; k < options.size(); ++k)
    if (options[k].preferred) return k;
  return 0;
}

int rows_of(const BatchOption& c) { return c.width + 1; }
double log_tokens(const BatchOption& c) { return std::log(std::max(1.0, c.expected_tokens)); }

// The sessions planned together, each with a round that may share a batch: session i's candidates are sessions[at[i]].
struct Joint {
  const BatchCostModel& cost;
  double turn_ms;  // the host's turn
  const std::vector<std::vector<BatchOption>>& sessions;
  std::vector<size_t> at;
  size_t size() const { return at.size(); }
  const std::vector<BatchOption>& cands(size_t i) const { return sessions[at[i]]; }
};

// Plan A: each session's preferred round, First-Fit Decreasing packed into batches of at most FLYX_MAX_ROWS rows (a
// round that may not share a batch goes out alone).
struct PreferredPlan {
  std::vector<ScheduledBatch> batches;
  double score = 0.0;   // log U
  bool lookup = false;  // a lookup round that may share a batch is among the preferred rounds
};

// Plan B: one batch of every session's round.
struct OneBatch {
  bool found = false;
  double score = kNegInf;    // log U
  std::vector<size_t> pick;  // per session: its candidate
};

// Objective: proportional fairness, log U = (1/m) sum log(E_i) - log(T_total), i.e. geometric mean of every session's
// expected tokens per millisecond.  Equals E/T for solo and identical sessions, and trims low-marginal-return tail
// drafts without starving lower-acceptance sessions.  A launch that holds a lookup round costs the host's turn too.
PreferredPlan plan_preferred(const Joint& joint) {
  const BatchCostModel& cost = joint.cost;
  const double inv_m = 1.0 / static_cast<double>(joint.size());
  PreferredPlan plan;
  double log_e = 0.0, ms = 0.0;
  struct FfdItem {
    size_t session;
    size_t option;
    const BatchOption* cand;
    int rows;
  };
  std::vector<FfdItem> ffd;
  ffd.reserve(joint.size());
  for (size_t s : joint.at) {
    const size_t k = preferred_of(joint.sessions[s]);
    const BatchOption& p = joint.sessions[s][k];
    log_e += log_tokens(p);
    if (!p.batchable) {
      ms += std::max(kMinMs, p.solo_ms);
      if (p.lookup) ms += joint.turn_ms;
      plan.batches.push_back({{{s, k}}});
    } else {
      ffd.push_back({s, k, &p, rows_of(p)});
      plan.lookup = plan.lookup || p.lookup;
    }
  }
  std::stable_sort(ffd.begin(), ffd.end(), [](const FfdItem& a, const FfdItem& b) { return a.rows > b.rows; });
  struct Bin {
    std::vector<ScheduledRound> items;
    std::vector<const BatchOption*> cands;
    int rows = 0;
    bool lookup = false;
  };
  std::vector<Bin> bins;
  for (const FfdItem& item : ffd) {
    size_t placed = bins.size();
    for (size_t b = 0; b < bins.size(); ++b) {
      if (bins[b].rows + item.rows <= FLYX_MAX_ROWS) {
        placed = b;
        break;
      }
    }
    if (placed == bins.size()) bins.push_back({});
    bins[placed].items.push_back({item.session, item.option});
    bins[placed].cands.push_back(item.cand);
    bins[placed].rows += item.rows;
    bins[placed].lookup = bins[placed].lookup || item.cand->lookup;
  }
  for (auto& bin : bins) {
    const double draft = cost.shared_draft_ms(bin.cands);
    ms += cost.batch_ms(bin.rows, static_cast<int>(bin.items.size()), draft) + (bin.lookup ? joint.turn_ms : 0.0);
    plan.batches.push_back({std::move(bin.items)});
  }
  plan.score = inv_m * log_e - std::log(std::max(kMinMs, ms));
  return plan;
}

// Plan B's first stage, the others first: the one batch with the best log U, by an exact cap-enumerated
// tangent-linearized DP.  Under shared_draft_ms, each drafter d pays (1 - alpha) * max_d + alpha * sum_d.  Enumerating
// the small set of distinct max_d caps turns the remaining objective into an exact separable additive DP
//   sum_i ((1/m) log(E_i) - alpha * draft_i / T_ref) - (target_ms(R) + (1 - alpha) * cap) / T_ref
// over total rows R in 1..FLYX_MAX_ROWS; every reachable R is scored on the exact non-linear log U.  A session in
// `later` is planned by its rounds other than lookup rounds; a session whose rounds that may share a batch are all
// lookup rounds, by those.  No session takes fewer rows than its least_rows.
OneBatch plan_others_first(const Joint& joint, const std::vector<int>& least_rows, const std::vector<char>& later) {
  const BatchCostModel& cost = joint.cost;
  const size_t m = joint.size();
  const double inv_m = 1.0 / static_cast<double>(m);
  OneBatch one;
  one.pick.assign(m, 0);

  // Collect active drafters and their distinct candidate draft_ms values (including 0.0).
  struct DrafterCaps {
    int drafter = -1;
    std::vector<double> caps;
  };
  std::vector<DrafterCaps> drafter_caps;
  for (size_t i = 0; i < m; ++i) {
    for (const BatchOption& c : joint.cands(i)) {
      if (!c.batchable || c.drafter < 0) continue;
      const double g = cost.draft_ms(c);
      if (g <= 0.0) continue;
      auto it = std::find_if(drafter_caps.begin(), drafter_caps.end(),
                             [&](const DrafterCaps& dc) { return dc.drafter == c.drafter; });
      if (it == drafter_caps.end()) {
        drafter_caps.push_back({c.drafter, {0.0, g}});
      } else {
        it->caps.push_back(g);
      }
    }
  }
  size_t total_combos = 1;
  for (auto& dc : drafter_caps) {
    std::sort(dc.caps.begin(), dc.caps.end());
    dc.caps.erase(std::unique(dc.caps.begin(), dc.caps.end(),
                              [](double a, double b) { return std::abs(a - b) <= kSameCapMs; }),
                  dc.caps.end());
    total_combos = total_combos <= kMostCapCombos ? total_combos * dc.caps.size() : kMostCapCombos + 1;
  }
  std::vector<std::vector<double>> cap_combos;
  if (drafter_caps.empty()) {
    cap_combos.push_back({});
  } else if (total_combos <= kMostCapCombos) {
    cap_combos.push_back({});
    for (const auto& dc : drafter_caps) {
      std::vector<std::vector<double>> next;
      next.reserve(cap_combos.size() * dc.caps.size());
      for (const auto& prefix : cap_combos)
        for (double v : dc.caps) {
          next.push_back(prefix);
          next.back().push_back(v);
        }
      cap_combos = std::move(next);
    }
  } else {
    cap_combos.emplace_back(drafter_caps.size(), std::numeric_limits<double>::infinity());
  }

  std::vector<std::array<double, FLYX_MAX_ROWS + 1>> dp(m + 1);
  std::vector<std::array<int, FLYX_MAX_ROWS + 1>> pick(m + 1);
  std::vector<size_t> cur_pick(m, 0);
  std::vector<const BatchOption*> picked(m, nullptr);

  for (const auto& caps : cap_combos) {
    auto allowed = [&](size_t i, const BatchOption& c) {
      if (!c.batchable || (c.lookup && later[i])) return false;
      const int rc = rows_of(c);
      if (rc <= 0 || rc > FLYX_MAX_ROWS || rc < least_rows[i]) return false;
      if (c.drafter < 0) return true;
      const double g = cost.draft_ms(c);
      if (g <= 0.0) return true;
      for (size_t d = 0; d < drafter_caps.size(); ++d)
        if (drafter_caps[d].drafter == c.drafter) return g <= caps[d] + kSameCapMs;
      return true;
    };

    // Each session's narrowest allowed round (of equally narrow ones the likeliest): the first T_ref.
    int min_rows_sum = 0;
    double init_log_e = 0.0;
    std::vector<size_t> min_pick(m, 0);
    bool feasible = true;
    for (size_t i = 0; i < m; ++i) {
      const auto& cands = joint.cands(i);
      size_t best_k = cands.size();
      int min_r = FLYX_MAX_ROWS + 1;
      for (size_t k = 0; k < cands.size(); ++k) {
        if (!allowed(i, cands[k])) continue;
        const int r = rows_of(cands[k]);
        if (r < min_r || (r == min_r && cands[k].expected_tokens > cands[best_k].expected_tokens)) {
          min_r = r;
          best_k = k;
        }
      }
      if (best_k == cands.size()) {
        feasible = false;
        break;
      }
      min_rows_sum += min_r;
      min_pick[i] = best_k;
      picked[i] = &cands[best_k];
      init_log_e += log_tokens(cands[best_k]);
    }
    if (!feasible || min_rows_sum > FLYX_MAX_ROWS) continue;

    double t_ref = cost.batch_ms(min_rows_sum, static_cast<int>(m), cost.shared_draft_ms(picked));
    const double init_u = inv_m * init_log_e - std::log(t_ref);
    if (!one.found || init_u > one.score) {
      one.found = true;
      one.score = init_u;
      one.pick = min_pick;
    }

    for (int iter = 0; iter < kTangentPasses; ++iter) {
      const double inv_t = 1.0 / t_ref;
      for (size_t i = 0; i <= m; ++i) {
        dp[i].fill(kNegInf);
        pick[i].fill(-1);
      }
      dp[0][0] = 0.0;
      for (size_t i = 0; i < m; ++i) {
        const auto& cands = joint.cands(i);
        for (size_t k = 0; k < cands.size(); ++k) {
          const BatchOption& c = cands[k];
          if (!allowed(i, c)) continue;
          const int rc = rows_of(c);
          const double val = inv_m * log_tokens(c) - inv_t * (BatchCostModel::kSharedDraftShare * cost.draft_ms(c));
          for (int r = 0; r + rc <= FLYX_MAX_ROWS; ++r) {
            if (dp[i][size_t(r)] == kNegInf) continue;
            const double cand_val = dp[i][size_t(r)] + val;
            if (cand_val > dp[i + 1][size_t(r + rc)]) {
              dp[i + 1][size_t(r + rc)] = cand_val;
              pick[i + 1][size_t(r + rc)] = static_cast<int>(k);
            }
          }
        }
      }

      double iter_best = kNegInf;
      double iter_t = t_ref;
      for (int R = min_rows_sum; R <= FLYX_MAX_ROWS; ++R) {
        if (dp[m][size_t(R)] == kNegInf) continue;
        int r = R;
        double sum_log_e = 0.0;
        for (size_t i = m; i-- > 0;) {
          const size_t k = static_cast<size_t>(pick[i + 1][size_t(r)]);
          cur_pick[i] = k;
          const BatchOption& c = joint.cands(i)[k];
          picked[i] = &c;
          sum_log_e += log_tokens(c);
          r -= rows_of(c);
        }
        const double t = cost.batch_ms(R, static_cast<int>(m), cost.shared_draft_ms(picked));
        const double u = inv_m * sum_log_e - std::log(t);
        if (u > iter_best) {
          iter_best = u;
          iter_t = t;
        }
        if (u > one.score) {
          one.score = u;
          one.pick = cur_pick;
        }
      }
      if (std::abs(iter_t - t_ref) <= kTangentSettled * t_ref) break;
      t_ref = iter_t;
    }
  }
  return one;
}

// Plan B's second stage, lookup rounds in the rows the others leave: a session in `later` runs a lookup round in place
// of its round of the first stage's batch where the batch's rows hold it beside the others' rounds as planned (no
// session gives a row up for it), and where the batch is the better one at its price with the host's turn: a lookup
// round goes out only with none of its session's in flight, so the batch that holds it waits for the round ahead to be
// read.  Several such sessions share the rows left: the picks with the most summed log tokens for every count of rows,
// each scored.
void take_lookup_rounds(const Joint& joint, const std::vector<char>& later, OneBatch* one) {
  const BatchCostModel& cost = joint.cost;
  const size_t m = joint.size();
  const double inv_m = 1.0 / static_cast<double>(m);
  const std::vector<size_t> planned = one->pick;
  std::vector<size_t> lookers;
  int others_rows = 0;
  double others_log_e = 0.0;
  for (size_t i = 0; i < m; ++i) {
    if (later[i]) {
      lookers.push_back(i);
    } else {
      const BatchOption& c = joint.cands(i)[planned[i]];
      others_rows += rows_of(c);
      others_log_e += log_tokens(c);
    }
  }
  const int room = FLYX_MAX_ROWS - others_rows;  // the rows of the lookers' rounds, lookup rounds or not, in all
  if (lookers.empty() || room <= 0) return;

  // best[k][r][f]: the first k lookers' picks in r rows with the most summed log tokens, f: a lookup round among them;
  // from: the pick and the f before it (j * 2 + f).
  const size_t nl = lookers.size();
  using Cell = std::array<std::array<double, 2>, FLYX_MAX_ROWS + 1>;
  using From = std::array<std::array<int, 2>, FLYX_MAX_ROWS + 1>;
  std::vector<Cell> best(nl + 1);
  std::vector<From> from(nl + 1);
  for (auto& c : best)
    for (auto& r : c) r = {kNegInf, kNegInf};
  best[0][0][0] = 0.0;
  for (size_t k = 0; k < nl; ++k) {
    const size_t i = lookers[k];
    const auto& cands = joint.cands(i);
    for (size_t j = 0; j < cands.size(); ++j) {
      const BatchOption& c = cands[j];
      if (!c.batchable || (!c.lookup && j != planned[i])) continue;  // its planned round, or a lookup round
      const int rc = rows_of(c);
      const double val = log_tokens(c);
      for (int r = 0; r + rc <= room; ++r)
        for (int f = 0; f < 2; ++f) {
          if (best[k][size_t(r)][size_t(f)] == kNegInf) continue;
          const int f2 = f | (c.lookup ? 1 : 0);
          const double v = best[k][size_t(r)][size_t(f)] + val;
          if (v > best[k + 1][size_t(r + rc)][size_t(f2)]) {
            best[k + 1][size_t(r + rc)][size_t(f2)] = v;
            from[k + 1][size_t(r + rc)][size_t(f2)] = static_cast<int>(j) * 2 + f;
          }
        }
    }
  }

  std::vector<size_t> pick(m);
  std::vector<const BatchOption*> picked(m);
  for (int r = 1; r <= room; ++r) {
    if (best[nl][size_t(r)][1] == kNegInf) continue;
    pick = planned;
    int at = r, f = 1;
    for (size_t k = nl; k-- > 0;) {
      const int code = from[k + 1][size_t(at)][size_t(f)];
      const size_t i = lookers[k];
      pick[i] = static_cast<size_t>(code / 2);
      at -= rows_of(joint.cands(i)[pick[i]]);
      f = code % 2;
    }
    for (size_t i = 0; i < m; ++i) picked[i] = &joint.cands(i)[pick[i]];
    const double t =
        cost.batch_ms(others_rows + r, static_cast<int>(m), cost.shared_draft_ms(picked)) + joint.turn_ms;
    const double u = inv_m * (others_log_e + best[nl][size_t(r)][1]) - std::log(t);
    if (u > one->score) {
      one->score = u;
      one->pick = pick;
    }
  }
}

}  // namespace

void BatchCostModel::build(const std::vector<int>& widths, const std::vector<int>& drafters,
                           const std::vector<double>& round_ms, const std::vector<int>& lookup_widths,
                           const std::vector<double>& lookup_ms) {
  knots_.clear();
  double plain_ms = 0.0;
  for (size_t i = 0; i < widths.size() && i < drafters.size() && i < round_ms.size(); ++i)
    if (drafters[i] < 0 && widths[i] == 0 && round_ms[i] > 0.0) {
      plain_ms = round_ms[i];
      knots_.push_back({1, plain_ms});
      break;
    }
  if (lookup_ms.size() == lookup_widths.size()) {
    for (size_t k = 0; k < lookup_widths.size(); ++k)
      if (lookup_widths[k] >= 0 && lookup_ms[k] > 0.0) knots_.push_back({lookup_widths[k] + 1, lookup_ms[k]});
  }
  std::sort(knots_.begin(), knots_.end(), [](const Knot& a, const Knot& b) {
    return a.rows != b.rows ? a.rows < b.rows : a.ms < b.ms;
  });
  // Deduplicate equal row counts (keeping the smallest measured cost).
  std::vector<Knot> uniq;
  for (const Knot& k : knots_)
    if (uniq.empty() || uniq.back().rows != k.rows) uniq.push_back(k);
  knots_ = std::move(uniq);

  // Fallback when lookup timings are unavailable (e.g. --no-lookup or pinned width).
  if (knots_.empty()) {
    double base = 1.0;
    for (double m : round_ms)
      if (m > 0.0) base = (base == 1.0) ? m : std::min(base, m);
    knots_.push_back({1, base});
    knots_.push_back({FLYX_MAX_ROWS, base * (1.0 + kPriorRowSlope * (FLYX_MAX_ROWS - 1))});
  } else if (knots_.size() == 1) {
    const double base = knots_[0].ms;
    double slope = 0.0;
    bool have_slope = false;
    for (size_t i = 0; i < widths.size() && i < round_ms.size(); ++i)
      if (widths[i] > 0 && round_ms[i] > base) {
        // kTargetRowShare of the drafted per-width delta is a conservative target-row slope estimate
        // (the rest belongs to drafting).
        const double s = kTargetRowShare * (round_ms[i] - base) / widths[i];
        slope = have_slope ? std::min(slope, s) : s;
        have_slope = true;
      }
    if (!have_slope) slope = kPriorRowSlope * base;
    slope = std::min(slope, kMostRowSlope * base);
    knots_.push_back({FLYX_MAX_ROWS, base + slope * (FLYX_MAX_ROWS - knots_[0].rows)});
  }

  // Enforce non-decreasing target time with row count (guards against calibration noise on tiny models).
  for (size_t i = 1; i < knots_.size(); ++i)
    if (knots_[i].ms < knots_[i - 1].ms) knots_[i].ms = knots_[i - 1].ms;
}

double BatchCostModel::target_ms(int rows) const {
  if (knots_.empty()) return 1.0;
  if (rows <= knots_.front().rows || knots_.size() == 1) return std::max(kMinMs, knots_.front().ms);
  for (size_t i = 1; i < knots_.size(); ++i) {
    if (rows <= knots_[i].rows) {
      const Knot& a = knots_[i - 1];
      const Knot& b = knots_[i];
      const double t = static_cast<double>(rows - a.rows) / static_cast<double>(b.rows - a.rows);
      return std::max(kMinMs, a.ms + t * (b.ms - a.ms));
    }
  }
  const Knot& a = knots_[knots_.size() - 2];
  const Knot& b = knots_.back();
  const double slope = (b.ms - a.ms) / static_cast<double>(b.rows - a.rows);
  return std::max(kMinMs, b.ms + slope * static_cast<double>(rows - b.rows));
}

double BatchCostModel::batch_ms(int rows, int n_sessions, double draft_ms) const {
  // target_ms() includes one session's per-sequence mixers (GDN/attention/commit); each additional
  // session sharing the batch runs its own mixers.
  const double extra_sessions =
      n_sessions > 1 ? kExtraSessionShare * target_ms(1) * static_cast<double>(n_sessions - 1) : 0.0;
  return std::max(kMinMs, target_ms(rows) + extra_sessions + draft_ms);
}

double BatchCostModel::draft_ms(const BatchOption& option) const {
  if (option.lookup || option.drafter < 0) return 0.0;
  return std::max(0.0, option.solo_ms - target_ms(option.width + 1));
}

double BatchCostModel::shared_draft_ms(const std::vector<const BatchOption*>& options) const {
  struct DrafterAgg {
    int drafter = -1;
    double max_ms = 0.0;
    double sum_ms = 0.0;
  };
  DrafterAgg agg[FLYX_MAX_ROWS];
  int n_agg = 0;
  double overflow = 0.0;
  for (const BatchOption* c : options) {
    if (!c) continue;
    const double g = draft_ms(*c);
    if (g <= 0.0) continue;
    const int d = c->drafter;
    int slot = -1;
    for (int k = 0; k < n_agg; ++k)
      if (agg[k].drafter == d) {
        slot = k;
        break;
      }
    if (slot >= 0) {
      agg[slot].max_ms = std::max(agg[slot].max_ms, g);
      agg[slot].sum_ms += g;
    } else if (n_agg < FLYX_MAX_ROWS) {
      agg[n_agg++] = {d, g, g};
    } else {
      overflow += g;
    }
  }
  double total = overflow;
  for (int k = 0; k < n_agg; ++k) total += agg[k].max_ms + kSharedDraftShare * (agg[k].sum_ms - agg[k].max_ms);
  return total;
}

void HostTurn::launched(double now_ms, bool alone, double longest_ms) {
  const double waited = now_ms - first_read_ms_;
  if (alone && first_read_ms_ > 0 && waited < longest_ms) host_ms_ = average(host_ms_, waited);
  first_read_ms_ = 0;
}

size_t first_output_round(const std::vector<FirstOutputQuote>& quotes, size_t preferred, double first_output_weight,
                          double turn_ms) {
  if (!(first_output_weight > 0.0) || quotes.size() < 2) return preferred;
  const FirstOutputQuote& p = quotes[preferred];
  const auto ms = [&](const FirstOutputQuote& q) { return q.round.ms + turn_ms; };
  const double token_ms = ms(p) / std::max(1.0, p.round.tokens);
  const auto beyond_worth = [&](const FirstOutputQuote& q) { return ms(q) - token_ms * (q.round.tokens - 1.0); };
  size_t best = preferred;
  double least = 0.0;
  for (size_t i = 0; i < quotes.size(); ++i) {
    if (i == preferred) continue;
    const FirstOutputQuote& q = quotes[i];
    // By preferred rounds alone ms(p) / p.shows; after q, those in the share of cases it does not show it.
    const double sooner = (q.shows * ms(p) - ms(q) * p.shows) / p.shows;
    const double cost = std::max(0.0, beyond_worth(q) - beyond_worth(p)) - first_output_weight * sooner;
    if (cost < least) best = i, least = cost;
  }
  return best;
}

static_assert(FLYX_MAX_IN_FLIGHT == 2, "in_flight_choice prices one round behind one");

InFlightChoice in_flight_choice(const LaunchState& at, const InFlightTimes& times) {
  InFlightChoice c;
  if (at.masks_every_round) return c;
  const double turn = times.turn_among(at.host_turn_ms);
  const double round = at.behind.ms;
  c.gain_ms = std::min(turn, round);
  c.late_ms = times.late_share * round;
  const double due = lookup_pays(at.lookup, at.behind) ? at.lookup_chance : 0.0;
  if (due > 0.0) c.loss_ms = std::max(round, turn) - at.behind.tokens * (at.lookup.ms + turn) / at.lookup.tokens;
  c.waste_ms = at.ahead_ends * std::max(0.0, round - turn);
  const double goes_on = due * c.loss_ms - (1.0 - due) * c.gain_ms;  // where the round ahead neither shows nor ends
  if (!at.first_output_shown) c.first_ms = at.ahead_shows * c.late_ms + (1.0 - at.ahead_shows) * goes_on;
  c.whole_ms = c.waste_ms + (1.0 - at.ahead_ends) * goes_on;
  c.cost_ms = at.objective.cost_ms(c.first_ms, c.whole_ms - c.first_ms) - at.in_step_weight * c.gain_ms;
  c.limit = c.cost_ms < 0.0 ? FLYX_MAX_IN_FLIGHT : 1;
  return c;
}

void UnifiedPlanner::LiveMean::note(double x) {
  const double held = mean_.load(std::memory_order_relaxed);
  mean_.store(std::isnan(held) ? x : kInFlightKeep * held + (1.0 - kInFlightKeep) * x, std::memory_order_relaxed);
}

double UnifiedPlanner::LiveMean::value_or(double prior) const {
  const double held = mean_.load(std::memory_order_relaxed);
  return std::isnan(held) ? prior : held;
}

InFlightTimes UnifiedPlanner::in_flight_times(bool decode_ring, bool drafter_runs) const {
  const InFlightCells& cells = in_flight_[size_t(decode_round().cls)];
  const double untimed = decode_ring ? kRingLateShare : kQueuedLateShare;
  return {.turn_ms = cells.turn.value_or(0.0), .late_share = cells.late[decode_ring][drafter_runs].value_or(untimed)};
}

void UnifiedPlanner::note_host_turn(double ms) const { in_flight_[size_t(decode_round().cls)].turn.note(ms); }

void UnifiedPlanner::note_read_late(bool decode_ring, bool drafter_runs, double share) const {
  in_flight_[size_t(decode_round().cls)].late[decode_ring][drafter_runs].note(share);
}

void UnifiedPlanner::forget_in_flight() {
  for (InFlightCells& cells : in_flight_) {
    cells.turn.forget();
    for (auto& ring : cells.late)
      for (LiveMean& late : ring) late.forget();
  }
}

std::vector<ScheduledBatch> UnifiedPlanner::plan_batches(
    const BatchCostModel& cost, double turn_ms, const std::vector<std::vector<BatchOption>>& sessions) const {
  std::vector<ScheduledBatch> result;
  Joint joint{cost, turn_ms > 0.0 ? turn_ms : 0.0, sessions, {}};
  joint.at.reserve(sessions.size());
  for (size_t s = 0; s < sessions.size(); ++s) {
    if (sessions[s].empty()) continue;
    bool has_batchable = false;
    for (const auto& c : sessions[s])
      if (c.batchable) {
        has_batchable = true;
        break;
      }
    if (!has_batchable) {
      result.push_back({{{s, preferred_of(sessions[s])}}});
    } else {
      joint.at.push_back(s);
    }
  }

  const size_t m = joint.size();
  if (m == 1) {
    result.push_back({{{joint.at[0], preferred_of(joint.cands(0))}}});
  } else if (m > 1) {
    PreferredPlan a = plan_preferred(joint);
    OneBatch b;
    if (m <= static_cast<size_t>(FLYX_MAX_ROWS)) {
      // Where the preferred rounds already share one batch, the one batch may give a session more rows than its
      // preferred round has (a session that prefers plain decoding at its own prices takes a drafter's narrowest
      // round), never fewer: MTP drafting and drafter context are batched in lockstep inside the CUDA backend, so
      // trimming rounds that fit one weight read loses more tokens than it saves time.  (A session whose preferred
      // round is a lookup round is planned by its other rounds first: no rows of theirs to keep.)
      std::vector<int> least_rows(m, 0);
      if (a.batches.size() == 1)
        for (size_t i = 0; i < m; ++i) {
          const BatchOption& p = joint.cands(i)[preferred_of(joint.cands(i))];
          least_rows[i] = p.lookup ? 0 : rows_of(p);
        }
      // later: the sessions whose rounds that may share a batch are lookup rounds and others, planned by the others
      // first.
      std::vector<char> later(m, 0);
      for (size_t i = 0; i < m; ++i) {
        bool lookup = false, other = false;
        for (const BatchOption& c : joint.cands(i)) {
          if (!c.batchable) continue;
          if (c.lookup) lookup = true;
          else other = true;
        }
        later[i] = lookup && other;
      }
      b = plan_others_first(joint, least_rows, later);
      if (b.found) take_lookup_rounds(joint, later, &b);
    }
    // The one batch goes out where it scores better than Plan A, or where Plan A would launch a lookup round apart
    // from other sessions' rounds (in more launches than one): a lookup round goes out in the sessions' one batch or
    // not at all.
    const bool lookup_apart = a.lookup && a.batches.size() > 1;
    if (b.found && (b.score > a.score + kOneBatchMargin || lookup_apart)) {
      ScheduledBatch one;
      one.items.reserve(m);
      for (size_t i = 0; i < m; ++i) one.items.push_back({joint.at[i], b.pick[i]});
      result.push_back(std::move(one));
    } else {
      for (auto& batch : a.batches) result.push_back(std::move(batch));
    }
  }

  // Each round's room (its chooser's): FLYX_MAX_ROWS less the other rounds' rows in its batch, the rows a lookup round
  // of its session's would have there; a round that goes out alone keeps FLYX_MAX_WIDE_ROWS.
  for (ScheduledBatch& batch : result) {
    if (batch.items.size() < 2) continue;
    int rows = 0;
    for (const ScheduledRound& r : batch.items) rows += rows_of(sessions[r.session][r.option]);
    for (ScheduledRound& r : batch.items)
      r.room = FLYX_MAX_ROWS - (rows - rows_of(sessions[r.session][r.option]));
  }
  return result;
}

HostSteps UnifiedPlanner::host_steps_beside_rounds(const HostStepsAt& at) const {
  return {.begun_ms = at.begun_ms,
          .round_ms = at.last_turn_ms > 0 ? at.begun_ms - at.last_turn_ms : 0.0,
          .at_ms = at.begun_ms,
          .another = at.every_reply_begun};
}

void UnifiedPlanner::host_step_ended(HostSteps* steps, bool device_ready, double now_ms) const {
  steps->step_ms = now_ms - steps->at_ms;
  steps->at_ms += steps->step_ms;
  steps->another = !device_ready && steps->at_ms + steps->step_ms - steps->begun_ms < steps->round_ms;
}

}  // namespace flyx::plan
