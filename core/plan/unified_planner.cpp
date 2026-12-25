// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/unified_planner.h"
#include "core/plan/decode_round_cost.h"
#include "core/plan/host_tier_allocator.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/pool_layout.h"
#include "core/plan/prefill_equations.h"
#include "core/plan/prefill_pricing.h"
#include "core/plan/sort_value.h"
#include "core/plan/steady_knapsack_dp.h"
#include "core/plan/stream_arena.h"
#include "core/plan/walk_index.h"
#include "core/plan/walk_projection.h"

#include <algorithm>
#include <cstring>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <tuple>
#include <unordered_set>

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

// object_key_of and the weight kinds: core/plan/manifest_objects.h.
constexpr auto is_weight_kind = is_weight_object_kind;

std::vector<LayerResidency2D> summarize_layers(const ResourceManifest& m, const WalkPlan& wp,
                                               const std::vector<ObjectLocation>& locs,
                                               const ExpertHeatTable* heat = nullptr) {
  // Determine layer indices: 0 = embed, 1..V = logical visits (or physical layers if no visits), V+1 = head.
  int max_visit = -1;
  std::map<int, int> visit_to_phys;
  for (const auto& st : m.steps) {
    if (st.kind == interfaces::StepKind::layer && st.visit >= 0) {
      max_visit = std::max(max_visit, st.visit);
      if (st.physical_layer >= 0) visit_to_phys[st.visit] = st.physical_layer;
    }
  }
  const int V = max_visit >= 0 ? (max_visit + 1) : std::max(m.visits, 0);
  std::vector<LayerResidency2D> out(size_t(V) + 2);

  // Index weight objects by physical layer, capturing exact logical expert IDs.
  std::map<int, LayerResidency2D> phys_summary;
  std::map<int, std::unordered_map<int, double>> phys_prior_by_exp;
  for (const ResourceObject& o : m.objects) {
    const size_t idx = size_t(o.id);
    if (idx >= wp.keep.size()) continue;
    const Keep k = wp.keep[idx];
    const ObjectLocation loc = idx < locs.size() ? locs[idx] : ObjectLocation::streamed;
    if (o.kind == ObjectKind::embed_weights) {
      out.front().dense_on_device = (k == Keep::resident);
    } else if (o.kind == ObjectKind::head_weights) {
      out.back().dense_on_device = (k == Keep::resident);
    } else if (o.kind == ObjectKind::dense_weights && o.owner.kind == OwnerKind::layer) {
      auto& ls = phys_summary[o.owner.index];
      ls.dense_on_device = (k == Keep::resident);
    } else if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer) {
      auto& ls = phys_summary[o.owner.index];
      const int cnt = o.expert_count > 0 ? int(o.expert_count) : 1;
      const int first = int(o.expert_first);
      ls.total_experts += cnt;
      const double per_prior = o.prior_heat > 0.0 && !(heat && heat->has_signal(o.owner.index))
                                   ? o.prior_heat / double(cnt) : 0.0;
      auto& pmap = phys_prior_by_exp[o.owner.index];
      if (k == Keep::resident) {
        ls.resident_experts += cnt;
        for (int e = first; e < first + cnt; ++e) {
          ls.resident_expert_ids.push_back(e);
          if (per_prior > 0.0 || !pmap.empty()) pmap[e] = per_prior;
        }
      } else {
        if (loc == ObjectLocation::host_compute) ls.cold_on_cpu = true;
        for (int e = first; e < first + cnt; ++e) {
          ls.host_expert_ids.push_back(e);
          if (per_prior > 0.0 || !pmap.empty()) pmap[e] = per_prior;
        }
      }
    }
  }
  // Sort resident_expert_ids and host_expert_ids hot -> cold (tie-broken by ascending logical expert ID).
  for (auto& [p, ls] : phys_summary) {
    ls.physical_layer = p;
    const auto& pmap = phys_prior_by_exp[p];
    const int tot = std::max(ls.total_experts, 1);
    const bool use_heat = heat && heat->has_signal(p);
    auto score_of = [&](int e) -> double {
      if (use_heat) return heat->expert_share(p, e, tot);
      auto it = pmap.find(e);
      return (it != pmap.end()) ? it->second : 0.0;
    };
    // Heat lookups belong to the input, not to the sort comparator.
    auto sort_hot = [&](std::vector<int>& ids) {
      if (!use_heat && pmap.empty()) {
        if (!std::is_sorted(ids.begin(), ids.end())) std::sort(ids.begin(), ids.end());
        return;
      }
      std::vector<std::pair<int, float>> scores;
      scores.reserve(ids.size());
      for (int id : ids) scores.emplace_back(id, sort_value(score_of(id)));
      std::sort(scores.begin(), scores.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
      });
      for (size_t i = 0; i < ids.size(); ++i) ids[i] = scores[i].first;
    };
    sort_hot(ls.resident_expert_ids);
    sort_hot(ls.host_expert_ids);
  }
  for (int v = 0; v < V; ++v) {
    const int p = visit_to_phys.count(v) ? visit_to_phys[v] : v;
    if (auto it = phys_summary.find(p); it != phys_summary.end()) {
      out[size_t(v) + 1] = it->second;
    }
  }
  return out;
}

void populate_key_sets(const ResourceManifest& m, const WalkPlan& wp, UnifiedPlan* out) {
  out->resident_keys.clear();
  out->host_read_keys.clear();
  out->host_compute_keys.clear();
  out->off_gpu_keys.clear();
  const size_t resident = size_t(std::count(wp.keep.begin(), wp.keep.end(), Keep::resident));
  out->resident_keys.reserve(resident);
  out->host_read_keys.reserve(size_t(std::count(wp.keep.begin(), wp.keep.end(), Keep::host_read)));
  out->off_gpu_keys.reserve(wp.keep.size() - resident);
  for (const ResourceObject& o : m.objects) {
    if (o.id < 0 || size_t(o.id) >= wp.keep.size()) continue;
    const size_t id = size_t(o.id);
    const uint64_t k = object_key_of(o);
    const Keep keep = wp.keep[id];
    const bool is_cpu_compute = (id < wp.compute_target.size() && wp.compute_target[id] == FLYX_RES_COMPUTE_CPU);
    if (keep == Keep::resident) {
      out->resident_keys.insert(k);
    } else if (keep == Keep::host_read) {
      out->host_read_keys.insert(k);
      if (is_cpu_compute) out->host_compute_keys.insert(k);
      out->off_gpu_keys.insert(k);
    } else if (keep == Keep::streamed) {
      out->off_gpu_keys.insert(k);
    }
  }
}

ManifestRequest make_manifest_request(const PlanRequest& req, int rows, bool is_decode, ManifestOrder order,
                                      int sub_rows, int pass_rows, int64_t ctx_override = 0,
                                      bool kv_indexed = false) {
  ManifestRequest mr;
  if (req.bound_model && req.bound_model->valid()) {
    mr = req.bound_model->make_request(rows, is_decode, order, sub_rows, pass_rows);
  } else {
    mr.phase = is_decode ? ManifestPhase::decode : ManifestPhase::prefill;
    mr.order = order;
    mr.rows = std::max(rows, 1);
    mr.pass_rows = pass_rows > 0 ? pass_rows : mr.rows;
    mr.sub_rows = sub_rows;
    mr.pos_begin = std::max<int64_t>(req.work.pos_begin, 0);
    mr.context = std::max<int64_t>(req.work.max_ctx, mr.pos_begin + mr.rows);
    mr.session_id = req.work.session_id;
    mr.round_rows = is_decode ? std::max(rows, 1) : 1;
    mr.speculation = req.work.speculation;
    mr.kv_format = req.work.kv_format;
    mr.kv_draft = req.work.kv_draft;
    mr.expert_group = req.work.expert_group_size > 0 ? req.work.expert_group_size : 8;
    // A binding without a model tree is still the session's: its caches are sized on its geometry.
    if (req.bound_model) mr.kv_geometry = req.bound_model->session.kv_geometry;
  }
  mr.kv_indexed = is_decode ? kv_indexed : false;
  if (ctx_override > 0) mr.context = std::max<int64_t>(mr.context, ctx_override);
  return mr;
}

ManifestRequest decode_request(const PlanRequest& req, int width, int64_t capacity, int64_t bucket, bool indexed) {
  auto mr = make_manifest_request(req, width, true, ManifestOrder::pass_by_pass, 0, width, capacity, indexed);
  mr.pos_begin = bucket < capacity ? std::max<int64_t>(bucket - width, 1) : std::max<int64_t>(capacity - width, 0);
  return mr;
}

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
  return !(b.device_bytes && walk_device_need(wr) > b.device_bytes + lent) && b.pinned_cap().holds(wr.host_peak_bytes) &&
         !(b.ram_bytes && wr.host_peak_bytes + wr.private_pageable_bytes > b.ram_bytes);
}

// The geometry every manifest of `req` is sized on (make_manifest_request's): the bound session's, else none.
const std::shared_ptr<const interfaces::SessionKvGeometry>& request_kv_geometry(const PlanRequest& req) {
  static const std::shared_ptr<const interfaces::SessionKvGeometry> kNone;
  return req.bound_model ? req.bound_model->session.kv_geometry : kNone;
}

// The walk's held granule for this state (the solver's ResidencySolverInput::held_granule_bytes too).
uint64_t held_granule_of(const RuntimeStateSnapshot& st) {
  return (st.vmm_cost && st.vmm_cost->granule_bytes > 0) ? st.vmm_cost->granule_bytes : st.held_granule_bytes;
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

// UnifiedPlan::pass_publish_granules of a quote.
std::vector<uint64_t> pass_publish_granules_of(const PrefillQuote& q) {
  std::vector<uint64_t> out;
  if (q.passes.size() < 2) return out;
  out.reserve(q.passes.size());
  for (const PrefillPassPrice& p : q.passes) out.push_back(p.publish_granules);
  return out;
}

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
  h = fnv1a_mix(h, st.session_resident_keys.hash());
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
  // The supplied depths, walk cap and permission to deepen all affect the result.
  h = fnv1a_mix(h, req.prefill_policy.max_walks);
  h = fnv1a_mix(h, req.prefill_policy.allow_depth_proposal);
  h = fnv1a_mix(h, uint64_t(req.prefill_policy.candidate_pull_ahead.size()));
  for (const int pull : req.prefill_policy.candidate_pull_ahead) {
    h = fnv1a_mix(h, uint64_t(int64_t(pull)));
  }
  h = fnv1a_mix(h, uint64_t(req.prefill_policy.candidate_stage_ahead.size()));
  for (const int stage : req.prefill_policy.candidate_stage_ahead) {
    h = fnv1a_mix(h, uint64_t(int64_t(stage)));
  }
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

// The bound layout (RuntimeStateSnapshot::active_weights) read against candidate manifests: a kMoveIn* code per object
// (ResidencySolverInput::move_in_source) and what the layout holds outside a manifest. Shared weights only, compared by
// object key, so the same count of different experts still moves; KV and state are never read as missing. Built once
// per plan() call, never on the steady decode fast path; each manifest then costs one pass over its objects.
class MoveInSource {
 public:
  MoveInSource(const RuntimeStateSnapshot& st, uint64_t granule_bytes)
      : src_(st.active_weights.get()),
        active_mask_(st.active_classes_mask),
        session_resident_(&st.session_resident_keys),
        gran_(granule_bytes),
        weights_on_disk_(st.weights_on_disk) {
    if (!src_ || weights_on_disk_) return;
    for (const auto& [k, e] : src_->resident) {
      if (!retires(k)) continue;
      all_.leave_bytes += e.bytes;
      all_.unmap_granules += granules(e.bytes);
      if (e.single_copy) {
        all_.d2h_bytes += e.bytes;
        ++all_single_;
      }
      ++all_.left_objects;
    }
  }

  std::vector<uint8_t> codes(const ResourceManifest& m) const {
    std::vector<uint8_t> out(m.objects.size(), kMoveInNoDeviceCopy);
    auto next = src_ ? src_->resident.begin() : nullptr;  // a manifest names the weights in the bound plan's order
    for (const ResourceObject& o : m.objects) {
      if (o.id < 0 || size_t(o.id) >= out.size() || !is_weight_kind(o.kind)) continue;
      const uint32_t bit = 1u << uint32_t(o.kind);
      uint8_t& code = out[size_t(o.id)];
      if ((active_mask_ & bit) == 0) {
        code = kMoveInUnpriced;  // the runtime does not migrate this class
      } else if (weights_on_disk_) {
        code = kMoveInDisk;  // cold load from Disk: initial placement directly into target tier pays 0 RAM->VRAM move-in
      } else if (!src_ || (src_->known_classes_mask & bit) == 0) {
        code = kMoveInUnknown;  // never assumed resident: no fact from seeds or a previous plan's intent
      } else if (const auto it = src_->resident.find_next(object_key_of(o), &next); it != src_->resident.end()) {
        code = it->second.single_copy ? kMoveInDeviceOnly : kMoveInDeviceCopy;
      }
    }
    return out;
  }

  std::vector<uint8_t> must_be_resident(const ResourceManifest& m) const {
    if (session_resident_->empty()) return {};
    std::vector<uint8_t> out(m.objects.size(), 0);
    for (const ResourceObject& o : m.objects) {
      if (o.id >= 0 && size_t(o.id) < out.size() && session_resident_->count(object_key_of(o)) != 0) {
        out[size_t(o.id)] = 1;
      }
    }
    return out;
  }

  // Residents of the bound layout the manifest does not name: every candidate of it retires them (the runtime retires
  // a resident outside the next plan when its class is migrated; session-permanent weights never leave).
  MoveInCost outside(const ResourceManifest& m) const {
    MoveInCost c;
    if (!src_ || weights_on_disk_) return c;
    MoveInCost named;
    int named_single = 0;
    auto next = src_->resident.begin();
    for (const ResourceObject& o : m.objects) {
      const uint64_t k = object_key_of(o);
      if (!retires(k)) continue;
      const auto it = src_->resident.find_next(k, &next);
      if (it == src_->resident.end()) continue;
      named.leave_bytes += it->second.bytes;
      named.unmap_granules += granules(it->second.bytes);
      if (it->second.single_copy) {
        named.d2h_bytes += it->second.bytes;
        ++named_single;
      }
      ++named.left_objects;
    }
    auto rest = [](uint64_t all, uint64_t part) -> uint64_t { return all > part ? all - part : uint64_t{0}; };
    c.leave_bytes = rest(all_.leave_bytes, named.leave_bytes);
    c.unmap_granules = rest(all_.unmap_granules, named.unmap_granules);
    c.d2h_bytes = rest(all_.d2h_bytes, named.d2h_bytes);
    c.left_objects = std::max(0, all_.left_objects - named.left_objects);
    c.estimated = all_single_ > named_single;  // a single-copy resident leaves whole: an estimate
    return c;
  }

  MoveInCost price(const ResourceManifest& m, const WalkPlan& wp, const HardwareSpeeds& speeds, bool packed) const {
    MoveInCost c = count_move_in(m, wp, codes(m), must_be_resident(m), outside(m), gran_, packed);
    c.ms = price_move_in_ms(c, speeds);
    return c;
  }

  uint64_t bound_retirable_bytes() const { return all_.leave_bytes; }
  uint64_t bound_single_copy_bytes() const { return all_.d2h_bytes; }

 private:
  // Whether a resident of the bound layout leaves when the next plan does not keep it. The class comes from the key's
  // top byte (default_object_key); a byte that names no class is taken as migrated (the conservative side).
  bool retires(uint64_t key) const {
    if (session_resident_->count(key) != 0) return false;
    const uint64_t kind = key >> 56;
    return kind >= 32 || ((active_mask_ >> kind) & 1u) != 0;
  }
  uint64_t granules(uint64_t bytes) const { return (bytes > 0 && gran_ > 0) ? (bytes + gran_ - 1) / gran_ : 0; }

  const ActiveWeightLayout* src_ = nullptr;  // nullptr: unknown
  uint32_t active_mask_ = ~0u;
  const KeySet* session_resident_ = nullptr;
  uint64_t gran_ = 0;
  bool weights_on_disk_ = false;
  MoveInCost all_;  // every retirable resident of the bound layout
  int all_single_ = 0;
};

// A plan's decisions as PlanAllocator::prepare reads them for each pass it binds: its manifest's ids when it carries
// one, else its layout hash, a manual plan's rules or its key sets; a manual plan's rules also with a manifest, where
// they leave its residents' moves_off open to completion by key (walk_projection.h).  Manual is the plan's explicit
// origin (manual_origin, set only by the hand-plan entry), never inferred from its hand_plan content: an automatic
// winner's exported hand_plan is a serialization, and an all-default manual plan is still manual.  A quote of it
// projects what a bind projects.
WalkSource bind_source_of(const UnifiedPlan& p, uint32_t active_classes_mask) {
  WalkSource s;
  s.phase = p.phase;
  s.walk_plan = &p.walk_plan;
  s.manifest = p.manifest.get();
  s.layout_hash = p.layout_hash;
  s.shape = p.shape;
  s.hashed_classes_mask = active_classes_mask;
  s.kv_indexed = p.kv_indexed;
  s.resident_keys = &p.resident_keys;
  s.host_read_keys = &p.host_read_keys;
  s.host_compute_keys = &p.host_compute_keys;
  s.off_gpu_keys = &p.off_gpu_keys;
  s.hand_plan = p.manual_origin ? &p.hand_plan : nullptr;
  return s;
}

// The one pricing of every prefill entry of a plan() call (prefill_pricing.h): a manual plan, a stay-at-home plan and
// each shape the solver searches are quoted over the passes the work really runs, with the bind's walk contract and
// host-tier facts (the snapshot's copies of the allocator's), the move from the bound layout (MoveInSource) and decode layout
// as the decode layout resumed after the last pass.  Holds references into the call: never outlives it.  Actual pass
// manifests this pricer builds itself are built once per distinct request in this call (cached_pass_manifest): the
// stay-at-home plan and the solver's shape of the same width, a shape priced again, all ask for the same pass
// requests.  What a pass manifest alone decides (its step speeds, hosted fetch and WalkIndex) is read once per
// manifest object for every pricing of the call (pass_memo_).  Nothing is kept across calls.  Budgets, projections,
// walks and prices are still read and made per pricing and per quote.
class PrefillPricer {
 public:
  // `budget_for_shape`: the request's budget callback as this plan() reads it (UnifiedPlanner::budget_callback), empty
  // when the request has none.
  PrefillPricer(const PlanRequest& req, int rows, const UnifiedPlan& decode_plan, const MoveInSource& move_src,
                BudgetForShapeQueryFn budget_for_shape)
      : req_(req), decode_plan_(decode_plan), move_src_(move_src), budget_for_shape_(std::move(budget_for_shape)) {
    begin_ = std::max<int64_t>(req.work.pos_begin, 0);
    end_ = begin_ + rows;
    const RuntimeStateSnapshot& st = req.state;
    contract_.phase = 0;
    contract_.active_classes_mask = st.active_classes_mask;
    contract_.vmm = st.vmm_cost;
    contract_.held_granule_bytes = st.held_granule_bytes;
    contract_.include_lent_in_arena = st.include_lent_in_arena;
    contract_.stage_ring_floor_bytes = st.stage_ring_floor_bytes;
    facts_.session_pinned_keys = &st.session_pinned_keys;
    facts_.other_phase_off_gpu_keys = &st.other_phase_off_gpu_keys;
    facts_.fixed = st.host_tiers_fixed;
    facts_.fixed_pageable_keys = &st.fixed_host_pageable_keys;
  }

  // The work's passes under `shape` (its rows are not read: the work's own are split): the work's split inputs when it
  // carries them (UnifiedExecutionLoop::prepare_step splits by the same), else its rows from pos_begin with no cut,
  // chunk or alignment.  plan() has no seq_limits reader: the runtime (UnifiedExecutionLoop) freezes them into the
  // inputs before every solve, so there the passes priced are the passes bound.  A caller that froze none gets, only
  // where a pass needs them, PrefillPassLimits{} (no max_rows cap past the base pass, every cut ends its pass); its plan
  // is never cached (passes_fixed_by_inputs), as the bind reads the live limits.  Invalid inputs are still refused.
  bool split(const HandPlanShape& shape, PrefillPassSplit* out, std::string* err) const {
    PrefillPassInputs in;
    if (req_.work.prefill_passes) {
      in = *req_.work.prefill_passes;
      if (in.begin != begin_ || in.end != end_) {
        *err = "prefill passes: inputs do not describe the work's rows";
        return false;
      }
    } else {
      in.begin = begin_;
      in.end = end_;
    }
    std::string why;
    const PrefillPassLimitsReader unfrozen = [] { return PrefillPassLimits{}; };
    if (PrefillPassSplit::make(in, shape, unfrozen, out, &why) == PrefillSplitStatus::ok) return true;
    *err = why.empty() ? "prefill passes refused" : why;
    return false;
  }

  // The pricing of the work under `shape`, or nullptr when its passes are refused (*err says why).  `own` (nullable;
  // an owning pointer, as pass_memo_ keeps it): a manifest the caller built for the shape from `own_req`; the pass
  // whose bind asks for that very request prices on that object (on a one-pass split a candidate walked on it is then
  // not walked again).  Every other pass manifest is built here, once per distinct request in this call (see
  // cached_pass_manifest).  A pricing that is not ok() refuses every quote with its error.
  std::shared_ptr<const PrefillPricing> make(const HandPlanShape& shape, std::shared_ptr<const ResourceManifest> own,
                                             const ManifestRequest* own_req, std::string* err) const {
    PrefillPassSplit sp;
    if (!split(shape, &sp, err)) return nullptr;
    PrefillPricingInputs in;
    in.split = &sp;
    in.pass_manifest = [&](const PrefillPass& p) -> std::shared_ptr<const ResourceManifest> {
      const ManifestRequest mr = pass_request(p, shape);
      if (own && own_req && same_manifest_request(mr, *own_req)) return own;
      return cached_pass_manifest(mr);
    };
    in.speeds = req_.speeds;
    in.estimate_step_work = req_.estimate_step_work;
    in.contract = contract_;
    // A pass shape's budgets as every other shape's (budgets_of): the callback's nullopt refuses, never replaced.
    if (budget_for_shape_) {
      in.budget_for_shape = budget_for_shape_;
    } else {
      in.budgets = req_.state.budgets;
    }
    in.facts = facts_;
    if (!decode_plan_.resident_keys.empty()) in.decode_resident_keys = &decode_plan_.resident_keys;
    if (decode_plan_.manifest_req.session_id != req_.work.session_id)
      in.decode_placement_session = decode_plan_.manifest_req.session_id;
    in.decode_held_peak_bytes = decode_plan_.held_peak_bytes;
    in.move_in_source = [this](const ResourceManifest& m) { return move_src_.codes(m); };
    in.must_be_resident = [this](const ResourceManifest& m) { return move_src_.must_be_resident(m); };
    in.move_in_outside = [this](const ResourceManifest& m) { return move_src_.outside(m); };
    // The request's own geometry, for its hosted fetch quote (the wide cache keys that price apart, kv_price).
    in.kv_geometry = request_kv_geometry(req_);
    in.source_manifest = own;  // the candidates of this shape are planned on it (the solver's, the stay-home walk's)
    in.pass_memo = &pass_memo_;
    in.threads = req_.quote_threads;
    return std::make_shared<const PrefillPricing>(in);
  }

  // The quote of plan `p`: its shape's pricing, over the decisions a bind takes from it.  The quote's `first` is
  // dropped (the caller binds `p`, never the first pass's projection).  `walked`, `walked_with`: p's walk over `own`
  // and its options, reused by a one-pass quote under the same options only (PrefillPricing::quote).
  PrefillQuote quote(const UnifiedPlan& p, std::shared_ptr<const ResourceManifest> own, const ManifestRequest* own_req,
                     const WalkResult* walked = nullptr, const WalkOptions* walked_with = nullptr) const {
    std::string err;
    const std::shared_ptr<const PrefillPricing> pricing = make(p.shape, std::move(own), own_req, &err);
    PrefillQuote q;
    if (!pricing) {
      q.fail_kind = ResidencyFailKind::other;
      q.error = err;
      return q;
    }
    q = pricing->quote(bind_source_of(p, req_.state.active_classes_mask), walked, walked_with);
    q.first = {};
    return q;
  }

 private:
  // A pass's manifest request as its bind asks for it: the first pass bound with the whole work (not narrowed) in the
  // plan's own order and sub-batch (UnifiedExecutionLoop::prepare_step binds the plan), any other on its own pass
  // shape (prefill_pass_shape); rows, position and context the pass's (PlanAllocator's manifest_request).
  ManifestRequest pass_request(const PrefillPass& p, const HandPlanShape& shape) const {
    const bool whole_first = p.index == 0 && !p.narrowed && p.order == shape.order;
    ManifestOrder order = p.order;
    int sub = p.sub_rows;
    if (whole_first) {
      order = shape.order;
      sub = (shape.order == ManifestOrder::layer_by_layer && shape.sub_rows > 0 && shape.sub_rows < p.rows)
                ? shape.sub_rows
                : 0;
    }
    const int64_t ctx = std::max<int64_t>(req_.work.max_ctx, whole_first ? end_ : p.end());
    ManifestRequest mr = make_manifest_request(req_, p.rows, /*is_decode=*/false, order, sub, p.rows, ctx);
    mr.pos_begin = p.pos;
    mr.context = ctx;
    return mr;
  }

  // An actual pass manifest for `mr`, built here once per distinct request in this plan() call: the stay-at-home
  // plan and the solver's shape of the same width, and any shape priced again (the depth probe re-solves the winner's
  // shape through a fresh PrefillPricing), ask for the same pass requests.  Equality is the complete
  // same_manifest_request (phase, order, rows, pass/sub rows, absolute position, context, session, round width,
  // speculation, KV mode and geometry, expert group, graph/gather/ring), so a pass at another position or context
  // never takes another segment's manifest -- its tail keeps its own build and its own price.  Only manifests built
  // by this pricer and independently owned (the shared_ptr just made) enter, and only usable ones: a refused or
  // empty manifest is returned uncached, so every pricing re-reads its refusal.  Lookup goes by position, rows and
  // context first (PassKey), so it stays logarithmic in the prompt's segment count.  A kept manifest lives until the
  // call ends, as the solver's per-shape pricings (ShapeInputs) hold theirs.  Nothing here reuses a budget, a
  // projection, a walk or a price: PrefillPricing still reads each pass shape's live budget and quotes still walk and
  // price every pass.
  std::shared_ptr<const ResourceManifest> cached_pass_manifest(const ManifestRequest& mr) const {
    std::vector<PassEntry>& same_key = pass_cache_[PassKey{mr.pos_begin, mr.rows, mr.context}];
    for (const PassEntry& e : same_key) {
      if (same_manifest_request(e.request, mr)) return e.manifest;
    }
    std::shared_ptr<const ResourceManifest> built =
        std::make_shared<const ResourceManifest>(req_.build_manifest(mr));
    if (!built->refusal.empty() || built->objects.empty() || built->steps.empty()) return built;
    same_key.push_back(PassEntry{mr, built});
    return built;
  }

  struct PassKey {
    int64_t pos_begin;
    int rows;
    int64_t context;
    bool operator<(const PassKey& o) const {
      if (pos_begin != o.pos_begin) return pos_begin < o.pos_begin;
      if (rows != o.rows) return rows < o.rows;
      return context < o.context;
    }
  };
  struct PassEntry {
    ManifestRequest request;
    std::shared_ptr<const ResourceManifest> manifest;
  };
  mutable std::map<PassKey, std::vector<PassEntry>> pass_cache_;
  mutable PrefillPassMemo pass_memo_;

  const PlanRequest& req_;
  const UnifiedPlan& decode_plan_;
  const MoveInSource& move_src_;
  const BudgetForShapeQueryFn budget_for_shape_;
  int64_t begin_ = 0;
  int64_t end_ = 0;
  PassWalkContract contract_;
  HostTierFacts facts_;
};

// Where a prompt pass of `pass_rows` rows on the decode home (eval_stay_home) keeps a weight the decode layout keeps at
// `home`: on the device where the session or the decode keeps it there; read in place where the decode reads it so,
// unless its host copy is pageable (no kernel reads pageable memory in place) or the pass is wider than a round and the
// weight is a dense layer, or a cold expert group in the variant that streams those (`stream_cold_experts`): the GEMM
// kernels would read a dense layer once per tile of rows, far below the link's copy rate, and the streamed variant
// overlaps the experts' copies with the compute where the price says so; streamed through the arena otherwise.
Keep stay_home_weight_keep(Keep home, ObjectKind kind, bool session_resident, bool pageable, int pass_rows,
                           bool stream_cold_experts) {
  if (session_resident || home == Keep::resident) return Keep::resident;
  const bool streams = pass_rows > FLYX_MAX_ROWS &&
                       (kind == ObjectKind::dense_weights || (stream_cold_experts && kind == ObjectKind::expert_group));
  if (home == Keep::host_read && !pageable && !streams) return Keep::host_read;
  return Keep::streamed;
}

// Whether decode layout `d` keeps weight `o` (of the snapshot `st`) in pageable host memory: by the live tier, else the
// plan's.
bool decode_weight_pageable(const UnifiedPlan& d, const RuntimeStateSnapshot& st, const ResourceObject& o) {
  const WalkPlan& wp = d.walk_plan;
  const size_t id = size_t(o.id);
  const uint64_t k = object_key_of(o);
  if (o.id < 0 || st.session_resident_keys.count(k) != 0) return false;
  return st.pageable_weight(k) || (id < wp.host_tier.size() ? wp.host_tier[id] == FLYX_RES_HOST_PAGEABLE
                                                            : id < wp.host_pageable.size() && wp.host_pageable[id]);
}

// Whether a prompt pass of `rows` rows reads every weight of decode layout `d` where its own layout would put it
// (stay_home_weight_keep, cold experts read in place) and where the decode rounds read it: on the device, or in place
// from pinned host memory on the GPU.  Then the pass costs what that layout would, short of the publishes; the variant
// that streams cold experts is the planner's alone (a pass on the decode layout reads them in place).  Expert groups in
// pageable host memory where `stage_pageable_experts` (the pass stages the ones its rows route to, as the rounds do:
// bound_pass_stage.h); not any other weight there, one the CPU computes (the pass would run every row's cold experts
// there), one streamed (the decode dense ring serves rounds alone), or a dense layer in host memory under a pass wider
// than a round.
bool pass_reads_decode_weights(const UnifiedPlan& d, const RuntimeStateSnapshot& st, int rows,
                               bool stage_pageable_experts) {
  if (!d.manifest) return false;
  const WalkPlan& wp = d.walk_plan;
  for (const ResourceObject& o : d.manifest->objects) {
    if (!is_weight_kind(o.kind)) continue;
    const size_t id = size_t(o.id);
    if (o.id < 0 || id >= wp.keep.size()) return false;
    const Keep home = wp.keep[id];
    if (home != Keep::resident && home != Keep::host_read) return false;
    if (id < wp.compute_target.size() && wp.compute_target[id] == FLYX_RES_COMPUTE_CPU) return false;
    const uint64_t k = object_key_of(o);
    const bool session_resident = st.session_resident_keys.count(k) != 0;
    const bool pageable = decode_weight_pageable(d, st, o);
    if (pageable && stage_pageable_experts && home == Keep::host_read && o.kind == ObjectKind::expert_group &&
        o.owner.kind == OwnerKind::layer)
      continue;
    if (stay_home_weight_keep(home, o.kind, session_resident, pageable, rows, /*stream_cold_experts=*/false) != home)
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
// (bound_pass_stage.h): its routed groups' expected bytes from the heat's shares (the prior's or an even share without
// one), each layer's top_k from the work estimate, the copies at the measured pageable rate, a layer's wait for its
// router as two launches, the publishes of the prompt's own layout at what a publish has cost past its copies.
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
  const double rate = sp.decode_copy_bytes_per_ms > 0.0 ? sp.decode_copy_bytes_per_ms : sp.stage_bytes_per_ms;
  return price_bound_pass_stage(groups, rows, rate, 2.0 * sp.gpu_launch_overhead_ms, req.publish_overhead_ms,
                                publishes);
}

}  // namespace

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
  bool session_weight = false;
  const auto rename = [&](std::vector<ResourceObject>& objects) {
    for (ResourceObject& o : objects) {
      if (o.scope != interfaces::ObjectScope::session) continue;
      session_weight = session_weight || is_weight_kind(o.kind);
      o.session_id = target_req.session_id;
      o.key = interfaces::scoped_object_key(o.kind, o.owner, o.part, o.scope, target_req.session_id);
    }
  };
  rename(source.objects);
  rename(source.fixed_objects);
  if (session_weight) return refused("a weight in its session's scope");
  const ProjectionIndexMap map = build_projection_index_map(&source, *target);
  WalkSource src;
  src.phase = 1;
  src.walk_plan = &from.walk_plan;
  src.manifest = &source;
  src.layout_hash = from.layout_hash;
  src.shape = from.shape;
  src.hashed_classes_mask = state.active_classes_mask;
  src.kv_indexed = from.kv_indexed;
  // The facts PlanAllocator::prepare binds a decode plan with, so that it binds this walk plan as it is.
  HostTierFacts facts;
  facts.session_pinned_keys = &state.session_pinned_keys;
  facts.other_phase_off_gpu_keys = &state.other_phase_off_gpu_keys;
  facts.fixed = state.host_tiers_fixed;
  facts.fixed_pageable_keys = &state.fixed_host_pageable_keys;
  PassProjection proj = project_by_index_map(src, *target, map, from.kv_indexed, facts);
  if (!proj.ok) return refused(proj.error);
  if (proj.missing > 0 || proj.dropped > 0) return refused("an object one manifest has and the other lacks");
  WalkPlan& wp = proj.wp;
  const ResourceManifest& m = *target;
  // Walked as the decode solve walks its candidates (solve_decode_layout).
  WalkOptions wopt;
  wopt.vmm = state.vmm_cost;
  wopt.held_granule_bytes = from.walk_granule_bytes;
  wopt.stream_arena_kind_mask = from.walk_arena_mask;
  wopt.include_lent_in_arena = from.walk_include_lent;
  wopt.include_workspace_in_arena = false;
  wopt.exclude_decode_lent_rows = true;
  wopt.pack_resident_weights_in_pool = true;
  WalkResult wr = walk(m, wp, wopt);
  if (!wr.valid) return refused(wr.error ? wr.error : "decode walk invalid");
  if (from.pageable_stage_rounds.round_rows > 0)
    wr.pageable_stage_bytes = decode_pageable_stage_bytes(m, wp, from.pageable_stage_rounds);

  out = from;
  out.cache_hit = false;
  out.manifest = std::move(target);
  out.manifest_req = target_req;
  out.held_peak_bytes = walk_held_vram(wr);
  // Each object where `from` put the object of its key (every target object has one: none missing).
  out.object_locations.assign(m.objects.size(), interfaces::ObjectLocation::streamed);
  for (size_t t = 0; t < m.objects.size(); ++t) {
    const size_t s = map.same_keys ? t : size_t(map.from[t]);
    if (s < from.object_locations.size()) out.object_locations[t] = from.object_locations[s];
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

size_t UnifiedPlanner::DecodeLayoutCacheKeyHash::operator()(const DecodeLayoutCacheKey& k) const noexcept {
  uint64_t h = 14695981039346656037ull;
  h = fnv1a_mix(h, uint64_t(k.ctx_bucket));
  h = fnv1a_mix(h, uint64_t(k.max_ctx));
  h = fnv1a_mix(h, k.device_budget);
  h = fnv1a_mix(h, k.pinned_budget);
  h = fnv1a_mix(h, k.ram_budget);
  h = fnv1a_mix(h, uint64_t(k.has_speeds) | (uint64_t(k.speeds_valid) << 1) | (uint64_t(k.cpu_backend) << 2) |
                       (uint64_t(k.cpu_cold_bit_exact) << 3));
  h = fnv1a_mix(h, uint64_t(k.cold_worker_threads));
  h = fnv1a_mix(h, k.speeds_version);
  for (int32_t b : k.rates) h = fnv1a_mix(h, uint64_t(uint32_t(b)));
  h = fnv1a_mix(h, k.speeds_vmm_granule);
  h = fnv1a_mix(h, k.held_granule);
  h = fnv1a_mix(h, uint64_t(uint32_t(k.amortization.expert_swap_rounds)));
  h = fnv1a_mix(h, uint64_t(uint32_t(k.amortization.kv_pin_rounds)));
  h = fnv1a_mix(h, uint64_t(uint32_t(k.amortization.kv_switch_rounds)));
  h = fnv1a_mix(h, uint64_t(k.active_classes_mask));
  h = fnv1a_mix(h, k.session_id);
  h = fnv1a_mix(h, k.kv_geometry.hash);
  h = fnv1a_mix(h, k.kv_price.hosted_round_row_bytes);
  h = fnv1a_mix(h, k.kv_price.hosted_prompt_row_bytes);
  h = fnv1a_mix(h, uint64_t(k.kv_format == kv_storage::KvFormat::fp8) | (uint64_t(k.kv_draft) << 1) |
                       (uint64_t(k.speculation) << 2) | (uint64_t(k.allow_host_compute) << 3) |
                       (uint64_t(k.force_kv_indexed_mode) << 4) | (uint64_t(k.prev_kv_indexed) << 6) |
                       (uint64_t(k.force_host_compute) << 7) | (uint64_t(k.host_tiers_fixed) << 8) |
                       (uint64_t(k.single_copy_experts) << 9) | (uint64_t(k.pageable_weights_only) << 10) |
                       (uint64_t(k.decode_streamed_weights) << 11) | (uint64_t(k.decode_stream_all) << 12) |
                       (uint64_t(k.expert_cache) << 13));
  h = fnv1a_mix(h, k.expert_cache_layers_hash);
  h = fnv1a_mix(h, uint64_t(uint32_t(k.decode_experts)));
  h = fnv1a_mix(h, uint64_t(k.kv_format));
  h = fnv1a_mix(h, uint64_t(uint32_t(k.decode_sessions)));
  h = fnv1a_mix(h, k.graph_own);
  h = fnv1a_mix(h, k.graph_batch);
  h = fnv1a_mix(h, k.graph_own_taken);
  h = fnv1a_mix(h, k.graph_batch_taken);
  h = fnv1a_mix(h, k.dense_cpu_fits_hash);
  h = fnv1a_mix(h, uint64_t(k.round_width));
  h = fnv1a_mix(h, std::bit_cast<uint64_t>(k.draft_share));
  h = fnv1a_mix(h, uint64_t(uint32_t(k.draft_steps)));
  h = fnv1a_mix(h, uint64_t(uint32_t(k.context_read_rows)));
  h = fnv1a_mix(h, uint64_t(uint32_t(k.widest_round_rows)));
  h = fnv1a_mix(h, uint64_t(uint32_t(k.bound_pass_rows)));
  h = fnv1a_mix(h, uint64_t(k.expert_group_size));
  h = fnv1a_mix(h, k.expert_heat_version);
  h = fnv1a_mix(h, k.prev_decode_resident_hash);
  return size_t(h);
}

size_t UnifiedPlanner::WideCacheKeyHash::operator()(const WideCacheKey& k) const noexcept {
  uint64_t h = 14695981039346656037ull;
  h = fnv1a_mix(h, uint64_t(k.rows));
  h = fnv1a_mix(h, k.stage_ring_floor_bytes);
  h = fnv1a_mix(h, uint64_t(k.pos_begin));
  h = fnv1a_mix(h, k.session_id);
  h = fnv1a_mix(h, k.kv_geometry.hash);
  h = fnv1a_mix(h, k.kv_price.hosted_round_row_bytes);
  h = fnv1a_mix(h, k.kv_price.hosted_prompt_row_bytes);
  h = fnv1a_mix(h, k.constraints_hash);
  h = fnv1a_mix(h, uint64_t(k.max_ctx));
  h = fnv1a_mix(h, k.home_hash);
  h = fnv1a_mix(h, k.speeds_version);
  h = fnv1a_mix(h, k.price_revision);
  h = fnv1a_mix(h, uint64_t(k.active_classes_mask));
  h = fnv1a_mix(h, uint64_t(k.kv_format == kv_storage::KvFormat::fp8) | (uint64_t(k.kv_draft) << 1) |
                       (uint64_t(k.speculation) << 2));
  h = fnv1a_mix(h, uint64_t(k.kv_format));
  h = fnv1a_mix(h, uint64_t(k.expert_group_size));
  const PassSplitKey& ps = k.passes;
  h = fnv1a_mix(h, uint64_t(ps.present) | (uint64_t(ps.prefill_snapshot) << 1) | (uint64_t(ps.limits_frozen) << 2) |
                       (uint64_t(ps.keeps_any) << 3));
  if (ps.present) {
    h = fnv1a_mix(h, uint64_t(ps.begin));
    h = fnv1a_mix(h, uint64_t(ps.end));
    h = fnv1a_mix(h, uint64_t(int64_t(ps.align)));
    h = fnv1a_mix(h, uint64_t(int64_t(ps.explicit_chunk)));
    h = fnv1a_mix(h, uint64_t(int64_t(ps.base_chunk)));
    h = fnv1a_mix(h, uint64_t(ps.fresh.n));
    h = fnv1a_mix(h, uint64_t(int64_t(ps.fresh.width)));
    h = fnv1a_mix(h, uint64_t(int64_t(ps.fresh.restarts)));
    for (int64_t r : ps.fresh.restart) h = fnv1a_mix(h, uint64_t(r));
    h = fnv1a_mix(h, uint64_t(int64_t(ps.cut_count)));
    for (int64_t c : ps.cuts) h = fnv1a_mix(h, uint64_t(c));
    h = fnv1a_mix(h, uint64_t(int64_t(ps.max_rows)));
    h = fnv1a_mix(h, uint64_t(int64_t(ps.max_snap_lag)));
  }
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
    if (!is_weight_kind(o.kind)) continue;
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
                     : is_weight_kind(o.kind) && o.kind != ObjectKind::embed_weights ? keep != Keep::resident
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
    const VmmCostModel st_vmm = req.state.vmm_cost.value_or(VmmCostModel{});
    const double rates[] = {
        versioned_rate(sp.pcie_h2d_bytes_per_ms, sp.version_anchor_h2d),
        versioned_rate(sp.pcie_d2h_bytes_per_ms, sp.version_anchor_d2h),
        versioned_rate(sp.stage_bytes_per_ms, sp.version_anchor_stage),
        versioned_rate(sp.gpu_hbm_bytes_per_ms, sp.version_anchor_hbm),
        versioned_rate(sp.gpu_compute_flops_per_ms, sp.version_anchor_compute),
        sp.decode_copy_bytes_per_ms,
        sp.host_read_bytes_per_ms,
        sp.pcie_mapped_bytes_per_ms,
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
  for (const RuntimeStateSnapshot::ExpertCacheLayer& l : req.state.expert_cache_layers) {
    if (!ckey.expert_cache_layers_hash) ckey.expert_cache_layers_hash = 14695981039346656037ull;
    ckey.expert_cache_layers_hash = fnv1a_mix(ckey.expert_cache_layers_hash, uint64_t(uint32_t(l.layer)));
    ckey.expert_cache_layers_hash = fnv1a_mix(ckey.expert_cache_layers_hash, uint64_t(uint32_t(l.most_slots)));
    ckey.expert_cache_layers_hash = fnv1a_mix(ckey.expert_cache_layers_hash, uint64_t(uint32_t(l.fixed_percent)));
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
  const int64_t alloc_ctx = std::max<int64_t>({post_ctx, req.work.max_ctx, 1});
  const int64_t active_ctx = std::clamp<int64_t>(std::max<int64_t>(post_ctx, 1), 1, alloc_ctx);
  const int dec_rows = std::max(1, 1 + req.work.round_width);
  // Reserve physical KV granules through the current 4K context bucket (including in-flight speculative decode
  // headroom) so steady decode runs ~4K tokens per granule step with zero mid-bucket VMM churn or replans.
  const int64_t bucket_end = req.work.decode_bucket_end(active_ctx, alloc_ctx);
  // The budgets the solve was given; home_b is what a candidate's residency packs against, short of the pageable
  // expert stage a first solve found its rounds need (solve_staged).
  const PrefillBudgets home_given = req.state.decode_budgets.value_or(req.state.budgets);
  PrefillBudgets home_b = home_given;
  const auto ckey = decode_key(req, post_ctx, req.state.prev_decode_resident_keys.hash());

  const interfaces::KvIndexerSpec top_idx_spec = req.work.kv_indexer.value_or(interfaces::KvIndexerSpec{});
  // An OFF session (paged_kv_off(): only a successful FLYX_PAGED_KV_OFF quote freezes it) never takes the paged
  // slots, so its builder states no visit kv_draft object for the paged indexed candidate to read and refuses an
  // indexed request outright. That candidate is therefore not tried here at all under OFF -- forced, auto with an
  // indexed layout still active, or shadow-priced alike -- and OFF itself is never inferred from homes or a zero
  // paged size. Forcing strata is not refused by this: force_kv_indexed steers only this planner's choice among
  // the paged objects, while the backend layout's FLYX_KV_STRATA stays the caller's; under OFF the backend runs
  // it as the session's private eager strata copy, already priced by the quote (seq_size), never by a manifest
  // object here. Unknown/owner geometries (paged_kv_off() false) keep exactly the behaviour below.
  const bool paged_kv_off = [&] {
    const auto& g = request_kv_geometry(req);
    return g && g->paged_kv_off();
  }();
  const bool force_exact = req.work.force_kv_indexed.has_value() && !*req.work.force_kv_indexed;
  const bool force_indexed =
      !paged_kv_off && req.work.kv_draft && req.work.force_kv_indexed.has_value() && *req.work.force_kv_indexed;
  // Below the indexer's min_read_ctx (auto's switch) the copy is not read, so its candidate is not tried.
  const bool can_indexed = !paged_kv_off && req.work.kv_draft && !force_exact &&
                           active_ctx >= int64_t(top_idx_spec.min_read_ctx);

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
    if (!settled_.empty() && !force_indexed && !can_indexed) {
      if (auto plan = settled_layout(req, ckey, decode_request(req, dec_rows, alloc_ctx, bucket_end, false))) {
        ++decode_layout_reuses_;
        last_decode_ = plan;
        store_decode_layout(ckey, plan);
        return *plan;
      }
    }
  }

  WalkOptions wopt;
  wopt.vmm = req.state.vmm_cost;
  wopt.held_granule_bytes =
      (req.state.vmm_cost && req.state.vmm_cost->granule_bytes > 0) ? req.state.vmm_cost->granule_bytes
                                                                    : req.state.held_granule_bytes;
  wopt.stream_arena_kind_mask = req.state.active_classes_mask;
  wopt.include_workspace_in_arena = false;
  wopt.exclude_decode_lent_rows = true;
  wopt.pack_resident_weights_in_pool = true;

  const bool cpu_backend = req.speeds && req.speeds->is_cpu_backend;
  const bool unlimited_vram = (home_b.device_bytes == 0) || cpu_backend;

  // The rounds a decode plan's pageable expert stage covers: the widest a lowered round plan may run (never below the
  // plan's own), and the top_k the model states for each layer that leaves an expert group pageable (0, unknown: the
  // layer's every pageable group).
  auto pageable_stage_rounds_of = [&](const ResourceManifest& m, const WalkPlan& wp) {
    PageableStageRounds r;
    std::unordered_set<int> pageable_layers;
    for (const ResourceObject& o : m.objects) {
      if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer && o.id >= 0 &&
          pageable_host_read(wp, size_t(o.id)))
        pageable_layers.insert(o.owner.index);
    }
    if (pageable_layers.empty()) return r;
    r.round_rows = std::max({dec_rows, req.work.widest_round_rows, req.work.bound_pass_rows, 1});
    for (size_t s = 0; s < m.steps.size(); ++s) {
      const int pl = m.steps[s].physical_layer;
      if (pl < 0 || pageable_layers.count(pl) == 0 || r.top_k_by_layer.count(pl) != 0) continue;
      r.top_k_by_layer[pl] =
          req.estimate_step_work ? std::max(req.estimate_step_work(m, int(s), dec_rows, active_ctx).moe_top_k, 0) : 0;
    }
    return r;
  };

  struct SteadyCandidate {
    UnifiedPlan plan;
    bool any_kv_demoted = false;
    bool any_draft_demoted = false;
    bool has_native_indexer = false;
    bool native_kv_on_host = false;
    bool prev_native_kv_on_host = false;
    int global_indexed_visits = 0;
    int native_indexed_visits = 0;
    uint64_t global_kv_bytes = 0;
    uint64_t global_draft_bytes = 0;
    uint64_t global_kv_active_read_bytes = 0;
    // The decode time the VRAM indexed K/V would free saves as weight residency (ms a round).
    double shadow_vram_gain_ms = 0.0;
    // The overflow dense weights (dense_weights) the residency leaves off the device, and, when
    // the solve placed them by core/plan/dense_offload.h, their paths.
    int overflow_dense = 0;
    bool dense_offload = false;
    DenseChoice dense;
  };

  // Selecting host KV changes placement only. The manifest, layer work and expert order
  // are identical across placements and staging corrections for the same index mode.
  struct DecodeInputs {
    std::shared_ptr<const ResourceManifest> manifest;
    std::optional<WalkIndex> index;
    std::vector<int> dense, head, drafter, embed;
    std::map<int, std::vector<int>> experts;
    std::map<int, int> totals;
    std::unordered_map<int, StepWorkEstimate> work;
    std::vector<double> share;
    std::vector<double> bonus;  // per object: expert_sort_score's retention bonus over the share (ordering only)
    std::vector<StepWorkEstimate> step_work;
    bool has_heat = false;
  };
  std::array<DecodeInputs, 2> inputs;
  auto solve_candidate = [&](bool use_indexed, bool native_kv_host, bool dense_offload) -> SteadyCandidate {
    SteadyCandidate cand;
    cand.native_kv_on_host = native_kv_host;
    cand.dense_offload = dense_offload;
    const auto dec_req = decode_request(req, dec_rows, alloc_ctx, bucket_end, use_indexed);
    auto& data = inputs[size_t(use_indexed)];
    auto& m_ptr = data.manifest;
    if (!m_ptr) {
      m_ptr = use_cache ? manifest_for(req, dec_req, size_t(use_indexed))
                        : std::make_shared<const ResourceManifest>(req.build_manifest(dec_req));
    }
    const ResourceManifest& m = *m_ptr;
    if (m.objects.empty()) {
      cand.plan.error = m.refusal.empty()
                            ? "UnifiedPlanner::solve_decode_layout: model emitted empty resource manifest"
                            : "UnifiedPlanner::solve_decode_layout: model refused the manifest: " + m.refusal;
      return cand;
    }
    if (!data.index) data.index.emplace(m);
    const WalkIndex& index = *data.index;

    // Identify global visits that declare a KV indexer purely from the manifest:
    //  - Strata low-bit draft indexer (`ObjectKind::kv_draft` objects, switched by `use_indexed`)
    //  - Native model indexer (e.g. QSA `KvIndexerSpec::native` on `ResourceStep::kv_indexer`, always on in math,
    //    whose `kv_exact` placement VRAM vs pinned zero-copy `host_read` is chosen by `native_kv_host`).
    std::unordered_set<int> indexed_visits;
    for (const ResourceObject& o : m.objects) {
      if (o.kind == ObjectKind::kv_draft && o.owner.kind == OwnerKind::visit && o.bytes > 0) {
        indexed_visits.insert(o.owner.index);
      }
    }
    std::unordered_set<int> paged_kv_visits;
    for (const ResourceObject& o : m.objects) {
      if (o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::visit && o.bytes > 0) {
        paged_kv_visits.insert(o.owner.index);
      }
    }
    std::unordered_set<int> native_visits;
    for (const auto& st : m.steps) {
      if (st.kind != interfaces::StepKind::layer || st.visit < 0) continue;
      if (paged_kv_visits.count(st.visit) == 0 || indexed_visits.count(st.visit) != 0) continue;
      const interfaces::KvIndexerSpec* nidx = m.kv_indexer_of(st);
      if (nidx && nidx->native && nidx->valid()) native_visits.insert(st.visit);
    }
    bool any_draft_step_use = false;
    if (use_indexed) {
      for (const auto& st : m.steps) {
        for (const auto& u : st.uses) {
          if (u.object >= 0 && size_t(u.object) < m.objects.size() &&
              m.objects[size_t(u.object)].kind == ObjectKind::kv_draft) {
            any_draft_step_use = true;
            break;
          }
        }
        if (any_draft_step_use) break;
      }
      if (indexed_visits.empty() || !any_draft_step_use) {
        cand.plan.error = "model manifest declares no active kv_draft indexer";
        return cand;
      }
    }
    cand.global_indexed_visits = int(indexed_visits.size());
    cand.native_indexed_visits = int(native_visits.size());
    cand.has_native_indexer = !native_visits.empty();

    // Count visits per physical layer so looped layers (visited 3x per round on Inkling) get higher priority per VRAM
    // byte when packing 2D expert groups onto GPU.
    std::map<int, int> phys_visit_count;
    for (const auto& st : m.steps) {
      if (st.kind == interfaces::StepKind::layer && st.physical_layer >= 0) {
        ++phys_visit_count[st.physical_layer];
      }
    }

    const size_t N = m.objects.size();
    WalkPlan wp = floor_plan(m);
    wp.host_pageable.assign(N, 0);
    wp.ownership.assign(N, OwnershipPolicy::single_copy);
    wp.host_tier.assign(N, int8_t(FLYX_RES_HOST_UNSPECIFIED));
    std::vector<ObjectLocation> locs(N, ObjectLocation::host_read);

    // Base steady decode placement (P11/P12):
    //   - graph -> resident; non-visit scratch/rows/taps -> lent
    //   - Exact mode: visit kv_exact & recurrent_state -> resident; kv_draft -> lent
    //   - Indexed mode (Strata): kv_draft & sliding-window kv_exact & recurrent_state -> resident; global kv_exact -> host_read
    //   - Native indexer host mode (QSA): native-indexed visit kv_exact -> pinned host_read (0 VRAM, sparse PCIe read)
    //   - ALL movable weights (dense, head, drafter, embed, MoE experts) start at host_read (unless session_resident)
    //     and compete uniformly inside the Multiple-Choice Knapsack DP!
    const uint64_t kv_gran = wopt.vmm && wopt.vmm->granule_bytes > 0 ? wopt.vmm->granule_bytes : wopt.held_granule_bytes;
    std::map<int, std::vector<int>> exact_global_kv_by_visit;
    std::map<int, std::vector<int>> indexed_global_kv_by_visit;
    std::vector<int> draft_ids;
    bool saw_prev_native_res = false;
    for (const ResourceObject& o : m.objects) {
      const size_t id = size_t(o.id);
      if (o.kind == ObjectKind::graph) {
        wp.keep[id] = Keep::resident;
        locs[id] = ObjectLocation::resident;
      } else if (o.kind == ObjectKind::recurrent_state && o.owner.kind == OwnerKind::visit) {
        wp.keep[id] = Keep::resident;
        locs[id] = ObjectLocation::resident;
      } else if (o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::visit) {
        const bool is_strata_visit = indexed_visits.count(o.owner.index) != 0;
        const bool is_native_visit = native_visits.count(o.owner.index) != 0;
        const bool is_indexed_visit = is_strata_visit || is_native_visit;
        if (is_indexed_visit) cand.global_kv_bytes += index.committed_bytes(id, kv_gran);
        if (is_native_visit && req.state.prev_decode_resident_keys.count(object_key_of(o)) != 0) {
          saw_prev_native_res = true;
        }
        if ((use_indexed && is_strata_visit) || (native_kv_host && is_native_visit)) {
          wp.keep[id] = Keep::host_read;
          locs[id] = ObjectLocation::host_read;
          if (is_native_visit) {
            // Native QSA kernels dereference KvRef directly via mapped pinned host pointers (no page_ctx gather).
            wp.host_tier[id] = int8_t(FLYX_RES_HOST_PINNED);
          }
          indexed_global_kv_by_visit[o.owner.index].push_back(o.id);
        } else {
          wp.keep[id] = Keep::resident;
          locs[id] = ObjectLocation::resident;
          if (is_indexed_visit) exact_global_kv_by_visit[o.owner.index].push_back(o.id);
        }
      } else if (o.kind == ObjectKind::kv_draft && o.owner.kind == OwnerKind::visit) {
        cand.global_draft_bytes += index.committed_bytes(id, kv_gran);
        if (use_indexed) {
          wp.keep[id] = Keep::resident;
          locs[id] = ObjectLocation::resident;
          draft_ids.push_back(o.id);
        } else {
          wp.keep[id] = Keep::lent;
          wp.ownership[id] = OwnershipPolicy::keep_host_for_streaming;
          locs[id] = ObjectLocation::lent;
        }
      } else if (always_resident(o.kind, o.owner.kind)) {
        wp.keep[id] = Keep::resident;
        locs[id] = ObjectLocation::resident;
      } else if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state ||
                 o.kind == ObjectKind::row_result || o.kind == ObjectKind::feature_tap ||
                 o.kind == ObjectKind::staging || o.kind == ObjectKind::kv_draft) {
        wp.keep[id] = Keep::lent;
        wp.ownership[id] = OwnershipPolicy::keep_host_for_streaming;
        locs[id] = ObjectLocation::lent;
      } else if (is_weight_kind(o.kind)) {
        // Only routed experts have an on-demand device stage. Other weights need a device home
        // when the caller rules out mapped reads, before experts compete for the remaining space.
        if ((req.state.pageable_weights_only && o.kind != ObjectKind::expert_group) ||
            req.state.session_resident_keys.count(object_key_of(o)) != 0) {
          wp.keep[id] = Keep::resident;
          locs[id] = ObjectLocation::resident;
        } else {
          wp.keep[id] = Keep::host_read;
          locs[id] = ObjectLocation::host_read;
        }
      }
    }
    cand.prev_native_kv_on_host = cand.has_native_indexer && req.work.is_decode_round && req.work.pos_begin > 0 &&
                                  !req.state.prev_decode_resident_keys.empty() && !saw_prev_native_res;
    for (const auto& st : m.steps) {
      for (const auto& u : st.uses) {
        if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
        const ResourceObject& o = m.objects[size_t(u.object)];
        if (o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::visit &&
            (indexed_visits.count(o.owner.index) != 0 || native_visits.count(o.owner.index) != 0)) {
          cand.global_kv_active_read_bytes += (u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
        }
      }
    }

    auto check_fit = [&](const WalkPlan& cand_wp, WalkResult* wr_out) -> bool {
      WalkResult wr = walk(index, cand_wp, wopt);
      if (!wr.valid) {
        if (wr_out) *wr_out = std::move(wr);
        return false;
      }
      const uint64_t dev_need = wr.held_peak_bytes > 0 ? wr.held_peak_bytes : wr.arena_peak_bytes;
      if (wr_out) *wr_out = std::move(wr);
      return home_b.device_bytes == 0 || dev_need <= home_b.device_bytes;
    };

    // M4-4: Indexed global kv_exact stays off VRAM (Keep::host_read -> Pinned or Pageable via SparseKvFetcher)
    // so 100% of reclaimed VRAM goes to hot MoE experts (8/8 Indexed, 0 VRAM kv_exact).
    (void)indexed_global_kv_by_visit;

    // Demote enough complete KV visits to cover the deficit. Only page rounding or a
    // change in the arena can leave a residual. Each visit is processed at most once.
    WalkResult state;
    auto visit = exact_global_kv_by_visit.rbegin();
    auto draft = draft_ids.rbegin();
    while (!unlimited_vram && !check_fit(wp, &state) && state.valid) {
      const uint64_t held = state.held_peak_bytes ? state.held_peak_bytes : state.arena_peak_bytes;
      uint64_t deficit = held - home_b.device_bytes;
      const auto demote = [&](int id) {
        wp.keep[size_t(id)] = Keep::host_read;
        locs[size_t(id)] = ObjectLocation::host_read;
        deficit -= std::min(deficit, index.committed_bytes(size_t(id), held_granule_of(req.state)));
      };
      if (use_indexed) {
        if (draft == draft_ids.rend()) break;
        while (deficit && draft != draft_ids.rend()) demote(*draft++);
        cand.any_draft_demoted = true;
      } else {
        if (visit == exact_global_kv_by_visit.rend()) break;
        while (deficit && visit != exact_global_kv_by_visit.rend()) {
          for (int id : visit->second) demote(id);
          ++visit;
        }
        cand.any_kv_demoted = true;
      }
    }

    // The layers whose residents the rounds may replace by the experts they route to: one the backend names (any, before
    // it packed the experts), every expert an object of its own, all of one size, with its host copy in pinned memory.
    const auto cache_layer = [&](int layer) -> const RuntimeStateSnapshot::ExpertCacheLayer* {
      static const RuntimeStateSnapshot::ExpertCacheLayer unbounded{};
      if (req.state.expert_cache_layers.empty()) return &unbounded;
      for (const auto& l : req.state.expert_cache_layers)
        if (l.layer == layer) return &l;
      return nullptr;
    };
    const auto takes_expert_cache = [&](int layer, const std::vector<int>& ids) {
      if (!req.state.expert_cache || req.work.force_host_compute || req.state.pageable_weights_only || ids.size() < 2 ||
          !cache_layer(layer))
        return false;
      const uint64_t bytes = m.objects[size_t(ids.front())].bytes;
      return std::all_of(ids.begin(), ids.end(), [&](int id) {
        const ResourceObject& o = m.objects[size_t(id)];
        return o.expert_count <= 1 && o.bytes == bytes && !req.state.pageable_weight(object_key_of(o));
      });
    };

    // A layer's MoE gain depends on the whole expert prefix. The steady-state DP also
    // supplies the cost of giving up VRAM for indexed KV.
    auto& dense_ids = data.dense;
    auto& head_ids = data.head;
    auto& drafter_ids = data.drafter;
    auto& embed_ids = data.embed;
    auto& layer_expert_groups = data.experts;
    auto& layer_total_experts = data.totals;
    auto& layer_work_meta = data.work;
    auto& any_heat_signal = data.has_heat;
    auto expert_obj_share = [&](const ResourceObject& o) { return data.share[size_t(o.id)]; };
    // Placement variants of one manifest execute the same math at the same context.
    auto work_at = [&](size_t step, int rows) {
      return req.estimate_step_work ? req.estimate_step_work(m, int(step), rows, active_ctx)
                                    : estimate_manifest_step_work(m, int(step), active_ctx);
    };
    if (data.share.empty()) {
      std::map<int, double> layer_prior_sum;
      for (const ResourceObject& o : m.objects) {
        if (o.bytes == 0) continue;
        if (o.kind == ObjectKind::dense_weights) dense_ids.push_back(o.id);
        else if (o.kind == ObjectKind::head_weights) head_ids.push_back(o.id);
        else if (o.kind == ObjectKind::drafter_weights) drafter_ids.push_back(o.id);
        else if (o.kind == ObjectKind::embed_weights) embed_ids.push_back(o.id);
        else if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer) {
          layer_expert_groups[o.owner.index].push_back(o.id);
          layer_total_experts[o.owner.index] += (o.expert_count > 0 ? int(o.expert_count) : 1);
          if (o.prior_heat > 0.0) layer_prior_sum[o.owner.index] += o.prior_heat;
        }
      }
      auto share_of = [&](const ResourceObject& o) -> double {
        const int p = o.owner.index;
        const int tot = std::max(layer_total_experts[p], 1);
        const int cnt = o.expert_count > 0 ? int(o.expert_count) : 1;
        if (req.expert_heat && req.expert_heat->has_signal(p)) {
          return req.expert_heat->heat_share(p, int(o.expert_first), cnt, tot);
        }
        if (const auto pit = layer_prior_sum.find(p); pit != layer_prior_sum.end() && pit->second > 0.0) {
          return std::max(0.0, o.prior_heat) / pit->second;
        }
        return double(cnt) / double(tot);
      };
      data.share.resize(N);
      for (const auto& o : m.objects)
        if (o.kind == ObjectKind::expert_group) data.share[size_t(o.id)] = share_of(o);
      any_heat_signal =
          (req.expert_heat && req.expert_heat->has_any_signal()) ||
          std::any_of(layer_prior_sum.begin(), layer_prior_sum.end(), [](const auto& kv) { return kv.second > 0.0; });
      // Retaining a resident expert saves its next swap over expert_swap_rounds.
      // Keep this bonus out of the probabilities used to price execution.
      const HardwareSpeeds hysteresis_fallback = HardwareSpeeds::conservative_defaults();
      const HardwareSpeeds& hsp = (req.speeds && req.speeds->valid()) ? *req.speeds : hysteresis_fallback;
      const double h_r_h2d = std::max(hsp.pcie_h2d_bytes_per_ms, 1.0);
      const double h_r_pg =
          std::max(hsp.decode_copy_bytes_per_ms > 0.0 ? hsp.decode_copy_bytes_per_ms : hsp.stage_bytes_per_ms, 1.0);
      const double h_r_cold =
          std::max({hsp.cpu_cold_bytes_per_ms, hsp.host_read_bytes_per_ms, hsp.pcie_mapped_bytes_per_ms, h_r_h2d, 1.0});
      // Residents that rounds replace by the experts they route to (a layer that takes the cache) all stay: a hotter
      // expert comes in with the first round that routes to it, for the same copy (one round's cold reads are at least
      // any share).  Such a layer's experts are ranked by what the device holds even without heat; every other layer's
      // are priced and ranked as without the cache.
      std::unordered_set<int> cache_capable;
      for (const auto& [p, ids] : layer_expert_groups)
        if (takes_expert_cache(p, ids)) cache_capable.insert(p);
      const auto expert_swap_rounds = [&](int layer) {
        return cache_capable.count(layer) != 0 ? 1.0 : double(amort.expert_swap_rounds);
      };
      const auto ranked = [&](int layer) {
        return any_heat_signal ||
               (cache_capable.count(layer) != 0 && !req.state.prev_decode_resident_keys.empty());
      };
      data.step_work.reserve(m.steps.size());
      for (size_t s = 0; s < m.steps.size(); ++s) {
        data.step_work.push_back(work_at(s, dec_rows));
        const int pl = m.steps[s].physical_layer;
        if (pl >= 0) layer_work_meta.try_emplace(pl, data.step_work.back());
      }
      auto expert_sort_score = [&](const ResourceObject& o) -> double {
        double s = expert_obj_share(o);
        if (!req.state.prev_decode_resident_keys.empty()) {
          const uint64_t k = object_key_of(o);
          if (req.state.prev_decode_resident_keys.count(k) != 0) {
            const bool is_pg = req.state.pageable_weight(k);
            const double swap_ms = double(o.bytes) / (is_pg ? h_r_pg : h_r_h2d);
            const int visits = std::max(1, phys_visit_count[o.owner.index]);
            const auto it = layer_work_meta.find(o.owner.index);
            const int topk = it == layer_work_meta.end() ? 8 : std::max(it->second.moe_top_k, 1);
            const double cold_round_ms =
                double(visits) * double(topk) * double(dec_rows) * (double(o.bytes) / h_r_cold);
            if (cold_round_ms > 1e-9) {
              s += swap_ms / (expert_swap_rounds(o.owner.index) * cold_round_ms);
            }
          }
        }
        return s;
      };
      // Heat and swap cost are constant for this request. Evaluate once per group.
      std::vector<float> score(m.objects.size(), 0.f);
      data.bonus.assign(N, 0.0);
      for (auto& [p, vec] : layer_expert_groups) {
        const bool by_score = ranked(p);
        for (int id : vec) {
          const double sc = expert_sort_score(m.objects[size_t(id)]);
          data.bonus[size_t(id)] = std::max(0.0, sc - data.share[size_t(id)]);
          score[size_t(id)] = sort_value(sc);
        }
        std::sort(vec.begin(), vec.end(), [&](int a, int b) {
          if (by_score) {
            const float sa = score[size_t(a)], sb = score[size_t(b)];
            if (sa != sb) return sa > sb;
          }
          if (m.objects[size_t(a)].expert_first != m.objects[size_t(b)].expert_first)
            return m.objects[size_t(a)].expert_first < m.objects[size_t(b)].expert_first;
          return a < b;
        });
      }
    }

    // A layer's dense object as its paths off the device price it (core/plan/dense_offload.h): read whole by every step
    // that uses it (the backends' decode dense ring holds layers; the output head, which drafters also read, stays read
    // in place).
    const auto is_dense_class = [](ObjectKind k) { return k == ObjectKind::dense_weights; };
    std::vector<int> dense_visits;  // per object: the steps that read it (dense-class objects only)
    std::vector<double> dense_flops_per_row;  // per object: its steps' GEMM FLOPs a row
    if (dense_offload) {
      dense_visits.assign(N, 0);
      dense_flops_per_row.assign(N, 0.0);
      for (size_t st = 0; st < m.steps.size(); ++st) {
        const StepWorkEstimate& w = data.step_work[st];
        const double gemm_row = std::max(0.0, w.compute_flops - w.attn_flops) / double(dec_rows);
        // A step's GEMM FLOPs belong to the dense-class objects it reads, split by their bytes.
        uint64_t dense_bytes = 0;
        for (const auto& u : m.steps[st].uses)
          if (u.object >= 0 && size_t(u.object) < N && is_dense_class(m.objects[size_t(u.object)].kind))
            dense_bytes += m.objects[size_t(u.object)].bytes;
        for (const auto& u : m.steps[st].uses) {
          if (u.object < 0 || size_t(u.object) >= N || !is_dense_class(m.objects[size_t(u.object)].kind)) continue;
          ++dense_visits[size_t(u.object)];
          if (dense_bytes > 0)
            dense_flops_per_row[size_t(u.object)] +=
                gemm_row * double(m.objects[size_t(u.object)].bytes) / double(dense_bytes);
        }
      }
    }
    const auto dense_object_of = [&](const ResourceObject& o) {
      const size_t id = size_t(o.id);
      DenseOffloadObject d;
      d.id = o.id;
      d.bytes = o.bytes;
      d.visits = std::max(dense_visits[id], 1);
      d.flops_per_row = dense_flops_per_row[id];
      d.pageable = wp.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE);
      if (o.kind == ObjectKind::dense_weights && o.owner.kind == OwnerKind::layer)
        for (const DenseCpuFit& f : req.dense_cpu_fits)
          if (f.physical_layer == o.owner.index) d.cpu = f;
      return d;
    };

    // Of them, those this residency leaves enough experts to replace, each with the experts a token routes to there.
    std::unordered_map<int, int> cached_layers;

    // The weights the residency placed on the device and what each saves a round per byte held: the order the dense
    // offload below gives them up in when a streaming arena needs their room (least valuable first).
    std::vector<std::pair<int, double>> resident_density;
    if (unlimited_vram) {
      for (const ResourceObject& o : m.objects) {
        if (is_weight_kind(o.kind)) {
          wp.keep[size_t(o.id)] = Keep::resident;
          locs[size_t(o.id)] = ObjectLocation::resident;
        }
      }
      if (use_indexed) {
        for (const auto& [v, ids] : indexed_global_kv_by_visit) {
          for (int id : ids) {
            wp.keep[size_t(id)] = Keep::resident;
            locs[size_t(id)] = ObjectLocation::resident;
          }
        }
      }
    } else {
      auto try_promote_batch = [&](const std::vector<int>& ids) -> bool {
        if (ids.empty()) return true;
        WalkPlan trial = wp;
        for (int id : ids) trial.keep[size_t(id)] = Keep::resident;
        if (check_fit(trial, nullptr)) {
          wp = std::move(trial);
          for (int id : ids) locs[size_t(id)] = ObjectLocation::resident;
          return true;
        }
        return false;
      };

      // No placement changed since the last KV capacity check.
      const auto& base_wr = state;
      const uint64_t base_dev = base_wr.held_peak_bytes ? base_wr.held_peak_bytes : base_wr.arena_peak_bytes;
      if (base_wr.valid && base_dev <= home_b.device_bytes) {
        const uint64_t gran =
            wopt.vmm.has_value() ? wopt.vmm->granule_bytes : std::max<uint64_t>(wopt.held_granule_bytes, 1);
        auto ceil_g = [&](uint64_t b) -> uint64_t { return b > 0 ? ((b + gran - 1) / gran) * gran : uint64_t{0}; };
        uint64_t cur_pool = 0;
        for (const ResourceObject& o : m.objects) {
          if (wp.keep[size_t(o.id)] == Keep::resident && o.bytes > 0 && is_weight_kind(o.kind)) {
            cur_pool = ((cur_pool + 255ull) & ~255ull) + o.bytes;
          }
        }
        const uint64_t base_pool_held = ceil_g(base_wr.stream_arena_bytes + cur_pool);
        const uint64_t base_fixed_dev = base_dev >= base_pool_held ? (base_dev - base_pool_held) : 0;
        const uint64_t max_pool_held =
            (home_b.device_bytes > base_fixed_dev) ? (((home_b.device_bytes - base_fixed_dev) / gran) * gran) : 0ull;
        const uint64_t max_w_pool =
            (max_pool_held > base_wr.stream_arena_bytes) ? (max_pool_held - base_wr.stream_arena_bytes) : 0ull;
        const uint64_t avail_pool_bytes = (max_w_pool > cur_pool) ? (max_w_pool - cur_pool) : 0ull;

        const HardwareSpeeds fallback_sp = HardwareSpeeds::conservative_defaults();
        const HardwareSpeeds& dp_sp = (req.speeds && req.speeds->valid()) ? *req.speeds : fallback_sp;
        const double v_map = std::max(dp_sp.host_read_bytes_per_ms > 0.0
                                          ? dp_sp.host_read_bytes_per_ms
                                          : (dp_sp.pcie_mapped_bytes_per_ms > 0.0 ? dp_sp.pcie_mapped_bytes_per_ms
                                                                                  : dp_sp.pcie_h2d_bytes_per_ms),
                                      1.0);
        const double v_hbm = std::max(dp_sp.gpu_hbm_bytes_per_ms, 1.0);
        const double per_byte_save = std::max(0.0, 1.0 / v_map - 1.0 / v_hbm);
        // The output head has no overflow path but its read in place, which a round's GEMV reads at the backend's
        // measured dense rate where it gave one (the rate the round's pricing charges it at): what a byte of it held
        // saves, against what the search prices a read in place at (the generic mapped read; 1 where nothing measured).
        const double head_gemv_save =
            dp_sp.dense_host_read_bytes_per_ms > 0.0
                ? std::max(0.0, 1.0 / dp_sp.dense_host_read_bytes_per_ms - 1.0 / v_hbm)
                : -1.0;
        const double mapped_read_save = 1.0 / std::max(dp_sp.mapped_read_bytes_per_ms(), 1.0) - 1.0 / v_hbm;
        const double head_read_scale =
            head_gemv_save >= 0.0 && mapped_read_save > 0.0 ? head_gemv_save / mapped_read_save : 1.0;
        const double head_per_byte_save = head_gemv_save >= 0.0 ? head_gemv_save : per_byte_save;
        // A layer whose MLP the CPU may run costs a round no more off the device than that path does, however slowly
        // the link would read it: what it saves there, as a share of what its read in place would cost.
        const DenseRates dense_rates = DenseRates::of(dp_sp);
        auto dense_save_scale = [&](int id, double read_save) {
          if (!dense_offload || !(read_save > 0.0)) return 1.0;
          const DenseOffloadObject d = dense_object_of(m.objects[size_t(id)]);
          if (!dense_cpu_allowed(d, dp_sp, req.work.allow_host_compute, req.work.force_host_compute)) return 1.0;
          const DensePathPrice p = price_dense_paths(d, dec_rows, dp_sp, dense_rates);
          const double read_ms = double(d.visits) * double(d.bytes) * read_save;
          return read_ms > 0.0 ? std::clamp((p.cpu_ms - p.gpu_ms) / read_ms, 0.0, 1.0) : 1.0;
        };

        struct PromotedItem {
          int obj_id = -1;
          double marginal_density = 0.0;  // ms a round saved per byte held
        };
        std::vector<PromotedItem> promoted;
        const uint64_t kv_vram_freed =
            cand.global_kv_bytes > cand.global_draft_bytes ? cand.global_kv_bytes - cand.global_draft_bytes : 0ull;
        // A drafter's draft steps a round runs on average: draft_steps in each round that drafts, draft_share of them.
        const double draft_reads =
            req.work.speculation ? req.work.draft_share * double(req.work.draft_steps) : 0.0;
        // The head's reads a round, in wholes of it: the round's logits, and what a drafter's picks through it read as
        // the round's price reads them (the drafters' round step's use of it, each further draft step's
        // draft_step_bytes).
        const auto head_reads = [&](int id) {
          const ResourceObject& o = m.objects[size_t(id)];
          if (!req.work.speculation || o.bytes == 0) return 1.0;
          double picked = 0.0;
          for (const auto& st : m.steps) {
            if (st.kind != interfaces::StepKind::drafter_round) continue;
            for (const auto& u : st.uses)
              if (u.object == id) picked += double(u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
          }
          picked += std::max(0.0, draft_reads - 1.0) * double(o.draft_step_bytes);
          return 1.0 + picked / double(o.bytes);
        };
        // A context part's reads a round: every round's, but a part whose context may wait for a round that drafts
        // where the backend keeps the taps: the rounds that draft, and the others' rows once in context_read_rows of
        // them (a plain round's one row, a lookup round's many).
        const double context_reads = [&] {
          if (!req.work.speculation || req.work.context_read_rows == 0) return 1.0;
          const double share = req.work.draft_share;
          return share + (1.0 - share) * double(dec_rows) / double(req.work.context_read_rows);
        }();
        // The routed experts a layer's row picks: the model's top_k (its layer step's work, else the model tree's MoE
        // node of it: a drafter's own routed layer's), else what the in-place reads of the first step that reads its
        // experts say (its layer step; a drafter's own routed layer's, the drafter's round).
        auto layer_top_k = [&](int p) {
          int top_k = 1;
          if (auto wit = layer_work_meta.find(p); wit != layer_work_meta.end()) {
            top_k = std::max(wit->second.moe_top_k, 1);
            if (wit->second.moe_flops_per_route > 0.0) return top_k;
          }
          if (const int k = tree_routed_top_k(req.bound_model ? req.bound_model->tree : nullptr, p); k > 0) return k;
          double total_full = 0.0, total_read = 0.0;
          for (const auto& st : m.steps) {
            // Another layer's step reads that layer's experts alone.
            if (st.kind == interfaces::StepKind::layer && st.physical_layer != p) continue;
            for (const auto& u : st.uses) {
              if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
              const ResourceObject& o = m.objects[size_t(u.object)];
              if (o.kind != ObjectKind::expert_group || o.owner.kind != OwnerKind::layer || o.owner.index != p)
                continue;
              total_full += double(u.bytes);
              total_read += double(u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
            }
            if (total_full > 0.0) break;
          }
          if (total_full > 0.0 && total_read > 0.0 && total_read < total_full * 0.99) {
            const int tot_e = std::max(layer_total_experts[p], 1);
            top_k = std::clamp(int(std::llround((total_read / total_full) * double(tot_e) / double(dec_rows))), 1, tot_e);
          }
          return top_k;
        };
        // The embedding table: its own step gathers a row a token, but a tied head, or a drafter's tied pick, reads
        // the table in place beside it (EmbedRead::whole_table: every row a round), each such read as a head's own.
        auto embed_read_bytes = [&](int id) {
          const ResourceObject& o = m.objects[size_t(id)];
          uint64_t read = std::min<uint64_t>(o.bytes, uint64_t(dec_rows) * 4096ull);
          for (const auto& st : m.steps) {
            if (st.kind == interfaces::StepKind::embed) continue;
            for (const auto& u : st.uses)
              if (u.object == id) read += u.read_in_place_bytes ? u.read_in_place_bytes : u.bytes;
          }
          return read;
        };
        // Drafter weights, by what a round reads of them: the parts its context step reads, every round (a plain one
        // too: ResourceObject::read_by_context) unless that step may wait (context_reads), and each part whole in
        // every draft step (draft_reads), but a sparse lookup part (DFlash2's selector codebooks), whose uses state
        // what a round of drafts reads of it (read_in_place_bytes < bytes), in the rounds that draft.
        auto drafter_read_bytes = [&](int id) -> double {
          if (!req.work.speculation) return 0.0;
          const ResourceObject& o = m.objects[size_t(id)];
          uint64_t sparse_read = 0;
          bool any_sparse = false;
          for (const auto& st : m.steps) {
            for (const auto& u : st.uses) {
              if (u.object != id) continue;
              if (u.read_in_place_bytes > 0 && u.read_in_place_bytes < o.bytes) {
                sparse_read += u.read_in_place_bytes;
                any_sparse = true;
              }
            }
          }
          if (any_sparse) return req.work.draft_share * double(sparse_read);
          const double context = !o.read_by_context ? 0.0 : o.context_may_wait ? context_reads : 1.0;
          return (context + draft_reads) * double(o.bytes);
        };

        // The placement search (core/plan/decode_placement.h) chooses the steady residency: every movable weight's
        // reads and every layer's exact gain curve filled by saving per byte within the room the walk leaves them.  The
        // exact walk below stays the only proof of fit.  A forced CPU split keeps the knapsack curves (the search
        // places nothing on a CPU: Gate 4), as does a refusal.
        bool placed_by_search = false;
        if (!req.work.force_host_compute) {
          std::vector<uint8_t> movable(N, 0);
          auto mark = [&](const std::vector<int>& ids) {
            for (int id : ids)
              if (wp.keep[size_t(id)] != Keep::resident) movable[size_t(id)] = 1;
          };
          mark(dense_ids);
          mark(head_ids);
          mark(drafter_ids);
          mark(embed_ids);
          for (const auto& [p, vec] : layer_expert_groups) mark(vec);
          const LayerMoeFn moe_of = [&](int p) {
            LayerMoe lm;
            lm.top_k = layer_top_k(p);
            if (auto wit = layer_work_meta.find(p); wit != layer_work_meta.end())
              lm.flops_per_route = wit->second.moe_flops_per_route;
            return lm;
          };
          std::vector<double> read_bytes(N, 0.0);
          for (int id : dense_ids)
            read_bytes[size_t(id)] =
                double(std::max(1, phys_visit_count[m.objects[size_t(id)].owner.index])) *
                double(m.objects[size_t(id)].bytes) * dense_save_scale(id, mapped_read_save);
          for (int id : head_ids)
            read_bytes[size_t(id)] = head_reads(id) * head_read_scale * double(m.objects[size_t(id)].bytes);
          for (int id : drafter_ids) read_bytes[size_t(id)] = drafter_read_bytes(id);
          for (int id : embed_ids) read_bytes[size_t(id)] = double(embed_read_bytes(id));
          std::vector<uint8_t> host_pageable(N, 0);
          for (const ResourceObject& o : m.objects)
            if (movable[size_t(o.id)]) host_pageable[size_t(o.id)] = req.state.pageable_weight(object_key_of(o));
          // Placement is free, as the knapsack's: retention is priced once, by the expert bonus (a previous decode
          // resident's swap saved over expert_swap_rounds).  Charging the move from the bound layout as well counts
          // it twice and keeps a prefill's residents over decode's hot experts (Qwen4-35B, RTX 5070 Ti, after an
          // 8192-row prompt: decode hit rate 76.5% against the knapsack's 79.2%, 508 against 546 tok/s).
          DecodeStep step;
          step.speeds = &dp_sp;
          step.rows = dec_rows;
          step.draft_share = req.work.speculation ? req.work.draft_share : 0.0;
          step.expert_share = data.share;
          step.expert_bonus = data.bonus;
          step.read_bytes = read_bytes;
          step.host_pageable = host_pageable;
          step.room_bytes = avail_pool_bytes;
          step.granule_bytes = gran;
          const DecodePlacement ans = place_decode_weights(placement_index_.get(m_ptr, movable, moe_of), step);
          if (ans.ok) {
            placed_by_search = true;
            for (size_t i = 0; i < ans.resident.size(); ++i) promoted.push_back({ans.resident[i], ans.density[i]});
            // The VRAM indexed K/V would free is worth what the least valuable residents it displaces save.
            if (kv_vram_freed > 0) {
              uint64_t left = kv_vram_freed;
              double gain = 0.0;
              for (size_t i = ans.resident.size(); i-- > 0 && left > 0;) {
                const uint64_t b = std::min<uint64_t>(m.objects[size_t(ans.resident[i])].bytes, left);
                gain += ans.density[i] * double(b);
                left -= b;
              }
              cand.shadow_vram_gain_ms = gain;
            }
          }
        }

        if (!placed_by_search) {
          std::vector<KnapsackGroup> dp_groups;
          dp_groups.reserve(dense_ids.size() + head_ids.size() + drafter_ids.size() + embed_ids.size() +
                            layer_expert_groups.size());

          // 1. Dense layer weights (read 100% on every visit -> visits * bytes * per_byte_save).
          for (int id : dense_ids) {
            if (wp.keep[size_t(id)] == Keep::resident) continue;
            const ResourceObject& o = m.objects[size_t(id)];
            const int v = std::max(1, phys_visit_count[o.owner.index]);
            const double gain = double(v) * double(o.bytes) * per_byte_save * dense_save_scale(id, per_byte_save);
            dp_groups.push_back(build_binary_knapsack_group(id, {id}, {o.bytes}, gain));
          }
          // 2. Output head weights (read on target logits and by a drafter's picks through it: head_reads).
          for (int id : head_ids) {
            if (wp.keep[size_t(id)] == Keep::resident) continue;
            const ResourceObject& o = m.objects[size_t(id)];
            const double gain = head_reads(id) * double(o.bytes) * head_per_byte_save;
            dp_groups.push_back(build_binary_knapsack_group(id, {id}, {o.bytes}, gain));
          }
          // 3. Drafter weights (P11: competes dynamically against experts & KV! Dense parts read whole; sparse lookup
          //    parts such as selector codebooks use their declared read_in_place_bytes).
          for (int id : drafter_ids) {
            if (wp.keep[size_t(id)] == Keep::resident) continue;
            const ResourceObject& o = m.objects[size_t(id)];
            const double gain = drafter_read_bytes(id) * per_byte_save;
            dp_groups.push_back(build_binary_knapsack_group(id, {id}, {o.bytes}, gain));
          }
          // 4. Embedding table: its own step gathers a row a token (tiny read bytes -> naturally dead last in DP),
          // but a tied head, or a drafter's tied pick, reads the table in place beside it (EmbedRead::whole_table: every
          // row a round), and each such read counts as a head of its own would.
          for (int id : embed_ids) {
            if (wp.keep[size_t(id)] == Keep::resident) continue;
            const ResourceObject& o = m.objects[size_t(id)];
            uint64_t read = std::min<uint64_t>(o.bytes, uint64_t(dec_rows) * 4096ull);
            for (const auto& st : m.steps) {
              if (st.kind == interfaces::StepKind::embed) continue;
              for (const auto& u : st.uses)
                if (u.object == id) read += u.read_in_place_bytes ? u.read_in_place_bytes : u.bytes;
            }
            const double gain = double(read) * per_byte_save;
            dp_groups.push_back(build_binary_knapsack_group(id, {id}, {o.bytes}, gain));
          }
          // 5. MoE layers: exact probabilistic expectation f_l(m) = E[T_l(D_l, T_l, R)] as Multiple-Choice groups!
          for (const auto& [p, vec] : layer_expert_groups) {
            // A drafter's own routed experts (an expert layer no layer step reads: an MTP's, its draft round's) save
            // that in the rounds that draft alone.
            const auto pv = phys_visit_count.find(p);
            const double group_reads = pv != phys_visit_count.end() && pv->second > 0 ? 1.0
                                       : req.work.speculation                       ? req.work.draft_share
                                                                                    : 0.0;
            if (group_reads <= 0.0) continue;
            MoeLayerCurveInput lc;
            lc.physical_layer = p;
            lc.visits = std::max(1, phys_visit_count[p]);
            // Auto splits are opportunistic after routing. Do not evict a hot weight on the
            // assumption that a CPU handoff will pay for the resulting additional PCIe traffic.
            lc.allow_cpu_compute = false;
            lc.force_cpu_compute = req.work.force_host_compute && !req.state.pageable_weights_only &&
                                   dp_sp.cold_cpu_executable(p);
            if (auto wit = layer_work_meta.find(p); wit != layer_work_meta.end()) {
              lc.top_k = std::max(wit->second.moe_top_k, 1);
              lc.hidden = wit->second.moe_hidden;
              lc.flops_per_route = wit->second.moe_flops_per_route;
            }
            // A layer step's work gives no FLOPs: the search's top_k (a drafter's own routed layer: its MoE node's).
            if (lc.flops_per_route <= 0.0) lc.top_k = layer_top_k(p);
            lc.object_ids.reserve(vec.size());
            lc.object_bytes.reserve(vec.size());
            lc.object_prob.reserve(vec.size());
            lc.object_expert_count.reserve(vec.size());
            for (int id : vec) {
              if (wp.keep[size_t(id)] == Keep::resident) continue;
              const ResourceObject& o = m.objects[size_t(id)];
              lc.object_ids.push_back(id);
              lc.object_bytes.push_back(o.bytes);
              lc.object_prob.push_back(expert_obj_share(o));
              lc.object_expert_count.push_back(std::max<int>(int(o.expert_count), 1));
            }
            if (!lc.object_ids.empty()) {
              KnapsackGroup group = build_moe_knapsack_group(lc, dec_rows, dp_sp);
              if (group_reads < 1.0) {
                for (KnapsackChoice& choice : group.choices) choice.gain_ms *= group_reads;
                for (double& gain : group.full_gain_curve) gain *= group_reads;
              }
              dp_groups.push_back(std::move(group));
            }
          }

          // Solve unified 1D Multiple-Choice Knapsack DP (< 0.4 ms) + exact residual sub-bucket polish!
          const SteadyKnapsackResult dp_result = solve_steady_knapsack_dp(dp_groups, avail_pool_bytes);
          if (dp_result.ok && kv_vram_freed > 0)
            cand.shadow_vram_gain_ms = dp_result.shadow_price_ms_per_byte(kv_vram_freed) * double(kv_vram_freed);
          for (size_t gi = 0; gi < dp_groups.size(); ++gi) {
            const auto& grp = dp_groups[gi];
            const int m_pick = dp_result.chosen_prefix[gi];
            for (int j = 0; j < m_pick && size_t(j) < grp.object_ids.size(); ++j) {
              const int id = grp.object_ids[size_t(j)];
              const uint64_t b = std::max<uint64_t>(grp.object_bytes[size_t(j)], 1);
              double dg = 0.0;
              if (grp.is_moe && size_t(j + 1) < grp.full_gain_curve.size()) {
                dg = std::max(0.0, grp.full_gain_curve[size_t(j + 1)] - grp.full_gain_curve[size_t(j)]);
              } else if (!grp.is_moe && grp.choices.size() >= 2) {
                dg = grp.choices[1].gain_ms;
              }
              promoted.push_back({id, dg / double(b)});
            }
          }
        }

        if (req.state.decode_experts >= 0) {
          std::vector<uint8_t> housed(N, 0);
          for (const auto& pi : promoted) housed[size_t(pi.obj_id)] = 1;
          for (const auto& [p, ids] : layer_expert_groups) {
            int left = req.state.decode_experts;
            for (int id : ids) {
              left -= std::max<int>(int(m.objects[size_t(id)].expert_count), 1);
              if (left < 0) housed[size_t(id)] = 0;
            }
          }
          std::erase_if(promoted, [&](const PromotedItem& pi) { return !housed[size_t(pi.obj_id)]; });
        }
        // The gain curves price a fixed set of residents, and may give one layer all of its experts and another none.
        // Where the rounds replace them, a layer's hits follow from how many it holds: the layers share the room the
        // curves gave them, each the same part of its experts, hottest first.  A layer whose share leaves it fewer
        // slots than the experts a token routes to (its options' bounds, as the backend seeds them) has no cache: it
        // keeps what the curves gave it, and the others share the rest.
        {
          struct Share {
            int layer = -1;
            const RuntimeStateSnapshot::ExpertCacheLayer* cache = nullptr;
            std::vector<int> ids;  // hottest first
            size_t n = 0;
            int64_t kept = 0;    // residents without a host copy: no slot's
            uint64_t bytes = 0;  // an expert's
          };
          std::vector<Share> shares;
          std::vector<uint8_t> housed(N, 0);
          for (const auto& pi : promoted) housed[size_t(pi.obj_id)] = 1;
          for (const auto& [p, ids] : layer_expert_groups) {
            if (!takes_expert_cache(p, ids)) continue;
            Share s;
            s.layer = p;
            s.cache = cache_layer(p);
            s.bytes = m.objects[size_t(ids.front())].bytes;
            for (int id : ids) {
              if (wp.keep[size_t(id)] == Keep::resident) ++s.kept;
              else s.ids.push_back(id);
            }
            shares.push_back(std::move(s));
          }
          const auto slots = [](const Share& s) {
            const int64_t residents = s.kept + int64_t(s.n);
            return std::min<int64_t>(std::max<int64_t>(0, int64_t(s.n) - residents * s.cache->fixed_percent / 100),
                                     s.cache->most_slots);
          };
          for (size_t layers = 0; layers != shares.size();) {
            layers = shares.size();
            uint64_t room = 0, all = 0;
            for (const Share& s : shares)
              for (int id : s.ids) {
                all += s.bytes;
                if (housed[size_t(id)]) room += s.bytes;
              }
            if (room == 0 || room >= all) {
              shares.clear();
              break;
            }
            uint64_t left = room;
            for (Share& s : shares) {
              s.n = size_t(double(room) / double(all) * double(s.ids.size()));
              left -= std::min(left, uint64_t(s.n) * s.bytes);
            }
            for (Share& s : shares) {
              if (s.n >= s.ids.size() || left < s.bytes) continue;
              ++s.n;
              left -= s.bytes;
            }
            std::erase_if(shares, [&](const Share& s) { return slots(s) < int64_t(layer_top_k(s.layer)); });
          }
          if (!shares.empty()) {
            double least = std::numeric_limits<double>::infinity();
            for (const Share& s : shares)
              for (int id : s.ids) housed[size_t(id)] = 2;  // (the shares')
            for (const auto& pi : promoted)
              if (housed[size_t(pi.obj_id)] == 2) least = std::min(least, pi.marginal_density);
            std::erase_if(promoted, [&](const PromotedItem& pi) { return housed[size_t(pi.obj_id)] == 2; });
            for (const Share& s : shares) {
              cached_layers.emplace(s.layer, layer_top_k(s.layer));
              // (Room taken back comes off every layer's coldest experts alike: a share's densities fall from the
              // least of those it took over by up to kShareDensityFall of it, its coldest expert lowest.)
              constexpr double kShareDensityFall = 0.5;
              for (size_t i = 0; i < s.n; ++i)
                promoted.push_back({s.ids[i], least * (1.0 - kShareDensityFall * double(i) / double(s.ids.size()))});
            }
          }
        }

        WalkPlan trial = wp;
        for (const auto& pi : promoted) trial.keep[size_t(pi.obj_id)] = Keep::resident;
        WalkResult placed;
        if (!check_fit(trial, &placed)) {
          // The DP budgets logical bytes. Drop the least valuable suffix paying for the actual page/arena deficit.
          // Equal densities keep the order they were promoted in (a layer's experts hottest first, in the DP's prefix
          // order or the search's hull segment), so a tie drops the coldest expert, not the highest manifest id.
          std::stable_sort(promoted.begin(), promoted.end(), [](const PromotedItem& a, const PromotedItem& b) {
            return a.marginal_density > b.marginal_density;
          });
          while (placed.valid && !promoted.empty()) {
            const auto held = placed.held_peak_bytes ? placed.held_peak_bytes : placed.arena_peak_bytes;
            if (held <= home_b.device_bytes) break;
            uint64_t deficit = held - home_b.device_bytes;
            while (deficit && !promoted.empty()) {
              const size_t id = size_t(promoted.back().obj_id);
              promoted.pop_back();
              trial.keep[id] = wp.keep[id];
              deficit -= std::min(deficit, m.objects[id].bytes);
            }
            if (check_fit(trial, &placed)) break;
          }
        }
        if (placed.valid && !promoted.empty()) {
          wp = std::move(trial);
          for (const auto& pi : promoted) locs[size_t(pi.obj_id)] = ObjectLocation::resident;
          for (const auto& pi : promoted) resident_density.push_back({pi.obj_id, pi.marginal_density});
        }

        bool all_weights_resident = true;
        for (const ResourceObject& o : m.objects) {
          if (is_weight_kind(o.kind) && o.bytes > 0 && wp.keep[size_t(o.id)] != Keep::resident) {
            all_weights_resident = false;
            break;
          }
        }
        if (use_indexed && all_weights_resident && !cand.any_draft_demoted) {
          for (const auto& [v, ids] : indexed_global_kv_by_visit) {
            (void)try_promote_batch(ids);
          }
        }
      }
    }

    wp.compute_target.assign(N, FLYX_RES_COMPUTE_GPU);
    wp.host_pageable.assign(N, 0);
    wp.host_tier.assign(N, int8_t(FLYX_RES_HOST_NONE));
    for (const ResourceObject& o : m.objects) {
      const size_t id = size_t(o.id);
      const ObjectLocation loc = locs[id];
      wp.compute_target[id] = uint8_t(loc == ObjectLocation::host_compute ? FLYX_RES_COMPUTE_CPU
                                      : loc == ObjectLocation::host_read  ? FLYX_RES_COMPUTE_GPU_HOST_READ
                                                                          : FLYX_RES_COMPUTE_GPU);
      if (wp.keep[id] == Keep::host_read || wp.keep[id] == Keep::streamed) {
        const bool pageable = req.state.pageable_weights_only && is_weight_kind(o.kind);
        wp.host_pageable[id] = pageable;
        wp.host_tier[id] = pageable ? FLYX_RES_HOST_PAGEABLE : FLYX_RES_HOST_PINNED;
      }
    }

    // M4-4 Unified First-Principles Decode Host Split (HostTierAllocator::solve_decode):
    // Both cold expert_group objects and indexed Keep::host_read kv_exact objects compete on the same physical
    // pinned_benefit_ms / logical_bytes scale:
    //   - Indexed kv_exact reads only sparse selected tokens (~256 KiB-1 MiB/layer) while holding up to 1 GiB/plane;
    //     when amortized VMM/pinning lifecycle cost exceeds per-round pageable-staging overhead, or whenever pinned
    //     RAM is scarce, indexed kv_exact moves to HostTier::pageable (SparseKvTier::pageable_staged) FIRST, keeping
    //     100% of cold MoE experts in direct-PCIe Pinned RAM.
    const interfaces::KvIndexerSpec idx_spec = req.work.kv_indexer.value_or(interfaces::KvIndexerSpec{});
    const HardwareSpeeds def_sp_host = HardwareSpeeds::conservative_defaults();
    const double r_stage_host =
        (req.speeds && req.speeds->stage_bytes_per_ms > 0.0)
            ? req.speeds->stage_bytes_per_ms
            : ((req.speeds && req.speeds->decode_copy_bytes_per_ms > 0.0) ? req.speeds->decode_copy_bytes_per_ms
                                                                          : def_sp_host.stage_bytes_per_ms);
    const uint64_t gran_host = std::max<uint64_t>(wopt.held_granule_bytes, 2ull << 20);
    double vmm_cycle_ms_per_g = 0.0;
    if (req.speeds && req.speeds->vmm && req.speeds->vmm->valid()) {
      vmm_cycle_ms_per_g = req.speeds->vmm->map_ms_per_granule + req.speeds->vmm->unmap_ms_per_granule +
                           req.speeds->vmm->access_ms_per_granule;
    } else if (wopt.vmm && wopt.vmm->valid()) {
      vmm_cycle_ms_per_g =
          wopt.vmm->map_ms_per_granule + wopt.vmm->unmap_ms_per_granule + wopt.vmm->access_ms_per_granule;
    }
    const int64_t kv_cap_tokens = std::max<int64_t>(req.work.max_ctx, active_ctx);
    const int64_t sel_tokens_one = idx_spec.expected_selected_tokens(active_ctx);
    const double kv_pin_rounds = double(amort.kv_pin_rounds);

    // First-principles profitability filter: if pinning a full max_ctx indexed kv_exact plane has net-negative
    // wall-clock value over req.amortization.kv_pin_rounds due to OS/WDDM VMM granule churn (e.g. 512K-1M on WDDM),
    // place it directly in HostTier::pageable (SparseKvTier::pageable_staged) before pinned-budget competition.
    if (use_indexed && vmm_cycle_ms_per_g > 0.0) {
      std::unordered_set<int> pageable_kv_visits;
      for (const ResourceObject& o : m.objects) {
        const size_t id = size_t(o.id);
        if (o.kind != ObjectKind::kv_exact || o.owner.kind != OwnerKind::visit || o.bytes == 0) continue;
        if (wp.keep[id] != Keep::host_read || indexed_visits.count(o.owner.index) == 0) continue;
        const double plane_b_per_tok = double(o.bytes) / double(std::max<int64_t>(kv_cap_tokens, 1));
        const double sel_bytes = double(sel_tokens_one) * plane_b_per_tok * double(dec_rows);
        const double raw_benefit_ms = sel_bytes / r_stage_host + kKvHostGatherCallbackMs;
        const uint64_t kv_active_bytes = index.committed_bytes(id, gran_host);
        const double granules = double(HostTierAllocator::round_up_granule(kv_active_bytes, gran_host) / gran_host);
        const double pin_amort_ms = (granules * vmm_cycle_ms_per_g) / kv_pin_rounds;
        if (raw_benefit_ms <= pin_amort_ms) {
          pageable_kv_visits.insert(o.owner.index);
        }
      }
      if (!pageable_kv_visits.empty()) {
        for (const ResourceObject& o : m.objects) {
          const size_t id = size_t(o.id);
          if (o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::visit &&
              wp.keep[id] == Keep::host_read && pageable_kv_visits.count(o.owner.index) != 0) {
            wp.host_tier[id] = int8_t(FLYX_RES_HOST_PAGEABLE);
            wp.host_pageable[id] = 1;
          }
        }
      }
    }

    // The dense weights the residency left off the device.
    if (dense_offload)
      for (const ResourceObject& o : m.objects)
        if (is_dense_class(o.kind) && o.bytes > 0 && wp.keep[size_t(o.id)] == Keep::host_read) ++cand.overflow_dense;
    const bool stream_all = dense_offload && req.state.decode_streamed_weights && req.state.decode_stream_all;
    if (stream_all) {
      // Every dense layer leaves the device for the ring (pinned host copies; the tier solve below spills what the
      // pinned budget does not hold): the residency's room goes to the other weights where it fits them.
      for (const ResourceObject& o : m.objects) {
        const size_t id = size_t(o.id);
        if (o.kind != ObjectKind::dense_weights || o.bytes == 0 || wp.keep[id] != Keep::resident) continue;
        if (req.state.session_resident_keys.count(object_key_of(o)) != 0) continue;
        wp.keep[id] = Keep::host_read;
        locs[id] = ObjectLocation::host_read;
        wp.compute_target[id] = FLYX_RES_COMPUTE_GPU_HOST_READ;
        wp.host_pageable[id] = 0;
        wp.host_tier[id] = int8_t(FLYX_RES_HOST_PINNED);
        ++cand.overflow_dense;
      }
      resident_density.erase(std::remove_if(resident_density.begin(), resident_density.end(),
                                            [&](const auto& e) { return wp.keep[size_t(e.first)] != Keep::resident; }),
                             resident_density.end());
    }
    const auto dense_overflow = [&](const ResourceObject& o) {
      return dense_offload && is_dense_class(o.kind) && o.bytes > 0 && wp.keep[size_t(o.id)] == Keep::host_read &&
             req.state.session_resident_keys.count(object_key_of(o)) == 0;
    };

    // A cached layer's residents are its slots only with the pinned host copies they keep, and its cold experts must stay
    // where the GPU reads them in place (the backend seeds a layer on those alone, paged/expert_cache.cpp).  Once the
    // host tiers are fixed, the cached layers take that pinned room first, the ones needing the least first, as far as
    // the pinned budget holds it beside what the tier solve cannot spill to pageable memory (every layer where nothing
    // caps pinned memory: a budget of 0): their residents keep their copies (keep_host_for_streaming, as the flip below
    // gives every resident where the budgets hold it), and the tier solve leaves their cold experts pinned.  A layer
    // left out has no slots and is planned without the cache.  Before (the load's plan), the pack decides which
    // residents keep a copy, and every one counts.
    const bool slot_copies_known = req.state.host_tiers_fixed;
    std::vector<int> slot_copies;
    std::unordered_set<int> pinned_cold_layers;  // the layers whose cold experts the tier solve keeps pinned
    const auto keeps_slot_copy = [&](int id) {
      return !slot_copies_known || (wp.ownership[size_t(id)] == OwnershipPolicy::keep_host_for_streaming &&
                                    wp.host_tier[size_t(id)] == int8_t(FLYX_RES_HOST_PINNED));
    };
    const auto drop_slot_copies = [&](const auto& which) {
      std::erase_if(slot_copies, [&](int id) {
        if (!which(id)) return false;
        wp.ownership[size_t(id)] = OwnershipPolicy::single_copy;
        wp.moves_off_device_in_other_phase[size_t(id)] = 0;
        if (wp.keep[size_t(id)] == Keep::resident) wp.host_tier[size_t(id)] = int8_t(FLYX_RES_HOST_NONE);
        return true;
      });
    };
    if (slot_copies_known && !cached_layers.empty() && !req.state.single_copy_experts) {
      const WalkResult base = walk(index, wp, wopt);
      uint64_t spillable = 0;  // the cold experts' pinned copies, which the tier solve may move to pageable memory
      for (const ResourceObject& o : m.objects)
        if (o.kind == ObjectKind::expert_group && wp.keep[size_t(o.id)] == Keep::host_read &&
            wp.host_tier[size_t(o.id)] == int8_t(FLYX_RES_HOST_PINNED))
          spillable += HostTierAllocator::round_up_granule(o.bytes, gran_host);
      struct Need {
        int layer;
        uint64_t copies, cold;
        std::vector<int> ids;  // the residents that take a copy
      };
      std::vector<Need> needs;
      for (const auto& cached : cached_layers) {
        const int layer = cached.first;
        const auto git = layer_expert_groups.find(layer);
        if (git == layer_expert_groups.end()) continue;
        Need need{layer, 0, 0, {}};
        bool cold_in_place = true;
        for (int id : git->second) {
          const size_t i = size_t(id);
          const uint64_t bytes = HostTierAllocator::round_up_granule(m.objects[i].bytes, gran_host);
          if (wp.keep[i] != Keep::resident) {
            cold_in_place &= wp.keep[i] == Keep::host_read && wp.host_tier[i] == int8_t(FLYX_RES_HOST_PINNED) &&
                             wp.compute_target[i] != FLYX_RES_COMPUTE_CPU;
            need.cold += bytes;
            continue;
          }
          const uint64_t key = object_key_of(m.objects[i]);
          if (req.state.session_resident_keys.count(key) != 0 || req.state.pageable_weight(key) || keeps_slot_copy(id))
            continue;
          need.copies += bytes;
          need.ids.push_back(id);
        }
        if (cold_in_place) needs.push_back(std::move(need));
      }
      std::sort(needs.begin(), needs.end(), [](const Need& a, const Need& b) {
        return a.copies + a.cold != b.copies + b.cold ? a.copies + a.cold < b.copies + b.cold : a.layer < b.layer;
      });
      uint64_t pinned = base.host_peak_bytes > spillable ? base.host_peak_bytes - spillable : 0;
      uint64_t ram = base.host_peak_bytes + base.pageable_bytes;
      if (wp.moves_off_device_in_other_phase.size() != N) wp.moves_off_device_in_other_phase.assign(N, 0);
      for (const Need& need : needs) {
        if (!base.valid || !home_b.pinned_cap().holds(pinned + need.copies + need.cold) ||
            (home_b.ram_bytes != 0 && ram + need.copies > home_b.ram_bytes))
          break;
        pinned += need.copies + need.cold;
        ram += need.copies;
        pinned_cold_layers.insert(need.layer);
        for (int id : need.ids) {
          wp.ownership[size_t(id)] = OwnershipPolicy::keep_host_for_streaming;
          wp.moves_off_device_in_other_phase[size_t(id)] = 1;
          wp.host_pageable[size_t(id)] = 0;
          wp.host_tier[size_t(id)] = int8_t(FLYX_RES_HOST_PINNED);
          slot_copies.push_back(id);
        }
      }
    }

    if (home_b.pinned_cap().capped()) {
      WalkResult pin_check = walk(index, wp, wopt);
      if (pin_check.valid && !home_b.pinned_cap().holds(pin_check.host_peak_bytes)) {
        DecodeTierRequest dreq;
        dreq.num_objects = m.objects.size();
        dreq.pinned_budget = home_b.pinned_cap();
        dreq.granule_bytes = gran_host;
        dreq.packed_boundary_granules_per_obj = 1;

        // Precompute expected read_in_place bytes per expert_group from manifest steps (falls back to share * bytes).
        std::vector<double> obj_expected_read(m.objects.size(), 0.0);
        for (const auto& st : m.steps) {
          for (const auto& u : st.uses) {
            if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
            const ResourceObject& obj = m.objects[size_t(u.object)];
            if (obj.kind != ObjectKind::expert_group || obj.owner.kind != OwnerKind::layer) continue;
            double b = double(u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
            if (any_heat_signal && layer_total_experts[obj.owner.index] > 0) {
              const double unif = double(std::max<uint32_t>(obj.expert_count, 1)) /
                                  double(layer_total_experts[obj.owner.index]);
              if (unif > 0.0) b = std::min(double(u.bytes), b * (expert_obj_share(obj) / unif));
            }
            obj_expected_read[size_t(u.object)] += b;
          }
        }

        uint64_t candidate_host_logical = 0;
        uint64_t largest_dense_candidate = 0;
        std::unordered_map<int, uint64_t> layer_total_expert_bytes;
        for (const ResourceObject& o : m.objects) {
          if (o.kind == ObjectKind::expert_group && o.bytes > 0) {
            layer_total_expert_bytes[o.owner.index] += o.bytes;
          }
          const size_t id = size_t(o.id);
          if (o.bytes == 0 || wp.keep[id] != Keep::host_read || wp.host_pageable[id] != 0) continue;

          if (o.kind == ObjectKind::expert_group) {
            if (pinned_cold_layers.count(o.owner.index) != 0) continue;  // a cached layer's: it stays pinned
            candidate_host_logical += o.bytes;
            const int visits = std::max(1, phys_visit_count[o.owner.index]);
            const double share = expert_obj_share(o);
            const double exp_read =
                obj_expected_read[id] > 0.0 ? obj_expected_read[id] : (double(visits) * share * double(o.bytes));
            HostTierCandidate c;
            c.id = o.id;
            c.logical_bytes = o.bytes;
            c.aligned_granule_bytes = HostTierAllocator::round_up_granule(o.bytes, dreq.granule_bytes);
            c.access_bytes_per_pass = uint64_t(std::llround(exp_read));
            c.pinned_benefit_ms = exp_read / r_stage_host + double(visits) * share * double(dec_rows) * kExpertPageableLaunchMs;
            c.arena_group = o.owner.index;
            c.tie_key = o.expert_first;
            dreq.candidates.push_back(c);
          } else if (use_indexed && o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::visit &&
                     indexed_visits.count(o.owner.index) != 0) {
            const uint64_t kv_active_bytes = index.committed_bytes(id, dreq.granule_bytes);
            candidate_host_logical += kv_active_bytes;
            const double plane_b_per_tok = double(o.bytes) / double(std::max<int64_t>(kv_cap_tokens, 1));
            const double sel_bytes = double(sel_tokens_one) * plane_b_per_tok * double(dec_rows);
            const double raw_benefit_ms = sel_bytes / r_stage_host + kKvHostGatherCallbackMs;
            const double granules = double(HostTierAllocator::round_up_granule(kv_active_bytes, gran_host) / gran_host);
            const double pin_amort_ms =
                (vmm_cycle_ms_per_g > 0.0) ? ((granules * vmm_cycle_ms_per_g) / kv_pin_rounds) : 0.0;
            HostTierCandidate c;
            c.id = o.id;
            c.logical_bytes = kv_active_bytes;
            c.aligned_granule_bytes = HostTierAllocator::round_up_granule(kv_active_bytes, dreq.granule_bytes);
            c.access_bytes_per_pass = uint64_t(std::llround(sel_bytes));
            c.pinned_benefit_ms = std::max(1e-9, raw_benefit_ms - pin_amort_ms);
            c.arena_group = -1;  // contiguous KV plane (outside per-layer packed expert arenas)
            c.tie_key = o.owner.index;
            dreq.candidates.push_back(c);
          } else if (dense_overflow(o) && req.state.decode_streamed_weights) {
            // A dense-class weight spilled to pageable memory is streamed (no kernel reads pageable memory in place),
            // its every visit's bytes staged through the pinned ring: what its pinned copy saves a round.
            candidate_host_logical += o.bytes;
            const double visits = double(std::max(dense_visits[id], 1));
            HostTierCandidate c;
            c.id = o.id;
            c.logical_bytes = o.bytes;
            c.aligned_granule_bytes = HostTierAllocator::round_up_granule(o.bytes, dreq.granule_bytes);
            c.access_bytes_per_pass = uint64_t(std::llround(visits * double(o.bytes)));
            c.pinned_benefit_ms = std::max(1e-9, visits * double(o.bytes) / r_stage_host);
            largest_dense_candidate = std::max(largest_dense_candidate, o.bytes);
            c.arena_group = -1;  // a dedicated host allocation per object
            c.tie_key = o.id;
            dreq.candidates.push_back(c);
          }
        }
        for (const auto& [pl, total_b] : layer_total_expert_bytes) {
          dreq.arena_group_max_bytes.push_back({pl, total_b});
        }
        if (largest_dense_candidate > 0) {
          // A spilled dense weight is staged through the pinned ring, pull_ahead + 1 slots of the largest one: room
          // the pinned copies leave it (the walk sizes the ring exactly; the pinned fix-up below takes any rest).  A
          // budget the ring fills leaves the copies no room.
          const uint64_t ring = largest_dense_candidate * uint64_t(std::max(wp.pull_ahead, 1) + 1);
          dreq.pinned_budget = dreq.pinned_budget.less(ring);
        }
        dreq.non_candidate_pinned_bytes =
            pin_check.host_peak_bytes > candidate_host_logical
                ? (pin_check.host_peak_bytes - candidate_host_logical)
                : 0;

        const DecodeTierResult dres = HostTierAllocator::solve_decode(dreq);
        std::unordered_set<int> spilled_kv_visits;
        for (const auto& c : dreq.candidates) {
          if (dres.is_pageable[size_t(c.id)]) {
            wp.host_tier[size_t(c.id)] = int8_t(FLYX_RES_HOST_PAGEABLE);
            wp.host_pageable[size_t(c.id)] = 1;
            const ResourceObject& obj = m.objects[size_t(c.id)];
            if (obj.kind == ObjectKind::kv_exact && obj.owner.kind == OwnerKind::visit) {
              spilled_kv_visits.insert(obj.owner.index);
            }
          }
        }
        // Keep K and V planes of the same visit on the same host tier for SparseKvFetcher symmetry.
        if (!spilled_kv_visits.empty()) {
          for (const ResourceObject& o : m.objects) {
            const size_t id = size_t(o.id);
            if (o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::visit &&
                wp.keep[id] == Keep::host_read && spilled_kv_visits.count(o.owner.index) != 0) {
              wp.host_tier[id] = int8_t(FLYX_RES_HOST_PAGEABLE);
              wp.host_pageable[id] = 1;
            }
          }
        }
      }
    }

    // The overflow dense-class weights' paths (core/plan/dense_offload.h), at this layout's rows: read in place, streamed
    // through a device arena a step ahead (forced for a pageable host copy), or the layer's MLP on the CPU.  A streaming
    // arena takes device room: the residency gives up its least valuable weights (a dense one is streamed in turn, an
    // expert group read in place) until the exact walk fits again.
    std::unordered_map<int, DenseOffloadObject> dense_cpu_objects;  // the overflow objects whose MLP the CPU runs
    // The decode dense ring (backends/cuda/runtime/paged/decode_dense_ring.cpp) holds a streamed dense layer, or the
    // rest of a layer whose MLP the CPU runs, in one of two device slots (decode_ring_bytes): the decode plan's stream
    // arena, a span of the phase pool beside its slots (the plan allocator places it), in place of the walk's arena
    // share of the held peak (decode_ring_held_bytes).
    const auto ring_carried_bytes = [&](const WalkPlan& p, const ResourceObject& o) -> uint64_t {
      return decode_ring_carried_bytes(o, p, req.dense_cpu_fits);
    };
    const auto ring_device_need = [&](const WalkPlan& p, const WalkResult& r) -> uint64_t {
      return decode_ring_held_bytes(m, p, r, req.dense_cpu_fits, wopt.held_granule_bytes);
    };
    const double round_graph_loss_ms = [&]() -> double {
      if (!req.speeds || req.speeds->is_cpu_backend) return 0.0;
      // startup_measure_event_overhead measures the GPU event-timer floor (~0.002 ms), while ungraphed host-to-GPU
      // kernel submission costs at least ~0.004 ms per kernel launch.
      const double launch_ms = std::max(req.speeds->gpu_launch_overhead_ms, 0.004);
      // Each step's launch_count counts primary GEMMs (~7/layer); actual CUDA round graphs execute ~2x as many
      // kernels per step (norms, RoPE, KV write, SDPA split/combine, Q8 quant, SwiGLU) plus drafter/verify kernels
      // on speculative rounds.
      int64_t est_launches = 0;
      for (size_t st = 0; st < m.steps.size(); ++st)
        est_launches += 2ll * std::max(data.step_work[st].launch_count, 1);
      if (dec_rows > 1) est_launches += int64_t(dec_rows) * 12ll;
      return double(est_launches) * launch_ms;
    }();
    if (dense_offload && !unlimited_vram && req.speeds) {
      std::vector<int> ids;
      DenseChoiceRequest dc;
      dc.rows = dec_rows;
      dc.decode_sessions = std::max(1, req.state.decode_sessions);
      dc.streaming_allowed = req.state.decode_streamed_weights;
      dc.graph_loss_ms = round_graph_loss_ms;
      dc.allow_auto_cpu = req.work.allow_host_compute;
      dc.force_cpu = req.work.force_host_compute;
      dc.force_streamed = stream_all;
      const HardwareSpeeds& sp = *req.speeds;
      const DenseRates rates = DenseRates::of(sp);
      for (const ResourceObject& o : m.objects) {
        if (!dense_overflow(o)) continue;
        ids.push_back(o.id);
        dc.objects.push_back(dense_object_of(o));
      }
      if (!ids.empty()) {
        // The round's serial time without the objects' own terms: every step's priced GPU work, less theirs.  What
        // lies between one object and the next (resident weights' steps, what the first's steps run besides its
        // weights) runs beside the ring's copies.
        std::unordered_map<int, size_t> index_of;
        for (size_t i = 0; i < ids.size(); ++i) index_of.emplace(ids[i], i);
        double base = 0.0, since = 0.0;
        size_t run = ids.size();
        for (size_t st = 0; st < m.steps.size(); ++st) {
          size_t at = ids.size();
          for (const auto& u : m.steps[st].uses) {
            const auto it = index_of.find(u.object);
            if (it != index_of.end()) {
              at = it->second;
              break;
            }
          }
          if (at < ids.size() && at != run) {
            DenseOffloadObject& d = dc.objects[at];
            d.serial_before_ms += std::max(0.0, since);
            since = -price_dense_paths(d, dec_rows, sp, rates).gpu_ms / double(d.visits);
            run = at;
          }
          const double ms = sp.price_step_compute_ms(data.step_work[st], dec_rows);
          base += ms;
          since += ms;
        }
        for (const DenseOffloadObject& d : dc.objects) base -= price_dense_paths(d, dec_rows, sp, rates).gpu_ms;
        dc.base_serial_ms = std::max(0.0, base);
        // The ring's two slots, of the largest object or of the largest rest of an object the CPU may run the MLP of:
        // their room is what the least valuable residents of that many bytes save a round.
        std::vector<std::pair<int, double>> by_value = resident_density;
        std::stable_sort(by_value.begin(), by_value.end(),
                         [](const auto& a, const auto& b) { return a.second < b.second; });
        const auto room_cost_ms = [&](uint64_t need) {
          double cost = 0.0;
          for (const auto& [rid, dens] : by_value) {
            if (need == 0) break;
            const uint64_t b = std::min<uint64_t>(need, m.objects[size_t(rid)].bytes);
            cost += std::max(0.0, dens) * double(b);
            need -= b;
          }
          return cost;
        };
        uint64_t largest = 0, largest_rest = 0;
        for (const DenseOffloadObject& d : dc.objects) {
          largest = std::max(largest, d.bytes);
          if (dense_cpu_allowed(d, sp, dc.allow_auto_cpu, dc.force_cpu))
            largest_rest = std::max(largest_rest, d.bytes - d.cpu.mlp_bytes);
        }
        dc.arena_cost_ms = room_cost_ms(2 * largest);
        dc.rest_ring_cost_ms = room_cost_ms(2 * largest_rest);
        cand.dense = choose_dense_paths(dc, sp);
        if (!std::isfinite(cand.dense.round_ms)) {
          cand.plan.error = "UnifiedPlanner::solve_decode_layout: dense weights spill to pageable memory, which only a "
                            "streamed decode can read, and the backend runs no streamed decode rounds";
          return cand;
        }
        bool spilled_dense = false;
        for (size_t i = 0; i < ids.size(); ++i) {
          const size_t id = size_t(ids[i]);
          switch (cand.dense.path[i]) {
            case DensePath::host_read: break;
            case DensePath::streamed:
              wp.keep[id] = Keep::streamed;
              locs[id] = ObjectLocation::streamed;
              wp.compute_target[id] = FLYX_RES_COMPUTE_GPU;
              spilled_dense = spilled_dense || wp.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE);
              break;
            case DensePath::cpu:
              locs[id] = ObjectLocation::host_compute;
              wp.compute_target[id] = FLYX_RES_COMPUTE_CPU;
              dense_cpu_objects[ids[i]] = dc.objects[i];
              break;
          }
        }
        // The exact walk, with the decode dense ring in place of its arena share, fits the device.
        const auto ring_fit = [&](WalkResult* out) {
          *out = walk(index, wp, wopt);
          return out->valid && (home_b.device_bytes == 0 || ring_device_need(wp, *out) <= home_b.device_bytes);
        };
        if (cand.dense.any_streamed || cand.dense.any_cpu) {
          // The ring's room: give up residents, least valuable first, until the ring fits: a drafter's part too, which
          // the rounds of a layout that seldom drafts read in place for less than a layer's MLP costs on the CPU.  A
          // dense layer given up runs its MLP on the CPU where the choice runs MLPs there and its own may run (its rest
          // rides the ring they need already), else it streams.
          std::vector<std::pair<int, double>> order = resident_density;
          std::stable_sort(order.begin(), order.end(),
                           [](const auto& a, const auto& b) { return a.second < b.second; });
          size_t next = 0;
          WalkResult fit;
          while (!ring_fit(&fit)) {
            if (!fit.valid || next >= order.size()) {
              cand.plan.error = std::string("UnifiedPlanner::solve_decode_layout: the decode dense ring does not fit "
                                            "the device budget") + (fit.error ? std::string(": ") + fit.error : "");
              return cand;
            }
            const size_t rid = size_t(order[next++].first);
            if (wp.keep[rid] != Keep::resident) continue;
            const ResourceObject& ro = m.objects[rid];
            if (req.state.session_resident_keys.count(object_key_of(ro)) != 0) continue;
            // Pinned while the pinned budget had room for every overflow copy, else pageable beside the spilled ones.
            const bool pg = spilled_dense && is_dense_class(ro.kind);
            wp.host_pageable[rid] = pg ? 1 : 0;
            wp.host_tier[rid] = int8_t(pg ? FLYX_RES_HOST_PAGEABLE : FLYX_RES_HOST_PINNED);
            const DenseOffloadObject d = dense_object_of(ro);
            if (is_dense_class(ro.kind) && !pg && cand.dense.any_cpu &&
                dense_cpu_allowed(d, sp, dc.allow_auto_cpu, dc.force_cpu)) {
              wp.keep[rid] = Keep::host_read;
              locs[rid] = ObjectLocation::host_compute;
              wp.compute_target[rid] = FLYX_RES_COMPUTE_CPU;
              dense_cpu_objects[ro.id] = d;
            } else if (is_dense_class(ro.kind)) {
              wp.keep[rid] = Keep::streamed;
              locs[rid] = ObjectLocation::streamed;
              wp.compute_target[rid] = FLYX_RES_COMPUTE_GPU;
            } else {
              wp.keep[rid] = Keep::host_read;
              locs[rid] = ObjectLocation::host_read;
              wp.compute_target[rid] = FLYX_RES_COMPUTE_GPU_HOST_READ;
            }
          }
        }
        if (req.state.decode_streamed_weights && home_b.pinned_cap().capped()) {
          // The pinned fix-up: the stage ring and any resident the arena displaced may pass the pinned budget.  The
          // overflow dense copies still pinned move to pageable memory (and so stream), the last layers first, until
          // the walk's pinned peak fits.
          for (;;) {
            const WalkResult hw = walk(index, wp, wopt);
            if (!hw.valid || home_b.pinned_cap().holds(hw.host_peak_bytes)) break;
            int pick = -1;
            int pick_cpu = -1;
            for (const ResourceObject& o : m.objects) {
              const size_t id = size_t(o.id);
              if (!is_dense_class(o.kind) || o.bytes == 0 || wp.keep[id] == Keep::resident) continue;
              if (wp.host_tier[id] != int8_t(FLYX_RES_HOST_PINNED)) continue;
              if (req.state.session_resident_keys.count(object_key_of(o)) != 0) continue;
              if (wp.compute_target[id] == FLYX_RES_COMPUTE_CPU) {
                pick_cpu = o.id;
              } else {
                pick = o.id;  // the last non-CPU pinned dense object in manifest order
              }
            }
            if (pick < 0 && pick_cpu >= 0) {
              pick = pick_cpu;
              dense_cpu_objects.erase(pick);
            }
            if (pick < 0) {
              // No dense copy is left pinned, yet a weight the ring cannot stream (the head, the embed) is still read
              // in place from pinned memory: it goes resident instead, the largest first, and resident dense layers,
              // least valuable first, stream from pageable memory for its device room.  The bind never meets a
              // read-in-place weight it would have to pin past the budget.
              int keep_on_device = -1;
              for (const ResourceObject& o : m.objects) {
                const size_t id = size_t(o.id);
                if (o.kind != ObjectKind::head_weights && o.kind != ObjectKind::embed_weights &&
                    o.kind != ObjectKind::drafter_weights)
                  continue;
                if (o.bytes == 0 || wp.keep[id] != Keep::host_read || wp.host_tier[id] != int8_t(FLYX_RES_HOST_PINNED))
                  continue;
                if (keep_on_device < 0 || o.bytes > m.objects[size_t(keep_on_device)].bytes) keep_on_device = o.id;
              }
              if (keep_on_device < 0) {
                cand.plan.error = "UnifiedPlanner::solve_decode_layout: streamed dense weights' pinned stage ring does "
                                  "not fit the pinned budget";
                return cand;
              }
              const size_t kid = size_t(keep_on_device);
              wp.keep[kid] = Keep::resident;
              locs[kid] = ObjectLocation::resident;
              wp.compute_target[kid] = FLYX_RES_COMPUTE_GPU;
              wp.host_pageable[kid] = 1;
              wp.host_tier[kid] = int8_t(FLYX_RES_HOST_PAGEABLE);
              std::vector<std::pair<int, double>> by_density = resident_density;
              std::stable_sort(by_density.begin(), by_density.end(),
                               [](const auto& a, const auto& b) { return a.second < b.second; });
              size_t next_dense = 0;
              WalkResult room;
              while (!ring_fit(&room)) {
                while (next_dense < by_density.size()) {
                  const size_t rid = size_t(by_density[next_dense].first);
                  if (wp.keep[rid] == Keep::resident && m.objects[rid].kind == ObjectKind::dense_weights &&
                      req.state.session_resident_keys.count(object_key_of(m.objects[rid])) == 0)
                    break;
                  ++next_dense;
                }
                if (!room.valid || next_dense >= by_density.size()) {
                  cand.plan.error = "UnifiedPlanner::solve_decode_layout: neither the pinned budget nor the device "
                                    "holds the weights the decode ring cannot stream (the head, the embed)";
                  return cand;
                }
                const size_t rid = size_t(by_density[next_dense++].first);
                wp.keep[rid] = Keep::streamed;
                locs[rid] = ObjectLocation::streamed;
                wp.compute_target[rid] = FLYX_RES_COMPUTE_GPU;
                wp.host_pageable[rid] = 1;
                wp.host_tier[rid] = int8_t(FLYX_RES_HOST_PAGEABLE);
              }
              cand.dense.any_streamed = true;
              continue;
            }
            const size_t id = size_t(pick);
            wp.keep[id] = Keep::streamed;
            locs[id] = ObjectLocation::streamed;
            wp.compute_target[id] = FLYX_RES_COMPUTE_GPU;
            wp.host_pageable[id] = 1;
            wp.host_tier[id] = int8_t(FLYX_RES_HOST_PAGEABLE);
            cand.dense.any_streamed = true;
          }
        }
      }
    }

    // The passes after the residency (the decode host split, the dense ring and its pinned fix-up) may take a cached
    // layer's residents, or leave one of its cold experts where the GPU does not read it in place, or the slots' copies
    // may not fit the pinned budget after all: the backend seeds no cache on such a layer (paged/expert_cache.cpp), and
    // its misses are priced as any layer's.  Its residents keep no copy for the cache's sake.
    if (!slot_copies.empty()) {
      const WalkResult w = walk(index, wp, wopt);
      if (!w.valid || !home_b.pinned_cap().holds(w.host_peak_bytes)) drop_slot_copies([](int) { return true; });
    }
    std::erase_if(cached_layers, [&](const std::pair<const int, int>& cached) {
      const auto& [layer, top_k] = cached;
      const RuntimeStateSnapshot::ExpertCacheLayer* cache = cache_layer(layer);
      const auto git = layer_expert_groups.find(layer);
      if (!cache || git == layer_expert_groups.end()) return true;
      int64_t residents = 0, candidates = 0;  // (a session's own residents keep no host copy: no slot's)
      for (int id : git->second) {
        if (wp.keep[size_t(id)] != Keep::resident) {
          if (wp.keep[size_t(id)] != Keep::host_read || wp.host_tier[size_t(id)] != int8_t(FLYX_RES_HOST_PINNED) ||
              wp.compute_target[size_t(id)] == FLYX_RES_COMPUTE_CPU)
            return true;
          continue;
        }
        ++residents;
        if (req.state.session_resident_keys.count(object_key_of(m.objects[size_t(id)])) == 0 && keeps_slot_copy(id))
          ++candidates;
      }
      const int64_t slots = std::min<int64_t>(
          std::max<int64_t>(0, candidates - residents * cache->fixed_percent / 100), cache->most_slots);
      return residents >= int64_t(git->second.size()) || slots < int64_t(top_k);
    });
    drop_slot_copies([&](int id) {
      return wp.keep[size_t(id)] != Keep::resident || cached_layers.count(m.objects[size_t(id)].owner.index) == 0;
    });
    for (const auto& cached : cached_layers) cand.plan.expert_cache_layers.push_back(cached.first);
    std::sort(cand.plan.expert_cache_layers.begin(), cand.plan.expert_cache_layers.end());

    // Only the final pinned groups are eligible. A tier spill can remove every CPU job in a layer.
    const auto cpu_candidate = [&](size_t id) {
      return wp.keep[id] == Keep::host_read && wp.host_tier[id] == FLYX_RES_HOST_PINNED;
    };
    // Explicit requests keep the fixed take. Auto publishes coefficients only for bit-exact whole experts.
    // The number of distinct cold experts is not known until each router finishes.
    std::unordered_map<int, flyx_cold_split> split_costs;
    std::unordered_map<int, double> split_extra_ms;
    std::unordered_map<int, bool> layer_use_cpu_cold;
    if (req.work.force_host_compute) {
      for (const ResourceObject& o : m.objects) {
        if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer &&
            cpu_candidate(size_t(o.id)) && req.speeds && req.speeds->cold_cpu_executable(o.owner.index)) {
          layer_use_cpu_cold[o.owner.index] = true;
        }
      }
    } else if (req.work.allow_host_compute && req.speeds && req.speeds->cpu_cold_bit_exact_with_gpu &&
               req.speeds->cpu_cold_bytes_per_ms > 0.0) {
      std::unordered_map<int, double> layer_gpu_r1_ms;
      std::unordered_map<int, double> layer_cpu_r1_ms;
      std::unordered_map<int, double> layer_gpu_rn_ms;
      std::unordered_map<int, double> layer_cpu_rn_ms;
      const double hbm_rate = std::max(req.speeds->gpu_hbm_bytes_per_ms, 1.0);
      const double gemm_r1 = std::max(req.speeds->effective_flops_per_ms(1), 1.0);
      const double gemm_rn = std::max(req.speeds->effective_flops_per_ms(dec_rows), 1.0);
      for (size_t s = 0; s < m.steps.size(); ++s) {
        int exp_layer = -1;
        for (const auto& u : m.steps[s].uses) {
          if (u.object < 0 || size_t(u.object) >= wp.keep.size()) continue;
          const ResourceObject& o = m.objects[size_t(u.object)];
          if (o.kind == ObjectKind::expert_group && cpu_candidate(size_t(u.object))) {
            exp_layer = o.owner.index;
            break;
          }
        }
        if (exp_layer < 0 || !req.speeds->cold_cpu_auto_eligible(exp_layer)) continue;
        if (cached_layers.count(exp_layer) != 0) continue;  // its rounds bring the experts they miss to the device
        const auto w1 = dec_rows == 1 ? data.step_work[s] : work_at(s, 1);
        const double top_k = double(std::max(w1.moe_top_k, 1));
        double cold_b_1 = 0.0, hot_b_1 = 0.0;
        double cold_b_n = 0.0, hot_b_n = 0.0;
        double exp_cold_1 = 0.0, exp_cold_n = 0.0;
        double cold_share_sum = 0.0, hot_share_sum = 0.0;
        for (const auto& u : m.steps[s].uses) {
          if (u.object < 0 || size_t(u.object) >= wp.keep.size()) continue;
          const ResourceObject& o = m.objects[size_t(u.object)];
          if (o.kind != ObjectKind::expert_group) continue;
          const double full_b = double(u.bytes > 0 ? u.bytes : o.bytes);
          const int ec = std::max<int>(int(o.expert_count), 1);
          const int tot_e = (o.owner.kind == OwnerKind::layer) ? layer_total_experts[o.owner.index] : 0;
          const double sh = (tot_e > 0) ? (any_heat_signal ? expert_obj_share(o) : (double(ec) / double(tot_e))) : 0.0;
          const double p_row = std::clamp((top_k * sh) / double(ec), 0.0, 1.0);
          const double q1 = p_row;
          const double qn = (dec_rows > 1) ? (1.0 - std::pow(1.0 - p_row, double(dec_rows))) : q1;
          if (cpu_candidate(size_t(u.object))) {
            cold_b_1 += full_b * q1;
            cold_b_n += full_b * qn;
            exp_cold_1 += double(ec) * q1;
            exp_cold_n += double(ec) * qn;
            cold_share_sum += sh;
          } else if (wp.keep[size_t(u.object)] == Keep::resident || pageable_host_read(wp, size_t(u.object))) {
            // Staged rows join the GPU work in the router. Their host transfer is charged separately below.
            hot_b_1 += full_b * q1;
            hot_b_n += full_b * qn;
            hot_share_sum += sh;
          }
        }
        if (!(cold_b_1 > 0.0 && exp_cold_1 > 0.0)) continue;
        const double tot_share = std::max(cold_share_sum + hot_share_sum, 1e-9);
        const double cold_frac = std::clamp(cold_share_sum / tot_share, 0.0, 1.0);
        const double hot_frac = 1.0 - cold_frac;
        const double cold_routes_1 = cold_frac * top_k;
        const double hot_routes_1 = hot_frac * top_k;
        const double cold_flops_1 = cold_routes_1 * w1.moe_flops_per_route;
        const double hot_flops_1 = hot_routes_1 * w1.moe_flops_per_route;
        const double hot_gpu_1 = std::max(hot_b_1 / hbm_rate, hot_flops_1 / gemm_r1);
        const uint64_t handoff_1 =
            (w1.moe_hidden > 0) ? uint64_t(std::llround(2.0 * std::min(1.0, cold_routes_1) * double(w1.moe_hidden) * 2.0))
                                : 4096ull;
        const ColdMoeCost c1 = req.speeds->price_cold_moe_ms(
            1, hot_gpu_1, cold_b_1, cold_flops_1, exp_cold_1, handoff_1, /*allow_cpu_compute=*/false);
        const double best_gpu_1 = std::min(c1.gpu_mapped_ms, c1.gpu_gather_ms);
        auto [it, inserted] = split_costs.try_emplace(exp_layer);
        if (inserted)
          it->second = req.speeds->cold_split_costs(cold_b_1 / exp_cold_1, w1.moe_flops_per_route, w1.moe_hidden);
        const auto& policy = it->second;
        const double best_cpu_1 = HardwareSpeeds::expected_split_ms(policy, 1, int(top_k), exp_cold_1, cold_routes_1, hot_gpu_1);
        if (dec_rows == 1) split_extra_ms[int(s)] = std::max(0.0, best_cpu_1 - hot_gpu_1);
        layer_gpu_r1_ms[exp_layer] += best_gpu_1;
        layer_cpu_r1_ms[exp_layer] += best_cpu_1;

        if (dec_rows > 1) {
          const double cold_routes_n = double(dec_rows) * cold_frac * top_k;
          const double hot_routes_n = double(dec_rows) * hot_frac * top_k;
          const double cold_flops_n = cold_routes_n * w1.moe_flops_per_route;
          const double hot_flops_n = hot_routes_n * w1.moe_flops_per_route;
          const double hot_gpu_n = std::max(hot_b_n / hbm_rate, hot_flops_n / gemm_rn);
          const uint64_t handoff_n =
              (w1.moe_hidden > 0)
                  ? uint64_t(std::llround(2.0 * std::min(double(dec_rows), cold_routes_n) * double(w1.moe_hidden) * 2.0))
                  : uint64_t(dec_rows) * 4096ull;
          const ColdMoeCost cn = req.speeds->price_cold_moe_ms(
              dec_rows, hot_gpu_n, cold_b_n, cold_flops_n, exp_cold_n, handoff_n,
              /*allow_cpu_compute=*/false);
          layer_gpu_rn_ms[exp_layer] += std::min(cn.gpu_mapped_ms, cn.gpu_gather_ms);
          const double mixed = HardwareSpeeds::expected_split_ms(policy, dec_rows, int(top_k), exp_cold_n, cold_routes_n, hot_gpu_n);
          layer_cpu_rn_ms[exp_layer] += mixed;
          split_extra_ms[int(s)] = std::max(0.0, mixed - hot_gpu_n);
        }
      }
      for (const auto& [p, gpu1] : layer_gpu_r1_ms) {
        bool wins = (layer_cpu_r1_ms[p] < gpu1);
        if (wins && dec_rows > 1 && layer_gpu_rn_ms.count(p)) {
          wins = (layer_cpu_rn_ms[p] <= layer_gpu_rn_ms[p] * 1.02);
        }
        layer_use_cpu_cold[p] = wins;
        if (wins) {
          if (size_t(p) >= wp.cold_splits.size()) wp.cold_splits.resize(size_t(p) + 1);
          wp.cold_splits[size_t(p)] = split_costs.at(p);
        }
      }
    }

    for (const ResourceObject& o : m.objects) {
      const size_t id = size_t(o.id);
      if (o.kind != ObjectKind::expert_group || !cpu_candidate(id)) continue;
      const auto it = layer_use_cpu_cold.find(o.owner.index);
      if (it != layer_use_cpu_cold.end() && it->second) {
        locs[id] = ObjectLocation::host_compute;
        wp.compute_target[id] = FLYX_RES_COMPUTE_CPU;
      }
    }

    // When host RAM and pinned budgets comfortably hold all model weights alongside decode's non-weight host state
    // (32K-256K contexts), keep host copies for decode-resident movable weights (`keep_host_for_streaming`) instead of
    // tearing down 10+ GiB of host backing in phase=1 only to D2H-evict them back on the next prefill. Under tight
    // host RAM/pinned budgets (384K-1M), stay `single_copy` so resident weights release host backing for host KV.
    WalkResult wr;
    bool have_wr = false;
    if (req.state.host_tiers_fixed) {
      WalkPlan wp_keep = wp;
      wp_keep.moves_off_device_in_other_phase.assign(N, 0);
      bool any_flipped = false;
      for (const ResourceObject& o : m.objects) {
        const size_t id = size_t(o.id);
        if (!is_weight_kind(o.kind) || wp_keep.keep[id] != Keep::resident) continue;
        // A directly packed single-copy weight (expert_group or single-copy dense/head/drafter seeded pageable) has no
        // host mirror to retain. Keep the same ownership on promotion after prefill so Step C frees any temporary spill.
        if (req.state.single_copy_experts &&
            (o.kind == ObjectKind::expert_group || req.state.pageable_weight(object_key_of(o)))) {
          continue;
        }
        if (req.state.session_resident_keys.count(object_key_of(o)) != 0) continue;
        const bool is_pg = req.state.pageable_weight(object_key_of(o));
        wp_keep.ownership[id] = OwnershipPolicy::keep_host_for_streaming;
        wp_keep.moves_off_device_in_other_phase[id] = 1;
        wp_keep.host_pageable[id] = is_pg ? 1 : 0;
        wp_keep.host_tier[id] = is_pg ? int8_t(FLYX_RES_HOST_PAGEABLE) : int8_t(FLYX_RES_HOST_PINNED);
        any_flipped = true;
      }
      if (any_flipped) {
        WalkResult wr_keep = walk(index, wp_keep, wopt);
        const uint64_t keep_ram = wr_keep.host_peak_bytes + wr_keep.pageable_bytes;
        const bool pinned_ok = home_b.pinned_cap().holds(wr_keep.host_peak_bytes);
        const bool ram_ok = (home_b.ram_bytes == 0) || (keep_ram <= home_b.ram_bytes);
        if (wr_keep.valid && pinned_ok && ram_ok) {
          wp = std::move(wp_keep);
          wr = std::move(wr_keep);
          have_wr = true;
        }
      }
    }
    if (!have_wr) wr = walk(index, wp, wopt);
    if (!wr.valid) {
      cand.plan.error = wr.error ? wr.error : "UnifiedPlanner::solve_decode_layout: decode walk invalid";
      return cand;
    }
    // The device stage its rounds copy the pageable expert groups above through (core/plan/pageable_stage.h), for
    // the widest round a lowered plan may run: beside the pool the walk sized, admitted with it (solve_staged).
    if (!cpu_backend) {
      cand.plan.pageable_stage_rounds = pageable_stage_rounds_of(m, wp);
      wr.pageable_stage_bytes = decode_pageable_stage_bytes(m, wp, cand.plan.pageable_stage_rounds);
    }

    cand.plan.ok = true;
    cand.plan.is_decode_layout = true;
    cand.plan.kv_indexed = use_indexed;
    cand.plan.phase = 1;
    cand.plan.shape = {dec_rows, ManifestOrder::pass_by_pass, 0, dec_rows};
    cand.plan.manifest = m_ptr;
    cand.plan.manifest_req = dec_req;
    cand.plan.walk_arena_mask = wopt.stream_arena_kind_mask;
    cand.plan.walk_include_lent = wopt.include_lent_in_arena;
    cand.plan.walk_granule_bytes = wopt.held_granule_bytes;
    cand.plan.held_peak_bytes = wr.held_peak_bytes > 0 ? wr.held_peak_bytes : wr.arena_peak_bytes;
    if (dense_offload) {
      cand.plan.decode_ring_bytes = decode_ring_bytes(m, wp, req.dense_cpu_fits);
      if (cand.plan.decode_ring_bytes > 0) {
        cand.plan.held_peak_bytes = ring_device_need(wp, wr);
        // The walk's own held peak says the same, so every walk_device_need (the engine's context check, the stage
        // solves, the plan allocator) admits what the device will hold.
        wr.held_peak_bytes = cand.plan.held_peak_bytes;
        if (!unlimited_vram && cand.plan.held_peak_bytes > home_b.device_bytes) {
          cand.plan.ok = false;
          cand.plan.error = "UnifiedPlanner::solve_decode_layout: the decode dense ring (2 x the largest dense layer "
                            "or rest it carries) does not fit the device budget beside the layout";
          return cand;
        }
      }
    }

    // Price steady decode round latency accurately (separating GPU HBM, PCIe pinned/pageable gather, and CPU
    // host_compute with exact cold FLOP deduction, activation handoff bytes, and measured KV index scan floor).
    if (req.speeds && req.speeds->valid()) {
      double step_sum = 0.0;
      // Each step's serial time (its share of step_sum), which the decode dense ring's copies run beside.
      std::vector<double> step_serial_ms(m.steps.size(), 0.0);
      const DenseRates dense_rates = DenseRates::of(*req.speeds);
      // Whether a step reads weights in place over the link (dense layers, the head): no ring copy advances beside it.
      std::vector<uint8_t> step_holds_link(m.steps.size(), 0);
      for (size_t s = 0; s < m.steps.size(); ++s) {
        const double step_before = step_sum;
        StepWorkEstimate w = data.step_work[s];
        std::vector<int> step_cpu_dense;
        uint64_t cpu_cold_bytes = 0;
        uint64_t pcie_weight_bytes = 0;
        uint64_t dense_host_read_bytes = 0;  // dense layers and the head read in place: the round GEMV's own rate
        uint64_t pcie_kv_pinned_bytes = 0;
        uint64_t pcie_kv_pageable_bytes = 0;
        bool step_has_pageable_kv = false;
        double cpu_cold_share = 0.0;
        double total_moe_share = 0.0;
        // A drafter that drafts a step at a time (an MTP) runs a step a draft: draft_steps in a round that drafts, in
        // draft_share of the rounds, as the placement counts its reads.  The drafters' round step prices its first
        // step beside the other drafters' passes; each further step reads its parts again, and the target's head where
        // it picks its drafts through it (ResourceObject::draft_step_bytes), from where the layout keeps them.
        const double further_steps =
            m.steps[s].kind == interfaces::StepKind::drafter_round && req.work.speculation
                ? std::max(0.0, req.work.draft_share * double(req.work.draft_steps) - 1.0)
                : 0.0;
        // ... and the K/V it attends over that the backend keeps in the sequence, from device memory
        // (ResourceStep::draft_step_kv_bytes).
        w.kv_read_bytes += further_steps * double(m.steps[s].draft_step_kv_bytes);
        for (const auto& u : m.steps[s].uses) {
          if (u.object < 0 || size_t(u.object) >= wp.keep.size()) continue;
          const ResourceObject& obj = m.objects[size_t(u.object)];
          const ObjectKind kind = obj.kind;
          const uint64_t further = further_steps > 0.0 && obj.draft_step_bytes > 0
                                       ? uint64_t(std::llround(further_steps * double(obj.draft_step_bytes)))
                                       : 0;
          w.weight_read_bytes += double(further);
          double obj_sh = 0.0;
          if (kind == ObjectKind::expert_group && obj.owner.kind == OwnerKind::layer &&
              layer_total_experts[obj.owner.index] > 0) {
            obj_sh = any_heat_signal
                         ? expert_obj_share(obj)
                         : (double(std::max<uint32_t>(obj.expert_count, 1)) / double(layer_total_experts[obj.owner.index]));
            total_moe_share += obj_sh;
          }
          if (wp.keep[size_t(u.object)] != Keep::host_read) continue;
          if (locs[size_t(u.object)] == ObjectLocation::host_compute && dense_cpu_objects.count(u.object) != 0) {
            step_cpu_dense.push_back(u.object);  // priced whole below (dense_offload.h T_cpu), never as cold experts
            continue;
          }
          // Native indexers already describe each plane's traffic for the whole decode bucket.
          // Pricing just the first position would undercharge host reads until the next solve.
          uint64_t b = (u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes) + further;
          if (kind == ObjectKind::expert_group && obj.owner.kind == OwnerKind::layer && any_heat_signal &&
              layer_total_experts[obj.owner.index] > 0) {
            const double unif = double(std::max<uint32_t>(obj.expert_count, 1)) /
                                double(layer_total_experts[obj.owner.index]);
            if (unif > 0.0) {
              b = std::min<uint64_t>(u.bytes, uint64_t(std::llround(double(b) * (obj_sh / unif))));
            }
          } else if (use_indexed && kind == ObjectKind::kv_exact && obj.owner.kind == OwnerKind::visit &&
                     indexed_visits.count(obj.owner.index) != 0 && req.work.kv_indexer.has_value() &&
                     kv_cap_tokens > 0) {
            const double plane_b_per_tok = double(obj.bytes) / double(kv_cap_tokens);
            b = std::min<uint64_t>(
                obj.bytes, uint64_t(std::llround(double(sel_tokens_one) * plane_b_per_tok * double(dec_rows))));
          }
          if (locs[size_t(u.object)] == ObjectLocation::host_compute) {
            cpu_cold_bytes += b;
            cpu_cold_share += obj_sh;
          } else if (kind == ObjectKind::kv_exact || kind == ObjectKind::kv_draft) {
            if (wp.host_tier[size_t(u.object)] == int8_t(FLYX_RES_HOST_PAGEABLE)) {
              pcie_kv_pageable_bytes += b;
              step_has_pageable_kv = true;
            } else {
              pcie_kv_pinned_bytes += b;
            }
          } else if (kind == ObjectKind::expert_group && pageable_host_read(wp, size_t(u.object))) {
            // CUDA copies a whole slab once per hit group, then reads it from HBM. Approximate independent
            // routes before the router runs. Do not also charge mapped reads or remove this GPU work below.
            const double hit = group_touch_probability(obj_sh, std::max(w.moe_top_k, 1), dec_rows);
            const double copy_ms = req.speeds->pcie_transfer_ms(obj.bytes, /*host_to_device=*/true, /*pinned=*/false);
            step_sum += hit * (copy_ms + kExpertPageableLaunchMs);
          } else if (req.speeds->dense_host_read_bytes_per_ms > 0.0 &&
                     (kind == ObjectKind::dense_weights || kind == ObjectKind::head_weights)) {
            dense_host_read_bytes += b;
          } else {
            pcie_weight_bytes += b;
          }
        }
        for (int id : step_cpu_dense) {
          // One visit of T_cpu(R): the MLP on the CPU, the rest from the ring; its bytes and FLOPs leave the GPU's.
          const DenseOffloadObject& d = dense_cpu_objects.at(id);
          step_sum += price_dense_paths(d, dec_rows, *req.speeds, dense_rates).cpu_ms / double(std::max(d.visits, 1));
          w.weight_read_bytes = std::max(0.0, w.weight_read_bytes - double(d.bytes));
          w.compute_flops = std::max(w.attn_flops, w.compute_flops - double(dec_rows) * d.flops_per_row);
        }
        w.weight_read_bytes =
            std::max(0.0, w.weight_read_bytes - double(cpu_cold_bytes + pcie_weight_bytes + dense_host_read_bytes));
        w.kv_read_bytes = std::max(0.0, w.kv_read_bytes - double(pcie_kv_pinned_bytes + pcie_kv_pageable_bytes));
        if (cpu_cold_bytes > 0) {
          // The adaptive quote already includes GPU reads of untaken candidates and the overlapping CPU branch.
          if (auto it = split_extra_ms.find(int(s)); it != split_extra_ms.end()) step_sum += it->second;
          else w.cold_weight_bytes += double(cpu_cold_bytes);
          const double cold_frac = (total_moe_share > 0.0) ? std::clamp(cpu_cold_share / total_moe_share, 0.0, 1.0) : 0.0;
          const double cold_routes = double(dec_rows) * double(std::max(w.moe_top_k, 1)) * cold_frac;
          const double cold_flops = cold_routes * w.moe_flops_per_route;
          w.cold_flops += cold_flops;
          w.compute_flops = std::max(w.attn_flops, w.compute_flops - cold_flops);
          w.row_handoff_bytes +=
              (w.moe_hidden > 0) ? (2.0 * std::min(double(dec_rows), cold_routes) * double(w.moe_hidden) * 2.0) : 4096.0;
        }
        step_sum += req.speeds->price_step_compute_ms(w, dec_rows);
        if (pcie_weight_bytes > 0) {
          const double exp_cold =
              (w.moe_expert_bytes_one > 0.0) ? (double(pcie_weight_bytes) / w.moe_expert_bytes_one) : 1.0;
          const ColdMoeCost gc = req.speeds->price_cold_moe_ms(
              dec_rows, /*hot_gpu_ms=*/0.0, double(pcie_weight_bytes), /*cold_flops=*/0.0, exp_cold,
              /*row_handoff_bytes=*/0, /*allow_cpu_compute=*/false);
          step_sum += std::min(gc.gpu_mapped_ms, gc.gpu_gather_ms);
        }
        // The same rate choose_dense_paths prices host_read with, so the solves with and without it compare alike.
        step_sum += double(dense_host_read_bytes) / dense_rates.mapped_bytes_per_ms;
        step_sum += req.speeds->price_host_read_ms(pcie_kv_pinned_bytes + pcie_kv_pageable_bytes);
        if (pcie_kv_pageable_bytes > 0) {
          step_sum += double(pcie_kv_pageable_bytes) / r_stage_host;
        }
        if (step_has_pageable_kv) {
          step_sum += kKvHostGatherCallbackMs;
        }
        step_holds_link[s] = dense_host_read_bytes > 0 || pcie_weight_bytes > 0 ? 1 : 0;
        step_serial_ms[s] = step_sum - step_before;
      }
      // A plan whose decode dense ring carries objects (streamed dense layers, the rests of those whose MLP the CPU
      // runs) runs its rounds through the step executor with no captured graph: each copy lands before the first step of
      // a run of its object's steps and shows where it outlasts what runs beside it (dense_offload.h
      // dense_ring_round_ms), and every step pays an eager launch.  CPU dense MLPs wait on the host too.  A plan with
      // neither is priced at its steps' serial sum.
      std::unordered_map<int, double> ring_copy_ms;
      for (const ResourceObject& o : m.objects) {
        const uint64_t b = ring_carried_bytes(wp, o);
        if (b == 0) continue;
        const bool pg = wp.host_tier[size_t(o.id)] == int8_t(FLYX_RES_HOST_PAGEABLE);
        ring_copy_ms[o.id] = std::max(double(b) / dense_rates.h2d_bytes_per_ms,
                                      pg ? double(b) / dense_rates.stage_bytes_per_ms : 0.0);
      }
      if (!ring_copy_ms.empty() || !dense_cpu_objects.empty()) {
        if (!ring_copy_ms.empty()) {
          std::vector<DenseRingPiece> pieces(m.steps.size());
          double serial = 0.0;
          int run = -1;
          for (size_t s = 0; s < m.steps.size(); ++s) {
            pieces[s].serial_ms = step_serial_ms[s];
            pieces[s].holds_link = step_holds_link[s] != 0;
            serial += step_serial_ms[s];
            for (const auto& u : m.steps[s].uses) {
              const auto it = ring_copy_ms.find(u.object);
              if (it == ring_copy_ms.end()) continue;
              if (u.object != run) pieces[s].copy_ms = it->second;
              run = u.object;
              break;
            }
          }
          step_sum += std::max(0.0, dense_ring_round_ms(pieces) - serial);
        }
        step_sum += round_graph_loss_ms;
      }
      // The hosted caches' fetch for the round's rows at or past the native dense prefix, by the request geometry's
      // own quote (once for the whole model; the rows [ctx - R, ctx), the old chooser's clamp(length - sink, 0, R)).
      // No manifest object carries it, so it is the same for every residency candidate of this geometry.  A round
      // is priced as one serial sum (every step's compute and in-place reads in turn, no transfer lanes), which is
      // the timeline a prefill pass places the fetch on with nothing in flight beside it: adding it per reader step
      // would give the same sum, so it is added once here.
      if (const interfaces::SessionKvGeometry* g = request_kv_geometry(req).get()) {
        const int64_t first_row = std::max<int64_t>(0, active_ctx - dec_rows);
        step_sum += hosted_fetch_ms(g->hosted_fetch_bytes(hosted_sparse_prefix(m, *g), first_row,
                                                          active_ctx - first_row, /*decode=*/true),
                                    *req.speeds);
      }
      if (use_indexed && cand.global_indexed_visits > 0) {
        // Two-stage KV index scan + block selection + refine launch/sync overhead per global attention visit (P10).
        const double per_visit_ms =
            (idx_spec.fixed_scan_overhead_ms > 0.0)
                ? idx_spec.fixed_scan_overhead_ms
                : ((req.speeds->kv_index_scan_overhead_ms > 0.0)
                       ? req.speeds->kv_index_scan_overhead_ms
                       : std::max(0.05, req.speeds->gpu_launch_overhead_ms * 4.0));
        step_sum += double(cand.global_indexed_visits) * per_visit_ms;
      }
      cand.plan.exec_ms = step_sum;
      cand.plan.total_cost_ms = step_sum;
    }
    cand.plan.walk_plan = std::move(wp);
    cand.plan.walk_result = std::move(wr);
    cand.plan.object_locations = std::move(locs);
    return cand;
  };

  // A candidate whose pageable expert stage takes its pool past the device budget is solved again with the stage
  // taken off the budget its residency packs against, so the experts that make room are the ones the residency
  // values least.  Holding fewer experts can leave more of them pageable and so widen the stage: the reserve only
  // grows (the most any solve asked), each solve packs less, and a candidate whose pool fits but not with its stage
  // after the last is refused rather than admitted past the budget.  A pool past the budget on its own is the solve's
  // as before (the stage does not decide it); nothing changes for a plan with no pageable group or no device limit.
  // `lent`: device bytes past the budget the candidate's residency may take (solve_staged).
  auto solve_staged_on = [&](uint64_t lent, bool use_indexed, bool native_kv_host,
                             bool dense_offload) -> SteadyCandidate {
    constexpr int kStageSolves = 4;
    PrefillBudgets given = home_given;
    if (given.device_bytes) given.device_bytes += lent;
    const uint64_t budget = given.device_bytes;
    const auto stage_of = [](const SteadyCandidate& c) { return c.plan.walk_result.pageable_stage_bytes; };
    const auto pool_of = [&](const SteadyCandidate& c) { return walk_device_need(c.plan.walk_result) - stage_of(c); };
    const auto over = [&](const SteadyCandidate& c) {
      return c.plan.ok && stage_of(c) > 0 && walk_device_need(c.plan.walk_result) > budget;
    };
    home_b = given;
    SteadyCandidate c = solve_candidate(use_indexed, native_kv_host, dense_offload);
    home_b = home_given;
    if (unlimited_vram) return c;
    uint64_t reserve = 0;
    for (int i = 1; i < kStageSolves && over(c); ++i) {
      reserve = std::max(reserve, stage_of(c));
      if (reserve >= budget) break;
      home_b = given;
      home_b.device_bytes = budget - reserve;
      SteadyCandidate again = solve_candidate(use_indexed, native_kv_host, dense_offload);
      home_b = home_given;
      if (!again.plan.ok) break;  // keep the last solve that placed the layout
      c = std::move(again);
    }
    if (over(c) && pool_of(c) <= budget) {
      c.plan.ok = false;
      c.plan.error = "UnifiedPlanner::solve_decode_layout: the decode layout's pool (" + std::to_string(pool_of(c)) +
                     " B) and the stage its rounds copy pageable expert groups through (" +
                     std::to_string(stage_of(c)) + " B, rounds of " +
                     std::to_string(c.plan.pageable_stage_rounds.round_rows) + " rows) pass the device budget (" +
                     std::to_string(budget) + " B)";
    }
    return c;
  };

  // The sessions' room for round graphs is the decode budget's only while the layout's rounds capture graphs: a layout
  // whose rounds capture none of a kind is solved again with that room past the budget (what graphs took of it aside)
  // and kept where its rounds still capture none of what it was lent.
  auto solve_staged = [&](bool use_indexed, bool native_kv_host = false, bool dense_offload = false) -> SteadyCandidate {
    SteadyCandidate c = solve_staged_on(0, use_indexed, native_kv_host, dense_offload);
    if (unlimited_vram || !c.plan.ok) return c;
    const uint32_t bits = round_graph_bits(c.plan);
    const uint64_t lent = req.state.graph_room.lent(bits);
    if (lent == 0) return c;
    SteadyCandidate wider = solve_staged_on(lent, use_indexed, native_kv_host, dense_offload);
    if (!wider.plan.ok || (round_graph_bits(wider.plan) & ~bits) != 0) return c;
    // What its weights took of the room, which the allocator, the backend and the engine's session room count alone.
    const uint64_t need = walk_device_need(wider.plan.walk_result);
    wider.plan.lent_graph_bytes = need > home_given.device_bytes ? std::min(lent, need - home_given.device_bytes) : 0;
    return wider;
  };

  // The overflow dense weights' paths (core/plan/dense_offload.h) are a second solve of the same candidate, kept only
  // where it wins: the legacy solve (every overflow dense weight read in place from pinned memory) stays the layout
  // unless the dense solve fits where it does not (its pinned copies past the pinned budget) or prices a lower round.
  // A layout with nothing dense off the device, or a backend without streamed decode rounds and no CPU dense path, is
  // never solved twice: its plan is the legacy one, bit for bit.
  const bool dense_offload_possible =
      !unlimited_vram && req.speeds && (req.state.decode_streamed_weights || !req.dense_cpu_fits.empty());
  const auto host_fits = [&](const UnifiedPlan& p) {
    if (!p.ok) return false;
    if (!home_given.pinned_cap().holds(p.walk_result.host_peak_bytes)) return false;
    const uint64_t ram = p.walk_result.host_peak_bytes + p.walk_result.private_pageable_bytes;
    return home_given.ram_bytes == 0 || ram <= home_given.ram_bytes;
  };
  auto solve_dense = [&](bool use_indexed, bool native_kv_host = false) -> SteadyCandidate {
    SteadyCandidate legacy = solve_staged(use_indexed, native_kv_host, /*dense_offload=*/false);
    if (!dense_offload_possible) return legacy;
    const bool legacy_ok = legacy.plan.ok && host_fits(legacy.plan);
    bool overflow = !legacy.plan.ok;
    if (legacy.plan.ok) {
      const ResourceManifest& lm = *legacy.plan.manifest;
      for (const ResourceObject& o : lm.objects)
        if (o.kind == ObjectKind::dense_weights && o.bytes > 0 &&
            legacy.plan.walk_plan.keep[size_t(o.id)] == Keep::host_read)
          overflow = true;
    }
    if (!overflow && !req.state.decode_stream_all) return legacy;
    SteadyCandidate dense = solve_staged(use_indexed, native_kv_host, /*dense_offload=*/true);
    if (!dense.plan.ok || !host_fits(dense.plan)) return legacy;
    if (req.state.decode_stream_all && req.state.decode_streamed_weights) return dense;
    if (req.work.force_host_compute && dense.dense.any_cpu) return dense;
    if (!legacy_ok) return dense;
    return dense.plan.exec_ms < legacy.plan.exec_ms ? std::move(dense) : std::move(legacy);
  };

  SteadyCandidate winner;
  // The exact layout won, and would with every weight on the device whatever the experts' heat and wherever in its
  // context bucket the round is: nothing else was in reach, or what was holds every weight too and loses on what a
  // round reads at every position.
  bool settles = false;
  if (force_indexed) {
    winner = solve_dense(/*use_indexed=*/true);
    if (!winner.plan.ok) winner = solve_dense(/*use_indexed=*/false);
  } else {
    SteadyCandidate exact = solve_dense(/*use_indexed=*/false, /*native_kv_host=*/false);
    auto indexed_fits_host = [&](const UnifiedPlan& p) {
      if (!p.ok) return false;
      if (!home_b.pinned_cap().holds(p.walk_result.host_peak_bytes)) return false;
      const uint64_t ram = p.walk_result.host_peak_bytes + p.walk_result.private_pageable_bytes;
      if (home_b.ram_bytes > 0 && ram > home_b.ram_bytes) return false;
      return true;
    };
    // Dual Shadow Price lambda(V) trigger (zero magic thresholds, fully indexer-agnostic via KvIndexerSpec):
    // Evaluate Indexed whenever Exact failed/spilled KV, Indexed is already active, or the VRAM freed by switching
    // global KV to compressed draft (or pinned zero-copy for native QSA indexers) valued at DP dual shadow price
    // lambda(V) plus HBM KV scan time exceeds the KV indexer's fixed scan floor.
    const uint64_t kv_vram_freed =
        (exact.global_kv_bytes > exact.global_draft_bytes) ? (exact.global_kv_bytes - exact.global_draft_bytes) : 0ull;
    const double shadow_vram_gain_ms = kv_vram_freed > 0 ? exact.shadow_vram_gain_ms : 0.0;
    const HardwareSpeeds def_sp = HardwareSpeeds::conservative_defaults();
    const double hbm_rate =
        (req.speeds && req.speeds->gpu_hbm_bytes_per_ms > 0.0) ? req.speeds->gpu_hbm_bytes_per_ms
                                                               : def_sp.gpu_hbm_bytes_per_ms;
    const double exact_kv_hbm_ms = double(exact.global_kv_active_read_bytes) / hbm_rate;
    const double index_per_visit_ms =
        (top_idx_spec.fixed_scan_overhead_ms > 0.0)
            ? top_idx_spec.fixed_scan_overhead_ms
            : ((req.speeds && req.speeds->kv_index_scan_overhead_ms > 0.0)
                   ? req.speeds->kv_index_scan_overhead_ms
                   : std::max(def_sp.kv_index_scan_overhead_ms,
                              (req.speeds ? req.speeds->gpu_launch_overhead_ms : def_sp.gpu_launch_overhead_ms) * 4.0));
    const double index_scan_floor_ms = double(exact.global_indexed_visits) * index_per_visit_ms;
    // Gate 5 quality floor from KvIndexerSpec (min_quality_ctx): below min_quality_ctx, prefer Exact unless Exact
    // overflows VRAM. At >= min_quality_ctx (or when Exact spills KV), DP dual shadow price lambda(V) + HBM KV
    // read cost vs indexer scan floor drives Indexed evaluation cleanly for any KV indexing scheme!
    const int64_t min_quality_ctx = std::max<int64_t>(top_idx_spec.min_quality_ctx, 0);
    const bool eval_strata =
        can_indexed && (!exact.plan.ok || exact.any_kv_demoted || req.state.active_kv_indexed ||
                        (active_ctx >= min_quality_ctx &&
                         (shadow_vram_gain_ms + exact_kv_hbm_ms > index_scan_floor_ms)));
    const bool eval_native_host =
        !paged_kv_off && !force_exact && !eval_strata && exact.has_native_indexer &&
        (!exact.plan.ok || exact.any_kv_demoted || exact.prev_native_kv_on_host || shadow_vram_gain_ms > 0.0);
    if (!eval_strata && !eval_native_host) {
      settles = !can_indexed && (paged_kv_off || force_exact || !exact.has_native_indexer);
      winner = std::move(exact);
    } else if (eval_native_host) {
      SteadyCandidate hosted = solve_dense(/*use_indexed=*/false, /*native_kv_host=*/true);
      // A round reads the hosted K/V over the link and saves at most those bytes of device memory reads, so over a
      // link no faster than device memory the hosted K/V reads more at every position, not only at this one.
      const bool hosted_reads_more = req.speeds && req.speeds->valid() &&
                                     req.speeds->mapped_read_bytes_per_ms() <= hbm_rate && exact.plan.exec_ms > 0.0 &&
                                     hosted.plan.exec_ms >= exact.plan.exec_ms;
      settles = !can_indexed && hosted.plan.ok && holds_every_weight(hosted.plan) &&
                (!indexed_fits_host(hosted.plan) || hosted_reads_more);
      if (!exact.plan.ok && hosted.plan.ok && indexed_fits_host(hosted.plan)) {
        winner = std::move(hosted);
      } else if (!hosted.plan.ok || !indexed_fits_host(hosted.plan)) {
        winner = std::move(exact);
      } else if (exact.any_kv_demoted) {
        winner = std::move(hosted);
      } else if (req.speeds && req.speeds->valid() && exact.plan.exec_ms > 0.0 && hosted.plan.exec_ms > 0.0) {
        bool pick_hosted = (hosted.plan.exec_ms < exact.plan.exec_ms);
        if (req.work.is_decode_round && req.state.active_phase == 1 && pick_hosted != exact.prev_native_kv_on_host) {
          const uint64_t live_kv_bytes = kv_vram_freed;
          const uint64_t gran =
              (req.speeds->vmm && req.speeds->vmm->granule_bytes > 0) ? req.speeds->vmm->granule_bytes : (2ull << 20);
          TransitionBytes tr{};
          tr.h2d_pinned_bytes = live_kv_bytes;
          tr.d2h_bytes = live_kv_bytes;
          tr.vmm_granules = (live_kv_bytes > 0 && gran > 0) ? ((live_kv_bytes + gran - 1) / gran) : 0;
          const double switch_ms = req.speeds->price_transition_ms(tr);
          const double gain_per_round_ms = std::fabs(exact.plan.exec_ms - hosted.plan.exec_ms);
          if (gain_per_round_ms * double(amort.kv_switch_rounds) <= switch_ms) {
            pick_hosted = exact.prev_native_kv_on_host;
          }
        }
        winner = pick_hosted ? std::move(hosted) : std::move(exact);
      } else {
        winner = std::move(exact);
      }
    } else {
      SteadyCandidate indexed = solve_dense(/*use_indexed=*/true, /*native_kv_host=*/false);
      if (!exact.plan.ok && indexed.plan.ok) {
        winner = std::move(indexed);
      } else if (!indexed.plan.ok || (!exact.any_kv_demoted && !indexed_fits_host(indexed.plan))) {
        winner = std::move(exact);
      } else if (exact.any_kv_demoted && !indexed.any_draft_demoted) {
        // Exact spilled full KV onto host_read while Indexed keeps 2-bit kv_draft resident on GPU.
        winner = std::move(indexed);
      } else if (req.speeds && req.speeds->valid() && exact.plan.exec_ms > 0.0 && indexed.plan.exec_ms > 0.0) {
        bool pick_indexed = (indexed.plan.exec_ms < exact.plan.exec_ms);
        // Physics-derived mode-switch amortization when already running steady decode (active_phase == 1):
        // only flip Exact <-> Indexed mid-decode if per-round savings amortize migrating the LIVE active_ctx
        // KV bytes (never at load or prefill->decode boundaries where a fresh decode layout is published anyway).
        if (req.work.is_decode_round && req.state.active_phase == 1 && pick_indexed != req.state.active_kv_indexed) {
          const uint64_t live_kv_bytes = std::min(kv_vram_freed, exact.global_kv_active_read_bytes);
          const uint64_t gran =
              (req.speeds->vmm && req.speeds->vmm->granule_bytes > 0) ? req.speeds->vmm->granule_bytes : (2ull << 20);
          TransitionBytes tr{};
          tr.h2d_pinned_bytes = live_kv_bytes;
          tr.d2h_bytes = live_kv_bytes;
          tr.vmm_granules = (live_kv_bytes > 0 && gran > 0) ? ((live_kv_bytes + gran - 1) / gran) : 0;
          const double switch_ms = req.speeds->price_transition_ms(tr);
          const double gain_per_round_ms = std::fabs(exact.plan.exec_ms - indexed.plan.exec_ms);
          if (gain_per_round_ms * double(amort.kv_switch_rounds) <= switch_ms) {
            pick_indexed = req.state.active_kv_indexed;
          }
        }
        winner = pick_indexed ? std::move(indexed) : std::move(exact);
      } else {
        winner = std::move(exact);
      }
    }
  }

  auto& plan = winner.plan;
  if (!plan.ok) return std::move(plan);
  const auto& manifest = *plan.manifest;
  plan.layers = summarize_layers(manifest, plan.walk_plan, plan.object_locations, req.expert_heat);
  populate_key_sets(manifest, plan.walk_plan, &plan);
  plan.layout_hash = compute_plan_layout_hash(manifest, plan.walk_plan, plan.shape, plan.phase,
                                              req.state.active_classes_mask, plan.kv_indexed);
  if (req.expert_heat && req.speeds && req.speeds->valid())
    plan.heat_gap_ms = heat_layout_gap(plan, *req.expert_heat, *req.speeds, req.state.fixed_host_pageable_keys,
                                       active_ctx, req.estimate_step_work, 0.0)
                           .saving_per_round_ms;
  if (use_cache) {
    // A layout solved for the heat as it is: nothing kept past its heat.
    kept_ = {};
    auto cached = std::make_shared<const UnifiedPlan>(plan);
    last_decode_ = cached;
    store_decode_layout(ckey, cached);
    const auto& anchor = anchors_[0];
    if (settles && !plan.kv_indexed && !winner.native_kv_on_host && !winner.any_kv_demoted &&
        holds_every_weight(plan) && anchor.manifest == plan.manifest && anchor.canonical_sessions) {
      SettledLayout settled{anchor.tree, settled_key(ckey), ckey.device_budget, req.state.session_resident_keys,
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
      !(found->session_resident == req.state.session_resident_keys) ||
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
      auto rebind = [&](auto& objects) {
        for (auto& o : objects) {
          if (o.scope != interfaces::ObjectScope::session) continue;
          o.session_id = mr.session_id;
          o.key = interfaces::scoped_object_key(o.kind, o.owner, o.part, o.scope, mr.session_id);
        }
      };
      rebind(copy->objects);
      rebind(copy->fixed_objects);
      *canonical = true;
      return copy;
    }
  }
  auto m = std::make_shared<ResourceManifest>(req.build_manifest(mr));
  if (m->refusal.empty() && !m->objects.empty()) {
    const auto is_canonical = [&](const ResourceObject& o) {
      if (o.scope != interfaces::ObjectScope::session) return true;
      return !is_weight_kind(o.kind) && o.session_id == mr.session_id &&
             object_key_of(o) == interfaces::scoped_object_key(o.kind, o.owner, o.part, o.scope, mr.session_id);
    };
    *canonical = std::all_of(m->objects.begin(), m->objects.end(), is_canonical) &&
                 std::all_of(m->fixed_objects.begin(), m->fixed_objects.end(), is_canonical);
  }
  return m;
}

std::optional<PrefillBudgets> UnifiedPlanner::budgets_of(const PlanRequest& req, const HandPlanShape& shape) {
  if (!req.budget_for_shape) return req.state.budgets;
  if (budget_live_ != &req.budget_for_shape) return req.budget_for_shape(shape);
  for (const auto& [s, b] : budget_reads_) {
    if (s.rows == shape.rows && s.order == shape.order && s.sub_rows == shape.sub_rows && s.pass_rows == shape.pass_rows)
      return b;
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
  const auto& decode_plan = home ? *home : solved_home;
  // Read once per wide or hand-planned request: never built on the steady decode fast path above.
  const MoveInSource move_src(
      req.state, move_in_granule_bytes(req.speeds ? req.speeds->vmm : std::optional<VmmCostModel>{},
                                       held_granule_of(req.state)));
  // Every prefill entry below (hand plan, stay-at-home, the solver's shapes) is priced by it alike.
  const PrefillPricer pricer(req, rows, decode_plan, move_src, budget_callback(req));


  // Step 3: Explicit hand plan override (--resource-plan-file).
  if (req.hand_plan_override) {
    const HandPlan& hp = *req.hand_plan_override;
    const int eff_pass = (hp.shape.pass_rows > 0 && hp.shape.pass_rows < rows) ? hp.shape.pass_rows : rows;
    const ManifestOrder eff_order = hp.shape.order;
    const int eff_sub = (eff_order == ManifestOrder::layer_by_layer && hp.shape.sub_rows > 0 && hp.shape.sub_rows < eff_pass)
                            ? hp.shape.sub_rows
                            : 0;
    const ManifestRequest mr = make_manifest_request(req, eff_pass, /*is_decode=*/false, eff_order, eff_sub, eff_pass,
                                                     std::max<int64_t>(req.work.max_ctx, post_ctx));
    const auto m_ptr = std::make_shared<const ResourceManifest>(req.build_manifest(mr));
    const ResourceManifest& m = *m_ptr;
    if (m.objects.empty()) {
      out.error = m.refusal.empty() ? "UnifiedPlanner::plan: empty manifest for hand plan"
                                    : "UnifiedPlanner::plan: hand plan manifest refused: " + m.refusal;
      return out;
    }
    WalkPlan wp = floor_plan(m);
    std::string why;
    if (!build_hand_plan_walk(hp, m, &wp, &why)) {
      out.error = why;
      return out;
    }
    KeySet decode_pins;
    decode_plan.update_pinned_reads(decode_pins);
    apply_pinned_object_keys(m, decode_pins, &wp);

    // A hand plan names its shape: one without a budget is refused, never fitted against the global budgets.
    const std::optional<PrefillBudgets> b = budgets_of(req, hp.shape);
    if (!b) {
      out.error = "UnifiedPlanner::plan: the hand plan's shape (rows=" + std::to_string(hp.shape.rows) +
                  " pass_rows=" + std::to_string(hp.shape.pass_rows) + " sub_rows=" + std::to_string(hp.shape.sub_rows) +
                  (hp.shape.order == ManifestOrder::layer_by_layer ? " layer_by_layer" : " pass_by_pass") +
                  ") has no budget";
      return out;
    }

    WalkOptions wopt;
    wopt.vmm = req.state.vmm_cost;
    wopt.held_granule_bytes =
        (req.state.vmm_cost && req.state.vmm_cost->granule_bytes > 0) ? req.state.vmm_cost->granule_bytes
                                                                      : req.state.held_granule_bytes;
    wopt.stream_arena_kind_mask = req.state.active_classes_mask;
    wopt.include_workspace_in_arena = true;
    wopt.include_lent_in_arena = req.state.include_lent_in_arena;
    wopt.pack_resident_weights_in_pool = true;
    wopt.carried_prefill_bytes = b->carried_prefill_bytes;
    wopt.stage_ring_floor_bytes = req.state.stage_ring_floor_bytes;
    WalkResult wr = walk(m, wp, wopt);
    if (!wr.valid) {
      out.error = wr.error ? wr.error : "hand plan walk failed";
      return out;
    }
    if (!check_hand_plan_fit(wr, m, *b, &why)) {
      out.error = why;
      return out;
    }

    out.ok = true;
    out.phase = 0;
    out.shape = {rows, eff_order, eff_sub, eff_pass};
    out.walk_plan = wp;
    out.walk_result = wr;
    // Its manifest and request, so the first pass binds on it (no rebuild).  walk_arena_mask stays 0: wr was not walked
    // under the pass contract (pass_walk_options), so the bind walks the pass itself rather than reuse wr.
    out.manifest = m_ptr;
    out.manifest_req = mr;
    out.hand_plan = hp;
    out.manual_origin = true;  // the one manual entry: set before its quote below, so pricing and bind agree
    out.object_locations.resize(m.objects.size(), ObjectLocation::streamed);
    for (size_t i = 0; i < m.objects.size() && i < wp.keep.size(); ++i) {
      switch (wp.keep[i]) {
        case Keep::resident: out.object_locations[i] = ObjectLocation::resident; break;
        case Keep::streamed: out.object_locations[i] = ObjectLocation::streamed; break;
        case Keep::lent: out.object_locations[i] = ObjectLocation::lent; break;
        case Keep::host_read: out.object_locations[i] = ObjectLocation::host_read; break;
      }
    }
    out.layers = summarize_layers(m, wp, out.object_locations);
    populate_key_sets(m, wp, &out);
    out.held_peak_bytes = wr.held_peak_bytes > 0 ? wr.held_peak_bytes : wr.arena_peak_bytes;
    out.layout_hash = compute_plan_layout_hash(m, wp, out.shape, out.phase, req.state.active_classes_mask);
    // Its price and every pass's fit come from its quote over the passes the work runs, at the work's own rows (the
    // plan file's rows only name its shape): the rules replayed on each pass manifest as the bind replays them, each
    // pass against its own shape's budgets, the move from the bound layout and the return home once each.
    const PrefillQuote q = pricer.quote(out, m_ptr, &mr);
    if (!q.feasible) {
      UnifiedPlan refused;
      refused.error = "UnifiedPlanner::plan: the hand plan does not fit its passes: " + q.error;
      return refused;
    }
    out.exec_ms = q.pass_ms;
    out.pass_publish_granules = pass_publish_granules_of(q);
    out.move_in = q.move_in;
    out.move_in_ms = q.move_in.ms;
    out.move_to_decode_ms = q.home_ms();
    out.total_cost_ms = q.keys.total_ms;
    return out;
  }

  // Step 4: Wide batch (prefill / continuation / chunked prefill):
  //   min [ move(state.current -> P) + exec(P, work) + move(P -> decode_layout(post_ctx)) ]
  const uint64_t speeds_ver = req.speeds ? req.speeds->version : 0;
  WideCacheKey wkey;
  wkey.rows = rows;
  wkey.stage_ring_floor_bytes = req.state.stage_ring_floor_bytes;
  wkey.pos_begin = std::max<int64_t>(req.work.pos_begin, 0);
  wkey.session_id = req.work.session_id;
  wkey.kv_geometry = kv_geometries_.key_of(request_kv_geometry(req));
  wkey.kv_price = kv_geometry_price_of(request_kv_geometry(req).get());
  wkey.max_ctx = std::max<int64_t>(req.work.max_ctx, post_ctx);
  wkey.home_hash = decode_plan.layout_hash;
  wkey.speeds_version = speeds_ver;
  wkey.price_revision = req.speeds ? req.speeds->price_revision : 0;
  wkey.active_classes_mask = req.state.active_classes_mask;
  wkey.kv_format = req.work.kv_format;
  wkey.kv_draft = req.work.kv_draft;
  wkey.speculation = req.work.speculation;
  wkey.expert_group_size = req.work.expert_group_size > 0 ? req.work.expert_group_size : 8;
  wkey.constraints_hash = wide_constraints_hash(req);
  if (req.work.prefill_passes) {
    const PrefillPassInputs& in = *req.work.prefill_passes;
    PassSplitKey& ps = wkey.passes;
    ps.present = true;
    ps.begin = in.begin;
    ps.end = in.end;
    ps.align = in.align;
    ps.explicit_chunk = in.explicit_chunk;
    ps.base_chunk = in.base_chunk;
    ps.prefill_snapshot = in.prefill_snapshot;
    ps.keeps_any = in.keeps_any;
    ps.fresh = in.fresh;
    ps.cut_count = in.cut_count;  // past kMaxCuts: refused by the split, kept as it is so it keys apart
    const int held_cuts = std::clamp(in.cut_count, 0, PrefillPassInputs::kMaxCuts);
    for (int i = 0; i < held_cuts; ++i) ps.cuts[size_t(i)] = in.cuts[size_t(i)];
    ps.limits_frozen = in.limits.has_value();
    if (in.limits) {
      ps.max_rows = in.limits->max_rows;
      ps.max_snap_lag = in.limits->max_snap_lag;
    }
  }

  // A hit must come from the same bound layout: the winner and its move-in were chosen against it, so a changed
  // layout re-solves (never re-uses the old winner or the old move-in price).  Its shape must still have a budget,
  // and the plan must still serve under that budget (wide_entry_serves); so must every pass shape of its split, each
  // pass's peaks under that pass shape's live budgets (never the first pass's alone).
  if (auto it = wide_cache_.find(wkey); it != wide_cache_.end() && req.candidate_shapes.empty() &&
                                        same_weight_layout(it->second.source, req.state.active_weights) &&
                                        same_bound_pool(it->second.pool, req.state.decode_pool)) {
    const WideCacheEntry& entry = it->second;
    const uint64_t band = held_granule_of(req.state);
    const std::optional<PrefillBudgets> live_b = budgets_of(req, entry.plan.shape);
    bool available = live_b.has_value();
    bool serves = available && wide_entry_serves(entry.plan, entry.private_ram_bytes, entry.solved_budgets, *live_b, band);
    for (size_t k = 0; serves && k < entry.passes.size(); ++k) {
      const WidePassFit& f = entry.passes[k];
      const std::optional<PrefillBudgets> pass_b = budgets_of(req, f.shape);
      available = pass_b.has_value();
      serves = available &&
               peaks_serve(f.device_need_bytes, f.pinned_peak_bytes, f.private_ram_bytes, f.solved, *pass_b, band);
    }
    if (!available) {
      wide_cache_.erase(it);  // its shape, or a pass shape of it, is unavailable now: never served
    } else if (serves) {
      ++wide_cache_hits_;
      UnifiedPlan cached = entry.plan;
      cached.cache_hit = true;
      // Only the walk counts are spent-by-this-call statistics: zero both. The budget/exact flags and every probe
      // field stay as stored, describing the search that produced the cached plan (see UnifiedPlan).
      cached.prefill_solver_walks_evaluated = 0;  // no solver walk was spent by this call (see UnifiedPlan)
      cached.prefill_depth_probe_walks = 0;
      return cached;
    }
  }
  ++wide_cache_misses_;
  // Stored only where a later hit can be checked like a solve: the winner's shape and every pass shape of its quote
  // have a budget to compare against, and its passes follow from the key alone (passes_fixed_by_inputs).
  auto store_wide_cache = [&](const UnifiedPlan& p, uint64_t priv_ram, const PrefillQuote& q) {
    // A constrained search cannot supply the winner for an unconstrained request.
    if (!req.candidate_shapes.empty()) return;
    const std::optional<PrefillBudgets> solved_b = budgets_of(req, p.shape);
    if (!solved_b || q.passes.empty() || !passes_fixed_by_inputs(req.work, p.shape)) return;
    std::vector<WidePassFit> fits;
    for (const PrefillPassPrice& pp : q.passes) {
      const HandPlanShape s = prefill_pass_shape(pp.pass);
      auto f = std::find_if(fits.begin(), fits.end(), [&](const WidePassFit& e) {
        return e.shape.rows == s.rows && e.shape.order == s.order && e.shape.sub_rows == s.sub_rows &&
               e.shape.pass_rows == s.pass_rows;
      });
      if (f == fits.end()) {
        const std::optional<PrefillBudgets> pass_b = budgets_of(req, s);
        if (!pass_b) return;
        fits.push_back(WidePassFit{s, *pass_b});
        f = fits.end() - 1;
      }
      f->device_need_bytes = std::max(f->device_need_bytes, pp.device_need_bytes);
      f->pinned_peak_bytes = std::max(f->pinned_peak_bytes, pp.pinned_peak_bytes);
      f->private_ram_bytes = std::max(f->private_ram_bytes, pp.private_ram_bytes);
    }
    if (wide_cache_.size() >= kWideCacheCap && wide_cache_.find(wkey) == wide_cache_.end()) wide_cache_.clear();
    wide_cache_[wkey] =
        WideCacheEntry{p, *solved_b, priv_ram, std::move(fits), req.state.active_weights, req.state.decode_pool};
  };

  if (!req.speeds || !req.speeds->valid()) {
    out.error = "UnifiedPlanner::plan: HardwareSpeeds not initialized (run probe_hardware first)";
    return out;
  }

  // Shared decode pool layout (pool_layout.h) for stay-home fit checks and symmetric round-trip repack pricing
  // between the residency solver winner and stay_home.  Both candidates run through build_prefill_resident_slots
  // (the exact layout PlanAllocator::prepare executes at publish time) so a plan whose arena forces a full-pool
  // repack pays its real H2D/D2D relocation cost in the comparison.  The pool is the bound one where the snapshot
  // carries it (its slots on the home manifest, by key): the publish places the arena against those, which earlier
  // decode publishes and the expert cache's swaps moved away from a fresh layout of the home plan's residents.
  // `home_pool_taken` holds every slot (-1: a weight the home manifest lacks), where the arena may not lie.
  const auto& home_wp_shared = decode_plan.walk_plan;
  const auto* home_m_shared = decode_plan.manifest.get();
  const bool home_pool_bound = req.state.decode_pool && !req.state.decode_pool->slots.empty();
  PoolLayout home_pool_shared, home_pool_taken;
  std::vector<uint64_t> home_slot_offset;
  std::vector<uint8_t> home_src_codes;
  if (home_m_shared && home_wp_shared.keep.size() == home_m_shared->objects.size()) {
    if (home_pool_bound) {
      bound_pool_on(*home_m_shared, *req.state.decode_pool, &home_pool_shared, &home_pool_taken);
    } else {
      PoolLayoutRequest lreq;
      for (const ResourceObject& ho : home_m_shared->objects) {
        if (home_wp_shared.keep[size_t(ho.id)] != Keep::resident || ho.bytes == 0 || !is_weight_kind(ho.kind)) continue;
        if (req.state.session_resident_keys.count(object_key_of(ho)) != 0) continue;
        lreq.objects.push_back(ho.id);
      }
      home_pool_shared = build_pool_layout(*home_m_shared, lreq);
      home_pool_taken = home_pool_shared;
    }
    home_slot_offset.assign(home_m_shared->objects.size(), UINT64_MAX);
    for (const PoolSlotLayout& s : home_pool_shared.slots) {
      if (s.object_id >= 0 && size_t(s.object_id) < home_slot_offset.size())
        home_slot_offset[size_t(s.object_id)] = s.offset;
    }
    home_src_codes = move_src.codes(*home_m_shared);
  }
  std::unordered_map<uint64_t, size_t> home_by_key;  // the home manifest's weights, by key (built on first use)
  const auto pool_repack_round_trip_ms = [&](const ResourceManifest& cm, const WalkPlan& cwp, const WalkResult& cwr,
                                             const PrefillBudgets& cb) -> double {
    if (req.state.weights_on_disk || !home_m_shared || !home_pool_shared.valid || home_pool_shared.slots.empty() ||
        !cwr.valid || cwr.stream_arena_bytes == 0)
      return 0.0;
    std::unordered_map<uint64_t, size_t> cand_by_key;
    cand_by_key.reserve(cm.objects.size());
    for (const ResourceObject& o : cm.objects)
      if (is_weight_kind(o.kind)) cand_by_key.emplace(object_key_of(o), size_t(o.id));
    std::vector<uint8_t> kept(home_m_shared->objects.size(), 0);
    PoolLayoutRequest pf_req;
    pf_req.objects.reserve(home_pool_shared.slots.size());
    uint64_t kept_aligned = 0;
    const uint64_t align = kPoolSlotAlignment;
    auto align_up = [align](uint64_t v) { return (v + align - 1) & ~(align - 1); };
    for (const PoolSlotLayout& s : home_pool_shared.slots) {
      if (s.object_id < 0 || size_t(s.object_id) >= home_m_shared->objects.size()) continue;
      const auto it = cand_by_key.find(object_key_of(home_m_shared->objects[size_t(s.object_id)]));
      if (it != cand_by_key.end() && it->second < cwp.keep.size() && cwp.keep[it->second] == Keep::resident) {
        kept[size_t(s.object_id)] = 1;
        pf_req.objects.push_back(s.object_id);
        kept_aligned += align_up(s.bytes);
      }
    }
    // The candidate's residents the home pool holds no slot for (promoted for the pass): PlanAllocator::prepare lays them
    // out with the kept slots, and then places no arena beside the slots at all.
    if (home_by_key.empty()) {
      home_by_key.reserve(home_m_shared->objects.size());
      for (const ResourceObject& ho : home_m_shared->objects)
        if (is_weight_kind(ho.kind)) home_by_key.emplace(object_key_of(ho), size_t(ho.id));
    }
    uint64_t promoted_aligned = 0;
    for (const ResourceObject& o : cm.objects) {
      if (!is_weight_kind(o.kind) || o.bytes == 0 || size_t(o.id) >= cwp.keep.size() ||
          cwp.keep[size_t(o.id)] != Keep::resident)
        continue;
      const uint64_t k = object_key_of(o);
      if (req.state.session_resident_keys.count(k) != 0) continue;
      const auto it = home_by_key.find(k);
      if (it == home_by_key.end() || it->second >= home_slot_offset.size() || home_slot_offset[it->second] != UINT64_MAX)
        continue;
      pf_req.objects.push_back(int(it->second));
      promoted_aligned += align_up(o.bytes);
    }
    kept_aligned += promoted_aligned;
    if (pf_req.objects.empty()) return 0.0;
    const uint64_t g = (req.state.vmm_cost && req.state.vmm_cost->granule_bytes > 0)
                           ? req.state.vmm_cost->granule_bytes
                           : (req.state.held_granule_bytes > 0 ? req.state.held_granule_bytes : kLegacyVmmGranuleBytes);
    auto ceil_g = [g](uint64_t v) -> uint64_t { return v > 0 ? ((v + g - 1) / g) * g : uint64_t{0}; };
    uint64_t dev_budget = cb.device_bytes;
    if (req.state.decode_budgets && req.state.decode_budgets->device_bytes > 0) {
      dev_budget = (dev_budget == 0) ? req.state.decode_budgets->device_bytes
                                     : std::min(dev_budget, req.state.decode_budgets->device_bytes);
    }
    uint64_t hard_ceil = 0;
    if (dev_budget > 0) {
      const uint64_t need = cwr.held_peak_bytes > 0 ? cwr.held_peak_bytes : cwr.arena_peak_bytes;
      const uint64_t left = need < dev_budget ? dev_budget - need : 0;
      uint64_t pool = cwr.stream_arena_bytes;
      for (const ResourceObject& o : cm.objects)
        if (size_t(o.id) < cwp.keep.size() && cwp.keep[size_t(o.id)] == Keep::resident && o.bytes &&
            is_weight_kind(o.kind) && uint32_t(o.kind) < 32 &&
            (req.state.active_classes_mask & (1u << uint32_t(o.kind))))
          pool += align_up(o.bytes);
      hard_ceil = ceil_g(pool) + (left / g) * g;
    }
    if (promoted_aligned == 0 && prefill_arena_offset(home_pool_taken, kept, cwr.stream_arena_bytes, hard_ceil))
      return 0.0;
    const uint64_t home_end = std::max(home_pool_shared.end_bytes, home_pool_taken.end_bytes);
    const uint64_t floor_aligned = align_up(cwr.stream_arena_bytes);
    uint64_t displaced_sum = promoted_aligned, freed_above_floor = 0;
    for (const PoolSlotLayout& s : home_pool_shared.slots) {
      const uint64_t sb = align_up(s.bytes);
      const bool stays = s.object_id >= 0 && size_t(s.object_id) < kept.size() && kept[size_t(s.object_id)] != 0;
      if (s.offset < floor_aligned) {
        if (stays) displaced_sum += sb;
      } else if (!stays) {
        freed_above_floor += sb;
      }
    }
    uint64_t soft_ceil = std::max(home_end, floor_aligned + kept_aligned);
    if (displaced_sum > freed_above_floor) {
      soft_ceil = std::max(soft_ceil, ceil_g(home_end + (displaced_sum - freed_above_floor)));
    }
    if (hard_ceil > 0) soft_ceil = std::min(soft_ceil, hard_ceil);
    const PoolLayout pf_pool = build_prefill_resident_slots(*home_m_shared, pf_req, cwr.stream_arena_bytes,
                                                            &home_pool_shared, soft_ceil, hard_ceil);
    if (!pf_pool.valid) return 0.0;
    uint64_t moved_bytes = 0;
    for (const PoolSlotLayout& s : pf_pool.slots) {
      if (s.object_id < 0 || size_t(s.object_id) >= home_slot_offset.size()) continue;
      if (home_slot_offset[size_t(s.object_id)] != s.offset) moved_bytes += s.bytes;
    }
    // Each slot that moves is copied within the pool (read and write), on the way in and back (phase_switch).
    const double hbm_rate = std::max(req.speeds->gpu_hbm_bytes_per_ms, 1.0);
    return 2.0 * 2.0 * double(moved_bytes) / hbm_rate;
  };

  // Reuse the decode layout. Workspace can displace cold weights, but the resulting
  // host backing and stage ring must still fit in every actual pass.
  UnifiedPlan stay_home_cand;
  PrefillQuote stay_quote;  // stay_home_cand's quote (set with it)
  auto eval_stay_home = [&](int stay_pass, bool allow_trim) -> bool {
    // Its shape's budgets first: a stay pass without one is no candidate (never the global budgets).
    const std::optional<PrefillBudgets> stay_b = budgets_of(req, {rows, ManifestOrder::pass_by_pass, 0, stay_pass});
    if (!stay_b) return false;
    const ManifestRequest smr = make_manifest_request(req, stay_pass, /*is_decode=*/false,
                                                      ManifestOrder::pass_by_pass, 0, stay_pass,
                                                      std::max<int64_t>(req.work.max_ctx, post_ctx));
    const auto sm_ptr = manifest_for(req, smr, stay_pass == 1 ? 2 : 4);
    const ResourceManifest& sm = *sm_ptr;
    if (sm.objects.empty()) return false;
    const WalkIndex stay_index(sm);
    const bool dense_streams = stay_pass > FLYX_MAX_ROWS;
    const auto& home_wp = decode_plan.walk_plan;
    const auto* home_m = decode_plan.manifest.get();
    std::optional<KeySet> home_pageable;
    auto pageable_by_key = [&](uint64_t k) {
      if (!home_m || home_wp.host_tier.empty()) return false;
      if (!home_pageable) {
        home_pageable.emplace();
        for (const auto& ho : home_m->objects)
          if (size_t(ho.id) < home_wp.host_tier.size() && home_wp.host_tier[size_t(ho.id)] == FLYX_RES_HOST_PAGEABLE)
            home_pageable->insert(object_key_of(ho));
      }
      return home_pageable->count(k) != 0;
    };

    WalkOptions swopt;
    swopt.vmm = req.state.vmm_cost;
    swopt.held_granule_bytes = (req.state.vmm_cost && req.state.vmm_cost->granule_bytes > 0)
                                   ? req.state.vmm_cost->granule_bytes
                                   : req.state.held_granule_bytes;
    swopt.stream_arena_kind_mask = req.state.active_classes_mask;
    swopt.include_workspace_in_arena = true;
    swopt.include_lent_in_arena = req.state.include_lent_in_arena;
    swopt.pack_resident_weights_in_pool = true;
    swopt.carried_prefill_bytes = stay_b->carried_prefill_bytes;
    swopt.stage_ring_floor_bytes = req.state.stage_ring_floor_bytes;
    PrefillBudgets sb = *stay_b;
    if (req.state.decode_budgets && req.state.decode_budgets->device_bytes > 0) {
      sb.device_bytes = (sb.device_bytes == 0)
                            ? req.state.decode_budgets->device_bytes
                            : std::min(sb.device_bytes, req.state.decode_budgets->device_bytes);
    }

    const auto device_need = [](const WalkResult& r) {
      return r.held_peak_bytes > 0 ? r.held_peak_bytes : r.arena_peak_bytes;
    };
    auto fits_device = [&](const WalkResult& r) {
      return r.valid && (sb.device_bytes == 0 || device_need(r) <= sb.device_bytes);
    };
    auto fits_stay = [&](const WalkResult& r) {
      return fits_device(r) && sb.pinned_cap().holds(r.host_peak_bytes);
    };

    // The decode pool (pool_layout.h) holds the drafter and the head lowest, then the layers from the highest down, the
    // order the trim below takes dense layers in; the prefill's arena takes the pool from offset 0.  The prefill layout
    // moves the resident slots the arena reaches, and where they find no room that leaves the other slots in place, it
    // repacks the pool: the prefill and the decode after it copy every resident weight again.
    PoolLayoutRequest home_req;
    uint64_t home_pool_bytes = 0;  // no layout build_pool_layout makes of them ends past it
    if (home_m && home_wp.keep.size() == home_m->objects.size()) {
      for (const ResourceObject& ho : home_m->objects) {
        if (home_wp.keep[size_t(ho.id)] != Keep::resident || ho.bytes == 0 || !is_weight_kind(ho.kind)) continue;
        if (req.state.session_resident_keys.count(object_key_of(ho)) != 0) continue;
        home_req.objects.push_back(ho.id);
        home_pool_bytes += (ho.bytes + kPoolSlotAlignment - 1) & ~(kPoolSlotAlignment - 1);
      }
    }
    PoolLayout home_pool;              // laid out once the arena may not fit above it
    std::vector<size_t> home_to_stay;  // decode object id -> this pass's object id (SIZE_MAX: none)
    // The bound pool where there is one (home_pool_taken: every slot it holds).
    const uint64_t home_end = home_pool_bound ? home_pool_taken.end_bytes : home_pool_bytes;
    const auto lay_out_home = [&] {
      if (!home_to_stay.empty()) return;
      home_pool = home_pool_bound ? home_pool_taken : build_pool_layout(*home_m, home_req);
      std::unordered_map<uint64_t, size_t> stay_by_key;
      for (const ResourceObject& o : sm.objects)
        if (is_weight_kind(o.kind)) stay_by_key.emplace(object_key_of(o), size_t(o.id));
      home_to_stay.assign(home_m->objects.size(), SIZE_MAX);
      for (PoolSlotLayout& s : home_pool.slots) {
        if (s.object_id < 0) continue;
        const auto it = stay_by_key.find(object_key_of(home_m->objects[size_t(s.object_id)]));
        if (it != stay_by_key.end()) home_to_stay[size_t(s.object_id)] = it->second;
        else s.object_id = -1;  // only the decode reads it (a drafter's)
      }
    };

    std::map<int, int> phys_total_exp;
    std::map<int, double> phys_prior_sum;
    for (const ResourceObject& o : sm.objects) {
      if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer) {
        phys_total_exp[o.owner.index] += (o.expert_count > 0 ? int(o.expert_count) : 1);
        if (o.prior_heat > 0.0) phys_prior_sum[o.owner.index] += o.prior_heat;
      }
    }
    auto stay_share = [&](const ResourceObject& o) -> double {
      const int p = o.owner.index;
      const auto it_tot = phys_total_exp.find(p);
      const int tot = std::max(it_tot != phys_total_exp.end() ? it_tot->second : 1, 1);
      const int cnt = o.expert_count > 0 ? int(o.expert_count) : 1;
      if (req.expert_heat && req.expert_heat->has_signal(p)) {
        return req.expert_heat->heat_share(p, int(o.expert_first), cnt, tot);
      }
      if (auto it = phys_prior_sum.find(p); it != phys_prior_sum.end() && it->second > 0.0) {
        return std::max(0.0, o.prior_heat) / it->second;
      }
      return double(cnt) / double(tot);
    };

    // Price a stay-home layout, optionally upgrading off-GPU pinned expert_group weights from Keep::host_read to
    // Keep::streamed when stay_pass > FLYX_MAX_ROWS so multi-row MoE passes can overlap async H2D pulls with GPU
    // compute whenever the cost model prefers streaming over serial in-place reads.
    auto run_stay_variant = [&](bool stream_cold_experts, UnifiedPlan* out_cand, PrefillQuote* out_quote,
                                bool* saw_host_read_expert) -> bool {
      WalkPlan base_swp = floor_plan(sm);
      base_swp.pull_ahead = 1;
      base_swp.stage_ahead = 0;
      base_swp.host_pageable.assign(sm.objects.size(), 0);
      base_swp.ownership.assign(sm.objects.size(), OwnershipPolicy::keep_host_for_streaming);
      bool base_any_pg = false;
      uint64_t base_res_weight_bytes = 0;
      for (const ResourceObject& o : sm.objects) {
        const size_t id = size_t(o.id);
        const uint64_t k = object_key_of(o);
        if (is_weight_kind(o.kind)) {
          const bool is_sess_res = req.state.session_resident_keys.count(k) != 0;
          const bool direct = home_m && id < home_m->objects.size() && id < home_wp.keep.size() &&
                              home_m->objects[id].id == o.id && object_key_of(home_m->objects[id]) == k;
          const bool is_pg = !is_sess_res && (req.state.pageable_weight(k) ||
              (direct ? id < home_wp.host_tier.size() && home_wp.host_tier[id] == FLYX_RES_HOST_PAGEABLE
                      : pageable_by_key(k)));
          const Keep home_keep = direct                                 ? home_wp.keep[id]
                                 : decode_plan.resident_keys.count(k)  ? Keep::resident
                                 : decode_plan.host_read_keys.count(k) ? Keep::host_read
                                                                       : Keep::streamed;
          base_swp.keep[id] =
              stay_home_weight_keep(home_keep, o.kind, is_sess_res, is_pg, stay_pass, stream_cold_experts);
          if (base_swp.keep[id] == Keep::resident) {
            base_swp.ownership[id] = OwnershipPolicy::single_copy;
            base_res_weight_bytes += o.bytes;
          } else if (base_swp.keep[id] == Keep::host_read) {
            base_swp.ownership[id] = OwnershipPolicy::single_copy;
            if (saw_host_read_expert && o.kind == ObjectKind::expert_group) *saw_host_read_expert = true;
          } else {
            base_swp.ownership[id] = OwnershipPolicy::keep_host_for_streaming;
          }
          if (is_pg && base_swp.keep[id] != Keep::host_read) {
            base_swp.host_pageable[id] = 1;
            if (base_swp.keep[id] == Keep::streamed) base_any_pg = true;
          }
        } else if (always_resident(o.kind, o.owner.kind)) {
          base_swp.keep[id] = Keep::resident;
          base_swp.ownership[id] = OwnershipPolicy::single_copy;
        } else if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state) {
          const auto placement = home ? decode_placement_key(o, home->manifest_req.session_id) : k;
          if (decode_plan.resident_keys.count(placement) != 0) {
            base_swp.keep[id] = Keep::resident;
            base_swp.ownership[id] = OwnershipPolicy::single_copy;
          } else if (decode_plan.host_read_keys.count(placement) != 0) {
            base_swp.keep[id] = Keep::host_read;
            base_swp.ownership[id] = OwnershipPolicy::single_copy;
          } else {
            base_swp.keep[id] = Keep::streamed;
            base_swp.ownership[id] = OwnershipPolicy::keep_host_for_streaming;
          }
        } else if (o.kind == ObjectKind::graph) {
          base_swp.keep[id] = Keep::resident;
        } else if (o.kind == ObjectKind::kv_draft) {
          base_swp.keep[id] = Keep::lent;
        } else {
          base_swp.keep[id] = Keep::streamed;
        }
      }
      if (base_any_pg) base_swp.stage_ahead = 2;

      WalkPlan swp = base_swp;
      WalkResult swr = walk(stay_index, swp, swopt);
      bool stay_fits = fits_stay(swr);

      // The pass's pool may end as high as its arena and packed weights, the walk's charge, plus what the device budget
      // leaves past the walk's need, each on the VMM page.
      const auto pool_ceiling = [&]() -> uint64_t {
        if (!sb.device_bytes) return 0;
        const uint64_t need = device_need(swr);
        const uint64_t left = need < sb.device_bytes ? sb.device_bytes - need : 0;
        const uint64_t g = swopt.held_granule_bytes ? swopt.held_granule_bytes : kLegacyVmmGranuleBytes;
        uint64_t pool = swr.stream_arena_bytes;
        for (const ResourceObject& o : sm.objects)
          if (swp.keep[size_t(o.id)] == Keep::resident && o.bytes && is_weight_kind(o.kind) && uint32_t(o.kind) < 32 &&
              (swopt.stream_arena_kind_mask & (1u << uint32_t(o.kind))))
            pool += (o.bytes + 255u) & ~uint64_t(255);
        return (pool + g - 1) / g * g + left / g * g;
      };
      const auto arena_moves_home_at = [&](uint64_t ceiling) {
        if ((home_pool_bound ? home_pool_taken.slots.empty() : home_req.objects.empty()) || !swr.valid ||
            swr.stream_arena_bytes == 0)
          return false;
        // Room for the arena above every home slot: it reaches none (prefill_arena_offset).
        if (!ceiling || (home_end <= ceiling && ceiling - home_end >= swr.stream_arena_bytes)) return false;
        lay_out_home();
        if (!home_pool.valid || home_pool.slots.empty()) return false;
        std::vector<uint8_t> kept(home_to_stay.size(), 0);
        for (const PoolSlotLayout& s : home_pool.slots)
          if (s.object_id >= 0) kept[size_t(s.object_id)] = swp.keep[home_to_stay[size_t(s.object_id)]] == Keep::resident;
        return !prefill_arena_keeps_slots(home_pool, kept, swr.stream_arena_bytes, ceiling);
      };
      const auto arena_moves_home = [&] { return arena_moves_home_at(pool_ceiling()); };

      // decode layout typically packs resident weights right up to decode_budgets.device_bytes; trim only the minimum
      // lowest-priority resident weight objects needed to make room for prefill workspace + row activations, and the
      // dense layers the arena needs to leave the decode's other slots in place.
      if ((!stay_fits || arena_moves_home()) && allow_trim && base_res_weight_bytes > 0) {
        std::map<int, int> phys_visits;
        for (const auto& st : sm.steps) {
          for (const auto& u : st.uses) {
            if (u.object < 0 || size_t(u.object) >= sm.objects.size()) continue;
            const auto& o = sm.objects[size_t(u.object)];
            if (o.owner.kind == OwnerKind::layer && o.kind == ObjectKind::dense_weights) {
              phys_visits[o.owner.index] += 1;
            }
          }
        }
        std::vector<int> trim_ids;
        for (const ResourceObject& o : sm.objects) {
          const size_t id = size_t(o.id);
          if (base_swp.keep[id] != Keep::resident || o.bytes == 0) continue;
          if (req.state.session_resident_keys.count(object_key_of(o)) != 0) continue;
          if (o.kind == ObjectKind::expert_group || o.kind == ObjectKind::dense_weights) trim_ids.push_back(o.id);
        }
        std::vector<float> density(sm.objects.size());
        for (int id : trim_ids) {
          const auto& o = sm.objects[size_t(id)];
          const double visits = std::max(1, phys_visits[o.owner.index]);
          const double share = o.kind == ObjectKind::expert_group ? stay_share(o) : 1.0;
          density[size_t(id)] =
              sort_value(visits * share * double(1ull << 30) / double(std::max<uint64_t>(o.bytes, 1)));
        }
        // Only the evicted prefix needs ordering. Put the least valuable group at the root.
        // Prefer evicting pinned dual-copy residents (0 D2H, 0 staging) before pinned single-copy (fast D2H,
        // 0 staging) before pageable-tier residents (slow CPU bounce + stage ring allocation + staging).
        const std::vector<uint8_t> stay_src_codes = move_src.codes(sm);
        auto evict_tier = [&](int id) -> int {
          const size_t sid = size_t(id);
          if (sid < base_swp.host_pageable.size() && base_swp.host_pageable[sid] != 0) return 2;
          if (sid < stay_src_codes.size() && stay_src_codes[sid] == kMoveInDeviceOnly) return 1;
          return 0;
        };
        auto trim_later = [&](int b, int a) {
          const auto& oa = sm.objects[size_t(a)];
          const auto& ob = sm.objects[size_t(b)];
          const bool a_exp = (oa.kind == ObjectKind::expert_group);
          const bool b_exp = (ob.kind == ObjectKind::expert_group);
          if (a_exp != b_exp) return a_exp;  // trim cold expert groups before dense layer weights
          const int ta = evict_tier(a), tb = evict_tier(b);
          if (ta != tb) return ta < tb;  // evict pinned dual-copy before single-copy before pageable
          const float da = density[size_t(a)], db = density[size_t(b)];
          if (da != db) return da < db;  // lowest heat density trimmed first
          if (oa.expert_first != ob.expert_first) return oa.expert_first > ob.expert_first;
          if (oa.owner.index != ob.owner.index) return oa.owner.index > ob.owner.index;
          return a > b;
        };
        std::make_heap(trim_ids.begin(), trim_ids.end(), trim_later);

        const auto aligned = [](uint64_t b) { return (b + 255u) & ~uint64_t(255); };
        auto packed = [&](size_t id) {
          const auto& o = sm.objects[id];
          return swp.keep[id] == Keep::resident && o.bytes && is_weight_kind(o.kind) &&
                 uint32_t(o.kind) < 32 && (swopt.stream_arena_kind_mask & (1u << uint32_t(o.kind)));
        };
        uint64_t used = 0;
        size_t last = 0;
        for (size_t id = 0; id < sm.objects.size(); ++id) {
          if (!packed(id)) continue;
          used += aligned(sm.objects[id].bytes);
          last = id + 1;
        }
        auto pool_bytes = [&] {
          while (last && !packed(last - 1)) --last;
          const auto b = last ? sm.objects[last - 1].bytes : 0;
          return swr.stream_arena_bytes + used - (aligned(b) - b);
        };
        // The heap's root leaves the device: it streams (pageable, or dense / streamed cold experts in a wide pass)
        // or is read in place.
        const auto trim_coldest = [&] {
          std::pop_heap(trim_ids.begin(), trim_ids.end(), trim_later);
          const size_t id = size_t(trim_ids.back());
          trim_ids.pop_back();
          if (packed(id)) used -= aligned(sm.objects[id].bytes);
          const bool pageable = swp.host_pageable[id] != 0;
          swp.keep[id] = stay_home_weight_keep(Keep::host_read, sm.objects[id].kind, false, pageable, stay_pass,
                                               stream_cold_experts);
          const bool streams = swp.keep[id] == Keep::streamed;
          swp.ownership[id] = streams ? OwnershipPolicy::keep_host_for_streaming : OwnershipPolicy::single_copy;
          if (!streams && saw_host_read_expert && sm.objects[id].kind == ObjectKind::expert_group) {
            *saw_host_read_expert = true;
          }
          if (pageable) swp.stage_ahead = 2;
        };
        if (!stay_fits) {
          // The mapped weights leave the shared pool without entering the arena. Let G be the VMM page,
          // A the arena and R the 256-byte packed weights. The walk charges ceil((A+R)/G)*G. The bytes
          // to free are (A+R) - floor((budget - other)/G)*G. Consume one prefix of the coldest weights.
          if (!swr.valid || !sb.device_bytes || fits_device(swr)) return false;
          const auto g = swopt.held_granule_bytes ? swopt.held_granule_bytes : kLegacyVmmGranuleBytes;
          while (!fits_device(swr)) {
            const auto pool = pool_bytes();
            const auto charge = (pool / g + (pool % g != 0)) * g;
            if (charge > swr.held_peak_bytes || swr.held_peak_bytes - charge > sb.device_bytes) return false;
            const auto limit = ((sb.device_bytes - (swr.held_peak_bytes - charge)) / g) * g;
            if (pool <= limit) return false;
            while (pool_bytes() > limit) {
              if (trim_ids.empty()) return false;
              trim_coldest();
            }
            // Streamed evictions (pageable, or dense / cold experts in a wide pass) can grow the arena. Correct only
            // that measured residual, never undo a trim.
            swr = walk(stay_index, swp, swopt);
            if (!swr.valid) return false;
          }
        }
        // Dense layers sit right above the drafter and the head in the decode pool, the highest lowest: trimmed in the
        // heap's order, they free the bottom of the pool, which the arena and the slots it reaches then take.  A trim
        // the pass no longer fits with (a layer read in place outgrowing the pinned budget) is taken back.
        while (!trim_ids.empty() && sm.objects[size_t(trim_ids.front())].kind == ObjectKind::dense_weights &&
               fits_stay(swr) && arena_moves_home()) {
          const WalkPlan untrimmed = swp;
          trim_coldest();
          WalkResult trimmed = walk(stay_index, swp, swopt);
          if (!fits_stay(trimmed)) {
            swp = untrimmed;
            break;
          }
          swr = std::move(trimmed);
        }
        // When resident slots at the bottom of the decode pool (e.g., head_weights at offset 0 or the lowest layer
        // slots) still collide with the prefill arena and force a full-pool repack, evict overlapping low-zone slots in
        // ascending pool-offset order until the remaining slots stay stationary (rolled back if fit fails or repacking
        // still cannot be avoided). Batch slots per walk() so large expert-group pools do not run O(slots) walks.
        if (fits_stay(swr) && arena_moves_home() && home_pool.valid) {
          const WalkPlan saved_wp = swp;
          const WalkResult saved_wr = swr;
          bool cleared = false;
          const uint64_t gran = swopt.held_granule_bytes ? swopt.held_granule_bytes : kLegacyVmmGranuleBytes;
          size_t slot_idx = 0;
          while (slot_idx < home_pool.slots.size() && home_pool.slots[slot_idx].offset < swr.stream_arena_bytes) {
            const uint64_t arena_target = swr.stream_arena_bytes;
            const uint64_t ceil_before = pool_ceiling();
            const uint64_t check_step = std::max<uint64_t>(gran, arena_target / 16u);
            uint64_t evicted_since_check = 0;
            bool changed = false;
            while (slot_idx < home_pool.slots.size() && home_pool.slots[slot_idx].offset < arena_target) {
              const PoolSlotLayout& s = home_pool.slots[slot_idx++];
              if (s.object_id < 0 || size_t(s.object_id) >= home_to_stay.size()) continue;
              const size_t sid = home_to_stay[size_t(s.object_id)];
              if (sid == SIZE_MAX || swp.keep[sid] != Keep::resident) continue;
              const ResourceObject& o = sm.objects[sid];
              if (req.state.session_resident_keys.count(object_key_of(o)) != 0) continue;
              const bool pageable = swp.host_pageable[sid] != 0;
              const uint8_t src =
                  size_t(s.object_id) < home_src_codes.size() ? home_src_codes[size_t(s.object_id)] : kMoveInUnknown;
              const bool has_pinned_host = !pageable && src != kMoveInDeviceOnly;
              // Read in place from its pinned host copy where the pass may (stay_home_weight_keep), else streamed.
              swp.keep[sid] = has_pinned_host ? stay_home_weight_keep(Keep::host_read, o.kind, false, false, stay_pass,
                                                                      stream_cold_experts)
                                              : Keep::streamed;
              const bool use_host_read = swp.keep[sid] == Keep::host_read;
              swp.ownership[sid] =
                  use_host_read ? OwnershipPolicy::single_copy : OwnershipPolicy::keep_host_for_streaming;
              if (use_host_read && saw_host_read_expert && o.kind == ObjectKind::expert_group) {
                *saw_host_read_expert = true;
              }
              if (pageable) swp.stage_ahead = 2;
              changed = true;
              evicted_since_check += s.bytes;
              if (evicted_since_check >= check_step) {
                evicted_since_check = 0;
                if (!arena_moves_home_at(ceil_before)) break;
              }
            }
            if (!changed) break;
            WalkResult trimmed = walk(stay_index, swp, swopt);
            if (!fits_stay(trimmed)) break;
            swr = std::move(trimmed);
            if (!arena_moves_home()) {
              cleared = true;
              break;
            }
          }
          if (!cleared) {
            swp = saved_wp;
            swr = saved_wr;
          }
        }
        stay_fits = fits_stay(swr);
      }

      if (!stay_fits) return false;
      // Mirror solve_decode_layout: when the decode layout kept host mirrors for resident movable weights
      // (`keep_host_for_streaming`), preserve that ownership on stay-home prefill whenever pinned and host RAM
      // budgets still hold it, rather than flipping those weights to `single_copy` on Prompt 1 and forcing
      // Step C to tear down and cuMemUnmap GiBs of pinned host backing inside Prompt 1's TTFT.
      if (home_m && !home_wp.ownership.empty() && req.state.host_tiers_fixed) {
        std::unordered_set<uint64_t> home_dual_keys;
        bool built_dual_keys = false;
        auto home_keeps_host = [&](size_t sid, uint64_t key) -> bool {
          if (sid < home_m->objects.size() && sid < home_wp.ownership.size() &&
              home_m->objects[sid].id == sm.objects[sid].id && object_key_of(home_m->objects[sid]) == key) {
            return home_wp.ownership[sid] == OwnershipPolicy::keep_host_for_streaming;
          }
          if (!built_dual_keys) {
            built_dual_keys = true;
            for (size_t hi = 0; hi < home_m->objects.size() && hi < home_wp.ownership.size(); ++hi) {
              if (home_wp.ownership[hi] == OwnershipPolicy::keep_host_for_streaming &&
                  is_weight_kind(home_m->objects[hi].kind)) {
                home_dual_keys.insert(object_key_of(home_m->objects[hi]));
              }
            }
          }
          return home_dual_keys.count(key) != 0;
        };
        WalkPlan keep_wp = swp;
        if (keep_wp.moves_off_device_in_other_phase.size() != sm.objects.size()) {
          keep_wp.moves_off_device_in_other_phase.assign(sm.objects.size(), 0);
        }
        bool any_kept = false;
        for (const ResourceObject& o : sm.objects) {
          const size_t id = size_t(o.id);
          if (!is_weight_kind(o.kind) || keep_wp.keep[id] != Keep::resident) continue;
          if (keep_wp.ownership[id] == OwnershipPolicy::keep_host_for_streaming) continue;
          const uint64_t k = object_key_of(o);
          if (req.state.session_resident_keys.count(k) != 0) continue;
          if (!home_keeps_host(id, k)) continue;
          keep_wp.ownership[id] = OwnershipPolicy::keep_host_for_streaming;
          keep_wp.moves_off_device_in_other_phase[id] = 1;
          any_kept = true;
        }
        if (any_kept) {
          WalkResult keep_wr = walk(stay_index, keep_wp, swopt);
          const uint64_t keep_ram = keep_wr.host_peak_bytes + keep_wr.private_pageable_bytes;
          const bool ram_ok = (sb.ram_bytes == 0) || (keep_ram <= sb.ram_bytes);
          if (fits_stay(keep_wr) && ram_ok) {
            swp = std::move(keep_wp);
            swr = std::move(keep_wr);
          }
        }
      }
      const uint64_t dev_need = swr.held_peak_bytes > 0 ? swr.held_peak_bytes : swr.arena_peak_bytes;
      UnifiedPlan cand;
      cand.ok = true;
      cand.phase = 0;
      cand.shape = {rows, ManifestOrder::pass_by_pass, 0, stay_pass};
      cand.walk_plan = std::move(swp);
      cand.walk_result = std::move(swr);
      cand.object_locations.resize(sm.objects.size(), ObjectLocation::streamed);
      for (size_t i = 0; i < sm.objects.size() && i < cand.walk_plan.keep.size(); ++i) {
        switch (cand.walk_plan.keep[i]) {
          case Keep::resident: cand.object_locations[i] = ObjectLocation::resident; break;
          case Keep::streamed: cand.object_locations[i] = ObjectLocation::streamed; break;
          case Keep::lent: cand.object_locations[i] = ObjectLocation::lent; break;
          case Keep::host_read: cand.object_locations[i] = ObjectLocation::host_read; break;
        }
      }
      cand.layers = summarize_layers(sm, cand.walk_plan, cand.object_locations, req.expert_heat);
      populate_key_sets(sm, cand.walk_plan, &cand);
      cand.held_peak_bytes = dev_need;
      cand.layout_hash =
          compute_plan_layout_hash(sm, cand.walk_plan, cand.shape, cand.phase, req.state.active_classes_mask);
      // Its manifest, request and walk contract (swopt is pass_walk_options' for this request), so the first pass binds
      // on sm and, projected as its own, reuses this walk.
      cand.manifest = sm_ptr;
      cand.manifest_req = smr;
      cand.walk_arena_mask = swopt.stream_arena_kind_mask;
      cand.walk_include_lent = swopt.include_lent_in_arena;
      cand.walk_granule_bytes = swopt.held_granule_bytes;
      cand.walk_carried_prefill_bytes = swopt.carried_prefill_bytes;
      // The one-pass walk above only picks the layout.  Its price is its quote over the passes the work runs (each pass
      // at its own position, every one inside its own shape's budgets, the move-in and the return home once): a pass
      // that does not fit makes this width no candidate.
      PrefillQuote q = pricer.quote(cand, sm_ptr, &smr, &cand.walk_result, &swopt);
      if (!q.feasible) return false;
      cand.exec_ms = q.pass_ms;
      cand.pass_publish_granules = pass_publish_granules_of(q);
      cand.move_in = q.move_in;
      cand.move_in_ms = q.move_in.ms;
      cand.move_to_decode_ms = q.home_ms();
      cand.total_cost_ms = q.keys.total_ms;
      *out_cand = std::move(cand);
      *out_quote = std::move(q);
      return true;
    };

    UnifiedPlan hr_cand;
    PrefillQuote hr_quote;
    bool saw_host_read_expert = false;
    const bool hr_ok = run_stay_variant(/*stream_cold_experts=*/false, &hr_cand, &hr_quote, &saw_host_read_expert);

    UnifiedPlan st_cand;
    PrefillQuote st_quote;
    bool st_ok = false;
    if (dense_streams && saw_host_read_expert) {
      st_ok = run_stay_variant(/*stream_cold_experts=*/true, &st_cand, &st_quote, nullptr);
    }

    if (!hr_ok && !st_ok) return false;
    bool pick_streamed = false;
    if (st_ok && !hr_ok) {
      pick_streamed = true;
    } else if (st_ok && hr_ok) {
      // price_walk_pass bills every Keep::host_read expert_group at 1.0 * bytes / its rate (pcie_mapped, or the step's
      // pass rate; as if each group were swept once sequentially) and bills per-piece H2D copy+event dispatch on
      // streamed groups at 0 ms.
      // On a multi-row pass (> FLYX_MAX_ROWS), adjust the two comparison keys symmetrically:
      //  1) hr_cmp: what the pass reads of its host-read groups.  The backend states that for each layer
      //     (cold_layer_caps): its passes copy the routed experts onto the device once (FLYX_COLD_CAP_PASS_GATHER), or
      //     read them in place at the measured pass rate (HardwareSpeeds::pass_expert_read_bytes_per_ms); either way
      //     the walk's bill stands, the touched share of each group (measured where passes of the size were) once, at
      //     the rate the pass reads it.  Only a layer without such a statement (no caps, or no gather and no measured
      //     pass rate) is taken to read every touched expert once per tile of rows: its bill becomes coupon-collector
      //     sparsity p_touch (blending decode heat with uniform prompt routing) times
      //     (1 + max(0, E[rows | touched] - 2) / (FLYX_MAX_ROWS / 4)).
      //  2) st_cmp: per-piece async H2D + fence dispatch overhead (4 stream ops per pulled expert_group: wait-slot,
      //     async H2D copy, record-ready, compute-wait) so thousands of tiny cold slabs do not look artificially free.
      PrefillQuoteKeys hr_cmp = hr_quote.keys;
      PrefillQuoteKeys st_cmp = st_quote.keys;
      const double r_mapped = std::max(req.speeds->mapped_read_bytes_per_ms(), 1.0);
      std::unordered_map<int, std::pair<int, int>> layer_moe;  // layer -> (top_k, n_experts)
      for (size_t s = 0; s < sm.steps.size(); ++s) {
        const auto& st = sm.steps[s];
        for (const auto& u : st.uses) {
          if (u.object < 0 || size_t(u.object) >= sm.objects.size()) continue;
          const ResourceObject& o = sm.objects[size_t(u.object)];
          if (o.kind != ObjectKind::expert_group || o.owner.kind != OwnerKind::layer) continue;
          const int p = o.owner.index;
          const int end_e = int(o.expert_first) + (o.expert_count > 0 ? int(o.expert_count) : 1);
          auto& lm = layer_moe[p];
          lm.second = std::max(lm.second, end_e);
          if (lm.first == 0 && req.estimate_step_work) {
            const StepWorkEstimate w = req.estimate_step_work(sm, int(s), stay_pass, post_ctx);
            if (w.moe_top_k > 0) lm.first = w.moe_top_k;
            if (w.moe_n_experts > 0) lm.second = std::max(lm.second, w.moe_n_experts);
          }
        }
      }
      for (auto& [p, lm] : layer_moe) {
        if (lm.first <= 0) lm.first = std::max(1, std::min(8, lm.second));
      }
      constexpr double kMappedTileRows = double(FLYX_MAX_ROWS) / 4.0;
      double delta_bytes = 0.0;
      size_t hr_streamed_expert_pulls = 0;
      size_t st_streamed_expert_pulls = 0;
      const std::vector<uint32_t>& cold_caps = req.speeds->cold_layer_caps;
      const bool pass_rate_measured = req.speeds->pass_host_read_bytes_per_ms > 0.0;
      const auto accumulate_hr_pass = [&](int pass_r) {
        if (pass_r <= 0) return;
        for (const auto& st : sm.steps) {
          const bool caps_stated =
              st.physical_layer >= 0 && size_t(st.physical_layer) < cold_caps.size() &&
              (pass_rate_measured || (cold_caps[size_t(st.physical_layer)] & FLYX_COLD_CAP_PASS_GATHER) != 0);
          for (const auto& u : st.uses) {
            if (u.object < 0 || size_t(u.object) >= sm.objects.size()) continue;
            const ResourceObject& o = sm.objects[size_t(u.object)];
            if (o.kind != ObjectKind::expert_group || o.owner.kind != OwnerKind::layer || u.bytes == 0) continue;
            if (size_t(u.object) >= hr_cand.walk_plan.keep.size()) continue;
            if (hr_cand.walk_plan.keep[size_t(u.object)] == Keep::streamed) {
              ++hr_streamed_expert_pulls;
              continue;
            }
            if (hr_cand.walk_plan.keep[size_t(u.object)] != Keep::host_read || caps_stated) continue;
            const auto it_lm = layer_moe.find(o.owner.index);
            if (it_lm == layer_moe.end() || it_lm->second.second <= 0) continue;
            const int tk = it_lm->second.first;
            const int tot = it_lm->second.second;
            const int cnt = o.expert_count > 0 ? int(o.expert_count) : 1;
            const double draws = double(pass_r) * double(tk);
            const double unif_share = double(cnt) / double(tot);
            const double share =
                (req.expert_heat && req.expert_heat->has_signal(o.owner.index))
                    ? 0.5 * req.expert_heat->heat_share(o.owner.index, int(o.expert_first), cnt, tot) +
                          0.5 * unif_share
                    : unif_share;
            const double p_single = std::clamp(share / double(cnt), 0.0, 1.0);
            const double lambda = draws * p_single;
            const double p_touch = 1.0 - std::pow(1.0 - p_single, draws);
            const double rows_if_touched = std::min(double(pass_r), p_touch > 1e-12 ? (lambda / p_touch) : 1.0);
            const double tile_amp = 1.0 + std::max(0.0, rows_if_touched - 2.0) / kMappedTileRows;
            const double eff_b = double(u.bytes) * p_touch * tile_amp;
            const double billed_b = double(u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
            delta_bytes += eff_b - billed_b;
          }
        }
      };
      const auto accumulate_st_pass = [&](int pass_r) {
        if (pass_r <= 0) return;
        for (const auto& st : sm.steps) {
          for (const auto& u : st.uses) {
            if (u.object < 0 || size_t(u.object) >= sm.objects.size()) continue;
            const ResourceObject& o = sm.objects[size_t(u.object)];
            if (o.kind != ObjectKind::expert_group || o.owner.kind != OwnerKind::layer || u.bytes == 0) continue;
            if (size_t(u.object) < st_cand.walk_plan.keep.size() &&
                st_cand.walk_plan.keep[size_t(u.object)] == Keep::streamed) {
              ++st_streamed_expert_pulls;
            }
          }
        }
      };
      if (!hr_quote.passes.empty()) {
        for (const PrefillPassPrice& pp : hr_quote.passes) accumulate_hr_pass(pp.pass.rows);
      } else {
        accumulate_hr_pass(stay_pass);
      }
      if (!st_quote.passes.empty()) {
        for (const PrefillPassPrice& pp : st_quote.passes) accumulate_st_pass(pp.pass.rows);
      } else {
        accumulate_st_pass(stay_pass);
      }
      constexpr double kStreamPullOps = 4.0;
      const double pull_dispatch_ms = kStreamPullOps * std::max(0.0, req.speeds->gpu_launch_overhead_ms);
      hr_cmp.total_ms =
          std::max(0.0, hr_cmp.total_ms + delta_bytes / r_mapped) + double(hr_streamed_expert_pulls) * pull_dispatch_ms;
      st_cmp.total_ms += double(st_streamed_expert_pulls) * pull_dispatch_ms;
      pick_streamed = better_keys(st_cmp, hr_cmp);
    }
    if (pick_streamed) {
      stay_home_cand = std::move(st_cand);
      stay_quote = std::move(st_quote);
    } else {
      stay_home_cand = std::move(hr_cand);
      stay_quote = std::move(hr_quote);
    }
    return true;
  };
  const int explicit_cap = (req.work.prefill_passes && req.work.prefill_passes->explicit_chunk > 0)
                               ? req.work.prefill_passes->explicit_chunk
                               : 0;
  const int raw_max_sub = req.state.max_prefill_rows > 0 ? req.state.max_prefill_rows : 16384;
  const int max_sub = explicit_cap > 0 ? std::min(raw_max_sub, explicit_cap) : raw_max_sub;
  // Below the first wide kernel width, the decode layout already offers the full row count.
  // The largest narrower power of two also supplies a fallback when a wide shape is refused.
  const int wide_floor = std::max(req.state.min_shape_rows, 1);
  const int narrow = std::min({rows, max_sub, int(std::bit_floor(unsigned(std::max(1, wide_floor - 1))))});
  const bool automatic = req.candidate_shapes.empty();
  if (automatic && rows < wide_floor && rows <= max_sub && eval_stay_home(rows, true)) {
    store_wide_cache(stay_home_cand, stay_home_cand.walk_result.host_peak_bytes + stay_home_cand.walk_result.pageable_bytes,
                     stay_quote);
    return stay_home_cand;
  }

  if (home) return {};  // Recompute the target before considering a different width.

  // The legal widths are the backend's discrete breakpoints. Price their curves once; only a
  // refusal by the real allocator can require another automatic shape.
  const int min_sh = std::min({rows, max_sub, wide_floor});
  std::vector<HandPlanShape> cands = req.candidate_shapes;
  if (cands.empty()) {
    // Multi-slice layer_by_layer manifests assume slice_rows(rows, sub_rows) from row 0; when pos_begin is not a
    // multiple of prefill_align (> 1), layer_major_boundaries shifts sub-pass cuts onto alignment boundaries (and may
    // add a slice), so plan-active layer_by_layer admission refuses unaligned starts (backends/cuda/regions/plan.cpp).
    // A layer-major pass holds as many sub-passes as its rows need: the backend sizes its slots from the shape (CUDA
    // prefill_layout: the sub-passes of the widest pass) and the manifest prices their rows.  kSearchSlices bounds how
    // far a pass's kernels narrow, never its rows: a pass wider than 8 kernels of the cap is cut at the cap (a long
    // prompt streams its weights once a pass, not once every 8 sub-passes), a narrower one into at most 8.
    const auto& passes = req.work.prefill_passes;
    const int align = passes ? std::max(1, passes->align) : 1;
    const bool layered = req.state.allow_layer_by_layer && (!passes || passes->begin % align == 0);
    cands = default_candidate_shapes(rows, min_sh, max_sub,
                                     layered ? LayerSliceLimits{kSearchSlices, align}
                                             : LayerSliceLimits{kPassByPass, align});
  }

  // Two manifests give the intercept and slope of workspace and activations. Reuse either
  // manifest if the selected shape has the same geometry.
  struct ShapeKey {
    int rows = 0;
    int order = 0;
    int sub_rows = 0;
    int pass_rows = 0;
    bool operator<(const ShapeKey& o) const noexcept {
      if (rows != o.rows) return rows < o.rows;
      if (order != o.order) return order < o.order;
      if (sub_rows != o.sub_rows) return sub_rows < o.sub_rows;
      return pass_rows < o.pass_rows;
    }
  };
  struct ShapeInputs {
    std::shared_ptr<const ResourceManifest> manifest;
    ManifestRequest request;
    std::shared_ptr<const PrefillPricing> pricing;
    std::optional<PrefillStepSpeeds> speeds;
  };
  std::map<ShapeKey, ShapeInputs> manifest_cache;
  auto cached_build_manifest_entry =
      [&](int m_rows, ManifestOrder m_order, int m_sub,
          int m_pass) -> ShapeInputs& {
    const ShapeKey sk{m_rows, int(m_order), m_sub, m_pass};
    auto it = manifest_cache.find(sk);
    if (it != manifest_cache.end()) return it->second;
    const ManifestRequest mr =
        make_manifest_request(req, m_rows, /*is_decode=*/false, m_order, m_sub, m_pass,
                              std::max<int64_t>(req.work.max_ctx, post_ctx));
    auto ptr = m_order == ManifestOrder::pass_by_pass && m_rows == m_pass && !m_sub
                   ? manifest_for(req, mr, m_rows == 1 ? 2 : 3)
                   : std::make_shared<const ResourceManifest>(req.build_manifest(mr));
    auto [ins, _] = manifest_cache.emplace(sk, ShapeInputs{std::move(ptr), mr, {}, {}});
    return ins->second;
  };
  auto cached_build_manifest = [&](int m_rows, ManifestOrder m_order, int m_sub, int m_pass) -> const ResourceManifest& {
    return *cached_build_manifest_entry(m_rows, m_order, m_sub, m_pass).manifest;
  };

  bool have_geom = false;
  double g_ws_base = 0.0, g_ws_slope = 0.0, g_act_base = 0.0, g_act_slope = 0.0;
  uint64_t g_w_total = 0, g_w_pageable = 0, g_w_pinned_fixed = 0, g_w_pair_max = 0, g_kv_step_max = 0;
  uint64_t g_max_layer_pg = 0, g_kv_non_res_bytes = 0, g_kv_all_bytes = 0;
  double g_visit_mult = 1.0, g_gemm_flops_per_row = 0.0, g_attn_flops_per_row = 0.0;
  double g_kv_row_bytes = 0.0;  // the K/V the decode layout keeps resident, a prompt row's (the passes' publishes)
  double g_hbm_fixed_weight_bytes = 0.0, g_hbm_kv_bytes = 0.0, g_hbm_act_per_row = 0.0, g_base_launch_ms = 0.0;
  int g_r_hi = 1;
  if (automatic && rows > 1 && req.speeds && req.speeds->valid()) {
    const int r_lo = 1;
    g_r_hi = std::min(rows, std::max({min_sh, 4096, r_lo + 1}));
    const ResourceManifest& m_lo = cached_build_manifest(r_lo, ManifestOrder::pass_by_pass, 0, r_lo);
    const ResourceManifest& m_hi = cached_build_manifest(g_r_hi, ManifestOrder::pass_by_pass, 0, g_r_hi);
    if (!m_lo.objects.empty() && !m_hi.objects.empty() && g_r_hi > r_lo) {
      auto manifest_ws_peak = [](const ResourceManifest& m) {
        uint64_t peak = 0;
        for (const auto& s : m.steps) peak = std::max(peak, s.workspace_bytes());
        return double(peak);
      };
      auto manifest_act_peak = [](const ResourceManifest& m) {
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
      const double ws_lo = manifest_ws_peak(m_lo);
      const double ws_hi = manifest_ws_peak(m_hi);
      const double act_lo = manifest_act_peak(m_lo);
      const double act_hi = manifest_act_peak(m_hi);
      const double dr = double(g_r_hi - r_lo);
      g_ws_slope = std::max(0.0, (ws_hi - ws_lo) / dr);
      g_ws_base = std::max(0.0, ws_lo - g_ws_slope * double(r_lo));
      g_act_slope = std::max(0.0, (act_hi - act_lo) / dr);
      g_act_base = std::max(0.0, act_lo - g_act_slope * double(r_lo));

      const uint64_t rank_gran = held_granule_of(req.state);
      const WalkIndex index_hi(m_hi);
      {
        const WalkIndex index_lo(m_lo);
        const auto resident_kv = [&](const ResourceManifest& m, const WalkIndex& index) {
          double bytes = 0.0;
          for (const auto& o : m.objects) {
            if ((o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::kv_draft) &&
                decode_plan.resident_keys.count(object_key_of(o)) != 0)
              bytes += double(index.committed_bytes(size_t(o.id), HardwareSpeeds::publish_granule_bytes));
          }
          return bytes;
        };
        g_kv_row_bytes = std::max(0.0, (resident_kv(m_hi, index_hi) - resident_kv(m_lo, index_lo)) / dr);
      }
      for (const auto& o : m_hi.objects) {
        const uint64_t k = object_key_of(o);
        if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state) {
          const uint64_t kv_b = index_hi.committed_bytes(size_t(o.id), rank_gran);
          g_kv_all_bytes += kv_b;
          if (decode_plan.resident_keys.count(k) == 0) g_kv_non_res_bytes += kv_b;
          continue;
        }
        if (!is_weight_kind(o.kind)) continue;
        g_w_total += o.bytes;
        if (req.state.session_resident_keys.count(k) != 0) continue;
        if (req.state.weight_tiers_fixed()) {
          if (req.state.pageable_weight(k)) g_w_pageable += o.bytes;
          else g_w_pinned_fixed += o.bytes;
        }
      }
      // Unfixed tiers: which weights spill to pageable RAM depends on the shape (its resident share), priced per shape.

      uint64_t prev_sw = 0, w_step_sum = 0;
      double total_gemm_flops = 0.0, total_attn_flops = 0.0;
      for (size_t s = 0; s < m_hi.steps.size(); ++s) {
        uint64_t sw = 0, skv = 0, spg = 0;
        for (const auto& u : m_hi.steps[s].uses) {
          if (u.object < 0 || size_t(u.object) >= m_hi.objects.size()) continue;
          const auto& o = m_hi.objects[size_t(u.object)];
          if (is_weight_kind(o.kind)) {
            sw += u.bytes;
            const uint64_t k = object_key_of(o);
            if (req.state.weight_tiers_fixed() && req.state.session_resident_keys.count(k) == 0 &&
                req.state.pageable_weight(k)) {
              spg += u.bytes;
            }
          } else if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::kv_draft) {
            skv += u.bytes;
          }
        }
        g_w_pair_max = std::max(g_w_pair_max, prev_sw + sw);
        prev_sw = sw;
        g_kv_step_max = std::max(g_kv_step_max, skv);
        g_max_layer_pg = std::max(g_max_layer_pg, spg);
        w_step_sum += sw;

        const auto& mst = m_hi.steps[s];
        const int step_rows = mst.rows > 0 ? mst.rows : g_r_hi;
        const int64_t step_ctx = step_pricing_position(mst, post_ctx);
        const StepWorkEstimate w = req.estimate_step_work
                                       ? req.estimate_step_work(m_hi, int(s), step_rows, step_ctx)
                                       : estimate_manifest_step_work(m_hi, int(s), step_ctx);
        total_gemm_flops += std::max(0.0, w.compute_flops - w.attn_flops);
        total_attn_flops += std::max(0.0, w.attn_flops);
        // P8: Separate fixed per-pass weight HBM reads from KV (ctx_eff-scaled) and activations (row-scaled).
        g_hbm_fixed_weight_bytes += std::max(0.0, w.weight_read_bytes);
        g_hbm_kv_bytes += std::max(0.0, w.kv_read_bytes);
        g_hbm_act_per_row += std::max(0.0, w.act_bytes) / double(g_r_hi);
        g_base_launch_ms += std::max(0.0, req.speeds->gpu_launch_overhead_ms) * double(std::max(w.launch_count, 1));
      }
      g_visit_mult = (g_w_total > 0) ? std::max(1.0, double(w_step_sum) / double(g_w_total)) : 1.0;
      g_gemm_flops_per_row = total_gemm_flops / double(g_r_hi);
      g_attn_flops_per_row = total_attn_flops / double(g_r_hi);
      have_geom = true;
    }
  }

  // W_stay = (free - fixed workspace - fixed rows) / (workspace/row + activation/row).
  // Round down to a supported width. The real walk includes packing and the stage ring.
  const int stay_cap = std::min(rows, max_sub);
  int stay_width = stay_cap;
  const double slope = g_ws_slope + g_act_slope;
  if (have_geom && req.state.budgets.device_bytes && slope > 0) {
    const double free = double(req.state.budgets.device_bytes) - double(decode_plan.held_peak_bytes);
    const double fit = (free - g_ws_base - g_act_base) / slope;
    if (fit < stay_cap) stay_width = std::max(narrow, int(std::bit_floor(unsigned(std::max(0.0, fit)))));
  }
  if (automatic && rows >= wide_floor) {
    if (decode_plan.host_read_keys.empty() && decode_plan.off_gpu_keys.empty()) {
      if (eval_stay_home(stay_width, false) && stay_width == rows && stay_quote.h2d_bytes == 0 &&
          stay_quote.host_read_bytes == 0 && stay_quote.exposed_transfer_ms == 0) {
        store_wide_cache(stay_home_cand, stay_quote.private_ram_bytes, stay_quote);
        return stay_home_cand;
      }
    } else if (rows <= 2 * int64_t(wide_floor)) {
      // Charge the same width to both layouts. Splitting an otherwise feasible pass would
      // pay every cold read twice and bias the comparison towards a layout switch.
      if (!eval_stay_home(stay_cap, true) && narrow != stay_cap) eval_stay_home(narrow, true);
    }
  }

  if (have_geom) {
    const double h2d_rate = std::max(req.speeds->pcie_h2d_bytes_per_ms, 1.0);
    const double stage_rate = req.speeds->stage_bytes_per_ms;
    const double hbm_rate = std::max(req.speeds->gpu_hbm_bytes_per_ms, 1.0);

    struct ScoredShape {
      HandPlanShape shape;
      bool vram_ok = true;
      bool pinned_ok = true;
      bool ram_ok = true;
      double exec_ms = 0.0, total_ms = 0.0;
    };
    std::vector<ScoredShape> scored;
    scored.reserve(cands.size());
    for (const auto& sh : cands) {
      const int pass_r = (sh.pass_rows > 0 && sh.pass_rows < rows) ? sh.pass_rows : rows;
      const int sub_r =
          (sh.order == ManifestOrder::layer_by_layer && sh.sub_rows > 0 && sh.sub_rows < pass_r) ? sh.sub_rows : 0;
      const int w_kern = sub_r > 0 ? sub_r : pass_r;
      const int n_passes = (rows + pass_r - 1) / pass_r;

      // A shape without a budget is no candidate: it is left out of the ranking (one refused layer-major shape leaves
      // the pass-major ones ranked), never priced against the global budgets.
      const std::optional<PrefillBudgets> sbq = budgets_of(req, sh);
      if (!sbq) continue;
      const PrefillBudgets sb = *sbq;
      const double v_budget = double(sb.device_bytes);

      // Eq 1: Low-zone streamed working footprint (exact consecutive-step pair + carried + workspace + row_result + KV).
      const double ws_need = g_ws_base + g_ws_slope * double(w_kern);
      const double act_need = g_act_base + g_act_slope * double(pass_r);
      const double kv_low = double(std::max(g_kv_step_max, g_kv_all_bytes - g_kv_non_res_bytes));
      const double v_low = double(sb.carried_prefill_bytes) + double(g_w_pair_max) + ws_need + act_need + kv_low;
      const bool vram_ok = (sb.device_bytes == 0) || (v_low <= v_budget);

      // Fixed tiers: staged weights need pinned scratch. Single-copy residents release backing.
      const double v_keep = (sb.device_bytes == 0) ? double(g_w_total) : std::max(0.0, v_budget - v_low);
      bool pinned_ok = true;
      bool ram_ok = true;
      if (req.state.weight_tiers_fixed()) {
        const bool must_stream_pageable = (g_w_pageable > 0 && v_keep < double(g_w_pageable));
        // Even with stage_ahead=1 tight-RAM fallback, streaming pageable layers requires >= 1 layer in stage_buf_.
        const double stage_ring_lb = must_stream_pageable ? double(g_max_layer_pg) : 0.0;
        const double w_pin_after_sc = std::max(0.0, double(g_w_pinned_fixed) - v_keep);
        const double pinned_lb = w_pin_after_sc + stage_ring_lb;
        const double ram_lb = pinned_lb + double(g_w_pageable);
        if (sb.pinned_cap().capped() && pinned_lb > double(sb.pinned_cap().bytes())) pinned_ok = false;
        if (sb.ram_bytes > 0 && ram_lb > double(sb.ram_bytes)) ram_ok = false;
      }

      // Width ranking uses the compute and transfer curves in prefill_equations.h.
      const double eff_flops = std::max(req.speeds->effective_flops_per_ms(w_kern), 1.0);
      const double attn_rate =
          (req.speeds->gpu_attn_flops_per_ms > 0.0) ? req.speeds->gpu_attn_flops_per_ms : eff_flops;
      const double f_res = (g_w_total > 0) ? std::clamp(v_keep / double(g_w_total), 0.0, 1.0) : 1.0;
      const double f_str = 1.0 - f_res;
      const double w_stream_unique = double(g_w_total) * f_str;
      const double w_stream_pass = w_stream_unique * g_visit_mult;
      // The streamed weights this shape keeps in pageable RAM, and the pinned stage ring that bounces them.  Fixed
      // tiers: the pageable ones it streams.  Unfixed: what the host copies need beyond the pinned budget (under
      // single_copy only the streamed weights keep a host copy), plus what the ring itself takes from that budget.
      double w_pg_shape = 0.0;
      double stage_ring_est = 0.0;
      if (req.state.weight_tiers_fixed()) {
        w_pg_shape = std::min(w_stream_unique, double(g_w_pageable));
        stage_ring_est =
            (w_pg_shape > 0.0) ? std::min(w_pg_shape, double(std::max(g_max_layer_pg, g_w_pair_max))) : 0.0;
      } else {
        const double w_host_need = req.state.single_copy_experts ? w_stream_unique : double(g_w_total);
        const PinnedCap pin = sb.pinned_cap();
        const double w_pg_raw =
            (pin.capped() && w_host_need > double(pin.bytes())) ? (w_host_need - double(pin.bytes())) : 0.0;
        const double ring_cap = double(g_w_pair_max);
        w_pg_shape = (w_pg_raw > 0.0) ? std::min(w_stream_unique, w_pg_raw + std::min(w_stream_unique, ring_cap)) : 0.0;
        stage_ring_est = (w_pg_shape > 0.0) ? std::min(w_pg_shape, ring_cap) : 0.0;
      }
      const double w_stream_pg_pass = w_pg_shape * g_visit_mult;
      const double t_io = prefill::transfer_ms(w_stream_pass, h2d_rate, w_stream_pg_pass, stage_rate);
      // Each pass's publish (prefill_pricing.h): every pass maps the K/V granules its rows add (so every width pays for
      // each granule once), and a pass after the first pays the fixed part too unless it shares its prompt's bind: one
      // of the shape's width after another, from the third on (the second binds the shared manifest itself), where
      // every K/V and state object stays on the device and the decode layout, the prompt's K/V in it, keeps its place
      // beside the pass's working set (sizes alone, as the bind decides).
      const bool shares = g_kv_non_res_bytes == 0 &&
                          (sb.device_bytes == 0 || double(decode_plan.held_peak_bytes) + v_low - kv_low <= v_budget);
      const PassPublishPrice publish = req.speeds->pass_publish_price();
      double t_exec = 0.0, t_publish = 0.0;
      const double ctx_eff_hi = double(std::max<int64_t>(req.work.pos_begin, 0)) + 0.5 * double(g_r_hi);
      for (int p = 0; p < n_passes; ++p) {
        const int pr = std::min(pass_r, rows - p * pass_r);
        const int pc = sub_r > 0 ? ((pr + sub_r - 1) / sub_r) : 1;
        // The manifest supplies the weight traffic of a single chunk and the KV traffic at g_r_hi.
        const double ctx_eff_pr =
            double(std::max<int64_t>(req.work.pos_begin, 0)) + double(p * pass_r) + 0.5 * double(pr);
        const double kv_scale = (ctx_eff_hi > 1.0) ? (ctx_eff_pr / ctx_eff_hi) : 1.0;
        const double pass_hbm_bytes =
            g_hbm_fixed_weight_bytes * double(pc) + g_hbm_kv_bytes * kv_scale + g_hbm_act_per_row * double(pr);
        const double compute = prefill::compute_ms(g_gemm_flops_per_row * pr, eff_flops,
                                                   g_attn_flops_per_row * pr, attn_rate,
                                                   pass_hbm_bytes, hbm_rate, g_base_launch_ms * pc);
        t_exec += prefill::execution_ms(compute, t_io, f_str);
        const double granules = std::ceil(g_kv_row_bytes * double(pr) / double(HardwareSpeeds::publish_granule_bytes));
        t_publish += publish.ms(uint64_t(granules), p == 0 || (shares && pr == pass_r && p > 1));
      }
      t_exec += t_publish;

      // One move-in and one return. Under the shared pre-mapped phase pool (pack_resident_weights_in_pool), pool
      // granules stay mapped across phase=0 <-> phase=1, so VMM touches only net pool growth back to decode.
      HardwareSpeeds tr_speeds = *req.speeds;
      if ((!tr_speeds.vmm || !tr_speeds.vmm->valid()) && req.state.vmm_cost && req.state.vmm_cost->valid()) {
        tr_speeds.vmm = req.state.vmm_cost;
      }
      const uint64_t gran =
          (tr_speeds.vmm && tr_speeds.vmm->granule_bytes > 0) ? tr_speeds.vmm->granule_bytes : (2ull << 20);
      const double v_home = double(decode_plan.held_peak_bytes);
      const auto displaced = [&](double held) {
        return uint64_t(std::llround(prefill::displaced_bytes(held, v_low, v_budget)));
      };
      const uint64_t b_evict = displaced(v_home);
      const uint64_t b_pg_evict = std::min(b_evict, uint64_t(std::llround(w_pg_shape)));
      const uint64_t b_pin_evict = b_evict - b_pg_evict;
      TransitionBytes tr{};
      tr.h2d_pinned_bytes = b_pin_evict;
      tr.h2d_pageable_bytes = b_pg_evict;
      const uint64_t prefill_held_est = uint64_t(std::llround(std::max(0.0, v_low + std::min(double(g_w_total), v_keep))));
      const uint64_t pool_grow =
          decode_plan.held_peak_bytes > prefill_held_est ? (decode_plan.held_peak_bytes - prefill_held_est) : 0;
      tr.vmm_granules = (gran > 0 && pool_grow > 0) ? ((pool_grow + gran - 1) / gran) : 0;
      const double t_home = tr_speeds.price_transition_ms(tr);

      // The move in: single-copy residents displaced by the shape's arena save to their host tier (the pageable
      // share bounces through the CPU), and the shape's stage ring is allocated even when nothing leaves, unless the
      // ring held from the passes before is kept for it (kept_stage_ring_bytes).
      MoveInCost mc{};
      const uint64_t shape_ring =
          kept_stage_ring_bytes(uint64_t(std::llround(stage_ring_est)), req.state.stage_ring_floor_bytes);
      mc.stage_ring_alloc_bytes = shape_ring == req.state.stage_ring_floor_bytes ? 0 : shape_ring;
      const uint64_t v_cur_u = move_src.bound_retirable_bytes();
      if (sb.device_bytes > 0 && v_cur_u > 0) {
        const double v_cur = double(v_cur_u);
        const uint64_t b_leave = displaced(v_cur);
        if (b_leave > 0) {
          const double sc_frac = std::clamp(double(move_src.bound_single_copy_bytes()) / v_cur, 0.0, 1.0);
          const uint64_t d2h_total = uint64_t(std::llround(double(b_leave) * sc_frac));
          mc.d2h_pageable_bytes = std::min(d2h_total, uint64_t(std::llround(w_pg_shape)));
          mc.d2h_bytes = d2h_total - mc.d2h_pageable_bytes;
        }
      }
      const double t_move_in = price_move_in_ms(mc, tr_speeds);  // 0 when nothing moves and no ring is allocated

      scored.push_back({sh, vram_ok, pinned_ok, ram_ok, t_exec, t_move_in + t_exec + t_home});
    }
    // Minimize the larger relative penalty against the two ideal times. This selects a
    // width on the compute/transition boundary without a token threshold or a fitted weight.
    double best_exec = std::numeric_limits<double>::infinity(), best_total = best_exec;
    for (const auto& sc : scored) {
      if (!sc.vram_ok || !sc.pinned_ok || !sc.ram_ok) continue;
      best_exec = std::min(best_exec, sc.exec_ms);
      best_total = std::min(best_total, sc.total_ms);
    }
    const auto penalty = [&](const ScoredShape& sc) {
      return std::max(best_exec > 0 ? sc.exec_ms / best_exec : 0.0,
                      best_total > 0 ? sc.total_ms / best_total : 0.0);
    };
    std::stable_sort(scored.begin(), scored.end(), [&](const ScoredShape& a, const ScoredShape& b) {
      const bool a_all = a.vram_ok && a.pinned_ok && a.ram_ok;
      const bool b_all = b.vram_ok && b.pinned_ok && b.ram_ok;
      if (a_all != b_all) return a_all;
      if (a.pinned_ok != b.pinned_ok) return a.pinned_ok;
      if (a.vram_ok != b.vram_ok) return a.vram_ok;
      if (penalty(a) != penalty(b)) return penalty(a) < penalty(b);
      if (a.exec_ms != b.exec_ms) return a.exec_ms < b.exec_ms;
      return a.total_ms < b.total_ms;
    });
    cands.clear();
    for (const auto& sc : scored) cands.push_back(sc.shape);
  }

  ResidencySolverInput sin;
  sin.shape.rows = rows;
  sin.budgets = req.state.budgets;
  sin.min_shape_rows = min_sh;
  sin.max_shape_rows = max_sub;
  // The request's prefill search policy (PrefillSearchPolicy): empty lists keep the production {1} x {2} search,
  // a supplied list is the solver's joint domain as given. max_walks is set per batch from the remaining shared
  // budget below (0 = unlimited); only explicit shape requests may ask for a small exact certificate.
  sin.candidate_pull_ahead = req.prefill_policy.candidate_pull_ahead.empty()
                                 ? std::vector<int>{1}
                                 : req.prefill_policy.candidate_pull_ahead;
  sin.candidate_stage_ahead = req.prefill_policy.candidate_stage_ahead.empty()
                                  ? std::vector<int>{2}
                                  : req.prefill_policy.candidate_stage_ahead;
  sin.certify_small_domain = !automatic;
  sin.max_walks = req.prefill_policy.max_walks;
  sin.plan_name = "unified-" + std::to_string(rows);
  sin.model_name = req.model_name;
  sin.stream_arena_kind_mask = req.state.active_classes_mask;
  sin.include_lent_in_arena = req.state.include_lent_in_arena;
  sin.stage_ring_floor_bytes = req.state.stage_ring_floor_bytes;
  sin.held_granule_bytes =
      (req.state.vmm_cost && req.state.vmm_cost->granule_bytes > 0) ? req.state.vmm_cost->granule_bytes
                                                                    : req.state.held_granule_bytes;
  sin.pack_resident_weights_in_pool = true;
  sin.emit_hand_plan_json = false;
  sin.decode_held_peak_bytes = decode_plan.held_peak_bytes;
  sin.single_copy_experts = req.state.single_copy_experts;
  // Every candidate of every shape pays its move from the bound layout before it is compared (exact, analytical allocation, ring
  // depth and shape alike); the codes also keep differently sourced objects in separate classes.
  sin.price_move_in = true;
  sin.build_move_in_source_mask = [&](const ResourceManifest& tm) { return move_src.codes(tm); };
  sin.build_move_in_outside = [&](const ResourceManifest& tm) { return move_src.outside(tm); };

  auto inputs_for = [&](const HandPlanShape& sh) -> ShapeInputs& {
    const int pass = sh.pass_rows > 0 && sh.pass_rows < sh.rows ? sh.pass_rows : sh.rows;
    const int sub = sh.order == ManifestOrder::layer_by_layer && sh.sub_rows > 0 && sh.sub_rows < pass ? sh.sub_rows : 0;
    return cached_build_manifest_entry(sh.rows, sh.order, sub, pass);
  };
  sin.shared_manifest = [&](const HandPlanShape& sh) { return inputs_for(sh).manifest; };
  // Depth changes the schedule, never the immutable model, pass split or measured rates of this request.
  sin.build_prefill_pricing = [&](const HandPlanShape& sh, const ResourceManifest&) {
    auto& entry = inputs_for(sh);
    if (!entry.pricing || !automatic) {
      std::string err;
      entry.pricing = pricer.make(sh, entry.manifest, &entry.request, &err);
    }
    return entry.pricing;
  };
  sin.budget_for_shape = budget_callback(req);
  sin.build_speeds = [&](const ResourceManifest& tm, const HandPlanShape& sh, PrefillStepSpeeds* out_sp,
                         std::string* serr) {
    auto& speeds = inputs_for(sh).speeds;
    if (speeds) {
      *out_sp = *speeds;
      return true;
    }
    StepWorkEstimateFn wfn;
    if (req.estimate_step_work) {
      wfn = [&](int step_idx, int s_rows, int64_t ctx_pos) {
        return req.estimate_step_work(tm, step_idx, s_rows, ctx_pos);
      };
    }
    if (!build_step_speeds_from_hardware(tm, *req.speeds, wfn, out_sp, serr)) return false;
    speeds = *out_sp;
    return true;
  };
  // M3 single-copy ownership: prefill-resident weights release host backing (0 double-copy RAM), while
  // Keep::streamed weights keep host backing for read-only H2D streaming (0 weight D2H inside the pass loop).
  KeySet decode_pins;
  decode_plan.update_pinned_reads(decode_pins);
  sin.build_pinned_in_other_phase_mask = [&](const ResourceManifest& tm) {
    std::vector<uint8_t> mask(tm.objects.size(), 0);
    for (const auto& o : tm.objects) {
      if (decode_pins.count(object_key_of(o)) != 0) mask[size_t(o.id)] = 1;
    }
    return mask;
  };
  if (!decode_plan.resident_keys.empty()) {
    sin.build_decode_resident_mask = [&](const ResourceManifest& tm) {
      std::vector<uint8_t> mask(tm.objects.size(), 0);
      for (const auto& o : tm.objects) {
        if (decode_plan.resident_keys.count(object_key_of(o)) != 0) mask[size_t(o.id)] = 1;
      }
      return mask;
    };
  }
  if (req.state.weight_tiers_fixed()) {
    sin.build_fixed_host_pageable_mask = [&](const ResourceManifest& tm) {
      std::vector<uint8_t> mask(tm.objects.size(), 0);
      for (const auto& o : tm.objects) {
        if (is_weight_kind(o.kind) && req.state.pageable_weight(object_key_of(o))) mask[size_t(o.id)] = 1;
      }
      return mask;
    };
  }
  if (!req.state.session_resident_keys.empty()) {
    sin.build_must_be_resident_mask = [&](const ResourceManifest& tm) {
      std::vector<uint8_t> mask(tm.objects.size(), 0);
      for (const auto& o : tm.objects) {
        if (req.state.session_resident_keys.count(object_key_of(o)) != 0) mask[size_t(o.id)] = 1;
      }
      return mask;
    };
  }

  ResidencySolverResult solved;
  const size_t walk_budget_total = req.prefill_policy.max_walks;
  size_t solver_walks_spent = 0;
  bool solver_search_truncated = false;
  // The production-default depth probe (after the batches below): what it searched, spent and decided.
  int depth_probe_pull = 0;  // 0: no probe ran
  int depth_probe_stage = 0;
  size_t depth_probe_walks = 0;
  bool depth_probe_truncated = false;
  bool depth_probe_won = false;
  auto stamp_solver_stats = [&](UnifiedPlan& target, bool target_exact) {
    target.prefill_solver_walks_evaluated = solver_walks_spent;
    target.prefill_solver_budget_exhausted = solver_search_truncated;
    target.prefill_solver_exact = target_exact;
    target.prefill_depth_probe_pull = depth_probe_pull;
    target.prefill_depth_probe_stage = depth_probe_stage;
    target.prefill_depth_probe_walks = depth_probe_walks;
    target.prefill_depth_probe_truncated = depth_probe_truncated;
    target.prefill_depth_probe_won = depth_probe_won;
  };
  if (cands.empty()) solved.error = "UnifiedPlanner::plan: no candidate shape has a budget";
  const auto kernel_width_of = [rows](const HandPlanShape& sh) {
    const int pass_r = (sh.pass_rows > 0 && sh.pass_rows < rows) ? sh.pass_rows : rows;
    return (sh.order == ManifestOrder::layer_by_layer && sh.sub_rows > 0 && sh.sub_rows < pass_r) ? sh.sub_rows
                                                                                                   : pass_r;
  };
  size_t solved_idx = cands.size();  // the automatic search's winner in cands (cands.size(): none)
  int failed_pinned_w_kern = INT_MAX;
  int fixed_pinned_narrow_tries = 0;
  for (size_t ci = 0; ci < cands.size(); ++ci) {
    const HandPlanShape& shape = cands[ci];
    // Once a fixed-tier shape fails pinned residency, only a strictly narrower kernel width (smaller
    // workspace VRAM -> more device-resident weights) can shrink the pinned peak; skip equal/wider widths
    // and bound the fallback probes so an unsolvable pinned budget falls back to stay_home promptly.
    if (automatic && req.state.weight_tiers_fixed() &&
        failed_pinned_w_kern < INT_MAX) {
      if (kernel_width_of(shape) >= failed_pinned_w_kern) continue;
      if (fixed_pinned_narrow_tries >= 2) break;
      ++fixed_pinned_narrow_tries;
    }
    if (walk_budget_total && solver_walks_spent >= walk_budget_total) {
      solver_search_truncated = true;
      break;
    }
    // Only a caller-specified domain asks for the best complete quote across multiple shapes.
    if (automatic) sin.candidate_shapes = {shape};
    else sin.candidate_shapes = cands;
    sin.max_walks = walk_budget_total ? walk_budget_total - solver_walks_spent : 0;
    solved = solve_prefill_residency(sin);
    if (auto* trace = req.evaluated_shapes)
      trace->insert(trace->end(), solved.evaluated_shapes.begin(), solved.evaluated_shapes.end());
    solver_walks_spent += solved.walks_evaluated;
    solver_search_truncated = solved.budget_exhausted;
    if (solved.ok) solved_idx = ci;
    if (solved.ok || solver_search_truncated || !automatic) break;
    if (solved.fail_kind == ResidencyFailKind::pinned && req.state.weight_tiers_fixed()) {
      failed_pinned_w_kern = std::min(failed_pinned_w_kern, kernel_width_of(shape));
    }
  }
  // Quotes the first shape after the winner in the ranking that `fits` admits, and keeps the better of the two quotes.
  const auto quote_first_after = [&](const auto& fits) {
    for (size_t ci = solved_idx + 1; ci < cands.size(); ++ci) {
      if (!fits(cands[ci])) continue;
      if (walk_budget_total && solver_walks_spent >= walk_budget_total) return;  // no walks left: keep the winner
      sin.candidate_shapes = {cands[ci]};
      sin.max_walks = walk_budget_total ? walk_budget_total - solver_walks_spent : 0;
      ResidencySolverResult alt = solve_prefill_residency(sin);
      if (auto* trace = req.evaluated_shapes)
        trace->insert(trace->end(), alt.evaluated_shapes.begin(), alt.evaluated_shapes.end());
      solver_walks_spent += alt.walks_evaluated;
      if (alt.ok && !alt.budget_exhausted && alt.prefill_quote && alt.prefill_quote->feasible &&
          better_keys(alt.prefill_quote->keys, solved.prefill_quote->keys)) {
        solved = std::move(alt);
      }
      return;
    }
  };
  const auto winner_quoted = [&] {
    return automatic && solved.ok && !solver_search_truncated && solved_idx < cands.size() && solved.prefill_quote &&
           solved.prefill_quote->feasible;
  };
  // The ranking above estimates each shape's pinned-RAM spill; a winner that spills to pageable RAM or needs a stage
  // ring pays bounce copies and a pinned allocation the estimate may misjudge.  Quote the first narrower kernel width
  // after it (a smaller workspace leaves more weights on the device, so less or no spill) and keep the better of the
  // two quotes.  One extra shape at most; a winner with no spill stops at once, as before.
  if (winner_quoted() &&
      (solved.prefill_quote->stage_ring_bytes > 0 || solved.prefill_quote->pageable_bytes > 0)) {
    const int win_w_kern = kernel_width_of(cands[solved_idx]);
    quote_first_after([&](const HandPlanShape& sh) { return kernel_width_of(sh) < win_w_kern; });
  }
  // The ranking prices a layer-major pass by its kernel width and its sub-passes' weight reads, never what else runs
  // once a sub-pass (in-place reads of cold weights, steps the manifest repeats on every sub-pass such as a drafter's
  // context): only the quote walks them.  A layer-major winner is quoted against the first pass-major shape after it,
  // and the better quote wins.
  const auto layer_major = [rows](const HandPlanShape& sh) {
    const int pass_r = (sh.pass_rows > 0 && sh.pass_rows < rows) ? sh.pass_rows : rows;
    return sh.order == ManifestOrder::layer_by_layer && sh.sub_rows > 0 && sh.sub_rows < pass_r;
  };
  if (winner_quoted() && layer_major(solved.hand_plan.shape))
    quote_first_after([&](const HandPlanShape& sh) { return !layer_major(sh); });
  // The winner's price is its quote over the work's passes (build_prefill_pricing): a solve that names a winner without
  // a feasible quote is refused, never priced by its one walk.
  if (solved.ok && (!solved.prefill_quote || !solved.prefill_quote->feasible)) {
    solved.ok = false;
    solved.fail_kind = ResidencyFailKind::other;
    solved.error = "UnifiedPlanner::plan: the solved plan has no feasible quote over its passes";
    solved.exact = false;
  }
  // One optional verification at the depth derived from uncovered time, capped by the
  // common depth of every pass and by the number of walks already spent.
  // At disk load no actual pass is pending. Publishing a deeper ring alongside the initial
  // decode pool consumes session space. Derive extra depth only for a real request.
  if (!req.state.weights_on_disk && req.prefill_policy == PrefillSearchPolicy{} &&
      automatic && solved.ok &&
      solved.prefill_quote && solved.prefill_quote->feasible && solved.prefill_quote->exposed_transfer_ms > 0.0 &&
      solver_walks_spent > 0) {
    const HandPlanShape win_shape = solved.hand_plan.shape;
    std::optional<DeeperDepthProposal> deeper;
    {
      const ResourceManifest& wm = *inputs_for(win_shape).manifest;
      PrefillStepSpeeds wsp;
      std::string werr;
      if (sin.build_speeds(wm, win_shape, &wsp, &werr)) {
        // The replay sees the hosted fetch where the quote places it (on wm's own reader steps, at the quote's rate):
        // a heuristic only, the probe's candidates are quoted as every other.
        const HostedFetchAttribution hosted =
            attribute_hosted_fetch(wm, request_kv_geometry(req).get(), /*pos=*/0, /*rows=*/0);
        if (hosted.placement == HostedFetchPlacement::steps && req.speeds) {
          wsp.hosted_read_bytes = hosted.step_bytes;
          wsp.hosted_read_bytes_per_ms = req.speeds->pcie_h2d_bytes_per_ms;
        }
        deeper = propose_deeper_prefill_depth(wm, solved.walk_plan, solved.walk_result, wsp,
                                              solved.prefill_quote->pull_ahead_limit);
      }
    }
    if (deeper) {
      ResidencySolverInput probe = sin;
      probe.candidate_shapes = {win_shape};
      probe.candidate_pull_ahead = {deeper->pull_ahead};
      probe.candidate_stage_ahead = {deeper->stage_ahead};
      probe.max_walks = solver_walks_spent;
      ResidencySolverResult deep = solve_prefill_residency(probe);
      if (auto* trace = req.evaluated_shapes)
        trace->insert(trace->end(), deep.evaluated_shapes.begin(), deep.evaluated_shapes.end());
      depth_probe_pull = deeper->pull_ahead;
      depth_probe_stage = deeper->stage_ahead;
      depth_probe_walks = deep.walks_evaluated;
      depth_probe_truncated = deep.budget_exhausted;
      solver_walks_spent += deep.walks_evaluated;
      if (deep.ok && deep.prefill_quote && deep.prefill_quote->feasible &&
          deep.prefill_quote->pass_ms <= solved.prefill_quote->pass_ms &&
          better_keys(deep.prefill_quote->keys, solved.prefill_quote->keys)) {
        solved = std::move(deep);
        depth_probe_won = true;
      }
    }
  }
  const bool solver_search_exact = !automatic && solved.exact && !solver_search_truncated;
  if (!solved.ok) {
    if (automatic && !stay_home_cand.ok) {
      if (!eval_stay_home(stay_width, true) && stay_width != narrow) eval_stay_home(narrow, true);
    }
    if (stay_home_cand.ok && automatic) {
      stamp_solver_stats(stay_home_cand, /*target_exact=*/false);  // a stay winner is never solver-exact
      store_wide_cache(stay_home_cand, stay_home_cand.walk_result.host_peak_bytes + stay_home_cand.walk_result.pageable_bytes,
                       stay_quote);
      return stay_home_cand;
    }
    out.error = solved.error;
    stamp_solver_stats(out, solver_search_exact);
    return out;
  }

  // When the solved prefill residency leaves no low-churn placement for the transient arena in the shared decode pool
  // (e.g. newly promoted non-home residents or tight spare push hard_ceil below the kept decode slots, triggering a
  // multi-GB full-pool repack on both phase=0 and phase=1), try evicting non-home promotions, top-of-pool slots past
  // hard_ceil, and colliding low-zone slots to eliminate the repack, keeping the repaired plan whenever total_ms +
  // pool_repack_round_trip_ms strictly improves.  The stay-at-home plan's round trip is priced once, here, for the final
  // comparison below: a winner whose pass alone costs more than the stay-at-home plan with its round trip loses to it
  // whatever its own round trip, and a repair only evicts the winner's residents, which leaves its pass no cheaper, so
  // none is tried for it.
  const bool stay_compared = stay_home_cand.ok && automatic;
  PrefillQuoteKeys stay_keys = stay_quote.keys;
  if (stay_compared) {
    const auto stay_b = budgets_of(req, stay_home_cand.shape).value_or(req.state.budgets);
    stay_keys.total_ms +=
        pool_repack_round_trip_ms(*stay_home_cand.manifest, stay_home_cand.walk_plan, stay_home_cand.walk_result, stay_b);
  }
  const bool solved_loses_anyway = stay_compared && solved.prefill_quote &&
                                   stay_keys.total_ms + 1e-6 < solved.prefill_quote->keys.total_ms;  // past the tie band
  if (automatic && !req.state.weights_on_disk && home_m_shared && home_pool_shared.valid &&
      !home_pool_shared.slots.empty() && solved.prefill_quote && solved.prefill_quote->feasible &&
      !solved_loses_anyway) {
    const auto& win_entry_rep = inputs_for(solved.hand_plan.shape);
    const ResourceManifest& wm = *win_entry_rep.manifest;
    const PrefillBudgets sb_rep = budgets_of(req, solved.hand_plan.shape).value_or(req.state.budgets);
    const double solved_repack = pool_repack_round_trip_ms(wm, solved.walk_plan, solved.walk_result, sb_rep);
    if (solved_repack > 8.0) {
      std::unordered_map<uint64_t, size_t> win_by_key;
      win_by_key.reserve(wm.objects.size());
      for (const ResourceObject& o : wm.objects)
        if (is_weight_kind(o.kind)) win_by_key.emplace(object_key_of(o), size_t(o.id));
      std::unordered_set<uint64_t> home_keys;
      home_keys.reserve(home_pool_shared.slots.size());
      std::vector<size_t> evict_order;
      std::vector<uint8_t> queued(wm.objects.size(), 0);
      auto push_evict = [&](size_t id) {
        if (id < queued.size() && !queued[id]) {
          queued[id] = 1;
          evict_order.push_back(id);
        }
      };
      for (const PoolSlotLayout& s : home_pool_shared.slots) {
        if (s.object_id >= 0 && size_t(s.object_id) < home_m_shared->objects.size())
          home_keys.insert(object_key_of(home_m_shared->objects[size_t(s.object_id)]));
      }
      const uint64_t g = (req.state.vmm_cost && req.state.vmm_cost->granule_bytes > 0)
                             ? req.state.vmm_cost->granule_bytes
                             : (req.state.held_granule_bytes > 0 ? req.state.held_granule_bytes : kLegacyVmmGranuleBytes);
      const uint64_t align = kPoolSlotAlignment;
      auto align_up_rep = [align](uint64_t v) { return (v + align - 1) & ~(align - 1); };
      auto ceil_g_rep = [g](uint64_t v) -> uint64_t { return v > 0 ? ((v + g - 1) / g) * g : uint64_t{0}; };
      uint64_t dev_b = sb_rep.device_bytes;
      if (req.state.decode_budgets && req.state.decode_budgets->device_bytes > 0) {
        dev_b = (dev_b == 0) ? req.state.decode_budgets->device_bytes
                             : std::min(dev_b, req.state.decode_budgets->device_bytes);
      }
      uint64_t cur_hard_ceil = UINT64_MAX;
      if (dev_b > 0) {
        const uint64_t need = solved.walk_result.held_peak_bytes > 0 ? solved.walk_result.held_peak_bytes
                                                                     : solved.walk_result.arena_peak_bytes;
        const uint64_t left = need < dev_b ? dev_b - need : 0;
        uint64_t pool = solved.walk_result.stream_arena_bytes;
        for (const ResourceObject& o : wm.objects)
          if (size_t(o.id) < solved.walk_plan.keep.size() && solved.walk_plan.keep[size_t(o.id)] == Keep::resident &&
              o.bytes && is_weight_kind(o.kind) && uint32_t(o.kind) < 32 &&
              (req.state.active_classes_mask & (1u << uint32_t(o.kind))))
            pool += align_up_rep(o.bytes);
        cur_hard_ceil = ceil_g_rep(pool) + (left / g) * g;
      }
      // 1. Newly promoted non-home residents (freeing room costs zero decode copy-back).
      for (const ResourceObject& o : wm.objects) {
        if (!is_weight_kind(o.kind) || o.bytes == 0) continue;
        const size_t id = size_t(o.id);
        if (id >= solved.walk_plan.keep.size() || solved.walk_plan.keep[id] != Keep::resident) continue;
        const uint64_t k = object_key_of(o);
        if (req.state.session_resident_keys.count(k) != 0) continue;
        if (home_keys.count(k) == 0) push_evict(id);
      }
      // 2. Top-of-pool decode slots that exceed cur_hard_ceil (or sit near the top of the pool) — evicting them opens
      //    interior/tail room below cur_hard_ceil so displaced [0, arena) slots land without compacting the pool.
      for (auto it_s = home_pool_shared.slots.rbegin(); it_s != home_pool_shared.slots.rend(); ++it_s) {
        const PoolSlotLayout& s = *it_s;
        if (s.object_id < 0 || size_t(s.object_id) >= home_m_shared->objects.size()) continue;
        const ResourceObject& ho = home_m_shared->objects[size_t(s.object_id)];
        if (s.offset + align_up_rep(s.bytes) <= cur_hard_ceil && ho.kind != ObjectKind::expert_group) continue;
        const uint64_t k = object_key_of(ho);
        if (req.state.session_resident_keys.count(k) != 0) continue;
        const auto it = win_by_key.find(k);
        if (it == win_by_key.end() || it->second >= solved.walk_plan.keep.size()) continue;
        if (solved.walk_plan.keep[it->second] == Keep::resident) push_evict(it->second);
      }
      // 3. Remaining kept decode slots in ascending offset order (colliding bottom of pool first).
      for (const PoolSlotLayout& s : home_pool_shared.slots) {
        if (s.object_id < 0 || size_t(s.object_id) >= home_m_shared->objects.size()) continue;
        const uint64_t k = object_key_of(home_m_shared->objects[size_t(s.object_id)]);
        if (req.state.session_resident_keys.count(k) != 0) continue;
        const auto it = win_by_key.find(k);
        if (it == win_by_key.end() || it->second >= solved.walk_plan.keep.size()) continue;
        if (solved.walk_plan.keep[it->second] == Keep::resident) push_evict(it->second);
      }
      WalkPlan rep_wp = solved.walk_plan;
      WalkOptions rwopt;
      rwopt.vmm = req.state.vmm_cost;
      rwopt.held_granule_bytes = g;
      rwopt.stream_arena_kind_mask = req.state.active_classes_mask;
      rwopt.include_workspace_in_arena = true;
      rwopt.include_lent_in_arena = req.state.include_lent_in_arena;
      rwopt.pack_resident_weights_in_pool = true;
      rwopt.carried_prefill_bytes = sb_rep.carried_prefill_bytes;
      rwopt.stage_ring_floor_bytes = req.state.stage_ring_floor_bytes;
      const double solved_eff_ms = solved.prefill_quote->keys.total_ms + solved_repack;
      WalkPlan cand_wp;
      WalkResult cand_wr;
      double cand_repack = solved_repack;
      bool found_lower = false;
      // Probe up to 3 exponentially increasing eviction budgets (128 MiB, 384 MiB, 1024 MiB) using fast walks and
      // invoke pricer.quote at most once on the smallest eviction that substantially lowers repack cost.
      uint64_t next_probe_bytes = uint64_t{128} << 20;
      uint64_t evicted_bytes = 0;
      int trials = 0;
      const WalkIndex index(wm);
      for (size_t idx = 0; idx < evict_order.size() && trials < 3; ++idx) {
        const size_t id = evict_order[idx];
        rep_wp.keep[id] = Keep::streamed;
        if (id < rep_wp.ownership.size()) rep_wp.ownership[id] = OwnershipPolicy::keep_host_for_streaming;
        const bool is_pg = id < rep_wp.host_pageable.size() && rep_wp.host_pageable[id] != 0;
        if (id < rep_wp.host_tier.size()) {
          rep_wp.host_tier[id] = int8_t(is_pg ? FLYX_RES_HOST_PAGEABLE : FLYX_RES_HOST_PINNED);
        }
        if (is_pg && rep_wp.stage_ahead == 0) rep_wp.stage_ahead = 2;
        evicted_bytes += wm.objects[id].bytes;
        if (evicted_bytes < next_probe_bytes && idx + 1 < evict_order.size()) continue;
        next_probe_bytes = std::max(evicted_bytes * 3u, next_probe_bytes * 3u);
        ++trials;
        WalkResult rwr = walk(index, rep_wp, rwopt);
        if (!rwr.valid) break;
        const double r_repack = pool_repack_round_trip_ms(wm, rep_wp, rwr, sb_rep);
        if (r_repack + 4.0 < cand_repack) {
          cand_repack = r_repack;
          cand_wp = rep_wp;
          cand_wr = std::move(rwr);
          found_lower = true;
          if (cand_repack <= 4.0) break;
        }
      }
      if (found_lower) {
        UnifiedPlan tmp;
        tmp.ok = true;
        tmp.phase = 0;
        tmp.shape = solved.hand_plan.shape;
        tmp.walk_plan = cand_wp;
        tmp.walk_result = cand_wr;
        tmp.manifest = win_entry_rep.manifest;
        tmp.manifest_req = win_entry_rep.request;
        tmp.walk_arena_mask = req.state.active_classes_mask;
        tmp.walk_include_lent = req.state.include_lent_in_arena;
        tmp.walk_granule_bytes = rwopt.held_granule_bytes;
        tmp.walk_carried_prefill_bytes = cand_wr.carried_prefill_bytes;
        populate_key_sets(wm, cand_wp, &tmp);
        const PrefillQuote rq = pricer.quote(tmp, win_entry_rep.manifest, &win_entry_rep.request);
        if (rq.feasible && rq.keys.total_ms + cand_repack + 1e-6 < solved_eff_ms) {
          solved.walk_plan = std::move(cand_wp);
          solved.walk_result = std::move(cand_wr);
          solved.prefill_quote = std::make_shared<const PrefillQuote>(rq);
        }
      }
    }
  }

  // Both quoted alike, plus each candidate's exact shared-pool round-trip repack cost from build_prefill_resident_slots:
  // the stay-at-home plan keeps the request unless the winner is better on better_keys' order.
  if (stay_compared) {
    PrefillQuoteKeys solved_keys = solved.prefill_quote->keys;
    if (!solved_loses_anyway) {
      const auto solved_b = budgets_of(req, solved.hand_plan.shape).value_or(req.state.budgets);
      solved_keys.total_ms += pool_repack_round_trip_ms(*inputs_for(solved.hand_plan.shape).manifest,
                                                        solved.walk_plan, solved.walk_result, solved_b);
    }
    if (solved_loses_anyway || !better_keys(solved_keys, stay_keys)) {
      stamp_solver_stats(stay_home_cand, /*target_exact=*/false);  // a stay winner is never solver-exact
      store_wide_cache(stay_home_cand,
                       stay_home_cand.walk_result.host_peak_bytes + stay_home_cand.walk_result.pageable_bytes,
                       stay_quote);
      return stay_home_cand;
    }
  }

  const auto& win_entry = inputs_for(solved.hand_plan.shape);
  const ResourceManifest& win_m = *win_entry.manifest;
  out.ok = true;
  out.phase = 0;
  out.shape = solved.hand_plan.shape;
  out.walk_plan = std::move(solved.walk_plan);
  out.walk_result = std::move(solved.walk_result);
  out.manifest = win_entry.manifest;
  out.manifest_req = win_entry.request;
  out.walk_arena_mask = req.state.active_classes_mask;
  out.walk_include_lent = req.state.include_lent_in_arena;
  out.walk_granule_bytes = (req.state.vmm_cost && req.state.vmm_cost->granule_bytes > 0)
                               ? req.state.vmm_cost->granule_bytes
                               : req.state.held_granule_bytes;
  out.walk_carried_prefill_bytes = out.walk_result.carried_prefill_bytes;
  out.hand_plan = std::move(solved.hand_plan);
  out.manual_origin = false;  // a solver winner: its exported hand_plan above is a serialization, not a manual plan
  out.object_locations.resize(win_m.objects.size(), ObjectLocation::streamed);
  for (size_t i = 0; i < win_m.objects.size() && i < out.walk_plan.keep.size(); ++i) {
    switch (out.walk_plan.keep[i]) {
      case Keep::resident: out.object_locations[i] = ObjectLocation::resident; break;
      case Keep::streamed: out.object_locations[i] = ObjectLocation::streamed; break;
      case Keep::lent: out.object_locations[i] = ObjectLocation::lent; break;
      case Keep::host_read: out.object_locations[i] = ObjectLocation::host_read; break;
    }
  }
  out.layers = summarize_layers(win_m, out.walk_plan, out.object_locations, req.expert_heat);
  populate_key_sets(win_m, out.walk_plan, &out);
  out.held_peak_bytes =
      out.walk_result.held_peak_bytes > 0 ? out.walk_result.held_peak_bytes : out.walk_result.arena_peak_bytes;
  out.layout_hash = compute_plan_layout_hash(win_m, out.walk_plan, out.shape, out.phase, req.state.active_classes_mask);
  // Priced inside the solve over every pass, before this winner was chosen: the passes one after another, the move
  // from the bound layout and the return home once each.  walk_plan and walk_result above stay the solve's own.
  const PrefillQuote& win_q = *solved.prefill_quote;
  out.exec_ms = win_q.pass_ms;
  out.pass_publish_granules = pass_publish_granules_of(win_q);
  out.move_to_decode_ms = win_q.home_ms();
  out.move_in = win_q.move_in;
  out.move_in_ms = out.move_in.ms;
  out.total_cost_ms = win_q.keys.total_ms;

  stamp_solver_stats(out, solver_search_exact);
  store_wide_cache(out, solved.private_host_ram_bytes, win_q);
  return out;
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
  const double host_rate =
      speeds.host_read_bytes_per_ms > 0.0
          ? speeds.host_read_bytes_per_ms
          : (speeds.pcie_mapped_bytes_per_ms > 0.0 ? speeds.pcie_mapped_bytes_per_ms
                                                   : std::max(speeds.pcie_h2d_bytes_per_ms, 1.0));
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
  const bool enough_swaps = (ev.added_experts >= 8);
  const bool enough_saving = (ev.saving_per_round_ms > 0.05);
  ev.validated_ms = std::max(0.0, previous_savings_ms + std::max(0.0, elapsed_rounds) * ev.saving_per_round_ms);
  const bool rent_paid = ev.validated_ms >= ev.swap_cost_ms;
  const bool remaining_ok =
      (remaining_rounds_cap <= 0.0) || (remaining_rounds_cap * ev.saving_per_round_ms >= 1.5 * ev.swap_cost_ms);
  ev.worth_swapping = enough_swaps && enough_saving && rent_paid && remaining_ok;
  return ev;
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
    if (!is_weight_kind(o.kind)) continue;
    const size_t id = size_t(o.id);
    was[object_key_of(o)] = {resident(from, o),
                             id < from.walk_plan.host_tier.size() &&
                                 from.walk_plan.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE),
                             cpu_mlp_bytes(from, o) > 0};
  }
  TransitionBytes tr{};
  uint64_t added = 0, evicted = 0, laid_out = 0;
  for (const ResourceObject& o : to.manifest->objects) {
    if (!is_weight_kind(o.kind)) continue;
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
  return speeds.price_transition_ms(tr) + layout_ms + kLayoutGraphRecaptureMs;
}

bool holds_all_of(const UnifiedPlan& a, const UnifiedPlan& b) {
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
    if (is_weight_kind(o.kind)) in_a.emplace(object_key_of(o), place(a, o));
  size_t matched = 0;
  for (const ResourceObject& o : b.manifest->objects) {
    if (!is_weight_kind(o.kind)) continue;
    const auto it = in_a.find(object_key_of(o));
    if (it == in_a.end()) return false;
    const Place in_b = place(b, o);
    const bool more_held = std::get<0>(it->second) == Keep::resident && std::get<0>(in_b) != Keep::resident;
    if (!more_held && it->second != in_b) return false;
    ++matched;
  }
  return matched == in_a.size();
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

}  // namespace flyx::plan
