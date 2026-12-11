// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/unified_planner.h"
#include "core/plan/host_tier_allocator.h"
#include "core/plan/steady_knapsack_dp.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <tuple>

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

uint64_t object_key_of(const ResourceObject& o) {
  return o.key ? o.key : interfaces::scoped_object_key(o.kind, o.owner, o.part, o.scope, o.session_id);
}

int64_t ctx_bucket_of(int64_t ctx) {
  if (ctx <= 4096) return 4096;
  // Quantize context buckets to 4K increments so token-by-token growth during decode hits R_home cache cleanly
  // while 64K -> 96K jumps recompute R_home accurately.
  return ((ctx + 4095) / 4096) * 4096;
}

bool is_weight_kind(ObjectKind k) {
  return k == ObjectKind::dense_weights || k == ObjectKind::expert_group || k == ObjectKind::embed_weights ||
         k == ObjectKind::head_weights || k == ObjectKind::drafter_weights;
}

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
  std::map<int, std::map<int, double>> phys_prior_by_exp;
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
      const double per_prior = o.prior_heat > 0.0 ? (o.prior_heat / double(cnt)) : 0.0;
      auto& pmap = phys_prior_by_exp[o.owner.index];
      if (k == Keep::resident) {
        ls.resident_experts += cnt;
        for (int e = first; e < first + cnt; ++e) {
          ls.resident_expert_ids.push_back(e);
          pmap[e] = per_prior;
        }
      } else {
        if (loc == ObjectLocation::host_compute) ls.cold_on_cpu = true;
        for (int e = first; e < first + cnt; ++e) {
          ls.host_expert_ids.push_back(e);
          pmap[e] = per_prior;
        }
      }
    }
  }
  // Sort resident_expert_ids and host_expert_ids hot -> cold (tie-broken by ascending logical expert ID).
  for (auto& [p, ls] : phys_summary) {
    ls.physical_layer = p;
    const auto& pmap = phys_prior_by_exp[p];
    const int tot = std::max(ls.total_experts, 1);
    auto score_of = [&](int e) -> double {
      if (heat && heat->has_signal(p)) return heat->expert_share(p, e, tot);
      auto it = pmap.find(e);
      return (it != pmap.end()) ? it->second : 0.0;
    };
    auto cmp_hot = [&](int a, int b) {
      const double sa = score_of(a);
      const double sb = score_of(b);
      if (std::fabs(sa - sb) > 1e-12) return sa > sb;
      return a < b;
    };
    std::sort(ls.resident_expert_ids.begin(), ls.resident_expert_ids.end(), cmp_hot);
    std::sort(ls.host_expert_ids.begin(), ls.host_expert_ids.end(), cmp_hot);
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
    mr.kv_fp8 = req.work.kv_fp8;
    mr.kv_draft = req.work.kv_draft;
    mr.expert_group = req.work.expert_group_size > 0 ? req.work.expert_group_size : 8;
  }
  mr.kv_indexed = is_decode ? kv_indexed : false;
  if (ctx_override > 0) mr.context = std::max<int64_t>(mr.context, ctx_override);
  return mr;
}

double estimate_transition_ms(const std::vector<LayerResidency2D>& from, const std::vector<LayerResidency2D>& to,
                              const ResourceManifest& m, const HardwareSpeeds& speeds,
                              const std::unordered_set<uint64_t>* from_resident_keys = nullptr,
                              const std::unordered_set<uint64_t>* to_resident_keys = nullptr,
                              const std::unordered_set<uint64_t>* pageable_keys = nullptr) {
  TransitionBytes tr{};
  const uint64_t gran = (speeds.vmm && speeds.vmm->granule_bytes > 0) ? speeds.vmm->granule_bytes : (2ull << 20);
  auto ceil_g = [&](uint64_t b) -> uint64_t { return (b > 0 && gran > 0) ? ((b + gran - 1) / gran) : 0; };

  // Prefer exact object-key residency diff when both key sets are available (covers drafter_weights, kv_exact,
  // recurrent_state, dense, experts, embed, and head uniformly through the single authoritative TransitionBytes pricer).
  if (from_resident_keys && to_resident_keys && !from_resident_keys->empty()) {
    for (const auto& o : m.objects) {
      if (o.bytes == 0) continue;
      if (!is_weight_kind(o.kind) && o.kind != ObjectKind::kv_exact && o.kind != ObjectKind::recurrent_state) continue;
      const uint64_t k = object_key_of(o);
      const bool was_res = from_resident_keys->count(k) != 0;
      const bool now_res = to_resident_keys->count(k) != 0;
      if (!was_res && now_res) {
        if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state) {
          tr.kv_reload_bytes += o.bytes;
        } else if (pageable_keys && pageable_keys->count(k) != 0) {
          tr.h2d_pageable_bytes += o.bytes;
        } else {
          tr.h2d_pinned_bytes += o.bytes;
        }
        tr.vmm_granules += ceil_g(o.bytes);
      } else if (was_res && !now_res) {
        tr.d2h_bytes += o.bytes;
        tr.vmm_granules += ceil_g(o.bytes);
      }
    }
    return speeds.price_transition_ms(tr);
  }

  if (from.empty() || from.size() != to.size()) return 0.0;
  std::map<int, uint64_t> layer_dense_bytes;
  std::map<int, uint64_t> layer_expert_bytes;
  std::map<int, int> layer_total_experts;
  uint64_t embed_bytes = 0, head_bytes = 0;
  for (const auto& o : m.objects) {
    if (o.kind == ObjectKind::embed_weights) embed_bytes += o.bytes;
    else if (o.kind == ObjectKind::head_weights) head_bytes += o.bytes;
    else if (o.kind == ObjectKind::dense_weights && o.owner.kind == OwnerKind::layer)
      layer_dense_bytes[o.owner.index] += o.bytes;
    else if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer) {
      layer_expert_bytes[o.owner.index] += o.bytes;
      layer_total_experts[o.owner.index] += (o.expert_count > 0 ? int(o.expert_count) : 1);
    }
  }
  if (!from.front().dense_on_device && to.front().dense_on_device) tr.h2d_pinned_bytes += embed_bytes;
  else if (from.front().dense_on_device && !to.front().dense_on_device) tr.d2h_bytes += embed_bytes;
  if (!from.back().dense_on_device && to.back().dense_on_device) tr.h2d_pinned_bytes += head_bytes;
  else if (from.back().dense_on_device && !to.back().dense_on_device) tr.d2h_bytes += head_bytes;
  std::set<int> counted_phys;
  for (const auto& st : m.steps) {
    if (st.kind != interfaces::StepKind::layer || st.visit < 0 || st.physical_layer < 0) continue;
    const size_t vi = size_t(st.visit) + 1;
    if (vi >= from.size() || !counted_phys.insert(st.physical_layer).second) continue;
    if (!from[vi].dense_on_device && to[vi].dense_on_device) tr.h2d_pinned_bytes += layer_dense_bytes[st.physical_layer];
    else if (from[vi].dense_on_device && !to[vi].dense_on_device) tr.d2h_bytes += layer_dense_bytes[st.physical_layer];
    if (layer_total_experts[st.physical_layer] > 0) {
      if (to[vi].resident_experts > from[vi].resident_experts) {
        const int delta_e = to[vi].resident_experts - from[vi].resident_experts;
        tr.h2d_pinned_bytes += (layer_expert_bytes[st.physical_layer] * uint64_t(delta_e)) /
                               uint64_t(layer_total_experts[st.physical_layer]);
      } else if (from[vi].resident_experts > to[vi].resident_experts) {
        const int delta_e = from[vi].resident_experts - to[vi].resident_experts;
        tr.d2h_bytes += (layer_expert_bytes[st.physical_layer] * uint64_t(delta_e)) /
                        uint64_t(layer_total_experts[st.physical_layer]);
      }
    }
  }
  tr.vmm_granules = ceil_g(tr.h2d_pinned_bytes + tr.d2h_bytes);
  return speeds.price_transition_ms(tr);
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

size_t UnifiedPlanner::HomeCacheKeyHash::operator()(const HomeCacheKey& k) const noexcept {
  uint64_t h = 14695981039346656037ull;
  h = fnv1a_mix(h, uint64_t(k.ctx_bucket));
  h = fnv1a_mix(h, uint64_t(k.max_ctx));
  h = fnv1a_mix(h, k.device_budget);
  h = fnv1a_mix(h, k.pinned_budget);
  h = fnv1a_mix(h, k.ram_budget);
  h = fnv1a_mix(h, k.speeds_version);
  h = fnv1a_mix(h, uint64_t(k.active_classes_mask));
  h = fnv1a_mix(h, k.session_id);
  h = fnv1a_mix(h, uint64_t(k.kv_fp8) | (uint64_t(k.kv_draft) << 1) | (uint64_t(k.speculation) << 2) |
                       (uint64_t(k.allow_host_compute) << 3) | (uint64_t(k.force_kv_indexed_mode) << 4) |
                       (uint64_t(k.prev_kv_indexed) << 6) | (uint64_t(k.force_host_compute) << 7) |
                       (uint64_t(k.host_tiers_fixed) << 8));
  h = fnv1a_mix(h, uint64_t(k.round_width));
  h = fnv1a_mix(h, uint64_t(k.expert_group_size));
  h = fnv1a_mix(h, k.expert_heat_version);
  h = fnv1a_mix(h, k.prev_decode_resident_hash);
  return size_t(h);
}

size_t UnifiedPlanner::WideCacheKeyHash::operator()(const WideCacheKey& k) const noexcept {
  uint64_t h = 14695981039346656037ull;
  h = fnv1a_mix(h, uint64_t(k.rows));
  h = fnv1a_mix(h, uint64_t(k.pos_bucket));
  h = fnv1a_mix(h, uint64_t(k.max_ctx));
  h = fnv1a_mix(h, k.home_hash);
  h = fnv1a_mix(h, k.speeds_version);
  h = fnv1a_mix(h, uint64_t(k.active_classes_mask));
  h = fnv1a_mix(h, uint64_t(k.kv_fp8) | (uint64_t(k.kv_draft) << 1) | (uint64_t(k.speculation) << 2));
  h = fnv1a_mix(h, uint64_t(k.expert_group_size));
  return size_t(h);
}

void UnifiedPlanner::clear_cache() {
  home_cache_.clear();
  wide_cache_.clear();
}

UnifiedPlan UnifiedPlanner::solve_steady_layout(const PlanRequest& req, int64_t post_ctx, bool use_cache) {
  UnifiedPlan out;
  if (!req.build_manifest) {
    out.error = "UnifiedPlanner::solve_steady_layout: missing build_manifest callback";
    return out;
  }
  const int64_t alloc_ctx = std::max<int64_t>({post_ctx, req.work.max_ctx, 1});
  const int64_t active_ctx = std::clamp<int64_t>(std::max<int64_t>(post_ctx, 1), 1, alloc_ctx);
  const PrefillBudgets home_b = req.state.home_budgets.value_or(req.state.budgets);
  const uint8_t force_mode = req.work.force_kv_indexed.has_value() ? (*req.work.force_kv_indexed ? 2u : 1u) : 0u;
  uint64_t coarse_speeds_key = (req.speeds && req.speeds->is_cpu_backend) ? 1ull : 0ull;
  if (req.speeds && req.speeds->valid()) {
    // Coarse quantized hardware bandwidth buckets (100 GB/s HBM, 5 GB/s PCIe) so minor EWMA drift never flaps
    // R_home mid-generation while distinct GPUs or host links price Exact vs Indexed accurately.
    const uint64_t hbm_b = uint64_t(std::max<int64_t>(0, std::llround(req.speeds->gpu_hbm_bytes_per_ms / 1e8)));
    const double hr = req.speeds->host_read_bytes_per_ms > 0.0 ? req.speeds->host_read_bytes_per_ms
                                                               : req.speeds->pcie_h2d_bytes_per_ms;
    const uint64_t pcie_b = uint64_t(std::max<int64_t>(0, std::llround(hr / 5e6)));
    const uint64_t cpu_b =
        uint64_t(std::max<int64_t>(0, std::llround(req.speeds->cpu_cold_bytes_per_ms / 5e6)));
    coarse_speeds_key |= ((hbm_b & 0x7fffull) << 1) | ((pcie_b & 0xffffull) << 16) | ((cpu_b & 0xffffull) << 32);
  }
  HomeCacheKey ckey;
  ckey.ctx_bucket = ctx_bucket_of(active_ctx);
  ckey.max_ctx = alloc_ctx;
  ckey.device_budget = home_b.device_bytes;
  ckey.pinned_budget = home_b.pinned_bytes;
  ckey.ram_budget = home_b.ram_bytes;
  ckey.speeds_version = coarse_speeds_key;
  ckey.active_classes_mask = req.state.active_classes_mask;
  ckey.session_id = req.work.session_id;
  ckey.kv_fp8 = req.work.kv_fp8;
  ckey.kv_draft = req.work.kv_draft;
  ckey.force_kv_indexed_mode = force_mode;
  ckey.prev_kv_indexed = req.state.active_kv_indexed;
  ckey.speculation = req.work.speculation;
  ckey.allow_host_compute = req.work.allow_host_compute;
  ckey.force_host_compute = req.work.force_host_compute;
  ckey.host_tiers_fixed = req.state.host_tiers_fixed;
  ckey.round_width = std::max(req.work.round_width, 0);
  ckey.expert_group_size = req.work.expert_group_size > 0 ? req.work.expert_group_size : 8;
  ckey.expert_heat_version = req.expert_heat ? req.expert_heat->version() : 0;
  auto hash_key_set = [](const std::unordered_set<uint64_t>& ks) -> uint64_t {
    uint64_t acc = ks.size() * 0x9e3779b97f4a7c15ull;
    for (uint64_t k : ks) {
      uint64_t z = k + 0x9e3779b97f4a7c15ull;
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
      acc ^= (z ^ (z >> 31));
    }
    return acc;
  };
  ckey.prev_decode_resident_hash =
      req.state.prev_decode_resident_keys.empty() ? 0ull : hash_key_set(req.state.prev_decode_resident_keys);

  if (use_cache) {
    if (auto it = home_cache_.find(ckey); it != home_cache_.end()) {
      ++home_cache_hits_;
      return it->second;
    }
    ++home_cache_misses_;
  }

  const int dec_rows = std::max(1, 1 + req.work.round_width);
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

  struct SteadyCandidate {
    UnifiedPlan plan;
    bool any_kv_demoted = false;
    bool any_draft_demoted = false;
    int global_indexed_visits = 0;
    uint64_t global_kv_bytes = 0;
    uint64_t global_draft_bytes = 0;
    uint64_t global_kv_active_read_bytes = 0;
    SteadyKnapsackResult dp_result;
  };

  auto solve_candidate = [&](bool use_indexed) -> SteadyCandidate {
    SteadyCandidate cand;
    ManifestRequest dec_req = make_manifest_request(req, dec_rows, /*is_decode=*/true, ManifestOrder::pass_by_pass, 0,
                                                    dec_rows, alloc_ctx, use_indexed);
    dec_req.pos_begin = (active_ctx < alloc_ctx) ? std::max<int64_t>(active_ctx - dec_rows, 1)
                                                 : std::max<int64_t>(alloc_ctx - dec_rows, 0);
    const auto m_ptr = std::make_shared<ResourceManifest>(req.build_manifest(dec_req));
    const ResourceManifest& m = *m_ptr;
    if (m.objects.empty()) {
      cand.plan.error = "UnifiedPlanner::solve_steady_layout: model emitted empty resource manifest";
      return cand;
    }

    // Identify global visits that declare a KV indexer (`ObjectKind::kv_draft`) purely from the manifest.
    std::unordered_set<int> indexed_visits;
    for (const ResourceObject& o : m.objects) {
      if (o.kind == ObjectKind::kv_draft && o.owner.kind == OwnerKind::visit && o.bytes > 0) {
        indexed_visits.insert(o.owner.index);
      }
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
    //   - Indexed mode: kv_draft & sliding-window kv_exact & recurrent_state -> resident; global kv_exact -> host_read
    //   - ALL movable weights (dense, head, drafter, embed, MoE experts) start at host_read (unless session_resident)
    //     and compete uniformly inside the Multiple-Choice Knapsack DP!
    std::map<int, std::vector<int>> exact_global_kv_by_visit;
    std::map<int, std::vector<int>> indexed_global_kv_by_visit;
    std::vector<int> draft_ids;
    for (const ResourceObject& o : m.objects) {
      const size_t id = size_t(o.id);
      if (o.kind == ObjectKind::graph) {
        wp.keep[id] = Keep::resident;
        locs[id] = ObjectLocation::resident;
      } else if (o.kind == ObjectKind::recurrent_state && o.owner.kind == OwnerKind::visit) {
        wp.keep[id] = Keep::resident;
        locs[id] = ObjectLocation::resident;
      } else if (o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::visit) {
        const bool is_indexed_visit = indexed_visits.count(o.owner.index) != 0;
        if (is_indexed_visit) cand.global_kv_bytes += o.bytes;
        if (use_indexed && is_indexed_visit) {
          wp.keep[id] = Keep::host_read;
          locs[id] = ObjectLocation::host_read;
          indexed_global_kv_by_visit[o.owner.index].push_back(o.id);
        } else {
          wp.keep[id] = Keep::resident;
          locs[id] = ObjectLocation::resident;
          if (is_indexed_visit) exact_global_kv_by_visit[o.owner.index].push_back(o.id);
        }
      } else if (o.kind == ObjectKind::kv_draft && o.owner.kind == OwnerKind::visit) {
        cand.global_draft_bytes += o.bytes;
        if (use_indexed) {
          wp.keep[id] = Keep::resident;
          locs[id] = ObjectLocation::resident;
          draft_ids.push_back(o.id);
        } else {
          wp.keep[id] = Keep::lent;
          locs[id] = ObjectLocation::lent;
        }
      } else if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state ||
                 o.kind == ObjectKind::row_result || o.kind == ObjectKind::feature_tap ||
                 o.kind == ObjectKind::staging || o.kind == ObjectKind::kv_draft) {
        wp.keep[id] = Keep::lent;
        locs[id] = ObjectLocation::lent;
      } else if (is_weight_kind(o.kind)) {
        if (req.state.session_resident_keys.count(object_key_of(o)) != 0) {
          wp.keep[id] = Keep::resident;
          locs[id] = ObjectLocation::resident;
        } else {
          wp.keep[id] = Keep::host_read;
          locs[id] = ObjectLocation::host_read;
        }
      }
    }
    for (const auto& st : m.steps) {
      for (const auto& u : st.uses) {
        if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
        const ResourceObject& o = m.objects[size_t(u.object)];
        if (o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::visit &&
            indexed_visits.count(o.owner.index) != 0) {
          cand.global_kv_active_read_bytes += (u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
        }
      }
    }

    auto check_fit = [&](const WalkPlan& cand_wp, WalkResult* wr_out) -> bool {
      WalkResult wr = walk(m, cand_wp, wopt);
      if (!wr.valid) return false;
      const uint64_t dev_need = wr.held_peak_bytes > 0 ? wr.held_peak_bytes : wr.arena_peak_bytes;
      if (home_b.device_bytes > 0 && dev_need > home_b.device_bytes) return false;
      if (wr_out) *wr_out = std::move(wr);
      return true;
    };

    // M4-4: Indexed global kv_exact stays off VRAM (Keep::host_read -> Pinned or Pageable via SparseKvFetcher)
    // so 100% of reclaimed VRAM goes to hot MoE experts (8/8 Indexed, 0 VRAM kv_exact).
    (void)indexed_global_kv_by_visit;

    // If base state alone overflows VRAM (ultra-long context), demote global KV (in Exact mode) or kv_draft
    // (in Indexed mode at 1M+ ctx) to GPU-accessible pinned host_read rather than OOMing.
    if (!unlimited_vram && !check_fit(wp, nullptr)) {
      if (!use_indexed && !exact_global_kv_by_visit.empty()) {
        for (auto it = exact_global_kv_by_visit.rbegin(); it != exact_global_kv_by_visit.rend(); ++it) {
          for (int id : it->second) {
            wp.keep[size_t(id)] = Keep::host_read;
            locs[size_t(id)] = ObjectLocation::host_read;
          }
          cand.any_kv_demoted = true;
          if (check_fit(wp, nullptr)) break;
        }
      } else if (use_indexed && !draft_ids.empty()) {
        for (auto it = draft_ids.rbegin(); it != draft_ids.rend(); ++it) {
          wp.keep[size_t(*it)] = Keep::host_read;
          locs[size_t(*it)] = ObjectLocation::host_read;
          cand.any_draft_demoted = true;
          if (check_fit(wp, nullptr)) break;
        }
      }
    }

    // Unified Multiple-Choice Knapsack DP (P11/P12, M1/M6):
    // ALL movable weight objects (dense_weights, head_weights, drafter_weights, embed_weights, and per-layer MoE
    // expert prefixes priced via exact probabilistic expectation f_l(m) = E[T_l(D_l, T_l, R)]) compete on equal
    // footing for VRAM ms-saved per byte — zero hardcoded Tier 0/1/2/3 priority ladders!
    std::vector<int> dense_ids, head_ids, drafter_ids, embed_ids;
    std::map<int, std::vector<int>> layer_expert_groups;
    std::map<int, int> layer_total_experts;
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
    auto expert_obj_share = [&](const ResourceObject& o) -> double {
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
    const bool any_heat_signal =
        (req.expert_heat && req.expert_heat->has_any_signal()) ||
        std::any_of(layer_prior_sum.begin(), layer_prior_sum.end(), [](const auto& kv) { return kv.second > 0.0; });
    // Physics-derived swap hysteresis: when a previous steady decode layout already holds experts in VRAM
    // (high_zone or tail_preload), swapping an already-resident expert A for a host expert B pays PCIe H2D
    // transfer time (o.bytes / r_swap) and only pays off when the expected decode hit-rate gain over
    // kExpertSwapAmortizeRounds exceeds that transfer cost. Unbiased `expert_obj_share` is still used by the
    // DP curve pricer below so predicted decode latency remains exact.
    const HardwareSpeeds hysteresis_fallback = HardwareSpeeds::conservative_defaults();
    const HardwareSpeeds& hsp = (req.speeds && req.speeds->valid()) ? *req.speeds : hysteresis_fallback;
    const double h_r_h2d = std::max(hsp.pcie_h2d_bytes_per_ms, 1.0);
    const double h_r_pg =
        std::max(hsp.decode_copy_bytes_per_ms > 0.0 ? hsp.decode_copy_bytes_per_ms : hsp.stage_bytes_per_ms, 1.0);
    const double h_r_cold =
        std::max({hsp.cpu_cold_bytes_per_ms, hsp.host_read_bytes_per_ms, hsp.pcie_mapped_bytes_per_ms, h_r_h2d, 1.0});
    constexpr double kExpertSwapAmortizeRounds = 64.0;
    std::unordered_map<int, int> layer_topk_est;
    for (size_t s = 0; s < m.steps.size(); ++s) {
      const int pl = m.steps[s].physical_layer;
      if (pl < 0 || layer_topk_est.count(pl)) continue;
      const StepWorkEstimate w = req.estimate_step_work ? req.estimate_step_work(m, int(s), dec_rows, active_ctx)
                                                        : estimate_manifest_step_work(m, int(s), active_ctx, nullptr);
      layer_topk_est[pl] = std::max(w.moe_top_k, 1);
    }
    auto expert_sort_score = [&](const ResourceObject& o) -> double {
      double s = expert_obj_share(o);
      if (!req.state.prev_decode_resident_keys.empty()) {
        const uint64_t k = object_key_of(o);
        if (req.state.prev_decode_resident_keys.count(k) != 0) {
          const bool is_pg = req.state.host_tiers_fixed && req.state.fixed_host_pageable_keys.count(k) != 0;
          const double swap_ms = double(o.bytes) / (is_pg ? h_r_pg : h_r_h2d);
          const int visits = std::max(1, phys_visit_count[o.owner.index]);
          const int topk = layer_topk_est.count(o.owner.index) ? layer_topk_est[o.owner.index] : 8;
          const double cold_round_ms =
              double(visits) * double(topk) * double(dec_rows) * (double(o.bytes) / h_r_cold);
          if (cold_round_ms > 1e-9) {
            s += swap_ms / (kExpertSwapAmortizeRounds * cold_round_ms);
          }
        }
      }
      return s;
    };
    for (auto& [p, vec] : layer_expert_groups) {
      std::sort(vec.begin(), vec.end(), [&](int a, int b) {
        if (any_heat_signal) {
          const double sa = expert_sort_score(m.objects[size_t(a)]);
          const double sb = expert_sort_score(m.objects[size_t(b)]);
          if (std::fabs(sa - sb) > 1e-12 * std::max({1.0, sa, sb})) return sa > sb;
        }
        if (m.objects[size_t(a)].expert_first != m.objects[size_t(b)].expert_first)
          return m.objects[size_t(a)].expert_first < m.objects[size_t(b)].expert_first;
        return a < b;
      });
    }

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

      WalkResult base_wr;
      if (check_fit(wp, &base_wr)) {
        const uint64_t gran =
            wopt.vmm.has_value() ? wopt.vmm->granule_bytes : std::max<uint64_t>(wopt.held_granule_bytes, 1);
        auto ceil_g = [&](uint64_t b) { return b > 0 ? ((b + gran - 1) / gran) * gran : 0ull; };
        uint64_t cur_pool = 0;
        for (const ResourceObject& o : m.objects) {
          if (wp.keep[size_t(o.id)] == Keep::resident && o.bytes > 0 && is_weight_kind(o.kind)) {
            cur_pool = ((cur_pool + 255ull) & ~255ull) + o.bytes;
          }
        }
        const uint64_t base_dev = base_wr.held_peak_bytes > 0 ? base_wr.held_peak_bytes : base_wr.arena_peak_bytes;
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

        std::unordered_map<int, StepWorkEstimate> layer_work_meta;
        for (size_t s = 0; s < m.steps.size(); ++s) {
          const int pl = m.steps[s].physical_layer;
          if (pl < 0 || layer_work_meta.count(pl)) continue;
          layer_work_meta[pl] = req.estimate_step_work ? req.estimate_step_work(m, int(s), dec_rows, active_ctx)
                                                       : estimate_manifest_step_work(m, int(s), active_ctx, nullptr);
        }

        std::vector<KnapsackGroup> dp_groups;
        dp_groups.reserve(dense_ids.size() + head_ids.size() + drafter_ids.size() + embed_ids.size() +
                          layer_expert_groups.size());

        // 1. Dense layer weights (read 100% on every visit -> visits * bytes * per_byte_save).
        for (int id : dense_ids) {
          if (wp.keep[size_t(id)] == Keep::resident) continue;
          const ResourceObject& o = m.objects[size_t(id)];
          const int v = std::max(1, phys_visit_count[o.owner.index]);
          const double gain = double(v) * double(o.bytes) * per_byte_save;
          dp_groups.push_back(build_binary_knapsack_group(id, {id}, {o.bytes}, gain));
        }
        // 2. Output head weights (read on target logits + each autoregressive draft step in speculative rounds).
        const double spec_reads = req.work.speculation ? double(std::max(dec_rows, 1)) : 1.0;
        for (int id : head_ids) {
          if (wp.keep[size_t(id)] == Keep::resident) continue;
          const ResourceObject& o = m.objects[size_t(id)];
          const double gain = spec_reads * double(o.bytes) * per_byte_save;
          dp_groups.push_back(build_binary_knapsack_group(id, {id}, {o.bytes}, gain));
        }
        // 3. Drafter weights (P11: competes dynamically against experts & KV! Read 1 context + draft_steps times/round).
        for (int id : drafter_ids) {
          if (wp.keep[size_t(id)] == Keep::resident) continue;
          const ResourceObject& o = m.objects[size_t(id)];
          const double gain = req.work.speculation ? (spec_reads * double(o.bytes) * per_byte_save) : 0.0;
          dp_groups.push_back(build_binary_knapsack_group(id, {id}, {o.bytes}, gain));
        }
        // 4. Embedding table (1-row lookup per token: tiny read bytes -> naturally dead last in DP!).
        for (int id : embed_ids) {
          if (wp.keep[size_t(id)] == Keep::resident) continue;
          const ResourceObject& o = m.objects[size_t(id)];
          const uint64_t row_read = std::min<uint64_t>(o.bytes, uint64_t(dec_rows) * 4096ull);
          const double gain = double(row_read) * per_byte_save;
          dp_groups.push_back(build_binary_knapsack_group(id, {id}, {o.bytes}, gain));
        }
        // 5. MoE layers: exact probabilistic expectation f_l(m) = E[T_l(D_l, T_l, R)] as Multiple-Choice groups!
        for (const auto& [p, vec] : layer_expert_groups) {
          MoeLayerCurveInput lc;
          lc.physical_layer = p;
          lc.visits = std::max(1, phys_visit_count[p]);
          lc.allow_cpu_compute = req.work.allow_host_compute;
          lc.force_cpu_compute = req.work.force_host_compute;
          if (auto wit = layer_work_meta.find(p); wit != layer_work_meta.end()) {
            lc.top_k = std::max(wit->second.moe_top_k, 1);
            lc.hidden = wit->second.moe_hidden;
            lc.flops_per_route = wit->second.moe_flops_per_route;
          }
          if (lc.flops_per_route <= 0.0 && !vec.empty()) {
            double total_full = 0.0, total_read = 0.0;
            for (const auto& st : m.steps) {
              if (st.physical_layer != p) continue;
              for (const auto& u : st.uses) {
                if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
                if (m.objects[size_t(u.object)].kind != ObjectKind::expert_group) continue;
                total_full += double(u.bytes);
                total_read += double(u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
              }
              break;
            }
            if (total_full > 0.0 && total_read > 0.0 && total_read < total_full * 0.99) {
              const int tot_e = std::max(layer_total_experts[p], 1);
              lc.top_k = std::clamp(int(std::llround((total_read / total_full) * double(tot_e) / double(dec_rows))), 1,
                                    tot_e);
            }
          }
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
            dp_groups.push_back(build_moe_knapsack_group(lc, dec_rows, dp_sp));
          }
        }

        // Solve unified 1D Multiple-Choice Knapsack DP (< 0.4 ms) + exact residual sub-bucket polish!
        cand.dp_result = solve_steady_knapsack_dp(dp_groups, avail_pool_bytes);

        struct PromotedItem {
          int obj_id = -1;
          double marginal_density = 0.0;
        };
        std::vector<PromotedItem> promoted;
        for (size_t gi = 0; gi < dp_groups.size(); ++gi) {
          const auto& grp = dp_groups[gi];
          const int m_pick = cand.dp_result.chosen_prefix[gi];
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

        WalkPlan trial = wp;
        for (const auto& pi : promoted) trial.keep[size_t(pi.obj_id)] = Keep::resident;
        if (check_fit(trial, nullptr)) {
          wp = std::move(trial);
          for (const auto& pi : promoted) locs[size_t(pi.obj_id)] = ObjectLocation::resident;
        } else {
          std::sort(promoted.begin(), promoted.end(), [](const PromotedItem& a, const PromotedItem& b) {
            if (std::fabs(a.marginal_density - b.marginal_density) > 1e-18)
              return a.marginal_density > b.marginal_density;
            return a.obj_id < b.obj_id;
          });
          size_t lo = 0, hi = promoted.size();
          while (lo < hi) {
            const size_t mid = lo + (hi - lo + 1) / 2;
            WalkPlan bt = wp;
            for (size_t k = 0; k < mid; ++k) bt.keep[size_t(promoted[k].obj_id)] = Keep::resident;
            if (check_fit(bt, nullptr)) lo = mid;
            else hi = mid - 1;
          }
          for (size_t k = 0; k < lo; ++k) {
            wp.keep[size_t(promoted[k].obj_id)] = Keep::resident;
            locs[size_t(promoted[k].obj_id)] = ObjectLocation::resident;
          }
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

    // Decide cold expert execution target per physical layer using the multi-strategy cold-expert roofline (P5/P6):
    // compares GPU zero-copy mapped read (B1), GPU side-stream Gather (B2), post-router CPU overlap (A, bounded by
    // BOTH CPU DRAM bandwidth and CPU SIMD FLOP ceiling + mailbox handoff/wake floor), and M4 hybrid DDR-contention
    // split (C). Gate 4 invariance: auto selection requires speeds->cpu_cold_bit_exact_with_gpu AND winning at R=1
    // without regressing at dec_rows, never comparing raw DMA against solo R=1 CPU throughput.
    std::unordered_map<int, bool> layer_use_cpu_cold;
    if (req.work.force_host_compute) {
      for (const ResourceObject& o : m.objects) {
        if (o.kind == ObjectKind::expert_group && wp.keep[size_t(o.id)] != Keep::resident) {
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
        uint64_t cold_exp_bytes = 0;
        uint64_t hot_exp_bytes = 0;
        double cold_share_sum = 0.0;
        double hot_share_sum = 0.0;
        int cold_exp_count = 0;
        int hot_exp_count = 0;
        for (const auto& u : m.steps[s].uses) {
          if (u.object < 0 || size_t(u.object) >= wp.keep.size()) continue;
          const ResourceObject& o = m.objects[size_t(u.object)];
          if (o.kind != ObjectKind::expert_group) continue;
          uint64_t b = u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes;
          const int ec = std::max<int>(int(o.expert_count), 1);
          const double sh = (o.owner.kind == OwnerKind::layer && layer_total_experts[o.owner.index] > 0)
                                ? (any_heat_signal ? expert_obj_share(o)
                                                   : (double(ec) / double(layer_total_experts[o.owner.index])))
                                : 0.0;
          if (wp.keep[size_t(u.object)] == Keep::host_read) {
            exp_layer = o.owner.index;
            cold_exp_bytes += b;
            cold_share_sum += sh;
            cold_exp_count += ec;
          } else if (wp.keep[size_t(u.object)] == Keep::resident) {
            hot_exp_bytes += b;
            hot_share_sum += sh;
            hot_exp_count += ec;
          }
        }
        if (exp_layer < 0 || cold_exp_bytes == 0) continue;
        const StepWorkEstimate w1 = req.estimate_step_work ? req.estimate_step_work(m, int(s), 1, active_ctx)
                                                           : estimate_manifest_step_work(m, int(s), active_ctx, nullptr);
        const double tot_share = std::max(cold_share_sum + hot_share_sum, 1e-9);
        const double cold_frac = std::clamp(cold_share_sum / tot_share, 0.0, 1.0);
        const double hot_frac = 1.0 - cold_frac;
        const double scale_1row = 1.0 / double(std::max(dec_rows, 1));
        const double cold_b_1 = std::max(1.0, double(cold_exp_bytes) * scale_1row);
        const double hot_b_1 = double(hot_exp_bytes) * scale_1row;
        const double one_exp_b =
            w1.moe_expert_bytes_one > 0.0
                ? w1.moe_expert_bytes_one
                : (cold_exp_count > 0 ? double(cold_exp_bytes) / double(cold_exp_count) : cold_b_1);
        const double top_k = double(std::max(w1.moe_top_k, 1));
        const double cold_routes_1 = cold_frac * top_k;
        const double hot_routes_1 = hot_frac * top_k;
        const double cold_flops_1 = cold_routes_1 * w1.moe_flops_per_route;
        const double hot_flops_1 = hot_routes_1 * w1.moe_flops_per_route;
        const double hot_gpu_1 = std::max(hot_b_1 / hbm_rate, hot_flops_1 / gemm_r1);
        const uint64_t handoff_1 =
            (w1.moe_hidden > 0) ? uint64_t(std::llround(2.0 * std::min(1.0, cold_routes_1) * double(w1.moe_hidden) * 2.0))
                                : 4096ull;
        const double exp_cold_1 = (one_exp_b > 0.0) ? (cold_b_1 / one_exp_b) : cold_routes_1;
        const ColdMoeCost c1 = req.speeds->price_cold_moe_ms(
            1, hot_gpu_1, cold_b_1, cold_flops_1, exp_cold_1, handoff_1, /*allow_cpu_compute=*/true);
        const double best_gpu_1 = std::min(c1.gpu_mapped_ms, c1.gpu_gather_ms);
        // Paged ComputeTarget::cpu hands 100% of the layer's cold experts to HybridPool (Strategy A: cpu_overlap_ms),
        // not a concurrent 50/50 DDR split (Strategy C). Price the strategy actually executed.
        const double best_cpu_1 = c1.cpu_overlap_ms;
        layer_gpu_r1_ms[exp_layer] += best_gpu_1;
        layer_cpu_r1_ms[exp_layer] += best_cpu_1;

        if (dec_rows > 1) {
          const double cold_routes_n = double(dec_rows) * cold_frac * top_k;
          const double hot_routes_n = double(dec_rows) * hot_frac * top_k;
          const double cold_flops_n = cold_routes_n * w1.moe_flops_per_route;
          const double hot_flops_n = hot_routes_n * w1.moe_flops_per_route;
          const double hot_gpu_n = std::max(double(hot_exp_bytes) / hbm_rate, hot_flops_n / gemm_rn);
          const uint64_t handoff_n =
              (w1.moe_hidden > 0)
                  ? uint64_t(std::llround(2.0 * std::min(double(dec_rows), cold_routes_n) * double(w1.moe_hidden) * 2.0))
                  : uint64_t(dec_rows) * 4096ull;
          const double exp_cold_n = (one_exp_b > 0.0) ? (double(cold_exp_bytes) / one_exp_b) : cold_routes_n;
          const ColdMoeCost cn = req.speeds->price_cold_moe_ms(
              dec_rows, hot_gpu_n, double(cold_exp_bytes), cold_flops_n, exp_cold_n, handoff_n,
              /*allow_cpu_compute=*/true);
          layer_gpu_rn_ms[exp_layer] += std::min(cn.gpu_mapped_ms, cn.gpu_gather_ms);
          layer_cpu_rn_ms[exp_layer] += cn.cpu_overlap_ms;
        }
      }
      for (const auto& [p, gpu1] : layer_gpu_r1_ms) {
        bool wins = (layer_cpu_r1_ms[p] < gpu1);
        if (wins && dec_rows > 1 && layer_gpu_rn_ms.count(p)) {
          wins = (layer_cpu_rn_ms[p] <= layer_gpu_rn_ms[p] * 1.02);
        }
        layer_use_cpu_cold[p] = wins;
      }
    }

    wp.compute_target.assign(N, FLYX_RES_COMPUTE_GPU);
    wp.host_pageable.assign(N, 0);
    wp.host_tier.assign(N, int8_t(FLYX_RES_HOST_NONE));
    for (const ResourceObject& o : m.objects) {
      const size_t id = size_t(o.id);
      if (o.kind == ObjectKind::expert_group && wp.keep[id] != Keep::resident) {
        const auto it = layer_use_cpu_cold.find(o.owner.index);
        const bool use_cpu = (it != layer_use_cpu_cold.end()) && it->second;
        locs[id] = use_cpu ? ObjectLocation::host_compute : ObjectLocation::host_read;
      }
      wp.compute_target[id] = uint8_t(interfaces::compute_target_of(locs[id]));
      if (wp.keep[id] == Keep::host_read || wp.keep[id] == Keep::streamed) {
        wp.host_tier[id] = int8_t(FLYX_RES_HOST_PINNED);
      } else {
        wp.host_tier[id] = int8_t(FLYX_RES_HOST_NONE);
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
    constexpr double kKvPinAmortizeRounds = 256.0;
    constexpr double kKvHostGatherCallbackMs = 0.005;
    constexpr double kExpertPageableLaunchMs = 0.015;

    // First-principles profitability filter: if pinning a full max_ctx indexed kv_exact plane has net-negative
    // wall-clock value over kKvPinAmortizeRounds due to OS/WDDM VMM granule churn (e.g. 512K-1M on WDDM),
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
        const double granules = double(HostTierAllocator::round_up_granule(o.bytes, gran_host) / gran_host);
        const double pin_amort_ms = (granules * vmm_cycle_ms_per_g) / kKvPinAmortizeRounds;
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

    if (home_b.pinned_bytes > 0) {
      WalkResult pin_check = walk(m, wp, wopt);
      if (pin_check.valid && pin_check.host_peak_bytes > home_b.pinned_bytes) {
        DecodeTierRequest dreq;
        dreq.num_objects = m.objects.size();
        dreq.pinned_budget_bytes = home_b.pinned_bytes;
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
        std::unordered_map<int, uint64_t> layer_total_expert_bytes;
        for (const ResourceObject& o : m.objects) {
          if (o.kind == ObjectKind::expert_group && o.bytes > 0) {
            layer_total_expert_bytes[o.owner.index] += o.bytes;
          }
          const size_t id = size_t(o.id);
          if (o.bytes == 0 || wp.keep[id] != Keep::host_read || wp.host_pageable[id] != 0) continue;

          if (o.kind == ObjectKind::expert_group) {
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
            candidate_host_logical += o.bytes;
            const double plane_b_per_tok = double(o.bytes) / double(std::max<int64_t>(kv_cap_tokens, 1));
            const double sel_bytes = double(sel_tokens_one) * plane_b_per_tok * double(dec_rows);
            const double raw_benefit_ms = sel_bytes / r_stage_host + kKvHostGatherCallbackMs;
            const double granules = double(HostTierAllocator::round_up_granule(o.bytes, gran_host) / gran_host);
            const double pin_amort_ms =
                (vmm_cycle_ms_per_g > 0.0) ? ((granules * vmm_cycle_ms_per_g) / kKvPinAmortizeRounds) : 0.0;
            HostTierCandidate c;
            c.id = o.id;
            c.logical_bytes = o.bytes;
            c.aligned_granule_bytes = HostTierAllocator::round_up_granule(o.bytes, dreq.granule_bytes);
            c.access_bytes_per_pass = uint64_t(std::llround(sel_bytes));
            c.pinned_benefit_ms = std::max(1e-9, raw_benefit_ms - pin_amort_ms);
            c.arena_group = -1;  // contiguous KV plane (outside per-layer packed expert arenas)
            c.tie_key = o.owner.index;
            dreq.candidates.push_back(c);
          }
        }
        for (const auto& [pl, total_b] : layer_total_expert_bytes) {
          dreq.arena_group_max_bytes.push_back({pl, total_b});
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
            locs[size_t(c.id)] = ObjectLocation::host_read;
            wp.compute_target[size_t(c.id)] = FLYX_RES_COMPUTE_GPU_HOST_READ;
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

    // When host RAM and pinned budgets comfortably hold all model weights alongside decode's non-weight host state
    // (32K-256K contexts), keep host copies for decode-resident movable weights (`keep_host_for_streaming`) instead of
    // tearing down 10+ GiB of host backing in phase=1 only to D2H-evict them back on the next prefill. Under tight
    // host RAM/pinned budgets (384K-1M), stay `single_copy` so resident weights release host backing for host KV.
    WalkResult wr;
    bool have_wr = false;
    if (req.state.host_tiers_fixed && home_b.pinned_bytes > 0) {
      WalkPlan wp_keep = wp;
      wp_keep.moves_off_device_in_other_phase.assign(N, 0);
      bool any_flipped = false;
      for (const ResourceObject& o : m.objects) {
        const size_t id = size_t(o.id);
        if (!is_weight_kind(o.kind) || wp_keep.keep[id] != Keep::resident) continue;
        if (req.state.session_resident_keys.count(object_key_of(o)) != 0) continue;
        const bool is_pg = (req.state.fixed_host_pageable_keys.count(object_key_of(o)) != 0);
        wp_keep.ownership[id] = OwnershipPolicy::keep_host_for_streaming;
        wp_keep.moves_off_device_in_other_phase[id] = 1;
        wp_keep.host_pageable[id] = is_pg ? 1 : 0;
        wp_keep.host_tier[id] = is_pg ? int8_t(FLYX_RES_HOST_PAGEABLE) : int8_t(FLYX_RES_HOST_PINNED);
        any_flipped = true;
      }
      if (any_flipped) {
        WalkResult wr_keep = walk(m, wp_keep, wopt);
        const uint64_t keep_ram = wr_keep.host_peak_bytes + wr_keep.pageable_bytes;
        const bool pinned_ok = wr_keep.host_peak_bytes <= home_b.pinned_bytes;
        const bool ram_ok = (home_b.ram_bytes == 0) || (keep_ram <= home_b.ram_bytes);
        if (wr_keep.valid && pinned_ok && ram_ok) {
          wp = std::move(wp_keep);
          wr = std::move(wr_keep);
          have_wr = true;
        }
      }
    }
    if (!have_wr) wr = walk(m, wp, wopt);
    if (!wr.valid) {
      cand.plan.error = wr.error ? wr.error : "UnifiedPlanner::solve_steady_layout: decode walk invalid";
      return cand;
    }

    cand.plan.ok = true;
    cand.plan.is_steady_home = true;
    cand.plan.kv_indexed = use_indexed;
    cand.plan.phase = 1;
    cand.plan.shape = {dec_rows, ManifestOrder::pass_by_pass, 0, dec_rows};
    cand.plan.walk_plan = wp;
    cand.plan.walk_result = wr;
    cand.plan.manifest = m_ptr;
    cand.plan.manifest_req = dec_req;
    cand.plan.walk_arena_mask = wopt.stream_arena_kind_mask;
    cand.plan.walk_include_lent = wopt.include_lent_in_arena;
    cand.plan.walk_granule_bytes = wopt.held_granule_bytes;
    cand.plan.object_locations = locs;
    cand.plan.layers = summarize_layers(m, wp, locs, req.expert_heat);
    populate_key_sets(m, wp, &cand.plan);
    cand.plan.held_peak_bytes = wr.held_peak_bytes > 0 ? wr.held_peak_bytes : wr.arena_peak_bytes;
    cand.plan.layout_hash =
        compute_plan_layout_hash(m, wp, cand.plan.shape, cand.plan.phase, req.state.active_classes_mask, use_indexed);

    // Price steady decode round latency accurately (separating GPU HBM, PCIe pinned/pageable gather, and CPU
    // host_compute with exact cold FLOP deduction, activation handoff bytes, and measured KV index scan floor).
    if (req.speeds && req.speeds->valid()) {
      double step_sum = 0.0;
      for (size_t s = 0; s < m.steps.size(); ++s) {
        StepWorkEstimate w = req.estimate_step_work ? req.estimate_step_work(m, int(s), dec_rows, active_ctx)
                                                    : estimate_manifest_step_work(m, int(s), active_ctx, nullptr);
        uint64_t cpu_cold_bytes = 0;
        uint64_t pcie_weight_bytes = 0;
        uint64_t pcie_kv_pinned_bytes = 0;
        uint64_t pcie_kv_pageable_bytes = 0;
        bool step_has_pageable_kv = false;
        double cpu_cold_share = 0.0;
        double pcie_cold_share = 0.0;
        double total_moe_share = 0.0;
        for (const auto& u : m.steps[s].uses) {
          if (u.object < 0 || size_t(u.object) >= wp.keep.size()) continue;
          const ResourceObject& obj = m.objects[size_t(u.object)];
          const ObjectKind kind = obj.kind;
          double obj_sh = 0.0;
          if (kind == ObjectKind::expert_group && obj.owner.kind == OwnerKind::layer &&
              layer_total_experts[obj.owner.index] > 0) {
            obj_sh = any_heat_signal
                         ? expert_obj_share(obj)
                         : (double(std::max<uint32_t>(obj.expert_count, 1)) / double(layer_total_experts[obj.owner.index]));
            total_moe_share += obj_sh;
          }
          if (wp.keep[size_t(u.object)] != Keep::host_read) continue;
          uint64_t b = u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes;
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
          } else {
            pcie_weight_bytes += b;
            pcie_cold_share += obj_sh;
          }
        }
        w.weight_read_bytes = std::max(0.0, w.weight_read_bytes - double(cpu_cold_bytes + pcie_weight_bytes));
        w.kv_read_bytes = std::max(0.0, w.kv_read_bytes - double(pcie_kv_pinned_bytes + pcie_kv_pageable_bytes));
        if (cpu_cold_bytes > 0) {
          w.cold_weight_bytes += double(cpu_cold_bytes);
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
        step_sum += req.speeds->price_host_read_ms(pcie_kv_pinned_bytes + pcie_kv_pageable_bytes);
        if (pcie_kv_pageable_bytes > 0) {
          step_sum += double(pcie_kv_pageable_bytes) / r_stage_host;
        }
        if (step_has_pageable_kv) {
          step_sum += kKvHostGatherCallbackMs;
        }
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
    return cand;
  };

  const interfaces::KvIndexerSpec top_idx_spec = req.work.kv_indexer.value_or(interfaces::KvIndexerSpec{});
  const bool force_exact = req.work.force_kv_indexed.has_value() && !*req.work.force_kv_indexed;
  const bool force_indexed = req.work.kv_draft && req.work.force_kv_indexed.has_value() && *req.work.force_kv_indexed;
  const bool can_indexed = req.work.kv_draft && !force_exact;

  SteadyCandidate winner;
  if (force_indexed) {
    winner = solve_candidate(/*use_indexed=*/true);
    if (!winner.plan.ok) winner = solve_candidate(/*use_indexed=*/false);
  } else {
    SteadyCandidate exact = solve_candidate(/*use_indexed=*/false);
    // Dual Shadow Price lambda(V) trigger (zero magic thresholds, fully indexer-agnostic via KvIndexerSpec):
    // Evaluate Indexed whenever Exact failed/spilled KV, Indexed is already active, or the VRAM freed by switching
    // global KV to compressed draft (valued at the DP dual shadow price lambda(V)!) plus HBM KV scan time exceeds
    // the KV indexer's fixed scan floor.
    const uint64_t kv_vram_freed =
        (exact.global_kv_bytes > exact.global_draft_bytes) ? (exact.global_kv_bytes - exact.global_draft_bytes) : 0ull;
    const double shadow_vram_gain_ms =
        (kv_vram_freed > 0 && exact.dp_result.ok)
            ? (exact.dp_result.shadow_price_ms_per_byte(kv_vram_freed) * double(kv_vram_freed))
            : 0.0;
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
    const bool eval_indexed =
        can_indexed && (!exact.plan.ok || exact.any_kv_demoted || req.state.active_kv_indexed ||
                        (active_ctx >= min_quality_ctx &&
                         (shadow_vram_gain_ms + exact_kv_hbm_ms > index_scan_floor_ms)));
    if (!eval_indexed) {
      winner = std::move(exact);
    } else {
      SteadyCandidate indexed = solve_candidate(/*use_indexed=*/true);
      auto indexed_fits_host = [&](const UnifiedPlan& p) {
        if (!p.ok) return false;
        if (home_b.pinned_bytes > 0 && p.walk_result.host_peak_bytes > home_b.pinned_bytes) return false;
        const uint64_t ram = p.walk_result.host_peak_bytes + p.walk_result.private_pageable_bytes;
        if (home_b.ram_bytes > 0 && ram > home_b.ram_bytes) return false;
        return true;
      };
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
        if (req.state.active_phase == 1 && pick_indexed != req.state.active_kv_indexed) {
          const uint64_t live_kv_bytes = std::min(kv_vram_freed, exact.global_kv_active_read_bytes);
          const uint64_t gran =
              (req.speeds->vmm && req.speeds->vmm->granule_bytes > 0) ? req.speeds->vmm->granule_bytes : (2ull << 20);
          TransitionBytes tr{};
          tr.h2d_pinned_bytes = live_kv_bytes;
          tr.d2h_bytes = live_kv_bytes;
          tr.vmm_granules = (live_kv_bytes > 0 && gran > 0) ? ((live_kv_bytes + gran - 1) / gran) : 0;
          const double switch_ms = req.speeds->price_transition_ms(tr);
          const double gain_per_round_ms = std::fabs(exact.plan.exec_ms - indexed.plan.exec_ms);
          constexpr double kSwitchAmortizeRounds = 64.0;
          if (gain_per_round_ms * kSwitchAmortizeRounds <= switch_ms) {
            pick_indexed = req.state.active_kv_indexed;
          }
        }
        winner = pick_indexed ? std::move(indexed) : std::move(exact);
      } else {
        winner = std::move(exact);
      }
    }
  }

  if (!winner.plan.ok) return winner.plan;
  if (use_cache) {
    home_cache_[ckey] = winner.plan;
    const uint64_t settled_res_hash =
        winner.plan.resident_keys.empty() ? 0ull : hash_key_set(winner.plan.resident_keys);
    if (ckey.prev_kv_indexed != winner.plan.kv_indexed || ckey.prev_decode_resident_hash != settled_res_hash) {
      HomeCacheKey settled = ckey;
      settled.prev_kv_indexed = winner.plan.kv_indexed;
      settled.prev_decode_resident_hash = settled_res_hash;
      home_cache_[settled] = winner.plan;
    }
  }
  return winner.plan;
}

UnifiedPlan UnifiedPlanner::plan(const PlanRequest& req) {
  UnifiedPlan out;
  if (!req.build_manifest) {
    out.error = "UnifiedPlanner::plan: missing build_manifest callback";
    return out;
  }
  const int rows = std::max(req.work.rows, 1);
  const int64_t post_ctx = req.work.post_ctx();

  // Step 1: Canonical steady-state decode target R_home(post_ctx) — no output-length horizon guessing!
  UnifiedPlan r_home = solve_steady_layout(req, post_ctx);
  if (!r_home.ok) return r_home;

  // Step 2: Fast path for steady decode rounds (tokens #2..#256): microsecond cache hit when layout == R_home.
  if (req.work.is_decode_round && !req.hand_plan_override) {
    if (req.state.active_phase == 1 && req.state.active_layout_hash == r_home.layout_hash) {
      r_home.cache_hit = true;
      r_home.move_in_ms = 0.0;
      r_home.move_home_ms = 0.0;
      return r_home;
    }
    // Round #1 right after a wide pass (e.g. 32K prefill -> decode): transition delta P_32k -> R_home.
    r_home.cache_hit = false;
    if (req.speeds) {
      const ManifestRequest dec_req = make_manifest_request(req, rows, /*is_decode=*/true, ManifestOrder::pass_by_pass,
                                                            0, rows, post_ctx, r_home.kv_indexed);
      const ResourceManifest dm = req.build_manifest(dec_req);
      r_home.move_in_ms = estimate_transition_ms(req.state.current_layers, r_home.layers, dm, *req.speeds);
      r_home.total_cost_ms = r_home.move_in_ms + r_home.exec_ms;
    }
    return r_home;
  }

  // Step 3: Explicit hand plan override (--resource-plan-file or --shape-* converted to HandPlan).
  if (req.hand_plan_override) {
    const HandPlan& hp = *req.hand_plan_override;
    const int eff_pass = (hp.shape.pass_rows > 0 && hp.shape.pass_rows < rows) ? hp.shape.pass_rows : rows;
    const ManifestOrder eff_order = hp.shape.order;
    const int eff_sub = (eff_order == ManifestOrder::layer_by_layer && hp.shape.sub_rows > 0 && hp.shape.sub_rows < eff_pass)
                            ? hp.shape.sub_rows
                            : 0;
    const ManifestRequest mr = make_manifest_request(req, eff_pass, /*is_decode=*/false, eff_order, eff_sub, eff_pass,
                                                     std::max<int64_t>(req.work.max_ctx, post_ctx));
    const ResourceManifest m = req.build_manifest(mr);
    if (m.objects.empty()) {
      out.error = "UnifiedPlanner::plan: empty manifest for hand plan";
      return out;
    }
    WalkPlan wp = floor_plan(m);
    std::string why;
    if (!build_hand_plan_walk(hp, m, &wp, &why)) {
      out.error = why;
      return out;
    }
    apply_pinned_object_keys(m, r_home.host_read_keys, &wp);

    WalkOptions wopt;
    wopt.vmm = req.state.vmm_cost;
    wopt.held_granule_bytes =
        (req.state.vmm_cost && req.state.vmm_cost->granule_bytes > 0) ? req.state.vmm_cost->granule_bytes
                                                                      : req.state.held_granule_bytes;
    wopt.stream_arena_kind_mask = req.state.active_classes_mask;
    wopt.include_workspace_in_arena = true;
    wopt.include_lent_in_arena = req.state.include_lent_in_arena;
    WalkResult wr = walk(m, wp, wopt);
    if (!wr.valid) {
      out.error = wr.error ? wr.error : "hand plan walk failed";
      return out;
    }
    PrefillBudgets b = req.state.budgets;
    if (req.budget_for_shape) {
      if (auto sb = req.budget_for_shape(hp.shape)) b = *sb;
    }
    if (!check_hand_plan_fit(wr, m, b, &why)) {
      out.error = why;
      return out;
    }

    out.ok = true;
    out.phase = 0;
    out.shape = {rows, eff_order, eff_sub, eff_pass};
    out.walk_plan = wp;
    out.walk_result = wr;
    out.hand_plan = hp;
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
    return out;
  }

  // Step 4: Wide batch (prefill / continuation / chunked prefill):
  //   min [ move(state.current -> P) + exec(P, work) + move(P -> R_home(post_ctx)) ]
  const uint64_t speeds_ver = req.speeds ? req.speeds->version : 0;
  WideCacheKey wkey;
  wkey.rows = rows;
  wkey.pos_bucket = ctx_bucket_of(std::max<int64_t>(req.work.pos_begin, 0));
  wkey.max_ctx = std::max<int64_t>(req.work.max_ctx, post_ctx);
  wkey.home_hash = r_home.layout_hash;
  wkey.speeds_version = speeds_ver;
  wkey.active_classes_mask = req.state.active_classes_mask;
  wkey.kv_fp8 = req.work.kv_fp8;
  wkey.kv_draft = req.work.kv_draft;
  wkey.speculation = req.work.speculation;
  wkey.expert_group_size = req.work.expert_group_size > 0 ? req.work.expert_group_size : 8;

  if (auto it = wide_cache_.find(wkey); it != wide_cache_.end() && req.candidate_shapes.empty()) {
    const WideCacheEntry& entry = it->second;
    PrefillBudgets live_b = req.state.budgets;
    if (req.budget_for_shape) {
      if (auto sb = req.budget_for_shape(entry.plan.shape)) live_b = *sb;
    }
    const bool dev_ok = (live_b.device_bytes == 0 || entry.plan.held_peak_bytes <= live_b.device_bytes);
    const bool pin_ok = (live_b.pinned_bytes == 0 || entry.plan.walk_result.host_peak_bytes <= live_b.pinned_bytes);
    const bool ram_ok = (live_b.ram_bytes == 0 || entry.private_ram_bytes <= live_b.ram_bytes);
    const bool dev_grew_big =
        (entry.solved_budgets.device_bytes > 0 && live_b.device_bytes > entry.solved_budgets.device_bytes + (512ull << 20));
    if (dev_ok && pin_ok && ram_ok && !dev_grew_big) {
      ++wide_cache_hits_;
      UnifiedPlan cached = entry.plan;
      cached.cache_hit = true;
      return cached;
    }
  }
  ++wide_cache_misses_;
  auto store_wide_cache = [&](const UnifiedPlan& p, uint64_t priv_ram) {
    PrefillBudgets solved_b = req.state.budgets;
    if (req.budget_for_shape) {
      if (auto sb = req.budget_for_shape(p.shape)) solved_b = *sb;
    }
    wide_cache_[wkey] = WideCacheEntry{p, solved_b, priv_ram};
  };

  if (!req.speeds || !req.speeds->valid()) {
    out.error = "UnifiedPlanner::plan: HardwareSpeeds not initialized (run probe_lite first)";
    return out;
  }

  // Candidate 0 (Stay at R_home): run pass_by_pass keeping R_home's resident weights on GPU (trimming only the
  // minimum lowest-priority cold weight objects if prefill workspace slightly exceeds device_bytes) with host_read
  // pinned cold weights and streamed transient activations/KV. On short prompts and multi-turn continuations
  // (e.g. 14..256 tokens) this avoids evicting & streaming the whole model, cutting TTFT by 10-30x with 0 VMM ops.
  // When R_home leaves ample VRAM headroom on a long prompt (e.g. a small 100%-resident model), widen stay_pass up to
  // 4096 rows (zero-trim only) so prefill saturates tensor cores without dozens of narrow passes.
  UnifiedPlan stay_home_cand;
  double stay_trimmed_frac = 0.0;
  auto eval_stay_home = [&](int stay_pass, bool allow_trim) -> bool {
    const ManifestRequest smr = make_manifest_request(req, stay_pass, /*is_decode=*/false,
                                                      ManifestOrder::pass_by_pass, 0, stay_pass,
                                                      std::max<int64_t>(req.work.max_ctx, post_ctx));
    const ResourceManifest sm = req.build_manifest(smr);
    if (sm.objects.empty()) return false;
    WalkPlan base_swp = floor_plan(sm);
    base_swp.pull_ahead = 1;
    base_swp.stage_ahead = 0;
    base_swp.host_pageable.assign(sm.objects.size(), 0);
    base_swp.ownership.assign(sm.objects.size(), OwnershipPolicy::keep_host_for_streaming);
    std::unordered_set<uint64_t> home_pageable_keys;
    if (!r_home.walk_plan.host_tier.empty()) {
      // Collect any keys r_home explicitly placed in PageablePool (768K-1M decode) so stay_home streams them
      // instead of forcing them to pinned host_read.
      const ManifestRequest hmr = make_manifest_request(req, 1, /*is_decode=*/true, ManifestOrder::pass_by_pass, 0, 1,
                                                        std::max<int64_t>(req.work.max_ctx, post_ctx),
                                                        r_home.kv_indexed);
      const ResourceManifest hm = req.build_manifest(hmr);
      for (const ResourceObject& ho : hm.objects) {
        if (ho.id >= 0 && size_t(ho.id) < r_home.walk_plan.host_tier.size() &&
            r_home.walk_plan.host_tier[size_t(ho.id)] == int8_t(FLYX_RES_HOST_PAGEABLE)) {
          home_pageable_keys.insert(object_key_of(ho));
        }
      }
    }
    bool base_any_pg = false;
    uint64_t base_res_weight_bytes = 0;
    for (const ResourceObject& o : sm.objects) {
      const size_t id = size_t(o.id);
      const uint64_t k = object_key_of(o);
      if (is_weight_kind(o.kind)) {
        const bool is_sess_res = req.state.session_resident_keys.count(k) != 0;
        const bool is_pg =
            !is_sess_res &&
            ((req.state.host_tiers_fixed && req.state.fixed_host_pageable_keys.count(k) != 0) ||
             home_pageable_keys.count(k) != 0);
        if (is_sess_res || r_home.resident_keys.count(k) != 0) {
          base_swp.keep[id] = Keep::resident;
          base_swp.ownership[id] = OwnershipPolicy::single_copy;
          base_res_weight_bytes += o.bytes;
        } else if (r_home.host_read_keys.count(k) != 0 && !is_pg) {
          base_swp.keep[id] = Keep::host_read;
          base_swp.ownership[id] = OwnershipPolicy::single_copy;
        } else {
          base_swp.keep[id] = Keep::streamed;
          base_swp.ownership[id] = OwnershipPolicy::keep_host_for_streaming;
        }
        if (is_pg && base_swp.keep[id] != Keep::host_read) {
          base_swp.host_pageable[id] = 1;
          if (base_swp.keep[id] == Keep::streamed) base_any_pg = true;
        }
      } else if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state) {
        if (r_home.resident_keys.count(k) != 0) {
          base_swp.keep[id] = Keep::resident;
          base_swp.ownership[id] = OwnershipPolicy::single_copy;
        } else if (r_home.host_read_keys.count(k) != 0) {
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

    WalkOptions swopt;
    swopt.vmm = req.state.vmm_cost;
    swopt.held_granule_bytes = (req.state.vmm_cost && req.state.vmm_cost->granule_bytes > 0)
                                   ? req.state.vmm_cost->granule_bytes
                                   : req.state.held_granule_bytes;
    swopt.stream_arena_kind_mask = req.state.active_classes_mask;
    swopt.include_workspace_in_arena = true;
    swopt.include_lent_in_arena = req.state.include_lent_in_arena;
    swopt.pack_resident_weights_in_pool = true;
    PrefillBudgets sb = req.state.budgets;
    if (req.budget_for_shape) {
      if (auto bq = req.budget_for_shape({rows, ManifestOrder::pass_by_pass, 0, stay_pass})) sb = *bq;
    }
    if (req.state.home_budgets && req.state.home_budgets->device_bytes > 0) {
      sb.device_bytes = (sb.device_bytes == 0)
                            ? req.state.home_budgets->device_bytes
                            : std::min(sb.device_bytes, req.state.home_budgets->device_bytes);
    }

    auto fits_stay = [&](const WalkResult& r) {
      const uint64_t dn = r.held_peak_bytes > 0 ? r.held_peak_bytes : r.arena_peak_bytes;
      const bool d_ok = (sb.device_bytes == 0 || dn <= sb.device_bytes);
      const bool p_ok = (sb.pinned_bytes == 0 || r.host_peak_bytes <= sb.pinned_bytes);
      return r.valid && d_ok && p_ok;
    };

    WalkPlan swp = base_swp;
    WalkResult swr = walk(sm, swp, swopt);
    bool stay_fits = fits_stay(swr);

    // R_home typically packs resident weights right up to home_budgets.device_bytes; trim only the minimum
    // lowest-priority resident weight objects needed to make room for prefill workspace + row activations.
    if (!stay_fits && allow_trim && base_res_weight_bytes > 0) {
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
        const int tot = std::max(phys_total_exp[p], 1);
        const int cnt = o.expert_count > 0 ? int(o.expert_count) : 1;
        if (req.expert_heat && req.expert_heat->has_signal(p)) {
          return req.expert_heat->heat_share(p, int(o.expert_first), cnt, tot);
        }
        if (auto it = phys_prior_sum.find(p); it != phys_prior_sum.end() && it->second > 0.0) {
          return std::max(0.0, o.prior_heat) / it->second;
        }
        return double(cnt) / double(tot);
      };
      std::sort(trim_ids.begin(), trim_ids.end(), [&](int a, int b) {
        const auto& oa = sm.objects[size_t(a)];
        const auto& ob = sm.objects[size_t(b)];
        const bool a_exp = (oa.kind == ObjectKind::expert_group);
        const bool b_exp = (ob.kind == ObjectKind::expert_group);
        if (a_exp != b_exp) return a_exp;  // trim cold expert groups before dense layer weights
        const int va = std::max(1, phys_visits[oa.owner.index]);
        const int vb = std::max(1, phys_visits[ob.owner.index]);
        const double sa = a_exp ? stay_share(oa) : 1.0;
        const double sb = b_exp ? stay_share(ob) : 1.0;
        const double da = double(va) * sa * double(1ull << 30) / double(std::max<uint64_t>(oa.bytes, 1));
        const double db = double(vb) * sb * double(1ull << 30) / double(std::max<uint64_t>(ob.bytes, 1));
        if (std::fabs(da - db) > 1e-12 * std::max({1.0, da, db})) return da < db;  // lowest heat density trimmed first
        if (oa.expert_first != ob.expert_first) return oa.expert_first > ob.expert_first;
        if (oa.owner.index != ob.owner.index) return oa.owner.index > ob.owner.index;
        return a > b;
      });

      auto build_trimmed = [&](size_t k_trim, WalkPlan* wp_out, WalkResult* wr_out, uint64_t* trimmed_bytes) -> bool {
        WalkPlan trial = base_swp;
        bool any_pg = base_any_pg;
        uint64_t tb = 0;
        for (size_t i = 0; i < k_trim && i < trim_ids.size(); ++i) {
          const int id = trim_ids[i];
          const auto& o = sm.objects[size_t(id)];
          const uint64_t key = object_key_of(o);
          tb += o.bytes;
          const bool is_pg = req.state.host_tiers_fixed && req.state.fixed_host_pageable_keys.count(key) != 0;
          if (!is_pg) {
            trial.keep[size_t(id)] = Keep::host_read;
            trial.host_pageable[size_t(id)] = 0;
          } else {
            trial.keep[size_t(id)] = Keep::streamed;
            trial.host_pageable[size_t(id)] = 1;
            any_pg = true;
          }
        }
        trial.stage_ahead = any_pg ? 2 : 0;
        WalkResult twr = walk(sm, trial, swopt);
        if (!fits_stay(twr)) return false;
        *wp_out = std::move(trial);
        *wr_out = std::move(twr);
        *trimmed_bytes = tb;
        return true;
      };

      const size_t max_trim = std::min(trim_ids.size(), std::max<size_t>(1, trim_ids.size() / 2));
      WalkPlan best_wp;
      WalkResult best_wr;
      uint64_t best_tb = 0;
      if (!trim_ids.empty() && build_trimmed(max_trim, &best_wp, &best_wr, &best_tb)) {
        size_t lo = 1, hi = max_trim;
        while (lo < hi) {
          const size_t mid = lo + (hi - lo) / 2;
          WalkPlan twp;
          WalkResult twr;
          uint64_t tb = 0;
          if (build_trimmed(mid, &twp, &twr, &tb)) {
            hi = mid;
            best_wp = std::move(twp);
            best_wr = std::move(twr);
            best_tb = tb;
          } else {
            lo = mid + 1;
          }
        }
        swp = std::move(best_wp);
        swr = std::move(best_wr);
        stay_trimmed_frac = double(best_tb) / double(base_res_weight_bytes);
        stay_fits = true;
      }
    }

    if (!stay_fits) return false;
    const uint64_t dev_need = swr.held_peak_bytes > 0 ? swr.held_peak_bytes : swr.arena_peak_bytes;
    const int n_passes = (rows + stay_pass - 1) / stay_pass;
    const double h2d_rate = std::max(req.speeds->pcie_h2d_bytes_per_ms, 1.0);
    const double stage_rate = req.speeds->stage_bytes_per_ms;
    double one_pass_ms = 0.0;
    for (size_t s = 0; s < sm.steps.size(); ++s) {
      const StepWorkEstimate w = req.estimate_step_work ? req.estimate_step_work(sm, int(s), stay_pass, post_ctx)
                                                        : estimate_manifest_step_work(sm, int(s), post_ctx, nullptr);
      const double comp_ms = req.speeds->price_step_compute_ms(w, stay_pass) +
                             req.speeds->price_host_read_ms(swr.steps[s].host_read_bytes);
      double io_ms = double(swr.steps[s].h2d_before) / h2d_rate;
      if (stage_rate > 0.0 && !swr.steps[s].stage.empty()) {
        uint64_t stg_bytes = 0;
        for (const auto& sp : swr.steps[s].stage) stg_bytes += sp.bytes;
        io_ms = std::max(io_ms, double(stg_bytes) / stage_rate);
      }
      one_pass_ms += std::max(comp_ms, io_ms);
    }
    stay_home_cand.ok = true;
    stay_home_cand.phase = 0;
    stay_home_cand.shape = {rows, ManifestOrder::pass_by_pass, 0, stay_pass};
    stay_home_cand.walk_plan = std::move(swp);
    stay_home_cand.walk_result = std::move(swr);
    stay_home_cand.object_locations.resize(sm.objects.size(), ObjectLocation::streamed);
    for (size_t i = 0; i < sm.objects.size() && i < stay_home_cand.walk_plan.keep.size(); ++i) {
      switch (stay_home_cand.walk_plan.keep[i]) {
        case Keep::resident: stay_home_cand.object_locations[i] = ObjectLocation::resident; break;
        case Keep::streamed: stay_home_cand.object_locations[i] = ObjectLocation::streamed; break;
        case Keep::lent: stay_home_cand.object_locations[i] = ObjectLocation::lent; break;
        case Keep::host_read: stay_home_cand.object_locations[i] = ObjectLocation::host_read; break;
      }
    }
    stay_home_cand.layers = summarize_layers(sm, stay_home_cand.walk_plan, stay_home_cand.object_locations, req.expert_heat);
    populate_key_sets(sm, stay_home_cand.walk_plan, &stay_home_cand);
    stay_home_cand.held_peak_bytes = dev_need;
    stay_home_cand.layout_hash = compute_plan_layout_hash(sm, stay_home_cand.walk_plan, stay_home_cand.shape,
                                                          stay_home_cand.phase, req.state.active_classes_mask);
    stay_home_cand.exec_ms = one_pass_ms * double(n_passes);
    stay_home_cand.move_in_ms = estimate_transition_ms(req.state.current_layers, stay_home_cand.layers, sm, *req.speeds);
    stay_home_cand.move_home_ms = estimate_transition_ms(
        stay_home_cand.layers, r_home.layers, sm, *req.speeds, &stay_home_cand.resident_keys, &r_home.resident_keys,
        &req.state.fixed_host_pageable_keys);
    stay_home_cand.total_cost_ms = stay_home_cand.move_in_ms + stay_home_cand.exec_ms + stay_home_cand.move_home_ms;
    return true;
  };
  {
    const int base_stay = std::min(rows, std::max(1, std::min(256, req.state.max_prefill_rows)));
    bool picked_wide_stay = false;
    if (rows > 256 && r_home.host_read_keys.empty() && r_home.off_gpu_keys.empty() &&
        req.state.budgets.device_bytes > r_home.held_peak_bytes + (512ull << 20)) {
      const int wide_cap = std::min(rows, std::max(256, std::min(4096, req.state.max_prefill_rows)));
      for (int w_try : {wide_cap, std::min(wide_cap, 2048), std::min(wide_cap, 1024)}) {
        if (w_try <= base_stay) break;
        if (eval_stay_home(w_try, /*allow_trim=*/false)) {
          picked_wide_stay = true;
          break;
        }
      }
    }
    if (!picked_wide_stay && (rows <= 1024 || !req.candidate_shapes.empty())) {
      eval_stay_home(base_stay, /*allow_trim=*/true);
    }
  }
  // Short prompts (<= 256 rows) where stay-at-R_home keeps >= 75% of R_home weights skip the multi-shape wide solver.
  if (stay_home_cand.ok && rows <= 256 && stay_trimmed_frac <= 0.25 && req.candidate_shapes.empty()) {
    store_wide_cache(stay_home_cand, stay_home_cand.walk_result.host_peak_bytes + stay_home_cand.walk_result.pageable_bytes);
    return stay_home_cand;
  }

  const int max_sub = req.state.max_prefill_rows > 0 ? req.state.max_prefill_rows : 16384;
  // Scale the lower bound of candidate sub-batch widths with prompt length so 32K/128K prompts evaluate
  // realistic wide shapes (4K..32K sub-batches) instead of 1500+ step narrow manifests; fall back to a narrower
  // floor automatically if no wide shape fits VRAM/RAM budgets.
  const int scaled_min = (rows >= 65536 && max_sub >= 8192) ? 8192
                         : rows >= 12288                    ? 4096
                         : rows >= 4096                     ? 2048
                                                            : std::max(1, req.state.min_shape_rows);
  const int min_sh = std::min(rows, std::max(scaled_min, req.state.min_shape_rows));
  auto build_cands = [&](int floor_rows) {
    std::vector<HandPlanShape> cs;
    if (rows <= floor_rows) {
      cs.push_back({rows, ManifestOrder::pass_by_pass, 0, rows});
    } else {
      cs = default_candidate_shapes(rows, floor_rows, max_sub);
      // Drop redundant lbl shapes where sub_rows >= pass_rows (identical to pass_by_pass of the same pass_rows),
      // and drop all layer_by_layer shapes when the active backend only runs whole pass_by_pass prefills (e.g. cpu_ref).
      cs.erase(std::remove_if(cs.begin(), cs.end(),
                              [&](const HandPlanShape& sh) {
                                if (sh.order != ManifestOrder::layer_by_layer) return false;
                                if (!req.state.allow_layer_by_layer) return true;
                                const int pr = (sh.pass_rows > 0 && sh.pass_rows < sh.rows) ? sh.pass_rows : sh.rows;
                                return sh.sub_rows <= 0 || sh.sub_rows >= pr || pr > sh.sub_rows * 8;
                              }),
               cs.end());
    }
    if (cs.empty()) cs.push_back({rows, ManifestOrder::pass_by_pass, 0, std::min(rows, max_sub)});
    return cs;
  };
  std::vector<HandPlanShape> cands = req.candidate_shapes.empty() ? build_cands(min_sh) : req.candidate_shapes;

  // First-principles 3-equation analytical shape ranker:
  // Probe 2 lightweight pass_by_pass manifests (r_lo = 1, r_hi = min(rows, max(min_sh, 4096))) to extract exact
  // model geometry (weights, loop visit multiplier, linear workspace & row-activation scaling, step FLOPs/HBM),
  // score any candidate shape set in < 0.1 ms, and verify only the Top-2..3 diverse candidates via exact walk().
  // Per-call manifest cache avoids rebuilding identical 3,000-object manifests across geom probe, residency solver,
  // and winning-plan summary.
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
  std::map<ShapeKey, std::pair<std::shared_ptr<ResourceManifest>, ManifestRequest>> manifest_cache;
  auto cached_build_manifest_entry =
      [&](int m_rows, ManifestOrder m_order, int m_sub,
          int m_pass) -> const std::pair<std::shared_ptr<ResourceManifest>, ManifestRequest>& {
    const ShapeKey sk{m_rows, int(m_order), m_sub, m_pass};
    auto it = manifest_cache.find(sk);
    if (it != manifest_cache.end()) return it->second;
    const ManifestRequest mr =
        make_manifest_request(req, m_rows, /*is_decode=*/false, m_order, m_sub, m_pass,
                              std::max<int64_t>(req.work.max_ctx, post_ctx));
    auto ptr = std::make_shared<ResourceManifest>(req.build_manifest(mr));
    auto [ins, _] = manifest_cache.emplace(sk, std::make_pair(std::move(ptr), mr));
    return ins->second;
  };
  auto cached_build_manifest = [&](int m_rows, ManifestOrder m_order, int m_sub, int m_pass) -> const ResourceManifest& {
    return *cached_build_manifest_entry(m_rows, m_order, m_sub, m_pass).first;
  };

  bool have_geom = false;
  double g_ws_base = 0.0, g_ws_slope = 0.0, g_act_base = 0.0, g_act_slope = 0.0;
  uint64_t g_w_total = 0, g_w_pageable = 0, g_w_pinned_fixed = 0, g_w_pair_max = 0, g_kv_step_max = 0;
  uint64_t g_max_layer_pg = 0, g_kv_non_res_bytes = 0, g_kv_all_bytes = 0;
  double g_visit_mult = 1.0, g_gemm_flops_per_row = 0.0, g_attn_flops_per_row = 0.0;
  double g_hbm_fixed_weight_bytes = 0.0, g_hbm_kv_bytes = 0.0, g_hbm_act_per_row = 0.0, g_base_launch_ms = 0.0;
  int g_r_hi = 1;
  if (req.candidate_shapes.empty() && rows > 1 && req.speeds && req.speeds->valid()) {
    const int r_lo = 1;
    g_r_hi = std::min(rows, std::max({min_sh, 4096, r_lo + 1}));
    const ResourceManifest& m_lo = cached_build_manifest(r_lo, ManifestOrder::pass_by_pass, 0, r_lo);
    const ResourceManifest& m_hi = cached_build_manifest(g_r_hi, ManifestOrder::pass_by_pass, 0, g_r_hi);
    if (!m_lo.objects.empty() && !m_hi.objects.empty() && g_r_hi > r_lo) {
      auto manifest_ws_peak = [](const ResourceManifest& m) {
        uint64_t peak = 0;
        for (const auto& s : m.steps) peak = std::max(peak, s.workspace_carry_bytes);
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

      for (const auto& o : m_hi.objects) {
        const uint64_t k = object_key_of(o);
        if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state) {
          g_kv_all_bytes += o.bytes;
          if (r_home.resident_keys.count(k) == 0) g_kv_non_res_bytes += o.bytes;
          continue;
        }
        if (!is_weight_kind(o.kind)) continue;
        g_w_total += o.bytes;
        if (req.state.session_resident_keys.count(k) != 0) continue;
        if (req.state.host_tiers_fixed) {
          if (req.state.fixed_host_pageable_keys.count(k) != 0) g_w_pageable += o.bytes;
          else g_w_pinned_fixed += o.bytes;
        }
      }
      if (!req.state.host_tiers_fixed && req.state.budgets.pinned_bytes > 0 &&
          g_w_total > req.state.budgets.pinned_bytes) {
        g_w_pageable = g_w_total - req.state.budgets.pinned_bytes;
      }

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
            if (req.state.host_tiers_fixed && req.state.session_resident_keys.count(k) == 0 &&
                req.state.fixed_host_pageable_keys.count(k) != 0) {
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

        const StepWorkEstimate w = req.estimate_step_work
                                       ? req.estimate_step_work(m_hi, int(s), g_r_hi, post_ctx)
                                       : estimate_manifest_step_work(m_hi, int(s), post_ctx, nullptr);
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

  auto rank_candidates = [&](const std::vector<HandPlanShape>& in_cands, std::vector<HandPlanShape>* ranked_out,
                             std::vector<HandPlanShape>* top_out, bool* all_pinned_infeasible_out) {
    *ranked_out = in_cands;
    top_out->clear();
    if (all_pinned_infeasible_out) *all_pinned_infeasible_out = false;
    if (!have_geom || in_cands.empty()) return;
    const double h2d_rate = std::max(req.speeds->pcie_h2d_bytes_per_ms, 1.0);
    const double stage_rate = req.speeds->stage_bytes_per_ms;
    const double dec_copy_rate =
        std::max(req.speeds->decode_copy_bytes_per_ms > 0.0 ? req.speeds->decode_copy_bytes_per_ms : h2d_rate, 1.0);
    const double hbm_rate = std::max(req.speeds->gpu_hbm_bytes_per_ms, 1.0);

    struct ScoredShape {
      HandPlanShape shape;
      bool vram_ok = true;
      bool pinned_ok = true;
      bool ram_ok = true;
      double score_ms = 0.0;
    };
    std::vector<ScoredShape> scored;
    scored.reserve(in_cands.size());
    bool any_pinned_ok = false;
    for (const auto& sh : in_cands) {
      const int pass_r = (sh.pass_rows > 0 && sh.pass_rows < rows) ? sh.pass_rows : rows;
      const int sub_r =
          (sh.order == ManifestOrder::layer_by_layer && sh.sub_rows > 0 && sh.sub_rows < pass_r) ? sh.sub_rows : 0;
      const int w_kern = sub_r > 0 ? sub_r : pass_r;
      const int n_passes = (rows + pass_r - 1) / pass_r;

      PrefillBudgets sb = req.state.budgets;
      if (req.budget_for_shape) {
        if (auto bq = req.budget_for_shape(sh)) sb = *bq;
      }
      const double v_budget = double(sb.device_bytes);

      // Eq 1: Low-zone streamed working footprint (exact consecutive-step pair + workspace + row_result + KV).
      const double ws_need = g_ws_base + g_ws_slope * double(w_kern);
      const double act_need = g_act_base + g_act_slope * double(pass_r);
      const double v_low = double(g_w_pair_max) + ws_need + act_need + double(g_kv_step_max);
      const bool vram_ok = (sb.device_bytes == 0) || (v_low <= v_budget * 1.08);

      // Eq 1b: Pinned & private host RAM lower bounds under unified 3-tier pools (M1+M3: kv_exact streams to
      // PageablePool at 0 pinned cost, and single-copy residents release host backing).
      const double v_keep = (sb.device_bytes == 0) ? double(g_w_total) : std::max(0.0, v_budget - v_low);
      bool pinned_ok = true;
      bool ram_ok = true;
      if (req.state.host_tiers_fixed) {
        const bool must_stream_pageable = (g_w_pageable > 0 && v_keep < double(g_w_pageable) * 0.95);
        // Even with stage_ahead=1 tight-RAM fallback, streaming pageable layers requires >= 1 layer in stage_buf_.
        const double stage_ring_lb = must_stream_pageable ? (double(g_max_layer_pg) * 0.90) : 0.0;
        const double w_pin_after_sc = std::max(0.0, double(g_w_pinned_fixed) - v_keep);
        const double pinned_lb = w_pin_after_sc + stage_ring_lb;
        const double ram_lb = pinned_lb + double(g_w_pageable);
        if (sb.pinned_bytes > 0 && pinned_lb > double(sb.pinned_bytes) * 1.01) pinned_ok = false;
        if (sb.ram_bytes > 0 && ram_lb > double(sb.ram_bytes) * 1.02) ram_ok = false;
      }
      if (pinned_ok) any_pinned_ok = true;

      // Eq 2: 3-timeline pipelined pass time with exact resident/streamed separation:
      //   T_pass = f_res * T_comp + max(f_str * T_comp, T_io)
      const double eff_flops = std::max(req.speeds->effective_flops_per_ms(w_kern), 1.0);
      const double attn_rate =
          (req.speeds->gpu_attn_flops_per_ms > 0.0) ? req.speeds->gpu_attn_flops_per_ms : eff_flops;
      const double f_res = (g_w_total > 0) ? std::clamp(v_keep / double(g_w_total), 0.0, 1.0) : 1.0;
      const double f_str = 1.0 - f_res;
      const double w_stream_unique = double(g_w_total) * f_str;
      const double w_stream_pass = w_stream_unique * g_visit_mult;
      const double w_stream_pg_pass = std::min(w_stream_unique, double(g_w_pageable)) * g_visit_mult;
      const double t_h2d = w_stream_pass / h2d_rate;
      const double t_stage = (stage_rate > 0.0) ? (w_stream_pg_pass / stage_rate) : 0.0;
      const double t_io = std::max(t_h2d, t_stage);
      double t_exec = 0.0;
      const double ctx_eff_hi = double(std::max<int64_t>(req.work.pos_begin, 0)) + 0.5 * double(g_r_hi);
      for (int p = 0; p < n_passes; ++p) {
        const int pr = std::min(pass_r, rows - p * pass_r);
        const int pc = sub_r > 0 ? ((pr + sub_r - 1) / sub_r) : 1;
        const double t_comp_flops =
            (g_gemm_flops_per_row * double(pr)) / eff_flops + (g_attn_flops_per_row * double(pr)) / attn_rate;
        // P8 fix: weights are read once per sub-pass (NOT inflated linearly by pr / g_r_hi!), KV scales with
        // effective causal context, and activations scale linearly with pr.
        const double ctx_eff_pr =
            double(std::max<int64_t>(req.work.pos_begin, 0)) + double(p * pass_r) + 0.5 * double(pr);
        const double kv_scale = (ctx_eff_hi > 1.0) ? (ctx_eff_pr / ctx_eff_hi) : 1.0;
        const double pass_hbm_bytes =
            g_hbm_fixed_weight_bytes * double(pc) + g_hbm_kv_bytes * kv_scale + g_hbm_act_per_row * double(pr);
        const double t_comp_hbm = pass_hbm_bytes / hbm_rate;
        const double t_comp = std::max(t_comp_flops, t_comp_hbm) + g_base_launch_ms * double(pc);
        t_exec += f_res * t_comp + std::max(f_str * t_comp, t_io);
      }

      // Eq 3 (P9 unified): Full-duplex seesaw reload cost P -> R_home via the single authoritative TransitionBytes pricer.
      const double v_home = double(r_home.held_peak_bytes);
      const uint64_t b_evict =
          (sb.device_bytes == 0) ? 0ull
                                 : uint64_t(std::llround(std::min(v_home, std::max(0.0, v_low + v_home - v_budget))));
      const uint64_t b_pg_evict = std::min(b_evict, g_w_pageable);
      const uint64_t b_pin_evict = b_evict - b_pg_evict;
      const uint64_t gran =
          (req.speeds->vmm && req.speeds->vmm->granule_bytes > 0) ? req.speeds->vmm->granule_bytes : (2ull << 20);
      TransitionBytes tr{};
      tr.h2d_pinned_bytes = b_pin_evict;
      tr.h2d_pageable_bytes = b_pg_evict;
      tr.d2h_bytes = b_evict;
      tr.vmm_granules = (b_evict > 0 && gran > 0) ? ((b_evict + gran - 1) / gran) : 0;
      const double t_home = req.speeds->price_transition_ms(tr);

      scored.push_back({sh, vram_ok, pinned_ok, ram_ok, t_exec + t_home});
    }
    if (!any_pinned_ok) {
      if (all_pinned_infeasible_out) *all_pinned_infeasible_out = true;
      ranked_out->clear();
      top_out->clear();
      return;
    }
    std::stable_sort(scored.begin(), scored.end(), [](const ScoredShape& a, const ScoredShape& b) {
      const bool a_all = a.vram_ok && a.pinned_ok && a.ram_ok;
      const bool b_all = b.vram_ok && b.pinned_ok && b.ram_ok;
      if (a_all != b_all) return a_all;
      if (a.pinned_ok != b.pinned_ok) return a.pinned_ok;
      if (a.vram_ok != b.vram_ok) return a.vram_ok;
      return a.score_ms < b.score_ms;
    });
    ranked_out->clear();
    ranked_out->reserve(scored.size());
    for (const auto& sc : scored) ranked_out->push_back(sc.shape);
    if (scored.size() <= 2) return;

    // Verify Top-1..3 diverse candidates: #1 overall, plus #2 / complementary order only when analytically close
    // (within 5% when #1 fits all budgets; wider margin + forced #2 fallback when #1 is tight/infeasible).
    top_out->push_back(scored[0].shape);
    const bool top0_ok = scored[0].vram_ok && scored[0].pinned_ok && scored[0].ram_ok;
    const double close_margin = top0_ok ? 1.05 : 1.15;
    const double div_margin = top0_ok ? 1.05 : 1.35;
    if (scored.size() > 1 && scored[1].vram_ok && scored[1].pinned_ok && scored[1].ram_ok &&
        scored[1].score_ms <= scored[0].score_ms * close_margin) {
      top_out->push_back(scored[1].shape);
    }
    for (size_t i = 1; i < scored.size(); ++i) {
      if (scored[i].vram_ok && scored[i].pinned_ok && scored[i].ram_ok &&
          scored[i].shape.order != scored[0].shape.order &&
          scored[i].score_ms <= scored[0].score_ms * div_margin) {
        bool dup = false;
        for (const auto& tc : *top_out) {
          if (tc.order == scored[i].shape.order && tc.pass_rows == scored[i].shape.pass_rows &&
              tc.sub_rows == scored[i].shape.sub_rows) {
            dup = true;
            break;
          }
        }
        if (!dup) top_out->push_back(scored[i].shape);
        break;
      }
    }
    if (!top0_ok && top_out->size() < 2 && scored.size() > 1) top_out->push_back(scored[1].shape);
  };

  std::vector<HandPlanShape> ranked_cands;
  std::vector<HandPlanShape> top_verify_cands;
  bool all_pinned_infeasible = false;
  rank_candidates(cands, &ranked_cands, &top_verify_cands, &all_pinned_infeasible);

  ResidencySolverInput sin;
  sin.shape.rows = rows;
  sin.budgets = req.state.budgets;
  sin.candidate_shapes = top_verify_cands.empty() ? ranked_cands : top_verify_cands;
  sin.min_shape_rows = min_sh;
  sin.max_shape_rows = max_sub;
  sin.candidate_pull_ahead = {1};
  sin.candidate_stage_ahead = {2};
  sin.max_seed_walks = 14;
  sin.plan_name = "unified-" + std::to_string(rows);
  sin.model_name = req.model_name;
  sin.stream_arena_kind_mask = req.state.active_classes_mask;
  sin.include_lent_in_arena = req.state.include_lent_in_arena;
  sin.held_granule_bytes =
      (req.state.vmm_cost && req.state.vmm_cost->granule_bytes > 0) ? req.state.vmm_cost->granule_bytes
                                                                    : req.state.held_granule_bytes;
  sin.pack_resident_weights_in_pool = true;
  sin.emit_hand_plan_json = false;
  sin.decode_held_peak_bytes = r_home.held_peak_bytes;

  sin.build_manifest = [&](const HandPlanShape& sh) {
    const int pass_r = (sh.pass_rows > 0 && sh.pass_rows < sh.rows) ? sh.pass_rows : sh.rows;
    const int sub_r = (sh.order == ManifestOrder::layer_by_layer && sh.sub_rows > 0 && sh.sub_rows < pass_r)
                          ? sh.sub_rows
                          : 0;
    return cached_build_manifest(sh.rows, sh.order, sub_r, pass_r);
  };
  sin.budget_for_shape = req.budget_for_shape;
  sin.build_speeds = [&](const ResourceManifest& tm, const HandPlanShape&, PrefillStepSpeeds* out_sp,
                         std::string* serr) {
    StepWorkEstimateFn wfn;
    if (req.estimate_step_work) {
      wfn = [&](int step_idx, int s_rows, int64_t ctx_pos) {
        return req.estimate_step_work(tm, step_idx, s_rows, ctx_pos);
      };
    }
    return build_step_speeds_from_hardware(tm, *req.speeds, wfn, out_sp, serr);
  };
  // M3 single-copy ownership: prefill-resident weights release host backing (0 double-copy RAM), while
  // Keep::streamed weights keep host backing for read-only H2D streaming (0 weight D2H inside the pass loop).
  sin.build_pinned_in_other_phase_mask = [&](const ResourceManifest& tm) {
    std::vector<uint8_t> mask(tm.objects.size(), 0);
    for (const auto& o : tm.objects) {
      if (r_home.host_read_keys.count(object_key_of(o)) != 0) mask[size_t(o.id)] = 1;
    }
    return mask;
  };
  if (!r_home.resident_keys.empty()) {
    sin.build_decode_resident_mask = [&](const ResourceManifest& tm) {
      std::vector<uint8_t> mask(tm.objects.size(), 0);
      for (const auto& o : tm.objects) {
        if (r_home.resident_keys.count(object_key_of(o)) != 0) mask[size_t(o.id)] = 1;
      }
      return mask;
    };
  }
  if (req.state.host_tiers_fixed) {
    sin.build_fixed_host_pageable_mask = [&](const ResourceManifest& tm) {
      std::vector<uint8_t> mask(tm.objects.size(), 0);
      for (const auto& o : tm.objects) {
        if (req.state.fixed_host_pageable_keys.count(object_key_of(o)) != 0) mask[size_t(o.id)] = 1;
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

  std::vector<HandPlanShape> tried_shapes = sin.candidate_shapes;
  auto was_tried = [&](const HandPlanShape& s) {
    for (const auto& t : tried_shapes) {
      if (t.rows == s.rows && t.order == s.order && t.sub_rows == s.sub_rows && t.pass_rows == s.pass_rows) return true;
    }
    return false;
  };
  ResidencySolverResult solved;
  if (all_pinned_infeasible && req.candidate_shapes.empty()) {
    solved.ok = false;
    solved.fail_kind = ResidencyFailKind::pinned;
    solved.error = "analytical pinned budget exceeded for all streaming shapes";
  } else {
    solved = solve_prefill_residency(sin);
  }
  auto run_batch = [&](const std::vector<HandPlanShape>& batch) {
    std::vector<HandPlanShape> fresh;
    for (const auto& s : batch) {
      if (!was_tried(s)) fresh.push_back(s);
    }
    if (fresh.empty()) return false;
    tried_shapes.insert(tried_shapes.end(), fresh.begin(), fresh.end());
    sin.candidate_shapes = std::move(fresh);
    solved = solve_prefill_residency(sin);
    return solved.ok;
  };
  // If exact walk/StreamArena refused the Top-2..3 analytical picks (e.g. tight granule boundary), retry the remaining
  // analytically ranked candidates before stepping min_shape_rows down — unless every shape failed on pinned budget
  // (shrinking sub_rows cannot shrink fixed pinned weights or the weight staging ring).
  if (!solved.ok && solved.fail_kind != ResidencyFailKind::pinned && !top_verify_cands.empty() &&
      ranked_cands.size() > top_verify_cands.size()) {
    run_batch(ranked_cands);
  }
  // Step min_shape_rows down cleanly by 2x at a time (e.g. 8192 -> 4096 -> 2048) using the same analytical ranker
  // and deduplicating against already-tried shapes instead of brute-forcing 20+ huge multi-thousand-step manifests.
  const int hard_min = std::max(1, req.state.min_shape_rows);
  int cur_min = min_sh;
  while (!solved.ok && solved.fail_kind != ResidencyFailKind::pinned && req.candidate_shapes.empty() &&
         cur_min > hard_min) {
    cur_min = std::max(hard_min, cur_min / 2);
    sin.min_shape_rows = cur_min;
    std::vector<HandPlanShape> fb_raw = build_cands(cur_min);
    fb_raw.erase(std::remove_if(fb_raw.begin(), fb_raw.end(),
                                [&](const HandPlanShape& sh) {
                                  if (was_tried(sh)) return true;
                                  const int pr = (sh.pass_rows > 0 && sh.pass_rows < sh.rows) ? sh.pass_rows : sh.rows;
                                  return sh.order == ManifestOrder::layer_by_layer && sh.sub_rows > 0 &&
                                         pr > sh.sub_rows * 8;
                                }),
                 fb_raw.end());
    if (fb_raw.empty()) continue;
    std::vector<HandPlanShape> fb_ranked, fb_top;
    bool fb_all_pinned = false;
    rank_candidates(fb_raw, &fb_ranked, &fb_top, &fb_all_pinned);
    if (fb_all_pinned) break;
    if (!fb_top.empty() && run_batch(fb_top)) break;
    if (solved.fail_kind == ResidencyFailKind::pinned) break;
    run_batch(fb_ranked);
  }
  if (!solved.ok) {
    // When the streaming wide solver cannot fit (e.g. tight pinned RAM at 256K-384K contexts), widen the
    // stay-at-R_home fallback up to 4096 rows (allowing minimal weight trimming) so prefill runs a few wide passes
    // instead of dozens of 256-row passes.
    if (rows > 256 && req.candidate_shapes.empty()) {
      const int wide_cap = std::min(rows, std::max(256, std::min(4096, req.state.max_prefill_rows)));
      for (int w_try : {wide_cap, std::min(wide_cap, 2048), std::min(wide_cap, 1024)}) {
        if (w_try <= 256) break;
        if (eval_stay_home(w_try, /*allow_trim=*/true)) break;
      }
      if (!stay_home_cand.ok) {
        const int base_stay = std::min(rows, std::max(1, std::min(256, req.state.max_prefill_rows)));
        eval_stay_home(base_stay, /*allow_trim=*/true);
      }
    }
    if (stay_home_cand.ok) {
      store_wide_cache(stay_home_cand, stay_home_cand.walk_result.host_peak_bytes + stay_home_cand.walk_result.pageable_bytes);
      return stay_home_cand;
    }
    out.error = solved.error;
    return out;
  }

  const int win_pass_r =
      (solved.hand_plan.shape.pass_rows > 0 && solved.hand_plan.shape.pass_rows < solved.hand_plan.shape.rows)
          ? solved.hand_plan.shape.pass_rows
          : solved.hand_plan.shape.rows;
  const int win_sub_r = (solved.hand_plan.shape.order == ManifestOrder::layer_by_layer &&
                         solved.hand_plan.shape.sub_rows > 0 && solved.hand_plan.shape.sub_rows < win_pass_r)
                            ? solved.hand_plan.shape.sub_rows
                            : 0;
  const auto& win_entry =
      cached_build_manifest_entry(solved.hand_plan.shape.rows, solved.hand_plan.shape.order, win_sub_r, win_pass_r);
  const ResourceManifest& win_m = *win_entry.first;
  out.ok = true;
  out.phase = 0;
  out.shape = solved.hand_plan.shape;
  out.walk_plan = std::move(solved.walk_plan);
  out.walk_result = std::move(solved.walk_result);
  out.manifest = win_entry.first;
  out.manifest_req = win_entry.second;
  out.walk_arena_mask = req.state.active_classes_mask;
  out.walk_include_lent = req.state.include_lent_in_arena;
  out.walk_granule_bytes = (req.state.vmm_cost && req.state.vmm_cost->granule_bytes > 0)
                               ? req.state.vmm_cost->granule_bytes
                               : req.state.held_granule_bytes;
  out.hand_plan = std::move(solved.hand_plan);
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
  out.exec_ms = solved.timing.pass_ms > 0.0 ? solved.timing.pass_ms : solved.timing.total_ms;
  out.move_home_ms = solved.timing.decode_copy_back_ms + solved.timing.kv_reload_ms + solved.timing.transition_vmm_ms;
  out.move_in_ms = estimate_transition_ms(req.state.current_layers, out.layers, win_m, *req.speeds);
  out.total_cost_ms = out.move_in_ms + out.exec_ms + out.move_home_ms;

  if (stay_home_cand.ok && stay_home_cand.total_cost_ms <= out.total_cost_ms && req.candidate_shapes.empty()) {
    store_wide_cache(stay_home_cand, stay_home_cand.walk_result.host_peak_bytes + stay_home_cand.walk_result.pageable_bytes);
    return stay_home_cand;
  }

  store_wide_cache(out, solved.private_host_ram_bytes);
  return out;
}

RebalanceEval evaluate_mid_decode_rebalance(
    const std::vector<LayerResidency2D>& cur_layers, const UnifiedPlan& cand_plan,
    const interfaces::ResourceManifest& manifest, const ExpertHeatTable& heat, const HardwareSpeeds& speeds,
    const std::unordered_set<uint64_t>& pageable_keys, int dec_rows, int64_t active_ctx,
    const EstimateWorkForStepFn& estimate_step_work, double elapsed_rounds, double remaining_rounds_cap,
    double graph_recapture_ms) {
  RebalanceEval ev;
  if (!cand_plan.ok || cur_layers.empty() || cand_plan.layers.empty() || manifest.objects.empty()) return ev;

  const int R = std::max(dec_rows, 1);
  // Count physical layer visits and per-layer top_k + per-expert bytes directly from the manifest.
  std::unordered_map<int, int> visits_by_phys;
  std::unordered_map<int, int> topk_by_phys;
  for (size_t s = 0; s < manifest.steps.size(); ++s) {
    const auto& st = manifest.steps[s];
    if (st.kind != interfaces::StepKind::layer || st.physical_layer < 0) continue;
    ++visits_by_phys[st.physical_layer];
    if (topk_by_phys.find(st.physical_layer) == topk_by_phys.end()) {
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
      topk_by_phys[st.physical_layer] = std::max(tk, 1);
    }
  }

  struct ExpertMeta {
    uint64_t bytes = 0;
    uint64_t key = 0;
  };
  std::unordered_map<int, std::unordered_map<int, ExpertMeta>> meta_by_layer;
  for (const auto& o : manifest.objects) {
    if (o.kind != ObjectKind::expert_group || o.owner.kind != OwnerKind::layer || o.bytes == 0) continue;
    const uint32_t ec = std::max<uint32_t>(o.expert_count, 1);
    const uint64_t per_e = o.bytes / ec;
    const uint64_t key = o.key != 0 ? o.key : default_object_key(o.kind, o.owner, o.part);
    auto& lm = meta_by_layer[o.owner.index];
    for (uint32_t k = 0; k < ec; ++k) {
      lm[int(o.expert_first + k)] = ExpertMeta{per_e, key};
    }
  }

  std::unordered_map<int, std::unordered_set<int>> cur_by_phys;
  for (const auto& lr : cur_layers) {
    if (lr.physical_layer < 0 || lr.total_experts <= 0) continue;
    auto& s = cur_by_phys[lr.physical_layer];
    if (s.empty()) s.insert(lr.resident_expert_ids.begin(), lr.resident_expert_ids.end());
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
  std::unordered_set<int> seen_phys;
  for (const auto& lr : cand_plan.layers) {
    const int p = lr.physical_layer;
    if (p < 0 || lr.total_experts <= 0 || !seen_phys.insert(p).second) continue;
    const auto cit = cur_by_phys.find(p);
    if (cit == cur_by_phys.end()) continue;
    const auto mit = meta_by_layer.find(p);
    if (mit == meta_by_layer.end()) continue;

    std::unordered_set<int> cand_set(lr.resident_expert_ids.begin(), lr.resident_expert_ids.end());
    const auto& cur_set = cit->second;
    const int visits = std::max(1, visits_by_phys[p]);
    const int top_k = std::max(1, topk_by_phys[p]);
    const double draws = double(R) * double(top_k);
    double per_byte_save = base_per_byte_save;
    if (lr.cold_on_cpu && speeds.cpu_cold_bytes_per_ms > host_rate) {
      per_byte_save = std::max(0.0, 1.0 / speeds.cpu_cold_bytes_per_ms - 1.0 / hbm_rate);
    }

    total_weight += double(visits);
    for (int e = 0; e < lr.total_experts; ++e) {
      const double p_e = std::clamp(heat.expert_share(p, e, lr.total_experts), 0.0, 1.0);
      const bool in_cur = cur_set.count(e) != 0;
      const bool in_cand = cand_set.count(e) != 0;
      if (in_cur) cur_hit_weighted += double(visits) * p_e;
      if (in_cand) new_hit_weighted += double(visits) * p_e;
      if (in_cur == in_cand) continue;

      const auto em_it = mit->second.find(e);
      const uint64_t e_bytes = (em_it != mit->second.end()) ? em_it->second.bytes : 0;
      const uint64_t e_key = (em_it != mit->second.end()) ? em_it->second.key : 0;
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

  const uint64_t gran =
      (speeds.vmm && speeds.vmm->granule_bytes > 0) ? speeds.vmm->granule_bytes : (2ull << 20);
  TransitionBytes tr{};
  tr.h2d_pinned_bytes = h2d_pinned_b;
  tr.h2d_pageable_bytes = h2d_pageable_b;
  tr.d2h_bytes = ev.evicted_bytes;
  // Batched full-duplex wave swap reuses freed pinned_arena_ granules across waves (zero-VMM steady state),
  // paying VMM map/access/unmap only for the bounded wave-slack buffer (<= 64 MiB) plus any unmatched net delta.
  const uint64_t paired_bytes = std::min(ev.added_bytes, ev.evicted_bytes);
  const uint64_t net_delta = (ev.added_bytes > ev.evicted_bytes) ? (ev.added_bytes - ev.evicted_bytes)
                                                                 : (ev.evicted_bytes - ev.added_bytes);
  const uint64_t host_vmm_bytes = std::min<uint64_t>(paired_bytes, 64ull << 20) + net_delta;
  tr.vmm_granules = (host_vmm_bytes > 0 && gran > 0) ? ((host_vmm_bytes + gran - 1) / gran) : 0;
  ev.swap_cost_ms = speeds.price_transition_ms(tr) + std::max(0.0, graph_recapture_ms);

  // 2-competitive online Ski-Rental decision (no output-length oracle):
  // Trigger a swap once cumulative rent already paid (`elapsed_rounds * saving_per_round_ms`) covers `swap_cost_ms`,
  // provided remaining budget (when bounded by max_tokens) can still amortize at least 1.5x the swap cost.
  const bool enough_swaps = (ev.added_experts >= 8);
  const bool enough_saving = (ev.saving_per_round_ms > 0.05);
  const bool rent_paid = (std::max(0.0, elapsed_rounds) * ev.saving_per_round_ms >= ev.swap_cost_ms);
  const bool remaining_ok =
      (remaining_rounds_cap <= 0.0) || (remaining_rounds_cap * ev.saving_per_round_ms >= 1.5 * ev.swap_cost_ms);
  ev.worth_swapping = enough_swaps && enough_saving && rent_paid && remaining_ok;
  return ev;
}

}  // namespace flyx::plan
