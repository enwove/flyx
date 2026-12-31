// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/plan_contents.h"

#include <algorithm>
#include <map>
#include <unordered_set>

#include "core/plan/manifest_objects.h"
#include "core/plan/request_walk.h"
#include "core/plan/sort_value.h"

namespace flyx::plan {

using interfaces::ManifestRequest;
using interfaces::ObjectKind;
using interfaces::ObjectLocation;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

std::vector<LayerResidency2D> summarize_layers(const ResourceManifest& m, const WalkPlan& wp,
                                               const std::vector<ObjectLocation>& locs,
                                               const ExpertHeatTable* heat) {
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

std::unordered_set<int> partial_cache_layers(const ResourceManifest& m, const WalkPlan& wp,
                                             const std::vector<int>& cached) {
  // A shared cache can include fully resident layers. Only a layer with a cold route needs the
  // miss path. Derive this from the current walk, since exchanges can move slots between layers.
  std::unordered_set<int> partial;
  if (!cached.empty()) {
    for (const ResourceObject& o : m.objects)
      if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer && size_t(o.id) < wp.keep.size() &&
          wp.keep[size_t(o.id)] == Keep::host_read && std::binary_search(cached.begin(), cached.end(), o.owner.index))
        partial.insert(o.owner.index);
  }
  return partial;
}

void populate_key_sets(const ResourceManifest& m, const WalkPlan& wp, UnifiedPlan* out) {
  out->demand_fill_keys.clear();
  std::unordered_set<int> partial;
  if (out->is_decode_layout) partial = partial_cache_layers(m, wp, out->expert_cache_layers);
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
      if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer && partial.contains(o.owner.index) &&
          id < wp.host_tier.size() && wp.host_tier[id] == FLYX_RES_HOST_PINNED &&
          (id >= wp.ownership.size() || wp.ownership[id] != OwnershipPolicy::single_copy))
        out->demand_fill_keys.insert(k);
    } else if (keep == Keep::host_read) {
      out->host_read_keys.insert(k);
      if (is_cpu_compute) out->host_compute_keys.insert(k);
      out->off_gpu_keys.insert(k);
    } else if (keep == Keep::streamed) {
      out->off_gpu_keys.insert(k);
    }
  }
}

std::vector<uint8_t> build_key_mask(const ResourceManifest& m, const KeySet& keys) {
  return build_object_mask(m, [&](const ResourceObject& o) { return keys.count(object_key_of(o)) != 0; });
}

std::unordered_map<uint64_t, size_t> weight_index_by_key(const ResourceManifest& m) {
  std::unordered_map<uint64_t, size_t> by_key;
  by_key.reserve(m.objects.size());
  for (const ResourceObject& o : m.objects) {
    if (is_weight_object_kind(o.kind)) by_key.emplace(object_key_of(o), size_t(o.id));
  }
  return by_key;
}

void apply_prefill_quote(UnifiedPlan* out, const PrefillQuote& q) {
  out->exec_ms = q.pass_ms;
  out->move_in = q.move_in;
  out->move_in_ms = q.move_in.ms;
  out->move_to_decode_ms = q.home_ms();
  out->total_cost_ms = q.keys.total_ms;
}

UnifiedPlan finalize_prefill_plan(const HandPlanShape& shape, std::shared_ptr<const ResourceManifest> manifest,
                                  const ManifestRequest& manifest_req, WalkPlan wp, WalkResult wr,
                                  uint32_t active_classes_mask, const ExpertHeatTable* heat,
                                  const WalkOptions* walk_contract,
                                  std::optional<uint64_t> carried_override) {
  UnifiedPlan plan;
  plan.ok = true;
  plan.phase = 0;
  plan.shape = shape;
  plan.walk_plan = std::move(wp);
  plan.walk_result = std::move(wr);
  plan.manifest = std::move(manifest);
  plan.manifest_req = manifest_req;
  const ResourceManifest& m = *plan.manifest;
  if (walk_contract) {
    stamp_walk_contract(&plan, *walk_contract,
                        carried_override.value_or(plan.walk_result.carried_prefill_bytes));
  }
  plan.object_locations.resize(m.objects.size(), ObjectLocation::streamed);
  for (size_t i = 0; i < m.objects.size() && i < plan.walk_plan.keep.size(); ++i) {
    switch (plan.walk_plan.keep[i]) {
      case Keep::resident: plan.object_locations[i] = ObjectLocation::resident; break;
      case Keep::streamed: plan.object_locations[i] = ObjectLocation::streamed; break;
      case Keep::lent: plan.object_locations[i] = ObjectLocation::lent; break;
      case Keep::host_read: plan.object_locations[i] = ObjectLocation::host_read; break;
    }
  }
  plan.layers = summarize_layers(m, plan.walk_plan, plan.object_locations, heat);
  populate_key_sets(m, plan.walk_plan, &plan);
  plan.held_peak_bytes = walk_held_vram(plan.walk_result);
  plan.layout_hash =
      compute_plan_layout_hash(m, plan.walk_plan, plan.shape, plan.phase, active_classes_mask);
  return plan;
}

}  // namespace flyx::plan
