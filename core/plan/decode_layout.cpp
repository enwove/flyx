// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// One candidate layout: the stages in their order, and the plan their answers make.
#include "core/plan/decode_layout.h"

#include <algorithm>
#include <map>
#include <numeric>
#include <unordered_map>

#include "core/plan/pageable_stage.h"
#include "core/plan/request_walk.h"

namespace flyx::plan {

using interfaces::ManifestOrder;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceObject;

namespace {

// The solve has gain curves for its rows and draft share. Each slot covers the next
// largest gain in its pool, irrespective of the expert left there by the last prompt.
// Express the uncovered demand as a fraction so the round charges each visit once.
std::unordered_map<int, double> cache_misses(const DecodeTask& t, const DecodeDraft& d,
                                             const std::vector<int>& layers) {
  struct Slot {
    double gain;
    int layer;
  };
  struct Pool {
    std::vector<Slot> slots;
    size_t held = 0;
  };
  std::map<uint64_t, Pool> pools;
  std::unordered_map<int, double> missed;
  for (int layer : layers) {
    const auto it = t.facts.cache_gains.find(layer);
    if (it == t.facts.cache_gains.end()) continue;
    const auto& ids = t.facts.experts.at(layer);
    auto& pool = pools[t.object(ids.front()).bytes];
    missed[layer] = 0.0;
    for (size_t i = 0; i < ids.size(); ++i) {
      pool.held += d.resident(ids[i]);
      pool.slots.push_back({it->second[i], layer});
    }
  }
  for (auto& [bytes, pool] : pools) {
    const auto first = pool.slots.begin() + pool.held;
    std::nth_element(pool.slots.begin(), first, pool.slots.end(),
                     [](const Slot& a, const Slot& b) { return a.gain > b.gain; });
    for (auto it = first; it != pool.slots.end(); ++it) missed.at(it->layer) += it->gain;
  }
  for (auto& [layer, misses] : missed) {
    const auto& gains = t.facts.cache_gains.at(layer);
    const double total = std::accumulate(gains.begin(), gains.end(), 0.0);
    if (total > 0.0) misses = std::min(1.0, misses / total);
  }
  return missed;
}

// The rounds the plan's pageable expert stage covers: the widest a lowered round plan may run (never below the plan's
// own), and the experts a row routes to in each layer that leaves a group pageable (0: the model does not say, and the
// stage holds the layer's every pageable group).
PageableStageRounds pageable_stage_rounds(const DecodeTask& t, const WalkPlan& wp) {
  PageableStageRounds r;
  std::unordered_set<int> layers;
  for (const ResourceObject& o : t.manifest().objects)
    if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer && pageable_host_read(wp, size_t(o.id)))
      layers.insert(o.owner.index);
  if (layers.empty()) return r;
  r.round_rows = std::max({t.problem.rows, t.work().widest_round_rows, t.work().bound_pass_rows, 1});
  const auto& steps = t.manifest().steps;
  for (size_t s = 0; s < steps.size(); ++s)
    if (layers.count(steps[s].physical_layer) != 0)
      r.top_k_by_layer.try_emplace(
          steps[s].physical_layer,
          t.problem.req.estimate_step_work ? std::max(t.facts.step_work[s].moe_top_k, 0) : 0);
  return r;
}

void state_plan(const DecodeTask& t, const DecodeDraft& d, WalkResult* walked, UnifiedPlan* plan) {
  const DecodeProblem& p = t.problem;
  // The stage lies beside the pool the walk sized and is admitted with it (DecodeLayoutSolver::solve_beside_stage).
  if (!p.cpu_backend) {
    plan->pageable_stage_rounds = pageable_stage_rounds(t, d.walk);
    walked->pageable_stage_bytes = decode_pageable_stage_bytes(t.manifest(), d.walk, plan->pageable_stage_rounds);
  }
  plan->ok = true;
  plan->is_decode_layout = true;
  plan->kv_indexed = t.variant.kv_indexed;
  plan->phase = 1;
  plan->shape = {p.rows, ManifestOrder::pass_by_pass, 0, p.rows};
  plan->manifest = t.facts.manifest;
  plan->manifest_req = decode_request(p.req, p.rows, p.capacity, p.bucket_end, t.variant.kv_indexed);
  stamp_walk_contract(plan, p.walk, 0);
  plan->held_peak_bytes = walked->held_peak_bytes;
  if (!t.variant.dense_offload) return;
  plan->decode_ring_bytes = decode_ring_bytes(t.manifest(), d.walk, p.req.dense_cpu_fits);
  if (plan->decode_ring_bytes == 0) return;
  // The walk's own held peak says the same, so every walk_device_need (the engine's context check, the stage's solves,
  // the plan allocator) admits what the device will hold.
  plan->held_peak_bytes = walked->held_peak_bytes =
      decode_ring_held_bytes(t.manifest(), d.walk, *walked, p.req.dense_cpu_fits, p.walk.held_granule_bytes);
  if (p.unlimited_device || plan->held_peak_bytes <= t.budgets.device_bytes) return;
  plan->ok = false;
  plan->error = "UnifiedPlanner::solve_decode_layout: the decode dense ring does not fit the device budget beside the "
                "layout";
}

}  // namespace

DecodeRoundModel round_model(const DecodeTask& t, const DecodeDraft& d, const std::vector<int>& cache_layers) {
  const PlanRequest& req = t.problem.req;
  DecodeRoundModel m;
  m.manifest = &t.manifest();
  m.walk = &d.walk;
  m.estimate = [&t](const interfaces::ResourceManifest&, int step, int rows, int64_t) {
    return rows == t.problem.rows ? t.facts.step_work[size_t(step)] : t.facts.work_at(size_t(step), rows);
  };
  m.shares = &*t.facts.shares;
  m.speeds = req.speeds;
  m.dense_cpu = &req.dense_cpu_fits;
  m.cache_layers = &cache_layers;
  m.tree = req.bound_model ? req.bound_model->tree : nullptr;
  m.kv_geometry = request_kv_geometry(req).get();
  m.index_scan_ms = t.problem.index_scan_ms;
  if (t.drafts()) m.draft_steps = t.work().draft_share * double(t.work().draft_steps);
  return m;
}

double price_layout_round(const DecodeTask& t, const DecodeDraft& d, const std::vector<int>& cache_layers) {
  auto model = round_model(t, d, cache_layers);
  model.cache_misses = cache_misses(t, d, cache_layers);
  return price_decode_round(model, t.problem.rows, t.problem.bucket_end);
}

DecodeCandidate solve_decode_candidate(const DecodeTask& t, PlacementIndexCache& index) {
  DecodeCandidate c;
  c.variant = t.variant;
  c.plan.error = t.facts.refusal;
  if (!c.plan.error.empty()) return c;

  DecodeDraft d = base_layout(t);
  place_weights(t, demote_kv_to_fit(t, &d), index, &d);
  place_host_copies(t, &d);
  place_dense_paths(t, &d);
  c.kv_demoted = d.kv_demoted;
  c.draft_demoted = d.draft_demoted;
  c.indexed_kv_worth_ms = d.indexed_kv_worth_ms;
  c.any_streamed = d.any_streamed;
  c.any_dense_cpu = d.any_dense_cpu;
  c.plan.error = d.error;
  if (!c.plan.error.empty()) return c;

  confirm_expert_caches(t, &d);
  for (const auto& [layer, top_k] : d.caches) c.plan.expert_cache_layers.push_back(layer);
  place_cold_experts(t, &d);
  WalkResult walked = keep_host_mirrors(t, &d);
  if (!walked.valid) {
    c.plan.error = walked.error ? walked.error : "UnifiedPlanner::solve_decode_layout: decode walk invalid";
    return c;
  }
  state_plan(t, d, &walked, &c.plan);
  if (!c.plan.ok) return c;
  c.plan.exec_ms = c.plan.total_cost_ms = price_layout_round(t, d, c.plan.expert_cache_layers);
  c.plan.object_locations.reserve(t.objects());
  for (size_t id = 0; id < t.objects(); ++id) c.plan.object_locations.push_back(d.location(int(id)));
  c.plan.walk_plan = std::move(d.walk);
  c.plan.walk_result = std::move(walked);
  return c;
}

}  // namespace flyx::plan
