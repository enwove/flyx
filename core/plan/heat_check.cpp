// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/heat_check.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

#include "core/plan/unified_planner.h"

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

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

      const double q_e = interfaces::op_sizing::expert_touch(p_e, 1, top_k, R);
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
  return max_new <= 0 || max_new - emitted >= kLeastRebalanceTokens;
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
