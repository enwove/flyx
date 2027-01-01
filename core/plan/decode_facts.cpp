// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a decode solve reads before it places anything: its request and what the manifest says of the model.
#include <algorithm>
#include <cmath>

#include "core/plan/decode_layout.h"
#include "core/plan/decode_round_cost.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/request_walk.h"
#include "core/plan/sort_value.h"

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::StepKind;

namespace {

// The slots hold recently used experts. In a window of t independent visits, an expert touched
// with probability p is present with probability 1 - (1-p)^t. Sum those probabilities for the
// expected number of slots, and weight them by p for the next visit's hits. Sample doubling
// windows and interpolate the extra hits per slot. Unseen experts give no further evidence.
std::vector<double> cache_slot_gains(const std::vector<double>& touch) {
  std::vector<double> absent(touch.size()), gains(touch.size());
  for (size_t i = 0; i < touch.size(); ++i) absent[i] = 1.0 - touch[i];
  double slots = 0.0;
  for (bool first = true; slots < double(touch.size()); first = false) {
    double added = 0.0, hits = 0.0;
    for (size_t i = 0; i < touch.size(); ++i) {
      const double prev = first ? 1.0 : absent[i];
      if (!first) absent[i] *= absent[i];
      const double d = prev - absent[i];
      added += d;
      hits += d * touch[i];
    }
    const double next = slots + added;
    if (!(next > slots)) break;
    for (size_t j = size_t(slots); j < gains.size() && double(j) < next; ++j)
      gains[j] += (std::min(next, double(j + 1)) - std::max(slots, double(j))) * (hits / added);
    slots = next;
  }
  return gains;
}

const HardwareSpeeds& default_rates() {
  static const HardwareSpeeds kDefaults = HardwareSpeeds::conservative_defaults();
  return kDefaults;
}

bool names_object(const ResourceManifest& m, const interfaces::StepUse& u) {
  return u.object >= 0 && size_t(u.object) < m.objects.size();
}

// Whether rounds may replace `layer`'s residents (the experts `ids`) by the experts they route to: the backend names
// the layer (or, before it packed the experts, any), and every expert is an object of its own, all of one size, in
// pinned memory or on the device alone (from where it takes the pinned place of the expert that replaces it: the tier
// the load gave its key is that of a copy it does not have).
bool takes_expert_cache(const DecodeProblem& p, const ResourceManifest& m, int layer, const std::vector<int>& ids) {
  const RuntimeStateSnapshot& st = p.req.state;
  if (!st.expert_cache || p.req.work.force_host_compute || st.pageable_weights_only || ids.size() < 2 ||
      !(st.expert_cache_layers.empty() || std::ranges::count(st.expert_cache_layers, layer)))
    return false;
  const uint64_t bytes = m.objects[size_t(ids.front())].bytes;
  return std::all_of(ids.begin(), ids.end(), [&](int id) {
    const ResourceObject& o = m.objects[size_t(id)];
    const uint64_t key = object_key_of(o);
    const bool on_device_alone = st.single_copy_experts && st.prev_decode_resident_keys.contains(key);
    return o.expert_count <= 1 && o.bytes == bytes && (on_device_alone || !st.pageable_weight(key));
  });
}

}  // namespace

DecodeProblem::DecodeProblem(const PlanRequest& request, int64_t post_ctx)
    : req(request),
      capacity(std::max<int64_t>({post_ctx, req.work.max_ctx, 1})),
      context(std::max<int64_t>(post_ctx, 1)),
      // K/V granules are reserved through the current 4K context bucket (with the speculative rounds' headroom), so
      // steady decode maps nothing and solves nothing inside a bucket.
      bucket_end(req.work.decode_bucket_end(context, capacity)),
      rows(std::max(1, 1 + req.work.round_width)),
      budgets(req.state.decode_budgets.value_or(req.state.budgets)),
      walk(state_walk_options(req.state, /*phase=*/1)),
      indexer(req.work.kv_indexer.value_or(interfaces::KvIndexerSpec{})),
      selected_tokens(indexer.expected_selected_tokens(context)),
      rates(req.speeds && req.speeds->valid() ? *req.speeds : default_rates()),
      stage_bytes_per_ms((req.speeds ? *req.speeds : default_rates()).staging_bytes_per_ms()),
      cpu_backend(req.speeds && req.speeds->is_cpu_backend),
      unlimited_device(budgets.device_bytes == 0 || cpu_backend) {}

double DecodeProblem::index_scan_ms() const {
  if (indexer.fixed_scan_overhead_ms > 0.0) return indexer.fixed_scan_overhead_ms;
  if (req.speeds && req.speeds->kv_index_scan_overhead_ms > 0.0) return req.speeds->kv_index_scan_overhead_ms;
  return std::max(0.05, rates.gpu_launch_overhead_ms * 4.0);
}

DecodeFacts::DecodeFacts(const DecodeProblem& p, std::shared_ptr<const ResourceManifest> m, bool kv_indexed)
    : manifest(std::move(m)), problem_(p) {
  if (manifest->objects.empty()) {
    refusal = manifest->refusal.empty()
                  ? "UnifiedPlanner::solve_decode_layout: model emitted empty resource manifest"
                  : "UnifiedPlanner::solve_decode_layout: model refused the manifest: " + manifest->refusal;
    return;
  }
  read_kv(kv_indexed);
  if (!refusal.empty()) return;
  index.emplace(*manifest);
  for (const ResourceObject& o : manifest->objects) {
    if (o.owner.kind != OwnerKind::visit) continue;
    if (o.kind == ObjectKind::kv_draft) {
      draft_kv_bytes += index->committed_bytes(size_t(o.id), p.walk.held_granule_bytes);
    } else if (o.kind == ObjectKind::kv_exact &&
               (strata_visits.count(o.owner.index) != 0 || native_visits.count(o.owner.index) != 0)) {
      indexed_kv_bytes += index->committed_bytes(size_t(o.id), p.walk.held_granule_bytes);
    }
  }
  for (const auto& st : manifest->steps)
    if (st.kind == StepKind::layer && st.physical_layer >= 0) ++layer_visits[st.physical_layer];
  step_work.reserve(manifest->steps.size());
  for (size_t s = 0; s < manifest->steps.size(); ++s) {
    step_work.push_back(work_at(s, p.rows));
    const int layer = manifest->steps[s].physical_layer;
    if (layer >= 0) layer_work.try_emplace(layer, step_work.back());
  }
  read_weights();
  rank_experts();
  read_step_costs();
  read_cache_gains();
}

// All layout candidates for this manifest see the same distribution. A drafter makes
// sequential one-row visits, even when the target verifies several rows together.
void DecodeFacts::read_cache_gains() {
  const auto& req = problem_.req;
  if (!req.expert_heat || req.state.decode_experts >= 0 || cacheable_layers.size() < 2) return;
  const double draft_reads = req.work.speculation ? req.work.draft_share * double(req.work.draft_steps) : 0.0;
  for (int layer : cacheable_layers) {
    const bool target = has_layer_step(layer);
    const auto stats = req.expert_heat->layer_stats(layer);
    if (target && !stats.empirical_prior && !stats.decode_hits) continue;
    const double reads = target ? double(visits_of(layer)) : draft_reads;
    const auto& ids = experts.at(layer);
    // An idle drafter contributes its resident slots to the pool without claiming any hits.
    if (reads <= 0.0) {
      cache_gains[layer].resize(ids.size());
      continue;
    }
    const int top_k = routed_top_k(layer);
    std::vector<double> touch;
    touch.reserve(ids.size());
    for (int id : ids)
      touch.push_back(expert_touch_probability(share[size_t(id)], top_k, target ? problem_.rows : 1));
    auto& gains = cache_gains[layer];
    gains = cache_slot_gains(touch);
    for (double& gain : gains) gain *= reads;
  }
}

// Which visits read their K/V through an index, purely from the manifest: a visit with a low-bit copy, or one whose
// step names an index of the model's own.
void DecodeFacts::read_kv(bool kv_indexed) {
  const ResourceManifest& m = *manifest;
  std::unordered_set<int> kv_visits;
  for (const ResourceObject& o : m.objects) {
    if (o.owner.kind != OwnerKind::visit || o.bytes == 0) continue;
    if (o.kind == ObjectKind::kv_draft) strata_visits.insert(o.owner.index);
    if (o.kind == ObjectKind::kv_exact) kv_visits.insert(o.owner.index);
  }
  for (const auto& st : m.steps) {
    if (st.kind != StepKind::layer || st.visit < 0) continue;
    if (kv_visits.count(st.visit) == 0 || strata_visits.count(st.visit) != 0) continue;
    const interfaces::KvIndexerSpec* spec = m.kv_indexer_of(st);
    if (spec && spec->native && spec->valid()) native_visits.insert(st.visit);
  }
  bool reads_draft = false;
  for (const auto& st : m.steps) {
    for (const auto& u : st.uses) {
      if (!names_object(m, u)) continue;
      const ResourceObject& o = m.objects[size_t(u.object)];
      reads_draft = reads_draft || o.kind == ObjectKind::kv_draft;
      if (o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::visit &&
          (strata_visits.count(o.owner.index) != 0 || native_visits.count(o.owner.index) != 0))
        indexed_kv_read_bytes += u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes;
    }
  }
  if (kv_indexed && (strata_visits.empty() || !reads_draft)) {
    refusal = "model manifest declares no active kv_draft indexer";
    return;
  }
  const PlanRequest& req = problem_.req;
  const KeySet& before = req.state.prev_decode_resident_keys;
  native_kv_was_on_host = !native_visits.empty() && req.work.is_decode_round && req.work.pos_begin > 0 &&
                          !before.empty() &&
                          std::none_of(m.objects.begin(), m.objects.end(), [&](const ResourceObject& o) {
                            return o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::visit &&
                                   native_visits.count(o.owner.index) != 0 && before.count(object_key_of(o)) != 0;
                          });
}

void DecodeFacts::read_weights() {
  const ResourceManifest& m = *manifest;
  for (const ResourceObject& o : m.objects) {
    if (o.bytes == 0) continue;
    switch (o.kind) {
      case ObjectKind::dense_weights: dense.push_back(o.id); break;
      case ObjectKind::head_weights: head.push_back(o.id); break;
      case ObjectKind::drafter_weights: drafter.push_back(o.id); break;
      case ObjectKind::embed_weights: embed.push_back(o.id); break;
      case ObjectKind::expert_group:
        if (o.owner.kind == OwnerKind::layer) experts[o.owner.index].push_back(o.id);
        break;
      default: break;
    }
  }
  const ExpertHeatTable* heat = problem_.req.expert_heat;
  shares.emplace(m, heat);
  share.assign(m.objects.size(), 0.0);
  for (const ResourceObject& o : m.objects)
    if (o.kind == ObjectKind::expert_group) share[size_t(o.id)] = shares->share(o);
  has_heat = (heat && heat->has_any_signal()) ||
             std::any_of(experts.begin(), experts.end(), [&](const auto& kv) { return shares->has_prior(kv.first); });
  for (const auto& [layer, ids] : experts)
    if (takes_expert_cache(problem_, m, layer, ids)) cacheable_layers.insert(layer);
}

// Orders each layer's experts hottest first.  One the device already holds ranks higher by its next swap, spread over
// expert_swap_rounds and in units of what a round that finds it cold pays; the bonus orders only and is no part of the
// probabilities that price a round.  Residents that rounds replace by themselves (a layer with a cache) all stay: a
// hotter expert comes in with the first round that routes to it, for the same copy, as one round's cold reads are at
// least any share.  Such a layer is ranked by what the device holds even without heat.
void DecodeFacts::rank_experts() {
  const ResourceManifest& m = *manifest;
  const RuntimeStateSnapshot& st = problem_.req.state;
  const KeySet& before = st.prev_decode_resident_keys;
  const HardwareSpeeds& sp = problem_.rates;
  const double h2d = std::max(sp.pcie_h2d_bytes_per_ms, 1.0);
  const double pageable_copy = std::max(sp.copy_back_bytes_per_ms(), 1.0);
  const double cold_read = std::max({sp.cpu_cold_bytes_per_ms, sp.host_read_bytes_per_ms, h2d});
  const auto score = [&](const ResourceObject& o) {
    double s = share[size_t(o.id)];
    if (before.empty() || before.count(object_key_of(o)) == 0) return s;
    const int layer = o.owner.index;
    const double swap_ms = double(o.bytes) / (st.pageable_weight(object_key_of(o)) ? pageable_copy : h2d);
    const auto work = layer_work.find(layer);
    const int top_k = work == layer_work.end() ? 8 : std::max(work->second.moe_top_k, 1);
    const double cold_round_ms =
        double(visits_of(layer)) * double(top_k) * double(problem_.rows) * (double(o.bytes) / cold_read);
    if (cold_round_ms > 1e-9) {
      const double rounds =
          cacheable_layers.count(layer) != 0 ? 1.0 : double(problem_.req.amortization.expert_swap_rounds);
      s += swap_ms / (rounds * cold_round_ms);
    }
    return s;
  };
  std::vector<float> order(m.objects.size(), 0.f);
  bonus.assign(m.objects.size(), 0.0);
  for (auto& [layer, ids] : experts) {
    const bool by_score = has_heat || (cacheable_layers.count(layer) != 0 && !before.empty());
    for (int id : ids) {
      const double s = score(m.objects[size_t(id)]);
      bonus[size_t(id)] = std::max(0.0, s - share[size_t(id)]);
      order[size_t(id)] = sort_value(s);
    }
    std::sort(ids.begin(), ids.end(), [&](int a, int b) {
      if (by_score && order[size_t(a)] != order[size_t(b)]) return order[size_t(a)] > order[size_t(b)];
      const uint32_t fa = m.objects[size_t(a)].expert_first, fb = m.objects[size_t(b)].expert_first;
      return fa != fb ? fa < fb : a < b;
    });
  }
}

void DecodeFacts::read_step_costs() {
  const ResourceManifest& m = *manifest;
  const size_t n = m.objects.size();
  dense_visits.assign(n, 0);
  dense_flops_per_row.assign(n, 0.0);
  const auto dense_use = [&](const interfaces::StepUse& u) {
    return names_object(m, u) && m.objects[size_t(u.object)].kind == ObjectKind::dense_weights;
  };
  for (size_t s = 0; s < m.steps.size(); ++s) {
    // A step's GEMM FLOPs belong to the dense weights it reads, split by their bytes.
    const double gemm_row =
        std::max(0.0, step_work[s].compute_flops - step_work[s].attn_flops) / double(problem_.rows);
    uint64_t dense_bytes = 0;
    for (const auto& u : m.steps[s].uses)
      if (dense_use(u)) dense_bytes += m.objects[size_t(u.object)].bytes;
    for (const auto& u : m.steps[s].uses) {
      if (!dense_use(u)) continue;
      ++dense_visits[size_t(u.object)];
      if (dense_bytes > 0)
        dense_flops_per_row[size_t(u.object)] +=
            gemm_row * double(m.objects[size_t(u.object)].bytes) / double(dense_bytes);
    }
  }
  const HardwareSpeeds* sp = problem_.req.speeds;
  const double launch_ms = !sp || sp->is_cpu_backend ? 0.0 : std::max(sp->gpu_launch_overhead_ms, 0.004);
  graph_segment_ms = 2.0 * launch_ms;
  if (launch_ms <= 0.0) return;
  int64_t launches = 0;
  for (const StepWorkEstimate& w : step_work) launches += 2ll * std::max(w.launch_count, 1);
  if (problem_.rows > 1) launches += int64_t(problem_.rows) * 12ll;
  graph_loss_ms = double(launches) * launch_ms;
}

StepWorkEstimate DecodeFacts::work_at(size_t step, int rows) const {
  const PlanRequest& req = problem_.req;
  return req.estimate_step_work ? req.estimate_step_work(*manifest, int(step), rows, problem_.context)
                                : estimate_manifest_step_work(*manifest, int(step), problem_.context);
}

int DecodeFacts::visits_of(int layer) const {
  const auto it = layer_visits.find(layer);
  return it == layer_visits.end() ? 1 : std::max(1, it->second);
}

double DecodeFacts::route_share(const ResourceObject& o) const {
  if (o.kind != ObjectKind::expert_group || o.owner.kind != OwnerKind::layer) return 0.0;
  const int total = shares->total(o.owner.index);
  if (total <= 0) return 0.0;
  return has_heat ? share[size_t(o.id)] : double(std::max<uint32_t>(o.expert_count, 1)) / double(total);
}

// The model's top_k: its layer step's work states it, else the model tree's MoE node (a drafter's own routed layer's),
// else what the in-place reads of the first step that reads its experts imply.
int DecodeFacts::routed_top_k(int layer) const {
  int top_k = 1;
  if (const auto it = layer_work.find(layer); it != layer_work.end()) {
    top_k = std::max(it->second.moe_top_k, 1);
    if (it->second.moe_flops_per_route > 0.0) return top_k;
  }
  const interfaces::BoundModelTree* bound = problem_.req.bound_model;
  if (const int k = tree_routed_top_k(bound ? bound->tree : nullptr, layer); k > 0) return k;
  const ResourceManifest& m = *manifest;
  double whole = 0.0, read = 0.0;
  for (const auto& st : m.steps) {
    // Another layer's step reads that layer's experts alone.
    if (st.kind == StepKind::layer && st.physical_layer != layer) continue;
    for (const auto& u : st.uses) {
      if (!names_object(m, u)) continue;
      const ResourceObject& o = m.objects[size_t(u.object)];
      if (o.kind != ObjectKind::expert_group || o.owner.kind != OwnerKind::layer || o.owner.index != layer) continue;
      whole += double(u.bytes);
      read += double(u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
    }
    if (whole > 0.0) break;
  }
  if (whole > 0.0 && read > 0.0 && read < whole * 0.99) {
    const int total = std::max(shares->total(layer), 1);
    top_k = std::clamp(int(std::llround((read / whole) * double(total) / double(problem_.rows))), 1, total);
  }
  return top_k;
}

}  // namespace flyx::plan
