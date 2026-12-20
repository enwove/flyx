// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/planner/planner.h"

#include "core/interfaces/model.h"
#include <bit>
#include <numeric>
namespace flyx::plan {
using namespace interfaces;
namespace {
int64_t advance(int64_t at, int64_t n) { return at + std::min(n, INT64_MAX - at); }
uint64_t mix(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
int width(const Shape& s) { return s.pass_rows > 0 ? std::min(s.rows, s.pass_rows) : s.rows; }
auto shape_key(const Shape& s) { return std::tuple(s.rows, s.pass_rows, s.sub_rows, s.order); }
}  // namespace
int WorkBatch::program_rows() const { return std::clamp(round_width, 0, INT_MAX - 1) + 1; }
int64_t WorkBatch::post_ctx() const { return advance(std::max<int64_t>(pos_begin, 0), std::max(1, rows)); }
int64_t WorkBatch::decode_guard_rows() const {
  return std::max<int64_t>(FLYX_MAX_WIDE_ROWS, 2LL * std::max(program_rows(), widest_round_rows));
}
int64_t WorkBatch::decode_demand_end(int64_t end) const {
  return advance(std::max<int64_t>(0, end), decode_guard_rows());
}
int64_t WorkBatch::decode_bucket_end(int64_t end, int64_t capacity) const {
  auto demand = decode_demand_end(end);
  return std::min(capacity, advance(demand, (4096 - demand % 4096) % 4096));
}
int64_t WorkBatch::decode_replan_at() const {
  auto end = decode_bucket_end(post_ctx(), max_ctx);
  return end == max_ctx ? end : end - decode_guard_rows() - std::max(1, rows) + 1;
}
uint64_t resident_key_hash(const std::unordered_set<uint64_t>& keys) {
  uint64_t v = mix(keys.size());
  for (auto x : keys) v ^= mix(x + 1);
  return v;
}
void Plan::update_pinned_reads(std::unordered_set<uint64_t>& pinned) const {
  if (!manifest) return;
  for (auto& o : manifest->objects)
    if (is_weight_object_kind(o.kind)) {
      auto k = object_key_of(o);
      if (resolved_host_tier(walk_plan, o.id) == FLYX_RES_HOST_PINNED && host_read_keys.count(k))
        pinned.insert(k);
      else
        pinned.erase(k);
    }
}
void Planner::clear_cache() {
  cache.clear();
  geometries.clear();
}
uint64_t WorkBatch::layout_key() const {
  const bool steady = manifest_phase() == ManifestPhase::decode;
  const auto end = post_ctx();
  uint64_t v = 0;
  auto add = [&](uint64_t x) { v = mix(v + x + 0x9e3779b97f4a7c15ULL); };
  add(steady);
  add(session_id);
  add(max_ctx);
  add(steady ? decode_bucket_end(end, std::max(end, max_ctx)) : end);
  add(rows);
  add(program_rows());
  add(widest_round_rows);
  add(expert_group_size);
  add(speculation);
  add(kv_draft);
  add(kv_fp8);
  add(force_kv_indexed ? 1 + int(*force_kv_indexed) : 0);
  add(allow_host_compute);
  add(force_host_compute);
  if (kv_indexer) {
    auto& k = *kv_indexer;
    for (int x : {k.bits_per_elem, k.block_tokens, k.min_quality_ctx, k.select_denom, k.select_least, k.select_most,
                  k.recent_tokens, k.keep_blocks, int(k.native)})
      add(x);
    add(std::bit_cast<uint64_t>(k.fixed_scan_overhead_ms));
  }
  if (passes) {
    auto& x = *passes;
    add(x.begin);
    add(x.end);
    add(x.align);
    add(x.explicit_chunk);
    add(x.base_chunk);
    add(x.prefill_snapshot);
    add(x.fresh_cut);
    add(x.fresh_last);
    add(x.cut_count);
    for (auto cut : x.cuts) add(cut);
    if (x.limits) {
      add(x.limits->max_rows);
      add(x.limits->max_snap_lag);
    }
  }
  return v;
}
uint64_t Planner::fingerprint(const PlanRequest& r, uint64_t resident) {
  const bool steady = r.work.manifest_phase() == ManifestPhase::decode;
  const auto& a = r.state;
  uint64_t v = r.work.layout_key();
  auto add = [&](uint64_t x) { v = mix(v + x + 0x9e3779b97f4a7c15ULL); };
  if (!steady) add(r.reusable_tree_manifest);
  if (r.estimate_step_work) add(r.estimate_step_work.target_type().hash_code());
  if (r.bound_model) {
    // A manifest provider can bind the same model before and after loading
    // its session tree. Only direct generation depends on the tree address.
    if (!r.build_manifest) {
      add(uintptr_t(r.bound_model->tree));
      add(uintptr_t(r.bound_model->model));
    }
    auto quote = kv_geometry_price_of(r.bound_model->session.kv_geometry.get());
    add(quote.hosted_round_row_bytes);
    add(quote.hosted_prompt_row_bytes);
    add(geometries.key_of(r.bound_model->session.kv_geometry).hash);
  }
  if (r.build_manifest) add(r.build_manifest.target_type().hash_code());
  add(uintptr_t(r.speeds));
  add(uintptr_t(r.expert_heat));
  add(r.speeds ? r.speeds->version : 0);
  add(r.expert_heat ? r.expert_heat->version() : 0);
  add(resident);
  if (a.decode_budgets) {
    add(a.decode_budgets->device_bytes);
    add(a.decode_budgets->pinned_bytes);
    add(a.decode_budgets->ram_bytes);
  }
  add(r.amortization.expert_swap_rounds);
  add(r.amortization.kv_pin_rounds);
  add(r.amortization.kv_switch_rounds);
  add(r.search.max_walks);
  add(r.search.allow_depth_proposal);
  for (auto i : r.search.candidate_pull_ahead) add(i);
  add(r.search.candidate_stage_ahead.size());
  for (auto i : r.search.candidate_stage_ahead) add(i);
  add(a.active_classes_mask);
  add(a.held_granule_bytes);
  add(a.include_lent_in_arena);
  add(a.single_copy_experts);
  add(a.decode_streamed_weights);
  add(a.decode_stream_all);
  add(a.decode_sessions);
  add(a.host_tiers_fixed);
  add(a.pageable_weights_only);
  add(a.budgets.device_bytes);
  add(a.budgets.ram_bytes);
  add(a.budgets.pinned_bytes);
  add(a.budgets.carried_prefill_bytes);
  add(a.active_kv_indexed);
  add(a.weights_on_disk);
  add(resident_key_hash(a.fixed_host_pageable_keys));
  add(resident_key_hash(a.session_pinned_keys));
  add(resident_key_hash(a.other_phase_off_gpu_keys));
  add(resident_key_hash(a.session_resident_keys));
  if (!steady) {
    add(a.max_pass_rows);
    add(a.min_shape_rows);
    add(a.allow_layer_by_layer);
    add(a.active_layout_hash);
    if (a.active_weights) {
      add(a.active_weights->known_classes_mask);
      uint64_t layout = 0;
      for (const auto& [key, weight] : a.active_weights->resident)
        layout ^= mix(key + mix(weight.bytes) + weight.single_copy);
      add(layout);
    }
  }
  for (auto& s : r.candidate_shapes) {
    add(s.rows);
    add(s.pass_rows);
    add(s.sub_rows);
    add(int(s.order));
  }
  return v;
}
namespace {
void collect_locations(Plan& plan) {
  auto& m = *plan.manifest;
  auto& p = plan.walk_plan;
  int last = -1;
  for (auto& o : m.objects)
    if (o.owner.kind == OwnerKind::layer) last = std::max(last, o.owner.index);
  plan.layers.resize(last + 3);
  for (int i = 0; i <= last; ++i) plan.layers[i + 1].physical_layer = i;
  for (auto& o : m.objects) {
    int i = o.id;
    auto k = object_key_of(o);
    bool local = p.keep[i] == Keep::resident,
         cpu = size_t(i) < p.compute_target.size() && p.compute_target[i] == FLYX_RES_COMPUTE_CPU;
    auto loc = cpu ? ObjectLocation::host_compute : ObjectLocation(p.keep[i]);
    plan.object_locations.push_back(loc);
    if (cpu) plan.host_compute_keys.insert(k);
    if (local)
      plan.resident_keys.insert(k);
    else if (p.keep[i] != Keep::lent)
      plan.off_gpu_keys.insert(k);
    if (p.keep[i] == Keep::host_read) plan.host_read_keys.insert(k);
    if (!is_weight_object_kind(o.kind)) continue;
    auto& layer = plan.layers[o.owner.kind == OwnerKind::layer     ? o.owner.index + 1
                              : o.kind == ObjectKind::head_weights ? last + 2
                                                                   : 0];
    if (o.kind != ObjectKind::expert_group) {
      layer.dense_on_device &= local;
      continue;
    }
    layer.cold_on_cpu |= cpu;
    for (uint32_t j = 0; j < std::max(1u, o.expert_count); ++j) {
      (local ? layer.resident_expert_ids : layer.host_expert_ids).push_back(o.expert_first + j);
      ++layer.total_experts;
      layer.resident_experts += local;
    }
  }
  std::map<int, int> visits;
  for (auto& step : m.steps)
    if (step.kind == StepKind::layer && step.visit >= 0 && step.physical_layer >= 0)
      visits.emplace(step.visit, step.physical_layer);
  if (!visits.empty()) {
    auto physical = std::move(plan.layers);
    plan.layers.push_back(physical.front());
    for (auto [visit, layer] : visits) {
      if (layer <= last)
        plan.layers.push_back(physical[layer + 1]);
      else
        plan.layers.emplace_back().physical_layer = layer;
    }
    plan.layers.push_back(physical.back());
  }
}
}  // namespace
Plan Planner::plan(const PlanRequest& r) {
  Plan best;
  const auto& w = r.work;
  const auto& state = r.state;
  const auto end = w.post_ctx();
  const bool steady = w.manifest_phase() == ManifestPhase::decode;
  const auto range = w.passes.value_or(PassInputs{w.pos_begin, end});
  if (range.begin != w.pos_begin || range.end != end || w.pos_begin < 0) {
    best.error = "pass limits do not describe the requested rows";
    return best;
  }
  const bool live_limits = w.passes && !range.limits && range.base_chunk > 0 && w.rows > range.base_chunk;
  const bool reusable = r.use_cache && !live_limits && !r.hand_plan_override && !r.evaluated_shapes;
  if ((!r.build_manifest && (!r.bound_model || !r.bound_model->model)) || w.rows <= 0 || !r.amortization.valid()) {
    best.error = "missing model manifest or invalid work";
    return best;
  }
  const auto key = reusable ? fingerprint(r, resident_key_hash(state.prev_decode_resident_keys)) : 0;
  if (reusable) {
    auto it = cache.find(key);
    if (it != cache.end()) {
      bool fits = !steady || state.active_phase != 1 || !state.active_layout_hash ||
                  it->second.result->layout_hash == state.active_layout_hash;
      if (r.budget_for_shape)
        for (auto& [s, b] : it->second.parts) {
          auto now = r.budget_for_shape(s);
          if (!now || now->device_bytes != b.device_bytes || now->ram_bytes != b.ram_bytes ||
              now->pinned_bytes != b.pinned_bytes || now->carried_prefill_bytes != b.carried_prefill_bytes) {
            fits = false;
            break;
          }
        }
      if (fits) {
        ++hit[steady];
        best = *it->second.result;
        // The layout is bucketed, the execution cursor is always exact.
        if (best.passes.inputs().begin != range.begin &&
            PassSplit::make(range, best.shape, {}, &best.passes, &best.error) != SplitStatus::ok)
          best.ok = false;
        best.cached = it->second.result;
        best.cache_hit = true;
        best.solver_walks_evaluated = 0;
        best.depth_probe_walks = 0;
        return best;
      }
    }
  }
  ++miss[steady];
  HardwareProbe fallback_rates;
  if (!r.speeds) fallback_rates = HardwareProbe::conservative_defaults();
  const auto& hw = r.speeds ? *r.speeds : fallback_rates;
  std::vector<Shape> shapes = r.candidate_shapes;
  if (r.hand_plan_override) {
    auto shape = r.hand_plan_override->shape;
    shape.rows = w.rows;
    shape.pass_rows = shape.pass_rows > 0 ? std::min(shape.pass_rows, w.rows) : w.rows;
    shape.sub_rows = std::min(shape.sub_rows, shape.pass_rows);
    shapes = {shape};
  }
  if (shapes.empty()) {
    int max_rows = state.max_pass_rows;
    if (w.passes && w.passes->limits && w.passes->limits->max_rows > 0) {
      int limit = std::max(w.passes->base_chunk, w.passes->limits->max_rows);
      if (limit > 0) max_rows = max_rows > 0 ? std::min(max_rows, limit) : limit;
    }
    shapes = default_candidate_shapes(w.rows, state.min_shape_rows, max_rows);
  }
  std::map<decltype(shape_key({})), std::optional<Limits>> limits;
  Entry entry;
  auto budget = [&](const Shape& s) {
    if (steady || !r.budget_for_shape)
      return std::optional<Limits>(steady && state.decode_budgets ? *state.decode_budgets : state.budgets);
    auto [it, added] = limits.try_emplace(shape_key(s));
    if (added) {
      it->second = r.budget_for_shape(s);
      if (it->second) entry.parts.emplace_back(s, *it->second);
    }
    return it->second;
  };
  std::vector<bool> indexing{false};
  bool paged_off =
      r.bound_model && r.bound_model->session.kv_geometry && r.bound_model->session.kv_geometry->paged_kv_off();
  if (w.kv_draft && !paged_off) {
    if (w.force_kv_indexed)
      indexing = {*w.force_kv_indexed};
    else if (auto spec = w.kv_indexer.value_or(KvIndexerSpec{});
             spec.valid() && (end >= spec.min_quality_ctx || state.active_kv_indexed))
      indexing.push_back(true);
  }
  using MKey = std::tuple<int64_t, int, int, ManifestOrder, bool>;
  std::map<MKey, std::shared_ptr<const ResourceManifest>> manifests;
  auto get = [&](const ManifestRequest& mr) {
    auto [it, inserted] = manifests.try_emplace({mr.pos_begin, mr.rows, mr.sub_rows, mr.order, mr.kv_indexed});
    if (inserted) {
      auto m = r.build_manifest ? r.build_manifest(mr) : r.bound_model->model->generate_tree_manifest(mr).manifest;
      if (m.refusal.empty()) m.refusal = fixed_objects_quote_refusal(m, mr.kv_geometry.get());
      it->second = std::make_shared<const ResourceManifest>(std::move(m));
    }
    return it->second;
  };
  size_t remaining = r.search.max_walks, total_walks = 0;
  bool exhausted = false;
  if (r.evaluated_shapes) r.evaluated_shapes->clear();
  for (auto& shape : shapes)
    for (bool indexed : indexing) {
      if (!shape.pass_rows) shape.pass_rows = shape.rows;
      if (!state.allow_layer_by_layer && shape.order == ManifestOrder::layer_by_layer) continue;
      ShapeCandidateSummary summary;
      summary.shape = shape;
      auto record = [&](std::string msg) {
        summary.error = std::move(msg);
        if (!best.ok) best.error = summary.error;
        if (r.evaluated_shapes) r.evaluated_shapes->push_back(summary);
      };
      if (r.search.max_walks && !remaining) {
        exhausted = summary.budget_exhausted = true;
        record("walk budget exhausted");
        continue;
      }
      if (shape.rows != w.rows || width(shape) < 1) {
        record("plan rows mismatch");
        continue;
      }
      auto cap = budget(shape);
      if (!cap) {
        record("shape budget unavailable");
        continue;
      }
      auto mr = manifest_request(w, shape, r.bound_model, end, indexed);
      auto m = get(mr);
      if (!m->refusal.empty()) {
        record(m->refusal);
        continue;
      }
      if (mr.sub_rows > 0 && w.passes && w.passes->limits && w.passes->limits->max_rows > 0 &&
          mr.rows > std::max(w.passes->base_chunk, w.passes->limits->max_rows) &&
          std::none_of(m->steps.begin(), m->steps.end(), [](auto& s) { return s.slice > 0; })) {
        record("manifest did not split the requested sub-batches");
        continue;
      }
      PlacementInput in;
      in.request = &r;
      in.manual = r.hand_plan_override;
      in.contract = {int(mr.phase == ManifestPhase::decode),
                     state.active_classes_mask,
                     state.vmm_cost,
                     state.held_granule_bytes,
                     state.include_lent_in_arena,
                     cap->carried_prefill_bytes};
      in.access = access_rules(mr, r);
      in.weight_fallback = in.access.streams(ObjectKind::expert_group) ? Keep::streamed : Keep::host_read;
      in.kv_indexed = indexed;
      in.manifest = m.get();
      in.shape = shape;
      in.budgets = *cap;
      in.stream_arena_kind_mask = state.active_classes_mask;
      in.single_copy_experts = state.single_copy_experts;
      in.include_lent_in_arena = pass_walk_options(in.contract).include_lent_in_arena;
      in.pack_resident_weights_in_pool = true;
      in.held_granule_bytes = move_in_granule_bytes(state.vmm_cost, state.held_granule_bytes);
      in.candidate_pull_ahead = r.search.candidate_pull_ahead;
      in.candidate_stage_ahead = r.search.candidate_stage_ahead;
      in.max_walks = remaining;
      in.model_name = r.model_name;
      in.emit_hand_plan_json = false;
      in.formula = costs;
      in.work.resize(m->steps.size());
      in.stage_rounds.round_rows = in.access.stage_rows;
      auto estimate = [&](int i, int rows, int64_t pos) {
        if (in.access.rows)
          pos = in.access.position;
        else if (m->steps[i].pos_begin < 0)
          pos += in.access.position;
        auto& work = in.work[i];
        work = r.estimate_step_work ? r.estimate_step_work(*m, i, rows, pos) : estimate_manifest_step_work(*m, i, pos);
        auto layer = m->steps[i].physical_layer;
        if (layer >= 0) in.stage_rounds.top_k_by_layer.try_emplace(layer, work.moe_top_k);
        return work;
      };
      if (!build_step_speeds_from_hardware(*m, hw, estimate, &in.speeds, &summary.error, r.expert_heat,
                                           in.access.rows)) {
        record(summary.error);
        continue;
      }
      in.speeds.vmm = state.vmm_cost;
      for (auto& o : m->objects) {
        auto k = object_key_of(o);
        bool weight = is_weight_object_kind(o.kind);
        in.must_be_resident.push_back(state.session_resident_keys.contains(k));
        in.pinned_in_other_phase.push_back(state.session_pinned_keys.contains(k));
        in.moves_off_device_in_other_phase.push_back(state.other_phase_off_gpu_keys.contains(k));
        if (state.weight_tiers_fixed()) in.fixed_host_pageable.push_back(weight && state.pageable_weight(k));
      }
      in.price_move_in = bool(state.active_weights);
      PassSplit split;
      if (PassSplit::make(range, shape, [] { return PassLimits{}; }, &split, &summary.error) != SplitStatus::ok) {
        record(summary.error);
        continue;
      }
      PassPricingInputs pi;
      pi.split = &split;
      pi.source_manifest = m;
      pi.source_speeds = &in.speeds;
      pi.stage_rounds = in.stage_rounds;
      pi.launch_rows = mr.round_rows;
      pi.kv_geometry = mr.kv_geometry;
      pi.budgets = *cap;
      pi.budget_for_shape = budget;
      pi.pass_manifest = [&](const RowPass& step) {
        if (step.pos == w.pos_begin && step.rows == mr.rows && step.order == mr.order && step.sub_rows == mr.sub_rows)
          return m;
        auto part = w;
        part.pos_begin = step.pos;
        part.rows = step.rows;
        part.passes = range;
        return get(manifest_request(part, pass_shape(step), r.bound_model, end, indexed));
      };
      pi.contract = in.contract;
      pi.estimate_step_work = r.estimate_step_work;
      pi.speeds = &hw;
      pi.heat = r.expert_heat;
      if (!steady) pi.decode_resident_keys = &state.prev_decode_resident_keys;
      pi.facts.session_pinned_keys = &state.session_pinned_keys;
      pi.facts.other_phase_off_gpu_keys = &state.other_phase_off_gpu_keys;
      pi.facts.fixed = state.host_tiers_fixed;
      pi.facts.fixed_pageable_keys = &state.fixed_host_pageable_keys;
      if (state.active_weights || state.weights_on_disk || !steady)
        pi.move_in_source = [&](const ResourceManifest& pass) {
          std::vector<uint8_t> source(pass.objects.size(), kMoveInNoDeviceCopy);
          for (auto& o : pass.objects)
            if (is_weight_object_kind(o.kind)) {
              auto& kind = source[o.id];
              kind = state.weights_on_disk ? kMoveInDisk : kMoveInUnknown;
              if (state.active_weights) {
                const auto& active = state.active_weights->resident;
                if (auto it = active.find(object_key_of(o)); it != active.end())
                  kind = it->second.single_copy ? kMoveInDeviceOnly : kMoveInDeviceCopy;
                else if (!state.weights_on_disk)
                  kind = kMoveInNoDeviceCopy;
              }
            }
          return source;
        };
      auto pricing = std::make_shared<PassPricing>(pi);
      in.build_pricing = [&](auto&, auto&) { return pricing; };
      // All legal host paths and depths compete on this exact pass schedule.
      PlacementResult result;
      size_t walks = 0;
      bool truncated = false;
      auto consider = [&] {
        auto trial = choose_placement(in);
        walks += trial.walks_evaluated;
        truncated |= trial.budget_exhausted;
        if (!result.ok || (trial.ok && trial.timing.total_ms < result.timing.total_ms)) {
          result = std::move(trial);
          return result.ok;
        }
        return false;
      };
      consider();
      if (in.access.maps(ObjectKind::expert_group) && in.weight_fallback == Keep::streamed && !in.manual &&
          (state.decode_budgets || !state.current_layers.empty()) && (!result.ok || result.walk_result.h2d_total) &&
          (!remaining || remaining > walks)) {
        in.weight_fallback = Keep::host_read;
        if (remaining) in.max_walks = remaining - walks;
        if (!consider()) in.weight_fallback = Keep::streamed;
      }
      Plan p;
      if (result.ok && !in.manual && !state.weights_on_disk && r.search.allow_depth_proposal && !r.search.max_walks &&
          r.search.candidate_pull_ahead.empty() && r.search.candidate_stage_ahead.empty() &&
          r.candidate_shapes.empty() && result.walk_result.h2d_total) {
        auto proposal =
            propose_deeper_depth(*m, result.walk_plan, result.walk_result, in.speeds, pricing->max_pull_ahead());
        if (proposal) {
          p.depth_probe_pull = proposal->pull_ahead;
          p.depth_probe_stage = proposal->stage_ahead;
          in.candidate_pull_ahead = {proposal->pull_ahead};
          in.candidate_stage_ahead = {proposal->stage_ahead};
          in.max_walks = result.walks_evaluated;
          const auto before = walks;
          p.depth_probe_won = consider();
          p.depth_probe_walks = walks - before;
          p.depth_probe_truncated = truncated;
          truncated = false;
        }
      }
      total_walks += walks;
      exhausted |= truncated;
      result.walks_evaluated = walks;
      result.budget_exhausted = truncated;
      remaining -= std::min(remaining, result.walks_evaluated);
      summary.walks_evaluated = result.walks_evaluated;
      summary.budget_exhausted = result.budget_exhausted;
      summary.fail_kind = result.fail_kind;
      if (!result.ok) {
        if (!best.ok && result.walk_result.valid) {
          best.manifest = m;
          best.walk_plan = std::move(result.walk_plan);
          best.walk_result = std::move(result.walk_result);
        }
        record(in.manual ? "manual plan does not fit its passes: " + result.error : result.error);
        continue;
      }
      auto& time = result.timing;
      auto cost = time.total_ms;
      summary.total_ms = cost;
      summary.pass_ms = time.pass_ms;
      summary.feasible = true;
      summary.compute_ms = time.compute_total_ms;
      summary.move_in_ms = time.move_in.ms;
      summary.exposed_transfer_ms = time.exposed_transfer_total_ms;
      summary.held_vram_bytes = result.held_vram_bytes;
      summary.pinned_peak_bytes = result.pinned_peak_bytes;
      summary.resident_weight_bytes = result.resident_weight_bytes;
      summary.resident_weight_objects = result.resident_weight_objects;
      summary.pull_ahead = result.walk_plan.pull_ahead;
      summary.stage_ahead = result.walk_plan.stage_ahead;
      summary.h2d_total_bytes = result.walk_result.h2d_total;
      summary.d2h_total_bytes = result.walk_result.d2h_total;
      record({});
      if (best.ok && cost >= best.total_cost_ms) continue;
      p.passes = split;
      p.ok = true;
      p.phase = in.contract.phase;
      p.shape = shape;
      p.manifest = m;
      p.manifest_req = mr;
      p.kv_indexed = indexed;
      p.walk_plan = std::move(result.walk_plan);
      p.walk_result = std::move(result.walk_result);
      p.hand_plan = std::move(result.hand_plan);
      p.manual_origin = in.manual != nullptr;
      p.move_in = time.move_in;
      p.move_in_ms = p.move_in.ms;
      p.exec_ms = time.pass_ms;
      p.move_to_decode_ms = time.ttft_ms - time.pass_ms;
      p.total_cost_ms = cost;
      p.walk_arena_mask = in.manual ? 0 : in.stream_arena_kind_mask;
      p.walk_include_lent = in.include_lent_in_arena;
      p.walk_granule_bytes = in.held_granule_bytes;
      p.walk_carried_prefill_bytes = cap->carried_prefill_bytes;
      p.solver_exact = result.exact;
      collect_locations(p);
      p.pageable_stage_rounds = std::move(in.stage_rounds);
      if (!p.walk_result.pageable_stage_bytes) p.pageable_stage_rounds = {};
      p.held_peak_bytes = walk_device_need(p.walk_result);
      if (state.decode_streamed_weights && in.access.stage_rows)
        for (auto& o : m->objects)
          if (o.kind == ObjectKind::dense_weights && p.walk_plan.keep[o.id] == Keep::streamed)
            p.decode_ring_bytes = std::max(p.decode_ring_bytes, 2 * ceil_granules(o.bytes, 256) * 256);
      p.layout_hash = pass_layout_hash(*m, p.walk_plan, shape, p.phase, state.active_classes_mask, indexed);
      best = std::move(p);
    }
  best.solver_walks_evaluated = total_walks;
  best.solver_budget_exhausted = exhausted;
  if (exhausted) best.solver_exact = false;
  if (!best.ok) {
    if (best.error.empty()) best.error = "no feasible row shape";
    return best;
  }
  if (reusable) {
    if (cache.size() >= 32) cache.clear();
    entry.result = std::make_shared<const Plan>(best);
    best.cached = entry.result;
    cache[key] = entry;
    if (steady) cache[fingerprint(r, resident_key_hash(best.resident_keys))] = std::move(entry);
  }
  return best;
}
}  // namespace flyx::plan
