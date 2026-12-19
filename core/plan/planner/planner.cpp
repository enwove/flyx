// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/planner/planner.h"

#include "core/interfaces/model.h"
#include <bit>
#include <numeric>
namespace flyx::plan {
using namespace interfaces;
namespace {
int64_t advance(int64_t at, int64_t n) {
  return at + std::min(n, INT64_MAX - at);
}
uint64_t mix(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
int width(const Shape& s) {
  return s.pass_rows > 0 ? std::min(s.rows, s.pass_rows) : s.rows;
}
auto shape_key(const Shape& s) {
  return std::tuple(s.rows, s.pass_rows, s.sub_rows, s.order);
}
}  // namespace
int WorkBatch::program_rows() const {
  return std::max({1, required_rows, round_width + 1});
}
int64_t WorkBatch::post_ctx() const {
  return advance(std::max<int64_t>(pos_begin, 0), std::max(1, rows));
}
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
ManifestRequest manifest_request(const WorkBatch& w, const Shape& s, const BoundModelTree* tree, int64_t end,
                                 bool indexed) {
  ManifestRequest r;
  const bool atomic = w.required_rows > 0;
  r.rows = r.pass_rows = atomic ? 1 : width(s);
  r.phase = atomic ? ManifestPhase::decode : ManifestPhase::prefill;
  r.order = s.order;
  r.sub_rows = s.order == ManifestOrder::layer_by_layer && s.sub_rows < r.rows ? s.sub_rows : 0;
  r.session_id = w.session_id;
  r.round_rows = atomic ? w.program_rows() : 1;
  r.speculation = w.speculation;
  r.kv_fp8 = w.kv_fp8;
  r.kv_draft = w.kv_draft;
  r.kv_indexed = indexed;
  r.expert_group = w.expert_group_size > 0 ? w.expert_group_size : 8;
  if (tree) r.kv_geometry = tree->session.kv_geometry;
  r.context = std::max({w.max_ctx, w.post_ctx(), end});
  r.pos_begin = atomic ? std::max<int64_t>(0, w.decode_bucket_end(end, r.context) - r.round_rows)
                       : std::max<int64_t>(0, w.pos_begin);
  return r;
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
uint64_t Planner::fingerprint(const PlanRequest& r, int64_t end, uint64_t resident, bool fixed) {
  auto& w = r.work;
  auto& a = r.state;
  uint64_t v = 0;
  auto add = [&](uint64_t x) { v = mix(v + x + 0x9e3779b97f4a7c15ULL); };
  add(fixed);
  if (!fixed) add(r.reusable_tree_manifest);
  add(w.session_id);
  add(w.max_ctx);
  add(fixed ? w.decode_bucket_end(end, std::max(end, w.max_ctx)) : end);
  add(w.rows);
  add(w.program_rows());
  add(w.widest_round_rows);
  add(w.expert_group_size);
  add(w.speculation);
  add(w.kv_draft);
  add(w.kv_fp8);
  add(w.force_kv_indexed ? 1 + int(*w.force_kv_indexed) : 0);
  add(w.allow_host_compute);
  add(w.force_host_compute);
  if (w.kv_indexer) {
    auto& k = *w.kv_indexer;
    for (int x : {k.bits_per_elem, k.block_tokens, k.min_quality_ctx, k.select_denom, k.select_least, k.select_most,
                  k.recent_tokens, k.keep_blocks, int(k.native)})
      add(x);
    add(std::bit_cast<uint64_t>(k.fixed_scan_overhead_ms));
  }
  if (r.bound_model) {
    // A manifest provider can bind the same model before and after loading
    // its session tree. Only direct generation depends on the tree address.
    if (!fixed && !r.build_manifest) {
      add(uintptr_t(r.bound_model->tree));
      add(uintptr_t(r.bound_model->model));
    } else if (!fixed)
      add(r.build_manifest.target_type().hash_code());
    auto quote = kv_geometry_price_of(r.bound_model->session.kv_geometry.get());
    add(quote.hosted_round_row_bytes);
    add(quote.hosted_prompt_row_bytes);
    add(geometries.key_of(r.bound_model->session.kv_geometry).hash);
  }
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
  if (!fixed) {
    add(a.max_prefill_rows);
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
  if (w.prefill_passes) {
    auto& x = *w.prefill_passes;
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
  for (auto& s : r.candidate_shapes) {
    add(s.rows);
    add(s.pass_rows);
    add(s.sub_rows);
    add(int(s.order));
  }
  return v;
}
std::shared_ptr<const Plan> Planner::plan(const PlanRequest& r, Lookup lookup) {
  if (!r.work.required_rows) return {};
  auto it = cache.find(mix(fingerprint(r, r.work.post_ctx(), lookup.resident, true) ^ r.state.active_layout_hash));
  if (it == cache.end() || it->second.result->layout_hash != r.state.active_layout_hash) return {};
  ++hit[1];
  return it->second.result;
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
Plan Planner::plan(const PlanRequest& r, std::optional<Capacity> reserve) {
  Plan best;
  auto w = r.work;
  auto& state = r.state;
  if (reserve) w.required_rows = w.program_rows();
  const bool fixed = w.required_rows > 0;
  const int64_t end = reserve ? reserve->end : w.post_ctx();
  if (!fixed && !w.prefill_passes) {
    auto& range = w.prefill_passes.emplace();
    range.begin = w.pos_begin;
    range.end = end;
  }
  const auto resident = resident_key_hash(state.prev_decode_resident_keys);
  // A launch only borrows its already-published layout. Full solves also
  // distinguish the manifest provider, which may be tree-less at load.
  auto solve_key = [&](uint64_t placements) {
    auto k = fingerprint(r, end, placements, fixed);
    if (!fixed) return k;
    auto provider = r.build_manifest ? r.build_manifest.target_type().hash_code()
                    : r.bound_model  ? uintptr_t(r.bound_model->model)
                                     : 0;
    return mix(k ^ provider);
  };
  const auto key = solve_key(resident);
  const bool reusable = (!reserve || reserve->cache) && !r.hand_plan_override && !r.evaluated_shapes;
  if ((!r.build_manifest && (!r.bound_model || !r.bound_model->model)) || w.rows <= 0 || !r.amortization.valid()) {
    best.error = "missing model manifest or invalid work";
    return best;
  }
  if (reusable) {
    auto it = cache.find(key);
    if (it != cache.end()) {
      bool fits = true;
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
        ++hit[fixed];
        best = *it->second.result;
        best.cache_hit = true;
        return best;
      }
    }
  }
  ++miss[fixed];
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
  if (fixed) shapes = {{w.program_rows(), ManifestOrder::pass_by_pass, 0, w.program_rows()}};
  if (shapes.empty()) {
    int max_rows = state.max_prefill_rows;
    if (w.prefill_passes && w.prefill_passes->limits) {
      int limit = std::max(w.prefill_passes->base_chunk, w.prefill_passes->limits->max_rows);
      if (limit > 0) max_rows = max_rows > 0 ? std::min(max_rows, limit) : limit;
    }
    shapes = default_candidate_shapes(w.rows, state.min_shape_rows, max_rows);
  }
  std::map<decltype(shape_key({})), std::optional<Limits>> limits;
  Entry entry;
  auto budget = [&](const Shape& s) {
    if (fixed || !r.budget_for_shape)
      return std::optional<Limits>(fixed && state.decode_budgets ? *state.decode_budgets : state.budgets);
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
    else if (!w.kv_indexer || (w.kv_indexer->valid() && end >= w.kv_indexer->min_quality_ctx))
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
  size_t remaining = r.search.max_walks;
  if (r.evaluated_shapes) r.evaluated_shapes->clear();
  for (auto& shape : shapes)
    for (bool indexed : indexing) {
      if (!state.allow_layer_by_layer && shape.order == ManifestOrder::layer_by_layer) continue;
      ShapeCandidateSummary summary;
      summary.shape = shape;
      auto record = [&](std::string msg) {
        summary.error = std::move(msg);
        if (!best.ok) best.error = summary.error;
        if (r.evaluated_shapes) r.evaluated_shapes->push_back(summary);
      };
      if (r.search.max_walks && !remaining) {
        summary.budget_exhausted = true;
        record("walk budget exhausted");
        continue;
      }
      if (!fixed && shape.rows != w.rows) {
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
      if (mr.sub_rows > 0 && w.prefill_passes && w.prefill_passes->limits && w.prefill_passes->limits->max_rows > 0 &&
          mr.rows > std::max(w.prefill_passes->base_chunk, w.prefill_passes->limits->max_rows) &&
          std::none_of(m->steps.begin(), m->steps.end(), [](auto& s) { return s.slice > 0; })) {
        record("manifest did not split the requested sub-batches");
        continue;
      }
      PlacementInput in;
      in.request = &r;
      in.manual = r.hand_plan_override;
      in.fixed_program = fixed;
      in.kv_indexed = indexed;
      in.manifest = m.get();
      in.shape = shape;
      in.budgets = *cap;
      in.stream_arena_kind_mask = state.active_classes_mask;
      in.single_copy_experts = state.single_copy_experts;
      in.include_lent_in_arena = !fixed && state.include_lent_in_arena;
      in.pack_resident_weights_in_pool = true;
      in.held_granule_bytes = move_in_granule_bytes(state.vmm_cost, state.held_granule_bytes);
      in.candidate_pull_ahead = r.search.candidate_pull_ahead;
      in.candidate_stage_ahead = r.search.candidate_stage_ahead;
      in.max_walks = remaining;
      in.model_name = r.model_name;
      in.emit_hand_plan_json = false;
      in.formula = costs;
      in.work.resize(m->steps.size());
      in.stage_rounds.round_rows = std::max(w.program_rows(), w.widest_round_rows);
      auto estimate = [&](int i, int rows, int64_t pos) {
        if (fixed) {
          pos = end;
          rows = w.program_rows();
        } else if (m->steps[i].pos_begin < 0)
          pos += w.pos_begin;
        auto& work = in.work[i];
        work = r.estimate_step_work ? r.estimate_step_work(*m, i, rows, pos) : estimate_manifest_step_work(*m, i, pos);
        auto layer = m->steps[i].physical_layer;
        if (layer >= 0) in.stage_rounds.top_k_by_layer.try_emplace(layer, work.moe_top_k);
        return work;
      };
      if (!build_step_speeds_from_hardware(*m, hw, estimate, &in.speeds, &summary.error)) {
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
        in.decode_resident_in_other_phase.push_back(!fixed && state.prev_decode_resident_keys.contains(k));
        if (state.weight_tiers_fixed()) in.fixed_host_pageable.push_back(weight && state.pageable_weight(k));
        uint8_t src = kMoveInUnpriced;
        if (weight && state.active_weights) {
          auto it = state.active_weights->resident.find(k);
          if (it != state.active_weights->resident.end())
            src = it->second.single_copy ? kMoveInDeviceOnly : kMoveInDeviceCopy;
          else
            src = state.weights_on_disk ? kMoveInDisk : kMoveInNoDeviceCopy;
        }
        in.move_in_source.push_back(src);
      }
      in.price_move_in = bool(state.active_weights);
      PrefillPassSplit split;
      if (!fixed && w.prefill_passes) {
        if (PrefillPassSplit::make(*w.prefill_passes, shape, {}, &split, &summary.error) != PrefillSplitStatus::ok) {
          record(summary.error);
          continue;
        }
        in.build_prefill_pricing = [&](auto&, auto&) {
          PrefillPricingInputs pi;
          pi.split = &split;
          pi.source_manifest = m;
          pi.kv_geometry = mr.kv_geometry;
          pi.budgets = *cap;
          pi.budget_for_shape = budget;
          pi.pass_manifest = [&](const PrefillPass& step) {
            auto part = w;
            part.pos_begin = step.pos;
            part.rows = step.rows;
            auto pass = manifest_request(part, prefill_pass_shape(step), r.bound_model, end, indexed);
            return get(pass);
          };
          pi.contract = {0,
                         state.active_classes_mask,
                         state.vmm_cost,
                         in.held_granule_bytes,
                         in.include_lent_in_arena,
                         cap->carried_prefill_bytes};
          pi.estimate_step_work = [&](const ResourceManifest& part, int i, int rows, int64_t pos) {
            if (&part == m.get() && r.reusable_tree_manifest) return in.work[i];
            return r.estimate_step_work ? r.estimate_step_work(part, i, rows, pos)
                                        : estimate_manifest_step_work(part, i, pos);
          };
          pi.speeds = &hw;
          pi.decode_resident_keys = &state.prev_decode_resident_keys;
          pi.facts.session_pinned_keys = &state.session_pinned_keys;
          pi.facts.other_phase_off_gpu_keys = &state.other_phase_off_gpu_keys;
          pi.facts.fixed = state.host_tiers_fixed;
          pi.facts.fixed_pageable_keys = &state.fixed_host_pageable_keys;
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
          return std::make_shared<PrefillPricing>(pi);
        };
      }
      auto result = choose_placement(in);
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
      if (mr.kv_geometry && fixed) {
        auto& geometry = *mr.kv_geometry;
        const auto prefix = hosted_sparse_prefix(*m, geometry);
        double fetched = geometry.hosted_fetch_bytes(prefix, w.pos_begin, w.program_rows(), true);
        auto extra = hosted_fetch_ms(fetched, hw);
        time.ttft_ms += extra;
        time.pass_ms += extra;
      }
      auto cost = costs.total_ms(time.ttft_ms, time.move_in.ms);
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
      Plan p;
      p.ok = true;
      p.phase = int(fixed);
      p.is_decode_layout = fixed;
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
      p.prefill_solver_walks_evaluated = result.walks_evaluated;
      p.prefill_solver_budget_exhausted = result.budget_exhausted;
      p.prefill_solver_exact = result.exact;
      collect_locations(p);
      p.pageable_stage_rounds = std::move(in.stage_rounds);
      if (!p.walk_result.pageable_stage_bytes) p.pageable_stage_rounds = {};
      p.held_peak_bytes = walk_device_need(p.walk_result);
      if (fixed)
        for (auto& o : m->objects)
          if (o.kind == ObjectKind::dense_weights && p.walk_plan.keep[o.id] == Keep::streamed)
            p.decode_ring_bytes = std::max(p.decode_ring_bytes, 2 * ceil_granules(o.bytes, 256) * 256);
      p.layout_hash = pass_layout_hash(*m, p.walk_plan, shape, p.phase, state.active_classes_mask, indexed);
      best = std::move(p);
    }
  if (!best.ok) {
    if (best.error.empty()) best.error = "no feasible row shape";
    return best;
  }
  if (reusable) {
    if (cache.size() >= 32) cache.clear();
    entry.result = std::make_shared<const Plan>(best);
    cache[key] = entry;
    if (fixed) {
      auto placed = resident_key_hash(best.resident_keys);
      cache[solve_key(placed)] = entry;
      cache[mix(fingerprint(r, end, placed, true) ^ best.layout_hash)] = entry;
    }
  }
  return best;
}
}  // namespace flyx::plan
