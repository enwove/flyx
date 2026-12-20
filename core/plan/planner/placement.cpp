// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/planner/placement.h"

#include "core/plan/planner/planner.h"
#include <map>
#include <numeric>
#include <set>
namespace flyx::plan {
using namespace interfaces;
namespace {
bool flag(const std::vector<uint8_t>& a, int i) { return size_t(i) < a.size() && a[i]; }
void summarize(PlacementResult& r, const ResourceManifest& m) {
  for (auto& o : m.objects) {
    auto k = r.walk_plan.keep[o.id];
    if (o.kind == ObjectKind::row_result) {
      if (k == Keep::streamed && !flag(r.walk_plan.hold_between_uses, o.id))
        ++r.spilled_row_result_objects;
      else
        ++r.held_row_result_objects;
    }
    if (!is_weight_object_kind(o.kind)) continue;
    if (k == Keep::resident) {
      r.resident_weight_bytes += o.bytes;
      ++r.resident_weight_objects;
    } else if (resolved_host_tier(r.walk_plan, o.id) == FLYX_RES_HOST_PAGEABLE) {
      r.streamed_pageable_weight_bytes += o.bytes;
      ++r.streamed_pageable_weight_objects;
    } else {
      r.streamed_pinned_weight_bytes += o.bytes;
      ++r.streamed_pinned_weight_objects;
    }
  }
  r.row_result_pinned_peak_bytes = r.walk_result.host_peak_by_kind[int(ObjectKind::row_result)];
}
}  // namespace
std::vector<Shape> default_candidate_shapes(int rows, int minimum, int max_sub, LayerSliceLimits slices) {
  std::vector<Shape> result;
  if (rows < 1) return result;
  int largest = max_sub > 0 ? std::min(max_sub, rows) : rows;
  int floor = std::clamp(minimum, 1, largest);
  const int alignment = std::max(slices.alignment, 1);
  int boundary = 0;
  if (slices.count > 0) {
    int need = 1 + (rows - 1) / slices.count;
    auto aligned = int64_t(1 + (need - 1) / alignment) * alignment;
    if (aligned <= largest) boundary = int(aligned);
  }
  int last = rows;
  auto include_slice = [&](int width) {
    if (width > 0 && width < last && (!slices.count || (boundary && width >= boundary))) {
      result.push_back({rows, ManifestOrder::layer_by_layer, width, 0});
      last = width;
    }
  };
  for (int w = largest;; w = std::max(floor, w / 2)) {
    result.push_back({rows, ManifestOrder::pass_by_pass, 0, w == rows ? 0 : w});
    if (w < rows) include_slice(w - w % alignment);
    if (w == floor) break;
  }
  include_slice(boundary);
  return result;
}
PlacementResult choose_placement(const PlacementInput& in) try {
  PlacementResult best;
  if (!in.manifest) {
    std::vector<ShapeCandidateSummary> reports;
    auto shapes = in.candidate_shapes.empty()
                      ? default_candidate_shapes(in.shape.rows, in.min_shape_rows, in.max_shape_rows)
                      : in.candidate_shapes;
    bool complete = true, exhausted = false;
    size_t used = 0;
    std::shared_ptr<const ResourceManifest> winner;
    for (auto& shape : shapes) {
      auto& rep = reports.emplace_back();
      rep.shape = shape;
      rep.fail_kind = ResidencyFailKind::other;
      auto reject = [&](std::string why) {
        rep.error = std::move(why);
        if (!best.ok) best.error = rep.error;
        complete = false;
      };
      if (in.max_walks && used >= in.max_walks) {
        rep.budget_exhausted = exhausted = true;
        reject("walk budget was exhausted");
        continue;
      }
      try {
        PlacementInput child = in;
        child.shape = shape;
        child.emit_hand_plan_json = false;
        auto m = in.shared_manifest  ? in.shared_manifest(shape)
                 : in.build_manifest ? std::make_shared<const ResourceManifest>(in.build_manifest(shape))
                                     : nullptr;
        if (!m || !m->refusal.empty()) {
          reject(m ? "manifest refused: " + m->refusal : "missing manifest");
          continue;
        }
        if (in.max_walks) child.max_walks = in.max_walks - used;
        child.manifest = m.get();
        if (in.budget_for_shape) {
          auto b = in.budget_for_shape(shape);
          if (!b) {
            reject("no budget for this shape");
            continue;
          }
          child.budgets = *b;
        }
        if (in.build_speeds && !in.build_speeds(*m, shape, &child.speeds, &rep.error)) {
          complete = false;
          continue;
        }
        if (in.build_other_phase_mask) child.moves_off_device_in_other_phase = in.build_other_phase_mask(*m);
        if (in.build_pinned_in_other_phase_mask) child.pinned_in_other_phase = in.build_pinned_in_other_phase_mask(*m);
        if (in.build_decode_resident_mask) child.decode_resident_in_other_phase = in.build_decode_resident_mask(*m);
        if (in.build_fixed_host_pageable_mask) child.fixed_host_pageable = in.build_fixed_host_pageable_mask(*m);
        if (in.build_must_be_resident_mask) child.must_be_resident = in.build_must_be_resident_mask(*m);
        if (in.build_move_in_source_mask) child.move_in_source = in.build_move_in_source_mask(*m);
        if (in.build_move_in_outside) child.move_in_outside = in.build_move_in_outside(*m);
        auto r = choose_placement(child);
        rep.feasible = r.ok;
        rep.error = r.error;
        rep.fail_kind = r.fail_kind;
        rep.total_ms = r.timing.total_ms;
        rep.pass_ms = r.timing.pass_ms;
        rep.walks_evaluated = r.walks_evaluated;
        rep.held_vram_bytes = r.held_vram_bytes;
        rep.pinned_peak_bytes = r.pinned_peak_bytes;
        rep.resident_weight_bytes = r.resident_weight_bytes;
        rep.budget_exhausted = r.budget_exhausted;
        exhausted |= r.budget_exhausted;
        used += r.walks_evaluated;
        complete &= r.exact;
        if (!best.ok || (r.ok && r.timing.total_ms < best.timing.total_ms)) {
          best = std::move(r);
          winner = std::move(m);
        }
      } catch (const std::exception& e) {
        reject(std::string("shape callback threw: ") + e.what());
      }
    }
    if (best.ok && in.emit_hand_plan_json &&
        !export_hand_plan(*winner, best.walk_plan, best.hand_plan.shape, in.plan_name, in.model_name, "",
                          &best.hand_plan, &best.plan_json, &best.error)) {
      best.ok = false;
      complete = false;
    }
    best.evaluated_shapes = std::move(reports);
    best.walks_evaluated = used;
    best.budget_exhausted = exhausted;
    best.exact = complete && !exhausted && !shapes.empty();
    if (!best.ok)
      best.error = best.exact ? "no candidate shape fits budgets" : "incomplete search, not a proof: " + best.error;
    return best;
  }
  if (!in.manifest->refusal.empty()) {
    best.error = "manifest refused: " + in.manifest->refusal;
    best.fail_kind = ResidencyFailKind::other;
    return best;
  }
  auto& m = *in.manifest;
  auto n = m.objects.size();
  const auto* req = in.request;
  const int rows = in.access.rows > 0 ? in.access.rows
                                      : std::max(1, in.shape.sub_rows    ? in.shape.sub_rows
                                                    : in.shape.pass_rows ? in.shape.pass_rows
                                                                         : in.shape.rows);
  auto validate = [&](const auto& values, const char* name) {
    if (values.empty() || values.size() == n) return true;
    best.error = std::string(name) + " size does not match manifest";
    best.fail_kind = ResidencyFailKind::other;
    return false;
  };
  if (!validate(in.moves_off_device_in_other_phase, "moves_off_device_in_other_phase") ||
      !validate(in.pinned_in_other_phase, "pinned_in_other_phase") ||
      !validate(in.decode_resident_in_other_phase, "decode_resident_in_other_phase") ||
      !validate(in.fixed_host_pageable, "fixed_host_pageable") || !validate(in.must_be_resident, "must_be_resident") ||
      !validate(in.move_in_source, "move_in_source"))
    return best;
  for (size_t i = 0; i < n; ++i)
    if (m.objects[i].id != int(i)) {
      best.error = "object ids must equal their index";
      best.fail_kind = ResidencyFailKind::other;
      return best;
    }
  UseTimeline timeline(m);
  if (!timeline.valid_references()) {
    best.error = "invalid manifest reference";
    return best;
  }
  std::shared_ptr<const PassPricing> pricing;
  try {
    if (in.build_pricing) pricing = in.build_pricing(in.shape, m);
  } catch (const std::exception& e) {
    best.fail_kind = ResidencyFailKind::other;
    best.error = std::string("prefill pricing callback threw: ") + e.what();
    return best;
  }
  if (in.build_pricing && (!pricing || !pricing->ok())) {
    best.error = "prefill pricing: " + (pricing ? pricing->error() : std::string("callback answered nothing"));
    best.fail_kind = ResidencyFailKind::other;
    return best;
  }
  WalkOptions opts = pass_walk_options(in.contract);
  opts.stream_arena_kind_mask = in.stream_arena_kind_mask;
  opts.include_lent_in_arena = in.include_lent_in_arena;
  opts.pack_resident_weights_in_pool = in.pack_resident_weights_in_pool;
  opts.vmm = in.speeds.vmm;
  opts.held_granule_bytes = in.held_granule_bytes;
  opts.carried_prefill_bytes = in.budgets.carried_prefill_bytes;
  opts.stage_bw_bytes_per_ms = in.speeds.stage_bytes_per_ms;
  if (!pricing) pricing = std::make_shared<PassPricing>(in, opts);
  auto base = floor_plan(m);
  base.hold_between_uses.resize(n);
  base.host_pageable.resize(n);
  if (std::any_of(in.moves_off_device_in_other_phase.begin(), in.moves_off_device_in_other_phase.end(),
                  [](auto b) { return b != 0; }))
    base.moves_off_device_in_other_phase = in.moves_off_device_in_other_phase;
  base.ownership.assign(n, OwnershipPolicy::keep_host_for_streaming);
  std::vector<int> candidates;
  std::vector<double> priority(n);
  const bool mapped_weights = in.weight_fallback == Keep::host_read;
  const bool can_stream = req && in.access.streams(ObjectKind::dense_weights) && req->state.decode_streamed_weights;
  const bool force_stream = can_stream && req->state.decode_stream_all;
  auto pin = in.budgets.pinned_bytes;
  std::vector<uint8_t> native_sparse;
  auto sizes = active_state_committed_bytes_all(m, opts.held_granule_bytes);
  for (auto& o : m.objects) {
    int id = o.id;
    bool weight = is_weight_object_kind(o.kind);
    if (weight) {
      auto& h = timeline[id];
      double rank = double(h.pulls.size());
      if (o.kind == ObjectKind::expert_group) {
        double share = req && req->expert_heat
                           ? req->expert_heat->heat_share(o.owner.index, o.expert_first, o.expert_count)
                           : o.prior_heat;
        if (share > 0 || (req && req->expert_heat && req->expert_heat->has_signal(o.owner.index))) rank *= 1. - std::pow(std::max(0., 1. - share), rows);
      }
      const bool indirect = o.kind == ObjectKind::embed_weights || o.kind == ObjectKind::drafter_weights;
      if (indirect) {
        rank = 0;
        for (auto t : h.visits)
          for (auto& u : m.steps[t].uses)
            if (u.object == id)
              rank += double(u.read_in_place_bytes ? u.read_in_place_bytes : u.bytes) / std::max(1., double(o.bytes));
      } else if (h.first_use() == 0 && !mapped_weights)
        rank += 1.;
      const bool sparse_read = indirect && rank < 1.;
      if (req && req->state.prev_decode_resident_keys.contains(object_key_of(o)))
        rank += 1. / req->amortization.expert_swap_rounds;
      priority[id] = rank;
      const bool streamable = o.kind == ObjectKind::dense_weights;
      const bool pageable = flag(in.fixed_host_pageable, id);
      const bool mapped = (mapped_weights || sparse_read) && in.access.maps(o.kind) &&
                          (!pageable || in.access.stages(o.kind)) &&
                          !(force_stream && streamable);
      base.keep[id] = mapped ? Keep::host_read : in.access.streams(o.kind) ? Keep::streamed : Keep::resident;
      if (mapped_weights && o.kind != ObjectKind::expert_group && !indirect)
        priority[id] += double(m.steps.size());
      if (req && req->state.weights_on_disk) {
        base.host_file_backed.resize(n);
        base.host_file_backed[id] = 1;
      }
      if (flag(in.must_be_resident, id) || base.keep[id] == Keep::resident)
        base.keep[id] = Keep::resident;
      else if (o.bytes && !(force_stream && streamable))
        candidates.push_back(id);
      sizes[id] = o.bytes;
      base.host_pageable[id] = flag(in.fixed_host_pageable, id);
    } else if (o.kind == ObjectKind::row_result && in.optimize_row_result_hold && in.access.streams(o.kind) &&
               o.slices > 1 && o.bytes) {
      candidates.push_back(id);
      sizes[id] = o.bytes;
      priority[id] = double(timeline[id].visits.size());
    } else if (req && (!o.bytes || o.kind == ObjectKind::row_result || o.kind == ObjectKind::feature_tap ||
                       (o.kind == ObjectKind::kv_draft && timeline[id].visits.empty()))) {
      base.keep[id] = Keep::lent;
    } else if (opts.exclude_decode_lent_rows && lives_in_decode_seq_allocation(o.kind, o.owner.kind)) {
      base.keep[id] = Keep::lent;
    } else if (default_object_scope(o.kind) == ObjectScope::session) {
      base.keep[id] = Keep::resident;
      if (o.owner.kind == OwnerKind::visit && o.bytes && !flag(in.must_be_resident, id) &&
          (in.access.maps(o.kind) || in.access.streams(o.kind))) {
        base.keep[id] = in.access.maps(o.kind) ? Keep::host_read : Keep::streamed;
        // Only sparse indexed reads may use a pageable backing store for a
        // fixed program. A partial read alone can also describe a window
        // without a sparse fetcher. Such a read still needs pinned memory.
        bool sparse = false;
        double reads = 0;
        for (int t : timeline[id].visits)
          for (auto& u : m.steps[t].uses) {
            if (u.object != id) continue;
            reads += double(u.read_in_place_bytes ? u.read_in_place_bytes : u.bytes);
            if (in.access.rows && u.read_in_place_bytes && u.read_in_place_bytes < u.bytes) sparse = true;
          }
        bool stage = req && base.keep[id] == Keep::streamed;
        if (sparse && o.kind == ObjectKind::kv_exact) {
          if (!in.access.stages(o.kind)) {
            if (native_sparse.empty()) native_sparse.resize(n);
            native_sparse[id] = 1;
          } else {
            stage = true;
            if (req && req->speeds && req->speeds->vmm && req->speeds->vmm->valid()) {
              const auto& v = *req->speeds->vmm;
              const double pin_ms = ceil_granules(sizes[id], v.granule_bytes) *
                    (v.map_ms_per_granule + v.unmap_ms_per_granule + v.access_ms_per_granule);
              const double saved = reads / std::max(1., req->speeds->stage_bytes_per_ms) + kKvHostGatherCallbackMs;
              stage = saved * req->amortization.kv_pin_rounds <= pin_ms;
            }
          }
        }
        base.host_pageable[id] = o.kind == ObjectKind::kv_exact && stage &&
                                 !flag(in.pinned_in_other_phase, id);
        priority[id] = base.host_pageable[id] ? 0. : reads / std::max(1., double(sizes[id]));
        if (priority[id] >= 1) priority[id] += 1;
        if (flag(in.decode_resident_in_other_phase, id) && o.kind == ObjectKind::kv_exact)
          priority[id] += m.steps.size() + 1;
        if (base.keep[id] == Keep::host_read && o.kind == ObjectKind::kv_draft) priority[id] += m.steps.size();
        if (!req && base.keep[id] == Keep::streamed) {
          // A prebuilt walk has no session allocator. Keep the supplied
          // residency for session state and place only the movable objects.
          if (flag(in.decode_resident_in_other_phase, id)) {
            base.keep[id] = Keep::resident;
            base.ownership[id] = OwnershipPolicy::single_copy;
          }
        } else {
          candidates.push_back(id);
        }
      }
    }
    if (!in.access.streams(o.kind) && !weight && base.keep[id] == Keep::streamed) base.keep[id] = Keep::lent;
    if (flag(in.pinned_in_other_phase, id)) base.host_pageable[id] = 0;
  }
  // Enumerate larger objects first, preserving manifest order on ties.
  if (!native_sparse.empty()) {
    uint64_t total = 0;
    for (auto& o : m.objects) total += sizes[o.id];
    if (in.budgets.device_bytes && total > in.budgets.device_bytes)
      std::erase_if(candidates, [&](int id) { return native_sparse[id] != 0; });
  }
  if (!req && in.certify_small_domain && candidates.size() <= 9)
    std::stable_sort(candidates.begin(), candidates.end(), [&](int a, int b) { return sizes[a] > sizes[b]; });
  else
    std::stable_sort(candidates.begin(), candidates.end(), [&](int a, int b) {
      if (priority[a] != priority[b]) return priority[a] > priority[b];
      // Spread equally valuable groups across layers to reduce the largest staged layer.
      return in.access.stage_rows && m.objects[a].expert_first < m.objects[b].expert_first;
    });
  auto depth = in.candidate_pull_ahead, stage = in.candidate_stage_ahead;
  const int max_depth = std::min(std::max(1, int(m.steps.size())), pricing->max_pull_ahead());
  if (depth.empty()) depth = {1};
  std::erase_if(depth, [&](int d) { return d < 1 || d > max_depth; });
  if (stage.empty()) stage = req ? std::vector<int>{2} : std::vector<int>{0};
  std::erase_if(stage, [](int d) { return d < 0; });
  auto unique = [](auto& values) {
    std::set<int> seen;
    std::erase_if(values, [&](int x) { return !seen.insert(x).second; });
  };
  unique(depth);
  unique(stage);
  if (depth.empty()) {
    best.fail_kind = ResidencyFailKind::other;
    best.error = "pull_ahead candidates {";
    for (size_t i = 0; i < in.candidate_pull_ahead.size(); ++i)
      best.error += (i ? ", " : "") + std::to_string(in.candidate_pull_ahead[i]);
    best.error += "} outside [1, " + std::to_string(max_depth) + "], source manifest: " +
                  std::to_string(m.steps.size()) + " steps";
    for (int i = 0; i < pricing->passes(); ++i) {
      if (int(pricing->manifest(i)->steps.size()) != max_depth) continue;
      auto& pass = pricing->pass(i);
      best.error += ", pass " + std::to_string(i) + " [" + std::to_string(pass.pos) + ", " +
                    std::to_string(pass.end()) + ")";
      break;
    }
    return best;
  }
  if (stage.empty()) {
    best.fail_kind = ResidencyFailKind::other;
    best.error = "stage_ahead candidates {";
    for (size_t i = 0; i < in.candidate_stage_ahead.size(); ++i)
      best.error += (i ? ", " : "") + std::to_string(in.candidate_stage_ahead[i]);
    best.error += "} are invalid, none is substituted";
    return best;
  }
  if (in.manual) {
    if (!build_hand_plan_walk(*in.manual, m, &base, &best.error)) return best;
    if (in.single_copy_experts) base.ownership.resize(n, OwnershipPolicy::keep_host_for_streaming);
    depth = {base.pull_ahead};
    stage = {base.stage_ahead};
    candidates.clear();
  }
  auto cap = in.budgets.device_bytes;
  uint64_t workspace = 0;
  for (const auto& step : m.steps) workspace = std::max(workspace, step.workspace_bytes());
  bool exact = in.certify_small_domain && candidates.size() <= 9 &&
               (!req || in.decode_resident_in_other_phase.empty() ||
                std::none_of(m.objects.begin(), m.objects.end(), [](auto& o) { return o.kind == ObjectKind::kv_exact; }));
  WalkBudget budget{in.max_walks};
  PlanQuoteKeys incumbent{};
  uint64_t deficit = 0, last_held = 0;
  bool exhaustive = exact;
  std::vector<double> wait;
  uint64_t spill = 0;
  auto trial = [&](WalkPlan wp, bool measure = false, uint64_t fragment = 0) {
    deficit = last_held = 0;
    if (!budget.take()) return false;
    if (in.single_copy_experts)
      for (auto& o : m.objects)
        if (o.kind == ObjectKind::expert_group && wp.keep[o.id] == Keep::resident)
          wp.ownership[o.id] = OwnershipPolicy::single_copy;
    HostTierRequest tiers;
    std::unordered_map<int, int> expert_rank;
    if (!in.manual && pin && in.fixed_host_pageable.empty()) {
      tiers.num_objects = n;
      tiers.pinned_budget_bytes = pin;
      tiers.pull_ahead = wp.pull_ahead + (can_stream ? std::max(1, wp.stage_ahead) : 0);
      tiers.granule_bytes = mapped_weights ? in.held_granule_bytes : 1;
      for (auto& o : m.objects) {
        int id = o.id;
        auto keep = wp.keep[id];
        if (keep == Keep::resident && !flag(wp.moves_off_device_in_other_phase, id)) continue;
        if (resolved_host_tier(wp, id) != FLYX_RES_HOST_PINNED) continue;
        if (!is_weight_object_kind(o.kind) && !(o.kind == ObjectKind::kv_exact && keep == Keep::streamed)) {
          tiers.base_pinned_bytes += sizes[id];
          continue;
        }
        auto& c = tiers.candidates.emplace_back();
        c.id = id;
        c.first_use_step = timeline[id].first_use();
        c.logical_bytes = is_weight_object_kind(o.kind) ? o.bytes : sizes[id];
        c.needs_ring = keep == Keep::streamed || (can_stream && o.kind == ObjectKind::dense_weights);
        c.startup_critical = c.needs_ring && c.first_use_step >= 0 && c.first_use_step < wp.pull_ahead;
        c.pinned_benefit_ms = priority[id] * c.logical_bytes;
        if (o.kind == ObjectKind::expert_group && in.access.stage_rows)
          c.pinned_benefit_ms /= 1. + expert_rank[o.owner.index]++;
        c.must_be_pinned = flag(in.pinned_in_other_phase, id) ||
                           (keep == Keep::host_read && !c.needs_ring && !in.access.stages(o.kind));
      }
      auto homes = HostTierAllocator::solve(tiers);
      if (homes.feasible)
        for (auto& c : tiers.candidates) wp.host_pageable[c.id] = homes.is_pageable[c.id];
    }
    if (!in.manual && pin && !in.fixed_host_pageable.empty() && !in.access.host_compute) {
      // A fixed pageable backing may not be promoted. Allocate the residual
      // pinned space among eligible streams, charging the bounce ring once.
      HostTierRequest fixed;
      fixed.num_objects = n;
      fixed.granule_bytes = 1;
      fixed.pinned_budget_bytes = pin;
      fixed.pull_ahead = wp.pull_ahead;
      std::map<int, uint64_t> staged;
      for (auto& o : m.objects) {
        int id = o.id;
        if (wp.keep[id] != Keep::streamed || !is_weight_object_kind(o.kind)) continue;
        if (wp.host_pageable[id]) {
          fixed.locked_max_pageable_piece = std::max(fixed.locked_max_pageable_piece, o.bytes);
          continue;
        }
        auto& c = fixed.candidates.emplace_back();
        c.id = id;
        c.logical_bytes = o.bytes;
        c.needs_ring = true;
        c.must_be_pinned = flag(in.pinned_in_other_phase, id);
        c.first_use_step = timeline[id].first_use();
        // Pin each layer's prefix in turn so a single transfer deadline
        // cannot absorb all pageable reads and inflate the bounce ring.
        auto& prefix = staged[c.first_use_step];
        c.pinned_benefit_ms = (id < int(in.move_in_source.size()) && in.move_in_source[id] == kMoveInDeviceOnly)
                                  ? 0 : double(o.bytes) / (1. + double(prefix));
        prefix += o.bytes;
      }
      tiers = std::move(fixed);
      auto homes = HostTierAllocator::solve(tiers);
      if (homes.feasible)
        for (auto& c : tiers.candidates) wp.host_pageable[c.id] = homes.is_pageable[c.id];
    }
    // A spill can remove an MLP from the CPU lane. Recompute all paths together
    // after any tier change, including the interleave of equally priced layers.
    auto targets = [&] {
      if (!req || !in.access.host_compute || in.manual) return;
      wp.compute_target.assign(n, FLYX_RES_COMPUTE_GPU);
      wp.cold_splits.clear();
      wp.host_tier.clear();
      DenseChoiceRequest choice;
      choice.rows = rows;
      choice.decode_sessions = req->state.decode_sessions;
      choice.allow_auto_cpu = req->work.allow_host_compute;
      choice.force_cpu = req->work.force_host_compute;
      choice.streaming_allowed = can_stream;
      auto dense_object = [&](int i) {
        const auto& o = m.objects[i];
        const int layer = o.owner.index;
        DenseOffloadObject obj{i, o.bytes, std::max(1, int(timeline[i].visits.size())), 0,
                               bool(wp.host_pageable[i]), {}};
        const int first = timeline[i].first_use();
        if (size_t(first) < in.work.size()) obj.flops_per_row = in.work[first].compute_flops / rows;
        if (o.owner.kind == OwnerKind::layer)
          for (const auto& fit : req->dense_cpu_fits)
            if (fit.physical_layer == layer) {
              obj.cpu = fit;
              break;
            }
        return obj;
      };
      for (auto& o : m.objects) {
        int i = o.id, layer = o.owner.index;
        if (wp.keep[i] != Keep::host_read) continue;
        wp.compute_target[i] = FLYX_RES_COMPUTE_GPU_HOST_READ;
        if (!(in.access.host_compute & AccessRules::bit(o.kind))) continue;
        bool force = req->work.force_host_compute;
        if (o.kind == ObjectKind::dense_weights) {
          choice.objects.push_back(dense_object(i));
          continue;
        }
        if (!req->speeds || wp.host_pageable[i]) continue;
        const auto& hw = *req->speeds;
        if (o.kind != ObjectKind::expert_group || layer < 0) continue;
        bool cpu = force ? hw.cold_cpu_executable(layer)
                         : req->work.allow_host_compute && hw.cold_cpu_auto_eligible(layer) &&
                               hw.cpu_cold_bytes_per_ms > hw.mapped_read_bytes_per_ms();
        if (cpu) {
          wp.compute_target[i] = FLYX_RES_COMPUTE_CPU;
          if (!force) {
            if (wp.cold_splits.size() <= size_t(layer)) wp.cold_splits.resize(layer + 1);
            StepWorkEstimate w;
            int first = timeline[i].first_use();
            if (size_t(first) < in.work.size()) w = in.work[first];
            wp.cold_splits[layer] = hw.cold_split_costs(double(o.bytes) / std::max(1u, o.expert_count),
                                                        w.moe_flops_per_route, w.moe_hidden);
          }
        }
      }
      if (!choice.objects.empty() && req->speeds) {
        auto& hw = *req->speeds;
        auto rates = DenseRates::of(hw);
        for (auto& step : in.work) choice.base_serial_ms += hw.price_step_compute_ms(step, rows);
        for (auto& o : choice.objects)
          choice.base_serial_ms -= price_dense_paths(o, rows, hw, rates).gpu_ms;
        choice.base_serial_ms = std::max(0., choice.base_serial_ms);
        if (choice.decode_sessions > 1) {
          // Resident weights are also read once for a batch. Only their HBM
          // term is shared, not the arithmetic or per-session state traffic.
          double shared = 0;
          for (const auto& obj : m.objects) {
            if (wp.keep[obj.id] != Keep::resident || obj.kind != ObjectKind::dense_weights) continue;
            const auto hot = dense_object(obj.id);
            const int batch = int(std::min<int64_t>(INT_MAX, int64_t(rows) * choice.decode_sessions));
            shared += price_dense_paths(hot, rows, hw, rates).gpu_ms -
                      price_dense_paths(hot, batch, hw, rates).gpu_ms / choice.decode_sessions;
          }
          choice.batch_base_ms = std::max(0., choice.base_serial_ms - shared);
        }
        const auto selection = choose_dense_paths(choice, hw);
        for (size_t j = 0; j < choice.objects.size(); ++j) {
          int i = choice.objects[j].id;
          if (selection.path[j] == DensePath::streamed) {
            wp.keep[i] = Keep::streamed;
            wp.compute_target[i] = FLYX_RES_COMPUTE_GPU;
          } else if (selection.path[j] == DensePath::cpu) {
            wp.compute_target[i] = FLYX_RES_COMPUTE_CPU;
          }
        }
      }
      for (auto& o : m.objects) {
        if (wp.keep[o.id] == Keep::streamed) continue;
        if (is_weight_object_kind(o.kind) && req->state.weight_tiers_fixed() &&
            !(in.single_copy_experts && o.kind == ObjectKind::expert_group))
          continue;
        wp.ownership[o.id] = OwnershipPolicy::single_copy;
      }
      wp.host_tier.assign(n, FLYX_RES_HOST_UNSPECIFIED);
      for (size_t i = 0; i < n; ++i) wp.host_tier[i] = resolved_host_tier(wp, int(i));
    };
    targets();
    if (!in.manual && wp.stage_ahead > 0 &&
        std::none_of(m.objects.begin(), m.objects.end(), [&](auto& o) { return wp.keep[o.id] == Keep::streamed && wp.host_pageable[o.id]; }))
      wp.stage_ahead = 0;
    auto walked = walk(m, wp, opts, &timeline);
    if (!walked.valid) {
      if (!best.ok) best.error = walked.error;
      return false;
    }
    auto fail = [&](ResidencyFailKind kind, const std::string& why) {
      if (!best.ok &&
          (best.error.empty() || best.fail_kind == ResidencyFailKind::vram || kind != ResidencyFailKind::vram)) {
        best.fail_kind = kind;
        best.error = why;
        // A capacity query must distinguish a measured shortfall from an
        // invalid manifest.
        if (kind != ResidencyFailKind::other) {
          best.walk_plan = std::move(wp);
          best.walk_result = std::move(walked);
        }
      }
      return false;
    };
    if (in.stage_rounds.round_rows > 0) {
      walked.pageable_stage_bytes = decode_pageable_stage_bytes(m, wp, in.stage_rounds);
    }
    PassTiming t;
    WalkSource src;
    src.phase = in.contract.phase;
    src.kv_indexed = in.kv_indexed;
    src.manifest = &m;
    src.walk_plan = &wp;
    src.shape = in.shape;
    auto priced = pricing->quote(src, &walked, &opts, &budget, false);
    // Multiple transfers may share a step. Feed the measured ring peak
    // back into the same host allocator before discarding this layout.
    while (priced.fail_kind == ResidencyFailKind::pinned && priced.fail_need_bytes > priced.fail_budget_bytes &&
           !tiers.candidates.empty()) {
      const auto excess = priced.fail_need_bytes - priced.fail_budget_bytes;
      if (excess >= tiers.pinned_budget_bytes) break;
      tiers.pinned_budget_bytes -= excess;
      auto homes = HostTierAllocator::solve(tiers);
      if (!homes.feasible) break;
      bool changed = false;
      for (auto& c : tiers.candidates) {
        changed |= wp.host_pageable[c.id] != homes.is_pageable[c.id];
        wp.host_pageable[c.id] = homes.is_pageable[c.id];
      }
      if (!changed) break;
      if (!budget.take()) return false;
      if (req && in.access.host_compute && !in.manual) {
        for (auto& c : tiers.candidates)
          if (m.objects[c.id].kind == ObjectKind::dense_weights && base.keep[c.id] == Keep::host_read &&
              wp.keep[c.id] == Keep::streamed)
            wp.keep[c.id] = Keep::host_read;
        targets();
      }
      walked = walk(m, wp, opts, &timeline);
      if (in.stage_rounds.round_rows > 0)
        walked.pageable_stage_bytes = decode_pageable_stage_bytes(m, wp, in.stage_rounds);
      if (!walked.valid) return fail(ResidencyFailKind::other, walked.error);
      priced = pricing->quote(src, &walked, &opts, &budget, false);
    }
    if (measure) {
      wait = std::move(priced.exposed_ms);
      spill = walked.pageable_bytes;
    }
    last_held = walked.held_peak_bytes;
    if (!priced.feasible) {
      if (!priced.valid) exhaustive = false;
      if (priced.fail_kind == ResidencyFailKind::vram && priced.fail_need_bytes > priced.fail_budget_bytes)
        deficit = priced.fail_need_bytes - priced.fail_budget_bytes;
      if (walked.pageable_stage_bytes && priced.fail_kind == ResidencyFailKind::vram)
        priced.error += " including pageable expert groups";
      return fail(priced.fail_kind, priced.error);
    }
    // A staging ring and the resident pool round separately. Measure
    // the remaining whole granules on the actual walk before accepting
    // optional promotions over an already feasible layout.
    if (fragment && cap && best.ok) {
      const auto unit = std::max<uint64_t>(1, opts.held_granule_bytes);
      const auto need = walk_device_need(walked);
      const auto free = cap - std::min(need, cap);
      if (free - free % unit < fragment) {
        deficit = fragment - (free - free % unit);
        return false;
      }
    }
    t.valid = true;
    t.pass_ms = priced.pass_ms;
    t.ttft_ms = t.pass_ms + priced.home_ms();
    t.compute_total_ms = priced.compute_ms;
    t.exposed_transfer_total_ms = priced.exposed_transfer_ms;
    t.decode_copy_back_ms = priced.decode_copy_back_ms;
    t.kv_reload_ms = priced.kv_reload_ms;
    t.transition_vmm_ms = priced.transition_vmm_ms;
    t.move_in = priced.move_in;
    t.stage_bytes_total = priced.stage_bytes;
    t.vmm_pass_total_ms = priced.vmm_pass_ms;
    t.total_ms = in.formula.total_ms(t.ttft_ms, t.move_in.ms, priced.passes.size());
    auto keys = priced.keys;
    keys.total_ms = t.total_ms;
    if (best.ok && !better_keys(keys, incumbent)) return true;
    incumbent = keys;
    best.ok = true;
    best.fail_kind = ResidencyFailKind::none;
    best.error.clear();
    best.walk_plan = std::move(wp);
    best.walk_result = std::move(walked);
    best.timing = std::move(t);
    best.held_vram_bytes = keys.held_vram_bytes;
    best.pinned_peak_bytes = keys.pinned_peak_bytes;
    best.private_host_ram_bytes = keys.private_ram_bytes;
    if (in.build_pricing) best.pass_quote = std::make_shared<PlanQuote>(std::move(priced));
    return true;
  };
  for (int pull : depth)
    for (int ahead : stage) {
      if (ahead == pull && std::find(stage.begin(), stage.end(), 0) != stage.end()) continue;
      base.pull_ahead = pull;
      base.stage_ahead = !in.manual && !ahead ? pull : ahead;
      auto place = [&](WalkPlan& p, int id) {
        if (m.objects[id].kind == ObjectKind::row_result) {
          p.hold_between_uses[id] = 1;
          return;
        }
        p.keep[id] = Keep::resident;
        if (default_object_scope(m.objects[id].kind) == ObjectScope::session) {
          p.host_pageable[id] = 0;
          p.ownership[id] = OwnershipPolicy::single_copy;
        }
      };
      if (budget.exhausted) break;
      if (in.manual || candidates.empty()) {
        trial(base);
        continue;
      }
      const bool try_all = bool(req) &&
        (exact || !cap || std::accumulate(m.objects.begin(), m.objects.end(), uint64_t(0),
            [&](uint64_t sum, const auto& o) {
              return sum + ((is_weight_object_kind(o.kind) && (opts.stream_arena_kind_mask & AccessRules::bit(o.kind))) ? o.bytes : 0);
            }) <= cap);
      if (try_all && !(req && req->work.force_host_compute)) {
        auto local = base;
        for (int id : candidates) place(local, id);
        // Prefer a fully resident initial load for reusable weights. For a
        // terminal pass or a known migration, streaming can hide move-in.
        const bool initial = !in.price_move_in && req && req->state.prev_decode_resident_keys.empty() &&
                             (req->state.decode_budgets || req->work.max_ctx > req->work.post_ctx());
        if (trial(std::move(local)) && (best.timing.move_in.ms == 0 || initial)) {
          exhaustive = false;
          if (req) break;
          continue;
        }
      }
      if (exact) {
        size_t limit = size_t(1) << candidates.size();
        if (try_all && !(req && req->work.force_host_compute)) --limit;
        for (size_t mask = 0; mask < limit && !budget.exhausted; ++mask) {
          auto choice = base;
          uint64_t minimum = workspace;
          for (size_t j = 0; j < candidates.size(); j++) {
            if (!(mask & (size_t(1) << j))) continue;
            const int id = candidates[j];
            place(choice, id);
            auto& o = m.objects[id];
            if (is_weight_object_kind(o.kind) && (opts.stream_arena_kind_mask & AccessRules::bit(o.kind)))
              minimum += o.bytes;
          }
          if (cap && minimum > cap && !in.build_pricing) continue;
          trial(std::move(choice));
        }
        continue;
      }
      // Trim the live layout by the measured shortfall before trying a full
      // repack. Release cold dual copies first to avoid writing device data back.
      if (req && in.price_move_in && req->state.active_weights && !budget.exhausted) {
        const auto& live = req->state.active_weights->resident;
        std::vector<int> retained, copies;
        for (int id : candidates) {
          const auto& o = m.objects[id];
          if (!is_weight_object_kind(o.kind)) {
            retained.push_back(id);
          } else if (auto it = live.find(object_key_of(o)); it != live.end()) {
            (it->second.single_copy ? retained : copies).push_back(id);
          }
        }
        retained.insert(retained.end(), copies.begin(), copies.end());
        while (!retained.empty() && !budget.exhausted) {
          auto current = base;
          for (int id : retained) place(current, id);
          if (trial(std::move(current)) || !deficit) break;
          while (deficit && !retained.empty()) {
            deficit -= std::min(deficit, sizes[retained.back()]);
            retained.pop_back();
          }
        }
      }
      // The packed size of a stage depends on which expert groups remain
      // pageable. Re-price the actual residual stage after each reduction.
      const bool floor_fits = trial(base, true);
      auto order = candidates;
      if (!req) {
        // A promotion can save only exposed transfer time, and the move
        // into the pool is paid once over the entire schedule.
        auto benefit = [&](int id) {
          auto& obj = m.objects[id];
          if (!is_weight_object_kind(obj.kind)) return priority[id];
          const double transfer = double(obj.bytes) / std::max(1., in.speeds.pcie_h2d_bytes_per_ms);
          double gain = 0;
          for (int use : timeline[id].pulls) {
            const size_t due = use < pull ? 0 : use;
            if (due < wait.size()) gain += std::min(transfer, wait[due]);
          }
          gain *= pricing->passes();
          if (in.price_move_in && size_t(id) < in.move_in_source.size()) {
            if (in.move_in_source[id] == kMoveInNoDeviceCopy) gain -= transfer;
            if (in.move_in_source[id] == kMoveInDeviceOnly) gain += transfer;
          }
          return gain / std::max(transfer, 1e-12);
        };
        for (int id : order) priority[id] = benefit(id);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return priority[a] > priority[b]; });
      }
      // When a dense stream is optional, the all-host trial may need
      // a ring that disappears as soon as enough weights fit in VRAM.
      const auto reserved = can_stream ? workspace : last_held;
      uint64_t room = cap ? cap - std::min(cap, reserved) : UINT64_MAX;
      // Compare a joint allocation against the greedy fill using the same full walk.
      // The marginal value of one more resident expert depends on the rest of its layer.
      if (req && req->speeds && mapped_weights && in.access.rows && cap > last_held && !budget.exhausted &&
          std::any_of(order.begin(), order.end(), [&](int id) { return m.objects[id].kind == ObjectKind::expert_group; })) {
        std::map<int, MoeLayerCurveInput> layers;
        std::vector<KnapsackGroup> groups;
        const auto& hw = *req->speeds;
        for (int id : order) {
          const auto& obj = m.objects[id];
          const auto& uses = timeline[id];
          if (obj.kind != ObjectKind::expert_group) {
            if (!is_weight_object_kind(obj.kind)) continue;
            double bytes = 0;
            for (int t : uses.visits)
              for (const auto& u : m.steps[t].uses)
                if (u.object == id) bytes += u.read_in_place_bytes ? u.read_in_place_bytes : u.bytes;
            const double gain = bytes / std::max(1., hw.mapped_read_bytes_per_ms()) -
                                bytes / std::max(1., hw.gpu_hbm_bytes_per_ms);
            groups.push_back(build_binary_knapsack_group(id, {id}, {sizes[id]}, gain));
            continue;
          }
          const int layer = obj.owner.index;
          auto& curve = layers[layer];
          if (curve.object_ids.empty()) {
            curve.physical_layer = layer;
            curve.visits = int(uses.visits.size());
            curve.force_cpu_compute = req->work.force_host_compute && hw.cold_cpu_executable(layer);
            curve.allow_cpu_compute = curve.force_cpu_compute ||
                                      (req->work.allow_host_compute && hw.cold_cpu_auto_eligible(layer));
            const int first = uses.first_use();
            if (size_t(first) < in.work.size()) {
              const auto& work = in.work[first];
              curve.top_k = std::max(1, work.moe_top_k);
              curve.hidden = work.moe_hidden;
              curve.flops_per_route = work.moe_flops_per_route;
            }
          }
          curve.object_ids.push_back(id);
          curve.object_bytes.push_back(sizes[id]);
          curve.object_expert_count.push_back(std::max(1u, obj.expert_count));
          curve.object_prob.push_back(req->expert_heat && req->expert_heat->has_signal(layer)
                                         ? req->expert_heat->heat_share(layer, obj.expert_first, obj.expert_count)
                                         : obj.prior_heat);
        }
        for (auto& [layer, curve] : layers) {
          const double sum = std::accumulate(curve.object_prob.begin(), curve.object_prob.end(), 0.);
          if (sum > 0) {
            for (double& p : curve.object_prob) p /= sum;
          } else {
            const int total = std::accumulate(curve.object_expert_count.begin(), curve.object_expert_count.end(), 0);
            for (size_t i = 0; i < curve.object_prob.size(); ++i)
              curve.object_prob[i] = double(curve.object_expert_count[i]) / total;
          }
          groups.push_back(build_moe_knapsack_group(curve, rows, hw));
        }
        const auto allocation = solve_steady_knapsack_dp(groups, cap - last_held);
        if (allocation.ok && allocation.total_gain_ms > 0) {
          auto joint = base;
          for (size_t i = 0; i < groups.size(); ++i)
            for (int j = 0; j < allocation.chosen_prefix[i]; ++j) place(joint, groups[i].object_ids[j]);
          const auto floor = last_held;
          trial(std::move(joint));
          last_held = floor;
        }
      }
      // The arena can cut through a live pool slot. Filling the remaining
      // bytes with optional promotions can force every survivor to move
      // when that gap and the tail each hold a fraction of a group.
      const auto* live = req && !in.access.rows && in.price_move_in && !try_all
                             ? req->state.active_weights.get()
                             : nullptr;
      while (room && !budget.exhausted) {
        auto partial = base;
        uint64_t used = 0, fragment = 0;
        size_t placed = 0;
        auto spare = in.decode_held_peak_bytes ? in.decode_held_peak_bytes - std::min(last_held, in.decode_held_peak_bytes) : room;
        auto relief = in.fixed_host_pageable.empty() ? spill : 0;
        if (!in.decode_resident_in_other_phase.empty() && !in.fixed_host_pageable.empty() &&
            std::none_of(in.fixed_host_pageable.begin(), in.fixed_host_pageable.end(), [](auto x) { return x; }))
          relief = spill;
        for (int id : order)
          if (sizes[id] <= room - used) {
            if (live && !live->resident.empty() && m.objects[id].kind == ObjectKind::expert_group &&
                !live->resident.contains(object_key_of(m.objects[id])))
              fragment = std::max(fragment, sizes[id]);
            if (!req && floor_fits) {
              if (priority[id] < -1e-9) continue;
              if (priority[id] < 1e-9 && !in.price_move_in &&
                  (!relief || used + sizes[id] > spare || flag(in.moves_off_device_in_other_phase, id))) continue;
            }
            relief -= std::min(relief, sizes[id]);
            place(partial, id);
            used += sizes[id];
            ++placed;
          }
        if (placed == candidates.size() && req && !req->work.force_host_compute) break;
        if (!used || trial(std::move(partial), false, fragment) || !deficit) break;
        room = used - std::min(used, deficit);
      }
    }
  best.walks_evaluated = budget.walks_used;
  best.budget_exhausted = budget.exhausted;
  best.exact = exhaustive && !budget.exhausted;
  best.search_method = best.exact ? "exact_subsets" : "analytical";
  if (!best.ok) {
    if (budget.exhausted) best.error = "walk budget was exhausted";
    if (best.exact && pricing->passes() > 1)
      best.error = "required to fit every one of the work's " + std::to_string(pricing->passes()) + " passes: " + best.error;
    best.error = (best.exact ? "no feasible plan fits: " : "incomplete search, not a proof: ") + best.error;
    return best;
  }
  summarize(best, m);
  if (in.manual)
    best.hand_plan = *in.manual;
  else {
    best.hand_plan.name = in.plan_name;
    best.hand_plan.model = in.model_name;
    best.hand_plan.shape = in.shape;
    if (in.emit_hand_plan_json) {
      if (!export_hand_plan(m, best.walk_plan, in.shape, in.plan_name, in.model_name, "", &best.hand_plan,
                            &best.plan_json, &best.error))
        best.ok = false;
    }
  }
  return best;
} catch (const std::exception& e) {
  PlacementResult failed;
  failed.fail_kind = ResidencyFailKind::other;
  failed.error = std::string("placement input threw: ") + e.what();
  return failed;
}
}  // namespace flyx::plan
