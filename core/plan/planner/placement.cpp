// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/planner/placement.h"

#include "core/plan/planner/planner.h"
#include <numeric>
#include <set>
namespace flyx::plan {
using namespace interfaces;
namespace {
bool flag(const std::vector<uint8_t>& a, int i) {
  return size_t(i) < a.size() && a[i];
}
bool over(uint64_t n, uint64_t limit) {
  return limit && n > limit;
}
void summarize(PlacementResult& r, const ResourceManifest& m) {
  for (auto& o : m.objects) {
    auto k = r.walk_plan.keep[o.id];
    if (o.kind == ObjectKind::row_result) {
      if (k == Keep::streamed)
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
    for (auto& shape : shapes) {
      auto& rep = reports.emplace_back();
      rep.shape = shape;
      rep.fail_kind = ResidencyFailKind::other;
      auto reject = [&](std::string why) {
        rep.error = std::move(why);
        complete = false;
      };
      if (in.max_walks && used >= in.max_walks) {
        rep.budget_exhausted = exhausted = true;
        reject("walk budget exhausted");
        continue;
      }
      try {
        PlacementInput child = in;
        child.shape = shape;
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
        if (!best.ok || (r.ok && r.timing.total_ms < best.timing.total_ms)) best = std::move(r);
      } catch (const std::exception& e) {
        reject(std::string("shape callback threw: ") + e.what());
      }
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
  const int rows = std::max(1, in.shape.sub_rows    ? in.shape.sub_rows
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
  auto pricing = in.build_prefill_pricing ? in.build_prefill_pricing(in.shape, m) : nullptr;
  if (in.build_prefill_pricing && (!pricing || !pricing->ok())) {
    best.error = pricing ? pricing->error() : "pricing callback answered nothing";
    best.fail_kind = ResidencyFailKind::other;
    return best;
  }
  WalkOptions opts;
  opts.stream_arena_kind_mask = in.stream_arena_kind_mask;
  opts.include_workspace_in_arena = !in.fixed_program;
  opts.include_lent_in_arena = in.include_lent_in_arena;
  opts.exclude_decode_lent_rows = in.fixed_program;
  opts.pack_resident_weights_in_pool = in.pack_resident_weights_in_pool;
  opts.vmm = in.speeds.vmm;
  opts.held_granule_bytes = in.held_granule_bytes;
  opts.carried_prefill_bytes = in.budgets.carried_prefill_bytes;
  opts.stage_bw_bytes_per_ms = in.speeds.stage_bytes_per_ms;
  auto base = floor_plan(m);
  base.hold_between_uses.resize(n);
  base.host_pageable.resize(n);
  base.moves_off_device_in_other_phase = in.moves_off_device_in_other_phase;
  base.ownership.assign(n, OwnershipPolicy::keep_host_for_streaming);
  std::vector<int> candidates;
  std::vector<double> priority(n);
  const bool can_stream = in.fixed_program && req && req->state.decode_streamed_weights;
  const bool force_stream = can_stream && req->state.decode_stream_all;
  auto pin = in.budgets.pinned_bytes;
  uint64_t pinned = 0;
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
        if (share > 0) rank *= 1. - std::pow(std::max(0., 1. - share), rows);
      }
      if (o.kind == ObjectKind::embed_weights) {
        rank = 0;
        for (auto t : h.visits)
          for (auto& u : m.steps[t].uses)
            if (u.object == id)
              rank += double(u.read_in_place_bytes ? u.read_in_place_bytes : u.bytes) / std::max(1., double(o.bytes));
      } else if (h.first_use() == 0)
        rank += 1.;
      if (req && req->state.prev_decode_resident_keys.contains(object_key_of(o)))
        rank += 1. / req->amortization.expert_swap_rounds;
      priority[id] = rank;
      const bool streamable = o.kind == ObjectKind::dense_weights;
      const bool mapped = in.fixed_program && !(force_stream && streamable);
      base.keep[id] = mapped ? Keep::host_read : Keep::streamed;
      if (o.kind != ObjectKind::expert_group && req && in.fixed_program) priority[id] += double(m.steps.size());
      if (req && req->state.weights_on_disk) {
        base.host_file_backed.resize(n);
        base.host_file_backed[id] = 1;
      }
      if (flag(in.must_be_resident, id) ||
          (mapped && !streamable && o.kind != ObjectKind::expert_group && flag(in.fixed_host_pageable, id)))
        base.keep[id] = Keep::resident;
      else if (o.bytes && !(force_stream && streamable))
        candidates.push_back(id);
      sizes[id] = o.bytes;
      base.host_pageable[id] = flag(in.fixed_host_pageable, id);
    } else if (req && (!o.bytes || o.kind == ObjectKind::row_result || o.kind == ObjectKind::feature_tap ||
                       (o.kind == ObjectKind::kv_draft && timeline[id].visits.empty()))) {
      base.keep[id] = Keep::lent;
    } else if (in.fixed_program && lives_in_decode_seq_allocation(o.kind, o.owner.kind)) {
      base.keep[id] = Keep::lent;
    } else if (default_object_scope(o.kind) == ObjectScope::session) {
      base.keep[id] = Keep::resident;
      if (o.owner.kind == OwnerKind::visit && o.bytes && !flag(in.must_be_resident, id) &&
          (!in.fixed_program || o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::kv_draft)) {
        base.keep[id] = in.fixed_program ? Keep::host_read : Keep::streamed;
        // Only sparse indexed reads may use a pageable backing store for a
        // fixed program. A partial read alone can also describe a window
        // without a sparse fetcher. Such a read still needs pinned memory.
        bool sparse = false;
        if (in.fixed_program && in.kv_indexed && o.kind == ObjectKind::kv_exact)
          for (int t : timeline[id].visits)
            for (auto& u : m.steps[t].uses)
              if (u.object == id && u.read_in_place_bytes && u.read_in_place_bytes < u.bytes) sparse = true;
        base.host_pageable[id] =
            o.kind == ObjectKind::kv_exact && (!in.fixed_program || sparse) && !flag(in.pinned_in_other_phase, id);
        priority[id] = base.host_pageable[id] ? 0. : double(timeline[id].visits.size()) + 1;
        if (in.fixed_program && o.kind == ObjectKind::kv_draft) priority[id] += m.steps.size();
        candidates.push_back(id);
      }
    }
    if (in.fixed_program && !weight && base.keep[id] == Keep::streamed) base.keep[id] = Keep::lent;
    if (flag(in.pinned_in_other_phase, id)) base.host_pageable[id] = 0;
    if (resolved_host_tier(base, id) == FLYX_RES_HOST_PINNED) pinned += o.bytes;
  }
  std::stable_sort(candidates.begin(), candidates.end(), [&](int a, int b) { return priority[a] > priority[b]; });
  auto depth = in.candidate_pull_ahead, stage = in.candidate_stage_ahead;
  const int max_depth = std::min(std::max(1, int(m.steps.size())), pricing ? pricing->max_pull_ahead() : INT_MAX);
  if (depth.empty()) depth = in.fixed_program ? std::vector<int>{1} : std::vector<int>{1, 2};
  std::erase_if(depth, [&](int d) { return d < 1 || d > max_depth; });
  if (stage.empty()) stage = {0};
  std::erase_if(stage, [](int d) { return d < 0; });
  auto unique = [](auto& values) {
    std::set<int> seen;
    std::erase_if(values, [&](int x) { return !seen.insert(x).second; });
  };
  unique(depth);
  unique(stage);
  if (depth.empty()) {
    best.fail_kind = ResidencyFailKind::other;
    best.error = "no legal pull_ahead in [1, " + std::to_string(max_depth) + "]";
    return best;
  }
  if (stage.empty()) {
    best.fail_kind = ResidencyFailKind::other;
    best.error = "no legal stage_ahead";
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
  bool exact = in.certify_small_domain && candidates.size() <= 9;
  PrefillWalkBudget budget{in.max_walks};
  PrefillQuoteKeys incumbent{};
  uint64_t deficit = 0;
  bool exhaustive = exact;
  auto trial = [&](WalkPlan wp) {
    deficit = 0;
    if (!budget.take()) return false;
    if (in.single_copy_experts)
      for (auto& o : m.objects)
        if (o.kind == ObjectKind::expert_group && wp.keep[o.id] == Keep::resident)
          wp.ownership[o.id] = OwnershipPolicy::single_copy;
    if (!in.fixed_program && pin && in.fixed_host_pageable.empty() && !in.manual && pinned > pin) {
      PrefillTierRequest tiers;
      tiers.num_objects = n;
      tiers.pinned_budget_bytes = pin;
      tiers.pull_ahead = wp.pull_ahead;
      tiers.granule_bytes = 1;
      for (auto& o : m.objects) {
        int id = o.id;
        if (resolved_host_tier(wp, id) != FLYX_RES_HOST_PINNED) continue;
        if (!is_weight_object_kind(o.kind)) {
          tiers.base_pinned_bytes += sizes[id];
          continue;
        }
        HostTierCandidate c;
        c.id = id;
        c.first_use_step = timeline[id].first_use();
        c.logical_bytes = o.bytes;
        c.access_bytes_per_pass = o.bytes * timeline[id].pulls.size();
        c.startup_critical = c.first_use_step >= 0 && c.first_use_step < wp.pull_ahead;
        c.pinned_benefit_ms = double(c.access_bytes_per_pass) * (1 + c.startup_critical);
        c.must_be_pinned = flag(in.pinned_in_other_phase, id);
        tiers.candidates.push_back(c);
      }
      auto result = HostTierAllocator::solve_prefill(tiers);
      if (result.feasible)
        for (auto& c : tiers.candidates) wp.host_pageable[c.id] = result.is_pageable[c.id];
    }
    if (in.fixed_program && req) {
      DecodeTierRequest tiers;
      tiers.num_objects = n;
      tiers.pinned_budget_bytes = pin;
      tiers.granule_bytes = in.held_granule_bytes;
      for (auto& o : m.objects)
        if (wp.keep[o.id] == Keep::host_read && !wp.host_pageable[o.id] && !is_weight_object_kind(o.kind))
          tiers.non_candidate_pinned_bytes += sizes[o.id];
      for (auto& o : m.objects)
        if ((wp.keep[o.id] == Keep::host_read || wp.keep[o.id] == Keep::streamed) && !wp.host_pageable[o.id] &&
            is_weight_object_kind(o.kind)) {
          HostTierCandidate c;
          c.id = o.id;
          c.logical_bytes = o.bytes;
          c.pinned_benefit_ms = priority[o.id] * o.bytes;
          c.must_be_pinned =
              flag(in.pinned_in_other_phase, o.id) || !in.fixed_host_pageable.empty() ||
              ((o.kind != ObjectKind::dense_weights || !can_stream) && o.kind != ObjectKind::expert_group);
          c.tie_key = o.id;
          tiers.candidates.push_back(c);
        }
      auto homes = HostTierAllocator::solve_decode(tiers);
      // A streamed pageable layer needs a pinned bounce slot while the next
      // slot is in flight. Reserve those bytes before filling the pinned tier.
      uint64_t largest = 0;
      for (auto& o : m.objects)
        if (o.kind == ObjectKind::dense_weights && wp.keep[o.id] != Keep::resident &&
            (homes.is_pageable[o.id] || wp.host_pageable[o.id]))
          largest = std::max(largest, o.bytes);
      if (largest && pin) {
        tiers.non_candidate_pinned_bytes += (wp.pull_ahead + std::max(1, wp.stage_ahead) + 1) * largest;
        homes = HostTierAllocator::solve_decode(tiers);
      }
      wp.compute_target.resize(n, FLYX_RES_COMPUTE_GPU);
      for (auto& o : m.objects) {
        int i = o.id, layer = o.owner.index;
        wp.host_pageable[i] |= homes.is_pageable[i];
        if (wp.keep[i] != Keep::host_read) continue;
        wp.compute_target[i] = FLYX_RES_COMPUTE_GPU_HOST_READ;
        bool force = req->work.force_host_compute;
        if (o.kind == ObjectKind::dense_weights) {
          DensePath path = wp.host_pageable[i] ? DensePath::streamed : DensePath::host_read;
          if (req->speeds) {
            DenseChoiceRequest choice;
            choice.rows = rows;
            choice.decode_sessions = req->state.decode_sessions;
            choice.allow_auto_cpu = req->work.allow_host_compute;
            choice.force_cpu = force;
            choice.streaming_allowed = can_stream || wp.host_pageable[i];
            DenseOffloadObject obj{i, o.bytes, 1, 0, bool(wp.host_pageable[i]), {}};
            for (auto& fit : req->dense_cpu_fits)
              if (fit.physical_layer == layer) {
                obj.cpu = fit;
                obj.flops_per_row = fit.mlp_flops_per_row;
                break;
              }
            choice.objects.push_back(obj);
            path = choose_dense_paths(choice, *req->speeds).path.front();
          }
          if (path == DensePath::streamed) {
            wp.keep[i] = Keep::streamed;
            wp.compute_target[i] = FLYX_RES_COMPUTE_GPU;
          } else if (path == DensePath::cpu)
            wp.compute_target[i] = FLYX_RES_COMPUTE_CPU;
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
    }
    if (req && in.fixed_program) {
      wp.host_tier.assign(n, FLYX_RES_HOST_UNSPECIFIED);
      for (size_t i = 0; i < n; ++i) wp.host_tier[i] = resolved_host_tier(wp, int(i));
    }
    if (!in.manual && wp.stage_ahead > 0 &&
        std::none_of(wp.host_pageable.begin(), wp.host_pageable.end(), [](auto x) { return x != 0; }))
      wp.stage_ahead = 0;
    auto walked = walk(m, wp, opts, &timeline);
    if (!walked.valid) {
      if (!best.ok) best.error = walked.error;
      return false;
    }
    auto fail = [&](ResidencyFailKind kind, const std::string& why) {
      if (!best.ok &&
          (best.error.empty() || best.fail_kind != ResidencyFailKind::vram || kind == ResidencyFailKind::vram)) {
        best.fail_kind = kind;
        best.error = why;
        // A capacity query must distinguish a measured shortfall from an invalid manifest.
        if (in.fixed_program && kind != ResidencyFailKind::other) {
          best.walk_plan = std::move(wp);
          best.walk_result = std::move(walked);
        }
      }
      return false;
    };
    if (in.fixed_program && req) {
      walked.pageable_stage_bytes = decode_pageable_stage_bytes(m, wp, in.stage_rounds);
    }
    auto need = walk_device_need(walked);
    if (!pricing && over(need, cap)) {
      deficit = need - cap;
      std::string reason = walked.pageable_stage_bytes ? "VRAM including pageable expert groups" : "VRAM";
      return fail(ResidencyFailKind::vram,
                  reason + " need " + std::to_string(need) + " exceeds " + std::to_string(cap));
    }
    if (!pricing && over(walked.host_peak_bytes, pin))
      return fail(ResidencyFailKind::pinned, "pinned memory budget exceeded, need " +
                                                 std::to_string(walked.host_peak_bytes) + ", available " +
                                                 std::to_string(pin));
    if (!pricing && over(walked.host_peak_bytes + walked.private_pageable_bytes, in.budgets.ram_bytes))
      return fail(ResidencyFailKind::ram, "RAM budget exceeded");
    DecodeTransitionContext back{in.decode_resident_in_other_phase, in.decode_held_peak_bytes, in.held_granule_bytes};
    PassTiming t;
    if (in.fixed_program && req && req->speeds) {
      std::vector<ObjectLocation> loc;
      for (size_t i = 0; i < n; ++i)
        loc.push_back(wp.compute_target[i] == FLYX_RES_COMPUTE_CPU ? ObjectLocation::host_compute
                                                                   : ObjectLocation(wp.keep[i]));
      auto estimate = [&](const ResourceManifest&, int step, int, int64_t) { return in.work.at(step); };
      auto price =
          price_decode_round({&m, &wp, &loc, estimate, req->expert_heat, req->speeds}, rows, req->work.post_ctx());
      if (price.ok) {
        t.valid = true;
        t.error.clear();
        t.ttft_ms = t.pass_ms = price.ms;
      }
    }
    if (!t.valid && !pricing) t = price_walk_pass(m, wp, walked, in.speeds, &back);
    if (!t.valid && !pricing) return fail(ResidencyFailKind::other, t.error);
    if (in.price_move_in) {
      t.move_in = count_move_in(m, wp, in.move_in_source, in.must_be_resident, in.move_in_outside,
                                in.held_granule_bytes, in.pack_resident_weights_in_pool);
      t.move_in.ms = price_move_in_ms(t.move_in, in.speeds);
    }
    std::shared_ptr<PrefillQuote> q;
    if (pricing) {
      WalkSource src;
      src.manifest = &m;
      src.walk_plan = &wp;
      src.shape = in.shape;
      auto priced = pricing->quote(src, &walked, &opts, &budget);
      if (!priced.feasible) {
        if (!priced.valid) exhaustive = false;
        if (priced.fail_kind == ResidencyFailKind::vram && priced.fail_need_bytes > priced.fail_budget_bytes)
          deficit = priced.fail_need_bytes - priced.fail_budget_bytes;
        return fail(priced.fail_kind, priced.error);
      }
      t.valid = true;
      t.pass_ms = priced.pass_ms;
      t.ttft_ms = t.pass_ms + priced.home_ms();
      t.compute_total_ms = priced.compute_ms;
      t.exposed_transfer_total_ms = priced.exposed_transfer_ms;
      t.decode_copy_back_ms = priced.decode_copy_back_ms;
      t.kv_reload_ms = priced.kv_reload_ms;
      t.transition_vmm_ms = priced.transition_vmm_ms;
      if (priced.move_in.ms > 0) t.move_in = priced.move_in;
      // Keep only the score and pass summaries while comparing candidates.
      priced.first = {};
      q = std::make_shared<PrefillQuote>(std::move(priced));
    }
    t.total_ms = in.formula.total_ms(t.ttft_ms, t.move_in.ms);
    auto keys = q ? q->keys : keys_of(t, walked);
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
    best.prefill_quote = std::move(q);
    return true;
  };
  for (int pull : depth)
    for (int ahead : stage) {
      if (ahead == pull && std::find(stage.begin(), stage.end(), 0) != stage.end()) continue;
      base.pull_ahead = pull;
      base.stage_ahead = ahead;
      auto place = [&](WalkPlan& p, int id) {
        p.keep[id] = Keep::resident;
        if (!is_weight_object_kind(m.objects[id].kind)) p.host_pageable[id] = 0;
      };
      if (budget.exhausted) break;
      if (in.manual || candidates.empty()) {
        trial(base);
        continue;
      }
      const bool try_all = !exact || bool(req);
      if (try_all && !(req && req->work.force_host_compute)) {
        auto local = base;
        for (int id : candidates) place(local, id);
        // With no migration and no host reads, a wholly resident pass has
        // reached its compute floor. Do not repeat it for every queue depth.
        if (trial(std::move(local)) && (!in.price_move_in || best.timing.move_in.ms == 0)) {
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
          for (size_t j = 0; j < candidates.size(); j++)
            if (mask & (size_t(1) << j)) place(choice, candidates[j]);
          trial(std::move(choice));
        }
        continue;
      }
      // The packed size of a stage depends on which expert groups remain
      // pageable. Re-price the actual residual stage after each reduction.
      auto floor = walk(m, base, opts, &timeline);
      uint64_t room = cap ? cap - std::min(cap, floor.held_peak_bytes) : UINT64_MAX;
      while (room && !budget.exhausted) {
        auto partial = base;
        uint64_t used = 0;
        for (int id : candidates)
          if (sizes[id] <= room - used) {
            place(partial, id);
            used += sizes[id];
          }
        if (!used || trial(std::move(partial)) || !deficit) break;
        room = used - std::min(used, deficit);
      }
      if (!budget.exhausted) trial(base);
    }
  best.walks_evaluated = budget.walks_used;
  best.budget_exhausted = budget.exhausted;
  best.exact = exhaustive && !budget.exhausted;
  best.search_method = best.exact ? "exact_subsets" : "ranked";
  if (!best.ok) return best;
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
