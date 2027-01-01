// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/bound_pass.h"

#include "core/plan/decode_round_cost.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/prefill_layout.h"
#include "core/plan/unified_planner.h"

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

namespace {

// Whether decode layout `d` keeps weight `o` (of the snapshot `st`) in pageable host memory: by the live tier, else the
// plan's.
bool decode_weight_pageable(const UnifiedPlan& d, const RuntimeStateSnapshot& st, const ResourceObject& o) {
  const WalkPlan& wp = d.walk_plan;
  const size_t id = size_t(o.id);
  if (o.id < 0) return false;
  return st.pageable_weight(object_key_of(o)) || host_copy_pageable(wp, id);
}

}  // namespace

bool pass_reads_decode_weights(const UnifiedPlan& d, const RuntimeStateSnapshot& st, int rows,
                               bool stage_pageable_experts) {
  if (!d.manifest) return false;
  const WalkPlan& wp = d.walk_plan;
  for (const ResourceObject& o : d.manifest->objects) {
    if (!is_weight_object_kind(o.kind)) continue;
    const size_t id = size_t(o.id);
    if (o.id < 0 || id >= wp.keep.size()) return false;
    const Keep home = wp.keep[id];
    if (home != Keep::resident && home != Keep::host_read) return false;
    if (cpu_computes(wp, id)) return false;
    const bool pageable = decode_weight_pageable(d, st, o);
    if (pageable && stage_pageable_experts && home == Keep::host_read && o.kind == ObjectKind::expert_group &&
        o.owner.kind == OwnerKind::layer)
      continue;
    if (stay_home_weight_keep(home, o.kind, pageable, rows, /*stream_cold_experts=*/false) != home)
      return false;
  }
  return true;
}

bool prompt_may_take_layout(const PlanRequest& req) {
  const int rows = std::max(req.work.rows, 1);
  const bool shaped = rows >= req.state.min_shape_rows && rows > req.work.bound_pass_rows;
  return !req.hand_plan_override && req.candidate_shapes.empty() && !shaped &&
         (req.state.max_prefill_rows <= 0 || rows <= req.state.max_prefill_rows) && !req.state.weights_on_disk;
}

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
    groups.push_back({layer, o->bytes, std::max(int(o->expert_count), 1), shares.share(*o),
                      tk == rounds.top_k_by_layer.end() ? 0 : tk->second});
  }
  *stage_holds = decode_pageable_stage_bytes(m, d.walk_plan, rounds) <= d.walk_result.pageable_stage_bytes;
  if (!req.speeds || !req.speeds->valid()) return {};
  const HardwareSpeeds& sp = *req.speeds;
  return price_bound_pass_stage(groups, rows, sp.copy_back_bytes_per_ms(), 2.0 * sp.gpu_launch_overhead_ms,
                                req.publish_overhead_ms, publishes);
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

BoundPassRoom UnifiedPlanner::bound_pass_room(const UnifiedPlan& decode, int64_t post_ctx, const LayoutRounds& rounds,
                                              const BoundPassFacts& facts, const BoundPassBuilders& build) {
  BoundPassRoom room;
  if (!decode.ok) return room;
  const std::optional<SessionBytes> none = build.session_bytes(0);
  if (!none) return room;
  room.priced = true;
  // Every session keeps the room, and it never takes what the full-context sessions the load holds without it need:
  // priced for those sessions or the ones that may decode together, the more.
  BoundPassSessionPromise promise;
  promise.decode_budget = facts.decode_budgets.device_bytes;
  promise.held_bytes = decode.held_peak_bytes;
  promise.holds_every_weight = holds_every_weight(decode);
  promise.session_bytes = none->device;
  promise.bill_bytes = none->bill;
  promise.committed_sessions = std::max(1, facts.committed_sessions);
  promise.decode_sessions = facts.session_limit == 0 ? kAutomaticDecodeSessions : std::max(1, facts.session_limit);
  promise.ceiling = facts.session_limit > 0 ? facts.session_limit : facts.default_sessions;
  room.full_sessions = promise.full_sessions();
  room.sessions = uint64_t(std::max(room.full_sessions, promise.decode_sessions));
  // Before any publish has run, what one costs past its copies is timed here: solving a prompt's own layout, with the
  // decode layout it returns to, is what the two publishes solve.  On a planner of its own, its manifests built first
  // by a narrower pass; the prompt's own layout solved as without the room (the whole budget, no bound layout
  // borrowed).  A publish timed so leaves out its mapping: what the prompt's own layout maps past the decode layout is
  // priced beside it (own_layout_vmm_ms).  Its move back to the decode layout is the planner's price of that layout.
  std::optional<UnifiedPlanner> own_planner;
  if (!facts.publish_observed) own_planner.emplace();
  const uint64_t decode_need = walk_device_need(decode.walk_result);
  room.round_tokens = layout_round_tokens(rounds);
  room.base = layout_token_price(rounds, room.round_tokens, decode, kLayoutPriceContext);
  std::vector<PlanRequest> kept_rounds;
  // Widths from two rounds' rows, doubling.
  for (int rows = 2 * FLYX_MAX_ROWS; rows <= facts.widest_rows; rows *= 2) {
    const std::optional<SessionBytes> size = build.session_bytes(rows);
    if (!size) break;
    const uint64_t each = size->bill - std::min(size->bill, none->bill);
    if (each == 0) break;  // the backend keeps no room for such passes (no paged runtime, or no such passes at all)
    BoundPassWidthQuote q;
    q.rows = rows;
    q.device_bytes = each * room.sessions;
    PrefillBudgets budgets = facts.decode_budgets;
    const std::optional<uint64_t> room_budget = promise.budget_with_room(each);
    if (!room_budget) break;
    budgets.device_bytes = *room_budget;
    // The rounds' pageable expert stage covers such a pass's routed groups (WorkBatch::bound_pass_rows).
    WorkBatch round = build.work(1, 0, /*decode=*/true);
    round.bound_pass_rows = rows;
    PlanRequest req = build.request(round);
    req.state.budgets = budgets;
    req.state.decode_budgets = budgets;
    const UnifiedPlan kept_layout = solve_decode_layout(req, post_ctx, /*use_cache=*/false);
    if (!kept_layout.ok) break;
    q.token_ms = layout_token_price(rounds, room.round_tokens, kept_layout, kLayoutPriceContext).ms;
    PlanRequest pass = req;
    pass.work = build.work(rows, 0, /*decode=*/false);
    pass.work.bound_pass_rows = rows;
    if (own_planner) {
      PlanRequest own = pass;
      own.work.bound_pass_rows = 0;
      own.state.active_phase = 0;
      own.state.budgets = facts.decode_budgets;
      own.state.decode_budgets = own.state.budgets;
      if (room.quotes.empty()) {
        PlanRequest first = own;
        first.work = build.work(FLYX_MAX_ROWS, 0, /*decode=*/false);
        (void)own_planner->plan(first);
      }
      // Solved from nothing each time (the solved layouts dropped, the manifests kept), as a prompt's two publishes
      // solve the two layouts.
      std::vector<double> solves_ms;
      UnifiedPlan own_layout;
      for (int i = 0; i < kPublishSolves; ++i) {
        own_planner->clear_cache();
        const double ms = build.time_ms([&] { own_layout = own_planner->plan(own); });
        if (!own_layout.ok) break;
        solves_ms.push_back(ms);
      }
      if (own_layout.ok) {
        pass.publish_overhead_ms = publish_from_solves_ms(std::move(solves_ms));
        if (facts.vmm) {
          const VmmCostModel& vmm = *facts.vmm;
          const uint64_t need = walk_device_need(own_layout.walk_result);
          q.extras.maps_ms =
              own_layout_vmm_ms(need, decode_need, vmm.granule_bytes,
                                vmm.map_ms_per_granule + vmm.access_ms_per_granule + vmm.unmap_ms_per_granule);
          q.extras.unmaps_ms = own_layout_vmm_ms(need, decode_need, vmm.granule_bytes, vmm.unmap_ms_per_granule);
        }
        q.extras.move_back_ms = own_layout.move_to_decode_ms;
      }
    }
    q.publish_ms = pass.publish_overhead_ms;
    kept_rounds.push_back(std::move(req));
    if (const auto saved = bound_pass_saving_ms(kept_layout, pass, rows)) q.saved_ms = *saved + q.extras.ms();
    room.quotes.push_back(q);
  }
  room.tokens = kPriorPassTokens;
  room.first_output_weight = choices_.workload.first_output_weight;
  // The end of the served context, with a width's room and without any: a decoded token on the decode layout there, and
  // the passes of a prompt that fills it.  That prompt is solved as the loop solves one, on a planner of its own (the
  // caches keep only what the load's rounds solve), the room of the sessions its budgets bill taken off them.  Its last
  // kFullPromptRows rows are solved, where the K/V is largest, and each solve is bounded: a longer prompt has a manifest
  // and a walk more for every pass, and where the host's RAM holds it at no width, the search goes on to ever narrower
  // passes.  A prompt unsolved within the bound counts as one that fits at no width.
  // The K/V a session maps outside the manifest as it grows (the MTP layer's) comes off them too: at the start of a
  // session it is empty, and no session is open here to report it.
  const int full_ctx = std::max(facts.max_ctx, 1);
  const int full_rows = std::min(full_ctx, kFullPromptRows);
  const auto less = [](PrefillBudgets b, uint64_t bytes) {
    if (b.device_bytes > 0) b.device_bytes = b.device_bytes > bytes ? b.device_bytes - bytes : 1;  // 0: unbounded
    return b;
  };
  const auto full_token_ms = [&](PlanRequest round) {
    round.state.budgets = less(round.state.budgets, none->demand);
    round.state.decode_budgets = round.state.budgets;
    const UnifiedPlan layout = solve_decode_layout(round, full_ctx, /*use_cache=*/false);
    return layout.ok ? layout_token_price(rounds, room.round_tokens, layout, full_ctx).ms
                     : std::numeric_limits<double>::infinity();
  };
  UnifiedPlanner full_planner;
  const auto full_prompt = [&](int rows, uint64_t room_bytes, const PrefillBudgets& decode_budgets) {
    WorkBatch work = build.work(full_rows, full_ctx - full_rows, /*decode=*/false);
    work.bound_pass_rows = rows;
    PlanRequest req = build.request(work);
    req.state.active_phase = 0;
    req.prefill_policy.max_walks = kFullPromptWalks;
    req.prefill_policy.max_stay_passes = kFullPromptStayPasses;
    // No sub-batch is wider than an explicit prefill_chunk.
    if (facts.prefill_chunk > 0) req.state.max_prefill_rows = std::min(req.state.max_prefill_rows, facts.prefill_chunk);
    const uint64_t taken = room_bytes + none->demand;
    req.state.budgets = less(req.state.budgets, taken);
    req.state.decode_budgets = less(decode_budgets, none->demand);
    if (req.budget_for_shape)
      req.budget_for_shape = [live = req.budget_for_shape, less,
                              taken](const HandPlanShape& shape) -> std::optional<PrefillBudgets> {
        const auto b = live(shape);
        return b ? std::optional(less(*b, taken)) : std::nullopt;
      };
    const UnifiedPlan prompt = full_planner.plan(req);
    std::optional<HandPlanShape> shape;
    if (prompt.ok) shape = prompt.shape;
    if (shape && facts.prefill_chunk > 0)
      shape->pass_rows = std::min(shape->pass_rows > 0 ? shape->pass_rows : full_rows, facts.prefill_chunk);
    return shape;
  };
  std::optional<double> bare_token_ms;
  const auto full_token_extra_ms = [&](size_t i) {
    if (!bare_token_ms) {
      PlanRequest bare = kept_rounds[i];
      bare.work.bound_pass_rows = 0;
      bare.state.budgets = facts.decode_budgets;
      bare_token_ms = full_token_ms(bare);
    }
    return std::isfinite(*bare_token_ms) ? full_token_ms(kept_rounds[i]) - *bare_token_ms : 0.0;
  };
  std::optional<HandPlanShape> bare_prompt;
  const auto narrows_full_prompt = [&](size_t i) {
    if (!bare_prompt) bare_prompt = full_prompt(0, 0, facts.decode_budgets);
    if (!bare_prompt) return false;
    const uint64_t each = room.quotes[i].device_bytes / room.sessions;
    const auto prompt = full_prompt(room.quotes[i].rows, each * uint64_t(promise.committed_sessions),
                                    kept_rounds[i].state.budgets);
    return !prompt || narrower_prompt_passes(*prompt, *bare_prompt, full_rows);
  };
  room.rows = settle_bound_pass_rows(room.quotes, room.base.ms, room.tokens, room.first_output_weight,
                                     full_token_extra_ms, narrows_full_prompt);
  return room;
}

}  // namespace flyx::plan
