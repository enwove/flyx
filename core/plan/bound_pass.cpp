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

namespace {

BoundPassSessionPromise session_promise(const UnifiedPlan& decode, const BoundPassFacts& facts,
                                        const SessionBytes& none) {
  BoundPassSessionPromise promise;
  promise.decode_budget = facts.decode_budgets.device_bytes;
  promise.held_bytes = decode.held_peak_bytes;
  promise.holds_every_weight = holds_every_weight(decode);
  promise.session_bytes = none.device;
  promise.bill_bytes = none.bill;
  promise.committed_sessions = std::max(1, facts.committed_sessions);
  promise.decode_sessions = facts.session_limit == 0 ? kAutomaticDecodeSessions : std::max(1, facts.session_limit);
  promise.ceiling = facts.session_limit > 0 ? facts.session_limit : facts.default_sessions;
  return promise;
}

// A device budget with `bytes` taken off it (0: unbounded, and stays so).
PrefillBudgets less(PrefillBudgets b, uint64_t bytes) {
  if (b.device_bytes > 0) b.device_bytes = b.device_bytes > bytes ? b.device_bytes - bytes : 1;
  return b;
}

// Prices each width a session could keep room for, then checks the one chosen at the end of the served context.
class RoomSearch {
 public:
  RoomSearch(UnifiedPlanner& planner, const UnifiedPlan& decode, int64_t post_ctx, const LayoutRounds& rounds,
             const BoundPassFacts& facts, const BoundPassBuilders& build, const SessionBytes& none)
      : planner_(planner), post_ctx_(post_ctx), rounds_(rounds), facts_(facts), build_(build), none_(none),
        promise_(session_promise(decode, facts, none)), decode_need_(walk_device_need(decode.walk_result)) {
    room_.priced = true;
    // Every session keeps the room, and it never takes what the full-context sessions the load holds without it need:
    // priced for those sessions or the ones that may decode together, the more.
    room_.full_sessions = promise_.full_sessions();
    room_.sessions = uint64_t(std::max(room_.full_sessions, promise_.decode_sessions));
    room_.round_tokens = layout_round_tokens(rounds);
    room_.base = layout_token_price(rounds, room_.round_tokens, decode, kLayoutPriceContext);
    if (!facts.publish_observed) own_planner_.emplace();
  }

  BoundPassRoom run(double first_output_weight) {
    for (int rows = 2 * FLYX_MAX_ROWS; rows <= facts_.widest_rows && quote(rows); rows *= 2) {
    }
    room_.tokens = kPriorPassTokens;
    room_.first_output_weight = first_output_weight;
    room_.rows = settle_bound_pass_rows(
        room_.quotes, room_.base.ms, room_.tokens, first_output_weight,
        [&](size_t i) { return full_token_extra_ms(i); }, [&](size_t i) { return narrows_full_prompt(i); });
    return std::move(room_);
  }

 private:
  // One width's price; false where neither it nor a wider one has a room.
  bool quote(int rows) {
    const std::optional<SessionBytes> size = build_.session_bytes(rows);
    if (!size) return false;
    const uint64_t each = size->bill - std::min(size->bill, none_.bill);
    if (each == 0) return false;  // the backend keeps no room for such passes (no paged runtime, or none at all)
    const std::optional<uint64_t> budget = promise_.budget_with_room(each);
    if (!budget) return false;
    // The rounds' pageable expert stage covers such a pass's routed groups (WorkBatch::bound_pass_rows).
    WorkBatch round = build_.work(1, 0, /*decode=*/true);
    round.bound_pass_rows = rows;
    PlanRequest kept = build_.request(round);
    kept.state.budgets = facts_.decode_budgets;
    kept.state.budgets.device_bytes = *budget;
    kept.state.decode_budgets = kept.state.budgets;
    const UnifiedPlan layout = planner_.solve_decode_layout(kept, post_ctx_, /*use_cache=*/false);
    if (!layout.ok) return false;

    BoundPassWidthQuote q;
    q.rows = rows;
    q.device_bytes = each * room_.sessions;
    q.token_ms = layout_token_price(rounds_, room_.round_tokens, layout, kLayoutPriceContext).ms;
    PlanRequest pass = kept;
    pass.work = build_.work(rows, 0, /*decode=*/false);
    pass.work.bound_pass_rows = rows;
    if (own_planner_) price_own_layout(&pass, &q);
    q.publish_ms = pass.publish_overhead_ms;
    if (const auto saved = bound_pass_saving_ms(layout, pass, rows)) q.saved_ms = *saved + q.extras.ms();
    kept_rounds_.push_back(std::move(kept));
    room_.quotes.push_back(q);
    return true;
  }

  // Before any publish has run, what one costs past its copies is timed here: solving a prompt's own layout, with the
  // decode layout it returns to, is what the two publishes solve.  On a planner of its own, its manifests built first
  // by a narrower pass; the prompt's own layout solved as without the room (the whole budget, no bound layout
  // borrowed).  A publish timed so leaves out its mapping: what the prompt's own layout maps past the decode layout is
  // priced beside it (own_layout_vmm_ms).  Its move back to the decode layout is the planner's price of that layout.
  void price_own_layout(PlanRequest* pass, BoundPassWidthQuote* q) {
    PlanRequest own = *pass;
    own.work.bound_pass_rows = 0;
    own.state.active_phase = 0;
    own.state.budgets = facts_.decode_budgets;
    own.state.decode_budgets = own.state.budgets;
    if (room_.quotes.empty()) {
      PlanRequest first = own;
      first.work = build_.work(FLYX_MAX_ROWS, 0, /*decode=*/false);
      (void)own_planner_->plan(first);
    }
    // Solved from nothing each time (the solved layouts dropped, the manifests kept), as a prompt's two publishes
    // solve the two layouts.
    std::vector<double> solves_ms;
    UnifiedPlan layout;
    for (int i = 0; i < kPublishSolves; ++i) {
      own_planner_->clear_cache();
      const double ms = build_.time_ms([&] { layout = own_planner_->plan(own); });
      if (!layout.ok) return;
      solves_ms.push_back(ms);
    }
    pass->publish_overhead_ms = publish_from_solves_ms(std::move(solves_ms));
    if (facts_.vmm) {
      const VmmCostModel& vmm = *facts_.vmm;
      const auto past_decode_ms = [&](double ms_per_granule) {
        return own_layout_vmm_ms(walk_device_need(layout.walk_result), decode_need_, vmm.granule_bytes, ms_per_granule);
      };
      q->extras.maps_ms =
          past_decode_ms(vmm.map_ms_per_granule + vmm.access_ms_per_granule + vmm.unmap_ms_per_granule);
      q->extras.unmaps_ms = past_decode_ms(vmm.unmap_ms_per_granule);
    }
    q->extras.move_back_ms = layout.move_to_decode_ms;
  }

  // The end of the served context, with a width's room and without any: a decoded token on the decode layout there, and
  // the passes of a prompt that fills it.  The K/V a session maps outside the manifest as it grows (the MTP layer's)
  // comes off both budgets: at the start of a session it is empty, and no session is open here to report it.
  double full_token_ms(PlanRequest round) {
    round.state.budgets = less(round.state.budgets, none_.demand);
    round.state.decode_budgets = round.state.budgets;
    const UnifiedPlan layout = planner_.solve_decode_layout(round, full_ctx_, /*use_cache=*/false);
    return layout.ok ? layout_token_price(rounds_, room_.round_tokens, layout, full_ctx_).ms
                     : std::numeric_limits<double>::infinity();
  }
  double full_token_extra_ms(size_t i) {
    if (!bare_token_ms_) {
      PlanRequest bare = kept_rounds_[i];
      bare.work.bound_pass_rows = 0;
      bare.state.budgets = facts_.decode_budgets;
      bare_token_ms_ = full_token_ms(bare);
    }
    return std::isfinite(*bare_token_ms_) ? full_token_ms(kept_rounds_[i]) - *bare_token_ms_ : 0.0;
  }

  // The passes of that prompt, solved as quote() solves one, on a planner of its own (the caches keep only what the
  // load's rounds solve), the room of the sessions its budgets bill taken off them.  Its last kFullPromptRows rows are
  // solved, where the K/V is largest, and each solve is bounded: a longer prompt has a manifest and a walk more for
  // every pass, and where the host's RAM holds it at no width, the search goes on to ever narrower passes.  A prompt
  // unsolved within the bound counts as one that fits at no width.
  std::optional<HandPlanShape> full_prompt(int rows, uint64_t room_bytes, const PrefillBudgets& decode_budgets) {
    WorkBatch work = build_.work(full_rows_, full_ctx_ - full_rows_, /*decode=*/false);
    work.bound_pass_rows = rows;
    PlanRequest req = build_.request(work);
    req.state.active_phase = 0;
    req.prefill_policy.max_walks = kFullPromptWalks;
    req.prefill_policy.max_stay_passes = kFullPromptStayPasses;
    const int chunk = facts_.prefill_chunk;  // no sub-batch is wider than an explicit one
    if (chunk > 0) req.state.max_prefill_rows = std::min(req.state.max_prefill_rows, chunk);
    const uint64_t taken = room_bytes + none_.demand;
    req.state.budgets = less(req.state.budgets, taken);
    req.state.decode_budgets = less(decode_budgets, none_.demand);
    if (req.budget_for_shape)
      req.budget_for_shape = [live = req.budget_for_shape,
                              taken](const HandPlanShape& shape) -> std::optional<PrefillBudgets> {
        const auto b = live(shape);
        return b ? std::optional(less(*b, taken)) : std::nullopt;
      };
    const UnifiedPlan prompt = full_planner_.plan(req);
    if (!prompt.ok) return std::nullopt;
    HandPlanShape shape = prompt.shape;
    if (chunk > 0) shape.pass_rows = std::min(shape.pass_rows > 0 ? shape.pass_rows : full_rows_, chunk);
    return shape;
  }
  bool narrows_full_prompt(size_t i) {
    if (!bare_prompt_) bare_prompt_ = full_prompt(0, 0, facts_.decode_budgets);
    if (!bare_prompt_) return false;
    const uint64_t each = room_.quotes[i].device_bytes / room_.sessions;
    const auto prompt = full_prompt(room_.quotes[i].rows, each * uint64_t(promise_.committed_sessions),
                                    kept_rounds_[i].state.budgets);
    return !prompt || narrower_prompt_passes(*prompt, *bare_prompt_, full_rows_);
  }

  UnifiedPlanner& planner_;
  const int64_t post_ctx_;
  const LayoutRounds& rounds_;
  const BoundPassFacts& facts_;
  const BoundPassBuilders& build_;
  const SessionBytes none_;  // a session's that keeps no room
  const BoundPassSessionPromise promise_;
  const uint64_t decode_need_;
  const int full_ctx_ = std::max(facts_.max_ctx, 1);
  const int full_rows_ = std::min(full_ctx_, kFullPromptRows);

  BoundPassRoom room_;
  std::vector<PlanRequest> kept_rounds_;  // each quote's decode round
  std::optional<UnifiedPlanner> own_planner_;  // none once a publish has been measured
  UnifiedPlanner full_planner_;
  std::optional<double> bare_token_ms_;  // without any room, at the end of the context
  std::optional<HandPlanShape> bare_prompt_;
};

}  // namespace

BoundPassRoom UnifiedPlanner::bound_pass_room(const UnifiedPlan& decode, int64_t post_ctx, const LayoutRounds& rounds,
                                              const BoundPassFacts& facts, const BoundPassBuilders& build) {
  const std::optional<SessionBytes> none = decode.ok ? build.session_bytes(0) : std::nullopt;
  if (!none) return {};
  return RoomSearch(*this, decode, post_ctx, rounds, facts, build, *none).run(choices_.workload.first_output_weight);
}

}  // namespace flyx::plan
