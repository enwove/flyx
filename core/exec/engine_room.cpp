// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The engine's room: the context and the sessions the device and host memory hold beside the weights.
#include "core/exec/engine.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/budget.h"
#include "core/exec/generation.h"
#include "core/exec/plans.h"
#include "core/exec/session_room.h"
#include "core/exec/unified_session_capacity.h"
#include "core/interfaces/options.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/plan/budget.h"
#include "core/plan/decode_round_cost.h"
#include "core/plan/load_placement.h"
#include "core/plan/pageable_stage.h"
#include "core/plan/resource_walk.h"
#include "core/plan/walk_index.h"

namespace flyx {

void debit_extra_arenas(plan::PrefillBudgets& budget, const flyx_seq_size& size,
                        size_t sessions, int committed) {
  if (sessions <= size_t(committed)) return;
  const size_t extra = sessions - size_t(committed);
  const auto debit = [extra](uint64_t& room, uint64_t bytes) {
    if (room) room = bytes > (room - 1) / extra ? 1 : room - bytes * extra;
  };
  debit(budget.device_bytes, plan::session_device_bill(size, true));
  debit(budget.pinned_bytes, size.pinned);
  debit(budget.ram_bytes, size.host);
}

plan::ContextFit decode_layout_fit(const plan::UnifiedPlan& layout, const plan::PrefillBudgets& budget,
                                    bool before_weights) {
  using plan::ContextFit;
  using plan::CtxLimit;
  const auto& walk = layout.walk_result;
  if (!layout.manifest || !walk.valid)
    return ContextFit::unsized(layout.error.empty() ? "cannot size the full decode layout" : layout.error);
  const uint64_t device = plan::walk_device_need(walk);
  // With the sessions' graph room the solve lent it: its rounds capture no graphs of it.
  const uint64_t device_budget = budget.device_bytes ? budget.device_bytes + layout.lent_graph_bytes : 0;
  if (device_budget && device > device_budget)
    return ContextFit::shortage(CtxLimit::kGpu, "decode VRAM", device, device_budget);
  if (!layout.ok) return ContextFit::unsized(layout.error.empty() ? "cannot solve decode layout" : layout.error);
  const uint64_t pinned = before_weights ? plan::quoted_load_pinned_bytes(layout) : walk.host_peak_bytes;
  if (budget.pinned_bytes && pinned > budget.pinned_bytes)
    return ContextFit::shortage(CtxLimit::kHost, "pinned decode RAM", pinned, budget.pinned_bytes);
  const uint64_t ram = pinned + std::min(UINT64_MAX - pinned, walk.private_pageable_bytes);
  if (budget.ram_bytes && ram > budget.ram_bytes)
    return ContextFit::shortage(CtxLimit::kHost, "decode RAM", ram, budget.ram_bytes);
  return {};
}

SessionKeep session_keep(uint64_t total, int64_t user_reserve, uint64_t live_floor, uint64_t device_floor,
                         uint64_t granularity) {
  const bool gpu_paged = os::gpu_memory_paged();
  SessionKeep k;
  k.wddm = plan::wddm_device_memory(gpu_paged, std::max(live_floor, device_floor));
  k.kept = exec::session_device_reserve(total, gpu_paged, user_reserve, live_floor, device_floor, granularity);
  k.session = plan::session_room_device_reserve(k.kept, k.wddm, user_reserve >= 0);
  return k;
}

plan::ContextFit Engine::check_shared_kv_fit(int end, const Session* reuse, const std::vector<KvForecast>& running,
                                             KvForecast* incoming, const plan::SessionPlan* requested,
                                             const SessionChange& change) {
  using plan::ContextFit;
  using plan::CtxLimit;
  *incoming = {};
  if (!unified_manifest_load_ || !api_->kv_pool_usage || !steady_decode_budgets_) return {};

  std::lock_guard<std::recursive_mutex> lock(resource_plan_mu());
  const auto& plan_in = requested ? *requested : full_session_;
  const bool continuing = reuse && reuse->capacity() >= plan_in.layout.max_ctx;
  const uint64_t id = reuse ? reuse->plan_session_id() : 0;
  auto work = make_unified_work_batch(1, 0, true);
  work.max_ctx = continuing ? reuse->capacity() : plan_in.layout.max_ctx;
  const int64_t demand_end = work.decode_demand_end(end);
  flyx_kv_pool_usage all{}, current{};
  if (api_->kv_pool_usage(bm_, 0, 0, &all) != 0) return ContextFit::unsized("cannot query shared KV pool usage");
  current = all;
  if (id && api_->kv_pool_usage(bm_, id, demand_end, &current) != 0)
    return ContextFit::unsized("cannot query session KV pool usage");

  interfaces::BoundModelTree bound;
  if (continuing) {
    bound.session.kv_geometry = reuse->kv_geometry();
    incoming->demand_device = std::max(current.demand_live, current.demand_target);
  } else if (work.max_ctx != full_session_.layout.max_ctx || plan_in.size.demand_device) {
    // A short sequence can have different KV homes, index groups and arena thresholds.
    // Quote its actual layout, at the requested end, without creating a sequence.
    auto layout = plan_in.layout;
    layout.paged_kv = FLYX_PAGED_KV_SESSION;
    layout.demand_end = demand_end;
    flyx_seq_size size{};
    std::string why;
    if (!query_seq_geometry(api_, bm_, layout, &size, &bound.session.kv_geometry, &why))
      return ContextFit::unsized(why.empty() ? "cannot query session K/V geometry" : why);
    incoming->demand_device = size.demand_device;
  } else {
    bound.session.kv_geometry = load_kv_geometry_.get();
  }
  bound.session.context_cap = work.max_ctx;

  plan::PrefillBudgets held{current.other_device, current.other_pinned,
                            current.other_pinned + current.other_pageable};
  auto add = [](uint64_t& total, uint64_t n) { total += std::min(UINT64_MAX - total, n); };
  auto difference = [](uint64_t a, uint64_t b) { return a - std::min(a, b); };
  for (const uint64_t peer : change.leaving) {
    flyx_kv_pool_usage others{};
    if (api_->kv_pool_usage(bm_, peer, 0, &others) != 0) return ContextFit::unsized("cannot query idle session KV pool usage");
    const uint64_t pinned = difference(all.other_pinned, others.other_pinned);
    const uint64_t pageable = difference(all.other_pageable, others.other_pageable);
    held.device_bytes = difference(held.device_bytes, difference(all.other_device, others.other_device));
    held.pinned_bytes = difference(held.pinned_bytes, pinned);
    held.ram_bytes = difference(held.ram_bytes, pinned + pageable);
  }
  add(held.device_bytes, incoming->demand_device);
  // A peer's physical pages are already in held. Only add the still-unmapped part
  // of its forecast. Simulated peers at load have no session ID and no live pages.
  for (const auto& r : running) {
    flyx_kv_pool_usage others = all;
    if (r.session_id && api_->kv_pool_usage(bm_, r.session_id, 0, &others) != 0)
      return ContextFit::unsized("cannot query peer session KV pool usage");
    const uint64_t device = difference(all.other_device, others.other_device);
    const uint64_t pinned = difference(all.other_pinned, others.other_pinned);
    const uint64_t pageable = difference(all.other_pageable, others.other_pageable);
    add(held.device_bytes, difference(r.pages.device_bytes, difference(device, others.demand_live)));
    add(held.device_bytes, difference(r.demand_device, others.demand_live));
    add(held.pinned_bytes, difference(r.pages.pinned_bytes, pinned));
    add(held.ram_bytes, difference(r.pages.ram_bytes, pinned + pageable));
  }
  auto budget = *steady_decode_budgets_;
  const size_t sessions = std::max(running.size() + 1, size_t(ledger_.reservations("session")) -
                                                           change.leaving.size() + size_t(change.made));
  debit_extra_arenas(budget, full_session_.size, sessions, sessions_.committed());
  auto debit = [](uint64_t& room, uint64_t bytes) {
    if (!room) return true;  // unbounded
    if (bytes >= room) return false;
    room -= bytes;
    return true;
  };
  if (!debit(budget.device_bytes, held.device_bytes))
    return ContextFit::shortage(CtxLimit::kGpu, "decode VRAM", held.device_bytes, budget.device_bytes);
  if (!debit(budget.pinned_bytes, held.pinned_bytes))
    return ContextFit::shortage(CtxLimit::kHost, "pinned decode RAM", held.pinned_bytes, budget.pinned_bytes);
  if (!debit(budget.ram_bytes, held.ram_bytes))
    return ContextFit::shortage(CtxLimit::kHost, "decode RAM", held.ram_bytes, budget.ram_bytes);

  // The same sparse spans and placement choices as decode, including FP8 scales and draft copies.
  const auto loop = make_unified_loop_context();
  plan::PlanRequest request = exec::make_plan_request(loop, &bound, work);
  request.state = exec::snapshot_runtime_state(loop, work);
  request.state.budgets = budget;
  request.state.decode_budgets = budget;
  request.state.graph_room = graph_room_state(sessions);
  const auto candidate = unified_planner_.solve_decode_layout(request, end, /*use_cache=*/false);
  if (auto fit = decode_layout_fit(candidate, budget); !fit.fits()) return fit;

  incoming->round_ms = candidate.exec_ms;
  incoming->holds_layers = plan::holds_every_layer(candidate);
  if (!incoming->holds_layers) {
    // No CPU MLPs: a prompt pass streams the dense layers off the device, whose further rows cost the GPU's work alone.
    plan::DecodeRoundModel rows;
    rows.manifest = candidate.manifest.get();
    rows.walk = &candidate.walk_plan;
    rows.locations = &candidate.object_locations;
    rows.estimate = loop.estimate_step_work;
    rows.heat = &expert_heat_;
    rows.speeds = &hardware_speeds_;
    const int wide = std::max(2, prefill_base());
    const auto one = plan::price_decode_round(rows, 1, end), pass = plan::price_decode_round(rows, wide, end);
    if (one.ok && pass.ok) incoming->prompt_row_ms = std::max(0.0, pass.ms - one.ms) / (wide - 1);
  }
  const auto& layout = candidate.walk_plan;
  const uint64_t gran = std::max<uint64_t>(1, candidate.walk_granule_bytes);
  const plan::WalkIndex index(*candidate.manifest);
  for (const auto& obj : candidate.manifest->objects) {
    if (obj.scope != interfaces::ObjectScope::session || !obj.persistent) continue;
    const auto keep = layout.keep[obj.id];
    if (keep != plan::Keep::resident && keep != plan::Keep::host_read) continue;
    const uint64_t bytes = index.committed_bytes(size_t(obj.id), gran);
    const uint64_t mapped = ((bytes + gran - 1) / gran) * gran;
    if (keep == plan::Keep::resident) {
      incoming->pages.device_bytes += mapped;
    } else {
      incoming->pages.ram_bytes += mapped;
      if (!plan::host_copy_pageable(layout, size_t(obj.id))) incoming->pages.pinned_bytes += mapped;
    }
  }
  return {};
}

bool Engine::fits_shared_kv(int end, const Session* reuse, const std::vector<KvForecast>& running,
                            KvForecast* incoming, const plan::SessionPlan* requested,
                            const SessionChange& change) {
  return check_shared_kv_fit(end, reuse, running, incoming, requested, change).fits();
}

int Engine::priced_bound_pass_rows(const plan::UnifiedPlan& decode, const interfaces::BoundModelTree* bound_model,
                                   int64_t post_ctx) {
  if (!api_->seq_size || !decode.ok || !steady_decode_budgets_ || !model_) return 0;
  std::lock_guard<std::recursive_mutex> lock(resource_plan_mu());
  flyx_seq_layout none = full_session_.layout;
  none.bound_pass_rows = 0;
  flyx_seq_size none_size{};
  if (api_->seq_size(bm_, &none, &none_size) != 0) return 0;
  // Every session keeps the room, and it never takes what the full-context sessions the load holds without it need
  // (BoundPassSessionPromise): priced for those sessions or the ones the decode layouts are solved for, the more.
  plan::BoundPassSessionPromise promise;
  promise.decode_budget = steady_decode_budgets_->device_bytes;
  promise.held_bytes = decode.held_peak_bytes;
  promise.holds_every_weight = plan::holds_every_weight(decode);
  promise.session_bytes = none_size.device;
  promise.bill_bytes = plan::session_device_bill(none_size, true);
  promise.committed_sessions = std::max(1, sessions_.committed());
  promise.decode_sessions = sessions_.limit() == 0 ? 2 : std::max(1, sessions_.limit());
  promise.ceiling = sessions_.limit() > 0 ? sessions_.limit() : kDefaultSessions;
  const int full_sessions = promise.full_sessions();
  const uint64_t sessions = uint64_t(std::max(full_sessions, promise.decode_sessions));
  // No pass is wider than an explicit prefill_chunk, one on the bound layout neither.
  const int widest = std::min(opt_.prefill_chunk > 0 ? prefill_chunk_ : INT_MAX,
                              prefill_pass_rows_cap(std::min(backend_max_prefill_rows(), std::max(opt_.max_ctx, 1)),
                                                    load_kv_geometry_.get().get()));
  const exec::LoopContext loop = make_unified_loop_context();
  const auto vmm = resource_vmm_cost_;
  std::vector<plan::BoundPassWidthQuote> quotes;
  // Before any publish has run, what one costs past its copies (exec::PublishOverhead) is timed here: solving a
  // prompt's own layout, with the decode layout it returns to, is what the two publishes solve.  Each width's is the
  // median of three solves from nothing, so that the same load keeps the same width.  On a planner of its own, its
  // manifests built first by a narrower pass, so that the engine's caches keep only what its rounds solve; the
  // prompt's own layout solved as without the room (the whole budget, no bound layout borrowed).  A publish timed
  // so leaves out its mapping: what the prompt's own layout maps past the decode layout is priced beside it
  // (plan::own_layout_vmm_ms); one observed has it in.  Its move back to the decode layout is the planner's price of
  // that layout (plan::OwnLayoutExtras).
  std::optional<plan::UnifiedPlanner> own_planner;
  if (publish_overhead_.observed_swaps == 0) own_planner.emplace();
  const uint64_t decode_need = plan::walk_device_need(decode.walk_result);
  // What a decoded token costs on a layout.  Where no round plan drafts, the round the solve prices.  A drafter's
  // rounds run at the width the speculation chooser picks and give more than a token each, where the solve prices one
  // round at the expected width (WorkBatch::round_width's verify rows and draft steps): the layout's round plans
  // priced as the chooser starts from them (price_layout_rounds: each plan's verify rows and draft steps, the
  // drafters' reads where the layout keeps them), at the tokens the sessions' acceptance expects of each
  // (SpecController::layout_tokens, a tree rated as none), the round giving the most tokens a millisecond
  // (plan::decoded_token_price).  On its residents, without the expert cache: a cache layer without heat is priced
  // blind to how many experts it holds (cache_serves), and what the room costs is the residents it takes.
  std::vector<double> round_tokens;
  if (std::any_of(plans_.drafters.begin(), plans_.drafters.end(), [](int d) { return d >= 0; }))
    for (size_t i = 0; i < plans_.widths.size(); ++i)
      round_tokens.push_back(plans_.drafter_trees[i] ? 0.0
                                                     : SpecController::layout_tokens(prices_.tokens, plans_.drafters[i],
                                                                                     plans_.widths[i]));
  const auto token_price = [&](const plan::UnifiedPlan& layout, int context) {
    plan::DecodedTokenPrice p;
    if (!round_tokens.empty() && layout.manifest)
      p = plan::decoded_token_price(
          price_layout_rounds(layout, *layout.manifest, context, /*cache_layers=*/{}).ms, round_tokens);
    if (p.round < 0) p.ms = layout.exec_ms;
    return p;
  };
  constexpr int kStart = 64;  // the context a layout solved at the start of a session is priced at
  const plan::DecodedTokenPrice base = token_price(decode, kStart);
  std::vector<double> publish_ms;
  std::vector<plan::OwnLayoutExtras> own_extras;
  std::vector<plan::PlanRequest> kept_rounds;
  // Widths from two rounds' rows, doubling.
  for (int rows = 2 * FLYX_MAX_ROWS; rows <= widest; rows *= 2) {
    flyx_seq_layout kept = none;
    kept.bound_pass_rows = rows;
    flyx_seq_size size{};
    if (api_->seq_size(bm_, &kept, &size) != 0) break;
    const uint64_t each = plan::session_device_bill(size, true) - std::min(plan::session_device_bill(size, true),
                                                                            plan::session_device_bill(none_size, true));
    if (each == 0) break;  // the backend keeps no room for such passes (no paged runtime, or no such passes at all)
    plan::BoundPassWidthQuote q;
    q.rows = rows;
    q.device_bytes = each * sessions;
    plan::PrefillBudgets budgets = *steady_decode_budgets_;
    const std::optional<uint64_t> room_budget = promise.budget_with_room(each);
    if (!room_budget) break;
    budgets.device_bytes = *room_budget;
    // The rounds' pageable expert stage covers such a pass's routed groups (WorkBatch::bound_pass_rows).
    plan::WorkBatch round = make_unified_work_batch(1, 0, true);
    round.bound_pass_rows = rows;
    plan::PlanRequest req = exec::make_plan_request(loop, bound_model, round);
    req.state = exec::snapshot_runtime_state(loop, round);
    req.state.budgets = budgets;
    req.state.decode_budgets = budgets;
    const plan::UnifiedPlan kept_layout = unified_planner_.solve_decode_layout(req, post_ctx, /*use_cache=*/false);
    if (!kept_layout.ok) break;
    q.token_ms = token_price(kept_layout, kStart).ms;
    plan::PlanRequest pass = req;
    pass.work = make_unified_work_batch(rows, 0, false);
    pass.work.bound_pass_rows = rows;
    plan::OwnLayoutExtras extras;
    if (own_planner) {
      plan::PlanRequest own = pass;
      own.work.bound_pass_rows = 0;
      own.state.active_phase = 0;
      own.state.budgets = *steady_decode_budgets_;
      own.state.decode_budgets = own.state.budgets;
      if (quotes.empty()) {
        plan::PlanRequest first = own;
        first.work = make_unified_work_batch(FLYX_MAX_ROWS, 0, false);
        (void)own_planner->plan(first);
      }
      // Solved from nothing each time (the solved layouts dropped, the manifests kept), as a prompt's two publishes
      // solve the two layouts, three times: their median (plan::publish_from_solves_ms).
      std::vector<double> solves_ms;
      plan::UnifiedPlan own_layout;
      for (int i = 0; i < 3; ++i) {
        own_planner->clear_cache();
        const double t0 = os::now_ms();
        own_layout = own_planner->plan(own);
        if (!own_layout.ok) break;
        solves_ms.push_back(os::now_ms() - t0);
      }
      if (own_layout.ok) {
        pass.publish_overhead_ms = plan::publish_from_solves_ms(std::move(solves_ms));
        if (vmm && vmm->granule_bytes > 0)
          extras.maps_ms = plan::own_layout_vmm_ms(plan::walk_device_need(own_layout.walk_result), decode_need,
                                                   vmm->granule_bytes,
                                                   vmm->map_ms_per_granule + vmm->access_ms_per_granule +
                                                       vmm->unmap_ms_per_granule);
        extras.move_back_ms = own_layout.move_to_decode_ms;
      }
    }
    publish_ms.push_back(pass.publish_overhead_ms);
    own_extras.push_back(extras);
    kept_rounds.push_back(std::move(req));
    if (const auto saved = plan::bound_pass_saving_ms(kept_layout, pass, rows)) q.saved_ms = *saved + extras.ms();
    quotes.push_back(q);
  }
  const int tokens = plan::DecodeLayoutAmortization{}.bound_pass_tokens;
  // The end of the served context, with a width's room and without any: a decoded token on the decode layout there, and
  // the passes of a prompt that fills it.  That prompt is solved as the loop solves one, on a planner of its own (the
  // engine's caches keep only what its rounds solve), the room of the sessions its budgets bill taken off them.  Its
  // last kFullRows rows are solved, where the K/V is largest, and each solve is bounded: a longer prompt has a manifest
  // and a walk more for every pass, and where the host's RAM holds it at no width, the search goes on to ever narrower
  // passes.  A prompt unsolved within the bound counts as one that fits at no width.
  // The K/V a session maps outside the manifest as it grows (the MTP layer's) comes off them too: at the start of a
  // session it is empty, and no session is open here to report it.
  const int full_ctx = std::max(opt_.max_ctx, 1);
  constexpr int kFullRows = 262144;
  constexpr size_t kFullWalks = 1024, kFullStayPasses = 256;
  const int full_rows = std::min(full_ctx, kFullRows);
  const auto less = [](plan::PrefillBudgets b, uint64_t bytes) {
    if (b.device_bytes > 0) b.device_bytes = b.device_bytes > bytes ? b.device_bytes - bytes : 1;  // 0: unbounded
    return b;
  };
  const uint64_t full_demand = none_size.demand_device;
  const auto full_token_ms = [&](plan::PlanRequest round) {
    round.state.budgets = less(round.state.budgets, full_demand);
    round.state.decode_budgets = round.state.budgets;
    const plan::UnifiedPlan layout = unified_planner_.solve_decode_layout(round, full_ctx, /*use_cache=*/false);
    return layout.ok ? token_price(layout, full_ctx).ms : std::numeric_limits<double>::infinity();
  };
  plan::UnifiedPlanner full_planner;
  const auto full_prompt = [&](int rows, uint64_t room, const plan::PrefillBudgets& decode_budgets) {
    plan::WorkBatch work = make_unified_work_batch(full_rows, full_ctx - full_rows, false);
    work.bound_pass_rows = rows;
    plan::PlanRequest req = exec::make_plan_request(loop, bound_model, work);
    req.state = exec::snapshot_runtime_state(loop, work);
    req.state.active_phase = 0;
    req.prefill_policy.max_walks = kFullWalks;
    req.prefill_policy.max_stay_passes = kFullStayPasses;
    // No sub-batch is wider than an explicit prefill_chunk.
    if (opt_.prefill_chunk > 0) req.state.max_prefill_rows = std::min(req.state.max_prefill_rows, prefill_chunk_);
    const uint64_t taken = room + full_demand;
    req.state.budgets = less(req.state.budgets, taken);
    req.state.decode_budgets = less(decode_budgets, full_demand);
    req.budget_for_shape = [live = req.budget_for_shape, less,
                            taken](const plan::HandPlanShape& shape) -> std::optional<plan::PrefillBudgets> {
      const auto b = live(shape);
      return b ? std::optional(less(*b, taken)) : std::nullopt;
    };
    const plan::UnifiedPlan prompt = full_planner.plan(req);
    std::optional<plan::HandPlanShape> shape;
    if (prompt.ok) shape = prompt.shape;
    if (shape && opt_.prefill_chunk > 0)
      shape->pass_rows = std::min(shape->pass_rows > 0 ? shape->pass_rows : full_rows, prefill_chunk_);
    return shape;
  };
  std::optional<double> bare_token_ms;
  const auto full_token_extra_ms = [&](size_t i) {
    if (!bare_token_ms) {
      plan::PlanRequest bare = kept_rounds[i];
      bare.work.bound_pass_rows = 0;
      bare.state.budgets = *steady_decode_budgets_;
      bare_token_ms = full_token_ms(bare);
    }
    return std::isfinite(*bare_token_ms) ? full_token_ms(kept_rounds[i]) - *bare_token_ms : 0.0;
  };
  std::optional<plan::HandPlanShape> bare_prompt;
  const auto narrows_full_prompt = [&](size_t i) {
    if (!bare_prompt) bare_prompt = full_prompt(0, 0, *steady_decode_budgets_);
    if (!bare_prompt) return false;
    const uint64_t each = quotes[i].device_bytes / sessions;
    const auto prompt = full_prompt(quotes[i].rows, each * uint64_t(promise.committed_sessions),
                                    kept_rounds[i].state.budgets);
    return !prompt || plan::narrower_prompt_passes(*prompt, *bare_prompt, full_rows);
  };
  const int rows = plan::settle_bound_pass_rows(quotes, base.ms, tokens, full_token_extra_ms, narrows_full_prompt);
  if (opt_.verbose) {
    std::string table;
    for (size_t i = 0; i < quotes.size(); ++i) {
      const auto& q = quotes[i];
      const plan::OwnLayoutExtras extras = i < own_extras.size() ? own_extras[i] : plan::OwnLayoutExtras{};
      char one[280];
      std::snprintf(one, sizeof one,
                    "%s%d rows: %.1f MiB, a token %.3f ms, saves %s (a publish %.1f ms, maps %.1f ms, the move back "
                    "%.1f ms)%s",
                    table.empty() ? "" : "; ", q.rows, double(q.device_bytes) / 1048576.0, q.token_ms,
                    q.saved_ms ? (std::to_string(int(*q.saved_ms + 0.5)) + " ms").c_str() : "(not on the layout)",
                    i < publish_ms.size() ? publish_ms[i] : 0.0, extras.maps_ms, extras.move_back_ms,
                    q.narrows_prompt ? ", narrows a full context's prompt" : "");
      table += one;
    }
    char by[96] = "the solve's round";
    if (base.round >= 0)
      std::snprintf(by, sizeof by, "round %s: %.2f tokens", round_name(size_t(base.round)).c_str(),
                    round_tokens[size_t(base.round)]);
    log::info("flyx: prompt passes on the bound decode layout: room for %d rows in each of %llu sessions (%d at full "
              "context without it; a token %.3f ms without it (%s), weighed over %d tokens): %s",
              rows, static_cast<unsigned long long>(sessions), full_sessions, base.ms, by, tokens,
              table.empty() ? "no width priced" : table.c_str());
  }
  return rows;
}

bool Engine::keep_bound_pass_rows(int rows, std::string* err) {
  if (rows > 0) {
    // None where the backend's sessions keep no room for such passes: a session's bill the same with it (seq_size).
    std::lock_guard lock(session_mu_);
    const auto bill = [&](int room) {
      flyx_seq_layout layout = full_session_.layout;
      layout.bound_pass_rows = room;
      flyx_seq_size size{};
      return api_->seq_size(bm_, &layout, &size) == 0 ? plan::session_device_bill(size, true) : 0;
    };
    if (bill(rows) <= bill(0)) rows = 0;
  }
  if (rows > prefill_chunk_ && !plans_.bound &&
      plan::lower_bound_prefill(api_, bm_, *model_, rows, &plans_.bound) != 0) {
    const char* detail = api_->last_error ? api_->last_error() : nullptr;
    plans_.bound = nullptr;
    return *err = std::string("bound prefill plan: ") + (detail && *detail ? detail : "refused"), false;
  }
  std::lock_guard lock(session_mu_);
  if (full_session_.layout.bound_pass_rows != rows) {
    const int was = std::exchange(bound_pass_rows_, rows);
    if (!take_context(opt_.max_ctx, err)) return bound_pass_rows_ = was, false;
  }
  return true;
}

plan::SessionPlan Engine::plan_for_capacity(int capacity) const {
  std::lock_guard lock(session_mu_);
  // ABI 56 permits draft windows and their rollback policy to depend on the sequence capacity.
  if (model_->drafters() > 0) return full_session_;
  const auto shorter = plan::plan_for_capacity(api_, bm_, full_session_, capacity,
                                              ledger_.budget() ? budget_.sessions_room : UINT64_MAX, host_room(),
                                              host_pageable_budget_);
  if (qsa_rounds(full_session_.layout) != qsa_rounds(shorter.layout)) return full_session_;
  return shorter;
}

bool Engine::session_plan(const flyx_seq_layout& layout, plan::SessionPlan* out, std::string* err) const {
  std::lock_guard lock(session_mu_);
  const flyx_seq_layout& loaded = full_session_.layout;
  if (layout.method != loaded.method || layout.method_arg != loaded.method_arg ||
      layout.strata_from != loaded.strata_from)
    return *err = "another K/V method, copy or AUTO switch than the loaded sessions'", false;
  *out = {};
  out->layout = layout;
  out->sizing_epoch = session_bill_epoch_;
  if (api_->seq_size(bm_, &layout, &out->size) != 0) {
    const char* detail = api_->last_error();
    return *err = std::string("seq_size: ") + (detail && *detail ? detail : "refused"), false;
  }
  return true;
}

bool Engine::reserve_session(const plan::SessionPlan& plan, Lease* gpu, Lease* host, Lease* pageable, std::string* err) {
  static std::atomic<uint64_t> next_id{1};
  const auto owner = std::to_string(next_id++);
  std::lock_guard lock(session_mu_);
  if (plan.size.host_mapped > plan.size.host) {
    *err = "backend session bill has host_mapped exceeding host";
    return false;
  }
  const uint64_t unmapped = plan.size.host - plan.size.host_mapped;
  const uint64_t pg_used = host_unmapped_in_use();
  const uint64_t pg_avail = host_pageable_budget_ > pg_used ? host_pageable_budget_ - pg_used : 0;
  // A zero host budget means no host bytes (the device ledger also supports an unknown budget).
  if (plan.size.host > host_ledger_.available() || unmapped > pg_avail) {
    *err = "not enough host memory for another session's K/V and checkpoints (--kv-ram)";
    return false;
  }
  const uint64_t session_dev_bill = plan::session_device_bill(plan.size, unified_manifest_ready_);
  // The device lease and its in-flight count appear together to session_counts(): a refusal below drops the lease
  // before the lock is given back.
  const auto counts = sessions_.lock_counts();
  Lease device = ledger_.reserve("session", owner, session_dev_bill, err);
  if (!device) {
    *err = "not enough GPU memory for another session: " + *err;
    return false;
  }
  Lease total_host = host_ledger_.reserve("session", owner, plan.size.host, err);
  if (!total_host) return false;
  *pageable = pageable_ledger_.reserve("session", owner, unmapped, err);
  if (!*pageable) return false;
  *host = std::move(total_host);
  *gpu = std::move(device);
  host_mapped_.fetch_add(plan.size.host_mapped);
  sessions_.build_began();  // the caller's build ends it (Session)
  note_graph_sessions();
  bump_decode_state_epoch();
  return true;
}

void Engine::note_decode_bound(uint32_t round_graphs, uint64_t lent_graph_bytes) {
  bound_round_graphs_.store(round_graphs);
  bound_lent_graph_bytes_.store(lent_graph_bytes);
  note_graph_sessions();
}

void Engine::note_graph_sessions() {
  // Read after the write it follows (a publish's bits, an admission's lease): of a publish and an admission side by
  // side, one reads the other's.
  const uint32_t round_graphs = bound_round_graphs_.load();
  if (round_graphs == 0) return;
  const int leased = int(ledger_.reservations("session"));
  const auto raise = [leased](std::atomic<int>& most_of) {
    int most = most_of.load();
    while (leased > most && !most_of.compare_exchange_weak(most, leased)) {
    }
    return leased > most;
  };
  const bool own = (round_graphs & FLYX_ROUND_GRAPHS_OWN) && raise(graph_own_sessions_most_);
  const bool batch = (round_graphs & FLYX_ROUND_GRAPHS_BATCH) && raise(graph_batch_sessions_most_);
  if (own || batch) bump_decode_state_epoch();
}

plan::RuntimeStateSnapshot::GraphRoom Engine::graph_room_state(size_t sessions) const {
  const exec::CommittedSessionBills bills = committed_session_bills();
  const uint64_t graph_device = bills.known ? bills.graph_device : full_session_.size.graph_device;
  const uint64_t graph_batch_device = bills.known ? bills.graph_batch_device : full_session_.size.graph_batch_device;
  const uint64_t n = std::max<uint64_t>(sessions, uint64_t(std::max(1, sessions_.committed())));
  plan::RuntimeStateSnapshot::GraphRoom room;
  room.own = n * graph_device;
  room.batch = n * graph_batch_device;
  room.own_taken = uint64_t(std::max(0, graph_own_sessions_most_.load())) * graph_device;
  room.batch_taken = uint64_t(std::max(0, graph_batch_sessions_most_.load())) * graph_batch_device;
  return room;
}

void Engine::note_paged_owner(bool live) {
  sessions_.note_owner(live);
  bump_decode_state_epoch();
}

bool Engine::probe_session_bills(const flyx_seq_layout& layout, exec::CommittedSessionBills* out,
                                 std::string* err, bool at_capacity) const {
  *out = {};
  if (!api_ || !bm_ || !api_->seq_size) return *err = "no backend model to size sessions", false;
  flyx_seq_layout shared = layout;
  shared.paged_kv = FLYX_PAGED_KV_SESSION;
  flyx_seq_size fixed{};
  if (api_->seq_size(bm_, &shared, &fixed) != 0) {
    const char* detail = api_->last_error ? api_->last_error() : nullptr;
    return *err = std::string("seq_size: ") + (detail && *detail ? detail : "refused"), false;
  }
  // Only the fixed arena is committed per session. The walk prices one active prefix at capacity.
  // Linear demand buffers outside the manifest also need to fit once, never once per idle session.
  auto active = fixed;
  if (at_capacity && fixed.demand_device)
    active.unpaged_device += fixed.demand_device;
  *out = exec::committed_session_bills(active, fixed);
  return true;
}

void Engine::invalidate_session_bills() const {
  sessions_.forget_bills();
  bump_decode_state_epoch();
}

exec::CommittedSessionBills Engine::committed_session_bills() const {
  std::unique_lock<std::recursive_mutex> admission(session_mu_, std::try_to_lock);
  if (!admission.owns_lock()) {
    // Busy: the last sizing's bills (a width change that bumped the epoch is priced at the next call that gets in).
    return sessions_.bills().value_or(exec::CommittedSessionBills{});
  }
  if (full_session_.layout.max_ctx <= 0) return {};  // no loaded layout: nothing committed to size
  const uint64_t epoch = session_bill_epoch_;
  if (const auto stored = sessions_.bills(epoch)) return *stored;
  exec::CommittedSessionBills bills;
  std::string why;
  if (!probe_session_bills(full_session_.layout, &bills, &why)) {
    if (opt_.verbose) log::warn("flyx: the committed sessions' bills: %s", why.c_str());
    return {};
  }
  sessions_.store_bills(bills, epoch);
  return bills;
}

int Engine::sessions_that_fit() const {
  std::lock_guard lock(session_mu_);
  uint64_t n = ledger_.budget() && budget_.session_bytes ? ledger_.available() / budget_.session_bytes : 1 << 20;
  if (budget_.session_host_bytes)
    n = std::min(n, host_ledger_.available() / budget_.session_host_bytes);
  const uint64_t unmapped = budget_.session_host_bytes > budget_.session_host_mapped
                                ? budget_.session_host_bytes - budget_.session_host_mapped
                                : 0;
  if (unmapped) {
    const uint64_t pg_used = host_unmapped_in_use();
    const uint64_t pg_avail = host_pageable_budget_ > pg_used ? host_pageable_budget_ - pg_used : 0;
    n = std::min(n, pg_avail / unmapped);
  }
  return static_cast<int>(std::min<uint64_t>(n, std::numeric_limits<int>::max()));
}

std::string Engine::memory_report() const {
  std::lock_guard lock(session_mu_);
  std::string r;
  if (unified_manifest_load_ && budget_.paged_device > 0) {
    r = "paged GPU " + gb(budget_.paged_device) + " | sessions room " + gb(ledger_.available()) + " of " +
        gb(ledger_.budget());
  } else {
    r = ledger_.report();
  }
  r += " | one session (" + std::to_string(opt_.max_ctx) + " tokens) " + gb(budget_.session_bytes);
  if (budget_.layout.device_positions < opt_.max_ctx)
    r += " on the GPU (K/V of " + std::to_string(budget_.layout.device_positions) + " tokens) and " +
         gb(budget_.session_host_bytes) + " in host memory";
  return r;
}

int Engine::asked_ctx() const {
  const int trained = model_->trained_ctx();
  const int ceiling = trained > 0 ? std::min(trained, interfaces::kMaxContext) : interfaces::kMaxContext;
  return opt_.ctx_max || (!opt_.ctx_given && opt_.max_ctx == 0) ? ceiling : opt_.max_ctx;
}

flyx_seq_size Engine::loaded_session_size(flyx_seq_size size, int ctx) const {
  if (kv_config_.gpu < 0 || (api_->kv_pool_usage && (size.paged || size.demand_device)))
    size.device = plan::session_device_bill(size, true);
  if (size.device_positions == INT32_MAX) size.device_positions = ctx;
  return size;
}

// Only the session changes with the context: the open model, its drafters and any weight already placed stay.
bool Engine::take_context(int ctx, std::string* err) {
  const flyx_seq_layout layout = context_layout(ctx);
  flyx_seq_size size{};
  if (!api_->seq_size || api_->seq_size(bm_, &layout, &size) != 0)
    return *err = "cannot size a session of " + std::to_string(ctx) + " tokens: " + backend_message("seq_size failed"),
           false;
  if (!refresh_load_kv_geometry(layout, err)) return false;
  opt_.max_ctx = ctx;
  size = loaded_session_size(size, ctx);
  full_session_ = {layout, size, ++session_bill_epoch_};
  budget_.layout = layout;
  budget_.session_bytes = size.device;
  budget_.session_host_bytes = size.host;
  budget_.session_host_mapped = size.host_mapped;
  qsa_auto_rounded_sink_ = qsa_auto_rounding_sink();
  invalidate_session_bills();
  return true;
}

bool Engine::settle_context(const char* when, plan::ContextFit (Engine::*check)(), std::string* err) {
  const int wanted = opt_.max_ctx;
  plan::ContextFit bound = (this->*check)();
  if (bound.fits()) return true;
  if (bound.state == plan::ContextFit::State::short_of_memory && !opt_.ctx_max)
    return *err = "--ctx " + std::to_string(wanted) + " does not fit" + when + ". " + bound.why, false;
  // Each try sizes a session and solves a layout, about 10 ms on a large MoE: a context within 1/4096 of the longest
  // is taken for it.
  int lo = 0, hi = wanted;
  while (bound.state == plan::ContextFit::State::short_of_memory && hi - lo > std::max(1, lo / 4096)) {
    const int mid = lo + (hi - lo) / 2;
    if (!take_context(mid, err)) return false;
    plan::ContextFit fit = (this->*check)();
    if (fit.fits()) {
      lo = mid;
    } else {
      hi = mid;
      bound = std::move(fit);
    }
  }
  if (bound.state == plan::ContextFit::State::unknown) return *err = bound.why, false;
  if (!lo) return *err = std::string("no context fits the selected model") + when + ". " + bound.why, false;
  if (opt_.max_ctx != lo && !take_context(lo, err)) return false;
  budget_.ctx_limit = bound.limit;
  unified_planner_.clear_cache();
  log::info("flyx: --ctx max selected %d tokens%s (upper bound %d): %s", lo, when, wanted, bound.why.c_str());
  return true;
}

// Before a weight is read: the whole session and the steady decode layout at the end of the context, on the budgets
// the open model leaves.
plan::ContextFit Engine::context_fits_before_weights() {
  using plan::ContextFit;
  using plan::CtxLimit;
  std::string why;
  flyx_memory_info memory{};
  if (api_->memory && api_->memory(bm_, &memory) != 0)
    return ContextFit::unsized(backend_message("memory() failed after unified open"));
  uint64_t pinned_used = 0, pinned_cap = 0;
  if (!host_pinned(&pinned_used, &pinned_cap)) return ContextFit::unsized("cannot query pinned host capacity");
  exec::CommittedSessionBills bills;
  if (!probe_session_bills(full_session_.layout, &bills, &why, /*at_capacity=*/true)) return ContextFit::unsized(why);
  sessions_.store_bills(bills, full_session_.sizing_epoch);
  const auto pending = exec::pending_sessions(bills, session_counts().committed, 0, false);
  if (pending.host > host_ledger_.available())
    return ContextFit::shortage(CtxLimit::kHost, "session RAM", pending.host, host_ledger_.available());
  if (pending.unmapped > host_pageable_budget_)
    return ContextFit::shortage(CtxLimit::kHost, "session process memory", pending.unmapped, host_pageable_budget_);
  if (const uint64_t room = pinned_cap - std::min(pinned_cap, pinned_used); pinned_cap && pending.pinned > room)
    return ContextFit::shortage(CtxLimit::kHost, "pinned session RAM", pending.pinned, room);
  if (memory.total == 0) return {};
  if (const uint64_t room = memory.free - std::min(memory.free, budget_.device_reserve); pending.device > room)
    return ContextFit::shortage(CtxLimit::kGpu, "session VRAM", pending.device, room);
  if (!unified_manifest_load_) return {};

  // With demand paging the initial bucket alone says nothing about whether the last token fits.
  // Quote the steady layout at the end of this context. The planner bills the owner's paged K/V
  // and movable weights, while prefill_budgets deducts the session arenas exactly once.
  const interfaces::BoundModelTree bound = full_context_binding();
  const auto loop = make_unified_loop_context();
  // The solver places the full speculative round at the supplied end position. Starting
  // it at ctx - 1 here would count the extra rows again in the manifest's context.
  plan::PlanRequest request = exec::make_plan_request(loop, &bound, make_unified_work_batch(1, 0, true));
  request.state = exec::snapshot_runtime_state(loop, request.work);
  request.state.weights_on_disk = true;
  const auto& budget = request.state.budgets;
  if (!budget.device_bytes) {
    plan::PrefillBudgets checked;
    if (!prefill_budgets({}, &checked, &why)) return ContextFit::unsized(why);
    return ContextFit::shortage(CtxLimit::kGpu,
                                "no decode VRAM remains after reserving session memory and device headroom");
  }
  const plan::UnifiedPlan end = unified_planner_.solve_decode_layout(request, opt_.max_ctx, /*use_cache=*/false);
  plan::ContextFit fit = decode_layout_fit(end, budget, /*before_weights=*/true);
  if (!fit.fits()) return fit;
  // What the setup being opened does at the end of the context, for --auto (plan::SetupSearch::take).
  const int ctx = opt_.max_ctx, on_gpu = std::min(ctx, full_session_.layout.device_positions);
  load_quote_.end_ms = end.exec_ms;
  load_quote_.end_off_gpu = plan::bytes_off_gpu(end);
  load_quote_.end_rate = quoted_rate(end, ctx);
  load_quote_.all_on_gpu = plan::holds_weights_and_kv(end) && on_gpu >= ctx;
  if (opt_.verbose) {
    const auto mib = [](uint64_t bytes) { return double(bytes) / 1048576.0; };
    log::info("flyx: load quote at %d tokens, %d of them on the GPU: %.2f ms a round, %.1f MiB of weights off the GPU, "
              "%.1f of %.1f MiB taken beside a session of %.1f",
              ctx, on_gpu, end.exec_ms, mib(plan::weight_bytes_off_gpu(end)),
              mib(plan::walk_device_need(end.walk_result)), mib(budget.device_bytes), mib(pending.device));
  }
  return fit;
}

interfaces::BoundModelTree Engine::full_context_binding() const {
  interfaces::BoundModelTree bound;
  bound.session.kv_geometry = load_kv_geometry_.get();
  bound.session.context_cap = opt_.max_ctx;
  return bound;
}

// With the weights placed: admission's own check of a request that fills the context, on the budgets the placement
// left.  Those can be under what the load was planned on (CUDA graphs, draft heads, the experts' gather scratch, other
// processes).
plan::ContextFit Engine::context_fits_after_weights() {
  KvForecast forecast;
  return check_shared_kv_fit(opt_.max_ctx, nullptr, {}, &forecast, nullptr);
}

// Whatever else leaves the GPU for them (the embedding table costs a round nothing), each split checked before the
// weights are read.
bool Engine::split_load_kv(std::string* err) {
  if (!kv_config_.split_open) return true;
  const int ctx = opt_.max_ctx;
  const auto split = [&](int positions) -> std::optional<bool> {
    kv_config_.split_at(positions);
    if (!take_context(ctx, err)) return std::nullopt;
    plan::ContextFit fit = context_fits_before_weights();
    if (fit.state == plan::ContextFit::State::unknown) return *err = std::move(fit.why), std::nullopt;
    return fit.fits();
  };
  int kept = std::min(kLeastExactKv, ctx);
  const auto least = split(kept);
  if (!least) return false;
  const double least_ms = load_quote_.end_ms;
  for (int over = ctx; *least && over - kept > kLeastExactKv / 4;) {
    const int mid = kept + (over - kept) / 2;
    const auto ok = split(mid);
    if (!ok) return false;
    (*ok && load_quote_.end_ms <= least_ms * 1.001 ? kept : over) = mid;
  }
  kv_config_.split_at(kept);
  return take_context(ctx, err);
}

}  // namespace flyx
