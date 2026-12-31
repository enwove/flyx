// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The search over ways to run the rounds: exact K/V on the device, K/V read through an index, dense weights off the
// device by their cheapest paths, and rounds without graphs.  Each is solved whole and compared by its round's price.
#include <algorithm>
#include <cmath>

#include "core/plan/decode_layout.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/request_walk.h"

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::ResourceObject;

namespace {

// The part of a cached layer's priced misses that a layout's choice of the K/V's place counts.  The price draws every
// round's experts anew from the heat; the expert cache keeps those of the last rounds, so rounds copy fewer: 0.3 of the
// price on Qwen4-35B-A3B and 0.8 to 0.9 on Mistral 5 Nano (RTX 5080, 260,000 tokens).  Half lies between the two.
constexpr double kExpertCacheMissShare = 0.5;

double kv_round_ms(const DecodeCandidate& c) {
  return c.plan.exec_ms - (1.0 - kExpertCacheMissShare) * c.cached_miss_ms;
}

// Under a session with paging off (paged_kv_off(): only a successful FLYX_PAGED_KV_OFF quote freezes it) the builder
// states no low-bit K/V object and refuses an indexed request, so no indexed layout is tried, forced or not.  A forced
// strata mode still runs there, as the session's private eager copy: the backend's layout decides that, and the quote
// (seq_size) has priced it.  A geometry that is unknown or an owner's has paging on.
bool paging_off(const DecodeProblem& p) {
  const auto& g = request_kv_geometry(p.req);
  return g && g->paged_kv_off();
}

bool forced_exact(const DecodeProblem& p) { return !p.req.work.force_kv_indexed.value_or(true); }

}  // namespace

bool DecodeLayoutSolver::must_index(const DecodeProblem& p) {
  return !paging_off(p) && p.req.work.kv_draft && p.req.work.force_kv_indexed.value_or(false);
}

// Below the indexer's min_read_ctx (auto's switch) the copy is not read.
bool DecodeLayoutSolver::may_index(const DecodeProblem& p) {
  return !paging_off(p) && p.req.work.kv_draft && !forced_exact(p) && p.context >= int64_t(p.indexer.min_read_ctx);
}

const DecodeFacts& DecodeLayoutSolver::facts(bool kv_indexed) {
  auto& slot = facts_[size_t(kv_indexed)];
  if (!slot)
    slot = std::make_unique<const DecodeFacts>(
        p_, manifest_(decode_request(p_.req, p_.rows, p_.capacity, p_.bucket_end, kv_indexed), kv_indexed), kv_indexed);
  return *slot;
}

DecodeCandidate DecodeLayoutSolver::solve_in(const PrefillBudgets& budgets, const DecodeVariant& v) {
  return solve_decode_candidate(DecodeTask{p_, facts(v.kv_indexed), v, budgets}, index_);
}

// A candidate whose pageable expert stage takes its pool past the device budget is solved again with the stage taken
// off the budget its residency packs against, so the experts that make room are the ones the residency values least.
// Holding fewer experts can leave more of them pageable and so widen the stage: the reserve only grows (the most any
// solve asked), each solve packs less, and a candidate whose pool fits but not with its stage after the last is refused
// rather than admitted past the budget.  A pool past the budget on its own is no matter of the stage's and stays the
// solve's answer.  `lent`: device bytes past the budget the residency may take.
DecodeCandidate DecodeLayoutSolver::solve_beside_stage(uint64_t lent, const DecodeVariant& v) {
  constexpr int kStageSolves = 4;
  PrefillBudgets given = p_.budgets;
  if (given.device_bytes) given.device_bytes += lent;
  const uint64_t budget = given.device_bytes;
  const auto stage_of = [](const DecodeCandidate& c) { return c.plan.walk_result.pageable_stage_bytes; };
  const auto pool_of = [&](const DecodeCandidate& c) { return walk_device_need(c.plan.walk_result) - stage_of(c); };
  const auto over = [&](const DecodeCandidate& c) {
    return c.plan.ok && stage_of(c) > 0 && walk_device_need(c.plan.walk_result) > budget;
  };
  DecodeCandidate c = solve_in(given, v);
  if (p_.unlimited_device) return c;
  uint64_t reserve = 0;
  for (int i = 1; i < kStageSolves && over(c); ++i) {
    reserve = std::max(reserve, stage_of(c));
    if (reserve >= budget) break;
    PrefillBudgets less = given;
    less.device_bytes = budget - reserve;
    DecodeCandidate again = solve_in(less, v);
    if (!again.plan.ok) break;  // keep the last solve that placed the layout
    c = std::move(again);
  }
  if (over(c) && pool_of(c) <= budget) {
    c.plan.ok = false;
    c.plan.error = "UnifiedPlanner::solve_decode_layout: the decode layout's pool (" + std::to_string(pool_of(c)) +
                   " B) and the stage its rounds copy pageable expert groups through (" + std::to_string(stage_of(c)) +
                   " B, rounds of " + std::to_string(c.plan.pageable_stage_rounds.round_rows) +
                   " rows) pass the device budget (" + std::to_string(budget) + " B)";
  }
  return c;
}

bool DecodeLayoutSolver::host_fits(const UnifiedPlan& plan) const {
  if (!plan.ok || !p_.budgets.pinned_cap().holds(plan.walk_result.host_peak_bytes)) return false;
  const uint64_t ram = plan.walk_result.host_peak_bytes + plan.walk_result.private_pageable_bytes;
  return p_.budgets.ram_bytes == 0 || ram <= p_.budgets.ram_bytes;
}

// The sessions' room for round graphs is the decode budget's only while the layout's rounds capture graphs: a layout
// whose rounds capture none of a kind is solved again with that room past the budget (what graphs took of it aside) and
// kept where its rounds still capture none of what it was lent.  A layout with the dense ring or MLPs on the CPU, whose
// rounds do capture their own graphs, is also weighed against lending that room to weights and running without.
DecodeCandidate DecodeLayoutSolver::solve_with_graph_room(const DecodeVariant& v) {
  DecodeCandidate c = solve_beside_stage(0, v);
  if (p_.unlimited_device || !c.plan.ok) return c;
  const RuntimeStateSnapshot::GraphRoom& room = p_.req.state.graph_room;
  // What the layout's weights took of the room, which the allocator, the backend and the engine's session room count.
  const auto taken = [&](const UnifiedPlan& plan, uint64_t lent) {
    const uint64_t need = walk_device_need(plan.walk_result);
    return need > p_.budgets.device_bytes ? std::min(lent, need - p_.budgets.device_bytes) : 0;
  };
  const uint32_t graphs = round_graph_bits(c.plan);
  const uint64_t lent = room.lent(graphs);
  if (lent > 0) {
    DecodeCandidate wider = solve_beside_stage(lent, v);
    if (wider.plan.ok && (round_graph_bits(wider.plan) & ~graphs) == 0) {
      wider.plan.lent_graph_bytes = taken(wider.plan, lent);
      c = std::move(wider);
    }
  }
  const uint64_t all = room.lent(0);
  if (v.dense_offload && (c.any_streamed || c.any_dense_cpu) && round_graph_bits(c.plan) == FLYX_ROUND_GRAPHS_OWN &&
      !holds_every_weight(c.plan) && all > lent) {
    DecodeVariant without = v;
    without.disable_own_graphs = true;
    DecodeCandidate ungraphed = solve_beside_stage(all, without);
    if (ungraphed.plan.ok && host_fits(ungraphed.plan) && round_graph_bits(ungraphed.plan) == 0) {
      ungraphed.plan.lent_graph_bytes = taken(ungraphed.plan, all);
      if (ungraphed.plan.lent_graph_bytes > c.plan.lent_graph_bytes && ungraphed.plan.exec_ms < c.plan.exec_ms)
        return ungraphed;
    }
  }
  return c;
}

// The paths of dense weights off the device are a second solve of the same candidate, kept only where it wins: the
// layout that reads every one of them in place from pinned memory stands unless the second fits where it does not or
// prices a lower round.  Nothing dense off the device, or a backend with neither streamed rounds nor a CPU path for a
// dense layer: no second solve.
DecodeCandidate DecodeLayoutSolver::solve_mode(bool kv_indexed, bool native_kv_host) {
  const PlanRequest& req = p_.req;
  DecodeVariant v;
  v.kv_indexed = kv_indexed;
  v.native_kv_host = native_kv_host;
  DecodeCandidate in_place = solve_with_graph_room(v);
  if (p_.unlimited_device || !req.speeds || (!req.state.decode_streamed_weights && req.dense_cpu_fits.empty()))
    return in_place;
  const auto any_dense_off = [](const UnifiedPlan& plan) {
    return std::any_of(plan.manifest->objects.begin(), plan.manifest->objects.end(), [&](const ResourceObject& o) {
      return o.kind == ObjectKind::dense_weights && o.bytes > 0 && plan.walk_plan.keep[size_t(o.id)] == Keep::host_read;
    });
  };
  if (in_place.plan.ok && !req.state.decode_stream_all && !any_dense_off(in_place.plan)) return in_place;
  v.dense_offload = true;
  DecodeCandidate by_path = solve_with_graph_room(v);
  if (!by_path.plan.ok || !host_fits(by_path.plan)) return in_place;
  const bool forced = (req.state.decode_stream_all && req.state.decode_streamed_weights) ||
                      (req.work.force_host_compute && by_path.any_dense_cpu);
  if (forced || !host_fits(in_place.plan) || by_path.plan.exec_ms < in_place.plan.exec_ms) return by_path;
  return in_place;
}

// Whether `alt`'s rounds are the faster.  Between decode rounds a change of mode moves the live K/V, so there the mode
// changes only where what it saves over kv_switch_rounds passes that (never at the load or after a prompt, where a
// fresh layout is published anyway).
bool DecodeLayoutSolver::prefers(const DecodeCandidate& base, const DecodeCandidate& alt, bool was_alt,
                                 uint64_t live_kv_bytes) const {
  const PlanRequest& req = p_.req;
  const double base_ms = kv_round_ms(base), alt_ms = kv_round_ms(alt);
  if (!req.speeds || !req.speeds->valid() || !(base_ms > 0.0) || !(alt_ms > 0.0)) return false;
  const bool faster = alt_ms < base_ms;
  if (!req.work.is_decode_round || req.state.active_phase != 1 || faster == was_alt) return faster;
  const auto& vmm = req.speeds->vmm;
  TransitionBytes moved{};
  moved.h2d_pinned_bytes = live_kv_bytes;
  moved.d2h_bytes = live_kv_bytes;
  moved.vmm_granules = ceil_granules(live_kv_bytes, vmm && vmm->granule_bytes > 0 ? vmm->granule_bytes : 2ull << 20);
  const double saved_ms = std::fabs(base_ms - alt_ms) * double(req.amortization.kv_switch_rounds);
  return saved_ms <= req.speeds->price_transition_ms(moved) ? was_alt : faster;
}

DecodeLayoutSolver::Answer DecodeLayoutSolver::solve() {
  if (must_index(p_)) {
    DecodeCandidate indexed = solve_mode(/*kv_indexed=*/true, /*native_kv_host=*/false);
    if (indexed.plan.ok) return {std::move(indexed), false};
    return {solve_mode(/*kv_indexed=*/false, /*native_kv_host=*/false), false};
  }
  const RuntimeStateSnapshot& state = p_.req.state;
  const bool indexable = may_index(p_);
  DecodeCandidate exact = solve_mode(/*kv_indexed=*/false, /*native_kv_host=*/false);
  const DecodeFacts& f = facts(false);
  const bool kv_fits = exact.plan.ok && !exact.kv_demoted;
  // Reading K/V through an index is worth a solve where the exact K/V does not fit, where the rounds do so already, or
  // where the device room it frees and the K/V reads it saves are worth more than the index's scans.
  const uint64_t freed = f.indexed_kv_bytes > f.draft_kv_bytes ? f.indexed_kv_bytes - f.draft_kv_bytes : 0;
  const double freed_worth_ms = freed > 0 ? exact.indexed_kv_worth_ms : 0.0;
  const double hbm = p_.rates.gpu_hbm_bytes_per_ms;
  // Below min_quality_ctx (gate 5) the exact K/V stays wherever it fits.
  const bool index_pays =
      p_.context >= std::max<int64_t>(p_.indexer.min_quality_ctx, 0) &&
      freed_worth_ms + double(f.indexed_kv_read_bytes) / hbm > double(f.strata_visits.size()) * p_.index_scan_ms();
  if (indexable && (!kv_fits || state.active_kv_indexed || index_pays)) {
    DecodeCandidate indexed = solve_mode(/*kv_indexed=*/true, /*native_kv_host=*/false);
    bool take = false;
    if (!exact.plan.ok) take = indexed.plan.ok;
    else if (!indexed.plan.ok || (!exact.kv_demoted && !host_fits(indexed.plan))) take = false;
    else if (exact.kv_demoted && !indexed.draft_demoted) take = true;
    else take = prefers(exact, indexed, state.active_kv_indexed, std::min(freed, f.indexed_kv_read_bytes));
    return {take ? std::move(indexed) : std::move(exact), false};
  }

  // The model's own index reads its K/V from pinned host memory as well.
  if (paging_off(p_) || forced_exact(p_) || f.native_visits.empty()) return {std::move(exact), !indexable};
  if (kv_fits && !f.native_kv_was_on_host && !(freed_worth_ms > 0.0)) return {std::move(exact), false};
  DecodeCandidate hosted = solve_mode(/*kv_indexed=*/false, /*native_kv_host=*/true);
  const bool hosted_ok = hosted.plan.ok && host_fits(hosted.plan);
  // A round reads the hosted K/V over the link and saves at most those bytes of device memory reads, so over a link no
  // faster than device memory the hosted K/V reads more at every position, not only at this one.
  const HardwareSpeeds* sp = p_.req.speeds;
  const bool hosted_reads_more = sp && sp->valid() && sp->mapped_read_bytes_per_ms() <= hbm &&
                                 kv_round_ms(exact) > 0.0 && kv_round_ms(hosted) >= kv_round_ms(exact);
  const bool settles = !indexable && hosted.plan.ok && !hosted.plan.walk_plan.disable_own_graphs &&
                       hosted.plan.lent_graph_bytes == 0 && holds_every_weight(hosted.plan) &&
                       (!hosted_ok || hosted_reads_more);
  const bool take = hosted_ok && (!kv_fits || prefers(exact, hosted, f.native_kv_was_on_host, freed));
  return {take ? std::move(hosted) : std::move(exact), settles};
}

}  // namespace flyx::plan
