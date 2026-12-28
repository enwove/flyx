// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/residency_candidate.h"

#include <algorithm>
#include <exception>
#include <optional>
#include <span>
#include <string>
#include <utility>

#include "core/plan/host_tier_allocator.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/tier_demotion.h"
#include "core/plan/transfer_lanes.h"

namespace flyx::plan {
namespace {

using interfaces::ObjectKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

bool is_state(ObjectKind kind) { return kind == ObjectKind::kv_exact || kind == ObjectKind::recurrent_state; }

// Every per-object mask of the input is empty or holds one entry an object (ShapeSearch refuses any other).
bool flagged(const std::vector<uint8_t>& mask, size_t id) { return !mask.empty() && mask[id] != 0; }

class Candidate {
 public:
  Candidate(const WalkIndex& index, const std::vector<int>& weights, const ResidencyChoice& choice,
            const ResidencySolverInput& input, const CandidatePricer& pricer)
      : index_(index),
        m_(index.manifest()),
        uses_(index.timeline()),
        weights_(weights),
        choice_(choice),
        input_(input),
        pricer_(pricer) {}

  EvaluatedPlan evaluate(FixedTiers fixed_tiers) {
    place();
    EvaluatedPlan out = input_.fixed_host_pageable.empty() ? with_solved_tiers() : with_fixed_tiers(fixed_tiers);
    // A repair the budget cut short must not let the caller read the complete plan before it as the whole evaluation.
    if (pricer_.budget && pricer_.budget->exhausted) out.budget_truncated = true;
    return out;
  }

 private:
  // ---- The device: what the choice and the policies keep there ----

  void place() {
    plan_ = floor_plan(m_);
    plan_.pull_ahead = choice_.pull_ahead;
    plan_.stage_ahead = choice_.stage_ahead;
    plan_.host_pageable.assign(m_.objects.size(), 0);
    plan_.ownership.assign(m_.objects.size(), OwnershipPolicy::keep_host_for_streaming);
    plan_.hold_between_uses = choice_.hold;
    if (!input_.moves_off_device_in_other_phase.empty()) {
      plan_.moves_off_device_in_other_phase = input_.moves_off_device_in_other_phase;
    }
    place_permanent();
    place_decode_states();
    for (const int id : weights_) {
      if (choice_.resident[size_t(id)]) place_resident_weight(size_t(id));
      else place_streamed_weight(size_t(id));
    }
    // A weight no step of the pass reads (a drafter part a prompt never touches) stays off the device in its host
    // copy: a tier candidate like any streamed weight, with nothing to gain from pinned memory and no ring to stage
    // it, so a tight pinned budget moves it to pageable memory first.
    for (const ResourceObject& o : m_.objects) {
      const size_t id = size_t(o.id);
      if (is_weight_object_kind(o.kind) && o.bytes > 0 && uses_[id].visits.empty() &&
          plan_.keep[id] == Keep::streamed) {
        streamed_.push_back(o.id);
      }
    }
  }

  void keep_only_on_device(WalkPlan* plan, size_t id) const {
    plan->keep[id] = Keep::resident;
    plan->ownership[id] = OwnershipPolicy::single_copy;
  }

  // What the session keeps on the device for good has no host copy to go back to.
  void place_permanent() {
    if (input_.must_be_resident.empty()) return;
    for (size_t id = 0; id < m_.objects.size(); ++id) {
      if (!input_.must_be_resident[id]) continue;
      keep_only_on_device(&plan_, id);
      if (!plan_.moves_off_device_in_other_phase.empty()) plan_.moves_off_device_in_other_phase[id] = 0;
    }
  }

  // The K/V and recurrent state decode keeps on the device stay there for the pass too where the bytes they commit
  // fit: no host copy of them is charged and none of them goes back and forth.  States that commit nothing stay as
  // they are.
  void place_decode_states() {
    std::vector<size_t> states;
    uint64_t bytes = 0;
    for (const ResourceObject& o : m_.objects) {
      if (!is_state(o.kind) || !flagged(input_.decode_resident_in_other_phase, size_t(o.id))) continue;
      states.push_back(size_t(o.id));
      bytes += committed_bytes(o);
    }
    if (bytes == 0 || bytes > pricer_.kv_limit) return;
    for (const size_t id : states) keep_only_on_device(&plan_, id);
  }

  uint64_t committed_bytes(const ResourceObject& o) const {
    const WalkOptions& options = pricer_.options;
    return index_.committed_bytes(size_t(o.id), options.vmm ? options.vmm->granule_bytes : options.held_granule_bytes);
  }

  // A resident weight keeps its host copy under the shared phase pool (decode_held_peak_bytes), so a change of width
  // or phase never pays an eviction and its remapping; reclaim_host_copies() takes it back only where the host budgets
  // need the bytes.
  void place_resident_weight(size_t id) {
    plan_.keep[id] = Keep::resident;
    const bool shared_pool = input_.decode_held_peak_bytes > 0;
    if ((input_.single_copy_experts && m_.objects[id].kind == ObjectKind::expert_group) ||
        (input_.moves_off_device_in_other_phase.empty() && !shared_pool)) {
      plan_.ownership[id] = OwnershipPolicy::single_copy;
    }
  }

  void place_streamed_weight(size_t id) {
    if (reads_embedding_in_place(id)) {
      plan_.keep[id] = Keep::host_read;
    } else {
      plan_.keep[id] = Keep::streamed;
      streamed_.push_back(int(id));
    }
  }

  // A pinned embedding table whose looked-up rows cross the link in place sooner than the whole table is pulled before
  // step 0.
  bool reads_embedding_in_place(size_t id) const {
    const ResourceObject& o = m_.objects[id];
    if (o.kind != ObjectKind::embed_weights || input_.fixed_host_pageable.empty() ||
        input_.fixed_host_pageable[id] != 0) {
      return false;
    }
    const uint64_t rows = index_.in_place_bytes(id);
    const double h2d = input_.speeds.pcie_h2d_bytes_per_ms;
    const double mapped = input_.speeds.pcie_mapped_bytes_per_ms > 0 ? input_.speeds.pcie_mapped_bytes_per_ms : h2d;
    return rows > 0 && mapped > 0 && h2d > 0 && double(rows) / mapped < double(o.bytes) / h2d;
  }

  // ---- The price of a plan ----

  // Charged before the walk: a walk that refuses the plan still counts, and at the cap none is made (the candidate
  // comes back truncated, proven neither feasible nor infeasible).
  EvaluatedPlan price(const WalkPlan& plan) const {
    EvaluatedPlan ev;
    ev.plan = plan;
    if (pricer_.budget && !pricer_.budget->take()) {
      ev.budget_truncated = true;
      return ev;
    }
    ev.walk = walk(index_, plan, pricer_.options);
    if (ev.walk.valid && pricer_.source_timing) ev.timing = time_walk(plan, ev.walk);
    if (pricer_.pricing) {
      if (ev.walk.valid) quote_passes(&ev);
      return ev;
    }
    ev.feasible = ev.walk.valid && ev.timing.valid && check_hand_plan_fit(ev.walk, m_, input_.budgets, nullptr);
    ev.measure = measure_walk(ev.walk, ev.timing, input_.budgets);
    return ev;
  }

  PassTiming time_walk(const WalkPlan& plan, const WalkResult& walked) const {
    DecodeTransitionContext decode;
    decode.decode_resident_in_other_phase = input_.decode_resident_in_other_phase;
    decode.decode_held_peak_bytes = input_.decode_held_peak_bytes;
    decode.held_granule_bytes = pricer_.options.held_granule_bytes;
    decode.pack_resident_weights_in_pool = pricer_.options.pack_resident_weights_in_pool;
    PassTiming t = price_walk_pass(m_, plan, walked, input_.speeds,
                                   input_.decode_resident_in_other_phase.empty() ? nullptr : &decode);
    // The move from the bound layout, before anything compares the candidate.  A pricing quotes its own.
    if (t.valid && input_.price_move_in && !pricer_.pricing) {
      t.move_in = count_move_in(m_, plan, input_.move_in_source, input_.must_be_resident, input_.move_in_outside,
                                move_in_granule_bytes(input_.speeds.vmm, input_.held_granule_bytes),
                                input_.pack_resident_weights_in_pool);
      t.move_in.stage_ring_alloc_bytes = walk_stage_ring_alloc_bytes(walked);
      t.move_in.ms = price_move_in_ms(t.move_in, input_.speeds);
      t.total_ms += t.move_in.ms;
    }
    return t;
  }

  // Every pass of the work, before anything compares the candidate.  A one-pass split whose manifest is this one
  // reuses the walk; the quote charges the walks it makes itself to the same budget, and one the budget stopped
  // mid-way is partial and never feasible.
  void quote_passes(EvaluatedPlan* ev) const {
    WalkSource source;
    source.phase = 0;
    source.walk_plan = &ev->plan;
    source.manifest = &m_;
    source.shape = input_.shape;
    PrefillQuote quote;
    try {
      quote = pricer_.pricing->quote(source, &ev->walk, &pricer_.options, pricer_.budget);
    } catch (const std::exception& e) {
      quote = PrefillQuote{};
      quote.fail_kind = ResidencyFailKind::other;
      quote.error = std::string("prefill quote threw: ") + e.what();
    }
    if (quote.budget_exhausted) ev->budget_truncated = true;
    quote.first = PrefillFirstPass{};
    ev->measure = measure_quote(quote, *pricer_.pricing);
    ev->feasible = quote.feasible;
    ev->quote = std::make_shared<const PrefillQuote>(std::move(quote));
  }

  // ---- Host tiers the runtime has already allocated ----

  // Those tiers as they are, in one walk.  Where the host budgets refuse them, the repairs below in turn, cheapest for
  // the pass first, each from the last plan that came closer.
  EvaluatedPlan with_fixed_tiers(FixedTiers fixed_tiers) {
    take_fixed_tiers();
    EvaluatedPlan best = price(plan_);
    if (!only_host_refuses(best)) return best;
    reclaim_host_copies(&best);
    if (!only_host_refuses(best)) return best;
    if (plan_.stage_ahead > 1) {
      // About half the staging ring, and wide steps still overlap their transfers in full.
      WalkPlan shallow = plan_;
      shallow.stage_ahead = 1;
      if (adopt_if_closer(std::move(shallow), &best)) return best;
    }
    if (streams_state()) {
      // To pageable memory first: no pinned bytes, and no fixed address in the pool decode shares.  The repairs after
      // it start from the plan without it.
      if (std::optional<WalkPlan> spilled = spill_streamed_kv(1)) {
        EvaluatedPlan ev = price(*spilled);
        if (ev.feasible || needs_less_pinned(ev, best)) best = std::move(ev);
        if (best.feasible) return best;
      }
      if (states_may_stay()) {
        WalkPlan kept = plan_;
        for (const ResourceObject& o : m_.objects) {
          if (is_state(o.kind)) keep_only_on_device(&kept, size_t(o.id));
        }
        EvaluatedPlan ev = price(kept);
        if (ev.feasible) return ev;
      }
    }
    if (fixed_tiers == FixedTiers::demote && only_host_refuses(best) && !best.measure.pinned_fits &&
        !best.budget_truncated) {
      demote_pinned(&best);
    }
    return best;
  }

  static bool only_host_refuses(const EvaluatedPlan& ev) {
    return !ev.feasible && ev.measure.walked && ev.measure.device_fits;
  }

  static bool needs_less_pinned(const EvaluatedPlan& a, const EvaluatedPlan& b) {
    return a.measure.walked && a.measure.pinned_peak_bytes < b.measure.pinned_peak_bytes;
  }

  void take_fixed_tiers() {
    plan_.host_pageable = input_.fixed_host_pageable;
    bool stages = false;
    for (size_t id = 0; id < m_.objects.size(); ++id) {
      stages = stages || (plan_.keep[id] == Keep::streamed && plan_.host_pageable[id] != 0);
    }
    if (!stages) plan_.stage_ahead = 0;
    else if (plan_.stage_ahead <= 0) plan_.stage_ahead = std::max(choice_.pull_ahead, 1);
  }

  // Prices `plan`: true when it is feasible and now `*best`; one that only needs less host memory becomes `*best` and
  // what the next repair starts from.
  bool adopt_if_closer(WalkPlan&& plan, EvaluatedPlan* best) {
    EvaluatedPlan ev = price(plan);
    const bool closer = needs_less_pinned(ev, *best) ||
                        (ev.measure.walked && ev.measure.private_ram_bytes < best->measure.private_ram_bytes);
    if (!ev.feasible && !closer) return false;
    if (!ev.feasible) plan_ = std::move(plan);
    *best = std::move(ev);
    return best->feasible;
  }

  // Gives up the host copies resident weights kept under the shared phase pool.
  void reclaim_host_copies(EvaluatedPlan* best) {
    if (!input_.moves_off_device_in_other_phase.empty() || input_.decode_held_peak_bytes == 0) return;
    WalkPlan single = plan_;
    bool changed = false;
    for (const int id : weights_) {
      OwnershipPolicy& ownership = single.ownership[size_t(id)];
      if (!choice_.resident[size_t(id)] || ownership == OwnershipPolicy::single_copy) continue;
      ownership = OwnershipPolicy::single_copy;
      changed = true;
    }
    if (changed) adopt_if_closer(std::move(single), best);
  }

  bool streams_state() const {
    return std::any_of(m_.objects.begin(), m_.objects.end(), [&](const ResourceObject& o) {
      return is_state(o.kind) && o.bytes > 0 && plan_.keep[size_t(o.id)] != Keep::resident;
    });
  }

  // Whether the K/V and recurrent state may stay on the device for the pass: they fit, and decode keeps every K/V
  // there too (or no decode layout is given), so its fixed addresses never collide with decode's shared pool.
  bool states_may_stay() const {
    uint64_t bytes = 0;
    for (const ResourceObject& o : m_.objects) {
      if (!is_state(o.kind)) continue;
      bytes += committed_bytes(o);
      if (o.kind == ObjectKind::kv_exact && o.bytes > 0 && !input_.decode_resident_in_other_phase.empty() &&
          !input_.decode_resident_in_other_phase[size_t(o.id)]) {
        return false;
      }
    }
    return bytes <= pricer_.kv_limit;
  }

  // The plan with its streamed K/V's host copies in pageable memory, `stage_ahead` deep where it staged nothing yet;
  // nullopt when none was pinned.
  std::optional<WalkPlan> spill_streamed_kv(int stage_ahead) const {
    WalkPlan spilled = plan_;
    bool changed = false;
    for (const ResourceObject& o : m_.objects) {
      const size_t id = size_t(o.id);
      if (o.kind != ObjectKind::kv_exact || spilled.keep[id] != Keep::streamed || spilled.host_pageable[id]) continue;
      spilled.host_pageable[id] = 1;
      changed = true;
    }
    if (!changed) return std::nullopt;
    if (spilled.stage_ahead <= 0) spilled.stage_ahead = stage_ahead;
    return spilled;
  }

  // Moves as few pinned weights to pageable memory as close the pinned deficit; a pageable one never goes back.  Each
  // round demotes for the measured deficit, or for more where the last round's bytes hardly moved it.
  void demote_pinned(EvaluatedPlan* best) const {
    constexpr int kMaxRounds = 10;
    WalkPlan demoted = plan_;
    demoted.stage_ahead = 1;
    TierDemotion demotion(m_, uses_, demotion_candidates(), std::max(choice_.pull_ahead, 1) + demoted.stage_ahead);
    CandidateMeasure measure = best->measure;
    EvaluatedPlan last;
    uint64_t least = 0;
    for (int round = 0; round < kMaxRounds && !demotion.exhausted(); ++round) {
      const uint64_t deficit = measure.pinned_deficit_bytes;
      uint64_t freed = 0;
      for (const int id : demotion.take(std::max(deficit, least), &freed)) demote(&demoted, size_t(id));
      last = price(demoted);
      measure = last.measure;
      if (last.feasible || !measure.walked || last.budget_truncated || measure.pinned_fits) break;
      const uint64_t left = measure.pinned_deficit_bytes;
      const bool moved = left < deficit && (deficit - left) * 3 >= freed * 2;
      least = moved ? 0 : std::max(freed * 2, left);
    }
    if (last.feasible || needs_less_pinned(last, *best)) *best = std::move(last);
  }

  std::vector<TierDemotion::Candidate> demotion_candidates() const {
    std::vector<TierDemotion::Candidate> out;
    out.reserve(streamed_.size());
    for (const int object : streamed_) {
      const size_t id = size_t(object);
      out.push_back({object, plan_.host_pageable[id] != 0, flagged(input_.pinned_in_other_phase, id),
                     !input_.move_in_source.empty() && input_.move_in_source[id] == kMoveInDeviceOnly});
    }
    return out;
  }

  void demote(WalkPlan* plan, size_t id) const {
    plan->host_pageable[id] = 1;
    if (input_.emit_hand_plan_json) return;  // a plan file states no per-object tier
    if (plan->host_tier.empty()) plan->host_tier.assign(m_.objects.size(), int8_t(FLYX_RES_HOST_UNSPECIFIED));
    plan->host_tier[id] = int8_t(FLYX_RES_HOST_PAGEABLE);
  }

  // ---- Host tiers still to choose ----

  // Every streamed weight pinned where that fits (no staging time, no ring); else the split HostTierAllocator makes.
  EvaluatedPlan with_solved_tiers() {
    EvaluatedPlan pinned = price(plan_);
    if (!pinned.measure.walked) return pinned;
    if (!pinned.measure.pinned_fits) {
      // Streamed K/V leaves pinned memory before any weight does.
      if (std::optional<WalkPlan> spilled = spill_streamed_kv(std::max(choice_.pull_ahead, 1))) {
        EvaluatedPlan ev = price(*spilled);
        if (needs_less_pinned(ev, pinned)) {
          plan_ = std::move(*spilled);
          pinned = std::move(ev);
        }
      }
    }
    if (pinned.measure.pinned_fits || streamed_.empty()) {
      if (pinned.measure.pageable_bytes == 0) pinned.plan.stage_ahead = 0;  // nothing staged
      return pinned;
    }
    if (std::all_of(streamed_.begin(), streamed_.end(),
                    [&](int id) { return flagged(input_.pinned_in_other_phase, size_t(id)); })) {
      return pinned;
    }

    const PrefillTierRequest request = tier_request(pinned);
    const PrefillTierResult tiers = HostTierAllocator::solve_prefill(request);
    if (tiers.feasible) {
      EvaluatedPlan split = with_tiers(request, tiers);
      if (split.measure.walked && split.measure.pinned_fits) return split;
    }
    // Every weight that may be pageable is: the caller sees the exact shortfall.
    WalkPlan all_pageable = plan_;
    for (const int id : tiers.priority_order) all_pageable.host_pageable[size_t(id)] = 1;
    return price(all_pageable);
  }

  PrefillTierRequest tier_request(const EvaluatedPlan& pinned) const {
    // What a pinned home saves a staged byte: its time on the stage lane, as price_walk_pass counts it.
    const PrefillStepSpeeds& speeds = input_.speeds;
    const double stage_rate =
        speeds.stage_bytes_per_ms > 0.0 ? speeds.stage_bytes_per_ms : std::max(speeds.pcie_h2d_bytes_per_ms, 1.0);
    const double saved_ms_per_byte = staged_byte_ms(stage_rate, host_ddr_cap(speeds.host_ddr_bytes_per_ms));
    // A use below pull + stage is staged before the pass.  64-bit: a depth may be as deep as INT_MAX.
    const int64_t before_pass =
        int64_t(choice_.pull_ahead) + (choice_.stage_ahead > 0 ? choice_.stage_ahead : choice_.pull_ahead);

    PrefillTierRequest r;
    r.num_objects = m_.objects.size();
    r.pull_ahead = choice_.pull_ahead;
    r.granule_bytes = input_.held_granule_bytes;
    r.candidates.reserve(streamed_.size());
    uint64_t streamed_bytes = 0;
    for (const int id : streamed_) {
      const std::span<const int> pulls = uses_[size_t(id)].pulls;
      HostTierCandidate c;
      c.id = c.tie_key = id;
      c.logical_bytes = m_.objects[size_t(id)].bytes;
      c.aligned_granule_bytes = HostTierAllocator::round_up_granule(c.logical_bytes, r.granule_bytes);
      c.access_bytes_per_pass = c.logical_bytes * uint64_t(pulls.size());
      c.pinned_benefit_ms = double(c.access_bytes_per_pass) * saved_ms_per_byte;
      c.must_be_pinned = flagged(input_.pinned_in_other_phase, size_t(id));
      c.staged = !pulls.empty();
      c.first_use_step = c.staged ? pulls.front() : UseTimeline::kNever;
      c.startup_critical = c.staged && int64_t(pulls.front()) < before_pass;
      r.candidates.push_back(c);
      streamed_bytes += c.logical_bytes;
    }
    set_pinned_room(pinned, streamed_bytes, &r);
    return r;
  }

  // The pinned budget and what the all-pinned plan holds in it besides its streamed weights: the one walk's, or with a
  // pricing the pass's with the least room left (compared as sums, which never go below zero).
  void set_pinned_room(const EvaluatedPlan& pinned, uint64_t streamed_bytes, PrefillTierRequest* r) const {
    const auto besides = [&](uint64_t peak) { return peak >= streamed_bytes ? peak - streamed_bytes : 0; };
    r->pinned_budget = input_.budgets.pinned_cap();
    r->base_pinned_bytes = besides(pinned.measure.pinned_peak_bytes);
    if (!pricer_.pricing || !pinned.quote) return;
    const std::vector<PrefillPassPrice>& passes = pinned.quote->passes;
    bool bound = false;
    for (size_t k = 0; k < passes.size() && int(k) < pricer_.pricing->passes(); ++k) {
      const PinnedCap budget = pricer_.pricing->budgets(int(k)).pinned_cap();
      if (!budget.capped()) continue;
      const uint64_t base = besides(passes[k].pinned_peak_bytes);
      if (bound && budget.bytes() + r->base_pinned_bytes >= r->pinned_budget.bytes() + base) continue;
      r->pinned_budget = budget;
      r->base_pinned_bytes = base;
      bound = true;
    }
  }

  // The allocator's split of the streamed weights, whose room was measured with the K/V spilled before it in pageable
  // memory: it stays there.  The split itself states every other object as pinned.
  std::vector<uint8_t> beside_spilled_kv(std::vector<uint8_t> weights) const {
    for (const ResourceObject& o : m_.objects) {
      const size_t id = size_t(o.id);
      if (o.kind == ObjectKind::kv_exact) weights[id] = plan_.host_pageable[id];
    }
    return weights;
  }

  // The plan under the allocator's split.  The walked ring can exceed the allocator's lower bound for it where steps
  // carry several pieces: the split is made once more with the ring as measured, and what is still over is closed by
  // demoting from the lowest priority up, no weight twice.
  EvaluatedPlan with_tiers(const PrefillTierRequest& request, const PrefillTierResult& tiers) const {
    const auto over = [](const EvaluatedPlan& ev) { return ev.measure.walked && !ev.measure.pinned_fits; };
    WalkPlan split = plan_;
    split.host_pageable = beside_spilled_kv(tiers.is_pageable);
    EvaluatedPlan ev = price(split);
    if (over(ev)) {
      PrefillTierRequest again = request;
      again.exact_ring_bytes_override = ev.measure.stage_ring_bytes;
      again.locked_max_pageable_piece = tiers.chosen_max_pageable_piece;
      PrefillTierResult repacked = HostTierAllocator::solve_prefill(again);
      if (repacked.feasible) {
        split.host_pageable = beside_spilled_kv(std::move(repacked.is_pageable));
        ev = price(split);
      }
    }
    auto next = tiers.priority_order.rbegin();
    while (over(ev)) {
      uint64_t freed = 0;
      while (next != tiers.priority_order.rend() && freed < ev.measure.pinned_deficit_bytes) {
        const size_t id = size_t(*next++);
        const uint64_t bytes = m_.objects[id].bytes;
        const bool widens_ring = !uses_[id].pulls.empty() && bytes > tiers.chosen_max_pageable_piece;
        if (split.host_pageable[id] || widens_ring) continue;
        split.host_pageable[id] = 1;
        freed += bytes;
      }
      if (freed == 0) break;
      ev = price(split);
    }
    return ev;
  }

  const WalkIndex& index_;
  const ResourceManifest& m_;
  const UseTimeline& uses_;
  const std::vector<int>& weights_;
  const ResidencyChoice& choice_;
  const ResidencySolverInput& input_;
  const CandidatePricer& pricer_;
  WalkPlan plan_;              // what the next repair starts from
  std::vector<int> streamed_;  // the weights with a host copy whose tier is a choice
};

}  // namespace

EvaluatedPlan evaluate_residency(const WalkIndex& index, const std::vector<int>& weights,
                                 const ResidencyChoice& choice, const ResidencySolverInput& input,
                                 const CandidatePricer& pricer, FixedTiers fixed_tiers) {
  return Candidate(index, weights, choice, input, pricer).evaluate(fixed_tiers);
}

}  // namespace flyx::plan
