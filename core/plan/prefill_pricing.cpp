// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill candidate pricing over a work's passes: definitions. See prefill_pricing.h.
#include "core/plan/prefill_pricing.h"

#include <algorithm>
#include <exception>
#include <utility>

namespace flyx::plan {
namespace {

using interfaces::ResourceManifest;
using interfaces::ResourceObject;

constexpr double kMsEps = 1e-9;  // better_plan's tie band

uint64_t key_of(const ResourceObject& o) {
  return o.key ? o.key : interfaces::scoped_object_key(o.kind, o.owner, o.part, o.scope, o.session_id);
}

// What check_hand_plan_fit compares with the device budget.
uint64_t device_need_of(const WalkResult& w) {
  return w.held_peak_bytes > 0 ? w.held_peak_bytes : (w.arena_peak_bytes > 0 ? w.arena_peak_bytes : w.peak_bytes);
}

uint64_t held_vram_of(const WalkResult& w) { return w.held_peak_bytes > 0 ? w.held_peak_bytes : w.arena_peak_bytes; }

uint64_t private_ram_of(const WalkResult& w) { return w.host_peak_bytes + w.private_pageable_bytes; }

bool same_shape(const HandPlanShape& a, const HandPlanShape& b) {
  return a.rows == b.rows && a.order == b.order && a.sub_rows == b.sub_rows && a.pass_rows == b.pass_rows;
}

// Two option sets walk every plan alike (`detail` only adds the live lists).
bool same_walk_options(const WalkOptions& a, const WalkOptions& b) {
  const bool same_vmm =
      a.vmm.has_value() == b.vmm.has_value() &&
      (!a.vmm || (a.vmm->granule_bytes == b.vmm->granule_bytes && a.vmm->map_ms_per_granule == b.vmm->map_ms_per_granule &&
                  a.vmm->unmap_ms_per_granule == b.vmm->unmap_ms_per_granule &&
                  a.vmm->access_ms_per_granule == b.vmm->access_ms_per_granule));
  return same_vmm && a.stream_arena_kind_mask == b.stream_arena_kind_mask &&
         a.include_workspace_in_arena == b.include_workspace_in_arena &&
         a.include_lent_in_arena == b.include_lent_in_arena && a.held_granule_bytes == b.held_granule_bytes &&
         a.exclude_decode_lent_rows == b.exclude_decode_lent_rows &&
         a.pack_resident_weights_in_pool == b.pack_resident_weights_in_pool &&
         a.stage_bw_bytes_per_ms == b.stage_bw_bytes_per_ms;
}

std::string pass_name(const PrefillPass& p) {
  return "pass " + std::to_string(p.index) + " [" + std::to_string(p.pos) + ", " + std::to_string(p.end()) + ")";
}

// The deepest pull_ahead a manifest of this many steps admits, the bound the paged runtime enforces per actual
// pass (load_plan and StepExecutor::start_pass): at least 1, at most the step count.
int pull_ahead_limit(const ResourceManifest& m) { return std::max(1, int(m.steps.size())); }

std::string pull_ahead_refusal(int pull_ahead, const ResourceManifest& m) {
  return "pull_ahead " + std::to_string(pull_ahead) + " is outside [1, " + std::to_string(pull_ahead_limit(m)) +
         "] for " + std::to_string(m.steps.size()) + " steps";
}

PrefillQuote refused(PrefillQuote q, int pass, std::string why) {
  q.valid = false;
  q.feasible = false;
  q.fail_kind = ResidencyFailKind::other;
  q.fail_pass = pass;
  q.error = std::move(why);
  return q;
}

// The sums a feasible quote publishes, gathered aside so a refused one publishes none.
struct Sums {
  uint64_t h2d = 0, d2h = 0, stage = 0, host_read = 0;
  double pass_ms = 0.0, compute_ms = 0.0, exposed_ms = 0.0, vmm_ms = 0.0;
  double before_last_ms = 0.0;  // the pass_ms of every pass but the last
  double hosted_ms = 0.0;       // every pass's hosted_kv_ms (inside pass_ms)
  double last_hosted_ms = 0.0;  // the last pass's (not in before_last_ms; added to the total after its ttft)
};

}  // namespace

bool better_keys(const PrefillQuoteKeys& a, const PrefillQuoteKeys& b) {
  if (a.total_ms + kMsEps < b.total_ms) return true;
  if (b.total_ms + kMsEps < a.total_ms) return false;
  if (a.traffic_bytes != b.traffic_bytes) return a.traffic_bytes < b.traffic_bytes;
  if (a.private_ram_bytes != b.private_ram_bytes) return a.private_ram_bytes < b.private_ram_bytes;
  if (a.held_vram_bytes != b.held_vram_bytes) return a.held_vram_bytes < b.held_vram_bytes;
  return a.pinned_peak_bytes < b.pinned_peak_bytes;
}

PrefillQuoteKeys keys_of(const PassTiming& t, const WalkResult& w) {
  PrefillQuoteKeys k;
  k.total_ms = t.total_ms;
  k.traffic_bytes = w.h2d_total + w.d2h_total + t.stage_bytes_total + t.move_in.h2d_pinned_bytes +
                    t.move_in.h2d_pageable_bytes + t.move_in.d2h_bytes;
  k.private_ram_bytes = private_ram_of(w);
  k.held_vram_bytes = held_vram_of(w);
  k.pinned_peak_bytes = w.host_peak_bytes;
  return k;
}

PrefillQuote quote_or_refuse(const PrefillQuoteFn& fn, const WalkSource& src, const WalkResult* walked,
                             const WalkOptions* walked_with) {
  if (!fn) return refused({}, -1, "prefill quote: no quote callback");
  try {
    std::optional<PrefillQuote> q = fn(src, walked, walked_with);
    if (q) return std::move(*q);
    return refused({}, -1, "prefill quote: the quote callback answered nothing");
  } catch (const std::exception& e) {
    return refused({}, -1, std::string("prefill quote: the quote callback threw: ") + e.what());
  } catch (...) {
    return refused({}, -1, "prefill quote: the quote callback threw");
  }
}

PrefillPricing::PrefillPricing(const PrefillPricingInputs& in) {
  try {
    build(in);
  } catch (const std::exception& e) {
    refuse(std::string("a pricing input threw: ") + e.what());
  } catch (...) {
    refuse("a pricing input threw");
  }
}

bool PrefillPricing::refuse(std::string why) {
  ok_ = false;
  error_ = std::move(why);
  passes_.clear();
  return false;
}

void PrefillPricing::build(const PrefillPricingInputs& in) {
  if (!in.split || in.split->passes() <= 0) return (void)refuse("no pass split");
  if (!in.pass_manifest) return (void)refuse("no pass manifest builder");
  if (!in.speeds || !in.speeds->valid()) return (void)refuse("HardwareSpeeds not measured");
  if (in.contract.phase != 0) return (void)refuse("prices prefill passes only (walk contract phase 0)");
  wopt_ = pass_walk_options(in.contract);
  facts_ = in.facts;
  decode_held_peak_bytes_ = in.decode_held_peak_bytes;

  // Budgets once a distinct pass shape: a long prompt's passes come in a few widths.
  std::vector<std::pair<HandPlanShape, PrefillBudgets>> shape_budgets;
  passes_.reserve(size_t(in.split->passes()));
  PrefillPassCursor at = in.split->start();
  PrefillPass p;
  while (in.split->next(&at, &p)) {
    PassFacts pf;
    pf.pass = p;
    pf.manifest = in.pass_manifest(p);
    if (!pf.manifest) {
      return (void)refuse(pass_name(p) + " has no manifest");
    }
    // A refused manifest states no objects or steps, and nothing is priced from one -- including one that
    // unexpectedly carries data. Name the pass and keep the model's/backend's reason verbatim.
    if (!pf.manifest->refusal.empty()) {
      return (void)refuse(pass_name(p) + ": manifest refused: " + pf.manifest->refusal);
    }
    if (pf.manifest->objects.empty() || pf.manifest->steps.empty()) {
      return (void)refuse(pass_name(p) + " has no manifest");
    }
    const ResourceManifest& m = *pf.manifest;
    StepWorkEstimateFn work;
    if (in.estimate_step_work) {
      work = [&](int step, int rows, int64_t ctx) { return in.estimate_step_work(m, step, rows, ctx); };
    }
    std::string why;
    if (!build_step_speeds_from_hardware(m, *in.speeds, work, &pf.speeds, &why)) {
      return (void)refuse(pass_name(p) + ": " + why);
    }
    if (in.kv_geometry) {
      pf.hosted_kv_ms = hosted_fetch_ms(
          in.kv_geometry->hosted_fetch_bytes(m.native_sparse_from_tokens(), p.pos, p.rows, /*decode=*/false),
          *in.speeds);
    }
    const HandPlanShape shape = prefill_pass_shape(p);
    const auto known = std::find_if(shape_budgets.begin(), shape_budgets.end(),
                                    [&](const auto& e) { return same_shape(e.first, shape); });
    if (known != shape_budgets.end()) {
      pf.budgets = known->second;
    } else {
      if (in.budget_for_shape) {
        const std::optional<PrefillBudgets> b = in.budget_for_shape(shape);
        if (!b) return (void)refuse(pass_name(p) + ": its shape has no budget");
        pf.budgets = *b;
      } else {
        pf.budgets = in.budgets;
      }
      shape_budgets.emplace_back(shape, pf.budgets);
    }
    passes_.push_back(std::move(pf));
  }
  if (int(passes_.size()) != in.split->passes() || !passes_.back().pass.last) {
    return (void)refuse("the split's passes do not reach the prompt's end");
  }

  // The decode layout by stable key on the last pass's manifest.
  if (in.decode_resident_keys && !in.decode_resident_keys->empty()) {
    const ResourceManifest& last = *passes_.back().manifest;
    decode_resident_.assign(last.objects.size(), 0);
    for (size_t i = 0; i < last.objects.size(); ++i) {
      decode_resident_[i] = in.decode_resident_keys->count(key_of(last.objects[i])) != 0 ? 1 : 0;
    }
  }

  // The move-in's sources on the first pass's manifest.
  if (in.move_in_source) {
    const ResourceManifest& first = *passes_.front().manifest;
    const size_t n = first.objects.size();
    move_in_source_ = in.move_in_source(first);
    if (move_in_source_.size() != n) return (void)refuse("move-in source codes not sized for the first pass");
    if (in.must_be_resident) {
      must_be_resident_ = in.must_be_resident(first);
      if (!must_be_resident_.empty() && must_be_resident_.size() != n) {
        return (void)refuse("must-be-resident mask not sized for the first pass");
      }
    }
    if (in.move_in_outside) move_in_outside_ = in.move_in_outside(first);
    price_move_in_ = true;
  }
  move_in_granule_bytes_ = move_in_granule_bytes(passes_.front().speeds.vmm, wopt_.held_granule_bytes);
  ok_ = true;
}

int PrefillPricing::max_pull_ahead() const {
  int limit = 1;
  for (size_t k = 0; k < passes_.size(); ++k) {
    const int pa = pull_ahead_limit(*passes_[k].manifest);
    limit = k == 0 ? pa : std::min(limit, pa);
  }
  return limit;
}

PrefillQuote PrefillPricing::quote(const WalkSource& src, const WalkResult* walked,
                                   const WalkOptions* walked_with, PrefillWalkBudget* budget) const {
  PrefillQuote q;
  if (!ok_) return refused(std::move(q), -1, "prefill pricing: " + error_);
  // A refused source manifest prices nothing, data or none: refuse this candidate before any projection or walk,
  // keeping its reason (the passes' own shapes may still price other sources).
  if (src.manifest && !src.manifest->refusal.empty()) {
    return refused(std::move(q), -1, "source: manifest refused: " + src.manifest->refusal);
  }
  // The source segment, when the source manifest is known: its depth (the depth every projection carries, a
  // manual plan's own depth being priced per pass below) must be legal for the source's steps as well as for
  // every pass's, so the searched bound is the minimum over the source and each actual pass.
  if (src.manifest && src.walk_plan) {
    const int pa = src.walk_plan->pull_ahead;
    const int src_limit = pull_ahead_limit(*src.manifest);
    q.pull_ahead_limit = src_limit;
    if (pa < 1 || pa > src_limit) {
      return refused(std::move(q), -1, "source: " + pull_ahead_refusal(pa, *src.manifest));
    }
  }
  q.passes.reserve(passes_.size());
  Sums sum;
  PassTiming last_timing;
  bool priced_all = true;  // every pass so far fit and was priced

  for (size_t k = 0; k < passes_.size(); ++k) {
    const PassFacts& pf = passes_[k];
    const ResourceManifest& m = *pf.manifest;
    if (!m.refusal.empty()) {
      return refused(std::move(q), int(k), pass_name(pf.pass) + ": manifest refused: " + m.refusal);
    }
    // This pass's own bound joins the quote's common bound here, before any refusal below can stop the quote.
    const int pass_limit = pull_ahead_limit(m);
    q.pull_ahead_limit = q.pull_ahead_limit == 0 ? pass_limit : std::min(q.pull_ahead_limit, pass_limit);
    PassProjection proj = project_pass_walk_plan(src, m, /*target_kv_indexed=*/false, facts_);
    if (!proj.ok) return refused(std::move(q), int(k), pass_name(pf.pass) + ": " + proj.error);
    // This pass's own depth against this pass's own steps (a narrowed tail may be pass-major with fewer steps
    // than a long pass): the first pass that cannot run this depth refuses the quote, naming that pass.
    if (proj.wp.pull_ahead < 1 || proj.wp.pull_ahead > pass_limit) {
      return refused(std::move(q), int(k),
                     pass_name(pf.pass) + ": " + pull_ahead_refusal(proj.wp.pull_ahead, m));
    }
    const bool reuse = passes_.size() == 1 && walked && walked_with && walked->valid && src.manifest == &m &&
                       proj.same_as_source && same_walk_options(*walked_with, wopt_);
    WalkResult own;
    if (!reuse) {
      // Charge before the walk, at the call site: a walk() that refuses still counts (its cost was paid), and at
      // the cap the walk is not made at all and the quote stops here, partial (never feasible, peaks gathered so
      // far are not whole).  A reused source walk was charged by its maker and is not charged again.
      if (budget && !budget->take()) {
        PrefillQuote stopped = refused(std::move(q), int(k),
                                       pass_name(pf.pass) + ": walk budget exhausted at " +
                                           std::to_string(budget->max_walks) + " walks");
        stopped.budget_exhausted = true;
        return stopped;
      }
      ++q.walks_evaluated;
      own = walk(m, proj.wp, wopt_);
    }
    const WalkResult& wr = reuse ? *walked : own;
    if (!wr.valid) {
      return refused(std::move(q), int(k), pass_name(pf.pass) + ": walk refused: " + (wr.error ? wr.error : "?"));
    }

    // The three peaks against this pass's own budgets.
    PrefillPassPrice pp;
    pp.pass = pf.pass;
    pp.device_need_bytes = device_need_of(wr);
    pp.held_vram_bytes = held_vram_of(wr);
    pp.pinned_peak_bytes = wr.host_peak_bytes;
    pp.private_ram_bytes = private_ram_of(wr);
    pp.fits = check_hand_plan_fit(wr, m, pf.budgets, nullptr);
    const PrefillBudgets& b = pf.budgets;
    const bool dev_ok = b.device_bytes == 0 || pp.device_need_bytes <= b.device_bytes;
    const bool pin_ok = b.pinned_bytes == 0 || pp.pinned_peak_bytes <= b.pinned_bytes;
    const bool ram_ok = b.ram_bytes == 0 || pp.private_ram_bytes <= b.ram_bytes;
    q.device_fits = q.device_fits && dev_ok;
    q.pinned_fits = q.pinned_fits && pin_ok;
    q.ram_fits = q.ram_fits && ram_ok;
    q.device_need_bytes = std::max(q.device_need_bytes, pp.device_need_bytes);
    q.held_vram_bytes = std::max(q.held_vram_bytes, pp.held_vram_bytes);
    q.pinned_peak_bytes = std::max(q.pinned_peak_bytes, pp.pinned_peak_bytes);
    q.private_ram_bytes = std::max(q.private_ram_bytes, pp.private_ram_bytes);
    q.pageable_bytes = std::max(q.pageable_bytes, wr.pageable_bytes);
    q.stage_ring_bytes = std::max(q.stage_ring_bytes, wr.stage_ring_bytes);
    if (!pp.fits && q.fail_kind == ResidencyFailKind::none) {
      q.fail_pass = int(k);
      if (!dev_ok) {
        q.fail_kind = ResidencyFailKind::vram;
        q.fail_need_bytes = pp.device_need_bytes;
        q.fail_budget_bytes = b.device_bytes;
      } else if (!pin_ok) {
        q.fail_kind = ResidencyFailKind::pinned;
        q.fail_need_bytes = pp.pinned_peak_bytes;
        q.fail_budget_bytes = b.pinned_bytes;
      } else {
        q.fail_kind = ram_ok ? ResidencyFailKind::other : ResidencyFailKind::ram;
        q.fail_need_bytes = pp.private_ram_bytes;
        q.fail_budget_bytes = b.ram_bytes;
      }
      std::string why;
      check_hand_plan_fit(wr, m, b, &why);
      q.error = pass_name(pf.pass) + ": " + why;
    }

    // Priced only while every pass so far fit: the passes run one after another, each behind the previous one's end.
    priced_all = priced_all && pp.fits;
    if (priced_all) {
      const bool last = k + 1 == passes_.size();
      DecodeTransitionContext home;
      home.decode_resident_in_other_phase = decode_resident_;
      home.decode_held_peak_bytes = decode_held_peak_bytes_;
      home.held_granule_bytes = wopt_.held_granule_bytes;
      PassTiming t = price_walk_pass(m, proj.wp, wr, pf.speeds, last && !decode_resident_.empty() ? &home : nullptr);
      if (!t.valid) {
        priced_all = false;
        if (q.fail_kind == ResidencyFailKind::none) {
          q.fail_kind = ResidencyFailKind::other;
          q.fail_pass = int(k);
          q.error = pass_name(pf.pass) + ": price refused: " + t.error;
        }
      } else {
        pp.priced = true;
        // The hosted fetch follows the pass's walk price (0 without one: every sum below is then bit for bit the
        // walk's own).
        pp.hosted_kv_ms = pf.hosted_kv_ms;
        pp.pass_ms = t.pass_ms + pf.hosted_kv_ms;
        pp.traffic_bytes = wr.h2d_total + wr.d2h_total + t.stage_bytes_total;
        sum.h2d += wr.h2d_total;
        sum.d2h += wr.d2h_total;
        sum.stage += t.stage_bytes_total;
        sum.host_read += wr.host_read_total;
        sum.pass_ms += pp.pass_ms;
        sum.hosted_ms += pf.hosted_kv_ms;
        sum.compute_ms += t.compute_total_ms;
        sum.exposed_ms += t.exposed_transfer_total_ms;
        sum.vmm_ms += t.vmm_pass_total_ms;
        if (!last) sum.before_last_ms += pp.pass_ms;
        if (last) sum.last_hosted_ms = pf.hosted_kv_ms;
        if (k == 0 && price_move_in_) {
          q.move_in = count_move_in(m, proj.wp, move_in_source_, must_be_resident_, move_in_outside_,
                                    move_in_granule_bytes_, wopt_.pack_resident_weights_in_pool);
          q.move_in.ms = price_move_in_ms(q.move_in, pf.speeds);
        }
        if (last) last_timing = std::move(t);
      }
    }
    q.passes.push_back(pp);
    if (k == 0) {
      q.first.pass = pf.pass;
      q.first.manifest = pf.manifest;
      q.first.reused_walk = reuse;
      if (!reuse) q.first.walk = std::move(own);
      q.first.projection = std::move(proj);
    }
  }

  q.valid = true;
  q.feasible = priced_all && q.fail_kind == ResidencyFailKind::none;
  if (!q.feasible) {
    q.move_in = {};
    return q;
  }
  q.h2d_bytes = sum.h2d;
  q.d2h_bytes = sum.d2h;
  q.stage_bytes = sum.stage;
  q.host_read_bytes = sum.host_read;
  q.pass_ms = sum.pass_ms;
  q.hosted_kv_ms = sum.hosted_ms;
  q.compute_ms = sum.compute_ms;
  q.exposed_transfer_ms = sum.exposed_ms;
  q.vmm_pass_ms = sum.vmm_ms;
  q.decode_copy_back_ms = last_timing.decode_copy_back_ms;
  q.kv_reload_ms = last_timing.kv_reload_ms;
  q.transition_vmm_ms = last_timing.transition_vmm_ms;
  // In the order a one-pass candidate is totalled (price_walk_pass's total, then its move-in), so one pass is the
  // same number to the bit (the last pass's hosted fetch, 0 without a hosted cache, adds nothing then).
  q.keys.total_ms = sum.before_last_ms + last_timing.total_ms + q.move_in.ms + sum.last_hosted_ms;
  q.keys.traffic_bytes =
      sum.h2d + sum.d2h + sum.stage + q.move_in.h2d_pinned_bytes + q.move_in.h2d_pageable_bytes + q.move_in.d2h_bytes;
  q.keys.private_ram_bytes = q.private_ram_bytes;
  q.keys.held_vram_bytes = q.held_vram_bytes;
  q.keys.pinned_peak_bytes = q.pinned_peak_bytes;
  return q;
}

}  // namespace flyx::plan
