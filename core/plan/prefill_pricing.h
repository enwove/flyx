// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// One price for a prefill candidate over the passes its work really runs (OFFLOAD_REFACTOR R5): the same quote for a
// stay-at-home, a manual and a streaming plan, so all three are compared on one footing.
//
// A candidate is its decisions (WalkSource: a walk plan over its manifest, a manual plan's rules, or key sets).  Each
// pass of the work's split (prefill_passes.h) gets what PlanAllocator::prepare gives that pass: project_pass_walk_plan
// onto the pass's own manifest with the session's host-tier facts, walk() under pass_walk_options, check_hand_plan_fit
// against the budgets of that pass's own shape (device, pinned, private RAM); then price_walk_pass over
// build_step_speeds_from_hardware's speeds, which price every step at the absolute position its manifest states.
//
// Passes are fenced: each is walked, checked and timed alone, and nothing of one is live in or overlaps another.  So a
// peak is the largest pass's (max), while traffic and time add up over the passes (sum).  The move from the bound
// layout is counted once, into the first pass's projected walk plan (count_move_in, price_move_in_ms); the return home
// once, after the prompt's last pass and only when decode resumes (DecodeTransitionContext, the decode layout read by
// stable key on that pass's manifest).  price_walk_pass already holds a pass's own VMM inside its pass_ms and the
// return home inside the last pass's ttft: neither is added again.  No flat WalkResult of several passes is made: what
// may be bound is the first pass's own projection and walk (PrefillFirstPass).
//
// PrefillPricing is built once per (work, shape): pass manifests, step speeds, budgets (one query per distinct pass
// shape), the decode mask and the move-in codes are read there, never per candidate.  quote() is const and pure (safe
// from several threads): per pass one projection, one walk (held only while that pass is checked and priced, the first
// pass's kept as binding data), one fit check and one price.  A one-pass split whose manifest is the candidate's own
// manifest object is not walked again when the caller hands the walk it made under walk_options() and the projection
// reproduces the candidate's walk plan field for field (same_as_source).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hand_plan.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/prefill_passes.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "core/plan/walk_projection.h"

namespace flyx::plan {

// Everything one (work, shape) is priced against, read once.
struct PrefillPricingInputs {
  // The work's passes under the shape (PrefillPassSplit::make with the shape as planned).  Read here only.
  const PrefillPassSplit* split = nullptr;
  // A pass's manifest as that pass's bind builds it (its rows, order, sub-batch and absolute position).  Called once a
  // pass, here only; nullptr, an empty manifest or a throw refuses the shape.
  std::function<std::shared_ptr<const interfaces::ResourceManifest>(const PrefillPass&)> pass_manifest;
  const HardwareSpeeds* speeds = nullptr;  // read here only
  // PlanRequest::estimate_step_work (unset: estimate_manifest_step_work).
  std::function<StepWorkEstimate(const interfaces::ResourceManifest&, int step, int rows, int64_t ctx_pos)>
      estimate_step_work;
  PassWalkContract contract;  // the bind's walk contract; phase 0 (a prefill pass)
  // A pass shape's budgets (prefill_pass_shape), asked once a distinct shape: nullopt or a throw refuses the shape.
  // Unset: `budgets` serve every pass.
  BudgetForShapeFn budget_for_shape;
  PrefillBudgets budgets;
  HostTierFacts facts;  // the session's host-tier facts; the sets it points to must outlive the pricing
  // The decode layout resumed after the prompt's last pass (R_home's resident keys) and its held peak.  nullptr or
  // empty: decode does not resume here, no return home is priced.
  const std::unordered_set<uint64_t>* decode_resident_keys = nullptr;
  uint64_t decode_held_peak_bytes = 0;
  // The move from the bound layout (R4: ResidencySolverInput's build_move_in_source_mask, build_must_be_resident_mask
  // and build_move_in_outside), each read once on the first pass's manifest.  move_in_source unset: no move priced.
  OtherPhaseMaskFn move_in_source;
  OtherPhaseMaskFn must_be_resident;
  std::function<MoveInCost(const interfaces::ResourceManifest&)> move_in_outside;
  // The request's own session geometry, read here only for its price: its hosted caches' prompt-row fetch quote
  // (SessionKvGeometry::hosted_prompt_row_bytes, all of them once) billed per pass for the rows past each pass
  // manifest's native dense prefix (hosted_fetch_ms).  null, no hosted cache or a zero quote: nothing billed.
  std::shared_ptr<const interfaces::SessionKvGeometry> kv_geometry;
};

// The time the hosted caches take to fetch `bytes` from host memory: copies on the H2D link, as the old chooser's
// qsa bytes / rates.link.  Added after a pass's walk price, not inside it: the fetch is no manifest object, so the walk
// neither overlaps it with the pass's pulls nor lets a residency choice move it (it is the same for every candidate
// of one geometry and work; a wider round or a longer prompt fetches more).  0 when the speeds are not valid.
inline double hosted_fetch_ms(double bytes, const HardwareSpeeds& speeds) {
  return bytes > 0.0 && speeds.valid() ? bytes / speeds.pcie_h2d_bytes_per_ms : 0.0;
}

// A shared budget over real walk() calls, charged at the call site.  max_walks = 0 means unlimited (the default
// everywhere: no walk is ever refused).  take() charges one walk before it is made: a walk that is then refused by
// walk() itself still counts, a reused walk (PrefillPricing::quote's one-pass reuse) is never charged again, and
// once walks_used reaches a positive max_walks the next take() refuses and latches `exhausted`.  Exhaustion is
// sticky and caller-owned: quote() with a budget mutates it, so one budget must not be shared across threads
// (without one, quote() stays const and pure as before).
struct PrefillWalkBudget {
  size_t max_walks = 0;    // 0 = unlimited
  size_t walks_used = 0;   // walks actually made under this budget, refused ones included
  bool exhausted = false;  // latched when a take() at the cap refused a walk (the search was truncated there)
  bool take() {
    if (max_walks != 0 && walks_used >= max_walks) {
      exhausted = true;
      return false;
    }
    ++walks_used;
    return true;
  }
  bool spent() const { return max_walks != 0 && walks_used >= max_walks; }
};

// What candidates are compared by, in residency_solver's better_plan order.
struct PrefillQuoteKeys {
  double total_ms = 0.0;           // move-in + every pass + the return home
  uint64_t traffic_bytes = 0;      // H2D + D2H + staged bytes, the move-in's H2D and D2H included (a sum)
  uint64_t private_ram_bytes = 0;  // host_peak + private_pageable (the largest pass's)
  uint64_t held_vram_bytes = 0;    // held peak, else arena peak (the largest pass's)
  uint64_t pinned_peak_bytes = 0;  // host_peak (the largest pass's)
};

// a before b: total_ms first (ties within 1e-9 ms), then traffic, private RAM, held VRAM, pinned peak.  Both must be
// feasible; feasibility is the caller's gate.
bool better_keys(const PrefillQuoteKeys& a, const PrefillQuoteKeys& b);
// The keys of one walked and priced pass (a single-walk candidate's: timing.total_ms and timing.move_in as the solver
// set them), so a one-walk candidate and a quote compare by the same rule.
PrefillQuoteKeys keys_of(const PassTiming& timing, const WalkResult& walk);

// One pass of a quote.
struct PrefillPassPrice {
  PrefillPass pass;
  bool fits = false;               // inside its own shape's budgets (check_hand_plan_fit)
  bool priced = false;             // price_walk_pass priced it (only while every pass before it fit and priced)
  double pass_ms = 0.0;            // its makespan alone (no move-in, no return home), hosted_kv_ms included
  double hosted_kv_ms = 0.0;       // its hosted caches' fetch (PrefillPricingInputs::kv_geometry)
  uint64_t device_need_bytes = 0;  // what check_hand_plan_fit compares with the device budget
  uint64_t held_vram_bytes = 0;    // the key's held VRAM
  uint64_t pinned_peak_bytes = 0;
  uint64_t private_ram_bytes = 0;
  uint64_t traffic_bytes = 0;      // its H2D + D2H + staged bytes (0 when not priced)
};

// The first pass as its bind would take it.
struct PrefillFirstPass {
  PrefillPass pass;
  std::shared_ptr<const interfaces::ResourceManifest> manifest;
  PassProjection projection;  // projection.wp: the walk plan bound for the pass; where its decisions came from
  WalkResult walk;            // its walk (empty when reused_walk: the caller's walk is it)
  bool reused_walk = false;
};

struct PrefillQuote {
  bool valid = false;     // every pass projected and walked: the peaks below are whole (budget repair reads them)
  bool feasible = false;  // valid, every pass inside its own budgets, and every pass priced
  std::string error;      // why not
  // The first refusal in pass order: vram, pinned or ram (a pass over that budget: need and budget), or other (a
  // projection, walk or price refused, the pricing itself unusable, or a callback that threw or answered nothing).
  ResidencyFailKind fail_kind = ResidencyFailKind::none;
  // Real walk() calls this quote made, settled at each call site on every return (refused quotes included): a walk
  // refused by walk() counts, a pass refused before its walk (projection, depth) does not, and a reused source walk
  // is never counted here (the caller already made it).  budget_exhausted: a PrefillWalkBudget refused a pass walk
  // and the quote stopped mid-way; its peaks are then partial (valid/feasible stay false).
  size_t walks_evaluated = 0;
  bool budget_exhausted = false;
  int fail_pass = -1;
  uint64_t fail_need_bytes = 0;
  uint64_t fail_budget_bytes = 0;
  // Each budget alone over every walked pass (each pass against its own shape's budget).
  bool device_fits = true;
  bool pinned_fits = true;
  bool ram_fits = true;

  // Peaks: the largest pass's (max over passes), on every valid quote.
  uint64_t device_need_bytes = 0;
  uint64_t held_vram_bytes = 0;
  uint64_t pinned_peak_bytes = 0;
  uint64_t private_ram_bytes = 0;  // max over passes of that pass's host_peak + private_pageable
  uint64_t pageable_bytes = 0;
  uint64_t stage_ring_bytes = 0;

  // Flows and times: added over passes (sum).  Set on feasible quotes only.
  uint64_t h2d_bytes = 0;
  uint64_t d2h_bytes = 0;
  uint64_t stage_bytes = 0;
  uint64_t host_read_bytes = 0;
  double pass_ms = 0.0;              // the passes one after another (each its makespan, in-pass VMM inside)
  double hosted_kv_ms = 0.0;         // part of pass_ms (and of keys.total_ms): the hosted caches' fetches, summed
  double compute_ms = 0.0;           // parts of pass_ms, summed for telemetry
  double exposed_transfer_ms = 0.0;
  double vmm_pass_ms = 0.0;
  // Once.  Set on feasible quotes only.
  MoveInCost move_in;                // into the first pass (move_in.ms is part of total_ms); zero when unpriced
  double decode_copy_back_ms = 0.0;  // after the last pass, when decode resumes
  double kv_reload_ms = 0.0;
  double transition_vmm_ms = 0.0;
  double home_ms() const { return decode_copy_back_ms + kv_reload_ms + transition_vmm_ms; }

  // keys.total_ms = every pass but the last's pass_ms + the last's ttft + move_in.ms + the last's hosted_kv_ms (0
  // without a hosted cache: then the sum is a one-pass candidate's keys_of to the bit).
  PrefillQuoteKeys keys;
  std::vector<PrefillPassPrice> passes;
  PrefillFirstPass first;  // set once the first pass is walked
  // The deepest pull_ahead legal for every segment this quote priced: the source segment's bound when the source
  // carries a walk plan over a known manifest, and every actual pass's own bound, the minimum over all of them.
  // Complete (>= 1) on a valid quote, which walked every pass; on a refused quote it covers the source and the
  // passes reached before the refusal (0 when none was reached) and must not drive a search. A depth search on a
  // feasible winner reads it instead of re-deriving a bound from the source manifest alone (a short tail may
  // admit less than the source).
  int pull_ahead_limit = 0;
};

// What a solver calls for a candidate before comparing it: `walked` / `walked_with` optionally name a walk of
// src.walk_plan over *src.manifest the caller already made (reused only as PrefillPricing::quote says).
using PrefillQuoteFn = std::function<std::optional<PrefillQuote>(const WalkSource& src, const WalkResult* walked,
                                                                 const WalkOptions* walked_with)>;

// Calls `fn` once: a throw, nullopt or no callback is an explicit refusal (valid false, fail_kind other, error naming
// which), never a price.  A caller without a callback keeps its static budgets and its own one-walk pricing.
PrefillQuote quote_or_refuse(const PrefillQuoteFn& fn, const WalkSource& src, const WalkResult* walked = nullptr,
                             const WalkOptions* walked_with = nullptr);

class PrefillPricing {
 public:
  // Reads everything a quote needs; any refusal or throw leaves ok() false and every quote refused.
  explicit PrefillPricing(const PrefillPricingInputs& in);

  bool ok() const { return ok_; }
  const std::string& error() const { return error_; }

  // The quote of `src`'s decisions over every pass.  `walked`, `walked_with`: see the file comment (else ignored).
  // A pull_ahead outside [1, max(1, steps)] for the source manifest (when known) or for a pass's own manifest is
  // refused (valid false, fail_kind other, the error naming that segment): the bound pass runs under exactly that
  // bound (paged_runtime.cpp's load_plan and step_executor.cpp's start_pass).  With `budget`, each pass walk is
  // charged to it at the call site (a reused source walk is not charged again); a refusal stops the quote at once
  // (walks_evaluated counts the walks actually made, feasible stays false, the peaks gathered so far are partial).
  PrefillQuote quote(const WalkSource& src, const WalkResult* walked = nullptr,
                     const WalkOptions* walked_with = nullptr, PrefillWalkBudget* budget = nullptr) const;

  // The deepest pull_ahead every actual pass admits: the minimum over the passes of max(1, that pass's step count).
  // 1 when there is no pass (a refused pricing: every quote is refused anyway). A caller searching ring depths
  // takes the minimum of this and its own source manifest's max(1, steps) and searches no deeper.
  int max_pull_ahead() const;

  const WalkOptions& walk_options() const { return wopt_; }  // pass_walk_options(contract)
  int passes() const { return int(passes_.size()); }
  const PrefillPass& pass(int k) const { return passes_[size_t(k)].pass; }
  const std::shared_ptr<const interfaces::ResourceManifest>& manifest(int k) const {
    return passes_[size_t(k)].manifest;
  }
  const PrefillBudgets& budgets(int k) const { return passes_[size_t(k)].budgets; }

 private:
  struct PassFacts {
    PrefillPass pass;
    std::shared_ptr<const interfaces::ResourceManifest> manifest;
    PrefillStepSpeeds speeds;
    PrefillBudgets budgets;
    double hosted_kv_ms = 0.0;  // the same for every candidate (no object moves it)
  };
  void build(const PrefillPricingInputs& in);
  bool refuse(std::string why);

  bool ok_ = false;
  std::string error_;
  std::vector<PassFacts> passes_;
  WalkOptions wopt_;
  HostTierFacts facts_;
  std::vector<uint8_t> decode_resident_;  // per object of the last pass's manifest; empty: no return home
  uint64_t decode_held_peak_bytes_ = 0;
  bool price_move_in_ = false;
  std::vector<uint8_t> move_in_source_;    // per object of the first pass's manifest
  std::vector<uint8_t> must_be_resident_;  // idem (empty: none)
  MoveInCost move_in_outside_;
  uint64_t move_in_granule_bytes_ = 0;
};

}  // namespace flyx::plan
