// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The one price of every candidate plan of a prompt: a quote over the passes the work really runs.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/move_in_source.h"
#include "core/plan/prefill_passes.h"
#include "core/plan/prefill_pricing.h"
#include "core/plan/plan_request.h"
#include "core/plan/walk_projection.h"

namespace flyx::plan {

// The one pricing of every prefill entry of a plan() call (prefill_pricing.h): a manual plan, a stay-at-home plan and
// each shape the solver searches are quoted over the passes the work really runs, with the bind's walk options and
// host-tier facts (the snapshot's copies of the allocator's), the move from the bound layout (MoveInSource) and the
// decode layout resumed after the last pass.  Holds references into the call: never outlives it.  Actual pass
// manifests this pricer builds itself are built once per distinct request in this call (cached_pass_manifest): the
// stay-at-home plan and the solver's shape of the same width, a shape priced again, all ask for the same pass
// requests.  What a pass manifest alone decides (its step speeds, hosted fetch and WalkIndex) is read once per
// manifest object for every pricing of the call (pass_memo_).  Nothing is kept across calls.  Budgets, projections,
// walks and prices are still read and made per pricing and per quote.
class PrefillPricer {
 public:
  // `budget_for_shape`: the request's budget callback as this plan() reads it (UnifiedPlanner::budget_callback), empty
  // when the request has none.
  PrefillPricer(const PlanRequest& req, int rows, const UnifiedPlan& decode_plan, const MoveInSource& move_src,
                BudgetForShapeQueryFn budget_for_shape, QuoteWorkers& workers);

  // The work's passes under `shape` (its rows are not read: the work's own are split): the work's split inputs when it
  // carries them (UnifiedExecutionLoop::prepare_step splits by the same), else its rows from pos_begin with no cut,
  // chunk or alignment.  plan() has no seq_limits reader: the runtime (UnifiedExecutionLoop) freezes them into the
  // inputs before every solve, so there the passes priced are the passes bound.  A caller that froze none gets, only
  // where a pass needs them, PrefillPassLimits{} (no max_rows cap past the base pass, every cut ends its pass); its
  // plan is never cached (passes_fixed_by_inputs), as the bind reads the live limits.  Invalid inputs are still
  // refused.
  bool split(const HandPlanShape& shape, PrefillPassSplit* out, std::string* err) const;

  // The pricing of the work under `shape`, or nullptr when its passes are refused (*err says why).  `own` (nullable;
  // an owning pointer, as pass_memo_ keeps it): a manifest the caller built for the shape from `own_req`; the pass
  // whose bind asks for that very request prices on that object (on a one-pass split a candidate walked on it is then
  // not walked again).  Every other pass manifest is built here, once per distinct request in this call (see
  // cached_pass_manifest).  A pricing that is not ok() refuses every quote with its error.
  std::shared_ptr<const PrefillPricing> make(const HandPlanShape& shape,
                                             std::shared_ptr<const interfaces::ResourceManifest> own,
                                             const interfaces::ManifestRequest* own_req, std::string* err) const;

  // The quote of plan `p`: its shape's pricing, over the decisions a bind takes from it.  The quote's `first` is
  // dropped (the caller binds `p`, never the first pass's projection).  `walked`, `walked_with`: p's walk over `own`
  // and its options, reused by a one-pass quote under the same options only (PrefillPricing::quote).
  PrefillQuote quote(const UnifiedPlan& p, std::shared_ptr<const interfaces::ResourceManifest> own,
                     const interfaces::ManifestRequest* own_req, const WalkResult* walked = nullptr,
                     const WalkOptions* walked_with = nullptr) const;

 private:
  // A pass's manifest request as its bind asks for it: the first pass bound with the whole work (not narrowed) in the
  // plan's own order and sub-batch (UnifiedExecutionLoop::prepare_step binds the plan), any other on its own pass
  // shape (prefill_pass_shape); rows, position and context the pass's (PlanAllocator's manifest_request).
  interfaces::ManifestRequest pass_request(const PrefillPass& p, const HandPlanShape& shape) const;

  // Builds the split's pass manifests the cache lacks (`own_req`: one the caller holds), quote_threads at a time.  One
  // that needs a backend call, is refused or empty, or threw is left to cached_pass_manifest.
  void build_pass_manifests(const PrefillPassSplit& split, const HandPlanShape& shape,
                            const interfaces::ManifestRequest* own_req) const;

  std::shared_ptr<const interfaces::ResourceManifest> find_pass_manifest(const interfaces::ManifestRequest& mr) const;

  void keep_pass_manifest(const interfaces::ManifestRequest& mr,
                          const std::shared_ptr<const interfaces::ResourceManifest>& built) const;

  // An actual pass manifest for `mr`, built here once per distinct request in this plan() call: the stay-at-home
  // plan and the solver's shape of the same width, and any shape priced again (the depth probe re-solves the winner's
  // shape through a fresh PrefillPricing), ask for the same pass requests.  Equality is the complete
  // same_manifest_request (phase, order, rows, pass/sub rows, absolute position, context, session, round width,
  // speculation, KV mode and geometry, expert group, graph/gather/ring), so a pass at another position or context
  // never takes another segment's manifest -- its tail keeps its own build and its own price.  Only manifests built
  // by this pricer and independently owned (the shared_ptr just made) enter, and only usable ones: a refused or
  // empty manifest is returned uncached, so every pricing re-reads its refusal.  Lookup goes by position, rows and
  // context first (PassKey), so it stays logarithmic in the prompt's segment count.  A kept manifest lives until the
  // call ends, as the solver's per-shape pricings (ShapeInputs) hold theirs.  Nothing here reuses a budget, a
  // projection, a walk or a price: PrefillPricing still reads each pass shape's live budget and quotes still walk and
  // price every pass.
  std::shared_ptr<const interfaces::ResourceManifest> cached_pass_manifest(const interfaces::ManifestRequest& mr) const;

  struct PassKey {
    int64_t pos_begin;
    int rows;
    int64_t context;
    bool operator<(const PassKey& o) const {
      if (pos_begin != o.pos_begin) return pos_begin < o.pos_begin;
      if (rows != o.rows) return rows < o.rows;
      return context < o.context;
    }
  };
  struct PassEntry {
    interfaces::ManifestRequest request;
    std::shared_ptr<const interfaces::ResourceManifest> manifest;
  };
  mutable std::map<PassKey, std::vector<PassEntry>> pass_cache_;
  mutable PrefillPassMemo pass_memo_;

  const QuoteTasks tasks_;
  const PlanRequest& req_;
  const UnifiedPlan& decode_plan_;
  const MoveInSource& move_src_;
  const BudgetForShapeQueryFn budget_for_shape_;
  int64_t begin_ = 0;
  int64_t end_ = 0;
  WalkOptions walk_;
  HostTierFacts facts_;
};

}  // namespace flyx::plan
