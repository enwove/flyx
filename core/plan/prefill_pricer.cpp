// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/prefill_pricer.h"

#include <algorithm>

#include "core/plan/request_walk.h"
#include "core/plan/run_tasks.h"

namespace flyx::plan {

using interfaces::ManifestOrder;
using interfaces::ManifestRequest;
using interfaces::ResourceManifest;

namespace {

// A plan's decisions as PlanAllocator::prepare reads them for each pass it binds: its manifest's ids when it carries
// one, else its layout hash, a manual plan's rules or its key sets; a manual plan's rules also with a manifest, where
// they leave its residents' moves_off open to completion by key (walk_projection.h).  Manual is the plan's explicit
// origin (manual_origin, set only by the hand-plan entry), never inferred from its hand_plan content: an automatic
// winner's exported hand_plan is a serialization, and an all-default manual plan is still manual.  A quote of it
// projects what a bind projects.
WalkSource bind_source_of(const UnifiedPlan& p, uint32_t active_classes_mask) {
  WalkSource s;
  s.phase = p.phase;
  s.walk_plan = &p.walk_plan;
  s.manifest = p.manifest.get();
  s.layout_hash = p.layout_hash;
  s.shape = p.shape;
  s.hashed_classes_mask = active_classes_mask;
  s.kv_indexed = p.kv_indexed;
  s.resident_keys = &p.resident_keys;
  s.host_read_keys = &p.host_read_keys;
  s.host_compute_keys = &p.host_compute_keys;
  s.off_gpu_keys = &p.off_gpu_keys;
  s.hand_plan = p.manual_origin ? &p.hand_plan : nullptr;
  return s;
}

}  // namespace

PrefillPricer::PrefillPricer(const PlanRequest& req, int rows, const UnifiedPlan& decode_plan,
                             const MoveInSource& move_src, BudgetForShapeQueryFn budget_for_shape)
    : req_(req), decode_plan_(decode_plan), move_src_(move_src), budget_for_shape_(std::move(budget_for_shape)) {
  begin_ = std::max<int64_t>(req.work.pos_begin, 0);
  end_ = begin_ + rows;
  contract_ = walk_contract_of(req.state, 0);
  facts_ = host_tier_facts_of(req.state);
}

bool PrefillPricer::split(const HandPlanShape& shape, PrefillPassSplit* out, std::string* err) const {
  PrefillPassInputs in;
  if (req_.work.prefill_passes) {
    in = *req_.work.prefill_passes;
    if (in.begin != begin_ || in.end != end_) {
      *err = "prefill passes: inputs do not describe the work's rows";
      return false;
    }
  } else {
    in.begin = begin_;
    in.end = end_;
  }
  std::string why;
  const PrefillPassLimitsReader unfrozen = [] { return PrefillPassLimits{}; };
  if (PrefillPassSplit::make(in, shape, unfrozen, out, &why) == PrefillSplitStatus::ok) return true;
  *err = why.empty() ? "prefill passes refused" : why;
  return false;
}

std::shared_ptr<const PrefillPricing> PrefillPricer::make(const HandPlanShape& shape,
                                                          std::shared_ptr<const ResourceManifest> own,
                                                          const ManifestRequest* own_req, std::string* err) const {
  PrefillPassSplit sp;
  if (!split(shape, &sp, err)) return nullptr;
  build_pass_manifests(sp, shape, own ? own_req : nullptr);
  PrefillPricingInputs in;
  in.split = &sp;
  in.pass_manifest = [&](const PrefillPass& p) -> std::shared_ptr<const ResourceManifest> {
    const ManifestRequest mr = pass_request(p, shape);
    if (own && own_req && same_manifest_request(mr, *own_req)) return own;
    return cached_pass_manifest(mr);
  };
  in.speeds = req_.speeds;
  in.estimate_step_work = req_.estimate_step_work;
  in.contract = contract_;
  // A pass shape's budgets as every other shape's (budgets_of): the callback's nullopt refuses, never replaced.
  if (budget_for_shape_) {
    in.budget_for_shape = budget_for_shape_;
  } else {
    in.budgets = req_.state.budgets;
  }
  in.facts = facts_;
  if (!decode_plan_.resident_keys.empty()) in.decode_resident_keys = &decode_plan_.resident_keys;
  if (decode_plan_.manifest_req.session_id != req_.work.session_id)
    in.decode_placement_session = decode_plan_.manifest_req.session_id;
  in.decode_held_peak_bytes = decode_plan_.held_peak_bytes;
  in.move_in_source = [this](const ResourceManifest& m) { return move_src_.codes(m); };
  in.must_be_resident = [this](const ResourceManifest& m) { return move_src_.must_be_resident(m); };
  in.move_in_outside = [this](const ResourceManifest& m) { return move_src_.outside(m); };
  // The request's own geometry, for its hosted fetch quote (the wide cache keys that price apart, kv_price).
  in.kv_geometry = request_kv_geometry(req_);
  in.source_manifest = own;  // the candidates of this shape are planned on it (the solver's, the stay-home walk's)
  in.pass_memo = &pass_memo_;
  in.threads = req_.quote_threads;
  return std::make_shared<const PrefillPricing>(in);
}

PrefillQuote PrefillPricer::quote(const UnifiedPlan& p, std::shared_ptr<const ResourceManifest> own,
                                  const ManifestRequest* own_req, const WalkResult* walked,
                                  const WalkOptions* walked_with) const {
  std::string err;
  const std::shared_ptr<const PrefillPricing> pricing = make(p.shape, std::move(own), own_req, &err);
  PrefillQuote q;
  if (!pricing) {
    q.fail_kind = ResidencyFailKind::other;
    q.error = err;
    return q;
  }
  q = pricing->quote(bind_source_of(p, req_.state.active_classes_mask), walked, walked_with);
  q.first = {};
  return q;
}

ManifestRequest PrefillPricer::pass_request(const PrefillPass& p, const HandPlanShape& shape) const {
  const bool whole_first = p.index == 0 && !p.narrowed && p.order == shape.order;
  ManifestOrder order = p.order;
  int sub = p.sub_rows;
  if (whole_first) {
    order = shape.order;
    sub = (shape.order == ManifestOrder::layer_by_layer && shape.sub_rows > 0 && shape.sub_rows < p.rows)
              ? shape.sub_rows
              : 0;
  }
  const int64_t ctx = std::max<int64_t>(req_.work.max_ctx, whole_first ? end_ : p.end());
  ManifestRequest mr = make_manifest_request(req_, p.rows, /*is_decode=*/false, order, sub, p.rows, ctx);
  mr.pos_begin = p.pos;
  mr.context = ctx;
  return mr;
}

void PrefillPricer::build_pass_manifests(const PrefillPassSplit& split, const HandPlanShape& shape,
                          const ManifestRequest* own_req) const {
  if (!req_.build_manifest_ahead || req_.quote_threads <= 1) return;
  std::vector<ManifestRequest> missing;
  PrefillPassCursor at = split.start();
  PrefillPass p;
  while (split.next(&at, &p)) {
    ManifestRequest mr = pass_request(p, shape);
    if (!(own_req && same_manifest_request(mr, *own_req)) && !find_pass_manifest(mr)) missing.push_back(std::move(mr));
  }
  if (missing.size() <= 1) return;
  std::vector<std::shared_ptr<const ResourceManifest>> built(missing.size());
  run_tasks(missing.size(), req_.quote_threads, [&](size_t i) {
    try {
      if (auto m = req_.build_manifest_ahead(missing[i]))
        built[i] = std::make_shared<const ResourceManifest>(std::move(*m));
    } catch (...) {
    }
  });
  for (size_t i = 0; i < missing.size(); ++i)
    if (built[i]) keep_pass_manifest(missing[i], built[i]);
}

std::shared_ptr<const ResourceManifest> PrefillPricer::find_pass_manifest(const ManifestRequest& mr) const {
  const auto it = pass_cache_.find(PassKey{mr.pos_begin, mr.rows, mr.context});
  if (it == pass_cache_.end()) return nullptr;
  for (const PassEntry& e : it->second)
    if (same_manifest_request(e.request, mr)) return e.manifest;
  return nullptr;
}

void PrefillPricer::keep_pass_manifest(const ManifestRequest& mr,
                                       const std::shared_ptr<const ResourceManifest>& built) const {
  if (built->refusal.empty() && !built->objects.empty() && !built->steps.empty())
    pass_cache_[PassKey{mr.pos_begin, mr.rows, mr.context}].push_back(PassEntry{mr, built});
}

std::shared_ptr<const ResourceManifest> PrefillPricer::cached_pass_manifest(const ManifestRequest& mr) const {
  if (auto kept = find_pass_manifest(mr)) return kept;
  auto built = std::make_shared<const ResourceManifest>(req_.build_manifest(mr));
  keep_pass_manifest(mr, built);
  return built;
}

}  // namespace flyx::plan
