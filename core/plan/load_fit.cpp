// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/load_fit.h"

#include <algorithm>
#include <limits>

namespace flyx::plan {

namespace {

RequestSpan fresh(int prompt, int outputs, int rows) {
  RequestSpan s;
  s.reused = 0;
  s.begin = std::max(1, prompt);
  s.end = s.begin + std::max(0, outputs);
  s.chunk = std::max(1, rows);
  return s;
}

}  // namespace

int choose_load_fit(const JointShape& shape, const LinkModel& link, const std::vector<LoadFitCandidate>& cands,
                    int incumbent, int ctx, const LoadFitGuard& guard, std::vector<LoadFitPriced>* priced) {
  const int n = int(cands.size());
  std::vector<LoadFitPriced> p(size_t(std::max(0, n)));
  const int outputs = std::max(1, std::min(guard.outputs, std::max(1, ctx / 2)));
  const int full_prompt = std::max(1, ctx - outputs);
  const int brief_prompt = std::clamp(guard.short_prompt, 1, full_prompt);
  for (int i = 0; i < n; ++i) {
    if (!cands[size_t(i)].fits) continue;
    const PlanPoint& pt = cands[size_t(i)].point;
    p[size_t(i)].full = request_cost(shape, pt, fresh(full_prompt, outputs, pt.rows), link);
    p[size_t(i)].brief = request_cost(shape, pt, fresh(brief_prompt, outputs, pt.rows), link);
    p[size_t(i)].brief_ms_per_token = p[size_t(i)].brief.decode_ms / outputs;
  }
  const bool have_incumbent = incumbent >= 0 && incumbent < n && cands[size_t(incumbent)].fits;
  int chosen = have_incumbent ? incumbent : -1;
  if (have_incumbent) {
    const LoadFitPriced& inc = p[size_t(incumbent)];
    // The short request's measures: its decode against the load's measured round (where known: the priced part of a
    // round is its link and CPU reads alone), its prompt against the priced one (its rows' own compute is the same at
    // every candidate and left out, so the share is the stricter).
    const double decode_base = guard.round_ms > 0 ? std::max(guard.round_ms, inc.brief_ms_per_token) : inc.brief_ms_per_token;
    for (int i = 0; i < n; ++i) {
      if (!cands[size_t(i)].fits) continue;
      LoadFitPriced& c = p[size_t(i)];
      c.guarded = i == incumbent ||
                  (c.brief_ms_per_token - inc.brief_ms_per_token <= guard.decode * decode_base &&
                   c.brief.prefill_ms - inc.brief.prefill_ms <= guard.ttft * inc.brief.prefill_ms);
    }
    double least = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i)
      if (cands[size_t(i)].fits && p[size_t(i)].guarded) least = std::min(least, p[size_t(i)].full.total());
    const double now = inc.full.total();
    if (least < now * (1.0 - guard.min_gain)) {
      // Within the tie of the cheapest: the most experts, then the narrower passes (the order the candidates come in
      // otherwise).
      for (int i = 0; i < n; ++i) {
        const LoadFitCandidate& c = cands[size_t(i)];
        if (!c.fits || !p[size_t(i)].guarded || p[size_t(i)].full.total() > least * (1.0 + kJointTie)) continue;
        if (chosen == incumbent) {
          chosen = i;
          continue;
        }
        const PlanPoint& a = c.point;
        const PlanPoint& b = cands[size_t(chosen)].point;
        if (a.experts > b.experts || (a.experts == b.experts && a.rows < b.rows)) chosen = i;
      }
    }
  }
  if (priced) *priced = std::move(p);
  return chosen;
}

}  // namespace flyx::plan
