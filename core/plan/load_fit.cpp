// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/load_fit.h"

#include <algorithm>
#include <limits>

namespace flyx::plan {

namespace {

RequestSpan span(int reused, int prompt_end, int outputs, int rows) {
  RequestSpan s;
  s.reused = std::max(0, reused);
  s.begin = std::max(s.reused + 1, prompt_end);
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
  const int chat_end = std::clamp(guard.chat_end, 1, ctx);
  const double w = std::clamp(guard.long_weight, 0.0, 1.0);
  for (int i = 0; i < n; ++i) {
    if (!cands[size_t(i)].fits) continue;
    const PlanPoint& pt = cands[size_t(i)].point;
    LoadFitPriced& c = p[size_t(i)];
    c.full = request_cost(shape, pt, span(0, full_prompt, outputs, pt.rows), link);
    // The chat: its fresh prompt, then turns of new rows on the reused history, each with its outputs.
    int reused = 0, prompt_end = std::min(guard.chat_prompt, chat_end), turns = 0;
    double decode = 0;
    while (prompt_end < chat_end || turns == 0) {
      const RequestCost t = request_cost(shape, pt, span(reused, prompt_end, outputs, pt.rows), link);
      (turns == 0 ? c.fresh_prefill_ms : c.turns_prefill_ms) += t.prefill_ms;
      decode += t.decode_ms;
      c.last_ms_per_token = t.decode_ms / outputs;
      reused = prompt_end + outputs;
      prompt_end = reused + std::max(1, guard.turn_rows);
      ++turns;
    }
    c.chat_ms_per_token = decode / (double(turns) * outputs);
    c.chat_ms = c.fresh_prefill_ms + c.turns_prefill_ms + decode;
    c.weighed_ms = (1.0 - w) * c.chat_ms + w * c.full.total();
  }
  const bool have_incumbent = incumbent >= 0 && incumbent < n && cands[size_t(incumbent)].fits;
  int chosen = have_incumbent ? incumbent : -1;
  if (have_incumbent) {
    const LoadFitPriced& inc = p[size_t(incumbent)];
    // The chat's measures: its decode against the load's measured round (where known: the priced part of a round is
    // its link and CPU reads alone), its prompts against the priced ones (their rows' own compute is the same at every
    // candidate and left out, so the share is the stricter).
    const double base = guard.round_ms > 0 ? std::max(guard.round_ms, inc.chat_ms_per_token) : inc.chat_ms_per_token;
    const double last_base = guard.round_ms > 0 ? std::max(guard.round_ms, inc.last_ms_per_token) : inc.last_ms_per_token;
    for (int i = 0; i < n; ++i) {
      if (!cands[size_t(i)].fits) continue;
      LoadFitPriced& c = p[size_t(i)];
      c.guarded = i == incumbent ||
                  (c.chat_ms_per_token - inc.chat_ms_per_token <= guard.decode * base &&
                   c.last_ms_per_token - inc.last_ms_per_token <= guard.ttft * last_base &&
                   c.fresh_prefill_ms - inc.fresh_prefill_ms <= guard.ttft * inc.fresh_prefill_ms &&
                   c.turns_prefill_ms - inc.turns_prefill_ms <= guard.ttft * inc.turns_prefill_ms);
    }
    double least = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i)
      if (cands[size_t(i)].fits && p[size_t(i)].guarded) least = std::min(least, p[size_t(i)].weighed_ms);
    if (least < inc.weighed_ms * (1.0 - guard.min_gain)) {
      // Within the tie of the cheapest: the most experts, then the narrower passes.
      chosen = -1;
      for (int i = 0; i < n; ++i) {
        const LoadFitCandidate& c = cands[size_t(i)];
        if (!c.fits || !p[size_t(i)].guarded || p[size_t(i)].weighed_ms > least * (1.0 + kJointTie)) continue;
        if (chosen < 0) {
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
