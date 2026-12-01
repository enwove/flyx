// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The load's cost fit (option cost_fit): an elastic load whose cold experts run on the CPU path, whose resident count
// no request boundary can move, takes the split and prompt pass rows a request of the context's length runs fastest
// on, priced as the per-request plans price a request (core/plan/request_plan.h): its prompt passes' cold experts
// staged and exact host K/V read over the link, a pass's own time, and its decode rounds' cold experts at the CPU's dot
// rate (LinkModel::cold_cost) and its hosted low-bit copies scanned over the link.  The experts-first fit leaves the
// session's copies in host memory at a long context and shortens the passes before it gives up an expert (Inkling-2-Mini
// NVFP4 at 262,144 on an RTX 5070 Ti: 110 experts, 256-row passes, 7 of 8 copies hosted, 1.16 GB a decode round over
// the link); the request this prices is a fresh prompt filling the context and the expected outputs.
//
// A short request must not slow down (the owner's bar): a candidate is taken only where a short fresh request's
// decode is at most `decode` slower a token and its prompt at most `ttft` slower than on the load's own plan, both as
// the model prices them against the load's measured round (`round_ms`) and prompt.  The incumbent stays unless the
// full request gains at least `min_gain` of its time (the per-request plans' switch rule); within kJointTie of the
// cheapest the candidate with the most experts, then the narrower passes, wins.  Equal inputs give the same choice.
#pragma once

#include <vector>

#include "core/plan/joint_fit.h"
#include "core/plan/request_plan.h"

namespace flyx::plan {

struct LoadFitGuard {
  double decode = 0.01;     // a short request's ms a token at most this much worse (the owner's bar)
  double ttft = 0.05;       // its prompt at most this much worse (the RFC's guardrail, the owner's bar)
  int short_prompt = 4096;  // the short request's fresh prompt (the bar's short context)
  int outputs = 512;        // expected outputs of both requests (the per-request plans' guess before any reply)
  double min_gain = 0.02;   // the full request's time a candidate must save (SwitchPolicy::min_gain)
  double round_ms = 0;      // the load's measured plain round at a short context (0: the priced one alone)
};

struct LoadFitCandidate {
  PlanPoint point;  // experts, the session's placement (D, hosted copies, the frozen switch), the pass rows
  bool fits = false;
};

struct LoadFitPriced {
  RequestCost full, brief;      // the full-context request's and the short request's
  double brief_ms_per_token = 0;
  bool guarded = false;         // the short request's guard holds
};

// The candidate the load takes (index into `cands`; `incumbent` where none gains, -1 where nothing fits).  `ctx` the
// load's context; *priced (when given) the candidates' prices, one each.
int choose_load_fit(const JointShape& shape, const LinkModel& link, const std::vector<LoadFitCandidate>& cands,
                    int incumbent, int ctx, const LoadFitGuard& guard, std::vector<LoadFitPriced>* priced = nullptr);

}  // namespace flyx::plan
