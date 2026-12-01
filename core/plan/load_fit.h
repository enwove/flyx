// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The load's cost fit (option cost_fit): an elastic load whose cold experts run on the CPU path, whose resident count
// no request boundary can move, takes the split and prompt pass rows its requests run fastest on, priced as the
// per-request plans price a request (core/plan/request_plan.h): its prompt passes' cold experts staged and exact host
// K/V read over the link, a pass's own time, and its decode rounds' cold experts at the CPU's dot rate
// (LinkModel::cold_cost), their exact positions past the GPU's part and hosted low-bit copies read over the link.  The
// experts-first fit leaves the session's copies in host memory at a long context and shortens the passes before it
// gives up an expert (Inkling-2-Mini NVFP4 at 262,144 on an RTX 5070 Ti: 110 experts, 256-row passes, 7 of 8 copies
// hosted, 1.16 GB a decode round over the link; at the server's default context 12 passes of 256 rows for a 2.9K
// prompt).
//
// The requests are unknown at load (the per-request plans choose by a request's expected length, which on the CPU
// path needs residency that moves).  The prior: a chat, a fresh prompt of `chat_prompt` rows growing in turns of
// `turn_rows` new rows and `outputs` tokens to `chat_end` (the per-request plans' own multi-turn test), and the long
// request, a fresh prompt filling the context and `outputs` tokens, weighed `long_weight` against the chat's 1 -
// long_weight.  The chat must not slow down (the owner's bar, against the load's own plan): its decode at most `decode`
// slower a token, its fresh prompt, its later turns' prompts and its longest round (the gaps' tail) at most `ttft`
// slower, as the model prices them beside the load's measured round (`round_ms`).  The incumbent stays unless the
// weighed time gains at least `min_gain`; within kJointTie of the cheapest, the most experts, then the narrower passes.
// Equal inputs give the same choice.
#pragma once

#include <vector>

#include "core/plan/joint_fit.h"
#include "core/plan/request_plan.h"

namespace flyx::plan {

struct LoadFitGuard {
  double decode = 0.01;    // the chat's ms a token at most this much worse (the owner's bar)
  double ttft = 0.05;      // its prompts and its longest round at most this much worse (the bar: TTFT and gap p95)
  int chat_prompt = 3072;  // the chat's fresh prompt
  int turn_rows = 1700;    // ... each later turn's new rows
  int chat_end = 16384;    // ... the length it grows to
  int outputs = 512;       // a turn's and the long request's outputs (the per-request plans' guess before any reply)
  double long_weight = 0.1;  // the long request's weight against the chat's (the prior)
  double min_gain = 0.02;  // the weighed time a candidate must save (SwitchPolicy::min_gain)
  double round_ms = 0;     // the load's measured plain round at a short context (0: the priced one alone)
};

struct LoadFitCandidate {
  PlanPoint point;  // experts, the session's placement (D, hosted copies, the frozen switch), the pass rows
  bool fits = false;
};

struct LoadFitPriced {
  RequestCost full;              // the long request
  double chat_ms = 0;            // the chat's turns, prompts and decode
  double fresh_prefill_ms = 0;   // its fresh prompt
  double turns_prefill_ms = 0;   // its later turns' prompts
  double chat_ms_per_token = 0;  // its decode, a token on average
  double last_ms_per_token = 0;  // its last turn's decode a token (the longest rounds)
  double weighed_ms = 0;         // (1 - long_weight) chat + long_weight full
  bool guarded = false;          // the chat's guard holds
};

// The candidate the load takes (index into `cands`; `incumbent` where none gains, -1 where its own does not fit).
// `ctx` the load's context; *priced (when given) the candidates' prices, one each.
int choose_load_fit(const JointShape& shape, const LinkModel& link, const std::vector<LoadFitCandidate>& cands,
                    int incumbent, int ctx, const LoadFitGuard& guard, std::vector<LoadFitPriced>* priced = nullptr);

}  // namespace flyx::plan
