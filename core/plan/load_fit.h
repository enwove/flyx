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
// A round's attention is priced where the load measured it (AttentionCost: the backend's measure_attention): a row
// below the candidate's AUTO switch reads every key exactly, one at it or past it through the low-bit copy, whose
// scan and refinement cost a short conversation more than exact attention does (an RTX 5070 Ti, Inkling-2-Mini, a 4K
// prompt: 1.7 ms a round of 10) and save a long one some.  A switch that follows the split (cost_switch) puts it where
// the candidate's exact K/V stops fitting the GPU, the candidate's own.
//
// The requests are unknown at load (the per-request plans choose by a request's expected length, which on the CPU
// path needs residency that moves).  The prior: a chat, a fresh prompt of `chat_prompt` rows growing in turns of
// `turn_rows` new rows and `outputs` tokens to `chat_end` (the per-request plans' own multi-turn test), and the long
// request, a fresh prompt filling the context and `outputs` tokens, weighed `long_weight` against the chat's 1 -
// long_weight.  The chat must not slow down (the owner's bar, against the load's own plan, today's): every turn's
// decode at most `decode` slower a token (its first, its mean and its last: the fresh request's, the conversation's and
// the longest rounds', the gaps' tail), its fresh prompt and its later turns' prompts at most `ttft` slower, as the
// model prices them beside the load's measured round (`round_ms`).  Its cold experts are priced for the guard at the
// most of the placement's routing profile and uniform routing: the profile ranks the experts by text the user's need
// not resemble (the server's wikitext chat routed 3x the cold pairs a round the town prompt did on the same placement,
// slightly more than uniform routing), so a guard at the profile alone let decode fall 22%.  The incumbent stays
// unless the weighed time gains at least `min_gain`; within kJointTie of the cheapest, the most experts, then the
// narrower passes.  Equal inputs give the same choice.
#pragma once

#include <vector>

#include "core/plan/joint_fit.h"
#include "core/plan/request_plan.h"

namespace flyx::plan {

// A decode round's attention by depth, measured on the open model (flyx_backend_api::measure_attention): exact and
// through the copy, piecewise linear between the depths measured and along the last segment past them (attention
// grows linearly in the keys it reads).  Fewer than two depths: not priced (the link's reads alone, as before).
struct AttentionCost {
  std::vector<int> depths;  // ascending
  std::vector<double> exact_ms, strata_ms;
  bool priced() const;
  double at(double depth, bool copy) const;
  // The rounds at positions [from, to): each exact below `strata_from`, through the copy from it on, summed.
  double rounds(int from, int to, int strata_from) const;
  // The first depth measured at which the copy reads faster than exact attention (from there on, as measured;
  // INT32_MAX: none): a switch past it gives rows exact attention that the copy would serve faster.
  int copy_pays_from() const;
};

struct LoadFitGuard {
  double decode = 0.01;    // the chat's ms a token at most this much worse (the owner's bar)
  double ttft = 0.05;      // its prompts and its longest round at most this much worse (the bar: TTFT and gap p95)
  int chat_prompt = 3072;  // the chat's fresh prompt
  int turn_rows = 1700;    // ... each later turn's new rows
  int chat_end = 16384;    // ... the length it grows to
  int outputs = 512;       // a turn's and the long request's outputs (the per-request plans' guess before any reply)
  double long_weight = 0.1;  // the long request's weight against the chat's (the prior)
  double min_gain = 0.02;  // the weighed time a candidate must save (SwitchPolicy::min_gain)
  double round_ms = 0;     // the load's measured plain round (0: the priced one alone)
  int round_at = 0;        // ... at this many positions
  // A decode round's rows: plain decoding's 1; a drafter's or prompt lookup's verify rounds more, each touching cold
  // experts of its own (a DSpark load at --ctx max on an RTX 5070 Ti took one expert fewer priced at one row, and its
  // fresh requests decoded 14% slower): priced at the widest round the load runs, a token a round (the stricter).
  int round_rows = 1;
};

struct LoadFitCandidate {
  PlanPoint point;  // experts, the session's placement (D, hosted copies, its switch), the pass rows
  bool fits = false;
};

struct LoadFitPriced {
  RequestCost full;              // the long request (its decode's attention in decode_ms)
  double chat_ms = 0;            // the chat's turns, prompts and decode
  double fresh_prefill_ms = 0;   // its fresh prompt
  double turns_prefill_ms = 0;   // its later turns' prompts
  double chat_ms_per_token = 0;  // its decode, a token on average
  double first_ms_per_token = 0;  // its first turn's (the fresh request's) decode a token
  double last_ms_per_token = 0;  // its last turn's decode a token (the longest rounds)
  // The same three with the cold experts at uniform routing's (the guard's most of the two)
  double chat_uniform = 0, first_uniform = 0, last_uniform = 0;
  double weighed_ms = 0;  // (1 - long_weight) chat + long_weight full
  bool guarded = false;   // the chat's guard holds
};

// The candidate the load takes (index into `cands`; `incumbent` where none gains, -1 where its own does not fit).
// `ctx` the load's context; `attention` the measured attention (unpriced where empty); *priced (when given) the
// candidates' prices, one each.
int choose_load_fit(const MemorySizeCalculator& shape, const LinkModel& link, const std::vector<LoadFitCandidate>& cands,
                    int incumbent, int ctx, const LoadFitGuard& guard, std::vector<LoadFitPriced>* priced = nullptr,
                    const AttentionCost& attention = {});

}  // namespace flyx::plan
