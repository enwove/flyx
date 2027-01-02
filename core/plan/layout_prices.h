// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a decode layout's rounds cost and give: the rounds a load chooses from, each priced on the layout, and the
// tokens a millisecond of the best of them.
#pragma once

#include <span>
#include <vector>

#include "core/plan/layout_times.h"
#include "core/plan/plan_request.h"

namespace flyx::plan {

// One of the rounds a load chooses from (Plans' widths and drafters).
struct LayoutRoundPlan {
  int width = 0;            // the drafts it verifies (0: plain decoding)
  int drafter = -1;         // the drafter that drafts them (-1: none)
  bool sequential = false;  // that drafter drafts a token a step (an MTP), not a block a pass
  bool draft_tree = false;  // its drafts are a tree
  // The tokens a chain of `width` drafts of `drafter` gives by the acceptance the load's sessions saw
  // (SpecController::layout_tokens; 1 with no drafter).
  double tokens = 1.0;
};

// What every decode layout of a load is priced and rated with (price_layout_rounds, layout_rate): the rounds the load
// chooses from, and what it knows of the model and the machine (Engine::layout_rounds).
struct LayoutRounds {
  std::vector<LayoutRoundPlan> plans;
  std::vector<int> lookup_widths;  // the drafts of the rounds that verify drafts looked up in the text
  // The rows of kept taps one read of a drafter's waiting context weights serves (WorkBatch::context_read_rows); 0:
  // every round reads them.
  int context_read_rows = 0;
  // The bytes a draft step reads as the model's description states them, for a manifest that states no drafter's
  // weights (a MoE MTP's expert layer the target's description holds).
  double described_drafter_bytes = 0.0;
  // DecodeRoundModel's, the same for every layout of the load.  `speeds` is never null.
  EstimateWorkForStepFn estimate;
  const ExpertHeatTable* heat = nullptr;
  const HardwareSpeeds* speeds = nullptr;
  const std::vector<DenseCpuFit>* dense_cpu = nullptr;
  const interfaces::ModuleNode* model_tree = nullptr;
  double index_scan_ms = 0.0;
};

// The priors a drafter's steps are priced by (price_layout_rounds).  The chooser's costs start from the prices they
// give, and the clock then corrects each round's (RoundCosts); a layout's rate (layout_rate) and a decoded token's
// price (decoded_token_price) read the prices as they are.
//
// Of a sequential drafter's weights, what one of its steps reads where its routed experts are among its parts: its
// attention and about top_k of its experts.  A drafter whose experts are a layer of their own reads its parts whole,
// the experts a step touches priced beside them (DrafterReadPrice::experts_ms).
inline constexpr double kSequentialDraftStepShare = 0.12;
// What a draft step reads at the least, so that a drafter the manifest states few or no weights for is not priced as
// free.
inline constexpr double kLeastDraftStepBytes = double(8ull << 20);
// The kernel launches of a draft step, each at the device's launch overhead: what a step costs past its reads.
inline constexpr double kDraftStepLaunches = 12.0;
// What each draft adds to a block drafter's pass, as a share of the pass read from device memory: a block is one pass
// over the drafter's weights however many drafts it gives, and a draft more is a row more through it.
inline constexpr double kBlockDraftRowShare = 0.04;
// The least a round is priced at, and the price of a round nothing prices (no manifest, step work or measured rates):
// the rates divide by a round's price.
inline constexpr double kLeastRoundMs = 0.05;
// The device's memory rate and launch overhead at the least, where the probe measured less or none: a draft step's
// price divides by the one and multiplies the other.
inline constexpr double kLeastDeviceReadBytesPerMs = 50.0e6;
inline constexpr double kLeastLaunchMs = 0.002;

// Decode layout `decode_plan`'s round prices at a context of `context` tokens.  A round costs the target's share
// (price_decode_round over the layout's placement, for the rows it verifies: its drafts and one more) and the
// drafters' reads where the layout keeps their weights (price_drafter_reads): the parts their context step reads in
// every round, those whose step may wait once in `context_read_rows` rows of a round no drafter drafts; in a drafted
// round each step of a sequential drafter with the experts of its own it touches, or one pass of a block drafter and a
// share of it for each draft.  A round that verified none of a block (stop_ms): the target's share of one row, and the
// same reads of the drafters.  A plan that drafts no block (plain decoding, a sequential drafter's, a tree) has no such
// round, and its stop_ms is its ms.  `manifest`: priced where `decode_plan` carries none, every object then on the
// device.
// `cache_layers`: the layers whose rounds bring the experts they miss to the device (DecodeRoundModel::cache_layers).
// `sessions` decoding together: each price is then the wall time of a round of every one of them (each its own round
// of the plan's rows, as many as a launch of FLYX_MAX_ROWS rows holds together where the layout's rounds share one:
// rounds_share_launch), so the tokens a millisecond of the layout are `sessions` times its rounds'.
LayoutRoundPrices price_layout_rounds(const LayoutRounds& rounds, const UnifiedPlan& decode_plan,
                                      const interfaces::ResourceManifest& manifest, int context,
                                      const std::vector<int>& cache_layers, int sessions = 1);

// The tokens a millisecond of the best round of a layout of round prices `prices` (price_layout_rounds of `rounds`):
// plain decoding's one token, a chain's LayoutRoundPlan::tokens; a tree is rated as none.  0 where none is rated.
double layout_chain(const LayoutRounds& rounds, const LayoutRoundPrices& prices);
// The tokens a millisecond that layout decodes `mix` at (mixed_rate): its rounds at their prices, or at the best of its
// rounds (layout_chain) where that is less.  `prices` priced for `sessions` decoding
// together: the tokens of all of them.
double layout_rate(const LayoutRounds& rounds, const LayoutRoundPrices& prices, const DecodedMix& mix,
                   int sessions = 1);

// What a decoded token costs on a decode layout whose round plans cost `round_ms` each and give `round_tokens` tokens
// each (plain decoding's round one; a drafter's chain the tokens its acceptance expects; 0: a round not rated): the
// speculation chooser runs the round that gives the most tokens a millisecond, `round` (-1, and 0 ms: none rated).
struct DecodedTokenPrice {
  double ms = 0.0;
  int round = -1;
};
inline DecodedTokenPrice decoded_token_price(std::span<const double> round_ms, std::span<const double> round_tokens) {
  DecodedTokenPrice p;
  double best = 0.0;
  for (size_t i = 0; i < round_ms.size() && i < round_tokens.size(); ++i) {
    if (!(round_ms[i] > 0.0) || !(round_tokens[i] > 0.0) || round_tokens[i] / round_ms[i] <= best) continue;
    best = round_tokens[i] / round_ms[i];
    p = {round_ms[i] / round_tokens[i], int(i)};
  }
  return p;
}
// The tokens each of `rounds.plans` gives, as decoded_token_price takes them (LayoutRoundPlan::tokens; a tree is not
// rated: 0); none where no plan drafts.
std::vector<double> layout_round_tokens(const LayoutRounds& rounds);
// What a decoded token costs on `layout`.  Where no round plan drafts, the round the solve prices (exec_ms).  A
// drafter's rounds run at the width the speculation chooser picks and give more than a token each, where the solve
// prices one round at the expected width (WorkBatch::round_width's verify rows and draft steps): the round plans priced
// as the chooser starts from them (price_layout_rounds at `context` tokens) over layout_round_tokens
// (decoded_token_price).  On the layout's residents, without the expert cache: a cache layer without heat is priced
// blind to how many experts it holds (cache_serves), and what the room for prompt passes costs is the residents it
// takes.
DecodedTokenPrice layout_token_price(const LayoutRounds& rounds, std::span<const double> tokens,
                                     const UnifiedPlan& layout, int context);

}  // namespace flyx::plan
