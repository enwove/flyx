// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the lowered rounds cost, as the load priced them and as the rounds read since taught (core/speculation).
#pragma once

#include <vector>

#include "core/plan/plans.h"
#include "core/speculation/controller.h"
#include "core/speculation/round_costs.h"
#include "core/speculation/tree_calibration.h"

namespace flyx::exec {

// Index i is round plan i of plan::Plans (lookup_ms: given plan i).  A load fills it in three steps: begin(), then
// ms/timed/lookup_ms priced by a timing or by the planner's equations, then finish().  A move to another decode layout
// prices ms and lookup_ms again and finishes them, beside generations on any thread: those read the costs in
// round_costs and lookup_costs, never the vectors.
struct RoundPrices {
  std::vector<double> ms;            // a round's cost at a context of `at` tokens
  std::vector<bool> timed;           // whether it was priced (not begin()'s 1.0 stand-in)
  std::vector<double> lookup_ms;     // a lookup round's
  int at = 0;
  // A tree round's longest trunk: the most of its first drafts that can be the chain one pass of its drafter's block
  // makes; 0 for a chain.  A calibrated tree's own trunk is as long as its best-first order reaches down its chain
  // (ops/draft/ref.h best_first_tree), the rows its round result starts its drafts with (tree_chain_rows).
  std::vector<int> trunks;
  // The costs choose among the rounds: more than one plan, or lookup rounds.
  bool chosen = false;

  // Shared by the engine's sessions, which learn into them through a const Engine; each locks itself.
  mutable SharedTokens tokens;
  mutable TreeCalibration trees;
  mutable RoundCosts round_costs, lookup_costs;

  // The rounds of `plans`, none priced yet.  block_drafts[d]: the drafts one pass of drafter d's block makes
  // (Model::block_drafts; 0: as many as the tree is wide).
  void begin(const plan::Plans& plans, const std::vector<int>& block_drafts, int context);
  // The prices are in: the costs the controller chooses by start from them.  A drafter's wider chain costs no less
  // than its next narrower one, its narrowest no less than plain decoding, a tree no less than its drafter's widest
  // chain no wider than its trunk, a lookup round of more drafts no less than one of fewer.  strict: they cost more
  // (equations can price two of them alike).
  // learns: the costs learn from the rounds read (RoundCosts::reset); they do only where they choose among rounds.
  void finish(const plan::Plans& plans, bool strict, bool learns);
  // No round priced.
  void clear();
  // Whether every round of `plans` the chooser may pick has a price; one round and no lookup needs none.
  bool complete(const plan::Plans& plans) const;
  // The first round's (plain decoding's where there is one) timed cost; 0 where it has none.
  double first_timed_ms() const { return !ms.empty() && !timed.empty() && timed[0] && ms[0] > 0.0 ? ms[0] : 0.0; }
};

}  // namespace flyx::exec
