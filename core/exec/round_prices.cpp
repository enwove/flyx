// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/round_prices.h"

#include <algorithm>

namespace flyx::exec {
namespace {

constexpr double kStrictStepMs = 0.05;

// RoundCosts::reset's `narrower`: a drafter's chain round, its next narrower chain; a tree round (trunks[i] > 0), its
// drafter's widest chain no wider than its trunk (the chain its trunk drafts as one pass of the drafter drafts it, in
// fewer rows, and no tree to draft); -1 for plain decoding and where there is none.  Not a chain as wide as the tree:
// past the trunk a chain is the drafter's block stretched (DFlash2's 15), which drafts more than the tree's pass does,
// and a tree held to that chain's price was priced above what its own rounds took, and lost its rounds to narrower
// trees.
std::vector<int> narrower_rounds(const plan::Plans& p, const std::vector<int>& trunks) {
  std::vector<int> narrower(p.widths.size(), -1);
  for (size_t i = 0; i < p.widths.size(); ++i) {
    const int d = p.drafters[i];
    if (d < 0) continue;
    const bool tree = p.drafter_trees[i];
    const int most = tree && i < trunks.size() && trunks[i] > 0 ? std::min(trunks[i], p.widths[i]) : p.widths[i];
    for (size_t j = 0; j < p.widths.size(); ++j)
      if (p.drafters[j] == d && !p.drafter_trees[j] && (tree ? p.widths[j] <= most : p.widths[j] < p.widths[i]) &&
          (narrower[i] < 0 || p.widths[j] > p.widths[size_t(narrower[i])]))
        narrower[i] = int(j);
  }
  return narrower;
}

// Each price above that of the round before it (before[i], -1: none), in order.
void make_strict(std::vector<double>* ms, const std::vector<int>& before) {
  for (size_t i = 0; i < ms->size(); ++i)
    if (before[i] >= 0 && (*ms)[i] <= (*ms)[size_t(before[i])]) (*ms)[i] = (*ms)[size_t(before[i])] + kStrictStepMs;
}

}  // namespace

void RoundPrices::begin(const plan::Plans& plans, const std::vector<int>& block_drafts, int context) {
  const size_t n = plans.widths.size();
  ms.assign(n, 1.0);
  timed.assign(n, false);
  ms_per_token.assign(n, 0.0);
  lookup_ms.clear();
  at = context;
  trunks.assign(n, 0);
  for (size_t i = 0; i < n; ++i) {
    if (!plans.drafter_trees[i]) continue;
    const int chain = block_drafts[size_t(plans.drafters[i])];
    trunks[i] = std::min(plans.widths[i], chain > 0 ? chain : plans.widths[i]);
  }
  tokens.resize(n);
  trees.resize(int(block_drafts.size()));
}

void RoundPrices::finish(const plan::Plans& plans, bool strict) {
  chosen = plans.widths.size() > 1 || !plans.given.empty();
  const std::vector<int> narrower = narrower_rounds(plans, trunks);
  std::vector<int> lookup_narrower(lookup_ms.size(), -1);
  for (size_t k = 1; k < lookup_narrower.size(); ++k) lookup_narrower[k] = int(k - 1);
  if (strict) {
    make_strict(&ms, narrower);
    make_strict(&lookup_ms, lookup_narrower);
  }
  round_costs.reset(ms, &ms_per_token, at, &narrower);
  lookup_costs.reset(lookup_ms, nullptr, at, &lookup_narrower);
}

void RoundPrices::clear() {
  ms.clear();
  timed.clear();
}

bool RoundPrices::complete(const plan::Plans& plans) const {
  if (plans.widths.size() <= 1 && plans.given.empty()) return true;
  return chosen && timed.size() == plans.widths.size() &&
         std::all_of(timed.begin(), timed.end(), [](bool t) { return t; });
}

}  // namespace flyx::exec
