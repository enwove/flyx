// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The rounds' prices (core/exec/round_prices.h): none before they are priced, a tree's trunk from its drafter's block,
// and, once they are in, the order the learned costs keep: a wider chain over the next narrower one, a tree over its
// drafter's widest chain no wider than its trunk, a lookup round over one of fewer drafts.
#include "core/exec/round_prices.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

// Plain decoding, drafter 0's chains of 3 and 7 and its tree of 11, drafter 1's chain of 5; lookups of 3 and 15.
plan::Plans two_drafters() {
  plan::Plans p;
  p.widths = {0, 3, 7, 11, 5};
  p.drafters = {-1, 0, 0, 0, 1};
  p.drafter_trees = {false, false, false, true, false};
  p.rounds.assign(p.widths.size(), nullptr);
  p.given_widths = {3, 15};
  p.given.assign(p.given_widths.size(), nullptr);
  return p;
}

void check_begin() {
  const plan::Plans p = two_drafters();
  exec::RoundPrices r;
  r.begin(p, /*block_drafts=*/{7, 0}, /*context=*/64);
  check(r.ms.size() == 5 && r.timed.size() == 5 && r.at == 64 && r.lookup_ms.empty(),
        "one stand-in a round, at the context given");
  check(!r.complete(p) && r.first_timed_ms() == 0.0, "nothing priced yet");
  check(r.trunks == std::vector<int>({0, 0, 0, 7, 0}), "the tree's trunk is its drafter's block, a chain has none");
  r.begin(p, {0, 0}, 64);
  check(r.trunks[3] == 11, "a drafter without a block: the trunk may be as wide as the tree");
  r.begin(p, {15, 0}, 64);
  check(r.trunks[3] == 11, "a block wider than the tree: the trunk stops at the tree");
}

void check_finish() {
  const plan::Plans p = two_drafters();
  exec::RoundPrices r;
  r.begin(p, {7, 0}, 64);
  // Equations can price a wider round as its narrower one.
  r.ms = {10.0, 12.0, 12.0, 11.0, 12.0};
  r.timed.assign(5, true);
  r.lookup_ms = {11.0, 11.0};
  exec::RoundPrices timed;
  timed.begin(p, {7, 0}, 64);
  timed.ms = r.ms;
  timed.timed = r.timed;
  timed.lookup_ms = r.lookup_ms;

  r.finish(p, /*strict=*/true, /*learns=*/true);
  check(r.chosen && r.complete(p) && r.first_timed_ms() == 10.0, "every round priced");
  check(r.round_costs.learns() && r.lookup_costs.learns(), "the costs learn");
  check(r.ms[1] == 12.0 && r.ms[2] > r.ms[1] && r.ms[3] > r.ms[2] && r.ms[4] == 12.0,
        "strict: the chain of 7 over that of 3, the tree over the chain of 7; the other drafter's as priced");
  check(r.lookup_ms[1] > r.lookup_ms[0], "strict: the wider lookup round costs more");
  check(r.round_costs.size() == 5 && r.lookup_costs.size() == 2 && r.round_costs.cost(2, 64) == r.ms[2],
        "the learned costs start from the prices");

  timed.finish(p, /*strict=*/false, /*learns=*/true);
  check(timed.ms[2] == 12.0 && timed.ms[3] == 11.0 && timed.lookup_ms[1] == 11.0, "timed prices stay as timed");
  check(timed.round_costs.cost(3, 64) >= timed.round_costs.cost(2, 64), "the learned costs keep the tree over its chain");
  for (int k = 0; k < 50; ++k) timed.round_costs.observe(0, 64, 20.0);
  check(timed.round_costs.cost(1, 64) > timed.round_costs.cost(0, 64) &&
            timed.round_costs.cost(4, 64) > timed.round_costs.cost(0, 64),
        "  and each drafter's narrowest chain over plain decoding, once that is read dearer than priced");
  timed.finish(p, /*strict=*/false, /*learns=*/false);
  check(!timed.round_costs.observe(3, 64, 20.0) && !timed.lookup_costs.observe(0, 64, 20.0) &&
            timed.round_costs.cost(3, 64) == 11.0,
        "told not to learn, the costs are the prices");

  r.clear();
  check(!r.complete(p) && r.first_timed_ms() == 0.0, "cleared: no round has a price");
}

void check_nothing_to_choose() {
  plan::Plans plain;
  plain.widths = {0};
  plain.drafters = {-1};
  plain.drafter_trees = {false};
  plain.rounds = {nullptr};
  exec::RoundPrices r;
  r.begin(plain, {}, 0);
  check(r.complete(plain), "plain decoding alone needs no price");
  r.finish(plain, false, true);
  check(!r.chosen && !r.round_costs.learns(), "... and nothing is learned for it");
  plain.given_widths = {3};
  plain.given = {nullptr};
  check(!r.complete(plain), "lookup rounds beside it are a choice");
}

}  // namespace

int main() {
  check_begin();
  check_finish();
  check_nothing_to_choose();
  return flyx::test::finish("round_prices_test");
}
