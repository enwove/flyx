// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::choose (core/plan/choose.h): lowest total price wins (first index on
// ties, deterministic). Unpriceable, negative, or non-finite totals are
// skipped; -1 where nothing is priceable. Zero allocation, bounded steps.
#include <limits>
#include <span>
#include <vector>

#include "core/plan/choose.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

plan::PricedCandidate priced(double ms, int experts = 0, bool ok = true) {
  plan::OffloadPlan p;
  p.experts_per_layer = experts;
  return plan::PricedCandidate{p, ms, ok};
}

void lowest_wins() {
  const std::vector<plan::PricedCandidate> cs = {priced(9.0, 8), priced(4.0, 4), priced(7.0, 0)};
  check(plan::choose(cs) == 1, "lowest total price wins");
  // Ties: first index (deterministic).
  const std::vector<plan::PricedCandidate> tie = {priced(4.0, 8), priced(4.0, 4)};
  check(plan::choose(tie) == 0, "ties take the first index");
}

void unpriceable_skipped() {
  const std::vector<plan::PricedCandidate> cs = {priced(0.0, 8, false), priced(4.0, 4), priced(9.0, 0)};
  check(plan::choose(cs) == 1, "unpriceable candidates are skipped");
  const std::vector<plan::PricedCandidate> none = {priced(0.0, 8, false), priced(1.0, 4, false)};
  check(plan::choose(none) == -1, "nothing priceable refuses with -1");
  const std::vector<plan::PricedCandidate> bad = {priced(std::numeric_limits<double>::quiet_NaN(), 8),
                                                 priced(std::numeric_limits<double>::infinity(), 4),
                                                 priced(-1.0, 0), priced(3.0, 2)};
  check(plan::choose(bad) == 3, "NaN, infinite, and negative totals are skipped");
  const std::vector<plan::PricedCandidate> empty;
  check(plan::choose(std::span<const plan::PricedCandidate>(empty)) == -1, "empty refuses with -1");
}

}  // namespace

int main() {
  lowest_wins();
  unpriceable_skipped();
  return flyx::test::finish("choose_test");
}
