// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/round_choice.h"

namespace flyx::plan {

size_t first_output_round(const std::vector<FirstOutputQuote>& quotes, size_t preferred, double first_output_weight,
                          double turn_ms) {
  if (!(first_output_weight > 0.0) || quotes.size() < 2) return preferred;
  const FirstOutputQuote& p = quotes[preferred];
  const auto ms = [&](const FirstOutputQuote& q) { return q.round.ms + turn_ms; };
  const double token_ms = ms(p) / std::max(1.0, p.round.tokens);
  const auto beyond_worth = [&](const FirstOutputQuote& q) { return ms(q) - token_ms * (q.round.tokens - 1.0); };
  size_t best = preferred;
  double least = 0.0;
  for (size_t i = 0; i < quotes.size(); ++i) {
    if (i == preferred) continue;
    const FirstOutputQuote& q = quotes[i];
    // By preferred rounds alone ms(p) / p.shows; after q, those in the share of cases it does not show it.
    const double sooner = (q.shows * ms(p) - ms(q) * p.shows) / p.shows;
    const double cost = std::max(0.0, beyond_worth(q) - beyond_worth(p)) - first_output_weight * sooner;
    if (cost < least) best = i, least = cost;
  }
  return best;
}

}  // namespace flyx::plan
