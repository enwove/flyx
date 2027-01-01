// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/in_flight.h"

namespace flyx::plan {

static_assert(FLYX_MAX_IN_FLIGHT == 2, "in_flight_choice prices one round behind one");

InFlightChoice in_flight_choice(const LaunchState& at, const InFlightTimes& times) {
  InFlightChoice c;
  if (at.masks_every_round || at.measure_lookup) return c;
  const double turn = times.turn_among(at.host_turn_ms);
  const double round = at.behind.ms;
  c.gain_ms = std::min(turn, round);
  c.late_ms = times.late_share * round;
  const double due = lookup_pays(at.lookup, at.behind) ? at.lookup_chance : 0.0;
  if (due > 0.0) c.loss_ms = std::max(round, turn) - at.behind.tokens * (at.lookup.ms + turn) / at.lookup.tokens;
  c.waste_ms = at.ahead_ends * std::max(0.0, round - turn);
  const double goes_on = due * c.loss_ms - (1.0 - due) * c.gain_ms;  // where the round ahead neither shows nor ends
  if (!at.first_output_shown) c.first_ms = at.ahead_shows * c.late_ms + (1.0 - at.ahead_shows) * goes_on;
  c.whole_ms = c.waste_ms + (1.0 - at.ahead_ends) * goes_on;
  c.cost_ms = at.objective.cost_ms(c.first_ms, c.whole_ms - c.first_ms) - at.in_step_weight * c.gain_ms;
  c.limit = c.cost_ms < 0.0 ? FLYX_MAX_IN_FLIGHT : 1;
  return c;
}

}  // namespace flyx::plan
