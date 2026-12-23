// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::DraftLayoutRental (core/plan/draft_layout.h): when decoding moves the drafters' weights to their other layout.
// Pure CPU:
//   * no move while the current layout leads or ties;
//   * a move once the time lost against the other layout reaches the move's cost, not before; the loss starts over
//     after it;
//   * a call where the other layout no longer leads forgets the loss.
#include <cmath>
#include <string>

#include "core/plan/draft_layout.h"
#include "tests/common/check.h"

using flyx::plan::DraftLayoutRental;
using flyx::test::check;

namespace {

void stays_while_current_leads() {
  DraftLayoutRental r;
  check(!r.leave(1000.0, 0.10, 0.10, 1.0) && !r.leave(1000.0, 0.10, 0.05, 1.0) && r.lost_ms() == 0.0,
        "current layout as fast or faster: no move, nothing lost");
}

void moves_when_the_loss_pays_for_it() {
  // 10 against 20 tokens a ms: 0.05 ms lost a token; a move of 100 ms pays after 2,000 tokens.
  DraftLayoutRental r;
  const double current = 10.0, other = 20.0, move = 100.0;
  const bool stayed = !r.leave(1000.0, current, other, move);
  check(stayed && std::fabs(r.lost_ms() - 50.0) < 1e-9,
        "half the move's cost lost: stay (" + std::to_string(r.lost_ms()) + " ms)");
  check(r.leave(1000.0, current, other, move) && r.lost_ms() == 0.0,
        "the move's cost lost: move, the loss starts over");
}

void forgets_when_the_other_stops_leading() {
  DraftLayoutRental r;
  check(!r.leave(1500.0, 10.0, 20.0, 100.0) && r.lost_ms() > 0.0, "the other layout leads: the loss grows");
  check(!r.leave(10.0, 10.0, 8.0, 100.0) && r.lost_ms() == 0.0,
        "the current layout leads again: the loss is forgotten");
  check(!r.leave(1500.0, 10.0, 20.0, 100.0), "the loss counted again from nothing: no move yet");
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  stays_while_current_leads();
  moves_when_the_loss_pays_for_it();
  forgets_when_the_other_stops_leading();
  return flyx::test::finish("draft_layout_test");
}
