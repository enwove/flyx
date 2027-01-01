// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How many rounds of a reply are in flight at once.
#pragma once

#include "core/plan/reply_objective.h"
#include "core/plan/round_choice.h"

namespace flyx::plan {

// A reply's facts where it may launch a round behind the one it has in flight.
struct LaunchState {
  bool measure_lookup = false;      // time a verified copy with no other launch in flight
  bool masks_every_round = false;   // GenerateRequest::grammar_reference: every round's first token is masked
  bool first_output_shown = false;  // the client has been shown the reply's first output
  bool decode_ring = false;         // the decode layout carries a dense ring (exec::PlanAllocator::decode_ring)
  ReplyObjective objective;
  double host_turn_ms = 0.0;    // among other sessions' rounds: the scheduler's turn (HostTurn::ms; 0: none timed)
  double in_step_weight = 0.0;  // ... the ms weights of the other sessions whose rounds go out in step with it
  RoundQuote behind;            // the round it would launch behind
  bool drafter_runs = false;    // ... a drafter drafts it
  RoundQuote lookup;            // the lookup round that may be due once the round ahead is read
  double lookup_chance = 0.0;   // the chance it is
  double ahead_shows = 0.0;     // the chance the round ahead shows the first output (FirstOutputWait::shown_by)
  double ahead_ends = 0.0;      // the chance it gives the reply's last token (its length)
};
// What launching behind a round was measured to do (UnifiedPlanner::in_flight_times).
struct InFlightTimes {
  double turn_ms = 0.0;     // the host's time from a read to the next launch (0: none timed)
  double late_share = 0.0;  // how long the launch held back the read of the round ahead, past that round's end, as a
                            // share of the launched round's price
  // The turn of a reply whose rounds go out among other sessions': the scheduler's (HostTurn::ms), where it timed one.
  double turn_among(double scheduler_ms) const { return scheduler_ms > 0.0 ? scheduler_ms : turn_ms; }
};
// The late share before a launch is timed.  A round's launch on a layout with a dense ring keeps pace with the
// device's progress through the round ahead, so that one is read only once the round behind has been issued, a round
// late; elsewhere a launch queues its round and returns.
inline constexpr double kRingLateShare = 1.0;
inline constexpr double kQueuedLateShare = 0.0;
// The weight a measurement of InFlightTimes keeps of what it held: about its last ten samples.
inline constexpr double kInFlightKeep = 0.9;
// How many of a reply's rounds may be in flight, and what the second does to the reply (ms; its cost by the
// objective): it goes out only below 0, so a tie holds it back.
struct InFlightChoice {
  int limit = 1;
  double gain_ms = 0.0;   // the host's turn between the two rounds, the device busy through it
  double late_ms = 0.0;   // the round ahead read later
  double loss_ms = 0.0;   // where a lookup round is due and faster: how long the round behind puts it off, less what
                          // its tokens would take in lookup rounds
  double waste_ms = 0.0;  // the round behind read past the reply's end, by the chance the round ahead ends it
  double first_ms = 0.0, whole_ms = 0.0;  // the first output's time and the reply's
  double cost_ms = 0.0;                   // less what the sessions in step gain
};
// Keep a verified copy's timing trial alone: a later graph capture could mask its time. One round also where every
// round's first token is masked: the mask is of the tokens before it. Else the round behind is
// priced: the host's turn hidden, against the read of the round ahead held back, a lookup round put off and a round
// past the reply's end.  A lookup round goes out with none in flight, after a turn of its own: where one is due no turn
// is hidden, and the round behind holds it back for its own time, or the turn's where that is longer.  Before the first
// output the late read counts where the round ahead shows it, the rest where it does not.  Among other sessions a
// round held back holds back theirs, which go out in step, by the turn.
InFlightChoice in_flight_choice(const LaunchState& at, const InFlightTimes& times);

}  // namespace flyx::plan
