// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The planner's run-time choices (core/plan/unified_planner.h).  Pure CPU:
//   * what a load's replies are taken to be (plan::reply_estimates): the prior, then the means measured; the tokens a
//     generation still decodes (plan::tokens_ahead) and those until it shows its first output (plan::tokens_to_show);
//   * when a layout move is made (plan::move_timing), against the objective written out: now, or once the reply's first
//     output is shown, and at weight 0 by the loss alone, whoever else waits;
//   * a round launched behind the one in flight (plan::in_flight_choice), priced on numbers written out and at random
//     against the rule written out, and the times it is priced at (UnifiedPlanner::in_flight_times), fed by any thread;
//   * the chance that a conversation at rest returns (plan::ConversationReturns), against the counts written out, and
//     what keeping one costs the later requests (plan::keeping_ms), against its value iterated request by request;
//   * the conversations at rest that leave the device for a request (plan::parking_gain, conversations_to_park,
//     UnifiedPlanner::idle_states_to_park), each side at its weight, against every number of them weighed, nothing
//     asked where the weights lack no room; and loads served by it against parking always and never;
//   * the layouts a load takes and the round every work batch is stamped with (UnifiedPlanner::take_decode_layouts,
//     start_workload, clear_choices);
//   * a weighing of two prepared layouts at a decode home (UnifiedPlanner::weigh_decode_layouts): moves once the
//     loss, with the tokens ahead, pays for them, each layout at what its rounds took beside the other's, all of it
//     forgotten over a new take;
//     one that waits for the reply's first output changes nothing and loses no measurement, and is left to the next
//     reply where this one ended; at budget 0 a loss short of the move stays;
//   * a trial within a reply (round_read, weighing_due): judged after its rounds, whoever read them, and not at the
//     reply's end, beside another generation too, whatever count of sessions the layouts are solved for; where the way
//     back waits for a first output, weighed again each 32 rounds and once it is shown;
//   * loads played round by round by the planner's weighings, one session and several, prompts beside most rounds,
//     texts in turn and in blocks, prices wrong for a layout or for a count of sessions: what is lost against the best
//     layout kept throughout, bounded and a smaller share the longer they last;
//   * what a weighing measures: the tokens and the sessions fed since the last, each builder asked only where needed;
//   * the layouts for two counts of sessions weighed (plan::weigh_session_layouts);
//   * both weighings, and the planner over a run of feeds and weighings, against the rules written out here;
//   * the layouts prepared at load kept whatever the replies' rounds are: they move decoding between them and ask for no
//     solve;
//   * feeds from several threads beside weighings: no token lost or counted twice;
//   * the mid-decode heat check's schedule and the rounds a reply has left (plan::next_heat_check_tokens,
//     rebalance_may_pay, rebalance_rounds_left), and the round ends that run it (UnifiedPlanner::heat_check_due),
//     against the rules written out;
//   * the K/V positions --auto keeps exact (UnifiedPlanner::exact_kv_positions), the splits asked and the one kept,
//     against the search written out;
//   * the speculation's choices by tokens a millisecond (plan::FastestRound, fastest_lookup, lookup_pays, wider_paid,
//     wide_lookups_lose), their ties, NaN and 0 ms, against the rules written out, to the bit;
//   * the round before a reply's first output (plan::first_output_round), on numbers written out and against the
//     expected time to the output summed round by round;
//   * replies whose first output is long in coming, played out by the planner's choices before it: no more than about a
//     round later than by the fastest rounds a token.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/plan/hardware_speeds.h"
#include "core/plan/unified_planner.h"
#include "tests/common/check.h"

using namespace flyx::plan;
using flyx::test::check;

namespace {

// `layouts` prepared layouts, decoding in `entered`, no round timed in any.
LayoutTimes nothing_timed(size_t layouts, int entered) {
  return LayoutTimes(std::vector<LayoutTimes::Known>(layouts), entered);
}

bool near(double a, double b, double rel) { return std::abs(a - b) <= rel * std::max(std::abs(a), std::abs(b)); }

// `mix` read round by round, each round its share of the tokens and of the time, by a reply that had given `given` tokens.
void read_rounds(const UnifiedPlanner& planner, DecodedMix mix, int given = kFirstTokens, bool timed = true) {
  const int rounds = int(std::ceil(round_count(mix)));
  mix.keep(1.0 / std::max(rounds, 1));
  for (int n = 0; n < rounds; ++n) planner.round_read(mix, given + int(n * mix.tokens), timed);
}

// A generation that ended after `mix`.
void feed(const UnifiedPlanner& planner, const DecodedMix& mix) {
  read_rounds(planner, mix);
  planner.generation_decoded(int(mix.tokens), int(std::ceil(round_count(mix))));
}

void test_tokens_ahead() {
  const ReplyEstimates mean{.reply_tokens = 96.0};
  check(tokens_ahead(mean, 500) == 96.0, "tokens ahead: a reply's");
  check(tokens_ahead(mean, 50) == 50.0 && tokens_ahead(mean, -5) == 0.0,
        "tokens ahead: within the budget, none below 0");
  check(tokens_ahead({}, 100) == 0.0, "tokens ahead: none before a reply is measured");
}

void test_reply_estimates() {
  UnifiedPlanner planner;
  check(planner.reply_estimates() == ReplyEstimates{}, "replies: nothing loaded, the priors");
  planner.start_workload(true, 15, {7, 15}, 10.0);
  check(planner.reply_estimates() == ReplyEstimates{0.0, 64.0, 1.0, 10.0, 0.0},
        "replies: before any is measured, the load's prior at its weight");
  feed(planner, {.tokens = 128.0, .rounds = {10.0}});
  feed(planner, {});
  feed(planner, {.tokens = 64.0, .lookup_rounds = {4.0}, .rounds = {2.0}});
  planner.note_first_shown(5);
  planner.note_first_shown(3);
  planner.reply_begun({.first_output_weight = 10.0});
  planner.reply_begun({.first_output_weight = 0.0});
  planner.requests_queued(11.0);
  check(planner.reply_estimates() == ReplyEstimates{96.0, 8.0, 4.0, 5.0, 11.0},
        "replies: the means of those measured, a generation that gave no token no reply, and the queue as it is");
  planner.start_workload(true, 15, {7, 15}, 0.0);
  check(planner.reply_estimates() == ReplyEstimates{96.0, 8.0, 4.0, 5.0, 11.0}, "replies: a load's start leaves them");
  planner.clear_choices();
  check(planner.reply_estimates() == ReplyEstimates{}, "replies: closed, none left");

  check(queued_weight({.first_output_weight = 10.0}) == 11.0 && queued_weight({}) == 1.0 &&
            queued_weight({.first_output_weight = 10.0, .queue_counts = false}) == 0.0,
        "queued: a request's wait comes before its first output, and counts where the queue's does");
}

bool same_mix(const DecodedMix& a, const DecodedMix& b) {
  return a.tokens == b.tokens && a.lookup_tokens == b.lookup_tokens && a.round_tokens == b.round_tokens &&
         a.ms == b.ms && a.lookup_rounds == b.lookup_rounds && a.rounds == b.rounds && a.stopped == b.stopped;
}

bool same_times(const RoundsTimed& a, const RoundsTimed& b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const auto& x, const auto& y) {
    return x.first == y.first && same_mix(x.second, y.second);
  });
}

// When a move is made, on summaries' figures: 71.827 ms lost, 0.56115 ms a token, 128 tokens ahead.
void test_move_timing() {
  const auto at = [](double move_ms, const MoveWaiters& who, double lost = 71.827, double waited = 0.0) {
    return move_timing(lost, 0.56115, 128.0, move_ms, who, waited);
  };
  const auto waiting = [](double weight, double unshown, double queued = 0.0) {
    return MoveWaiters{.first_output_weight = weight, .unshown_tokens = unshown, .others = queued};
  };
  constexpr MoveTiming stay = MoveTiming::stay, now = MoveTiming::now, once_shown = MoveTiming::once_shown;
  check(at(86.0, {}) == now && at(150.0, {}) == stay, "timing: nothing waits, now where the loss pays");
  // Now it gains 57.7 - 860 cost-ms; once shown 57.7, less what the unshown tokens lose.
  check(at(86.0, waiting(10.0, 0.0)) == once_shown && at(86.0, waiting(10.0, 4.0)) == once_shown &&
            at(86.0, waiting(10.0, 10.0)) == once_shown,
        "timing: a first output that weighs 10 is not held up by the move");
  check(at(150.0, waiting(10.0, 0.0)) == stay, "timing: a move that pays at no time");
  check(at(60.0, waiting(10.0, 128.0)) == now, "timing: a reply shown at its end alone, its tokens pay for the move");
  // Waiting saves 860 cost-ms, 430 ms where a second reader is held up by the slower tokens as well: what was lost
  // before the wait never ends it, what was lost since does, once the move pays at the first output's weight too.
  const MoveWaiters alone = waiting(10.0, 0.0), second = waiting(10.0, 0.0, 1.0);
  check(at(86.0, alone, 5000.0) == once_shown && at(86.0, alone, 5000.0, 859.0) == once_shown &&
            at(86.0, alone, 5000.0, 861.0) == now && at(86.0, second, 5000.0, 429.0) == once_shown &&
            at(86.0, second, 5000.0, 431.0) == now,
        "timing: a wait ends once it has lost what it saves");
  check(at(86.0, alone, 800.0, 1000.0) == once_shown && at(86.0, waiting(10.0, 128.0), 80.0, 1000.0) == stay,
        "timing: whatever a wait lost, a move that does not pay now is not made now");
  check(at(86.0, waiting(10.0, 10.0, 176.0)) == now, "timing: many queued, each token decoded slower holds them up");
  const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
  check(at(nan, {}) == now && at(inf, {}) == stay && at(inf, {}, inf) == now, "timing: endless and unknown prices");

  // A grid against the objective written out.
  int wrong = 0, cases = 0, kinds[3] = {};
  for (const double lost : {0.0, 5.0, 71.827, 400.0})
    for (const double per_token : {0.001, 0.56115, 9.004})
      for (const double ahead : {-3.0, 0.0, 1.0, 40.0, 300.0})
        for (const double move_ms : {1.0, 66.3, 136.7, 900.1})
          for (const double weight : {0.0, 0.25, 10.0})
            for (const double part : {0.0, 0.1, 1.0})
              for (const double queued : {0.0, 11.0}) {
                const double all = std::max(0.0, ahead), unshown = part * all;
                // What not moving costs less what moving does: every token's loss, for the reply and the queue; the
                // tokens' until the first output is shown, and the move where it comes before that, at its weight.
                const double at_once = (1.0 + queued) * (lost + all * per_token - move_ms) +
                                       weight * (unshown * per_token - move_ms);
                const double later = (1.0 + queued) * (lost + (all - unshown) * per_token - move_ms);
                if (std::abs(at_once) < 1e-9 || std::abs(later) < 1e-9) continue;
                MoveTiming want = at_once > 0.0 ? now : stay;
                if (weight > 0.0 && later > 0.0 && later > at_once) want = once_shown;
                const MoveTiming got = move_timing(lost, per_token, ahead, move_ms, waiting(weight, unshown, queued));
                wrong += got != want;
                // At weight 0, whoever is queued: the loss with the tokens ahead against the move, and nothing else.
                if (weight == 0.0) wrong += got != (lost + all * per_token < move_ms ? stay : now);
                ++cases;
                ++kinds[int(got)];
              }
  check(wrong == 0 && kinds[0] > 100 && kinds[1] > 100 && kinds[2] > 100,
        "timing: " + std::to_string(cases) + " cases of the objective written out, " + std::to_string(wrong) +
            " unlike it (" + std::to_string(kinds[0]) + " stay, " + std::to_string(kinds[1]) + " now, " +
            std::to_string(kinds[2]) + " once shown)");

  const ReplyEstimates e{.tokens_until_shown = 9.0, .queued = 22.0};
  const ReplyObjective chat{.first_output_weight = 10.0};
  const auto same = [](const MoveWaiters& a, const MoveWaiters& b) {
    return a.first_output_weight == b.first_output_weight && a.unshown_tokens == b.unshown_tokens &&
           a.others == b.others;
  };
  check(same(move_waiters(e, chat, /*shown=*/true, 1, 64.0, 0), waiting(0.0, 0.0, 22.0)) &&
            same(move_waiters(e, chat, true, 1, 64.0, 3), waiting(0.0, 0.0, 25.0)) &&
            same(move_waiters(e, chat, false, 1, 64.0, 1), waiting(10.0, 8.0, 23.0)) &&
            same(move_waiters(e, chat, false, 1, 64.0, 0), waiting(10.0, 8.0, 22.0)) &&
            same(move_waiters(e, chat, false, 1, 5.0, 0), waiting(10.0, 5.0, 22.0)) &&
            same(move_waiters(e, chat, false, 20, 64.0, 0), waiting(10.0, 21.0, 22.0)) &&
            same(move_waiters(e, chat, false, 1, -2.0, 0), waiting(10.0, 0.0, 22.0)),
        "timing: who waits: the queue, the generations beside, and a first output not shown over the "
        "tokens until it, within those ahead");
}

// How far off a first output is taken to be: what is left of the load's mean, more than was given once that says less.
void test_tokens_to_show() {
  check(tokens_to_show(9.0, 1) == 8.0 && tokens_to_show(9.0, 4) == 5.0 && tokens_to_show(9.0, 5) == 6.0 &&
            tokens_to_show(1.0, 1) == 2.0 && tokens_to_show(1.0, 300) == 301.0,
        "tokens to show: the mean's, then as many again as were given and one");
  const FirstOutputWait wait{.weight = 10.0, .tokens = 4.0, .left = 3};
  check(wait.shown_by(1) == 0.2 && wait.shown_by(2) == 2.0 / 6.0 && wait.shown_by(3) == 1.0 &&
            FirstOutputWait{}.shown_by(1) == 1.0,
        "tokens to show: the chance more tokens show it, the reply's last for sure");
}

bool close(double a, double b) { return std::abs(a - b) < 1e-9; }

// A reply whose first output waits (or, `shown`, is shown), a round of `ms` and `tokens` behind the one in flight.
LaunchState launching(bool shown, double weight, double ms, double tokens) {
  LaunchState at;
  at.first_output_shown = shown;
  at.objective.first_output_weight = weight;
  at.behind = {.ms = ms, .tokens = tokens};
  return at;
}

// A round behind the one in flight: the host's turn it hides against the late read, the lookup round it displaces and
// the round past the end, at the reply's weights.
void test_in_flight_choice() {
  const auto priced = [](const LaunchState& at, const InFlightTimes& times, int limit, double cost,
                         const std::string& what) {
    const InFlightChoice c = in_flight_choice(at, times);
    check(c.limit == limit && close(c.cost_ms, cost), "rounds in flight: " + what + ": " + std::to_string(c.limit) +
                                                          " at a cost of " + std::to_string(c.cost_ms) + " ms");
    return c;
  };
  const InFlightTimes ring{.turn_ms = 4.0, .late_share = 1.0}, queued{.turn_ms = 4.0};

  LaunchState at = launching(true, 0.0, 89.1, 4.11);
  at.in_step_weight = 100.0;
  at.masks_every_round = true;
  priced(at, queued, 1, 0.0, "every round's first token masked: one, nothing priced");

  // Before the first output, on a layout that reads the round ahead a round late.
  at = launching(false, 10.0, 89.1, 4.11);
  at.ahead_shows = 0.8;
  InFlightChoice c = priced(at, ring, 1, 700.8, "the round ahead shows the output, a round late");
  check(close(c.late_ms, 89.1) && close(c.first_ms, 70.48) && close(c.whole_ms, -4.0) && c.loss_ms == 0.0,
        "  the late read against the turn, a lookup round not due");
  at.in_step_weight = 10.0;
  priced(at, ring, 1, 660.8, "  among sessions whose ms weigh 10 together");
  at.in_step_weight = 0.0;
  at.objective.first_output_weight = 0.0;
  priced(at, ring, 2, -4.0, "  by whole time alone the turn is won");
  at.objective.first_output_weight = 10.0;
  c = priced(at, {.turn_ms = 4.0, .late_share = 0.01}, 2, -4.872, "  read a hundredth of a round late");
  check(close(c.first_ms, -0.0872), "  its first output");
  at.ahead_shows = 0.02;
  c = priced(at, ring, 2, -25.38, "  the round ahead hardly ever shows it");
  check(close(c.first_ms, -2.138), "  its first output");

  // Text that copies: a lookup round is due at the read, in host memory dearer drafters' rounds.
  at = launching(true, 10.0, 173.4, 15.88);
  at.lookup = {.ms = 50.1, .tokens = 14.256};
  at.lookup_chance = 0.938950;
  double loses = 173.4 - 15.88 * (50.1 + 4.0) / 14.256;  // 113.1: held back by the round, whose tokens it gives faster
  c = priced(at, queued, 1, 0.938950 * loses - 0.061050 * 4.0, "a lookup round almost surely due, and faster");
  check(close(c.loss_ms, loses), "  what the round behind loses against it");
  at.lookup_chance = 0.03;
  priced(at, queued, 2, 0.03 * loses - 0.97 * 4.0, "  hardly ever due");
  at = launching(true, 10.0, 89.1, 15.88);
  at.lookup = {.ms = 87.1, .tokens = 14.256};
  at.lookup_chance = 1.0;
  c = priced(at, queued, 2, -4.0, "a lookup round due that is no faster a token: nothing lost");
  check(c.loss_ms == 0.0, "  no loss");
  at = launching(false, 10.0, 173.4, 4.11);
  at.lookup = {.ms = 50.1, .tokens = 14.256};
  at.lookup_chance = 1.0;
  at.ahead_shows = 0.1;
  loses = 173.4 - 4.11 * (50.1 + 4.0) / 14.256;  // 157.8
  c = priced(at, ring, 1, 10.0 * (0.1 * 173.4 + 0.9 * loses) + loses, "a lookup round due and the output waiting");
  check(close(c.first_ms, 0.1 * 173.4 + 0.9 * loses) && close(c.whole_ms, loses), "  its first output and its whole");
  at.objective.first_output_weight = 0.0;
  check(in_flight_choice(at, ring).limit == 1, "  by whole time too");

  // A host slower than the device: the turn hides whole rounds, but a lookup round put off waits for another turn.
  at = launching(true, 0.0, 1.0, 1.0);
  at.lookup = {.ms = 1.2, .tokens = 11.0};
  at.lookup_chance = 1.0;
  for (const double turn : {0.9, 1.0, 1.1, 5.0})
    check(in_flight_choice(at, {.turn_ms = turn}).limit == 1,
          "rounds in flight: a lookup round due is not put off, a turn of " + std::to_string(turn) + " rounds");
  at.lookup_chance = 0.0;
  priced(at, {.turn_ms = 5.0}, 2, -1.0, "  none due: the round costs the host's time nothing");

  // The reply's end.
  at = launching(true, 0.0, 89.1, 4.11);
  at.ahead_ends = 0.3;
  c = priced(at, queued, 1, 22.73, "the round ahead ends the reply three times in ten");
  check(close(c.waste_ms, 25.53), "  the round behind read for nothing");
  at.in_step_weight = 10.0;
  priced(at, queued, 2, -17.27, "  holding back sessions whose ms weigh 10 together");
  at.in_step_weight = 2.0;
  priced(at, queued, 1, 14.73, "  or 2");
  at.in_step_weight = 0.0;
  at.ahead_ends = 0.04;
  priced(at, queued, 2, -0.436, "  one time in 25");

  // The turn: the scheduler's where it timed one, never more than the round; none timed gains nothing.
  at.ahead_ends = 0.0;
  at.host_turn_ms = 6.0;
  c = priced(at, queued, 2, -6.0, "the scheduler's turn in place of a lone reply's");
  at.host_turn_ms = 500.0;
  c = priced(at, queued, 2, -89.1, "a turn longer than the round hides the round's time");
  at.host_turn_ms = 0.0;
  c = priced(at, {}, 1, 0.0, "no turn timed: nothing gained, one at a time");

  // At random: the reply's cost with the round behind less its cost without, by what the round ahead gives.
  std::mt19937 rng(7);
  const auto unit = [&] { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); };
  int wrong = 0, two = 0, holds = 0;
  for (int k = 0; k < 20000; ++k) {
    at = launching(unit() < 0.5, unit() < 0.3 ? 0.0 : 12.0 * unit(), 1.0 + 200.0 * unit(), 1.0 + 15.0 * unit());
    at.lookup = {.ms = 1.0 + 100.0 * unit(), .tokens = 1.0 + 15.0 * unit()};
    at.lookup_chance = unit() < 0.3 ? 0.0 : unit();
    at.ahead_shows = at.first_output_shown ? 0.0 : unit();
    at.ahead_ends = unit() < 0.5 ? 0.0 : unit();
    at.in_step_weight = unit() < 0.5 ? 0.0 : 30.0 * unit();
    const InFlightTimes times{.turn_ms = 10.0 * unit(), .late_share = 1.2 * unit()};
    const double w = at.objective.first_output_weight, d = at.behind.ms, h = std::min(times.turn_ms, d);
    const double turn = times.turn_ms;
    // The reply goes on: behind, the next launch is a turn after the later of the round's end and the host's; held
    // back, a turn after the read, the round's tokens then given by lookup rounds where one is due and faster, else by
    // the round itself.
    const bool faster = at.lookup.tokens / at.lookup.ms > at.behind.tokens / d;
    const double behind_until = std::max(d, turn) + turn;
    const double by_round = turn + d + turn;
    const double by_lookup = turn + at.behind.tokens * (at.lookup.ms + turn) / at.lookup.tokens;
    const double chance = faster ? at.lookup_chance : 0.0;
    const double goes_on = behind_until - chance * by_lookup - (1 - chance) * by_round;
    // It ends: the round behind is read for nothing, the host's turn ended first.
    double want = (1 - at.ahead_ends) * goes_on + at.ahead_ends * std::max(0.0, d - turn);
    // The first output once more at its weight: the round ahead shows it, read late, or a later round does.
    if (!at.first_output_shown) want += w * (at.ahead_shows * times.late_share * d + (1 - at.ahead_shows) * goes_on);
    want -= at.in_step_weight * h;
    const InFlightChoice got = in_flight_choice(at, times);
    if (std::abs(want) < 1e-6) continue;
    wrong += std::abs(got.cost_ms - want) > 1e-6 || got.limit != (want < 0 ? 2 : 1);
    ++(got.limit == 2 ? two : holds);
  }
  check(wrong == 0 && two > 1000 && holds > 1000,
        "rounds in flight: against the rule written out, " + std::to_string(two) + " behind, " +
            std::to_string(holds) + " held, " + std::to_string(wrong) + " wrong");
}

// The times a launch behind was measured to take: by the layout's class, the ring and the drafter, the prior before
// any, forgotten with the layouts.
void test_in_flight_times() {
  UnifiedPlanner planner;
  planner.start_workload(/*drafts=*/true, 7, {}, 0.0);
  const auto is = [&](bool drafter, bool ring, double turn, double late) {
    const InFlightTimes t = planner.in_flight_times(ring, drafter);
    return close(t.turn_ms, turn) && close(t.late_share, late);
  };
  check(is(true, false, 0.0, kQueuedLateShare) && is(true, true, 0.0, kRingLateShare),
        "in flight times: before any, no turn and the priors");
  planner.note_host_turn(4.0);
  check(is(true, false, 4.0, 0.0), "in flight times: the first turn whole");
  planner.note_host_turn(6.0);
  planner.note_read_late(/*decode_ring=*/false, /*drafter_runs=*/true, 0.5);
  check(is(true, false, 4.2, 0.5) && is(false, false, 4.2, 0.0) && is(true, true, 4.2, 1.0) &&
            is(false, true, 4.2, 1.0),
        "in flight times: a mean of about ten; a late read teaches its own layout and drafter");
  planner.note_read_late(true, false, 0.0);
  check(is(false, true, 4.2, 0.0), "in flight times: the first late share takes the prior's place");
  check(planner.in_flight_limit(launching(true, 0.0, 89.1, 4.11)).limit == 2 &&
            close(planner.in_flight_limit(launching(true, 0.0, 89.1, 4.11)).cost_ms, -4.2),
        "in flight times: the planner prices a round behind at them");
  // Before the first output, at the late share of the launch's own layout and drafter: 0.5 with the drafter off the
  // ring, 0 without it on the ring, the turn 4.2 and the round ahead showing the output.
  LaunchState waits = launching(false, 10.0, 100.0, 4.0);
  waits.ahead_shows = 1.0;
  waits.drafter_runs = true;
  const InFlightChoice drafted = planner.in_flight_limit(waits);
  waits.drafter_runs = false;
  waits.decode_ring = true;
  const InFlightChoice on_ring = planner.in_flight_limit(waits);
  check(drafted.limit == 1 && close(drafted.late_ms, 50.0) && on_ring.limit == 2 && on_ring.late_ms == 0.0,
        "in flight times: the late share of the layout and the drafter launched");

  // A layout of the other class has its own.
  planner.start_workload(/*drafts=*/false, 0, {}, 0.0);
  const bool none = is(false, false, 0.0, 0.0);
  planner.start_workload(true, 7, {}, 0.0);
  check(none && is(true, false, 4.2, 0.5), "in flight times: by the class of the layout decoding is in");

  PreparedLayout layout;
  layout.round = planner.decode_round();
  layout.move_ms = {0.0};
  planner.take_decode_layouts({layout}, LayoutRounds{}, 0.0);
  check(is(true, false, 0.0, 0.0) && is(false, true, 0.0, 1.0), "in flight times: layouts taken anew forget them");
  planner.note_host_turn(3.0);
  planner.clear_choices();
  check(is(true, false, 0.0, 0.0), "in flight times: a load closed forgets them");
  planner.start_workload(true, 7, {}, 0.0);
  check(is(true, false, 0.0, 0.0), "  in every class");

  // Any thread feeds and reads: a mean of samples in [3, 5] or none, never between.
  std::atomic<bool> go{false}, torn{false};
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t)
    threads.emplace_back([&, t] {
      while (!go) std::this_thread::yield();
      for (int k = 0; k < 20000; ++k) {
        if (t < 2) planner.note_host_turn(3.0 + 2.0 * ((k + t) % 2));
        const double turn = planner.in_flight_times(false, true).turn_ms;
        if (turn != 0.0 && !(turn >= 3.0 - 1e-9 && turn <= 5.0 + 1e-9)) torn = true;
      }
    });
  go = true;
  for (std::thread& t : threads) t.join();
  check(!torn, "in flight times: fed from several threads, a reader sees none or a mean");
}

void test_ms_weight() {
  const ReplyObjective chat{.first_output_weight = 10.0};
  check(chat.ms_weight(false) == 11.0 && chat.ms_weight(true) == 1.0,
        "a millisecond weighs its first output's too until that is shown");
}

// Which conversations requests come for, by rank: the chances from the counts, and the prior before any.
void test_conversation_returns() {
  {
    const std::vector<double> prior = ConversationReturns{}.comes_for(8);
    check(prior.size() == 8 && near(prior[0], 1.0 / 16.0, 1e-12) && near(prior[7], 1.0 / 9.0, 1e-12) &&
              near(return_chance(prior, 1), 0.5, 1e-12) && near(return_chance(prior, 2), 7.0 / 15.0, 1e-12) &&
              return_chance(prior, 9) == 0.0,
          "returns: before any, a request is as likely as not to begin a new conversation, else comes for any alike");
    check(near(return_chance(ConversationReturns{}.comes_for(1), 1), 0.5, 1e-12),
          "returns: the same with sessions for one conversation");
  }
  {
    // New conversations alone: the second one passes one conversation, the third two.
    ConversationReturns r;
    double last = 1.0;
    bool falls = true;
    for (int i = 0; i < 40; ++i) {
      r.arrived(0, std::min(i, 8));
      const double chance = return_chance(r.comes_for(8), 2);
      falls = falls && (i < 2 || chance < last);
      last = chance;
    }
    check(falls && last < 0.05, "returns: none comes back, the chance falls with each: " + std::to_string(last));
  }
  {
    // Two in turn: each comes back from the second rank, and the ranks after it are not reached.
    ConversationReturns r;
    r.arrived(0, 0), r.arrived(0, 1);
    for (int i = 0; i < 20; ++i) r.arrived(2, 2);
    const std::vector<double> chances = r.comes_for(8);
    check(chances[0] < 0.01 && chances[1] > 0.85 && near(chances[2], 1.0 / 14.0, 1e-12),
          "returns: two conversations in turn come back from the second rank; the third keeps the prior");
    // Clients that change are followed within about as many requests as count.
    for (int i = 0; i < 40; ++i) r.arrived(0, 8);
    check(return_chance(r.comes_for(8), 2) < 0.2, "returns: a load that changes is followed");
  }
  std::mt19937 rng(5);
  bool same = true;
  for (int t = 0; t < 200 && same; ++t) {
    const int sessions = 1 + int(rng() % 8);
    ConversationReturns r;
    std::vector<int> came, reached;
    for (int i = int(rng() % 60); i > 0; --i) {
      const int ranked = int(rng() % size_t(sessions + 1)), rank = int(rng() % size_t(ranked + 1));
      r.arrived(rank, ranked);
      came.push_back(rank), reached.push_back(rank ? rank : ranked);
    }
    const std::vector<double> got = r.comes_for(sessions);
    for (int rank = 1; rank <= sessions; ++rank) {
      double hits = kPriorArrivals / double(2 * sessions - rank + 1), of = kPriorArrivals, weight = 1.0;
      for (size_t i = came.size(); i-- > 0;) {
        if (reached[i] < rank) continue;
        hits += came[i] == rank ? weight : 0.0, of += weight, weight *= kArrivalKeep;
      }
      same = same && near(got[size_t(rank - 1)], hits / of, 1e-9);
    }
  }
  check(same, "returns: each conversation counted once a rank it reaches, the latest requests the most");
}

// What keeping one costs the later requests, against its value iterated request by request to rest.
void test_keeping_ms() {
  std::mt19937 rng(17);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  int wrong = 0;
  std::string first;
  for (int t = 0; t < 400; ++t) {
    std::vector<double> q(1 + rng() % 8);
    for (double& c : q) c = u(rng) < 0.2 ? 0.0 : 0.6 * u(rng);
    const int n = int(q.size()), rank = 1 + int(rng() % size_t(n));
    const double saves = u(rng) < 0.2 ? 0.0 : 100.0 * u(rng), out = 100.0 * u(rng), back = 400.0 * u(rng);
    std::vector<double> reaches(size_t(n) + 1, 1.0), here(size_t(n) + 1, out);
    for (int r = 0; r < n; ++r) reaches[size_t(r) + 1] = reaches[size_t(r)] * (1.0 - q[size_t(r)]);
    const auto after = [&](size_t r) {  // the next request passes it by before its rank, comes for it, or passes it
      return (1.0 - reaches[r]) * here[r] + reaches[r] * (1.0 - q[r]) * here[r + 1];
    };
    for (int step = 0; step < 6000; ++step)
      for (size_t r = 0; r < size_t(n); ++r)
        here[r] = std::min(out + return_chance(q, int(r) + 1) * back, saves + after(r));
    const double want = after(size_t(rank - 1)), got = keeping_ms(q, rank, saves, out, back);
    if (std::abs(got - want) > 1e-6 * std::max(1.0, want) && ++wrong == 1)
      first = std::to_string(got) + ", not " + std::to_string(want);
  }
  check(wrong == 0, "keeping: the cheapest way to leave or stay, request by request: " + first);
  check(keeping_ms({0.1, 0.1}, 3, 50.0, 7.0, 9.0) == 7.0, "keeping: past the last rank, its way out");
}

void test_parking_gain() {
  const PromptPrice p{.pass_ms = 50.0, .row_ms = 0.5, .pass_rows = 100};
  check(p.ms(0) == 0.0 && p.ms(1) == 50.0 && p.ms(100) == 99.5 && p.ms(101) == 149.5 && p.priced() &&
            !PromptPrice{}.priced(),
        "prompt price: each pass its first row's time, each further row its own");
  const ReplyEstimates replies{
      .reply_tokens = 64.0, .decode_rounds = 32.0, .tokens_until_shown = 5.0, .first_output_weight = 2.0};
  const ReplyRounds rounds = reply_rounds(replies, 500), few = reply_rounds(replies, 1);
  const ReplyRounds none = reply_rounds(replies, -1);
  check(rounds.all == 32.0 && rounds.unshown == 2.0 && few.all == 1.0 && few.unshown == 1.0 && none.all == 0.0 &&
            none.unshown == 0.0 && reply_rounds({}, 500).all == 64.0,
        "reply rounds: those the replies take within the tokens it may decode, and those before its first output");
  const IdleStates idle{.holds_layers = false,
                        .reply_tokens = 500,
                        .round_ms = 100.0,
                        .prompt = p,
                        .objective = {.first_output_weight = 10.0}};
  // 200 rows take 199 ms; with some parked 160 of them take 159, and all of them 179.
  const IdleStateQuote gone{.round_ms = 90.0,
                            .prompt = {.pass_ms = 40.0, .row_ms = 0.5, .pass_rows = 100},
                            .prompt_rows = 160,
                            .shared_rows = 40};
  const ParkingGain gain = parking_gain(idle, gone, replies);
  check(near(gain.now_ms, (32.0 + 10.0 * 2.0) * 10.0 + 11.0 * 40.0, 1e-12) &&
            near(gain.later_ms, (32.0 + 2.0 * 2.0) * 10.0 + 3.0 * 20.0, 1e-12),
        "parking gain: rounds and prompt passes, those before the first output at its weight too; a later request at "
        "the replies' weight, sharing no rows");
  IdleStateQuote rounds_only = gone;
  rounds_only.prompt = {};
  rounds_only.prompt_rows = 200, rounds_only.shared_rows = 0;
  check(near(parking_gain(idle, rounds_only, replies).now_ms, 520.0, 1e-12),
        "parking gain: passes without a price of their own are taken to stay as they are");
}

// The number that leaves, against every number of them weighed.
void test_conversations_to_park() {
  std::mt19937 rng(23);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  int wrong = 0, some = 0, none = 0, part = 0;
  for (int t = 0; t < 4000; ++t) {
    std::vector<double> q(8);
    const double most = u(rng);
    for (double& c : q) c = most * u(rng);
    const size_t n = 1 + rng() % 5;
    std::vector<StateRoundTrip> trips;
    for (size_t i = 0; i < n; ++i)
      trips.push_back({.save_ms = 60.0 * u(rng), .load_ms = 60.0 * u(rng), .recompute_ms = 200.0 * u(rng) * u(rng),
                       .rank = int(n - i) + 1});
    const ParkingWeights w{.now = 1.0 + 10.0 * u(rng), .later = 1.0 + 10.0 * u(rng)};
    std::vector<ParkingGain> gains(n + 1);
    const double scale = 1000.0 * u(rng) * u(rng) * u(rng);
    for (size_t k = 1; k <= n; ++k) {
      const double step = u(rng) < 0.4 ? 0.0 : scale * u(rng);
      gains[k] = {gains[k - 1].now_ms + step, gains[k - 1].later_ms + step * (0.5 + 0.5 * u(rng))};
    }
    const size_t unknown = u(rng) < 0.1 ? 1 + rng() % n : 0;
    size_t want = 0;
    double want_ms = 0.0;
    for (size_t k = n; k > 0; --k) {
      if (k == unknown || gains[k].now_ms <= 0.0) continue;
      double pays = gains[k].now_ms;
      for (size_t i = 0; i < k; ++i) {
        const double back = w.later * (trips[i].load_ms + trips[i].recompute_ms);
        pays += keeping_ms(q, trips[i].rank, gains[k].later_ms / double(k), w.later * trips[i].save_ms, back) -
                w.now * trips[i].save_ms - return_chance(q, trips[i].rank) * back;
      }
      if (pays > want_ms) want = k, want_ms = pays;
    }
    const IdleParking got = conversations_to_park(trips, q, w, [&](size_t k) -> std::optional<ParkingGain> {
      if (k == unknown) return std::nullopt;
      return gains[k];
    });
    wrong += got.park != want ||
             (want && std::abs(got.saved_ms + got.later_ms - got.cost_ms - want_ms) > 1e-6 * (1.0 + want_ms));
    ++(want == 0 ? none : want == n ? some : part);
  }
  check(wrong == 0 && some > 200 && none > 200 && part > 200,
        "parking: the number that pays the most, over random ones (" + std::to_string(wrong) + " wrong; all " +
            std::to_string(some) + ", some " + std::to_string(part) + ", none " + std::to_string(none) + ")");
}

// What the planner asks before it chooses: nothing where the weights lack no room, each listing once.
void test_idle_states_to_park() {
  UnifiedPlanner planner;
  int listed = 0, quoted = 0;
  bool solves = false;  // the quote also asks the planner itself for a layout, as Engine::fits_shared_kv does
  // The request's round takes 100 ms, 10 less for each layer that comes back with the first `gone` parked.
  const auto park = [&](const std::vector<double>& round_trip_ms, const std::vector<double>& layers,
                        bool holds_layers = false) {
    listed = quoted = 0;
    return planner
        .idle_states_to_park(
            {.holds_layers = holds_layers, .sessions = 8, .reply_tokens = 64, .round_ms = 100.0},
            [&] {
              ++listed;
              std::vector<StateRoundTrip> trips;
              for (size_t i = 0; i < round_trip_ms.size(); ++i)
                trips.push_back({.save_ms = 0.5 * round_trip_ms[i], .load_ms = 0.5 * round_trip_ms[i],
                                 .rank = int(round_trip_ms.size() - i) + 1});
              return trips;
            },
            [&](size_t gone) -> std::optional<IdleStateQuote> {
              ++quoted;
              if (solves && planner.solve_decode_layout(PlanRequest{}, 1).ok) return std::nullopt;
              if (layers.empty()) return std::nullopt;
              return IdleStateQuote{.round_ms = 100.0 - 10.0 * layers[gone]};
            })
        .parking.park;
  };
  const std::vector<double> small{50.0, 50.0, 50.0};
  check(park(small, {0, 1, 2, 3}, /*holds_layers=*/true) == 0 && listed == 0 && quoted == 0,
        "idle states: every layer held, nothing listed, nothing quoted");
  check(park({}, {0}) == 0 && listed == 1 && quoted == 0, "idle states: none at rest, nothing quoted");
  for (const bool reenter : {false, true}) {
    solves = reenter;
    const std::string how = reenter ? " (its quote solving on the same planner)" : "";
    check(park(small, {0, 1, 2, 3}) == 3 && listed == 1, "idle states: each frees a layer, all leave" + how);
    check(park(small, {0, 1, 1, 1}) == 1, "idle states: one frees all there is" + how);
    check(park(small, {0, 0, 1, 1}) == 2, "idle states: a layer takes the room of two" + how);
    check(park({50.0, 40000.0, 50.0}, {0, 1, 2, 3}) == 1, "idle states: a long history stays" + how);
    check(park(small, {0, 0, 0, 0}) == 0 && quoted == 1, "idle states: no layer comes back, one quote" + how);
    check(park(small, {}) == 0 && quoted == 3, "idle states: no quote known, none leaves" + how);
  }
}

// The weights of the two ways, and what the measurements change.
void test_idle_parking() {
  const auto ask = [](const UnifiedPlanner& planner, double weight, double queued, bool priced = true) {
    return planner.idle_states_to_park(
        {.holds_layers = false, .sessions = 8, .reply_tokens = 128, .round_ms = 10.0,
         .objective = {.first_output_weight = weight}, .queued = queued},
        [&]() -> std::optional<std::vector<StateRoundTrip>> {
          if (!priced) return std::nullopt;
          return std::vector<StateRoundTrip>{{5.0, 5.0, 2.0, 2}};
        },
        [](size_t) { return std::optional(IdleStateQuote{.round_ms = 9.5}); });
  };
  const double prior = 7.0 / 15.0;  // the second rank's of eight
  UnifiedPlanner planner;
  const IdleChoice whole = ask(planner, 0.0, 0.0);
  check(whole.parking.park == 1 && whole.at_rest == 1 && whole.rounds.all == 64.0 && whole.weights.now == 1.0 &&
            whole.weights.later == 1.0 && near(whole.return_chance, prior, 1e-12) &&
            near(whole.parking.saved_ms, 32.0, 1e-9) && near(whole.parking.cost_ms, 5.0 + prior * 7.0, 1e-9),
        "parking: the way out for certain, the way back by the chance that it returns");
  const IdleChoice chat = ask(planner, 10.0, 22.0);
  check(chat.weights.now == 33.0 && chat.weights.later == 23.0 &&
            near(chat.parking.cost_ms, 33.0 * 5.0 + prior * 23.0 * 7.0, 1e-9),
        "parking: the way out holds up this request's first output and the queue's, the way back a later one's");
  planner.reply_begun({.first_output_weight = 10.0});
  check(ask(planner, 0.0, 0.0).weights.later == 11.0, "parking: the way back, that of the replies the load begins");
  planner.request_admitted(0, 1, 4.0, false);
  check(near(ask(planner, 0.0, 1.0).weights.later, 11.0 + (1.0 + kArrivalKeep * 4.0) / (1.0 + kArrivalKeep), 1e-12),
        "parking: a queue behind the later requests as behind those before them, in the mean");
  const IdleChoice unknown = ask(planner, 0.0, 0.0, /*priced=*/false);
  check(unknown.parking.park == 0 && unknown.at_rest == 0, "parking: some at rest without a price, none leaves");
  for (int i = 0; i < 40; ++i) planner.request_admitted(0, std::min(i, 8), 0.0, false);
  check(ask(planner, 0.0, 0.0).return_chance < 0.05,
        "parking: where conversations do not return, the way back counts for little");
  planner.clear_choices();
  check(near(ask(planner, 0.0, 0.0).return_chance, prior, 1e-12), "parking: a new load starts from the prior");
}

// What the planner weighs an admission by: the measured replies, the request's own weight, its prompt's passes and the
// rows it shares with the session it takes over.
void test_idle_parking_prices() {
  UnifiedPlanner planner;
  planner.reply_begun({.first_output_weight = 2.0});
  planner.note_first_shown(5);
  feed(planner, {.tokens = 40.0, .round_tokens = 40.0, .rounds = {13.0}});
  const StateRoundTrip trip{.save_ms = 400.0, .load_ms = 300.0, .recompute_ms = 100.0, .rank = 2};
  const IdleChoice c = planner.idle_states_to_park(
      {.holds_layers = false,
       .sessions = 8,
       .reply_tokens = 500,
       .round_ms = 100.0,
       .prompt = {.pass_ms = 50.0, .row_ms = 0.5, .pass_rows = 100},
       .objective = {.first_output_weight = 10.0}},
      [&] { return std::optional(std::vector<StateRoundTrip>{trip}); },
      [](size_t) {
        return std::optional(IdleStateQuote{.round_ms = 90.0,
                                            .prompt = {.pass_ms = 40.0, .row_ms = 0.5, .pass_rows = 100},
                                            .prompt_rows = 160,
                                            .shared_rows = 40});
      });
  // The four tokens after the first, until the output is shown, take 13 / 40 of a round each: 1.3 rounds.  200 rows
  // take 199 ms, and with it parked 160 take 159 and 200 take 179.
  check(c.rounds.all == 13.0 && near(c.rounds.unshown, 1.3, 1e-12) &&
            near(c.parking.saved_ms, (13.0 + 10.0 * 1.3) * 10.0 + 11.0 * 40.0, 1e-9),
        "parking prices: the measured rounds and the passes, at the request's weight: " +
            std::to_string(c.parking.saved_ms));
  const double later = keeping_ms(ConversationReturns{}.comes_for(8), 2, (13.0 + 2.0 * 1.3) * 10.0 + 3.0 * 20.0,
                                  3.0 * trip.save_ms, 3.0 * (trip.load_ms + trip.recompute_ms));
  check(near(c.parking.later_ms, later, 1e-9),
        "parking prices: a later request's at the replies' mean weight, sharing no rows: " +
            std::to_string(c.parking.later_ms));
}

// A client that prepares each prompt before it sends the request: the two are one arrival.
void test_prepared_arrivals() {
  UnifiedPlanner turns, prepared;
  for (int i = 0; i < 30; ++i) {
    const int came_for = i % 3 == 2 ? 2 : 0, ranked = std::min(i, 8);
    turns.request_admitted(came_for, ranked, 0.0, false);
    prepared.request_admitted(came_for, ranked, 0.0, false);
    prepared.request_admitted(1, std::min(ranked + 1, 8), 0.0, true);
  }
  const auto ask = [](const UnifiedPlanner& planner) {
    return planner.idle_states_to_park(
        {.holds_layers = false, .sessions = 8, .reply_tokens = 128, .round_ms = 10.0},
        [] { return std::optional(std::vector<StateRoundTrip>{{400.0, 400.0, 100.0, 2}}); },
        [](size_t) { return std::optional(IdleStateQuote{.round_ms = 9.5}); });
  };
  const IdleChoice once = ask(turns), twice = ask(prepared);
  check(once.parking.later_ms > 0.0 && twice.parking.later_ms == once.parking.later_ms &&
            twice.return_chance == once.return_chance,
        "prepared arrivals: a conversation kept costs one reply a turn, not two: " +
            std::to_string(twice.parking.later_ms) + ", " + std::to_string(once.parking.later_ms));
}

// Requests one after another on a card that holds a model's weights but for a few layers, a conversation's state
// taking the room of one or more: every request parks what `policy` says, and pays what the prices say.  The prices are
// those measured of a 30B model in four bits on a 16 GB budget, a layer off the device at `layer` of its cost there.
struct Served {
  int conversation = 0, rows = 0, reply = 0;
  double queued = 0.0;  // what the queue behind it weighs
};
struct ParkingLoad {
  static constexpr int kSessions = 8;
  static constexpr double kRowMs = 0.1612, kSaveMsPerToken = 0.05 / 27.9;
  static constexpr int kSharedRows = 133;  // of any two conversations
  static constexpr int kUnshown = 3;       // rounds before the first output
  double layer = 1.0, weight = 0.0;

  struct Conversation {
    int tokens = 0, prompt = 0;
    int used = 0;  // the last request for it (0: none)
    bool held = false;
  };
  struct Paid {
    double objective = 0.0, whole = 0.0, first = 0.0;
    int asked = 0, all = 0;  // the requests beside some at rest, and of them those that parked all
    int kept_last = 0;       // the last of them in a row that parked none
  };
  enum class Policy { planner, always, never };

  // The layers `mb` of states at rest take off the device.
  static int off(double mb) { return mb <= 220.0 ? 0 : int(std::ceil((mb - 220.0) / 260.0)); }
  double round_ms(int layers) const { return 29.3 + layer * 3.42 * layers; }
  PromptPrice prompt(int layers) const { return {85.0 + layer * 9.76 * layers, kRowMs, 8192}; }
  static StateRoundTrip trip(const Conversation& c) {
    if (c.prompt < 256) return {.recompute_ms = c.tokens * kRowMs};
    const double way = c.prompt * kSaveMsPerToken;
    return {.save_ms = 2.0 * way, .load_ms = way, .recompute_ms = (c.tokens - c.prompt) * kRowMs};
  }

  Paid serve(const std::vector<Served>& requests, Policy policy) const {
    UnifiedPlanner planner;
    planner.start_workload(false, 0, {}, weight);
    std::vector<Conversation> all;
    Paid paid;
    int clock = 0;
    for (const Served& r : requests) {
      if (size_t(r.conversation) >= all.size()) all.resize(size_t(r.conversation) + 1);
      Conversation& own = all[size_t(r.conversation)];
      const bool fresh = own.used == 0;
      std::vector<Conversation*> others;
      for (Conversation& c : all)
        if (&c != &own && c.used) others.push_back(&c);
      std::sort(others.begin(), others.end(), [](const auto* a, const auto* b) { return a->used > b->used; });
      std::vector<Conversation*> rest;
      std::vector<StateRoundTrip> trips;
      for (size_t i = others.size(); i-- > 0;) {
        if (!others[i]->held) continue;
        rest.push_back(others[i]);
        trips.push_back(trip(*others[i]));
        trips.back().rank = int(i) + 2;
      }
      const auto layers = [&](size_t gone) {
        double mb = 0.0;
        for (size_t i = gone; i < rest.size(); ++i) mb += 290.0 + 0.05 * rest[i]->tokens;
        return off(mb);
      };
      const int shared = fresh ? std::min(kSharedRows, r.rows) : 0;
      size_t park = policy == Policy::always ? rest.size() : 0;
      if (policy == Policy::planner && !rest.empty())
        park = planner
                   .idle_states_to_park({.holds_layers = false,
                                         .sessions = kSessions,
                                         .reply_tokens = r.reply,
                                         .round_ms = round_ms(layers(0)),
                                         .prompt = prompt(layers(0)),
                                         .objective = {.first_output_weight = weight},
                                         .queued = r.queued},
                                        [&] { return std::optional(trips); },
                                        [&](size_t gone) {
                                          return std::optional(IdleStateQuote{.round_ms = round_ms(layers(gone)),
                                                                              .prompt = prompt(layers(gone)),
                                                                              .prompt_rows = r.rows - shared,
                                                                              .shared_rows = shared});
                                        })
                   .parking.park;
      if (!rest.empty()) {
        ++paid.asked, paid.all += park == rest.size();
        paid.kept_last = park ? 0 : paid.kept_last + 1;
      }
      const size_t leave = std::max(park, size_t(rest.size() + 1 > size_t(kSessions)));
      double out = 0.0;
      for (size_t i = 0; i < leave; ++i) out += trips[i].save_ms, rest[i]->held = false;
      // `rest` counts those that stay from `leave` on.
      const int l = layers(leave);
      double first = out + prompt(l).ms(r.rows - (leave ? shared : 0)) + kUnshown * round_ms(l);
      if (!fresh && !own.held) first += trip(own).load_ms + trip(own).recompute_ms;
      const double whole = first + (r.reply - 1 - kUnshown) * round_ms(l);
      paid.first += first, paid.whole += whole;
      paid.objective += whole + weight * first + r.queued * out;
      int rank = 0;
      if (!fresh)
        rank = 1 + int(std::count_if(others.begin(), others.end(), [&](const auto* c) { return c->used > own.used; }));
      planner.request_admitted(rank > kSessions ? 0 : rank, std::min(kSessions, int(others.size()) + !fresh), r.queued,
                               /*goes_on=*/false);
      planner.reply_begun({.first_output_weight = weight});
      planner.note_first_shown(kUnshown + 1);
      feed(planner, {.tokens = double(r.reply), .round_tokens = double(r.reply), .rounds = {double(r.reply - 1)}});
      own.used = ++clock, own.held = true;
      own.prompt = own.tokens + r.rows, own.tokens = own.prompt + r.reply;
    }
    return paid;
  }
};

void test_parking_loads() {
  const auto load = [](int count, auto&& of) {
    std::vector<Served> r;
    for (int i = 0; i < count; ++i) r.push_back(of(i));
    return r;
  };
  std::mt19937 rng(7);
  int fresh = 0;
  const auto one_in_ten = load(200, [&](int) -> Served {
    if (fresh > 1 && rng() % 10 == 0) return {fresh - 2, 200, 128};
    return {fresh++, 1386, 128};
  });
  struct Named {
    std::string name;
    std::vector<Served> requests;
  };
  const std::vector<Named> loads{
      {"chats that do not return", load(60, [](int i) { return Served{i, 176, 128}; })},
      {"summaries that do not return", load(60, [](int i) { return Served{i, 1386, 128}; })},
      {"the same with two queued behind each", load(60, [](int i) { return Served{i, 1386, 128, 22.0}; })},
      {"a user between two long conversations",
       load(60, [](int i) { return Served{i % 2, i < 2 ? 20000 : 200, 300}; })},
      {"an agent alternating two long contexts",
       load(60, [](int i) { return Served{i % 2, i < 2 ? 30000 : 400, 80}; })},
      {"one in ten returns", one_in_ten}};
  using Policy = ParkingLoad::Policy;
  for (const double layer : {1.0, 0.1})
    for (const double weight : {0.0, 10.0}) {
      const ParkingLoad at{.layer = layer, .weight = weight};
      for (const Named& l : loads) {
        const std::string what = "parking " + l.name + ", a layer at " + std::to_string(layer) + ", weight " +
                                 std::to_string(int(weight));
        const ParkingLoad::Paid got = at.serve(l.requests, Policy::planner),
                                always = at.serve(l.requests, Policy::always),
                                never = at.serve(l.requests, Policy::never);
        const double best = std::min(always.objective, never.objective);
        check(got.objective <= 1.01 * best, what + ": within 1% of the better of always and never: " +
                                                std::to_string(got.objective) + " against " + std::to_string(best));
      }
      // One idle conversation after another, none returning: each leaves for the next request, from the first on.
      const ParkingLoad::Paid chats = at.serve(loads[0].requests, Policy::planner);
      check(chats.asked == 59 && chats.all == 59, "parking chats that do not return: " + std::to_string(chats.all) +
                                                      " of " + std::to_string(chats.asked) + " left");
    }
  // Two long contexts in turn, a layer cheap to read: their way out and back costs an agent more than their room saves.
  const ParkingLoad::Paid agent = ParkingLoad{.layer = 0.1, .weight = 10.0}.serve(loads[4].requests, Policy::planner);
  check(agent.kept_last >= 50, "parking an agent's two contexts: kept once it is seen to come back for each, " +
                                   std::to_string(agent.kept_last) + " requests");
}

// A load of plain decoding and DFlash2's rounds of 15 drafts, lookups of 7 and 15, and its two decode layouts as
// layout_rental_test prices them: the drafter's weights held on the device, or read from host memory.
constexpr double kChainTokens = 3.9204;  // what DFlash2's acceptance gives a round
struct Load {
  HardwareSpeeds speeds;
  std::vector<PreparedLayout> layouts;

  Load() {
    PreparedLayout held, in_host;
    held.round = {.sessions = 1, .round_width = 15, .cls = ReplyClass::drafted};
    held.prices = {.ms = {73.2, 89.1}, .lookup_ms = {86.9, 87.1}};
    held.move_ms = {0.0, 66.0};
    in_host.round = {.sessions = 1, .round_width = 15, .cls = ReplyClass::lookup};
    in_host.prices = {.ms = {41.3, 173.4}, .lookup_ms = {48.6, 50.1}};
    in_host.move_ms = {136.0, 0.0};
    held.together = held.prices;
    in_host.together = in_host.prices;
    layouts = {held, in_host};
  }
  LayoutRounds rounds(double chain_tokens = kChainTokens) const {
    LayoutRounds r;
    r.plans.resize(2);
    r.plans[1] = {.width = 15, .drafter = 0, .tokens = chain_tokens};
    r.lookup_widths = {7, 15};
    r.speeds = &speeds;
    return r;
  }
};
constexpr double kSolveMs = 10.0;
constexpr double kFewTokens = 1.5;  // a chain so short that decoding starts with the drafter's weights in host memory

bool same_prices(const LayoutRoundPrices& a, const LayoutRoundPrices& b) {
  return a.ms == b.ms && a.lookup_ms == b.lookup_ms && a.stop_ms == b.stop_ms;
}

// 127 tokens each: a summary copied by 7 lookup rounds and 2 of DFlash2's, a chat decoded by plain rounds, the same by
// DFlash2's.
DecodedMix summary() {
  return {.tokens = 127.0, .lookup_tokens = 98.0, .round_tokens = 29.0, .lookup_rounds = {0.0, 7.0},
          .rounds = {0.0, 2.0}};
}
DecodedMix plain_chat() { return {.tokens = 127.0, .round_tokens = 127.0, .rounds = {127.0, 0.0}}; }
DecodedMix drafted_chat() { return {.tokens = 127.0, .round_tokens = 127.0, .rounds = {0.0, 32.0}}; }
DecodedMix plain_rounds(double n) { return {.tokens = n, .round_tokens = n, .rounds = {n}}; }
// `mix` decoded alone in `layout`, its rounds in `factor` times what the prices there say they take, a chain giving
// `chain_tokens`.
DecodedMix timed_in(const PreparedLayout& layout, DecodedMix mix, double factor = 1.0,
                    double chain_tokens = kChainTokens) {
  mix.ms = factor * rounds_ms(mix, layout_chain(Load{}.rounds(chain_tokens), layout.prices), layout.prices, 1);
  return mix;
}

// A generation that decoded `mix` in the layout decoding is in, in `factor` times its prices there.
void decode(const UnifiedPlanner& planner, const Load& load, const DecodedMix& mix, double factor = 1.0) {
  feed(planner, timed_in(load.layouts[size_t(planner.entered_layout())], mix, factor));
}

// A decode home whose planner requests are refused (they carry no manifest), counting what is asked of it.
struct Home {
  const Load& load;
  int requests = 0, round_asks = 0;
  ReplyObjective objective = {};
  bool shown = true;
  int given = 0;
  int beside = 0;
  bool move_waits = false, ended = false;
  std::optional<RuntimeStateSnapshot::GraphRoom> graph_room = {};
  DecodeHomeChoice weigh(UnifiedPlanner& planner, int budget) {
    requests = round_asks = 0;
    return planner.weigh_decode_layouts({.beside = beside,
                                         .move_waits = move_waits,
                                         .ended = ended,
                                         .budget = budget,
                                         .request = [this] {
                                           ++requests;
                                           PlanRequest r;
                                           r.state.graph_room = graph_room.value_or(load.layouts.front().graphs.room);
                                           return r;
                                         },
                                         .rounds = [this] { return ++round_asks, load.rounds(); },
                                         .prices_at = kLayoutPriceContext,
                                         .cache_layers = {},
                                         .objective = objective,
                                         .first_output_shown = shown,
                                         .given = given});
  }
};

// The first rounds in the layout decoding is in, whose times are left out, are over: 32 of a trace of `text`.
void warm(UnifiedPlanner& planner, Home& home, DecodedMix text) {
  text.keep(1e-6);
  for (int n = 0; n < kColdRounds; ++n) planner.round_read(text, kFirstTokens, true);
  home.weigh(planner, 0);
}

double weighed_tokens(const DecodeHomeChoice& c) { return whole_mix(c.weighing.mix).tokens; }
// How many times its prices what decoding does takes in the layout it is in, and in the other named.
double off(const LayoutChoice& c) { return c.priced / c.rate; }
double other_off(const LayoutChoice& c) { return c.other_priced / c.other; }

void test_layouts_taken() {
  const Load load;
  UnifiedPlanner planner;
  check(planner.decode_round() == DecodeLayoutRound{} && planner.prepared_layouts().empty(), "taken: nothing at first");
  planner.start_workload(true, 15, {7, 15, 31}, 2.5);
  check(planner.workload() == workload_prior(true, 15, {7, 15, 31}, 2.5) && planner.prepared_layouts().empty() &&
            planner.decode_round() == DecodeLayoutRound{.sessions = 1, .round_width = 15, .cls = ReplyClass::drafted},
        "taken: a load starts from the prior, its expected class's round stamped");
  const LayoutsTaken taken = planner.take_decode_layouts(load.layouts, load.rounds(), kSolveMs);
  check(taken.entered == 0 && planner.entered_layout() == 0 && planner.decode_round() == load.layouts[0].round &&
            taken.rates.size() == 2 && near(taken.rates[0], 0.044, 1e-5) && near(taken.rates[1], 0.0242131, 1e-5) &&
            taken.layouts.size() == 2 && taken.layouts[0].move_ms == std::vector<double>{0.0, 66.0} &&
            taken.layouts[1].move_ms == std::vector<double>{136.0, 0.0} &&
            taken.layouts[1].round == load.layouts[1].round,
        "taken: decoding starts with the drafter's weights held, the rates and moves its line prints");
  const LayoutsTaken few = planner.take_decode_layouts(load.layouts, load.rounds(kFewTokens), kSolveMs);
  check(few.entered == 1 && planner.decode_round() == load.layouts[1].round,
        "taken: a chain of few tokens, decoding starts with them in host memory");

  const LayoutsTaken lone = planner.take_decode_layouts({load.layouts[1]}, load.rounds(), kSolveMs);
  check(lone.entered == 0 && lone.rates.empty() && lone.layouts.size() == 1 &&
            planner.decode_round() == load.layouts[1].round,
        "taken: one layout, nothing rated, the decode homes solve for its round");

  // A load's start leaves what was measured; the close does not.
  Home home{load};
  feed(planner, summary());
  planner.start_workload(false, 0, {7, 15}, 0.0);
  check(planner.prepared_layouts().empty() && planner.entered_layout() == 0 &&
            planner.decode_round() == DecodeLayoutRound{.sessions = 1, .round_width = 0, .cls = ReplyClass::plain},
        "taken: a load without a drafter, plain decoding's round stamped");
  const DecodeHomeChoice kept = home.weigh(planner, 100);
  check(kept.weighed() && near(weighed_tokens(kept), 127.0, 1e-12) && !kept.drafters && !kept.moved() &&
            home.round_asks == 0,
        "taken: what was decoded before a load's start is weighed after it, with no layouts nothing chosen");
  feed(planner, summary());
  planner.sessions_decoding(0.0, 2);
  planner.sessions_decoding(500.0, 0);
  planner.clear_choices();
  check(planner.decode_round() == DecodeLayoutRound{} && planner.workload() == Workload{} &&
            planner.prepared_layouts().empty() && !home.weigh(planner, 100).weighed(),
        "taken: closed, no workload, layout or measurement left");
}

void test_summaries_move_to_host() {
  const Load load;
  Home home{load};
  UnifiedPlanner planner;
  planner.start_workload(true, 15, {7, 15}, 0.0);
  planner.take_decode_layouts(load.layouts, load.rounds(), kSolveMs);
  // Budget 0: no token ahead.  127 / 787.9 tokens a ms held, 127 / 697.5 in host memory, 3% of which tells the two not
  // apart: 787.9 - 697.5 / 0.97 = 68.828 ms lost a reply.
  feed(planner, timed_in(load.layouts[0], summary()));
  const DecodeHomeChoice first = home.weigh(planner, 0);
  check(first.weighed() && !first.moved() && !first.sessions && !first.taken && first.drafters.has_value() &&
            home.requests == 0 && home.round_asks == 1,
        "summaries: weighed on the load's rounds asked once, the plan request never");
  if (!first.drafters) return;
  const LayoutChoice& c = *first.drafters;
  check(c.timing == MoveTiming::stay && c.from == 0 && c.to == 1 && c.from_class == ReplyClass::drafted &&
            c.to_class == ReplyClass::lookup && near(c.rate, 0.161188, 1e-5) && near(c.other, 0.182079, 1e-5) &&
            c.priced == c.rate && c.other_priced == c.other && c.move_ms == 76.0 && near(c.lost_ms, 68.828, 1e-4) &&
            c.ahead == 0.0,
        "summaries: 68.8 ms lost of a 76 ms move with its solve: stay");
  feed(planner, timed_in(load.layouts[0], summary()));
  const DecodeHomeChoice second = home.weigh(planner, 0);
  check(second.moved() && second.drafters && second.drafters->timing == MoveTiming::now &&
            second.drafters->lost_ms == 76.0 &&
            same_prices(*second.install, load.layouts[1].prices) && planner.entered_layout() == 1 &&
            planner.decode_round() == load.layouts[1].round,
        "summaries: the second reply's loss pays: moved, its prices to install, its round stamped");

  UnifiedPlanner ahead;
  ahead.take_decode_layouts(load.layouts, load.rounds(), kSolveMs);
  feed(ahead, summary());
  const DecodeHomeChoice at_once = home.weigh(ahead, 128);
  check(at_once.weighing.ahead == 127.0 && at_once.moved(),
        "summaries: with a reply as long ahead the first weighing moves");
}

// A load of a layout for each kind of round, priced as a card short of the model and its drafter prices them: the
// drafter's weights held; plain decoding's, a few layers' MLPs on the CPU, cheap for a row and dear for sixteen; the
// lookups', the drafter's weights in host memory.
Load load_of_each_kind() {
  Load load;
  const auto layout = [](ReplyClass cls, int width, LayoutRoundPrices prices, std::vector<double> move_ms) {
    PreparedLayout l;
    l.round = {.sessions = 1, .round_width = int8_t(width), .cls = cls};
    l.prices = l.together = std::move(prices);
    l.move_ms = std::move(move_ms);
    return l;
  };
  load.layouts = {layout(ReplyClass::drafted, 15, {.ms = {60.7, 135.1}, .lookup_ms = {80.0, 95.0}}, {0.0, 342.0, 64.0}),
                  layout(ReplyClass::plain, 0, {.ms = {29.35, 175.0}, .lookup_ms = {75.0, 118.0}}, {67.0, 0.0, 67.0}),
                  layout(ReplyClass::lookup, 15, {.ms = {43.5, 175.0}, .lookup_ms = {60.0, 80.0}}, {70.0, 350.0, 0.0})};
  return load;
}

// Mixed text among three layouts: what was lost against one pays for a move there and to no other.
void test_a_rental_for_each_layout() {
  const Load load = load_of_each_kind();
  constexpr int kDrafted = 0, kPlain = 1, kLookup = 2;
  struct Decoding {
    const Load& load;
    int here;
    double solve_ms, chain_tokens;
    LayoutTimes times = nothing_timed(3, here);
    std::vector<LayoutRental> rentals = std::vector<LayoutRental>(3);
    LayoutChoice after(const DecodedMix& mix, double ahead) {
      const DecodeWeighing w{.mix = {mix}, .recent = {mix}, .ahead = ahead};
      const auto rates =
          note_layout_times(load.layouts, here, solve_ms, w, load.rounds(chain_tokens), &times, &rentals);
      return weigh_prepared_layouts(load.layouts, here, solve_ms, w, rates, &times, &rentals);
    }
    std::vector<double> lost() const {
      std::vector<double> ms;
      for (const LayoutRental& r : rentals) ms.push_back(r.lost_ms());
      return ms;
    }
  };
  const auto plain_rounds = [](double n) { return DecodedMix{.tokens = n, .round_tokens = n, .rounds = {n, 0.0}}; };
  const DecodedMix copied{.tokens = 16.0, .lookup_tokens = 16.0, .lookup_rounds = {0.0, 1.0}};
  const DecodedMix kept_drafts{.tokens = 16.0, .round_tokens = 16.0, .rounds = {0.0, 1.0}};
  const auto stays = [](const LayoutChoice& c) { return c.timing == MoveTiming::stay; };

  // With the drafter's weights held, a chain of 3.5 tokens in 135.1 ms.  Each other layout is taken 3% slower than
  // rated.  15 tokens of chat lose 15 x (38.6 - 29.35 / 0.97) = 125.134 ms to plain decoding's layout and as much
  // ahead: short of 342 + 1.  A copied round loses 95 - 80 / 0.97 = 12.526 to the lookups' and as much ahead: short of
  // 64 + 1 on its own, whatever was lost to plain decoding's.
  Decoding held{load, kDrafted, 1.0, 3.5};
  const LayoutChoice chat = held.after(plain_rounds(15.0), 15.0);
  check(stays(chat) && chat.to == kPlain && near(chat.lost_ms, 125.134, 1e-5) &&
            held.lost() == std::vector<double>{0.0, chat.lost_ms, 0.0},
        "a rental each: chat loses to plain decoding's layout alone");
  const LayoutChoice copy = held.after(copied, 16.0);
  check(stays(copy) && copy.to == kLookup && near(copy.lost_ms, 12.526, 1e-4) && copy.move_ms == 65.0,
        "a rental each: a copied round after it loses 12.5 ms of a 65 ms move to the lookups': stay");
  bool until_then = true;
  for (int n = 2; n <= 4; ++n) until_then = until_then && stays(held.after(copied, 16.0));
  const LayoutChoice fifth = held.after(copied, 16.0);
  check(until_then && fifth.timing == MoveTiming::now && fifth.to == kLookup && fifth.lost_ms == 65.0 &&
            held.lost() == std::vector<double>(3, 0.0),
        "a rental each: the fifth copied round pays by its own, and every loss is forgotten");
  Decoding alternating{load, kDrafted, 1.0, 3.5};
  bool to_lookups = false;
  for (int n = 0; n < 40; ++n) {
    const LayoutChoice c = n % 2 ? alternating.after(copied, 16.0) : alternating.after(plain_rounds(15.0), 15.0);
    to_lookups = to_lookups || (c.to == kLookup && !stays(c) && !c.trial);
  }
  check(!to_lookups, "a rental each: chat and copied rounds in turn never pay for the lookups' layout");

  // In the lookups' layout, a chain of 2.5 tokens.  12 tokens of chat lose 12 x (43.5 - 29.35 / 0.97) = 158.907 ms and
  // as much ahead of the 360 to plain decoding's; a round of 16 kept drafts then 175 - 135.1 / 0.97 = 35.722 and 31.3
  // ahead of the 80 to the drafted one, which was the slower for the chat.
  Decoding looking{load, kLookup, 10.0, 2.5};
  const LayoutChoice before = looking.after(plain_rounds(12.0), 12.0), drafts = looking.after(kept_drafts, 14.0);
  check(stays(before) && before.to == kPlain && near(before.lost_ms, 158.907, 1e-5) && stays(drafts) &&
            drafts.to == kDrafted && near(drafts.lost_ms, 35.722, 1e-4) && drafts.move_ms == 80.0,
        "a rental each: nor does chat's loss pay for the drafted layout");

  // Both others lead in chat whose chain gives 2.5 tokens in 135.1 ms, plain decoding's by more.  Of two moves that
  // pay the one that gains most is made; where the cheap one alone pays, that one.
  Decoding both{load, kDrafted, 1.0, 2.5}, cheap{load, kDrafted, 1.0, 2.5};
  const LayoutChoice most = both.after(plain_rounds(128.0), 0.0), first = cheap.after(plain_rounds(8.0), 0.0);
  check(most.timing == MoveTiming::now && most.to == kPlain && most.move_ms == 343.0 &&
            first.timing == MoveTiming::now && first.to == kLookup && first.move_ms == 65.0,
        "a rental each: of the moves that pay, the one that gains most");
}

// Decoding on such a load starts where the acceptance known is served fastest and goes where the text goes, by way of
// every layout and back; slow replies in one layout say nothing of which is faster.
void test_a_layout_for_each_kind() {
  const Load load = load_of_each_kind();
  Home home{load};
  const auto start = [&](UnifiedPlanner& p, double chain_tokens) {
    p.start_workload(true, 15, {7, 15}, 0.0);
    p.take_decode_layouts(load.layouts, load.rounds(chain_tokens), kSolveMs);
    return p.decode_round().cls;
  };
  UnifiedPlanner planner, rich;
  check(start(rich, 8.0) == ReplyClass::drafted && start(planner, 3.5) == ReplyClass::plain,
        "each kind: chains of 8 tokens start with the drafter's weights held, of 3.5 in plain decoding's layout");

  // Replies of one kind after another, each kind until decoding is in its layout, and one reply more.
  const DecodedMix copied{.tokens = 127.0, .lookup_tokens = 127.0, .lookup_rounds = {0.0, 8.0}};
  const DecodedMix kept_drafts{.tokens = 127.0, .round_tokens = 127.0, .rounds = {0.0, 8.0}};
  const auto replies_until = [&](const DecodedMix& mix, ReplyClass cls) {
    int replies = 0;
    for (; replies < 400 && planner.decode_round().cls != cls; ++replies) {
      decode(planner, load, mix);
      home.weigh(planner, 128);
    }
    decode(planner, load, mix);
    return home.weigh(planner, 128).moved() ? 400 : replies;
  };
  const int to_lookup = replies_until(copied, ReplyClass::lookup);
  const int to_plain = replies_until(plain_chat(), ReplyClass::plain);
  const int to_drafted = replies_until(kept_drafts, ReplyClass::drafted);
  const int back = replies_until(plain_chat(), ReplyClass::plain);
  check(to_lookup == 1 && to_plain <= 5 && to_drafted <= 100 && back <= 5,
        "each kind: copied text, plain text, drafts that are kept, plain text again: each in its layout after " +
            std::to_string(to_lookup) + ", " + std::to_string(to_plain) + ", " + std::to_string(to_drafted) + " and " +
            std::to_string(back) + " replies, once its rounds lead among the last 16384");
  bool stays = true;
  int away = 0;
  for (int n = 0; n < 200; ++n) {
    decode(planner, load, plain_chat());
    const DecodeHomeChoice c = home.weigh(planner, 128);
    stays = stays && (!c.moved() || c.drafters->trial || c.drafters->to_class == ReplyClass::plain);
    away += planner.decode_round().cls != ReplyClass::plain;
  }
  check(stays && away <= 10, "each kind: and there it stays, but for the trials of the others (" +
                                 std::to_string(away) + " of 200 replies)");

  // Plain decoding's replies 1.5 times its prices: the others, not timed, are taken to be as slow.
  UnifiedPlanner timed;
  start(timed, 3.5);
  warm(timed, home, plain_chat());
  feed(timed, timed_in(load.layouts[1], plain_chat(), 1.5, 3.5));
  const DecodeHomeChoice slow = home.weigh(timed, 0);
  check(slow.drafters && slow.drafters->from == 1 && near(off(*slow.drafters), 1.5, 1e-12) &&
            near(other_off(*slow.drafters), 1.5, 1e-12) && !slow.moved(),
        "each kind: slow replies in one layout move nothing");
}

// The layouts of a load stay as prepared whatever rounds its replies take: lookups half as wide as the ones the lookups'
// layout is solved for, a drafter's rounds that keep nearly all their drafts, plain ones, and short replies.  Each is
// weighed before its first output is shown, and again after it where a move waited for that: none waits for an output
// that weighs nothing, some for one that weighs 10.
void test_replies_prepare_nothing() {
  const Load load = load_of_each_kind();
  const Workload prior = workload_prior(true, 15, {7, 15}, 0.0);
  const std::array<DecodedMix, 4> replies{{
      {.tokens = 512.0, .lookup_tokens = 512.0, .lookup_rounds = {64.0, 0.0}},
      plain_chat(),
      {.tokens = 127.0, .round_tokens = 127.0, .rounds = {0.0, 8.0}},
      {.tokens = 15.0, .round_tokens = 15.0, .rounds = {0.0, 4.0}},
  }};
  for (const double weight : {0.0, 10.0}) {
    Home home{load};
    home.objective = {.first_output_weight = weight};
    home.given = 1;
    UnifiedPlanner planner;
    planner.start_workload(true, 15, {7, 15}, 0.0);
    planner.take_decode_layouts(load.layouts, load.rounds(), kSolveMs);
    int moves = 0, waits = 0, asked = 0;
    bool as_prepared = true;
    const auto weigh = [&](bool shown) {
      home.shown = shown;
      const DecodeHomeChoice c = home.weigh(planner, 128);
      moves += c.moved();
      asked += home.requests;
      const std::vector<PreparedLayout>& now = planner.prepared_layouts();
      as_prepared = as_prepared && c.weighed() && !c.taken && planner.workload() == prior &&
                    now.size() == load.layouts.size() &&
                    planner.decode_round() == load.layouts[size_t(planner.entered_layout())].round;
      for (size_t i = 0; as_prepared && i < now.size(); ++i)
        as_prepared = now[i].round == load.layouts[i].round && same_prices(now[i].prices, load.layouts[i].prices) &&
                      now[i].move_ms == load.layouts[i].move_ms;
      return c.once_shown;
    };
    for (int reply = 0; reply < 400; ++reply) {
      planner.reply_begun(home.objective);
      decode(planner, load, replies[size_t(reply / 10) % replies.size()]);
      if (!weigh(false)) continue;
      ++waits;
      as_prepared = as_prepared && !weigh(true);
    }
    check(as_prepared && asked == 0 && moves >= 5 && (waits > 0) == (weight > 0.0),
          "replies of any rounds: 400 move decoding " + std::to_string(moves) + " times between the load's layouts, " +
              std::to_string(waits) + " wait for the first output, " + std::to_string(asked) + " solves asked for");
  }
}

// Summaries' move while the reply's first output, which weighs 10, is still ahead: it waits, nothing changed, and is
// made when the reply asks again.
void test_weighed_once_shown() {
  const Load load;
  Home home{load};
  home.objective = {.first_output_weight = 10.0};
  home.given = 1;
  UnifiedPlanner planner, plain;
  for (UnifiedPlanner* p : {&planner, &plain}) {
    p->start_workload(true, 15, {7, 15}, 0.0);
    p->take_decode_layouts(load.layouts, load.rounds(), kSolveMs);
    warm(*p, home, summary());
    p->sessions_decoding(0.0, 1);
    p->sessions_decoding(500.0, 0);
    feed(*p, timed_in(load.layouts[0], summary(), 1.02));
  }
  home.shown = false;
  // Still not shown: asked again, the same.  70.2 ms: 68.828 at the layouts' prices, times the 1.02 the rounds took.
  for (int again = 0; again < 2; ++again) {
    const DecodeHomeChoice waits = home.weigh(planner, 128);
    check(waits.once_shown && !waits.moved() && waits.weighed() && waits.drafters &&
              waits.drafters->timing == MoveTiming::once_shown && waits.weighing.who.first_output_weight == 10.0 &&
              waits.weighing.together == 1 && near(off(*waits.drafters), 1.02, 1e-12) &&
              near(waits.drafters->lost_ms, 70.2, 1e-3),
          "once shown: 70 ms lost and as much ahead pay for the move, not before the first output (" +
              std::to_string(waits.drafters ? waits.drafters->lost_ms : 0.0) + ")");
    check(planner.entered_layout() == 0 && planner.decode_round() == load.layouts[0].round &&
              planner.reply_estimates() == plain.reply_estimates(),
          "once shown: until then decoding stays, and nothing measured is lost");
  }
  // 8 tokens more decoded meanwhile, by a generation that ended, in twice their prices: noted once.
  const DecodedMix few =
      timed_in(load.layouts[0], {.tokens = 8.0, .lookup_tokens = 8.0, .lookup_rounds = {0.0, 1.0}}, 2.0);
  feed(planner, few);
  feed(plain, few);
  home.shown = true;
  const DecodeHomeChoice moves = home.weigh(planner, 127), alike = home.weigh(plain, 127);
  check(moves.moved() && !moves.once_shown && moves.drafters && moves.drafters->lost_ms == 76.0 &&
            same_prices(*moves.install, load.layouts[1].prices) && planner.entered_layout() == 1,
        "once shown: asked again then, the move is made");
  check(alike.drafters && moves.drafters && near(weighed_tokens(moves), 135.0, 1e-12) &&
            same_mix(whole_mix(moves.weighing.mix), whole_mix(alike.weighing.mix)) &&
            same_times(moves.weighing.timed, alike.weighing.timed) &&
            moves.weighing.together == alike.weighing.together && moves.drafters->rate == alike.drafters->rate &&
            moves.drafters->other == alike.drafters->other,
        "once shown: weighed on all that was measured, as where no weighing waited");
  check(!home.weigh(planner, 100).weighed(), "once shown: weighed once, nothing is left");

  // The wait was acted on: a chat, which the layout moved to is the slower for, waits anew, though it lost
  // more than a move costs, which would pay at once.
  decode(planner, load, plain_chat());
  home.shown = false;
  const auto chat_waits = [&] {
    const DecodeHomeChoice c = home.weigh(planner, 128);
    return c.once_shown && c.drafters && c.drafters->from == 1 && c.drafters->lost_ms > 146.0;
  };
  check(chat_waits(), "once shown: after a wait that ended in the move, the next move waits too");
  // Nor is it made because others ended meanwhile: a reply cancelled before its first token, a short one beside it.
  feed(planner, {});
  decode(planner, load, plain_rounds(8.0));
  check(chat_waits(), "once shown: another reply's end does not end the wait");
  // More of them, whose time pays for a trial there too, which waits as the move does: past the 2220 ms that saves.
  int chats = 0;
  for (bool moved = false; !moved && chats < 100; ++chats) {
    decode(planner, load, plain_chat());
    moved = home.weigh(planner, 128).moved();
  }
  check(chats < 20, "once shown: a wait that has lost what it saves ends, after " + std::to_string(chats) + " chats");

  // Replies whose first output is their last token (a tool call shown whole) never ask again: the loss ends the wait.
  UnifiedPlanner whole_replies;
  whole_replies.take_decode_layouts(load.layouts, load.rounds(), kSolveMs);
  home.shown = false;
  int waited = 0, reply = 0;
  double lost = 0.0;
  for (; reply < 100; ++reply) {
    decode(whole_replies, load, {.tokens = 63.5, .lookup_tokens = 49.0, .round_tokens = 14.5,
                                 .lookup_rounds = {0.0, 3.5}, .rounds = {0.0, 1.0}});
    whole_replies.note_first_shown(64);
    const DecodeHomeChoice c = home.weigh(whole_replies, 64);
    if (c.moved()) break;
    if (c.drafters) lost = c.drafters->lost_ms;
    waited += c.once_shown;
  }
  check(waited > 5 && reply < 100 && lost < 11.0 * 76.0,
        "once shown: " + std::to_string(waited) + " waits in vain, moved at reply " + std::to_string(reply + 1) +
            " with " + std::to_string(lost) + " ms lost, within the move at that output's weight");

  // A trial waits as a move does, and no longer: the layout decoding is in leads by the prices, so no other move pays,
  // and every reply ends with its first output.  By the prices a trial of the other costs 222 ms and what 64 rounds of
  // 4 tokens lose there.
  UnifiedPlanner whole_chats;
  whole_chats.take_decode_layouts(load.layouts, load.rounds(), kSolveMs);
  const DecodedMix short_chat{.tokens = 64.0, .round_tokens = 64.0, .rounds = {0.0, 16.0}};
  int trial_waits = 0;
  double first_wait_ms = 0.0, decoded_ms = 0.0, trial_ms = 0.0;
  for (reply = 0; reply < 5000 && whole_chats.entered_layout() == 0; ++reply) {
    const DecodedMix timed = timed_in(load.layouts[0], short_chat);
    feed(whole_chats, timed);
    whole_chats.note_first_shown(64);
    decoded_ms += timed.ms;
    const DecodeHomeChoice c = home.weigh(whole_chats, 64);
    if (!c.drafters || !c.drafters->trial) continue;
    trial_ms = c.drafters->move_ms;
    if (c.once_shown && trial_waits++ == 0) first_wait_ms = decoded_ms;
  }
  check(trial_waits > 5 && whole_chats.entered_layout() == 1 && near(first_wait_ms, trial_ms / 0.03, 0.05) &&
            decoded_ms < 12.0 * trial_ms / 0.03,
        "once shown: a trial paid after " + std::to_string(first_wait_ms) + " ms waits " + std::to_string(trial_waits) +
            " times in vain and is made after " + std::to_string(decoded_ms));

  // A first output that weighs nothing waits for none: the move is made at the home.
  UnifiedPlanner whole;
  whole.take_decode_layouts(load.layouts, load.rounds(), kSolveMs);
  feed(whole, summary());
  home.shown = false;
  home.objective = {};
  check(home.weigh(whole, 128).moved(), "once shown: at weight 0 the move is made at once");

  // A reply weighed within itself: its rounds since, and its whole length.
  UnifiedPlanner middle;
  read_rounds(middle, summary());
  home.weigh(middle, 500);
  read_rounds(middle, {.tokens = 20.0, .round_tokens = 20.0, .rounds = {0.0, 5.0}});
  middle.generation_decoded(147, 14);
  const DecodeHomeChoice rest = home.weigh(middle, 500);
  check(near(weighed_tokens(rest), 20.0, 1e-12) && rest.weighing.ahead == 147.0,
        "once shown: a reply's tokens weighed before count for its length, not again");
}

DecodedMix copied_rounds(double n) {
  return {.tokens = 16.0 * n, .lookup_tokens = 16.0 * n, .lookup_rounds = {0.0, n}};
}

// Two sessions side by side in the layout decoding is in: each reads `mix`, its rounds in `factor` times what the
// prices there say, and the decode home of one weighs beside the other.
struct SideBySide {
  UnifiedPlanner& planner;
  Home& home;
  double now = 0.0;
  DecodeHomeChoice weigh(const DecodedMix& mix, double factor) {
    DecodedMix both = timed_in(home.load.layouts[size_t(planner.entered_layout())], mix, factor);
    both.add(both);
    planner.sessions_decoding(now, 2);
    read_rounds(planner, both);
    planner.sessions_decoding(now += both.ms, 2);
    return home.weigh(planner, 5000);
  }
};

// Chats at the prices of the layout decoding starts in, by one session or by `pair`, until the other one is tried.
bool decode_until_a_trial(UnifiedPlanner& planner, Home& home, SideBySide* pair = nullptr) {
  const DecodedMix chat{.tokens = 64.0, .round_tokens = 64.0, .rounds = {0.0, 16.0}};
  planner.take_decode_layouts(home.load.layouts, home.load.rounds(), kSolveMs);
  for (int n = 0; n < 1000; ++n) {
    if (!pair) feed(planner, timed_in(home.load.layouts[0], chat));
    const DecodeHomeChoice c = pair ? pair->weigh(chat, 1.0) : home.weigh(planner, 64);
    if (c.moved()) return c.drafters->trial && planner.entered_layout() == 1;
  }
  return false;
}

// The planner asks for a weighing at `at` with the last round of `mix` read from here on, and not before it.
bool due_after(const UnifiedPlanner& planner, const DecodedMix& mix, const WeighingAt& at = {}) {
  DecodedMix last = mix, others = mix;
  last.keep(1.0 / round_count(mix));
  others.keep(1.0 - 1.0 / round_count(mix));
  read_rounds(planner, others);
  const bool before = planner.weighing_due(at);
  read_rounds(planner, last);
  return !before && planner.weighing_due(at);
}

void test_graph_room_after_a_trial() {
  Load load;
  Home home{load};
  load.layouts[0].graphs = {.room = {.own = 80, .batch = 50, .batch_taken = 10}, .borrowed = 41};
  load.layouts[1].graphs.captures = FLYX_ROUND_GRAPHS_OWN;
  UnifiedPlanner planner;
  check(!decode_until_a_trial(planner, home) && planner.entered_layout() == 0,
        "a trial cannot take the graph room the way back needs");

  // A move for the rate itself need not come back.
  UnifiedPlanner copying;
  copying.take_decode_layouts(load.layouts, load.rounds(), kSolveMs);
  decode(copying, load, {.tokens = 1024.0, .lookup_tokens = 1024.0, .lookup_rounds = {0.0, 64.0}});
  const auto move = home.weigh(copying, 1024);
  check(move.moved() && move.drafters && !move.drafters->trial && copying.entered_layout() == 1,
        "a faster layout can still earn the move");

  load.layouts[0].graphs.borrowed = 40;
  UnifiedPlanner fits;
  check(decode_until_a_trial(fits, home), "the remaining batch graph room covers the way back exactly");

  // The loan still fits today, but capturing own graphs would leave only 25 of the 40 needed to return.
  home.graph_room = {.own = 80, .batch = 50, .own_taken = 40, .batch_taken = 25};
  UnifiedPlanner less;
  check(!decode_until_a_trial(less, home) && less.entered_layout() == 0 && less.decode_layout_cache_misses() == 0,
        "a trial checks its way back against the graph room left now, without solving again");

  // A trial paid for under an earlier solve cannot hold up a move for more sessions.
  load.layouts[0].graphs.borrowed = 41;
  const DecodeWeighing untimed{.recent = {plain_rounds(1.0)}};
  LayoutTimes carried = nothing_timed(2, 0);
  carried.pay(1, 10000.0, 100.0);
  std::vector<LayoutRental> rentals(2);
  check(carried.holds_move(-1), "the trial is paid");
  carried.note({{{1, RoundKind::first}, plain_rounds(32)}});
  carried.rated(true);
  check(carried.holds_move(-1) && carried.try_out(1, 1.0, {}) == MoveTiming::now,
        "a trial ready to start takes precedence over preparing layouts for another session count");
  note_layout_times(load.layouts, 0, kSolveMs, untimed, load.rounds(), &carried, &rentals);
  check(!carried.holds_move(-1), "a trial that cannot be made holds no move");

  // Either kind of graph alone leaves enough room. Trying both before going home would take it all.
  Load three = load_of_each_kind();
  three.layouts[0].graphs = {.room = {.own = 80, .batch = 50}, .borrowed = 40};
  three.layouts[1].graphs.captures = FLYX_ROUND_GRAPHS_OWN;
  three.layouts[2].graphs.captures = FLYX_ROUND_GRAPHS_BATCH;
  LayoutTimes times = nothing_timed(3, 0);
  times.enter(1, true);
  times.pay(2, 10000.0, 100.0);
  rentals.resize(3);
  note_layout_times(three.layouts, 1, kSolveMs, untimed, three.rounds(), &times, &rentals);
  check(times.paid_ms(2) == 0.0, "a second trial must still leave room to go home");
}

void test_first_trial_cost() {
  const Load load;
  // With one token a round the plain plan wins in both layouts. At twice the predicted time even
  // the slower layout's price beats the time here, but its relative disadvantage still matters.
  for (double factor : {0.5, 1.0, 2.0}) {
    const DecodedMix mix = timed_in(load.layouts[1], plain_rounds(64), factor, 1.0);
    DecodeWeighing w{.mix = {mix}, .recent = {mix}};
    w.timed[{1, RoundKind::first}] = mix;
    LayoutTimes times = nothing_timed(2, 1);
    std::vector<LayoutRental> rentals(2);
    note_layout_times(load.layouts, 1, kSolveMs, w, load.rounds(1.0), &times, &rentals);
    const double move = 136.0 + 66.0 + 2 * kSolveMs;
    check(near(times.trial_ms(0), move + 64 * std::min(factor, 1.0) * (73.2 - 41.3), 1e-12),
          "a first trial prices both layouts on the same clock (time / price " + std::to_string(factor) + ")");
  }
}

void test_trial_budget() {
  // A prompt that only scores, or a reply that is almost over, still leaves the next reply to finish the trial.
  const auto first_trial = [](int remaining) {
    const Load pair;
    Home home{pair};
    UnifiedPlanner planner;
    planner.take_decode_layouts(pair.layouts, pair.rounds(), kSolveMs);
    for (int n = 1; n <= 1000; ++n) {
      feed(planner, timed_in(pair.layouts[0], {.tokens = 128, .round_tokens = 128, .rounds = {0, 32}}));
      const auto c = home.weigh(planner, remaining);
      if (c.moved()) return c.drafters->trial ? n : -1;
    }
    return -1;
  };
  const int full = first_trial(128);
  check(full > 0 && first_trial(0) == full && first_trial(1) == full,
        "a short request cannot buy a cheaper trial for the same history");

  const Load load = load_of_each_kind();
  const auto rounds = load.rounds(6.0);
  const DecodedMix chat{.tokens = 192, .round_tokens = 192, .ms = 32 * 135.1, .rounds = {0.0, 32.0}};
  DecodeWeighing w{.mix = {chat}, .recent = {chat}, .reply_tokens = chat.tokens};
  w.timed[{1, RoundKind::later}] = chat;
  LayoutTimes times = nothing_timed(3, 0);
  std::vector<LayoutRental> rentals(3);
  note_layout_times(load.layouts, 0, kSolveMs, w, rounds, &times, &rentals);
  // A cold visit can repeat the drafts the chooser ran at home. Coming back resets the chooser again.
  const double moves = 64 + 70 + 2 * kSolveMs;
  check(times.trial_ms(2) >= moves + 32 * (135.1 + 175.0),
        "a trial covers the cold speculative work in both layouts");
  check(times.paid_ms(1) > 0.0, "the same budget can fund a different trial");
  times.enter(2, true);
  check(times.paid_ms(1) == 0.0, "spending the exploration budget once leaves nothing for a second trial");
  w.timed.begin()->second.ms = 32 * 175;
  note_layout_times(load.layouts, 2, kSolveMs, w, rounds, &times, &rentals);
  check(times.home() == 0 && times.paid_ms(1) == 0.0,
        "time spent trying a slower layout does not fund another trial");
  check(rentals[0].lost_ms() > 0 && rentals[1].lost_ms() == 0,
        "the return fare is for home alone");
}

void test_trials_within_a_reply() {
  const Load load;
  Home home{load};
  // One reply that decodes on, its end never reached: plain rounds, which the layout tried is priced the faster for but
  // takes 3 times as long in.
  const auto slow = [&](double rounds) { return timed_in(load.layouts[1], plain_rounds(rounds), 3.0); };
  UnifiedPlanner planner;
  check(decode_until_a_trial(planner, home), "a trial within a reply: begun");
  const ReplyEstimates before = planner.reply_estimates();
  check(due_after(planner, slow(64.0)), "  32 cold rounds and 32 timed ones: asked after them");
  check(!planner.weighing_due({.ended = true}) && !planner.weighing_due({.replan_due = true}),
        "  not at the reply's end or with a replan due");
  const DecodeHomeChoice judged = home.weigh(planner, 5000);
  read_rounds(planner, plain_rounds(1000.0));
  check(judged.moved() && planner.entered_layout() == 0 && !planner.weighing_due({}) &&
            same_prices(*judged.install, load.layouts[0].prices),
        "  the layout tried is timed the slower: decoding goes back within the reply");
  check(planner.reply_estimates() == before, "  what a reply reads before its end counts as no reply");

  // A home for another reason, 8 rounds timed.
  UnifiedPlanner early;
  decode_until_a_trial(early, home);
  read_rounds(early, slow(40.0));
  check(!home.weigh(early, 5000).moved() && early.entered_layout() == 1 && due_after(early, slow(24.0)) &&
            home.weigh(early, 5000).moved(),
        "  weighed after 40 rounds: 8 timed tell nothing yet, asked again after the 24 left");
}

void test_beside_another_generation() {
  const Load load;
  Home home{load};
  home.beside = 1;
  UnifiedPlanner planner;
  SideBySide pair{planner, home};
  check(decode_until_a_trial(planner, home, &pair), "beside another: sessions never alone try a layout too");
  check(!home.weigh(planner, 64).weighed() && planner.entered_layout() == 1,
        "  a home at which nothing was read leaves the trial as it is");
  const DecodeHomeChoice cold = pair.weigh(plain_rounds(20.0), 3.0);
  check(!cold.moved() && !cold.sessions && home.requests == 0 && !planner.weighing_due({}),
        "  the two read the 32 cold rounds and 8 more: goes on, and no other count's layouts weighed");
  const DecodeHomeChoice judged = pair.weigh(plain_rounds(12.0), 3.0);
  check(judged.moved() && judged.timing() == MoveTiming::now && near(off(*judged.drafters), 3.0, 1e-12) &&
            judged.weighing.who.others == 1.0 && planner.entered_layout() == 0 &&
            planner.decode_round() == load.layouts[0].round && same_prices(*judged.install, load.layouts[0].prices),
        "  24 more, 12 each: timed the slower, decoding goes back beside the other");

  // The way back waits for a first output: weighed again each 32 rounds, and made once the wait lost what it saves.
  for (const bool shown : {false, true}) {
    home.shown = true;
    home.move_waits = false;
    home.objective = {};
    UnifiedPlanner hidden;
    SideBySide both{hidden, home};
    decode_until_a_trial(hidden, home, &both);
    home.shown = false;
    home.objective = {.first_output_weight = 10.0};
    const DecodeHomeChoice waits = both.weigh(copied_rounds(32.0), 1.8);
    check(waits.once_shown && !waits.moved() && hidden.entered_layout() == 1 &&
              hidden.weighing_due({.move_waits = true, .first_output_shown = true}) &&
              due_after(hidden, timed_in(load.layouts[1], copied_rounds(32.0), 1.8), {.move_waits = true}),
          "beside another: judged before a first output that weighs 10, the way back waits, asked again after 32 "
          "rounds or once it is shown");
    home.move_waits = true;
    int more = 0;
    DecodeHomeChoice back;
    if (shown) {
      home.shown = true;
      back = home.weigh(hidden, 5000);
    } else {
      while (!back.moved() && more < 100) back = both.weigh(copied_rounds(16.0), 1.8), ++more;
    }
    check(back.moved() && back.timing() == MoveTiming::now && hidden.entered_layout() == 0 &&
              (shown || (more > 0 && more < 24)),
          shown ? "  shown: made at once"
                : "  never shown: made after " + std::to_string(more) + " x 32 rounds, which lost what the wait saves");
  }
  home.move_waits = false;

  // A move that waits: left to the next reply where this one ended, made beside the other once the output is shown.
  UnifiedPlanner waiting;
  waiting.take_decode_layouts(load.layouts, load.rounds(), kSolveMs);
  feed(waiting, summary());
  home.shown = false;
  check(home.weigh(waiting, 128).once_shown, "beside another: a move waits for the reply's first output");
  home.move_waits = home.ended = true;
  const DecodeHomeChoice left = home.weigh(waiting, 0);
  check(left.once_shown && !left.weighed() && !left.moved(), "  at the reply's end it is left to the next");
  check(waiting.weighing_due({.move_waits = true, .first_output_shown = true}) &&
            !waiting.weighing_due({.move_waits = true}) && !waiting.weighing_due({.first_output_shown = true}),
        "  a home of its own is due once the output is shown");
  home.ended = false;
  home.shown = true;
  const DecodeHomeChoice made = home.weigh(waiting, 128);
  check(made.moved() && near(weighed_tokens(made), 127.0, 1e-12),
        "  where the move is made beside the other, on all that was measured");

  // A prompt only prepared or scored decodes nothing: a loss 7 ms short of the move does not pay for it.
  UnifiedPlanner prepared, replying;
  for (UnifiedPlanner* p : {&prepared, &replying}) {
    p->take_decode_layouts(load.layouts, load.rounds(), kSolveMs);
    feed(*p, summary());
  }
  home.objective = {};
  home.move_waits = false;
  check(!home.weigh(prepared, 0).moved() && home.weigh(replying, 128).moved(),
        "budget 0: 68.8 ms lost of a 76 ms move, no token ahead to lose the rest: stay");
}

// A text's replies: their length, and by layout (drafted, plain, lookup) the tokens a round gives and those a ms gives
// a session alone, whatever the layouts are priced at.
struct Text {
  double tokens;
  std::array<double, 3> round_tokens, rate;
  bool copied = false;  // decoded by lookup rounds
};
// A load played round by round: its sessions' rounds and prompts' passes one after another on one device, a round's
// time varying as a device's does.
struct PlayedLoad {
  std::string what;
  std::array<double, 3> priced;  // tokens a ms
  std::vector<Text> texts;       // in blocks of `block` replies, in turn
  int block = 1;
  std::vector<int> sessions{1};  // at once, by the replies ended, in turn
  int prompt_passes = 1;         // of a reply, 100 ms each
  std::array<double, 3> copy_priced = priced;
  double pair_rate = 1.0;  // rounds beside another session's run at this many times the rate they are priced at

  std::vector<PreparedLayout> layouts() const {
    std::vector<PreparedLayout> v(3);
    for (size_t i = 0; i < 3; ++i) {
      v[i].round.cls = ReplyClass(i);
      v[i].prices = {.ms = {1.0 / priced[i], 1e9}, .lookup_ms = {256.0 / 18.0 / copy_priced[i]}, .stop_ms = {1e9, 1e9}};
      v[i].together = v[i].prices;
      v[i].move_ms.assign(3, 110.0);
    }
    return v;
  }
  static constexpr int kSoon = 400, kLate = 4000;
  struct Taken {
    double soon = 0.0, late = 0.0;  // by the first replies, and by them all
  };
  // What they take to decode, moves too, by the planner's weighings or in layout `kept` throughout.
  Taken ms(std::optional<int> kept = {}) const {
    struct Reply {
      const Text* text;
      double left;
      int passes, rounds = 0;
      double given = 0.0;
      bool home_due = false;
    };
    const std::vector<PreparedLayout> prepared = layouts();
    static const HardwareSpeeds speeds;
    LayoutRounds rounds;
    rounds.plans.resize(2);
    rounds.plans[1] = {.width = 7, .drafter = 0, .draft_tree = true, .tokens = 1.0};
    rounds.lookup_widths = {15};
    rounds.speeds = &speeds;
    UnifiedPlanner planner;
    planner.take_decode_layouts(prepared, rounds, 0.0);
    std::mt19937_64 rng(20261228);
    const auto unit = [&] { return double(rng() >> 11) * 0x1.0p-53; };
    size_t here = size_t(kept.value_or(planner.entered_layout()));
    double now = 0.0, decoding_ms = 0.0, pass_left_ms = 0.0;
    int begun = 0, ended = 0, since_move = 16;
    std::vector<Reply> running;
    const auto weigh = [&](const Reply& r) {
      if (kept) return;
      const DecodeHomeChoice c = planner.weigh_decode_layouts({.beside = int(running.size()) - 1,
                                                               .budget = 4096,
                                                               .request = [] { return PlanRequest{}; },
                                                               .rounds = [&] { return rounds; },
                                                               .prices_at = 0,
                                                               .cache_layers = {},
                                                               .objective = {},
                                                               .first_output_shown = r.rounds > 0,
                                                               .given = r.rounds});
      if (!c.moved()) return;
      const double move_ms = prepared[here].move_ms[size_t(planner.entered_layout())];
      now += move_ms, decoding_ms += move_ms, since_move = 0;
      here = size_t(planner.entered_layout());
    };
    Taken taken;
    while (ended < kLate) {
      const size_t at_once = size_t(sessions[size_t(ended) % sessions.size()]);
      for (; begun < kLate && running.size() < at_once; ++begun) {
        const Text& text = texts[size_t(begun / block) % texts.size()];
        running.push_back({.text = &text, .left = text.tokens * (0.7 + 0.6 * unit()), .passes = prompt_passes});
      }
      const auto decoding = [&] {
        return int(std::count_if(running.begin(), running.end(),
                                 [](const Reply& r) { return r.passes == 0 && r.left > 0.0; }));
      };
      for (Reply& r : running) {
        if (r.passes > 0) {
          // Up to a tenth of a pass is still under way when it is taken to be over.
          const double left = 0.1 * unit();
          now += (1.0 - left) * 100.0;
          pass_left_ms += left * 100.0;
          r.home_due = --r.passes == 0;
          continue;
        }
        if (std::exchange(r.home_due, false)) weigh(r);
        const double tokens = std::min(r.left, r.text->round_tokens[here]);
        double took = tokens / r.text->rate[here] / (decoding() > 1 ? pair_rate : 1.0);
        took *= 0.8 + 0.4 * unit();                                 // one round unlike another,
        if (unit() < 0.01) took *= 3.0;                             // now and then one held up,
        if (since_move < 16) took *= 2.0 - since_move++ / 16.0;     // and the first after a move slow
        decoding_ms += took;
        took += std::exchange(pass_left_ms, 0.0);
        now += took;
        r.left -= tokens;
        ++r.rounds;
        if (kept) continue;
        DecodedMix round{.tokens = tokens, .ms = took};
        if (r.text->copied) round.lookup_tokens = tokens, round.lookup_rounds = {1.0};
        else round.round_tokens = tokens, round.rounds = {0.0, 1.0};
        planner.round_read(round, int(r.given), true);
        r.given += tokens;
        if (r.left <= 0.0) planner.generation_decoded(int(r.text->tokens), r.rounds);
        r.home_due = planner.weighing_due({.ended = r.left <= 0.0, .first_output_shown = true});
      }
      ended += int(std::erase_if(running, [](const Reply& r) { return r.passes == 0 && r.left <= 0.0; }));
      planner.sessions_decoding(now, decoding());
      if (ended >= kSoon && taken.soon == 0.0) taken.soon = decoding_ms;
    }
    taken.late = decoding_ms;
    return taken;
  }
  // The share of that time lost against the best one layout.
  Taken lost() const {
    const Taken by_planner = ms(), in[] = {ms(0), ms(1), ms(2)};
    return {by_planner.soon / std::min({in[0].soon, in[1].soon, in[2].soon}) - 1.0,
            by_planner.late / std::min({in[0].late, in[1].late, in[2].late}) - 1.0};
  }
};

void test_what_loads_lose() {
  // Tokens a ms by layout, as measured or as such a load would have them: a model and drafters that fit the device and
  // take longer than priced, ones that do not fit it, layouts priced wrongly by up to 3 times either way.
  const std::array<double, 3> even_priced{0.200, 0.120, 0.100}, qwen{0.276, 0.226, 0.222};
  const std::array<double, 3> of_chat{2.6, 1.0, 1.0}, of_muse{2.8, 1.0, 2.1}, whole{8.0, 1.0, 1.0};
  const Text qwen_chat{128, of_chat, {0.435, 0.280, 0.275}}, qwen_slow{128, of_chat, {0.109, 0.070, 0.069}};
  const Text muse_chat{128, of_muse, {0.0275, 0.0345, 0.0225}}, muse_code{128, {4.0, 1.0, 2.1}, {0.037, 0.036, 0.030}};
  const Text muse_copy{256, {14.2, 14.2, 14.2}, {0.104, 0.114, 0.127}, true};
  const Text dear{128, of_chat, {0.067, 0.120, 0.100}}, dearer{128, of_chat, {0.022, 0.040, 0.033}};
  const Text brief{8, {2.0, 1.0, 1.0}, {0.067, 0.120, 0.100}};
  const std::array<double, 3> muse{0.0285, 0.0365, 0.0255}, copies{0.110, 0.124, 0.151};
  std::vector<PlayedLoad> loads;
  for (const int n : {1, 4}) {
    const std::string who = ", " + std::to_string(n) + " at once";
    loads.push_back({"chats, faster than priced" + who, qwen, {qwen_chat}, 1, {n}});
    loads.push_back({"chats, as priced" + who, muse, {muse_chat}, 1, {n}});
    loads.push_back({"copied text" + who, muse, {muse_copy}, 1, {n}, 1, copies});
    loads.push_back({"code" + who, {0.044, 0.0395, 0.034}, {muse_code}, 1, {n}});
    loads.push_back({"chats, the layout priced first 3 times as slow" + who, even_priced, {dear}, 1, {n}});
    loads.push_back({"chats, the layout priced second 2.5 times as fast" + who, even_priced,
                     {{128, of_chat, {0.200, 0.300, 0.100}}}, 1, {n}});
  }
  for (const int passes : {1, 8})
    for (const int n : {3, 8, 32}) {
      const std::string who = ", " + std::to_string(n) + " at once, prompts of " + std::to_string(passes);
      loads.push_back({"short replies" + who, even_priced, {brief}, 1, {n}, passes});
      loads.push_back({"chats" + who, even_priced, {dear}, 1, {n}, passes});
    }
  for (const int n : {1, 2})
    for (const int block : {1, 7, 20, 60}) {
      const std::string who = " in blocks of " + std::to_string(block) + ", " + std::to_string(n) + " at once";
      loads.push_back({"chats and copies" + who, muse, {muse_chat, muse_copy}, block, {n}, 1, copies});
      loads.push_back({"chats, every other 4 times as slow," + who, qwen, {qwen_chat, qwen_slow}, block, {n}});
      loads.push_back({"chats 3 and 9 times slower than priced" + who, even_priced, {dear, dearer}, block, {n}});
    }
  for (const double off : {1.8, 1.0 / 1.8})
    loads.push_back({"one session and two in turn, two's rounds at " + std::to_string(off) + " times the rate priced",
                     even_priced, {dear}, 1, {1, 1, 1, 2, 2, 2}, 1, even_priced, off});
  double worst = 0.0;
  for (const PlayedLoad& load : loads) {
    const auto [soon, late] = load.lost();
    worst = std::max(worst, late);
    check(late < 0.06 && late < std::max(soon, 0.01),
          "a load of " + load.what + ": " + std::to_string(100.0 * soon) + "% lost over 400 replies, " +
              std::to_string(100.0 * late) + "% over 4000");
  }
  check(true, std::to_string(loads.size()) + " loads: at the most " + std::to_string(100.0 * worst) + "% lost");
}

void test_chat_moves_back() {
  const Load load;
  Home home{load};
  UnifiedPlanner planner;
  planner.take_decode_layouts(load.layouts, load.rounds(kFewTokens), kSolveMs);
  feed(planner, timed_in(load.layouts[1], plain_chat(), 1.0, kFewTokens));
  const DecodeHomeChoice c = home.weigh(planner, 0);
  check(c.moved() && c.drafters && c.drafters->from == 1 && c.drafters->to == 0 && c.drafters->move_ms == 146.0 &&
            near(c.drafters->rate, 0.0242131, 1e-5) && near(c.drafters->other, 0.044, 1e-5) &&
            planner.decode_round() == load.layouts[0].round,
        "chat by plain rounds in host memory: 2269 ms lost, back to the drafter's weights held at once");
}

void test_replies_timed_against_their_prices() {
  const Load load;
  Home home{load};
  const auto weighed = [&](UnifiedPlanner& p, const DecodedMix& mix, double factor) {
    decode(p, load, mix, factor);
    return home.weigh(p, 0);
  };
  // In host memory everything takes 1.3 times its prices.  Nothing is known of the drafter's weights held: copied text
  // stays, and a chat, which the prices rank the other way, moves.
  constexpr double kDearSolve = 1000.0;  // so dear that no trial is paid in these few replies
  const auto copied = [](double rounds) {
    return DecodedMix{.tokens = 16.0 * rounds, .lookup_tokens = 16.0 * rounds, .lookup_rounds = {0.0, rounds}};
  };
  UnifiedPlanner slow, even;
  for (UnifiedPlanner* p : {&slow, &even}) p->take_decode_layouts(load.layouts, load.rounds(kFewTokens), kDearSolve);
  weighed(slow, copied(32.0), 1.3);
  const DecodeHomeChoice stays = weighed(slow, copied(64.0), 1.3);
  check(!stays.moved() && stays.drafters && stays.drafters->from == 1 && near(off(*stays.drafters), 1.3, 1e-12) &&
            near(other_off(*stays.drafters), 1.3, 1e-12) && stays.drafters->lost_ms == 0.0,
        "timed at 1.3x its prices, the only layout timed: its order by the prices stands, nothing lost");
  weighed(even, copied(32.0), 1.0);
  weighed(even, copied(64.0), 1.0);
  // `mix` until decoding moves, by no trial; the replies it took (`most`: it did not).
  const auto until_moved = [&](UnifiedPlanner& p, const DecodedMix& mix, double factor, int most) {
    for (int n = 1; n < most; ++n)
      if (const DecodeHomeChoice c = weighed(p, mix, factor); c.moved() && !c.drafters->trial) return n;
    return most;
  };
  const int slow_chats = until_moved(slow, plain_chat(), 1.3, 10);
  const int even_chats = until_moved(even, plain_chat(), 1.0, 10);
  check(slow_chats < 10 && even_chats < 10,
        "  chat moves both, the one timed at 1.3x and the one at its prices, after " + std::to_string(slow_chats) +
            " and " + std::to_string(even_chats) + " replies");
  // The weights held keep to their prices: the second chat there tells how the two run beside each other.
  for (UnifiedPlanner* p : {&slow, &even}) weighed(*p, plain_chat(), 1.0);
  const DecodeHomeChoice held = weighed(slow, plain_chat(), 1.0);
  weighed(even, plain_chat(), 1.0);
  check(!held.moved() && near(off(*held.drafters), 1.0, 1e-12) && near(other_off(*held.drafters), 1.3, 1e-12),
        "  after two chats there each layout is rated at what its own replies took");
  const int even_moves = until_moved(even, summary(), 1.0, 300), slow_moves = until_moved(slow, summary(), 1.0, 300);
  check(even_moves < 300 && slow_moves == 300,
        "  summaries then move decoding only where host memory kept to its prices (after " +
            std::to_string(even_moves) + " replies, not after " + std::to_string(slow_moves) + ")");
  // Taken again with 68.8 ms of a 76 ms move lost: nothing timed in the layouts, nothing lost against them.
  UnifiedPlanner anew;
  anew.take_decode_layouts(load.layouts, load.rounds(), kSolveMs);
  const DecodeHomeChoice losing = weighed(anew, summary(), 1.0);
  check(!losing.moved() && near(losing.drafters->lost_ms, 68.828, 1e-4), "layouts taken: a summary loses 68.8 ms");
  anew.take_decode_layouts(load.layouts, load.rounds(), kSolveMs);
  const DecodeHomeChoice again = weighed(anew, summary(), 1.0);
  check(!again.moved() && again.drafters->from == 0 && near(again.drafters->lost_ms, 68.828, 1e-4),
        "  taken again, the next loses as much and no more: what was lost starts over");
  slow.take_decode_layouts(load.layouts, load.rounds(kFewTokens), kSolveMs);
  warm(slow, home, summary());
  const DecodeHomeChoice fresh = weighed(slow, summary(), 1.1);
  check(!fresh.moved() && near(off(*fresh.drafters), 1.1, 1e-12) && near(other_off(*fresh.drafters), 1.1, 1e-12),
        "  and so does what is known of their times");
}

void test_weighing_measures() {
  const Load load;
  Home home{load};
  UnifiedPlanner planner;
  planner.start_workload(true, 15, {7, 15}, 0.0);
  planner.take_decode_layouts(load.layouts, load.rounds(), kSolveMs);
  planner.sessions_decoding(0.0, 2);
  planner.sessions_decoding(500.0, 2);
  const DecodeHomeChoice nothing = home.weigh(planner, 64);
  check(!nothing.weighed() && !nothing.moved() && !nothing.drafters && !nothing.sessions && home.requests == 0 &&
            home.round_asks == 0,
        "measured: no token decoded, nothing weighed and nothing asked");
  feed(planner, summary());
  planner.sessions_decoding(1000.0, 0);
  const DecodeHomeChoice pair = home.weigh(planner, 64);
  check(pair.weighing.together == 2 && pair.weighing.ahead == 64.0 && home.requests == 1 && home.round_asks == 1 &&
            !pair.sessions && pair.drafters && planner.workload().sessions == 1,
        "measured: two sessions together, counted from before; their layouts' solve refused, the drafters' weighed");
  feed(planner, summary());
  planner.sessions_decoding(2000.0, 1);
  planner.sessions_decoding(2500.0, 1);
  check(home.weigh(planner, 64).weighing.together == 2,
        "measured: two sessions still, over the last 256 rounds: one was alone for the shorter part");
  feed(planner, summary());
  planner.sessions_decoding(9000.0, 1);
  const DecodeHomeChoice alone = home.weigh(planner, 64);
  check(alone.weighing.together == 1 && near(weighed_tokens(alone), 127.0, 1e-12) && home.requests == 0,
        "measured: one session, the workload's: no other layout asked for");
  feed(planner, summary());
  planner.sessions_decoding(9500.0, 0);
  check(home.weigh(planner, 64).weighing.together == 1, "measured: the stretch open at a weighing counts at the next");
  UnifiedPlanner unscheduled;
  feed(unscheduled, summary());
  check(home.weigh(unscheduled, 64).weighing.together == 0 && home.requests == 0,
        "measured: no scheduler counts sessions, none measured, nothing asked");
}

void test_session_layouts_weighed() {
  const Load load;
  const SessionsQuote quote{.current = {.ms = {146.4, 178.2}, .lookup_ms = {173.8, 174.2}},
                            .measured = {.ms = {100.0, 120.0}, .lookup_ms = {120.0, 121.0}},
                            .move_ms = 200.0};
  const DecodeWeighing w{
      .mix = {drafted_chat()}, .timed = {}, .recent = {drafted_chat()}, .ahead = 64.0, .together = 2};
  SessionRentals rentals;
  const LayoutChoice c = weigh_session_layouts(quote, 1, kSolveMs, w, load.rounds(), &rentals);
  // 127 / (32 x 178.2 / 2) and 127 / (32 x 120 / 2): 7.332 ms a token.
  check(c.timing == MoveTiming::now && c.from == 1 && c.to == 2 && near(c.rate, 0.0445426, 1e-5) &&
            near(c.other, 0.0661458, 1e-5) &&
            c.move_ms == 210.0 && c.lost_ms == 210.0 && c.ahead == 64.0,
        "sessions: a pair's chat pays for the layout solved for two");
  SessionsQuote dear = quote;
  dear.move_ms = 5000.0;
  const LayoutChoice stays = weigh_session_layouts(dear, 1, kSolveMs, w, load.rounds(), &rentals);
  LayoutRental& kept = rentals.at(w.together);
  check(stays.timing == MoveTiming::stay && near(stays.lost_ms, 931.2, 1e-4) && kept.lost_ms() == stays.lost_ms,
        "sessions: a dearer move waits, the loss kept without the tokens ahead");
  kept.forget();
  check(kept.lost_ms() == 0.0, "sessions: forgotten");

  // Each count's layout saves 1 ms a token and costs 100 ms to move to.
  const auto weigh = [](SessionRentals& losses, int count, double tokens, double weight) {
    const double n = double(count);
    const SessionsQuote prices{.current = {.ms = {2.0 * n}}, .measured = {.ms = {n}}, .move_ms = 100.0};
    const DecodeWeighing by{.mix = {plain_rounds(tokens)}, .recent = {plain_rounds(tokens)}, .together = count,
                             .who = {.first_output_weight = weight}};
    return weigh_session_layouts(prices, 1, 0.0, by, LayoutRounds{.plans = {{}}}, &losses);
  };
  SessionRentals losses;
  check(weigh(losses, 2, 90.0, 0.0).lost_ms == 90.0, "sessions: 90 ms lost against the layout for two");
  const LayoutChoice three = weigh(losses, 3, 11.0, 0.0);
  check(three.timing == MoveTiming::stay && three.lost_ms == 11.0,
        "sessions: what was lost against two pays nothing towards three");
  check(weigh(losses, 2, 10.0, 0.0).timing == MoveTiming::now,
        "sessions: the next 10 ms against two pays for that move");

  SessionRentals waiting;
  auto weighed = waiting;
  check(weigh(weighed, 2, 100.0, 1.0).timing == MoveTiming::once_shown, "sessions: a move to two waits");
  waiting[2].keep_wait(weighed.at(2));
  check(weigh(waiting, 3, 211.0, 1.0).timing == MoveTiming::once_shown,
        "sessions: a wait for two cannot end a wait for three");
}

// The rules of both weighings written out, with nothing of the planner's.
struct ByRule {
  // What is known of the layouts' times: every note of rounds timed, by the layout and the kind of round.
  struct Times {
    int here, home = here;  // and the last one that was not only tried
    struct Note {
      DecodedMix rounds;
      double at;  // the rounds timed by the end of the weighing they were told at
    };
    std::vector<std::map<TimedKind, std::vector<Note>>> notes;
    double told_rounds = 0.0;  // timed, in every layout
    std::vector<int> visits;
    std::vector<double> paid, cost;  // of the trial of each
    double timed = 0.0;              // rounds of this stay
    bool trial = false;
    Times(size_t n, int entered) : here(entered), notes(n), visits(n, 0), paid(n, 0.0), cost(n, 0.0) {}

    bool told() const { return timed >= 32.0; }
    bool is_paid(size_t i) const { return paid[i] > 0.0 && paid[i] >= cost[i]; }
    bool holds(int move_to) const {
      bool any = false;
      for (size_t i = 0; i < paid.size(); ++i) any = any || (int(i) != move_to && is_paid(i));
      return trial || (any && (!told() || (move_to < 0 && here == home)));
    }
    // The rounds of a kind timed in layout `i`, each counting e times less for each 16384 timed after it in any.
    DecodedMix known(size_t i, const TimedKind& kind) const {
      DecodedMix sum;
      const auto of_kind = notes[i].find(kind);
      if (of_kind == notes[i].end()) return sum;
      for (const Note& note : of_kind->second) {
        DecodedMix faded = note.rounds;
        faded.keep(std::exp(-(told_rounds - note.at) / 16384.0));
        sum.add(faded);
      }
      return sum;
    }
    void enter(int to, bool tried) {
      if (tried) std::fill(paid.begin(), paid.end(), 0.0);
      paid[size_t(here)] = paid[size_t(to)] = 0.0;
      trial = tried && to != home;
      home = tried ? home : to;
      here = to;
      timed = 0.0;
    }
  };
  static double count(const DecodedMix& mix) {
    double n = 0.0;
    for (const auto* rounds : {&mix.rounds, &mix.lookup_rounds, &mix.stopped})
      for (const double r : *rounds) n += r;
    return n;
  }
  static double at_prices(const std::vector<double>& counts, const std::vector<double>& ms) {
    double sum = 0.0;
    for (size_t i = 0; i < counts.size() && i < ms.size(); ++i) sum += counts[i] * ms[i];
    return sum;
  }
  // The best chain's tokens a ms, `sessions` sessions' rounds shared by them.
  static double chain(const LayoutRounds& r, const LayoutRoundPrices& p, int sessions) {
    double best = 0.0;
    for (size_t i = 0; i < p.ms.size(); ++i)
      if (!r.plans[i].draft_tree) best = std::max(best, r.plans[i].tokens / p.ms[i]);
    return best * sessions;
  }
  // The ms of `mix`'s rounds, no kind of round slower than the best chain.
  static double rounds_ms(const LayoutRounds& r, const LayoutRoundPrices& p, const DecodedMix& mix, int sessions) {
    const double best = chain(r, p, sessions);
    if (best <= 0.0) return 0.0;
    const double lookups = at_prices(mix.lookup_rounds, p.lookup_ms) / sessions;
    const double others = (at_prices(mix.rounds, p.ms) + at_prices(mix.stopped, p.stop_ms)) / sessions;
    return std::min(lookups, mix.lookup_tokens / best) + std::min(others, mix.round_tokens / best);
  }
  static double rate(const LayoutRounds& r, const LayoutRoundPrices& p, const DecodedMix& mix, int sessions) {
    const double took = rounds_ms(r, p, mix, sessions);
    return took > 0.0 ? mix.tokens / took : chain(r, p, sessions);
  }
  // The tokens a ms of each layout at what is known of its rounds' times.
  static std::vector<double> rates(const std::vector<PreparedLayout>& layouts, const LayoutRounds& r,
                                   const MixByKind& mix, const Times& times);
  // One rental's step.  `tight`: within rounding of a threshold, where either answer is right (a compiler that fuses
  // a multiply and an add rounds once): `got`'s is then taken.
  static bool leave(double* lost, const LayoutChoice& got, double tokens, double rate, double other, double move_ms,
                    double ahead, bool* tight) {
    *tight = std::abs(other - rate) <= 1e-9 * rate;
    if (!*tight) {
      if (other <= rate) return *lost = 0.0, false;
      const double token_ms = 1.0 / rate - 1.0 / other;
      const double now = *lost + tokens * token_ms, then = now + ahead * token_ms;
      *tight = std::abs(then - move_ms) <= 1e-9 * move_ms;
      if (!*tight) return *lost = then >= move_ms ? 0.0 : now, then >= move_ms;
    }
    const bool now = got.timing == MoveTiming::now;
    *lost = now ? 0.0 : got.lost_ms;
    return now;
  }
};

struct Random {
  std::mt19937_64 rng{20261227};
  double unit() { return double(rng() >> 11) * 0x1.0p-53; }
  double in(double lo, double hi) { return lo + (hi - lo) * unit(); }
  int count(int lo, int hi) { return lo + int(rng() % uint64_t(hi - lo + 1)); }
  std::vector<double> prices(size_t n) {
    std::vector<double> v(n);
    for (double& ms : v) ms = in(5.0, 200.0);
    return v;
  }
  LayoutRoundPrices layout_prices(const LayoutRounds& r) {
    return {.ms = prices(r.plans.size()),
            .lookup_ms = prices(r.lookup_widths.size()),
            .stop_ms = prices(r.plans.size())};
  }
  DecodedMix mix(size_t plans, size_t lookups) {
    DecodedMix m;
    // Some mixes count rounds past the prices.
    for (size_t i = 0; i < lookups + size_t(count(0, 1)); ++i) m.lookup_rounds.push_back(count(0, 20));
    for (size_t i = 0; i < plans + size_t(count(0, 1)); ++i) m.rounds.push_back(count(i == 0, 40));
    for (size_t i = 0; i < plans + size_t(count(0, 1)); ++i) m.stopped.push_back(count(0, 2) ? 0 : count(0, 40));
    for (const double n : m.lookup_rounds) m.lookup_tokens += n * count(1, 16);
    for (const double n : m.rounds) m.round_tokens += n * count(1, 6);
    for (const double n : m.stopped) m.round_tokens += n;
    m.tokens = m.lookup_tokens + m.round_tokens;
    m.ms = in(1.0, 40.0) * m.tokens;
    return m;
  }
  MixByKind kinds(size_t plans, size_t lookups) {
    return {count(0, 1) ? mix(plans, lookups) : DecodedMix{}, mix(plans, lookups)};
  }
  // Rounds timed, of up to three counts of sessions and kinds (none: `least` 0).
  RoundsTimed timed(size_t plans, size_t lookups, int least = 0) {
    RoundsTimed by;
    for (int keys = count(least, 3); keys > 0; --keys)
      by[{.sessions = count(1, 2), .kind = RoundKind(count(0, 1))}] = mix(plans, lookups);
    return by;
  }
  LayoutRounds rounds(const HardwareSpeeds& speeds, size_t lookups) {
    LayoutRounds r;
    r.speeds = &speeds;
    r.plans.resize(size_t(count(1, 4)));
    for (size_t i = 1; i < r.plans.size(); ++i)
      r.plans[i] = {.width = count(1, 15), .drafter = 0, .draft_tree = count(0, 3) == 0, .tokens = in(1.0, 6.0)};
    r.lookup_widths.assign(lookups, 7);
    return r;
  }
  std::vector<PreparedLayout> layouts(size_t n, const LayoutRounds& r, bool one_session) {
    std::vector<PreparedLayout> v(n);
    for (size_t i = 0; i < n; ++i) {
      v[i].round = {.sessions = one_session ? 1 : count(1, 4),
                    .round_width = 7,
                    .cls = ReplyClass(i % kReplyClasses)};
      v[i].prices = layout_prices(r);
      v[i].together = v[i].prices;
      if (v[i].round.sessions > 1) v[i].together = layout_prices(r);
      for (size_t j = 0; j < n; ++j) v[i].move_ms.push_back(i == j ? 0.0 : in(1.0, 400.0));
    }
    return v;
  }
};

// Each layout's `mix` at its prices, times how far off the reference's were, times how much further off its own were
// on the rounds both timed, each count of sessions weighed by the fewer milliseconds priced: either for the kind of
// round, 32 more of which, as priced in the layout, went as those of both kinds.
std::vector<double> ByRule::rates(const std::vector<PreparedLayout>& layouts, const LayoutRounds& r,
                                  const MixByKind& mix, const Times& times) {
  struct Sum {
    double above = 0.0, below = 0.0;
    double ratio() const { return below > 0.0 ? above / below : 1.0; }
    double with(const Sum& all, double ms) const { return (above + ms * all.ratio()) / (below + ms); }
  };
  const auto price = [&](size_t l, const DecodedMix& m) {
    return rounds_ms(r, layouts[l].together, m, layouts[l].round.sessions);
  };
  // Reconstruct the overlap of each unordered pair from the history of individual observations.
  std::vector<double> shared(layouts.size());
  for (size_t i = 0; i < layouts.size(); ++i)
    for (size_t j = 0; j < i; ++j) {
      double pair = 0.0;
      for (const auto& [kind, notes] : times.notes[i])
        pair += std::min(price(i, times.known(i, kind)), price(j, times.known(j, kind)));
      shared[i] += pair;
      shared[j] += pair;
    }
  // Zero shared time still beats having no clock at all. With no notes anywhere,
  // the first layout wins the tie and every factor is one.
  for (size_t i = 0; i < layouts.size(); ++i)
    if (times.notes[i].empty()) shared[i] = -1.0;
  const size_t ref = size_t(std::max_element(shared.begin(), shared.end()) - shared.begin());
  const auto estimate = [&](size_t here, size_t i) {
    Sum own[3], more[3];  // by kind, and of both
    for (const auto& [kind, notes] : times.notes[here]) {
      const DecodedMix entered = times.known(here, kind), other = times.known(i, kind);
      const double entered_ms = price(here, entered), other_ms = price(i, other);
      for (const size_t k : {size_t(kind.kind), size_t(2)}) {
        own[k].above += entered.ms;
        own[k].below += entered_ms;
        if (!(entered_ms > 0.0 && other_ms > 0.0)) continue;
        more[k].above += std::min(entered_ms, other_ms) * other.ms / other_ms;
        more[k].below += std::min(entered_ms, other_ms) * entered.ms / entered_ms;
      }
    }
    double ms = 0.0, tokens = 0.0;
    for (size_t k = 0; k < 2; ++k) {
      const double n = count(mix[k]), all_ms = price(i, mix[k]);
      if (n > 0.0)
        ms += all_ms * own[k].with(own[2], 32.0 * price(here, mix[k]) / n) * more[k].with(more[2], 32.0 * all_ms / n);
      tokens += mix[k].tokens;
    }
    return ms > 0.0 ? tokens / ms : 0.0;
  };
  const size_t current = size_t(times.here);
  const double base = estimate(ref, current);
  const double scale = base > 0.0 && !times.notes[current].empty() ? estimate(current, current) / base : 1.0;
  std::vector<double> rates;
  for (size_t i = 0; i < layouts.size(); ++i) rates.push_back(scale * estimate(ref, i));
  return rates;
}

// What a weighing says of the entered layout's times, by the rule: the rounds timed there, then what was paid for a
// trial of each other.  `lost`: against each layout.
void noted_by_rule(const std::vector<PreparedLayout>& layouts, double solve_ms, const DecodeWeighing& w,
                   const LayoutRounds& r, ByRule::Times* times, std::vector<double>* lost) {
  const size_t here = size_t(times->here);
  const bool had_told = times->told(), tried = times->trial;
  double timed_ms = 0.0;
  for (const auto& [kind, mix] : w.timed) times->told_rounds += ByRule::count(mix);
  for (const auto& [kind, mix] : w.timed) {
    times->notes[here][kind].push_back({mix, times->told_rounds});
    times->timed += ByRule::count(mix);
    timed_ms += mix.ms;
  }
  const std::vector<double> rates = ByRule::rates(layouts, r, w.recent, *times);
  if (!had_told && times->told()) {
    ++times->visits[here];
    if (tried && rates[here] < 0.97 * rates[size_t(times->home)])
      (*lost)[size_t(times->home)] += layouts[here].move_ms[size_t(times->home)] + solve_ms;
    else
      times->home = int(here);
    times->trial = false;
  }
  const DecodedMix recent = whole_mix(w.recent);
  if (tried) return;
  const auto cold = [&](size_t i) {
    auto work = recent;
    for (size_t p = 0; p < r.plans.size(); ++p) {
      if (r.plans[p].width > 0) continue;
      if (p < work.rounds.size()) work.rounds[p] = 0;
      if (p < work.stopped.size()) work.stopped[p] = 0;
    }
    const auto& price = layouts[i].together;
    const int sessions = layouts[i].round.sessions;
    const double ms = (ByRule::at_prices(work.rounds, price.ms) + ByRule::at_prices(work.stopped, price.stop_ms) +
                       ByRule::at_prices(work.lookup_rounds, price.lookup_ms)) / sessions;
    const double n = w.reply_tokens > 0 ? std::min(32.0, w.reply_tokens * ByRule::count(recent) / recent.tokens) : 32.0;
    return n * std::min(ms, ByRule::rounds_ms(r, price, recent, sessions)) / ByRule::count(recent);
  };
  for (size_t i = 0; i < layouts.size(); ++i) {
    if (i == here) continue;
    if (!(timed_ms > 0.0)) continue;
    // There and back, and 64 rounds or two replies, both layouts at the rates used to rank them.
    const double tokens = std::max(2.0 * w.reply_tokens, 64.0 * recent.tokens / ByRule::count(recent));
    double here_ms = tokens / rates[here];
    if (times->notes[i].empty())
      here_ms = std::min(here_ms, tokens / ByRule::rate(r, layouts[here].together, recent, layouts[here].round.sessions));
    times->cost[i] = layouts[here].move_ms[i] + layouts[i].move_ms[here] + 2.0 * solve_ms +
                     here_ms * std::max(0.0, rates[here] / rates[i] - 1.0) + cold(here) + cold(i);
    times->paid[i] += 0.03 / std::pow(1.0 + times->visits[i], 2.0) * timed_ms;
  }
}

// A choice of prepared layouts against the rule on the same inputs, `w` noted: of the trials paid the cheapest; else
// each other's rental that no trial holds, the other 3% slower than rated, of the moves that pay the one that gains
// most; else the fastest other named.
bool prepared_as_by_rule(const LayoutChoice& got, const std::vector<PreparedLayout>& layouts, int here,
                         double solve_ms, const DecodeWeighing& w, const LayoutRounds& r, ByRule::Times* times,
                         std::vector<double>* lost, int* tight_cases) {
  const std::vector<double> rates = ByRule::rates(layouts, r, w.recent, *times);
  int fastest = -1;
  for (size_t i = 0; i < layouts.size(); ++i)
    if (int(i) != here && (fastest < 0 || rates[i] > rates[size_t(fastest)])) fastest = int(i);
  const double rate = rates[size_t(here)], decoded = whole_mix(w.mix).tokens;
  int there = -1;
  bool trial = false;
  double most = 0.0;
  for (size_t i = 0; i < layouts.size(); ++i) {
    if (int(i) == here || here != times->home || !times->told() || !times->is_paid(i)) continue;
    if (!trial || times->cost[i] < times->cost[size_t(there)]) there = int(i);
    trial = true;
  }
  for (size_t i = 0; i < layouts.size() && !trial; ++i) {
    if (int(i) == here || times->holds(int(i))) continue;
    const double other = 0.97 * rates[i], token_ms = 1.0 / rate - 1.0 / other;
    const double to_ms = layouts[size_t(here)].move_ms[i] + solve_ms, now = (*lost)[i] + decoded * token_ms;
    LayoutChoice at_threshold = got;  // of another layout `got` says only that no move there was made
    if (got.to != int(i) || got.trial)
      at_threshold.timing = MoveTiming::stay, at_threshold.lost_ms = std::max(0.0, now);
    bool tight = false;
    const bool pays = ByRule::leave(&(*lost)[i], at_threshold, decoded, rate, other, to_ms, w.ahead, &tight);
    *tight_cases += tight;
    if (const double gain = now + w.ahead * token_ms - to_ms; pays && (there < 0 || gain > most))
      there = int(i), most = gain;
  }
  const bool move = there >= 0;
  if (there < 0) there = fastest;
  const double move_ms = trial ? times->cost[size_t(there)] : layouts[size_t(here)].move_ms[size_t(there)] + solve_ms;
  if (move) {
    lost->assign(lost->size(), 0.0);
    times->enter(there, trial);
  }
  const auto priced = [&](int i) {
    const PreparedLayout& l = layouts[size_t(i)];
    return ByRule::rate(r, l.together, whole_mix(w.recent), l.round.sessions);
  };
  return got.timing == (move ? MoveTiming::now : MoveTiming::stay) && got.trial == trial && got.from == here &&
         got.to == there && got.from_class == layouts[size_t(here)].round.cls &&
         got.to_class == layouts[size_t(there)].round.cls && near(got.rate, rate, 1e-11) &&
         near(got.other, rates[size_t(there)], 1e-11) && near(got.priced, priced(here), 1e-11) &&
         near(got.other_priced, priced(there), 1e-11) && near(got.move_ms, move_ms, 1e-11) && got.ahead == w.ahead &&
         std::abs(got.lost_ms - (move ? move_ms : (*lost)[size_t(there)])) <= 1e-9 * std::max(1.0, move_ms);
}

void test_weighings_by_the_rule() {
  Random random;
  const HardwareSpeeds speeds;
  int prepared_wrong = 0, sessions_wrong = 0, moves = 0, to_slower = 0, trials = 0, retried = 0, tight_cases = 0;
  for (int n = 0; n < 2000; ++n) {
    const LayoutRounds r = random.rounds(speeds, size_t(random.count(0, 3)));
    const size_t lookups = r.lookup_widths.size();
    DecodeWeighing w{.mix = random.kinds(r.plans.size(), lookups),
                     .timed = random.timed(r.plans.size(), lookups),
                     .recent = random.kinds(r.plans.size(), lookups),
                     .ahead = random.count(0, 1) ? random.in(0.0, 500.0) : 0.0,
                     .together = random.count(2, 4),
                     .who = {.others = double(random.count(0, 3))}};
    // No first output waits: neither the others nor the tokens until it decide anything.
    if (random.count(0, 1)) w.who.unshown_tokens = random.in(0.0, w.ahead);
    const std::vector<PreparedLayout> layouts = random.layouts(size_t(random.count(2, 3)), r, false);
    int here = random.count(0, int(layouts.size()) - 1);
    const double solve_ms = random.in(0.0, 40.0);
    LayoutTimes times = nothing_timed(layouts.size(), here);
    ByRule::Times times_by_rule(layouts.size(), here);
    std::vector<LayoutRental> rentals(layouts.size());
    std::vector<double> lost(layouts.size(), 0.0);
    // Again on what else was decoded, so that the later ones go by losses, times and trials.
    DecodeWeighing then = w;
    then.reply_tokens = w.ahead;
    for (int step = 0; step < 12; ++step) {
      const auto rates = note_layout_times(layouts, here, solve_ms, then, r, &times, &rentals);
      noted_by_rule(layouts, solve_ms, then, r, &times_by_rule, &lost);
      const LayoutChoice got = weigh_prepared_layouts(layouts, here, solve_ms, then, rates, &times, &rentals);
      prepared_wrong +=
          !prepared_as_by_rule(got, layouts, here, solve_ms, then, r, &times_by_rule, &lost, &tight_cases);
      if (got.timing == MoveTiming::now) {
        ++moves;
        trials += got.trial;
        retried += got.trial && times_by_rule.visits[size_t(got.to)] > 0;
        to_slower += !got.trial && got.to != fastest_layout(prepared_rates(layouts, r, whole_mix(then.recent)), here);
        here = got.to;
      }
      then.mix = random.kinds(r.plans.size(), lookups);
      then.timed = random.timed(r.plans.size(), lookups);
      then.recent = random.kinds(r.plans.size(), lookups);
      then.together = random.count(1, 3);
    }

    const SessionsQuote quote{.current = random.layout_prices(r),
                              .measured = random.layout_prices(r),
                              .move_ms = random.in(0.0, 4000.0)};
    SessionRentals session_rentals;
    double sessions_lost = 0.0;
    for (int step = 0; step < 2; ++step) {
      const LayoutChoice got = weigh_session_layouts(quote, 1, solve_ms, w, r, &session_rentals);
      const double rate = ByRule::rate(r, quote.current, whole_mix(w.recent), w.together);
      const double other = ByRule::rate(r, quote.measured, whole_mix(w.recent), w.together);
      const double move_ms = quote.move_ms + solve_ms;
      bool tight = false;
      const bool move =
          ByRule::leave(&sessions_lost, got, whole_mix(w.mix).tokens, rate, other, move_ms, w.ahead, &tight);
      tight_cases += tight;
      moves += got.timing == MoveTiming::now;
      sessions_wrong += !(got.timing == (move ? MoveTiming::now : MoveTiming::stay) && got.from == 1 &&
                          got.to == w.together && near(got.rate, rate, 1e-12) &&
                          near(got.other, other, 1e-12) && near(got.move_ms, move_ms, 1e-12) && got.ahead == w.ahead &&
                          std::abs(got.lost_ms - (move ? move_ms : sessions_lost)) <= 1e-9 * std::max(1.0, move_ms));
    }
  }
  check(prepared_wrong == 0, "by the rule: 24000 weighings of prepared layouts, " + std::to_string(prepared_wrong) +
                                 " unlike it");
  check(sessions_wrong == 0, "by the rule: 4000 weighings of two counts of sessions, " +
                                 std::to_string(sessions_wrong) + " unlike it");
  check(moves > 500 && moves < 27500 && to_slower > 10 && trials > 100 && retried > 10,
        "by the rule: moves and stays both (" + std::to_string(moves) + " moves, " + std::to_string(to_slower) +
            " of them not to the one priced fastest, " + std::to_string(trials) + " trials, " +
            std::to_string(retried) + " of a layout tried before)");
  check(tight_cases < 40, "by the rule: few cases at a threshold (" + std::to_string(tight_cases) + ")");
}

// The planner over 4000 random feeds and weighings, against the measurements, the layout entered and the loss kept by
// hand.
void test_planner_by_the_rule() {
  Random random;
  const HardwareSpeeds speeds;
  const LayoutRounds r = random.rounds(speeds, 2);
  std::vector<PreparedLayout> layouts = random.layouts(2, r, true);
  // The one leads at the lookup rounds, the other at the rest, so that decoding moves back and forth.
  for (size_t i = 0; i < 2; ++i) {
    for (double& ms : layouts[i].prices.ms) ms = i ? random.in(30.0, 40.0) : random.in(15.0, 25.0);
    for (double& ms : layouts[i].prices.stop_ms) ms = i ? random.in(30.0, 40.0) : random.in(15.0, 25.0);
    for (double& ms : layouts[i].prices.lookup_ms) ms = i ? random.in(15.0, 25.0) : random.in(60.0, 80.0);
    layouts[i].together = layouts[i].prices;
  }
  UnifiedPlanner planner;
  planner.start_workload(true, 7, {7}, 0.0);
  const LayoutsTaken taken = planner.take_decode_layouts(layouts, r, kSolveMs);
  int here = ByRule::rate(r, layouts[1].prices, {}, 1) > ByRule::rate(r, layouts[0].prices, {}, 1) ? 1 : 0;
  check(taken.entered == here, "by the rule: decoding starts in the faster layout");

  MixByKind decoded;
  RoundsTimed timed;
  int cold = 32;  // the rounds still to be read whose times are left out
  double generation_tokens = 0.0;
  std::vector<double> lost(2, 0.0);
  int generations = 0;
  double now = 0.0, at = 0.0, ms = 0.0, session_ms = 0.0;
  int decoding = 0;
  MixByKind recent;  // what the layouts are rated for, and the time it was decoded in
  double recent_ms = 0.0, recent_session_ms = 0.0;
  ByRule::Times times(2, here);
  int wrong = 0, weighings = 0, moves = 0, asked = 0, tight_cases = 0, trials_ended = 0;
  for (int n = 0; n < 4000; ++n) {
    const int kind = random.count(0, 9);
    if (kind < 4) {
      DecodedMix mix = random.mix(r.plans.size(), 2);
      // Runs of replies of one kind of round.
      if ((n / 50) % 2) {
        mix.rounds.assign(mix.rounds.size(), 0.0);
        mix.stopped.assign(mix.stopped.size(), 0.0);
        mix.tokens -= std::exchange(mix.round_tokens, 0.0);
      }
      const int given = random.count(0, 24), rounds = int(ByRule::count(mix));
      const bool told = random.count(0, 9) > 0;  // the device's clock told their times
      read_rounds(planner, mix, given, told);
      planner.generation_decoded(int(mix.tokens), rounds);
      DecodedMix round = mix;
      round.keep(1.0 / std::max(rounds, 1));
      for (int nth = 0; nth < rounds; ++nth) {
        const RoundKind of = given + int(nth * round.tokens) < 16 ? RoundKind::first : RoundKind::later;
        decoded[size_t(of)].add(round);
        if (cold > 0) --cold;
        else if (told) timed[{std::max(decoding, 1), of}].add(round);
      }
      generation_tokens += mix.tokens;
      generations += mix.tokens > 0.0;  // one that gave no token is no reply
    } else if (kind < 7) {
      now += random.count(0, 400);
      const int sessions = random.count(0, 2);
      planner.sessions_decoding(now, sessions);
      ms += decoding > 0 ? now - at : 0.0;
      session_ms += (now - at) * decoding;
      at = now;
      decoding = sessions;
    } else {
      const int budget = random.count(-10, 400);
      // A first output shown, or one that weighs nothing: either way none waits.
      const bool shown = random.count(0, 1);
      int requests = 0;
      const int others = random.count(0, 2);
      const DecodeHomeChoice c =
          planner.weigh_decode_layouts({.beside = others,
                                        .budget = budget,
                                        .request = [&] { return ++requests, PlanRequest{}; },
                                        .rounds = [&] { return r; },
                                        .prices_at = kLayoutPriceContext,
                                        .cache_layers = {},
                                        .objective = {.first_output_weight = shown ? 10.0 : 0.0},
                                        .first_output_shown = shown,
                                        .given = random.count(0, 9)});
      if (whole_mix(decoded).tokens <= 0.0) {
        wrong += c.weighed() || c.drafters || c.moved();
        continue;
      }
      ++weighings;
      DecodeWeighing w{.mix = std::exchange(decoded, {}), .timed = std::exchange(timed, {})};
      w.reply_tokens = generation_tokens / generations;
      w.ahead = std::min(w.reply_tokens, std::max(budget, 0) * 1.0);
      // A round counts e times less for each 16384 decoded since, for the sessions for each 256.
      const double rounds = ByRule::count(whole_mix(w.mix)), share = std::exp(-rounds / 256.0);
      for (size_t k = 0; k < 2; ++k) recent[k].keep(std::exp(-rounds / 16384.0)), recent[k].add(w.mix[k]);
      w.recent = recent;
      recent_ms = share * recent_ms + ms;
      recent_session_ms = share * recent_session_ms + session_ms;
      w.together = recent_ms > 0.0 ? std::max(1, int(std::floor(recent_session_ms / recent_ms + 0.5))) : 0;
      ms = session_ms = 0.0;
      asked += requests;
      wrong += !near(c.weighing.ahead, w.ahead, 1e-12);
      wrong += !near(c.weighing.reply_tokens, w.reply_tokens, 1e-12);
      w.ahead = c.weighing.ahead;
      const bool was_tried = times.trial;
      noted_by_rule(layouts, kSolveMs, w, r, &times, &lost);
      trials_ended += others > 0 && was_tried && !times.trial;
      wrong += !(c.weighed() && same_mix(whole_mix(c.weighing.mix), whole_mix(w.mix)) &&
                 same_times(c.weighing.timed, w.timed) && c.weighing.together == w.together && !c.sessions &&
                 c.weighing.who.others == others && requests == int(w.together > 1 && !times.holds(-1)) &&
                 c.drafters.has_value());
      if (!c.drafters) continue;
      wrong += !prepared_as_by_rule(*c.drafters, layouts, here, kSolveMs, w, r, &times, &lost, &tight_cases);
      wrong += c.once_shown || c.moved() != (c.drafters->timing == MoveTiming::now);
      if (c.moved()) {
        here = c.drafters->to;
        ++moves;
        cold = 32;
        wrong += !c.install || !same_prices(*c.install, layouts[size_t(here)].prices);
      }
      wrong += planner.entered_layout() != here || !(planner.decode_round() == layouts[size_t(here)].round);
    }
  }
  check(wrong == 0, "by the rule: a run of " + std::to_string(weighings) + " weighings, " + std::to_string(wrong) +
                        " checks unlike it");
  check(weighings > 500 && moves >= 4 && asked > 20 && trials_ended > 0,
        "by the rule: " + std::to_string(weighings) + " weighings move " + std::to_string(moves) + " times, ask " + std::to_string(asked) +
            " times for the layouts of two sessions and end " + std::to_string(trials_ended) +
            " trials beside another generation");
  check(tight_cases < 10, "by the rule: few weighings at a threshold (" + std::to_string(tight_cases) + ")");
}

void test_feeds_from_threads() {
  const Load load;
  Home home{load};
  UnifiedPlanner planner;
  planner.start_workload(true, 15, {7, 15}, 0.0);
  planner.take_decode_layouts(load.layouts, load.rounds(), kSolveMs);
  constexpr int kThreads = 4, kEach = 15000;
  feed(planner, plain_rounds(1.0));  // a generation is measured from the first weighing on
  std::atomic<int> ended{0};
  std::vector<std::thread> feeds;
  for (int t = 0; t < kThreads; ++t)
    feeds.emplace_back([&] {
      for (int i = 0; i < kEach; ++i) {
        feed(planner, plain_rounds(1.0));
        (void)planner.decode_round();
      }
      ++ended;
    });
  double tokens = 0.0, now = 0.0;
  bool one_ahead = true;
  while (ended.load() < kThreads) {
    planner.sessions_decoding(now += 1.0, 1);
    const DecodeHomeChoice c = home.weigh(planner, 100);
    tokens += weighed_tokens(c);
    if (c.weighed()) one_ahead = one_ahead && c.weighing.ahead == 1.0;
  }
  for (std::thread& t : feeds) t.join();
  feed(planner, plain_rounds(1.0));
  const DecodeHomeChoice last = home.weigh(planner, 100);
  tokens += weighed_tokens(last);
  check(tokens == double(kThreads * kEach + 2) && one_ahead && last.weighing.ahead == 1.0,
        "threads: every token weighed once (" + std::to_string(int64_t(tokens)) + "), a token a generation ahead");
}

bool same_bits(double a, double b) { return std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b); }

// The mid-decode heat check's schedule and what a reply has left for a move, the numbers and the rules written out.
void test_heat_check_schedule() {
  const std::pair<int, int> next[] = {{0, 64}, {96, 160}, {160, 224}, {224, 313}, {300, 420}, {700, 956}};
  for (const auto& [emitted, want] : next)
    check(next_heat_check_tokens(emitted) == want,
          "heat check: after " + std::to_string(emitted) + " tokens the next at " + std::to_string(want));
  check(rebalance_may_pay(0, 5000) && rebalance_may_pay(200, 136) && !rebalance_may_pay(200, 137) &&
            !rebalance_may_pay(100, 200),
        "heat check: with no limit, or 64 tokens or more of it left");
  check(rebalance_rounds_left(1000, 800, 800) == 200.0 && rebalance_rounds_left(1000, 200, 100) == 400.0 &&
            rebalance_rounds_left(1000, 0, 0) == 1000.0 && rebalance_rounds_left(1000, 200, 0) == 0.0 &&
            rebalance_rounds_left(0, 10, 10) == 0.0,
        "heat check: the rounds left, at the tokens a round gave, one at least");
  int64_t compared = 0, wrong = 0;
  for (int emitted = 0; emitted <= 4096; emitted += emitted < 700 ? 1 : 13) {
    wrong += next_heat_check_tokens(emitted) != emitted + std::clamp((emitted * 2) / 5, 64, 256);
    for (int max_new = -1; max_new <= 4096; max_new += max_new < 64 ? 13 : 61) {
      const int64_t left = max_new > 0 ? std::max<int64_t>(0, max_new - int64_t(emitted)) : 0;
      wrong += rebalance_may_pay(max_new, emitted) == (max_new > 0 && left < 64);
      for (const int rounds : {0, 1, 2, 3, 7, 32, 95, 96, 200, 333, 512}) {
        const double tokens_a_round = std::max(1.0, double(emitted) / double(rounds));
        const double want = max_new > 0 ? double(left) / tokens_a_round : 0.0;
        wrong += !same_bits(rebalance_rounds_left(max_new, emitted, rounds), want);
        ++compared;
      }
    }
  }
  check(wrong == 0 && compared > 500000, "heat check: by the rules written out, " + std::to_string(wrong) + " of " +
                                             std::to_string(compared) + " unlike them");
}

// UnifiedPlanner::heat_check_due: a reply alone with no replan due whose next check's tokens are reached, the one after
// them set then, whatever its limit leaves.
void test_heat_check_due() {
  const UnifiedPlanner planner;
  const auto due = [&planner](HeatCheckLedger* ledger, int emitted, int max_new, bool want, int next) {
    const bool got = planner.heat_check_due(ledger, {.emitted = emitted, .max_new = max_new, .rounds = emitted});
    check(got == want && ledger->next_check_tokens == next,
          "heat check due: at " + std::to_string(emitted) + " of " + std::to_string(max_new) + " tokens, the next at " +
              std::to_string(ledger->next_check_tokens));
  };
  HeatCheckLedger ledger;
  due(&ledger, 95, 0, false, 96);
  check(!planner.heat_check_due(&ledger, {.emitted = 96, .rounds = 96, .batched = true}) &&
            !planner.heat_check_due(&ledger, {.emitted = 96, .rounds = 96, .replan_due = true}) &&
            ledger.next_check_tokens == 96,
        "heat check due: not in a batch nor with a replan due, the next check kept");
  due(&ledger, 96, 0, true, 160);
  due(&ledger, 160, 210, false, 224);
  due(&ledger, 224, 1000, true, 313);

  std::mt19937 rng(5);
  HeatCheckLedger run;
  int emitted = 0, next = 96, asked = 0, wrong = 0, ran = 0;
  for (; asked < 2000; ++asked) {
    if (rng() % 150 == 0) emitted = 0, next = 96, run = {};
    emitted += int(rng() % 40);
    const int max_new = rng() % 2 ? 0 : int(rng() % 4000);
    const bool batched = rng() % 6 == 0, replan_due = rng() % 6 == 0;
    bool want = false;
    if (!batched && !replan_due && emitted >= next) {
      next = emitted + std::clamp((emitted * 2) / 5, 64, 256);
      want = !(max_new > 0 && std::max(0, max_new - emitted) < 64);
    }
    const bool got = planner.heat_check_due(&run, {.emitted = emitted, .max_new = max_new, .rounds = emitted,
                                                   .batched = batched, .replan_due = replan_due});
    wrong += got != want || run.next_check_tokens != next;
    ran += want;
  }
  check(wrong == 0 && ran > 50, "heat check due: by the rule written out, " + std::to_string(wrong) + " of " +
                                    std::to_string(asked) + " round ends unlike it, " + std::to_string(ran) + " due");
}

// UnifiedPlanner::exact_kv_positions: the splits it asks about and the one it keeps, then against the search written
// out.
void test_exact_kv_positions() {
  const UnifiedPlanner planner;
  std::vector<int> probed;
  const auto positions = [&](int ctx, const std::function<std::optional<ContextQuote>(int)>& quote) {
    probed.clear();
    return planner.exact_kv_positions(ctx, [&](int at) { return probed.push_back(at), quote(at); });
  };
  const auto asked = [&](const std::vector<int>& want) { return probed == want; };
  const auto even = [](int) { return ContextQuote{true, 10.0}; };
  const auto slower = [](int at) { return ContextQuote{true, at <= 4096 ? 10.0 : 10.02}; };
  check(positions(32768, even) == 31872 && asked({4096, 18432, 25600, 29184, 30976, 31872}),
        "exact K/V: every split as fast, the most to within 1024 positions");
  check(positions(32768, slower) == 4096 && asked({4096, 18432, 11264, 7680, 5888, 4992}),
        "exact K/V: every other split 0.2% slower, the least");
  check(positions(3000, even) == 3000 && asked({3000}), "exact K/V: a context under the least, whole");
  check(positions(32768, [](int) { return ContextQuote{}; }) == 4096 && asked({4096}),
        "exact K/V: the least split does not fit, no other asked");
  for (const size_t fails : {1, 3}) {
    const auto quote = [&](int) {
      return probed.size() < fails ? std::optional(ContextQuote{true, 10.0}) : std::nullopt;
    };
    check(!positions(32768, quote) && probed.size() == fails, "exact K/V: a quote fails, none asked after it");
  }

  std::mt19937 rng(11);
  int wrong = 0, probes = 0, failed = 0, above = 0;
  constexpr int kCases = 1000;
  for (int i = 0; i < kCases; ++i) {
    const int ctx = 1 + int(rng() % 262144u);
    const uint32_t seed = rng(), fail_in = rng() % 5 == 0 ? 8 : 0, slope = rng() % 3;
    // A split's round: slower with more positions by `slope`, with a noise about the threshold.
    const auto quote = [&](int at) -> std::optional<ContextQuote> {
      const uint32_t noise = (seed ^ uint32_t(at)) * 2654435761u >> 16;
      if (fail_in && noise % fail_in == 0) return std::nullopt;
      return ContextQuote{noise % 11 != 0, 8.0 * (1.0 + slope * 2e-8 * double(at) + 1.5e-3 * double(noise) / 65536.0)};
    };
    const std::optional<int> got = positions(ctx, quote);
    std::vector<int> want_probed;
    double end_ms = 0.0;
    const auto split = [&](int at) -> std::optional<bool> {
      want_probed.push_back(at);
      const std::optional<ContextQuote> q = quote(at);
      if (!q) return std::nullopt;
      if (q->fits) end_ms = q->end_ms;
      return q->fits;
    };
    const auto written = [&]() -> std::optional<int> {
      int kept = std::min(4096, ctx);
      const auto least = split(kept);
      if (!least) return std::nullopt;
      const double least_ms = end_ms;
      for (int over = ctx; *least && over - kept > 1024;) {
        const int mid = kept + (over - kept) / 2;
        const auto ok = split(mid);
        if (!ok) return std::nullopt;
        (*ok && end_ms <= least_ms * 1.001 ? kept : over) = mid;
      }
      return kept;
    };
    const std::optional<int> want = written();
    wrong += got != want || probed != want_probed;
    probes += int(want_probed.size());
    failed += !want;
    above += want && *want > 4096;
  }
  check(wrong == 0, "exact K/V: by the search written out, " + std::to_string(wrong) + " of " + std::to_string(kCases) +
                        " contexts unlike it over " + std::to_string(probes) + " splits asked");
  check(failed > 50 && above > 100, "exact K/V: " + std::to_string(failed) + " failed, " + std::to_string(above) +
                                        " kept more than the least");
}

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// The choice over `quotes`, offered in their order.
FastestRound fastest_of(const std::vector<RoundQuote>& quotes) {
  FastestRound fastest;
  for (size_t i = 0; i < quotes.size(); ++i) fastest.offer(int(i), quotes[i]);
  return fastest;
}

// Quotes are {ms, tokens}.  The greatest rate, of equal ones the first; a first NaN stays, a later one is passed over.
void test_fastest_round() {
  const auto takes = [](const std::vector<RoundQuote>& quotes, int index, double rate) {
    const FastestRound got = fastest_of(quotes);
    return got.index() == index && (std::isnan(rate) ? std::isnan(got.rate()) : same_bits(got.rate(), rate));
  };
  check(takes({}, -1, 0.0), "fastest round: none offered");
  check(takes({{1.0, 1.0}, {1.8, 1.8}}, 0, 1.0), "fastest round: of equal rates the first");
  check(takes({{1.0, 1.0}, {std::nextafter(1.8, 0.0), 1.8}}, 1, std::bit_cast<double>(uint64_t(0x3FF0000000000001))),
        "fastest round: a rate greater by one bit is taken");
  check(takes({{0.30000000000000004, 3.0}, {0.1, 1.0}}, 1, 10.0),
        "fastest round: the rates are compared, not their products");
  check(takes({{1.0, kNaN}, {1.0, 2.0}}, 0, kNaN) && takes({{1.0, 2.0}, {1.0, kNaN}}, 0, 2.0),
        "fastest round: a first NaN stays, a later one replaces nothing");
  check(takes({{0.0, 1.0}, {0.0, 2.0}}, 0, kInf) && takes({{0.0, 0.0}}, 0, kNaN),
        "fastest round: a round of 0 ms");
  check(takes({{4.0, 1.0}, {8.0, 3.0}, {16.0, 6.0}}, 1, 0.375), "fastest round: the middle one, before its equal");
  check(takes({{0.0, 0.0}, {1.0, 1.0}}, 0, kNaN) && takes({{1.0, 1.0}, {0.0, 0.0}, {0.5, 1.0}}, 2, 2.0) &&
            takes({{1.0, 1.0}, {0.0, 1.0}}, 1, kInf),
        "fastest round: 0 ms among others");
  FastestRound first;
  first.offer(0, {7.24, 1.0});
  const bool plain = same_bits(first.rate(), 0.13812154696132597);
  first.offer(1, {2.0, 3.0});
  const bool faster = same_bits(first.rate(), 1.5) && first.index() == 1;
  first.offer(2, {0.5, kNaN});
  check(plain && faster && same_bits(first.rate(), 1.5) && first.index() == 1,
        "fastest round: the rate of the one held, after each offer");
}

// The lookup width: the best narrow one, a wide one only once ready and only above it, each quote asked once where a
// width is narrow.
void test_fastest_lookup() {
  std::vector<int> asked;
  const auto pick = [&asked](const std::vector<int>& widths, const std::vector<RoundQuote>& quotes, int max_lookup,
                             bool wide_ready) {
    asked.assign(widths.size(), 0);
    return fastest_lookup(widths, max_lookup, wide_ready, [&](size_t k) { return ++asked[k], quotes[k]; });
  };
  const std::vector<int> widths{3, 7, 15, 31, 47, 63};
  // A copy whose drafts are each kept with the chance p, at the price of a width no round has timed.
  const auto copy = [&widths](double p) {
    std::vector<RoundQuote> quotes;
    for (const int w : widths) {
      double tokens = 1.0, all = 1.0;
      for (int j = 0; j < w; ++j) tokens += (all *= p);
      quotes.push_back({1.0 + 0.02 * w, tokens});
    }
    return quotes;
  };
  const std::vector<RoundQuote> breaks = copy(0.9), goes_on = copy(0.99);
  check(near(breaks[2].tokens / breaks[2].ms, 6.266908, 1e-6) &&
            near(goes_on[5].tokens / goes_on[5].ms, 20.991306, 1e-6),
        "lookup width: the copies' rates");
  check(pick(widths, breaks, 5, false) == 2 && pick(widths, breaks, 5, true) == 2,
        "lookup width: a copy that breaks off takes 15 drafts, wide rounds ready or not");
  check(pick(widths, goes_on, 5, false) == 2 && asked == std::vector<int>({1, 1, 1, 0, 0, 0}),
        "lookup width: a copy that goes on takes 15 drafts before wide rounds are ready, no wide one asked");
  check(pick(widths, goes_on, 5, true) == 5 && asked == std::vector<int>({1, 1, 1, 1, 1, 1}),
        "lookup width: and 63 once they are, each width asked once");
  check(pick(widths, goes_on, 1, true) == 1 && asked == std::vector<int>({1, 1, 0, 0, 0, 0}),
        "lookup width: no width the proposal does not fill");
  check(pick({3, 7, 15, 31}, {{1, 1}, {2, 4}, {1, 1}, {4, 8}}, 3, true) == 1,
        "lookup width: of equal rates the narrow one");
  check(pick({31, 47}, {{1, 2}, {2, 4}}, 1, false) == 1 && asked == std::vector<int>({0, 0}) &&
            pick({31, 47}, {{1, 2}, {2, 4}}, 1, true) == 1 && asked == std::vector<int>({1, 2}),
        "lookup width: none narrow, the widest filled, of equal rates too");
  check(pick({31, 47}, {{1, 3}, {2, 4}}, 1, true) == 0, "lookup width: none narrow, a faster wide one once ready");
  check(pick(widths, goes_on, -1, true) == -1 && pick(widths, goes_on, -1, false) == -1 &&
            asked == std::vector<int>(6, 0),
        "lookup width: nothing filled, nothing asked");
}

void test_lookup_pays() {
  check(!lookup_pays({1.8, 1.8}, {1.0, 1.0}) && lookup_pays({std::nextafter(1.8, 0.0), 1.8}, {1.0, 1.0}) &&
            !lookup_pays({2.0, 4.0}, {4.0, 8.0}),
        "lookup pays: a tie keeps the controller's round, one bit more does not");
  const RoundQuote copy{1.30, 8.14697981114816};  // 15 drafts, each kept with the chance 0.9
  check(lookup_pays(copy, {10.0, 60.0}) && !lookup_pays(copy, {10.0, 63.0}), "lookup pays: 6.27 tokens a ms");
  check(!lookup_pays({1.0, kNaN}, {1.0, 1.0}) && !lookup_pays({1.0, 1.0}, {1.0, kNaN}), "lookup pays: a NaN does not");
}

void test_run_and_wide_pay() {
  check(wider_paid({20, 10}, {10, 5}) && !wider_paid({20, 9}, {10, 5}) && wider_paid({20, 11}, {10, 5}),
        "wider rounds pay at the narrower ones' tokens a ms");
  check(wider_paid({0, 0}, {kInf, 5}), "wider rounds pay before any is measured");
  const RoundQuote wider{0.30000000000000004, 3}, narrower{0.1, 1};
  check(wider_paid(wider, narrower) && fastest_of({wider, narrower}).index() == 1,
        "wider rounds pay where the products tie, though the quotients do not");
  check(wide_lookups_lose({8, 40}, 1.30) && !wide_lookups_lose({4, 80}, 1.30) && !wide_lookups_lose({1.30, 16}, 1.30),
        "wide lookup rounds lose below a full narrow round's tokens a ms, not at it");
}

// Prices and tokens for the rules below: special values, ordinary ones and copies of those drawn before (ties).
class QuoteDraw {
 public:
  explicit QuoteDraw(uint64_t seed) : rng_(seed) {}
  uint64_t below(uint64_t n) { return rng_() % n; }
  bool flag(uint64_t of_4) { return below(4) < of_4; }
  double value() {
    static const double kSpecial[] = {0.0, -0.0, 5e-324, 1e-3, 0.1, 0.30000000000000004, 1.0, 1.8,
                                      std::nextafter(1.8, 0.0), 2.0, 3.0, 3.9204, 7.24, 1e308, kInf, kNaN};
    const uint64_t kind = below(4);
    double v;
    if (kind < 2) v = kSpecial[below(std::size(kSpecial))];
    else if (kind == 2 || drawn_.empty()) v = 1e-3 + std::ldexp(double(rng_() >> 11), -46);
    else v = drawn_[below(drawn_.size())];
    drawn_.push_back(v);
    return v;
  }
  RoundQuote quote() {
    const double ms = value();
    return {ms, value()};
  }
  std::vector<RoundQuote> quotes(uint64_t n) {
    drawn_.clear();
    std::vector<RoundQuote> out;
    for (uint64_t i = 0; i < n; ++i) out.push_back(quote());
    return out;
  }

 private:
  std::mt19937_64 rng_;
  std::vector<double> drawn_;
};

// Before the first output: the round that brings it soonest for what it takes beyond its tokens' worth.
void test_first_output_round() {
  const auto pick = [](const std::vector<FirstOutputQuote>& quotes, size_t preferred, double weight,
                       double turn_ms = 0.0) { return first_output_round(quotes, preferred, weight, turn_ms); };
  const FirstOutputQuote drafted{{89.1, 4.11}, 1.0}, plain{{73.2, 1.0}, 1.0}, three{{80.0, 3.0}, 1.0};
  check(pick({drafted, plain, three}, 0, 10.0) == 1, "first output: at 10 plain decoding, the soonest");
  check(pick({drafted, plain, three}, 0, 1.0) == 0, "  at 1 what plain decoding loses is worth more");
  check(pick({drafted, plain, three}, 0, 2.0) == 2, "  at 2 the round between them");
  check(pick({drafted, plain, three}, 0, 0.0) == 0 && pick({plain}, 0, 10.0) == 0,
        "  at 0, or with one round, the preferred");
  check(pick({drafted, plain, plain}, 0, 10.0) == 1 && pick({plain, drafted}, 1, 10.0) == 0,
        "  of equal costs the first, whatever the preferred's place");
  check(pick({{{50.0, 2.0}, 1.0}, {{60.0, 4.0}, 1.0}}, 0, 0.1) == 0,
        "first output: a round rated faster than the preferred one saves no whole time by that");
  const FirstOutputQuote host{{173.4, 15.88}, 1.0}, lone{{41.3, 1.0}, 1.0};
  check(pick({host, lone}, 0, 0.2) == 0 && pick({host, lone}, 0, 0.25) == 1,
        "first output: a drafter in host memory gives way from a weight between 0.2 and 0.25");
  const FirstOutputQuote four{{89.1, 4.11}, 0.6}, one{{73.2, 1.0}, 0.25};
  check(pick({four, one}, 0, 10.0) == 0, "first output: tokens away, the drafter's round");
  check(pick({{{40.0, 1.0}, 0.3}, {{40.0, 1.0}, 0.3}}, 1, 10.0) == 1,
        "first output: a round equal to the preferred one, the preferred");
  const FirstOutputQuote many{{173.4, 4.86}, 0.11}, single{{41.3, 1.0}, 0.027};
  check(pick({many, single}, 0, 10.0) == 1 && pick({many, single}, 0, 10.0, 4.0) == 0,
        "first output: rounds of one token pay the host's turn for each");

  // At random: the expected time to the output, summed round by round.
  std::mt19937 rng(11);
  const auto unit = [&] { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); };
  int wrong = 0, moved = 0;
  for (int k = 0; k < 4000; ++k) {
    std::vector<FirstOutputQuote> quotes(2 + rng() % 4);
    for (FirstOutputQuote& q : quotes) q = {{5.0 + 50.0 * unit(), 1.0 + 7.0 * unit()}, 0.05 + 0.95 * unit()};
    const size_t preferred = rng() % quotes.size();
    const double w = 12.0 * unit(), turn = rng() % 2 ? 20.0 * unit() : 0.0;
    const FirstOutputQuote& p = quotes[preferred];
    const auto output_ms = [&](const FirstOutputQuote& q) {
      double ms = q.round.ms;
      for (double waits = 1.0 - q.shows; waits > 1e-14; waits *= 1.0 - p.shows) ms += waits * (turn + p.round.ms);
      return ms;
    };
    const auto extra = [&](const FirstOutputQuote& q) {
      return q.round.ms + turn - (p.round.ms + turn) / p.round.tokens * (q.round.tokens - 1.0);
    };
    std::vector<double> cost;
    for (const FirstOutputQuote& q : quotes)
      cost.push_back(w * (output_ms(q) - output_ms(p)) + std::max(0.0, extra(q) - extra(p)));
    const size_t got = pick(quotes, preferred, w, turn);
    moved += got != preferred;
    wrong += cost[got] > *std::min_element(cost.begin(), cost.end()) + 1e-6;
  }
  check(wrong == 0 && moved > 500, "first output: against the rounds played out: " + std::to_string(moved) +
                                       " of 4000 moved, " + std::to_string(wrong) + " wrong");
}

// Replies played out by the planner's choices before the first output, on one layout.
struct Played {
  double first_ms = 0.0, whole_ms = 0.0;
};
enum class FirstOutputRule {
  planner,  // first_output_round and in_flight_choice, how far off by tokens_to_show
  fastest,  // the fastest round a token; one round in flight on a ring until the output is shown, two elsewhere
};
struct PlayedLayout {
  std::string name;
  std::vector<int> widths;  // of the rounds, 0 plain decoding
  std::vector<double> ms;
  bool ring = false;
  double turn_ms = 0.0;
};
// A reply of `total` tokens that shows its first output with its token `shown`, after the prompt's own token; draft k
// of the reply is accepted where accepts[k], whichever round drafts it.
Played play(const PlayedLayout& on, double acceptance, const std::vector<char>& accepts, int shown, int total,
            double mean, double weight, FirstOutputRule rule) {
  const size_t n = on.ms.size();
  std::vector<RoundQuote> quotes(n);
  FastestRound fastest;
  for (size_t i = 0; i < n; ++i) {
    quotes[i] = {.ms = on.ms[i], .tokens = 1.0};
    for (int k = 1; k <= on.widths[i]; ++k) quotes[i].tokens += std::pow(acceptance, k);
    fastest.offer(int(i), quotes[i]);
  }
  const size_t preferred = size_t(fastest.index());
  const auto shows = [&](size_t i, const FirstOutputWait& wait) {
    double chance = wait.shown_by(1);
    for (int t = 2; t <= on.widths[i] + 1; ++t)
      chance += std::pow(acceptance, t - 1) * (wait.shown_by(t) - wait.shown_by(t - 1));
    return chance;
  };
  const InFlightTimes times{.turn_ms = on.turn_ms, .late_share = on.ring ? 1.0 : 0.0};
  struct Round {
    size_t at;
    double read_ms;  // when it can be read
  };
  std::vector<Round> in_flight;
  Played reply;
  double now = 0.0, device = 0.0;  // when the device is done with what was launched
  for (int given = 1; given < total;) {
    const bool waits = given < shown;
    const FirstOutputWait wait{.weight = waits ? weight : 0.0,
                               .tokens = waits ? tokens_to_show(mean, given) : 0.0,
                               .left = total - given,
                               .turn_ms = on.turn_ms};
    while (in_flight.size() < 2 && given + int(in_flight.size()) < total) {
      size_t next = preferred;
      if (in_flight.empty()) {
        std::vector<FirstOutputQuote> before(n);
        for (size_t i = 0; i < n; ++i) before[i] = {quotes[i], shows(i, wait)};
        if (rule == FirstOutputRule::planner) next = first_output_round(before, preferred, wait.weight, wait.turn_ms);
      } else if (rule == FirstOutputRule::fastest) {
        if (on.ring && waits) break;
      } else {
        LaunchState at;
        at.first_output_shown = !waits;
        at.objective.first_output_weight = weight;
        at.behind = quotes[preferred];
        const size_t ahead = in_flight[0].at;
        at.ahead_shows = waits ? shows(ahead, wait) : 0.0;
        at.ahead_ends = wait.left <= on.widths[ahead] + 1 ? std::pow(acceptance, wait.left - 1) : 0.0;
        if (in_flight_choice(at, times).limit < 2) break;
      }
      device = std::max(now, device) + on.ms[next];
      if (!in_flight.empty() && on.ring) in_flight[0].read_ms += on.ms[next];
      in_flight.push_back({next, device});
    }
    const Round read = in_flight.front();
    in_flight.erase(in_flight.begin());
    int gives = 1;
    while (gives <= on.widths[read.at] && given + gives < total && accepts[size_t(given + gives)]) ++gives;
    given += gives;
    now = std::max(now, read.read_ms);
    if (waits && given >= shown) reply.first_ms = now;
    reply.whole_ms = in_flight.empty() ? now : std::max(now, in_flight[0].read_ms);
    now += on.turn_ms;
  }
  return reply;
}

// Replies whose first output is long in coming (a tool call shown whole at its end), whatever the load's other replies
// have shown so far, at chat's weight.  Against the fastest rounds a token, the reply's end comes at most about a round
// later, what the rounds of few tokens cost while the output could still be near, and the output itself at most about
// one more, held back by a round launched behind the one that shows it.  Against weight 0, whose rounds hide the host's
// turn from the first on, neither comes more than about two later.
void test_long_first_output() {
  const std::vector<PlayedLayout> layouts = {
      {"a ring", {0, 3, 7}, {41.3, 44.5, 48.6}, true, 4.0},
      {"no ring", {0, 3, 7}, {41.3, 44.5, 48.6}, false, 4.0},
      {"a ring, dear rounds", {0, 7}, {73.2, 89.1}, true, 0.5},
      {"a drafter in host memory", {0, 15}, {41.3, 173.4}, true, 4.0},
      {"all on the device", {0, 3, 7}, {10.0, 11.0, 13.0}, false, 0.5},
      {"plain decoding, a ring", {0}, {41.3}, true, 4.0},
  };
  constexpr int kReplies = 400;
  for (const PlayedLayout& on : layouts) {
    const double round_ms = *std::max_element(on.ms.begin(), on.ms.end());
    double first_later = -1e9, end_later = -1e9, beside_0 = -1e9, soonest = 1e9;  // in the layout's dearest rounds
    for (const double acceptance : {0.6, 0.7, 0.8, 0.9})
      for (const double mean : {1.0, 20.0, 200.0})
        for (const int shown : {1, 50, 100, 200, 300})
          for (const int tail : {0, 100}) {
            const int total = shown + tail;
            Played by[3];  // the planner's at weight 10, the fastest rounds', the planner's at weight 0
            std::mt19937_64 rng(7);
            for (int reply = 0; reply < kReplies; ++reply) {
              std::vector<char> accepts(size_t(total) + 1);
              for (char& a : accepts) a = double(rng() >> 11) * 0x1.0p-53 < acceptance;
              const auto add = [&](Played* to, double weight, FirstOutputRule rule) {
                const Played p = play(on, acceptance, accepts, shown, total, mean, weight, rule);
                to->first_ms += p.first_ms / kReplies, to->whole_ms += p.whole_ms / kReplies;
              };
              add(&by[0], 10.0, FirstOutputRule::planner);
              add(&by[1], 10.0, FirstOutputRule::fastest);
              add(&by[2], 0.0, FirstOutputRule::planner);
            }
            const auto first = [&](const Played& than) { return (by[0].first_ms - than.first_ms) / round_ms; };
            const auto end = [&](const Played& than) { return (by[0].whole_ms - than.whole_ms) / round_ms; };
            first_later = std::max(first_later, first(by[1]));
            end_later = std::max(end_later, end(by[1]));
            beside_0 = std::max({beside_0, first(by[2]), end(by[2])});
            soonest = std::min(soonest, first(by[1]));
          }
    check(end_later <= 1.1 && first_later <= 2.2 && beside_0 <= 2.0,
          "a long first output, " + on.name + ": at most " + std::to_string(first_later) + " rounds later, the end " +
              std::to_string(end_later) + ", either " + std::to_string(beside_0) +
              " than at weight 0, and the output up to " + std::to_string(-soonest) + " sooner");
  }
}

// Each choice by tokens a millisecond against its rule written out, on the same seeded quotes.
void test_fastest_round_loops() {
  constexpr int kCases = 100000;
  QuoteDraw draw(20261227);
  // Runs one rule's cases; `same` says whether a case agrees.
  const auto by_rule = [](const std::string& rule, auto&& same) {
    int wrong = 0, first = -1;
    for (int at = 0; at < kCases; ++at)
      if (!same() && ++wrong == 1) first = at;
    check(wrong == 0, rule + ": by the rule written out, " + std::to_string(wrong) + " of " + std::to_string(kCases) +
                          " cases unlike it, the first " + std::to_string(first));
  };
  int ties = 0;

  // A round, or a drafter by its best round: the first eligible one, another only at a greater rate.
  by_rule("fastest round", [&] {
    const std::vector<RoundQuote> quotes = draw.quotes(draw.below(13));
    FastestRound fastest;
    int best = -1;
    double best_rate = 0;
    for (size_t i = 0; i < quotes.size(); ++i) {
      if (!draw.flag(3)) continue;
      fastest.offer(int(i), quotes[i]);
      const double rate = quotes[i].tokens / quotes[i].ms;
      ties += best >= 0 && rate == best_rate;
      if (best < 0 || rate > best_rate) {
        best = int(i);
        best_rate = rate;
      }
    }
    return fastest.index() == best && same_bits(fastest.rate(), best_rate);
  });
  check(ties > kCases / 10, "fastest round: " + std::to_string(ties) + " ties among them");

  // A lookup width: the fastest narrow one, else the widest filled; once ready, a wide one faster than that.  The rate
  // of the one held is taken again at each comparison.
  bool asked_once = true;
  by_rule("lookup width", [&] {
    const std::vector<RoundQuote> quotes = draw.quotes(1 + draw.below(8));
    std::vector<int> widths, asked(quotes.size(), 0);
    for (size_t k = 0; k < quotes.size(); ++k)
      widths.push_back(draw.flag(2) ? 15 + int(draw.below(2)) : 1 + int(draw.below(63)));
    const int max_lookup = int(draw.below(quotes.size() + 1)) - 1;
    const bool wide_ready = draw.flag(2);
    const auto rate = [&quotes](int k) { return quotes[size_t(k)].tokens / quotes[size_t(k)].ms; };
    int pref = -1;
    bool narrow = false;
    for (int k = 0; k <= max_lookup; ++k)
      if (widths[size_t(k)] <= 15) {
        narrow = true;
        if (pref < 0 || rate(k) > rate(pref)) pref = k;
      }
    if (pref < 0) pref = max_lookup;
    if (wide_ready)
      for (int k = 0; k <= max_lookup; ++k)
        if (widths[size_t(k)] > 15 && rate(k) > rate(pref)) pref = k;
    const int got = fastest_lookup(widths, max_lookup, wide_ready, [&](size_t k) { return ++asked[k], quotes[k]; });
    for (size_t k = 0; k < asked.size(); ++k) {
      const bool compared = int(k) <= max_lookup && (widths[k] <= 15 || wide_ready);
      if (narrow && asked[k] != (compared ? 1 : 0)) asked_once = false;
    }
    return got == pref;
  });
  check(asked_once, "lookup width: each width compared asked once, no other");

  // A lookup round against the controller's: a greater rate only, the controller's price no less than 1e-3 ms.
  by_rule("lookup pays", [&] {
    const std::vector<RoundQuote> two = draw.quotes(2);
    const double floored = std::max(1e-3, two[0].ms);
    const bool pays = two[1].tokens / two[1].ms > two[0].tokens / std::max(1e-3, floored);
    return lookup_pays(two[1], {floored, two[0].tokens}) == pays;
  });

  // The stop's first throughput: plain decoding's, or a checkpoint's that has a price and gives more.
  by_rule("first throughput", [&] {
    static const double kPlain[] = {1.0, 0.5, 7.24, 2e-6, kInf};
    const double plain_ms = kPlain[draw.below(std::size(kPlain))];
    const std::vector<RoundQuote> checkpoints = draw.quotes(draw.below(13));
    double best = 1.0 / plain_ms;
    FastestRound fastest;
    fastest.offer(0, {plain_ms, 1.0});
    for (size_t b = 0; b < checkpoints.size(); ++b)
      if (checkpoints[b].ms > 1e-6) {
        best = std::max(best, checkpoints[b].tokens / checkpoints[b].ms);
        fastest.offer(int(b) + 1, checkpoints[b]);
      }
    return same_bits(fastest.rate(), best);
  });

  // Wider rounds against those they replaced: sums that may be none yet, and one round's at 1e-3 ms or more.
  by_rule("wider rounds pay", [&] {
    const std::vector<RoundQuote> two = draw.quotes(2);
    const RoundQuote &wide = two[0], &alt = two[1];
    const bool pays = wide.ms <= 0 || wide.tokens * alt.ms >= alt.tokens * wide.ms;
    const double wide_ms = std::max(1e-3, wide.ms), alt_ms = std::max(1e-3, alt.ms);
    const bool round_pays = wide.tokens * alt_ms >= alt.tokens * wide_ms;
    return wider_paid(wide, alt) == pays && wider_paid({wide_ms, wide.tokens}, {alt_ms, alt.tokens}) == round_pays;
  });
  by_rule("wide lookup rounds lose", [&] {
    const std::vector<RoundQuote> two = draw.quotes(2);
    const double narrow_ms = two[1].ms;
    return wide_lookups_lose(two[0], narrow_ms) == (two[0].tokens / two[0].ms < 16 / narrow_ms);
  });
}
}  // namespace

int main() {
  test_tokens_ahead();
  test_reply_estimates();
  test_move_timing();
  test_tokens_to_show();
  test_ms_weight();
  test_in_flight_choice();
  test_in_flight_times();
  test_conversation_returns();
  test_keeping_ms();
  test_parking_gain();
  test_conversations_to_park();
  test_idle_states_to_park();
  test_idle_parking();
  test_idle_parking_prices();
  test_prepared_arrivals();
  test_parking_loads();
  test_layouts_taken();
  test_summaries_move_to_host();
  test_a_rental_for_each_layout();
  test_a_layout_for_each_kind();
  test_replies_prepare_nothing();
  test_weighed_once_shown();
  test_first_trial_cost();
  test_trial_budget();
  test_trials_within_a_reply();
  test_graph_room_after_a_trial();
  test_beside_another_generation();
  test_what_loads_lose();
  test_chat_moves_back();
  test_replies_timed_against_their_prices();
  test_weighing_measures();
  test_session_layouts_weighed();
  test_weighings_by_the_rule();
  test_planner_by_the_rule();
  test_feeds_from_threads();
  test_heat_check_schedule();
  test_heat_check_due();
  test_exact_kv_positions();
  test_fastest_round();
  test_fastest_lookup();
  test_lookup_pays();
  test_run_and_wide_pay();
  test_fastest_round_loops();
  test_first_output_round();
  test_long_first_output();
  return flyx::test::finish("unified_planner_choices_test");
}
