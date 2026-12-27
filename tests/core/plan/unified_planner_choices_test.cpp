// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The planner's run-time choices (core/plan/unified_planner.h).  Pure CPU:
//   * what a load's replies are taken to be (plan::reply_estimates): the prior, then the means measured; the tokens a
//     generation still decodes (plan::tokens_ahead), and what a reply decoded since a move (plan::decoded_since);
//   * when a layout move is made (plan::move_timing), against the objective written out: now, or once the reply's first
//     output is shown, and at weight 0 by the loss alone, whoever is queued;
//   * the rounds a reply keeps in flight (plan::in_flight_limit), every combination of its facts;
//   * the conversations at rest that leave the device for a request (plan::conversations_to_park,
//     plan::idle_state_saving_ms, UnifiedPlanner::idle_states_to_park), nothing asked where the weights lack no room,
//     each side at its weight, with what keeping them lost the requests admitted before;
//   * the layouts a load takes and the round every work batch is stamped with (UnifiedPlanner::take_decode_layouts,
//     start_workload, whole_budget_round, clear_choices);
//   * a weighing of two prepared layouts at a lone decode home (UnifiedPlanner::weigh_decode_layouts): moves once the
//     loss, with the tokens ahead, pays for them, each layout at what its replies took, the loss kept over a new take;
//     one that waits for the reply's first output changes nothing and loses no measurement;
//   * what a weighing measures: the tokens and the sessions fed since the last, each builder asked only where needed;
//   * the layouts for two counts of sessions weighed (plan::weigh_session_layouts);
//   * both weighings, and the planner over a run of feeds and weighings, against the rules written out here;
//   * feeds from several threads beside weighings: no token lost or counted twice;
//   * the mid-decode heat check's schedule and the rounds a reply has left (plan::next_heat_check_tokens,
//     rebalance_may_pay, rebalance_rounds_left), and the round ends that run it (UnifiedPlanner::heat_check_due),
//     against the rules written out;
//   * the K/V positions --auto keeps exact (UnifiedPlanner::exact_kv_positions), the splits asked and the one kept,
//     against the search written out;
//   * the speculation's choices by tokens a millisecond (plan::FastestRound, fastest_lookup, lookup_pays, wider_paid,
//     wide_lookups_lose), their ties, NaN and 0 ms, against the rules written out, to the bit.
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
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

bool near(double a, double b, double rel) { return std::abs(a - b) <= rel * std::max(std::abs(a), std::abs(b)); }

// A generation that ended in the layout it began in.
void feed(const UnifiedPlanner& planner, const DecodedMix& mix) { planner.generation_decoded(mix, mix); }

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
         a.ms == b.ms && a.lookup_rounds == b.lookup_rounds && a.rounds == b.rounds;
}

void test_decoded_since() {
  const DecodedMix reply{.tokens = 128.0, .lookup_tokens = 60.0, .round_tokens = 68.0, .lookup_rounds = {4.0},
                         .rounds = {10.0}};
  check(round_count(reply) == 14.0 && round_count({}) == 0.0, "since: a mix's rounds, of both kinds");
  check(same_mix(decoded_since(reply, {.tokens = 4.0, .round_tokens = 4.0, .rounds = {3.0}}),
                 {.tokens = 124.0, .lookup_tokens = 60.0, .round_tokens = 64.0, .lookup_rounds = {4.0},
                  .rounds = {7.0}}),
        "since: what came after a move, field by field");
  check(same_mix(decoded_since({.tokens = 30.0, .lookup_tokens = 30.0, .lookup_rounds = {2.0}},
                               {.tokens = 10.0, .lookup_tokens = 5.0, .lookup_rounds = {1.0}}),
                 {.tokens = 20.0, .lookup_tokens = 20.0, .lookup_rounds = {1.0}}),
        "since: the tokens of rounds within the tokens");
  check(same_mix(decoded_since({.tokens = 3.0, .round_tokens = 3.0, .rounds = {2.0}},
                               {.tokens = 5.0, .round_tokens = 5.0, .rounds = {2.0}}),
                 {.rounds = {0.0}}),
        "since: a stop string that takes back tokens given before the move leaves none");
  DecodedMix timed = reply;
  timed.ms = 812.5;
  check(same_mix(decoded_since(timed, {}), timed), "since: no move, all of it");
}

// When a move is made, on summaries' figures: 71.827 ms lost, 0.56115 ms a token, 128 tokens ahead.
void test_move_timing() {
  const auto at = [](double move_ms, const MoveWaiters& who, double lost = 71.827, double waited = 0.0) {
    return move_timing(lost, 0.56115, 128.0, move_ms, who, waited);
  };
  const auto waiting = [](double weight, double unshown, double queued = 0.0) {
    return MoveWaiters{.first_output_weight = weight, .unshown_tokens = unshown, .queued = queued};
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
           a.queued == b.queued;
  };
  check(same(move_waiters(e, chat, /*shown=*/true, 1, 64.0), waiting(0.0, 0.0, 22.0)) &&
            same(move_waiters(e, chat, false, 1, 64.0), waiting(10.0, 8.0, 22.0)) &&
            same(move_waiters(e, chat, false, 1, 5.0), waiting(10.0, 5.0, 22.0)) &&
            same(move_waiters(e, chat, false, 20, 64.0), waiting(10.0, 0.0, 22.0)) &&
            same(move_waiters(e, chat, false, 1, -2.0), waiting(10.0, 0.0, 22.0)),
        "timing: who waits: the queue, and a first output not shown over the tokens until it, within those ahead");
}

void test_in_flight_limit() {
  const UnifiedPlanner planner;
  for (int bits = 0; bits < 16; ++bits) {
    const LaunchState at{.masks_every_round = (bits & 1) != 0,
                         .first_output_shown = (bits & 2) != 0,
                         .decode_ring = (bits & 4) != 0,
                         .chooser_limit = (bits & 8) ? 2 : 1};
    int want = at.chooser_limit;
    if (at.masks_every_round) want = 1;
    if (at.decode_ring && !at.first_output_shown) want = 1;
    check(in_flight_limit(at) == want && planner.in_flight_limit(at) == want,
          "rounds in flight: facts " + std::to_string(bits) + " allow " + std::to_string(want));
  }
}

// Conversations at rest leave where the request beside them gains more than their way out and back costs.
void test_conversations_at_rest_priced() {
  // Three of them; each layer whose room comes free takes 10 ms off each of the request's rounds, and the prompt rows
  // it shares with the one whose session it takes over take `shared` ms.
  int asked = 0;
  const auto park = [](const std::vector<double>& cost, auto&& saved_ms, double lost = 0.0) {
    return conversations_to_park(cost, saved_ms, lost).park;
  };
  auto saved = [&asked](int rounds, std::vector<double> layers, double shared = 0.0) {
    return [&asked, rounds, layers, shared](size_t gone) -> std::optional<double> {
      return ++asked, rounds * 10.0 * layers[gone] + shared;
    };
  };
  const std::vector<double> small{50.0, 50.0, 50.0};
  check(park(small, saved(64, {0, 1, 2, 3})) == 3, "each frees a layer: all of them leave");
  check(park(small, saved(64, {0, 1, 1, 1})) == 1, "one frees all there is: one leaves");
  check(park(small, saved(64, {0, 0, 1, 1})) == 2, "a layer takes the room of two");
  check(park(small, saved(4, {0, 1, 1, 1})) == 0, "a short reply does not pay for one");
  check(park(small, saved(4, {0, 1, 1, 1}, 20.0)) == 1,
        "a short reply that also shares prompt rows with one pays for that one");
  check(park({50.0, 2000.0, 50.0}, saved(64, {0, 1, 2, 3})) == 1,
        "a long history costs more than the layer in its place");
  asked = 0;
  check(park(small, saved(64, {0, 0, 0, 0})) == 0 && asked == 1,
        "no layer comes back with all of them gone: told by one forecast");
  check(park(small, [](size_t) { return std::optional<double>(); }) == 0 &&
            park({}, saved(64, {0})) == 0,
        "no forecast, or none at rest: none leaves");

  // What keeping them lost before counts beside what they would save this request.
  const auto one = saved(4, {0, 1, 1, 1});
  const IdleParking kept = conversations_to_park(small, one, 9.0);
  check(kept.park == 0 && kept.saved_ms == 40.0 && kept.cost_ms == 150.0,
        "40 ms saved and 9 ms lost before do not pay for 50: what keeping them loses this request is told");
  const IdleParking left = conversations_to_park(small, one, 11.0);
  check(left.park == 1 && left.saved_ms == 40.0 && left.cost_ms == 50.0, "with 11 ms lost before they do");
  asked = 0;
  check(park(small, saved(64, {0, 0, 0, 0}), 1e6) == 0 && asked == 1,
        "whatever was lost before, none leaves for a request that saves nothing");
}

void test_idle_state_saving() {
  IdleStates idle{.holds_layers = false, .reply_tokens = 64, .round_ms = 100.0, .prompt_row_ms = 0.5};
  check(idle_state_saving_ms(idle, {.round_ms = 90.0, .shared_rows = 40}, 64.0) == 660.0,
        "idle states: 64 rounds 10 ms faster and 40 prompt rows of 0.5 ms");
  idle.objective.first_output_weight = 10.0;
  check(idle_state_saving_ms(idle, {.round_ms = 90.0, .shared_rows = 40}, 64.0) == 860.0,
        "idle states: the prompt rows come before the first output, at its weight");
  check(parking_rounds({}, 500) == 64.0 && parking_rounds({}, 4) == 4.0 && parking_rounds({}, -1) == 0.0 &&
            parking_rounds({.decode_rounds = 12.5}, 500) == 12.5,
        "idle states: the rounds a reply takes, within the tokens it may decode");
  check(parking_cost_ms({5.0, 4.0, 2.0}, 1.0, 1.0) == 11.0 && parking_cost_ms({5.0, 4.0, 2.0}, 12.0, 3.0) == 78.0,
        "idle states: the way out at one weight, the way back and the rows at the other");
}

void test_idle_states_to_park() {
  UnifiedPlanner planner;
  int listed = 0, quoted = 0;
  bool solves = false;  // the quote also asks the planner itself for a layout, as Engine::fits_shared_kv does
  // The request's round takes 100 ms, 10 less for each layer that comes back with the first `gone` parked.
  const auto park = [&](int reply_tokens, const std::vector<double>& round_trip_ms, const std::vector<double>& layers,
                        int shared_rows = 0, bool holds_layers = false) {
    listed = quoted = 0;
    return planner
        .idle_states_to_park(
            {.holds_layers = holds_layers, .reply_tokens = reply_tokens, .round_ms = 100.0, .prompt_row_ms = 0.5},
            [&] {
              ++listed;
              std::vector<StateRoundTrip> trips;
              for (const double ms : round_trip_ms) trips.push_back({.save_ms = 0.5 * ms, .load_ms = 0.5 * ms});
              return trips;
            },
            [&](size_t gone) -> std::optional<IdleStateQuote> {
              ++quoted;
              if (solves && planner.solve_decode_layout(PlanRequest{}, 1).ok) return std::nullopt;
              if (layers.empty()) return std::nullopt;
              return IdleStateQuote{.round_ms = 100.0 - 10.0 * layers[gone], .shared_rows = shared_rows};
            })
        .parking.park;
  };
  const std::vector<double> small{50.0, 50.0, 50.0};
  check(park(64, small, {0, 1, 2, 3}, 0, /*holds_layers=*/true) == 0 && listed == 0 && quoted == 0,
        "idle states: every layer held, nothing listed, nothing quoted");
  check(park(64, {}, {0}) == 0 && listed == 1 && quoted == 0, "idle states: none at rest, nothing quoted");
  for (const bool reenter : {false, true}) {
    solves = reenter;
    const std::string how = reenter ? " (its quote solving on the same planner)" : "";
    check(park(64, small, {0, 1, 2, 3}) == 3 && listed == 1, "idle states: each frees a layer, all leave" + how);
    check(park(500, small, {0, 1, 2, 3}) == 3, "idle states: a longer reply, the same" + how);
    check(park(64, small, {0, 1, 1, 1}) == 1, "idle states: one frees all there is" + how);
    check(park(64, small, {0, 0, 1, 1}) == 2, "idle states: a layer takes the room of two" + how);
    check(park(4, small, {0, 1, 1, 1}) == 0, "idle states: a short reply does not pay" + how);
    check(park(4, small, {0, 1, 1, 1}, 40) == 1, "idle states: with 40 shared prompt rows it pays for one" + how);
    check(park(64, {50.0, 2000.0, 50.0}, {0, 1, 2, 3}) == 1, "idle states: a long history stays" + how);
    check(park(64, small, {0, 0, 0, 0}) == 0 && quoted == 1, "idle states: no layer comes back, one quote" + how);
    check(park(64, small, {}) == 0 && quoted == 3, "idle states: no quote known, none leaves" + how);
  }
}

// Two conversations at rest, each 5 ms out, 5 back and 2 of rows, beside requests of 128 tokens whose round takes 10
// ms, 9.5 with the first gone, 9.2 with both.
struct AtRest {
  double weight = 0.0, queued = 0.0;
  bool any = true, holds_layers = false, priced = true;
  IdleChoice ask(const UnifiedPlanner& planner) const {
    return planner.idle_states_to_park(
        {.holds_layers = holds_layers, .reply_tokens = 128, .round_ms = 10.0, .prompt_row_ms = 0.5,
         .objective = {.first_output_weight = weight}, .queued = queued},
        [&]() -> std::optional<std::vector<StateRoundTrip>> {
          if (!priced) return std::nullopt;
          return std::vector<StateRoundTrip>(any ? 2 : 0, {5.0, 5.0, 2.0});
        },
        [](size_t gone) { return std::optional(IdleStateQuote{.round_ms = gone == 2 ? 9.2 : 9.5}); });
  }
};

void test_idle_parking() {
  const auto close = [](double a, double b) { return std::abs(a - b) < 1e-9; };
  {
    UnifiedPlanner planner;
    const IdleChoice c = AtRest{}.ask(planner);
    check(c.parking.park == 2 && close(c.parking.saved_ms, 51.2) && c.parking.cost_ms == 24.0 && c.at_rest == 2 &&
              c.rounds == 64.0 && c.now_weight == 1.0 && c.back_weight == 1.0 && c.lost_ms == 0.0,
          "parking: by whole time under the prior, 64 rounds 0.8 ms faster pay for two states' 24 ms");
  }
  {
    // A first output that weighs 10, for the request and those the states come back for: 132 cost-ms a state.
    UnifiedPlanner planner;
    planner.start_workload(false, 0, {}, 10.0);
    const AtRest chat{.weight = 10.0};
    const IdleChoice first = chat.ask(planner);
    check(first.parking.park == 0 && close(first.parking.saved_ms, 51.2) && first.parking.cost_ms == 264.0 &&
              first.now_weight == 11.0 && first.back_weight == 11.0,
          "parking: at weight 10 one request's rounds do not pay for a state's way");
    // An admission that waits for room asks again, and loses nothing meanwhile.
    check(chat.ask(planner).lost_ms == 0.0, "parking: a request that is not admitted has lost nothing");
    AtRest none = chat, held = chat, unpriced = chat;
    none.any = false;
    held.holds_layers = true;
    unpriced.priced = false;
    // Never admitted (cancelled as it waited): the next one, whose layout holds every layer, is not charged for it.
    (void)held.ask(planner);
    planner.request_admitted();
    check(chat.ask(planner).lost_ms == 0.0, "parking: what was asked for another request is not the admitted one's");
    planner.request_admitted();
    planner.request_admitted();
    const IdleChoice second = chat.ask(planner);
    check(second.parking.park == 0 && close(second.lost_ms, 51.2),
          "parking: admitted, what keeping them lost it is counted once");
    planner.request_admitted();
    const IdleChoice unknown = unpriced.ask(planner);
    check(unknown.parking.park == 0 && unknown.at_rest == 0, "parking: some at rest without a price, none leaves");
    planner.request_admitted();
    // 102.4 lost before: 32 more pay for the first, 51.2 not for both.
    const IdleChoice third = chat.ask(planner);
    check(third.parking.park == 1 && close(third.lost_ms, 102.4) && close(third.parking.saved_ms, 32.0) &&
              third.parking.cost_ms == 132.0,
          "parking: the third request's rounds pay with what the two before lost");
    planner.request_admitted();
    check(chat.ask(planner).lost_ms == 0.0, "parking: one left, the loss starts over");
    // A loss, then none at rest.
    planner.request_admitted();
    (void)held.ask(planner);
    planner.request_admitted();
    check(close(chat.ask(planner).lost_ms, 51.2), "parking: a request whose layout holds every layer loses nothing");
    check(none.ask(planner).parking.park == 0 && chat.ask(planner).lost_ms == 0.0,
          "parking: none at rest, the loss is forgotten");
  }
  {
    UnifiedPlanner planner;
    planner.reply_begun({});
    const IdleChoice c = AtRest{.weight = 10.0}.ask(planner);
    check(c.parking.park == 0 && c.parking.cost_ms == 124.0 && c.back_weight == 1.0,
          "parking: the way out holds up this request, the way back those that come, which weigh nothing here");
  }
  {
    UnifiedPlanner planner;
    const IdleChoice c = AtRest{.queued = 11.0}.ask(planner);
    check(c.parking.park == 0 && c.now_weight == 12.0 && c.parking.cost_ms == 134.0,
          "parking: a chat request queued behind it waits for the way out too");
  }
  {
    UnifiedPlanner planner;
    feed(planner, {.tokens = 40.0, .rounds = {13.0}});
    const IdleChoice c = AtRest{}.ask(planner);
    check(c.parking.park == 0 && c.rounds == 13.0 && close(c.parking.saved_ms, 10.4),
          "parking: replies measured at 13 rounds save 10.4 ms, less than one state's 12");
  }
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
    in_host.round = {.sessions = 1, .round_width = 15, .cls = ReplyClass::undrafted};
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
  return a.ms == b.ms && a.lookup_ms == b.lookup_ms;
}

// 128 tokens each: a summary copied by 7 lookup rounds and 2 of DFlash2's, a chat decoded by plain rounds, the same by
// DFlash2's; a token of each came from no round.
DecodedMix summary() {
  return {.tokens = 128.0, .lookup_tokens = 98.0, .round_tokens = 29.0, .lookup_rounds = {0.0, 7.0},
          .rounds = {0.0, 2.0}};
}
DecodedMix plain_chat() { return {.tokens = 128.0, .round_tokens = 127.0, .rounds = {127.0, 0.0}}; }
DecodedMix drafted_chat() { return {.tokens = 128.0, .round_tokens = 127.0, .rounds = {0.0, 32.0}}; }
// `mix` decoded alone in `layout` in `factor` times its rounds' prices there.
DecodedMix timed_in(const PreparedLayout& layout, DecodedMix mix, double factor = 1.0) {
  mix.ms = factor * rounds_ms(mix, layout.prices.ms, layout.prices.lookup_ms, 1);
  return mix;
}

// A lone decode home whose planner requests are refused (they carry no manifest), counting what is asked of it.
struct Home {
  const Load& load;
  int requests = 0, round_asks = 0;
  ReplyObjective objective = {};
  bool shown = true;
  int given = 0;
  DecodeHomeChoice weigh(UnifiedPlanner& planner, int budget) {
    requests = round_asks = 0;
    return planner.weigh_decode_layouts({.budget = budget,
                                         .request = [this] { return ++requests, PlanRequest{}; },
                                         .rounds = [this] { return ++round_asks, load.rounds(); },
                                         .prices_at = kLayoutPriceContext,
                                         .cache_layers = {},
                                         .objective = objective,
                                         .first_output_shown = shown,
                                         .given = given});
  }
};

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
            taken.layouts[1].round == load.layouts[1].round && !taken.layouts[0].pass.quoted,
        "taken: decoding starts with the drafter's weights held, the rates and moves its line prints");
  const LayoutsTaken few = planner.take_decode_layouts(load.layouts, load.rounds(kFewTokens), kSolveMs);
  check(few.entered == 1 && planner.decode_round() == load.layouts[1].round,
        "taken: a chain of few tokens, decoding starts with them in host memory");

  std::vector<PreparedLayout> cut = {load.layouts[1]};
  cut[0].round.pass_room_mib = 512;
  cut[0].pass.quoted = true;
  cut[0].pass.pass_rows = 2048;
  const LayoutsTaken lone = planner.take_decode_layouts(cut, load.rounds(), kSolveMs);
  check(lone.entered == 0 && lone.rates.empty() && lone.layouts.size() == 1 && lone.layouts[0].pass.pass_rows == 2048 &&
            planner.decode_round().pass_room_mib == 512,
        "taken: one layout, nothing rated, its prompt pass's quote carried");
  DecodeLayoutRound whole = cut[0].round;
  whole.pass_room_mib = 0;
  check(planner.whole_budget_round(ReplyClass::undrafted) == whole &&
            planner.whole_budget_round(ReplyClass::drafted) == load.layouts[0].round,
        "taken: a class's round on the whole budget, whatever room the entered layout leaves");

  // A load's start leaves what was measured; the close does not.
  Home home{load};
  feed(planner, summary());
  planner.start_workload(false, 0, {7, 15}, 0.0);
  check(planner.prepared_layouts().empty() && planner.entered_layout() == 0 &&
            planner.decode_round() == DecodeLayoutRound{.sessions = 1, .round_width = 0, .cls = ReplyClass::undrafted},
        "taken: a load without a drafter, plain decoding's round stamped");
  const DecodeHomeChoice kept = home.weigh(planner, 100);
  check(kept.weighed() && kept.weighing.mix.tokens == 128.0 && !kept.drafters && !kept.moved() &&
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
  // Budget 0: no token ahead.  128 / 810.627 tokens a ms held, 128 / 738.8 in host memory: 71.827 ms lost a reply.
  feed(planner, timed_in(load.layouts[0], summary()));
  const DecodeHomeChoice first = home.weigh(planner, 0);
  check(first.weighed() && !first.moved() && !first.sessions && !first.taken && first.drafters.has_value() &&
            home.requests == 0 && home.round_asks == 1,
        "summaries: weighed on the load's rounds asked once, the plan request never");
  if (!first.drafters) return;
  const LayoutChoice& c = *first.drafters;
  check(c.timing == MoveTiming::stay && c.from == 0 && c.to == 1 && c.from_class == ReplyClass::drafted &&
            c.to_class == ReplyClass::undrafted && near(c.rate, 0.157902, 1e-5) && near(c.other, 0.173254, 1e-5) &&
            c.factor == 1.0 && c.other_factor == 1.0 && c.move_ms == 76.0 && near(c.lost_ms, 71.827, 1e-4) &&
            c.ahead == 0.0,
        "summaries: 71.8 ms lost of a 76 ms move with its solve: stay");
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
  check(at_once.weighing.ahead == 128.0 && at_once.moved(),
        "summaries: with a reply as long ahead the first weighing moves");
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
    p->sessions_decoding(0.0, 1);
    p->sessions_decoding(500.0, 0);
    feed(*p, timed_in(load.layouts[0], summary(), 1.02));
  }
  home.shown = false;
  // Still not shown: asked again, the same.  88.04 ms: 71.827 at the layout's prices, whose rounds took 1.02 times
  // them.
  for (int again = 0; again < 2; ++again) {
    const DecodeHomeChoice waits = home.weigh(planner, 128);
    check(waits.once_shown && !waits.moved() && waits.weighed() && waits.drafters &&
              waits.drafters->timing == MoveTiming::once_shown && waits.weighing.who.first_output_weight == 10.0 &&
              waits.weighing.together == 1 && near(waits.drafters->factor, 1.02, 1e-12) &&
              near(waits.drafters->lost_ms, 88.04, 1e-3),
          "once shown: 88 ms lost and as much ahead pay for the move, not before the first output (" +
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
  check(alike.drafters && moves.drafters && moves.weighing.mix.tokens == 136.0 &&
            same_mix(moves.weighing.mix, alike.weighing.mix) && same_mix(moves.weighing.timed, alike.weighing.timed) &&
            moves.weighing.together == alike.weighing.together && moves.drafters->rate == alike.drafters->rate &&
            moves.drafters->other == alike.drafters->other && moves.drafters->factor == alike.drafters->factor,
        "once shown: weighed on all that was measured, as where no weighing waited");
  check(!home.weigh(planner, 100).weighed(), "once shown: weighed once, nothing is left");

  // The wait was acted on: a chat, which the layout moved to is the slower for, waits anew, though it lost 2377 ms and
  // a move would pay at once.
  feed(planner, plain_chat());
  home.shown = false;
  const auto chat_waits = [&] {
    const DecodeHomeChoice c = home.weigh(planner, 128);
    return c.once_shown && c.drafters && c.drafters->from == 1 && c.drafters->lost_ms > 11.0 * 146.0;
  };
  check(chat_waits(), "once shown: after a wait that ended in the move, the next move waits too");
  // Nor is it made because others ended meanwhile: a reply cancelled before its first token, a short one beside it.
  feed(planner, {});
  feed(planner, {.tokens = 8.0, .round_tokens = 8.0, .rounds = {8.0, 0.0}});
  check(chat_waits(), "once shown: another reply's end does not end the wait");
  // Another 128 tokens, 2377 ms more: past the 1460 the wait saves.
  feed(planner, plain_chat());
  check(home.weigh(planner, 128).moved(), "once shown: a wait that has lost what it saves ends");

  // Replies whose first output is their last token (a tool call shown whole) never ask again: the loss ends the wait.
  UnifiedPlanner whole_replies;
  whole_replies.take_decode_layouts(load.layouts, load.rounds(), kSolveMs);
  home.shown = false;
  int waited = 0, reply = 0;
  double lost = 0.0;
  for (; reply < 100; ++reply) {
    feed(whole_replies, {.tokens = 64.0, .lookup_tokens = 49.0, .round_tokens = 15.0, .lookup_rounds = {0.0, 3.5},
                         .rounds = {0.0, 1.0}});
    whole_replies.note_first_shown(64);
    const DecodeHomeChoice c = home.weigh(whole_replies, 64);
    if (c.moved()) break;
    if (c.drafters) lost = c.drafters->lost_ms;
    waited += c.once_shown;
  }
  check(waited > 5 && reply < 100 && lost < 11.0 * 76.0,
        "once shown: " + std::to_string(waited) + " waits in vain, moved at reply " + std::to_string(reply + 1) +
            " with " + std::to_string(lost) + " ms lost, within the move at that output's weight");

  // A first output that weighs nothing waits for none: the move is made at the home.
  UnifiedPlanner whole;
  whole.take_decode_layouts(load.layouts, load.rounds(), kSolveMs);
  feed(whole, summary());
  home.shown = false;
  home.objective = {};
  check(home.weigh(whole, 128).moved(), "once shown: at weight 0 the move is made at once");

  // Moved in the middle of a reply: what it decodes since is the new layout's.
  UnifiedPlanner middle;
  middle.generation_decoded(summary(), {.tokens = 20.0, .round_tokens = 20.0, .rounds = {0.0, 5.0}});
  const DecodeHomeChoice rest = home.weigh(middle, 500);
  check(rest.weighing.mix.tokens == 20.0 && rest.weighing.ahead == 128.0,
        "once shown: a reply's tokens before its move count for its length, not against the layout it moved to");
}

void test_chat_moves_back() {
  const Load load;
  Home home{load};
  UnifiedPlanner planner;
  planner.take_decode_layouts(load.layouts, load.rounds(kFewTokens), kSolveMs);
  feed(planner, timed_in(load.layouts[1], plain_chat()));
  const DecodeHomeChoice c = home.weigh(planner, 0);
  check(c.moved() && c.drafters && c.drafters->from == 1 && c.drafters->to == 0 && c.drafters->move_ms == 146.0 &&
            near(c.drafters->rate, 0.0242131, 1e-5) && near(c.drafters->other, 0.044, 1e-5) &&
            planner.decode_round() == load.layouts[0].round,
        "chat by plain rounds in host memory: 2377 ms lost, back to the drafter's weights held at once");
}

void test_replies_timed_against_their_prices() {
  const Load load;
  Home home{load};
  const auto in_host = [&](UnifiedPlanner& p, double factor) {
    feed(p, timed_in(load.layouts[1], summary(), factor));
    return home.weigh(p, 0);
  };
  UnifiedPlanner slow, slower_a_bit, close;
  for (UnifiedPlanner* p : {&slow, &slower_a_bit, &close})
    p->take_decode_layouts(load.layouts, load.rounds(kFewTokens), kSolveMs);
  const DecodeHomeChoice c = in_host(slow, 3.2);
  check(c.moved() && c.drafters && near(c.drafters->factor, 3.2, 1e-12) && near(c.drafters->rate, 0.0541419, 1e-5) &&
            c.drafters->other_factor == 1.0,
        "timed at 3.2x its prices, the layout in host memory loses 1553 ms a summary: moved");
  const DecodeHomeChoice stays = in_host(close, 1.05);
  check(!stays.moved() && stays.drafters && near(stays.drafters->rate, 0.165004, 1e-5) &&
            stays.drafters->lost_ms == 0.0,
        "timed at 1.05x, it still leads: nothing lost");
  const DecodeHomeChoice first = in_host(slower_a_bit, 1.2);
  check(!first.moved() && first.drafters && near(first.drafters->lost_ms, 75.93, 1e-3), "timed at 1.2x: 75.9 ms lost");
  // Taken again: nothing timed in the layouts, the loss as it was.
  slower_a_bit.take_decode_layouts(load.layouts, load.rounds(kFewTokens), kSolveMs);
  const DecodeHomeChoice again = in_host(slower_a_bit, 1.1);
  check(!again.moved() && again.drafters && near(again.drafters->factor, 1.1, 1e-12) &&
            near(again.drafters->lost_ms, 77.98, 1e-3),
        "layouts taken again: their factors start over, the rental's loss does not");
  const DecodeHomeChoice pays = in_host(slower_a_bit, 1.3);
  check(pays.moved() && near(pays.drafters->factor, 1.2, 1e-12), "  the next reply's loss pays with it");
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
  const DecodeHomeChoice alone = home.weigh(planner, 64);
  check(alone.weighing.together == 1 && alone.weighing.mix.tokens == 128.0 && home.requests == 0,
        "measured: one session, the workload's: no other layout asked for");
  feed(planner, summary());
  planner.sessions_decoding(3000.0, 0);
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
  const DecodeWeighing w{.mix = drafted_chat(), .timed = {}, .ahead = 64.0, .together = 2};
  LayoutRental rental;
  const LayoutChoice c = weigh_session_layouts(quote, 1, kSolveMs, w, load.rounds(), &rental);
  // 128 / (32 x 178.2 / 2 + 1 / 0.044) and 128 / (32 x 120 / 2 + 120 / 7.8408): 7.333 ms a token.
  check(c.timing == MoveTiming::now && c.from == 1 && c.to == 2 && near(c.rate, 0.0445384, 1e-5) &&
            near(c.other, 0.0661395, 1e-5) &&
            c.move_ms == 210.0 && c.lost_ms == 210.0 && c.ahead == 64.0,
        "sessions: a pair's chat pays for the layout solved for two");
  SessionsQuote dear = quote;
  dear.move_ms = 5000.0;
  LayoutRental kept;
  const LayoutChoice stays = weigh_session_layouts(dear, 1, kSolveMs, w, load.rounds(), &kept);
  check(stays.timing == MoveTiming::stay && near(stays.lost_ms, 938.62, 1e-4) && kept.lost_ms() == stays.lost_ms,
        "sessions: a dearer move waits, the loss kept without the tokens ahead");
  kept.forget();
  check(kept.lost_ms() == 0.0, "sessions: forgotten");
}

// The rules of both weighings written out, with nothing of the planner's.
struct ByRule {
  struct Layout {
    std::vector<double> ms, lookup_ms, move_ms;
    double took = 0.0, priced = 0.0;
  };
  static double at_prices(const std::vector<double>& counts, const std::vector<double>& ms) {
    double sum = 0.0;
    for (size_t i = 0; i < counts.size() && i < ms.size(); ++i) sum += counts[i] * ms[i];
    return sum;
  }
  // Tokens a ms for `sessions` sessions, each round shared by them, no kind of round slower than the best chain.
  static double rate(const LayoutRounds& r, const std::vector<double>& ms, const std::vector<double>& lookup_ms,
                     const DecodedMix& mix, int sessions) {
    double chain = 0.0;
    for (size_t i = 0; i < ms.size(); ++i)
      if (!r.plans[i].draft_tree) chain = std::max(chain, r.plans[i].tokens / ms[i]);
    chain *= sessions;
    if (chain <= 0.0) return 0.0;
    if (mix.tokens <= 0.0) return chain;
    const double lookups = std::min(at_prices(mix.lookup_rounds, lookup_ms) / sessions, mix.lookup_tokens / chain);
    const double others = std::min(at_prices(mix.rounds, ms) / sessions, mix.round_tokens / chain);
    const double rest = std::max(0.0, mix.tokens - mix.lookup_tokens - mix.round_tokens) / chain;
    return lookups + others + rest > 0.0 ? mix.tokens / (lookups + others + rest) : chain;
  }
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
  DecodedMix mix(size_t plans, size_t lookups) {
    DecodedMix m;
    // Some mixes count rounds past the prices.
    for (size_t i = 0; i < lookups + size_t(count(0, 1)); ++i) m.lookup_rounds.push_back(count(0, 20));
    for (size_t i = 0; i < plans + size_t(count(0, 1)); ++i) m.rounds.push_back(count(0, 40));
    for (const double n : m.lookup_rounds) m.lookup_tokens += n * count(1, 16);
    for (const double n : m.rounds) m.round_tokens += n * count(1, 6);
    m.tokens = m.lookup_tokens + m.round_tokens + count(0, 3);
    if (count(0, 2)) m.ms = in(1.0, 40.0) * m.tokens;
    return m;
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
                    .cls = i ? ReplyClass::undrafted : ReplyClass::drafted};
      v[i].prices = {.ms = prices(r.plans.size()), .lookup_ms = prices(r.lookup_widths.size())};
      v[i].together = v[i].prices;
      if (v[i].round.sessions > 1)
        v[i].together = {.ms = prices(r.plans.size()), .lookup_ms = prices(r.lookup_widths.size())};
      for (size_t j = 0; j < n; ++j) v[i].move_ms.push_back(i == j ? 0.0 : in(1.0, 400.0));
    }
    return v;
  }
};

// A choice of prepared layouts against the rule on the same inputs: the reply timed noted, every layout at what its
// replies took, the fastest other, the rental.
bool prepared_as_by_rule(const LayoutChoice& got, const std::vector<PreparedLayout>& layouts, int here,
                         double solve_ms, const DecodeWeighing& w, const LayoutRounds& r,
                         std::vector<ByRule::Layout>* times, double* lost, int* tight_cases) {
  ByRule::Layout& in = (*times)[size_t(here)];
  const LayoutRoundPrices& p = layouts[size_t(here)].prices;
  const double priced = ByRule::at_prices(w.timed.lookup_rounds, p.lookup_ms) + ByRule::at_prices(w.timed.rounds, p.ms);
  if (w.timed.ms > 0.0 && priced > 0.0) in.took += w.timed.ms, in.priced += priced;
  std::vector<double> rates, factors;
  int there = -1;
  for (size_t i = 0; i < layouts.size(); ++i) {
    const PreparedLayout& l = layouts[i];
    factors.push_back((*times)[i].priced > 0.0 ? (*times)[i].took / (*times)[i].priced : 1.0);
    rates.push_back(ByRule::rate(r, l.together.ms, l.together.lookup_ms, w.mix, l.round.sessions) / factors[i]);
    if (int(i) != here && (there < 0 || rates[i] > rates[size_t(there)])) there = int(i);
  }
  const double move_ms = layouts[size_t(here)].move_ms[size_t(there)] + solve_ms;
  bool tight = false;
  const bool move =
      ByRule::leave(lost, got, w.mix.tokens, rates[size_t(here)], rates[size_t(there)], move_ms, w.ahead, &tight);
  *tight_cases += tight;
  return got.timing == (move ? MoveTiming::now : MoveTiming::stay) && got.from == here && got.to == there &&
         got.from_class == layouts[size_t(here)].round.cls && got.to_class == layouts[size_t(there)].round.cls &&
         near(got.rate, rates[size_t(here)], 1e-12) && near(got.other, rates[size_t(there)], 1e-12) &&
         near(got.factor, factors[size_t(here)], 1e-12) && near(got.other_factor, factors[size_t(there)], 1e-12) &&
         near(got.move_ms, move_ms, 1e-12) && got.ahead == w.ahead &&
         std::abs(got.lost_ms - (move ? move_ms : *lost)) <= 1e-9 * std::max(1.0, move_ms);
}

void test_weighings_by_the_rule() {
  Random random;
  const HardwareSpeeds speeds;
  int prepared_wrong = 0, sessions_wrong = 0, moves = 0, tight_cases = 0;
  for (int n = 0; n < 2000; ++n) {
    const LayoutRounds r = random.rounds(speeds, size_t(random.count(0, 3)));
    const size_t lookups = r.lookup_widths.size();
    DecodeWeighing w{.mix = random.mix(r.plans.size(), lookups),
                     .timed = random.mix(r.plans.size(), lookups),
                     .ahead = random.count(0, 1) ? random.in(0.0, 500.0) : 0.0,
                     .together = random.count(2, 4),
                     .who = {.queued = double(random.count(0, 3))}};
    // No first output waits: neither the queue nor the tokens until it decide anything.
    if (random.count(0, 1)) w.who.unshown_tokens = random.in(0.0, w.ahead);
    const std::vector<PreparedLayout> layouts = random.layouts(size_t(random.count(2, 3)), r, false);
    const int here = random.count(0, int(layouts.size()) - 1);
    const double solve_ms = random.in(0.0, 40.0);
    std::vector<LayoutTimes> times(layouts.size());
    std::vector<ByRule::Layout> times_by_rule(layouts.size());
    LayoutRental rental;
    double lost = 0.0;
    // Twice, so that the second goes by a loss and a factor.
    for (int step = 0; step < 2; ++step) {
      const LayoutChoice got = weigh_prepared_layouts(layouts, here, solve_ms, w, r, &times, &rental);
      prepared_wrong +=
          !prepared_as_by_rule(got, layouts, here, solve_ms, w, r, &times_by_rule, &lost, &tight_cases);
      moves += got.timing == MoveTiming::now;
    }

    const SessionsQuote quote{.current = {.ms = random.prices(r.plans.size()), .lookup_ms = random.prices(lookups)},
                              .measured = {.ms = random.prices(r.plans.size()), .lookup_ms = random.prices(lookups)},
                              .move_ms = random.in(0.0, 4000.0)};
    LayoutRental sessions_rental;
    double sessions_lost = 0.0;
    for (int step = 0; step < 2; ++step) {
      const LayoutChoice got = weigh_session_layouts(quote, 1, solve_ms, w, r, &sessions_rental);
      const double rate = ByRule::rate(r, quote.current.ms, quote.current.lookup_ms, w.mix, w.together);
      const double other = ByRule::rate(r, quote.measured.ms, quote.measured.lookup_ms, w.mix, w.together);
      const double move_ms = quote.move_ms + solve_ms;
      bool tight = false;
      const bool move = ByRule::leave(&sessions_lost, got, w.mix.tokens, rate, other, move_ms, w.ahead, &tight);
      tight_cases += tight;
      moves += got.timing == MoveTiming::now;
      sessions_wrong += !(got.timing == (move ? MoveTiming::now : MoveTiming::stay) && got.from == 1 &&
                          got.to == w.together && near(got.rate, rate, 1e-12) &&
                          near(got.other, other, 1e-12) && near(got.move_ms, move_ms, 1e-12) && got.ahead == w.ahead &&
                          std::abs(got.lost_ms - (move ? move_ms : sessions_lost)) <= 1e-9 * std::max(1.0, move_ms));
    }
  }
  check(prepared_wrong == 0, "by the rule: 4000 weighings of prepared layouts, " + std::to_string(prepared_wrong) +
                                 " unlike it");
  check(sessions_wrong == 0, "by the rule: 4000 weighings of two counts of sessions, " +
                                 std::to_string(sessions_wrong) + " unlike it");
  check(moves > 500 && moves < 7500, "by the rule: moves and stays both (" + std::to_string(moves) + " moves)");
  check(tight_cases < 40, "by the rule: few cases at a threshold (" + std::to_string(tight_cases) + ")");
}

// The planner over 2000 random feeds and weighings, against the measurements, the layout entered and the loss kept by
// hand.
void test_planner_by_the_rule() {
  Random random;
  const HardwareSpeeds speeds;
  const LayoutRounds r = random.rounds(speeds, 2);
  std::vector<PreparedLayout> layouts = random.layouts(2, r, true);
  // The one leads at the lookup rounds, the other at the rest, so that decoding moves back and forth.
  for (size_t i = 0; i < 2; ++i) {
    for (double& ms : layouts[i].prices.ms) ms = i ? random.in(30.0, 40.0) : random.in(15.0, 25.0);
    for (double& ms : layouts[i].prices.lookup_ms) ms = i ? random.in(15.0, 25.0) : random.in(60.0, 80.0);
    layouts[i].together = layouts[i].prices;
  }
  UnifiedPlanner planner;
  planner.start_workload(true, 7, {7}, 0.0);
  const LayoutsTaken taken = planner.take_decode_layouts(layouts, r, kSolveMs);
  int here = ByRule::rate(r, layouts[1].prices.ms, layouts[1].prices.lookup_ms, {}, 1) >
                     ByRule::rate(r, layouts[0].prices.ms, layouts[0].prices.lookup_ms, {}, 1)
                 ? 1
                 : 0;
  check(taken.entered == here, "by the rule: decoding starts in the faster layout");

  DecodedMix decoded, timed;
  double generation_tokens = 0.0, lost = 0.0;
  int generations = 0;
  double now = 0.0, at = 0.0, ms = 0.0, session_ms = 0.0;
  int decoding = 0;
  std::vector<ByRule::Layout> times(2);
  int wrong = 0, weighings = 0, moves = 0, asked = 0, tight_cases = 0;
  for (int n = 0; n < 2000; ++n) {
    const int kind = random.count(0, 9);
    if (kind < 4) {
      DecodedMix mix = random.mix(r.plans.size(), 2);
      // Runs of replies of one kind of round.
      if ((n / 50) % 2) {
        mix.rounds.assign(mix.rounds.size(), 0.0);
        mix.tokens -= std::exchange(mix.round_tokens, 0.0);
      }
      feed(planner, mix);
      decoded.add(mix);
      if (mix.ms > 0.0) timed.add(mix);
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
      const DecodeHomeChoice c =
          planner.weigh_decode_layouts({.budget = budget,
                                        .request = [&] { return ++requests, PlanRequest{}; },
                                        .rounds = [&] { return r; },
                                        .prices_at = kLayoutPriceContext,
                                        .cache_layers = {},
                                        .objective = {.first_output_weight = shown ? 10.0 : 0.0},
                                        .first_output_shown = shown,
                                        .given = random.count(0, 9)});
      if (decoded.tokens <= 0.0) {
        wrong += c.weighed() || c.drafters || c.moved();
        decoded = timed = {};
        continue;
      }
      ++weighings;
      DecodeWeighing w{.mix = decoded, .timed = timed};
      w.ahead = std::min(generation_tokens / generations, std::max(budget, 0) * 1.0);
      w.together = ms > 0.0 ? std::max(1, int(std::floor(session_ms / ms + 0.5))) : 0;
      decoded = timed = {};
      ms = session_ms = 0.0;
      asked += requests;
      wrong += !(c.weighed() && c.weighing.mix.tokens == w.mix.tokens && c.weighing.timed.ms == w.timed.ms &&
                 near(c.weighing.ahead, w.ahead, 1e-12) && c.weighing.together == w.together && !c.sessions &&
                 requests == (w.together > 1) && c.drafters.has_value());
      if (!c.drafters) continue;
      w.ahead = c.weighing.ahead;
      wrong += !prepared_as_by_rule(*c.drafters, layouts, here, kSolveMs, w, r, &times, &lost, &tight_cases);
      wrong += c.once_shown || c.moved() != (c.drafters->timing == MoveTiming::now);
      if (c.moved()) {
        here = c.drafters->to;
        ++moves;
        wrong += !c.install || !same_prices(*c.install, layouts[size_t(here)].prices);
      }
      wrong += planner.entered_layout() != here || !(planner.decode_round() == layouts[size_t(here)].round);
    }
  }
  check(wrong == 0, "by the rule: a run of " + std::to_string(weighings) + " weighings, " + std::to_string(wrong) +
                        " checks unlike it");
  check(weighings > 300 && moves >= 4 && asked > 20,
        "by the rule: the run moves " + std::to_string(moves) + " times and asks " + std::to_string(asked) +
            " times for the layouts of two sessions");
  check(tight_cases < 10, "by the rule: few weighings at a threshold (" + std::to_string(tight_cases) + ")");
}

void test_feeds_from_threads() {
  const Load load;
  Home home{load};
  UnifiedPlanner planner;
  planner.start_workload(true, 15, {7, 15}, 0.0);
  planner.take_decode_layouts(load.layouts, load.rounds(), kSolveMs);
  constexpr int kThreads = 4, kEach = 15000;
  std::atomic<int> ended{0};
  std::vector<std::thread> feeds;
  for (int t = 0; t < kThreads; ++t)
    feeds.emplace_back([&] {
      for (int i = 0; i < kEach; ++i) {
        feed(planner, {.tokens = 1.0});
        (void)planner.decode_round();
      }
      ++ended;
    });
  double tokens = 0.0, now = 0.0;
  bool one_ahead = true;
  while (ended.load() < kThreads) {
    planner.sessions_decoding(now += 1.0, 1);
    const DecodeHomeChoice c = home.weigh(planner, 100);
    tokens += c.weighing.mix.tokens;
    if (c.weighed()) one_ahead = one_ahead && c.weighing.ahead == 1.0;
  }
  for (std::thread& t : feeds) t.join();
  feed(planner, {.tokens = 1.0});
  const DecodeHomeChoice last = home.weigh(planner, 100);
  tokens += last.weighing.mix.tokens;
  check(tokens == double(kThreads * kEach + 1) && one_ahead && last.weighing.ahead == 1.0,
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
  test_decoded_since();
  test_move_timing();
  test_in_flight_limit();
  test_conversations_at_rest_priced();
  test_idle_state_saving();
  test_idle_states_to_park();
  test_idle_parking();
  test_layouts_taken();
  test_summaries_move_to_host();
  test_weighed_once_shown();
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
  return flyx::test::finish("unified_planner_choices_test");
}
