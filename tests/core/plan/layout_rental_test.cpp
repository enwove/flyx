// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What moves decoding between decode layouts (core/plan/unified_planner.h).  Pure CPU:
//   plan::LayoutRental, when decoding leaves its decode layout for another:
//   * no move while the current layout leads or ties;
//   * a move once the time lost against the other layout reaches the move's cost, not before; the loss starts over
//     after it;
//   * the tokens expected before the next call count with the loss: a move before them where they would lose the rest
//     of the move's cost, never counted as lost where it stays;
//   * a call where the other layout no longer leads forgets the loss, as does one with a rate not above 0 (unknown);
//     an endless rate of the other loses a finite time a token;
//   * a move that waits for a reply's first output keeps the loss, and waits no more once what was lost since it first
//     waited reaches what waiting saves; a move, or a loss forgotten, ends the wait.
//   plan::DecodeConcurrency, the sessions decoding together:
//   * none decoded: 0; one session alone: 1;
//   * stretches weighed by their wall time, idle time between them left out, rounded to the nearest session;
//   * each take starts the count over.
//   plan::mixed_rate, a layout's rate for what was decoded:
//   * nothing decoded: the chain's rate;
//   * each round at the layout's price of it (lookup rounds by width, the others by round plan), so a summary copied by
//     lookup rounds and drafts that keep nearly all their drafts, and a chat whose drafts keep a few, can each lead in
//     another layout;
//   * a mix's rounds cost a layout no more than its chain's rate would take for their tokens, its chooser taking its
//     best round: a chat decoded by plain rounds where the drafter's weights are read from host memory leads with them
//     held, and decoding moves back there; every token from rounds that are the layout's best: the chain prices none;
//   * prices of sessions decoding together: each session's round its share of the launch;
//   * rounds and lookup widths past the prices add no time; mixes add, their time too;
//   * a round that verified none of the block it drafted counts at its own price, not its plan's.
//   plan::LayoutTimes, what rounds took in each layout, against its prices of them:
//   * a layout is rated at what its rounds took; one never timed at its prices, as far off as the entered one's: a cold
//     first reply, or a slow one, moves nothing;
//   * two layouts are compared by the rounds both have timed, of the same kind and count of sessions, and by the prices
//     alone where they share none;
//   * the rounds are kept, so that layouts priced anew are rated at what they took all the same;
//   * a lead of less than 3% moves nothing;
//   * a layout is tried, whatever its rate, once 3% of the time decoded has paid for it, n * n times as long for the
//     n-th trial; so no layout is slower than another for good, however wrong the prices, and random loads lose no more
//     than that against the best layout known beforehand;
//   * a trial ends within a reply, however long, after 32 cold rounds and 32 timed ones;
//   * a trial that is paid holds the other moves until it can be made.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "core/plan/unified_planner.h"
#include "tests/common/check.h"

using flyx::plan::DecodeConcurrency;
using flyx::plan::DecodedMix;
using flyx::plan::DecodeWeighing;
using flyx::plan::layout_chain;
using flyx::plan::LayoutChoice;
using flyx::plan::LayoutRental;
using flyx::plan::LayoutRoundPrices;
using flyx::plan::LayoutRounds;
using flyx::plan::LayoutTimes;
using flyx::plan::mixed_rate;
using flyx::plan::MoveTiming;
using flyx::plan::MixByKind;
using flyx::plan::plan_rounds_ms;
using flyx::plan::rounds_ms;
using flyx::plan::RoundKind;
using flyx::plan::RoundsTimed;
using flyx::plan::TimedKind;
using flyx::plan::PreparedLayout;
using flyx::plan::weigh_prepared_layouts;
using flyx::test::check;

namespace {

// `layouts` prepared layouts, decoding in `entered`, no round timed in any.
LayoutTimes nothing_timed(size_t layouts, int entered) {
  return LayoutTimes(std::vector<LayoutTimes::Known>(layouts), entered);
}

bool moves(MoveTiming timing) { return timing == MoveTiming::now; }

void stays_while_current_leads() {
  LayoutRental r;
  check(!moves(r.leave(1000.0, 0.10, 0.10, 1.0)) && !moves(r.leave(1000.0, 0.10, 0.05, 1.0)) && r.lost_ms() == 0.0,
        "current layout as fast or faster: no move, nothing lost");
}

void moves_when_the_loss_pays_for_it() {
  // 10 against 20 tokens a ms: 0.05 ms lost a token; a move of 100 ms pays after 2,000 tokens.
  LayoutRental r;
  const double current = 10.0, other = 20.0, move = 100.0;
  const bool stayed = !moves(r.leave(1000.0, current, other, move));
  check(stayed && std::fabs(r.lost_ms() - 50.0) < 1e-9,
        "half the move's cost lost: stay (" + std::to_string(r.lost_ms()) + " ms)");
  check(moves(r.leave(1000.0, current, other, move)) && r.lost_ms() == 0.0,
        "the move's cost lost: move, the loss starts over");
}

void counts_the_tokens_ahead() {
  // 0.05 ms lost a token, a 100 ms move: 1,000 tokens decoded lose half of it.
  LayoutRental r;
  check(!moves(r.leave(1000.0, 10.0, 20.0, 100.0, 999.0)) && std::fabs(r.lost_ms() - 50.0) < 1e-9,
        "999 tokens ahead lose less than the rest of the move: stay, only the tokens decoded lost");
  check(!moves(r.leave(0.0, 10.0, 20.0, 100.0, -1000.0)) && std::fabs(r.lost_ms() - 50.0) < 1e-9,
        "tokens ahead below none count as none");
  check(moves(r.leave(0.0, 10.0, 20.0, 100.0, 1000.0)) && r.lost_ms() == 0.0,
        "1,000 tokens ahead lose the rest: move before them, the loss starts over");
  LayoutRental fresh;
  check(moves(fresh.leave(4.0, 10.0, 20.0, 100.0, 2000.0)),
        "a short generation decoded, a long one ahead that alone loses the move: move before it");
  check(!moves(LayoutRental{}.leave(4.0, 20.0, 10.0, 100.0, 1e9)),
        "the current layout leads: tokens ahead move nothing");
}

void forgets_when_the_other_stops_leading() {
  LayoutRental r;
  check(!moves(r.leave(1500.0, 10.0, 20.0, 100.0)) && r.lost_ms() > 0.0, "the other layout leads: the loss grows");
  check(!moves(r.leave(10.0, 10.0, 8.0, 100.0)) && r.lost_ms() == 0.0,
        "the current layout leads again: the loss is forgotten");
  check(!moves(r.leave(1500.0, 10.0, 20.0, 100.0)), "the loss counted again from nothing: no move yet");
}

void waits_with_its_loss() {
  // 0.05 ms lost a token, 71.8 ms lost, 128 tokens ahead, a move of 76 ms before the first output of a reply that
  // weighs it 10 times: the move waits, the loss kept for the next call.
  LayoutRental r;
  check(r.leave(1436.0, 10.0, 20.0, 76.0, 128.0, {.first_output_weight = 10.0}) == MoveTiming::once_shown &&
            std::fabs(r.lost_ms() - 71.8) < 1e-9,
        "a move that waits for the reply's first output: the loss is kept");
  check(moves(r.leave(0.0, 10.0, 20.0, 76.0, 128.0)) && r.lost_ms() == 0.0, "once it is shown: the move");
}

void waits_until_that_costs_what_it_saves() {
  // 0.05 ms lost a token, a move of 100 ms before a first output that weighs 10: waiting saves 1000 ms.
  const flyx::plan::MoveWaiters who{.first_output_weight = 10.0};
  constexpr MoveTiming waits = MoveTiming::once_shown;
  LayoutRental r;
  check(r.leave(40000.0, 10.0, 20.0, 100.0, 0.0, who) == waits &&
            r.leave(19980.0, 10.0, 20.0, 100.0, 0.0, who) == waits,
        "2000 ms lost before the wait and 999 since: it goes on");
  LayoutRental copy = r;
  check(moves(copy.leave(40.0, 10.0, 20.0, 100.0, 0.0, who)) && copy.lost_ms() == 0.0, "1001 since: the move");
  check(copy.leave(60000.0, 10.0, 20.0, 100.0, 0.0, who) == waits, "the next move waits anew");
  // A weighing whose loss is not entered leaves since when the move waits, and nothing else.
  LayoutRental entered;
  entered.keep_wait(r);
  check(entered.lost_ms() == 0.0 && entered.leave(59980.0, 10.0, 20.0, 100.0, 0.0, who) == waits &&
            moves(entered.leave(40.0, 10.0, 20.0, 100.0, 0.0, who)),
        "the loss weighed again: the wait counted from where it began");
  check(!moves(r.leave(1.0, 20.0, 10.0, 100.0, 0.0, who)) && r.leave(60000.0, 10.0, 20.0, 100.0, 0.0, who) == waits,
        "the other layout led no more: the wait is forgotten with the loss");
}

void unknown_rates_forget() {
  LayoutRental r;
  check(!moves(r.leave(1500.0, 10.0, 20.0, 100.0)) && r.lost_ms() > 0.0, "the other layout leads: the loss grows");
  check(!moves(r.leave(1000.0, 0.0, INFINITY, 100.0)) && r.lost_ms() == 0.0,
        "no current rate (0 against an endless other): the loss is forgotten, never NaN");
  check(!moves(r.leave(1000.0, 10.0, NAN, 100.0)) && r.lost_ms() == 0.0, "no other rate: the loss is forgotten");
  check(!moves(r.leave(500.0, 10.0, INFINITY, 100.0)) && std::fabs(r.lost_ms() - 50.0) < 1e-9,
        "an endless other rate: the current layout's time lost, finite (" + std::to_string(r.lost_ms()) + " ms)");
}

// The sessions that decoded together since the last take.
int taken(DecodeConcurrency& c) {
  const int sessions = c.time().sessions();
  c.take();
  return sessions;
}

void concurrency_alone_and_none() {
  DecodeConcurrency c;
  check(taken(c) == 0, "nothing noted: no session decoded");
  c.note(0.0, 1);
  c.note(500.0, 0);
  c.note(9000.0, 0);
  check(taken(c) == 1, "one session alone, then idle: 1");
  check(taken(c) == 0, "taken: the count starts over");
}

void concurrency_weighs_time_and_skips_idle() {
  DecodeConcurrency c;
  // 300 ms of two sessions, 100 ms of one, 5 s idle (left out), 100 ms of three: (600 + 100 + 300) / 500 = 2.
  c.note(0.0, 2);
  c.note(300.0, 1);
  c.note(400.0, 0);
  c.note(5400.0, 3);
  c.note(5500.0, 0);
  check(taken(c) == 2, "time-weighted over the decoding stretches only: 2");
  // 100 ms of two, 300 ms of one: 1.25, the nearest session 1.
  c.note(6000.0, 2);
  c.note(6100.0, 1);
  c.note(6400.0, 0);
  check(taken(c) == 1, "a short pair among a lone session's time: 1");
  // The stretch open at a take is counted at the next one.
  c.note(7000.0, 4);
  check(taken(c) == 0, "an open stretch: not yet counted");
  c.note(7200.0, 0);
  check(taken(c) == 4, "the stretch closed: four sessions");
}

void mix_prices_its_rounds_at_each_layout() {
  // Muse-Glimmer 30B Q4_K with DFlash2 on a 5090 kept to 15.1 GB, as the engine prices its two draft layouts: with
  // the drafter's weights held, plain decoding 73.2 ms a round and DFlash2's 15 drafts 89.1, a lookup round of 7 or 15
  // drafts 86.9 or 87.1; with them read from host memory, 41.3 and 173.4, 48.6 and 50.1.  Chains: the held layout's
  // 44 tokens/s, the other's plain decoding's 24.
  const double held_chain = 0.044, read_chain = 1.0 / 41.3;
  const LayoutRoundPrices held_prices{.ms = {73.2, 89.1}, .lookup_ms = {86.9, 87.1}};
  const LayoutRoundPrices read_prices{.ms = {41.3, 173.4}, .lookup_ms = {48.6, 50.1}};
  check(mixed_rate({}, held_chain, held_prices, 1) == held_chain, "nothing decoded: the chain's rate");
  // Eight summaries copied from their documents: 1119 tokens, 849 of them from 56 lookup rounds of 15 drafts, 270
  // from 17 rounds of 15 drafts that kept nearly all of them.
  DecodedMix summary;
  summary.tokens = 1119.0;
  summary.lookup_tokens = 849.0;
  summary.lookup_rounds = {0.0, 56.0};
  summary.round_tokens = 270.0;
  summary.rounds = {0.0, 17.0};
  const double held = mixed_rate(summary, held_chain, held_prices, 1);
  const double read = mixed_rate(summary, read_chain, read_prices, 1);
  check(std::abs(held - 1119.0 / (56.0 * 87.1 + 17.0 * 89.1)) < 1e-12,
        "each round at the layout's price of it");
  check(read > held, "summaries decode faster with more of the target on the device");
  // Eight chats: 1028 tokens from 250 rounds of 15 drafts.
  DecodedMix chat;
  chat.tokens = 1028.0;
  chat.round_tokens = 1028.0;
  chat.rounds = {0.0, 250.0};
  check(mixed_rate(chat, held_chain, held_prices, 1) >
            mixed_rate(chat, read_chain, read_prices, 1),
        "chat decodes faster with the drafter's weights held");
  check(mixed_rate(chat, held_chain, held_prices, 1) == mixed_rate(chat, 0.5 * held_chain, held_prices, 1),
        "every token from rounds that are the layout's best: the chain prices none");
  // The same chats where the drafter's weights are read from host memory, whose chooser drafts none there: 1028 plain
  // rounds.  At the held layout's price of a plain round (73.2 ms a token against 41.3) the held layout would trail
  // and decoding would stay; its chooser drafts instead, so those tokens cost it no more than its chain's rate.
  DecodedMix plain_chat;
  plain_chat.tokens = 1028.0;
  plain_chat.round_tokens = 1028.0;
  plain_chat.rounds = {1028.0, 0.0};
  const double held_plain = mixed_rate(plain_chat, held_chain, held_prices, 1);
  const double read_plain = mixed_rate(plain_chat, read_chain, read_prices, 1);
  check(std::abs(held_plain - held_chain) < 1e-12, "rounds the layout's best round beats: their tokens at its chain");
  check(held_plain > read_plain, "a chat decoded by plain rounds with the drafter in host memory leads with it held");
  LayoutRental back;
  check(moves(back.leave(plain_chat.tokens, read_plain, held_plain, 151.4, 112.0)), "and decoding moves back there");
  // Two sessions whose rounds share a launch as cheaply as one session's: each one's round is half of the pair's and
  // the chain gives twice the tokens, so the pair decodes the mix twice as fast.
  check(std::abs(mixed_rate(summary, 2.0 * held_chain, held_prices, 2) - 2.0 * held) < 1e-12,
        "two sessions in one launch: twice one session's tokens a millisecond");
  // Rounds and lookup widths the prices do not cover add no time; their tokens are still the mix's.
  DecodedMix wider = summary;
  wider.lookup_rounds.push_back(5.0);
  wider.rounds.push_back(5.0);
  check(mixed_rate(wider, held_chain, held_prices, 1) == held, "rounds past the prices: no time added");
  DecodedMix more = chat;
  chat.ms = 18496.0;
  more.add(summary);
  more.add(chat);
  check(more.tokens == 3175.0 && more.lookup_tokens == 849.0 && more.lookup_rounds[1] == 56.0 &&
            more.round_tokens == 2326.0 && more.rounds[1] == 517.0 && more.ms == 18496.0,
        "mixes add, their time too");
}

// `n` rounds of a reply's later ones, one token each, which took `ms`.
DecodedMix one_token(double n, double ms = 0.0) {
  return {.tokens = n, .round_tokens = n, .ms = ms, .rounds = {n}};
}
MixByKind later(const DecodedMix& mix) {
  MixByKind kinds;
  kinds[size_t(RoundKind::later)] = mix;
  return kinds;
}
RoundsTimed timed_alone(const DecodedMix& mix) { return {{TimedKind{}, mix}}; }

// Layouts whose rounds all give one token, at `priced` ms each, for one session or for `sessions` together.
std::vector<PreparedLayout> plain_layouts(const std::vector<double>& priced, double move_ms, int sessions = 1) {
  std::vector<PreparedLayout> layouts(priced.size());
  for (size_t i = 0; i < layouts.size(); ++i) {
    const double together = double(sessions) * priced[i];
    layouts[i].round.sessions = sessions;
    layouts[i].prices = {.ms = {priced[i]}, .lookup_ms = {}, .stop_ms = {priced[i]}};
    layouts[i].together = {.ms = {together}, .lookup_ms = {}, .stop_ms = {together}};
    layouts[i].move_ms.assign(layouts.size(), move_ms);
  }
  return layouts;
}
LayoutRounds plain_rounds() {
  LayoutRounds rounds;
  rounds.plans = {{}};
  return rounds;
}

// `w` noted and weighed, as the planner does, a solve for free.
LayoutChoice noted_and_weighed(const std::vector<PreparedLayout>& layouts, int here, const DecodeWeighing& w,
                               const LayoutRounds& rounds, LayoutTimes* times, std::vector<LayoutRental>* rentals) {
  const auto rates = note_layout_times(layouts, here, 0.0, w, rounds, times, rentals);
  return weigh_prepared_layouts(layouts, here, 0.0, w, rates, times, rentals);
}

// A drafter whose chains cost 31 ms for 7 drafts and 40 for 15, drafting a block whose rounds then verify none of it:
// each costs plain decoding's round and the block, and gives a token.
const LayoutRoundPrices kBlockPrices{.ms = {4.40, 31.0, 40.0}, .lookup_ms = {}, .stop_ms = {4.40, 4.43, 4.46}};
LayoutRounds block_rounds() {
  LayoutRounds rounds;
  rounds.plans = {{}, {.width = 7, .drafter = 0, .tokens = 4.0}, {.width = 15, .drafter = 0, .tokens = 4.0}};
  return rounds;
}

void rounds_that_verified_nothing() {
  // 10 rounds that kept all 7 drafts and 40 that stopped: 10 x 31 + 40 x 4.43 ms, less than the 528 their 120 tokens
  // take by plain rounds.
  const DecodedMix mixed{
      .tokens = 120.0, .round_tokens = 120.0, .ms = 487.2, .rounds = {0.0, 10.0}, .stopped = {0.0, 40.0}};
  const double chain = layout_chain(block_rounds(), kBlockPrices);
  check(std::abs(rounds_ms(mixed, chain, kBlockPrices, 1) - 487.2) < 1e-9 &&
            std::abs(rounds_ms(mixed, chain, kBlockPrices, 2) - 243.6) < 1e-9,
        "rounds that verified nothing are priced as such, not at the plan's 31 ms; two sessions' together a half each");
  // 40 that stopped, and nothing else: a token each, which plain rounds of 4.40 ms give for less.
  const DecodedMix stopped{.tokens = 40.0, .round_tokens = 40.0, .stopped = {0.0, 40.0}};
  check(std::abs(rounds_ms(stopped, chain, kBlockPrices, 1) - 40.0 * 4.40) < 1e-9,
        "such rounds alone: no dearer than plain rounds");
  check(rounds_ms({}, chain, kBlockPrices, 1) == 0.0 && rounds_ms(mixed, 0.0, kBlockPrices, 1) == 0.0,
        "no rounds, or no chain rated: no time");
  DecodedMix twice = mixed;
  twice.add(stopped);
  check(twice.stopped == std::vector<double>{0.0, 80.0} && twice.rounds == mixed.rounds, "mixes add these rounds too");
}

// Random replies in a layout whose prices are random: it is rated at its rounds' tokens over the time they took,
// whichever of its rounds the chain's rate caps.
void timed_rounds_rate_their_layout() {
  std::mt19937_64 rng(20261228);
  const auto in = [&](double lo, double hi) { return lo + (hi - lo) * (double(rng() >> 11) * 0x1.0p-53); };
  const auto count = [&](int most) { return double(rng() % uint64_t(most + 1)); };
  int wrong = 0, capped = 0;
  for (int n = 0; n < 4000; ++n) {
    LayoutRounds rounds = block_rounds();
    for (size_t i = 1; i < rounds.plans.size(); ++i) rounds.plans[i].tokens = in(1.0, 4.0);
    std::vector<PreparedLayout> layouts(2);
    for (PreparedLayout& l : layouts) {
      l.prices = {.ms = {in(5.0, 80.0), in(5.0, 200.0), in(5.0, 200.0)}, .lookup_ms = {in(5.0, 200.0)}};
      l.prices.stop_ms = {l.prices.ms[0], in(5.0, 90.0), in(5.0, 90.0)};
      l.together = l.prices;
      l.move_ms = {1e9, 1e9};
    }
    DecodedMix reply{.lookup_rounds = {count(8)},
                     .rounds = {count(20), count(20), count(20)},
                     .stopped = {0.0, count(20), count(20)}};
    reply.lookup_tokens = reply.lookup_rounds[0] * in(1.0, 16.0);
    reply.round_tokens = reply.rounds[0] + reply.stopped[1] + reply.stopped[2] +
                         (reply.rounds[1] + reply.rounds[2]) * in(1.0, 16.0);
    reply.tokens = reply.lookup_tokens + reply.round_tokens;
    reply.ms = in(1.0, 60.0) * reply.tokens;
    const LayoutRoundPrices& entered = layouts[0].prices;
    capped += reply.round_tokens / layout_chain(rounds, entered) < plan_rounds_ms(reply, entered, 1);
    LayoutTimes times = nothing_timed(2, 0);
    std::vector<LayoutRental> rentals(2);
    const DecodeWeighing w{.mix = later(reply), .timed = timed_alone(reply), .recent = later(reply)};
    const LayoutChoice c = noted_and_weighed(layouts, 0, w, rounds, &times, &rentals);
    wrong += !(std::abs(c.rate * reply.ms / reply.tokens - 1.0) < 1e-12) ||
             !(std::abs(c.rate / c.priced - c.other / c.other_priced) < 1e-12 * c.rate / c.priced);
  }
  check(wrong == 0 && capped > 400 && capped < 3600,
        "a reply timed: its layout's rate is what its rounds took, the other's prices taken to be as far off, " +
            std::to_string(wrong) + " of 4000 unlike it, " + std::to_string(capped) + " capped");
}

// The rates of two layouts at 4 and 5 ms a token, the first entered, once `first` and `second` were timed in them; the
// mix rated is a reply's later rounds.
struct Rated {
  double entered = 0.0, other = 0.0;
};
Rated rated(const RoundsTimed& first, const RoundsTimed& second, const std::vector<PreparedLayout>& layouts,
            const MixByKind& mix = later(one_token(100.0))) {
  std::vector<LayoutTimes::Known> known(2);
  known[0].times = first;
  known[1].times = second;
  LayoutTimes times(known, 0);
  std::vector<LayoutRental> rentals(2);
  const LayoutChoice c =
      noted_and_weighed(layouts, 0, {.mix = mix, .recent = mix}, plain_rounds(), &times, &rentals);
  return {1.0 / c.rate, 1.0 / c.other};
}

void prompt_transfers_across_replies() {
  using namespace flyx::plan;
  const ReplyObjective chat{.first_output_weight = 4.0};
  LayoutPrompts prompts;
  prompts.note(0, 2, {32, 20, 30}, chat, true);
  prompts.note(1, 2, {33, 0, 0}, chat, true);
  check(prompts.costs() == LayoutPromptCosts{}, "unmatched widths tell nothing about the cheaper layout");
  prompts.note(1, 2, {32, 2, 0}, chat, true);
  // Two of the three replies paid for comparable passes. (20 - 2) * 5 before first output, 30 after.
  check(prompts.costs() == LayoutPromptCosts{80, 0, 0}, "only the exposed prompt work before output gets extra weight");
  const auto choice = [&](double length, double ahead, LayoutPromptCosts cost) {
    LayoutTimes times = nothing_timed(2, 0);
    std::vector<LayoutRental> rentals(2);
    const auto mix = later(one_token(length));
    const DecodeWeighing w{.mix = mix, .recent = mix, .ahead = ahead, .reply_tokens = length, .prompt_ms = cost};
    return noted_and_weighed(plain_layouts({4.0, 4.25}, 20.0), 0, w, plain_rounds(), &times, &rentals);
  };
  const LayoutChoice short_reply = choice(100, 0, prompts.costs());
  check(short_reply.timing == MoveTiming::now && short_reply.to == 1 && short_reply.rate > short_reply.other &&
            !short_reply.trial && choice(100, 0, {}).timing == MoveTiming::stay,
        "short replies pay for the layout with cheaper prompts even though it decodes more slowly");
  check(choice(1000, 0, prompts.costs()).timing == MoveTiming::stay &&
            choice(100, 100, prompts.costs()).timing == MoveTiming::stay,
        "a long reply favors decode and the current prompt cannot be saved a second time");
  for (int i = 0; i < 64; ++i) prompts.note(1, 2, {32, 2, 0}, chat, true);
  check(prompts.costs() == LayoutPromptCosts{120, 0, 0}, "staying in the winner preserves the other layout's quote");
  for (int i = 0; i < 64; ++i) prompts.note(0, 2, {}, chat, true);
  check(prompts.costs() == LayoutPromptCosts{}, "replays retire the old prompt mix");
  prompts.note(0, 2, {32, 20, 30}, chat, true);
  check(prompts.costs() == LayoutPromptCosts{}, "a returning width needs new quotes");
  LayoutPrompts pending;
  pending.note(0, 2, {32, 10, 20}, chat, false);
  pending.note(1, 2, {32, 10, 10}, {}, true);
  check(pending.costs() == LayoutPromptCosts{30, 0, 0},
        "both layouts see the same objective mix and returns before output count for more");
}

void like_rounds_are_compared() {
  const std::vector<PreparedLayout> layouts = plain_layouts({4.0, 5.0}, 1e9);
  const TimedKind alone{}, pair{.sessions = 2}, begun{.kind = RoundKind::first};
  const auto is = [](const Rated& r, double entered, double other) {
    return std::abs(r.entered - entered) < 1e-9 && std::abs(r.other - other) < 1e-9;
  };
  const auto at = [](double rounds, double ms) { return one_token(rounds, rounds * ms); };
  check(is(rated({}, {}, layouts), 4.0, 5.0), "nothing timed: every rate as priced");
  check(is(rated({{alone, at(100, 8.0)}}, {}, layouts), 8.0, 10.0) &&
            is(rated({}, {{alone, at(100, 10.0)}}, layouts), 8.0, 10.0),
        "either layout timed alone sets the scale for both");
  check(is(rated({{alone, at(100, 6.0)}}, {{alone, at(50, 5.0)}}, layouts), 6.0, 5.0),
        "the same rounds timed in both: each at what they took");
  // Rounds beside another session's took 3 times the prices in both, a reply's first ones twice.
  const RoundsTimed all{{alone, at(100, 4.0)}, {pair, at(100, 12.0)}, {begun, at(100, 8.0)}};
  const double entered = rated(all, {}, layouts).entered;
  check(is(rated(all, {{pair, at(40, 15.0)}}, layouts), entered, 1.25 * entered) &&
            is(rated(all, {{begun, at(40, 10.0)}}, layouts), entered, 1.25 * entered),
        "a layout timed only beside another session, or in replies' first rounds: as fast as priced");
  // Later rounds shared tell of later rounds, 32 more of 5 ms counting as those of both kinds together: 1.5 times.
  const RoundsTimed as_priced{{alone, at(100, 4.0)}, {begun, at(100, 4.0)}};
  check(is(rated(as_priced, {{alone, at(40, 10.0)}, {begun, at(40, 5.0)}}, layouts), 4.0,
           5.0 * (2.0 * 200.0 + 1.5 * 160.0) / 360.0),
        "rounds of the kind rated tell, the more of them the more, not another kind's");
  // Priced and running 10% faster, but for one first round of a reply that something held for four times its price.
  const std::vector<PreparedLayout> faster = plain_layouts({4.0, 3.6}, 1e9);
  MixByKind replies = later(one_token(112.0));
  replies[size_t(RoundKind::first)] = one_token(16.0);
  const Rated held = rated({{alone, at(1120, 4.0)}, {begun, at(160, 4.0)}},
                           {{alone, at(1000, 3.6)}, {begun, at(1, 14.4)}}, faster, replies);
  check(std::abs(held.entered - 4.0) < 1e-9 && held.other > 3.6 && held.other < 1.02 * 3.6,
        "one slow round says little of its kind: " + std::to_string(held.other) + " ms a token of 3.6");
  check(is(rated({{alone, at(100, 8.0)}}, {{pair, at(40, 50.0)}}, layouts), 8.0, 10.0),
        "no round in common: the prices alone say which is faster");
}

void moves_do_not_change_the_ranking() {
  // Only two layouts timed each count of sessions. Compared in pairs, 1 beats 0 alone,
  // 2 beats 1 with three sessions and 0 beats 2 with two. Moving must not change the evidence.
  const auto layouts = plain_layouts({4.0, 4.0, 4.0}, 1.0);
  const TimedKind alone{}, pair{.sessions = 2}, three{.sessions = 3};
  std::vector<LayoutTimes::Known> known(3);
  known[0].times = {{alone, one_token(200, 1200)}, {pair, one_token(100, 200)}};
  known[1].times = {{alone, one_token(200, 600)}, {three, one_token(50, 300)}};
  known[2].times = {{pair, one_token(100, 400)}, {three, one_token(50, 150)}};
  const MixByKind mix = later(one_token(100));
  for (int here = 0; here < 3; ++here) {
    LayoutTimes times(known, here);
    std::vector<LayoutRental> rentals(3);
    const LayoutChoice c =
        noted_and_weighed(layouts, here, {.mix = mix, .recent = mix}, plain_rounds(), &times, &rentals);
    // Even when staying, c.to names the fastest alternative.
    check(here == 1 ? c.timing == MoveTiming::stay && c.rate > c.other
                    : c.timing == MoveTiming::now && c.to == 1,
          "the same timings favor the same layout from " + std::to_string(here));
  }
}

void kept_rounds_outlive_the_prices() {
  // The same rounds timed, the layouts prepared again for two sessions at prices that rank them the other way.
  const RoundsTimed first{{TimedKind{}, one_token(100.0, 600.0)}}, second{{TimedKind{}, one_token(100.0, 900.0)}};
  const Rated before = rated(first, second, plain_layouts({4.0, 5.0}, 1e9)),
              after = rated(first, second, plain_layouts({7.0, 3.0}, 1e9, 2));
  check(std::abs(before.other / before.entered - 1.5) < 1e-9 && std::abs(after.other / after.entered - 1.5) < 1e-9,
        "layouts priced anew: rated by what their rounds took, " + std::to_string(after.other / after.entered) +
            " times as long in the one as in the other");
  // About the last 16384 rounds tell, in whichever layout and of whatever kind.
  LayoutTimes times = nothing_timed(2, 0);
  times.note({{TimedKind{}, one_token(1000.0, 4000.0)}});
  times.enter(1, false);
  times.note({{TimedKind{}, one_token(16000.0, 8192.0)}, {{.kind = RoundKind::first}, one_token(384.0, 768.0)}});
  const DecodedMix &faded = times.known(0).times.at({}), &fresh = times.known(1).times.at({});
  check(std::abs(faded.ms - 4000.0 * std::exp(-1.0)) < 1e-6 && std::abs(faded.tokens - 1000.0 * std::exp(-1.0)) < 1e-6 &&
            fresh.ms == 8192.0 && fresh.tokens == 16000.0,
        "a round counts e times less 16384 rounds later, those of another layout too");
}

// Replies of one token a round in turn, `took` ms each in the layout decoding is in, each weighed at its end with a
// reply as long ahead and, in a trial, after the rounds that tell more of it, with the rest ahead.
struct Replies {
  std::vector<double> priced;
  double move_ms;
  int here = 0;
  double cold = 1.0;  // the 32 rounds first read after each move, whose times are left out, take so many times as long
  LayoutTimes times = nothing_timed(priced.size(), here);
  std::vector<LayoutRental> rentals{priced.size()};
  MixByKind recent;
  double untimed = 32.0;
  double ms = 0.0;  // decoded and moved for
  std::vector<double> rounds_in = std::vector<double>(priced.size(), 0.0);  // by layout
  int moves = 0, trials = 0;
  LayoutChoice after(double tokens, const std::vector<double>& took) {
    LayoutChoice c;
    for (double read = 0.0; read < tokens;) {
      const int tell = times.rounds_to_tell();
      const double n = tell > 0 ? std::min(tokens - read, double(tell)) : tokens - read;
      c = part(read, n, read + n < tokens ? tokens - read - n : tokens, took[size_t(here)]);
      read += n;
    }
    return c;
  }
  // `n` rounds of a reply that has read `read`, weighed.
  LayoutChoice part(double read, double n, double ahead, double took) {
    DecodeWeighing w{.ahead = ahead, .reply_tokens = ahead, .together = 1};
    const auto add = [&](RoundKind kind, double rounds) {
      if (!(rounds > 0.0)) return;
      const double left_out = std::min(untimed, rounds), timed = rounds - left_out;
      untimed -= left_out;
      ms += took * (cold * left_out + timed);
      w.mix[size_t(kind)] = one_token(rounds);
      if (timed > 0.0) w.timed[{.kind = kind}] = one_token(timed, took * timed);
    };
    const double first = std::clamp(16.0 - read, 0.0, n);
    add(RoundKind::first, first);
    add(RoundKind::later, n - first);
    rounds_in[size_t(here)] += n;
    for (size_t k = 0; k < recent.size(); ++k) recent[k].keep(std::exp(-n / 16384.0)), recent[k].add(w.mix[k]);
    w.recent = recent;
    const LayoutChoice c =
        noted_and_weighed(plain_layouts(priced, move_ms), here, w, plain_rounds(), &times, &rentals);
    if (c.timing == MoveTiming::now) ms += move_ms, here = c.to, ++moves, trials += c.trial, untimed = 32.0;
    return c;
  }
};

void a_small_lead_moves_nothing() {
  Replies near{.priced = {4.0, 3.9}, .move_ms = 10.0}, clear{.priced = {4.0, 3.8}, .move_ms = 10.0};
  int away = 0, moved = 0;
  while (near.ms < 1e6) away += near.after(128.0, {4.0, 3.9}).timing == MoveTiming::now && near.moves > 2 * near.trials;
  while (clear.moves == clear.trials && moved < 100) clear.after(128.0, {4.0, 3.8}), ++moved;
  check(away == 0 && moved < 10, "a lead of 2.5% moves nothing, one of 5% decoding, after " + std::to_string(moved) +
                                     " replies");
}

void a_cold_first_reply_moves_nothing() {
  // The first rounds at 2.65 times their prices, then replies at 0.65; the other layout is priced 20% slower.
  Replies load{.priced = {4.0, 4.8}, .move_ms = 60.0, .cold = 2.65 / 0.65};
  bool stays = true;
  for (int n = 0; n < 10; ++n) stays = stays && load.after(128.0, {0.65 * 4.0, 4.8}).timing == MoveTiming::stay;
  check(stays && load.here == 0, "a cold first reply says nothing of which layout is faster: no move");
}

void a_layout_priced_too_fast_is_left() {
  // Priced 10% faster, 1.5 times slower than that: entered by its price, left once its own times tell.
  Replies load{.priced = {4.0, 3.6}, .move_ms = 60.0};
  const std::vector<double> took{4.0, 5.4};
  int away = 0;
  while (load.moves < 2 && away < 100) load.after(32.0, took), away += load.here == 1;
  check(load.here == 0 && load.moves == 2 && load.trials == 0 && away <= 4,
        "a layout priced too fast: entered, and left once its own times tell (" + std::to_string(away) +
            " replies weighed there)");
  int more = 0;
  while (load.here == 0 && more < 1000) load.after(32.0, took), ++more;
  // There and back, 120 ms, and two replies at 1.4 ms more a token; it has told once, so a quarter of 3% pays.
  const double replies = (120.0 + 64.0 * 1.4) / (0.03 / 4.0) / (32.0 * 4.0);
  check(load.trials == 1 && std::abs(more - replies) <= 2.0,
        "  and tried again once 3% / 4 of the time decoded has paid for it (" + std::to_string(more) + " replies)");
}

void trials_come_ever_more_rarely() {
  // The other layout is priced and runs 1.5 times slower.  A trial is priced at 120 ms and two replies at 2 ms more a
  // token: 376 ms, the n-th paid by 3% / n^2 of the time decoded.
  Replies load{.priced = {4.0, 6.0}, .move_ms = 60.0};
  std::vector<double> paid_in;
  double paid_from = 0.0;
  while (paid_in.size() < 5 && load.ms < 1e7) {
    const LayoutChoice c = load.after(64.0, {4.0, 6.0});
    const double decoded = 4.0 * load.rounds_in[0];
    if (c.trial && c.timing == MoveTiming::now) paid_in.push_back(decoded - std::exchange(paid_from, decoded));
  }
  bool rarer = paid_in.size() == 5;
  for (size_t k = 0; rarer && k < paid_in.size(); ++k)
    rarer = std::abs(paid_in[k] - 376.0 / 0.03 * double((k + 1) * (k + 1))) <= 2.0 * 256.0;
  check(rarer && load.moves == 9, "trials of a slower layout: the n-th takes n * n times as long to pay");
  check(load.rounds_in[1] == 4.0 * 64.0,
        "  one costs no more than was paid for it: the way back is made as soon as its times tell");
}

void a_trial_ends_within_a_reply() {
  // The other layout is priced and runs 1.5 times slower; short replies pay for its trial, 376 ms, and one that never
  // seems to end begins with it.
  Replies load{.priced = {4.0, 6.0}, .move_ms = 60.0};
  const std::vector<double> took{4.0, 6.0};
  while (load.here == 0 && load.ms < 1e6) load.after(64.0, took);
  check(load.times.in_trial() && load.times.rounds_to_tell() == 64, "a trial: its 32 cold rounds and 32 timed ones");
  const double before = load.ms;
  load.after(20000.0, took);
  check(load.here == 0 && load.rounds_in[1] == 64.0 && std::abs(load.ms - before - (20000.0 * 4.0 + 188.0)) < 1e-6 &&
            load.times.rounds_to_tell() == 0,
        "  and ends within a reply of 20,000 rounds, after 64: 188 ms with the way back, within what was paid for it");
}

void no_layout_is_slower_for_good() {
  // Decoding is in the layout the prices rank first, in three ways the prices are wrong.
  struct Case {
    const char* what;
    std::vector<double> priced, took;
  };
  const Case cases[] = {{"the entered one runs 3 times slower than priced", {4.0, 4.4}, {12.0, 4.4}},
                        {"both run faster than priced", {4.0, 6.0}, {2.0, 1.5}},
                        {"the other one 3 times faster", {4.0, 4.4}, {4.0, 1.5}},
                        {"the other one, priced twice as slow, runs twice as fast", {4.0, 8.0}, {4.0, 2.0}}};
  for (const Case& c : cases) {
    Replies load{.priced = c.priced, .move_ms = 60.0};
    int replies = 0;
    while (load.here == 0 && replies < 1000) load.after(64.0, c.took), ++replies;
    // The first trial pays the difference between the two prices, scaled down if decoding is faster.
    const double scale = std::min(c.took[0] / c.priced[0], 1.0);
    const double trial_ms = 120.0 + 2.0 * 64.0 * scale * std::max(0.0, c.priced[1] - c.priced[0]);
    check(load.trials == 1 && std::abs(replies * 64.0 * c.took[0] - trial_ms / 0.03) <= 2.0 * 64.0 * c.took[0],
          std::string(c.what) + ": the other tried after " + std::to_string(replies) + " replies");
    int kept = 0;
    for (int n = 0; n < 200; ++n) load.after(64.0, c.took), kept += load.here == 1;
    check(kept >= 190, "  and kept but for trials of the one left: " + std::to_string(kept) + " of 200 replies");
  }
}

void short_replies_then_chat() {
  // A chat; 60 replies of 8 rounds which take 1.9 times the first layout's prices and 2.4 times the other's; a chat.
  // The other is tried among the short ones or not: the chat is soon decoded in the faster layout again.
  const std::vector<double> chat{2.6, 4.1}, brief{7.6, 12.0};
  int slow = 0;
  for (int first = 0; first < 60; ++first) {
    Replies load{.priced = {4.0, 5.0}, .move_ms = 60.0};
    for (int n = 0; n < first; ++n) load.after(128.0, chat);
    for (int n = 0; n < 60; ++n) load.after(8.0, brief);
    int in_the_slower = 0;
    for (int n = 0; n < 200; ++n) in_the_slower += load.here == 1, load.after(128.0, chat);
    slow = std::max(slow, in_the_slower);
  }
  check(slow <= 20, "short replies between chats: at the most " + std::to_string(slow) +
                        " of 200 replies after them in the slower layout");
}

void only_a_layout_left_to_try_is_in_trial() {
  // The layout decoding is in for good is never one only tried.
  LayoutTimes times = nothing_timed(3, 0);
  const auto told = [&](bool fastest) {
    const bool tells = times.note({{TimedKind{}, one_token(32.0, 32.0)}});
    times.rated(fastest);
    return tells && !times.in_trial();
  };
  check(told(true), "32 timed rounds tell");
  times.enter(1, true);
  check(times.in_trial() && !times.note({{TimedKind{}, one_token(31.0, 31.0)}}) && times.in_trial() &&
            times.rounds_to_tell() == 1 && times.holds_move(-1),
        "  with one timed round left the trial still holds a session move");
  check(times.note({{TimedKind{}, one_token(1.0, 1.0)}}) && !times.in_trial() && times.rounds_to_tell() == 0,
        "  the last timed round ends the trial");
  times.rated(false);
  times.enter(2, true);
  check(times.in_trial() && told(false), "a trial right after one of another layout");
  times.enter(0, true);
  check(!times.in_trial(), "  going back to the layout before both is no trial, though one was paid");
  times.enter(1, true);
  told(true);
  times.enter(2, true);
  check(times.in_trial(), "  a layout whose trial rates it the fastest is left for a trial");
  told(false);
  times.enter(1, true);
  check(!times.in_trial(), "  and going back to it is none");
  check(times.known(0).visits == 1 && times.known(1).visits == 2 && times.known(2).visits == 2,
        "  every visit that told is counted");
}

void a_paid_trial_holds_other_moves() {
  // Layout 2's trial is paid while decoding is in 0; decoding moves to 1 for its rate before that trial is made.
  LayoutTimes times = nothing_timed(3, 0);
  times.pay(2, 1e4, 100.0);
  check(times.holds_move(1) && times.holds_move(-1) && !times.holds_move(2) &&
            times.try_out(2, 1.0, {}) == MoveTiming::stay,
        "a paid trial: until the layout decoding is in has told, neither made nor a move elsewhere");
  times.note({{TimedKind{}, one_token(32.0, 32.0)}});
  check(!times.holds_move(1) && times.try_out(2, 1.0, {}) == MoveTiming::now, "  then it is made");
  times.enter(1, false);
  check(times.paid_ms(2) == 300.0 && times.holds_move(0), "  what was paid stays over a move elsewhere");
  times.enter(2, true);
  check(times.paid_ms(2) == 0.0 && times.holds_move(0) && times.holds_move(-1), "  no move interrupts it");
}

void cold_rounds_after_a_move_are_left_out() {
  // The second layout is priced 10% faster and is; the first rounds after every move take 1.5 times as long.
  Replies load{.priced = {4.0, 3.6}, .move_ms = 300.0, .cold = 1.5};
  const std::vector<double> took{4.0, 3.6};
  int slower = 0;
  for (int n = 0; n < 20000; ++n) slower += load.here == 0, load.after(64.0, took);
  // Each trial of the slower one and its way back; the first move.
  check(load.here == 1 && load.moves == 2 * load.trials + 1 && slower < 100,
        "cold rounds after each move: " + std::to_string(load.moves) + " moves in 20000 replies, " +
            std::to_string(slower) + " in the slower layout");
}

// Random loads: prices up to twice off either way, two or three layouts, replies of any length.  The time lost against
// the best single layout stays within what the rule allows, whatever moves it made.
void losses_are_bounded() {
  std::mt19937_64 rng(20261228);
  const auto in = [&](double lo, double hi) { return lo + (hi - lo) * (double(rng() >> 11) * 0x1.0p-53); };
  int beyond = 0, not_best = 0, too_many = 0;
  double worst_share = 0.0, worst_of_bound = 0.0;
  for (int n = 0; n < 400; ++n) {
    const size_t layouts = 2 + rng() % 2;
    std::vector<double> priced, took;
    for (size_t i = 0; i < layouts; ++i) priced.push_back(in(2.0, 8.0)), took.push_back(priced[i] * in(0.5, 2.0));
    const double tokens = double(8 + rng() % 200), move_ms = in(20.0, 300.0);
    Replies load{.priced = priced, .move_ms = move_ms, .here = int(rng() % layouts)};
    const double best = *std::min_element(took.begin(), took.end());
    double ideal = 0.0;
    for (double decoded = 0.0; decoded < 3e5; decoded += tokens) load.after(tokens, took), ideal += tokens * best;
    const int ordinary = load.moves - load.trials;
    const double lost = load.ms - ideal;
    // What the rule allows.  A stay in a layout until its times tell, and the moves there and back; the trials of each
    // other layout that the time decoded pays for; and until the trial that finds the best one, the time in a worse.
    const double slowest = *std::max_element(took.begin(), took.end());
    const double trial = 2.0 * move_ms + (64.0 + tokens) * (slowest - best);
    double until_found = 0.0, trials = 0.0, small_lead = 0.0;
    for (size_t i = 0; i < layouts; ++i) {
      // Keep the same comparison against the fastest layout's own time across changes to trial pricing.
      const double cost = 2.0 * move_ms + std::max(64.0, 2.0 * tokens) * std::max(0.0, priced[i] - best);
      if (took[i] == best) until_found = (cost / 0.03 + 2.0 * tokens * slowest) * (1.0 - best / slowest);
      // The n-th takes n * n times as long to pay, so N of them take more than N^3 / 3 times the first.
      trials += 1.0 + std::cbrt(3.0 * 0.03 * load.ms / (2.0 * move_ms));
      // One the best leads by less than 3% is not left.
      if (0.97 * took[i] < best) small_lead = std::max(small_lead, ideal * (took[i] / best - 1.0));
    }
    const double bound = until_found + (trials + 2.0) * trial + small_lead;
    beyond += lost > bound;
    worst_of_bound = std::max(worst_of_bound, lost / bound);
    not_best += took[size_t(load.here)] > 1.05 * best && !load.times.in_trial();
    too_many += load.trials > trials || ordinary > load.trials + 2 * int(layouts);
    worst_share = std::max(worst_share, lost / ideal);
  }
  check(beyond == 0 && too_many == 0, "400 random loads: the time lost and the moves within what the rule allows (" +
                                          std::to_string(beyond) + ", " + std::to_string(too_many) +
                                          " beyond; at most " + std::to_string(worst_of_bound) + " of it)");
  check(not_best == 0 && worst_share < 0.05,
        "  they end in the best layout (" + std::to_string(not_best) + " not), at the worst " +
            std::to_string(100.0 * worst_share) + "% over it in 300,000 tokens");
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  stays_while_current_leads();
  moves_when_the_loss_pays_for_it();
  counts_the_tokens_ahead();
  forgets_when_the_other_stops_leading();
  waits_with_its_loss();
  waits_until_that_costs_what_it_saves();
  unknown_rates_forget();
  concurrency_alone_and_none();
  concurrency_weighs_time_and_skips_idle();
  mix_prices_its_rounds_at_each_layout();
  rounds_that_verified_nothing();
  timed_rounds_rate_their_layout();
  like_rounds_are_compared();
  prompt_transfers_across_replies();
  moves_do_not_change_the_ranking();
  kept_rounds_outlive_the_prices();
  a_small_lead_moves_nothing();
  a_cold_first_reply_moves_nothing();
  a_layout_priced_too_fast_is_left();
  trials_come_ever_more_rarely();
  a_trial_ends_within_a_reply();
  no_layout_is_slower_for_good();
  short_replies_then_chat();
  only_a_layout_left_to_try_is_in_trial();
  a_paid_trial_holds_other_moves();
  cold_rounds_after_a_move_are_left_out();
  losses_are_bounded();
  return flyx::test::finish("layout_rental_test");
}
