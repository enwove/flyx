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
//   * each round at the layout's price of it (lookup rounds by width, the others by round plan), the tokens no round
//     gave at its chain's rate, so a summary copied by lookup rounds and drafts that keep nearly all their drafts, and
//     a chat whose drafts keep a few, can each lead in another layout;
//   * a mix's rounds cost a layout no more than its chain's rate would take for their tokens, its chooser taking its
//     best round: a chat decoded by plain rounds where the drafter's weights are read from host memory leads with them
//     held, and decoding moves back there; every token from rounds that are the layout's best: the chain prices none;
//   * prices of sessions decoding together: each session's round its share of the launch;
//   * rounds and lookup widths past the prices add no time; mixes add, their timed wall time too.
//   plan::LayoutTimes, what replies took against their layout's prices:
//   * nothing timed: the factor 1, rates as priced; an untimed note changes nothing;
//   * the factor is the last replies' time over what the layout's prices say their rounds take (plan::rounds_ms), so a
//     layout one reply was timed in is rated at the tokens of that reply's rounds over their time;
//   * a layout never timed has the entered one's factor: a cold first reply, or a slow one, moves nothing;
//   * a layout decoding enters is rated by its own times after 64 rounds, the one left at how it ran beside it;
//   * a layout is tried, whatever its rate, once 3% of the time decoded has paid for it, four times as long after each
//     trial in vain; so no layout is slower than another for good, however wrong the prices, and random loads lose no
//     more than that against the best layout known beforehand;
//   * a trial in which nothing is timed ends by the prices;
//   * the token a reply's prompt gave is in neither: replies of two tokens that took what they are priced at leave the
//     factor at 1, and decoding moves to a faster layout;
//   * a round that verified none of the block it drafted counts at its own price, not its plan's;
//   * a layout priced faster whose replies took longer than priced is rated below one whose replies kept to its
//     prices, and decoding stays there.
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
using flyx::plan::mixed_ms;
using flyx::plan::mixed_rate;
using flyx::plan::MoveTiming;
using flyx::plan::plan_rounds_ms;
using flyx::plan::rounds_ms;
using flyx::plan::PreparedLayout;
using flyx::plan::weigh_prepared_layouts;
using flyx::test::check;

namespace {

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

void concurrency_alone_and_none() {
  DecodeConcurrency c;
  check(c.take() == 0, "nothing noted: no session decoded");
  c.note(0.0, 1);
  c.note(500.0, 0);
  c.note(9000.0, 0);
  check(c.take() == 1, "one session alone, then idle: 1");
  check(c.take() == 0, "taken: the count starts over");
}

void concurrency_weighs_time_and_skips_idle() {
  DecodeConcurrency c;
  // 300 ms of two sessions, 100 ms of one, 5 s idle (left out), 100 ms of three: (600 + 100 + 300) / 500 = 2.
  c.note(0.0, 2);
  c.note(300.0, 1);
  c.note(400.0, 0);
  c.note(5400.0, 3);
  c.note(5500.0, 0);
  check(c.take() == 2, "time-weighted over the decoding stretches only: 2");
  // 100 ms of two, 300 ms of one: 1.25, the nearest session 1.
  c.note(6000.0, 2);
  c.note(6100.0, 1);
  c.note(6400.0, 0);
  check(c.take() == 1, "a short pair among a lone session's time: 1");
  // The stretch open at a take is counted at the next one.
  c.note(7000.0, 4);
  check(c.take() == 0, "an open stretch: not yet counted");
  c.note(7200.0, 0);
  check(c.take() == 4, "the stretch closed: four sessions");
}

void concurrency_times_rounds() {
  DecodeConcurrency c;
  // 200 ms of two sessions' rounds, 40 read; 300 ms beside a prompt, 9 read; 100 ms of one session's, 12 read; idle.
  c.note(0.0, 2, 100.0, true);
  c.note(200.0, 2, 140.0, false);
  c.note(500.0, 1, 149.0, true);
  c.note(600.0, 0, 161.0, true);
  c.note(900.0, 0, 161.0, true);
  const DecodeConcurrency before = c;
  check(c.rounds_timed().rounds == 52.0 && c.rounds_timed().ms == 300.0,
        "the rounds timed: those of the stretches in which nothing but rounds ran");
  check(c.take() == 2 && c.rounds_timed().rounds == 0.0 && c.rounds_timed().ms == 0.0, "taken: they start over");
  c.give_back(before);
  check(c.rounds_timed().rounds == 52.0 && c.rounds_timed().ms == 300.0 && c.take() == 2,
        "given back: they count again");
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
  // Eight summaries copied from their documents: 1127 tokens, 849 of them from 56 lookup rounds of 15 drafts, 270
  // from 17 rounds of 15 drafts that kept nearly all of them, a reply's first from its prompt.
  DecodedMix summary;
  summary.tokens = 1127.0;
  summary.lookup_tokens = 849.0;
  summary.lookup_rounds = {0.0, 56.0};
  summary.round_tokens = 270.0;
  summary.rounds = {0.0, 17.0};
  const double held = mixed_rate(summary, held_chain, held_prices, 1);
  const double read = mixed_rate(summary, read_chain, read_prices, 1);
  check(std::abs(held - 1127.0 / (56.0 * 87.1 + 17.0 * 89.1 + 8.0 / held_chain)) < 1e-12,
        "each round at the layout's price of it, the tokens no round gave at the chain's");
  check(read > held, "summaries decode faster with more of the target on the device");
  // Eight chats: 1036 tokens from 250 rounds of 15 drafts and the replies' first.
  DecodedMix chat;
  chat.tokens = 1036.0;
  chat.round_tokens = 1028.0;
  chat.rounds = {0.0, 250.0};
  check(mixed_rate(chat, held_chain, held_prices, 1) >
            mixed_rate(chat, read_chain, read_prices, 1),
        "chat decodes faster with the drafter's weights held");
  DecodedMix rounds_only = chat;
  rounds_only.tokens = rounds_only.round_tokens;
  check(mixed_rate(rounds_only, held_chain, held_prices, 1) ==
            mixed_rate(rounds_only, 0.5 * held_chain, held_prices, 1),
        "every token from rounds that are the layout's best: the chain prices none");
  // The same chats where the drafter's weights are read from host memory, whose chooser drafts none there: 1028 plain
  // rounds.  At the held layout's price of a plain round (73.2 ms a token against 41.3) the held layout would trail
  // and decoding would stay; its chooser drafts instead, so those tokens cost it no more than its chain's rate.
  DecodedMix plain_chat;
  plain_chat.tokens = 1036.0;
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
  check(more.tokens == 3199.0 && more.lookup_tokens == 849.0 && more.lookup_rounds[1] == 56.0 &&
            more.round_tokens == 2326.0 && more.rounds[1] == 517.0 && more.ms == 18496.0,
        "mixes add, their timed wall time too");
}

void times_weigh_each_layout_at_what_its_replies_took() {
  // The same layouts' prices (mix_prices_its_rounds_at_each_layout), and a summary as each decoded it alone: 2 rounds
  // of 15 drafts and 7 lookup rounds of 15, 128 tokens, in 730 ms with the drafter's weights held and in 796 ms with
  // them in host memory, where its first rounds ran beside the host's other work while 5 MLPs ran on its CPU.
  const LayoutRoundPrices held_prices{.ms = {73.2, 89.1}, .lookup_ms = {86.9, 87.1}};
  const LayoutRoundPrices read_prices{.ms = {41.3, 173.4}, .lookup_ms = {48.6, 50.1}};
  const double held_chain = 0.044, read_chain = 1.0 / 41.3;
  DecodedMix reply;
  reply.tokens = 128.0;
  reply.lookup_tokens = 98.0;
  reply.lookup_rounds = {0.0, 7.0};
  reply.round_tokens = 29.0;
  reply.rounds = {0.0, 2.0};
  const double held_priced = rounds_ms(reply, held_chain, held_prices, 1);
  const double read_priced = rounds_ms(reply, read_chain, read_prices, 1);
  check(std::abs(held_priced - (7.0 * 87.1 + 2.0 * 89.1)) < 1e-9 &&
            std::abs(read_priced - (7.0 * 50.1 + 2.0 * 173.4)) < 1e-9,
        "a mix's rounds at the layout's prices of them");
  check(std::abs(mixed_ms(reply, held_chain, held_prices, 1) - (held_priced + 1.0 / 0.044)) < 1e-9 &&
            std::abs(mixed_ms(reply, read_chain, read_prices, 1) - (read_priced + 41.3)) < 1e-9,
        "and the token no round gave at its chain's");
  check(mixed_ms({}, held_chain, held_prices, 1) == 0.0 && mixed_ms(reply, 0.0, held_prices, 1) == 0.0 &&
            rounds_ms({}, held_chain, held_prices, 1) == 0.0 && rounds_ms(reply, 0.0, held_prices, 1) == 0.0,
        "no tokens, or no chain rated: no time");
  constexpr int kHeld = 0, kRead = 1;
  LayoutTimes times(2, kHeld);
  check(times.factor(kHeld) == 1.0 && times.factor(kRead) == 1.0, "nothing timed: every rate as priced");
  times.note(9.0, 9.0, 0.0, held_priced);
  times.note(9.0, 9.0, 730.0, 0.0);
  check(times.factor(kHeld) == 1.0, "an untimed note changes nothing");
  times.note(9.0, 9.0, 730.0, held_priced);
  check(times.factor(kHeld) == 730.0 / held_priced && times.factor(kRead) == times.factor(kHeld),
        "one reply timed: its time over its rounds' prices, and nothing said of which layout is faster");
  times.note(9.0, 9.0, 730.0, held_priced);
  // 36 rounds were decoded: the cold ones are over, and left out from here on.
  times.note(63.0, 63.0, 10.5 * held_priced, 7.0 * held_priced);
  check(std::abs(times.factor(kHeld) - 1.5) < 1e-12, "the first rounds in a layout are left out once 32 were decoded");
  check(times.note(9.0, 9.0, held_priced, held_priced), "after 64 more its own times count");
  const double kept = std::exp(-9.0 / 256.0), before = times.factor(kHeld);
  check(std::abs(before - (kept * 10.5 + 1.0) / (kept * 7.0 + 1.0)) < 1e-12,
        "the last replies weigh most: a round counts e times less 256 rounds later");
  // Decoding moves: rated at what it was entered at until its own times count, then at what it took; the layout left at
  // how it ran beside it, whatever slows both later.
  times.enter(kRead, /*trial=*/false);
  times.note(40.0, 40.0, 9.0 * read_priced, read_priced);
  times.note(55.0, 55.0, 3.0 * read_priced, read_priced);
  check(times.factor(kRead) == before && times.factor(kHeld) == before, "a layout's first rounds do not count yet");
  check(times.note(9.0, 9.0, 3.0 * read_priced, read_priced) && std::abs(times.factor(kRead) - 3.0) < 1e-12 &&
            std::abs(times.factor(kHeld) - before) < 1e-12,
        "after 32 and 64: its replies took 3 times its prices, the other's what they did");
  times.note(1e6, 1e6, 6.0 * read_priced, read_priced);
  check(std::abs(times.factor(kRead) - 6.0) < 1e-12 && std::abs(times.factor(kHeld) - 2.0 * before) < 1e-12,
        "everything twice as slow: both layouts are, and their order stands");
  const double held_rate = mixed_rate(reply, held_chain, held_prices, 1);
  const double read_rate = mixed_rate(reply, read_chain, read_prices, 1);
  check(read_rate > held_rate && read_rate / times.factor(kRead) < held_rate / times.factor(kHeld),
        "priced faster, timed slower: the layout whose replies kept to its prices leads");
}

// `w` noted and weighed, as the planner does.
LayoutChoice noted_and_weighed(const std::vector<PreparedLayout>& layouts, int here, double solve_ms,
                               const DecodeWeighing& w, const LayoutRounds& rounds, LayoutTimes* times,
                               std::vector<LayoutRental>* rentals) {
  note_layout_times(layouts, here, solve_ms, w, rounds, times, rentals);
  return weigh_prepared_layouts(layouts, here, solve_ms, w, rounds, times, rentals);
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
  PreparedLayout in, other;
  in.prices = in.together = other.prices = other.together = kBlockPrices;
  in.move_ms = other.move_ms = {0.0, 0.0};
  const auto factor_of = [&](const DecodedMix& timed) {
    LayoutTimes times(2, 0);
    std::vector<LayoutRental> rentals(2);
    return noted_and_weighed({in, other}, 0, 1.0, {.mix = timed, .timed = timed}, block_rounds(), &times, &rentals)
        .factor;
  };
  // 10 rounds that kept all 7 drafts and 40 that stopped: 10 x 31 + 40 x 4.43 ms, less than the 528 their 120 tokens
  // take by plain rounds.
  const DecodedMix mixed{
      .tokens = 120.0, .round_tokens = 120.0, .ms = 487.2, .rounds = {0.0, 10.0}, .stopped = {0.0, 40.0}};
  check(std::abs(factor_of(mixed) - 1.0) < 1e-12, "rounds that verified nothing are priced as such, not at the plan's "
                                                  "31 ms (" + std::to_string(factor_of(mixed)) + "x)");
  check(std::abs(rounds_ms(mixed, 1.0 / 4.40, kBlockPrices, 1) - 487.2) < 1e-9 &&
            std::abs(rounds_ms(mixed, 1.0 / 4.40, kBlockPrices, 2) - 243.6) < 1e-9,
        "each kind at its own price, two sessions' rounds together a half each");
  // 40 rounds of 4.5 ms that stopped, and nothing else: a token each, which plain rounds of 4.40 ms give for less.
  const DecodedMix stopped{.tokens = 40.0, .round_tokens = 40.0, .ms = 180.0, .stopped = {0.0, 40.0}};
  check(std::abs(factor_of(stopped) - 4.5 / 4.40) < 1e-12, "such rounds alone: no dearer than plain rounds");
  DecodedMix twice = mixed;
  twice.add(stopped);
  check(twice.stopped == std::vector<double>{0.0, 80.0} && twice.rounds == mixed.rounds, "mixes add these rounds too");
}

// Replies of two tokens, the prompt's and a plain round's, in a layout whose rounds take the 5 ms they are priced at,
// beside one of 4 ms: each loses 2 ms, and the second pays for a move of 3.
void short_replies_leave_exact_prices_alone() {
  PreparedLayout in, faster;
  in.prices = in.together = {.ms = {5.0}, .lookup_ms = {}, .stop_ms = {5.0}};
  faster.prices = faster.together = {.ms = {4.0}, .lookup_ms = {}, .stop_ms = {4.0}};
  in.move_ms = faster.move_ms = {3.0, 3.0};
  LayoutRounds rounds;
  rounds.plans = {{}};
  const DecodedMix reply{.tokens = 2.0, .round_tokens = 1.0, .ms = 5.0, .rounds = {1.0}};
  LayoutTimes times(2, 0);
  std::vector<LayoutRental> rentals(2);
  const auto weigh = [&] {
    return noted_and_weighed({in, faster}, 0, 0.0, {.mix = reply, .timed = reply}, rounds, &times, &rentals);
  };
  const LayoutChoice first = weigh(), second = weigh();
  check(first.factor == 1.0 && second.factor == 1.0,
        "the prompt's token is not held against the rounds' time (" + std::to_string(first.factor) + "x)");
  check(first.timing == MoveTiming::stay && std::abs(first.lost_ms - 2.0) < 1e-9 && moves(second.timing) &&
            second.to == 1,
        "short replies: decoding moves to the faster layout");
}

// Random replies, each decoded alone in a layout whose prices are random: once one is timed, that layout is rated at
// its rounds' tokens over the time they took, whichever of its rounds the chain's rate caps.
void one_timed_reply_rates_its_layout() {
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
    DecodedMix with_first = reply;  // the prompt's token beside them, which the time leaves out
    with_first.tokens += 1.0;
    const LayoutRoundPrices& entered = layouts[0].prices;
    capped += reply.round_tokens / layout_chain(rounds, entered) < plan_rounds_ms(reply, entered, 1);
    LayoutTimes times(2, 0);
    std::vector<LayoutRental> rentals(2);
    const LayoutChoice c =
        noted_and_weighed(layouts, 0, 0.0, {.mix = reply, .timed = with_first}, rounds, &times, &rentals);
    wrong += !(std::abs(c.rate * reply.ms / reply.tokens - 1.0) < 1e-12);
  }
  check(wrong == 0 && capped > 400 && capped < 3600,
        "one reply timed: the layout's rate is what its rounds took, " + std::to_string(wrong) + " of 4000 unlike it, " +
            std::to_string(capped) + " capped");
}

// How a reply's rounds are timed: alone, by the scheduler beside another generation, or not at all.
enum class Timed { alone, beside, never };

// A load of layouts whose rounds all give one token at `priced` ms each, replies of `tokens` tokens in turn taking
// `took` ms a token in the layout decoding is in, each weighed with a reply as long ahead.
struct Replies {
  std::vector<double> priced;
  double move_ms;
  int here = 0;
  double cold = 1.0;  // the first reply after each move takes this many times as long
  LayoutTimes times{int(priced.size()), here};
  std::vector<LayoutRental> rentals{priced.size()};
  double ms = 0.0;  // decoded and moved for
  int moves = 0, trials = 0;
  bool moved = false;
  LayoutChoice after(double tokens, const std::vector<double>& took, Timed timed = Timed::alone) {
    LayoutRounds rounds;
    rounds.plans = {{}};
    std::vector<PreparedLayout> layouts(priced.size());
    for (size_t i = 0; i < layouts.size(); ++i) {
      layouts[i].prices = layouts[i].together = {.ms = {priced[i]}, .lookup_ms = {}, .stop_ms = {priced[i]}};
      layouts[i].move_ms.assign(layouts.size(), move_ms);
    }
    const double reply_ms = tokens * took[size_t(here)] * (std::exchange(moved, false) ? cold : 1.0);
    DecodedMix reply{.tokens = tokens, .round_tokens = tokens, .rounds = {tokens}};
    DecodeWeighing w{.mix = reply, .ahead = tokens, .together = timed == Timed::beside ? 2 : 1};
    if (timed == Timed::beside) w.beside = {.rounds = 0.5 * tokens, .ms = 0.5 * reply_ms};  // half beside a prompt
    if (timed == Timed::alone) w.timed = reply, w.timed.ms = reply_ms;
    const LayoutChoice c = noted_and_weighed(layouts, here, 0.0, w, rounds, &times, &rentals);
    ms += reply_ms;
    if (c.timing == MoveTiming::now) ms += move_ms, here = c.to, ++moves, trials += c.trial, moved = true;
    return c;
  }
};

void a_cold_first_reply_moves_nothing() {
  // 11 rounds at 2.65 times their prices, then replies at 0.65; the other layout is priced 20% slower.
  Replies load{.priced = {4.0, 4.8}, .move_ms = 60.0};
  bool stays = load.after(11.0, {2.65 * 4.0, 4.8}).timing == MoveTiming::stay;
  for (int n = 0; n < 10; ++n) stays = stays && load.after(128.0, {0.65 * 4.0, 4.8}).timing == MoveTiming::stay;
  check(stays && load.here == 0, "a cold first reply says nothing of which layout is faster: no move");
}

void a_layout_priced_too_fast_is_left() {
  // Priced 10% faster, 1.5 times slower than that: entered by its price, left once its own times count.
  Replies load{.priced = {4.0, 3.6}, .move_ms = 60.0};
  const std::vector<double> took{4.0, 5.4};
  int away = 0;
  while (load.moves < 2 && away < 100) load.after(32.0, took), away += load.here == 1;
  // A cold reply and two that count; the last loses 1.4 ms a token as do the 32 ahead: past the move back.
  check(load.here == 0 && load.moves == 2 && load.trials == 0 && away == 3,
        "a layout priced too fast: entered, and left once its own times count (" + std::to_string(away) +
            " replies weighed there)");
  int more = 0;
  while (load.here == 0 && more < 1000) load.after(32.0, took), ++more;
  // The next is a trial: there and back, 120 ms, at 3% of the 4 ms a token.
  check(load.trials == 1 && std::abs(32.0 * more - 120.0 / (0.03 * 4.0)) <= 32.0,
        "  and tried again once 3% of the time decoded has paid for it (" + std::to_string(more) + " replies)");
}

void trials_come_ever_more_rarely() {
  // The other layout is priced and runs 1.5 times slower.  A trial costs 120 ms and two replies at 2 ms a token more:
  // 376 ms, paid by 3% of the time decoded, a quarter of that after the first in vain, 0.2% at the least.
  Replies load{.priced = {4.0, 6.0}, .move_ms = 60.0};
  std::vector<double> paid_in;
  double since = 0.0, tried_ms = 0.0;
  while (paid_in.size() < 5 && load.ms < 1e7) {
    const bool there = load.here == 1;
    const LayoutChoice c = load.after(64.0, {4.0, 6.0});
    since += there ? 0.0 : 256.0;
    if (c.trial && c.timing == MoveTiming::now) paid_in.push_back(std::exchange(since, 0.0));
    if (there && paid_in.size() == 1) tried_ms += 128.0;
  }
  const double shares[] = {0.03, 0.0075, 0.002, 0.002, 0.002};
  bool rarer = paid_in.size() == 5;
  for (size_t k = 0; rarer && k < paid_in.size(); ++k) rarer = std::abs(paid_in[k] - 376.0 / shares[k]) <= 256.0 * 1.01;
  check(rarer && load.moves == 9, "trials in vain: the next takes four times as long to pay, and never over 15 times");
  check(120.0 + tried_ms == 376.0, "  one costs what was paid for it: the way back is made as soon as its times count");
}

void no_layout_is_slower_for_good() {
  // Decoding is in the layout the prices rank first, in three ways the prices are wrong.
  struct Case {
    const char* what;
    std::vector<double> priced, took;
  };
  const Case cases[] = {{"the entered one runs 3 times slower than priced", {4.0, 4.4}, {12.0, 4.4}},
                        {"the other one 3 times faster", {4.0, 4.4}, {4.0, 1.5}},
                        {"the other one, priced twice as slow, runs twice as fast", {4.0, 8.0}, {4.0, 2.0}}};
  for (const Case& c : cases) {
    Replies load{.priced = c.priced, .move_ms = 60.0};
    int replies = 0;
    while (load.here == 0 && replies < 1000) load.after(64.0, c.took), ++replies;
    // What the trial costs by the prices, where the entered layout runs slower the other's as they are.
    const double token_ms = std::min(c.took[0] / c.priced[0], 1.0) * c.priced[1];
    const double trial_ms = 120.0 + 128.0 * std::max(0.0, token_ms - c.took[0]);
    check(load.trials == 1 && std::abs(replies * 64.0 * c.took[0] - trial_ms / 0.03) <= 64.0 * c.took[0],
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

void rounds_beside_each_other_are_timed() {
  // The entered layout, priced first, runs 3 times slower than priced.  Timed by the scheduler alone it is left all the
  // same: half of the rounds in stretches of nothing but rounds, so half as much time pays.
  Replies load{.priced = {4.0, 4.4}, .move_ms = 60.0};
  const std::vector<double> took{12.0, 4.4};
  int replies = 0;
  while (load.here == 0 && replies < 1000) load.after(64.0, took, Timed::beside), ++replies;
  check(load.trials == 1 && std::abs(replies * 32.0 * 12.0 - 120.0 / 0.03) <= 32.0 * 12.0,
        "generations beside each other: the other layout tried after " + std::to_string(replies) + " replies");
  for (int n = 0; n < 20; ++n) load.after(64.0, took, Timed::beside);
  check(load.here == 1 && std::abs(load.times.factor(0) / load.times.factor(1) - 3.0) < 1e-9,
        "  and kept, by what the scheduler timed in both");
}

void nothing_timed_tries_nothing() {
  // An hour in which nothing times the rounds: a trial could tell nothing, so none is made and none is in vain.
  Replies load{.priced = {4.0, 4.4}, .move_ms = 60.0};
  const std::vector<double> took{12.0, 4.4};
  while (load.ms < 3.6e6) load.after(64.0, took, Timed::never);
  check(load.moves == 0, "nothing timed: no trial, the prices decide");
  int replies = 0;
  while (load.here == 0 && replies < 1000) load.after(64.0, took), ++replies;
  check(std::abs(replies * 768.0 - 120.0 / 0.03) <= 768.0,
        "  and the first trial comes as soon as ever once replies are timed (" + std::to_string(replies) + ")");
}

void few_timed_rounds_tell_nothing() {
  // A trial of 260 rounds of which 8 were timed, cold ones among them at 2.65 times the prices.
  LayoutTimes times(2, 0);
  times.note(32.0, 32.0, 32.0, 32.0);
  times.note(64.0, 64.0, 64.0, 64.0);
  times.pay(1, 1e4, 100.0, 100.0);
  check(times.try_out(1, 1.0, {}) == MoveTiming::now, "a trial is paid and the entered layout's times count: made");
  times.enter(1, /*trial=*/true);
  times.note(32.0, 0.0, 0.0, 0.0);
  times.note(70.0, 8.0, 21.2, 8.0);
  check(times.in_trial() && times.holds_move(0) && times.factor(1) == 1.0, "70 rounds, 8 timed: the trial goes on");
  const bool counts = times.note(190.0, 0.0, 0.0, 0.0);
  check(!counts && !times.in_trial() && !times.holds_move(0) && times.known(1).slowness == 1.0 &&
            times.known(1).tried_in_vain == 0,
        "  260 and no more timed: over, nothing learned and none in vain");
  times.enter(0, /*trial=*/false);
  times.note(32.0, 32.0, 32.0, 32.0);
  check(times.note(64.0, 64.0, 192.0, 64.0) && times.known(0).slowness == 1.0 && times.factor(0) == 3.0 &&
            times.factor(1) == 3.0,
        "  nor by times that count after it: they are held against none of the layout left");
}

void trials_that_find_the_faster_layout_are_not_in_vain() {
  // Two texts in turn, one faster in each layout; the prices rank them alike in both.
  const std::vector<double> chat{4.0, 6.0}, code{6.0, 4.0};
  Replies load{.priced = {4.0, 4.4}, .move_ms = 60.0};
  int phases_behind = 0;
  double early = 0.0, late = 0.0;  // the share of the time in the slower layout
  constexpr int kPhases = 60, kReplies = 1500;
  for (int phase = 0; phase < kPhases; ++phase) {
    int slower = 0;
    for (int n = 0; n < kReplies; ++n) {
      slower += load.here != phase % 2;
      load.after(64.0, phase % 2 ? code : chat);
    }
    const double share = double(slower) / kReplies;
    phases_behind += share > 0.5;
    (phase < kPhases / 2 ? early : late) += share / (kPhases / 2);
  }
  // A trial costs at the most 120 ms and 128 tokens at 2 ms, which 0.2% of the time pays in 188 s: 490 replies.
  check(phases_behind == 0 && late < 0.33 && late < early + 0.05,
        "texts in turn: each is followed, in the slower layout " + std::to_string(100.0 * early) +
            "% of the first 30, " + std::to_string(100.0 * late) + "% of the last 30");
  // A trial that finds the faster layout, and a stay there: when text turns, its next one is as cheap as the first.
  LayoutTimes times(2, 0);
  const auto stay = [&](double factor) {
    times.note(32.0, 32.0, 32.0, 32.0);
    return times.note(64.0, 64.0, 64.0 * factor, 64.0);
  };
  stay(1.0);
  times.enter(1, true);
  check(stay(2.0), "a trial's own times count");
  times.rated(false);
  check(times.known(1).tried_in_vain == 1 && !times.in_trial(), "  rated the slower: in vain");
  times.enter(0, false);
  stay(1.0);
  times.enter(1, true);
  stay(0.5);
  times.rated(true);
  times.enter(0, false);
  check(times.known(1).tried_in_vain == 0, "  rated the faster: none is in vain any more, however it is left");
}

void moves_at_every_weighing_leave_room_for_a_trial() {
  // Chat and copying in turn, long replies: drafted rounds are fastest in the first layout, lookups in the second, and
  // decoding moves at every weighing.  Both kinds run twice as fast in the third, priced the slowest.
  LayoutRounds rounds;
  rounds.plans = {{}};
  rounds.lookup_widths = {15};
  std::vector<PreparedLayout> layouts(3);
  const double plain[] = {4.0, 8.0, 9.0}, lookup[] = {60.0, 30.0, 70.0};
  for (size_t i = 0; i < 3; ++i) {
    layouts[i].prices = {.ms = {plain[i]}, .lookup_ms = {lookup[i]}, .stop_ms = {plain[i]}};
    layouts[i].together = layouts[i].prices;
    layouts[i].move_ms.assign(3, 100.0);
  }
  LayoutTimes times(3, 0);
  std::vector<LayoutRental> rentals(3);
  int here = 0, moves = 0, entered = -1;
  double ms = 0.0;
  int in_third = 0;
  for (int n = 0; n < 400; ++n) {
    DecodedMix reply;
    if (n % 2) reply.tokens = reply.lookup_tokens = 1600.0, reply.lookup_rounds = {100.0};
    else reply.tokens = reply.round_tokens = 400.0, reply.rounds = {400.0};
    // The third takes 2 ms a token of chat, and 15 a round of copying.
    const double priced = n % 2 ? 100.0 * lookup[here] : 400.0 * plain[here];
    reply.ms = here == 2 ? (n % 2 ? 1500.0 : 800.0) : priced;
    ms += reply.ms;
    in_third += here == 2;
    const LayoutChoice c = noted_and_weighed(layouts, here, 0.0, {.mix = reply, .timed = reply, .ahead = 400.0},
                                             rounds, &times, &rentals);
    if (c.timing != MoveTiming::now) continue;
    here = c.to;
    if (here == 2 && entered < 0) entered = n;
    moves += entered < 0;
  }
  // A trial there costs at the most 200 ms and 800 tokens at 5 ms by the prices: 140 s at 3%, some 80 replies.
  check(moves > 10, "text in turn: decoding moves back and forth with it (" + std::to_string(moves) + " moves)");
  check(entered > 0 && entered <= 100 && in_third > 250,
        "  and the third layout is tried all the same, after " + std::to_string(entered) + " replies, and kept for " +
            std::to_string(in_third) + " of 400");
}

void cold_rounds_after_a_move_are_left_out() {
  // The second layout is priced 10% faster and is; the first reply after every move takes 1.25 times as long.
  Replies load{.priced = {4.0, 3.6}, .move_ms = 300.0, .cold = 1.25};
  const std::vector<double> took{4.0, 3.6};
  int ordinary = 0, slower = 0;
  for (int n = 0; n < 20000; ++n) {
    slower += load.here == 0;
    const LayoutChoice c = load.after(64.0, took);
    ordinary += c.timing == MoveTiming::now && !c.trial;
  }
  // Each trial of the slower one and its way back; the first move.
  check(load.here == 1 && ordinary == load.trials + 1 && load.trials <= 3.0 + 0.002 * load.ms / 600.0 && slower < 100,
        "a cold reply after each move: " + std::to_string(load.moves) + " moves in 20000 replies, " +
            std::to_string(slower) + " in the slower layout");
}

// Random loads: prices up to twice off either way, two or three layouts, replies of any length, whose pace a change of
// text moves for all layouts alike.  The time lost against the best single layout stays within what the rule allows,
// whatever moves it made.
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
    int ordinary = 0;
    double ideal = 0.0;
    for (double decoded = 0.0; decoded < 3e5; decoded += tokens) {
      const LayoutChoice c = load.after(tokens, took);
      ordinary += c.timing == MoveTiming::now && !c.trial;
      ideal += tokens * best;
    }
    const double lost = load.ms - ideal;
    // What the rule allows.  A stay in a layout until its times count, and the moves there and back; the trials of each
    // other layout that the time decoded pays for; and until the trial that finds the best one, the time in a worse.
    const double stay = tokens * (std::ceil(32.0 / tokens) + std::ceil(64.0 / tokens));
    const double slowest = *std::max_element(took.begin(), took.end());
    const double trial = 2.0 * move_ms + stay * (slowest - best);
    double until_found = 0.0, trials = 0.0;
    for (size_t i = 0; i < layouts; ++i) {
      // The dearest it is priced: what its tokens lose at its price, against the fastest layout's own time.
      const double cost = 2.0 * move_ms + std::max(2.0 * tokens, 96.0) * std::max(0.0, priced[i] - best);
      if (took[i] == best) until_found = (cost / 0.03 + 2.0 * tokens * slowest) * (1.0 - best / slowest);
      trials += 3.0 + 0.002 * load.ms / (2.0 * move_ms);  // at 3%, 0.75%, then 0.2%
    }
    const double bound = until_found + (trials + 2.0) * trial;
    beyond += lost > bound;
    worst_of_bound = std::max(worst_of_bound, lost / bound);
    not_best += took[size_t(load.here)] > 1.05 * best && !load.times.in_trial();
    too_many += load.trials > trials || ordinary > load.trials + int(layouts);
    worst_share = std::max(worst_share, lost / ideal);
  }
  check(beyond == 0 && too_many == 0, "400 random loads: the time lost and the moves within what the rule allows (" +
                                          std::to_string(beyond) + ", " + std::to_string(too_many) +
                                          " beyond; at most " +
                                          std::to_string(worst_of_bound) + " of it)");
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
  concurrency_times_rounds();
  mix_prices_its_rounds_at_each_layout();
  times_weigh_each_layout_at_what_its_replies_took();
  rounds_that_verified_nothing();
  short_replies_leave_exact_prices_alone();
  one_timed_reply_rates_its_layout();
  a_cold_first_reply_moves_nothing();
  a_layout_priced_too_fast_is_left();
  trials_come_ever_more_rarely();
  no_layout_is_slower_for_good();
  short_replies_then_chat();
  rounds_beside_each_other_are_timed();
  nothing_timed_tries_nothing();
  few_timed_rounds_tell_nothing();
  trials_that_find_the_faster_layout_are_not_in_vain();
  moves_at_every_weighing_leave_room_for_a_trial();
  cold_rounds_after_a_move_are_left_out();
  losses_are_bounded();
  return flyx::test::finish("layout_rental_test");
}
