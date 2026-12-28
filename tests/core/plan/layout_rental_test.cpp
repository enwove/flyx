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
//   plan::LayoutTimes, what a layout's replies took against its prices:
//   * nothing timed: the factor 1, rates as priced; an untimed note changes nothing;
//   * the factor is all the replies' time over what the layout's prices say their rounds take (plan::rounds_ms), so a
//     layout one reply was timed in is rated at the tokens of that reply's rounds over their time;
//   * the token a reply's prompt gave is in neither: replies of two tokens that took what they are priced at leave the
//     factor at 1, and decoding moves to a faster layout;
//   * a round that verified none of the block it drafted counts at its own price, not its plan's;
//   * a layout priced faster whose replies took longer than priced is rated below one whose replies kept to its
//     prices, and decoding stays there.
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "core/plan/unified_planner.h"
#include "tests/common/check.h"

using flyx::plan::DecodeConcurrency;
using flyx::plan::DecodedMix;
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
  LayoutTimes held, read;
  check(held.factor() == 1.0 && held.rate(0.16) == 0.16, "nothing timed: the rate as priced");
  held.note(0.0, held_priced);
  held.note(730.0, 0.0);
  check(held.factor() == 1.0, "an untimed note changes nothing");
  held.note(730.0, held_priced);
  read.note(796.0, read_priced);
  held.note(1460.0, 2.0 * held_priced);
  check(std::abs(held.factor() - 2190.0 / (3.0 * held_priced)) < 1e-12, "the replies' time over their rounds' prices");
  const double held_rate = mixed_rate(reply, held_chain, held_prices, 1);
  const double read_rate = mixed_rate(reply, read_chain, read_prices, 1);
  check(read_rate > held_rate && read.rate(read_rate) < held.rate(held_rate),
        "priced faster, timed slower: the layout whose replies kept to its prices leads");
  DecodedMix its_rounds = reply;
  its_rounds.tokens = 127.0;
  check(std::abs(read.rate(mixed_rate(its_rounds, read_chain, read_prices, 1)) - 127.0 / 796.0) < 1e-12,
        "one reply timed: the layout's rate for its rounds is what they took");
  LayoutRental r;
  check(!moves(r.leave(128.0, held.rate(held_rate), read.rate(read_rate), 122.6, 112.0)) && r.lost_ms() == 0.0,
        "decoding stays where the replies were faster");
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
    std::vector<LayoutTimes> times(2);
    std::vector<LayoutRental> rentals(2);
    return weigh_prepared_layouts({in, other}, 0, 1.0, {.mix = timed, .timed = timed}, block_rounds(), &times, &rentals)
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
  std::vector<LayoutTimes> times(2);
  std::vector<LayoutRental> rentals(2);
  const auto weigh = [&] {
    return weigh_prepared_layouts({in, faster}, 0, 0.0, {.mix = reply, .timed = reply}, rounds, &times, &rentals);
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
    std::vector<LayoutTimes> times(2);
    std::vector<LayoutRental> rentals(2);
    const LayoutChoice c =
        weigh_prepared_layouts(layouts, 0, 0.0, {.mix = reply, .timed = with_first}, rounds, &times, &rentals);
    wrong += !(std::abs(c.rate * reply.ms / reply.tokens - 1.0) < 1e-12);
  }
  check(wrong == 0 && capped > 400 && capped < 3600,
        "one reply timed: the layout's rate is what its rounds took, " + std::to_string(wrong) + " of 4000 unlike it, " +
            std::to_string(capped) + " capped");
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
  times_weigh_each_layout_at_what_its_replies_took();
  rounds_that_verified_nothing();
  short_replies_leave_exact_prices_alone();
  one_timed_reply_rates_its_layout();
  return flyx::test::finish("layout_rental_test");
}
