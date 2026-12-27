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
//   * until both have run, the one observed factor scales both layouts without changing their order;
//   * the factor is all the replies' time over all their rounds' prices (plan::rounds_ms);
//   * a layout priced faster whose replies took longer than priced is rated below one whose replies kept to its
//     prices, and decoding stays there.
#include <cmath>
#include <string>
#include <vector>

#include "core/plan/unified_planner.h"
#include "tests/common/check.h"

using flyx::plan::DecodeConcurrency;
using flyx::plan::DecodedMix;
using flyx::plan::LayoutRental;
using flyx::plan::LayoutTimes;
using flyx::plan::mixed_rate;
using flyx::plan::MoveTiming;
using flyx::plan::rounds_ms;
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
  const std::vector<double> held_rounds = {73.2, 89.1}, read_rounds = {41.3, 173.4};
  const std::vector<double> held_lookup = {86.9, 87.1}, read_lookup = {48.6, 50.1};
  check(mixed_rate({}, held_chain, held_rounds, held_lookup, 1) == held_chain, "nothing decoded: the chain's rate");
  // Eight summaries copied from their documents: 1127 tokens, 849 of them from 56 lookup rounds of 15 drafts, 270
  // from 17 rounds of 15 drafts that kept nearly all of them, a reply's first from its prompt.
  DecodedMix summary;
  summary.tokens = 1127.0;
  summary.lookup_tokens = 849.0;
  summary.lookup_rounds = {0.0, 56.0};
  summary.round_tokens = 270.0;
  summary.rounds = {0.0, 17.0};
  const double held = mixed_rate(summary, held_chain, held_rounds, held_lookup, 1);
  const double read = mixed_rate(summary, read_chain, read_rounds, read_lookup, 1);
  check(std::abs(held - 1127.0 / (56.0 * 87.1 + 17.0 * 89.1 + 8.0 / held_chain)) < 1e-12,
        "each round at the layout's price of it, the tokens no round gave at the chain's");
  check(read > held, "summaries decode faster with more of the target on the device");
  // Eight chats: 1036 tokens from 250 rounds of 15 drafts and the replies' first.
  DecodedMix chat;
  chat.tokens = 1036.0;
  chat.round_tokens = 1028.0;
  chat.rounds = {0.0, 250.0};
  check(mixed_rate(chat, held_chain, held_rounds, held_lookup, 1) >
            mixed_rate(chat, read_chain, read_rounds, read_lookup, 1),
        "chat decodes faster with the drafter's weights held");
  DecodedMix rounds_only = chat;
  rounds_only.tokens = rounds_only.round_tokens;
  check(mixed_rate(rounds_only, held_chain, held_rounds, held_lookup, 1) ==
            mixed_rate(rounds_only, 0.5 * held_chain, held_rounds, held_lookup, 1),
        "every token from rounds that are the layout's best: the chain prices none");
  // The same chats where the drafter's weights are read from host memory, whose chooser drafts none there: 1028 plain
  // rounds.  At the held layout's price of a plain round (73.2 ms a token against 41.3) the held layout would trail
  // and decoding would stay; its chooser drafts instead, so those tokens cost it no more than its chain's rate.
  DecodedMix plain_chat;
  plain_chat.tokens = 1036.0;
  plain_chat.round_tokens = 1028.0;
  plain_chat.rounds = {1028.0, 0.0};
  const double held_plain = mixed_rate(plain_chat, held_chain, held_rounds, held_lookup, 1);
  const double read_plain = mixed_rate(plain_chat, read_chain, read_rounds, read_lookup, 1);
  check(std::abs(held_plain - held_chain) < 1e-12, "rounds the layout's best round beats: their tokens at its chain");
  check(held_plain > read_plain, "a chat decoded by plain rounds with the drafter in host memory leads with it held");
  LayoutRental back;
  check(moves(back.leave(plain_chat.tokens, read_plain, held_plain, 151.4, 112.0)), "and decoding moves back there");
  // Two sessions whose rounds share a launch as cheaply as one session's: each one's round is half of the pair's and
  // the chain gives twice the tokens, so the pair decodes the mix twice as fast.
  check(std::abs(mixed_rate(summary, 2.0 * held_chain, held_rounds, held_lookup, 2) - 2.0 * held) < 1e-12,
        "two sessions in one launch: twice one session's tokens a millisecond");
  // Rounds and lookup widths the prices do not cover add no time; their tokens are still the mix's.
  DecodedMix wider = summary;
  wider.lookup_rounds.push_back(5.0);
  wider.rounds.push_back(5.0);
  check(mixed_rate(wider, held_chain, held_rounds, held_lookup, 1) == held, "rounds past the prices: no time added");
  DecodedMix more = chat;
  chat.ms = 18496.0;
  more.add(summary);
  more.add(chat);
  check(more.tokens == 3199.0 && more.lookup_tokens == 849.0 && more.lookup_rounds[1] == 56.0 &&
            more.round_tokens == 2326.0 && more.rounds[1] == 517.0 && more.ms == 18496.0,
        "mixes add, their timed wall time too");
}

void one_timed_layout_keeps_the_prices_comparable() {
  LayoutTimes held, read;
  held.note(20.0, 10.0);
  check(read.factor(held) == 2.0 && held.factor(read) == 2.0, "the untimed layout shares the observed slowdown");
  LayoutRental r;
  check(!r.leave(100.0, 0.10 / held.factor(read), 0.09 / read.factor(held), 1.0),
        "a slower layout does not win just because it has not decoded yet");
  check(r.leave(100.0, 0.10 / held.factor(read), 0.12 / read.factor(held), 300.0),
        "a faster layout can still earn a move at the observed cost per token");
  read.note(12.0, 10.0);
  check(read.factor(held) == 1.2 && held.factor(read) == 2.0, "each factor counts only that layout's own samples");
}

void times_weigh_each_layout_at_what_its_replies_took() {
  // The same layouts' prices (mix_prices_its_rounds_at_each_layout), and a summary as each decoded it alone: 2 rounds
  // of 15 drafts and 7 lookup rounds of 15, 128 tokens, in 730 ms with the drafter's weights held and in 796 ms with
  // them in host memory, where its first rounds ran beside the host's other work while 5 MLPs ran on its CPU.
  const std::vector<double> held_rounds = {73.2, 89.1}, read_rounds = {41.3, 173.4};
  const std::vector<double> held_lookup = {86.9, 87.1}, read_lookup = {48.6, 50.1};
  const double held_chain = 0.044, read_chain = 1.0 / 41.3;
  DecodedMix reply;
  reply.tokens = 128.0;
  reply.lookup_tokens = 98.0;
  reply.lookup_rounds = {0.0, 7.0};
  reply.round_tokens = 29.0;
  reply.rounds = {0.0, 2.0};
  const double held_priced = rounds_ms(reply, held_rounds, held_lookup, 1);
  const double read_priced = rounds_ms(reply, read_rounds, read_lookup, 1);
  check(std::abs(held_priced - (7.0 * 87.1 + 2.0 * 89.1)) < 1e-9 &&
            std::abs(read_priced - (7.0 * 50.1 + 2.0 * 173.4)) < 1e-9,
        "a mix's rounds at the layout's prices of them");
  LayoutTimes held, read;
  check(held.factor(read) == 1.0 && read.factor(held) == 1.0, "nothing timed: the rate as priced");
  held.note(0.0, held_priced);
  held.note(730.0, 0.0);
  check(held.factor(read) == 1.0, "an untimed note changes nothing");
  held.note(730.0, held_priced);
  read.note(796.0, read_priced);
  held.note(1460.0, 2.0 * held_priced);
  check(std::abs(held.factor(read) - 2190.0 / (3.0 * held_priced)) < 1e-12, "the replies' time over their rounds' prices");
  const double held_rate = mixed_rate(reply, held_chain, held_rounds, held_lookup, 1);
  const double read_rate = mixed_rate(reply, read_chain, read_rounds, read_lookup, 1);
  const double held_timed = held_rate / held.factor(read), read_timed = read_rate / read.factor(held);
  check(read_rate > held_rate && read_timed < held_timed,
        "priced faster, timed slower: the layout whose replies kept to its prices leads");
  LayoutRental r;
  check(!moves(r.leave(128.0, held.rate(held_rate), read.rate(read_rate), 122.6, 112.0)) && r.lost_ms() == 0.0,
        "decoding stays where the replies were faster");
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
  one_timed_layout_keeps_the_prices_comparable();
  times_weigh_each_layout_at_what_its_replies_took();
  return flyx::test::finish("layout_rental_test");
}
