// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// core/plan/layout_rental.h.  Pure CPU:
//   plan::LayoutRental, when decoding leaves its decode layout for another:
//   * no move while the current layout leads or ties;
//   * a move once the time lost against the other layout reaches the move's cost, not before; the loss starts over
//     after it;
//   * the tokens expected before the next call count with the loss: a move before them where they would lose the rest
//     of the move's cost, never counted as lost where it stays;
//   * a call where the other layout no longer leads forgets the loss, as does one with a rate not above 0 (unknown);
//     an endless rate of the other loses a finite time a token.
//   plan::DecodeConcurrency, the sessions decoding together:
//   * none decoded: 0; one session alone: 1;
//   * stretches weighed by their wall time, idle time between them left out, rounded to the nearest session;
//   * each take starts the count over.
//   plan::mixed_rate, a layout's rate for what was decoded:
//   * nothing decoded: the chain's rate;
//   * lookup rounds at the layout's lookup prices, the other tokens at its chain's rate, so a summary copied by lookup
//     rounds and a chat drafted by the drafter can each lead in another layout;
//   * prices of sessions decoding together: each session's lookup round its share of the launch;
//   * lookup widths past the prices add no time; mixes add.
#include <cmath>
#include <string>
#include <vector>

#include "core/plan/layout_rental.h"
#include "tests/common/check.h"

using flyx::plan::DecodeConcurrency;
using flyx::plan::DecodedMix;
using flyx::plan::LayoutRental;
using flyx::plan::mixed_rate;
using flyx::test::check;

namespace {

void stays_while_current_leads() {
  LayoutRental r;
  check(!r.leave(1000.0, 0.10, 0.10, 1.0) && !r.leave(1000.0, 0.10, 0.05, 1.0) && r.lost_ms() == 0.0,
        "current layout as fast or faster: no move, nothing lost");
}

void moves_when_the_loss_pays_for_it() {
  // 10 against 20 tokens a ms: 0.05 ms lost a token; a move of 100 ms pays after 2,000 tokens.
  LayoutRental r;
  const double current = 10.0, other = 20.0, move = 100.0;
  const bool stayed = !r.leave(1000.0, current, other, move);
  check(stayed && std::fabs(r.lost_ms() - 50.0) < 1e-9,
        "half the move's cost lost: stay (" + std::to_string(r.lost_ms()) + " ms)");
  check(r.leave(1000.0, current, other, move) && r.lost_ms() == 0.0,
        "the move's cost lost: move, the loss starts over");
}

void counts_the_tokens_ahead() {
  // 0.05 ms lost a token, a 100 ms move: 1,000 tokens decoded lose half of it.
  LayoutRental r;
  check(!r.leave(1000.0, 10.0, 20.0, 100.0, 999.0) && std::fabs(r.lost_ms() - 50.0) < 1e-9,
        "999 tokens ahead lose less than the rest of the move: stay, only the tokens decoded lost");
  check(!r.leave(0.0, 10.0, 20.0, 100.0, -1000.0) && std::fabs(r.lost_ms() - 50.0) < 1e-9,
        "tokens ahead below none count as none");
  check(r.leave(0.0, 10.0, 20.0, 100.0, 1000.0) && r.lost_ms() == 0.0,
        "1,000 tokens ahead lose the rest: move before them, the loss starts over");
  LayoutRental fresh;
  check(fresh.leave(4.0, 10.0, 20.0, 100.0, 2000.0),
        "a short generation decoded, a long one ahead that alone loses the move: move before it");
  check(!LayoutRental{}.leave(4.0, 20.0, 10.0, 100.0, 1e9), "the current layout leads: tokens ahead move nothing");
}

void forgets_when_the_other_stops_leading() {
  LayoutRental r;
  check(!r.leave(1500.0, 10.0, 20.0, 100.0) && r.lost_ms() > 0.0, "the other layout leads: the loss grows");
  check(!r.leave(10.0, 10.0, 8.0, 100.0) && r.lost_ms() == 0.0,
        "the current layout leads again: the loss is forgotten");
  check(!r.leave(1500.0, 10.0, 20.0, 100.0), "the loss counted again from nothing: no move yet");
}

void unknown_rates_forget() {
  LayoutRental r;
  check(!r.leave(1500.0, 10.0, 20.0, 100.0) && r.lost_ms() > 0.0, "the other layout leads: the loss grows");
  check(!r.leave(1000.0, 0.0, INFINITY, 100.0) && r.lost_ms() == 0.0,
        "no current rate (0 against an endless other): the loss is forgotten, never NaN");
  check(!r.leave(1000.0, 10.0, NAN, 100.0) && r.lost_ms() == 0.0, "no other rate: the loss is forgotten");
  check(!r.leave(500.0, 10.0, INFINITY, 100.0) && std::fabs(r.lost_ms() - 50.0) < 1e-9,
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

void mix_prices_lookup_rounds_at_each_layout() {
  // A held drafter's layout: its chain 44 tokens/s, a lookup round of 15 drafts 98 ms; the layout that reads the
  // drafter's weights from host memory: 36 tokens/s, 57 ms (Muse-Glimmer 30B Q4_K with DFlash2 on a 5090 kept to
  // 15.1 GB).
  const double held_chain = 0.044, read_chain = 0.036;
  const std::vector<double> held_lookup = {90.0, 98.0}, read_lookup = {50.0, 57.0};
  check(mixed_rate({}, held_chain, held_lookup, 1) == held_chain, "nothing decoded: the chain's rate");
  // A summary copied from its document: 1055 tokens, 871 of them from 56 lookup rounds of 15 drafts.
  DecodedMix summary;
  summary.tokens = 1055.0;
  summary.lookup_tokens = 871.0;
  summary.lookup_rounds = {0.0, 56.0};
  const double held = mixed_rate(summary, held_chain, held_lookup, 1);
  const double read = mixed_rate(summary, read_chain, read_lookup, 1);
  check(std::abs(held - 1055.0 / (56.0 * 98.0 + 184.0 / held_chain)) < 1e-12, "lookup rounds at their price, the rest at the chain's");
  check(read > held, "a summary decodes faster with more of the target on the device");
  // Chat: 1036 tokens, 3 of them from 3 lookup rounds.
  DecodedMix chat;
  chat.tokens = 1036.0;
  chat.lookup_tokens = 3.0;
  chat.lookup_rounds = {0.0, 3.0};
  check(mixed_rate(chat, held_chain, held_lookup, 1) > mixed_rate(chat, read_chain, read_lookup, 1),
        "chat decodes faster with the drafter's weights held");
  // Two sessions whose rounds share a launch as cheaply as one session's: each one's lookup round is half of the pair's
  // and the chain gives twice the tokens, so the pair decodes the mix twice as fast.
  check(std::abs(mixed_rate(summary, 2.0 * held_chain, held_lookup, 2) - 2.0 * held) < 1e-12,
        "two sessions in one launch: twice one session's tokens a millisecond");
  // Lookup widths the prices do not cover add no time; their tokens are still the mix's.
  DecodedMix wider = summary;
  wider.lookup_rounds.push_back(5.0);
  check(mixed_rate(wider, held_chain, held_lookup, 1) == held, "a width past the prices: no time added");
  DecodedMix more = chat;
  more.add(summary);
  check(more.tokens == 2091.0 && more.lookup_tokens == 874.0 && more.lookup_rounds[1] == 59.0, "mixes add");
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  stays_while_current_leads();
  moves_when_the_loss_pays_for_it();
  counts_the_tokens_ahead();
  forgets_when_the_other_stops_leading();
  unknown_rates_forget();
  concurrency_alone_and_none();
  concurrency_weighs_time_and_skips_idle();
  mix_prices_lookup_rounds_at_each_layout();
  return flyx::test::finish("layout_rental_test");
}
