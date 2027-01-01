// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <limits>
#include <vector>

#include "flyx/backend_types.h"

namespace flyx::plan {

// The speculation's choices by tokens a millisecond.  core/speculation learns what each round gives (acceptance by
// position, a copy's chances) and what it costs (RoundCosts), quotes its options and takes the choice from these; its
// probes (what to measure next) are its own.

// A round's price at the context it runs at (ms) and the tokens it is expected to give.
struct RoundQuote {
  double ms = 0.0;
  double tokens = 1.0;
};

// Of the quotes offered, the one whose tokens / ms is greatest.  A quote replaces the one held only where its rate is
// greater, so of equal rates the first offered stays, as a first NaN does, and a NaN offered later replaces nothing:
// a choice states its tie by the order it offers (its incumbent first).  Indices are the caller's, 0 or more.
class FastestRound {
 public:
  void offer(int index, const RoundQuote& quote) {
    const double rate = quote.tokens / quote.ms;
    if (index_ >= 0 && !(rate > rate_)) return;
    index_ = index;
    rate_ = rate;
  }
  int index() const { return index_; }   // the quote chosen; -1: none offered
  double rate() const { return rate_; }  // its tokens a millisecond; 0: none offered

 private:
  int index_ = -1;
  double rate_ = 0.0;
};

// The lookup width to launch where a proposal fills widths[0..max_lookup]: of the narrow ones (FLYX_MAX_ROWS - 1
// drafts at most: one launch's rows) the one expected to give the most tokens a millisecond, else max_lookup; where
// wide_ready (full narrow rounds in a row have earned wide ones a turn), a wide one expected to give more than that.
// Of equal rates the narrow one, then the lower index; where none is narrow, max_lookup.  quote_of(k): width k's
// quote, asked only of the widths compared (no wide one unless wide_ready).
template <typename QuoteOf>
int fastest_lookup(const std::vector<int>& widths, int max_lookup, bool wide_ready, QuoteOf&& quote_of) {
  FastestRound pick;
  for (int k = 0; k <= max_lookup; ++k)
    if (widths[size_t(k)] <= FLYX_MAX_ROWS - 1) pick.offer(k, quote_of(size_t(k)));
  if (!wide_ready || max_lookup < 0) return pick.index() >= 0 ? pick.index() : max_lookup;
  if (pick.index() < 0) pick.offer(max_lookup, quote_of(size_t(max_lookup)));  // none narrow: the widest filled
  for (int k = 0; k <= max_lookup; ++k)
    if (widths[size_t(k)] > FLYX_MAX_ROWS - 1) pick.offer(k, quote_of(size_t(k)));
  return pick.index();
}

// Whether a lookup round is expected to give more tokens a millisecond than the round the controller would launch in
// its place (its drafter's or plain decoding's): a tie keeps the controller's round.
inline bool lookup_pays(const RoundQuote& lookup, const RoundQuote& drafted) {
  FastestRound faster;
  faster.offer(0, drafted);
  faster.offer(1, lookup);
  return faster.index() == 1;
}

// Whether wider rounds gave at least the tokens a millisecond of the narrower rounds they replaced (each side's
// tokens and ms, one round's or summed), compared as products so a tie pays; none measured yet (wider.ms <= 0) pays.
inline bool wider_paid(const RoundQuote& wider, const RoundQuote& narrower) {
  return wider.ms <= 0 || wider.tokens * narrower.ms >= narrower.tokens * wider.ms;
}

// Whether the wide lookup rounds read (their tokens and ms, summed) gave fewer tokens a millisecond than full narrow
// rounds at narrow_ms would have (FLYX_MAX_ROWS tokens each: every draft and the next token); a tie keeps them.
inline bool wide_lookups_lose(const RoundQuote& wide, double narrow_ms) {
  FastestRound faster;
  faster.offer(0, wide);
  faster.offer(1, {.ms = narrow_ms, .tokens = double(FLYX_MAX_ROWS)});
  return faster.index() == 1;
}

// The tokens a reply whose first output is not shown is taken to give until it is, having given `given`: what is left
// of `until_shown`, the tokens the load's replies had given by then (ReplyEstimates::tokens_until_shown), but always
// more than it has given.  The longer a reply shows nothing (a tool call shown whole at its end, on a load of plain
// chats), the less the load's mean says of it.
inline double tokens_to_show(double until_shown, int given) {
  return std::max(until_shown - double(given), double(given) + 1.0);
}
// How far off a reply's first output is.
struct FirstOutputWait {
  double weight = 0.0;  // its ReplyObjective::first_output_weight (0 too where the output is shown)
  double tokens = 0.0;  // tokens_to_show (0: it is shown)
  int left = std::numeric_limits<int>::max();  // the tokens the reply has left: its end shows the output at the latest
  double turn_ms = 0.0;  // the host's turn after each round until then (InFlightTimes::turn_among; 0: none timed)
  // The chance `gives` more tokens show it.  `tokens` tells how far off it is, not where: it is as likely as not to
  // take more, and each further token is the likelier to be passed the farther off it is.
  double shown_by(int gives) const { return gives >= left ? 1.0 : double(gives) / (tokens + double(gives)); }
};
// A round that may run while the reply's first output waits, and the chance it shows it (above 0).
struct FirstOutputQuote {
  RoundQuote round;
  double shows = 1.0;
};
// Which of the rounds quoted runs before the reply's first output: the one that costs least by first_output_weight
// times the time it brings the output forward or back, and once the time it takes beyond its tokens' worth, each
// against the round `preferred`.
//   * The time to the output: the round, then `preferred` rounds until one shows it, each taken to be launched once
//     the one before is read, so after the host's turn, `turn_ms`.
//   * Its tokens' worth: what they take at the preferred round's own ms a token with its turn, the pace the reply goes
//     on at.  A round never counts as saving whole time against the preferred one: the choice by tokens a millisecond is the
//     caller's, made before.
// `preferred` at weight 0, and of equal costs; else of equal costs the first.
size_t first_output_round(const std::vector<FirstOutputQuote>& quotes, size_t preferred, double first_output_weight,
                          double turn_ms);

}  // namespace flyx::plan
