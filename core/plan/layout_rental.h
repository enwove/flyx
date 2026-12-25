// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// When decoding leaves its decode layout for another, and what decides which one it should be.
//
// Two decode layouts can each be the better one by what decoding does, which changes while it runs: where the drafters'
// weights the device cannot hold beside the model's are (held on the device or read from host memory by the rounds
// that draft, WorkBatch::draft_share), by the text (chat accepts a few drafts a round, code continued or a document
// copied many); and the sessions the layout is priced for decoding together (RuntimeStateSnapshot::decode_sessions),
// by the requests that come (a lone user's rounds share nothing, several users' rounds of a layout that reads weights in
// place share one read of them).  A move copies weights and recaptures every round's graph.  So it is a rental
// decision: decoding stays in the current layout until what it lost against the other reaches what the move costs.
// Weighed after every token, that spends at most twice what the better of never moving and moving at once would have,
// however long the other layout leads.  The engine weighs only where it can move (a lone session's decode home,
// Engine::weigh_decode_layouts), and decodes the tokens until the next weighing in the layout it then keeps, so each
// weighing counts with what was lost what those tokens would lose: within that bound as far as their count holds.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace flyx::plan {

class LayoutRental {
 public:
  // `tokens` decoded in the current layout since the last call, at `current` tokens a millisecond against the other
  // layout's `other`, a move to which costs `move_ms`, and `ahead` tokens decoding expects before the next call:
  // whether to move now, where what was lost and what those would lose reach the move's cost (the loss then starts
  // over).  A call where the other layout does not lead, or either rate is unknown (not above 0), forgets the loss.
  bool leave(double tokens, double current, double other, double move_ms, double ahead = 0.0) {
    if (!(current > 0.0) || !(other > current)) {
      lost_ms_ = 0.0;
      return false;
    }
    const double per_token = 1.0 / current - 1.0 / other;
    lost_ms_ += tokens * per_token;
    if (lost_ms_ + std::max(0.0, ahead) * per_token < move_ms) return false;
    lost_ms_ = 0.0;
    return true;
  }
  // The current layout is the one to decode in: what was lost against the other is forgotten.
  void forget() { lost_ms_ = 0.0; }
  double lost_ms() const { return lost_ms_; }

 private:
  double lost_ms_ = 0.0;
};

// The sessions decoding together: the wall time while any decodes, each stretch weighed by the sessions then in their
// rounds (the scheduler's, before each step it gives them).  Their rounds share a launch where the layout batches them,
// and run one after another where it does not, so this is what a layout's rounds are priced for.
class DecodeConcurrency {
 public:
  // From `now_ms` on, `decoding` sessions are in their rounds (0: none).
  void note(double now_ms, int decoding) {
    if (decoding_ > 0 && now_ms > at_ms_) {
      ms_ += now_ms - at_ms_;
      session_ms_ += (now_ms - at_ms_) * double(decoding_);
    }
    at_ms_ = now_ms;
    decoding_ = decoding;
  }
  // The sessions that decoded together since the last call, the nearest whole number to their time-weighted mean, and
  // the count starts over; 0 where none decoded.
  int take() {
    const int sessions = ms_ > 0.0 ? std::max(1, int(std::lround(session_ms_ / ms_))) : 0;
    ms_ = session_ms_ = 0.0;
    return sessions;
  }

 private:
  double at_ms_ = 0.0;
  int decoding_ = 0;
  double ms_ = 0.0, session_ms_ = 0.0;
};

// The tokens decoded since the layouts were last weighed, and the rounds that made them: the lookup rounds by lookup
// width, the others by round plan (plain decoding's, a drafter's), with the tokens each kind gave.  A layout's rate is
// for what decoding does: a summary copied from its document is mostly lookup rounds of many tokens and drafted rounds
// that keep nearly all their drafts, which a layout that keeps more of the target on the device runs faster than one
// that holds the drafter's weights; a chat's drafted rounds keep a few drafts each, which the held drafter's layout
// runs faster.
// `ms`: the wall time the rounds took, where a generation decoded them alone in one layout (0: not timed).
struct DecodedMix {
  double tokens = 0.0, lookup_tokens = 0.0, round_tokens = 0.0, ms = 0.0;
  std::vector<double> lookup_rounds, rounds;

  void add(const DecodedMix& o) {
    tokens += o.tokens;
    lookup_tokens += o.lookup_tokens;
    round_tokens += o.round_tokens;
    ms += o.ms;
    const auto add_counts = [](std::vector<double>& to, const std::vector<double>& from) {
      if (to.size() < from.size()) to.resize(from.size(), 0.0);
      for (size_t k = 0; k < from.size(); ++k) to[k] += from[k];
    };
    add_counts(lookup_rounds, o.lookup_rounds);
    add_counts(rounds, o.rounds);
  }
};

// What `mix`'s lookup rounds (by lookup width, `lookup_ms`) and its other rounds (by round plan, `round_ms`) cost at a
// layout's prices of them: prices of `sessions` sessions' rounds together (a round of each) price each session's at
// their share.
inline double lookup_rounds_ms(const DecodedMix& mix, const std::vector<double>& lookup_ms, int sessions) {
  double ms = 0.0;
  for (size_t k = 0; k < std::min(mix.lookup_rounds.size(), lookup_ms.size()); ++k)
    ms += mix.lookup_rounds[k] * lookup_ms[k];
  return ms / double(std::max(sessions, 1));
}
inline double plan_rounds_ms(const DecodedMix& mix, const std::vector<double>& round_ms, int sessions) {
  double ms = 0.0;
  for (size_t i = 0; i < std::min(mix.rounds.size(), round_ms.size()); ++i) ms += mix.rounds[i] * round_ms[i];
  return ms / double(std::max(sessions, 1));
}
inline double rounds_ms(const DecodedMix& mix, const std::vector<double>& round_ms,
                        const std::vector<double>& lookup_ms, int sessions) {
  return lookup_rounds_ms(mix, lookup_ms, sessions) + plan_rounds_ms(mix, round_ms, sessions);
}

// The tokens a millisecond a layout decodes `mix` at.  Its lookup rounds and its other rounds each at the layout's
// prices of them, or their tokens at `chain` tokens a millisecond (the layout's best round of a drafter's chain or
// plain decoding) where that is less: the layout's chooser takes its own best round, so the rounds the other layout's
// chooser took (plain decoding, where a drafted round reads the drafter's weights from host memory) cost this one no
// more than its best round would.  The tokens no round gave (a reply's first, its prompt's) at `chain`.  No tokens:
// `chain` alone.
inline double mixed_rate(const DecodedMix& mix, double chain, const std::vector<double>& round_ms,
                         const std::vector<double>& lookup_ms, int sessions) {
  if (!(chain > 0.0)) return 0.0;
  if (mix.tokens <= 0.0) return chain;
  const double ms = std::min(lookup_rounds_ms(mix, lookup_ms, sessions), mix.lookup_tokens / chain) +
                    std::min(plan_rounds_ms(mix, round_ms, sessions), mix.round_tokens / chain) +
                    std::max(0.0, mix.tokens - mix.lookup_tokens - mix.round_tokens) / chain;
  return ms > 0.0 ? mix.tokens / ms : chain;
}

// What the replies decoded in a layout took against what its prices say their rounds cost: the factor its prices are
// off by, 1 until a reply decoded there alone.  Prices are the planner's model of a round; they miss what it does not
// see, and what they miss differs by layout: the rounds the chooser's clock leaves untimed (a reply's first ones, those
// beside the scheduler's work), the host's other work beside rounds that run their MLPs on its CPU, the context a
// reply decodes at.  Each layout is weighed at its prices by its factor: one whose replies took longer than its prices
// say is rated at what they took.
class LayoutTimes {
 public:
  // Rounds that took `took_ms` and cost `priced_ms` at the layout's prices (either not above 0: not timed).
  void note(double took_ms, double priced_ms) {
    if (!(took_ms > 0.0) || !(priced_ms > 0.0)) return;
    took_ms_ += took_ms;
    priced_ms_ += priced_ms;
  }
  double factor() const { return priced_ms_ > 0.0 ? took_ms_ / priced_ms_ : 1.0; }
  // A rate at the layout's prices, at what its rounds took.
  double rate(double priced_rate) const { return priced_rate / factor(); }

 private:
  double took_ms_ = 0.0, priced_ms_ = 0.0;
};

}  // namespace flyx::plan
