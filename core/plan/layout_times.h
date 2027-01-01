// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <vector>

#include "core/plan/reply_objective.h"
#include "core/plan/round_choice.h"

namespace flyx::plan {

// When decoding leaves its decode layout for another, and what decides which one it should be (LayoutRental,
// move_timing, DecodeConcurrency, DecodedMix, LayoutTimes).
//
// Two decode layouts can each be the better one by what decoding does, which changes while it runs: where the drafters'
// weights the device cannot hold beside the model's are (held on the device or read from host memory by the rounds that
// draft, WorkBatch::draft_share), by the text (chat accepts a few drafts a round, code continued or a document copied
// many); which layers' MLPs the CPU runs, by the rows of the rounds (cheap for plain decoding's one row, dear for a
// lookup's many); and the sessions the layout is priced for decoding together (RuntimeStateSnapshot::decode_sessions),
// by the requests that come (a lone user's rounds share nothing, several users' rounds of a layout that reads weights
// in place share one read of them).  A move copies weights and recaptures every round's graph.  So it is a rental
// decision: decoding stays in the current layout until what it lost against the other reaches what the move costs.
// Among several others each has a rental of its own: what was lost against one pays for no move to another.
//
// Weighed after every token, that spends at most twice what the better of never moving and moving at once would have,
// however long the other layout leads.  The planner weighs only where decoding can move (a decode home,
// UnifiedPlanner::weigh_decode_layouts), and the tokens until the next weighing are decoded in the layout it then
// keeps, so each weighing counts with what was lost what those tokens would lose: within that bound as far as their
// count holds.
//
// That bound is of whole time, where no first output waits for the move.  Before a reply's first output that weighs
// something is shown, a move waits for it where that costs less by the objective (move_timing); decoding then goes on
// losing until the move pays at that output's weight too and the wait has lost what it saves.

// Who a layout move made now holds up, beyond the reply it is made in.  {}: nobody.
struct MoveWaiters {
  double first_output_weight = 0.0;  // the reply's, where its first output is not shown yet
  double unshown_tokens = 0.0;       // the tokens it decodes until then
  double others = 0.0;               // what a millisecond of the others' time costs: the queue's and that of the
                                     // generations beside it, which wait for the move and gain by it as the reply does
};
// Of a reply with objective `o` that has given `given` tokens and decodes `ahead` more, `beside` other generations
// running; `shown`: its first output is.
MoveWaiters move_waiters(const ReplyEstimates& e, const ReplyObjective& o, bool shown, int given, double ahead,
                         int beside);

// When a layout move is made: not at this weighing, now, or once the reply's first output is shown.
enum class MoveTiming : uint8_t { stay, now, once_shown };
// The better of the three by the objective, for a move of `move_ms` out of a layout that loses `per_token` ms a token
// against the other, has lost `lost_ms` and would lose the `ahead` tokens' more.  The move holds up the reply and the
// others whenever it is made, and the reply's first output (at its weight) where it is made before that; once that
// output is shown, the tokens until then have been decoded where the reply is.  Where no first output waits, it moves
// now once the loss reaches the move's cost, whoever else waits.  A wait is a rental too: `waited_ms` of the loss came
// since the move first waited, and once that reaches what waiting saves, a move that pays now waits no more.  Replies
// that end before the move they waited for is made (a tool call shown whole ends with its first output) would else keep
// it waiting without end.
inline MoveTiming move_timing(double lost_ms, double per_token, double ahead, double move_ms, const MoveWaiters& who,
                              double waited_ms = 0.0) {
  const double tokens = std::max(0.0, ahead), everyone = 1.0 + who.others;
  double now = everyone * (lost_ms + tokens * per_token - move_ms);
  if (!(who.first_output_weight > 0.0)) return now < 0.0 ? MoveTiming::stay : MoveTiming::now;
  now += who.first_output_weight * (who.unshown_tokens * per_token - move_ms);
  const double shown = everyone * (lost_ms + (tokens - who.unshown_tokens) * per_token - move_ms);
  if (!(now < 0.0) && !(now + everyone * waited_ms < shown)) return MoveTiming::now;
  return shown < 0.0 ? MoveTiming::stay : MoveTiming::once_shown;
}

class LayoutRental {
 public:
  // `tokens` decoded in the current layout since the last call, at `current` tokens a millisecond against the other
  // layout's `other`, a move to which costs `move_ms`, `ahead` tokens decoding expects before the next call, and who a
  // move holds up: when to move (move_timing).  The loss starts over where that is now; where the move waits for the
  // reply's first output, the caller weighs again then, and what is lost from here on is what the wait costs.  A call
  // where the other layout does not lead, or either rate is unknown (not above 0), forgets the loss.
  MoveTiming leave(double tokens, double current, double other, double move_ms, double ahead = 0.0,
                   const MoveWaiters& who = {}, std::optional<double> ahead_per_token = {}) {
    if (!(current > 0.0) || !(other > current)) {
      forget();
      return MoveTiming::stay;
    }
    const double per_token = 1.0 / current - 1.0 / other;
    lost_ms_ += tokens * per_token;
    const double waited_ms = waits_from_ms_ ? lost_ms_ - *waits_from_ms_ : 0.0;
    const MoveTiming timing = move_timing(lost_ms_, ahead_per_token.value_or(per_token), ahead, move_ms, who, waited_ms);
    if (timing == MoveTiming::now) forget();
    else if (timing == MoveTiming::once_shown && !waits_from_ms_) waits_from_ms_ = lost_ms_;
    return timing;
  }
  // `ms` more are lost against the other layout, or taken as paid towards the move there.
  void lose(double ms) { lost_ms_ += ms; }
  // The current layout is the one to decode in: what was lost against the other is forgotten.
  void forget() {
    lost_ms_ = 0.0;
    waits_from_ms_.reset();
  }
  // `weighed`, a copy of this one, was weighed and its loss is not entered (what was decoded is weighed again): of it,
  // only since when a move waits is kept.
  void keep_wait(const LayoutRental& weighed) { waits_from_ms_ = weighed.waits_from_ms_; }
  double lost_ms() const { return lost_ms_; }

 private:
  double lost_ms_ = 0.0;
  std::optional<double> waits_from_ms_;  // the loss as the move first waited (none: no move waits)
};

// The tokens decoded since the layouts were last weighed, and the rounds that made them: the lookup rounds by lookup
// width, the others by round plan (plain decoding's, a drafter's), with the tokens each kind gave.  A layout's rate is
// for what decoding does: a summary copied from its document is mostly lookup rounds of many tokens and drafted rounds
// that keep nearly all their drafts, which a layout that keeps more of the target on the device runs faster than one
// that holds the drafter's weights; a chat's drafted rounds keep a few drafts each, which the held drafter's layout
// runs faster.
// `ms`: the rounds' own time (UnifiedPlanner::round_read).
// `stopped`, by round plan: the rounds that drafted that plan's block and verified none of it (FLYX_STOP_BLOCK's
// checkpoint of 0 drafts).  `rounds` leaves them out; round_tokens has their tokens.
struct DecodedMix {
  double tokens = 0.0, lookup_tokens = 0.0, round_tokens = 0.0, ms = 0.0;
  std::vector<double> lookup_rounds, rounds, stopped;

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
    add_counts(stopped, o.stopped);
  }
  // It counts `share` of what it did.
  void keep(double share) {
    for (double* const x : {&tokens, &lookup_tokens, &round_tokens, &ms}) *x *= share;
    for (std::vector<double>* const counts : {&lookup_rounds, &rounds, &stopped})
      for (double& n : *counts) n *= share;
  }
};

// Wall time while any session decodes, and the same time once for each session then decoding.
struct SessionsTime {
  double ms = 0.0, session_ms = 0.0;
  void add(const SessionsTime& o) { ms += o.ms, session_ms += o.session_ms; }
  void keep(double share) { ms *= share, session_ms *= share; }
  // The sessions that decoded together: the nearest whole number to their time-weighted mean; 0 where none decoded.
  int sessions() const { return ms > 0.0 ? std::max(1, int(std::lround(session_ms / ms))) : 0; }
};

// What a round's time goes by, beside its layout: a text decides how many tokens a round gives and which rounds are
// chosen, not what a round of a kind costs.  The rounds of a reply's first kFirstTokens tokens are a kind of their own:
// they read back what the prompt's passes displaced (experts), as many tokens in every layout, however many a round of
// it gives.
enum class RoundKind : uint8_t { first, later };
inline constexpr size_t kRoundKinds = 2;
using MixByKind = std::array<DecodedMix, kRoundKinds>;
DecodedMix whole_mix(const MixByKind& kinds);
double mix_tokens(const MixByKind& kinds);
struct TimedKind {
  int sessions = 1;  // decoding together
  RoundKind kind = RoundKind::later;
  auto operator<=>(const TimedKind&) const = default;
};
using RoundsTimed = std::map<TimedKind, DecodedMix>;

// The sessions decoding together: the wall time while any decodes, each stretch weighed by the sessions then in their
// rounds (the scheduler's, after each step it gives them).  Their rounds share a launch where the layout batches them,
// and run one after another where it does not, so this is what a layout's rounds are priced for.
class DecodeConcurrency {
 public:
  // From `now_ms` on, `decoding` sessions are in their rounds (0: none).
  void note(double now_ms, int decoding) {
    if (decoding_ > 0 && now_ms > at_ms_)
      time_.add({.ms = now_ms - at_ms_, .session_ms = (now_ms - at_ms_) * double(decoding_)});
    at_ms_ = now_ms;
    decoding_ = decoding;
  }
  int decoding() const { return std::max(decoding_, 1); }
  // Since the last take.
  const SessionsTime& time() const { return time_; }
  void take() { time_ = {}; }
  // What a take counted counts again: `taken` is this count as it was before that take.
  void give_back(const DecodeConcurrency& taken) { time_.add(taken.time_); }

 private:
  double at_ms_ = 0.0;
  int decoding_ = 0;
  SessionsTime time_;
};

// The rounds `mix` took.
double round_count(const DecodedMix& mix);

// A decode layout's round prices (price_layout_rounds).  One for each of LayoutRounds::plans, in order: `ms` a round of
// the plan, `stop_ms` one that drafted its block and verified none of it (DecodedMix::stopped).  `lookup_ms`: one for
// each lookup width.
struct LayoutRoundPrices {
  std::vector<double> ms, lookup_ms, stop_ms;
};

// What `mix`'s lookup rounds and its other rounds, those that verified no draft among them, cost at a layout's prices
// of them: prices of `sessions` sessions' rounds together (a round of each) price each session's at their share.
inline double lookup_rounds_ms(const DecodedMix& mix, const LayoutRoundPrices& prices, int sessions) {
  double ms = 0.0;
  for (size_t k = 0; k < std::min(mix.lookup_rounds.size(), prices.lookup_ms.size()); ++k)
    ms += mix.lookup_rounds[k] * prices.lookup_ms[k];
  return ms / double(std::max(sessions, 1));
}
inline double plan_rounds_ms(const DecodedMix& mix, const LayoutRoundPrices& prices, int sessions) {
  double ms = 0.0;
  for (size_t i = 0; i < std::min(mix.rounds.size(), prices.ms.size()); ++i) ms += mix.rounds[i] * prices.ms[i];
  for (size_t i = 0; i < std::min(mix.stopped.size(), prices.stop_ms.size()); ++i)
    ms += mix.stopped[i] * prices.stop_ms[i];
  return ms / double(std::max(sessions, 1));
}

// The milliseconds a layout takes for `mix`'s rounds: what a layout is rated by, and what the rounds' time is held
// against (LayoutTimes), so that it is rated at what its rounds took.  Its lookup rounds and its other rounds each at
// the layout's prices of them, or their tokens at `chain` tokens a millisecond (the layout's best round of a drafter's
// chain or plain decoding) where that is less: the layout's chooser takes its own best round, so the rounds the other
// layout's chooser took (plain decoding, where a drafted round reads the drafter's weights from host memory) cost this
// one no more than its best round would.  0 where the rounds gave no tokens, or `chain` is not above 0.
inline double rounds_ms(const DecodedMix& mix, double chain, const LayoutRoundPrices& prices, int sessions) {
  if (!(chain > 0.0)) return 0.0;
  return std::min(lookup_rounds_ms(mix, prices, sessions), mix.lookup_tokens / chain) +
         std::min(plan_rounds_ms(mix, prices, sessions), mix.round_tokens / chain);
}
// The tokens a millisecond it decodes `mix` at.  No tokens: `chain` alone.
inline double mixed_rate(const DecodedMix& mix, double chain, const LayoutRoundPrices& prices, int sessions) {
  if (!(chain > 0.0)) return 0.0;
  const double ms = rounds_ms(mix, chain, prices, sessions);
  return ms > 0.0 ? mix.tokens / ms : chain;
}

// The rounds that say what decoding does, and what it costs in each layout: about the last this many, a round counting
// e times less for each this many since, in whichever layout.  Hundreds of replies, so that texts in turn are rated for
// what they are together, and no turn of the text is taken for the layout's.  A prior.
inline constexpr double kTimesRounds = 16384.0;
// The same for the sessions that decode together: a few replies.
inline constexpr double kSessionsRounds = 256.0;
// The tokens of a reply whose rounds are RoundKind::first.  A prior.
inline constexpr int kFirstTokens = 16;
// The rounds after decoding entered a layout whose times are left out: each kind of round has its graphs captured there
// at its first ones.  A prior.
inline constexpr int kColdRounds = 32;
// The timed rounds after those from which on a visit to a layout has told what it can, and from which on the times of
// one kind of round outweigh those of all kinds in what it costs: about a reply's.  A prior.
inline constexpr double kFirstTimesRounds = 32.0;
// What decoding is taken to lose, as a share of its time, by not knowing what rounds cost in another layout
// (LayoutTimes::pay), and the lead below which times do not tell two layouts apart: a move for its rate pays for more.
// A prior: only the trial it pays for can measure it.
inline constexpr double kUntriedLead = 0.03;
// The replies whose tokens a trial is priced at the least for: the rounds it decodes there can give many times the
// tokens the rounds decoded so far give (a drafted round's or a lookup's, beside plain decoding's one).  A prior.
inline constexpr double kTrialReplies = 2.0;

// What the rounds of each kind took in a load's prepared layouts, which their prices (rounds_ms) are corrected by.
// Prices are the planner's model of a round; what they miss is partly the machine's, the kind's of round and the
// count's of sessions, for every layout alike, and partly the layout's own.  Each layout is compared with one common
// reference by the rounds both have timed (TimedKind). A move alone therefore never changes the ranking. Where none
// are shared, only the prices tell them apart. A round tells less the more were timed since, in any layout: what
// a trial times then outweighs what an earlier one did under other text.
//
// Prices can rank two layouts wrongly, so none is ruled out for good: what is not known of a layout counts as a small
// loss against it (kUntriedLead), and once that has paid for a trial (the move there, kColdRounds and kFirstTimesRounds
// rounds, the move back) decoding enters it, whatever it is rated at and before any other move.  Each visit that timed
// as many leaves less to know. The n-th trial earns credit at 1/n² of the initial rate and competes for the
// same credit as every other candidate.
class LayoutTimes {
 public:
  // What is known of a layout, which layouts prepared anew for the same class take over.
  struct Known {
    RoundsTimed times;      // its rounds among about the last kTimesRounds timed, and what they took
    int visits = 0;         // that timed kFirstTimesRounds rounds
    LayoutRental trial;     // what of its next trial has been paid
    double trial_ms = 0.0;  // what that costs
    double share = 0.0;     // of the time decoded, what pays for it
  };
  LayoutTimes() = default;
  // Prepared layouts of which `known` is known, decoding in `entered`.
  LayoutTimes(std::vector<Known> known, int entered);
  // `timed` rounds were timed in the entered layout since the last call.  True where this visit has told what it can
  // from now on: the caller then says how the layout is rated (rated).
  bool note(const RoundsTimed& timed);
  // A visit has told. Keep this layout as home unless the way back is faster by the move margin.
  void rated(bool stay);
  // A trial spends the shared budget. A move earned by the rate retires just the two layouts' quotes.
  void enter(int to, bool trial);
  // `timed_ms` more were decoded and timed in the entered layout: its share is paid for a trial of layout `i`, which
  // costs `trial_ms`.
  void pay(int i, double timed_ms, double trial_ms);
  // A trial must leave a way back to the home layout. A trial that cannot be made holds no other move.
  int home() const { return home_; }
  void forget_trial(int i) { layouts_[size_t(i)].trial.forget(); }
  // Whether to try layout `i` while decoding gives `rate` tokens a millisecond, by who that holds up (move_timing).
  // Only once this visit has told what it can.
  MoveTiming try_out(int i, double rate, const MoveWaiters& who);
  // What of layout `i`'s trial has been paid, and what it costs.
  double paid_ms(int i) const { return layouts_[size_t(i)].trial.lost_ms(); }
  double trial_ms(int i) const { return layouts_[size_t(i)].trial_ms; }
  bool in_trial() const { return here_ != home_ && !told(); }
  // In a trial, the rounds until this visit has told what it can.  0: in none.
  int rounds_to_tell() const;
  // No move to layout `to` (-1: to layouts prepared anew) is made now: a trial is under way, or one of another layout
  // is paid and waits for this visit to tell or for its turn before a new solve. Otherwise repeated changes
  // in the number of sessions could keep a trial from starting.
  bool holds_move(int to) const;
  // `weighed`, a copy of this one, was weighed and nothing of it is entered (LayoutRental::keep_wait).
  void keep_wait(const LayoutTimes& weighed);
  const Known& known(int i) const { return layouts_[size_t(i)]; }
  const std::vector<Known>& known() const { return layouts_; }

 private:
  bool told() const { return visit_rounds_ >= kFirstTimesRounds; }
  std::vector<Known> layouts_;
  int here_ = 0;
  // The layout decoding is in but to try another: the one it last moved to for its rate, or whose trial rated it the
  // fastest.  Going back there is no trial.
  int home_ = 0;
  double visit_rounds_ = 0.0;  // timed since it was entered
};

}  // namespace flyx::plan
