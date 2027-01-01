// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/layout_times.h"

#include <utility>

namespace flyx::plan {

double mix_tokens(const MixByKind& kinds) {
  double tokens = 0.0;
  for (const DecodedMix& m : kinds) tokens += m.tokens;
  return tokens;
}

DecodedMix whole_mix(const MixByKind& kinds) {
  DecodedMix mix;
  for (const DecodedMix& m : kinds) mix.add(m);
  return mix;
}

double round_count(const DecodedMix& mix) {
  double rounds = 0.0;
  for (const double n : mix.lookup_rounds) rounds += n;
  for (const double n : mix.rounds) rounds += n;
  for (const double n : mix.stopped) rounds += n;
  return rounds;
}

MoveWaiters move_waiters(const ReplyEstimates& e, const ReplyObjective& o, bool shown, int given, double ahead,
                         int beside) {
  const double others = e.queued + double(beside);
  if (shown) return {.others = others};
  return {.first_output_weight = o.first_output_weight,
          .unshown_tokens = std::min(std::max(ahead, 0.0), tokens_to_show(e.tokens_until_shown, given)),
          .others = others};
}

LayoutTimes::LayoutTimes(std::vector<Known> known, int entered)
    : layouts_(std::move(known)), here_(entered), home_(entered) {
  if (!layouts_.empty()) layouts_[size_t(here_)].trial.forget();
}

bool LayoutTimes::note(const RoundsTimed& timed) {
  if (timed.empty()) return false;
  const bool had_told = told();
  double rounds = 0.0;
  for (const auto& [key, t] : timed) rounds += round_count(t);
  const double decay = std::exp(-rounds / kTimesRounds);
  for (Known& l : layouts_)
    for (auto& [key, kept] : l.times) kept.keep(decay);
  for (const auto& [key, t] : timed) layouts_[size_t(here_)].times[key].add(t);
  visit_rounds_ += rounds;
  return !had_told && told();
}

void LayoutTimes::rated(bool stay) {
  ++layouts_[size_t(here_)].visits;
  if (stay) home_ = here_;
}

void LayoutTimes::enter(int to, bool trial) {
  // Each quote is an alternative use of the same exploration budget. Spending it retires them all.
  if (trial) {
    for (Known& layout : layouts_) layout.trial.forget();
  } else {
    layouts_[size_t(here_)].trial.forget();
    layouts_[size_t(to)].trial.forget();
  }
  here_ = to;
  if (!trial) home_ = to;
  visit_rounds_ = 0.0;
}

namespace {
bool trial_paid(const LayoutTimes::Known& l) { return l.trial.lost_ms() > 0.0 && l.trial.lost_ms() >= l.trial_ms; }
}  // namespace

void LayoutTimes::pay(int i, double timed_ms, double trial_ms) {
  Known& l = layouts_[size_t(i)];
  const double visit = 1.0 + l.visits;
  l.share = kUntriedLead / (visit * visit);
  l.trial.lose(l.share * timed_ms);
  l.trial_ms = trial_ms;
}

MoveTiming LayoutTimes::try_out(int i, double rate, const MoveWaiters& who) {
  Known& l = layouts_[size_t(i)];
  if (here_ != home_ || !told() || !trial_paid(l)) return MoveTiming::stay;
  LayoutRental trial = l.trial;
  const MoveTiming timing = trial.leave(0.0, rate, rate / (1.0 - l.share), l.trial_ms, 0.0, who);
  // Waiting for an output does not spend the budget.
  if (timing != MoveTiming::now) l.trial.keep_wait(trial);
  return timing;
}

int LayoutTimes::rounds_to_tell() const {
  return in_trial() ? int(std::ceil(kFirstTimesRounds - visit_rounds_)) + (visit_rounds_ > 0.0 ? 0 : kColdRounds) : 0;
}

bool LayoutTimes::holds_move(int to) const {
  if (in_trial()) return true;
  // Session changes run before try_out. Once this visit has been rated, let a paid trial start
  // before another solve can reset the visit. A return home still takes priority.
  if (told() && (to >= 0 || here_ != home_)) return false;
  for (size_t i = 0; i < layouts_.size(); ++i)
    if (int(i) != to && trial_paid(layouts_[i])) return true;
  return false;
}

void LayoutTimes::keep_wait(const LayoutTimes& weighed) {
  for (size_t i = 0; i < layouts_.size(); ++i) layouts_[i].trial.keep_wait(weighed.layouts_[i].trial);
}

}  // namespace flyx::plan
