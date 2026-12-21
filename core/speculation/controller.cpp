// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/speculation/controller.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <tuple>

namespace flyx {

namespace {
// P(draft i accepted) before any round: optimistic, so a new session drafts first; never below 0 (positions past 40,
// a tree round's).
double prior(int i) { return std::max(0.0, 0.8 - 0.02 * i); }
}  // namespace

void SpecController::reset(const std::vector<int>* widths, const std::vector<int>* drafters,
                           const std::vector<double>* cost_ms, const std::vector<int>* trunks,
                           const std::vector<double>* cost_per_token, int cost_at, SharedTokens* shared,
                           const RoundCostModel* costs) {
  widths_ = widths;
  costs_ = costs;
  drafters_ = drafters;
  cost_ = cost_ms;
  per_token_ = cost_per_token;
  cost_at_ = cost_at;
  trunks_ = trunks;
  const size_t rounds = widths->size();
  bonus_sum_.assign(rounds, 0.0);
  bonus_n_.assign(rounds, 0.0);
  bonus_at_sum_.assign(rounds, {});
  bonus_at_n_.assign(rounds, {});
  reach_sum_.assign(rounds, {});
  reach_n_.assign(rounds, {});
  since_.assign(rounds, kWiderProbe);
  if (!shared) {
    own_ = std::make_unique<SharedTokens>();
    own_->resize(rounds);
  }
  shared_ = shared ? shared : own_.get();
  const int n = drafters->empty() ? 0 : *std::max_element(drafters->begin(), drafters->end()) + 1;
  accept_.assign(size_t(n), {});
  for (size_t d = 0; d < accept_.size(); ++d)
    for (int i = 0; i < kPositions; ++i)
      accept_[d][size_t(i)] = std::max(prior(i), shared_->acceptance(d, i, prior(i), kGuessRounds));
  hits_.assign(size_t(n), {});
  rounds_.assign(size_t(n), {});
  idle_.assign(size_t(n), 0);
  untried_.clear();
  for (int d = 0; d < n; ++d) untried_.push_back(d);
  retry_ms_ = 0;
  plain_seen_ = 0;
}

double SpecController::cost(size_t i, int context) const {
  return std::max(kLeastMs, costs_ ? costs_->cost(i, context) : load_cost(i, context));
}

double SpecController::load_cost(size_t i, int context) const {
  const double more = per_token_ ? (*per_token_)[i] * std::max(0, context - cost_at_) : 0.0;
  return (*cost_)[i] + more;
}

double SpecController::accept_at(int drafter, int i, bool drafter_estimate) const {
  const size_t d = size_t(drafter), k = size_t(i);
  if (!drafter_estimate) return accept_[d][k];
  const double n = kPrior + rounds_[d][k], m = (kPrior * prior(i) + hits_[d][k]) / n;
  return std::min(1.0, m + kUcb * std::sqrt(m * (1 - m) / n));
}

double SpecController::expected_tokens(int drafter, int width, bool drafter_estimate, int hopeful_from) const {
  double e = 1, p = 1;
  for (int i = 0; drafter >= 0 && i < width && i < kPositions; ++i) {
    const double a = accept_at(drafter, i, drafter_estimate);
    p *= i < hopeful_from ? a : std::max(a, accept_at(drafter, i, !drafter_estimate));
    e += p;
  }
  return e;
}

double SpecController::round_tokens(size_t i, bool drafter_estimate) const {
  const int d = (*drafters_)[i];
  if (!tree(i)) return expected_tokens(d, (*widths_)[i], drafter_estimate);
  // A drafter's tree holds each of its narrower trees: best first, the drafts a tree of fewer takes are its first.  So
  // it accepts as many drafts as they do, whatever its own rounds have shown (a tree read seldom, its estimate a few
  // rounds old or its prior, against one read every round).
  double e = tree_tokens(i, drafter_estimate);
  for (size_t j = 0; j < widths_->size(); ++j)
    if (j != i && tree(j) && (*drafters_)[j] == d && (*widths_)[j] < (*widths_)[i])
      e = std::max(e, tree_tokens(j, drafter_estimate));
  return e;
}

double SpecController::tree_tokens(size_t i, bool drafter_estimate) const {
  const int d = (*drafters_)[i];
  // What the tree's branches add and how far its trunk reaches are the engine's sessions' account of it (SharedTokens:
  // kBonusPrior and a whole trunk before any), counting as kGuessRounds of the session's own rounds of it: they are
  // the drafter's and its calibration's, alike from one reply to the next, which a reply's few rounds of a tree read
  // seldom would only make noisy (one round that drafted well and a tree of 9 chosen over a tree of 15 for the rest of
  // the reply); what the text allows now is the chain's moving average.
  const double bonus =
      (kGuessRounds * shared_->mean(i, kBonusPrior, kGuessRounds) + bonus_sum_[i]) / (kGuessRounds + bonus_n_[i]);
  // over where the trunk stops: k of its drafts accepted (P: the trunk reaching draft k and the chain accepting it),
  // the branches' tokens after that k
  const int trunk = std::min((*trunks_)[i], kPositions);
  std::array<double, kPositions + 1> reach0{}, bonus0{};
  shared_->tree_means(i, trunk + 1, bonus, kGuessRounds, reach0.data(), bonus0.data());
  double e = 0, p = 1;  // p: the trunk's first k accepted
  for (int k = 0; k <= trunk; ++k) {
    const size_t at = size_t(k);
    const double reach = (kGuessRounds * reach0[at] + reach_sum_[i][at]) / (kGuessRounds + reach_n_[i][at]);
    const double next = k < trunk && d >= 0 ? reach * accept_at(d, k, drafter_estimate) : 0.0;
    const double b = (kGuessRounds * bonus0[at] + bonus_at_sum_[i][at]) / (kGuessRounds + bonus_at_n_[i][at]);
    e += p * (1 - next) * (1 + k + b);
    p *= next;
  }
  return e;
}

int SpecController::best_round(int drafter, bool with_plain, bool drafter_estimate, int context, int max_width,
                               bool allow_trees) const {
  int best = -1;
  double best_rate = 0;
  for (size_t i = 0; i < widths_->size(); ++i) {
    if ((*widths_)[i] > max_width || (!allow_trees && tree(i))) continue;
    const int d = (*drafters_)[i];
    if (drafter != kAnyDrafter && d != drafter && !(with_plain && d < 0)) continue;
    const double rate = round_tokens(i, drafter_estimate) / cost(i, context);
    if (best < 0 || rate > best_rate) {
      best = static_cast<int>(i);
      best_rate = rate;
    }
  }
  return best;
}

int SpecController::retry_round(size_t plain, int context, int max_width, bool allow_trees) const {
  if (idle_.empty()) return -1;
  const double plain_ms = cost(plain, context);
  int probe = -1;
  double probe_ms = 0;
  std::tuple<bool, int, double, int> rank{};
  for (size_t i = 0; i < widths_->size(); ++i) {
    const int d = (*drafters_)[i], w = (*widths_)[i];
    if (d < 0 || w <= 0 || w > max_width || (!allow_trees && tree(i))) continue;
    const double ms = cost(i, context);
    const bool pays_if_full = ms < (w + 1) * plain_ms;
    // Prefer plans that can make back the premium if accepted whole. Within
    // the longest-idle eligible drafter, use its cheapest plan. If none can
    // pay yet, timing a probe can still reveal a change in costs.
    const auto candidate = std::tuple{pays_if_full, idle_[size_t(d)], -ms, w};
    if (probe >= 0 && candidate <= rank) continue;
    probe = static_cast<int>(i);
    probe_ms = ms;
    rank = candidate;
  }
  return probe >= 0 && retry_ms_ >= probe_ms - plain_ms ? probe : -1;
}

int SpecController::wider_probe(size_t best, int max_width) const {
  const int d = (*drafters_)[best], w = (*widths_)[best];
  if (!costs_ || d < 0 || w <= 0 || tree(best)) return -1;
  int wider = -1;
  for (size_t i = 0; i < widths_->size(); ++i)
    if ((*drafters_)[i] == d && !tree(i) && (*widths_)[i] > w && (*widths_)[i] <= max_width &&
        (wider < 0 || (*widths_)[i] < (*widths_)[size_t(wider)]))
      wider = static_cast<int>(i);
  if (wider < 0 || costs_->learned(size_t(wider)) || since_[size_t(wider)] < kWiderProbe) return -1;
  const int deepest = std::min(w, kPositions) - 1;
  if (rounds_[size_t(d)][size_t(deepest)] < kWiderSeen || accept_[size_t(d)][size_t(deepest)] < kWiderAccept)
    return -1;
  return wider;
}

int SpecController::preview(int context, int max_width, bool allow_trees, bool* forced, bool* untried) const {
  if (forced) *forced = false;
  if (untried) *untried = false;
  int best = -1;
  bool retrying = false;
  if (!untried_.empty()) {  // every drafter drafts once first: its best round
    best = best_round(untried_.front(), false, false, context, max_width, allow_trees);
    if (best >= 0 && untried) *untried = true;
  }
  if (best < 0) {
    // Plain decoding or a drafted round, by the moving averages (with one drafter, the whole choice).
    best = best_round(kAnyDrafter, true, false, context, max_width, allow_trees);
    if (best < 0) best = best_round(kAnyDrafter, true, false, context);  // a pinned width past max_width
    if (best >= 0 && (*drafters_)[size_t(best)] >= 0) {
      // Drafted: by the drafter whose best round the drafter estimate rates highest, at its best width.
      int pick = -1;
      double pick_rate = 0;
      for (int d = 0; d < static_cast<int>(idle_.size()); ++d) {
        const int i = best_round(d, false, true, context, max_width, allow_trees);
        if (i < 0) continue;
        const double rate = round_tokens(size_t(i), true) / cost(size_t(i), context);
        if (pick < 0 || rate > pick_rate) {
          pick = d;
          pick_rate = rate;
        }
      }
      if (pick >= 0) best = best_round(pick, false, false, context, max_width, allow_trees);
    } else if (best >= 0) {
      const int probe = retry_round(size_t(best), context, max_width, allow_trees);
      if (probe >= 0) {
        best = probe;
        retrying = true;
        if (forced) *forced = true;
      }
    }
  }
  // A tree of the chosen round's drafter other than it drafts this round once its probe is due (the one idle longest),
  // whether the round chosen is a chain or another of its trees: a tree no round of which is read keeps the estimate
  // it had, which its rounds alone correct.  Due once kTreeProbe of its drafter's rounds went by without it over the
  // engine's sessions (a reply of a few dozen rounds never counts that many of its own), as many times more as it
  // costs more than the round chosen: a tree's probes take under 1/kTreeProbe of the time however much dearer it grows
  // (a tree of 62 ms at 12K tokens against a chain of 40).  None sooner: a tree's price at a long context is the load's
  // until its rounds are read, often far below what they take, so a probe priced by it would cost a short reply most
  // of its rounds.
  const int drafter = best >= 0 ? (*drafters_)[size_t(best)] : -1;
  if (!retrying && allow_trees && drafter >= 0) {
    const double best_ms = cost(size_t(best), context);
    int probe = -1, probe_idle = 0;
    for (size_t i = 0; i < widths_->size(); ++i) {
      if (!tree(i) || int(i) == best || (*drafters_)[i] != drafter || (*widths_)[i] > max_width) continue;
      const int idle = shared_->tree_idle(i);
      if (idle >= kTreeProbe * std::max(1.0, cost(i, context) / best_ms) && (probe < 0 || idle > probe_idle))
        probe = static_cast<int>(i), probe_idle = idle;
    }
    if (probe >= 0) {
      best = probe;
      retrying = true;  // the tree's turn: no wider chain this round
      if (forced) *forced = true;
    }
  }
  // A wider chain whose cost no round has taught yet, where the chosen chain's acceptance makes it worth reading.
  if (!retrying && best >= 0) {
    if (const int wider = wider_probe(size_t(best), max_width); wider >= 0) {
      best = wider;
      if (forced) *forced = true;
    }
  }
  return best < 0 ? 0 : best;
}

int SpecController::choose(int context) {
  const int best = preview(context);
  commit(size_t(best), context);
  return best;
}

void SpecController::commit(size_t round, int context) {
  const int drafter = (*drafters_)[round];
  // Each plain round pays in kRetryShare of its measured cost; a drafted round
  // ends the fallback and consumes the credit.  Retries during the fallback are
  // thus capped at 5% of the plain decode time, while drafting before the first
  // fallback to plain sits outside this budget.  Dropping any surplus cannot
  // increase retry spending.
  if (!idle_.empty()) retry_ms_ = drafter < 0 ? retry_ms_ + kRetryShare * cost(round, context) : 0.0;
  if (drafter >= 0) {
    auto it = std::find(untried_.begin(), untried_.end(), drafter);
    if (it != untried_.end()) untried_.erase(it);
  }
  for (size_t i = 0; i < widths_->size(); ++i) {
    if (tree(i) && (*drafters_)[i] == drafter) shared_->tree_launched(i, i == round);
    since_[i] = i == round ? 0 : std::min(since_[i] + 1, kWiderProbe);
  }
  for (int d = 0; d < static_cast<int>(idle_.size()); ++d) {
    if (d == drafter) {
      idle_[size_t(d)] = 0;
      continue;
    }
    ++idle_[size_t(d)];
    for (int i = 0; i < kPositions; ++i) {  // an idle drafter's estimate goes back toward the prior
      hits_[size_t(d)][size_t(i)] *= 1 - kForget;
      rounds_[size_t(d)][size_t(i)] *= 1 - kForget;
    }
  }
}

void SpecController::observe(size_t round, int accepted, int trunk_accepted, int trunk) {
  const int drafter = (*drafters_)[round];
  if (drafter < 0) {
    if (!idle_.empty()) ++plain_seen_;
    return;
  }
  double keep = kAcceptKeep;
  if (plain_seen_ > 0) {
    // The EWMA retains keep/(1-keep) observations before incorporating the
    // next one. Age this weight over the gap, with kPrior observations of
    // inertia to avoid treating a single probe as a new acceptance rate.
    const double n = std::max(kPrior, std::pow(keep, plain_seen_) * keep / (1 - keep));
    keep = n / (1 + n);
    plain_seen_ = 0;
  }
  const size_t d = size_t(drafter);
  int width = (*widths_)[round];
  if (tree(round)) {  // the trunk teaches the chain; the rest is the branches'
    const double more = accepted - trunk_accepted;
    bonus_sum_[round] = kBonusKeep * bonus_sum_[round] + more;
    bonus_n_[round] = kBonusKeep * bonus_n_[round] + 1;
    shared_->add(round, more);  // a tree with a trunk: what its branches added, for the sessions after
    const size_t k = size_t(std::clamp(trunk_accepted, 0, kPositions));
    bonus_at_sum_[round][k] = kBonusKeep * bonus_at_sum_[round][k] + more;
    bonus_at_n_[round][k] = kBonusKeep * bonus_at_n_[round][k] + 1;
    // this round's trunk: as long as its result's chain rows (a static trunk's every round)
    width = std::clamp(trunk < 0 ? (*trunks_)[round] : trunk, 0, std::min((*trunks_)[round], kPositions));
    accepted = std::min(trunk_accepted, width);
    shared_->add_tree(round, accepted, width, more);  // how far its trunk reached, and its branches there
    for (int j = 0; j <= accepted; ++j) {  // the trunk accepted j drafts or more: did it reach past its j-th?
      reach_sum_[round][size_t(j)] = kBonusKeep * reach_sum_[round][size_t(j)] + (j < width ? 1.0 : 0.0);
      reach_n_[round][size_t(j)] = kBonusKeep * reach_n_[round][size_t(j)] + 1;
    }
  }
  shared_->add_accepted(d, width, accepted);
  for (int i = 0; i < width && i < kPositions; ++i) {
    if (i > accepted) break;  // drafts after the first rejection say nothing
    const double hit = i < accepted ? 1.0 : 0.0;
    const size_t k = size_t(i);
    accept_[d][k] = keep * accept_[d][k] + (1 - keep) * hit;
    hits_[d][k] = kKeepCounts * hits_[d][k] + hit;
    rounds_[d][k] = kKeepCounts * rounds_[d][k] + 1;
  }
}

}  // namespace flyx
