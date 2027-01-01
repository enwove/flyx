// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/speculation/chooser.h"

#include <algorithm>
#include <cmath>

#include "core/os/env.h"
#include "core/plan/batch_schedule.h"
#include "core/plan/in_flight.h"
#include "core/plan/round_choice.h"
#include "core/speculation/round_costs.h"
#include "nlohmann/json.hpp"

namespace flyx {

plan::BatchOption batch_option(const RoundCandidate& candidate) {
  return {.lookup = candidate.choice.lookup,
          .width = candidate.choice.width,
          .drafter = candidate.choice.drafter,
          .expected_tokens = candidate.expected_tokens,
          .solo_ms = candidate.solo_ms,
          .batchable = candidate.batchable,
          .preferred = candidate.preferred};
}

const plan::FirstOutputWait RoundChooser::kShown;

void RoundChooser::configure(const std::vector<int>* widths, const std::vector<int>* drafters,
                             const std::vector<double>* cost_ms, const std::vector<int>* lookup_widths,
                             const std::vector<int>* trunks, const std::vector<double>* lookup_cost_ms,
                             const std::vector<std::vector<int>>* adaptive_checkpoints,
                             SharedTokens* shared, const RoundCostModel* costs, const RoundCosts* lookup_costs,
                             const std::vector<int>* trained_chains, std::span<const int32_t> source_ends) {
  source_ends_ = source_ends;
  widths_ = widths;
  drafters_ = drafters;
  lookup_widths_ = lookup_widths;
  lookup_cost_ = lookup_cost_ms;
  lookup_costs_ = lookup_costs;
  shared_ = shared;
  if (os::env_bool(env::kSpecTrace).value_or(false)) trace_ = stderr;
  int n_drafters = 0;
  for (size_t i = 0; i < widths->size(); ++i) n_drafters = std::max(n_drafters, (*drafters)[i] + 1);
  // A run starts at the chain a drafter was trained to draft; a drafter of no known chain starts none.
  run_widths_.assign(size_t(n_drafters), INT_MAX);
  runs_.assign(size_t(n_drafters), RunState{});
  for (size_t d = 0; trained_chains && d < trained_chains->size() && d < run_widths_.size(); ++d)
    if ((*trained_chains)[d] > 0) run_widths_[d] = (*trained_chains)[d];
  priced_.engine = costs;
  priced_.load = cost_ms;
  priced_.scale.assign(size_t(n_drafters), TimeRatio(SpecController::kPrior, SpecController::kAcceptKeep));
  spec_.reset(widths, drafters, cost_ms, trunks, shared, &priced_);
  narrowest_.assign(size_t(n_drafters), -1);
  unread_.assign(size_t(n_drafters), {});
  for (size_t i = 0; i < widths->size(); ++i) {
    const int d = (*drafters)[i];
    if (d < 0 || (*widths)[i] < 1 || runs_alone(i)) continue;
    int& n = narrowest_[size_t(d)];
    if (n < 0 || (*widths)[i] < (*widths)[size_t(n)]) n = static_cast<int>(i);
  }
  stoppers_.clear();
  stop_rounds_.clear();
  plain_ = SIZE_MAX;
  for (size_t i = 0; i < widths->size() && plain_ == SIZE_MAX; ++i)
    if ((*drafters)[i] < 0) plain_ = i;
  const size_t n_adaptive = adaptive_checkpoints ? adaptive_checkpoints->size() : 0;
  device_stops_.assign(std::max(size_t(n_drafters), n_adaptive), 1);
  if (n_adaptive > 0) {
    const double plain_ms = plain_ != SIZE_MAX ? priced_.unscaled(plain_, 0) : 1.0;
    stoppers_.resize(n_adaptive);
    stop_rounds_.resize(n_adaptive);
    for (size_t d = 0; d < n_adaptive; ++d) {
      const auto& cps = (*adaptive_checkpoints)[d];
      if (cps.size() < 2) continue;
      std::vector<int> ws;
      std::vector<double> cs;
      std::vector<size_t> rs;
      for (int cp : cps) {
        if (cp == 0) {  // a block drafter's stop that verifies none of its block (FLYX_STOP_BLOCK): plain decoding's
          // round, to which the stopper adds the block drafted before the stop (ConfidenceStopper::set_costs)
          if (plain_ != SIZE_MAX) {
            ws.push_back(0);
            cs.push_back(plain_ms);
            rs.push_back(plain_);
          }
          continue;
        }
        for (size_t i = 0; i < widths->size(); ++i) {
          if ((*drafters)[i] == int(d) && (*widths)[i] == cp && !spec_.is_tree(i)) {
            ws.push_back(cp);
            cs.push_back(priced_.unscaled(i, 0));
            rs.push_back(i);
            break;
          }
        }
      }
      if (ws.size() == cps.size()) {
        stoppers_[d].configure(ws, cs, plain_ms);
        stop_rounds_[d] = std::move(rs);
      }
    }
  }
}

void RoundChooser::stops_on_device(int drafter, bool on) {
  if (drafter >= 0 && size_t(drafter) < device_stops_.size()) device_stops_[size_t(drafter)] = on ? 1 : 0;
}

void RoundChooser::begin(bool lookup, bool wide, bool adaptive) {
  lookup_on_ = lookup && lookup_widths_ && !lookup_widths_->empty();
  lookup_mode_ = false;
  measure_due_ = false;
  passed_ = 0;
  rests_until_ = 0;
  wide_ok_ = wide;
  adaptive_on_ = adaptive;
  spec_.clear_in_flight();
  for (auto& st : stoppers_) st.begin();
  run_drafter_ = -1;
  run_width_ = 0;
  for (RunState& rs : runs_) rs = RunState{};  // each reply judges its own text
  full_runs_ = wide_rounds_ = 0;
  confirmed_copy_ = checked_width_ = 0;
  await_clock_ = false;
  copied_round_ = false;
  copy_ms_ = 0;
  wide_need_ = kWideNeed;
  wide_tokens_ = wide_ms_ = 0;
  look_ = kLookPriorDrafts;
  miss_ = kLookPriorDrafts * kLookPriorHazard;
  probe_due_ = !(shared_ && shared_->lookup_seen(&look_, &miss_));
  tested_.fill(0.0);
  missed_.fill(0.0);
  entry_reads_ = {kStartPriorReads, kEntryPriorReads};
  entry_due_ = {kStartPriorDue, kEntryPriorDue};
  entry_lengths_.fill(0.0);
  for (size_t s = 0; shared_ && s < 2; ++s) shared_->lookup_entries(s == 0, &entry_reads_[s], &entry_due_[s]);
  first_read_ = true;
  shadow_at_ = 0;
}

const flyx_stop_policy* RoundChooser::stop_policy(int drafter) const {
  if (drafter < 0 || size_t(drafter) >= stoppers_.size()) return nullptr;
  return stoppers_[size_t(drafter)].ready() ? &stoppers_[size_t(drafter)].policy() : nullptr;
}

const flyx_stop_policy* RoundChooser::stop_policy_at(RoundChoice& round, int context) {
  const int drafter = round.drafter;
  round.retry_width = 0;
  if (!stop_policy(drafter)) return nullptr;
  // The fixed plans' costs at the context, the engine's (unscaled): the stopper weighs what one checkpoint's verify
  // costs more than another's, which an adaptive round's drafting (Priced's scale) adds to every checkpoint alike.
  const std::vector<size_t>& rounds = stop_rounds_[size_t(drafter)];
  std::vector<double> costs(rounds.size());
  for (size_t b = 0; b < rounds.size(); ++b) costs[b] = priced_.unscaled(rounds[b], context);
  ConfidenceStopper& st = stoppers_[size_t(drafter)];
  st.update_costs(costs, plain_ != SIZE_MAX ? priced_.unscaled(plain_, context) : 0.0);
  return priced_.shared ? &st.policy() : &st.launch_policy(round.retry_width);
}

void RoundChooser::layout_changed() {
  copy_ms_ = 0;
  for (auto& st : stoppers_) st.clear_cost_observations();
}

void RoundChooser::forget_ratios() {
  for (TimeRatio& r : priced_.scale) r.reset();
}

double RoundChooser::kept(int copied) const {
  const size_t b = copy_bucket(copied);
  const double hazard = miss_ / look_ * kCopyHazard[b];
  return std::clamp(1.0 - (missed_[b] + kLookPriorDrafts * hazard) / (tested_[b] + kLookPriorDrafts), 0.0, 1.0);
}

void RoundChooser::learn_lookup(int copied, int accepted, bool missed, int source_left,
                                SharedTokens::ModelAtEntry model) {
  // Reaching the source boundary ends this copy without testing whether another draft would have matched.
  const bool ended = accepted >= source_left;
  accepted = std::min(accepted, source_left);
  missed = missed && !ended;
  const int drafts = accepted + (missed ? 1 : 0);
  confirmed_copy_ = missed || ended ? 0 : std::min(confirmed_copy_, copied) + accepted;
  probe_due_ = false;
  for (size_t b = 0; b < kCopyBuckets; ++b) tested_[b] *= kLookDecay, missed_[b] *= kLookDecay;
  double weighed = 0;  // the drafts put to the test, each weighed by its copy's hazard
  for (int j = 0; j < drafts; ++j) {
    const size_t b = copy_bucket(copied + j);
    tested_[b] += 1;
    weighed += kCopyHazard[b];
  }
  const double misses = missed ? 1.0 : 0.0;
  missed_[copy_bucket(copied + drafts - 1)] += misses;
  look_ = kLookDecay * look_ + weighed;
  miss_ = kLookDecay * miss_ + misses;
  if (shared_)
    shared_->lookup_add(weighed, misses, kLookDecay, kLookPriorDrafts, kLookPriorDrafts * kLookPriorHazard, model);
}

void RoundChooser::note_entry(bool due, bool probe) {
  const size_t s = first_read_ ? 0 : 1;
  const double one = due ? 1.0 : 0.0;
  entry_reads_[s] = kLookDecay * entry_reads_[s] + 1.0;
  entry_due_[s] = kLookDecay * entry_due_[s] + one;
  if (shared_)
    shared_->lookup_entry_add(first_read_, one, kLookDecay, first_read_ ? kStartPriorReads : kEntryPriorReads,
                              first_read_ ? kStartPriorDue : kEntryPriorDue);
  if (!first_read_ && due && !probe) {
    for (double& weight : entry_lengths_) weight *= kLookDecay;
    entry_lengths_[size_t(proposal_copied_)] += 1.0;
  }
}

int RoundChooser::propose(const std::vector<int32_t>& tokens) {
  lookup_.sync(tokens);
  const int width = lookup_widths_->back();
  source_left_ = INT_MAX;
  if (lookup_.propose(tokens, width, &proposal_) > 0 && !source_ends_.empty()) {
    // The forecast covers this round, its verifier token and one more round. Look into
    // the source directly so the actual proposal and its shadow stay one round wide.
    const auto source = lookup_.source(tokens);
    const auto window = source.first(std::min(source.size(), 2 * size_t(width) + 1));
    const auto end = std::find_first_of(window.begin(), window.end(), source_ends_.begin(), source_ends_.end());
    if (end != window.end()) source_left_ = int(end - window.begin());
    if (!source_left_) proposal_.clear();
  }
  proposal_copied_ = lookup_.copied();
  shadow_ = proposal_;
  shadow_at_ = proposal_.empty() ? 0 : tokens.size();
  shadow_copied_ = proposal_copied_;
  return proposal_.empty() ? -1 : int(lookup_widths_->size()) - 1;
}

double RoundChooser::lookup_tokens(size_t k, bool probe) const {
  return copy_tokens(probe ? LookupDrafter::kCopyMost : proposal_copied_,
                     std::min(source_left_, (*lookup_widths_)[k]));
}

double RoundChooser::copy_tokens(int copied, int drafts) const {
  double tokens = 1.0, all = 1.0;
  for (int j = 0; j < drafts; ++j) tokens += (all *= kept(copied + j));
  return tokens;
}

double RoundChooser::copy_reach(int copied, int drafts) const {
  double all = 1.0;
  for (int j = 0; j < drafts; ++j) all *= kept(copied + j);
  return all;
}

double RoundChooser::lookup_cost(size_t k, int context) const {
  if (lookup_costs_) {
    const double cost = std::max(SpecController::kLeastMs, lookup_costs_->cost(k, context));
    // A cold copy can dominate the engine's price for several replies. Use the measurement we just earned
    // for one more round of that width here, with the same bound on a surprising reading as RoundCosts.
    if (copy_ms_ > 0 && k == copy_index_ && confirmed_copy_ && !priced_.shared &&
        proposal_copied_ >= (*lookup_widths_)[k])
      return std::clamp(copy_ms_, cost / RoundCosts::kClip, cost * RoundCosts::kClip);
    return cost;
  }
  if (lookup_cost_ && k < lookup_cost_->size()) return std::max(SpecController::kLeastMs, (*lookup_cost_)[k]);
  return 1.0 + 0.02 * (*lookup_widths_)[k];  // before any timing: a row costs little beside the weights
}

plan::RoundQuote RoundChooser::lookup_quote(size_t k, const LookupForecast* forecast) const {
  const double ms = lookup_cost(k, context_);
  if (!forecast) return {ms, lookup_tokens(k)};
  const int width = (*lookup_widths_)[k];
  if (!expects_new_match()) {
    double tokens = copy_tokens(LookupDrafter::kCopyMost, width);
    if (forecast->remaining < width)
      tokens += forecast->continuing * (copy_tokens(LookupDrafter::kCopyMost, forecast->remaining) - tokens);
    return {ms, tokens};
  }
  // A new match need not continue a long copy. Count the shortest global match once beside the entries seen.
  double tokens = copy_tokens(LookupDrafter::kMinN, width), weight = 1.0;
  for (size_t i = 0; i < entry_lengths_.size(); ++i) {
    if (!entry_lengths_[i]) continue;
    tokens += entry_lengths_[i] * copy_tokens(int(i), width);
    weight += entry_lengths_[i];
  }
  return {ms, tokens / weight};
}

int RoundChooser::lookup_pick(int max_lookup, const LookupForecast* forecast) const {
  // Each width the proposal fills, at its copy's chances and its measured cost.
  return plan::fastest_lookup(*lookup_widths_, max_lookup, wide_ready(),
                              [this, forecast](size_t k) { return lookup_quote(k, forecast); });
}

int RoundChooser::lookup_price_probe(int look, int max_lookup, double rate, double drafted) const {
  // Require a whole n-gram of verified matches, even if a long suffix of the prompt already repeats.
  // Only solo, automatically chosen rounds with a clock can teach the engine a price.
  const int matched = std::min({confirmed_copy_, proposal_copied_, source_left_});
  if (matched < LookupDrafter::kMaxN || !lookup_costs_ || !lookup_costs_->learns() || size_t(look) >= lookup_costs_->size() ||
      await_clock_ || priced_.shared || plain_ == SIZE_MAX || widths_->size() == 1 || !cycle_.empty())
    return -1;
  // Before a full round's worth of evidence, only try the best losing narrow lookup once. A perfect
  // copy must pay at today's price and the predicted loss must fit the time of the verified continuation.
  if (matched < FLYX_MAX_ROWS) {
    const int w = (*lookup_widths_)[size_t(look)];
    if (checked_width_ || rate >= drafted || w >= FLYX_MAX_ROWS || w > std::min(proposal_copied_, source_left_)) return -1;
    const double ms = lookup_cost(size_t(look), context_);
    return ms * drafted <= w + 1 && ms * (drafted - rate) <= matched ? look : -1;
  }
  // A previous reply can have measured only cold copies. Recheck a losing quote here, then
  // advance past every width tried on this run even if the narrowest one keeps winning.
  int k = look;
  if (lookup_costs_->learned(size_t(k)) && rate >= drafted) ++k;
  while (k <= max_lookup && (*lookup_widths_)[size_t(k)] <= checked_width_) ++k;
  if (k > max_lookup || size_t(k) >= lookup_costs_->size()) return -1;
  const int w = (*lookup_widths_)[size_t(k)];
  if (w > matched || (w >= FLYX_MAX_ROWS && !wide_ready())) return -1;
  // Spend at most the time of the confirmed copy at the winning rate. A costly transfer can still rule out a
  // probe: even a full round must be able to pay at the fastest reading RoundCosts::observe would admit.
  const double price = lookup_cost(size_t(k), context_) * std::max(rate, drafted);
  // A previously timed width needs a longer run to justify a larger loss, even on a perfect copy.
  if (lookup_costs_->learned(size_t(k)) && price - (w + 1) > matched * SpecController::kRetryShare) return -1;
  return price <= matched && price < RoundCosts::kClip * (w + 1) ? k : -1;
}

size_t RoundChooser::model_round() const {
  bool forced = false, untried = false;
  return cycle_.empty() ? rated_as(preferred_round(true, &forced, &untried)) : cycle_[cycled_ % cycle_.size()];
}

plan::RoundQuote RoundChooser::model_on_match(size_t i, bool before_read) const {
  auto quote = spec_.quote(i, context_);
  // A new match can be easy for both drafters. A verified continuation has its own pricing and probes.
  if (lookup_on_ && shared_ && !confirmed_copy_ && (*drafters_)[i] >= 0) {
    // Waiting for every possible entry would leave no model samples there. Give the launch behind
    // one full round as its prior until the proposal is known, outside the opening and copy probes.
    const bool unseen = before_read && expects_new_match();
    quote.tokens = shared_->on_match(i, unseen ? (*widths_)[i] + 1.0 : quote.tokens);
  }
  return quote;
}

int RoundChooser::lookup_limit(int last, int matched, double model_ms) const {
  // A whole copy raises the estimated yield of unrelated repeats too. Spend more than a model round
  // only on a continuation verified that far. RoundPrices orders the lookup costs by increasing width.
  if (!copied_round_ || !lookup_costs_ || !lookup_costs_->learns() || priced_.shared || !cycle_.empty()) return last;
  while (last >= 0 && (*lookup_widths_)[size_t(last)] > matched && lookup_cost(size_t(last), context_) > model_ms)
    --last;
  return last;
}

RoundChooser::LookupChoice RoundChooser::lookup_due(int max_lookup) const {
  if (max_lookup < 0) return {};
  const auto current = model_on_match(model_round());
  max_lookup = lookup_limit(max_lookup, std::min(confirmed_copy_, proposal_copied_), current.ms);
  if (max_lookup < 0) return {};
  const int look = lookup_pick(max_lookup);
  const auto proposed = lookup_quote(size_t(look));
  const double rate = proposed.tokens / proposed.ms, drafted = current.tokens / current.ms;
  if (const int trial = lookup_price_probe(look, max_lookup, rate, drafted); trial >= 0)
    return {.index = trial, .last = max_lookup, .measure = true};
  if (plan::lookup_pays(proposed, current)) return {.index = look, .last = max_lookup};
  if (!probe_due_) return {};
  int widest = -1;  // probe only a narrow width the source can fill
  for (int k = 0; k <= max_lookup; ++k)
    if ((*lookup_widths_)[size_t(k)] <= std::min(source_left_, FLYX_MAX_ROWS - 1)) widest = k;
  return {.index = widest, .last = max_lookup, .probe = widest >= 0};
}

double RoundChooser::reaches(const RoundChoice& round, int tokens, int copied) const {
  if (tokens <= 1) return 1.0;
  if (tokens - 1 > std::min(round.width, round.source_left)) return 0.0;
  return round.lookup ? copy_reach(copied, tokens - 1) : spec_.chain_accepted(round.drafter, tokens - 1);
}

double RoundChooser::shows(const RoundChoice& round, const plan::FirstOutputWait& wait, int copied) const {
  double chance = wait.shown_by(1);
  for (int t = 2; t <= round.width + 1; ++t)
    chance += reaches(round, t, copied) * (wait.shown_by(t) - wait.shown_by(t - 1));
  return chance;
}

double RoundChooser::price(const RoundChoice& round, int context) const {
  return round.lookup ? lookup_cost(round.index, context) : spec_.cost(rated_as(round), context);
}

void RoundChooser::quote_behind(const RoundChoice& ahead, const plan::FirstOutputWait& wait,
                                plan::LaunchState* at) const {
  const size_t i = model_round();
  at->behind = model_on_match(i, true);
  at->drafter_runs = (*drafters_)[i] >= 0;
  const int copied = ahead.lookup ? launched_copied_ : 0;
  at->ahead_shows = wait.tokens > 0.0 ? shows(ahead, wait, copied) : 0.0;
  at->ahead_ends = reaches(ahead, wait.left, copied);
  at->measure_lookup = (measure_due_ || ahead.measure_lookup) && !priced_.shared;
  at->lookup_chance = 0.0;
  if (lookup_on_) {
    // Even if every draft matches, result() can only confirm the lookup drafts, or the
    // model's output (including its bonus token) up to the end of the shadow proposal.
    int matched = 0;
    if (ahead.lookup)
      matched = std::min(confirmed_copy_, copied) + ahead.width;
    else if (shadow_at_)
      matched = std::min(confirmed_copy_, shadow_copied_) + std::min(static_cast<int>(shadow_.size()), ahead.width + 1);
    const int widest = lookup_limit(static_cast<int>(lookup_widths_->size()) - 1, matched, at->behind.ms);
    if (widest < 0) return;
    LookupForecast forecast;
    const double gives = ahead.lookup ? copy_tokens(copied, std::min(ahead.width, ahead.source_left))
                                      : spec_.round_tokens(rated_as(ahead));
    if (looks_up(size_t(context_) + size_t(std::ceil(gives))) && lookup_widths_->front() + 1 <= room_) {
      const size_t s = first_read_ ? 0 : 1;
      const double share = entry_due_[s] / entry_reads_[s];
      if (!lookup_mode_) {
        at->lookup_chance = share;
      } else {
        // A continuing lookup used its drafts and the token after them. A model round
        // already in flight when the copy was found consumes at least its first token.
        const int left = ahead.lookup ? ahead.source_left - (ahead.width + 1) : source_left_ - 1;
        const double on = left <= 0 ? 0.0 : ahead.lookup ? copy_reach(copied, ahead.width + 1) : 1.0;
        at->lookup_chance = on + (1.0 - on) * share;
        if (on > 0 && left < lookup_widths_->back()) forecast = {left, on / at->lookup_chance};
      }
    }
    // Use the same forecast to select the width and to value waiting for it.
    at->lookup = lookup_quote(size_t(lookup_pick(widest, &forecast)), &forecast);
  }
}

bool RoundChooser::RunState::pays() const {
  return plan::wider_paid({.ms = wide_ms, .tokens = wide_tok}, {.ms = alt_ms, .tokens = alt_tok});
}

double RoundChooser::Priced::unscaled(size_t round, int context) const {
  return engine ? engine->cost(round, context) : (*load)[round];
}

double RoundChooser::Priced::cost(size_t round, int context) const {
  const int d = (*owner.drafters_)[round];
  const bool chain = !shared && d >= 0 && !owner.spec_.is_tree(round);
  return unscaled(round, context) * (chain ? scale[size_t(d)].value() : 1.0);
}

bool RoundChooser::Priced::learned(size_t round) const {
  if (!engine || engine->learned(round)) return true;
  const int d = (*owner.drafters_)[round];
  if (d < 0 || owner.spec_.is_tree(round)) return false;
  const int w = (*owner.widths_)[round];
  if (owner.adaptive_on_ && owner.adaptive_for(d) && w <= owner.stoppers_[size_t(d)].max_width()) return true;
  // A losing wider chain already has run-widening's exponential backoff for its next probe.
  return w > owner.run_width(d) && !owner.runs_pay(d);
}

void RoundChooser::release_run_probe(const RoundChoice& round) {
  if (!is_wide_chain(round)) return;
  RunState& rs = runs_[size_t(round.drafter)];
  if (rs.probe_in_flight > 0) --rs.probe_in_flight;
  if (rs.probe_in_flight == 0 && rs.probe_gap > 0) {
    rs.skips = std::min(kRunProbeMax, std::max(rs.skips, rs.probe_gap));
    rs.probe_gap = 0;
  }
}

void RoundChooser::clear_run_in_flight() {
  for (RunState& rs : runs_) {
    if (rs.probe_in_flight > 0 && rs.probe_gap > 0)
      rs.skips = std::min(kRunProbeMax, std::max(rs.skips, rs.probe_gap));
    rs.probe_in_flight = 0;
    rs.probe_gap = 0;
  }
}

bool RoundChooser::looks_up(size_t context) const {
  return lookup_on_ && context >= rests_until_;
}

double RoundChooser::shared_tokens(size_t i, bool plain) const {
  const int d = (*drafters_)[i];
  const int w = (*widths_)[i];
  if (d < 0 || size_t(d) >= unread_.size() || runs_alone(i)) return spec_.round_tokens(i);
  // The drafter's first draft that has gone unread; round i the narrowest that puts it to the test?
  int first = 0;
  if (!plain)
    while (first < FLYX_MAX_ROWS && unread_[size_t(d)][size_t(first)] < kUnreadRounds) ++first;
  if (w <= first) return spec_.round_tokens(i);
  for (size_t j = 0; j < widths_->size(); ++j)
    if ((*drafters_)[j] == d && (*widths_)[j] > first && (*widths_)[j] < w && !runs_alone(j))
      return spec_.round_tokens(i);
  return spec_.expected_tokens(d, w, false, first);
}

bool RoundChooser::runs_alone(size_t i) const {
  return spec_.is_tree(i) || (*widths_)[i] + 1 > FLYX_MAX_ROWS;
}

RoundChoice RoundChooser::preferred_round(bool preferred, bool* forced, bool* untried) const {
  size_t pref = static_cast<size_t>(spec_.preview(context_, FLYX_MAX_ROWS - 1, true, forced, untried));
  bool widened = false;
  if (!*forced && run_drafter_ >= 0 && (*drafters_)[pref] == run_drafter_ &&
      can_widen_run(run_drafter_)) {  // a run: one width wider than its round (or hold max widened width)
    size_t wider = pref;
    for (size_t i = 0; i < widths_->size(); ++i)
      if ((*drafters_)[i] == run_drafter_ && !spec_.is_tree(i) && (*widths_)[i] > run_width_ &&
          (wider == pref || (*widths_)[i] < (*widths_)[wider]) && (*widths_)[i] > (*widths_)[pref])
        wider = i;
    if (wider == pref && run_width_ > (*widths_)[pref]) {
      for (size_t i = 0; i < widths_->size(); ++i)
        if ((*drafters_)[i] == run_drafter_ && !spec_.is_tree(i) && (*widths_)[i] == run_width_) {
          wider = i;
          break;
        }
    }
    // A chain the controller prefers already wider than the run's round is the run's next round as it stands (else
    // the adaptive round would launch in its place, reaching no further than the run just went).
    widened = wider != pref || (!spec_.is_tree(pref) && (*widths_)[pref] > run_width_);
    pref = wider;
  }
  const int pref_drafter = (*drafters_)[pref];
  // An intra-round stopping plan (adaptive) for a model drafter's chains (never a tree's).  A run widened past what the
  // drafter's adaptive round reaches (e.g., a stretched DFlash2 width past its trained block) keeps its fixed width
  // while the run holds.
  const bool in_wide_run =
      widened || (!*forced && run_drafter_ >= 0 && run_drafter_ == pref_drafter && can_widen_run(run_drafter_) &&
                  size_t(pref_drafter) < stoppers_.size() && run_width_ > stoppers_[size_t(pref_drafter)].max_width());
  const bool past_adaptive = in_wide_run && pref_drafter >= 0 && size_t(pref_drafter) < stoppers_.size() &&
                             (*widths_)[pref] > stoppers_[size_t(pref_drafter)].max_width();
  const bool use_adaptive = !*forced && adaptive_on_ && preferred && !spec_.is_tree(pref) &&
                            adaptive_for(pref_drafter) && !past_adaptive;
  // Its width the widest it reaches: it verifies no more drafts.
  return {false, pref, use_adaptive ? stoppers_[size_t(pref_drafter)].max_width() : (*widths_)[pref], pref_drafter,
          use_adaptive};
}

size_t RoundChooser::rated_as(const RoundChoice& round) const {
  if (!round.adaptive || (*widths_)[round.index] <= round.width) return round.index;
  size_t rated = round.index;
  for (size_t i = 0; i < widths_->size(); ++i)
    if ((*drafters_)[i] == round.drafter && (*widths_)[i] == round.width && !spec_.is_tree(i)) rated = i;
  return rated;
}

void RoundChooser::prefer_first_output(std::vector<RoundCandidate>* out, bool probe,
                                       const plan::FirstOutputWait& wait) {
  const int copied = probe ? LookupDrafter::kCopyMost : proposal_copied_;  // as the lookup rounds are rated
  std::vector<plan::FirstOutputQuote> quotes;
  size_t preferred = 0;
  for (size_t i = 0; i < out->size(); ++i) {
    const RoundCandidate& c = (*out)[i];
    if (c.preferred) preferred = i;
    quotes.push_back({{.ms = c.solo_ms, .tokens = c.expected_tokens}, shows(c.choice, wait, copied)});
  }
  const size_t first = plan::first_output_round(quotes, preferred, wait.weight, wait.turn_ms);
  if (first == preferred) return;
  (*out)[preferred].preferred = false;
  (*out)[first].preferred = true;
  // A lookup round left for the reply's own first output is not passed over for want of rows: lookup does not rest.
  if (!(*out)[first].choice.lookup) offered_lookup_ = false;
}

void RoundChooser::candidates(const std::vector<int32_t>& tokens, int in_flight, std::vector<RoundCandidate>* out,
                              const plan::FirstOutputWait& wait) {
  out->clear();
  context_ = static_cast<int>(tokens.size());
  if (in_flight == 0) {
    spec_.clear_in_flight();
    clear_run_in_flight();
  }
  int max_lookup = -1;  // lookup rounds: up to the widest the proposal fills
  if (in_flight == 0 && lookup_on_) {
    const int fills = propose(tokens);
    if (looks_up(tokens.size())) max_lookup = fills;
  }
  // A lookup round where one is due (lookup_due; else the controller's round alone): the lookup rounds first, the one
  // to launch the preferred one, each rated as lookup_due rates it (a reply's probe as a copy that has gone on); then
  // the controller's rounds as the scheduler's other choices, for a round of several sessions that does not take the
  // lookup round (none of them preferred, and no adaptive round: commit() rests the lookup that was passed over).
  const LookupChoice due = lookup_due(max_lookup);
  const int look = due.index;
  const bool looked_up = look >= 0;
  offered_lookup_ = looked_up;
  if (looked_up) {
    for (int k = 0; k <= due.last; ++k) {
      const int w = (*lookup_widths_)[size_t(k)];
      const bool wide = w > FLYX_MAX_ROWS - 1;
      if (wide && k != look) continue;
      const RoundChoice choice{.lookup = true, .index = size_t(k), .width = w,
                               .measure_lookup = due.measure && k == look, .source_left = source_left_};
      out->push_back({choice, lookup_tokens(size_t(k), due.probe), lookup_cost(size_t(k), context_), !wide, k == look});
    }
    if (!cycle_.empty()) return;
  }
  if (!cycle_.empty()) {
    const size_t i = cycle_[cycled_ % cycle_.size()];
    out->push_back({{false, i, (*widths_)[i], (*drafters_)[i]}, spec_.round_tokens(i), spec_.cost(i, context_),
                    !runs_alone(i), true});
    return;
  }
  const bool preferred = !looked_up;  // (beside lookup rounds none of the controller's is the preferred round)
  bool forced = false, untried = false;
  const RoundChoice pref = preferred_round(preferred, &forced, &untried);
  // Plain decoding is the controller's round: the scheduler's other choices are rated by the drafter estimate
  // (shared_tokens).
  const bool plain = pref.drafter < 0;
  const RoundChoice fixed{false, pref.index, (*widths_)[pref.index], pref.drafter, false};
  if (pref.adaptive) {
    const size_t rated = rated_as(pref);
    out->push_back({pref, spec_.round_tokens(rated), spec_.cost(rated, context_), false, true});
    // Still offer the fixed preferred width as batchable so concurrent scheduling can batch cleanly.
    out->push_back({fixed, shared_tokens(pref.index, plain), spec_.cost(pref.index, context_), true, false});
  } else {
    out->push_back({fixed, shared_tokens(pref.index, plain), spec_.cost(pref.index, context_),
                    !runs_alone(pref.index), preferred});
  }
  // Probes keep their exact solo choice.
  if (!forced) alternates(pref, untried, out);
  if (wait.weight > 0.0 && in_flight == 0) prefer_first_output(out, due.probe, wait);
}

void RoundChooser::alternates(const RoundChoice& pref, bool untried, std::vector<RoundCandidate>* out) const {
  if (pref.drafter < 0) {
    // Plain decoding is the better round at the session's own prices.  Among several sessions' rounds a row costs
    // far less than a round of its own, so the scheduler may take a drafter's narrowest round instead.
    for (const int i : narrowest_)
      if (i >= 0)
        out->push_back({{false, size_t(i), (*widths_)[size_t(i)], (*drafters_)[size_t(i)], false},
                        shared_tokens(size_t(i), /*plain=*/true), spec_.cost(size_t(i), context_), true, false});
    return;
  }
  for (size_t i = 0; i < widths_->size(); ++i) {
    if (i == pref.index || runs_alone(i)) continue;
    const int d = (*drafters_)[i];
    // For an untried drafter, keep only its own widths so it still drafts once on round 1; otherwise also allow plain.
    if (d != pref.drafter && (untried || d >= 0)) continue;
    out->push_back({{false, i, (*widths_)[i], d, false}, shared_tokens(i, /*plain=*/false),
                    spec_.cost(i, context_), true, false});
  }
}

void RoundChooser::commit(const RoundChoice& choice, int in_flight, int room) {
  room_ = room;
  measure_due_ = false;
  if (trace_) trace_choice(choice, context_, in_flight);
  if (choice.lookup) {
    lookup_mode_ = true;
    probe_due_ = false;
    passed_ = 0;
    launched_copied_ = proposal_copied_;
    shadow_at_ = 0;  // its own proposal: what the round keeps teaches the chances (result())
    return;
  }
  if (in_flight == 0) lookup_mode_ = false;
  // The drafts this round puts to the test: its drafter's first `width`; every other draft goes unread once more.
  for (size_t d = 0; d < unread_.size(); ++d)
    for (int k = 0; k < FLYX_MAX_ROWS; ++k) {
      int& n = unread_[d][size_t(k)];
      n = static_cast<int>(d) == choice.drafter && k < choice.width ? 0 : std::min(n + 1, kUnreadRounds);
    }
  // A lookup round was there to take and the scheduler took another of the session's rounds (the sessions' batch had
  // no rows for it, or was the better batch without it): lookup rests, twice as long for every one passed over in a
  // row, none taken to be due meanwhile (quote_behind).  Its proposal is held against what the round taken gives, as
  // every round's is (the shadow).
  if (offered_lookup_) {
    rests_until_ = size_t(context_) + (size_t(kLookupRest) << std::min(passed_, kPassedMost));
    ++passed_;
  }
  if (!cycle_.empty()) {
    ++cycled_;
    return;
  }
  if (is_wide_chain(choice)) {
    RunState& rs = runs_[size_t(choice.drafter)];
    if (!rs.pays()) {
      ++rs.probe_in_flight;
      if (rs.skips > 0) {
        rs.probe_gap = std::max(rs.probe_gap, rs.skips);
        rs.skips = 0;
      }
    }
  }
  spec_.commit(choice.index, context_);
}

RoundChoice RoundChooser::next(const std::vector<int32_t>& tokens, int in_flight,
                               const plan::FirstOutputWait& wait) {
  std::vector<RoundCandidate> cands;
  candidates(tokens, in_flight, &cands, wait);
  RoundChoice pick = cands.front().choice;
  for (const auto& c : cands)
    if (c.preferred) {
      pick = c.choice;
      break;
    }
  commit(pick, in_flight);
  return pick;
}

RoundChoice RoundChooser::next_drafted(int context) {
  spec_.clear_in_flight();
  clear_run_in_flight();
  context_ = context;
  const size_t i = cycle_.empty() ? static_cast<size_t>(spec_.preview(context)) : cycle_[cycled_++ % cycle_.size()];
  const RoundChoice choice{false, i, (*widths_)[i], (*drafters_)[i]};
  if (trace_) trace_choice(choice, context, 0);
  if (cycle_.empty()) spec_.commit(i, context);
  return choice;
}

void RoundChooser::result(const RoundChoice& round, bool emitted, int accepted, const std::vector<int32_t>& tokens,
                          int in_flight, bool learn, int trunk_accepted, int actual_width, const float* draft_prob,
                          const float* draft_margin, double ms, bool costs_learned, int trunk) {
  if (trace_)
    trace_result(round, emitted, accepted, tokens.size(), in_flight, learn, trunk_accepted, actual_width,
                 draft_prob, draft_margin, ms, trunk);
  copy_ms_ = 0;
  measure_due_ = false;
  // The shadow: what a lookup round launched where the proposal was made would have kept of the tokens since.
  if (emitted && learn && !round.lookup && shadow_at_ > 0 && tokens.size() > shadow_at_) {
    const size_t known = std::min(tokens.size() - shadow_at_, shadow_.size());
    size_t run = 0;
    while (run < known && shadow_[run] == tokens[shadow_at_ + run]) ++run;
    // Price the launch that displaced lookup, including an adaptive stop. A round that went beyond
    // its quote shows how much the quoted width could have given, at most that width and one.
    SharedTokens::ModelAtEntry model{};
    if (!confirmed_copy_ && round.drafter >= 0) {
      const size_t i = rated_as(round);
      model = {i, std::min(accepted, (*widths_)[i]) + 1};
    }
    learn_lookup(shadow_copied_, static_cast<int>(run), run < known, source_left_, model);
    shadow_at_ = 0;
  }
  if (emitted) {
    if (costs_learned && !priced_.shared) await_clock_ = false;
    const bool stopped = round.adaptive && actual_width >= 0;
    const int eff_w = stopped ? actual_width : round.width;
    if (round.lookup) {
      // The drafts put to the test: the accepted ones and the first rejected.
      if (round.width > 0 && accepted == round.width) copied_round_ = true;
      if (std::min(confirmed_copy_, launched_copied_) >= LookupDrafter::kMaxN) {
        checked_width_ = std::max(checked_width_, round.width);
        // Graph capture can suppress one reading. It tells us nothing about the remaining widths.
        if (!costs_learned) await_clock_ = true;
      }
      if (round.width > 0)
        learn_lookup(launched_copied_, std::min(accepted, round.width), accepted < round.width, round.source_left);
      if (round.width <= FLYX_MAX_ROWS - 1) {
        if (learn && costs_learned && !priced_.shared && accepted == round.width && ms > 0 && std::isfinite(ms)) {
          copy_index_ = round.index;
          copy_ms_ = ms;
        }
        full_runs_ = round.width == FLYX_MAX_ROWS - 1 && accepted >= round.width ? full_runs_ + 1
                     : round.width == FLYX_MAX_ROWS - 1                         ? 0
                                                                                 : full_runs_;
      } else {  // a wide round: judged with the ones before it against a full round of FLYX_MAX_ROWS - 1
        wide_tokens_ += accepted + 1;
        wide_ms_ += lookup_cost(round.index, context_);
        if (++wide_rounds_ >= kWideJudge || accepted < round.width) {
          size_t narrow = 0;
          for (size_t k = 0; k < lookup_widths_->size(); ++k)
            if ((*lookup_widths_)[k] == FLYX_MAX_ROWS - 1) narrow = k;
          if (plan::wide_lookups_lose({.ms = wide_ms_, .tokens = wide_tokens_}, lookup_cost(narrow, context_))) {
            wide_need_ = std::min(kWideNeedMost, 2 * wide_need_);
            full_runs_ = 0;
          } else {
            wide_need_ = kWideNeed;
          }
          wide_rounds_ = 0;
          wide_tokens_ = wide_ms_ = 0;
        }
      }
    } else if (learn) {
      // An adaptive round is read as the plan of the drafts it verified.  One that verified none (a block drafter's
      // stop at checkpoint 0) tells nothing of its drafts' acceptance (none was put to the test) and is no drafter
      // plan's work: only its stopper's throughput learns from it.
      const int ran_at = std::max(0, static_cast<int>(tokens.size()) - (accepted + 1));
      size_t obs_index = round.index;
      if (stopped && actual_width > 0) {
        for (size_t i = 0; i < widths_->size(); ++i)
          if ((*drafters_)[i] == round.drafter && (*widths_)[i] == actual_width && !spec_.is_tree(i)) {
            obs_index = i;
            break;
          }
      }
      const bool none_verified = stopped && actual_width == 0;
      if (!none_verified) spec_.observe(obs_index, accepted, trunk_accepted, trunk);  // the drafter's acceptance only
      else spec_.release(round.index);
      if (!none_verified && round.adaptive && ms > 0 && !costs_learned && round.drafter >= 0 &&
          size_t(round.drafter) < priced_.scale.size()) {
        // What the clock measured against the price of the plan of the drafts it verified, where it ran (Priced).
        TimeRatio& scale = priced_.scale[size_t(round.drafter)];
        const double was = scale.value(), price = priced_.unscaled(obs_index, ran_at);
        if (price > 0) scale.observe(std::clamp(ms / price, was / RoundCosts::kClip, was * RoundCosts::kClip));
      }
      // The stopper's throughput: the round's tokens over what the clock measured, where it tells it; else a fixed
      // round's own plan's cost at the context it ran at (tokens holds its own already; its width may lie past the
      // stopper's checkpoints), an adaptive round's its checkpoint's (as last taken: stop_policy_at).
      if (!spec_.is_tree(round.index) && round.drafter >= 0 && size_t(round.drafter) < stoppers_.size() &&
          stoppers_[size_t(round.drafter)].ready()) {
        const double cost = ms > 0 ? ms : round.adaptive ? 0.0 : priced_.unscaled(round.index, ran_at);
        const double share = costs_learned && !priced_.shared ? SpecController::kRetryShare : 0;
        stoppers_[size_t(round.drafter)].observe(eff_w, accepted, draft_prob, cost, round.adaptive && ms > 0,
                                                 {share, round.retry_width});
      }
    } else {
      spec_.release(round.index);
    }
    // The runs are a model drafter's chains (DFlash2's block): no tree's.  An adaptive round whose chosen checkpoint
    // reaches its drafter's run width can also trigger run widening.
    const bool chains = !round.lookup && !spec_.is_tree(round.index) && round.drafter >= 0;
    const int at = static_cast<int>(tokens.size());
    const int run_w = run_width(round.drafter);
    if (learn) {
      if (is_wide_chain(round)) {  // a wider round against the narrow one
        RunState& rs = runs_[size_t(round.drafter)];
        if (rs.probe_in_flight > 0) --rs.probe_in_flight;
        const int gap = std::max(rs.probe_gap, rs.skips);
        const bool was_backoff_probe = !rs.pays() && gap >= rs.probe;
        double alt_cost = 0;
        for (size_t i = 0; i < widths_->size(); ++i)
          if ((*drafters_)[i] == round.drafter && !spec_.is_tree(i) && (*widths_)[i] <= run_w)
            alt_cost = spec_.cost(i, at);  // the widest of the drafter's up to its run width (widths ascend)
        if (alt_cost > 0) {
          const double wide_cost = spec_.cost(round.index, at);
          const double decay = std::pow(kRunDecay, static_cast<double>(gap + 1));
          const double wide_tok = static_cast<double>(accepted + 1);
          const double alt_tok = static_cast<double>(std::min(accepted, run_w) + 1);
          rs.wide_tok = decay * rs.wide_tok + wide_tok;
          rs.wide_ms = decay * rs.wide_ms + wide_cost;
          rs.alt_tok = decay * rs.alt_tok + alt_tok;
          rs.alt_ms = decay * rs.alt_ms + alt_cost;
          const bool round_paid = plan::wider_paid({.ms = wide_cost, .tokens = wide_tok},
                                                   {.ms = alt_cost, .tokens = alt_tok});
          if (rs.pays() || round_paid)
            rs.probe = kRunProbe;
          else if (was_backoff_probe)
            rs.probe = std::min(kRunProbeMax, rs.probe * 2);
        }
        rs.skips = 0;
        rs.probe_gap = 0;
      }
      const bool run = chains && eff_w >= run_w && accepted >= eff_w - 1;
      if (run && eff_w == run_w && size_t(round.drafter) < runs_.size()) {
        RunState& rs = runs_[size_t(round.drafter)];
        if (!rs.pays() && rs.probe_in_flight == 0) rs.skips = std::min(rs.skips + 1, kRunProbeMax);
      }
      run_drafter_ = run ? round.drafter : -1;
      run_width_ = run ? eff_w : 0;
    } else {
      release_run_probe(round);
    }
  } else if (!round.lookup) {
    spec_.release(round.index);
    release_run_probe(round);
  }
  if (in_flight == 0) {
    spec_.clear_in_flight();
    clear_run_in_flight();
  }
  context_ = static_cast<int>(tokens.size());
  if (!learn || !lookup_on_) return;
  // The proposal where this round ended: the shadow of the round in flight (or of the next one launched), and whether
  // a lookup round is due here, where one could go out (not resting, nor among other sessions' rounds that leave it no
  // rows).  Out of lookup mode that is what quote_behind prices a round launched before such a read by.  With a round
  // in flight it is lookup mode from here: to draft by lookup from where that round ends, or, the copy broken off, not.
  const int max_lookup = propose(tokens);
  if (max_lookup < 0) confirmed_copy_ = 0;
  LookupChoice due;
  if (looks_up(tokens.size()) && lookup_widths_->front() + 1 <= room_) {
    due = lookup_due(max_lookup);
    if (!lookup_mode_) note_entry(due.index >= 0, due.probe);
  }
  if (in_flight > 0) {
    lookup_mode_ = due.index >= 0;
    measure_due_ = due.measure;
  }
  first_read_ = false;
}

void RoundChooser::trace_choice(const RoundChoice& choice, int context, int in_flight) const {
  using nlohmann::json;
  json plans = json::array();
  for (size_t i = 0; i < widths_->size(); ++i)
    plans.push_back({{"width", (*widths_)[i]}, {"drafter", (*drafters_)[i]}, {"tree", spec_.is_tree(i)},
                     {"cost_ms", spec_.cost(i, context)}, {"load_ms", priced_.load_ms(i)},
                     {"tokens", spec_.round_tokens(i)}, {"ucb_tokens", spec_.round_tokens(i, true)}});
  bool forced = false, untried = false;
  const int controller = spec_.preview(context, FLYX_MAX_ROWS - 1, true, &forced, &untried);
  json event = {{"event", "spec_choice"}, {"session", reinterpret_cast<uintptr_t>(this)}, {"context", context},
                {"in_flight", in_flight}, {"round", choice.index}, {"width", choice.width},
                {"drafter", choice.drafter}, {"lookup", choice.lookup}, {"adaptive", choice.adaptive},
                {"cycle", !cycle_.empty()}, {"controller", controller}, {"forced", forced}, {"untried", untried},
                {"retry_credit_ms", spec_.retry_credit_ms()}, {"plain_results", spec_.plain_results()},
                {"plans", std::move(plans)}};
  if (lookup_on_) {  // the proposal where the round was chosen: the copy behind it, and the chance at each length
    std::vector<double> kept_at;
    for (const int copied : {0, 8, 16, 32, 64}) kept_at.push_back(kept(copied));
    event["lookup_copied"] = proposal_.empty() ? 0 : proposal_copied_;
    event["lookup_kept"] = std::move(kept_at);
  }
  if (choice.adaptive) {
    // Prices at selection. stop_policy_at may offer a retry at launch, recorded on the result.
    const flyx_stop_policy& p = *stop_policy(choice.drafter);
    event["stop"] = {{"widths", std::vector<int>(p.widths, p.widths + p.n_buckets)},
                     {"cost_ms", std::vector<float>(p.costs, p.costs + p.n_buckets)},
                     {"p_pos", std::vector<float>(p.p_pos, p.p_pos + choice.width)},
                     {"lambda", p.lambda}, {"bias", p.w_bias}, {"margin", p.w_margin}, {"logit_p", p.w_logit_p}};
  }
  std::fputs((event.dump() + '\n').c_str(), trace_);
}

void RoundChooser::trace_result(const RoundChoice& choice, bool emitted, int accepted, size_t context, int in_flight,
                               bool learn, int trunk_accepted, int actual_width, const float* draft_prob,
                               const float* draft_margin, double ms, int trunk) const {
  const int width = std::clamp(choice.adaptive && actual_width >= 0 ? actual_width : choice.width, 0, FLYX_MAX_ROWS);
  nlohmann::json event = {{"event", "spec_result"}, {"session", reinterpret_cast<uintptr_t>(this)},
                          {"context", context}, {"in_flight", in_flight}, {"round", choice.index},
                          {"width", choice.width}, {"drafter", choice.drafter}, {"lookup", choice.lookup},
                          {"adaptive", choice.adaptive}, {"emitted", emitted}, {"learn", learn},
                          {"accepted", accepted}, {"trunk_accepted", trunk_accepted}, {"trunk", trunk},
                          {"actual_width", actual_width}, {"ms", ms}};
  if (choice.lookup) event["copied"] = launched_copied_;
  if (choice.retry_width) event["retry_width"] = choice.retry_width;
  if (emitted && learn && !choice.lookup && choice.drafter >= 0 && draft_prob && draft_margin) {
    event["draft_prob"] = std::vector<float>(draft_prob, draft_prob + width);
    event["draft_margin"] = std::vector<float>(draft_margin, draft_margin + width);
  }
  std::fputs((event.dump() + '\n').c_str(), trace_);
}

}  // namespace flyx
