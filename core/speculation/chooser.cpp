// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/speculation/chooser.h"

#include <algorithm>
#include <cmath>

#include "core/os/env.h"
#include "core/speculation/round_costs.h"
#include "nlohmann/json.hpp"

namespace flyx {

void RoundChooser::configure(const std::vector<int>* widths, const std::vector<int>* drafters,
                             const std::vector<double>* cost_ms, const std::vector<int>* lookup_widths,
                             const std::vector<int>* trunks, const std::vector<double>* lookup_cost_ms,
                             const std::vector<std::vector<int>>* adaptive_checkpoints,
                             const std::vector<double>* cost_per_token, int cost_at, SharedTokens* shared,
                             const RoundCostModel* costs, const RoundCostModel* lookup_costs) {
  widths_ = widths;
  drafters_ = drafters;
  lookup_widths_ = lookup_widths;
  lookup_cost_ = lookup_cost_ms;
  lookup_costs_ = lookup_costs;
  lookup_accept_ = 0.75;
  shared_ = shared;
  if (os::env_bool(env::kSpecTrace).value_or(false)) trace_ = stderr;
  int n_drafters = 0;
  for (size_t i = 0; i < widths->size(); ++i) n_drafters = std::max(n_drafters, (*drafters)[i] + 1);
  priced_.engine = costs;
  priced_.load = cost_ms;
  priced_.per_token = cost_per_token;
  priced_.at = cost_at;
  priced_.drafters = drafters;
  priced_.trunks = trunks;
  priced_.owner = this;
  priced_.scale.assign(size_t(n_drafters), 1.0);
  ratio_sum_.assign(size_t(n_drafters), 0.0);
  ratio_n_.assign(size_t(n_drafters), 0.0);
  spec_.reset(widths, drafters, cost_ms, trunks, cost_per_token, cost_at, shared, &priced_);
  stoppers_.clear();
  stop_rounds_.clear();
  plain_ = SIZE_MAX;
  for (size_t i = 0; i < widths->size() && plain_ == SIZE_MAX; ++i)
    if ((*drafters)[i] < 0) plain_ = i;
  const size_t n_adaptive = adaptive_checkpoints ? adaptive_checkpoints->size() : 0;
  device_stops_.assign(std::max(size_t(n_drafters), n_adaptive), 1);
  if (n_adaptive > 0) {
    const double plain_ms = plain_ != SIZE_MAX ? (*cost_ms)[plain_] : 1.0;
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
            cs.push_back((*cost_ms)[plain_]);
            rs.push_back(plain_);
          }
          continue;
        }
        for (size_t i = 0; i < widths->size(); ++i) {
          if ((*drafters)[i] == int(d) && (*widths)[i] == cp && !spec_.is_tree(i)) {
            ws.push_back(cp);
            cs.push_back((*cost_ms)[i]);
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
  rests_until_ = 0;
  wide_ok_ = wide;
  adaptive_on_ = adaptive;
  for (auto& st : stoppers_) st.begin();
  run_drafter_ = -1;
  run_width_ = 0;
  run_skips_ = 0;
  wide_run_tok_ = wide_run_ms_ = alt_run_tok_ = alt_run_ms_ = 0;  // each reply judges its own text
  full_runs_ = wide_rounds_ = 0;
  wide_need_ = kWideNeed;
  wide_tokens_ = wide_ms_ = 0;
  look_ = kLookPriorDrafts;
  miss_ = kLookPriorMisses;
  if (shared_) shared_->lookup_seen(&look_, &miss_);
  probed_ = false;
  spec_.reply();  // after the prompt's prefill no drafter's state follows a round
}

const flyx_stop_policy* RoundChooser::stop_policy(int drafter) const {
  if (drafter < 0 || size_t(drafter) >= stoppers_.size()) return nullptr;
  return stoppers_[size_t(drafter)].ready() ? &stoppers_[size_t(drafter)].policy() : nullptr;
}

const flyx_stop_policy* RoundChooser::stop_policy_at(int drafter, int context) {
  if (!stop_policy(drafter)) return nullptr;
  // The fixed plans' costs at the context, the engine's (unscaled): the stopper weighs what one checkpoint's verify
  // costs more than another's, which an adaptive round's drafting (Priced's scale) adds to every checkpoint alike.
  const std::vector<size_t>& rounds = stop_rounds_[size_t(drafter)];
  std::vector<double> costs(rounds.size());
  for (size_t b = 0; b < rounds.size(); ++b) costs[b] = priced_.unscaled(rounds[b], context);
  ConfidenceStopper& st = stoppers_[size_t(drafter)];
  st.update_costs(costs, plain_ != SIZE_MAX ? priced_.unscaled(plain_, context) : 0.0);
  return &st.policy();
}

void RoundChooser::clear_stopper_costs() {
  for (auto& st : stoppers_) st.clear_cost_observations();
}

double RoundChooser::lookup_rate(size_t k) const {
  const double p = std::clamp(1.0 - miss_ / look_, 0.0, 1.0 - 1e-9);
  const int w = (*lookup_widths_)[k];
  return (1.0 + p * (1.0 - std::pow(p, w)) / (1.0 - p)) / lookup_cost(k);
}

double RoundChooser::lookup_cost(size_t k) const {
  if (lookup_costs_ && lookup_cost_ && k < lookup_cost_->size())
    return std::max(SpecController::kLeastMs, lookup_costs_->cost(k, context_));
  if (lookup_cost_ && k < lookup_cost_->size()) return std::max(SpecController::kLeastMs, (*lookup_cost_)[k]);
  return 1.0 + 0.02 * (*lookup_widths_)[k];  // before any timing: a row costs little beside the weights
}

int RoundChooser::lookup_pick(int max_lookup) const {
  // On a reply's initial lookup probe (!probed_), verify the widest narrow width (<= FLYX_MAX_ROWS - 1) so verbatim
  // repeats commit in one round even under linear CPU cost models.  Once probed, pick the narrow width maximizing
  // expected tokens/ms (lookup_rate), or a wider one once a copy has been accepted whole (solo).
  int pref = -1;
  for (int k = 0; k <= max_lookup; ++k)
    if ((*lookup_widths_)[size_t(k)] <= FLYX_MAX_ROWS - 1 &&
        (!probed_ || pref < 0 || lookup_rate(size_t(k)) > lookup_rate(size_t(pref))))
      pref = k;
  if (pref < 0) pref = max_lookup;
  if (wide_ready())  // the best narrow round or a wide one, whichever is expected to give the most tokens a millisecond
    for (int k = 0; k <= max_lookup; ++k)
      if ((*lookup_widths_)[size_t(k)] > FLYX_MAX_ROWS - 1 && lookup_rate(size_t(k)) > lookup_rate(size_t(pref)))
        pref = k;
  return pref;
}

bool RoundChooser::lookup_pays(size_t k, int context) const {
  const size_t i = static_cast<size_t>(spec_.preview(context, FLYX_MAX_ROWS - 1, true));
  const double drafted = spec_.round_tokens(i) / std::max(SpecController::kLeastMs, spec_.cost(i, context));
  return lookup_rate(k) > drafted;
}

double RoundChooser::Priced::unscaled(size_t round, int context) const {
  if (engine) return engine->cost(round, context);
  const double more = per_token ? (*per_token)[round] * std::max(0, context - at) : 0.0;
  return (*load)[round] + more;
}

double RoundChooser::Priced::cost(size_t round, int context) const {
  const int d = (*drafters)[round];
  const bool chain = d >= 0 && !(trunks && (*trunks)[round] != 0);
  return unscaled(round, context) * (chain && size_t(d) < scale.size() ? scale[size_t(d)] : 1.0);
}

bool RoundChooser::Priced::learned(size_t round) const {
  if (!engine || engine->learned(round)) return true;
  if (owner && owner->adaptive_on_ && drafters && owner->widths_ && round < drafters->size() &&
      round < owner->widths_->size()) {
    const int d = (*drafters)[round];
    const bool chain = d >= 0 && !(trunks && (*trunks)[round] != 0);
    if (chain && owner->adaptive_for(d) && (*owner->widths_)[round] <= owner->stoppers_[size_t(d)].max_width())
      return true;
  }
  return false;
}

bool RoundChooser::looks_up(size_t context) const {
  return lookup_on_ && context >= rests_until_ && !spec_.keeps_state(size_t(spec_.peek(int(context))));
}

void RoundChooser::candidates(const std::vector<int32_t>& tokens, int in_flight, std::vector<RoundCandidate>* out) {
  out->clear();
  context_ = static_cast<int>(tokens.size());
  int max_lookup = -1;  // lookup rounds: up to the widest the proposal fills
  if (in_flight == 0 && looks_up(tokens.size())) {
    lookup_.sync(tokens);
    if (lookup_.propose(tokens, lookup_widths_->back(), &proposal_) > 0)
      for (size_t k = 0; k < lookup_widths_->size(); ++k)
        if ((*lookup_widths_)[k] <= static_cast<int>(proposal_.size())) max_lookup = static_cast<int>(k);
  }
  const int look = max_lookup >= 0 ? lookup_pick(max_lookup) : -1;
  if (look >= 0 && lookup_due(size_t(look), context_)) {  // else the controller's round (lookup_pays)
    for (int k = 0; k <= max_lookup; ++k) {
      const int w = (*lookup_widths_)[size_t(k)];
      const bool wide = w > FLYX_MAX_ROWS - 1;
      if (wide && k != look) continue;
      out->push_back({{true, size_t(k), w, -1}, 1.0 + lookup_accept_ * w, lookup_cost(size_t(k)), !wide, k == look});
    }
    return;
  }
  // A round that runs alone: a tree's (launch_batch), or one of more rows than a round of several sessions holds.  (A
  // drafter's warm-up is no tree: it may go out with other sessions' rounds, its canvas pass a sequence at a time.)
  auto alone = [&](size_t i) {
    return ((*widths_)[i] > 0 && spec_.is_tree(i)) || (*widths_)[i] + 1 > FLYX_MAX_ROWS;
  };
  if (!cycle_.empty()) {
    const size_t i = cycle_[cycled_ % cycle_.size()];
    out->push_back({{false, i, (*widths_)[i], (*drafters_)[i]}, spec_.round_tokens(i), spec_.cost(i, context_),
                    !alone(i), true});
    return;
  }
  bool forced = false, untried = false;
  size_t pref = static_cast<size_t>(spec_.preview(context_, FLYX_MAX_ROWS - 1, true, &forced, &untried));
  bool widened = false;
  if (!forced && run_drafter_ >= 0 && (*drafters_)[pref] == run_drafter_ &&
      (runs_pay() || run_skips_ >= kRunProbe)) {  // a run: one width wider than its round (or hold max widened width)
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
    widened = wider != pref;
    pref = wider;
  }
  const int pref_drafter = (*drafters_)[pref];
  // An intra-round stopping plan (adaptive) for a model drafter's chains; never DV's, whose rounds are trees and its
  // warm-up, and whose canvas follows its own rounds (keeps_state).  A run widened past what the drafter's adaptive
  // round reaches (e.g., a stretched DFlash2 width past its trained block) keeps its fixed width while the run holds.
  const bool in_wide_run =
      widened || (!forced && run_drafter_ >= 0 && run_drafter_ == pref_drafter &&
                  size_t(pref_drafter) < stoppers_.size() && run_width_ > stoppers_[size_t(pref_drafter)].max_width());
  const bool past_adaptive = in_wide_run && pref_drafter >= 0 && size_t(pref_drafter) < stoppers_.size() &&
                             (*widths_)[pref] > stoppers_[size_t(pref_drafter)].max_width();
  const bool use_adaptive = !forced && adaptive_on_ && !spec_.is_tree(pref) && !spec_.keeps_state(pref) &&
                            adaptive_for(pref_drafter) && !past_adaptive;
  if (use_adaptive) {
    // Scored as the widest plan it reaches where the controller prefers a wider one: it verifies no more drafts.
    const int reach = stoppers_[size_t(pref_drafter)].max_width();
    size_t scored = pref;
    if ((*widths_)[pref] > reach)
      for (size_t i = 0; i < widths_->size(); ++i)
        if ((*drafters_)[i] == pref_drafter && (*widths_)[i] == reach && !spec_.is_tree(i)) scored = i;
    out->push_back({{false, pref, reach, pref_drafter, true}, spec_.round_tokens(scored), spec_.cost(scored, context_),
                    false, true});
    // Still offer the fixed preferred width as batchable so concurrent scheduling can batch cleanly.
    out->push_back({{false, pref, (*widths_)[pref], pref_drafter, false}, spec_.round_tokens(pref),
                    spec_.cost(pref, context_), true, false});
  } else {
    out->push_back({{false, pref, (*widths_)[pref], pref_drafter, false}, spec_.round_tokens(pref),
                    spec_.cost(pref, context_), !alone(pref), true});
  }
  // Probes, plain-best rounds and a drafter's that keeps a state keep their exact solo choice.
  if (forced || pref_drafter < 0 || spec_.keeps_state(pref)) return;
  for (size_t i = 0; i < widths_->size(); ++i) {
    if (i == pref || alone(i) || spec_.keeps_state(i)) continue;  // DV's rounds never in place of another's
    const int d = (*drafters_)[i];
    // For an untried drafter, keep only its own widths so it still drafts once on round 1; otherwise also allow plain.
    if (d != pref_drafter && (untried || d >= 0)) continue;
    out->push_back({{false, i, (*widths_)[i], d, false}, spec_.round_tokens(i), spec_.cost(i, context_), true, false});
  }
}

void RoundChooser::commit(const RoundChoice& choice, int in_flight) {
  if (trace_) trace_choice(choice, context_, in_flight);
  if (choice.lookup) {
    lookup_mode_ = true;
    probed_ = true;
    spec_.restart();  // a round of none of the controller's plans: a drafter's state that follows its own is behind
    return;
  }
  if (in_flight == 0) lookup_mode_ = false;
  if (!cycle_.empty()) {
    ++cycled_;
    return;
  }
  spec_.commit(choice.index, context_);
}

RoundChoice RoundChooser::next(const std::vector<int32_t>& tokens, int in_flight) {
  std::vector<RoundCandidate> cands;
  candidates(tokens, in_flight, &cands);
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
  const size_t i = cycle_.empty() ? static_cast<size_t>(spec_.preview(context)) : cycle_[cycled_++ % cycle_.size()];
  const RoundChoice choice{false, i, (*widths_)[i], (*drafters_)[i]};
  if (trace_) trace_choice(choice, context, 0);
  if (cycle_.empty()) spec_.commit(i, context);
  return choice;
}

void RoundChooser::result(const RoundChoice& round, bool emitted, int accepted, const std::vector<int32_t>& tokens,
                          int in_flight, bool learn, int trunk_accepted, int actual_width, const float* draft_prob,
                          const float* draft_margin, double ms, bool costs_learned) {
  if (trace_)
    trace_result(round, emitted, accepted, tokens.size(), in_flight, learn, trunk_accepted, actual_width,
                 draft_prob, draft_margin, ms);
  if (emitted) {
    if (round.lookup) {
      if (round.width > 0) {  // the drafts put to the test: the accepted ones and the first rejected
        const double tested = std::min(accepted + 1, round.width), missed = accepted < round.width ? 1.0 : 0.0;
        look_ = kLookDecay * look_ + tested;
        miss_ = kLookDecay * miss_ + missed;
        if (shared_) shared_->lookup_add(tested, missed, kLookDecay, kLookPriorDrafts, kLookPriorMisses);
      }
      if (round.width <= FLYX_MAX_ROWS - 1) {
        full_runs_ = round.width == FLYX_MAX_ROWS - 1 && accepted >= round.width ? full_runs_ + 1
                     : round.width == FLYX_MAX_ROWS - 1                         ? 0
                                                                                 : full_runs_;
      } else {  // a wide round: judged with the ones before it against a full round of FLYX_MAX_ROWS - 1
        wide_tokens_ += accepted + 1;
        wide_ms_ += lookup_cost(round.index);
        if (++wide_rounds_ >= kWideJudge || accepted < round.width) {
          size_t narrow = 0;
          for (size_t k = 0; k < lookup_widths_->size(); ++k)
            if ((*lookup_widths_)[k] == FLYX_MAX_ROWS - 1) narrow = k;
          if (wide_tokens_ / wide_ms_ < FLYX_MAX_ROWS / lookup_cost(narrow)) {
            wide_need_ = std::min(kWideNeedMost, 2 * wide_need_);
            full_runs_ = 0;
          } else {
            wide_need_ = kWideNeed;
          }
          wide_rounds_ = 0;
          wide_tokens_ = wide_ms_ = 0;
        }
      }
      if (round.width > 0) {
        const double frac = static_cast<double>(std::min(accepted, round.width)) / round.width;
        lookup_accept_ = 0.9 * lookup_accept_ + 0.1 * frac;
      }
      const int worth = std::min(kLookupWorth, round.width);
      if (accepted < worth) {  // a rest: the drafter's rounds, two in flight
        rests_until_ = tokens.size() + kLookupRest;
        lookup_mode_ = false;
      }
    } else if (learn) {
      // An adaptive round is read as the plan of the drafts it verified.  One that verified none (a block drafter's
      // stop at checkpoint 0) tells nothing of its drafts' acceptance (none was put to the test) and is no drafter
      // plan's work: only its stopper's throughput learns from it.
      const bool stopped = round.adaptive && actual_width >= 0;
      const int eff_w = stopped ? actual_width : round.width;
      size_t obs_index = round.index;
      if (stopped && actual_width > 0) {
        for (size_t i = 0; i < widths_->size(); ++i)
          if ((*drafters_)[i] == round.drafter && (*widths_)[i] == actual_width && !spec_.is_tree(i)) {
            obs_index = i;
            break;
          }
      }
      const bool none_verified = stopped && actual_width == 0;
      if (!none_verified) spec_.observe(obs_index, accepted, trunk_accepted);  // the drafter's acceptance only
      if (!none_verified && round.adaptive && ms > 0 && !costs_learned && round.drafter >= 0 &&
          size_t(round.drafter) < priced_.scale.size()) {
        // What the clock measured against the price of the plan of the drafts it verified, where it ran (Priced).
        const int ran_at = std::max(0, static_cast<int>(tokens.size()) - (accepted + 1));
        const size_t d = size_t(round.drafter);
        const double was = priced_.scale[d], price = priced_.unscaled(obs_index, ran_at);
        if (price > 0) {
          const double ratio = std::clamp(ms / price, was / RoundCosts::kClip, was * RoundCosts::kClip);
          ratio_sum_[d] = SpecController::kAcceptKeep * ratio_sum_[d] + ratio;
          ratio_n_[d] = SpecController::kAcceptKeep * ratio_n_[d] + 1;
          priced_.scale[d] = (SpecController::kPrior + ratio_sum_[d]) / (SpecController::kPrior + ratio_n_[d]);
        }
      }
      // The stopper's throughput: the round's tokens over what the clock measured, where it tells it; else a fixed
      // round's own plan's cost at the context it ran at (tokens holds its own already; its width may lie past the
      // stopper's checkpoints), an adaptive round's its checkpoint's (as last taken: stop_policy_at).
      if (!spec_.is_tree(round.index) && round.drafter >= 0 && size_t(round.drafter) < stoppers_.size() &&
          stoppers_[size_t(round.drafter)].ready()) {
        const int ran_at = std::max(0, static_cast<int>(tokens.size()) - (accepted + 1));
        const double cost = ms > 0 ? ms : round.adaptive ? 0.0 : priced_.unscaled(round.index, ran_at);
        stoppers_[size_t(round.drafter)].observe(eff_w, accepted, draft_prob, draft_margin, cost,
                                                 round.adaptive && ms > 0);
      }
    }
    // The runs are a model drafter's chains (DFlash2's block): no tree's, and none of DV, whose canvas follows its
    // own rounds.  An adaptive round whose chosen checkpoint reaches kRunWidth can also trigger run widening.
    const bool chains = !round.lookup && !spec_.is_tree(round.index) && round.drafter >= 0 &&
                        !spec_.keeps_state(round.index);
    const int eff_w = round.adaptive && actual_width >= 0 ? actual_width : round.width;
    const int at = static_cast<int>(tokens.size());
    if (chains && !round.adaptive && round.width > kRunWidth) {  // a wider round against the narrow one
      double alt_cost = 0;
      for (size_t i = 0; i < widths_->size(); ++i)
        if ((*drafters_)[i] == round.drafter && !spec_.is_tree(i) && (*widths_)[i] <= kRunWidth)
          alt_cost = spec_.cost(i, at);  // the widest of the drafter's up to kRunWidth (widths ascend)
      if (alt_cost > 0) {
        wide_run_tok_ = kRunDecay * wide_run_tok_ + accepted + 1;
        wide_run_ms_ = kRunDecay * wide_run_ms_ + spec_.cost(round.index, at);
        alt_run_tok_ = kRunDecay * alt_run_tok_ + std::min(accepted, kRunWidth) + 1;
        alt_run_ms_ = kRunDecay * alt_run_ms_ + alt_cost;
      }
      run_skips_ = 0;
    }
    const bool run = chains && eff_w >= kRunWidth && accepted >= eff_w - 1;
    if (run && eff_w == kRunWidth && !runs_pay()) ++run_skips_;  // a run not widened (it did not pay)
    run_drafter_ = run ? round.drafter : -1;
    run_width_ = run ? eff_w : 0;
  }
  // Text that also appears earlier, where a lookup round pays: launch nothing more until the round ahead is read,
  // then draft by lookup from where it ends.
  if (learn && in_flight > 0 && !lookup_mode_ && looks_up(tokens.size())) {
    lookup_.sync(tokens);
    int max_lookup = -1;
    if (lookup_.propose(tokens, lookup_widths_->back(), &proposal_) > 0)
      for (size_t k = 0; k < lookup_widths_->size(); ++k)
        if ((*lookup_widths_)[k] <= static_cast<int>(proposal_.size())) max_lookup = static_cast<int>(k);
    lookup_mode_ = max_lookup >= 0 && lookup_due(size_t(lookup_pick(max_lookup)), static_cast<int>(tokens.size()));
  }
}

void RoundChooser::trace_choice(const RoundChoice& choice, int context, int in_flight) const {
  using nlohmann::json;
  json plans = json::array();
  for (size_t i = 0; i < widths_->size(); ++i)
    plans.push_back({{"width", (*widths_)[i]}, {"drafter", (*drafters_)[i]}, {"tree", spec_.is_tree(i)},
                     {"cost_ms", spec_.cost(i, context)}, {"load_ms", spec_.load_cost(i, context)},
                     {"tokens", spec_.round_tokens(i)}, {"ucb_tokens", spec_.round_tokens(i, true)}});
  bool forced = false, untried = false;
  const int controller = spec_.preview(context, FLYX_MAX_ROWS - 1, true, &forced, &untried);
  json event = {{"event", "spec_choice"}, {"session", reinterpret_cast<uintptr_t>(this)}, {"context", context},
                {"in_flight", in_flight}, {"round", choice.index}, {"width", choice.width},
                {"drafter", choice.drafter}, {"lookup", choice.lookup}, {"adaptive", choice.adaptive},
                {"cycle", !cycle_.empty()}, {"controller", controller}, {"forced", forced}, {"untried", untried},
                {"retry_credit_ms", spec_.retry_credit_ms()}, {"plain_results", spec_.plain_results()},
                {"plans", std::move(plans)}};
  if (choice.adaptive) {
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
                               const float* draft_margin, double ms) const {
  const int width = std::clamp(choice.adaptive && actual_width >= 0 ? actual_width : choice.width, 0, FLYX_MAX_ROWS);
  nlohmann::json event = {{"event", "spec_result"}, {"session", reinterpret_cast<uintptr_t>(this)},
                          {"context", context}, {"in_flight", in_flight}, {"round", choice.index},
                          {"width", choice.width}, {"drafter", choice.drafter}, {"lookup", choice.lookup},
                          {"adaptive", choice.adaptive}, {"emitted", emitted}, {"learn", learn},
                          {"accepted", accepted}, {"trunk_accepted", trunk_accepted},
                          {"actual_width", actual_width}, {"ms", ms}};
  if (emitted && learn && !choice.lookup && choice.drafter >= 0 && draft_prob && draft_margin) {
    event["draft_prob"] = std::vector<float>(draft_prob, draft_prob + width);
    event["draft_margin"] = std::vector<float>(draft_margin, draft_margin + width);
  }
  std::fputs((event.dump() + '\n').c_str(), trace_);
}

}  // namespace flyx
