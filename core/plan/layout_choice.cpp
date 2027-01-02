// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/layout_choice.h"

#include <utility>

namespace flyx::plan {

using interfaces::ResourceManifest;

Workload workload_prior(bool drafts, int expected_width, const std::vector<int>& lookup_widths,
                        double first_output_weight) {
  Workload w;
  w.first_output_weight = first_output_weight;
  if (drafts) w.round_width[size_t(ReplyClass::drafted)] = expected_width;
  int& lookup = w.round_width[size_t(ReplyClass::lookup)];
  for (const int k : lookup_widths)
    if (k < FLYX_MAX_ROWS) lookup = std::max(lookup, k);
  return w;
}

DecodeLayoutRound class_round(const Workload& workload, ReplyClass cls) {
  return {.sessions = workload.sessions, .round_width = int8_t(workload.round_width[size_t(cls)]), .cls = cls};
}

void price_prepared_layout(PreparedLayout* layout, const LayoutRounds& rounds, const UnifiedPlan& plan,
                           const ResourceManifest& manifest, int context, const std::vector<int>& cache_layers,
                           const LayoutRoundPrices* one) {
  const int sessions = layout->round.sessions;
  layout->device_need = walk_device_need(plan.walk_result);
  layout->prices = one ? *one : price_layout_rounds(rounds, plan, manifest, context, cache_layers);
  layout->together =
      sessions > 1 ? price_layout_rounds(rounds, plan, manifest, context, cache_layers, sessions) : layout->prices;
}

LayoutRoundPrices in_terms_of(const LayoutRoundPrices& kept, const LayoutRoundPrices& now, LayoutRoundPrices fresh) {
  const auto scale = [](std::vector<double>& ms, const std::vector<double>& then, const std::vector<double>& again) {
    for (size_t i = 0; i < std::min({ms.size(), then.size(), again.size()}); ++i) ms[i] *= then[i] / again[i];
  };
  scale(fresh.ms, kept.ms, now.ms);
  scale(fresh.lookup_ms, kept.lookup_ms, now.lookup_ms);
  scale(fresh.stop_ms, kept.stop_ms, now.stop_ms);
  return fresh;
}

std::vector<double> prepared_rates(const std::vector<PreparedLayout>& layouts, const LayoutRounds& rounds,
                                   const DecodedMix& mix) {
  std::vector<double> rates(layouts.size());
  for (size_t i = 0; i < layouts.size(); ++i)
    rates[i] = layout_rate(rounds, layouts[i].together, mix, layouts[i].round.sessions);
  return rates;
}

int fastest_layout(const std::vector<double>& rates, int but) {
  int best = -1;
  for (int i = 0; i < int(rates.size()); ++i)
    if (i != but && (best < 0 || rates[size_t(i)] > rates[size_t(best)])) best = i;
  return best;
}

void LayoutPrompts::note(size_t entered, size_t layouts, PromptTransfers prompt, ReplyObjective objective, bool shown) {
  if (layouts < 2 || layouts > kReplyClasses || entered >= layouts) return;
  // Bound both the lifetime and space of observations. A run of replays or multi-pass
  // requests should retire the cost of a previously frequent single pass.
  constexpr size_t kRecentPrompts = 64;
  const Sample sample{prompt.rows, objective.ms_weight(false), objective.ms_weight(shown)};
  if (recent_.size() < kRecentPrompts) recent_.push_back(sample);
  else {
    recent_[next_] = sample;
    next_ = (next_ + 1) % kRecentPrompts;
  }
  // Keep the latest quote for each placement while its width is still requested. Forgetting
  // the other placement just because it lost would make it look cheap again.
  if (prompt.rows > 0) widths_[prompt.rows].quote[entered] = prompt;
  for (auto& [rows, w] : widths_) w.weight = w.return_weight = 0.0;
  for (const auto& s : recent_) {
    if (s.rows <= 0) continue;
    auto& w = widths_[s.rows];
    w.weight += s.weight;
    w.return_weight += s.return_weight;
  }
  std::erase_if(widths_, [](const auto& entry) { return entry.second.weight == 0.0; });
  costs_ = {};
  for (const auto& [rows, w] : widths_) {
    // Compare identical pass widths on the same mix of objectives. A layout never
    // seen at this width gets the mean, not an assumed free transfer.
    LayoutPromptCosts ms{};
    double sum = 0.0;
    int seen = 0;
    for (size_t i = 0; i < layouts; ++i)
      if (const auto& q = w.quote[i]) {
        ms[i] = q->pass_ms * w.weight + q->return_ms * w.return_weight;
        sum += ms[i];
        ++seen;
      }
    if (seen < 2) continue;
    for (size_t i = 0; i < layouts; ++i)
      if (w.quote[i]) costs_[i] += (ms[i] - sum / seen) / double(recent_.size());
  }
  const double least = *std::min_element(costs_.begin(), costs_.begin() + layouts);
  for (size_t i = 0; i < layouts; ++i) costs_[i] -= least;
}

LayoutsTaken start_layout(const std::vector<PreparedLayout>& layouts, const LayoutRounds& rounds,
                          std::optional<ReplyClass> previous) {
  LayoutsTaken taken;
  for (const PreparedLayout& l : layouts) taken.layouts.push_back({.round = l.round, .move_ms = l.move_ms});
  if (layouts.size() < 2) return taken;
  taken.rates = prepared_rates(layouts, rounds, {});
  taken.entered = fastest_layout(taken.rates);
  const double threshold = taken.rates[size_t(taken.entered)] * (1.0 - kUntriedLead);
  if (previous)
    for (size_t i = 0; i < layouts.size(); ++i)
      if (layouts[i].round.cls == *previous && taken.rates[i] >= threshold) {
        taken.entered = int(i);
        break;
      }
  return taken;
}

namespace {
double layout_rounds_ms(const PreparedLayout& l, const LayoutRounds& rounds, const DecodedMix& mix) {
  return rounds_ms(mix, double(l.round.sessions) * layout_chain(rounds, l.together), l.together, l.round.sessions);
}

// Installing new prices resets the chooser. Reserve one cold window of speculative work on each installation,
// including the return. A plain round has no speculative work at risk. Never reserve more than the whole mix
// would cost at this layout's rate: a tree whose price is out of reach must not rule out a visit forever.
double cold_speculation_ms(const PreparedLayout& l, const LayoutRounds& rounds, const DecodedMix& mix,
                           double reply_tokens) {
  const double count = round_count(mix);
  if (!(count > 0.0 && mix.tokens > 0.0)) return 0.0;
  const auto& prices = l.together;
  const auto drafted = [&](const std::vector<double>& uses, const std::vector<double>& ms) {
    double cost = 0.0;
    for (size_t i = 0; i < std::min(uses.size(), ms.size()); ++i)
      if (rounds.plans[i].width > 0) cost += uses[i] * ms[i];
    return cost / l.round.sessions;
  };
  const double speculative = lookup_rounds_ms(mix, prices, l.round.sessions) +
                             drafted(mix.rounds, prices.ms) + drafted(mix.stopped, prices.stop_ms);
  const double share = reply_tokens > 0.0 ? std::min(kColdRounds / count, reply_tokens / mix.tokens) : kColdRounds / count;
  return share * std::min(speculative, layout_rounds_ms(l, rounds, mix));
}
// How many times its prices a layout's rounds took.
struct Off {
  double took_ms = 0.0, priced_ms = 0.0;
  void add(const Off& o, double weight = 1.0) { took_ms += weight * o.took_ms, priced_ms += weight * o.priced_ms; }
  double factor() const { return priced_ms > 0.0 ? took_ms / priced_ms : 1.0; }
};
// How far off one kind of round is, by the rounds behind it: as if kFirstTimesRounds more of it, `round_ms` each by the
// prices, had been as far off as the rounds of all kinds, so that a few slow ones say little.
double kind_factor(Off kind, const Off& all, double round_ms) {
  kind.add({.took_ms = all.factor(), .priced_ms = 1.0}, kFirstTimesRounds * round_ms);
  return kind.factor();
}
// Pairwise comparisons can form a cycle when each pair timed different rounds. Use one reference for the whole
// ranking, independent of which layout is entered. Favor the most shared evidence, in the same units as kind_factor.
using TimedPrices = std::map<TimedKind, Off>;
size_t timing_reference(const std::vector<TimedPrices>& off) {
  std::vector<double> shared(off.size());
  for (size_t i = 0; i < off.size(); ++i) {
    for (size_t j = 0; j < i; ++j) {
      // Sum each pair once. Adding the same evidence in different orders can break an exact tie.
      double common = 0.0;
      for (const auto& [key, t] : off[i]) {
        const auto other = off[j].find(key);
        if (other != off[j].end()) common += std::min(t.priced_ms, other->second.priced_ms);
      }
      shared[i] += common;
      shared[j] += common;
    }
  }
  // With no shared rounds, use the first measured clock even if the first layout is cold.
  // It sets the scale for pricing a move without giving an untimed layout observations.
  size_t ref = 0;
  for (size_t i = 1; i < off.size(); ++i)
    if (!off[i].empty() && (off[ref].empty() || shared[i] > shared[ref])) ref = i;
  return ref;
}

}  // namespace

std::vector<double> rates_by_times(const std::vector<PreparedLayout>& layouts, int here, const LayoutRounds& rounds,
                                   const MixByKind& mix, const std::vector<LayoutTimes::Known>& known) {
  std::vector<TimedPrices> off(layouts.size());
  for (size_t i = 0; i < layouts.size(); ++i)
    for (const auto& [key, t] : known[i].times)
      off[i][key] = {.took_ms = t.ms, .priced_ms = layout_rounds_ms(layouts[i], rounds, t)};
  const size_t ref = timing_reference(off);
  std::array<Off, kRoundKinds> own;
  Off all;
  for (const auto& [key, t] : off[ref]) own[size_t(key.kind)].add(t), all.add(t);
  const auto round_ms = [&](size_t i, size_t k) {
    return layout_rounds_ms(layouts[i], rounds, mix[k]) / round_count(mix[k]);
  };
  const double tokens = mix_tokens(mix);
  std::vector<double> rates;
  for (size_t i = 0; i < layouts.size(); ++i) {
    std::array<Off, kRoundKinds> more;  // took: layout i's factor, priced: the reference's, on the rounds of both
    Off any;
    for (const auto& [key, t] : off[i]) {
      const auto same = off[ref].find(key);
      if (same == off[ref].end()) continue;
      const Off both{.took_ms = t.factor(), .priced_ms = same->second.factor()};
      const double weight = std::min(t.priced_ms, same->second.priced_ms);
      more[size_t(key.kind)].add(both, weight);
      any.add(both, weight);
    }
    double ms = 0.0;
    for (size_t k = 0; k < kRoundKinds; ++k) {
      if (!(round_count(mix[k]) > 0.0)) continue;
      ms += layout_rounds_ms(layouts[i], rounds, mix[k]) * kind_factor(own[k], all, round_ms(ref, k)) *
            kind_factor(more[k], any, round_ms(i, k));
    }
    rates.push_back(ms > 0.0 ? tokens / ms : 0.0);
  }
  const size_t entered = size_t(here);
  if (ref != entered && rates[entered] > 0.0 && !off[entered].empty()) {
    std::array<Off, kRoundKinds> local;
    Off total;
    for (const auto& [key, t] : off[entered]) local[size_t(key.kind)].add(t), total.add(t);
    double ms = 0.0;
    for (size_t k = 0; k < kRoundKinds; ++k)
      if (round_count(mix[k]) > 0.0)
        ms += layout_rounds_ms(layouts[entered], rounds, mix[k]) * kind_factor(local[k], total, round_ms(entered, k));
    if (ms > 0.0) {
      const double scale = (tokens / ms) / rates[entered];
      for (double& rate : rates) rate *= scale;
    }
  }
  return rates;
}

namespace {
// Spread a prompt's extra cost over a whole reply. Never feed it to the round clock
// or use it to price tokens still to come in a reply whose prompt has already run.
double reply_rate(const DecodeWeighing& w, size_t i, double decode) {
  if (!(decode > 0.0 && w.reply_tokens > 0.0 && i < w.prompt_ms.size() && w.prompt_ms[i] > 0.0)) return decode;
  return 1.0 / (1.0 / decode + w.prompt_ms[i] / w.reply_tokens);
}
}  // namespace

LayoutRates note_layout_times(const std::vector<PreparedLayout>& layouts, int here, double solve_ms,
                              const DecodeWeighing& w, const LayoutRounds& rounds, LayoutTimes* times,
                              std::vector<LayoutRental>* rentals) {
  const PreparedLayout& in = layouts[size_t(here)];
  double timed_ms = 0.0;
  for (const auto& [key, mix] : w.timed) timed_ms += mix.ms;
  const bool tried = times->in_trial();
  const bool told = times->note(w.timed);
  const DecodedMix recent = whole_mix(w.recent);
  LayoutRates result{.priced = prepared_rates(layouts, rounds, recent),
                     .timed = rates_by_times(layouts, here, rounds, w.recent, times->known())};
  const auto& rates = result.timed;
  const double current = reply_rate(w, size_t(here), rates[size_t(here)]);
  if (told) {
    const size_t home = size_t(times->home());
    // A trial paid for one way back. Do not credit that fare to every other layout or use a losing trial
    // to make another one look cheap. A lead below the move margin would strand us away from home.
    const bool back = tried && reply_rate(w, home, rates[home]) * (1.0 - kUntriedLead) > current;
    times->rated(!back);
    if (back) (*rentals)[home].lose(in.move_ms[home] + solve_ms);
  }
  // The driver can keep a graph's room after the graph is destroyed. A trial pays for the move back to the
  // home layout, so it cannot spend room that layout borrowed for weights, even with credit carried across
  // a change in the number of sessions.
  const auto& home = layouts[size_t(times->home())].graphs;
  const bool paying = !tried && timed_ms > 0.0 && rates[size_t(here)] > 0.0;
  // The trial runs across requests, even when this request ends before its first cold round.
  const double cold = paying ? cold_speculation_ms(in, rounds, recent, w.reply_tokens) : 0.0;
  double tried_tokens = 0.0, untried_scale = 1.0;
  if (paying) {
    tried_tokens =
        std::max(kTrialReplies * w.reply_tokens, recent.tokens * (kColdRounds + kFirstTimesRounds) / round_count(recent));
    // An untried layout's relative loss is uncertain. Apply it to at most the priced time here:
    // a slow layout must not make it prohibitively expensive to find a faster one.
    const double priced = result.priced[size_t(here)];
    if (priced > 0.0) untried_scale = std::min(1.0, rates[size_t(here)] / priced);
  }
  for (size_t i = 0; i < layouts.size(); ++i) {
    if (int(i) == here) continue;
    const uint32_t graphs = home.captures | in.graphs.captures | layouts[i].graphs.captures;
    if (home.borrowed && home.room.lent(graphs) < home.borrowed) {
      times->forget_trial(int(i));
      continue;
    }
    if (!paying || !(rates[i] > 0.0)) continue;
    // Take the difference on one clock before scaling it. Mixing a price with a time can erase the loss.
    const double loss = std::max(0.0, 1.0 / reply_rate(w, i, rates[i]) - 1.0 / current);
    const double scale = times->known(int(i)).times.empty() ? untried_scale : 1.0;
    const double moves = in.move_ms[i] + layouts[i].move_ms[size_t(here)] + 2.0 * solve_ms;
    const double relearn = cold + cold_speculation_ms(layouts[i], rounds, recent, w.reply_tokens);
    times->pay(int(i), timed_ms, moves + tried_tokens * loss * scale + relearn);
  }
  return result;
}

LayoutChoice weigh_prepared_layouts(const std::vector<PreparedLayout>& layouts, int here, double solve_ms,
                                    const DecodeWeighing& w, const LayoutRates& layout_rates, LayoutTimes* times,
                                    std::vector<LayoutRental>* rentals) {
  const PreparedLayout& in = layouts[size_t(here)];
  const auto& rates = layout_rates.timed;
  const double tokens = mix_tokens(w.mix);
  LayoutChoice c;
  int there = -1;
  for (size_t i = 0; i < layouts.size(); ++i) {
    if (int(i) == here) continue;
    const MoveTiming timing = times->try_out(int(i), rates[size_t(here)], w.who);
    if (timing == MoveTiming::stay || (c.trial && !(times->trial_ms(int(i)) < c.move_ms))) continue;
    there = int(i);
    c.timing = timing;
    c.trial = true;
    c.move_ms = times->trial_ms(there);
  }
  double most = 0.0;
  const double current = reply_rate(w, size_t(here), rates[size_t(here)]);
  for (size_t i = 0; i < layouts.size() && !c.trial; ++i) {
    if (int(i) == here || times->holds_move(int(i))) continue;
    const double move_ms = in.move_ms[i] + solve_ms;
    const double rate = reply_rate(w, i, rates[i]) * (1.0 - kUntriedLead);
    const double token_ms = 1.0 / current - 1.0 / rate;
    const double ahead_ms = 1.0 / rates[size_t(here)] - 1.0 / (rates[i] * (1.0 - kUntriedLead));
    const double gain = (*rentals)[i].lost_ms() + tokens * token_ms + w.ahead * ahead_ms - move_ms;
    const MoveTiming timing = (*rentals)[i].leave(tokens, current, rate, move_ms, w.ahead, w.who, ahead_ms);
    if (timing == MoveTiming::stay || (there >= 0 && !(gain > most))) continue;
    there = int(i);
    most = gain;
    c.timing = timing;
    c.move_ms = move_ms;
  }
  if (there < 0) {
    there = fastest_layout(rates, here);
    c.move_ms = in.move_ms[size_t(there)] + solve_ms;
  }
  c.from = here;
  c.to = there;
  c.from_class = in.round.cls;
  c.to_class = layouts[size_t(there)].round.cls;
  c.rate = rates[size_t(here)];
  c.other = rates[size_t(there)];
  c.priced = layout_rates.priced[size_t(here)];
  c.other_priced = layout_rates.priced[size_t(there)];
  c.ahead = w.ahead;
  c.lost_ms = c.timing == MoveTiming::now ? c.move_ms
              : c.trial                   ? times->paid_ms(there)
                                          : (*rentals)[size_t(there)].lost_ms();
  if (c.timing == MoveTiming::now) {
    rentals->assign(rentals->size(), {});
    times->enter(there, c.trial);
  }
  return c;
}

LayoutChoice weigh_session_layouts(const SessionsQuote& quote, int current, double solve_ms, const DecodeWeighing& w,
                                   const LayoutRounds& rounds, SessionRentals* rentals) {
  LayoutChoice c;
  c.from = current;
  c.to = w.together;
  const DecodedMix recent = whole_mix(w.recent);
  c.rate = layout_rate(rounds, quote.current, recent, w.together);
  c.other = layout_rate(rounds, quote.measured, recent, w.together);
  c.move_ms = quote.move_ms + solve_ms;
  c.ahead = w.ahead;
  LayoutRental& rental = (*rentals)[w.together];
  c.timing = rental.leave(mix_tokens(w.mix), c.rate, c.other, c.move_ms, w.ahead, w.who);
  c.lost_ms = c.timing == MoveTiming::now ? c.move_ms : rental.lost_ms();
  return c;
}

}  // namespace flyx::plan
