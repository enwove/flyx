// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// UnifiedPlanner: the decode layouts a load prepares, what is measured while it decodes, and when decoding moves.
#include "core/plan/unified_planner.h"

#include <algorithm>
#include <utility>

#include "core/plan/budget.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/prefill_layout.h"

namespace flyx::plan {

ReplyEstimates reply_estimates(const DecodeMeasurements& m) {
  ReplyEstimates e{.first_output_weight = m.prior_weight, .queued = m.queued};
  if (m.generations > 0) {
    e.reply_tokens = m.generation_tokens / double(m.generations);
    e.decode_rounds = m.generation_rounds / double(m.generations);
  }
  if (m.shown > 0) e.tokens_until_shown = m.shown_tokens / double(m.shown);
  if (m.begun > 0) e.first_output_weight = m.begun_weight / double(m.begun);
  return e;
}

void UnifiedPlanner::start_workload(bool drafts, int expected_width, const std::vector<int>& lookup_widths,
                                    double first_output_weight) {
  choices_ = {};
  rounds_read_ = trial_weighing_at_ = 0;
  choices_.workload = workload_prior(drafts, expected_width, lookup_widths, first_output_weight);
  decode_round_ = class_round(choices_.workload, expected_class(drafts));
  std::lock_guard<std::mutex> lock(measured_mu_);
  measured_.prior_weight = first_output_weight;
}

void UnifiedPlanner::clear_choices() {
  choices_ = {};
  rounds_read_ = trial_weighing_at_ = 0;
  decode_solve_ms_ = 0.0;
  decode_round_ = DecodeLayoutRound{};
  forget_in_flight();
  std::lock_guard<std::mutex> lock(measured_mu_);
  measured_ = {};
}

void UnifiedPlanner::enter_layout(int i) {
  choices_.session_rentals.clear();
  choices_.entered = i;
  decode_round_ = choices_.prepared[size_t(i)].round;
  std::lock_guard<std::mutex> lock(measured_mu_);
  measured_.timed = {};
  measured_.cold = kColdRounds;
}

void UnifiedPlanner::set_times(LayoutTimes times) {
  choices_.times = std::move(times);
  weigh_trial_after(choices_.times.rounds_to_tell());
}

void UnifiedPlanner::weigh_trial_after(int rounds) { trial_weighing_at_ = rounds > 0 ? rounds_read_ + rounds : 0; }

LayoutsTaken UnifiedPlanner::take_decode_layouts(std::vector<PreparedLayout> layouts, const LayoutRounds& rounds,
                                                 double solve_ms) {
  choices_.known = {};
  return take_known_layouts(std::move(layouts), rounds, solve_ms);
}

LayoutsTaken UnifiedPlanner::take_known_layouts(std::vector<PreparedLayout> layouts, const LayoutRounds& rounds,
                                                double solve_ms, std::optional<ReplyClass> previous,
                                                const MixByKind* decoded) {
  choices_.prepared = std::move(layouts);
  choices_.prompts = {};
  choices_.rentals.assign(choices_.prepared.size(), {});
  forget_in_flight();
  decode_solve_ms_ = solve_ms;
  std::vector<LayoutTimes::Known> known;
  for (const PreparedLayout& l : choices_.prepared) known.push_back(choices_.known[size_t(l.round.cls)]);
  LayoutsTaken taken = start_layout(choices_.prepared, rounds, previous);
  if (decoded && taken.rates.size() > 1) {
    taken.rates = rates_by_times(choices_.prepared, taken.entered, rounds, *decoded, known);
    taken.entered = fastest_layout(taken.rates);
  }
  enter_layout(taken.entered);
  set_times(LayoutTimes(std::move(known), choices_.entered));
  return taken;
}

LayoutsTaken UnifiedPlanner::prepare_load_layouts(const PlanRequest& req, int64_t post_ctx, UnifiedPlan decode,
                                                  double solve_ms, const LayoutRounds& rounds, UnifiedPlan* entered) {
  std::optional<LayoutsTaken::SolvedRound> solved;
  if (decode.ok && decode.manifest) solved = {.ms = decode.exec_ms, .off_gpu = bytes_off_gpu(decode)};
  LayoutsTaken taken =
      take_decode_layouts(prepare_decode_layouts(req, post_ctx, std::move(decode), choices_.workload, rounds,
                                                 kLayoutPriceContext, /*cache_layers=*/nullptr),
                          rounds, solve_ms);
  taken.solved = solved;
  *entered = std::exchange(choices_.prepared[size_t(choices_.entered)].plan, {});
  return taken;
}

LayoutRoundPrices UnifiedPlanner::price_published_layouts(const LayoutRounds& rounds, const UnifiedPlan& published,
                                                          const interfaces::ResourceManifest& manifest, int context,
                                                          const std::vector<int>& cache_layers) {
  LayoutRoundPrices seeded = price_layout_rounds(rounds, published, manifest, context, cache_layers);
  std::vector<PreparedLayout>& prepared = choices_.prepared;
  if (prepared.empty()) return seeded;
  price_prepared_layout(&prepared[size_t(choices_.entered)], rounds, published, manifest, context, cache_layers,
                        &seeded);
  // A layout not entered is held until now, for this price alone.
  for (size_t i = 0; i < prepared.size(); ++i) {
    if (int(i) == choices_.entered) continue;
    if (const UnifiedPlan other = std::exchange(prepared[i].plan, {}); other.ok && other.manifest)
      price_prepared_layout(&prepared[i], rounds, other, *other.manifest, context, cache_layers);
  }
  return seeded;
}

void UnifiedPlanner::round_read(const DecodedMix& round, int given, bool timed) const {
  const RoundKind kind = given < kFirstTokens ? RoundKind::first : RoundKind::later;
  std::lock_guard<std::mutex> lock(measured_mu_);
  rounds_read_.fetch_add(1, std::memory_order_relaxed);
  measured_.decoded[size_t(kind)].add(round);
  if (measured_.cold > 0) --measured_.cold;
  else if (timed) measured_.timed[{measured_.concurrency.decoding(), kind}].add(round);
}

void UnifiedPlanner::generation_decoded(int tokens, int rounds) const {
  if (tokens <= 0) return;
  std::lock_guard<std::mutex> lock(measured_mu_);
  measured_.generation_tokens += double(tokens);
  measured_.generation_rounds += double(rounds);
  ++measured_.generations;
}

void UnifiedPlanner::note_first_shown(int given) const {
  std::lock_guard<std::mutex> lock(measured_mu_);
  measured_.shown_tokens += double(given);
  ++measured_.shown;
}

void UnifiedPlanner::reply_begun(const ReplyObjective& objective) const {
  std::lock_guard<std::mutex> lock(measured_mu_);
  measured_.begun_weight += objective.first_output_weight;
  ++measured_.begun;
}

void UnifiedPlanner::request_admitted(int came_for, int ranked, double queued, bool goes_on) const {
  std::lock_guard<std::mutex> lock(measured_mu_);
  if (!goes_on) measured_.returns.arrived(came_for, ranked);
  measured_.behind.admitted(queued);
}

void UnifiedPlanner::sessions_decoding(double now_ms, int decoding) const {
  std::lock_guard<std::mutex> lock(measured_mu_);
  measured_.concurrency.note(now_ms, decoding);
}

void UnifiedPlanner::requests_queued(double weight) const {
  std::lock_guard<std::mutex> lock(measured_mu_);
  measured_.queued = weight;
}

ReplyEstimates UnifiedPlanner::reply_estimates() const {
  std::lock_guard<std::mutex> lock(measured_mu_);
  return plan::reply_estimates(measured_);
}

DecodeHomeChoice UnifiedPlanner::weigh_decode_layouts(const DecodeHome& home) {
  DecodeHomeChoice c;
  if (home.move_waits && home.ended && !home.refresh) {
    c.once_shown = true;
    return c;
  }
  // Session arenas and K/V can take space from the steady budget independently of graph capture.
  // Read both from the same snapshot and reuse it if the session count needs weighing too.
  bool displaced = home.refresh;  // a larger budget can put weights back even where every layout still fits
  std::optional<PlanRequest> live;
  if (displaced || std::any_of(choices_.prepared.begin(), choices_.prepared.end(), [&](const PreparedLayout& l) {
        return l.graphs.borrowed || (choices_.prepared.size() > 1 && l.device_need);
      })) {
    live = home.request();
    const auto& state = live->state;
    const uint64_t budget = state.decode_budgets.value_or(state.budgets).device_bytes;
    for (PreparedLayout& layout : choices_.prepared) {
      // Even if each layout still fits, a trial can leave too little room for the way back.
      auto& graphs = layout.graphs;
      graphs.room = state.graph_room;
      if (graphs.borrowed > graphs.room.lent(graphs.captures) ||
          !fits_device(layout.device_need, budget, graphs.borrowed))
        displaced = true;
    }
  }
  DecodeWeighing& w = c.weighing;
  if (home.prompt)
    choices_.prompts.note(size_t(choices_.entered), choices_.prepared.size(),
                          home.beside ? PromptTransfers{} : *home.prompt, home.objective, home.first_output_shown);
  w.prompt_ms = choices_.prompts.costs();
  DecodeConcurrency concurrency;  // as measured before it is taken
  {
    std::lock_guard<std::mutex> lock(measured_mu_);
    std::swap(w.mix, measured_.decoded);
    std::swap(w.timed, measured_.timed);
    if (!c.weighed() && !displaced) return c;  // another session can take room even before our first round
    const ReplyEstimates replies = plan::reply_estimates(measured_);
    w.ahead = tokens_ahead(replies, home.budget);
    w.reply_tokens = replies.reply_tokens;
    w.who = move_waiters(replies, home.objective, home.first_output_shown, home.given, w.ahead,
                         home.beside);
    concurrency = measured_.concurrency;
    measured_.concurrency.take();
  }
  const double decoded = round_count(whole_mix(w.mix));
  const double decay = std::exp(-decoded / kTimesRounds);
  w.recent = choices_.recent;
  for (size_t k = 0; k < kRoundKinds; ++k) {
    w.recent[k].keep(decay);
    w.recent[k].add(w.mix[k]);
  }
  SessionsTime recent_time = choices_.recent_time;
  recent_time.keep(std::exp(-decoded / kSessionsRounds));
  recent_time.add(concurrency.time());
  w.together = recent_time.sessions();
  std::optional<LayoutRounds> asked;
  const std::function<const LayoutRounds&()> rounds = [&]() -> const LayoutRounds& {
    if (!asked) asked = home.rounds();
    return *asked;
  };
  // On copies: a move that waits for the reply's first output leaves the losses and the times as they were, and gives
  // back what was taken above, beside what was measured since.  The rentals keep only since when it waits.
  SessionRentals session_rentals = choices_.session_rentals;
  std::vector<LayoutRental> rentals = choices_.rentals;
  LayoutTimes times = choices_.times;
  const auto wait_until_shown = [&] {
    c.once_shown = true;
    if (c.sessions) choices_.session_rentals[w.together].keep_wait(session_rentals.at(w.together));
    for (size_t i = 0; i < rentals.size(); ++i) choices_.rentals[i].keep_wait(rentals[i]);
    choices_.times.keep_wait(times);
    if (choices_.times.in_trial()) weigh_trial_after(int(kFirstTimesRounds));
    std::lock_guard<std::mutex> lock(measured_mu_);
    for (size_t k = 0; k < kRoundKinds; ++k) measured_.decoded[k].add(w.mix[k]);
    for (const auto& [key, timed] : w.timed) measured_.timed[key].add(timed);
    measured_.concurrency.give_back(concurrency);
    return c;
  };
  const auto enter_weighed = [&] {
    choices_.recent = w.recent;
    choices_.recent_time = recent_time;
  };
  // The placement, its round prices and even the cost of returning to it are obsolete. Solve the set again
  // before comparing layouts, keeping the workload but not timings of the displaced weights.
  if (displaced) {
    PlanRequest& request = *live;
    decode_round().stamp(&request);
    const int64_t post_ctx = request.work.post_ctx();
    UnifiedPlan from = solve_decode_layout(request, post_ctx);
    if (from.ok && from.manifest) {
      const LayoutRounds& r = rounds();
      auto fresh = prepare_decode_layouts(request, post_ctx, std::move(from), choices_.workload, r, home.prices_at,
                                          &home.cache_layers);
      for (auto& layout : fresh) layout.plan = {};
      // The prompt was priced for this class. A marginal lead on the fresh prices cannot
      // justify changing the weights a second time on the way back from the prompt.
      choices_.known = {};
      c.taken = take_known_layouts(std::move(fresh), r, decode_solve_ms_, decode_round().cls);
      c.install = choices_.prepared[size_t(choices_.entered)].prices;
    }
    enter_weighed();
    return c;
  }
  // Noted whatever moves: the sessions' moves too would else keep a trial from being paid.
  LayoutRates rates;
  if (choices_.prepared.size() > 1)
    rates = note_layout_times(choices_.prepared, choices_.entered, decode_solve_ms_, w, rounds(), &times, &rentals);
  // The sessions first: a move there prepares the layouts again for them.  None measured (no scheduler counts them: the
  // C API's generations): the layouts stay solved for one.
  if (w.together <= 0 || w.together == choices_.workload.sessions) {
    session_rentals.clear();  // the entered layout is the one for them
  } else if (!times.holds_move(-1)) {
    const MoveTiming timing = weigh_sessions(home, live ? std::move(*live) : home.request(), rounds, times,
                                              &session_rentals, &c);
    if (timing == MoveTiming::now) return enter_weighed(), c;
    if (timing == MoveTiming::once_shown) return wait_until_shown();
  }
  if (!rates.timed.empty()) {
    c.drafters = weigh_prepared_layouts(choices_.prepared, choices_.entered, decode_solve_ms_, w, rates, &times,
                                        &rentals);
    if (c.drafters->timing == MoveTiming::once_shown) return wait_until_shown();
  }
  enter_weighed();
  choices_.session_rentals = std::move(session_rentals);
  choices_.rentals = std::move(rentals);
  set_times(std::move(times));
  if (c.drafters && c.drafters->timing == MoveTiming::now) {
    // A class absent at this session count can return at the next solve. It shared the spent budget too.
    if (c.drafters->trial)
      for (auto& known : choices_.known) known.trial.forget();
    enter_layout(c.drafters->to);
    c.install = choices_.prepared[size_t(choices_.entered)].prices;
  }
  return c;
}

bool UnifiedPlanner::weighing_due(const WeighingAt& at) const {
  if (at.ended || at.replan_due) return false;
  const int64_t trial_at = trial_weighing_at_;
  return (at.move_waits && at.first_output_shown) || (trial_at > 0 && rounds_read_ >= trial_at);
}

namespace {
const std::vector<DenseCpuFit>& cpu_fits(const LayoutRounds& rounds) {
  static const std::vector<DenseCpuFit> none;
  return rounds.dense_cpu ? *rounds.dense_cpu : none;
}
}  // namespace

void RecoveryWindow::observe(uint64_t extra_bytes) {
  // Compare with the first reading, so several small changes can't hide a large one.
  if (extra_bytes && extra_bytes_ && !device_budget_move(extra_bytes_, extra_bytes)) return;
  *this = {};
  extra_bytes_ = extra_bytes;
}

void RecoveryWindow::quote(const DecodeRecovery& price) {
  if (!extra_bytes_) return;
  per_token_ms_ = price.saved_per_token_ms;
  move_ms_ = price.move_ms;
  if (!(per_token_ms_ > 0.0 && move_ms_ > 0.0)) per_token_ms_ = move_ms_ = lost_ms_ = 0.0;
}

bool UnifiedPlanner::recovery_can_pay(const DecodeHomeChoice& choice, double until_poll_ms) const {
  // Even free rounds can only save time between showing the first output and the next
  // poll or the end of this reply, whichever comes first. A lone layout may have no price.
  if (!choice.drafters || !(choice.drafters->priced > 0.0)) return recovery_can_pay(until_poll_ms);
  const auto& w = choice.weighing;
  const double rate = choice.drafters->priced;
  return std::min(until_poll_ms, w.ahead / rate) - w.who.unshown_tokens / rate > recovery_floor_ms();
}

DecodeRecovery UnifiedPlanner::price_decode_recovery(PlanRequest here, PrefillBudgets room, const DecodeHome& reply,
                                                     double until_poll_ms, const LayoutRounds& rounds,
                                                     const std::vector<int>& cache_layers, const KeySet& fixed_weights,
                                                     uint64_t prepared_bytes) {
  if (!recovery_can_pay(until_poll_ms)) return {};
  // A long reply in progress can already exceed the mean of the completed ones (or be the first).
  auto estimates = reply_estimates();
  estimates.reply_tokens = std::max(estimates.reply_tokens, double(reply.given));
  const int tokens = int(std::min<int64_t>(reply.budget, here.work.max_ctx - here.work.pos_begin + 1));
  const double ahead = tokens_ahead(estimates, tokens);
  if (!(ahead > 0.0)) return {};
  const auto in = decode_round();
  in.stamp(&here);
  const auto end = here.work.post_ctx();
  const auto from = solve_decode_layout(here, end, /*use_cache=*/false);
  if (!from.ok) return {};
  here.state.budgets = room;
  here.state.decode_budgets = room;
  const auto to = solve_decode_layout(here, end, /*use_cache=*/false);
  if (!to.ok || holds_all_of(from, to)) return {};

  // Price the same rounds on both placements. No past loss buys the move: memory may be taken
  // again at the very next prompt, so this reply must cover both transitions.
  const auto mix = whole_mix(choices_.recent);
  const auto prices = [&](const UnifiedPlan& p) {
    return price_layout_rounds(rounds, p, *p.manifest, kLayoutPriceContext, cache_layers, in.sessions);
  };
  const auto old = prices(from), fresh = prices(to);
  const double current = layout_rate(rounds, old, mix, in.sessions);
  const double next = layout_rate(rounds, fresh, mix, in.sessions) * (1.0 - kUntriedLead);
  if (!(current > 0.0 && next > current)) return {};
  // The destination may preserve holes, but even a complete repack needs this much.
  const auto compact = [&](const UnifiedPlan& p) {
    uint64_t packed = align_pool_slot(p.decode_ring_bytes);
    for (const auto& o : p.manifest->objects)
      if (in_packed_pool(p.walk_plan, o, here.state.active_classes_mask) && !fixed_weights.contains(object_key_of(o)))
        packed += align_pool_slot(o.bytes);
    return whole_granules(packed, here.state.held_granule_bytes);
  };
  const auto arena = compact(to);
  // Preparing even one page keeps the old placement for at least one more round.
  // Stage only when adding or returning the new pages would itself take longer
  // than an ordinary round. The round trip below still charges for both legs.
  bool prepare = false;
  if (const auto& v = rounds.speeds->vmm; v && v->valid()) {
    double shortest = HUGE_VAL;
    for (const auto* group : {&old.ms, &old.stop_ms, &old.lookup_ms})
      for (double ms : *group) shortest = std::min(shortest, ms);
    const auto pages = ceil_granules(arena - std::min(arena, compact(from)), v->granule_bytes);
    prepare = double(pages) * std::max(v->grow_page_ms(), v->return_page_ms()) > shortest;
  }
  // At the poll the old placement can recover too. Only price the tokens it would have
  // decoded by then, even when the new placement could finish the reply sooner.
  const double before_poll = std::min(ahead, until_poll_ms * current);
  const double per_token = 1.0 / current - 1.0 / next;
  return {.saved_ms = before_poll * per_token,
          .move_ms = layout_round_trip_ms(from, to, *rounds.speeds, cpu_fits(rounds), prepared_bytes) +
                     2 * decode_solve_ms_,
          .saved_per_token_ms = per_token,
          .arena_bytes = arena,
          .prepare = prepare};
}

MoveTiming UnifiedPlanner::weigh_sessions(const DecodeHome& home, PlanRequest here,
                                          const std::function<const LayoutRounds&()>& rounds,
                                          const LayoutTimes& times, SessionRentals* rentals, DecodeHomeChoice* choice) {
  const int current = choices_.workload.sessions, together = choice->weighing.together;
  const DecodeLayoutRound in = decode_round();
  DecodeLayoutRound measured = in;
  measured.sessions = together;
  PlanRequest there = here;
  in.stamp(&here);
  measured.stamp(&there);
  const int64_t post_ctx = here.work.post_ctx();
  const UnifiedPlan from = solve_decode_layout(here, post_ctx);
  UnifiedPlan to = solve_decode_layout(there, post_ctx);
  if (!from.ok || !to.ok || !from.manifest || !to.manifest) return MoveTiming::stay;
  const LayoutRounds& r = rounds();
  // Both for the sessions that decoded together, on the layers the published expert cache serves, as the prepared
  // layouts are priced (price_published_layouts).
  const auto priced = [&](const UnifiedPlan& p) {
    return price_layout_rounds(r, p, *p.manifest, kLayoutPriceContext, home.cache_layers, together);
  };
  const SessionsQuote quote{.current = priced(from),
                            .measured = priced(to),
                            .move_ms = layout_move_ms(from, to, *r.speeds, cpu_fits(r))};
  const LayoutChoice weighing = weigh_session_layouts(quote, current, decode_solve_ms_, choice->weighing, r, rentals);
  choice->sessions = weighing;
  if (weighing.timing != MoveTiming::now) return weighing.timing;
  choices_.workload.sessions = together;
  // In the terms of the prices installed, by a session's rounds: the chooser's costs were learned beside them.
  const LayoutRoundPrices kept =
      choices_.prepared.empty() ? LayoutRoundPrices{} : choices_.prepared[size_t(choices_.entered)].prices;
  const LayoutRoundPrices now = price_layout_rounds(r, from, *from.manifest, home.prices_at, home.cache_layers);
  std::vector<PreparedLayout> prepared = prepare_decode_layouts(there, post_ctx, std::move(to), choices_.workload, r,
                                                                home.prices_at, &home.cache_layers);
  for (PreparedLayout& layout : prepared) {
    layout.prices = in_terms_of(kept, now, std::move(layout.prices));
    layout.together = in_terms_of(kept, now, std::move(layout.together));
  }
  for (size_t i = 0; i < choices_.prepared.size(); ++i)
    choices_.known[size_t(choices_.prepared[i].round.cls)] = times.known(int(i));
  choice->taken = take_known_layouts(std::move(prepared), r, decode_solve_ms_, {}, &choice->weighing.recent);
  // Priced on the layers the published expert cache serves, no plan is read again.
  for (PreparedLayout& layout : choices_.prepared) layout.plan = {};
  choice->install = choices_.prepared[size_t(choices_.entered)].prices;
  return MoveTiming::now;
}

std::vector<PreparedLayout> UnifiedPlanner::prepare_decode_layouts(const PlanRequest& req, int64_t post_ctx,
                                                                   UnifiedPlan decode, const Workload& workload,
                                                                   const LayoutRounds& rounds, int context,
                                                                   const std::vector<int>* cache_layers) {
  const ReplyClass own = reply_class(req.work);
  std::vector<PreparedLayout> layouts;
  if (!decode.ok) {
    layouts.push_back({.round = class_round(workload, own), .plan = std::move(decode)});
    return layouts;
  }
  // A load of rounds of a stated width with a drafter runs no plain round.
  const bool plain_rounds = std::any_of(rounds.plans.begin(), rounds.plans.end(),
                                        [](const LayoutRoundPlan& p) { return p.width == 0; });
  for (const ReplyClass cls : {ReplyClass::drafted, ReplyClass::plain, ReplyClass::lookup}) {
    const DecodeLayoutRound round = class_round(workload, cls);
    if (cls == own) {
      layouts.push_back({.round = round, .plan = std::move(decode)});
      continue;
    }
    if ((cls == ReplyClass::drafted && !req.work.speculation) || (cls == ReplyClass::plain && !plain_rounds) ||
        (cls == ReplyClass::lookup && round.round_width <= 0))
      continue;
    PlanRequest there = req;
    round.stamp(&there);
    if (UnifiedPlan solved = solve_decode_layout(there, post_ctx); solved.ok)
      layouts.push_back({.round = round, .plan = std::move(solved)});
  }
  for (size_t i = layouts.size() - 1; i > 0; --i)
    for (size_t j = 0; j < layouts.size(); ++j) {
      if (j == i || !holds_all_of(layouts[j].plan, layouts[i].plan)) continue;
      layouts.erase(layouts.begin() + std::ptrdiff_t(i));
      break;
    }
  // Before a layout is published, each on the layers its solve gave the expert cache.  Priced without them, a fresh
  // load's rounds read every cold expert they route to over the bus, a cost the layouts share that hides what the
  // drafter's place makes them differ by.
  for (size_t i = 0; i < layouts.size(); ++i) {
    PreparedLayout& l = layouts[i];
    l.graphs = {req.state.graph_room, l.plan.lent_graph_bytes, round_graph_bits(l.plan)};
    price_prepared_layout(&l, rounds, l.plan, *l.plan.manifest, context,
                          cache_layers ? *cache_layers : l.plan.expert_cache_layers);
    l.move_ms.assign(layouts.size(), 0.0);
    for (size_t j = 0; j < layouts.size(); ++j)
      if (j != i) l.move_ms[j] = layout_move_ms(l.plan, layouts[j].plan, *rounds.speeds, cpu_fits(rounds));
  }
  return layouts;
}

void UnifiedPlanner::LiveMean::note(double x) {
  const double held = mean_.load(std::memory_order_relaxed);
  mean_.store(std::isnan(held) ? x : kInFlightKeep * held + (1.0 - kInFlightKeep) * x, std::memory_order_relaxed);
}

double UnifiedPlanner::LiveMean::value_or(double prior) const {
  const double held = mean_.load(std::memory_order_relaxed);
  return std::isnan(held) ? prior : held;
}

InFlightTimes UnifiedPlanner::in_flight_times(bool decode_ring, bool drafter_runs) const {
  const InFlightCells& cells = in_flight_[size_t(decode_round().cls)];
  const double untimed = decode_ring ? kRingLateShare : kQueuedLateShare;
  return {.turn_ms = cells.turn.value_or(0.0), .late_share = cells.late[decode_ring][drafter_runs].value_or(untimed)};
}

void UnifiedPlanner::note_host_turn(double ms) const { in_flight_[size_t(decode_round().cls)].turn.note(ms); }

void UnifiedPlanner::note_read_late(bool decode_ring, bool drafter_runs, double share) const {
  in_flight_[size_t(decode_round().cls)].late[decode_ring][drafter_runs].note(share);
}

void UnifiedPlanner::forget_in_flight() {
  for (InFlightCells& cells : in_flight_) {
    cells.turn.forget();
    for (auto& ring : cells.late)
      for (LiveMean& late : ring) late.forget();
  }
}

}  // namespace flyx::plan
