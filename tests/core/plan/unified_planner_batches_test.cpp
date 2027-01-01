// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The batches of several sessions' rounds, the host's turn and the host's steps beside the rounds in flight
// (core/plan/unified_planner.h).  No model:
//   * the batches of hand-made sessions (UnifiedPlanner::plan_batches): sessions of different acceptance in one batch
//     against a brute-force optimum, a round that runs alone, preferred rounds kept, lookup rounds in the rows the
//     others leave, or left;
//   * the batches of drawn sessions against every one batch there is;
//   * which of equal plans goes out;
//   * a batch's price (plan::BatchCostModel): its priors, how its sums are grouped, a drafter shared;
//   * the host's turn (plan::HostTurn);
//   * the host's steps (UnifiedPlanner::host_steps_beside_rounds, host_step_ended).
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "core/plan/unified_planner.h"
#include "core/speculation/chooser.h"
#include "flyx/backend_abi.h"
#include "tests/common/check.h"

using namespace flyx::plan;
using flyx::batch_option;
using flyx::RoundCandidate;
using flyx::RoundChoice;
using flyx::test::check;

namespace {

// A value the compiler knows nothing of, so that a price runs its general form (a literal count of sessions would let
// the compiler fold a product into the sum it joins).
template <class T>
T opaque(T v) {
  volatile T x = v;
  return x;
}

// Seeded draws, the same on every platform (the standard distributions are not).
struct Draw {
  std::mt19937_64 rng;
  explicit Draw(uint64_t seed) : rng(seed) {}
  double in(double lo, double hi) { return lo + (hi - lo) * (double(rng() >> 11) * 0x1p-53); }
  int pick(int lo, int hi) { return lo + int(rng() % uint64_t(hi - lo + 1)); }
  bool one_in(int n) { return rng() % uint64_t(n) == 0; }
};

// plan_batches' plan, each pick read back as the candidate's round.
struct ChosenRound {
  size_t session = 0;
  RoundChoice choice{};
  int room = 0;
};
struct ChosenBatch {
  std::vector<ChosenRound> items;
};
std::vector<ChosenBatch> batches_of(const BatchCostModel& cost,
                                    const std::vector<std::vector<RoundCandidate>>& sessions, double turn_ms = 0.0) {
  const UnifiedPlanner planner;
  std::vector<std::vector<BatchOption>> options(sessions.size());
  for (size_t s = 0; s < sessions.size(); ++s)
    for (const RoundCandidate& c : sessions[s]) options[s].push_back(batch_option(c));
  std::vector<ChosenBatch> out;
  for (const ScheduledBatch& batch : planner.plan_batches(cost, turn_ms, options)) {
    out.emplace_back();
    for (const ScheduledRound& r : batch.items)
      out.back().items.push_back({r.session, sessions[r.session][r.option].choice, r.room});
  }
  return out;
}
double shared_draft_ms(const BatchCostModel& cost, const std::vector<const RoundCandidate*>& picked) {
  std::vector<BatchOption> options(picked.size());
  std::vector<const BatchOption*> at(picked.size(), nullptr);
  for (size_t i = 0; i < picked.size(); ++i)
    if (picked[i]) options[i] = batch_option(*picked[i]), at[i] = &options[i];
  return cost.shared_draft_ms(at);
}

// A plan's log U: the sessions' mean log tokens less the log of its launches' time, a launch that holds a lookup round
// priced with the host's turn.
double log_u(const BatchCostModel& cost, const std::vector<std::vector<RoundCandidate>>& sessions,
             const std::vector<ChosenBatch>& plan, double turn_ms = 0.0) {
  double log_e = 0, ms = 0;
  int m = 0;
  for (const ChosenBatch& batch : plan) {
    std::vector<const RoundCandidate*> picked;
    int rows = 0;
    bool lookup = false;
    for (const ChosenRound& item : batch.items)
      for (const RoundCandidate& c : sessions[item.session])
        if (c.choice.lookup == item.choice.lookup && c.choice.index == item.choice.index &&
            c.choice.adaptive == item.choice.adaptive) {
          picked.push_back(&c);
          log_e += std::log(std::max(1.0, c.expected_tokens));
          rows += c.choice.width + 1;
          lookup = lookup || c.choice.lookup;
          ++m;
          break;
        }
    ms += (picked[0]->batchable ? cost.batch_ms(rows, int(batch.items.size()), shared_draft_ms(cost, picked))
                                : picked[0]->solo_ms) +
          (lookup ? turn_ms : 0.0);
  }
  return log_e / m - std::log(ms);
}

// The log U of the best one batch of every session's round, by trying each.
double best_one_batch(const BatchCostModel& cost, const std::vector<std::vector<RoundCandidate>>& sessions) {
  double best = -std::numeric_limits<double>::infinity();
  ChosenBatch at;
  const auto take = [&](const auto& self, size_t i, int rows) -> void {
    if (i == sessions.size()) {
      best = std::max(best, log_u(cost, sessions, {at}));
      return;
    }
    for (const RoundCandidate& c : sessions[i]) {
      if (rows + c.choice.width + 1 > FLYX_MAX_ROWS) continue;
      at.items.push_back({i, c.choice, 0});
      self(self, i + 1, rows + c.choice.width + 1);
      at.items.pop_back();
    }
  };
  take(take, 0, 0);
  return best;
}

// The batches of hand-made sessions:
// 1) Heterogeneous 4-session batch packs into 1 shared batch, allocates wider drafts to higher-acceptance sessions,
//    and beats naive preferred FFD packing.
// 2) The 1-batch DP matches the brute-force optimum.
// 3) Non-batchable sessions (relaxed acceptance / tree probe) run alone without poisoning batchable peers.
void test_batch_cases() {
  const std::vector<int> widths = {0, 1, 2, 3, 4, 5, 7};
  const std::vector<int> drafters = {-1, 0, 0, 0, 0, 0, 0};
  const std::vector<double> round_ms = {14.0, 15.6, 17.7, 19.3, 22.8, 25.6, 31.3};
  const std::vector<int> lookup_w = {3, 7, 15};
  const std::vector<double> lookup_ms = {16.5, 24.5, 36.5};
  BatchCostModel cost;
  cost.build(widths, drafters, round_ms, lookup_w, lookup_ms);
  check(cost.target_ms(1) == 14.0 && cost.target_ms(4) == 16.5 && cost.target_ms(8) == 24.5 &&
            cost.target_ms(16) == 36.5,
        "BatchCostModel reproduces calibrated plain and lookup knots");

  // Helper: build a session's candidates with per-position acceptance p^k.
  auto make_session = [&](double p) {
    std::vector<RoundCandidate> out;
    double best_rate = -1;
    size_t best_idx = 0;
    for (size_t i = 0; i < widths.size(); ++i) {
      double e = 1.0, prod = 1.0;
      for (int k = 0; k < widths[i]; ++k) {
        prod *= p;
        e += prod;
      }
      const double rate = e / round_ms[i];
      if (rate > best_rate) {
        best_rate = rate;
        best_idx = i;
      }
      out.push_back({{false, i, widths[i], drafters[i]}, e, round_ms[i], true, false});
    }
    out[best_idx].preferred = true;
    return out;
  };

  // 4 high-acceptance sessions (0.92, 0.85, 0.78, 0.65): solo preferred widths overflow FLYX_MAX_ROWS
  // (8 + 8 + 6 + 4 = 26 -> 2 batches), while plan_batches packs all 4 into 1 batch with monotonic widths.
  std::vector<std::vector<RoundCandidate>> s4 = {make_session(0.92), make_session(0.85), make_session(0.78),
                                                 make_session(0.65)};
  const auto batches = batches_of(cost, s4);
  check(batches.size() == 1 && batches[0].items.size() == 4,
        "4 heterogeneous sessions pack into 1 shared batch instead of splitting into 2");
  int w_by_sess[4] = {};
  int total_rows = 0;
  for (const auto& item : batches[0].items) {
    w_by_sess[item.session] = item.choice.width;
    total_rows += item.choice.width + 1;
  }
  check(total_rows <= FLYX_MAX_ROWS && w_by_sess[0] >= w_by_sess[1] && w_by_sess[1] >= w_by_sess[2] &&
            w_by_sess[2] >= w_by_sess[3],
        "1-batch allocation assigns wider drafts to higher-acceptance sessions (" + std::to_string(w_by_sess[0]) +
            ", " + std::to_string(w_by_sess[1]) + ", " + std::to_string(w_by_sess[2]) + ", " +
            std::to_string(w_by_sess[3]) + "; " + std::to_string(total_rows) + " rows)");

  // Brute-force oracle check on the same 4 sessions: verify the proportional-fairness cap-enumerated DP hits the
  // exact global 1-batch optimum under shared-drafter cost accounting without starving lower-acceptance sessions.
  check(log_u(cost, s4, batches) >= best_one_batch(cost, s4) - 1e-6,
        "proportional-fairness 1-batch DP matches exact brute-force global optimum");
  check(w_by_sess[3] >= 2, "shared-drafter cost lets trailing session keep drafting instead of starving to plain");

  // Two drafters of eight drafting times each: more pairs of the longest than are tried one by one, so the one batch is
  // found with the longest drafting time left out of the search, near the best one, and goes out in place of the
  // preferred rounds, which need two launches.
  std::vector<std::vector<RoundCandidate>> two_drafters;
  for (int i = 0; i < 4; ++i) {
    std::vector<RoundCandidate> s = {{{false, 0, 0, -1}, 1.0, round_ms[0], true, false}};
    for (const int drafter : {0, 1})
      for (const int width : {2, 5})
        s.push_back({{false, s.size(), width, drafter}, 1.0 + width * (0.55 + 0.1 * i),
                     cost.target_ms(width + 1) + width + drafter + 0.1 * i, true, false});
    s.back().preferred = true;
    two_drafters.push_back(s);
  }
  const auto capped = batches_of(cost, two_drafters);
  const double best = best_one_batch(cost, two_drafters), found = log_u(cost, two_drafters, capped);
  check(capped.size() == 1 && capped[0].items.size() == 4 && found <= best + 1e-9 && found >= best - 0.02,
        "two drafters of many drafting times: one batch, log U " + std::to_string(found) + " of " +
            std::to_string(best));

  // Non-batchable session (e.g. relaxed acceptance) runs solo without blocking the other 3 from sharing 1 batch.
  std::vector<std::vector<RoundCandidate>> mixed = {make_session(0.85), make_session(0.75), make_session(0.60),
                                                    make_session(0.80)};
  for (auto& c : mixed[1]) c.batchable = false;
  const auto mb = batches_of(cost, mixed);
  check(mb.size() == 2 &&
            ((mb[0].items.size() == 1 && mb[0].items[0].session == 1 && mb[1].items.size() == 3) ||
             (mb[1].items.size() == 1 && mb[1].items[0].session == 1 && mb[0].items.size() == 3)),
        "a non-batchable session runs solo without splitting the 3 batchable sessions");

  // Lookup session + 2 drafted sessions: lookup narrows from 15 to 7 or 3 so all 3 share 1 batch.
  std::vector<RoundCandidate> lk = {
      {{true, 0, 3, -1}, 1.0 + 0.75 * 3, 16.5, true, false},
      {{true, 1, 7, -1}, 1.0 + 0.75 * 7, 24.5, true, false},
      {{true, 2, 15, -1}, 1.0 + 0.75 * 15, 36.5, true, true},
  };
  std::vector<std::vector<RoundCandidate>> with_lk = {lk, make_session(0.75), make_session(0.65)};
  const auto lb = batches_of(cost, with_lk);
  int lk_rows = 0;
  for (const auto& item : lb[0].items) lk_rows += item.choice.width + 1;
  check(lb.size() == 1 && lb[0].items.size() == 3 && lk_rows <= FLYX_MAX_ROWS,
        "multi-width lookup narrows to share one batch with drafted sessions (" + std::to_string(lk_rows) + " rows)");

  // Eight sessions that prefer plain decoding at their own prices, a drafter's round of one draft to choose too
  // (RoundChooser::candidates): their preferred rounds share one batch of 8 rows, and the plan gives every
  // session whose draft is likely enough its second row; a draft rated too low leaves its session plain.
  auto plain_first = [&](double tokens) {
    return std::vector<RoundCandidate>{{{false, 0, 0, -1}, 1.0, round_ms[0], true, true},
                                       {{false, 1, 1, 0}, tokens, round_ms[1], true, false}};
  };
  std::vector<std::vector<RoundCandidate>> plains(8, plain_first(1.6));
  plains[7] = plain_first(1.05);
  const auto widened = batches_of(cost, plains);
  int widened_rows = 0, last_width = -1;
  for (const auto& item : widened[0].items) {
    widened_rows += item.choice.width + 1;
    if (item.session == 7) last_width = item.choice.width;
  }
  check(widened.size() == 1 && widened[0].items.size() == 8 && widened_rows == 15 && last_width == 0,
        "eight sessions preferring plain decoding: one batch, a draft each where it is likely enough (" +
            std::to_string(widened_rows) + " rows)");
  // Preferred rounds that share one batch are never trimmed, whatever the narrower ones are rated.
  std::vector<std::vector<RoundCandidate>> fits;
  for (int i = 0; i < 4; ++i) {
    std::vector<RoundCandidate> s = make_session(0.2);
    for (auto& c : s) c.preferred = c.choice.width == 3;
    fits.push_back(s);
  }
  const auto kept = batches_of(cost, fits);
  bool untrimmed = kept.size() == 1 && kept[0].items.size() == 4;
  for (const auto& item : kept[0].items) untrimmed = untrimmed && item.choice.width >= 3;
  check(untrimmed, "preferred rounds that fit one batch keep their rows");

  // Rounds that cannot share one batch are packed the widest first: three of 11 rows, each with one of 5.
  std::vector<std::vector<RoundCandidate>> apart;
  for (const int width : {4, 4, 4, 10, 10, 10}) apart.push_back({{{false, 0, width, 0}, 3.0, 40.0, true, true}});
  check(batches_of(cost, apart).size() == 3, "preferred rounds packed the widest first: 48 rows in three batches");

  // Eight sessions, three of them with a lookup round to take.  With lookup rounds alone to choose from, the three
  // and the five others' narrowest rounds are 17 rows: no batch holds them, and every session runs its preferred
  // round, the five drafting ones each alone.  With the controller's rounds behind the lookup rounds (what
  // a session's chooser offers) one batch takes all eight.
  auto session8 = [&](double p) {
    std::vector<RoundCandidate> out = make_session(p);
    for (auto& c : out) c.preferred = false;
    const RoundCandidate adaptive{{false, 6, 7, 0, true}, 4.0, 31.3, false, true};  // its adaptive round, alone
    out.insert(out.begin(), adaptive);
    return out;
  };
  std::vector<std::vector<RoundCandidate>> only_lk, with_others;
  for (int i = 0; i < 8; ++i) {
    if (i < 3) {
      only_lk.push_back(lk);
      std::vector<RoundCandidate> both = lk;
      for (RoundCandidate c : make_session(0.7)) {
        c.preferred = false;
        both.push_back(c);
      }
      with_others.push_back(both);
    } else {
      only_lk.push_back(session8(0.7));
      with_others.push_back(session8(0.7));
    }
  }
  const auto storm = batches_of(cost, only_lk);
  check(storm.size() > 3, "three lookup rounds and five drafting sessions, lookup rounds alone to choose from: " +
                              std::to_string(storm.size()) + " launches");
  const auto calm = batches_of(cost, with_others);
  int calm_rows = 0, calm_lookup = 0;
  for (const auto& item : calm[0].items) {
    calm_rows += item.choice.width + 1;
    calm_lookup += item.choice.lookup;
  }
  check(calm.size() == 1 && calm[0].items.size() == 8 && calm_rows <= FLYX_MAX_ROWS,
        "  with the controller's rounds to choose from too: one batch of the eight (" + std::to_string(calm_rows) +
            " rows, " + std::to_string(calm_lookup) + " lookup rounds)");
  // One of the sessions looks up.  The batch is planned without the lookup round first (the session by its other
  // candidates); the lookup round then takes the rows the others' rounds leave it, and no other session's round
  // changes for it.  Eight sessions whose drafts pay: their rounds fill the batch, and the lookup round is left
  // (RoundChooser::commit rests it).  Seven: it is taken only where the six others leave it its 4 rows.
  auto widths_of = [](const std::vector<ChosenBatch>& plan, size_t n, int* lookup_width, int* rows) {
    std::vector<int> w(n, -1);
    *lookup_width = -1;
    *rows = 0;
    for (const auto& item : plan[0].items) {
      w[item.session] = item.choice.width;
      *rows += item.choice.width + 1;
      if (item.choice.lookup) *lookup_width = item.choice.width;
    }
    return w;
  };
  auto no_lookup = [](std::vector<RoundCandidate> cands) {  // a session's candidates without its lookup rounds
    std::vector<RoundCandidate> out;
    for (const RoundCandidate& c : cands)
      if (!c.choice.lookup) out.push_back(c);
    return out;
  };
  for (const int n : {7, 8}) {
    std::vector<std::vector<RoundCandidate>> one_lk = {with_others[0]};
    for (int i = 1; i < n; ++i) one_lk.push_back(session8(0.9));
    std::vector<std::vector<RoundCandidate>> none_lk = one_lk;
    none_lk[0] = no_lookup(one_lk[0]);
    const auto held = batches_of(cost, one_lk), plain_plan = batches_of(cost, none_lk);
    int taken = -1, rows = 0, none = -1, rows_without = 0;
    const auto with = widths_of(held, size_t(n), &taken, &rows);
    const auto without = widths_of(plain_plan, size_t(n), &none, &rows_without);
    bool others_same = true, all_draft = true;
    int others_rows = 0;
    for (int i = 1; i < n; ++i) {
      others_same = others_same && with[size_t(i)] == without[size_t(i)];
      all_draft = all_draft && with[size_t(i)] >= 1;
      others_rows += without[size_t(i)] + 1;
    }
    const int left = FLYX_MAX_ROWS - others_rows;
    const double u = log_u(cost, one_lk, held), u_without = log_u(cost, one_lk, plain_plan);
    check(held.size() == 1 && int(held[0].items.size()) == n && plain_plan.size() == 1 && none < 0 &&
              rows <= FLYX_MAX_ROWS && all_draft && others_same && (taken < 0 || taken + 1 <= left) &&
              (taken >= 0 || with[0] == without[0]) && (n < 8 || taken < 0) && u >= u_without - 1e-9,
          "  one lookup round among " + std::to_string(n) + " sessions: " +
              (taken >= 0 ? "taken (" + std::to_string(taken) + " drafts)" : std::string("left")) + ", " +
              std::to_string(left) + " rows left to it, " + std::to_string(rows) + " rows in all, " +
              (others_same ? "the other sessions' rounds as without it" : "another session's round changed") +
              ", log U " + std::to_string(u) + " against " + std::to_string(u_without) + " without it");
  }
  // Four sessions, three of them drafts that seldom pay: the lookup round takes rows they leave, and each of the
  // three keeps the round the plan without the lookup round gives it, in one batch that scores better than that
  // plan.  With a host's turn that outweighs what the lookup round adds (the batch after it waits for the host), it
  // is left.
  {
    std::vector<std::vector<RoundCandidate>> four = {with_others[0]};
    for (int i = 1; i < 4; ++i) four.push_back(session8(0.35));
    std::vector<std::vector<RoundCandidate>> four_plain = four;
    four_plain[0] = no_lookup(four[0]);
    int none = 0, taken = 0, dear = 0, rows = 0, rows_without = 0, rows_dear = 0;
    const auto plan_without = batches_of(cost, four_plain), plan_with = batches_of(cost, four);
    const auto without = widths_of(plan_without, 4, &none, &rows_without);
    const auto with = widths_of(plan_with, 4, &taken, &rows);
    const double u = log_u(cost, four, plan_with), u_without = log_u(cost, four, plan_without);
    check(none < 0 && taken >= 3 && with[1] == without[1] && with[2] == without[2] && with[3] == without[3] &&
              rows <= FLYX_MAX_ROWS && rows > rows_without && plan_with.size() == 1 && u > u_without,
          "a lookup round in the rows the other sessions' rounds leave: " + std::to_string(taken) +
              " drafts beside rounds of " + std::to_string(with[1]) + ", " + std::to_string(with[2]) + " and " +
              std::to_string(with[3]) + " drafts, the three as without it (" + std::to_string(rows) +
              " rows), log U " + std::to_string(u) + " against " + std::to_string(u_without) + " without it");
    const auto turned = widths_of(batches_of(cost, four, 40.0), 4, &dear, &rows_dear);
    check(dear < 0 && turned == without &&
              log_u(cost, four, plan_with, 40.0) < log_u(cost, four, plan_without, 40.0),
          "  a host's turn that costs more than the lookup round adds: the lookup round is left");
  }
  // Every session has a lookup round to take (replies that copy their prompts): eight of them.  The plan without
  // lookup rounds fills the rows with the sessions' narrowest rounds, and a lookup round stands in for a session's
  // planned round only where it takes no more rows than the batch has left beside the others' rounds as planned:
  // within FLYX_MAX_ROWS rows the eight sessions' narrowest rounds fill the batch, and no lookup round goes out.
  {
    std::vector<RoundCandidate> copies = {  // lookup rounds whose drafts are nearly all accepted
        {{true, 0, 3, -1}, 1.0 + 0.95 * 3, 16.5, true, false},
        {{true, 1, 7, -1}, 1.0 + 0.95 * 7, 24.5, true, false},
        {{true, 2, 15, -1}, 1.0 + 0.95 * 15, 36.5, true, true},
    };
    for (RoundCandidate c : make_session(0.9)) {
      c.preferred = false;
      copies.push_back(c);
    }
    std::vector<std::vector<RoundCandidate>> copying(8, copies);
    int lookups16 = 0, rows16 = 0;
    const auto full = batches_of(cost, copying);
    for (const auto& item : full[0].items) {
      lookups16 += item.choice.lookup;
      rows16 += item.choice.width + 1;
    }
    check(full.size() == 1 && full[0].items.size() == 8 && rows16 <= FLYX_MAX_ROWS && lookups16 == 0,
          "  within FLYX_MAX_ROWS rows the eight sessions' rounds fill the batch: " + std::to_string(lookups16) +
              " lookup rounds (" + std::to_string(rows16) + " rows)");
  }
}

// Drawn sessions against every one batch there is: the others' rounds first, then lookup rounds in the rows those
// leave, for every count of rows those with the most tokens; that batch or the preferred rounds, whichever is worth
// more.  The planner's search goes by tangents of a batch's time, and passes the best by once in several thousand.
void test_drawn_batches() {
  BatchCostModel cost;
  cost.build({0, 1, 2, 3, 4, 5, 7}, {-1, 0, 0, 0, 0, 0, 0}, {14.0, 15.6, 17.7, 19.3, 22.8, 25.6, 31.3}, {3, 7, 15},
             {16.5, 24.5, 36.5});
  Draw d(20271);
  int worse = 0, wrong = 0, one_batch = 0, looked_up = 0, preferred = 0, split = 0;
  for (int n = 0; n < 3000; ++n) {
    const double turn_ms = d.one_in(3) ? 0.0 : d.in(0.5, 10.0);
    std::vector<std::vector<RoundCandidate>> sessions(size_t(d.pick(2, 4))), alone;
    for (auto& s : sessions) {
      for (int k = d.pick(1, 5); k > 0; --k) {
        const bool lookup = !s.empty() && d.one_in(3);  // its chooser's round is offered too
        const int width = lookup ? 4 * d.pick(1, 3) - 1 : d.pick(0, 7);
        const double tokens = 1.0 + width * d.in(0.0, 1.0);
        s.push_back({{lookup, s.size(), width, lookup || width == 0 ? -1 : d.pick(0, 1)}, tokens,
                     cost.target_ms(width + 1) + (lookup || width == 0 ? 0.0 : d.in(0.0, 12.0)),
                     s.empty() || !d.one_in(8), false});
      }
      RoundCandidate& p = s[size_t(d.pick(0, int(s.size()) - 1))];
      p.preferred = true;
      alone.push_back({p});
    }
    const size_t m = sessions.size();
    const std::vector<ChosenBatch> apart = batches_of(cost, alone, turn_ms);  // the preferred rounds, packed
    bool lookup_apart = false;
    for (const auto& s : alone) lookup_apart |= apart.size() > 1 && s[0].batchable && s[0].choice.lookup;

    // Every one batch of rounds `may` lets each session take, by its log U and its log tokens.
    const auto each = [&](const auto& may, const auto& offer) {
      ChosenBatch at;
      const auto take = [&](const auto& self, size_t i, int rows, double log_e) -> void {
        if (i == m) return offer(at, rows, log_e);
        for (const RoundCandidate& c : sessions[i]) {
          const int with = rows + c.choice.width + 1;
          if (!c.batchable || with > FLYX_MAX_ROWS || !may(i, c)) continue;
          at.items.push_back({i, c.choice, 0});
          self(self, i + 1, with, log_e + std::log(c.expected_tokens));
          at.items.pop_back();
        }
      };
      take(take, 0, 0, 0.0);
    };
    ChosenBatch one;
    double u_one = -std::numeric_limits<double>::infinity();
    const auto better = [&](const ChosenBatch& at) {
      if (const double u = log_u(cost, sessions, {at}, turn_ms); u > u_one) u_one = u, one = at;
    };
    each(
        [&](size_t i, const RoundCandidate& c) {
          const RoundChoice& p = alone[i][0].choice;
          return !c.choice.lookup && (apart.size() > 1 || p.lookup || c.choice.width >= p.width);
        },
        [&](const ChosenBatch& at, int, double) { better(at); });
    if (!one.items.empty()) {
      // Lookup rounds in place of these: of each count of rows the batch with the most tokens.
      std::vector<std::pair<double, ChosenBatch>> most(FLYX_MAX_ROWS + 1);
      each(
          [&, first = one](size_t i, const RoundCandidate& c) {
            return c.choice.index == first.items[i].choice.index || c.choice.lookup;
          },
          [&, first = one](const ChosenBatch& at, int rows, double log_e) {
            bool looks = false;
            for (size_t i = 0; i < m; ++i) looks |= at.items[i].choice.index != first.items[i].choice.index;
            auto& held = most[size_t(rows)];
            if (looks && (held.second.items.empty() || log_e > held.first)) held = {log_e, at};
          });
      for (const auto& [log_e, at] : most)
        if (!at.items.empty()) better(at);
    }

    const double u_apart = log_u(cost, sessions, apart, turn_ms);
    const bool joined = !one.items.empty() && (lookup_apart || u_one > u_apart + 1e-6);
    const std::vector<ChosenBatch> want = joined ? std::vector<ChosenBatch>{one} : apart;
    const std::vector<ChosenBatch> got = batches_of(cost, sessions, turn_ms);
    bool same = got.size() == want.size();
    for (size_t b = 0; same && b < want.size(); ++b) {
      int rows = 0;
      for (const ChosenRound& r : got[b].items) rows += r.choice.width + 1;
      for (const ChosenRound& r : got[b].items)
        same &= r.room == (got[b].items.size() < 2 ? FLYX_MAX_WIDE_ROWS : FLYX_MAX_ROWS - rows + r.choice.width + 1);
    }
    const double gap = log_u(cost, sessions, want, turn_ms) - log_u(cost, sessions, got, turn_ms);
    worse += same && gap > 1e-9;
    wrong += !same || gap < -1e-9 || gap > 0.1;
    one_batch += joined, preferred += !joined, split += want.size() > 1;
    for (const ChosenRound& r : want[0].items) looked_up += joined && r.choice.lookup;
  }
  check(wrong == 0 && worse <= 3 && one_batch > 300 && preferred > 300 && split > 300 && looked_up > 100,
        "drawn sessions: " + std::to_string(wrong) + " plans unlike the best one batch and the preferred rounds, " +
            std::to_string(worse) + " a little worse (" +
            std::to_string(one_batch) + " one batch, " + std::to_string(looked_up) + " lookup rounds in it, " +
            std::to_string(preferred) + " the preferred rounds, " + std::to_string(split) + " several launches)");
}

// Plans that tie to the bit (one round's tokens and no drafting time in every sum): the first found goes out.
void test_batch_ties() {
  const auto round = [](bool lookup, int width, double tokens, bool preferred) {
    return RoundCandidate{{lookup, 0, width, -1}, tokens, 10.0, true, preferred};
  };
  const auto widths = [](const std::vector<ChosenBatch>& plan) {
    std::vector<int> w;
    for (const ChosenBatch& batch : plan)
      for (const ChosenRound& r : batch.items) w.push_back(r.choice.width);
    return w;
  };
  // One wide round of the two pays, not both.
  BatchCostModel one_wide;
  one_wide.build({0}, {-1}, {10.0}, {4, 7}, {10.5, 40.0});
  const std::vector<RoundCandidate> drafts = {round(false, 0, 1.0, true), round(false, 3, 2.0, false)};
  check(widths(batches_of(one_wide, {drafts, drafts})) == std::vector<int>{3, 0},
        "equal sessions, the narrow round first: the first session has the wide one");
  check(widths(batches_of(one_wide, {{drafts[1], drafts[0]}, {drafts[1], drafts[0]}})) == std::vector<int>{0, 3},
        "equal sessions, the wide round first: the last session has it");
  const std::vector<RoundCandidate> copies = {round(false, 0, 1.0, true), round(true, 3, 2.0, false)};
  check(widths(batches_of(one_wide, {copies, copies})) == std::vector<int>{3, 0},
        "equal sessions, the lookup round last: the first session looks up");
  check(widths(batches_of(one_wide, {{copies[1], copies[0]}, {copies[1], copies[0]}})) == std::vector<int>{0, 3},
        "equal sessions, the lookup round first: the last session looks up");

  // The preferred rounds take two batches from here on, so the one batch goes out.
  const RoundCandidate broad = round(false, 8, 1.0, true);
  // More rows for the same time and tokens are not taken.
  BatchCostModel flat;
  flat.build({0}, {-1}, {10.0}, {7}, {10.0});
  const std::vector<RoundCandidate> idle = {broad, round(false, 3, 1.0, false), round(false, 0, 1.0, false)};
  const std::vector<RoundCandidate> idle_copy = {broad, round(true, 3, 1.0, false), round(false, 0, 1.0, false)};
  check(widths(batches_of(flat, {idle, idle})) == std::vector<int>{0, 0}, "rows that add nothing: the narrow rounds");
  check(widths(batches_of(flat, {idle_copy, idle_copy})) == std::vector<int>{0, 0},
        "a lookup round that adds nothing is left");

  // An option of two rounds: the first of them.
  std::vector<RoundCandidate> twice = {broad, round(false, 1, 2.0, false), round(false, 1, 2.0, false)};
  for (size_t i = 0; i < twice.size(); ++i) twice[i].choice.index = i;
  const auto plan = batches_of(one_wide, {twice, twice});
  check(plan.size() == 1 && plan[0].items.size() == 2 && plan[0].items[0].choice.index == 1 &&
            plan[0].items[1].choice.index == 1,
        "an option twice: the first");
}

// A batch's price: the priors where the timings leave it open, each other session's own work, drafters shared.
void test_batch_costs() {
  const auto near = [](double a, double b) { return std::abs(a - b) <= 1e-12; };
  BatchCostModel none;
  none.build({}, {}, {}, {}, {});
  check(none.target_ms(opaque(1)) == 1.0 && none.target_ms(opaque(16)) == 1.75, "no timings: 0.05 of a round a row");
  check(near(none.target_ms(opaque(4)), 1.15) && near(none.batch_ms(opaque(4), opaque(3), opaque(0.5)), 1.85),
        "no timings: four rows of three sessions, a tenth of a one-row round for each past the first");

  // Lookup rounds timed out of order: of two timings of one width the least, and no fewer rows' time for more rows.
  BatchCostModel noisy;
  noisy.build({0}, {-1}, {20.0}, {7, 7, 15}, {30.0, 25.0, 18.0});
  check(noisy.target_ms(opaque(8)) == 25.0 && noisy.target_ms(opaque(12)) == 25.0 &&
            noisy.target_ms(opaque(16)) == 25.0,
        "a width timed twice, and more rows timed faster than fewer: 25 ms from 8 rows to 16");

  // The rows between two knots, and where one knot leaves the slope to the drafted rounds: half of the least of
  // theirs, no more than 0.15 of the knot.
  BatchCostModel drafted, steep;
  drafted.build({0, 1, 3}, {-1, 0, 0}, {10.0, 11.0, 12.4}, {}, {});
  steep.build({0, 1}, {-1, 0}, {10.0, 18.0}, {}, {});
  check(near(drafted.target_ms(opaque(16)), 10.0 + 0.4 * 15) && near(steep.target_ms(opaque(16)), 10.0 + 1.5 * 15),
        "one knot: a row at half of what a draft adds, 0.15 of the knot at most");

  // The sessions' own work is (share * a one-row round) * the sessions past the first: 60.052 ms rounded so, one bit
  // above share * (a one-row round * the sessions).
  BatchCostModel two;
  two.build({0}, {-1}, {27.33}, {15}, {40.81});
  const double ms = two.batch_ms(opaque(7), opaque(11), opaque(0.0));
  check(std::bit_cast<uint64_t>(ms) == std::bit_cast<uint64_t>(0x1.e06a7ef9db22ep+5),
        "eleven sessions of seven rows: " + std::to_string(ms) + " ms to the bit");

  BatchCostModel plain;
  plain.build({0}, {-1}, {10.0}, {}, {});  // 10 ms at one row, 17.5 at 16: 11.5 at four
  const BatchOption a{.width = 3, .drafter = 0, .solo_ms = opaque(15.5)};
  const BatchOption b{.width = 3, .drafter = 0, .solo_ms = opaque(13.5)};
  const BatchOption lookup{.lookup = true, .width = 3, .drafter = 0, .solo_ms = opaque(15.5)};
  const BatchOption undrafted{.width = 3, .solo_ms = opaque(15.5)};
  check(near(plain.draft_ms(a), 4.0) && near(plain.draft_ms(b), 2.0) && near(plain.shared_draft_ms({&a, &b}), 4.3),
        "a drafter shared: the longest drafting time and 0.15 of the others'");
  check(plain.draft_ms(lookup) == 0.0 && plain.draft_ms(undrafted) == 0.0, "no drafter runs: no drafting time");
}

// HostTurn: the host's own part from the first round read to a launch with none in flight behind it, a moving
// average; a launch with rounds in flight, or after a wait of a round of one row or more, or with no round read
// since the last (a session alone), teaches nothing; a round's end is seen half the scheduler's sleep after it.
void test_host_turn() {
  const auto same_ms = [](double a, double b) { return std::abs(a - b) < 1e-9; };
  HostTurn t;
  bool ok = t.ms() == 0.0;
  t.slept(0.2);
  ok = ok && same_ms(t.ms(), HostTurn::kSeenInSleep * 0.2);
  t.read(10.0);
  t.read(11.0);  // not the first since the launch
  t.launched(12.0, true, 5.0);
  ok = ok && same_ms(t.ms(), 2.0 + HostTurn::kSeenInSleep * 0.2);
  t.read(20.0);
  t.launched(30.0, true, 5.0);  // a pause, no turn
  t.read(40.0);
  t.launched(41.0, false, 5.0);  // rounds in flight behind it
  t.read(50.0);
  t.forget_read();  // a session ran alone
  t.launched(51.0, true, 5.0);
  ok = ok && same_ms(t.ms(), 2.0 + HostTurn::kSeenInSleep * 0.2);
  t.read(60.0);
  t.launched(63.0, true, 5.0);
  t.slept(0.4);
  const double host = HostTurn::kKeep * 2.0 + HostTurn::kTake * 3.0;
  const double sleep = HostTurn::kKeep * 0.2 + HostTurn::kTake * 0.4;
  ok = ok && same_ms(t.ms(), host + HostTurn::kSeenInSleep * sleep);
  check(ok, "HostTurn: the host's part of a launch with none in flight behind it and half the sleep (" +
                std::to_string(t.ms()) + " ms)");
}

// A turn's facts, scripted: when it and the last one began, when each step ends, and what ends the steps.
struct StepsScript {
  double begun = 0.0, last = 0.0;
  bool every_reply_begun = true;
  std::vector<double> ends;  // the clock after each step
  int refused_at = -1;       // the call of prepare_next that has no step left (-1: none)
  int ready_after = -1;      // the step after which a device is ready (-1: none)
};
struct StepsRun {
  int prepares = 0, reads = 0, steps = 0;
};
// The scripted world the steps run in.
struct StepsWorld {
  const StepsScript& script;
  StepsRun ran;
  double now_ms() {
    const int i = ran.reads++;
    return i == 0 ? script.begun : script.ends[std::min(size_t(i - 1), script.ends.size() - 1)];
  }
  bool prepare_next() {
    const int i = ran.prepares++;
    if (i == script.refused_at || i >= int(script.ends.size())) return false;
    ++ran.steps;
    return true;
  }
  bool device_ready() { return ran.steps - 1 == script.ready_after; }
};
// The scheduler's composition of the planner's two members.
StepsRun planned_steps(const StepsScript& script) {
  const UnifiedPlanner planner;
  StepsWorld w{script, {}};
  HostSteps steps = planner.host_steps_beside_rounds(
      {.begun_ms = w.now_ms(), .last_turn_ms = script.last, .every_reply_begun = script.every_reply_begun});
  while (steps.another && w.prepare_next()) {
    const bool ready = w.device_ready();
    planner.host_step_ended(&steps, ready, w.now_ms());
  }
  return w.ran;
}
void test_host_steps() {
  const std::vector<double> threes = {103, 106, 109, 112, 115, 118};
  const auto steps = [](const StepsScript& s) { return planned_steps(s).steps; };
  check(steps({.begun = 100, .ends = threes}) == 1, "host steps: one where no turn went before");
  check(steps({.begun = 100, .last = 90, .ends = threes}) == 3, "host steps: while one as long ends before the round");
  check(steps({.begun = 100, .last = 90, .ends = {105, 110, 115}}) == 1,
        "host steps: none that ends as the round does");
  check(steps({.begun = 100, .last = 90, .ends = threes, .ready_after = 1}) == 2,
        "host steps: none past a ready device");
  const StepsRun gated = planned_steps({.begun = 100, .last = 90, .every_reply_begun = false, .ends = threes});
  check(gated.steps == 0 && gated.prepares == 0, "host steps: none before every reply has begun");
  const StepsRun refused = planned_steps({.begun = 100, .last = 90, .ends = threes, .refused_at = 1});
  check(refused.steps == 1 && refused.prepares == 2, "host steps: none where there is no step left");

  // The next step's end is rounded before the turn's begin is taken from it: across a power of two another order of
  // the sums decides otherwise, either way.
  const UnifiedPlanner planner;
  const auto another = [&planner](double begun, double last, double ended) {
    HostSteps s = planner.host_steps_beside_rounds(
        {.begun_ms = opaque(begun), .last_turn_ms = opaque(last), .every_reply_begun = true});
    planner.host_step_ended(&s, false, opaque(ended));
    return s.another;
  };
  check(!another(0x1.fffffed6ffb6dp+23, 0x1.fffffd8df8e36p+23, 0x1.ffffff7b83208p+23),
        "host steps: a step that ends with the round, rounded up");
  check(another(0x1.ffffffb56c833p+23, 0x1.fffff6d0aa029p+23, 0x1.00000213e6e1cp+24),
        "host steps: a step that ends with the round, rounded down");
}

}  // namespace

int main() {
  test_batch_cases();
  test_drawn_batches();
  test_batch_ties();
  test_batch_costs();
  test_host_turn();
  test_host_steps();
  return flyx::test::finish("unified_planner_batches_test");
}
