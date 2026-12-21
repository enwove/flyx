// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/speculation/batch_schedule.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "flyx/backend_abi.h"

namespace flyx {

namespace {

constexpr double kMinMs = 1e-6;
constexpr double kNegInf = -std::numeric_limits<double>::infinity();

const RoundCandidate& preferred_of(const std::vector<RoundCandidate>& cands) {
  for (const auto& c : cands)
    if (c.preferred) return c;
  return cands.front();
}

int rows_of(const RoundChoice& c) { return c.width + 1; }
double log_tokens(const RoundCandidate& c) { return std::log(std::max(1.0, c.expected_tokens)); }

// A round that may share a batch: its candidate says so, and it has a round's FLYX_MAX_ROWS rows at most (a batch
// holds more in all where plan_batches' max_rows says so, never in one session's round).
bool shares(const RoundCandidate& c) { return c.batchable && rows_of(c.choice) <= FLYX_MAX_ROWS; }

}  // namespace

void BatchCostModel::build(const std::vector<int>& widths, const std::vector<int>& drafters,
                           const std::vector<double>& round_ms, const std::vector<int>& lookup_widths,
                           const std::vector<double>& lookup_ms) {
  knots_.clear();
  double plain_ms = 0.0;
  for (size_t i = 0; i < widths.size() && i < drafters.size() && i < round_ms.size(); ++i)
    if (drafters[i] < 0 && widths[i] == 0 && round_ms[i] > 0.0) {
      plain_ms = round_ms[i];
      knots_.push_back({1, plain_ms});
      break;
    }
  if (lookup_ms.size() == lookup_widths.size()) {
    for (size_t k = 0; k < lookup_widths.size(); ++k)
      if (lookup_widths[k] >= 0 && lookup_ms[k] > 0.0) knots_.push_back({lookup_widths[k] + 1, lookup_ms[k]});
  }
  std::sort(knots_.begin(), knots_.end(), [](const Knot& a, const Knot& b) {
    return a.rows != b.rows ? a.rows < b.rows : a.ms < b.ms;
  });
  // Deduplicate equal row counts (keeping the smallest measured cost).
  std::vector<Knot> uniq;
  for (const Knot& k : knots_)
    if (uniq.empty() || uniq.back().rows != k.rows) uniq.push_back(k);
  knots_ = std::move(uniq);

  // Fallback when lookup timings are unavailable (e.g. --no-lookup or pinned width).
  if (knots_.empty()) {
    double base = 1.0;
    for (double m : round_ms)
      if (m > 0.0) base = (base == 1.0) ? m : std::min(base, m);
    knots_.push_back({1, base});
    knots_.push_back({FLYX_MAX_ROWS, base * (1.0 + 0.05 * (FLYX_MAX_ROWS - 1))});
  } else if (knots_.size() == 1) {
    const double base = knots_[0].ms;
    double slope = 0.0;
    bool have_slope = false;
    for (size_t i = 0; i < widths.size() && i < round_ms.size(); ++i)
      if (widths[i] > 0 && round_ms[i] > base) {
        // Half the drafted per-width delta is a conservative target-row slope estimate
        // (the rest belongs to drafting).
        const double s = 0.5 * (round_ms[i] - base) / widths[i];
        slope = have_slope ? std::min(slope, s) : s;
        have_slope = true;
      }
    if (!have_slope) slope = 0.05 * base;
    slope = std::min(slope, 0.15 * base);
    knots_.push_back({FLYX_MAX_ROWS, base + slope * (FLYX_MAX_ROWS - knots_[0].rows)});
  }

  // Enforce non-decreasing target time with row count (guards against calibration noise on tiny models).
  for (size_t i = 1; i < knots_.size(); ++i)
    if (knots_[i].ms < knots_[i - 1].ms) knots_[i].ms = knots_[i - 1].ms;
}

double BatchCostModel::target_ms(int rows) const {
  if (knots_.empty()) return 1.0;
  if (rows <= knots_.front().rows || knots_.size() == 1) return std::max(kMinMs, knots_.front().ms);
  for (size_t i = 1; i < knots_.size(); ++i) {
    if (rows <= knots_[i].rows) {
      const Knot& a = knots_[i - 1];
      const Knot& b = knots_[i];
      const double t = static_cast<double>(rows - a.rows) / static_cast<double>(b.rows - a.rows);
      return std::max(kMinMs, a.ms + t * (b.ms - a.ms));
    }
  }
  const Knot& a = knots_[knots_.size() - 2];
  const Knot& b = knots_.back();
  const double slope = (b.ms - a.ms) / static_cast<double>(b.rows - a.rows);
  return std::max(kMinMs, b.ms + slope * static_cast<double>(rows - b.rows));
}

double BatchCostModel::batch_ms(int rows, int n_sessions, double draft_ms) const {
  // target_ms() includes one session's per-sequence mixers (GDN/attention/commit); each additional
  // session sharing the batch runs its own mixers (~10% of a 1-row pass).
  const double extra_sessions = n_sessions > 1 ? 0.10 * target_ms(1) * static_cast<double>(n_sessions - 1) : 0.0;
  return std::max(kMinMs, target_ms(rows) + extra_sessions + draft_ms);
}

double BatchCostModel::draft_ms(const RoundCandidate& c) const {
  if (c.choice.lookup || c.choice.drafter < 0) return 0.0;
  return std::max(0.0, c.solo_ms - target_ms(c.choice.width + 1));
}

double BatchCostModel::shared_draft_ms(const std::vector<const RoundCandidate*>& items) const {
  struct DrafterAgg {
    int drafter = -1;
    double max_ms = 0.0;
    double sum_ms = 0.0;
  };
  DrafterAgg agg[FLYX_MAX_ROWS];
  int n_agg = 0;
  double overflow = 0.0;
  for (const RoundCandidate* c : items) {
    if (!c) continue;
    const double g = draft_ms(*c);
    if (g <= 0.0) continue;
    const int d = c->choice.drafter;
    int slot = -1;
    for (int k = 0; k < n_agg; ++k)
      if (agg[k].drafter == d) {
        slot = k;
        break;
      }
    if (slot >= 0) {
      agg[slot].max_ms = std::max(agg[slot].max_ms, g);
      agg[slot].sum_ms += g;
    } else if (n_agg < FLYX_MAX_ROWS) {
      agg[n_agg++] = {d, g, g};
    } else {
      overflow += g;
    }
  }
  double total = overflow;
  for (int k = 0; k < n_agg; ++k) total += agg[k].max_ms + kSharedDraftShare * (agg[k].sum_ms - agg[k].max_ms);
  return total;
}

void HostTurn::launched(double now_ms, bool alone, double longest_ms) {
  const double waited = now_ms - first_read_ms_;
  if (alone && first_read_ms_ > 0 && waited < longest_ms) host_ms_ = average(host_ms_, waited);
  first_read_ms_ = 0;
}

namespace {

// The sessions planned together, each with a round that may share a batch: session i's candidates are sessions[at[i]].
struct Joint {
  const BatchCostModel& cost;
  const std::vector<std::vector<RoundCandidate>>& sessions;
  int max_rows;  // a batch's rows in all (plan_batches')
  std::vector<size_t> at;
  size_t size() const { return at.size(); }
  const std::vector<RoundCandidate>& cands(size_t i) const { return sessions[at[i]]; }
};

// Plan A: each session's preferred round, First-Fit Decreasing packed into batches of at most max_rows rows and
// FLYX_MAX_ROWS sessions (a round that may not share a batch goes out alone).
struct PreferredPlan {
  std::vector<ScheduledBatch> batches;
  double score = 0.0;   // log U
  bool lookup = false;  // a lookup round that may share a batch is among the preferred rounds
};

// Plan B: one batch of every session's round.
struct OneBatch {
  bool found = false;
  double score = kNegInf;    // log U
  std::vector<size_t> pick;  // per session: its candidate
};

// Objective: proportional fairness, log U = (1/m) sum log(E_i) - log(T_total), i.e. geometric mean of every session's
// expected tokens per millisecond.  Equals E/T for solo and identical sessions, and trims low-marginal-return tail
// drafts without starving lower-acceptance sessions.  A launch that holds a lookup round costs the host's turn too
// (BatchCostModel::turn_ms).
PreferredPlan plan_preferred(const Joint& joint) {
  const BatchCostModel& cost = joint.cost;
  const double inv_m = 1.0 / static_cast<double>(joint.size());
  PreferredPlan plan;
  double log_e = 0.0, ms = 0.0;
  struct FfdItem {
    size_t session;
    const RoundCandidate* cand;
    int rows;
  };
  std::vector<FfdItem> ffd;
  ffd.reserve(joint.size());
  for (size_t s : joint.at) {
    const RoundCandidate& p = preferred_of(joint.sessions[s]);
    log_e += log_tokens(p);
    if (!shares(p)) {
      ms += std::max(kMinMs, p.solo_ms);
      if (p.choice.lookup) ms += cost.turn_ms();
      plan.batches.push_back({{{s, p.choice}}});
    } else {
      ffd.push_back({s, &p, rows_of(p.choice)});
      plan.lookup = plan.lookup || p.choice.lookup;
    }
  }
  std::stable_sort(ffd.begin(), ffd.end(), [](const FfdItem& a, const FfdItem& b) { return a.rows > b.rows; });
  struct Bin {
    std::vector<ScheduledRound> items;
    std::vector<const RoundCandidate*> cands;
    int rows = 0;
    bool lookup = false;
  };
  std::vector<Bin> bins;
  for (const FfdItem& item : ffd) {
    size_t placed = bins.size();
    for (size_t b = 0; b < bins.size(); ++b) {
      if (bins[b].rows + item.rows <= joint.max_rows && bins[b].items.size() < size_t(FLYX_MAX_ROWS)) {
        placed = b;
        break;
      }
    }
    if (placed == bins.size()) bins.push_back({});
    bins[placed].items.push_back({item.session, item.cand->choice});
    bins[placed].cands.push_back(item.cand);
    bins[placed].rows += item.rows;
    bins[placed].lookup = bins[placed].lookup || item.cand->choice.lookup;
  }
  for (auto& bin : bins) {
    const double draft = cost.shared_draft_ms(bin.cands);
    ms += cost.batch_ms(bin.rows, static_cast<int>(bin.items.size()), draft) + (bin.lookup ? cost.turn_ms() : 0.0);
    plan.batches.push_back({std::move(bin.items)});
  }
  plan.score = inv_m * log_e - std::log(std::max(kMinMs, ms));
  return plan;
}

// Plan B's first stage, the others first: the one batch with the best log U, by an exact cap-enumerated
// tangent-linearized DP.  Under shared_draft_ms, each drafter d pays (1 - alpha) * max_d + alpha * sum_d.  Enumerating
// the small set of distinct max_d caps turns the remaining objective into an exact separable additive DP
//   sum_i ((1/m) log(E_i) - alpha * draft_i / T_ref) - (target_ms(R) + (1 - alpha) * cap) / T_ref
// over total rows R in 1..max_rows; every reachable R is scored on the exact non-linear log U.  A session in
// `later` is planned by its rounds other than lookup rounds; a session whose rounds that may share a batch are all
// lookup rounds, by those.  No session takes fewer rows than its least_rows.
OneBatch plan_others_first(const Joint& joint, const std::vector<int>& least_rows, const std::vector<char>& later) {
  const BatchCostModel& cost = joint.cost;
  const size_t m = joint.size();
  const int max_rows = joint.max_rows;
  const double inv_m = 1.0 / static_cast<double>(m);
  OneBatch one;
  one.pick.assign(m, 0);

  // Each candidate's log of its expected tokens and its drafter's time, once: every cap, iteration and row count below
  // reads them.
  struct Priced {
    double log_e, draft_ms;
  };
  std::vector<std::vector<Priced>> priced(m);
  for (size_t i = 0; i < m; ++i) {
    const auto& cands = joint.cands(i);
    priced[i].reserve(cands.size());
    for (const RoundCandidate& c : cands) priced[i].push_back({log_tokens(c), cost.draft_ms(c)});
  }

  // Collect active drafters and their distinct candidate draft_ms values (including 0.0).
  struct DrafterCaps {
    int drafter = -1;
    std::vector<double> caps;
  };
  std::vector<DrafterCaps> drafter_caps;
  for (size_t i = 0; i < m; ++i) {
    const auto& cands = joint.cands(i);
    for (size_t k = 0; k < cands.size(); ++k) {
      const RoundCandidate& c = cands[k];
      if (!shares(c) || c.choice.drafter < 0) continue;
      const double g = priced[i][k].draft_ms;
      if (g <= 0.0) continue;
      auto it = std::find_if(drafter_caps.begin(), drafter_caps.end(),
                             [&](const DrafterCaps& dc) { return dc.drafter == c.choice.drafter; });
      if (it == drafter_caps.end()) {
        drafter_caps.push_back({c.choice.drafter, {0.0, g}});
      } else {
        it->caps.push_back(g);
      }
    }
  }
  size_t total_combos = 1;
  for (auto& dc : drafter_caps) {
    std::sort(dc.caps.begin(), dc.caps.end());
    dc.caps.erase(std::unique(dc.caps.begin(), dc.caps.end(),
                              [](double a, double b) { return std::abs(a - b) <= 1e-9; }),
                  dc.caps.end());
    total_combos = total_combos <= 64 ? total_combos * dc.caps.size() : 65;
  }
  std::vector<std::vector<double>> cap_combos;
  if (drafter_caps.empty()) {
    cap_combos.push_back({});
  } else if (total_combos <= 64) {
    cap_combos.push_back({});
    for (const auto& dc : drafter_caps) {
      std::vector<std::vector<double>> next;
      next.reserve(cap_combos.size() * dc.caps.size());
      for (const auto& prefix : cap_combos)
        for (double v : dc.caps) {
          next.push_back(prefix);
          next.back().push_back(v);
        }
      cap_combos = std::move(next);
    }
  } else {
    cap_combos.emplace_back(drafter_caps.size(), std::numeric_limits<double>::infinity());
  }

  std::vector<std::array<double, FLYX_MAX_WIDE_ROWS + 1>> dp(m + 1);
  std::vector<std::array<int, FLYX_MAX_WIDE_ROWS + 1>> pick(m + 1);
  std::vector<size_t> cur_pick(m, 0);
  std::vector<const RoundCandidate*> picked(m, nullptr);

  for (const auto& caps : cap_combos) {
    auto allowed = [&](size_t i, size_t k) {
      const RoundCandidate& c = joint.cands(i)[k];
      if (!shares(c) || (c.choice.lookup && later[i])) return false;
      const int rc = rows_of(c.choice);
      if (rc <= 0 || rc < least_rows[i]) return false;
      if (c.choice.drafter < 0) return true;
      const double g = priced[i][k].draft_ms;
      if (g <= 0.0) return true;
      for (size_t d = 0; d < drafter_caps.size(); ++d)
        if (drafter_caps[d].drafter == c.choice.drafter) return g <= caps[d] + 1e-9;
      return true;
    };

    // Each session's narrowest allowed round (of equally narrow ones the likeliest): the first T_ref.
    int min_rows_sum = 0;
    double init_log_e = 0.0;
    std::vector<size_t> min_pick(m, 0);
    bool feasible = true;
    for (size_t i = 0; i < m; ++i) {
      const auto& cands = joint.cands(i);
      size_t best_k = cands.size();
      int min_r = FLYX_MAX_ROWS + 1;
      for (size_t k = 0; k < cands.size(); ++k) {
        if (!allowed(i, k)) continue;
        const int r = rows_of(cands[k].choice);
        if (r < min_r || (r == min_r && cands[k].expected_tokens > cands[best_k].expected_tokens)) {
          min_r = r;
          best_k = k;
        }
      }
      if (best_k == cands.size()) {
        feasible = false;
        break;
      }
      min_rows_sum += min_r;
      min_pick[i] = best_k;
      picked[i] = &cands[best_k];
      init_log_e += priced[i][best_k].log_e;
    }
    if (!feasible || min_rows_sum > max_rows) continue;

    double t_ref = cost.batch_ms(min_rows_sum, static_cast<int>(m), cost.shared_draft_ms(picked));
    const double init_u = inv_m * init_log_e - std::log(t_ref);
    if (!one.found || init_u > one.score) {
      one.found = true;
      one.score = init_u;
      one.pick = min_pick;
    }

    for (int iter = 0; iter < 6; ++iter) {
      const double inv_t = 1.0 / t_ref;
      for (size_t i = 0; i <= m; ++i) {
        dp[i].fill(kNegInf);
        pick[i].fill(-1);
      }
      dp[0][0] = 0.0;
      for (size_t i = 0; i < m; ++i) {
        const auto& cands = joint.cands(i);
        for (size_t k = 0; k < cands.size(); ++k) {
          if (!allowed(i, k)) continue;
          const int rc = rows_of(cands[k].choice);
          const double val =
              inv_m * priced[i][k].log_e - inv_t * (BatchCostModel::kSharedDraftShare * priced[i][k].draft_ms);
          for (int r = 0; r + rc <= max_rows; ++r) {
            if (dp[i][size_t(r)] == kNegInf) continue;
            const double cand_val = dp[i][size_t(r)] + val;
            if (cand_val > dp[i + 1][size_t(r + rc)]) {
              dp[i + 1][size_t(r + rc)] = cand_val;
              pick[i + 1][size_t(r + rc)] = static_cast<int>(k);
            }
          }
        }
      }

      double iter_best = kNegInf;
      double iter_t = t_ref;
      for (int R = min_rows_sum; R <= max_rows; ++R) {
        if (dp[m][size_t(R)] == kNegInf) continue;
        int r = R;
        double sum_log_e = 0.0;
        for (size_t i = m; i-- > 0;) {
          const size_t k = static_cast<size_t>(pick[i + 1][size_t(r)]);
          cur_pick[i] = k;
          const RoundCandidate& c = joint.cands(i)[k];
          picked[i] = &c;
          sum_log_e += priced[i][k].log_e;
          r -= rows_of(c.choice);
        }
        const double t = cost.batch_ms(R, static_cast<int>(m), cost.shared_draft_ms(picked));
        const double u = inv_m * sum_log_e - std::log(t);
        if (u > iter_best) {
          iter_best = u;
          iter_t = t;
        }
        if (u > one.score) {
          one.score = u;
          one.pick = cur_pick;
        }
      }
      if (std::abs(iter_t - t_ref) <= 1e-6 * t_ref) break;
      t_ref = iter_t;
    }
  }
  return one;
}

// Plan B's second stage, lookup rounds in the rows the others leave: a session in `later` runs a lookup round in place
// of its round of the first stage's batch where the batch's rows hold it beside the others' rounds as planned (no
// session gives a row up for it), and where the batch is the better one at its price with the host's turn: the session
// keeps one round in flight while it looks up, so the batch after a lookup round goes out when that round is read.
// Several such sessions share the rows left: the picks with the most summed log tokens for every count of rows, each
// scored.
void take_lookup_rounds(const Joint& joint, const std::vector<char>& later, OneBatch* one) {
  const BatchCostModel& cost = joint.cost;
  const size_t m = joint.size();
  const double inv_m = 1.0 / static_cast<double>(m);
  const std::vector<size_t> planned = one->pick;
  std::vector<size_t> lookers;
  int others_rows = 0;
  double others_log_e = 0.0;
  for (size_t i = 0; i < m; ++i) {
    if (later[i]) {
      lookers.push_back(i);
    } else {
      const RoundCandidate& c = joint.cands(i)[planned[i]];
      others_rows += rows_of(c.choice);
      others_log_e += log_tokens(c);
    }
  }
  // The rows of the lookers' rounds, lookup rounds or not, in all: what the batch holds (max_rows) less the others'.
  const int room = joint.max_rows - others_rows;
  if (lookers.empty() || room <= 0) return;

  // best[k][r][f]: the first k lookers' picks in r rows with the most summed log tokens, f: a lookup round among them;
  // from: the pick and the f before it (j * 2 + f).
  const size_t nl = lookers.size();
  using Cell = std::array<std::array<double, 2>, FLYX_MAX_WIDE_ROWS + 1>;
  using From = std::array<std::array<int, 2>, FLYX_MAX_WIDE_ROWS + 1>;
  std::vector<Cell> best(nl + 1);
  std::vector<From> from(nl + 1);
  for (auto& c : best)
    for (auto& r : c) r = {kNegInf, kNegInf};
  best[0][0][0] = 0.0;
  for (size_t k = 0; k < nl; ++k) {
    const size_t i = lookers[k];
    const auto& cands = joint.cands(i);
    for (size_t j = 0; j < cands.size(); ++j) {
      const RoundCandidate& c = cands[j];
      if (!shares(c) || (!c.choice.lookup && j != planned[i])) continue;  // its planned round, or a lookup round
      const int rc = rows_of(c.choice);
      const double val = log_tokens(c);
      for (int r = 0; r + rc <= room; ++r)
        for (int f = 0; f < 2; ++f) {
          if (best[k][size_t(r)][size_t(f)] == kNegInf) continue;
          const int f2 = f | (c.choice.lookup ? 1 : 0);
          const double v = best[k][size_t(r)][size_t(f)] + val;
          if (v > best[k + 1][size_t(r + rc)][size_t(f2)]) {
            best[k + 1][size_t(r + rc)][size_t(f2)] = v;
            from[k + 1][size_t(r + rc)][size_t(f2)] = static_cast<int>(j) * 2 + f;
          }
        }
    }
  }

  std::vector<size_t> pick(m);
  std::vector<const RoundCandidate*> picked(m);
  for (int r = 1; r <= room; ++r) {
    if (best[nl][size_t(r)][1] == kNegInf) continue;
    pick = planned;
    int at = r, f = 1;
    for (size_t k = nl; k-- > 0;) {
      const int code = from[k + 1][size_t(at)][size_t(f)];
      const size_t i = lookers[k];
      pick[i] = static_cast<size_t>(code / 2);
      at -= rows_of(joint.cands(i)[pick[i]].choice);
      f = code % 2;
    }
    for (size_t i = 0; i < m; ++i) picked[i] = &joint.cands(i)[pick[i]];
    const double t =
        cost.batch_ms(others_rows + r, static_cast<int>(m), cost.shared_draft_ms(picked)) + cost.turn_ms();
    const double u = inv_m * (others_log_e + best[nl][size_t(r)][1]) - std::log(t);
    if (u > one->score) {
      one->score = u;
      one->pick = pick;
    }
  }
}

}  // namespace

std::vector<ScheduledBatch> plan_batches(const BatchCostModel& cost,
                                         const std::vector<std::vector<RoundCandidate>>& sessions, int max_rows) {
  std::vector<ScheduledBatch> result;
  Joint joint{cost, sessions, max_rows, {}};
  joint.at.reserve(sessions.size());
  for (size_t s = 0; s < sessions.size(); ++s) {
    if (sessions[s].empty()) continue;
    bool has_batchable = false;
    for (const auto& c : sessions[s])
      if (shares(c)) {
        has_batchable = true;
        break;
      }
    if (!has_batchable) {
      result.push_back({{{s, preferred_of(sessions[s]).choice}}});
    } else {
      joint.at.push_back(s);
    }
  }

  const size_t m = joint.size();
  if (m == 1) {
    result.push_back({{{joint.at[0], preferred_of(joint.cands(0)).choice}}});
  } else if (m > 1) {
    PreferredPlan a = plan_preferred(joint);
    OneBatch b;
    if (m <= static_cast<size_t>(FLYX_MAX_ROWS)) {
      // Where the preferred rounds already share one batch, the one batch may give a session more rows than its
      // preferred round has (a session that prefers plain decoding at its own prices takes a drafter's narrowest
      // round), never fewer: MTP drafting and drafter context are batched in lockstep inside the CUDA backend, so
      // trimming rounds that fit one weight read loses more tokens than it saves time.  (A session whose preferred
      // round is a lookup round is planned by its other rounds first: no rows of theirs to keep.)
      std::vector<int> least_rows(m, 0);
      if (a.batches.size() == 1)
        for (size_t i = 0; i < m; ++i) {
          const RoundCandidate& p = preferred_of(joint.cands(i));
          least_rows[i] = p.choice.lookup ? 0 : rows_of(p.choice);
        }
      // later: the sessions whose rounds that may share a batch are lookup rounds and others, planned by the others
      // first.
      std::vector<char> later(m, 0);
      for (size_t i = 0; i < m; ++i) {
        bool lookup = false, other = false;
        for (const RoundCandidate& c : joint.cands(i)) {
          if (!shares(c)) continue;
          if (c.choice.lookup) lookup = true;
          else other = true;
        }
        later[i] = lookup && other;
      }
      b = plan_others_first(joint, least_rows, later);
      if (b.found) take_lookup_rounds(joint, later, &b);
    }
    // The one batch goes out where it scores better than Plan A, or where Plan A would launch a lookup round apart
    // from other sessions' rounds (in more launches than one): a lookup round goes out in the sessions' one batch or
    // not at all.
    const bool lookup_apart = a.lookup && a.batches.size() > 1;
    if (b.found && (b.score > a.score + 1e-6 || lookup_apart)) {
      ScheduledBatch one;
      one.items.reserve(m);
      for (size_t i = 0; i < m; ++i) one.items.push_back({joint.at[i], joint.cands(i)[b.pick[i]].choice});
      result.push_back(std::move(one));
    } else {
      for (auto& batch : a.batches) result.push_back(std::move(batch));
    }
  }

  // Each round's room (RoundChooser::commit's): the batch's max_rows less the other rounds' rows in it, a round's
  // FLYX_MAX_ROWS at most, the rows a lookup round of its session's would have there; a round that goes out alone
  // keeps kAnyRoom.
  for (ScheduledBatch& batch : result) {
    if (batch.items.size() < 2) continue;
    int rows = 0;
    for (const ScheduledRound& r : batch.items) rows += rows_of(r.choice);
    for (ScheduledRound& r : batch.items) r.room = std::min(FLYX_MAX_ROWS, max_rows - (rows - rows_of(r.choice)));
  }
  return result;
}

}  // namespace flyx
