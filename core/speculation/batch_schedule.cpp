// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/speculation/batch_schedule.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <tuple>

#include "flyx/backend_abi.h"

namespace flyx {

namespace {

constexpr double kMinMs = 1e-6;
constexpr int kMost = FLYX_MAX_WIDE_ROWS;  // a batch's rows, and its sessions, at most

int tiles(int r) { return (r + FLYX_MAX_ROWS - 1) / FLYX_MAX_ROWS; }

const RoundCandidate& preferred_of(const std::vector<RoundCandidate>& cands) {
  for (const auto& c : cands)
    if (c.preferred) return c;
  return cands.front();
}

// Least squares of step * x + session_step * y = ms, both at least 0.
struct Point {
  double x, y, ms;
};
void fit_steps(const std::vector<Point>& pts, double* step, double* session_step) {
  double xx = 0, yy = 0, xy = 0, xm = 0, ym = 0;
  for (const Point& p : pts) {
    xx += p.x * p.x;
    yy += p.y * p.y;
    xy += p.x * p.y;
    xm += p.x * p.ms;
    ym += p.y * p.ms;
  }
  const double det = xx * yy - xy * xy;
  if (det > 1e-9 * xx * yy) {
    const double a = (xm * yy - xy * ym) / det, b = (xx * ym - xy * xm) / det;
    if (a >= 0 && b >= 0) return *step = a, *session_step = b, void();
  }
  auto sse = [&](double a, double b) {
    double e = 0;
    for (const Point& p : pts) e += (a * p.x + b * p.y - p.ms) * (a * p.x + b * p.y - p.ms);
    return e;
  };
  const double a = xx > 0 ? std::max(0.0, xm / xx) : 0.0, b = yy > 0 ? std::max(0.0, ym / yy) : 0.0;
  if (sse(a, 0) <= sse(0, b)) *step = a, *session_step = 0;
  else *step = 0, *session_step = b;
}

}  // namespace

void BatchCostModel::build(const std::vector<int>& widths, const std::vector<int>& drafters,
                           const std::vector<double>& round_ms, const std::vector<int>& lookup_widths,
                           const std::vector<double>& lookup_ms, const std::vector<Timed>& batches) {
  knots_.clear();
  wide_.clear();
  excess_.clear();
  lockstep_.clear();
  table_.clear();
  batch_n_ = 0;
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
  auto sort_unique = [](std::vector<Knot>* ks) {
    std::sort(ks->begin(), ks->end(), [](const Knot& a, const Knot& b) {
      return a.rows != b.rows ? a.rows < b.rows : a.ms < b.ms;
    });
    std::vector<Knot> uniq;  // equal row counts: the smallest measured cost
    for (const Knot& k : *ks)
      if (uniq.empty() || uniq.back().rows != k.rows) uniq.push_back(k);
    *ks = std::move(uniq);
  };
  auto has = [](const std::vector<Knot>& ks, int rows) {
    for (const Knot& k : ks)
      if (k.rows == rows) return true;
    return false;
  };
  sort_unique(&knots_);

  // Without lookup timings (e.g. --no-lookup or pinned width).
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

  for (const Timed& t : batches)
    if (t.sessions >= 2 && t.ms > 0) batch_n_ = std::max(batch_n_, t.sessions);
  if (batch_n_ < 2) return;
  const int n = batch_n_;
  // A drafter's chain of `width` drafts alone past its rows of the target (draft_ms); -1: no such round.  Its chain
  // comes before its tree of the same width (plan::build).
  auto alone = [&](int d, int width) {
    for (size_t i = 0; i < widths.size() && i < drafters.size() && i < round_ms.size(); ++i)
      if (drafters[i] == d && widths[i] == width && round_ms[i] > 0)
        return std::max(0.0, round_ms[i] - target_ms(width + 1));
    return -1.0;
  };
  // The target's rounds of n sessions: plain decoding and lookup rounds; beside one session's chain, less its drafting
  // alone, at rows they make none at.
  std::vector<Knot> timed;
  for (const Timed& t : batches)
    if (t.sessions == n && t.ms > 0 && t.members == 0) timed.push_back({t.rows, t.ms});
  sort_unique(&timed);
  for (const Timed& t : batches)
    if (t.sessions == n && t.ms > 0 && t.members == 1 && t.drafter >= 0 && !has(timed, t.rows))
      if (const double a = alone(t.drafter, t.width); a >= 0) timed.push_back({t.rows, t.ms - a});
  sort_unique(&timed);
  // What they add to one session's rows where those were timed (a tile's rows, the lookup rounds'), never less than
  // nothing; and past a tile, their own.
  for (const Knot& k : timed) {
    if (k.rows <= FLYX_MAX_ROWS || has(knots_, k.rows))
      excess_.push_back({k.rows, std::max(0.0, k.ms - target_ms(k.rows))});
    if (k.rows > FLYX_MAX_ROWS) wide_.push_back(k);
  }
  table_.assign(size_t(kMost) * kMost, 0.0);
  for (int s = 1; s <= kMost; ++s) {
    double floor = kMinMs;  // never less for more rows
    for (int r = 1; r <= kMost; ++r) {
      const double ms = s == 1 ? target_ms(r) : batch_target(r) + interpolate(excess_, r) * double(s - n) / (n - 1);
      floor = std::max(floor, ms);
      table_[size_t(s - 1) * kMost + size_t(r - 1)] = floor;
    }
  }

  // Each drafter's lockstep steps: its chains alone (one session drafting in each step) and on the n sessions (n
  // drafting), past their target's rows.
  auto covered = [&](int rows) {  // a tile's rows, or rows the target was timed at past it, or between two of a tile
    if (rows <= FLYX_MAX_ROWS) return true;
    for (size_t i = 0; i < wide_.size(); ++i) {
      if (wide_[i].rows == rows) return true;
      if (i + 1 < wide_.size() && wide_[i].rows < rows && rows < wide_[i + 1].rows &&
          tiles(wide_[i].rows) == tiles(wide_[i + 1].rows))
        return true;
    }
    return false;
  };
  std::vector<int> seen;
  for (const Timed& t : batches)
    if (t.drafter >= 0 && t.members >= 2 && t.ms > 0 && t.sessions == n &&
        std::find(seen.begin(), seen.end(), t.drafter) == seen.end())
      seen.push_back(t.drafter);
  for (int d : seen) {
    std::vector<Point> pts;
    std::vector<int> ws;
    for (size_t i = 0; i < widths.size() && i < drafters.size(); ++i)
      if (drafters[i] == d && widths[i] > 0 && std::find(ws.begin(), ws.end(), widths[i]) == ws.end()) {
        ws.push_back(widths[i]);
        if (const double a = alone(d, widths[i]); a >= 0) pts.push_back({double(widths[i]), double(widths[i]), a});
      }
    std::vector<Point> at, rough;  // rounds at rows the target was timed at, and the others
    std::vector<int> at_widths;
    for (const Timed& t : batches) {
      if (t.drafter != d || t.members < 2 || t.sessions != n || t.ms <= 0) continue;
      const Point p{double(t.width), double(t.steps), t.ms - target_ms(t.rows, n)};
      if (!covered(t.rows)) {
        rough.push_back(p);
        continue;
      }
      at.push_back(p);
      if (std::find(at_widths.begin(), at_widths.end(), t.width) == at_widths.end()) at_widths.push_back(t.width);
    }
    if (at_widths.size() < 2) at.insert(at.end(), rough.begin(), rough.end());  // fewer: every width timed
    pts.insert(pts.end(), at.begin(), at.end());
    Lockstep l{d, 0, 0};
    fit_steps(pts, &l.step, &l.session_step);
    lockstep_.push_back(l);
  }
}

double BatchCostModel::interpolate(const std::vector<Knot>& knots, int rows) {
  // Linear between the knots (the first row of a tile among them: its step is the knots'); below the first knot and
  // past the last, theirs.
  if (knots.empty()) return 0.0;
  if (rows <= knots.front().rows) return knots.front().ms;
  for (size_t i = 1; i < knots.size(); ++i)
    if (rows <= knots[i].rows) {
      const Knot& a = knots[i - 1];
      const Knot& b = knots[i];
      return a.ms + (b.ms - a.ms) * double(rows - a.rows) / double(b.rows - a.rows);
    }
  return knots.back().ms;
}

double BatchCostModel::batch_target(int rows) const {
  // Up to a tile of rows: one session's round of as many rows and what the timed sessions add.
  const double tile = target_ms(FLYX_MAX_ROWS) + interpolate(excess_, FLYX_MAX_ROWS);
  if (rows <= FLYX_MAX_ROWS) return target_ms(rows) + interpolate(excess_, rows);
  // Past it: the rows timed, from the tile's end to the first; past the last, as one session's rounds rise.
  if (wide_.empty()) return tile + target_ms(rows) - target_ms(FLYX_MAX_ROWS);
  if (rows >= wide_.back().rows) return wide_.back().ms + target_ms(rows) - target_ms(wide_.back().rows);
  if (rows <= wide_.front().rows)
    return tile + (wide_.front().ms - tile) * double(rows - FLYX_MAX_ROWS) / double(wide_.front().rows - FLYX_MAX_ROWS);
  return interpolate(wide_, rows);
}

double BatchCostModel::target_ms(int rows) const {
  if (knots_.empty()) return 1.0;
  if (rows <= knots_.front().rows || knots_.size() == 1) return std::max(kMinMs, knots_.front().ms);
  for (size_t i = 1; i < knots_.size(); ++i) {
    if (rows <= knots_[i].rows) {
      const Knot& a = knots_[i - 1];
      const Knot& b = knots_[i];
      const bool by_tiles = rows > FLYX_MAX_ROWS && tiles(b.rows) > tiles(a.rows);
      const double t = by_tiles ? static_cast<double>(tiles(rows) - tiles(a.rows)) / (tiles(b.rows) - tiles(a.rows))
                                : static_cast<double>(rows - a.rows) / static_cast<double>(b.rows - a.rows);
      return std::max(kMinMs, a.ms + t * (b.ms - a.ms));
    }
  }
  const Knot& a = knots_[knots_.size() - 2];
  const Knot& b = knots_.back();
  const double slope = (b.ms - a.ms) / static_cast<double>(b.rows - a.rows);
  return std::max(kMinMs, b.ms + slope * static_cast<double>(rows - b.rows));
}

double BatchCostModel::target_ms(int rows, int sessions) const {
  if (sessions <= 1 || table_.empty()) return target_ms(rows);
  const int r = std::clamp(rows, 1, kMost), s = std::min(sessions, kMost);
  return table_[size_t(s - 1) * kMost + size_t(r - 1)];
}

double BatchCostModel::batch_ms(int rows, int n_sessions, double draft_ms) const {
  return std::max(kMinMs, target_ms(rows, n_sessions) + draft_ms);
}

double BatchCostModel::draft_ms(const RoundCandidate& c) const {
  if (c.choice.lookup || c.choice.drafter < 0) return 0.0;
  return std::max(0.0, c.solo_ms - target_ms(c.choice.width + 1));
}

const BatchCostModel::Lockstep* BatchCostModel::lockstep_of(int drafter) const {
  for (const Lockstep& l : lockstep_)
    if (l.drafter == drafter) return &l;
  return nullptr;
}

bool BatchCostModel::lockstep(int drafter) const { return lockstep_of(drafter) != nullptr; }

double BatchCostModel::step_ms(int drafter) const {
  const Lockstep* l = lockstep_of(drafter);
  return l ? l->step : 0.0;
}

double BatchCostModel::session_step_ms(int drafter) const {
  const Lockstep* l = lockstep_of(drafter);
  return l ? l->session_step : 0.0;
}

double BatchCostModel::member_draft_ms(const RoundCandidate& c) const {
  if (c.choice.lookup || c.choice.drafter < 0) return 0.0;
  const Lockstep* l = lockstep_of(c.choice.drafter);
  return l ? l->session_step * c.choice.width : draft_ms(c);
}

double BatchCostModel::shared_draft_ms(const std::vector<const RoundCandidate*>& items) const {
  struct DrafterAgg {
    int drafter = -1;
    int members = 0;
    int widest = 0;
    int drafts = 0;
    double alone = 0.0;  // the members' drafting alone
  };
  DrafterAgg agg[FLYX_MAX_ROWS];
  int n_agg = 0;
  double overflow = 0.0;
  for (const RoundCandidate* c : items) {
    if (!c || c->choice.lookup || c->choice.drafter < 0) continue;
    const int d = c->choice.drafter;
    int slot = -1;
    for (int k = 0; k < n_agg; ++k)
      if (agg[k].drafter == d) {
        slot = k;
        break;
      }
    if (slot < 0 && n_agg == FLYX_MAX_ROWS) {
      overflow += draft_ms(*c);
      continue;
    }
    if (slot < 0) agg[slot = n_agg++] = {d, 0, 0, 0, 0.0};
    DrafterAgg& a = agg[slot];
    ++a.members;
    a.widest = std::max(a.widest, c->choice.width);
    a.drafts += c->choice.width;
    a.alone += draft_ms(*c);
  }
  double total = overflow;
  for (int k = 0; k < n_agg; ++k) {
    const Lockstep* l = agg[k].members >= 2 ? lockstep_of(agg[k].drafter) : nullptr;
    total += l ? l->step * agg[k].widest + l->session_step * agg[k].drafts : agg[k].alone;
  }
  return total;
}

std::vector<BatchTimingMix> batch_timing_mixes(int sessions, int max_rows, const std::vector<BatchTimingRound>& rounds,
                                               std::vector<int>* missed) {
  std::vector<BatchTimingMix> out;
  if (missed) missed->clear();
  if (sessions < 2 || rounds.empty() || rounds[0].width != 0 || rounds[0].drafter >= 0) return out;
  max_rows = std::min(max_rows, kMost);
  auto rows_of = [&](int i) { return rounds[size_t(i)].width + 1; };
  std::vector<int> given, chains;  // lookup rounds, drafters' chains (indices into rounds)
  for (int i = 1; i < int(rounds.size()); ++i)
    if (rounds[size_t(i)].width > 0 && rows_of(i) <= FLYX_MAX_ROWS)
      (rounds[size_t(i)].drafter < 0 ? given : chains).push_back(i);
  // The target's rows: the best mix of plain decoding and lookup rounds making `rows`, one chain beside them at most.
  struct Key {
    int drafting, widest, drafts, others;
    bool operator<(const Key& o) const {
      return std::tie(drafting, widest, drafts, others) < std::tie(o.drafting, o.widest, o.drafts, o.others);
    }
  };
  std::vector<int> count(given.size(), 0);
  auto compose = [&](int rows, BatchTimingMix* best) {
    bool found = false;
    Key best_key{};
    for (int f = -1; f < int(chains.size()); ++f) {  // the chain beside them (-1: none)
      const int beside = f < 0 ? 0 : 1, chain_drafts = f < 0 ? 0 : rounds[size_t(chains[size_t(f)])].width;
      const int extra = rows - sessions - chain_drafts;  // rows the lookup rounds make past one a session
      if (extra < 0) continue;
      auto leaf = [&] {
        Key key{beside, f < 0 ? 1 : rows_of(chains[size_t(f)]), chain_drafts, beside};
        for (size_t j = 0; j < given.size(); ++j)
          if (count[j] > 0) key.widest = std::max(key.widest, rows_of(given[j])), key.others += count[j];
        if (found && !(key < best_key)) return;
        found = true;
        best_key = key;
        best->rounds.clear();
        for (size_t j = 0; j < given.size(); ++j) best->rounds.insert(best->rounds.end(), size_t(count[j]), given[j]);
        if (f >= 0) best->rounds.push_back(chains[size_t(f)]);
        best->rounds.resize(size_t(sessions), 0);
        best->shape = {sessions, rows, f < 0 ? -1 : rounds[size_t(chains[size_t(f)])].drafter, beside, chain_drafts,
                       chain_drafts, 0.0};
      };
      std::function<void(size_t, int, int)> fill = [&](size_t k, int left, int rest) {
        if (k == given.size()) {
          if (rest == 0) leaf();
          return;
        }
        const int per = rounds[size_t(given[k])].width;
        for (int c = 0; c <= left && c * per <= rest; ++c) {
          count[k] = c;
          fill(k + 1, left - c, rest - c * per);
        }
        count[k] = 0;
      };
      fill(0, sessions - beside, extra);
    }
    return found;
  };
  const int reach = std::min(max_rows, sessions * FLYX_MAX_ROWS);
  for (int first = 1, tile = 1; first <= reach; first += FLYX_MAX_ROWS, ++tile) {
    const int lo = std::max(first, sessions), hi = std::min(first + FLYX_MAX_ROWS - 1, reach);
    if (lo > hi) continue;
    BatchTimingMix mix;
    int made = 0;
    for (int r = lo; r <= hi && !made; ++r)
      if (compose(r, &mix)) out.push_back(mix), made = r;
    if (!made) {
      if (missed) missed->push_back(tile);
      continue;
    }
    for (int r = hi; r > made; --r)
      if (compose(r, &mix)) {
        out.push_back(mix);
        break;
      }
  }
  // Every drafter's chain on every session.
  for (int i : chains)
    if (sessions * rows_of(i) <= max_rows) {
      BatchTimingMix mix;
      mix.rounds.assign(size_t(sessions), i);
      const int w = rounds[size_t(i)].width;
      mix.shape = {sessions, sessions * rows_of(i), rounds[size_t(i)].drafter, sessions, w, sessions * w, 0.0};
      out.push_back(std::move(mix));
    }
  return out;
}

std::vector<ScheduledBatch> plan_batches(const BatchCostModel& cost,
                                         const std::vector<std::vector<RoundCandidate>>& sessions, int max_rows) {
  max_rows = std::clamp(max_rows, 1, FLYX_MAX_WIDE_ROWS);
  std::vector<ScheduledBatch> result;
  std::vector<size_t> batchable;
  batchable.reserve(sessions.size());

  for (size_t s = 0; s < sessions.size(); ++s) {
    if (sessions[s].empty()) continue;
    bool has_batchable = false;
    for (const auto& c : sessions[s])
      if (c.batchable) {
        has_batchable = true;
        break;
      }
    if (!has_batchable) {
      result.push_back({{{s, preferred_of(sessions[s]).choice}}});
    } else {
      batchable.push_back(s);
    }
  }

  if (batchable.empty()) return result;
  if (batchable.size() == 1) {
    const size_t s = batchable[0];
    result.push_back({{{s, preferred_of(sessions[s]).choice}}});
    return result;
  }

  // ---- Plan A: each session's preferred solo choice, FFD-packed into <= max_rows bins ----
  // Objective: proportional fairness, log U = (1/m) sum log(E_i) - log(T_total), i.e. geometric mean
  // of every session's expected tokens per millisecond.  Equals E/T for solo and identical sessions,
  // and trims low-marginal-return tail drafts without starving lower-acceptance sessions.
  const size_t m = batchable.size();
  const double inv_m = 1.0 / static_cast<double>(m);
  std::vector<ScheduledBatch> plan_a;
  double log_e_a = 0.0, ms_a = 0.0;
  struct FfdItem {
    size_t session;
    const RoundCandidate* cand;
    int rows;
  };
  std::vector<FfdItem> ffd;
  ffd.reserve(m);
  for (size_t s : batchable) {
    const RoundCandidate& p = preferred_of(sessions[s]);
    log_e_a += std::log(std::max(1.0, p.expected_tokens));
    if (!p.batchable) {
      plan_a.push_back({{{s, p.choice}}});
      ms_a += std::max(kMinMs, p.solo_ms);
    } else {
      ffd.push_back({s, &p, p.choice.width + 1});
    }
  }
  std::stable_sort(ffd.begin(), ffd.end(), [](const FfdItem& a, const FfdItem& b) { return a.rows > b.rows; });
  struct Bin {
    std::vector<ScheduledRound> items;
    std::vector<const RoundCandidate*> cands;
    int rows = 0;
  };
  std::vector<Bin> bins;
  for (const FfdItem& item : ffd) {
    size_t placed = bins.size();
    for (size_t b = 0; b < bins.size(); ++b) {
      if (bins[b].rows + item.rows <= max_rows) {
        placed = b;
        break;
      }
    }
    if (placed == bins.size()) bins.push_back({});
    bins[placed].items.push_back({item.session, item.cand->choice});
    bins[placed].cands.push_back(item.cand);
    bins[placed].rows += item.rows;
  }
  for (auto& bin : bins) {
    ms_a += cost.batch_ms(bin.rows, static_cast<int>(bin.items.size()), cost.shared_draft_ms(bin.cands));
    plan_a.push_back({std::move(bin.items)});
  }
  const double score_a = inv_m * log_e_a - std::log(std::max(kMinMs, ms_a));

  // ---- Plan B: 1-batch joint width allocation (exact cap-enumerated tangent-linearized DP) ----
  // Under shared_draft_ms, a drafter d whose members draft in lockstep pays step_d * widest_d + session_step_d *
  // drafts_d (any other each member's own drafting).  Enumerating the small set of distinct widest_d caps turns the
  // remaining objective into an exact separable additive DP
  //   sum_i ((1/m) log(E_i) - member_draft_ms_i / T_ref) - (target_ms(R, m) + step_d * cap_d) / T_ref
  // over total rows R in 1..max_rows; every reachable R is scored on the exact non-linear log U.
  bool have_b = false;
  double score_b = -std::numeric_limits<double>::infinity();
  std::vector<size_t> best_pick_b(m, 0);

  if (m <= static_cast<size_t>(max_rows)) {
    // Collect the lockstep drafters and their candidates' distinct widths (including 0: none drafting with it).
    struct DrafterCaps {
      int drafter = -1;
      std::vector<int> caps;
    };
    std::vector<DrafterCaps> drafter_caps;
    for (size_t i = 0; i < m; ++i) {
      for (const RoundCandidate& c : sessions[batchable[i]]) {
        if (!c.batchable || c.choice.lookup || c.choice.drafter < 0 || !cost.lockstep(c.choice.drafter)) continue;
        auto it = std::find_if(drafter_caps.begin(), drafter_caps.end(),
                               [&](const DrafterCaps& dc) { return dc.drafter == c.choice.drafter; });
        if (it == drafter_caps.end()) {
          drafter_caps.push_back({c.choice.drafter, {0, c.choice.width}});
        } else {
          it->caps.push_back(c.choice.width);
        }
      }
    }
    size_t total_combos = 1;
    for (auto& dc : drafter_caps) {
      std::sort(dc.caps.begin(), dc.caps.end());
      dc.caps.erase(std::unique(dc.caps.begin(), dc.caps.end()), dc.caps.end());
      total_combos = total_combos <= 64 ? total_combos * dc.caps.size() : 65;
    }
    std::vector<std::vector<int>> cap_combos;
    if (drafter_caps.empty()) {
      cap_combos.push_back({});
    } else if (total_combos <= 64) {
      cap_combos.push_back({});
      for (const auto& dc : drafter_caps) {
        std::vector<std::vector<int>> next;
        next.reserve(cap_combos.size() * dc.caps.size());
        for (const auto& prefix : cap_combos)
          for (int v : dc.caps) {
            next.push_back(prefix);
            next.back().push_back(v);
          }
        cap_combos = std::move(next);
      }
    } else {
      cap_combos.emplace_back(drafter_caps.size(), std::numeric_limits<int>::max());
    }

    constexpr double kNegInf = -std::numeric_limits<double>::infinity();
    std::vector<std::vector<double>> dp(m + 1, std::vector<double>(size_t(max_rows) + 1));
    std::vector<std::vector<int>> pick(m + 1, std::vector<int>(size_t(max_rows) + 1));
    std::vector<size_t> cur_pick(m, 0);
    std::vector<const RoundCandidate*> picked_ptrs(m, nullptr);

    for (const auto& caps : cap_combos) {
      auto allowed = [&](const RoundCandidate& c) {
        if (!c.batchable) return false;
        const int rc = c.choice.width + 1;
        if (rc <= 0 || rc > max_rows) return false;
        if (c.choice.lookup || c.choice.drafter < 0) return true;
        for (size_t d = 0; d < drafter_caps.size(); ++d)
          if (drafter_caps[d].drafter == c.choice.drafter) return c.choice.width <= caps[d];
        return true;
      };

      int min_rows_sum = 0;
      double init_log_e = 0.0;
      std::vector<size_t> min_pick(m, 0);
      bool feasible = true;
      for (size_t i = 0; i < m; ++i) {
        const auto& cands = sessions[batchable[i]];
        size_t best_k = cands.size();
        int min_r = max_rows + 1;
        for (size_t k = 0; k < cands.size(); ++k) {
          if (!allowed(cands[k])) continue;
          const int r = cands[k].choice.width + 1;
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
        picked_ptrs[i] = &cands[best_k];
        init_log_e += std::log(std::max(1.0, cands[best_k].expected_tokens));
      }
      if (!feasible || min_rows_sum > max_rows) continue;

      double t_ref = cost.batch_ms(min_rows_sum, static_cast<int>(m), cost.shared_draft_ms(picked_ptrs));
      const double init_u = inv_m * init_log_e - std::log(t_ref);
      if (!have_b || init_u > score_b) {
        have_b = true;
        score_b = init_u;
        best_pick_b = min_pick;
      }

      for (int iter = 0; iter < 6; ++iter) {
        const double inv_t = 1.0 / t_ref;
        for (size_t i = 0; i <= m; ++i) {
          std::fill(dp[i].begin(), dp[i].end(), kNegInf);
          std::fill(pick[i].begin(), pick[i].end(), -1);
        }
        dp[0][0] = 0.0;
        for (size_t i = 0; i < m; ++i) {
          const auto& cands = sessions[batchable[i]];
          for (size_t k = 0; k < cands.size(); ++k) {
            const RoundCandidate& c = cands[k];
            if (!allowed(c)) continue;
            const int rc = c.choice.width + 1;
            const double val = inv_m * std::log(std::max(1.0, c.expected_tokens)) - inv_t * cost.member_draft_ms(c);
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
            const RoundCandidate& c = sessions[batchable[i]][k];
            picked_ptrs[i] = &c;
            sum_log_e += std::log(std::max(1.0, c.expected_tokens));
            r -= c.choice.width + 1;
          }
          const double t = cost.batch_ms(R, static_cast<int>(m), cost.shared_draft_ms(picked_ptrs));
          const double u = inv_m * sum_log_e - std::log(t);
          if (u > iter_best) {
            iter_best = u;
            iter_t = t;
          }
          if (u > score_b) {
            score_b = u;
            best_pick_b = cur_pick;
          }
        }
        if (std::abs(iter_t - t_ref) <= 1e-6 * t_ref) break;
        t_ref = iter_t;
      }
    }
  }

  // When Plan A already fits in 1 batch, keep each session's preferred choice: MTP drafting and
  // drafter context are batched in lockstep inside the CUDA backend, so trimming widths that already
  // fit in one weight read reduces tokens/round more than it saves in round time.  When Plan A would
  // spill into 2+ batches (multiple target weight reads), compare against 1-batch packing (Plan B).
  if (plan_a.size() > 1 && have_b && score_b > score_a + 1e-6) {
    ScheduledBatch one;
    one.items.reserve(m);
    for (size_t i = 0; i < m; ++i) {
      const size_t s = batchable[i];
      one.items.push_back({s, sessions[s][best_pick_b[i]].choice});
    }
    result.push_back(std::move(one));
  } else {
    for (auto& b : plan_a) result.push_back(std::move(b));
  }
  return result;
}

}  // namespace flyx
