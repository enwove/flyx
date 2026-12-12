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

const RoundCandidate& preferred_of(const std::vector<RoundCandidate>& cands) {
  for (const auto& c : cands)
    if (c.preferred) return c;
  return cands.front();
}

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

double BatchCostModel::fused_batch_ms(std::span<const RoundCandidate* const> items, double draft_ms,
                                      plan::PickScratch& scratch, plan::NoPlanReason* refusal_out,
                                      std::optional<plan::OffloadPlan>* picked_plan_out) const {
  if (picked_plan_out) picked_plan_out->reset();
  if (!has_fused_plan_prices()) {
    if (require_fused_plan_prices_) {
      if (refusal_out) *refusal_out = plan::NoPlanReason::no_table;
      return -1.0;
    }
    int total_rows = 0;
    for (const RoundCandidate* c : items) {
      if (c) total_rows += c->choice.width + 1;
    }
    if (refusal_out) *refusal_out = plan::NoPlanReason::none;
    return batch_ms(total_rows, static_cast<int>(items.size()), draft_ms);
  }
  std::array<plan::RequestShape, FLYX_MAX_ROWS> reqs{};
  std::array<plan::SessionKv, FLYX_MAX_ROWS> kv{};
  size_t n_reqs = 0;
  int total_rows = 0;
  for (const RoundCandidate* c : items) {
    if (!c) continue;
    const int r = c->choice.width + 1;
    if (r <= 0) continue;
    if (n_reqs >= FLYX_MAX_ROWS || total_rows + r > FLYX_MAX_ROWS) {
      if (refusal_out) *refusal_out = plan::NoPlanReason::launch_too_wide;
      return -1.0;
    }
    reqs[n_reqs] = {r, c->session};
    kv[n_reqs++] = {c->session, std::max(0, c->context_length), c->session_kv_layout};
    total_rows += r;
  }
  const plan::WorkKey key = plan::make_work_key(std::span<const plan::RequestShape>(reqs.data(), n_reqs));
  const plan::PickedPlan picked = plan::pick_offload_plan(*fused_prices_, key, scratch, {std::span(kv).first(n_reqs)});
  if (picked.no_plan != plan::NoPlanReason::none || !picked.plan) {
    if (refusal_out) {
      *refusal_out = picked.no_plan != plan::NoPlanReason::none ? picked.no_plan
                                                                : plan::NoPlanReason::no_table;
    }
    return -1.0;
  }
  if (refusal_out) *refusal_out = plan::NoPlanReason::none;
  if (picked_plan_out) *picked_plan_out = *picked.plan;
  return std::max(kMinMs, scratch.picked_total_ms + draft_ms);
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

int batch_row_limit(const BatchCostModel& cost, int backend_rows) {
  const bool use_fused = cost.has_fused_plan_prices() || cost.require_fused_plan_prices();
  return std::clamp(backend_rows, 1, use_fused ? FLYX_MAX_ROWS : FLYX_MAX_WIDE_ROWS);
}

std::vector<ScheduledBatch> plan_batches(const BatchCostModel& cost,
                                         const std::vector<std::vector<RoundCandidate>>& sessions, int max_rows,
                                         plan::PickScratch* scratch,
                                         plan::NoPlanReason* refusal_out) {
  if (refusal_out) *refusal_out = plan::NoPlanReason::none;
  const bool use_fused = cost.has_fused_plan_prices() || cost.require_fused_plan_prices();
  if (cost.require_fused_plan_prices() && !cost.has_fused_plan_prices()) {
    if (refusal_out) *refusal_out = plan::NoPlanReason::no_table;
    return {};
  }
  plan::PickScratch local_scratch;
  plan::PickScratch& scratch_ref = scratch ? *scratch : local_scratch;
  if (cost.has_fused_plan_prices()) cost.fused_plan_prices()->init_scratch(scratch_ref);
  max_rows = batch_row_limit(cost, max_rows);
  std::vector<ScheduledBatch> result;
  std::vector<size_t> batchable;
  batchable.reserve(sessions.size());

  auto price_solo_batch = [&](size_t s, const RoundCandidate& c, ScheduledBatch* out_batch,
                              plan::NoPlanReason* err) -> bool {
    out_batch->items = {{s, c.choice}};
    out_batch->picked_plan.reset();
    if (!use_fused) return true;
    const RoundCandidate* ptr = &c;
    plan::NoPlanReason r_err = plan::NoPlanReason::none;
    const double bm = cost.fused_batch_ms(std::span<const RoundCandidate* const>(&ptr, 1), cost.draft_ms(c),
                                          scratch_ref, &r_err, &out_batch->picked_plan);
    if (r_err != plan::NoPlanReason::none || bm < 0.0 || !out_batch->picked_plan) {
      if (err) *err = r_err != plan::NoPlanReason::none ? r_err : plan::NoPlanReason::no_table;
      return false;
    }
    return true;
  };

  for (size_t s = 0; s < sessions.size(); ++s) {
    if (sessions[s].empty()) continue;
    bool has_batchable = false;
    for (const auto& c : sessions[s])
      if (c.batchable) {
        has_batchable = true;
        break;
      }
    if (!has_batchable) {
      ScheduledBatch solo;
      plan::NoPlanReason solo_err = plan::NoPlanReason::none;
      if (!price_solo_batch(s, preferred_of(sessions[s]), &solo, &solo_err)) {
        if (refusal_out) *refusal_out = solo_err;
        return {};
      }
      result.push_back(std::move(solo));
    } else {
      batchable.push_back(s);
    }
  }

  if (batchable.empty()) return result;
  if (batchable.size() == 1) {
    const size_t s = batchable[0];
    ScheduledBatch solo;
    plan::NoPlanReason solo_err = plan::NoPlanReason::none;
    if (!price_solo_batch(s, preferred_of(sessions[s]), &solo, &solo_err)) {
      if (refusal_out) *refusal_out = solo_err;
      return {};
    }
    result.push_back(std::move(solo));
    return result;
  }

  // ---- Plan A: each session's preferred solo choice, FFD-packed into bins of <= max_rows rows and
  // <= kBatchSessions sessions ----
  // Objective: proportional fairness, log U = (1/m) sum log(E_i) - log(T_total), i.e. geometric mean
  // of every session's expected tokens per millisecond.  Equals E/T for solo and identical sessions,
  // and trims low-marginal-return tail drafts without starving lower-acceptance sessions.
  // A launch that holds a lookup round costs the host's turn too (BatchCostModel::turn_ms).
  const size_t m = batchable.size();
  const double inv_m = 1.0 / static_cast<double>(m);
  std::vector<ScheduledBatch> plan_a;
  double log_e_a = 0.0, ms_a = 0.0;
  bool lookup_a = false;  // a lookup round that may share a batch is among the preferred rounds
  struct FfdItem {
    size_t session;
    const RoundCandidate* cand;
    int rows;
  };
  std::vector<FfdItem> ffd;
  ffd.reserve(m);
  plan::NoPlanReason plan_a_refusal = plan::NoPlanReason::none;
  for (size_t s : batchable) {
    const RoundCandidate& p = preferred_of(sessions[s]);
    log_e_a += std::log(std::max(1.0, p.expected_tokens));
    if (!p.batchable) {
      ScheduledBatch solo;
      plan::NoPlanReason solo_err = plan::NoPlanReason::none;
      if (use_fused) {
        const RoundCandidate* ptr = &p;
        const double bm = cost.fused_batch_ms(std::span<const RoundCandidate* const>(&ptr, 1), cost.draft_ms(p),
                                              scratch_ref, &solo_err, &solo.picked_plan);
        if (solo_err != plan::NoPlanReason::none || bm < 0.0 || !solo.picked_plan) {
          if (plan_a_refusal == plan::NoPlanReason::none) {
            plan_a_refusal = solo_err != plan::NoPlanReason::none ? solo_err : plan::NoPlanReason::no_table;
          }
          ms_a += kMinMs;
        } else {
          ms_a += bm;
        }
      } else {
        ms_a += std::max(kMinMs, p.solo_ms);
      }
      if (p.choice.lookup) ms_a += cost.turn_ms();
      solo.items = {{s, p.choice}};
      plan_a.push_back(std::move(solo));
    } else {
      ffd.push_back({s, &p, p.choice.width + 1});
      lookup_a = lookup_a || p.choice.lookup;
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
      if (bins[b].rows + item.rows <= max_rows && bins[b].items.size() < static_cast<size_t>(kBatchSessions)) {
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
    double bm = 0.0;
    std::optional<plan::OffloadPlan> bin_plan;
    if (use_fused) {
      plan::NoPlanReason r_err = plan::NoPlanReason::none;
      bm = cost.fused_batch_ms(bin.cands, draft, scratch_ref, &r_err, &bin_plan);
      if (r_err != plan::NoPlanReason::none || !bin_plan) {
        if (plan_a_refusal == plan::NoPlanReason::none) {
          plan_a_refusal = r_err != plan::NoPlanReason::none ? r_err : plan::NoPlanReason::no_table;
        }
        bm = kMinMs;
      }
    } else {
      bm = cost.batch_ms(bin.rows, static_cast<int>(bin.items.size()), draft);
    }
    ms_a += bm + (bin.lookup ? cost.turn_ms() : 0.0);
    plan_a.push_back({std::move(bin.items), std::move(bin_plan)});
  }
  const double score_a = inv_m * log_e_a - std::log(std::max(kMinMs, ms_a));
  // Where the preferred rounds already share one batch, the joint plan may give a session more rows than its
  // preferred round has (a session that prefers plain decoding at its own prices takes a drafter's narrowest
  // round), never fewer: trimming rounds that fit one weight read loses more tokens than it saves time.  (A session
  // whose preferred round is a lookup round is planned by its other rounds first: no rows of theirs to keep.)  A
  // batch the fused prices refuse keeps no rows: the joint plan stands in for it at whatever widths they price.
  std::vector<int> least_rows(m, 0);
  if (plan_a.size() == 1 && plan_a_refusal == plan::NoPlanReason::none)
    for (size_t i = 0; i < m; ++i) {
      const RoundCandidate& p = preferred_of(sessions[batchable[i]]);
      least_rows[i] = p.choice.lookup ? 0 : p.choice.width + 1;
    }

  // ---- Plan B: 1-batch joint width allocation (exact cap-enumerated tangent-linearized DP) ----
  // Under shared_draft_ms, each drafter d pays (1 - alpha) * max_d + alpha * sum_d.  Enumerating the
  // small set of distinct max_d caps turns the remaining objective into an exact separable additive DP
  //   sum_i ((1/m) log(E_i) - alpha * draft_i / T_ref) - (target_ms(R) + (1 - alpha) * cap) / T_ref
  // over total rows R in 1..max_rows; every reachable R is scored on the exact non-linear log U.  (A session's own
  // round stays within FLYX_MAX_ROWS rows.  The one batch holds every session: none for more than kBatchSessions.)
  // The drafters' rounds and plain decoding first: a session with a lookup round to take is planned by the rounds
  // its chooser gives behind it (a session whose candidates hold both), its lookup rounds only where it has no
  // other.
  bool have_b = false;
  double score_b = -std::numeric_limits<double>::infinity();
  std::vector<size_t> best_pick_b(m, 0);
  std::optional<plan::OffloadPlan> best_plan_b;

  if (m <= static_cast<size_t>(kBatchSessions)) {
    std::vector<char> only_lookup(m, 1), looks_up(m, 0);
    for (size_t i = 0; i < m; ++i)
      for (const RoundCandidate& c : sessions[batchable[i]]) {
        if (!c.batchable) continue;
        if (c.choice.lookup) looks_up[i] = 1;
        else only_lookup[i] = 0;
      }
    // Collect active drafters and their distinct candidate draft_ms values (including 0.0).
    struct DrafterCaps {
      int drafter = -1;
      std::vector<double> caps;
    };
    std::vector<DrafterCaps> drafter_caps;
    for (size_t i = 0; i < m; ++i) {
      for (const RoundCandidate& c : sessions[batchable[i]]) {
        if (!c.batchable || c.choice.drafter < 0) continue;
        const double g = cost.draft_ms(c);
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

    constexpr double kNegInf = -std::numeric_limits<double>::infinity();
    std::vector<std::array<double, FLYX_MAX_WIDE_ROWS + 1>> dp(m + 1);
    std::vector<std::array<int, FLYX_MAX_WIDE_ROWS + 1>> pick(m + 1);
    std::vector<size_t> cur_pick(m, 0);
    std::vector<const RoundCandidate*> picked_ptrs(m, nullptr);

    for (const auto& caps : cap_combos) {
      auto allowed = [&](size_t i, const RoundCandidate& c) {
        if (!c.batchable || (c.choice.lookup && !only_lookup[i])) return false;
        const int rc = c.choice.width + 1;
        if (rc <= 0 || rc > FLYX_MAX_ROWS || rc < least_rows[i]) return false;
        if (c.choice.drafter < 0) return true;
        const double g = cost.draft_ms(c);
        if (g <= 0.0) return true;
        for (size_t d = 0; d < drafter_caps.size(); ++d)
          if (drafter_caps[d].drafter == c.choice.drafter) return g <= caps[d] + 1e-9;
        return true;
      };

      int min_rows_sum = 0;
      double init_log_e = 0.0;
      std::vector<size_t> min_pick(m, 0);
      bool feasible = true;
      for (size_t i = 0; i < m; ++i) {
        const auto& cands = sessions[batchable[i]];
        size_t best_k = cands.size();
        int min_r = FLYX_MAX_ROWS + 1;
        for (size_t k = 0; k < cands.size(); ++k) {
          if (!allowed(i, cands[k])) continue;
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

      plan::NoPlanReason t_ref_err = plan::NoPlanReason::none;
      std::optional<plan::OffloadPlan> t_ref_plan;
      double t_ref = use_fused
                         ? cost.fused_batch_ms(picked_ptrs, cost.shared_draft_ms(picked_ptrs), scratch_ref, &t_ref_err,
                                               &t_ref_plan)
                         : cost.batch_ms(min_rows_sum, static_cast<int>(m), cost.shared_draft_ms(picked_ptrs));
      if (t_ref_err != plan::NoPlanReason::none || (use_fused && !t_ref_plan)) {
        if (plan_a_refusal == plan::NoPlanReason::none) {
          plan_a_refusal = t_ref_err != plan::NoPlanReason::none ? t_ref_err : plan::NoPlanReason::no_table;
        }
        continue;
      }
      const double init_u = inv_m * init_log_e - std::log(t_ref);
      if (!have_b || init_u > score_b) {
        have_b = true;
        score_b = init_u;
        best_pick_b = min_pick;
        best_plan_b = t_ref_plan;
      }

      for (int iter = 0; iter < 6; ++iter) {
        const double inv_t = 1.0 / t_ref;
        for (size_t i = 0; i <= m; ++i) {
          dp[i].fill(kNegInf);
          pick[i].fill(-1);
        }
        dp[0][0] = 0.0;
        for (size_t i = 0; i < m; ++i) {
          const auto& cands = sessions[batchable[i]];
          for (size_t k = 0; k < cands.size(); ++k) {
            const RoundCandidate& c = cands[k];
            if (!allowed(i, c)) continue;
            const int rc = c.choice.width + 1;
            const double val =
                inv_m * std::log(std::max(1.0, c.expected_tokens)) -
                inv_t * (BatchCostModel::kSharedDraftShare * cost.draft_ms(c));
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
          const double draft = cost.shared_draft_ms(picked_ptrs);
          plan::NoPlanReason t_err = plan::NoPlanReason::none;
          std::optional<plan::OffloadPlan> t_plan;
          const double t = use_fused ? cost.fused_batch_ms(picked_ptrs, draft, scratch_ref, &t_err, &t_plan)
                                     : cost.batch_ms(R, static_cast<int>(m), draft);
          if (t_err != plan::NoPlanReason::none || (use_fused && !t_plan)) continue;
          const double u = inv_m * sum_log_e - std::log(t);
          if (u > iter_best) {
            iter_best = u;
            iter_t = t;
          }
          if (u > score_b) {
            score_b = u;
            best_pick_b = cur_pick;
            best_plan_b = t_plan;
          }
        }
        if (std::abs(iter_t - t_ref) <= 1e-6 * t_ref) break;
        t_ref = iter_t;
      }
    }

    // The lookup rounds, in the rows that plan's other sessions leave: a session with a lookup round to take runs
    // one in place of its round of the plan where the batch's rows hold it beside the others' rounds as planned
    // (no session gives a row up for it), and where the batch is the better one for it at its price with the
    // host's turn: the session keeps one round in flight while it looks up, so the batch after a lookup round
    // goes out when that round is read.  Several such sessions share the rows left: the picks with the most
    // summed log tokens for every count of rows, each scored.
    std::vector<size_t> lookers;
    int others_rows = 0;
    for (size_t i = 0; have_b && i < m; ++i) {
      if (looks_up[i] && !only_lookup[i]) lookers.push_back(i);
      else others_rows += sessions[batchable[i]][best_pick_b[i]].choice.width + 1;
    }
    const int room = max_rows - others_rows;  // (the rows of such sessions' rounds, lookup rounds or not, in all)
    // (Not under fused PlanPrices: this prices the batch from the calibrated timings and picks no plan for it.)
    if (!use_fused && !lookers.empty() && room > 0) {
      // best[k][r][f]: the first k such sessions' picks in r rows, f: a lookup round among them; from: the pick
      // and the f before it.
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
        const auto& cands = sessions[batchable[i]];
        for (size_t j = 0; j < cands.size(); ++j) {
          const RoundCandidate& c = cands[j];
          if (!c.batchable || (!c.choice.lookup && j != best_pick_b[i])) continue;  // its planned round, or a lookup
          const int rc = c.choice.width + 1;
          const double val = std::log(std::max(1.0, c.expected_tokens));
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
      double others_log_e = 0.0;
      for (size_t i = 0; i < m; ++i) {
        picked_ptrs[i] = &sessions[batchable[i]][best_pick_b[i]];
        if (!(looks_up[i] && !only_lookup[i])) others_log_e += std::log(std::max(1.0, picked_ptrs[i]->expected_tokens));
      }
      const std::vector<size_t> planned = best_pick_b;
      for (int r = 1; r <= room; ++r) {
        if (best[nl][size_t(r)][1] == kNegInf) continue;
        cur_pick = planned;
        int at = r, f = 1;
        for (size_t k = nl; k-- > 0;) {
          const int code = from[k + 1][size_t(at)][size_t(f)];
          const size_t i = lookers[k];
          cur_pick[i] = static_cast<size_t>(code / 2);
          at -= sessions[batchable[i]][cur_pick[i]].choice.width + 1;
          f = code % 2;
        }
        for (size_t i = 0; i < m; ++i) picked_ptrs[i] = &sessions[batchable[i]][cur_pick[i]];
        const double t = cost.batch_ms(others_rows + r, static_cast<int>(m), cost.shared_draft_ms(picked_ptrs)) +
                         cost.turn_ms();
        const double u = inv_m * (others_log_e + best[nl][size_t(r)][1]) - std::log(t);
        if (u > score_b) {
          score_b = u;
          best_pick_b = cur_pick;
        }
      }
    }
  }

  // When Plan A already fits in 1 batch, no session's round is trimmed (least_rows): MTP drafting and
  // drafter context are batched in lockstep inside the CUDA backend, so trimming widths that already
  // fit in one weight read reduces tokens/round more than it saves in round time.  When Plan A would
  // spill into 2+ batches (multiple target weight reads), compare against 1-batch packing (Plan B).
  if (use_fused && plan_a_refusal != plan::NoPlanReason::none && !have_b) {
    if (refusal_out) *refusal_out = plan_a_refusal;
    return {};
  }
  // A lookup round goes out in the sessions' one batch or not at all: where one batch holds the sessions' rounds,
  // the preferred rounds are not launched with a lookup round in a batch of its own beside the others'.
  if (have_b && (plan_a_refusal != plan::NoPlanReason::none || score_b > score_a + 1e-6 ||
                 (lookup_a && plan_a.size() > 1))) {
    ScheduledBatch one;
    one.items.reserve(m);
    for (size_t i = 0; i < m; ++i) {
      const size_t s = batchable[i];
      one.items.push_back({s, sessions[s][best_pick_b[i]].choice});
    }
    one.picked_plan = best_plan_b;
    result.push_back(std::move(one));
  } else {
    for (auto& b : plan_a) result.push_back(std::move(b));
  }
  return result;
}

}  // namespace flyx
